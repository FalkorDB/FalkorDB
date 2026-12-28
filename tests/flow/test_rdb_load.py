from common import *
from rdb_payload import (GraphValue, crc64, module_type_id, rdb_len, rdb_len_bytes,
                         rdb_module_values, reframe, T_ARRAY, T_INT64, T_INTERN_STRING,
                         T_NULL, T_STRING, T_VECTOR_F32)
from index_utils import create_node_range_index, create_node_vector_index
from constraint_utils import create_mandatory_node_constraint, create_unique_node_constraint
from infra.env import uses_existing_service
import os
import re
import redis
import socket
import struct
import tempfile
import time


# The deepest a value may nest (`MAX_VALUE_NESTING` in graph/src/runtime/value.rs).
MAX_VALUE_NESTING = 4096


def _read_line(f):
    return f.readline()[:-2]


def _read_resp(f):
    t = f.read(1)
    if t == b"*":
        return [_read_resp(f) for _ in range(int(_read_line(f)))]
    if t == b"$":
        data = f.read(int(_read_line(f)))
        f.read(2)
        return data
    if t in (b"+", b"-", b":"):
        return _read_line(f)
    raise RuntimeError(f"unexpected RESP type {t!r}")


def capture_restore_payload(conn, src, dst):
    """The `GRAPH.RESTORE` payload `GRAPH.COPY src dst` replicates, read by
    posing as a replica on a raw socket."""
    # The server's address as the test connection sees it: a local server, or
    # the CI service container.
    kw = conn.connection_pool.connection_kwargs
    s = socket.create_connection((kw["host"], kw["port"]))
    try:
        f = s.makefile("rb")
        s.sendall(b"*3\r\n$8\r\nREPLCONF\r\n$4\r\ncapa\r\n$6\r\npsync2\r\n")
        _read_line(f)
        s.sendall(b"*3\r\n$5\r\nPSYNC\r\n$1\r\n?\r\n$2\r\n-1\r\n")
        line = _read_line(f)
        while not line.startswith(b"$"):
            line = _read_line(f)
        f.read(int(line[1:]))  # the RDB snapshot, which has no trailing CRLF
        conn.execute_command("GRAPH.COPY", src, dst)
        while True:
            cmd = _read_resp(f)
            if isinstance(cmd, list) and cmd and cmd[0].upper() == b"GRAPH.RESTORE":
                return cmd[2]
    finally:
        s.close()


def _unsigned(v):
    # `VecWriter::write_unsigned`: a TYPE_UNSIGNED byte, then 8 bytes LE.
    return b"\x04" + struct.pack("<Q", v)


MARKER = b"DEEPMARKER"
# The encoded string property `MARKER`: its tag, then a TYPE_BYTES buffer
# holding the NUL-terminated bytes.
ENCODED_MARKER = (
    _unsigned(T_STRING) + b"\x00" + struct.pack("<Q", len(MARKER) + 1) + MARKER + b"\x00"
)


def with_module_encver(dump, encver):
    """`dump` (one module value, as DUMP returns it) with its module type's
    encoding version set to `encver`, and the CRC recomputed.

    A DUMP is the value, a 2-byte RDB version and an 8-byte LE CRC-64. The value
    starts with RDB_TYPE_MODULE_2 (7), then the 64-bit module type id (0x81 and
    8 bytes BE) whose low 10 bits are the encoding version."""
    assert dump[:2] == b"\x07\x81", dump[:2]
    type_id = int.from_bytes(dump[2:10], "big")
    type_id = (type_id & ~0x3FF) | encver
    body = dump[:2] + type_id.to_bytes(8, "big") + dump[10:-8]
    return body + struct.pack("<Q", crc64(body))


def module_encver(dump):
    return int.from_bytes(dump[2:10], "big") & 0x3FF


def with_cch_index(dump):
    """`dump` (one single-key graph, as DUMP returns it, saved uncompressed)
    with a CCH index added the way C's v20 encoder writes one: a
    (CchIndices = 10, 1) entry at the end of the payload directory, and C's
    payload for one index at the end of the stream. Returns the value without
    the DUMP trailer, for `rdb_file`.

    The value is the module type id, then one string chunk (RDB_MODULE_OPCODE_STRING,
    5) holding the tagged stream, then RDB_MODULE_OPCODE_EOF (0). In the stream the
    directory is a word count c, then c (state, count) pairs whose states rise
    to LblsMatrix (9), which every graph saves."""
    assert dump[:2] == b"\x07\x81", dump[:2]
    value = dump[1:-10]
    assert value[9] == 5, value[9]
    n, start = rdb_len(value, 10)
    stream = value[start:start + n]
    assert value[start + n:] == b"\x00", "more than one chunk"

    directories = []
    for m in re.finditer(rb"\x04([\x01-\x09])\x00{7}", stream):
        count, end, last = m.group(1)[0], m.end(), 0
        for _ in range(count):
            pair = stream[end:end + 18]
            if len(pair) < 18 or pair[0] != 4 or pair[9] != 4:
                break
            state = struct.unpack("<Q", pair[1:9])[0]
            if not last < state <= 9:
                break
            last, end = state, end + 18
        else:
            if last == 9:
                directories.append((m.start(), count, end))
    # A tail of the directory matches too: the directory is the longest match.
    assert len({end for _, _, end in directories}) == 1, directories
    begin, count, end = min(directories)

    # C's CCH payload (`RdbSaveCCH_v20`): the index count, then per index its
    # relationship-type count, the type ids and the weight attribute. One index
    # over relationship type 0, weighted by attribute 0.
    cch_payload = _unsigned(1) + _unsigned(1) + _unsigned(0) + _unsigned(0)
    stream = (stream[:begin] + _unsigned(count + 1) + stream[begin + 9:end]
              + _unsigned(10) + _unsigned(1) + stream[end:] + cch_payload)
    return value[:10] + rdb_len_bytes(len(stream)) + stream + b"\x00"


def rdb_file(key, value):
    """A minimal RDB file holding one module value under `key`. Version 11,
    which both Redis and Valkey load."""
    out = (b"REDIS0011" + b"\xfe\x00"           # SELECTDB 0
           + b"\x07" + rdb_len_bytes(len(key)) + key + value
           + b"\xff")                           # EOF
    return out + struct.pack("<Q", crc64(out))


class testRdbLoad():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(moduleArgs='VKEY_MAX_ENTITY_COUNT 10',
                                enableDebugCommand=True)
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        self.conn.flushall()

    # assert that |keyspace| == `n`
    def validate_key_count(self, n):
        keys = self.conn.keys('*')
        assert len(keys) == n

    # The telemetry stream is written by a background thread on its own
    # schedule — batched, so it lands a few milliseconds after the query that
    # produced it. Counting the keyspace right after a query and expecting the
    # stream to be in it was a race; wait for it instead.
    def _wait_for_telemetry(self, timeout=30):
        deadline = time.monotonic() + timeout
        while self.conn.type('telemetry{x}') == 'none':
            if time.monotonic() >= deadline:
                raise AssertionError("telemetry stream never appeared")
            time.sleep(0.01)

    # validate that the imported data exists
    def _test_data(self):
        expected = [[i] for i in range(1, 31)]
        q = "MATCH (n:N) RETURN n.v ORDER BY n.v"
        result = self.conn.execute_command("GRAPH.RO_QUERY", "x", q)
        assert result[1] == expected

    def test_rdb_load(self):
        # Create a graph with 30 nodes so virtual keys are generated
        graph = self.db.select_graph("x")
        graph.query("UNWIND range(1, 30) AS v CREATE (:N {v: v})")

        # Verify data before save
        self._test_data()

        # Use GRAPH.DEBUG AUX START to create virtual keys
        aux = self.conn.execute_command("GRAPH.DEBUG", "AUX", "START")
        assert aux == 1

        # Dump all keys (graphdata + graphmeta virtual keys + telemetry stream)
        self._wait_for_telemetry()
        all_keys = self.conn.keys('*')
        assert len(all_keys) == 4  # 1 graphdata key + 2 graphmeta keys + 1 telemetry stream
        dumps = {}
        for key in all_keys:
            dumps[key] = self.conn.dump(key)

        # Separate graphdata key from graphmeta keys (skip telemetry stream)
        graphdata_key = None
        graphmeta_keys = []
        for key in all_keys:
            # The graphdata key is just the graph name 'x'
            key_str = key.decode() if isinstance(key, bytes) else key
            if key_str == 'x':
                graphdata_key = key
            elif key_str.startswith('telemetry'):
                continue  # skip telemetry stream
            else:
                graphmeta_keys.append(key)

        assert graphdata_key is not None

        # Virtual keys must be typed graphmeta, as C types its own: C frees a
        # graphdata key by dropping its graph from GRAPH.LIST, so a virtual
        # key saved as graphdata emptied GRAPH.LIST once C finished loading
        # the RDB and deleted it (#3160).
        for key in graphmeta_keys:
            key_type = self.conn.type(key)
            if isinstance(key_type, bytes):
                key_type = key_type.decode()
            assert key_type == 'graphmeta'

        # Flush and verify empty
        self.conn.flushall()
        self.validate_key_count(0)

        # Start AUX load simulation
        aux = self.conn.execute_command("GRAPH.DEBUG", "AUX", "START")
        assert aux == 1

        # Restore graphmeta keys first, then the graphdata key
        for key in graphmeta_keys:
            self.conn.restore(key, '0', dumps[key])

        self.conn.restore(graphdata_key, '0', dumps[graphdata_key])

        # Finalize
        aux = self.conn.execute_command("GRAPH.DEBUG", "AUX", "END")
        assert aux == 0

        # Verify only the graphdata key remains (graphmeta keys cleaned up)
        self.validate_key_count(1)
        self._test_data()

        # Verify save works after load
        self.conn.save()

    def test_a_refused_key_leaves_no_graph_half_built(self):
        # A graph saved across keys is put together as its keys are restored.
        # When one of them is refused part-way, the graph is not finished
        # without the rest of that key: not by AUX END when it was the last
        # key, nor by the keys restored after it, a retry of it included.
        # Restoring every key again from AUX START builds it.
        graph = self.db.select_graph("x")
        graph.query("UNWIND range(1, 30) AS v CREATE (:N {v: v})")
        assert self.conn.execute_command("GRAPH.DEBUG", "AUX", "START") == 1
        dumps = {}
        self.conn.config_set("rdbcompression", "no")
        try:
            for key in self.conn.keys("*"):
                if self.conn.type(key) in ("graphdata", "graphmeta"):
                    dumps[key] = self.conn.dump(key)
        finally:
            self.conn.config_set("rdbcompression", "yes")
        assert self.conn.execute_command("GRAPH.DEBUG", "AUX", "END") == 0
        meta = sorted(k for k in dumps if k != "x")
        assert len(meta) == 2

        # The first node of a virtual key declares more attributes than
        # allowed: the key is refused after the node's id is read.
        intact = dumps[meta[0]]
        gv = GraphValue(intact[:-10], 1)
        gv.set_uint("node[0].property_count", 70000)
        refused = reframe(gv.buf, intact[-10:-8])

        def assemble(*steps):
            self.conn.flushall()
            assert self.conn.execute_command("GRAPH.DEBUG", "AUX", "START") == 1
            for key, payload in steps:
                if payload is refused:
                    with pytest.raises(ResponseError):
                        self.conn.restore(key, 0, payload)
                else:
                    self.conn.restore(key, 0, payload)
            assert self.conn.execute_command("GRAPH.DEBUG", "AUX", "END") == 0
            return graph.ro_query("MATCH (n:N) RETURN count(n), sum(n.v)").result_set

        x = ("x", dumps["x"])
        m0, m1 = (meta[0], intact), (meta[1], dumps[meta[1]])
        bad = (meta[0], refused)
        assert assemble(x, m1, bad) == [[0, 0]]
        assert assemble(x, bad, m0, m1) == [[0, 0]]
        assert assemble(x, m0, m1) == [[30, 465]]

    def test_restore_under_a_different_key(self):
        # Restoring a graph DUMP under a key name other than the one it was
        # dumped from used to alias the two keys: only the original showed up
        # in GRAPH.LIST, writes to the restored key mutated the original, and
        # the server segfaulted while loading the resulting RDB.
        # See https://github.com/FalkorDB/FalkorDB/issues/2048
        self.conn.flushall()

        src = self.db.select_graph("src")
        src.query("CREATE (:A {v: 1})-[:R {w: 2}]->(:B {v: 3})")

        self.conn.restore("dst", 0, self.conn.dump("src"))

        # both graphs are listed, and both hold the same data
        graphs = [g.decode() if isinstance(g, bytes) else g
                  for g in self.conn.execute_command("GRAPH.LIST")]
        assert "src" in graphs
        assert "dst" in graphs

        dst = self.db.select_graph("dst")
        q = "MATCH (a:A)-[e:R]->(b:B) RETURN a.v, e.w, b.v"
        assert src.query(q).result_set == [[1, 2, 3]]
        assert dst.query(q).result_set == [[1, 2, 3]]

        # the two graphs are independent: a write to one is not visible in the
        # other, in either direction
        dst.query("CREATE (:ONLY_IN_DST)")
        src.query("CREATE (:ONLY_IN_SRC)")

        count = "MATCH (n:%s) RETURN count(n)"
        assert src.query(count % "ONLY_IN_DST").result_set == [[0]]
        assert dst.query(count % "ONLY_IN_SRC").result_set == [[0]]
        assert src.query(count % "ONLY_IN_SRC").result_set == [[1]]
        assert dst.query(count % "ONLY_IN_DST").result_set == [[1]]

        # the restored graph must survive an RDB round trip
        self.conn.execute_command("DEBUG", "RELOAD")

        assert src.query(q).result_set == [[1, 2, 3]]
        assert dst.query(q).result_set == [[1, 2, 3]]

        # each graph kept its own write, and only its own
        assert src.query(count % "ONLY_IN_SRC").result_set == [[1]]
        assert dst.query(count % "ONLY_IN_DST").result_set == [[1]]
        assert src.query(count % "ONLY_IN_DST").result_set == [[0]]
        assert dst.query(count % "ONLY_IN_SRC").result_set == [[0]]

        # a write issued after the reload must still not leak across keys: a
        # decoder that re-created the alias would only show up on mutation
        dst.query("CREATE (:AFTER_RELOAD_DST)")
        src.query("CREATE (:AFTER_RELOAD_SRC)")

        assert src.query(count % "AFTER_RELOAD_SRC").result_set == [[1]]
        assert dst.query(count % "AFTER_RELOAD_DST").result_set == [[1]]
        assert src.query(count % "AFTER_RELOAD_DST").result_set == [[0]]
        assert dst.query(count % "AFTER_RELOAD_SRC").result_set == [[0]]

    def nested_payload(self, depth):
        """A real `GRAPH.RESTORE` payload for one node whose property is
        `depth` nested single-element lists around NULL."""
        self.conn.flushall()
        self.conn.execute_command(
            "GRAPH.QUERY", "src", f"CREATE ({{v: '{MARKER.decode()}'}})"
        )
        payload = capture_restore_payload(self.conn, "src", "dst")
        self.conn.flushall()
        assert payload.count(ENCODED_MARKER) == 1
        nested = (_unsigned(T_ARRAY) + _unsigned(1)) * depth + _unsigned(T_NULL)
        return payload.replace(ENCODED_MARKER, nested)

    def test_restore_nested_payload(self):
        # The crafted payload is well-formed: shallow nesting restores intact.
        payload = self.nested_payload(10)
        assert self.conn.execute_command("GRAPH.RESTORE", "x", payload) == "OK"
        res = self.conn.execute_command("GRAPH.QUERY", "x", "MATCH (n) RETURN n.v")
        assert res[1] == [["[" * 10 + "NULL" + "]" * 10]]

        # So does one nested exactly at the cap.
        payload = self.nested_payload(MAX_VALUE_NESTING)
        assert self.conn.execute_command("GRAPH.RESTORE", "x", payload) == "OK"
        res = self.conn.execute_command("GRAPH.QUERY", "x", "MATCH (n) RETURN size(n.v)")
        assert res[1] == [[1]]

    def test_restore_refuses_nesting_past_the_cap(self):
        # One past the cap, and 60,000 levels: deep enough to exhaust the
        # decoder's stack before the depth was bounded.
        for depth in (MAX_VALUE_NESTING + 1, 60_000):
            payload = self.nested_payload(depth)
            try:
                self.conn.execute_command("GRAPH.RESTORE", "x", payload)
                assert False, f"a {depth}-deep payload restored"
            except redis.exceptions.ResponseError as e:
                assert "nesting exceeds the maximum depth" in str(e)
            assert self.conn.exists("x") == 0
            assert self.conn.ping()

    def test_nested_list_properties_survive_reload(self):
        self.conn.flushall()
        q = "CREATE ({v: [1, [2, [3, ['a', [true, [4.5]]]]], []]})"
        self.conn.execute_command("GRAPH.QUERY", "x", q)
        before = self.conn.execute_command("GRAPH.QUERY", "x", "MATCH (n) RETURN n.v")[1]
        self.conn.execute_command("DEBUG", "RELOAD")
        after = self.conn.execute_command("GRAPH.QUERY", "x", "MATCH (n) RETURN n.v")[1]
        assert before == after
        assert after == [["[1, [2, [3, [a, [true, [4.500000]]]]], []]"]]

    def test_runtime_built_nesting_is_bounded_on_write(self):
        # Expressions can build a list of any depth at runtime, so the bound
        # is enforced where a value is stored, not when the query is parsed.
        self.conn.flushall()
        deep = "reduce(a = 1, i IN range(1, {}) | [a])"

        # At the cap: stored, and it loads back from the RDB.
        for q in (f"CREATE ({{v: {deep.format(MAX_VALUE_NESTING)}}})",
                  f"CREATE ()-[:R {{v: {deep.format(MAX_VALUE_NESTING)}}}]->()"):
            self.conn.execute_command("GRAPH.QUERY", "x", q)
        self.conn.execute_command("DEBUG", "RELOAD")
        res = self.conn.execute_command(
            "GRAPH.QUERY", "x",
            "MATCH (n) WHERE n.v IS NOT NULL RETURN size(n.v) AS s "
            "UNION ALL MATCH ()-[e]->() RETURN size(e.v) AS s")
        assert res[1] == [[1], [1]]

        # A map around a value at the cap is one level past it: properties()
        # refuses it, as a map projection does.
        for q in ("MATCH (n) WHERE n.v IS NOT NULL RETURN properties(n)",
                  "MATCH ()-[e]->() RETURN properties(e)",
                  "MATCH (n) WHERE n.v IS NOT NULL RETURN n {.*}"):
            try:
                self.conn.execute_command("GRAPH.QUERY", "x", q)
                assert False, f"built a map past the cap: {q}"
            except redis.exceptions.ResponseError as e:
                assert f"maximum depth of {MAX_VALUE_NESTING}" in str(e), q

        # One past the cap: refused while it is built, before CREATE or SET
        # sees it, on nodes and edges.
        past = deep.format(MAX_VALUE_NESTING + 1)
        for q in (f"CREATE ({{v: {past}}})",
                  f"CREATE ()-[:R {{v: {past}}}]->()",
                  f"MATCH (n) SET n.w = {past}",
                  f"MATCH ()-[e]->() SET e.w = {past}"):
            try:
                self.conn.execute_command("GRAPH.QUERY", "x", q)
                assert False, f"stored a too-deep value: {q}"
            except redis.exceptions.ResponseError as e:
                assert f"maximum depth of {MAX_VALUE_NESTING}" in str(e)
        assert self.conn.ping()

    def test_runtime_built_nesting_is_bounded_on_read(self):
        # A value only returned, or passed between clauses, is never stored,
        # but it is still dropped and replied recursively: far past the cap it
        # took the server down. Every way a query wraps a value is refused one
        # level past the cap, and the server stays up.
        self.conn.flushall()
        self.conn.execute_command("GRAPH.QUERY", "x", "RETURN 1")

        def holding(depth):
            # `a` holds a list `depth` levels deep.
            return f"WITH reduce(a = 1, i IN range(1, {depth}) | [a]) AS a "

        # How far below the cap `a` sits, and the query that wraps it up to one
        # past the cap.
        wraps = {
            "list literal": (0, "RETURN size([a])"),
            "map literal": (0, "RETURN size(keys({k: a}))"),
            "map projection": (0, "WITH a, {k: 1} AS m RETURN size(keys(m {.k, v: a}))"),
            # Projected, so it is built: `size(<comprehension>)` alone only
            # counts its elements.
            "list comprehension": (0, "WITH [x IN [1] | a] AS l RETURN size(l)"),
            "collect": (0, "UNWIND [1] AS x RETURN size(collect(a))"),
            "list.insert": (0, "RETURN size(list.insert([], 0, a))"),
            "list plus a map": (1, "WITH {k: a} AS m RETURN size([] + m)"),
        }
        for name, (below, wrap) in wraps.items():
            q = holding(MAX_VALUE_NESTING - below) + wrap
            try:
                self.conn.execute_command("GRAPH.RO_QUERY", "x", q)
                assert False, f"{name} built a value past the cap"
            except redis.exceptions.ResponseError as e:
                assert f"maximum depth of {MAX_VALUE_NESTING}" in str(e), name
            # One level shallower, the same query runs.
            self.conn.execute_command(
                "GRAPH.RO_QUERY", "x", holding(MAX_VALUE_NESTING - below - 1) + wrap)

        # list.insert at an index out of range builds nothing: it returns the
        # list as it was, whatever it was given to insert.
        res = self.conn.execute_command(
            "GRAPH.RO_QUERY", "x",
            holding(MAX_VALUE_NESTING) + "RETURN list.insert([], 1, a)")
        assert res[1] == [["[]"]]

        # Far past the cap, by a loop and by a chain of clauses: refused at the
        # cap rather than built until the stack runs out.
        chain = "WITH 1 AS a " + " ".join(
            "WITH " + "[" * 200 + "a" + "]" * 200 + " AS a" for _ in range(150))
        for q in (f"RETURN size(reduce(a = [], i IN range(1, 50000) | [a]))",
                  chain + " RETURN size(a)"):
            try:
                self.conn.execute_command("GRAPH.RO_QUERY", "x", q)
                assert False, "built a value far past the cap"
            except redis.exceptions.ResponseError as e:
                assert f"maximum depth of {MAX_VALUE_NESTING}" in str(e)
        assert self.conn.ping()

    def test_restore_v19_and_v20_without_cch_indexes(self):
        # C's encoding version 20 adds one payload, the CCH index definitions,
        # written only for a graph that has a CCH index: any other v20 value is
        # a v19 value stamped 20. This module writes 20 and loads both.
        self.conn.flushall()
        src = self.db.select_graph("src")
        src.query("CREATE INDEX FOR (a:A) ON (a.v)")
        src.query("CREATE (:A {v: 1})-[:R {w: 2}]->(:B {v: 3})")
        dump = self.conn.dump("src")
        assert module_encver(dump) == 20

        q = "MATCH (a:A)-[e:R]->(b:B) RETURN a.v, e.w, b.v"
        for encver in (19, 20):
            dst = f"dst{encver}"
            self.conn.restore(dst, 0, with_module_encver(dump, encver))
            g = self.db.select_graph(dst)
            assert g.query(q).result_set == [[1, 2, 3]]
            assert [r[0] for r in g.ro_query("CALL db.indexes()").result_set] == ["A"]
            # saved again, it is written as version 20
            assert module_encver(self.conn.dump(dst)) == 20

        self.conn.execute_command("DEBUG", "RELOAD")
        for encver in (19, 20):
            g = self.db.select_graph(f"dst{encver}")
            assert g.query(q).result_set == [[1, 2, 3]]

    def test_restore_refuses_an_encoding_version_it_cannot_read(self):
        # A newer version may lay its payloads out differently, and an older
        # one predates the v19 layout: either would be misread as v19.
        self.conn.flushall()
        self.db.select_graph("src").query("CREATE (:A {v: 1})")
        dump = self.conn.dump("src")
        for encver in (18, 21):
            try:
                self.conn.restore(f"dst{encver}", 0, with_module_encver(dump, encver))
                assert False, f"restored encoding version {encver}"
            except redis.exceptions.ResponseError as e:
                assert "Bad data format" in str(e)
            assert self.conn.exists(f"dst{encver}") == 0


class testRdbLoadRefusesCch():
    """A server whose RDB file holds a graph with a CCH index does not start.

    Starts a server of its own (`start_local_server`), so it runs only where
    the binary and module are local: flow.sh without FALKORDB_TEST_IMAGE, i.e.
    local runs and CI's artifact lanes."""

    @classmethod
    def setup_class(cls):
        if os.getenv("FALKORDB_TEST_IMAGE"):
            pytest.skip("reads files from the local filesystem, which a container does not share")
        cls.env, cls.db = Env()
        cls.conn = cls.env.getConnection()

    @staticmethod
    def _start(workdir, rdb):
        with open(os.path.join(workdir, "dump.rdb"), "wb") as f:
            f.write(rdb)
        return start_local_server(workdir, listen=True)

    def test_a_cch_index_in_the_rdb_file_stops_the_server_starting(self):
        self.conn.execute_command("CONFIG", "SET", "rdbcompression", "no")
        self.db.select_graph("g").query("CREATE (:A {v: 1})-[:R]->(:B)")
        dump = self.conn.dump("g")

        with tempfile.TemporaryDirectory() as workdir:
            # The same file without the CCH index loads: what stops the
            # server below is the index, not how the file is written.
            proc, log = self._start(workdir, rdb_file(b"g", dump[1:-10]))
            try:
                deadline = time.monotonic() + 30
                while "Done loading RDB" not in read_log(log):
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise AssertionError(
                            f"the file without a CCH index did not load: {read_log(log)}")
                    time.sleep(0.05)
            finally:
                proc.kill()
                proc.wait()
            os.remove(log)

            proc, log = self._start(workdir, rdb_file(b"g", with_cch_index(dump)))
            assert wait_for_exit(proc, 30) is not None, "the server started with a CCH index"
            assert "RDB v20 graph with CCH indexes: this module does not support CCH indexes" in read_log(log)

# `GRAPH.RESTORE` takes bytes from the client, so nothing in them can be
# trusted: an id, a count or a length that the payload's own header does not
# account for has to produce an error, never a crash or an allocation sized by
# the lie. These tests corrupt a real payload, field by field and byte by byte,
# and check that the server answers every one of them and is still serving.
#
# TYPE_UNSIGNED, the tag the payload writes before every u64 (see
# `VecWriter::write_unsigned`): overwriting the eight bytes after one replaces
# an id, a count or a dimension.
TYPE_UNSIGNED = 4

HUGE_VALUES = (2**64 - 1, 2**40, 2**31)


class testRestoreCorrupt():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(enableDebugCommand=True)
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        self.conn.flushall()

    def payload(self):
        """A `GRAPH.RESTORE` payload for a small graph that has every kind of
        structure the decoder reads: labels, attributes of several types, a
        multi-edge pair, deleted nodes and edges, and an index."""
        self.conn.flushall()
        g = self.db.select_graph("src")
        g.query("UNWIND range(1, 8) AS i "
                "CREATE (:A:B {id: i, name: 'n' + toString(i), tags: [i, 'x'], "
                "v: vecf32([1.0, 2.0])})")
        g.query("MATCH (a:A), (b:A) WHERE b.id = a.id + 1 "
                "CREATE (a)-[:R {w: a.id}]->(b)")
        # Three edges between one pair: the pair is promoted to a multi-edge
        g.query("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:R]->(b), (a)-[:R]->(b)")
        g.query("MATCH (a:A {id: 8}) DELETE a")
        g.query("MATCH ()-[e:R {w: 3}]->() DELETE e")
        g.query("CREATE INDEX FOR (n:A) ON (n.id)")
        payload = capture_restore_payload(self.conn, "src", "dst")
        self.conn.flushall()
        return payload

    def restore(self, payload):
        """Restore `payload`; True if it was accepted. A refusal must be a
        clean error: anything else (a dropped connection) fails the test."""
        try:
            self.conn.execute_command("GRAPH.RESTORE", "x", payload)
        except redis.exceptions.ResponseError:
            assert self.conn.exists("x") == 0
            return False
        self.conn.delete("x")
        return True

    def unsigned_offsets(self, payload):
        return [i for i in range(len(payload) - 8) if payload[i] == TYPE_UNSIGNED]

    def test_intact_payload_restores(self):
        # The baseline every corruption below departs from.
        payload = self.payload()
        assert self.restore(payload)

        self.conn.execute_command("GRAPH.RESTORE", "x", payload)
        q = "MATCH (a:A)-[e:R]->(b:A) RETURN count(e)"
        src = self.db.select_graph("x")
        # 7 along the chain, minus the one into the deleted node and the one
        # deleted by `w`, plus the two parallel to 1 -> 2.
        assert src.query(q).result_set == [[7]]

    def test_restore_refuses_a_huge_id_or_count(self):
        # Every u64 field in turn becomes a huge value. This reaches the
        # entity id of an attribute span (which sized the attribute directory:
        # "Out Of Memory allocating 36028797018963968 bytes"), the header's
        # node and edge counts (#3588), a matrix dimension, and every count
        # and length in between.
        payload = self.payload()
        offsets = self.unsigned_offsets(payload)
        assert len(offsets) > 100

        refused = 0
        for off in offsets:
            for value in HUGE_VALUES:
                bad = (payload[:off + 1] + value.to_bytes(8, "little")
                       + payload[off + 9:])
                refused += not self.restore(bad)
        assert refused > len(offsets)
        assert self.conn.ping()

    def test_restore_refuses_a_corrupted_matrix(self):
        # Every byte of the payload overwritten in turn, which takes in each
        # GraphBLAS matrix and blob it carries. A flipped index, pointer or
        # size made the decoder walk off the matrix (`GxB_Iterator_get_UINT64`
        # in `Tensor::decode`, or GraphBLAS's own consistency check) and crash
        # the server.
        payload = self.payload()
        for off in range(len(payload)):
            bad = payload[:off] + b"\x94" + payload[off + 1:]
            self.restore(bad)
        assert self.conn.ping()

    def test_restore_refuses_a_payload_cut_short(self):
        payload = self.payload()
        step = max(1, len(payload) // 300)
        for end in range(0, len(payload), step):
            assert not self.restore(payload[:end])
        assert self.conn.ping()

    def test_server_still_restores_after_corruption(self):
        # Refusing the bad payloads must leave nothing behind: the key is not
        # created, and the next good payload loads and is intact.
        payload = self.payload()
        for off in self.unsigned_offsets(payload)[::7]:
            bad = payload[:off + 1] + (2**64 - 1).to_bytes(8, "little") + payload[off + 9:]
            self.restore(bad)
        assert self.conn.keys("*") == []

        self.conn.execute_command("GRAPH.RESTORE", "x", payload)
        res = self.db.select_graph("x").query("MATCH (n:A) RETURN count(n)")
        assert res.result_set == [[7]]

    def test_zero_dimension_vector_index_round_trips(self):
        # `OPTIONS {dimension:0}` is accepted at creation and kept by the
        # index, so a payload carrying it is valid and must restore.
        self.conn.flushall()
        g = self.db.select_graph("src")
        g.query("CREATE (:V {v: vecf32([1.0, 2.0])})")
        g.query("CREATE VECTOR INDEX FOR (n:V) ON (n.v) "
                "OPTIONS {dimension:0, similarityFunction:'euclidean'}")
        payload = capture_restore_payload(self.conn, "src", "dst")
        self.conn.flushall()
        assert self.restore(payload)

        # The index is on the restored graph, not just tolerated: it keeps its
        # zero dimension and its metric.
        self.conn.execute_command("GRAPH.RESTORE", "x", payload)
        res = self.db.select_graph("x").query(
            "CALL db.indexes() YIELD label, properties, types, options "
            "RETURN label, properties, types, options")
        assert len(res.result_set) == 1
        label, props, types, options = res.result_set[0]
        assert label == "V"
        assert props == ["v"]
        assert "VECTOR" in str(types)
        assert options["v"]["dimension"] == 0
        assert options["v"]["similarityFunction"] == "euclidean"

    def test_vector_index_graph_parameters_of_any_size_survive_restore(self):
        # M, efConstruction and efRuntime are not limited on load, as in C: a
        # graph saved with any of them restores. Large EF values are accepted at
        # creation and the index keeps working after the restore.
        self.conn.flushall()
        g = self.db.select_graph("src")
        g.query("CREATE (:V {v: vecf32([1.0, 2.0])}), (:V {v: vecf32([3.0, 4.0])})")
        g.query("CREATE VECTOR INDEX FOR (n:V) ON (n.v) OPTIONS {dimension:2, "
                "similarityFunction:'euclidean', M:4091, "
                "efConstruction:1099511627776, efRuntime:1099511627776}")
        payload = capture_restore_payload(self.conn, "src", "dst")
        self.conn.flushall()
        self.conn.execute_command("GRAPH.RESTORE", "x", payload)
        x = self.db.select_graph("x")
        options = x.query("CALL db.indexes() YIELD options RETURN options").result_set[0][0]["v"]
        assert options["efConstruction"] == 1099511627776
        assert options["efRuntime"] == 1099511627776
        res = x.query("CALL db.idx.vector.queryNodes('V', 'v', 1, vecf32([1.0, 2.0])) "
                      "YIELD node RETURN node.v")
        assert len(res.result_set) == 1

        # The vector library refuses an M it cannot hold by throwing a C++
        # exception, which it catches. The ASan valkey-server does not link a C++
        # runtime, so ASan's `__cxa_throw` interceptor fails a CHECK on any throw
        # and kills the server (the vector library's HNSWIndex constructor, from
        # `GRAPH.RESTORE`, in CI run 44102635026): not reachable in a real build.
        if SANITIZER:
            return

        # An M the vector library cannot hold (C writes M 2000000 when asked
        # for it; this build refuses it at creation) still restores the graph.
        marker = bytes([TYPE_UNSIGNED]) + (4091).to_bytes(8, "little")
        assert payload.count(marker) == 1
        patched = payload.replace(marker, bytes([TYPE_UNSIGNED]) + (2000000).to_bytes(8, "little"))
        self.conn.flushall()
        self.conn.execute_command("GRAPH.RESTORE", "x", patched)
        res = x.query("MATCH (n:V) RETURN count(n)")
        assert res.result_set[0][0] == 2

    def test_vector_index_of_any_dimension_survives_restore(self):
        # The dimension has no limit, at creation or on load, as in C: an index
        # declaring more dimensions than any stored vector costs nothing, and a
        # graph that holds one must restore.
        for dim in (2**24 + 1, 2**63 - 1):
            self.conn.flushall()
            g = self.db.select_graph("src")
            g.query("CREATE VECTOR INDEX FOR (n:V) ON (n.v) "
                    "OPTIONS {dimension:%d, similarityFunction:'euclidean'}" % dim)
            g.query("CREATE (:V {v: vecf32([1.0, 2.0])})")
            payload = capture_restore_payload(self.conn, "src", "dst")
            self.conn.flushall()
            self.conn.execute_command("GRAPH.RESTORE", "x", payload)
            res = self.db.select_graph("x").query(
                "CALL db.indexes() YIELD options RETURN options")
            assert res.result_set[0][0]["v"]["dimension"] == dim

    def test_restore_refuses_an_unknown_vector_similarity_function(self):
        # The word after the three graph parameters of a vector index entry
        # picks the metric: 0, 1, 2 are the ones C writes. Anything else used
        # to become euclidean silently.
        self.conn.flushall()
        g = self.db.select_graph("src")
        g.query("CREATE (:V {v: vecf32([1.0, 2.0])})")
        g.query("CREATE VECTOR INDEX FOR (n:V) ON (n.v) "
                "OPTIONS {dimension:2, similarityFunction:'cosine'}")
        payload = capture_restore_payload(self.conn, "src", "dst")
        self.conn.flushall()
        assert self.restore(payload)
        # dimension, M, EF_CONSTRUCTION, EF_RUNTIME, then sim_func (cosine = 2)
        marker = bytes([TYPE_UNSIGNED]) + (2).to_bytes(8, "little")
        offsets = [i for i in range(len(payload) - 8)
                   if payload[i:i + 9] == marker]
        # the dimension word is followed by M, EF_CONSTRUCTION and EF_RUNTIME
        # (one tagged u64 each, nine bytes), then the sim_func word
        sim_offsets = [i + 4 * 9 for i in offsets
                       if payload[i + 4 * 9:i + 5 * 9] == marker]
        assert len(sim_offsets) >= 1
        for off in sim_offsets:
            bad = payload[:off + 1] + (7).to_bytes(8, "little") + payload[off + 9:]
            assert not self.restore(bad)
        assert self.conn.ping()


# ──── A graph value cut short or corrupted ──────────────────────────────────
#
# The cases the C engine's test_rdb_load.py and test_rdb_malformed.py run, on
# the same walker (rdb_payload.py): a DUMP is taken apart field by field, one
# field is cut or damaged, and the CRC is recomputed so the server hands the
# value to the module, which has to refuse it. A refusal is an error reply, no
# key left behind and a server still answering. Damaged data also gets one log
# line naming the key and what was wrong; a value that ends early gets none of
# ours, since the server reports a short read itself.

FAILED = "Failed loading graph key"


def _dump_body(conn, key):
    """DUMP `key` uncompressed, so the walker can read the serializer buffers.
    Returns (value, version bytes): the value starts with its RDB type byte."""
    conn.config_set("rdbcompression", "no")
    try:
        full = conn.dump(key)
    finally:
        conn.config_set("rdbcompression", "yes")
    # Our CRC reproduces the trailer the server wrote, so the payloads the
    # tests reframe pass its check and reach the decoder.
    assert crc64(full[:-8]) == int.from_bytes(full[-8:], "little")
    return full[:-10], full[-10:-8]


def _log_size(env):
    path = env.log_path
    return os.path.getsize(path) if path and os.path.exists(path) else 0


def _log_since(env, offset):
    """The server log from byte `offset` on, or None when this process cannot
    read the server's log."""
    path = env.log_path
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read().decode(errors="replace")


def _restore_refused(env, conn, key, payload):
    """RESTORE `payload` under `key`, require a refusal that leaves no key and
    a server still answering, and return the log lines of ours it wrote, or
    None when the log cannot be read."""
    log_start = _log_size(env)
    with pytest.raises(ResponseError):
        conn.restore(key, 0, payload)
    assert conn.ping()
    assert not conn.exists(key)
    log = _log_since(env, log_start)
    return None if log is None else [l for l in log.splitlines() if FAILED in l]


def _cuts(n):
    """Where to cut a value of `n` bytes: in the header, in the schema, in the
    middle, and in its last fields."""
    return (15, 25, 40, n // 3, n // 2, n - 40, n - 12)


class testRdbShortRead():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(moduleArgs="CMD_INFO no")
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        self.conn.flushall()

    def assert_refused(self, key, payload):
        # A short read is the server's to report: no line of ours.
        assert _restore_refused(self.env, self.conn, key, payload) in (None, [])

    def small_graph(self):
        g = self.db.select_graph("src")
        g.query("CREATE (a:N {v:1})-[:R {w:2.5}]->(b:N {v:3}), (:M {s:'hello'})")
        create_node_range_index(g, "N", "v", sync=True)
        body, version = _dump_body(self.conn, "src")
        self.conn.flushall()
        return body, version

    def test_a_value_cut_short_is_refused(self):
        # Each of these cuts stopped the server: without HANDLE_IO_ERRORS the
        # server panics on the module's first read past the end ("Error loading
        # data from RDB (short read or EOF)").
        body, version = self.small_graph()
        for cut in _cuts(len(body)):
            self.assert_refused("cut", reframe(body[:cut], version))

        g = self.db.select_graph("sane")
        g.query("CREATE (:N {v: 1})")
        assert g.ro_query("MATCH (n:N) RETURN n.v").result_set == [[1]]

    def test_a_value_cut_mid_decode_is_refused(self):
        # The encoder writes 256000-byte chunks, one RDB string each, and a
        # short read surfaces where a chunk fails to load. A cut in the second
        # chunk or a later one stops the decoder part-way through the graph,
        # typically inside an entity's attributes.
        g = self.db.select_graph("big")
        create_node_range_index(g, "N", "v", sync=True)
        props = ", ".join(f"p{k}: 'value_{k}_' + toString(i)" for k in range(8))
        g.query(f"UNWIND range(1, 4000) AS i CREATE (:N {{v: i, {props}}})")
        g.query("MATCH (a:N) MATCH (b:N {v: a.v + 1}) CREATE (a)-[:R {w: a.v}]->(b)")
        body, version = _dump_body(self.conn, "big")
        self.conn.flushall()

        chunk = 256000
        assert len(body) > 4 * chunk
        for cut in range(chunk + chunk // 2, len(body) - 64, chunk):
            self.assert_refused("cut", reframe(body[:cut], version))

        self.conn.restore("big", 0, reframe(body, version))
        res = self.db.select_graph("big").ro_query("MATCH (n:N) RETURN count(n)")
        assert res.result_set == [[4000]]

    def test_a_virtual_key_cut_short_is_refused(self):
        # A graph saved across several keys has graphmeta keys besides its own
        # graphdata key. The two types share the decoder, and a DUMP retagged
        # as graphmeta reaches the graphmeta loader.
        body, version = self.small_graph()
        # <RDB_TYPE_MODULE_2><0x81><8-byte big-endian module type id>...
        assert body[:2] == b"\x07\x81"
        type_id = int.from_bytes(body[2:10], "big")
        encver = type_id & 1023
        assert type_id == module_type_id("graphdata", encver)
        meta = body[:2] + module_type_id("graphmeta", encver).to_bytes(8, "big") + body[10:]

        # Whole, the retagged value loads as a graphmeta key.
        self.conn.restore("meta", 0, reframe(meta, version))
        assert self.conn.type("meta") == "graphmeta"

        for cut in _cuts(len(meta)):
            self.assert_refused("cut", reframe(meta[:cut], version))


MALFORMED_GRAPH = "g"


def _build_malformed_fixture(db):
    """A small graph that has every part of the encoding the corruptions below
    damage: a range and a vector index, constraints, attributes of several
    types, a multi-edge (a tensor), and a deleted node and edge. C's fixture
    adds a CCH index, which this engine does not load."""
    g = db.select_graph(MALFORMED_GRAPH)
    create_node_range_index(g, "N", "v", sync=True)
    create_node_vector_index(g, "V", "e", dim=4, sync=True)
    g.query("CREATE (a:N {v: 1, s: 'one', a: [1, 2]}), (b:N {v: 2}), "
            "(c:N {v: 3}), (:V {e: vecf32([1, 2, 3, 4])}), "
            "(a)-[:R {w: 1}]->(b), (a)-[:R {w: 2}]->(b), (b)-[:R {w: 3}]->(c)")
    g.query("CREATE (:N {v: 4})-[:R {w: 4}]->(:N {v: 5})")
    g.query("MATCH (n:N {v: 4}) DETACH DELETE n")
    # Only active constraints are saved.
    create_unique_node_constraint(g, "N", "v", sync=True)
    create_mandatory_node_constraint(g, "N", "v", sync=True)


def _schema(gv, label):
    """The prefix (`node_schema[k]`) of the label named `label`."""
    names = [n[:-len(".name")] for n in gv.find(".name", label.encode() + b"\0")
             if n.startswith("node_schema[") and n.count(".") == 1]
    assert len(names) == 1, names
    return names[0]


def _property_of_type(gv, t):
    """The prefix (`node[k].property[p]`) of the first property of type `t`."""
    names = [n[:-len(".type")] for n in gv.find(".type", t)
             if ".property[" in n and ".element[" not in n]
    assert names, t
    return names[0]


def _attribute(gv, name):
    """The id of the attribute named `name`."""
    names = [n for n in gv.find("", name.encode() + b"\0") if n.startswith("attribute[")]
    assert len(names) == 1, names
    return int(names[0][len("attribute["):-1])


_INT_TYPES = {b"GrB_UINT64\0": 8, b"GrB_INT64\0": 8, b"GrB_UINT32\0": 4, b"GrB_INT32\0": 4}


def _int_vector(gv, part):
    """The prefix (`label_matrix[k].M.p`) of the first matrix array of component
    `part` (p, h, i, x, b) holding a multi-byte integer type, and that size."""
    for n, f in gv.fields.items():
        if n.endswith(f".{part}.type") and f.value in _INT_TYPES:
            v = n[:-len(".type")]
            if gv.fields[f"{v}.bytes"].value > 0:
                return v, _INT_TYPES[f.value]
    raise AssertionError(f"no integer matrix array .{part}")


def _id_limit(gv, kind):
    # Entity ids run below the header's live plus deleted count.
    f = gv.fields
    return f[f"{kind}_count"].value + f[f"deleted_{kind}_count"].value


def _unterminate(gv, name):
    """Overwrite the NUL that ends string field `name`; returns its size."""
    f = gv.fields[name]
    gv.set_bytes(f.off + f.size - 1, b"X")
    return f.size


# Each corruption damages one field of the healthy value and returns what the
# log line must say, or None where the refusal is all there is to check: the
# reader lost its place, and the reason is wherever it noticed.

def too_many_properties(gv):
    assert gv.fields["node[0].property_count"].value > 0
    gv.set_uint("node[0].property_count", 70000)
    return "declares 70000 attributes"


def vector_size(gv):
    p = _property_of_type(gv, T_VECTOR_F32)
    size = gv.fields[f"{p}.value"].size
    assert size % 4 == 0
    gv.set_length(f"{p}.value", size - 1)
    return "vector dim 4 exceeds its buffer"


def unknown_nested_value_type(gv):
    # An array element of a type no value has, its value removed.
    p = _property_of_type(gv, T_ARRAY)
    e = f"{p}.element[0]"
    assert gv.fields[f"{e}.type"].value == T_INT64
    gv.set_uint(f"{e}.type", 1 << 24)
    gv.remove_value(f"{e}.value")
    return f"unknown SIType tag: {1 << 24}"


def array_too_long(gv):
    # A length past what the value holds runs into the next field.
    p = _property_of_type(gv, T_ARRAY)
    assert gv.fields[f"{p}.length"].value > 0
    gv.set_uint(f"{p}.length", (1 << 28) + 1)
    return None


def unterminated_string_property(gv):
    names = [n[:-len(".value")] for n in gv.find(".value", b"one\0") if ".property[" in n]
    assert len(names) == 1, names
    assert gv.fields[f"{names[0]}.type"].value in (T_STRING, T_INTERN_STRING)
    size = _unterminate(gv, f"{names[0]}.value")
    return f"string of {size} bytes is not NUL-terminated"


def node_id_out_of_range(gv):
    limit = _id_limit(gv, "node")
    gv.set_uint("node[0].id", limit)
    return f"entity id {limit} is out of range"


def edge_id_out_of_range(gv):
    limit = _id_limit(gv, "edge")
    gv.set_uint("edge[0].id", limit)
    return f"entity id {limit} is out of range"


def deleted_nodes_buffer_size(gv):
    size = gv.fields["deleted_nodes"].size
    assert size == 8
    gv.set_length("deleted_nodes", size - 1)
    return "deleted entities buffer length mismatch"


def deleted_node_id_out_of_range(gv):
    limit = _id_limit(gv, "node")
    assert gv.fields["deleted_nodes"].size == 8
    gv.set_bytes(gv.fields["deleted_nodes"].off, limit.to_bytes(8, "little"))
    return f"deleted node id {limit} is beyond"


def deleted_edge_id_out_of_range(gv):
    limit = _id_limit(gv, "edge")
    assert gv.fields["deleted_edges"].size == 8
    gv.set_bytes(gv.fields["deleted_edges"].off, limit.to_bytes(8, "little"))
    return f"deleted edge id {limit} is beyond"


def duplicate_attribute_name(gv):
    # The second attribute renamed after the first (same length): every
    # attribute after it would have taken the id of the one before.
    a0, a1 = gv.fields["attribute[0]"], gv.fields["attribute[1]"]
    assert a0.size == a1.size and a0.value != a1.value
    gv.set_bytes(a1.off, a0.value)
    return "duplicate or out of order attribute name"


def unterminated_attribute_name(gv):
    size = _unterminate(gv, "attribute[0]")
    return f"string of {size} bytes is not NUL-terminated"


def duplicate_label(gv):
    # Label V renamed N.
    gv.set_bytes(gv.fields[f"{_schema(gv, 'V')}.name"].off, b"N")
    return "duplicate or out of order schema"


def schema_out_of_order(gv):
    s = _schema(gv, "N")
    assert gv.fields[f"{s}.id"].value == 0
    gv.set_uint(f"{s}.id", 7)
    return "duplicate or out of order schema"


def unknown_constraint_type(gv):
    gv.set_uint(f"{_schema(gv, 'N')}.constraint[0].type", 9)
    return "invalid constraint: unknown type"


def constraint_unknown_attribute(gv):
    gv.set_uint(f"{_schema(gv, 'N')}.constraint[0].attribute[0]", 99)
    return "invalid constraint: unknown attribute"


def constraint_without_attributes(gv):
    c = f"{_schema(gv, 'N')}.constraint[0]"
    assert gv.fields[f"{c}.attribute_count"].value == 1
    gv.set_uint(f"{c}.attribute_count", 0)
    gv.remove_value(f"{c}.attribute[0]")
    return "invalid constraint: bad attribute count"


def constraint_attribute_count_past_255(gv):
    # CREATE and DROP take at most 255 properties, and C keeps the count in a
    # byte: refused before any attribute is read.
    c = f"{_schema(gv, 'N')}.constraint[0]"
    assert gv.fields[f"{c}.attribute_count"].value == 1
    gv.set_uint(f"{c}.attribute_count", 256)
    return "invalid constraint: bad attribute count 256"


def constraint_attribute_twice(gv):
    # CREATE refuses a property named twice, and DROP could not name such a
    # constraint.
    c = f"{_schema(gv, 'N')}.constraint[0]"
    assert gv.fields[f"{c}.attribute_count"].value == 1
    gv.set_uint(f"{c}.attribute_count", 2)
    gv.insert_uint_after(f"{c}.attribute[0]", gv.fields[f"{c}.attribute[0]"].value)
    return "listed twice"


def constraint_attribute_wraps(gv):
    # Narrowed to 16 bits it would be the healthy attribute.
    name = f"{_schema(gv, 'N')}.constraint[0].attribute[0]"
    gv.set_uint(name, (1 << 16) + gv.fields[name].value)
    return "invalid constraint: unknown attribute"


def unique_constraint_without_index(gv):
    # The unique constraint moved to an attribute no range index covers.
    s = _schema(gv, "N")
    unique = [n[:-len(".type")] for n in gv.find(".type", 0)   # unique
              if n.startswith(f"{s}.constraint[")]
    assert len(unique) == 1, unique
    gv.set_uint(f"{unique[0]}.attribute[0]", _attribute(gv, "s"))
    return "invalid constraint: missing supporting exact-match index"


def duplicate_constraint(gv):
    # The mandatory constraint turned into a second unique one.
    s = _schema(gv, "N")
    t0 = gv.fields[f"{s}.constraint[0].type"].value
    assert gv.fields[f"{s}.constraint[1].type"].value != t0
    gv.set_uint(f"{s}.constraint[1].type", t0)
    return "invalid constraint: duplicate"


def unsupported_index_language(gv):
    f = gv.fields[f"{_schema(gv, 'N')}.index.language"]
    assert f.value == b"english\0"
    gv.set_bytes(f.off + 6, b"X")
    return "unsupported index language"


def invalid_index_field_type(gv):
    gv.set_uint(f"{_schema(gv, 'N')}.index.field[0].type", 0x80)
    return "invalid index field type 0x80"


def invalid_vector_metric(gv):
    name = f"{_schema(gv, 'V')}.index.field[0].similarity"
    assert gv.fields[name].value == 0   # euclidean
    gv.set_uint(name, 9)
    return "unknown similarity function 9"


def label_count_disagrees_with_schema(gv):
    # C caps the label count; here there is no cap, and the header has to
    # agree with the labels the schema lists.
    n = gv.fields["label_count"].value
    assert n > 0
    gv.set_uint("label_count", (1 << 16) + 1)
    return f"the header declares {(1 << 16) + 1} labels but the schema has {n}"


def relation_count_past_the_payload(gv):
    # One multi-edge flag per relationship type: more types than flags runs
    # into the fields after them.
    assert gv.fields["relation_count"].value > 0
    gv.set_uint("relation_count", (1 << 16) + 1)
    return None


def label_matrix_unknown_label(gv):
    # Label matrices come one per label in id order: an id that is not the
    # matrix's place, here out of range, breaks that order.
    gv.set_uint("label_matrix[0].label", 99)
    return "label matrix out of order"


def label_matrix_negative_label(gv):
    # -1 as C's signed 32-bit LabelID.
    gv.set_uint("label_matrix[0].label", 0xFFFFFFFF)
    return "label matrix out of order"


def label_matrix_missing(gv):
    # The last label matrix dropped and the count adjusted: well formed, one short.
    n = gv.fields["label_matrix_count"].value
    assert n == gv.fields["label_count"].value
    gv.set_uint("label_matrix_count", n - 1)
    gv.remove_values(f"label_matrix[{n - 1}].label", f"label_matrix[{n - 1}].DM.b.handling")
    return f"{n - 1} label matrices for {n} labels"


def label_matrix_twice(gv):
    # A second matrix claiming label 0 lands where label 1's belongs.
    assert gv.fields["label_matrix[0].label"].value == 0
    gv.set_uint("label_matrix[1].label", 0)
    return "label matrix out of order"


def relation_matrix_out_of_order(gv):
    assert gv.fields["relation_matrix[0].relation"].value == 0
    gv.set_uint("relation_matrix[0].relation", 5)
    return "relation matrix out of order"


def relation_matrix_id_wraps(gv):
    # Narrowed to 32 bits it would be 0, the healthy id.
    assert gv.fields["relation_matrix[0].relation"].value == 0
    gv.set_uint("relation_matrix[0].relation", 1 << 32)
    return "relation matrix out of order"


def tensor_out_of_range(gv):
    gv.set_uint("tensor[0].i", 1 << 40)
    return "Tensor decode"


def tensor_blob(gv):
    gv.set_bytes(gv.fields["tensor[0].blob"].off, b"\xff" * 8)
    return "GxB_Vector_deserialize refused"


def matrix_vector_size(gv):
    name = "label_matrix[0].M.x.bytes"
    gv.set_uint(name, gv.fields[name].value + 8)
    return "does not match buffer length"


def matrix_container_size(gv):
    name = "label_matrix[0].M.container"
    gv.set_length(name, gv.fields[name].size - 8)
    return "container buffer too small"


def matrix_vector_entries_overflow(gv):
    # Entries times the type size wraps to 0, which GraphBLAS's own size check
    # accepts.
    v, size = _int_vector(gv, "i")
    gv.set_uint(f"{v}.entries", (1 << 64) // size)
    return "corrupt matrix structure"


def unknown_matrix_type(gv):
    v, _ = _int_vector(gv, "p")
    f = gv.fields[f"{v}.type"]
    gv.set_bytes(f.off + 4, b"X")
    return "has type GrB_X"


def unexpected_value_type(gv):
    gv.set_tag("node_count", 0x7F)
    return "expected type tag 4, got 127"


def buffer_length_overrun(gv):
    gv.set_length("graph_name", 1 << 32)
    return f"need {1 << 32} bytes"


def unknown_payload_type(gv):
    gv.set_uint("payload[0].type", 99)
    return "unknown encode state: 99"


def too_many_payloads(gv):
    assert gv.fields["payload_count"].value > 0
    gv.set_uint("payload_count", (1 << 16) + 1)
    return None


MALFORMED = [
    too_many_properties, vector_size, unknown_nested_value_type, array_too_long,
    unterminated_string_property, node_id_out_of_range, edge_id_out_of_range,
    deleted_nodes_buffer_size, deleted_node_id_out_of_range, deleted_edge_id_out_of_range,
    duplicate_attribute_name, unterminated_attribute_name, duplicate_label,
    schema_out_of_order, unknown_constraint_type, constraint_unknown_attribute,
    constraint_without_attributes, constraint_attribute_count_past_255,
    constraint_attribute_twice, constraint_attribute_wraps, unique_constraint_without_index, duplicate_constraint,
    unsupported_index_language, invalid_index_field_type, invalid_vector_metric,
    label_count_disagrees_with_schema, relation_count_past_the_payload,
    label_matrix_unknown_label, label_matrix_negative_label, label_matrix_missing,
    label_matrix_twice, relation_matrix_out_of_order, relation_matrix_id_wraps,
    tensor_out_of_range, tensor_blob, matrix_vector_size, matrix_container_size,
    matrix_vector_entries_overflow, unknown_matrix_type, unexpected_value_type,
    buffer_length_overrun, unknown_payload_type, too_many_payloads,
]


class testRdbMalformed():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(moduleArgs="CMD_INFO no")
        cls.conn = cls.env.getConnection()
        _build_malformed_fixture(cls.db)
        cls.body, cls.version = _dump_body(cls.conn, MALFORMED_GRAPH)
        cls.conn.flushall()

    def teardown_method(self):
        self.conn.flushall()

    def value(self):
        """A fresh, parsed copy of the healthy value (after its type byte)."""
        return GraphValue(self.body, 1)

    def test_the_intact_value_restores(self):
        # The walker accounts for every byte of the healthy value, and the
        # value restores: every corruption starts from a valid payload.
        gv = self.value()
        assert gv.fields["graph_name"].value == b"g\0"
        self.conn.restore("ok", 0, reframe(gv.buf, self.version))
        res = self.db.select_graph("ok").ro_query("MATCH (n) RETURN count(n)")
        assert res.result_set == [[5]]

    @pytest.mark.parametrize("corrupt", MALFORMED, ids=lambda f: f.__name__)
    def test_a_corrupted_value_is_refused(self, corrupt):
        gv = self.value()
        reason = corrupt(gv)
        lines = _restore_refused(self.env, self.conn, "bad", reframe(gv.buf, self.version))
        if lines is None:
            pytest.skip("no server log to read the reason from")
        assert len(lines) == 1, lines
        assert f"{FAILED} 'bad': " in lines[0]
        if reason is not None:
            assert reason in lines[0], lines[0]

    @pytest.mark.parametrize("key, shown", [
        (b"bad\0key", "bad\\0key"),
        (b"bad%s%s%s%s%n", "bad%s%s%s%s%n"),
        (b"bad\nkey", "bad\\nkey"),
    ], ids=["nul", "printf", "line_break"])
    def test_a_refused_key_name_is_logged_as_text(self, key, shown):
        # RedisModule_Log takes the message as its printf format, and as a C
        # string. The key's name is the client's, so it is escaped there: it
        # can neither abort the server (a NUL), run a directive (%n) nor start
        # a log record of its own (a line break).
        gv = self.value()
        duplicate_label(gv)
        lines = _restore_refused(self.env, self.conn, key, reframe(gv.buf, self.version))
        if lines is None:
            pytest.skip("no server log to read the reason from")
        assert len(lines) == 1, lines
        assert f"{FAILED} '{shown}': " in lines[0], lines[0]

    def test_a_null_attribute_is_dropped_not_refused(self):
        # C refuses an attribute stored as NULL ("invalid property value
        # type"). This engine loads the entity without it: a C replica writes
        # one when it applies the removal of an attribute the entity does not
        # have (#4111), and that replica's RDB has to load.
        gv = self.value()
        p = _property_of_type(gv, T_INT64)
        node = p[:p.index(".")]
        node_id = gv.fields[f"{node}.id"].value
        attr = gv.fields[f"attribute[{gv.fields[f'{p}.attribute'].value}]"].value[:-1].decode()
        gv.set_uint(f"{p}.type", T_NULL)
        gv.remove_value(f"{p}.value")

        g = self.db.select_graph("ok")
        node = f"MATCH (n) WHERE id(n) = {node_id} RETURN properties(n)"
        self.conn.restore("ok", 0, reframe(self.value().buf, self.version))
        want = g.ro_query(node).result_set[0][0]
        assert attr in want, want
        del want[attr]
        self.conn.delete("ok")

        # The node keeps every other attribute, with its value.
        self.conn.restore("ok", 0, reframe(gv.buf, self.version))
        assert g.ro_query(node).result_set == [[want]]
        assert g.ro_query("MATCH (n) RETURN count(n)").result_set == [[5]]


# ──── A damaged dump.rdb at startup ─────────────────────────────────────────
#
# Loading it ends in the server's own exit, with the reason in its log, never
# in a crash. The file is loaded by a server of the test's own
# (`start_local_server`): DEBUG RELOAD cannot stand in for a startup load, as
# the server treats a load a client asked for like a RESTORE (it replies and
# keeps going). So these run where the binary and module are local, like
# testRdbLoadRefusesCch.

def _save_graph_rdb(conn):
    """SAVE and return the file. The env runs with CMD_INFO off, so the file
    holds graph keys only: the walker reads module values and nothing else."""
    assert {conn.type(k) for k in conn.keys("*")} <= {"graphdata"}
    conn.config_set("rdbcompression", "no")
    try:
        conn.save()
    finally:
        conn.config_set("rdbcompression", "yes")
    with open(_rdb_path(conn), "rb") as f:
        return f.read()


def _rdb_path(conn):
    return os.path.join(conn.config_get("dir")["dir"],
                        conn.config_get("dbfilename")["dbfilename"])


def _start_on_rdb(rdb):
    """Start a server on `rdb` and wait for it to exit: (exit code, log)."""
    with tempfile.TemporaryDirectory() as workdir:
        with open(os.path.join(workdir, "dump.rdb"), "wb") as f:
            f.write(rdb)
        proc, log = start_local_server(workdir, listen=True)
        return wait_for_exit(proc, 60), read_log(log)


def _assert_short_read_exit(rdb):
    """A file that ends inside a graph value: the server reports the short read
    and exits with 1, and the module adds nothing."""
    exit_code, log = _start_on_rdb(rdb)
    tail = f"exit code {exit_code}: " + log[-2000:]
    assert exit_code == 1, tail
    assert "Short read" in log or "Unexpected EOF" in log, tail
    assert FAILED not in log, tail


def _assert_truncated_load(conn, module_type):
    """Cut the saved file halfway through the first value of `module_type`."""
    rdb = _save_graph_rdb(conn)
    values = [v for v in rdb_module_values(rdb) if v[1] == module_type]
    assert values
    _, _, start, end = values[0]
    _assert_short_read_exit(rdb[:(start + end) // 2])


def _skip_unless_local():
    if os.getenv("FALKORDB_TEST_IMAGE") or uses_existing_service():
        pytest.skip("reads the server's files from the local filesystem, which a "
                    "container or an existing server need not share")
    if SANITIZER:
        pytest.skip("the loading server exits under test; sanitizers report on exit")


class testRdbLoadDamagedFile():
    @classmethod
    def setup_class(cls):
        _skip_unless_local()
        cls.env, cls.db = Env(moduleArgs="CMD_INFO no")
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        self.conn.flushall()

    def test_a_graph_key_cut_short_exits(self):
        _build_malformed_fixture(self.db)
        _assert_truncated_load(self.conn, "graphdata")

    def test_a_large_graph_cut_short_exits(self):
        # The graph is saved in 256000-byte chunks: a cut at 80% of the file
        # fails the load part-way through the graph, after several chunks.
        g = self.db.select_graph(MALFORMED_GRAPH)
        create_node_range_index(g, "N", "v", sync=True)
        props = ", ".join(f"p{k}: 'value_{k}_' + toString(i)" for k in range(8))
        g.query(f"UNWIND range(1, 8000) AS i CREATE (:N {{v: i, {props}}})")
        g.query("MATCH (a:N) MATCH (b:N {v: a.v + 1}) CREATE (a)-[:R {w: a.v}]->(b)")

        rdb = _save_graph_rdb(self.conn)
        values = [v for v in rdb_module_values(rdb) if v[1] == "graphdata"]
        assert len(values) == 1
        _, _, start, _ = values[0]
        chunks = GraphValue(rdb, start, parse=False).chunks
        assert len(chunks) >= 8

        cut = len(rdb) * 8 // 10
        inside = [i for i, (_, d, e) in enumerate(chunks) if d <= cut < e]
        assert len(inside) == 1 and inside[0] > 0, inside
        _assert_short_read_exit(rdb[:cut])

    def test_a_malformed_graph_key_exits(self):
        _build_malformed_fixture(self.db)
        rdb = _save_graph_rdb(self.conn)
        values = [v for v in rdb_module_values(rdb) if v[1] == "graphdata"]
        assert len(values) == 1
        _, _, start, _ = values[0]

        # The index language damaged, and the file's checksum stamped again so
        # the load fails on the graph, not on the checksum.
        gv = GraphValue(rdb, start)
        f = gv.fields[f"{_schema(gv, 'N')}.index.language"]
        assert f.value == b"english\0"
        gv.set_bytes(f.off + 6, b"X")
        bad = bytes(gv.buf[:-8])
        bad += crc64(bad).to_bytes(8, "little")

        # After a failed load the server runs its RDB check and exits with its
        # verdict, which looks at a module value's framing only: a well-framed
        # value the module refused exits 0. What matters is that the server
        # exited by itself (no signal, no hang), after our line.
        exit_code, log = _start_on_rdb(bad)
        assert exit_code is not None and exit_code >= 0, f"exit code {exit_code}: {log[-2000:]}"
        ours = log.find(f"{FAILED} '{MALFORMED_GRAPH}': unsupported index language")
        assert ours > -1, log[-2000:]
        assert "not able to load" in log[ours:], log[-2000:]


class testRdbLoadDamagedVirtualKey():
    @classmethod
    def setup_class(cls):
        _skip_unless_local()
        # 10 entities a key: the graph is saved across several keys.
        cls.env, cls.db = Env(moduleArgs="CMD_INFO no VKEY_MAX_ENTITY_COUNT 10",
                              enableDebugCommand=True)
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        self.conn.flushall()

    def test_a_virtual_key_cut_short_exits(self):
        self.db.select_graph(MALFORMED_GRAPH).query(
            "UNWIND range(1, 100) AS i CREATE (:N {v: i})")
        _assert_truncated_load(self.conn, "graphmeta")

    def test_a_damaged_key_of_a_split_graph_exits(self):
        # The server checks the file again, inside the read that failed: the module
        # must not wait there for a lock it holds while it reads.
        self.db.select_graph(MALFORMED_GRAPH).query(
            f"UNWIND range(1, 100) AS i CREATE (:N {{v: '{'x' * 60000}' + toString(i)}})")
        rdb = bytearray(_save_graph_rdb(self.conn))
        _, _, start, _ = rdb_module_values(rdb)[0]
        chunks = GraphValue(rdb, start, parse=False).chunks
        assert len(chunks) > 1
        rdb[chunks[1][0]] = 0xC5                # a string encoding that does not exist
        exit_code, log = _start_on_rdb(bytes(rdb))
        assert exit_code == 1, f"exit code {exit_code}: {log[-2000:]}"

    def test_a_failed_load_leaves_no_graph_half_built(self):
        # A load assembles a graph saved across keys as its keys arrive. When
        # the load fails part-way, what it assembled has to go with it: the
        # next load of the same graph (a replica retrying its sync) otherwise
        # decoded its keys into the half-built one.
        g = self.db.select_graph(MALFORMED_GRAPH)
        g.query("UNWIND range(1, 100) AS i CREATE (:N {v: i})")
        rdb = _save_graph_rdb(self.conn)
        values = rdb_module_values(rdb)
        assert len(values) == 10, [v[:2] for v in values]
        path = _rdb_path(self.conn)

        # One file ends inside the second key: the module refuses that key.
        # One ends right after the first: the module refuses nothing, and the
        # server fails reading the next key. One ends after the last key: the
        # graph is whole, and only the end of the file is missing.
        _, _, start, end = values[1]
        whole = values[-1][3]
        # Virtual keys have generated names, so the graph's own key can be
        # anywhere among them in the file.
        main = [v[3] for v in values if v[0] == MALFORMED_GRAPH.encode()]
        assert len(main) == 1, [v[:2] for v in values]
        main_end = main[0]
        for cut in ((start + end) // 2, values[0][3] + 1, whole):
            with open(path, "wb") as f:
                f.write(rdb[:cut])
            # A load a client asked for replies instead of exiting, and keeps
            # the keys it loaded.
            with pytest.raises(ResponseError):
                self.conn.execute_command("DEBUG", "RELOAD", "NOSAVE")
            assert self.conn.ping()
            # No virtual key outlives the failed load: the graph's own key is
            # the only one left, if the load read it.
            if cut < main_end:
                assert self.conn.keys("*") == [], cut
            else:
                assert self.conn.keys("*") == [MALFORMED_GRAPH], cut
                res = g.ro_query("MATCH (n:N) RETURN count(n), sum(n.v)")
                if cut == whole:
                    # Every key of the graph loaded: it is installed like a
                    # graph saved in one key, not left an empty placeholder.
                    assert res.result_set == [[100, 5050]]
                else:
                    # It did not: nothing of it is published.
                    assert res.result_set == [[0, 0]], cut

            with open(path, "wb") as f:
                f.write(rdb)
            self.conn.execute_command("DEBUG", "RELOAD", "NOSAVE")
            res = g.ro_query("MATCH (n:N) RETURN count(n), sum(n.v)")
            assert res.result_set == [[100, 5050]], cut
            assert self.conn.keys("*") == [MALFORMED_GRAPH]


# ──── A graph saved by C outside database 0 ─────────────────────────────────

class testRdbLoadVirtualKeysInDatabase0():
    """C saves a graph's virtual keys in database 0, whichever database holds the
    graph; this module saves them next to the graph. The files here hold the
    slices this module saved, under keys placed where C puts them."""

    NODES = 100
    KEYS = 10

    @classmethod
    def setup_class(cls):
        _skip_unless_local()
        # 10 entities a key: the graphs are saved across several keys.
        cls.env, cls.db = Env(moduleArgs="CMD_INFO no VKEY_MAX_ENTITY_COUNT 10",
                              enableDebugCommand=True)
        cls.db0 = cls.env.getConnection()
        cls.db1 = redis.Redis(connection_pool=redis.ConnectionPool(
            **{**cls.db0.connection_pool.connection_kwargs, "db": 1}))

    def teardown_method(self):
        self.db0.flushall()

    def create(self, conn, first, last):
        conn.execute_command(
            "GRAPH.QUERY", "g", f"UNWIND range({first}, {last}) AS i CREATE (:N {{v: i}})")

    def slices(self, first=1, last=NODES):
        """The slices of a graph `g` with nodes `first` to `last`, in the order they are
        saved in. The rest of the file, before and after its keys, is kept for `load`."""
        self.db0.flushall()
        self.create(self.db0, first, last)
        rdb = _save_graph_rdb(self.db0)
        values = rdb_module_values(rdb)
        self.head = rdb[:rdb.index(b"\xfe\x00\xfb")]
        self.tail = rdb[values[-1][3]:-8]
        # A value starts with its module type id, 9 bytes, which `key` writes.
        return [rdb[start + 9:end] for _, _, start, end in values]

    @staticmethod
    def key(name, graph_slice):
        """The record of key `name` holding `graph_slice`: the graph's own key when
        it has the graph's name, a virtual key otherwise."""
        type_id = module_type_id("graphdata" if name == "g" else "graphmeta", 20)
        return (b"\x07" + rdb_len_bytes(len(name)) + name.encode()
                + b"\x81" + type_id.to_bytes(8, "big") + graph_slice)

    def virtual(self, slices, prefix="c"):
        return [self.key(f"{{g}}g_{prefix}{i}", s) for i, s in enumerate(slices)]

    def load(self, *databases):
        """Load a file holding `databases`: for each its number and its keys."""
        rdb = self.head
        for db, keys in databases:
            rdb += b"\xfe" + bytes([db]) + b"".join(keys)
        rdb += self.tail
        with open(_rdb_path(self.db0), "wb") as f:
            f.write(rdb + crc64(rdb).to_bytes(8, "little"))
        self.db0.execute_command("DEBUG", "RELOAD", "NOSAVE")

    def nodes(self, conn):
        # A node whose slice is missing can still be there, without its value.
        return conn.execute_command(
            "GRAPH.RO_QUERY", "g",
            "MATCH (n:N) RETURN count(n), count(DISTINCT n.v), min(n.v), max(n.v)")[1]

    def test_a_graph_in_another_database_loads(self):
        slices = self.slices()
        assert len(slices) == self.KEYS
        self.load((0, self.virtual(slices[:-1])), (1, [self.key("g", slices[-1])]))
        assert self.nodes(self.db1) == [[100, 100, 1, 100]]
        assert self.db1.keys("*") == ["g"]
        assert self.db0.keys("*") == []

        # It takes writes, and is saved whole from there on.
        self.create(self.db1, 101, 101)
        self.db0.execute_command("DEBUG", "RELOAD")
        assert self.nodes(self.db1) == [[101, 101, 1, 101]]

    def test_a_graph_of_the_same_name_in_database_0_keeps_its_own_data(self):
        # One saved in a single key, then one saved across keys like the graph of
        # database 1: its own key comes first, and its last slice completes it.
        for last in (1005, 1030):
            other = self.slices(1001, last)
            slices = self.slices()
            in_db_0 = [self.key("g", other[0])] + self.virtual(other[1:], "other")
            self.load((0, in_db_0 + self.virtual(slices[:-1])),
                      (1, [self.key("g", slices[-1])]))
            assert self.nodes(self.db0) == [[last - 1000, last - 1000, 1001, last]]
            assert self.nodes(self.db1) == [[100, 100, 1, 100]]

    def test_virtual_keys_c_left_in_the_database_of_the_graph_are_ignored(self):
        # C loads a file this module saved, and deletes virtual keys in database 0
        # only. The ones next to the graph are saved again, and take slices after
        # C's own virtual keys did: the last slice, then the first ones again.
        slices = self.slices()
        again = slices[-1:] + slices[:-1]
        for left_over in (4, self.KEYS - 1):    # C may split the graph differently
            for own in (0, 2, left_over):       # where the graph's own key comes
                keys = self.virtual(again[:left_over + 1], "left")
                keys[own] = self.key("g", again[own])
                self.load((0, self.virtual(slices[:-1])), (1, keys))
                assert self.nodes(self.db1) == [[100, 100, 1, 100]], (left_over, own)
                assert self.db1.keys("*") == ["g"]
                assert self.db0.keys("*") == []


    def test_copies_c_left_of_a_deleted_graph_are_ignored(self):
        # When C deleted the graph and created it again, each virtual key left next to
        # it holds the whole old graph.
        old = self.slices(1001, 1005)
        assert len(old) == 1
        slices = self.slices()
        left = self.virtual(old * 4, "left")
        self.load((0, self.virtual(slices[:-1])),
                  (1, left[:2] + [self.key("g", slices[-1])] + left[2:]))
        assert self.nodes(self.db1) == [[100, 100, 1, 100]]
        assert self.db1.keys("*") == ["g"]
        assert self.db0.keys("*") == []

    def test_a_graph_with_a_missing_key_fails_the_load(self):
        slices = self.slices()
        own = self.key("g", slices[-1])
        virtual = self.virtual(slices[:-1])
        for databases in ([(0, virtual[:-1]), (1, [own])],      # as C saves it
                          [(1, virtual[:-1] + [own])]):         # as this module does
            offset = _log_size(self.env)
            with pytest.raises(ResponseError):
                self.load(*databases)
            log = _log_since(self.env, offset)
            assert f"{FAILED} 'g': 1 of its 10 keys are missing (database 1)" in log, log

        # What the refused loads began does not get into the next one.
        self.load((0, virtual), (1, [own]))
        assert self.nodes(self.db1) == [[100, 100, 1, 100]]

    def test_a_missing_key_in_database_0_does_not_reach_a_graph_of_the_same_name(self):
        # Both graphs have 10 keys, so either could be counted whole with a slice
        # of the other. The one in database 0 lacks its last.
        other = self.slices(1001, 1100)
        slices = self.slices()
        offset = _log_size(self.env)
        with pytest.raises(ResponseError):
            self.load((0, [self.key("g", other[0])] + self.virtual(other[1:-1])),
                      (1, self.virtual(slices[-1:] + slices[1:-1]) + [self.key("g", slices[0])]))
        log = _log_since(self.env, offset)
        assert f"{FAILED} 'g': 1 of its 10 keys are missing (database 0)" in log, log

    def _dump_keys(self, conn, first, last):
        """Dump every key of a graph `g`, then empty the server: (own, virtual)."""
        self.db0.flushall()
        self.create(conn, first, last)
        assert self.db0.execute_command("GRAPH.DEBUG", "AUX", "START") == 1
        dumps = {k: conn.dump(k) for k in conn.keys("*")}
        assert self.db0.execute_command("GRAPH.DEBUG", "AUX", "END") == 0
        self.db0.flushall()
        return ("g", dumps.pop("g")), list(dumps.items())

    def test_a_key_restored_before_the_load_is_not_part_of_it(self):
        # A client restored one key of a graph and never the others.
        slices = self.slices()
        _, virtual = self._dump_keys(self.db1, 1, 100)
        name, dump = virtual[0]
        self.db1.restore(name, 0, dump)
        self.load((1, [self.key("g", slices[0])] + self.virtual(slices[1:])))
        assert self.nodes(self.db1) == [[100, 100, 1, 100]]

    def test_keys_restored_by_a_client_stay_in_their_database(self):
        # A client moves a graph `g` in each of two databases, key by key, and
        # restores a key of database 1 while the graph of database 0 lacks one.
        own_0, virtual_0 = self._dump_keys(self.db0, 1, 30)
        own_1, virtual_1 = self._dump_keys(self.db1, 1001, 1030)
        # The file loaded before that says nothing about these keys.
        self.load((0, [self.key("g", s) for s in self.slices(1, 5)]))
        self.db0.flushall()
        for conn, keys in ((self.db0, virtual_0), (self.db1, [own_1] + virtual_1),
                           (self.db0, [own_0])):
            for name, dump in keys:
                conn.restore(name, 0, dump)
        assert self.db0.execute_command("GRAPH.DEBUG", "AUX", "END") == 0
        assert self.nodes(self.db0) == [[30, 30, 1, 30]]
        assert self.nodes(self.db1) == [[30, 30, 1001, 1030]]
