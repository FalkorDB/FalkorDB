"""A differential history checker for MVCC and the native index's background build.

A run drives one graph (the *live* graph) with concurrent clients and records what each saw:

- queued writers, which on a graph with no Fulltext or Vector index run beside the readers and
  publish under the GIL;
- an inline writer, whose writes run on the main thread in MULTI and so overtake the queued ones,
  which then find their version stale and run again;
- a DDL client, which creates and drops native indexes (and, if asked, a Fulltext index, which
  turns the lock back on) while the background builder builds them in small batches
  (`GRAPH.DEBUG INDEX_BUILD`);
- readers, whose queries an index serves once it is built, and a scan answers while it is
  building;
- a long reader, whose query counts the graph twice, far apart, inside one snapshot.

Once the required outcomes are reached the DDL client creates every index and the writers keep
going until all are built, so the run ends with indexes built start to end under writes. Then
every entry of every index is read through it, value by value over each domain, and compared with
the shadow's scan: a stale, missing, or duplicate entry shows there even if no read hit it.

Every successful write reports the version it committed, and every write commits one, so the
writes are totally ordered by version. Every read reports the version it read. The oracle replays
the writes, in version order, one at a time, on a *shadow* graph that has no index, and at each
version some read saw runs that read there too. A read must equal its replay: the same rows at the
same version, served by an index or not. The final states must match too, and so must every write's
counts. No expected result is written by hand, so any query and any write can join the workload.

A run that never reached the interleavings it is about proves nothing, and timing decides whether
it reaches them. So the run goes on until the server's outcome counters (`GRAPH.DEBUG MVCC_STATS`)
show every required outcome, or it fails.

It catches real bugs: each of these, put into the engine by hand, failed both history tests on
every seed tried (3 each): a stale writer version published (a lost update); a build batch that
skips catching up on the writers' changes, or that drops what it read when it lands in a newer
version; a writer's index removals dropped; a concurrent publish that skips the batches published
since its fork (the build then never finishes under writes).

A failing run prints its seed; `MVCC_SEED=<seed>` makes the same workload (the interleaving is the
server's). The history is written to `mvcc-history-<seed>.json`.
"""

import asyncio
import json
import os
import random
import struct
import time

from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.backoff import NoBackoff
from redis.exceptions import ResponseError
from redis.retry import Retry

# Write counts compared between a live write and its replay.
COUNT_KEYS = (
    "Nodes created",
    "Nodes deleted",
    "Relationships created",
    "Relationships deleted",
    "Properties set",
    "Properties removed",
    "Labels added",
    "Labels removed",
)

STRINGS = [f"s{i:02d}" for i in range(24)]


def env_int(name, default):
    return int(os.environ.get(name, default))


def literal(v):
    """A Cypher literal for a parameter value."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(literal(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {literal(x)}" for k, x in v.items()) + "}"
    raise TypeError(v)


def with_params(query, params):
    if not params:
        return query
    return "CYPHER " + " ".join(f"{k}={literal(v)}" for k, v in params.items()) + " " + query


def parse_reply(reply):
    """(rows, version, counts) of a GRAPH.QUERY reply."""
    stats = reply[-1]
    rows = reply[1] if len(reply) == 3 else []
    version = None
    counts = {}
    for line in stats:
        name, _, value = line.partition(": ")
        if name == "Graph version":
            version = int(value)
        elif name in COUNT_KEYS:
            counts[name] = int(value)
    return rows, version, counts


def canonical(rows):
    """Rows as an order-free value: every read here returns a set of rows."""
    return sorted((json.dumps(r) for r in rows))


def no_retry_client(host, port, cls=Redis):
    # No retries: a retried write would be applied twice and the history would hold it once.
    return cls(host=host, port=port, decode_responses=True, socket_timeout=120,
               socket_connect_timeout=5, retry=Retry(NoBackoff(), 0))


# --------------------------------------------------------------------------------------------
# The workload
# --------------------------------------------------------------------------------------------

# Native index specs the DDL client creates and drops: (kind, create, drop).
INDEX_SPECS = [
    ("range", "CREATE INDEX FOR (n:P) ON (n.v)", "DROP INDEX FOR (n:P) ON (n.v)"),
    ("string", "CREATE INDEX FOR (n:P) ON (n.s)", "DROP INDEX FOR (n:P) ON (n.s)"),
    ("array", "CREATE INDEX FOR (n:P) ON (n.arr)", "DROP INDEX FOR (n:P) ON (n.arr)"),
    ("geo", "CREATE INDEX FOR (n:P) ON (n.loc)", "DROP INDEX FOR (n:P) ON (n.loc)"),
    ("label2", "CREATE INDEX FOR (n:Q) ON (n.v)", "DROP INDEX FOR (n:Q) ON (n.v)"),
    ("edge", "CREATE INDEX FOR ()-[r:R]-() ON (r.w)", "DROP INDEX FOR ()-[r:R]-() ON (r.w)"),
]
FULLTEXT_SPEC = ("fulltext", "CREATE FULLTEXT INDEX FOR (n:P) ON (n.s)",
                 "DROP FULLTEXT INDEX FOR (n:P) ON (n.s)")
# A second field on the label's Fulltext index: adding it shares the index's spec with the version
# before, dropping it builds a new spec. Its values are no text; what is exercised is the DDL.
# `k`, because the DDL client of `INDEX_SPECS` keeps native indexes on the other attributes, and
# an attribute indexed twice by one kind is refused.
FULLTEXT_FIELD_SPEC = ("fulltext field", "CREATE FULLTEXT INDEX FOR (n:P) ON (n.k)",
                       "DROP FULLTEXT INDEX FOR (n:P) ON (n.k)")

DUMP_NODES = ("MATCH (n:P) RETURN n.k, n.v, n.s, n.arr, n.loc, n.f, 'Q' IN labels(n)")
DUMP_EDGES = "MATCH (a)-[r:R]->(b) RETURN r.ek, r.w, a.k, b.k"
CHECKSUM = "MATCH (n:P) RETURN count(n), sum(n.k * 1000003 + coalesce(n.v, 0))"
# The bulk writer's nodes, by batch: a label no other write or read touches.
BULK_COUNT = "MATCH (b:B) RETURN b.batch, count(b)"


def bulk_token(batch, size):
    """A GRAPH.BULK node token: `size` nodes :B {batch, j}, both BI_LONG."""
    return b"B\0" + struct.pack("=I", 2) + b"batch\0j\0" + b"".join(
        struct.pack("=BqBq", 4, batch, 4, j) for j in range(size))

# Reads: (id, query, params maker, served by an index once one is built).
READS = [
    ("dump", DUMP_NODES, lambda w, r: {}, False),
    ("edges", DUMP_EDGES, lambda w, r: {}, False),
    ("v_range", "MATCH (n:P) WHERE n.v >= $lo AND n.v < $hi RETURN n.k",
     lambda w, r: (lambda lo: {"lo": lo, "hi": lo + r.randrange(1, 30)})(r.randrange(-5, 120)), True),
    ("v_eq", "MATCH (n:P) WHERE n.v = $x RETURN n.k", lambda w, r: {"x": r.randrange(0, 120)}, True),
    ("v_in", "MATCH (n:P) WHERE n.v IN $xs RETURN n.k",
     lambda w, r: {"xs": [r.randrange(0, 120) for _ in range(3)]}, True),
    ("s_eq", "MATCH (n:P) WHERE n.s = $s RETURN n.k", lambda w, r: {"s": r.choice(STRINGS)}, True),
    ("s_prefix", "MATCH (n:P) WHERE n.s STARTS WITH $p RETURN n.k",
     lambda w, r: {"p": r.choice(STRINGS)[:2]}, False),
    ("arr_has", "MATCH (n:P) WHERE $x IN n.arr RETURN n.k", lambda w, r: {"x": r.randrange(0, 25)}, True),
    ("geo_near", "MATCH (n:P) WHERE distance(n.loc, point({latitude: $lat, longitude: $lon})) < $d "
     "RETURN n.k",
     lambda w, r: {"lat": r.randrange(-100, 100) / 100, "lon": r.randrange(-100, 100) / 100,
                   "d": r.randrange(5_000, 60_000)}, True),
    ("q_range", "MATCH (n:Q) WHERE n.v > $lo RETURN n.k", lambda w, r: {"lo": r.randrange(0, 100)}, True),
    ("edge_range", "MATCH (a:P)-[r:R]->(b:P) WHERE r.w >= $lo AND r.w < $hi RETURN r.ek, a.k, b.k",
     lambda w, r: (lambda lo: {"lo": lo, "hi": lo + r.randrange(1, 40)})(r.randrange(0, 100)), True),
    ("conj", "MATCH (n:P) WHERE n.v > $lo AND n.s = $s RETURN n.k",
     lambda w, r: {"lo": r.randrange(0, 100), "s": r.choice(STRINGS)}, True),
    ("disj", "MATCH (n:P) WHERE n.v = $x OR n.s = $s RETURN n.k",
     lambda w, r: {"x": r.randrange(0, 100), "s": r.choice(STRINGS)}, False),
    ("agg", "MATCH (n:P) RETURN count(n), sum(n.v), min(n.v), max(n.v), count(n.s)",
     lambda w, r: {}, False),
    ("hops", "MATCH (a:P {k: $k})-[:R*1..2]->(b) RETURN DISTINCT b.k", lambda w, r: {"k": w.key(r)}, False),
    ("checksum", CHECKSUM, lambda w, r: {}, False),
]
READ_BY_ID = {r[0]: r for r in READS}


class Workload:
    """Writes and reads drawn from a seeded generator over a small key space, so writes collide."""

    def __init__(self, seed, nodes):
        self.seed = seed
        self.nodes = nodes
        self.next_k = nodes
        self.next_ek = 0
        rng = random.Random(seed)
        self.node_rows = [self.node_row(rng, k) for k in range(nodes)]
        self.edge_rows = []
        for k in range(nodes):
            for _ in range(2):
                self.edge_rows.append({"ek": self.next_ek, "a": k, "b": rng.randrange(nodes),
                                       "w": rng.randrange(100)})
                self.next_ek += 1

    @staticmethod
    def node_row(rng, k):
        return {"k": k, "v": rng.randrange(100), "s": rng.choice(STRINGS),
                "arr": [rng.randrange(25) for _ in range(rng.randrange(1, 4))],
                "lat": rng.randrange(-100, 100) / 100, "lon": rng.randrange(-100, 100) / 100,
                "q": rng.random() < 0.3}

    def load(self, conn, graph):
        for i in range(0, len(self.node_rows), 500):
            conn.execute_command("GRAPH.QUERY", graph, with_params(
                "UNWIND $rows AS r CREATE (n:P {k: r.k, v: r.v, s: r.s, arr: r.arr, "
                "loc: point({latitude: r.lat, longitude: r.lon})}) "
                "WITH n, r WHERE r.q SET n:Q", {"rows": self.node_rows[i:i + 500]}))
        for i in range(0, len(self.edge_rows), 500):
            conn.execute_command("GRAPH.QUERY", graph, with_params(
                "UNWIND $rows AS r MATCH (a:P {k: r.a}), (b:P {k: r.b}) "
                "CREATE (a)-[:R {ek: r.ek, w: r.w}]->(b)", {"rows": self.edge_rows[i:i + 500]}))

    def key(self, rng):
        # Half the time one of 16 hot keys, so writers collide.
        return rng.randrange(16) if rng.random() < 0.5 else rng.randrange(self.next_k)

    def edge_key(self, rng):
        return rng.randrange(min(32, self.next_ek)) if rng.random() < 0.5 else rng.randrange(self.next_ek)

    def write(self, rng):
        """(kind, query, params, timeout_ms or None)."""
        kind = rng.choices(
            ["set_v", "incr", "set_s", "set_arr", "set_loc", "remove", "add_q", "rm_q", "create",
             "delete", "edge", "edge_w", "edge_del", "multi", "merge", "swap", "fail", "timeout"],
            [16, 14, 7, 6, 6, 6, 5, 5, 6, 4, 6, 5, 4, 4, 4, 3, 3, 1])[0]
        k = self.key(rng)
        if kind == "set_v":
            return kind, "MATCH (n:P {k: $k}) SET n.v = $v", {"k": k, "v": rng.randrange(110)}, None
        if kind == "incr":
            return kind, "MATCH (n:P {k: $k}) SET n.v = coalesce(n.v, 0) + 1", {"k": k}, None
        if kind == "set_s":
            return kind, "MATCH (n:P {k: $k}) SET n.s = $s", {"k": k, "s": rng.choice(STRINGS)}, None
        if kind == "set_arr":
            return kind, "MATCH (n:P {k: $k}) SET n.arr = $arr", \
                {"k": k, "arr": [rng.randrange(25) for _ in range(rng.randrange(0, 4))]}, None
        if kind == "set_loc":
            return kind, "MATCH (n:P {k: $k}) SET n.loc = point({latitude: $lat, longitude: $lon})", \
                {"k": k, "lat": rng.randrange(-100, 100) / 100, "lon": rng.randrange(-100, 100) / 100}, None
        if kind == "remove":
            attr = rng.choice(["v", "s", "arr", "loc"])
            return kind, f"MATCH (n:P {{k: $k}}) REMOVE n.{attr}", {"k": k}, None
        if kind == "add_q":
            return kind, "MATCH (n:P {k: $k}) SET n:Q", {"k": k}, None
        if kind == "rm_q":
            return kind, "MATCH (n:P {k: $k}) REMOVE n:Q", {"k": k}, None
        if kind == "create":
            row = self.node_row(rng, self.next_k)
            self.next_k += 1
            return kind, ("CREATE (n:P {k: $k, v: $v, s: $s, arr: $arr, "
                          "loc: point({latitude: $lat, longitude: $lon})})"), \
                {x: row[x] for x in ("k", "v", "s", "arr", "lat", "lon")}, None
        if kind == "delete":
            return kind, "MATCH (n:P {k: $k}) DETACH DELETE n", {"k": k}, None
        if kind == "edge":
            ek = self.next_ek
            self.next_ek += 1
            return kind, ("MATCH (a:P {k: $a}), (b:P {k: $b}) "
                          "CREATE (a)-[:R {ek: $ek, w: $w}]->(b)"), \
                {"a": k, "b": self.key(rng), "ek": ek, "w": rng.randrange(100)}, None
        if kind == "edge_w":
            return kind, "MATCH ()-[r:R {ek: $ek}]->() SET r.w = $w", \
                {"ek": self.edge_key(rng), "w": rng.randrange(100)}, None
        if kind == "edge_del":
            return kind, "MATCH ()-[r:R {ek: $ek}]->() DELETE r", {"ek": self.edge_key(rng)}, None
        if kind == "multi":
            return kind, "UNWIND $ks AS k MATCH (n:P {k: k}) SET n.v = coalesce(n.v, 0) * 2 % 97 + 1", \
                {"ks": [self.key(rng) for _ in range(rng.randrange(2, 6))]}, None
        if kind == "merge":
            return kind, ("MERGE (n:P {k: $k}) ON CREATE SET n.v = $v "
                          "ON MATCH SET n.v = coalesce(n.v, 0) + $v"), \
                {"k": rng.randrange(self.next_k + 3), "v": rng.randrange(1, 5)}, None
        if kind == "swap":
            return kind, ("MATCH (a:P {k: $a}), (b:P {k: $b}) WITH a, b, a.v AS av, b.v AS bv "
                          "SET a.v = bv, b.v = av"), {"a": k, "b": self.key(rng)}, None
        if kind == "fail":
            # Updates some nodes, then divides by zero at `bad`: the whole write must vanish.
            ks = [self.key(rng) for _ in range(rng.randrange(2, 5))]
            return kind, ("UNWIND $ks AS k MATCH (n:P {k: k}) "
                          "SET n.v = coalesce(n.v, 0) + 1, n.f = 100 / (k - $bad)"), \
                {"ks": ks, "bad": rng.choice(ks)}, None
        # timeout: a write that spins past a 1 ms budget, which must vanish when it times out
        return "timeout", ("MATCH (n:P {k: $k}) SET n.v = coalesce(n.v, 0) + 1 WITH n "
                           "UNWIND range(0, 400000) AS x WITH n, x WHERE x < 0 RETURN count(x)"), \
            {"k": k}, 1

    def read(self, rng):
        rid, query, params, _ = rng.choice(READS)
        return rid, query, params(self, rng)


# --------------------------------------------------------------------------------------------
# A run
# --------------------------------------------------------------------------------------------

class Run:
    """Concurrent clients on the live graph, recording a history, until the required outcomes."""

    def __init__(self, host, port, graph, workload, *, writers, readers, ddl_specs, fulltext=False,
                 inline_writer=True, long_reader=True, ddl_drops=True, bulk_writer=False,
                 fulltext_cycles=False):
        self.host, self.port, self.graph, self.w = host, port, graph, workload
        self.writers, self.readers = writers, readers
        self.ddl_specs = list(ddl_specs)
        self.fulltext = fulltext
        self.fulltext_cycles = fulltext_cycles
        self.inline_writer, self.long_reader, self.ddl_drops = inline_writer, long_reader, ddl_drops
        self.bulk_writer = bulk_writer
        self.bulk = {}           # GRAPH.BULK batch -> nodes, once acknowledged
        self.bulk_reads = []     # {acked: batches 0..acked-1, seen: {batch: nodes}}
        self.rng = random.Random(workload.seed + 1)
        self.writes = []         # {version, kind, query, params, counts}
        self.reads = []          # {version, rid, query, params, rows}
        self.failed = {}         # kind -> count of writes that failed as they should
        self.errors = []         # anything else a client got back: always a failure
        self.long_spans = 0      # long reads during which another write committed
        self.max_committed = 0
        self.reached_at = {}     # required outcome -> seconds into the run it was first reached
        self.settle = asyncio.Event()  # the required outcomes are reached: build every index
        self.stop = asyncio.Event()
        self.counters = {}

    def client(self):
        return no_retry_client(self.host, self.port, AsyncRedis)

    def committed(self, version):
        self.max_committed = max(self.max_committed, version)

    async def writer(self, i, inline):
        rng = random.Random(self.w.seed * 1000 + i)
        conn = self.client()
        try:
            while not self.stop.is_set():
                kind, query, params, timeout = self.w.write(rng)
                cmd = ["GRAPH.QUERY", self.graph, with_params(query, params)]
                if timeout:
                    cmd += ["TIMEOUT", timeout]
                try:
                    if inline:
                        pipe = conn.pipeline(transaction=True)
                        pipe.execute_command(*cmd)
                        reply = (await pipe.execute(raise_on_error=False))[0]
                        if isinstance(reply, Exception):
                            raise reply
                    else:
                        reply = await conn.execute_command(*cmd)
                except ResponseError as e:
                    msg = str(e)
                    if (kind == "fail" and "Division by zero" in msg) or \
                            (kind == "timeout" and "timed out" in msg):
                        self.failed[kind] = self.failed.get(kind, 0) + 1
                    else:
                        self.errors.append(f"{'inline' if inline else 'queued'} {kind}: {msg}: {query} {params}")
                    continue
                _, version, counts = parse_reply(reply)
                self.committed(version)
                self.writes.append({"version": version, "kind": kind, "query": query,
                                    "params": params, "counts": counts, "inline": inline})
                if inline:
                    await asyncio.sleep(0.02)
        finally:
            await conn.aclose()

    async def bulk_batches(self):
        """GRAPH.BULK batches of :B nodes beside the run, each read back once acknowledged.

        The reply carries no graph version, so the batches are not replayed with the writes: the
        :B nodes are a label nothing else touches, and each read after an acknowledgement must see
        exactly the batches acknowledged so far, each whole ([`bulk_mismatches`]). One writer, so
        no other batch is in flight. A batch's version is published as the queries' are, so a
        batch that overwrote another writer's version loses that writer's changes, which the
        replay of the writes has, and the comparison with it fails."""
        rng = random.Random(self.w.seed * 1000 + 999)
        conn = self.client()
        batch = 0
        try:
            while not self.stop.is_set():
                size = rng.randrange(1, 60)
                try:
                    reply = await conn.execute_command("GRAPH.BULK", self.graph, size, 0, 1, 0,
                                                       bulk_token(batch, size))
                except ResponseError as e:
                    self.errors.append(f"bulk {batch}: {e}")
                    return
                if not str(reply).startswith(f"{size} nodes created"):
                    self.errors.append(f"bulk {batch}: {reply}")
                    return
                self.bulk[batch] = size
                rows, _, _ = parse_reply(await conn.execute_command("GRAPH.RO_QUERY", self.graph,
                                                                     BULK_COUNT))
                # One writer, so the batches acknowledged are 0..batch: keep the count, not a copy.
                self.bulk_reads.append({"acked": batch + 1, "seen": dict(rows)})
                batch += 1
                await asyncio.sleep(0.01)
        finally:
            await conn.aclose()

    async def reader(self, i):
        rng = random.Random(self.w.seed * 1000 + 500 + i)
        conn = self.client()
        try:
            while not self.stop.is_set():
                rid, query, params = self.w.read(rng)
                try:
                    reply = await conn.execute_command("GRAPH.RO_QUERY", self.graph,
                                                       with_params(query, params))
                except ResponseError as e:
                    self.errors.append(f"read {rid}: {e}: {params}")
                    continue
                rows, version, _ = parse_reply(reply)
                self.reads.append({"version": version, "rid": rid, "query": query,
                                   "params": params, "rows": canonical(rows)})
        finally:
            await conn.aclose()

    async def long_reads(self, spin):
        conn = self.client()
        q = (f"MATCH (n:P) WITH count(n) AS c1, sum(n.k * 1000003 + coalesce(n.v, 0)) AS s1 "
             f"UNWIND range(0, {spin}) AS a UNWIND range(0, {spin}) AS b "
             f"WITH c1, s1, a, b WHERE a + b < 0 OR (a = {spin} AND b = {spin}) "
             f"MATCH (m:P) RETURN c1, s1, count(m), sum(m.k * 1000003 + coalesce(m.v, 0))")
        try:
            while not self.stop.is_set():
                try:
                    reply = await conn.execute_command("GRAPH.RO_QUERY", self.graph, q)
                except ResponseError as e:
                    self.errors.append(f"long read: {e}")
                    continue
                rows, version, _ = parse_reply(reply)
                c1, s1, c2, s2 = rows[0]
                if (c1, s1) != (c2, s2):
                    self.errors.append(f"long read at version {version} saw the graph change "
                                       f"inside its snapshot: {(c1, s1)} then {(c2, s2)}")
                if self.max_committed > version:
                    self.long_spans += 1
                self.reads.append({"version": version, "rid": "checksum", "query": CHECKSUM,
                                   "params": {}, "rows": canonical([[c1, s1]])})
        finally:
            await conn.aclose()

    async def ddl(self):
        conn = self.client()
        present = set()
        again = None  # a spec to drop again at once, mid-build
        try:
            while not (self.stop.is_set() or self.settle.is_set()):
                kind, create, drop = again or self.rng.choice(self.ddl_specs)
                again = None
                if kind in present and not self.ddl_drops:
                    await asyncio.sleep(0.05)
                    continue
                q = drop if kind in present else create
                try:
                    reply = await conn.execute_command("GRAPH.QUERY", self.graph, q)
                except ResponseError as e:
                    self.errors.append(f"ddl {q}: {e}")
                    continue
                _, version, _ = parse_reply(reply)
                self.committed(version)
                self.writes.append({"version": version, "kind": "ddl", "query": q, "params": {},
                                    "counts": {}, "inline": False})
                present.symmetric_difference_update({kind})
                if kind in present and self.ddl_drops and self.rng.random() < 0.3:
                    # Drop it while its first batches read: they must find it gone.
                    again = (kind, create, drop)
                    await asyncio.sleep(self.rng.uniform(0.002, 0.02))
                else:
                    await asyncio.sleep(self.rng.uniform(0.02, 0.15))
            if not self.stop.is_set():
                await self.build_all_under_load(conn, present)
        finally:
            await conn.aclose()

    async def fulltext_ddl(self):
        """Fulltext DDL in cycles, under the writers: each step creates one of two fields of the
        label's Fulltext index, or drops it if it is there. So the index is created, given a
        second field (which shares its spec with the version before), loses one (which builds a
        new spec), loses its last field (which drops it), and is created again, in any order.
        Each statement is a version of its own; the index it builds starts populating when that
        version is published, from the graph then committed, while the writers go on; one it
        replaced or dropped is retired when its last reader is gone. Sometimes the next
        statement follows at once, while the first batch of the population reads: it must find
        its index replaced.

        The run ends with the index on the string field in place, built under writers, which
        `Oracle.fulltext_reads` then reads: a document a population missed, or one a retired
        index left behind, shows there."""
        conn = self.client()
        specs = {"s": FULLTEXT_SPEC, "k": FULLTEXT_FIELD_SPEC}
        present = set()  # the fields the Fulltext index has now

        async def run(q):
            try:
                reply = await conn.execute_command("GRAPH.QUERY", self.graph, q)
            except ResponseError as e:
                self.errors.append(f"fulltext ddl {q}: {e}")
                return False
            _, version, _ = parse_reply(reply)
            self.committed(version)
            self.writes.append({"version": version, "kind": "ddl", "query": q, "params": {},
                                "counts": {}, "inline": False})
            return True

        try:
            await asyncio.sleep(self.rng.uniform(0.2, 0.8))
            while not (self.stop.is_set() or self.settle.is_set()):
                field = self.rng.choice(sorted(specs))
                _, create, drop = specs[field]
                if not await run(drop if field in present else create):
                    return
                present.symmetric_difference_update({field})
                if self.rng.random() < 0.3:
                    await asyncio.sleep(self.rng.uniform(0.002, 0.02))
                else:
                    await asyncio.sleep(self.rng.uniform(0.05, 0.3))
            if "s" not in present:
                await run(FULLTEXT_SPEC[1])
        finally:
            await conn.aclose()

    async def build_all_under_load(self, conn, present):
        """Create every index the run lacks and wait, writers still running, until all are
        built; a little more writing on them Ready; then stop the run. The final index check then
        reads indexes built start to end beside writers, not ones built on a quiet graph."""
        try:
            # Bigger batches than the run's, still many per index, so the builds still catch up.
            await conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", 25, 1)
            for kind, create, _ in self.ddl_specs:
                if kind in present:
                    continue
                reply = await conn.execute_command("GRAPH.QUERY", self.graph, create)
                _, version, _ = parse_reply(reply)
                self.committed(version)
                self.writes.append({"version": version, "kind": "ddl", "query": create,
                                    "params": {}, "counts": {}, "inline": False})
                present.add(kind)
            q = "CALL db.indexes() YIELD status WHERE status <> 'OPERATIONAL' RETURN count(1)"
            # Built in well under a second unless writers starve the builder.
            deadline = time.monotonic() + 60
            while parse_reply(await conn.execute_command("GRAPH.RO_QUERY", self.graph, q))[0][0][0]:
                if time.monotonic() > deadline:
                    self.errors.append("settle: an index still building after 60 s of writes")
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.3)
        except ResponseError as e:
            self.errors.append(f"settle: {e}")
        finally:
            self.stop.set()

    async def fulltext_once(self):
        """Create the Fulltext index once, mid-run, and keep it: writes that began without it
        and publish after it must not skip its documents. A drop and a re-create would populate
        it again from the graph and hide one that did. Not before the server has refused a
        concurrent publish: with the index, writes take the lock and none is refused again."""
        conn = self.client()
        try:
            await asyncio.sleep(self.rng.uniform(1.0, 2.5))
            deadline = time.monotonic() + 20
            while not self.counters.get("concurrent_publish_refused") and \
                    time.monotonic() < deadline and not self.stop.is_set():
                await asyncio.sleep(0.1)
            if self.stop.is_set():
                return
            try:
                reply = await conn.execute_command("GRAPH.QUERY", self.graph, FULLTEXT_SPEC[1])
            except ResponseError as e:
                self.errors.append(f"fulltext create: {e}")
                return
            _, version, _ = parse_reply(reply)
            self.committed(version)
            self.writes.append({"version": version, "kind": "ddl", "query": FULLTEXT_SPEC[1],
                                "params": {}, "counts": {}, "inline": False})
        finally:
            await conn.aclose()

    async def monitor(self, required, min_s, max_s):
        conn = self.client()
        start = time.monotonic()
        try:
            while True:
                await asyncio.sleep(0.25)
                self.counters = await stats(conn)
                elapsed = time.monotonic() - start
                for need in required:
                    if need not in self.reached_at and not self.missing([need]):
                        self.reached_at[need] = round(elapsed, 1)
                if elapsed >= max_s or (elapsed >= min_s and not self.missing(required)):
                    break
            if self.ddl_specs:
                # The DDL client builds every index under the writers, then stops the run.
                self.settle.set()
                try:
                    await asyncio.wait_for(self.stop.wait(), 90)
                except asyncio.TimeoutError:
                    self.errors.append("settle: the DDL client did not finish within 90 s")
        finally:
            self.stop.set()
            await conn.aclose()

    def missing(self, required):
        """The required outcomes not reached yet: counter names, or history facts."""
        out = []
        for need in required:
            names = need.split("|")
            if sum(self.counters.get(n, 0) for n in names if n in self.counters) + \
                    sum(self.history_fact(n) for n in names if n not in self.counters) == 0:
                out.append(need)
        return out

    def history_fact(self, name):
        if name == "failed_write":
            return sum(self.failed.values())
        if name == "long_read_span":
            return self.long_spans
        if name == "versions_read>=20":
            return int(len({r["version"] for r in self.reads}) >= 20)
        if name == "inline_write":
            return sum(1 for w in self.writes if w["inline"])
        if name == "bulk_write":
            return len(self.bulk)
        raise KeyError(name)

    async def go(self, required, min_s, max_s, spin):
        tasks = [self.writer(i, False) for i in range(self.writers)]
        if self.inline_writer:
            tasks.append(self.writer(self.writers, True))
        tasks += [self.reader(i) for i in range(self.readers)]
        if self.ddl_specs:
            tasks.append(self.ddl())
        if self.fulltext:
            tasks.append(self.fulltext_once())
        if self.fulltext_cycles:
            tasks.append(self.fulltext_ddl())
        if self.long_reader:
            tasks.append(self.long_reads(spin))
        if self.bulk_writer:
            tasks.append(self.bulk_batches())
        tasks.append(self.monitor(required, min_s, max_s))
        await asyncio.gather(*tasks)


async def stats(conn):
    flat = await conn.execute_command("GRAPH.DEBUG", "MVCC_STATS")
    return dict(zip(flat[::2], flat[1::2]))


def sync_stats(conn):
    flat = conn.execute_command("GRAPH.DEBUG", "MVCC_STATS")
    return dict(zip(flat[::2], flat[1::2]))


def calibrate_spin(conn, graph, target_s=0.3):
    def took(n):
        t = time.monotonic()
        conn.execute_command("GRAPH.RO_QUERY", graph,
                             f"UNWIND range(0, {n}) AS a UNWIND range(0, {n}) AS b "
                             f"WITH a, b WHERE a + b < 0 RETURN count(a)")
        return time.monotonic() - t
    n = 300
    dur = max(took(n), 0.001)
    return max(100, min(int(n * (target_s / dur) ** 0.5), 6000))


# --------------------------------------------------------------------------------------------
# The oracle
# --------------------------------------------------------------------------------------------

class Oracle:
    def __init__(self, conn, live, shadow, workload):
        self.conn, self.live, self.shadow, self.w = conn, live, shadow, workload
        self.mismatches = []

    def fail(self, what):
        if len(self.mismatches) < 30:
            self.mismatches.append(what)

    def shadow_query(self, query, params, ro=True):
        reply = self.conn.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", self.shadow,
                                          with_params(query, params))
        return parse_reply(reply)

    def replay(self, run):
        """Replay `run`'s writes on the shadow in version order, checking each read at its version.

        A write that changed nothing is not committed and reports the version it read, so it is
        checked as a read is: replayed at that version, it must change nothing either."""
        self.conn.delete(self.shadow)
        self.w.load(self.conn, self.shadow)
        # Index DDL counts nothing in its reply and does commit.
        unchanged = [w for w in run.writes if not w["counts"] and w["kind"] != "ddl"]
        writes = sorted((w for w in run.writes if w["counts"] or w["kind"] == "ddl"),
                        key=lambda w: w["version"])
        versions = [w["version"] for w in writes]
        if len(set(versions)) != len(versions):
            dup = sorted({v for v in versions if versions.count(v) > 1})
            self.fail(f"two writes reported the same committed version: {dup[:10]}")
        by_version = {}
        for r in run.reads:
            by_version.setdefault(r["version"], []).append(r)
        unchanged_at = {}
        for w in unchanged:
            unchanged_at.setdefault(w["version"], []).append(w)
        i = 0
        for v in sorted(by_version.keys() | unchanged_at.keys()):
            while i < len(writes) and writes[i]["version"] <= v:
                self.apply(writes[i])
                i += 1
            for w in unchanged_at.get(v, ()):
                self.apply(w)
            for r in by_version.get(v, ()):
                _, query, _, _ = READ_BY_ID[r["rid"]]
                rows, _, _ = self.shadow_query(query, r["params"])
                if canonical(rows) != r["rows"]:
                    self.fail({"read": r["rid"], "version": v, "params": r["params"],
                               "live": r["rows"][:20], "replayed": canonical(rows)[:20]})
        while i < len(writes):
            self.apply(writes[i])
            i += 1

    def apply(self, w):
        if w["kind"] == "ddl":
            return
        try:
            _, _, counts = self.shadow_query(w["query"], w["params"], ro=False)
        except ResponseError as e:
            self.fail({"write": w["kind"], "version": w["version"], "params": w["params"],
                       "live": "committed", "replayed": f"error: {e}"})
            return
        if counts != w["counts"]:
            self.fail({"write": w["kind"], "version": w["version"], "params": w["params"],
                       "live": w["counts"], "replayed": counts})

    def final_state(self):
        for name, q in (("nodes", DUMP_NODES), ("edges", DUMP_EDGES)):
            live = canonical(parse_reply(self.conn.execute_command("GRAPH.RO_QUERY", self.live, q))[0])
            shadow = canonical(self.shadow_query(q, {})[0])
            if live != shadow:
                only_live = sorted(set(live) - set(shadow))[:10]
                only_shadow = sorted(set(shadow) - set(live))[:10]
                self.fail({"final": name, "only_live": only_live, "only_replayed": only_shadow})

    def fulltext_reads(self):
        """The Fulltext index, once built, finds each string's nodes: the ones the replay holds."""
        wait_operational(self.conn, self.live)
        for s in STRINGS:
            live = canonical(parse_reply(self.conn.execute_command(
                "GRAPH.RO_QUERY", self.live, with_params(
                    "CALL db.idx.fulltext.queryNodes('P', $s) YIELD node RETURN node.k", {"s": s})))[0])
            shadow = canonical(self.shadow_query("MATCH (n:P) WHERE n.s = $s RETURN n.k", {"s": s})[0])
            if live != shadow:
                self.fail({"fulltext": s, "index": live[:20], "replayed": shadow[:20]})

    def indexed_reads(self, rng, samples, graph=None, conn=None, check_plan=True):
        """On `graph` (the live one by default) with every index built: every index's whole
        content, read through it value by value ([`sweeps`]); and every index-served read of
        the workload, `samples` times each. Each must use its index and answer what the shadow
        does. `check_plan=False` on a replica, which refuses GRAPH.EXPLAIN (a write command)."""
        conn = conn or self.conn
        graph = graph or self.live
        checks = [(rid, query, param_list) for rid, query, param_list in self.sweeps()]
        checks += [(rid, query, [params(self.w, rng) for _ in range(samples)])
                   for rid, query, params, served in READS if served]
        for rid, query, param_list in checks:
            if check_plan:
                plan = "\n".join(conn.execute_command("GRAPH.EXPLAIN", graph,
                                                      with_params(query, param_list[0])))
                if "Index Scan" not in plan:
                    self.fail({"read": rid, "on": graph, "plan without an index scan": plan})
            for p in param_list:
                live = canonical(parse_reply(conn.execute_command("GRAPH.RO_QUERY", graph,
                                                                  with_params(query, p)))[0])
                shadow = canonical(self.shadow_query(query, p)[0])
                if live != shadow:
                    self.fail({"read": rid, "on": graph, "params": p, "index": live[:20],
                               "scan": shadow[:20]})

    def sweeps(self):
        """(id, query, params list): together, every entry of every native index, read through
        the index: each value of its domain, and an unbounded range that returns all it holds.
        A stale entry (an old value kept, a new one missed, a removed entity kept) shows under
        the old value or the new one, and a duplicate shows in the unbounded range."""
        def distinct(q):
            return {r[0] for r in self.shadow_query(q, {})[0] if r[0] is not None}
        v_dom = sorted(distinct("MATCH (n:P) RETURN DISTINCT n.v") | set(range(-2, 131)))
        w_dom = sorted(distinct("MATCH ()-[r:R]->() RETURN DISTINCT r.w") | set(range(-2, 102)))
        every = [{"lo": -(10 ** 9)}]
        # Centres 0.2 degrees apart over the whole lat/lon domain [-1, 1), each covering its
        # cell: half a cell's diagonal is 15.7 km.
        grid = [{"lat": la / 10, "lon": lo / 10, "d": 17_000}
                for la in range(-10, 11, 2) for lo in range(-10, 11, 2)]
        edge = "MATCH (a:P)-[r:R]->(b:P) WHERE r.w {} RETURN r.ek, r.w, a.k, b.k"
        return [
            ("sweep_v_all", "MATCH (n:P) WHERE n.v >= $lo RETURN n.k, n.v", every),
            ("sweep_v", "MATCH (n:P) WHERE n.v = $x RETURN n.k", [{"x": x} for x in v_dom]),
            ("sweep_s", "MATCH (n:P) WHERE n.s = $s RETURN n.k", [{"s": s} for s in STRINGS]),
            ("sweep_arr", "MATCH (n:P) WHERE $x IN n.arr RETURN n.k",
             [{"x": x} for x in range(-1, 26)]),
            ("sweep_geo", "MATCH (n:P) WHERE distance(n.loc, point({latitude: $lat, "
             "longitude: $lon})) < $d RETURN n.k, n.loc", grid),
            ("sweep_q_all", "MATCH (n:Q) WHERE n.v >= $lo RETURN n.k, n.v", every),
            ("sweep_q", "MATCH (n:Q) WHERE n.v = $x RETURN n.k", [{"x": x} for x in v_dom]),
            ("sweep_w_all", edge.format(">= $lo"), every),
            ("sweep_w", edge.format("= $x"), [{"x": x} for x in w_dom]),
        ]


def ensure_indexes(conn, graph, specs, timeout_s=120):
    """Create every index in `specs` that `graph` lacks, then wait until all are OPERATIONAL."""
    for kind, create, _ in specs:
        try:
            conn.execute_command("GRAPH.QUERY", graph, create)
        except ResponseError as e:
            if "already indexed" not in str(e).lower() and "already exists" not in str(e).lower():
                raise
    wait_operational(conn, graph, timeout_s)


def wait_operational(conn, graph, timeout_s=120):
    deadline = time.monotonic() + timeout_s
    q = "CALL db.indexes() YIELD status WHERE status <> 'OPERATIONAL' RETURN count(1)"
    while True:
        rows, _, _ = parse_reply(conn.execute_command("GRAPH.RO_QUERY", graph, q))
        if rows[0][0] == 0:
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"indexes of {graph} not OPERATIONAL after {timeout_s}s")
        time.sleep(0.05)


def building(conn, graph):
    q = "CALL db.indexes() YIELD status WHERE status <> 'OPERATIONAL' RETURN count(1)"
    return parse_reply(conn.execute_command("GRAPH.RO_QUERY", graph, q))[0][0][0] > 0


def bulk_mismatches(conn, graph, run):
    """Where the bulk writer's reads, or the graph now, differ from the batches acknowledged."""
    out = []
    for r in run.bulk_reads:
        acked = {b: run.bulk[b] for b in range(r["acked"])}
        if r["seen"] != acked:
            out.append({"bulk read": {b: (acked.get(b), r["seen"].get(b))
                                      for b in set(acked) | set(r["seen"])
                                      if acked.get(b) != r["seen"].get(b)}})
    final = dict(parse_reply(conn.execute_command("GRAPH.RO_QUERY", graph, BULK_COUNT))[0])
    if final != run.bulk:
        out.append({"bulk final": {b: (run.bulk.get(b), final.get(b))
                                   for b in set(run.bulk) | set(final)
                                   if run.bulk.get(b) != final.get(b)}})
    return out[:10]


def report(seed, run, oracle, missing, extra=None):
    """A failure message, with the history written to mvcc-history-<seed>.json."""
    path = os.path.abspath(f"mvcc-history-{seed}.json")
    with open(path, "w") as f:
        json.dump({"seed": seed, "counters": run.counters, "reached_at": run.reached_at, "failed": run.failed,
                   "errors": run.errors, "mismatches": oracle.mismatches if oracle else [],
                   "missing": missing, "extra": extra, "writes": run.writes,
                   "reads": run.reads}, f, default=str)
    lines = [f"MVCC history check failed (MVCC_SEED={seed}); history in {path}"]
    if missing:
        lines.append(f"never reached: {missing}; counters: {run.counters}")
    for e in run.errors[:10]:
        lines.append(f"client error: {e}")
    for m in (oracle.mismatches if oracle else [])[:10]:
        lines.append(f"mismatch: {json.dumps(m, default=str)[:1500]}")
    if extra:
        lines.append(str(extra))
    return "\n".join(lines)


def check_run(conn, host, port, live, shadow, *, seed=None, nodes=None, writers=None,
              readers=None, ddl_specs=INDEX_SPECS, fulltext=False, required=(), min_s=None,
              max_s=None, batch=5, batch_delay_ms=1, ddl_drops=True, load=True,
              index_samples=8, bulk=False, fulltext_cycles=False):
    """One whole check: load, run until `required`, replay, compare. Returns (run, oracle)."""
    seed = seed if seed is not None else env_int("MVCC_SEED", random.randrange(1 << 30))
    nodes = nodes or env_int("MVCC_NODES", 300)
    w = Workload(seed, nodes)
    if load:
        conn.delete(live)
        w.load(conn, live)
    spin = calibrate_spin(conn, live)
    conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", batch, batch_delay_ms)
    conn.execute_command("GRAPH.DEBUG", "MVCC_STATS", "RESET")
    run = Run(host, port, live, w, writers=writers or env_int("MVCC_WRITERS", 4),
              readers=readers or env_int("MVCC_READERS", 6), ddl_specs=ddl_specs,
              fulltext=fulltext, ddl_drops=ddl_drops, bulk_writer=bulk,
              fulltext_cycles=fulltext_cycles)
    try:
        asyncio.run(run.go(list(required), min_s or env_int("MVCC_MIN_SECONDS", 6),
                           max_s or env_int("MVCC_MAX_SECONDS", 90), spin))
    finally:
        conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", 0, 0)
    run.counters = sync_stats(conn)
    missing = run.missing(list(required))
    oracle = Oracle(conn, live, shadow, w)
    oracle.replay(run)
    oracle.final_state()
    # Bugs whatever the timing: a refused indexer batch, two batches on one index.
    bugs = {k: run.counters[k] for k in ("batch_failed", "batch_another_batch") if run.counters.get(k)}
    if bulk:
        bugs.update(enumerate(bulk_mismatches(conn, live, run)))
    if fulltext or fulltext_cycles:
        oracle.fulltext_reads()
    if ddl_specs and not run.errors:
        ensure_indexes(conn, live, ddl_specs)
        oracle.indexed_reads(random.Random(seed + 2), index_samples)
    assert not (missing or run.errors or oracle.mismatches or bugs), \
        report(seed, run, oracle, missing, {"bug counters": bugs} if bugs else None)
    return run, oracle
