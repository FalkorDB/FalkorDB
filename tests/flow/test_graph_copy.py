import os
import socket
import threading
import time

import pytest
from graph_utils import graph_eq
from index_utils import wait_on_index
from redis import BusyLoadingError, ResponseError
from constraint_utils import create_constraint
from common import Env, FalkorDB, SANITIZER
from random_graph import create_random_schema, create_random_graph

GRAPH_ID = "graph_copy"

# tests the GRAPH.COPY command
class testGraphCopy():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(enableDebugCommand=True)
        cls.conn = cls.env.getConnection()

    def graph_copy(self, src, dest):
        # invokes the GRAPH.COPY command
        self.conn.execute_command("GRAPH.COPY", src, dest)

    def graph_copy_with_retry(self, src, dest):
        # invokes GRAPH.COPY, retrying on fork errors for up to 1 minute
        deadline = time.time() + 60
        while True:
            try:
                self.conn.execute_command("GRAPH.COPY", src, dest)
                return
            except ResponseError as e:
                if "could not fork" in str(e).lower() and time.time() + 5 <= deadline:
                    print(f"Fork error, retrying in 5 seconds: {e}")
                    time.sleep(5)
                else:
                    raise

    # compare graphs
    def assert_graph_eq(self, A, B):
        max_iterations = 20
        # tests that the graphs are the same
        # limit retries to 20
        for _ in range(max_iterations):
            try:
                assert graph_eq(A, B)
                return
            except BusyLoadingError as e:
                print("Retry!")
                time.sleep(1)

        raise RuntimeError("Redis not loaded after 20 seconds")

    def test_01_invalid_invocation(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # validate invalid invocations of the GRAPH.COPY command

        # missing src graph
        src = 'A'
        dest = 'Z'

        # wrong number of arguments
        try:
            self.conn.execute_command("GRAPH.COPY", src)
            assert False
        except Exception:
            pass

        try:
            self.conn.execute_command("GRAPH.COPY", src, dest, 3)
            assert False
        except Exception:
            pass

        # src graph doesn't exists
        try:
            self.graph_copy(src, dest)
            assert False
        except Exception:
            pass

        # src key isn't a graph
        self.conn.set(src, 1)

        try:
            self.graph_copy(src, dest)
            assert False
        except Exception:
            pass
        self.conn.delete(src)

        # create src graph
        src_graph = self.db.select_graph(src)
        src_graph.query("RETURN 1")

        # dest key exists
        # key type doesn't matter
        try:
            self.graph_copy(src, src)
            assert False
        except ResponseError as e:
            assert "destination key already exists" in str(e)

        # clean up
        self.conn.delete(src, dest)

    def test_02_copy_empty_graph(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # src is an empty graph
        src = 'a'
        dest = 'z'
        src_graph = self.db.select_graph(src)

        # create empty src graph
        src_graph.query("RETURN 1")

        # make a copy of src graph
        self.graph_copy(src, dest)

        # validate that both src and dest graph exists and are the same
        assert self.conn.type(src)  == 'graphdata'
        assert self.conn.type(dest) == 'graphdata'

        dest_graph = self.db.select_graph(dest)
        
        # make sure both src and dest graph are empty
        src_node_count = src_graph.query("MATCH (n) RETURN count(n)").result_set[0][0]
        dest_node_count = dest_graph.query("MATCH (n) RETURN count(n)").result_set[0][0]
        assert src_node_count == 0
        assert dest_node_count == 0

        # clean up
        src_graph.delete()
        dest_graph.delete()

    def test_03_copy_random_graph(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # make sure copying of a random graph is working as expected
        src = 'n'
        dest = 'm'

        src_graph = self.db.select_graph(src)
        nodes, edges = create_random_schema()
        create_random_graph(src_graph, nodes, edges)

        # copy src graph to dest graph
        self.graph_copy(src, dest)
        dest_graph = self.db.select_graph(dest)

        # validate src and dest graphs are the same
        self.assert_graph_eq(src_graph, dest_graph)

        # clean up
        src_graph.delete()
        dest_graph.delete()

    def test_04_copy_constraints(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # make sure constrains and indexes are copied

        src_id = GRAPH_ID
        clone_id = GRAPH_ID + "_copy"

        src_graph = self.db.select_graph(src_id)
        clone_graph = self.db.select_graph(clone_id)

        # create graph with both indices and constrains
        src_graph.create_node_range_index("Person", "name", "age")

        create_constraint(src_graph, "UNIQUE", "NODE", "Person", "name", sync=True)

        # copy graph
        self.graph_copy(src_id, clone_id)

        # make sure src and cloned graph are the same
        self.assert_graph_eq(src_graph, clone_graph)

        # clean up
        src_graph.delete()
        clone_graph.delete()

    def test_05_chain_of_copies(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # make multiple copies of essentially the same graph
        # start with graph A
        # copy A to B, copy B to C and C to D
        # A == B == C == D
        src = 'A'

        # create a random graph
        src_graph = self.db.select_graph(src)
        nodes, edges = create_random_schema()
        create_random_graph(src_graph, nodes, edges)

        # clone graph multiple times
        for key in range(ord('B'), ord('D')+1):
            dest = chr(key)
            self.graph_copy(src, dest)
            src = dest

        # validate src and dest graphs are the same
        src_graph = self.db.select_graph('A')
        dest_graph = self.db.select_graph('D')
        self.assert_graph_eq(src_graph, dest_graph)

        # clean up
        for key in range(ord('A'), ord('D')+1):
            i = chr(key)
            graph = self.db.select_graph(chr(key))
            graph.delete()

    def test_06_write_to_copy(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # make sure copied graph is writeable and loadable
        src_graph_id = GRAPH_ID
        copy_graph_id = GRAPH_ID + "_copy"

        query = "CREATE (:A {v:1})-[:R {v:2}]->(:B {v:3})"
        src_graph = self.db.select_graph(src_graph_id)
        src_graph.query(query)

        # create a copy
        self.graph_copy(src_graph_id, copy_graph_id)
        copy_graph = self.db.select_graph(copy_graph_id)

        query = "MATCH (b:B {v:3}) CREATE (b)-[:R {v:4}]->(:C {v:5})"
        src_graph.query(query)
        copy_graph.query(query)

        # reload entire keyspace
        self.conn.execute_command("DEBUG", "RELOAD")

        # make sure both src and copy exists and functional
        self.assert_graph_eq(src_graph, copy_graph)

        # clean up
        src_graph.delete()
        copy_graph.delete()

    def test_07_copy_uneffected_by_vkey_size(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # set size of virtual key to 1
        # i.e. number of entities per virtual key is 1.
        vkey_max_entity_count = self.db.config_get("VKEY_MAX_ENTITY_COUNT")
        self.db.config_set("VKEY_MAX_ENTITY_COUNT", 1)

        # make sure configuration chnaged
        assert self.db.config_get("VKEY_MAX_ENTITY_COUNT") == 1

        src_graph_id  = GRAPH_ID
        copy_graph_id = GRAPH_ID + "_copy"

        # create graph
        src_graph = self.db.select_graph(src_graph_id)
        nodes, edges = create_random_schema()
        create_random_graph(src_graph, nodes, edges)

        # make a copy
        self.graph_copy(src_graph_id, copy_graph_id)
        copy_graph = self.db.select_graph(copy_graph_id)

        # restore original VKEY_MAX_ENTITY_COUNT
        self.db.config_set("VKEY_MAX_ENTITY_COUNT", vkey_max_entity_count)

        # validate src_graph and copy_graph are the same
        self.assert_graph_eq(src_graph, copy_graph)

        # clean up
        src_graph.delete()

    def test_08_replicated_copy(self):
        # skip test if we're running under sanitizer
        if SANITIZER:
            self.env.skip() # sanitizer is not working correctly with replication

        # make sure the GRAPH.COPY command is replicated

        # stop old environment
        self.env.stop()

        # start a new environment, one which have a master and a replica
        type(self).env, type(self).db = Env(env='oss', useSlaves=True)

        master_con = self.env.getConnection()
        type(self).conn = master_con

        # create a random graph
        src_graph_id  = GRAPH_ID
        copy_graph_id = "copy_" + GRAPH_ID

        src_graph = self.db.select_graph(src_graph_id)
        nodes, edges = create_random_schema()
        create_random_graph(src_graph, nodes, edges)

        # copy graph
        self.graph_copy_with_retry(src_graph_id, copy_graph_id)

        # the WAIT command forces master slave sync to complete
        master_con.execute_command("WAIT", "1", "0")

        # make sure dest graph was replicated.
        # In local dev the replica lives on the same host at
        # port+1; under docker-per-class the replica is a sibling container
        # exposed via env.replica_host:env.replica_port.
        replica_host = getattr(self.env, "replica_host", "localhost")
        replica_port = getattr(self.env, "replica_port", self.env.port + 1)
        replica_db = FalkorDB(replica_host, replica_port)
        replica_cloned_graph = replica_db.select_graph(copy_graph_id)
        
        # make sure src graph on master is the same as cloned graph on replica
        self.assert_graph_eq(src_graph, replica_cloned_graph)

    def test_09_copy_with_multiple_graphs(self):
        # skip test if we're running under Sanitizer
        if SANITIZER:
            self.env.skip()

        # regression test for issue #1611
        # GRAPH.COPY should succeed when other graphs exist in the database

        # refresh connection (test_08 may have restarted the environment)
        type(self).conn = self.env.getConnection()
        self.conn.flushall()

        dummy_id    = "dummy"
        src_id      = "copy_src"
        dest_id     = "copy_dest"

        dummy_graph = self.db.select_graph(dummy_id)
        src_graph   = self.db.select_graph(src_id)

        # create a dummy graph so multiple graphs exist in keyspace
        dummy_graph.query("CREATE (:X {v:1})")

        # create src graph with nodes, edges, indices and constraints
        src_graph.query("CREATE (:A {v:1})-[:R {v:2}]->(:B {v:3})")
        src_graph.query("CREATE INDEX FOR (n:A) ON (n.v)")
        src_graph.query("CREATE INDEX FOR ()-[r:R]-() ON (r.v)")
        create_constraint(src_graph, "UNIQUE", "NODE", "A", "v", sync=True)

        # expecting GRAPH.COPY to succeed
        self.graph_copy_with_retry(src_id, dest_id)

        dest_graph = self.db.select_graph(dest_id)
        self.assert_graph_eq(src_graph, dest_graph)

        # clean up
        self.conn.flushall()

    def test_10_restore_a_payload_written_by_c(self):
        # GRAPH.COPY replicates GRAPH.RESTORE <dest> <payload>. The payload a C
        # master sends is C's stream layout (no type tags), and a Rust replica
        # has to read it. The file is a payload captured from a C master's
        # GRAPH.COPY of a two-node graph.
        path = os.path.join(os.path.dirname(__file__), "resources",
                            "c_graph_copy_payload.bin")
        with open(path, "rb") as f:
            payload = f.read()

        self.conn = self.env.getConnection()
        self.conn.flushall()

        self.conn.execute_command("GRAPH.RESTORE", "restored", payload)

        graph = self.db.select_graph("restored")
        res = graph.ro_query("MATCH (n) RETURN count(n)")
        assert res.result_set[0][0] == 2

        # clean up
        self.conn.flushall()

    def test_11_a_client_restore_that_cannot_be_decoded_is_only_refused(self):
        # A GRAPH.RESTORE that a replica cannot decode forces a full resync when
        # it was replicated, because the master already made the copy and the
        # replica would silently go without it. A client sends the same command
        # to any server, so there it has to be an error and nothing more: no
        # resync, no shutdown.
        self.conn = self.env.getConnection()
        self.conn.flushall()

        for payload in (b"", b"\x11" + b"\x00" * 40, b"\x00" * 8):
            try:
                self.conn.execute_command("GRAPH.RESTORE", "undecodable", payload)
                pytest.fail("the payload was accepted")
            except ResponseError:
                # the refusal this test is after; the next payload
                continue

        assert self.conn.exists("undecodable") == 0
        assert self.conn.ping()

    def test_12_copy_keeps_vectors(self):
        # an earlier test leaves a replicated server, started without DEBUG,
        # which a spawned server then refuses; this one reloads, so it starts
        # its own
        self.env.stop()
        type(self).env, type(self).db = Env(enableDebugCommand=True)
        type(self).conn = self.env.getConnection()

        # vecf32 values are kept apart from an entity's other properties;
        # a copy, and a reload of it, must carry them at dense ids (every :D)
        # and sparse ones (one :V in a hundred)
        src = self.db.select_graph("vectors_src")
        src.query("""UNWIND range(0, 299) AS i
                     CREATE (:V {i: i, v: vecf32([i, 0.5])})-[:R {v: vecf32([i])}]->(:D {v: vecf32([i])})""")
        src.query("MATCH (n:V)-[r:R]->() WHERE n.i % 100 <> 0 REMOVE n.v, r.v")
        dense = "MATCH (n:V)-[:R]->(d:D) RETURN n.i, d.v ORDER BY n.i"
        dense_expected = [[i, [float(i)]] for i in range(300)]
        src.query("""CREATE VECTOR INDEX FOR (n:V) ON (n.v)
                     OPTIONS {dimension: 2, similarityFunction: 'euclidean'}""")
        # the index builds in the background, on creation and on each load
        wait_on_index(src, "V", timeout=60)

        self.graph_copy("vectors_src", "vectors_dst")
        dst = self.db.select_graph("vectors_dst")
        wait_on_index(dst, "V", timeout=60)
        self.assert_graph_eq(src, dst)

        q = "MATCH (n:V)-[r:R]->() WHERE n.v IS NOT NULL RETURN n.i, n.v, r.v ORDER BY n.i"
        expected = [[i, [float(i), 0.5], [float(i)]] for i in (0, 100, 200)]
        knn = """CALL db.idx.vector.queryNodes('V', 'v', 2, vecf32([99, 0.5]))
                 YIELD node RETURN node.i ORDER BY node.i"""
        for g in (src, dst):
            assert g.query(q).result_set == expected
            assert g.query(knn).result_set == [[0], [100]]
            assert g.query(dense).result_set == dense_expected

        # the copy is independent of its source
        dst.query("MATCH (n:V {i: 0}) SET n.v = vecf32([7, 7])")
        assert src.query("MATCH (n:V {i: 0}) RETURN n.v").result_set == [[[0.0, 0.5]]]

        self.conn.execute_command("DEBUG", "RELOAD")
        wait_on_index(src, "V", timeout=60)
        assert dst.query("MATCH (n:V {i: 0}) RETURN n.v").result_set == [[[7.0, 7.0]]]
        assert dst.query(dense).result_set == dense_expected
        assert src.query(q).result_set == expected
        assert src.query(knn).result_set == [[0], [100]]

        src.delete()
        dst.delete()


# A REPLICA THAT CANNOT DECODE A REPLICATED GRAPH.RESTORE has to ask its master
# for a full resync. The master already made the copy before it replicated the
# command, and Redis does not break the link over a module command's error
# reply, so without the resync the replica goes on without the key and nothing
# says so. A real master cannot produce an undecodable payload (a Rust master
# writes what a Rust replica reads, and no C master is available here), so this
# is a stand-in that speaks just enough of the replication protocol: it answers
# the handshake, hands over an empty RDB and streams one undecodable
# GRAPH.RESTORE. A replica that resyncs comes back with a PSYNC that does not
# continue the master's replication stream.
EMPTY_RDB = bytes.fromhex(
    "524544495330303131fa0972656469732d76657205372e322e30fa0a72656469732d62697473"
    "c040fa056374696d65c26d08bc65fa08757365642d6d656dc2b0c41000fa08616f662d626173"
    "65c000fff06e3bfec0ff5aa2")


class FakeMaster():
    def __init__(self, restore_payload):
        self.restore_payload = restore_payload
        self.psyncs = []  # the arguments of every PSYNC a replica sent
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", 0))  # the server may be in another container
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.stopped = False
        threading.Thread(target=self._accept, daemon=True).start()

    def stop(self):
        self.stopped = True
        self.sock.close()

    def _accept(self):
        while not self.stopped:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    @staticmethod
    def _command(stream):
        line = stream.readline()
        if not line:
            return None
        args = []
        for _ in range(int(line[1:])):
            length = int(stream.readline()[1:])
            args.append(stream.read(length))
            stream.read(2)
        return args

    def _serve(self, conn):
        stream = conn.makefile("rb")
        try:
            while True:
                args = self._command(stream)
                if args is None:
                    return
                name = args[0].upper()
                if name == b"PING":
                    conn.sendall(b"+PONG\r\n")
                elif name == b"REPLCONF":
                    # ACK and GETACK take no reply: an answer would be read as
                    # a command of the stream
                    if args[1].upper() not in (b"ACK", b"GETACK"):
                        conn.sendall(b"+OK\r\n")
                elif name == b"PSYNC":
                    first = len(self.psyncs) == 0
                    self.psyncs.append([a.decode() for a in args[1:]])
                    conn.sendall(b"+FULLRESYNC " + b"a" * 40 + b" 0\r\n")
                    conn.sendall(b"$%d\r\n" % len(EMPTY_RDB) + EMPTY_RDB)
                    if first:
                        time.sleep(0.5)
                        conn.sendall(
                            b"*3\r\n$13\r\nGRAPH.RESTORE\r\n$1\r\ng\r\n$%d\r\n%s\r\n"
                            % (len(self.restore_payload), self.restore_payload))
        except (OSError, ValueError):
            return


class testGraphRestoreResync():
    @classmethod
    def setup_class(cls):
        if SANITIZER:
            pytest.skip("replication under a sanitizer is not reliable")
        # A PRIVATE SERVER, and that is what the immutable CACHE_SIZE (at its default) is for:
        # the flow matrix sends a file whose Env() sets one to a spawned instance rather than
        # the shared service container, where REPLICAOF NO ONE would be run against the shared
        # server. A spawned server may itself be a sibling container, so the fake master listens
        # on every interface and the server is given the address `_master_host` finds.
        cls.env, cls.db = Env(env='oss', moduleArgs='CACHE_SIZE 25')
        cls.conn = cls.env.getConnection()

    def _master_host(self):
        # Where the server finds this process. A local server shares the host. In CI the
        # server is a sibling container on the job's docker network, which resolves the
        # job container by its hostname, and 127.0.0.1 there is the server itself.
        if self.env.host in ("localhost", "127.0.0.1"):
            return "127.0.0.1"
        return socket.gethostname()

    def test01_an_undecodable_replicated_restore_forces_a_full_resync(self):
        # a payload no reader can decode: the first byte is a name length, and
        # the payload ends right after it
        master = FakeMaster(b"\x11" + b"\x00" * 40)
        try:
            self.conn.execute_command("REPLICAOF", self._master_host(), master.port)

            # the replica attaches, takes the restore, cannot decode it and
            # reattaches after REPLICAOF NO ONE, which drops the replication id
            # it had from this master
            deadline = time.time() + 30
            while time.time() < deadline and len(master.psyncs) < 2:
                time.sleep(0.2)

            assert len(master.psyncs) >= 2, (
                "the replica never asked again: it went on without the key")
            # a partial resync would continue the stream the replica just
            # diverged from: it would name this master's replication id. The
            # reconnect names a different one (its own) or none, which this
            # master can only answer with a full resync.
            assert master.psyncs[1][0] != "a" * 40
        finally:
            self.conn.execute_command("REPLICAOF", "NO", "ONE")
            master.stop()
