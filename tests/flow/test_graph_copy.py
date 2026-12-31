import os
import time
import socket
import threading
from graph_utils import graph_eq
from redis import BusyLoadingError, ResponseError
from constraint_utils import create_constraint
from common import Env, Environment, FalkorDB, SANITIZER, VALGRIND
from random_graph import create_random_schema, create_random_graph

GRAPH_ID = "graph_copy"

# the payload a Rust master replicates for GRAPH.COPY, as GRAPH.RESTORE
# captured from falkordb-server:edge-rs-redis (sha256:5ec01c17), of a graph with
# an indexed label, a parallel edge, a deleted node and mixed property types
def rust_payload():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "resources", "rust_graph_copy_payload.bin")
    with open(path, "rb") as f:
        return f.read()

# the same payload as a C master writes it: Rust's has a type byte ahead of each
# value, C's doesn't
def untagged(payload):
    TAG_BYTES = 0
    out = b""
    i = 0
    while i < len(payload):
        tag = payload[i]
        size = 8
        if tag == TAG_BYTES:  # 8 bytes length, followed by the bytes
            size += int.from_bytes(payload[i + 1:i + 9], "little")
        out += payload[i + 1:i + 1 + size]
        i += 1 + size
    return out

# tests the GRAPH.COPY command
class testGraphCopy():
    def __init__(self):
        self.env, self.db = Env(enableDebugCommand=True)
        self.conn = self.env.getConnection()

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
                self.env.assertTrue(graph_eq(A, B))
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
            self.env.assertTrue(False)
        except Exception:
            pass

        try:
            self.conn.execute_command("GRAPH.COPY", src, dest, 3)
            self.env.assertTrue(False)
        except Exception:
            pass

        # src graph doesn't exists
        try:
            self.graph_copy(src, dest)
            self.env.assertTrue(False)
        except Exception:
            pass

        # src key isn't a graph
        self.conn.set(src, 1)

        try:
            self.graph_copy(src, dest)
            self.env.assertTrue(False)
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
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertIn("destination key already exists", str(e))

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
        self.env.assertTrue(self.conn.type(src)  == 'graphdata')
        self.env.assertTrue(self.conn.type(dest) == 'graphdata')

        dest_graph = self.db.select_graph(dest)
        
        # make sure both src and dest graph are empty
        src_node_count = src_graph.query("MATCH (n) RETURN count(n)").result_set[0][0]
        dest_node_count = dest_graph.query("MATCH (n) RETURN count(n)").result_set[0][0]
        self.env.assertEqual(src_node_count, 0)
        self.env.assertEqual(dest_node_count, 0)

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
        self.env.assertEqual(self.db.config_get("VKEY_MAX_ENTITY_COUNT"), 1)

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
        # skip test if we're running under Valgrind or sanitizer
        if VALGRIND or SANITIZER:
            self.env.skip() # valgrind is not working correctly with replication

        # make sure the GRAPH.COPY command is replicated

        # stop old environment
        self.env.stop()

        # start a new environment, one which have a master and a replica
        self.env, self.db = Env(env='oss', useSlaves=True)

        master_con = self.env.getConnection()
        self.conn = master_con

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

        # make sure dest graph was replicated
        # assuming replica port is env port+1
        replica_db = FalkorDB("localhost", self.env.port+1)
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
        self.conn = self.env.getConnection()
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

    def test_10_restore_payload_of_either_engine(self):
        # a Rust master replicates GRAPH.COPY in a different layout than a C
        # master does, a replica of either has to end up with the copy
        # issue #4118: the Rust layout crashed the server
        self.conn = self.env.getConnection()

        tagged = rust_payload()
        for payload in (tagged, untagged(tagged)):
            self.conn.flushall()
            res = self.conn.execute_command("GRAPH.RESTORE", "restored", payload)
            self.env.assertEquals(res, "OK")

            g = self.db.select_graph("restored")

            # properties, node 5 was deleted
            res = g.ro_query("MATCH (n:N) RETURN n.v, n.s ORDER BY n.v").result_set
            self.env.assertEquals(res, [[1, "n1"], [2, "n2"], [3, "n3"], [4, "n4"]])

            res = g.ro_query("""MATCH (n:N {v: 1})
                                RETURN n.f, n.b, n.a, n.p.latitude, n.e,
                                       toString(n.d)""").result_set
            self.env.assertEquals(res,
                    [[1.5, True, [1, "x", [2.5]], 1.5, [1, 2], "2026-01-01"]])

            # edges, two of them connect the same nodes
            res = g.ro_query("""MATCH (a)-[e:R]->(b)
                                RETURN a.v, e.w, b.v ORDER BY e.w""").result_set
            self.env.assertEquals(res,
                    [[1, 1, 2], [2, 2, 3], [3, 3, 4], [1, 10, 2]])

            # index
            q = "MATCH (n:N {v: 3}) RETURN n.s"
            self.env.assertContains("Node By Index Scan", str(g.explain(q)))
            self.env.assertEquals(g.ro_query(q).result_set, [["n3"]])

            # the restored graph is writable
            res = g.query("CREATE (:N {v: 6})-[:R]->(:N {v: 7})")
            self.env.assertEquals(res.nodes_created, 2)
            self.env.assertEquals(res.relationships_created, 1)

        # clean up
        self.conn.flushall()

    def test_11_undecodable_payload_is_refused(self):
        # a payload that can't be decoded gets an error, it doesn't crash the
        # server and leaves no key behind
        self.conn = self.env.getConnection()
        self.conn.flushall()

        tagged = rust_payload()
        plain  = untagged(tagged)

        payloads = [b"", b"\x00", b"\x00" * 64, b"\xff" * 64]

        # payloads cut short, at every part of the encoding. among them cuts
        # between a relation's matrix and its parallel edges, where the matrix
        # still holds pointers of the process which wrote the payload
        for payload in (tagged, plain):
            payloads += [payload[:n] for n in range(1, len(payload), 101)]

        # the header: the graph's name, 6 counts, a flag for its only relation
        # and the number of keys the graph is split across. a value takes 9
        # bytes, the name another len("restored\0")
        node_count = 9 + len("restored") + 1
        key_count  = node_count + 7 * 9

        # a node count far beyond what the payload holds
        # and a payload which claims to be only half of the graph
        for offset, value in ((node_count, 1 << 40), (key_count, 2)):
            i = offset + 1  # skip the type byte
            payload = tagged[:i] + value.to_bytes(8, "little") + tagged[i + 8:]
            payloads += [payload, untagged(payload)]

        for payload in payloads:
            try:
                self.conn.execute_command("GRAPH.RESTORE", "restored", payload)
                self.env.assertTrue(False, message="payload was accepted")
            except ResponseError as e:
                self.env.assertContains("invalid payload", str(e))

        self.env.assertEquals(self.conn.exists("restored"), 0)

        # the server decodes a healthy payload after all of the above
        self.conn.execute_command("GRAPH.RESTORE", "restored", tagged)
        res = self.db.select_graph("restored").ro_query("MATCH (n) RETURN count(n)")
        self.env.assertEquals(res.result_set, [[4]])

        # clean up
        self.conn.flushall()


# a master only replicates a GRAPH.RESTORE its replica can decode, so the test
# below attaches the replica to a stand-in: it answers the handshake, hands over
# an empty RDB and streams a single undecodable GRAPH.RESTORE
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
        self.sock.bind(("127.0.0.1", 0))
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
    def __init__(self):
        # replication timing doesn't play well with Valgrind/sanitizers
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        self.env, self.db = Env(env='oss')
        self.conn = self.env.getConnection()

    def test_undecodable_replicated_restore_forces_full_resync(self):
        # the master holds a graph the replica failed to decode, going on
        # without it would leave the replica silently diverged
        master = FakeMaster(b"\x11" + b"\x00" * 40)
        try:
            self.conn.execute_command("REPLICAOF", "127.0.0.1", master.port)

            deadline = time.time() + 30
            while time.time() < deadline and len(master.psyncs) < 2:
                time.sleep(0.2)

            # the replica came back, and not to continue the stream it diverged
            # from: it doesn't name this master's replication id
            self.env.assertGreaterEqual(len(master.psyncs), 2)
            self.env.assertNotEqual(master.psyncs[1][0], "a" * 40)
        finally:
            self.conn.execute_command("REPLICAOF", "NO", "ONE")
            master.stop()
