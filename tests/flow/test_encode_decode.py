import re

from common import *
from index_utils import *
from random_graph import (
    ALL_OPS,
    create_random_graph,
    create_random_schema,
    run_random_graph_ops,
)

GRAPH_ID = "encode_decode"


def compare_nodes_result_set(env, result_set_a, result_set_b):
    env.assertEquals(len(result_set_a), len(result_set_b))
    for i in range(0, len(result_set_a)):
        env.assertEquals(result_set_a[i][0].id, result_set_b[i][0].id)
        env.assertEquals(set(result_set_a[i][0].labels), set(result_set_b[i][0].labels))
        env.assertEquals(result_set_a[i][0].properties, result_set_b[i][0].properties)


class test_encode_decode(FlowTestsBase):
    def __init__(self):
        self.env, self.db = Env(
            moduleArgs="VKEY_MAX_ENTITY_COUNT 10 NODE_CREATION_BUFFER 100",
            enableDebugCommand=True,
        )
        self.redis_con = self.env.getConnection()
        self.graph = self.db.select_graph(GRAPH_ID)

    def tearDown(self):
        try:
            self.graph.delete()
        except Exception as e:
            # tolerate missing graph key and dead server (e.g. ASAN timeout)
            msg = str(e).lower()
            if "empty key" not in msg and "connection" not in msg:
                raise

    def test_01_nodes_over_multiple_keys(self):
        # Create 3 nodes meta keys
        self.graph.query("UNWIND range(0,20) as i CREATE (:Node {val:i})")
        # Return all the nodes, before and after saving & loading the RDB, and check equality
        query = "MATCH (n:Node) return n"
        expected = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        self.env.assertEquals(expected.result_set, actual.result_set)

    def test_02_no_compaction_on_nodes_delete(self):
        # Create 20 nodes meta keys
        self.graph.query("UNWIND range(0, 20) as i CREATE (:Node)")
        # Return all the nodes, before and after saving & loading the RDB, and check equality
        query = "MATCH (n:Node) WITH n ORDER by id(n) return COLLECT(id(n))"
        expected_full_graph_nodes_id = self.graph.query(query)

        # Delete 3 nodes.
        self.graph.query("MATCH (n:Node) WHERE id(n) IN [7, 14, 20] DELETE n")
        expected_nodes_id_after_delete = self.graph.query(query)

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual = self.graph.query(query)
        # Validate no compaction, all IDs are the same
        self.env.assertEquals(
            expected_nodes_id_after_delete.result_set, actual.result_set
        )

        # Validate reuse of node ids - create 3 nodes.
        self.graph.query("UNWIND range (0, 2) as i CREATE (:Node)")
        actual = self.graph.query(query)
        self.env.assertEquals(
            expected_full_graph_nodes_id.result_set, actual.result_set
        )

    def test_03_edges_over_multiple_keys(self):
        # Create 3 edges meta keys
        self.graph.query("UNWIND range(0,20) as i CREATE (:Src)-[:R {val:i}]->(:Dest)")
        # Return all the edges, before and after saving & loading the RDB, and check equality
        query = "MATCH (:Src)-[e:R]->(:Dest) return e"
        expected = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        self.env.assertEquals(expected.result_set, actual.result_set)

    def test_04_no_compaction_on_edges_delete(self):
        # Create 3 nodes meta keys
        self.graph.query("UNWIND range(0,20) as i CREATE (:Src)-[:R]->(:Dest)")
        # Return all the edges, before and after saving & loading the RDB, and check equality
        query = (
            "MATCH (:Src)-[e:R]->(:Dest) WITH e ORDER by id(e) return COLLECT(id(e))"
        )
        expected_full_graph_nodes_id = self.graph.query(query)
        # Delete 3 edges.
        self.graph.query(
            "MATCH (:Src)-[e:R]->(:Dest) WHERE id(e) IN [7,14,20] DELETE e"
        )
        expected_nodes_id_after_delete = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        # Validate no compaction, all IDs are the same
        self.env.assertEquals(
            expected_nodes_id_after_delete.result_set, actual.result_set
        )
        # Validate reuse of edges ids - create 3 edges.
        self.graph.query("UNWIND range (0,2) as i CREATE (:Src)-[:R]->(:Dest)")
        actual = self.graph.query(query)
        self.env.assertEquals(
            expected_full_graph_nodes_id.result_set, actual.result_set
        )

    def test_05_multiple_edges_over_multiple_keys(self):
        # Create 3 edges meta keys
        self.graph.query(
            "CREATE (n1:Src {val:1}), (n2:Dest {val:2}) WITH n1, n2 UNWIND range(0,20) as i CREATE (n1)-[:R {val:i}]->(n2)"
        )
        # Return all the edges, before and after saving & loading the RDB, and check equality
        query = "MATCH (:Src)-[e:R]->(:Dest) return e"
        expected = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        self.env.assertEquals(expected.result_set, actual.result_set)

    def test_06_no_compaction_on_multiple_edges_delete(self):
        # Create 3 nodes meta keys
        self.graph.query(
            "CREATE (n1:Src {val:1}), (n2:Dest {val:2}) WITH n1, n2 UNWIND range(0,20) as i CREATE (n1)-[:R]->(n2)"
        )
        # Return all the edges, before and after saving & loading the RDB, and check equality
        query = (
            "MATCH (:Src)-[e:R]->(:Dest) WITH e ORDER by id(e) return COLLECT(id(e))"
        )
        expected_full_graph_nodes_id = self.graph.query(query)
        # Delete 3 edges.
        self.graph.query(
            "MATCH (:Src)-[e:R]->(:Dest) WHERE id(e) IN [7,14,20] DELETE e"
        )
        expected_nodes_id_after_delete = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        # Validate no compaction, all IDs are the same
        self.env.assertEquals(
            expected_nodes_id_after_delete.result_set, actual.result_set
        )
        # Validate reuse of edges ids - create 3 edges.
        self.graph.query(
            "MATCH (n1:Src {val:1}), (n2:Dest {val:2}) WITH n1, n2 UNWIND range (0,2) as i CREATE (n1)-[:R]->(n2)"
        )
        actual = self.graph.query(query)
        self.env.assertEquals(
            expected_full_graph_nodes_id.result_set, actual.result_set
        )

    def test_07_index_after_encode_decode_in_v7(self):
        create_node_range_index(self.graph, "N", "val", sync=True)
        # Verify indices exists.
        plan = str(self.graph.explain("MATCH (n:N {val:1}) RETURN n"))
        self.env.assertIn("Index Scan", plan)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        # Verify indices exists after loading RDB.
        plan = str(self.graph.explain("MATCH (n:N {val:1}) RETURN n"))
        self.env.assertIn("Index Scan", plan)

    def test_08_multiple_graphs_with_index(self):
        # Create a multi-key graph.
        self.graph.query(
            "UNWIND range(0,21) AS i CREATE (a:L {v: i})-[:E]->(b:L2 {v: i})"
        )

        # Create a single-key graph.
        graph2 = Graph(self.redis_con, "v7_graph_2")
        graph2.query("CREATE (a:L {v: 1})-[:E]->(b:L2 {v: 2})")

        # Add an index to the multi-key graph.
        create_node_range_index(self.graph, "L", "v", sync=True)

        # Save RDB and reload from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        # The load should be successful and the index should still be built.
        query = "MATCH (n:L {v:1}) RETURN n.v"
        plan = str(self.graph.explain(query))
        self.env.assertIn("Index Scan", plan)
        expected = [[1]]
        actual = self.graph.query(query)
        self.env.assertEquals(actual.result_set, expected)

    def test_09_multiple_reltypes(self):
        # Create 10 nodes
        self.graph.query("UNWIND range(0,10) as v CREATE (:L {v: v})")
        # Create 3 edges of different relation types connecting 6 different nodes
        self.graph.query("MATCH (a:L {v: 1}), (b:L {v: 2}) CREATE (a)-[:R1]->(b)")
        self.graph.query("MATCH (a:L {v: 3}), (b:L {v: 4}) CREATE (a)-[:R2]->(b)")
        self.graph.query("MATCH (a:L {v: 5}), (b:L {v: 6}) CREATE (a)-[:R3]->(b)")

        # Retrieve all the edges before and after saving & loading the RDB to check equality
        query = "MATCH (:L)-[e]->(:L) RETURN ID(e), type(e) ORDER BY ID(e)"
        expected = self.graph.query(query)

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual = self.graph.query(query)
        self.env.assertEquals(expected.result_set, actual.result_set)

    # test changes to the VKEY_MAX_ENTITY_COUNT configuration are reflected in
    # the number of virtual keys created
    def test_10_vkey_max_entity_count(self):
        logfilename = self.env.envRunner._getFileName("master", ".log")
        logfile = open(f"{self.env.logDir}/{logfilename}")
        log = logfile.read()

        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 10)
        self.env.assertEqual(response, "OK")

        # Create 30 nodes
        self.graph.query("UNWIND range(0, 30) as v CREATE (:L {v: v})")

        # Save RDB & Load from RDB
        self.redis_con.save()

        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 5)
        self.env.assertEqual(response, "OK")

        # Save RDB & Load from RDB
        self.redis_con.save()

        #log = logfile.read()

        #matches = re.findall(f"Created (.) virtual keys for graph {GRAPH_ID}", log)

        #self.env.assertEqual(matches, ["3", "6"])

        #matches = re.findall(f"Deleted (.) virtual keys for graph {GRAPH_ID}", log)

        #self.env.assertEqual(matches, ["3", "6"])

    def test_11_decode_single_edge_relation_with_deleted_nodes(self):
        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 20000)
        self.env.assertEqual(response, "OK")

        # Create 60000 nodes and 30000 edges
        self.graph.query(
            "UNWIND range(0, 30000) as v CREATE (:L {v: v})-[:R]->(:M {v: v})"
        )

        # Delete 20000 nodes and 10000 edges
        self.graph.query("MATCH (n:L)-[:R]->(m:M) WHERE id(n) <= 20000 DELETE n, m")

        res_before = self.graph.query(
            "MATCH (n:L)-[r:R]->(m:M) RETURN id(n), id(r), id(m)"
        )

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        # Validate all data lodaed correctly
        res_after = self.graph.query(
            "MATCH (n:L)-[r:R]->(m:M) RETURN id(n), id(r), id(m)"
        )
        self.env.assertEquals(res_before.result_set, res_after.result_set)

    def test_12_decode_multi_edge_relation_with_deleted_nodes(self):
        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 20000)
        self.env.assertEqual(response, "OK")

        # Create 60000 nodes and 60000 edges
        self.graph.query(
            "UNWIND range(0, 30000) as v CREATE (n:L {v: v}), (m:M {v: v}) WITH n, m CREATE (n)-[:R]->(m), (n)-[:R]->(m)"
        )

        # Delete 20000 nodes and 40000 edges
        self.graph.query("MATCH (n:L)-[:R]->(m:M) WHERE id(n) <= 20000 DELETE n, m")

        res_before = self.graph.query(
            "MATCH (n:L)-[r:R]->(m:M) RETURN id(n), id(r), id(m)"
        )

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        # Validate all data lodaed correctly
        res_after = self.graph.query(
            "MATCH (n:L)-[r:R]->(m:M) RETURN id(n), id(r), id(m)"
        )
        self.env.assertEquals(res_before.result_set, res_after.result_set)

    def test_14_large_label_matrix_encode_decode(self):
        # Regression test for standalone blob boundary bug.
        # 63999 nodes of label :foo produce a label matrix h-vector of
        # ~255996 bytes, which falls in the [255993, 256000] gap where
        # standalone blobs were written raw (no length prefix) but read back
        # as inline buffers (expecting a length prefix) — causing a crash.
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 100000)
        self.env.assertEqual(response, "OK")

        self.graph.query("UNWIND range(1, 63999) AS id CREATE (:foo {id:id})")

        expected = self.graph.query("MATCH (n:foo) RETURN count(n)")

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual = self.graph.query("MATCH (n:foo) RETURN count(n)")
        self.env.assertEquals(expected.result_set, actual.result_set)

    def test_13_random_graph(self):
        nodes, edges = create_random_schema()
        res = create_random_graph(self.graph, nodes, edges)

        nodes_before = self.graph.query("MATCH (n) RETURN n")
        edges_before = self.graph.query("MATCH ()-[e]->() RETURN e")

        self.redis_con.execute_command("DEBUG", "RELOAD")

        nodes_after = self.graph.query("MATCH (n) RETURN n")
        edges_after = self.graph.query("MATCH ()-[e]->() RETURN e")

        compare_nodes_result_set(
            self.env, nodes_before.result_set, nodes_after.result_set
        )
        self.env.assertEquals(edges_before.result_set, edges_after.result_set)

        res = run_random_graph_ops(self.graph, nodes, edges, ALL_OPS)

        nodes_before = self.graph.query("MATCH (n) RETURN n")
        edges_before = self.graph.query("MATCH ()-[e]->() RETURN e")

        self.redis_con.execute_command("DEBUG", "RELOAD")

        nodes_after = self.graph.query("MATCH (n) RETURN n")
        edges_after = self.graph.query("MATCH ()-[e]->() RETURN e")

        compare_nodes_result_set(
            self.env, nodes_before.result_set, nodes_after.result_set
        )
        self.env.assertEquals(edges_before.result_set, edges_after.result_set)

    def test_15_varied_label_sizes(self):
        # verify that a graph with multiple labels of different sizes
        # and cross-label edges survives encode / decode
        sizes = {"S": 10, "M": 100, "L": 1000, "XL": 2000}
        for label, count in sizes.items():
            self.graph.query(
                f"UNWIND range(1, {count}) AS id CREATE (:{label} {{id:id}})"
            )

        # connect nodes across labels
        self.graph.query(
            "MATCH (a:S), (b:M) WHERE a.id = b.id CREATE (a)-[:R]->(b)"
        )

        expected = {}
        for label in sizes:
            expected[label] = self.graph.query(
                f"MATCH (n:{label}) RETURN count(n)"
            )
        expected_edges = self.graph.query("MATCH ()-[e:R]->() RETURN count(e)")

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        for label in sizes:
            actual = self.graph.query(f"MATCH (n:{label}) RETURN count(n)")
            self.env.assertEquals(expected[label].result_set, actual.result_set)
        actual_edges = self.graph.query("MATCH ()-[e:R]->() RETURN count(e)")
        self.env.assertEquals(expected_edges.result_set, actual_edges.result_set)

    def test_16_deletions_across_labels(self):
        # verify that deleted entities across multiple labels and their
        # connecting edges survive encode / decode
        self.graph.query("UNWIND range(1, 500) AS id CREATE (:A {id:id})")
        self.graph.query("UNWIND range(1, 500) AS id CREATE (:B {id:id})")
        self.graph.query(
            "MATCH (a:A), (b:B) WHERE a.id = b.id CREATE (a)-[:E]->(b)"
        )

        # delete a portion from each label
        self.graph.query("MATCH (n:A) WHERE n.id <= 200 DELETE n")
        self.graph.query("MATCH (n:B) WHERE n.id <= 300 DELETE n")

        expected_a = self.graph.query("MATCH (n:A) RETURN count(n)")
        expected_b = self.graph.query("MATCH (n:B) RETURN count(n)")
        expected_e = self.graph.query("MATCH ()-[e:E]->() RETURN count(e)")

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual_a = self.graph.query("MATCH (n:A) RETURN count(n)")
        actual_b = self.graph.query("MATCH (n:B) RETURN count(n)")
        actual_e = self.graph.query("MATCH ()-[e:E]->() RETURN count(e)")
        self.env.assertEquals(expected_a.result_set, actual_a.result_set)
        self.env.assertEquals(expected_b.result_set, actual_b.result_set)
        self.env.assertEquals(expected_e.result_set, actual_e.result_set)

    def test_17_large_string_properties(self):
        # verify that nodes with large string properties survive
        # encode / decode
        sizes = [100, 1000, 5000, 10000]
        for i, sz in enumerate(sizes):
            val = 'a' * sz
            self.graph.query(
                "CREATE (:Str {id: $id, val: $val})",
                params={'id': i, 'val': val}
            )

        expected = self.graph.query(
            "MATCH (n:Str) RETURN n.id, size(n.val) ORDER BY n.id"
        )

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual = self.graph.query(
            "MATCH (n:Str) RETURN n.id, size(n.val) ORDER BY n.id"
        )
        self.env.assertEquals(expected.result_set, actual.result_set)

    def test_18_encode_decode_preserves_pending_deltas(self):
        # Regression test for replica divergence right after a full sync.
        #
        # A graph's matrices keep pending changes in delta-plus / delta-minus
        # that aren't necessarily merged into the main matrix. The RDB encodes
        # M / DP / DM separately and the decoder must restore them as-is (and
        # rebuild each matrix's transpose from all three) rather than merging
        # them together - the old decoder called Graph_ApplyAllPending, which
        # merged DP / DM into M.
        #
        # A merge is logically equivalent but reorders a DeltaMatrixIterator,
        # so on the master (which keeps the split) an order-sensitive query
        # such as `MATCH (n:L) RETURN n` - a label scan iterates the label
        # matrix directly - could return entities in a different order than on
        # a replica that merged during its full sync. DEBUG RELOAD runs the
        # exact same encode/decode path a replica uses, so a correct round-trip
        # must leave every query - forward and reverse - returning identical,
        # identically-ordered results.
        g = self.graph

        # build a graph with several labels and relationships, then delete a
        # portion so the matrices carry pending deletions (delta-minus) and the
        # datablocks carry deleted-entity gaps
        g.query("UNWIND range(0, 999) AS i CREATE (:L {v: i})-[:R]->(:M {v: i})")
        g.query("MATCH (:L)-[e:R]->(:M) WHERE e.v % 3 = 0 DELETE e")
        g.query("MATCH (n:M) WHERE n.v % 5 = 0 DELETE n")

        # order-sensitive snapshots - intentionally no ORDER BY, so the result
        # order reflects the underlying matrix iteration order
        queries = [
            "MATCH (n:L) RETURN n.v",                       # label scan (fwd)
            "MATCH (n:M) RETURN n.v",                       # label scan (fwd)
            "MATCH (n:L)-[e:R]->(m:M) RETURN n.v, e.v, m.v",# forward traverse
            "MATCH (m:M)<-[e:R]-(n:L) RETURN m.v, e.v, n.v",# reverse (transpose)
        ]
        expected = [g.query(q).result_set for q in queries]

        # Save RDB & Load from RDB - the same encode/decode a replica performs
        # during a full sync
        self.redis_con.execute_command("DEBUG", "RELOAD")

        for q, exp in zip(queries, expected):
            self.env.assertEquals(g.query(q).result_set, exp)

    def test_19_load_matrices_larger_than_the_node_capacity(self):
        # A dump carries each matrix with the dimension its writer gave it, and
        # a traversal multiplies a frontier of exactly Graph_NodeCap by it.
        # GraphBLAS rejects a larger operand, a release build does not check,
        # so a graph whose matrices outgrew the loader's capacity answered every
        # traversal with nothing and logged nothing. A Rust master does this to
        # a C replica: its capacity grows in 25% steps. A server with a larger
        # NODE_CREATION_BUFFER writes the same shape, which is what is used
        # here: its matrices are one 16384-node block, the loader's are 128.
        self.redis_con.flushall()
        self.env.stop()

        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 16384", enableDebugCommand=True
        )
        writer = self.env.getConnection()
        writer_graph = self.db.select_graph("oversized")
        writer_graph.query(
            "CREATE (:A {v: 0})-[:R]->(:B {v: 1}), (:A {v: 2})-[:R]->(:B {v: 3})"
        )
        payload = writer.dump("oversized")
        # flush before stopping: a graph still in the keyspace at shutdown is
        # reported as a leak by the sanitizer build
        writer.flushall()
        self.env.stop()

        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 128", enableDebugCommand=True
        )
        self.redis_con = self.env.getConnection()
        self.redis_con.restore("oversized", 0, payload)
        self.graph = self.db.select_graph("oversized")

        # forward and reverse (the transpose) traversals, typed and untyped
        for query, expected in (
            ("MATCH (a:A)-[:R]->(b:B) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
            ("MATCH (a:A)-[]->(b) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
            ("MATCH (b:B)<-[:R]-(a:A) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
        ):
            self.env.assertEquals(self.graph.query(query).result_set, expected)

        # still writable and traversable after the load
        self.graph.query("MATCH (a:A {v: 0}) CREATE (a)-[:R]->(:B {v: 9})")
        res = self.graph.query("MATCH (:A {v: 0})-[:R]->(b:B) RETURN b.v ORDER BY b.v")
        self.env.assertEquals(res.result_set, [[1], [9]])

    def test_20_load_matrices_smaller_than_the_node_capacity(self):
        # The opposite of test_19: a dump whose matrices are shorter than the
        # loader's node capacity. They are left alone at load, and grown to the
        # capacity the first time a query or a write needs them, so the graph
        # must answer the same before and after it outgrows the dimension it
        # was loaded with.
        self.redis_con.flushall()
        self.env.stop()

        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 128", enableDebugCommand=True
        )
        writer = self.env.getConnection()
        writer_graph = self.db.select_graph("undersized")
        writer_graph.query(
            "CREATE (:A {v: 0})-[:R]->(:B {v: 1}), (:A {v: 2})-[:R]->(:B {v: 3})"
        )
        payload = writer.dump("undersized")
        # flush before stopping: a graph still in the keyspace at shutdown is
        # reported as a leak by the sanitizer build
        writer.flushall()
        self.env.stop()

        # the loader's capacity is a 16384-node block, the dump's matrices 128
        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 16384", enableDebugCommand=True
        )
        self.redis_con = self.env.getConnection()
        self.redis_con.restore("undersized", 0, payload)
        self.graph = self.db.select_graph("undersized")

        queries = (
            ("MATCH (a:A)-[:R]->(b:B) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
            ("MATCH (a:A)-[]->(b) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
            ("MATCH (b:B)<-[:R]-(a:A) RETURN a.v, b.v ORDER BY a.v", [[0, 1], [2, 3]]),
        )
        for query, expected in queries:
            self.env.assertEquals(self.graph.query(query).result_set, expected)

        # grow well past the dimension the matrices were loaded with, then
        # connect a node from each side of it
        self.graph.query("UNWIND range(1, 40000) AS i CREATE (:A {v: 100000 + i})")
        self.graph.query(
            "MATCH (a:A {v: 140000}), (b:B {v: 1}) CREATE (a)-[:R]->(b)"
        )
        for query, expected in queries:
            self.env.assertEquals(self.graph.query(query).result_set[:2], expected)
        res = self.graph.query("MATCH (:A)-[e:R]->(:B {v: 1}) RETURN count(e)")
        self.env.assertEquals(res.result_set, [[2]])

    def test_21_load_keeps_label_columns_past_the_node_capacity(self):
        # The node-labels matrix is nodes x labels, so only its rows are a node
        # dimension. A loader whose node capacity is smaller than the graph's
        # label count must not cut the label columns down to it: the node
        # carrying one of the dropped labels would silently lose it.
        self.redis_con.flushall()
        self.env.stop()

        label_count = 150  # more than the loader's 128-node block
        labels = [f"L{i}" for i in range(label_count)]
        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 16384", enableDebugCommand=True
        )
        writer = self.env.getConnection()
        writer_graph = self.db.select_graph("labels")
        # one node: the loader's capacity stays a single block
        writer_graph.query("CREATE (:" + ":".join(labels) + " {v: 1})")
        payload = writer.dump("labels")
        # flush before stopping: a graph still in the keyspace at shutdown is
        # reported as a leak by the sanitizer build
        writer.flushall()
        self.env.stop()

        self.env, self.db = Env(
            moduleArgs="NODE_CREATION_BUFFER 128", enableDebugCommand=True
        )
        self.redis_con = self.env.getConnection()
        self.redis_con.restore("labels", 0, payload)
        self.graph = self.db.select_graph("labels")

        res = self.graph.query("MATCH (n) RETURN labels(n)")
        self.env.assertEquals(sorted(res.result_set[0][0]), sorted(labels))
        for label in ("L0", "L127", "L128", "L149"):
            res = self.graph.query(f"MATCH (n:{label}) RETURN n.v")
            self.env.assertEquals(res.result_set, [[1]])
