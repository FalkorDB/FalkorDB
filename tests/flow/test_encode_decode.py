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
    assert len(result_set_a) == len(result_set_b)
    for i in range(0, len(result_set_a)):
        assert result_set_a[i][0].id == result_set_b[i][0].id
        assert set(result_set_a[i][0].labels) == set(result_set_b[i][0].labels)
        assert result_set_a[i][0].properties == result_set_b[i][0].properties


class test_encode_decode(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(
            moduleArgs="VKEY_MAX_ENTITY_COUNT 10 NODE_CREATION_BUFFER 100",
            enableDebugCommand=True,
        )
        cls.redis_con = cls.env.getConnection()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def teardown_method(self):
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
        assert expected.result_set == actual.result_set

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
        assert expected_nodes_id_after_delete.result_set == actual.result_set

        # Validate reuse of node ids - create 3 nodes.
        self.graph.query("UNWIND range (0, 2) as i CREATE (:Node)")
        actual = self.graph.query(query)
        assert expected_full_graph_nodes_id.result_set == actual.result_set

    def test_03_edges_over_multiple_keys(self):
        # Create 3 edges meta keys
        self.graph.query("UNWIND range(0,20) as i CREATE (:Src)-[:R {val:i}]->(:Dest)")
        # Return all the edges, before and after saving & loading the RDB, and check equality
        query = "MATCH (:Src)-[e:R]->(:Dest) return e"
        expected = self.graph.query(query)
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        actual = self.graph.query(query)
        assert expected.result_set == actual.result_set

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
        assert expected_nodes_id_after_delete.result_set == actual.result_set
        # Validate reuse of edges ids - create 3 edges.
        self.graph.query("UNWIND range (0,2) as i CREATE (:Src)-[:R]->(:Dest)")
        actual = self.graph.query(query)
        assert expected_full_graph_nodes_id.result_set == actual.result_set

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
        assert expected.result_set == actual.result_set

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
        assert expected_nodes_id_after_delete.result_set == actual.result_set
        # Validate reuse of edges ids - create 3 edges.
        self.graph.query(
            "MATCH (n1:Src {val:1}), (n2:Dest {val:2}) WITH n1, n2 UNWIND range (0,2) as i CREATE (n1)-[:R]->(n2)"
        )
        actual = self.graph.query(query)
        assert expected_full_graph_nodes_id.result_set == actual.result_set

    def test_07_index_after_encode_decode_in_v7(self):
        create_node_range_index(self.graph, "N", "val", sync=True)
        # Verify indices exists.
        plan = str(self.graph.explain("MATCH (n:N {val:1}) RETURN n"))
        assert "Index Scan" in plan
        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")
        # Verify indices exists after loading RDB.
        plan = str(self.graph.explain("MATCH (n:N {val:1}) RETURN n"))
        assert "Index Scan" in plan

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
        assert "Index Scan" in plan
        expected = [[1]]
        actual = self.graph.query(query)
        assert actual.result_set == expected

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
        assert expected.result_set == actual.result_set

    # test changes to the VKEY_MAX_ENTITY_COUNT configuration are reflected in
    # the number of virtual keys created
    def test_10_vkey_max_entity_count(self):
        # env.log_path is redis's --logfile output, bind-mounted from the
        # spawned container under CI or written directly by the server in local
        # dev. Same attribute, same file-handle semantics, no per-mode branch.
        with open(self.env.log_path) as logfile:
            # advance past startup logs; the regex below only matches save events
            logfile.read()

            # Set configuration
            response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 10)
            assert response == "OK"

            # Create 30 nodes
            self.graph.query("UNWIND range(0, 30) as v CREATE (:L {v: v})")

            # Save RDB & Load from RDB
            self.redis_con.save()

            # Set configuration
            response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 5)
            assert response == "OK"

            # Save RDB & Load from RDB
            self.redis_con.save()

            log = logfile.read()

            matches = re.findall(
                f"Created (.) virtual keys for graph {GRAPH_ID}", log)

            assert matches == ["3", "6"]

            matches = re.findall(
                f"Deleted (.) virtual keys for graph {GRAPH_ID}", log)

            assert matches == ["3", "6"]

            # The logger reads the whole message as a printf format and as a C
            # string: a `%` in the graph's name is written as a `%`, and a NUL,
            # which a key can hold after a RENAME, as `\0`.
            self.db.select_graph("vkeys").query("UNWIND range(0, 30) as v CREATE (:L {v: v})")
            self.redis_con.rename("vkeys", "vkeys_50%d\0x")
            self.redis_con.save()
            log = logfile.read()
            assert "Created 6 virtual keys for graph vkeys_50%d\\0x\n" in log
            assert "Deleted 6 virtual keys for graph vkeys_50%d\\0x\n" in log
            self.redis_con.delete("vkeys_50%d\0x")

    def test_11_decode_single_edge_relation_with_deleted_nodes(self):
        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 20000)
        assert response == "OK"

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
        assert res_before.result_set == res_after.result_set

    def test_12_decode_multi_edge_relation_with_deleted_nodes(self):
        # Set configuration
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 20000)
        assert response == "OK"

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
        assert res_before.result_set == res_after.result_set

    def test_14_large_label_matrix_encode_decode(self):
        # Regression test for standalone blob boundary bug.
        # 63999 nodes of label :foo produce a label matrix h-vector of
        # ~255996 bytes, which falls in the [255993, 256000] gap where
        # standalone blobs were written raw (no length prefix) but read back
        # as inline buffers (expecting a length prefix) — causing a crash.
        response = self.db.config_set("VKEY_MAX_ENTITY_COUNT", 100000)
        assert response == "OK"

        self.graph.query("UNWIND range(1, 63999) AS id CREATE (:foo {id:id})")

        expected = self.graph.query("MATCH (n:foo) RETURN count(n)")

        # Save RDB & Load from RDB
        self.redis_con.execute_command("DEBUG", "RELOAD")

        actual = self.graph.query("MATCH (n:foo) RETURN count(n)")
        assert expected.result_set == actual.result_set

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
        assert edges_before.result_set == edges_after.result_set

        res = run_random_graph_ops(self.graph, nodes, edges, ALL_OPS)

        nodes_before = self.graph.query("MATCH (n) RETURN n")
        edges_before = self.graph.query("MATCH ()-[e]->() RETURN e")

        self.redis_con.execute_command("DEBUG", "RELOAD")

        nodes_after = self.graph.query("MATCH (n) RETURN n")
        edges_after = self.graph.query("MATCH ()-[e]->() RETURN e")

        compare_nodes_result_set(
            self.env, nodes_before.result_set, nodes_after.result_set
        )
        assert edges_before.result_set == edges_after.result_set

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
            assert expected[label].result_set == actual.result_set
        actual_edges = self.graph.query("MATCH ()-[e:R]->() RETURN count(e)")
        assert expected_edges.result_set == actual_edges.result_set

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
        assert expected_a.result_set == actual_a.result_set
        assert expected_b.result_set == actual_b.result_set
        assert expected_e.result_set == actual_e.result_set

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
        assert expected.result_set == actual.result_set

    def test_18_user_graph_named_like_internal_placeholder(self):
        # Nothing about a graph's *name* makes it the module's own bookkeeping.
        # The pre-save sweep used to scan the keyspace and decide which
        # graphdata keys were its own virtual keys by matching a prefix on the
        # graph's name, so `SAVE` deleted any user graph that had picked such a
        # name -- silently, and with its data (issue #2773). The save now takes
        # its list of graphs from the module's own registry, which virtual keys
        # were never in, so these names are ordinary.
        names = ["__placeholder_mydata", "__vkey_placeholder_mydata",
                 "__placeholder", "__vkey_placeholder"]

        # VKEY_MAX_ENTITY_COUNT is 10 for this suite, so 200 nodes spans many
        # virtual keys -- this exercises the multi-key save/load path too.
        for name in names:
            self.db.select_graph(name).query(
                "UNWIND range(1, 200) AS i CREATE (:Keep {v:i})")

        query    = "MATCH (n:Keep) RETURN count(n), sum(n.v)"
        expected = [[200, 20100]]

        # `telemetry{...}` keys are excluded -- the module's telemetry flusher
        # writes them on its own schedule, so they would race this snapshot.
        def keyspace():
            return sorted(k for k in self.redis_con.keys("*")
                          if not k.startswith("telemetry"))

        def assert_intact():
            for name in names:
                assert self.redis_con.exists(name)
                assert self.db.select_graph(name).query(query).result_set == expected

        before = keyspace()
        assert_intact()

        # a synchronous SAVE must not destroy them, and must leave the keyspace
        # exactly as it found it -- proving every virtual key it made is gone
        self.redis_con.execute_command("SAVE")
        assert_intact()
        assert keyspace() == before

        # and they must survive a full RDB round-trip, including the second
        # save, which encodes graphs that came back through the load's
        # placeholder path
        self.redis_con.execute_command("DEBUG", "RELOAD")
        assert_intact()
        assert keyspace() == before

        self.redis_con.execute_command("SAVE")
        assert_intact()
        assert keyspace() == before

        for name in names:
            self.db.select_graph(name).delete()

    def test_19_index_on_attribute_named_like_a_field_prefix(self):
        # The RDB carries an index field's bare attribute name, so a name that
        # happens to start with `range:` or `vector:` must come back verbatim
        # rather than being read as a RediSearch field prefix (issue #3239).
        self.graph.query("CREATE (:L {`range:x`: 1, `vector:v`: vecf32([1.0, 2.0])})")
        create_node_range_index(self.graph, "L", "`range:x`", sync=True)
        create_node_vector_index(self.graph, "L", "`vector:v`", dim=2, sync=True)

        query = "CALL db.indexes() YIELD properties RETURN properties"
        assert sorted(self.graph.query(query).result_set[0][0]) == ["range:x", "vector:v"]

        self.redis_con.execute_command("DEBUG", "RELOAD")

        assert sorted(self.graph.query(query).result_set[0][0]) == ["range:x", "vector:v"]

        # and the reloaded index still serves the attribute it was built on
        query = "MATCH (n:L) WHERE n.`range:x` = 1 RETURN count(n)"
        assert "Index Scan" in str(self.graph.explain(query))
        assert self.graph.query(query).result_set == [[1]]

    def test_20_every_fulltext_field_of_a_label_answers_after_reload(self):
        # The load creates a label's fields one at a time, in order: the first Fulltext
        # field builds the label's RediSearch index and each later one is added to it.
        # A query scoped to a later field must still find its term after the reload (an
        # unscoped one would find it even if the field were missing from that index). The
        # Range field between them makes the field types alternate.
        self.graph.query("CREATE (:L {a: 'alpha', n: 1, b: 'bravo', c: 'charlie'})")
        create_node_fulltext_index(self.graph, "L", "a", sync=True)
        create_node_range_index(self.graph, "L", "n", sync=True)
        create_node_fulltext_index(self.graph, "L", "b", "c", sync=True)

        probe = "CALL db.idx.fulltext.queryNodes('L', $t) YIELD node RETURN count(node)"
        terms = ("@a:alpha", "@b:bravo", "@c:charlie")
        for t in terms:
            assert self.graph.query(probe, {"t": t}).result_set == [[1]], t

        self.redis_con.execute_command("DEBUG", "RELOAD")

        for t in terms:
            assert self.graph.query(probe, {"t": t}).result_set == [[1]], t
        query = "MATCH (n:L) WHERE n.n = 1 RETURN count(n)"
        assert "Index Scan" in str(self.graph.explain(query))
        assert self.graph.query(query).result_set == [[1]]


class test_encode_decode_rename(FlowTestsBase):
    # Its own env: the test restarts the server to read its RDB back, and it
    # has to be the only graph in that RDB -- with other graphs alongside it
    # the bug below hides, since whether the renamed graph is recovered depends
    # on where its keys land in the key stream.
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(moduleArgs="VKEY_MAX_ENTITY_COUNT 10")
        cls.redis_con = cls.env.getConnection()

    def test_01_renamed_multi_key_graph_round_trips(self):
        # A RENAME moves the graph to a new key but leaves the name inside the
        # `Graph` itself untouched. The RDB header now carries the key rather
        # than that name, because the header's name is what the decoder keys
        # its per-graph state by and what tells the graph's own key apart from
        # its virtual keys. With the stale name in there, every key of a
        # renamed multi-key graph looked like a virtual key of a graph stored
        # under a key nobody was loading: the graph came back empty and its key
        # was gone.
        src, dst = "rename_src", "rename_dst"

        # VKEY_MAX_ENTITY_COUNT is 10 for this env, so 200 nodes spans many
        # virtual keys.
        self.db.select_graph(src).query(
            "UNWIND range(1, 200) AS i CREATE (:Keep {v:i})")
        self.redis_con.rename(src, dst)

        query    = "MATCH (n:Keep) RETURN count(n), sum(n.v)"
        expected = [[200, 20100]]

        assert self.db.select_graph(dst).query(query).result_set == expected

        # A fresh process reading the RDB, not `DEBUG RELOAD` and not
        # `restartAndReload` (which rewrites the AOF and never touches an RDB).
        # A reload leaves the module's own registry standing, which hid the
        # loss: the graph the load threw away was still reachable through the
        # entry the pre-rename query had put there.
        self.redis_con.execute_command("SAVE")
        self.env.stop()
        self.env.start()
        type(self).redis_con = self.env.getConnection()

        assert self.redis_con.exists(dst)
        assert not self.redis_con.exists(src)
        assert self.db.select_graph(dst).query(query).result_set == expected
