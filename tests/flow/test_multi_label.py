from common import *
from checked_query import query, delete_graph
from index_utils import *

GRAPH_ID = "multi_label"

class testMultiLabel():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("node_labels")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def populate_graph(cls):
        # Construct a graph with the form:
        # (v1:L0:L1)-[:E]->(v2:L1)-[:E]->(v3:L1:L2)
        q = "CREATE (v1:L0:L1 {v: 1})-[:E]->(v2:L1 {v: 2})-[:E]->(v3:L1:L2 {v: 3})"
        cls.graph.query(q)

    # Validate basic multi-label scans.
    def test01_multilabel_scan(self):
        # Issue a query that matches the single (:L0) node.
        query = "MATCH (a:L0) RETURN LABELS(a)"
        query_result = self.graph.query(query)
        expected_result = [[['L0','L1']]]
        assert query_result.result_set == expected_result

        # Issue a query that matches the single (:L0:L1) node.
        query = "MATCH (a:L0:L1) RETURN LABELS(a)"
        query_result = self.graph.query(query)
        expected_result = [[['L0','L1']]]
        assert query_result.result_set == expected_result

        # Issue a query that matches the single (:L1:L0) node.
        query = "MATCH (a:L1:L0) RETURN LABELS(a)"
        query_result = self.graph.query(query)
        expected_result = [[['L0','L1']]]
        assert query_result.result_set == expected_result

        # Issue a query that matches all 3 nodes with the label :L1.
        query = "MATCH (a:L1) RETURN LABELS(a) ORDER BY LABELS(a)"
        query_result = self.graph.query(query)
        expected_result = [[['L0','L1']], [['L1']], [['L1','L2']]]
        assert query_result.result_set == expected_result

        # Issue a query that matches no nodes, as the (:L0:L2) label disjunction is not present.
        query = "MATCH (a:L0:L2) RETURN LABELS(a)"
        query_result = self.graph.query(query)
        expected_result = []
        assert query_result.result_set == expected_result

    # Validate basic multi-label traversals.
    def test02_multilabel_traversal(self):
        # (v1:L0:L1)-[:E]->(v2:L1)-[:E]->(v3:L1:L2)
        queries = [
            "MATCH (a:L0:L1)-[]->(b) RETURN LABELS(a), LABELS(b)",
            "MATCH (a:L0:L1)-[:E]->(b) RETURN LABELS(a), LABELS(b)",
            "MATCH (a:L0:L1)-[:E]->(b:L1) RETURN LABELS(a), LABELS(b)",
            "MATCH (b:L1) WITH b MATCH (a:L0:L1)-[:E]->(b) RETURN LABELS(a), LABELS(b)",
            "MATCH (b:L1) WITH b MATCH (a:L0)-[:E]->(b) RETURN LABELS(a), LABELS(b)",
        ]

        expected_result = [[['L0','L1'], ['L1']]]

        for q in queries:
            query_result = self.graph.query(q)
            assert query_result.result_set == expected_result

    # Validate that the graph properly handles label counts greater than its default.
    def test03_large_label_count(self):
        # Introduce a node with enough labels to force graph resizes.
        labels = ['L' + str(x) for x in range(10, 28)]
        query = "CREATE (n :" + ':'.join(labels) + ") RETURN LABELS(n)"
        query_result = self.graph.query(query)
        expected_result = [[labels]]
        assert query_result.result_set == expected_result

    def test04_label_scan_optimization(self):
        # create graph with 10 A nodes, 100 B nodes and 1000 C nodes
        query = "UNWIND range(0, 10) AS x CREATE (:A)"
        self.graph.query(query)

        query = "UNWIND range(0, 100) AS x CREATE (:B)"
        self.graph.query(query)

        query = "UNWIND range(0, 1000) AS x CREATE (:C)"
        self.graph.query(query)

        labels = ['A', 'B', 'C']
        queries = [
            "MERGE (n:{ls}) RETURN n",
            "MATCH (n:{ls}) RETURN n",
            "MATCH (n:{ls})-[e:R]->(m) RETURN n",
            "MATCH (n:{ls})<-[e:R]-(m) RETURN n",
            "MATCH (n:{ls})-[e:R]-(m) RETURN n",
            "MATCH (n:{ls}) WHERE n.v = 1 RETURN n",
            "MATCH (n:{ls})-[e:R]->(m) WHERE n.v = 1 RETURN n",
            "MATCH (n:{ls})<-[e:R]-(m) WHERE n.v = 1 RETURN n",
            "MATCH (n:{ls})-[e:R]-(m) WHERE n.v = 1 RETURN n",
            "MATCH (a) WITH a AS a MATCH (n:{ls}) RETURN n",
            "CREATE (a) WITH a AS a MATCH (n:{ls}) RETURN n",
            "MERGE (a) WITH a AS a MATCH (n:{ls}) RETURN n"
            ]

        import itertools
        permutations = list(itertools.permutations(labels))
        for permutation in permutations:
            for query in queries:
                query = query.format(ls=':'.join(permutation))
                plan = str(self.graph.explain(query))
                assert "Node By Label Scan | (n:A:B:C)" in plan

    # Validate behavior of index scans on multi-labeled nodes
    def test05_index_scan(self):

        query_result = create_node_range_index(self.graph, 'L1', 'v', sync=True)
        assert query_result.indices_created == 1

        # Query the explicitly created index
        query = """MATCH (a:L1) WHERE a.v > 0 RETURN a.v ORDER BY a.v"""
        plan = str(self.graph.explain(query))
        assert "Index Scan" in plan
        query_result = self.graph.query(query)
        expected_result = [[1],
                           [2],
                           [3]]
        assert query_result.result_set == expected_result

        # Query the explicitly created index on a multi-labeled node
        queries = [
            "MATCH (a:L1:L2) WHERE a.v > 0 RETURN a.v ORDER BY a.v",
            "MATCH (a:L2:L1) WHERE a.v > 0 RETURN a.v ORDER BY a.v"
        ]

        for q in queries:
            plan = str(self.graph.explain(q))
            assert "Index Scan" in plan
            query_result = self.graph.query(q)
            expected_result = [[3]]
            assert query_result.result_set == expected_result

    # Validate the creation of multi-labeled nodes with the MERGE clause
    def test06_multi_label_merge(self):
        query = """MERGE (a:L2:L3 {v: 4}) RETURN labels(a)"""
        query_result = self.graph.query(query)
        expected_result = [[["L2", "L3"]]]
        assert query_result.nodes_created == 1
        assert query_result.labels_added == 1
        assert query_result.result_set == expected_result

        # Repetition of the query should not create a new node
        query_result = self.graph.query(query)
        assert query_result.nodes_created == 0
        assert query_result.labels_added == 0
        assert query_result.result_set == expected_result

    # Validate that OPTIONAL MATCH enforces multi-label constraints
    def test07_multi_label_optional_match(self):
        # Traverse to a multi-label destination in an OPTIONAL MATCH
        query = """MATCH (a:L1) OPTIONAL MATCH (a)-[]->(b:L2:L1) RETURN labels(a) AS la, labels(b) AS lb ORDER BY la, lb"""
        query_result = self.graph.query(query)
        expected_result = [[["L0", "L1"], None],
                           [["L1"], ["L1", "L2"]],
                           [["L1", "L2"], None]]
        assert query_result.result_set == expected_result

        # Specify an additional label for the source node in the OPTIONAL MATCH
        query = """MATCH (a:L0) OPTIONAL MATCH (a:L1)-[]->(b:L1) RETURN labels(a) AS la, labels(b) AS lb ORDER BY la, lb"""
        query_result = self.graph.query(query)
        expected_result = [[["L0", "L1"], ["L1"]]]
        assert query_result.result_set == expected_result

    # Validate multi-labeled sources and destinations in variable-length traversals
    def test08_multi_label_variable_length_traversal(self):
        query = """MATCH (a {v: 1})-[*]->(b:L1:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        expected_result = [[["L0", "L1"], ["L1", "L2"]]]
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0 {v: 1})-[*]->(b:L1:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0 {v: 1})-[*]->(b:L1:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0:L1 {v: 1})-[*]->(b:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0:L1 {v: 1})-[*]->(b {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0)-[*]->(b:L1:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0:L1)-[*]->(b:L2 {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

        query = """MATCH (a:L0:L1)-[*]->(b {v: 3}) RETURN labels(a), labels(b)"""
        query_result = self.graph.query(query)
        assert query_result.result_set == expected_result

    # every occurrence of an alias in a pattern is a predicate, whether the
    # occurrences are comma separated or spread over several MATCH clauses
    def test09_repeated_alias_predicates(self):
        # (v1:L0:L1 {v: 1})-[:E]->(v2:L1 {v: 2})-[:E]->(v3:L1:L2 {v: 3})

        # labels accumulate: only v1 carries both L0 and L1
        for query in ["MATCH (n:L0) MATCH (n:L1) RETURN n.v",
                      "MATCH (n:L1) MATCH (n:L0) RETURN n.v",
                      "MATCH (n:L0), (n:L1) RETURN n.v"]:
            query_result = self.graph.query(query)
            assert query_result.result_set == [[1]]

        # no node carries both L0 and L2
        query_result = self.graph.query("MATCH (n:L1) MATCH (n:L0:L2) RETURN n.v")
        assert query_result.result_set == []

        # inline properties accumulate as well, so contradicting predicates
        # match nothing
        query_result = self.graph.query("MATCH (n {v: 1}), (n {v: 2}) RETURN n.v")
        assert query_result.result_set == []

        query_result = self.graph.query("MATCH (n:L1 {v: 3}), (n:L2) RETURN n.v")
        assert query_result.result_set == [[3]]

        # a label added to an alias which is also a traversal endpoint
        query = "MATCH (a:L1)-[]->(b), (a:L0) RETURN a.v, b.v"
        query_result = self.graph.query(query)
        assert query_result.result_set == [[1, 2]]

    def test10_test_delete_label(self):
        type(self).graph = self.db.select_graph('delete_multi_label')

        query = """CREATE (a:L1) RETURN labels(a)"""
        query_result = self.graph.query(query)
        assert query_result.labels_added == 1
        assert query_result.nodes_created == 1
        assert query_result.result_set[0][0] == ["L1"]

        query = """CREATE (a:L2) RETURN labels(a)"""
        query_result = self.graph.query(query)
        assert query_result.labels_added == 1
        assert query_result.nodes_created == 1
        assert query_result.result_set[0][0] == ["L2"]

        query = """CREATE (a:L3) RETURN labels(a)"""
        query_result = self.graph.query(query)
        assert query_result.labels_added == 1
        assert query_result.nodes_created == 1
        assert query_result.result_set[0][0] == ["L3"]

        query = """MATCH (a) DELETE a"""
        query_result = self.graph.query(query)
        assert query_result.nodes_deleted == 3

        query = """CREATE (a:L4) RETURN labels(a)"""
        query_result = self.graph.query(query)
        assert query_result.labels_added == 1
        assert query_result.nodes_created == 1
        assert query_result.result_set[0][0] == ["L4"]

    def test11_label_predicate_against_pending_labels(self):
        """`n:Label` is answered by a single label test that has to agree with
           the node's materialized label set in every case: labels this query
           added or removed, a node it created, a node it deleted, and labels
           the graph has never registered. This pins each of them."""

        g = self.db.select_graph('pending_label_predicate')

        # a label added in the same query, tested after the SET
        res = g.query("CREATE (n:A {v: 1}) SET n:B WITH n WHERE n:B RETURN n.v")
        assert res.result_set == [[1]]

        # ... and the same node tested for a label it does not have
        res = g.query("MATCH (n:A) WHERE n:C RETURN n.v")
        assert res.result_set == []

        # a label removed in the same query is gone for the predicate too
        res = g.query("MATCH (n:A) REMOVE n:B WITH n WHERE n:B RETURN n.v")
        assert res.result_set == []

        # it is committed as removed
        res = g.query("MATCH (n) WHERE n:B RETURN count(n)")
        assert res.result_set == [[0]]

        # a node created in this query, before any commit
        res = g.query("CREATE (n:D {v: 2}) WITH n WHERE n:D RETURN n.v")
        assert res.result_set == [[2]]

        # multi-label AND: both must hold
        g.query("CREATE (:E:F {v: 3}), (:E {v: 4})")
        res = g.query("MATCH (n) WHERE n:E AND n:F RETURN n.v")
        assert res.result_set == [[3]]
        res = g.query("MATCH (n) WHERE n:E RETURN n.v ORDER BY n.v")
        assert res.result_set == [[3], [4]]

        # a label no node in the graph has ever carried
        res = g.query("MATCH (n) WHERE n:NeverUsed RETURN count(n)")
        assert res.result_set == [[0]]

        # hasLabels() shares the same path
        res = g.query("MATCH (n:E) WHERE hasLabels(n, ['E', 'F']) RETURN n.v")
        assert res.result_set == [[3]]
        res = g.query("MATCH (n:E) WHERE hasLabels(n, ['NeverUsed']) RETURN count(n)")
        assert res.result_set == [[0]]

        # a node deleted in this query still answers from its captured labels
        res = g.query("MATCH (n:D) DELETE n WITH n WHERE n:D RETURN n.v")
        assert res.result_set == [[2]]

        # a non-string label is a type error, and stays one even where the
        # answer is already settled by an earlier label in the list
        for labels in ("['E', 1]", "['NeverUsed', 1]", "[1, 'E']"):
            try:
                g.query(f"MATCH (n:E) RETURN hasLabels(n, {labels})")
                assert False
            except ResponseError as e:
                assert "Type mismatch: expected String but was Integer" in str(e)

        # the extra-label filter above an index scan runs the same test
        create_node_range_index(g, 'E', 'v', sync=True)
        res = g.query("MATCH (n:E:F) WHERE n.v > 0 RETURN n.v")
        assert res.result_set == [[3]]
        res = g.query("MATCH (n:E:NeverUsed) WHERE n.v > 0 RETURN n.v")
        assert res.result_set == []
        res = g.query("MATCH (n:E:F) WHERE n.v > 0 REMOVE n:F WITH n MATCH (m:E:F) WHERE m.v > 0 RETURN m.v")
        assert res.result_set == []

    def test12_label_predicate_column_kernel_matches_per_row(self):
        """`n:Label` over a bound node column is answered by a column kernel:
           the label names resolve once for the batch and each row is one bit of
           the label matrix, instead of materializing a value per row and
           re-resolving the name inside the function.

           The kernel only claims the shape it recognises — a node column and a
           list of string constants — and everything else stays on the generic
           lane. These pin that both lanes give the same answer, over enough
           rows to span more than one batch."""

        g = self.db.select_graph('label_predicate_kernel')
        g.query("UNWIND range(1, 3000) AS i CREATE (:A {i: i})")
        g.query("UNWIND range(1, 1500) AS i CREATE (:A:B {i: i})")
        g.query("UNWIND range(1, 700) AS i CREATE (:C {i: i})")

        # the fast path: a bound node column, over several batches
        assert g.query("MATCH (n) WHERE n:A RETURN count(n)").result_set == [[4500]]
        assert g.query("MATCH (n) WHERE n:B RETURN count(n)").result_set == [[1500]]
        assert g.query("MATCH (n) WHERE n:A AND n:B RETURN count(n)").result_set == [[1500]]
        assert g.query("MATCH (n) WHERE n:A:B RETURN count(n)").result_set == [[1500]]
        assert g.query("MATCH (n) WHERE NOT n:A RETURN count(n)").result_set == [[700]]
        assert g.query("MATCH (n) WHERE n:A OR n:C RETURN count(n)").result_set == [[5200]]

        # a label the graph never registered is on no node
        assert g.query("MATCH (n) WHERE n:Nope RETURN count(n)").result_set == [[0]]
        assert g.query("MATCH (n) WHERE NOT n:Nope RETURN count(n)").result_set == [[5200]]

        # combined with a property predicate, which takes its own column lane
        assert g.query("MATCH (n) WHERE n:A AND n.i <= 10 RETURN count(n)").result_set == [[20]]

        # the kernel must agree with the projection of the same predicate
        res = g.query("MATCH (n:A) WHERE n.i = 1 RETURN n:A, n:B, n:C ORDER BY n:B")
        assert res.result_set == [[True, False, False], [True, True, False]]

        # fallback: an unmatched OPTIONAL MATCH leaves a null, not a node column
        res = g.query("OPTIONAL MATCH (n:Nope) RETURN n:A")
        assert res.result_set == [[None]]

        # fallback: a null node mixed in with real ones stays three-valued
        res = g.query("MATCH (n:C) WITH n LIMIT 1 OPTIONAL MATCH (m:Nope) RETURN n:C, m:C")
        assert res.result_set == [[True, None]]

    # Node labels on unlabeled and multi-label nodes. Every query goes through checked_query.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_node_labels(self):
        res = query(self.checked_graph, "CREATE ()", write=True)
        assert res.result_set == []
        assert res.nodes_created == 1

        res = query(self.checked_graph, "MATCH (n) RETURN labels(n)")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "MATCH (n) DELETE n", write=True)
        assert res.nodes_deleted == 1

        res = query(self.checked_graph, "CREATE (:N:M)", write=True)
        assert res.result_set == []
        assert res.nodes_created == 1

        res = query(self.checked_graph, "MATCH (n) RETURN labels(n)")
        assert res.result_set == [[["N", "M"]]]
