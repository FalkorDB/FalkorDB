from common import *


class testBFS(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph("proc_bfs")
        cls.populate_graph()

    @classmethod
    def populate_graph(cls):
        # Construct a graph with the form:
        # (a)-[:E1]->(b:B)-[:E1]->(c), (b)-[:E2]->(d)-[:E1]->(e)

        q = """
        CREATE (a {v: 'a'})
        CREATE (b {v: 'b'})
        CREATE (c {v: 'c'})
        CREATE (d {v: 'd'})
        CREATE (e {v: 'e'})
        CREATE (a)-[ab:E1 {v:'b'}]->(b)
        CREATE (b)-[bc:E1 {v:'c'}]->(c)
        CREATE (b)-[bd:E2 {v:'d'}]->(d)
        CREATE (d)-[de:E1 {v:'e'}]->(e)
        RETURN a, b, c, d, e, ab, bc, bd, de"""

        cls.graph.query(q)

    # Verify that the contents of two arrays are equal without respect to order.
    def compare_unsorted_arrays(self, a, b):
        assert len(a) == len(b)
        for elem in a:
            # Each element in a should appear in b exactly once.
            assert b.count(elem) == 1

    def test_invalid_invocation(self):
        invalid_queries = [

            # array relationship type
            """MATCH (a {v: 'a'}) CALL algo.bfs(a, -1, {'E1'}) YIELD nodes""",         

            # unexpected extra parameters
            """MATCH (a {v: 'a'}) CALL algo.bfs(a, -1, NULL, 'extra') YIELD nodes""",         

            # invalid configuration type
            """MATCH (a {v: 'a'}) CALL algo.bfs('invalid') YIELD nodes""",

            # integer values in relationshipType
            """MATCH (a {v: 'a'}) CALL algo.bfs(a, -1, 0) YIELD nodes""",

            # non-existent yield field
            """MATCH (a {v: 'a'}) CALL algo.bfs(null) YIELD nodes, invalidField""",

            # max depth is expected to an integer
            """MATCH (a {v: 'a'}) CALL algo.bfs(a, 'hello', NULL)""",
        ]

        for q in invalid_queries:
            try:
                self.graph.query(q)
                assert not True
            except:
                pass
    # Test BFS from a single source without specifying a relationship type.
    def test01_bfs_single_source_all_reltypes(self):
        # Test BFS algorithm for node collection.
        # The results array must be sorted, since the order is non-deterministic (due to creations occurring in any order).
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, NULL) YIELD nodes
                   UNWIND nodes AS n
                   WITH n.v AS v
                   ORDER BY n.v
                   RETURN COLLECT(v)"""

        actual_result = self.graph.query(query)
        expected_result = [[['b', 'c', 'd', 'e']]]
        assert actual_result.result_set == expected_result

        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, NULL) YIELD nodes
                   RETURN nodes"""
        self.compare_unsorted_arrays(actual_result.result_set[0][0], expected_result[0][0])

        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, NULL) YIELD nodes
                   UNWIND nodes AS n
                   WITH a, n.v AS v
                   ORDER BY n.v
                   RETURN a.v, COLLECT(v)"""

        actual_result = self.graph.query(query)
        expected_result = [['a', ['b', 'c', 'd', 'e']]]
        assert actual_result.result_set == expected_result

        # Test BFS algorithm for node and edge collection.
        # Parity between nodes and edges can be validated by testing the properties of each for equality,
        # as edges have the same property as their destination node.
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, NULL) YIELD nodes, edges
                   RETURN [n IN nodes | n.v], [e IN edges | e.v]"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == actual_result.result_set[0][1]

    # Test BFS from a single source traversing a single relationship type.
    def test02_bfs_single_source_restricted_reltype(self):
        # Test BFS algorithm for node collection.
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, 'E1') YIELD nodes
                   RETURN [n IN nodes | n.v]"""

        actual_result = self.graph.query(query)
        expected_result = ['b', 'c']
        self.compare_unsorted_arrays(actual_result.result_set[0][0], expected_result)

        # Test BFS algorithm for node and edge collection.
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, -1, 'E1') YIELD nodes, edges
                   RETURN [n IN nodes | n.v], [e IN edges | e.v]"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == actual_result.result_set[0][1]

    # Test BFS from all sources traversing a single relationship type, ignoring 0-hop paths.
    def test03_bfs_all_sources_restricted_reltype(self):
        # We only expect to see 'd' as a source node, as it is connected as a destination by an 'E2' edge.
        query = """MATCH (a)
                   CALL algo.BFS(a, -1, 'E1') YIELD nodes
                   RETURN a.v, [n IN nodes | n.v]
                   ORDER BY a.v"""

        actual_result = self.graph.query(query)
        expected_result = [['a', ['b', 'c']],
                           ['b', ['c']],
                           ['d', ['e']]]
        for idx, row in enumerate(actual_result.result_set):
            assert row[0] == expected_result[idx][0]
            self.compare_unsorted_arrays(row[1], expected_result[idx][1])

        # Test BFS path-tracking algorithm
        query = """MATCH (a)
                   CALL algo.BFS(a, -1, 'E1') YIELD nodes, edges
                   RETURN a.v, [n IN nodes | n.v], [e IN edges | e.v]
                   ORDER BY a.v"""

        actual_result = self.graph.query(query)
        expected_result = [['a', ['b', 'c'], ['b', 'c']],
                           ['b', ['c'], ['c']],
                           ['d', ['e'], ['e']]]
        for idx, row in enumerate(actual_result.result_set):
            assert row[0] == expected_result[idx][0]
            self.compare_unsorted_arrays(row[1], expected_result[idx][1])
            self.compare_unsorted_arrays(row[2], expected_result[idx][2])

    # Test BFS from a single source with a maximum depth.
    def test04_bfs_single_source_max_depth(self):
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, 1, NULL) YIELD nodes
                   RETURN [n IN nodes | n.v]"""

        actual_result = self.graph.query(query)
        expected_result = [[['b']]]
        assert actual_result.result_set == expected_result

        query = """MATCH (a {v: 'a'}) CALL algo.BFS(a, 1, NULL) YIELD nodes, edges RETURN [n IN nodes | n.v], [e IN edges | e.v]"""
        actual_result = self.graph.query(query)
        expected_result = [[['b'], ['b']]]
        assert actual_result.result_set == expected_result

    # Test BFS from all sources with a maximum depeth.
    def test05_bfs_all_sources_max_depth(self):
        query = """MATCH (a)
                   CALL algo.BFS(a, 1, NULL) YIELD nodes
                   RETURN a.v, [n IN nodes | n.v]
                   ORDER BY a.v"""

        actual_result = self.graph.query(query)
        expected_result = [['a', ['b']],
                           ['b', ['c', 'd']],
                           ['d', ['e']]]
        for idx, row in enumerate(actual_result.result_set):
            assert row[0] == expected_result[idx][0]
            self.compare_unsorted_arrays(row[1], expected_result[idx][1])

        query = """MATCH (a)
                   CALL algo.BFS(a, 1, NULL) YIELD nodes, edges
                   RETURN a.v, [n IN nodes | n.v], [e IN edges | e.v]
                   ORDER BY a.v"""

        actual_result = self.graph.query(query)
        expected_result = [['a', ['b'], ['b']],
                           ['b', ['c', 'd'], ['c', 'd']],
                           ['d', ['e'], ['e']]]
        for idx, row in enumerate(actual_result.result_set):
            assert row[0] == expected_result[idx][0]
            self.compare_unsorted_arrays(row[1], expected_result[idx][1])
            self.compare_unsorted_arrays(row[2], expected_result[idx][2])

    def test06_bfs_no_results(self):
        empty_result_set = []
        # Missing relationship type
        query = """MATCH (a)
                   CALL algo.BFS(a, -1, 'NONE_EXISTING_RELATION') YIELD nodes"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set == empty_result_set

        # Leaf node
        query = """MATCH (leaf {v:'e'})
                   CALL algo.BFS(leaf, -1, NULL) YIELD nodes"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set == empty_result_set

        # NULL node
        query = """OPTIONAL MATCH (n:NONE_EXISTING_LABEL)
                   CALL algo.BFS(n, -1, NULL) YIELD nodes"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set == empty_result_set

    # test a query which calls BFS multiple times in the same scope
    def test07_multiple_bfs_calls(self):
        query = """MATCH (a {v: 'a'})
                   CALL algo.BFS(a, 1, NULL) YIELD nodes as n1
                   MATCH (b {v: 'd'})
                   CALL algo.BFS(b, 1, NULL) YIELD nodes as n2
                   RETURN [n IN n1 | n.v] AS x, [n IN n2 | n.v] AS y
                   ORDER BY x"""

        actual_result = self.graph.query(query)
        expected_result = [[['b'], ['e']]]
        assert actual_result.result_set == expected_result

    def test08_bfs_unbounded_with_cycles_and_parallel_edges(self):
        graph = self.db.select_graph("proc_bfs_cycle")
        graph.query("MATCH (n:BfsCycle) DETACH DELETE n")
        graph.query("MATCH (n:BfsWide) DETACH DELETE n")
        graph.query(
            """CREATE (a:BfsCycle {id: 0}), (b:BfsCycle {id: 1}), (c:BfsCycle {id: 2})
               CREATE (a)-[:BFS_CYCLE]->(b), (a)-[:BFS_CYCLE]->(b),
                      (b)-[:BFS_CYCLE]->(c), (c)-[:BFS_CYCLE]->(a)"""
        )

        query = """MATCH (a:BfsCycle {id: 0})
                   CALL algo.BFS(a, -1, 'BFS_CYCLE') YIELD nodes
                   RETURN [n IN nodes | n.id]"""
        assert graph.query(query).result_set == [[[1, 2]]]

        query = """MATCH (a:BfsCycle {id: 0})
                   CALL algo.BFS(a, 1, 'BFS_CYCLE') YIELD nodes
                   RETURN [n IN nodes | n.id]"""
        assert graph.query(query).result_set == [[[1]]]

        graph.query("MATCH (n:BfsCycle {id: 2}) DETACH DELETE n")
        query = """MATCH (a:BfsCycle {id: 0})
                   CALL algo.BFS(a, -1, 'BFS_CYCLE') YIELD nodes
                   RETURN [n IN nodes | n.id]"""
        assert graph.query(query).result_set == [[[1]]]

        graph.query(
            """CREATE (a:BfsWide {id: 0})
               WITH a UNWIND range(1, 70) AS i
               CREATE (b:BfsWide {id: i})
               CREATE (a)-[:BFS_WIDE]->(b)"""
        )
        query = """MATCH (a:BfsWide {id: 0})
                   CALL algo.BFS(a, -1, 'BFS_WIDE') YIELD nodes
                   RETURN size(nodes)"""
        assert graph.query(query).result_set == [[70]]

