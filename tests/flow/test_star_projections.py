from common import *

GRAPH_ID = "starProjection"

class testStarProjections():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # an empty graph: GRAPH.DELETE fails on a graph that does not exist
        cls.graph.query("RETURN 1")

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("return_star_checked")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    # verify that star projections in RETURN clauses perform as
    # expected with all clause modifiers
    def test01_return_star(self):
        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[1, 3],
                    [1, 4],
                    [2, 3],
                    [2, 4]]
        assert actual_result.result_set == expected

        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y RETURN * SKIP 1 LIMIT 2"""
        actual_result = self.graph.query(query)
        expected = [[1, 4],
                    [2, 3]]
        assert actual_result.result_set == expected

        query = """UNWIND range(5, 0, -1) AS x RETURN * ORDER BY x SKIP 2 LIMIT 3"""
        actual_result = self.graph.query(query)
        expected = [[2],
                    [3],
                    [4]]
        assert actual_result.result_set == expected

        # RETURN * should produce an error when no variables are bound
        try:
            query = """MATCH () RETURN *"""
            actual_result = self.graph.query(query)
            assert False
        except redis.ResponseError as e:
            assert "RETURN * is not allowed when there are no variables in scope" in str(e)

        try:
            query = """CALL db.indexes() RETURN *"""
            actual_result = self.graph.query(query)
            assert False
        except redis.ResponseError as e:
            assert "RETURN * is not allowed when there are no variables in scope" in str(e)

    # verify that star projections combined with explicit aliases function properly
    def test02_return_star_and_projections(self):
        # duplicate column names should not result in multiple columns
        query = """UNWIND range(1, 3) AS x RETURN *, x"""
        actual_result = self.graph.query(query)
        expected = [[1],
                    [2],
                    [3]]
        assert actual_result.result_set == expected

        # aliased columns should return new columns
        query = """UNWIND range(1, 3) AS x RETURN *, x AS l"""
        actual_result = self.graph.query(query)
        expected = [[1, 1],
                    [2, 2],
                    [3, 3]]
        assert actual_result.result_set == expected

        # expressions should return new columns
        query = """UNWIND range(1, 3) AS x RETURN *, x + 1"""
        actual_result = self.graph.query(query)
        expected = [[1, 2],
                    [2, 3],
                    [3, 4]]
        assert actual_result.result_set == expected

        # call expressions in RETURN *
        self.graph.query("CREATE INDEX FOR (n:L) ON (n.v)")
        query = "CALL db.indexes() YIELD label RETURN *"
        actual_result = self.graph.query(query)
        expected = [['L']]
        assert actual_result.result_set == expected

        # RETURN *, * should produce an error
        try:
            query = """UNWIND range(1, 3) AS x RETURN *, *"""
            actual_result = self.graph.query(query)
            assert False
        except redis.ResponseError:
            pass

    # verify that star projections in WITH clauses perform as
    # expected with all clause modifiers
    def test03_with_star(self):
        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y WITH * RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[1, 3],
                    [1, 4],
                    [2, 3],
                    [2, 4]]
        assert actual_result.result_set == expected

        # test a sequence of WITH * projections
        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y WITH * WITH * WITH * RETURN *"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected

        # test an explicit variable in the RETURN clause
        # after a sequence of WITH * projections
        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y WITH * WITH * WITH * RETURN x, y"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected

        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y WITH * SKIP 1 LIMIT 2 RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[1, 4],
                    [2, 3]]
        assert actual_result.result_set == expected

        query = """UNWIND range(1, 2) AS x UNWIND range(3, 4) AS y WITH * ORDER BY x SKIP 1 LIMIT 2 WHERE x > 1 RETURN *"""
        actual_result = self.graph.query(query)
        # SKIP 1 LIMIT 2 keeps (1, 4) and (2, 3); the WHERE runs after them
        expected = [[2, 3]]
        assert actual_result.result_set == expected

        query = """UNWIND range(5, 0, -1) AS x WITH x ORDER BY x SKIP 2 LIMIT 3 RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[2],
                    [3],
                    [4]]
        assert actual_result.result_set == expected

        # test a WITH clause with a WHERE condition
        query = """UNWIND range(1, 2) AS x WITH * WHERE false RETURN *"""
        actual_result = self.graph.query(query)
        expected = []
        assert actual_result.result_set == expected

        # test a WITH * projection that also introduces a new variable
        query = """UNWIND range(1, 2) AS x WITH *, 3 AS y RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[1, 3],
                    [2, 3]]
        assert actual_result.result_set == expected

        # test a WITH * projection that also introduces a new variable
        # and is explicitly returned
        query = """UNWIND range(1, 2) AS x WITH *, 3 AS y RETURN x, y"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected

    # verify that duplicate aliases only result in a single column
    def test04_duplicate_removal(self):
        # create a single node connected to itself
        n = Node(alias='n', node_id=0, labels="L", properties={"v": 1})
        e = Edge(n, "R", n)
        self.graph.query(f"CREATE {n}, {e}")

        query = """MATCH (a)-[]->(a) RETURN *"""
        actual_result = self.graph.query(query)
        expected = [[n]]
        assert actual_result.result_set == expected

        query = """MATCH (a)-[]->(a) RETURN *, a"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected

    # verify that explicitly returning children that can have predicates
    # alongside a star projection does not result in errors
    def test05_star_and_nonpredicate_children(self):
        # create a single node
        self.graph.delete()
        n = Node(node_id=0, labels="L", properties={"v": 1})
        self.graph.query(f"CREATE {n}")

        try:
            query = """WITH 5 AS a RETURN *, NONE(t0 IN TRUE * COUNT(*))"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "'NONE' function requires a WHERE predicate" in str(e)

        query = """MATCH (v0) RETURN *, [()-[]->() | v0]"""
        actual_result = self.graph.query(query)
        expected = [[n, []]]
        assert actual_result.result_set == expected

    # RETURN * and unnamed entities. Every query goes through common.query, which also runs reads on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_return_star_leaves_out_unnamed_entities(self):
        query(self.checked_graph, "CREATE (:A), (:B)-[:R]->(:B)", write=True)
        # Only `a` is named: the relationship and the other node are not columns.
        res = query(self.checked_graph, "MATCH (a:B)-[]->() RETURN *")
        assert res.header[0][1] == "a" and len(res.header) == 1
        assert len(res.result_set) == 1
        res = query(self.checked_graph, "MATCH (a:B)-[r]->(c) RETURN *")
        assert sorted(h[1] for h in res.header) == ["a", "c", "r"]
        # No named variable in scope: nothing for `*` to return.
        query_exception(self.checked_graph, "MATCH (:A) RETURN *", "RETURN * is not allowed when there are no variables in scope")
        query_exception(self.checked_graph, "MATCH ()-[]->() RETURN *", "RETURN * is not allowed when there are no variables in scope")
