import pytest
from common import *
from redis.client import NEVER_DECODE
from hypothesis import given, settings, strategies as st


GRAPH_ID = "graph_list"


# tests the GRAPH.LIST command
class testGraphList(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()

    def create_graph(self, graph_name, con):
        con.execute_command("GRAPH.QUERY", graph_name, "RETURN 1")

    def test_graph_list(self):
        # no graphs, expecting an empty array
        con = self.env.getConnection()
        graphs = self.db.list_graphs()
        assert graphs == []

        # create graph key GRAPH_ID
        self.create_graph(GRAPH_ID, con)
        graphs = self.db.list_graphs()
        assert graphs == [GRAPH_ID]

        # create a second graph key "X"
        self.create_graph("X", con)
        graphs = self.db.list_graphs()
        graphs.sort()
        assert graphs == ["X", GRAPH_ID]

        # create a string key "str", graph list shouldn't be effected
        con.set("str", "some string")
        graphs = self.db.list_graphs()
        graphs.sort()
        assert graphs == ["X", GRAPH_ID]

        # delete graph key GRAPH_ID
        con.delete(GRAPH_ID)
        graphs = self.db.list_graphs()
        assert graphs == ["X"]

        # rename graph key X to Z
        con.rename("X", "Z")
        graphs = self.db.list_graphs()
        assert graphs == ["Z"]

        # delete graph key "Z", no graph keys in the keyspace
        con.execute_command("GRAPH.DELETE", "Z")
        graphs = self.db.list_graphs()
        assert graphs == []

        # and the string key, which test_graph_list_random_names could
        # otherwise draw as a graph name
        con.delete("str")

    def test_graph_list_non_utf8_key(self):
        # A key is binary-safe, so a graph can live under bytes that are not UTF-8.
        # GRAPH.LIST finds graphs with SCAN, and a reply conversion that assumed UTF-8
        # panicked on this key, which took the server down. The name comes back as
        # the key's bytes, as C replies it.
        con = self.env.getConnection()
        name = b"\xc3\x28g"  # 0xC3 starts a 2-byte sequence; 0x28 cannot continue it
        try:
            con.execute_command("GRAPH.QUERY", name, "RETURN 1")
            self.create_graph("utf8", con)

            graphs = con.execute_command("GRAPH.LIST", **{NEVER_DECODE: True})
            assert sorted(graphs) == sorted([name, b"utf8"])
            assert con.ping()
        finally:
            con.delete(name, "utf8")

    def test_graph_list_spans_scan_pages(self):
        # SCAN returns a page of about 10 keys and a cursor to resume from; GRAPH.LIST
        # has to follow the cursor to the end, and skip the keys that are not graphs.
        con = self.env.getConnection()
        graphs = [f"page_graph_{i}" for i in range(40)]
        others = [f"page_string_{i}" for i in range(200)]
        try:
            for g in graphs:
                self.create_graph(g, con)
            for k in others:
                con.set(k, "x")

            assert sorted(self.db.list_graphs()) == sorted(graphs)
        finally:
            con.delete(*graphs, *others)

    @settings(deadline=None)
    @given(st.lists(at_least_1_text_st, unique=True))
    def test_graph_list_random_names(self, a):
        # Starts from an empty keyspace and leaves it empty, so the other
        # tests in this class see no stray keys.
        con = self.env.getConnection()
        try:
            for i in a:
                self.db.select_graph(i).query("RETURN 1")
                con.set(f"ng:{i}", "ng")
            graphs = self.db.list_graphs()

            assert len(graphs) == len(a)
            for i in a:
                assert i in graphs
        finally:
            for i in a:
                con.delete(f"ng:{i}")
                if i in self.db.list_graphs():
                    self.db.select_graph(i).delete()


# tests the list datatype
class testList(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("list_operations")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def test01_collect(self):
        self.graph.query("UNWIND range(0, 10) AS x CREATE ()")

        query = """MATCH (n) RETURN collect(n)"""
        result = self.graph.query(query)
        result_set = result.result_set
        assert len(result_set) == 1
        assert all(isinstance(n, Node) for n in result_set[0][0])

    def test02_unwind(self):
        query = """CREATE ()"""
        self.graph.query(query)
        query = """unwind(range(0,10)) as x return x"""
        result_set = self.graph.query(query).result_set
        expected_result = [[0], [1], [2], [3],
                           [4], [5], [6], [7], [8], [9], [10]]
        assert result_set == expected_result

    # List functions should handle null inputs appropriately.
    def test03_null_list_function_inputs(self):
        expected_result = [[None]]

        # NULL list argument to subscript.
        query = """WITH NULL as list RETURN list[0]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to slice.
        query = """WITH NULL as list RETURN list[0..5]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to HEAD.
        query = """WITH NULL as list RETURN head(list)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to LAST.
        query = """WITH NULL as list RETURN last(list)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to TAIL.
        query = """WITH NULL as list RETURN tail(list)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to IN.
        query = """WITH NULL as list RETURN 'val' in list"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL list argument to SIZE.
        query = """WITH NULL as list RETURN size(list)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL subscript argument.
        query = """WITH ['a'] as list RETURN list[NULL]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL IN non-empty list should return NULL.
        query = """RETURN NULL in ['val']"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # NULL arguments to slice.
        query = """WITH ['a'] as list RETURN list[0..NULL]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # NULL range argument should produce an error.
        query = """RETURN range(NULL, 5)"""
        try:
            self.graph.query(query)
            assert(False)
        except redis.ResponseError:
            # Expecting an error.
            pass

        # NULL IN empty list should return false.
        query = """RETURN NULL in []"""
        actual_result = self.graph.query(query)
        expected_result = [[False]]
        assert actual_result.result_set == expected_result

    def test04_head_function(self):
        # Test empty list input
        query = """RETURN head([])"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # Test integer list input
        query = """WITH [1, 2, 3] as list RETURN head(list)"""
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

        # Test string list input
        query = """WITH ['a', 'b', 'c'] as list RETURN head(list)"""
        actual_result = self.graph.query(query)
        expected_result = [['a']]
        assert actual_result.result_set == expected_result

        # Test NULL value in list input
        query = """WITH [NULL, 'b', NULL] as list RETURN head(list)"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # Test wrong type inputs
        try:
            query = """RETURN head(1)"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            query = """RETURN head('a')"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """RETURN head(true)"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

    def test05_last_function(self):
        # Test empty list input
        query = """RETURN last([])"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # Test integer list input
        query = """WITH [1, 2, 3] as list RETURN last(list)"""
        actual_result = self.graph.query(query)
        expected_result = [[3]]
        assert actual_result.result_set == expected_result

        # Test string list input
        query = """WITH ['a', 'b', 'c'] as list RETURN last(list)"""
        actual_result = self.graph.query(query)
        expected_result = [['c']]
        assert actual_result.result_set == expected_result

        # Test NULL value in list input
        query = """WITH [NULL, 'b', NULL] as list RETURN last(list)"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # Test wrong type inputs
        try:
            query = """RETURN last(1)"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            query = """RETURN last('a')"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """RETURN last(true)"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

    def test06_toBooleanList(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """RETURN toBooleanList(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # List of NULL values input should return list of NULL values
        query = """RETURN toBooleanList([null, null])"""
        expected_result = [[None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Test list with mixed type values
        query = """RETURN toBooleanList(['abc', true, 'false', null, ['a','b']])"""
        expected_result = [[None, True, False, None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Tests with type mismatch for node/edge/path inputs
        try:
            self.graph.query("""MATCH (n:X) RETURN toBooleanList(n)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)

        query = """MATCH (n:X) RETURN toBooleanList([n])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH ()-[e]->() RETURN toBooleanList(e)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)

        query = """MATCH ()-[e]->() RETURN toBooleanList([e])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH p=()-[]->() RETURN toBooleanList(p)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)

        query = """MATCH p=()-[]->() RETURN toBooleanList([p])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Test of type mismatch input
        try:
            self.graph.query("RETURN toBooleanList(true)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

        try:
            self.graph.query("RETURN toBooleanList(7.05)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Float" in str(e)

        try:
            self.graph.query("RETURN toBooleanList(7)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            self.graph.query("RETURN toBooleanList('abc')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """CREATE (a:X) RETURN toBooleanList(a)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)

        try:
            query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toBooleanList(r)"""
            self.graph.query(query)
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)

        try:
            query = """CREATE (a:X), (b:Y)"""
            self.graph.query(query)
            query = """MATCH (a:X), (b:Y) CREATE (a)-[r:R]->(b)"""
            self.graph.query(query)
            query = """MATCH p=()-[]->() RETURN toBooleanList(p)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        # List of node input should return list of NULL
        query = """CREATE (a:X) RETURN toBooleanList([a])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X) DELETE a"""
        self.graph.query(query)

        # List of edge input should return list of NULL
        query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toBooleanList([r])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X),(b:Y) DELETE a, b"""
        self.graph.query(query)

        # List of path input should return list of NULL
        query = """CREATE (a:X), (b:Y)"""
        self.graph.query(query)
        query = """MATCH (a:X), (b:Y) create (a)-[e:R]->(b)"""
        self.graph.query(query)
        query = """MATCH p=()-[]->() RETURN toBooleanList([p])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X),(b:Y) DELETE a, b"""
        self.graph.query(query)

        # Test without input argument
        try:
            query = """RETURN toBooleanList()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'toBooleanList', expected at least 1" in str(e) 

    def test07_toFloatList(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """RETURN toFloatList(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # List of NULL values input should return list of NULL values
        query = """RETURN toFloatList([null, null])"""
        expected_result = [[None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Test list with mixed type values
        query = """RETURN toFloatList(['abc', 1.5, 7.0578, null, ['a','b']]) """
        expected_result = [[None, 1.5, 7.0578, None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        query = """RETURN toFloatList(['7.0578']) """
        expected_result = 7.0578
        actual_result = self.graph.query(query)
        assert float(actual_result.result_set[0][0][0]) == pytest.approx(expected_result, abs=1e-5)

        # Tests with type mismatch for node/edge/path inputs
        try:
            self.graph.query("""MATCH (n:X) RETURN toFloatList(n)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)

        query = """MATCH (n:X) RETURN toFloatList([n])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH ()-[e]->() RETURN toFloatList(e)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)

        query = """MATCH ()-[e]->() RETURN toFloatList([e])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH p=()-[]->() RETURN toFloatList(p)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)

        query = """MATCH p=()-[]->() RETURN toFloatList([p])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("RETURN toFloatList(true)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

        try:
            self.graph.query("RETURN toFloatList(7.05)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Float" in str(e)

        try:
            self.graph.query("RETURN toFloatList(7)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            self.graph.query("RETURN toFloatList('abc')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """CREATE (a:X) RETURN toFloatList(a)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)
            query = """MATCH (a:X) DELETE a"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toFloatList(r)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X), (b:Y)"""
            self.graph.query(query)
            query = """MATCH (a:X), (b:Y) CREATE (a)-[r:R]->(b)"""
            self.graph.query(query)
            query = """MATCH p=()-[]->() RETURN toFloatList(p)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        # List of node input should return list of NULL
        query = """CREATE (a:X) RETURN toFloatList([a])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X) DELETE a"""
        self.graph.query(query)

        # List of edge input should return list of NULL
        query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toFloatList([r])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X),(b:Y) DELETE a, b"""
        self.graph.query(query)

        # List of path input should return list of NULL
        query = """CREATE (a:X), (b:Y)"""
        self.graph.query(query)
        query = """MATCH (a:X), (b:Y) create (a)-[e:R]->(b)"""
        self.graph.query(query)
        query = """MATCH p=()-[]->() RETURN toFloatList([p])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X), (b:Y) DELETE a, b"""
        self.graph.query(query)

        # Test without input argument
        try:
            query = """RETURN toFloatList()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'toFloatList', expected at least 1" in str(e)

    def test08_toIntegerList(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """RETURN toIntegerList(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # List of NULL values input should return list of NULL values
        query = """RETURN toIntegerList([null, null])"""
        expected_result = [[None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Test list with mixed type values
        query = """RETURN toIntegerList(['abc', 7, '5', null, ['a','b']]) """
        expected_result = [[None, 7, 5, None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Tests with type mismatch for node/edge/path inputs
        try:
            self.graph.query("""MATCH (n:X) RETURN toIntegerList(n)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)

        query = """MATCH (n:X) RETURN toIntegerList([n])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH ()-[e]->() RETURN toIntegerList(e)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)

        query = """MATCH ()-[e]->() RETURN toIntegerList([e])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH p=()-[]->() RETURN toIntegerList(p)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)

        query = """MATCH p=()-[]->() RETURN toIntegerList([p])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("RETURN toIntegerList(true)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

        try:
            self.graph.query("RETURN toIntegerList(7.05)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Float" in str(e)

        try:
            self.graph.query("RETURN toIntegerList(7)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            self.graph.query("RETURN toIntegerList('abc')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """CREATE (a:X) RETURN toIntegerList(a)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)
            query = """MATCH (a:X) DELETE a"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toIntegerList(r)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)
            query = """MATCH (a:X), (b:Y) DELETE a, b"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X), (b:Y)"""
            self.graph.query(query)
            query = """MATCH (a:X), (b:Y) CREATE (a)-[r:R]->(b)"""
            self.graph.query(query)
            query = """MATCH p=()-[]->() RETURN toIntegerList(p)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        # List of node input should return list of NULL
        query = """CREATE (a:X) RETURN toIntegerList([a])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X) DELETE a"""
        self.graph.query(query)

        # List of edge input should return list of NULL
        query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toIntegerList([r])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X),(b:Y) DELETE a, b"""
        self.graph.query(query)

        # List of path input should return list of NULL
        query = """CREATE (a:X), (b:Y)"""
        self.graph.query(query)
        query = """MATCH (a:X), (b:Y) create (a)-[e:R]->(b)"""
        self.graph.query(query)
        query = """MATCH p=()-[]->() RETURN toIntegerList([p])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X), (b:Y) DELETE a, b"""
        self.graph.query(query)

        # Test without input argument
        try:
            query = """RETURN toIntegerList()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'toIntegerList', expected at least 1" in str(e)

    def test09_toStringList(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """RETURN toStringList(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # List of NULL values input should return list of NULL values
        query = """RETURN toStringList([null, null])"""
        expected_result = [[None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result 

        # Test list with string values
        query = """RETURN toStringList(['abc', '5.32', 'true', 'this is a test'])"""
        expected_result = [['abc', '5.32', 'true', 'this is a test']]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Test list with float values
        query = """RETURN toStringList([0.32425, 5.32, 7.1])"""
        expected_result = [['0.32425', '5.32', '7.1']]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Test list with mixed type values
        query = """RETURN toStringList(['abc', 7, '5.32', null, ['a','b']]) """
        expected_result = [['abc', '7', '5.32', None, None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # Tests with type mismatch for node/edge/path inputs
        try:
            self.graph.query("""MATCH (n:X) RETURN toStringList(n)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)

        query = """MATCH (n:X) RETURN toStringList([n])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH ()-[e]->() RETURN toStringList(e)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)

        query = """MATCH ()-[e]->() RETURN toStringList([e])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("""MATCH p=()-[]->() RETURN toStringList(p)""")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)

        query = """MATCH p=()-[]->() RETURN toStringList([p])"""
        expected_result = []
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        try:
            self.graph.query("RETURN toStringList(true)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Boolean" in str(e)

        try:
            self.graph.query("RETURN toStringList(7.05)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Float" in str(e)

        try:
            self.graph.query("RETURN toStringList(7)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Integer" in str(e)

        try:
            self.graph.query("RETURN toStringList('abc')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        try:
            query = """CREATE (a:X) RETURN toStringList(a)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Node" in str(e)
            query = """MATCH (a:X) DELETE a"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toStringList(r)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Edge" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        try:
            query = """CREATE (a:X), (b:Y)"""
            self.graph.query(query)
            query = """MATCH (a:X), (b:Y) CREATE (a)-[r:R]->(b)"""
            self.graph.query(query)
            query = """MATCH p=()-[]->() RETURN toStringList(p)"""
            actual_result = self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was Path" in str(e)
            query = """MATCH (a:X),(b:Y) DELETE a, b"""
            self.graph.query(query)

        # List of node input should return list of NULL
        query = """CREATE (a:X) RETURN toStringList([a])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X) DELETE a"""
        self.graph.query(query)

        # List of edge input should return list of NULL
        query = """CREATE (a:X)-[r:R]->(b:Y) RETURN toStringList([r])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X),(b:Y) DELETE a, b"""
        self.graph.query(query)

        # List of path input should return list of NULL
        query = """CREATE (a:X), (b:Y)"""
        self.graph.query(query)
        query = """MATCH (a:X), (b:Y) create (a)-[e:R]->(b)"""
        self.graph.query(query)
        query = """MATCH p=()-[]->() RETURN toStringList([p])"""
        expected_result = [[None]]
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """MATCH (a:X), (b:Y) DELETE a, b"""
        self.graph.query(query)

        # Test without input argument
        try:
            query = """RETURN toStringList()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'toStringList', expected at least 1" in str(e)

    def test09_remove(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN list.remove(null, 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 2nd arg should be integer
        try:
            self.graph.query("RETURN list.remove([1,2,3], '2')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Integer but was String" in str(e)

        # 3rd arg shoulf be integer
        try:
            self.graph.query("RETURN list.remove([1,2,3], 2, '1')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Integer but was String" in str(e)

        # Test without input argument
        try:
            query = """RETURN list.remove()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'list.remove', expected at least 2" in str(e)

        # Test with 1 input argument
        try:
            query = """RETURN list.remove([1,2,3])"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 1 arguments to function 'list.remove', expected at least 2" in str(e)

        # Test with 4 input argument
        try:
            query = """RETURN list.remove([1,2,3], 2, 1, 3)"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 4 arguments to function 'list.remove', expected at most 3" in str(e)

        ### Test valid inputs ###

        expected_result = [[1]]
        query = """RETURN list.remove([1,2,3], 1, 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4]]
        query = """RETURN list.remove([1,2,3,4], 1, 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2]]
        query = """RETURN list.remove([1,2,3], 2, 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.remove([1,2,3], 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test negative index
        expected_result = [[1,2,3]]
        query = """RETURN list.remove([1,2,3,4], -1, 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test negative index
        expected_result = [[2,3,4]]
        query = """RETURN list.remove([1,2,3,4], -4, 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range removal
        expected_result = [[1,2,3]]
        query = """RETURN list.remove([1,2,3,4], -1, 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range removal
        expected_result = [[1]]
        query = """RETURN list.remove([1,2,3,4], -3, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range removal
        expected_result = [[1]]
        query = """RETURN list.remove([1,2,3,4], 1, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out bound index
        expected_result = [[1,2,3,4]]
        query = """RETURN list.remove([1,2,3,4], -5, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out bound index
        expected_result = [[1,2,3,4]]
        query = """RETURN list.remove([1,2,3,4], 4, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3]]
        query = """RETURN list.remove([1,2,3], 1, 0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3]]
        query = """RETURN list.remove([1,2,3], 1, -1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result


    def test10_sort(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN list.sort(null, true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 2nd arg should be bool
        try:
            self.graph.query("RETURN list.sort([1,3,2], '2')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Boolean but was String" in str(e)

        # Test without input argument
        try:
            query = """RETURN list.sort()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'list.sort', expected at least 1" in str(e)

        # Test with 3 input argument
        try:
            query = """RETURN list.sort([1,2,3], 2, 1)"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 3 arguments to function 'list.sort', expected at most 2" in str(e)

        ### Test valid inputs ###
        expected_result = [[1]]
        query = """RETURN list.sort([1])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3]]
        query = """RETURN list.sort([1,3,2])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([1,3,2], true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([3,1,2])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([1,2,3])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([3,2,1])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[3,2,1]]
        query = """RETURN list.sort([1,3,2], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([1,3,2], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([3,1,2], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([1,2,3], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result
        query = """RETURN list.sort([3,2,1], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[[1,2,3],[4,5,6]]]
        query = """RETURN list.sort([[4,5,6], [1,2,3]])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[[1,2,3],[1,2,3,4]]]
        query = """RETURN list.sort([[1,2,3,4], [1,2,3]])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        query = """WITH {a: 1, b: 2, c: 3} as map RETURN list.sort([map, 1, [2,1,3]])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0][0] == {'a': 1, 'b': 2, 'c': 3}
        assert actual_result.result_set[0][0][1] == [2,1,3]
        assert actual_result.result_set[0][0][2] == 1

    def test11_insert(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN list.insert(null, 2, 3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 2nd arg should be integer
        try:
            self.graph.query("RETURN list.insert([1,2,3], '2', 3)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Integer but was String" in str(e)

        # 4th arg shoulf be bool
        try:
            self.graph.query("RETURN list.insert([1,2,3], 2, '1', 3)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Boolean but was Integer" in str(e)

        # Test without input argument
        try:
            query = """RETURN list.insert()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'list.insert', expected at least 3" in str(e)

        # Test with 1 input argument
        try:
            query = """RETURN list.insert([1,2,3])"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 1 arguments to function 'list.insert', expected at least 3" in str(e)

        # Test with 5 input argument
        try:
            query = """RETURN list.insert([1,2,3], 2, 1, true, 1)"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 5 arguments to function 'list.insert', expected at most 4" in str(e)


        ### Test valid inputs ###

        expected_result = [[4,1,2,3]]
        query = """RETURN list.insert([1,2,3], 0, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,2,3]]
        query = """RETURN list.insert([1,2,3], 1, 4, true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,3]]
        query = """RETURN list.insert([1,2,3], 2, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4]]
        query = """RETURN list.insert([1,2,3], 3, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4]]
        query = """RETURN list.insert([1,2,3], -1, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,3]]
        query = """RETURN list.insert([1,2,3], -2, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,2,3]]
        query = """RETURN list.insert([1,2,3], -3, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4,1,2,3]]
        query = """RETURN list.insert([1,2,3], -4, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4]]
        query = """RETURN list.insert([], 0, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4]]
        query = """RETURN list.insert([], -1, 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,[1,3]]]
        query = """RETURN list.insert([1,2,3], 3, [1,2+1])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insert([1,2,3], 4, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insert([1,2,3], -5, 5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test val of type NULL
        expected_result = [[1,2,3]]
        query = """RETURN list.insert([1,2,3], 1, null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[1,2,3]]
        query = """RETURN list.insert([1,2,3], 0, 2, false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[[1,3],1,2,3]]
        query = """RETURN list.insert([[1,3],1,2,3], 4, [1,2+1], false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

    def test12_insertListElements(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN list.insertListElements(null, [1,2,3], 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 2nd arg should be list
        try:
            self.graph.query("RETURN list.insertListElements([1,2,3], '2', 3)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        # 3th arg should be Integer
        try:
            self.graph.query("RETURN list.insertListElements([1,2,3], [2], '1')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected Integer but was String" in str(e)

        # Test without input argument
        try:
            query = """RETURN list.insertListElements()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'list.insertListElements', expected at least 3" in str(e)

        # Test with 1 input argument
        try:
            query = """RETURN list.insertListElements([1,2,3])"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 1 arguments to function 'list.insertListElements', expected at least 3" in str(e)

        # Test with 5 input argument
        try:
            query = """RETURN list.insertListElements([1,2,3], [2], 1, true, 1)"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 5 arguments to function 'list.insertListElements', expected at most 4" in str(e)


        ### Test valid inputs ###

        expected_result = [[4,1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], 0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], 1, true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4]]
        query = """RETURN list.insertListElements([1,2,3], [4], 3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4]]
        query = """RETURN list.insertListElements([1,2,3], [4], -1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], -2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], -3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4,1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4], -4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4]]
        query = """RETURN list.insertListElements([], [4], 0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4]]
        query = """RETURN list.insertListElements([], [4], -1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,[1,3]]]
        query = """RETURN list.insertListElements([1,2,3], [[1,2+1]], 3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [5], 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [5], -5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test val of type NULL
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], null, 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [2], 0, false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[[1,3],1,2,3]]
        query = """RETURN list.insertListElements([[1,3],1,2,3], [[1,2+1]], 4, false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        ### test multiple values in list2 ###

        expected_result = [[4,5,6,1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], 0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,5,6,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,5,6,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4,5,6]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], 3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,4,5,6]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], -1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,4,5,6,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], -2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,4,5,6,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], -3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4,5,6,1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [4,5,6], -4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4,5,6]]
        query = """RETURN list.insertListElements([], [4,5,6], 0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[4,5,6]]
        query = """RETURN list.insertListElements([], [4,5,6], -1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[1,2,3,[1,3],4]]
        query = """RETURN list.insertListElements([1,2,3], [[1,2+1], 4], 3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [5, 6], 4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test out of range index
        expected_result = [[1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [5, 9], -5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[9,7,1,2,3]]
        query = """RETURN list.insertListElements([1,2,3], [9,3,2,7], 0, false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test dup=true
        expected_result = [[1,[1,3],2,3,[1,4],8,[5]]]
        query = """RETURN list.insertListElements([1,[1,3],2,3,[5]], [[1,4],[1,2+1],8,[5]], 4, false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

    def test13_dedup(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN list.dedup(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 1st arg should be list
        try:
            self.graph.query("RETURN list.dedup('2')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected List or Null but was String" in str(e)

        # Test without input argument
        try:
            query = """RETURN list.dedup()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'list.dedup', expected at least 1" in str(e)

        # Test with 2 input argument
        try:
            query = """RETURN list.dedup([1,2,3], 2)"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 2 arguments to function 'list.dedup', expected at most 1" in str(e)


        ### Test valid inputs ###

        expected_result = [[1,2,3,4]]
        query = """RETURN list.dedup([1,2,3,2,2,1,4])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[3]]
        query = """RETURN list.dedup([3,3,3])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[3,[1,2],[1]]]
        query = """RETURN list.dedup([3,[1,2],3,[1],[1,2]])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # duplicates are decided as DISTINCT decides them, for a short list and
        # for one long enough to be hashed
        for pair, kept in [
            ("{a: null, b: 1}, {a: 0, b: 2}", 2),
            ("9007199254740992.0, 9007199254740993", 2),
            ("vecf32([0.0]), vecf32([-0.0])", 2),
            ("0.0 / 0.0, 0.0 / 0.0", 1),
            ("0, -0.0", 1),
            ("1, 1.0", 1),
            ("null, null", 1),
        ]:
            query = f"""UNWIND [{pair}] AS x RETURN count(DISTINCT [x])"""
            assert self.graph.query(query).result_set[0][0] == kept, query

            query = f"""RETURN size(list.dedup([{pair}]))"""
            assert self.graph.query(query).result_set[0][0] == kept, query

            query = f"""RETURN size(list.dedup([x IN range(1, 20) | 'pad'] + [{pair}]))"""
            assert self.graph.query(query).result_set[0][0] == kept + 1, query

            # list.insertListElements skips what the list, or the inserted
            # elements before it, already hold
            a, b = pair.split(", ") if "{" not in pair else ("{a: null, b: 1}", "{a: 0, b: 2}")
            query = f"""RETURN size(list.insertListElements([{a}], [{b}], 0, false))"""
            assert self.graph.query(query).result_set[0][0] == kept, query

            query = f"""RETURN size(list.insertListElements(range(1001, 1020), [{pair}], 0, false))"""
            assert self.graph.query(query).result_set[0][0] == kept + 20, query

    def test14_insert_without_duplicates(self):
        # the value is left out only when `=` finds it in the list
        for held, value, size in [
            ("1", "1.0", 1),
            ("9007199254740992.0", "9007199254740993", 1),
            ("vecf32([0.0])", "vecf32([-0.0])", 1),
            ("{a: 1}", "{a: 1}", 1),
            ("[null]", "[null]", 2),
            ("{a: null}", "{a: null}", 2),
            ("{a: null}", "{a: 1}", 2),
            ("{a: null, b: 1}", "{a: 0, b: 2}", 2),
            ("{a: null}, {a: 1}", "{a: 1}", 2),
        ]:
            query = f"""RETURN size(list.insert([{held}], 0, {value}, false))"""
            assert self.graph.query(query).result_set[0][0] == size, query

    def test15_dedup_shared_and_deep_nesting(self):
        # `[x, x]` forty times over is forty lists, and 2^40 values to walk
        query = """WITH reduce(x = [1], i IN range(1, 40) | [x, x]) AS x
                   RETURN size(list.dedup([i IN range(1, 20) | 'pad'] + [x])),
                          size(list.insertListElements(range(1, 20), [x], 0, false))"""
        assert self.graph.query(query).result_set[0] == [2, 21]

        query = """WITH reduce(x = [1], i IN range(1, 40) | [x, x]) AS x
                   RETURN size(list.dedup([x, x] + range(1, 20))),
                          size(list.insertListElements([x, x] + range(1, 20), [], 0, false))"""
        assert self.graph.query(query).result_set[0] == [21, 22]

        # large elements are still told apart
        query = """WITH [i IN range(1, 20) | range(i % 2, 5000)] AS l
                   RETURN size(list.dedup(l))"""
        assert self.graph.query(query).result_set[0][0] == 2

    # Slicing, concatenation, IN and the list functions, checked against Python's
    # own list operations. Every query goes through common.query, which also
    # runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_list_range(self):
        res = query(self.checked_graph, "RETURN [1, 2, 3][null..1] AS r")
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "RETURN [1, 2, 3][1..null] AS r")
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "RETURN [1, 2, 3][..] AS r")
        assert res.result_set == [[[1, 2, 3]]]

    def test_list_range_bound_errors(self):
        # A bound that fails to parse used to be read as a missing bound, so the
        # slice ran as [..2] / [1..] instead of failing.
        query_exception(self.checked_graph, "RETURN [1, 2, 3][abs()..2]", "Received 0 arguments to function 'abs'")
        query_exception(self.checked_graph, "RETURN [1, 2, 3][1..abs()]", "Received 0 arguments to function 'abs'")
        for q in ["RETURN [1, 2, 3][1+..2]", "RETURN [1, 2, 3][1..2+]", "RETURN [1, 2, 3][(1..2]"]:
            query_exception(self.checked_graph, q, "Invalid input")

    @given(st.integers(-10, 10), st.integers(-10, 10))
    def test_prop_list_range(self, a, b):
        res = query(self.checked_graph, f"RETURN [1, 2, 3, 4, 5][{a}..{b}] AS r")
        assert res.result_set == [[[1, 2, 3, 4, 5][a:b]]]
        res = query(self.checked_graph, "RETURN [1, 2, 3, 4, 5][$from..$to] AS r", params={"from": a, "to": b})
        assert res.result_set == [[[1, 2, 3, 4, 5][a:b]]]

        res = query(self.checked_graph, f"RETURN [1, 2, 3, 4, 5][{a}..] AS r")
        assert res.result_set == [[[1, 2, 3, 4, 5][a:]]]
        res = query(self.checked_graph, f"RETURN [1, 2, 3, 4, 5][..{a}] AS r")
        assert res.result_set == [[[1, 2, 3, 4, 5][:a]]]

    @given(
        st.lists(st.booleans() | st.integers(-10, 10) | text_st),
        st.lists(st.booleans() | st.integers(-10, 10) | text_st),
    )
    def test_list_concat(self, a, b):
        res = query(self.checked_graph, "RETURN $a + $b", params={"a": a, "b": b})
        assert res.result_set == [[a + b]]

    @given(
        st.lists(st.booleans() | st.integers(-10, 10) | text_st),
        st.booleans() | st.integers(-10, 10) | text_st,
    )
    def test_list_append(self, a, b):
        res = query(self.checked_graph, "RETURN $a + $b", params={"a": a, "b": b})
        assert res.result_set == [[a + [b]]]

    def test_in_list(self):
        for value in [True, False, [1]]:
            res = query(self.checked_graph, "RETURN $p IN [$p]", params={"p": value})
            assert res.result_set == [[True]]

    @given(st.lists(st.integers(-10, 10) | text_st), st.integers(-10, 10) | text_st)
    def test_prop_in_list(self, a, b):
        res = query(self.checked_graph, "RETURN $b IN $a", params={"a": a, "b": b})
        assert res.result_set == [[b in a]]

    @given(
        st.none()
        | text_st
        | st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_list_size(self, a):
        res = query(self.checked_graph, "RETURN size($a)", params={"a": a})
        assert res.result_set == [[len(a) if a is not None else None]]

    @given(
        st.none()
        | st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_list_head(self, a):
        res = query(self.checked_graph, "RETURN head($a)", params={"a": a})
        assert res.result_set == [[a[0] if a else None]]

    @given(
        st.none()
        | st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_list_last(self, a):
        res = query(self.checked_graph, "RETURN last($a)", params={"a": a})
        assert res.result_set == [[a[-1] if a else None]]

    @given(
        st.none()
        | st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_list_tail(self, a):
        res = query(self.checked_graph, "RETURN tail($a)", params={"a": a})
        if a is None:
            assert res.result_set == [[None]]
        elif len(a) == 0:
            assert res.result_set == [[[]]]
        else:
            assert res.result_set == [[a[1:]]]

    @given(
        st.none()
        | st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_list_reverse(self, a):
        res = query(self.checked_graph, "RETURN reverse($a)", params={"a": a})
        assert res.result_set == [[a[::-1] if a is not None else None]]

    def test_nested_list(self):
        lparen = "[" * 100
        rparen = "]" * 100
        res = query(self.checked_graph, f"RETURN {lparen}1{rparen}")
        expected = [1]
        for _ in range(100):
            expected = [expected]
        assert res.result_set == [expected]

    def test_list_argument_type_check_is_not_per_row_linear(self):
        """A function taking `List<Any>` (size, head, last, ...) must not walk the
        list to type-check it: every element is accepted, and the walk made each
        call O(len), so reading one large list variable per row was quadratic.
        100k elements x 100k rows took tens of seconds before the fix and
        milliseconds after; the 10s ceiling is generous. The ceiling is the query's
        own TIMEOUT, so a regression fails at 10s instead of running to the end."""
        for expr in ["size(ns)", "head(ns)", "last(ns)"]:
            q = f"WITH range(0, 99999) AS ns UNWIND range(0, 99999) AS i RETURN count({expr})"
            try:
                res = self.checked_graph.query(q, timeout=10_000)
            except ResponseError as e:
                raise AssertionError(f"{expr} per row is quadratic: {e}") from e
            assert res.result_set == [[100000]], q


IN_LIST_GRAPH_ID = "in_list_filter"


class testInListFilter(FlowTestsBase):
    """`x IN $list` over a long parameter list is a hashed lookup. It must
    answer exactly as the linear scan does, including NULL and type rules."""

    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(IN_LIST_GRAPH_ID)

    def teardown_method(self):
        self.graph.delete()

    def probe(self, ls, values):
        """`v IN $ls` for each probe, in order."""
        q = "UNWIND range(0, size($vs) - 1) AS i RETURN $vs[i] IN $ls ORDER BY i"
        return [r[0] for r in self.graph.query(q, {'ls': ls, 'vs': values}).result_set]

    def test01_strings(self):
        short = ['a', 'b', 'c']
        long = short + ['pad%d' % i for i in range(40)]
        probes = ['a', 'zzz', 5, 1.0, None, True]
        want = [True, False, False, False, None, False]
        assert self.probe(short, probes) == want
        assert self.probe(long, probes) == want

    def test02_null_member_turns_a_miss_into_null(self):
        short = ['a', None]
        long = short + ['pad%d' % i for i in range(40)]
        probes = ['a', 'zzz', 5, None]
        want = [True, None, False, None]
        assert self.probe(short, probes)[:2] == want[:2]
        assert self.probe(long, probes)[:2] == want[:2]
        # a probe of another type goes the linear way, hashed or not
        assert self.probe(long, probes) == self.probe(short, probes)

    def test03_ints(self):
        short = [1, 2, 3]
        long = short + list(range(100, 140))
        probes = [1, 7, 2.0, 2.5, 'x', None, True]
        assert self.probe(long, probes) == self.probe(short, probes)
        assert self.probe(long, [1, 7, 139]) == [True, False, True]

    def test04_int_list_with_null(self):
        long = [None] + list(range(40))
        assert self.probe(long, [3, 99]) == [True, None]

    def test05_mixed_and_float_lists_keep_cypher_equality(self):
        long = [1.0, 'x'] + list(range(100, 140))
        assert self.probe(long, [1, 'x', 100, 'y', 1.0]) == [True, True, True, False, True]
        nested = [[1, None]] + list(range(40))
        assert self.probe(nested, [[1, None], [2, 2]]) == self.probe(nested[:1], [[1, None], [2, 2]])

    def test06_filter_with_another_predicate(self):
        self.graph.query("UNWIND range(0, 99) AS i CREATE (:F {k: 'key' + toString(i), x: i})")
        ls = ['key%d' % i for i in range(60)]
        q = "MATCH (n:F) WHERE n.k IN $ls AND n.x IS NOT NULL RETURN count(n)"
        assert self.graph.query(q, {'ls': ls}).result_set[0][0] == 60
        q = "MATCH (n:F) WHERE n.x IN $ls RETURN count(n)"
        assert self.graph.query(q, {'ls': list(range(30, 130))}).result_set[0][0] == 70
