from common import *
import itertools
from hypothesis import given, strategies as st
from checked_query import query, query_exception, delete_graph, text_st, at_least_1_text_st

GRAPH_ID = "value_comparison"
values = ["str1", "str2", False, True, 5, 10.5]


def cypher_xor(a, b, c):
    """
    This function simulates the XOR operation for three boolean values.
    It returns True if an odd number of inputs are True, otherwise it returns False.
    """
    if a == "null" or b == "null" or c == "null":
        return None
    else:
        return a ^ b ^ c


class testValueComparison(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("value_comparison_properties")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def populate_graph(cls):
        nodes = []
        for idx, v in enumerate(values):
            nodes.append(Node(alias=f"n{idx}", labels="value", properties={"val": v}))

        # Add an additional node with no properties
        nodes.append(Node(labels="value"))

        nodes_str = [str(n) for n in nodes]
        cls.graph.query(f"CREATE {','.join(nodes_str)}")

    # Verify the ordering of values that can and cannot be directly compared
    def test_orderability(self):
        query = """MATCH (v:value) RETURN v.val ORDER BY v.val"""
        actual_result = self.graph.query(query)
        expected = [['str1'],
                    ['str2'],
                    [False],
                    [True],
                    [5],
                    [10.5],
                    [None]]
        assert actual_result.result_set == expected

        # Expect the results to appear in reverse when using descending order
        query = """MATCH (v:value) RETURN v.val ORDER BY v.val DESC"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected[::-1]

    # From the Cypher specification:
    # "In a mixed set, any numeric value is always considered to be higher than any string value"
    def test_mixed_type_min(self):
        query = """MATCH (v:value) RETURN MIN(v.val)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 'str1'

    def test_mixed_type_max(self):
        query = """MATCH (v:value) RETURN MAX(v.val)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 10.5

    # Verify that disjoint types pass <> filters
    def test_disjoint_comparisons(self):
        # Compare all node pairs under a Cartesian product
        query = """MATCH (v:value), (w:value) WHERE ID(v) <> ID(w) AND v.val = w.val RETURN v"""
        actual_result = self.graph.query(query)
        # No nodes have the same property, so there should be 0 equal results
        expected_result_count = 0
        assert len(actual_result.result_set) == expected_result_count

        query = """MATCH (v:value), (w:value) WHERE ID(v) <> ID(w) AND v.val <> w.val RETURN v"""
        actual_result = self.graph.query(query)
        # Every comparison should produce an inequal result
        node_count = self.graph.query("MATCH (n) RETURN count(n)").result_set[0][0] # The node with value set as "null" should not be returned or be part of evaluation.
        expected_result_count = (node_count - 1) * (node_count - 2)
        assert len(actual_result.result_set) == expected_result_count

    # Verify that comparisons between very small and very large values are ordered properly.
    def test_large_comparisons(self):
        query = """UNWIND [933, 1099511628237] AS val RETURN val ORDER BY val"""
        actual_result = self.graph.query(query)
        expected = [[933], [1099511628237]]
        assert actual_result.result_set == expected

    # Verify that AND conditions on true, false, and NULL values evaluate appropriately
    def test_AND_truth_tables(self):
        # Test two non-NULL values
        query = """RETURN true AND true, true AND false, false AND true, false AND false"""
        actual_result = self.graph.query(query)
        expected_val = [True, False, False, False] # Truth table for AND
        assert actual_result.result_set[0] == expected_val

        # false AND null == false 
        query = """RETURN false AND NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == False

        # true AND null == null 
        query = """RETURN true AND NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # Test two NULL values
        query = """RETURN NULL AND NULL"""
        actual_result = self.graph.query(query)
        # AND comparisons with two NULL values evaluate to NULL
        assert actual_result.result_set[0][0] == None

    # Verify that OR conditions on true, false, and NULL values evaluate appropriately
    def test_OR_truth_tables(self):
        # Test two non-NULL values
        query = """RETURN true OR true, true OR false, false OR true, false OR false"""
        actual_result = self.graph.query(query)
        expected_val = [True, True, True, False] # Truth table for OR
        assert actual_result.result_set[0] == expected_val

        # false OR null == null
        query = """RETURN false OR NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # true OR null == true
        query = """RETURN true OR NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True

        # null OR null == null
        query = """RETURN NULL OR NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

    # Verify that XOR conditions on true, false, and NULL values evaluate appropriately
    def test_XOR_truth_tables(self):
        # Test two non-NULL values
        query = """RETURN true XOR true, true XOR false, false XOR true, false XOR false"""
        actual_result = self.graph.query(query)
        expected_val = [False, True, True, False] # Truth table for XOR
        assert actual_result.result_set[0] == expected_val

        # Test one NULL value
        query = """RETURN true XOR null, false XOR null"""
        actual_result = self.graph.query(query)
            # XOR comparisons with one NULL value always evaluate to null
        expected_val = [None, None]
        assert actual_result.result_set[0] == expected_val

        # Test two NULL values
        query = """RETURN NULL XOR NULL"""
        actual_result = self.graph.query(query)
        # XOR comparisons with two NULL values evaluate to NULL
        assert actual_result.result_set[0][0] == None

    # Verify that NOT conditions on true, false, and NULL values evaluate appropriately
    def test_NOT_truth_tables(self):
        # Test non-NULL values
        query = """RETURN NOT true, NOT false"""
        actual_result = self.graph.query(query)
        expected_val = [False, True] # Truth table (single-valued) for NOT
        assert actual_result.result_set[0] == expected_val

        # NOT null == null
        query = """RETURN NOT NULL"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

    def test_coalesce(self):
        query = """MATCH (n) RETURN COALESCE(n.a, n.b, n.c)"""
        actual_result = self.graph.query(query)
        # Test default value - everything is null.
        assert [[None], [None], [None], [None], [None], [None], [None]] == actual_result.result_set
        query = """MATCH (n) SET n.c = 'c' RETURN COALESCE(n.a, n.b, n.c)"""
        actual_result = self.graph.query(query)
        # Test value search, last expressions is not null.
        assert [['c'], ['c'], ['c'], ['c'], ['c'], ['c'], ['c']] == actual_result.result_set
        query = """MATCH (n) SET n.b = 2 RETURN COALESCE(n.a, n.b, n.c)"""
        actual_result = self.graph.query(query)
        # Test value search, second expressions is not null.
        assert [[2], [2], [2], [2], [2], [2], [2]] == actual_result.result_set
        query = """MATCH (n) SET n.a = 1.1 RETURN COALESCE(n.a, n.b, n.c)"""
        actual_result = self.graph.query(query)
        # Test value search, first expressions is not null.
        assert [[1.1], [1.1], [1.1], [1.1], [1.1], [1.1], [1.1]] == actual_result.result_set

    # Verify string concatenation in comparison expressions
    def test_string_concat_comparison(self):
        # Test additional string concatenation comparison cases
        query = """RETURN 'abc' <= ('def' + 'ghi')"""
        actual_result = self.graph.query(query)
        # 'abc' <= 'defghi' should be true
        assert actual_result.result_set[0][0] == True

        query = """RETURN 'xyz' > ('abc' + 'def')"""
        actual_result = self.graph.query(query)
        # 'xyz' > 'abcdef' should be true
        assert actual_result.result_set[0][0] == True

        query = """RETURN 'test' = ('te' + 'st')"""
        actual_result = self.graph.query(query)
        # 'test' = 'test' should be true
        assert actual_result.result_set[0][0] == True


    def test_map_inequality_with_disjoint_values(self):
        # Issue #2913: a map comparison stops at the first disjoint value pair,
        # and `<>` read only that "equal" ordering, so `{a:1} <> {a:'x'}` was
        # false (as was `=`). As in C, disjoint values make maps unequal.
        query = """RETURN {a:1} <> {a:'x'}, {a:1} = {a:'x'},
                          {a:1, b:1} <> {a:'x', b:2}, {a:1} <> {a:null},
                          {a:1} <> {a:1}"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[True, False, True, None, False]]

        query = """UNWIND [{a:1}, {a:'x'}, {a:2}, {a:null}] AS m
                   WITH m WHERE m <> {a:'x'} RETURN collect(m)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[[{'a': 1}, {'a': 2}]]]

    # Equality of null, scalars, lists and maps, IS NULL propagation and XOR, run on random values with hypothesis. Every query goes through checked_query.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.

    @given(
        st.none()
        | st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        | st.dictionaries(
            at_least_1_text_st, st.none() | st.booleans() | st.integers(-10, 10) | text_st
        )
    )
    def test_equal_null(self, a):
        res = query(self.checked_graph, "RETURN $a = null", params={"a": a})
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN null = $a", params={"a": a})
        assert res.result_set == [[None]]

    @given(
        st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.booleans() | st.integers(-10, 10) | text_st)
        | st.dictionaries(
            at_least_1_text_st, st.booleans() | st.integers(-10, 10) | text_st
        )
    )
    def test_prop_equal(self, a):
        res = query(self.checked_graph, "RETURN $a = $a", params={"a": a})
        assert res.result_set == [[True]]

    @given(
        st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.booleans() | st.integers(-10, 10) | text_st)
        | st.dictionaries(
            at_least_1_text_st, st.booleans() | st.integers(-10, 10) | text_st
        )
    )
    def test_prop_equal_extra(self, a):
        res = query(self.checked_graph, "RETURN $a = $a = $a AS res", params={"a": a})
        assert res.result_set == [[True]]

        res = query(self.checked_graph, "RETURN $a = $a = $a = $b AS res", params={"a": a, "b": "foo"})
        assert res.result_set == [[False]]

    @given(
        st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.booleans() | st.integers(-10, 10) | text_st)
        | st.dictionaries(
            at_least_1_text_st, st.booleans() | st.integers(-10, 10) | text_st
        ),
        st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.booleans() | st.integers(-10, 10) | text_st)
        | st.dictionaries(
            at_least_1_text_st, st.booleans() | st.integers(-10, 10) | text_st
        ),
    )
    def test_prop_equal2(self, a, b):
        res = query(self.checked_graph, "RETURN $a = $b", params={"a": a, "b": b})
        if isinstance(a, list) and isinstance(b, list):
            assert res.result_set == [
                [a == b and all(type(x) == type(y) for x, y in zip(a, b))]
            ]
        elif isinstance(a, dict) and isinstance(b, dict):
            assert res.result_set == [
                [a == b and all(type(a[k]) == type(b[k]) for k in a.keys())]
            ]
        else:
            assert res.result_set == [[a == b and type(a) == type(b)]]

    def test_is_equal(self):
        res = query(self.checked_graph, "RETURN $a = $a AS res", params={"a": None})
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "RETURN [null] = [null] AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN [1] = [1, null] AS res")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN [1, 2] = [null, 'foo'] AS res")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN [1, 2] = [null, 2] AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN [[1]] = [[1], [null]] AS res")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN [[1, 2], [1, 3]] = [[1, 2], [null, 'foo']] AS res")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN [[1, 2], ['foo', 'bar']] = [[1, 2], [null, 'bar']] AS res")
        assert res.result_set == [[None]]


    def test_xor(self):
        # Define the possible values
        values = [True, False, "null"]

        # Generate all possible triples
        triples = list(itertools.product(values, repeat=3))

        for a, b, c in triples:
            res = query(self.checked_graph, f"RETURN {a} XOR {b} XOR {c} AS r")
            expected = cypher_xor(a, b, c)
            assert res.result_set == [[expected]]

    def test_not_not_type_checks_its_operand(self):
        query_exception(self.checked_graph, "RETURN NOT NOT 1", "Type mismatch")
        query_exception(self.checked_graph, "RETURN NOT NOT NOT NOT 1", "Type mismatch")
        res = query(self.checked_graph, "RETURN NOT NOT true, NOT NOT NOT true, NOT NOT null")
        assert res.result_set == [[True, False, None]]

    def test_boolean_operator_type_mismatch_names_the_type(self):
        # The operand's type in the engine's own vocabulary, as C words it — not
        # Rust's Debug form (`Int(3)`, `String("a")`).
        for q, t in [
            ("UNWIND [3] AS x RETURN x AND true", "Integer"),
            ("UNWIND [3] AS x RETURN x OR false", "Integer"),
            ("UNWIND [3] AS x RETURN x XOR true", "Integer"),
            ("UNWIND ['a'] AS x RETURN x AND true", "String"),
        ]:
            query_exception(self.checked_graph, q, f"Type mismatch: expected Boolean or Null but was {t}")
