import pytest
from common import *
import math
from math import floor, ceil, sqrt
import sys
from hypothesis import given, strategies as st
from checked_query import (
    query,
    query_exception,
    assert_result_set_equal_no_order,
    assert_float_equal,
    delete_graph,
    text_st,
)

GRAPH_ID = "aggregations"

class testAggregations():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # an empty graph: GRAPH.DELETE fails on a graph that does not exist
        cls.graph.query("RETURN 1")

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("aggregates_against_python")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def get_res_and_assertEquals(self, query, expected_result):
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result
    
    def get_res_and_assertAlmostEquals(self, query, expected_result):
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(expected_result[0][0], abs=0.0001)

    # test aggregation default values
    # default values should be returned when the aggregation operation
    # was not given any data to process
    # and the aggregation doesn't specify any keys
    def test01_empty_aggregation(self):
        # default aggregation values
        expected_result = [0,    # count
                           None, # min
                           None, # max
                           0,    # sum
                           None, # avg
                           0,    # stDev
                           0,    # stDevP
                           [],   # collect,
                           None, # percentileDisc
                           None  # percentileCont
                           ]

        query = """MATCH (n) WHERE n.v = 'noneExisting'
                   RETURN count(n), min(n.v), max(n.v), sum(n.v), avg(n.v),
                   stDev(n.v), stDevP(n.v), collect(n),
                   percentileDisc(n.v, 0.5), percentileCont(n.v, 0.5)"""
        result = self.graph.query(query)
        assert result.result_set[0] == expected_result

        # issue a similar query only perform aggregations within a WITH clause
        query = """MATCH (n) WHERE n.v = 'noneExisting'
                   WITH count(n) as A, min(n.v) as B, max(n.v) as C, sum(n.v) as D,
                   avg(n.v) as E, stDev(n.v) as F,  stDevP(n.v) as G,
                   collect(n) as H, percentileDisc(n.v, 0.5) as I,
                   percentileCont(n.v, 0.5) as J
                   RETURN *"""

        result = self.graph.query(query)
        assert result.result_set[0] == expected_result
    
    def test02_countTest(self):
        query = "UNWIND [NULL, NULL, NULL, NULL, NULL] AS x RETURN count(1)"
        expected = 5
        actual_result = self.graph.query(query).result_set[0][0]
        assert actual_result == expected
    
    def test03_partialCountTest(self):
        query = "UNWIND [NULL, 1, NULL, 1, NULL, 1, NULL, 1, NULL, 1] AS x RETURN count(x)"
        expected = 5
        actual_result = self.graph.query(query).result_set[0][0]
        assert actual_result == expected
    
    def test04_percentileCont(self):
        expected_values = []
        percentile_doubles = [0, 0.1, 0.33, 0.5, 1]
        arr = [2, 4, 6, 8, 10]
        count = 5
        for i in range(5):
            x = percentile_doubles[i] * (count - 1)
            lower_idx = floor(x)
            upper_idx = ceil(x)
            if lower_idx == upper_idx or lower_idx == (count - 1):
                expected_values.append([[arr[lower_idx]]])
                continue
            lower = arr[lower_idx]
            upper = arr[upper_idx]

            expected_values.append([[lower * (upper_idx - x) + (upper * (x - lower_idx))]])

        for i in range(5):
            query = f'UNWIND [2, 4, 6, 8, 10] AS x RETURN percentileCont(x, {percentile_doubles[i]})'
            self.get_res_and_assertAlmostEquals(query, expected_values[i])
    
    def test05_percentileDisc(self):
        percentile_doubles = [0, 0.1, 0.33, 0.5, 1]
        expected = [0, 0, 1, 2, 4]
        expectedResults = [0] * 5
        for i in range(1, 6):
            expectedResults[i-1] = i * 2
        for i in range(5):
            query = f'UNWIND [2, 4, 6, 8, 10] AS x RETURN percentileDisc(x, {percentile_doubles[i]})'
            self.get_res_and_assertAlmostEquals(query, [[expectedResults[expected[i]]]])
        
        query = f'UNWIND [0.5, 0, 1] AS x RETURN percentileDisc(x, 0)'
        self.get_res_and_assertAlmostEquals(query, [[0]])
    
    def test06_StDev(self):
        # Edge case - less than 2 arguments.
        self.get_res_and_assertEquals("RETURN stDev(5.1)", [[0]])
        # 10 first integers.
        query = f'UNWIND [1, 2, 3, 4, 5, 6 , 7, 8, 9, 10] AS x RETURN stDev(x)'
        sum = 0
        for i in range(1, 11):
            sum += i
        mean = sum / 10
        tmp_var = 0
        for i in range(1, 11):
            tmp_var += pow(i-mean, 2)
        sample_var = tmp_var / 9
        sample_res = sqrt(sample_var)
        self.get_res_and_assertAlmostEquals(query, [[sample_res]])

    def test07_AverageDoubleOverflow(self):
        double_max = '1.7976931348623157e+308'
        query = f'UNWIND [{double_max}, {double_max} / 2] AS x RETURN avg(x)'
        query2 = f'RETURN ({double_max} / 2 + {double_max} / 4)'
        res1 = self.graph.query(query).result_set[0][0]
        res2 = self.graph.query(query2).result_set[0][0]
        assert res1 == res2
    
    def test08_AggregateLongOverflow(self):
        long_max = 2147483647
        query = f'UNWIND [{long_max}, {long_max / 2}] AS x RETURN avg(x)'
        expected = [[long_max / 2 + long_max / 4]]
        self.get_res_and_assertAlmostEquals(query, expected)
    
    def test09_AggregateWithNullFilter(self):
        query = 'CREATE (:L {p:0.0/0.0})'
        self.graph.query(query)

        query = 'MATCH (n:L) WHERE (null <> false) XOR true RETURN COUNT(n)'
        expected = [[0]]
        self.get_res_and_assertAlmostEquals(query, expected)

        # the node is stored: it is the filter that removes it
        self.get_res_and_assertEquals('MATCH (n:L) RETURN COUNT(n)', [[1]])

    def test10_AggregateCollection(self):
        """
            Collect a bunch of different items
        """

        # the first node takes ID 0, so the two persons get IDs 1 and 2:
        # the last query picks an element by ID(p) % 2
        self.graph.delete()
        self.graph.query("CREATE (:L)")

        # Collecting null values
        q = "RETURN collect(NULL) AS collection"
        expected = [[[]]]  # Empty collection
        self.get_res_and_assertEquals(q, expected)

        # Collecting integers
        q = "RETURN collect(1) AS collection"
        expected = [[[1]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting multiple integers
        q = "UNWIND [1, 2, 3] AS x RETURN collect(x)"
        expected = [[[1, 2, 3]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting floating point numbers
        q = "UNWIND [1.1, 2.2, 3.3] AS x RETURN collect(x)"
        expected = [[[1.1, 2.2, 3.3]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting strings
        q = "UNWIND ['a', 'b', 'c'] AS x RETURN collect(x)"
        expected = [[['a', 'b', 'c']]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting booleans
        q = "UNWIND [true, false] AS x RETURN collect(x)"
        expected = [[[True, False]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting mixed data types
        q = "UNWIND [1, 'a', 3.14, true, NULL] AS x RETURN collect(x)"
        expected = [[[1, 'a', 3.14, True]]]  # Null collection should be empty
        self.get_res_and_assertEquals(q, expected)

        # Collecting an empty set
        q = "MATCH (n:NoneExisting) WHERE false RETURN collect(n)"
        expected = [[[]]]
        self.get_res_and_assertEquals(q, expected)

        # Create a few nodes
        res = self.graph.query("""CREATE (a:Person {name: 'Alice'}),
                                         (b:Person {name: 'Bob'})
                                  RETURN a, b""")
        nodes = [res.result_set[0][0], res.result_set[0][1]]

        # Collecting nodes properties
        q = """MATCH (p:Person)
               WITH p
               ORDER BY p.name
               RETURN collect(p.name) AS names"""

        expected = ['Alice', 'Bob']
        res = self.graph.query(q).result_set
        assert res[0][0] == expected

        # Collecting nodes
        q = """MATCH (p:Person)
               WITH p
               ORDER BY p.name
               RETURN collect(p) AS nodes"""
        expected = nodes
        res = self.graph.query(q).result_set
        assert res[0][0] == expected

        # Collecting relationships
        res = self.graph.query("""UNWIND range(0,1) AS x
                                  CREATE (:A)-[r:RELATES_TO]->(:B)
                                  RETURN r
                                  ORDER BY ID(r)""")
        edges = [row[0] for row in res.result_set]

        q = """MATCH (:A)-[r:RELATES_TO]->(:B)
               WITH r
               ORDER BY ID(r)
               RETURN collect(r) AS edges"""

        expected = edges
        res = self.graph.query(q).result_set[0][0]
        assert res == expected

        # Collecting maps (dictionaries)
        q = "RETURN collect({key:'value', num:42}) AS collection"
        expected = [[[{'key': 'value', 'num': 42}]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting lists
        q = "RETURN collect([1, 2, 3]) AS collection"
        expected = [[[ [1, 2, 3] ]]]
        self.get_res_and_assertEquals(q, expected)

        # Collecting large dataset
        q = """UNWIND range(1, 10000) AS x
               RETURN collect({x:x, str: toString(x)}), collect([x, -x])"""
        expected = [
                [ {'x':x, 'str': str(x)} for x in range(1, 10001) ],
                [ [x, -x]                for x in range(1, 10001) ]
        ]
        res = self.graph.query(q).result_set[0]
        assert res == expected

        # Collecting passed values
        q = """
        WITH [{a: 'Hello', b: [1, {x: 'y'}, 'GoodBye!']}, 4] AS collection
        MATCH (p:Person)
        WITH p, collection[ID(p) % 2] AS elem0, collect(collection[0]) AS collection
        ORDER BY ID(p) ASC
        WITH elem0, collection[0] AS collection
        RETURN elem0, collection
        """

        res = self.graph.query(q).result_set
        expected = [
            [4, {'a': 'Hello', 'b': [1, {'x': 'y'}, 'GoodBye!']}],
            [{'a': 'Hello', 'b': [1, {'x': 'y'}, 'GoodBye!']},
             {'a': 'Hello', 'b': [1, {'x': 'y'}, 'GoodBye!']}]
        ]

        assert res == expected

    def test_aggregate_over_map_property(self):
        # Issue #2555: an aggregation whose only argument is a bare one-level
        # dot access on a *map* aggregated nothing at all — `collect()` gave
        # `[]`, `count()` gave 0, `sum()` gave 0 — with no error. The bulk
        # aggregate-input path read the column through its own node/edge
        # lookup, which answered null for a map; every shape that missed that
        # path (bracket index, a wrapping function, a grouping key) was fine,
        # which is what made it so easy to miss.
        rows = "UNWIND [{t:'a', n:1}, {t:'b', n:2}] AS row"
        assert self.graph.query(f"{rows} RETURN collect(row.t)").result_set == [[['a', 'b']]]
        assert self.graph.query(f"{rows} RETURN count(row.t)").result_set == [[2]]
        assert self.graph.query(f"{rows} RETURN max(row.t)").result_set == [['b']]
        assert self.graph.query(f"{rows} RETURN sum(row.n)").result_set == [[3]]
        assert self.graph.query(f"{rows} RETURN collect(row.t), count(*)").result_set == [[['a', 'b'], 2]]
        assert self.graph.query("WITH {t:'a'} AS row RETURN collect(row.t)").result_set == [[['a']]]

        # The shapes that always worked must keep working: whichever path an
        # aggregation input takes, it has to agree with the others.
        assert self.graph.query(f"{rows} RETURN collect(row['t'])").result_set == [[['a', 'b']]]
        assert self.graph.query(f"{rows} RETURN collect(toUpper(row.t))").result_set == [[['A', 'B']]]
        assert self.graph.query(f"{rows} RETURN 1 AS k, collect(row.t)").result_set == [[1, ['a', 'b']]]
        assert self.graph.query("UNWIND [{m:{k:'a'}},{m:{k:'b'}}] AS row RETURN collect(row.m.k)").result_set == [[['a', 'b']]]
        # DISTINCT takes its own analysis branch.
        assert self.graph.query("UNWIND [{t:'a'},{t:'a'},{t:'b'}] AS row RETURN count(DISTINCT row.t)").result_set == [[2]]

        # A missing map key is null, and null does not accumulate.
        assert self.graph.query(f"{rows} RETURN count(row.missing), collect(row.missing)").result_set == [[0, []]]

        # Node and relationship properties still take the bulk path.
        self.graph.query("CREATE (:M {v: 1})-[:R {w: 2}]->(:M {v: 3})")
        assert self.graph.query("MATCH (n:M) RETURN sum(n.v)").result_set == [[4]]
        assert self.graph.query("MATCH ()-[r:R]->() RETURN sum(r.w)").result_set == [[2]]

    def test_computed_group_key_matches_a_precomputed_one(self):
        # A grouping key that is not a bare variable or property used to send
        # the *whole* aggregate operator down the per-row path — aggregate
        # inputs losing their bulk extraction along with it. The oracle for the
        # columnar key is the same key computed in a `WITH`, which reaches the
        # aggregate as a plain variable and so takes the path that always
        # existed. The two must agree on values, on grouping, and on order.
        self.graph.delete()
        self.graph.query(
            "UNWIND range(0, 99) AS i CREATE (:K {i: i, s: toString(i % 7)})")

        for key in ["k.i % 5", "k.i / 10", "k.s + '!'", "toUpper(k.s)",
                    "k.i % 5 + k.i % 3", "abs(k.i - 50)", "[k.i % 4]",
                    "k.missing", "k.i % 2 = 0"]:
            direct = self.graph.query(
                f"MATCH (k:K) RETURN {key} AS g, count(*) AS c ORDER BY c, g").result_set
            oracle = self.graph.query(
                f"MATCH (k:K) WITH {key} AS g RETURN g, count(*) AS c ORDER BY c, g").result_set
            assert direct == oracle

        # Two keys, one of each kind, and an aggregate input that is itself a
        # computed column: the paths compose or they do not.
        direct = self.graph.query(
            "MATCH (k:K) RETURN k.i % 3 AS a, k.s AS b, sum(k.i * 2) AS t ORDER BY a, b").result_set
        oracle = self.graph.query(
            "MATCH (k:K) WITH k, k.i % 3 AS a RETURN a, k.s AS b, sum(k.i * 2) AS t ORDER BY a, b").result_set
        assert direct == oracle

    def test_computed_group_key_keeps_integers_exact(self):
        # The bulk key extractor deliberately avoids the column classifier's
        # float lane, because promoting a mixed int/float column would round
        # 9007199254740993 to 9007199254740992 and merge two distinct groups
        # into one. The computed-key path has to hold that line too: the float
        # in this graph is what makes the column mixed.
        self.graph.delete()
        self.graph.query(
            "CREATE (:P {v: 9007199254740993}), (:P {v: 9007199254740992}), (:P {v: 1.5})")

        expected = [[1.5, 1], [9007199254740992, 1], [9007199254740993, 1]]
        assert self.graph.query(
                "MATCH (p:P) RETURN p.v + 0 AS k, count(*) ORDER BY k").result_set == expected
        # And the two big keys are still integers, not floats that happen to
        # print without a fraction.
        types = self.graph.query(
            "MATCH (p:P) RETURN p.v + 0 AS k, count(*) ORDER BY k").result_set
        assert [type(r[0]) for r in types] == [float, int, int]

    def test_distinct_over_a_computed_argument(self):
        # `DISTINCT <expr>` used to be restricted to a bare variable or
        # property; anything else fell back. Deduplication happens per value
        # after the column is built, so the shape of the expression that built
        # it cannot matter — these check that it does not.
        self.graph.delete()
        self.graph.query("UNWIND range(0, 99) AS i CREATE (:D {i: i})")

        assert self.graph.query("MATCH (d:D) RETURN count(DISTINCT d.i % 10)").result_set == [[10]]
        assert self.graph.query("MATCH (d:D) RETURN size(collect(DISTINCT d.i % 4))").result_set == [[4]]
        assert self.graph.query("MATCH (d:D) RETURN sum(DISTINCT d.i % 3)").result_set == [[3]]
        # Grouped, so the dedup state is per group and not shared across them.
        direct = self.graph.query(
            "MATCH (d:D) RETURN d.i % 2 AS g, count(DISTINCT d.i % 10) AS c ORDER BY g").result_set
        assert direct == [[0, 5], [1, 5]]
        # Null never accumulates, distinct or not.
        assert self.graph.query("MATCH (d:D) RETURN count(DISTINCT d.missing)").result_set == [[0]]

    def test_multi_argument_aggregation_validates_its_constant(self):
        # `percentileDisc(x, 0.5)` is the multi-argument shape. Bringing it onto
        # the columnar path meant carrying the trailing constant through the
        # accumulate loop, and that loop checked argument *types* but not their
        # *domain* — so an out-of-range percentile reached a kernel that indexes
        # by it and crashed the server. These are the cases that crashed.
        self.graph.delete()
        self.graph.query("UNWIND range(1, 5) AS i CREATE (:Q {v: i})")

        assert self.graph.query("MATCH (q:Q) RETURN percentileDisc(q.v, 0.5)").result_set == [[3]]
        assert self.graph.query("MATCH (q:Q) RETURN percentileCont(q.v, 0.25)").result_set == [[2]]
        # A computed first argument, and a grouped form.
        assert self.graph.query("MATCH (q:Q) RETURN percentileDisc(q.v * 2, 0.5)").result_set == [[6]]
        direct = self.graph.query(
            "MATCH (q:Q) RETURN q.v % 2 AS g, percentileDisc(q.v, 1.0) AS p ORDER BY g").result_set
        assert direct == [[0, 4], [1, 5]]

        for bad, msg in [("1.2", "must be a number in the range 0.0 to 1.0"),
                         ("-0.5", "must be a number in the range 0.0 to 1.0"),
                         ("null", "Type mismatch")]:
            try:
                self.graph.query(f"MATCH (q:Q) RETURN percentileDisc(q.v, {bad})")
                assert False
            except Exception as e:
                assert msg in str(e)
        # The server is still there — the point of the domain check.
        assert self.graph.query("MATCH (q:Q) RETURN count(*)").result_set == [[5]]

    def test_row_dependent_percentile_uses_first_row(self):
        # A percentile argument that changes per row used the last row's value;
        # C uses the first row's (#2980).
        self.get_res_and_assertEquals(
            "UNWIND range(1, 10) AS x RETURN percentileDisc(x, x / 10.0), percentileCont(x, 1.0 - x / 10.0)",
            [[1, 9.1]])
        self.get_res_and_assertEquals(
            "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, percentileDisc(x, x / 10.0) ORDER BY k",
            [[0, 2], [1, 1]])

    def test_list_literal_of_aggregates(self):
        # An aggregate that is an element of a list literal used to end the
        # whole expression's evaluation, so the list collapsed to that one
        # aggregate's value (#2945).
        self.get_res_and_assertEquals(
            "UNWIND [1, 2] AS x RETURN [min(x), max(x)], [count(x), 5]",
            [[[1, 2], [2, 5]]])
        self.get_res_and_assertEquals(
            "UNWIND [1, 2] AS x RETURN size([count(x)])", [[1]])
        self.get_res_and_assertEquals(
            "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, [count(x), sum(x)] AS l ORDER BY k",
            [[0, [1, 2]], [1, [2, 4]]])

    def test_nan_grouping_and_min_max(self):
        # Issue #2913: grouping compared keys with `=`, under which NaN is not
        # equal to itself, so every NaN opened its own group; and min/max let
        # a NaN displace the current best and then be displaced by the next
        # value (`min` over [1.0, NaN, 3.0] was 3.0). C groups all NaNs
        # together, and its min/max skip a comparison against NaN.
        g = self.db.select_graph("agg_nan")

        def kind(v):
            if isinstance(v, float) and math.isnan(v):
                return 'nan'
            if isinstance(v, list):
                return 'list'
            if isinstance(v, dict):
                return 'map'
            return v

        try:
            res = g.query("""UNWIND [0.0/0.0, 1.0, 0.0/0.0, -(0.0/0.0), [0.0/0.0],
                                     [0.0/0.0], {a: 0.0/0.0}, {a: 0.0/0.0}, 1] AS x
                             RETURN x, count(*)""").result_set
            assert sorted((str(kind(r[0])), r[1]) for r in res) == [('1.0', 2), ('list', 2), ('map', 2), ('nan', 3)]

            g.query("UNWIND [1.0, 0.0/0.0, 3.0, 0.0/0.0] AS v CREATE (:N {v: v})")
            # property key (bulk path) and a computed key
            for key in ["n.v", "n.v + 0"]:
                res = g.query(f"MATCH (n:N) RETURN {key} AS k, count(*)").result_set
                assert sorted((str(kind(r[0])), r[1]) for r in res) == [('1.0', 1), ('3.0', 1), ('nan', 2)]

            # bulk property input, computed input, and a grouped aggregation
            for q in ["MATCH (n:N) RETURN min(n.v), max(n.v)",
                      "MATCH (n:N) RETURN min(n.v + 0), max(n.v + 0)",
                      "UNWIND [1.0, 0.0/0.0, 3.0] AS x RETURN min(x), max(x)",
                      "UNWIND [1.0, 3.0, 0.0/0.0] AS x RETURN min(x), max(x)",
                      "UNWIND [1.0, 0.0/0.0, 3.0] AS x RETURN 1 AS k, min(x), max(x)"]:
                row = g.query(q).result_set[0]
                assert row[-2:] == [1.0, 3.0]

            # Vector and point keys: C groups every NaN component together but
            # keeps -0.0 and 0.0 apart (unlike Float keys, where they merge).
            for q, expected in [
                ("UNWIND [vecf32([0.0/0.0]), vecf32([-(0.0/0.0)])] AS v RETURN v, count(*)", [2]),
                ("UNWIND [vecf32([0.0]), vecf32([-0.0])] AS v RETURN v, count(*)", [1, 1]),
                ("UNWIND [point({latitude: 0.0, longitude: 0.0}), point({latitude: -0.0, longitude: 0.0})] AS p RETURN p, count(*)", [1, 1]),
                ("UNWIND [0.0, -0.0] AS x RETURN x, count(*)", [2]),
            ]:
                res = g.query(q).result_set
                assert sorted(r[1] for r in res) == expected, q
        finally:
            g.delete()

    def test_distinct_state_is_per_group(self):
        # Each group's DISTINCT seen-set was keyed by a 64-bit hash of the
        # group's key row, so two groups whose keys collide shared one set
        # and the second group skipped values seen by the first (#2969).
        # The two keys below collide under that hash.
        q = """UNWIND [[[0, 0], 1], [[1, -1452335207727870361], 1]] AS p
               WITH p[0] AS k, p[1] AS v
               RETURN k, count(*), count(DISTINCT v), collect(DISTINCT v) ORDER BY k"""
        self.get_res_and_assertEquals(q, [[[0, 0], 1, 1, [1]],
                                          [[1, -1452335207727870361], 1, 1, [1]]])
        # the same through the per-row aggregation path
        q = """UNWIND [[[0, 0], 1], [[1, -1452335207727870361], 1]] AS p
               WITH p[0] AS k, p[1] AS v
               RETURN k, {c: count(DISTINCT v)}.c ORDER BY k"""
        self.get_res_and_assertEquals(q, [[[0, 0], 1], [[1, -1452335207727870361], 1]])

    def test_null_key_sharing_an_accumulator_slot(self):
        # The binder may give an aggregate's accumulator the slot id of a
        # grouping key. Unbinding the accumulator after the key was written
        # left the key unbound, and a null key then dropped out of the batch,
        # so the reply hit an unwrap on None and the server exited (#3150).
        g = self.db.select_graph("agg_null_key")
        try:
            g.query("""CREATE (:Invitation {id: 'inv1', email: 'm@x.org', created_at: 1}),
                              (:K:Node {id: 'k', tier: 1})-[:P {w: 1}]->(:D:Node {id: 'd'})""")
            for q, expected in [
                ("RETURN null AS x, count(1) AS n", [[None, 1]]),
                ("RETURN null AS x, collect(1) AS c", [[None, [1]]]),
                ("MATCH (n:D) RETURN n.id AS k, n.missing AS x, count(n) AS c", [['d', None, 1]]),
                ("MATCH (n:D) WITH n, 1 AS hops RETURN n.id AS id, min(hops), n.tier AS tier",
                 [['d', 1, None]]),
                ("""MATCH (inv:Invitation {id: 'inv1'})
                    OPTIONAL MATCH (u:User) WHERE u.email = inv.email
                    OPTIONAL MATCH (newer:Invitation)
                        WHERE newer.email = inv.email AND newer.created_at > inv.created_at
                    RETURN inv.id, u IS NOT NULL, u.a, u.b, collect(newer)""",
                 [['inv1', False, None, None, []]]),
                # keys must not be overwritten by one another either
                ("WITH 1 AS a, 2 AS b RETURN b AS x, a AS y, count(*)", [[2, 1, 1]]),
            ]:
                res = g.query(q).result_set
                assert res == expected, q
        finally:
            g.delete()

    # Aggregations (collect, count, sum, min, max, stdev, avg, percentiles) and how
    # a projection groups, checked against Python's own arithmetic. Every query goes
    # through checked_query.query, which also runs it on GRAPH.RO_QUERY and
    # GRAPH.RECORD; each test starts from an empty graph.
    @given(
        st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_collect(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN collect(x)", params={"a": a})
        assert_result_set_equal_no_order(res, [[[x for x in a if x is not None]]])

        res = query(
            self.checked_graph, "UNWIND $a AS x WITH collect(x) AS xs UNWIND xs AS y RETURN collect(y)",
            params={"a": a},
        )
        assert_result_set_equal_no_order(res, [[[x for x in a if x is not None]]])


    @given(
        st.lists(
            st.none()
            | st.booleans()
            | st.integers(-10, 10)
            | text_st
            | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
        )
    )
    def test_count(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN count(x)", params={"a": a})
        assert_result_set_equal_no_order(res, [[len([x for x in a if x is not None])]])


    @given(st.lists(st.none() | st.integers(-10, 10)))
    def test_sum(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN sum(x)", params={"a": a})
        assert_result_set_equal_no_order(res, [[sum(x for x in a if x is not None)]])

        res = query(self.checked_graph, "UNWIND $a AS x RETURN sum(distinct x)", params={"a": a})
        assert_result_set_equal_no_order(res, [[sum(set(x for x in a if x is not None))]])


    @given(st.lists(st.none() | st.integers(-10, 10)))
    def test_min(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN min(x)", params={"a": a})
        if not a or all(x is None for x in a):
            assert res.result_set == [[None]]
        else:
            assert res.result_set == [[min(x for x in a if x is not None)]]


    @given(st.lists(st.none() | st.integers(-10, 10)))
    def test_max(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN max(x)", params={"a": a})
        if not a or all(x is None for x in a):
            assert res.result_set == [[None]]
        else:
            assert res.result_set == [[max(x for x in a if x is not None)]]


    @given(st.lists(st.none() | st.integers(-10, 10)))
    def test_stdev(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN stdev(x)", params={"a": a})
        valid_values = [x for x in a if x is not None]
        if len(valid_values) < 2:
            assert res.result_set == [[0.0]]
        else:
            mean = sum(valid_values) / len(valid_values)
            variance = sum((x - mean) ** 2 for x in valid_values) / (len(valid_values) - 1)
            assert_float_equal(res.result_set[0][0], math.sqrt(variance))


    @given(st.lists(st.none() | st.integers(-10, 10)))
    def test_stdevp(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN stdevp(x)", params={"a": a})
        valid_values = [x for x in a if x is not None]
        if len(valid_values) < 2:
            assert res.result_set == [[0.0]]
        else:
            mean = sum(valid_values) / len(valid_values)
            variance = sum((x - mean) ** 2 for x in valid_values) / len(valid_values)
            assert_float_equal(res.result_set[0][0], math.sqrt(variance))


    def test_aggregation(self):
        res = query(self.checked_graph, "UNWIND range(1, 10) AS x RETURN sum(x / 10.0)")
        assert_result_set_equal_no_order(res, [[5.5]])

        res = query(
            self.checked_graph, "UNWIND range(1, 11) AS x RETURN x % 2, count(x)", compare_results=False
        )
        assert_result_set_equal_no_order(res, [[1, 6], [0, 5]])

        res = query(self.checked_graph, "UNWIND range(1, 100) AS x RETURN min(x), max(x)")
        assert_result_set_equal_no_order(res, [[1, 100]])

        res = query(self.checked_graph, "UNWIND range(1, 100) AS x RETURN {min: min(x), max: max(x)}")
        assert_result_set_equal_no_order(res, [[{"min": 1, "max": 100}]])

        res = query(self.checked_graph, "UNWIND range(0,-1) AS a RETURN count(a), 1 + sum(a)")
        assert res.result_set == [[0, 1]]

        res = query(
            self.checked_graph, "UNWIND [1, 2, 3, 1, 2, 3] AS x RETURN x % 2 = 0, sum(x), sum(distinct x)",
            compare_results=False,
        )
        assert_result_set_equal_no_order(res, [[False, 8, 4], [True, 4, 2]])

        res = query(
            self.checked_graph, "UNWIND [1, 2, 3, 1, 2, 3] AS x RETURN sum(x), sum(distinct x)",
            compare_results=False,
        )
        assert_result_set_equal_no_order(res, [[12, 6]])

        res = query(
            self.checked_graph, "UNWIND [[1, 1], [1, 2], [1, 3], [1, 1], [2, 1], [2, 2], [2, 3], [2, 1]] AS x RETURN x[0], sum(x[1]), sum(distinct x[1])",
            compare_results=False,
        )
        assert_result_set_equal_no_order(res, [[1, 7.0, 6.0], [2, 7.0, 6.0]])


    def test_aggregate_binds_only_the_new_scope(self):
        # The binder numbers each scope from zero and a row is keyed by slot id
        # alone, so what an Aggregate emits (or evaluates against) must hold only
        # the ids of the scope it opens. Slots from the scope before it used to
        # leak into the new one.

        # An aggregation's output overwrote a later aggregation's accumulator once
        # the grouping keys outnumbered the variables bound before the projection:
        # the sum came back as the count and avg panicked the server (#3375).
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x), sum(x), min(x), max(x)"
        )
        assert res.result_set == [["a", "b", 3, 6, 1, 3]]
        res = query(self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x), avg(x)")
        assert res.result_set == [["a", "b", 3, 2.0]]
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x) + 0, sum(x) + 0"
        )
        assert res.result_set == [["a", "b", 3, 6]]

        # A grouping key must not be read as the old-scope variable sharing its
        # slot id (#3571): `p.name` in the item is read from `p`, not from the key
        # `p.name` at that id. It is an implicit grouping key, so the item is
        # `p.name` + the count of its group, a string concatenation. (C leaves
        # `p` unbound and returns null.)
        query(self.checked_graph, "CREATE (:Person {name: 'Tom'})-[:loves]->(:Person {name: 'Judy'})", write=True)
        res = query(self.checked_graph, "MATCH (p) RETURN p.name, p.name + COUNT(p)", compare_results=False)
        assert_result_set_equal_no_order(res, [["Tom", "Tom1"], ["Judy", "Judy1"]])

        # Implicit grouping keys are hidden: two groups can project the same row,
        # so DISTINCT (RETURN and WITH) must still remove the duplicates.
        res = query(
            self.checked_graph, "UNWIND [1, 2] AS x RETURN DISTINCT count(*) > x AS b", compare_results=False
        )
        assert res.result_set == [[False]]
        res = query(
            self.checked_graph, "UNWIND [1, 2] AS x WITH DISTINCT count(*) > x AS b RETURN b",
            compare_results=False,
        )
        assert res.result_set == [[False]]
        res = query(self.checked_graph, "UNWIND [1, 2] AS x RETURN DISTINCT count(*) AS c")
        assert res.result_set == [[2]]

        # A MATCH after a WITH that aggregates must not see the old scope's slots
        # as bound: `b` shared the slot id of the old `m`, so the traversal was
        # taken as an expand-into of a bound pair and found nothing (#3333, #3372).
        query(
            self.checked_graph, "CREATE (:V {id: 1})-[:R]->(:V {id: 2})-[:R]->(:V {id: 3})-[:R]->(:V {id: 4})",
            write=True,
        )
        res = query(
            self.checked_graph, "MATCH (a:V {id: 1})-[:R]->(x:V)-[:R]->(m:V) WITH m, count(*) AS c1 "
            "MATCH (m)-[r:R]->(b:V {id: 4}) RETURN m.id AS mid, c1, b.id AS bid"
        )
        assert res.result_set == [[3, 1, 4]]


    def test_aggregation_item_implicit_grouping_keys(self):
        # In an item that mixes an aggregate with other terms, each maximal
        # aggregate-free subexpression that reads a variable is a grouping key
        # (openCypher), and its variables are bound when the item is computed.
        # (C leaves those variables unbound and returns null.)
        # A variable from the outer scope inside CALL {}:
        res = query(
            self.checked_graph, "WITH 10 AS x CALL { WITH x UNWIND [1, 2] AS y RETURN y, x + sum(y) AS z } "
            "RETURN y, z ORDER BY y"
        )
        assert res.result_set == [[1, 11], [2, 12]]
        # The implicit key splits groups the explicit key would merge:
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, x + count(*) AS v ORDER BY k, v"
        )
        assert res.result_set == [[0, 3], [1, 2], [1, 4]]
        # With no explicit key at all, and inside a map literal:
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN x % 2 + sum(x) AS v ORDER BY v"
        )
        assert res.result_set == [[2], [5]]
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN {s: sum(x), k: x % 2} AS m ORDER BY m.k"
        )
        assert res.result_set == [[{"s": 2, "k": 0}], [{"s": 4, "k": 1}]]
        # A variable that a list comprehension or quantifier binds is not a key;
        # an outer variable beside it is.
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x WITH x, 10 AS y RETURN [v IN collect(x) | v + y] AS l"
        )
        assert res.result_set == [[[11, 12, 13]]]
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, all(ok IN collect(x > 0) WHERE ok) AS a "
            "ORDER BY k"
        )
        assert res.result_set == [[0, True], [1, True]]
        # An implicit key is a key: an empty input has no group and no row, while
        # a constant term leaves the aggregation keyless (one row).
        res = query(self.checked_graph, "UNWIND [] AS x RETURN x + count(*)")
        assert res.result_set == []
        res = query(self.checked_graph, "UNWIND [] AS x RETURN 1 + count(*)")
        assert res.result_set == [[1]]
        # A term that reads only its own comprehension variable is a constant too.
        res = query(self.checked_graph, "UNWIND [] AS x RETURN size([v IN [1] | v]) + count(*) AS n")
        assert res.result_set == [[1]]
        # Writes before the aggregation are committed before any group forms, so
        # a group's implicit key and its item read the same property value.
        query(self.checked_graph, "CREATE (:IK {v: 1}), (:IK {v: 1}), (:IK {v: 2})", write=True)
        res = query(
            self.checked_graph, "MATCH (n:IK) SET n.v = n.v * 10 WITH n.v + count(*) AS c RETURN c ORDER BY c",
            write=True,
        )
        assert res.result_set == [[12], [21]]


    def test_aggregation_item_implicit_key_value_is_the_grouped_value(self):
        # A group reports the value its implicit key grouped by. A volatile key
        # used to be drawn again when the item was computed, so both groups could
        # report the same first element and a count could sit beside the wrong key.
        res = query(
            self.checked_graph, "UNWIND range(1, 1000) AS x "
            "RETURN [toInteger(rand() * 2) + 0 * x, count(*)] AS r",
            compare_results=False,
        )
        assert sorted(row[0][0] for row in res.result_set) == [0, 1]
        assert sum(row[0][1] for row in res.result_set) == 1000


    def test_aggregation_item_implicit_key_under_case_is_lazy(self):
        # CASE takes only the branch that holds, so an implicit key in a branch
        # that is not taken cannot fail the query.
        res = query(
            self.checked_graph, "UNWIND [0] AS x "
            "RETURN CASE WHEN x = 0 THEN 1 WHEN false THEN 1 / x ELSE count(*) END AS v"
        )
        assert res.result_set == [[1]]
        res = query(
            self.checked_graph, "UNWIND [1] AS x "
            "RETURN CASE WHEN count(*) > 0 THEN count(*) ELSE x.foo END AS v"
        )
        assert res.result_set == [[1]]
        # The branch is still evaluated, and still raises, when it is taken.
        query_exception(
            self.checked_graph, "UNWIND [1] AS x "
            "RETURN CASE WHEN count(*) < 0 THEN count(*) ELSE x.foo END AS v",
            "Type mismatch",
        )
        # A key under a CASE still groups.
        res = query(
            self.checked_graph, "UNWIND [1, 2, 3] AS x "
            "RETURN CASE WHEN count(*) > 0 THEN x + count(*) ELSE 0 END AS v ORDER BY v"
        )
        assert res.result_set == [[2], [3], [4]]


    def test_aggregation_item_implicit_key_under_and_or_and_comprehension_is_lazy(self):
        # AND / OR skip their later operand, a map projection its entries when its
        # base is null, and a comprehension body does not run on an empty list, so
        # a key there cannot fail the query when it is skipped.
        res = query(self.checked_graph, "UNWIND [1] AS x RETURN count(*) > 0 OR x.foo AS v")
        assert res.result_set == [[True]]
        res = query(self.checked_graph, "UNWIND [1] AS x RETURN count(*) < 0 AND x.foo AS v")
        assert res.result_set == [[False]]
        res = query(self.checked_graph, "UNWIND [1] AS x RETURN [v IN [] | x.foo] + [count(*)] AS v")
        assert res.result_set == [[[1]]]
        res = query(
            self.checked_graph, "UNWIND [1] AS x RETURN (count(*) > 0 AND null) XOR x.foo AS v",
            compare_results=False,
        )
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "UNWIND [1] AS x WITH null AS m, x RETURN m{v: x.foo, c: count(*)} AS v")
        assert res.result_set == [[None]]
        res = query(
            self.checked_graph, "UNWIND [1, 2] AS x WITH {a: 1} AS m, x RETURN m{v: x, c: count(*)} AS v",
            compare_results=False,
        )
        assert sorted(res.result_set, key=lambda r: r[0]["v"]) == [
            [{"v": 1, "c": 1}],
            [{"v": 2, "c": 1}],
        ]


    def test_aggregation_item_guarded_volatile_key_reports_its_grouped_value(self):
        # A guarded key keeps the value it grouped by, as an unguarded one does:
        # re-drawing rand() at finalize could give two groups the same key.
        for _ in range(5):
            res = query(
                self.checked_graph, "UNWIND range(1, 1000) AS x RETURN "
                "[CASE WHEN count(*) > 0 THEN toInteger(rand() * 2) + 0 * x ELSE 0 END, "
                "count(*)] AS r",
                compare_results=False,
            )
            rows = [r[0] for r in res.result_set]
            assert sorted(row[0] for row in rows) == [0, 1]
            assert sum(row[1] for row in rows) == 1000


    def test_aggregation_item_guarded_key_error_does_not_join_a_null_group(self):
        # A row whose guarded key failed and one whose key is null group apart, so
        # the taken branch raises whichever row comes first.
        for xs in ("[null, 1]", "[1, null]"):
            query_exception(
                self.checked_graph, f"UNWIND {xs} AS x "
                "RETURN CASE WHEN count(*) > 0 THEN x.foo ELSE 0 END AS v",
                "Type mismatch",
            )


    def test_aggregation_slot_does_not_reuse_a_comprehension_variable(self):
        # A key's slot must not take the id a comprehension variable binds while
        # the item is evaluated, even when the body never reads that variable.
        res = query(
            self.checked_graph, "UNWIND [10, 20] AS x "
            "RETURN [x + 1, [w IN [1, 2] | 0], x + 2, count(*)] AS r",
            compare_results=False,
        )
        assert sorted(res.result_set) == [[[11, [0, 0], 12, 1]], [[21, [0, 0], 22, 1]]]


    def test_pipelined_match_after_aggregating_with(self):
        # #3372: a path split by an aggregating WITH, joined on the middle node.
        query(
            self.checked_graph, "CREATE (v1:W {id: 1}), (v2:W {id: 2}), (v3:W {id: 3}), (v4:W {id: 4}), "
            "(v5:W {id: 5}), (v6:W {id: 6}), (v7:W {id: 7}), "
            "(v1)-[:E]->(v2), (v2)-[:E]->(v3), (v1)-[:E]->(v6), (v6)-[:E]->(v3), "
            "(v3)-[:E]->(v4), (v4)-[:E]->(v5), (v3)-[:E]->(v7), (v7)-[:E]->(v5)",
            write=True,
        )
        res = query(
            self.checked_graph, "MATCH (a:W)-[:E]->(b:W)-[:E]->(c:W) WITH c, count(*) AS in2 "
            "MATCH (c)-[:E]->(d:W)-[:E]->(e:W) WITH c, in2, count(*) AS out2 "
            "RETURN sum(in2 * out2) AS s"
        )
        full = query(
            self.checked_graph, "MATCH (a:W)-[:E]->(b:W)-[:E]->(c:W)-[:E]->(d:W)-[:E]->(e:W) RETURN count(*)"
        )
        assert res.result_set == full.result_set == [[4]]


    def test_merge_after_two_aggregations(self):
        # #3368 / #3369: slots of an earlier aggregation's scope must not leak into
        # a later MERGE or UNWIND.
        res = query(
            self.checked_graph, "UNWIND [{id:'a1'}] AS r0 MERGE (a:A {id: r0.id}) WITH count(*) AS c0 "
            "UNWIND [{id:'b1'}] AS r1 MERGE (b:B {id: r1.id}) WITH b, r1 "
            "WITH count(*) AS c1 UNWIND [{id:'c1'}] AS r2 MERGE (c:C {id: r2.id}) "
            "RETURN labels(c), c.id",
            write=True,
        )
        assert res.result_set == [[["C"], "c1"]]
        res = query(self.checked_graph, "MATCH (n) RETURN labels(n), n.id", compare_results=False)
        assert_result_set_equal_no_order(res, [[["A"], "a1"], [["B"], "b1"], [["C"], "c1"]])

        self.checked_graph.delete()
        res = query(
            self.checked_graph, "UNWIND [{id:'a1'}] AS r0 MERGE (a:A {id: r0.id}) WITH count(*) AS c0 "
            "UNWIND [{id:'b1'}] AS r1 MERGE (b:B {id: r1.id}) WITH c0, count(*) AS c1 "
            "UNWIND [{id:'c1'}] AS r2 MERGE (c:C {id: r2.id}) "
            "WITH c0, c1, collect(c.id) AS ids UNWIND ids AS id RETURN id",
            write=True,
        )
        assert res.result_set == [["c1"]]


    @given(st.lists(st.integers(-10, 10)))
    def test_avg_integers(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": a})
        if not a:
            assert res.result_set == [[None]]
        else:
            expected_avg = sum(a) / len(a)
            assert_float_equal(res.result_set[0][0], expected_avg)

        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
        if not a:
            assert res.result_set == [[None]]
        else:
            a = list(set(a))
            expected_avg = sum(a) / len(a)
            assert_float_equal(res.result_set[0][0], expected_avg)


    @given(
        st.lists(
            st.floats(
                min_value=-10.0,
                max_value=10.0,
                allow_nan=False,
                allow_infinity=False,
                allow_subnormal=False,
            )
        )
    )
    def test_avg_floats(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": a})
        if not a:
            assert res.result_set == [[None]]
        else:
            expected_avg = sum(a) / len(a)
            assert_float_equal(res.result_set[0][0], expected_avg)

        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
        if not a:
            assert res.result_set == [[None]]
        else:
            a = list(set(a))
            expected_avg = sum(a) / len(a)
            assert_float_equal(res.result_set[0][0], expected_avg)


    @given(
        st.lists(
            st.none()
            | st.integers(-10, 10)
            | st.floats(
                min_value=-10.0,
                max_value=10.0,
                allow_nan=False,
                allow_infinity=False,
                allow_subnormal=False,
            )
        )
    )
    def test_avg_mixed(self, a):
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": a})
        if not any(True for x in a if x is not None):
            assert res.result_set == [[None]]
        else:
            valid_values = [x for x in a if x is not None]
            expected_avg = sum(valid_values) / len(valid_values)
            assert_float_equal(res.result_set[0][0], expected_avg)

        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
        if not any(True for x in a if x is not None):
            assert res.result_set == [[None]]
        else:
            valid_values = list(set(x for x in a if x is not None))
            expected_avg = sum(valid_values) / len(valid_values)
            assert_float_equal(res.result_set[0][0], expected_avg)


    def test_avg_overflow(self):
        # Test with very large values that might cause overflow
        large_values = [1e308, 1e308, 1e308]
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": large_values})
        assert res.result_set[0][0] == 1e308

        # Test with very large values with different signs
        mixed_large_values = [1e308, -1e308, 1e308]
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": mixed_large_values})
        expected = 1e308 / 3
        assert abs(res.result_set[0][0] - expected) < 1e-10 * expected

        # Test with values close to max float
        max_float = sys.float_info.max / 10  # Using a smaller value to avoid overflow
        near_max_values = [max_float, max_float / 2, max_float / 4]
        res = query(self.checked_graph, "UNWIND $a AS x RETURN avg(x)", params={"a": near_max_values})
        expected = sum(near_max_values) / len(near_max_values)
        assert abs(res.result_set[0][0] - expected) < expected * 1e-10


    def test_avg_nan(self):
        # Test with NaN values
        res = query(self.checked_graph, "UNWIND [0.0/0.0, 1, 2] AS x RETURN avg(x)")
        assert math.isnan(res.result_set[0][0])


    def test_avg_inf(self):
        # Test with positive infinity
        res = query(self.checked_graph, "UNWIND [1, 2, 1.0/0] AS x RETURN avg(x)")
        assert res.result_set[0][0] == float("inf")

        # Test with negative infinity
        res = query(self.checked_graph, "UNWIND [-1, -2, -1/0.0] AS x RETURN avg(x)")
        assert res.result_set[0][0] == float("-inf")

        # Test with mixed infinities
        res = query(self.checked_graph, "UNWIND [1, 2, -1/0.0, 1/0.0] AS x RETURN avg(x)")
        assert math.isnan(res.result_set[0][0])


    @given(
        st.lists(
            st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False)
        ),
        st.integers(0, 1) | st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False),
    )
    def test_percentile_disc(self, values, percentile):
        sorted_values = sorted([x for x in values if x is not None])

        index = math.ceil(percentile * len(sorted_values)) - 1
        index = max(0, min(index, len(sorted_values) - 1))  # Ensure index is in bounds
        expected = sorted_values[index] if len(sorted_values) > 0 else None

        res = query(
            self.checked_graph, "UNWIND $values AS x RETURN percentileDisc(x, $p) AS result",
            params={"values": values, "p": percentile},
        )
        if expected is None:
            assert res.result_set == [[None]]
        else:
            assert_float_equal(res.result_set[0][0], float(expected))


    def test_percentile_extra(self):
        # Test with NULL percentile
        q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, null) AS result"
        query_exception(self.checked_graph, q, "Type mismatch: expected Integer or Float but was Null")


    def test_percentile_disc_edge_cases(self):
        # Test with percentile < 0
        q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, -0.5) AS result"
        query_exception(
            self.checked_graph, q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
        )

        # Test with percentile > 1
        q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, 1.2) AS result"
        query_exception(
            self.checked_graph, q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
        )


    @given(
        st.lists(
            st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False)
        ),
        st.integers(0, 1) | st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False),
    )
    def test_percentile_cont(self, values, percentile):
        sorted_values = sorted([x for x in values if x is not None])

        if len(sorted_values) == 0:
            expected = None
        elif percentile == 1.0 or len(sorted_values) == 1:
            expected = float(sorted_values[-1])
        else:
            float_idx = (len(sorted_values) - 1) * percentile
            int_idx = int(float_idx)
            fraction = float_idx - int_idx

            if fraction == 0.0:
                expected = float(sorted_values[int_idx])
            else:
                lhs = sorted_values[int_idx] * (1.0 - fraction)
                rhs = sorted_values[int_idx + 1] * fraction
                expected = lhs + rhs

        res = query(
            self.checked_graph, "UNWIND $values AS x RETURN percentileCont(x, $p) AS result",
            params={"values": values, "p": percentile},
        )
        if expected is None:
            assert res.result_set == [[None]]
        else:
            assert_float_equal(res.result_set[0][0], expected)


    def test_percentile_cont_edge_cases(self):
        # Test with percentile < 0
        q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileCont(x, -0.5) AS result"
        query_exception(
            self.checked_graph, q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
        )

        # Test with percentile > 1
        q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileCont(x, 1.2) AS result"
        query_exception(
            self.checked_graph, q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
        )
