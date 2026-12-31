import pytest
from cmath import isinf, isnan
from common import *
import json
import math
from decimal import Decimal
from typing import Counter, Optional
from enum import IntFlag
from itertools import product
from random import choice
import string
from hypothesis import given, strategies as st


people = ["Roi", "Alon", "Ailon", "Boaz"]

class CustomNumber:
    def __init__(self, value):
        self.value = value

    def __add__(self, other):
        return CustomNumber(self.value + other.value)

    def __sub__(self, other):
        return CustomNumber(self.value - other.value)

    def __mul__(self, other):
        return CustomNumber(self.value * other.value)

    def __truediv__(self, other):
        if isinstance(self.value, int) and isinstance(other.value, int):
            return CustomNumber(self.value // other.value)
        return CustomNumber(self.value / other.value)

    def __mod__(self, other):
        return CustomNumber(self.value % other.value)


def shannon_entropy(data):
    n = len(data)
    counts = Counter(data)
    probabilities = [count / n for count in counts.values()]

    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def round_away_from_zero(num):
    if num > 0:
        return math.floor(num + 0.5)
    else:
        return math.ceil(num - 0.5)


def signum(x):
    return (x > 0) - (x < 0)


class Type(IntFlag):
    NULL = 1
    BOOL = 2
    INT = 4
    FLOAT = 8
    STRING = 16
    LIST = 32
    MAP = 64
    NODE = 128
    RELATIONSHIP = 256
    PATH = 512


all_types = [
    Type.NULL,
    Type.BOOL,
    Type.INT,
    Type.FLOAT,
    Type.STRING,
    Type.LIST
]


# Nesting cap for random LIST values. Without one the recursion has no bound,
# and the old `str([...])` form re-quoted every nested level, doubling its
# backslashes each time: a rare deep draw built a multi-GB query string and the
# CI runner OOM-killed pytest partway through this file.
MAX_LIST_DEPTH = 3


def random_value(type, depth=0):
    if type == Type.NULL:
        return "null"
    elif type == Type.BOOL:
        return choice(["true", "false"])
    elif type == Type.INT:
        return str(choice(range(-1000, 1000)))
    elif type == Type.FLOAT:
        return str(choice(list(map(lambda x: x / 10, range(-1000, 1000)))))
    elif type == Type.STRING:
        return f"\"{''.join(choice(string.ascii_letters + string.digits) for _ in range(choice(range(0, 100))))}\""
    elif type == Type.LIST:
        element_types = all_types if depth < MAX_LIST_DEPTH else [t for t in all_types if t != Type.LIST]
        elements = [random_value(choice(element_types), depth + 1) for _ in range(choice(range(0, 10)))]
        return f"[{', '.join(elements)}]"
    elif isinstance(type, Optional):
        return choice([random_value(type.__args__[0], depth), None])
    return None


def is_valid_type(actual_type, expected_type):
    if isinstance(expected_type, Type):
        return actual_type & expected_type
    return actual_type & expected_type.__args__[0]


def validate_function(graph, func, expected_args_type):
    if len(expected_args_type) == 0:
        query = f"RETURN {func}()"
        try:
            graph.query(query)
            assert True
        except Exception as e:
            assert False, f"Function {func} should accept no arguments but raised an error: {e}"
        
        query = f"RETURN {func}(null)"
        try:
            graph.query(query)
            assert False
        except Exception as e:
            assert "Received 1 arguments to function" in str(e), f"Function {func} should not accept null as an argument but raised an error: {e}"

    args_type = []
    for _ in range(len(expected_args_type)):
        args_type.append(all_types)
    for args_type in product(*args_type):
        args = [x for x in [random_value(arg_type) for arg_type in args_type] if x is not None]
        is_unexpected = False
        for (arg_type, expected_type) in zip(args_type, expected_args_type):
            if not is_valid_type(arg_type, expected_type):
                is_unexpected = True
                break
        if not is_unexpected:
            args.append("null")
            query = f"RETURN {func}({', '.join(args)})"
            try:
                graph.query(query)
                assert False
            except Exception as e:
                most = len(expected_args_type)
                assert f"Received {len(args)} arguments to function '{func}', expected at most {most}" in str(e)
            least = len([x for x in expected_args_type if isinstance(x, Type)])
            while len(args) > least:
                args.pop()
            while len(args) > 0:
                args.pop()
                query = f"RETURN {func}({', '.join(args)})"
                try:
                    graph.query(query)
                    assert False
                except Exception as e:
                    least = len([x for x in expected_args_type if isinstance(x, Type)])
                    assert f"Received {len(args)} arguments to function '{func}', expected at least {least}" in str(e)
        else:
            query = f"RETURN {func}({', '.join(args)})"
            try:
                graph.query(query)
                assert False
            except Exception as e:
                assert True


class testFunctionCallsFlow(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph("G")
        cls.populate_graph()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("functions_against_python")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def populate_graph(cls):
        nodes = {}
        # Create entities
        for idx, p in enumerate(people):
            if idx % 2 == 0:
                labels = ["person"]
            else:
                labels = ["person", "student"]
            node = Node(alias=f"n_{idx}", labels=labels, properties={"name": p, "val": idx})
            nodes[node.alias] = node
        nodes_str = [str(n) for n in nodes.values()]

        # Fully connected graph
        edges = []
        for src in nodes:
            for dest in nodes:
                if src != dest:
                    edge = Edge(nodes[src], "know", nodes[dest])
                    edges.append(edge)
                    edge = Edge(nodes[src], "works_with", nodes[dest])
                    edges.append(edge)
        edges_str = [str(e) for e in edges]

        # create graph entities
        cls.graph.query(f"CREATE {','.join(nodes_str + edges_str)}")

        # Duplicate know edges
        query = """MATCH (a)-[:know]->(b) CREATE (a)-[:know]->(b)"""
        cls.graph.query(query)

    def expect_error(self, query, expected_err_msg):
        try:
            self.graph.query(query)
            assert(False)
        except redis.ResponseError as e:
            assert expected_err_msg in str(e)

    def expect_type_error(self, query):
        self.expect_error(query, "Type mismatch")
    
    def get_res_and_assertEquals(self, query, expected_result):
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    # Validate capturing of errors prior to query execution.
    def test01_compile_time_errors(self):
        query = """RETURN toUpper(5)"""
        self.expect_type_error(query)

        query = """RETURN 'a' * 2"""
        self.expect_type_error(query)

        query = """RETURN max(1 + min(2))"""
        self.expect_error(query, "Can't use aggregate functions inside of aggregate functions")

    def test02_boolean_comparisons(self):
        query = """RETURN true = 5"""
        actual_result = self.graph.query(query)
        expected_result = [[False]]
        assert actual_result.result_set == expected_result

        query = """RETURN true <> 'str'"""
        actual_result = self.graph.query(query)
        expected_result = [[True]]
        assert actual_result.result_set == expected_result

        query = """RETURN 'anything' <> NULL"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        query = """RETURN 'anything' = NULL"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        query = """RETURN 10 >= 1.5"""
        actual_result = self.graph.query(query)
        expected_result = [[True]]
        assert actual_result.result_set == expected_result

        query = """RETURN -1 < 1"""
        actual_result = self.graph.query(query)
        expected_result = [[True]]
        assert actual_result.result_set == expected_result

    def test03_boolean_errors(self):
        query = """RETURN 'str' < 5.5"""
        expected_result = [[None]]
        self.get_res_and_assertEquals(query, expected_result)

        query = """RETURN true > 5"""
        self.get_res_and_assertEquals(query, expected_result)

        query = """MATCH (a) RETURN a < 'anything' LIMIT 1"""
        self.get_res_and_assertEquals(query, expected_result)

    def test04_entity_functions(self):
        query = "RETURN ID(5)"
        self.expect_type_error(query)

        query = "MATCH (a) RETURN ID(a) ORDER BY ID(a) LIMIT 3"
        actual_result = self.graph.query(query)
        expected_result = [[0], [1], [2]]
        assert actual_result.result_set == expected_result

        query = "MATCH (a)-[e]->() RETURN ID(e) ORDER BY ID(e) LIMIT 3"
        actual_result = self.graph.query(query)
        expected_result = [[0], [1], [2]]
        assert actual_result.result_set == expected_result

        query = "RETURN EXISTS(null)"
        actual_result = self.graph.query(query)
        expected_result = [[False]]
        assert actual_result.result_set == expected_result

        query = "RETURN EXISTS('anything')"
        actual_result = self.graph.query(query)
        expected_result = [[True]]
        assert actual_result.result_set == expected_result

    def test07_nonmap_errors(self):
        query = """MATCH (a) WITH a.name AS scalar RETURN scalar.name"""
        self.expect_type_error(query)

    def test08_apply_all_function(self):
        query = "MATCH () RETURN COUNT(*)"
        actual_result = self.graph.query(query)
        expected_result = [[4]]
        assert actual_result.result_set == expected_result

        query = "UNWIND [1, 2] AS a RETURN COUNT(*)"
        actual_result = self.graph.query(query)
        expected_result = [[2]]
        assert actual_result.result_set == expected_result

        # COLLECT should associate false and 'false' to different groups.
        query = "UNWIND [false,'false',0,'0'] AS a RETURN a, count(a) order by a"
        actual_result = self.graph.query(query)
        expected_result = [['0', 1], ["false", 1], [False, 1], [0, 1]]
        assert actual_result.result_set == expected_result

    def test09_static_aggregation(self):
        query = "RETURN count(*)"
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

        query = "RETURN max(2)"
        actual_result = self.graph.query(query)
        expected_result = [[2]]
        assert actual_result.result_set == expected_result

        query = "RETURN max([2])"
        actual_result = self.graph.query(query)
        expected_result = [[[2]]]
        assert actual_result.result_set == expected_result

        query = "RETURN min(3)"
        actual_result = self.graph.query(query)
        expected_result = [[3]]
        assert actual_result.result_set == expected_result

        query = "RETURN min([3])"
        actual_result = self.graph.query(query)
        expected_result = [[[3]]]
        assert actual_result.result_set == expected_result

    def test10_modulo_inputs(self):
        # Validate modulo with integer inputs.
        query = "RETURN 5 % 2"
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

        # Validate modulo with a floating-point dividend.
        query = "RETURN 5.5 % 2"
        actual_result = self.graph.query(query)
        expected_result = [[1.5]]
        assert actual_result.result_set == expected_result

        # Validate modulo with a floating-point divisor.
        query = "RETURN 5 % 2.5"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate modulo with both a floating-point dividen and a floating-point divisor.
        query = "RETURN 5.5 % 2.5"
        actual_result = self.graph.query(query)
        expected_result = [[0.5]]
        assert actual_result.result_set == expected_result

        # Validate modulo with negative integer inputs.
        query = "RETURN -5 % -2"
        actual_result = self.graph.query(query)
        expected_result = [[-1]]
        assert actual_result.result_set == expected_result

        # Validate modulo with negative floating-point inputs.
        query = "RETURN -5.5 % -2.5"
        actual_result = self.graph.query(query)
        expected_result = [[-0.5]]
        assert actual_result.result_set == expected_result

        # Validate modulo on edge case -LONG_MIN%-1.
        # https://gcc.gnu.org/bugzilla/show_bug.cgi?id=30484
        query = "RETURN toInteger(1.2289948315394e+19) % -1"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate integer dividend modulo by 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 3 % 0"
        # (error) Division by zero
        query = "RETURN 3 % 0"
        try:
            actual_result = self.graph.query(query)
        except redis.ResponseError as e:
            assert "Division by zero" in str(e)

        # Validate floating-point dividend modulo by 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1.0 % 0"
        # 1) 1) "1.0 % 0"
        # 2) 1) 1) "-nan"
        query = "RETURN 1.0 % 0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate integer dividend modulo by 0.0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1 % 0.0"
        # 1) 1) "1 % 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN 1 % 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate floating-point dividend modulo by 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1.0 % 0.0"
        # 1) 1) "1.0 % 0.0"
        # 2) 1) 1) "-nan"       
        query = "RETURN 1.0 % 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate floating-point 0.0 modulo by floating-point different from 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0.0 % 5.1"
        # 1) 1) "0.0 % 5.1"
        # 2) 1) 1) "0"
        query = "RETURN 0.0 % 5.1"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate floating-point 0.0 modulo by integer different from 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0.0 % 7"
        # 1) 1) "0.0 % 7"
        # 2) 1) 1) "0"
        query = "RETURN 0.0 % 7"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate integer 0 modulo by floating-point different from 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0 % 7.5"
        # 1) 1) "0 % 7.5"
        # 2) 1) 1) "0"
        query = "RETURN 0 % 7.5"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate integer 0 modulo by integer different from 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0 % 7"
        # 1) 1) "0 % 7"
        # 2) 1) 1) (integer) 0
        query = "RETURN 0 % 7"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate floating-point 0.0 modulo by infinite
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0.0 % ( 1 / 0.0 )"
        # 1) 1) "0.0 % ( 1 / 0.0 )"
        # 2) 1) 1) "0"
        query = "RETURN 0.0 % ( 1 / 0.0 )"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate integer 0 modulo by infinite
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0 % ( 1 / 0.0 )"
        # 1) 1) "0 % ( 1 / 0.0 )"
        # 2) 1) 1) "0"
        query = "RETURN 0 % ( 1 / 0.0 )"
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # Validate integer modulo by infinite
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 3 % ( 1 / 0.0 )"
        # 1) 1) "3 % ( 1 / 0.0 )"
        # 2) 1) 1) "3"
        query = "RETURN 3 % ( 1 / 0.0 )"
        actual_result = self.graph.query(query)
        expected_result = [[3]]
        assert actual_result.result_set == expected_result

        # Validate floating-point modulo by infinite
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 2.5 % ( 1 / 0.0 )"
        # 1) 1) "2.5 % ( 1 / 0.0 )"
        # 2) 1) 1) "2.5"
        query = "RETURN 2.5 % ( 1 / 0.0 )"
        actual_result = self.graph.query(query)
        expected_result = [[2.5]]
        assert actual_result.result_set == expected_result

        # Validate infinite modulo by integer 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN ( 1 / 0.0 ) % 7"
        # 1) 1) "( 1 / 0.0 ) % 7"
        # 2) 1) 1) "-nan"
        query = "RETURN ( 1 / 0.0 ) % 7"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate floating-point 0.0 modulo by floating-point 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN  0.0 % 0.0"
        # 1) 1) "0.0 % 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN 0.0 % 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate integer 0 modulo by floating 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN  0 % 0.0"
        # 1) 1) "0 % 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN 0 % 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate floating-point 0.0 modulo by integer 0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN  0.0 % 0"
        # 1) 1) "0 % 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN  0.0 % 0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate integer 0 modulo by 0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN  0 % 0"
        # (error) Division by zero
        query = "RETURN 0 % 0"
        try:
            actual_result = self.graph.query(query)
        except redis.ResponseError as e:
            assert "Division by zero" in str(e)

    # Aggregate functions should handle null inputs appropriately.
    def test11_null_aggregate_function_inputs(self):
        # SUM should sum all non-null inputs.
        query = """UNWIND [1, NULL, 3] AS a RETURN sum(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[4]]
        assert actual_result.result_set == expected_result

        # SUM should return 0 given a fully NULL input.
        query = """WITH NULL AS a RETURN sum(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # COUNT should count all non-null inputs.
        query = """UNWIND [1, NULL, 3] AS a RETURN count(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[2]]
        assert actual_result.result_set == expected_result

        # COUNT should return 0 given a fully NULL input.
        query = """WITH NULL AS a RETURN count(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

        # COLLECT should ignore null inputs.
        query = """UNWIND [1, NULL, 3] AS a RETURN collect(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[[1, 3]]]
        assert actual_result.result_set == expected_result

        # COLLECT should return an empty array on all null inputs.
        query = """WITH NULL AS a RETURN collect(a)"""
        actual_result = self.graph.query(query)
        expected_result = [[[]]]
        assert actual_result.result_set == expected_result

    # Verify that nested functions that perform heap allocations return properly.
    def test12_nested_heap_functions(self):
        query = """MATCH p = (n) WITH head(nodes(p)) AS node RETURN node.name ORDER BY node.name"""
        actual_result = self.graph.query(query)
        expected_result = [['Ailon'],
                           ['Alon'],
                           ['Boaz'],
                           ['Roi']]
        assert actual_result.result_set == expected_result

    # CASE...WHEN statements should properly handle NULL, false, and true evaluations.
    def test13_case_when_inputs(self):
        # Simple case form: single value evaluation.
        query = """UNWIND [NULL, true, false] AS v RETURN v, CASE v WHEN true THEN v END"""
        actual_result = self.graph.query(query)
        expected_result = [[None, None],
                           [True, True],
                           [False, None]]
        assert actual_result.result_set == expected_result

        query = """UNWIND [NULL, true, false] AS v RETURN v, CASE v WHEN true THEN v WHEN false THEN v END"""
        actual_result = self.graph.query(query)
        expected_result = [[None, None],
                           [True, True],
                           [False, False]]
        assert actual_result.result_set == expected_result

        # Generic case form: evaluation for each case.
        query = """UNWIND [NULL, true, false] AS v RETURN v, CASE WHEN v THEN v END"""
        actual_result = self.graph.query(query)
        # Only the true value should return non-NULL.
        expected_result = [[None, None],
                           [True, True],
                           [False, None]]
        assert actual_result.result_set == expected_result

        query = """UNWIND [NULL, true, false] AS v RETURN v, CASE WHEN v IS NOT NULL THEN v END"""
        actual_result = self.graph.query(query)
        # The true and false values should both return non-NULL.
        expected_result = [[None, None],
                           [True, True],
                           [False, False]]
        assert actual_result.result_set == expected_result

    # CASE...WHEN statements should manage allocated values properly.
    def test14_case_when_memory_management(self):
        # Simple case form: single value evaluation.
        query = """WITH 'A' AS a WITH CASE a WHEN 'A' THEN toString(a) END AS key RETURN toLower(key)"""
        actual_result = self.graph.query(query)
        expected_result = [['a']]
        assert actual_result.result_set == expected_result
        # Generic case form: evaluation for each case.
        query = """WITH 'A' AS a WITH CASE WHEN true THEN toString(a) END AS key RETURN toLower(key)"""
        actual_result = self.graph.query(query)
        expected_result = [['a']]
        assert actual_result.result_set == expected_result

    def test15_aggregate_error_handling(self):
        functions = ["avg",
                     "collect",
                     "count",
                     "max",
                     "min",
                     "sum",
                     "percentileDisc",
                     "percentileCont",
                     "stDev"]
        # Test all functions for invalid argument counts.
        for function in functions:
            query = """UNWIND range(0, 10) AS val RETURN %s(val, val, val)""" % (function)
            self.expect_error(query, "Received 3 arguments")

        # Test numeric functions for invalid input types.
        numeric_functions = ["avg",
                             "sum",
                             "stDev"]
        for function in numeric_functions:
            query = """UNWIND ['a', 'b', 'c'] AS val RETURN %s(val)""" % (function)
            self.expect_type_error(query)

        # Test invalid numeric input for percentile function.
        query = """UNWIND range(0, 10) AS val RETURN percentileDisc(val, -1)"""
        self.expect_error(query, "must be a number in the range 0.0 to 1.0")

    # startNode and endNode calls should return the appropriate nodes.
    def test16_edge_endpoints(self):
        query = """MATCH (a)-[e]->(b) RETURN a.name, startNode(e).name, b.name, endNode(e).name"""
        actual_result = self.graph.query(query)
        for row in actual_result.result_set:
            assert row[0] == row[1]
            assert row[2] == row[3]

        # startNode(null) and endNode(null) must return null per Cypher specification
        query = """OPTIONAL MATCH (n)-[r:NONEXISTENT]->() WHERE false RETURN startNode(r), endNode(r)"""
        result = self.graph.query(query)
        assert result.result_set == [[None, None]]

        query = """RETURN startNode(null) AS s, endNode(null) AS e"""
        result = self.graph.query(query)
        assert result.result_set == [[None, None]]

    def test17_to_json(self):
        # Test JSON literal values in an array.
        query = """RETURN toJSON([1, 0.000000000000001, 'str', true, NULL])"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == [1, 0.000000000000001, "str", True, None]

        # Test JSON an empty array value.
        query = """WITH [] AS arr RETURN toJSON(arr)"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == []

        # Test JSON an empty map value.
        query = """WITH {} AS map RETURN toJSON(map)"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == {}

        # Test converting a map projection.
        query = """MATCH (n {val: 1}) RETURN toJSON(n {.val, .name})"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == {"name": "Alon", "val": 1}

        # Test converting a full node.
        query = """MATCH (n {val: 1}) RETURN toJSON(n)"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == {"type": "node", "id": 1, "labels": ["person", "student"], "properties": {"name": "Alon", "val": 1}}

        # Test converting a full edge.
        query = """MATCH ({val: 0})-[e:works_with]->({val: 1}) RETURN toJSON(e)"""
        actual_result = self.graph.query(query)
        start = {"id": 0, "labels": ["person"], "properties": {"name": "Roi", "val": 0}}
        end = {"id": 1, "labels": ["person", "student"], "properties": {"name": "Alon", "val": 1}}
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == {"type": "relationship", "id": 1, "relationship": "works_with", "properties": {}, "start": start, "end": end}

        # Test converting a path.
        query = """MATCH path=({val: 0})-[e:works_with]->({val: 1}) RETURN toJSON(path)"""
        actual_result = self.graph.query(query)
        expected = [{'type': 'node', 'id': 0, 'labels': ['person'], 'properties': {'name': 'Roi', 'val': 0}}, {'type': 'relationship', 'id': 1, 'relationship': 'works_with', 'properties': {}, 'start': {'id': 0, 'labels': ['person'], 'properties': {'name': 'Roi', 'val': 0}}, 'end': {'id': 1, 'labels': ['person', 'student'], 'properties': {'name': 'Alon', 'val': 1}}}, {'type': 'node', 'id': 1, 'labels': ['person', 'student'], 'properties': {'name': 'Alon', 'val': 1}}]
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == expected

        # Test JSON literal values in an point.
        query = """RETURN toJSON(point({ longitude: 167.697555, latitude: 0.402313 }))"""
        actual_result = self.graph.query(query)
        parsed = json.loads(actual_result.result_set[0][0])
        assert parsed == {"crs": "wgs-84", "latitude": 0.402313, "longitude": 167.697556, "height": None}

    # Memory should be freed properly when the key values are heap-allocated.
    def test18_allocated_keys(self):
        query = """UNWIND ['str1', 'str1', 'str2', 'str1'] AS key UNWIND [1, 2, 3] as agg RETURN toUpper(key) AS key, collect(DISTINCT agg) ORDER BY key"""
        actual_result = self.graph.query(query)
        expected_result = [['STR1', [1, 2, 3]],
                           ['STR2', [1, 2, 3]]]
        assert actual_result.result_set == expected_result

    def test19_has_labels(self):
        # Test existing label
        query = """MATCH (n) WHERE n:person RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = [['Roi'], ['Alon'], ['Ailon'], ['Boaz']]
        assert actual_result.result_set == expected_result

        # Test not existing label
        query = """MATCH (n) WHERE n:L RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # Test multi label
        query = """MATCH (n) WHERE n:person:L RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # Test multi label
        query = """MATCH (n) WHERE n:person:student RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = [['Alon'], ['Boaz']]
        assert actual_result.result_set == expected_result

        # Test or between different labels label
        query = """MATCH (n) WHERE n:person OR n:L RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = [['Roi'], ['Alon'], ['Ailon'], ['Boaz']]
        assert actual_result.result_set == expected_result

        # Test multi label using functions
        query = """MATCH (n) WHERE hasLabels(n, ['person', 'L']) RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # Test multi label using functions
        query = """MATCH (n) WHERE hasLabels(n, ['person', 'student']) RETURN n.name"""
        actual_result = self.graph.query(query)
        expected_result =  [['Alon'], ['Boaz']]
        assert actual_result.result_set == expected_result

        # Test has labels using functions mismatch type
        query = """MATCH (n) WHERE hasLabels(n, ['person', 1]) RETURN n.name"""
        try:
            self.graph.query(query)
        except redis.ResponseError as e:
            assert "Type mismatch: expected String but was Integer" in str(e)

    def test19a_hasLabels_type_mismatch_names_the_received_type(self):
        # The three explicit arms in `has_labels` name the received type; the
        # catch-all covers the other 12 Value variants and used to say nothing
        # about what it got, which is the only type-mismatch message in the file
        # without a `but was X` clause.
        for value, expected in [('null', 'Null'),
                                ('{a: 1}', 'Map'),
                                ('[1]', 'List'),
                                ('1', 'Integer'),
                                ('1.5', 'Float'),
                                ('true', 'Boolean')]:
            query = ("MATCH (n) WHERE hasLabels(n, ['person', %s]) "
                     "RETURN n.name" % value)
            error = None
            try:
                self.graph.query(query)
            except redis.ResponseError as e:
                error = str(e)
            assert error is not None, "hasLabels(n, ['person', %s]) was accepted" % value
            assert "Type mismatch: expected String but was %s" % expected in error

    def test20_keys(self):
        # Test retrieving keys of a nested map
        query = """RETURN keys({a: 5, b: 10})"""
        actual_result = self.graph.query(query)
        expected_result = [[['a', 'b']]]
        assert actual_result.result_set == expected_result

        # Test retrieving keys of a map reference
        query = """WITH {a: 5, b: 10} AS map RETURN keys(map)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Test retrieving keys of a node
        query = """MATCH (n:person {name: 'Roi'}) RETURN keys(n)"""
        actual_result = self.graph.query(query)
        expected_result = [[['name', 'val']]]
        assert actual_result.result_set == expected_result

        # Test retrieving keys of an (empty) edge
        query = """MATCH (:person {name: 'Roi'})-[e:works_with]->(:person {name: 'Alon'}) RETURN keys(e)"""
        actual_result = self.graph.query(query)
        expected_result = [[[]]]
        assert actual_result.result_set == expected_result

        # Test a null input
        query = """WITH NULL AS map RETURN keys(map)"""
        actual_result = self.graph.query(query)
        expected_result = [[None]]
        assert actual_result.result_set == expected_result

        # Test trying to retrieve keys of an invalid type
        query = """WITH 10 AS map RETURN keys(map)"""
        self.expect_type_error(query)

    def test21_distinct_memory_management(self):
        # validate behavior of the DISTINCT function with allocated values
        query = """MATCH (a {val: 0}) RETURN collect(DISTINCT a { .name })"""
        actual_result = self.graph.query(query)
        expected_result = [[[{'name': 'Roi'}]]]
        assert actual_result.result_set == expected_result

    def test22_large_list_argument(self):
        # validate that large lists arguments are not allocated on stack
        large_list = str([1] * 1000000)
        query = f"""RETURN {large_list}"""
        actual_result = self.graph.query(query)
        assert len(actual_result.result_set[0][0]) == 1000000
    
    def test23_toInteger(self):
        # expect calling toInteger to succeed
        query_to_expected_result = {
            """RETURN toInteger(1)""": [[1]],
            """RETURN toInteger(1.1)""": [[1]],
            """RETURN toInteger(1.9)""": [[1]],
            """RETURN toInteger('1')""": [[1]],
            """RETURN toInteger('1.1')""": [[1]],
            """RETURN toInteger('1.9')""": [[1]],
            """RETURN toInteger(true)""": [[1]],
            """RETURN toInteger(false)""": [[0]],
            """RETURN toInteger('1790460441484152222')""": [[1790460441484152222]],
            """RETURN toInteger('-1790460441484152222')""": [[-1790460441484152222]],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # expect calling toInteger to return NULL
        queries = [
            """RETURN toInteger('z')""",
            """RETURN toInteger(NULL)""",
            """RETURN toInteger('')""",
            """RETURN toInteger('18446744073709551616')""",
            """RETURN toInteger('-18446744073709551616')""",
            # just below i64::MIN: the f64 fallback used to round these to -2^63
            """RETURN toInteger('-9223372036854775809')""",
            """RETURN toInteger('-9223372036854776832')""",
            """RETURN toInteger('9223372036854775808')""",
            """RETURN toIntegerList(['-9223372036854775809'])[0]""",
        ]
        for query in queries:
            actual_result = self.graph.query(query)
            assert actual_result.result_set[0][0] == None

    def test24_substring(self):
        query_to_expected_result = {
            """RETURN SUBSTRING('muchacho', 0, 4)""": [["much"]],
            """RETURN SUBSTRING('muchacho', 3, 20)""": [["hacho"]],
            """RETURN SUBSTRING(NULL, 3, 20)""": [[None]],
            """RETURN SUBSTRING('ab', 1, 999999999999999)""": [["b"]],
            # test unicode charecters
            """RETURN SUBSTRING('丁丂七丄丅丆万丈三上', 3, 4)""" : [['丄丅丆万']],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
        
        self.expect_error("""RETURN SUBSTRING("muchacho", 3, -20)""",
            "length must be a non-negative integer")

        self.expect_error("""RETURN SUBSTRING("muchacho", -3, 3)""",
            "start must be a non-negative integer")

    def test25_left(self):
        query_to_expected_result = {
            "RETURN LEFT('muchacho', 4)" : [['much']],
            "RETURN LEFT('muchacho', 100)" : [['muchacho']],
            "RETURN LEFT(NULL, -1)" : [[None]],
            "RETURN LEFT(NULL, 100)" : [[None]],
            "RETURN LEFT(NULL, NULL)" : [[None]],
            # test unicode charecters
            "RETURN LEFT('丁丂七丄丅丆万丈三上', 4)" : [['丁丂七丄']],
            "RETURN LEFT('丁丂七丄丅丆万丈三上', 100)" : [['丁丂七丄丅丆万丈三上']],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # invalid length argument
        queries = [
            """RETURN LEFT('', -100)""",
            """RETURN LEFT('a', NULL)""",
            ]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except ResponseError as e:
                assert str(e) == "length must be a non-negative integer"

        # invalid input types
        queries = [
            """RETURN LEFT(NULL, 'a')""",
            """RETURN LEFT(NULL, 1.3)""",
        ]
        for query in queries:
            self.expect_type_error(query)

    def test26_right(self):
        query_to_expected_result = {
            "RETURN RIGHT('muchacho', 4)" : [['acho']],
            "RETURN RIGHT('muchacho', 100)" : [['muchacho']],
            "RETURN RIGHT(NULL, -1)" : [[None]],
            "RETURN RIGHT(NULL, 100)" : [[None]],
            "RETURN RIGHT(NULL, NULL)" : [[None]],
            # test unicode charecters
            "RETURN RIGHT('丁丂七丄丅丆万丈三上', 4)" : [['万丈三上']],
            "RETURN RIGHT('丁丂七丄丅丆万丈三上', 100)" : [['丁丂七丄丅丆万丈三上']],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # invalid length argument
        queries = [
            """RETURN RIGHT('', -100)""",
            """RETURN RIGHT('a', NULL)""",
            ]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except ResponseError as e:
                assert str(e) == "length must be a non-negative integer"

        # invalid input types
        queries = [
            """RETURN RIGHT(NULL, 'a')""",
            """RETURN RIGHT(NULL, 1.3)""",
        ]
        for query in queries:
            self.expect_type_error(query)

    def test27_string_concat(self):
        larg_double = 1.123456e300
        query = f"""RETURN '' + {larg_double} + {larg_double}"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "%f%f" % (larg_double, larg_double)

    def test28_sqrt(self):
        query = """RETURN sqrt(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0

        query = """RETURN sqrt(9801)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 99

        query = """RETURN sqrt(-1)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        query = """RETURN sqrt(-9)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        query = """RETURN sqrt(-0.0000000001)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        query = """RETURN sqrt(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        query = """RETURN sqrt(2540.95581553)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 50.4078943770715
    
    def test29_toBoolean(self):
        # all other toBoolean cases (boolean, strings, null, errors) are covered in TCK
        # integers
        query = """RETURN toBoolean(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == False
        query = """RETURN toBoolean(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True
        query = """RETURN toBoolean(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True

    def test29_toBooleanOrNull(self):
        # boolean
        query = """RETURN toBooleanOrNull(true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True
        query = """RETURN toBooleanOrNull(false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == False

        # strings
        query = """RETURN toBooleanOrNull('TruE')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True
        query = """RETURN toBooleanOrNull('FaLsE')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == False
        query = """RETURN toBooleanOrNull('not a boolean')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # integers
        query = """RETURN toBooleanOrNull(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == False
        query = """RETURN toBooleanOrNull(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True
        query = """RETURN toBooleanOrNull(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == True

        # null
        query = """RETURN toBooleanOrNull(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # float
        query = """RETURN toBooleanOrNull(0.1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # list
        query = """RETURN toBooleanOrNull([true])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # node
        query = """CREATE (n) RETURN toBooleanOrNull(n)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # edge
        query = """CREATE ()-[r:R]->() RETURN toBooleanOrNull(r)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

    def test30_toFloatOrNull(self):
        # floats
        query = """RETURN toFloatOrNull(1.2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.2, abs=0.0001)

        # strings
        query = """RETURN toFloatOrNull('1.23')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.23, abs=0.0001)
        query = """RETURN toFloatOrNull('1.2.3')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # integers
        query = """RETURN toFloatOrNull(0.1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.1, abs=0.0001)
        query = """RETURN toFloatOrNull(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.0, abs=0.0001)
        query = """RETURN toFloatOrNull(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-1.0, abs=0.0001)

        # null
        query = """RETURN toFloatOrNull(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # boolean
        query = """RETURN toFloatOrNull(true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None
        query = """RETURN toFloatOrNull(false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # list
        query = """RETURN toFloatOrNull([1.0])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # node
        query = """CREATE (n) RETURN toFloatOrNull(n)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # edge
        query = """CREATE ()-[r:R]->() RETURN toFloatOrNull(r)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

    def test31_toIntegerOrNull(self):
        # integers
        query = """RETURN toIntegerOrNull(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0
        query = """RETURN toIntegerOrNull(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 1
        query = """RETURN toIntegerOrNull(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == -1

        # floats
        query = """RETURN toIntegerOrNull(0.1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0
        query = """RETURN toIntegerOrNull(0.9)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0

        # strings
        query = """RETURN toIntegerOrNull('1')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 1
        query = """RETURN toIntegerOrNull('1.2')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 1

        # null
        query = """RETURN toIntegerOrNull(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # boolean
        query = """RETURN toIntegerOrNull(true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 1
        query = """RETURN toIntegerOrNull(false)"""
        actual_result =self.graph.query(query)
        assert actual_result.result_set[0][0] == 0

        # list
        query = """RETURN toIntegerOrNull([1])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # node
        query = """CREATE (n) RETURN toIntegerOrNull(n)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # edge
        query = """CREATE ()-[r:R]->() RETURN toIntegerOrNull(r)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

    def test32_toStringOrNull(self):
        # strings
        query = """RETURN toStringOrNull('1')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1"
        query = """RETURN toStringOrNull('1.2')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1.2"
        query = """RETURN toStringOrNull('hello')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "hello"

        # integers
        query = """RETURN toStringOrNull(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0"
        query = """RETURN toStringOrNull(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1"
        query = """RETURN toStringOrNull(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "-1"

        # floats
        query = """RETURN toStringOrNull(0.1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0.1"
        query = """RETURN toStringOrNull(0.9)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0.9"

        # boolean
        query = """RETURN toStringOrNull(true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "true"
        query = """RETURN toStringOrNull(false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "false"
        
        # null
        query = """RETURN toStringOrNull(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None
  
         # list
        query = """RETURN toStringOrNull([1])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # node
        query = """CREATE (n) RETURN toStringOrNull(n)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        # edge
        query = """CREATE ()-[r:R]->() RETURN toStringOrNull(r)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None
    
    def test33_toString(self):
        # strings
        query = """RETURN toString('1')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1"
        query = """RETURN toString('1.2')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1.2"
        query = """RETURN toString('hello')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "hello"

        # integers
        query = """RETURN toString(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0"
        query = """RETURN toString(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "1"
        query = """RETURN toString(-1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "-1"

        # floats
        query = """RETURN toString(0.1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0.1"
        query = """RETURN toString(0.9)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "0.9"

        # integral floats keep a fractional part so they differ from Integers;
        # shortest round-trip digits; Java Double.toString form (Neo4j) for
        # magnitudes outside [1e-3, 1e7) (#2937)
        for expr, want in [
            ("1.0", "1.0"), ("-2.0", "-2.0"), ("2.3", "2.3"), ("0.0", "0.0"),
            ("0.1+0.2", "0.30000000000000004"), ("1234567.0", "1234567.0"),
            ("1e7", "1.0E7"), ("1e20", "1.0E20"), ("1.5e300", "1.5E300"),
            ("1e-7", "1.0E-7"), ("0.001", "0.001"), ("0.0/0.0", "NaN"),
            ("toFloat('5e-324')", "4.9E-324"), ("toFloat('1e-323')", "9.9E-324"),
        ]:
            for fn in ("toString", "toStringOrNull"):
                res = self.graph.query(f"RETURN {fn}({expr})")
                assert res.result_set[0][0] == want
        res = self.graph.query("RETURN [x IN [1, 2.3, 3.0, true, 'apa'] | toString(x)]")
        assert res.result_set[0][0] == ['1', '2.3', '3.0', 'true', 'apa']

        # other #2937 rows that stay as they are
        res = self.graph.query("RETURN toInteger('1e3'), toFloat('0x10'), toInteger('0x10')")
        assert res.result_set[0] == [1000, None, None]

        # boolean
        query = """RETURN toString(true)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "true"
        query = """RETURN toString(false)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == "false"
        
        # null
        query = """RETURN toString(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == None

        queries = [
            """RETURN toString([1])""",                   # list
            """CREATE (n) RETURN toString(n)""",          # node
            """CREATE ()-[r:R]->() RETURN toString(r)"""  # edge
            ]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                # Expecting a type error.
                assert "Type mismatch" in str(e)

    def test34_split(self):
        query_to_expected_result = {
            "RETURN split(null, ',')": [[None]],
            "RETURN split('hello world', null)": [[None]],
            "RETURN split('hello world', ',')": [[["hello world"]]],
            "RETURN split('hello world', '')": [[['h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd']]],
            "RETURN split('aa', 'a')": [[["", "", ""]]],
            "RETURN split('', ',')": [[[""]]],
            "RETURN split('', '')": [[[""]]],
            "RETURN split('aAbBcC', '')": [[['a', 'A', 'b', 'B', 'c', 'C']]],
            "RETURN split('aAbBcC', 'B')": [[['aAb', 'cC']]],
            # test unicode charecters
            "RETURN split('丁丂七丄丅丆万丈三上', '丄')": [[["丁丂七", "丅丆万丈三上"]]],
            "RETURN split('丁丂七丅', '')": [[["丁", "丂", "七", "丅"]]],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test35_min_max(self):
        query = "UNWIND [[1], [2], [2], [1]] AS x RETURN max(x), min(x)"
        actual_result = self.graph.query(query)
        expected_result = [[[2], [1]]]
        assert actual_result.result_set == expected_result

        query = "UNWIND [1, 2, '1' ,'2' ,[1] ,[2] ,1 ,2, '1', '2', NULL, True] AS x RETURN max(x), min(x)"
        actual_result = self.graph.query(query)
        expected_result = [[2, [1]]]
        assert actual_result.result_set == expected_result

    def test36_log(self):

        # log(0)
        query = """RETURN log(0)"""
        actual_result = self.graph.query(query)
        assert isinf(-actual_result.result_set[0][0])

        # log(-1)
        query = """RETURN log(-1)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # log(1)
        query = """RETURN log(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0, abs=0.0001)

        # log(10)
        query = """RETURN log(10)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.30258509299405, abs=0.0001)

        # log10(0)
        query = """RETURN log10(0)"""
        actual_result = self.graph.query(query)
        assert isinf(-actual_result.result_set[0][0])

        # log10(-11.3)
        query = """RETURN log10(-11.3)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # log10(100)
        query = """RETURN log10(100)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2, abs=0.0001)

        # log10(110)
        query = """RETURN log10(110)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.04139268515822, abs=0.0001)

        # log(True)
        query = """RETURN log(True)"""
        self.expect_type_error(query)

        # log10(True)
        query = """RETURN log10(True)"""
        self.expect_type_error(query)

    def test37_exp(self):
        # exp(0)
        query = """RETURN exp(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.0, abs=0.0001)

        # exp(1)
        query = """RETURN exp(1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.71828182845905, abs=0.0001)

        # exp(1.4)
        query = """RETURN exp(1.4)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(4.05519996684467, abs=0.0001)

        # exp(-1.2)
        query = """RETURN exp(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1, abs=0.0001)

        # e()
        query = """RETURN e()"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.71828182845905, abs=0.0001)

        # exp(True)
        query = """RETURN exp(True)"""
        self.expect_type_error(query)

    def test38_properties(self):
        # null input
        query = """RETURN properties(null)"""
        query_result = self.graph.query(query)
        expected_result = [[None]]
        assert query_result.result_set == expected_result

        # map input
        query = """WITH {val: 5, nested: {nested_val: 'nested_str'}} AS map RETURN properties(map)"""
        query_result = self.graph.query(query)
        expected_result = [[{'val': 5, 'nested': {'nested_val': 'nested_str'}}]]
        assert query_result.result_set == expected_result

        # node input
        query = """CREATE (p:Person {name: 'Alexa', city: 'Buga', age: 44}) RETURN properties(p)"""
        query_result = self.graph.query(query)
        expected_result = [[{'name': 'Alexa', 'city': 'Buga', 'age': 44}]]
        assert query_result.result_set == expected_result

        # edge input
        query = """CREATE (a:X)-[r:R {name:'R1', len:5}]->(b:Y) RETURN properties(r)"""
        query_result = self.graph.query(query)
        expected_result = [[{'name': 'R1', 'len': 5}]]
        assert query_result.result_set == expected_result

        # properies of entity properties subset
        query = """MATCH (p:Person {name: 'Alexa'}) RETURN properties(p{.name, .age})"""
        query_result = self.graph.query(query)
        expected_result = [[{'name': 'Alexa', 'age': 44}]]
        assert query_result.result_set == expected_result

        query = """MATCH ()-[r:R {name:'R1', len:5}]->() RETURN properties(r{.name})"""
        query_result = self.graph.query(query)
        expected_result = [[{'name': 'R1'}]]
        assert query_result.result_set == expected_result

        # string input
        query = """RETURN properties('a')"""
        self.expect_type_error(query)

        # integer input
        query = """RETURN properties(1)"""
        self.expect_type_error(query)

        # list input
        query = """RETURN properties([1, 2, 3])"""
        self.expect_type_error(query)

        # call without input arguments
        query = """RETURN properties()"""
        self.expect_error(query, "Received 0 arguments")

    def test39_sin(self):
        # sin(0)
        query = """RETURN sin(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # sin(1.5)
        query = """RETURN sin(1.5)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.997494986604054, abs=0.0001)

        # sin(1.5)
        query = """RETURN sin(-2.45)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.637764702134504, abs=0.0001)

        # sin(null)
        query = """RETURN sin(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # sin(True)
        query = """RETURN sin(True)"""
        self.expect_type_error(query)

        # sin(2,3)
        query = """RETURN sin(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'sin', expected at most 1")

    def test40_cos(self):
        # cos(0)
        query = """RETURN cos(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.0, abs=0.0001)

        # cos(1.6)
        query = """RETURN cos(1.6)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.0291995223012888, abs=0.0001)

        # cos(-3.27)
        query = """RETURN cos(-3.27)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.991767098339465, abs=0.0001)

        # cos(null)
        query = """RETURN cos(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # cos(True)
        query = """RETURN cos(True)"""
        self.expect_type_error(query)

        # cos(2,3)
        query = """RETURN cos(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'cos', expected at most 1")

    def test41_tan(self):
        # tan(0)
        query = """RETURN tan(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # tan(3.8)
        query = """RETURN tan(3.8)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.773556090503126, abs=0.0001)

        # tan(-1.97)
        query = """RETURN tan(-1.97)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.37048352994376, abs=0.0001)

        # tan(null)
        query = """RETURN tan(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # tan(True)
        query = """RETURN tan(True)"""
        self.expect_type_error(query)

        # tan(2,3)
        query = """RETURN tan(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'tan', expected at most 1")

    def test42_cot(self):
        # cot(0)
        query = """RETURN cot(0)"""
        actual_result = self.graph.query(query)
        assert isinf(actual_result.result_set[0][0])

        # cot(5.77)
        query = """RETURN cot(5.77)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-1.77447133917238, abs=0.0001)

        # cot(-4.655)
        query = """RETURN cot(-4.655)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.0574520669374087, abs=0.0001)

        # cot(null)
        query = """RETURN cot(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # cot(True)
        query = """RETURN cot(True)"""
        self.expect_type_error(query)

        # cot(6,7.5)
        query = """RETURN cot(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'cot', expected at most 1")

    def test43_asin(self):
        # asin(0)
        query = """RETURN asin(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # asin(0.89)
        query = """RETURN asin(0.89)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.09734516952283, abs=0.0001)

        # asin(-0.38)
        query = """RETURN asin(-0.38)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.389796296474261, abs=0.0001)

        # asin(1.3)
        query = """RETURN asin(1.3)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # asin(-1.1)
        query = """RETURN asin(-1.1)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # asin(null)
        query = """RETURN asin(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # asin(True)
        query = """RETURN asin(True)"""
        self.expect_type_error(query)

        # asin(2,3)
        query = """RETURN asin(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'asin', expected at most 1")

    def test44_acos(self):
        # acos(0)
        query = """RETURN acos(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.5707963267949, abs=0.0001)

        # acos(0.45)
        query = """RETURN acos(0.45)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.1040309877476, abs=0.0001)

        # acos(-0.39)
        query = """RETURN acos(-0.39)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.97142791949627, abs=0.0001)

        # acos(1.12)
        query = """RETURN acos(1.12)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # acos(-1.21)
        query = """RETURN acos(-1.21)"""
        actual_result = self.graph.query(query)
        assert isnan(actual_result.result_set[0][0])

        # acos(null)
        query = """RETURN acos(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # acos(True)
        query = """RETURN acos(True)"""
        self.expect_type_error(query)

        # acos(2,3)
        query = """RETURN acos(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'acos', expected at most 1")
    
    def test45_atan(self):
        # atan(0)
        query = """RETURN atan(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # atan(6.95)
        query = """RETURN atan(6.95)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.42789222318575, abs=0.0001)

        # atan(-7.43)
        query = """RETURN atan(-7.43)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-1.43701077132559, abs=0.0001)

        # atan(null)
        query = """RETURN atan(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # atan(True)
        query = """RETURN atan(True)"""
        self.expect_type_error(query)

        # atan(2,3)
        query = """RETURN atan(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'atan', expected at most 1")

    def test46_atan2(self):
        # atan2(0,0)
        query = """RETURN atan2(0,0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # atan2(1.7, -2.3)
        query = """RETURN atan2(1.7, -2.3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2.50508443780184, abs=0.0001)

        # atan2(-3.2, 7.3)
        query = """RETURN atan2(-3.2, 7.3)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-0.413128832278401, abs=0.0001)

        # atan2(1,null)
        query = """RETURN atan2(1,null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # atan2(null,2)
        query = """RETURN atan2(null,2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # atan2(3,True)
        query = """RETURN atan2(3,True)"""
        self.expect_type_error(query)

        # atan2(2)
        query = """RETURN atan2(2)"""
        self.expect_error(query, "Received 1 arguments to function 'atan2', expected at least 2")
        
        # atan2(2,3,4)
        query = """RETURN atan2(2,3,4)"""
        self.expect_error(query, "Received 3 arguments to function 'atan2', expected at most 2")


    def test47_degrees(self):
        # degrees(0)
        query = """RETURN degrees(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # degrees(45.67)
        query = """RETURN degrees(45.67)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(2616.69825036247, abs=0.0001)

        # degrees(-44.56)
        query = """RETURN degrees(-44.56)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-2553.09993510295, abs=0.0001)

        # degrees(null)
        query = """RETURN degrees(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # degrees(True)
        query = """RETURN degrees(True)"""
        self.expect_type_error(query)

        # degrees(2,3)
        query = """RETURN degrees(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'degrees', expected at most 1")   

    def test48_radians(self):
        # radians(0)
        query = """RETURN radians(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # radians(65.78)
        query = """RETURN radians(65.78)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(1.14807758196187, abs=0.0001)

        # radians(-99.33)
        query = """RETURN radians(-99.33)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(-1.73363554600597, abs=0.0001)

        # radians(null)
        query = """RETURN radians(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # radians(True)
        query = """RETURN radians(True)"""
        self.expect_type_error(query)

        # radians(2,3)
        query = """RETURN radians(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'radians', expected at most 1")


    def test49_pi(self):
        # pi()
        query = """RETURN pi()"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(3.14159265358979, abs=0.0001)

        # pi(2)
        query = """RETURN pi(null)"""
        self.expect_error(query, "Received 1 arguments to function 'pi', expected at most 0")

    def test50_haversin(self):
        # haversin(0)
        query = """RETURN haversin(0)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0, abs=0.0001)

        # haversin(6.59)
        query = """RETURN haversin(6.59)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.0233497787816533, abs=0.0001)

        # haversin(-78.53)
        query = """RETURN haversin(-78.53)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == pytest.approx(0.999975910061948, abs=0.0001)

        # haversin(null)
        query = """RETURN haversin(null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # haversin(True)
        query = """RETURN haversin(True)"""
        self.expect_type_error(query)

        # haversin(2,3)
        query = """RETURN haversin(2,3)"""
        self.expect_error(query, "Received 2 arguments to function 'haversin', expected at most 1")           

    def test51_isempty(self):
        # null input, the expected result is null
        query = "RETURN isEmpty(null)"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] is None

        # inputs with expected result = True
        queries = [
            """RETURN isEmpty('')""",
            """RETURN isEmpty([])""",
            """WITH {} AS map RETURN isEmpty(map)"""
        ]
        for query in queries:
            actual_result = self.graph.query(query)
            assert actual_result.result_set == [[True]]

        # inputs with expected result = False
        queries = [
            """RETURN isEmpty('abc')""",
            """RETURN isEmpty(['a', 'b', 'c'])""",
            """RETURN isEmpty([null])""",
            """WITH {val: 1, nested: {nested_val: 'nested_str'}} AS map RETURN isEmpty(map)""",
            """WITH {x:null} AS map RETURN isEmpty(map)"""
        ]
        for query in queries:
            actual_result = self.graph.query(query)
            assert actual_result.result_set == [[False]]

        # invalid input types
        queries = [
            """RETURN isEmpty(true)""",
            """RETURN isEmpty(0)""",
            """RETURN isEmpty(1.3)""",
            """CREATE (n) RETURN isEmpty(n)""",
            """CREATE (a:X)-[r:R]->(b:Y) RETURN isEmpty(r)"""
        ]
        for query in queries:
            self.expect_type_error(query)

    def test52_Expression(self):
        query_to_expected_result = {
            "RETURN 'muchacho'": [['muchacho']],
            "RETURN 1": [[1]],
            "RETURN 1+2*3": [[7]],
            "RETURN 1 + 1 + 1 + 1 + 1 + 1": [[6]],
            "RETURN ABS(-5 + 2 * 1)": [[3]],
            "RETURN 'a' + 'b'": [['ab']],
            "RETURN 1 + 2 + 'a' + 2 + 1": [['3a21']],
            "RETURN 2 * 2 + 'a' + 3 * 3": [['4a9']],
            "RETURN 9 % 5": [[4]],
            "RETURN 9 % 5 % 3": [[1]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
        
    def test53_NullArithmetic(self):
        query_to_expected_result = {
            "RETURN null + 1": [[None]],
            "RETURN 1 + null": [[None]],
            "RETURN null - 1": [[None]],
            "RETURN 1 - null": [[None]],
            "RETURN 1 * null": [[None]],
            "RETURN null / 1": [[None]],
            "RETURN 1 / null": [[None]],
            "RETURN 5 % null": [[None]],
            "RETURN null % 5": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test54_Abs(self):
        query_to_expected_result = {
            "RETURN ABS(1)": [[1]],
            "RETURN ABS(-1)": [[1]],
            "RETURN ABS(0)": [[0]],
            "RETURN ABS(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test55_Aggregate(self):
        query_to_expected_result = {
            "UNWIND [1, 1, 1] AS one RETURN SUM(one)": [[3]],
            "UNWIND [1, 1, 1] AS one WITH SUM(one) AS s RETURN s+2": [[5]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test56_Ciel(self):
        query_to_expected_result = {
            "RETURN CEIL(0.5)": [[1]],
            "RETURN CEIL(1)": [[1]],
            "RETURN CEIL(0.1)": [[1]],
            "RETURN CEIL(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test57_Floor(self):
        query_to_expected_result = {
            "RETURN FLOOR(0.5)": [[0]], 
            "RETURN FLOOR(1)": [[1]], 
            "RETURN FLOOR(0.1)": [[0]], 
            "RETURN FLOOR(NULL)": [[None]] 
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test58_Round(self):
        query_to_expected_result = {
            "RETURN ROUND(0)": [[0]], 
            "RETURN ROUND(0.49)": [[0]], 
            "RETURN ROUND(0.5)": [[1]], 
            "RETURN ROUND(1)": [[1]], 
            "RETURN ROUND(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test59_Sign(self):
        query_to_expected_result = {
            "RETURN SIGN(0)": [[0]], 
            "RETURN SIGN(-1)": [[-1]], 
            "RETURN SIGN(1)": [[1]], 
            "RETURN SIGN(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test60_Pow(self):
        query_to_expected_result = {
            "RETURN pow(1,0)": [[1]], 
            "RETURN 1^0": [[1]], 
            "RETURN pow(0,1)": [[0]], 
            "RETURN 0^1": [[0]], 
            "RETURN pow(0,0)": [[1]], 
            "RETURN 0^0": [[1]], 
            "RETURN pow(2,3)": [[8]], 
            "RETURN 2^3": [[8]], 
            "RETURN pow(2,-3)": [[0.125]], 
            "RETURN 2^-3": [[0.125]], 
            "RETURN 2^(-3)": [[0.125]], 
            "RETURN pow(0.5,2)": [[0.25]], 
            "RETURN 0.5^2": [[0.25]], 
            "RETURN pow(-1,2)": [[1]], 
            "RETURN -1^2": [[1]], 
            "RETURN (-1)^2": [[1]], 
            "RETURN pow(NULL,1)": [[None]], 
            "RETURN NULL^1": [[None]], 
            "RETURN pow(1,NULL)": [[None]], 
            "RETURN 1^NULL": [[None]], 
            "RETURN pow(NULL,NULL)": [[None]], 
            "RETURN NULL^NULL": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test61_Reverse(self):
        query_to_expected_result = {
            "RETURN REVERSE('muchacho')": [["ohcahcum"]], 
            "RETURN REVERSE('')": [[""]], 
            "RETURN REVERSE(NULL)": [[None]],
            # test unicode charecters
            "RETURN reverse('丁丂七丄丅丆万丈三上')": [["上三丈万丆丅丄七丂丁"]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test62_LTrim(self):
        query_to_expected_result = {
            "RETURN lTrim('   muchacho')": [["muchacho"]], 
            "RETURN lTrim('muchacho   ')": [["muchacho   "]], 
            "RETURN lTrim('   much   acho   ')": [["much   acho   "]], 
            "RETURN lTrim('muchacho')": [["muchacho"]], 
            "RETURN lTrim(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test63_RTrim(self):
        query_to_expected_result = {
            "RETURN rTrim('   muchacho')": [["   muchacho"]], 
            "RETURN rTrim('muchacho   ')": [["muchacho"]], 
            "RETURN rTrim('   much   acho   ')": [["   much   acho"]], 
            "RETURN rTrim('muchacho')": [["muchacho"]], 
            "RETURN rTrim(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test64_Trim(self):
        query_to_expected_result = {
            "RETURN trim('   muchacho')": [["muchacho"]],
            "RETURN trim('muchacho   ')": [["muchacho"]],
            "RETURN trim('   much   acho   ')": [["much   acho"]],
            "RETURN trim('muchacho')": [["muchacho"]],
            "RETURN trim(NULL)": [[None]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # a vector argument is reported with C's type name, Vectorf32
        try:
            self.graph.query("RETURN trim(vecf32([1.0, 2.0]))")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Type mismatch: expected String or Null but was Vectorf32", str(e))
    
    def test65_ToLower(self):
        query_to_expected_result = {
            "RETURN toLower('MuChAcHo')": [['muchacho']],
            "RETURN toLower('mUcHaChO')": [['muchacho']],
            "RETURN toLower(NULL)": [[None]],
            # test unicode charecters
            "RETURN toLower('ΑαΒβΓγΔδΕεΖζΗηΘθΙιΚκΛλΜμΝνΞξΟοΠπΡρΣσςΤτΥυΦφΧχΨψΩω')": [["ααββγγδδεεζζηηθθιικκλλμμννξξοοππρρσσςττυυφφχχψψωω"]],
            "RETURN toLower('АаБбВвГгДдЕеЖжЗзИиЙйКкЛлМмНнОоПпРрСсТтУуФфХхЦцЧчШшЩщЬьЭэЮюЯя')": [["ааббввггддеежжззииййккллммннооппррссттууффххццччшшщщььээююяя"]],
            "RETURN toLower('AbCdEfGhIjKlMnOpQrStUvWxYzÄöÜß')":  [["abcdefghijklmnopqrstuvwxyzäöüß"]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # U+FFFD is an ordinary code point: a Rust string is always valid
        # UTF-8, so there is no invalid input to reject. (C errors on the
        # replace() form only because its replace() splits the multi-byte
        # character and produces invalid UTF-8.)
        self.get_res_and_assertEquals("RETURN toLower('A�b')", [["a�b"]])
        self.get_res_and_assertEquals('RETURN toLower(replace("�", "", " "))', [[" � "]])
    
    def test66_ToUpper(self):
        query_to_expected_result = {
            "RETURN toUpper('MuChAcHo')": [['MUCHACHO']],
            "RETURN toUpper('mUcHaChO')": [['MUCHACHO']],
            "RETURN toUpper(NULL)": [[None]],
            # test unicode charecters
            "RETURN toUpper('ΑαΒβΓγΔδΕεΖζΗηΘθΙιΚκΛλΜμΝνΞξΟοΠπΡρΣσςΤτΥυΦφΧχΨψΩω')": [["ΑΑΒΒΓΓΔΔΕΕΖΖΗΗΘΘΙΙΚΚΛΛΜΜΝΝΞΞΟΟΠΠΡΡΣΣΣΤΤΥΥΦΦΧΧΨΨΩΩ"]],
            "RETURN toUpper('АаБбВвГгДдЕеЖжЗзИиЙйКкЛлМмНнОоПпРрСсТтУуФфХхЦцЧчШшЩщЬьЭэЮюЯя')":  [["ААББВВГГДДЕЕЖЖЗЗИИЙЙККЛЛММННООППРРССТТУУФФХХЦЦЧЧШШЩЩЬЬЭЭЮЮЯЯ"]],
            # "RETURN toUpper('AbCdEfGhIjKlMnOpQrStUvWxYzÄöÜß')":  [["ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÜẞ"]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # U+FFFD is an ordinary code point: a Rust string is always valid
        # UTF-8, so there is no invalid input to reject. (C errors on the
        # replace() form only because its replace() splits the multi-byte
        # character and produces invalid UTF-8.)
        self.get_res_and_assertEquals("RETURN toUpper('a�B')", [["A�B"]])
        self.get_res_and_assertEquals('RETURN toUpper(replace("�", "", " "))', [[" � "]])

        # a vector argument is reported with C's type name, Vectorf32
        try:
            self.graph.query("RETURN toUpper(vecf32([1.0, 2.0]))")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Type mismatch: expected String or Null but was Vectorf32", str(e))
    
    def test67_Exists(self):
        query_to_expected_result = {
            "RETURN EXISTS(null)": [[0]],
            "RETURN EXISTS(1)": [[1]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test68_Case(self):
        query_to_expected_result = {
            "RETURN CASE 'brown' WHEN 'blue' THEN 1+0 WHEN 'brown' THEN 2-0 ELSE 3*1 END": [[2]],
            "RETURN CASE 'green' WHEN 'blue' THEN 1+0 WHEN 'brown' THEN 2-0 ELSE 3*1 END": [[3]],
            "RETURN CASE WHEN NULL THEN 1+0 WHEN true THEN 2-0 END": [[2]],
            "RETURN CASE WHEN NULL THEN 1+0 WHEN NULL THEN 2-0 ELSE 3*1 END": [[3]],
            "RETURN CASE WHEN NULL THEN 1+0 WHEN NULL THEN 2-0 END": [[None]],
            # a simple CASE compares with `=`, and `null = null` is null, so a
            # null WHEN never selects its branch and ELSE is taken instead
            "RETURN CASE NULL WHEN NULL THEN NULL ELSE 'else' END AS result": [['else']],
            "RETURN CASE NULL WHEN 'value' THEN 'value' WHEN NULL THEN NULL ELSE 'else' END AS result": [['else']],
            "RETURN CASE NULL WHEN 'when' THEN 'then' ELSE NULL END AS result": [[None]],
            "RETURN CASE 'value' WHEN NULL THEN NULL ELSE true END AS result": [[True]],
            "RETURN CASE 'value' WHEN NULL THEN NULL WHEN 'value' THEN true ELSE false END AS result": [[True]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test69_AND(self):
        scenarios = [
            ['TRUE', 'FALSE', False],
            ['FALSE', 'TRUE', False],
            ['TRUE', 'TRUE', True],
            ['FALSE', 'FALSE', False],
            ['NULL', 'FALSE', None],
            ['FALSE', 'NULL', None],
            ['TRUE', 'NULL', None],
            ['NULL', 'TRUE', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(0, len(scenarios), 3):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} AND {rhs}").result_set[0][0]
            assert actual_result == expected
    
    def test70_OR(self):
        scenarios = [
            ['TRUE', 'FALSE', True],
            ['FALSE', 'TRUE', True],
            ['TRUE', 'TRUE', True],
            ['FALSE', 'FALSE', False],
            ['NULL', 'FALSE', None],
            ['FALSE', 'NULL', None],
            ['TRUE', 'NULL', True],
            ['NULL', 'TRUE', True],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} OR {rhs}").result_set[0][0]
            assert actual_result == expected
    
    def test71_XOR(self):
        scenarios = [
            ['TRUE', 'FALSE', True],
            ['FALSE', 'TRUE', True],
            ['TRUE', 'TRUE', False],
            ['FALSE', 'FALSE', False],
            ['NULL', 'FALSE', None],
            ['FALSE', 'NULL', None],
            ['TRUE', 'NULL', None],
            ['NULL', 'TRUE', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} XOR {rhs}").result_set[0][0]
            assert actual_result == expected

    def test72_NOT(self):
        scenarios = [
            ['TRUE', False],
            ['FALSE', True],
            ['NULL', None]
        ]
        for i in range(len(scenarios)):
            b = scenarios[i][0]
            expected = scenarios[i][1]
            actual_result = self.graph.query(f"RETURN NOT {b}").result_set[0][0]
            assert actual_result == expected
    
    def test73_LT(self):
        scenarios = [
            ['1','1', False],
            ['1', '2', True],
            ['2', '1', False],
            ['2', 'NULL', None],
            ['2', '2', False],
            ['1', 'NULL', None],
            ['NULL', '2', None],
            ['NULL', '1', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} < {rhs}").result_set[0][0]
            assert actual_result == expected
    
    def test74_LE(self):
        scenarios = [
            ['1','1', True],
            ['1', '2', True],
            ['2', '1', False],
            ['2', 'NULL', None],
            ['2', '2', True],
            ['1', 'NULL', None],
            ['NULL', '2', None],
            ['NULL', '1', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} <= {rhs}").result_set[0][0]
            assert actual_result == expected

    def test75_EQ(self):
        scenarios = [
            ['1','1', True],
            ['1', '2', False],
            ['2', '1', False],
            ['2', 'NULL', None],
            ['2', '2', True],
            ['1', 'NULL', None],
            ['NULL', '2', None],
            ['NULL', '1', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} = {rhs}").result_set[0][0]
            assert actual_result == expected
    
    def test76_NE(self):
        scenarios = [
            ['1','1', False],
            ['1', '2', True],
            ['2', '1', True],
            ['2', 'NULL', None],
            ['2', '2', False],
            ['1', 'NULL', None],
            ['NULL', '2', None],
            ['NULL', '1', None],
            ['NULL', 'NULL', None]
        ]
        for i in range(len(scenarios)):
            lhs = scenarios[i][0]
            rhs = scenarios[i][1]
            expected = scenarios[i][2]
            actual_result = self.graph.query(f"RETURN {lhs} <> {rhs}").result_set[0][0]
            assert actual_result == expected
    
    def test77_List(self):
        arr = [1, 2.3, '4', True, False, None]
        query = "RETURN [1,2.3,'4',TRUE,FALSE, NULL]"
        actual_result = self.graph.query(query).result_set[0][0]
        if not type(actual_result) is list:
            assert(False)                   # Fail if the record returned is not a list.
        for i in range(len(arr)):
            assert actual_result[i] == arr[i]

    def test78_ListSlice(self):
        arr = [0,1,2,3,4,5,6,7,8,9,10]
        query_to_expected_result = {
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][3]": [[arr[3]]],
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][-3]": [[arr[-3]]],
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][0..3]": [[arr[0:3]]],
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][0..-5]": [[arr[0:-5]]],
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][-5..]": [[arr[-5:]]],
            "RETURN [0,1,2,3,4,5,6,7,8,9,10][..4]": [[arr[:4]]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)
    
    def test79_Range(self):
        query_to_expected_result = {
            "RETURN range(0,10)": [[[i for i in range(11)]]],
            "RETURN range(2,18,3)": [[[i for i in range(2, 18, 3)]]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # a range whose bounds sit at the i64 limits must be rejected
        # cleanly, negating i64::MIN used to crash the server
        queries_with_errors = [
            "RETURN range(0, -9223372036854775808, -1)",
            "RETURN range(0, -9223372036854775807, -1)",
            "RETURN range(-9223372036854775808, 0, 1)",
        ]
        for query in queries_with_errors:
            self.expect_error(query, "Range too large")

        # a zero step is a distinct, equally clean error
        self.expect_error("RETURN range(0, 10, 0)",
                          "step argument to range() can't be 0")
    
    def test80_IN(self):
        query_to_expected_result = {
            "RETURN 3 IN [1,2,3]": [[True]],
            "RETURN 4 IN [1,2,3]": [[False]],
            "RETURN [1,2] IN [1,2,3]": [[False]],
            "RETURN [1,2] IN [[1,2],3]": [[True]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test81_ISNULL(self):
        arr = ["NULL", "1", "1.2", "TRUE", "FALSE", "'string'", "[1,2,3]"]
        for ind, s in enumerate(arr):
            query1 = f'RETURN {s} IS NOT NULL'
            expected1 = [[True]] if ind!=0 else [[False]]
            self.get_res_and_assertEquals(query1, expected1)
            query2 = f'RETURN {s} IS NULL'
            expected2 = [[False]] if ind!=0 else [[True]]
            self.get_res_and_assertEquals(query2, expected2)
    
    def test82_Coalesce(self):
        query_to_expected_result = {
            "RETURN coalesce(1)": [[1]],
            "RETURN coalesce(NULL, 1)": [[1]],
            "RETURN coalesce(NULL, NULL, 500, NULL)": [[500]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

        # coalesce needs at least one argument, as in C
        try:
            self.graph.query("RETURN coalesce()")
            assert not True
        except ResponseError as e:
            assert "Received 0 arguments to function 'coalesce', expected at least 1" in str(e)
    
    def test83_Replace(self):
        query_to_expected_result = {
            "RETURN replace('abcabc', 'a', '00')": [["00bc00bc"]],
            "RETURN replace('abcabc', 'bc', '0')": [["a0a0"]],
            "RETURN replace('abcabc', 'abc', '')": [[""]],
            "RETURN replace('abcabc', 'ab', '')": [["cc"]],
            "RETURN replace('abcabc', '', '0')": [["0a0b0c0a0b0c0"]],
            # test unicode charecters
            # changing half unicode charecter will not change the original string
            "RETURN replace('丁丂七丄丅丆万丈三上', '\xe4', 'X')": [["丁丂七丄丅丆万丈三上"]],
            "RETURN replace('丁丂七丄丅丆万丈三上', '丄', 'X')": [["丁丂七X丅丆万丈三上"]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test84_RandomUUID(self):
        query = "RETURN randomUUID()"
        actual_result = self.graph.query(query).result_set[0][0]
        assert actual_result[8] == '-'
        assert actual_result[13] == '-'
        assert actual_result[14] == '4'
        assert actual_result[18] == '-'
        if not actual_result[19] in ['8', '9', 'a', 'b']:
            assert(False)
        assert actual_result[23] == '-'

    def test85_division_inputs(self):
        # Validate integer dividend division by 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 3 / 0"
        # (error) Division by zero
        query = "RETURN 3 / 0"
        try:
            actual_result = self.graph.query(query)
        except redis.ResponseError as e:
            assert "Division by zero" in str(e)
        
        # Validate floating-point dividend division by 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1.0 / 0"
        # 1) 1) "1.0 / 0"
        # 2) 1) 1) "inf"
        query = "RETURN 1.0 / 0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('inf')

        # Validate negative floating-point dividend division by 0
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN -1.0 / 0"
        # 1) 1) "-1.0 / 0"
        # 2) 1) 1) "-inf"
        query = "RETURN -1.0 / 0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('-inf')

        # Validate integer dividend division by 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1 / 0.0"
        # 1) 1) "1 / 0.0"
        # 2) 1) 1) "inf"
        query = "RETURN 1 / 0.0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('inf')

        # Validate negative integer dividend division by 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN -1 / 0.0"
        # 1) 1) "-1 / 0.0"
        # 2) 1) 1) "-inf"
        query = "RETURN -1 / 0.0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('-inf')

        # Validate floating-point dividend division by 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 1.0 / 0.0"
        # 1) 1) "1.0 / 0.0"
        # 2) 1) 1) "inf"
        query = "RETURN 1.0 / 0.0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('inf')

        # Validate negative floating-point dividend division by 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN -1.0 / 0.0"
        # 1) 1) "-1.0 / 0.0"
        # 2) 1) 1) "-inf"
        query = "RETURN -1.0 / 0.0"
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == float('-inf')

        # Validate floating-point 0.0 divided by floating-point 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0.0 / 0.0"
        # 1) 1) "0.0 / 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN 0.0 / 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate integer 0 divided by floating 0.0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0 / 0.0"
        # 1) 1) "0 / 0.0"
        # 2) 1) 1) "-nan"
        query = "RETURN 0 / 0.0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate floating-point 0.0 divided by integer 0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0.0 / 0"
        # 1) 1) "0.0 / 0"
        # 2) 1) 1) "-nan"
        query = "RETURN 0.0 / 0"
        actual_result = self.graph.query(query)
        assert math.isnan(actual_result.result_set[0][0])

        # Validate integer 0 divided by 0 
        # redis-cli output example:
        # 127.0.0.1:6379> self.GRAPH.QUERY g "RETURN 0 / 0"
        # (error) Division by zero
        query = "RETURN 0 / 0"
        try:
            actual_result = self.graph.query(query)
        except redis.ResponseError as e:
            assert "Division by zero" in str(e)

    def test86_type_mismatch_message(self):
        # A list of queries and errors which are expected to occur with the
        # specified query.
        queries_with_errors = {
            "RETURN tail(1)": "Type mismatch: expected List or Null but was Integer",
            "CREATE (n) RETURN hasLabels(n, 1)": "Type mismatch: expected List but was Integer",
            "CREATE ()-[r:R]->() RETURN hasLabels(r, ['abc', 'def'])": "Type mismatch: expected Node or Null but was Edge",
            "RETURN toBoolean(1.2)": "Type mismatch: expected String, Boolean, Integer, or Null but was Float",
            "RETURN isEmpty(1)": "Type mismatch: expected Map, List, String, or Null but was Integer",
            "CREATE ()-[r:R]->() RETURN toString(r)": "Type mismatch: expected Datetime, Date, Time, Duration, String, Boolean, Integer, Float, Null, or Point but was Edge",
        }
        for query, error in queries_with_errors.items():
            self.expect_error(query, error)

    def test87_typeof(self):
        query_to_expected_result = {
            "RETURN typeOf(NULL)" : [['Null']],
            "RETURN typeOf([1,2])" : [['List']],
            "RETURN typeOf({a: 1})" : [['Map']],
            "RETURN typeOf(point({latitude:1,longitude:2}))" : [['Point']],
            "RETURN typeOf(1), typeOf('1'), typeOf(true)" : [['Integer', 'String', 'Boolean']],
            "MATCH path=({val: 0})-[e:works_with]->({val: 1}) RETURN typeOf(path)" : [['Path']],
            "CREATE (a)-[b:B]->(c) RETURN typeOf(a), typeOf(b), typeOf(c)" : [['Node', 'Edge', 'Node']],
            "CREATE (a:A {x:1, y:'1', z:true}) RETURN typeOf(a.x), typeOf(a.y), typeOf(a.z)" : [['Integer', 'String', 'Boolean']],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test88_in_out_degree(self):
        # clear graph
        self.graph.delete()

        # given the graph (a)
        # in/out degree of 'a' is 0
        self.graph.query("CREATE (a:A)")
        result_set = self.graph.query("MATCH (a:A) RETURN inDegree(a), outDegree(a)").result_set
        in_degree = result_set[0][0]
        out_degree = result_set[0][1]
        assert in_degree == 0
        assert out_degree == 0

        # given the graph: (a)-[:E]->(b)
        # in degree of 'a' is 0
        # out degree of 'a' is 1
        # in degree of 'b' is 1
        # out degree of 'b' is 0
        self.graph.query("MATCH (a:A) CREATE (a)-[:E]->(b:B)")
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a), outDegree(a), inDegree(b), outDegree(b)").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 1
        assert b_in_degree == 1
        assert b_out_degree == 0

        # given the graph (a)-[:E]->(b), (a)-[:E]->(b)
        # in degree of 'a' is 0
        # out degree of 'a' is 2
        # in degree of 'b' is 2
        # out degree of 'b' is 0
        self.graph.query("MATCH (a:A), (b:B) CREATE (a)-[:E]->(b)")
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a), outDegree(a), inDegree(b), outDegree(b)").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 2
        assert b_in_degree == 2
        assert b_out_degree == 0

        # given the graph (a)-[:E]->(b), (a)-[:E]->(b) (a)-[:E0]->(b), (a)-[:E1]->(b)
        # in degree of 'a' is 0
        # out degree of 'a' is 4
        # in degree of 'b' is 4
        # out degree of 'b' is 0
        self.graph.query("MATCH (a:A), (b:B) CREATE (a)-[:E0]->(b), (a)-[:E1]->(b)")
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a), outDegree(a), inDegree(b), outDegree(b)").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 4
        assert b_in_degree == 4
        assert b_out_degree == 0

        # given the graph (a)-[:E]->(b), (a)-[:E]->(b) (a)-[:E0]->(b), (a)-[:E1]->(b)
        # in degree of 'a' for relation 'E' is 0
        # out degree of 'a' for relation 'E' is 2
        # in degree of 'b' for relation 'E' is 2
        # out degree of 'b' for relation 'E' is 0
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a, 'E'), outDegree(a, 'E'), inDegree(b, 'E'), outDegree(b, 'E')").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 2
        assert b_in_degree == 2
        assert b_out_degree == 0

        # given the graph (a)-[:E]->(b), (a)-[:E]->(b) (a)-[:E0]->(b), (a)-[:E1]->(b)
        # in degree of 'a' for relationships 'E0' and 'E1' is 0
        # out degree of 'a' for relationships 'E0' and 'E1' is 2
        # in degree of 'b' for relationships 'E0' and 'E1' is 2
        # out degree of 'b' for relationships 'E0' and 'E1' is 0
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a, 'E0', 'E1'), outDegree(a, 'E0', 'E1'), inDegree(b, 'E0', 'E1'), outDegree(b, 'E0', 'E1')").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 2
        assert b_in_degree == 2
        assert b_out_degree == 0

        # given the graph (a)-[:E]->(b), (a)-[:E]->(b) (a)-[:E0]->(b), (a)-[:E1]->(b)
        # in degree of 'a' for relationships 'E', 'E0' and 'E1' is 0
        # out degree of 'a' for relationships 'E', 'E0' and 'E1' is 4
        # in degree of 'b' for relationships 'E', 'E0' and 'E1' is 4
        # out degree of 'b' for relationships 'E', 'E0' and 'E1' is 0
        result_set = self.graph.query("MATCH (a:A), (b:B) RETURN inDegree(a, 'E', 'E0', 'E1'), outDegree(a, 'E', 'E0', 'E1'), inDegree(b, 'E', 'E0', 'E1'), outDegree(b, 'E', 'E0', 'E1')").result_set
        a_in_degree = result_set[0][0]
        a_out_degree = result_set[0][1]
        b_in_degree = result_set[0][2]
        b_out_degree = result_set[0][3]
        assert a_in_degree == 0
        assert a_out_degree == 4
        assert b_in_degree == 4
        assert b_out_degree == 0

        # in/out degree a none existing relationship type is 0
        result_set = self.graph.query("MATCH (a:A) RETURN inDegree(a, 'none_existing'), outDegree(a, 'none_existing')").result_set
        in_degree = result_set[0][0]
        out_degree = result_set[0][1]
        assert in_degree == 0
        assert out_degree == 0

        # clear graph
        self.graph.delete()

        # given the graph (a)-[:E]->(a)
        # in/out degree of 'a' is 1
        self.graph.query("CREATE (a)-[:E]->(a)")
        result_set = self.graph.query("MATCH (a) RETURN inDegree(a), outDegree(a)").result_set
        in_degree = result_set[0][0]
        out_degree = result_set[0][1]
        assert in_degree == 1
        assert out_degree == 1

        # given the graph (a)-[:R]->(b)
        # out degree of 'a' is 1
        # in degree of 'b' is 1
        self.graph.query("CREATE (a:A)-[:R]->(b:B)")
        queries = [
            """MATCH (a:A) RETURN outdegree(a, 'R')""",
            """MATCH (a:A) RETURN outdegree(a, ['R'])""",
            """MATCH (a:A) RETURN outdegree(a, 'R', 'R')""",
            """MATCH (b:B) RETURN indegree(b, 'R')""",
            """MATCH (b:B) RETURN indegree(b, ['R', 'R'])""",
            """MATCH (b:B) RETURN indegree(b, 'R', 'R')""",
        ]
        for query in queries:
            actual_result = self.graph.query(query)
            assert actual_result.result_set == [[1]]

        # test type mismatch
        queries = [
            """MATCH (a:A) RETURN outdegree(a, a)""",           # node
            """MATCH (a:A) RETURN outdegree(a, [1])""",         # integer
            """MATCH (a:A) RETURN outdegree(a, [1.4])""",       # float
            """MATCH (a:A) RETURN outdegree(a, 'R', 1)""",      # integer after string
            """MATCH (a:A) RETURN outdegree(a, ['R', 1])""",    # integer element in list
            """MATCH (a:A) RETURN outdegree(a, 'R', ['R'])""",  # wrong signature: string and list
            ]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                # Expecting a type error.
                assert "Type mismatch" in str(e)

        # test wrong argument number
        queries = [
            """MATCH (a:A) RETURN outdegree()""",
            """MATCH (a:A) RETURN outdegree(a, ['R'], 'a')""",
            """MATCH (a:A) RETURN outdegree(a, ['R'], ['R'])""",
            """MATCH (b:B) RETURN indegree()""",
            """MATCH (b:B) RETURN indegree(b, ['R'], 'a')""",
            """MATCH (b:B) RETURN indegree(b, ['R'], ['R'])""",
            ]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                # Expecting a type error.
                assert "Received" in str(e)


    def test89_JOIN(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as list RETURN string.join(null, '')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # 2nd arg should be string
        try:
            self.graph.query("RETURN string.join(['HELL','OW'], 2)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String but was Integer" in str(e)

        # Test without input argument
        try:
            query = """RETURN string.join()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'string.join', expected at least 1" in str(e)

        # Test with 3 input argument
        try:
            query = """RETURN string.join(['HELL','OW'], ' ', '')"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 3 arguments to function 'string.join', expected at most 2" in str(e)

        # list args should be string
        try:
            self.graph.query("RETURN string.join(['HELL', 2], ' ')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String but was Integer" in str(e)

        # list args should be string
        try:
            self.graph.query("RETURN string.join(['HELL', 'OW', 2, 'now'], ' ')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String but was Integer" in str(e)

        # list args should be string
        try:
            self.graph.query("RETURN string.join([3, 'OW', 'now'], ' ')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String but was Integer" in str(e)

        ### Test valid inputs ###
        expected_result = ['HELLOW']
        query = """RETURN string.join(['HELL','OW'])"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['HELL OW']
        query = """RETURN string.join(['HELL','OW'], ' ')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['HELL']
        query = """RETURN string.join(['HELL'], ' ')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['HELL OW NOW']
        query = """RETURN string.join(['HELL','OW', 'NOW'], ' ')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # join overflow
        q = """UNWIND RANGE(0, 10000000) as x
               WITH collect('looooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooong string') as list
               RETURN string.join(list, 'loooooooooooooooooooooooooooooooooooooooooonggggggggggggggggggggggggggggggggggggggggggggggggggggg delimiterrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr')
               """
        try:
            result = self.graph.query(q)
            assert not True
        except ResponseError as e:
            assert "String overflow" in str(e)

        # join empty list
        queries = ["RETURN string.join([])",
                   "RETURN string.join([], '|')"]

        for q in queries:
            actual_result = self.graph.query(q).result_set[0][0]
            # expecting an empty string
            assert actual_result == ""

    def test90_size(self):
        query_to_expected_result = {
            "RETURN size(NULL)" : [[None]],
            "RETURN size('abcd')" : [[4]],
            "RETURN size('丁丂七丄丅丆万丈三上')" : [[10]]
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test91_MATCHREGEX(self):
        # NULL input should return empty list
        expected_result = [[]]
        query = """WITH NULL as string RETURN string.matchRegEx(null, "bla")"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # NULL input should return empty list
        expected_result = [[]]
        query = """WITH NULL as string RETURN string.matchRegEx("bla", null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test invalid regex
        try:
            query = """RETURN string.matchRegEx('aa', '?')"""
            actual_result = self.graph.query(query)
        except ResponseError as e:
            assert "Invalid regex" in str(e)

        # 1st arg should be string
        try:
            self.graph.query("RETURN string.matchRegEx(2, 'bla')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String or Null but was Integer" in str(e)

        # 2nd arg should be string
        try:
            self.graph.query("RETURN string.matchRegEx('bla', 2)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String or Null but was Integer" in str(e)

        # Test without input argument
        try:
            query = """RETURN string.matchRegEx()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'string.matchRegEx', expected at least 2" in str(e)

        # Test with 3 input argument
        try:
            query = """RETURN string.matchRegEx('bla', 'dsds', '')"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 3 arguments to function 'string.matchRegEx', expected at most 2" in str(e)

        ### Test valid inputs ###
        expected_result = [[['<header h1>txt1</header>', 'h1', 'txt1']]]
        query = """RETURN string.matchRegEx('blabla <header h1>txt1</header>', '<header (\\w+)>(\\w+)</header>')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['<header h1>txt1</header>', 'h1', 'txt1'], ['<header h2>txt2</header>', 'h2', 'txt2']]]
        query = """RETURN string.matchRegEx('blabla <header h1>txt1</header> blabla <header h2>txt2</header>', '<header (\\w+)>(\\w+)</header>')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['?']]]
        query = """RETURN string.matchRegEx('?', '\\\\?')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['a'], ['a']]]
        query = """RETURN string.matchRegEx('aba', 'a')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[]]
        query = """RETURN string.matchRegEx('', 'a')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[]]
        query = """RETURN string.matchRegEx('bla', '(bla)(bal)')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['bla9', 'bla']]]
        query = """RETURN string.matchRegEx('bla9', '(bla)[(bal)9]')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['bla9', 'bla']]]
        query = """RETURN string.matchRegEx('bla9', '(bla)[(bal)9]')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = [[['😉']]]
        query = """RETURN string.matchRegEx('😉', '😉')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # proof for Avi that I need to change the parser
        #expected_result = [[[]]]
        #query = """RETURN string.matchRegEx('aa', '(?:\\?)')"""
        #actual_result = self.graph.query(query)
        #self.env.assertEqual(actual_result.result_set[0], expected_result)

    def test92_REPLACEREGEX(self):
        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as string RETURN string.replaceRegEx(null, "bla")"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as string RETURN string.replaceRegEx("bla", null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # NULL input should return NULL
        expected_result = [None]
        query = """WITH NULL as string RETURN string.replaceRegEx("bla", "bla", null)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        # test invalid regex
        try:
            query = """RETURN string.replaceRegEx('aa', '?')"""
            actual_result = self.graph.query(query)
        except ResponseError as e:
            assert "Invalid regex" in str(e)

        # 1st arg should be string
        try:
            self.graph.query("RETURN string.replaceRegEx(2, 'bla')")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String or Null but was Integer" in str(e)

        # 2nd arg should be string
        try:
            self.graph.query("RETURN string.replaceRegEx('bla', 2)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String or Null but was Integer" in str(e)

        # 3rd arg should be string
        try:
            self.graph.query("RETURN string.replaceRegEx('bla', 'bla', 2)")
            assert False
        except ResponseError as e:
            assert "Type mismatch: expected String or Null but was Integer" in str(e)

        # Test without input argument
        try:
            query = """RETURN string.replaceRegEx()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 0 arguments to function 'string.replaceRegEx', expected at least 2" in str(e)

        # Test with 4 input argument
        try:
            query = """RETURN string.replaceRegEx('bla', 'dsds', 'fdsf', '')"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Received 4 arguments to function 'string.replaceRegEx', expected at most 3" in str(e)

        ### Test valid inputs ###
        expected_result = ['blabla hellow']
        query = """RETURN string.replaceRegEx('blabla <header h1>txt1</header>', '<header (\\w+)>(\\w+)</header>', 'hellow')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['blabla hellow blabla hellow']
        query = """RETURN string.replaceRegEx('blabla <header h1>txt1</header> blabla <header h2>txt2</header>', '<header (\\w+)>(\\w+)</header>', 'hellow')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['m']
        query = """RETURN string.replaceRegEx('?', '\\\\?', 'm')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['ac']
        query = """RETURN string.replaceRegEx('abc', '[b]')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['a55c']
        query = """RETURN string.replaceRegEx('abc', '[b]', '55')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['ac']
        query = """RETURN string.replaceRegEx('abc', '[b]', '')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['ac']
        query = """RETURN string.replaceRegEx('abcb', '[b]', '')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['']
        query = """RETURN string.replaceRegEx('', '[b]', 'bla')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['']
        query = """RETURN string.replaceRegEx('', '[b]', 'bla')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['blablala']
        query = """RETURN string.replaceRegEx('bbla', '[b]', 'bla')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

        expected_result = ['bl😀a']
        query = """RETURN string.replaceRegEx('bl😉a', '😉', '😀')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0] == expected_result

    def test93_overflow(self):
        # Test integer overflow caused by string to long conversion
        queries_with_errors = {
            "RETURN 10000000000000000000000" : "Integer overflow '10000000000000000000000'",
            "RETURN -10000000000000000000000" : "Integer overflow '-10000000000000000000000'",
            "RETURN 9223372036854775808" : "Integer overflow '9223372036854775808'",
            "RETURN -9223372036854775809" : "Integer overflow '-9223372036854775809'",
        }
        for query, error in queries_with_errors.items():
            self.expect_error(query, error)

        # Test valid queries
        query_to_expected_result = {
            "RETURN 10^-324" : [[0]],
            "RETURN pow(10,-324)" : [[0]],
            "RETURN 10^+324" : [[float('inf')]],
            "RETURN pow(10,324)" : [[float('inf')]],
            "RETURN 0.5 + pow(10,-324)" : [[0.5]],
            "RETURN pow(100,200), 5" : [[float('inf'), 5]],
            "RETURN 9223372036854775807" : [[9223372036854775807]],
            "RETURN -9223372036854775808" : [[-9223372036854775808]],
            # "RETURN abs(-9223372036854775808)" : [[-9223372036854775808]],
        }
        for query, expected_result in query_to_expected_result.items():
            self.get_res_and_assertEquals(query, expected_result)

    def test94_vector(self):
        # Test invalid inputs
        err_msg = "vecf32 expects an array of numbers"
        queries_with_errors = [
                "RETURN vecf32([1.2, 'a'])",
                "RETURN vecf32([1.2, NULL])",
                "RETURN vecf32([1.2, true])",
                "RETURN vecf32([1.2, []])",
                "RETURN vecf32([1.2, {a:2}])",
                "RETURN vecf32([1.2, point({latitude:1,longitude:2})])",
                "RETURN vecf32([1.2, vecf32([1])])",
        ]

        for q in queries_with_errors:
            self.expect_error(q, err_msg)

    # REMOVED: test95_prev - prev() function has been removed
    # def test95_prev(self):
    #     res = self.graph.query("UNWIND range(1, 5) AS x RETURN prev(x)")
    #     self.env.assertEqual(res.result_set, [[None], [1], [2], [3], [4]])
    #
    #     res = self.graph.query("UNWIND range(1, 5) AS x RETURN prev(prev(x))")
    #     self.env.assertEqual(res.result_set, [[None], [None], [1], [2], [3]])
    #
    #     res = self.graph.query("UNWIND range(1, 5) AS x RETURN prev(tostring(x) + tostring(x))")
    #     self.env.assertEqual(res.result_set, [[None], ['11'], ['22'], ['33'], ['44']])

    def test95_constant_argument_functions_evaluate_once_per_batch(self):
        # A scalar function whose every argument is one value shared by the
        # whole batch is called once and broadcast, instead of once per row.
        # The saving composes down a chain — in
        # `split(replace(trim(...), ...), ...)` each call hands the next a
        # shared value — so these check the answers are unchanged, per row and
        # in aggregate, for the shapes that fold.
        q = "UNWIND range(0, 4) AS i RETURN i, split(replace(trim('  a,b,c  '), ',', ';'), ';') AS v"
        res = self.graph.query(q)
        assert [r[0] for r in res.result_set] == [0, 1, 2, 3, 4]
        for r in res.result_set:
            assert r[1] == ['a', 'b', 'c']

        # Folded into an aggregate, and mixed with a per-row value so the
        # broadcast has to line up with real columns rather than replace them.
        res = self.graph.query(
            "UNWIND range(0, 99) AS i RETURN count(split('a;b;c', ';')), sum(i)")
        assert res.result_set == [[100, 4950]]
        res = self.graph.query(
            "UNWIND range(0, 3) AS i RETURN i + size(split('a;b;c', ';')) AS n ORDER BY n")
        assert [r[0] for r in res.result_set] == [3, 4, 5, 6]

        # Nested one level under a function that does vary per row.
        res = self.graph.query(
            "UNWIND ['x', 'y'] AS s RETURN s + toUpper(trim(' q ')) AS v ORDER BY v")
        assert [r[0] for r in res.result_set] == ['xQ', 'yQ']

    def test96_non_deterministic_functions_are_not_folded(self):
        # The behaviour that makes test95 safe: a volatile function still
        # varies per row. What stops these being folded is that they take no
        # arguments, so there is nothing constant to fold from — not the
        # `non_deterministic` flag, which is a second guard for volatile
        # functions that might later take one. These pin the observable
        # property; removing either guard alone does not move them, and that
        # is worth knowing rather than assuming.
        res = self.graph.query("UNWIND range(1, 200) AS i RETURN count(DISTINCT rand()) AS n")
        assert res.result_set[0][0] > 150

        res = self.graph.query("UNWIND range(1, 200) AS i RETURN count(DISTINCT randomUUID()) AS n")
        assert res.result_set[0][0] == 200

        # Two independent draws in one row must not collapse into each other.
        res = self.graph.query(
            "UNWIND range(1, 50) AS i WITH i WHERE rand() = rand() RETURN count(*) AS n")
        assert res.result_set[0][0] == 0

        # `toString` of a random value is a deterministic function over a
        # non-deterministic argument: the argument column is not scalar, so the
        # outer call cannot fold either.
        res = self.graph.query(
            "UNWIND range(1, 200) AS i RETURN count(DISTINCT toString(randomUUID())) AS n")
        assert res.result_set[0][0] == 200

    def test97_folded_calls_keep_their_errors_and_empty_batches(self):
        # Evaluating once must not move when an error is raised. A bad constant
        # argument still fails the query...
        try:
            self.graph.query("UNWIND range(0, 9) AS i RETURN split(1, 2)")
            assert False
        except Exception as e:
            assert "Type mismatch" in str(e)

        # ...and a batch with no rows still raises nothing. Operators drop
        # empty batches before any expression is evaluated, so this holds with
        # or without the row-count guard inside the fold; it is pinned because
        # it is the behaviour callers depend on, whichever layer provides it.
        res = self.graph.query("UNWIND [] AS i RETURN split(1, 2)")
        assert res.result_set == []
        res = self.graph.query("MATCH (n:NoSuchLabel) RETURN split(1, 2)")
        assert res.result_set == []

    def test98_exists_unbound_variables(self):
        # exists() over a traversal pattern referencing unbound variables,
        # reusing the same relationship variable in both patterns, used to
        # dereference unresolved entities and crash the server
        q = "RETURN exists( (n0)-[r1]-(n1), (n1)-[r1]-(n0) ) AS has_path"
        self.expect_error(q, "'n0' not defined")

        # a traversal pattern is not a valid exists() argument at all,
        # whether or not its variables resolve
        q = "RETURN exists( (n0)-[r1]-(n1) )"
        self.expect_error(q,
            "traversal patterns are not allowed as arguments to exists()")

        q = "MATCH (a) RETURN exists( (a)-[r1]-(n1) )"
        self.expect_error(q,
            "traversal patterns are not allowed as arguments to exists()")

        # the server is still responsive
        assert self.graph.query("RETURN 1").result_set == [[1]]

    # Integer / Integer is exact (not routed through double as C does), and
    # i64::MIN / -1 is an overflow error instead of wrapping. Differences from
    # C above 2^53 are intentional (#3242); the overflow is #3205.
    def test99_integer_division_is_exact(self):
        cases = [
            ("9007199254740993 / 1", 9007199254740993),
            ("9007199254740993 / 3", 3002399751580331),
            ("123456789012345678 / 10", 12345678901234567),
            ("1000000000000000001 / 7", 142857142857142857),
            ("9223372036854775807 / 2", 4611686018427387903),
            ("-9223372036854775807 / 1", -9223372036854775807),
            ("4611686018427387903 / 4611686018427387904", 0),
            ("(9007199254740993 / 3) * 3 + 9007199254740993 % 3", 9007199254740993),
            ("-9007199254740993 / 2", -4503599627370496),
            ("-7 / 2", -3),
            ("7 / -2", -3),
            ("-7 % 2", -1),
            # not an overflow: the quotient fits
            ("-9223372036854775807 / -1", 9223372036854775807),
            ("(-9223372036854775807 - 1) / 1", -9223372036854775808),
            # the remainder is representable and stays 0
            ("(-9223372036854775807 - 1) % -1", 0),
        ]
        for expr, expected in cases:
            res = self.graph.query(f"RETURN {expr}")
            assert res.result_set == [[expected]], expr

        # the same values through the vectorised (per-row) path
        res = self.graph.query(
            "UNWIND [9007199254740993, 123456789012345678, 9223372036854775807] AS x "
            "RETURN x / 1, x / 10, x % 10")
        assert res.result_set == [
            [9007199254740993, 900719925474099, 3],
            [123456789012345678, 12345678901234567, 8],
            [9223372036854775807, 922337203685477580, 7]]

        # i64::MIN / -1 does not fit in an Integer
        queries = [
            "RETURN -9223372036854775808 / -1",
            "RETURN (-9223372036854775807 - 1) / -1",
            "UNWIND [1, -9223372036854775807 - 1] AS x RETURN x / -1",
            "UNWIND [-9223372036854775807 - 1] AS x UNWIND [-1] AS y RETURN x / y",
        ]
        for q in queries:
            try:
                self.graph.query(q)
                assert False, q
            except redis.ResponseError as e:
                assert "integer overflow in division" in str(e)

        # the server is still responsive
        assert self.graph.query("RETURN 1").result_set == [[1]]

    # Scalar, string and numeric functions and operators, checked against Python's
    # own arithmetic and string operations. Every query goes through
    # common.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_return_values(self):
        res = query(self.checked_graph, "RETURN null")
        assert res.result_set == [[None]]

        for b in [True, False]:
            res = query(self.checked_graph, f"RETURN {b}")
            assert res.result_set == [[1 if b else 0]]

        for i in range(0, 100):
            for sign in ["", "-", "- ", "+", "+ "]:
                res = query(self.checked_graph, f"RETURN {sign}{i}")
                assert res.result_set == [[eval(f"{sign}{i}")]]

                res = query(self.checked_graph, f"RETURN {sign}{i / 10.0}")
                assert res.result_set == [[eval(f"{sign}{i / 10.0}")]]

                # test number in hex format 0x...
                n = hex(i)
                res = query(self.checked_graph, f"RETURN {sign}{n}")
                assert res.result_set == [[eval(f"{sign}{n}")]]

                # Test engineering notation
                eng_notation = f"{sign}{i / 10.0:e}"
                res = query(self.checked_graph, f"RETURN {eng_notation} AS literal")
                assert res.result_set == [[eval(f"{eng_notation}")]]

        # Test specific cases
        res = query(self.checked_graph, "RETURN .5 AS literal")
        assert res.result_set == [[0.5]]

        res = query(self.checked_graph, "RETURN -.5 AS literal")
        assert res.result_set == [[-0.5]]

        res = query(self.checked_graph, "RETURN 1e-3 AS literal")
        assert res.result_set == [[0.001]]

        res = query(self.checked_graph, "RETURN -1e3 AS literal")
        assert res.result_set == [[-1000.0]]

        res = query(self.checked_graph, "RETURN 'Avi'")
        assert res.result_set == [["Avi"]]

        res = query(self.checked_graph, "RETURN []")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "RETURN ['Avi', [1, 2]]")
        assert res.result_set == [[["Avi", [1, 2]]]]

        res = query(self.checked_graph, "RETURN {}")
        assert res.result_set == [[{}]]

        res = query(self.checked_graph, "RETURN {a: 'Avi', b: 42}")
        assert res.result_set == [[{"a": "Avi", "b": 42}]]

        res = query(self.checked_graph, "WITH 1 AS a, 'Avi' AS b RETURN b, a")
        assert res.result_set == [["Avi", 1]]

        query_exception(self.checked_graph, "RETURN 0/0 AS a", "Division by zero")

        query_exception(self.checked_graph, "RETURN 1/0 AS a", "Division by zero")

        res = query(self.checked_graph, "RETURN 0.0/0.0 AS a")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN 0.1/0.0 AS a")
        assert res.result_set == [[float("inf")]]

        res = query(self.checked_graph, "RETURN 0.0/0 AS a")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN 0.1/0 AS a")
        assert res.result_set == [[float("inf")]]

        res = query(self.checked_graph, "RETURN 0/0.0 AS a")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN 1/0.0 AS a")
        assert res.result_set == [[float("inf")]]

    def test_numerical_bases(self):
        for i in range(0, 100):
            for sign in ["", "-", "- ", "+", "+ "]:
                n = oct(i)
                res = query(self.checked_graph, f"RETURN {sign}{n}")
                assert res.result_set == [[eval(f"{sign}{n}")]]

                n = bin(i)
                res = query(self.checked_graph, f"RETURN {sign}{n}")
                assert res.result_set == [[eval(f"{sign}{n}")]]

    def test_operators(self):
        for op in ["and", "or"]:
            for a in [True, False]:
                for b in [True, False]:
                    res = query(self.checked_graph, f"RETURN {a} {op} {b}")
                    assert res.result_set == [[1 if eval(f"{a} {op} {b}") else 0]]

        for op1 in ["and", "or"]:
            for op2 in ["and", "or"]:
                for a in [True, False]:
                    for b in [True, False]:
                        for c in [True, False]:
                            res = query(self.checked_graph, f"RETURN {a} {op1} {b} {op2} {c}")
                            assert res.result_set == [
                                [1 if eval(f"{a} {op1} {b} {op2} {c}") else 0]
                            ]

        for a in [True, False]:
            for b in [True, False]:
                res = query(self.checked_graph, f"RETURN {a} = {b}")
                assert res.result_set == [[1 if a == b else 0]]

        for a in range(-10, 10):
            for b in range(-10, 10):
                res = query(self.checked_graph, f"RETURN {a} = {b}")
                assert res.result_set == [[1 if a == b else 0]]

        for a in range(-10, 10):
            for b in range(-10, 10):
                res = query(self.checked_graph, f"RETURN {a} + {b}")
                assert res.result_set == [[a + b]]

                res = query(self.checked_graph, f"RETURN {a} * {b}")
                assert res.result_set == [[a * b]]

                if a != 0:
                    res = query(self.checked_graph, f"RETURN {a} ^ {b}")
                    assert res.result_set == [[float("{:.15g}".format(pow(a, b)))]]

                if a >= 0 and b > 0:
                    res = query(self.checked_graph, f"RETURN {a} % {b}")
                    assert res.result_set == [[a % b]]

                res = query(self.checked_graph, f"RETURN {a} + {b} * ({a} + {b})")
                assert res.result_set == [[a + b * (a + b)]]

        for op1 in ["+", "-", "*", "/", "%"]:
            for op2 in ["+", "-", "*", "/", "%"]:
                for op3 in ["+", "-", "*", "/", "%"]:
                    for op4 in ["+", "-", "*", "/", "%"]:
                        for n1 in [2, 2.0]:
                            for n2 in [4, 4.0]:
                                for n3 in [8, 8.0]:
                                    for n4 in [16, 16.0]:
                                        for n5 in [32, 32.0]:
                                            res = query(self.checked_graph, 
                                                f"RETURN {n1} {op1} {n2} {op2} {n3} {op3} {n4} {op4} {n5}"
                                            )
                                            assert res.result_set == [
                                                [
                                                    eval(
                                                        f"CustomNumber({n1}) {op1} CustomNumber({n2}) {op2} CustomNumber({n3}) {op3} CustomNumber({n4}) {op4} CustomNumber({n5})"
                                                    ).value
                                                ]
                                            ]

        for i, a in enumerate([True, 1, "Avi", [1]]):
            res = query(self.checked_graph, f"RETURN {{a0: true, a1: 1, a2: 'Avi', a3: [1]}}.a{i}")
            assert res.result_set == [[a]]

            res = query(self.checked_graph, f"RETURN {{a: {{a0: true, a1: 1, a2: 'Avi', a3: [1]}}}}.a.a{i}")
            assert res.result_set == [[a]]

        for a in range(5):
            res = query(self.checked_graph, f"RETURN [][{a}]")
            assert res.result_set == [[None]]

            res = query(self.checked_graph, f"RETURN [0, 1, 2, 3, 4][{a}]")
            assert res.result_set == [[[0, 1, 2, 3, 4][a]]]

            res = query(self.checked_graph, f"RETURN [[0, 1, 2, 3, 4]][0][{a}]")
            assert res.result_set == [[[0, 1, 2, 3, 4][a]]]

        res = query(self.checked_graph, f"UNWIND [NULL, true, false, 1, 'Avi', [], {{}}] AS x RETURN x IS NULL")
        assert res.result_set == [
            [True],
            [False],
            [False],
            [False],
            [False],
            [False],
            [False],
        ]

    def test_toInteger_parameters(self):
        # test23_toInteger passes these as literals; here they come in as
        # parameters
        for v in [None, ""]:
            res = query(self.checked_graph, "RETURN toInteger($p)", params={"p": v})
            assert res.result_set == [[None]]

        for v in [True, False]:
            res = query(self.checked_graph, "RETURN toInteger($p)", params={"p": v})
            assert res.result_set == [[int(float(v))]]

    @given(st.integers(-100, 100)) # | st.decimals(-100, 100, places=13))
    def test_prop_toInteger(self, x):
        x = float(x) if isinstance(x, Decimal) else x
        res = query(self.checked_graph, f"RETURN toInteger({x}), toInteger('{x}')")
        if isinstance(x, float):
            assert res.result_set == [[int(math.floor(x)), int(math.floor(x))]]
        else:
            assert res.result_set == [[int(x), int(x)]]

    def test_literals(self):
        for i in range(-100, 101):
            hex_representation = hex(i)
            res = query(self.checked_graph, f"RETURN {hex_representation} AS literal")
            assert res.result_set == [[i]]

        # octal representation with leading zero, old format
        res = query(self.checked_graph, "RETURN 02613152366 AS literal")
        assert res.result_set == [[372036854]]

        res = query(self.checked_graph, "RETURN .2 AS literal")
        assert res.result_set == [[0.2]]

        res = query(self.checked_graph, "RETURN -.2 AS literal")
        assert res.result_set == [[-0.2]]

    @given(st.none() | text_st, st.none() | text_st)
    def test_split(self, a, b):
        res = query(self.checked_graph, "RETURN split($a, $b)", params={"a": a, "b": b})
        if a is None or b is None:
            assert res.result_set == [[None]]
        elif b == "":
            if a == "":
                assert res.result_set == [[[""]]]
            else:
                assert res.result_set == [[list(a)]]
        else:
            if a == "":
                assert res.result_set == [[[""]]]
            else:
                assert res.result_set == [[a.split(b) if a else []]]

    @given(st.none() | text_st)
    def test_letter_casing(self, a):
        res = query(self.checked_graph, "RETURN toUpper($a)", params={"a": a})
        assert res.result_set == [[a.upper() if a is not None else None]]

    def test_add(self):
        res = query(self.checked_graph, "RETURN null + 1 AS name")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN 1 + null AS name")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN 9223372036854775807 + 2 AS name")
        assert res.result_set == [[-9223372036854775807]]

        res = query(self.checked_graph, "RETURN 1 + 1 AS name")
        assert res.result_set == [[2]]

        res = query(self.checked_graph, "RETURN 1.0 + 1.0 AS name")
        assert res.result_set == [[2.0]]

        res = query(self.checked_graph, "RETURN 1.1 + 1 AS name")
        assert res.result_set == [[2.1]]

        res = query(self.checked_graph, "RETURN 1 + 1.1 AS name")
        assert res.result_set == [[2.1]]

        res = query(self.checked_graph, "RETURN [1] + [1] AS name")
        assert res.result_set == [[[1, 1]]]

        res = query(self.checked_graph, "RETURN [1] + 1 AS name")
        assert res.result_set == [[[1, 1]]]

        res = query(self.checked_graph, "RETURN [] + 1 AS name")
        assert res.result_set == [[[1]]]

        res = query(self.checked_graph, "RETURN 'a' + [1, 2 ,3] AS name")
        assert res.result_set == [[["a", 1, 2, 3]]]

        res = query(self.checked_graph, "RETURN 'a' + 'b' + 'c' AS name")
        assert res.result_set == [["abc"]]

        res = query(self.checked_graph, "RETURN 'a' + 'b' + 1 AS name")
        assert res.result_set == [["ab1"]]

        res = query(self.checked_graph, "RETURN 'a' + 'b' + 0.100000 AS name")
        assert res.result_set == [["ab0.100000"]] or res.result_set == [["ab0.1"]]

        res = query(self.checked_graph, "RETURN 'a' + True AS name")
        assert res.result_set == [["atrue"]]

        query_exception(self.checked_graph, "RETURN {} + 1 AS name", "Cannot merge a map with a non-map value")

    @given(st.none() | text_st, st.none() | text_st)
    def test_starts_with(self, a, b):
        res = query(self.checked_graph, "RETURN $a STARTS WITH $b", params={"a": a, "b": b})
        assert res.result_set == [
            [a.startswith(b) if a is not None and b is not None else None]
        ]

    @given(st.none() | text_st, st.none() | text_st)
    def test_ends_with(self, a, b):
        res = query(self.checked_graph, "RETURN $a ENDS WITH $b", params={"a": a, "b": b})
        assert res.result_set == [
            [a.endswith(b) if a is not None and b is not None else None]
        ]

    @given(st.none() | text_st, st.none() | text_st)
    def test_contains(self, a, b):
        res = query(self.checked_graph, "RETURN $a CONTAINS $b", params={"a": a, "b": b})
        assert res.result_set == [[b in a if a is not None and b is not None else None]]

    @given(st.none() | text_st, st.none() | text_st, st.none() | text_st)
    def test_replace(self, a, b, c):
        res = query(self.checked_graph, "RETURN replace($a, $b, $c)", params={"a": a, "b": b, "c": c})
        assert res.result_set == [
            [a.replace(b, c) if a is not None and b is not None and c is not None else None]
        ]

    def test_regex_matches(self):
        res = query(self.checked_graph, "RETURN 'abc' =~ 'a.*' AS result")
        assert res.result_set == [[True]]

        res = query(self.checked_graph, "RETURN 'abc' =~ 'd.*' AS result")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN 'abc' =~ 'a.*c' AS result")
        assert res.result_set == [[True]]

        res = query(self.checked_graph, "RETURN 'abc' =~ 'a.*d' AS result")
        assert res.result_set == [[False]]

        res = query(self.checked_graph, "RETURN 'abc' =~ '^a.*c$' AS result")
        assert res.result_set == [[True]]

        res = query(self.checked_graph, "RETURN 'abc' =~ '^d.*c$' AS result")
        assert res.result_set == [[False]]

        # Null handling
        res = query(self.checked_graph, "RETURN null =~ 'a.*' AS result")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN 'abc' =~ null AS result")
        assert res.result_set == [[None]]

    @given(st.none() | text_st, st.none() | st.integers(-10, 10))
    def test_left(self, a, b):
        if a is None:
            res = query(self.checked_graph, "RETURN left($a, $b)", params={"a": a, "b": b})
            assert res.result_set == [[None]]
        elif b is None or b < 0:
            query_exception(self.checked_graph, 
                "RETURN left($a, $b)",
                "length must be a non-negative integer",
                params={"a": a, "b": b},
            )
        else:
            res = query(self.checked_graph, "RETURN left($a, $b)", params={"a": a, "b": b})
            assert res.result_set == [[a[:b]]]

    @given(st.none() | text_st)
    def test_ltrim(self, a):
        res = query(self.checked_graph, "RETURN ltrim($a)", params={"a": a})
        assert res.result_set == [[a.lstrip(" ") if a is not None else None]]

    @given(st.none() | text_st, st.none() | st.integers(-10, 10))
    def test_right(self, a, b):
        if a is None:
            res = query(self.checked_graph, "RETURN right($a, $b)", params={"a": a, "b": b})
            assert res.result_set == [[None]]
        elif b is None or b < 0:
            query_exception(self.checked_graph, 
                "RETURN right($a, $b)",
                "length must be a non-negative integer",
                params={"a": a, "b": b},
            )
        else:
            res = query(self.checked_graph, "RETURN right($a, $b)", params={"a": a, "b": b})
            assert res.result_set == [[a[-b:] if b > 0 else ""]]

    @given(st.none() | text_st, st.integers(-10, 10), st.none() | st.integers(-10, 10))
    def test_substring(self, a, b, c):
        q = "RETURN substring($a, $b)" if c is None else "RETURN substring($a, $b, $c)"
        if a is None:
            res = query(self.checked_graph, q, params={"a": a, "b": b, "c": c})
            assert res.result_set == [[None]]
        elif b < 0:
            query_exception(self.checked_graph, 
                q, "start must be a non-negative integer", params={"a": a, "b": b, "c": c}
            )
        elif b >= len(a):
            res = query(self.checked_graph, q, params={"a": a, "b": b, "c": c})
            assert res.result_set == [[a[b : (b + c if c is not None else None)]]]
        elif c is not None and c < 0:
            query_exception(self.checked_graph, 
                q, "length must be a non-negative integer", params={"a": a, "b": b, "c": c}
            )
        else:
            res = query(self.checked_graph, q, params={"a": a, "b": b, "c": c})
            assert res.result_set == [[a[b : (b + c if c is not None else None)]]]

    @given(st.lists(text_st), text_st)
    def test_string_join(self, a, b):
        q = "RETURN string.join($a, $b)" if b else "RETURN string.join($a)"
        if a is None:
            res = query(self.checked_graph, q, params={"a": a, "b": b})
            assert res.result_set == [[None]]
        else:
            res = query(self.checked_graph, q, params={"a": a, "b": b})
            assert res.result_set == [[(b if b else "").join(a)]]

    def test_string_match_regex(self):
        res = query(self.checked_graph, "RETURN string.matchRegEx(null, null) AS name")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "RETURN string.matchRegEx('foo bar', null) AS name")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "RETURN string.matchRegEx(null, '.*') AS name")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "RETURN string.matchRegEx('foo bar', '.*') AS name")
        assert res.result_set == [[[["foo bar"]]]]

        res = query(self.checked_graph, "RETURN string.matchRegEx('foo bar', '[a-z]+\\s+[a-z]+') AS name")
        assert res.result_set == [[[["foo bar"]]]]

        ## multiple groups
        res = query(self.checked_graph, "RETURN string.matchRegEx('foo bar', '([a-z]+)\\s+([a-z]+)') AS name")
        assert res.result_set == [[[["foo bar", "foo", "bar"]]]]

    def test_string_replace_regex(self):
        # the replacement is copied literally, as C does: `$` is never a group reference
        cases = [
            ("foo-bar baz-qux", "(?<first>[a-z]+)-(?<last>[a-z]+)", "$first $last", "$first $last $first $last"),  # named groups: Rust-only syntax
            ("foo-bar baz-qux", "([a-z]+)-([a-z]+)", "$1 $2", "$1 $2 $1 $2"),
            ("foo-bar baz-qux", "([a-z]+)-([a-z]+)", "${1}_${2}", "${1}_${2} ${1}_${2}"),
            ("foo-bar baz-qux", "(\\w+)-(\\w+)", "${1}_${2}", "${1}_${2} ${1}_${2}"),
            ("123", "(\\w+)-(\\w+)", "${1}_${2}", "123"),
            # issue #2929
            ("price: X", "X", "$5", "price: $5"),
            ("abc", "b", "$0x", "a$0xc"),
            ("abc", "b", "[$0]", "a[$0]c"),
            ("a-b", "(a)-(b)", "$2$1", "$2$1"),
            ("x", "x", "$$", "$$"),
            ("a1b2", "[0-9]", "$&", "a$&b$&"),
        ]
        for text, pattern, repl, expected in cases:
            res = query(self.checked_graph, 
                "RETURN string.replaceRegEx($t, $p, $r) AS name",
                params={"t": text, "p": pattern, "r": repl},
            )
            assert res.result_set == [[expected]], (text, pattern, repl)
            # bind-time compiled path (literal pattern/replacement)
            lit = lambda x: "'" + x.replace("\\", "\\\\") + "'"
            res = query(self.checked_graph, 
                f"RETURN string.replaceRegEx({lit(text)}, {lit(pattern)}, {lit(repl)}) AS name"
            )
            assert res.result_set == [[expected]], (text, pattern, repl)

        ## broken regex
        query_exception(self.checked_graph, 
            "RETURN string.replaceRegEx('foo bar', '**', 'a') AS name", "Invalid regex"
        )

    @given(st.none() | st.integers(-100, 100) | st.decimals(-100, 100, places=13))
    def test_abs(self, a):
        a = float(a) if isinstance(a, Decimal) else a
        res = query(self.checked_graph, "RETURN abs($a)", params={"a": a})
        assert res.result_set == [[abs(a) if a is not None else None]]

    @given(st.none() | st.integers(-100, 100) | st.decimals(-100, 100, places=13))
    def test_ceil(self, a):
        a = float(a) if isinstance(a, Decimal) else a
        res = query(self.checked_graph, "RETURN ceil($a)", params={"a": float(a) if a is not None else None})
        assert res.result_set == [[math.ceil(a) if a is not None else None]]

    def test_e(self):
        res = query(self.checked_graph, "RETURN e()")
        assert res.result_set == [[2.71828182845905e0]]

    def test_exp(self):
        res = query(self.checked_graph, "RETURN exp(1) AS name")
        assert res.result_set == [[2.71828182845905]]

        res = query(self.checked_graph, "RETURN exp(0) AS name")
        assert res.result_set == [[1]]

        res = query(self.checked_graph, "RETURN exp(-1) AS name")
        assert res.result_set == [[0.367879441171442]]

        res = query(self.checked_graph, "RETURN exp(-1.0) AS name")
        assert res.result_set == [[0.367879441171442]]

        res = query(self.checked_graph, "RETURN exp(null) AS name")
        assert res.result_set == [[None]]

    @given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
    def test_floor(self, a):
        res = query(self.checked_graph, "RETURN floor($a)", params={"a": a})
        assert res.result_set == [[math.floor(a) if a is not None else None]]

    def test_log(self):
        res = query(self.checked_graph, "RETURN log(1) AS name")
        assert res.result_set == [[0]]

        res = query(self.checked_graph, "RETURN log(1.0) AS name")
        assert res.result_set == [[0]]

        res = query(self.checked_graph, "RETURN log(0) AS name")
        assert res.result_set == [[float("-inf")]]

        res = query(self.checked_graph, "RETURN log(-1) AS name")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN log(null) AS name")
        assert res.result_set == [[None]]

    def test_log10(self):
        res = query(self.checked_graph, "RETURN log10(1) AS name")
        assert res.result_set == [[0]]

        res = query(self.checked_graph, "RETURN log10(1.0) AS name")
        assert res.result_set == [[0]]

        res = query(self.checked_graph, "RETURN log10(0) AS name")
        assert res.result_set == [[float("-inf")]]

        res = query(self.checked_graph, "RETURN log10(-1) AS name")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN log10(null) AS name")
        assert res.result_set == [[None]]

    def test_pow(self):
        res = query(self.checked_graph, "RETURN pow(2, 3) AS name")
        assert res.result_set == [[8]]

        res = query(self.checked_graph, "RETURN pow(2.0, 3) AS name")
        assert res.result_set == [[8.0]]

        res = query(self.checked_graph, "RETURN pow(2.0, 3.0) AS name")
        assert res.result_set == [[8.0]]

        res = query(self.checked_graph, "RETURN pow(2, 3.0) AS name")
        assert res.result_set == [[8.0]]

        res = query(self.checked_graph, "RETURN pow(2, -3) AS name")
        assert res.result_set == [[0.125]]

        res = query(self.checked_graph, "RETURN pow(2, 0) AS name")
        assert res.result_set == [[1]]

        res = query(self.checked_graph, "RETURN pow(-2, 3) AS name")
        assert res.result_set == [[-8]]

        res = query(self.checked_graph, "RETURN pow(-2, -3) AS name")
        assert res.result_set == [[-0.125]]

        res = query(self.checked_graph, "RETURN pow(-2, 0) AS name")
        assert res.result_set == [[1]]

        res = query(self.checked_graph, "RETURN pow(null, 3) AS name")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN pow(3, null) AS name")
        assert res.result_set == [[None]]

    def test_pow_operator_propagates_errors(self):
        res = query(self.checked_graph, "RETURN 2 ^ 3, 2 ^ -1, null ^ 2, 2 ^ null")
        assert res.result_set == [[8.0, 0.5, None, None]]

        # An operand's error must not be dropped.
        query_exception(self.checked_graph, "RETURN 2 ^ (1/0)", "Division by zero")
        query_exception(self.checked_graph, "RETURN (1/0) ^ 3", "Division by zero")

        # Non-numeric operands are a type error, like pow().
        for q in ["RETURN 'a' ^ 2", "RETURN 2 ^ 'a'", "RETURN null ^ 'a'"]:
            query_exception(self.checked_graph, 
                q, "Type mismatch: expected Integer, Float, or Null but was String"
            )
        query_exception(self.checked_graph, 
            "UNWIND [1, 2] AS x RETURN x ^ true",
            "Type mismatch: expected Integer, Float, or Null but was Boolean",
        )

        # The optimizer must not fold this predicate to constant true and drop
        # the filter: it is a type error at runtime (C errors too).
        query_exception(self.checked_graph, 
            "UNWIND [1, 2] AS x WITH x WHERE x ^ true RETURN x",
            "Type mismatch",
        )

    def test_rand(self):
        data = []
        for _ in range(1000):
            res = query(self.checked_graph, "RETURN rand()", compare_results=False)
            data.append(res.result_set[0][0])
            assert res.result_set[0][0] >= 0.0
            assert res.result_set[0][0] < 1.0
        assert shannon_entropy(data) > 0.9  # Check for randomness

    @given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
    def test_round(self, a):
        res = query(self.checked_graph, "RETURN round($a)", params={"a": a})
        assert res.result_set == [[round_away_from_zero(a) if a is not None else None]]

    @given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
    def test_sign(self, a):
        res = query(self.checked_graph, "RETURN sign($a)", params={"a": a})
        assert res.result_set == [[signum(a) if a is not None else None]]
        # sign() returns an Integer even for a Float argument (Python's
        # -1 == -1.0, so check the type too).
        if a is not None:
            assert type(res.result_set[0][0]) is int

    def test_sign_float_special_values(self):
        res = query(self.checked_graph, 
            "RETURN sign(-2.5), sign(2.5), sign(0.0), sign(-0.0), sign(0.0/0.0), "
            "sign(1.0/0.0), sign(-1.0/0.0), sign(1e-300)"
        )
        assert res.result_set == [[-1, 1, 0, 0, 0, 1, -1, 1]]
        assert all(type(v) is int for v in res.result_set[0])

    def test_sqrt(self):
        res = query(self.checked_graph, "RETURN sqrt(4) AS result")
        assert res.result_set == [[2]]

        res = query(self.checked_graph, "RETURN sqrt(4.0) AS result")
        assert res.result_set == [[2.0]]

        res = query(self.checked_graph, "RETURN sqrt(0) AS result")
        assert res.result_set == [[0]]

        res = query(self.checked_graph, "RETURN sqrt(-1) AS result")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN sqrt(-1.0) AS result")
        assert math.isnan(res.result_set[0][0])

        res = query(self.checked_graph, "RETURN sqrt(null) AS result")
        assert res.result_set == [[None]]

    @given(st.integers(-100, 100), st.integers(-100, 100))
    def test_range(self, a, b):
        res = query(self.checked_graph, "RETURN range($a, $b)", params={"a": a, "b": b})
        assert res.result_set == [[list(range(a, b + 1))]]

    @given(st.integers(-10, 10), st.integers(-100, 10), st.integers(-10, 10))
    def test_range_step(self, a, b, c):
        if c == 0:
            query_exception(self.checked_graph, 
                "RETURN range($a, $b, $c)",
                "ArgumentError: step argument to range() can't be 0",
                params={"a": a, "b": b, "c": c},
            )
            return
        res = query(self.checked_graph, "RETURN range($a, $b, $c)", params={"a": a, "b": b, "c": c})
        if c > 0:
            if a == b:
                assert res.result_set == [[[a]]]
            else:
                assert res.result_set == [[[i for i in range(a, b + 1, c)]]]
        else:
            assert res.result_set == [[[i for i in range(a, b - 1, c)]]]

    def test_case(self):
        res = query(self.checked_graph, "RETURN CASE 1 + 2 WHEN 'a' THEN 1 END")
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "RETURN CASE WHEN 1 = 2 THEN 1 END")
        assert res.result_set == [[None]]
        res = query(self.checked_graph, "RETURN CASE WHEN '1 = 2' THEN 1 END")
        assert res.result_set == [[1]]
        res = query(self.checked_graph, "RETURN CASE 1 + 2 WHEN 'a' THEN 1 ELSE 2 END")
        assert res.result_set == [[2]]
        res = query(self.checked_graph, "RETURN CASE WHEN 1 = 3 THEN 1 ELSE 2 END")
        assert res.result_set == [[2]]
        res = query(self.checked_graph, "RETURN CASE 1 + 2 WHEN 3 THEN 1 + 2 WHEN 2 THEN 2 ELSE 2 END")
        assert res.result_set == [[3]]
        res = query(self.checked_graph, 
            "RETURN CASE WHEN False THEN 1 WHEN 1 = 1 THEN 1 + 1 WHEN 3 = 3 THEN 3 ELSE 2 END"
        )
        assert res.result_set == [[2]]

    # Every function refuses arguments of a type it does not take, and too many or
    # too few arguments, with C's arity message. validate_function draws a random
    # value of every type for every argument position.
    @pytest.mark.parametrize("name, types", [
        ("tointeger", [Type.STRING | Type.BOOL | Type.INT | Type.FLOAT | Type.NULL]),
        ("tofloat", [Type.STRING | Type.INT | Type.FLOAT | Type.NULL]),
        ("tostring", [Type.STRING | Type.INT | Type.BOOL | Type.NULL]),
        ("size", [Type.LIST | Type.STRING | Type.NULL]),
        ("head", [Type.LIST | Type.NULL]),
        ("last", [Type.LIST | Type.NULL]),
        ("tail", [Type.LIST | Type.NULL]),
        ("reverse", [Type.LIST | Type.STRING | Type.NULL]),
        ("substring", [Type.STRING | Type.NULL, Type.INT, Optional[Type.INT]]),
        ("split", [Type.STRING | Type.NULL, Type.STRING | Type.NULL]),
        ("tolower", [Type.STRING | Type.NULL]),
        ("toupper", [Type.STRING | Type.NULL]),
        ("replace", [Type.STRING | Type.NULL, Type.STRING | Type.NULL, Type.STRING | Type.NULL]),
        ("left", [Type.STRING | Type.NULL, Type.INT | Type.NULL]),
        ("ltrim", [Type.STRING | Type.NULL]),
        ("right", [Type.STRING | Type.NULL, Type.INT | Type.NULL]),
        ("string.join", [Type.LIST | Type.NULL, Optional[Type.STRING]]),
        ("abs", [Type.INT | Type.FLOAT | Type.NULL]),
        ("ceil", [Type.INT | Type.FLOAT | Type.NULL]),
        ("e", []),
        ("exp", [Type.INT | Type.FLOAT | Type.NULL]),
        ("floor", [Type.INT | Type.FLOAT | Type.NULL]),
        ("log", [Type.INT | Type.FLOAT | Type.NULL]),
        ("log10", [Type.INT | Type.FLOAT | Type.NULL]),
        ("pow", [Type.INT | Type.FLOAT | Type.NULL, Type.INT | Type.FLOAT | Type.NULL]),
        ("rand", []),
        ("round", [Type.INT | Type.FLOAT | Type.NULL]),
        ("sign", [Type.INT | Type.FLOAT | Type.NULL]),
        ("sqrt", [Type.INT | Type.FLOAT | Type.NULL]),
        ("range", [Type.INT, Type.INT, Optional[Type.INT]]),
        ("keys", [Type.MAP | Type.NODE | Type.RELATIONSHIP | Type.NULL]),
        ("toBoolean", [Type.BOOL | Type.STRING | Type.INT | Type.NULL])
    ])
    def test_functions(self, name, types):
        validate_function(self.checked_graph, name, types)

    def test_regex_functions(self):
        validate_function(self.checked_graph, "string.matchRegEx", [Type.STRING | Type.NULL, Type.STRING | Type.NULL])
        validate_function(self.checked_graph, "string.replaceRegEx", [Type.STRING | Type.NULL, Type.STRING | Type.NULL, Optional[Type.STRING | Type.NULL]])
