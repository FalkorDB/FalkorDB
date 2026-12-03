from decimal import Decimal
import os
import subprocess
import sys
from time import sleep
from typing import Counter
import common
from falkordb import Node, Edge, Path
from hypothesis import given, settings, strategies as st
import itertools
import math
import pytest
from redis import ResponseError

text_st = st.text().filter(lambda s: all(0x00 < ord(c) < 0x80 for c in s))
at_least_1_text_st = st.text("abcdefghijklmnopqrstuvwxyz", min_size=1)
is_extra = False


def setup_module(module):
    global is_extra
    from conftest import pytest_config

    is_extra = "extra" in pytest_config.getoption("-m")
    common.start_redis(moduleEnvs=["IMPORT_FOLDER", "data/"])


def teardown_module(module):
    common.shutdown_redis()


def setup_function(function):
    if common.g.name in common.client.list_graphs():
        common.g.delete()


def memory_usage():
    common.g.execute_command("MEMORY PURGE")

    memory_info = common.g.execute_command("INFO", "memory")
    _used_memory = memory_info["used_memory"]

    return _used_memory


def query(
    query: str,
    params=None,
    write: bool = False,
    compare_results: bool = True,
    steps=None,
):
    global is_extra
    if not is_extra:
        try:
            if not write:
                record_query = common.g._build_params_header(params) + query
                res = common.g.execute_command(
                    "GRAPH.RECORD", common.g.name, record_query
                )
                if steps is not None:
                    assert len(res[0]) == steps
            assert True
        except:
            assert False
    if write:
        try:
            common.g.query("RETURN 1")
            read_res = common.g.ro_query(query, params)
            assert False
        except ResponseError as e:
            assert "graph.RO_QUERY is to be executed only on read-only queries" == str(
                e
            )
        return common.g.query(query, params)
    else:
        write_res = common.g.query(query, params)
        read_res = common.g.ro_query(query, params)
        if compare_results:
            assert len(write_res.result_set) == len(read_res.result_set)
            for i in range(len(write_res.result_set)):
                assert len(write_res.result_set[i]) == len(read_res.result_set[i])
                for j in range(len(write_res.result_set[i])):
                    assert write_res.result_set[i][j] == read_res.result_set[i][j] or (
                        math.isnan(write_res.result_set[i][j])
                        and math.isnan(read_res.result_set[i][j])
                    )
        return write_res


def query_exception(query: str, message: str, params=None):
    try:
        common.g.query(query, params)
        assert False, "Expected an error"
    except ResponseError as e:
        assert message in str(e)


def assert_result_set_equal_no_order(res, expected):
    assert len(res.result_set) == len(expected)
    for record in expected:
        assert record in res.result_set


def assert_nrm_rows(result_set, expected_vs):
    """Assert n-r-m rows have correct labels, relation, and property values (ignoring IDs)."""
    vs = sorted([row[0].properties["v"] for row in result_set])
    assert vs == expected_vs
    for row in result_set:
        n, r, m = row
        v = n.properties["v"]
        assert n.labels == ["N"]
        assert n.properties == {"v": v}
        assert r.relation == "R"
        assert r.properties == {"v": v}
        assert m.labels == ["M"]
        assert m.properties == {"v": v}


def assert_float_equal(f1, f2):
    assert abs(f1 - f2) < 1e-10, f"Expected {f1} to be close to {f2}"


def test_return_values():
    res = query("RETURN null")
    assert res.result_set == [[None]]

    for b in [True, False]:
        res = query(f"RETURN {b}")
        assert res.result_set == [[1 if b else 0]]

    for i in range(0, 100):
        for sign in ["", "-", "- ", "+", "+ "]:
            res = query(f"RETURN {sign}{i}")
            assert res.result_set == [[eval(f"{sign}{i}")]]

            res = query(f"RETURN {sign}{i / 10.0}")
            assert res.result_set == [[eval(f"{sign}{i / 10.0}")]]

            # test number in hex format 0x...
            n = hex(i)
            res = query(f"RETURN {sign}{n}")
            assert res.result_set == [[eval(f"{sign}{n}")]]

            # Test engineering notation
            eng_notation = f"{sign}{i / 10.0:e}"
            res = query(f"RETURN {eng_notation} AS literal")
            assert res.result_set == [[eval(f"{eng_notation}")]]

    # Test specific cases
    res = query("RETURN .5 AS literal")
    assert res.result_set == [[0.5]]

    res = query("RETURN -.5 AS literal")
    assert res.result_set == [[-0.5]]

    res = query("RETURN 1e-3 AS literal")
    assert res.result_set == [[0.001]]

    res = query("RETURN -1e3 AS literal")
    assert res.result_set == [[-1000.0]]

    res = query("RETURN 'Avi'")
    assert res.result_set == [["Avi"]]

    res = query("RETURN []")
    assert res.result_set == [[[]]]

    res = query("RETURN ['Avi', [1, 2]]")
    assert res.result_set == [[["Avi", [1, 2]]]]

    res = query("RETURN {}")
    assert res.result_set == [[{}]]

    res = query("RETURN {a: 'Avi', b: 42}")
    assert res.result_set == [[{"a": "Avi", "b": 42}]]

    res = query("WITH 1 AS a, 'Avi' AS b RETURN b, a")
    assert res.result_set == [["Avi", 1]]

    query_exception("RETURN 0/0 AS a", "Division by zero")

    query_exception("RETURN 1/0 AS a", "Division by zero")

    res = query("RETURN 0.0/0.0 AS a")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN 0.1/0.0 AS a")
    assert res.result_set == [[float("inf")]]

    res = query("RETURN 0.0/0 AS a")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN 0.1/0 AS a")
    assert res.result_set == [[float("inf")]]

    res = query("RETURN 0/0.0 AS a")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN 1/0.0 AS a")
    assert res.result_set == [[float("inf")]]


@pytest.mark.extra
def test_numerical_bases():
    for i in range(0, 100):
        for sign in ["", "-", "- ", "+", "+ "]:
            n = oct(i)
            res = query(f"RETURN {sign}{n}")
            assert res.result_set == [[eval(f"{sign}{n}")]]

            n = bin(i)
            res = query(f"RETURN {sign}{n}")
            assert res.result_set == [[eval(f"{sign}{n}")]]


def test_parameters():
    for value in [None, True, False, 1, -1, 0.1, "Avi", [1], {"a": 2}, {}]:
        res = query("RETURN $p", params={"p": value})
        assert res.result_set == [[value]]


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


def test_operators():
    for op in ["and", "or"]:
        for a in [True, False]:
            for b in [True, False]:
                res = query(f"RETURN {a} {op} {b}")
                assert res.result_set == [[1 if eval(f"{a} {op} {b}") else 0]]

    for op1 in ["and", "or"]:
        for op2 in ["and", "or"]:
            for a in [True, False]:
                for b in [True, False]:
                    for c in [True, False]:
                        res = query(f"RETURN {a} {op1} {b} {op2} {c}")
                        assert res.result_set == [
                            [1 if eval(f"{a} {op1} {b} {op2} {c}") else 0]
                        ]

    for a in [True, False]:
        for b in [True, False]:
            res = query(f"RETURN {a} = {b}")
            assert res.result_set == [[1 if a == b else 0]]

    for a in range(-10, 10):
        for b in range(-10, 10):
            res = query(f"RETURN {a} = {b}")
            assert res.result_set == [[1 if a == b else 0]]

    for a in range(-10, 10):
        for b in range(-10, 10):
            res = query(f"RETURN {a} + {b}")
            assert res.result_set == [[a + b]]

            res = query(f"RETURN {a} * {b}")
            assert res.result_set == [[a * b]]

            if a != 0:
                res = query(f"RETURN {a} ^ {b}")
                assert res.result_set == [[float("{:.15g}".format(pow(a, b)))]]

            if a >= 0 and b > 0:
                res = query(f"RETURN {a} % {b}")
                assert res.result_set == [[a % b]]

            res = query(f"RETURN {a} + {b} * ({a} + {b})")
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
                                        res = query(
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
        res = query(f"RETURN {{a0: true, a1: 1, a2: 'Avi', a3: [1]}}.a{i}")
        assert res.result_set == [[a]]

        res = query(f"RETURN {{a: {{a0: true, a1: 1, a2: 'Avi', a3: [1]}}}}.a.a{i}")
        assert res.result_set == [[a]]

    for a in range(5):
        res = query(f"RETURN [][{a}]")
        assert res.result_set == [[None]]

        res = query(f"RETURN [0, 1, 2, 3, 4][{a}]")
        assert res.result_set == [[[0, 1, 2, 3, 4][a]]]

        res = query(f"RETURN [[0, 1, 2, 3, 4]][0][{a}]")
        assert res.result_set == [[[0, 1, 2, 3, 4][a]]]

    res = query(f"UNWIND [NULL, true, false, 1, 'Avi', [], {{}}] AS x RETURN x IS NULL")
    assert res.result_set == [
        [True],
        [False],
        [False],
        [False],
        [False],
        [False],
        [False],
    ]


@given(st.integers(-100, 100), st.integers(-100, 100))
def test_unwind(f, t):
    res = query(f"UNWIND range({f}, {t}) AS x RETURN x")
    assert res.result_set == [[i] for i in range(f, t + 1)]

    res = query(f"UNWIND {list(range(f, t + 1))} AS x RETURN x")
    assert res.result_set == [[i] for i in range(f, t + 1)]


@given(st.integers(-100, 100), st.integers(-100, 100), st.integers(-100, 100))
def test_unwind_range_step(f, t, s):
    if s == 0:
        query_exception(
            f"UNWIND range({f}, {t}, {s}) AS x RETURN x",
            "ArgumentError: step argument to range() can't be 0",
        )
        return
    res = query(f"UNWIND range({f}, {t}, {s}) AS x RETURN x")
    if s > 0:
        if f == t:
            assert res.result_set == [[f]]
        else:
            assert res.result_set == [[i] for i in range(f, t + 1, s)]
    else:
        assert res.result_set == [[i] for i in range(f, t - 1, s)]


@given(
    st.integers(-10, 10),
    st.integers(-10, 10),
    st.integers(-10, 10),
    st.integers(-10, 10),
)
def test_nested_unwind_range(f1, t1, f2, t2):
    res = query(
        f"UNWIND range({f1}, {t1}) AS x UNWIND range({f2}, {t2}) AS y RETURN x, y"
    )
    assert res.result_set == [
        [i, j] for i in range(f1, t1 + 1) for j in range(f2, t2 + 1)
    ]


def test_graph_crud():
    res = query("CREATE ()", write=True)
    assert res.result_set == []
    assert res.nodes_created == 1

    res = query("MATCH (n) RETURN n")
    assert res.result_set == [[Node(0)]]

    res = query("MATCH p=() RETURN p")
    assert res.result_set == [[Path([Node(0)], [])]]

    res = query("MATCH (n) DELETE n", write=True)
    assert res.nodes_deleted == 1

    res = query("MATCH (n) RETURN n")
    assert res.result_set == []

    res = query("UNWIND range(1, 3) AS x CREATE (n:N) RETURN n", write=True)
    assert len(res.result_set) == 3
    assert all(row[0].labels == ["N"] for row in res.result_set)
    assert res.nodes_created == 3

    res = query("MATCH (n:N), (m:N) RETURN n, m")
    assert len(res.result_set) == 9
    assert all(row[0].labels == ["N"] and row[1].labels == ["N"] for row in res.result_set)

    common.g.delete()

    res = query(
        "UNWIND range(0, 2) AS x CREATE (n:N {v: x})-[r:R {v: x}]->(m:M {v: x}) RETURN n, r, m",
        write=True,
    )
    assert res.nodes_created == 6
    assert res.relationships_created == 3
    assert len(res.result_set) == 3
    assert_nrm_rows(res.result_set, [0, 1, 2])

    res = query("MATCH (n)-[r:R]->(m) RETURN n, r, m")
    assert len(res.result_set) == 3
    assert_nrm_rows(res.result_set, [0, 1, 2])

    res = query("MATCH (m)<-[r:R]-(n) RETURN n, r, m")
    assert len(res.result_set) == 3
    assert_nrm_rows(res.result_set, [0, 1, 2])

    res = query("MATCH p=()-[:R]->() RETURN p")
    assert len(res.result_set) == 3
    vs = sorted([row[0].nodes()[0].properties["v"] for row in res.result_set])
    assert vs == [0, 1, 2]
    for row in res.result_set:
        p = row[0]
        assert len(p.nodes()) == 2
        assert len(p.edges()) == 1
        v = p.nodes()[0].properties["v"]
        assert p.nodes()[0].labels == ["N"]
        assert p.nodes()[0].properties == {"v": v}
        assert p.nodes()[1].labels == ["M"]
        assert p.nodes()[1].properties == {"v": v}
        assert p.edges()[0].relation == "R"
        assert p.edges()[0].properties == {"v": v}

    res = query("MATCH (n:N) RETURN n.v")
    assert_result_set_equal_no_order(res, [[0], [1], [2]])

    res = query("MATCH (n:N) DELETE n", write=True)
    assert res.nodes_deleted == 3
    assert res.relationships_deleted == 3

def test_match_node_by_id():
    query("UNWIND range(0, 1000) AS x CREATE (n:N {v: x})", write=True)

    res1 = query("MATCH (n) WHERE id(n) = 1000 RETURN n.v")
    res2 = query("MATCH (n) WHERE n.v = 1000 RETURN n.v")

    assert res1.result_set == res2.result_set == [[1000]]
    assert res1.run_time_ms < res2.run_time_ms

def test_collapsed_edge_ignores_uniqueness_only_among_parallel_edges():
    # `r` and `s` collapse to one representative edge per endpoint pair. When
    # the pair holds parallel edges the representative is arbitrary, so a
    # collision with it must not reject a row: reading only `s.w` gave one row
    # and reading only `r.w` gave two, depending on which edge was picked.
    # When the pair holds a single edge the representative is that edge and
    # uniqueness applies (the (b)->(c) pair below).
    query(
        "CREATE (a:N {id: 1}), (b:N {id: 2}), (c:N {id: 3}), "
        "(a)-[:R {w: 1}]->(b), (a)-[:R {w: 2}]->(b), (b)-[:R {w: 3}]->(c)",
        write=True,
    )
    res = query("MATCH (a)-[r]->(x)<-[s]-(c) RETURN s.w ORDER BY s.w")
    assert res.result_set == [[1], [2]]
    res = query("MATCH (a)-[r]->(x)<-[s]-(c) RETURN r.w ORDER BY r.w")
    assert res.result_set == [[1], [2]]
    res = query("MATCH (a)-[r]->(x)<-[s]-(c) RETURN count(*)")
    assert res.result_set == [[1]]
    res = query("MATCH (a)-[r:R]->(x)<-[s:R]-(c) RETURN a.id, c.id")
    assert res.result_set == [[1, 1]]
    res = query("MATCH (a)-[r]->(x)-[s]->(c) RETURN count(*)")
    assert res.result_set == [[1]]
    # when both edges are read, uniqueness applies per edge as before
    res = query("MATCH (a)-[r]->(x)<-[s]-(c) RETURN r.w, s.w ORDER BY r.w")
    assert res.result_set == [[1, 2], [2, 1]]


def test_collapsed_hops_cannot_reuse_an_edge_a_sibling_bound():
    # A collapsed hop ignores a collision only while the pair still holds an
    # edge no other hop of the clause is bound to. Over two parallel edges a
    # third hop has none left (relationship uniqueness needs three distinct
    # edges), however many siblings bound the same representative.
    query("CREATE (a:N)-[:R]->(x:N), (a)-[:R]->(x)", write=True)
    res = query(
        "MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t:R]->(x) RETURN count(*)"
    )
    assert res.result_set == [[0]]
    res = query(
        "MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t:R]->(x) RETURN r, s, t"
    )
    assert res.result_set == []
    # one hop read: the other two are collapsed siblings, still three hops
    res = query(
        "MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t:R]->(x) RETURN id(t)"
    )
    assert res.result_set == []
    # two hops over two edges still match
    res = query("MATCH (a)-[r:R]->(x), (a)-[s:R]->(x) RETURN id(r), id(s)")
    assert len(res.result_set) == 2
    assert all(r != s for r, s in res.result_set)
    assert res.result_set[0][::-1] == res.result_set[1]
    res = query("MATCH (a)-[r:R]->(x), (a)-[s:R]->(x) RETURN count(*)")
    assert res.result_set == [[1]]
    # three hops over three edges: 3! assignments when every hop is read
    query("MATCH (a:N)-[:R]->(x) WITH a, x LIMIT 1 CREATE (a)-[:R]->(x)", write=True)
    res = query(
        "MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t:R]->(x) RETURN id(r), id(s), id(t)"
    )
    assert len(res.result_set) == 6
    assert len({tuple(row) for row in res.result_set}) == 6
    assert all(len(set(row)) == 3 for row in res.result_set)
    res = query(
        "MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t:R]->(x) RETURN count(*)"
    )
    assert res.result_set == [[1]]


def test_multi_type_collapsed_hop_cannot_reuse_a_sibling_edge():
    # `[:R|T]` spans several tensors, so a collapsed hop cannot be flagged for
    # its siblings; it keeps every edge instead. Over one R and one T edge,
    # three hops need three distinct edges and there are only two.
    query("CREATE (a:N)-[:R]->(x:N), (a)-[:T]->(x)", write=True)
    res = query("MATCH (a)-[c:R]->(x), (a)-[t:R|T]->(x), (a)-[d:T]->(x) RETURN count(*)")
    assert res.result_set == [[0]]
    res = query(
        "MATCH (a)-[c:R]->(x), (a)-[t:R|T]->(x), (a)-[d:T]->(x) RETURN id(c), id(t), id(d)"
    )
    assert res.result_set == []
    res = query("MATCH (a)-[c:R]->(x), (a)-[t:R|T]->(x) RETURN count(*)")
    assert res.result_set == [[1]]


def test_collapsed_edge_uniqueness_is_scoped_to_its_union_branch():
    # The branches of a UNION reuse alias ids; collapsing `r` and `s` in one
    # branch must not relax the uniqueness the other branch applies to them.
    query(
        "CREATE (a:N), (b:N), (a)-[:R {w: 1}]->(b), (a)-[:R {w: 2}]->(b)",
        write=True,
    )
    res = query(
        "MATCH (a)-[r]->(x)<-[s]-(c) RETURN count(*) AS n, 0 AS m "
        "UNION ALL "
        "MATCH (a)-[r]->(x)<-[s]-(c) RETURN r.w AS n, s.w AS m"
    )
    assert sorted(res.result_set) == [[1, 0], [1, 2], [2, 1]]


def test_collapsed_edge_alternatives_span_every_type_it_matches():
    # `r` and `s` collapse to one representative edge per pair; the pair holds
    # one R and one S edge, and either could stand in for either variable, so
    # which representative is picked must not change the row count.
    query("CREATE (a:N)-[:R]->(b:N), (a)-[:S]->(b)", write=True)
    for q in [
        "MATCH (a)-[r]->(x)<-[s]-(c) RETURN count(*)",
        "MATCH (a)-[r:R|S]->(x)<-[s:R|S]-(c) RETURN count(*)",
        "MATCH (a)-[r]->(x)<-[s:R|S]-(c) RETURN count(*)",
    ]:
        assert query(q).result_set == [[1]], q
    # `s` binds either edge, and `r` the other one: with one representative per
    # type, a colliding R edge used to leave `s` with nothing.
    query("MATCH ()-[x]->() SET x.w = CASE type(x) WHEN 'R' THEN 1 ELSE 2 END", write=True)
    res = query("MATCH (a)-[r]->(x)<-[s:R|S]-(c) RETURN s.w ORDER BY s.w")
    assert res.result_set == [[1], [2]]
    # a deleted edge is no alternative
    query("MATCH ()-[s:S]->() DELETE s", write=True)
    assert query("MATCH (a)-[r]->(x)<-[s]-(c) RETURN count(*)").result_set == [[0]]


def test_collapsed_edge_alternative_ignores_edges_deleted_by_the_query():
    query("CREATE (a:N)-[:R]->(b:N), (a)-[:S]->(b)", write=True)
    # The S edge is deleted by this query: the only live edge between the pair
    # is R, so `r` and `s` cannot bind distinct edges.
    res = query(
        "MATCH (a)-[d:S]->(b) DELETE d "
        "WITH a, b MATCH (a)-[r]->(b)<-[s]-(a) RETURN count(*)",
        write=True,
    )
    assert res.result_set == [[0]]


def test_collapsed_undirected_edge_keeps_one_row_per_stored_edge():
    # An undirected collapsed `r` reaches the edge stored the other way round
    # through its own row, so that edge is not an alternative for this row: `r`
    # may not reuse the edge `s` took.
    query(
        "CREATE (a:N {n: 'A'}), (b:N {n: 'B'}), "
        "(a)-[:R {w: 1}]->(b), (b)-[:R {w: 2}]->(a)",
        write=True,
    )
    res = query("MATCH (a)-[r]-(x)-[s]->(a) RETURN a.n, x.n, s.w ORDER BY a.n")
    assert res.result_set == [["A", "B", 2], ["B", "A", 1]]


def test_collapsed_hops_over_a_self_loop_need_two_edges():
    # Both named hops collapse (nothing reads `r` or `s`), yet each still binds
    # its representative edge in the row, so the second hop sees that the first
    # one took the only edge of the self-loop.
    query("CREATE (a:N)-[:R]->(a)", write=True)
    assert query("MATCH (a)-[r:R]->(x)-[s:R]->(b) RETURN count(*)").result_set == [[0]]
    assert query("MATCH (a:N)-[r:R]->(x:N)-[s:R]->(b:N) RETURN count(b)").result_set == [[0]]
    query("MATCH (a:N) CREATE (a)-[:R]->(a)", write=True)
    assert query("MATCH (a)-[r:R]->(x)-[s:R]->(b) RETURN count(*)").result_set == [[1]]


def test_untyped_sibling_cannot_absorb_a_typed_hop_surplus():
    # Three `:R` hops need three distinct `:R` edges; the pair holds two. The
    # untyped `t` can take a `:T` edge, but that frees no `:R` edge for `u`.
    query(
        "CREATE (a:N)-[:R]->(x:N), (a)-[:R]->(x), (a)-[:T]->(x), (a)-[:T]->(x)",
        write=True,
    )
    for ret in ["id(u)", "count(*)", "id(r), id(s), id(t), id(u)"]:
        res = query(
            f"MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t]->(x), (a)-[u:R]->(x) RETURN {ret}"
        )
        assert res.result_set in ([], [[0]]), ret
    # two `:R` hops and an untyped one still match
    res = query("MATCH (a)-[r:R]->(x), (a)-[s:R]->(x), (a)-[t]->(x) RETURN count(*)")
    assert res.result_set == [[1]]


def test_stacked_filters_keep_their_order():
    # The optimizer merges the second MATCH's filter into the first's. The
    # first one must still run first: it is what keeps `1 / (n.v - 1)` from
    # dividing by zero.
    query("UNWIND range(1, 5) AS i CREATE (:N {v: i})", write=True)
    res = query(
        "MATCH (n:N) WHERE n.v <> 1 MATCH (m:N) WHERE 1 / (n.v - 1) = 0 RETURN count(*)"
    )
    assert res.result_set == [[15]]
    res = query(
        "MATCH (n:N) WHERE n.v > 1 WITH n MATCH (m:N) WHERE m.v % (n.v - 1) = 0 RETURN count(*)"
    )
    assert res.result_set == [[9]]


def test_node_labels():
    res = query("CREATE ()", write=True)
    assert res.result_set == []
    assert res.nodes_created == 1

    res = query("MATCH (n) RETURN labels(n)")
    assert res.result_set == [[[]]]

    res = query("MATCH (n) DELETE n", write=True)
    assert res.nodes_deleted == 1

    res = query("CREATE (:N:M)", write=True)
    assert res.result_set == []
    assert res.nodes_created == 1

    res = query("MATCH (n) RETURN labels(n)")
    assert res.result_set == [[["N", "M"]]]


def test_large_graph():
    query(
        "UNWIND range(0, 100000) AS x CREATE (n:N {v: x})-[r:R {v: x}]->(m:M {v: x})",
        write=True,
    )


def test_toInteger():
    for v in [None, ""]:
        res = query("RETURN toInteger($p)", params={"p": v})
        assert res.result_set == [[None]]

    for v in [True, False]:
        res = query("RETURN toInteger($p)", params={"p": v})
        assert res.result_set == [[int(float(v))]]


@given(st.integers(-100, 100)) # | st.decimals(-100, 100, places=13))
def test_prop_toInteger(x):
    x = float(x) if isinstance(x, Decimal) else x
    res = query(f"RETURN toInteger({x}), toInteger('{x}')")
    if isinstance(x, float):
        assert res.result_set == [[int(math.floor(x)), int(math.floor(x))]]
    else:
        assert res.result_set == [[int(x), int(x)]]


def test_list_range():
    res = query("RETURN [1, 2, 3][null..1] AS r")
    assert res.result_set == [[None]]
    res = query("RETURN [1, 2, 3][1..null] AS r")
    assert res.result_set == [[None]]
    res = query("RETURN [1, 2, 3][..] AS r")
    assert res.result_set == [[[1, 2, 3]]]


def test_list_range_bound_errors():
    # A bound that fails to parse used to be read as a missing bound, so the
    # slice ran as [..2] / [1..] instead of failing.
    query_exception("RETURN [1, 2, 3][abs()..2]", "Received 0 arguments to function 'abs'")
    query_exception("RETURN [1, 2, 3][1..abs()]", "Received 0 arguments to function 'abs'")
    for q in ["RETURN [1, 2, 3][1+..2]", "RETURN [1, 2, 3][1..2+]", "RETURN [1, 2, 3][(1..2]"]:
        query_exception(q, "Invalid input")


@given(st.integers(-10, 10), st.integers(-10, 10))
def test_prop_list_range(a, b):
    res = query(f"RETURN [1, 2, 3, 4, 5][{a}..{b}] AS r")
    assert res.result_set == [[[1, 2, 3, 4, 5][a:b]]]
    res = query("RETURN [1, 2, 3, 4, 5][$from..$to] AS r", params={"from": a, "to": b})
    assert res.result_set == [[[1, 2, 3, 4, 5][a:b]]]

    res = query(f"RETURN [1, 2, 3, 4, 5][{a}..] AS r")
    assert res.result_set == [[[1, 2, 3, 4, 5][a:]]]
    res = query(f"RETURN [1, 2, 3, 4, 5][..{a}] AS r")
    assert res.result_set == [[[1, 2, 3, 4, 5][:a]]]


@given(
    st.lists(st.booleans() | st.integers(-10, 10) | text_st),
    st.lists(st.booleans() | st.integers(-10, 10) | text_st),
)
def test_list_concat(a, b):
    res = query(f"RETURN $a + $b", params={"a": a, "b": b})
    assert res.result_set == [[a + b]]


@given(
    st.lists(st.booleans() | st.integers(-10, 10) | text_st),
    st.booleans() | st.integers(-10, 10) | text_st,
)
def test_list_append(a, b):
    res = query(f"RETURN $a + $b", params={"a": a, "b": b})
    assert res.result_set == [[a + [b]]]


def test_in_list():
    # test for simple values
    for value in [True, False, [1]]:
        res = query("RETURN $p IN [$p]", params={"p": value})
        assert res.result_set == [[True]]


@given(st.lists(st.integers(-10, 10) | text_st), st.integers(-10, 10) | text_st)
def test_prop_in_list(a, b):
    res = query("RETURN $b IN $a", params={"a": a, "b": b})
    assert res.result_set == [[b in a]]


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
def test_equal_null(a):
    res = query("RETURN $a = null", params={"a": a})
    assert res.result_set == [[None]]

    res = query("RETURN null = $a", params={"a": a})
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
def test_prop_equal(a):
    res = query("RETURN $a = $a", params={"a": a})
    assert res.result_set == [[True]]


@pytest.mark.extra
@given(
    st.booleans()
    | st.integers(-10, 10)
    | text_st
    | st.lists(st.booleans() | st.integers(-10, 10) | text_st)
    | st.dictionaries(
        at_least_1_text_st, st.booleans() | st.integers(-10, 10) | text_st
    )
)
def test_prop_equal_extra(a):
    res = query("RETURN $a = $a = $a AS res", params={"a": a})
    assert res.result_set == [[True]]

    res = query("RETURN $a = $a = $a = $b AS res", params={"a": a, "b": "foo"})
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
def test_prop_equal2(a, b):
    res = query("RETURN $a = $b", params={"a": a, "b": b})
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


def test_is_equal():
    res = query("RETURN $a = $a AS res", params={"a": None})
    assert res.result_set == [[None]]
    res = query("RETURN [null] = [null] AS res")
    assert res.result_set == [[None]]

    res = query("RETURN [1] = [1, null] AS res")
    assert res.result_set == [[False]]

    res = query("RETURN [1, 2] = [null, 'foo'] AS res")
    assert res.result_set == [[False]]

    res = query("RETURN [1, 2] = [null, 2] AS res")
    assert res.result_set == [[None]]

    res = query("RETURN [[1]] = [[1], [null]] AS res")
    assert res.result_set == [[False]]

    res = query("RETURN [[1, 2], [1, 3]] = [[1, 2], [null, 'foo']] AS res")
    assert res.result_set == [[False]]

    res = query("RETURN [[1, 2], ['foo', 'bar']] = [[1, 2], [null, 'bar']] AS res")
    assert res.result_set == [[None]]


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
def test_list_size(a):
    res = query("RETURN size($a)", params={"a": a})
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
def test_list_head(a):
    res = query("RETURN head($a)", params={"a": a})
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
def test_list_last(a):
    res = query("RETURN last($a)", params={"a": a})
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
def test_list_tail(a):
    res = query("RETURN tail($a)", params={"a": a})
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
def test_list_reverse(a):
    res = query("RETURN reverse($a)", params={"a": a})
    assert res.result_set == [[a[::-1] if a is not None else None]]


def cypher_xor(a, b, c):
    """
    This function simulates the XOR operation for three boolean values.
    It returns True if an odd number of inputs are True, otherwise it returns False.
    """
    if a == "null" or b == "null" or c == "null":
        return None
    else:
        return a ^ b ^ c


def test_xor():
    # Define the possible values
    values = [True, False, "null"]

    # Generate all possible triples
    triples = list(itertools.product(values, repeat=3))

    for a, b, c in triples:
        res = query(f"RETURN {a} XOR {b} XOR {c} AS r")
        expected = cypher_xor(a, b, c)
        assert res.result_set == [[expected]]


def test_literals():
    for i in range(-100, 101):
        hex_representation = hex(i)
        res = query(f"RETURN {hex_representation} AS literal")
        assert res.result_set == [[i]]

        # octal representation with leading zero, old format
        res = query("RETURN 02613152366 AS literal")
        assert res.result_set == [[372036854]]

        res = query("RETURN .2 AS literal")
        assert res.result_set == [[0.2]]

        res = query("RETURN -.2 AS literal")
        assert res.result_set == [[-0.2]]


@given(st.none() | text_st, st.none() | text_st)
def test_split(a, b):
    res = query("RETURN split($a, $b)", params={"a": a, "b": b})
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
def test_letter_casing(a):
    res = query("RETURN toUpper($a)", params={"a": a})
    assert res.result_set == [[a.upper() if a is not None else None]]


def test_add():
    res = query("RETURN null + 1 AS name")
    assert res.result_set == [[None]]

    res = query("RETURN 1 + null AS name")
    assert res.result_set == [[None]]

    res = query("RETURN 9223372036854775807 + 2 AS name")
    assert res.result_set == [[-9223372036854775807]]

    res = query("RETURN 1 + 1 AS name")
    assert res.result_set == [[2]]

    res = query("RETURN 1.0 + 1.0 AS name")
    assert res.result_set == [[2.0]]

    res = query("RETURN 1.1 + 1 AS name")
    assert res.result_set == [[2.1]]

    res = query("RETURN 1 + 1.1 AS name")
    assert res.result_set == [[2.1]]

    res = query("RETURN [1] + [1] AS name")
    assert res.result_set == [[[1, 1]]]

    res = query("RETURN [1] + 1 AS name")
    assert res.result_set == [[[1, 1]]]

    res = query("RETURN [] + 1 AS name")
    assert res.result_set == [[[1]]]

    res = query("RETURN 'a' + [1, 2 ,3] AS name")
    assert res.result_set == [[["a", 1, 2, 3]]]

    res = query("RETURN 'a' + 'b' + 'c' AS name")
    assert res.result_set == [["abc"]]

    res = query("RETURN 'a' + 'b' + 1 AS name")
    assert res.result_set == [["ab1"]]

    res = query("RETURN 'a' + 'b' + 0.100000 AS name")
    assert res.result_set == [["ab0.100000"]] or res.result_set == [["ab0.1"]]

    res = query("RETURN 'a' + True AS name")
    assert res.result_set == [["atrue"]]

    query_exception("RETURN {} + 1 AS name", "")


@given(st.none() | text_st, st.none() | text_st)
def test_starts_with(a, b):
    res = query("RETURN $a STARTS WITH $b", params={"a": a, "b": b})
    assert res.result_set == [
        [a.startswith(b) if a is not None and b is not None else None]
    ]


@given(st.none() | text_st, st.none() | text_st)
def test_ends_with(a, b):
    res = query("RETURN $a ENDS WITH $b", params={"a": a, "b": b})
    assert res.result_set == [
        [a.endswith(b) if a is not None and b is not None else None]
    ]


@given(st.none() | text_st, st.none() | text_st)
def test_contains(a, b):
    res = query("RETURN $a CONTAINS $b", params={"a": a, "b": b})
    assert res.result_set == [[b in a if a is not None and b is not None else None]]


@given(st.none() | text_st, st.none() | text_st, st.none() | text_st)
def test_replace(a, b, c):
    res = query("RETURN replace($a, $b, $c)", params={"a": a, "b": b, "c": c})
    assert res.result_set == [
        [a.replace(b, c) if a is not None and b is not None and c is not None else None]
    ]


@pytest.mark.extra
def test_regex_matches():
    res = query("RETURN 'abc' =~ 'a.*' AS result")
    assert res.result_set == [[True]]

    res = query("RETURN 'abc' =~ 'd.*' AS result")
    assert res.result_set == [[False]]

    res = query("RETURN 'abc' =~ 'a.*c' AS result")
    assert res.result_set == [[True]]

    res = query("RETURN 'abc' =~ 'a.*d' AS result")
    assert res.result_set == [[False]]

    res = query("RETURN 'abc' =~ '^a.*c$' AS result")
    assert res.result_set == [[True]]

    res = query("RETURN 'abc' =~ '^d.*c$' AS result")
    assert res.result_set == [[False]]

    # Null handling
    res = query("RETURN null =~ 'a.*' AS result")
    assert res.result_set == [[None]]

    res = query("RETURN 'abc' =~ null AS result")
    assert res.result_set == [[None]]


@given(st.none() | text_st, st.none() | st.integers(-10, 10))
def test_left(a, b):
    if a is None:
        res = query("RETURN left($a, $b)", params={"a": a, "b": b})
        assert res.result_set == [[None]]
    elif b is None or b < 0:
        query_exception(
            "RETURN left($a, $b)",
            "length must be a non-negative integer",
            params={"a": a, "b": b},
        )
    else:
        res = query("RETURN left($a, $b)", params={"a": a, "b": b})
        assert res.result_set == [[a[:b]]]


@given(st.none() | text_st)
def test_ltrim(a):
    res = query("RETURN ltrim($a)", params={"a": a})
    assert res.result_set == [[a.lstrip(" ") if a is not None else None]]


@given(st.none() | text_st, st.none() | st.integers(-10, 10))
def test_right(a, b):
    if a is None:
        res = query("RETURN right($a, $b)", params={"a": a, "b": b})
        assert res.result_set == [[None]]
    elif b is None or b < 0:
        query_exception(
            "RETURN right($a, $b)",
            "length must be a non-negative integer",
            params={"a": a, "b": b},
        )
    else:
        res = query("RETURN right($a, $b)", params={"a": a, "b": b})
        assert res.result_set == [[a[-b:] if b > 0 else ""]]


@given(st.none() | text_st, st.integers(-10, 10), st.none() | st.integers(-10, 10))
def test_substring(a, b, c):
    q = "RETURN substring($a, $b)" if c is None else "RETURN substring($a, $b, $c)"
    if a is None:
        res = query(q, params={"a": a, "b": b, "c": c})
        assert res.result_set == [[None]]
    elif b < 0:
        query_exception(
            q, "start must be a non-negative integer", params={"a": a, "b": b, "c": c}
        )
    elif b >= len(a):
        res = query(q, params={"a": a, "b": b, "c": c})
        assert res.result_set == [[a[b : (b + c if c is not None else None)]]]
    elif c is not None and c < 0:
        query_exception(
            q, "length must be a non-negative integer", params={"a": a, "b": b, "c": c}
        )
    else:
        res = query(q, params={"a": a, "b": b, "c": c})
        assert res.result_set == [[a[b : (b + c if c is not None else None)]]]


@settings(deadline=None)
@given(st.lists(at_least_1_text_st, unique=True))
def test_graph_list(a):
    for i in a:
        common.client.select_graph(i).query("RETURN 1")
        common.client.connection.set(f"ng:{i}", "ng")
    graphs = common.client.list_graphs()

    assert len(graphs) == len(a)
    for i in a:
        assert i in graphs
        common.client.select_graph(i).delete()


@given(st.lists(text_st), text_st)
def test_string_join(a, b):
    q = "RETURN string.join($a, $b)" if b else "RETURN string.join($a)"
    if a is None:
        res = query(q, params={"a": a, "b": b})
        assert res.result_set == [[None]]
    else:
        res = query(q, params={"a": a, "b": b})
        assert res.result_set == [[(b if b else "").join(a)]]


@pytest.mark.extra
def test_string_match_regex():
    res = query("RETURN string.matchRegEx(null, null) AS name")
    assert res.result_set == [[[]]]

    res = query("RETURN string.matchRegEx('foo bar', null) AS name")
    assert res.result_set == [[[]]]

    res = query("RETURN string.matchRegEx(null, '.*') AS name")
    assert res.result_set == [[[]]]

    res = query("RETURN string.matchRegEx('foo bar', '.*') AS name")
    assert res.result_set == [[[["foo bar"]]]]

    res = query("RETURN string.matchRegEx('foo bar', '[a-z]+\\s+[a-z]+') AS name")
    assert res.result_set == [[[["foo bar"]]]]

    ## multiple groups
    res = query("RETURN string.matchRegEx('foo bar', '([a-z]+)\\s+([a-z]+)') AS name")
    assert res.result_set == [[[["foo bar", "foo", "bar"]]]]

def test_string_replace_regex():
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
        res = query(
            "RETURN string.replaceRegEx($t, $p, $r) AS name",
            params={"t": text, "p": pattern, "r": repl},
        )
        assert res.result_set == [[expected]], (text, pattern, repl)
        # bind-time compiled path (literal pattern/replacement)
        lit = lambda x: "'" + x.replace("\\", "\\\\") + "'"
        res = query(
            f"RETURN string.replaceRegEx({lit(text)}, {lit(pattern)}, {lit(repl)}) AS name"
        )
        assert res.result_set == [[expected]], (text, pattern, repl)

    ## broken regex
    query_exception(
        "RETURN string.replaceRegEx('foo bar', '**', 'a') AS name", "Invalid regex"
    )


@given(st.none() | st.integers(-100, 100) | st.decimals(-100, 100, places=13))
def test_abs(a):
    a = float(a) if isinstance(a, Decimal) else a
    res = query("RETURN abs($a)", params={"a": a})
    assert res.result_set == [[abs(a) if a is not None else None]]


@given(st.none() | st.integers(-100, 100) | st.decimals(-100, 100, places=13))
def test_ceil(a):
    a = float(a) if isinstance(a, Decimal) else a
    res = query("RETURN ceil($a)", params={"a": float(a) if a is not None else None})
    assert res.result_set == [[math.ceil(a) if a is not None else None]]


def test_e():
    res = query("RETURN e()")
    assert res.result_set == [[2.71828182845905e0]]


def test_exp():
    res = query("RETURN exp(1) AS name")
    assert res.result_set == [[2.71828182845905]]

    res = query("RETURN exp(0) AS name")
    assert res.result_set == [[1]]

    res = query("RETURN exp(-1) AS name")
    assert res.result_set == [[0.367879441171442]]

    res = query("RETURN exp(-1.0) AS name")
    assert res.result_set == [[0.367879441171442]]

    res = query("RETURN exp(null) AS name")
    assert res.result_set == [[None]]


@given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
def test_floor(a):
    res = query("RETURN floor($a)", params={"a": a})
    assert res.result_set == [[math.floor(a) if a is not None else None]]


def test_log():
    res = query("RETURN log(1) AS name")
    assert res.result_set == [[0]]

    res = query("RETURN log(1.0) AS name")
    assert res.result_set == [[0]]

    res = query("RETURN log(0) AS name")
    assert res.result_set == [[float("-inf")]]

    res = query("RETURN log(-1) AS name")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN log(null) AS name")
    assert res.result_set == [[None]]


def test_log10():
    res = query("RETURN log10(1) AS name")
    assert res.result_set == [[0]]

    res = query("RETURN log10(1.0) AS name")
    assert res.result_set == [[0]]

    res = query("RETURN log10(0) AS name")
    assert res.result_set == [[float("-inf")]]

    res = query("RETURN log10(-1) AS name")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN log10(null) AS name")
    assert res.result_set == [[None]]


def test_pow():
    res = query("RETURN pow(2, 3) AS name")
    assert res.result_set == [[8]]

    res = query("RETURN pow(2.0, 3) AS name")
    assert res.result_set == [[8.0]]

    res = query("RETURN pow(2.0, 3.0) AS name")
    assert res.result_set == [[8.0]]

    res = query("RETURN pow(2, 3.0) AS name")
    assert res.result_set == [[8.0]]

    res = query("RETURN pow(2, -3) AS name")
    assert res.result_set == [[0.125]]

    res = query("RETURN pow(2, 0) AS name")
    assert res.result_set == [[1]]

    res = query("RETURN pow(-2, 3) AS name")
    assert res.result_set == [[-8]]

    res = query("RETURN pow(-2, -3) AS name")
    assert res.result_set == [[-0.125]]

    res = query("RETURN pow(-2, 0) AS name")
    assert res.result_set == [[1]]

    res = query("RETURN pow(null, 3) AS name")
    assert res.result_set == [[None]]

    res = query("RETURN pow(3, null) AS name")
    assert res.result_set == [[None]]



def test_pow_operator_propagates_errors():
    res = query("RETURN 2 ^ 3, 2 ^ -1, null ^ 2, 2 ^ null")
    assert res.result_set == [[8.0, 0.5, None, None]]

    # An operand's error must not be dropped.
    query_exception("RETURN 2 ^ (1/0)", "Division by zero")
    query_exception("RETURN (1/0) ^ 3", "Division by zero")

    # Non-numeric operands are a type error, like pow().
    for q in ["RETURN 'a' ^ 2", "RETURN 2 ^ 'a'", "RETURN null ^ 'a'"]:
        query_exception(
            q, "Type mismatch: expected Integer, Float, or Null but was String"
        )
    query_exception(
        "UNWIND [1, 2] AS x RETURN x ^ true",
        "Type mismatch: expected Integer, Float, or Null but was Boolean",
    )

    # The optimizer must not fold this predicate to constant true and drop
    # the filter: it is a type error at runtime (C errors too).
    query_exception(
        "UNWIND [1, 2] AS x WITH x WHERE x ^ true RETURN x",
        "Type mismatch",
    )

def shannon_entropy(data):
    n = len(data)
    counts = Counter(data)
    probabilities = [count / n for count in counts.values()]

    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def test_rand():
    data = []
    for _ in range(1000):
        res = query("RETURN rand()", compare_results=False)
        data.append(res.result_set[0][0])
        assert res.result_set[0][0] >= 0.0
        assert res.result_set[0][0] < 1.0
    assert shannon_entropy(data) > 0.9  # Check for randomness


def round_away_from_zero(num):
    if num > 0:
        return math.floor(num + 0.5)
    else:
        return math.ceil(num - 0.5)


@given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
def test_round(a):
    res = query("RETURN round($a)", params={"a": a})
    assert res.result_set == [[round_away_from_zero(a) if a is not None else None]]


def signum(x):
    return (x > 0) - (x < 0)


@given(st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False))
def test_sign(a):
    res = query("RETURN sign($a)", params={"a": a})
    assert res.result_set == [[signum(a) if a is not None else None]]
    # sign() returns an Integer even for a Float argument (Python's
    # -1 == -1.0, so check the type too).
    if a is not None:
        assert type(res.result_set[0][0]) is int


def test_sign_float_special_values():
    res = query(
        "RETURN sign(-2.5), sign(2.5), sign(0.0), sign(-0.0), sign(0.0/0.0), "
        "sign(1.0/0.0), sign(-1.0/0.0), sign(1e-300)"
    )
    assert res.result_set == [[-1, 1, 0, 0, 0, 1, -1, 1]]
    assert all(type(v) is int for v in res.result_set[0])


def test_sqrt():
    res = query("RETURN sqrt(4) AS result")
    assert res.result_set == [[2]]

    res = query("RETURN sqrt(4.0) AS result")
    assert res.result_set == [[2.0]]

    res = query("RETURN sqrt(0) AS result")
    assert res.result_set == [[0]]

    res = query("RETURN sqrt(-1) AS result")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN sqrt(-1.0) AS result")
    assert math.isnan(res.result_set[0][0])

    res = query("RETURN sqrt(null) AS result")
    assert res.result_set == [[None]]


@given(st.integers(-100, 100), st.integers(-100, 100))
def test_range(a, b):
    res = query("RETURN range($a, $b)", params={"a": a, "b": b})
    assert res.result_set == [[list(range(a, b + 1))]]


@given(st.integers(-10, 10), st.integers(-100, 10), st.integers(-10, 10))
def test_range_step(a, b, c):
    if c == 0:
        query_exception(
            "RETURN range($a, $b, $c)",
            "ArgumentError: step argument to range() can't be 0",
            params={"a": a, "b": b, "c": c},
        )
        return
    res = query("RETURN range($a, $b, $c)", params={"a": a, "b": b, "c": c})
    if c > 0:
        if a == b:
            assert res.result_set == [[[a]]]
        else:
            assert res.result_set == [[[i for i in range(a, b + 1, c)]]]
    else:
        assert res.result_set == [[[i for i in range(a, b - 1, c)]]]


@given(
    st.lists(
        st.none()
        | st.booleans()
        | st.integers(-10, 10)
        | text_st
        | st.lists(st.none() | st.booleans() | st.integers(-10, 10) | text_st)
    )
)
def test_collect(a):
    res = query("UNWIND $a AS x RETURN collect(x)", params={"a": a})
    assert_result_set_equal_no_order(res, [[[x for x in a if x is not None]]])

    res = query(
        "UNWIND $a AS x WITH collect(x) AS xs UNWIND xs AS y RETURN collect(y)",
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
def test_count(a):
    res = query("UNWIND $a AS x RETURN count(x)", params={"a": a})
    assert_result_set_equal_no_order(res, [[len([x for x in a if x is not None])]])


@given(st.lists(st.none() | st.integers(-10, 10)))
def test_sum(a):
    res = query("UNWIND $a AS x RETURN sum(x)", params={"a": a})
    assert_result_set_equal_no_order(res, [[sum(x for x in a if x is not None)]])

    res = query("UNWIND $a AS x RETURN sum(distinct x)", params={"a": a})
    assert_result_set_equal_no_order(res, [[sum(set(x for x in a if x is not None))]])


@given(st.lists(st.none() | st.integers(-10, 10)))
def test_min(a):
    res = query("UNWIND $a AS x RETURN min(x)", params={"a": a})
    if not a or all(x is None for x in a):
        assert res.result_set == [[None]]
    else:
        assert res.result_set == [[min(x for x in a if x is not None)]]


@given(st.lists(st.none() | st.integers(-10, 10)))
def test_max(a):
    res = query("UNWIND $a AS x RETURN max(x)", params={"a": a})
    if not a or all(x is None for x in a):
        assert res.result_set == [[None]]
    else:
        assert res.result_set == [[max(x for x in a if x is not None)]]


@given(st.lists(st.none() | st.integers(-10, 10)))
def test_stdev(a):
    res = query("UNWIND $a AS x RETURN stdev(x)", params={"a": a})
    valid_values = [x for x in a if x is not None]
    if len(valid_values) < 2:
        assert res.result_set == [[0.0]]
    else:
        mean = sum(valid_values) / len(valid_values)
        variance = sum((x - mean) ** 2 for x in valid_values) / (len(valid_values) - 1)
        assert_float_equal(res.result_set[0][0], math.sqrt(variance))


@given(st.lists(st.none() | st.integers(-10, 10)))
def test_stdevp(a):
    res = query("UNWIND $a AS x RETURN stdevp(x)", params={"a": a})
    valid_values = [x for x in a if x is not None]
    if len(valid_values) < 2:
        assert res.result_set == [[0.0]]
    else:
        mean = sum(valid_values) / len(valid_values)
        variance = sum((x - mean) ** 2 for x in valid_values) / len(valid_values)
        assert_float_equal(res.result_set[0][0], math.sqrt(variance))


def test_aggregation():
    res = query("UNWIND range(1, 10) AS x RETURN sum(x / 10.0)")
    assert_result_set_equal_no_order(res, [[5.5]])

    res = query(
        "UNWIND range(1, 11) AS x RETURN x % 2, count(x)", compare_results=False
    )
    assert_result_set_equal_no_order(res, [[1, 6], [0, 5]])

    res = query("UNWIND range(1, 100) AS x RETURN min(x), max(x)")
    assert_result_set_equal_no_order(res, [[1, 100]])

    res = query("UNWIND range(1, 100) AS x RETURN {min: min(x), max: max(x)}")
    assert_result_set_equal_no_order(res, [[{"min": 1, "max": 100}]])

    res = query("UNWIND range(0,-1) AS a RETURN count(a), 1 + sum(a)")
    assert res.result_set == [[0, 1]]

    res = query(
        "UNWIND [1, 2, 3, 1, 2, 3] AS x RETURN x % 2 = 0, sum(x), sum(distinct x)",
        compare_results=False,
    )
    assert_result_set_equal_no_order(res, [[False, 8, 4], [True, 4, 2]])

    res = query(
        "UNWIND [1, 2, 3, 1, 2, 3] AS x RETURN sum(x), sum(distinct x)",
        compare_results=False,
    )
    assert_result_set_equal_no_order(res, [[12, 6]])

    res = query(
        "UNWIND [[1, 1], [1, 2], [1, 3], [1, 1], [2, 1], [2, 2], [2, 3], [2, 1]] AS x RETURN x[0], sum(x[1]), sum(distinct x[1])",
        compare_results=False,
    )
    assert_result_set_equal_no_order(res, [[1, 7.0, 6.0], [2, 7.0, 6.0]])


def test_aggregate_binds_only_the_new_scope():
    # The binder numbers each scope from zero and a row is keyed by slot id
    # alone, so what an Aggregate emits (or evaluates against) must hold only
    # the ids of the scope it opens. Slots from the scope before it used to
    # leak into the new one.

    # An aggregation's output overwrote a later aggregation's accumulator once
    # the grouping keys outnumbered the variables bound before the projection:
    # the sum came back as the count and avg panicked the server (#3375).
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x), sum(x), min(x), max(x)"
    )
    assert res.result_set == [["a", "b", 3, 6, 1, 3]]
    res = query("UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x), avg(x)")
    assert res.result_set == [["a", "b", 3, 2.0]]
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN 'a' AS k1, 'b' AS k2, count(x) + 0, sum(x) + 0"
    )
    assert res.result_set == [["a", "b", 3, 6]]

    # A grouping key must not be read as the old-scope variable sharing its
    # slot id (#3571): `p.name` in the item is read from `p`, not from the key
    # `p.name` at that id. It is an implicit grouping key, so the item is
    # `p.name` + the count of its group, a string concatenation. (C leaves
    # `p` unbound and returns null.)
    query("CREATE (:Person {name: 'Tom'})-[:loves]->(:Person {name: 'Judy'})", write=True)
    res = query("MATCH (p) RETURN p.name, p.name + COUNT(p)", compare_results=False)
    assert_result_set_equal_no_order(res, [["Tom", "Tom1"], ["Judy", "Judy1"]])

    # Implicit grouping keys are hidden: two groups can project the same row,
    # so DISTINCT (RETURN and WITH) must still remove the duplicates.
    res = query(
        "UNWIND [1, 2] AS x RETURN DISTINCT count(*) > x AS b", compare_results=False
    )
    assert res.result_set == [[False]]
    res = query(
        "UNWIND [1, 2] AS x WITH DISTINCT count(*) > x AS b RETURN b",
        compare_results=False,
    )
    assert res.result_set == [[False]]
    res = query("UNWIND [1, 2] AS x RETURN DISTINCT count(*) AS c")
    assert res.result_set == [[2]]

    # A MATCH after a WITH that aggregates must not see the old scope's slots
    # as bound: `b` shared the slot id of the old `m`, so the traversal was
    # taken as an expand-into of a bound pair and found nothing (#3333, #3372).
    query(
        "CREATE (:V {id: 1})-[:R]->(:V {id: 2})-[:R]->(:V {id: 3})-[:R]->(:V {id: 4})",
        write=True,
    )
    res = query(
        "MATCH (a:V {id: 1})-[:R]->(x:V)-[:R]->(m:V) WITH m, count(*) AS c1 "
        "MATCH (m)-[r:R]->(b:V {id: 4}) RETURN m.id AS mid, c1, b.id AS bid"
    )
    assert res.result_set == [[3, 1, 4]]


def test_aggregation_item_implicit_grouping_keys():
    # In an item that mixes an aggregate with other terms, each maximal
    # aggregate-free subexpression that reads a variable is a grouping key
    # (openCypher), and its variables are bound when the item is computed.
    # (C leaves those variables unbound and returns null.)
    # A variable from the outer scope inside CALL {}:
    res = query(
        "WITH 10 AS x CALL { WITH x UNWIND [1, 2] AS y RETURN y, x + sum(y) AS z } "
        "RETURN y, z ORDER BY y"
    )
    assert res.result_set == [[1, 11], [2, 12]]
    # The implicit key splits groups the explicit key would merge:
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, x + count(*) AS v ORDER BY k, v"
    )
    assert res.result_set == [[0, 3], [1, 2], [1, 4]]
    # With no explicit key at all, and inside a map literal:
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN x % 2 + sum(x) AS v ORDER BY v"
    )
    assert res.result_set == [[2], [5]]
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN {s: sum(x), k: x % 2} AS m ORDER BY m.k"
    )
    assert res.result_set == [[{"s": 2, "k": 0}], [{"s": 4, "k": 1}]]
    # A variable that a list comprehension or quantifier binds is not a key;
    # an outer variable beside it is.
    res = query(
        "UNWIND [1, 2, 3] AS x WITH x, 10 AS y RETURN [v IN collect(x) | v + y] AS l"
    )
    assert res.result_set == [[[11, 12, 13]]]
    res = query(
        "UNWIND [1, 2, 3] AS x RETURN x % 2 AS k, all(ok IN collect(x > 0) WHERE ok) AS a "
        "ORDER BY k"
    )
    assert res.result_set == [[0, True], [1, True]]
    # An implicit key is a key: an empty input has no group and no row, while
    # a constant term leaves the aggregation keyless (one row).
    res = query("UNWIND [] AS x RETURN x + count(*)")
    assert res.result_set == []
    res = query("UNWIND [] AS x RETURN 1 + count(*)")
    assert res.result_set == [[1]]
    # A term that reads only its own comprehension variable is a constant too.
    res = query("UNWIND [] AS x RETURN size([v IN [1] | v]) + count(*) AS n")
    assert res.result_set == [[1]]
    # Writes before the aggregation are committed before any group forms, so
    # a group's implicit key and its item read the same property value.
    query("CREATE (:IK {v: 1}), (:IK {v: 1}), (:IK {v: 2})", write=True)
    res = query(
        "MATCH (n:IK) SET n.v = n.v * 10 WITH n.v + count(*) AS c RETURN c ORDER BY c",
        write=True,
    )
    assert res.result_set == [[12], [21]]


def test_aggregation_item_implicit_key_value_is_the_grouped_value():
    # A group reports the value its implicit key grouped by. A volatile key
    # used to be drawn again when the item was computed, so both groups could
    # report the same first element and a count could sit beside the wrong key.
    res = query(
        "UNWIND range(1, 1000) AS x "
        "RETURN [toInteger(rand() * 2) + 0 * x, count(*)] AS r",
        compare_results=False,
    )
    assert sorted(row[0][0] for row in res.result_set) == [0, 1]
    assert sum(row[0][1] for row in res.result_set) == 1000


def test_aggregation_item_implicit_key_under_case_is_lazy():
    # CASE takes only the branch that holds, so an implicit key in a branch
    # that is not taken cannot fail the query.
    res = query(
        "UNWIND [0] AS x "
        "RETURN CASE WHEN x = 0 THEN 1 WHEN false THEN 1 / x ELSE count(*) END AS v"
    )
    assert res.result_set == [[1]]
    res = query(
        "UNWIND [1] AS x "
        "RETURN CASE WHEN count(*) > 0 THEN count(*) ELSE x.foo END AS v"
    )
    assert res.result_set == [[1]]
    # The branch is still evaluated, and still raises, when it is taken.
    query_exception(
        "UNWIND [1] AS x "
        "RETURN CASE WHEN count(*) < 0 THEN count(*) ELSE x.foo END AS v",
        "Type mismatch",
    )
    # A key under a CASE still groups.
    res = query(
        "UNWIND [1, 2, 3] AS x "
        "RETURN CASE WHEN count(*) > 0 THEN x + count(*) ELSE 0 END AS v ORDER BY v"
    )
    assert res.result_set == [[2], [3], [4]]


def test_aggregation_item_implicit_key_under_and_or_and_comprehension_is_lazy():
    # AND / OR skip their later operand, a map projection its entries when its
    # base is null, and a comprehension body does not run on an empty list, so
    # a key there cannot fail the query when it is skipped.
    res = query("UNWIND [1] AS x RETURN count(*) > 0 OR x.foo AS v")
    assert res.result_set == [[True]]
    res = query("UNWIND [1] AS x RETURN count(*) < 0 AND x.foo AS v")
    assert res.result_set == [[False]]
    res = query("UNWIND [1] AS x RETURN [v IN [] | x.foo] + [count(*)] AS v")
    assert res.result_set == [[[1]]]
    res = query(
        "UNWIND [1] AS x RETURN (count(*) > 0 AND null) XOR x.foo AS v",
        compare_results=False,
    )
    assert res.result_set == [[None]]
    res = query("UNWIND [1] AS x WITH null AS m, x RETURN m{v: x.foo, c: count(*)} AS v")
    assert res.result_set == [[None]]
    res = query(
        "UNWIND [1, 2] AS x WITH {a: 1} AS m, x RETURN m{v: x, c: count(*)} AS v",
        compare_results=False,
    )
    assert sorted(res.result_set, key=lambda r: r[0]["v"]) == [
        [{"v": 1, "c": 1}],
        [{"v": 2, "c": 1}],
    ]


def test_aggregation_item_guarded_volatile_key_reports_its_grouped_value():
    # A guarded key keeps the value it grouped by, as an unguarded one does:
    # re-drawing rand() at finalize could give two groups the same key.
    for _ in range(5):
        res = query(
            "UNWIND range(1, 1000) AS x RETURN "
            "[CASE WHEN count(*) > 0 THEN toInteger(rand() * 2) + 0 * x ELSE 0 END, "
            "count(*)] AS r",
            compare_results=False,
        )
        rows = [r[0] for r in res.result_set]
        assert sorted(row[0] for row in rows) == [0, 1]
        assert sum(row[1] for row in rows) == 1000


def test_aggregation_item_guarded_key_error_does_not_join_a_null_group():
    # A row whose guarded key failed and one whose key is null group apart, so
    # the taken branch raises whichever row comes first.
    for xs in ("[null, 1]", "[1, null]"):
        query_exception(
            f"UNWIND {xs} AS x "
            "RETURN CASE WHEN count(*) > 0 THEN x.foo ELSE 0 END AS v",
            "Type mismatch",
        )


def test_aggregation_slot_does_not_reuse_a_comprehension_variable():
    # A key's slot must not take the id a comprehension variable binds while
    # the item is evaluated, even when the body never reads that variable.
    res = query(
        "UNWIND [10, 20] AS x "
        "RETURN [x + 1, [w IN [1, 2] | 0], x + 2, count(*)] AS r",
        compare_results=False,
    )
    assert sorted(res.result_set) == [[[11, [0, 0], 12, 1]], [[21, [0, 0], 22, 1]]]


def test_pipelined_match_after_aggregating_with():
    # #3372: a path split by an aggregating WITH, joined on the middle node.
    query(
        "CREATE (v1:W {id: 1}), (v2:W {id: 2}), (v3:W {id: 3}), (v4:W {id: 4}), "
        "(v5:W {id: 5}), (v6:W {id: 6}), (v7:W {id: 7}), "
        "(v1)-[:E]->(v2), (v2)-[:E]->(v3), (v1)-[:E]->(v6), (v6)-[:E]->(v3), "
        "(v3)-[:E]->(v4), (v4)-[:E]->(v5), (v3)-[:E]->(v7), (v7)-[:E]->(v5)",
        write=True,
    )
    res = query(
        "MATCH (a:W)-[:E]->(b:W)-[:E]->(c:W) WITH c, count(*) AS in2 "
        "MATCH (c)-[:E]->(d:W)-[:E]->(e:W) WITH c, in2, count(*) AS out2 "
        "RETURN sum(in2 * out2) AS s"
    )
    full = query(
        "MATCH (a:W)-[:E]->(b:W)-[:E]->(c:W)-[:E]->(d:W)-[:E]->(e:W) RETURN count(*)"
    )
    assert res.result_set == full.result_set == [[4]]


def test_merge_after_two_aggregations():
    # #3368 / #3369: slots of an earlier aggregation's scope must not leak into
    # a later MERGE or UNWIND.
    res = query(
        "UNWIND [{id:'a1'}] AS r0 MERGE (a:A {id: r0.id}) WITH count(*) AS c0 "
        "UNWIND [{id:'b1'}] AS r1 MERGE (b:B {id: r1.id}) WITH b, r1 "
        "WITH count(*) AS c1 UNWIND [{id:'c1'}] AS r2 MERGE (c:C {id: r2.id}) "
        "RETURN labels(c), c.id",
        write=True,
    )
    assert res.result_set == [[["C"], "c1"]]
    res = query("MATCH (n) RETURN labels(n), n.id", compare_results=False)
    assert_result_set_equal_no_order(res, [[["A"], "a1"], [["B"], "b1"], [["C"], "c1"]])

    common.g.delete()
    res = query(
        "UNWIND [{id:'a1'}] AS r0 MERGE (a:A {id: r0.id}) WITH count(*) AS c0 "
        "UNWIND [{id:'b1'}] AS r1 MERGE (b:B {id: r1.id}) WITH c0, count(*) AS c1 "
        "UNWIND [{id:'c1'}] AS r2 MERGE (c:C {id: r2.id}) "
        "WITH c0, c1, collect(c.id) AS ids UNWIND ids AS id RETURN id",
        write=True,
    )
    assert res.result_set == [["c1"]]


@given(st.lists(st.integers(-10, 10)))
def test_avg_integers(a):
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": a})
    if not a:
        assert res.result_set == [[None]]
    else:
        expected_avg = sum(a) / len(a)
        assert_float_equal(res.result_set[0][0], expected_avg)

    res = query("UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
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
def test_avg_floats(a):
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": a})
    if not a:
        assert res.result_set == [[None]]
    else:
        expected_avg = sum(a) / len(a)
        assert_float_equal(res.result_set[0][0], expected_avg)

    res = query("UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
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
def test_avg_mixed(a):
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": a})
    if not any(True for x in a if x is not None):
        assert res.result_set == [[None]]
    else:
        valid_values = [x for x in a if x is not None]
        expected_avg = sum(valid_values) / len(valid_values)
        assert_float_equal(res.result_set[0][0], expected_avg)

    res = query("UNWIND $a AS x RETURN avg(distinct x)", params={"a": a})
    if not any(True for x in a if x is not None):
        assert res.result_set == [[None]]
    else:
        valid_values = list(set(x for x in a if x is not None))
        expected_avg = sum(valid_values) / len(valid_values)
        assert_float_equal(res.result_set[0][0], expected_avg)


def test_avg_overflow():
    # Test with very large values that might cause overflow
    large_values = [1e308, 1e308, 1e308]
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": large_values})
    assert res.result_set[0][0] == 1e308

    # Test with very large values with different signs
    mixed_large_values = [1e308, -1e308, 1e308]
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": mixed_large_values})
    expected = 1e308 / 3
    assert abs(res.result_set[0][0] - expected) < 1e-10 * expected

    # Test with values close to max float
    max_float = sys.float_info.max / 10  # Using a smaller value to avoid overflow
    near_max_values = [max_float, max_float / 2, max_float / 4]
    res = query("UNWIND $a AS x RETURN avg(x)", params={"a": near_max_values})
    expected = sum(near_max_values) / len(near_max_values)
    assert abs(res.result_set[0][0] - expected) < expected * 1e-10


def test_avg_nan():
    # Test with NaN values
    res = query("UNWIND [0.0/0.0, 1, 2] AS x RETURN avg(x)")
    assert math.isnan(res.result_set[0][0])


def test_avg_inf():
    # Test with positive infinity
    res = query("UNWIND [1, 2, 1.0/0] AS x RETURN avg(x)")
    assert res.result_set[0][0] == float("inf")

    # Test with negative infinity
    res = query("UNWIND [-1, -2, -1/0.0] AS x RETURN avg(x)")
    assert res.result_set[0][0] == float("-inf")

    # Test with mixed infinities
    res = query("UNWIND [1, 2, -1/0.0, 1/0.0] AS x RETURN avg(x)")
    assert math.isnan(res.result_set[0][0])


@pytest.mark.extra
@given(
    st.lists(
        st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False)
    ),
    st.integers(0, 1) | st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False),
)
def test_percentile_disc(values, percentile):
    sorted_values = sorted([x for x in values if x is not None])

    index = math.ceil(percentile * len(sorted_values)) - 1
    index = max(0, min(index, len(sorted_values) - 1))  # Ensure index is in bounds
    expected = sorted_values[index] if len(sorted_values) > 0 else None

    res = query(
        "UNWIND $values AS x RETURN percentileDisc(x, $p) AS result",
        params={"values": values, "p": percentile},
    )
    if expected is None:
        assert res.result_set == [[None]]
    else:
        assert_float_equal(res.result_set[0][0], float(expected))


@pytest.mark.extra
def test_percentile_extra():
    # Test with NULL percentile
    q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, null) AS result"
    query_exception(q, "Type mismatch: expected Integer or Float but was Null")


def test_percentile_disc_edge_cases():
    # Test with percentile < 0
    q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, -0.5) AS result"
    query_exception(
        q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
    )

    # Test with percentile > 1
    q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, 1.2) AS result"
    query_exception(
        q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
    )


@pytest.mark.extra
@given(
    st.lists(
        st.none() | st.integers(-100, 100) | st.floats(-100, 100, allow_subnormal=False)
    ),
    st.integers(0, 1) | st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False),
)
def test_percentile_cont(values, percentile):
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
        "UNWIND $values AS x RETURN percentileCont(x, $p) AS result",
        params={"values": values, "p": percentile},
    )
    if expected is None:
        assert res.result_set == [[None]]
    else:
        assert_float_equal(res.result_set[0][0], expected)


def test_percentile_cont_edge_cases():
    # Test with percentile < 0
    q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileCont(x, -0.5) AS result"
    query_exception(
        q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
    )

    # Test with percentile > 1
    q = "UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileCont(x, 1.2) AS result"
    query_exception(
        q, "is not a valid argument, must be a number in the range 0.0 to 1.0"
    )


def test_case():
    res = query("RETURN CASE 1 + 2 WHEN 'a' THEN 1 END")
    assert res.result_set == [[None]]
    res = query("RETURN CASE WHEN 1 = 2 THEN 1 END")
    assert res.result_set == [[None]]
    res = query("RETURN CASE WHEN '1 = 2' THEN 1 END")
    assert res.result_set == [[1]]
    res = query("RETURN CASE 1 + 2 WHEN 'a' THEN 1 ELSE 2 END")
    assert res.result_set == [[2]]
    res = query("RETURN CASE WHEN 1 = 3 THEN 1 ELSE 2 END")
    assert res.result_set == [[2]]
    res = query("RETURN CASE 1 + 2 WHEN 3 THEN 1 + 2 WHEN 2 THEN 2 ELSE 2 END")
    assert res.result_set == [[3]]
    res = query(
        "RETURN CASE WHEN False THEN 1 WHEN 1 = 1 THEN 1 + 1 WHEN 3 = 3 THEN 3 ELSE 2 END"
    )
    assert res.result_set == [[2]]


def test_quantifier():
    # Test non-boolean expressions
    q = "RETURN all(x IN [1, 2, 3] WHERE x + 1) AS res"
    query_exception(q, "Type mismatch: expected Boolean but was Integer")

    res = query("RETURN any(x IN [1, 2, 3] WHERE null) AS res")
    assert res.result_set == [[None]]

    res = query("RETURN none(x IN [1, 2, 3] WHERE null) AS res")
    assert res.result_set == [[None]]

    res = query("RETURN single(x IN [1, 2, 3] WHERE null) AS res")
    assert res.result_set == [[None]]

    # Test mixed boolean and null values
    res = query("RETURN all(x IN [true, null] WHERE x) AS res")
    assert res.result_set == [[None]]

    res = query("RETURN any(x IN [false, null] WHERE x) AS res")
    assert res.result_set == [[None]]

    res = query("RETURN none(x IN [false, null] WHERE x) AS res")
    assert res.result_set == [[None]]

    res = query("RETURN single(x IN [true, null] WHERE x) AS res")
    assert res.result_set == [[None]]


@given(st.lists(st.integers(-10, 10)))
def test_prop_quantifier(a):
    res = query("RETURN all(x IN $a WHERE x > 0)", params={"a": a})
    assert res.result_set == [[all(x > 0 for x in a if x is not None)]]

    res = query("RETURN any(x IN $a WHERE x > 0)", params={"a": a})
    assert res.result_set == [[any(x > 0 for x in a if x is not None)]]

    res = query("RETURN none(x IN $a WHERE x > 0)", params={"a": a})
    assert res.result_set == [[not any(x > 0 for x in a if x is not None)]]

    res = query("RETURN single(x IN $a WHERE x > 0)", params={"a": a})
    assert res.result_set == [[len([x for x in a if x is not None and x > 0]) == 1]]


def test_list_comprehension():
    ## without where and without expr
    res = query("RETURN [x IN range(1, 10)] AS result")
    assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

    ## with where and without expr
    res = query("RETURN [x IN range(1, 10) WHERE x % 2 = 0] AS result")
    assert res.result_set == [[[2, 4, 6, 8, 10]]]

    ## with where and with expr
    res = query("RETURN [x IN range(1, 10) WHERE x % 2 = 0 | x + 1] AS result")
    assert res.result_set == [[[3, 5, 7, 9, 11]]]

    ## error in where
    q = "RETURN [x IN range(1, 10) WHERE x % 'a' = 2] AS result"
    query_exception(q, "Type mismatch: expected Integer, Float, or Null but was")

    ## error in expr
    q = "RETURN [x IN range(1, 10) WHERE x % 2 = 0 | x / 'a'] AS result"
    query_exception(q, "Type mismatch: expected Integer, Float, or Null but was")

    ## embedded
    res = query("RETURN [y IN [x IN range(1, 10)]] AS result")
    assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

    res = query("RETURN [x IN range(1, 10) | range(1, x)] AS result")
    expected = [[[list(range(1, i + 1)) for i in range(1, 11)]]]
    assert res.result_set == expected

    res = query("RETURN [x IN range(1, 10) WHERE x > 5] AS result")
    assert res.result_set == [[[6, 7, 8, 9, 10]]]

    res = query("RETURN [x IN range(1, 10) WHERE x < 5] AS result")
    assert res.result_set == [[[1, 2, 3, 4]]]

    res = query("RETURN [x IN range(1, 10) WHERE x = 5] AS result")
    assert res.result_set == [[[5]]]

    res = query("RETURN [x IN range(1, 10) WHERE x < 0] AS result")
    assert res.result_set == [[[]]]

    res = query("RETURN [x IN range(1, 10) WHERE x > 0] AS result")
    assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

    res = query("RETURN [x IN range(1, 10) WHERE x < -5] AS result")
    assert res.result_set == [[[]]]


def test_list_comprehension_non_list_source():
    # A null source gives null, like reduce() and the quantifiers; it is not
    # UNWIND, where null means "no rows".
    for q in [
        "RETURN [x IN null | x] AS result",
        "RETURN [x IN null WHERE x > 1] AS result",
        "WITH null AS l RETURN [x IN l | x + 1] AS result",
    ]:
        assert query(q).result_set == [[None]], q

    # A scalar source is a type error, not a one-element list.
    for q in [
        "RETURN [x IN 5 | x] AS result",
        "WITH 'a' AS l RETURN [x IN l | x] AS result",
    ]:
        query_exception(q, "Type mismatch: expected List or Null but was")

    # Empty lists and ranges still give [].
    assert query("RETURN [x IN [] | x] AS result").result_set == [[[]]]
    assert query("RETURN [x IN range(1, 0) | x] AS result").result_set == [[[]]]

    # The error names the type the way C does (and typeOf() does): Edge and
    # Vectorf32, not Relationship and VecF32.
    query("CREATE (:TypeNameA)-[:TYPE_NAME_R]->(:TypeNameB)", write=True)
    for src, name in [("r", "Edge"), ("vecf32([1.0])", "Vectorf32"), ("n", "Node")]:
        query_exception(
            f"MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->() RETURN [x IN {src} | x]",
            f"Type mismatch: expected List or Null but was {name}")
    res = query("MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->() RETURN typeOf(r), typeOf(vecf32([1.0])), typeOf(n)")
    assert res.result_set == [["Edge", "Vectorf32", "Node"]]
    query("MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->(m) DELETE r, n, m", write=True)


@pytest.mark.extra
def test_syntax_outside_the_grammar_is_rejected():
    # Each of these used to parse and run.
    query_exception("RETURN abs(-1,)", "Invalid input")
    query_exception("MATCH MATCH (n) RETURN n", "Invalid input")
    query_exception("LOAD CSV WITH FROM 'file://x.csv' AS r RETURN r", "Invalid input")
    query("CREATE (:SetBracket {x: 1})", write=True)
    query_exception("MATCH (n:SetBracket) SET [n).x = 5", "Invalid input")
    query_exception("MATCH (n:SetBracket) REMOVE [n).x", "Invalid input")
    res = query("MATCH (n:SetBracket) RETURN n.x")
    assert res.result_set == [[1]]
    query("MATCH (n:SetBracket) DELETE n", write=True)


def test_predicates_after_is_null():
    res = query("RETURN 1 IS NULL IN [false], 1 IS NOT NULL = true, null IS NULL IS NOT NULL")
    assert res.result_set == [[True, True, True]]


def test_not_not_type_checks_its_operand():
    query_exception("RETURN NOT NOT 1", "Type mismatch")
    query_exception("RETURN NOT NOT NOT NOT 1", "Type mismatch")
    res = query("RETURN NOT NOT true, NOT NOT NOT true, NOT NOT null")
    assert res.result_set == [[True, False, None]]


def test_boolean_operator_type_mismatch_names_the_type():
    # The operand's type in the engine's own vocabulary, as C words it — not
    # Rust's Debug form (`Int(3)`, `String("a")`).
    for q, t in [
        ("UNWIND [3] AS x RETURN x AND true", "Integer"),
        ("UNWIND [3] AS x RETURN x OR false", "Integer"),
        ("UNWIND [3] AS x RETURN x XOR true", "Integer"),
        ("UNWIND ['a'] AS x RETURN x AND true", "String"),
    ]:
        query_exception(q, f"Type mismatch: expected Boolean or Null but was {t}")


def test_parentheses():
    lparen = "(" * 10000
    rparen = ")" * 10000
    res = query(f"RETURN {lparen}1{rparen}")
    assert res.result_set == [[1]]


@pytest.mark.extra
def test_nested_list():
    lparen = "[" * 100
    rparen = "]" * 100
    res = query(f"RETURN {lparen}1{rparen}")
    expected = [1]
    for _ in range(100):
        expected = [expected]
    assert res.result_set == [expected]


def test_literal_lexing_matches_c():
    # Lexer and literal cases that differed from the C implementation (#2909).
    assert query("UNWIND [1, 2] AS x\r\nRETURN x").result_set == [[1], [2]]
    assert query("RETURN 0e5, 0E1, 0e-2").result_set == [[0.0, 0.0, 0.0]]
    assert query("RETURN -0x08000000000000000").result_set == [
        [-9223372036854775808]
    ]
    query_exception("RETURN 9223372036854775808.x", "Integer overflow")
    query_exception("RETURN 9223372036854775808[0]", "Integer overflow")
    query_exception("RETURN '\\u+041'", "Invalid unicode escape")


def test_block_comments():
    # A block comment ends at the first `*/`, not at the first `/` (#2901).
    assert query("RETURN 5 /* a/ -1 //*/").result_set == [[5]]
    assert query("RETURN 1 /* a/b */ + 1").result_set == [[2]]
    # A lone `/` is division, and an unterminated `/*` is not a comment.
    query_exception("RETURN 1 /", "Invalid input")
    query_exception("RETURN 1 /* never closed", "Invalid input")


def test_deep_expression_nesting_is_rejected():
    # Parentheses that cannot collapse - each one wraps an operator - used to
    # build a tree deep enough to overflow the stack of the stages that walk
    # it, taking the server down for every connected client with a raw SIGSEGV
    # no panic handler could report. It has to come back as an error instead,
    # and the server has to survive it.
    n = 1000
    query_exception(f"RETURN {'(' * n}1{'+1)' * n}", "Query nesting exceeds")
    assert query("RETURN 1").result_set == [[1]]


def test_deep_clause_nesting_is_rejected():
    # SET/REMOVE property chains and nested FOREACH were built outside the
    # expression parser's depth guard, so a few kilobytes of either overflowed
    # the stack and took the server down. They must come back as errors.
    n = 5000
    for q in [
        f"MATCH (n) SET n{'.a' * n} = 1",
        f"MATCH (n) REMOVE n{'.a' * n}",
        f"{'FOREACH (x IN [1] | ' * n}CREATE (){')' * n}",
    ]:
        query_exception(q, "Query nesting exceeds")
        assert query("RETURN 1").result_set == [[1]]


def test_index():
    res = query(
        "UNWIND range(1, 100000) AS x CREATE (n:Node {vi: x, vs: tostring(x)})",
        write=True,
    )
    assert res.nodes_created == 100000

    memory_usage_before = memory_usage()

    res = query("MATCH (n:Node {vi: 5}) RETURN n")
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
    ]
    runtime_ms = res.run_time_ms

    query("CREATE INDEX FOR (n:Node) ON (n.vi, n.vs)", write=True)

    common.wait_for_indices_to_sync(common.g)

    res = query("MATCH (n:Node {vi: 5}) RETURN n", steps=2)
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
    ]
    # steps=2 above proves the plan uses the index; the timing check only
    # guards against the index lookup silently degrading to scan-like cost.
    assert res.run_time_ms < runtime_ms / 10

    res = query("MATCH (n:Node {vs: '5'}) RETURN n", steps=2)
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
    ]

    res = query("MATCH (n:Node {vi: 5}) SET n.vi = 0", write=True)
    assert res.properties_set == 1

    res = query("MATCH (n:Node {vi: 5}) RETURN n")
    assert res.result_set == []

    res = query("MATCH (n:Node {vi: 0}) RETURN n")
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 0, "vs": "5"})]
    ]

    res = query("MATCH (n:Node {vi: 0}) REMOVE n:Node", write=True)

    res = query("MATCH (n:Node {vi: 0}) RETURN n")
    assert res.result_set == []

    res = query("MATCH (n {vi: 0}) SET n:Node", write=True)

    res = query("MATCH (n:Node {vi: 0}) RETURN n")
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 0, "vs": "5"})]
    ]

    res = query("MATCH (n:Node {vi: 0}) DELETE n", write=True)
    assert res.nodes_deleted == 1

    res = query("MATCH (n:Node {vi: 0}) RETURN n")
    assert res.result_set == []

    res = query("CREATE (n:Node {vi: 5, vs: '5'})", write=True)
    assert res.nodes_created == 1

    res = query("MATCH (n:Node {vi: 5}) RETURN n")
    assert res.result_set == [
        [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
    ]

    query("DROP INDEX FOR (n:Node) ON (n.vi, n.vs)", write=True)

    # global is_extra
    # if not is_extra:
    #     # wait for index drop to complete
    #     sleep(5)

    #     memory_usage_after = memory_usage()
    #     assert abs(memory_usage_after - memory_usage_before) < 1024 * 1024 / 2


@pytest.mark.extra
@pytest.mark.skipif(
    os.environ.get("EXISTING_ENV", "").lower() == "1",
    reason="LOAD CSV reads from the redis process's filesystem; under EXISTING_ENV "
    "redis runs in a sibling container that can't see test-written files.",
)
def test_load_csv():
    subprocess.run(["mkdir", "-p", "data"], check=True)
    with open("data/test.csv", "w") as f:
        f.write("name,age\nAlice,30\nBob,25\nCharlie,35\n")

    res = query("LOAD CSV WITH HEADERS FROM 'file://test.csv' AS row RETURN row")
    expected = [
        [{"name": "Alice", "age": "30"}],
        [{"name": "Bob", "age": "25"}],
        [{"name": "Charlie", "age": "35"}],
    ]
    assert res.result_set == expected

    res = query("LOAD CSV FROM 'file://test.csv' AS row RETURN row")
    expected = [
        [["name", "age"]],
        [["Alice", "30"]],
        [["Bob", "25"]],
        [["Charlie", "35"]],
    ]
    assert res.result_set == expected


def test_optional_match_null_merge():
    """Test that explicitly-bound Null values from OPTIONAL MATCH survive
    correctly through env merge operations.

    When OPTIONAL MATCH produces no results, the unmatched variables are
    explicitly bound to Null.  The env merge function must propagate these
    bound-Null values (instead of skipping them because the value is Null),
    so that downstream operators see the correct Null rather than a stale
    value from a prior operation.
    """
    # Create two :A nodes; only the first has an outgoing :R edge.
    query(
        "CREATE (:A {v: 1})-[:R]->(:B {v: 10}), (:A {v: 2})",
        write=True,
    )

    # OPTIONAL MATCH binds b to a Node for v=1 and to Null for v=2.
    # The MERGE clause triggers env.merge() internally when joining the
    # match result env back into the input env.
    res = query(
        """
        MATCH (a:A)
        OPTIONAL MATCH (a)-[:R]->(b)
        MERGE (c:C {v: a.v})
        RETURN a.v AS av, b.v AS bv, c.v AS cv
        ORDER BY av
        """,
        write=True,
        compare_results=False,
    )

    assert res.result_set == [
        [1, 10, 1],
        [2, None, 2],
    ]

    # Also test aggregation with an optional-match variable as a grouping key.
    # The aggregate operator calls acc.merge(&key) during finalization; if
    # bound-Null is not propagated correctly the Null group may show a stale
    # value instead of Null.
    res = query(
        """
        MATCH (a:A)
        OPTIONAL MATCH (a)-[:R]->(b)
        RETURN b.v AS bv, collect(a.v) AS vs
        ORDER BY vs
        """,
    )

    assert res.result_set == [
        [10, [1]],
        [None, [2]],
    ]



def test_order_by_aggregate_matches_projection_only_on_equal_constants():
    """An ORDER BY aggregate binds to a projected aggregate only when their
    constants are equal values, as in C (#3236): `3` matches `3.0`, but `4.0`
    does not match `3`, and `null` does not match `7`."""
    query("UNWIND range(1, 6) AS i CREATE (:N {g: i % 2, v: i})", write=True)
    try:
        for order_by in [
            "max(n.v % 4.0)",
            "max(coalesce(n.x, null))",
            "max(n.v % '3')",
        ]:
            try:
                common.g.query(
                    f"MATCH (n:N) RETURN n.g AS g, max(n.v % 3) AS m, max(coalesce(n.x, 7)) AS c ORDER BY {order_by}"
                )
            except ResponseError as e:
                assert "failed to map aggregation expression" in str(e), order_by
            else:
                assert False, f"ORDER BY {order_by} should be rejected"

        for order_by in ["max(n.v % 3)", "max(n.v % 3.0)"]:
            res = query(
                f"MATCH (n:N) RETURN n.g AS g, max(n.v % 3) AS m ORDER BY {order_by} DESC, g"
            )
            assert res.result_set == [[0, 2], [1, 2]], order_by

        # quantifiers that differ only in kind are different aggregates
        projected = "max(all(x IN [1, 2] WHERE x > 1))"
        query_exception(
            f"MATCH (n:N) RETURN n.g AS g, {projected} AS m ORDER BY max(any(x IN [1, 2] WHERE x > 1))",
            "failed to map aggregation expression",
        )
        res = query(
            f"MATCH (n:N) RETURN n.g AS g, {projected} AS m ORDER BY {projected}, g"
        )
        assert res.result_set == [[0, False], [1, False]]
    finally:
        query("MATCH (n:N) DETACH DELETE n", write=True)


def test_call_optional_match_filter_not_pushed_with_outer_variable_ids():
    """A filter in an OPTIONAL MATCH inside a CALL {} body must stay on the
    body's own rows: variable ids are per scope, so the body's `n` must not
    pass for an outer variable with the same id (#2728)."""
    query("UNWIND range(1, 3) AS i CREATE (:A:B {id: i})", write=True)

    res = query(
        "MATCH (x:A:B) CALL { OPTIONAL MATCH (n:A:B {id: 3}) RETURN n.id AS nid }"
        " RETURN x.id, nid ORDER BY x.id"
    )
    assert res.result_set == [[1, 3], [2, 3], [3, 3]]

    res = query(
        "MATCH (x:A:B) CALL { WITH x OPTIONAL MATCH (n:A:B) WHERE n.id = x.id + 1"
        " RETURN n.id AS nid } RETURN x.id, nid ORDER BY x.id"
    )
    assert res.result_set == [[1, 2], [2, 3], [3, None]]

    # The query from #2728.
    res = query(
        """
        UNWIND [1] AS alias0
        CALL { WITH * RETURN alias0 AS alias1, range(0, 4) AS alias2, range(9, 16, 1) AS alias3 SKIP 0 }
        CREATE ({id: 135})
        WITH alias0, alias3, alias2, alias1 AS alias4,
             toBooleanOrNull(range(23, 9, -3)) AS alias5, localTime('12:00:00') AS alias6
        WHERE true
        CALL {
            WITH alias3, alias2, alias6
            OPTIONAL MATCH (n0)<-[r0:rt11]-(n1 {k6: '9'}), (n0), p0 = (n0)<-[:rt3]-()
            WHERE size(r0.k9) >= 0
            RETURN n1 AS n2, r0 AS r1, p0 AS p1, alias6 AS alias7, alias3 AS alias8,
                   alias2 AS alias9, list.insertListElements(labels(n1), [0], 0, false) AS alias10
        }
        CALL db.relationshipTypes() YIELD relationshipType AS alias11
        RETURN n2
        """,
        write=True,
    )
    assert res.result_set == []


def test_call_optional_match_filter_wrapped_aggregate_inherits_only_outputs():
    """An aggregate under a wrapper (`LIMIT`) in the left branch exposes only
    its own outputs to the OPTIONAL MATCH, so the filter on `n` must not be
    pushed onto an Argument that carries a discarded variable's id."""
    query("UNWIND range(1, 3) AS i CREATE (:A:B {id: i})", write=True)

    res = query(
        "UNWIND [1] AS a UNWIND [1] AS b WITH count(*) AS k LIMIT 1"
        " OPTIONAL MATCH (n:A:B {id: 3}) RETURN n.id"
    )
    assert res.result_set == [[3]]


def test_optional_match_filter_after_projection_copy_to_another_slot():
    """`WITH 1 AS k ORDER BY c` carries `c` through the projection from one
    slot to another. The OPTIONAL MATCH after it inherits the slot the copy is
    written to, not the one it was read from, which the next scan reuses."""
    query("CREATE (:A:B {id: 3})", write=True)

    res = query(
        "UNWIND [1] AS a UNWIND [1] AS b UNWIND [1] AS c WITH 1 AS k ORDER BY c"
        " OPTIONAL MATCH (n:A:B {id: 3}) RETURN n.id"
    )
    assert res.result_set == [[3]]


def test_call_optional_match_filter_after_pattern_predicate():
    """A pattern predicate (SemiApply / AntiSemiApply) in the left branch
    contributes only its input's variables; its existence sub-plan's anonymous
    entities must not pass for the body's variables (#2728)."""
    query(
        "CREATE (a:A:B {id: 1})-[:R]->(:A:B {id: 2}), (:A:B {id: 3})", write=True
    )

    for pred in ["(x)-[:R]->()", "NOT (x)-[:R]->()", "(x)-[:R]->(:B) OR x.id > 2"]:
        res = query(
            f"MATCH (x:A:B) WHERE {pred} CALL {{ OPTIONAL MATCH (n:A:B {{id: 3}})"
            " RETURN n.id AS nid } RETURN x.id, nid ORDER BY x.id"
        )
        expected = {
            "(x)-[:R]->()": [[1, 3]],
            "NOT (x)-[:R]->()": [[2, 3], [3, 3]],
            "(x)-[:R]->(:B) OR x.id > 2": [[1, 3], [3, 3]],
        }[pred]
        assert res.result_set == expected

        res = query(
            f"MATCH (x:A:B) WHERE {pred} OPTIONAL MATCH (n:A:B) WHERE n.id = 3"
            " RETURN x.id, n.id ORDER BY x.id"
        )
        assert res.result_set == [[r[0], 3] for r in expected]


def test_union_branch_optional_match_filter_keeps_anonymous_scan():
    """A `WHERE` on an OPTIONAL MATCH inside a UNION branch of a CALL {} stays
    above the anonymous node's scan: the branch's `_anon_0` shares its id with
    an outer variable, and was pushed onto the scan's Argument, where it is
    unbound ("Variable _anon_0 not found", #2742)."""
    query("CREATE (:L {k0: true})", write=True)

    body = """
        MATCH (n0:L)
        CALL { WITH * RETURN n0 AS n1 }
        CALL {
            WITH n0, n1
            RETURN n0 AS n2
            UNION
            OPTIONAL MATCH ({k0: true}), ()
            WHERE true
            %s
            RETURN null AS n2
        }
        RETURN id(n0), id(n1), id(n2) ORDER BY id(n2)
    """
    for barrier in ["", "CALL { RETURN 0 AS __barrier }"]:
        res = query(body % barrier)
        assert res.result_set == [[0, 0, 0], [0, 0, None]]


def test_var_len_traverse_keeps_earlier_clause_below_it():
    """Reversing a variable-length traverse to scan its more selective end
    must not drop an earlier clause stitched under it: a MATCH … WHERE
    filter or an UNWIND (#2972, variable-length shape)."""
    query(
        "CREATE (:S {v: 1})-[:R]->(:B {w: 2}), (:S {v: 0})-[:R]->(:B {w: 2}),"
        " (:S {v: 0})-[:R]->(:X)-[:R]->(:B {w: 2})",
        write=True,
    )

    res = query(
        "MATCH (a) WHERE a.v = 1 MATCH (a)-[*1..2]->(b:B {w: 2}) RETURN a.v, b.w"
    )
    assert res.result_set == [[1, 2]]

    res = query(
        "UNWIND [1, 2] AS i MATCH (a) WHERE a.v = 1 MATCH (a)-[*1..2]->(b:B {w: 2}) RETURN count(*)"
    )
    assert res.result_set == [[2]]

    res = query("UNWIND [1, 2] AS i MATCH (a)-[*1..2]->(b:B {w: 2}) RETURN count(*)")
    assert res.result_set == [[8]]

    # A single MATCH still scans the selective end.
    res = query("MATCH (a {v: 0})-[*1..2]->(b:B {w: 2}) RETURN count(*)")
    assert res.result_set == [[2]]

    plan = str(
        common.g.explain("MATCH (a {v: 0})-[*1..2]->(b:B {w: 2}) RETURN count(*)")
    )
    assert "Node By Label Scan | (b:B)" in plan, plan


def test_variable_named_like_an_anonymous_entity():
    # An unnamed pattern entity has no name at all, so no variable a query
    # writes can be it - not `_anon_<n>`, not `_anonymous`, and not even the
    # backquoted `@anon_<n>` that plans print for it.
    query("CREATE (:A), (:B)-[:R]->(:B)", write=True)
    res = query("MATCH (_anon_0:A), (:B) RETURN count(*)")
    assert res.result_set == [[2]]
    res = query("MATCH (`@anon_0`:A), (:B) RETURN count(*)")
    assert res.result_set == [[2]]
    res = query("MATCH (`@anon_1`:A), (:B), (`@anon_0`:B) RETURN count(*)")
    assert res.result_set == [[4]]
    res = query("MATCH (_anon_0:B)-[_anon_1]->(_anon_2) RETURN count(_anon_1)")
    assert res.result_set == [[1]]
    res = query("MATCH (`@anon_0`:B)-[`@anon_1`]->(`@anon_2`) RETURN count(*)")
    assert res.result_set == [[1]]
    res = query("MATCH (_anon_0:B)-[_anon_1]->() RETURN labels(_anon_0), type(_anon_1)")
    assert res.result_set == [[["B"], "R"]]
    res = query("MATCH (_anonymous:A) RETURN count(_anonymous)")
    assert res.result_set == [[1]]
    res = query("MATCH (_anon_x:A) RETURN _anon_x.v, labels(_anon_x)")
    assert res.result_set == [[None, ["A"]]]


def test_foreach_slot_of_an_unnamed_entity_cannot_be_named():
    """The slot a FOREACH keeps for an unnamed entity it created is not a name
    a query can spell."""
    query_exception(
        "FOREACH (i IN [] | CREATE ()) WITH _foreach_0_1 AS n RETURN n",
        "not defined",
    )


def test_return_star_leaves_out_unnamed_entities():
    query("CREATE (:A), (:B)-[:R]->(:B)", write=True)
    # Only `a` is named: the relationship and the other node are not columns.
    res = query("MATCH (a:B)-[]->() RETURN *")
    assert res.header[0][1] == "a" and len(res.header) == 1
    assert len(res.result_set) == 1
    res = query("MATCH (a:B)-[r]->(c) RETURN *")
    assert sorted(h[1] for h in res.header) == ["a", "c", "r"]
    # No named variable in scope: nothing for `*` to return.
    query_exception("MATCH (:A) RETURN *", "RETURN * is not allowed when there are no variables in scope")
    query_exception("MATCH ()-[]->() RETURN *", "RETURN * is not allowed when there are no variables in scope")


def test_self_loop_hop_after_other_hops_keeps_them():
    """A fixed-length self-loop whose node is reached only through a later
    (var-length) hop must not drop the hops planned before it (#2999)."""
    query(
        "CREATE (a:A {v:1})-[:R]->(b:B {v:2})-[:S]->(c:C {v:3}), (c)-[:L]->(c), "
        "(:C {v:4})-[:L]->(:C {v:4}), (b)-[:S]->(:C {v:5})",
        write=True,
    )
    for q in [
        "MATCH (a)-[:R]->(b)-[:S*]->(c)-[:L]->(c) RETURN a.v, b.v, c.v",
        "MATCH (a)-[:R]->(b)-[:S*1..1]->(c)-[:L]->(c) RETURN a.v, b.v, c.v",
        "MATCH (a)-[:R]->(b)-[:S*]->(c:C {v: 3})-[e:L]->(c) RETURN a.v, b.v, c.v",
        "MATCH (c)-[:L]->(c)<-[:S*]-(b)<-[:R]-(a) RETURN a.v, b.v, c.v",
    ]:
        assert query(q).result_set == [[1, 2, 3]], q
    res = query("MATCH (a)-[:R]->(b)-[:S*]->(c)-[:L]->(c)-[:L]->(c) RETURN count(*)")
    assert res.result_set == [[1]]
