"""Queries checked three ways, and the assertions that go with them.

These came with the tests moved here from the root e2e suite, which ran every
query through them:

- a read goes through GRAPH.RECORD, then through GRAPH.QUERY and
  GRAPH.RO_QUERY, and the two result sets must be equal;
- a write must be refused by GRAPH.RO_QUERY, then runs through GRAPH.QUERY.

So a test written with `query()` also checks that the read-only path agrees
with the read-write one, which a plain `graph.query()` does not.
"""

import math

from hypothesis import strategies as st
from redis import ResponseError

# Strategies the property tests share: ASCII text, so a value round-trips
# through a query unchanged, and non-empty lower-case names for map keys.
text_st = st.text().filter(lambda s: all(0x00 < ord(c) < 0x80 for c in s))
at_least_1_text_st = st.text("abcdefghijklmnopqrstuvwxyz", min_size=1)


def query(graph, q, params=None, write=False, compare_results=True, steps=None):
    """Run `q` on `graph` with the checks above; return the GRAPH.QUERY result.

    `steps`, when given, is the number of steps GRAPH.RECORD must record.
    """
    if not write:
        record_query = graph._build_params_header(params) + q
        res = graph.execute_command("GRAPH.RECORD", graph.name, record_query)
        if steps is not None:
            assert len(res[0]) == steps
        write_res = graph.query(q, params)
        read_res = graph.ro_query(q, params)
        if compare_results:
            assert len(write_res.result_set) == len(read_res.result_set)
            for w_row, r_row in zip(write_res.result_set, read_res.result_set):
                assert len(w_row) == len(r_row)
                for w, r in zip(w_row, r_row):
                    assert w == r or (
                        isinstance(w, float) and isinstance(r, float)
                        and math.isnan(w) and math.isnan(r)
                    )
        return write_res

    graph.query("RETURN 1")
    try:
        graph.ro_query(q, params)
        assert False, "GRAPH.RO_QUERY ran a write"
    except ResponseError as e:
        assert str(e) == "graph.RO_QUERY is to be executed only on read-only queries"
    return graph.query(q, params)


def query_exception(graph, q, message, params=None):
    """`q` must fail with an error whose text contains `message`."""
    try:
        graph.query(q, params)
        assert False, "Expected an error"
    except ResponseError as e:
        assert message in str(e)


def assert_result_set_equal_no_order(res, expected):
    assert len(res.result_set) == len(expected)
    for record in expected:
        assert record in res.result_set


def assert_float_equal(f1, f2):
    assert abs(f1 - f2) < 1e-10, f"Expected {f1} to be close to {f2}"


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


def delete_graph(db, graph):
    """Delete `graph` if it exists, so a test starts from an empty graph."""
    if graph.name in db.list_graphs():
        graph.delete()
