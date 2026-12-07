import math
import random

from common import *

GRAPH_ID = "VECTOR_EXPR_DIFF"

# Differential test for the columnar expression evaluator (vector_expr.rs).
#
# The same random expression is evaluated two ways:
#   columnar -- over a batch of nodes, `p.a` / `p.b` read by one bulk fetch and
#               every operator run as a typed lane over the whole batch;
#   per row  -- one query per node with the values as parameters, wrapped in
#               `reduce(r = null, _ IN [0] | <expr>)`. A reduce body is never
#               chunked, so it runs on the scalar tree-walker, an evaluator that
#               shares no arithmetic or comparison code with the columnar one.
#               (A bare `RETURN $a - $b` would not do: it is projected through
#               the columnar evaluator too, with `Scalar` operands that take the
#               same typed lane.)
# Values, nulls, three-valued logic, CASE short-circuiting and the choice of
# "this row errors" must agree. A query that errors fails as a whole, so the
# columnar query must fail exactly when some row fails per row.

ROWS = 40
EXPRS = 300
SEED = 20261207

INTS = [0, 1, -1, 2, 3, 7, 100, -100, 2**62, -(2**62), 2**63 - 1, -(2**63) + 1]
FLOATS = [0.0, 1.5, -2.5, 3.0, 1e18, -0.5]


KINDS = ["i", "f", "n", "m"]


def pick_value(rng, kind):
    """`i`: ints, `f`: floats, `n`: ints and nulls, `m`: ints, floats and nulls.
    The typed lanes are only entered for a column the property fetch classifies
    as all-int or all-float, so the test needs the null-free kinds as well as
    the ones that fall to the generic lane."""
    if kind == "i":
        return rng.choice(INTS)
    if kind == "f":
        return rng.choice(FLOATS)
    r = rng.random()
    if r < 0.2:
        return None
    if kind == "n" or r < 0.6:
        return rng.choice(INTS)
    return rng.choice(FLOATS)


def gen(rng, depth, ops_ctx):
    """A random expression over p.a, p.b and constants, as Cypher text with
    `{a}` / `{b}` placeholders for the two columns."""
    if depth == 0 or rng.random() < 0.2:
        c = rng.random()
        if c < 0.35:
            return "{a}"
        if c < 0.7:
            return "{b}"
        return rng.choice(["0", "1", "2", "-3", "7", "2.5", "0.0", "null"])
    kind = rng.random()
    if kind < 0.45:
        op = rng.choice(["+", "-", "*", "/", "%"])
        return "(%s %s %s)" % (gen(rng, depth - 1, ops_ctx), op, gen(rng, depth - 1, ops_ctx))
    if kind < 0.65:
        op = rng.choice(["=", "<>", "<", ">", "<=", ">="])
        return "(%s %s %s)" % (gen(rng, depth - 1, ops_ctx), op, gen(rng, depth - 1, ops_ctx))
    if kind < 0.80:
        op = rng.choice(["AND", "OR"])
        return "(%s %s %s)" % (gen_bool(rng, depth - 1, ops_ctx), op, gen_bool(rng, depth - 1, ops_ctx))
    if kind < 0.88:
        return "(NOT %s)" % gen_bool(rng, depth - 1, ops_ctx)
    if kind < 0.95:
        return "(CASE WHEN %s THEN %s ELSE %s END)" % (
            gen_bool(rng, depth - 1, ops_ctx),
            gen(rng, depth - 1, ops_ctx),
            gen(rng, depth - 1, ops_ctx),
        )
    return "(CASE %s WHEN %s THEN %s ELSE %s END)" % (
        gen(rng, depth - 1, ops_ctx),
        gen(rng, depth - 1, ops_ctx),
        gen(rng, depth - 1, ops_ctx),
        gen(rng, depth - 1, ops_ctx),
    )


def gen_bool(rng, depth, ops_ctx):
    op = rng.choice(["=", "<>", "<", ">", "<=", ">="])
    inner = "(%s %s %s)" % (gen(rng, max(depth - 1, 0), ops_ctx), op, gen(rng, max(depth - 1, 0), ops_ctx))
    return inner if rng.random() < 0.8 else gen(rng, depth, ops_ctx)


def same(x, y):
    if isinstance(x, float) and isinstance(y, float):
        if math.isnan(x) and math.isnan(y):
            return True
        return x == y or abs(x - y) <= 1e-9 * max(abs(x), abs(y))
    return type(x) is type(y) and x == y


class testVectorExprDifferential():
    def __init__(self):
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)
        try:
            self.graph.delete()
        except Exception:
            pass

        rng = random.Random(SEED)
        # one row: [id, ia, fa, na, ma, ib, fb, nb, mb]
        self.rows = [
            [i] + [pick_value(rng, k) for k in KINDS] + [pick_value(rng, k) for k in KINDS]
            for i in range(ROWS)
        ]
        self.graph.query(
            "UNWIND $rows AS r CREATE (:N {id: r[0], ia: r[1], fa: r[2], na: r[3],"
            " ma: r[4], ib: r[5], fb: r[6], nb: r[7], mb: r[8]})",
            {"rows": self.rows},
        )

    def run(self, query, params=None):
        """(result, None) or (None, error text)."""
        try:
            return self.graph.query(query, params).result_set, None
        except Exception as e:  # redis.ResponseError
            return None, str(e)

    def per_row(self, expr, ka, kb):
        """Reference: one query per row, operands as parameters."""
        text = expr.format(a="$a", b="$b")
        ia, ib = 1 + KINDS.index(ka), 5 + KINDS.index(kb)
        out = []
        for row in self.rows:
            res, err = self.run("RETURN reduce(r = null, _ IN [0] | %s)" % text, {"a": row[ia], "b": row[ib]})
            if err is not None:
                return None
            out.append(res[0][0])
        return out

    def test_projection_and_filter_agree(self):
        rng = random.Random(SEED + 1)
        checked = errors = 0
        for n in range(EXPRS):
            expr = gen(rng, rng.randint(1, 4), None)
            ka, kb = rng.choice(KINDS), rng.choice(KINDS)
            columnar = expr.format(a="p.%sa" % ka, b="p.%sb" % kb)
            ref = self.per_row(expr, ka, kb)

            res, err = self.run("MATCH (p:N) RETURN p.id, %s" % columnar)
            if ref is None:
                # Some row errors per row, so the batch query must error too.
                self.env.assertTrue(err is not None, message="no error for: " + columnar)
                errors += 1
                continue
            self.env.assertTrue(err is None, message="spurious error %s for: %s" % (err, columnar))
            if err is not None:
                continue
            # No ORDER BY in the query: a Sort above the projection changes how it
            # is evaluated and would hide the columnar path under test.
            got = [row[1] for row in sorted(res, key=lambda r: r[0])]
            ok = len(got) == len(ref) and all(same(g, r) for g, r in zip(got, ref))
            self.env.assertTrue(ok, message="projection differs for: " + columnar)

            # As a predicate: a row survives only when the value is `true`.
            if all(r is None or isinstance(r, bool) for r in ref):
                want = sorted(row[0] for row, r in zip(self.rows, ref) if r is True)
                res, err = self.run("MATCH (p:N) WHERE %s RETURN p.id" % columnar)
                self.env.assertTrue(err is None, message="filter errored for: " + columnar)
                if err is None:
                    self.env.assertEquals(sorted(r[0] for r in res), want)
            checked += 1

        # The generator must exercise both outcomes, or the test checks nothing.
        self.env.assertGreater(checked, EXPRS // 4)
        self.env.assertGreater(errors, 0)
