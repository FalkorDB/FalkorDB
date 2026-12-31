from common import *

GRAPH_ID = "filters"

class testFilters():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.g = cls.db.select_graph(GRAPH_ID)

        # an empty graph: GRAPH.EXPLAIN fails on a graph that does not exist
        cls.g.query("RETURN 1")

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("stacked_filters")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def test01_filter_with_different_predicates(self):
        self.g.query("UNWIND range(1, 5) AS x CREATE (:N { v: x, b: x % 2 = 0 })")

        # test and operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if i % 2 == 0 and j % 2 == 0]
        result = self.g.query("MATCH (n:N), (m:N) WHERE n.b AND m.b RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

        # test or operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if i % 2 == 0 or j % 2 == 0]
        result = self.g.query("MATCH (n:N), (m:N) WHERE n.b OR m.b RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

        # test xor operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if i % 2 != j % 2]
        result = self.g.query("MATCH (n:N), (m:N) WHERE n.b XOR m.b RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

        # test negation of and operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if not (i % 2 == 0 and j % 2 == 0)]
        result = self.g.query("MATCH (n:N), (m:N) WHERE NOT (n.b AND m.b) RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

        # test negation of or operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if not (i % 2 == 0 or j % 2 == 0)]
        result = self.g.query("MATCH (n:N), (m:N) WHERE NOT (n.b OR m.b) RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

        # test negation of xor operation
        expected = [[i, j] for i in range(1, 6) for j in range(1, 6) if not (i % 2 != j % 2)]
        result = self.g.query("MATCH (n:N), (m:N) WHERE NOT (n.b XOR m.b) RETURN n.v, m.v ORDER BY n.v, m.v")
        assert result.result_set == expected

    def test02_filter_with_null(self):
        conditions = [("null", None), ("true", True), ("false", False), ("x", True), ("y", False), ("z", None)]
        for c in conditions:
            q = "WITH true AS x, false AS y, null AS z WHERE %s RETURN x" % c[0]
            result = self.g.query(q)
            expected = [[True]] if c[1] else []
            assert result.result_set == expected

        def null_and(a, b):
            if a is not None and b is not None:
                return a and b
            elif a is not None and not a:
                return False
            elif b is not None and not b:
                return False
            return None
        def null_or(a, b):
            if a is not None and b is not None:
                return a or b
            elif a is not None and a:
                return True
            elif b is not None and b:
                return True
            return None
        ops = [("AND", lambda a, b : null_and(a, b)), ("OR", lambda a, b : null_or(a, b)), ("XOR", lambda a, b : None if a is None or b is None else a ^ b)]
        for op in ops:
            for c1 in conditions:
                for c2 in conditions:
                    q = "WITH true AS x, false AS y, null AS z WHERE %s %s %s RETURN x" % (c1[0], op[0], c2[0])
                    result = self.g.query(q)
                    expected = [[True]] if op[1](c1[1], c2[1]) else []
                    if result.result_set != expected:
                        print(q)
                    assert result.result_set == expected

        for op1 in ops:
            for op2 in ops:
                for c1 in conditions:
                    for c2 in conditions:
                        for c3 in conditions:
                            q = "WITH true AS x, false AS y, null AS z WHERE (%s %s %s) %s %s RETURN x" % (c1[0], op1[0], c2[0], op2[0], c3[0])
                            result = self.g.query(q)
                            expected = [[True]] if op2[1](op1[1](c1[1], c2[1]), c3[1]) else []
                            if result.result_set != expected:
                                print(q)
                            assert result.result_set == expected

    def test03_filter_with_nan(self):
        res = self.g.query("WITH 1 AS x WHERE 0.0 / 0.0 = 0.0 / 0.0 RETURN x")
        assert res.result_set == []

        res = self.g.query("WITH 1 AS x WHERE 0.0 / 0.0 <> 0.0 / 0.0 RETURN x")
        assert res.result_set == [[1]]

    def test04_redundant_filter(self):
        q = """MATCH (n), (), ()
               WHERE ('a' <= ('km' + 'X'))
               RETURN *"""
        plan = self.g.explain(q)
        assert not 'Filter' in plan


    def test05_bulk_filter_matches_scalar_eval(self):
        # A filter on `var.prop <op> constant` runs through the columnar
        # comparison kernels, while the same expression in a RETURN is
        # evaluated per row. The two must agree for every property type.
        #
        # Issue #2582: the kernel answered `false` for every non-string cell of
        # `prop <> 'string'`, so `WHERE n.v <> 'abc'` dropped rows that
        # `RETURN n.v <> 'abc'` called true, and `WHERE a AND b` disagreed with
        # `WHERE a WITH n WHERE b`.
        g = self.db.select_graph("bulk_filter_parity")
        g.query("""CREATE (:V {k:'int', v:1}), (:V {k:'float', v:1.5}),
                          (:V {k:'bool', v:true}), (:V {k:'str', v:'abc'}),
                          (:V {k:'other', v:'Dhaka'}), (:V {k:'list', v:[1,2]}),
                          (:V {k:'missing'})""")
        g.query("MATCH (n:V {k:'point'}) DELETE n")
        g.query("CREATE (:V {k:'point'})")
        g.query("MATCH (n:V {k:'point'}) SET n.v = point({latitude:31.18, longitude:34.22})")

        for op in ['=', '<>', '<', '<=', '>', '>=']:
            for const in ["'abc'", '1', '1.5', 'true']:
                # what the per-row evaluator says, keyed by node
                scalar = g.query(f"MATCH (n:V) RETURN n.k, n.v {op} {const} ORDER BY n.k")
                expected = sorted([[k] for k, r in scalar.result_set if r is True])
                # what the columnar kernel says for the same predicate
                bulk = g.query(f"MATCH (n:V) WHERE n.v {op} {const} RETURN n.k ORDER BY n.k")
                assert sorted(bulk.result_set) == expected

        # `WHERE a AND b` must equal `WHERE a WITH n WHERE b`: the first is one
        # conjunction kernel, the second two separate filters.
        conj = g.query("MATCH (n:V) WHERE n.k <> 'zz' AND n.v <> 'abc' RETURN n.k ORDER BY n.k")
        split = g.query("MATCH (n:V) WHERE n.k <> 'zz' WITH n WHERE n.v <> 'abc' RETURN n.k ORDER BY n.k")
        assert conj.result_set == split.result_set
        # and parentheses, which keep the predicate off the kernel, must not
        # change the answer either
        paren = g.query("MATCH (n:V) WHERE (n.v <> 'abc') RETURN n.k ORDER BY n.k")
        plain = g.query("MATCH (n:V) WHERE n.v <> 'abc' RETURN n.k ORDER BY n.k")
        assert paren.result_set == plain.result_set

    def test06_bulk_paths_keep_integer_precision(self):
        # A mixed int/float property column must not be promoted to f64 by the
        # bulk paths: 9007199254740993 and 9007199254740992 are the same double,
        # so promotion would make the filter match the wrong row, print the
        # wrong number, and merge two grouping keys into one.
        g = self.db.select_graph("bulk_precision")
        g.query("CREATE (:P {v: 9007199254740993}), (:P {v: 1.5})")

        res = g.query("MATCH (n:P) WHERE n.v = 9007199254740992 RETURN count(n)")
        assert res.result_set == [[0]]

        res = g.query("MATCH (n:P) WHERE n.v = 9007199254740993 RETURN n.v")
        assert res.result_set == [[9007199254740993]]

        res = g.query("MATCH (n:P) WITH n.v AS k, count(*) AS c RETURN k ORDER BY k")
        assert res.result_set == [[1.5], [9007199254740993]]

    def test07_columnar_expressions_match_per_row(self):
        # Filters, projections and aggregate inputs are all evaluated column
        # at a time. The columnar walk must answer exactly what the per-row
        # evaluator answers for every operator, including three-valued logic
        # and the null/type edge cases.
        #
        # Getting a genuinely per-row reading takes some care, because
        # projections are columnar too now. `head([<expr>])` is the lever: a
        # list literal has no columnar arm, so the whole list subtree — and
        # therefore <expr> inside it — goes through the per-row evaluator,
        # while `WHERE <expr>` and `RETURN <expr>` stay columnar. All three
        # must agree.
        g = self.db.select_graph("columnar_expr_parity")
        g.query("""CREATE (:E {i:1, f:1.5, s:'abc', b:true, z:0}),
                          (:E {i:2, f:2.5, s:'abd', b:false, z:1}),
                          (:E {i:3, f:-1.0, s:'ABC', b:true, z:2}),
                          (:E {i:-4, s:'', b:false, z:3}),
                          (:E {i:0, f:0.0, z:4})""")

        exprs = [
            "n.i > 1", "n.i >= 1", "n.i < 1", "n.i <= 1", "n.i = 1", "n.i <> 1",
            "n.i % 2 = 0", "n.i * 2 + 1 > 3", "n.i - 1 <= 0", "n.i / 2 = 0",
            "n.f > 1.0", "n.i + n.f > 2.0", "n.i > n.z", "n.i = n.z",
            "n.f IS NULL", "n.f IS NOT NULL", "n.missing = 1", "n.missing <> 1",
            "n.b", "NOT n.b", "n.b AND n.i > 1", "n.b OR n.i > 1",
            "n.b XOR n.i > 1", "NOT (n.b AND n.i > 1)", "NOT n.missing",
            "n.i > 1 AND n.f > 1.0 AND n.s <> 'abc'",
            "n.i > 1 OR n.f > 1.0 OR n.s = 'abc'",
            "n.s STARTS WITH 'ab'", "n.s CONTAINS 'b'", "n.s ENDS WITH 'c'",
            "toUpper(n.s) = 'ABC'", "size(n.s) > 2", "n.s =~ 'ab.'",
            "n.i IN [1, 2]", "n.s IN ['abc', 'ABC']",
            "(CASE WHEN n.i > 1 THEN 'big' ELSE 'small' END) = 'big'",
            "(CASE n.i WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'many' END) = 'one'",
            # CASE must not evaluate a branch for rows that did not select it:
            # `n.z = 0` would divide by zero on the first row otherwise.
            "(CASE WHEN n.z = 0 THEN 0 ELSE 10 / n.z END) > 3",
            "coalesce(n.f, 0.0) > 1.0", "n.i > 1 = true",
        ]

        for expr in exprs:
            # per-row: the expression is computed by a projection the engine
            # cannot turn into a column reference, then compared as a variable
            scalar = g.query(f"MATCH (n:E) RETURN n.z AS z, {expr} AS v ORDER BY z")
            expected = sorted([[z] for z, v in scalar.result_set if v is True])
            columnar = g.query(f"MATCH (n:E) WHERE {expr} RETURN n.z AS z ORDER BY z")
            assert sorted(columnar.result_set) == expected

        # Aggregate inputs and grouping keys take the same columnar path.
        for expr in ["n.i * 3 + 1", "n.i % 2", "n.f * 2.0", "toUpper(n.s)",
                     "CASE WHEN n.i > 1 THEN n.i ELSE 0 END"]:
            rows = g.query(f"MATCH (n:E) RETURN n.z AS z, head([{expr}]) AS v ORDER BY z").result_set
            values = [v for _, v in rows if v is not None]
            agg = g.query(f"MATCH (n:E) RETURN count({expr}), collect({expr})")
            assert agg.result_set[0][0] == len(values)
            assert sorted(map(str, agg.result_set[0][1])) == sorted(map(str, values))

    def test08_columnar_and_or_short_circuit(self):
        # `A AND B` must not evaluate B for rows where A is already false: the
        # columnar walk narrows rows per conjunct, so a division by zero in B
        # stays unreached exactly as it does per row.
        g = self.db.select_graph("columnar_short_circuit")
        g.query("CREATE (:D {d: 0}), (:D {d: 1}), (:D {d: 2})")

        # d=1 -> 10, d=2 -> 5, both > 1; d=0 never reaches the division.
        res = g.query("MATCH (n:D) WHERE n.d <> 0 AND 10 / n.d > 1 RETURN count(n)")
        assert res.result_set == [[2]]

        res = g.query("MATCH (n:D) WHERE n.d = 0 OR 10 / n.d > 100 RETURN count(n)")
        assert res.result_set == [[1]]

        # …and a division that is genuinely reachable still raises.
        try:
            g.query("MATCH (n:D) WHERE 10 / n.d > 1 RETURN count(n)")
            assert False
        except redis.exceptions.ResponseError as e:
            assert "Division by zero" in str(e)

    def test09_case_value_form_null_subject(self):
        # `CASE x WHEN y` matching is `=`, and `null = null` is null, so a
        # null subject never selects a `WHEN null` arm and falls through to
        # ELSE (test_null_handling.py's `test09_null_simple_case` pins each
        # arm against the answer `=` itself gives it).
        #
        # What must never differ is *which path* computed it: the columnar
        # `CASE` and the per-row one have to agree on the null subject, which
        # is the invariant this test exists to hold.
        g = self.db.select_graph("case_value_form")
        g.query("UNWIND range(1, 5) AS i CREATE (:K {i: i})")

        for query, expected in [
            ("RETURN CASE null WHEN null THEN 'matched' ELSE 'else' END", 'else'),
            ("RETURN CASE 1 WHEN null THEN 'matched' ELSE 'else' END", 'else'),
            ("RETURN CASE null WHEN 1 THEN 'matched' ELSE 'else' END", 'else'),
            ("RETURN CASE 1 WHEN 1 THEN 'matched' ELSE 'else' END", 'matched'),
        ]:
            assert g.query(query).result_set == [[expected]]

        # Over a batch: columnar and per-row must return the same column.
        columnar = g.query(
            "MATCH (n:K) RETURN CASE n.missing WHEN null THEN 'matched' ELSE 'else' END AS v")
        per_row = g.query(
            "MATCH (n:K) RETURN head([CASE n.missing WHEN null THEN 'matched' ELSE 'else' END]) AS v")
        assert columnar.result_set == per_row.result_set
        assert columnar.result_set == [['else']] * 5

    def test10_filter_after_aggregating_with_is_not_pushed_into_one_branch(self):
        # A variable ID is an index into its own scope's env, so variables
        # bound before a WITH that aggregates share IDs with unrelated ones
        # bound after it. Filter push-down used to take the pre-WITH
        # variables as available inside the next MATCH, mistook `b` for
        # one of them, and pushed `c.v = b.v` into the `c` branch alone,
        # where `b` is unbound: every row was filtered out. Only results are
        # checked: a join under the Apply's Argument is deliberately not
        # turned into a Value Hash Join.
        g = self.db.select_graph("filter_after_aggregate")

        q = """CREATE (:B {v: 0}), (:B {v: 5})
               WITH count(*) AS s
               MATCH (b:B), (c:B) WHERE c.v = b.v
               RETURN count(*)"""
        self.env.assertEqual(g.query(q).result_set, [[2]])

        # The same shape without a write: two pre-WITH variables.
        for q, expected in [
            ("MATCH (x:B), (y:B) WITH count(*) AS s MATCH (b:B), (c:B) WHERE c.v = b.v RETURN count(*)", 2),
            ("MATCH (x:B), (y:B) WITH count(*) AS s MATCH (b:B), (c:B) WHERE c.v = b.v AND s > 0 RETURN count(*)", 2),
            ("MATCH (x:B), (y:B) WITH collect(x) AS s MATCH (b:B), (c:B) WHERE c.v >= b.v RETURN count(*)", 3),
            ("MATCH (x:B), (y:B) WITH count(*) AS s MATCH (b:B) MATCH (c:B) WHERE c.v = b.v RETURN count(*)", 2),
        ]:
            self.env.assertEqual(g.query(q).result_set, [[expected]], depth=1)

    def test11_filter_over_carried_variable_across_aggregating_with(self):
        # Variables a WITH carries over (an aggregating one included) are the
        # only ones visible above it; a filter must see those, not the
        # pre-WITH variable that happens to share the ID.
        g = self.db.select_graph("filter_carried_across_with")
        g.query("CREATE (:B {v: 0}), (:B {v: 5}), (:B {v: 5})")
        for q, expected in [
            ("MATCH (x:B) WITH x.v AS v, count(*) AS c MATCH (b:B) WHERE b.v = v RETURN v, c, count(b) ORDER BY v", [[0, 1, 1], [5, 2, 2]]),
            ("MATCH (x:B) WITH x.v AS v, count(*) AS c WHERE c > 1 MATCH (b:B), (d:B) WHERE d.v = v AND b.v = v RETURN v, count(*)", [[5, 4]]),
            ("MATCH (x:B) WITH x.v AS v, count(*) AS c ORDER BY c DESC LIMIT 1 MATCH (b:B), (d:B) WHERE d.v = b.v AND d.v = v RETURN v, c, count(*)", [[5, 2, 4]]),
        ]:
            self.env.assertEqual(g.query(q).result_set, expected, depth=1)

    def test12_nested_scopes_reusing_variable_ids(self):
        # CALL {} bodies, UNION branches and pattern predicates are scopes of
        # their own: their variables reuse the IDs of the outer ones, and the
        # outer WITH's hidden variables share them too. None of that may make a
        # predicate on `b` / `c` look satisfied by the wrong branch.
        g = self.db.select_graph("filter_nested_scopes")
        g.query("CREATE (:B {v: 0}), (:B {v: 5})")
        for q, expected in [
            # a subquery that joins on its own variables
            ("""MATCH (x:B), (y:B) WITH count(*) AS s
                CALL { MATCH (b:B), (c:B) WHERE c.v = b.v RETURN count(*) AS k }
                RETURN s, k""", [[4, 2]]),
            # a subquery with an aggregating WITH of its own, then a join
            ("""MATCH (x:B), (y:B) WITH count(*) AS s
                CALL { MATCH (x:B), (y:B) WITH count(*) AS t
                       MATCH (b:B), (c:B) WHERE c.v = b.v RETURN t, count(*) AS k }
                RETURN s, t, k""", [[4, 4, 2]]),
            # a subquery, then the same names joined again outside
            ("""MATCH (x:B), (y:B) WITH count(*) AS s
                CALL { MATCH (b:B), (c:B) WHERE c.v = b.v RETURN count(*) AS k }
                MATCH (b:B), (c:B) WHERE c.v = b.v RETURN s, k, count(*)""", [[4, 2, 2]]),
            # UNION branches repeating the names, one of them aggregating
            ("""MATCH (x:B), (y:B) WITH count(*) AS s
                MATCH (b:B), (c:B) WHERE c.v = b.v RETURN count(*)
                UNION ALL
                MATCH (b:B), (c:B) WITH count(*) AS s
                MATCH (x:B), (y:B) WHERE y.v = x.v RETURN count(*)""", [[2], [2]]),
            # a pattern predicate inside the filtered MATCH
            ("""MATCH (x:B), (y:B) WITH count(*) AS s
                MATCH (b:B), (c:B) WHERE c.v = b.v AND size([(b)-[:R]->(z) | 1]) = 0
                RETURN count(*)""", [[2]]),
        ]:
            self.env.assertEqual(sorted(g.query(q).result_set), sorted(expected), depth=1)

    def test13_subscript_as_predicate(self):
        # a subscript returns whatever the element is, so it is accepted as a
        # predicate and its type is checked at runtime, as in C
        # https://github.com/FalkorDB/FalkorDB/issues/3261
        g = self.db.select_graph("subscript_predicate")
        g.query("CREATE (:N {flags: [true, false]}), (:N {flags: [false]}), (:N)")

        for query, expected in [
            ("MATCH (n:N) WHERE n.flags[0] RETURN count(n)", [[1]]),
            ("MATCH (n:N) WHERE NOT n.flags[0] RETURN count(n)", [[1]]),
            ("WITH [true] AS l WHERE true AND l[0] RETURN 1", [[1]]),
            ("WITH {a: true} AS m WHERE m['a'] RETURN 1", [[1]]),
            ("WITH [null] AS l WHERE l[0] RETURN count(*)", [[0]]),
        ]:
            assert g.query(query).result_set == expected

        for query, error in [
            # a non-boolean element is a runtime type error
            ("WITH [1] AS l WHERE l[0] RETURN 1",
             "Type mismatch: expected Boolean but was Integer"),
            # a comprehension's predicate is checked the same way, not skipped
            ("WITH [[1]] AS lists RETURN [l IN lists WHERE l[0] | l]",
             "Type mismatch: expected Boolean but was Integer"),
            # a slice is always a list, never a predicate
            ("WITH [true] AS l WHERE l[0..1] RETURN 1",
             "Expected boolean predicate"),
        ]:
            try:
                g.query(query)
                assert False
            except redis.ResponseError as e:
                assert error in str(e)

    def test11_filter_after_with_keeps_its_own_variables(self):
        # Variable ids restart after a WITH, so a variable of the new scope
        # can share its id with one hidden below the WITH. That one must not
        # count as bound: the filter on `m` was pushed below the traverse
        # that binds `m` and dropped every row (#2557).
        g = self.db.select_graph("filter_after_with")
        g.query("""CREATE (p:Person {id:1}), (f:Person {id:2}), (p)-[:KNOWS]->(f),
                          (m1:Post {id:10}), (m2:Post {id:11}),
                          (m1)-[:HAS_CREATOR]->(f), (m2)-[:HAS_CREATOR]->(f)""")

        for pred, expected in [("m.id < 999", 2), ("m.id = 10", 1),
                               ("999 > m.id", 2), ("m.id <> 5", 2)]:
            res = g.query(f"""MATCH (root:Person {{id:1}})-[:KNOWS]-(friend:Person)
                              WITH collect(friend) AS friends
                              UNWIND friends AS f
                              MATCH (f)<-[:HAS_CREATOR]-(m:Post)
                              WHERE {pred}
                              RETURN count(m)""")
            assert res.result_set == [[expected]]

        # The same collision through an Apply: the WHERE of an OPTIONAL MATCH
        # after an aggregating WITH must stay above the traverse binding `r`.
        g.query("CREATE (:Rule {status:'revoked'})-[:SCOPED_TO]->(:Person {id:3})")
        res = g.query("""MATCH (p:Person {id:3})
                         OPTIONAL MATCH (r0:Rule)-[:SCOPED_TO]->(p)
                         WITH p, count(r0) AS n
                         OPTIONAL MATCH (r:Rule)-[:SCOPED_TO]->(p)
                         WHERE r.status = 'revoked'
                         RETURN n, r.status""")
        assert res.result_set == [[1, 'revoked']]

    def test11_optional_match_degrees_across_with(self):
        # Outer-join aggregations chained through WITH reuse variable ids
        # (u, v, du, ... restart after every WITH), so a filter of a later
        # OPTIONAL MATCH was pushed below the traverse binding its variable and
        # the sums came out as -12 instead of 25 (#3371). Expected values are
        # what C returns: central_sum - 3 * triangles = simple 4-node paths.
        cases = [
            ([(1, 2)], [[1, 2, 0, 0, 0]], 0, 0, 0),
            ([(1, 2), (2, 3), (3, 4)],
             [[1, 2, 0, 1, 0], [2, 3, 1, 1, 1], [3, 4, 1, 0, 0]], 1, 0, 1),
            ([(1, 2), (1, 3), (2, 3)],
             [[1, 2, 1, 1, 1], [1, 3, 1, 1, 1], [2, 3, 1, 1, 1]], 3, 1, 0),
            ([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4), (1, 5), (2, 6)],
             [[1, 2, 3, 3, 9], [1, 3, 3, 2, 6], [1, 4, 3, 2, 6],
              [1, 5, 3, 0, 0], [2, 3, 3, 2, 6], [2, 4, 3, 2, 6],
              [2, 6, 3, 0, 0], [3, 4, 2, 2, 4]], 37, 4, 25),
        ]
        degrees = """MATCH (u:MT04)-[:E04]-(v:MT04) WHERE u.id<v.id
                     OPTIONAL MATCH (u)-[ru:E04]-(nu:MT04) WHERE nu<>v
                     WITH u,v,count(ru) AS du
                     OPTIONAL MATCH (v)-[rv:E04]-(nv:MT04) WHERE nv<>u
                     WITH u,v,du,count(rv) AS dv """
        for i, (edges, per_edge, central, triangles, paths) in enumerate(cases):
            g = self.db.select_graph(f"degrees_across_with_{i}")
            nodes = sorted({n for e in edges for n in e})
            pattern = [f"(v{n}:MT04 {{id: {n}}})" for n in nodes]
            pattern += [f"(v{a})-[:E04]->(v{b})" for a, b in edges]
            g.query("CREATE " + ", ".join(pattern))

            res = g.query(degrees + "RETURN u.id,v.id,du,dv,du*dv ORDER BY u.id,v.id")
            assert res.result_set == per_edge

            res = g.query(degrees + """WITH sum(du*dv) AS central_sum
                OPTIONAL MATCH p=(a:MT04)-[:E04]-(b:MT04)-[:E04]-(c:MT04)-[:E04]-(a)
                WHERE a.id<b.id AND b.id<c.id
                WITH central_sum, count(p) AS triangles
                RETURN central_sum, triangles, central_sum-3*triangles""")
            assert res.result_set == [[central, triangles, paths]]

    def test12_filter_after_unwind_stays_above_the_unwind(self):
        # `x` (bound by the UNWIND) shared an id with a variable inside the
        # CALL {} body below it, so `WHERE x = 2` was pushed below the UNWIND
        # and rejected every row. C returns 2.
        g = self.db.select_graph("filter_above_unwind")
        g.query("CREATE (:A), (:A)")
        res = g.query("""CALL { CREATE () } UNWIND [1, 2] AS x
                         MATCH (n:A) WHERE x = 2 RETURN count(*)""")
        assert res.result_set == [[2]]

    def test13_filter_after_hidden_scope_variables(self):
        # What a plan subtree binds is what leaves its `WITH` / existence
        # check, not the variables hidden below them: the copy a WITH keeps
        # for its ORDER BY is reported under its output variable, and the
        # branch of a pattern predicate under a SemiApply is not reported at
        # all. Ids restart per scope, so a hidden one must not pass for the
        # variable a later MATCH reuses it for (#2557).
        g = self.db.select_graph("filter_after_hidden_scope")
        g.query("""CREATE (a:A {w:1, p:1}), (b:B {p:1, w:2}), (a)-[:R]->(b),
                          (b)-[:R]->(:C {p:1}), (:D {p:1})""")
        for q, expected in [
            ("""MATCH (a:A)-[:R]->(b) WITH a.w AS w ORDER BY b.w, a.p
                MATCH (x)-[:R]->(y) WHERE y.p = 1 AND x.p = 1 RETURN count(*)""", 2),
            ("""MATCH (a) WHERE (a)-[:R]->(:B) WITH a.p AS p ORDER BY a.w
                MATCH (m)-[:R]->(n) WHERE n.p = 1 RETURN count(*)""", 2),
            ("""MATCH (a) WHERE NOT (a)-[:R]->() OR (a)-[:R]->(:B)
                WITH a.p AS p ORDER BY a.w
                MATCH (m)-[:R]->(n) WHERE n.p = 1 RETURN count(*)""", 6),
            ("""MATCH (a) WHERE (a)-[:R]->(:B) WITH a.p AS p, count(*) AS c ORDER BY p
                MATCH (m)-[:R]->(n) WHERE n.p = 1 RETURN count(*)""", 2),
        ]:
            res = g.query(q)
            assert res.result_set == [[expected]]

    def test14_literal_maps_and_lists_in_a_filter(self):
        # A map or list literal that reads nothing from the row is built once
        # per batch, and a function over it is called once. That must not
        # change an answer: a literal is the parameter it could have been, a
        # literal that reads the row stays per row, and `rand()` inside one is
        # still drawn per row.
        g = self.db.select_graph("filter_literal_maps")
        g.query("""UNWIND range(1, 1000) AS i
                   CREATE (:N {v: i, loc: point({latitude: i / 100.0, longitude: 0})})""")
        pairs = [
            ("MATCH (n:N) WHERE distance(n.loc, point({latitude: 5, longitude: 0})) < 100000 RETURN count(n)",
             "MATCH (n:N) WHERE distance(n.loc, point($c)) < 100000 RETURN count(n)"),
            # `-0.5` is an operator over a constant, and so is the CASE
            ("MATCH (n:N) WHERE distance(n.loc, point({latitude: CASE WHEN 1 > 0 THEN 5 ELSE 6 END, "
             "longitude: -0.5})) < 100000 RETURN count(n)",
             "MATCH (n:N) WHERE distance(n.loc, point($c2)) < 100000 RETURN count(n)"),
            ("MATCH (n:N) WHERE n.v IN [1, 2, 3 + 4, toInteger('500')] RETURN count(n)",
             "MATCH (n:N) WHERE n.v IN $l RETURN count(n)"),
            ("MATCH (n:N) WHERE size(keys({a: 1, b: [2, 3]})) + n.v > 998 RETURN count(n)",
             "MATCH (n:N) WHERE $two + n.v > 998 RETURN count(n)"),
        ]
        params = {"c": {"latitude": 5, "longitude": 0}, "c2": {"latitude": 5, "longitude": -0.5},
                  "l": [1, 2, 7, 500], "two": 2}
        for literal, param in pairs:
            want = g.query(param, params).result_set
            assert want[0][0] > 0, param
            assert g.query(literal).result_set == want, literal

        # reads the row: per row
        res = g.query("MATCH (n:N) WHERE {a: n.v}.a > 500 AND [n.v][0] <= 600 RETURN count(n)")
        assert res.result_set == [[100]]
        # rand() is per row, inside a literal too: a single draw would keep
        # all 1000 rows or none
        for q in ["MATCH (n:N) WHERE {r: rand()}.r < 0.5 RETURN count(n)",
                  "MATCH (n:N) WHERE [rand()][0] < 0.5 RETURN count(n)"]:
            count = g.query(q).result_set[0][0]
            assert 0 < count < 1000, f"{q}: {count}"
        g.delete()

    # Filter ordering after the optimizer merges stacked filters. Every query goes through common.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_stacked_filters_keep_their_order(self):
        # The optimizer merges the second MATCH's filter into the first's. The
        # first one must still run first: it is what keeps `1 / (n.v - 1)` from
        # dividing by zero.
        query(self.checked_graph, "UNWIND range(1, 5) AS i CREATE (:N {v: i})", write=True)
        res = query(self.checked_graph, 
            "MATCH (n:N) WHERE n.v <> 1 MATCH (m:N) WHERE 1 / (n.v - 1) = 0 RETURN count(*)"
        )
        assert res.result_set == [[15]]
        res = query(self.checked_graph, 
            "MATCH (n:N) WHERE n.v > 1 WITH n MATCH (m:N) WHERE m.v % (n.v - 1) = 0 RETURN count(*)"
        )
        assert res.result_set == [[9]]
