import math
from common import *

GRAPH_ID = "order_by_test"

class testOrderBy(FlowTestsBase):
    def __init__(self):
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)
        self.populate_graph()

    def populate_graph(self):
        self.graph.query("""CREATE (:Person {id: 622, name: 'Mo'}),
                                   (:Person {id: 819, name: 'Bing'}),
                                   (:Person {id: 819, name: 'Qiu'})""")

    def test01_multiple_order_by(self):
        # Query with multiple order by operation
        q = """MATCH (n:Person) RETURN n.id, n.name ORDER BY n.id DESC, n.name ASC"""
        expected = [[819, "Bing"], [819, "Qiu"], [622, "Mo"]]
        actual_result = self.graph.query(q)
        self.env.assertEqual(actual_result.result_set, expected)

        # Same query with limit, force use heap sort
        q = """MATCH (n:Person) RETURN n.id, n.name ORDER BY n.id DESC, n.name ASC LIMIT 10"""
        actual_result = self.graph.query(q)
        self.env.assertEqual(actual_result.result_set, expected)

    def test02_foreach(self):
        """Tests that ORDER BY works properly with FOREACH before it"""

        res = self.graph.query("CREATE (:N {v: 1}), (:N {v: 2})")
        self.env.assertEqual(res.nodes_created, 2)

        res = self.graph.query(
            """
            MATCH (n:N)
            FOREACH(node in [n] |
                SET n.v = n.v
            )
            RETURN n
            ORDER BY n.v DESC
            """
        )

        # assert the order of the results
        self.env.assertEqual(res.result_set[0][0], Node(labels='N', properties={'v': 2}))
        self.env.assertEqual(res.result_set[1][0], Node(labels='N', properties={'v': 1}))

        res = self.graph.query(
            """
            MATCH (n:N)
            FOREACH(node in [n] |
                SET n.v = n.v
            )
            RETURN n
            ORDER BY n.v ASC
            """
        )

        # assert the order of the results
        self.env.assertEqual(res.result_set[0][0], Node(labels='N', properties={'v': 1}))
        self.env.assertEqual(res.result_set[1][0], Node(labels='N', properties={'v': 2}))

    def test03_order_by_projected_exp(self):
        """order-by accesses projected alias by its original form"""

        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element.v AS X
               ORDER BY element.v
               RETURN X"""

        expected = [[1], [2], [3]]

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

    def test04_order_by_alias_prop(self):
        """order-by access projected alias by its original name"""

        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v
               RETURN X"""

        expected = [[{'v':1}], [{'v':2}], [{'v':3}]]

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v + 12 + element.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY X.v + 12 + element.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v + 12 + X.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY X.v + 12 + X.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        # combine the two types of order-by rewritting
        q = """UNWIND [{v:3, y:3}, {v:1, y:1}, {v:2, y:2}] AS element
               WITH element AS X, element.y AS Y
               ORDER BY toInteger(element.v) + 12 + element.y, 1 + toInteger(element.y) + 2
               RETURN X"""

        expected = [[{'v':1, 'y':1}], [{'v':2, 'y':2}], [{'v':3, 'y':3}]]
        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

    def test05_order_by_nonprojected(self):
        """order-by reference non-projected variables"""

        # `Y` is implicitly added to the projected clause
        q = """UNWIND [3, 1, 2] AS X
               UNWIND [3, 1, 2] AS Y
               WITH X
               ORDER BY Y, X
               RETURN X"""

        expected = [[1], [2], [3], [1], [2], [3], [1], [2], [3]]
        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

        q = """UNWIND [1, 2] AS X
               UNWIND [1, 2] AS Y
               WITH X
               ORDER BY Y + X + 1, X
               RETURN X"""

        expected = [[1], [1], [2], [2]]
        actual = self.graph.query(q).result_set
        self.env.assertEqual(actual, expected)

    def test06_order_by_unallowed(self):
        """order-by can not refer to non-projected variabels in aggregation scope"""

        q = """UNWIND [1, 2, 3] AS X
               WITH count(X) AS cnt
               ORDER BY X
               RETURN cnt"""

        try:
            self.graph.query(q).result_set
            self.env.assertTrue(False and "should fail")
        except Exception as e:
            self.env.assertContains("ORDER BY cannot reference variables not projected", str(e))

    def test07_order_aggregation(self):
        """computing an aggregation expression within the ORDER-BY clause
           should fail"""

        q = "UNWIND range (0, 9) AS x RETURN x ORDER BY MAX(x)"

        try:
            res = self.graph.query(q).result_set
            self.env.assertTrue(False and "expecting a failure")
        except Exception as e:
            self.env.assertContains("failed to map aggregation expression", str(e))

    def test08_order_variable_length_paths_by_length(self):
        """ordering variable length paths by a non-projected length(p)"""

        # See https://github.com/FalkorDB/FalkorDB/issues/303 - paths were
        # emitted out of order whenever length(p) was only a sort key and not
        # part of the projection.
        g = self.db.select_graph("order_by_path_length")

        try:
            g.query("""CREATE (a:City {name: 'A'}), (b:City {name: 'B'}),
                              (c:City {name: 'C'}), (d:City {name: 'D'}),
                              (e:City {name: 'E'}), (f:City {name: 'F'}),
                              (g:City {name: 'G'}),
                              (a)-[:Road]->(b), (a)-[:Road]->(c), (a)-[:Road]->(d),
                              (b)-[:Road]->(e), (b)-[:Road]->(d),
                              (d)-[:Road]->(e), (c)-[:Road]->(f),
                              (d)-[:Road]->(c), (d)-[:Road]->(f),
                              (e)-[:Road]->(g), (f)-[:Road]->(g)""")

            # 8 paths lead from A to G, of lengths 3, 3, 3, 3, 4, 4, 4 and 5
            q = """MATCH p = (:City {name: 'A'})-[*]->(:City {name: 'G'})
                   RETURN [n IN nodes(p) | n.name] AS names
                   ORDER BY length(p)"""

            # length(p) is one less than the number of nodes on the path, so the
            # projected names let us recompute the sort key the server used
            lengths = [len(row[0]) - 1 for row in g.query(q).result_set]
            self.env.assertEqual(lengths, [3, 3, 3, 3, 4, 4, 4, 5])

            res = g.query(q + " DESC").result_set
            lengths = [len(row[0]) - 1 for row in res]
            self.env.assertEqual(lengths, [5, 4, 4, 4, 3, 3, 3, 3])

            # every path must still start at A and end at G
            for row in res:
                self.env.assertEqual(row[0][0], 'A')
                self.env.assertEqual(row[0][-1], 'G')
        finally:
            # the graph is local to this test - drop it so a repeated run does
            # not accumulate duplicate cities and roads
            g.delete()


    def test09_order_by_is_a_total_order(self):
        """ORDER BY must never crash on NaN, Int/Float near 2^53 or maps.

        The sort comparator was not a total order, and Rust's sort panics once
        it notices (from ~21 rows), taking the server down (#2891)."""

        g = self.db.select_graph("order_by_total_order")
        nan = float('nan')
        floats = [1.0, 6.0, nan, 2.0, nan, 1.0, 3.0, 20.0, 1.0, 12.0, nan, nan,
                  4.0, nan, nan, nan, 5.0, nan, 6.0, 17.0, 18.0]
        numbers = sorted(f for f in floats if not math.isnan(f))
        nans = len(floats) - len(numbers)

        try:
            literal = ", ".join("0.0 / 0.0" if math.isnan(f) else repr(f) for f in floats)
            g.query(f"UNWIND [{literal}] AS v CREATE (:N {{v: v}})")

            # full sort and top-k (LIMIT), both directions: numbers, then NaN
            for suffix in ["", " LIMIT 100"]:
                res = g.ro_query("MATCH (n:N) RETURN n.v ORDER BY n.v" + suffix).result_set
                vs = [row[0] for row in res]
                self.env.assertEqual(vs[:len(numbers)], numbers)
                self.env.assertTrue(all(math.isnan(v) for v in vs[len(numbers):]))
                self.env.assertEqual(len(vs), len(floats))

                res = g.ro_query("MATCH (n:N) RETURN n.v ORDER BY n.v DESC" + suffix).result_set
                vs = [row[0] for row in res]
                self.env.assertTrue(all(math.isnan(v) for v in vs[:nans]))
                self.env.assertEqual(vs[nans:], numbers[::-1])

            # integers and floats compare by exact value, not through `as f64`
            p53 = 2 ** 53
            mixed = [p53 - 1 + (i * 7) % 4 for i in range(24)]
            mixed = [v if i % 2 == 0 else float(v) for i, v in enumerate(mixed)]
            literal = ", ".join(repr(v) for v in mixed)
            # return positions: the reply formats floats with limited precision
            res = g.query(f"""WITH [{literal}] AS l
                              UNWIND range(0, size(l) - 1) AS i
                              RETURN i ORDER BY l[i]""").result_set
            # Python compares int and float exactly, and its sort is stable
            self.env.assertEqual([r[0] for r in res],
                                 sorted(range(len(mixed)), key=lambda i: mixed[i]))

            # maps: key count, then keys, then values in key order
            res = g.query("""UNWIND range(1, 8) AS i
                             UNWIND [{a: 1, b: 2}, {a: 's', b: 3}, {a: 1, b: 1}] AS m
                             RETURN m ORDER BY m""").result_set
            self.env.assertEqual([r[0] for r in res],
                                 [{'a': 's', 'b': 3}] * 8 + [{'a': 1, 'b': 1}] * 8 +
                                 [{'a': 1, 'b': 2}] * 8)

            # list.sort and percentiles sort with the same order
            literal = ", ".join("0.0 / 0.0" if math.isnan(f) else repr(f) for f in floats)
            res = g.query(f"RETURN list.sort([{literal}])").result_set[0][0]
            self.env.assertEqual(res[:len(numbers)], numbers)
            self.env.assertTrue(all(math.isnan(v) for v in res[len(numbers):]))
            res = g.query(f"UNWIND [{literal}] AS x RETURN percentileDisc(x, 0.5)").result_set
            self.env.assertEqual(res[0][0], 17.0)
        finally:
            g.delete()

    def test_order_by_repeating_a_projection(self):
        """ORDER BY that repeats a projected expression sorts on the same
        values wherever the repeat sits, including inside expressions that
        bind their own names (#2925)"""
        g = self.db.select_graph("order_by_projection_repeat")
        try:
            # not monotone in i, so a wrongly rewritten key changes the order
            g.query("UNWIND [2, -3, 1] AS i CREATE (:N {i: i})")
            for q, expected in [
                # the whole expression, the expression inside a larger one
                ("MATCH (n:N) RETURN n.i AS x ORDER BY n.i DESC", [[2], [1], [-3]]),
                ("MATCH (n:N) RETURN n.i AS x ORDER BY n.i * n.i DESC", [[-3], [2], [1]]),
                ("MATCH (n:N) RETURN n.i * n.i AS x ORDER BY n.i * n.i + 1 DESC", [[9], [4], [1]]),
                # the comprehension variable shadows the projected alias `x`
                # in the body, but not in the iterable
                ("MATCH (n:N) RETURN n.i AS x ORDER BY [x IN [1] | n.i * n.i][0] DESC", [[-3], [2], [1]]),
                ("MATCH (n:N) RETURN n.i AS x ORDER BY reduce(x = 0, y IN [1] | n.i * n.i) DESC", [[-3], [2], [1]]),
                ("MATCH (n:N) RETURN n.i AS x ORDER BY [y IN [n.i * n.i] | y][0] DESC", [[-3], [2], [1]]),
                ("MATCH (n:N) RETURN n.i AS x ORDER BY head([x IN [n.i * n.i] | x]) DESC", [[-3], [2], [1]]),
            ]:
                self.env.assertEqual(g.query(q).result_set, expected, message=q)

            res = g.query("MATCH (n:N) RETURN count(n) AS c ORDER BY count(n)").result_set
            self.env.assertEqual(res, [[3]])
        finally:
            g.delete()

    def test_order_by_alias_named_like_the_internal_aggregate_slot(self):
        """The slot the parser gives every aggregate call is not a name: a
        query's own alias, backquoted or not, may be called anything,
        including what the slot used to be called."""
        g = self.db.select_graph("order_by_slot_name")
        try:
            g.query("UNWIND [2, -3, 1, 1] AS i CREATE (:N {i: i})")
            name = "__agg_order_by_placeholder__"
            for q, expected in [
                (f"MATCH (n:N) RETURN n.i AS {name} ORDER BY {name} DESC", [[2], [1], [1], [-3]]),
                (f"MATCH (n:N) RETURN n.i AS `{name}` ORDER BY n.i", [[-3], [1], [1], [2]]),
                (f"MATCH (n:N) RETURN n.i AS `{name}`, count(*) AS c ORDER BY c DESC, `{name}`",
                 [[1, 2], [-3, 1], [2, 1]]),
                (f"MATCH (n:N) WITH n.i AS x WITH x, 7 AS `{name}` RETURN DISTINCT `{name}`", [[7]]),
                (f"MATCH (n:N) RETURN count(n) AS c, n.i < 2 AS `{name}` ORDER BY count(n), `{name}`",
                 [[1, False], [3, True]]),
            ]:
                self.env.assertEqual(g.query(q).result_set, expected, message=q)
        finally:
            g.delete()

    def test10_top_k_property_keys_match_full_sort(self):
        """ORDER BY ... LIMIT k (the top-k heap) keeps exactly the first k rows
        of the full sort when its keys are node properties read in bulk, with
        nulls, missing properties, mixed types and ties on the first key."""
        g = self.db.select_graph("order_by_top_k_props")
        try:
            # v: ints, floats, strings, null-by-absence; w breaks the v ties
            g.query("""UNWIND range(0, 2999) AS i
                       CREATE (:T {i: i,
                                   v: CASE i % 5 WHEN 0 THEN i % 7
                                                 WHEN 1 THEN toFloat(i % 11) / 2
                                                 WHEN 2 THEN toString(i % 3)
                                                 WHEN 3 THEN null
                                                 ELSE i % 13 END,
                                   w: (i * 7919) % 3001})""")
            for order in ["n.v, n.w", "n.v DESC, n.w", "n.w DESC, n.v",
                          "n.v, n.i DESC"]:
                full = g.query(f"MATCH (n:T) RETURN n.i ORDER BY {order}").result_set
                for k in [1, 10, 250, 1500]:
                    top = g.query(f"MATCH (n:T) RETURN n.i ORDER BY {order} LIMIT {k}").result_set
                    self.env.assertEqual(top, full[:k])
                    # SKIP shares the heap (capacity skip + limit)
                    top = g.query(f"MATCH (n:T) RETURN n.i ORDER BY {order} SKIP 7 LIMIT {k}").result_set
                    self.env.assertEqual(top, full[7:7 + k])
        finally:
            g.delete()
