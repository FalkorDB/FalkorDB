import math
from common import *
from checked_query import delete_graph, query, query_exception

GRAPH_ID = "order_by_test"

class testOrderBy(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("order_by_aggregate_checked")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def populate_graph(cls):
        cls.graph.query("""CREATE (:Person {id: 622, name: 'Mo'}),
                                   (:Person {id: 819, name: 'Bing'}),
                                   (:Person {id: 819, name: 'Qiu'})""")

    def test01_multiple_order_by(self):
        # Query with multiple order by operation
        q = """MATCH (n:Person) RETURN n.id, n.name ORDER BY n.id DESC, n.name ASC"""
        expected = [[819, "Bing"], [819, "Qiu"], [622, "Mo"]]
        actual_result = self.graph.query(q)
        assert actual_result.result_set == expected

        # Same query with limit, force use heap sort
        q = """MATCH (n:Person) RETURN n.id, n.name ORDER BY n.id DESC, n.name ASC LIMIT 10"""
        actual_result = self.graph.query(q)
        assert actual_result.result_set == expected

    def test02_foreach(self):
        """Tests that ORDER BY works properly with FOREACH before it"""

        res = self.graph.query("CREATE (:N {v: 1}), (:N {v: 2})")
        assert res.nodes_created == 2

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
        assert res.result_set[0][0] == Node(labels='N', properties={'v': 2})
        assert res.result_set[1][0] == Node(labels='N', properties={'v': 1})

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
        assert res.result_set[0][0] == Node(labels='N', properties={'v': 1})
        assert res.result_set[1][0] == Node(labels='N', properties={'v': 2})

    def test03_order_by_projected_exp(self):
        """order-by accesses projected alias by its original form"""

        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element.v AS X
               ORDER BY element.v
               RETURN X"""

        expected = [[1], [2], [3]]

        actual = self.graph.query(q).result_set
        assert actual == expected

    def test04_order_by_alias_prop(self):
        """order-by access projected alias by its original name"""

        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v
               RETURN X"""

        expected = [[{'v':1}], [{'v':2}], [{'v':3}]]

        actual = self.graph.query(q).result_set
        assert actual == expected

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v + 12 + element.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        assert actual == expected

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY X.v + 12 + element.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        assert actual == expected

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY element.v + 12 + X.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        assert actual == expected

        # nest replaced expression within a larger expression
        q = """UNWIND [{v:3}, {v:1}, {v:2}] AS element
               WITH element AS X
               ORDER BY X.v + 12 + X.v
               RETURN X"""

        actual = self.graph.query(q).result_set
        assert actual == expected

        # combine the two types of order-by rewritting
        q = """UNWIND [{v:3, y:3}, {v:1, y:1}, {v:2, y:2}] AS element
               WITH element AS X, element.y AS Y
               ORDER BY toInteger(element.v) + 12 + element.y, 1 + toInteger(element.y) + 2
               RETURN X"""

        expected = [[{'v':1, 'y':1}], [{'v':2, 'y':2}], [{'v':3, 'y':3}]]
        actual = self.graph.query(q).result_set
        assert actual == expected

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
        assert actual == expected

        q = """UNWIND [1, 2] AS X
               UNWIND [1, 2] AS Y
               WITH X
               ORDER BY Y + X + 1, X
               RETURN X"""

        expected = [[1], [1], [2], [2]]
        actual = self.graph.query(q).result_set
        assert actual == expected

    def test06_order_by_unallowed(self):
        """order-by can not refer to non-projected variabels in aggregation scope"""

        q = """UNWIND [1, 2, 3] AS X
               WITH count(X) AS cnt
               ORDER BY X
               RETURN cnt"""

        try:
            self.graph.query(q).result_set
            assert False and "should fail"
        except Exception as e:
            assert "ORDER BY cannot reference variables not projected" in str(e)

    def test07_order_aggregation(self):
        """computing an aggregation expression within the ORDER-BY clause
           should fail"""

        q = "UNWIND range (0, 9) AS x RETURN x ORDER BY MAX(x)"

        try:
            res = self.graph.query(q).result_set
            assert False and "expecting a failure"
        except Exception as e:
            assert "failed to map aggregation expression" in str(e)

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
            assert lengths == [3, 3, 3, 3, 4, 4, 4, 5]

            res = g.query(q + " DESC").result_set
            lengths = [len(row[0]) - 1 for row in res]
            assert lengths == [5, 4, 4, 4, 3, 3, 3, 3]

            # every path must still start at A and end at G
            for row in res:
                assert row[0][0] == 'A'
                assert row[0][-1] == 'G'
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
                assert vs[:len(numbers)] == numbers
                assert all(math.isnan(v) for v in vs[len(numbers):])
                assert len(vs) == len(floats)

                res = g.ro_query("MATCH (n:N) RETURN n.v ORDER BY n.v DESC" + suffix).result_set
                vs = [row[0] for row in res]
                assert all(math.isnan(v) for v in vs[:nans])
                assert vs[nans:] == numbers[::-1]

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
            assert [r[0] for r in res] == sorted(range(len(mixed)), key=lambda i: mixed[i])

            # maps: key count, then keys, then values in key order
            res = g.query("""UNWIND range(1, 8) AS i
                             UNWIND [{a: 1, b: 2}, {a: 's', b: 3}, {a: 1, b: 1}] AS m
                             RETURN m ORDER BY m""").result_set
            assert [r[0] for r in res] == ([{'a': 's', 'b': 3}] * 8 + [{'a': 1, 'b': 1}] * 8 +
                                 [{'a': 1, 'b': 2}] * 8)

            # list.sort and percentiles sort with the same order
            literal = ", ".join("0.0 / 0.0" if math.isnan(f) else repr(f) for f in floats)
            res = g.query(f"RETURN list.sort([{literal}])").result_set[0][0]
            assert res[:len(numbers)] == numbers
            assert all(math.isnan(v) for v in res[len(numbers):])
            res = g.query(f"UNWIND [{literal}] AS x RETURN percentileDisc(x, 0.5)").result_set
            assert res[0][0] == 17.0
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
                    assert top == full[:k]
                    # SKIP shares the heap (capacity skip + limit)
                    top = g.query(f"MATCH (n:T) RETURN n.i ORDER BY {order} SKIP 7 LIMIT {k}").result_set
                    assert top == full[7:7 + k]
        finally:
            g.delete()

    # ORDER BY aggregate binding. Every query goes through checked_query.query, which also runs reads on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_order_by_aggregate_matches_projection_only_on_equal_constants(self):
        """An ORDER BY aggregate binds to a projected aggregate only when their
        constants are equal values, as in C (#3236): `3` matches `3.0`, but `4.0`
        does not match `3`, and `null` does not match `7`."""
        query(self.checked_graph, "UNWIND range(1, 6) AS i CREATE (:N {g: i % 2, v: i})", write=True)
        try:
            for order_by in [
                "max(n.v % 4.0)",
                "max(coalesce(n.x, null))",
                "max(n.v % '3')",
            ]:
                try:
                    self.checked_graph.query(
                        f"MATCH (n:N) RETURN n.g AS g, max(n.v % 3) AS m, max(coalesce(n.x, 7)) AS c ORDER BY {order_by}"
                    )
                except ResponseError as e:
                    assert "failed to map aggregation expression" in str(e), order_by
                else:
                    assert False, f"ORDER BY {order_by} should be rejected"

            for order_by in ["max(n.v % 3)", "max(n.v % 3.0)"]:
                res = query(self.checked_graph,
                    f"MATCH (n:N) RETURN n.g AS g, max(n.v % 3) AS m ORDER BY {order_by} DESC, g"
                )
                assert res.result_set == [[0, 2], [1, 2]], order_by

            # quantifiers that differ only in kind are different aggregates
            projected = "max(all(x IN [1, 2] WHERE x > 1))"
            query_exception(self.checked_graph,
                f"MATCH (n:N) RETURN n.g AS g, {projected} AS m ORDER BY max(any(x IN [1, 2] WHERE x > 1))",
                "failed to map aggregation expression",
            )
            res = query(self.checked_graph,
                f"MATCH (n:N) RETURN n.g AS g, {projected} AS m ORDER BY {projected}, g"
            )
            assert res.result_set == [[0, False], [1, False]]
        finally:
            query(self.checked_graph, "MATCH (n:N) DETACH DELETE n", write=True)
