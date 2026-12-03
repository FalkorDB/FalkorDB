from common import *
import re

values = ["str1", "str2", False, True, 5, 10.5]
GRAPH_ID = "with_caluse"

class testWithClause(FlowTestsBase):
    def __init__(self):
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)
        self.populate_graph()
 
    def populate_graph(self):
        # Populate a graph with two labels, each containing the same property values but different keys.
        # Each node pair is connected by an edge from label_a to label_b
        nodes = []
        edges = []
        for idx, v in enumerate(values):
            src  = Node(alias=f"s{idx}", labels="label_a", properties={"a_val": v, "a_idx": idx})
            dest = Node(alias=f"t{idx}", labels="label_b", properties={"b_val": v, "b_idx": idx})
            e    = Edge(src, 'connects', dest, properties={"edgeval": idx})
            nodes.append(src)
            nodes.append(dest)
            edges.append(e)

        nodes_str = [str(n) for n in nodes]
        edges_str = [str(e) for e in edges]
        self.graph.query(f"CREATE {','.join(nodes_str + edges_str)}")
    
    # Verify that graph entities specified in a WITH clause are returned properly
    def test01_with_scalar_read_queries(self):
        query = """MATCH (a:label_a) WITH a.a_val AS val RETURN val ORDER BY val"""
        actual_result = self.graph.query(query)
        expected = [['str1'],
                    ['str2'],
                    [False],
                    [True],
                    [5],
                    [10.5]]
        self.env.assertEqual(actual_result.result_set, expected)


        query = """MATCH (a:label_a) WITH a.a_val AS val ORDER BY val SKIP 1 LIMIT 1 RETURN val"""
        actual_result = self.graph.query(query)
        expected = [['str2']]
        self.env.assertEqual(actual_result.result_set, expected)


        query = """MERGE (a:label_a {a_val: 5}) WITH a.a_val AS val ORDER BY val RETURN val"""
        actual_result = self.graph.query(query)
        expected = [[5]]
        self.env.assertEqual(actual_result.properties_set, 0)

        self.env.assertEqual(actual_result.result_set, expected)


        # Merge on existing edge
        query = """MERGE ()-[e:connects {edgeval: 5}]->() WITH e.edgeval AS val RETURN val"""
        actual_result = self.graph.query(query)
        expected = [[5]]
        self.env.assertEqual(actual_result.properties_set, 0)

        self.env.assertEqual(actual_result.result_set, expected)

    def test02_with_arithmetic_op_read_queries(self):
        # Iterate over nodes
        query = """MATCH (a) WITH ID(a) AS id RETURN id ORDER BY id"""
        actual_result = self.graph.query(query)
        expected = [[0],
                    [1],
                    [2],
                    [3],
                    [4],
                    [5],
                    [6],
                    [7],
                    [8],
                    [9],
                    [10],
                    [11]]
        self.env.assertEqual(actual_result.result_set, expected)

        # Iterate over edges
        query = """MATCH ()-[e]->() WITH ID(e) AS id RETURN id ORDER BY id"""
        actual_result = self.graph.query(query)

        expected = [[0],
                    [1],
                    [2],
                    [3],
                    [4],
                    [5]]
        self.env.assertEqual(actual_result.result_set, expected)

        # Perform chained arithmetic ops
        query = """MATCH (a)-[]->(b) WHERE a.a_val > 0 AND b.b_val > 0 WITH a.a_val * 2 + b.b_val AS val ORDER BY val RETURN val"""
        actual_result = self.graph.query(query)

        expected = [[15],
                    [31.5]]
        self.env.assertEqual(actual_result.result_set, expected)

    def test03_with_aggregate_op_read_queries(self):
        query = """MATCH (a)-[e]->() WITH COUNT(a.a_val) AS count_res, SUM(ID(e)) AS sum_res RETURN count_res, sum_res"""
        actual_result = self.graph.query(query)
        expected = [[6, 15]]
        self.env.assertEqual(actual_result.result_set, expected)

    # TODO UNWIND support needs to be extended for combinations like UNWIND...MATCH
    def test04_with_unwind_expressions(self):
        query = """UNWIND [1, 2, 3] AS x WITH x AS y RETURN y"""
        actual_result = self.graph.query(query)

        expected = [[1],
                    [2],
                    [3]]
        self.env.assertEqual(actual_result.result_set, expected)

        query = """UNWIND [1, 2, 3] AS x WITH x * 2 AS y RETURN y"""
        actual_result = self.graph.query(query)

        expected = [[2],
                    [4],
                    [6]]
        self.env.assertEqual(actual_result.result_set, expected)

        query = """UNWIND [1, 2, 3] AS x WITH x * 2 AS y WITH y * 2 AS z RETURN z"""
        actual_result = self.graph.query(query)

        expected = [[4],
                    [8],
                    [12]]
        self.env.assertEqual(actual_result.result_set, expected)

        query = """UNWIND [1, 2, 3] AS x WITH x * 2 AS y WITH y * 2 AS z WITH MIN(z) as min RETURN min"""
        actual_result = self.graph.query(query)

        expected = [[4]]
        self.env.assertEqual(actual_result.result_set, expected)

    def test05_with_create_expressions(self):
        query = """CREATE (c:c_label {c_val: 25}) WITH c AS c RETURN c.c_val AS val"""
        actual_result = self.graph.query(query)
        expected = [[25]]
        self.env.assertEqual(actual_result.result_set, expected)
        self.env.assertEqual(actual_result.labels_added, 1)
        self.env.assertEqual(actual_result.nodes_created, 1)
        self.env.assertEqual(actual_result.properties_set, 1)

        # TODO Update CREATE to accept variable arguments from UNWIND, WITH, etc
        query = """UNWIND [5] AS a WITH a AS b CREATE (:unwind_label {prop: 'some_constant'})"""
        actual_result = self.graph.query(query)

        self.env.assertEqual(actual_result.labels_added, 1)
        self.env.assertEqual(actual_result.nodes_created, 1)
        self.env.assertEqual(actual_result.properties_set, 1)
        query = """MATCH (a:unwind_label) RETURN a.prop"""
        actual_result = self.graph.query(query)

        # Verify that the entity was created properly
        expected = [['some_constant']]
        self.env.assertEqual(actual_result.result_set, expected)

    def test06_update_expressions(self):
        query = """MATCH (c:c_label) SET c.c_val = 50 WITH c.c_val AS val RETURN val"""
        actual_result = self.graph.query(query)
        expected = [[50]]
        self.env.assertEqual(actual_result.result_set, expected)
        self.env.assertEqual(actual_result.properties_set, 1)

    # Verify that projected nodes, edges, and scalars can be returned properly
    def test07_projected_graph_entities(self):
        query = """MATCH (a)-[e]->(b) WITH a, e, b.b_val AS b_val ORDER BY a.a_val LIMIT 2 RETURN *"""
        actual_result = self.graph.query(query)

        # Validate the header strings of the 3 columns.
        # NOTE - currently, RETURN * populates values in alphabetical order, but that is subject to later change.
        self.env.assertEqual(actual_result.header[0][1], 'a')
        self.env.assertEqual(actual_result.header[1][1], 'b_val')
        self.env.assertEqual(actual_result.header[2][1], 'e')

        # Verify that 2 rows and 3 columns are returned.
        self.env.assertEqual(len(actual_result.result_set), 2)
        self.env.assertEqual(len(actual_result.result_set[0]), 3)

    def test08_filter_projected(self):
        # If x is odd then ceil(x/2) > floor(x/2)
        # otherwise, x is even and ceil(x/2) == floor(x/2).
        # ceil(5/2) = 3, floor(5/2) = 2
        # ceil(6/2) = 3, floor(6/2) = 3.
        query = """unwind range(0, 10) as x with x as x where ceil(x/2.0) > floor(x/2.0) return count(x)"""
        actual_result = self.graph.query(query)
        # Expecting count of 5: [1,3,5,7,9].
        self.env.assertEqual(actual_result.result_set[0], [5])

    # Verify that filters can properly be placed in the scope up to WITH and the expressions projected by it.
    def test09_filter_placement(self):
        # Place a filter on a projected expression.
        query = """UNWIND [1,2,3] AS a WITH a WHERE a = 2 RETURN a"""
        actual_result = self.graph.query(query)
        expected = [[2]]
        self.env.assertEqual(actual_result.result_set, expected)

        # Place a filter on a projected expression that is aliased by the WITH clause.
        query = """UNWIND [1,2,3] AS a WITH a AS b WHERE a = 2 RETURN b"""
        actual_result = self.graph.query(query)
        expected = [[2]]
        self.env.assertEqual(actual_result.result_set, expected)

    def test10_filter_placement_validate_scopes(self):
        # Verify that filters cannot be placed in earlier scopes.
        query = """UNWIND ['scope1'] AS a
                   WITH a AS b
                   UNWIND ['scope2'] AS a
                   WITH a
                   WHERE a = 'scope1'
                   RETURN a"""
        actual_result = self.graph.query(query)
        expected = [] # No results should be returned
        self.env.assertEqual(actual_result.result_set, expected)

        query = """UNWIND ['scope1'] AS a WITH a AS b UNWIND ['scope2'] AS a WITH a WHERE a = 'scope2' RETURN a"""
        actual_result = self.graph.query(query)
        expected = [['scope2']]
        self.env.assertEqual(actual_result.result_set, expected)

        # Verify that WITH filters are properly placed in scope without violating Apply restrictions.
        query = """MATCH (a) OPTIONAL MATCH (b) WITH a, b WHERE b.fakeprop = true RETURN a, b"""
        actual_result = self.graph.query(query)
        expected = [] # No results should be returned
        self.env.assertEqual(actual_result.result_set, expected)
        # TODO - See what if we can do it
        # # Verify that the Filter op appears directly above the Apply operation in the ExecutionPlan.
        # plan = str(self.graph.explain(query))
        # self.env.assertTrue(re.search('Filter\s+Apply', plan))

        # Verify that filters on projected aliases do not get placed before the projection op.
        query = """UNWIND [1] AS a WITH a AS b, 'projected' AS a WHERE a = 1 RETURN a"""
        plan = str(self.graph.explain(query))
        actual_result = self.graph.query(query)
        expected = [] # No results should be returned
        self.env.assertEqual(actual_result.result_set, expected)
        self.env.assertTrue(re.search('Filter\s+Project', plan))

        query = """UNWIND [1] AS a WITH a AS b, 'projected' AS a WHERE a = 'projected' RETURN a"""
        plan = str(self.graph.explain(query))
        actual_result = self.graph.query(query)
        expected = [['projected']] # The projected string should be returned
        self.env.assertTrue(re.search('Filter\s+Project', plan))

    def test11_valid_order_by_aliases(self):
        # Verify that ORDER BY aliases match previously defined references
        query = """UNWIND [1,2,3] AS a WITH a ORDER BY a RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = [[1],
                           [2],
                           [3]]
        self.env.assertEqual(actual_result.result_set, expected_result)

        invalid_queries = ["UNWIND [1,2,3] AS a WITH a ORDER BY nonexistent RETURN a",
                           "UNWIND [1,2,3] AS a WITH a ORDER BY a, nonexistent RETURN a",
                           "UNWIND [1,2,3] AS a WITH a AS b UNWIND [1,2,3] AS c WITH c ORDER BY a RETURN c"]
        for query in invalid_queries:
            try:
                self.graph.query(query)
                self.env.assertTrue(False)
            except redis.ResponseError as e:
                # Expecting an error.
                self.env.assertContains("not defined", str(e))

    def test12_cartesian_product_reset_single_response(self):
        # Verify that WITH projections that with no children are reset
        # properly by CartesianProduct ops
        query = """WITH 1 AS x MATCH (a:label_a), (b:label_b) RETURN a.v, b.v"""
        actual_result = self.graph.query(query)
        self.env.assertEqual(len(actual_result.result_set), 36)

    def test13_rematch_multiple_carried_variables(self):
        # Re-MATCHing several variables that a WITH already bound used to
        # either crash the server or fail to resolve the alias the WHERE
        # referred to. Re-matching a single variable always worked, so the
        # regression only shows up from the second carried variable onwards.
        # https://github.com/FalkorDB/FalkorDB/issues/1949
        # https://github.com/FalkorDB/FalkorDB/issues/2004
        g = self.db.select_graph("with_rematch_bound")

        try:
            g.query("""CREATE (:Person {name: 'Alice', age: 30}),
                              (:Person {name: 'Bob', age: 25})""")

            # the reported repro - re-matching both carried variables
            res = g.query("""MATCH (a:Person {name: 'Alice'}),
                                   (b:Person {name: 'Bob'})
                             WITH a, b
                             MATCH (a), (b)
                             RETURN a.name AS name, b.name AS name2""")
            self.env.assertEqual(res.result_set, [['Alice', 'Bob']])

            # the same with a WHERE filtering both re-matched aliases
            res = g.query("""MATCH (a:Person), (b:Person)
                             WITH a, b
                             MATCH (a), (b)
                             WHERE a.age > 25 AND b.age < 30
                             RETURN a.name AS a, b.name AS b""")
            self.env.assertEqual(res.result_set, [['Alice', 'Bob']])

            # a variable carried under an alias by WITH * is re-matchable too
            # https://github.com/FalkorDB/FalkorDB/issues/1280
            res = g.query("""OPTIONAL MATCH (n0)
                             WITH *, n0 AS alias4
                             MATCH (n0), (alias4)
                             RETURN n0.name, alias4.name ORDER BY n0.name""")
            self.env.assertEqual(res.result_set,
                                 [['Alice', 'Alice'], ['Bob', 'Bob']])

            # re-matching inside OPTIONAL MATCH, filtering a bound alias
            # https://github.com/FalkorDB/FalkorDB/issues/1300
            res = g.query("""MATCH (n1), (n0)
                             OPTIONAL MATCH (n0), (n1)
                             WHERE n0
                             RETURN n0.name, n1.name
                             ORDER BY n0.name, n1.name""")
            self.env.assertEqual(res.result_set,
                                 [['Alice', 'Alice'], ['Alice', 'Bob'],
                                  ['Bob', 'Alice'], ['Bob', 'Bob']])

            # the same re-match without a WHERE - no alias to resolve, yet it
            # still crashed the server outright
            # https://github.com/FalkorDB/FalkorDB/issues/1281
            res = g.query("""MATCH (n), (n1)
                             OPTIONAL MATCH (n), (n1)
                             RETURN n.name, n1.name
                             ORDER BY n.name, n1.name""")
            self.env.assertEqual(res.result_set,
                                 [['Alice', 'Alice'], ['Alice', 'Bob'],
                                  ['Bob', 'Alice'], ['Bob', 'Bob']])

            # re-matching a single variable kept working throughout
            res = g.query("""MATCH (a:Person {name: 'Alice'})
                             WITH a MATCH (a) RETURN a.name AS name""")
            self.env.assertEqual(res.result_set, [['Alice']])
        finally:
            g.delete()

    def test14_rematch_filtering_a_projected_scalar_alias(self):
        # The alias a WITH carries into a later MATCH need not be a node - a
        # projected *scalar* used as the WHERE predicate hit a separate
        # resolution path and failed with "Unable to resolve filtered alias".
        # https://github.com/FalkorDB/FalkorDB/issues/1301
        g = self.db.select_graph("with_rematch_scalar_alias")

        try:
            g.query("""CREATE (:T {name: 'n1'})<-[:E]-(:T {name: 'n0', k1: true})
                              <-[:E]-(:T {name: 'n2'})""")

            # the reported repro - alias0 is n0.k1, a boolean, and drives the
            # filter of a MATCH that re-binds variables the WITH carried
            res = g.query("""MATCH p0 = (n1)<-[]-(n0)<-[]-(n2)
                             WITH *, n0.k1 AS alias0, n1
                             MATCH (n2), (n1)
                             WHERE alias0
                             RETURN n1.name, n2.name, alias0""")
            self.env.assertEqual(res.result_set, [['n1', 'n2', True]])

            # negating the same alias keeps it resolvable and filters the row
            # out, proving the predicate is really evaluated rather than
            # dropped
            res = g.query("""MATCH p0 = (n1)<-[]-(n0)<-[]-(n2)
                             WITH *, n0.k1 AS alias0, n1
                             MATCH (n2), (n1)
                             WHERE NOT alias0
                             RETURN n1.name""")
            self.env.assertEqual(res.result_set, [])

            # a non-boolean projected alias must still resolve - the failure
            # has to be the type of the predicate, never the alias lookup
            g.query("MATCH (t:T {name: 'n0'}) SET t.k1 = 7")
            try:
                g.query("""MATCH p0 = (n1)<-[]-(n0)<-[]-(n2)
                           WITH *, n0.k1 AS alias0, n1
                           MATCH (n2), (n1)
                           WHERE alias0
                           RETURN n1.name""")
                assert(False)
            except redis.ResponseError as e:
                self.env.assertContains("Type mismatch", str(e))
        finally:
            g.delete()

    def test15_where_pattern_predicate_reads_the_pre_projection_variable(self):
        # In WITH ... WHERE, a pattern predicate naming a variable from before
        # the projection refers to that variable, as a scalar predicate does.
        g = self.db.select_graph("with_where_pattern_predicate")
        try:
            g.query("CREATE (:A {v:1})-[:R]->(:B {v:0}), (:B {v:5})")
            cases = [
                ("MATCH (n) WITH n.v AS k WHERE (n)-->() RETURN k", [[1]]),
                ("MATCH (n) WITH n.v AS k WHERE NOT (n)-->() RETURN k ORDER BY k", [[0], [5]]),
                ("MATCH (n) WITH n AS m WHERE (n)-->(:B) RETURN m.v", [[1]]),
                ("MATCH (n) WITH n.v AS k WHERE (n)<--() RETURN k", [[0]]),
                ("MATCH (n) WITH n AS m WHERE size([(n)-->(x) | x]) > 0 RETURN m.v", [[1]]),
            ]
            for q, expected in cases:
                self.env.assertEqual(g.query(q).result_set, expected, message=q)

            # The label a comprehension's pattern puts on `n` holds inside it only:
            # the B node survives through the other branch and still matches `(m)`.
            for pattern in ["size([(n:A)-->(x) | x]) > 0", "(n:A)-->()"]:
                q = f"MATCH (n) WITH n AS m WHERE {pattern} OR m.v = 5 MATCH (m) RETURN m.v ORDER BY m.v"
                self.env.assertEqual(g.query(q).result_set, [[1], [5]], message=q)

            # ORDER BY sees the pre-projection variables too, through a pattern
            # comprehension (a bare pattern predicate is not parsed there).
            for q in [
                "MATCH (n) WITH n.v AS k ORDER BY size([(n)-->(x) | x]) DESC, k RETURN k",
                "MATCH (n) WITH n AS m ORDER BY size([(n)-->(x) | x]) DESC, m.v RETURN m.v",
            ]:
                self.env.assertEqual(g.query(q).result_set, [[1], [0], [5]], message=q)
        finally:
            g.delete()

    def test16_where_pattern_predicate_combined_scopes(self):
        # Pre-projection names through renames, chained WITHs, a shadowing
        # alias, comprehensions and what a later clause can still see.
        g = self.db.select_graph("with_where_pattern_predicate_scopes")
        try:
            g.query(
                "CREATE (a:L {id:1}), (b:L {id:2}), (c:L {id:3}), (:L {id:4}), (e:L {id:5}),"
                " (a)-[:R]->(b), (b)-[:R]->(c), (a)-[:S]->(c), (e)-[:R]->(e)"
            )
            cases = [
                # plain, renamed, and kept alongside the alias
                ("MATCH (n:L) WITH n.id AS k WHERE (n)-[:R]->() RETURN k ORDER BY k", [[1], [2], [5]]),
                ("MATCH (n:L) WITH n AS m WHERE (n)-[:R]->() AND NOT (n)-[:S]->() RETURN m.id ORDER BY m.id", [[2], [5]]),
                ("MATCH (n:L) WITH n, n.id AS k WHERE (n)<-[:R]-() RETURN k ORDER BY k", [[2], [3], [5]]),
                # two chained projections: the predicate names the immediately preceding variable
                ("MATCH (n:L) WITH n AS m WITH m AS q WHERE (m)<-[:R]-() RETURN q.id ORDER BY q.id", [[2], [3], [5]]),
                # a pattern predicate and a comprehension in one condition
                ("MATCH (n:L) WITH n AS m WHERE (n)-[:S]->() OR size([(n)<-[:R]-(x) | x]) = 1 RETURN m.id ORDER BY m.id", [[1], [2], [3], [5]]),
                # a pre-projection predicate beside one on the projected alias
                ("MATCH (n:L) WITH n AS m WHERE (n)-[:R]->(:L) AND (m)-[:R]->(:L) RETURN m.id ORDER BY m.id", [[1], [2], [5]]),
                # an alias that reuses the name `n` is the projected value, not the node
                ("MATCH (n:L) WITH n.id AS n WHERE n > 2 RETURN n ORDER BY n", [[3], [4], [5]]),
                # a renamed parent beside a second, unrenamed parent: each keeps its own slot
                ("MATCH (n:L), (p:L) WITH n AS m WHERE (n)-[:R]->(p) AND p.id > 2 RETURN m.id ORDER BY m.id", [[2], [5]]),
                ("MATCH (n:L), (p:L) WITH n AS m WHERE (n)-[:R]->(p) AND (p)-[:R]->() RETURN m.id ORDER BY m.id", [[1], [5]]),
                # ORDER BY and SKIP/LIMIT before the WHERE
                ("MATCH (n:L) WITH n AS m ORDER BY m.id SKIP 1 LIMIT 3 WHERE (n)-[:R]->() RETURN m.id ORDER BY m.id", [[2]]),
            ]
            for q, expected in cases:
                self.env.assertEqual(g.query(q).result_set, expected, message=q)

            # Several comprehensions in one condition each get their own scope
            # slots, with the carried variable under its old or its new name.
            for q in [
                "MATCH (n:L) WITH n WHERE size([(n)-[:R]->(x) | x]) > 0 AND size([(n)<-[:S]-(y) | y]) >= 0 RETURN n.id ORDER BY n.id",
                "MATCH (n:L) WITH n AS m WHERE size([(n)-[:R]->(x) | x]) > 0 AND size([(n)-[:S]->(y) | y]) >= 0 RETURN m.id ORDER BY m.id",
            ]:
                self.env.assertEqual(g.query(q).result_set, [[1], [2], [5]], message=q)

            # A name a WHERE read from before the projection is not visible to
            # the next clause: `n` in the MATCH is a new node (5 rows x 1 :S edge).
            q = "MATCH (n:L) WITH n.id AS k WHERE n.id > 0 MATCH (n)-[:S]->(z) RETURN count(*)"
            self.env.assertEqual(g.query(q).result_set, [[5]], message=q)

            # The name the predicate used does not become a projected column.
            res = g.query("MATCH (n:L) WITH n.id AS k WHERE (n)-[:R]->() RETURN *")
            self.env.assertEqual(res.header[0][1], "k")
            self.env.assertEqual(len(res.header), 1)
        finally:
            g.delete()

    def test17_carried_variables_keep_their_values(self):
        # A projection that carries a variable forward (here for a later
        # ORDER BY, WHERE or MATCH) must hand on exactly the values, nulls and
        # entities of its input, whatever the input batch's selection.
        g = self.db.select_graph("with_carry_columns")
        try:
            g.query("""UNWIND range(1, 40) AS i
                       CREATE (n:C {i: i, k: CASE WHEN i % 4 = 0 THEN null ELSE i % 5 END})
                       WITH n, i WHERE i % 3 = 0
                       CREATE (n)-[:R]->(:D {i: i})""")

            # ORDER BY a key that is not projected carries `n` to the sort
            res = g.query("""MATCH (n:C) WHERE n.i % 2 = 0
                             RETURN n.i ORDER BY n.k, n.i DESC""").result_set
            rows = [i for i in range(1, 41) if i % 2 == 0]
            key = lambda i: (1, 0) if i % 4 == 0 else (0, i % 5)
            self.env.assertEqual([r[0] for r in res],
                                 sorted(rows, key=lambda i: (key(i), -i)))

            # OPTIONAL MATCH nulls stay bound nulls once carried through WITH
            res = g.query("""MATCH (n:C) OPTIONAL MATCH (n)-[:R]->(d)
                             WITH n, d, n.i AS i WHERE i <= 6
                             RETURN i, d IS NULL, d.i ORDER BY i""").result_set
            self.env.assertEqual(res, [[1, True, None], [2, True, None], [3, False, 3],
                                       [4, True, None], [5, True, None], [6, False, 6]])

            # a carried node is still the same entity for a later MATCH
            res = g.query("""MATCH (n:C) WHERE n.i > 30
                             WITH n, n.i * 10 AS t
                             MATCH (n)-[:R]->(d)
                             RETURN n.i, t, d.i ORDER BY n.i""").result_set
            self.env.assertEqual(res, [[33, 330, 33], [36, 360, 36], [39, 390, 39]])

            # only carried variables, no computed projection
            res = g.query("""MATCH (n:C)-[r:R]->(d) WITH n, r, d
                             RETURN count(n), count(r), count(DISTINCT d)""").result_set
            self.env.assertEqual(res, [[13, 13, 13]])
        finally:
            g.delete()
