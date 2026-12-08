from common import *
from index_utils import *

import social.social_utils

GRAPH_ID = social.social_utils.graph_name


class testIndexScanFlow():
    def __init__(self):
        self.env, self.db = Env()

    def setUp(self):
        redis_con = self.env.getConnection()
        self.graph = self.db.select_graph(GRAPH_ID)
        social.social_utils.populate_graph(redis_con, self.graph)
        self.build_indices()

    def tearDown(self):
        self.graph.delete()

    def build_indices(self):
        self.graph.create_node_range_index('person', 'age')
        self.graph.create_node_range_index('country', 'name')
        wait_for_indices_to_sync(self.graph)

    # Validate that Cartesian products using index and label scans succeed
    def test01_cartesian_product_mixed_scans(self):
        query = "MATCH (p:person), (c:country) WHERE p.age > 0 RETURN p.age, c.name ORDER BY p.age, c.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertContains('Label Scan', plan)
        indexed_result = self.graph.query(query)

        query = "MATCH (p:person), (c:country) RETURN p.age, c.name ORDER BY p.age, c.name"
        plan = str(self.graph.explain(query))
        self.env.assertNotContains('Node By Index Scan', plan)
        self.env.assertContains('Label Scan', plan)
        unindexed_result = self.graph.query(query)

        self.env.assertEqual(indexed_result.result_set, unindexed_result.result_set)

    # Validate that Cartesian products using just index scans succeed
    def test02_cartesian_product_index_scans_only(self):
        query = "MATCH (p:person), (c:country) WHERE p.age > 0 AND c.name > '' RETURN p.age, c.name ORDER BY p.age, c.name"
        plan = str(self.graph.explain(query))
        # The two streams should both use index scans
        self.env.assertEqual(plan.count('Node By Index Scan'), 2)
        self.env.assertNotContains('Label Scan', plan)
        indexed_result = self.graph.query(query)

        query = "MATCH (p:person), (c:country) RETURN p.age, c.name ORDER BY p.age, c.name"
        plan = str(self.graph.explain(query))
        self.env.assertNotContains('Node By Index Scan', plan)
        self.env.assertContains('Label Scan', plan)
        unindexed_result = self.graph.query(query)

        self.env.assertEqual(indexed_result.result_set, unindexed_result.result_set)

    # Validate that the appropriate bounds are respected when a Cartesian product uses the same index in two streams
    def test03_cartesian_product_reused_index(self):
        create_node_range_index(self.graph, 'person', 'name', sync=True)
        query = "MATCH (a:person {name: 'Omri Traub'}), (b:person) WHERE b.age <= 30 RETURN a.name, b.name ORDER BY a.name, b.name"
        plan = str(self.graph.explain(query))
        # The two streams should both use index scans
        self.env.assertEqual(plan.count('Node By Index Scan'), 2)
        self.env.assertNotContains('Label Scan', plan)


        expected_result = [['Omri Traub', 'Gal Derriere'],
                           ['Omri Traub', 'Lucy Yanfital']]
        result = self.graph.query(query)

        self.env.assertEqual(result.result_set, expected_result)

    # Validate index utilization when filtering on a numeric field with the `IN` keyword.
    def test04_test_in_operator_numerics(self):
        # Validate the transformation of IN to multiple OR expressions.
        query = "MATCH (p:person) WHERE p.age IN [1,2,3] RETURN p"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        # Validate that nested arrays are not scanned in index.
        query = "MATCH (p:person) WHERE p.age IN [[1,2],3] RETURN p"
        plan = str(self.graph.explain(query))
        self.env.assertNotContains('Node By Index Scan', plan)
        self.env.assertContains('Label Scan', plan)

        # Validate the transformation of IN to multiple OR, over a range.
        query = "MATCH (p:person) WHERE p.age IN range(0,30) RETURN p.name ORDER BY p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = [['Gal Derriere'], ['Lucy Yanfital']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

         # Validate the transformation of IN to empty index iterator.
        query = "MATCH (p:person) WHERE p.age IN [] RETURN p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = []
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Validate the transformation of IN OR IN to empty index iterators.
        query = "MATCH (p:person) WHERE p.age IN [] OR p.age IN [] RETURN p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = []
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Validate the transformation of multiple IN filters.
        query = "MATCH (p:person) WHERE p.age IN [26, 27, 30] OR p.age IN [33, 34, 35] RETURN p.name ORDER BY p.age"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = [['Gal Derriere'], ['Lucy Yanfital'], ['Omri Traub'], ['Noam Nativ']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Validate the transformation of multiple IN filters.
        query = "MATCH (p:person) WHERE p.age IN [26, 27, 30] OR p.age IN [33, 34, 35] OR p.age IN [] RETURN p.name ORDER BY p.age"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = [['Gal Derriere'], ['Lucy Yanfital'], ['Omri Traub'], ['Noam Nativ']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Validate the transformation of IN filters 1 not on attribute.
        query = """MATCH (p:person)
                   WHERE p.age IN [33, 34, 35]
                   RETURN ID(p)"""
        ids = self.graph.ro_query(query).result_set
        ids = [x[0] for x in ids]

        query = """MATCH (p:person)
                   WHERE id(p) IN $ids AND p.age IN [33, 34, 35]
                   RETURN p.name ORDER BY p.age"""

        plan = str(self.graph.explain(query, params={'ids': ids}))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = [['Omri Traub'], ['Noam Nativ']]
        result = self.graph.ro_query(query, params={'ids': ids})
        self.env.assertEqual(result.result_set, expected_result)

    # Validate index utilization when filtering on string fields with the `IN` keyword.
    def test05_test_in_operator_string_props(self):
        # Build an index on the name property.
        create_node_range_index(self.graph, 'person', 'name', sync=True)
        # Validate the transformation of IN to multiple OR expressions over string properties.
        query = "MATCH (p:person) WHERE p.name IN ['Gal Derriere', 'Lucy Yanfital'] RETURN p.name ORDER BY p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertNotContains('Label Scan', plan)

        expected_result = [['Gal Derriere'], ['Lucy Yanfital']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Combine numeric and string filters specified by IN.
        query = "MATCH (p:person) WHERE p.name IN ['Gal Derriere', 'Lucy Yanfital'] AND p.age in [30] RETURN p.name ORDER BY p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertNotContains('Label Scan', plan)

        expected_result = [['Lucy Yanfital']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

         # Validate an empty index on IN with multiple indexes
        query = "MATCH (p:person) WHERE p.name IN [] OR p.age IN [] RETURN p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)

        expected_result = []
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        # Combine IN filters with other relational filters.
        query = "MATCH (p:person) WHERE p.name IN ['Gal Derriere', 'Lucy Yanfital'] AND p.name < 'H' RETURN p.name ORDER BY p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertNotContains('Label Scan', plan)

        expected_result = [['Gal Derriere']]
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

        query = "MATCH (p:person) WHERE p.name IN ['Gal Derriere', 'Lucy Yanfital'] OR p.age = 33 RETURN p.name ORDER BY p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertNotContains('Label Scan', plan)

        expected_result = [['Gal Derriere'], ['Lucy Yanfital'], ['Omri Traub']]
        result = self.graph.query(query)
        result = self.graph.query(query)
        self.env.assertEqual(result.result_set, expected_result)

    # ',' is the default separator for tag indices
    # we've updated our separator to '\0' this test verifies issue 696:
    # https://github.com/RedisGraph/RedisGraph/issues/696
    def test06_tag_separator(self):
        # Create a single node with a long string property, introduce a comma as part of the string.
        query = """CREATE (:Node{value:"A ValuePartition is a pattern that describes a restricted set of classes from which a property can be associated. The parent class is used in restrictions, and the covering axiom means that only members of the subclasses may be used as values."})"""
        self.graph.query(query)

        # Index property.
        create_node_range_index(self.graph, 'Node', 'value', sync=True)

        # Make sure node is returned by index scan.
        query = """MATCH (a:Node{value:"A ValuePartition is a pattern that describes a restricted set of classes from which a property can be associated. The parent class is used in restrictions, and the covering axiom means that only members of the subclasses may be used as values."}) RETURN a"""
        plan = str(self.graph.explain(query))
        result_set = self.graph.query(query).result_set
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertEqual(len(result_set), 1)

    def test07_index_scan_and_id(self):
        self.graph.delete()
        self.graph.query("UNWIND range(0, 9) AS i CREATE (a:person {age: i})")

        query_result = create_node_range_index(self.graph, 'person', 'age', sync=True)
        self.env.assertEqual(1, query_result.indices_created)

        query = """MATCH (n:person)
                   WHERE id(n)>=7 AND n.age<9
                   RETURN id(n) ORDER BY n.age"""
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertContains('Filter', plan)
        query_result = self.graph.query(query)

        self.env.assertEqual(2, len(query_result.result_set))
        expected_result = [[7], [8]]
        self.env.assertEqual(expected_result, query_result.result_set)

    # Validate placement of index scans and filter ops when not all filters can be replaced.
    def test08_index_scan_multiple_filters(self):
        query = "MATCH (p:person) WHERE p.age = 30 AND NOT EXISTS(p.fakeprop) RETURN p.name"
        plan = str(self.graph.explain(query))
        self.env.assertContains('Node By Index Scan', plan)
        self.env.assertNotContains('Label Scan', plan)
        self.env.assertContains('Filter', plan)

        query_result = self.graph.query(query)
        expected_result = ["Lucy Yanfital"]
        self.env.assertEqual(query_result.result_set[0], expected_result)

    def test09_index_scan_with_params(self):
        query = "MATCH (p:person) WHERE p.age = $age RETURN p.name"
        params = {'age': 30}
        plan = str(self.graph.explain(query, params=params))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(query, params=params)
        expected_result = ["Lucy Yanfital"]
        self.env.assertEqual(query_result.result_set[0], expected_result)

    def test10_index_scan_with_param_array(self):
        query = "MATCH (p:person) WHERE p.age in $ages RETURN p.name"
        params = {'ages': [30]}
        plan = str(self.graph.explain(query, params=params))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(query, params=params)
        expected_result = ["Lucy Yanfital"]
        self.env.assertEqual(query_result.result_set[0], expected_result)

    def test11_single_index_multiple_scans(self):
        query = "MERGE (p1:person {age: 40}) MERGE (p2:person {age: 41})"
        plan = str(self.graph.explain(query))
        # Two index scans should be performed.
        self.env.assertEqual(plan.count("Node By Index Scan"), 2)

        query_result = self.graph.query(query)
        # Two new nodes should be created.
        self.env.assertEqual(query_result.nodes_created, 2)

    def test12_remove_scans_before_index(self):
        query = "MATCH (a:person {age: 32})-[]->(b) WHERE (b:person)-[]->(a) RETURN a"
        plan = str(self.graph.explain(query))
        # One index scan should be performed.
        self.env.assertEqual(plan.count("Node By Index Scan"), 1)

    def test13_point_index_scan(self):
        # create index
        create_node_range_index(self.graph, 'restaurant', 'location', sync=True)

        # create restaurant
        q = "CREATE (:restaurant {location: point({latitude:30.27822306, longitude:-97.75134723})})"
        self.graph.query(q)

        # locate other restaurants within a 1000m radius
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) < 1000
        RETURN r"""

        # make sure index is used
        plan = str(self.graph.explain(q))
        self.env.assertContains("Node By Index Scan", plan)

        # refine query from '<' to '<='
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) <= 1000
        RETURN r"""

        # make sure index is used
        plan = str(self.graph.explain(q))
        self.env.assertContains("Node By Index Scan", plan)

        # index should NOT be used when searching for points outside of a circle
        # testing operand: '>', '>=' and '='
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) > 1000
        RETURN r"""

        # make sure index is NOT used
        plan = str(self.graph.explain(q))
        self.env.assertNotContains("Node By Index Scan", plan)

        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) >= 1000
        RETURN r"""

        # make sure index is NOT used
        plan = str(self.graph.explain(q))
        self.env.assertNotContains("Node By Index Scan", plan)

        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) = 1000
        RETURN r"""

        # make sure index is NOT used
        plan = str(self.graph.explain(q))
        self.env.assertNotContains("Node By Index Scan", plan)

        # a negative radius can never match: no distance is below zero. Handing
        # such a range to the index used to hang the server, and later to
        # segfault it inside the index iterator.
        # https://github.com/FalkorDB/FalkorDB/issues/291
        # the optimizer accepts the point on either side of distance(), and the
        # report is written with the literal first, so cover both orders
        for dist in ["distance(r.location, point({latitude:30.27822306, longitude:-97.75134723}))",
                     "distance(point({latitude:30.27822306, longitude:-97.75134723}), r.location)"]:
            q = f"""MATCH (r:restaurant)
            WHERE {dist} < -20000
            RETURN r"""
            self.env.assertContains("Node By Index Scan", str(self.graph.explain(q)))
            self.env.assertEqual(self.graph.query(q).result_set, [])

        # the same when the negative bound is computed rather than a literal
        # https://github.com/FalkorDB/FalkorDB/issues/281
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) <= -(round(0.7784249186515808))
        RETURN r"""
        self.env.assertContains("Node By Index Scan", str(self.graph.explain(q)))
        self.env.assertEqual(self.graph.query(q).result_set, [])

        # #281 reproduced against an empty index too, which is a different path
        # through the iterator than one holding an entry
        self.graph.query("MATCH (r:restaurant) DELETE r")
        self.env.assertContains("Node By Index Scan", str(self.graph.explain(q)))
        self.env.assertEqual(self.graph.query(q).result_set, [])

        # restore the node the remaining assertions match against
        self.graph.query("CREATE (:restaurant {location: point({latitude:30.27822306, longitude:-97.75134723})})")

        # a bound of exactly zero is the boundary case: distance is never
        # negative, so '< 0' cannot match however close the two points are
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:40.4, longitude:30.3})) < 0
        RETURN r"""
        self.env.assertContains("Node By Index Scan", str(self.graph.explain(q)))
        self.env.assertEqual(self.graph.query(q).result_set, [])

        # the crash was asynchronous - the reply arrived and the server died
        # afterwards - so the index must still be queryable
        q = """MATCH (r:restaurant)
        WHERE distance(r.location, point({latitude:30.27822306, longitude:-97.75134723})) < 1000
        RETURN count(r)"""
        self.env.assertContains("Node By Index Scan", str(self.graph.explain(q)))
        self.env.assertEqual(self.graph.query(q).result_set, [[1]])

    def test14_index_scan_utilize_array(self):
        # Querying indexed properties using IN a constant array should utilize indexes.
        query = "MATCH (a:person) WHERE a.age IN [34, 33] RETURN a.name ORDER BY a.name"
        plan = str(self.graph.explain(query))
        # One index scan should be performed.
        self.env.assertEqual(plan.count("Node By Index Scan"), 1)
        query_result = self.graph.query(query)
        expected_result = [["Noam Nativ"],
                           ["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # Querying indexed properties using IN a generated array should utilize indexes.
        query = "MATCH (a:person) WHERE a.age IN range(33, 34) RETURN a.name ORDER BY a.name"
        plan = str(self.graph.explain(query))
        # One index scan should be performed.
        self.env.assertEqual(plan.count("Node By Index Scan"), 1)
        query_result = self.graph.query(query)
        expected_result = [["Noam Nativ"],
                           ["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # Querying indexed properties using IN a non-constant array should not utilize indexes.
        query = "MATCH (a:person)-[]->(b) WHERE a.age IN b.arr RETURN a"
        plan = str(self.graph.explain(query))
        # No index scans should be performed.
        self.env.assertEqual(plan.count("Label Scan"), 1)
        self.env.assertEqual(plan.count("Node By Index Scan"), 0)

        # Querying indexed properties using IN a with array with stop word.
        query = "CREATE (:country { name: 'a' })"
        self.graph.query(query)

        query = "MATCH (a:country) WHERE a.name IN ['a'] RETURN a.name ORDER BY a.name"
        plan = str(self.graph.explain(query))
        # One index scan should be performed.
        self.env.assertEqual(plan.count("Node By Index Scan"), 1)
        query_result = self.graph.query(query)
        expected_result = [['a']]
        self.env.assertEqual(query_result.result_set, expected_result)

        query = "MATCH (a:country { name: 'a' }) DELETE a"
        self.graph.query(query)

    # Test fulltext result scoring
    def test15_fulltext_result_scoring(self):
        g = Graph(self.env.getConnection(), 'fulltext_scoring')

        # create full-text index over label 'L', attribute 'v'
        create_node_fulltext_index(g, 'L', 'v', sync=True)

        # introduce 2 nodes
        g.query("create (:L {v:'hello world hello'})")
        g.query("create (:L {v:'hello world hello world'})")

        # query nodes using fulltext search
        q = """CALL db.idx.fulltext.queryNodes('L', 'hello world') YIELD node, score
               RETURN node.v, score
               ORDER BY score"""
        res = g.query(q)
        actual = res.result_set
        expected = [['hello world hello', 1.5], ['hello world hello world', 2]]
        self.env.assertEqual(expected, actual)

    def test16_runtime_index_utilization(self):
        # find all person nodes with age in the range 33-37
        # current age (x) should be resolved at runtime
        # index query should be constructed for each age value
        q = """UNWIND range(33, 37) AS x
        MATCH (p:person {age:x})
        RETURN p.name
        ORDER BY p.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Noam Nativ"], ["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # similar to the query above, only this time the filter is specified
        # by an OR condition
        q = """WITH 33 AS min, 34 AS max 
        MATCH (p:person)
        WHERE p.age = min OR p.age = max
        RETURN p.name
        ORDER BY p.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Noam Nativ"], ["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # find all person nodes with age equals 33 'x'
        # 'x' value is known only at runtime
        q = """WITH 33 AS x
        MATCH (p:person {age:x})
        RETURN p.name
        ORDER BY p.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # find all person nodes with age equals x + 1
        # the expression x+1 is evaluated to the constant 33 only at runtime
        # expecting index query to be constructed at runtime
        q = """WITH 32 AS x
        MATCH (p:person)
        WHERE p.age = (x + 1)
        RETURN p.name
        ORDER BY p.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # same idea as previous query only we've switched the position of the
        # operands, queried entity (p.age) is now on the right hand side of the
        # filter, expecting the same behavior
        q = """WITH 32 AS x
        MATCH (p:person)
        WHERE (x + 1) = p.age
        RETURN p.name
        ORDER BY p.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Omri Traub"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # find all person nodes 'b' with age greater than node 'a'
        # a's age value is determined only at runtime
        # expecting index to be used to resolve 'b' nodes, index query should be
        # constructed at runtime
        q = """MATCH (a:person {name:'Omri Traub'})
        WITH a AS a
        MATCH (b:person)
        WHERE b.age > a.age
        RETURN b.name
        ORDER BY b.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Noam Nativ"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # same idea as previous query, only this time we've switched filter
        # operands position, queries entity is on the right hand side
        q = """MATCH (a:person {name: 'Omri Traub'})
        WITH a AS a
        MATCH (b:person)
        WHERE a.age < b.age
        RETURN b.name
        ORDER BY b.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["Noam Nativ"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # check that the value is evaluated before sending it to index query
        q = """MATCH (b:person)
        WHERE b.age = rand()*0 + 32
        RETURN b.name
        ORDER BY b.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [['Ailon Velger'], ['Alon Fital'], ['Ori Laslo'], ['Roi Lipman'], ['Tal Doron']]
        self.env.assertEqual(query_result.result_set, expected_result)

        # check that the value is evaluated before sending it to index query
        q = """MATCH (a:person)
        WHERE a.age = toInteger('32')
        RETURN a.name
        ORDER BY a.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        self.env.assertEqual(query_result.result_set, expected_result)

        # TODO: The following query uses the "Value Hash Join" where it would be
        # better to use "Index Scan"
        q = """UNWIND range(33, 37) AS x MATCH (a:person {age:x}), (b:person {age:x}) RETURN a.name, b.name ORDER BY a.name, b.name"""

    def test17_runtime_index_utilization_array_values(self):
        # when constructing an index query at runtime it is possible to encounter
        # none indexable values e.g. Array, in which case the index will still be
        # utilize, producing every entity which was indexed with a none indexable value
        # to which the index scan operation will have to apply the original filter

        # create person nodes with array value for their 'age' attribute
        q = """CREATE (:person {age:[36], name:'leonard'}),
                      (:person {age:[34], name:['maynard']})"""
        self.graph.query(q)

        # find all person nodes with age value of [36]
        q = """WITH [36] AS age
               MATCH (a:person {age:age})
               RETURN a.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["leonard"]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # find all person nodes with age > [33]
        q = """WITH [33] AS age
               MATCH (a:person)
               WHERE a.age > age
               RETURN a.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["leonard"], [["maynard"]]]
        self.env.assertEqual(query_result.result_set, expected_result)

        # combine indexable value with none-indexable value index query
        q = """WITH [33] AS age, 'leonard' AS name
               MATCH (a:person)
               WHERE a.age >= age AND a.name = name
               RETURN a.name"""
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)
        query_result = self.graph.query(q)
        expected_result = [["leonard"]]
        self.env.assertEqual(query_result.result_set, expected_result)

    # test for https://github.com/RedisGraph/RedisGraph/issues/1980
    def test18_index_scan_inside_apply(self):
        create_node_range_index(self.graph, 'L1', 'id', sync=True)
        self.graph.query("UNWIND range(1, 5) AS v CREATE (:L1 {id: v})")
        result = self.graph.query("UNWIND range(1, 5) AS id OPTIONAL MATCH (u:L1{id: 5}) RETURN u.id")

        expected_result = [[5], [5], [5], [5], [5]]
        self.env.assertEqual(result.result_set, expected_result)

    def test19_index_scan_numeric_accuracy(self):
        create_node_range_index(self.graph, 'L1', 'id', sync=True)
        create_node_range_index(self.graph, 'L2', 'id1', 'id2', sync=True)
        self.graph.query("""UNWIND range(1, 5) AS v
                            CREATE (:L1 {id: 990000000262240068 + v})"""
        )

        self.graph.query("""UNWIND range(1, 5) AS v
                            CREATE (:L2 {id1: 990000000262240068 + v, id2: 990000000262240068 - v})"""
        )

        # test index search
        result = self.graph.query("""MATCH (u:L1{id: 990000000262240069})
                                     RETURN u.id"""
        )
        expected_result = [[990000000262240069]]
        self.env.assertEqual(result.result_set, expected_result)

        # test index search from child
        result = self.graph.query("""MATCH (u:L1)
                                     WITH min(u.id) AS id
                                     MATCH (u:L1{id: id})
                                     RETURN u.id"""
        )
        expected_result = [[990000000262240069]]
        self.env.assertEqual(result.result_set, expected_result)

        # test index search with or
        result = self.graph.query("""MATCH (u:L1)
                                     WHERE u.id = 990000000262240069 OR
                                           u.id = 990000000262240070
                                     RETURN u.id
                                     ORDER BY u.id"""
        )
        expected_result = [[990000000262240069], [990000000262240070]]
        self.env.assertEqual(result.result_set, expected_result)

        # test resetting index scan operation
        result = self.graph.query("""MATCH (u1:L1), (u2:L1)
                                     WHERE u1.id = 990000000262240069 AND
                                     (u2.id = 990000000262240070 OR u2.id = 990000000262240071)
                                     RETURN u1.id, u2.id
                                     ORDER BY u1.id, u2.id""")
        expected_result = [[990000000262240069, 990000000262240070], [990000000262240069, 990000000262240071]]
        self.env.assertEqual(result.result_set, expected_result)

        # test resetting index scan operation when using the consume from child function
        result = self.graph.query("""MATCH (u:L1)
                                     WITH min(u.id) as id
                                     MATCH (u1:L1), (u2:L1)
                                     WHERE u1.id = 990000000262240069 AND
                                     (u2.id = 990000000262240070 OR u2.id = 990000000262240071)
                                     RETURN u1.id, u2.id
                                     ORDER BY u1.id, u2.id""")
        expected_result = [[990000000262240069, 990000000262240070], [990000000262240069, 990000000262240071]]
        self.env.assertEqual(result.result_set, expected_result)

        # test resetting index scan operation when rebuild index is required
        result = self.graph.query("""MATCH (u:L1)
                                     WITH min(u.id) as id
                                     MATCH (u1:L1), (u2:L1)
                                     WHERE u1.id = id AND
                                     (u2.id = 990000000262240070 OR u2.id = 990000000262240071)
                                     RETURN u1.id, u2.id
                                     ORDER BY u1.id, u2.id""")
        expected_result = [[990000000262240069, 990000000262240070], [990000000262240069, 990000000262240071]]
        self.env.assertEqual(result.result_set, expected_result)

        # test index scan with 2 different attributes
        result = self.graph.query("""MATCH (u:L2)
                                     WHERE u.id1 = 990000000262240069 AND
                                           u.id2 = 990000000262240067
                                     RETURN u.id1, u.id2""")
        expected_result = [[990000000262240069, 990000000262240067]]
        self.env.assertEqual(result.result_set, expected_result)

    def test20_index_scan_stopwords(self):
        #-----------------------------------------------------------------------
        # create indices
        #-----------------------------------------------------------------------

        # create exact match index over User id
        create_node_range_index(self.graph, 'User', 'id', sync=True)
        # create a fulltext index over User id
        create_node_fulltext_index(self.graph, 'User', 'id', sync=True)

        #-----------------------------------------------------------------------
        # create node
        #-----------------------------------------------------------------------

        # create a User node with a RediSearch stopword as the id attribute
        self.graph.query("CREATE (:User {id:'not'})")

        #-----------------------------------------------------------------------
        # query indices
        #-----------------------------------------------------------------------

        # query exact match index for user
        # expecting node to return as stopwords are not enforced
        result = self.graph.query("MATCH (u:User {id: 'not'}) RETURN u")
        user = Node(labels='User', properties={'id': 'not'})
        self.env.assertEqual(result.result_set[0][0], user)

        # query fulltext index for user
        # expecting no results as stopwords are enforced
        result = self.graph.query("CALL db.idx.fulltext.queryNodes('User', 'stop')")
        self.env.assertEqual(result.result_set, [])
    
    def test21_invalid_distance_query(self):
        # create exact match index over User id
        create_node_range_index(self.graph, 'User', 'loc', sync=True)
        
        # create a node
        self.graph.query("CREATE (:User {loc:point({latitude:40.4, longitude:30.3})})")

        # invalid query - distance() receives only 1 argument instead of 2
        try:
            self.graph.query("MATCH (u:User) WHERE distance(u.loc) < 20000 RETURN u")
            self.env.assertTrue(False)
        except redis.ResponseError as e:
            self.env.assertContains("Received 1 arguments to function 'distance', expected at least 2", str(e))

    def test_22_pickup_on_index_creation(self):
        g = Graph(self.env.getConnection(), 'late_index_creation')

        # create graph
        g.query("RETURN 1")

        # issue query which has to potential to utilize an index
        # this query is going to be cached
        q = "MATCH (n:N) WHERE n.v = 1 RETURN n"
        plan = str(g.explain(q))

        # expecting no index scan operation, as we've yet to create an index
        self.env.assertNotContains('Node By Index Scan', plan)

        # create an index
        resultset = create_node_range_index(g, 'N', 'v', sync=True)
        self.env.assertEqual(1, resultset.indices_created)

        # re-issue the same query
        q = "MATCH (n:N) WHERE n.v = 1 RETURN n"
        plan = str(g.explain(q))

        # expecting an index scan operation
        self.env.assertContains('Node By Index Scan', plan)

    def test_23_do_not_utilize_index_(self):
        # create graph
        self.graph.query("RETURN 1")

        # issue query which not utilize an index
        q = "MATCH (n:N) WHERE id(n) IN [0] RETURN n"
        plan = str(self.graph.explain(q))

        # expecting no index scan operation
        self.env.assertNotContains('Node By Index Scan', plan)

        # create an index
        resultset = create_node_range_index(self.graph, 'N', 'v', sync=True)
        self.env.assertEqual(1, resultset.indices_created)

        # re-issue the same query
        q = "MATCH (n:N) WHERE id(n) IN [0] RETURN n"
        plan = str(self.graph.explain(q))

        # expecting an no index scan operation
        self.env.assertNotContains('Node By Index Scan', plan)

    def test_24_multitype_index(self):
        # create index with multiple types
        # 1. RANGE
        # 2. FULLTEXT
        create_node_range_index(self.graph, 'person', 'name')
        create_node_fulltext_index(self.graph, 'person', 'name', sync=True)

        # make sure we can search index using both range and fulltext

        # search using range
        q = "MATCH (p:person) WHERE p.name = 'Ailon Velger' RETURN p.name"
        plan = str(self.graph.explain(q))
        self.env.assertContains('Node By Index Scan', plan)

        result = self.graph.query(q).result_set
        self.env.assertEqual(len(result), 1)

        # search usign fulltext
        q = """CALL db.idx.fulltext.queryNodes('person', 'A*') YIELD node
               WITH node.name AS name
               ORDER BY name
               RETURN collect(name)"""
        names = self.graph.query(q).result_set[0][0]
        self.env.assertContains('Alon Fital', names)
        self.env.assertContains('Ailon Velger', names)
        self.env.assertContains('Boaz Arad', names)
        self.env.assertContains('Valerie Abigail Arad', names)

    def test_25_unescaped_string(self):
        # make sure range index doesn't alter strings

        self.graph.create_node_range_index("Page", "url")

        # create node with escapable string
        url = "http://mapper.acme.com/?ll=35.33977,-111.64513&z=13&t=R&marker0=37.17417%2C-113.32611%2CHurricane%2C%20Utah&marker1=33.34950%2C-110.99262%2CTop%20of%20the%20World\\%2C%20AZ&marker2=36.14666%2C-111.03209%2CCoal%20Mine%20Canyon\\%2C%20AZ&marker3=34.72585%2C-111.55126%2CApache%20Maid%20Mountain&marker4=35.34640%2C-111.67849%2CSan%20Francisco%20Peaks\\%2C%20Flagstaff&marker5=33.46420%2C-113.36047%2CCourthouse%20Rock\\%2C%20Maricopa%20County%20AZ&marker6=35.64082%2C-115.35916%2CRoach\\%2C%20Nevada&marker7=37.25276%2C-113.36773%2CSilver%20Reef&marker8=35.33001%2C-111.64627%2CDoyle%20Peak\\%2C%20Arizona&marker9=34.20086%2C-112.15294%2CBumble%20Bee\\%2C%20AZ"
        params = {'url': url}
        res = self.graph.query("CREATE (:Page {url: $url})", params)
        self.env.assertEqual(res.nodes_created, 1)

        # make sure we're able to locate node using index scan
        res = self.graph.query("MATCH (p:Page {url: $url}) RETURN p.url", params)
        self.env.assertEqual(url, res.result_set[0][0])

    def test_26_index_scan_with_other_filters(self):
        # make sure index is utilized when the compared value is not a trivial
        # expression e.g. p.name = metadata.age

        queries = ["""UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (p:person)
                      WHERE p.age = metadata.age
                      RETURN p.name""",
                    
                    # different property name
                    """UNWIND [{my_age: 30}, {my_age: 31}] AS metadata
                      MATCH (p:person)
                      WHERE p.age = metadata.my_age
                      RETURN p.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (p:person)
                      WHERE metadata.age = p.age
                      RETURN p.name""",

                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (p:person)
                      WHERE p.age = metadata[1]
                      RETURN p.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (p:person)
                      WHERE metadata[1] = p.age
                      RETURN p.name""",

                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (p:person)
                      WHERE p.age = metadata[0] + metadata[1]
                      RETURN p.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (p:person)
                      WHERE  metadata[0] + metadata[1] = p.age
                      RETURN p.name""",

                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (p:person)
                      WHERE p.age = metadata.age + metadata.age
                      RETURN p.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (p:person)
                      WHERE metadata.age + metadata.age = p.age
                      RETURN p.name"""]

        for q in queries:
            plan = self.graph.explain(q)
            self.env.assertContains('Node By Index Scan', plan)

    def test_27_multi_index_scan(self):
        # make sure multiple index scans are utilized

        queries = ["""UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE a.age = metadata.age AND b.age = metadata.age + 1
                      RETURN a.name, b.name""",

                    # different property name
                    """UNWIND [{my_age: 30}, {my_age: 31}] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE a.age = metadata.my_age AND b.age = metadata.my_age
                      RETURN a.name, b.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE metadata.my_age = a.age AND metadata.my_age = b.age
                      RETURN a.name, b.name""",

                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE a.age = metadata[1] AND b.age = metadata[0]
                      RETURN a.name, b.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE metadata[1] = a.age AND metadata[0] = b.age
                      RETURN a.name, b.name""",

                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE a.age = metadata[0] + metadata[1] AND
                            b.age = metadata[1] - metadata[0]
                      RETURN a.name, b.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [ [-1, 30], [0, 31] ] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE metadata[0] + metadata[1] = a.age AND
                            metadata[1] - metadata[0] = b.age
                      RETURN a.name, b.name""",

                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE a.age = metadata.age + metadata.age AND
                            b.age = metadata.age + metadata.age
                      RETURN a.name, b.name""",

                   # same as previous query only reversed filter operands
                   """UNWIND [{age: 30}, {age: 31}] AS metadata
                      MATCH (a:person), (b:person)
                      WHERE metadata.age + metadata.age = a.age AND
                            metadata.age + metadata.age = b.age
                      RETURN a.name, b.name"""]

        for q in queries:
            plan = self.graph.explain(q)
            self.env.assertContains('Node By Index Scan', plan)

    def test_28_array_index(self):
        # test array indexing
        # we only support index lookups of strings, numeric and booleans
        # other types e.g. points within arrays won't utilize the index

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        #----------------------------------------------------------------------
        # numerical array
        #----------------------------------------------------------------------

        # create a node with an array attribute
        samples = [-21, 30.5, 0, 90, 3.14]
        q = "CREATE (:person {samples: $samples})"
        self.graph.query(q, {'samples': samples})

        # make sure we're able to lookup the preson using index scan
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 1)

        # try searching for a non existing sample
        res = self.graph.query(q, {'x':12345}).result_set
        self.env.assertEqual(len(res), 0)

        #----------------------------------------------------------------------
        # strings array
        #----------------------------------------------------------------------

        # create a node with an array attribute
        samples = ['a', 'ab', 'abc', 'AbC', 'one tOw', 'the fat cow']
        q = "CREATE (:person {samples: $samples})"
        self.graph.query(q, {'samples': samples})

        # make sure we're able to lookup the preson using index scan
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 1)

        # try searching for a non existing sample
        res = self.graph.query(q, {'x':'non existing'}).result_set
        self.env.assertEqual(len(res), 0)

        #----------------------------------------------------------------------
        # mix numerics & strings array
        #----------------------------------------------------------------------

        # create a node with an array attribute
        samples = ['a', -21, 'ab', 30.5, 'abc', 0, 'AbC', 90, 'one tOw', 3.14, 'the fat cow']
        q = "CREATE (:person {samples: $samples})"
        self.graph.query(q, {'samples': samples})

        # make sure we're able to lookup the preson using index scan
        q = "MATCH (p:person) WHERE $x IN p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 2)

        # try searching for a non existing samples
        res = self.graph.query(q, {'x':'non existing'}).result_set
        self.env.assertEqual(len(res), 0)

        res = self.graph.query(q, {'x':12345}).result_set
        self.env.assertEqual(len(res), 0)

    def test_29_array_index(self):
        # test array indexing where the search entry is produced
        # via UNWIND

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        #----------------------------------------------------------------------
        # numerical array
        #----------------------------------------------------------------------

        # create a node with an array attribute
        q = "CREATE (:person {samples: range(0, 10, 2)})"
        self.graph.query(q)

        # make sure we're able to lookup the preson using index scan
        q = """UNWIND range(0, 10, 2) AS x
               MATCH (p:person)
               WHERE x in p.samples
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(len(res), 6)

        # look up entity using exact match
        q = """WITH range(0, 10, 2) AS arr
               MATCH (p:person)
               WHERE arr = p.samples
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(len(res), 1)

        # look up entity using exact match
        q = """WITH range(0, 10, 2) AS arr
               MATCH (p:person)
               WHERE p.samples = arr
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(len(res), 1)

    def test_30_update_array_index(self):
        # test index update of array attributes

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        # create a node with an array attribute
        samples = [48, 47, 46]
        q = "CREATE (:person {samples: $samples})"
        self.graph.query(q, {'samples': samples})

        # make sure we're able to lookup the preson using index scan
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 1)

        # update the person node with a new set of samples
        new_samples = [51, 50, 46, 'a', 'ab']
        q = """MATCH (p:person)
               WHERE $x in p.samples
               SET p.samples = $new_samples"""
        self.graph.query(q, {'x': samples[0] , 'new_samples': new_samples})

        # make sure we're able to locate the updated node
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in new_samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 1)

        # use an old sample value and make sure node couldn't be located
        q = """MATCH (p:person)
               WHERE $x in p.samples
               RETURN p"""
        res = self.graph.query(q, {'x': samples[0]}).result_set
        self.env.assertEqual(len(res), 0)

    def test_31_remove_array_index(self):
        # make sure removing an array attribute causes the entity
        # not to be found when searching for each removed array element

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        # create a node with an array attribute
        samples = [1, 2, 3.4, 'abc']
        q = "CREATE (:person {samples: $samples})"
        self.graph.query(q, {'samples': samples})

        # make sure we're able to locate the node
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 1)

        # delete the array from the node
        q = """MATCH (p:person)
               WHERE $x in p.samples
               SET p.samples = NULL"""

        res = self.graph.query(q, {'x':samples[0]}).result_set

        # make sure we're unable to locate the node
        q = "MATCH (p:person) WHERE $x in p.samples RETURN p"
        for sample in samples:
            # make sure index is utilized
            plan = str(self.graph.explain(q, {'x':sample}))
            self.env.assertNotContains('Label Scan', plan) # not expecting label scan
            self.env.assertContains('Node By Index Scan', plan) # expecting index scan

            res = self.graph.query(q, {'x':sample}).result_set
            self.env.assertEqual(len(res), 0)

    def test_32_multiple_array_indexed_entities(self):
        # test array index lookup in situations where there are multiple
        # entities which match the query

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        # create a node with an array attribute
        q = """UNWIND range(0, 10) AS x
               CREATE (:person {samples: [x, x+1, x/3, tostring(x)]})"""
        self.graph.query(q)

        # make sure we're able to locate the nodes
        q = """UNWIND range(0, 10) AS x
               MATCH (p:person)
               WHERE tostring(x) in p.samples
               RETURN count(DISTINCT p)"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(res[0][0], 11)

    def test_33_non_supported_array_entries(self):
        # make sure we can find entities which contains non supported
        # index array entries e.g. point and sub arrys

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        # create a node with an array attribute containing non indexable
        # array entries
        q = "CREATE (:person {samples: [[1], point({latitude: 10, longitude: 20})]})"
        self.graph.query(q)

        # try to find an unsupported data type
        q = """WITH [1] AS entry
               MATCH (p:person)
               WHERE entry in p.samples
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(len(res), 1)

        # try to find an unsupported data type
        q = """WITH point({latitude: 10, longitude: 20}) AS entry
               MATCH (p:person)
               WHERE entry in p.samples
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q).result_set
        self.env.assertEqual(len(res), 1)

    def test_34_exact_match_array_value(self):
        # make sure we can locate entities using exact match

        # create an exact match index over person:samples
        self.graph.create_node_range_index('person', 'samples')
        wait_for_indices_to_sync(self.graph)

        # create a node with an array attribute containing non indexable
        # array entries
        entries = [1, 2, 23, 'abc', 'B']
        q = "CREATE (:person {samples: $entries})"
        self.graph.query(q, {'entries': entries})

        # try to find an unsupported data type
        q = """WITH $entries AS entries
               MATCH (p:person)
               WHERE entries = p.samples
               RETURN p"""

        # make sure index is utilized
        plan = str(self.graph.explain(q, {'entries': entries}))
        self.env.assertNotContains('Label Scan', plan) # not expecting label scan
        self.env.assertContains('Node By Index Scan', plan) # expecting index scan

        res = self.graph.query(q, {'entries': entries}).result_set
        self.env.assertEqual(len(res), 1)

    def test_35_non_indexable_literal_retains_filter(self):
        # Regression (PR #393 review): `WHERE n.v = [1,2,3]` must not
        # drop the filter. At plan time we can't prove the list is
        # indexable, and at runtime `can_utilize_index` rejects it
        # — without the retained filter the scan falls back to all
        # nodes of the label and returns every one.
        self.graph.query("CREATE (:L {v: 1})")
        self.graph.query("CREATE (:L {v: 2})")
        self.graph.create_node_range_index('L', 'v')
        wait_for_indices_to_sync(self.graph)

        q = "MATCH (n:L) WHERE n.v = [1, 2, 3] RETURN n.v"
        res = self.graph.query(q).result_set
        # `n.v` is a scalar int, never a list — no row should match.
        self.env.assertEqual(res, [])

    def test_39_in_needs_the_bare_property(self):
        # `abs(n.a) IN [1]` and `2 IN [n.a, n.b]` only contain n.a; they
        # must not become `n.a IN [..]` or an array-contains on n.a.
        with_idx = self.db.select_graph("index_parity_idx")
        no_idx = self.db.select_graph("index_parity_scan")
        setup = "CREATE (:L {k:1, a:1}), (:L {k:2, a:-1}), (:L {k:3, a:2, b:7})"
        try:
            with_idx.create_node_range_index('L', 'a')
            wait_for_indices_to_sync(with_idx)
            with_idx.query(setup)
            no_idx.query(setup)
            for q in ["MATCH (n:L) WHERE abs(n.a) IN [1] RETURN n.k",
                      "MATCH (n:L) WHERE toString(n.a) IN ['1'] RETURN n.k",
                      "MATCH (n:L) WHERE n.a + 1 IN [2] RETURN n.k",
                      "MATCH (n:L) WHERE 2 IN [n.a, n.b] RETURN n.k",
                      "MATCH (n:L) WHERE -1 IN [n.a] RETURN n.k"]:
                self.env.assertNotContains('Node By Index Scan', str(with_idx.explain(q)), message=q)
                self.env.assertEqual(sorted(with_idx.query(q).result_set),
                                     sorted(no_idx.query(q).result_set), message=q)
            # the bare property is still served by the index
            q = "MATCH (n:L) WHERE n.a IN [1, 2] RETURN n.k"
            self.env.assertContains('Node By Index Scan', str(with_idx.explain(q)))
            self.env.assertEqual(sorted(with_idx.query(q).result_set), [[1], [3]])
            # ... also when parenthesized
            q = "MATCH (n:L) WHERE (n.a) IN [1, 2] RETURN n.k"
            self.env.assertContains('Node By Index Scan', str(with_idx.explain(q)), message=q)
            self.env.assertEqual(sorted(with_idx.query(q).result_set), [[1], [3]])
        finally:
            with_idx.delete()
            no_idx.delete()

    def _index_vs_scan(self, indices, setup, queries, expect_index=True,
                       expected_rows=None):
        # Run each query on a graph with the indices and on one without,
        # and require the same rows: an index must never change a result.
        # `expected_rows`, when given, pins each query's sorted rows too, so the
        # parity check cannot pass on two equally wrong (e.g. empty) results.
        with_idx = self.db.select_graph("index_parity_idx")
        no_idx = self.db.select_graph("index_parity_scan")
        try:
            for label, attr in indices:
                with_idx.create_node_range_index(label, attr)
            wait_for_indices_to_sync(with_idx)
            with_idx.query(setup)
            no_idx.query(setup)
            for i, q in enumerate(queries):
                if expect_index:
                    self.env.assertContains('Node By Index Scan', str(with_idx.explain(q)))
                expected = sorted(no_idx.query(q).result_set)
                actual = sorted(with_idx.query(q).result_set)
                self.env.assertEqual(actual, expected, message=q)
                if expected_rows is not None:
                    self.env.assertEqual(actual, sorted(expected_rows[i]), message=q)
        finally:
            with_idx.delete()
            no_idx.delete()

    def test_38_exclusive_equal_string_bounds(self):
        # `> 'a' AND < 'a'` is empty; the equal-bounds exact-match
        # shortcut must only apply when both bounds are inclusive.
        self._index_vs_scan(
            [('L', 'v')],
            "CREATE (:L {v:'a', k:'a'}), (:L {v:'b', k:'b'})",
            ["MATCH (n:L) WHERE n.v > 'a' AND n.v < 'a' RETURN n.k",
             "MATCH (n:L) WHERE n.v >= 'a' AND n.v < 'a' RETURN n.k",
             "MATCH (n:L) WHERE n.v > 'a' AND n.v <= 'a' RETURN n.k",
             "MATCH (n:L) WHERE n.v >= 'a' AND n.v <= 'a' RETURN n.k"])

    def test_40_temporals_not_in_numeric_range(self):
        # Temporals must not be indexed as their raw number, where numeric
        # ranges would match them. Each query has a numeric match, so the
        # expected rows are non-empty and a temporal leaking in shows up.
        self._index_vs_scan(
            [('L', 'v')],
            "CREATE (:L {v:5, k:'int'}), (:L {v:-3, k:'neg'}), (:L {v:86400, k:'day'}),"
            " (:L {v:date('2020-01-01'), k:'date'}), (:L {v:date('1960-01-01'), k:'old'}),"
            " (:L {v:duration('P1D'), k:'dur'}), (:L {v:localtime('01:00:00'), k:'time'}),"
            " (:L {v:localdatetime('2020-01-01T00:00:00'), k:'ldt'})",
            ["MATCH (n:L) WHERE n.v > 0 RETURN n.k",
             "MATCH (n:L) WHERE n.v < 0 RETURN n.k",
             "MATCH (n:L) WHERE n.v = 86400 RETURN n.k"],
            expected_rows=[[['day'], ['int']], [['neg']], [['day']]])

    def test_41_open_bound_includes_infinity(self):
        # An absent bound is unbounded: `n.v > 0` selects a stored +inf.
        self._index_vs_scan(
            [('L', 'v')],
            "CREATE (:L {v:1.0/0.0, k:'inf'}), (:L {v:-1.0/0.0, k:'-inf'}), (:L {v:1, k:'one'})",
            ["MATCH (n:L) WHERE n.v > 0 RETURN n.k",
             "MATCH (n:L) WHERE n.v < 0 RETURN n.k",
             "MATCH (n:L) WHERE n.v >= 1.0/0.0 RETURN n.k",
             "MATCH (n:L) WHERE n.v <= -1.0/0.0 RETURN n.k"],
            expected_rows=[[['inf'], ['one']], [['-inf']], [['inf']], [['-inf']]])

    def test_42_parenthesised_predicates_use_the_index(self):
        # #3331: parentheses around a WHERE, or around one of its conjuncts,
        # change nothing about what it means, so the index is used either way.
        g = self.db.select_graph('parenthesised_index')
        g.query("UNWIND range(1, 300) AS i CREATE (:A {k: i % 100, s: i % 3})")
        g.create_node_range_index('A', 'k')
        wait_for_indices_to_sync(g)

        expected = g.query("MATCH (n:A) WHERE n.k = 7 AND n.s = 1 RETURN count(n)").result_set
        self.env.assertEqual(expected, [[1]])
        queries = [
            ("MATCH (n:A) WHERE (n.k = 7 AND n.s = 1) RETURN count(n)", None),
            ("MATCH (n:A) WHERE (n.k = 7) AND n.s = 1 RETURN count(n)", None),
            ("MATCH (n:A) WHERE ((n.k = 7) AND (n.s = 1)) RETURN count(n)", None),
            ("MATCH (n:A) WHERE (n.s = 1 AND ((n.k = 7))) RETURN count(n)", None),
            ("MATCH (n:A) WHERE (n.s = 1 AND n.s >= 0) AND (n.k = 7) RETURN count(n)", None),
            ("MATCH (n:A) WHERE (n.k = $k AND n.s = $s) RETURN count(n)", {'k': 7, 's': 1}),
            ("MATCH (n:A) WHERE ((n.k = $k) AND (n.s = $s)) RETURN count(n)", {'k': 7, 's': 1}),
            ("MATCH (n:A) WHERE (n.k IN [7]) AND n.s = 1 RETURN count(n)", None),
        ]
        for q, params in queries:
            plan = str(g.explain(q, params))
            self.env.assertContains('Node By Index Scan', plan, message=q)
            self.env.assertNotContains('Label Scan', plan, message=q)
            self.env.assertEqual(g.query(q, params).result_set, expected, message=q)

        g.delete()

    def test_43_merged_filters_use_the_index(self):
        # A pattern's inline attributes and its WHERE are separate filters
        # that push-down merges into one; the merge keeps the conjuncts flat,
        # so the index still sees the indexed one.
        g = self.db.select_graph('merged_filters_index')
        g.query("UNWIND range(1, 300) AS i CREATE (:A {k: i % 100, s: i % 3, t: i % 7})")
        g.create_node_range_index('A', 'k')
        wait_for_indices_to_sync(g)

        expected = g.query("MATCH (n:A) WHERE n.k = 7 AND n.s = 1 AND n.t = 2 RETURN count(n)").result_set
        queries = [
            "MATCH (n:A {s: 1}) WHERE (n.k = 7 AND n.t = 2) RETURN count(n)",
            "MATCH (n:A {s: 1, t: 2}) WHERE ((n.k = 7) AND n.k >= 0) RETURN count(n)",
            "MATCH (n:A {k: 7}) WHERE (n.s = 1 AND (n.t = 2)) RETURN count(n)",
        ]
        for q in queries:
            plan = str(g.explain(q))
            self.env.assertContains('Node By Index Scan', plan, message=q)
            self.env.assertNotContains('Label Scan', plan, message=q)
            self.env.assertEqual(g.query(q).result_set, expected, message=q)

        g.delete()

    def test_44_array_contains_conjunction_keeps_its_filter(self):
        # The index answers `v IN n.arr` with possible false positives: a
        # numeric key is shared by `1` and `true`. Alone, the predicate keeps
        # its filter; inside a conjunction it must keep it too, or `[true, 2]`
        # satisfies `1 IN n.v AND 2 IN n.v`.
        g = self.db.select_graph('array_contains_conjunction')
        g.create_node_range_index('L', 'v')
        wait_for_indices_to_sync(g)
        g.query("CREATE (:L {v: [true, 2]}), (:L {v: [1, 2]})")

        q = "MATCH (n:L) WHERE 1 IN n.v AND 2 IN n.v RETURN n.v"
        self.env.assertContains('Node By Index Scan', str(g.explain(q)))
        self.env.assertEqual(g.query(q).result_set, [[[1, 2]]])

        g.delete()

    def test_45_unwind_then_match_on_indexed_property_seeks_per_row(self):
        # `UNWIND .. MATCH (s ..) MATCH (p:L {k: e.x})`: the second MATCH is
        # joined to the first one by an inline property only. It used to become
        # a Value Hash Join over a scan of the whole label (#3887), whose cost
        # grows with the label however few rows the UNWIND produces. With an
        # index on `k` and a small outer side each row seeks the index; a bulk
        # batch keeps the hash join, which reads the label once.
        g = self.db.select_graph('unwind_match_seek')
        g.create_node_range_index('Sensor', 'id')
        g.create_node_range_index('Reading', 'ts')
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 9) AS i CREATE (:Sensor {id: i})")
        g.query("UNWIND range(0, 1999) AS i CREATE (:Reading {ts: i, nts: i})")
        # a duplicate key, so a seek has to return every match
        g.query("CREATE (:Reading {ts: 5, nts: 5})")

        q = ("UNWIND [{sid: 1, pts: 5}, {sid: 2, pts: 7}, {sid: 3, pts: 99999}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading {ts: e.pts}) "
             "RETURN s.id, p.ts ORDER BY s.id")
        plan = str(g.explain(q))
        self.env.assertEqual(plan.count('Node By Index Scan'), 2)
        self.env.assertNotContains('Value Hash Join', plan)
        self.env.assertNotContains('Label Scan', plan)
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [1, 5], [2, 7]])

        # a WHERE conjunct that reads the outer row too
        q = ("UNWIND [{sid: 1, pts: 5, k: 5}, {sid: 2, pts: 7, k: 8}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading {ts: e.pts}) WHERE p.nts = e.k "
             "RETURN s.id, p.ts ORDER BY s.id")
        self.env.assertNotContains('Value Hash Join', str(g.explain(q)))
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [1, 5]])

        # many outer rows against a small label: one scan beats a lookup per row
        q = ("UNWIND range(0, 999) AS i MATCH (s:Sensor {id: i % 10}) "
             "MATCH (p:Reading {ts: i}) RETURN count(*)")
        self.env.assertContains('Value Hash Join', str(g.explain(q)))
        self.env.assertEqual(g.query(q).result_set, [[1001]])

        # no index on the joined property: only the hash join reads the label once
        q = ("UNWIND [{sid: 1, pts: 5}, {sid: 2, pts: 7}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading {nts: e.pts}) "
             "RETURN s.id, p.nts ORDER BY s.id")
        plan = str(g.explain(q))
        self.env.assertContains('Value Hash Join', plan)
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [1, 5], [2, 7]])

        # the later MATCH is a separate isomorphism scope (#2923): `p` may be `s`'s twin
        q = ("UNWIND [5] AS x MATCH (a:Reading {ts: x}) MATCH (b:Reading {ts: x}) "
             "RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[4]])

        g.delete()

    def test_45a_unwind_then_match_seek_keeps_guards_and_unsafe_keys_out(self):
        # The per-row seek of `test_45` only takes what an index can serve
        # from the outer row. Everything else about the join stays where the
        # hash-join plan evaluated it.
        g = self.db.select_graph('unwind_match_seek_guards')
        g.create_node_range_index('Sensor', 'id')
        g.create_node_range_index('Reading', 'ts')
        g.create_node_range_index('A', 'a')
        g.create_node_range_index('B', 'b')
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 9) AS i CREATE (:Sensor {id: i})")
        g.query("UNWIND range(0, 1999) AS i CREATE (:Reading {ts: i, nts: i})")
        g.query("CREATE (:A:B {a: 1, b: 2}), (:A {a: 1}), (:B {b: 2})")

        # A guard on the scanned node runs before a conjunct that would fail
        # without it: node ts=0 has nts=0, and `10 / 0` is an error.
        q = ("UNWIND [{sid: 1, pts: 0, q: 10}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading) "
             "WHERE p.ts = e.pts AND p.nts <> 0 AND e.q / p.nts > 0 RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[0]])

        # A key that reads the scanned node cannot be evaluated before the scan.
        q = ("UNWIND [{sid: 1, pts: 5}, {sid: 2, pts: 7}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading) "
             "WHERE p.ts = e.pts + id(p) * 0 RETURN s.id, p.ts ORDER BY s.id")
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [2, 7]])

        # A key that is not deterministic would be evaluated twice.
        q = ("UNWIND [{sid: 1, pts: 5}, {sid: 2, pts: 7}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading) "
             "WHERE p.ts = e.pts + toInteger(rand() * 0) RETURN s.id, p.ts ORDER BY s.id")
        # only `s` is read from an index
        self.env.assertEqual(str(g.explain(q)).count('Node By Index Scan'), 1)
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [2, 7]])

        # A filter on the scanned branch that is not deterministic runs per
        # outer row after the rewrite, so the branch is left alone.
        q = ("UNWIND [{sid: 1, pts: 5}, {sid: 2, pts: 7}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading) "
             "WHERE p.ts = e.pts AND p.nts + toInteger(rand() * 0) >= 0 "
             "RETURN s.id, p.ts ORDER BY s.id")
        self.env.assertEqual(str(g.explain(q)).count('Node By Index Scan'), 1)
        self.env.assertEqual(g.query(q).result_set, [[1, 5], [2, 7]])

        # Two conjuncts served by indexes of different labels: one lookup can
        # use only one of them, and the other must still be checked.
        q = ("UNWIND [{sid: 1, a: 1, b: 2}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:A:B) "
             "WHERE p.a = e.a AND p.b = e.b RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[1]])

        # A disjunction whose branches need different labels' indexes.
        q = ("UNWIND [{sid: 1, a: 9, b: 2}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:A:B) "
             "WHERE p.a = e.a OR p.b = e.b RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[1]])

        # A range key that can fail stays behind the scanned branch's guard:
        # every `G` node is rejected by `p.nts <> 0`, so `e.q / e.d` never runs.
        g.create_node_range_index('G', 'ts')
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 599) AS i CREATE (:G {ts: i, nts: 0})")
        q = ("UNWIND [{sid: 1, q: 5, d: 0}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:G) "
             "WHERE p.nts <> 0 AND p.ts > e.q / e.d RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[0]])
        # Arithmetic can fail too: `'x' * 1` is a type error.
        q = ("UNWIND [{sid: 1, w: 'x'}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:G) "
             "WHERE p.nts <> 0 AND p.ts > e.w * 1 RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[0]])

        # A disjunction is evaluated whole by the index query, so a failing
        # disjunct is not moved: every `H` node matches the first disjunct,
        # which short-circuits the division.
        g.create_node_range_index('H', 'ts')
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 599) AS i CREATE (:H {ts: 1})")
        q = ("UNWIND [{sid: 1, pts: 1, q: 5, d: 0}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:H) "
             "WHERE p.ts = e.pts OR p.ts > e.q / e.d RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[600]])

        g.delete()

    def test_46_disjunction_over_two_nodes_seeks_each_node(self):
        # `(a.k = x AND b.k = y) OR (a.k = y AND b.k = x)` reads both nodes, so
        # it waits for both; but it cannot hold unless `a.k = x OR a.k = y`
        # does, and that much seeks `a`'s index before the traversal (#4079).
        # Each control writes the same predicate as `a.k + '' = x`, which no
        # index serves, so it must answer the same from label scans.
        cases = [
            # A pattern comprehension, the shape of LDBC IC14.
            ("""WITH 32 AS x, 31 AS y
                RETURN size([(a:person)-[:friend]->(b:person)
                             WHERE (a.age = x AND b.age = y) OR (a.age = y AND b.age = x) | 1])""",
             """WITH 32 AS x, 31 AS y
                RETURN size([(a:person)-[:friend]->(b:person)
                             WHERE (a.age + 0 = x AND b.age + 0 = y) OR (a.age + 0 = y AND b.age + 0 = x) | 1])""",
             1),
            # A null value matches nothing, through the index or not.
            ("""WITH null AS x, 31 AS y
                RETURN size([(a:person)-[:friend]->(b:person)
                             WHERE (a.age = x AND b.age = y) OR (a.age = y AND b.age = x) | 1])""",
             """WITH null AS x, 31 AS y
                RETURN size([(a:person)-[:friend]->(b:person)
                             WHERE (a.age + 0 = x AND b.age + 0 = y) OR (a.age + 0 = y AND b.age + 0 = x) | 1])""",
             1),
            ("""MATCH (a:person)-[:friend]->(b:person)
                WHERE (a.age = 32 AND b.age = 31) OR (a.age = 31 AND b.age = 32)
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             """MATCH (a:person)-[:friend]->(b:person)
                WHERE (a.age + 0 = 32 AND b.age + 0 = 31) OR (a.age + 0 = 31 AND b.age + 0 = 32)
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             1),
            # Each side of a Cartesian product seeks its own index.
            ("""MATCH (a:person), (b:person)
                WHERE (a.age = 26 AND b.age = 34) OR (a.age = 34 AND b.age = 26)
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             """MATCH (a:person), (b:person)
                WHERE (a.age + 0 = 26 AND b.age + 0 = 34) OR (a.age + 0 = 34 AND b.age + 0 = 26)
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             2),
            # Next to another condition on the node, the OR is still served by the index:
            # one node as written, and the restriction a two-node disjunction implies.
            ("""MATCH (a:person) WHERE a.gender = 'male' AND (a.age = 32 OR a.age = 26)
                RETURN a.name ORDER BY a.name""",
             """MATCH (a:person) WHERE a.gender = 'male' AND (a.age + 0 = 32 OR a.age + 0 = 26)
                RETURN a.name ORDER BY a.name""",
             1),
            ("""MATCH (a:person)-[:friend]->(b:person)
                WHERE a.gender = 'male' AND ((a.age = 32 AND b.age = 31) OR (a.age = 31 AND b.age = 32))
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             """MATCH (a:person)-[:friend]->(b:person)
                WHERE a.gender = 'male' AND ((a.age + 0 = 32 AND b.age + 0 = 31) OR (a.age + 0 = 31 AND b.age + 0 = 32))
                RETURN a.name, b.name ORDER BY a.name, b.name""",
             1),
        ]
        for q, control, seeks in cases:
            plan = str(self.graph.explain(q))
            self.env.assertEqual(plan.count('Node By Index Scan'), seeks, message=plan)
            self.env.assertNotContains('Node By Index Scan', str(self.graph.explain(control)))
            expected = self.graph.query(control).result_set
            self.env.assertEqual(self.graph.query(q).result_set, expected, message=q)

        # The controls are not vacuous: each non-null case finds something.
        for q, _, _ in cases[:1] + cases[2:]:
            self.env.assertNotEqual(self.graph.query(q).result_set, [[0]], message=q)
            self.env.assertNotEqual(self.graph.query(q).result_set, [], message=q)

    def test_46a_disjunction_keeps_a_conjunct_that_can_fail(self):
        # Only what cannot fail moves down. Moved onto every `a`,
        # `a.age = 1 / 0` would divide by zero; with the disjunction it never
        # runs, because `b.age = 99` is false first on every row that gets there.
        q = """MATCH (a:person)-[:friend]->(b:person)
               WHERE (b.age = 31 AND a.age = 32) OR (b.age = 99 AND a.age = 1 / 0)
               RETURN a.name, b.name ORDER BY a.name, b.name"""
        expected = self.graph.query("""MATCH (a:person)-[:friend]->(b:person)
                                       WHERE b.age = 31 AND a.age = 32
                                       RETURN a.name, b.name ORDER BY a.name, b.name""").result_set
        self.env.assertNotEqual(expected, [])
        self.env.assertEqual(self.graph.query(q).result_set, expected)

        # A parameter the query was not given fails only when read, and
        # `b.age = 99` keeps the disjunction from reading `$x`.
        q = """MATCH (a:person)-[:friend]->(b:person)
               WHERE (b.age = 99 AND a.age = $x) OR (b.age = 31 AND a.age = 32)
               RETURN a.name, b.name ORDER BY a.name, b.name"""
        self.env.assertEqual(self.graph.query(q).result_set, expected)

    def test_46b_disjunction_stays_above_an_earlier_skip_or_limit(self):
        # `WITH *` keeps `a` a node, so its part of the disjunction qualifies to
        # move down; below `LIMIT 1` it would pick the row instead of filtering
        # the one picked.
        g = self.db.select_graph('disjunction_paging')
        g.query("CREATE (:A {p: 5})-[:R]->(:B {p: 1}), (:A {p: 1})-[:R]->(:B {p: 2})")
        self.env.assertEqual(g.query("MATCH (a:A) WITH * LIMIT 1 RETURN a.p").result_set, [[5]])
        where = "WHERE (a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1) RETURN a.p, b.p"
        q = f"MATCH (a:A) WITH * LIMIT 1 MATCH (a)-[:R]->(b:B) {where}"
        self.env.assertEqual(g.query(q).result_set, [])
        q = f"MATCH (a:A) WITH * SKIP 1 MATCH (a)-[:R]->(b:B) {where}"
        self.env.assertEqual(g.query(q).result_set, [[1, 2]])
        g.delete()

    def test_46c_disjunction_keeps_the_seek_of_a_joined_input(self):
        # `p.ts = toInteger(e.pts)` lets each UNWIND row seek `p`'s index
        # (test_45). A filter of `p`'s own would make the key, which can fail,
        # wait for it, and the plan would read every Reading instead.
        g = self.db.select_graph('disjunction_seek')
        g.create_node_range_index('Sensor', 'id')
        g.create_node_range_index('Reading', 'ts')
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 9) AS i CREATE (:Sensor {id: i})")
        g.query("UNWIND range(0, 1999) AS i CREATE (:Reading {ts: i, nts: i % 100})")
        q = ("UNWIND [{sid: 1, pts: 5, k: 1}] AS e "
             "MATCH (s:Sensor {id: e.sid}) MATCH (p:Reading) "
             "WHERE p.ts = toInteger(e.pts) AND ((p.nts = 5 AND e.k = 1) OR (p.nts = 7 AND e.k = 2)) "
             "RETURN count(*)")
        plan = str(g.explain(q))
        self.env.assertNotContains('Value Hash Join', plan)
        self.env.assertEqual(plan.count('Node By Index Scan'), 2)
        self.env.assertEqual(g.query(q).result_set, [[1]])
        g.delete()

    def test_47_disjunction_over_two_labels_indexes(self):
        # One index lookup answers every branch of an OR, so the branches must
        # use one label's index: `a` is indexed on A, `b` on B, and a seek of
        # A's index alone for both finds nothing for `p.b = 2`.
        g = self.db.select_graph('disjunction_two_labels')
        g.create_node_range_index('A', 'a')
        g.create_node_range_index('B', 'b')
        wait_for_indices_to_sync(g)
        g.query("CREATE (:A:B {a: 1, b: 2}), (:C {x: 2})")
        q = "MATCH (p:A:B) WHERE p.a = 9 OR p.b = 2 RETURN count(*)"
        self.env.assertEqual(g.query(q).result_set, [[1]])
        q = ("MATCH (p:A:B), (q:C) WHERE (p.a = 9 AND q.x = 1) OR (p.b = 2 AND q.x = 2) "
             "RETURN count(*)")
        self.env.assertEqual(g.query(q).result_set, [[1]])
        # Next to `p.b = 2`, which seeks B's index, the OR on A's stays a filter,
        # wherever it is written.
        for q in ["MATCH (p:A:B) WHERE (p.a = 1 OR p.a = 9) AND p.b = 2 RETURN count(*)",
                  "MATCH (p:A:B) WHERE p.b = 2 AND (p.a = 1 OR p.a = 9) RETURN count(*)"]:
            self.env.assertEqual(g.query(q).result_set, [[1]], message=q)
        g.delete()

    def test_47a_disjunction_over_two_attributes_stays_a_filter(self):
        # Next to `n.q = 1`, an OR over one attribute joins `q`'s index seek, but
        # one over `p` and `r` stays a filter: the native index intersects one
        # column per attribute, and cannot take a member that reads two.
        g = self.db.select_graph('disjunction_two_attributes')
        g.create_node_range_index('L', 'q', 'p', 'r')
        wait_for_indices_to_sync(g)
        g.query("CREATE (:L {q: 1, p: 2, r: 0}), (:L {q: 1, p: 0, r: 3}), "
                "(:L {q: 1, p: 0, r: 0}), (:L {q: 2, p: 2, r: 3})")
        cases = [("MATCH (n:L) WHERE n.q = 1 AND (n.p = 2 OR n.r = 3) RETURN count(n)", True, 2),
                 ("MATCH (n:L) WHERE n.q = 1 AND (n.p = 2 OR n.p = 0) RETURN count(n)", False, 3)]
        for q, filtered, count in cases:
            plan = str(g.explain(q))
            self.env.assertContains('Node By Index Scan', plan)
            self.env.assertEqual('Filter' in plan, filtered, message=plan)
            self.env.assertEqual(g.query(q).result_set, [[count]], message=q)
        g.delete()

    def test_48_point_predicates_match_a_scan(self):
        # Every point predicate the index serves must return what a scan
        # does: a point range (answered with every point, the filter narrows
        # it), a zero radius (the centre itself), a point inside an IN list,
        # and a NULL centre or radius (no rows, not an error).
        queries = [
            "MATCH (n:L) WHERE n.loc > point({latitude: 2, longitude: 2}) RETURN n.loc ORDER BY n.loc.latitude",
            "MATCH (n:L) WHERE distance(n.loc, point({latitude: 1, longitude: 1})) <= 0 RETURN n.loc",
            "MATCH (n:L) WHERE n.loc IN [1, point({latitude: 5, longitude: 5})] RETURN n.loc ORDER BY toString(n.loc)",
            "MATCH (n:L) WHERE distance(n.loc, null) < 100 RETURN n.loc",
            "MATCH (n:L) WHERE distance(n.loc, point({latitude: 1, longitude: 1})) < null RETURN n.loc",
        ]
        # Points only: `distance()` over a non-point is a type error, with or
        # without the index. The `1` in the IN list still has to reach the
        # index beside the point.
        create = ("CREATE (:L {loc: point({latitude: 1, longitude: 1})}), "
                  "(:L {loc: point({latitude: 5, longitude: 5})})")

        truth = self.db.select_graph('point_predicates_scan')
        truth.query(create)
        expected = [truth.query(q).result_set for q in queries]
        truth.delete()

        g = self.db.select_graph('point_predicates_index')
        g.create_node_range_index('L', 'loc')
        wait_for_indices_to_sync(g)
        g.query(create)
        for q, want in zip(queries, expected):
            self.env.assertContains('Node By Index Scan', str(g.explain(q)), message=q)
            self.env.assertEqual(g.query(q).result_set, want, message=q)
        g.delete()

        # An IN list holding a member no kind holds (a date) beside a point must
        # not lose the date's rows: the list is kept whole and the query scans.
        q = ("MATCH (n:D) WHERE n.v IN [point({latitude: 5, longitude: 5}), "
             "date('2020-01-01')] RETURN toString(n.v) ORDER BY toString(n.v)")
        create = ("CREATE (:D {v: point({latitude: 5, longitude: 5})}), "
                  "(:D {v: date('2020-01-01')}), (:D {v: 3})")
        truth = self.db.select_graph('point_date_in_scan')
        truth.query(create)
        want = truth.query(q).result_set
        truth.delete()
        self.env.assertEqual(len(want), 2)
        g = self.db.select_graph('point_date_in_index')
        g.create_node_range_index('D', 'v')
        wait_for_indices_to_sync(g)
        g.query(create)
        self.env.assertEqual(g.query(q).result_set, want, message=q)
        g.delete()

    def test_49_point_predicates_match_a_scan_on_either_build(self):
        # Every point predicate on an indexed label answers what a scan does,
        # on the RediSearch build and the native one alike: a point equality
        # or range (RediSearch holds no point keys, so it scans there), a
        # distance over an expression of the property (only the property
        # itself is read from the index), a circle reaching past RediSearch's
        # latitude range (|lat| > 85.05), and a radius below RediSearch's
        # cell size.
        create = ("CREATE (:L {i: 0, loc: point({latitude: 1, longitude: 1})}), "
                  "(:L {i: 1, loc: point({latitude: 5, longitude: 5})}), "
                  "(:L {i: 2, loc: point({latitude: 89, longitude: 10})}), "
                  "(:L {i: 3, loc: point({latitude: -88, longitude: 10})}), "
                  "(:L {i: 4})")
        origin = "point({latitude: 0, longitude: 0})"
        queries = [
            "MATCH (n:L) WHERE n.loc = point({latitude: 1, longitude: 1}) RETURN n.i",
            "WITH point({latitude: 1, longitude: 1}) AS p MATCH (n:L) WHERE n.loc = p RETURN n.i",
            "MATCH (n:L) WHERE n.loc < point({latitude: 2, longitude: 2}) RETURN n.i",
            f"MATCH (n:L) WHERE distance(coalesce(n.loc, {origin}), {origin}) < 100 RETURN n.i",
            "MATCH (n:L) WHERE distance(n.loc, point({latitude: 89, longitude: 10})) < 1000 RETURN n.i",
            "MATCH (n:L) WHERE distance(n.loc, point({latitude: -88, longitude: 10})) < 1000 RETURN n.i",
            "MATCH (n:L) WHERE distance(n.loc, point({latitude: 1, longitude: 1})) < 0.0001 RETURN n.i",
        ]
        g = self.db.select_graph('point_predicates_either_build')
        g.query(create)
        expected = [g.query(q).result_set for q in queries]
        for q, e in zip(queries, expected):
            self.env.assertEqual(len(e), 1, message=q)
        g.create_node_range_index('L', 'loc')
        wait_for_indices_to_sync(g)
        for q, want in zip(queries, expected):
            self.env.assertEqual(g.query(q).result_set, want, message=q)
        g.delete()

    def test_50_range_index_after_a_fulltext_index_on_the_same_property(self):
        # A full-text index created on a property before its range index must
        # not capture the range queries. On the RediSearch build both are
        # fields of one index, and every range-family query used to take the
        # property's first field, the full-text one, and match nothing
        # (W4-index-1): equality, ranges, IN and distance() all returned [].
        g = self.db.select_graph('range_after_fulltext')
        g.query("UNWIND range(0, 9) AS i CREATE (:L {s: 'v' + toString(i), n: i, "
                "loc: point({latitude: 1.0 + i * 0.001, longitude: 2.0})})")
        origin = "point({latitude: 1.0, longitude: 2.0})"
        queries = [
            "MATCH (x:L) WHERE x.s = 'v3' RETURN x.n ORDER BY x.n",
            "MATCH (x:L) WHERE x.s > 'v7' RETURN x.n ORDER BY x.n",
            "MATCH (x:L) WHERE x.n >= 8 RETURN x.n ORDER BY x.n",
            "MATCH (x:L {n: 4}) RETURN x.n",
            "MATCH (x:L) WHERE x.s IN ['v1', 'v2'] RETURN x.n ORDER BY x.n",
            f"MATCH (x:L) WHERE distance(x.loc, {origin}) < 500 RETURN x.n ORDER BY x.n",
            f"MATCH (x:L) WHERE x.loc = {origin} RETURN x.n",
        ]
        expected = [g.query(q).result_set for q in queries]
        for q, e in zip(queries, expected):
            self.env.assertGreater(len(e), 0, message=q)
        g.query("CREATE FULLTEXT INDEX FOR (x:L) ON (x.s, x.n, x.loc)")
        g.create_node_range_index('L', 's', 'n', 'loc')
        wait_for_indices_to_sync(g)
        for q, want in zip(queries, expected):
            self.env.assertIn("Index Scan", str(g.explain(q)), message=q)
            self.env.assertEqual(g.query(q).result_set, want, message=q)
        g.delete()

    def test_36_scalar_array_scalar_round_trip(self):
        # A property changing kind — scalar -> array -> scalar — must re-index
        # cleanly each time.
        #
        # Scalars and array elements are held apart (RediSearch keeps a
        # `numeric:arr` sub-field; the native index keeps a second tree), because
        # `n.v = 1` must NOT match a node whose `v` is `[1, 2]`, and `1 IN n.v`
        # must NOT match a node whose `v` is the scalar `1`. Every transition
        # therefore has to delete from one side and insert into the other. A
        # remove that routed on the NEW value's kind rather than the OLD one
        # would leave a tuple stranded on the wrong side, and nothing in the
        # scalar path re-checks the index's answer.
        self.graph.create_node_range_index('rt', 'v')
        wait_for_indices_to_sync(self.graph)

        self.graph.query("CREATE (:rt {v: 1})")

        def eq(x):
            q = "MATCH (n:rt) WHERE n.v = $x RETURN count(n)"
            return self.graph.query(q, {'x': x}).result_set[0][0]

        def contains(x):
            q = "MATCH (n:rt) WHERE $x IN n.v RETURN count(n)"
            return self.graph.query(q, {'x': x}).result_set[0][0]

        # scalar
        self.env.assertEqual(eq(1), 1)
        self.env.assertEqual(contains(1), 0)

        # -> array. The scalar tuple must be gone, not merely shadowed.
        self.graph.query("MATCH (n:rt) SET n.v = [1, 2]")
        self.env.assertEqual(eq(1), 0)
        self.env.assertEqual(contains(1), 1)
        self.env.assertEqual(contains(2), 1)

        # -> array with one element dropped
        self.graph.query("MATCH (n:rt) SET n.v = [2]")
        self.env.assertEqual(contains(1), 0)
        self.env.assertEqual(contains(2), 1)

        # -> back to a scalar holding a value that was previously an *element*.
        # The same key crosses back, which is the case a kind-confused remove
        # gets wrong in both directions at once.
        self.graph.query("MATCH (n:rt) SET n.v = 2")
        self.env.assertEqual(eq(2), 1)
        self.env.assertEqual(contains(2), 0)

        # Both transitions inside a single transaction: the pending layer
        # collapses multi-SET to (first_old, final_new), so the intermediate
        # array must never reach the index at all.
        self.graph.query("MATCH (n:rt) SET n.v = [7, 8] SET n.v = 9")
        self.env.assertEqual(eq(9), 1)
        self.env.assertEqual(contains(7), 0)
        self.env.assertEqual(contains(8), 0)

        # Deleting the entity must clear whichever side currently holds it.
        self.graph.query("MATCH (n:rt) SET n.v = [4, 5]")
        self.graph.query("MATCH (n:rt) DELETE n")
        self.env.assertEqual(contains(4), 0)
        self.env.assertEqual(eq(9), 0)

    def test_47_unservable_values_match_a_scan(self):
        # A value no index lookup answers exactly (a date, an integer past 2^53)
        # sends the scan op to a label scan, and the planner keeps a filter for
        # it only when it can see the value coming, not when a constant folds to
        # one. The scan must check the predicate itself, or it returns every
        # node of the label (#2958).
        queries = [
            "MATCH (n:U) WHERE n.v = date('2020-01-01') RETURN n.k ORDER BY n.k",
            "MATCH (n:U {v: date('2020-01-01')}) RETURN n.k ORDER BY n.k",
            "MATCH (n:U) WHERE n.v > date('2019-01-01') RETURN n.k ORDER BY n.k",
            "MATCH (n:U) WHERE n.v IN [date('2020-01-01'), 5] RETURN n.k ORDER BY n.k",
            "MATCH (n:U) WHERE n.v = 4503599627370495 + 4503599627370495 + 3 RETURN n.k ORDER BY n.k",
            "MATCH (n:U) WHERE n.v > 4503599627370495 * 2 RETURN n.k ORDER BY n.k",
        ]
        edge_queries = [
            "MATCH ()-[n:UR]->() WHERE n.v = date('2020-01-01') RETURN n.k ORDER BY n.k",
            "MATCH ()-[n:UR {v: date('2020-01-01')}]->() RETURN n.k ORDER BY n.k",
            "MATCH ()-[n:UR]->() WHERE n.v > date('2019-01-01') RETURN n.k ORDER BY n.k",
            "MATCH ()-[n:UR]->() WHERE n.v IN [date('2020-01-01'), 5] RETURN n.k ORDER BY n.k",
            "MATCH ()-[n:UR]->() WHERE n.v = 4503599627370495 + 4503599627370495 + 3 RETURN n.k ORDER BY n.k",
            "MATCH ()-[n:UR]->() WHERE n.v > 4503599627370495 * 2 RETURN n.k ORDER BY n.k",
        ]
        create = ("CREATE (:U {v: 5, k: 'int'}), (:U {v: date('2020-01-01'), k: 'date'}), "
                  "(:U {v: 9007199254740993, k: 'big'}), "
                  "()-[:UR {v: 5, k: 'int'}]->(), ()-[:UR {v: date('2020-01-01'), k: 'date'}]->(), "
                  "()-[:UR {v: 9007199254740993, k: 'big'}]->()")

        truth = self.db.select_graph('unservable_scan')
        truth.query(create)
        expected = [truth.query(q).result_set for q in queries + edge_queries]
        truth.delete()

        g = self.db.select_graph('unservable_index')
        g.create_node_range_index('U', 'v')
        g.create_edge_range_index('UR', 'v')
        wait_for_indices_to_sync(g)
        g.query(create)
        for q, want in zip(queries + edge_queries, expected):
            # The plan must be the index scan whose own fallback is under test: a plain label
            # or relationship scan would pass on result parity alone.
            plan = str(g.explain(q))
            self.env.assertContains("Index Scan", plan, message=f"{q}\n{plan}")
            self.env.assertEqual(g.query(q).result_set, want, message=f"{q}\n{plan}")
        g.delete()

    def test_46_declined_shapes_match_a_scan(self):
        # Shapes the native index declines: a union across two indexed
        # attributes, a conjunction holding a union across other attributes,
        # and a union with a member on an attribute that has no index. (A union
        # on one attribute with a range member is not one: the native index
        # serves `n.a = 1 OR n.a > 7`.) Where the plan is an index scan, the
        # planner has already dropped the filter it pushed down, so the scan op
        # falls back to the label and checks the predicate itself. It has to
        # keep exactly the rows a plain scan keeps, nodes and relationships
        # alike. Each shape is paired with the scan the plan must start from,
        # so the parity below is not between two plain scans.
        node_shapes = [
            ("MATCH (n:Q) WHERE n.a = 1 OR n.b = 1 RETURN n.a, n.b, n.c ORDER BY n.a, n.b, n.c",
             "Node By Index Scan"),
            ("MATCH (n:Q) WHERE n.a = 1 AND (n.b = 2 OR n.c = 3) RETURN n.a, n.b, n.c ORDER BY n.a, n.b, n.c",
             "Node By Index Scan"),
            ("MATCH (n:Q) WHERE n.a IN [1, 2] OR n.a >= 'x' RETURN n.a, n.b, n.c ORDER BY n.a, n.b, n.c",
             "Node By Index Scan"),
            ("MATCH (n:Q) WHERE n.a < 3 OR n.a = 'y' OR n.b = 5 RETURN n.a, n.b, n.c ORDER BY n.a, n.b, n.c",
             "Node By Index Scan"),
            ("MATCH (n:Q) WHERE n.a = 1 OR n.d = 4 RETURN n.a, n.b, n.c ORDER BY n.a, n.b, n.c",
             "Node By Label Scan"),
        ]
        node_queries = [q for q, _ in node_shapes]
        edge_queries = [q.replace("(n:Q)", "()-[n:QR]->()") for q in node_queries]
        # An edge pattern with an unindexed member has no relationship scan to
        # start from: it traverses out of every node.
        scans = [scan for _, scan in node_shapes] + [
            "Conditional Traverse" if "Label" in scan else scan.replace("Node", "Edge")
            for _, scan in node_shapes
        ]
        create = ("UNWIND range(0, 9) AS i "
                  "CREATE (x:Q {a: i, b: i % 3, c: i % 4, d: i % 5})"
                  "-[:QR {a: i, b: i % 3, c: i % 4, d: i % 5}]->(x) "
                  "WITH 1 AS one LIMIT 1 "
                  "CREATE (:Q {a: 'x', b: 2}), (:Q {a: 'y', c: 3}), (:Q {a: 1.0}), (:Q {b: 5}), "
                  "()-[:QR {a: 'x', b: 2}]->(), ()-[:QR {a: 'y', c: 3}]->(), ()-[:QR {a: 1.0}]->(), "
                  "()-[:QR {b: 5}]->()")

        truth = self.db.select_graph('declined_shapes_scan')
        truth.query(create)
        expected = [truth.query(q).result_set for q in node_queries + edge_queries]
        truth.delete()

        g = self.db.select_graph('declined_shapes_index')
        for attr in ['a', 'b', 'c']:
            g.create_node_range_index('Q', attr)
            g.create_edge_range_index('QR', attr)
        wait_for_indices_to_sync(g)
        g.query(create)
        for q, want, scan in zip(node_queries + edge_queries, expected, scans):
            plan = str(g.explain(q))
            self.env.assertContains(scan, plan, message=f"{q}\n{plan}")
            self.env.assertEqual(g.query(q).result_set, want, message=f"{q}\n{plan}")
        g.delete()

    def test_47b_or_of_array_probes_on_a_scalar_raises_like_a_scan(self):
        # `x IN n.prop` on a scalar property is a List type error under a plain
        # scan. A union of such probes is declined by the native index, and the
        # scan it falls back to must not turn the error into a row: the filter
        # the planner pushed down has to stay to raise it. Nodes and
        # relationships alike.
        create = "CREATE (:AP {a: 3})-[:APR {a: 3}]->(:AP)"
        queries = [
            "MATCH (n:AP) WHERE 1 IN n.a OR 2 IN n.a RETURN n.a",
            "MATCH ()-[r:APR]->() WHERE 1 IN r.a OR 2 IN r.a RETURN r.a",
            "MATCH (n:AP) WHERE 1 IN (n.a + 0) OR 2 IN (n.a + 0) RETURN n.a",
            "MATCH ()-[r:APR]->() WHERE 1 IN (r.a + 0) OR 2 IN (r.a + 0) RETURN r.a",
        ]

        def outcome(g, q):
            try:
                return g.query(q).result_set
            except redis.ResponseError as e:
                return str(e)

        truth = self.db.select_graph('array_probe_scan')
        truth.query(create)
        expected = [outcome(truth, q) for q in queries]
        truth.delete()
        for want in expected:
            self.env.assertContains("Type mismatch", want)

        g = self.db.select_graph('array_probe_index')
        g.create_node_range_index('AP', 'a')
        g.create_edge_range_index('APR', 'a')
        wait_for_indices_to_sync(g)
        g.query(create)
        # A probe of the bare property pushes down to the index scan, which stays under the
        # retained Filter that raises the error. A probe of an expression that merely contains
        # the property (`n.a + 0`) is not the indexed value, so the planner no longer pushes it:
        # the label scan under the same Filter raises it.
        scans = ["Node By Index Scan", "Edge By Index Scan", "Node By Label Scan", "Conditional Traverse"]
        for q, want, scan in zip(queries, expected, scans):
            plan = str(g.explain(q))
            self.env.assertContains(scan, plan, message=f"{q}\n{plan}")
            self.env.assertContains("Filter", plan, message=f"{q}\n{plan}")
            self.env.assertEqual(outcome(g, q), want, message=q)
        g.delete()

    def test_48_range_index_beside_fulltext_index(self):
        # A range index on an attribute that already has a fulltext index
        # must be queried through its own (range) field, not the fulltext
        # one that was registered first.
        g = self.db.select_graph("range_beside_fulltext")
        try:
            g.query("CREATE (:L {s:'foo', v:1}), (:L {s:'bar', v:2}), (:L {s:'dog', v:3})")
            create_node_fulltext_index(g, 'L', 's', 'v', sync=True)
            create_node_range_index(g, 'L', 's', 'v', sync=True)
            for q, expected in [
                    ("MATCH (n:L) WHERE n.s = 'foo' RETURN n.s", [['foo']]),
                    ("MATCH (n:L) WHERE n.s > 'c' RETURN n.s", [['dog'], ['foo']]),
                    ("MATCH (n:L {s:'bar'}) RETURN n.s", [['bar']]),
                    ("MATCH (n:L) WHERE n.s IN ['foo', 'dog'] RETURN n.s", [['dog'], ['foo']]),
                    ("MATCH (n:L) WHERE n.v = 2 RETURN n.s", [['bar']]),
                    ("MATCH (n:L) WHERE n.v >= 2 RETURN n.s", [['bar'], ['dog']])]:
                self.env.assertContains('Node By Index Scan', str(g.explain(q)))
                self.env.assertEqual(sorted(g.query(q).result_set), expected, message=q)
            # The fulltext index still answers fulltext queries.
            res = g.query("CALL db.idx.fulltext.queryNodes('L', 'foo') YIELD node RETURN node.s")
            self.env.assertEqual(res.result_set, [['foo']])
        finally:
            g.delete()

    def test_51_in_param_list_has_no_filter_above_the_scan(self):
        # `n.k IN $list` is answered by the index, or by the scan's own check when the index
        # declines a member. A `Filter` above it re-reads the whole list for every row the index
        # returns: 40k keys took seconds instead of milliseconds.
        g = self.db.select_graph("in_param_no_filter")
        try:
            g.query("UNWIND range(0, 99) AS i CREATE (:F {k: 'key' + toString(i), n: i})")
            g.query("CREATE (:F {n: 1000, d: date('2020-01-01')}), (:F {n: 2000, d: 9007199254740993})")
            create_node_range_index(g, 'F', 'k', 'n', 'd', sync=True)

            q = "MATCH (n:F) WHERE n.k IN $ls RETURN count(n)"
            plan = str(g.explain(q, {'ls': ['key1']}))
            self.env.assertContains('Node By Index Scan', plan)
            self.env.assertNotContains('Filter', plan)

            # Served by the index, and by the scan when the index declines the list: every
            # answer must be the one an unindexed scan gives.
            for ls in (['key1', 'key2', 'key1'], ['nope'], [], ['key3', None],
                       [None], ['key4', 7], ['key5', 1.5], ['key6', ['x']]):
                got = g.query("MATCH (n:F) WHERE n.k IN $ls RETURN n.k ORDER BY n.k", {'ls': ls})
                want = g.query("MATCH (n:F) WHERE (n.k + '') IN $ls RETURN n.k ORDER BY n.k", {'ls': ls})
                self.env.assertEqual(got.result_set, want.result_set, message=str(ls))

            for attr, ls in (('n', [1, 2.0, 1000]), ('n', [9007199254740993, 3]),
                             ('n', [3, 4, 3]), ('n', [1.0]), ('n', [None, 5])):
                got = g.query(f"MATCH (n:F) WHERE n.{attr} IN $ls RETURN n.{attr} ORDER BY n.{attr}", {'ls': ls})
                want = g.query(f"MATCH (n:F) WHERE (n.{attr} + 0) IN $ls RETURN n.{attr} ORDER BY n.{attr}", {'ls': ls})
                self.env.assertEqual(got.result_set, want.result_set, message=str(ls))

            # An int past 2^53 takes the scan's own check. (A parameter cannot hold a date or a
            # point: `evaluate_param` rejects function calls, so the index only ever sees
            # scalars, lists and maps here.)
            res = g.query("MATCH (n:F) WHERE n.d IN $ls RETURN n.n ORDER BY n.n",
                          {'ls': [9007199254740993]})
            self.env.assertEqual(res.result_set, [[2000]])
            res = g.query("MATCH (n:F) WHERE n.n IN $ls RETURN n.n ORDER BY n.n",
                          {'ls': [{'a': 1}, [1], 3]})
            self.env.assertEqual(res.result_set, [[3]])

            # `true`/`false` share a key with 1/0 in the index; neither kind may answer the other.
            g.query("CREATE (:B {v: 1}), (:B {v: 0}), (:B {v: true}), (:B {v: false}), (:B {v: 2})")
            create_node_range_index(g, 'B', 'v', sync=True)
            for ls in ([True], [False], [1], [0], [True, 2], [1, False], [0.0], [1.0], [True, 1]):
                got = g.query("MATCH (n:B) WHERE n.v IN $ls RETURN n.v, toString(n.v) ORDER BY n.v", {'ls': ls})
                want = g.query("MATCH (n:B) WHERE coalesce(n.v) IN $ls RETURN n.v, toString(n.v) ORDER BY n.v", {'ls': ls})
                self.env.assertEqual(got.result_set, want.result_set, message=str(ls))
                lit = "[" + ",".join(str(x).lower() for x in ls) + "]"
                got = g.query(f"MATCH (n:B) WHERE n.v IN {lit} RETURN n.v, toString(n.v) ORDER BY n.v")
                self.env.assertEqual(got.result_set, want.result_set, message=lit)

            res = g.query("MATCH (n:B) WHERE n.v IN $ls RETURN toString(n.v) ORDER BY n.v", {'ls': [True]})
            self.env.assertEqual(res.result_set, [['true']])
            res = g.query("MATCH (n:B) WHERE n.v IN $ls RETURN toString(n.v) ORDER BY n.v", {'ls': [1]})
            self.env.assertEqual(res.result_set, [['1']])

            # A write staged earlier in the query moves a node out of the list; the index still
            # holds its old key, so the scan has to read the new value (the same for `=` and a
            # literal list, which never had a Filter).
            for pred in ("n.v IN $ls", "n.v IN [1, 2]", "n.v = 1"):
                g.query("MATCH (n:S) DELETE n")
                g.query("CREATE (:S {v: 1})")
                if pred == "n.v IN $ls":
                    create_node_range_index(g, 'S', 'v', sync=True)
                q = f"UNWIND range(1, 1100) AS i MATCH (n:S) WHERE {{}} SET n.v = 3 RETURN count(*)"
                g.query("MATCH (n:S) SET n.v = 1")
                got = g.query(q.format(pred), {'ls': [1, 2]})
                g.query("MATCH (n:S) SET n.v = 1")
                want = g.query(q.format(pred.replace("n.v", "coalesce(n.v)")), {'ls': [1, 2]})
                self.env.assertEqual(got.result_set, want.result_set, message=pred)

            # i64::MIN shares an f64 key with its neighbours, so the index cannot answer it.
            lo = -9223372036854775808
            g.query(f"CREATE (:F {{n: {lo}}}), (:F {{n: {lo + 1}}})")
            for ls in ([lo], [lo + 1], [lo, 3]):
                got = g.query("MATCH (n:F) WHERE n.n IN $ls RETURN n.n ORDER BY n.n", {'ls': ls})
                want = g.query("MATCH (n:F) WHERE (n.n + 0) IN $ls RETURN n.n ORDER BY n.n", {'ls': ls})
                self.env.assertEqual(got.result_set, want.result_set, message=str(ls))
            self.env.assertEqual(
                g.query(f"MATCH (n:F) WHERE n.n IN [{lo}] RETURN n.n").result_set, [[lo]])
        finally:
            g.delete()
