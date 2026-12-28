import re
from common import *
from index_utils import *

GRAPH_ID = "merge_1"

# The queries test01, test03, test05, test07 and test11 check. Later tests run them
# to build their starting graph, which also checks what these queries store.
MERGE_CRITIC = """MERGE (robert:Critic)"""
MERGE_CHARLIE = """MERGE (charlie { name: 'Charlie Sheen', age: 10 })"""
MERGE_MICHAEL = """MERGE (michael:Person { name: 'Michael Douglas' })"""
MERGE_ACTED_IN = """MERGE (charlie:ACTOR)-[r:ACTED_IN]->(wallStreet:MOVIE)"""
MERGE_FRANKLIN = """MERGE (franklin:ACTOR { name: 'Franklin Cover' })-[r:ACTED_IN {rate:5.7}]->(almostHeroes:MOVIE) SET r.date=1998, r.rate=5.8"""

class testGraphMergeFlow():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        # create the graph: GRAPH.DELETE and GRAPH.EXPLAIN fail on a missing key
        cls.graph.query("RETURN 1")

    # Replace the graph with what `queries` create, so that a test does not need the
    # tests before it. Do not create an entity that a later test expects to create.
    def start_with(self, *queries):
        self.graph.delete()
        for query in queries:
            self.graph.query(query)

    # Create a single node without any labels or properties.
    def test01_single_node_with_label(self):
        query = """MERGE (robert:Critic)"""
        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 1
        assert result.properties_set == 0

    # Retry to create an existing entity.
    def test02_existing_single_node_with_label(self):
        self.start_with(MERGE_CRITIC)

        query = """MERGE (robert:Critic)"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0

    # Create a single node with two properties and no labels.
    def test03_single_node_with_properties(self):
        # a node that must not match
        self.start_with(MERGE_CRITIC)

        query = """MERGE (charlie { name: 'Charlie Sheen', age: 10 })"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 1
        assert result.properties_set == 2

    # Retry to create an existing entity.
    def test04_existing_single_node_with_properties(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE)

        query = """MERGE (charlie { name: 'Charlie Sheen', age: 10 })"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0

    # Create a single node with both label and property.
    def test05_single_node_both_label_and_property(self):
        # nodes that must not match
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE)

        query = """MERGE (michael:Person { name: 'Michael Douglas' })"""
        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 1
        assert result.properties_set == 1

    # Retry to create an existing entity.
    def test06_existing_single_node_both_label_and_property(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL)

        query = """MERGE (michael:Person { name: 'Michael Douglas' })"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0

    # Create a single edge and additional two nodes.
    def test07_merge_on_relationship(self):
        query = """MERGE (charlie:ACTOR)-[r:ACTED_IN]->(wallStreet:MOVIE)"""
        result = self.graph.query(query)
        assert result.labels_added == 2
        assert result.nodes_created == 2
        assert result.properties_set == 0
        assert result.relationships_created == 1

    # Retry to create a single edge and additional two nodes.
    def test08_existing_merge_on_relationship(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL, MERGE_ACTED_IN)

        query = """MERGE (charlie:ACTOR)-[r:ACTED_IN]->(wallStreet:MOVIE)"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0
        assert result.relationships_created == 0

    # Update existing entity
    def test09_update_existing_node(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL, MERGE_ACTED_IN)

        query = """MERGE (charlie { name: 'Charlie Sheen' }) SET charlie.age = 11, charlie.lastname='Sheen' """
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 2
        assert result.relationships_created == 0

        query = """MATCH (charlie { name: 'Charlie Sheen' }) RETURN charlie.age, charlie.name, charlie.lastname"""
        actual_result = self.graph.query(query)
        expected_result = [[11, 'Charlie Sheen', 'Sheen']]
        assert actual_result.result_set == expected_result

    # Update new entity
    def test10_update_new_node(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL, MERGE_ACTED_IN)

        query = """MERGE (tamara:ACTOR { name: 'tamara tunie' }) SET tamara.age = 59, tamara.name = 'Tamara Tunie' """
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 1
        assert result.properties_set == 2
        assert result.relationships_created == 0

        query = """MATCH (tamara:ACTOR { name: 'Tamara Tunie' }) RETURN tamara.name, tamara.age"""
        actual_result = self.graph.query(query)
        expected_result = [['Tamara Tunie', 59]]
        assert actual_result.result_set == expected_result

    # Create a single edge and additional two nodes.
    def test11_update_new_relationship(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL, MERGE_ACTED_IN)

        query = """MERGE (franklin:ACTOR { name: 'Franklin Cover' })-[r:ACTED_IN {rate:5.7}]->(almostHeroes:MOVIE) SET r.date=1998, r.rate=5.8"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 2
        assert result.properties_set == 3
        assert result.relationships_created == 1

    # Update existing relation
    def test12_update_existing_edge(self):
        self.start_with(MERGE_CRITIC, MERGE_CHARLIE, MERGE_MICHAEL, MERGE_ACTED_IN, MERGE_FRANKLIN)

        query = """MERGE (franklin:ACTOR { name: 'Franklin Cover' })-[r:ACTED_IN {rate:5.8, date:1998}]->(almostHeroes:MOVIE) SET r.date=1998, r.rate=5.9"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 1
        assert result.properties_removed == 1
        assert result.relationships_created == 0

        query = """MATCH (franklin:ACTOR { name: 'Franklin Cover' })-[r:ACTED_IN {rate:5.9, date:1998}]->(almostHeroes:MOVIE) RETURN franklin.name, franklin.age, r.rate, r.date"""
        actual_result = self.graph.query(query)
        expected_result = [['Franklin Cover', None, 5.9, 1998]]
        assert actual_result.result_set == expected_result

    # Update multiple nodes
    def test13_update_multiple_nodes(self):
        query = """CREATE (:person {age:31}),(:person {age:31}),(:person {age:31}),(:person {age:31})"""
        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 4
        assert result.properties_set == 4

        query = """MERGE (p:person {age:31}) SET p.newprop=100"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 4

        query = """MATCH (p:person) RETURN p.age, p.newprop"""
        actual_result = self.graph.query(query)
        expected_result = [[31, 100],
                           [31, 100],
                           [31, 100],
                           [31, 100]]
        assert actual_result.result_set == expected_result

    # Update multiple nodes
    def test14_merge_unbounded_pattern(self):
        # four persons that already match the pattern's first node
        self.start_with("UNWIND range(1, 4) AS i CREATE (:person {age: 31})")

        query = """MERGE (p:person {age:31})-[:owns]->(d:dog {name:'max'})"""
        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 2
        assert result.properties_set == 2
        assert result.relationships_created == 1

        # Although person with age 31 and dog with the name max exists,
        # specified pattern doesn't exists, as a result the entire pattern
        # will be created, if we were to support MATCH MERGE 'p' and 'd'
        # would probably be defined in the MATCH clause, as a result they're
        # bounded and won't be duplicated.
        query = """MERGE (p:person {age:31})-[:owns]->(d:dog {name:'max'})-[:eats]->(f:food {name:'Royal Canin'})"""
        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 3
        assert result.properties_set == 3
        assert result.relationships_created == 2

    # Add node that matches pre-existing index
    def test15_merge_indexed_entity(self):
        # persons that exist before the index does
        self.start_with("UNWIND range(1, 6) AS i CREATE (:person {age: 31})")

        # Create index
        create_node_range_index(self.graph, 'person', 'age', sync=True)

        count_query = """MATCH (p:person) WHERE p.age > 0 RETURN COUNT(p)"""
        result = self.graph.query(count_query)
        original_count = result.result_set[0][0]
        assert original_count == 6

        # Add one new person
        merge_query = """MERGE (p:person {age:40})"""
        result = self.graph.query(merge_query)
        assert result.nodes_created == 1
        assert result.properties_set == 1
        # Verify that one indexed node has been added
        result = self.graph.query(count_query)
        updated_count = result.result_set[0][0]
        assert updated_count == original_count+1

        # Perform another merge that does not create an entity
        result = self.graph.query(merge_query)
        assert result.nodes_created == 0

        # Verify that indexed node count is unchanged
        result = self.graph.query(count_query)
        updated_count = result.result_set[0][0]
        assert updated_count == original_count+1

    # Update nodes based on non-constant inlined properties
    def test16_merge_dynamic_properties(self):
        # nodes whose name must not match
        self.start_with(MERGE_CHARLIE, MERGE_MICHAEL)

        # Create and verify a new node
        query = """MERGE (q:dyn {name: toUpper('abcde')}) RETURN q.name"""
        expected = [['ABCDE']]

        result = self.graph.query(query)
        assert result.labels_added == 1
        assert result.nodes_created == 1
        assert result.properties_set == 1

        assert result.result_set == expected

        # Repeat the query and verify that no changes were introduced
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0

        # Verify that MATCH...MERGE on the same entity does not introduce changes
        query = """MATCH (q {name: 'ABCDE'}) MERGE (r {name: q.name}) RETURN r.name"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

    def test17_complex_merge_queries(self):
        self.graph.delete()
        # Beginning with an empty graph
        # Create a new pattern
        query = """MERGE (a:Person {name: 'a'}) MERGE (b:Person {name: 'b'}) MERGE (a)-[e:FRIEND {val: 1}]->(b) RETURN a.name, e.val, b.name"""
        result = self.graph.query(query)
        expected = [['a', 1, 'b']]

        # Verify the results
        assert result.labels_added == 1
        assert result.nodes_created == 2
        assert result.relationships_created == 1
        assert result.properties_set == 3
        assert result.result_set == expected

        # Repeat the query and verify that no changes were introduced
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

        # Verify that these entities are accessed properly with MATCH...MERGE queries
        query = """MATCH (a:Person {name: 'a'}), (b:Person {name: 'b'}) MERGE (a)-[e:FRIEND {val: 1}]->(b) RETURN a.name, e.val, b.name"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

        # Verify that we can bind entities properly in variable-length traversals
        query = """MATCH (a)-[*]->(b) MERGE (a)-[e:FRIEND {val: 1}]->(b) RETURN a.name, e.val, b.name"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

        # Verify UNWIND...MERGE does not recreate existing entities
        query = """UNWIND ['a', 'b'] AS names MERGE (a:Person {name: names}) RETURN a.name"""
        expected = [['a'], ['b']]

        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

        # Merging entities from an UNWIND list
        query = """UNWIND ['a', 'b', 'c'] AS names MERGE (a:Person {name: names}) ON MATCH SET a.set_by = 'match' ON CREATE SET a.set_by = 'create' RETURN a.name, a.set_by ORDER BY a.name"""
        expected = [['a', 'match'],
                    ['b', 'match'],
                    ['c', 'create']]

        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 1
        assert result.properties_set == 4
        assert result.result_set == expected

        # Connect 'c' to both 'a' and 'b' via a Friend relation
        # One thing to note here is that both `c` and `x` are bounded, which means
        # our current merge distinct validation inspect the created edge only using its relationship, properties and bounded
        # nodes! as such the first created edge is different from the second one (due to changes in the destination node).
        query = """MATCH (c:Person {name: 'c'}) MATCH (x:Person) WHERE x.name in ['a', 'b'] WITH c, x MERGE(c)-[:FRIEND]->(x)"""
        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.properties_set == 0
        assert result.relationships_created == 2

        # Verify function calls in MERGE do not recreate existing entities
        query = """UNWIND ['A', 'B'] AS names MERGE (a:Person {name: toLower(names)}) RETURN a.name"""
        expected = [['a'], ['b']]

        result = self.graph.query(query)
        assert result.labels_added == 0
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0
        assert result.result_set == expected

        query = """MERGE (a:Person {name: 'a'}) ON MATCH SET a.set_by = 'match' ON CREATE SET a.set_by = 'create' MERGE (b:Clone {name: a.name + '_clone'}) ON MATCH SET b.set_by = 'match' ON CREATE SET b.set_by = 'create' RETURN a.name, a.set_by, b.name, b.set_by"""
        result = self.graph.query(query)
        expected = [['a', 'match', 'a_clone', 'create']]

        # Verify the results
        assert result.labels_added == 1
        assert result.nodes_created == 1
        assert result.properties_set == 2
        assert result.result_set == expected

    def test18_merge_unique_creations(self):
        # Create a new pattern with non-unique entities.
        query = """UNWIND ['newprop1', 'newprop2'] AS x MERGE ({v:x})-[:e]->(n {v:'newprop1'})"""
        result = self.graph.query(query)

        # Verify that every entity was created in both executions.
        assert result.nodes_created == 4
        assert result.relationships_created == 2
        assert result.properties_set == 4

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0

    def test19_merge_dependency(self):
        self.graph.delete()

        # Starting with an empty graph.
        # Create 2 nodes and connect them to one another.
        query = """MERGE (a:Person {name: 'a'}) MERGE (b:Person {name: 'b'}) MERGE (a)-[:FRIEND]->(b) MERGE (b)-[:FRIEND]->(a)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 2
        assert result.properties_set == 2

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0

    def test20_merge_edge_dependency(self):
        self.graph.delete()

        # Starting with an empty graph.
        # Make sure the pattern ()-[]->()-[]->()-[]->() exists.
        query = """MERGE (a {v:1}) MERGE (b {v:2}) MERGE (a)-[:KNOWS]->(b) MERGE ()-[:KNOWS]->()-[:KNOWS]->()"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 5
        assert result.relationships_created == 3
        assert result.properties_set == 2

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0

    def test21_merge_scan(self):
        # Starting with an empty graph.
        # All node scan should see created nodes.
        self.graph.delete()
        query = """MERGE (a {v:1}) WITH a MATCH (n) MERGE (n)-[:KNOWS]->(m)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 1
        assert result.properties_set == 1

        # Starting with an empty graph.
        # Label scan should see created nodes.
        self.graph.delete()
        query = """MERGE (a:L {v:1}) WITH a MATCH (n:L) MERGE (n)-[:KNOWS]->(m)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 1
        assert result.properties_set == 1

    def test22_merge_label_scan(self):
        # Starting with an empty graph.
        # Make sure the pattern ()-[]->()-[]->()-[]->() exists.
        self.graph.delete()
        query = """MERGE (a {v:1}) MERGE (b {v:2}) MERGE (a)-[:KNOWS]->(b) WITH a AS c, b AS d MATCH (c)-[:KNOWS]->(d) MERGE (c)-[:LIKES]->(d)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 2
        assert result.properties_set == 2

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0

    def test23_merge_var_traverse(self):
        # Starting with an empty graph.
        # Make sure the pattern ()-[]->()-[]->()-[]->() exists.
        self.graph.delete()
        query = """MERGE (a {v:1}) MERGE (b {v:2}) MERGE (a)-[:KNOWS]->(b) WITH a AS c, b AS d MATCH (c)-[:KNOWS*]->(d) MERGE (c)-[:LIKES]->(d)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 2
        assert result.properties_set == 2

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.relationships_created == 0
        assert result.properties_set == 0

    def test24_merge_merge_delete(self):
        # Merge followed by an additional merge and ending with a deletion
        # which doesn't have any data to operate on,
        # this used to trigger force lock release, as the delete didn't tried to acquire/release the lock
        self.graph.delete()
        query = """MERGE (user:User {name:'Sceat'}) WITH user UNWIND [1,2,3] AS sessionHash MERGE (user)-[:HAS_SESSION]->(newSession:Session {hash:sessionHash}) WITH DISTINCT user, collect(newSession.hash) as newSessionHash MATCH (user)-->(s:Session) WHERE NOT s.hash IN newSessionHash DELETE s"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 4
        assert result.properties_set == 4
        assert result.relationships_created == 3

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified.
        assert result.nodes_created == 0
        assert result.properties_set == 0
        assert result.relationships_created == 0

    def test25_merge_with_where(self):
        # Index the "L:prop) combination so that the MERGE tree will not have a filter op.
        create_node_range_index(self.graph, 'L', 'prop', sync=True)

        query = """MERGE (n:L {prop:1}) WITH n WHERE n.prop < 1 RETURN n.prop"""
        result = self.graph.query(query)
        plan = str(self.graph.explain(query))

        # Verify that the Filter op follows a Project op.
        assert re.search('Project\s+Filter', plan)

        # Verify that there is no Filter op after the Merge op.
        assert not re.search('Merge\s+Filter', plan)

        # Verify that the entity was created and no results were returned.
        assert result.nodes_created == 1
        assert result.properties_set == 1

        # Repeat the query.
        result = self.graph.query(query)

        # Verify that no data was modified and no results were returned.
        assert result.nodes_created == 0
        assert result.properties_set == 0

    def test26_merge_set_invalid_property(self):
        self.graph.delete()
        try:
            query = """MATCH p=() MERGE () ON MATCH SET p.prop4 = 5"""
            self.graph.query(query)
            assert(False)
        except redis.ResponseError as e:
            assert "Type mismatch" in str(e)
            assert "Path" in str(e)

    def test27_merge_create_invalid_entity(self):
        # Starting with an empty graph.
        self.graph.delete()
        try:
            # Try to create a node with an invalid NULL property.
            query = """MERGE (n {v: NULL})"""
            self.graph.query(query)
            assert(False)
        except redis.ResponseError as e:
            # Expecting an error.
            assert "Cannot merge node using null property value" in str(e)
            pass

        # Verify that no entities were created.
        query = """MATCH (a) RETURN a"""
        result = self.graph.query(query)
        assert result.result_set == []

        try:
            # Try to merge a node with a self-referential property.
            query = """MERGE (a:L {v: a.v})"""
            self.graph.query(query)
            assert(False)
        except redis.ResponseError as e:
            # Expecting an error.
            assert "'a' not defined" in str(e)

    def test28_merge_reset_label_scan(self):
        # Starting with an empty graph.
        # Create 2 nodes and connect them to one another.
        self.graph.delete()
        query = """MERGE (a:Person {name: 'a'}) MERGE (b:Person {name: 'b'}) MERGE (a)-[:FRIEND]->(b)"""
        result = self.graph.query(query)

        # Verify that every entity was created.
        assert result.nodes_created == 2
        assert result.relationships_created == 1
        assert result.properties_set == 2

        # Issue a query that forces a Cartesian Product to reset a Node by Label Scan
        # after a Merge operation has freed that scan once.
        query = """MERGE (a:Person {name: 'a'})-[:FRIEND]->() WITH NULL AS a MATCH (n1:Person), (n2:Person) MERGE (:NEW)"""
        result = self.graph.query(query)
        assert result.nodes_created == 1

    def test29_merge_resue(self):
        query = """
        CREATE (m:L1 {v: 'abc'})
        CREATE (u:L2 {v: 'x'})
        CREATE (n:L2 {v: 'y'})
        CREATE (:L2 {v: 'y'})
        CREATE (u)-[:R]->(m), (u)-[:R]->(m)
        CREATE (n)-[:R]->(m), (n)-[:R]->(m)"""
        self.graph.query(query)

        query = """
        MERGE (m:L1 {v: 'abc'})
        SET m.v = 'abcd'
        WITH m
        MATCH (u:L2 {v: 'x'})
        MATCH (n:L2 {v: 'y'})
        MERGE (u)-[:R]->(m)<-[:R]-(n)
        RETURN m.v, u.v, n.v"""

        res = self.graph.query(query)
        assert res.nodes_created == 0
        assert res.relationships_created == 2
        assert res.result_set == [['abcd', 'x', 'y'],['abcd', 'x', 'y']]

    def test30_record_clone_under_merge(self):
        # the following operations
        # 1. node label scan
        # 2. all node scan
        # 3. node by id seek
        # hold the child record clone and enrich it before returning to parent
        # if the parent is eager then these operation delete the child record
        # this can lead to free values that is used in other operation
        # this tests check that this operations using deep clone

        # Create data
        self.graph.query("""CREATE (:A {name:"A"}), (:B {id:"B"}), (:B {id:"B"})""")

        expected = {"name": "A", "id": "C"}
        
        # node label scan under merge
        query = """UNWIND [{name: "A", id: "C"}] AS x
                   MATCH (i:A {name:x.name})
                   WITH *
                   MATCH (m:B {id:"B"})
                   MERGE (m)-[:R]->(i)
                   RETURN x"""
        res = self.graph.query(query)
        assert res.result_set[0][0] == expected

        # all node scan under merge
        query = """UNWIND [{name: "A", id: "C"}] AS x
                   MATCH (i:A {name:x.name})
                   WITH *
                   MATCH (m)
                   MERGE (m)-[:R]->(i)
                   RETURN x"""
        res = self.graph.query(query)
        assert res.result_set[0][0] == expected

        # node by id seek under merge
        query = """UNWIND [{name: "A", id: "C"}] AS x
                   MATCH (i:A {name:x.name})
                   WITH *
                   MATCH (m)
                   WHERE id(m) > 0
                   MERGE (m)-[:R]->(i)
                   RETURN x"""
        res = self.graph.query(query)
        assert res.result_set[0][0] == expected

    def test31_alias_multiple_definition(self):
        # Redefinition of an alias by depicting L2 as a label of a
        # should raise an exception
        query = """MERGE ()-[:R2]->(a:L1)-[:R1]->(a:L2) RETURN *"""
        try:
            self.graph.explain(query)
        except redis.ResponseError as e:
            # Expecting an error.
            assert("can't be redeclared in a MERGE clause" in str(e))

    def test31b_relationship_alias_redeclared(self):
        # a relationship variable repeated inside one MERGE pattern must be
        # rejected, not silently merged into a single edge
        for query in ["MERGE (a)-[r:R]->(b)-[r:R]->(c)",
                      "MERGE p=(a)-[r:R]->(b)-[r:R]->(c) RETURN p"]:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                assert "The bound variable 'r' can't be redeclared in a MERGE clause" in str(e)

    def test32_reset_op(self):
        # MERGE operation register a reset function validate that it works as expected
        res = self.graph.query("CREATE (a:A), (b:B)")
        assert res.nodes_created == 2

        res = self.graph.query("MATCH (a:A), (b:B) SET a:X MERGE (c:C) MERGE (d:D)")
        assert res.nodes_created == 2
    
    def test33_merge_create_reserve_id(self):
        # MERGE and CREATE node id reservation should be done only if new node is created
        # ensure that only 21 nodes are created
        res = self.graph.query("UNWIND range(0, 10) AS i CREATE (:A {id: i}) MERGE (:B {id: i % 10})")
        assert res.nodes_created == 21

        # ensure that only 11 nodes are created and no crash
        res = self.graph.query("UNWIND range(0, 10) AS i CREATE (:A {id: i}) MERGE (:B {id: i % 10})")
        assert res.nodes_created == 11

    def test34_merge_handle_duplicates(self):
        # duplicates scheduled for creation should be matched
        # consider the following:
        # UNWIND [{a:1, b:1}, {a:1, b:2}] AS x
        # MERGE (n {v:x.a})
        # ON CREATE SET n.created = true
        # ON MATCH  SET n.matched = true
        #
        # given an empty graph the first record {a:1, b:1} will create the node
        # the second record {a:1, b:2} will be detected as a duplicate
        # MERGE need to match the second record applying the ON MATCH directive
        # on it and include it in its output

        self.graph.delete()
        q = """UNWIND [{a:1, b:1}, {a:1, b:2}, {a:1, b:3}] AS x
               MERGE (n {v:x.a})
               ON CREATE SET n.created = true
               ON MATCH  SET n.matched = true
               RETURN n.v, n.created, n.matched"""

        res = self.graph.query(q).result_set
        assert len(res) == 3
        for row in res:
            assert row[0] == 1
            assert row[1] == True
            assert row[2] == True

    def test35_inquery_rel_intro(self):
        # make sure relationship types introduced within a query
        # are visible to the merge clause once it is done commiting

        # in this query B is firstly created
        # then on the second time MERGE ()-[:B]->()
        # is called, the pattern is considered duplicated and as such
        # need to be matched

        # start with an empty graph
        self.graph.delete()

        q = """MERGE ()-[:A]->()
               WITH * MATCH (x)
               MERGE ()-[:B]->()
               ON MATCH SET x = {}
               RETURN count(1)"""

        res = self.graph.query(q).result_set[0][0]
        assert res == 2

        # clear the graph
        self.graph.delete()

        # this time the second merge pattern will use ExpandInto
        q = """MERGE (a)-[:A]->(b)
               WITH * MATCH (x)
               MERGE (a)-[:B]->(b)
               ON MATCH SET x = {}
               RETURN count(1)"""

        res = self.graph.query(q).result_set[0][0]
        assert res == 2

    def test36_reset_index(self):
        self.graph.delete()

        self.graph.query("CREATE INDEX FOR (n:N) ON(n.v)")

        res = self.graph.query("""UNWIND range(1, 10) AS x
                            MERGE (cv:N {v: toString(x % 2)})
                            ON CREATE SET
                              cv.x = x""")
        assert res.nodes_created == 2

    def test37_updated_schema_awareness(self):
        """
        the merge clause must be aware of schema changes it performs
        this test invokes merge twice, the first invocations is going to trigger
        a merge-create while the second is going to avoid a duplicate and trigger
        a merge-match
        the merge ON MATCH SET directive must be able to locate duplicated entities
        which were just created by the merge but are now treated as matches
        """

        # start with a clean graph
        self.graph.delete()

        # introduce a single node
        q = "CREATE ()"
        self.graph.query(q)

        # merge the same edge twice
        # on the first encounter merge would create the edge
        # on the second encounter merge would avoid duplication by postpone matching
        # merge must be able to match its owned created entities
        q = """
        UNWIND $relationships AS relData
        MATCH (src), (dest)
        WITH relData, src, dest
        MERGE (src)-[rel:R]->(dest)
        ON CREATE SET rel.created = true
        ON MATCH SET rel.matched = true
        RETURN rel
        """

        params = {'relationships': [1, 2]}
        res = self.graph.query(q, params).result_set
        assert len(res) == 2
        assert res[0][0] == res[1][0]

        edge = res[0][0]
        assert edge.properties['created'] == True
        assert edge.properties['matched'] == True

        # run a similar query only this time the merge pattern matching operation
        # is going to be 'ConditionalTraverse' instead of 'ExpandInto'

        # start with a clean graph
        self.graph.delete()

        # introduce a single node
        q = "CREATE ()"
        self.graph.query(q)

        q = """
        UNWIND $relationships AS relData
        MATCH (src)
        WITH relData, src
        MERGE (src)-[rel:R]->()
        ON CREATE SET rel.created = true
        ON MATCH SET rel.matched = true
        RETURN rel
        """

        params = {'relationships': [1, 2]}
        res = self.graph.query(q, params).result_set
        assert len(res) == 2
        assert res[0][0] == res[1][0]

        edge = res[0][0]
        assert edge.properties['created'] == True
        assert edge.properties['matched'] == True

    def test38_merge_referencing_deleted_entity(self):
        """
        a MERGE pattern that references an entity deleted earlier in the same
        query must not resurrect it: no relationship may be attached to a
        deleted node, and ON CREATE SET must not write through a deleted edge
        """

        # MERGE against a deleted node used to silently create a relationship
        # anchored on it, and whether it did depended on unrelated trailing
        # clauses, so two equivalent queries disagreed
        # https://github.com/FalkorDB/FalkorDB/issues/651
        queries = ["CREATE (x) DELETE x MERGE (x)-[:n0]->(x) CREATE ()",
                   """CREATE (x) DELETE x
                      MERGE (x)-[:n0]->(x)
                      CREATE (y) DELETE y
                      CREATE ()"""]

        for q in queries:
            # start with a clean graph
            self.graph.delete()

            try:
                self.graph.query(q)
                assert False
            except redis.ResponseError as e:
                # Expecting an error.
                assert "endpoint was not found" in str(e)

            # no relationship may have been created either way
            actual = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
            assert actual.result_set == [[0]]

        # ON CREATE SET must not write a property through a deleted edge, with
        # or without an intervening WITH *
        # https://github.com/FalkorDB/FalkorDB/issues/1030
        tail = """MERGE ()-[:C]->() ON CREATE SET x.n0 = 0
                  WITH *
                  MATCH ()-[{n0:0}]->()
                  RETURN COUNT(*) AS n"""

        queries = ["""CREATE ()-[x:A]->()-[y:B]->()
                      DELETE y
                      DELETE x
                   """ + tail,
                   """CREATE ()-[x:A]->()-[y:B]->()
                      DELETE y
                      WITH *
                      DELETE x
                   """ + tail]

        for q in queries:
            # start with a clean graph
            self.graph.delete()

            # no edge carries the property, the deleted edge must not be written
            assert self.graph.query(q).result_set == [[0]]

            # the MERGE itself must still have run - without this the count
            # above would also be satisfied by the pattern being skipped
            actual = self.graph.query("MATCH ()-[r:C]->() RETURN count(r)")
            assert actual.result_set == [[1]]

    def test39_equal_patterns_in_separate_merge_clauses(self):
        # The created-pattern cache was shared by every MERGE clause, so a
        # later clause with an equal pattern reused the earlier clause's
        # bindings: its own variable stayed unbound, or (in a UNION branch)
        # it aliased the other branch's node (#3038).
        g = self.db.select_graph("merge_equal_patterns")
        res = g.query("""MERGE (a:M {v: 1}) ON CREATE SET a.v = 2
                                  MERGE (b:M {v: 1})
                                  RETURN a.v, b.v""")
        assert res.result_set == [[2, 1]]
        assert res.nodes_created == 2

        g.delete()
        res = g.query("""MERGE (a:U {v: 1}) ON CREATE SET a.v = 2 RETURN a.v AS v
                                  UNION ALL
                                  MERGE (b:U {v: 1}) RETURN b.v AS v""")
        assert res.result_set == [[2], [1]]
        assert res.nodes_created == 2
        g.delete()

    def test41_merge_result_does_not_depend_on_batch_boundaries(self):
        # MERGE matched batch by batch and created in between, so a row in a
        # later batch saw an earlier batch's creation (after ON CREATE SET)
        # while a row of the same batch did not (#3039). Like C, every row is
        # now matched before anything is created.
        g = self.db.select_graph("merge_batch_boundaries")
        for last in [2, 1025, 3000]:
            res = g.query(f"""UNWIND range(1, {last}) AS x WITH x WHERE x = 1 OR x = {last}
                              MERGE (n:L {{v: CASE x WHEN 1 THEN 1 ELSE 2 END}})
                              ON CREATE SET n.v = 2""")
            assert res.nodes_created == 2
            g.delete()

        # duplicates across batches still resolve to one node per pattern
        res = g.query("""UNWIND range(1, 3000) AS x
                         MERGE (n:Q {v: x % 7}) ON CREATE SET n.c = x
                         RETURN count(*), count(DISTINCT n)""")
        assert res.result_set == [[3000, 7]]
        assert res.nodes_created == 7
        g.delete()

    def test42_merge_edge_of_detach_deleted_node(self):
        """
        DETACH DELETE defers a node's edges to commit, but a MERGE later in
        the same query must not match one of them: the endpoint is gone, so
        the MERGE has to create, and creating on a deleted node is an error
        https://github.com/FalkorDB/FalkorDB/issues/3452
        """

        queries = ["""MATCH (a:A), (b:B) DETACH DELETE a
                      MERGE (a)-[r:R]->(b) RETURN count(r)""",
                   """MATCH (a:A), (b:B) DETACH DELETE b
                      MERGE (a)-[r:R]->(b) RETURN count(r)""",
                   """MATCH (a:A), (b:B) DETACH DELETE a
                      MERGE (a)-[r:R]-(b) RETURN count(r)""",
                   """MATCH (a:A), (b:B) DETACH DELETE a
                      MERGE (a)-[:R]->(b)"""]

        con = self.env.getConnection()
        for q in queries:
            self.graph.query("MATCH (n) DETACH DELETE n")
            self.graph.query("CREATE (:A)-[:R]->(:B)")

            msg = assert_error_reply(self.env, con, "GRAPH.QUERY", GRAPH_ID, q)
            assert "endpoint was not found" in (msg or "")

            # the failed query left the graph as it was
            actual = self.graph.query("""MATCH (a:A)-[r:R]->(b:B)
                                         RETURN count(r)""")
            assert actual.result_set == [[1]]

    def test43_merge_sees_labels_set_earlier_in_the_query(self):
        # #3453: MERGE's node scan pairs the committed graph with this query's
        # pending label changes. Each node it should see must come back exactly
        # once, and a deleted one not at all.
        g = self.db.select_graph("merge_pending_labels")

        # A node given a label and then deleted is not a match: MERGE creates.
        g.query("CREATE (:A)")
        res = g.query("MATCH (n:A) SET n:B DELETE n MERGE (m:B) RETURN id(m) <> id(n)")
        assert res.result_set == [[True]]
        assert res.nodes_created == 1
        assert g.query("MATCH (n) RETURN labels(n)").result_set == [[["B"]]]

        # Re-setting a label the node already has does not match it twice.
        g.delete()
        g.query("CREATE (:A)")
        res = g.query("""MATCH (n:A) SET n:A
                         MERGE (m:A) ON MATCH SET m.hits = coalesce(m.hits, 0) + 1
                         RETURN m.hits""")
        assert res.result_set == [[1]]
        assert res.nodes_created == 0

        # A node whose pattern labels are split between committed (A) and
        # staged (B) matches.
        g.delete()
        g.query("CREATE (:A)")
        res = g.query("MATCH (n:A) SET n:B MERGE (m:A:B) RETURN id(m) = id(n)")
        assert res.result_set == [[True]]
        assert res.nodes_created == 0
        assert g.query("MATCH (n) RETURN count(n)").result_set == [[1]]

        # A label removed earlier in the query is not matched, even if another
        # pattern label was staged.
        g.delete()
        g.query("CREATE (:A)")
        res = g.query("MATCH (n:A) SET n:B REMOVE n:A MERGE (m:A:B) RETURN id(m) = id(n)")
        assert res.result_set == [[False]]
        assert res.nodes_created == 1

        # With an index on the pattern label, a node that gains a pattern label
        # is returned once, not by both the index scan and the pending
        # candidates.
        g.delete()
        create_node_range_index(g, "A", "v", sync=True)
        g.query("CREATE (:A {v: 1})")
        q = "MATCH (n:A) SET n:B MERGE (m:A:B {v: 1}) RETURN id(m) = id(n)"
        assert "Node By Index Scan" in str(g.explain(q))
        res = g.query(q)
        assert res.result_set == [[True]]
        assert res.nodes_created == 0

        # Re-setting labels a node already has leaves it on the indexed path:
        # one match per correlated row, not a candidate-by-row product.
        g.delete()
        create_node_range_index(g, "A", "v", sync=True)
        g.query("UNWIND range(1, 5) AS i CREATE (:A:B {v: i})")
        q = "MATCH (n:A:B) SET n:B MERGE (m:A:B {v: n.v}) RETURN count(*)"
        assert "Node By Index Scan" in str(g.explain(q))
        res = g.query(q)
        assert res.result_set == [[5]]
        assert res.nodes_created == 0
        g.delete()

    def test40_merge_path_over_bound_endpoints_keeps_every_match(self):
        # With every node bound and no named relationship, MERGE kept only the
        # first match. A path variable still tells parallel edges apart (#3040).
        # a run interrupted before its cleanup can leave the graph behind
        if "merge_path_all_bound" in self.db.list_graphs():
            self.db.select_graph("merge_path_all_bound").delete()
        g = self.db.select_graph("merge_path_all_bound")
        g.query("CREATE (a:A), (b:B), (a)-[:R {k: 1}]->(b), (a)-[:R {k: 2}]->(b)")
        res = g.query("""MATCH (a:A), (b:B) MERGE p = (a)-[:R]->(b)
                         RETURN [r IN relationships(p) | r.k][0] AS k ORDER BY k""")
        assert res.result_set == [[1], [2]]
        assert res.relationships_created == 0
        # without a path variable one row is still enough
        res = g.query("MATCH (a:A), (b:B) MERGE (a)-[:R]->(b) RETURN count(*)")
        assert res.result_set == [[1]]
        # a path without relationships cannot tell the matches apart either
        res = g.query("MATCH (a:A) MERGE p = (a) RETURN count(p)")
        assert res.result_set == [[1]]
        # a named relationship is part of the output, path or not
        res = g.query("MATCH (a:A), (b:B) MERGE p = (a)-[r:R]->(b) RETURN r.k ORDER BY r.k")
        assert res.result_set == [[1], [2]]
        g.delete()

    def test44_merge_after_aggregation_creates_every_row(self):
        # A MERGE after `UNWIND ... MERGE ... WITH count(*)` hashed a slot left
        # over from before the aggregation as if its node were already bound:
        # every row got the same hash, so the first row's node was reused for
        # all of them and `b2` was never created (#4072).
        graph_name = "merge_after_aggregation"
        # a run interrupted before its cleanup can leave the graph behind
        if graph_name in self.db.list_graphs():
            self.db.select_graph(graph_name).delete()
        g = self.db.select_graph(graph_name)

        queries = [
            # map rows
            """UNWIND [{id: 'a1'}] AS r0 MERGE (a:A {id: r0.id})
               WITH count(*) AS c0
               UNWIND [{id: 'b1'}, {id: 'b2'}] AS r1 MERGE (b:B {id: r1.id})
               RETURN b.id ORDER BY b.id""",
            # scalar rows
            """UNWIND ['a1'] AS r0 MERGE (a:A {id: r0})
               WITH count(*) AS c0
               UNWIND ['b1', 'b2'] AS r1 MERGE (b:B {id: r1})
               RETURN b.id ORDER BY b.id""",
        ]
        for q in queries:
            res = g.query(q)
            assert res.result_set == [['b1'], ['b2']]
            assert res.nodes_created == 3
            res = g.query("MATCH (b:B) RETURN b.id ORDER BY b.id")
            assert res.result_set == [['b1'], ['b2']]
            g.delete()

        # without RETURN
        res = g.query("""UNWIND ['a1'] AS r0 MERGE (a:A {id: r0})
                         WITH count(*) AS c0
                         UNWIND ['b1', 'b2'] AS r1 MERGE (b:B {id: r1})""")
        assert res.nodes_created == 3
        res = g.query("MATCH (b:B) RETURN b.id ORDER BY b.id")
        assert res.result_set == [['b1'], ['b2']]
        g.delete()
