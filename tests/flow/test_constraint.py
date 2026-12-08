import threading
from common import *
from index_utils import *
from constraint_utils import *

GRAPH_ID = "constraints"

class testConstraintNodes():
    def __init__(self):
        self.env, self.db = Env()
        self.con = self.env.getConnection()
        self.con.delete(GRAPH_ID)
        self.g = self.db.select_graph(GRAPH_ID)
        self.populate_graph()

    def populate_graph(self):
        g = self.g
        g.query("CREATE (:Engineer:Person {name: 'Mike', age: 10, height: 180, loc: point({latitude:1, longitude:2})})")
        g.query("CREATE (:Engineer:Person {name: 'Tim', age: 20, height: 190, loc: point({latitude:2, longitude:2})})")
        g.query("CREATE (:Person:Engineer {name: 'Rick', age: 30, height: 200, loc: point({latitude:3, longitude:2})})")
        g.query("CREATE (:Person:Engineer {name: 'Andrew', age: 36, height: 173, loc: point({latitude:4, longitude:2})})")
        g.query("MATCH (a{name: 'Andrew'}),({name:'Rick'}) CREATE (a)-[:Knows {since:1984}]->(b)")

    def test01_create_constraint(self):
        #-----------------------------------------------------------------------
        # create constraints
        #-----------------------------------------------------------------------

        # create mandatory node constraint over Person height
        create_mandatory_node_constraint(self.g, 'Person', 'height')

        # create unique node constraint over Person height
        result = create_unique_node_constraint(self.g, 'Person', 'height')
        self.env.assertEqual(result, "PENDING")

        # create unique node constraint over Person name and age
        create_unique_node_constraint(self.g, 'Person', 'name', 'age')

        # create unique node constraint over Person loc
        create_unique_node_constraint(self.g, 'Person', 'loc')

        # create mandatory edge constraint over
        create_mandatory_edge_constraint(self.g, 'Knows', 'since')

        # create unique edge constraint over
        create_unique_edge_constraint(self.g, 'Knows', 'since')

        # validate constrains
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 6)
        for c in constraints:
            self.env.assertTrue(c.status != 'FAILED')

    def test02_constraint_violations(self):
        # active constrains:
        # 1. mandatory node constraint over Person height
        # 2. unique node constraint over Person height
        # 3. unique node constraint over Person name and age
        # 4. unique node constraint over Person loc
        # 5. mandatory edge constraint over Knows since
        # 6. unique edge constraint over Knows since

        g = self.g

        # backup original dataset
        expected_result_set = g.query("MATCH (n) RETURN n ORDER BY ID(n)").result_set

        #-----------------------------------------------------------------------
        # create a node that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("CREATE (:Person)")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # create a node that violates the unique constraint on point data ignored
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (p:Person) CREATE (n:Person{height:p.height + 1, loc: p.loc}) DELETE n")
            self.env.assertTrue(True)
        except ResponseError as e:
            self.env.assertTrue(False)

        #-----------------------------------------------------------------------
        # create a node that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (p:Person) CREATE (:Person{height:p.height})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # create a node that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (p:Person) CREATE (:Person{height:rand(), name:p.name, age:p.age})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node update that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (n:Person) SET n.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # node update that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (a:Person), (b:Person) WHERE a<>b SET a.height = b.height")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node update that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (a:Person), (b:Person) WHERE a<>b SET a.name = b.name, a.age = b.age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge-match that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (n:Person {name: 'Andrew'}) ON MATCH SET n.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # node merge-match that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {height:180}) ON MATCH SET p.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge-match that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {name:'Mike'}) ON MATCH SET p.age = 20, p.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge-create that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (n:Person {name: 'Dor', height: 187}) ON CREATE SET n.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # node merge-create that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {name: 'Dor', height:187}) ON CREATE SET p.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge-create that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {name:'Dor', height:187}) ON CREATE SET p.age = 10, p.name = 'Mike'")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (n:Person {name: 'Dor'})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # node merge that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {name: 'Dor', height:180})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        #-----------------------------------------------------------------------
        # node merge that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE (p:Person {v:12, name:'Mike', age:10})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # node label update which will conflict with mandatory constraint
        #-----------------------------------------------------------------------
        # 1. mandatory node constraint over Person height
        # 2. unique node constraint over Person height
        # 3. unique node constraint over Person name and age

        g.query("CREATE (:Architect)")

        #-----------------------------------------------------------------------
        # node label update which will conflict with mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (n:Architect) SET n:Person")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property height", str(e))

        # add attributes to Architect which will conflict with both unique constraints
        g.query("MATCH (n:Architect) SET n.name = 'Mike', n.age = 10, n.height = 180")

        #-----------------------------------------------------------------------
        # node label update which will conflict with unique constraints
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH (n:Architect) SET n:Person")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        # delete Architect
        g.query("MATCH (n:Architect) DELETE n")

        # validate graph did not changed
        actual_result_set = self.g.query("MATCH (n) RETURN n ORDER BY ID(n)").result_set
        self.env.assertEqual(actual_result_set, expected_result_set)

        try:
            g.query("CREATE CONSTRAINT ON (n:N) ASSERT n.v IS UNIQUE")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint command use the GRAPH.CONSTRAINT command instead", str(e))

        try:
            g.query("DROP CONSTRAINT ON (n:N) ASSERT n.v IS UNIQUE")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint command use the GRAPH.CONSTRAINT command instead", str(e))

        try:
            g.query("CREATE CONSTRAINT ON ()-[r:R]->() ASSERT r.v")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint command use the GRAPH.CONSTRAINT command instead", str(e))

        try:
            g.query("DROP CONSTRAINT ON ()-[r:R]->() ASSERT r.v")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint command use the GRAPH.CONSTRAINT command instead", str(e))


    def test03_drop_constraint(self):
        #-----------------------------------------------------------------------
        # drop constraints
        #-----------------------------------------------------------------------

        # get all constraints
        constraints = list_constraints(self.g)

        # drop each constraint
        for c in constraints:
            drop_constraint(self.g, c.type, c.entity_type, c.label, *c.attributes)

        # validate graph doesn't contains any constraints
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 0)

    def test04_invalid_constraint_command(self):
        # constraint create command:
        # GRAPH.CONSTRAIN <key> CREATE/DEL UNIQUE/MANDATORY [NODE label / RELATIONSHIP type] PROPERTIES prop_count prop0...

        #-----------------------------------------------------------------------
        # invalid constraint operation
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "LIST", GRAPH_ID)
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("wrong number of arguments for 'graph.CONSTRAINT' command", str(e))

        #-----------------------------------------------------------------------
        # invalid constraint operation
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", GRAPH_ID, "INVALID_OP", "unique", "LABEL", "New_Label", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint operation", str(e))

        #-----------------------------------------------------------------------
        # invalid constraint type
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "INVALID_CT", "New_Label", "Person", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint type", str(e))

        #-----------------------------------------------------------------------
        # invalid entity type
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "INVALID_ENTITY_TYPE", "New_Label", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint entity type", str(e))

        #-----------------------------------------------------------------------
        # invalid label name
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "NODE", "1ab", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Label name 1ab is invalid", str(e))

        #-----------------------------------------------------------------------
        # invalid property name
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "NODE", "label", "PROPERTIES", 2, 1, 2)
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Property name 1 is invalid", str(e))

        #-----------------------------------------------------------------------
        # invalid property name
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "NODE", "label", "PROPERTIES", 2, 'a1', '2pb')
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Property name 2pb is invalid", str(e))

        #-----------------------------------------------------------------------
        # invalid property count
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "NODE", "label", "PROPERTIES", 0)
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Number of properties must be an integer between 1 and 255", str(e))

        #-----------------------------------------------------------------------
        # invalid property count
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "NODE", "label", "PROPERTIES", -1, 12)
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Number of properties must be an integer between 1 and 255", str(e))

        #-----------------------------------------------------------------------
        # del constraint on non exsisting label
        #-----------------------------------------------------------------------
        try:
            drop_unique_node_constraint(self.g, "None_Existing_Label", "age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Unable to drop constraint, no such constraint.", str(e))

        #-----------------------------------------------------------------------
        # del constraint on non exsisting attribute
        #-----------------------------------------------------------------------
        try:
            drop_unique_node_constraint(self.g, "Person", "None_Existing_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Unable to drop constraint, no such constraint.", str(e))

        #-----------------------------------------------------------------------
        # create constraint which already exists
        #-----------------------------------------------------------------------
        create_unique_node_constraint(self.g, "Person", "age", sync=True)
        try:
            create_unique_node_constraint(self.g, "Person", "age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Constraint already exists", str(e))

        # validate labels and attributes were not created for failed operations
        # not expecting None_Existing_Label, New_Label, None_Existing_Attr and New_Attr
        # to be added to the graph
        labels = self.g.query("CALL db.labels()").result_set
        attributes = self.g.query("CALL db.propertyKeys()").result_set
        self.env.assertFalse("New_Label" in labels)
        self.env.assertFalse("None_Existing_Label" in labels)
        self.env.assertFalse("New_Attr" in attributes)
        self.env.assertFalse("None_Existing_Attr" in attributes)

        #-----------------------------------------------------------------------
        # unique constraint missing supporting exact-match index
        #-----------------------------------------------------------------------

    def test05_constraint_create_drop_simultanously(self):
        # make sure there are no constraints in the graph
        for c in list_constraints(self.g):
            drop_constraint(self.g, c.type, c.entity_type, c.label, *c.attributes)
        self.env.assertEqual(0, len(list_constraints(self.g)))

        # create 500K new entities
        self.g.query("UNWIND range(0, 500000) AS x CREATE (:MarineBiologist {age: x})")

        # create unique constraint over MarineBiologist age attribute
        create_unique_node_constraint(self.g, "MarineBiologist", "age")

        # make sure constraint is pending
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        c = constraints[0]
        self.env.assertEqual(c.status, "UNDER CONSTRUCTION")

        # delete constraint
        drop_unique_node_constraint(self.g, "MarineBiologist", "age")

        # constraint should be dropped immediately
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 0)

        # try to create two nodes which would have conflicted
        self.g.query("CREATE (:MarineBiologist {age: 35}), (:MarineBiologist {age: 35})")

    def test06_constraint_fix(self):
        # test that a failing constraint can be recreated successfully once
        # all conflicts are resolved

        # create a Person node without any attributes
        self.g.query("CREATE (:Person)")

        # create two Person nodes with the same name
        self.g.query("CREATE (:Person {name:'jerry'})")
        self.g.query("CREATE (:Person {name:'jerry'})")

        #-----------------------------------------------------------------------
        # create a unique constraint over Person name
        #-----------------------------------------------------------------------

        create_unique_node_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation faile
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        self.env.assertEqual(constraints[0].status, "FAILED")

        # fix name uniqueness by deleting duplicated node
        self.g.query("MATCH (p:Person {name:'jerry'}) WITH p LIMIT 1 DELETE p")

        #-----------------------------------------------------------------------
        # re-create unique constraint
        #-----------------------------------------------------------------------

        create_unique_node_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation succeeded
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        self.env.assertEqual(constraints[0].status, "OPERATIONAL")

        #-----------------------------------------------------------------------
        # try to create mandatory constraint over Person name
        #-----------------------------------------------------------------------

        create_mandatory_node_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation faile
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 2)
        for c in constraints:
            if c.type == "UNIQUE":
                self.env.assertEqual(c.status, "OPERATIONAL")
            else:
                self.env.assertEqual(c.status, "FAILED")

        #-----------------------------------------------------------------------
        # try deleting a failed constraint
        #-----------------------------------------------------------------------

        drop_mandatory_node_constraint(self.g, "Person", "name")

        # make sure constraint was deleted
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        c = constraints[0]
        self.env.assertEqual(c.label, "Person")
        self.env.assertEqual(c.type, "UNIQUE")
        self.env.assertEqual(c.status, "OPERATIONAL")

        #-----------------------------------------------------------------------
        # re-create mandatory constraint
        #-----------------------------------------------------------------------

        # add missing name attribute to resolve conflict
        self.g.query("MATCH (p:Person) WHERE p.name is NULL SET p.name = 'kramer'")

        create_mandatory_node_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation succeeded
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 2)
        self.env.assertEqual(constraints[0].status, "OPERATIONAL")
        self.env.assertEqual(constraints[1].status, "OPERATIONAL")

    def test07_constraint_creation_with_new_label_attr(self):
        # create a constraint against a new label and a new attribute
        create_unique_node_constraint(self.g, "Artist", "nickname", sync=True)
        self.g.query("CREATE (:Artist {nickname: 'Banksy'})")

        # make sure constraint is enforced
        try:
            self.g.query("CREATE (:Artist {nickname: 'Banksy'})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Artist", str(e))

    def test08_remove_supporting_index(self):
        # try to create unique index without a supporting index
        try:
            create_constraint(self.g, "unique", "node", "Author", "nickname", "birthdate")
            self.assertFalse(1)
        except ResponseError as e:
            self.env.assertContains("missing supporting exact-match index", str(e))

        # create supporting index
        create_node_range_index(self.g, "Author", "nickname", "birthdate")

        # create unique index
        create_constraint(self.g, "unique", "node", "Author", "nickname", "birthdate")

        # try to drop supporting index
        try:
            drop_node_range_index(self.g, "Author", "nickname")
        except ResponseError as e:
            self.env.assertContains("Index supports constraint", str(e))

        try:
            drop_node_range_index(self.g, "Author", "birthdate")
        except ResponseError as e:
            self.env.assertContains("Index supports constraint", str(e))

        # drop constraint
        drop_unique_node_constraint(self.g, "Author", "nickname", "birthdate")

        # try to drop supporting index
        drop_node_range_index(self.g, "Author", "nickname")
        drop_node_range_index(self.g, "Author", "birthdate")

    def test09_drop_multi_prop_constraint_argument_order(self):
        # regression test: dropping a multi-property constraint must succeed
        # regardless of the order properties are supplied in, even when that
        # order differs from how the underlying attribute IDs happen to sort.
        # GraphHub_DropConstraint used to look up the constraint using the
        # caller's property order verbatim, while GraphHub_AddConstraint
        # always sorts by attribute ID before storing - since
        # Schema_GetConstraint compares attribute arrays positionally, a
        # mismatched order caused a false "no such constraint" on drop.

        def widget_constraints():
            return [c for c in list_constraints(self.g) if c.label == "Widget"]

        # 'zulu' is introduced first (lower attribute ID), 'alpha' second
        # (higher attribute ID) - the reverse of the order used below
        create_node_range_index(self.g, "Widget", "zulu", "alpha")

        # create the constraint listing properties in 'alpha' then 'zulu'
        # order - the reverse of their attribute-ID order
        create_constraint(self.g, "unique", "node", "Widget", "alpha", "zulu")
        self.env.assertEqual(len(widget_constraints()), 1)

        # drop using the exact same property order used at creation time
        drop_unique_node_constraint(self.g, "Widget", "alpha", "zulu")
        self.env.assertEqual(len(widget_constraints()), 0)

    def test10_unique_constraint_empty_or_whitespace_value(self):
        # regression test (crash): a UNIQUE constraint whose constrained
        # string value is empty or whitespace-only used to segfault the server
        # during write-commit enforcement. RediSearch stores such a value as an
        # empty, non-matchable TAG token, so the "find myself in the index"
        # iterator in EnforceUniqueEntity returned NULL and the result was
        # dereferenced (the guarding ASSERT is compiled out in release builds).
        # see src/constraint/unique_constraint.c
        g = self.g

        # fresh label, isolated from the rest of the suite
        create_unique_node_constraint(g, 'Blank', 'id', sync=True)

        # none of these constrained values round-trip through the RediSearch
        # TAG index (empty/all-whitespace normalize to an empty token; leading/
        # trailing whitespace is trimmed so the raw query token no longer
        # matches the stored, trimmed tag). before the fix any one of them
        # crashed the server on commit
        vals = ["''", "' '", "'  '", "'\t'", "'\n'", "' abc'", "'abc '", "'  abc  '"]
        for val in vals:
            g.query(f"CREATE (n:Blank) SET n.id = {val}")

        # server survived and keeps serving queries
        res = g.query("MATCH (n:Blank) RETURN count(n)")
        self.env.assertEqual(res.result_set[0][0], len(vals))

        # a normal value is still enforced: a genuine duplicate is rejected
        g.query("CREATE (n:Blank) SET n.id = 'unique-val'")
        try:
            g.query("CREATE (n:Blank) SET n.id = 'unique-val'")
            self.env.assertTrue(False) # should not reach
        except ResponseError as e:
            self.env.assertContains("unique constraint violation", str(e))

        # async-creation path: build a constraint over a graph that ALREADY
        # contains an empty-valued node - enforcement runs on the indexer
        # thread and used to crash there too
        g.query("CREATE (n:Blank2) SET n.id = ''")
        g.query("CREATE (n:Blank2) SET n.id = 'x'")
        create_unique_node_constraint(g, 'Blank2', 'id', sync=True)
        res = g.query("MATCH (n:Blank2) RETURN count(n)")
        self.env.assertEqual(res.result_set[0][0], 2)

class testConstraintEdges():
    def __init__(self):
        self.env, self.db = Env()
        self.con = self.env.getConnection()
        self.con.delete(GRAPH_ID)
        self.g = self.db.select_graph(GRAPH_ID)
        self.populate_graph()

    def populate_graph(self):
        g = self.g
        g.query("CREATE ()-[:Person {name: 'Mike', age: 10, height: 180}]->()")
        g.query("CREATE ()-[:Person {name: 'Tim', age: 20, height: 190}]->()")
        g.query("CREATE ()-[:Person {name: 'Rick', age: 30, height: 200}]->()")
        g.query("CREATE ()-[:Person {name: 'Andrew', age: 36, height: 173}]->()")

    def test01_create_constraint(self):
        #-----------------------------------------------------------------------
        # create constraints
        #-----------------------------------------------------------------------

        # create mandatory edge constraint over Person height
        create_mandatory_edge_constraint(self.g, 'Person', 'height')

        # create unique edge constraint over Person height
        create_unique_edge_constraint(self.g, 'Person', 'height')

        # create unique edge constraint over Person name and age
        create_unique_edge_constraint(self.g, 'Person', 'name', 'age', sync=True)

        # validate constrains
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 3)
        for c in constraints:
            self.env.assertTrue(c.status == 'OPERATIONAL')

    def test02_edge_constraint_violations(self):
        # active constrains:
        # 1. mandatory edge constraint over Person height
        # 2. unique edge constraint over Person height
        # 3. unique edge constraint over Person name and age

        g = self.g

        # backup original dataset
        expected_result_set = g.query("MATCH ()-[e]->() RETURN e ORDER BY ID(e)").result_set

        #-----------------------------------------------------------------------
        # create an edge that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("CREATE ()-[:Person]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # create an edge that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH ()-[e:Person]->() CREATE ()-[:Person{height:e.height}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # create an edge that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH ()-[e:Person]->() CREATE ()-[:Person{height:rand(), name:e.name, age:e.age}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge update that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH ()-[e:Person]->() SET e.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # edge update that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH ()-[a:Person]->(), ()-[b:Person]->() WHERE a<>b SET a.height = b.height")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge update that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MATCH ()-[a:Person]->(), ()-[b:Person]->() WHERE a<>b SET a.name = b.name, a.age = b.age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge-match that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name: 'Andrew'}]->() ON MATCH SET e.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # edge merge-match that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {height:180}]->() ON MATCH SET e.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge-match that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name:'Mike'}]->() ON MATCH SET e.age = 20, e.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge-create that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name: 'Dor', height: 187}]->() ON CREATE SET e.height = NULL")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # edge merge-create that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name: 'Dor', height:187}]->() ON CREATE SET e.height = 190")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge-create that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name:'Dor', height:187}]->() ON CREATE SET e.age = 10, e.name = 'Mike'")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge that violates the mandatory constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name: 'Dor'}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        #-----------------------------------------------------------------------
        # edge merge that violates the unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {name: 'Dor', height:180}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Person", str(e))

        #-----------------------------------------------------------------------
        # edge merge that violates the composite unique constraint
        #-----------------------------------------------------------------------

        try:
            g.query("MERGE ()-[e:Person {v:12, name:'Mike', age:10}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Person missing property height", str(e))

        # validate graph did not changed
        actual_result_set = self.g.query("MATCH ()-[e]->() RETURN e ORDER BY ID(e)").result_set
        self.env.assertEqual(actual_result_set, expected_result_set)

    def test03_drop_constraint(self):
        #-----------------------------------------------------------------------
        # drop constraints
        #-----------------------------------------------------------------------

        # get all constraints
        constraints = list_constraints(self.g)

        # drop each constraint
        for c in constraints:
            drop_constraint(self.g, c.type, c.entity_type, c.label, *c.attributes)

        # validate graph doesn't contains any constraints
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 0)

    def test04_invalid_constraint_command(self):
        # constraint create command:
        # GRAPH.CONSTRAIN <key> CREATE/DEL UNIQUE/MANDATORY [NODE label / RELATIONSHIP type] PROPERTIES prop_count prop0...

        #-----------------------------------------------------------------------
        # invalid constraint operation
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "INVALID_OP", GRAPH_ID, "unique", "RELATIONSHIP", "New_Label", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint operation", str(e))

        #-----------------------------------------------------------------------
        # invalid constraint type
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "INVALID_CT", "New_Label", "Person", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint type", str(e))

        #-----------------------------------------------------------------------
        # invalid entity type
        #-----------------------------------------------------------------------
        try:
            self.con.execute_command("GRAPH.CONSTRAINT", "CREATE", GRAPH_ID, "MANDATORY", "INVALID_ENTITY_TYPE", "New_Label", "PROPERTIES", 1, "New_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Invalid constraint entity type", str(e))

        #-----------------------------------------------------------------------
        # del constraint on non exsisting label
        #-----------------------------------------------------------------------
        try:
            drop_unique_edge_constraint(self.g, "None_Existing_Label", "age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Unable to drop constraint, no such constraint.", str(e))

        #-----------------------------------------------------------------------
        # del constraint on non exsisting attribute type
        #-----------------------------------------------------------------------
        try:
            drop_unique_edge_constraint(self.g, "Person", "None_Existing_Attr")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Unable to drop constraint, no such constraint.", str(e))

        #-----------------------------------------------------------------------
        # create constraint with duplicate attributes
        #-----------------------------------------------------------------------
        try:
            create_unique_edge_constraint(self.g, "Person", "age", "height", "weight", "height", sync=True)
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Properties cannot contain duplicates", str(e))

        #-----------------------------------------------------------------------
        # create constraint which already exists
        #-----------------------------------------------------------------------
        create_unique_edge_constraint(self.g, "Person", "age", sync=True)
        try:
            create_unique_edge_constraint(self.g, "Person", "age")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Constraint already exists", str(e))

        # validate labels and attributes were not created for failed operations
        # not expecting None_Existing_Label, New_Label, None_Existing_Attr and New_Attr
        # to be added to the graph
        labels = self.g.query("CALL db.labels()").result_set
        attributes = self.g.query("CALL db.propertyKeys()").result_set
        self.env.assertFalse("New_Label" in labels)
        self.env.assertFalse("None_Existing_Label" in labels)
        self.env.assertFalse("New_Attr" in attributes)
        self.env.assertFalse("None_Existing_Attr" in attributes)

    def test05_constraint_create_drop_simultanously(self):
        # make sure there are no constraints in the graph
        for c in list_constraints(self.g):
            drop_constraint(self.g, c.type, c.entity_type, c.label, *c.attributes)
        self.env.assertEqual(0, len(list_constraints(self.g)))

        # create 500K new entities
        self.g.query("UNWIND range(0, 500000) AS x CREATE ()-[:MarineBiologist {age: x}]->()")

        # create unique constraint over MarineBiologist age attribute
        create_unique_edge_constraint(self.g, "MarineBiologist", "age")

        # make sure constraint is pending
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        c = constraints[0]
        self.env.assertEqual(c.status, "UNDER CONSTRUCTION")

        # delete constraint
        drop_unique_edge_constraint(self.g, "MarineBiologist", "age")

        # constraint should be dropped immediately
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 0)

        # try to create two edges which would have conflicted
        self.g.query("CREATE ()-[:MarineBiologist {age: 35}]->(), ()-[:MarineBiologist {age: 35}]->()")

    def test06_constraint_fix(self):
        # test that a failing constraint can be recreated successfully once
        # all conflicts are resolved

        # create a Person edge without any attributes
        self.g.query("CREATE ()-[:Person]->()")

        # create two Person edgess with the same name
        self.g.query("CREATE ()-[:Person {name:'jerry'}]->()")
        self.g.query("CREATE ()-[:Person {name:'jerry'}]->()")

        #-----------------------------------------------------------------------
        # create a unique constraint over Person name
        #-----------------------------------------------------------------------

        create_unique_edge_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation faile
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        self.env.assertEqual(constraints[0].status, "FAILED")

        # fix name uniqueness by deleting duplicated edge
        self.g.query("MATCH ()-[e:Person {name:'jerry'}]->() WITH e LIMIT 1 DELETE e")

        #-----------------------------------------------------------------------
        # re-create unique constraint
        #-----------------------------------------------------------------------

        create_unique_edge_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation succeeded
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        self.env.assertEqual(constraints[0].status, "OPERATIONAL")

        #-----------------------------------------------------------------------
        # try to create mandatory constraint over Person name
        #-----------------------------------------------------------------------

        create_mandatory_edge_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation faile
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 2)
        for c in constraints:
            if c.type == "UNIQUE":
                self.env.assertEqual(c.status, "OPERATIONAL")
            else:
                self.env.assertEqual(c.status, "FAILED")

        #-----------------------------------------------------------------------
        # try deleting a failed constraint
        #-----------------------------------------------------------------------

        drop_mandatory_edge_constraint(self.g, "Person", "name")

        # make sure constraint was deleted
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 1)
        c = constraints[0]
        self.env.assertEqual(c.label, "Person")
        self.env.assertEqual(c.type, "UNIQUE")
        self.env.assertEqual(c.status, "OPERATIONAL")

        #-----------------------------------------------------------------------
        # re-create mandatory constraint
        #-----------------------------------------------------------------------

        # add missing name attribute to resolve conflict
        self.g.query("MATCH ()-[e:Person]->() WHERE e.name is NULL SET e.name = 'kramer'")

        create_mandatory_edge_constraint(self.g, "Person", "name", sync=True)

        # make sure constraint creation succeeded
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 2)
        self.env.assertEqual(constraints[0].status, "OPERATIONAL")
        self.env.assertEqual(constraints[1].status, "OPERATIONAL")

    def test07_constraint_creation_with_new_relation_attr(self):
        # create a constraint against a new relationship-type and a new attribute
        create_unique_edge_constraint(self.g, "Artist", "nickname", sync=True)
        self.g.query("CREATE ()-[:Artist {nickname: 'Banksy'}]->()")

        # make sure constraint is enforced
        try:
            self.g.query("CREATE ()-[:Artist {nickname: 'Banksy'}]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Artist", str(e))

MONITOR_ATTACHED = False

class testConstraintReplication():
    def __init__(self):
        self.env, self.db = Env(env='oss', useSlaves=True)
        self.source  = self.env.getConnection()
        self.replica = self.env.getSlaveConnection()
        self.monitor = []
        self.g = self.db.select_graph(GRAPH_ID)

        self.monitor_thread = threading.Thread(target=self.monitor_thread, daemon=True)
        self.monitor_thread.start()

        # wait for monitor thread to attach
        while MONITOR_ATTACHED is False:
            time.sleep(0.2)

        # clear DB
        self.source.delete(GRAPH_ID)

        # the WAIT command forces master slave sync to complete
        self.source.execute_command("WAIT", 1, 0)

    def monitor_thread(self):
        global MONITOR_ATTACHED
        try:
            with self.replica.monitor() as m:
                MONITOR_ATTACHED = True
                for cmd in m.listen():
                    # constraints replicate via GRAPH.EFFECT (an encoded
                    # EFFECT_CREATE_CONSTRAINT), not a verbatim GRAPH.CONSTRAINT
                    # command - see GraphHub_AddConstraint / Constraint_Replicate
                    if 'GRAPH.EFFECT' in cmd['command']:
                        self.monitor.append(cmd)
        except:
            pass

    def test_01_constraint_replication(self):
        # create mandatory node constraint over Person height
        create_mandatory_node_constraint(self.g, 'Person', 'height')

        # create unique node constraint over Person height
        create_unique_node_constraint(self.g, 'Person', 'height')

        # create unique node constraint over Person name and age
        create_unique_node_constraint(self.g, 'Person', 'name', 'age')

        # create unique node constraint over Person loc
        create_unique_node_constraint(self.g, 'Person', 'loc')

        # create mandatory edge constraint over Knows since
        create_mandatory_edge_constraint(self.g, 'Knows', 'since')

        # create unique edge constraint over Knows since
        create_unique_edge_constraint(self.g, 'Knows', 'since', sync=True)

        # validate constrains
        constraints = list_constraints(self.g)
        self.env.assertEqual(len(constraints), 6)
        for c in constraints:
            self.env.assertEqual(c.status, 'OPERATIONAL')

        # each constraint should be replicated twice from source to replica,
        # each time as a GRAPH.EFFECT command encoding EFFECT_CREATE_CONSTRAINT:
        # 1. upon creation
        # 2. upon constraint becoming activate
        # that's 6 constraints * 2 = 12 GRAPH.EFFECT commands.
        #
        # on top of that, EFFECTS_THRESHOLD defaults to 0 (always replicate
        # via effects), so the RANGE index each UNIQUE constraint creates to
        # support itself (see create_unique_node/edge_constraint) also
        # replicates as its own GRAPH.EFFECT command (EFFECT_CREATE_INDEX)
        # instead of a verbatim GRAPH.QUERY: one each for Person.height,
        # Person.name, Person.age, Person.loc and Knows.since - 5 more,
        # for a total of 17.
        self.source.execute_command("WAIT", 1, 0)

        # wait for all 17 GRAPH.EFFECT commands to be replicated
        elapsed = 10
        while len(self.monitor) < 17 and elapsed > 0:
            time.sleep(0.2)
            elapsed -= 0.2

        self.env.assertEqual(len(self.monitor), 17)

    def test_02_constraint_introduces_new_schema_and_attr(self):
        # every constraint created so far targeted a label/relationship-type
        # and attribute(s) that a prior query had already introduced to the
        # graph. this test makes sure a constraint created against a label,
        # relationship-type and attribute(s) that no query has ever
        # referenced before is still correctly replicated: the constraint
        # command itself must introduce the missing schema and attribute
        # ID(s) on the replica, rather than relying on the replica having
        # already learned about them from some earlier data-modifying query

        # brand new node label + attribute
        create_unique_node_constraint(self.g, 'Artist', 'nickname', sync=True)

        # brand new relationship-type + attribute
        create_mandatory_edge_constraint(self.g, 'Wrote', 'year', sync=True)

        # the WAIT command forces master slave sync to complete
        self.source.execute_command("WAIT", 1, 0)

        replica = Graph(self.replica, GRAPH_ID)

        #-----------------------------------------------------------------------
        # the constraints should be visible on the replica
        #-----------------------------------------------------------------------

        # WAIT only guarantees the GRAPH.CONSTRAINT CREATE command itself was
        # applied on the replica; constraint enforcement runs asynchronously
        # on the replica's own indexer thread pool, so wait for it separately
        # before checking status
        wait_on_constraint(replica, 'UNIQUE',    'NODE',         'Artist', 'nickname')
        wait_on_constraint(replica, 'MANDATORY', 'RELATIONSHIP', 'Wrote',  'year')

        c = get_constraint(replica, 'UNIQUE', 'NODE', 'Artist', 'nickname')
        self.env.assertIsNotNone (c)
        self.env.assertEqual(c.status, 'OPERATIONAL')

        c = get_constraint(replica, 'MANDATORY', 'RELATIONSHIP', 'Wrote', 'year')
        self.env.assertIsNotNone (c)
        self.env.assertEqual(c.status, 'OPERATIONAL')

        #-----------------------------------------------------------------------
        # the schema and attributes the constraints introduced should be
        # visible on the replica too, even though no data referencing the new
        # label / relationship-type / attributes was ever created
        #-----------------------------------------------------------------------

        labels = replica.ro_query("CALL db.labels() YIELD label RETURN label").result_set
        self.env.assertContains(['Artist'], labels)

        rel_types = replica.ro_query("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType").result_set
        self.env.assertContains(['Wrote'], rel_types)

        prop_keys = replica.ro_query("CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey").result_set
        self.env.assertContains(['nickname'], prop_keys)
        self.env.assertContains(['year'], prop_keys)

        #-----------------------------------------------------------------------
        # constraints should be enforced on the source
        #-----------------------------------------------------------------------

        self.g.query("CREATE (:Artist {nickname: 'Banksy'})")
        self.g.query("CREATE ()-[:Wrote {year: 2000}]->()")

        try:
            self.g.query("CREATE (:Artist {nickname: 'Banksy'})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Artist", str(e))

        try:
            self.g.query("CREATE ()-[:Wrote]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Wrote missing property year", str(e))

        #-----------------------------------------------------------------------
        # the data referencing the new label / relationship-type / attributes
        # should replicate correctly, using the same schema / attribute IDs
        # the constraint introduced
        #-----------------------------------------------------------------------

        self.source.execute_command("WAIT", 1, 0)

        q = "MATCH (n:Artist) RETURN n ORDER BY n"
        result = self.g.ro_query(q).result_set
        replica_result = replica.ro_query(q).result_set
        self.env.assertEqual(replica_result, result)

        q = "MATCH ()-[e:Wrote]->() RETURN e ORDER BY e"
        result = self.g.ro_query(q).result_set
        replica_result = replica.ro_query(q).result_set
        self.env.assertEqual(replica_result, result)

    def test_03_dropped_while_validating_is_not_reannounced(self):
        # a constraint dropped while its background validation is still
        # running must not come back on the replica: validation used to mark
        # the dropped constraint ACTIVE and re-announce it (#4150)
        # own graph, so constraints left by earlier tests don't interfere
        graph_id = 'dropped_while_validating'
        self.source.delete(graph_id)
        g = self.db.select_graph(graph_id)
        replica = Graph(self.replica, graph_id)

        # sanitizer builds are an order of magnitude slower, a smaller graph
        # still keeps validation running when the DROP lands
        n_nodes = 100000 if SANITIZER else 1000000
        n_edges = 50000  if SANITIZER else 500000
        g.query(f"UNWIND range(0, {n_nodes}) AS x CREATE (:Dropped {{k: x}})")
        g.query(f"UNWIND range(0, {n_edges}) AS x CREATE ()-[:Dropped {{k: x}}]->()")
        self.source.execute_command("WAIT", 1, 0)

        cases = (
            (create_mandatory_node_constraint, drop_mandatory_node_constraint),
            (create_unique_node_constraint,    drop_unique_node_constraint),
            (create_mandatory_edge_constraint, drop_mandatory_edge_constraint),
            (create_unique_edge_constraint,    drop_unique_edge_constraint))

        marker = 0
        for create, drop in cases:
            # nothing between the create and the drop, no status check either:
            # a mandatory constraint validates in tens of milliseconds, a slow
            # query in between could let it finish and fail the check. if the
            # drop still loses that race the case passes without covering the
            # abort, it can't fail. the unique cases wait on their index, the
            # window there is seconds
            create(g, 'Dropped', 'k')
            drop(g, 'Dropped', 'k')
            self.env.assertEqual(len(list_constraints(g)), 0)

            # the indexer is a single worker draining a FIFO queue, the aborted
            # validation is queued ahead of anything created from now on, and
            # the dropped constraint used to be announced again when it ran.
            # an index on a fresh label is populated by that same worker, so
            # once it is operational the aborted validation, and any
            # re-announce, are done
            create_node_range_index(g, f'Marker{marker}', 'v', sync=True)
            marker += 1
            self.source.execute_command("WAIT", 1, 0)

            self.env.assertEqual(len(list_constraints(g)), 0)
            self.env.assertEqual(len(list_constraints(replica)), 0)


class testConstraintAOF():
    def __init__(self):
        self.env, self.db = Env(useAof=True)
        self.con = self.env.getConnection()

        # this test restarts the server mid-test (self.env.stop()/start())
        # to force an AOF reload. FalkorDB's shutdown handler only frees
        # global singletons (thread pool, indexer, GraphBLAS, RediSearch) and
        # never walks the keyspace to free per-graph state (schemas,
        # constraints, indexes, ...), so a graceful process exit while a
        # graph still holds data is always reported by LeakSanitizer as a
        # pile of leaks. this is a long-standing, harmless shutdown gap that
        # other tests don't hit because they never explicitly restart their
        # (shared) server mid-test, not something introduced by this test
        if SANITIZER:
            self.env.skip()

        self.con.delete(GRAPH_ID)
        self.g = self.db.select_graph(GRAPH_ID)
        self.populate_graph()

    def populate_graph(self):
        g = self.g
        g.query("CREATE (:Person {name: 'Mike', age: 10, height: 180})")
        g.query("CREATE (:Person {name: 'Tim', age: 20, height: 190})")
        g.query("MATCH (a{name: 'Mike'}), (b{name:'Tim'}) CREATE (a)-[:Knows {since: 2000, weight: 1}]->(b)")

    def test01_aof_load_constraints(self):
        # this test exercises constraint creation/deletion effects
        # (EFFECT_CREATE_CONSTRAINT/EFFECT_DROP_CONSTRAINT, encoded as
        # GRAPH.EFFECT commands) being replayed as part of AOF loading (as
        # opposed to being issued by a regular client)
        #
        # a constraint of every UNIQUE/MANDATORY x NODE/RELATIONSHIP
        # combination is created, an additional constraint of every
        # combination is created and then dropped, so the AOF contains both
        # create and drop constraint effects for every combination

        g = self.g

        #-----------------------------------------------------------------------
        # constraints that should survive the reload
        #-----------------------------------------------------------------------

        create_unique_node_constraint    (g, 'Person', 'name',  sync=True)
        create_mandatory_node_constraint (g, 'Person', 'age',   sync=True)
        create_unique_edge_constraint    (g, 'Knows',  'since', sync=True)
        create_mandatory_edge_constraint (g, 'Knows',  'since', sync=True)

        #-----------------------------------------------------------------------
        # constraints that get dropped before the reload, to make sure
        # drop-constraint effects are present in the AOF as well
        #-----------------------------------------------------------------------

        create_unique_node_constraint    (g, 'Person', 'height', sync=True)
        create_mandatory_node_constraint (g, 'Person', 'height', sync=True)
        create_unique_edge_constraint    (g, 'Knows',  'weight', sync=True)
        create_mandatory_edge_constraint (g, 'Knows',  'weight', sync=True)

        drop_unique_node_constraint    (g, 'Person', 'height')
        drop_mandatory_node_constraint (g, 'Person', 'height')
        drop_unique_edge_constraint    (g, 'Knows',  'weight')
        drop_mandatory_edge_constraint (g, 'Knows',  'weight')

        constraints = list_constraints(g)
        self.env.assertEqual(len(constraints), 4)
        for c in constraints:
            self.env.assertEqual(c.status, 'OPERATIONAL')

        #-----------------------------------------------------------------------
        # restart the server; on start-up the whole AOF command log,
        # including the create/drop constraint effects issued above, is
        # replayed while the module is executing under
        # REDISMODULE_CTX_FLAGS_LOADING
        #-----------------------------------------------------------------------

        self.env.stop()
        self.env.start()

        self.con = self.env.getConnection()
        g = self.db.select_graph(GRAPH_ID)
        self.g = g

        # (re)activation of a constraint is asynchronous, wait for it to
        # complete for each of the surviving constraints
        wait_on_constraint(g, 'UNIQUE',    'NODE',         'Person', 'name')
        wait_on_constraint(g, 'MANDATORY', 'NODE',         'Person', 'age')
        wait_on_constraint(g, 'UNIQUE',    'RELATIONSHIP', 'Knows',  'since')
        wait_on_constraint(g, 'MANDATORY', 'RELATIONSHIP', 'Knows',  'since')

        #-----------------------------------------------------------------------
        # validate constraints survived the AOF reload
        #-----------------------------------------------------------------------

        constraints = list_constraints(g)
        self.env.assertEqual(len(constraints), 4)
        for c in constraints:
            self.env.assertEqual(c.status, 'OPERATIONAL')

        # the dropped constraints must not have been resurrected by the reload
        self.env.assertIsNone (get_constraint(g, 'UNIQUE',    'NODE',         'Person', 'height'))
        self.env.assertIsNone (get_constraint(g, 'MANDATORY', 'NODE',         'Person', 'height'))
        self.env.assertIsNone (get_constraint(g, 'UNIQUE',    'RELATIONSHIP', 'Knows',  'weight'))
        self.env.assertIsNone (get_constraint(g, 'MANDATORY', 'RELATIONSHIP', 'Knows',  'weight'))

        #-----------------------------------------------------------------------
        # surviving constraints should still be enforced after the reload
        #-----------------------------------------------------------------------

        try:
            g.query("CREATE (:Person {name:'Mike', age:99})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Person", str(e))

        try:
            g.query("CREATE (:Person {name:'NewGuy'})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: node with label Person missing property age", str(e))

        try:
            g.query("MATCH (a:Person{name:'Mike'}), (b:Person{name:'Tim'}) CREATE (a)-[:Knows{since:2000}]->(b)")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation, on edge of relationship-type Knows", str(e))

        try:
            g.query("MATCH (a:Person{name:'Mike'}), (b:Person{name:'Tim'}) CREATE (a)-[:Knows]->(b)")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Knows missing property since", str(e))

        # the dropped constraints should no longer be enforced
        # (name/age satisfy the still-active constraints; the duplicate/missing
        # height is what would have violated the now-dropped constraints)
        g.query("CREATE (:Person {name:'Architect1', age:40, height:180})")
        g.query("CREATE (:Person {name:'Architect2', age:41})")

        # (since satisfies the still-active constraints; the duplicate/missing
        # weight is what would have violated the now-dropped constraints)
        g.query("MATCH (a:Person{name:'Mike'}), (b:Person{name:'Tim'}) CREATE (a)-[:Knows{since:3000, weight:1}]->(b)")
        g.query("MATCH (a:Person{name:'Mike'}), (b:Person{name:'Tim'}) CREATE (a)-[:Knows{since:4000}]->(b)")

    def test02_aof_load_constraint_introduces_new_schema_and_attr(self):
        # every constraint created in test01 targeted a label/relationship-type
        # and attribute(s) that populate_graph() had already introduced before
        # the constraint was created. this test makes sure a constraint
        # created against a brand new label, relationship-type and
        # attribute(s) - ones no query has ever referenced before - survives
        # an AOF reload: the create-constraint effect replayed from the AOF
        # must itself recreate the missing schema and attribute ID(s),
        # rather than relying on some earlier CREATE query in the AOF to have
        # introduced them first

        g = self.g

        # brand new node label + attribute
        create_unique_node_constraint(g, 'Poet', 'penname', sync=True)

        # brand new relationship-type + attribute
        create_mandatory_edge_constraint(g, 'Painted', 'year', sync=True)

        #-----------------------------------------------------------------------
        # restart the server, forcing the whole AOF command log - including
        # the two create-constraint effects above - to be replayed while the
        # module is executing under REDISMODULE_CTX_FLAGS_LOADING
        #-----------------------------------------------------------------------

        self.env.stop()
        self.env.start()

        self.con = self.env.getConnection()
        g = self.db.select_graph(GRAPH_ID)
        self.g = g

        wait_on_constraint(g, 'UNIQUE',    'NODE',         'Poet',    'penname')
        wait_on_constraint(g, 'MANDATORY', 'RELATIONSHIP', 'Painted', 'year')

        #-----------------------------------------------------------------------
        # the constraints, and the schema / attributes they introduced,
        # should have survived the reload
        #-----------------------------------------------------------------------

        c = get_constraint(g, 'UNIQUE', 'NODE', 'Poet', 'penname')
        self.env.assertIsNotNone (c)
        self.env.assertEqual(c.status, 'OPERATIONAL')

        c = get_constraint(g, 'MANDATORY', 'RELATIONSHIP', 'Painted', 'year')
        self.env.assertIsNotNone (c)
        self.env.assertEqual(c.status, 'OPERATIONAL')

        labels = g.ro_query("CALL db.labels() YIELD label RETURN label").result_set
        self.env.assertContains(['Poet'], labels)

        rel_types = g.ro_query("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType").result_set
        self.env.assertContains(['Painted'], rel_types)

        prop_keys = g.ro_query("CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey").result_set
        self.env.assertContains(['penname'], prop_keys)
        self.env.assertContains(['year'], prop_keys)

        #-----------------------------------------------------------------------
        # the recreated schema/attribute IDs should be usable: write data
        # through them and make sure it's queryable, and make sure a plain
        # query introducing yet another new label right after the reload
        # doesn't collide with the IDs the constraint reload assigned
        #-----------------------------------------------------------------------

        g.query("CREATE (:Poet {penname: 'Twain'})")
        g.query("CREATE ()-[:Painted {year: 1889}]->()")
        g.query("CREATE (:Curator {since: 1990})")

        result = g.query("MATCH (n:Poet) RETURN n.penname").result_set
        self.env.assertEqual(result, [['Twain']])

        result = g.query("MATCH ()-[e:Painted]->() RETURN e.year").result_set
        self.env.assertEqual(result, [[1889]])

        result = g.query("MATCH (n:Curator) RETURN n.since").result_set
        self.env.assertEqual(result, [[1990]])

        #-----------------------------------------------------------------------
        # constraints should still be enforced after the reload
        #-----------------------------------------------------------------------

        try:
            g.query("CREATE (:Poet {penname: 'Twain'})")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("unique constraint violation on node of type Poet", str(e))

        try:
            g.query("CREATE ()-[:Painted]->()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("mandatory constraint violation: edge with relationship-type Painted missing property year", str(e))
