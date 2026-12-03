from common import *
from graph_utils import graph_eq
from constraint_utils import create_unique_node_constraint, wait_on_constraint

GRAPH_ID = "label_update"

class testLabelUpdate():
    def __init__(self):
        self.env, self.db = Env(env='oss', useSlaves=True)
        self.master = self.env.getConnection()
        self.replica = self.env.getSlaveConnection()
        self.master_graph = Graph(self.master, GRAPH_ID)
        self.replica_graph = Graph(self.replica, GRAPH_ID)

        # enable effects replication
        self.db.config_set("EFFECTS_THRESHOLD", 0)

    def tearDown(self):
        self.master_graph.delete()
        self.replica_graph = Graph(self.replica, GRAPH_ID)
        self.master.execute_command("WAIT", "1", "0")

    def query_master_and_wait(self, query):
        res = self.master_graph.query(query)
        self.master.execute_command("WAIT", "1", "0")
        return res

    def test_large_update_set(self):
        # Exercise the "batch" path in staged_updates.c _RemoveRedundancies.
        # REDUNDANCY_ITER_THRESHOLD is 512, so creating 10x that many nodes
        # forces _RemoveRedundancies to take the bulk-iteration branch for
        # both the add-label and remove-label directions.
        REDUNDANCY_ITER_THRESHOLD = 512
        node_count = REDUNDANCY_ITER_THRESHOLD * 10 + 1  # range is inclusive

        # Create nodes (fix: removed stray leading quote from original)
        query = f"UNWIND range(0, {REDUNDANCY_ITER_THRESHOLD * 10}) AS i CREATE ()"
        res = self.query_master_and_wait(query)
        self.env.assertEqual(res.nodes_created, node_count)

        # --- bulk ADD path ---
        res = self.query_master_and_wait("MATCH (n) SET n:L RETURN n")
        self.env.assertEqual(res.labels_added, 1)
        # Every node must now carry label L
        res = self.query_master_and_wait("MATCH (n:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], node_count)

        # --- bulk REMOVE path ---
        res = self.query_master_and_wait("MATCH (n:L) REMOVE n:L")
        self.env.assertEqual(res.labels_removed, node_count)

        # No node should carry label L any longer
        res = self.query_master_and_wait("MATCH (n:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_same_label_multiple_set_remove(self):
        # A single query that touches the same label in multiple SET / REMOVE
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        # --- repeated SET of the same label ---
        # Three SET n:L clauses; the label must be recorded only once.
        res = self.query_master_and_wait(
            "MATCH (n:A) SET n:L WITH n SET n:L WITH n SET n:L RETURN n"
        )
        self.env.assertEqual(res.labels_added, 1)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 1)
        
        # --- repeated REMOVE of the same label ---
        res = self.query_master_and_wait(
            "MATCH (n:A:L) REMOVE n:L WITH n REMOVE n:L RETURN n"
        )
        self.env.assertEqual(res.labels_removed, 1)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)
        
        # --- SET then REMOVE the same label within one query ---
        # Net effect on label M must be zero: it is added and immediately
        # removed
        self.query_master_and_wait("MATCH (n:A) SET n:L")   # give node L so query matches
        res = self.query_master_and_wait("MATCH (n:A:L) SET n:M WITH n REMOVE n:M RETURN n")
        self.env.assertEqual(res.labels_added, 1)
        self.env.assertEqual(res.labels_removed, 1)

        res = self.query_master_and_wait("MATCH (n:A:M) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_remove_then_set_same_label(self):
        # Regression for #2777: a label removed and re-added in the same query
        # must survive. What this pins is the replicated end state — master and
        # replica agreeing that the node still carries L, which a stale
        # RemoveLabels record would break on the replica alone.
        #
        # It does not pin the record set on the wire: a zero-label SetLabels
        # applies as a no-op, so both sides agree whether or not one was sent.
        # That is pinned on the emitter and the staging maps, by
        # graph::runtime::pending::label_effect_tests.
        self.query_master_and_wait("CREATE (:A {v: 1})")
        self.query_master_and_wait("MATCH (n:A) SET n:L")

        # --- REMOVE then SET: the label is kept ---
        # no WITH between the clauses: both land in the same segment, so the
        # add has to cancel the staged removal rather than commit after it
        res = self.query_master_and_wait("MATCH (n:A:L) REMOVE n:L SET n:L RETURN n")
        self.env.assertEqual(res.labels_removed, 0)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 1)

        # the replica must still see the label, both in labels() and via a
        # label scan — a stale RemoveLabels record would strip it there only
        res = Graph(self.replica, GRAPH_ID).ro_query("MATCH (n:A:L) RETURN labels(n)")
        self.env.assertEqual(len(res.result_set), 1)
        self.env.assertContains("L", res.result_set[0][0])

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

        # --- SET then REMOVE: the label is dropped ---
        res = self.query_master_and_wait("MATCH (n:A:L) SET n:L REMOVE n:L RETURN n")
        self.env.assertEqual(res.labels_removed, 1)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)

        # the node itself survives on the replica, it only lost the label
        res = Graph(self.replica, GRAPH_ID).ro_query("MATCH (n:A) RETURN labels(n)")
        self.env.assertEqual(len(res.result_set), 1)
        self.env.assertNotContains("L", res.result_set[0][0])

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_redundant_label_set_remove(self):
        # A single query that touches the same label in multiple SET / REMOVE
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        # --- repeated SET of the same label ---
        # Three SET n:L clauses; the label must be recorded only once.
        res = self.query_master_and_wait("MATCH (n:A) SET n:L:L:L RETURN n")
        self.env.assertEqual(res.labels_added, 1)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 1)
        
        # --- repeated REMOVE of the same label ---
        res = self.query_master_and_wait("MATCH (n:A:L) REMOVE n:L:L:L RETURN n")
        self.env.assertEqual(res.labels_removed, 1)

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)
        
        # --- SET then REMOVE the same label within one query ---
        # Net effect on label M must be zero: it is added and immediately
        # removed
        self.query_master_and_wait("MATCH (n:A) SET n:L")   # give node L so query matches

        res = self.query_master_and_wait( "MATCH (n:A:L) SET n:M:M:M WITH n REMOVE n:M:M:M RETURN n")
        self.env.assertEqual(res.labels_added, 1)
        self.env.assertEqual(res.labels_removed, 1)

        res = self.query_master_and_wait("MATCH (n:A:M) RETURN count(n) AS c")
        self.env.assertEqual(res.result_set[0][0], 0)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_remove_nonexisting_label(self):
        # Try to remove a non existing label
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        res = self.query_master_and_wait("MATCH (n:A) REMOVE n:X RETURN n")
        self.env.assertEqual(res.labels_removed, 0)

        # make sure label 'X' wasn't added to the graph's schema
        labels = self.query_master_and_wait("CALL db.labels()").result_set[0][0]
        self.env.assertNotContains("X", labels)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_match_after_remove_label_and_with(self):
        # Regression for #3450: WITH commits the REMOVE, so a MATCH after it
        # sees the node without the removed label. Neither the label the
        # binder accumulated for the variable nor the one the planner had
        # already verified may survive the REMOVE.
        # the unlabeled MATCH must not be tightened to (a:A)
        unlabeled = [
            "MATCH (a:A) REMOVE a:A WITH a MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)",
            "MATCH (a:A) REMOVE a:A WITH * MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)",
            "MATCH (a:A) REMOVE a:A WITH a CALL { WITH a MATCH (a)-[:R]->(b) RETURN b } RETURN labels(a), labels(b)",
            "MATCH (a:A) CALL { WITH a REMOVE a:A } WITH a MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)",
            "MATCH (n:A) WITH n AS a, n AS c REMOVE c:A WITH a MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)",
        ]
        # the explicit :A must be checked, not taken as already verified
        labeled = [
            "MATCH (a:A), (b:B) REMOVE a:A WITH a, b MATCH (a:A)-[:R]->(b) RETURN labels(a), labels(b)",
            "MATCH (n:A), (b:B) WITH n AS a, n AS c, b REMOVE c:A WITH a, b MATCH (a:A)-[:R]->(b) RETURN labels(a), labels(b)",
        ]

        for q, expected in [(q, [[[], ['B']]]) for q in unlabeled] + [(q, []) for q in labeled]:
            self.query_master_and_wait("MATCH (n) DETACH DELETE n")
            self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
            res = self.query_master_and_wait(q)
            self.env.assertEqual(res.labels_removed, 1, message=q)
            self.env.assertEqual(res.result_set, expected, message=q)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_merge_after_remove_label_matches_existing(self):
        # A MERGE after REMOVE a:A (no WITH between) must match the edge that
        # exists, not be tightened to (a:A) and create a duplicate.
        q = "MATCH (a:A), (b:B) REMOVE a:A MERGE (a)-[:R]->(b) RETURN labels(a)"
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        res = self.query_master_and_wait(q)
        self.env.assertEqual(res.labels_removed, 1, message=q)
        self.env.assertEqual(res.relationships_created, 0, message=q)
        self.env.assertEqual(res.result_set, [[[]]], message=q)
        res = self.query_master_and_wait("MATCH ()-[r:R]->() RETURN count(r)")
        self.env.assertEqual(res.result_set, [[1]])

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_label_written_after_remove_survives_projection(self):
        # A label a CREATE, MERGE or MATCH puts on a variable after a REMOVE of
        # the same label is held by that variable: the WITH that commits the
        # REMOVE must not strip it, or a MERGE that writes it again is rejected
        # as a redeclaration.
        queries = [
            "MATCH (a:A) REMOVE a:A WITH a CREATE (b:A) WITH b MERGE (b:A)-[:R]->(c) RETURN labels(b)",
            "MATCH (a:A) REMOVE a:A WITH a MERGE (b:A) WITH b MERGE (b:A)-[:R]->(c) RETURN labels(b)",
        ]
        for q in queries:
            self.query_master_and_wait("MATCH (n) DETACH DELETE n")
            self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
            res = self.query_master_and_wait(q)
            self.env.assertEqual(res.labels_removed, 1, message=q)
            self.env.assertEqual(len(res.result_set), 1, message=q)
            self.env.assertContains("A", res.result_set[0][0], message=q)

        # SET n:A after the REMOVE gives the node the label again
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = "MATCH (a:A) REMOVE a:A SET a:A WITH a MERGE (a:A)-[:R]->(b) RETURN labels(a)"
        res = self.query_master_and_wait(q)
        self.env.assertEqual(res.result_set, [[["A"]]], message=q)

        # also when the projection in between already dropped it
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = "MATCH (a:A) REMOVE a:A WITH a SET a:A WITH a MERGE (a:A)-[:R]->(b) RETURN labels(a)"
        res = self.query_master_and_wait(q)
        self.env.assertEqual(res.result_set, [[["A"]]], message=q)

        # a SET on a variable whose projections kept no label entry makes
        # none: the other labels it holds are not redeclared
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A:B)-[:R]->(:B)")
        q = "MATCH (a:A:B) WITH a WITH a REMOVE a:A SET a:A MERGE (a:B)-[:R]->(b) RETURN labels(a)"
        res = self.query_master_and_wait(q)
        self.env.assertEqual(len(res.result_set), 1, message=q)

        # an explicit label the node lost is a redeclaration, not a MERGE
        # that creates a duplicate relationship
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = "MATCH (a:A), (b:B) REMOVE a:A MERGE (a:A)-[:R]->(b) RETURN labels(a)"
        try:
            self.query_master_and_wait(q)
            self.env.assertTrue(False, message=q)
        except ResponseError as e:
            self.env.assertContains("can't be redeclared", str(e), message=q)
        res = self.query_master_and_wait("MATCH ()-[r:R]->() RETURN count(r)")
        self.env.assertEqual(res.result_set, [[1]])

        # a SET in a FOREACH body that never runs gives nothing back
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = "MATCH (a:A), (b:B) REMOVE a:A FOREACH (i IN [] | SET a:A) WITH * MERGE (a:A)-[:R]->(b) RETURN labels(a)"
        try:
            self.query_master_and_wait(q)
            self.env.assertTrue(False, message=q)
        except ResponseError as e:
            self.env.assertContains("can't be redeclared", str(e), message=q)

        # a variable that really lost the label still cannot redeclare it
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = "MATCH (a:A) REMOVE a:A WITH a MERGE (a:A)-[:R]->(c) RETURN labels(a)"
        try:
            self.query_master_and_wait(q)
            self.env.assertTrue(False, message=q)
        except ResponseError as e:
            self.env.assertContains("can't be redeclared", str(e), message=q)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_comprehension_does_not_restore_removed_label(self):
        # A pattern comprehension may not match, so it is not a guarantee that
        # the variable holds the label again: the WITH still drops the removed
        # label and a MERGE that writes it is a redeclaration.
        self.query_master_and_wait("MATCH (n) DETACH DELETE n")
        self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
        q = ("MATCH (a:A) CALL { WITH a REMOVE a:A RETURN 0 AS x UNION ALL WITH a RETURN 1 AS x } "
             "WITH a, [(a:A)-[:Missing]->(x) | x] AS xs MERGE (a:A)-[:R]->(c) RETURN labels(a)")
        try:
            self.query_master_and_wait(q)
            self.env.assertTrue(False, message=q)
        except ResponseError as e:
            self.env.assertContains("can't be redeclared", str(e), message=q)

    def test_match_after_union_branch_removes_label(self):
        # A label a CALL {} UNION branch removed is gone for the clauses after
        # it, whichever branch ran.
        call = "CALL { WITH a REMOVE a:A RETURN 0 AS x UNION ALL WITH a RETURN 1 AS x }"
        row = [[], ['B']]
        cases = [
            # unlabeled MATCH must not be tightened to (a:A)
            (f"MATCH (a:A) {call} WITH a MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)", [row, row]),
            # the explicit :A must be checked, not taken as already verified
            (f"MATCH (a:A), (b:B) {call} WITH a, b MATCH (a:A)-[:R]->(b) RETURN labels(a), labels(b)", []),            # no WITH after the CALL: the next MATCH sees the node as it is now
            (f"MATCH (a:A), (b:B) {call} MATCH (a)-[:R]->(b) RETURN labels(a), labels(b)", [row, row]),
            (f"MATCH (a:A), (b:B) {call} MATCH (a:A)-[:R]->(b) RETURN labels(a), labels(b)", []),
        ]
        for q, expected in cases:
            self.query_master_and_wait("MATCH (n) DETACH DELETE n")
            self.query_master_and_wait("CREATE (:A)-[:R]->(:B)")
            res = self.query_master_and_wait(q)
            self.env.assertEqual(res.result_set, expected, message=q)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    def test_constraint_violation_rollback(self):
        # A unique-constraint violation raised inside _LabelNodes_Single must
        # cause a full rollback: no labels are permanently added to any node
        # that was processed before the violating node was reached.
        
        # Unique constraint on label C, property p.
        #self.master_graph.create_node_unique_constraint("X", "p")
        create_unique_node_constraint(self.master_graph, "X", "name", sync=True)
        wait_on_constraint(self.master_graph, "UNIQUE", "NODE", "X", "name")
        # wait for replica to activate constraint
        
        # Seed one node that already satisfies the constraint.
        self.query_master_and_wait("CREATE (:X {name: 1})")
        
        # Create several unlabelled nodes; one of them shares p=1 so that
        # when we try to bulk-label them all as C the constraint fires.
        self.query_master_and_wait("UNWIND [{name:2},{name:3},{name:1},{name:4}] AS d CREATE ({name: d.name})")
        
        try:
            # Attempt to assign label X to every unlabelled node.
            # The node with p=1 duplicates the existing :X node and must
            # trigger a constraint violation.
            self.query_master_and_wait("MATCH (n) WHERE NOT n:X SET n:X")
            self.env.assertTrue(False)
        except Exception as e:
            self.env.assertContains("constraint", str(e).lower())
        
        # Rollback must restore the graph to exactly one :X node.
        res = self.query_master_and_wait("MATCH (n:X) RETURN count(n)")
        self.env.assertEqual(res.result_set[0][0], 1)
        
        # The original seed node must still be intact.
        res = self.query_master_and_wait("MATCH (n:X {name: 1}) RETURN count(n)")
        self.env.assertEqual(res.result_set[0][0], 1)

        self.env.assertTrue(graph_eq(self.master_graph, self.replica_graph))

    #def test_failed_update_on_first_attempt(self):

