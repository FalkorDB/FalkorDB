from common import *
from graph_utils import graph_eq
from constraint_utils import create_unique_node_constraint, wait_on_constraint

GRAPH_ID = "label_update"

class testLabelUpdate():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(env='oss', useSlaves=True)
        cls.master = cls.env.getConnection()
        cls.replica = cls.env.getSlaveConnection()
        cls.master_graph = Graph(cls.master, GRAPH_ID)
        cls.replica_graph = Graph(cls.replica, GRAPH_ID)

        # enable effects replication
        cls.db.config_set("EFFECTS_THRESHOLD", 0)

    def teardown_method(self):
        self.master_graph.delete()
        type(self).replica_graph = Graph(self.replica, GRAPH_ID)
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
        assert res.nodes_created == node_count

        # --- bulk ADD path ---
        res = self.query_master_and_wait("MATCH (n) SET n:L RETURN n")
        assert res.labels_added == 1
        # Every node must now carry label L
        res = self.query_master_and_wait("MATCH (n:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == node_count

        # --- bulk REMOVE path ---
        res = self.query_master_and_wait("MATCH (n:L) REMOVE n:L")
        assert res.labels_removed == node_count

        # No node should carry label L any longer
        res = self.query_master_and_wait("MATCH (n:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0

        assert graph_eq(self.master_graph, self.replica_graph)

    def test_same_label_multiple_set_remove(self):
        # A single query that touches the same label in multiple SET / REMOVE
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        # --- repeated SET of the same label ---
        # Three SET n:L clauses; the label must be recorded only once.
        res = self.query_master_and_wait(
            "MATCH (n:A) SET n:L WITH n SET n:L WITH n SET n:L RETURN n"
        )
        assert res.labels_added == 1

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 1
        
        # --- repeated REMOVE of the same label ---
        res = self.query_master_and_wait(
            "MATCH (n:A:L) REMOVE n:L WITH n REMOVE n:L RETURN n"
        )
        assert res.labels_removed == 1

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0
        
        # --- SET then REMOVE the same label within one query ---
        # Net effect on label M must be zero: it is added and immediately
        # removed
        self.query_master_and_wait("MATCH (n:A) SET n:L")   # give node L so query matches
        res = self.query_master_and_wait("MATCH (n:A:L) SET n:M WITH n REMOVE n:M RETURN n")
        assert res.labels_added == 1
        assert res.labels_removed == 1

        res = self.query_master_and_wait("MATCH (n:A:M) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0

        assert graph_eq(self.master_graph, self.replica_graph)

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
        assert res.labels_removed == 0

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 1

        # the replica must still see the label, both in labels() and via a
        # label scan — a stale RemoveLabels record would strip it there only
        res = Graph(self.replica, GRAPH_ID).ro_query("MATCH (n:A:L) RETURN labels(n)")
        assert len(res.result_set) == 1
        assert "L" in res.result_set[0][0]

        assert graph_eq(self.master_graph, self.replica_graph)

        # --- SET then REMOVE: the label is dropped ---
        res = self.query_master_and_wait("MATCH (n:A:L) SET n:L REMOVE n:L RETURN n")
        assert res.labels_removed == 1

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0

        # the node itself survives on the replica, it only lost the label
        res = Graph(self.replica, GRAPH_ID).ro_query("MATCH (n:A) RETURN labels(n)")
        assert len(res.result_set) == 1
        assert "L" not in res.result_set[0][0]

        assert graph_eq(self.master_graph, self.replica_graph)

    def test_redundant_label_set_remove(self):
        # A single query that touches the same label in multiple SET / REMOVE
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        # --- repeated SET of the same label ---
        # Three SET n:L clauses; the label must be recorded only once.
        res = self.query_master_and_wait("MATCH (n:A) SET n:L:L:L RETURN n")
        assert res.labels_added == 1

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 1
        
        # --- repeated REMOVE of the same label ---
        res = self.query_master_and_wait("MATCH (n:A:L) REMOVE n:L:L:L RETURN n")
        assert res.labels_removed == 1

        res = self.query_master_and_wait("MATCH (n:A:L) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0
        
        # --- SET then REMOVE the same label within one query ---
        # Net effect on label M must be zero: it is added and immediately
        # removed
        self.query_master_and_wait("MATCH (n:A) SET n:L")   # give node L so query matches

        res = self.query_master_and_wait( "MATCH (n:A:L) SET n:M:M:M WITH n REMOVE n:M:M:M RETURN n")
        assert res.labels_added == 1
        assert res.labels_removed == 1

        res = self.query_master_and_wait("MATCH (n:A:M) RETURN count(n) AS c")
        assert res.result_set[0][0] == 0

        assert graph_eq(self.master_graph, self.replica_graph)

    def test_remove_nonexisting_label(self):
        # Try to remove a non existing label
        self.query_master_and_wait("CREATE (:A {v: 1})")
        
        res = self.query_master_and_wait("MATCH (n:A) REMOVE n:X RETURN n")
        assert res.labels_removed == 0

        # make sure label 'X' wasn't added to the graph's schema
        labels = self.query_master_and_wait("CALL db.labels()").result_set[0][0]
        assert "X" not in labels

        assert graph_eq(self.master_graph, self.replica_graph)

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
            assert False
        except Exception as e:
            assert "constraint" in str(e).lower()
        
        # Rollback must restore the graph to exactly one :X node.
        res = self.query_master_and_wait("MATCH (n:X) RETURN count(n)")
        assert res.result_set[0][0] == 1
        
        # The original seed node must still be intact.
        res = self.query_master_and_wait("MATCH (n:X {name: 1}) RETURN count(n)")
        assert res.result_set[0][0] == 1

        assert graph_eq(self.master_graph, self.replica_graph)

    #def test_failed_update_on_first_attempt(self):

