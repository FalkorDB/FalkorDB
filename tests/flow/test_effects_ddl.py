"""Effects -- schema DDL as effects: constraints and indexes announced,
converged, dropped, settled under races, and the indexes a query never named.

See `effects_common.py` for the shared fixture and why these are split.
"""

import time


from common import *
from constraint_utils import (create_mandatory_node_constraint, create_unique_node_constraint, drop_unique_node_constraint, list_constraints)
from index_utils import (create_edge_range_index, create_node_fulltext_index,
                         create_node_range_index, drop_node_range_index,
                         list_indicies, wait_for_indices_to_sync)

from effects_common import _EffectsBase


class testEffects_01_ConstraintAsEffect(_EffectsBase):
    """A constraint is announced as an effect, carrying its status.

    The announcement is of the *outcome*: the replica installs the status this
    node reached instead of validating on its own, because an independent scan
    runs at a different time against different interleavings and could
    legitimately disagree. v2 had no way to carry a status, so it replicated the
    command twice and let the replica read the repeat as an activation signal.

    MANDATORY constraints are used throughout: they need no supporting index,
    so the only thing the window contains is the constraint announcement.
    """

    GRAPH_ID = "effects_constraint"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT', 'GRAPH.CONSTRAINT')

    def test01_v3_announces_as_one_effect(self):
        self.set_effects_config()
        # under the 10_000-entity async threshold, so validation runs inline
        # and the status is already settled when the command returns — one
        # announcement, nothing to re-announce
        self.query_and_sync("CREATE (:Small {v: 1})")

        self.monitor_mark()
        create_mandatory_node_constraint(self.master_graph, 'Small', 'v')
        self.wait_for_constraint_settled(self.master_graph, 'Small')
        self.wait_for_replica_offset()
        window = self.monitor_mark()

        # Not just "one effect" — one effect that is the constraint. Counting
        # GRAPH.EFFECT lines cannot tell a constraint announcement from a node
        # create, so the opcode is what makes this an assertion about
        # constraints at all.
        # One announcement, and it already carries the settled status — there
        # is no UNDER CONSTRUCTION phase to observe when validation ran inline.
        assert self.constraint_announcements(window, self.GRAPH_ID) == [('MANDATORY', 'NODE', 'OPERATIONAL')]
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self.count_in(window, 'GRAPH.CONSTRAINT') == 0

        # the status the primary reached is the status the replica holds
        master_rows  = self.constraint_rows(self.master_graph,  'Small')
        replica_rows = self.wait_for_constraint_settled(self.replica_graph, 'Small')
        assert master_rows == [['MANDATORY', 'Small', ['v'], 'NODE', 'OPERATIONAL']]
        assert replica_rows == master_rows

    def test02_v3_announces_a_drop_as_an_effect(self):
        self.set_effects_config()
        # the constraint this test drops, held by both sides
        self.start_over()
        self.query_and_sync("CREATE (:Small {v: 1})")
        create_mandatory_node_constraint(self.master_graph, 'Small', 'v')
        held = [['MANDATORY', 'Small', ['v'], 'NODE', 'OPERATIONAL']]
        assert self.wait_for_constraint_settled(self.master_graph, 'Small') == held
        self.wait_for_replica_offset()
        assert self.wait_for_constraint_settled(self.replica_graph, 'Small') == held

        self.monitor_mark()
        self.master_graph.execute_command(
            "GRAPH.CONSTRAINT", "DROP", self.GRAPH_ID, "MANDATORY", "NODE",
            "Small", "PROPERTIES", 1, "v")
        self.wait_for_replica_offset()
        window = self.monitor_mark()

        assert self.leading_opcodes(window, self.GRAPH_ID) == ['DROP_CONSTRAINT']
        assert self.count_in(window, 'GRAPH.CONSTRAINT') == 0

        assert self.constraint_rows(self.master_graph, 'Small') == []
        assert self.constraint_rows(self.replica_graph, 'Small') == []

    def test03_a_failed_constraint_replicates_its_failure(self):
        # The status travels, so FAILED has to arrive as FAILED. A replica that
        # re-derived the status would reach the same answer here, which is
        # precisely why the interesting assertion is that it did not have to.
        self.set_effects_config()
        self.query_and_sync(
            "CREATE (:Dup {v: 1}), (:Dup {v: 1})")

        self.monitor_mark()
        create_unique_node_constraint(self.master_graph, 'Dup', 'v')
        self.wait_for_constraint_settled(self.master_graph, 'Dup')
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        assert self.count_in(window, 'GRAPH.CONSTRAINT') == 0
        # UNIQUE builds its supporting index first, so the window opens with a
        # CREATE_INDEX. What matters is that the failure is on the wire — the
        # replica installs FAILED because it was told, not because it re-ran a
        # scan and reached the same conclusion.
        assert self.constraint_announcements(window, self.GRAPH_ID) == [('UNIQUE', 'NODE', 'FAILED')]

        master_rows  = self.constraint_rows(self.master_graph,  'Dup')
        replica_rows = self.wait_for_constraint_settled(self.replica_graph, 'Dup')
        assert master_rows == [['UNIQUE', 'Dup', ['v'], 'NODE', 'FAILED']]
        assert replica_rows == master_rows

    def test04_a_type_registered_by_a_constraint_does_not_stick_to_deleted_edges(self):
        # #3244. A constraint on a relationship type nothing uses yet registers
        # the type — on the primary through the command, on the replica through
        # ADD_SCHEMA. Registering it used to leave the edge-x-type matrix one
        # column short, so the next edge delete failed to clear the edge's type
        # there, and the edge that reused its id read back with the old type.
        self.set_effects_config()
        key = "effects_type_width"
        master  = Graph(self.master,  key)
        replica = Graph(self.replica, key)
        master.query("CREATE (:N)-[:A]->(:N)")
        self.master.execute_command(
            "GRAPH.CONSTRAINT", "CREATE", key, "MANDATORY", "RELATIONSHIP",
            "B", "PROPERTIES", 1, "x")
        master.query("MATCH ()-[r]->() DELETE r")
        master.query("""MATCH (a), (b) WHERE id(a) = 0 AND id(b) = 1
                        CREATE (a)-[:C]->(b)""")
        self.wait_for_replica_offset()

        for g in (master, replica):
            assert g.ro_query("MATCH ()-[r]->() RETURN id(r), type(r)").result_set == [[0, 'C']]
            assert g.ro_query("MATCH ()-[r:A]->() RETURN count(r)").result_set == [[0]]


#-----------------------------------------------------------------------------
# 3. an asynchronously validated constraint is announced twice and converges
#-----------------------------------------------------------------------------


class testEffects_02_ConstraintConvergence(_EffectsBase):
    """Above the async threshold a constraint is announced twice — once UNDER
    CONSTRUCTION, once with the settled status — and the replica must end with
    exactly ONE constraint at the settled status.

    The second announcement comes from the module's own validation thread, not
    from the client's command, and the apply side upserts rather than inserts.
    Get either wrong and the replica ends with two constraints, or with one
    stuck at UNDER CONSTRUCTION forever.
    """

    GRAPH_ID = "effects_async_constraint"

    # > 10_000 entities of the label is what pushes validation off the main
    # thread in Graph::create_constraint. At or below it the status is settled
    # before the command returns and there is nothing to re-announce.
    BIG = 10_500

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT', 'GRAPH.CONSTRAINT')

    def test01_two_announcements_leave_exactly_one_constraint(self):
        self.set_effects_config()
        self.query_and_sync(
            f"UNWIND range(1, {self.BIG}) AS x CREATE (:Big {{v: x}})")
        self.assert_agree("MATCH (n:Big) RETURN count(n)", [[self.BIG]])

        self.monitor_mark()
        res = create_mandatory_node_constraint(self.master_graph, 'Big', 'v')
        # the command returns before validation finishes
        assert res == 'PENDING'

        master_rows  = self.wait_for_constraint_settled(self.master_graph,  'Big')
        replica_rows = self.wait_for_constraint_settled(self.replica_graph, 'Big')
        self.wait_for_replica_offset()
        window = self.monitor_mark()

        # The whole property, read off the wire: two announcements, the first
        # saying the constraint is still being built and the second saying it
        # is enforcing. Counting payloads would pass on any two effects;
        # checking the opcode would pass if both said OPERATIONAL, which is the
        # bug where the command announces a status it has not reached yet.
        #
        # MANDATORY needs no supporting index, so these two are the whole
        # window.
        assert self.constraint_announcements(window, self.GRAPH_ID) == [('MANDATORY', 'NODE', 'UNDER_CONSTRUCTION'),
             ('MANDATORY', 'NODE', 'OPERATIONAL')]
        assert self.count_in(window, 'GRAPH.EFFECT') == 2
        assert self.count_in(window, 'GRAPH.CONSTRAINT') == 0

        # the convergence property — one constraint, not two, at the settled
        # status and not stuck pending
        assert master_rows == [['MANDATORY', 'Big', ['v'], 'NODE', 'OPERATIONAL']]
        assert replica_rows == master_rows
        self.assert_agree(
            "CALL db.constraints() YIELD label WHERE label = 'Big' RETURN count(1)",
            [[1]])
        self.assert_agree(
            "CALL db.constraints() YIELD status RETURN count(1)", [[1]])

    def test02_re_announcement_does_not_duplicate_a_unique_constraint(self):
        # Same convergence, via UNIQUE — which also drags a supporting index
        # onto the wire ahead of the constraint, so the announcements are not
        # the only records in the window.
        self.set_effects_config()
        self.query_and_sync(
            f"UNWIND range(1, {self.BIG}) AS x CREATE (:BigU {{u: x}})")

        create_unique_node_constraint(self.master_graph, 'BigU', 'u')
        master_rows  = self.wait_for_constraint_settled(self.master_graph,  'BigU')
        replica_rows = self.wait_for_constraint_settled(self.replica_graph, 'BigU')

        assert master_rows == [['UNIQUE', 'BigU', ['u'], 'NODE', 'OPERATIONAL']]
        assert replica_rows == master_rows
        self.assert_agree(
            "CALL db.constraints() YIELD label WHERE label = 'BigU' RETURN count(1)",
            [[1]])

        # the constraint is enforced on the primary...
        try:
            self.master_graph.query("CREATE (:BigU {u: 1})")
            assert False
        except ResponseError as e:
            assert "unique constraint violation" in str(e)

        wait_for_indices_to_sync(self.master_graph)
        wait_for_indices_to_sync(self.replica_graph)
        self.assert_graph_eq()


#-----------------------------------------------------------------------------
# 5. an index, a constraint that depends on it, and the drops
#-----------------------------------------------------------------------------


class testEffects_04_IndexAndConstraint(_EffectsBase):
    """An index, a unique constraint that depends on it, and the drops — with
    db.indexes() and db.constraints() compared on both sides at every step.

    Only range indexes here: db.idx.fulltext.createNodeIndex is a no-op stub on
    this branch and would pin nothing.
    """

    GRAPH_ID = "effects_index_constraint"

    def _both_agree_on_schema(self):
        wait_for_indices_to_sync(self.master_graph)
        wait_for_indices_to_sync(self.replica_graph)
        m_idx = list_indicies(self.master_graph).result_set
        r_idx = list_indicies(self.replica_graph).result_set
        assert r_idx == m_idx
        m_con = list_constraints(self.master_graph)
        r_con = list_constraints(self.replica_graph)
        assert r_con == m_con
        return m_idx, m_con

    @classmethod
    def setup_class(cls):
        cls._setup()

    def test01_index_then_constraint_then_drops(self):
        self.query_and_sync(
            "CREATE (:Person {email: 'a@b.c', name: 'a'}), (:Person {email: 'd@e.f', name: 'd'})")

        # 1. the index alone
        create_node_range_index(self.master_graph, 'Person', 'email', sync=True)
        self.wait_for_replica_offset()
        idx, con = self._both_agree_on_schema()
        assert len(idx) == 1
        assert len(con) == 0

        # 2. a unique constraint that depends on that index
        create_unique_node_constraint(self.master_graph, 'Person', 'email')
        self.wait_for_constraint_settled(self.master_graph, 'Person')
        self.wait_for_constraint_settled(self.replica_graph, 'Person')
        self.wait_for_replica_offset()
        idx, con = self._both_agree_on_schema()
        assert len(idx) == 1
        assert len(con) == 1
        assert con[0].status == 'OPERATIONAL'

        # the index cannot be dropped while it supports the constraint, and
        # that refusal must leave both sides exactly as they were
        try:
            drop_node_range_index(self.master_graph, 'Person', 'email')
            assert False
        except ResponseError as e:
            assert "Index supports constraint" in str(e)
        self.wait_for_replica_offset()
        idx, con = self._both_agree_on_schema()
        assert len(idx) == 1
        assert len(con) == 1

        # 3. drop the constraint, then the index
        drop_unique_node_constraint(self.master_graph, 'Person', 'email')
        self.wait_for_replica_offset()
        idx, con = self._both_agree_on_schema()
        assert len(idx) == 1
        assert len(con) == 0

        drop_node_range_index(self.master_graph, 'Person', 'email')
        self.wait_for_replica_offset()
        idx, con = self._both_agree_on_schema()
        assert len(idx) == 0
        assert len(con) == 0

        self.assert_graph_eq()

    def test02_index_arrives_usable_not_merely_listed(self):
        # An index the replica lists but never populated would satisfy
        # db.indexes() and still answer queries wrongly. Compare the plan and
        # the answer, the way test_replication does.
        self.query_and_sync(
            "UNWIND range(1, 2000) AS i CREATE (:Doc {n: i, tag: 't' + (i % 7)})")
        create_node_range_index(self.master_graph, 'Doc', 'n', sync=True)
        self.wait_for_replica_offset()
        self._both_agree_on_schema()

        q = "MATCH (d:Doc {n: 1234}) RETURN d.tag"
        master_plan = str(self.master_graph.explain(q))
        assert "Index Scan" in master_plan
        # Every FalkorDB command carries Redis's `write` flag, GRAPH.EXPLAIN
        # included, so a read-only replica refuses it with READONLY. Lift the
        # flag only for the duration of the comparison — leaving the replica
        # writable would let a stray write hide a divergence.
        self.replica.config_set("slave-read-only", "no")
        try:
            replica_plan = str(self.replica_graph.explain(q))
        finally:
            self.replica.config_set("slave-read-only", "yes")
        assert replica_plan == master_plan
        self.assert_agree(q, [['t' + str(1234 % 7)]])

        # a range scan over the whole index, not just one key
        self.assert_agree(
            "MATCH (d:Doc) WHERE d.n > 1990 RETURN count(d), sum(d.n)",
            [[10, sum(range(1991, 2001))]])

        # and it keeps agreeing after the indexed values are mutated, including
        # a removal
        self.query_and_sync("MATCH (d:Doc) WHERE d.n <= 10 SET d.n = d.n + 100000")
        self.assert_agree("MATCH (d:Doc) WHERE d.n > 100000 RETURN count(d)", [[10]])
        self.query_and_sync("MATCH (d:Doc) WHERE d.n > 100000 SET d.n = NULL")
        self.assert_agree("MATCH (d:Doc) WHERE d.n > 100000 RETURN count(d)", [[0]])
        self.assert_agree("MATCH (d:Doc) RETURN count(d), count(d.n)", [[2000, 1990]])

        self.assert_graph_eq()


#-----------------------------------------------------------------------------
# 5b. *how* index DDL reaches the replica, not just whether it did
#-----------------------------------------------------------------------------


class testEffects_05_IndexDDLMechanism(_EffectsBase):
    """*How* index DDL reaches the replica, not just whether the state matches.

    The resulting index looks the same however it arrived, so a state-only
    assertion cannot tell an effect from a replayed query. These read the feed.
    v2 could not encode `OPTIONS {...}` at all and had to replicate the
    statement verbatim; v3 puts the evaluated map on the wire.
    """

    GRAPH_ID = "effects_index_ddl"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT', 'GRAPH.QUERY', 'graph.query')

    @staticmethod
    def _verbatim(window):
        return sum(1 for c in window if 'GRAPH.QUERY' in c.upper())

    def test01_create_and_drop_replicate_as_effects(self):
        self.set_effects_config()
        self.monitor_mark()
        self.master_graph.query("CREATE INDEX FOR (n:P) ON (n.name)")
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self._verbatim(window) == 0

        self.monitor_mark()
        self.master_graph.query("DROP INDEX FOR (n:P) ON (n.name)")
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self._verbatim(window) == 0
        assert list_indicies(self.replica_graph).result_set == list_indicies(self.master_graph).result_set

    def test03_a_multi_attribute_statement_crosses_as_one_statement(self):
        # Every other index statement in this suite names a single attribute, so
        # without this the record's attribute list is only ever exercised at
        # length one. A record that carried only the first attribute would leave
        # the replica with a narrower index and nothing anywhere to say so —
        # db.indexes() would still list a 'Multi' index, and it would still
        # answer queries, just not the ones about the second property.
        #
        # The list is per *statement*, not per attribute. C sends one record per
        # field and gets away with it because its index-level work is
        # idempotent; this engine refuses a second announcement for the same
        # label with "Can not override index configuration", so a per-field
        # regression here would not merely be chattier — it would fail to apply.
        self.set_effects_config()

        # Register the label and both attributes first, so the index statement's
        # own buffer is not led by the ADD_SCHEMA/ADD_ATTRIBUTE records that a
        # first mention would put in front of it.
        self.query_and_sync("CREATE (:Multi {first: 1, second: 2})")

        self.monitor_mark()
        self.master_graph.query("CREATE INDEX FOR (n:Multi) ON (n.first, n.second)")
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self._verbatim(window) == 0
        assert self.leading_opcodes(window, self.GRAPH_ID) == ['CREATE_INDEX']

        # Both attributes arrived, in the statement's order.
        q = ("CALL db.indexes() YIELD label, properties "
             "WHERE label = 'Multi' RETURN properties")
        self.assert_agree(q, [[['first', 'second']]])

        # The drop mirrors it. A drop able to name only one attribute would
        # leave a multi-attribute index undroppable over the wire, which is why
        # the two records carry the same lists or neither does.
        self.monitor_mark()
        self.master_graph.query("DROP INDEX FOR (n:Multi) ON (n.first, n.second)")
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self._verbatim(window) == 0
        assert self.leading_opcodes(window, self.GRAPH_ID) == ['DROP_INDEX']
        self.assert_agree(
            "CALL db.indexes() YIELD label WHERE label = 'Multi' RETURN count(*)",
            [[0]])

    def test02_options_ride_the_effect_and_survive(self):
        self.set_effects_config()
        self.monitor_mark()
        self.master_graph.query(
            "CREATE FULLTEXT INDEX FOR (n:D) ON (n.body) "
            "OPTIONS {language: 'german', stopwords: ['der', 'die']}")
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        # the case v2 had to send verbatim
        assert self.count_in(window, 'GRAPH.EFFECT') == 1
        assert self._verbatim(window) == 0

        # and the map itself round-tripped, rather than the replica falling back
        # to a default-configured fulltext index
        q = ("CALL db.indexes() YIELD label, language, stopwords "
             "WHERE label = 'D' RETURN language, stopwords")
        self.assert_agree(q, [['german', ['der', 'die']]])


class testEffects_06_ConstraintSettlingRaces(_EffectsBase):
    """What happens to a constraint left UNDER CONSTRUCTION when the settle is
    interrupted.

    Both tests need the gap between the two announcements to be wide enough to
    act inside, and use the same lever `testEffects_02_PromotedReplica`
    (test_effects_topology.py)
    documents: a UNIQUE constraint over three indexed properties of a million
    nodes sits there for roughly 400ms on a release build. MANDATORY will not
    do — its validation is a bare scan that settles in under 4ms even at that
    size.

    A constraint stranded UNDER CONSTRUCTION is unrecoverable, which is what
    makes these worth the setup cost: it never enforces, so the master accepts
    writes it should reject, and nothing can re-drive it because
    `GRAPH.CONSTRAINT CREATE` answers `Constraint already exists` from then on.
    """

    # With a `%`: the settling thread names the graph in the log, and the logger
    # reads the whole message as a printf format.
    GRAPH_ID = "effects_settling_races_50%d"

    N = 1_000_000
    PROPS = ('a', 'b', 'c')

    @classmethod
    def setup_class(cls):
        cls._setup()

    def _build(self):
        # An earlier test of the class may have left its graph, constraint and
        # all; a constraint cannot be created twice. These tests delete it with
        # GRAPH.DELETE, where `start_over` would send DEL.
        if self.master.exists(self.GRAPH_ID):
            self.master_graph.execute_command("GRAPH.DELETE", self.GRAPH_ID)
            self.wait_for_replica_offset()
        self.set_effects_config()
        props = ", ".join(f"{p}: x" for p in self.PROPS)
        self.query_and_sync(
            f"UNWIND range(1, {self.N}) AS x CREATE (:Huge {{{props}}})")
        for p in self.PROPS:
            create_node_range_index(self.master_graph, 'Huge', p)
        wait_for_indices_to_sync(self.master_graph)
        self.wait_for_replica_offset()

    def _create_pending(self):
        res = self.master_graph.execute_command(
            "GRAPH.CONSTRAINT", "CREATE", self.GRAPH_ID, "UNIQUE", "NODE",
            "Huge", "PROPERTIES", len(self.PROPS), *self.PROPS)
        assert res == 'PENDING'

    def test01_a_paused_escalation_is_retried_not_abandoned(self):
        # The settling thread has to become a writer to publish the outcome, and
        # `CLIENT PAUSE ... WRITE` refuses that escalation. It used to exit on the
        # refusal, stranding the constraint for the life of the process.
        self._build()
        self._create_pending()

        # Inside the validation window, so the escalation at the end of it is the
        # call that gets refused.
        self.master.execute_command("CLIENT", "PAUSE", 60_000, "WRITE")
        try:
            assert self.constraint_rows(self.master_graph, 'Huge') == [['UNIQUE', 'Huge', list(self.PROPS), 'NODE', 'UNDER CONSTRUCTION']], "the pause must land while the constraint is still building"

            # Lifted once the refusal is in the log, which names the graph as it
            # is: how long validation takes depends on the machine.
            refusal = f"constraint announcement on graph '{self.GRAPH_ID}' is deferred".encode()
            if self.replica_log_count(refusal) is None:
                time.sleep(3)  # this mode's log is not readable
            else:
                deadline = time.time() + 50
                while self.replica_log_count(refusal) == 0 and time.time() < deadline:
                    time.sleep(0.05)
                assert self.replica_log_count(refusal) == 1
        finally:
            self.master.execute_command("CLIENT", "UNPAUSE")

        # The next attempt settles it. The timeout is well past the time between
        # two attempts, so a failure here means it gave up rather than that it
        # was slow.
        settled = self.wait_for_constraint_settled(self.master_graph, 'Huge')
        assert settled == [['UNIQUE', 'Huge', list(self.PROPS), 'NODE', 'OPERATIONAL']]

        # And the replica hears the settled status, so the retry re-announces
        # rather than only fixing the master.
        self.wait_for_replica_offset()
        assert self.wait_for_constraint_settled(self.replica_graph, 'Huge') == settled

        # It really is enforcing now, not merely labelled OPERATIONAL.
        rejected = None
        try:
            self.master_graph.query("CREATE (:Huge {a: 1, b: 1, c: 1})")
        except Exception as e:
            rejected = str(e).lower()
        assert rejected is not None and "unique constraint violation" in rejected, f"a duplicate must be rejected, got {rejected!r}"

    def test02_a_drop_during_validation_is_not_resurrected(self):
        # `drop_constraint` has no UNDER CONSTRUCTION guard, and
        # `apply_constraint_validation_results` matches on the constraint id, so a
        # drop mid-validation makes the apply a silent no-op. The settling thread
        # then read "no constraint found" as OPERATIONAL and announced a CREATE,
        # leaving the replica enforcing a constraint the master did not have.
        self._build()
        self._create_pending()

        # Inside the window again.
        self.master_graph.execute_command(
            "GRAPH.CONSTRAINT", "DROP", self.GRAPH_ID, "UNIQUE", "NODE",
            "Huge", "PROPERTIES", len(self.PROPS), *self.PROPS)

        # Give the settling thread time to finish and announce if it is going to.
        # There is no state transition to poll for here — the assertion is that
        # nothing arrives — so this waits on the replication stream instead.
        for _ in range(40):
            self.wait_for_replica_offset()
            time.sleep(0.05)

        # Gone on both sides. Before the guard the replica held a UNIQUE
        # constraint at OPERATIONAL while the master held none.
        self.assert_agree(
            "CALL db.constraints() YIELD label RETURN count(1)", [[0]])

        # And the replica is not enforcing a constraint that no longer exists.
        # Checked through the master, because a replica refuses writes.
        self.master_graph.query("CREATE (:Huge {a: 1, b: 1, c: 1})")
        self.wait_for_replica_offset()
        # The 2 is the x=1 node from `_build` plus the one just created.
        #
        # This assertion has a recorded oddity, deliberately left in place. It
        # is observed failing as `[[1]] == [[2]]`, master short and replica
        # right: the master's probe returns 1 while the replica returns 2, so
        # the node the master just wrote is one the master itself cannot find.
        #
        # An earlier note here said every sighting was on a build with
        # `IdSpace::refuse_recycled` stubbed out. That correlation is dead --
        # it has now fired twice in CI on CLEAN builds, with that guard fully
        # intact (`id_space.rs:138`):
        #
        #   636173893  flow-release  / release-flow-svc  amd64
        #   af2120d80  flow-coverage / coverage-flow-svc amd64
        #   38ab02b9e  flow-coverage / coverage-flow-svc amd64
        #
        # In those three runs this class was named `testEffectsV3_06b_` and
        # then `testEffects_06b_ConstraintSettlingRaces`, and the file was
        # `test_effects_v3_ddl.py`; grepping a CI log for the current name
        # finds none of them.
        #
        # It is not deterministic either: re-running the second one passed
        # without a code change. Roughly 3 sightings in 30 CI runs of this
        # file, 0 in 4 serial local release runs. Every CI sighting is
        # services mode at parallelism 4; it has still never been seen with
        # this class running alone.
        #
        # Two things the third sighting adds, both observations rather than
        # mechanisms. It is now 2 of 3 on the COVERAGE lane specifically,
        # where instrumentation slows everything down -- which is the
        # direction a timing-sensitive race would lean, but three samples
        # cannot carry that claim. And it is the first sighting since `04f`
        # moved into this file, so the classes running before it are no
        # longer the same set as for the first two; given the dependency
        # below is the only condition under which this has ever been seen,
        # that change is a variable, not a constant. The same run passed
        # `test_effects_ddl.py` in both release lanes, amd64 and arm64.
        #
        # What it MEANS is still not established -- nobody has reproduced it on
        # demand, and no mechanism has been shown. Recorded as an observation
        # on purpose, because guessing at the mechanism here and writing the
        # guess down as a reason would send the next person after the wrong
        # thing.
        #
        # So: if this fails, you are looking at a known flake and not at your
        # own change -- check the two runs above first. And do not "fix" the
        # fact that it depends on the classes before it: that dependency is
        # still the only condition under which it has been seen, so it is
        # evidence, not a defect.
        self.assert_agree("MATCH (n:Huge {a: 1, b: 1}) RETURN count(n)", [[2]])


    def test03_deleting_the_graph_mid_validation_stops_the_settler(self):
        # `GraphUnregistered` is one of the two conditions that end the retry
        # loop rather than being waited out — waiting cannot bring a deleted
        # graph back, and the loop is otherwise unbounded, so getting this wrong
        # leaves a thread retrying against a graph nobody holds until the process
        # exits. The settler must also not resurrect the key by committing into
        # it after the delete.
        self._build()
        self._create_pending()

        # Inside the validation window.
        self.master_graph.execute_command("GRAPH.DELETE", self.GRAPH_ID)

        # Long enough for the settler to have finished and, if it were going to,
        # committed or announced.
        for _ in range(40):
            self.wait_for_replica_offset()
            time.sleep(0.05)

        # Gone on both sides and not recreated behind our backs.
        assert self.master.exists(self.GRAPH_ID) == 0
        assert self.replica.exists(self.GRAPH_ID) == 0

        # Both servers are still healthy — a panic in that thread would abort the
        # process, and the panic hook in module_init exits.
        assert self.master.ping() == True
        assert self.replica.ping() == True

        # And the pair still replicates, so nothing was left wedged.
        self.master_graph.query("CREATE (:After {v: 1})")
        self.wait_for_replica_offset()
        self.assert_agree("MATCH (n:After) RETURN count(n)", [[1]])


#-----------------------------------------------------------------------------
# 4f. The replica's indexes, for the schemas the query never named
#-----------------------------------------------------------------------------


class testEffects_03_ImplicitIndexes(_EffectsBase):
    """An update touches every index the entity belongs to, not the one the
    pattern matched on.

    `MATCH (n:A) SET n.x = 2` on an `(:A:B)` node has to leave **`:B`'s** index
    on `x` correct too, and the query never says `B`. Same for edges: an
    untyped `MATCH ()-[r]->() SET r.x = 2` has to leave `:R`'s index correct.

    The interesting half is the replica. The primary can see the entity and
    walk its own matrices; the replica only has the record. So these assert
    through the index rather than through a scan — a stale index does not
    return nothing, it returns the value the entity used to have, which a
    `count(*)` over a full scan would never notice.
    """

    GRAPH_ID = "effects_derived_indexes"

    @classmethod
    def setup_class(cls):
        cls._setup()

    def _assert_uses_index(self, q, op):
        # Otherwise the assertions below pass on a full scan and prove nothing
        # about index maintenance at all.
        #
        # **The primary only**, and that is a real limit rather than a
        # convenience: `GRAPH.EXPLAIN` is registered `write` (`src/lib.rs`, and
        # C registers it the same way), so a replica refuses it with "You can't
        # write against a read only replica" even though it plans rather than
        # executes. There is no way to read a replica's plan.
        #
        # So on the replica these tests assert the *answer*, and that the
        # answer matches the primary's — which is index-backed only to the
        # extent that the replica's planner makes the same choice, which is an
        # inference. `test04` closes that hole: a fulltext procedure reads the
        # index and nothing else, so there is no plan to infer about.
        assert op in str(self.master_graph.explain(q))

    def test01_a_second_label_index_the_query_never_mentioned(self):
        self.set_effects_config()
        create_node_range_index(self.master_graph, 'A', 'x', sync=True)
        create_node_range_index(self.master_graph, 'B', 'x', sync=True)
        self.wait_for_replica_offset()

        self.query_and_sync("CREATE (:A:B {x: 1}), (:A {x: 1}), (:B {x: 1})")

        by_b = "MATCH (n:B) WHERE n.x = $v RETURN count(n)"
        self._assert_uses_index(
            "MATCH (n:B) WHERE n.x = 1 RETURN count(n)", 'Node By Index Scan')
        self.assert_agree(by_b, [[2]], params={'v': 1})

        # only :A is named, and only the :A:B node and the :A node match
        res = self.query_and_sync("MATCH (n:A) SET n.x = 2")
        assert res.properties_set == 2

        # B's index has to have followed the :A:B node to its new value. The
        # sharp assertion is the second one: a stale index still holds x = 1,
        # so it answers this with 2 rather than 1.
        self.assert_agree(by_b, [[1]], params={'v': 2})
        self.assert_agree(by_b, [[1]], params={'v': 1})

        # and the index agrees with an unindexed read of the same thing
        self.assert_agree(
            "MATCH (n:B) RETURN n.x ORDER BY n.x", [[1], [2]])
        self.assert_graph_eq()

    def test02_an_edge_type_index_the_query_never_mentioned(self):
        # The reason UPDATE_EDGE carries its RelType: an untyped pattern still
        # has to leave the type-scoped index correct on the replica.
        self.set_effects_config()
        create_edge_range_index(self.master_graph, 'R', 'x', sync=True)
        self.wait_for_replica_offset()

        self.query_and_sync(
            """CREATE (a:EN {i: 1})-[:R {x: 1}]->(b:EN {i: 2}),
                      (b)-[:R {x: 1}]->(a)""")

        by_r = "MATCH ()-[r:R]->() WHERE r.x = $v RETURN count(r)"
        self._assert_uses_index(
            "MATCH ()-[r:R]->() WHERE r.x = 1 RETURN count(r)",
            'Edge By Index Scan')
        self.assert_agree(by_r, [[2]], params={'v': 1})

        # untyped — the query never says R
        res = self.query_and_sync("MATCH ()-[r]->() SET r.x = 2")
        assert res.properties_set == 2

        self.assert_agree(by_r, [[2]], params={'v': 2})
        self.assert_agree(by_r, [[0]], params={'v': 1})
        self.assert_agree(
            "MATCH ()-[r:R]->() RETURN r.x ORDER BY r.x", [[2], [2]])
        self.assert_graph_eq()

    def test03_two_edge_types_one_indexed(self):
        # The record splits by type, so the unindexed type must not drag the
        # indexed one's rows into its record — and the indexed type's index
        # must still see every row that belongs to it.
        self.set_effects_config()
        create_edge_range_index(self.master_graph, 'IX', 'x', sync=True)
        self.wait_for_replica_offset()

        self.query_and_sync(
            """UNWIND range(1, 20) AS i
               CREATE (a:TN {i: i})-[:IX {x: i}]->(b:TN {i: -i}),
                      (a)-[:NOIX {x: i}]->(b)""")
        self.assert_agree(
            "MATCH ()-[r:IX]->() WHERE r.x > 10 RETURN count(r)", [[10]])

        res = self.query_and_sync("MATCH ()-[r:IX|NOIX]->() SET r.x = r.x + 100")
        assert res.properties_set == 40

        self.assert_agree(
            "MATCH ()-[r:IX]->() WHERE r.x > 110 RETURN count(r)", [[10]])
        self.assert_agree(
            "MATCH ()-[r:IX]->() WHERE r.x <= 100 RETURN count(r)", [[0]])
        self.assert_agree(
            "MATCH ()-[r:NOIX]->() RETURN count(r), min(r.x), max(r.x)",
            [[20, 101, 120]])
        self.assert_graph_eq()


    def test04_the_replica_index_itself_answers(self):
        # The other three assert what the replica *returns*, which goes through
        # its planner, and a replica's plan cannot be read — GRAPH.EXPLAIN is a
        # `write` command on both engines. So they establish the answer is
        # right without establishing the index produced it.
        #
        # `db.idx.fulltext.queryNodes` has no such gap: it reads the fulltext
        # index directly. If the replica never added the :FB document when the
        # :FA half of the pattern was updated, this returns nothing, whatever
        # the planner would have preferred.
        self.set_effects_config()
        create_node_fulltext_index(self.master_graph, 'FA', 'body', sync=True)
        create_node_fulltext_index(self.master_graph, 'FB', 'body', sync=True)
        self.wait_for_replica_offset()

        self.query_and_sync("CREATE (:FA:FB {body: 'alpha'})")
        probe = ("CALL db.idx.fulltext.queryNodes('FB', $t) "
                 "YIELD node RETURN count(node)")
        self.assert_agree(probe, [[1]], params={'t': 'alpha'})

        # only :FA is named; :FB's index has to follow the same node
        res = self.query_and_sync("MATCH (n:FA) SET n.body = 'omega'")
        assert res.properties_set == 1

        self.assert_agree(probe, [[1]], params={'t': 'omega'})
        # and the old term is gone from it — a stale index still answers 'alpha'
        self.assert_agree(probe, [[0]], params={'t': 'alpha'})
        self.assert_graph_eq()

    def test05_deleting_a_node_clears_the_index_of_a_label_it_was_not_matched_by(self):
        """A deleted node leaves every label index it was in, not just the
        matched one.

        This is the half that cannot be re-derived. `delete_nodes` clears the
        label matrices, so by the time effects are built the node's labels are
        gone from the graph — they are captured during the delete as flat
        `(node, label)` pairs and regrouped per node by the emitter. If that
        capture or that regrouping dropped a label, the replica would keep
        serving a deleted node out of that label's index, and the node no
        longer exists to notice it with.

        Fulltext again, for the reason in `test04`: it reads the index directly,
        so the replica assertion does not depend on what its planner chose.
        """
        self.set_effects_config()
        create_node_fulltext_index(self.master_graph, 'DFA', 'body', sync=True)
        create_node_fulltext_index(self.master_graph, 'DFB', 'body', sync=True)
        self.wait_for_replica_offset()

        self.query_and_sync(
            "CREATE (:DFA:DFB {body: 'alpha'}), (:DFB {body: 'beta'})")
        probe = ("CALL db.idx.fulltext.queryNodes('DFB', $t) "
                 "YIELD node RETURN count(node)")
        self.assert_agree(probe, [[1]], params={'t': 'alpha'})

        # only :DFA is named
        res = self.query_and_sync("MATCH (n:DFA) DELETE n")
        assert res.nodes_deleted == 1

        # gone from :DFB's index too, and the :DFB-only node is untouched
        self.assert_agree(probe, [[0]], params={'t': 'alpha'})
        self.assert_agree(probe, [[1]], params={'t': 'beta'})
        self.assert_agree("MATCH (n:DFB) RETURN count(n)", [[1]])
        self.assert_graph_eq()


#-----------------------------------------------------------------------------
# 4g. a refused buffer takes its index DDL with it
#-----------------------------------------------------------------------------


class testEffects_07_RefusedBufferIndexDDL(_EffectsBase):
    """A `GRAPH.EFFECT` buffer that is refused must leave no index DDL behind
    (#3023).

    The index map is shared by every MVCC version, so a `CREATE_INDEX` applied
    before the refusing record used to survive the rollback that discarded
    everything else. Index DDL is now run only once the buffer has applied and
    validated.

    The payloads are captured off the replica's feed rather than encoded by
    hand: a statement run on a source graph whose schema numbering matches the
    target's, then spliced with a record that the target refuses — creating
    node 0, which is already live there.
    """

    GRAPH_ID = "effects_refused_ddl"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT')

    def _records_of(self, key, query):
        """The records of the single effect `query` produces on `key`, without
        the two header bytes."""
        self.monitor_mark()
        self.db.select_graph(key).query(query)
        self.wait_for_replica_offset()
        window = self.monitor_mark()
        payloads = self.effect_payloads(window, key)
        assert len(payloads) == 1
        raw = self.payload_bytes(payloads[0])
        assert raw[:2] == b"\x03\x00"
        return raw[2:]

    @staticmethod
    def _create_node_0():
        """`3 CREATE_NODE` of id 0, no labels and no attributes."""
        return (b"\x03\x00\x00\x00" + b"\x01\x00\x00\x00"   # opcode, count 1
                + b"\x00\x00" + b"\x00\x00"                 # no labels, no attrs
                + b"\x01\x00\x00\x00" + b"\x0c"             # one Range segment
                + (0).to_bytes(8, "little") + b"\x01")      # base 0, len 1

    def _refused(self, key, body):
        try:
            self.master.execute_command("GRAPH.EFFECT", key, b"\x03\x00" + body)
        except ResponseError as e:
            assert "already live" in str(e)
            return
        raise AssertionError("the buffer was accepted; it must be refused")

    @staticmethod
    def _indexes(key, graph):
        return list_indicies(graph.select_graph(key)).result_set

    def test01_a_refused_create_index_is_not_kept(self):
        src, dst = f"{self.GRAPH_ID}_c_src", f"{self.GRAPH_ID}_c_dst"
        for key in (src, dst):
            self.db.select_graph(key).query("CREATE (:A {zz: 1})")
        create = self._records_of(src, "CREATE INDEX FOR (n:A) ON (n.zz)")

        self._refused(dst, create + self._create_node_0())

        assert self._indexes(dst, self.db) == []
        # the graph still takes the same DDL, and indexes its node
        g = self.db.select_graph(dst)
        create_node_range_index(g, 'A', 'zz', sync=True)
        assert g.ro_query("MATCH (n:A) WHERE n.zz = 1 RETURN count(n)").result_set == [[1]]

    def test02_a_refused_drop_index_is_not_kept(self):
        src, dst = f"{self.GRAPH_ID}_d_src", f"{self.GRAPH_ID}_d_dst"
        for key in (src, dst):
            g = self.db.select_graph(key)
            g.query("CREATE (:A {zz: 1})")
            create_node_range_index(g, 'A', 'zz', sync=True)
        self.wait_for_replica_offset()
        before = self._indexes(dst, self.db)
        assert len(before) == 1
        drop = self._records_of(src, "DROP INDEX FOR (n:A) ON (n.zz)")

        self._refused(dst, drop + self._create_node_0())

        assert self._indexes(dst, self.db) == before
        assert (self.db.select_graph(dst).ro_query(
                    "MATCH (n:A) WHERE n.zz = 1 RETURN count(n)").result_set) == [[1]]

    def test03_an_accepted_buffer_indexes_what_it_created(self):
        # The DDL now runs after every other record, so an entity the buffer
        # creates is indexed whichever side of the CREATE_INDEX it sits on.
        seed = "CREATE (:F {body: 'seed'})"
        src_idx, src_node = f"{self.GRAPH_ID}_ok_idx", f"{self.GRAPH_ID}_ok_node"
        for key in (src_idx, src_node):
            self.db.select_graph(key).query(seed)
        create = self._records_of(
            src_idx, "CREATE FULLTEXT INDEX FOR (n:F) ON (n.body)")
        # Enough nodes that publishing the version takes measurable time: an
        # index populated from the committed graph *before* it is published
        # would miss every one of them.
        n = 50000
        node = self._records_of(
            src_node, f"UNWIND range(1, {n}) AS x CREATE (:F {{body: 'alpha'}})")

        probe = ("CALL db.idx.fulltext.queryNodes('F', $t) "
                 "YIELD node RETURN count(node)")
        for name, body in (("index_first", create + node),
                           ("node_first", node + create)):
            key = f"{self.GRAPH_ID}_ok_{name}"
            self.db.select_graph(key).query(seed)
            self.master.execute_command("GRAPH.EFFECT", key, b"\x03\x00" + body)
            g = self.db.select_graph(key)
            wait_for_indices_to_sync(g)
            assert len(self._indexes(key, self.db)) == 1
            for term, count in (('seed', 1), ('alpha', n)):
                assert g.ro_query(probe, {'t': term}).result_set == [[count]], f"{name}: '{term}' must be indexed"

    def _constraint_records(self, key):
        """The records of the effect of a UNIQUE constraint on `A(zz)` (the
        index it needs is created first, outside the window)."""
        g = self.db.select_graph(key)
        g.query("CREATE (:A {zz: 1, other: 1})")
        create_node_range_index(g, 'A', 'zz', sync=True)
        self.wait_for_replica_offset()
        self.monitor_mark()
        self.master.execute_command(
            "GRAPH.CONSTRAINT", "CREATE", key, "UNIQUE", "NODE", "A",
            "PROPERTIES", 1, "zz")
        self.wait_for_replica_offset()
        payloads = self.effect_payloads(self.monitor_mark(), key)
        assert len(payloads) == 1
        return self.payload_bytes(payloads[0])[2:]

    def _dst_with_two_range_fields(self, key):
        g = self.db.select_graph(key)
        g.query("CREATE (:A {zz: 1, other: 1})")
        create_node_range_index(g, 'A', 'zz', sync=True)
        create_node_range_index(g, 'A', 'other', sync=True)

    def test04_a_drop_is_judged_against_the_constraints_before_it(self):
        # DROP_INDEX A(zz), CREATE_INDEX A(zz), then a UNIQUE constraint on
        # A(zz). The drop is deferred past the constraint record, but the
        # constraint did not exist where the drop appeared: the buffer is valid.
        p = f"{self.GRAPH_ID}_u"
        dst = f"{p}_dst"
        self._dst_with_two_range_fields(dst)
        drop_src, create_src = f"{p}_drop", f"{p}_create"
        self.db.select_graph(drop_src).query("CREATE (:A {zz: 1, other: 1})")
        create_node_range_index(self.db.select_graph(drop_src), 'A', 'zz', sync=True)
        self.db.select_graph(create_src).query("CREATE (:A {zz: 1, other: 1})")
        self.wait_for_replica_offset()
        drop = self._records_of(drop_src, "DROP INDEX FOR (n:A) ON (n.zz)")
        create = self._records_of(create_src, "CREATE INDEX FOR (n:A) ON (n.zz)")
        uniq = self._constraint_records(f"{p}_uniq")

        self.master.execute_command(
            "GRAPH.EFFECT", dst, b"\x03\x00" + drop + create + uniq)

        assert len(list_constraints(self.db.select_graph(dst))) == 1
        rows = self._indexes(dst, self.db)
        assert len(rows) == 1
        assert 'zz' in str(rows)
        assert 'other' in str(rows)

    def test05_a_drop_that_a_constraint_before_it_protects_is_refused_whole(self):
        # The constraint first, then DROP_INDEX of its field: the drop is
        # refused at its position, and nothing the buffer carried stays.
        p = f"{self.GRAPH_ID}_p"
        dst = f"{p}_dst"
        self._dst_with_two_range_fields(dst)
        drop_src = f"{p}_drop"
        self.db.select_graph(drop_src).query("CREATE (:A {zz: 1, other: 1})")
        create_node_range_index(self.db.select_graph(drop_src), 'A', 'zz', sync=True)
        self.wait_for_replica_offset()
        drop = self._records_of(drop_src, "DROP INDEX FOR (n:A) ON (n.zz)")
        uniq = self._constraint_records(f"{p}_uniq")
        before = self._indexes(dst, self.db)

        try:
            self.master.execute_command(
                "GRAPH.EFFECT", dst, b"\x03\x00" + uniq + drop)
        except ResponseError as e:
            assert "supports constraint" in str(e)
        else:
            raise AssertionError("the buffer was accepted; it must be refused")
        assert self._indexes(dst, self.db) == before
        assert len(list_constraints(self.db.select_graph(dst))) == 0

    def test06_a_refused_later_statement_takes_the_earlier_ones_with_it(self):
        # CREATE FULLTEXT INDEX, then the same statement again: the second is
        # refused (already indexed). The buffer is refused whole, so the first
        # statement's index is gone with the version that carried it, and no
        # population is left waiting for it.
        p = f"{self.GRAPH_ID}_w"
        src, dst = f"{p}_src", f"{p}_dst"
        for key in (src, dst):
            self.db.select_graph(key).query("CREATE (:F {body: 'seed'})")
        create = self._records_of(src, "CREATE FULLTEXT INDEX FOR (n:F) ON (n.body)")

        try:
            self.master.execute_command(
                "GRAPH.EFFECT", dst, b"\x03\x00" + create + create)
        except ResponseError as e:
            assert "already indexed" in str(e)
        else:
            raise AssertionError("the buffer was accepted; it must be refused")

        assert self._indexes(dst, self.db) == []
        # and the graph still takes the statement, indexing what it holds
        g = self.db.select_graph(dst)
        self.master.execute_command("GRAPH.EFFECT", dst, b"\x03\x00" + create)
        wait_for_indices_to_sync(g)
        assert (g.ro_query("CALL db.idx.fulltext.queryNodes('F', 'seed') "
                           "YIELD node RETURN count(node)").result_set) == [[1]]

    def test07_a_refused_buffer_on_a_new_key_leaves_no_index(self):
        # As test06, but the target key did not exist: the buffer is its first
        # write. The records carry the schema too (ADD_SCHEMA F, ADD_ATTRIBUTE
        # body), as the source key is new as well.
        p = f"{self.GRAPH_ID}_n"
        src, dst = f"{p}_src", f"{p}_dst"
        create = self._records_of(src, "CREATE FULLTEXT INDEX FOR (n:F) ON (n.body)")

        try:
            self.master.execute_command(
                "GRAPH.EFFECT", dst, b"\x03\x00" + create + create)
        except ResponseError as e:
            assert "already indexed" in str(e)
        else:
            raise AssertionError("the buffer was accepted; it must be refused")

        g = self.db.select_graph(dst)
        assert self._indexes(dst, self.db) == []
        # the key takes the buffer once it is valid, and indexes what is
        # written afterwards
        self.master.execute_command("GRAPH.EFFECT", dst, b"\x03\x00" + create)
        wait_for_indices_to_sync(g)
        indexes = self._indexes(dst, self.db)
        assert len(indexes) == 1
        assert indexes[0][0] == 'F'
        g.query("CREATE (:F {body: 'late'})")
        assert (g.ro_query("CALL db.idx.fulltext.queryNodes('F', 'late') "
                           "YIELD node RETURN count(node)").result_set) == [[1]]

    def test08_a_refused_rebuild_leaves_the_published_index_working(self):
        # A second field on an indexed label rebuilds the label's index. When
        # the buffer is refused, the index the graph already has must be exactly
        # as it was: same fields, still OPERATIONAL, still answering.
        src, dst = f"{self.GRAPH_ID}_r_src", f"{self.GRAPH_ID}_r_dst"
        for key in (src, dst):
            g = self.db.select_graph(key)
            g.query("CREATE (:A {zz: 1, other: 2})")
            create_node_range_index(g, 'A', 'zz', sync=True)
        self.wait_for_replica_offset()
        before = self._indexes(dst, self.db)
        add = self._records_of(src, "CREATE INDEX FOR (n:A) ON (n.other)")

        self._refused(dst, add + self._create_node_0())

        assert self._indexes(dst, self.db) == before
        g = self.db.select_graph(dst)
        assert g.ro_query("MATCH (n:A) WHERE n.zz = 1 RETURN count(n)").result_set == [[1]]
        # a later accepted write still reaches the index
        g.query("CREATE (:A {zz: 1})")
        assert g.ro_query("MATCH (n:A) WHERE n.zz = 1 RETURN count(n)").result_set == [[2]]
        # and the same statement is accepted afterwards: nothing of the
        # refused attempt is left to collide with
        self.master.execute_command("GRAPH.EFFECT", dst, b"\x03\x00" + add)
        wait_for_indices_to_sync(g)
        assert 'other' in str(self._indexes(dst, self.db))
        assert g.ro_query("MATCH (n:A) WHERE n.other = 2 RETURN count(n)").result_set == [[1]]

    def test09_a_refused_fulltext_field_leaves_the_shared_spec_as_it_was(self):
        # A second Fulltext field on a label that already has a Fulltext index
        # shares the published RediSearch spec: the new field is registered in
        # it only when the version is published. When the buffer is refused, the
        # published index must be exactly as it was: the old field still
        # answers, and the refused one is neither listed nor searchable.
        src, dst = f"{self.GRAPH_ID}_ft_src", f"{self.GRAPH_ID}_ft_dst"
        for key in (src, dst):
            g = self.db.select_graph(key)
            g.query("CREATE (:F {a: 'alpha', b: 'bravo'})")
            create_node_fulltext_index(g, 'F', 'a', sync=True)
        self.wait_for_replica_offset()
        before = self._indexes(dst, self.db)
        add = self._records_of(src, "CREATE FULLTEXT INDEX FOR (n:F) ON (n.b)")

        self._refused(dst, add + self._create_node_0())

        g = self.db.select_graph(dst)
        probe = ("CALL db.idx.fulltext.queryNodes('F', $t) "
                 "YIELD node RETURN count(node)")
        assert self._indexes(dst, self.db) == before
        assert g.ro_query(probe, {'t': 'alpha'}).result_set == [[1]]
        assert g.ro_query(probe, {'t': 'bravo'}).result_set == [[0]]

        # the same statement is accepted afterwards, and both fields answer
        self.master.execute_command("GRAPH.EFFECT", dst, b"\x03\x00" + add)
        wait_for_indices_to_sync(g)
        assert sorted(self._indexes(dst, self.db)[0][1]) == ['a', 'b']
        assert g.ro_query(probe, {'t': 'alpha'}).result_set == [[1]]
        assert g.ro_query(probe, {'t': 'bravo'}).result_set == [[1]]
