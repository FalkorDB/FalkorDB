"""Effects -- what one commit carries, and what it must not leak.

Three properties of a commit rather than of an opcode: that a non-deterministic
write ships its *outcome* rather than its query, that a statement which fails
leaves no trace of the schema it began to introduce, and that an entity updated
and then deleted in the same statement reports the update while shipping only
the delete.

See `effects_common.py` for the shared fixture.
"""

from common import *

from effects_common import _EffectsBase


class testEffects_01_NonDeterministic(_EffectsBase):
    """`rand()`, `timestamp()` and friends evaluated once, on the primary.

    It used to be that these had to *force* effects, because a cheap write
    would otherwise replay the query and the two sides would evaluate `rand()`
    separately. Effects are now the only mechanism, so the hazard is gone --
    but a regression that reintroduced query replay would show up here first.
    """

    GRAPH_ID = "effects_nondeterministic"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT')
        # Discard anything setup put on the wire so the first test's window
        # starts empty and `assert_effect_emitted` counts only what it wrote.
        cls.monitor_mark()

    def test01_create_node_with_random_and_timestamp(self):
        q = "CREATE ({r:rand(), t:timestamp()})"
        res = self.query_and_sync(q)
        assert res.nodes_created == 1
        assert res.properties_set == 2

        self.assert_effect_emitted()
        self.assert_graph_eq()

    def test02_non_deterministic_queries(self):
        """A non deterministic query still replicates correctly.

        It used to be the case that these had to *force* effects, because a
        cheap write would otherwise replay the query and the two sides would
        evaluate `rand()` or `date()` separately. Effects are now the only
        mechanism, so the hazard is gone — but the queries are still worth
        replicating and comparing.
        """

        self.env.flush()        # clean slate

        type(self).master_graph  = Graph(self.master, self.GRAPH_ID)
        type(self).replica_graph = Graph(self.replica, self.GRAPH_ID)

        # each of the following queries contains a non deterministic element
        queries = [
            "WITH date()                  AS x CREATE ()",
            "WITH rand()                  AS x CREATE ()",
            "WITH timestamp()             AS x CREATE ()",
            "WITH localtime()             AS x CREATE ()",
            "WITH randomuuid()            AS x CREATE ()",
            "WITH localdatetime()         AS x CREATE ()",
            "WITH date.transaction()      AS x CREATE ()",
            "WITH localtime.transaction() AS x CREATE ()",

            "CREATE ({v:date()})",
            "CREATE ({v:rand()})",
            "CREATE ({v:timestamp()})",
            "CREATE ({v:localtime()})",
            "CREATE ({v:randomuuid()})",
            "CREATE ({v:localdatetime()})",
            "CREATE ({v:date.transaction()})",
            "CREATE ({v:localtime.transaction()})",

            # duplicated query for DB internal execution-plan cache utilization
            "CREATE ({v:date()})",
            "CREATE ({v:rand()})",
            "CREATE ({v:timestamp()})",
            "CREATE ({v:localtime()})",
            "CREATE ({v:randomuuid()})",
            "CREATE ({v:localdatetime()})",
            "CREATE ({v:date.transaction()})",
            "CREATE ({v:localtime.transaction()})",
            ]

        for q in queries:
            self.master_graph.query(q)

            # although effects are disabled
            # we're still expecting replication to use effect
            self.assert_effect_emitted()

        # make sure graphs are the same!
        self.wait_for_replica_offset()
        self.assert_graph_eq()


class testEffects_02_SchemaRollback(_EffectsBase):
    """A statement that introduces a schema and then fails leaves none behind.

    The schema is created before the clause that raises, so this is about what
    the rollback undoes locally *and* what it declines to put on the wire.
    """

    GRAPH_ID = "effects_schema_rollback"

    @classmethod
    def setup_class(cls):
        cls._setup()

    def test01_schema_replication(self):
        """
        Make sure a query which introduces a new schema
        but fails doesn't replicate the schema creation
        and removes the schema
        """

        # clean slate
        self.env.flush()

        # replicate via effects

        type(self).master_graph  = Graph(self.master, self.GRAPH_ID)
        type(self).replica_graph = Graph(self.replica, self.GRAPH_ID)

        # create a new node schame 'A' mapped to schema id 0
        q = "CREATE (a:A) RETURN a / 0"
        try:
            self.master_graph.query (q)
            # we shouldn't be here
            assert False
        except Exception:
            # as expected
            pass

        # graph should remain empty
        q = "CALL db.labels()"
        res = self.master_graph.ro_query(q).result_set
        assert len(res) == 0

        # try to create a second label
        q = "CREATE (b:B)"
        #res = self.master_graph.query (q)
        res = self.query_and_sync(q)
        assert res.labels_added == 1

        q = "CALL db.meta.stats()"
        master_stats  = self.master_graph.ro_query  (q).result_set
        replica_stats = self.replica_graph.ro_query (q).result_set

        assert master_stats == replica_stats


class testEffects_03_UpdateThenDelete(_EffectsBase):
    """An entity updated and deleted by the same statement."""

    GRAPH_ID = "effects_update_then_delete"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT')
        # Discard anything setup put on the wire so the first test's window
        # starts empty and `assert_effect_emitted` counts only what it wrote.
        cls.monitor_mark()

    def test01_update_then_delete_in_one_transaction(self):
        # An entity updated and deleted by the same query. The update is not
        # part of the payload — the replica has no entity to apply it to, and
        # the DELETE record puts it in the same place anyway.
        #
        # Two things are asserted here that unit tests cannot both reach. The
        # cascade form (`DELETE n`, taking its edges with it) only removes the
        # edge inside `commit`, via `delete_implicit_edges`, so it needs a real
        # graph. And `Properties set` must stay 1: the SET did happen, and
        # suppressing the update at the source rather than in the payload would
        # silently change what the query reports — the node form has always
        # reported 1, and the edge forms have to agree with it.
        #
        # Without the payload filter, `digest_updates` reads the type of an
        # edge `commit` has already cleared, and the ordinary accessor panics:
        # the master goes down on an ordinary query.
        self.monitor_mark()

        # A label per case: an earlier case leaves its endpoint behind, and a
        # shared label would make the node case match that leftover too.
        cases = [
            ("UDa", "MATCH (:UDa)-[e:UDR]->() SET e.x = 1 DELETE e",         "explicit edge"),
            ("UDb", "MATCH (n:UDb)-[e:UDR]->() SET e.x = 1 DELETE n",        "cascade"),
            ("UDc", "MATCH (n:UDc)-[e:UDR]->() SET e.x = 1 DETACH DELETE n", "detach"),
            ("UDd", "MATCH (n:UDd) SET n.x = 1 DELETE n",                    "node"),
        ]

        for label, q, name in cases:
            self.query_and_sync(f"CREATE (:{label})-[:UDR]->(:UDB)")
            res = self.query_and_sync(q)

            # The SET ran. What the payload carries is a separate question.
            assert res.properties_set == 1, name

            self.assert_effect_emitted()
            self.assert_graph_eq()

            # And the master is still here — this is the regression.
            assert self.master.ping() == True, name

        # Neither engine kept a trace of the deleted entities.
        for g in (self.master_graph, self.replica_graph):
            assert g.ro_query("MATCH ()-[e:UDR]->() RETURN count(e)").result_set[0][0] == 0
            for label in ("UDb", "UDc", "UDd"):
                assert g.ro_query(f"MATCH (n:{label}) RETURN count(n)").result_set[0][0] == 0


class testEffects_04_SchemaOnlyWrite(_EffectsBase):
    """A write that leaves the data as it found it is not committed.

    `OPTIONAL MATCH (n:Nope) SET n:L6` touches no entity, but resolving `L6`
    registers it in the query's private version. That version used to be
    published, so the primary's dictionary grew, while the write built no
    payload (it reported `Labels added: 1` and changed no entity), so nothing
    reached the replica or the AOF. The next payload's `ADD_SCHEMA` then
    numbered its label past the one the replica never saw, and the replica
    refused it and forced a full resync (#2946).

    A write that creates entities and deletes them again (`CREATE (a:A {p:1})
    DELETE a`) also changes no data, though it registers `A` and `p` and takes
    an id. Such writes now publish nothing and ship nothing, so both sides keep
    the dictionaries and ids they had. A write that does change data commits
    with every name it registered, and its payload announces them all.
    """

    GRAPH_ID = "effects_schema_only"

    @classmethod
    def setup_class(cls):
        cls._setup()
        cls.start_monitor('GRAPH.EFFECT')
        cls.monitor_mark()

    def dictionaries(self, graph):
        return (
            graph.ro_query("CALL db.labels() YIELD label "
                           "RETURN collect(label)").result_set,
            graph.ro_query("CALL db.propertyKeys() YIELD propertyKey "
                           "RETURN collect(propertyKey)").result_set,
            graph.ro_query("CALL db.relationshipTypes() YIELD relationshipType "
                           "RETURN collect(relationshipType)").result_set,
        )

    def graph_version(self, command, q):
        """The `Graph version` statistic of `command q` on the primary."""
        stats = self.master.execute_command(command, self.GRAPH_ID, q)[-1]
        for line in stats:
            line = line.decode() if isinstance(line, bytes) else line
            if line.startswith("Graph version: "):
                return int(line.split(": ")[1])
        raise AssertionError(f"no Graph version in {stats}")

    def test01_write_that_changes_no_data_commits_nothing(self):
        full_before = self.master.info()["sync_full"]
        diverged_before = self.replica_log_diverged()
        failures_before = self.effect_failures()

        # A write that changes data, so the graph exists on both sides.
        self.query_and_sync("CREATE (:B {q:2})")
        self.assert_effect_emitted(count=1)
        before = self.dictionaries(self.master_graph)

        # Each registers names, or takes ids, and leaves the data as it was.
        unchanged = [
            # Names only.
            "OPTIONAL MATCH (n:Nope) SET n:L6",
            "OPTIONAL MATCH (n:Nope) SET n:L8:L9",
            # Entities created and deleted again.
            "CREATE (a:A {p:1}) DELETE a",
            "MERGE (a:M1 {p5:1}) DELETE a",
            "CREATE (a)-[:T1 {p4:1}]->(b) DELETE a, b",
            # A label added and removed again on a committed node.
            "MATCH (n:B) SET n:Tmp REMOVE n:Tmp",
        ]
        for q in unchanged:
            # No new version: the write reports the one it read, and it is
            # still the committed one afterwards.
            committed = self.graph_version("GRAPH.RO_QUERY", "RETURN 1")
            assert self.graph_version("GRAPH.QUERY", q) == committed, q
            assert self.graph_version("GRAPH.RO_QUERY", "RETURN 1") == committed, q
            res = self.query_and_sync(q)
            assert res.labels_added == 0, q
            # Nothing shipped, and the primary kept no trace of the names.
            self.assert_effect_emitted(count=0)
            assert self.dictionaries(self.master_graph) == before, q

        # A write that does nothing at all, schema included, is published as
        # before (a new version of the same data) and ships nothing.
        no_op = [
            "OPTIONAL MATCH (n:Nope) SET n.p6 = 1",
            "MATCH (n:Nope) CREATE (:X {px: 1})",
        ]
        for q in no_op:
            committed = self.graph_version("GRAPH.RO_QUERY", "RETURN 1")
            assert self.graph_version("GRAPH.QUERY", q) == committed + 1, q
            self.wait_for_replica_offset()
            self.assert_effect_emitted(count=0)
            assert self.dictionaries(self.master_graph) == before, q

        self.query_and_sync("CREATE (:K4)-[:T2]->()")

        # The replica applied every payload: no refusal, no resync.
        assert self.effect_failures() == failures_before
        assert self.master.info()["sync_full"] == full_before
        diverged = self.replica_log_diverged()
        if diverged is not None:
            assert diverged == diverged_before

        # No discarded write took an id, a label, a key or a type.
        self.assert_graph_eq()
        self.assert_agree(
            "MATCH (n) RETURN id(n), labels(n), properties(n) ORDER BY id(n)",
            [[0, ["B"], {"q": 2}], [1, ["K4"], {}], [2, [], {}]])
        self.assert_agree(
            "MATCH ()-[e]->() RETURN id(e), type(e)", [[0, "T2"]])
        self.assert_agree(
            "CALL db.labels() YIELD label RETURN collect(label)",
            [[["B", "K4"]]])
        self.assert_agree(
            "CALL db.propertyKeys() YIELD propertyKey RETURN collect(propertyKey)",
            [[["q"]]])
        self.assert_agree(
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN collect(relationshipType)",
            [[["T2"]]])

    def test02_schema_only_segment_before_a_write(self):
        # The same name registration in the first segment of a query whose
        # later segment does write. The query commits, `L7` with it, so its
        # payload has to announce `L7` as well as `C`: the first segment built
        # no payload, and must not move the schema baseline past `L7`.
        self.monitor_mark()     # drop the earlier test's payloads
        full_before = self.master.info()["sync_full"]
        failures_before = self.effect_failures()

        self.query_and_sync(
            "OPTIONAL MATCH (n:Nope) SET n:L7 WITH 1 AS x CREATE (:C {r:1})")
        self.assert_effect_emitted(count=1)
        self.query_and_sync("CREATE (:D)")

        assert self.effect_failures() == failures_before
        assert self.master.info()["sync_full"] == full_before
        self.assert_graph_eq()
        self.assert_agree(
            "CALL db.labels() YIELD label RETURN collect(label)",
            [[["B", "K4", "L7", "C", "D"]]])
        self.assert_agree(
            "MATCH (n:C) RETURN id(n), n.r", [[3, 1]])

    def test03_schema_only_segment_after_a_write(self):
        # The mirror of test02: the names come in the last segment, after the
        # one that wrote. That segment has no effect of its own, but the query
        # commits with `L10`, so the payload has to announce it as well.
        self.monitor_mark()     # drop the earlier test's payloads
        full_before = self.master.info()["sync_full"]
        failures_before = self.effect_failures()

        self.query_and_sync(
            "CREATE (:E) WITH 1 AS x OPTIONAL MATCH (n:Nope) SET n:L10")
        self.assert_effect_emitted(count=1)
        self.query_and_sync("CREATE (:F)")

        assert self.effect_failures() == failures_before
        assert self.master.info()["sync_full"] == full_before
        self.assert_graph_eq()
        self.assert_agree(
            "CALL db.labels() YIELD label RETURN collect(label)",
            [[["B", "K4", "L7", "C", "D", "E", "L10", "F"]]])
