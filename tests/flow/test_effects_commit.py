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
from graph_utils import graph_eq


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


class testEffects_04_OnlyDataIsCommitted(_EffectsBase):
    """A commit puts data in the graph, and only the names that data uses (#2946).

    A query names labels, types and property keys as it runs, for entities that may
    not exist (`OPTIONAL MATCH (n:Nope) SET n:L6`) or that it deletes again
    (`CREATE (a:A {p:1}) DELETE a`). Those names used to stay in the primary's
    schema. In the first case nothing told the replica, which numbered its next
    label differently from the primary, refused the next payload and resynced.

    Each commit now takes back the names no surviving entity uses, and a write that
    changed no data is not committed at all.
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
            # Nothing at all.
            "MATCH (n:Nope) CREATE (:X {px: 1})",
            "OPTIONAL MATCH (n:Nope) SET n.p6 = 1",
            # Names only.
            "OPTIONAL MATCH (n:Nope) SET n:L6",
            "OPTIONAL MATCH (n:Nope) SET n:L8:L9",
            # Entities created and deleted again.
            "CREATE (a:A {p:1}) DELETE a",
            "MERGE (a:M1 {p5:1}) DELETE a",
            "CREATE (a)-[:T1 {p4:1}]->(b) DELETE a, b",
            "MATCH (n:B) CREATE (n)-[r:T1 {p4:1}]->(n) DELETE r",
            # A property the node never had.
            "MATCH (n:B) SET n.p7 = null REMOVE n.p8",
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

    # query, the labels, relationship types and property keys it adds.
    # All of them but the last few hold a name whose entity is missing or gone.
    MIXED = [
        # The unused name comes in an earlier or a later segment than the data.
        ("OPTIONAL MATCH (n:Nope) SET n:U WITH 1 AS x CREATE (:C1 {c:1})", ["C1"], [], ["c"]),
        ("CREATE (:C1 {c:1}) WITH 1 AS x OPTIONAL MATCH (n:Nope) SET n:U", ["C1"], [], ["c"]),
        # In the same one, named before the names that are used: those move down.
        ("CREATE (a:U {u:1}), (:C1:C2 {c:1, d:2}) DELETE a", ["C1", "C2"], [], ["c", "d"]),
        ("MATCH (n:B) SET n:U:C1, n.u = null, n.c = 1 REMOVE n:U", ["C1"], [], ["c"]),
        # An edge deleted on its own, and by its node, of a type no edge has.
        ("CREATE (:C1)-[r:U {u:1}]->(:C2) DELETE r", ["C1", "C2"], [], []),
        ("CREATE (a)-[:U {u:1}]->(b) DETACH DELETE a WITH b CREATE (b)-[:T1]->(:C1)",
         ["C1"], ["T1"], []),
        # Named on a committed entity the query deletes, itself or by cascade.
        ("MATCH (n:B) SET n:U, n.u = 1 DETACH DELETE n", [], [], []),
        ("MATCH (n:B)-[e:E]->() SET e.u = 1 DETACH DELETE n", [], [], []),
        # The operators run again after a commit has moved the ids.
        ("UNWIND [1,2,3] AS i CALL { WITH i OPTIONAL MATCH (n:Nope) SET n:U "
         "WITH i AS j CREATE (:C1 {c:j}) RETURN j } RETURN count(j)", ["C1"], [], ["c"]),
        # Every name used: nothing to take back.
        ("CREATE (:C1 {c:1})-[:T1 {d:1}]->(:C2)", ["C1", "C2"], ["T1"], ["c", "d"]),
    ]

    def test02_only_names_in_use_are_committed(self):
        full_before = self.master.info()["sync_full"]
        failures_before = self.effect_failures()
        setups = {
            "edge": ["CREATE (:B {b:1})-[:E]->()"],
            # No relationship type at all.
            "node": ["CREATE (:B {b:1})"],
            # The first edge id taken is a freed one, the next is new.
            "freed": ["CREATE (:B {b:1})-[:E]->(), ()-[:E {b:2}]->()",
                      "MATCH ()-[e:E {b:2}]->() DELETE e"],
        }
        for setup, queries in setups.items():
            for i, (q, labels, types, keys) in enumerate(self.MIXED):
                name = f"effects_mixed_{setup}_{i}"
                m, r = Graph(self.master, name), Graph(self.replica, name)
                for setup_query in queries:
                    m.query(setup_query)
                before = self.dictionaries(m)
                m.query(q)
                after = self.dictionaries(m)
                # In id order: the names, their numbering and no gap.
                added = [a[0][0][len(b[0][0]):] for a, b in zip(after, before)]
                assert added == [labels, keys, types], q
                # The next write numbers its own names and ids from there.
                m.query("CREATE (:Z {z:1})-[:TZ]->(:B)")
                m.query("MATCH (n:Z) CREATE (n)-[:TZ]->(n)")
                self.wait_for_replica_offset()
                assert self.dictionaries(r) == self.dictionaries(m), q
                ids = ("MATCH (n) OPTIONAL MATCH (n)-[e]->(t) "
                       "RETURN id(n), labels(n), properties(n), id(e), type(e), id(t) "
                       "ORDER BY id(n), id(e)")
                assert r.ro_query(ids).result_set == m.ro_query(ids).result_set, q
                assert graph_eq(m, r), q
        assert self.effect_failures() == failures_before
        assert self.master.info()["sync_full"] == full_before

    # `{n}` rows of writes that name `U` and `u`, which nothing keeps, before the
    # names they do use: every commit moves those down. The operators resolve them
    # to ids once and go on with them for later rows.
    RENUMBERED = [
        # In a body that runs, and commits, once per batch of rows.
        "UNWIND range(1, {n}) AS i CALL {{ WITH i MERGE (a:U {{u:i}}) MERGE (x:C1 {{c:i}}) "
        "ON CREATE SET x:C2, x.d = i DELETE a RETURN x }} RETURN count(x)",
        "UNWIND range(1, {n}) AS i CALL {{ WITH i CREATE (a:U {{u:i}})-[:T1 {{u:i}}]->"
        "(x:C1:C2 {{c:i, d:i}}) DETACH DELETE a RETURN x }} RETURN count(x)",
        # Above such a body: the operator lives on while the body's commit
        # commits what it has staged so far.
        "UNWIND range(1, {n}) AS i CALL {{ WITH i CREATE (:X {{x:i}}) RETURN 1 AS one }} "
        "CREATE (a:U {{u:i}}), (x:C1:C2 {{c:i, d:i}}) DELETE a",
        "UNWIND range(1, {n}) AS i CALL {{ WITH i CREATE (:X {{x:i}}) RETURN 1 AS one }} "
        "CREATE (x:C1 {{c:i}}) SET x:U:C2, x.u = null, x.d = i REMOVE x:U",
        "UNWIND range(1, {n}) AS i CALL {{ WITH i CREATE (:X {{x:i}}) RETURN 1 AS one }} "
        "MERGE (x:C1 {{c:i}}) ON CREATE SET x:U:C2, x.u = null, x.d = i REMOVE x:U",
        "UNWIND range(1, {n}) AS i FOREACH (j IN [i] | CREATE (:X {{x:j}})) "
        "CREATE (a:U {{u:i}}), (x:C1:C2 {{c:i, d:i}}) DELETE a",
    ]

    def test03_ids_resolved_before_a_commit_are_not_used_after_it(self):
        failures_before = self.effect_failures()
        # More rows than two batches (of 1024) hold.
        n = 3000
        for i, q in enumerate(self.RENUMBERED):
            name = f"effects_renumbered_{i}"
            m, r = Graph(self.master, name), Graph(self.replica, name)
            m.query("CREATE (:B)")
            m.query(q.format(n=n))
            total = n * (n + 1) // 2
            for g in (m, r):
                if g is r:
                    self.wait_for_replica_offset()
                res = g.ro_query("MATCH (x:C1:C2) WHERE x.c = x.d AND size(keys(x)) = 2 "
                                 "RETURN count(x), sum(x.c)").result_set
                assert res == [[n, total]], (q, res)
                names = self.dictionaries(g)
                assert "U" not in names[0][0][0] and "u" not in names[1][0][0], (q, names)
        assert self.effect_failures() == failures_before

    def test04_a_deleted_entity_is_returned_without_its_names(self):
        # The compact reply names a label, a type and a key by its schema id, and
        # these have none: only deleted entities had them.
        g = Graph(self.master, "effects_return_deleted")
        g.query("CREATE (:B)")
        node = g.query("CREATE (a:A {p:1}) DELETE a RETURN a").result_set[0][0]
        assert (node.labels or [], node.properties) == ([], {})
        # An edge cannot go without a type.
        for q in ("CREATE (a)-[e:T {p:1}]->(b) DETACH DELETE a, b RETURN e",
                  "CREATE p=(a:A)-[:T {p:1}]->(b) DETACH DELETE a, b RETURN p"):
            assert g.query(q).result_set == [[None]], q
        # By name they are all still there.
        assert g.query("CREATE (a:A {p:1}) DELETE a WITH a "
                       "RETURN labels(a), a:A, a:B, a.p").result_set == [[["A"], True, False, 1]]
        assert g.query("CREATE (a)-[e:T {p:1}]->(b) DELETE e WITH e "
                       "RETURN type(e), e.p").result_set == [["T", 1]]
        # The verbose reply too: it writes them out.
        reply = self.master.execute_command(
            "GRAPH.QUERY", "effects_return_deleted", "CREATE (a:A {p:1}) DELETE a RETURN a")
        assert reply[1][0][0][1:] == [["labels", ["A"]], ["properties", [["p", 1]]]]
        assert self.dictionaries(g) == self.dictionaries(Graph(self.replica, "effects_return_deleted"))
