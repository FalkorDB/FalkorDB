import re
from common import *
from infra.env import uses_existing_service
from time import sleep

# With a `%`: every line of the report names the graph, and the logger reads the
# whole message as a printf format.
GRAPH_ID = "divergence_report_50%d"

# What the replica logs for a refused payload, one message per line of the
# report (src/divergence_guard.rs); group 1 is the line.
REPORT_LINE = re.compile(r"Diverged payload on '[^']*': (.*)$")


class testDivergenceReport(FlowTestsBase):
    """The log a replica leaves behind when it refuses an effect.

    A forced resync repairs the replica and destroys the evidence with it: the
    payload is freed when the command returns, the graph it would not apply to
    is replaced wholesale, and the master keeps no record of what it sent. So
    whatever the log says at that moment is all anyone will ever have, which
    makes the contents of these lines a behaviour worth testing rather than a
    formatting detail.
    """

    @classmethod
    def setup_class(cls):
        # replication timing doesn't play well with sanitizers
        if SANITIZER:
            pytest.skip("replication timing is unreliable under sanitizers")

        # Makes a replica writable, process-wide, and ends by making that
        # replica resync. On CI's shared services container that would
        # reconfigure replication for every other class in the cell, and on an
        # existing server (EXISTING_ENV) it would change someone's replica. This
        # check is also what makes tests/flow/test_matrix_split.py run the file
        # on a server of its own.
        if uses_existing_service():
            pytest.skip("needs a server of its own, not an existing one")

        cls.env, cls.db = Env(env='oss', useSlaves=True)

    def _wait_for_sync(self, replica, timeout=30):
        while timeout > 0:
            info = replica.execute_command("INFO", "replication")
            if isinstance(info, dict):
                up = info.get("master_link_status") == "up"
            else:
                up = "master_link_status:up" in str(info)
            if up:
                sleep(0.5)
                return
            sleep(0.5)
            timeout -= 0.5
        assert False, "replica never reached master_link_status:up"

    def _replica_log(self):
        with open(self.env.replica_log_path) as f:
            return f.read()

    @staticmethod
    def _report_finished(lines):
        """Whether `lines`, the report lines in log order, hold all of the first report.

           The replica logs a report one message per line: its size, the
           header, a line per record, and last the payload's bytes in hex
           (graph/src/effects/mod.rs, `EffectsPayload::describe`). So it is
           finished once the hex adds up to the size on its first line, or once
           it says the rest of the bytes are not shown.
        """
        texts = [m.group(1) for m in map(REPORT_LINE.search, lines) if m]
        if not texts:
            return False
        size = re.fullmatch(r"(\d+) bytes on the wire", texts[0])
        assert size, f"a report starts with its size, not: {texts[0]}"
        hex_digits = 0
        for text in texts[1:]:
            if re.fullmatch(r"\d+ bytes on the wire", text):
                break  # the next report's first line
            if text.endswith("more bytes not shown"):
                return True
            row = re.fullmatch(r"bytes\[0x[0-9a-f]+\] ([0-9a-f]+)", text)
            if row:
                hex_digits += len(row.group(1))
        return hex_digits == 2 * int(size.group(1))

    def _wait_for_report(self, since, timeout=15):
        """The report lines the replica logged *after* byte `since`, once the report is finished.

           The replica's log is cumulative across the tests in this class, so a
           report left by an earlier one would satisfy the wait immediately and
           every assertion afterwards would read the wrong payload. Passing the
           length of the log taken before the write is what keeps each case
           looking at its own report.

           Its first line is not enough either: the other lines are logged after
           it, and a read in between sees the header and none of the records.
        """
        lines = []
        while timeout > 0:
            lines = [l for l in self._replica_log()[since:].splitlines()
                     if "Diverged payload" in l]
            if self._report_finished(lines):
                return "\n".join(lines)
            sleep(0.5)
            timeout -= 0.5
        assert lines, "nothing was reported"
        assert False, "the report did not finish:\n" + "\n".join(lines)

    def _setup(self, seed=None):
        """A synced master/replica pair, on the effect path, optionally seeded.

           `seed` runs *before* the collision below, so the entities it makes
           exist on both sides: an update to a node created in the same commit
           folds into its CreateNode and would never surface as UpdateNode.
        """
        replica_con = self.env.getSlaveConnection()
        graph = self.db.select_graph(GRAPH_ID)
        # Nothing to force: v3 replicates every write as effects. `EFFECTS_THRESHOLD`
        # survives as a deprecated no-op — stored and echoed back by GRAPH.CONFIG,
        # never read for a decision — so setting it here would only look like it
        # mattered.
        self._wait_for_sync(replica_con)
        if seed is not None:
            graph.query(seed)
            self._wait_for_sync(replica_con)
        return graph, replica_con

    def _report(self, graph, replica_con, rogue, write):
        """Refuse one payload and return the lines the replica logged for it.

           The collision: the replica takes the next schema id for a name the
           master has never heard of, and the master's own new name then claims
           the same id, so its ADD_SCHEMA contradicts what this replica holds and
           the whole buffer is refused. **`write` therefore has to introduce a
           new label, type or attribute** — that is what collides. Which record
           fails does not matter: the report renders every record the payload
           decoded, which is why one collision shows the record under test.

           `write` is a query string, or a callable for a command.
        """
        replica_con.execute_command("CONFIG", "SET", "replica-read-only", "no")
        Graph(replica_con, GRAPH_ID).query(f"CREATE (:{rogue})")
        since = len(self._replica_log())
        if callable(write):
            write()
        else:
            graph.query(write)
        return self._wait_for_report(since)

    def _assert_record(self, blob, kind, *fragments):
        """The record is named, and its contents survived into the line.

           Both halves matter. The name alone would pass a rendering that
           dropped every field — and the fields are what someone matches against
           the query that ran on the master.
        """
        env = self.env
        line = next((l for l in blob.splitlines() if kind in l), None)
        assert line is not None, f"no {kind} record in:\n{blob}"
        if line is None:
            return
        for fragment in fragments:
            assert fragment in line

    # ------------------------------------------------------------------
    # The report's shape. Not per-record: these are properties of the log
    # itself, and they only need one payload to be true of.
    # ------------------------------------------------------------------

    def test01_the_report_carries_records_bytes_and_a_resync(self):
        env = self.env
        graph, replica_con = self._setup("CREATE (:Seed)")

        replica = Graph(replica_con, GRAPH_ID)
        assert replica.ro_query("MATCH (n) RETURN count(n)").result_set[0][0] == 1

        blob = self._report(graph, replica_con, "RogueShape",
                            "CREATE (:Diverges {marker: 'find 50%d me', n: 42})")

        # What it says: the record rendering is the half a reader compares
        # against the query that ran on the master.
        self._assert_record(blob, "CreateNode", "find 50%d me", "42")

        # What arrived: the bytes are the half that still works when the
        # decoding is the thing that is wrong.
        assert "bytes[0x0000] " in blob

        # Redis truncates a log message at LOG_MAX_LEN, silently. A line that
        # reaches it is a line being cut off with nothing to say so.
        too_long = [l for l in blob.splitlines() if len(l) > 1024]
        assert too_long == [], "log lines hit the redis truncation limit"

        # And the guard still did its job: the report is an addition to the
        # resync, not a replacement for it.
        log = self._replica_log()
        assert "Forced full resync" in log

        # Each of its lines names the graph as it is, `%` included.
        assert f"diverged from master applying GRAPH.EFFECT on graph '{GRAPH_ID}'" in log
        assert f"Diverged payload on '{GRAPH_ID}': " in blob
        assert f"after divergence detected on graph '{GRAPH_ID}'" in log

    # ------------------------------------------------------------------
    # One record kind each. Every kind renders through the same `{record:?}`,
    # but each carries different fields, and a field that stops rendering is
    # invisible in every other kind's line.
    # ------------------------------------------------------------------

    def test02_add_label(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueAddLabel",
                            "CREATE (:LabelUnderTest)")
        self._assert_record(blob, "AddLabel", "LabelUnderTest")

    def test03_add_rel_type(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueAddRel",
                            "CREATE (:RelSrc)-[:TYPE_UNDER_TEST]->(:RelDst)")
        self._assert_record(blob, "AddRelType", "TYPE_UNDER_TEST")

    def test04_add_attribute(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueAddAttr",
                            "CREATE (:AttrHolder {attr_under_test: 1})")
        self._assert_record(blob, "AddAttribute", "attr_under_test")

    def test05_create_node(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueCreateNode",
                            "CREATE (:CreatedNode {tag: 'created', k: 11})")
        self._assert_record(blob, "CreateNode", "created", "11")

    def test06_create_edge(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueCreateEdge",
                            "CREATE (:EdgeSrc)-[:EDGE_MADE {weight: 12}]->(:EdgeDst)")
        # `relation_id` and the endpoint columns are this record's own fields;
        # no other kind carries src/dst.
        self._assert_record(blob, "CreateEdge", "relation_id", "src", "dst", "12")

    def test07_update_node(self):
        graph, replica_con = self._setup("CREATE (:UpdSeed {k: 1})")
        blob = self._report(
            graph, replica_con, "RogueUpdNode",
            "MATCH (n:UpdSeed {k: 1}) SET n.updated_to = 'newvalue' CREATE (:UpdCollide)")
        self._assert_record(blob, "UpdateNode", "newvalue")

    def test08_update_edge(self):
        graph, replica_con = self._setup(
            "CREATE (:UeSrc)-[:UE_REL {w: 1}]->(:UeDst)")
        blob = self._report(
            graph, replica_con, "RogueUpdEdge",
            "MATCH ()-[r:UE_REL]->() SET r.w = 77 CREATE (:UeCollide)")
        self._assert_record(blob, "UpdateEdge", "relation_id", "77")

    def test09_set_labels(self):
        graph, replica_con = self._setup("CREATE (:SlSeed {k: 1})")
        # The label being set is itself new, so it is the collision.
        blob = self._report(graph, replica_con, "RogueSetLabels",
                            "MATCH (n:SlSeed {k: 1}) SET n:LabelAdded")
        self._assert_record(blob, "SetLabels", "labels")

    def test10_remove_labels(self):
        graph, replica_con = self._setup("CREATE (:RlSeed:LabelToDrop {k: 1})")
        blob = self._report(
            graph, replica_con, "RogueRemoveLabels",
            "MATCH (n:RlSeed {k: 1}) REMOVE n:LabelToDrop CREATE (:RlCollide)")
        self._assert_record(blob, "RemoveLabels", "labels")

    def test11_delete_node(self):
        graph, replica_con = self._setup("CREATE (:DnSeed {k: 1})")
        blob = self._report(
            graph, replica_con, "RogueDeleteNode",
            "MATCH (n:DnSeed {k: 1}) DELETE n CREATE (:DnCollide)")
        self._assert_record(blob, "DeleteNode", "ids")

    def test12_delete_edge(self):
        graph, replica_con = self._setup("CREATE (:DeSrc)-[:DE_REL]->(:DeDst)")
        blob = self._report(
            graph, replica_con, "RogueDeleteEdge",
            "MATCH ()-[r:DE_REL]->() DELETE r CREATE (:DeCollide)")
        self._assert_record(blob, "DeleteEdge", "relation_id", "src", "dst")

    def test13_create_index(self):
        graph, replica_con = self._setup()
        blob = self._report(graph, replica_con, "RogueCreateIdx",
                            "CREATE INDEX FOR (n:Indexed) ON (n.title)")
        self._assert_record(blob, "CreateIndex", "Indexed", "title")

    def test14_drop_index(self):
        graph, replica_con = self._setup(
            "CREATE INDEX FOR (n:DroppedIdx) ON (n.title)")
        # A drop introduces no schema, so the master's payload claims no id the
        # replica could already hold and the collision above cannot fire on one.
        # Dropping it on the replica first is what makes the master's drop
        # unapplicable there.
        replica_con.execute_command("CONFIG", "SET", "replica-read-only", "no")
        Graph(replica_con, GRAPH_ID).query(
            "DROP INDEX FOR (n:DroppedIdx) ON (n.title)")
        since = len(self._replica_log())
        graph.query("DROP INDEX FOR (n:DroppedIdx) ON (n.title)")
        blob = self._wait_for_report(since)
        self._assert_record(blob, "DropIndex", "DroppedIdx", "title")

    def test15_create_constraint(self):
        graph, replica_con = self._setup()
        con = self.env.getConnection()
        # MANDATORY rather than UNIQUE: UNIQUE is refused without a supporting
        # range index, and creating one first would spend the collision on the
        # index instead.
        blob = self._report(
            graph, replica_con, "RogueCreateCon",
            lambda: con.execute_command(
                "GRAPH.CONSTRAINT", "CREATE", GRAPH_ID,
                "MANDATORY", "NODE", "Constrained", "PROPERTIES", "1", "email"))
        # `status` is the field only a create carries, and the one thing v3
        # sends that C's v2 did not.
        self._assert_record(blob, "CreateConstraint", "Constrained", "email", "status")

    def test16_drop_constraint(self):
        graph, replica_con = self._setup()
        con = self.env.getConnection()
        con.execute_command(
            "GRAPH.CONSTRAINT", "CREATE", GRAPH_ID,
            "MANDATORY", "NODE", "Dropped", "PROPERTIES", "1", "gone")
        self._wait_for_sync(replica_con)

        # As in test14: the drop has to fail on the replica for its own reason.
        replica_con.execute_command("CONFIG", "SET", "replica-read-only", "no")
        replica_con.execute_command(
            "GRAPH.CONSTRAINT", "DROP", GRAPH_ID,
            "MANDATORY", "NODE", "Dropped", "PROPERTIES", "1", "gone")
        since = len(self._replica_log())
        con.execute_command(
            "GRAPH.CONSTRAINT", "DROP", GRAPH_ID,
            "MANDATORY", "NODE", "Dropped", "PROPERTIES", "1", "gone")
        blob = self._wait_for_report(since)
        # A drop mirrors the create *without* the status.
        self._assert_record(blob, "DropConstraint", "Dropped", "gone")

    def test17_a_report_is_read_only_once_it_is_finished(self):
        # What a CI run read when the wait ended at the report's first line:
        # the size, the header and three of its seven records, and no bytes.
        prefix = ("1:S 24 Dec 2026 17:58:44.167 # <module> "
                  "Diverged payload on 'divergence_report': ")
        read = [prefix + line for line in (
            "204 bytes on the wire",
            "v3, flags 0x00, 7 records, all of which decode",
            'record[0] AddLabel { id: 7, name: "EdgeSrc" }',
            'record[1] AddLabel { id: 8, name: "EdgeDst" }',
            'record[2] AddRelType { id: 1, name: "EDGE_MADE" }',
        )]
        assert not self._report_finished(read)

        # 40 bytes are two rows of hex: finished at the second, not the first.
        report = [prefix + line for line in (
            "40 bytes on the wire",
            "v3, flags 0x00, 1 records, all of which decode",
            "record[0] AddLabel { id: 0, name: \"L\" }",
            "bytes[0x0000] " + "ab" * 32,
            "bytes[0x0020] " + "cd" * 8,
        )]
        assert not self._report_finished(report[:-1])
        assert self._report_finished(report)
        # A payload over the byte limit (its rows cut short here) says the rest
        # are not shown.
        assert self._report_finished([
            prefix + "5000 bytes on the wire",
            prefix + "bytes[0x0000] " + "ab" * 32,
            prefix + "… 2952 more bytes not shown",
        ])
