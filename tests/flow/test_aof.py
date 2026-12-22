from common import *
from time import sleep

GRAPH_ID = "aof_replay"


class testAOFReplay():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(enableDebugCommand=True)
        cls.conn = cls.env.getConnection()

    def teardown_method(self):
        # Leave AOF off for whatever runs next in this environment.
        try:
            self.conn.config_set("appendonly", "no")
        except Exception:
            pass
        self.conn.flushall()

    def _wait_for_aof_rewrite(self, timeout=30):
        # Turning AOF on kicks off a background rewrite. Writes issued while it runs
        # still land in the incr file, but waiting keeps the test deterministic.
        while timeout > 0:
            if self.conn.info("persistence").get("aof_rewrite_in_progress", 0) == 0:
                return
            sleep(0.1)
            timeout -= 0.1
        raise RuntimeError("AOF rewrite did not finish in time")

    def test01_verbatim_query_survives_aof_replay(self):
        # AOF replay drives a fake client that carries CLIENT_DENY_BLOCKING but *not*
        # CLIENT_MASTER, so REPLICATED is not set for it. The write path used to guard
        # on MULTI || REPLICATED only, so that client took the blocking path — and
        # Redis asserts `(fakeClient->flags & CLIENT_BLOCKED) == 0` (aof.c) while
        # loading, killing the server with SIGSEGV. Any AOF-enabled server therefore
        # failed to restart (#2421).
        #
        # The crash needs a *verbatim* GRAPH.QUERY in the AOF. At the 300us default for
        # EFFECTS_THRESHOLD, whether a write replicates verbatim or as GRAPH.EFFECT
        # depends on timing, so push the threshold up to pin the verbatim branch.
        self.db.config_set("EFFECTS_THRESHOLD", 999999)

        # Start from a known-empty AOF. In CI this environment may be a container shared
        # with earlier test classes in the same matrix cell, and DEBUG LOADAOF replays
        # the *whole* AOF — so without this the replay would also re-apply their
        # commands. FLUSHALL clears the data, and toggling appendonly off then on starts
        # a fresh AOF sequence whose base is that empty dataset, bounding the replay
        # below to the two writes this test makes.
        self.conn.flushall()
        self.conn.config_set("appendonly", "no")
        self.conn.config_set("appendonly", "yes")
        self._wait_for_aof_rewrite()

        graph = self.db.select_graph(GRAPH_ID)
        graph.query("CREATE (:P {n:1})")
        graph.query("CREATE (:P {n:2})")

        # DEBUG LOADAOF empties the dataset and replays the AOF in-process, driving the
        # same fake loading client a restart would — it reproduces the crash exactly
        # (verified: SIGSEGV, aof.c:1692) without needing to stop the server.
        #
        # Deliberately not a plain restartAndReload(): it calls BGREWRITEAOF first,
        # and with aof-use-rdb-preamble on (the default) the rewritten AOF is an RDB
        # preamble, so the graph returns via RDB load and the command is never
        # replayed. Such a test passes against the unfixed build and proves nothing.
        self.conn.execute_command("DEBUG", "LOADAOF")

        # The server survived the replay...
        assert self.conn.ping()

        # ...and the graph came back through it, so the command really was replayed
        # rather than skipped.
        result = graph.query("MATCH (n) RETURN count(n)")
        assert result.result_set[0][0] == 2

    def test02_write_that_changes_no_data_leaves_no_trace(self):
        # `OPTIONAL MATCH (n:Nope) SET n:L6` changes no data; it only resolves
        # (and so registers) `L6`. It is not committed: the primary does not
        # keep `L6`, and nothing goes to the AOF. It used to be committed on
        # the primary and still put nothing in the AOF, so the replay numbered
        # the next write's label differently than its payload did, refused it,
        # and shut the server down (#2946). The same for a node created and
        # deleted again: it changes no data either, so `A` and `p` stay out.
        self.conn.flushall()
        self.conn.config_set("appendonly", "no")
        self.conn.config_set("appendonly", "yes")
        self._wait_for_aof_rewrite()

        graph = self.db.select_graph(GRAPH_ID)
        graph.query("CREATE (:B {q:2})")
        # Neither changes data, so neither is committed: no `L6`, and no `A`
        # or `p` from the node created and deleted again.
        graph.query("OPTIONAL MATCH (n:Nope) SET n:L6")
        graph.query("CREATE (a:A {p:1}) DELETE a")
        result = graph.query("CALL db.labels() YIELD label RETURN collect(label)")
        assert result.result_set == [[["B"]]]
        # A query that changes data commits with every name it registered,
        # `L7` here from a first segment that wrote nothing, so its payload has
        # to carry `L7` too or the replay numbers `C` differently.
        graph.query("OPTIONAL MATCH (n:Nope) SET n:L7 WITH 1 AS x CREATE (:C)")
        # And after: `L8` is committed with `D`, so its payload carries it.
        graph.query("CREATE (:D) WITH 1 AS x OPTIONAL MATCH (n:Nope) SET n:L8")
        graph.query("CREATE (:E)")

        self.conn.execute_command("DEBUG", "LOADAOF")

        assert self.conn.ping()
        result = graph.query("MATCH (n) RETURN id(n), labels(n), n.q ORDER BY id(n)")
        assert result.result_set == [
            [0, ["B"], 2], [1, ["C"], None], [2, ["D"], None], [3, ["E"], None]]
        result = graph.query("CALL db.labels() YIELD label RETURN collect(label)")
        assert result.result_set == [[["B", "L7", "C", "D", "L8", "E"]]]
        result = graph.query(
            "CALL db.propertyKeys() YIELD propertyKey RETURN collect(propertyKey)")
        assert result.result_set == [[["q"]]]
