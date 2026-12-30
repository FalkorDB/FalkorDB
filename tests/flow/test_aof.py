import struct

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

    def test02_cancelled_write_survives_aof_replay(self):
        # A write whose every entity is created and deleted in the same query
        # (`CREATE (a:A {p:1}) DELETE a`) registers `A` and `p` and moves the
        # node id space; `Pending::effects_count` counts the cancelled node, so
        # that write was always in the AOF. The write that put nothing there is
        # the schema-only `OPTIONAL MATCH (n:Nope) SET n:L6`: it registers `L6`
        # (label id 1) and touches no entity, so `effects_count` is 0. The next
        # write's payload then announced label `B` at id 2 to a replay that had
        # only seen `A` and would assign it 1, the replay refused it, and a
        # refused payload during AOF load shuts the server down.
        self.conn.flushall()
        self.conn.config_set("appendonly", "no")
        self.conn.config_set("appendonly", "yes")
        self._wait_for_aof_rewrite()

        graph = self.db.select_graph(GRAPH_ID)
        graph.query("CREATE (a:A {p:1}) DELETE a")
        graph.query("OPTIONAL MATCH (n:Nope) SET n:L6")
        graph.query("CREATE (:B {q:2})")

        self.conn.execute_command("DEBUG", "LOADAOF")

        assert self.conn.ping()
        result = graph.query("MATCH (n) RETURN id(n), labels(n), n.q")
        assert result.result_set == [[0, ["B"], 2]]
        result = graph.query("CALL db.labels() YIELD label RETURN collect(label)")
        assert result.result_set == [[["A", "L6", "B"]]]
        # The cancelled write's property key `p` came back too, ahead of `q`.
        result = graph.query(
            "CALL db.propertyKeys() YIELD propertyKey RETURN collect(propertyKey)")
        assert result.result_set == [[["p", "q"]]]

    @staticmethod
    def _log_of_refused_load(name, payload):
        """The log of a server that loads an AOF holding `payload`, which it must refuse.

           A payload refused while loading stops the server, and the log is all
           that is left of it.
        """
        if os.getenv("FALKORDB_TEST_IMAGE"):
            pytest.skip("starts a server of its own on a local AOF file")

        with tempfile.TemporaryDirectory() as workdir:
            # A single AOF file, which the server converts to its current layout.
            with open(os.path.join(workdir, "appendonly.aof"), "wb") as f:
                for args in ([b"SELECT", b"0"], [b"GRAPH.EFFECT", name, payload]):
                    f.write(b"*%d\r\n" % len(args))
                    f.writelines(b"$%d\r\n%s\r\n" % (len(arg), arg) for arg in args)

            proc, log = start_local_server(workdir, "--appendonly", "yes", listen=True)
            assert wait_for_exit(proc, 30) not in (None, 0)
            return read_log(log)

    def test03_refused_payload_names_the_graph_verbatim(self):
        # Its lines name the graph, and the logger reads each message as a printf
        # format: a `%` in the name is written as a `%`.
        payload = b"\x03\x00\xff\xff\xff\xff"  # no such opcode
        log = self._log_of_refused_load(b"refused_50%d", payload)

        assert "Diverged applying GRAPH.EFFECT on graph 'refused_50%d' while loading from disk" in log
        assert "Diverged payload on 'refused_50%d': 6 bytes on the wire" in log

    @pytest.mark.parametrize("name, shown", [
        (b"n" * 1000, "n" * 56 + "… (944 bytes cut)"),
        # Logged as `\u{1}`, five bytes each.
        (b"\x01" * 200, "\\u{1}" * 11 + "… (189 bytes cut)"),
    ], ids=["long", "control_characters"])
    def test04_a_long_graph_name_leaves_room_for_the_payload(self, name, shown):
        # The server cuts a log message at 1024 bytes without saying so. Each line
        # of the report repeats the graph name, which must not push out the bytes
        # of the payload, or the note that a long record was cut.
        #
        # ADD_ATTRIBUTE, u16 id, u64 length, name: an id this graph would not give.
        payload = b"\x03\x00" + struct.pack("<IHQ", 10, 7, 1201) + b"x" * 1200 + b"\0"
        log = self._log_of_refused_load(name, payload)

        prefix = f"Diverged payload on '{shown}': "
        lines = [line.split(prefix, 1)[1] for line in log.splitlines() if prefix in line]
        assert lines, f"no line of the report starts with: {prefix}"
        records = [line for line in lines if line.startswith("record[0] AddAttribute")]
        assert len(records) == 1 and records[0].endswith(" bytes cut)")
        rows = [line.split("] ", 1)[1] for line in lines if line.startswith("bytes[0x")]
        assert bytes.fromhex("".join(rows)) == payload
