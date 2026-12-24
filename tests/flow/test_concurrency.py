import threading
from functools import partial
from multiprocessing import Pool

from common import *
from redis import Redis

from checked_query import delete_graph

GRAPH_ID = "test"


# Pool workers get the server's address as arguments: on macOS a pool spawns
# its children, which re-import this module and so see none of the parent's
# state.
def run_write(host, port, id):
    db = FalkorDB(host=host, port=port)
    g = db.select_graph("test")
    res = g.query("CREATE (n:Node {id: $id})", params={"id": id})
    version = int(res._raw_stats[-1][15:])
    return (id, version)


def run_write_burst(host, port, id):
    db = FalkorDB(host=host, port=port)
    g = db.select_graph("test")
    for i in range(100):
        g.query("CREATE (n:Node {id: $id})", params={"id": id * 100 + i})
    return id


def _create_index(r):
    # First call creates the index; later calls error ("already indexed") but still
    # plan as DDL and escalate to writer mode, calling the RediSearch spec FFI. We
    # only care that the command returns rather than hanging, so swallow the error.
    try:
        r.execute_command("GRAPH.QUERY", "test", "CREATE INDEX FOR (n:Node) ON (n.id)")
    except Exception:
        # Expected once the index exists ("already indexed"); this test only cares
        # that the command returns instead of hanging.
        return


def _multi_write(r):
    # A MULTI-wrapped write runs synchronously on the main thread (query_sync).
    # Before the #726 fix this DEADLOCKED against the pool write loop (query_sync
    # holds the GIL and waits for L1; the write loop holds L1 and waits for the
    # GIL). It also used to fail with "another write is in progress" when it ran
    # while a queued write was still matching (#3093): forking an MVCC version
    # takes nothing, so a matching write cannot refuse this one; it must succeed.
    p = r.pipeline(transaction=True)
    p.execute_command("GRAPH.QUERY", "test", "CREATE (:Node {id: -2})")
    p.execute()


def _profile_write(r):
    # GRAPH.PROFILE of a write routes through the SAME write queue as GRAPH.QUERY,
    # instead of the old bespoke path that held L1-write across execute+commit (and
    # could panic on a busy MVCC slot). It must return, not hang or crash, under
    # concurrent write load.
    r.execute_command("GRAPH.PROFILE", "test", "CREATE (:Node {id: -3})")


def _profile_ddl(r):
    # GRAPH.PROFILE of DDL (CREATE INDEX) is the case that previously took the
    # GIL under L1-write on the background profile path — an uncovered #726
    # inversion (the profile path installed no L1HeldScope, so the assertion
    # could not even catch it). It now runs through the write loop's
    # GIL->L1-write DDL branch. Swallow the expected "already indexed" after the
    # first success; we only assert the command returns rather than hanging.
    try:
        r.execute_command("GRAPH.PROFILE", "test", "CREATE INDEX FOR (n:Node) ON (n.v)")
    except Exception:
        pass


def _index_scan_write(r):
    # A write whose plan includes an index scan (n.id is indexed). The scan's
    # cloned RediSearch index handle (OwnedIndex) is dropped mid-execute while the
    # write loop holds L1-read. Before the reaper fix, OwnedIndex::drop acquired
    # the module GIL there — an L1->GIL inversion (#726) that deadlocked against a
    # main-thread GIL->L1 command. Now the release is deferred to the index-reaper
    # thread (holds only the GIL). Must not hang/crash under concurrent writes.
    r.execute_command("GRAPH.QUERY", "test", "MATCH (n:Node) WHERE n.id = 42 SET n.hit = 1")


_counter_lock = threading.Lock()


def _multi_write_loop(host, port, stop, counter, errors):
    # Inline (MULTI/EXEC) writers commit on the main thread whenever they like,
    # making any queued write that is still matching stale. A writer that dies
    # records why, so the test fails instead of passing with no write load left.
    try:
        r = Redis(host=host, port=port, socket_timeout=60)
        while not stop.is_set():
            p = r.pipeline(transaction=True)
            p.execute_command("GRAPH.QUERY", "test", "CREATE (:Hammer)")
            p.execute()
            with _counter_lock:
                counter[0] += 1
    except Exception as e:
        errors.append(e)


def _wait_for_inline_commits(counter, errors):
    # Start the timed write only once inline commits are landing: a fixed sleep
    # does not establish that, and without contention the write never goes stale.
    deadline = time.time() + 10
    while counter[0] == 0 and not errors and time.time() < deadline:
        time.sleep(0.01)
    assert counter[0] > 0 and not errors, errors


def _assert_telemetry_counts_retries(r, needle):
    # Execution duration spans the stale runs and the wait for the write lock, as the
    # wall clock does. Otherwise `report = wall - exec` charges the time the retries
    # took to serializing the reply, which for this one-row result takes next to none.
    deadline = time.time() + 15
    entries = []
    while not entries and time.time() < deadline:
        entries = [
            fields
            for _, fields in r.xrange("telemetry{test}")
            if needle in fields[b"Query"].decode()
        ]
        time.sleep(0.1)
    assert entries, "the write never reached the telemetry stream"
    for fields in entries:
        exec_ms = float(fields[b"Execution duration"])
        report_ms = float(fields[b"Report duration"])
        assert report_ms < 0.25 * exec_ms, (exec_ms, report_ms)


class testConcurrentWrites(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.host, cls.port = cls.env.host, cls.env.port
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def setup_method(self):
        delete_graph(self.db, self.graph)

    def test_concurrent_writes(self):
        with Pool(processes=8) as pool:
            write_results = pool.map(partial(run_write, self.host, self.port), range(0, 1000))

        versions = [version for _, version in write_results]
        assert len(set(versions)) == 1000

        res = self.graph.query("MATCH (n:Node) RETURN count(DISTINCT n.id)")
        assert res.result_set[0][0] == 1000

    def test_record_concurrent_with_writes(self):
        # GRAPH.RECORD used to execute synchronously on the main thread: it held
        # the GIL while waiting for the ThreadedGraph read lock, while a
        # committing write query held the write lock and waited for the GIL —
        # deadlocking the whole server. The socket timeout makes the old code
        # fail fast instead of hanging the test run forever.
        self.graph.query("CREATE (:Node {id: -1})")
        r = Redis(
            host=self.host,
            port=self.port,
            socket_timeout=30,
        )
        with Pool(processes=8) as pool:
            writers = pool.map_async(partial(run_write_burst, self.host, self.port), range(8))
            while not writers.ready():
                r.execute_command("GRAPH.RECORD", "test", "MATCH (n:Node) RETURN n.id LIMIT 1")
            assert sorted(writers.get()) == list(range(8))

        res = self.graph.query("MATCH (n:Node) RETURN count(n)")
        assert res.result_set[0][0] == 801

    def _hammer_under_write_load(self, command):
        """Repeatedly invoke `command(r)` on the main-thread client while 8 writer
        processes burst writes into graph "test". `command` must return (not hang)
        each call; a #726 lock-order deadlock (write loop holding L1 while
        acquiring the GIL vs. a main-thread command holding the GIL and waiting for
        L1) would hang the server, which the 30s socket timeout turns into a fast
        failure. Returns after all writers complete.
        """
        self.graph.query("CREATE (:Node {id: -1})")
        r = Redis(
            host=self.host,
            port=self.port,
            socket_timeout=30,
        )
        with Pool(processes=8) as pool:
            writers = pool.map_async(partial(run_write_burst, self.host, self.port), range(8))
            while not writers.ready():
                command(r)
            assert sorted(writers.get()) == list(range(8))
        # >= 801 (800 burst writes + the initial -1 node); a hammering command that
        # itself writes (MULTI) may add more. The point of this guard is no hang.
        res = self.graph.query("MATCH (n:Node) RETURN count(n)")
        assert res.result_set[0][0] >= 801

    def test_slowlog_concurrent_with_writes(self):
        # GRAPH.SLOWLOG runs inline on the main thread, so it exercises the #726 fix
        # directly: while it holds the GIL and takes the per-graph read lock, the write
        # loop must not be holding the write lock and waiting for the GIL.
        self._hammer_under_write_load(lambda r: r.execute_command("GRAPH.SLOWLOG", "test"))

    def test_memory_concurrent_with_writes(self):
        # GRAPH.MEMORY is dispatched to a worker thread; it must not deadlock
        # against committing writes.
        self._hammer_under_write_load(lambda r: r.execute_command("GRAPH.MEMORY", "USAGE", "test"))

    def test_explain_concurrent_with_writes(self):
        # GRAPH.EXPLAIN is dispatched to a worker thread; it must not deadlock against
        # committing writes.
        self._hammer_under_write_load(
            lambda r: r.execute_command(
                "GRAPH.EXPLAIN", "test", "MATCH (n:Node) RETURN n.id LIMIT 1"
            )
        )

    def test_create_index_concurrent_with_writes(self):
        # DDL escalates to writer mode and then takes the global lock re-entrantly; must
        # not deadlock or self-deadlock against concurrent committing writes.
        self._hammer_under_write_load(_create_index)

    def test_multi_write_concurrent_with_writes(self):
        self._hammer_under_write_load(_multi_write)

    def test_profile_write_concurrent_with_writes(self):
        self._hammer_under_write_load(_profile_write)

    def test_profile_ddl_concurrent_with_writes(self):
        self._hammer_under_write_load(_profile_ddl)

    def test_index_scan_write_concurrent_with_writes(self):
        # Index on n.id so the MATCH above plans as a NodeByIndexScan.
        self.graph.query("CREATE INDEX FOR (n:Node) ON (n.id)")
        self._hammer_under_write_load(_index_scan_write)

    def test_queued_write_not_starved_by_inline_writers(self):
        # A queued write matches as a reader and retries when an inline writer commits
        # underneath it. Every retry loses to the next commit, so under a steady stream
        # of inline writes it never finished (C finishes it in one pass, holding the
        # write lock throughout). After a few stale runs it must run as a writer.
        self.graph.query("UNWIND range(1, 500000) AS i CREATE (:Big {v: i})")
        self.graph.query("CREATE (:Marker {c: 0})")
        slow = (
            "MATCH (n:Big) WHERE n.v % 7 = 3 WITH count(n) AS c "
            "MATCH (m:Marker) SET m.c = c RETURN c"
        )
        expected = len(range(3, 500001, 7))  # the v with v % 7 == 3

        stop = threading.Event()
        counter = [0]
        errors = []
        threads = [
            threading.Thread(target=_multi_write_loop, args=(self.host, self.port, stop, counter, errors))
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        try:
            _wait_for_inline_commits(counter, errors)
            r = Redis(
                host=self.host,
                port=self.port,
                socket_timeout=30,
            )
            for _ in range(3):
                start = time.time()
                res = r.execute_command("GRAPH.QUERY", "test", slow)
                assert res[1][0][0] == expected
                assert time.time() - start < 20
        finally:
            stop.set()
            for t in threads:
                t.join()
        assert not errors, errors
        assert counter[0] > 0
        res = self.graph.query("MATCH (m:Marker) RETURN m.c")
        assert res.result_set[0][0] == expected
        _assert_telemetry_counts_retries(r, "MATCH (m:Marker) SET m.c = c")

    def test_bulk_insert_not_starved_by_inline_writers(self, tmp_path):
        # GRAPH.BULK builds its batch as a reader and builds it again when an inline
        # writer commits underneath it, so the same unbounded retry applied. After a few
        # stale builds it must build as a writer.
        from click.testing import CliRunner
        from falkordb_bulk_loader.bulk_insert import bulk_insert

        rows = 400000
        csv_path = tmp_path / "Item.csv"
        with open(csv_path, "w") as f:
            f.write("v\n")
            f.writelines(f"{i}\n" for i in range(rows))

        host = self.host
        port = self.port
        stop = threading.Event()
        counter = [0]
        errors = []

        def hammer():
            # A hammer that dies records why, so the test fails instead of passing
            # with no write load left.
            try:
                r = Redis(host=host, port=port, socket_timeout=60)
                # The graph key exists from the batch's BEGIN; start only then, so the
                # hammer never creates the graph itself.
                while not stop.is_set() and b"test" not in r.execute_command("GRAPH.LIST"):
                    time.sleep(0.001)
                while not stop.is_set():
                    p = r.pipeline(transaction=True)
                    p.execute_command("GRAPH.QUERY", "test", "CREATE (:Hammer)")
                    p.execute()
                    with _counter_lock:
                        counter[0] += 1
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=hammer, daemon=True) for _ in range(8)]
        for t in threads:
            t.start()
        result = {}

        def load():
            result["res"] = CliRunner().invoke(
                bulk_insert,
                ["--server-url", f"redis://{host}:{port}", "--nodes", str(csv_path), "test"],
            )

        loader = threading.Thread(target=load, daemon=True)
        start = time.time()
        loader.start()
        try:
            loader.join(timeout=30)
            elapsed = time.time() - start
        finally:
            stop.set()
            # One deadline for all hammers: each finishes its in-flight MULTI and
            # sees `stop`, so a hammer still alive after it means a stalled server.
            deadline = time.time() + 30
            for t in threads:
                t.join(timeout=max(0, deadline - time.time()))
        assert not any(t.is_alive() for t in threads)
        # Bounded: a stalled load fails the test rather than hanging it.
        loader.join(timeout=30)
        assert not loader.is_alive()
        assert not errors, errors
        assert elapsed < 30
        assert result["res"].exit_code == 0, result["res"].output
        assert f"{rows} nodes created" in result["res"].output
        assert counter[0] > 0

    def test_queued_write_timeout_spans_stale_retries(self):
        # The write timeout is for the whole write, not for each run of it: a write
        # that loses its version and runs again only gets what the first run left.
        # One run fits the budget, two do not, so resetting the budget on a retry
        # would let the write finish.

        self.graph.query("UNWIND range(1, 500000) AS i CREATE (:Big {v: i})")
        self.graph.query("CREATE (:Marker {c: 0})")
        # long enough that one run is far above the scheduling noise
        slow = (
            "UNWIND range(1, 30) AS k MATCH (n:Big) WHERE n.v % 7 = 3 "
            "WITH k, count(n) AS c MATCH (m:Marker) SET m.c = c RETURN max(c)"
        )
        r = Redis(
            host=self.host,
            port=self.port,
            socket_timeout=60,
        )

        # A write timeout is only enforced once TIMEOUT_MAX / TIMEOUT_DEFAULT is set.
        # Restore what the server had: the module shares one server.
        old_timeout_max = r.execute_command("GRAPH.CONFIG", "GET", "TIMEOUT_MAX")[1]
        r.execute_command("GRAPH.CONFIG", "SET", "TIMEOUT_MAX", 600000)
        stop = threading.Event()
        counter = [0]
        errors = []
        threads = []
        try:
            r.execute_command("GRAPH.QUERY", "test", slow, "TIMEOUT", 600000)  # warm up
            start = time.time()
            r.execute_command("GRAPH.QUERY", "test", slow, "TIMEOUT", 600000)
            one_run_ms = (time.time() - start) * 1000
            self.graph.query("MATCH (m:Marker) SET m.c = 0")

            budget_ms = int(one_run_ms * 1.5)
            threads = [
                threading.Thread(target=_multi_write_loop, args=(self.host, self.port, stop, counter, errors))
                for _ in range(8)
            ]
            for t in threads:
                t.start()
            _wait_for_inline_commits(counter, errors)
            timed_out = False
            try:
                r.execute_command("GRAPH.QUERY", "test", slow, "TIMEOUT", budget_ms)
            except ResponseError as e:
                assert "Query timed out" in str(e), e
                timed_out = True
        finally:
            stop.set()
            for t in threads:
                t.join()
            r.execute_command("GRAPH.CONFIG", "SET", "TIMEOUT_MAX", old_timeout_max)
        assert not errors, errors
        assert timed_out, f"finished within {budget_ms} ms although one run is {one_run_ms:.0f} ms"
        # the aborted write left nothing behind
        assert self.graph.query("MATCH (m:Marker) RETURN m.c").result_set[0][0] == 0
        # and the next write is not affected
        res = self.graph.query(slow)
        assert res.result_set[0][0] == len(range(3, 500001, 7))
