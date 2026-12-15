"""MVCC: snapshot reads, concurrent writers, and the native index's background build.

Each history test runs concurrent clients against a graph and checks every read and the final
state against a serial replay of the committed writes (see `mvcc_history`). It runs until the
server's counters (`GRAPH.DEBUG MVCC_STATS`) show the interleavings it is about, and fails if
they never happen. The tests size index builds with `GRAPH.DEBUG INDEX_BUILD`, so a test-sized
graph builds in many batches.

Knobs, all optional: MVCC_SEED, MVCC_NODES, MVCC_WRITERS, MVCC_READERS, MVCC_MIN_SECONDS,
MVCC_MAX_SECONDS. A soak is the same tests with a larger MVCC_MIN_SECONDS, run in a loop.
"""

import os
import platform
import random
import shutil
import socket
import subprocess
import time

import pytest

import common
import mvcc_history as mh

HOST = os.environ.get("FALKORDB_HOST", "localhost")
PORT = int(os.environ.get("FALKORDB_PORT", os.environ.get("PORT", "6379")))

LIVE = "mvcc"
SHADOW = "mvcc_shadow"

# What a history run must reach before its result means anything. `a|b` needs either.
CONCURRENT = [
    "concurrent_writer",
    "concurrent_publish",
    "concurrent_publish_refused",  # a version overtaken by another writer, refused at its publish
    "stale_rerun",
    "inline_write",
    "building_index_plan",  # a query ran beside a build, planned without its index
    "batch_same|batch_swap",
    "batch_catch_up_refresh|batch_catch_up_insert",  # a batch caught up on writers' changes
    "batch_gone",  # an index dropped while a batch read it
    "failed_write",
    "long_read_span",  # a long read stayed on its snapshot while others committed
    "versions_read>=20",
    "index_ddl_publish",  # a version that ran index DDL was published, with its own index map
]


def setup_module(module):
    common.start_server()


def teardown_module(module):
    common.shutdown_server()


def setup_function(function):
    if common.g.name in common.client.list_graphs():
        common.g.delete()


def conn():
    # The address of the server start_server() brought up, which is not the
    # import-time default when the backend is a container.
    if common.env is not None:
        return mh.no_retry_client(common.env.host, common.env.port)
    return mh.no_retry_client(HOST, PORT)


def test_mvcc_version_discard_on_error():
    common.g.query("UNWIND range(1, 1000) AS x CREATE (:Node {id: x})")
    try:
        common.g.query(
            "UNWIND [1, 2, 3] AS x MATCH (n:Node {id: x}) SET n.id = 1 / (x - 3)"
        )
    except:
        pass

    res = common.g.query("MATCH (n:Node) RETURN n.id")
    assert res.result_set == [[x] for x in range(1, 1001)]


def test_mvcc_history_concurrent_writers():
    """Queued writers beside readers and an index builder, overtaken by an inline writer, with
    native indexes created and dropped throughout: every read equals the serial replay at its
    version, and the final graph and every index equal it too."""
    c = conn()
    try:
        mh.check_run(c, HOST, PORT, LIVE, SHADOW, bulk=True, required=CONCURRENT + ["bulk_write"])
    finally:
        c.delete(LIVE, SHADOW)


@pytest.mark.parametrize("spec, lock", [(mh.VECTOR_SPEC, True), (mh.FULLTEXT_SPEC, False)],
                         ids=["vector", "fulltext"])
def test_mvcc_history_index_appears(spec, lock):
    """The same, while an index appears mid-run and stays. A Vector index turns the write lock on:
    a write that began without it and publishes after it appeared runs again under the lock, and
    so does every later one. Both modes in one history, checked the same way. A Fulltext index
    leaves the writes beside the readers, and misses no document of one that began without it."""
    c = conn()
    try:
        run, _ = mh.check_run(c, HOST, PORT, LIVE, SHADOW, index_once=spec, bulk=True, required=[
            "bulk_write",
            "locked_escalation",
            "concurrent_publish",
            "concurrent_publish_refused",
            "stale_rerun",
            "building_index_plan",
            "failed_write",
            "versions_read>=20",
        ])
        # The run's index is still there. How does one more queued write publish?
        mh.wait_operational(c, LIVE)
        before = mh.sync_stats(c).get("concurrent_publish", 0)
        c.execute_command("GRAPH.QUERY", LIVE, "CREATE (:Later)")
        beside = mh.sync_stats(c).get("concurrent_publish", 0) - before
        assert beside == (0 if lock else 1), (spec[0], beside)
    finally:
        c.delete(LIVE, SHADOW)


@pytest.mark.parametrize("specs, required", [
    ((mh.VECTOR_SPEC, mh.VECTOR_FIELD_SPEC), [
        "index_population_started",  # a published version started the population it owed
        "index_spec_retired",  # a replaced or dropped index's spec was freed
        "locked_escalation",  # writes took the lock while a Vector index was there
    ]),
    ((mh.FULLTEXT_SPEC, mh.FULLTEXT_FIELD_SPEC), [
        "batch_same|batch_swap",  # a build published a batch
        "batch_catch_up_refresh|batch_catch_up_insert",  # and caught up with the writers
        "batch_gone",  # a build found its index dropped
        "concurrent_publish",  # writes ran beside the readers
    ]),
], ids=["vector", "fulltext"])
def test_mvcc_history_index_ddl_cycles(specs, required):
    """DDL of a two-field index under the writers: it is created, given a second field, loses it,
    is dropped, and again, each statement a version of its own. Every index change reaches readers
    only when its version is published; what it builds is built from the graph committed by then,
    so the index ends up holding every document the writers made while it built. Reads and the
    final graph equal the serial replay, and a final Fulltext index finds what a scan of the
    replay does.

    The Fulltext run has no other index, so that the batches it requires are its own."""
    c = conn()
    try:
        own = {} if specs[0] is mh.VECTOR_SPEC else {"ddl_specs": ()}
        mh.check_run(c, HOST, PORT, LIVE, SHADOW, index_cycles=specs, **own, required=[
            "index_ddl_publish",  # a version that ran index DDL was published
            "versions_read>=20",
        ] + required)
    finally:
        c.delete(LIVE, SHADOW)


# --------------------------------------------------------------------------------------------
# Tests on servers of their own: persistence and replication
# --------------------------------------------------------------------------------------------

def module_path():
    target = "target/debug/libfalkordb.so"
    if platform.system() == "Darwin":
        target = target.replace(".so", ".dylib")
    if os.environ.get("RELEASE", "").lower() == "1":
        target = target.replace("debug", "release")
    return os.path.abspath(os.environ.get("TARGET", target))


def can_spawn():
    return (os.environ.get("EXISTING_ENV", "").lower() != "1"
            and os.path.exists(common.server_binary()) and os.path.exists(module_path()))


needs_own_server = pytest.mark.skipif(
    not can_spawn(), reason="starts servers of its own: needs a local server binary and module")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, workdir, *extra):
        self.port = free_port()
        self.dir = str(workdir)
        os.makedirs(self.dir, exist_ok=True)
        self.proc = subprocess.Popen(
            [common.server_binary(), "--port", str(self.port), "--bind", "127.0.0.1",
             "--dir", self.dir, "--save", "",
             "--enable-debug-command", "yes", "--logfile", "server.log",
             "--loadmodule", module_path(), *extra],
            stdout=subprocess.DEVNULL)
        self.conn = mh.no_retry_client("127.0.0.1", self.port)
        deadline = time.monotonic() + 30
        while True:
            try:
                self.conn.ping()
                break
            except Exception:
                if time.monotonic() > deadline or self.proc.poll() is not None:
                    self.proc.kill()
                    self.proc.wait()
                    raise RuntimeError(f"server on {self.port} did not start; see {self.dir}/server.log")
                time.sleep(0.05)

    def stop(self):
        try:
            self.conn.shutdown(nosave=True)
        except Exception:
            # Best effort: a server that already exited, or closes the connection as it shuts
            # down, raises here; the wait below (and the kill after it) is what counts.
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def checksum(c, graph):
    return mh.parse_reply(c.execute_command("GRAPH.RO_QUERY", graph, mh.CHECKSUM))[0]


def dump(c, graph):
    return [mh.canonical(mh.parse_reply(c.execute_command("GRAPH.RO_QUERY", graph, q))[0])
            for q in (mh.DUMP_NODES, mh.DUMP_EDGES, mh.BULK_COUNT)]


@needs_own_server
def test_mvcc_index_build_survives_rdb_snapshot_and_reload(tmp_path):
    """A BGSAVE taken while writers publish beside the readers and indexes are mid-build holds
    exactly one committed version; and a reload mid-build loads every index built, equal to a
    scan. Then the reloaded server takes a whole history run."""
    srv = Server(tmp_path / "server")
    c = srv.conn
    try:
        seed = mh.env_int("MVCC_SEED", random.randrange(1 << 30))
        w = mh.Workload(seed, mh.env_int("MVCC_NODES", 300) * 6)
        w.load(c, LIVE)
        spin = mh.calibrate_spin(c, LIVE)
        # Slow builds, so every index is still building at the snapshot and the reload.
        c.execute_command("GRAPH.DEBUG", "INDEX_BUILD", 2, 4)
        for _, create, _ in mh.INDEX_SPECS:
            c.execute_command("GRAPH.QUERY", LIVE, create)
        c.execute_command("GRAPH.DEBUG", "MVCC_STATS", "RESET")
        run = mh.Run("127.0.0.1", srv.port, LIVE, w, writers=4, readers=4, ddl_specs=[])
        snapshot = {}

        async def bgsave_mid_run():
            import asyncio
            ac = run.client()
            await asyncio.sleep(1.5)
            snapshot["after_at_least"] = run.max_committed
            await ac.execute_command("BGSAVE")
            snapshot["before_at_most"] = run.max_committed
            while (await ac.info("persistence"))["rdb_bgsave_in_progress"]:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.5)
            run.stop.set()
            await ac.aclose()

        async def go():
            import asyncio
            await asyncio.gather(run.go(["concurrent_publish", "building_index_plan"], 1, 60, spin),
                                 bgsave_mid_run())

        import asyncio
        asyncio.run(go())
        run.counters = mh.sync_stats(c)
        assert mh.building(c, LIVE), "every index finished before the reload: nothing was mid-build"
        shutil.copy(os.path.join(srv.dir, "dump.rdb"), tmp_path / "snapshot.rdb")

        oracle = mh.Oracle(c, LIVE, SHADOW, w)
        # The snapshot must equal the replay at one committed version, from around the BGSAVE.
        os.makedirs(tmp_path / "snap")
        shutil.copy(tmp_path / "snapshot.rdb", tmp_path / "snap" / "snapshot.rdb")
        snap = Server(tmp_path / "snap", "--dbfilename", "snapshot.rdb")
        try:
            snap_dump = dump(snap.conn, LIVE)
            snap_sum = checksum(snap.conn, LIVE)
            # Loaded indexes are built in the load, whatever their state at the fork.
            assert not mh.building(snap.conn, LIVE)
        finally:
            snap.stop()
        lo = snapshot["after_at_least"]
        matched = []

        def probe(version):
            if version >= lo and not matched and checksum(c, SHADOW) == snap_sum \
                    and dump(c, SHADOW) == snap_dump:
                matched.append(version)

        replay_with_probe(oracle, run, probe)
        oracle.final_state()
        assert matched, mh.report(seed, run, oracle, [], {
            "bgsave": f"the snapshot equals no committed version at or after {lo}"})
        assert not (run.errors or oracle.mismatches), mh.report(seed, run, oracle, [])
        assert run.counters["batch_failed"] == 0

        before = dump(c, LIVE)
        assert mh.building(c, LIVE)
        c.execute_command("DEBUG", "RELOAD")
        # An RDB load builds each index in one pass, before the graph is served.
        assert not mh.building(c, LIVE), "an index was still building after the RDB load"
        assert dump(c, LIVE) == before
        oracle.indexed_reads(random.Random(seed + 3), 10)
        assert not oracle.mismatches, mh.report(seed, run, oracle, [])

        # The reloaded server: a whole history run, builder and writers included.
        mh.check_run(c, "127.0.0.1", srv.port, LIVE, SHADOW, seed=seed + 7, required=[
            "concurrent_publish", "concurrent_publish_refused", "building_index_plan",
            "batch_same|batch_swap", "failed_write", "versions_read>=20"], min_s=3)
    finally:
        srv.stop()


def replay_with_probe(oracle, run, probe):
    """`Oracle.replay`, calling `probe(version)` after each write is applied."""
    apply = oracle.apply

    def apply_then_probe(w):
        apply(w)
        probe(w["version"])

    oracle.apply = apply_then_probe
    try:
        oracle.replay(run)
    finally:
        oracle.apply = apply


@needs_own_server
def test_mvcc_replica_matches_master(tmp_path):
    """A replica of a master taking a concurrent history (writers beside readers, re-runs,
    indexes built and dropped) ends equal to the master, and its own indexes, built from the
    replicated DDL, answer what the master's replay does."""
    master = Server(tmp_path / "master")
    replica = None
    try:
        # Writable only so that its MVCC_STATS can be read (GRAPH.DEBUG is a write command);
        # nothing is written to it but the replication stream.
        replica = Server(tmp_path / "replica", "--replicaof", "127.0.0.1", str(master.port),
                         "--replica-read-only", "no")
        deadline = time.monotonic() + 30
        while replica.conn.info("replication")["master_link_status"] != "up":
            assert time.monotonic() < deadline, "replica never linked"
            time.sleep(0.05)
        run, oracle = mh.check_run(master.conn, "127.0.0.1", master.port, LIVE, SHADOW, bulk=True,
                                   required=[
            "bulk_write", "concurrent_publish", "concurrent_publish_refused", "stale_rerun",
            "building_index_plan", "batch_catch_up_refresh|batch_catch_up_insert",
            "failed_write", "versions_read>=20"], min_s=4)
        acked = master.conn.execute_command("WAIT", 1, 30000)
        assert acked == 1, f"replica acknowledged {acked} of 1"
        mh.wait_operational(replica.conn, LIVE)
        assert dump(replica.conn, LIVE) == dump(master.conn, LIVE), \
            "the replica's graph differs from the master's"
        # The replica applied the master's effects beside its readers (GRAPH.EFFECT with no
        # index change, on a graph with no Vector index) and the index DDL under
        # the write lock: both paths ran.
        replica_stats = mh.sync_stats(replica.conn)
        assert replica_stats.get("concurrent_publish", 0) > 0, replica_stats
        oracle.indexed_reads(random.Random(11), 10, graph=LIVE, conn=replica.conn, check_plan=False)
        assert not oracle.mismatches, mh.report(run.w.seed, run, oracle, [])
    finally:
        if replica:
            replica.stop()
        master.stop()
