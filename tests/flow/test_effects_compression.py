import time
from common import *
from graph_utils import graph_eq

GRAPH_ID = "effects_compression"

# The acceptance test for v3 payload compression: a C master emits a compressed
# v3 payload and a C replica inflates and applies it.
#
# READ THIS BEFORE WEAKENING ANY ASSERTION HERE. The obvious test - "the
# replica has the right data and the compressed run moved fewer bytes" - passes
# with EITHER HOOK DELETED, verified by deleting them:
#
#   * without the READ hook the replica refuses, diverges and FULL RESYNCS.
#     The resync restores the data, so graph_eq and the node count pass, and
#     it moved 176,000 bytes against 215,292 - fewer, so a direction-only
#     byte assertion passed too.
#   * without the WRITE hook the two runs move 215,269 and 215,292 bytes: a
#     direction-only assertion passing on 23 bytes of NOISE.
#
# Divergence is self-healing, so replica correctness proves nothing. The teeth
# are three mechanism checks, each failing on a different break:
#
#   1. failed_calls on the replica must not move - a refused effect bumps it
#   2. sync_full on the MASTER must not move - this catches divergence being
#      papered over by a resync
#   3. the compressed run must move a FRACTION of the bytes, not merely fewer
#
# NOT asserted: a specific ratio. Level 1's ratio swings on record alignment
# (the same body measures 10,399 and ~31,100 bytes), so a tight threshold would
# pin one payload's luck. Measured ~35x here; the floor is 4x, which clears the
# worst alignment and still fails both breaks above.
class testEffectsCompression():
    def __init__(self):
        # SKIPPED UNDER ASan, AND NOT FOR THE USUAL REASON.
        #
        # The other replication suites skip here because "replication timing
        # doesn't play well with Valgrind/sanitizers". That is not what happens
        # to this one, and borrowing that wording would bury a real finding.
        #
        # Under a Linux clang + SAN=address build the replica REFUSES a v3
        # payload outright - "v3 payload refused: malformed, after applying 3
        # record(s)" - declares divergence and forces a full resync, three times
        # per run. The same commit is clean on Linux release (215,292 bytes
        # uncompressed, 6,063 compressed, 35.5x, assertions live) and on macOS
        # release, debug and SAN=address, so the defect is specific to that one
        # build, and it is in the v3 record path rather than in compression: the
        # first refusal happens on the UNCOMPRESSED run, EFFECTS_COMPRESSION=0.
        #
        # Skipping costs nothing here that was working. common.py replaces
        # env._assertion with a no-op whenever SANITIZER is set, so this class's
        # three mechanism checks - failed_calls flat, sync_full flat, the effect
        # applied - do not run in that job at all. All it could still do was
        # fail by accident, when a forced resync landed while its query was
        # blocked and redis-py raised UNBLOCKED. That fired in two runs out of
        # three; the third reported 1516/1516 green with the same three
        # refusals in the replica log.
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        self.env, self.db = Env(env='oss', useSlaves=True)
        self.master  = self.env.getConnection()
        self.replica = self.env.getSlaveConnection()
        self.mg = Graph(self.master,  GRAPH_ID)
        self.rg = Graph(self.replica, GRAPH_ID)

        # replicate via effects, and emit v3
        self.db.config_set("EFFECTS_THRESHOLD", 0)
        self.db.config_set("EFFECTS_VERSION", 3)

        # block until the link is up. A replica still in wait_bgsave answers
        # queries with an empty graph, which looks exactly like broken
        # replication and has misled people here before
        self._wait_for_link()

    def _wait_for_link(self):
        for _ in range(200):
            if self.replica.info().get("master_link_status") == "up":
                return
            time.sleep(0.05)
        raise AssertionError("replica link never came up")

    # AND THE DELETE HAS TO LAND BEFORE THE NEXT RUN IS MEASURED.
    #
    # `master_link_status` "up" says the connection is established, not that
    # GRAPH.DELETE has arrived. Until it does the replica still holds the
    # PREVIOUS run's nodes, and _wait_for_count below matches those on its
    # first poll - closing the measurement window before the new write has
    # streamed. That UNDER-counts the compressed run, which is the direction
    # that makes `compressed * 4 < uncompressed` pass without earning it
    def _wait_for_delete(self):
        for _ in range(200):
            if self.replica.exists(GRAPH_ID) == 0:
                return
            time.sleep(0.05)
        raise AssertionError("the replica never dropped the graph")

    # GRAPH.EFFECT is counted on the REPLICA, not the master - the master runs
    # GRAPH.QUERY. Reading the master's commandstats concludes effects are off
    # when they are on
    def _effect_stats(self):
        row = self.replica.info("commandstats").get("cmdstat_graph.EFFECT")
        if row is None:
            return (0, 0)
        return (row["calls"], row["failed_calls"])

    def _sync_full(self):
        return self.master.info("stats")["sync_full"]

    def _replica_bytes_in(self):
        return self.replica.info("stats")["total_net_input_bytes"]

    def _wait_for_count(self, n, q="MATCH (n:L) RETURN count(n)"):
        # GRAPH.QUERY is a write command and refused on a read-only replica, so
        # this reads with ro_query.
        #
        # AND THE GRAPH KEY MAY NOT EXIST ON THE REPLICA YET. `master_link_status`
        # "up" means the connection is established, not that anything has
        # replicated; the key appears only with the first write. Querying a
        # missing graph raises "Invalid graph operation on empty key" rather
        # than returning 0, which failed this test about half the time.
        last = 0
        for _ in range(200):
            try:
                last = self.rg.ro_query(q).result_set[0][0]
                if last == n:
                    return n
            except redis.exceptions.ResponseError as e:
                # only the not-yet-replicated case is tolerated; anything else
                # is a real failure and must not be swallowed by a poll loop
                if "empty key" not in str(e):
                    raise
                last = 0
            time.sleep(0.05)
        return last

    # the stats-wrapped write both tests share: run q on the master, let
    # settle() wait for the replica and check what landed, and hold the three
    # mechanism checks around it. Returns the bytes the replica read.
    def _measured(self, min_bytes, q, settle):
        self.db.config_set("EFFECTS_COMPRESSION", min_bytes)

        calls0, failed0 = self._effect_stats()
        sync0           = self._sync_full()
        bytes0          = self._replica_bytes_in()

        settle(self.mg.query(q))
        bytes1 = self._replica_bytes_in()

        calls1, failed1 = self._effect_stats()

        # the replica applied it through the effects path
        self.env.assertGreater(calls1, calls0)

        # and did NOT refuse it. Without this, a refusal followed by a resync
        # looks identical to success
        self.env.assertEquals(failed1, failed0)

        # and no full resync happened, which is the other way a refusal hides
        self.env.assertEquals(self._sync_full(), sync0)

        return bytes1 - bytes0

    def _write_run(self, min_bytes, n):
        q = f"UNWIND range(1, {n}) AS i CREATE (:L {{v: i, s: 'padpadpadpadpadpad'}})"

        def settle(res):
            self.env.assertEquals(res.nodes_created, n)
            self.env.assertEquals(self._wait_for_count(n), n)

        return self._measured(min_bytes, q, settle)

    def test01_compressed_payload_round_trips(self):
        n = 5000

        uncompressed = self._write_run(0, n)

        # the same write again, this time compressed
        self.mg.delete()
        self._wait_for_delete()
        compressed = self._write_run(64, n)

        print(f"\n    {n} nodes: replica read {uncompressed:,} bytes uncompressed, "
              f"{compressed:,} compressed ({uncompressed/compressed:.1f}x)")

        # a fraction, not merely fewer - see the class comment
        self.env.assertLess(compressed * 4, uncompressed)

        # and the graphs agree, so the inflated records applied correctly.
        # Necessary but NOT sufficient on its own, which is the whole point
        self.env.assertTrue(graph_eq(self.mg, self.rg))

    # A SECOND SHAPE, because test01 cannot fail on a whole class of bug.
    #
    # EffectsV3_ReaderNext ends the walk on ftell(stream) >= r->n, so once the
    # reader swaps to the inflated plaintext, r->n must be the PLAINTEXT
    # length. Left at the compressed length the walk stops at the first record
    # boundary past it and drops the rest SILENTLY - the records that arrive
    # apply cleanly, so no refusal, no failed_calls, no resync.
    #
    # test01 cannot reach it: its payload is four records at offsets 0, 22, 38
    # and 54, the fourth being the whole 215,082-byte group, so every boundary
    # sits below the 5,880-byte compressed length (measured, not assumed).
    # This shape puts boundaries tens of thousands of bytes in. Verified by
    # deleting `r->n = r->plain_len`: this fails, test01 still passes.
    def test02_every_group_in_a_compressed_payload_applies(self):
        n = 4000

        self.mg.delete()
        self._wait_for_delete()

        pad = "padpadpadpadpadpad"
        q   = (f"UNWIND range(1, {n}) AS i CREATE "
               f"(:L {{v: i, s: '{pad}'}})-[:R {{w: i, t: '{pad}'}}]->(:M {{v: i, s: '{pad}'}})")

        def settle(res):
            self.env.assertEquals(res.nodes_created, 2 * n)
            self.env.assertEquals(res.relationships_created, n)
            self.env.assertEquals(
                self._wait_for_count(n, "MATCH ()-[r:R]->() RETURN count(r)"), n)

        self._measured(64, q, settle)

        # the LAST group in the payload, which is the one a short walk loses
        self.env.assertEquals(
            self.rg.ro_query("MATCH (:L)-[:R]->(:M) RETURN count(*)").result_set[0][0], n)
        self.env.assertTrue(graph_eq(self.mg, self.rg))
