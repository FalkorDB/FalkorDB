import os
import time
from common import *

GRAPH_ID = "effects_v3_aof"

# A graph rebuilds from an AOF whose only graph records are effects.
#
# WHY THIS IS DIFFERENT FROM EVERY OTHER v3 TEST. All of them go through
# replication: a master emits, a replica applies, and the two are compared. The
# AOF is a SECOND CONSUMER OF THE SAME BYTES with no replica involved at all --
# GRAPH.EFFECT re-propagates verbatim, so it lands in the AOF of any node that
# applies one, and an AOF-configured instance comes back only by replaying it.
#
# It is also the one place where failing to apply is unrecoverable. A replica
# that cannot apply an effect asks for a resync; an instance replaying its own
# disk has nothing to resync FROM, so a refusal there is fatal rather than
# repairable.
#
# AOF IS ENABLED ON AN EMPTY DATASET ON PURPOSE, and this is the load-bearing
# detail. Turning appendonly on triggers a rewrite that captures everything
# already present as a base snapshot. Enable it after the writes and the graph
# comes back from that snapshot, exercising no effect at all -- the test would
# pass and mean nothing.
#
# IT IS ENABLED THROUGH Env(useAof=True), NOT THROUGH CONFIG SET, and that is
# the difference between this test working and only appearing to. CONFIG SET
# appendonly yes changes the running server; it does not change the command
# line RLTest relaunches with, so the instance came back from env.start() with
# appendonly OFF and loaded the RDB that SIGTERM had just written on the way
# out ("DB loaded from disk" in the log). Every probe matched, because an RDB
# round-trip reproduces the graph perfectly -- and the AOF, the thing named in
# the test, was never read. The assertion after the restart below is what keeps
# that from going unnoticed again.
#
# Ported from the intention of Rust's testEffectsV3_06e_AofReplay. Their class
# skips itself when FALKORDB_USE_SERVICE is set, because restarting needs a
# private server rather than a shared container. That variable does not exist on
# this branch, so the guard is not carried over -- porting it would have added a
# condition that is never true and reads as coverage.


class testEffectsV3Aof():
    # Mixed on purpose, so the AOF holds every record shape the emitter writes
    # rather than only CREATE_NODE: creates, an edge, a self-loop, updates, a
    # label add, property removal in both shapes that reach the wire as a null
    # value row, a delete that frees ids, a MERGE, and schema DDL.
    WORKLOAD = [
        """UNWIND range(1, 1500) AS i
           CREATE (:A {id: i, s: 'v' + i, l: [i, i + 1],
                       f: i * 1.5, b: i % 2 = 0})""",
        """MATCH (a:A), (b:A) WHERE b.id = a.id + 1 AND a.id <= 300
           CREATE (a)-[:R {w: a.id}]->(b)""",
        "MATCH (a:A {id: 1}) CREATE (a)-[:SELF]->(a)",
        "MATCH (n:A) WHERE n.id % 3 = 0 SET n.s = NULL, n:Extra, n.f = n.f + 0.5",
        "MATCH (n:A) WHERE n.id % 7 = 0 DELETE n",
        "MATCH (n:A) WHERE n.id % 13 = 0 SET n = {id: n.id, only: true}",
        "MATCH ()-[e:R]->() SET e.tag = 'x'",
        "MATCH ()-[e:R]->() WHERE e.w % 4 = 0 SET e.tag = NULL",
        "UNWIND range(1, 200) AS i MERGE (:Merged {i: i})",
        "CREATE (:Geo {p: point({latitude: 1.5, longitude: 2.5})})",
        "CREATE INDEX FOR (n:A) ON (n.id)",
    ]

    PROBES = [
        "MATCH (n) RETURN count(n)",
        "MATCH (n:A) RETURN count(n), count(n.s), sum(n.id), sum(n.f), count(n.b)",
        "MATCH (n:A) RETURN sum(size(n.l))",
        "MATCH (n:Extra) RETURN count(n)",
        "MATCH (n:Merged) RETURN count(n), sum(n.i)",
        "MATCH ()-[e:R]->() RETURN count(e), sum(e.w), count(e.tag)",
        "MATCH (n:A) RETURN count(n.only), count(n.l), count(n.f)",
        "MATCH (a)-[e:SELF]->(b) RETURN count(e), ID(a) = ID(b)",
        "MATCH (n:Geo) RETURN n.p",
        "MATCH (n:A) WHERE n.id > 1490 RETURN count(n), collect(n.id)",
        "CALL db.labels() YIELD label RETURN label ORDER BY label",
        "CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey "
        "ORDER BY propertyKey",
        "CALL db.indexes() YIELD label, properties RETURN label, properties "
        "ORDER BY label",
    ]

    def __init__(self):
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        # EFFECTS_THRESHOLD 0 puts every write on the effects path;
        # EFFECTS_VERSION 3 because C still emits v2 by default. No replica: the
        # whole point is that this path does not need one.
        self.env, self.db = Env(env='oss',
                moduleArgs='EFFECTS_THRESHOLD 0 EFFECTS_VERSION 3',
                useAof=True)
        self.con = self.env.getConnection()

    def _settle_aof_on_an_empty_dataset(self):
        # The runner started the server with --appendonly yes on an empty
        # dataset, so the base snapshot in the manifest is empty and the graph
        # can only come back from the incremental records. This waits for that
        # initial rewrite to finish and checks the instance really is running
        # on the AOF.
        #
        # appendfsync always so a query's records are on disk by the time its
        # reply returns, rather than relying on timing
        self.con.config_set("appendfsync", "always")

        deadline = time.time() + 60
        while time.time() < deadline:
            info = self.con.info("persistence")
            if (info.get("aof_enabled") == 1 and
                    info.get("aof_rewrite_in_progress") == 0):
                return
            time.sleep(0.2)

        raise Exception("AOF never finished its initial rewrite")

    def _aof_bytes(self):
        """Everything in the incremental AOF files, concatenated.

        Located through the manifest rather than by guessing Redis' file
        naming -- the same approach test_replica_divergence.py takes, and for
        the same reason.
        """
        d = self.con.config_get("dir")["dir"]
        sub = self.con.config_get("appenddirname")["appenddirname"]
        base = self.con.config_get("appendfilename")["appendfilename"]
        aof_dir = os.path.join(d, sub)

        out = b""
        with open(os.path.join(aof_dir, base + ".manifest")) as f:
            for line in f:
                toks = line.split()
                kv = dict(zip(toks[0::2], toks[1::2]))
                # type 'i' is an incremental file; 'b' is the base snapshot,
                # which is what we are asserting does NOT carry the graph
                if kv.get("type") != "i":
                    continue
                p = os.path.join(aof_dir, kv["file"])
                if os.path.exists(p):
                    with open(p, "rb") as fh:
                        out += fh.read()
        return out

    def _probe_all(self):
        g = Graph(self.con, GRAPH_ID)
        return [g.ro_query(q).result_set for q in self.PROBES]

    def test01_a_graph_rebuilds_from_an_effects_only_aof(self):
        self._settle_aof_on_an_empty_dataset()

        g = Graph(self.con, GRAPH_ID)
        for q in self.WORKLOAD:
            g.query(q)

        # THE MECHANISM CHECK, and it is not optional. Rust's version rests on
        # effects reaching the AOF whether or not a replica is attached. That is
        # a claim about their emitter, so it is verified here rather than
        # assumed: if C only built an effects buffer when a replica existed, the
        # AOF would hold GRAPH.QUERY instead and the graph would come back by
        # query replay -- passing this test while exercising nothing it is for.
        aof = self._aof_bytes()
        n_effect = aof.count(b"GRAPH.EFFECT")
        n_query  = aof.count(b"GRAPH.QUERY")

        self.env.assertTrue(n_effect > 0,
                message=f"no GRAPH.EFFECT in the AOF ({len(aof)} bytes, "
                        f"{n_query} GRAPH.QUERY): effects are not reaching the "
                        f"AOF without a replica attached, so a rebuild here "
                        f"would be query replay and this test would prove "
                        f"nothing")

        # AND NO QUERY REPLAY ALONGSIDE THEM. Asserting only that effects are
        # present closes the door on "effects absent, queries present" and
        # leaves it open on "effects present, queries ALSO present" -- in which
        # case query replay is what rebuilds the graph, the effects are
        # redundant, and this test stays green while the thing it exists to
        # prove has quietly stopped being true.
        #
        # Zero is the right expectation today because the verbatim fallback was
        # removed. If some path later needs a query in the AOF legitimately,
        # this fails loudly and someone has to decide whether the effect path is
        # still the carrier -- which is the point.
        self.env.assertEqual(n_query, 0,
                message=f"{n_query} GRAPH.QUERY in the AOF alongside "
                        f"{n_effect} GRAPH.EFFECT: something replayed verbatim, "
                        f"so the rebuild below does not establish that effects "
                        f"can carry a graph on their own")

        before = self._probe_all()
        self.env.assertTrue(before[0][0][0] > 0,
                message="the workload produced an empty graph")

        # restart: with appendonly on, the instance comes back from the AOF
        self.env.stop()
        self.env.start()
        self.con = self.env.getConnection()

        # THE RESTART HAS TO BE ON THE AOF. Without this the probes below
        # pass just as well against a server that came back from an RDB, which
        # is exactly what used to happen -- see the note at the top of the file.
        self.env.assertEqual(
                self.con.info("persistence").get("aof_enabled"), 1,
                message="the restarted instance is not running on the AOF, so "
                        "the probes below say nothing about effects replay")

        after = self._probe_all()

        for q, a, b in zip(self.PROBES, before, after):
            self.env.assertEqual(a, b,
                    message=f"AOF replay did not reproduce the graph.\n"
                            f"      probe: {q}\n"
                            f"      before: {a}\n"
                            f"      after:  {b}")

        # Nothing further to assert here. What makes the effects the carrier is
        # established above -- effects present, no queries alongside them, and
        # a base snapshot taken while the dataset was empty, which
        # _settle_aof_on_an_empty_dataset is what guarantees. An earlier version
        # repeated the effect-count assertion at this point under a comment
        # about the base snapshot, which is a claim that assertion does not
        # make.
