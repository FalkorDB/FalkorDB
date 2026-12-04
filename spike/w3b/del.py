"""W3b delete-cost driver (spike, never merged).

usage: FALKORDB_VECTOR_TOMB=0|1 del.py [port]

Per cell: a fresh graph of 12,000 SIFT nodes, then CREATE VECTOR INDEX with FALKORDB_VECTOR_F=4001,
so two frozen graphs of 4,001 and a W of 3,998. Then writes that delete 1, 10 or 100 random nodes
each (300, 100, 30 writes), no readers. Before and after the deletes: 300 KNN reads at k = 10 and
k = 100 (L = k), for the reader's distance evaluations and extra lookups per query.
"""
import json, os, random, statistics, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "w1"))
import w1  # noqa: E402

N, F = 12000, 4001


def reads(c, qs, k):
    before = w1.vstats(c)
    lat = []
    for qv in qs:
        t = time.time()
        w1.q(c, f"CALL db.idx.vector.queryNodes('V','e',{k},vecf32({w1.vec(qv)})) YIELD node, score RETURN score", ro=True)
        lat.append(time.time() - t)
    after = w1.vstats(c)
    n = after["q_count"] - before["q_count"]
    return {"k": k, "n": n, "p50_ms": round(statistics.median(lat) * 1e3, 3),
            "p99_ms": round(w1.pct(lat, .99) * 1e3, 3),
            "evals_q": round((after["q_dist_evals"] - before["q_dist_evals"]) / n, 1),
            "lookups_q": round((after["q_lookups"] - before["q_lookups"]) / n, 1),
            "graphs_q": round((after["q_graphs"] - before["q_graphs"]) / n, 2),
            "dups": after["q_dups"] - before["q_dups"]}


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 27431
    os.environ["FALKORDB_VECTOR_F"] = str(F)
    tomb = os.environ.get("FALKORDB_VECTOR_TOMB", "0")
    proc, c = w1.start("native", port)
    try:
        base = w1.read_f32("sift128_200000_base.bin", 128, N)
        qs = w1.read_f32("sift128_200000_base.bin", 128, 300, skip=150000)
        for per, nq in ((1, 300), (10, 100), (100, 30)):
            w1.prefill(c, "native", base, 128, N)
            r0 = [reads(c, qs, k) for k in (10, 100)]
            rnd = random.Random(per)
            victims = rnd.sample(range(N), per * nq)
            c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
            lats = []
            for i in range(nq):
                ids = victims[i * per:(i + 1) * per]
                t = time.time()
                w1.q(c, f"CYPHER ids={ids} UNWIND $ids AS x MATCH (n:V) WHERE id(n) = x DELETE n")
                lats.append(time.time() - t)
            vs = w1.vstats(c)
            r1 = [reads(c, qs, k) for k in (10, 100)]
            in_frozen = sum(1 for v in victims if v < 2 * F)
            res = {"tomb": tomb, "per": per, "nq": nq, "deletes": per * nq, "in_frozen": in_frozen,
                   "w_p50_ms": round(statistics.median(lats) * 1e3, 3),
                   "w_p99_ms": round(w1.pct(lats, .99) * 1e3, 3) if nq >= 100 else None,
                   "w_max_ms": round(max(lats) * 1e3, 3),
                   "per_write": {k: round(vs[k] / max(vs["publishes"], 1), 1) for k in
                                 ("removes", "ns_remove", "del_probes", "del_bm_writes", "dead_clone_bytes",
                                  "frozen_cow_bytes", "ns_dead_clone", "ns_apply", "cow_bytes", "w_clone_bytes")},
                   "publishes": vs["publishes"], "reads_before": r0, "reads_after": r1}
            print(json.dumps(res), flush=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
