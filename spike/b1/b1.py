"""B1 driver (spike, never merged). usage: b1.py cost|recall [port]"""
import json, os, statistics, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "w1"))
import w1
from w1 import q, vec, vstats, read_f32

G = "g"

def setmode(c, m):
    c.execute_command("GRAPH.DEBUG", "VBATCH", str(m))

def build(c, rows, d=128):
    if G in c.execute_command("GRAPH.LIST"):
        c.execute_command("GRAPH.DELETE", G)
    for s in range(0, len(rows), 250):
        q(c, "UNWIND [" + ",".join(vec(r) for r in rows[s:s + 250]) + "] AS r CREATE (:V {e: vecf32(r)})")
    q(c, f"CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {{dimension: {d}, similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 10}}")

def write(c, rows):
    q(c, "CYPHER vecs=[" + ",".join(vec(r) for r in rows) + "] UNWIND $vecs AS v CREATE (:V {e: vecf32(v)})")

def cost(c):
    base = read_f32("sift128_200000_base.bin", 128, 5000)
    wv = read_f32("sift128_200000_base.bin", 128, 20000, skip=100000)
    for rnd, order in enumerate([(0, 1, 2, 3, 3, 2, 1, 0)]):
      for per, nq in ((10, 100), (100, 30), (1000, 10)):
        for m in order:
            setmode(c, m)
            build(c, base[:4000])
            c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
            lats = []
            for i in range(nq):
                t = time.time(); write(c, wv[i * per:(i + 1) * per]); lats.append(time.time() - t)
            v = vstats(c); ins = max(1, v["inserts"])
            print(json.dumps({"mode": m, "start": 4000, "per": per, "nq": nq, "load": os.getloadavg()[0],
                "p50_ms": round(statistics.median(lats) * 1e3, 2), "max_ms": round(max(lats) * 1e3, 2),
                "mean_ms": round(statistics.mean(lats) * 1e3, 2), "us_per_vec": round(statistics.mean(lats) * 1e6 / per, 1),
                "apply_us": round(v["ns_apply"] / ins / 1e3, 1), "search_us": round(v["ns_search"] / ins / 1e3, 1),
                "prune_us": round(v["ns_prune"] / ins / 1e3, 1), "back_us": round(v["ns_back_edges"] / ins / 1e3, 1)}), flush=True)

def recall(c, cn, ef_list=(10, 40), nwrite=100):
    base = np.array(read_f32("sift128_200000_base.bin", 128, 30000), dtype=np.float32)
    out = []
    for seed in range(cn):
        rng = np.random.default_rng(seed)
        centre = base[rng.integers(30000)]
        d2 = ((base - centre) ** 2).sum(1)
        held = np.argsort(d2)[:5000]
        heldset = set(held.tolist())
        rest = [i for i in range(30000) if i not in heldset][:6000]
        perm = rng.permutation(held)
        wi, qi = perm[:nwrite], perm[nwrite:nwrite + 100]
        for m, label in ((1, "batched+own"), (3, "batched+own capped"), (2, "batched, no own"), (0, "one at a time")):
            setmode(c, m)
            build(c, base[rest].tolist())
            if m == 0:
                for i in wi:
                    write(c, [base[i].tolist()])
            else:
                write(c, base[wi].tolist())
            # exact top-10 over everything in the index, by node order: prefill rows then writes
            allv = np.concatenate([base[rest], base[wi]])
            res = {}
            for ef in ef_list:
                hit = 0
                for i in qi:
                    tru = set(np.argsort(((allv - base[i]) ** 2).sum(1))[:10].tolist())
                    r = c.execute_command("GRAPH.RO_QUERY", G, f"CALL db.idx.vector.queryNodes('V','e',10,vecf32({vec(base[i].tolist())})) YIELD node RETURN id(node)")
                    got = {x[0] for x in r[1]}
                    hit += len(got & tru)
                res[ef] = hit / (10 * len(qi))
            print(json.dumps({"seed": seed, "mode": label, "nwrite": nwrite, "recall@10": res}), flush=True)

if __name__ == "__main__":
    what = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 27431
    proc, c = w1.start("native", port)
    try:
        if what == "cost": cost(c)
        elif what == "recall":
            recall(c, 3, nwrite=int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    finally:
        proc.terminate()
