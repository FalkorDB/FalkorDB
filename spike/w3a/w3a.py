"""W3a: recall and distance evals under deletes, skip / one hop / two hops (one server, one build)."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verify"))
import numpy as np
from vlib import *
N, NQ = 16000, 1000
proc, c = start_server(26421, True)
base = read_f32(DATA + "base.bin", N)
B = np.array(base, dtype=np.float32)
qs = read_f32(DATA + "query.bin", NQ) if False else None
with open(DATA + "query.bin", "rb") as f:
    Q = np.frombuffer(f.read(NQ * D * 4), dtype=np.float32).reshape(NQ, D)
g = "w3a"
def vstats():
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))
try:
    load(c, g, base, list(range(N)))
    t = time.time()
    # efRuntime 1: the search uses L = max(efRuntime, k), so k = ef gives L = ef
    create_index(c, g, extra=", efRuntime: 1")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.2)
    print("build s", round(time.time() - t, 1), flush=True)
    perm = np.random.RandomState(7).permutation(N)
    dead = set()
    out = []
    for pct in (0, 5, 10, 20, 40):
        want = N * pct // 100
        new = [int(x) for x in perm[len(dead):want]]
        for s in range(0, len(new), 400):
            ch = new[s:s + 400]
            q(c, g, f"MATCH (n:V) WHERE n.i IN {ch} DELETE n")
        dead.update(new)
        live = np.array([i for i in range(N) if i not in dead])
        LB = B[live]
        d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ LB.T + (LB ** 2).sum(1)[None, :]
        truth = live[np.argsort(d2, axis=1)[:, :10]]
        for ef in (10, 40, 100):
            for mode in (0, 1, 2):
                c.execute_command("GRAPH.DEBUG", "VDEAD", mode)
                c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
                hit, lat = 0, []
                for qi in range(NQ):
                    t0 = time.perf_counter()
                    r = knn(c, g, Q[qi].tolist(), k=ef)
                    lat.append(time.perf_counter() - t0)
                    hit += len(set(x[0] for x in r[:10]) & set(truth[qi].tolist()))
                st = vstats()
                row = dict(pct=pct, ef=ef, mode=mode, recall=hit / (NQ * 10),
                           evals=st["q_dist_evals"] / max(1, st["q_count"]),
                           p50=float(np.percentile(lat, 50) * 1000))
                print(json.dumps(row), flush=True); out.append(row)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out.json"), "w"))
finally:
    c.shutdown(nosave=True); proc.wait()
