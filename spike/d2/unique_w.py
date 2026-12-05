"""D1: recall@10 and distance evals per query on 16k unique SIFT vectors, 0% deleted, ef 10 and 40 (w3a.py's 0% cells)."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verify"))
import numpy as np
from vlib import *
N, NQ = 16000, 1000
proc, c = start_server(int(sys.argv[1]), True)
base = read_f32(DATA + "base.bin", N)
B = np.array(base, dtype=np.float32)
with open(DATA + "query.bin", "rb") as f:
    Q = np.frombuffer(f.read(NQ * D * 4), dtype=np.float32).reshape(NQ, D)
g = "d2u"
try:
    load(c, g, base[:N // 2], list(range(N // 2)))
    create_index(c, g, extra=", efRuntime: 1")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.2)
    # SPIKE D2: the second half arrives by writes (batches of 100), so the writer's guard runs.
    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
    load(c, g, base[N // 2:], list(range(N // 2, N)), batch=100)
    guard_stats(c)
    d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ B.T + (B ** 2).sum(1)[None, :]
    truth = np.argsort(d2, axis=1)[:, :10]
    for ef in (10, 40):
        c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
        hit = 0
        for qi in range(NQ):
            r = knn(c, g, Q[qi].tolist(), k=ef)
            hit += len(set(x[0] for x in r[:10]) & set(truth[qi].tolist()))
        flat = c.execute_command("GRAPH.DEBUG", "VSTATS"); st = dict(zip(flat[::2], flat[1::2]))
        print(json.dumps(dict(ef=ef, recall=hit / (NQ * 10), evals=st["q_dist_evals"] / max(1, st["q_count"]))), flush=True)
finally:
    c.shutdown(nosave=True); proc.wait()
