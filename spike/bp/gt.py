"""BP (#4030): exact top-40 (squared L2) of the first 200 SIFT queries over each graph's slice of
the 1M base rows: K=1 (all), K=2 (halves), K=4 (quarters). PL10's gt40.py, per slice; global row
ids. Saves <out>/gt40_K<K>_g<g>.npy and checks K=1's top 10 against gt10.npy.
  gt.py <out dir>"""
import numpy as np, sys, time
H = "/private/tmp/claude-501/s/569783219485/scratchpad/fw/b0"
B = np.load(H + "/base.npy", mmap_mode="r")
Q = np.load(H + "/query.npy").astype(np.float32)[:200]
G10 = np.load(H + "/gt10.npy")[:200]
K40, N = 40, len(B)
qn = (Q * Q).sum(1)[:, None]
t = time.time()
for K in (1, 2, 4):
    for g in range(K):
        lo, hi = g * N // K, (g + 1) * N // K
        bd = np.full((len(Q), K40), np.inf, dtype=np.float32)
        bi = np.zeros((len(Q), K40), dtype=np.int64)
        for s in range(lo, hi, 100_000):
            b = np.asarray(B[s:min(s + 100_000, hi)], dtype=np.float32)
            d = qn - 2 * Q @ b.T + (b * b).sum(1)[None, :]
            idx = np.argpartition(d, K40, axis=1)[:, :K40]
            dd = np.take_along_axis(d, idx, 1)
            cd = np.concatenate([bd, dd], 1)
            ci = np.concatenate([bi, idx + s], 1)
            o = np.argsort(cd, 1, kind="stable")[:, :K40]
            bd, bi = np.take_along_axis(cd, o, 1), np.take_along_axis(ci, o, 1)
        np.save(f"{sys.argv[1]}/gt40_K{K}_g{g}.npy", bi)
        if K == 1:
            agree = np.mean([len(set(bi[q, :10]) & set(G10[q].tolist())) / 10 for q in range(len(Q))])
            print(f"K=1 top-10 agrees with gt10: {agree:.4f}")
print(f"done in {time.time() - t:.1f} s")
