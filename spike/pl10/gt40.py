import numpy as np, sys, time
H = "/private/tmp/claude-501/s/569783219485/scratchpad/fw/b0"
B = np.load(H + "/base.npy", mmap_mode="r")
Q = np.load(H + "/query.npy").astype(np.float32)
G10 = np.load(H + "/gt10.npy")
K = 40
qn = (Q * Q).sum(1)[:, None]
best_d = np.full((len(Q), K), np.inf, dtype=np.float32)
best_i = np.zeros((len(Q), K), dtype=np.int64)
t = time.time()
for s in range(0, len(B), 100_000):
    b = np.asarray(B[s:s + 100_000], dtype=np.float32)
    d = qn - 2 * Q @ b.T + (b * b).sum(1)[None, :]
    idx = np.argpartition(d, K, axis=1)[:, :K]
    dd = np.take_along_axis(d, idx, 1)
    cd = np.concatenate([best_d, dd], 1)
    ci = np.concatenate([best_i, idx + s], 1)
    o = np.argsort(cd, 1, kind="stable")[:, :K]
    best_d = np.take_along_axis(cd, o, 1)
    best_i = np.take_along_axis(ci, o, 1)
np.save(sys.argv[1], best_i)
agree = np.mean([len(set(best_i[q, :10]) & set(G10[q].tolist())) / 10 for q in range(len(Q))])
print(f"gt40 {best_i.shape} in {time.time()-t:.1f} s; top-10 agrees with gt10: {agree:.4f}")
