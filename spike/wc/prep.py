"""WC (#4030): the single-CREATE texts for the first 200,000 SIFT vectors and their recall truth.

  prep.py <fw b0 dir> <out dir>
Writes <out>/texts_s200k.txt (one CREATE per line) and <out>/gt10_200k.npy (top 10 of base[:200k]
for each of the 1,000 queries, by exact L2).
"""
import os, sys
import numpy as np

b0, out = sys.argv[1], sys.argv[2]
N = 200_000
base = np.load(os.path.join(b0, "base.npy"), mmap_mode="r")[:N].astype(np.float32)
Q = np.load(os.path.join(b0, "query.npy")).astype(np.float32)
with open(os.path.join(out, "texts_s200k.txt"), "w") as f:
    for v in base:
        f.write("CREATE (:V {e: vecf32([" + ",".join(f"{x:.1f}" for x in v) + "])})\n")
bn = (base ** 2).sum(1)
T = np.empty((len(Q), 10), dtype=np.int64)
for i in range(0, len(Q), 100):
    q = Q[i:i + 100]
    d = bn[None, :] - 2 * q @ base.T
    idx = np.argpartition(d, 10, axis=1)[:, :10]
    for j in range(len(q)):
        T[i + j] = idx[j][np.argsort(d[j, idx[j]])]
np.save(os.path.join(out, "gt10_200k.npy"), T)
print("ok", T.shape)
