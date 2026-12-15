"""VE1 (Mac smoke): the 200k SIFT files in .handover/data to the driver's inputs: the 1,000-row UNWIND
texts (MF's format), the 1,000 queries and their exact top 10 over the 200k as npy.
  prep_mac.py <data dir> <out dir>"""
import os, sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
B = np.fromfile(os.path.join(src, "sift128_200000_base.bin"), dtype="<f4").reshape(-1, 128)
Q = np.fromfile(os.path.join(src, "sift128_200000_query.bin"), dtype="<f4").reshape(-1, 128)
T = np.fromfile(os.path.join(src, "sift128_200000_truth.bin"), dtype="<i4").reshape(-1, 10)
vec = lambda v: "[" + ",".join(f"{x:.1f}" for x in v) + "]"
with open(os.path.join(out, "texts_200000.txt"), "w") as f:
    for s in range(0, len(B), 1000):
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, len(B))))
        f.write(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n")
np.save(os.path.join(out, "query.npy"), Q)
np.save(os.path.join(out, "gt10.npy"), T)
print(B.shape, Q.shape, T.shape, T[0])
