# VS1: SIFT1M base .fvecs (int32 dim, then dim float32, per vector) to raw little-endian f32.
import sys
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.int32)
d = int(a[0])
v = a.reshape(-1, d + 1)
assert (v[:, 0] == d).all()
v[:, 1:].copy().view(np.float32).astype("<f4").tofile(sys.argv[2])
print(v.shape[0], d)
