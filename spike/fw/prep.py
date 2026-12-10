"""FW (#4030): the Mac data for MF's driver at 1M, and for arm T's two halves.

  prep.py <sift1m_base.bin> <query.npy> <home>

Writes <home>/b0/base.npy (SIFT1M base, 1M x 128 f32, from the raw little-endian file),
<home>/b0/query.npy (the 1,000 queries the Mac smoke used: SIFT's, as checked against
.handover/data), and exact top-10 ids by squared L2 for those queries:
  gt10.npy    over all 1M ids;
  gt10_a.npy  over ids 0..499,999 (graph A's nodes, node id = row);
  gt10_b.npy  over ids 500,000..999,999, as row - 500,000 (graph B's node ids).
"""
import os, sys
import numpy as np


def top10(X, Q, off=0):
    xx = (X * X).sum(1)
    out = np.zeros((len(Q), 10), np.int32)
    for s in range(0, len(Q), 50):
        q = Q[s:s + 50]
        d = xx[None, :] - 2 * (q @ X.T)
        part = np.argpartition(d, 10, axis=1)[:, :10]
        order = np.take_along_axis(d, part, 1).argsort(1)
        out[s:s + 50] = np.take_along_axis(part, order, 1) + off
    return out


def main():
    raw, qpath, home = sys.argv[1:4]
    os.makedirs(os.path.join(home, "b0"), exist_ok=True)
    B = np.memmap(raw, dtype=np.float32, mode="r").reshape(-1, 128)
    assert B.shape == (1_000_000, 128), B.shape
    dst = np.lib.format.open_memmap(os.path.join(home, "b0", "base.npy"), mode="w+",
                                    dtype=np.float32, shape=B.shape)
    dst[:] = B
    dst.flush()
    Q = np.load(qpath).astype(np.float32)
    np.save(os.path.join(home, "b0", "query.npy"), Q)
    X = np.asarray(B, dtype=np.float32)
    np.save(os.path.join(home, "b0", "gt10.npy"), top10(X, Q))
    np.save(os.path.join(home, "b0", "gt10_a.npy"), top10(X[:500_000], Q))
    np.save(os.path.join(home, "b0", "gt10_b.npy"), top10(X[500_000:], Q))
    print("ok", Q.shape)


if __name__ == "__main__":
    main()
