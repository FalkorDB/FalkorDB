import sys, h5py, numpy as np
src, pre, n, nq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
with h5py.File(src, 'r') as f:
    print({k: f[k].shape for k in f.keys()}, dict(f.attrs))
    base = np.asarray(f['train'][:n], dtype=np.float32)
    qs = np.asarray(f['test'][:nq], dtype=np.float32)
# exact top-10 on the subset, squared L2, ties broken by id (stable sort)
bn = (base.astype(np.float64) ** 2).sum(1)
nb = np.empty((nq, 10), dtype=np.uint32)
for i in range(0, nq, 100):
    q = qs[i:i + 100].astype(np.float64)
    d = bn[None, :] - 2.0 * q @ base.astype(np.float64).T + (q ** 2).sum(1)[:, None]
    nb[i:i + 100] = np.argsort(d, axis=1, kind='stable')[:, :10]
# check 20 queries with a direct float64 loop
for k in range(20):
    d = ((base.astype(np.float64) - qs[k]) ** 2).sum(1)
    assert set(np.argsort(d, kind='stable')[:10]) == set(nb[k]), k
base.tofile(pre + 'base.bin'); qs.tofile(pre + 'query.bin'); nb.tofile(pre + 'truth.bin')
open(pre + 'meta.txt', 'w').write(f"{base.shape[0]} {base.shape[1]} {nq}\n")
print("wrote", base.shape, qs.shape, nb.shape)
