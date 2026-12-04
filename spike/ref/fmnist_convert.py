import sys, h5py, numpy as np
src, pre, nq = sys.argv[1], sys.argv[2], int(sys.argv[3])
with h5py.File(src, 'r') as f:
    print({k: f[k].shape for k in f.keys()}, dict(f.attrs))
    base = np.asarray(f['train'], dtype=np.float32)
    qs = np.asarray(f['test'][:nq], dtype=np.float32)
    nb = np.asarray(f['neighbors'][:nq, :10], dtype=np.uint32)
# sanity: exact top-10 for 20 queries by brute force
for q in range(20):
    d = ((base - qs[q]) ** 2).sum(1)
    top = np.argsort(d, kind='stable')[:10]
    assert len(set(top) & set(nb[q])) >= 9, (q, top, nb[q])
base.tofile(pre + 'base.bin'); qs.tofile(pre + 'query.bin'); nb.tofile(pre + 'truth.bin')
open(pre + 'meta.txt', 'w').write(f"{base.shape[0]} {base.shape[1]} {nq}\n")
print("wrote", base.shape, qs.shape, nb.shape)
