"""R768: recall@10 counted by distance as well as by id: a returned node counts if its exact distance
is at most the 10th true neighbour's (+1e-6), so exact ties (duplicate vectors) are not misses.
Also the queries with no true neighbour found at ef 100.  tiecheck.py <out dir> <arm>..."""
import json, os, sys
import numpy as np
D = os.path.expanduser("~/r768/data")
base = np.load(os.path.join(D, "base.npy"), mmap_mode="r")
Q = np.load(os.path.join(D, "query.npy")).astype(np.float64)
gt = np.load(os.path.join(D, "gt10.npy"))
out, arms = sys.argv[1], sys.argv[2:]
gd = np.array([[((np.asarray(base[x], dtype=np.float64) - Q[q]) ** 2).sum() for x in gt[q]] for q in range(len(gt))])
res = {}
for a in arms:
    for ef in (10, 40, 100):
        ids = np.load(os.path.join(out, f"{a}.res_ef{ef}.npz"))["ids"]
        by_id = by_d = 0
        zero = []
        for q in range(len(gt)):
            got = ids[q][ids[q] >= 0]
            h = len(set(got.tolist()) & set(gt[q].tolist()))
            by_id += h
            d = ((np.asarray(base[got], dtype=np.float64) - Q[q]) ** 2).sum(axis=1)
            by_d += int((d <= gd[q, 9] + 1e-6).sum())
            if h == 0:
                zero.append(q)
        res[f"{a}_ef{ef}"] = dict(recall_by_id=by_id / (10 * len(gt)), recall_by_distance=by_d / (10 * len(gt)),
                                  queries_no_hit=len(zero), no_hit_first=zero[:10])
        print(a, ef, json.dumps(res[f"{a}_ef{ef}"]), flush=True)
json.dump(res, open(os.path.join(out, "tiecheck.json"), "w"), indent=1)
