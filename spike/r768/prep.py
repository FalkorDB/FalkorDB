"""R768 (#4030): Cohere 1M (VectorDBBench's cohere_medium_1m: Wikipedia embedded with Cohere, 768
dimensions, cosine) to the driver's files.

  prep.py prep      ~/data/*.parquet -> ~/r768/data/base.npy, query.npy (both unit length, float32),
                    gt10.npy (VectorDBBench's neighbors, top 10, as node ids), train_ids.npy, norms
  prep.py gtcheck   brute force (float64, exact) on the first 100 queries against gt10.npy
  prep.py texts     ~/r768/data/texts.txt: 1,000 lines of UNWIND 1,000, MF's form, '%.9g' (exact f32)

Ours supports euclidean only at d264fa4f9 (graph/src/graph/graph.rs:3692-3694), so every vector and
query is scaled to unit length: on unit vectors |a-b|^2 = 2 - 2 cos(a, b), the same ranking as
cosine. Node j is row j of shuffle_train.parquet (the train file VectorDBBench loads by default,
USE_SHUFFLED_DATA=True); the graph is fresh, so CREATE order gives node ids 0..N-1, checked after
each load (id(n) = n.i).
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
import pyarrow.parquet as pq

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "data")
D = os.path.join(HOME, "r768", "data")
OUT = os.path.join(HOME, "r768", "out")
N, DIM = 1_000_000, 768


def emb(path):
    t = pq.read_table(path)
    ids = t.column("id").to_numpy()
    col = t.column("emb").combine_chunks()
    vals = col.flatten().to_numpy(zero_copy_only=False)
    x = vals.reshape(len(ids), -1)
    return ids, x, str(col.type)


def unit(x):
    x = x.astype(np.float64)
    n = np.linalg.norm(x, axis=1)
    return (x / n[:, None]).astype(np.float32), n


def cmd_prep():
    os.makedirs(D, exist_ok=True)
    t = time.time()
    tid, tx, ttype = emb(os.path.join(SRC, "shuffle_train.parquet"))
    assert tx.shape == (N, DIM), tx.shape
    base, bn = unit(tx)
    del tx
    np.save(os.path.join(D, "base.npy"), base)
    np.save(os.path.join(D, "train_ids.npy"), tid)
    qid, qx, qtype = emb(os.path.join(SRC, "test.parquet"))
    query, qn = unit(qx)
    g = pq.read_table(os.path.join(SRC, "neighbors.parquet"))
    gid = g.column("id").to_numpy()
    nb = g.column("neighbors_id").to_pylist()
    width = len(nb[0])
    by_q = {int(q): r for q, r in zip(gid, nb)}
    inv = np.full(int(tid.max()) + 1, -1, dtype=np.int64)
    inv[tid] = np.arange(N)
    assert (inv[tid] == np.arange(N)).all() and len(np.unique(tid)) == N
    gt = np.array([inv[np.array(by_q[int(q)][:10])] for q in qid], dtype=np.int64)
    assert (gt >= 0).all()
    np.save(os.path.join(D, "query.npy"), query)
    np.save(os.path.join(D, "gt10.npy"), gt)
    np.save(os.path.join(D, "query_ids.npy"), qid)
    info = dict(train_type=ttype, test_type=qtype, n_train=int(len(tid)), n_test=int(len(qid)),
                gt_width=width, train_id_min=int(tid.min()), train_id_max=int(tid.max()),
                train_norm_min=float(bn.min()), train_norm_max=float(bn.max()),
                train_norm_mean=float(bn.mean()), test_norm_min=float(qn.min()),
                test_norm_max=float(qn.max()), unit_norm_max_dev=float(np.abs(
                    np.linalg.norm(base[:10000].astype(np.float64), axis=1) - 1).max()),
                train_ids_in_row_order=bool((tid == np.arange(N)).all()),
                secs=round(time.time() - t, 1))
    print(json.dumps(info))
    json.dump(info, open(os.path.join(OUT, "prep.json"), "w"), indent=1)


def cmd_gtcheck():
    base = np.load(os.path.join(D, "base.npy"), mmap_mode="r")
    Q = np.load(os.path.join(D, "query.npy"))[:100].astype(np.float64)
    gt = np.load(os.path.join(D, "gt10.npy"))[:100]
    B = np.asarray(base, dtype=np.float64)
    # squared L2 on the stored (unit, float32) vectors, in float64: |b|^2 + |q|^2 - 2 b.q
    DD = (B * B).sum(axis=1)[:, None] + (Q * Q).sum(axis=1)[None, :] - 2.0 * (B @ Q.T)
    rows, same_set, same_order, overlap = [], 0, 0, 0
    for qi in range(100):
        d = DD[:, qi]
        top = np.argsort(d, kind="stable")[:12]
        mine = top[:10]
        theirs = gt[qi]
        ov = len(set(mine.tolist()) & set(theirs.tolist()))
        overlap += ov
        same_set += ov == 10
        same_order += (mine == theirs).all()
        rows.append(dict(q=qi, overlap=ov, d10=float(d[top[9]]), d11=float(d[top[10]]),
                         theirs_d=[float(d[x]) for x in theirs], mine=mine.tolist(),
                         theirs=theirs.tolist()))
    res = dict(queries=100, same_set=int(same_set), same_order=int(same_order),
               mean_overlap=overlap / 1000)
    print(json.dumps(res))
    json.dump(dict(summary=res, rows=rows), open(os.path.join(OUT, "gtcheck.json"), "w"))


def chunk(s):
    base = np.load(os.path.join(D, "base.npy"), mmap_mode="r")
    part = np.asarray(base[s:s + 1000])
    rows = ",".join(f"[{s + j},[{','.join(map('%.9g'.__mod__, part[j].tolist()))}]]"
                    for j in range(len(part)))
    return f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n"


def cmd_texts():
    t = time.time()
    path = os.path.join(D, "texts.txt")
    with mp.Pool(16) as pool, open(path, "w") as f:
        for line in pool.imap(chunk, range(0, N, 1000), chunksize=4):
            f.write(line)
    # exact round trip: '%.9g' of a float32, parsed as f64 and cast back to f32
    base = np.load(os.path.join(D, "base.npy"), mmap_mode="r")
    first = open(path).readline()
    v = first.split("[[0,[", 1)[1].split("]", 1)[0]
    back = np.array([float(x) for x in v.split(",")], dtype=np.float64).astype(np.float32)
    info = dict(texts_bytes=os.path.getsize(path), secs=round(time.time() - t, 1),
                row0_exact=bool((back == base[0]).all()))
    print(json.dumps(info))
    json.dump(info, open(os.path.join(OUT, "texts.json"), "w"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"prep": cmd_prep, "gtcheck": cmd_gtcheck, "texts": cmd_texts}[sys.argv[1]]()
