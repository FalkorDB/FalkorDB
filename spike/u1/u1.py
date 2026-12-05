"""U1 (#4030): the write path with rewrites of recent ids, on the Mac (ratios only).

20k SIFT (first 20k of .handover/data/sift128_200000_base.bin) in UNWINDs of 1,000 creates; after
each create batch from the 3rd on, one UNWIND of 100 updates (SET n.e to a fresh SIFT vector taken
from beyond the 20k) of distinct ids drawn from the last ~2,000 created, so 9% of writes are
rewrites. Merges held off (VMERGE K 1000) so every vector stays in W or a frozen graph built by W.
Per-insert cost from VSTATS' u1_* counters; recall@10 at ef 10 / 40 / 100 against brute force
over the final 20k vectors (each id's last vector), before any merge.

  u1.py MODE PORT TAG     MODE = eager | over1 (overwrite, ghosts on) | over0 (overwrite, ghosts off)
"""
import json, os, subprocess, sys, time
import numpy as np
import redis

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SO = os.path.join(W, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(W, ".handover", "data", "sift128_200000_")
OUT = os.path.join(W, "spike", "u1", "out")
N, NU, BATCH = 20000, 100, 1000
G = "u1"
ENV = {"FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
       "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
       "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_GUARD": "2", "FALKORDB_VECTOR_W_LBUILD": "64",
       "FALKORDB_VECTOR_DELSTEP": "C3f", "FALKORDB_VECTOR_REPASS": "0"}
MODES = {"eager": ("eager", "0"), "over1": ("overwrite", "1"), "over0": ("overwrite", "0")}
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def main(mode, port, tag):
    raw = np.fromfile(DATA + "base.bin", dtype="<f4").reshape(-1, 128)
    B = raw[:N].copy()
    extra = raw[N:N + 40000]
    Q = np.fromfile(DATA + "query.bin", dtype="<f4").reshape(-1, 128)[:1000]
    rng = np.random.default_rng(7)
    final = B.copy()
    plan = []  # (create text, update text or None)
    k = 0
    for s in range(0, N, BATCH):
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, s + BATCH))
        ctext = f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})"
        utext = None
        if s >= 2 * BATCH:
            hi = s + BATCH
            ids = rng.choice(np.arange(hi - 2000, hi), NU, replace=False)
            ups = []
            for j in ids:
                final[j] = extra[k]
                ups.append(f"[{int(j)},{vec(extra[k])}]")
                k += 1
            utext = f"UNWIND [{','.join(ups)}] AS r MATCH (n:V) WHERE id(n) = r[0] SET n.e = vecf32(r[1])"
        plan.append((ctext, utext))
    # truth over the final vectors (as sent: one decimal, as `vec` rounds)
    F = np.round(final.astype(np.float64), 1)
    fn = (F ** 2).sum(1)
    T = []
    for s in range(0, len(Q), 100):
        q = Q[s:s + 100].astype(np.float64)
        d = fn[None, :] - 2 * q @ F.T
        T.append(np.argsort(d, axis=1)[:, :10])
    T = np.concatenate(T)

    wr, gh = MODES[mode]
    env = {k_: v for k_, v in os.environ.items() if not k_.startswith("FALKORDB_")}
    env.update(ENV)
    env["FALKORDB_VECTOR_WREWRITE"] = wr
    env["FALKORDB_VECTOR_GHOST"] = gh
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, f"{tag}.log")
    if os.path.exists(log):
        os.remove(log)
    p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                          "--logfile", log, "--loadmodule", SO, "THREAD_COUNT", "8"],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    try:
        assert "Module 'graph' loaded" in open(log).read()
        c.execute_command("GRAPH.DEBUG", "VMERGE", "K", "1000")
        c.execute_command("GRAPH.QUERY", G, INDEX)
        time.sleep(0.5)
        c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
        lat_c, lat_u = [], []
        t0 = time.time()
        for ctext, utext in plan:
            t = time.perf_counter()
            c.execute_command("GRAPH.QUERY", G, ctext)
            lat_c.append(time.perf_counter() - t)
            if utext:
                t = time.perf_counter()
                r = c.execute_command("GRAPH.QUERY", G, utext)
                lat_u.append(time.perf_counter() - t)
        t_ing = time.time() - t0
        time.sleep(0.5)
        st = vstats(c)
        cnt = c.execute_command("GRAPH.RO_QUERY", G, "MATCH (n:V) RETURN count(n)")[1][0][0]
        # every node found by its own vector (k = 1 at ef 100), and recall
        reads = {}
        for ef in (10, 40, 100):
            s0, hit = vstats(c), 0
            for i in range(len(Q)):
                r = c.execute_command("GRAPH.RO_QUERY", G,
                                      f"CALL db.idx.vector.queryNodes('V', 'e', {ef}, vecf32({vec(Q[i])})) "
                                      f"YIELD node RETURN node.i")[1][:10]
                hit += len({row[0] for row in r} & set(T[i].tolist()))
            s1 = vstats(c)
            q = s1["q_count"] - s0["q_count"]
            reads[ef] = {"recall": round(hit / (len(Q) * 10), 4),
                         "dist_per_q": round((s1["q_dist_evals"] - s0["q_dist_evals"]) / q, 1)}
        knn_all = c.execute_command("GRAPH.RO_QUERY", G,
                                    f"CALL db.idx.vector.queryNodes('V', 'e', 30000, vecf32({vec(Q[0])})) "
                                    f"YIELD node RETURN count(DISTINCT node.i)")[1][0][0]
        u = {k_: v for k_, v in st.items() if k_.startswith("u1_")}
        rw, pl = max(u["u1_rewrites"], 1), max(u["u1_plain_inserts"], 1)
        row = dict(t=time.strftime("%H:%M:%S"), mode=mode, tag=tag, count=cnt, knn_all=knn_all,
                   ingest_s=round(t_ing, 2),
                   create_p50_ms=round(float(np.percentile(np.array(lat_c) * 1000, 50)), 1),
                   update_p50_ms=round(float(np.percentile(np.array(lat_u) * 1000, 50)), 1),
                   rewrite_us=round((u["u1_ns_unlink"] + u["u1_ns_rw_insert"]) / rw / 1000, 1),
                   rewrite_unlink_us=round(u["u1_ns_unlink"] / rw / 1000, 1),
                   rewrite_insert_us=round(u["u1_ns_rw_insert"] / rw / 1000, 1),
                   rewrite_dist=round((u["u1_dist_unlink"] + u["u1_dist_rw_insert"]) / rw, 1),
                   rewrite_unlink_dist=round(u["u1_dist_unlink"] / rw, 1),
                   plain_us=round(u["u1_ns_plain_insert"] / pl / 1000, 1),
                   plain_dist=round(u["u1_dist_plain_insert"] / pl, 1),
                   apply_us_per_vector=round(st["ns_apply"] / (rw + pl) / 1000, 1),
                   shortcut_share=round(u["u1_shortcut_ok"] / max(u["u1_shortcut_ok"] + u["u1_scans"], 1), 3),
                   scan_us=round(u["u1_ns_scan"] / max(u["u1_scans"], 1) / 1000, 1),
                   inlinks_per_rewrite=round(u["u1_inlinks"] / rw, 1),
                   freezes=st["freezes"], reads=reads, u1=u,
                   cow={k_: st[k_] for k_ in ("cow_blocks", "cow_block_bytes", "cow_copies", "cow_bytes", "ns_cow", "ns_set_list", "ns_apply", "inserts")},
                   ghosts=st["ghosts"], orphans_kept=st["orphans_kept"], reissues=st["reissues"])
        print(json.dumps(row), flush=True)
        with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    finally:
        try:
            c.shutdown(nosave=True)
        except redis.ConnectionError:
            pass
        p.wait(30)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
