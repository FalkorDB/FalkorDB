"""MF (#4030): MW's run with folding and the cap (MW's mw.py, changed only as marked MF).

  mf.py prep                       the 1,000-row UNWIND texts (B0's query), built once
  mf.py run <cfg> <tag> [del]      ingest with the reader on, until one graph + 30 s; recall; memory;
                                   with `del`: 50,000 random deletes in batches of 1,000, reader on,
                                   until one graph + 30 s; recall over the survivors; then stop
cfg = f4 (ours, 4 merge threads, folding, cap 4) | o4 (ours, MW's settings) | fc1 (f4, cap 1:
smoke only, to make the writer wait).
Reader: one client, KNN k 40 (efRuntime 1, so L = 40), the SIFT queries in a loop.
MF_HOME (data root, default ~: b0/base.npy, query.npy, gt10.npy), MF_SO (the module), MF_OUT.
"""
import json, multiprocessing as mp, os, subprocess, sys, threading, time
import numpy as np
import redis

HOME = os.environ.get("MF_HOME", os.path.expanduser("~"))
OUT = os.environ.get("MF_OUT", os.path.join(HOME, "mf", "out"))
N = int(os.environ.get("MF_N", 1_000_000))
TEXTS = os.path.join(HOME, "mf", f"texts_{N}.txt")
G = "mw"
# MF: cfg -> (binary, port, merge threads, fold cap or None)
CFG = {"f4": ("ours", 26711, 4, 4), "o4": ("ours", 26701, 4, None), "fc1": ("ours", 26712, 4, 1)}
OURS_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0",
}
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "inserts", "ns_apply", "removes", "rebases", "mw_w_live",
           "mw_w_dead", "mw_frozen", "mw_frozen_recs", "mw_frozen_tombs", "mw_main_live",
           "mw_ns_write_cpu", "mw_writes",
           # MF
           "fc_started", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu", "fc_ns_wall",
           "fc_cap_skips", "fc_waits", "fc_ns_wait", "fc_ns_wait_max", "fc_w_max", "fc_p_max",
           "fc_unfolded", "fc_dist", "fc_merge_repicks", "fc_jobs", "m_undone", "m_rebase_anomaly")
TICK = os.sysconf("SC_CLK_TCK")


def rec(tag, **row):
    row = dict(tag=tag, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def base():
    return np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")


def queries():
    return np.load(os.path.join(HOME, "b0", "query.npy"))


def truth():
    return np.load(os.path.join(HOME, "b0", "gt10.npy"))


def knn_text(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def status(p):
    s = {}
    if not os.path.exists(f"/proc/{p}/status"):  # MF: the Mac smoke
        return {"VmRSS": 0, "VmHWM": 0}
    for line in open(f"/proc/{p}/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            s[k] = int(v.split()[0]) * 1024
    return s


def threads(p):
    """CPU seconds by role: pool (redis-server* threads: queries, reads and writes alike),
    bg (index workers / builder), main (the Redis main thread), other."""
    out = {"pool": 0.0, "bg": 0.0, "main": 0.0, "other": 0.0}
    if not os.path.exists(f"/proc/{p}/task"):  # MF: the Mac smoke
        out["total"] = 0.0
        return out
    for t in os.listdir(f"/proc/{p}/task"):
        try:
            raw = open(f"/proc/{p}/task/{t}/stat").read()
        except OSError:
            continue
        comm = raw[raw.index("(") + 1:raw.rindex(")")]
        f = raw.rsplit(")", 1)[1].split()
        v = (int(f[11]) + int(f[12])) / TICK
        if int(t) == p:
            out["main"] += v
        elif comm.startswith(("workers", "falkordb-index")):
            out["bg"] += v
        elif comm.startswith("redis-server"):
            out["pool"] += v
        else:
            out["other"] += v
    f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
    out["total"] = (int(f[11]) + int(f[12])) / TICK
    return out


def cmd_prep():
    B = base()
    with open(TEXTS, "w") as f:
        for s in range(0, N, 1000):
            rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, N)))
            f.write(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n")
    print("texts", os.path.getsize(TEXTS))


def start(cfg):
    binname, port, w, cap = CFG[cfg]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    if binname == "ours":
        env.update(OURS_ENV)
        env["FALKORDB_VECTOR_MERGE_THREADS"] = str(w)
    if cap is not None:  # MF: folding on, the cap N; the fold job gets a builder thread of its own
        env["FALKORDB_VECTOR_FOLD"] = "1"
        env["FALKORDB_VECTOR_FOLD_CAP"] = str(cap)
    # MF smoke only: a smaller F and fewer merge threads, so the writer outruns the merge on the Mac
    if os.environ.get("MF_F"):
        env["FALKORDB_VECTOR_F"] = os.environ["MF_F"]
    if os.environ.get("MF_MERGE_THREADS"):
        env["FALKORDB_VECTOR_MERGE_THREADS"] = os.environ["MF_MERGE_THREADS"]
    if os.environ.get("MF_MERGE_DELAY_MS"):
        env["FALKORDB_VECTOR_MERGE_DELAY_MS"] = os.environ["MF_MERGE_DELAY_MS"]
    so = os.environ.get("MF_SO") or os.path.join(HOME, binname, "target", "release", "libfalkordb.so")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, f"{cfg}.log"), "--loadmodule", so, "THREAD_COUNT", "16"]
    if cap is not None:
        args += ["INDEX_BUILD_THREAD_COUNT", "2"]
    err = open(os.path.join(OUT, f"{cfg}.err"), "a")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(os.path.join(OUT, f"{cfg}.log")).read()
    return p, c, args, env


def reader(port, stop_ev, path, k):
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    Q = queries()
    texts = [knn_text(Q[i], k) for i in range(len(Q))]
    rows, i = [], 0
    while not stop_ev.is_set():
        qi = i % len(texts)
        t0, t = time.time(), time.perf_counter()
        try:
            c.execute_command("GRAPH.RO_QUERY", G, texts[qi])
            ok = 1
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, qi, ok))
        i += 1
    np.save(path, np.array(rows))


class Sampler(threading.Thread):
    """Once a second: RSS, CPU by role, and ours' VSTATS subset."""

    def __init__(self, pid, port, ours):
        super().__init__(daemon=True)
        self.pid, self.c, self.ours, self.stop, self.rows = pid, redis.Redis(port=port, decode_responses=True), ours, False, []

    def run(self):
        while not self.stop:
            t = time.time()
            row = {"t": round(t, 3), "rss": status(self.pid)["VmRSS"], **threads(self.pid)}
            if self.ours:
                st = vstats(self.c)
                row.update({k: st.get(k) for k in VS_KEYS})
            self.rows.append(row)
            time.sleep(max(0, 1 - (time.time() - t)))


def one_graph(c, ours, smp, t_last, cap=1200):
    """Wait until one graph is left (ours: no frozen graph, W empty, no merge running; today's
    engine: its background threads idle for 3 s). Returns the time it was first seen, or None
    after `cap` seconds."""
    if not ours:
        while time.time() < t_last + cap:
            time.sleep(1)
            xs = smp.rows[-4:]
            if len(xs) == 4 and xs[-1]["bg"] - xs[0]["bg"] < 0.1 and xs[-1]["t"] > t_last + 3:
                # last second the background threads were busy
                busy = [r["t"] for a, r in zip(smp.rows, smp.rows[1:]) if r["bg"] - a["bg"] >= 0.05]
                return max([t_last] + busy)
        return None
    while time.time() < t_last + cap:
        st = vstats(c)
        running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
        if st["mw_frozen"] == 0 and st["mw_w_live"] == 0 and st["mw_w_dead"] == 0 and running == 0:
            return time.time()
        time.sleep(0.2)
    return None


def recall(c, tag, cfg, ours, Q, T, efs=(10, 40, 100), nq=None, ids_ok=None):
    nq = nq or len(Q)
    for ef in efs:
        texts = [knn_text(Q[i], ef) for i in range(nq)]
        st0 = vstats(c) if ours else None
        lat, hit = [], 0
        for qi in range(nq):
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", G, texts[qi])
            lat.append(time.perf_counter() - t)
            got = [row[0] for row in r[1][:10]]
            hit += len(set(got) & set(T[qi].tolist()))
        L = np.array(lat) * 1000
        row = dict(phase="recall", cfg=cfg, ef=ef, nq=nq, recall=round(hit / (nq * 10), 4),
                   p50_ms=round(float(np.percentile(L, 50)), 3),
                   p99_ms=round(float(np.percentile(L, 99)), 3))
        if ours:
            st1 = vstats(c)
            n_q = max(1, st1["q_count"] - st0["q_count"])
            row["evals"] = round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1)
            row["graphs"] = round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3)
        rec(tag, **row)


def settle_rss(c, p, cap=120):
    for j in range(100):  # evict the load queries' plans (1,000 literal vectors each)
        c.execute_command("GRAPH.RO_QUERY", G, f"RETURN {j} AS x{j}")
    xs, t0 = [], time.time()
    while True:
        xs.append(status(p)["VmRSS"])
        last = xs[-11:]
        if len(xs) > 10 and max(last) - min(last) < (1 << 20):
            return xs[-1], True
        if time.time() - t0 > cap:
            return xs[-1], False
        time.sleep(2)


def flush(c, ours, keep_id):
    """MF: in MW every W froze on a batch (5 batches of 1,000 to F 4,096; 1,000 batches), so W was
    empty after the last one. With the cap, a W that fills while N graphs wait freezes one or more
    batches later, so the last freeze need not fall on the last batch. So the driver sets a one-shot
    flag (`VFOLDLOG FREEZE`: the next write's apply freezes a non-empty W, unless capped) before the
    last batch. If W still holds anything after it (that apply saw the cap), up to 5 times: the flag
    again, then a surviving node's vector set to itself plus 0.5 in its first dimension and back
    (two updates; the same value is not a change). Returns (seconds, W's entries before, writes)
    or None if W was empty."""
    if not ours:
        return None
    st = vstats(c)
    w = st["mw_w_live"] + st["mw_w_dead"]
    if w == 0:
        return None
    v = np.array(base()[keep_id], dtype=np.float32)
    v2 = v.copy()
    v2[0] += 0.5
    t, n = time.perf_counter(), 0
    for _ in range(5):
        c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        for x in (v2, v):
            c.execute_command("GRAPH.QUERY", G, f"MATCH (n:V) WHERE id(n) = {keep_id} SET n.e = vecf32({vec(x)})")
            n += 1
        st = vstats(c)
        if st["mw_w_live"] + st["mw_w_dead"] == 0:
            break
    return round(time.perf_counter() - t, 3), w, n


def phase(c, p, cfg, tag, ours, smp, name, texts, port, keep_id=0):
    """Run `texts` as writes with the reader on; then wait for one graph + 30 s."""
    stop_ev = mp.Event()
    rp = mp.Process(target=reader, args=(port, stop_ev, os.path.join(OUT, f"{tag}.{name}.reader.npy"), 40))
    st0 = vstats(c) if ours else {}
    th0 = threads(p)
    rp.start()
    time.sleep(1)
    lat, t0 = [], time.time()
    texts = iter(texts)
    nxt = next(texts, None)
    while nxt is not None:
        text, nxt = nxt, next(texts, None)
        if nxt is None and ours:  # MF: the last batch freezes W (see flush)
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", G, text)
        lat.append((a, time.perf_counter() - t))
    fl = flush(c, ours, keep_id)  # MF
    t_last = time.time()
    th1 = threads(p)
    st1 = vstats(c) if ours else {}
    t_one = one_graph(c, ours, smp, t_last)
    reached = t_one is not None
    t_one = t_one or time.time()
    time.sleep(30)
    stop_ev.set()
    rp.join()
    th2 = threads(p)
    L = np.array([x[1] for x in lat]) * 1000
    row = dict(phase=name, cfg=cfg, batches=len(L), t0=t0, t_last=t_last, t_one=t_one,
               secs=round(t_last - t0, 1), one_graph_reached=reached, one_graph_after_last_s=round(t_one - t_last, 1),
               p50_ms=round(float(np.percentile(L, 50)), 1), p99_ms=round(float(np.percentile(L, 99)), 1),
               max_ms=round(float(L.max()), 1),
               cpu_writes={k: round(th1[k] - th0[k], 1) for k in th0},
               cpu_settle={k: round(th2[k] - th1[k], 1) for k in th0}, flush=fl)
    if ours:
        row["write_cpu_s"] = round((st1["mw_ns_write_cpu"] - st0["mw_ns_write_cpu"]) / 1e9, 2)
        row["writes"] = st1["mw_writes"] - st0["mw_writes"]
        row["w_apply_s"] = round((st1["ns_apply"] - st0["ns_apply"]) / 1e9, 2)
        row["freezes"] = st1["freezes"] - st0["freezes"]
        # MF: the fold and the writer's waits during the writes
        for k in ("fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu", "fc_cap_skips",
                  "fc_waits", "fc_ns_wait"):
            row[k] = st1.get(k, 0) - st0.get(k, 0)
    json.dump({"lat": lat}, open(os.path.join(OUT, f"{tag}.{name}.writes.json"), "w"))
    rec(tag, **row)


def clear_refs(pid):
    if os.path.exists(f"/proc/{pid}/clear_refs"):  # MF: the Mac smoke has none
        open(f"/proc/{pid}/clear_refs", "w").write("5")


def cmd_run(cfg, tag, deletes=False):
    binname, port, w, cap = CFG[cfg]
    w = int(os.environ.get("MF_MERGE_THREADS") or w)  # MF smoke only
    ours = binname == "ours"
    p, c, args, env = start(cfg)
    clear_refs(p.pid)
    rec(tag, phase="start", cfg=cfg, pid=p.pid, args=" ".join(args[1:]),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
        workers=c.execute_command("GRAPH.CONFIG", "GET", "INDEX_WORKER_THREADS"),
        vmerge=c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(w)) if ours else None,
        vp1=c.execute_command("GRAPH.DEBUG", "VP1") if ours else None, **status(p.pid))
    c.execute_command("GRAPH.QUERY", G, INDEX)
    smp = Sampler(p.pid, port, ours)
    smp.start()
    try:
        texts = (line.rstrip("\n") for line in open(TEXTS))
        phase(c, p.pid, cfg, tag, ours, smp, "ingest", texts, port)
        Q, T = queries(), truth()
        cnt = c.execute_command("GRAPH.RO_QUERY", G, "MATCH (n:V) RETURN count(n)")[1][0][0]
        rec(tag, phase="count", cfg=cfg, count=cnt, rss=status(p.pid)["VmRSS"], hwm=status(p.pid)["VmHWM"])
        recall(c, tag, cfg, ours, Q, T)
        rss, ok = settle_rss(c, p.pid)
        rec(tag, phase="mem", cfg=cfg, when="ingested", rss=rss, rss_mib=round(rss / 2**20, 1),
            settled=ok, hwm=status(p.pid)["VmHWM"], hwm_mib=round(status(p.pid)["VmHWM"] / 2**20, 1))
        if deletes:
            clear_refs(p.pid)
            rng = np.random.default_rng(4030)
            dele = np.sort(rng.choice(N, max(N // 20, 5000), replace=False))
            np.save(os.path.join(OUT, f"{tag}.deleted.npy"), dele)
            perm = rng.permutation(dele)
            dtexts = [f"UNWIND {perm[s:s + 1000].tolist()} AS i MATCH (n:V) WHERE id(n) = i DELETE n"
                      for s in range(0, len(perm), 1000)]
            rec(tag, phase="explain", plan=c.execute_command(
                "GRAPH.EXPLAIN", G, "UNWIND [1, 2] AS i MATCH (n:V) WHERE id(n) = i DELETE n"))
            survivor = int(np.setdiff1d(np.arange(min(N, 10000)), dele)[0])
            phase(c, p.pid, cfg, tag, ours, smp, "deletes", dtexts, port, keep_id=survivor)
            cnt = c.execute_command("GRAPH.RO_QUERY", G, "MATCH (n:V) RETURN count(n)")[1][0][0]
            rec(tag, phase="count", cfg=cfg, count=cnt, rss=status(p.pid)["VmRSS"], hwm=status(p.pid)["VmHWM"])
            # exact top 10 over the survivors, first 1,000 queries
            B = np.asarray(base()[:N], dtype=np.float32)
            keep = np.ones(N, bool)
            keep[dele] = False
            ids = np.nonzero(keep)[0]
            X = B[ids]
            xx = (X * X).sum(1)
            nq = 1000
            T2 = np.zeros((nq, 10), np.int64)
            for s in range(0, nq, 100):
                q = Q[s:s + 100]
                d = xx[None, :] - 2 * q @ X.T
                part = np.argpartition(d, 10, axis=1)[:, :10]
                order = np.take_along_axis(d, part, 1).argsort(1)
                T2[s:s + 100] = ids[np.take_along_axis(part, order, 1)]
            recall(c, tag + ".del", cfg, ours, Q, T2, nq=nq)
            rss, ok = settle_rss(c, p.pid)
            rec(tag, phase="mem", cfg=cfg, when="deleted", rss=rss, rss_mib=round(rss / 2**20, 1),
                settled=ok, hwm=status(p.pid)["VmHWM"], hwm_mib=round(status(p.pid)["VmHWM"] / 2**20, 1))
    finally:
        smp.stop = True
        smp.join(5)
        json.dump(smp.rows, open(os.path.join(OUT, f"{tag}.samples.json"), "w"))
        if ours:
            log = c.execute_command("GRAPH.DEBUG", "VMWLOG")
            with open(os.path.join(OUT, f"{tag}.merges.jsonl"), "w") as f:
                for x in log:
                    f.write(x + "\n")
            json.dump(vstats(c), open(os.path.join(OUT, f"{tag}.vstats.json"), "w"))
            # MF: one row per fold step and per writer wait
            flog = c.execute_command("GRAPH.DEBUG", "VFOLDLOG")
            with open(os.path.join(OUT, f"{tag}.folds.jsonl"), "w") as f:
                for x in flog:
                    f.write(x + "\n")
        try:
            c.shutdown(nosave=True)
        except redis.ConnectionError:
            pass
        p.wait(60)
        rec(tag, phase="stop", cfg=cfg)


if __name__ == "__main__":
    a = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(TEXTS), exist_ok=True)
    if a[0] == "prep":
        cmd_prep()
    elif a[0] == "run":
        cmd_run(a[1], a[2], len(a) > 3 and a[3] == "del")
