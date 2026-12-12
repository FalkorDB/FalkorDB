"""BP (#4030): one build pool per server, or build threads per graph, when K graphs build vector
indexes at once. ST's driver (spike/st/st.py, itself PL9's) cut down and widened to K graphs.

One server per arm. 1M SIFT split over K graphs (g0..g{K-1}: graph g holds base rows
[g*N/K, (g+1)*N/K)), each graph loaded by its own writer (UNWIND 1,000, back to back, no big
writes) and read by its own reader (KNN k 40, back to back); a PING every 100 ms. The decided
design as ST's arm C: mode 5, 2 merge threads, W_MAX 50,000, FALKORDB_VECTOR_PRECOMMIT=1,
MAXWAIT 250 ms (the inline rule is in the code). No ST trace.

Arms (name: graphs, pool threads (0 = off), INDEX_BUILD_THREAD_COUNT, folder threads):
  G1 / G2 / G4      per graph, the spike as it is: each graph's merge on its own builder
                    thread with its own 2 merge threads, each graph's fold on its own folder
  S4_1 / S4_2 / S4_4  FALKORDB_BP_POOL=4: every merge chunk and fold on one pool of 4
  S1_2              FALKORDB_BP_POOL=1, K=2
  G2b, S4_2b        repeats
  second batch: S8_4, S6_4, S2_2 (pool sizes 8, 6, 2), G4b, S4_4b (repeats)
  third: S12_4 (a pool as large as G4's 12 build threads: the pool's scheduling at G4's budget)
  Gs                smoke: K=2, 40 writes per graph

Once a second: RSS (kill past 12 GiB), process CPU, threads, load average, VSTATS (bp_* gauges
too) and per graph GRAPH.DEBUG VBP (entries not in main, cap, frozen, main live, W live).
At the end: per graph count, VIDS fingerprint against the expected ids, recall@40 and @10 on 200
queries against the slice's exact top 40 (gt.py).
  bp.py run <arm>
"""
import json, multiprocessing as mp, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = "/private/tmp/claude-501/s/569783219485/scratchpad/fw"
GT = "/private/tmp/claude-501/s/569783219485/scratchpad/bp"
OUT = os.environ["BP_OUT"]
SO = os.environ["BP_SO"]
N = 1_000_000
TEXTS = os.path.join(HOME, "mf", f"texts_{N}.txt")
RSS_CAP = 12 * 2**30
# arm -> (port, graphs K, pool, builders, folders)
ARMS = {
    "G1": (26591, 1, 0, 2, 1), "G2": (26592, 2, 0, 2, 2), "G4": (26593, 4, 0, 4, 4),
    "S4_1": (26594, 1, 4, 1, 1), "S4_2": (26595, 2, 4, 2, 2), "S4_4": (26596, 4, 4, 4, 4),
    "S1_2": (26597, 2, 1, 2, 2), "G2b": (26598, 2, 0, 2, 2), "S4_2b": (26599, 2, 4, 2, 2),
    "Gs": (26600, 2, 0, 2, 2), "Ss": (26601, 2, 4, 2, 2),
    "G4b": (26602, 4, 0, 4, 4), "S4_4b": (26603, 4, 4, 4, 4), "S2_4": (26604, 4, 2, 4, 4),
    "S8_4": (26605, 4, 8, 4, 4), "S2_2": (26606, 2, 2, 2, 2), "S6_4": (26607, 4, 6, 4, 4),
    "S12_4": (26608, 4, 12, 4, 4),
}
SMOKE = ("Gs", "Ss")
OURS_ENV = {  # ST's (spike/st/st.py OURS_ENV), mode 5
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
    "FALKORDB_VECTOR_PIPELINE": "5", "FALKORDB_VECTOR_WC_CAP_GRAPHS": "16",
    "FALKORDB_VECTOR_WC_CAP_VECS": "16384", "FALKORDB_VECTOR_MERGE_ROUND_FRAC": "0.02",
    "FALKORDB_VECTOR_W_PER_COMMIT": "1",
}
C_ENV = {"FALKORDB_VECTOR_PRECOMMIT": "1", "FALKORDB_VECTOR_PACE_MAXWAIT_MS": "250",
         "FALKORDB_VECTOR_W_MAX": "50000"}
MERGE_THREADS = 2
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_graphs", "freezes", "m_started", "m_published", "m_discarded", "m_gone",
           "fc_started", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu",
           "pc_decisions", "pc_waited", "pc_ns", "pc_ns_max", "pc_early", "pc_gil", "pc_none",
           "pc_inline", "bp_alive", "bp_alive_max", "bp_busy", "bp_busy_max", "bp_busy_ns",
           "bp_folds", "bp_fold_qwait_ns", "bp_fold_qwait_max", "bp_chunks", "bp_chunk_qwait_ns",
           "bp_chunk_qwait_max", "bp_pool") + tuple(f"pl_qg_{i}" for i in range(33))


def rec(arm, **row):
    row = dict(arm=arm, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def knn_text(qv, k, ret="id(node)"):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN {ret}, score")


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def vbp(c, g):
    r = c.execute_command("GRAPH.DEBUG", "VBP", g)
    return r[0][1:] if r else None  # [not in main, cap, frozen, main live, W live]


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def graphs_of(arm):
    return [f"g{i}" for i in range(ARMS[arm][1])]


def start(arm):
    port, K, pool, builders, folders = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(OURS_ENV)
    env.update(C_ENV)
    env["FALKORDB_VECTOR_MERGE_THREADS"] = str(MERGE_THREADS)
    env["FALKORDB_VECTOR_PL_FOLDERS"] = str(folders)
    if pool:
        env["FALKORDB_BP_POOL"] = str(pool)
    log = os.path.join(OUT, f"{arm}.log")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", log, "--loadmodule", SO, "THREAD_COUNT", "16",
            "INDEX_BUILD_THREAD_COUNT", str(builders)]
    err = open(os.path.join(OUT, f"{arm}.err"), "a")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(MERGE_THREADS))
    rec(arm, phase="start", pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(), K=K, pool=pool,
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, vmerge=vm,
        threads0=psutil.Process(p.pid).num_threads())
    return p, c


def reader(port, graph, stop_ev, path):
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    texts = [knn_text(Q[i], 40) for i in range(len(Q))]
    rows, i = [], 0
    while not stop_ev.is_set():
        t0, t = time.time(), time.perf_counter()
        try:
            c.execute_command("GRAPH.RO_QUERY", graph, texts[i % len(texts)])
            ok = 1
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, i % len(texts), ok))
        i += 1
    np.save(path, np.array(rows))


def pinger(port, stop_ev, path):
    """A PING every 100 ms (each sent at its slot, or at once when behind): (sent, seconds)."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    rows, t_start, j = [], time.time(), 0
    while not stop_ev.is_set():
        d = t_start + j * 0.1 - time.time()
        if d > 0:
            time.sleep(d)
        t0, t = time.time(), time.perf_counter()
        c.ping()
        rows.append((t0, time.perf_counter() - t))
        j += 1
    np.save(path, np.array(rows))


class Sampler(threading.Thread):
    """Once a second: RSS, CPU, threads, load average, VSTATS subset, VBP per graph. Kills the
    server past RSS_CAP."""

    def __init__(self, pid, port, arm):
        super().__init__(daemon=True)
        self.ps, self.c, self.arm = psutil.Process(pid), redis.Redis(port=port, decode_responses=True), arm
        self.graphs = graphs_of(arm)
        self.stop, self.rows, self.killed = False, [], False

    def run(self):
        while not self.stop:
            t = time.time()
            try:
                rss = self.ps.memory_info().rss
                ct = self.ps.cpu_times()
                row = {"t": round(t, 3), "rss": rss, "cpu": round(ct.user + ct.system, 2),
                       "threads": self.ps.num_threads(), "load1": os.getloadavg()[0]}
                if rss > RSS_CAP:
                    self.killed = True
                    os.killpg(self.ps.pid, signal.SIGKILL)
                    self.rows.append(row)
                    return
                st = vstats(self.c)
                row.update({k: st.get(k) for k in VS_KEYS})
                row["vbp"] = {g: vbp(self.c, g) for g in self.graphs}
                self.rows.append(row)
            except (psutil.Error, redis.RedisError):
                return
            time.sleep(max(0, 1 - (time.time() - t)))


def writer(port, graph, texts, out):
    """The graph's writes in order, back to back; the last one freezes W (MF's VFOLDLOG FREEZE)."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    lat = []
    for j, text in enumerate(texts):
        if j == len(texts) - 1:
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", graph, text)
        lat.append((a, time.perf_counter() - t))
    out[graph] = lat


def flush(c, graph, row):
    """MF's flush: if W still holds entries, the FREEZE flag and two no-net-change SETs of node 0
    (base row `row`), up to 5x. The FREEZE flag is process-wide, so with K graphs another graph's
    commit can take it; this makes sure every graph's W freezes."""
    s = vbp(c, graph)
    if s is None or s[4] == 0:
        return 0
    v = np.array(np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")[row], dtype=np.float32)
    v2 = v.copy()
    v2[0] += 0.5
    n = 0
    for _ in range(5):
        c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        for x in (v2, v):
            c.execute_command("GRAPH.QUERY", graph, f"MATCH (n:V) WHERE id(n) = 0 SET n.e = vecf32({vec(x)})")
            n += 1
        s = vbp(c, graph)
        if s[4] == 0:
            break
    return n


def one_graph(c, graphs, t_last, cap):
    """Every graph down to main: per graph (VBP) no frozen graph, W empty, nothing outside main;
    and no merge or fold running (VSTATS, process-wide); held 0.6 s."""
    ok_since = None
    while time.time() < t_last + cap:
        st = vstats(c)
        running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
        folding = st["fc_started"] - st["fc_published"] - st["fc_discarded"]
        ok = running == 0 and folding == 0
        for g in graphs:
            s = vbp(c, g)
            ok = ok and s is not None and s[0] == 0 and s[2] == 0 and s[4] == 0
        if ok:
            ok_since = ok_since or time.time()
            if time.time() - ok_since >= 0.6:
                return ok_since
        else:
            ok_since = None
        time.sleep(0.2)
    return None


def check(c, arm, graph, g_idx, K):
    """Count, VIDS against the expected ids 0..n-1, recall@40/@10 on 200 queries."""
    n = N // K
    cnt = c.execute_command("GRAPH.RO_QUERY", graph, "MATCH (n:V) RETURN count(n)")[1][0][0]
    vids = c.execute_command("GRAPH.DEBUG", "VIDS", graph)
    exp = dict(count=n, sum=n * (n - 1) // 2, sumsq=(n - 1) * n * (2 * n - 1) // 6)
    got = dict(count=vids[0][3], sum=vids[0][4], sumsq=vids[0][5]) if vids else None
    # VIDS sums are u64 sent as i64: compare modulo 2^64.
    ids_ok = got is not None and all((got[k] - exp[k]) % 2**64 == 0 for k in exp)
    G = np.load(os.path.join(GT, f"gt40_K{K}_g{g_idx}.npy"))
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))[:200]
    st0 = vstats(c)
    ids, lat = [], []
    for qi in range(len(Q)):
        t = time.perf_counter()
        r = c.execute_command("GRAPH.RO_QUERY", graph, knn_text(Q[qi], 40, "node.i"))
        lat.append(time.perf_counter() - t)
        ids.append([row[0] for row in r[1]])
    st1 = vstats(c)
    r40 = float(np.mean([len(set(ids[q][:40]) & set(G[q].tolist())) / 40 for q in range(len(Q))]))
    r10 = float(np.mean([len(set(ids[q][:10]) & set(G[q, :10].tolist())) / 10 for q in range(len(Q))]))
    L = np.array(lat) * 1000
    rec(arm, phase="check", graph=graph, count=cnt, vids=vids, expected=exp, ids_ok=ids_ok,
        recall40=round(r40, 4), recall10=round(r10, 4), nq=len(Q),
        p50_ms=round(float(np.percentile(L, 50)), 3), p99_ms=round(float(np.percentile(L, 99)), 3),
        graphs_per_q=round((st1["q_graphs"] - st0["q_graphs"]) / max(1, st1["q_count"] - st0["q_count"]), 3))


def cmd_run(arm):
    port, K, pool, builders, folders = ARMS[arm]
    graphs = graphs_of(arm)
    lines = [x.rstrip("\n") for x in open(TEXTS)]
    assert len(lines) == 1000
    per = len(lines) // K
    split = {g: lines[i * per:(i + 1) * per] for i, g in enumerate(graphs)}
    if arm in SMOKE:
        split = {g: t[:40] for g, t in split.items()}
    del lines
    p, c = start(arm)
    for g in graphs:
        c.execute_command("GRAPH.QUERY", g, INDEX)
    smp = Sampler(p.pid, port, arm)
    smp.start()
    rec(arm, phase="texts", writes={g: len(t) for g, t in split.items()})
    cap = int(os.environ.get("BP_ONE_GRAPH_CAP", "240"))
    try:
        stop_ev = mp.Event()
        rps = [mp.Process(target=reader, args=(port, g, stop_ev, os.path.join(OUT, f"{arm}.{g}.reader.npy")))
               for g in graphs]
        rps.append(mp.Process(target=pinger, args=(port, stop_ev, os.path.join(OUT, f"{arm}.ping.npy"))))
        st0 = vstats(c)
        for r in rps:
            r.start()
        time.sleep(1)
        out, t0 = {}, time.time()
        ws = [threading.Thread(target=writer, args=(port, g, split[g], out)) for g in graphs]
        for x in ws:
            x.start()
        for x in ws:
            x.join()
        ends = {g: out[g][-1][0] + out[g][-1][1] for g in graphs}
        t_last = max(ends.values())
        st1 = vstats(c)
        fl = {g: flush(c, g, i * (N // K)) for i, g in enumerate(graphs)}
        t_one = one_graph(c, graphs, t_last, cap)
        reached = t_one is not None
        t_one = t_one or time.time()
        time.sleep(5)
        stop_ev.set()
        for r in rps:
            r.join()
        st2 = vstats(c)
        for g in graphs:
            L = np.array([x[1] for x in out[g]]) * 1000
            rec(arm, phase="writes", graph=g, batches=len(L), t0=t0, t_end=ends[g],
                secs=round(ends[g] - t0, 1), p50_ms=round(float(np.percentile(L, 50)), 1),
                p99_ms=round(float(np.percentile(L, 99)), 1), max_ms=round(float(L.max()), 1))
            json.dump(out[g], open(os.path.join(OUT, f"{arm}.{g}.writes.json"), "w"))
        row = dict(phase="ingest", t0=t0, t_last=t_last, t_one=t_one, secs=round(t_last - t0, 1),
                   one_graph_reached=reached, one_graph_after_last_s=round(t_one - t_last, 1),
                   flush=fl, loadavg=loadavg(), killed=smp.killed)
        for k in VS_KEYS:
            if k in ("bp_alive", "bp_busy", "bp_pool") or k.endswith("_max"):
                row[k] = st2.get(k)
            else:
                row[k] = st1.get(k, 0) - st0.get(k, 0)
                row[k + "_settle"] = st2.get(k, 0) - st1.get(k, 0)
        rec(arm, **row)
        if not smp.killed:
            for i, g in enumerate(graphs):
                if arm in SMOKE:
                    cnt = c.execute_command("GRAPH.RO_QUERY", g, "MATCH (n:V) RETURN count(n)")[1][0][0]
                    rec(arm, phase="count", graph=g, count=cnt, vids=c.execute_command("GRAPH.DEBUG", "VIDS", g))
                else:
                    check(c, arm, g, i, K)
    finally:
        smp.stop = True
        smp.join(5)
        json.dump(smp.rows, open(os.path.join(OUT, f"{arm}.samples.json"), "w"))
        try:
            with open(os.path.join(OUT, f"{arm}.merges.jsonl"), "w") as f:
                for x in c.execute_command("GRAPH.DEBUG", "VMWLOG"):
                    f.write(x + "\n")
            with open(os.path.join(OUT, f"{arm}.folds.jsonl"), "w") as f:
                for x in c.execute_command("GRAPH.DEBUG", "VFOLDLOG"):
                    f.write(x + "\n")
            json.dump(vstats(c), open(os.path.join(OUT, f"{arm}.vstats.json"), "w"))
            c.shutdown(nosave=True)
        except redis.RedisError:
            pass
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        rss_max = max((r["rss"] for r in smp.rows), default=0)
        rec(arm, phase="stop", rss_max_mib=round(rss_max / 2**20, 1), killed=smp.killed,
            loadavg=loadavg())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2])
