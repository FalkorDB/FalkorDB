"""PL3 (#4030): PL2 with a merge that always takes exactly one graph (FALKORDB_VECTOR_PIPELINE=3)
on design B, on the Mac.

  pl3.py run <arm>

PL2's driver with PIPELINE=3: a head below the minimum is folded with the filled slots behind it
into one graph (up to the minimum, at most P_MAX), which the merger then takes alone; after the
quiet second a head of one graph is merged as it is. Arms:
  P1  1M in 1,000 writes of UNWIND 1,000, 1 folder
  P2  P1 with 2 folders (folds can finish out of order)
  PS  200k single-vector CREATE writes, 1 folder
The rest as PL2:

PL's driver (spike/pl/pl.py) with PIPELINE=2: every frozen graph a filled slot; a fold only while
more than 4 graphs wait (P_MAX 50,000 entries); the merger pops the ready head run once it holds
max(2% of main, 4,096) entries or after the quiet second; the cap at 16 graphs or entries not in
main above max(10% of main, 65,536). Merge rounds capped at 2% (MR). One folder. Arms:
  B  1M in 1,000 writes of UNWIND 1,000
  S  200k single-vector CREATE writes
  L  B with 1 merge thread (merges slower than the load)
No DRAIN at the end: the quiet second releases the last run. MF_HOME, WC_HOME, FW_OUT, MF_SO as PL's.
"""
import json, multiprocessing as mp, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = os.environ["MF_HOME"]
OUT = os.environ["FW_OUT"]
SO = os.environ["MF_SO"]
N = 1_000_000
TEXTS = os.path.join(HOME, "mf", f"texts_{N}.txt")
RSS_CAP = 12 * 2**30
WC_HOME = os.environ["WC_HOME"]
# arm -> (port, merge threads, builder threads, folder threads, graphs, per-commit, workload)
ARMS = {"P1": (26851, 4, 2, 1, ("mw",), True, "batch"),
        "P2": (26852, 4, 2, 2, ("mw",), True, "batch"),
        "PS": (26853, 4, 2, 1, ("mw",), True, "single"),
        # a repeat of P1, paired with WC's B1b, after the Mac's load reached 31 during B1
        "P1b": (26854, 4, 2, 1, ("mw",), True, "batch"),
        # P2 had no fold finish out of order: every 4th fold task waits 800 ms before it
        # publishes (FALKORDB_VECTOR_PL_DELAY), so the next one finishes first
        "P2d": (26855, 4, 2, 2, ("mw",), True, "batch")}
WC_ARMS = {"B0": (26811, 4, 2, 0, ("mw",), False, "batch"),
        "B1": (26812, 4, 2, 0, ("mw",), True, "batch"),
        "S0": (26813, 4, 2, 0, ("mw",), False, "single"),
        "S1": (26814, 4, 2, 0, ("mw",), True, "single"),
        # repeats, run after the first four (B1 ran while the Mac's load average reached 35)
        "B1b": (26815, 4, 2, 0, ("mw",), True, "batch"),
        "B0b": (26816, 4, 2, 0, ("mw",), False, "batch"),
        "S1b": (26817, 4, 2, 0, ("mw",), True, "single"),
        "S0b": (26818, 4, 2, 0, ("mw",), False, "single"),
        # added after B1: design B with P frozen at F whether or not a merge runs
        "B2": (26819, 4, 2, 0, ("mw",), True, "batch"),
        "B2b": (26820, 4, 2, 0, ("mw",), True, "batch"),
        # B2's build checked only the first graph behind the merge; B3 skips every full graph
        "B3": (26821, 4, 2, 0, ("mw",), True, "batch"),
        "B3b": (26822, 4, 2, 0, ("mw",), True, "batch"),
        # S1b overlapped a test compile: a third S pair, run after B3
        "S1c": (26823, 4, 2, 0, ("mw",), True, "single"),
        "S0c": (26824, 4, 2, 0, ("mw",), False, "single")}
EXTRA_ENV = {"P2d": {"FALKORDB_VECTOR_PL_DELAY": "4:800"}}
OURS_ENV = {  # MF's (mf.py OURS_ENV) plus folding and the cap
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
    "FALKORDB_VECTOR_PIPELINE": "3", "FALKORDB_VECTOR_WC_CAP_GRAPHS": "16",
    "FALKORDB_VECTOR_WC_CAP_VECS": "16384", "FALKORDB_VECTOR_MERGE_ROUND_FRAC": "0.02",
}
PL_KEYS = ("pl_tasks", "pl_refolds", "pl_quiet_tasks", "pl_ready_full", "pl_out_of_order",
           "pl_head_blocked", "pl_ns_head_blocked", "pl_ns_cpu_refold", "pl_vec_refold",
           "pl_claim_fails", "pl_discarded", "pl_list_max", "pl_queue_max", "pl_ns_cpu_fold",
           "pl_vec_fold", "pl_idle_merges", "pl_below_min", "pl_cut_by_pmax", "pl_head_folds",
           "pl_vec_reins", "pl_hold_fold_n", "pl_ns_hold_fold", "pl_ns_hold_fold_max",
           "pl_hold_min_n", "pl_ns_hold_min", "pl_ns_hold_min_max")
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "mw_w_live", "mw_w_dead", "mw_frozen", "mw_ns_write_cpu",
           "mw_writes", "fc_started", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu",
           "fc_cap_skips", "fc_waits", "fc_ns_wait", "fc_ns_wait_max", "fc_p_max", "fc_unfolded",
           "fc_unfolded_vecs", "fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max",
           "fc_inputs", "mw_frozen_recs", "m_cpu_total") + PL_KEYS


def rec(arm, **row):
    row = dict(arm=arm, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def knn_text(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def start(arm):
    port, w, builders, folders, graphs, per_commit, _ = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(OURS_ENV)
    if per_commit:
        env["FALKORDB_VECTOR_W_PER_COMMIT"] = "1"
    env.update(EXTRA_ENV.get(arm, {}))
    env["FALKORDB_VECTOR_MERGE_THREADS"] = str(w)
    env["FALKORDB_VECTOR_PL_FOLDERS"] = str(folders)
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
    vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(w))
    rec(arm, phase="start", pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, vmerge=vm,
        vp1=c.execute_command("GRAPH.DEBUG", "VP1"))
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


class Sampler(threading.Thread):
    """Once a second: RSS, CPU, load average, the VSTATS subset. Kills the server past RSS_CAP."""

    def __init__(self, pid, port, arm):
        super().__init__(daemon=True)
        self.ps, self.c, self.arm = psutil.Process(pid), redis.Redis(port=port, decode_responses=True), arm
        self.stop, self.rows, self.killed = False, [], False

    def run(self):
        while not self.stop:
            t = time.time()
            try:
                rss = self.ps.memory_info().rss
                cpu = sum(self.ps.cpu_times()[:2])
                row = {"t": round(t, 3), "rss": rss, "cpu": round(cpu, 2), "load1": os.getloadavg()[0]}
                st = vstats(self.c)
                row.update({k: st.get(k) for k in VS_KEYS})
                self.rows.append(row)
                if rss > RSS_CAP:
                    self.killed = True
                    os.killpg(self.ps.pid, signal.SIGKILL)
                    return
            except (psutil.Error, redis.RedisError):
                return
            time.sleep(max(0, 1 - (time.time() - t)))


def writer(port, graph, texts, out):
    """The graph's writes in order; the last one freezes W (MF's VFOLDLOG FREEZE)."""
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
    (whose vector is base row `row`: 0 in mw and mwa, 500,000 in mwb), up to 5x."""
    st = vstats(c)
    if st["mw_w_live"] + st["mw_w_dead"] == 0:
        return None
    v = np.array(np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")[row], dtype=np.float32)
    v2 = v.copy()
    v2[0] += 0.5
    n = 0
    for _ in range(5):
        c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        for x in (v2, v):
            c.execute_command("GRAPH.QUERY", graph, f"MATCH (n:V) WHERE id(n) = 0 SET n.e = vecf32({vec(x)})")
            n += 1
        st = vstats(c)
        if st["mw_w_live"] + st["mw_w_dead"] == 0:
            break
    return n


def drain_flush(c, graph):
    """Design B: with DRAIN set, two no-net-change SETs of node 0 (a commit starts the merges
    and folds if none runs). Returns the writes sent."""
    v = np.array(np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")[0], dtype=np.float32)
    v2 = v.copy()
    v2[0] += 0.5
    for x in (v2, v):
        c.execute_command("GRAPH.QUERY", graph, f"MATCH (n:V) WHERE id(n) = 0 SET n.e = vecf32({vec(x)})")
    return 2


def one_graph(c, t_last, cap):
    """Every graph down to main: no frozen graph, W empty, no merge or fold running, held for 3
    consecutive polls (the gauges are process-wide, so T needs the hold)."""
    ok_since = None
    while time.time() < t_last + cap:
        st = vstats(c)
        running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
        folding = st["fc_started"] - st["fc_published"] - st["fc_discarded"]
        ok = (st["mw_frozen"] == 0 and st["mw_w_live"] == 0 and st["mw_w_dead"] == 0
              and running == 0 and folding == 0)
        if ok:
            ok_since = ok_since or time.time()
            if time.time() - ok_since >= 0.6:
                return ok_since
        else:
            ok_since = None
        time.sleep(0.2)
    return None


def recall(c, arm, graph, T, efs=(10, 40, 100)):
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    for ef in efs:
        texts = [knn_text(Q[i], ef) for i in range(len(Q))]
        st0 = vstats(c)
        lat, hit = [], 0
        for qi in range(len(Q)):
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", graph, texts[qi])
            lat.append(time.perf_counter() - t)
            hit += len({row[0] for row in r[1][:10]} & set(T[qi].tolist()))
        st1 = vstats(c)
        L = np.array(lat) * 1000
        n_q = max(1, st1["q_count"] - st0["q_count"])
        rec(arm, phase="recall", graph=graph, ef=ef, nq=len(Q), recall=round(hit / (len(Q) * 10), 4),
            p50_ms=round(float(np.percentile(L, 50)), 3), p99_ms=round(float(np.percentile(L, 99)), 3),
            evals=round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1),
            graphs=round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3))


def cmd_run(arm):
    port, w, builders, folders, graphs, per_commit, load = ARMS[arm]
    p, c = start(arm)
    for g in graphs:
        c.execute_command("GRAPH.QUERY", g, INDEX)
    smp = Sampler(p.pid, port, arm)
    smp.start()
    path = TEXTS if load == "batch" else os.path.join(WC_HOME, "texts_s200k.txt")
    lines = [x.rstrip("\n") for x in open(path)]
    split = {"mw": lines}
    cap = int(os.environ.get("FW_ONE_GRAPH_CAP", "300"))
    try:
        stop_ev = mp.Event()
        rps = [mp.Process(target=reader, args=(port, g, stop_ev, os.path.join(OUT, f"{arm}.{g}.reader.npy")))
               for g in graphs]
        st0 = vstats(c)
        for r in rps:
            r.start()
        time.sleep(1)
        out, t0 = {}, time.time()
        ws = [threading.Thread(target=writer, args=(port, g, split[g], out)) for g in graphs]
        for x in ws:
            x.start()
        ends = {}
        for x, g in zip(ws, graphs):
            x.join()
        for g in graphs:
            ends[g] = out[g][-1][0] + out[g][-1][1]
        fl = None  # the quiet second folds the last run
        t_last = time.time()
        st1 = vstats(c)
        t_one = one_graph(c, t_last, cap)
        reached = t_one is not None
        t_one = t_one or time.time()
        time.sleep(30)
        stop_ev.set()
        for r in rps:
            r.join()
        st2 = vstats(c)
        for g in graphs:
            L = np.array([x[1] for x in out[g]]) * 1000
            rec(arm, phase="writes", graph=g, batches=len(L), t0=t0, t_end=ends[g],
                secs=round(ends[g] - t0, 1), p50_ms=round(float(np.percentile(L, 50)), 1),
                p99_ms=round(float(np.percentile(L, 99)), 1), max_ms=round(float(L.max()), 1))
            json.dump({"lat": out[g]}, open(os.path.join(OUT, f"{arm}.{g}.writes.json"), "w"))
        cpu0 = next((r["cpu"] for r in smp.rows if r["t"] >= t0), None)
        cpu1 = next((r["cpu"] for r in smp.rows if r["t"] >= max(ends.values())), None)
        row = dict(phase="ingest", t0=t0, t_last=t_last, t_one=t_one, secs=round(t_last - t0, 1),
                   proc_cpu_ingest_s=None if cpu0 is None or cpu1 is None else round(cpu1 - cpu0, 1),
                   one_graph_reached=reached, one_graph_after_last_s=round(t_one - t_last, 1),
                   flush=fl, loadavg=loadavg(), killed=smp.killed)
        for k in ("freezes", "mw_writes", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu",
                  "fc_cap_skips", "fc_waits", "fc_ns_wait", "fc_inputs", "q_count", "q_graphs",
                  "q_dist_evals", "m_started", "m_published", "m_discarded"):
            row[k] = st1.get(k, 0) - st0.get(k, 0)
            row[k + "_settle"] = st2.get(k, 0) - st1.get(k, 0)
        row["write_cpu_s"] = round((st1["mw_ns_write_cpu"] - st0["mw_ns_write_cpu"]) / 1e9, 2)
        row["fc_ns_wait_max"] = st2.get("fc_ns_wait_max")
        row["fc_p_max"] = st2.get("fc_p_max")
        for k in ("fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max"):
            row[k] = st1.get(k)
        for k in PL_KEYS:
            row[k] = st1.get(k, 0) - st0.get(k, 0)
            row[k + "_settle"] = st2.get(k, 0) - st1.get(k, 0)
        row["fc_ns_cpu_settle"] = st2.get("fc_ns_cpu", 0) - st1.get("fc_ns_cpu", 0)
        rec(arm, **row)
        if not smp.killed:
            tpath = (os.path.join(HOME, "b0", "gt10.npy") if load == "batch"
                     else os.path.join(WC_HOME, "gt10_200k.npy"))
            for g in graphs:
                cnt = c.execute_command("GRAPH.RO_QUERY", g, "MATCH (n:V) RETURN count(n)")[1][0][0]
                rec(arm, phase="count", graph=g, count=cnt)
                recall(c, arm, g, np.load(tpath))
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
