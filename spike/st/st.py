"""ST (#4030): the stalls of 0.5-0.7 s. PL9's driver (spike/pl9/pl9.py) and PL9's arm C (the
writer rule "wait before commit"), one server at a time, with the stall trace on:
  FALKORDB_ST=1              stdrop rows (every drop of a vector graph, timed), the phases of each
                             queued write in its wq row (thread CPU, GIL wait, publish, rebase,
                             commit, drops, the process's faults)
  FALKORDB_ST_SAMPLE_MS=150  /usr/bin/sample on the server (1 s at 1 ms) when a small write has run
                             150 ms outside its planned pre-commit wait; files in out/samples/<arm>/
Arms:
  S1..S9  the trace, the switch off
  A1..A9  the trace and the switch FALKORDB_ST_ASYNC_DROP=1 (a vector graph's last drop, when its
          records are its own and large, goes to one background thread)
  Ss      smoke: the first 100 writes of 1,000 only
No recall (not this spike's question); the settle after the load is 10 s, not 30.

  st.py run <arm>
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
# arm -> (port, merge threads, builder threads, folder threads, graphs, per-commit, workload, mode)
ARMS = {a: (26390 + i, 2, 2, 1, ("mw",), True, "big", "5")
        for i, a in enumerate(("S1", "S2", "S3", "S4", "A1", "A2", "A3", "A4", "Ss"), start=1)}
# More runs, for a rare stall: S5..S9 and A5..A9 on 26491..26500.
ARMS.update({a: (26490 + i, 2, 2, 1, ("mw",), True, "big", "5")
             for i, a in enumerate(("S5", "A5", "S6", "A6", "S7", "A7", "S8", "A8", "S9", "A9"), start=1)})
# The big load: (vectors per write, writes), in order; 1,000,000 vectors in all.
SCHED = [(1000, 300), (100_000, 1), (1000, 300), (100_000, 1), (1000, 200)]
N_SINGLE = 200_000
PACE = float(os.environ.get("PL5_PACE", "5000"))  # vectors/s for the paced arms
RULE = {"FALKORDB_VECTOR_PACE": "1", "FALKORDB_VECTOR_PACE_MAXWAIT_MS": "250"}
D_ENV = dict(RULE, FALKORDB_VECTOR_W_MAX="50000")
C_ENV = {"FALKORDB_VECTOR_PRECOMMIT": "1", "FALKORDB_VECTOR_PACE_MAXWAIT_MS": "250",
         "FALKORDB_VECTOR_W_MAX": "50000"}
# The watchdog's threshold: 150 ms for S1-S3 and A1; 70 ms from S4 on (ST_SAMPLE_MS), after S3
# showed a stall of 294 ms whose sample began too late, while no write that stayed on its CPU ran
# over 50 ms in S1-S3.
ST_ENV = dict(C_ENV, FALKORDB_ST="1", FALKORDB_ST_SAMPLE_MS=os.environ.get("ST_SAMPLE_MS", "150"),
              FALKORDB_ST_SAMPLE_MAX="12",
              # The thread-state probe (build 2 on): every thread's Mach state and CPU every 5 ms
              # while a small write has run over ST_STATES_MS (S4 on: 50).
              FALKORDB_ST_STATES_MS=os.environ.get("ST_STATES_MS", "0"))
ST_ASYNC = dict(ST_ENV, FALKORDB_ST_ASYNC_DROP="1")
# Q1..Q4 (build 3): the switch for the cause found, FALKORDB_ST_QOS=1 (the writer, reader, merger
# and folder threads ask for the user-interactive QoS class), on 26501..26504.
ARMS.update({a: (26500 + i, 2, 2, 1, ("mw",), True, "big", "5")
             for i, a in enumerate(("Q1", "Q2", "Q3", "Q4"), start=1)})
ST_QOS = dict(ST_ENV, FALKORDB_ST_QOS="1")
EXTRA_ENV = {a: (ST_ASYNC if a.startswith("A") else ST_QOS if a.startswith("Q") else ST_ENV)
             for a in ARMS}
# The smoke checks the sampler too: a threshold every write of 1,000 passes.
EXTRA_ENV["Ss"] = dict(ST_ENV, FALKORDB_ST_SAMPLE_MS="20", FALKORDB_ST_SAMPLE_MAX="2")
SMOKE = ("Ss",)
N_EVERY = 0.020  # N and O: one write every 20 ms, closed loop
BIG_KEYS = ("freezes", "mw_apply_graphs", "mw_apply_entries", "mw_ns_apply_cpu", "mw_ns_write_cpu",
            "mw_writes", "mw_ns_f_fold_cpu", "mw_f_fold_vecs", "pc_ns", "pc_waited", "pc_decisions")
EXTRA_ARGS = {}
# Design B: WC's env exactly (spike/wc/wc.py OURS_ENV): no pipeline, WC's caps, no round cap.
WC_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
}
OURS_ENV = {  # MF's (mf.py OURS_ENV) plus folding and the cap
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
    "FALKORDB_VECTOR_PIPELINE": "5", "FALKORDB_VECTOR_WC_CAP_GRAPHS": "16",
    "FALKORDB_VECTOR_WC_CAP_VECS": "16384", "FALKORDB_VECTOR_MERGE_ROUND_FRAC": "0.02",
}
PL_KEYS = ("pl_tasks", "pl_refolds", "pl_quiet_tasks", "pl_ready_full", "pl_out_of_order",
           "pl_head_blocked", "pl_ns_head_blocked", "pl_ns_cpu_refold", "pl_vec_refold",
           "pl_claim_fails", "pl_discarded", "pl_list_max", "pl_queue_max", "pl_ns_cpu_fold",
           "pl_vec_fold", "pl_idle_merges", "pl_below_min", "pl_cut_by_pmax", "pl_head_folds",
           "pl_vec_reins", "pl_hold_fold_n", "pl_ns_hold_fold", "pl_ns_hold_fold_max",
           "pl_hold_min_n", "pl_ns_hold_min", "pl_ns_hold_min_max",
           "pl_seal_min", "pl_seal_pmax", "pl_seal_idle", "pl_seal_lone", "pl_comp_ns",
           "pl_g_merge", "pl_g_sealed", "pl_g_open", "pl_g_fold", "pl_g_wait", "pl_seal_ask") + tuple(
           f"pl_qg_{i}" for i in range(33))
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "mw_w_live", "mw_w_dead", "mw_frozen", "mw_ns_write_cpu",
           "mw_writes", "fc_started", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu",
           "fc_cap_skips", "fc_waits", "fc_ns_wait", "fc_ns_wait_max", "fc_p_max", "fc_unfolded",
           "fc_unfolded_vecs", "fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max",
           "fc_inputs", "mw_frozen_recs", "m_cpu_total", "pc_decisions", "pc_waited", "pc_ns",
           "pc_ns_max", "pc_early", "pc_gil", "pc_none") + PL_KEYS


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


def mvcc_stats(c):
    """GRAPH.DEBUG MVCC_STATS as a dict (None if the command fails)."""
    try:
        flat = c.execute_command("GRAPH.DEBUG", "MVCC_STATS")
    except redis.RedisError:
        return None
    if isinstance(flat, dict):
        return flat
    return dict(zip(flat[::2], flat[1::2]))


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def start(arm):
    port, w, builders, folders, graphs, per_commit, _, mode = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(OURS_ENV if mode == "5" else WC_ENV)
    if per_commit:
        env["FALKORDB_VECTOR_W_PER_COMMIT"] = "1"
    env.update(EXTRA_ENV.get(arm, {}))
    sdir = os.path.join(OUT, "samples", arm)
    os.makedirs(sdir, exist_ok=True)
    env["FALKORDB_ST_DIR"] = sdir
    env["FALKORDB_VECTOR_MERGE_THREADS"] = str(w)
    if mode == "5":
        env["FALKORDB_VECTOR_PL_FOLDERS"] = str(folders)
    log = os.path.join(OUT, f"{arm}.log")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", log, "--loadmodule", SO, "THREAD_COUNT", "16",
            "INDEX_BUILD_THREAD_COUNT", str(builders)] + EXTRA_ARGS.get(arm, [])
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


def nwriter(port, graph, stop_ev, go_ev, path):
    """N (graph mw) or O (graph o): CREATE (:Other {i: $i}), one every N_EVERY s (each sent at its
    slot, or at once when behind: closed loop), from go_ev until stop_ev: (sent, seconds, ok)."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    go_ev.wait()
    rows, t_start, j = [], time.time(), 0
    while not stop_ev.is_set():
        d = t_start + j * N_EVERY - time.time()
        if d > 0:
            time.sleep(d)
        t0, t = time.time(), time.perf_counter()
        try:
            c.execute_command("GRAPH.QUERY", graph, f"CYPHER i={j} CREATE (:Other {{i: $i}})")
            ok = 1
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, ok))
        j += 1
    np.save(path, np.array(rows))


SUFFIX = "] AS r CREATE (:V {i: r[0], e: vecf32(r[1])})"


def big_texts(lines):
    """SCHED over the 1,000 UNWIND 1,000 texts in order: a write of 100,000 joins 100 of them.
    Returns [(text, vectors)]."""
    out, k = [], 0
    for per, cnt in SCHED:
        m = per // 1000
        for _ in range(cnt):
            chunk = lines[k:k + m]
            k += m
            if m == 1:
                out.append((chunk[0], per))
                continue
            inner = []
            for x in chunk:
                assert x.startswith("UNWIND [[") and x.endswith(SUFFIX)
                inner.append(x[len("UNWIND ["):-len(SUFFIX)])
            out.append(("UNWIND [" + ",".join(inner) + SUFFIX, per))
    assert k == len(lines) and sum(n for _, n in out) == N
    return out


def smoke_texts(lines):
    """The smoke arms: the first 100 writes of 1,000."""
    return [(x, 1000) for x in lines[:100]]


def single_texts():
    """N_SINGLE CREATEs of one vector each (base rows 0..N_SINGLE)."""
    B = np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")
    return [(f"CREATE (:V {{i: {i}, e: vecf32({vec(B[i])})}})", 1) for i in range(N_SINGLE)]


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


def writer(port, graph, texts, out, per_s=None):
    """The graph's writes in order; the last one freezes W (MF's VFOLDLOG FREEZE). `per_s`: writes
    per second, each sent at its slot (t0 + j / per_s), or at once when the writer is behind."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    lat, bigs = [], []
    t_start = time.time()
    for j, (text, nv) in enumerate(texts):
        if j == len(texts) - 1:
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        if per_s:
            slot = t_start + j / per_s
            d = slot - time.time()
            if d > 0:
                time.sleep(d)
        # PL8: VSTATS around each big write (one writer: nothing else commits in between).
        s0 = vstats(c) if nv >= 100_000 else None
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", graph, text)
        lat.append((a, time.perf_counter() - t, nv))
        if s0 is not None:
            s1 = vstats(c)
            bigs.append(dict(write=j, t=a, secs=lat[-1][1], **{k: s1.get(k, 0) - s0.get(k, 0) for k in BIG_KEYS}))
    out[graph] = lat
    out[graph + ".big"] = bigs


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
            r = c.execute_command("GRAPH.RO_QUERY", graph, texts[qi].replace("RETURN id(node)", "RETURN node.i"))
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
    port, w, builders, folders, graphs, per_commit, load, mode = ARMS[arm]
    p, c = start(arm)
    for g in graphs:
        c.execute_command("GRAPH.QUERY", g, INDEX)
    # O's graph: no vector index.
    c.execute_command("GRAPH.QUERY", "o", "CREATE (:Other {i: -1})")
    smp = Sampler(p.pid, port, arm)
    smp.start()
    path = TEXTS
    lines = [x.rstrip("\n") for x in open(path)]
    split = {"mw": smoke_texts(lines) if arm in SMOKE else big_texts(lines)}
    del lines
    rec(arm, phase="texts", writes=len(split["mw"]), vectors=sum(n for _, n in split["mw"]),
        bytes=sum(len(t) for t, _ in split["mw"]))
    cap = int(os.environ.get("FW_ONE_GRAPH_CAP", "60"))
    try:
        stop_ev = mp.Event()
        rps = [mp.Process(target=reader, args=(port, g, stop_ev, os.path.join(OUT, f"{arm}.{g}.reader.npy")))
               for g in graphs]
        st0 = vstats(c)
        mv0 = mvcc_stats(c)
        pp = mp.Process(target=pinger, args=(port, stop_ev, os.path.join(OUT, f"{arm}.ping.npy")))
        rps.append(pp)
        # N and O: from the load's start (go_ev) to its end (n_stop).
        n_stop, go_ev = mp.Event(), mp.Event()
        nps = [mp.Process(target=nwriter, args=(port, g, n_stop, go_ev, os.path.join(OUT, f"{arm}.{nm}.npy")))
               for nm, g in (("N", "mw"), ("O", "o"))]
        for r in rps + nps:
            r.start()
        time.sleep(1)
        out, t0 = {}, time.time()
        per_s = PACE / 1000.0 if load == "paced" else None
        rec(arm, phase="pace", vectors_per_s=PACE if per_s else None)
        ws = [threading.Thread(target=writer, args=(port, g, split[g], out, per_s)) for g in graphs]
        go_ev.set()
        for x in ws:
            x.start()
        ends = {}
        for x, g in zip(ws, graphs):
            x.join()
        n_stop.set()
        for r in nps:
            r.join()
        for g in graphs:
            ends[g] = out[g][-1][0] + out[g][-1][1]
        fl = None  # mode 5: the quiet second seals the last P
        if mode == "B":
            # WC's end of a design-B ingest: DRAIN, then two no-net-change writes.
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "DRAIN")
            fl = {g: drain_flush(c, g) for g in graphs}
        t_last = time.time()
        st1 = vstats(c)
        mv1 = mvcc_stats(c)
        if mv0 is not None and mv1 is not None:
            rec(arm, phase="mvcc_stats", during_load={k: mv1.get(k, 0) - mv0.get(k, 0) for k in mv1})
        t_one = one_graph(c, t_last, cap)
        reached = t_one is not None
        t_one = t_one or time.time()
        time.sleep(10)
        stop_ev.set()
        for r in rps:
            r.join()
        st2 = vstats(c)
        for g in graphs:
            L = np.array([x[1] for x in out[g]]) * 1000
            big = [round(x[1], 2) for x in out[g] if x[2] >= 100_000]
            rec(arm, phase="writes", graph=g, batches=len(L), t0=t0, t_end=ends[g],
                secs=round(ends[g] - t0, 1), p50_ms=round(float(np.percentile(L, 50)), 1),
                p99_ms=round(float(np.percentile(L, 99)), 1), max_ms=round(float(L.max()), 1), big_s=big)
            json.dump({"lat": out[g], "big": out[g + ".big"]}, open(os.path.join(OUT, f"{arm}.{g}.writes.json"), "w"))
            rec(arm, phase="big_writes", graph=g, big=out[g + ".big"])
        for nm in ("N", "O"):
            A = np.load(os.path.join(OUT, f"{arm}.{nm}.npy"))
            L = A[:, 1] * 1000
            rec(arm, phase="nwrites", client=nm, n=len(L), failed=int((A[:, 2] == 0).sum()),
                p50_ms=round(float(np.percentile(L, 50)), 2), p99_ms=round(float(np.percentile(L, 99)), 2),
                max_ms=round(float(L.max()), 2))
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
        for k in BIG_KEYS:
            row["all_" + k] = st1.get(k, 0) - st0.get(k, 0)
        row["mw_apply_graphs_max"] = st1.get("mw_apply_graphs_max")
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
            tpath = os.path.join(HOME, "b0", "gt10.npy")
            for g in graphs:
                cnt = c.execute_command("GRAPH.RO_QUERY", g, "MATCH (n:V) RETURN count(n)")[1][0][0]
                rec(arm, phase="count", graph=g, count=cnt)
                if load == "big" and arm not in SMOKE and os.environ.get("ST_RECALL") == "1":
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
