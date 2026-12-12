"""AR2 (#4030): both targets on t2a ARM with the decided writer rule. Ours (PL10's head d264fa4f9:
mode 5, W_MAX 50,000, the wait before commit by backlog level, at most 250 ms, inline writes never
wait) against the latest release, v6.2.1, at 0 workers, each in its own server.

  ar2.py run <arm>

AR's driver (spike/ar/ar.py) with:
  - ours' env: AR's mode-5 env, W_PER_COMMIT 1, 4 merge threads, 1 folder, plus PL9's C
    (FALKORDB_VECTOR_PRECOMMIT=1, FALKORDB_VECTOR_PACE_MAXWAIT_MS=250, FALKORDB_VECTOR_W_MAX=50000),
    as PL10's arm R; GRAPH.DEBUG VMERGE THREADS 4;
  - a PING every 100 ms (PL10's pinger), on every arm;
  - PL10's 1 s samples (t_ans, mw_main_live, fc_unfolded_vecs, pc_, pl_qg_ histogram);
  - the reader marks a read with no rows (ok 2), as PL10's;
  - the big-write load of PL9 (OB, RB): 300 x 1,000, one 100,000, 300 x 1,000, one 100,000,
    200 x 1,000, plus PL9's clients N (CREATE (:Other) to mw every 20 ms) and O (the same to o);
    VSTATS around each big write; recall reads node.i there (N's nodes share the node ids).
Arms:
  R1 R2   rel, v6.2.1, INDEX_WORKER_THREADS 0, no FALKORDB_ env: AR's load
  O1 O2   ours: AR's load
  OB RB   ours / rel: PL9's big-write load with N and O
  Os Rs OBs   smoke: AR_LINES writes of AR's load (Os, Rs); a short big-write schedule (OBs)
AR_SO_OURS, AR_SO_REL: the two modules. Paths: ~/b0 (B0's npy), ~/mf/texts_1000000.txt, ~/ar2/out.
"""
import json, multiprocessing as mp, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = os.path.expanduser("~")
OUT = os.environ.get("AR_OUT", os.path.join(HOME, "ar2", "out"))
SO = {"ours": os.environ["AR_SO_OURS"], "rel": os.environ["AR_SO_REL"]}
N = 1_000_000
TEXTS = os.path.join(HOME, "mf", f"texts_{N}.txt")
RSS_CAP = 12 * 2**30
MERGE_THREADS = 4
# arm -> (port, kind, load)
ARMS = {"R1": (26801, "rel", "main"), "O1": (26802, "ours", "main"), "R2": (26803, "rel", "main"),
        "O2": (26804, "ours", "main"), "OB": (26805, "ours", "big"), "RB": (26806, "rel", "big"),
        "Os": (26811, "ours", "main"), "Rs": (26812, "rel", "main"), "OBs": (26813, "ours", "bigsmoke"),
        "RBs": (26814, "rel", "bigsmoke")}
SCHED = {"big": [(1000, 300), (100_000, 1), (1000, 300), (100_000, 1), (1000, 200)],
         "bigsmoke": [(1000, 20), (10_000, 1), (1000, 20)]}
N_EVERY = 0.020  # PL9's N and O: one write every 20 ms, closed loop
OURS_ENV = {  # AR's (ar.py OURS_ENV) plus W_PER_COMMIT, the threads and PL9's C (PL10's arm R)
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
    "FALKORDB_VECTOR_PIPELINE": "5", "FALKORDB_VECTOR_WC_CAP_GRAPHS": "16",
    "FALKORDB_VECTOR_WC_CAP_VECS": "16384", "FALKORDB_VECTOR_MERGE_ROUND_FRAC": "0.02",
    "FALKORDB_VECTOR_W_PER_COMMIT": "1", "FALKORDB_VECTOR_MERGE_THREADS": str(MERGE_THREADS),
    "FALKORDB_VECTOR_PL_FOLDERS": "1",
    "FALKORDB_VECTOR_PRECOMMIT": "1", "FALKORDB_VECTOR_PACE_MAXWAIT_MS": "250",
    "FALKORDB_VECTOR_W_MAX": "50000",
}
PL_KEYS = ("pl_tasks", "pl_refolds", "pl_quiet_tasks", "pl_ready_full", "pl_out_of_order",
           "pl_head_blocked", "pl_ns_head_blocked", "pl_ns_cpu_refold", "pl_vec_refold",
           "pl_claim_fails", "pl_discarded", "pl_list_max", "pl_queue_max", "pl_ns_cpu_fold",
           "pl_vec_fold", "pl_idle_merges", "pl_below_min", "pl_cut_by_pmax", "pl_head_folds",
           "pl_vec_reins", "pl_seal_min", "pl_seal_pmax", "pl_seal_idle", "pl_seal_lone",
           "pl_comp_ns", "pl_g_merge", "pl_g_sealed", "pl_g_open", "pl_g_fold", "pl_g_wait",
           "pl_seal_ask") + tuple(f"pl_qg_{i}" for i in range(33))
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "mw_w_live", "mw_w_dead", "mw_frozen", "mw_main_live",
           "mw_apply_entries", "mw_ns_write_cpu", "mw_writes", "fc_started", "fc_published",
           "fc_discarded", "fc_vectors", "fc_ns_cpu", "fc_unfolded", "fc_unfolded_vecs",
           "fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max", "fc_inputs",
           "m_cpu_total", "pc_decisions", "pc_waited", "pc_ns", "pc_ns_max", "pc_early", "pc_gil",
           "pc_none", "pc_inline") + PL_KEYS
BIG_KEYS = ("freezes", "mw_apply_graphs", "mw_apply_entries", "mw_ns_apply_cpu", "mw_ns_write_cpu",
            "mw_writes", "mw_ns_f_fold_cpu", "mw_f_fold_vecs", "pc_ns", "pc_waited", "pc_decisions")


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


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def start(arm):
    port, kind, _ = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    log = os.path.join(OUT, f"{arm}.log")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", log, "--loadmodule", SO[kind], "THREAD_COUNT", "16"]
    if kind == "ours":
        env.update(OURS_ENV)
        args += ["INDEX_BUILD_THREAD_COUNT", "2"]
    else:
        args += ["INDEX_WORKER_THREADS", "0"]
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
    extra = {"workers": c.execute_command("GRAPH.CONFIG", "GET", "INDEX_WORKER_THREADS"),
             "threads": c.execute_command("GRAPH.CONFIG", "GET", "THREAD_COUNT"),
             "redis": c.info("server")["redis_version"], "so": SO[kind]}
    if kind == "ours":
        extra["vmerge"] = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(MERGE_THREADS))
        extra["vp1"] = c.execute_command("GRAPH.DEBUG", "VP1")
    rec(arm, phase="start", pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(), kind=kind,
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, **extra)
    return p, c


def reader(port, graph, stop_ev, path):
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    texts = [knn_text(Q[i], 40) for i in range(len(Q))]
    rows, i = [], 0
    while not stop_ev.is_set():
        t0, t = time.time(), time.perf_counter()
        try:
            r = c.execute_command("GRAPH.RO_QUERY", graph, texts[i % len(texts)])
            ok = 1 if len(r[1]) > 0 else 2  # 2: no rows
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, i % len(texts), ok))
        i += 1
    np.save(path, np.array(rows))


def pinger(port, stop_ev, path):
    """PL10's: a PING every 100 ms (each sent at its slot, or at once when behind): (sent, seconds)."""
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
    """PL9's N (graph mw) or O (graph o)."""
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


def big_texts(lines, sched):
    """PL10's: the schedule's writes from the 1,000-row texts, in order."""
    out, k = [], 0
    for per, cnt in sched:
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
    assert sum(n for _, n in out) == k * 1000
    return out


class Sampler(threading.Thread):
    """Once a second: RSS, CPU, load average, the VSTATS subset (t asked, t_ans answered). Kills
    the server past RSS_CAP."""

    def __init__(self, pid, port, arm):
        super().__init__(daemon=True)
        self.ours = ARMS[arm][1] == "ours"
        self.ps, self.c, self.arm = psutil.Process(pid), redis.Redis(port=port, decode_responses=True), arm
        self.stop, self.rows, self.killed = False, [], False

    def run(self):
        while not self.stop:
            t = time.time()
            try:
                rss = self.ps.memory_info().rss
                cpu = sum(self.ps.cpu_times()[:2])
                row = {"t": round(t, 3), "rss": rss, "cpu": round(cpu, 2), "load1": os.getloadavg()[0]}
                if self.ours:
                    st = vstats(self.c)
                    row["t_ans"] = round(time.time(), 3)
                    row.update({k: st.get(k) for k in VS_KEYS})
                self.rows.append(row)
                if rss > RSS_CAP:
                    self.killed = True
                    os.killpg(self.ps.pid, signal.SIGKILL)
                    return
            except (psutil.Error, redis.RedisError):
                return
            time.sleep(max(0, 1 - (time.time() - t)))


def writer(port, graph, texts, out, ours=True):
    """The graph's writes in order, at full speed; the last one freezes W (MF's VFOLDLOG FREEZE).
    VSTATS around each write of 100,000 or more (ours)."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    lat, bigs = [], []
    for j, (text, nv) in enumerate(texts):
        if ours and j == len(texts) - 1:
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        s0 = vstats(c) if ours and nv >= 10_000 else None
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", graph, text)
        lat.append((a, time.perf_counter() - t, nv))
        if s0 is not None:
            s1 = vstats(c)
            bigs.append(dict(write=j, t=a, secs=lat[-1][1], **{k: s1.get(k, 0) - s0.get(k, 0) for k in BIG_KEYS}))
    out[graph] = lat
    out[graph + ".big"] = bigs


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


def recall(c, arm, graph, T, efs=(10, 40, 100), ours=True, ret="id(node)"):
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    for ef in efs:
        texts = [knn_text(Q[i], ef, ret) for i in range(len(Q))]
        st0 = vstats(c) if ours else {}
        lat, hit = [], 0
        for qi in range(len(Q)):
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", graph, texts[qi])
            lat.append(time.perf_counter() - t)
            hit += len({row[0] for row in r[1][:10]} & set(T[qi].tolist()))
        st1 = vstats(c) if ours else {}
        L = np.array(lat) * 1000
        n_q = max(1, st1.get("q_count", 0) - st0.get("q_count", 0))
        rec(arm, phase="recall", graph=graph, ef=ef, nq=len(Q), ret=ret,
            recall=round(hit / (len(Q) * 10), 4),
            p50_ms=round(float(np.percentile(L, 50)), 3), p99_ms=round(float(np.percentile(L, 99)), 3),
            p999_ms=round(float(np.percentile(L, 99.9)), 3),
            evals=round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1) if ours else None,
            graphs=round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3) if ours else None)


def cmd_run(arm):
    port, kind, load = ARMS[arm]
    ours = kind == "ours"
    big = load != "main"
    g = "mw"
    p, c = start(arm)
    c.execute_command("GRAPH.QUERY", g, INDEX)
    if big:
        c.execute_command("GRAPH.QUERY", "o", "CREATE (:Other {i: -1})")
    smp = Sampler(p.pid, port, arm)
    smp.start()
    lines = [x.rstrip("\n") for x in open(TEXTS)]
    if big:
        texts = big_texts(lines, SCHED[load]) if load == "big" else big_texts(lines[:sum(n * k for n, k in SCHED[load]) // 1000], SCHED[load])
    else:
        if os.environ.get("AR_LINES"):  # smoke runs only: the first AR_LINES writes
            lines = lines[:int(os.environ["AR_LINES"])]
        texts = [(x, 1000) for x in lines]
    del lines
    rec(arm, phase="texts", writes=len(texts), vectors=sum(n for _, n in texts))
    cap = int(os.environ.get("FW_ONE_GRAPH_CAP", "300"))
    try:
        stop_ev, n_stop, go_ev = mp.Event(), mp.Event(), mp.Event()
        rps = [mp.Process(target=reader, args=(port, g, stop_ev, os.path.join(OUT, f"{arm}.{g}.reader.npy"))),
               mp.Process(target=pinger, args=(port, stop_ev, os.path.join(OUT, f"{arm}.ping.npy")))]
        nps = ([mp.Process(target=nwriter, args=(port, gg, n_stop, go_ev, os.path.join(OUT, f"{arm}.{nm}.npy")))
                for nm, gg in (("N", "mw"), ("O", "o"))] if big else [])
        st0 = vstats(c) if ours else {}
        for r in rps + nps:
            r.start()
        time.sleep(1)
        out, t0 = {}, time.time()
        w = threading.Thread(target=writer, args=(port, g, texts, out, ours))
        go_ev.set()
        w.start()
        w.join()
        n_stop.set()
        for r in nps:
            r.join()
        t_end = out[g][-1][0] + out[g][-1][1]
        t_last = time.time()
        st1 = vstats(c) if ours else {}
        if ours:  # mode 5: the quiet second seals the last P
            t_one = one_graph(c, t_last, cap)
            reached = t_one is not None
            t_one = t_one or time.time()
        else:  # rel at 0 workers indexes inline: complete when the last write returns
            t_one, reached = t_last, True
        time.sleep(30)
        stop_ev.set()
        for r in rps:
            r.join()
        st2 = vstats(c) if ours else {}
        L = np.array([x[1] for x in out[g]]) * 1000
        rec(arm, phase="writes", graph=g, batches=len(L), t0=t0, t_end=t_end,
            secs=round(t_end - t0, 1), p50_ms=round(float(np.percentile(L, 50)), 1),
            p99_ms=round(float(np.percentile(L, 99)), 1), p999_ms=round(float(np.percentile(L, 99.9)), 1),
            max_ms=round(float(L.max()), 1), big_s=[round(x[1], 2) for x in out[g] if x[2] >= 10_000])
        json.dump({"lat": out[g], "big": out[g + ".big"]}, open(os.path.join(OUT, f"{arm}.{g}.writes.json"), "w"))
        cpu0 = next((r["cpu"] for r in smp.rows if r["t"] >= t0), None)
        cpu1 = next((r["cpu"] for r in smp.rows if r["t"] >= t_end), None)
        row = dict(phase="ingest", kind=kind, load=load, t0=t0, t_end=t_end, t_last=t_last, t_one=t_one,
                   secs=round(t_end - t0, 1),
                   proc_cpu_ingest_s=None if cpu0 is None or cpu1 is None else round(cpu1 - cpu0, 1),
                   one_graph_reached=reached, one_graph_after_last_s=round(t_one - t_last, 1),
                   loadavg=loadavg(), killed=smp.killed)
        if ours:
            row["load_d"] = {k: st1.get(k, 0) - st0.get(k, 0) for k in VS_KEYS}
            row["settle_d"] = {k: st2.get(k, 0) - st1.get(k, 0) for k in VS_KEYS}
            row["write_cpu_s"] = round((st1["mw_ns_write_cpu"] - st0["mw_ns_write_cpu"]) / 1e9, 2)
            for k in ("fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max", "pc_ns_max"):
                row[k] = st1.get(k)
        rec(arm, **row)
        if not smp.killed:
            tpath = os.path.join(HOME, "b0", "gt10.npy")
            cnt = c.execute_command("GRAPH.RO_QUERY", g, "MATCH (n:V) RETURN count(n)")[1][0][0]
            rec(arm, phase="count", graph=g, count=cnt)
            recall(c, arm, g, np.load(tpath), ours=ours, ret="node.i" if big else "id(node)")
    finally:
        smp.stop = True
        smp.join(5)
        json.dump(smp.rows, open(os.path.join(OUT, f"{arm}.samples.json"), "w"))
        try:
            if ours:
                with open(os.path.join(OUT, f"{arm}.merges.jsonl"), "w") as f:
                    for x in c.execute_command("GRAPH.DEBUG", "VMWLOG"):
                        f.write(x + "\n")
                with open(os.path.join(OUT, f"{arm}.folds.jsonl"), "w") as f:
                    for x in c.execute_command("GRAPH.DEBUG", "VFOLDLOG"):
                        f.write(x + "\n")
                json.dump(vstats(c), open(os.path.join(OUT, f"{arm}.vstats.json"), "w"))
                flat = c.execute_command("GRAPH.DEBUG", "MVCC_STATS")
                rec(arm, phase="mvcc_stats", stats=flat if isinstance(flat, dict) else dict(zip(flat[::2], flat[1::2])))
        except redis.RedisError as e:
            rec(arm, phase="dump_error", err=str(e))
        try:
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
