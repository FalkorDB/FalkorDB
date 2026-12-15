"""VE1 (#4030): 1M reads through the vector store, end to end, on ARM.

Three servers, all resident, one measured at a time:
  S  ours (the VE1 commit) with AR2's ours env plus FALKORDB_VE1_STORE=1: the index reads every
     vector through the VS2 vector store, kept by the write path in the writer's fork
  A  the same build and env without FALKORDB_VE1_STORE: the aligned attribute store (change 1+2)
  R  v6.2.1, INDEX_WORKER_THREADS 0, no FALKORDB_ env

  ve1.py start                 the three servers (VE1_ARMS overrides, e.g. "S A" on the Mac)
  ve1.py load <arm>            CREATE VECTOR INDEX on the empty graph, then the UNWIND texts from one
                               writer at full speed; ours: the last write freezes W, then wait for
                               one graph; RSS / used_memory once settled
  ve1.py reads <arm> <round>   a 2,000-query warm pass at ef 40, then per ef 10,000 queries (all of
                               the query file), one client, in order: recall@10, p50/p99/p99.9,
                               server CPU per query (INFO used_cpu_user + used_cpu_sys), and for
                               ours the graphs and distances per query (VSTATS)
  ve1.py mem <arm> <tag>       RSS settled, used_memory, and the vector store's structure (VE1)
  ve1.py stop <arm>
Index: M 32, efConstruction 200, euclidean, efRuntime 1, so ef = k (B0's convention); the first 10
rows are scored. R's ef: 10, 40, 100; ours: a sweep, so equal recall is read from the table.
Paths: VE1_TEXTS (UNWIND texts), VE1_QUERY, VE1_TRUTH (npy), VE1_OUT; VE1_SO_OURS, VE1_SO_REL.
A watchdog thread in `load` kills a server past VE1_RSS_CAP (default 12 GiB).
"""
import json, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = os.path.expanduser("~")
OUT = os.environ.get("VE1_OUT", os.path.join(HOME, "ve1", "out"))
TEXTS = os.environ.get("VE1_TEXTS", os.path.join(HOME, "mf", "texts_1000000.txt"))
QUERY = os.environ.get("VE1_QUERY", os.path.join(HOME, "b0", "query.npy"))
TRUTH = os.environ.get("VE1_TRUTH", os.path.join(HOME, "b0", "gt10.npy"))
SO = {"ours": os.environ.get("VE1_SO_OURS", os.path.join(HOME, "ours/target/release/libfalkordb.so")),
      "rel": os.environ.get("VE1_SO_REL", os.path.join(HOME, "rel/target/release/libfalkordb.so"))}
SERVER = os.environ.get("VE1_SERVER", "redis-server")
BASEPORT = int(os.environ.get("VE1_PORT", "26901"))
ARMS = {"S": (BASEPORT, "ours", True), "A": (BASEPORT + 1, "ours", False), "R": (BASEPORT + 2, "rel", False)}
RSS_CAP = int(os.environ.get("VE1_RSS_CAP", str(12 * 2**30)))
MERGE_THREADS = 4
G = "ve"
EFS = {"rel": [int(x) for x in os.environ.get("VE1_EFS_REL", "10,40,100").split(",")],
       "ours": [int(x) for x in os.environ.get("VE1_EFS_OURS", "10,20,25,30,35,40,50,60,70,80,90,100").split(",")]}
WARM = int(os.environ.get("VE1_WARM", "2000"))
OURS_ENV = {  # AR2's (spike/ar2/ar2.py OURS_ENV): PL10's arm R with 4 merge threads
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
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "mw_w_live", "mw_w_dead", "mw_frozen", "mw_main_live",
           "fc_started", "fc_published", "fc_discarded", "fc_unfolded_vecs", "pc_waited", "pc_ns")


def rec(arm, **row):
    row = dict(arm=arm, t=time.strftime("%H:%M:%S"), run=os.environ.get("VE1_RUN"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def conn(arm):
    return redis.Redis(port=ARMS[arm][0], decode_responses=True, socket_timeout=None, protocol=2)


def pid(arm):
    return int(open(os.path.join(OUT, f"{arm}.pid")).read())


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


def server_cpu(c):
    i = c.info("cpu")
    return float(i["used_cpu_user"]) + float(i["used_cpu_sys"])


def rss(p):
    return psutil.Process(p).memory_info().rss


def settle(p, window=20, step=2, tol=1 << 20, cap=300):
    xs, t0 = [], time.time()
    while True:
        xs.append(rss(p))
        last = xs[-(window // step + 1):]
        if len(xs) > window // step and max(last) - min(last) < tol:
            return xs[-1], round(time.time() - t0), True
        if time.time() - t0 > cap:
            return xs[-1], round(time.time() - t0), False
        time.sleep(step)


def cmd_start(arms):
    for arm in arms:
        port, kind, store = ARMS[arm]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
        log = os.path.join(OUT, f"{arm}.log")
        args = [SERVER, "--port", str(port), "--save", "", "--appendonly", "no",
                "--logfile", log, "--loadmodule", SO[kind], "THREAD_COUNT", "16"]
        if kind == "ours":
            env.update(OURS_ENV)
            if store:
                env["FALKORDB_VE1_STORE"] = "1"
            args += ["INDEX_BUILD_THREAD_COUNT", "2"]
        else:
            args += ["INDEX_WORKER_THREADS", "0"]
        err = open(os.path.join(OUT, f"{arm}.err"), "a")
        p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        open(os.path.join(OUT, f"{arm}.pid"), "w").write(str(p.pid))
        c = conn(arm)
        for _ in range(400):
            try:
                c.ping()
                break
            except redis.ConnectionError:
                time.sleep(0.05)
        assert "Module 'graph' loaded" in open(log).read(), f"{arm}: module not loaded"
        extra = {"workers": c.execute_command("GRAPH.CONFIG", "GET", "INDEX_WORKER_THREADS"),
                 "threads": c.execute_command("GRAPH.CONFIG", "GET", "THREAD_COUNT"),
                 "redis": c.info("server")["redis_version"], "so": SO[kind]}
        if kind == "ours":
            extra["vmerge"] = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(MERGE_THREADS))
        rec(arm, phase="start", pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(), kind=kind,
            env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, **extra)


class Watch(threading.Thread):
    """Once a second: RSS and CPU; kills the server past RSS_CAP."""

    def __init__(self, p):
        super().__init__(daemon=True)
        self.ps, self.stop, self.rows, self.killed = psutil.Process(p), False, [], False

    def run(self):
        while not self.stop:
            try:
                r = self.ps.memory_info().rss
                self.rows.append((round(time.time(), 2), r, round(sum(self.ps.cpu_times()[:2]), 2)))
                if r > RSS_CAP:
                    self.killed = True
                    os.killpg(self.ps.pid, signal.SIGKILL)
                    return
            except psutil.Error:
                return
            time.sleep(1)


def one_graph(c, cap):
    """AR2's: no frozen graph, W empty, no merge or fold running, held 0.6 s."""
    ok_since, t0 = None, time.time()
    while time.time() < t0 + cap:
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


def mem(arm, tag, c, p):
    r, secs, settled = settle(p)
    m = c.info("memory")
    row = dict(phase="mem", tag=tag, rss=r, rss_mib=round(r / 2**20, 1), settle_s=secs, settled=settled,
               used_memory=m["used_memory"], allocator_allocated=m.get("allocator_allocated"),
               allocator_resident=m.get("allocator_resident"), mem_allocator=m.get("mem_allocator"),
               loadavg=loadavg())
    if ARMS[arm][1] == "ours":
        row["ve1"] = c.execute_command("GRAPH.DEBUG", "VE1", G)
    rec(arm, **row)


def cmd_load(arm):
    port, kind, _ = ARMS[arm]
    ours = kind == "ours"
    c, p = conn(arm), pid(arm)
    w = Watch(p)
    w.start()
    mem(arm, "empty", c, p)
    c.execute_command("GRAPH.QUERY", G, INDEX)
    lines = [x.rstrip("\n") for x in open(TEXTS)]
    st0 = vstats(c) if ours else {}
    cpu0, t0 = server_cpu(c), time.time()
    lat = []
    for j, text in enumerate(lines):
        if ours and j == len(lines) - 1:
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        t = time.perf_counter()
        c.execute_command("GRAPH.QUERY", G, text)
        lat.append(time.perf_counter() - t)
        if w.killed:
            break
    t_end = time.time()
    t_one, reached = t_end, True
    if ours:
        t1 = one_graph(c, 900)
        reached, t_one = t1 is not None, t1 or time.time()
    L = np.array(lat) * 1000
    row = dict(phase="load", writes=len(lat), secs=round(t_end - t0, 1),
               p50_ms=round(float(np.percentile(L, 50)), 1), p99_ms=round(float(np.percentile(L, 99)), 1),
               max_ms=round(float(L.max()), 1), one_graph=reached, one_graph_after_s=round(t_one - t_end, 1),
               cpu_s=round(server_cpu(c) - cpu0, 1), killed=w.killed, loadavg=loadavg(),
               rss_peak_mib=round(max(x[1] for x in w.rows) / 2**20, 1) if w.rows else None)
    if ours:
        st1 = vstats(c)
        row["vstats_d"] = {k: st1.get(k, 0) - st0.get(k, 0) for k in VS_KEYS}
        row["mw_main_live"] = st1.get("mw_main_live")
    rec(arm, **row)
    json.dump(w.rows, open(os.path.join(OUT, f"{arm}.load_watch.json"), "w"))
    w.stop = True
    if not w.killed:
        cnt = c.execute_command("GRAPH.RO_QUERY", G, "MATCH (n:V) RETURN count(n)")[1][0][0]
        rec(arm, phase="count", count=cnt)
        mem(arm, "loaded", c, p)


def cmd_reads(arm, rnd):
    port, kind, _ = ARMS[arm]
    ours = kind == "ours"
    c, p = conn(arm), pid(arm)
    Q, T = np.load(QUERY), np.load(TRUTH)
    nq = len(Q)
    warm = [knn_text(Q[i % nq], 40) for i in range(WARM)]
    for t in warm:
        c.execute_command("GRAPH.RO_QUERY", G, t)
    for ef in EFS[kind]:
        texts = [knn_text(Q[i], ef) for i in range(nq)]
        st0 = vstats(c) if ours else {}
        la0 = loadavg()
        cpu0 = server_cpu(c)
        lat, hit, short = np.empty(nq), 0, 0
        for qi in range(nq):
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", G, texts[qi])
            lat[qi] = time.perf_counter() - t
            ids = [row[0] for row in r[1][:10]]
            short += len(ids) < 10
            hit += len(set(ids) & set(T[qi][:10].tolist()))
        cpu1 = server_cpu(c)
        st1 = vstats(c) if ours else {}
        L = lat * 1000
        row = dict(phase="reads", round=rnd, ef=ef, nq=nq, recall=round(hit / (nq * 10), 4), short=short,
                   p50_ms=round(float(np.percentile(L, 50)), 4), p99_ms=round(float(np.percentile(L, 99)), 4),
                   p999_ms=round(float(np.percentile(L, 99.9)), 4), mean_ms=round(float(L.mean()), 4),
                   max_ms=round(float(L.max()), 3),
                   cpu_us_per_q=round((cpu1 - cpu0) * 1e6 / nq, 1), loadavg0=la0, loadavg1=loadavg())
        if ours:
            n_q = max(1, st1["q_count"] - st0["q_count"])
            row["evals"] = round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1)
            row["graphs"] = round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3)
        rec(arm, **row)
        np.save(os.path.join(OUT, f"lat_{arm}_r{rnd}_ef{ef}.npy"), lat)


def cmd_mem(arm, tag):
    mem(arm, tag, conn(arm), pid(arm))


def cmd_stop(arm):
    c, p = conn(arm), pid(arm)
    if ARMS[arm][1] == "ours":
        try:
            json.dump(vstats(c), open(os.path.join(OUT, f"{arm}.vstats.json"), "w"))
        except redis.RedisError:
            pass
    try:
        c.shutdown(nosave=True)
    except redis.RedisError:
        pass
    time.sleep(1)
    if psutil.pid_exists(p):
        os.killpg(p, signal.SIGKILL)
    rec(arm, phase="stop")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "start":
        cmd_start(os.environ.get("VE1_ARMS", "S A R").split())
    elif a[0] == "load":
        cmd_load(a[1])
    elif a[0] == "reads":
        cmd_reads(a[1], int(a[2]))
    elif a[0] == "mem":
        cmd_mem(a[1], a[2])
    elif a[0] == "stop":
        cmd_stop(a[1])
