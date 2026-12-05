"""B0 (#4030): the 1M baseline, one complete graph, ours (native) against main (RediSearch).

Run on the VM in a venv. One phase per call; rows appended to ~/b0/out/<server>.jsonl.
  b0.py prep                          fvecs/ivecs -> npy (base 1M, 10k queries, truth top-10)
  b0.py start <srv>                   server detached, pid in ~/b0/<srv>.pid
  b0.py load <srv> [graph]            1M base vectors as (:V {i, e}) nodes by UNWINDs of 1,000
  b0.py mem <srv> <tag>               RSS once settled (VmRSS stops moving)
  b0.py index <srv>                   CREATE VECTOR INDEX, timed to complete, with probes
  b0.py reads <srv> <graph> <tag>     recall / evals / p50 / p99 / QPS over EFS, 1 and 8 clients
  b0.py ingest <srv> <max_s>          graph 'ing': index on the empty graph, then 1M by UNWINDs
  b0.py stop <srv>
srv = m0 (main, INDEX_WORKER_THREADS 0) | m4 (main, 4 workers) | ours.
"""
import json, multiprocessing as mp, os, subprocess, sys, threading, time
import numpy as np
import redis

HOME = os.path.expanduser("~")
OUT = os.environ.get("B0_OUT", os.path.join(HOME, "b0", "out"))  # B0_OUT, B0_N: smoke runs
DATA = os.path.join(HOME, "data", "sift")
PORT = {"m0": 26601, "m4": 26602, "ours": 26603}
BIN = {"m0": "main", "m4": "main", "ours": "ours"}
G, GI, D = "b0", "ing", 128
N = int(os.environ.get("B0_N", 1_000_000))
EFS = (10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200)
OURS_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
    "FALKORDB_VECTOR_F": "4096",
}
TICK = os.sysconf("SC_CLK_TCK")


def rec(srv, **row):
    row = dict(srv=srv, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, f"{srv}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def xvecs(path, dtype, n=None):
    a = np.fromfile(path, dtype=np.int32)
    d = a[0]
    a = a.reshape(-1, d + 1)[:, 1:]
    a = a.view(dtype) if dtype == np.float32 else a
    return np.ascontiguousarray(a[:n] if n else a)


def base():
    return np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")


def queries():
    return np.load(os.path.join(HOME, "b0", "query.npy"))


def truth():
    return np.load(os.path.join(HOME, "b0", "gt10.npy"))


def conn(srv):
    return redis.Redis(port=PORT[srv], decode_responses=True, socket_timeout=None)


def pid(srv):
    return int(open(os.path.join(HOME, "b0", f"{srv}.pid")).read())


def status(p):
    s = {}
    for line in open(f"/proc/{p}/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            s[k] = int(v.split()[0]) * 1024
    return s


def cpu(p):
    f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TICK


def thread_cpu(p):
    out = {}
    for t in os.listdir(f"/proc/{p}/task"):
        try:
            f = open(f"/proc/{p}/task/{t}/stat").read().rsplit(")", 1)[1].split()
            out[t] = (int(f[11]) + int(f[12])) / TICK
        except OSError:
            pass
    return out


def q(c, g, s, ro=False):
    return c.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", g, s)


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def settle(p, window=20, step=2, tol=1 << 20, cap=300):
    xs, t0 = [], time.time()
    while True:
        xs.append(status(p)["VmRSS"])
        last = xs[-(window // step + 1):]
        if len(xs) > window // step and max(last) - min(last) < tol:
            return xs[-1], round(time.time() - t0), True
        if time.time() - t0 > cap:
            return xs[-1], round(time.time() - t0), False
        time.sleep(step)


def cmd_prep():
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(HOME, "b0", "base.npy"), xvecs(os.path.join(DATA, "sift_base.fvecs"), np.float32))
    np.save(os.path.join(HOME, "b0", "query.npy"), xvecs(os.path.join(DATA, "sift_query.fvecs"), np.float32))
    gt = xvecs(os.path.join(DATA, "sift_groundtruth.ivecs"), np.int32)
    np.save(os.path.join(HOME, "b0", "gt10.npy"), np.ascontiguousarray(gt[:, :10]))
    print(base().shape, queries().shape, truth().shape)


def cmd_start(srv):
    os.makedirs(OUT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    if srv == "ours":
        env.update(OURS_ENV)
    so = os.path.join(HOME, BIN[srv], "target", "release", "libfalkordb.so")
    err = open(os.path.join(OUT, f"{srv}.err"), "w")
    args = ["redis-server", "--port", str(PORT[srv]), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, f"{srv}.log"), "--loadmodule", so, "THREAD_COUNT", "16"]
    if srv == "m4":
        args += ["INDEX_WORKER_THREADS", "4"]
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    open(os.path.join(HOME, "b0", f"{srv}.pid"), "w").write(str(p.pid))
    c = conn(srv)
    for _ in range(400):
        try:
            c.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(os.path.join(OUT, f"{srv}.log")).read()
    cfg = c.execute_command("GRAPH.CONFIG", "GET", "INDEX_WORKER_THREADS")
    rec(srv, phase="start", pid=p.pid, args=" ".join(args[1:]), workers=cfg,
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
        redis=c.info("server")["redis_version"], **status(p.pid))


def load_batches(c, g, n, lat=None, stop_at=None):
    B = base()
    done = 0
    for s in range(0, n, 1000):
        if stop_at and time.time() > stop_at:
            break
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, n)))
        text = f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})"
        t = time.perf_counter()
        q(c, g, text)
        if lat is not None:
            lat.append((time.time(), time.perf_counter() - t))
        done = min(s + 1000, n)
    return done


def check_ids(c, g, n):
    ids = [0, 1, 777, n // 2, n - 1]
    got = q(c, g, f"MATCH (n) WHERE id(n) IN {ids} RETURN id(n), n.i ORDER BY id(n)", ro=True)[1]
    assert [tuple(r) for r in got] == [(i, i) for i in ids], got
    return q(c, g, "MATCH (n:V) RETURN count(n)", ro=True)[1][0][0]


def cmd_load(srv, g=G):
    c, t = conn(srv), time.time()
    load_batches(c, g, N)
    secs = time.time() - t
    rec(srv, phase="load", graph=g, n=N, count=check_ids(c, g, N), secs=round(secs, 1))


def cmd_stop(srv):
    p = pid(srv)
    try:
        conn(srv).shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    for _ in range(100):
        if not os.path.exists(f"/proc/{p}"):
            break
        time.sleep(0.1)
    rec(srv, phase="stop", pid=p, gone=not os.path.exists(f"/proc/{p}"))


def cmd_mem(srv, tag, graphs=(G,)):
    # The plan cache keeps the load queries' plans (1,000 literal vectors each): evict them.
    c = conn(srv)
    for g in graphs:
        for j in range(100):
            q(c, g, f"RETURN {j} AS x{j}", ro=True)
    rss, waited, ok = settle(pid(srv))
    rec(srv, phase="mem", tag=tag, rss=rss, rss_mib=round(rss / 2**20, 1), waited_s=waited,
        settled=ok, VmHWM=status(pid(srv))["VmHWM"])


class Probe(threading.Thread):
    """One small write (label P, no vector) and one point read per second on graph G."""

    def __init__(self, srv):
        super().__init__(daemon=True)
        self.srv, self.stop, self.w, self.r = srv, False, [], []

    def run(self):
        cw, cr = conn(self.srv), conn(self.srv)
        rt = threading.Thread(target=self.reads, args=(cr,), daemon=True)
        rt.start()
        while not self.stop:
            t0 = time.time()
            q(cw, G, "CREATE (:P {t: 1})")
            self.w.append((t0, time.time() - t0))
            time.sleep(max(0, 1 - (time.time() - t0)))
        rt.join()

    def reads(self, c):
        while not self.stop:
            t0 = time.time()
            q(c, G, "MATCH (n:V) WHERE id(n) = 12345 RETURN n.i", ro=True)
            self.r.append((t0, time.time() - t0))
            time.sleep(max(0, 1 - (time.time() - t0)))


def cmd_index(srv, g=G):
    c, p = conn(srv), pid(srv)
    open(f"/proc/{p}/clear_refs", "w").write("5")  # reset VmHWM: the peak below is the build's
    before, cpu0, th0 = status(p)["VmRSS"], cpu(p), thread_cpu(p)
    probe = Probe(srv)
    probe.start()
    time.sleep(2)
    t = time.time()
    q(c, g, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
            "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
    t_ret = time.time() - t
    t_op = None
    quiet, last_busy, prev = 0, time.time(), cpu(p)
    while True:
        time.sleep(1)
        now, cur = time.time(), cpu(p)
        if t_op is None and "OPERATIONAL" in str(q(c, g, "CALL db.indexes()", ro=True)[1]):
            t_op = now - t
        busy = cur - prev > 0.10  # more than 10% of one core over the last second
        prev = cur
        if busy:
            last_busy, quiet = now, 0
        else:
            quiet += 1
        if t_op is not None and quiet >= 5:
            break
    t_done = max(t_op, t_ret, last_busy - t)
    probe.stop = True
    probe.join(5)
    th1 = thread_cpu(p)
    busy_threads = sorted((round(th1[k] - th0.get(k, 0), 1) for k in th1), reverse=True)[:8]
    win = [x for x in probe.w if t - 1 <= x[0] <= t + t_done]
    rwin = [x for x in probe.r if t - 1 <= x[0] <= t + t_done]
    rec(srv, phase="index", graph=g, secs_returned=round(t_ret, 1),
        secs_operational=round(t_op, 1), secs_complete=round(t_done, 1),
        cpu_secs=round(cpu(p) - cpu0, 1), top_thread_cpu=busy_threads,
        rss_before=before, hwm=status(p)["VmHWM"], rss_after=status(p)["VmRSS"],
        probe_writes=len(win), probe_write_max_s=round(max((x[1] for x in win), default=0), 2),
        probe_write_p50_s=round(float(np.median([x[1] for x in win])), 4) if win else None,
        probe_reads=len(rwin), probe_read_max_s=round(max((x[1] for x in rwin), default=0), 2),
        probe_writes_over_1s=sum(1 for x in win if x[1] > 1),
        indexes=str(q(c, g, "CALL db.indexes()", ro=True)[1])[:300])
    json.dump({"w": probe.w, "r": probe.r, "t0": t},
              open(os.path.join(OUT, f"{srv}.{g}.probes.json"), "w"))


def knn_text(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


def run_queries(srv, g, texts, order, start, out):
    c = conn(srv)
    while time.time() < start:
        time.sleep(0.001)
    lat, ids = [], {}
    for qi in order:
        t = time.perf_counter()
        r = c.execute_command("GRAPH.RO_QUERY", g, texts[qi])
        lat.append(time.perf_counter() - t)
        ids[qi] = [row[0] for row in r[1][:10]]
    out.put((lat, ids))


def cmd_reads(srv, g, tag, efs=EFS):
    c, Q, T = conn(srv), queries(), truth()
    nq = len(Q)
    for ef in efs:
        texts = [knn_text(Q[i], ef) for i in range(nq)]
        for clients in (1, 8):
            st0 = vstats(c) if srv == "ours" else None
            out = mp.Queue()
            start = time.time() + 0.3
            orders = [list(range(w, nq, clients)) for w in range(clients)]
            ps = [mp.Process(target=run_queries, args=(srv, g, texts, orders[w], start, out))
                  for w in range(clients)]
            for p_ in ps:
                p_.start()
            res = [out.get() for _ in ps]
            for p_ in ps:
                p_.join()
            wall = time.time() - start
            lat = np.array([x for r in res for x in r[0]]) * 1000
            ids = {}
            for r in res:
                ids.update(r[1])
            hit = sum(len(set(ids[qi]) & set(T[qi].tolist())) for qi in range(nq))
            row = dict(phase="reads", graph=g, tag=tag, ef=ef, clients=clients, n=len(lat),
                       recall=round(hit / (nq * 10), 4),
                       p50_ms=round(float(np.percentile(lat, 50)), 3),
                       p99_ms=round(float(np.percentile(lat, 99)), 3),
                       max_ms=round(float(lat.max()), 2), qps=round(len(lat) / wall))
            if srv == "ours":
                st1 = vstats(c)
                n_q = max(1, st1["q_count"] - st0["q_count"])
                row["evals"] = round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1)
                row["graphs"] = round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3)
            rec(srv, **row)


def graphs_now(c, g):
    """Graphs one KNN query searches (ours): main + frozen + non-empty W."""
    st0 = vstats(c)
    q(c, g, knn_text(queries()[0], 10), ro=True)
    st1 = vstats(c)
    return st1["q_graphs"] - st0["q_graphs"]


def cmd_ingest(srv, max_s):
    c, p = conn(srv), pid(srv)
    open(f"/proc/{p}/clear_refs", "w").write("5")
    rss0 = status(p)["VmRSS"]
    if srv == "ours":
        rec(srv, phase="vmerge", before=c.execute_command("GRAPH.DEBUG", "VMERGE"),
            after=c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "4"))
        st_base = vstats(c)
    q(c, GI, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
             "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
    samples, stop = [], [False]
    cs = conn(srv)

    def sampler():
        while not stop[0]:
            row = [round(time.time(), 2), status(p)["VmRSS"], round(cpu(p), 2)]
            if srv == "ours":
                st = vstats(cs)
                row += [st["freezes"], st["m_started"], st["m_published"], st["m_inserted"]]
            samples.append(row)
            time.sleep(2)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    lat, t0 = [], time.time()
    done = load_batches(c, GI, N, lat=lat, stop_at=t0 + max_s)
    t_ing = time.time() - t0
    L = np.array([x[1] for x in lat]) * 1000
    extra = {}
    if srv == "ours":
        # Wait for the merges that run on their own: none running and fewer than K frozen graphs,
        # or nothing changes for 60 s.
        last_change, prev = time.time(), None
        while True:
            st = vstats(c)
            running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
            key = (st["m_started"], st["m_published"])
            if key != prev:
                prev, last_change = key, time.time()
            if running == 0 and time.time() - last_change > 10:
                break
            time.sleep(1)
        log = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
        log = [log[i:i + 3] for i in range(0, len(log), 3)]
        log = [x for x in log if x[0] >= t0 * 1e9]  # this ingest's merges only
        st = vstats(c)
        ends = [e for s_, e, pub in log if pub]
        extra = dict(
            merges_started=st["m_started"] - st_base["m_started"],
            merges_published=st["m_published"] - st_base["m_published"],
            merges_discarded=st["m_discarded"] - st_base["m_discarded"],
            freezes=st["freezes"] - st_base["freezes"],
            m_inserted=st["m_inserted"] - st_base["m_inserted"],
            folded_secs=round(max(ends) / 1e9 - t0, 1) if ends else None,
            graphs_after=graphs_now(c, GI),
            merge_wall_s=[round((e - s_) / 1e9, 2) for s_, e, pub in log],
            vstats={k: v for k, v in st.items() if k.startswith(("m_", "ns_m_", "rebases", "freezes",
                                                                  "w_", "ns_w", "pub_", "ns_pub"))})
    stop[0] = True
    th.join(5)
    json.dump({"t0": t0, "lat": lat, "samples": samples},
              open(os.path.join(OUT, f"{srv}.ingest.json"), "w"))
    rec(srv, phase="ingest", done=done, secs=round(t_ing, 1), rate=round(done / t_ing),
        batches=len(L), p50_ms=round(float(np.percentile(L, 50)), 1),
        p99_ms=round(float(np.percentile(L, 99)), 1), max_ms=round(float(L.max()), 1),
        rss_before=rss0, rss_peak_sampled=max(s[1] for s in samples), hwm=status(p)["VmHWM"],
        count=q(c, GI, "MATCH (n:V) RETURN count(n)", ro=True)[1][0][0], **extra)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"prep": lambda: cmd_prep(),
     "start": lambda: cmd_start(a[1]),
     "load": lambda: cmd_load(a[1], *(a[2:3])),
     "mem": lambda: cmd_mem(a[1], a[2], tuple(a[3].split(",")) if len(a) > 3 else (G,)),
     "stop": lambda: cmd_stop(a[1]),
     "index": lambda: cmd_index(a[1]),
     "reads": lambda: cmd_reads(a[1], a[2], a[3],
                                tuple(int(x) for x in a[4].split(",")) if len(a) > 4 else EFS),
     "ingest": lambda: cmd_ingest(a[1], float(a[2])),
     }[a[0]]()
