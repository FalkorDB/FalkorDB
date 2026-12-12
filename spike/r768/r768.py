"""R768 (#4030): recall@10 of ours (the spike's native Vamana index, mode 5, at d264fa4f9) against
the latest release (v6.2.1, RediSearch's HNSW) on Cohere 1M (768 dimensions), at the same M,
efConstruction and ef, built two ways.

  r768.py run <arm>

Arms (port, engine, way, M):
  OB   ours, built:  1,000 writes of UNWIND 1,000 with no index, then CREATE VECTOR INDEX; wait until
       the index answers (db.indexes OPERATIONAL, a KNN with rows) and is one graph (VSTATS)
  RB   rel, built:   the same; wait until it answers and the server is idle (CPU)
  OL   ours, loaded: CREATE VECTOR INDEX on the empty graph, then the 1,000 writes; wait for one graph
  RL   rel, loaded:  the same; wait until the server is idle (at 0 workers: when the last write returns)
  OB32 RB32 OL32 RL32: the same at M 32.
Index: dimension 768, euclidean on unit vectors (ours is euclidean only), efConstruction 200,
efRuntime 10 (the default). Recall@10 at ef 10 / 40 / 100: KNN at k = ef, so L = max(efRuntime, k) =
ef on both engines (ours vector.rs:5408, VecSim hnsw.h:1984), the top 10 by score; the search is the
one k 10 runs at efRuntime ef. 3 passes over the 1,000 test queries, one client, idle. Writes and
KNN send their vectors as CYPHER parameters (as a client does; the inline form parses 4x slower).
Ours: PL10's arm R (PL9's mode 5 env + FALKORDB_VECTOR_PRECOMMIT=1, PACE_MAXWAIT_MS=250,
W_MAX=50000) with 4 merge threads (env and GRAPH.DEBUG VMERGE THREADS 4), INDEX_BUILD_THREAD_COUNT 2.
Rel: no FALKORDB_ env, INDEX_WORKER_THREADS $R768_REL_WORKERS (default 0).
Env: R768_SO_OURS, R768_SO_REL; R768_OUT, R768_LINES (smoke runs only).
"""
import itertools, json, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = os.path.expanduser("~")
OUT = os.environ.get("R768_OUT", os.path.join(HOME, "r768", "out"))
D = os.path.join(HOME, "r768", "data")
SO = {"ours": os.environ["R768_SO_OURS"], "rel": os.environ["R768_SO_REL"]}
TEXTS = os.path.join(D, "texts.txt")
RSS_CAP = 48 * 2**30
GRAPH = "g"
ARMS = {"OB": (26801, "ours", "built", 16), "RB": (26802, "rel", "built", 16),
        "OL": (26803, "ours", "loaded", 16), "RL": (26804, "rel", "loaded", 16),
        "OB32": (26805, "ours", "built", 32), "RB32": (26806, "rel", "built", 32),
        "OL32": (26807, "ours", "loaded", 32), "RL32": (26808, "rel", "loaded", 32)}
MERGE_THREADS = 4
OURS_ENV = {  # PL10's arm R: PL9's mode 5 (pl10.py OURS_ENV) + C_ENV; merge threads 4 here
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
EFS = (10, 40, 100)
PASSES = 3


def index_text(m):
    return ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 768, "
            f"similarityFunction: 'euclidean', M: {m}, efConstruction: 200, efRuntime: 10}}")


def rec(arm, **row):
    row = dict(arm=arm, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(map("%.9g".__mod__, v.tolist())) + "]"


def knn_text(qv, k):
    """The KNN as a client sends it: the query vector as a CYPHER parameter."""
    return (f"CYPHER q={vec(qv)} CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32($q)) "
            f"YIELD node, score RETURN id(node), score")


def as_param(line):
    """A texts.txt line (MF's form, the rows inline) as the same write with the rows as a CYPHER
    parameter: about 4x cheaper to parse at 768 dimensions (parsetest.py: 0.40 s against 1.57 s)."""
    rows = line.split("UNWIND ", 1)[1].split(" AS r CREATE", 1)[0]
    return f"CYPHER rows={rows} UNWIND $rows AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})"


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def start(arm):
    port, kind, way, m = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    log = os.path.join(OUT, f"{arm}.log")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", log, "--loadmodule", SO[kind], "THREAD_COUNT", "16"]
    if kind == "ours":
        env.update(OURS_ENV)
        args += ["INDEX_BUILD_THREAD_COUNT", "2"]
    else:
        args += ["INDEX_WORKER_THREADS", os.environ.get("R768_REL_WORKERS", "0")]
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
             "redis": c.info("server")["redis_version"], "so": SO[kind]}
    if kind == "ours":
        extra["vmerge"] = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(MERGE_THREADS))
    rec(arm, phase="start", pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(), kind=kind,
        way=way, m=m, env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, **extra)
    return p, c


class Sampler(threading.Thread):
    """Once a second: RSS and CPU of the server (and VSTATS for ours). Kills it past RSS_CAP."""

    def __init__(self, pid, port, ours):
        super().__init__(daemon=True)
        self.ps, self.ours = psutil.Process(pid), ours
        self.c = redis.Redis(port=port, decode_responses=True)
        self.stop, self.rows, self.killed = False, [], False

    def run(self):
        while not self.stop:
            t = time.time()
            try:
                rss = self.ps.memory_info().rss
                row = {"t": round(t, 3), "rss": rss, "cpu": round(sum(self.ps.cpu_times()[:2]), 2),
                       "load1": os.getloadavg()[0]}
                if self.ours:
                    st = vstats(self.c)
                    row.update({k: st.get(k) for k in (
                        "mw_w_live", "mw_frozen", "mw_main_live", "fc_unfolded_vecs", "m_started",
                        "m_published", "pc_waited", "pc_ns")})
                self.rows.append(row)
                if rss > RSS_CAP:
                    self.killed = True
                    os.killpg(self.ps.pid, signal.SIGKILL)
                    return
            except (psutil.Error, redis.RedisError):
                return
            time.sleep(max(0, 1 - (time.time() - t)))

    def cpu_rate(self, secs):
        """Server CPU seconds per second over the last `secs` samples, or None."""
        r = self.rows[-(secs + 1):]
        if len(r) < secs + 1:
            return None
        return (r[-1]["cpu"] - r[0]["cpu"]) / max(1e-9, r[-1]["t"] - r[0]["t"])


def write_all(c, arm, lines):
    lat = []
    t0 = time.time()
    for j, text in enumerate(lines):
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", GRAPH, text)
        lat.append((a, time.perf_counter() - t))
        if (j + 1) % 50 == 0:
            print(f"{time.strftime('%H:%M:%S')} {arm} writes {j + 1} secs {time.time() - t0:.1f} "
                  f"last_ms {lat[-1][1] * 1000:.0f}", flush=True)
    return t0, lat


def one_graph(c, cap):
    """Ours: every graph down to main (no frozen graph, W empty, no merge or fold running), held
    0.6 s (AR's one_graph)."""
    ok_since, end = None, time.time() + cap
    while time.time() < end:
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


def idle(smp, cap, secs=5, rate=0.05):
    """Rel: the server's CPU under `rate` CPU-s/s over `secs` seconds (its workers, if any, done)."""
    end = time.time() + cap
    time.sleep(secs + 1.5)
    while time.time() < end:
        r = smp.cpu_rate(secs)
        if r is not None and r < rate:
            return time.time() - secs
        time.sleep(1)
    return None


def indexes(c):
    return c.execute_command("GRAPH.RO_QUERY", GRAPH, "CALL db.indexes()")


def available(c, cap, q0):
    """The index answers: db.indexes shows no UNDER CONSTRUCTION and a KNN k 10 returns rows."""
    end, probe, last = time.time() + cap, knn_text(q0, 10), None
    while time.time() < end:
        try:
            s = json.dumps(indexes(c))
            if "UNDER CONSTRUCTION" not in s.upper():
                r = c.execute_command("GRAPH.RO_QUERY", GRAPH, probe)
                if len(r[1]) > 0:
                    return time.time(), s
        except redis.ResponseError as e:
            last = str(e)
        time.sleep(2)
    return None, last


def recall(c, arm, gt, nq):
    Q = np.load(os.path.join(D, "query.npy"))[:nq]
    for ef in EFS:
        texts = [knn_text(Q[i], ef) for i in range(nq)]
        lat, passes = [], []
        for _ in range(PASSES):
            got = []
            for qi in range(nq):
                t = time.perf_counter()
                r = c.execute_command("GRAPH.RO_QUERY", GRAPH, texts[qi])
                lat.append(time.perf_counter() - t)
                got.append(sorted(((float(x[1]), int(x[0])) for x in r[1]), key=lambda y: y[0]))
            passes.append(got)
        first = passes[0]
        same = all(p[qi] == first[qi] for p in passes[1:] for qi in range(nq))
        hit = sum(len({n for _, n in first[qi][:10]} & set(gt[qi].tolist())) for qi in range(nq))
        short = sum(len(first[qi]) < 10 for qi in range(nq))
        L = np.array(lat) * 1000
        rec(arm, phase="recall", ef=ef, k=ef, nq=nq, recall=round(hit / (nq * 10), 4),
            p50_ms=round(float(np.percentile(L, 50)), 3), p99_ms=round(float(np.percentile(L, 99)), 3),
            p999_ms=round(float(np.percentile(L, 99.9)), 3), max_ms=round(float(L.max()), 3),
            n_lat=len(L), passes_identical=same, queries_under_10=short)
        np.save(os.path.join(OUT, f"{arm}.lat_ef{ef}.npy"), L)
        top = np.array([[n for _, n in first[qi][:10]] + [-1] * (10 - len(first[qi][:10]))
                        for qi in range(nq)], dtype=np.int64)
        sc = np.array([[s for s, _ in first[qi][:10]] + [np.nan] * (10 - len(first[qi][:10]))
                       for qi in range(nq)], dtype=np.float64)
        np.savez(os.path.join(OUT, f"{arm}.res_ef{ef}.npz"), ids=top, scores=sc)


def kernel_check(arm, nq=100):
    """The engine's score against numpy on the 100 first queries' top 1 (and all their top 10)."""
    base = np.load(os.path.join(D, "base.npy"), mmap_mode="r")
    Q = np.load(os.path.join(D, "query.npy"))
    z = np.load(os.path.join(OUT, f"{arm}.res_ef10.npz"))
    ids, sc = z["ids"][:nq], z["scores"][:nq]
    nq = len(ids)
    out = {}
    for name, cols in (("top1", slice(0, 1)), ("top10", slice(0, 10))):
        a, b = [], []
        for qi in range(nq):
            for j in range(10)[cols]:
                if ids[qi, j] < 0:
                    continue
                x = np.asarray(base[ids[qi, j]], dtype=np.float64)
                d = float(((x - Q[qi].astype(np.float64)) ** 2).sum())
                a.append(sc[qi, j])
                b.append(d)
        a, b = np.array(a), np.array(b)
        rel = np.abs(a - b) / np.maximum(b, 1e-12)
        out[name] = dict(pairs=len(a), max_abs=float(np.abs(a - b).max()), max_rel=float(rel.max()),
                         mean_rel=float(rel.mean()), sqrt_max_rel=float(
                             (np.abs(a - np.sqrt(b)) / np.sqrt(np.maximum(b, 1e-12))).max()))
    rec(arm, phase="kernel", **out)


def cmd_run(arm):
    port, kind, way, m = ARMS[arm]
    ours = kind == "ours"
    n_lines = int(os.environ.get("R768_LINES", "1000"))  # fewer: smoke runs only
    with open(TEXTS) as f:
        lines = [as_param(x.rstrip("\n")) for x in itertools.islice(f, n_lines)]
    nvec = len(lines) * 1000
    gt = np.load(os.path.join(D, "gt10.npy"))
    nq = int(os.environ.get("R768_NQ", "1000"))
    Q = np.load(os.path.join(D, "query.npy"))
    p, c = start(arm)
    smp = Sampler(p.pid, port, ours)
    smp.start()
    cap = int(os.environ.get("R768_WAIT_CAP", "7200"))
    try:
        if way == "loaded":
            c.execute_command("GRAPH.QUERY", GRAPH, index_text(m))
            rec(arm, phase="index", text=index_text(m), indexes=indexes(c))
        t0, lat = write_all(c, arm, lines)
        t_last = lat[-1][0] + lat[-1][1]
        L = np.array([x[1] for x in lat]) * 1000
        rec(arm, phase="writes", writes=len(L), vectors=nvec, secs=round(t_last - t0, 1),
            p50_ms=round(float(np.percentile(L, 50)), 1), p99_ms=round(float(np.percentile(L, 99)), 1),
            max_ms=round(float(L.max()), 1), loadavg=loadavg())
        json.dump({"lat": lat}, open(os.path.join(OUT, f"{arm}.writes.json"), "w"))
        if way == "built":
            t_create = time.time()
            c.execute_command("GRAPH.QUERY", GRAPH, index_text(m))
            t_ret = time.time()
            t_av, info = available(c, cap, Q[0])
            row = dict(phase="build", text=index_text(m), create_returned_s=round(t_ret - t_create, 2),
                       available=t_av is not None,
                       available_s=None if t_av is None else round(t_av - t_create, 1), info=info)
            t_ref = t_create
        else:
            t_ref = t_last
            t_av, info = available(c, cap, Q[0])
            row = dict(phase="settle", available=t_av is not None,
                       available_after_last_s=None if t_av is None else round(t_av - t_last, 1), info=info)
        if ours:
            t_one = one_graph(c, cap)
            row.update(one_graph=t_one is not None,
                       one_graph_s=None if t_one is None else round(t_one - t_ref, 1))
            t_done = t_one
        else:
            t_idle = idle(smp, cap)
            row.update(idle=t_idle is not None,
                       idle_s=None if t_idle is None else round(t_idle - t_ref, 1))
            t_done = t_idle
        row.update(done_s=None if t_done is None else round(max(t_done, t_av or 0) - t_ref, 1),
                   load_secs=round(t_last - t0, 1), loadavg=loadavg(), killed=smp.killed)
        if ours:
            row["vstats"] = vstats(c)
        rec(arm, **row)
        if not smp.killed:
            cnt = c.execute_command("GRAPH.RO_QUERY", GRAPH, "MATCH (n:V) RETURN count(n)")[1][0][0]
            bad = c.execute_command("GRAPH.RO_QUERY", GRAPH,
                                    "MATCH (n:V) WHERE id(n) <> n.i RETURN count(n)")[1][0][0]
            rec(arm, phase="count", count=cnt, id_ne_i=bad, indexes=indexes(c))
            recall(c, arm, gt, nq)
            kernel_check(arm)
    finally:
        smp.stop = True
        smp.join(5)
        json.dump(smp.rows, open(os.path.join(OUT, f"{arm}.samples.json"), "w"))
        try:
            if ours:
                json.dump(vstats(c), open(os.path.join(OUT, f"{arm}.vstats.json"), "w"))
            c.shutdown(nosave=True)
        except redis.RedisError:
            pass
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        rss_max = max((r["rss"] for r in smp.rows), default=0)
        rec(arm, phase="stop", rss_max_mib=round(rss_max / 2**20, 1), killed=smp.killed,
            loadavg=loadavg())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2])
