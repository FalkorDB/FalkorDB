"""R1 (#4030): reads and memory at 1M SIFT on ARM, ours (native) against main (RediSearch).

Run on the VM in a venv. One phase per call, results appended to ~/r1/<engine>.jsonl:
  r1.py prep                      fvecs -> npy (base 1M, first 1,000 queries)
  r1.py start <engine>            server detached (survives this script), pid in ~/r1/<engine>.pid
  r1.py load <engine> <n>         first n base vectors as (:V {i, e}) nodes, ids checked
  r1.py mem <engine> <tag>        RSS once settled (VmRSS stops moving), VmHWM
  r1.py index <engine>            CREATE VECTOR INDEX, time to OPERATIONAL, peak RSS
  r1.py writes <engine> <n0> <n1> base[n0:n1] by single-vector writes
  r1.py delete <engine> <n> <pct> delete pct% of the first n (cumulative; same seed both engines)
  r1.py reads <engine> <tag>      recall / evals / p50 / p99, ef 10 40 100, 1 and 8 clients
engine = main | ours.
"""
import json, multiprocessing as mp, os, subprocess, sys, time
import numpy as np
import redis

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "r1")
DATA = os.path.join(HOME, "data", "sift")
PORT = {"main": 26501, "ours": 26502}
SO = {e: os.path.join(HOME, e, "target", "release", "libfalkordb.so") for e in PORT}
G, NQ, D = "r1", 1000, 128
OURS_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_DUP": "3", "FALKORDB_VECTOR_GHOST": "1",
    "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_MERGE": "1",
    "FALKORDB_VECTOR_MERGE_K": "1000", "FALKORDB_VECTOR_MERGE_TOMB_PERMILLE": "1000",
}


def rec(engine, **row):
    row = dict(engine=engine, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, f"{engine}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def fvecs(path, n=None):
    a = np.fromfile(path, dtype=np.int32)
    d = a[0]
    a = a.reshape(-1, d + 1)[:, 1:].view(np.float32)
    return np.ascontiguousarray(a[:n] if n else a)


def base():
    return np.load(os.path.join(OUT, "base.npy"), mmap_mode="r")


def queries():
    return np.load(os.path.join(OUT, "query.npy"))


def conn(engine):
    return redis.Redis(port=PORT[engine], decode_responses=True, socket_timeout=None)


def pid(engine):
    return int(open(os.path.join(OUT, f"{engine}.pid")).read())


def status(p):
    s = {}
    for line in open(f"/proc/{p}/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            s[k] = int(v.split()[0]) * 1024
    return s


def q(c, s, ro=False):
    return c.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", G, s)


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def settle(p, window=20, step=2, tol=1 << 20, cap=300):
    """RSS once its range over the last `window` seconds is under `tol` (or after `cap` s)."""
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
    np.save(os.path.join(OUT, "base.npy"), fvecs(os.path.join(DATA, "sift_base.fvecs")))
    np.save(os.path.join(OUT, "query.npy"), fvecs(os.path.join(DATA, "sift_query.fvecs"), NQ))
    print(base().shape, queries().shape)


def cmd_start(engine):
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("FALKORDB_"):
            env.pop(k)
    if engine == "ours":
        env.update(OURS_ENV)
    err = open(os.path.join(OUT, f"{engine}.err"), "w")
    args = ["redis-server", "--port", str(PORT[engine]), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, f"{engine}.log"),
            "--loadmodule", SO[engine], "THREAD_COUNT", "16"]
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    open(os.path.join(OUT, f"{engine}.pid"), "w").write(str(p.pid))
    c = conn(engine)
    for _ in range(200):
        try:
            c.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(os.path.join(OUT, f"{engine}.log")).read()
    rec(engine, phase="start", pid=p.pid, args=" ".join(args[1:]),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
        redis=c.info("server")["redis_version"], **status(p.pid))


def cmd_load(engine, n):
    c, B, t = conn(engine), base(), time.time()
    for s in range(0, n, 1000):
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, n)))
        q(c, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")
    secs = time.time() - t
    ids = [0, 1, 777, n // 2, n - 1]
    got = q(c, f"MATCH (n) WHERE id(n) IN {ids} RETURN id(n), n.i ORDER BY id(n)", ro=True)[1]
    assert [tuple(r) for r in got] == [(i, i) for i in ids], got
    cnt = q(c, "MATCH (n:V) RETURN count(n)", ro=True)[1][0][0]
    rec(engine, phase="load", n=n, count=cnt, secs=round(secs, 1))


def cmd_stop(engine):
    p = pid(engine)
    try:
        conn(engine).shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    for _ in range(100):
        if not os.path.exists(f"/proc/{p}"):
            break
        time.sleep(0.1)
    rec(engine, phase="stop", pid=p, gone=not os.path.exists(f"/proc/{p}"))


def cmd_mem(engine, tag):
    # The plan cache (CACHE_SIZE 25 per graph) keeps the last load queries' plans, each holding
    # 1,000 literal vectors: evict them with distinct trivial queries before measuring.
    c = conn(engine)
    for j in range(100):
        q(c, f"RETURN {j} AS x{j}", ro=True)
    rss, waited, ok = settle(pid(engine))
    rec(engine, phase="mem", tag=tag, rss=rss, rss_mib=round(rss / 2**20, 1), waited_s=waited,
        settled=ok, **{k: v for k, v in status(pid(engine)).items() if k == "VmHWM"})


def cmd_index(engine, m=32):
    c, p = conn(engine), pid(engine)
    open(f"/proc/{p}/clear_refs", "w").write("5")  # reset VmHWM: the peak below is the build's
    before = status(p)["VmRSS"]
    t = time.time()
    q(c, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         f"similarityFunction: 'euclidean', M: {m}, efConstruction: 200, efRuntime: 1}}")
    t_ret = time.time() - t
    while "OPERATIONAL" not in str(q(c, "CALL db.indexes()", ro=True)[1]):
        time.sleep(1)
    secs = time.time() - t
    rec(engine, phase="index", m=m, secs=round(secs, 1), query_returned_s=round(t_ret, 1),
        rss_before=before, hwm=status(p)["VmHWM"], rss_after=status(p)["VmRSS"],
        indexes=str(q(c, "CALL db.indexes()", ro=True)[1])[:400])


def cmd_writes(engine, n0, n1):
    c, B, lat = conn(engine), base(), []
    if engine == "ours":
        c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
    for j in range(n0, n1):
        s = f"CREATE (:V {{i: {j}, e: vecf32({vec(B[j])})}})"
        t = time.perf_counter()
        q(c, s)
        lat.append(time.perf_counter() - t)
    lat = np.array(lat) * 1000
    got = q(c, f"MATCH (n) WHERE id(n) IN [{n0}, {n1 - 1}] RETURN id(n), n.i ORDER BY id(n)", ro=True)[1]
    assert [tuple(r) for r in got] == [(n0, n0), (n1 - 1, n1 - 1)], got
    extra = {}
    if engine == "ours":
        st = vstats(c)
        extra = {k: st[k] for k in ("freezes",) if k in st}
    rec(engine, phase="writes", n0=n0, n1=n1, p50_ms=round(float(np.percentile(lat, 50)), 3),
        p99_ms=round(float(np.percentile(lat, 99)), 3), max_ms=round(float(lat.max()), 3), **extra)


def dead_ids(n, pct):
    return np.random.RandomState(4030).permutation(n)[: n * pct // 100]


def cmd_delete(engine, n, pct):
    c = conn(engine)
    f = os.path.join(OUT, f"{engine}.dead")
    have = json.load(open(f))["k"] if os.path.exists(f) else 0
    ids = dead_ids(n, pct)
    new = [int(x) for x in ids[have:]]
    t = time.time()
    for s in range(0, len(new), 1000):
        q(c, f"MATCH (n) WHERE id(n) IN {new[s:s + 1000]} DELETE n")
    json.dump({"n": n, "k": len(ids)}, open(f, "w"))
    cnt = q(c, "MATCH (n:V) RETURN count(n)", ro=True)[1][0][0]
    rec(engine, phase="delete", pct=pct, deleted_total=len(ids), deleted_now=len(new),
        secs=round(time.time() - t, 1), count=cnt)


def truth(live):
    """Exact top-10 (L2) of each query over the live base vectors, chunked."""
    B, Q = base(), queries()
    best_d = np.full((NQ, 10), np.inf, dtype=np.float32)
    best_i = np.zeros((NQ, 10), dtype=np.int64)
    qn = (Q ** 2).sum(1)[:, None]
    for s in range(0, len(live), 100_000):
        idx = live[s:s + 100_000]
        X = np.asarray(B[idx], dtype=np.float32)
        d = qn - 2 * Q @ X.T + (X ** 2).sum(1)[None, :]
        part = np.argpartition(d, 10, axis=1)[:, :10]
        cd = np.take_along_axis(d, part, 1)
        alld = np.concatenate([best_d, cd], 1)
        alli = np.concatenate([best_i, idx[part]], 1)
        o = np.argsort(alld, 1)[:, :10]
        best_d, best_i = np.take_along_axis(alld, o, 1), np.take_along_axis(alli, o, 1)
    return best_i


def knn_text(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


def run_queries(engine, texts, order, out):
    c = conn(engine)
    lat, ids = [], {}
    for qi in order:
        t = time.perf_counter()
        r = c.execute_command("GRAPH.RO_QUERY", G, texts[qi])
        lat.append(time.perf_counter() - t)
        ids[qi] = [row[0] for row in r[1][:10]]
    out.put((lat, ids))


def client(engine, texts, order, start, out):
    while time.time() < start:
        time.sleep(0.001)
    run_queries(engine, texts, order, out)


def cmd_reads(engine, tag, total):
    c, Q = conn(engine), queries()
    f = os.path.join(OUT, f"{engine}.dead")
    dead = set()
    if os.path.exists(f):
        d = json.load(open(f))
        dead = set(np.random.RandomState(4030).permutation(d["n"])[:d["k"]].tolist())
    live = np.array([i for i in range(total) if i not in dead])
    tr = truth(live)
    modes = (1, 2) if engine == "ours" else (None,)
    for ef in (10, 40, 100):
        texts = [knn_text(Q[i], ef) for i in range(NQ)]
        for mode in modes:
            if mode is not None:
                c.execute_command("GRAPH.DEBUG", "VDEAD", mode)
            for clients in (1, 8):
                if engine == "ours":
                    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
                out = mp.Queue()
                start = time.time() + 0.5
                ps = [mp.Process(target=client, args=(engine, texts,
                                                      [(i + w * 125) % NQ for i in range(NQ)], start, out))
                      for w in range(clients)]
                for p_ in ps:
                    p_.start()
                res = [out.get() for _ in ps]
                for p_ in ps:
                    p_.join()
                wall = time.time() - start
                lat = np.array([x for r in res for x in r[0]]) * 1000
                ids = res[0][1]
                hit = sum(len(set(ids[qi]) & set(tr[qi].tolist())) for qi in range(NQ))
                row = dict(phase="reads", tag=tag, live=len(live), ef=ef, mode=mode, clients=clients,
                           n=len(lat), recall=round(hit / (NQ * 10), 4),
                           p50_ms=round(float(np.percentile(lat, 50)), 3),
                           p99_ms=round(float(np.percentile(lat, 99)), 3),
                           max_ms=round(float(lat.max()), 2), qps=round(len(lat) / wall))
                if engine == "ours":
                    st = vstats(c)
                    row["evals"] = round(st["q_dist_evals"] / max(1, st["q_count"]), 1)
                    row["graphs"] = round(st["q_graphs"] / max(1, st["q_count"]), 2)
                rec(engine, **row)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"prep": lambda: cmd_prep(),
     "start": lambda: cmd_start(a[1]),
     "load": lambda: cmd_load(a[1], int(a[2])),
     "mem": lambda: cmd_mem(a[1], a[2]),
     "stop": lambda: cmd_stop(a[1]),
     "index": lambda: cmd_index(a[1], int(a[2]) if len(a) > 2 else 32),
     "writes": lambda: cmd_writes(a[1], int(a[2]), int(a[3])),
     "delete": lambda: cmd_delete(a[1], int(a[2]), int(a[3])),
     "reads": lambda: cmd_reads(a[1], a[2], int(a[3])),
     }[a[0]]()
