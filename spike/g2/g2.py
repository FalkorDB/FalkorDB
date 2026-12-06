"""G2 (#4030): why our KNN reads cost more than today's engine's, on the Mac (M5). One client, sequential.
  g2.py prep                                   queries / truth npy, load texts (1M, UNWINDs of 1,000)
  g2.py start <srv>                            srv = ours | today | ours1 | today1 (the 1s: THREAD_COUNT 1)
  g2.py load <srv>                             1M nodes (:V {i, e}), untimed
  g2.py index <srv>                            CREATE VECTOR INDEX (M 32, efC 200, efRuntime 1), wait until usable
  g2.py lat <srv> <ef> <nq> <tag> [q0]         per-query latency, recall@10, server CPU and PMU counters per query
  g2.py loop <srv> <ef> <nq>                   the same queries, untimed (for profiles)
  g2.py stop <srv>
Rows appended to spike/g2/out/g2.jsonl. Settings: ours = MW's env + P1_EARLY=2, 4 merge threads."""
import ctypes, json, os, subprocess, sys, time
import numpy as np
import redis

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SCR = "/private/tmp/claude-501/s/569783219485/scratchpad"
DATA = os.path.join(SCR, "g2-data")
BASE = os.path.join(SCR, "sift1m", "sift1m_base.bin")
TEXTS = os.path.join(DATA, "load_1m.txt")
BIN = {"ours": os.path.join(SCR, "g2-bin", "ours.dylib"), "today": os.path.join(SCR, "g2-bin", "today.dylib")}
PORT = {"ours": 26701, "today": 26702, "ours1": 26703, "today1": 26704}
REDIS = "/usr/local/bin/redis-server"
N = 1_000_000
OURS_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "2", "FALKORDB_VECTOR_MERGE_THREADS": "4",
}

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


class _TB(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_tb = _TB()
ctypes.CDLL("/usr/lib/libSystem.dylib").mach_timebase_info(ctypes.byref(_tb))
TICK_NS = _tb.numer / _tb.denom  # rusage times are mach ticks


def rusage(pid):
    """proc_pid_rusage(RUSAGE_INFO_V6): user/system time (ns), instructions, cycles, P-core cycles,
    P-core user+system time, all threads of the process."""
    buf = (ctypes.c_uint64 * 128)()
    if _libproc.proc_pid_rusage(pid, 6, buf) != 0:
        return None
    f = list(buf)[2:]  # skip the 16-byte uuid
    return dict(user=f[0], sys=f[1], instr=f[29], cycles=f[30], ptime=f[36] + f[37], pinstr=f[38], pcycles=f[39],
                pageins=f[4], resident=f[6])


def decompressions():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Decompressions:"):
            return int(line.split()[-1].rstrip("."))
    return 0


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), load=os.getloadavg()[0], **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "g2.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def xvecs(path, dtype):
    a = np.fromfile(path, dtype=np.int32)
    d = a[0]
    a = a.reshape(-1, d + 1)[:, 1:]
    return np.ascontiguousarray(a.view(dtype) if dtype == np.float32 else a)


def conn(srv):
    return redis.Redis(port=PORT[srv], decode_responses=True, socket_timeout=None)


def pid(srv):
    return int(open(os.path.join(OUT, f"{srv}.pid")).read())


def knn(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


def vstats(c):
    try:
        flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
        return dict(zip(flat[::2], flat[1::2]))
    except redis.ResponseError:
        return None


def cpu_s(c):
    i = c.info("cpu")
    return i["used_cpu_user"] + i["used_cpu_sys"]


def cmd_prep():
    os.makedirs(DATA, exist_ok=True)
    np.save(os.path.join(DATA, "query.npy"), xvecs(os.path.join(DATA, "sift", "sift_query.fvecs"), np.float32))
    gt = xvecs(os.path.join(DATA, "sift", "sift_groundtruth.ivecs"), np.int32)
    np.save(os.path.join(DATA, "gt10.npy"), np.ascontiguousarray(gt[:, :10]))
    B = np.memmap(BASE, dtype=np.float32, mode="r").reshape(N, 128)
    with open(TEXTS, "w") as f:
        for s in range(0, N, 1000):
            rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, s + 1000))
            f.write(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n")
    print("texts", os.path.getsize(TEXTS))


def cmd_start(srv):
    os.makedirs(OUT, exist_ok=True)
    eng = srv.rstrip("1")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    if eng == "ours":
        env.update(OURS_ENV)
    log = os.path.join(OUT, f"{srv}.log")
    args = [REDIS, "--port", str(PORT[srv]), "--save", "", "--appendonly", "no", "--logfile", log,
            "--loadmodule", BIN[eng], "THREAD_COUNT", "1" if srv.endswith("1") else "10"]
    if eng == "today":
        args += ["INDEX_WORKER_THREADS", "4"]
    err = open(os.path.join(OUT, f"{srv}.err"), "w")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
    open(os.path.join(OUT, f"{srv}.pid"), "w").write(str(p.pid))
    c = conn(srv)
    for _ in range(400):
        try:
            c.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read(), open(log).read()[-2000:]
    rec(what="start", srv=srv, pid=p.pid, args=" ".join(args[1:]),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
        redis=c.info("server")["redis_version"],
        threads=c.execute_command("GRAPH.CONFIG", "GET", "THREAD_COUNT"))


def cmd_load(srv):
    c, t = conn(srv), time.time()
    with open(TEXTS) as f:
        for line in f:
            c.execute_command("GRAPH.QUERY", "g", line)
    n = c.execute_command("GRAPH.RO_QUERY", "g", "MATCH (n:V) RETURN count(n)")[1][0][0]
    ids = [0, 1, 777, N // 2, N - 1]
    got = c.execute_command("GRAPH.RO_QUERY", "g", f"MATCH (n) WHERE id(n) IN {ids} RETURN id(n), n.i ORDER BY id(n)")[1]
    assert [tuple(r) for r in got] == [(i, i) for i in ids], got
    rec(what="load", srv=srv, n=n, secs=round(time.time() - t, 1))


def cmd_index(srv):
    c = conn(srv)
    Q = np.load(os.path.join(DATA, "query.npy"))
    t = time.time()
    c.execute_command("GRAPH.QUERY", "g", "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
                      "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
    while True:
        st = str(c.execute_command("GRAPH.RO_QUERY", "g", "CALL db.indexes()")[1])
        if "OPERATIONAL" in st:
            try:
                r = c.execute_command("GRAPH.RO_QUERY", "g", knn(Q[0], 10))
                if len(r[1]) == 10:
                    break
            except redis.ResponseError:
                pass
        time.sleep(1)
    rec(what="index", srv=srv, secs=round(time.time() - t, 1), vstats=vstats(c))


def run(srv, ef, nq, q0=0, timed=True):
    c = conn(srv)
    Q = np.load(os.path.join(DATA, "query.npy"))
    T = np.load(os.path.join(DATA, "gt10.npy"))
    texts = [knn(Q[(q0 + i) % len(Q)], ef) for i in range(nq)]
    p = pid(srv)
    st0, c0, r0, dz0 = vstats(c), cpu_s(c), rusage(p), decompressions()
    lat, hit = [], 0
    for i, t in enumerate(texts):
        s = time.perf_counter()
        res = c.execute_command("GRAPH.RO_QUERY", "g", t)
        lat.append(time.perf_counter() - s)
        ids = [row[0] for row in res[1][:10]]
        hit += len(set(ids) & set(T[(q0 + i) % len(Q)].tolist()))
    c1, r1, st1, dz1 = cpu_s(c), rusage(p), vstats(c), decompressions()
    a = np.array(lat) * 1000
    row = dict(srv=srv, ef=ef, nq=nq, q0=q0, recall=round(hit / (nq * 10), 4),
               p50_ms=round(float(np.percentile(a, 50)), 4), p99_ms=round(float(np.percentile(a, 99)), 4),
               mean_ms=round(float(a.mean()), 4), server_cpu_us=round((c1 - c0) / nq * 1e6, 1))
    if r0 and r1:
        d = {k: r1[k] - r0[k] for k in r0}
        row.update(pageins=d["pageins"], sys_decompressions=dz1 - dz0, resident_mib=r1["resident"] >> 20)
        row.update(instr_per_q=round(d["instr"] / nq), cycles_per_q=round(d["cycles"] / nq),
                   ipc=round(d["instr"] / max(1, d["cycles"]), 3), pcore_cycle_share=round(d["pcycles"] / max(1, d["cycles"]), 3),
                   ru_cpu_us=round((d["user"] + d["sys"]) * TICK_NS / nq / 1e3, 1),
                   pcore_time_share=round(d["ptime"] / max(1, d["user"] + d["sys"]), 3))
    if st0 is not None and st1 is not None:
        n = max(1, st1["q_count"] - st0["q_count"])
        row.update(evals=round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n, 1),
                   graphs=round((st1["q_graphs"] - st0["q_graphs"]) / n, 3))
    try:
        row["vflat"] = c.execute_command("GRAPH.DEBUG", "VFLAT")
        row["vp1"] = c.execute_command("GRAPH.DEBUG", "VP1")
    except redis.ResponseError:
        pass
    return row


def cmd_lat(srv, ef, nq, tag, q0=0):
    rec(what="lat", tag=tag, **run(srv, ef, nq, q0))


def cmd_stop(srv):
    try:
        conn(srv).shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    rec(what="stop", srv=srv)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        cmd_prep()
    elif a[0] == "start":
        cmd_start(a[1])
    elif a[0] == "load":
        cmd_load(a[1])
    elif a[0] == "index":
        cmd_index(a[1])
    elif a[0] == "lat":
        cmd_lat(a[1], int(a[2]), int(a[3]), a[4], int(a[5]) if len(a) > 5 else 0)
    elif a[0] == "loop":
        rec(what="warm", **run(a[1], int(a[2]), int(a[3]), timed=False))
    elif a[0] == "stop":
        cmd_stop(a[1])
