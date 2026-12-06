"""VA (#4030): each vector in one allocation, A/B on the ARM VM at 200k (P1's scale). One client, sequential.
Builds: today (add693e1a), "before" (60b3a2cc1), "change 1", "change 1+2" (~/<srv>/target/release).
  va.py truth                                 brute-force top 10 of the 10k SIFT queries over the first 200k
  va.py start <srv>                           srv = today | before | change1 | change12 (env VA_THP=1: THP on)
  va.py load <srv>                            200k nodes (:V {i, e}) by UNWINDs of 1,000, untimed
  va.py index <srv>                           CREATE VECTOR INDEX (L2, M 32, efC 200, efRuntime 1), wait until usable
  va.py mem <srv> <tag>                       used_memory, RSS, node count
  va.py lat <srv> <ef> <nq> <tag> [q0]        per-query latency, recall@10, server CPU per query, VSTATS
  va.py loop <srv> <ef> <nq>                  the same queries, a warm pass
  va.py setget <srv> <n> <tag>                n single-node int SETs on random nodes, then n reads by id
  va.py stop <srv>
Rows appended to ~/va/out/va.jsonl. Ours: MW's settings + P1_STAMPS=1 P1_EARLY=2, 4 merge threads."""
import json, os, subprocess, sys, time
import numpy as np
import redis

HOME = os.path.expanduser("~")
VA = os.path.join(HOME, "va")
OUT = os.path.join(VA, "out")
N, D = 200_000, 128
PORT = {"today": 26801, "before": 26802, "change1": 26803, "change12": 26804}
LABEL = {"today": "today's", "before": "before", "change1": "change 1", "change12": "change 1+2"}
OURS_ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "2", "FALKORDB_VECTOR_MERGE_THREADS": "4",
}
TICK = os.sysconf("SC_CLK_TCK")


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), load=os.getloadavg()[0], **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, os.environ.get("VA_JSONL", "va.jsonl")), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def base():
    return np.fromfile(os.path.join(VA, "base200k.bin"), dtype=np.float32).reshape(N, D)


def queries():
    return np.load(os.path.join(VA, "query.npy"))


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


def proc_mem(p):
    out = {}
    for line in open(f"/proc/{p}/status"):
        k = line.split(":")[0]
        if k in ("VmRSS", "VmHWM"):
            out[k] = int(line.split()[1]) * 1024
    try:
        for line in open(f"/proc/{p}/smaps_rollup"):
            if line.startswith("AnonHugePages"):
                out["AnonHugePages"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return out


def cmd_truth():
    B = base()
    Q = queries()
    bn = (B * B).sum(1)
    out = np.empty((len(Q), 10), dtype=np.int32)
    for s in range(0, len(Q), 500):
        q = Q[s:s + 500]
        d = bn[None, :] - 2 * q @ B.T
        idx = np.argpartition(d, 10, axis=1)[:, :10]
        dd = np.take_along_axis(d, idx, 1)
        out[s:s + 500] = np.take_along_axis(idx, np.argsort(dd, 1), 1)
    np.save(os.path.join(VA, "gt200k.npy"), out)
    print(out[:2])


def cmd_start(srv):
    os.makedirs(OUT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    if srv != "today":
        env.update(OURS_ENV)
    log = os.path.join(OUT, f"{srv}.log")
    so = os.path.join(HOME, srv, "target", "release", "libfalkordb.so")
    args = ["redis-server", "--port", str(PORT[srv]), "--save", "", "--appendonly", "no", "--logfile", log]
    if os.environ.get("VA_THP") == "1":
        args += ["--disable-thp", "no"]
    args += ["--loadmodule", so, "THREAD_COUNT", "16"]
    if srv == "today":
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
    rec(what="start", srv=srv, build=LABEL[srv], pid=p.pid, args=" ".join(args[1:]),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
        redis=c.info("server")["redis_version"], allocator=c.info("memory")["mem_allocator"],
        thp=open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip())


def cmd_mem(srv, tag):
    c = conn(srv)
    m = c.info("memory")
    n = c.execute_command("GRAPH.RO_QUERY", "g", "MATCH (n:V) RETURN count(n)")[1][0][0] if c.exists("g") else 0
    rec(what="mem", srv=srv, build=LABEL[srv], tag=tag, nodes=n, used_memory=m["used_memory"],
        used_memory_rss=m["used_memory_rss"], allocator_allocated=m.get("allocator_allocated"),
        allocator_active=m.get("allocator_active"), allocator_resident=m.get("allocator_resident"),
        frag=m.get("mem_fragmentation_ratio"), **proc_mem(pid(srv)))


def cmd_load(srv):
    cmd_mem(srv, "empty")
    c, B = conn(srv), base()
    texts = []
    for s in range(0, N, 1000):
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, s + 1000))
        texts.append(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")
    t = time.time()
    for text in texts:
        c.execute_command("GRAPH.QUERY", "g", text)
    ids = [0, 1, 777, N // 2, N - 1]
    got = c.execute_command("GRAPH.RO_QUERY", "g", f"MATCH (n) WHERE id(n) IN {ids} RETURN id(n), n.i ORDER BY id(n)")[1]
    assert [tuple(r) for r in got] == [(i, i) for i in ids], got
    rec(what="load", srv=srv, build=LABEL[srv], secs=round(time.time() - t, 1))
    time.sleep(3)
    cmd_mem(srv, "loaded")


def cmd_index(srv):
    c = conn(srv)
    Q = queries()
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
        time.sleep(0.5)
    secs = round(time.time() - t, 1)
    if srv != "today":  # wait for one graph
        for _ in range(600):
            st = vstats(c)
            c.execute_command("GRAPH.RO_QUERY", "g", knn(Q[1], 10))
            st2 = vstats(c)
            if st2["q_graphs"] - st["q_graphs"] == 1:
                break
            time.sleep(1)
    rec(what="index", srv=srv, build=LABEL[srv], secs=secs, vstats=vstats(c))
    time.sleep(5)
    cmd_mem(srv, "indexed")


def run(srv, ef, nq, q0=0):
    c = conn(srv)
    Q = queries()
    T = np.load(os.path.join(VA, "gt200k.npy"))
    texts = [knn(Q[(q0 + i) % len(Q)], ef) for i in range(nq)]
    p = pid(srv)
    st0, c0 = vstats(c), cpu_s(c)
    lat, hit = [], 0
    for i, t in enumerate(texts):
        s = time.perf_counter()
        res = c.execute_command("GRAPH.RO_QUERY", "g", t)
        lat.append(time.perf_counter() - s)
        ids = [row[0] for row in res[1][:10]]
        hit += len(set(ids) & set(T[(q0 + i) % len(Q)].tolist()))
    c1, st1 = cpu_s(c), vstats(c)
    a = np.array(lat) * 1000
    row = dict(srv=srv, build=LABEL[srv], ef=ef, nq=nq, q0=q0, recall=round(hit / (nq * 10), 4),
               p50_ms=round(float(np.percentile(a, 50)), 4), p99_ms=round(float(np.percentile(a, 99)), 4),
               mean_ms=round(float(a.mean()), 4), server_cpu_us=round((c1 - c0) / nq * 1e6, 1))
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


def cmd_setget(srv, n, tag):
    c = conn(srv)
    rng = np.random.default_rng(7)
    ids = rng.integers(0, N, size=n)
    vals = rng.integers(0, 1 << 30, size=n)
    out = {}
    for kind in ("set", "get"):
        lat = []
        c0 = cpu_s(c)
        for i in range(n):
            if kind == "set":
                q = f"CYPHER id={int(ids[i])} v={int(vals[i])} MATCH (n) WHERE id(n) = $id SET n.x = $v"
                cmd = "GRAPH.QUERY"
            else:
                q = f"CYPHER id={int(ids[i])} MATCH (n) WHERE id(n) = $id RETURN n.x, n.i"
                cmd = "GRAPH.RO_QUERY"
            s = time.perf_counter()
            r = c.execute_command(cmd, "g", q)
            lat.append(time.perf_counter() - s)
            if kind == "get":
                assert r[1][0][1] == int(ids[i]), r
        a = np.array(lat) * 1000
        out[kind] = dict(p50_ms=round(float(np.percentile(a, 50)), 4), p99_ms=round(float(np.percentile(a, 99)), 4),
                         mean_ms=round(float(a.mean()), 4), server_cpu_us=round((cpu_s(c) - c0) / n * 1e6, 1))
    rec(what="setget", srv=srv, build=LABEL[srv], tag=tag, n=n, **out)


def cmd_stop(srv):
    try:
        conn(srv).shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    rec(what="stop", srv=srv)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "truth":
        cmd_truth()
    elif a[0] == "start":
        cmd_start(a[1])
    elif a[0] == "load":
        cmd_load(a[1])
    elif a[0] == "index":
        cmd_index(a[1])
    elif a[0] == "mem":
        cmd_mem(a[1], a[2])
    elif a[0] == "lat":
        rec(what="lat", tag=a[4], **run(a[1], int(a[2]), int(a[3]), int(a[5]) if len(a) > 5 else 0))
    elif a[0] == "loop":
        rec(what="warm", **run(a[1], int(a[2]), int(a[3])))
    elif a[0] == "setget":
        cmd_setget(a[1], int(a[2]), a[3])
    elif a[0] == "stop":
        cmd_stop(a[1])
