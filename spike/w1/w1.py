"""W1 driver (spike, never merged). usage: w1.py <native|rs0|rs4> <cells|d784|cross> [port]"""
import json, multiprocessing as mp, os, random, statistics, struct, subprocess, sys, tempfile, time
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = os.environ.get("MODPATH") or os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(ROOT, ".handover", "data")
G = "g"


def read_f32(name, d, count, skip=0):
    with open(os.path.join(DATA, name), "rb") as f:
        f.seek(skip * d * 4)
        flat = struct.unpack(f"<{count * d}f", f.read(count * d * 4))
    return [flat[i * d:(i + 1) * d] for i in range(count)]


def vec(v):
    return "[" + ",".join(repr(x) for x in v) + "]"


def start(cfg, port):
    env = dict(os.environ)
    env.pop("FALKORDB_NATIVE_VECTOR", None)
    args = ["THREAD_COUNT", "8"]
    if cfg == "native":
        env["FALKORDB_NATIVE_VECTOR"] = "1"
    else:
        args += ["INDEX_WORKER_THREADS", cfg[2:]]
    log = os.path.join(tempfile.gettempdir(), f"w1-{port}.log")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--logfile", log,
                             "--loadmodule", MOD] + args, env=env, stdout=subprocess.DEVNULL)
    c = redis.Redis(port=port, decode_responses=True)
    for _ in range(200):
        try:
            c.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    return proc, c


def q(c, s, ro=False):
    return c.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", G, s)


def vstats(c):
    f = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(f[::2], f[1::2]))


def prefill(c, cfg, base, d, n):
    c.execute_command("GRAPH.DELETE", G) if G in c.execute_command("GRAPH.LIST") else None
    for s in range(0, n, 250):
        rows = ",".join(vec(base[j]) for j in range(s, min(s + 250, n)))
        q(c, f"UNWIND [{rows}] AS r CREATE (:V {{e: vecf32(r)}})")
    t = time.time()
    q(c, f"CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {{dimension: {d}, similarityFunction: 'euclidean', M: 32, efConstruction: 200}}")
    ddl = time.time() - t
    if cfg != "native":
        for _ in range(3000):
            r = q(c, "CALL db.indexes() YIELD status RETURN status")
            if all(x[0] == "OPERATIONAL" for x in r[1]):
                break
            time.sleep(0.05)
        ddl = time.time() - t
    return ddl


def reader(port, qs, stop, out):
    c = redis.Redis(port=port, decode_responses=True)
    lat = []
    rnd = random.Random(os.getpid())
    while not stop.is_set():
        qv = qs[rnd.randrange(len(qs))]
        t = time.time()
        c.execute_command("GRAPH.RO_QUERY", G, f"CALL db.idx.vector.queryNodes('V','e',10,vecf32({vec(qv)})) YIELD node, score RETURN score")
        lat.append((t, time.time() - t))
    out.send(lat)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def run_cell(c, port, cfg, base, d, wvecs, qs, n, per, nq, readers):
    ddl = prefill(c, cfg, base, d, n)
    if cfg == "native":
        c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
        c.execute_command("GRAPH.DEBUG", "MVCC_STATS", "RESET")
    procs, pipes, stop = [], [], mp.Event()
    for _ in range(readers):
        a, b = mp.Pipe()
        p = mp.Process(target=reader, args=(port, qs, stop, b)); p.start()
        procs.append(p); pipes.append(a)
    if readers:
        time.sleep(1.0)
    lats, t0 = [], time.time()
    for i in range(nq):
        rows = ",".join(vec(wvecs[i * per + j]) for j in range(per))
        s = f"CYPHER vecs=[{rows}] UNWIND $vecs AS v CREATE (:V {{e: vecf32(v)}})"
        t = time.time()
        q(c, s)
        lats.append(time.time() - t)
    t1 = time.time()
    stop.set()
    rl = []
    for a in pipes:
        rl += a.recv()
    for p in procs:
        p.join()
    rl = [l for (t, l) in rl if t0 <= t <= t1]
    res = {"cfg": cfg, "d": d, "start": n, "end": n + per * nq, "per": per, "nq": nq, "readers": readers,
           "ddl_s": round(ddl, 2), "w_p50_ms": round(statistics.median(lats) * 1e3, 2),
           "w_p99_ms": round(pct(lats, .99) * 1e3, 2) if nq >= 100 else None,
           "w_max_ms": round(max(lats) * 1e3, 2), "w_mean_ms": round(statistics.mean(lats) * 1e3, 2),
           "r_n": len(rl)}
    if rl:
        res["r_p50_ms"] = round(statistics.median(rl) * 1e3, 2)
        res["r_p99_ms"] = round(pct(rl, .99) * 1e3, 2) if len(rl) >= 100 else None
        res["r_max_ms"] = round(max(rl) * 1e3, 2)
    if cfg == "native":
        res["vstats"] = vstats(c)
        f = c.execute_command("GRAPH.DEBUG", "MVCC_STATS")
        m = dict(zip(f[::2], f[1::2]))
        res["mvcc"] = {k: m[k] for k in m if k in ("concurrent_writer", "concurrent_publish", "locked_escalation", "stale_rerun", "concurrent_publish_refused")}
    print(json.dumps(res), flush=True)
    return res


def cross(c, base, d, wvecs, qs):
    """single-vector writes around each power of two; returns latency of each."""
    prefill(c, "native", base, d, 2000)
    size, k, out = 2000, 0, []
    for B in (2048, 4096, 8192, 16384):
        # bulk up to B-6 with 100-vector writes, then 1-vector writes across B
        while size + 100 <= B - 6:
            rows = ",".join(vec(wvecs[k + j]) for j in range(100)); k += 100; size += 100
            q(c, f"CYPHER vecs=[{rows}] UNWIND $vecs AS v CREATE (:V {{e: vecf32(v)}})")
        while size < B - 6:
            q(c, f"CREATE (:V {{e: vecf32({vec(wvecs[k])})}})"); k += 1; size += 1
        for _ in range(14):
            before = vstats(c)
            t = time.time()
            q(c, f"CREATE (:V {{e: vecf32({vec(wvecs[k])})}})"); k += 1; size += 1
            lat = time.time() - t
            after = vstats(c)
            out.append({"size_after": size, "ms": round(lat * 1e3, 2),
                        "medoid_ms": round((after["ns_medoid"] - before["ns_medoid"]) / 1e6, 2)})
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    cfg, what = sys.argv[1], sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 27411
    proc, c = start(cfg, port)
    try:
        if what == "d784":
            base = read_f32("fm784_60000_base.bin", 784, 20000); qs = base[15000:15100]
            for readers in (0, 4):
                run_cell(c, port, cfg, base, 784, base[8000:12000], qs, 4000, 10, 100, readers)
        else:
            base = read_f32("sift128_200000_base.bin", 128, 17000)
            wv = read_f32("sift128_200000_base.bin", 128, 20000, skip=100000)
            qs = read_f32("sift128_200000_base.bin", 128, 200, skip=150000)
            if what == "cross":
                cross(c, base, 128, wv, qs)
            else:
                sizes = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1000, 4000, 16000]
                for n in sizes:
                    for per, nq in ((1, 300), (10, 100), (100, 30)):
                        for readers in (0, 4):
                            run_cell(c, port, cfg, base, 128, wv, qs, n, per, nq, readers)
    finally:
        proc.terminate()
