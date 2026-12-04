"""W2 driver (spike, never merged). usage: w2.py <native|rs> <K,K,..> <ef,ef,..> [port]
K = frozen graphs after the build (F = N/K, W empty); K=0: one graph (F off)."""
import json, multiprocessing as mp, os, statistics, struct, subprocess, sys, tempfile, time
import numpy as np
import redis
from redis.retry import Retry
from redis.backoff import NoBackoff

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = os.environ.get("MODPATH") or os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(ROOT, ".handover", "data", "sift128_200000_")
D, N, G = 128, 64000, "g"
OUT = os.path.join(ROOT, "spike", "w2", "out")


def rd(name, n, d=D):
    return np.fromfile(DATA + name, dtype="<f4", count=n * d).reshape(n, d)


def vec(v):
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def start(cfg, port, f):
    env = dict(os.environ)
    env.pop("FALKORDB_NATIVE_VECTOR", None)
    env.pop("FALKORDB_VECTOR_F", None)
    args = ["THREAD_COUNT", "8"]
    if cfg == "native":
        env["FALKORDB_NATIVE_VECTOR"] = "1"
        if f:
            env["FALKORDB_VECTOR_F"] = str(f)
    else:
        args += ["INDEX_WORKER_THREADS", "0"]
    log = os.path.join(tempfile.gettempdir(), f"w2-{port}.log")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--logfile", log,
                             "--loadmodule", MOD] + args, env=env, stdout=subprocess.DEVNULL)
    c = redis.Redis(port=port, decode_responses=True, protocol=2, socket_timeout=900, retry=Retry(NoBackoff(), 0))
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


def build(c, cfg, base, ef):
    if G in c.execute_command("GRAPH.LIST"):
        c.execute_command("GRAPH.DELETE", G)
    for s in range(0, N, 500):
        rows = ",".join(vec(base[j]) for j in range(s, s + 500))
        q(c, f"UNWIND [{rows}] AS r CREATE (:V {{e: vecf32(r)}})")
    t = time.time()
    q(c, f"CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {{dimension: {D}, similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: {ef}}}")
    if cfg != "native":
        for _ in range(6000):
            r = q(c, "CALL db.indexes() YIELD status RETURN status")
            if all(x[0] == "OPERATIONAL" for x in r[1]):
                break
            time.sleep(0.05)
    return time.time() - t


def knn_q(qv):
    return f"CALL db.idx.vector.queryNodes('V','e',10,vecf32({vec(qv)})) YIELD node, score RETURN id(node)"


def reader(port, qs, off, out):
    c = redis.Redis(port=port, decode_responses=True, protocol=2, socket_timeout=900, retry=Retry(NoBackoff(), 0))
    lat, ids = [], []
    for i in range(len(qs)):
        j = (i + off) % len(qs)
        s = knn_q(qs[j])
        t = time.perf_counter()
        r = c.execute_command("GRAPH.RO_QUERY", G, s)
        lat.append(time.perf_counter() - t)
        ids.append((j, [x[0] for x in r[1]]))
    out.send((lat, ids))


def writer(port, wv, stop):
    c = redis.Redis(port=port, decode_responses=True, protocol=2, socket_timeout=900, retry=Retry(NoBackoff(), 0))
    i = 0
    while not stop.is_set():
        c.execute_command("GRAPH.QUERY", G, f"CREATE (:V {{e: vecf32({vec(wv[i % len(wv)])})}})")
        i += 1


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def cell(c, cfg, port, qs, wv, truth, clients, wr):
    c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET") if cfg == "native" else None
    stop = mp.Event()
    wp = None
    if wr:
        wp = mp.Process(target=writer, args=(port, wv, stop)); wp.start()
        time.sleep(0.5)
    ps, pipes = [], []
    for k in range(clients):
        a, b = mp.Pipe()
        p = mp.Process(target=reader, args=(port, qs, k * 250, b)); p.start()
        ps.append(p); pipes.append(a)
    lat, hits, tot = [], 0, 0
    for a in pipes:
        l, ids = a.recv()
        lat += l
        for j, got in ids:
            hits += len(set(got) & set(truth[j])); tot += 10
    for p in ps:
        p.join()
    stop.set()
    if wp:
        wp.join()
    res = {"clients": clients, "writer": wr, "n": len(lat),
           "p50_ms": round(statistics.median(lat) * 1e3, 3), "p99_ms": round(pct(lat, .99) * 1e3, 3),
           "max_ms": round(max(lat) * 1e3, 3)}
    if not wr:
        res["recall10"] = round(hits / tot, 4)
    if cfg == "native":
        v = vstats(c)
        if v["q_count"]:
            res["dist_per_q"] = round(v["q_dist_evals"] / v["q_count"], 1)
            res["graphs_per_q"] = round(v["q_graphs"] / v["q_count"], 2)
        res["freezes"] = v["freezes"]
    return res


def main():
    cfg = sys.argv[1]
    Ks = [int(x) for x in sys.argv[2].split(",")]
    efs = [int(x) for x in sys.argv[3].split(",")]
    port = int(sys.argv[4]) if len(sys.argv) > 4 else 26421
    base = rd("base.bin", 70000)
    qs = rd("query.bin", 1000)
    wv = base[N:N + 5000]
    base = base[:N]
    tf = os.path.join(OUT, "truth64k.npy")
    if os.path.exists(tf):
        truth = np.load(tf)
    else:
        d = (qs ** 2).sum(1)[:, None] - 2 * qs @ base.T + (base ** 2).sum(1)[None, :]
        truth = np.argsort(d, axis=1)[:, :10]
        np.save(tf, truth)
    for K in Ks:
        f = 0 if (K == 0 or cfg != "native") else N // K
        for ef in efs:
            proc, c = start(cfg, port, f)
            try:
                bt = build(c, cfg, base, ef)
                for wr in ((False,) if os.environ.get('K1') else (False, True)):
                    for clients in ((1,) if os.environ.get('K1') else (1, 4)):
                        r = cell(c, cfg, port, qs, wv, truth, clients, wr)
                        r.update({"cfg": cfg, "K": K, "F": f, "ef": ef, "build_s": round(bt, 1)})
                        print(json.dumps(r), flush=True)
            finally:
                proc.terminate(); proc.wait()


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
