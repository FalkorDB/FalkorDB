"""C1 (#4030): CREATE VECTOR INDEX on #4133's path, Mac driver (100k-200k SIFT).

  c1.py run <port> <n> <tag> <mode> [mode ...]

One server per call (started here, stopped at the end). Loads <n> SIFT base vectors into graph
'c1' as (:V {i, e}) and 1,000 (:Q {i}) into graph 'c1b', then for each mode:
  sync      GRAPH.DEBUG VBUILD SYNC 1 (the old path: main built inside the CREATE write)
  async1    the build on the builder pool, 1 thread (one node at a time, as the sync build)
  async4    the build on the builder pool, 4 threads (the merge's batched rounds)
  async1b   the build on the builder pool, 1 thread, batched rounds
CREATE VECTOR INDEX with probes running, wait until the build has published, check, read, DROP.
Probes, each every 0.2 s on its own connection: a write (CREATE (:P)) and a point read on 'c1',
a PING, a read on 'c1b', and a KNN on 'c1' (must answer "under construction" until the publish,
never partial results). In async modes a mutator writes vectors during the build: creates,
updates of existing nodes, deletes; afterwards each is checked through KNN. Recall@10 at
ef 10/40/100 (k = ef, efRuntime 1, first 10 scored, as B0) against brute force over the live set.
Rows go to spike/c1/out/<tag>.jsonl, the server's stderr to spike/c1/out/<tag>.err.
"""
import json, os, subprocess, sys, threading, time
import numpy as np
import redis

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "out")
DATA = os.path.join(ROOT, ".handover", "data", "sift128_200000_")
SO = os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
D = 128
G, G2 = "c1", "c1b"
ENV = {
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
    "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_GUARD": "2",
}
CREATE = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
          "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
PERIOD = 0.2
PROBE_ID = 12345
TAG = None


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, f"{TAG}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def conn(port):
    return redis.Redis(port=port, decode_responses=True, socket_timeout=None, protocol=2)


def q(c, g, s, ro=False):
    return c.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", g, s)


def vec(v):
    return "[" + ",".join(f"{x:.3f}" for x in v) + "]"


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def rss_kb(pid):
    try:
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip())
    except (subprocess.CalledProcessError, ValueError):
        return 0


def load_f32(path, n):
    return np.fromfile(path, dtype="<f4", count=n * D).reshape(n, D)


def knn_text(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN id(node), score")


class Probes:
    """Each probe on its own thread and connection: (start time, seconds, ok)."""

    def __init__(self, port, truth_fn):
        self.port, self.stop, self.data = port, False, {}
        self.truth_fn = truth_fn
        self.threads = []

    def loop(self, name, fn):
        c = conn(self.port)
        out = self.data.setdefault(name, [])
        while not self.stop:
            t0 = time.time()
            try:
                res = fn(c)
            except redis.ResponseError as e:
                res = ("err", str(e))
            out.append((t0, time.time() - t0, res))
            time.sleep(max(0.0, PERIOD - (time.time() - t0)))

    def start(self, qv):
        fns = {
            "write": lambda c: (q(c, G, "CREATE (:P {t: 1})"), None)[1],
            "read": lambda c: (q(c, G, f"MATCH (n:V) WHERE id(n) = {PROBE_ID} RETURN n.i", ro=True), None)[1],
            "ping": lambda c: (c.ping(), None)[1],
            "read2": lambda c: (q(c, G2, "MATCH (n:Q) WHERE n.i = 7 RETURN n.i", ro=True), None)[1],
            "knn": lambda c: ("rows", [r[0] for r in q(c, G, knn_text(qv, 10), ro=True)[1]]),
        }
        for name, fn in fns.items():
            th = threading.Thread(target=self.loop, args=(name, fn), daemon=True)
            th.start()
            self.threads.append(th)

    def finish(self):
        self.stop = True
        for th in self.threads:
            th.join(5)


class State:
    """The live V nodes: id -> vector (what the graph should hold)."""

    def __init__(self, base):
        self.v = {i: base[i] for i in range(len(base))}

    def arrays(self):
        ids = np.fromiter(self.v.keys(), dtype=np.int64)
        return ids, np.stack([self.v[i] for i in ids])


def truth(state, Q, k=10):
    ids, X = state.arrays()
    xx = (X.astype(np.float64) ** 2).sum(1)
    out = []
    for s in range(0, len(Q), 100):
        qq = Q[s:s + 100].astype(np.float64)
        d = xx[None, :] - 2 * qq @ X.T.astype(np.float64)
        top = np.argpartition(d, k, axis=1)[:, :k]
        out.extend([set(ids[t].tolist()) for t in top])
    return out


class Mutator(threading.Thread):
    """Vector writes during the build: create (base vector + noise), update an existing node's
    vector, delete an existing node; one op per PERIOD/2, in turn."""

    def __init__(self, port, state, base, rng):
        super().__init__(daemon=True)
        self.c, self.state, self.base, self.rng = conn(port), state, base, rng
        self.stop, self.ops, self.lat = False, [], []

    def run(self):
        k = 0
        pool = [i for i in self.state.v if i != PROBE_ID]
        self.rng.shuffle(pool)
        while not self.stop:
            t0 = time.time()
            kind = ("create", "update", "delete")[k % 3]
            if kind == "create":
                v = (self.base[self.rng.integers(len(self.base))] +
                     self.rng.uniform(-3, 3, D)).astype(np.float32)
                r = q(self.c, G, f"CREATE (n:V {{i: -1, e: vecf32({vec(v)})}}) RETURN id(n)")
                nid = r[1][0][0]
                self.state.v[nid] = np.array([float(f"{x:.3f}") for x in v], dtype=np.float32)
                self.ops.append(("create", nid, None))
            elif kind == "update":
                nid = pool.pop()
                old = self.state.v[nid]
                v = (self.base[self.rng.integers(len(self.base))] +
                     self.rng.uniform(-3, 3, D)).astype(np.float32)
                text = f"MATCH (n:V) WHERE id(n) = {nid} SET n.e = vecf32({vec(v)})"
                res = q(self.c, G, text)
                self.state.v[nid] = np.array([float(f"{x:.3f}") for x in v], dtype=np.float32)
                self.ops.append(("update", nid, old))
                if not any("Properties set: 1" in str(x) for x in res[-1]):
                    print("UPDATE_STATS", nid, res[-1], flush=True)
                if os.environ.get("C1_READBACK") == "1":
                    d = q(self.c, G, f"MATCH (n) WHERE id(n) = {nid} RETURN vec.euclideanDistance("
                                     f"n.e, vecf32({vec(self.state.v[nid])})), labels(n)", ro=True)[1]
                    if not d or float(d[0][0]) > 1e-3:
                        print("READBACK", nid, d, res[-1], text[:200], flush=True)
            else:
                nid = pool.pop()
                old = self.state.v.pop(nid)
                q(self.c, G, f"MATCH (n:V) WHERE id(n) = {nid} DELETE n")
                self.ops.append(("delete", nid, old))
            self.lat.append(time.time() - t0)
            k += 1
            time.sleep(max(0.0, PERIOD / 2 - (time.time() - t0)))


def check_ops(c, state, ops):
    """Each mutated node, through KNN at k 50 (L 50): a node live now (created or updated) is
    found by its own vector at distance 0; for each vector it had before (update, delete), it is
    never returned at distance 0, and a deleted node is never returned at all."""
    bad, n = [], {"create": 0, "update": 0, "delete": 0}
    olds = {}
    for kind, nid, old in ops:
        n[kind] += 1
        olds.setdefault(nid, [])
        if old is not None:
            olds[nid].append(old)
    for nid, old_list in olds.items():
        if nid in state.v:
            rows = q(c, G, knn_text(state.v[nid], 50), ro=True)[1]
            hit = [r for r in rows if r[0] == nid]
            if not hit or float(hit[0][1]) > 1e-3:
                bad.append(("live_not_found", nid))
        for old in old_list:
            rows = q(c, G, knn_text(old, 50), ro=True)[1]
            for r in rows:
                if r[0] == nid and (nid not in state.v or float(r[1]) < 1e-3):
                    now = q(c, G, f"MATCH (n) WHERE id(n) = {nid} RETURN labels(n), "
                                  f"vec.euclideanDistance(n.e, vecf32({vec(old)})), n.i", ro=True)[1]
                    hist = [k for k, x, _ in ops if x == nid]
                    bad.append(("stale_returned", nid, r[1], hist, now, nid in state.v))
    return n, bad


def summarize(xs):
    if not xs:
        return None
    a = np.array(xs) * 1000
    return dict(n=len(a), p50_ms=round(float(np.median(a)), 2), max_ms=round(float(a.max()), 1))


def run_mode(port, pid, mode, state, base, Q):
    c = conn(port)
    c.execute_command("GRAPH.DEBUG", "VBUILD", "SYNC", "1" if mode in ("sync", "post") else "0")
    c.execute_command("GRAPH.DEBUG", "VBUILD", "BATCHED", "1" if mode == "async1b" else "0")
    c.execute_command("GRAPH.DEBUG", "VBUILD", "DELAY", os.environ.get("C1_DELAY", "0"))
    threads = 4 if mode == "async4" else 1
    c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(threads))
    st0 = vstats(c)
    T_probe = truth(state, Q[:1])[0]
    probes = Probes(port, None)
    probes.start(Q[0])
    mut = None
    if mode != "sync":  # "post": the control, the same writes after a synchronous build
        mut = Mutator(port, state, base, np.random.default_rng(len(state.v)))
    rss, rss_stop = [], [False]

    def sampler():
        while not rss_stop[0]:
            rss.append(rss_kb(pid))
            time.sleep(0.5)

    sth = threading.Thread(target=sampler, daemon=True)
    sth.start()
    time.sleep(2)
    rss_before = rss_kb(pid)
    t = time.time()
    q(c, G, CREATE)
    t_ret = time.time() - t
    if mut:
        mut.start()
    if mode == "post":
        time.sleep(float(os.environ.get("C1_DELAY", "0")) / 1000)
    # Until the build has published (b_published moves) or, sync, at once.
    while mode not in ("sync", "post"):
        st = vstats(c)
        if st["b_published"] > st0["b_published"] or time.time() - t > 1800:
            break
        time.sleep(0.1)
    t_pub = time.time() - t
    if mut:
        mut.stop = True
        mut.join(5)
    time.sleep(1.5)
    probes.finish()
    rss_stop[0] = True
    sth.join(2)
    st1 = vstats(c)
    win = lambda name: [x for x in probes.data[name] if t - PERIOD <= x[0] <= t + t_pub]
    row = dict(phase="index", mode=mode, threads=threads, n=len(state.v),
               secs_returned=round(t_ret, 2), secs_published=round(t_pub, 2),
               build_s=round(st1["ns_b_last"] / 1e9, 2) if mode not in ("sync", "post") else round(
                   (st1["ns_b_sync"] - st0["ns_b_sync"]) / 1e9, 2),
               build_cpu_s=round(st1["ns_b_cpu_last"] / 1e9, 2) if mode not in ("sync", "post") else None,
               publish_gil_us=round((st1["ns_b_gil"] - st0["ns_b_gil"]) / 1e3, 1),
               rss_before_mib=round(rss_before / 1024, 1),
               rss_peak_mib=round(max(rss) / 1024, 1), rss_after_mib=round(rss_kb(pid) / 1024, 1),
               rebases=st1["b_rebases"] - st0["b_rebases"],
               deferred_ddl=st1["b_deferred_ddl"] - st0["b_deferred_ddl"],
               discarded=st1["b_discarded"] - st0["b_discarded"])
    for name in ("write", "read", "ping", "read2"):
        xs = win(name)
        row[name] = summarize([x[1] for x in xs])
        row[name + "_errors"] = sum(1 for x in xs if x[2] is not None)
    # KNN: before the publish every answer is the error; any answer with rows has 10.
    # Only KNNs sent after CREATE returned: before it there is no index (0 rows).
    # Not cut at the publish: the first answer comes after it (probes run 1.5 s past it).
    knn = [x for x in probes.data["knn"] if x[0] >= t + t_ret]
    errs = [x for x in knn if x[2] and x[2][0] == "err"]
    oks = [x for x in knn if x[2] and x[2][0] == "rows"]
    row["knn"] = dict(n=len(knn), under_construction=sum("under construction" in x[2][1] for x in errs),
                      other_errors=sorted({x[2][1] for x in errs if "under construction" not in x[2][1]}),
                      answered=len(oks), answered_short=sum(len(x[2][1]) != 10 for x in oks),
                      answered_recall=round(float(np.mean([len(set(x[2][1]) & T_probe) / 10 for x in oks])), 3)
                      if oks else None,
                      last_error_s=round(max((x[0] - t for x in errs), default=-1), 2),
                      first_answer_s=round(min((x[0] - t for x in oks), default=-1), 2),
                      available_s=round(min((x[0] + x[1] - t for x in oks), default=-1), 2))
    if mut:
        n_ops, bad = check_ops(c, state, mut.ops)
        row["mutations"] = n_ops
        row["mutation_write_ms"] = summarize(mut.lat)
        row["mutation_bad"] = bad[:20]
        row["mutation_bad_n"] = len(bad)
    rec(**row)
    json.dump({k: [(a, b, None if r is None else str(r)[:80]) for a, b, r in v]
               for k, v in probes.data.items()} | {"t0": t, "t_pub": t_pub},
              open(os.path.join(OUT, f"{TAG}.{mode}.probes.json"), "w"))
    # Reads on the complete index.
    T = truth(state, Q)
    for ef in (10, 40, 100):
        lat, hit = [], 0
        for i, qv in enumerate(Q):
            t0 = time.perf_counter()
            rows = q(c, G, knn_text(qv, ef), ro=True)[1]
            lat.append(time.perf_counter() - t0)
            hit += len(set(r[0] for r in rows[:10]) & T[i])
        a = np.array(lat) * 1000
        rec(phase="reads", mode=mode, ef=ef, recall=round(hit / (len(Q) * 10), 4),
            p50_ms=round(float(np.median(a)), 3), p99_ms=round(float(np.percentile(a, 99)), 3))
    q(c, G, "DROP VECTOR INDEX FOR (n:V) ON (n.e)")


def main():
    global TAG, PROBE_ID
    port, n, TAG, modes = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]
    PROBE_ID = min(PROBE_ID, n // 2)
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    env.update(ENV)
    if os.environ.get("C1_D4") == "1":
        env["FALKORDB_VECTOR_D4"] = "1"
    log = os.path.join(OUT, f"{TAG}.log")
    err = open(os.path.join(OUT, f"{TAG}.err"), "w")
    p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                          "--logfile", log, "--loadmodule", SO, "THREAD_COUNT", "8"],
                         env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL)
    try:
        c = conn(port)
        for _ in range(400):
            try:
                c.ping(); break
            except redis.ConnectionError:
                time.sleep(0.05)
        assert "Module 'graph' loaded" in open(log).read()
        base = load_f32(DATA + "base.bin", n)
        Q = load_f32(DATA + "query.bin", 1000)
        t = time.time()
        for s in range(0, n, 1000):
            rows = ",".join(f"[{j},{vec(base[j])}]" for j in range(s, min(s + 1000, n)))
            q(c, G, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")
        q(c, G2, "UNWIND range(0, 999) AS i CREATE (:Q {i: i})")
        got = q(c, G, f"MATCH (n:V) WHERE id(n) IN [0, 777, {n - 1}] RETURN id(n), n.i ORDER BY id(n)", ro=True)[1]
        assert [tuple(r) for r in got] == [(0, 0), (777, 777), (n - 1, n - 1)], got
        rec(phase="load", n=n, secs=round(time.time() - t, 1), pid=p.pid,
            env={k: v for k, v in env.items() if k.startswith("FALKORDB_")})
        state = State(base)
        for mode in modes:
            run_mode(port, p.pid, mode, state, base, Q)
    finally:
        try:
            conn(port).shutdown(nosave=True)
        except redis.ConnectionError:
            pass
        p.wait(10)


if __name__ == "__main__":
    main()
