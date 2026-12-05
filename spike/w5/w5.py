"""W5 (#4030): a cheaper W. I1's setup (spike/i1/i1.py) with W's build list set by
FALKORDB_VECTOR_W_LBUILD; main, the merge and the CREATE INDEX build keep main's (100).

Run on lab-b0-arm in ~/venv. One call per step; rows appended to ~/w5/out/rows.jsonl.
  w5.py prep N              first N SIFT base vectors (~/b0/base.npy), 1,000 queries, truth over the N,
                            batch texts (I1's: UNWINDs of 1,000)
  w5.py run CFG N TAG       timed: fresh server, index on the empty graph, N vectors, 1 merge thread,
                            wait until every merge has published; per-thread CPU, VSTATS, recall after
  w5.py hold CFG N TAG      reads before the merge: the same ingest with merges held off (VMERGE K
                            1000), recall@10 and distances per query at ef 10 / 40 / 100; then K 1,
                            one write to start the merge, wait for it, and measure again
  w5.py order N SEED        the same N vectors in a random insert order (batches_sSEED.txt; run or hold
                            with W5_BATCHES=batches_sSEED.txt), for the graph-to-graph spread
CFG: w100 / w64 / w32 = W's L_build 100 (unset: main's, max(efC/2, R)) / 64 / 32.
"""
import json, os, subprocess, sys, threading, time
import numpy as np
import redis

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "w5", "out")
SO = os.path.join(HOME, "ours-w5", "target", "release", "libfalkordb.so")
CFG = {"w100": (26711, None), "w64": (26712, "64"), "w32": (26713, "32")}
# I1's env for ours (B0's plus the guard of D2).
OURS_ENV = {"FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
            "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
            "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_GUARD": "2"}
G = "w5"
TICK = os.sysconf("SC_CLK_TCK")
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def ddir(n):
    return os.path.join(HOME, "w5", f"data_{n}")


def cmd_prep(n):
    os.makedirs(ddir(n), exist_ok=True)
    B = np.ascontiguousarray(np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")[:n])
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))[:1000]
    bn = (B.astype(np.float64) ** 2).sum(1)
    gt = []
    for s in range(0, len(Q), 100):
        q = Q[s:s + 100].astype(np.float64)
        d = bn[None, :] - 2 * q @ B.T.astype(np.float64)
        gt.append(np.argsort(d, axis=1)[:, :10])
    np.save(os.path.join(ddir(n), "query.npy"), Q)
    np.save(os.path.join(ddir(n), "gt10.npy"), np.concatenate(gt))
    with open(os.path.join(ddir(n), "batches.txt"), "w") as f:
        for s in range(0, n, 1000):
            rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, n)))
            f.write(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n")
    print("prep", n, B.shape, Q.shape, float(B[0, :4].sum()))


def cmd_order(n, seed):
    """The same N vectors (same ids i) in another insert order, for graph-to-graph spread."""
    B = np.ascontiguousarray(np.load(os.path.join(HOME, "b0", "base.npy"), mmap_mode="r")[:n])
    perm = np.random.default_rng(seed).permutation(n)
    with open(os.path.join(ddir(n), f"batches_s{seed}.txt"), "w") as f:
        for s in range(0, n, 1000):
            rows = ",".join(f"[{j},{vec(B[j])}]" for j in perm[s:s + 1000])
            f.write(f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})\n")
    print("order", n, seed, perm[:5])


def threads(p):
    out = {}
    for t in os.listdir(f"/proc/{p}/task"):
        try:
            raw = open(f"/proc/{p}/task/{t}/stat").read()
            comm = raw[raw.index("(") + 1:raw.rindex(")")]
            f = raw.rsplit(")", 1)[1].split()
            out[int(t)] = (comm, (int(f[11]) + int(f[12])) / TICK)
        except (OSError, ValueError):
            pass
    return out


def proc_cpu(p):
    f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TICK


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def start(cfg):
    port, lb = CFG[cfg]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(OURS_ENV)
    if lb is not None:
        env["FALKORDB_VECTOR_W_LBUILD"] = lb
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, f"{cfg}.log"), "--loadmodule", SO, "THREAD_COUNT", "16"]
    err = open(os.path.join(OUT, f"{cfg}.err"), "a")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    return p, c, args, env


def stop(p, c):
    try:
        c.shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    p.wait(30)


def wait_merges(c, quiet=3.0):
    """Until no merge runs and none has started or published for `quiet` seconds."""
    last_change, prev = time.time(), None
    while True:
        st = vstats(c)
        running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
        key = (st["m_started"], st["m_published"])
        if key != prev:
            prev, last_change = key, time.time()
        if running == 0 and time.time() - last_change > quiet:
            return st
        time.sleep(0.25)


def knn(qv, k):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN node.i, score")


def reads(c, n):
    """Recall@10, distances and graphs per query at ef 10 / 40 / 100 (k = ef, top 10 kept, as I1)."""
    Q, T = np.load(os.path.join(ddir(n), "query.npy")), np.load(os.path.join(ddir(n), "gt10.npy"))
    out = {}
    for ef in (10, 40, 100):
        s0, hit, lat = vstats(c), 0, []
        for i in range(len(Q)):
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", G, knn(Q[i], ef))[1][:10]
            lat.append(time.perf_counter() - t)
            hit += len({row[0] for row in r} & set(T[i].tolist()))
        s1 = vstats(c)
        q = s1["q_count"] - s0["q_count"]
        L = np.array(lat) * 1000
        out[ef] = {"recall": round(hit / (len(Q) * 10), 4), "queries": q,
                   "dist_per_q": round((s1["q_dist_evals"] - s0["q_dist_evals"]) / q, 1),
                   "graphs_per_q": round((s1["q_graphs"] - s0["q_graphs"]) / q, 2),
                   "p50_ms": round(float(np.percentile(L, 50)), 3)}
    return out


def ingest(c, pid, texts, ours_samples):
    samples, stop_s = [], [False]
    cs = redis.Redis(port=c.connection_pool.connection_kwargs["port"], decode_responses=True,
                     socket_timeout=None)

    def sampler():
        while not stop_s[0]:
            st = vstats(cs)
            samples.append({"ts": time.time(), "th": {t: v[1] for t, v in threads(pid).items()},
                            "v": [st["freezes"], st["m_started"], st["m_published"], st["m_discarded"],
                                  st["m_gone"], st["m_inserted"]]})
            time.sleep(0.25)

    sth = threading.Thread(target=sampler, daemon=True)
    sth.start()
    lat, t0 = [], time.time()
    for text in texts:
        t = time.perf_counter()
        c.execute_command("GRAPH.QUERY", G, text)
        lat.append(time.perf_counter() - t)
    t_ing = time.time() - t0
    ours_samples.append((samples, stop_s, sth))
    return lat, t0, t_ing


def cmd_run(cfg, n, tag, hold=False):
    # W5_BATCHES: another insert order of the same vectors (see `order`); default I1's order.
    texts = open(os.path.join(ddir(n), os.environ.get("W5_BATCHES", "batches.txt"))).read().splitlines()
    p, c, args, env = start(cfg)
    pid = p.pid
    vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "1")
    if hold:
        vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "K", "1000")
    c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
    c.execute_command("GRAPH.QUERY", G, INDEX)
    time.sleep(1)
    th0, cpu0 = threads(pid), proc_cpu(pid)
    hs = []
    lat, t0, t_ing = ingest(c, pid, texts, hs)
    extra = {"vmerge": vm}
    if hold:
        time.sleep(1)
        st = vstats(c)
        extra["before"] = {"vstats": st, "frozen": st["freezes"] - st["m_inserted"] // 5000,
                           "reads": reads(c, n)}
        c.execute_command("GRAPH.DEBUG", "VMERGE", "K", "1")
        tm = time.time()
        c.execute_command("GRAPH.QUERY", G, "CREATE (:Z)")  # a merge starts at the next commit
        st = wait_merges(c)
        log = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
        log = [log[i:i + 3] for i in range(0, len(log), 3)]
        extra["merge_log"] = [[round(s_ / 1e9 - tm, 3), round(e / 1e9 - tm, 3), pub] for s_, e, pub in log]
        extra["after"] = {"vstats": st, "reads": reads(c, n)}
    else:
        st = wait_merges(c)
        log = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
        log = [log[i:i + 3] for i in range(0, len(log), 3)]
        ends = [e for s_, e, pub in log if pub]
        extra["indexed_s"] = round(max(ends) / 1e9 - t0 if ends else t_ing, 2)
        extra["merge_log"] = [[round(s_ / 1e9 - t0, 3), round(e / 1e9 - t0, 3), pub] for s_, e, pub in log]
    time.sleep(0.5)
    samples, stop_s, sth = hs[0]
    stop_s[0] = True
    sth.join(5)
    th1, cpu1 = threads(pid), proc_cpu(pid)
    per = []
    for t, (comm, v) in th1.items():
        d = v - th0.get(t, (comm, 0))[1]
        if d > 0.005:
            per.append([t, comm, round(d, 2), t == pid])
    per.sort(key=lambda x: -x[2])
    gone = round(cpu1 - cpu0 - sum(x[2] for x in per), 2)
    extra["vstats"] = vstats(c)
    L = np.array(lat) * 1000
    row = dict(phase="hold" if hold else "run", cfg=cfg, n=n, tag=tag, pid=pid,
               batches_file=os.environ.get("W5_BATCHES", "batches.txt"), args=" ".join(args[1:]),
               env={k: v for k, v in env.items() if k.startswith("FALKORDB_")},
               ingest_s=round(t_ing, 2), batches=len(L),
               p50_ms=round(float(np.percentile(L, 50)), 1), p99_ms=round(float(np.percentile(L, 99)), 1),
               max_ms=round(float(L.max()), 1), proc_cpu_s=round(cpu1 - cpu0, 2), exited_threads_cpu_s=gone,
               threads=per, count=c.execute_command("GRAPH.RO_QUERY", G, "MATCH (n:V) RETURN count(n)")[1][0][0],
               **extra)
    if not hold:
        row["reads"] = reads(c, n)
    rec(**row)
    json.dump({"t0": t0, "lat": lat, "samples": samples}, open(os.path.join(OUT, f"{tag}.series.json"), "w"))
    stop(p, c)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "prep":
        cmd_prep(int(a[1]))
    elif a[0] == "order":
        cmd_order(int(a[1]), int(a[2]))
    elif a[0] in ("run", "hold"):
        cmd_run(a[1], int(a[2]), a[3], hold=a[0] == "hold")
