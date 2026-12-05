"""P1 (#4030) correctness, no timing: the early prefetch must not change a single KNN result.
  same.py reads PORT N [hold]   one server, index on the empty graph, N SIFT vectors by UNWINDs of 1,000
                                (W inserts, merges; `hold` = merges held off, so reads cross W and the
                                frozen graphs); then each switch setting by GRAPH.DEBUG VP1 against off:
                                every row (id, score) of 300 queries at ef 10 / 40 / 100
  same.py write PORT N          two fresh servers, P1 off and P1 on (env, both steps) from the start, the
                                same ingest; compare the two graphs' KNN results and merge counters
Data: ~/b0/base.npy + query.npy when present (VM), else .handover/data/sift128_200000_* (Mac)."""
import json, os, subprocess, sys, time
import numpy as np
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SO = os.environ.get("P1_SO") or next(p for p in (os.path.join(ROOT, "target", "release", "libfalkordb.dylib"),
                                                  os.path.join(ROOT, "target", "release", "libfalkordb.so"))
                                     if os.path.exists(p))
OUT = os.environ.get("P1_OUT", "/private/tmp/claude-501/s/569783219485/scratchpad/p1")
ENV = {"FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
       "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
       "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_GUARD": "2", "FALKORDB_VECTOR_W_LBUILD": "64"}
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
SETTINGS = [(0, 0), (6, 0), (0, 1), (6, 1), (1, 1), (2, 0), (3, 1), (4, 0), (5, 1), (7, 1)]
G, NQ = "p1", 300


def data(n):
    if os.path.exists(os.path.expanduser("~/b0/base.npy")):
        B = np.load(os.path.expanduser("~/b0/base.npy"), mmap_mode="r")[:n]
        Q = np.load(os.path.expanduser("~/b0/query.npy"))[:NQ]
        return np.ascontiguousarray(B), Q
    d = os.path.join(ROOT, ".handover", "data", "sift128_200000_")
    B = np.fromfile(d + "base.bin", dtype="<f4", count=n * 128).reshape(n, 128)
    Q = np.fromfile(d + "query.bin", dtype="<f4", count=NQ * 128).reshape(NQ, 128)
    return B, Q


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def start(port, extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(ENV)
    env.update(extra)
    log = os.path.join(OUT, f"same_{port}.log")
    p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                          "--logfile", log, "--loadmodule", SO, "THREAD_COUNT", "8"],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    return p, c


def stop(p, c):
    try:
        c.shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    p.wait(30)


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def wait_merges(c, quiet=2.0):
    last, prev = time.time(), None
    while True:
        st = vstats(c)
        running = st["m_started"] - st["m_published"] - st["m_discarded"] - st["m_gone"]
        key = (st["m_started"], st["m_published"])
        if key != prev:
            prev, last = key, time.time()
        if running == 0 and time.time() - last > quiet:
            return st
        time.sleep(0.25)


def ingest(c, B, hold):
    c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "1")
    if hold:
        c.execute_command("GRAPH.DEBUG", "VMERGE", "K", "1000")
    c.execute_command("GRAPH.QUERY", G, INDEX)
    for s in range(0, len(B), 1000):
        rows = ",".join(f"[{j},{vec(B[j])}]" for j in range(s, min(s + 1000, len(B))))
        c.execute_command("GRAPH.QUERY", G, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")
    return wait_merges(c)


def results(c, Q):
    out = {}
    for ef in (10, 40, 100):
        out[ef] = [c.execute_command("GRAPH.RO_QUERY", G, f"CALL db.idx.vector.queryNodes('V', 'e', {ef}, "
                                     f"vecf32({vec(q)})) YIELD node, score RETURN node.i, score")[1] for q in Q]
    return out


def diff(a, b):
    return {ef: sum(1 for x, y in zip(a[ef], b[ef]) if x != y) for ef in a}


def cmd_reads(port, n, hold):
    B, Q = data(n)
    p, c = start(port, {})
    try:
        st = ingest(c, B, hold)
        graphs = st["freezes"] - st["m_inserted"] // 5000 + 1
        base = None
        for e, s in SETTINGS:
            c.execute_command("GRAPH.DEBUG", "VP1", "EARLY", str(e))
            c.execute_command("GRAPH.DEBUG", "VP1", "STAMPS", str(s))
            c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
            r = results(c, Q)
            v = vstats(c)
            if base is None:
                base = r
            row = dict(what="reads", n=n, hold=hold, early=e, stamps=s, graphs_approx=graphs,
                       q_count=v["q_count"], dist_per_q=round(v["q_dist_evals"] / max(1, v["q_count"]), 1),
                       rows_differing_from_off=diff(base, r),
                       guess_hit=round(v["p1_hits"] / v["p1_guesses"], 3) if v["p1_guesses"] else None,
                       ahead_per_expansion=round(v["p1_ahead_keys"] / v["p1_expansions"], 1) if v["p1_expansions"] else None,
                       vp1=c.execute_command("GRAPH.DEBUG", "VP1"))
            print(json.dumps(row), flush=True)
    finally:
        stop(p, c)


def cmd_write(port, n):
    B, Q = data(n)
    res, sts = {}, {}
    for name, extra in (("off", {}), ("on", {"FALKORDB_VECTOR_P1_EARLY": "6", "FALKORDB_VECTOR_P1_STAMPS": "1"})):
        p, c = start(port, extra)
        try:
            st = ingest(c, B, False)
            c.execute_command("GRAPH.DEBUG", "VP1", "EARLY", "0")
            c.execute_command("GRAPH.DEBUG", "VP1", "STAMPS", "0")
            res[name] = results(c, Q)
            sts[name] = {k: st[k] for k in ("inserts", "freezes", "m_started", "m_published", "m_inserted",
                                            "p1_early", "p1_stamps", "p1_guesses", "p1_hits")}
        finally:
            stop(p, c)
    print(json.dumps(dict(what="write", n=n, rows_differing_on_vs_off=diff(res["off"], res["on"]), vstats=sts)),
          flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "reads":
        cmd_reads(int(a[1]), int(a[2]), len(a) > 3 and a[3] == "hold")
    elif a[0] == "write":
        cmd_write(int(a[1]), int(a[2]))
