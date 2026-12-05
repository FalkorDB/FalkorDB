"""C1 (#4030) on the VM: CREATE VECTOR INDEX at 1M on #4133's path, with B0's data and helpers.

  c1vm.py start            fresh server on PORT (~/ours-c1 build), pid in ~/c1/ours.pid
  c1vm.py load             1M base vectors into graph b0 as b0.py does, and 1,000 (:Q) into c1b
  c1vm.py index <threads>  GRAPH.DEBUG VMERGE THREADS <threads>, CREATE VECTOR INDEX with probes
  c1vm.py reads <tag>      recall@10, p50, p99 at ef 10/40/100, 1 client, 10,000 queries (as B0)
  c1vm.py stop
Probes, each once per second on its own connection: a write (CREATE (:P)) and a point read on b0
(B0's), a PING, a read on c1b, a KNN on b0. "Available" = from sending CREATE to the first KNN that
answers with rows instead of "under construction". Rows go to ~/c1/out/c1.jsonl.
"""
import json, os, subprocess, sys, threading, time
import numpy as np
import redis

HOME = os.path.expanduser("~")
sys.path.insert(0, os.path.join(HOME, "b0"))
import b0  # noqa: E402  (B0's data and helpers)

OUT = os.path.join(HOME, "c1", "out")
PORT = 26611
G, G2 = "b0", "c1b"
SO = os.path.join(HOME, "ours-c1", "target", "release", "libfalkordb.so")
ENV = dict(b0.OURS_ENV, FALKORDB_VECTOR_GUARD="2")
CREATE = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
          "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "c1.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def conn():
    return redis.Redis(port=PORT, decode_responses=True, socket_timeout=None, protocol=2)


def pid():
    return int(open(os.path.join(HOME, "c1", "ours.pid")).read())


def q(c, g, s, ro=False):
    return c.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", g, s)


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def cmd_start():
    os.makedirs(OUT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(ENV)
    err = open(os.path.join(OUT, "ours.err"), "w")
    args = ["redis-server", "--port", str(PORT), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, "ours.log"), "--loadmodule", SO, "THREAD_COUNT", "16"]
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    open(os.path.join(HOME, "c1", "ours.pid"), "w").write(str(p.pid))
    c = conn()
    for _ in range(400):
        try:
            c.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(os.path.join(OUT, "ours.log")).read()
    rec(phase="start", pid=p.pid, args=" ".join(args[1:]), env=ENV,
        redis=c.info("server")["redis_version"], **b0.status(p.pid))


def cmd_load():
    c, t = conn(), time.time()
    b0.load_batches(c, G, b0.N)
    q(c, G2, "UNWIND range(0, 999) AS i CREATE (:Q {i: i})")
    rec(phase="load", graph=G, n=b0.N, count=b0.check_ids(c, G, b0.N), secs=round(time.time() - t, 1))


class Probes:
    def __init__(self):
        self.stop, self.data, self.threads = False, {}, []

    def loop(self, name, fn):
        c = conn()
        out = self.data.setdefault(name, [])
        while not self.stop:
            t0 = time.time()
            try:
                res = fn(c)
            except redis.ResponseError as e:
                res = ("err", str(e))
            out.append((t0, time.time() - t0, res))
            time.sleep(max(0.0, 1 - (time.time() - t0)))

    def start(self, qv):
        fns = {
            "write": lambda c: (q(c, G, "CREATE (:P {t: 1})"), None)[1],
            "read": lambda c: (q(c, G, "MATCH (n:V) WHERE id(n) = 12345 RETURN n.i", ro=True), None)[1],
            "ping": lambda c: (c.ping(), None)[1],
            "read2": lambda c: (q(c, G2, "MATCH (n:Q) WHERE n.i = 7 RETURN n.i", ro=True), None)[1],
            "knn": lambda c: ("rows", [r[0] for r in q(c, G, b0.knn_text(qv, 10), ro=True)[1]]),
        }
        for name, fn in fns.items():
            th = threading.Thread(target=self.loop, args=(name, fn), daemon=True)
            th.start()
            self.threads.append(th)

    def finish(self):
        self.stop = True
        for th in self.threads:
            th.join(5)


def summ(xs):
    a = np.array(xs) * 1000
    return dict(n=len(a), p50_ms=round(float(np.median(a)), 2), max_ms=round(float(a.max()), 1)) if len(a) else None


def cmd_index(threads):
    c, p = conn(), pid()
    vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", str(threads))
    open(f"/proc/{p}/clear_refs", "w").write("5")
    before, cpu0 = b0.status(p)["VmRSS"], b0.cpu(p)
    st0 = vstats(c)
    T0 = set(b0.truth()[0].tolist())
    probes = Probes()
    probes.start(b0.queries()[0])
    time.sleep(2)
    t = time.time()
    q(c, G, CREATE)
    t_ret = time.time() - t
    while True:
        st = vstats(c)
        if st["b_published"] > st0["b_published"] or time.time() - t > 2400:
            break
        time.sleep(0.2)
    t_pub = time.time() - t
    time.sleep(3)
    probes.finish()
    st1 = vstats(c)
    win = lambda n: [x for x in probes.data[n] if t - 1 <= x[0] <= t + t_pub]
    knn = [x for x in probes.data["knn"] if x[0] >= t + t_ret]
    errs = [x for x in knn if x[2][0] == "err"]
    oks = [x for x in knn if x[2][0] == "rows"]
    first = min(oks, key=lambda x: x[0]) if oks else None
    row = dict(phase="index", graph=G, merge_threads=vm, secs_returned=round(t_ret, 2),
               secs_published=round(t_pub, 1),
               secs_available=round(first[0] + first[1] - t, 1) if first else None,
               build_s=round(st1["ns_b_last"] / 1e9, 1), build_cpu_s=round(st1["ns_b_cpu_last"] / 1e9, 1),
               build_threads=st1["b_threads_last"], publish_gil_us=round((st1["ns_b_gil"] - st0["ns_b_gil"]) / 1e3, 1),
               cpu_secs=round(b0.cpu(p) - cpu0, 1), rss_before=before, hwm=b0.status(p)["VmHWM"],
               rss_after=b0.status(p)["VmRSS"],
               knn_under_construction=sum("under construction" in x[2][1] for x in errs),
               knn_other_errors=sorted({x[2][1] for x in errs if "under construction" not in x[2][1]}),
               knn_answered=len(oks), knn_short=sum(len(x[2][1]) != 10 for x in oks),
               knn_recall_q0=round(float(np.mean([len(set(x[2][1]) & T0) / 10 for x in oks])), 3) if oks else None,
               deferred_ddl=st1["b_deferred_ddl"] - st0["b_deferred_ddl"],
               discarded=st1["b_discarded"] - st0["b_discarded"], rebases=st1["b_rebases"] - st0["b_rebases"])
    for name in ("write", "read", "ping", "read2"):
        xs = win(name)
        row[name] = summ([x[1] for x in xs])
        row[name + "_errors"] = sum(1 for x in xs if x[2] is not None)
    rec(**row)
    json.dump({k: [(a, b_, None if r is None else str(r)[:80]) for a, b_, r in v] for k, v in probes.data.items()}
              | {"t0": t, "t_pub": t_pub}, open(os.path.join(OUT, f"probes.t{threads}.json"), "w"))


def cmd_reads(tag):
    c, Q, T = conn(), b0.queries(), b0.truth()
    for ef in (10, 40, 100):
        texts = [b0.knn_text(Q[i], ef) for i in range(len(Q))]
        st0 = vstats(c)
        lat, hit = [], 0
        for i, s in enumerate(texts):
            t0 = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", G, s)
            lat.append(time.perf_counter() - t0)
            hit += len(set(row[0] for row in r[1][:10]) & set(T[i].tolist()))
        st1 = vstats(c)
        n_q = max(1, st1["q_count"] - st0["q_count"])
        a = np.array(lat) * 1000
        rec(phase="reads", tag=tag, ef=ef, clients=1, n=len(a), recall=round(hit / (len(Q) * 10), 4),
            p50_ms=round(float(np.median(a)), 3), p99_ms=round(float(np.percentile(a, 99)), 3),
            evals=round((st1["q_dist_evals"] - st0["q_dist_evals"]) / n_q, 1),
            graphs=round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3))


def cmd_stop():
    p = pid()
    try:
        conn().shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    for _ in range(100):
        if not os.path.exists(f"/proc/{p}"):
            break
        time.sleep(0.1)
    rec(phase="stop", pid=p, gone=not os.path.exists(f"/proc/{p}"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"start": cmd_start, "load": cmd_load, "index": lambda: cmd_index(int(a[1])),
     "reads": lambda: cmd_reads(a[1]), "stop": cmd_stop}[a[0]]()
