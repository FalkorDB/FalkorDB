"""PL11 (#4030): option (b). The master ships the graphs it built for a write, links included, in
the write's effect (GRAPH.EFFECT's third argument, FALKORDB_VECTOR_SHIP_GRAPHS=1 on both servers),
and the replica installs them instead of inserting each vector again. PL10's driver, load and
settings: the decided writer rule (C, FALKORDB_VECTOR_PRECOMMIT=1) plus the inline rule, mode 5 on
the Mac, 2 merge threads, W_MAX 50,000, MAXWAIT 250; 1M SIFT in 300 writes of UNWIND 1,000, one of
100,000, 300 of 1,000, one of 100,000, 200 of 1,000 (one writer at full speed), a reader at KNN k
40, a PING every 100 ms, and PL9's clients N and O (both on the master). On the replica: a reader at
the same settings, a PING every 100 ms. On both: 1 s samples of VSTATS, INFO replication and RSS; a
watchdog that kills both past 12 GB of RSS together.

  pl11.py run <arm>

Arms (one master + replica pair each):
  R2   PL10's R again (the switch off), on the PL11 build: the control
  B    R plus FALKORDB_VECTOR_SHIP_GRAPHS=1 on both servers
  Bs   B's smoke: the first 100 writes of 1,000 only
  B2, R3  repeats of B and R2
The replica is attached (REPLICAOF) before the index and before any data, and the load starts only
once the master's INFO replication shows slave0 state=online. The replica runs with
replica-read-only no, because a read-only replica refuses GRAPH.DEBUG (a write command there).
MF_HOME, FW_OUT, MF_SO as PL9's; PL11_GT40 the top-40 ground truth (PL10's gt40.py).
"""
import json, multiprocessing as mp, os, signal, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HOME = os.environ["MF_HOME"]
OUT = os.environ["FW_OUT"]
SO = os.environ["MF_SO"]
GT40 = os.environ["PL11_GT40"]
N = 1_000_000
TEXTS = os.path.join(HOME, "mf", f"texts_{N}.txt")
RSS_CAP = 12 * 2**30  # both servers together
# arm -> (master port, replica port, workload)
ARMS = {"R2": (26391, 26392, "big"), "B": (26393, 26394, "big"), "Bs": (26395, 26396, "smoke"),
        "B2": (26397, 26398, "big"), "R3": (26399, 26400, "big")}
# The arms that ship the graphs.
SHIP = ("B", "Bs", "B2")
# Today's engine: the same build with no FALKORDB_ env (RediSearch's HNSW, as K1 and W1 ran it on the
# Mac), INDEX_WORKER_THREADS 0.
TODAY = ()
SCHED = [(1000, 300), (100_000, 1), (1000, 300), (100_000, 1), (1000, 200)]
C_ENV = {"FALKORDB_VECTOR_PRECOMMIT": "1", "FALKORDB_VECTOR_PACE_MAXWAIT_MS": "250",
         "FALKORDB_VECTOR_W_MAX": "50000"}
N_EVERY = 0.020
BIG_KEYS = ("freezes", "mw_apply_graphs", "mw_apply_entries", "mw_ns_apply_cpu", "mw_ns_write_cpu",
            "mw_writes", "mw_ns_f_fold_cpu", "mw_f_fold_vecs", "pc_ns", "pc_waited", "pc_decisions")
OURS_ENV = {  # PL9's (mode 5)
    "FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
    "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_GUARD": "2",
    "FALKORDB_VECTOR_W_LBUILD": "64", "FALKORDB_VECTOR_DELSTEP": "C3f",
    "FALKORDB_VECTOR_WREWRITE": "eager", "FALKORDB_VECTOR_GHOST": "0", "FALKORDB_VECTOR_F": "4096",
    "FALKORDB_VECTOR_MERGE": "1", "FALKORDB_VECTOR_MERGE_K": "1",
    "FALKORDB_VECTOR_FREEZE_TOMBS": "1", "FALKORDB_VECTOR_P1_STAMPS": "1",
    "FALKORDB_VECTOR_P1_EARLY": "0", "FALKORDB_VECTOR_FOLD": "1", "FALKORDB_VECTOR_FOLD_CAP": "4",
    "FALKORDB_VECTOR_PIPELINE": "5", "FALKORDB_VECTOR_WC_CAP_GRAPHS": "16",
    "FALKORDB_VECTOR_WC_CAP_VECS": "16384", "FALKORDB_VECTOR_MERGE_ROUND_FRAC": "0.02",
    "FALKORDB_VECTOR_W_PER_COMMIT": "1", "FALKORDB_VECTOR_MERGE_THREADS": "2",
    "FALKORDB_VECTOR_PL_FOLDERS": "1",
}
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
VS_KEYS = ("q_count", "q_dist_evals", "q_graphs", "freezes", "m_started", "m_published",
           "m_discarded", "m_gone", "mw_w_live", "mw_w_dead", "mw_frozen", "mw_main_live",
           "mw_apply_entries", "mw_writes", "fc_started", "fc_published", "fc_discarded",
           "fc_unfolded", "fc_unfolded_vecs", "pc_decisions", "pc_waited", "pc_ns", "pc_ns_max",
           "pc_early", "pc_gil", "pc_none", "pc_inline", "fx_applies", "fx_ns", "fx_ns_max",
           "fx_entries", "sh_enc_writes", "sh_enc_graphs", "sh_enc_bytes", "sh_enc_ns", "sh_enc_ns_max",
           "sh_unshippable", "sh_dec_effects", "sh_dec_ns", "sh_inst_applies", "sh_inst_graphs",
           "sh_inst_ns", "sh_inst_ns_max", "sh_fallbacks", "sh_mismatch") + tuple(f"pl_qg_{i}" for i in range(33))
REPL_M = ("master_repl_offset", "connected_slaves")
REPL_R = ("master_link_status", "slave_repl_offset", "master_repl_offset",
          "master_last_io_seconds_ago", "master_sync_in_progress", "slave_read_repl_offset")


def rec(arm, **row):
    row = dict(arm=arm, t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def knn_text(qv, k, ret="id(node)"):
    return (f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(qv)})) "
            f"YIELD node, score RETURN {ret}, score")


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def start_server(arm, role, port, extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    mod = ["THREAD_COUNT", "16", "INDEX_BUILD_THREAD_COUNT", "2"]
    if arm in TODAY:
        mod += ["INDEX_WORKER_THREADS", "0"]
    else:
        env.update(OURS_ENV)
        env.update(C_ENV)
        if arm in SHIP:
            env["FALKORDB_VECTOR_SHIP_GRAPHS"] = "1"
    log = os.path.join(OUT, f"{arm}.{role}.log")
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", log] + extra + ["--loadmodule", SO] + mod
    err = open(os.path.join(OUT, f"{arm}.{role}.err"), "a")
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
    try:
        vm = c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "2")
    except redis.RedisError as e:
        vm = f"refused: {e}"
    rec(arm, phase="start", role=role, pid=p.pid, args=" ".join(args[1:]), loadavg=loadavg(),
        env={k: v for k, v in env.items() if k.startswith("FALKORDB_")}, vmerge=vm)
    return p, c


def reader(port, graph, stop_ev, path):
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    texts = [knn_text(Q[i], 40) for i in range(len(Q))]
    rows, i = [], 0
    while not stop_ev.is_set():
        t0, t = time.time(), time.perf_counter()
        try:
            r = c.execute_command("GRAPH.RO_QUERY", graph, texts[i % len(texts)])
            ok = 1 if len(r[1]) > 0 else 2  # 2: no rows
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, i % len(texts), ok))
        i += 1
    np.save(path, np.array(rows))


def pinger(port, stop_ev, path):
    """A PING every 100 ms (each sent at its slot, or at once when behind): (sent, seconds)."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    rows, t_start, j = [], time.time(), 0
    while not stop_ev.is_set():
        d = t_start + j * 0.1 - time.time()
        if d > 0:
            time.sleep(d)
        t0, t = time.time(), time.perf_counter()
        c.ping()
        rows.append((t0, time.perf_counter() - t))
        j += 1
    np.save(path, np.array(rows))


def nwriter(port, graph, stop_ev, go_ev, path):
    """PL9's N (graph mw) or O (graph o), on the master."""
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    go_ev.wait()
    rows, t_start, j = [], time.time(), 0
    while not stop_ev.is_set():
        d = t_start + j * N_EVERY - time.time()
        if d > 0:
            time.sleep(d)
        t0, t = time.time(), time.perf_counter()
        try:
            c.execute_command("GRAPH.QUERY", graph, f"CYPHER i={j} CREATE (:Other {{i: $i}})")
            ok = 1
        except redis.ResponseError:
            ok = 0
        rows.append((t0, time.perf_counter() - t, ok))
        j += 1
    np.save(path, np.array(rows))


SUFFIX = "] AS r CREATE (:V {i: r[0], e: vecf32(r[1])})"


def big_texts(lines):
    out, k = [], 0
    for per, cnt in SCHED:
        m = per // 1000
        for _ in range(cnt):
            chunk = lines[k:k + m]
            k += m
            if m == 1:
                out.append((chunk[0], per))
                continue
            inner = []
            for x in chunk:
                assert x.startswith("UNWIND [[") and x.endswith(SUFFIX)
                inner.append(x[len("UNWIND ["):-len(SUFFIX)])
            out.append(("UNWIND [" + ",".join(inner) + SUFFIX, per))
    assert k == len(lines) and sum(n for _, n in out) == N
    return out


class Watchdog(threading.Thread):
    """Every 0.5 s, no Redis call: both servers' RSS; kills both past RSS_CAP together."""

    def __init__(self, pids):
        super().__init__(daemon=True)
        self.ps = [psutil.Process(p) for p in pids]
        self.stop, self.rows, self.killed = False, [], False

    def run(self):
        while not self.stop:
            try:
                rss = [p.memory_info().rss for p in self.ps]
            except psutil.Error:
                return
            self.rows.append((round(time.time(), 3), *rss))
            if sum(rss) > RSS_CAP:
                self.killed = True
                for p in self.ps:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass
                return
            time.sleep(0.5)


class Sampler(threading.Thread):
    """Once a second on one server: RSS, CPU, load average, the VSTATS subset, INFO replication
    (t is when the sample was asked for, t_ans when the server answered)."""

    def __init__(self, pid, port, role):
        super().__init__(daemon=True)
        self.ps, self.c, self.role = psutil.Process(pid), redis.Redis(port=port, decode_responses=True), role
        self.stop, self.rows = False, []

    def run(self):
        while not self.stop:
            t = time.time()
            try:
                rss = self.ps.memory_info().rss
                cpu = sum(self.ps.cpu_times()[:2])
                row = {"t": round(t, 3), "rss": rss, "cpu": round(cpu, 2), "load1": os.getloadavg()[0]}
                info = self.c.info("replication")
                row["t_info"] = round(time.time(), 3)
                if self.role == "master":
                    row.update({k: info.get(k) for k in REPL_M})
                    s0 = info.get("slave0") or {}
                    row["slave0_offset"], row["slave0_lag"], row["slave0_state"] = s0.get("offset"), s0.get("lag"), s0.get("state")
                else:
                    row.update({k: info.get(k) for k in REPL_R})
                st = vstats(self.c)
                row["t_ans"] = round(time.time(), 3)
                row.update({k: st.get(k) for k in VS_KEYS})
                self.rows.append(row)
            except (psutil.Error, redis.RedisError):
                return
            time.sleep(max(0, 1 - (time.time() - t)))


def writer(port, graph, texts, out):
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    lat, bigs = [], []
    for j, (text, nv) in enumerate(texts):
        if j == len(texts) - 1:
            c.execute_command("GRAPH.DEBUG", "VFOLDLOG", "FREEZE")
        s0 = vstats(c) if nv >= 100_000 else None
        a, t = time.time(), time.perf_counter()
        c.execute_command("GRAPH.QUERY", graph, text)
        lat.append((a, time.perf_counter() - t, nv))
        if s0 is not None:
            s1 = vstats(c)
            bigs.append(dict(write=j, t=a, secs=lat[-1][1], **{k: s1.get(k, 0) - s0.get(k, 0) for k in BIG_KEYS}))
    out[graph] = lat
    out[graph + ".big"] = bigs


def one_graph(c, t_last, cap):
    """PL9's: every graph down to main, held 0.6 s."""
    ok_since = None
    while time.time() < t_last + cap:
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


def caught_up(m, r, cap):
    """The replica has processed the master's offset (taken after the last write)."""
    target = m.info("replication")["master_repl_offset"]
    t_end = time.time() + cap
    while time.time() < t_end:
        info = r.info("replication")
        if (info.get("slave_repl_offset") or 0) >= target:
            return time.time(), target
        time.sleep(0.1)
    return None, target


def knn_ids(c, graph, qv, k):
    r = c.execute_command("GRAPH.RO_QUERY", graph, knn_text(qv, k, "node.i"))
    return [row[0] for row in r[1]]


def correctness(arm, m, r, graph):
    Q = np.load(os.path.join(HOME, "b0", "query.npy"))
    G10 = np.load(os.path.join(HOME, "b0", "gt10.npy"))
    G40 = np.load(GT40)
    res = {}
    for c, role in ((m, "master"), (r, "replica")):
        cnt = c.execute_command("GRAPH.RO_QUERY", graph, "MATCH (n:V) RETURN count(n)")[1][0][0]
        vids = c.execute_command("GRAPH.DEBUG", "VIDS", graph)
        st = vstats(c)
        rec(arm, phase="count", role=role, count=cnt, vids=vids, main_live=st.get("mw_main_live"),
            frozen=st.get("mw_frozen"), w_live=st.get("mw_w_live"))
        st0 = st
        ids, lat = [], []
        for qi in range(len(Q)):
            t = time.perf_counter()
            ids.append(knn_ids(c, graph, Q[qi], 40))
            lat.append(time.perf_counter() - t)
        st1 = vstats(c)
        n_q = max(1, st1["q_count"] - st0["q_count"])
        r40 = np.mean([len(set(ids[q][:40]) & set(G40[q].tolist())) / 40 for q in range(len(Q))])
        r10 = np.mean([len(set(ids[q][:10]) & set(G10[q].tolist())) / 10 for q in range(len(Q))])
        L = np.array(lat) * 1000
        rec(arm, phase="recall", role=role, k=40, nq=len(Q), recall40=round(float(r40), 4),
            recall10=round(float(r10), 4), p50_ms=round(float(np.percentile(L, 50)), 3),
            p99_ms=round(float(np.percentile(L, 99)), 3),
            graphs=round((st1["q_graphs"] - st0["q_graphs"]) / n_q, 3))
        res[role] = ids
    # The two servers' top-k for the first 200 queries.
    a, b = res["master"][:200], res["replica"][:200]
    same_order = sum(1 for x, y in zip(a, b) if x == y)
    same_set = sum(1 for x, y in zip(a, b) if set(x) == set(y))
    overlap = [len(set(x) & set(y)) / max(1, len(x)) for x, y in zip(a, b)]
    top10_same = sum(1 for x, y in zip(a, b) if x[:10] == y[:10])
    rec(arm, phase="topk_compare", nq=200, k=40, same_order=same_order, same_set=same_set,
        differ_set=200 - same_set, top10_same_order=top10_same,
        overlap_mean=round(float(np.mean(overlap)), 4), overlap_min=round(float(np.min(overlap)), 4))
    json.dump({"master": a, "replica": b}, open(os.path.join(OUT, f"{arm}.topk200.json"), "w"))


def cmd_run(arm):
    mport, rport, load = ARMS[arm]
    pm, m = start_server(arm, "master", mport, [])
    pr, r = start_server(arm, "replica", rport, ["--replica-read-only", "no"])
    wd = Watchdog([pm.pid, pr.pid])
    wd.start()
    smps = []
    try:
        rec(arm, phase="replicaof", reply=r.execute_command("REPLICAOF", "127.0.0.1", str(mport)))
        t = time.time()
        while time.time() < t + 60:
            s0 = m.info("replication").get("slave0") or {}
            if s0.get("state") == "online":
                break
            time.sleep(0.1)
        rec(arm, phase="online", slave0=s0, secs=round(time.time() - t, 2),
            replica=r.info("replication").get("master_link_status"))
        assert s0.get("state") == "online", s0
        m.execute_command("GRAPH.QUERY", "mw", INDEX)
        m.execute_command("GRAPH.QUERY", "o", "CREATE (:Other {i: -1})")
        # The index on the replica.
        t = time.time()
        idx = None
        while time.time() < t + 30:
            try:
                idx = r.execute_command("GRAPH.RO_QUERY", "mw", "CALL db.indexes() YIELD label, properties, types RETURN label, properties, types")[1]
                if idx:
                    break
            except redis.ResponseError:
                pass
            time.sleep(0.1)
        rec(arm, phase="replica_index", indexes=idx, secs=round(time.time() - t, 2))
        assert idx, "the index did not reach the replica"
        smps = [Sampler(pm.pid, mport, "master"), Sampler(pr.pid, rport, "replica")]
        for s in smps:
            s.start()
        lines = [x.rstrip("\n") for x in open(TEXTS)]
        texts = [(x, 1000) for x in lines[:100]] if load == "smoke" else big_texts(lines)
        del lines
        rec(arm, phase="texts", writes=len(texts), vectors=sum(n for _, n in texts))
        stop_ev, n_stop, go_ev = mp.Event(), mp.Event(), mp.Event()
        rps = [mp.Process(target=reader, args=(mport, "mw", stop_ev, os.path.join(OUT, f"{arm}.master.reader.npy"))),
               mp.Process(target=reader, args=(rport, "mw", stop_ev, os.path.join(OUT, f"{arm}.replica.reader.npy"))),
               mp.Process(target=pinger, args=(mport, stop_ev, os.path.join(OUT, f"{arm}.master.ping.npy"))),
               mp.Process(target=pinger, args=(rport, stop_ev, os.path.join(OUT, f"{arm}.replica.ping.npy")))]
        nps = [mp.Process(target=nwriter, args=(mport, g, n_stop, go_ev, os.path.join(OUT, f"{arm}.{nm}.npy")))
               for nm, g in (("N", "mw"), ("O", "o"))]
        st0 = {"master": vstats(m), "replica": vstats(r)}
        for p in rps + nps:
            p.start()
        time.sleep(1)
        out, t0 = {}, time.time()
        w = threading.Thread(target=writer, args=(mport, "mw", texts, out))
        go_ev.set()
        w.start()
        w.join()
        n_stop.set()
        for p in nps:
            p.join()
        t_end = out["mw"][-1][0] + out["mw"][-1][1]
        t_last = time.time()
        st1 = {"master": vstats(m), "replica": vstats(r)}
        t_m = one_graph(m, t_last, 300)
        t_up, target = caught_up(m, r, 300)
        t_r = one_graph(r, t_last, 300)
        rec(arm, phase="drain", t0=t0, t_end=t_end, t_last=t_last, t_one_master=t_m,
            t_caught_up=t_up, offset_target=target, t_one_replica=t_r, loadavg=loadavg())
        time.sleep(30)
        stop_ev.set()
        for p in rps:
            p.join()
        st2 = {"master": vstats(m), "replica": vstats(r)}
        L = np.array([x[1] for x in out["mw"]]) * 1000
        rec(arm, phase="writes", batches=len(L), t0=t0, t_end=t_end, secs=round(t_end - t0, 1),
            p50_ms=round(float(np.percentile(L, 50)), 1), p99_ms=round(float(np.percentile(L, 99)), 1),
            max_ms=round(float(L.max()), 1), big_s=[round(x[1], 2) for x in out["mw"] if x[2] >= 100_000])
        json.dump({"lat": out["mw"], "big": out["mw.big"]}, open(os.path.join(OUT, f"{arm}.mw.writes.json"), "w"))
        rec(arm, phase="vstats", load={k: {x: st1[k].get(x, 0) - st0[k].get(x, 0) for x in VS_KEYS} for k in st0},
            settle={k: {x: st2[k].get(x, 0) - st1[k].get(x, 0) for x in VS_KEYS} for k in st0})
        if not wd.killed:
            correctness(arm, m, r, "mw")
    finally:
        for s in smps:
            s.stop = True
            s.join(5)
            json.dump(s.rows, open(os.path.join(OUT, f"{arm}.{s.role}.samples.json"), "w"))
        wd.stop = True
        wd.join(2)
        json.dump(wd.rows, open(os.path.join(OUT, f"{arm}.rss.json"), "w"))
        for c, role in ((m, "master"), (r, "replica")):
            try:
                with open(os.path.join(OUT, f"{arm}.{role}.merges.jsonl"), "w") as f:
                    for x in c.execute_command("GRAPH.DEBUG", "VMWLOG"):
                        f.write(x + "\n")
                with open(os.path.join(OUT, f"{arm}.{role}.folds.jsonl"), "w") as f:
                    for x in c.execute_command("GRAPH.DEBUG", "VFOLDLOG"):
                        f.write(x + "\n")
                json.dump(vstats(c), open(os.path.join(OUT, f"{arm}.{role}.vstats.json"), "w"))
                if role == "master":
                    flat = c.execute_command("GRAPH.DEBUG", "MVCC_STATS")
                    rec(arm, phase="mvcc_stats", stats=flat if isinstance(flat, dict) else dict(zip(flat[::2], flat[1::2])))
            except redis.RedisError as e:
                rec(arm, phase="dump_error", role=role, err=str(e))
        for c in (r, m):
            try:
                c.shutdown(nosave=True)
            except redis.RedisError:
                pass
        for p in (pr, pm):
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        rss = np.array([x[1:] for x in wd.rows]) if wd.rows else np.zeros((1, 2))
        rec(arm, phase="stop", rss_max_mib=[round(float(rss[:, 0].max()) / 2**20, 1), round(float(rss[:, 1].max()) / 2**20, 1)],
            rss_sum_max_mib=round(float(rss.sum(1).max()) / 2**20, 1), killed=wd.killed, loadavg=loadavg())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2])
