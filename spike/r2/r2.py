"""R2 (#4030): reads and memory during a merge at 1M, on R1's ours server (port 26502).

  r2.py freeze            single-vector inserts (base vectors of deleted nodes) until W freezes
  r2.py merge <threads> <n_inserts>
                          8 reader processes (ef 10 / 40 alternating) + RSS every 0.2 s; set
                          VMERGE THREADS/K 2/TOMB 50, then n_inserts single-vector writes (1 = just
                          the trigger); waits for the merge to publish, 10 s more, stops readers,
                          settles RSS
  r2.py reads <tag>       1 client, ef 10 20 30 40 100: recall, evals, p50/p99
Node ids of new nodes are recorded (ids are reissued), so recall maps ids back to base vectors.
"""
import json, multiprocessing as mp, os, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.expanduser("~/r1"))
import r1

E, OUT = "ours", r1.OUT
MAP = os.path.join(OUT, "r2_map.json")


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "r2.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def deleted():
    d = json.load(open(os.path.join(OUT, "ours.dead")))
    return np.random.RandomState(4030).permutation(d["n"])[:d["k"]]


def load_map():
    return json.load(open(MAP)) if os.path.exists(MAP) else {"new": {}, "used": 0}


def insert(c, m, n):
    """n single-vector writes of the next unused deleted nodes' base vectors."""
    B, dead, lat = r1.base(), deleted(), []
    for _ in range(n):
        j = int(dead[m["used"]])
        s = f"CREATE (n:V {{i: {j}, e: vecf32({r1.vec(B[j])})}}) RETURN id(n)"
        t = time.perf_counter()
        r = r1.q(c, s)
        lat.append(time.perf_counter() - t)
        m["new"][str(r[1][0][0])] = j
        m["used"] += 1
    json.dump(m, open(MAP, "w"))
    return lat


def vstats(c):
    return r1.vstats(c)


def cmd_freeze():
    c, m = r1.conn(E), load_map()
    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
    n = 0
    while vstats(c)["freezes"] == 0:
        insert(c, m, 1 if n >= 2200 else 100)
        n = m["used"]
    st = vstats(c)
    rec(phase="freeze", inserted=m["used"], freezes=st["freezes"],
        reissued=sum(1 for k in m["new"] if int(k) < 1_000_000))


def live_and_idmap():
    m = load_map()
    dead = set(deleted().tolist())
    idmap = {int(k): v for k, v in m["new"].items()}
    live_ids = set(range(1_000_000)) - dead
    live_ids |= set(idmap)
    vec_of = lambda x: idmap.get(x, x)
    live_vecs = np.array(sorted(vec_of(x) for x in live_ids))
    return live_vecs, vec_of, len(live_ids)


def cpu_threads(p):
    out = {}
    for t in os.listdir(f"/proc/{p}/task"):
        try:
            name = open(f"/proc/{p}/task/{t}/comm").read().strip()
            f = open(f"/proc/{p}/task/{t}/stat").read().rsplit(")", 1)[1].split()
            out[int(t)] = (name, int(f[11]) + int(f[12]))
        except OSError:
            pass
    return out


def cpu_proc(p):
    f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12])


def reader(texts, start, stop, out, w):
    c = r1.conn(E)
    while time.time() < start:
        time.sleep(0.001)
    res, i = [], w * 125
    while not stop.is_set():
        ef = 10 if i % 2 == 0 else 40
        t0 = time.time()
        c.execute_command("GRAPH.RO_QUERY", r1.G, texts[ef][(i // 2) % r1.NQ])
        res.append((t0, ef, time.time() - t0))
        i += 1
    out.put(res)


def pct(xs, p):
    return round(float(np.percentile(xs, p)) * 1000, 3) if len(xs) else None


def cmd_merge(threads, n_ins):
    c, p, m = r1.conn(E), r1.pid(E), load_map()
    Q = r1.queries()
    texts = {ef: [r1.knn_text(Q[i], ef) for i in range(r1.NQ)] for ef in (10, 40)}
    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
    open(f"/proc/{p}/clear_refs", "w").write("5")
    rss, run = [], threading.Event()
    run.set()

    def sampler():
        while run.is_set():
            rss.append((time.time(), r1.status(p)["VmRSS"]))
            time.sleep(0.2)
    th = threading.Thread(target=sampler)
    th.start()
    stop, out = mp.Event(), mp.Queue()
    start = time.time() + 0.5
    ps = [mp.Process(target=reader, args=(texts, start, stop, out, w)) for w in range(8)]
    for x in ps:
        x.start()
    time.sleep(15.5)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", threads)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "K", 2)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "TOMB", 50)
    cpu0, pc0, t_trig = cpu_threads(p), cpu_proc(p), time.time()
    wl = insert(c, m, n_ins)
    while vstats(c)["m_published"] + vstats(c)["m_discarded"] == 0:
        time.sleep(0.5)
    t_pub = time.time()
    cpu1, pc1 = cpu_threads(p), cpu_proc(p)
    time.sleep(10)
    stop.set()
    res = [x for _ in ps for x in out.get()]
    for x in ps:
        x.join()
    run.clear()
    th.join()
    st = vstats(c)
    log = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
    ms, me = log[0] / 1e9, log[1] / 1e9
    hz = os.sysconf("SC_CLK_TCK")
    deltas = sorted(((cpu1[t][1] - cpu0[t][1], cpu1[t][0], t) for t in cpu1 if t in cpu0), reverse=True)
    gone_or_new = (pc1 - pc0) - sum(d for d, _, _ in deltas)
    win = {"before": lambda t: t < t_trig, "during": lambda t: ms <= t <= me, "after": lambda t: t > me + 1}
    lat = {}
    for wname, f in win.items():
        for ef in (10, 40):
            xs = [l for (t0, e, l) in res if e == ef and f(t0)]
            lat[f"{wname}_ef{ef}"] = dict(n=len(xs), p50=pct(xs, 50), p99=pct(xs, 99))
    r_before = [r for t, r in rss if t < t_trig]
    r_during = [r for t, r in rss if ms <= t <= me + 0.5]
    keys = ["ns_m_delete", "ns_m_search", "ns_m_back", "ns_m_apply", "ns_m_entry", "ns_m_total",
            "m_deleted", "m_inserted", "m_repruned", "m_blocks_copied", "m_no_room", "m_stranded",
            "m_rescued", "m_lost", "ns_m_publish_gil", "ns_m_publish_gil_max", "m_published",
            "m_discarded", "m_started", "freezes", "rebases"]
    rec(phase="merge", threads=threads, inserts=n_ins, merge_wall_s=round(me - ms, 2),
        trigger_to_publish_s=round(t_pub - t_trig, 2),
        write_p50_ms=pct(wl, 50), write_p99_ms=pct(wl, 99), write_max_ms=pct(wl, 100),
        lat=lat, stats={k: st.get(k) for k in keys},
        cpu_s_top_threads=[(round(d / hz, 2), n, t) for d, n, t in deltas[:6]],
        cpu_s_process=round((pc1 - pc0) / hz, 2), cpu_s_exited_or_new_threads=round(gone_or_new / hz, 2),
        rss_before_mib=round(max(r_before) / 2**20, 1) if r_before else None,
        rss_during_peak_mib=round(max(r_during) / 2**20, 1) if r_during else None,
        rss_samples=len(rss), hwm_mib=round(r1.status(p)["VmHWM"] / 2**20, 1))
    json.dump(rss, open(os.path.join(OUT, f"r2_rss_t{threads}.json"), "w"))
    r1.cmd_mem(E, f"r2_after_merge_t{threads}")


def cmd_reads(tag):
    c, Q = r1.conn(E), r1.queries()
    live_vecs, vec_of, nlive = live_and_idmap()
    tr = r1.truth(live_vecs)
    for ef in (10, 20, 30, 40, 100):
        c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
        lat, hit = [], 0
        for qi in range(r1.NQ):
            s = r1.knn_text(Q[qi], ef)
            t = time.perf_counter()
            r = c.execute_command("GRAPH.RO_QUERY", r1.G, s)
            lat.append(time.perf_counter() - t)
            got = {vec_of(row[0]) for row in r[1][:10]}
            hit += len(got & set(tr[qi].tolist()))
        st = vstats(c)
        rec(phase="reads", tag=tag, live=nlive, ef=ef, clients=1, recall=round(hit / (r1.NQ * 10), 4),
            evals=round(st["q_dist_evals"] / max(1, st["q_count"]), 1),
            graphs=round(st["q_graphs"] / max(1, st["q_count"]), 2),
            p50_ms=pct(lat, 50), p99_ms=pct(lat, 99))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"freeze": lambda: cmd_freeze(),
     "merge": lambda: cmd_merge(int(a[1]), int(a[2])),
     "reads": lambda: cmd_reads(a[1])}[a[0]]()
