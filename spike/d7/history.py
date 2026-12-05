"""SPIKE D7: D6's driver; each read also records its receive time, and the result adds, per missed
node, the longest miss window in milliseconds (`missing_ms`, gaps of <= 20 versions merged as summary.py does).
SPIKE D5: D4's driver plus the walk and re-pass counters.
SPIKE D4: copy of spike/w4/history.py that also reports, per missing node, the version ranges of the
reads that missed it (`missing_ranges`). W4 history check through the index (spike, never merged).

Writers (creates, vector updates, deletes, label removals and additions; deleted ids come back on
later creates) and readers run on one small graph (at most 300 nodes) while vector merges run.
Each read asks KNN for every node (k and efRuntime 400, above the node count) and records the
graph version it read (the reply's "Graph version"). The oracle replays the writes in version
order: a read's ids must equal the live ids (nodes with label V; every node has a vector) at its
version. A merge publishes at the same data version, so reads before and after it at one version
must agree too. A DDL client drops and re-creates the index now and then, so that a merge in
flight finds its index gone or replaced. Counters from GRAPH.DEBUG VSTATS show merges published,
discarded and gone, writer rebases over a merge, and versions that would undo a merge.

usage: history.py <port> <seconds> [bug] [--ddl]
Spike settings go to the server through the environment (see SETTINGS below).
"""
import json, os, random, subprocess, sys, tempfile, threading, time
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = os.environ.get("MODPATH") or os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
D = 16
G = "h"
SETTINGS = {
    "FALKORDB_NATIVE_VECTOR": "1",
    "FALKORDB_VECTOR_TOMB": "1",
    "FALKORDB_VECTOR_F": os.environ.get("HF", "12"),
    "FALKORDB_VECTOR_MERGE_K": os.environ.get("HK", "2"),
    "FALKORDB_VECTOR_MERGE_DELAY_MS": os.environ.get("HDELAY", "40"),
    "FALKORDB_VECTOR_MERGE_THREADS": os.environ.get("HTHREADS", "2"),
}
M = int(os.environ.get("HM", "4"))
CREATE_INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 16, "
                f"similarityFunction: 'euclidean', M: {M}, efConstruction: 32, efRuntime: 400}}")


def vec(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def start(port, bug):
    env = dict(os.environ)
    env.update(SETTINGS)
    env["FALKORDB_VECTOR_BUG"] = str(bug)
    log = os.path.join(tempfile.gettempdir(), f"w4h-{port}.log")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--logfile", log,
                             "--loadmodule", MOD, "THREAD_COUNT", "8"], env=env,
                            stdout=subprocess.DEVNULL)
    c = redis.Redis(port=port, decode_responses=True)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    return proc, c, log


def parse(reply):
    stats = reply[-1]
    rows = reply[1] if len(reply) == 3 else []
    version, counts = None, {}
    for line in stats:
        name, _, value = line.partition(": ")
        if name == "Graph version":
            version = int(value)
        elif name in ("Nodes deleted", "Nodes created", "Labels added", "Labels removed"):
            counts[name] = int(value)
    return rows, version, counts


def kv(flat):
    return dict(zip(flat[::2], flat[1::2]))


class Run:
    def __init__(self):
        self.lock = threading.Lock()
        self.writes = []   # (version, op, id, effective)
        self.reads = []    # (version, frozenset ids, t)
        self.read_errors = 0
        self.write_errors = []
        self.known = set()
        self.nodes = 0
        self.ddl = []      # (drop version, create version): no index in between


HDUP = float(os.environ.get("HDUP", "0"))
SEEN: list = []


def writer(port, run, stop, seed):
    c = redis.Redis(port=port, decode_responses=True)
    rnd = random.Random(seed)
    while not stop.is_set():
        with run.lock:
            known = sorted(run.known)
        x = rnd.random()
        try:
            if x < 0.35 and run.nodes < 250 or not known:
                # SPIKE D1: HDUP = fraction of creates that copy an earlier create's vector.
                if SEEN and rnd.random() < HDUP:
                    v = rnd.choice(SEEN)
                else:
                    v = [rnd.random() for _ in range(D)]
                    if len(SEEN) < 12:
                        SEEN.append(v)
                rows, ver, _ = parse(c.execute_command(
                    "GRAPH.QUERY", G, f"CREATE (n:V {{e: vecf32({vec(v)})}}) RETURN id(n)"))
                nid = rows[0][0]
                with run.lock:
                    run.writes.append((ver, "create", nid, True))
                    run.known.add(nid)
                    run.nodes += 1
                continue
            nid = known[rnd.randrange(len(known))]
            if x < 0.55:
                v = [rnd.random() for _ in range(D)]
                rows, ver, _ = parse(c.execute_command(
                    "GRAPH.QUERY", G, f"MATCH (n) WHERE id(n) = {nid} SET n.e = vecf32({vec(v)}) RETURN id(n)"))
                op, eff = "update", len(rows) == 1
            elif x < 0.70:
                rows, ver, counts = parse(c.execute_command(
                    "GRAPH.QUERY", G, f"MATCH (n) WHERE id(n) = {nid} DELETE n"))
                op, eff = "delete", counts.get("Nodes deleted", 0) == 1
                if eff:
                    with run.lock:
                        run.known.discard(nid)
                        run.nodes -= 1
            elif x < 0.85:
                rows, ver, _ = parse(c.execute_command(
                    "GRAPH.QUERY", G, f"MATCH (n:V) WHERE id(n) = {nid} REMOVE n:V RETURN id(n)"))
                op, eff = "unlabel", len(rows) == 1
            else:
                rows, ver, _ = parse(c.execute_command(
                    "GRAPH.QUERY", G, f"MATCH (n) WHERE id(n) = {nid} AND NOT n:V SET n:V RETURN id(n)"))
                op, eff = "label", len(rows) == 1
            with run.lock:
                run.writes.append((ver, op, nid, eff))
        except redis.ResponseError as e:
            with run.lock:
                run.write_errors.append(str(e))


def reader(port, run, stop, seed):
    c = redis.Redis(port=port, decode_responses=True)
    rnd = random.Random(seed)
    while not stop.is_set():
        q = [rnd.random() for _ in range(D)]
        try:
            rows, ver, _ = parse(c.execute_command(
                "GRAPH.RO_QUERY", G,
                f"CALL db.idx.vector.queryNodes('V', 'e', 400, vecf32({vec(q)})) YIELD node RETURN id(node)"))
        except redis.ResponseError:
            with run.lock:
                run.read_errors += 1
            continue
        ids = [r[0] for r in rows]
        with run.lock:
            run.reads.append((ver, frozenset(ids), len(ids) != len(set(ids)), time.monotonic()))


def ddl(port, run, stop):
    c = redis.Redis(port=port, decode_responses=True)
    while not stop.wait(2.5):
        try:
            _, vd, _ = parse(c.execute_command("GRAPH.QUERY", G, "DROP VECTOR INDEX FOR (n:V) ON (n.e)"))
            _, vc, _ = parse(c.execute_command("GRAPH.QUERY", G, CREATE_INDEX))
            with run.lock:
                run.ddl.append((vd, vc))
        except redis.ResponseError as e:
            with run.lock:
                run.write_errors.append("ddl: " + str(e))


def ranges(vs):
    vs = sorted(vs)
    out = []
    for v in vs:
        if out and v <= out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [[a, b, sum(1 for x in vs if a <= x <= b)] for a, b in out]


def window_ms(vs, vtime):
    """SPIKE D7: the longest window a node was missed, in ms: first miss read to last miss read,
    versions within 20 of each other merged into one window (summary.py's rule)."""
    vs = sorted(vs)
    best, s0, e0 = 0.0, vs[0], vs[0]
    for v in vs[1:]:
        if v - e0 <= 20:
            e0 = v
        else:
            best = max(best, vtime[e0][1] - vtime[s0][0]); s0, e0 = v, v
    best = max(best, vtime[e0][1] - vtime[s0][0])
    return round(best * 1000, 1)


def replay(run, initial):
    """Check every read against the live set at its version."""
    writes = sorted(run.writes, key=lambda w: w[0])
    vers = [w[0] for w in writes if w[3]]
    if len(vers) != len(set(vers)):
        return {"error": "two effective writes at one version"}
    state = dict(initial)   # id -> has label V (present = exists)
    ever_deleted = set()
    reissued = 0
    by_version = {}
    reads = sorted(run.reads, key=lambda r: r[0])
    wi = 0
    bad = []
    checked = 0
    dup_reads = 0
    no_index = [0]
    miss_v, extra_v = {}, {}
    vtime = {}
    for ver, ids, dup, t in reads:
        a, b = vtime.get(ver, (t, t))
        vtime[ver] = (min(a, t), max(b, t))
        while wi < len(writes) and writes[wi][0] <= ver:
            _, op, nid, eff = writes[wi]
            wi += 1
            if not eff:
                continue
            if op == "create":
                if nid in ever_deleted:
                    reissued += 1
                state[nid] = True
            elif op == "delete":
                state.pop(nid, None)
                ever_deleted.add(nid)
            elif op == "unlabel":
                state[nid] = False
            elif op == "label":
                state[nid] = True
        live = frozenset(i for i, lab in state.items() if lab)
        if any(d <= ver < cr for d, cr in run.ddl):
            live = frozenset()   # the index was dropped at this version: KNN finds nothing
            no_index[0] += 1
        checked += 1
        dup_reads += dup
        if ids != live:
            for x in live - ids:
                miss_v.setdefault(x, set()).add(ver)
            for x in ids - live:
                extra_v.setdefault(x, set()).add(ver)
            if len(bad) < 10:
                bad.append({"version": ver, "live": len(live), "got": len(ids),
                            "missing": sorted(live - ids)[:10], "extra": sorted(ids - live)[:10]})
            else:
                bad.append(None)
    run.final_replayed = frozenset(i for i, lab in state.items() if lab)
    while wi < len(writes):
        _, op, nid, eff = writes[wi]
        wi += 1
        if eff:
            if op == "create" or op == "label":
                state[nid] = True
            elif op == "delete":
                state.pop(nid, None)
            elif op == "unlabel":
                state[nid] = False
    run.final_replayed = frozenset(i for i, lab in state.items() if lab)
    return {"reads_checked": checked, "reads_without_index": no_index[0], "ddl_cycles": len(run.ddl), "bad_reads": len(bad), "bad_examples": [b for b in bad if b],
            "dup_reads": dup_reads, "reissued_creates": reissued,
            "versions_read": len({r[0] for r in reads}),
            "missing_ranges": {x: ranges(v) for x, v in sorted(miss_v.items())},
            "missing_ms": {x: window_ms(v, vtime) for x, v in sorted(miss_v.items())},
            "extra_ranges": {x: ranges(v) for x, v in sorted(extra_v.items())},
            }


def main():
    port = int(sys.argv[1])
    secs = float(sys.argv[2])
    bug = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("-") else 0
    use_ddl = "--ddl" in sys.argv
    proc, c, log = start(port, bug)
    try:
        # 150 nodes before the index: CREATE INDEX builds main from them.
        rnd = random.Random(7)
        rows = ",".join(vec([rnd.random() for _ in range(D)]) for _ in range(150))
        c.execute_command("GRAPH.QUERY", G, f"UNWIND [{rows}] AS r CREATE (:V {{e: vecf32(r)}})")
        c.execute_command("GRAPH.QUERY", G, CREATE_INDEX)
        initial = {r[0]: True for r in c.execute_command("GRAPH.QUERY", G, "MATCH (n:V) RETURN id(n)")[1]}
        run = Run()
        run.known = set(initial)
        run.nodes = len(initial)
        c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
        c.execute_command("GRAPH.DEBUG", "MVCC_STATS", "RESET")
        stop = threading.Event()
        ths = [threading.Thread(target=writer, args=(port, run, stop, 100 + i)) for i in range(3)]
        ths += [threading.Thread(target=reader, args=(port, run, stop, 200 + i)) for i in range(3)]
        if use_ddl:
            ths.append(threading.Thread(target=ddl, args=(port, run, stop)))
        for t in ths:
            t.start()
        time.sleep(secs)
        stop.set()
        for t in ths:
            t.join()
        time.sleep(0.3)
        vs = kv(c.execute_command("GRAPH.DEBUG", "VSTATS"))
        ms = kv(c.execute_command("GRAPH.DEBUG", "MVCC_STATS"))
        out = replay(run, initial)
        # The oracle's own check: its final live set is the graph's.
        actual = frozenset(r[0] for r in c.execute_command("GRAPH.QUERY", G, "MATCH (n:V) RETURN id(n)")[1])
        out["oracle_final_ok"] = actual == run.final_replayed
        out["oracle_final_diff"] = [sorted(actual - run.final_replayed)[:10], sorted(run.final_replayed - actual)[:10]]
        out["final_live"] = len(actual)
        knn_now = frozenset(r[0] for r in c.execute_command("GRAPH.RO_QUERY", G,
            f"CALL db.idx.vector.queryNodes('V', 'e', 400, vecf32({vec([0.5] * D)})) YIELD node RETURN id(node)")[1])
        out["final_knn_missing"] = sorted(actual - knn_now)[:10]
        out["final_knn_extra"] = sorted(knn_now - actual)[:10]
        ops = {}
        for w in run.writes:
            k = w[1] + ("" if w[3] else "_noop")
            ops[k] = ops.get(k, 0) + 1
        out.update({
            "bug": bug, "ddl": use_ddl, "M": M, "dead_hops": os.environ.get("FALKORDB_VECTOR_DEAD", "1"), "seconds": secs, "settings": SETTINGS,
            "writes": ops, "write_errors": run.write_errors[:5], "n_write_errors": len(run.write_errors),
            "read_errors": run.read_errors,
            "counters": {k: vs.get(k) for k in ("m_started", "m_published", "m_discarded", "m_gone",
                                                 "rebases", "m_undone", "m_rebase_anomaly", "freezes",
                                                 "q_dups", "m_no_room", "m_stranded", "m_rescued",
                                                 "m_lost", "pub_rebase_n", "pub_plain_n",
                                                 "ns_pub_rebase", "ns_pub_rebase_max", "ns_pub_plain",
                                                 "ns_pub_plain_max", "ns_rebase", "ns_m_publish_gil",
                                                 "ns_m_publish_gil_max", "ns_m_total",
                                                 "g_room", "g_nearest", "g_evict", "g_failed",
                                                 "w_unmarked", "w_room", "w_evict", "w_failed", "w_dist",
                                                 "w_visited", "ns_w_cpu", "repass")},
            "mvcc": {k: v for k, v in ms.items() if "oncurrent" in k or "refused" in k.lower()},
        })
        out["pass"] = (out.get("bad_reads", 1) == 0 and out["oracle_final_ok"] and out.get("dup_reads", 1) == 0
                       and vs.get("m_undone", 1) == 0 and vs.get("m_rebase_anomaly", 1) == 0)
        print(json.dumps(out))
        return 0 if out["pass"] else 1
    finally:
        try:
            c.shutdown(nosave=True)
        except Exception:
            pass
        proc.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
