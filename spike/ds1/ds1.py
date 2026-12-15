"""DS1 (#4030): the merge's delete step in chunks. M1's driver (spike/m1/m1.py) with arms by chunk
size and merge threads, on the Mac.

  ds1.py run ARM NMAIN TAG    as M1: fresh server, NMAIN vectors, CREATE VECTOR INDEX (C1's batched
                              build on M1_BUILD_THREADS), merges held; cell 1 inserts only (8,192),
                              cell 2 5% deletes + 12,288 inserts. Merges on the arm's thread count.
ARM: A1 (as built, 1 thread), K20k1 (chunks of 20,000), K5k1 (5,000), A4, K20k4 (4 threads).
Every arm: FALKORDB_VECTOR_DELSTEP=A, FALKORDB_VECTOR_DELETE_CHUNK=chunk (0 = as built).
Rows to out/rows.jsonl (with the load average at each merge's start and end).
"""
import json, os, subprocess, sys, threading, time
import numpy as np
import psutil
import redis

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SO = os.environ.get("DS1_SO", "/private/tmp/claude-501/s/569783219485/scratchpad/libfalkordb_ds1.dylib")
DATA = os.environ.get("M1_DATA", "/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/.handover/data/sift128_200000_base.bin")
# M1_BUILD_THREADS > 1: CREATE VECTOR INDEX by C1's batched build on that many threads (faster at 1M).
BUILD_THREADS = int(os.environ.get("M1_BUILD_THREADS", "0"))
# arm: (port, chunk, merge threads)
ARMS = {"A1": (26921, 0, 1), "K20k1": (26922, 20000, 1), "K5k1": (26923, 5000, 1),
        "A4": (26924, 0, 4), "K20k4": (26925, 20000, 4)}
PORT_OFF = int(os.environ.get("M1_PORT_OFF", "0"))
ENV = {"FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1", "FALKORDB_VECTOR_DUP": "1",
       "FALKORDB_VECTOR_DEAD": "1", "FALKORDB_VECTOR_WALK": "1", "FALKORDB_VECTOR_MERGE": "1",
       "FALKORDB_VECTOR_F": "4096", "FALKORDB_VECTOR_GUARD": "2", "FALKORDB_VECTOR_W_LBUILD": "64"}
PAUSE_MS = int(os.environ.get("M1_PAUSE_MS", "3000"))
# DS1_FAST_DELETE=1: delete by id seek (round 2), not M1's IN-list scan.
FAST_DELETE = os.environ.get("DS1_FAST_DELETE") == "1"
G = "ds1"
INDEX = ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
         "similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
PH = {1: "start", 2: "delete lists", 3: "deletes applied", 4: "inserted", 5: "end of merge",
      6: "returned", 7: "published"}


def rec(**row):
    row = dict(t=time.strftime("%H:%M:%S"), **row)
    print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def vec(v):
    return "[" + ",".join(f"{x:.1f}" for x in v) + "]"


def base():
    return np.fromfile(DATA, dtype=np.float32).reshape(-1, 128)


def vstats(c):
    flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
    return dict(zip(flat[::2], flat[1::2]))


def mem(c, pid):
    i = c.info("memory")
    return {"used": i["used_memory"], "rss_info": i["used_memory_rss"],
            "rss": psutil.Process(pid).memory_info().rss, "peak": i["used_memory_peak"]}


def start(arm):
    port, chunk, _ = ARMS[arm]
    port += PORT_OFF
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(ENV)
    env["FALKORDB_VECTOR_DELSTEP"] = "A"
    env["FALKORDB_VECTOR_DELETE_CHUNK"] = str(chunk)
    env["FALKORDB_VECTOR_M1_PAUSE_MS"] = str(PAUSE_MS)
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(OUT, f"{arm}.log"), "--loadmodule", SO, "THREAD_COUNT", "8"]
    err = open(os.path.join(OUT, f"{arm}.err"), "a")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None, protocol=2)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    return p, c


def stop(p, c):
    try:
        c.shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    p.wait(30)


def unwind(c, B, idx, batch):
    for s in range(0, len(idx), batch):
        rows = ",".join(f"[{int(j)},{vec(B[j])}]" for j in idx[s:s + batch])
        c.execute_command("GRAPH.QUERY", G, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")


def settle(c, pid, secs=3.0):
    xs = []
    t = time.time()
    while time.time() - t < secs:
        xs.append(mem(c, pid))
        time.sleep(0.1)
    return {k: int(np.median([x[k] for x in xs])) for k in ("used", "rss", "rss_info")}


def merge_cell(c, pid, tag, trigger_vec, k=2):
    """Start the held merge with one write, sample memory until it publishes, settle after."""
    before = settle(c, pid)
    load_start = os.getloadavg()
    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
    cs = redis.Redis(port=c.connection_pool.connection_kwargs["port"], decode_responses=True,
                     socket_timeout=None, protocol=2)
    samples, run = [], [True]

    def sampler():
        while run[0]:
            m = mem(cs, pid)
            m["ts"] = time.time()
            samples.append(m)
            time.sleep(0.05)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    time.sleep(0.5)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "K", k)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "TOMB", 50)
    c.execute_command("GRAPH.QUERY", G, f"CREATE (:V {{i: -1, e: vecf32({vec(trigger_vec)})}})")
    while True:
        st = vstats(c)
        if st["m_published"] + st["m_discarded"] + st["m_gone"] > 0:
            break
        time.sleep(0.2)
    time.sleep(3.0)
    run[0] = False
    th.join()
    c.execute_command("GRAPH.DEBUG", "VMERGE", "K", 1000)
    c.execute_command("GRAPH.DEBUG", "VMERGE", "TOMB", 1000)
    load_end = os.getloadavg()
    after = settle(c, pid)
    st = vstats(c)
    flat = c.execute_command("GRAPH.DEBUG", "VM1LOG")
    log = [flat[i:i + 10] for i in range(0, len(flat), 10)]
    mlog = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
    t0 = mlog[0] / 1e9
    # Memory in each pause: the median of the samples inside it.
    phases = []
    for row in log:
        ph, ts = row[0], row[1] / 1e9
        if ph == 7:
            win = [s for s in samples if ts + 0.3 <= s["ts"] <= ts + 2.5]
        else:
            win = [s for s in samples if ts + 0.15 <= s["ts"] <= ts + PAUSE_MS / 1000 - 0.1]
        m = {k: int(np.median([s[k] for s in win])) if win else None for k in ("used", "rss")}
        phases.append(dict(phase=ph, name=PH.get(ph), t=round(ts - t0, 2), n=len(win),
                           used=m["used"], rss=m["rss"],
                           blocks_shared=row[2], blocks_copied=row[3], blocks_new=row[4],
                           b_copied=row[5], b_new=row[6], indeg_pages=row[7], b_indeg=row[8],
                           b_m2_recs=row[9]))
    during = [s for s in samples if t0 <= s["ts"] <= mlog[1] / 1e9 + 0.5]
    pk_used = max(during, key=lambda s: s["used"]) if during else None
    pk_rss = max(during, key=lambda s: s["rss"]) if during else None
    keys = [k for k in st if k.startswith("m1_") or k.startswith("ds1_")] + ["m_no_room", "m_stranded",
        "m_rescued", "m_lost", 
        "m_deleted", "m_inserted", "m_repruned", "m_blocks_copied", "ns_m_total", "ns_m_delete",
        "ns_m_search", "m_published", "freezes", "rounds"]
    rec(phase="merge", tag=tag, before=before, after=after, load_start=load_start, load_end=load_end,
        peak_used=pk_used and pk_used["used"], peak_used_t=pk_used and round(pk_used["ts"] - t0, 2),
        peak_rss=pk_rss and pk_rss["rss"], peak_rss_t=pk_rss and round(pk_rss["ts"] - t0, 2),
        merge_wall_s=round((mlog[1] - mlog[0]) / 1e9, 2), phases=phases,
        stats={k: st.get(k) for k in keys})
    json.dump(samples, open(os.path.join(OUT, f"{tag}_samples.json"), "w"))
    c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")


def wait_frozen(c, want):
    for _ in range(200):
        st = vstats(c)
        if st["freezes"] >= want:
            return st["freezes"]
        time.sleep(0.1)
    return vstats(c)["freezes"]


def cmd_run(arm, nmain, tag):
    B = base()
    p, c = start(arm)
    pid = p.pid
    try:
        t = time.time()
        unwind(c, B, np.arange(nmain), 1000)
        rec(phase="load", tag=tag, n=nmain, s=round(time.time() - t, 1), mem=settle(c, pid, 1))
        c.execute_command("GRAPH.DEBUG", "VMERGE", "K", 1000)
        c.execute_command("GRAPH.DEBUG", "VMERGE", "TOMB", 1000)
        if BUILD_THREADS > 1:
            c.execute_command("GRAPH.DEBUG", "VBUILD", "BATCHED", 1)
            c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", BUILD_THREADS)
        t = time.time()
        c.execute_command("GRAPH.QUERY", G, INDEX)
        while "OPERATIONAL" not in str(c.execute_command("GRAPH.RO_QUERY", G, "CALL db.indexes()")[1]):
            time.sleep(0.5)
        c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", ARMS[arm][2])
        rec(phase="index", tag=tag, s=round(time.time() - t, 1), mem=settle(c, pid),
            build_threads=BUILD_THREADS, merge_threads=ARMS[arm][2], chunk=ARMS[arm][1])
        nxt = nmain
        # cell 1: inserts only, 2 frozen graphs of 4,096 (UNWINDs of 64, so W freezes at 4,096)
        c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
        unwind(c, B, np.arange(nxt, nxt + 8192), 64)
        nxt += 8192
        fz = wait_frozen(c, 2)
        rec(phase="frozen", tag=tag, cell="ins", freezes=fz, mem=settle(c, pid))
        merge_cell(c, pid, f"{tag}_ins", B[nxt])
        nxt += 1
        # cell 2: deletes + 12,288 inserts (the unused vectors, then deleted nodes' vectors)
        unused = np.arange(nxt, len(B))
        live = nmain + 8193
        d = max(12288 - len(unused), round(0.05 * live))
        unused = unused[:max(0, 12288 - d)]
        rng = np.random.default_rng(4030)
        dead = np.sort(rng.choice(nmain, d, replace=False))
        for s in range(0, d, 1000):
            ids = ",".join(str(int(x)) for x in dead[s:s + 1000])
            if FAST_DELETE:
                # The same set, by id seek (M1's IN list scans every node per batch: ~8 min at 1M).
                c.execute_command("GRAPH.QUERY", G, f"UNWIND [{ids}] AS i MATCH (n:V) WHERE id(n) = i DELETE n")
            else:
                c.execute_command("GRAPH.QUERY", G, f"MATCH (n:V) WHERE id(n) IN [{ids}] DELETE n")
        rec(phase="deleted", tag=tag, deleted=int(d), live_before=live, share=round(d / live, 4),
            mem=settle(c, pid, 1))
        c.execute_command("GRAPH.DEBUG", "VSTATS", "reset")
        ins = np.concatenate([unused, dead])[:12288]
        unwind(c, B, ins, 64)
        fz = wait_frozen(c, 3)
        rec(phase="frozen", tag=tag, cell="del", freezes=fz, inserts=len(ins), mem=settle(c, pid))
        merge_cell(c, pid, f"{tag}_del", B[int(dead[0])])
        rec(phase="end", tag=tag, mem=settle(c, pid),
            memory_stats=c.execute_command("MEMORY", "STATS")[:40])
    finally:
        stop(p, c)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
