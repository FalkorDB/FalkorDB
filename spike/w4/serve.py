"""W4 server cell (spike, never merged): write latency while a merge runs and while none does,
the merge publish's GIL hold, and writers' publish times with and without a rebase.

Main of 64k SIFT (built at CREATE INDEX), then one client inserts 1 vector per query (SIFT 64000
on); with F 4000 and K 2 a merge of 2 frozen graphs of 4k starts at the 8,000th insert. The
writer keeps writing through the merge. Each write's latency is classed by the merge windows the
server logs (GRAPH.DEBUG VMERGELOG, unix ns). One JSON line.

usage: serve.py <port> <merge threads> [tomb_pct] [writers]
"""
import json, os, statistics, struct, subprocess, sys, tempfile, threading, time
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry


def client(port):
    # No retries: a retried CREATE INDEX or write would run twice (redis-py 8 retries timeouts).
    return redis.Redis(port=port, decode_responses=True, socket_timeout=600,
                       retry=Retry(NoBackoff(), 0), protocol=2)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = os.environ.get("MODPATH") or os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(ROOT, ".handover", "data")
G = "g"
N_MAIN = 64000
F = 4000


def read_f32(name, d, count, skip=0):
    with open(os.path.join(DATA, name), "rb") as f:
        f.seek(skip * d * 4)
        flat = struct.unpack(f"<{count * d}f", f.read(count * d * 4))
    return [flat[i * d:(i + 1) * d] for i in range(count)]


def vec(v):
    return "[" + ",".join(repr(x) for x in v) + "]"


def start(port, threads):
    env = dict(os.environ)
    env.update({"FALKORDB_NATIVE_VECTOR": "1", "FALKORDB_VECTOR_TOMB": "1",
                "FALKORDB_VECTOR_F": str(F), "FALKORDB_VECTOR_MERGE_K": "2",
                "FALKORDB_VECTOR_MERGE_THREADS": str(threads),
                "FALKORDB_VECTOR_MERGE_TOMB_PERMILLE": "1000000"})
    log = os.path.join(tempfile.gettempdir(), f"w4s-{port}.log")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--logfile", log,
                             "--loadmodule", MOD, "THREAD_COUNT", "8"], env=env,
                            stdout=subprocess.DEVNULL)
    c = client(port)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    return proc, c


def q(c, s):
    return c.execute_command("GRAPH.QUERY", G, s)


def kv(flat):
    return dict(zip(flat[::2], flat[1::2]))


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main():
    port, threads = int(sys.argv[1]), int(sys.argv[2])
    tomb = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    writers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    base = read_f32("sift128_200000_base.bin", 128, N_MAIN + 16000)
    proc, c = start(port, threads)
    try:
        for s in range(0, N_MAIN, 500):
            rows = ",".join(vec(base[j]) for j in range(s, min(s + 500, N_MAIN)))
            q(c, f"UNWIND [{rows}] AS r CREATE (:V {{e: vecf32(r)}})")
        t = time.time()
        q(c, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, "
             "similarityFunction: 'euclidean', M: 32, efConstruction: 200}")
        build_s = time.time() - t
        c.execute_command("GRAPH.DEBUG", "VSTATS", "RESET")
        lat = []   # (t_send_ns, t_recv_ns)
        lock = threading.Lock()
        n_writes = 14000
        # tombstones: delete tomb% of main spread over the two frozen graphs' windows
        dels = N_MAIN * tomb // 100
        del_every = (2 * F) // dels if dels else 0

        def run(w):
            cw = client(port)
            mine = []
            for i in range(w, n_writes, writers):
                if del_every and i < 2 * F and i % del_every == 0:
                    cw.execute_command("GRAPH.QUERY", G, f"MATCH (n:V) WHERE id(n) = {(i // del_every) * 7 % N_MAIN} DELETE n")
                v = base[N_MAIN + i]
                t0 = time.time_ns()
                cw.execute_command("GRAPH.QUERY", G, f"CREATE (:V {{e: vecf32({vec(v)})}})")
                mine.append((t0, time.time_ns()))
            with lock:
                lat.extend(mine)

        up0 = os.getloadavg()
        ths = [threading.Thread(target=run, args=(w,)) for w in range(writers)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        # let a merge that is still running finish
        for _ in range(600):
            vs = kv(c.execute_command("GRAPH.DEBUG", "VSTATS"))
            if vs["m_started"] == vs["m_published"] + vs["m_discarded"] + vs["m_gone"]:
                break
            time.sleep(0.05)
        up1 = os.getloadavg()
        vs = kv(c.execute_command("GRAPH.DEBUG", "VSTATS"))
        log = c.execute_command("GRAPH.DEBUG", "VMERGELOG")
        windows = [(log[i], log[i + 1], log[i + 2]) for i in range(0, len(log), 3)]
        during, outside = [], []
        for t0, t1 in lat:
            ms = (t1 - t0) / 1e6
            if any(t0 < b and t1 > a for a, b, _ in windows):
                during.append(ms)
            else:
                outside.append(ms)
        n_pub = vs["m_published"] + vs["m_discarded"] + vs["m_gone"]
        out = {
            "merge_threads": threads, "tomb_pct": tomb, "writers": writers, "main": N_MAIN, "F": F,
            "build_main_s": round(build_s, 2), "writes": len(lat),
            "merges": [{"wall_ms": round((b - a) / 1e6, 1), "published": p} for a, b, p in windows],
            "write_ms_during_merge": {"n": len(during), "p50": pct(during, 50), "p99": pct(during, 99),
                                      "max": max(during) if during else None},
            "write_ms_no_merge": {"n": len(outside), "p50": pct(outside, 50), "p99": pct(outside, 99),
                                  "max": max(outside) if outside else None},
            "merge_publish_gil_ms": {"mean": vs["ns_m_publish_gil"] / max(n_pub, 1) / 1e6,
                                     "max": vs["ns_m_publish_gil_max"] / 1e6},
            "writer_publish_ms": {
                "rebase": {"n": vs["pub_rebase_n"],
                           "mean": vs["ns_pub_rebase"] / max(vs["pub_rebase_n"], 1) / 1e6,
                           "max": vs["ns_pub_rebase_max"] / 1e6},
                "plain": {"n": vs["pub_plain_n"],
                          "mean": vs["ns_pub_plain"] / max(vs["pub_plain_n"], 1) / 1e6,
                          "max": vs["ns_pub_plain_max"] / 1e6}},
            "rebase_ns_total": vs["ns_rebase"],
            "merge_split_ms": {k: vs[k] / 1e6 for k in ("ns_m_delete", "ns_m_search", "ns_m_back",
                                                         "ns_m_apply", "ns_m_entry", "ns_m_total")},
            "counters": {k: vs[k] for k in ("m_started", "m_published", "m_discarded", "m_gone",
                                             "rebases", "m_blocks_copied", "m_deleted", "m_inserted",
                                             "m_repruned", "m_stranded", "m_rescued", "m_lost",
                                             "freezes", "m_undone")},
            "loadavg": [up0, up1],
        }
        print(json.dumps(out))
    finally:
        try:
            c.shutdown(nosave=True)
        except Exception:
            pass
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
