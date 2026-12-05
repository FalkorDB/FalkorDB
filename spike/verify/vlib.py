"""V0 verification helpers (spike, never merged). Own servers on ports 26411 (native) / 26412 (RediSearch)."""
import math, os, struct, subprocess, tempfile, time
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARGET = os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(ROOT, ".handover", "data", "sift128_200000_")
D = 128


def read_f32(path, count, skip=0):
    with open(path, "rb") as f:
        f.seek(skip * D * 4)
        raw = f.read(count * D * 4)
    flat = struct.unpack(f"<{count * D}f", raw)
    return [list(flat[i * D:(i + 1) * D]) for i in range(count)]


def vec(v):
    return "[" + ",".join(repr(x) for x in v) + "]"


def start_server(port, native):
    env = dict(os.environ)
    env.pop("FALKORDB_NATIVE_VECTOR", None)
    if native:
        env["FALKORDB_NATIVE_VECTOR"] = "1"
    log = os.path.join(tempfile.gettempdir(), f"v0-{port}.log")
    if os.path.exists(log):
        os.remove(log)
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--logfile", log,
                             "--loadmodule", TARGET, "THREAD_COUNT", "8"], env=env, stdout=subprocess.DEVNULL)
    conn = redis.Redis(port=port, decode_responses=True)
    for _ in range(200):
        try:
            conn.ping(); break
        except redis.ConnectionError:
            time.sleep(0.05)
    assert "Module 'graph' loaded" in open(log).read()
    return proc, conn


def q(conn, g, s, ro=False):
    return conn.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", g, s)


def stats(conn):
    flat = conn.execute_command("GRAPH.DEBUG", "MVCC_STATS")
    return dict(zip(flat[::2], flat[1::2]))


def create_index(conn, g, label="V", attr="e", extra=""):
    r = q(conn, g, f"CREATE VECTOR INDEX FOR (n:{label}) ON (n.{attr}) OPTIONS "
                   f"{{dimension: {D}, similarityFunction: 'euclidean', M: 32, efConstruction: 200{extra}}}")
    # SPIKE C1: the build runs after CREATE returns; wait for it, as for RediSearch's populate.
    for _ in range(2000):
        rows = q(conn, g, "CALL db.indexes() YIELD status RETURN status", ro=True)[1]
        if all(row[0] == "OPERATIONAL" for row in rows):
            break
        time.sleep(0.01)
    return r


def load(conn, g, vecs, ids, label="V", batch=250):
    for s in range(0, len(ids), batch):
        rows = ",".join(f"[{ids[j]},{vec(vecs[j])}]" for j in range(s, min(s + batch, len(ids))))
        q(conn, g, f"UNWIND [{rows}] AS r CREATE (:{label} {{i: r[0], e: vecf32(r[1])}})")


def knn(conn, g, qv, k=10, label="V", attr="e", ro=True):
    res = q(conn, g, f"CALL db.idx.vector.queryNodes('{label}', '{attr}', {k}, vecf32({vec(qv)})) "
                      f"YIELD node, score RETURN node.i, score", ro=ro)
    return [(r[0], float(r[1])) for r in res[1]]


def brute(conn, g, qv, k=10, label="V"):
    res = q(conn, g, f"MATCH (n:{label}) WITH n, vec.euclideanDistance(n.e, vecf32({vec(qv)})) AS d "
                      f"RETURN n.i, d ORDER BY d LIMIT {k}", ro=True)
    return [(r[0], float(r[1])) for r in res[1]]


def guard_stats(c):
    """SPIKE D2: the writer guard's counters by path."""
    try:
        flat = c.execute_command("GRAPH.DEBUG", "VSTATS")
        st = dict(zip(flat[::2], flat[1::2]))
        print("GUARD", {k: st.get(k) for k in ("g_room", "g_nearest", "g_evict", "g_failed")}, flush=True)
    except Exception as e:
        print("GUARD error", e)
