"""SPIKE P0 (#4030): the native vector index through the real query path. Spike code, never merged.

Starts its own servers on non-default ports: one with FALKORDB_NATIVE_VECTOR=1 (the native index),
one without (RediSearch, the default). Data: the first 1,000 SIFT base vectors and 100 SIFT
queries from .handover/data, ground truth by brute force here.

    RELEASE=1 pytest tests/test_native_vector_spike.py -s
"""

import math
import os
import struct
import subprocess
import tempfile
import threading
import time

import pytest
import redis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "target", "release", "libfalkordb.dylib")
DATA = os.path.join(ROOT, ".handover", "data", "sift128_200000_")
N, NQ, D, K = 1000, 100, 128, 10
GRAPH = "vspike"


def read_f32(path, count):
    with open(path, "rb") as f:
        raw = f.read(count * D * 4)
    flat = struct.unpack(f"<{count * D}f", raw)
    return [list(flat[i * D:(i + 1) * D]) for i in range(count)]


BASE = read_f32(DATA + "base.bin", N)
QUERIES = read_f32(DATA + "query.bin", NQ)


def sq(a, b):
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def brute(q, live):
    return sorted(live, key=lambda i: sq(q, BASE_NOW[i]))[:K]


BASE_NOW = {i: v for i, v in enumerate(BASE)}


def start_server(port, native):
    env = dict(os.environ)
    env.pop("FALKORDB_NATIVE_VECTOR", None)
    if native:
        env["FALKORDB_NATIVE_VECTOR"] = "1"
    log = os.path.join(tempfile.gettempdir(), f"vspike-{port}.log")
    proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--logfile", log,
         "--loadmodule", TARGET, "THREAD_COUNT", "8"],
        env=env, stdout=subprocess.DEVNULL)
    conn = redis.Redis(port=port, decode_responses=True)
    for _ in range(100):
        try:
            conn.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    with open(log) as f:
        assert "Module 'graph' loaded" in f.read()
    return proc, conn


@pytest.fixture(scope="module")
def native():
    proc, conn = start_server(6412, True)
    yield conn
    # SPIKE W4: what the merges did over the module's tests (printed with -s).
    flat = conn.execute_command("GRAPH.DEBUG", "VSTATS")
    vs = dict(zip(flat[::2], flat[1::2]))
    print("\nW4 merges:", {k: vs[k] for k in ("m_started", "m_published", "m_discarded", "m_gone",
                                              "rebases", "m_undone", "freezes")})
    conn.shutdown(nosave=True)
    proc.wait()


@pytest.fixture(scope="module")
def redisearch():
    proc, conn = start_server(6413, False)
    yield conn
    conn.shutdown(nosave=True)
    proc.wait()


def vec(v):
    return "[" + ",".join(repr(x) for x in v) + "]"


def query(conn, q, ro=False):
    return conn.execute_command("GRAPH.RO_QUERY" if ro else "GRAPH.QUERY", GRAPH, q)


def create_nodes(conn, ids):
    rows = ",".join(f"[{i},{vec(BASE[i])}]" for i in ids)
    query(conn, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")


def knn(conn, q, k=K):
    res = query(conn, f"CALL db.idx.vector.queryNodes('V', 'e', {k}, vecf32({vec(q)})) "
                      f"YIELD node, score RETURN node.i, score", ro=True)
    return [(row[0], float(row[1])) for row in res[1]]


def stats(conn):
    flat = conn.execute_command("GRAPH.DEBUG", "MVCC_STATS")
    return dict(zip(flat[::2], flat[1::2]))


def create_index(conn):
    query(conn, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS "
                "{dimension: 128, similarityFunction: 'euclidean', M: 32, efConstruction: 200}")
    wait_operational(conn)


def wait_operational(conn):
    """SPIKE C1: the index is built on the builder pool after CREATE returns, as RediSearch's is
    populated: wait until db.indexes() says OPERATIONAL."""
    for _ in range(2000):
        rows = query(conn, "CALL db.indexes() YIELD status RETURN status", ro=True)[1]
        if all(r[0] == "OPERATIONAL" for r in rows):
            return
        time.sleep(0.01)
    raise AssertionError("index not operational")


def recall(conn, live):
    hits = 0
    for q in QUERIES:
        got = [i for i, _ in knn(conn, q)]
        hits += len(set(got) & set(brute(q, live)))
    return hits / (len(QUERIES) * K)


def test_knn_recall_delete_update(native):
    conn = native
    conn.delete(GRAPH)
    # half before the index (built in the DDL), half after (inserted by writes, 100 per query)
    for s in range(0, 500, 100):
        create_nodes(conn, range(s, s + 100))
    create_index(conn)
    for s in range(500, N, 100):
        create_nodes(conn, range(s, s + 100))
    live = set(range(N))

    r = recall(conn, live)
    print(f"\nrecall@10 (efRuntime default 10, L = max(10, k)) = {r:.4f}")
    assert r >= 0.95

    # exact distances, ascending, today's shape (L2, not squared)
    res = knn(conn, QUERIES[0])
    for i, score in res:
        assert math.isclose(score, math.sqrt(sq(QUERIES[0], BASE[i])), rel_tol=1e-4)
    assert [s for _, s in res] == sorted(s for _, s in res)

    # a deleted node disappears from the results
    top = res[0][0]
    top_id = query(conn, f"MATCH (n:V {{i: {top}}}) RETURN id(n)", ro=True)[1][0][0]
    query(conn, f"MATCH (n:V {{i: {top}}}) DELETE n")
    live.discard(top)
    after = knn(conn, QUERIES[0])
    assert top not in [i for i, _ in after]
    assert len(after) == K

    # the deleted node's id, reused by a new node, comes back once, as the new node: its old
    # slot stays dead although the store now holds a vector under that id
    new_id = query(conn, f"CREATE (n:V {{i: 7000, e: vecf32({vec(QUERIES[5])})}}) RETURN id(n)")[1][0][0]
    assert new_id == top_id
    BASE_NOW[7000] = QUERIES[5]
    live.add(7000)
    got = [i for i, _ in knn(conn, QUERIES[5])]
    assert got[0] == 7000 and got.count(7000) == 1 and len(set(got)) == K

    # an updated vector is found at its new place, and not at its old one
    moved = res[1][0]
    query(conn, f"MATCH (n:V {{i: {moved}}}) SET n.e = vecf32({vec(QUERIES[1])})")
    BASE_NOW[moved] = QUERIES[1]
    assert knn(conn, QUERIES[1])[0] == (moved, 0.0)
    assert [i for i, _ in knn(conn, QUERIES[1])].count(moved) == 1
    assert moved not in [i for i, _ in knn(conn, QUERIES[0])]

    # a removed label takes the node out too
    gone = after[1][0]
    query(conn, f"MATCH (n:V {{i: {gone}}}) REMOVE n:V")
    live.discard(gone)
    assert gone not in [i for i, _ in knn(conn, QUERIES[0])]

    r = recall(conn, live)
    print(f"recall@10 after 1 delete, 1 update, 1 label removal = {r:.4f}")
    assert r >= 0.95
    BASE_NOW[moved] = BASE[moved]


def test_reissue_and_update_across_graphs(native):
    """SPIKE W3b: the engine reuses a deleted node's id (lowest free first). With
    FALKORDB_VECTOR_F=100 the first 200 nodes sit in two frozen graphs and the rest in W, so this
    covers delete-then-reissue with the old record frozen and in W, an update whose old record is
    frozen, and an id that comes back on a node outside the index. Run it under
    FALKORDB_VECTOR_TOMB=0 and 1."""
    conn = native
    conn.delete(GRAPH)
    create_nodes(conn, range(0, 250))
    create_index(conn)
    live = set(range(250))

    def ident(i):
        return query(conn, f"MATCH (n {{i: {i}}}) RETURN id(n)", ro=True)[1][0][0]

    def check_all():
        got = [i for i, _ in knn(conn, [0.0] * D, k=len(live) + 20)]
        assert len(got) == len(set(got)), "a node returned twice"
        assert set(got) == live, f"missing {sorted(live - set(got))[:10]} extra {sorted(set(got) - live)[:10]}"

    check_all()
    # delete, then a new indexed node takes the id: old record frozen (i 10), then in W (i 220)
    for old, new, q in [(10, 8000, QUERIES[2]), (220, 8001, QUERIES[3])]:
        old_id = ident(old)
        query(conn, f"MATCH (n:V {{i: {old}}}) DELETE n")
        live.discard(old)
        check_all()
        new_id = query(conn, f"CREATE (n:V {{i: {new}, e: vecf32({vec(q)})}}) RETURN id(n)")[1][0][0]
        assert new_id == old_id, "the engine did not reuse the id"
        BASE_NOW[new] = q
        live.add(new)
        got = knn(conn, q)
        assert got[0] == (new, 0.0) and [i for i, _ in got].count(new) == 1
        assert old not in [i for i, _ in knn(conn, BASE[old])]
        check_all()
    # an update whose old record is frozen (i 150)
    query(conn, f"MATCH (n:V {{i: 150}}) SET n.e = vecf32({vec(QUERIES[4])})")
    BASE_NOW[150] = QUERIES[4]
    assert knn(conn, QUERIES[4])[0] == (150, 0.0)
    assert 150 not in [i for i, _ in knn(conn, BASE[150])]
    check_all()
    # delete, then the id comes back on a node without the label but with a vector in `e`
    old_id = ident(20)
    query(conn, "MATCH (n:V {i: 20}) DELETE n")
    live.discard(20)
    new_id = query(conn, f"CREATE (n:Other {{i: 8002, e: vecf32({vec(BASE[20])})}}) RETURN id(n)")[1][0][0]
    assert new_id == old_id
    got = [i for i, _ in knn(conn, BASE[20])]
    assert 8002 not in got and 20 not in got
    check_all()
    # every live node is found by its own vector
    for i in sorted(live):
        assert knn(conn, BASE_NOW[i], k=1)[0] == (i, 0.0), f"node {i} not found by its own vector"
    for i, v in [(8000, None), (8001, None), (150, BASE[150])]:
        if v is None:
            BASE_NOW.pop(i, None)
        else:
            BASE_NOW[i] = v


def calibrate(conn, prefix, target_s):
    n = 200
    while True:
        t = time.monotonic()
        query(conn, prefix(n), ro=True)
        took = time.monotonic() - t
        if took >= target_s / 4:
            return int(n * math.sqrt(target_s / took)), took
        n *= 2


def test_concurrent_writer(native):
    conn = native
    # the graph from the test above: native index only
    before = stats(conn)
    query(conn, f"CREATE (:V {{i: 5000, e: vecf32({vec(QUERIES[2])})}})")
    after = stats(conn)
    print(f"\nconcurrent_writer {before.get('concurrent_writer')} -> {after.get('concurrent_writer')}, "
          f"concurrent_publish {before.get('concurrent_publish')} -> {after.get('concurrent_publish')}")
    assert after["concurrent_writer"] == before["concurrent_writer"] + 1
    assert after["concurrent_publish"] == before["concurrent_publish"] + 1
    assert knn(conn, QUERIES[2])[0] == (5000, 0.0)

    # a write returns while a long KNN read runs; the read keeps its version
    def long_read(n):
        return (f"CALL db.idx.vector.queryNodes('V', 'e', 10, vecf32({vec(QUERIES[3])})) "
                f"YIELD node WITH count(node) AS c "
                f"UNWIND range(0, {n}) AS a UNWIND range(0, {n}) AS b "
                f"WITH c, a, b WHERE a + b < 0 OR (a = {n} AND b = {n}) RETURN c, count(a)")
    n, _ = calibrate(conn, long_read, 3.0)
    out = {}

    def reader():
        c = redis.Redis(port=6412, decode_responses=True)
        t = time.monotonic()
        out["res"] = c.execute_command("GRAPH.RO_QUERY", GRAPH, long_read(n))
        out["sec"] = time.monotonic() - t

    th = threading.Thread(target=reader)
    th.start()
    time.sleep(0.5)
    assert th.is_alive()
    t0 = time.monotonic()
    for j in range(5):
        query(conn, f"CREATE (:V {{i: {6000 + j}, e: vecf32({vec(QUERIES[4 + j])})}})")
    writes_sec = time.monotonic() - t0
    read_running = th.is_alive()
    found = [knn(conn, QUERIES[4 + j])[0] for j in range(5)]
    th.join()
    print(f"5 vector writes took {writes_sec:.3f}s beside a {out['sec']:.2f}s KNN read "
          f"(read still running: {read_running})")
    assert read_running
    assert writes_sec < out["sec"] / 3
    assert found == [(6000 + j, 0.0) for j in range(5)]
    assert out["res"][1][0] == [10, 1]


def test_concurrent_vector_writers_all_land(native):
    # Cypher writes to one graph go through one writer loop, so they come one after another:
    # each forks the W the previous one published and changes its own copy.
    conn = native
    before = stats(conn)
    ids = list(range(10000, 10040))
    errors = []

    def writer(chunk):
        c = redis.Redis(port=6412, decode_responses=True)
        try:
            for i in chunk:
                v = QUERIES[i % NQ][:]
                v[0] += i  # a vector of its own, far from the rest
                c.execute_command("GRAPH.QUERY", GRAPH,
                                  f"CREATE (:V {{i: {i}, e: vecf32({vec(v)})}})")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(ids[k::8],)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    after = stats(conn)
    refused = after.get("concurrent_publish_refused", 0) - before.get("concurrent_publish_refused", 0)
    reruns = after.get("stale_rerun", 0) - before.get("stale_rerun", 0)
    print(f"\n40 writes from 8 clients: concurrent_publish "
          f"+{after['concurrent_publish'] - before['concurrent_publish']}, "
          f"concurrent_publish_refused +{refused}, stale_rerun +{reruns}")
    assert after["concurrent_publish"] - before["concurrent_publish"] == len(ids)
    for i in ids:
        v = QUERIES[i % NQ][:]
        v[0] += i
        top = knn(conn, v, 2)
        assert top[0] == (i, 0.0) and top[1][0] != i


def test_overtaken_vector_write_runs_again(native):
    # an inline write (MULTI/EXEC, main thread, write lock) publishes while a slow vector write
    # runs beside the readers: the slow write's version, its W included, is refused at the
    # publish and the write runs again on the new W. Both inserts land, each once.
    conn = native
    n, _ = calibrate(conn, lambda n: "UNWIND range(0, %d) AS a UNWIND range(0, %d) AS b "
                                     "WITH a, b WHERE a + b < 0 RETURN count(a)" % (n, n), 1.5)
    slow = (f"CREATE (:V {{i: 20000, e: vecf32({vec(QUERIES[20])})}}) WITH 1 AS one "
            f"UNWIND range(0, {n}) AS a UNWIND range(0, {n}) AS b "
            f"WITH a, b WHERE a + b < 0 RETURN count(a)")
    before = stats(conn)
    th = threading.Thread(target=lambda: redis.Redis(port=6412).execute_command(
        "GRAPH.QUERY", GRAPH, slow))
    th.start()
    time.sleep(0.4)
    assert th.is_alive()
    pipe = conn.pipeline(transaction=True)
    pipe.execute_command("GRAPH.QUERY", GRAPH,
                         f"CREATE (:V {{i: 20001, e: vecf32({vec(QUERIES[21])})}})")
    pipe.execute()
    th.join()
    after = stats(conn)
    refused = after["concurrent_publish_refused"] - before["concurrent_publish_refused"]
    print(f"\nconcurrent_publish_refused +{refused}, stale_rerun "
          f"+{after['stale_rerun'] - before['stale_rerun']}")
    assert refused >= 1
    count = query(conn, "MATCH (n:V) WHERE n.i IN [20000, 20001] RETURN n.i, count(n) ORDER BY n.i",
                  ro=True)[1]
    assert count == [[20000, 1], [20001, 1]]
    for i, q in ((20000, QUERIES[20]), (20001, QUERIES[21])):
        got = knn(conn, q, 5)
        assert got[0] == (i, 0.0) and [g for g, _ in got].count(i) == 1


def test_label_added_then_index_dropped(native):
    conn = native
    # a node gains the indexed label: its vector goes in
    query(conn, f"CREATE (:X {{i: 30000, e: vecf32({vec(QUERIES[30])})}})")
    assert knn(conn, QUERIES[30])[0][0] != 30000
    query(conn, "MATCH (n:X {i: 30000}) SET n:V")
    assert knn(conn, QUERIES[30])[0] == (30000, 0.0)
    # DROP INDEX drops W; KNN finds nothing; writes stay concurrent
    query(conn, "DROP VECTOR INDEX FOR (n:V) ON (n.e)")
    try:
        res = knn(conn, QUERIES[30])
    except redis.ResponseError as e:
        res = str(e)
    print(f"\nKNN after DROP INDEX: {res!r}")
    assert res == [] or isinstance(res, str)
    before = stats(conn)
    query(conn, f"CREATE (:V {{i: 30001, e: vecf32({vec(QUERIES[31])})}})")
    assert stats(conn)["concurrent_writer"] == before["concurrent_writer"] + 1


def test_switch_off_keeps_redisearch(redisearch):
    # same binary, no switch: RediSearch serves the index, and a write is exclusive
    conn = redisearch
    conn.delete(GRAPH)
    create_nodes(conn, range(0, 200))
    create_index(conn)
    for _ in range(100):
        if query(conn, "CALL db.indexes() YIELD status RETURN status", ro=True)[1][0][0] == "OPERATIONAL":
            break
        time.sleep(0.05)
    before = stats(conn)
    create_nodes(conn, range(200, 300))
    after = stats(conn)
    print(f"\nRediSearch: concurrent_writer {before.get('concurrent_writer')} -> "
          f"{after.get('concurrent_writer')}")
    assert after["concurrent_writer"] == before["concurrent_writer"]
    got = [i for i, _ in knn(conn, QUERIES[0])]
    truth = sorted(range(300), key=lambda i: sq(QUERIES[0], BASE[i]))[:K]
    assert len(set(got) & set(truth)) >= 9
