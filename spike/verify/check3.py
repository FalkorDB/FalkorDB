import sys, threading, time, math, re
import redis
from vlib import *

mode = sys.argv[1]; which = sys.argv[2:] or ["a", "b", "c", "d"]
native = mode == "on"
PORT = 26411 if native else 26412
proc, c = start_server(PORT, native)
base = read_f32(DATA + "base.bin", 1200); qs = read_f32(DATA + "query.bin", 60)
N = 1000


def fresh(g, n=N):
    c.delete(g)
    load(c, g, base[:n // 2], list(range(n // 2)))
    create_index(c, g, extra=", efRuntime: 400")
    load(c, g, base[n // 2:n], list(range(n // 2, n)))


def calibrate(g, make, target):
    n = 100
    while True:
        t = time.monotonic(); q(c, g, make(n), ro=True); took = time.monotonic() - t
        if took >= target / 4:
            return int(n * math.sqrt(target / took))
        n *= 2


SLOW = "UNWIND range(0,%d) AS a UNWIND range(0,%d) AS b WITH a,b WHERE a+b<0 OR (a=%d AND b=%d)"


def slow(n): return SLOW % (n, n, n, n)


def total_live(g):
    return q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN count(n)", ro=True)[1][0][0]


try:
    if "a" in which:
        print("== 3a version isolation, mode", mode)
        for variant in ("insert-nearer", "delete-top1", "move-top1-away"):
          for order in ("slow-then-knn", "knn-then-slow"):
            g = f"c3a_{variant}_{order}"; fresh(g)
            Q = qs[0]
            nn = knn(c, g, Q)  # before
            top = nn[0][0]
            far = [x + 5000 for x in base[0]]
            w = {"insert-nearer": f"CREATE (:V {{i: 99999, e: vecf32({vec(Q)})}})",
                 "delete-top1": f"MATCH (n:V {{i: {top}}}) DELETE n",
                 "move-top1-away": f"MATCH (n:V {{i: {top}}}) SET n.e = vecf32({vec(far)})"}[variant]
            if order == "slow-then-knn":
                mk = lambda n: (slow(n) + f" WITH count(a) AS cnt CALL db.idx.vector.queryNodes('V','e',10,vecf32({vec(Q)})) "
                                          f"YIELD node RETURN cnt, collect(node.i)")
            else:
                mk = lambda n: (f"CALL db.idx.vector.queryNodes('V','e',10,vecf32({vec(Q)})) YIELD node WITH collect(node.i) AS ids "
                                f"UNWIND range(0,{n}) AS a UNWIND range(0,{n}) AS b WITH ids,a,b WHERE a+b<0 OR (a={n} AND b={n}) "
                                f"WITH ids, count(a) AS cnt RETURN cnt, ids")
            n = calibrate(g, mk, 3.0)
            out = {}
            def reader():
                cc = redis.Redis(port=PORT, decode_responses=True)
                t = time.monotonic(); out["res"] = cc.execute_command("GRAPH.RO_QUERY", g, mk(n)); out["sec"] = time.monotonic() - t
            th = threading.Thread(target=reader); th.start(); time.sleep(0.6)
            alive = th.is_alive()
            t0 = time.monotonic(); q(c, g, w); wsec = time.monotonic() - t0
            still = th.is_alive()
            after = knn(c, g, Q)
            th.join()
            rd = [int(x) for x in re.findall(r"\d+", str(out["res"][1][0][1]))]
            same = rd == [i for i, _ in nn]
            print(f"{variant}/{order}: read {out['sec']:.2f}s alive@0.6s={alive}; write {wsec:.2f}s, read still running after write={still}; "
                  f"read==pre-write KNN: {same}; after-write KNN first={after[0][0]} (top1 was {top})" + ("" if same else f"  MISMATCH read={rd}"))
    if "b" in which:
        print("== 3b overtaken write, mode", mode)
        for variant in ("create", "update", "delete"):
            g = f"c3b_{variant}"; fresh(g, 400)
            nn = calibrate(g, lambda n: slow(n) + " RETURN count(a)", 1.5)
            if variant == "create":
                w = f"CREATE (:V {{i: 20000, e: vecf32({vec(qs[20])})}})"
            elif variant == "update":
                w = f"MATCH (n:V {{i: 5}}) SET n.e = vecf32({vec(qs[20])})"
            else:
                w = "MATCH (n:V {i: 5}) DELETE n"
            slowq = w + f" WITH 1 AS one " + slow(nn) + " RETURN count(a)"
            before = stats(c)
            th = threading.Thread(target=lambda: redis.Redis(port=PORT).execute_command("GRAPH.QUERY", g, slowq))
            th.start(); time.sleep(0.4)
            alive = th.is_alive()
            pipe = c.pipeline(transaction=True)
            pipe.execute_command("GRAPH.QUERY", g, f"CREATE (:V {{i: 20001, e: vecf32({vec(qs[21])})}})"); pipe.execute()
            th.join(); after = stats(c)
            d = lambda k: after.get(k, 0) - before.get(k, 0)
            tot = total_live(g)
            res = knn(c, g, qs[0], k=tot + 50)
            ids = [i for i, _ in res]
            once = {i: ids.count(i) for i in (20000, 20001, 5)}
            print(f"{variant}: slow alive@0.4s={alive}; refused+{d('concurrent_publish_refused')} stale_rerun+{d('stale_rerun')} "
                  f"concurrent_writer+{d('concurrent_writer')} locked_escalation+{d('locked_escalation')}")
            print(f"  live labelled with vector={tot}; KNN(k=tot+50) returned {len(res)} rows, {len(set(ids))} distinct; counts {once}")
            node_ids = sorted(r[0] for r in q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN n.i", ro=True)[1])
            print(f"  result id set == live set: {sorted(set(ids)) == node_ids}")
    if "c" in which:
        print("== 3c native vs RediSearch counters, mode", mode)
        g = "c3c"; fresh(g, 300)
        before = stats(c)
        q(c, g, f"CREATE (:V {{i: 5000, e: vecf32({vec(qs[1])})}})")
        for j in range(5): knn(c, g, qs[j])
        after = stats(c)
        for k in ("concurrent_writer", "concurrent_publish", "locked_escalation", "v0_native_knn", "v0_redisearch_knn"):
            print(f"  {k}: {before.get(k)} -> {after.get(k)}")
        print("  KNN after write first:", knn(c, g, qs[1])[0])
        print("  FT._LIST:", end=" ")
        try: print(c.execute_command("FT._LIST"))
        except Exception as e: print("err", e)
        print("  db.indexes:", q(c, g, "CALL db.indexes()", ro=True)[1])
    if "d" in which:
        print("== 3d edge inputs, mode", mode)
        g = "c3d"; fresh(g, 200)
        X = base[300]
        stmts = [
            ("wrong dim 3", "CREATE (:V {i: 1001, e: vecf32([1,2,3])})"),
            ("null vector", "CREATE (:V {i: 1002, e: null})"),
            ("missing attr", "CREATE (:V {i: 1003})"),
            ("string value", "CREATE (:V {i: 1004, e: 'hello'})"),
            ("int value", "CREATE (:V {i: 1005, e: 5})"),
            ("plain list value", "CREATE (:V {i: 1006, e: [1.0,2.0,3.0]})"),
            ("create ok", f"CREATE (:V {{i: 1007, e: vecf32({vec(X)})}})"),
            ("SET same twice (1)", f"MATCH (n:V {{i: 1007}}) SET n.e = vecf32({vec(X)})"),
            ("SET same twice (2)", f"MATCH (n:V {{i: 1007}}) SET n.e = vecf32({vec(X)})"),
            ("SET twice in one query", f"MATCH (n:V {{i: 1007}}) SET n.e = vecf32({vec(X)}) SET n.e = vecf32({vec(X)})"),
            ("SET to wrong dim", "MATCH (n:V {i: 3}) SET n.e = vecf32([1,2,3])"),
            ("SET to null", "MATCH (n:V {i: 4}) SET n.e = null"),
            ("SET to string", "MATCH (n:V {i: 5}) SET n.e = 'x'"),
            ("REMOVE attr", "MATCH (n:V {i: 6}) REMOVE n.e"),
        ]
        for name, s in stmts:
            try:
                r = q(c, g, s); out = "ok"
            except Exception as e:
                out = "ERR " + str(e)[:90]
            print(f"  {name}: {out}")
        tot = total_live(g)
        res = knn(c, g, X, k=500)
        ids = [i for i, _ in res]
        labelled = sorted(r[0] for r in q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL AND n.i >= 1000 OR n.i IN [3,4,5,6] RETURN n.i", ro=True)[1])
        print(f"  KNN(k=500) rows={len(res)}, distinct={len(set(ids))}; node 1007 count={ids.count(1007)}; present among special ids: {sorted(i for i in ids if i >= 1000 or i in (3,4,5,6))}")
        print(f"  nodes with non-null e attribute among specials: {labelled}")
        print(f"  KNN(X)[0]={res[0] if res else None}")
        print("  server alive:", c.ping())
finally:
    if native:
        _v = c.execute_command('GRAPH.DEBUG', 'VSTATS'); print('VSTATS freezes =', dict(zip(_v[::2], _v[1::2]))['freezes'])
    c.shutdown(nosave=True); proc.wait()
