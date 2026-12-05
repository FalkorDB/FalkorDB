"""Extra probes: failed write leaves no trace; same-query delete+create; concurrent stress with in-query snapshot comparison."""
import os, sys, threading, time, random, re
import redis
from vlib import *
mode = sys.argv[1]; native = mode == "on"; PORT = int(os.environ.get("U1_PORT", "26921")) if native else 26412
proc, c = start_server(PORT, native)
base = read_f32(DATA + "base.bin", 1500)
g = "c5"
try:
    load(c, g, base[:300], list(range(300)))
    create_index(c, g, extra=", efRuntime: 400")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.1)
    def snap(cc):
        # one query, one version: KNN(k=all) ids vs MATCH ids
        r = cc.execute_command("GRAPH.RO_QUERY", g,
            "CALL db.idx.vector.queryNodes('V','e',100000,vecf32(%s)) YIELD node WITH collect(node.i) AS k "
            "MATCH (n:V) WHERE n.e IS NOT NULL WITH k, collect(n.i) AS m RETURN size(k), size(m), size([x IN k WHERE NOT x IN m]), size([x IN m WHERE NOT x IN k])" % vec(base[1499]))
        return r[1][0]
    print("initial snapshot (k,m,extra-in-knn,missing-in-knn):", snap(c))
    # 1 failed write
    try:
        q(c, g, f"CREATE (:V {{i: 777, e: vecf32({vec(base[400])})}}) WITH 1 AS x RETURN 1/0")
    except Exception as e:
        print("failed write error:", str(e)[:60])
    print("after failed write snapshot:", snap(c), " 777 in KNN:", 777 in [i for i, _ in knn(c, g, base[400], k=500)])
    # 2 delete + create in one query (id reuse), SET label dance
    q(c, g, f"MATCH (n:V {{i: 10}}) DELETE n CREATE (:V {{i: 888, e: vecf32({vec(base[401])})}})")
    print("after delete+create same query:", snap(c), " 10 in:", 10 in [i for i, _ in knn(c, g, base[10], k=500)], " 888 once:", [i for i, _ in knn(c, g, base[401], k=500)].count(888))
    q(c, g, "MATCH (n:V {i: 11}) REMOVE n:V SET n:W")
    q(c, g, "MATCH (n:W {i: 11}) REMOVE n:W SET n:V")
    print("after label remove/re-add in 2 writes:", snap(c), " 11 count:", [i for i, _ in knn(c, g, base[11], k=500)].count(11))
    # 3 stress
    stop = time.time() + 20
    errs = []; bad = []; counts = {"w": 0, "r": 0}
    nxt = [2000]; lock = threading.Lock()
    def writer(seed):
        cc = redis.Redis(port=PORT, decode_responses=True); rnd = random.Random(seed)
        while time.time() < stop:
            try:
                op = rnd.random()
                if op < .35:
                    with lock: i = nxt[0]; nxt[0] += 1
                    cc.execute_command("GRAPH.QUERY", g, f"CREATE (:V {{i: {i}, e: vecf32({vec(base[i % 1500])})}})")
                elif op < .6:
                    cc.execute_command("GRAPH.QUERY", g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 SET n.e = vecf32({vec(base[rnd.randrange(1500)])})")
                elif op < .8:
                    cc.execute_command("GRAPH.QUERY", g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 DELETE n")
                elif op < .9:
                    cc.execute_command("GRAPH.QUERY", g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 REMOVE n:V SET n:Z")
                else:
                    cc.execute_command("GRAPH.QUERY", g, f"MATCH (n:Z) WITH n LIMIT 1 REMOVE n:Z SET n:V")
                counts["w"] += 1
            except Exception as e:
                errs.append(str(e)[:100])
    def reader():
        cc = redis.Redis(port=PORT, decode_responses=True)
        while time.time() < stop:
            try:
                s = snap(cc); counts["r"] += 1
                if s[2] != 0 or s[3] != 0 or s[0] != s[1]:
                    bad.append(s)
            except Exception as e:
                errs.append("R " + str(e)[:100])
    ts = [threading.Thread(target=writer, args=(k,)) for k in range(4)] + [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(f"stress: {counts}, snapshot violations {len(bad)}, errors {len(errs)}")
    print("  sample violations:", bad[:5]); print("  sample errors:", errs[:3])
    print("final snapshot:", snap(c), stats(c).get("concurrent_publish_refused"), stats(c).get("stale_rerun"))
finally:
    guard_stats(c)
    _v = c.execute_command("GRAPH.DEBUG", "VSTATS"); _v = dict(zip(_v[::2], _v[1::2]))
    print("U1", {k: v for k, v in _v.items() if k.startswith("u1_") or k in ("reissues", "ghosts", "orphans_kept", "freezes", "m_published")})
    c.shutdown(nosave=True); proc.wait()
