"""Bisect the KNN(k=all) shortfall: single client, random ops from a subset, unique vectors (SIFT base[0..1499] reused only with noise)."""
import sys, time, random
from vlib import *
ops = sys.argv[2].split(","); mode = sys.argv[1]; native = mode == "on"
proc, c = start_server(26411 if native else 26412, native)
base = read_f32(DATA + "base.bin", 1500)
g = "c8"; rnd = random.Random(1)
def noisy(i): return [x + rnd.random() for x in base[i % 1500]]
def full(tag):
    live = q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN count(n)", ro=True)[1][0][0]
    got = len(knn(c, g, base[1499], k=100000))
    print(f"{tag}: live={live} KNN(k=all) rows={got}  {'OK' if got == live else 'MISSING %d' % (live - got)}")
try:
    load(c, g, base[:300], list(range(300)))
    create_index(c, g, extra=", efRuntime: 400")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.1)
    nxt = 2000
    for step in range(1, 3001):
        op = rnd.choice(ops)
        if op == "create":
            q(c, g, f"CREATE (:V {{i: {nxt}, e: vecf32({vec(noisy(nxt))})}})"); nxt += 1
        elif op == "update":
            q(c, g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 SET n.e = vecf32({vec(noisy(step))})")
        elif op == "delete":
            q(c, g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 DELETE n")
        elif op == "label":
            q(c, g, f"MATCH (n:V) WITH n ORDER BY n.i SKIP {rnd.randrange(250)} LIMIT 1 REMOVE n:V SET n:Z")
            q(c, g, "MATCH (n:Z) WITH n LIMIT 1 REMOVE n:Z SET n:V")
        if step % 750 == 0: full(f"{mode} ops={ops} step {step}")
    rows = q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN n.i, n.e", ro=True)[1]
    miss = 0
    for i, e in rows:
        v = [float(x) for x in e.strip('[]<>').split(',')] if isinstance(e, str) else e
        got = knn(c, g, v, k=1)
        if not got or got[0][0] != i and got[0][1] > 1e-6: miss += 1
    print(f"self-query (own vector, k=1, efRuntime 400): {miss} of {len(rows)} live nodes not found")
finally:
    c.shutdown(nosave=True); proc.wait()
