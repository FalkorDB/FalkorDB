"""C1: DROP while the build runs, then CREATE again while the first build is still running.
The first build must not install into the second index (identity check: discarded or gone),
the second must publish, and KNN must then answer right. 20k nodes, build delay 3 s.

  dropmid.py <port>
"""
import os, subprocess, sys, time
import redis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1  # noqa: E402

N = 20000
port = int(sys.argv[1])
c1.TAG = "dropmid"
os.makedirs(c1.OUT, exist_ok=True)
env = dict(os.environ)
env.update(c1.ENV)
err = open(os.path.join(c1.OUT, "dropmid.err"), "w")
p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                      "--logfile", os.path.join(c1.OUT, "dropmid.log"), "--loadmodule", c1.SO,
                      "THREAD_COUNT", "8"], env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL)
c = c1.conn(port)
for _ in range(400):
    try:
        c.ping(); break
    except redis.ConnectionError:
        time.sleep(0.05)
G = c1.G
try:
    base = c1.load_f32(c1.DATA + "base.bin", N)
    for s in range(0, N, 1000):
        rows = ",".join(f"[{j},{c1.vec(base[j])}]" for j in range(s, min(s + 1000, N)))
        c1.q(c, G, f"UNWIND [{rows}] AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})")
    c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "4")
    c.execute_command("GRAPH.DEBUG", "VBUILD", "DELAY", "3000")
    st0 = c1.vstats(c)
    t = time.time()
    c1.q(c, G, c1.CREATE)
    time.sleep(0.5)
    drop_s = time.time()
    c1.q(c, G, "DROP VECTOR INDEX FOR (n:V) ON (n.e)")
    drop_s = round(time.time() - drop_s, 3)
    c.execute_command("GRAPH.DEBUG", "VBUILD", "DELAY", "0")
    c1.q(c, G, c1.CREATE)
    while c1.vstats(c)["b_started"] - st0["b_started"] < 2 or \
            c1.vstats(c)["b_published"] + c1.vstats(c)["b_discarded"] + c1.vstats(c)["b_gone"] - \
            st0["b_published"] - st0["b_discarded"] - st0["b_gone"] < 2:
        if time.time() - t > 60:
            break
        time.sleep(0.05)
    time.sleep(0.5)
    st1 = c1.vstats(c)
    d = {k: st1[k] - st0[k] for k in ("b_started", "b_published", "b_discarded", "b_gone")}
    hits = 0
    for j in range(0, 200, 2):
        rows = c1.q(c, G, c1.knn_text(base[j], 10), ro=True)[1]
        hits += any(r[0] == j and float(r[1]) < 1e-3 for r in rows)
    status = c1.q(c, G, "CALL db.indexes() YIELD status RETURN status", ro=True)[1]
    c1.rec(phase="dropmid", drop_secs=drop_s, secs=round(time.time() - t, 2), builds=d,
           self_found=f"{hits}/100", status=status,
           ok=d["b_published"] == 1 and d["b_discarded"] + d["b_gone"] == 1 and hits == 100)
finally:
    try:
        c.shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    p.wait(10)
