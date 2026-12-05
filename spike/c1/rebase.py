"""C1: a vector write that forks while the build runs and publishes after the build published
must rebase onto it (take the built main, keep its own W). Three slow writes (update, delete,
create), each started right after CREATE returns, slowed to ~3x the build's publish delay by a
match phase, so it forks before the publish and commits after. Then each must be right through
KNN, and b_rebases must count them.

  rebase.py <port> [planted]   planted: GRAPH.DEBUG VBUG 1 (the rebase keeps the fork's main)
"""
import os, sys, threading, time
import numpy as np
import redis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1  # noqa: E402

N = 20000
port = int(sys.argv[1])
planted = len(sys.argv) > 2
c1.TAG = "rebase" + ("_planted" if planted else "")
os.makedirs(c1.OUT, exist_ok=True)
env = dict(os.environ)
env.update(c1.ENV)
log = os.path.join(c1.OUT, f"{c1.TAG}.log")
err = open(os.path.join(c1.OUT, f"{c1.TAG}.err"), "w")
import subprocess  # noqa: E402
p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                      "--logfile", log, "--loadmodule", c1.SO, "THREAD_COUNT", "8"],
                     env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL)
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
    if planted:
        c.execute_command("GRAPH.DEBUG", "VBUG", "1")
    c.execute_command("GRAPH.DEBUG", "VMERGE", "THREADS", "4")
    c.execute_command("GRAPH.DEBUG", "VBUILD", "DELAY", "2000")
    rng = np.random.default_rng(7)
    new_u = (base[11] + rng.uniform(-3, 3, c1.D)).astype(np.float32)
    new_c = (base[12] + rng.uniform(-3, 3, c1.D)).astype(np.float32)
    slow = ("UNWIND range(0, 700) AS a UNWIND range(0, 700) AS b UNWIND range(0, 700) AS c "
            "WITH a, b, c WHERE a + b + c < 0 OR (a = 700 AND b = 700 AND c = 700) ")
    # One write does all three, so no two of them make each other stale.
    writes = {
        "all": slow + f"MATCH (x:V) WHERE id(x) = 5 MATCH (y:V) WHERE id(y) = 6 "
                      f"SET x.e = vecf32({c1.vec(new_u)}) DELETE y "
                      f"CREATE (n:V {{i: -1, e: vecf32({c1.vec(new_c)})}}) RETURN id(n)",
    }
    out = {}
    st0 = c1.vstats(c)
    t = time.time()
    c1.q(c, G, c1.CREATE)

    def run(name):
        cc = c1.conn(port)
        t0 = time.time()
        r = c1.q(cc, G, writes[name])
        out[name] = (round(t0 - t, 2), round(time.time() - t, 2), r)

    ths = [threading.Thread(target=run, args=(k,)) for k in writes]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    while c1.vstats(c)["b_published"] == st0["b_published"]:
        time.sleep(0.05)
    st1 = c1.vstats(c)
    pub_s = round(st1["ns_b_last"] / 1e9 + 2, 2)
    created = out["all"][2][1][0][0]
    def checks():
        knn = lambda v: [(r[0], float(r[1])) for r in c1.q(c, G, c1.knn_text(v, 50), ro=True)[1]]
        try:
            return {
                "update_found_new": any(i == 5 and d < 1e-3 for i, d in knn(new_u)),
                "update_old_gone": not any(i == 5 and d < 1e-3 for i, d in knn(base[5])),
                "delete_gone": not any(i == 6 for i, d in knn(base[6])),
                "create_found": any(i == created and d < 1e-3 for i, d in knn(new_c)),
            }
        except redis.ResponseError as e:
            return {"knn_error": str(e)}
    # Right after the write commits: a rebase that kept the fork's (empty, building) main would
    # show here as "under construction" again, and as a second build.
    now = checks()
    time.sleep(6)
    later = checks()
    st2 = c1.vstats(c)
    c1.rec(phase="rebase", planted=planted, build_publish_approx_s=pub_s,
           writes={k: v[:2] for k, v in out.items()},
           rebases=st1["b_rebases"] - st0["b_rebases"], undone=st1["m_undone"] - st0["m_undone"],
           write_stats=out["all"][2][-1],
           builds_started=st2["b_started"] - st0["b_started"],
           builds_published=st2["b_published"] - st0["b_published"],
           checks_at_commit=now, checks_6s_later=later,
           ok=all(v is True for v in now.values()) and all(v is True for v in later.values()))
finally:
    try:
        c.shutdown(nosave=True)
    except redis.ConnectionError:
        pass
    p.wait(10)
