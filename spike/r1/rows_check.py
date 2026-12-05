# Does main's engine return fewer than k rows after deletes? 50k SIFT, M 32, efRuntime 1, delete 5%.
import os, subprocess, sys, time
import numpy as np, redis
sys.path.insert(0, os.path.expanduser("~/r1"))
import r1
r1.PORT["chk"] = 26503
r1.SO["chk"] = r1.SO["main"]
r1.cmd_start("chk")
c = r1.conn("chk")
r1.cmd_load("chk", 50000)
r1.q(c, "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 128, similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 1}")
while "OPERATIONAL" not in str(r1.q(c, "CALL db.indexes()", ro=True)[1]): time.sleep(0.5)
Q = r1.queries()
def rows(k):
    n = [len(c.execute_command("GRAPH.RO_QUERY", "r1", r1.knn_text(Q[i], k))[1]) for i in range(1000)]
    return min(n), sum(n) / len(n)
print("before deletes k=10 (min, mean rows):", rows(10), flush=True)
dead = [int(x) for x in np.random.RandomState(4030).permutation(50000)[:2500]]
for s in range(0, 2500, 500):
    r1.q(c, f"MATCH (n) WHERE id(n) IN {dead[s:s+500]} DELETE n")
print("after 5% deletes k=10:", rows(10), "k=40:", rows(40), flush=True)
c.shutdown(nosave=True)
