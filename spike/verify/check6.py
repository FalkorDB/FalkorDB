"""Does KNN with k = all live nodes return all live nodes? Sequential phases: build, insert, update, delete, label remove."""
import sys, time
from vlib import *
mode = sys.argv[1]; native = mode == "on"
proc, c = start_server(26411 if native else 26412, native)
base = read_f32(DATA + "base.bin", 3000)
g = "c6"
def full(tag):
    live = q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN count(n)", ro=True)[1][0][0]
    got = len(knn(c, g, base[2999], k=100000))
    print(f"{tag}: live={live} KNN(k=all) rows={got}  {'OK' if got == live else 'MISSING %d' % (live - got)}")
try:
    load(c, g, base[:1000], list(range(1000)))
    create_index(c, g, extra=", efRuntime: 400")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.1)
    full("after DDL build of 1000")
    load(c, g, base[1000:2000], list(range(1000, 2000)), batch=100)
    full("after +1000 inserted (100 per write)")
    for i in range(0, 200):
        q(c, g, f"MATCH (n:V {{i: {i}}}) SET n.e = vecf32({vec(base[2000 + i])})")
    full("after 200 single updates")
    q(c, g, "MATCH (n:V) WHERE n.i >= 500 AND n.i < 600 DELETE n")
    full("after deleting 100 in one write")
    for i in range(600, 700):
        q(c, g, f"MATCH (n:V {{i: {i}}}) DELETE n")
    full("after 100 single deletes")
    q(c, g, "MATCH (n:V) WHERE n.i >= 1000 AND n.i < 1500 DELETE n")
    full("after deleting 500 more in one write")
finally:
    c.shutdown(nosave=True); proc.wait()
