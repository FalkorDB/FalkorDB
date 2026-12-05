"""Duplicate vectors: KNN(k=all) vs live count, native vs RediSearch."""
import sys, time
from vlib import *
mode = sys.argv[1]; native = mode == "on"
proc, c = start_server(int(__import__("os").environ.get("U1_PORT", "26922")) if native else 26412, native)
base = read_f32(DATA + "base.bin", 1000)
g = "c7"
def full(tag):
    live = q(c, g, "MATCH (n:V) WHERE n.e IS NOT NULL RETURN count(n)", ro=True)[1][0][0]
    got = len(knn(c, g, base[999], k=100000))
    print(f"{tag}: live={live} KNN(k=all) rows={got}  {'OK' if got == live else 'MISSING %d' % (live - got)}")
try:
    load(c, g, base[:500], list(range(500)))
    create_index(c, g, extra=", efRuntime: 400")
    while "OPERATIONAL" not in str(q(c, g, "CALL db.indexes()", ro=True)[1]): time.sleep(0.1)
    full("500 unique vectors")
    load(c, g, base[:500], list(range(1000, 1500)), batch=100)
    full("+500 exact duplicates of the first 500 (inserted by writes)")
    load(c, g, base[:500], list(range(2000, 2500)), batch=100)
    full("+500 more duplicates (3 copies each)")
    load(c, g, [base[0]] * 300, list(range(3000, 3300)), batch=100)
    full("+300 copies of ONE vector")
finally:
    guard_stats(c)
    c.shutdown(nosave=True); proc.wait()
