import sys
from vlib import *
mode, N = sys.argv[1], int(sys.argv[2])
NQ = 50
native = mode == "on"
proc, c = start_server(26411 if native else 26412, native)
try:
    base = read_f32(DATA + "base.bin", N); qs = read_f32(DATA + "query.bin", NQ)
    g = f"c2_{mode}_{N}"
    half = N // 2
    load(c, g, base[:half], list(range(half)))          # before the index: built synchronously in the DDL
    create_index(c, g, extra=', efRuntime: 400')
    load(c, g, base[half:], list(range(half, N)))       # after the index: through the write path
    ide = knn_ok = id_mis = dist_mis = 0
    ex = []
    for qi, qv in enumerate(qs):
        a = knn(c, g, qv, 10)
        b = brute(c, g, qv, 10)
        if [i for i, _ in a] != [i for i, _ in b]:
            id_mis += 1
            # tie-tolerant: compare distances
        dmax = max((abs(x[1] - y[1]) / max(y[1], 1e-9) for x, y in zip(a, b)), default=0) if len(a) == len(b) else 9
        if dmax > 1e-4:
            dist_mis += 1
            if len(ex) < 3: ex.append((qi, a, b))
    print(f"mode={mode} N={N}: id-list mismatches {id_mis}/{NQ}, distance mismatches (>1e-4 rel, position-wise) {dist_mis}/{NQ}")
    for e in ex: print("EXAMPLE", e)
finally:
    c.shutdown(nosave=True); proc.wait()
