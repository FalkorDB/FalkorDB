"""VA: the flat-copy CONTROL table (a diagnostic, NEVER OURS) from out/va.jsonl, tags f{0,1,2}_r{n}.
VFLAT 0 = ours as built (the store), 1 = CONTROL: distances from a flat copy, no store chain,
2 = CONTROL: the store chain walked to the Value, the data read from the flat copy. P1's early prefetch is
off in all three (EARLY 0), so VFLAT 0 here is not the configuration of the main rounds.
Per build, mode and ef: median [min-max] over rounds of p50 and server CPU, and the per-round ratio to VFLAT 0.
usage: vflat_table.py [jsonl]"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "va.jsonl")
rows = [json.loads(l) for l in open(path)]
f = [r for r in rows if r.get("what") == "lat" and r.get("tag", "").startswith("f")]
ORDER = ["before", "change1", "change12"]
LABEL = {"today": "today's", "before": "before", "change1": "change 1", "change12": "change 1+2"}
MODE = {0: "0: ours (store), EARLY 0", 1: "1: CONTROL, flat copy only", 2: "2: CONTROL, chain + flat data"}


def fmt(xs, nd=3):
    return f"{np.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


by = {}
for r in f:
    tag = r["tag"]
    if tag.startswith("f_today"):
        by.setdefault(("today", "t", 40), {})[tag.split("_r")[1]] = r
    else:
        m = int(tag[1])
        by.setdefault((r["srv"], m, r["ef"]), {})[tag.split("_r")[1]] = r
print("| build | VFLAT mode | ef | recall@10 | dist/query | p50 ms | p50 / mode 0 | server CPU us/query | CPU / mode 0 |")
print("|---|---|---|---|---|---|---|---|---|")
if ("today", "t", 40) in by:
    d = by[("today", "t", 40)]
    rs = list(d.values())
    print(f"| today's | n/a | 40 | {rs[0]['recall']:.4f} | n/a | {fmt([r['p50_ms'] for r in rs])} | | "
          f"{fmt([r['server_cpu_us'] for r in rs], 1)} | |")
for srv in ORDER:
    for ef in (30, 40):
        for m in (0, 1, 2):
            d = by.get((srv, m, ef))
            if not d:
                continue
            base = by[(srv, 0, ef)]
            rs = [d[k] for k in sorted(d)]
            bs = [base[k] for k in sorted(d)]
            print(f"| {LABEL[srv]} | {MODE[m]} | {ef} | {'/'.join(sorted({f'{r['recall']:.4f}' for r in rs}))} | "
                  f"{rs[0]['evals']} | {fmt([r['p50_ms'] for r in rs])} | "
                  f"{fmt([r['p50_ms'] / b['p50_ms'] for r, b in zip(rs, bs)])} | "
                  f"{fmt([r['server_cpu_us'] for r in rs], 1)} | "
                  f"{fmt([r['server_cpu_us'] / b['server_cpu_us'] for r, b in zip(rs, bs)])} |")
