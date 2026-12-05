"""SPIKE T1b: tables from run.sh's outputs (one_cycle.out, cycles_c3.out, cycles_c3r.out)."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)


def rows(name):
    p = D / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")]


import os
one = [r for r in rows(os.environ.get("ONE", "one_cycle.out")) if r["what"] == "one"]
print("## One cycle (delete step)")
floor = {r["pct"]: r["cpu_delete_ms"] for r in one if r["arm"] == "B"}
print("| arm | del | pruned | distances | CPU ms | ns/dist above B | ns/dist all | mean / p1 deg | unreach | recall ef10/50/100 | evals |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in one:
    d = r["dist_delete"]
    above = (r["cpu_delete_ms"] - floor.get(r["pct"], 0)) * 1e6 / d if d else 0
    allp = r["cpu_delete_ms"] * 1e6 / d if d else 0
    print(f"| {r['arm']} | {r['pct']}% | {r['pruned']} | {d/1e6:.2f}M | {r['cpu_delete_ms']:.0f} | {above:.1f} | {allp:.1f} | {r['mean_deg']} / {r['p1_deg']} | {r['unreachable']} | {r['recall']} | {r['evals']} |")

arms = {}
bars = []
for f in ["cycles_c3.out", "cycles_c3r.out"]:
    for r in rows(f):
        if r["what"] == "cycle":
            arms.setdefault(r["arm"], {})[r["cycle"]] = r
        elif r["what"] in ("bar0", "bar_end"):
            bars.append(r)

print("\n## Cycles (every 5th)")
print("| cycle | arm | mean / p1 deg | at R / at width | unreach | recall ef10 (evals) | delete dist | delete CPU ms | pruned |")
print("|---|---|---|---|---|---|---|---|---|")
for c in [1] + list(range(5, 41, 5)):
    for a, cs in arms.items():
        r = cs.get(c)
        if not r:
            continue
        ef10 = r["curve"][0]
        print(f"| {c} | {a} | {r['mean_deg']} / {r['p1_deg']} | {r['at_r']:.3f} / {r['at_width']:.3f} | {r['unreachable']} | {ef10[1]:.4f} ({ef10[2]}) | {r['dist_delete']/1e6:.1f}M | {r['cpu_delete_ms']:.0f} | {r['pruned']} |")

for a, cs in arms.items():
    last = sorted(cs)[-10:]
    if len(last) >= 2:
        xs = last
        ys = [cs[c]["mean_deg"] for c in xs]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f"{a}: mean degree slope over cycles {xs[0]}-{xs[-1]}: {slope:+.3f}/cycle; max unreachable {max(r['unreachable'] for r in cs.values())}; total delete dist {sum(r['dist_delete'] for r in cs.values())/1e6:.0f}M, CPU {sum(r['cpu_delete_ms'] for r in cs.values())/1e3:.1f}s")


def interp(curve, e):
    pts = sorted((p[2], p[1]) for p in curve)
    if e <= pts[0][0]:
        (e0, r0), (e1, r1) = pts[0], pts[1]
    elif e >= pts[-1][0]:
        (e0, r0), (e1, r1) = pts[-2], pts[-1]
    else:
        for (e0, r0), (e1, r1) in zip(pts, pts[1:]):
            if e0 <= e <= e1:
                break
    return r0 + (r1 - r0) * (e - e0) / (e1 - e0)


print("\n## Checkpoints: [ef, recall, evals/q]; delta = recall minus the bar's at the same evals (linear between bar points)")
for b in bars:
    print(f"bar {b['what']}: mean deg {b['mean_deg']}, at R / width {b['at_r']:.3f} / {b['at_width']:.3f}, curve {b['curve']}")
for c in (10, 20, 40):
    for a, cs in arms.items():
        r = cs.get(c)
        if not r or len(r["curve"]) < 4:
            continue
        ds = []
        for b in bars:
            ds.append(b["what"] + ": " + " ".join(f"{interp(b['curve'], p[2]) and p[1] - interp(b['curve'], p[2]):+.4f}" for p in r["curve"]))
        print(f"cycle {c} {a}: deg {r['mean_deg']}, curve {r['curve']}; delta vs {'; '.join(ds)}")
