"""SPIKE T3: tables from t3.out (one JSON line per cell and mode).

Equal-cost delta: a cell's recall minus the 0% graph's recall at the same distances per query,
interpolated linearly on the fine 0% curve (13 ef points, 10 to 150). Beyond the curve's last
point it prints '>' (no extrapolation).
Model: extra distances over the 0% cell (same ef) for one hop E1, two hops E2, no limit Einf;
compared with E1 * (1 + pd) and E1 / (1 - pd), pd = p * d (d = main's mean out-degree), and with
the measured mean number of dead out-neighbours of a dead node (dd).
"""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
build = next(r for r in rows if r["what"] == "build")
curve0 = next(r for r in rows if r["what"] == "curve0")["curve"]
cells = [r for r in rows if r["what"] == "cell"]
d = build["mean_deg"]
c0 = {ef: (rec, ev) for ef, rec, ev in curve0}
MODE = {1: "1 hop", 2: "2 hops", 255: "no limit"}


def at_cost(ev):
    pts = sorted((e, r) for _, r, e in curve0)
    if ev <= pts[0][0]:
        return None if ev < pts[0][0] else pts[0][1]
    for (e1, r1), (e2, r2) in zip(pts, pts[1:]):
        if e1 <= ev <= e2:
            return r1 + (r2 - r1) * (ev - e1) / (e2 - e1)
    return None


print(f"build: n {build['n']}, mean degree d {d}, p1 {build['p1_deg']}, build {build['build_s']} s")
print("0% curve:", " ".join(f"ef{ef} {r:.4f}/{e:.0f}" for ef, r, e in curve0))
print()
print("| cell | mode | unreach | ef 10: r@10 (dist) Δcost | ef 40 | ef 100 | dead passed mean / p99 (ef 10, 40, 100) | self-q missing ef10/ef40 |")
print("|---|---|---|---|---|---|---|---|")
for r in cells:
    parts = []
    for ef, rec, ev, pm, p99 in r["curve"]:
        b = at_cost(ev)
        delta = f"{rec - b:+.3f}" if b is not None else (">" if ev > curve0[-1][2] else "<")
        parts.append(f"{rec:.4f} ({ev:.0f}) {delta}")
    passed = ", ".join(f"{pm:.0f}/{p99}" for _, _, _, pm, p99 in r["curve"])
    sq = "/".join(str(m) for _, m in r["selfq"]) if r["selfq"] else "-"
    if r["selfq"]:
        sq += f" of {r['inside_live']}"
    print(f"| {r['cell']} p={r['p']} | {MODE[r['mode']]} | {r['unreachable']} | " + " | ".join(parts) + f" | {passed} | {sq} |")

print()
print("cell info: dead, dd (dead out-neighbours per dead node), p*d, groups, live inside regions")
seen = set()
for r in cells:
    if r["cell"] in seen:
        continue
    seen.add(r["cell"])
    print(f"  {r['cell']}: dead {r['dead']}, dd {r['dead_dead_links']:.2f}, p*d {r['p'] * d:.2f}, groups {r['groups']}, inside live {r['inside_live']}")

print()
print("| cell | ef | E1 | E2 | E2/E1 | 1+pd (1+dd) | Einf | Einf/E1 | 1/(1-pd) (1/(1-dd)) |")
print("|---|---|---|---|---|---|---|---|---|")
by = {}
for r in cells:
    for ef, rec, ev, pm, p99 in r["curve"]:
        by[(r["cell"], ef, r["mode"])] = (ev, r)
for cell in dict.fromkeys(r["cell"] for r in cells):
    for ef in (10, 40, 100):
        if (cell, ef, 1) not in by:
            continue
        r = by[(cell, ef, 1)][1]
        pd, dd = r["p"] * d, r["dead_dead_links"]
        base = c0[ef][1]
        e1 = by[(cell, ef, 1)][0] - base
        e2 = by.get((cell, ef, 2), (None,))[0]
        ei = by.get((cell, ef, 255), (None,))[0]
        e2 = e2 - base if e2 is not None else None
        ei = ei - base if ei is not None else None
        inv = lambda x: f"{1 / (1 - x):.2f}" if x < 1 else "inf"
        print(
            f"| {cell} | {ef} | {e1:.0f} | {e2:.0f} | {e2 / e1:.2f} | {1 + pd:.2f} ({1 + dd:.2f}) | {ei:.0f} | {ei / e1:.2f} | {inv(pd)} ({inv(dd)}) |"
        )
