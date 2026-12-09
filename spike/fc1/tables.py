"""SPIKE FC1: tables from fc1.out (one JSON line per arm and round, per fold, per W backlog).

Usage: venv/bin/python -I spike/fc1/tables.py spike/fc1/fc1.out > spike/fc1/tables.md
"""
import json
import statistics
import sys
from collections import defaultdict

rows, folds, wb = [], {}, {}
for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("{"):
        continue
    # The fold line's steps print as Rust tuples: (n, cpu ns, wall ns, distances).
    d = json.loads(line.replace("(", "[").replace(")", "]"))
    if d.get("state") == "fold":
        folds[(d["work"], d["frozen"])] = d
    elif d.get("state") == "w_backlog":
        wb[(d["work"], d["frozen"])] = d
    elif "arm" in d:
        rows.append(d)

ARMS = ["A", "A1", "P1", "P1m", "P2", "P4", "P4m", "M"]
by = defaultdict(list)
for r in rows:
    by[(r["work"], r["frozen"], r["ef"], r["arm"])].append(r)

out = []
P = out.append
P("# FC1 tables\n")
P("Medians of the rounds; ratios paired per round against A (same round); 'faster' = rounds the arm beat A on wall time.")
P("Recall, distances and lookups: the value, and 'same' when identical in every round.\n")
states = sorted({(r["work"], r["frozen"]) for r in rows}, key=lambda x: (x[0] != "random", x[1]))
EFS = sorted({r["ef"] for r in rows})


def med(arm, work, fr, ef, key):
    rs = by[(work, fr, ef, arm)]
    return statistics.median(r[key] for r in rs) if rs else None


def at_recall(arm, work, fr, target):
    """(ef, distances, wall µs, cpu µs) at `target` recall, linear between the bracketing efs."""
    pts = [(ef, med(arm, work, fr, ef, "recall10"), med(arm, work, fr, ef, "dist_per_q"),
            med(arm, work, fr, ef, "us_per_q"), med(arm, work, fr, ef, "cpu_us_per_q")) for ef in EFS]
    pts = [p for p in pts if p[1] is not None]
    if pts and pts[0][1] >= target:
        return pts[0][0], pts[0][2], pts[0][3], pts[0][4]
    for lo, hi in zip(pts, pts[1:]):
        if lo[1] < target <= hi[1]:
            t = (target - lo[1]) / (hi[1] - lo[1])
            return tuple(lo[i] + t * (hi[i] - lo[i]) for i in (0, 2, 3, 4))
    return None


if len(EFS) > 2:
    P("## At equal recall\n")
    P("Each arm's cost at A's recall at ef 10 and at ef 20, against A's own cost there: distances and wall time"
      " (CPU in brackets), linear between the two measured efs that bracket the recall; '–' = not reached by the"
      f" largest ef ({EFS[-1]}). 'at ef' is the interpolated ef.\n")
    for target_ef in (10, 20):
        P(f"### At A's ef-{target_ef} recall\n")
        P("| state | A recall | A distances, µs | " + " | ".join(a for a in ARMS if a != "A") + " |")
        P("|---|---|---|" + "---|" * (len(ARMS) - 1))
        for work, fr in states:
            ar = med("A", work, fr, target_ef, "recall10")
            if ar is None:
                continue
            ad, aw, ac = (med("A", work, fr, target_ef, k) for k in ("dist_per_q", "us_per_q", "cpu_us_per_q"))
            cells = []
            for arm in ARMS:
                if arm == "A":
                    continue
                x = at_recall(arm, work, fr, ar)
                cells.append("–" if x is None else f"{x[1] / ad:.2f}x, {x[2] / aw:.2f}x ({x[3] / ac:.2f}x) at ef {x[0]:.0f}")
            P(f"| {work}, {fr} | {ar:.4f} | {ad:,.0f}, {aw:,.0f} | " + " | ".join(cells) + " |")
        P("")
    P("Recall by ef (medians are the value: recall is identical across rounds).\n")
    P("| state | arm | " + " | ".join(f"ef {e}" for e in EFS) + " |")
    P("|---|---|" + "---|" * len(EFS))
    for work, fr in states:
        for arm in ARMS:
            vals = [med(arm, work, fr, e, "recall10") for e in EFS]
            if all(v is None for v in vals):
                continue
            P(f"| {work}, {fr} | {arm} | " + " | ".join("" if v is None else f"{v:.4f}" for v in vals) + " |")
    P("")

for work, fr in states:
    for ef in EFS:
        a = sorted(by[(work, fr, ef, "A")], key=lambda r: r["round"])
        if not a:
            continue
        P(f"## {work}, {fr} graphs, ef {ef}\n")
        P("| arm | graphs | recall@10 | distances/q | lookups/q | µs/q wall (CPU) | wall / A | CPU / A | faster | same every round |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            rs = sorted(by[(work, fr, ef, arm)], key=lambda r: r["round"])
            if not rs:
                continue
            same = all(
                (r["recall10"], r["dist_per_q"], r["lookups_per_q"]) == (rs[0]["recall10"], rs[0]["dist_per_q"], rs[0]["lookups_per_q"])
                for r in rs
            )
            wr = [r["us_per_q"] / x["us_per_q"] for r, x in zip(rs, a)]
            cr = [r["cpu_us_per_q"] / x["cpu_us_per_q"] for r, x in zip(rs, a)]
            faster = sum(1 for r, x in zip(rs, a) if r["us_per_q"] < x["us_per_q"])
            P(
                f"| {arm} | {rs[0]['graphs']} | {rs[0]['recall10']:.4f} | {rs[0]['dist_per_q']:,.0f} | {rs[0]['lookups_per_q']:,.0f} | "
                f"{statistics.median(r['us_per_q'] for r in rs):,.0f} ({statistics.median(r['cpu_us_per_q'] for r in rs):,.0f}) | "
                f"{statistics.median(wr):.3f} | {statistics.median(cr):.3f} | "
                f"{'-' if arm == 'A' else f'{faster}/{len(rs)}'} | {'yes' if same else 'NO'} |"
            )
        P("")
        rounds = defaultdict(list)
        for arm in ARMS:
            for r in sorted(by[(work, fr, ef, arm)], key=lambda r: r["round"]):
                rounds[arm].append(f"{r['us_per_q']:.0f}")
        P("Per round wall µs/q: " + "; ".join(f"{k} {', '.join(v)}" for k, v in rounds.items()) + "\n")

P("## The fold (single thread)\n")
P("| state | vectors folded | P live (P4 / P2 / P1) | CPU µs per vector | wall µs per vector | vectors/s (CPU) | distances per vector | in-degree recount µs | W insert CPU µs per vector (this run) | W distances per vector |")
P("|---|---|---|---|---|---|---|---|---|---|")
for k in states:
    f = folds.get(k)
    w = wb.get(k)
    if not f:
        continue
    P(
        f"| {k[0]}, {k[1]} | {f['inserted']:,} | {f['p4_live']:,} / {f['p2_live']:,} / {f['p1_live']:,} | {f['cpu_us_per_vec']:.1f} | "
        f"{f['wall_us_per_vec']:.1f} | {f['vec_per_s_cpu']:,.0f} | {f['dist_per_vec']:,.0f} | {f['recount_us']:,.0f} | "
        f"{w['w_cpu_us_per_vec']:.1f} | {w['w_dist_per_vec']:,.0f} |"
    )
P("")
P("CPU µs per vector per folded graph (each 4,000 vectors), oldest first: first, quartiles, last.\n")
for k in states:
    f = folds.get(k)
    if not f:
        continue
    st = [s for s in f["steps"] if s[0] > 0]
    us = [s[1] / 1e3 / s[0] for s in st]
    q = statistics.quantiles(us, n=4) if len(us) > 1 else us
    P(f"- {k[0]}, {k[1]}: first {us[0]:.1f}, quartiles {', '.join(f'{x:.1f}' for x in q)}, last {us[-1]:.1f} (steps {len(us)})")
print("\n".join(out))
