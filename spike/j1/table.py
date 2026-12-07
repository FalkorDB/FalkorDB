# SPIKE J1: tables from joint.out. Usage: venv/bin/python -I spike/j1/table.py spike/j1/joint.out
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
cells = [r for r in rows if "arm" in r]
states = [r for r in rows if "state" in r]

for s in states:
    print(f"state {s['work']} {s['frozen']}: live {s['live']}, truth in main {s['truth_in_main']:.3f}, "
          f"frozen graphs holding a query's truth {s['frozen_graphs_holding_truth_per_q']:.2f}")
print()


def pts(work, frozen, arm):
    return sorted([c for c in cells if c["work"] == work and c["frozen"] == frozen and c["arm"] == arm],
                  key=lambda c: c["ef"])


def at_recall(p, target, key):
    """`key` at recall `target`, linear between the two ef points around it; None if never reached."""
    prev = None
    for c in p:
        if c["recall10"] >= target:
            if prev is None or c["recall10"] == prev["recall10"]:
                return c[key]
            f = (target - prev["recall10"]) / (c["recall10"] - prev["recall10"])
            return prev[key] + f * (c[key] - prev[key])
        prev = c
    return None


for work in ["random", "topics"]:
    for frozen in sorted({c["frozen"] for c in cells if c["work"] == work}):
        print(f"### {work}, {frozen} frozen graphs")
        print("| arm | ef | recall@10 | distances/q | lookups/q | µs/q wall | µs/q CPU | graphs expanded |")
        print("|---|---|---|---|---|---|---|---|")
        for arm in "ABCDR":
            for c in pts(work, frozen, arm):
                g = "-" if c["graphs_expanded"] < 0 else f"{c['graphs_expanded']:.2f}"
                if "main_expanded" in c and arm in "BC":
                    g += f" (main in {c['main_expanded']:.1%})"
                print(f"| {arm} | {c['ef']} | {c['recall10']:.4f} | {c['dist_per_q']:,.0f} | {c['lookups_per_q']:,.0f} | "
                      f"{c['us_per_q']:,.1f} | {c['cpu_us_per_q']:,.1f} | {g} |")
        print()
        a = pts(work, frozen, "A")
        print("Equal recall (interpolated between ef points), cost relative to A at that ef:")
        for ac in a:
            t = ac["recall10"]
            line = [f"A ef {ac['ef']} recall {t:.4f} ({ac['dist_per_q']:,.0f} dist, {ac['us_per_q']:,.1f} µs)"]
            for arm in "BCDR":
                p = pts(work, frozen, arm)
                if not p:
                    continue
                d = at_recall(p, t, "dist_per_q")
                u = at_recall(p, t, "us_per_q")
                if d is None:
                    line.append(f"{arm}: not reached (best {max(c['recall10'] for c in p):.4f})")
                else:
                    line.append(f"{arm}: {d:,.0f} dist ({d / ac['dist_per_q']:.2f}x), {u:,.1f} µs ({u / ac['us_per_q']:.2f}x)")
            print("- " + "; ".join(line))
        print()

# Compact: per workload, size and arm, ef 10 / 20 / 40 / 100.
print("| workload, frozen | arm | recall@10 ef 10 / 20 / 40 / 100 | distances/q | µs/q wall | graphs expanded |")
print("|---|---|---|---|---|---|")
for work in ["random", "topics"]:
    for frozen in sorted({c["frozen"] for c in cells if c["work"] == work}):
        for arm in "ABCDR":
            p = [c for c in pts(work, frozen, arm) if c["ef"] in (10, 20, 40, 100)]
            if not p:
                continue
            rec = " / ".join(f"{c['recall10']:.3f}" for c in p)
            dist = " / ".join(f"{c['dist_per_q']:,.0f}" for c in p)
            us = " / ".join(f"{c['us_per_q']:,.0f}" for c in p)
            g = " / ".join("-" if c["graphs_expanded"] < 0 else f"{c['graphs_expanded']:.1f}" for c in p)
            print(f"| {work}, {frozen} | {arm} | {rec} | {dist} | {us} | {g} |")
