# SPIKE J2: tables from j2.out. Usage: venv/bin/python -I spike/j2/table.py spike/j2/j2.out
import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
states = [r for r in rows if "state" in r]
q1 = [r for r in rows if r.get("q") == 1]
q2 = [r for r in rows if r.get("q") == 2]
order = [("random", 16), ("random", 48), ("topics", 16), ("topics", 48)]

for s in states:
    print(f"state {s['work']} {s['frozen']}: live {s['live']}, graphs {s['graphs']}, map over {s['map_ids']} ids "
          f"built in {s['map_build_ms']} ms, graphs holding a query's truth {s['graphs_holding_truth_per_q']}")
print()

# ---- Q1
print("## Q1: dead checks (5 interleaved rounds; ratios paired per round, wall)")
print("| workload, frozen | ef | A µs/q wall (CPU), median | A1/A median | A1 faster in | A0/A median | A0 faster in "
      "| A1 µs/q | A0 µs/q | lookups/q A / A1 / A0 | distances/q | results differ from A (A1, A0) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for work, frozen in order:
    for ef in (10, 40):
        c = [r for r in q1 if r["work"] == work and r["frozen"] == frozen and r["ef"] == ef]
        if not c:
            continue
        by = defaultdict(dict)
        for r in c:
            by[r["round"]][r["arm"]] = r
        rounds = sorted(k for k in by if len(by[k]) == 3)
        r1 = [by[k]["A1"]["us_per_q"] / by[k]["A"]["us_per_q"] for k in rounds]
        r0 = [by[k]["A0"]["us_per_q"] / by[k]["A"]["us_per_q"] for k in rounds]
        w1 = sum(x < 1 for x in r1)
        w0 = sum(x < 1 for x in r0)
        med = {a: st.median(by[k][a]["us_per_q"] for k in rounds) for a in ("A", "A1", "A0")}
        cpu = {a: st.median(by[k][a]["cpu_us_per_q"] for k in rounds) for a in ("A", "A1", "A0")}
        lk = "/".join(f"{by[0][a]['lookups_per_q']:,.0f}" for a in ("A", "A1", "A0"))
        diff = f"{by[0]['A1']['differs_from_A']}, {by[0]['A0']['differs_from_A']}"
        print(f"| {work}, {frozen} | {ef} | {med['A']:,.0f} ({cpu['A']:,.0f}) | {st.median(r1):.3f} | {w1}/{len(rounds)} "
              f"| {st.median(r0):.3f} | {w0}/{len(rounds)} | {med['A1']:,.0f} ({cpu['A1']:,.0f}) | {med['A0']:,.0f} ({cpu['A0']:,.0f}) "
              f"| {lk} | {by[0]['A']['dist_per_q']:,.0f} | {diff} |")
        print(f"<!-- ratios A1/A {[round(x, 3) for x in r1]} A0/A {[round(x, 3) for x in r0]} -->")
print()

# ---- Q2
def key(r):
    return (r["arm"], r["m"], r["w"], r["eps"])


def name(k):
    arm, m, w, eps = k
    if arm == "F":
        return f"F m={m} eps={eps}"
    if arm == "E":
        return f"E w={w} eps={eps}"
    return arm


cells = defaultdict(list)
for r in q2:
    cells[(r["work"], r["frozen"], key(r), r["ef"])].append(r)


def agg(rs):
    r0 = [r for r in rs if r["round"] == 0][0]
    return dict(r0, us=st.median(r["us_per_q"] for r in rs), cpu=st.median(r["cpu_us_per_q"] for r in rs), n=len(rs),
                spread=(min(r["us_per_q"] for r in rs), max(r["us_per_q"] for r in rs)))


def curve(work, frozen, k):
    pts = sorted((ef, agg(rs)) for (w, f, kk, ef), rs in cells.items() if w == work and f == frozen and kk == k)
    return [p for _, p in pts]


def at_recall(p, t, field):
    prev = None
    for c in p:
        if c["recall10"] >= t:
            if prev is None or c["recall10"] == prev["recall10"]:
                return c[field]
            f = (t - prev["recall10"]) / (c["recall10"] - prev["recall10"])
            return prev[field] + f * (c[field] - prev[field])
        prev = c
    return None


keys = sorted({key(r) for r in q2}, key=lambda k: ("AFE".index(k[0][0]) if k[0][0] in "AFE" else 9, k))
print("## Q2: per setting and ef (recall and distances from round 0, all rounds equal; µs = median of rounds)")
for work, frozen in order:
    print(f"### {work}, {frozen} frozen graphs")
    print("| setting | ef | recall@10 | distances/q | µs/q wall (median; min-max) | µs/q CPU | graphs expanded beyond entry/probe | E refined | E probe miss | check |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        for c in curve(work, frozen, k):
            chk = "" if c["differs_from_A"] < 0 else f"{c['differs_from_A']} queries differ from A"
            ref = f"{c['refined']:.2f}" if k[0] == "E" else ""
            miss = f"{c['probe_miss']:.2%}" if k[0] == "E" else ""
            beyond = f"{c['graphs_beyond']:.2f}" if k[0] in ("F", "E", "Finf") else ""
            print(f"| {name(k)} | {c['ef']} | {c['recall10']:.4f} | {c['dist_per_q']:,.0f} | {c['us']:,.0f} "
                  f"({c['spread'][0]:,.0f}-{c['spread'][1]:,.0f}) | {c['cpu']:,.0f} | {beyond} | {ref} | {miss} | {chk} |")
    print()

print("## Q2 decision: at A's recall at ef 10 and ef 20, interpolated linearly between measured ef points")
for work, frozen in order:
    a = curve(work, frozen, ("A", -1, -1, -1.0))
    for ac in a:
        t = ac["recall10"]
        res = []
        for k in keys:
            if k[0] not in ("F", "E"):
                continue
            p = curve(work, frozen, k)
            d = at_recall(p, t, "dist_per_q")
            u = at_recall(p, t, "us")
            if d is not None:
                res.append((d, u, name(k)))
        res.sort()
        best_d = res[0] if res else None
        best_u = min(res, key=lambda x: x[1]) if res else None
        print(f"- {work} {frozen}, A ef {ac['ef']}: recall {t:.4f}, {ac['dist_per_q']:,.0f} distances, {ac['us']:,.0f} µs (median of {ac['n']})")
        if best_d:
            print(f"  - fewest distances: {best_d[2]}: {best_d[0]:,.0f} ({best_d[0] / ac['dist_per_q']:.2f}x), {best_d[1]:,.0f} µs ({best_d[1] / ac['us']:.2f}x)")
            print(f"  - least time: {best_u[2]}: {best_u[0]:,.0f} ({best_u[0] / ac['dist_per_q']:.2f}x), {best_u[1]:,.0f} µs ({best_u[1] / ac['us']:.2f}x)")
        for d, u, n in res:
            print(f"    - {n}: {d:,.0f} ({d / ac['dist_per_q']:.2f}x), {u:,.0f} µs ({u / ac['us']:.2f}x)")
        reached = {n for _, _, n in res}
        missing = [name(k) for k in keys if k[0] in ("F", "E") and name(k) not in reached]
        if missing:
            print(f"    - not reached by ef 200: {', '.join(missing)}")
