"""VE1: the tables from rows.jsonl.  table.py <rows.jsonl>

1. Per arm and ef: recall@10, distances and graphs per query (ours), and per round p50 / p99 / p99.9
   and server CPU per query, with the median over rounds.
2. Equal recall: for each of R's ef, ours' smallest swept ef whose recall@10 is at least R's (per
   arm; the recall of a given ef is the same in every round, checked). Ratios S/R and A/R:
   - strictest: ours' worst round against R's best round;
   - paired: round r of ours against round r of R (median [min-max]);
   and S/A at those efs (paired by round, and worst S against best A).
3. S/A at the same ef (every swept ef): paired by round, median [min-max], sign count.
4. Memory: settled RSS and used_memory per arm and tag; the store's structure (GRAPH.DEBUG VE1).
"""
import json, statistics as stt, sys
from collections import defaultdict

rows = [json.loads(x) for x in open(sys.argv[1])]
reads = [r for r in rows if r.get("phase") == "reads"]
cell = defaultdict(dict)  # (arm, ef) -> round -> row
for r in reads:
    cell[(r["arm"], r["ef"])][r["round"]] = r
arms = [a for a in ("S", "A", "R") if any(k[0] == a for k in cell)]
efs = {a: sorted({k[1] for k in cell if k[0] == a}) for a in arms}
rounds = sorted({r["round"] for r in reads})
med = stt.median


def f(x, n=3):
    return f"{x:.{n}f}"


def rng(xs, n=3):
    return f"{f(med(xs), n)} [{f(min(xs), n)}-{f(max(xs), n)}]"


print("## 1. Per arm and ef (median [min-max] over rounds; recall the same in every round)\n")
print("| arm | ef | recall@10 | dist/q | graphs/q | p50 ms | p99 ms | p99.9 ms | server CPU us/q | rounds |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in arms:
    for ef in efs[a]:
        c = cell[(a, ef)]
        rs = [c[k] for k in sorted(c)]
        recs = {x["recall"] for x in rs}
        flag = "" if len(recs) == 1 else f" (varies: {sorted(recs)})"
        print(f"| {a} | {ef} | {rs[0]['recall']:.4f}{flag} | {rs[0].get('evals', '')} | {rs[0].get('graphs', '')} | "
              f"{rng([x['p50_ms'] for x in rs])} | {rng([x['p99_ms'] for x in rs])} | {rng([x['p999_ms'] for x in rs])} | "
              f"{rng([x['cpu_us_per_q'] for x in rs], 1)} | {len(rs)} |")

print("\nPer round (p50 / p99 / p99.9 ms, CPU us/q):\n")
for a in arms:
    for ef in efs[a]:
        c = cell[(a, ef)]
        print(f"- {a} ef {ef}: " + "; ".join(
            f"r{k} {c[k]['p50_ms']:.3f} / {c[k]['p99_ms']:.3f} / {c[k]['p999_ms']:.3f}, {c[k]['cpu_us_per_q']:.1f}"
            for k in sorted(c)))


def pick(a, target):
    for ef in efs[a]:
        if cell[(a, ef)][min(cell[(a, ef)])]["recall"] >= target:
            return ef
    return None


def ratios(x, y, key):
    """x, y: round -> row. (strictest = max x / min y, paired list)."""
    xs = [x[k][key] for k in sorted(x)]
    ys = [y[k][key] for k in sorted(y)]
    paired = [x[k][key] / y[k][key] for k in sorted(x) if k in y]
    return max(xs) / min(ys), paired


if "R" in arms:
    print("\n## 2. Equal recall: ours' smallest swept ef with recall@10 >= R's\n")
    print("| R ef | R recall | arm | ef | recall | metric | ours (median) | R (median) | strictest (worst/best) | paired median [min-max] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    picks = {}
    for ref in efs["R"]:
        rc = cell[("R", ref)]
        target = rc[min(rc)]["recall"]
        for a in ("S", "A"):
            if a not in arms:
                continue
            ef = pick(a, target)
            picks[(ref, a)] = ef
            if ef is None:
                print(f"| {ref} | {target:.4f} | {a} | none reaches it | | | | | | |")
                continue
            oc = cell[(a, ef)]
            for key in ("p50_ms", "p99_ms", "p999_ms", "cpu_us_per_q"):
                s, p = ratios(oc, rc, key)
                print(f"| {ref} | {target:.4f} | {a} | {ef} | {oc[min(oc)]['recall']:.4f} | {key} | "
                      f"{med([oc[k][key] for k in oc]):.3f} | {med([rc[k][key] for k in rc]):.3f} | {s:.3f} | "
                      f"{rng(p)} |")
    if "S" in arms and "A" in arms:
        print("\nS/A at the equal-recall efs (each arm's own pick):\n")
        print("| R ef | S ef | A ef | metric | S/A paired median [min-max] | worst S / best A |")
        print("|---|---|---|---|---|---|")
        for ref in efs["R"]:
            es, ea = picks.get((ref, "S")), picks.get((ref, "A"))
            if es is None or ea is None:
                continue
            for key in ("p50_ms", "p99_ms", "p999_ms", "cpu_us_per_q"):
                s, p = ratios(cell[("S", es)], cell[("A", ea)], key)
                print(f"| {ref} | {es} | {ea} | {key} | {rng(p)} | {s:.3f} |")

if "S" in arms and "A" in arms:
    print("\n## 3. S/A at the same ef (paired by round)\n")
    print("| ef | recall S / A | dist/q S / A | p50 S/A | p99 S/A | p99.9 S/A | CPU S/A | p50 rounds S<A |")
    print("|---|---|---|---|---|---|---|---|")
    for ef in efs["S"]:
        if ("A", ef) not in cell:
            continue
        cs, ca = cell[("S", ef)], cell[("A", ef)]
        out = []
        for key in ("p50_ms", "p99_ms", "p999_ms", "cpu_us_per_q"):
            out.append(rng(ratios(cs, ca, key)[1]))
        below = sum(1 for k in cs if k in ca and cs[k]["p50_ms"] < ca[k]["p50_ms"])
        r0s, r0a = cs[min(cs)], ca[min(ca)]
        print(f"| {ef} | {r0s['recall']:.4f} / {r0a['recall']:.4f} | {r0s.get('evals')} / {r0a.get('evals')} | "
              + " | ".join(out) + f" | {below} of {len([k for k in cs if k in ca])} |")

print("\n## 4. Memory\n")
print("| arm | tag | RSS MiB | settled (s) | used_memory MiB | allocator | VE1 store [attr, live, uppers, dirs, leaves, requested B, class B] |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    if r.get("phase") == "mem":
        print(f"| {r['arm']} | {r['tag']} | {r['rss_mib']} | {r['settled']} ({r['settle_s']}) | "
              f"{r['used_memory'] / 2**20:.1f} | {r.get('mem_allocator')} | {r.get('ve1')} |")
for r in rows:
    if r.get("phase") == "load":
        print(f"\nload {r['arm']}: {r['writes']} writes, {r['secs']} s, p50/p99/max {r['p50_ms']}/{r['p99_ms']}/{r['max_ms']} ms, "
              f"one graph {r['one_graph']} (+{r['one_graph_after_s']} s), RSS peak {r['rss_peak_mib']} MiB, killed {r['killed']}")
    if r.get("phase") == "count":
        print(f"count {r['arm']}: {r['count']}")
