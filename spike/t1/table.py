"""T1 tables from spike/t1/one_cycle.jsonl and spike/t1/cycles.jsonl (markdown on stdout)."""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
one = [json.loads(l) for l in (here / "one_cycle.jsonl").read_text().splitlines() if l.startswith("{")]
print("## one cycle")
print("| arm | del % | rewritten | pruned | delete-step distances | vs A | delete-step CPU ms | blocks copied | mean deg | p1 deg | no in-link | unreachable | recall@10 ef10/50/100 | evals/q ef10/50/100 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
a_dist = {}
for r in one:
    if r["what"] == "one" and r["arm"] == "A":
        a_dist[r["pct"]] = r["dist_delete"]
for r in one:
    if r["what"] == "build":
        print(f"| main as built | 0 | | | | | | | {r['mean_deg']:.2f} | {r['p1_deg']} | {r['no_in']} | {r['unreachable']} | | |")
    elif r["what"] == "one":
        ratio = r["dist_delete"] / a_dist[r["pct"]] if a_dist.get(r["pct"]) else 0
        print(
            f"| {r['arm']} | {r['pct']} | {r['rewritten']:,} | {r['pruned']:,} | {r['dist_delete']:,} | {ratio:.3f} | {r['cpu_delete_ms']:.0f} | {r['blocks_copied']:,}/{r['blocks_total']:,} | {r['mean_deg']:.2f} | {r['p1_deg']} | {r['no_in']} | {r['unreachable']} | "
            + " / ".join(f"{x:.4f}" for x in r["recall"]) + " | " + " / ".join(f"{x:,}" for x in r["evals"]) + " |"
        )
    elif r["what"] == "bar":
        print(
            f"| bar (built over live) | {r['pct']} | | | | | | | {r['mean_deg']:.2f} | {r['p1_deg']} | {r['no_in']} | {r['unreachable']} | "
            + " / ".join(f"{x:.4f}" for x in r["recall"]) + " | " + " / ".join(f"{x:,}" for x in r["evals"]) + " |"
        )

cyc_path = here / "cycles.jsonl"
if not cyc_path.exists():
    sys.exit(0)
cyc = [json.loads(l) for l in cyc_path.read_text().splitlines() if l.startswith("{")]
cyc = [r for r in cyc if r["what"] == "cycle"]
arms = []
for r in cyc:
    if r["arm"] not in arms:
        arms.append(r["arm"])
print()
print("## ten cycles: recall@10 ef10 / ef50, mean degree, unreachable, delete-step distances (M), delete-step CPU ms")
print("| cycle | " + " | ".join(arms) + " |")
print("|---|" + "---|" * len(arms))
for c in range(1, 11):
    cells = []
    for a in arms:
        r = next((x for x in cyc if x["arm"] == a and x["cycle"] == c), None)
        if r is None:
            cells.append("")
            continue
        cells.append(
            f"{r['recall'][0]:.4f} / {r['recall'][1]:.4f}, deg {r['mean_deg']:.1f}, unr {r['unreachable']}, "
            f"{r['dist_delete']/1e6:.1f}M, {r['cpu_delete_ms']:.0f} ms"
        )
    print(f"| {c} | " + " | ".join(cells) + " |")
print()
print("| arm | evals/q ef10 c1 -> c10 | evals/q ef50 c1 -> c10 | p1 deg c1 -> c10 | no in-link max | pruned c1 -> c10 | delete distances, 10 cycles | delete CPU s, 10 cycles | stranded+rescued+lost sum |")
print("|---|---|---|---|---|---|---|---|---|")
for a in arms:
    rs = [x for x in cyc if x["arm"] == a]
    print(
        f"| {a} | {rs[0]['evals'][0]} -> {rs[-1]['evals'][0]} | {rs[0]['evals'][1]} -> {rs[-1]['evals'][1]} | {rs[0]['p1_deg']} -> {rs[-1]['p1_deg']} | {max(x['no_in'] for x in rs)} | "
        f"{rs[0]['pruned']:,} -> {rs[-1]['pruned']:,} | {sum(x['dist_delete'] for x in rs):,} | {sum(x['cpu_delete_ms'] for x in rs)/1e3:.1f} | {sum(x['stranded'] + x['rescued'] + x['lost'] for x in rs)} |"
    )
b0 = here / "bar0.jsonl"
if b0.exists():
    for l in b0.read_text().splitlines():
        r = json.loads(l)
        if r["what"] == "bar0":
            print(f"\nas-built main over the same {r['live']:,} vectors: recall " + " / ".join(f"{x:.4f}" for x in r["recall"]) + ", evals " + " / ".join(str(x) for x in r["evals"]))
