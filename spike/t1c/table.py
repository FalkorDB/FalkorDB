"""SPIKE T1c tables: one cycle, the per-cycle rows, and recall at equal distances against T1b's
12-point bar curve (spike/t1b/bar0_curve.out), linear between the bar's neighbouring points."""
import json
import sys
from pathlib import Path

L = Path(__file__).resolve().parent
T1B = L.parent / "t1b"


def lines(p):
    out = []
    for s in Path(p).read_text().splitlines():
        s = s.strip()
        if s.startswith("{"):
            out.append(json.loads(s))
    return out


bar = next(x for x in lines(T1B / "bar0_curve.out") if x["what"] == "bar0_curve")["curve"]
bar_pts = sorted((e, r) for _, r, e in bar)


def bar_at(ev):
    pts = bar_pts
    if ev <= pts[0][0]:
        (e0, r0), (e1, r1) = pts[0], pts[1]
    elif ev >= pts[-1][0]:
        (e0, r0), (e1, r1) = pts[-2], pts[-1]
    else:
        for (e0, r0), (e1, r1) in zip(pts, pts[1:]):
            if e0 <= ev <= e1:
                break
    return r0 + (r1 - r0) * (ev - e0) / (e1 - e0)


def cell(ef, r, e):
    return f"{r:.4f} ({e:,}) Δ{r - bar_at(e):+.3f}"


print("## one cycle")
print("| arm | del | rewritten | pruned | delete dist | CPU ms | mean / p1 deg | no_in / unreach | r@10 ef 10 / 50 / 100 | evals | walk unmarked |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for x in lines(L / "one_cycle.out"):
    if x["what"] == "one":
        r, e = x["recall"], x["evals"]
        print(
            f"| {x['arm']} | {x['pct']}% | {x['rewritten']:,} | {x['pruned']:,} | {x['dist_delete'] / 1e6:.1f}M | "
            f"{x['cpu_delete_ms']:,.0f} | {x['mean_deg']:.2f} / {x['p1_deg']} | {x['no_in']} / {x['unreachable']} | "
            f"{r[0]:.4f} / {r[1]:.4f} / {r[2]:.4f} | {e[0]} / {e[1]} / {e[2]} | {x['walk']['unmarked']} |"
        )
    elif x["what"] == "bar":
        r, e = x["recall"], x["evals"]
        print(
            f"| bar | {x['pct']}% | | | | | {x['mean_deg']:.2f} / {x['p1_deg']} | {x['no_in']} / {x['unreachable']} | "
            f"{r[0]:.4f} / {r[1]:.4f} / {r[2]:.4f} | {e[0]} / {e[1]} / {e[2]} | |"
        )

cyc = {}
for name, f in [("C3p", "cycles_c3p.out"), ("C3f", "cycles_c3f.out")]:
    if (L / f).exists():
        cyc[name] = [x for x in lines(L / f) if x["what"] == "cycle"]
cyc["C3/71 (T1b)"] = [x for x in lines(T1B / "cycles_c3.out") if x["what"] == "cycle"]

print("\n## cycles (every 5th)")
print("| arm | cycle | mean / p1 deg | ≥R / at width | unreach / no_in | r@10 ef 10 (evals) Δ | rewritten | pruned | delete dist | CPU s | stranded / rescued / lost |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, rows in cyc.items():
    for x in rows:
        if x["cycle"] in (1, 5, 10, 15, 20):
            c = x["curve"][0]
            print(
                f"| {name} | {x['cycle']} | {x['mean_deg']:.2f} / {x['p1_deg']} | {x['at_r']:.3f} / {x['at_width']:.3f} | "
                f"{x['unreachable']} / {x['no_in']} | {cell(*c)} | {x['rewritten']:,} | {x['pruned']:,} | "
                f"{x['dist_delete'] / 1e6:.1f}M | {x['cpu_delete_ms'] / 1e3:.2f} | {x['stranded']} / {x['rescued']} / {x['lost']} |"
            )

print("\n## checkpoints: recall@10 (evals) Δ vs the 12-point bar at equal evals")
print("| ef | bar | " + " | ".join(f"{n} c10 | {n} c20" for n in cyc) + " |")
print("|---|---|" + "---|---|" * len(cyc))
for k, ef in enumerate([10, 20, 50, 100]):
    b = next(p for p in bar if p[0] == ef)
    row = [f"| {ef} | {b[1]:.4f} ({b[2]:,})"]
    for name, rows in cyc.items():
        for c in (10, 20):
            x = next((x for x in rows if x["cycle"] == c), None)
            if x is None or len(x["curve"]) < 4:
                row.append("—")
            else:
                row.append(cell(*x["curve"][k]))
    print(" | ".join(row) + " |")

print("\n## steady state (mean of cycles 16-20), delete step")
for name, rows in cyc.items():
    s = [x for x in rows if 16 <= x["cycle"] <= 20]
    if s:
        d = sum(x["dist_delete"] for x in s) / len(s)
        c = sum(x["cpu_delete_ms"] for x in s) / len(s)
        m = sum(x["mean_deg"] for x in s) / len(s)
        pr = sum(x["pruned"] for x in s) / len(s)
        print(f"{name}: dist {d / 1e6:.1f}M, cpu {c:,.0f} ms, pruned {pr:,.0f}, mean deg {m:.2f} (n={len(s)})")
for x in lines(L / "one_cycle.out"):
    if x["what"] == "one" and x["pct"] == 5:
        print(f"one-cycle {x['arm']} 5%: dist {x['dist_delete'] / 1e6:.1f}M, cpu {x['cpu_delete_ms']:,.0f} ms")
