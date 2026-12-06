"""G2: tables from out/g2.jsonl (timed 'lat' rows only; 'warm' passes are untimed warm-ups).
Per engine and ef: median [min-max] over rounds of p50, p99, server CPU per query, counters. Then ours
interpolated (linearly in recall, between its two neighbouring ef points) to today's recall at ef 40."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "out", "g2.jsonl"))]
lat = [r for r in rows if r.get("what") == "lat" and r.get("srv") in ("ours", "today") and r.get("vflat", [0])[0] == 0]
keys = ["p50_ms", "p99_ms", "mean_ms", "server_cpu_us", "instr_per_q", "cycles_per_q", "ipc", "pcore_cycle_share"]


def med(xs):
    return float(np.median(xs))


def fmt(xs, nd=3):
    return f"{np.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


cells = {}
for r in lat:
    cells.setdefault((r["srv"], r["ef"]), []).append(r)
print(f"rounds per cell: {sorted({(k, len(v)) for k, v in cells.items()})}")
print(f"load average at timed cells: {min(r['load'] for r in lat):.1f}-{max(r['load'] for r in lat):.1f}")
print(f"timed-cell pageins (server): max {max(r.get('pageins', 0) for r in lat)}; "
      f"system decompressions per cell: median {med([r.get('sys_decompressions', 0) for r in lat]):.0f}, "
      f"max {max(r.get('sys_decompressions', 0) for r in lat)}")
print()
print("| engine | ef | recall@10 | dist/query | p50 ms | p99 ms | server CPU us/query | instr/query (M) | cycles/query (k) | IPC | P-core cycle share |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
summary = {}
for (srv, ef), rs in sorted(cells.items()):
    rec = rs[0]["recall"]
    ev = rs[0].get("evals", "n/a")
    summary[(srv, ef)] = dict(recall=rec, **{k: med([r[k] for r in rs]) for k in keys})
    print(f"| {srv} | {ef} | {rec:.4f} | {ev} | {fmt([r['p50_ms'] for r in rs])} | {fmt([r['p99_ms'] for r in rs])} | "
          f"{fmt([r['server_cpu_us'] for r in rs], 1)} | {med([r['instr_per_q'] for r in rs]) / 1e6:.3f} | "
          f"{med([r['cycles_per_q'] for r in rs]) / 1e3:.0f} | {med([r['ipc'] for r in rs]):.2f} | "
          f"{med([r['pcore_cycle_share'] for r in rs]):.3f} |")

t = summary[("today", 40)]
ours = sorted([(v["recall"], ef, v) for (s, ef), v in summary.items() if s == "ours"])
for (r0, e0, v0), (r1, e1, v1) in zip(ours, ours[1:]):
    if r0 <= t["recall"] <= r1:
        f = (t["recall"] - r0) / (r1 - r0)
        print(f"\nEqual recall {t['recall']:.4f} (today's ef 40): ours interpolated between ef {e0} and {e1} (f = {f:.3f})")
        for k in keys:
            o = v0[k] + f * (v1[k] - v0[k])
            print(f"  {k:20s} ours {o:12.4f}   today's {t[k]:12.4f}   ratio {o / t[k]:.3f}")
        break

# per-round ratio at equal recall: ours ef 30/40 interpolated per round vs today's ef 40 the same round
print("\nPer round, p50 and server CPU ratio ours(interp.)/today's ef 40:")
by = {}
for r in lat:
    by.setdefault(r["tag"], {})[(r["srv"], r["ef"])] = r
for tag in sorted(by, key=lambda x: int(x[1:])):
    d = by[tag]
    if ("today", 40) in d and ("ours", 30) in d and ("ours", 40) in d:
        a, b, tt = d[("ours", 30)], d[("ours", 40)], d[("today", 40)]
        f = (tt["recall"] - a["recall"]) / (b["recall"] - a["recall"])
        p = a["p50_ms"] + f * (b["p50_ms"] - a["p50_ms"])
        c = a["server_cpu_us"] + f * (b["server_cpu_us"] - a["server_cpu_us"])
        print(f"  {tag}: p50 {p:.4f} vs {tt['p50_ms']:.4f} = {p / tt['p50_ms']:.3f}; CPU {c:.1f} vs {tt['server_cpu_us']:.1f} = "
              f"{c / tt['server_cpu_us']:.3f}; load {tt['load']:.1f}")
