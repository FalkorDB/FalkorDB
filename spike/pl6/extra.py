"""PL6 (#4030): per arm, a write's own time (its latency less the writer waits inside it), the
merger's throughput, and the time from the first write to one graph. From spike/pl6/out.

  extra.py <out dir> [arms...]
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ARMS = [a for a in (sys.argv[2:] or ["C", "Cb", "N", "P", "Pb"])
        if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


print("| | " + " | ".join(ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
col = {}
for a in ARMS:
    ing = [r for r in rows if r["arm"] == a and r["phase"] == "ingest"][0]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    lat = json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))["lat"]
    logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = sorted((w["t_start"] / 1e9, w["ns"] / 1e9) for w in logs if w.get("kind") == "wait")
    merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    own, inwait, bef, aft = [], [], [], []
    for s, l in lat:
        ws = [(ts, ns) for ts, ns in waits if s - 0.001 <= ts <= s + l]
        w = sum(ns for ts, ns in ws)
        own.append((l - w) * 1000)
        inwait.append(w * 1000)
        if w >= 0.010:
            bef.append((ws[0][0] - s) * 1000)
            aft.append((s + l - ws[0][0] - w) * 1000)
    own = np.array(own)
    in_load = [m for m in merges if t0 * 1e9 <= m["t_end"] <= t_last * 1e9 and m["published"]]
    mv = sum(m["taken_live"] + m.get("taken_tombs", 0) for m in in_load)
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    sl = [s for s in S if t0 <= s["t"] <= t_last]
    # entries not in main against the cap (max(10% of main, 65,536)) and S (half of it), sampled
    # main's size at a sample: the last merge published by then (main before it + what it took;
    # no deletes in this load). The samples carry no main count.
    pubs = sorted((m["t_end"] / 1e9, m["main_live"] + m["taken_live"]) for m in merges if m["published"])
    above_s = above_34 = above_cap = 0
    for s in sl:
        b = s.get("mw_frozen_recs") or 0
        main = max((v for t, v in pubs if t <= s["t"]), default=0)
        cap = max(int(main * 0.10), 65536)
        above_s += b > cap // 2
        above_34 += b > cap // 4 * 3
        above_cap += b > cap
    n = max(1, len(sl))
    end_backlog = next((s.get("mw_frozen_recs") for s in S if s["t"] >= t_last), None)
    col[a] = {
        "own": f"{pct(own, 50):.1f} / {pct(own, 99):.1f} / {own.max():.1f}",
        "split": (f"{len(aft)} writes; before the wait p50 {pct(bef, 50):.0f} ms; after it p50 {pct(aft, 50):.0f}, p99 {pct(aft, 99):.0f} ms") if aft else "–",
        "mrate": f"{mv / (t_last - t0):,.0f} vectors/s ({len(in_load)} merges published during the load)",
        "total": f"{t_one - t0:.1f} (load {t_last - t0:.1f} + {t_one - t_last:.1f})",
        "end": f"{end_backlog:,}" if end_backlog is not None else "–",
        "share": f"above S {above_s / n * 100:.0f}%, above 3/4 of the cap {above_34 / n * 100:.0f}%, above the cap {above_cap / n * 100:.0f}% ({n} samples)",
    }
LABELS = [("own", "a write's own time (latency less its waits) p50 / p99 / max, ms"),
          ("split", "writes with a wait of 10 ms or more: the write before and after the wait"),
          ("mrate", "merger throughput during the load"),
          ("total", "first write → one graph, s"),
          ("end", "not yet in main at the last write (sampled)"),
          ("share", "share of the load's 1 s samples with entries not in main")]
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a][k] for a in ARMS) + " |")
