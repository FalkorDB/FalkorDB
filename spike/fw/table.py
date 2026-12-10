"""FW (#4030): one table across the arms from spike/fw/out, beside MF's ARM run.   table.py <out dir>"""
import json, os, sys
import numpy as np

OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ARMS = [a for a in ("C", "S", "S2", "T", "T1") if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]


def get(arm, phase, **kw):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase
            and all(r.get(k) == v for k, v in kw.items())]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a):
    return f"{pct(a, 50):.2f} / {pct(a, 99):.2f} / {pct(a, 99.9):.2f}" if len(a) else "–"


# MF on ARM (spike/mf/out/table.out), for the last column
MF = {"load": "287.5", "batch": "289 / 351 / 375", "waits": "0", "wait": "–", "P": "80,000",
      "fold": "201 (P < 50k), 315 (50-100k)", "r_load": "1.79 / 2.94 / 3.78", "r_last": "2.43 / 3.46 / 4.10",
      "r_after": "1.25 / 1.67 / 2.65", "graphs": "4.35", "one": "33.7", "recall": ".8353 / .9762 / .9960",
      "rss": "2,063 (VmHWM)", "merges": "79"}

col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    graphs = [r["graph"] for r in get(a, "writes")]
    wr = get(a, "writes")
    lat = np.concatenate([np.array([x[1] for x in json.load(open(os.path.join(OUT, f"{a}.{g}.writes.json")))["lat"]]) * 1000
                          for g in graphs])
    folds = [json.loads(x) for x in open(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = [f for f in folds if f["kind"] == "wait"]
    steps = [f for f in folds if f["kind"] == "fold" and f.get("vectors", 0) > 0]
    wms = np.array([w["ns"] for w in waits]) / 1e6
    # reads, all graphs' readers together
    rd = np.concatenate([np.load(os.path.join(OUT, f"{a}.{g}.reader.npy")) for g in graphs])
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    ms = rd[:, 1] * 1000
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
    last60 = (rd[:, 0] >= t_last - 60) & (rd[:, 0] < t_last)
    after = rd[:, 0] >= t_one
    S = json.load(open(os.path.join(OUT, f"{a}.samples.json")))
    sl = [s for s in S if t0 <= s["t"] <= t_last and s.get("q_count") is not None]
    gpr = (sl[-1]["q_graphs"] - sl[0]["q_graphs"]) / max(1, sl[-1]["q_count"] - sl[0]["q_count"]) if len(sl) > 1 else float("nan")
    rss = max((s["rss"] for s in S), default=0) / 2**20
    load1 = [s["load1"] for s in S]
    # fold cost by P band (p_live after the step)
    bands = []
    for lo, hi in ((0, 50_000), (50_000, 100_000), (100_000, 200_000), (200_000, 400_000), (400_000, 10**9)):
        xs = [f["ns_cpu"] / 1e3 / f["vectors"] for f in steps if lo <= f["p_live"] < hi]
        if xs:
            bands.append(f"{np.median(xs):.0f} ({lo // 1000}-{'' if hi > 10**8 else hi // 1000}k, {len(xs)})")
    # waits against P: P's size at the last fold step that ended before the wait began
    wp = []
    for w in waits:
        before = [f for f in steps if f["t_end"] <= w["t_start"]]
        wp.append(before[-1]["p_live"] if before else 0)
    rec = {r["ef"]: r["recall"] for r in get(a, "recall")}
    if len(graphs) > 1:
        rr = {}
        for ef in (10, 40, 100):
            rr[ef] = np.mean([r["recall"] for r in get(a, "recall") if r["ef"] == ef])
        rec = rr
    merges = sum(1 for x in open(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip())
    col[a] = {
        "load": f"{ing['secs']}" + (" (" + ", ".join(f"{r['graph']} {r['secs']}" for r in wr) + ")" if len(wr) > 1 else ""),
        "batch": f"{pct(lat, 50):.0f} / {pct(lat, 99):.0f} / {lat.max():.0f}",
        "waits": f"{len(waits)}" + (f" ({ing['fc_waits']} counted)" if ing.get("fc_waits") != len(waits) else ""),
        "wait": (f"{wms.sum() / 1000:.1f} s; {pct(wms, 50):.0f} / {pct(wms, 99):.0f} / {wms.max():.0f}" if len(wms) else "–"),
        "wait_p": (f"{min(wp):,}-{max(wp):,} (median {int(np.median(wp)):,})" if wp else "–"),
        "P": f"{ing.get('fc_p_max') or 0:,}",
        "fold": "; ".join(bands) or "–",
        "r_load": lat3(ms[in_load]), "r_last": lat3(ms[last60]), "r_after": lat3(ms[after]),
        "graphs": f"{gpr:.2f}",
        "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached: cap)"),
        "recall": " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)),
        "rss": f"{rss:,.0f} (sampled)",
        "merges": f"{merges}",
        "load1": f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–",
    }

LABELS = [
    ("load", "load time, s"), ("batch", "write batch p50 / p99 / max, ms"),
    ("waits", "writer waits"), ("wait", "waited: total; p50 / p99 / max ms"),
    ("wait_p", "P's size when the waits began"), ("P", "P's largest (live)"),
    ("fold", "fold µs CPU per vector, median by P band (steps)"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"), ("r_last", "reads, last 60 s of the load"),
    ("r_after", "reads, 30 s after one graph"), ("graphs", "graphs per read during the load"),
    ("one", "last write → one graph, s"), ("merges", "merges"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("rss", "server RSS peak, MiB"), ("load1", "Mac load average (1 min)"),
]
NAMES = {"C": "C: 4 merge threads", "S": "S: 1 merge thread", "S2": "S2: 1 thread, merges held", "T": "T: two graphs of 500k", "T1": "T1: two graphs, 1 merge thread each"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " | MF, ARM (4 merge threads) |")
print("|---|" + "---|" * (len(ARMS) + 1))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + f" | {MF.get(k, '–')} |")
