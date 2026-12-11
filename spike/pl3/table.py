"""PL3 (#4030): PL2 with a one-graph merge, from spike/pl3/out.

  table.py <out dir>             the PL3 arms' table
  table.py <out dir> rmerge ARM  reads during the load split by whether a merge ran (any driver's
                                 outputs: ARM.mw.reader.npy, ARM.merges.jsonl, rows.jsonl)
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = ("P1", "P1b", "P2", "P2d", "PS")
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
N = {"P1": 1_000_000, "P1b": 1_000_000, "P2": 1_000_000, "P2d": 1_000_000, "PS": 200_000}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a, f=2):
    return f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f}" if len(a) else "–"


def merge_spans(merges):
    return [(m["t_start"] / 1e9, m["t_end"] / 1e9) for m in merges]


def in_spans(t, spans):
    """Whether each time in t falls inside a merge's run."""
    out = np.zeros(len(t), dtype=bool)
    for a0, a1 in spans:
        out |= (t >= a0) & (t < a1)
    return out


def rmerge(out, arm):
    rows_ = [json.loads(x) for x in open(os.path.join(out, "rows.jsonl"))]
    ing = [r for r in rows_ if r["arm"] == arm and r["phase"] == "ingest"][0]
    rd = np.load(op(os.path.join(out, f"{arm}.mw.reader.npy"), "rb"))
    merges = [json.loads(x) for x in op(os.path.join(out, f"{arm}.merges.jsonl")) if x.strip()]
    load = (rd[:, 0] >= ing["t0"]) & (rd[:, 0] < ing["t_last"])
    dur = in_spans(rd[:, 0], merge_spans(merges))
    ms = rd[:, 1] * 1000
    t_load = ing["t_last"] - ing["t0"]
    busy = sum(max(0.0, min(b, ing["t_last"]) - max(a, ing["t0"])) for a, b in merge_spans(merges))
    return (f"during a merge {int((load & dur).sum()):,} reads, {lat3(ms[load & dur])}; "
            f"none running {int((load & ~dur).sum()):,}, {lat3(ms[load & ~dur])}; "
            f"merges ran {busy / t_load * 100:.0f}% of the load")


def gsplit(out, arm):
    """The same split for any driver's outputs (WC's folds have no t_push: fold steps count from
    their start)."""
    rows_ = [json.loads(x) for x in open(os.path.join(out, "rows.jsonl"))]
    ing = [r for r in rows_ if r["arm"] == arm and r["phase"] == "ingest"][0]
    t0, t_last = ing["t0"], ing["t_last"]
    tl = t_last - t0
    merges = [json.loads(x) for x in op(os.path.join(out, f"{arm}.merges.jsonl")) if x.strip()]
    gpr = ing["q_graphs"] / max(1, ing["q_count"])
    g_merge = sum(max(0.0, min(m["t_end"] / 1e9, t_last) - max(m["t_start"] / 1e9, t0)) * m["taken_graphs"] for m in merges) / tl
    return f"{gpr:.2f} = main 1 + the merge's input {g_merge:.2f} + the rest {gpr - 1 - g_merge:.2f}"


if len(sys.argv) > 2 and sys.argv[2] == "rmerge":
    print(sys.argv[3], rmerge(OUT, sys.argv[3]))
    print(sys.argv[3], gsplit(OUT, sys.argv[3]))
    sys.exit(0)

col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    n = N[a]
    lat = np.array([x[1] for x in json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))["lat"]]) * 1000
    logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = [f for f in logs if f["kind"] == "wait"]
    tasks = [f for f in logs if f["kind"] == "plfold"]
    folds = [f for f in tasks if not f["refold"]]
    refolds = [f for f in tasks if f["refold"]]
    wms = np.array([w["ns"] for w in waits]) / 1e6
    merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    m_in = [m for m in merges if m["t_start"] / 1e9 < t_last]
    m_live = np.array([m["taken_live"] for m in merges])
    m_graphs = np.array([m["taken_graphs"] for m in merges])
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
    after30 = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30)
    after = rd[:, 0] >= t_one
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    sl = [s for s in S if t0 <= s["t"] <= t_last and s.get("q_count") is not None]
    per_s = []
    for x, y in zip(sl, sl[1:]):
        dq = y["q_count"] - x["q_count"]
        if dq > 0:
            per_s.append((y["q_graphs"] - x["q_graphs"]) / dq)
    gpr = ing["q_graphs"] / max(1, ing["q_count"])
    rss = max((s["rss"] for s in S), default=0) / 2**20
    load1 = [s["load1"] for s in S]
    rec = {r["ef"]: r["recall"] for r in get(a, "recall")}
    f_cpu = sum(f["ns_cpu"] for f in folds) / 1e9
    r_cpu = sum(f["ns_cpu"] for f in refolds) / 1e9
    f_vec = sum(f["vectors"] for f in folds)
    r_vec = sum(f["vectors"] for f in refolds)
    f_in = [f["inputs"] for f in folds]
    r_in = [f["inputs"] for f in refolds]
    ooo = sum(f["out_of_order"] for f in tasks)
    # A fold of new graphs that publishes while a re-fold runs finished before an older task:
    # the re-fold's Ps are older than every graph not yet folded (no fold of graphs finished out
    # of order: `ooo`).
    ooo_r = sum(1 for y in folds if y["published"] and any(x["t_start"] < y["t_end"] < x["t_end"] for x in refolds))
    disc = sum(1 - f["published"] for f in tasks)
    m_cpu = sum(m["cpu_total"] for m in merges) / 1e9
    q_wait = [(f["t_start"] - f["t_push"]) / 1e6 for f in tasks]
    why = {1: 0, 2: 0, 3: 0}
    why_ms = {1: 0.0, 2: 0.0, 3: 0.0}
    for w in waits:
        k = w.get("why", 0)
        if k in why:
            why[k] += 1
            why_ms[k] += w["ns"] / 1e6
    m_vec = sum(m["taken_live"] + m.get("taken_tombs", 0) for m in merges)
    m_fixed = sum(m.get("cpu_walk", 0) + m.get("ns_entry", 0) + m.get("ns_delete", 0) + m.get("ns_blocks", 0) for m in merges) / 1e9
    bands = [(0, 5000), (5000, 20000), (20000, 50001), (50001, 10**9)]
    by_band = []
    for lo, hi in bands:
        fs = [f for f in folds if lo <= f["p_live"] < hi and f["vectors"] > 0]
        if fs:
            c = sum(f["ns_cpu"] for f in fs) / 1e3 / max(1, sum(f["vectors"] for f in fs))
            by_band.append(f"P {lo // 1000}-{min(hi, 10**6) // 1000}k: {c:.0f} ({len(fs):,})")
    in_e = [f["in_entries"] for f in folds]
    holds = [f for f in logs if f["kind"] == "plhold"]
    hf = np.array([h["ns"] for h in holds if h["what"] == "fold"]) / 1e6
    hm = np.array([h["ns"] for h in holds if h["what"] == "min"]) / 1e6
    tot = lambda k: ing.get(k, 0) + ing.get(k + "_settle", 0)
    # A fold published out of order waited for the older fold still in flight: the wait is until
    # the next fold that published at a lower position (an approximation: positions shift as runs
    # are replaced, and an older head fold counts too).
    pub = sorted([f for f in tasks if f["published"]], key=lambda f: f["t_end"])
    ooo_w = []
    for i, f in enumerate(pub):
        if f["out_of_order"]:
            nxt = next((g for g in pub[i + 1:] if g["at"] < f["at"]), None)
            if nxt is not None:
                ooo_w.append((nxt["t_end"] - f["t_end"]) / 1e6)
    # Where a read's graphs come from, time-averaged over the load: main (a query skips an empty
    # graph, and design B never publishes W), the merge's input from its start to its end, an
    # in-flight fold's inputs from its push to its publish, and the rest (graphs waiting,
    # unclaimed).
    tl = t_last - t0
    def tavg(spans):
        return sum(max(0.0, min(b, t_last) - max(x, t0)) * k for x, b, k in spans) / tl
    g_merge = tavg([(m["t_start"] / 1e9, m["t_end"] / 1e9, m["taken_graphs"]) for m in merges])
    g_fold = tavg([(f["t_push"] / 1e9, f["t_end"] / 1e9, f["inputs"]) for f in tasks])
    g_main = 1.0
    col[a] = {
        "gsplit": f"{gpr:.2f} = main {g_main:.0f} + the merge's input {g_merge:.2f} + in-flight folds' inputs {g_fold:.2f} + waiting {gpr - g_main - g_merge - g_fold:.2f}",
        "hfolds": f"{tot('pl_head_folds'):,} head folds; second-level re-insertions {tot('pl_vec_reins'):,} = {tot('pl_vec_reins') / n:.2f} per vector written",
        "hold_fold": (f"{len(hf)}; {hf.sum() / 1000:.2f} s in all; p50 {pct(hf, 50):.0f}, p99 {pct(hf, 99):.0f}, max {hf.max():.0f} ms") if len(hf) else "0",
        "hold_min": (f"{len(hm)}; {hm.sum() / 1000:.2f} s in all; p50 {pct(hm, 50):.0f}, p99 {pct(hm, 99):.0f}, max {hm.max():.0f} ms") if len(hm) else "0",
        "ooo_wait": (f"{len(ooo_w)} waited; p50 {pct(ooo_w, 50):.0f}, max {max(ooo_w):.0f} ms") if ooo_w else "0",
        "rmerge": rmerge(OUT, a),
        "why": f"graphs {why[1]} ({why_ms[1] / 1000:.2f} s), entries {why[2]} ({why_ms[2] / 1000:.2f} s), both {why[3]} ({why_ms[3] / 1000:.2f} s)" if waits else "–",
        "msize": f"p50 {pct(m_live, 50):,.0f}, min {m_live.min():,}, max {m_live.max():,}" if len(merges) else "–",
        "mcpu": f"{m_cpu * 1e6 / max(1, m_vec):.0f}; fixed part {m_fixed:.1f} s = {m_fixed / max(1e-9, m_cpu) * 100:.0f}% of merge CPU" if len(merges) else "–",
        "midle": f"{ing.get('pl_idle_merges', 0) + ing.get('pl_idle_merges_settle', 0)} by the quiet second; free with the head below the minimum {ing.get('pl_below_min', 0) + ing.get('pl_below_min_settle', 0)} times",
        "fsize": (f"inputs p50 {pct(f_in, 50):.0f} graphs (max {max(f_in)}); entries in p50 {pct(in_e, 50):,.0f} (max {max(in_e):,}); runs cut by P_MAX {ing.get('pl_cut_by_pmax', 0)}") if folds else "–",
        "fband": "; ".join(by_band) if by_band else "–",
        "reins": f"{f_vec:,} vectors inserted by folds = {f_vec / n:.2f} per vector written" if folds else "0",
        "load": f"{ing['secs']}",
        "rate": f"{n / ing['secs']:,.0f}",
        "write": lat3(lat, 2) + f" / {lat.max():.1f}",
        "wcpu": f"{ing['write_cpu_s'] * 1e6 / n:.1f}",
        "pcpu": f"{(ing.get('proc_cpu_ingest_s') or float('nan')) * 1e6 / n:.0f}",
        "freezes": f"{ing['freezes']:,}",
        "folds": (f"{len(folds):,} ({ing.get('pl_quiet_tasks', 0) + ing.get('pl_quiet_tasks_settle', 0)} by the quiet second); "
                  f"{np.mean(f_in):.1f} / {max(f_in)} graphs per task (mean / max); "
                  f"{f_cpu:.1f} s CPU, {f_cpu * 1e6 / max(1, f_vec):.0f} µs per vector ({f_vec:,})") if folds else "–",
        "refolds": (f"{len(refolds):,}; {np.mean(r_in):.1f} / {max(r_in)} entries per re-fold; "
                    f"{r_cpu:.1f} s CPU, {r_cpu * 1e6 / max(1, r_vec):.0f} µs per vector ({r_vec:,} re-inserted)") if refolds else "0",
        "extra": f"{r_cpu / max(1e-9, f_cpu) * 100:.0f}% of the first folds' CPU" if refolds else "0",
        "ooo": f"{ooo + ooo_r:,} of {len(tasks):,} tasks ({ooo} before an older fold, {ooo_r} while an older re-fold ran); {disc} discarded",
        "qwait": f"p50 {pct(q_wait, 50):.1f}, p99 {pct(q_wait, 99):.1f}, max {max(q_wait, default=float('nan')):.0f} ms" if q_wait else "–",
        "blocked": f"{ing.get('pl_head_blocked', 0) + ing.get('pl_head_blocked_settle', 0)} times; {(ing.get('pl_ns_head_blocked', 0) + ing.get('pl_ns_head_blocked_settle', 0)) / 1e9:.2f} s in all",
        "list": f"{max(ing.get('pl_list_max', 0), 0)}; one read max {ing.get('fc_q_graphs_max')}",
        "merges": (f"{len(m_in)} during the load, {len(merges)} in all; {m_cpu:.0f} s CPU; "
                   f"vectors per merge p50 {pct(m_live, 50):,.0f}, max {m_live.max():,}; entries per merge p50 {pct(m_graphs, 50):.0f}, max {m_graphs.max()}") if len(merges) else "–",
        "unf": f"{ing.get('fc_unfolded_max')} / {ing.get('fc_unfolded_vecs_max'):,}" if ing.get('fc_unfolded_vecs_max') is not None else "–",
        "waits": f"{len(waits)}" + (f"; {wms.sum() / 1000:.2f} s; p50 {pct(wms, 50):.0f}, max {wms.max():.0f} ms" if len(wms) else ""),
        "r_load": lat3(ms[in_load]), "r_after30": lat3(ms[after30]), "r_after": lat3(ms[after]),
        "graphs": f"{gpr:.2f}; per second p50 {pct(per_s, 50):.1f}, p99 {pct(per_s, 99):.1f}, max {max(per_s, default=float('nan')):.1f}; one read max {ing.get('fc_q_graphs_max')}",
        "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached)"),
        "recall": " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)),
        "rss": f"{rss:,.0f}",
        "main": f"{json.load(op(os.path.join(OUT, f'{a}.vstats.json')))['mw_main_live']:,}",
        "load1": f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–",
    }

LABELS = [
    ("load", "load time, s"), ("rate", "vectors per second"),
    ("write", "write latency p50 / p99 / p99.9 / max, ms"),
    ("wcpu", "writer thread CPU per vector, µs"), ("pcpu", "server CPU per vector during the load, µs"),
    ("freezes", "graphs frozen"), ("folds", "fold tasks"), ("refolds", "re-folds"),
    ("extra", "extra fold CPU (re-folds)"), ("ooo", "folds that finished before an older one"),
    ("qwait", "fold task queue wait"), ("blocked", "merger held by a head not ready"),
    ("list", "most graphs in the list (at a fold's publish)"),
    ("hfolds", "head folds; second-level re-insertions"),
    ("hold_fold", "merger held by a head fold (episodes)"), ("hold_min", "merger waiting for the minimum (episodes)"),
    ("ooo_wait", "out-of-order Ps waiting behind an empty head"),
    ("merges", "merges"), ("msize", "vectors per merge"), ("mcpu", "merge CPU µs per vector; fixed part (walk, entry, delete, blocks)"),
    ("midle", "merges below the minimum"),
    ("fsize", "fold inputs"), ("fband", "fold CPU µs per vector by P's size (folds)"), ("reins", "fold insertions"),
    ("unf", "most graphs in the list / entries not in main (sampled)"),
    ("waits", "writer waits"), ("why", "writer waits by reason (count, total)"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"),
    ("r_after30", "reads in the 30 s after the last write, ms"),
    ("graphs", "graphs per read during the load"),
    ("rmerge", "reads during the load by whether a merge ran, p50 / p99 / p99.9 ms"),
    ("gsplit", "graphs per read, time-averaged split"),
    ("r_after", "reads after one graph, ms"), ("one", "last write → one graph, s"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("main", "main's live nodes at the end"), ("rss", "server RSS peak (sampled), MiB"),
    ("load1", "Mac load average (1 min)"),
]
NAMES = {"P1": "PL3 P1: 1M batches, 1 folder", "P1b": "PL3 P1b: P1 repeated", "P2": "PL3 P2: 1M batches, 2 folders", "P2d": "PL3 P2d: P2, every 4th fold delayed 800 ms", "PS": "PL3 PS: 200k single, 1 folder"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
