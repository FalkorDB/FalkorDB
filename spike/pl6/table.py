"""PL6 (#4030): mode 5's writer cap arms (C: the hard cap, N: no cap, P: paced), from
spike/pl6/out (PL5's table.py, with the writer waits split by reason).

  table.py <out dir> [arms...]
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["C", "Cb", "N", "P", "Pb"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
N = {a: 1_000_000 for a in ORDER}
MODE = {a: "4" for a in ORDER}
THREADS = {a: 2 for a in ORDER}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a, f=2):
    return f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f}" if len(a) else "–"


def in_spans(t, spans):
    out = np.zeros(len(t), dtype=bool)
    for a0, a1 in spans:
        out |= (t >= a0) & (t < a1)
    return out


def hist_pct(h, p):
    """The p-th percentile of a histogram of graph counts (bucket i = i graphs)."""
    tot = sum(h)
    if tot == 0:
        return float("nan")
    need = tot * p / 100.0
    acc = 0
    for i, c in enumerate(h):
        acc += c
        if acc >= need:
            return i
    return len(h) - 1


col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    n = N[a]
    lat = np.array([x[1] for x in json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))["lat"]]) * 1000
    logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = [f for f in logs if f.get("kind") == "wait"]
    tasks = [f for f in logs if f.get("kind") == "plfold"]
    steps_b = [f for f in logs if f.get("kind") not in ("wait", "plfold", "plhold")]
    merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    tl = t_last - t0
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
    after30 = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30)
    spans = [(m["t_start"] / 1e9, m["t_end"] / 1e9) for m in merges]
    dur = in_spans(rd[:, 0], spans)
    busy = sum(max(0.0, min(b, t_last) - max(x, t0)) for x, b in spans)
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    rss = max((s["rss"] for s in S), default=0) / 2**20
    load1 = [s["load1"] for s in S]
    frecs = [s.get("mw_frozen_recs") or 0 for s in S if t0 <= s["t"] <= t_last + 60]
    rec = {r["ef"]: r["recall"] for r in get(a, "recall")}
    gpr = ing["q_graphs"] / max(1, ing["q_count"])
    h = [ing.get(f"pl_qg_{i}", 0) for i in range(33)]
    hmax = max((i for i, c in enumerate(h) if c), default=0)
    m_live = np.array([m["taken_live"] for m in merges])
    m_recs = np.array([m["taken_live"] + m.get("taken_tombs", 0) for m in merges])
    m_cpu = sum(m["cpu_total"] for m in merges) / 1e9
    m_vec = sum(m["taken_live"] + m.get("taken_tombs", 0) for m in merges)
    m_wall = np.array([(m["t_end"] - m["t_start"]) / 1e9 for m in merges])
    m_fixed = sum(m.get("cpu_walk", 0) + m.get("ns_entry", 0) + m.get("ns_delete", 0) + m.get("ns_blocks", 0) for m in merges) / 1e9
    m_graphs = [m["taken_graphs"] for m in merges]
    REASONS = ("paced", "cap_graphs", "cap_vecs", "cap_both")
    by_reason = {}
    for w in waits:
        k = w.get("reason") or {1: "cap_graphs", 2: "cap_vecs", 3: "cap_both"}.get(w.get("why", 0), "cap")
        by_reason.setdefault(k, []).append(w["ns"] / 1e6)
    wms = np.array([w["ns"] for w in waits]) / 1e6
    paced = [w for w in waits if w.get("reason") == "paced"]
    tot = lambda k: ing.get(k, 0) + ing.get(k + "_settle", 0)
    c = {
        "r_load": lat3(ms[in_load]),
        "r_after30": lat3(ms[after30]),
        "rmerge": f"{lat3(ms[in_load & dur])} ({int((in_load & dur).sum()):,}) / {lat3(ms[in_load & ~dur])} ({int((in_load & ~dur).sum()):,})",
        "busy": f"{busy / tl * 100:.0f}%",
        "graphs": f"{gpr:.2f}; median {hist_pct(h, 50)}, p99 {hist_pct(h, 99)}, max {hmax}",
        "load": f"{ing['secs']}",
        "write": lat3(lat, 1) + f" / {lat.max():.1f}",
        "wcpu": f"{ing['write_cpu_s'] * 1e6 / n:.1f}",
        "waits": "; ".join(
            f"{ {'paced': 'paced', 'cap_graphs': 'hard cap by graphs', 'cap_vecs': 'hard cap by vectors', 'cap_both': 'hard cap by both'}.get(k, k)} "
            + (f"{len(by_reason[k])}, {sum(by_reason[k]) / 1000:.2f} s, max {max(by_reason[k]):.0f} ms" if by_reason.get(k) else "0")
            for k in REASONS) + (f"; other {sum(len(v) for k, v in by_reason.items() if k not in REASONS)}" if any(k not in REASONS for k in by_reason) else ""),
        "pace": (f"r {min(w['r'] for w in paced):,.0f}-{max(w['r'] for w in paced):,.0f} vectors/s (median {pct([w['r'] for w in paced], 50):,.0f}); "
                 f"waits at r/2 {sum(w.get('half', 0) for w in paced)}; ended early by a publish {sum(w.get('early', 0) for w in paced)}; "
                 f"wait p50 {pct([w['ns'] / 1e6 for w in paced], 50):.0f} ms") if paced else "–",
        "wslow": f"{int((lat > 1000).sum())} over 1 s, {int((lat > 500).sum())} over 0.5 s",
        "merges": (f"{len(merges)}; vectors p50 {pct(m_recs, 50):,.0f}, max {m_recs.max():,}; graphs per merge max {max(m_graphs)}") if merges else "–",
        "mcpu": (f"{m_cpu * 1e6 / max(1, m_vec):.0f} µs per vector; {m_cpu:.0f} s; fixed part {m_fixed / max(1e-9, m_cpu) * 100:.0f}%") if merges else "–",
        "mwall": (f"p50 {pct(m_wall, 50):.2f} s, max {m_wall.max():.2f} s") if merges else "–",
        "backlog": f"{max(frecs, default=0):,} records in frozen graphs (sampled)" + (f"; {ing.get('fc_unfolded_vecs_max', 0):,} entries not in main (at publishes)" if MODE[a] == "4" else ""),
        "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached)"),
        "recall": " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)),
        "rss": f"{rss:,.0f}",
        "load1": f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–",
    }
    if MODE[a] == "4":
        cn = max(1, ing.get("pl_comp_ns", 0))
        g = [ing.get(k, 0) / cn for k in ("pl_g_merge", "pl_g_sealed", "pl_g_open", "pl_g_fold", "pl_g_wait")]
        c["split"] = (f"main 1 + merge input {g[0]:.2f} + sealed waiting {g[1]:.2f} + open P {g[2]:.2f} "
                      f"+ fold inputs behind it {g[3]:.2f} + waiting {g[4]:.2f} = {1 + sum(g):.2f}")
        f_load = [f for f in tasks if t0 * 1e9 <= f["t_end"] < t_last * 1e9]
        f_in = [f["inputs"] for f in tasks]
        f_cpu = sum(f["ns_cpu"] for f in tasks) / 1e9
        f_vec = sum(f["vectors"] for f in tasks)
        bands = [(0, 5000), (5000, 20000), (20000, 50001)]
        by = []
        for lo, hi in bands:
            fs = [f for f in tasks if lo <= f["p_live"] < hi and f["vectors"] > 0]
            if fs:
                by.append(f"P {lo // 1000}-{hi // 1000}k: {sum(f['ns_cpu'] for f in fs) / 1e3 / max(1, sum(f['vectors'] for f in fs)):.0f} ({len(fs):,})")
        fw = np.array([f["ns_wall"] for f in tasks]) / 1e6
        c["folds"] = (f"{len(tasks):,} steps, {len(f_load) / tl:.1f}/s during the load; graphs per step mean {np.mean(f_in):.2f}, max {max(f_in)}; "
                      f"{f_cpu:.1f} s CPU, {f_cpu * 1e6 / max(1, f_vec):.0f} µs per vector ({f_vec:,}); wall p50 {pct(fw, 50):.0f} ms") if tasks else "–"
        c["fband"] = "; ".join(by) or "–"
        c["seals"] = (f"{tot('pl_seal_min')} at a step's publish (merger free), {tot('pl_seal_ask')} on request (no step in flight), "
                      f"{tot('pl_seal_pmax')} at P_MAX, {tot('pl_seal_idle')} quiet, {tot('pl_seal_lone')} lone; discarded folds {tot('pl_discarded')}")
        hn, hns, hmx = tot("pl_hold_fold_n"), tot("pl_ns_hold_fold"), max(ing.get("pl_ns_hold_fold_max", 0), ing.get("pl_ns_hold_fold_max_settle", 0) + ing.get("pl_ns_hold_fold_max", 0))
        holds = [f for f in logs if f.get("kind") == "plhold"]
        hf = np.array([f["ns"] for f in holds if f["what"] == "fold"]) / 1e6
        hm = np.array([f["ns"] for f in holds if f["what"] == "min"]) / 1e6
        c["holds"] = ((f"for a fold step: {len(hf)}, {hf.sum() / 1000:.2f} s, median {pct(hf, 50):.0f} ms, max {hf.max():.0f} ms" if len(hf) else "for a fold step: 0")
                      + (f"; for the minimum: {len(hm)}, {hm.sum() / 1000:.2f} s, median {pct(hm, 50):.0f} ms, max {hm.max():.0f} ms" if len(hm) else "; for the minimum: 0"))
    else:
        c["split"] = "–"
        fcpu = ing.get("fc_ns_cpu", 0) / 1e9
        c["folds"] = (f"{ing.get('fc_published', 0):,} steps ({ing.get('fc_published', 0) / tl:.1f}/s); "
                      f"graphs per step {ing.get('fc_inputs', 0) / max(1, ing.get('fc_published', 0) + ing.get('fc_discarded', 0)):.2f}; "
                      f"{fcpu:.1f} s CPU, {fcpu * 1e6 / max(1, ing.get('fc_vectors', 0)):.0f} µs per vector; discarded {ing.get('fc_discarded', 0)}")
        c["fband"] = "–"
        c["seals"] = "–"
        c["holds"] = "–"
    col[a] = c

LABELS = [
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"),
    ("r_after30", "reads in the 30 s after the last write, ms"),
    ("graphs", "graphs per read during the load: mean; median, p99, max"),
    ("split", "graphs per read, time-averaged split (mode 5)"),
    ("rmerge", "reads during a merge / none running, p50 / p99 / p99.9 ms (reads)"),
    ("busy", "share of the load with a merge running"),
    ("merges", "merges"), ("mcpu", "merge CPU"), ("mwall", "merge wall time"),
    ("folds", "fold steps"), ("fband", "fold CPU µs per vector by P's size"), ("seals", "seals"), ("holds", "the free merger's waits (seal waiting for a step / for the minimum)"),
    ("waits", "writer waits by reason: count, total, max"), ("pace", "the pacer (P arms)"), ("load", "load time, s"),
    ("write", "write latency p50 / p99 / p99.9 / max, ms"), ("wslow", "slow writes"), ("wcpu", "writer CPU per vector, µs"),
    ("backlog", "most not yet in main"), ("one", "last write → one graph, s"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("rss", "RSS peak, MiB"), ("load1", "Mac load average (1 min)"),
]
NAMES = {"C": "C: hard cap (control)", "Cb": "Cb: hard cap, repeat", "N": "N: no writer cap",
         "P": "P: paced", "Pb": "Pb: paced, repeat"}
print("| | " + " | ".join(NAMES.get(a, a) for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
