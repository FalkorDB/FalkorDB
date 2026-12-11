"""PL5 (#4030): mode 5 (the open P sealed on the merger's request) against design B, from
spike/pl5/out (PL4's table.py, with mode 5's seal and hold rows).

  table.py <out dir> [arms...]
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["M1", "M1b", "M1c", "B1", "B1b", "B1c", "P2", "P4", "Q2", "Q4"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
N = {a: 1_000_000 for a in ORDER}
MODE = {a: ("4" if a[0] in "MP" else "B") for a in ORDER}
THREADS = {a: (2 if a in ("P2", "Q2") else 4) for a in ORDER}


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
    m_cpu = sum(m["cpu_total"] for m in merges) / 1e9
    m_vec = sum(m["taken_live"] + m.get("taken_tombs", 0) for m in merges)
    m_wall = np.array([(m["t_end"] - m["t_start"]) / 1e9 for m in merges])
    m_fixed = sum(m.get("cpu_walk", 0) + m.get("ns_entry", 0) + m.get("ns_delete", 0) + m.get("ns_blocks", 0) for m in merges) / 1e9
    m_graphs = [m["taken_graphs"] for m in merges]
    why = {1: [0, 0.0], 2: [0, 0.0], 3: [0, 0.0], 0: [0, 0.0]}
    for w in waits:
        k = w.get("why", 0)
        why.setdefault(k, [0, 0.0])
        why[k][0] += 1
        why[k][1] += w["ns"] / 1e9
    wms = np.array([w["ns"] for w in waits]) / 1e6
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
        "waits": (f"{len(waits)}; {wms.sum() / 1000:.2f} s; max {wms.max():.0f} ms; by reason "
                  + ", ".join(f"{ {1: 'graphs', 2: 'vectors', 3: 'both', 0: 'fold cap'}.get(k, k)} {v[0]} ({v[1]:.2f} s)" for k, v in why.items() if v[0])) if waits else "0",
        "merges": (f"{len(merges)}; vectors p50 {pct(m_live, 50):,.0f} ({m_live.min():,}-{m_live.max():,}); graphs per merge max {max(m_graphs)}") if merges else "–",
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
    ("waits", "writer waits"), ("load", "load time, s"),
    ("write", "write latency p50 / p99 / p99.9 / max, ms"), ("wcpu", "writer CPU per vector, µs"),
    ("backlog", "most not yet in main"), ("one", "last write → one graph, s"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("rss", "RSS peak, MiB"), ("load1", "Mac load average (1 min)"),
]
NAMES = {"M1": "M1: mode 5", "M1b": "M1b: mode 5, repeat", "M1c": "M1c: mode 5, third", "B1": "B1: design B",
         "B1b": "B1b: design B, repeat", "B1c": "B1c: design B, third", "P2": "P2: mode 5, 2 threads, paced",
         "P4": "P4: mode 5, 4 threads, paced", "Q2": "Q2: design B, 2 threads, paced", "Q4": "Q4: design B, 4 threads, paced"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
