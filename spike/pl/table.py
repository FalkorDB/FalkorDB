"""PL (#4030): the pipeline arms, from spike/pl/out.   table.py <out dir>"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = ("B1", "B1b", "B2", "L", "S1", "S1b", "S2")
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
N = {a: (1_000_000 if a[0] in "BL" else 200_000) for a in ORDER}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a, f=2):
    return f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f}" if len(a) else "–"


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
    col[a] = {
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
    ("merges", "merges"), ("unf", "most graphs in the list / entries unfolded (sampled at writes)"),
    ("waits", "writer waits"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"),
    ("r_after30", "reads in the 30 s after the last write, ms"),
    ("graphs", "graphs per read during the load"),
    ("r_after", "reads after one graph, ms"), ("one", "last write → one graph, s"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("main", "main's live nodes at the end"), ("rss", "server RSS peak (sampled), MiB"),
    ("load1", "Mac load average (1 min)"),
]
NAMES = {"B1": "B1: 1M batches, 1 folder", "B1b": "B1b: repeat", "B2": "B2: 1M batches, 2 folders",
         "L": "L: 1M batches, 1 merge thread, 2 folders", "S1": "S1: 200k single, 1 folder",
         "S1b": "S1b: repeat", "S2": "S2: 200k single, 2 folders"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
