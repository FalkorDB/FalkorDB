"""WC (#4030): today's design against design B, from spike/wc/out.   table.py <out dir>"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)

OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ARMS = [a for a in ("B0", "B0b", "B1", "B1b", "B2", "B2b", "B3", "B3b", "S0", "S0b", "S1", "S1b", "S1c", "S0c") if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
N = {a: (1_000_000 if a[0] == "B" else 200_000) for a in ("B0", "B0b", "B1", "B1b", "B2", "B2b", "B3", "B3b", "S0", "S0b", "S1", "S1b", "S1c", "S0c")}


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
    steps = [f for f in logs if f["kind"] == "fold"]
    pub = [f for f in steps if f["published"]]
    wms = np.array([w["ns"] for w in waits]) / 1e6
    merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    m_in = [m for m in merges if m["t_start"] / 1e9 < t_last]
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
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
    fold_cpu = sum(f["ns_cpu"] for f in pub) / 1e9
    fold_cpu_all = sum(f["ns_cpu"] for f in steps) / 1e9
    fold_vec = sum(f["vectors"] for f in pub)
    inputs = [f.get("inputs", 1) for f in pub]
    m_cpu = sum(m["cpu_total"] for m in merges) / 1e9
    col[a] = {
        "load": f"{ing['secs']}",
        "rate": f"{n / ing['secs']:,.0f}",
        "write": lat3(lat, 2) + f" / {lat.max():.1f}",
        "wcpu": f"{ing['write_cpu_s'] * 1e6 / n:.1f}",
        "pcpu": f"{(ing.get('proc_cpu_ingest_s') or float('nan')) * 1e6 / n:.0f}",
        "freezes": f"{ing['freezes']:,}",
        "fold": (f"{len(pub):,} published ({ing['fc_discarded']:,} discarded); "
                 f"{np.mean(inputs):.2f} / {max(inputs)} graphs per step (mean / max)") if pub else "–",
        "fcpu": (f"{fold_cpu:.1f} s ({fold_cpu_all - fold_cpu:.1f} wasted); "
                 f"{fold_cpu * 1e6 / max(1, fold_vec):.0f} µs per vector folded ({fold_vec:,})") if pub else "–",
        "merges": f"{len(m_in)} during the load, {len(merges)} in all; {m_cpu:.0f} s CPU",
        "unf": f"{ing.get('fc_unfolded_max')} / {ing.get('fc_unfolded_vecs_max'):,}" if ing.get('fc_unfolded_vecs_max') is not None else "–",
        "waits": f"{len(waits)}" + (f"; {wms.sum() / 1000:.2f} s; p50 {pct(wms, 50):.0f}, max {wms.max():.0f} ms" if len(wms) else ""),
        "r_load": lat3(ms[in_load]), "r_after": lat3(ms[after]),
        "graphs": f"{gpr:.2f}; per second p50 {pct(per_s, 50):.1f}, p99 {pct(per_s, 99):.1f}, max {max(per_s, default=float('nan')):.1f}; one read max {ing.get('fc_q_graphs_max')}",
        "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached)"),
        "recall": " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)),
        "rss": f"{rss:,.0f}",
        "load1": f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–",
    }

LABELS = [
    ("load", "load time, s"), ("rate", "vectors per second"),
    ("write", "write latency p50 / p99 / p99.9 / max, ms"),
    ("wcpu", "writer thread CPU per vector, µs"), ("pcpu", "server CPU per vector during the load, µs"),
    ("freezes", "graphs frozen"), ("fold", "fold steps"), ("fcpu", "fold CPU"),
    ("merges", "merges"), ("unf", "most graphs / entries waiting to be folded"),
    ("waits", "writer waits"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"), ("graphs", "graphs per read during the load"),
    ("r_after", "reads after one graph, ms"), ("one", "last write → one graph, s"),
    ("recall", "recall@10 ef 10 / 40 / 100"), ("rss", "server RSS peak (sampled), MiB"),
    ("load1", "Mac load average (1 min)"),
]
NAMES = {"B0": "B0: 1M batches, today", "B1": "B1: 1M batches, design B",
         "S0": "S0: 200k single, today", "S1": "S1: 200k single, design B",
         "B0b": "B0b: repeat", "B1b": "B1b: repeat", "S0b": "S0b: repeat", "S1b": "S1b: repeat",
         "B2": "B2: P frozen at F, first build", "B2b": "B2b: repeat",
         "B3": "B3: P frozen at F (every full graph waits)", "B3b": "B3b: repeat", "S1c": "S1c: repeat", "S0c": "S0c: repeat"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
