"""AR (#4030): mode 5 against v6.2.1 at 0 workers on t2a ARM, from spike/ar/out.

  table.py <out dir> [arms...]

Per-arm columns (PL5's table.py, with a rel column kind), then the verdict: ours' p99 and p99.9
during the load against rel's, per pair of runs and over both runs pooled.
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["R1", "R2", "O1", "O2", "O3"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
KIND = {a: ("rel" if a[0] == "R" else "ours") for a in ORDER}
N = 1_000_000


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat4(a, f=2):
    return (f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f} / {a.max():.{f}f}"
            if len(a) else "–")


def in_spans(t, spans):
    out = np.zeros(len(t), dtype=bool)
    for a0, a1 in spans:
        out |= (t >= a0) & (t < a1)
    return out


def hist_pct(h, p):
    tot = sum(h)
    if tot == 0:
        return float("nan")
    need, acc = tot * p / 100.0, 0
    for i, c in enumerate(h):
        acc += c
        if acc >= need:
            return i
    return len(h) - 1


reads_load = {}
col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    tl = t_last - t0
    lat = np.array([x[1] for x in json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))["lat"]]) * 1000
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    ok = rd[:, 3] == 1
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last) & ok
    after30 = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30) & ok
    reads_load[a] = ms[in_load]
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    rss = max((s["rss"] for s in S), default=0) / 2**20
    rc = {r["ef"]: r for r in get(a, "recall")}
    cnt = get(a, "count")
    c = {
        "r_load": lat4(ms[in_load]) + f" ({int(in_load.sum()):,} reads)",
        "r_after30": lat4(ms[after30]) + f" ({int(after30.sum()):,})",
        "errors": f"{int((~ok).sum())}",
        "load": f"{ing['secs']} ({N / ing['secs']:,.0f} vectors/s)",
        "write": f"{pct(lat, 50):.0f} / {pct(lat, 99):.0f} / {lat.max():.0f}",
        "recall": " / ".join(f"{rc[ef]['recall']:.4f}".lstrip("0") if ef in rc else "–" for ef in (10, 40, 100)),
        "idle": " ; ".join(f"ef {ef}: {rc[ef]['p50_ms']:.2f} / {rc[ef]['p99_ms']:.2f}" for ef in (10, 40, 100) if ef in rc),
        "count": f"{cnt[0]['count']:,}" if cnt else "–",
        "rss": f"{rss:,.0f}",
        "load1": (f"{min(s['load1'] for s in S):.1f}-{max(s['load1'] for s in S):.1f}" if S else "–"),
    }
    if KIND[a] == "ours":
        merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
        logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
        waits = [f for f in logs if f.get("kind") == "wait"]
        spans = [(m["t_start"] / 1e9, m["t_end"] / 1e9) for m in merges]
        dur = in_spans(rd[:, 0], spans)
        busy = sum(max(0.0, min(b, t_last) - max(x, t0)) for x, b in spans)
        h = [ing.get(f"pl_qg_{i}", 0) for i in range(33)]
        hmax = max((i for i, v in enumerate(h) if v), default=0)
        cn = max(1, ing.get("pl_comp_ns", 0))
        g = [ing.get(k, 0) / cn for k in ("pl_g_merge", "pl_g_sealed", "pl_g_open", "pl_g_fold", "pl_g_wait")]
        m_live = np.array([m["taken_live"] for m in merges])
        m_cpu = sum(m["cpu_total"] for m in merges) / 1e9
        m_vec = sum(m["taken_live"] + m.get("taken_tombs", 0) for m in merges)
        wms = np.array([w["ns"] for w in waits]) / 1e6
        frecs = [s.get("mw_frozen_recs") or 0 for s in S if t0 <= s["t"] <= t_last + 60]
        c.update({
            "graphs": (f"{ing['q_graphs'] / max(1, ing['q_count']):.2f}; median {hist_pct(h, 50)}, p99 {hist_pct(h, 99)}, max {hmax}; "
                       f"main 1 + merge input {g[0]:.2f} + sealed waiting {g[1]:.2f} + open P {g[2]:.2f} + fold inputs {g[3]:.2f} + waiting {g[4]:.2f}"),
            "rmerge": (f"{pct(ms[in_load & dur], 99):.2f} / {pct(ms[in_load & ~dur], 99):.2f} p99; merge running {busy / tl * 100:.0f}% of the load"),
            "waits": (f"{len(waits)}; {wms.sum() / 1000:.2f} s; max {wms.max():.0f} ms" if waits else "0"),
            "merges": (f"{len(merges)}; vectors p50 {pct(m_live, 50):,.0f}, max {m_live.max():,}; {m_cpu * 1e6 / max(1, m_vec):.0f} µs CPU per vector; graphs per merge max {max(m['taken_graphs'] for m in merges)}") if merges else "–",
            "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached)"),
            "backlog": f"{max(frecs, default=0):,} records in frozen graphs (sampled); {ing.get('fc_unfolded_vecs_max', 0):,} not in main (at publishes)",
            "discarded": f"{ing.get('pl_discarded', 0) + ing.get('pl_discarded_settle', 0)}",
            "wcpu": f"{ing['write_cpu_s'] * 1e6 / N:.0f}",
        })
    col[a] = c

LABELS = [
    ("r_load", "reads during the load, p50 / p99 / p99.9 / max ms"),
    ("r_after30", "reads in the 30 s after the last write, p50 / p99 / p99.9 / max ms"),
    ("errors", "reader errors"),
    ("load", "load time, s"), ("write", "write latency p50 / p99 / max, ms"), ("wcpu", "writer CPU per vector, µs"),
    ("graphs", "graphs per read during the load (ours): mean; median, p99, max; split"),
    ("rmerge", "reads during a merge / none running (ours)"),
    ("waits", "writer waits (ours)"), ("merges", "merges (ours)"), ("discarded", "fold steps discarded (ours)"),
    ("one", "last write → one graph, s (ours)"), ("backlog", "most not yet in main (ours)"),
    ("count", "count(n) after"), ("recall", "recall@10 at ef 10 / 40 / 100"),
    ("idle", "idle reads after the load, p50 / p99 ms"),
    ("rss", "RSS peak, MiB"), ("load1", "load average (1 min) during the run"),
]
NAMES = {"R1": "R1: v6.2.1, 0 workers", "R2": "R2: v6.2.1, repeat", "O1": "O1: mode 5, 4 threads",
         "O2": "O2: mode 5, repeat", "O3": "O3: mode 5, 2 threads"}
print("| | " + " | ".join(NAMES[a] for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")

# The verdict: ours' p99 / p99.9 during the load against rel's.
print()
print("Verdict (reads during the load, ms): ours against rel")
pairs = [("O1", "R1"), ("O2", "R2")] + [("O3", r) for r in ("R1", "R2")]
for o, r in pairs:
    if o in reads_load and r in reads_load:
        a, b = reads_load[o], reads_load[r]
        for p in (99, 99.9):
            x, y = pct(a, p), pct(b, p)
            print(f"  {o} vs {r} p{p}: ours {x:.2f}, rel {y:.2f}, ours/rel {x / y:.2f}x -> "
                  f"{'meets' if x <= y else 'misses by %.2f ms' % (x - y)}")
po = [reads_load[a] for a in ("O1", "O2") if a in reads_load]
pr = [reads_load[a] for a in ("R1", "R2") if a in reads_load]
if po and pr:
    a, b = np.concatenate(po), np.concatenate(pr)
    for p in (50, 99, 99.9):
        x, y = pct(a, p), pct(b, p)
        print(f"  pooled O1+O2 vs R1+R2 p{p}: ours {x:.2f}, rel {y:.2f}, ours/rel {x / y:.2f}x")
