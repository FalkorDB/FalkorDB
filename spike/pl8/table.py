"""PL8 (#4030): fewer graphs from a big write (B: as it is, G: W grows to P_MAX, F: the writer
folds its own frozen graphs), from spike/pl8/out. PL7's table plus the graphs each big commit
published and the writer's CPU per vector.

  table.py <out dir> [arms...]
"""
import bisect, gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["B", "G", "F", "G2", "B2", "F2"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
NAMES = {"B": "B: W freezes at 4,096 (control)", "G": "G: W grows to 50,000", "F": "F: the writer folds its graphs",
         "G2": "G2: G again", "B2": "B2: B again", "F2": "F2: F again"}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a, f=2):
    return f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f}" if len(a) else "–"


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


def qg(s):
    return [s.get(f"pl_qg_{i}") or 0 for i in range(33)]


def hdiff(s1, s0):
    return [a - b for a, b in zip(qg(s1), qg(s0))]


def hdesc(h):
    tot = sum(h)
    if not tot:
        return "–"
    mean = sum(i * c for i, c in enumerate(h)) / tot
    mx = max(i for i, c in enumerate(h) if c)
    return f"{mean:.2f}; p99 {hist_pct(h, 99)}, max {mx}{'+' if mx == 32 else ''}"


REASON = {"paced": "paced", "paced_cut": "paced, cut at W_max", "cap_graphs": "hard cap by graphs",
          "cap_vecs": "hard cap by vectors", "cap_both": "hard cap by both",
          "capw_graphs": "hard cap by graphs, bounded", "capw_vecs": "hard cap by vectors, bounded",
          "capw_both": "hard cap by both, bounded"}


def wait_summary(ws):
    by = {}
    for w in ws:
        if w["ns"] <= 0:
            continue
        by.setdefault(w["reason"], []).append(w["ns"] / 1e6)
    if not by:
        return "none"
    return "; ".join(f"{REASON.get(k, k)} {len(v)}, {sum(v) / 1000:.2f} s, max {max(v):,.0f} ms"
                     for k, v in sorted(by.items(), key=lambda kv: list(REASON).index(kv[0]) if kv[0] in REASON else 99))


col, extra = {}, {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    WJ = json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))
    W, BIG = WJ["lat"], WJ.get("big", [])
    wa = np.array([x[0] for x in W])
    lat = np.array([x[1] for x in W]) * 1000
    nv = np.array([x[2] for x in W])
    big = [i for i in range(len(W)) if nv[i] >= 100_000]
    logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = [f for f in logs if f.get("kind") == "wait"]
    for w in waits:
        t = w["t_start"] / 1e9
        k = bisect.bisect_right(wa, t) - 1
        w["write"] = k if k >= 0 and t <= wa[k] + lat[k] / 1000 + 0.001 else -1
    merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    merges.sort(key=lambda m: m["t_end"])
    m_t = np.array([m["t_end"] / 1e9 for m in merges])
    m_cum = np.cumsum([m["taken_live"] for m in merges]) if merges else np.array([])

    def main_at(t):
        k = bisect.bisect_right(m_t, t)
        return int(m_cum[k - 1]) if k else 0

    def cap_at(t):
        return max(int(0.1 * main_at(t)), 65_536)

    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    S_load = [s for s in S if t0 <= s["t"] <= t_last]
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
    after_last = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30)
    pp = os.path.join(OUT, f"{a}.ping.npy")
    pg = np.load(op(pp, "rb")) if os.path.exists(pp) or os.path.exists(pp + ".gz") else None
    rss = max((s["rss"] for s in S), default=0) / 2**20
    load1 = [s["load1"] for s in S]
    rec = {r["ef"]: r["recall"] for r in get(a, "recall")}
    cnt = next((r["count"] for r in get(a, "count")), None)
    h_load = [ing.get(f"pl_qg_{i}", 0) for i in range(33)]
    # The backlog: sampled once a second, and at each write's pacing decision (B arms log all).
    bl = [(s["t"], s.get("fc_unfolded_vecs") or 0) for s in S if t0 <= s["t"] <= t_one + 1]
    over = [(t, b, cap_at(t)) for t, b in bl if b > cap_at(t)]
    peak = max((b for _, b in bl), default=0)
    peak_w = max((w.get("backlog", 0) for w in waits), default=0)
    c = {
        "write": lat3(lat, 1) + f" / {lat.max():,.1f}",
        "w1s": f"{int((lat > 1000).sum())} / {int((lat > 500).sum())}",
        "waits": wait_summary(waits),
        "overpaced": str(sum(1 for w in waits if w["reason"] == "over_cap_paced")) if any(w["reason"] == "over_cap_paced" for w in waits) else "–",
        "load": f"{ing['secs']}",
        "r_load": lat3(ms[in_load]),
        "r_after_last": lat3(ms[after_last]),
        "gpr": hdesc(h_load) + f" (most one read searched: {ing.get('fc_q_graphs_max')})",
        "peak": f"{max(peak, peak_w):,} (sampled {peak:,}; at a write {peak_w:,})",
        "over_s": f"{len(over)} s" + (f"; most over the cap {max(b - cp for _, b, cp in over):,} (backlog {max(b for _, b, _ in over):,})" if over else ""),
        "one": f"{ing['one_graph_after_last_s']} / {round(t_one - t0, 1)}" + ("" if ing["one_graph_reached"] else " (not reached)"),
        "recall": " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)) if rec else "–",
        "count": f"{cnt:,}" if cnt is not None else "–",
        "rss": f"{rss:,.0f}",
        "load1": f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–",
        "ping": "–",
        "merger": "–",
    }
    if pg is not None and len(pg):
        pl = pg[(pg[:, 0] >= t0) & (pg[:, 0] < t_last)][:, 1] * 1000
        c["ping"] = f"{pct(pl, 50):.2f} / {pct(pl, 99):.2f} / {pl.max():.2f} ({len(pl):,})" if len(pl) else "–"
    if merges:
        lm = [m for m in merges if t0 * 1e9 <= m["t_end"] <= t_last * 1e9]
        c["merger"] = f"{sum(m['taken_live'] for m in lm) / max(1e-9, t_last - t0):,.0f}"
    # Per big write.
    for j, bi in enumerate(big):
        e = wa[bi] + lat[bi] / 1000
        nxt = wa[big[j + 1]] if j + 1 < len(big) else t_one
        after = list(range(bi + 1, min(len(W), bi + 51)))
        la = lat[after]
        wj = [w for w in waits if w["write"] in after]
        r30 = (rd[:, 0] >= e) & (rd[:, 0] < e + 30)
        s_in = [s for s in S if e <= s["t"] <= nxt]
        s30 = [s for s in S if e <= s["t"] <= e + 30]
        h30 = hdiff(s30[-1], s30[0]) if len(s30) > 1 else []
        # The most graphs a read searched after this big write: the largest bucket that grew in
        # any one second, until the next big write (or one graph).
        gmax = 0
        for s0, s1 in zip(s_in, s_in[1:]):
            d = hdiff(s1, s0)
            gmax = max([gmax] + [i for i, x in enumerate(d) if x > 0])
        # The seconds above the cap in a row from this big write's commit.
        run = []
        for t, b in bl:
            if t < e:
                continue
            if b > cap_at(t):
                run.append((t, b, cap_at(t)))
            elif run or t > e + 5:
                break
        ov = run
        # Contiguous seconds above the cap from this big write.
        c[f"big{j}"] = f"{lat[bi] / 1000:.2f} s"
        if j < len(BIG):
            b = BIG[j]
            c[f"pub{j}"] = f"{b['mw_apply_graphs']} (freezes counted {b['freezes']})"
            c[f"bcpu{j}"] = (f"{b['mw_ns_apply_cpu'] / max(1, b['mw_apply_entries']) / 1e3:.1f} µs apply, "
                             f"{b['mw_ns_write_cpu'] / max(1, b['mw_apply_entries']) / 1e3:.1f} µs whole write"
                             + (f"; F's fold {b['mw_ns_f_fold_cpu'] / 1e9:.2f} s over {b['mw_f_fold_vecs']:,} vectors" if b.get("mw_f_fold_vecs") else ""))
        c[f"gmax{j}"] = str(gmax) + ("+" if gmax == 32 else "")
        c[f"after{j}"] = (f"{pct(la, 50):,.0f} / {pct(la, 99):,.0f} / {la.max():,.0f}" if len(la) else "–")
        c[f"afterw{j}"] = wait_summary(wj)
        c[f"r30_{j}"] = lat3(ms[r30])
        c[f"g30_{j}"] = (hdesc(h30) + f"; most in any second until the next big write {gmax}") if h30 else "–"
        c[f"over{j}"] = (f"{len(ov)} s in a row; peak {max(b for _, b, _ in ov):,} against a cap of {ov[0][2]:,}" if ov else "0 s")
        if ov:
            rin = (rd[:, 0] >= e) & (rd[:, 0] < ov[-1][0] + 1)
            c[f"rover{j}"] = lat3(ms[rin]) + f" ({int(rin.sum()):,} reads over {ov[-1][0] + 1 - e:.0f} s)"
        pk = max((s.get("fc_unfolded_vecs") or 0 for s in s_in), default=0)
        c[f"peak{j}"] = f"{pk:,}"
        if pg is not None and len(pg):
            # PINGs during the big write itself.
            pb = pg[(pg[:, 0] >= wa[bi]) & (pg[:, 0] < e)][:, 1] * 1000
            c[f"pingbig{j}"] = f"{pct(pb, 99):.2f} / {pb.max():.2f} ({len(pb)})" if len(pb) else "–"
    # The pacer's state after the big writes (B arms log every decision).
    dec = [w for w in waits if w["reason"] in ("paced", "paced_cut")]
    if dec and any("debt_ns" in w for w in dec):
        c["debt"] = f"max {max(w['debt_ns'] for w in dec) / 1e9:.1f} s; cut waits {sum(w.get('cut', 0) for w in dec)}; writes paced over a cap {sum(w.get('over', 0) for w in dec)}; at r/2 {sum(w.get('half', 0) for w in dec)}; ended early {sum(w.get('early', 0) for w in dec)}"
    else:
        c["debt"] = "–"
    # The writer's CPU per entry: all writes, the big writes, the small writes.
    if "all_mw_ns_apply_cpu" in ing:
        ac, ae, wc_ = ing["all_mw_ns_apply_cpu"], ing["all_mw_apply_entries"], ing["all_mw_ns_write_cpu"]
        bc = sum(b["mw_ns_apply_cpu"] for b in BIG)
        be = sum(b["mw_apply_entries"] for b in BIG)
        bw = sum(b["mw_ns_write_cpu"] for b in BIG)
        c["wcpu_all"] = f"{ac / max(1, ae) / 1e3:.1f} / {wc_ / max(1, ae) / 1e3:.1f} ({ae:,} entries; apply {ac / 1e9:.1f} s)"
        c["wcpu_big"] = f"{bc / max(1, be) / 1e3:.1f} / {bw / max(1, be) / 1e3:.1f} ({be:,} entries; apply {bc / 1e9:.1f} s)"
        c["wcpu_small"] = f"{(ac - bc) / max(1, ae - be) / 1e3:.1f} / {(wc_ - bw) / max(1, ae - be) / 1e3:.1f} ({ae - be:,} entries)"
        c["graphs_all"] = f"{ing['all_mw_apply_graphs']:,} (most at one commit {ing.get('mw_apply_graphs_max')})"
        if ing.get("all_mw_f_fold_vecs"):
            c["ffold"] = f"{ing['all_mw_ns_f_fold_cpu'] / 1e9:.2f} s over {ing['all_mw_f_fold_vecs']:,} vectors ({ing['all_mw_ns_f_fold_cpu'] / ing['all_mw_f_fold_vecs'] / 1e3:.1f} µs each)"
    col[a] = c

LABELS = [
    ("big0", "**big write 1: its own latency**"),
    ("pub0", "graphs its commit published"),
    ("bcpu0", "its writer CPU per entry"),
    ("gmax0", "most graphs a read searched after it (until the next big write)"),
    ("after0", "the 50 writes after big write 1: p50 / p99 / max, ms"),
    ("afterw0", "their waits by reason (count, total, max)"),
    ("peak0", "most not in main after big write 1 (sampled)"),
    ("over0", "above the hard cap from big write 1's commit (1 s samples)"),
    ("rover0", "reads from its commit until back under the cap, p50 / p99 / p99.9 ms"),
    ("r30_0", "reads in the 30 s after big write 1, p50 / p99 / p99.9 ms"),
    ("g30_0", "graphs per read in those 30 s: mean; p99, max"),
    ("pingbig0", "PING during big write 1: p99 / max ms (n)"),
    ("big1", "**big write 2: its own latency**"),
    ("pub1", "graphs its commit published"),
    ("bcpu1", "its writer CPU per entry"),
    ("gmax1", "most graphs a read searched after it (until the next big write)"),
    ("after1", "the 50 writes after big write 2: p50 / p99 / max, ms"),
    ("afterw1", "their waits by reason"),
    ("peak1", "most not in main after big write 2 (sampled)"),
    ("over1", "above the hard cap from big write 2's commit (1 s samples)"),
    ("rover1", "reads from its commit until back under the cap"),
    ("r30_1", "reads in the 30 s after big write 2, p50 / p99 / p99.9 ms"),
    ("g30_1", "graphs per read in those 30 s"),
    ("pingbig1", "PING during big write 2: p99 / max ms (n)"),
    ("write", "**all writes: p50 / p99 / p99.9 / max, ms**"),
    ("w1s", "writes over 1 s / over 0.5 s"),
    ("waits", "writer waits by reason (count, total, max)"),
    ("overpaced", "writes let through over the hard cap (paced instead)"),
    ("wcpu_all", "writer CPU per entry, all writes: apply (W insert, freezes, F's fold) / whole write, µs"),
    ("wcpu_big", "the same, the two big writes only"),
    ("wcpu_small", "the same, the small writes only"),
    ("ffold", "F's fold on the writer, in all"),
    ("graphs_all", "graphs published by all writes"),
    ("debt", "the pacer: debt carried, cut waits"),
    ("peak", "most not in main"),
    ("over_s", "1 s samples above the hard cap"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 ms"),
    ("gpr", "graphs per read during the load: mean; p99, max"),
    ("r_after_last", "reads in the 30 s after the last write"),
    ("ping", "PING every 100 ms during the load: p50 / p99 / max ms (n)"),
    ("load", "load time, s"),
    ("one", "last write → one graph / first write → one graph, s"),
    ("merger", "merger throughput during the load, vectors/s"),
    ("count", "nodes at the end"),
    ("recall", "recall@10 ef 10 / 40 / 100"),
    ("rss", "RSS peak, MiB"),
    ("load1", "Mac load average (1 min)"),
]
print("| | " + " | ".join(NAMES.get(a, a) for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    if all(col[a].get(k, "–") == "–" for a in ARMS):
        continue
    print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")
