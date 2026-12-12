"""PL9 (#4030): the writer rule "wait before commit" (C) against PL8's G (D), with N (writes with no
vector, same graph) and O (the same, a second graph with no vector index), from spike/pl9/out.
PL8's table, plus N's and O's latency and the server's split of every write: time queued behind
other writes, its own wait (the door's in D, the pre-commit one in C) and its vector entries.

  table.py <out dir> [arms...]
"""
import bisect, gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["D", "C", "D2", "C2"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
NAMES = {"D": "D: PL8's G, the door", "C": "C: wait before commit", "D2": "D2: D again", "C2": "C2: C again"}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat3(a, f=2):
    return f"{pct(a, 50):.{f}f} / {pct(a, 99):.{f}f} / {pct(a, 99.9):.{f}f}" if len(a) else "–"


def lat_pm(a, f=1):
    """p50 / p99 / max."""
    a = np.asarray(a)
    return f"{pct(a, 50):,.{f}f} / {pct(a, 99):,.{f}f} / {a.max():,.{f}f}" if len(a) else "–"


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


REASON = {"paced": "paced", "paced_cut": "paced, cut at W_max", "over_cap_paced": "over the cap, paced",
          "capw_graphs": "hard cap by graphs, bounded", "capw_vecs": "hard cap by vectors, bounded",
          "capw_both": "hard cap by both, bounded", "precommit": "pre-commit, to its deadline",
          "precommit_early": "pre-commit, ended early by a publish"}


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


def own(xs, key):
    """The writes' own waits: how many waited, total, max."""
    v = [x[key] / 1e6 for x in xs if x[key] > 0]
    return f"{len(v):,} of {len(xs):,} waited; {sum(v) / 1000:.2f} s in all, max {max(v):,.0f} ms" if v else f"0 of {len(xs):,} waited"


col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    WJ = json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))
    W, BIG = WJ["lat"], WJ.get("big", [])
    wa = np.array([x[0] for x in W])
    lat = np.array([x[1] for x in W]) * 1000
    nv = np.array([x[2] for x in W])
    big = [i for i in range(len(W)) if nv[i] >= 100_000]
    small = nv < 100_000
    logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    waits = [f for f in logs if f.get("kind") == "wait"]
    wq = [f for f in logs if f.get("kind") == "wq"]
    for x in wq:
        x["t1"] = x["t_end"] / 1e9
        x["t0"] = x["t1"] - x["run_ns"] / 1e9
        x["own"] = x["door_ns"] + x["pre_ns"]
    vec = [x for x in wq if x["key"] == "mw" and x["entries"] > 0]
    nq = [x for x in wq if x["key"] == "mw" and x["entries"] == 0]
    oq = [x for x in wq if x["key"] == "o"]
    # Each wait row to the mw write (server side) it ran in: a graph's writes run one at a time.
    mw_rows = sorted([x for x in wq if x["key"] == "mw"], key=lambda x: x["t0"])
    starts = [x["t0"] for x in mw_rows]
    for w in waits:
        t = w["t_start"] / 1e9
        k = bisect.bisect_right(starts, t + 1e-4) - 1
        w["cls"] = "?"
        if k >= 0 and t <= mw_rows[k]["t1"] + 1e-3:
            w["cls"] = "vec" if mw_rows[k]["entries"] > 0 else "N"
            w["row"] = mw_rows[k]
    # Client-side: the vector writes' waits by the write they fell in (as PL8's table).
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
    bl = [(s["t"], s.get("fc_unfolded_vecs") or 0) for s in S if t0 <= s["t"] <= t_one + 1]
    over = [(t, b, cap_at(t)) for t, b in bl if b > cap_at(t)]
    peak = max((b for _, b in bl), default=0)
    peak_w = max((w.get("backlog", 0) + w.get("entries", 0) if w["reason"].startswith("precommit") else w.get("backlog", 0) for w in waits), default=0)
    c = {}
    # N and O, client side, and the server's split.
    for nm, xs in (("N", nq), ("O", oq)):
        A = np.load(op(os.path.join(OUT, f"{a}.{nm}.npy"), "rb"))
        L = A[:, 1] * 1000
        c[f"{nm}_lat"] = lat_pm(L, 1) + f" ({len(L):,} writes" + (f", {int((A[:, 2] == 0).sum())} failed" if (A[:, 2] == 0).any() else "") + ")"
        c[f"{nm}_over"] = f"{int((L > 100).sum()):,} / {int((L > 250).sum()):,} / {int((L > 500).sum()):,}"
        c[f"{nm}_queue"] = lat_pm([x["queue_ns"] / 1e6 for x in xs], 1)
        c[f"{nm}_own"] = own(xs, "own")
        c[f"{nm}_run"] = lat_pm([x["run_ns"] / 1e6 for x in xs], 2)
    # N outside the two big writes (sent, or queued, while neither ran), client and server.
    spans = [(wa[i], wa[i] + lat[i] / 1000) for i in big]
    A = np.load(op(os.path.join(OUT, f"{a}.N.npy"), "rb"))
    out_big = np.array([not any(s0 <= t < s1 for s0, s1 in spans) for t in A[:, 0]], dtype=bool)
    c["N_out"] = lat_pm(A[out_big][:, 1] * 1000, 1) + f" ({int(out_big.sum()):,})"
    nq_out = [x for x in nq if not any(s0 - 0.01 <= x["t0"] - x["queue_ns"] / 1e9 < s1 for s0, s1 in spans)]
    c["N_queue_out"] = lat_pm([x["queue_ns"] / 1e6 for x in nq_out], 1)
    # Each N queued: the mw write that ran just before it was dequeued (the one ahead of it),
    # and whether it queued longer than that write's dequeue-to-publish.
    pos = {id(x): i for i, x in enumerate(mw_rows)}
    longer, ahead_vec, ahead_n = 0, 0, 0
    for x in nq_out:
        if x["queue_ns"] < 1e6:
            continue
        k = pos[id(x)] - 1
        if k < 0:
            continue
        y = mw_rows[k]
        if y["entries"] > 0:
            ahead_vec += 1
        else:
            ahead_n += 1
        if x["queue_ns"] > y["run_ns"] + 2e6:
            longer += 1
    c["N_ahead"] = f"{ahead_vec:,} behind a vector write, {ahead_n:,} behind an N write; queued longer than the write ahead ran (+2 ms): {longer:,}"
    nw = [w for w in waits if w["cls"] == "N"]
    c["N_reasons"] = wait_summary(nw)
    if any("n" in w for w in nw):
        ch = [w["n"] for w in nw if w["reason"] in ("paced", "paced_cut")]
        c["N_charged"] = f"{sum(1 for x in ch if x > 0):,} of {len(ch):,} paced decisions charged vectors (n > 0); {sum(ch):,} vectors in all" if ch else "–"
    # The vector writes: client side, then server side.
    c["write"] = lat3(lat, 1) + f" / {lat.max():,.1f}"
    c["small"] = lat_pm(lat[small], 1)
    c["w1s"] = f"{int((lat > 1000).sum())} / {int((lat > 500).sum())}"
    vw = [w for w in waits if w["cls"] == "vec"]
    c["waits"] = wait_summary(vw)
    c["v_queue"] = lat_pm([x["queue_ns"] / 1e6 for x in vec], 1)
    c["v_own"] = own(vec, "own")
    c["v_run"] = lat_pm([x["run_ns"] / 1e6 for x in vec if x["entries"] < 100_000], 1)
    pre = [w for w in waits if w["reason"].startswith("precommit")]
    if pre:
        c["pre_dec"] = (f"{len(pre):,} decisions; {sum(1 for w in pre if w['ns'] > 0):,} waited "
                        f"({sum(1 for w in pre if w['reason'] == 'precommit'):,} to the deadline, "
                        f"{sum(1 for w in pre if w['reason'] == 'precommit_early'):,} ended early); "
                        f"level above S {sum(1 for w in pre if w['level'] > w['soft']):,}, at or above the cap "
                        f"{sum(1 for w in pre if w['level'] >= w['cap']):,}; GIL held {sum(w['gil'] for w in pre)}")
    c["load"] = f"{ing['secs']}"
    c["r_load"] = lat3(ms[in_load])
    c["r_after_last"] = lat3(ms[after_last])
    c["gpr"] = hdesc(h_load) + f" (most one read searched: {ing.get('fc_q_graphs_max')})"
    c["peak"] = f"{max(peak, peak_w):,} (sampled {peak:,}; at a write {peak_w:,})"
    c["over_s"] = f"{len(over)} s" + (f"; most over the cap {max(b - cp for _, b, cp in over):,} (backlog {max(b for _, b, _ in over):,})" if over else "")
    c["one"] = f"{ing['one_graph_after_last_s']} / {round(t_one - t0, 1)}" + ("" if ing["one_graph_reached"] else " (not reached)")
    c["recall"] = " / ".join(f"{rec.get(ef, float('nan')):.4f}".lstrip("0") for ef in (10, 40, 100)) if rec else "–"
    c["count"] = f"{cnt:,}" if cnt is not None else "–"
    c["rss"] = f"{rss:,.0f}"
    c["load1"] = f"{min(load1):.1f}-{max(load1):.1f}" if load1 else "–"
    if pg is not None and len(pg):
        pl = pg[(pg[:, 0] >= t0) & (pg[:, 0] < t_last)][:, 1] * 1000
        c["ping"] = f"{pct(pl, 50):.2f} / {pct(pl, 99):.2f} / {pl.max():.2f} ({len(pl):,})" if len(pl) else "–"
    if merges:
        lm = [m for m in merges if t0 * 1e9 <= m["t_end"] <= t_last * 1e9]
        c["merger"] = f"{sum(m['taken_live'] for m in lm) / max(1e-9, t_last - t0):,.0f}"
    for j, bi in enumerate(big):
        e = wa[bi] + lat[bi] / 1000
        nxt = wa[big[j + 1]] if j + 1 < len(big) else t_one
        after = list(range(bi + 1, min(len(W), bi + 51)))
        la = lat[after]
        wj = [w for w in waits if w["write"] in after and w["cls"] == "vec"]
        r30 = (rd[:, 0] >= e) & (rd[:, 0] < e + 30)
        s_in = [s for s in S if e <= s["t"] <= nxt]
        s30 = [s for s in S if e <= s["t"] <= e + 30]
        h30 = hdiff(s30[-1], s30[0]) if len(s30) > 1 else []
        gmax = 0
        for s0, s1 in zip(s_in, s_in[1:]):
            d = hdiff(s1, s0)
            gmax = max([gmax] + [i for i, x in enumerate(d) if x > 0])
        run = []
        for t, b in bl:
            if t < e:
                continue
            if b > cap_at(t):
                run.append((t, b, cap_at(t)))
            elif run or t > e + 5:
                break
        ov = run
        c[f"big{j}"] = f"{lat[bi] / 1000:.2f} s"
        # Its own server-side wait.
        bw = [x for x in vec if x["t0"] <= e and x["t1"] >= wa[bi] and x["entries"] >= 100_000]
        if bw:
            c[f"bigown{j}"] = f"{bw[0]['own'] / 1e6:,.0f} ms (queued {bw[0]['queue_ns'] / 1e6:,.1f} ms)"
        # N during the big write (client side, sent while it ran).
        A = np.load(op(os.path.join(OUT, f"{a}.N.npy"), "rb"))
        nb = A[(A[:, 0] >= wa[bi]) & (A[:, 0] < e)][:, 1] * 1000
        c[f"Nbig{j}"] = (lat_pm(nb, 1) + f" ({len(nb)})") if len(nb) else "–"
        if j < len(BIG):
            b = BIG[j]
            c[f"pub{j}"] = f"{b['mw_apply_graphs']} (freezes counted {b['freezes']})"
            c[f"bcpu{j}"] = (f"{b['mw_ns_apply_cpu'] / max(1, b['mw_apply_entries']) / 1e3:.1f} µs apply, "
                             f"{b['mw_ns_write_cpu'] / max(1, b['mw_apply_entries']) / 1e3:.1f} µs whole write")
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
    col[a] = c

LABELS = [
    ("N_lat", "**N (no vector, same graph): latency p50 / p99 / max, ms**"),
    ("N_over", "N writes over 100 / 250 / 500 ms"),
    ("N_queue", "N, server: queued behind other writes, p50 / p99 / max ms"),
    ("N_out", "N sent while no big write ran: p50 / p99 / max ms (n)"),
    ("N_queue_out", "the same, server: queued, p50 / p99 / max ms"),
    ("N_ahead", "those N queued over 1 ms: the write just ahead"),
    ("N_own", "N, server: its own wait (door in D, pre-commit in C)"),
    ("N_reasons", "N's own waits by reason (count, total, max)"),
    ("N_charged", "N's paced decisions that charged vectors"),
    ("N_run", "N, server: dequeue to published, p50 / p99 / max ms"),
    ("O_lat", "**O (no vector, second graph): latency p50 / p99 / max, ms**"),
    ("O_over", "O writes over 100 / 250 / 500 ms"),
    ("O_queue", "O, server: queued, p50 / p99 / max ms"),
    ("O_own", "O, server: its own wait"),
    ("write", "**vector writes: p50 / p99 / p99.9 / max, ms**"),
    ("small", "vector writes of 1,000: p50 / p99 / max, ms"),
    ("w1s", "vector writes over 1 s / over 0.5 s"),
    ("v_queue", "vector writes, server: queued (behind N), p50 / p99 / max ms"),
    ("v_own", "vector writes, server: their own wait"),
    ("v_run", "vector writes of 1,000, server: dequeue to published (own wait included), p50 / p99 / max ms"),
    ("waits", "vector writes' waits by reason (count, total, max)"),
    ("pre_dec", "C's decisions"),
    ("big0", "**big write 1: its own latency**"),
    ("bigown0", "its own wait (server)"),
    ("Nbig0", "N sent during it: p50 / p99 / max ms (n)"),
    ("pub0", "graphs its commit published"),
    ("bcpu0", "its writer CPU per entry (apply / whole write)"),
    ("gmax0", "most graphs a read searched after it"),
    ("after0", "the 50 vector writes after it: p50 / p99 / max, ms"),
    ("afterw0", "their waits by reason"),
    ("peak0", "most not in main after it (sampled)"),
    ("over0", "above the cap from its commit (1 s samples)"),
    ("rover0", "reads from its commit until back under the cap, p50 / p99 / p99.9 ms"),
    ("r30_0", "reads in the 30 s after it, p50 / p99 / p99.9 ms"),
    ("g30_0", "graphs per read in those 30 s: mean; p99, max"),
    ("big1", "**big write 2: its own latency**"),
    ("bigown1", "its own wait (server)"),
    ("Nbig1", "N sent during it: p50 / p99 / max ms (n)"),
    ("pub1", "graphs its commit published"),
    ("bcpu1", "its writer CPU per entry (apply / whole write)"),
    ("gmax1", "most graphs a read searched after it"),
    ("after1", "the 50 vector writes after it: p50 / p99 / max, ms"),
    ("afterw1", "their waits by reason"),
    ("peak1", "most not in main after it (sampled)"),
    ("over1", "above the cap from its commit (1 s samples)"),
    ("rover1", "reads from its commit until back under the cap"),
    ("r30_1", "reads in the 30 s after it, p50 / p99 / p99.9 ms"),
    ("g30_1", "graphs per read in those 30 s"),
    ("peak", "**most not in main**"),
    ("over_s", "1 s samples above the cap"),
    ("r_load", "**reads during the load, p50 / p99 / p99.9 ms**"),
    ("gpr", "graphs per read during the load: mean; p99, max"),
    ("r_after_last", "reads in the 30 s after the last write"),
    ("ping", "PING every 100 ms during the load: p50 / p99 / max ms (n)"),
    ("load", "load time, s"),
    ("one", "last write → one graph / first write → one graph, s"),
    ("merger", "merger throughput during the load, vectors/s"),
    ("count", "V nodes at the end"),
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
