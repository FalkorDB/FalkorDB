"""AR2 (#4030): ours (the decided writer rule) against v6.2.1 at 0 workers on t2a ARM, from
spike/ar2/out.

  table.py <out dir> [arms...]

Per-arm columns (AR's table.py, plus PL9/PL10's waits, backlog and PINGs), then the verdict on both
targets: the read target (ours' read p99 and p99.9 during the load no worse than rel's) and the
write target (ours' vector-write p99 within 1.1x of rel's), per pairing (O1/R1, O2/R2), the
strictest pairing (ours' worst against rel's best) and pooled.

Definitions:
- reads during the load: sent from the writer's start (t0) to the writer thread's join (t_last),
  without errors (AR's window); empty reads (before the first commit) are counted, as AR did;
- vector writes: every write of the writer (main load: 1,000 writes of 1,000);
- waits: VFOLDLOG `wait` rows: precommit (ran to its deadline), precommit_early (a publish ended
  it), precommit_none (no wait), inline_none (inline: never waits); gil = waits with the GIL held;
- backlog: 1 s samples of fc_unfolded_vecs against the cap max(10% of mw_main_live, 65,536)
  (PL9/PL10's), from t0 to the end of the samples;
- graphs per read: the pl_qg histogram over the load (VSTATS at t0 and at t_last).
"""
import gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    """The file, or its .gz (the large outputs are committed gzipped)."""
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


def exists(path):
    return os.path.exists(path) or os.path.exists(path + ".gz")


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ORDER = sys.argv[2:] or ["R1", "O1", "R2", "O2", "OB", "RB"]
ARMS = [a for a in ORDER if any(r["arm"] == a and r["phase"] == "ingest" for r in rows)]
KIND = {a: ("rel" if a[0] == "R" else "ours") for a in ORDER}


def get(arm, phase):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat4(a, f=2):
    a = np.asarray(a)
    return (f"{pct(a, 50):,.{f}f} / {pct(a, 99):,.{f}f} / {pct(a, 99.9):,.{f}f} / {a.max():,.{f}f}"
            if len(a) else "–")


def lat3(a, f=1):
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


reads_load, writes_all = {}, {}
col = {}
for a in ARMS:
    ing = get(a, "ingest")[0]
    big = ing.get("load") != "main"
    t0, t_last, t_end = ing["t0"], ing["t_last"], ing["t_end"]
    W = json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))
    wl = np.array([x[1] for x in W["lat"]]) * 1000
    nv = np.array([x[2] for x in W["lat"]])
    writes_all[a] = wl
    rd = np.load(op(os.path.join(OUT, f"{a}.mw.reader.npy"), "rb"))
    ms = rd[:, 1] * 1000
    ok = rd[:, 3] > 0
    in_load = (rd[:, 0] >= t0) & (rd[:, 0] < t_last) & ok
    after30 = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30) & ok
    reads_load[a] = ms[in_load]
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    rss = max((s["rss"] for s in S), default=0) / 2**20
    SL = [s for s in S if t0 <= s["t"] <= t_last]
    rc = {r["ef"]: r for r in get(a, "recall")}
    cnt = get(a, "count")
    pg = np.load(op(os.path.join(OUT, f"{a}.ping.npy"), "rb"))
    pms = pg[:, 1] * 1000
    pin = (pg[:, 0] >= t0) & (pg[:, 0] < t_last)
    c = {
        "r_load": lat4(ms[in_load]) + f" ({int(in_load.sum()):,} reads)",
        "r_over": f"{int((ms[in_load] > 10).sum())} / {int((ms[in_load] > 100).sum())} / {int((ms[in_load] > 1000).sum())}",
        "r_after30": lat4(ms[after30]) + f" ({int(after30.sum()):,})",
        "errors": f"{int((rd[:, 3] == 0).sum())} errors; {int(((rd[:, 3] == 2) & in_load).sum())} empty (before the first commit)",
        "load": f"{ing['secs']:,.1f} ({wl.size:,} writes, {int(nv.sum()) / ing['secs']:,.0f} vectors/s)",
        "write": lat4(wl, 1) + f" ({wl.size:,})",
        "ping": lat4(pms[pin]) + f" ({int(pin.sum()):,}); over 10 / 100 ms: {int((pms[pin] > 10).sum())} / {int((pms[pin] > 100).sum())}",
        "recall": " / ".join(f"{rc[ef]['recall']:.4f}".lstrip("0") if ef in rc else "–" for ef in (10, 40, 100)),
        "idle": " ; ".join(f"ef {ef}: {rc[ef]['p50_ms']:.2f} / {rc[ef]['p99_ms']:.2f}" for ef in (10, 40, 100) if ef in rc),
        "count": f"{cnt[0]['count']:,}" if cnt else "–",
        "rss": f"{rss:,.0f}",
        "load1": (f"{min(s['load1'] for s in SL):.1f}-{max(s['load1'] for s in SL):.1f}" if SL else "–"),
    }
    if big:
        small = nv < 10_000
        c["write_small"] = lat4(wl[small], 1) + f" ({int(small.sum()):,})"
        c["write_big"] = ", ".join(f"{x / 1000:.2f} s" for x in wl[~small])
        for nm in ("N", "O"):
            p = os.path.join(OUT, f"{a}.{nm}.npy")
            if exists(p):
                x = np.load(op(p, "rb"))
                xm = x[:, 1] * 1000
                c[nm] = lat3(xm) + f" ({len(xm):,}; over 100 / 250 ms: {int((xm > 100).sum())} / {int((xm > 250).sum())}; errors {int((x[:, 2] == 0).sum())})"
    if KIND[a] == "ours":
        d = ing["load_d"]
        merges = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
        logs = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.startswith("{")]
        ws = [f for f in logs if f.get("kind") == "wait"]
        by = {}
        for x in ws:
            k = x["reason"]
            n, tot, mx, gil = by.get(k, (0, 0, 0, 0))
            by[k] = (n + 1, tot + x["ns"], max(mx, x["ns"]), gil + x.get("gil", 0))
        waited = [x for x in ws if x["reason"] in ("precommit", "precommit_early")]
        wns = np.array([x["ns"] for x in waited]) / 1e6
        gil_waits = sum(1 for x in waited if x.get("gil", 0))
        vs = json.load(op(os.path.join(OUT, f"{a}.vstats.json")))
        h = [d.get(f"pl_qg_{i}", 0) for i in range(33)]
        hmax = max((i for i, v in enumerate(h) if v), default=0)
        mean_g = d.get("q_graphs", 0) / max(1, d.get("q_count", 0))
        # Backlog against the cap.
        bl = [(s["t"], s.get("fc_unfolded_vecs") or 0, max(int(0.1 * (s.get("mw_main_live") or 0)), 65_536))
              for s in S if s["t"] >= t0 and s.get("fc_unfolded_vecs") is not None]
        over = [x for x in bl if x[1] > x[2]]
        over_load = [x for x in over if x[0] <= t_last]
        m_live = np.array([m["taken_live"] for m in merges]) if merges else np.array([0])
        c.update({
            "waits": (f"{len(waited):,} waits; {wns.sum() / 1000:.2f} s in all; max {wns.max() if len(wns) else 0:.0f} ms; "
                      f"to the deadline {by.get('precommit', (0,))[0]:,}, ended early {by.get('precommit_early', (0,))[0]:,}; "
                      f"no wait {by.get('precommit_none', (0,))[0]:,}; inline {by.get('inline_none', (0,))[0]:,}; GIL held {gil_waits}"),
            "wait_rows": "; ".join(f"{k} {n:,} ({tot / 1e9:.2f} s, max {mx / 1e6:.0f} ms, gil {g})" for k, (n, tot, mx, g) in sorted(by.items())) or "none",
            "pc": (f"decisions {vs.get('pc_decisions')}, waited {vs.get('pc_waited')}, early {vs.get('pc_early')}, "
                   f"ns {vs.get('pc_ns', 0) / 1e9:.2f} s, max {vs.get('pc_ns_max', 0) / 1e6:.0f} ms, none {vs.get('pc_none')}, "
                   f"inline {vs.get('pc_inline')}, pc_gil {vs.get('pc_gil')}"),
            "graphs": f"{mean_g:.2f}; median {hist_pct(h, 50)}, p99 {hist_pct(h, 99)}, max {hmax}{'+' if hmax == 32 else ''}",
            "backlog": (f"peak {max((b for _, b, _ in bl), default=0):,} (1 s samples), {ing.get('fc_unfolded_vecs_max', 0):,} (at publishes); "
                        f"over the cap {len(over)} s ({len(over_load)} s during the load)"),
            "one": f"{ing['one_graph_after_last_s']}" + ("" if ing["one_graph_reached"] else " (not reached)"),
            "merges": f"{len(merges)}; vectors p50 {pct(m_live, 50):,.0f}, max {int(m_live.max()):,}" if merges else "–",
        })
    col[a] = c

LABELS = [
    ("write", "vector writes, p50 / p99 / p99.9 / max ms (n)"),
    ("write_small", "writes of 1,000 (big load), p50 / p99 / p99.9 / max ms (n)"),
    ("write_big", "writes of 100,000 (big load), client latency"),
    ("load", "load time, s"),
    ("waits", "ours' waits before commit (VFOLDLOG wait rows)"),
    ("wait_rows", "wait rows by reason: count (total, max, gil)"),
    ("pc", "VSTATS pc_ counters at the end"),
    ("r_load", "reads during the load, p50 / p99 / p99.9 / max ms"),
    ("r_over", "reads during the load over 10 / 100 / 1,000 ms"),
    ("errors", "reader errors; empty reads"),
    ("graphs", "graphs per read during the load (ours): mean; median, p99, max"),
    ("backlog", "backlog (ours): entries not in main"),
    ("one", "last write -> one graph, s (ours)"),
    ("merges", "merges (ours): count; vectors p50, max"),
    ("ping", "PING every 100 ms during the load, p50 / p99 / p99.9 / max ms (n)"),
    ("N", "N (no vector, same graph), p50 / p99 / max ms"),
    ("O", "O (no vector, second graph), p50 / p99 / max ms"),
    ("r_after30", "reads in the 30 s after the last write, p50 / p99 / p99.9 / max ms"),
    ("count", "count(n) after"), ("recall", "recall@10 at ef 10 / 40 / 100 (10,000 queries)"),
    ("idle", "idle reads after the load, p50 / p99 ms"),
    ("rss", "RSS peak, MiB"), ("load1", "load average (1 min) during the load"),
]
NAMES = {"R1": "R1: v6.2.1, 0 workers", "R2": "R2: v6.2.1, repeat", "O1": "O1: ours, 4 merge threads",
         "O2": "O2: ours, repeat", "OB": "OB: ours, big-write load", "RB": "RB: v6.2.1, big-write load",
         "Os": "Os: smoke", "Rs": "Rs: smoke", "OBs": "OBs: smoke", "RBs": "RBs: smoke"}
print("| | " + " | ".join(NAMES.get(a, a) for a in ARMS) + " |")
print("|---|" + "---|" * len(ARMS))
for k, label in LABELS:
    if any(k in col[a] for a in ARMS):
        print(f"| {label} | " + " | ".join(col[a].get(k, "–") for a in ARMS) + " |")


def verdict(o_arms, r_arms, data, ps, rule, name):
    print()
    print(f"{name}: ours against rel")
    for o, r in zip(o_arms, r_arms):
        if o in data and r in data:
            for p in ps:
                x, y = pct(data[o], p), pct(data[r], p)
                print(f"  {o} vs {r} p{p}: ours {x:,.2f}, rel {y:,.2f}, ours/rel {x / y:.3f}x -> {'meets' if rule(x, y) else 'misses'}")
    po = [a for a in o_arms if a in data]
    pr = [a for a in r_arms if a in data]
    if po and pr:
        for p in ps:
            xo = {a: pct(data[a], p) for a in po}
            yr = {a: pct(data[a], p) for a in pr}
            ow, rb = max(xo, key=xo.get), min(yr, key=yr.get)
            x, y = xo[ow], yr[rb]
            print(f"  strictest p{p}: ours' worst {ow} {x:,.2f} vs rel's best {rb} {y:,.2f}, {x / y:.3f}x -> {'meets' if rule(x, y) else 'misses'}")
        a, b = np.concatenate([data[x] for x in po]), np.concatenate([data[x] for x in pr])
        for p in (50,) + tuple(ps):
            x, y = pct(a, p), pct(b, p)
            print(f"  pooled {'+'.join(po)} vs {'+'.join(pr)} p{p}: ours {x:,.2f}, rel {y:,.2f}, ours/rel {x / y:.3f}x"
                  + ("" if p == 50 else f" -> {'meets' if rule(x, y) else 'misses'}"))
        for grp in (po, pr):
            v = [pct(data[x], ps[0]) for x in grp]
            print(f"  run-to-run spread p{ps[0]} {'/'.join(grp)}: " + ", ".join(f"{x:,.2f}" for x in v)
                  + (f" (max/min {max(v) / min(v):.3f}x)" if len(v) > 1 else ""))


verdict(["O1", "O2"], ["R1", "R2"], reads_load, (99, 99.9), lambda x, y: x <= y, "Read target (reads during the load, ms)")
verdict(["O1", "O2"], ["R1", "R2"], writes_all, (99,), lambda x, y: x <= 1.1 * y, "Write target (vector writes, ms; within 1.1x)")
if "OB" in writes_all and "RB" in writes_all:
    verdict(["OB"], ["RB"], reads_load, (99, 99.9), lambda x, y: x <= y, "Big-write load, reads")
    verdict(["OB"], ["RB"], writes_all, (99, 99.9), lambda x, y: x <= 1.1 * y, "Big-write load, all vector writes")
