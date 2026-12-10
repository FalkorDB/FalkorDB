"""MF: MW's tables (spike/mw/table.py) from MF's raw outputs, plus the last 60 s of the writes, p99.9,
the fold and the writer's waits (<tag>.folds.jsonl).   table.py <out dir> [N]
"""
import json, os, sys
import numpy as np

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
NAMES = {"f4": "folding, cap 4, 4 merge threads", "fc1": "folding, cap 1 (smoke)",
         "o4": "ours, 4 merge threads (no folding)"}


def ours(t):
    return t[0] in "of"


def get(tag, phase, **kw):
    return [r for r in rows if r["tag"] == tag and r["phase"] == phase
            and all(r.get(k) == v for k, v in kw.items())]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


tags = [t for t in ("f4", "fc1", "o4") if get(t, "ingest")]
print(f"# MF tables (N = {N:,})\n")

# ---- ingest
print("## Ingest (1 writer, UNWINDs of 1,000; the reader on throughout)")
print("| run | ingest s | rate /s | batch p50 / p99 / max ms | last write to one graph s | writer CPU µs/vector | pool CPU µs/vector (writes + reads) | bg CPU s (writes; settle) | freezes |")
print("|---|---|---|---|---|---|---|---|---|")
for t in tags:
    r = get(t, "ingest")[0]
    rd = np.load(os.path.join(OUT, f"{t}.ingest.reader.npy"))
    n_w = int(((rd[:, 0] >= r["t0"]) & (rd[:, 0] < r["t_last"])).sum())
    n_s = int(((rd[:, 0] >= r["t_last"]) & (rd[:, 0] < r["t_last"] + 1e9)).sum())
    wcpu = f"{r['write_cpu_s'] / N * 1e6:.0f}" if "write_cpu_s" in r else "n/a"
    # today's: the pool's CPU minus the reader's, estimated from the settle window's CPU per query
    per_q = r["cpu_settle"]["pool"] / max(1, n_s)
    est = (r["cpu_writes"]["pool"] - per_q * n_w) / N * 1e6
    if "write_cpu_s" not in r:
        wcpu = f"~{est:.0f} (est.)"
    print(f"| {NAMES[t]} | {r['secs']} | {N / r['secs']:.0f} | {r['p50_ms']} / {r['p99_ms']} / {r['max_ms']} | "
          f"{r['one_graph_after_last_s']} | {wcpu} | {r['cpu_writes']['pool'] / N * 1e6:.0f} | "
          f"{r['cpu_writes']['bg']}; {r['cpu_settle']['bg']} | {r.get('freezes', '')} |")
print()

# ---- graphs waiting
print("## Graphs waiting (ours: frozen graphs in the latest version, sampled once a second)")
print("| run | phase | max | median | mean | at the last write | W live max |")
print("|---|---|---|---|---|---|---|")
for t in tags:
    if not ours(t):
        continue
    S = json.load(open(os.path.join(OUT, f"{t}.samples.json")))
    for ph in ("ingest", "deletes"):
        g = get(t, ph)
        if not g:
            continue
        r = g[0]
        xs = [s for s in S if r["t0"] <= s["t"] <= r["t_last"] + 1] or [min(S, key=lambda s: abs(s["t"] - r["t_last"]))]
        fz = [s["mw_frozen"] for s in xs]
        at_last = min(S, key=lambda s: abs(s["t"] - r["t_last"]))["mw_frozen"]
        print(f"| {NAMES[t]} | {ph} | {max(fz)} | {np.median(fz):.0f} | {np.mean(fz):.1f} | {at_last} | "
              f"{max(s['mw_w_live'] for s in xs)} |")
print()

# ---- reader per phase
print("## Reader (1 client, KNN k 40 = ef 40), per phase: ms; distances and graphs per query (ours, VSTATS)")
print("| run | phase | queries | p50 | p99 | p99.9 | max | dist/query | graphs/query |")
print("|---|---|---|---|---|---|---|---|---|")
for t in tags:
    S = json.load(open(os.path.join(OUT, f"{t}.samples.json")))
    for ph in ("ingest", "deletes"):
        g = get(t, ph)
        if not g:
            continue
        r = g[0]
        rd = np.load(os.path.join(OUT, f"{t}.{ph}.reader.npy"))
        rd = rd[rd[:, 3] == 1]
        for name, lo, hi in ((ph, r["t0"], r["t_last"]), ("last 60 s of the writes", r["t_last"] - 60, r["t_last"]),
                             ("settle", r["t_last"], r["t_one"]), ("after (30 s)", r["t_one"], r["t_one"] + 30)):
            m = (rd[:, 0] >= lo) & (rd[:, 0] < hi)
            L = rd[m, 1] * 1000
            dq = gq = ""
            if ours(t):
                xs = [s for s in S if lo <= s["t"] <= hi]
                if len(xs) >= 2 and xs[-1]["q_count"] > xs[0]["q_count"]:
                    nq = xs[-1]["q_count"] - xs[0]["q_count"]
                    dq = f"{(xs[-1]['q_dist_evals'] - xs[0]['q_dist_evals']) / nq:.0f}"
                    gq = f"{(xs[-1]['q_graphs'] - xs[0]['q_graphs']) / nq:.2f}"
            if len(L):
                print(f"| {NAMES[t]} | {name} | {len(L)} | {pct(L, 50):.3f} | {pct(L, 99):.3f} | {pct(L, 99.9):.3f} | {L.max():.1f} | {dq} | {gq} |")
print()

# ---- reader per 30 s window
print("## Reader per 30 s window (from the phase start): p50 / p99 ms [dist/query, graphs/query, frozen at window end]")
for t in tags:
    S = json.load(open(os.path.join(OUT, f"{t}.samples.json")))
    for ph in ("ingest", "deletes"):
        g = get(t, ph)
        if not g:
            continue
        r = g[0]
        rd = np.load(os.path.join(OUT, f"{t}.{ph}.reader.npy"))
        rd = rd[rd[:, 3] == 1]
        cells = []
        lo = r["t0"]
        while lo < r["t_one"] + 30:
            hi = lo + 30
            m = (rd[:, 0] >= lo) & (rd[:, 0] < hi)
            L = rd[m, 1] * 1000
            extra = ""
            if ours(t):
                xs = [s for s in S if lo <= s["t"] <= hi]
                if len(xs) >= 2 and xs[-1]["q_count"] > xs[0]["q_count"]:
                    nq = xs[-1]["q_count"] - xs[0]["q_count"]
                    extra = (f" [{(xs[-1]['q_dist_evals'] - xs[0]['q_dist_evals']) / nq:.0f}, "
                             f"{(xs[-1]['q_graphs'] - xs[0]['q_graphs']) / nq:.2f}, {xs[-1]['mw_frozen']}]")
            if len(L):
                cells.append(f"{int(lo - r['t0'])}s {pct(L, 50):.2f}/{pct(L, 99):.2f}{extra}")
            lo = hi
        print(f"- {NAMES[t]}, {ph} (last write at {r['t_last'] - r['t0']:.0f} s, one graph at {r['t_one'] - r['t0']:.0f} s):")
        for i in range(0, len(cells), 4):
            print("  " + "; ".join(cells[i:i + 4]))
print()

# ---- merges
# ---- the fold and the writer's waits (MF)
print("## The fold and the writer's waits (MF; <tag>.folds.jsonl, one row per fold step and per wait)")
for t in tags:
    fp = os.path.join(OUT, f"{t}.folds.jsonl")
    if not os.path.exists(fp):
        continue
    F = [json.loads(x) for x in open(fp)]
    folds = [x for x in F if x["kind"] == "fold"]
    waits = [x for x in F if x["kind"] == "wait"]
    for ph in ("ingest", "deletes"):
        g = get(t, ph)
        if not g:
            continue
        r = g[0]
        lo, hi = r["t0"] * 1e9, r["t_one"] * 1e9 + 1e9
        fs = [x for x in folds if lo <= x["t_start"] <= hi]
        ws = [x for x in waits if lo <= x["t_start"] <= hi]
        pub = [x for x in fs if x["published"]]
        nv = sum(x["vectors"] for x in fs)
        cpu = sum(x["ns_cpu"] for x in fs) / 1e9
        wall = sum(x["ns_wall"] for x in fs) / 1e9
        span = (r["t_one"] - r["t0"])
        wr = N / r["secs"] if ph == "ingest" else float("nan")
        print(f"- {NAMES[t]}, {ph}: {len(fs)} fold steps ({len(pub)} published, {len(fs) - len(pub)} discarded: "
              f"the merge took their base first); {nv:,} vectors folded in {cpu:.1f} s CPU, {wall:.1f} s wall "
              f"(the fold running {wall / span * 100:.0f}% of the phase); "
              + (f"{cpu / max(1, nv) * 1e6:.0f} µs CPU per vector, {nv / max(wall, 1e-9):,.0f} vectors/s while folding, "
                 f"against the writer's {wr:,.0f} vectors/s; " if nv else "")
              + (f"P's largest {max(x['p_live'] for x in fs):,} live (span {max(x['p_span'] for x in fs)}); "
                 f"publish hold max {max(x['ns_pub_hold'] for x in fs) / 1e3:.0f} µs" if fs else ""))
        if fs:
            pv = [(x["p_live"], x["ns_cpu"] / max(1, x["vectors"]) / 1e3) for x in pub if x["vectors"]]
            for a, b in ((0, 50_000), (50_000, 100_000), (100_000, 200_000), (200_000, 10**9)):
                sel = [c for p, c in pv if a <= p < b]
                if sel:
                    print(f"  P {a:,}-{min(b, 10**7):,}: {len(sel)} steps, {np.median(sel):.0f} µs CPU per vector (median)")
        if ws:
            ns = np.array([x["ns"] for x in ws]) / 1e6
            print(f"  writer waits: {len(ws)}, total {ns.sum() / 1e3:.2f} s, p50 {np.median(ns):.1f} ms, p99 {pct(ns, 99):.1f} ms, "
                  f"max {ns.max():.1f} ms; W's entries at the wait max {max(x['w_entries'] for x in ws):,}; "
                  f"graphs waiting to be folded at the wait {sorted(set(x['unfolded'] for x in ws))}")
        else:
            print("  writer waits: 0")
        print(f"  counters in the phase row: cap skips {r.get('fc_cap_skips')}, waits {r.get('fc_waits')}, "
              f"wait s {r.get('fc_ns_wait', 0) / 1e9:.2f}; flush {r.get('flush')}")
print()

print("## Merges (ours)")
for t in tags:
    if not ours(t):
        continue
    M = [json.loads(x) for x in open(os.path.join(OUT, f"{t}.merges.jsonl"))]
    for ph in ("ingest", "deletes"):
        g = get(t, ph)
        if not g:
            continue
        r = g[0]
        ms = [m for m in M if r["t0"] * 1e9 <= m["t_start"] <= r["t_one"] * 1e9 + 1e9]
        if not ms:
            continue
        wall = np.array([(m["t_end"] - m["t_start"]) / 1e9 for m in ms])
        busy = wall.sum() / (r["t_one"] - r["t0"])
        took_all = sum(1 for m in ms if m["taken_graphs"] == m["read_frozen"])
        pub = sum(m["published"] for m in ms)
        print(f"- {NAMES[t]}, {ph}: {len(ms)} merges ({pub} published), all took every graph waiting at start: "
              f"{took_all == len(ms)}; wall {wall.sum():.1f} s in all, a merge running {busy * 100:.0f}% of the phase; "
              f"graphs per merge median {np.median([m['taken_graphs'] for m in ms]):.0f} max {max(m['taken_graphs'] for m in ms)}; "
              f"waiting at publish max {max(m['waiting_after'] for m in ms)}")
        keys = ("ns_delete", "ns_search", "ns_apply", "ns_back", "ns_entry", "ns_walk", "ns_blocks")
        tot = {k: sum(m[k] for m in ms) / 1e9 for k in keys}
        pubw = sum((m["t_end"] - m["t_merged"]) for m in ms) / 1e9
        print("  split s: " + ", ".join(f"{k[3:]} {v:.1f}" for k, v in tot.items()) + f", publish (wait + hold) {pubw:.2f}; "
              f"blocks copied {sum(m['blocks_copied'] for m in ms):,}; walk visited {sum(m['walk_visited'] for m in ms):,}; "
              f"rescued {sum(m['walk_rescued'] for m in ms)}, lost {sum(m['lost'] for m in ms)}; "
              f"merge CPU {sum(m['cpu_total'] for m in ms) / 1e9:.0f} s, {sum(m['cpu_total'] for m in ms) / 1e3 / max(1, sum(m['taken_recs'] + m['taken_tombs'] for m in ms)):.0f} µs per vector taken")
        # The part that grows with main, measured: walk + entry + delete step + block count; the
        # part per vector taken: (search + apply + reverse links) / records taken, or delete step /
        # tombstones. Least squares of each on main's size.
        fixed = np.array([(m["ns_walk"] + m["ns_entry"] + m["ns_blocks"]) / 1e9 for m in ms])
        mainm = np.array([m["main_live"] / 1e6 for m in ms])
        if len(ms) >= 3 and mainm.max() > 0.5:
            a = np.polyfit(mainm, fixed, 1)
            print(f"  part with main (walk + entry + block count), fit: {a[1]:.2f} s + {a[0]:.2f} s per 1M of main "
                  f"(at 1M: {a[1] + a[0]:.2f} s)")
        ins = [m for m in ms if m["taken_recs"] > 0]
        if ins:
            per = np.array([(m["ns_search"] + m["ns_apply"] + m["ns_back"]) / m["taken_recs"] / 1e3 for m in ins])
            cpu = np.array([m["cpu_total"] / (m["taken_recs"] + m["taken_tombs"]) / 1e3 for m in ins])
            mm = np.array([m["main_live"] / 1e6 for m in ins])
            if len(ins) >= 3 and mm.max() > 0.5:
                b = np.polyfit(mm, per, 1)
                print(f"  insert part per vector taken (wall, search + apply + reverse links), fit: {b[1]:.0f} µs + {b[0]:.0f} µs per 1M of main "
                      f"(at 1M: {b[1] + b[0]:.0f} µs); merge CPU per vector: {cpu[0]:.0f} at main {ins[0]['main_live']:,}, {cpu[-1]:.0f} at {ins[-1]['main_live']:,}")
            for lo in (0, 0.25, 0.5, 0.75):
                sel_ = (mm >= lo) & (mm < lo + 0.25)
                if sel_.any():
                    print(f"    main {lo:.2f}-{lo + 0.25:.2f}M: {sel_.sum()} merges, insert part {np.median(per[sel_]):.0f} µs/vector wall, "
                          f"CPU {np.median(cpu[sel_]):.0f} µs/vector, part with main {np.median(fixed[[i for i, m in enumerate(ms) if m in ins and sel_[ins.index(m)]]]):.2f} s")
        dels = [m for m in ms if m["taken_tombs"] > 0]
        for m in dels:
            print(f"  delete-only merge: {m['taken_tombs']:,} tombstones, delete step {m['ns_delete'] / 1e9:.2f} s "
                  f"({m['ns_delete'] / m['taken_tombs'] / 1e3:.0f} µs per tombstone), repruned {m['repruned']:,}, wall {(m['t_end'] - m['t_start']) / 1e9:.2f} s")
        print("  | # | start s | main live | graphs | records | tombs | waiting after | wall s | delete | search | back | walk | entry | blocks copied | cpu s |")
        print("  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        sel = ms if len(ms) <= 24 else ms[:6] + ms[len(ms) // 2 - 3:len(ms) // 2 + 3] + ms[-12:]
        for m in sel:
            i = ms.index(m)
            print(f"  | {i} | {(m['t_start'] / 1e9 - r['t0']):.1f} | {m['main_live']:,} | {m['taken_graphs']} | {m['taken_recs']:,} | "
                  f"{m['taken_tombs']:,} | {m['waiting_after']} | {(m['t_end'] - m['t_start']) / 1e9:.2f} | {m['ns_delete'] / 1e9:.2f} | "
                  f"{m['ns_search'] / 1e9:.2f} | {m['ns_back'] / 1e9:.2f} | {m['ns_walk'] / 1e9:.2f} | {m['ns_entry'] / 1e9:.2f} | "
                  f"{m['blocks_copied']:,} | {m['cpu_total'] / 1e9:.1f} |")
print()

# ---- recall, memory
print("## Recall@10 of the final graph (10,000 queries, 1 client, k = ef; after deletes: first 1,000 queries, exact top 10 over the survivors)")
print("| run | when | ef 10 | ef 40 | ef 100 | p50 ms ef 10 / 40 / 100 | dist/query (ours) |")
print("|---|---|---|---|---|---|---|")
for t in tags:
    for tg, when in ((t, "after ingest"), (t + ".del", "after deletes")):
        rr = sorted(get(tg, "recall"), key=lambda r: r["ef"])
        if rr:
            print(f"| {NAMES[t]} | {when} | " + " | ".join(str(r["recall"]) for r in rr) + " | "
                  + " / ".join(str(r["p50_ms"]) for r in rr) + " | " + " / ".join(str(r.get("evals", "")) for r in rr) + " |")
print()
print("## Memory (MiB)")
print("| run | sampled peak, ingest | VmHWM, ingest | settled after ingest | VmHWM, deletes | settled after deletes |")
print("|---|---|---|---|---|---|")
for t in tags:
    S = json.load(open(os.path.join(OUT, f"{t}.samples.json")))
    mi = get(t, "mem", when="ingested")
    md = get(t, "mem", when="deleted")
    ing = get(t, "ingest")[0]
    pk = max(s["rss"] for s in S if s["t"] <= ing["t_one"] + 31) / 2**20
    print(f"| {NAMES[t]} | {pk:.0f} | {mi[0]['hwm_mib'] if mi else ''} | {mi[0]['rss_mib'] if mi else ''} | "
          f"{md[0]['hwm_mib'] if md else ''} | {md[0]['rss_mib'] if md else ''} |")
for t in tags:
    for r in get(t, "deletes"):
        print(f"\n{NAMES[t]} deletes: {r['batches']} batches in {r['secs']} s, batch p50 / p99 {r['p50_ms']} / {r['p99_ms']} ms, "
              f"one graph {r['one_graph_after_last_s']} s after the last; freezes {r.get('freezes', '')}")
