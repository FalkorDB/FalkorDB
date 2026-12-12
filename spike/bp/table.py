"""BP (#4030): the table from spike/bp/out (rows.jsonl, per arm: samples, readers, writes, ping,
merges, folds). Writes out/table.md and out/summary.json.
  table.py [out dir] [arms...]"""
import gzip, json, os, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "out")
# Groups of arms, one table each (on the command line: arms, groups split by "/").
_a = " ".join(sys.argv[2:])
GROUPS = ([g.split() for g in _a.split("/") if g.split()] if _a else
          [["G1", "S4_1"], ["G2", "G2b", "S4_2", "S4_2b", "S2_2", "S1_2"],
           ["G4", "G4b", "S4_4", "S4_4b", "S6_4", "S8_4", "S12_4"]])


def op(p, mode="r"):
    if os.path.exists(p):
        return open(p, mode)
    return gzip.open(p + ".gz", mode + ("t" if mode == "r" else ""))


def ex(p):
    return os.path.exists(p) or os.path.exists(p + ".gz")


ROWS = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]


def get(a, phase):
    return [r for r in ROWS if r["arm"] == a and r["phase"] == phase]


def q(x, ps=(50, 99, 99.9)):
    return [float(np.percentile(x, p)) for p in ps] + [float(np.max(x))] if len(x) else [float("nan")] * (len(ps) + 1)


def f2(v):
    return f"{v:.2f}"


def summary(a):
    start = get(a, "start")[-1]
    ing = get(a, "ingest")[-1]
    K, pool = start["K"], start["pool"]
    graphs = [f"g{i}" for i in range(K)]
    t0, t_last, t_one = ing["t0"], ing["t_last"], ing["t_one"]
    s = dict(arm=a, K=K, pool=pool, load_s=round(t_last - t0, 1), one_main_s=ing["one_graph_after_last_s"],
             one_main_reached=ing["one_graph_reached"], killed=ing["killed"])
    # Reads during the load (t0..t_last), per graph and pooled.
    allr = []
    s["reads"] = {}
    for g in graphs:
        rd = np.load(op(os.path.join(OUT, f"{a}.{g}.reader.npy"), "rb"))
        m = (rd[:, 0] >= t0) & (rd[:, 0] < t_last)
        ms = rd[m, 1] * 1000
        allr.append(ms)
        s["reads"][g] = q(ms) + [int(m.sum())]
    s["reads"]["all"] = q(np.concatenate(allr)) + [int(sum(len(x) for x in allr))]
    # Writes at the client.
    allw = []
    s["writes"] = {}
    for g in graphs:
        w = json.load(op(os.path.join(OUT, f"{a}.{g}.writes.json")))
        L = np.array([x[1] for x in w]) * 1000
        allw.append(L)
        s["writes"][g] = q(L, (50, 99)) + [len(L)]
    s["writes"]["all"] = q(np.concatenate(allw), (50, 99)) + [int(sum(len(x) for x in allw))]
    # Pre-commit waits by graph: the wq rows (pre_ns), and VSTATS pc_* pooled.
    folds = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.folds.jsonl")) if x.strip()]
    s["pc"] = {}
    for g in graphs:
        pre = [r["pre_ns"] for r in folds if r.get("kind") == "wq" and r.get("key") == g and r.get("pre_ns", 0) > 0]
        s["pc"][g] = [len(pre), sum(pre) / 1e9, max(pre, default=0) / 1e6]
    pre = [r["pre_ns"] for r in folds if r.get("kind") == "wq" and r.get("pre_ns", 0) > 0]
    s["pc"]["all"] = [len(pre), sum(pre) / 1e9, max(pre, default=0) / 1e6]
    s["pc_vstats"] = [ing["pc_waited"], ing["pc_ns"] / 1e9, ing["pc_ns_max"] / 1e6]
    # Folds: queue wait (push → start on the folder; and in the pool), push → publish, by graph.
    pf = [r for r in folds if r.get("kind") == "plfold"]
    keys = sorted({r["key"] for r in pf})
    s["folds"] = dict(n=len(pf), vectors=sum(r["vectors"] for r in pf),
                      cpu_s=sum(r["ns_cpu"] for r in pf) / 1e9,
                      push_to_end_ms=q(np.array([(r["t_end"] - r["t_push"]) / 1e6 for r in pf]), (50, 99)) if pf else None,
                      pool_qwait_ms=q(np.array([r["bp_qwait"] / 1e6 for r in pf]), (50, 99)) if pf else None,
                      folder_qwait_ms=q(np.array([(r["t_start"] - r["t_push"]) / 1e6 for r in pf]), (50, 99)) if pf else None,
                      graphs_seen=len(keys))
    # Samples: backlog over the cap per graph, CPU cores, threads, load, RSS.
    S = json.load(op(os.path.join(OUT, f"{a}.samples.json")))
    win = [x for x in S if t0 <= x["t"] <= t_one + 1]
    s["over_cap_s"] = {}
    for g in graphs:
        s["over_cap_s"][g] = sum(1 for x in win if x.get("vbp", {}).get(g) and x["vbp"][g][0] > x["vbp"][g][1])
    s["over_cap_s"]["any"] = sum(1 for x in win if any(x.get("vbp", {}).get(g) and x["vbp"][g][0] > x["vbp"][g][1] for g in graphs))
    s["backlog_peak"] = {g: max((x["vbp"][g][0] for x in win if x.get("vbp", {}).get(g)), default=0) for g in graphs}
    s["frozen_peak"] = {g: max((x["vbp"][g][2] for x in win if x.get("vbp", {}).get(g)), default=0) for g in graphs}
    load = [x for x in S if t0 <= x["t"] <= t_last]
    cores, busy = [], []
    for x0, x1 in zip(load, load[1:]):
        dt = x1["t"] - x0["t"]
        cores.append((x1["cpu"] - x0["cpu"]) / dt)
        if x1.get("bp_busy_ns") is not None and x0.get("bp_busy_ns") is not None:
            busy.append((x1["bp_busy_ns"] - x0["bp_busy_ns"]) / 1e9 / dt)
    s["cores"] = [float(np.mean(cores)), float(np.max(cores))] if cores else None
    s["busy_threads"] = [float(np.mean(busy)), float(np.max(busy))] if busy else None
    s["alive"] = [float(np.mean([x["bp_alive"] for x in load if x.get("bp_alive") is not None])),
                  max(x["bp_alive"] for x in load if x.get("bp_alive") is not None)] if load else None
    s["alive_max"] = ing.get("bp_alive_max")
    s["busy_max"] = ing.get("bp_busy_max")
    s["os_threads_max"] = max((x["threads"] for x in S), default=0)
    s["os_threads0"] = start["threads0"]
    s["load_max"] = max((x["load1"] for x in S), default=0)
    s["load_mean_in_load"] = float(np.mean([x["load1"] for x in load])) if load else None
    s["rss_mib"] = get(a, "stop")[-1]["rss_max_mib"]
    # Graphs per read: the histogram's delta during the load (process-wide).
    h = [ing.get(f"pl_qg_{i}", 0) for i in range(33)]
    s["graphs_per_read_max"] = max((i for i, v in enumerate(h) if v > 0), default=0)
    s["graphs_per_read_mean"] = sum(i * v for i, v in enumerate(h)) / max(1, sum(h))
    # Merges: vectors into main per second, all graphs, from the load's start to the last merge.
    mg = [json.loads(x) for x in op(os.path.join(OUT, f"{a}.merges.jsonl")) if x.strip()]
    mg = [m for m in mg if m.get("published")]
    if mg:
        last = max(m["t_end"] for m in mg) / 1e9
        tot = sum(m["taken_live"] for m in mg)
        s["merge"] = dict(n=len(mg), vectors=tot, span_s=last - t0, per_s=tot / max(1e-9, last - t0),
                          wall_s=sum(m["ns_total"] for m in mg) / 1e9, cpu_s=sum(m["cpu_total"] for m in mg) / 1e9,
                          in_load_per_s=sum(m["taken_live"] for m in mg if m["t_end"] / 1e9 <= t_last) / (t_last - t0))
    # PING.
    pg = np.load(op(os.path.join(OUT, f"{a}.ping.npy"), "rb"))
    s["ping"] = q(pg[:, 1] * 1000, (50, 99)) + [len(pg)]
    # Check.
    s["check"] = {r["graph"]: dict(count=r["count"], ids_ok=r["ids_ok"], r40=r["recall40"], r10=r["recall10"])
                  for r in get(a, "check")}
    return s


def main():
    S, tables = {}, []
    for grp in GROUPS:
        have = [a for a in grp if get(a, "ingest") and get(a, "stop")]
        S.update({a: summary(a) for a in have})
        if have:
            tables.append(one_table(S, have))
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "table.md"), "w").write("\n\n".join(tables) + "\n")
    print("\n\n".join(tables))


def one_table(S, cols):

    def row(label, fn):
        cells = []
        for a in cols:
            try:
                cells.append(fn(S[a]))
            except Exception as e:  # noqa: BLE001
                cells.append(f"err {e}")
        return "| " + label + " | " + " | ".join(cells) + " |"

    def pg(s, key, fmt):
        gs = [k for k in s[key] if k != "all"]
        return "<br>".join([f"all {fmt(s[key]['all'])}"] + [f"{g} {fmt(s[key][g])}" for g in gs]) if "all" in s[key] else ""

    L = ["| | " + " | ".join(f"{a} (K={S[a]['K']}, {'pool ' + str(S[a]['pool']) if S[a]['pool'] else 'per graph'})" for a in cols) + " |",
         "|---|" + "---|" * len(cols)]
    L.append(row("load time, s (first write → last write)", lambda s: f"{s['load_s']}"))
    L.append(row("reads in the load, p50 / p99 / p99.9 / max ms", lambda s: pg(s, "reads", lambda v: f"{v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f} / {v[3]:.1f}")))
    L.append(row("graphs per read in the load: mean; most (process-wide; 32 = 32+)", lambda s: f"{s['graphs_per_read_mean']:.2f}; {s['graphs_per_read_max']}"))
    L.append(row("writes at the client, p50 / p99 / max ms", lambda s: pg(s, "writes", lambda v: f"{v[0]:.0f} / {v[1]:.0f} / {v[2]:.0f}")))
    L.append(row("pre-commit waits: count, total s, max ms (wq rows)", lambda s: pg(s, "pc", lambda v: f"{v[0]}, {v[1]:.2f} s, {v[2]:.0f}")))
    L.append(row("VSTATS pc_waited, pc_ns s, pc_ns_max ms (pooled, in the load)", lambda s: f"{s['pc_vstats'][0]}, {s['pc_vstats'][1]:.2f} s, {s['pc_vstats'][2]:.0f}"))
    L.append(row("1 s samples with the backlog over the cap (per graph; any)", lambda s: ", ".join(f"{g} {v}" for g, v in s["over_cap_s"].items())))
    L.append(row("backlog peak (entries not in main), per graph", lambda s: ", ".join(f"{g} {v:,}" for g, v in s["backlog_peak"].items())))
    L.append(row("merge: vectors into main per s, all graphs (to the last merge; in the load)", lambda s: f"{s['merge']['per_s']:,.0f}; {s['merge']['in_load_per_s']:,.0f}"))
    L.append(row("merges published; merge CPU s / wall s", lambda s: f"{s['merge']['n']}; {s['merge']['cpu_s']:.0f} / {s['merge']['wall_s']:.0f}"))
    L.append(row("last write → every graph one main, s", lambda s: f"{s['one_main_s']}" + ("" if s["one_main_reached"] else " (cap, not reached)")))
    L.append(row("folds: count; push → publish p50 / p99 / max ms", lambda s: f"{s['folds']['n']}; " + "{:.0f} / {:.0f} / {:.0f}".format(*s['folds']['push_to_end_ms'][:3])))
    L.append(row("folds: wait in the pool's queue p50 / p99 / max ms", lambda s: "{:.1f} / {:.1f} / {:.1f}".format(*s['folds']['pool_qwait_ms'][:3]) if s["pool"] else "–"))
    L.append(row("process CPU in the load, cores: mean / max (1 s)", lambda s: f"{s['cores'][0]:.2f} / {s['cores'][1]:.2f}"))
    L.append(row("build threads busy: mean in the load; most at one instant", lambda s: f"{s['busy_threads'][0]:.2f}; {s['busy_max']}"))
    L.append(row("build threads alive (1 s samples): mean / max; most ever", lambda s: f"{s['alive'][0]:.1f} / {s['alive'][1]}; {s['alive_max']}"))
    L.append(row("OS threads in the process: at start; max", lambda s: f"{s['os_threads0']}; {s['os_threads_max']}"))
    L.append(row("load average (1 min): mean in the load; max", lambda s: f"{s['load_mean_in_load']:.1f}; {s['load_max']:.1f}"))
    L.append(row("PING p50 / p99 / max ms", lambda s: "{:.2f} / {:.2f} / {:.1f}".format(*s["ping"][:3])))
    L.append(row("peak RSS MiB (1 s samples)", lambda s: f"{s['rss_mib']:,.0f}"))
    L.append(row("recall@40 (200 q) per graph; ids match", lambda s: ", ".join(f"{g} {c['r40']:.4f}" for g, c in s["check"].items()) + "; " + ("all" if all(c["ids_ok"] for c in s["check"].values()) and len(s["check"]) == s["K"] else "NO")))
    return "\n".join(L)


main()
