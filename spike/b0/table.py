"""B0 tables from out/*.jsonl: build, read curve (median of rounds), equal-recall comparison."""
import json, os, sys
from collections import defaultdict
from statistics import median

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "out")
rows = []
for s in ("m0", "m4", "ours"):
    f = os.path.join(OUT, f"{s}.jsonl")
    if os.path.exists(f):
        rows += [json.loads(x) for x in open(f)]
MIB = 2**20

print("## build")
for s in ("m0", "m4", "ours"):
    rs = [r for r in rows if r["srv"] == s]
    get = lambda ph, **kw: next((r for r in rs if r["phase"] == ph and all(r.get(k) == v for k, v in kw.items())), None)
    ld, m0_, ix, m1 = get("load", graph="b0"), get("mem", tag="noindex"), get("index"), get("mem", tag="indexed")
    if not ix:
        continue
    print(f"{s}: load {ld and ld['secs']} s | rss noindex {m0_['rss_mib']} | build returned {ix['secs_returned']} "
          f"operational {ix['secs_operational']} complete {ix['secs_complete']} s, cpu {ix['cpu_secs']} s, "
          f"threads {ix['top_thread_cpu'][:6]} | hwm {ix['hwm']/MIB:.1f} | rss indexed {m1 and m1['rss_mib']} | "
          f"B/vec {m1 and round((m1['rss'] - m0_['rss']) / 1e6)} | probes w {ix['probe_writes']} max {ix['probe_write_max_s']} s "
          f"(>1 s: {ix['probe_writes_over_1s']}), r {ix['probe_reads']} max {ix['probe_read_max_s']} s")

reads = defaultdict(list)
for r in rows:
    if r["phase"] == "reads":
        reads[(r["srv"], r["graph"], r["tag"][:3] if r["tag"].startswith("ing") else "rounds", r["clients"], r["ef"])].append(r)


def curve(srv, graph, kind, clients):
    pts = []
    for (s, g, k, c, ef), rs in sorted(reads.items()):
        if (s, g, k, c) == (srv, graph, kind, clients):
            pts.append(dict(ef=ef, n=len(rs), recall=median(x["recall"] for x in rs),
                            p50=median(x["p50_ms"] for x in rs), p99=median(x["p99_ms"] for x in rs),
                            qps=median(x["qps"] for x in rs), evals=rs[0].get("evals"),
                            graphs=rs[0].get("graphs"),
                            p50r=(min(x["p50_ms"] for x in rs), max(x["p50_ms"] for x in rs)),
                            p99r=(min(x["p99_ms"] for x in rs), max(x["p99_ms"] for x in rs))))
    return pts


def interp(pts, rc, key):
    pts = sorted(pts, key=lambda p: p["recall"])
    for a, b in zip(pts, pts[1:]):
        if a["recall"] <= rc <= b["recall"]:
            w = (rc - a["recall"]) / (b["recall"] - a["recall"]) if b["recall"] > a["recall"] else 0
            return a[key] + w * (b[key] - a[key]), (a["ef"], b["ef"])
    return None, None


for graph, kind in (("b0", "rounds"), ("ing", "ing")):
    for clients in (1, 8):
        print(f"\n## reads graph={graph} {kind} clients={clients} (median of rounds; p50/p99 range over rounds)")
        for s in ("m0", "m4", "ours"):
            for p in curve(s, graph, kind, clients):
                print(f"{s:4} ef {p['ef']:3} n{p['n']} recall {p['recall']:.4f} p50 {p['p50']:.3f} {p['p50r']} "
                      f"p99 {p['p99']:.3f} {p['p99r']} qps {p['qps']} evals {p['evals']} graphs {p['graphs']}")
        ours = curve("ours", graph, kind, clients)
        for ref in ("m0", "m4"):
            ms = curve(ref, graph, kind, clients)
            if not ms or not ours:
                continue
            print(f"-- equal recall, {ref}'s points against ours interpolated on recall")
            for m in ms:
                p50, br = interp(ours, m["recall"], "p50")
                p99, _ = interp(ours, m["recall"], "p99")
                qps, _ = interp(ours, m["recall"], "qps")
                ev, _ = interp(ours, m["recall"], "evals")
                if p50 is None:
                    lo = min(ours, key=lambda p: p["recall"])
                    print(f"{ref} ef {m['ef']:3} recall {m['recall']:.4f}: outside ours' curve "
                          f"(ours' lowest: ef {lo['ef']} recall {lo['recall']:.4f} p50 {lo['p50']:.3f} p99 {lo['p99']:.3f})")
                    continue
                print(f"{ref} ef {m['ef']:3} recall {m['recall']:.4f}: {ref} p50 {m['p50']:.3f} p99 {m['p99']:.3f} qps {m['qps']} | "
                      f"ours (ef {br[0]}-{br[1]}) p50 {p50:.3f} p99 {p99:.3f} qps {qps:.0f} evals {ev:.0f} | "
                      f"ratio p50 {p50 / m['p50']:.2f} p99 {p99 / m['p99']:.2f} qps {qps / m['qps']:.2f}")

print("\n## ingest")
for r in rows:
    if r["phase"] in ("ingest", "vmerge") or (r["phase"] == "mem" and r["tag"] == "ingested"):
        print({k: v for k, v in r.items() if k not in ("vstats",)})
