"""P1: tables from the raw outputs in spike/p1/out.  table.py <out dir>
Reads: g1.jsonl rows tagged p1_<cfg>_d<D>_r<round> (ours, 26613) and p1_main_r<round> (today's, 26611); the
cpu-clock profiles at ef 40 (cats_<tag>.txt, 5,000 queries) with their prof_<tag> rows for distances, and the
uprobe row for today's distances. Writes: rows.jsonl (w5p1.py, W5's row format)."""
import glob, json, os, re, statistics as st, sys

OUT = sys.argv[1]
CFG = ("off", "s", "e", "es")
g1 = [json.loads(x) for x in open(os.path.join(OUT, "g1.jsonl")) if x.startswith("{")]


def name(c, d):
    return {"off": "off", "s": "step 2", "e": f"step 1, depth {d}", "es": f"both, depth {d}", "main": "today's engine"}[c]


print("## Reads, 200k, one client, 10,000 queries per run: p50 ms per round (r1 / r2), recall, distances/query")
print("| setting | ef 10 | ef 40 | ef 100 | recall ef 10 / 40 / 100 | distances ef 10 / 40 / 100 |")
print("|---|---|---|---|---|---|")
keys = sorted({(m.group(1), m.group(2)) for r in g1 if r.get("what") == "lat"
               for m in [re.fullmatch(r"p1_(off|s|e|es)_d(\d)_r\d", r.get("tag", ""))] if m}, key=lambda k: (k[1], CFG.index(k[0])))
for c, d in keys + [("main", None)]:
    tag = r"p1_main_r\d" if c == "main" else rf"p1_{c}_d{d}_r\d"
    cells, recs, ev = [], [], []
    for ef in (10, 40, 100):
        rs = sorted([r for r in g1 if r.get("what") == "lat" and r["ef"] == ef and re.fullmatch(tag, r.get("tag", ""))],
                    key=lambda r: r["tag"])
        cells.append(" / ".join(f"{r['run0']['p50_ms']:.3f}" for r in rs))
        recs.append(f"{rs[0]['recall']:.4f}")
        ev.append(f"{rs[0].get('evals') or '-'}")
    label = name(c, d) + ("" if c == "main" else f" (d{d} set)")
    print(f"| {label} | {' | '.join(cells)} | {' / '.join(recs)} | {' / '.join(ev)} |")

print()
print("## Search CPU at ef 40 (cpu-clock 10 kHz, 5,000 queries, cats.py: walk + vector fetch + distance kernel)")
print("| profile | search µs/query | distances/query | µs per distance | server CPU µs/query |")
print("|---|---|---|---|---|")
main_ev = [r["per_query"] for r in g1 if r.get("what") == "probe" and r["ef"] == 40 and r["nq"] == 5000]
for f in sorted(glob.glob(os.path.join(OUT, "cats_*.txt"))):
    tag = os.path.basename(f)[5:-4]
    txt = open(f).read()
    s = sum(float(m.group(1)) for m in re.finditer(r"(?:search: [^\n]*?|distance kernel)\s+\d+\s+([\d.]+) us/q", txt))
    tot = float(re.search(r"([\d.]+) us CPU per query", txt).group(1))
    if tag.startswith("main"):
        ev = main_ev[0] if main_ev else None
    else:
        pr = [r for r in g1 if r.get("tag") == f"prof_{tag}"]
        ev = pr[0].get("evals") if pr else None
    print(f"| {tag} | {s:.1f} | {ev} | {s / ev:.3f} | {tot:.0f} |" if ev else f"| {tag} | {s:.1f} | - | - | {tot:.0f} |")

rows_p = os.path.join(OUT, "rows.jsonl")
if os.path.exists(rows_p):
    rows = [json.loads(x) for x in open(rows_p)]
    N = 20000

    def f(xs, nd=1):
        return f"{st.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"

    print()
    print("## Write path, 20k, W's build list 64, 1 merge thread, fresh server per run (median [min-max] over rounds)")
    print("| setting | runs | writer CPU µs/vec | W insert µs/vec (ns_apply) | W search µs/vec | merge thread CPU µs/vec | "
          "merge ns_m_total µs/vec | ingest s | guess right | recall ef 10 / 40 / 100 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    groups = {}
    for r in rows:
        if r["phase"] == "run":
            d = r["env"].get("FALKORDB_VECTOR_P1_EARLY", "-")
            groups.setdefault((r["cfg"], d), []).append(r)
    for (c, d), rs in sorted(groups.items(), key=lambda kv: (CFG.index(kv[0][0]), kv[0][1])):
        w = [sum(x[2] for x in r["threads"] if not x[3] and x[1].startswith("redis-server")) / N * 1e6 for r in rs]
        m = [sum(x[2] for x in r["threads"] if x[1].startswith("falkordb-index")) / N * 1e6 for r in rs]
        us = lambda r, k: r["vstats"][k] / N / 1000
        g = [r["vstats"]["p1_hits"] / r["vstats"]["p1_guesses"] for r in rs if r["vstats"].get("p1_guesses")]
        rc = " / ".join(f"{st.median(r['reads'][ef]['recall'] for r in rs):.4f}" for ef in ("10", "40", "100"))
        print(f"| {name(c, d)} | {len(rs)} | {f(w, 0)} | {f([us(r, 'ns_apply') for r in rs])} | "
              f"{st.median(us(r, 'ns_search') for r in rs):.1f} | {f(m, 0)} | {f([us(r, 'ns_m_total') for r in rs])} | "
              f"{f([r['ingest_s'] for r in rs], 2)} | {f'{st.median(g):.3f}' if g else '-'} | {rc} |")
