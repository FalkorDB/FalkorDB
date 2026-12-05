"""W5: tables from out/rows.jsonl (median [min-max] over rounds).  table.py <out dir> [N]"""
import json, os, statistics as st, sys

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
rows = [r for r in rows if r["n"] == N]
CELLS = ("w100", "w64", "w32")


def roles(r):
    w = sum(c for _, comm, c, m in r["threads"] if not m and comm.startswith("redis-server"))
    b = sum(c for _, comm, c, m in r["threads"] if comm.startswith("falkordb-index"))
    m = sum(c for _, comm, c, is_main in r["threads"] if is_main)
    return w, b, m


def frozen_max(tag):
    s = json.load(open(os.path.join(OUT, f"{tag}.series.json")))
    v = [x["v"][0] - x["v"][5] // 5000 for x in s["samples"]]
    return max(v)


def f(xs, nd=1):
    return f"{st.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


def us(r, k):
    return r["vstats"][k] / N / 1000


print(f"## Timed runs, N = {N}, 1 merge thread (median [min-max] of the rounds)")
print("| W's L_build | rounds | writer CPU µs/vec | W apply µs/vec (VSTATS ns_apply) | W search / prune / reverse links µs/vec | "
      "merge thread CPU µs/vec | merge VSTATS ns_m_total µs/vec | ingest s | fully indexed s | batch p50 / p99 ms | "
      "most frozen waiting | recall@10 after, ef 10 / 40 / 100 | VSTATS w5 (W / main / merge L_build) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for cfg in CELLS:
    rs = [r for r in rows if r["phase"] == "run" and r["cfg"] == cfg]
    if not rs:
        continue
    R = [roles(r) for r in rs]
    v = rs[0]["vstats"]
    rc = {ef: st.median([r["reads"][ef]["recall"] for r in rs]) for ef in ("10", "40", "100")}
    print(f"| {cfg[1:]} | {len(rs)} | {f([x[0] / N * 1e6 for x in R], 0)} | {f([us(r, 'ns_apply') for r in rs])} | "
          f"{st.median([us(r, 'ns_search') for r in rs]):.1f} / {st.median([us(r, 'ns_prune') for r in rs]):.1f} / "
          f"{st.median([us(r, 'ns_back_edges') for r in rs]):.1f} | {f([x[1] / N * 1e6 for x in R], 0)} | "
          f"{f([us(r, 'ns_m_total') for r in rs])} | {f([r['ingest_s'] for r in rs], 2)} | "
          f"{f([r['indexed_s'] for r in rs], 2)} | {st.median([r['p50_ms'] for r in rs]):.0f} / "
          f"{st.median([r['p99_ms'] for r in rs]):.0f} | {max(frozen_max(r['tag']) for r in rs)} | "
          f"{rc['10']:.4f} / {rc['40']:.4f} / {rc['100']:.4f} | "
          f"{v['w5_w_lbuild']} / {v['w5_main_lbuild']} / {v['w5_m_lbuild']} |")
    print(f"<!-- {cfg} merge logs: {[r['merge_log'] for r in rs]}; inserts {[r['vstats']['inserts'] for r in rs]}; "
          f"m_inserted {[r['vstats']['m_inserted'] for r in rs]}; graphs after {[r['reads']['10']['graphs_per_q'] for r in rs]}; "
          f"ns_m_search µs/vec {[round(us(r, 'ns_m_search'), 1) for r in rs]}; count {[r['count'] for r in rs]} -->")

print()
print(f"## Reads, N = {N}: merges held off (every vector in a frozen graph built by W inserts), then after one merge")
print("| W's L_build | rounds | when | graphs/query | recall@10 ef 10 / 40 / 100 | distances/query ef 10 / 40 / 100 | KNN p50 ms ef 10 / 40 / 100 |")
print("|---|---|---|---|---|---|---|")
for cfg in CELLS:
    rs = [r for r in rows if r["phase"] == "hold" and r["cfg"] == cfg
          and r.get("batches_file", "batches.txt") == "batches.txt"]
    if not rs:
        continue
    for when in ("before", "after"):
        rd = [r[when]["reads"] for r in rs]
        rec = " / ".join(f([x[ef]["recall"] for x in rd], 4) if len({x[ef]["recall"] for x in rd}) > 1
                         else f"{rd[0][ef]['recall']:.4f}" for ef in ("10", "40", "100"))
        dist = " / ".join(f"{st.median([x[ef]['dist_per_q'] for x in rd]):.0f}" for ef in ("10", "40", "100"))
        p50 = " / ".join(f"{st.median([x[ef]['p50_ms'] for x in rd]):.2f}" for ef in ("10", "40", "100"))
        g = st.median([x["10"]["graphs_per_q"] for x in rd])
        print(f"| {cfg[1:]} | {len(rs)} | {when} | {g} | {rec} | {dist} | {p50} |")
    print(f"<!-- {cfg} hold: frozen before {[r['before']['frozen'] for r in rs]}; merge logs {[r['merge_log'] for r in rs]}; "
          f"ingest s {[r['ingest_s'] for r in rs]}; m_inserted after {[r['after']['vstats']['m_inserted'] for r in rs]} -->")

print()
print(f"## Reads, N = {N}, the same vectors in three insert orders (I1's: median of the rounds; s1, s2: one run each)")
print("| W's L_build | order | recall@10 before, ef 10 / 40 / 100 | after, ef 10 / 40 / 100 | distances/query before, ef 10 | after, ef 10 |")
print("|---|---|---|---|---|---|")
for cfg in CELLS:
    for bf in ("batches.txt", "batches_s1.txt", "batches_s2.txt"):
        rs = [r for r in rows if r["phase"] == "hold" and r["cfg"] == cfg and r.get("batches_file", "batches.txt") == bf]
        if not rs:
            continue
        cell = []
        for when in ("before", "after"):
            cell.append(" / ".join(f"{st.median([r[when]['reads'][ef]['recall'] for r in rs]):.4f}" for ef in ("10", "40", "100")))
        d = [f"{st.median([r[when]['reads']['10']['dist_per_q'] for r in rs]):.0f}" for when in ("before", "after")]
        name = "I1's" if bf == "batches.txt" else bf[8:10]
        print(f"| {cfg[1:]} | {name} | {cell[0]} | {cell[1]} | {d[0]} | {d[1]} |")
