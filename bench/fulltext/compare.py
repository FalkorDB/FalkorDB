#!/usr/bin/env python3
"""compare.py results/*.json [--base c] [--detail]  -> markdown report on stdout."""
import argparse, json, math, statistics, sys, collections

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--base", default="c", help="label used as the ratio baseline")
ap.add_argument("--detail", action="store_true", help="also print every query")
a = ap.parse_args()

R = collections.defaultdict(dict)  # corpus -> label -> result
for f in a.files:
    d = json.load(open(f))
    R[d["corpus"]][d["label"]] = d


def f2(x, p=2):
    return "-" if x is None else f"{x:.{p}f}"


def mb(x):
    return "-" if x is None else f"{x / 1e6:.1f}"


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def labels(res):
    ls = sorted(res)
    if a.base in ls:
        ls.remove(a.base)
        ls.insert(0, a.base)
    return ls


def qkey(q):
    return (q["phase"], q["cat"], q["q"])


def table(hdr, rows):
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join("---" for _ in hdr) + "|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def idx_mb(g):
    try:
        return g["graph_memory"]["indices_sz_mb"]
    except Exception:
        return None


for corpus, res in sorted(R.items()):
    ls = labels(res)
    base = res.get(a.base)
    print(f"# Corpus: {corpus}  ({next(iter(res.values()))['n_docs']} docs)\n")
    for l in ls:
        if res[l].get("fatal"):
            print(f"**{l}: FATAL {res[l]['fatal']}**\n")

    # ---- mismatches first
    qs = collections.defaultdict(dict)
    for l in ls:
        for q in res[l].get("queries", []) + res[l].get("two_field", {}).get("queries", []):
            qs[qkey(q)][l] = q
    bad = []
    for k, per in qs.items():
        hits = {l: (q.get("hits") if "error" not in q else "ERR: " + q["error"][:40]) for l, q in per.items()}
        if len(set(map(str, hits.values()))) > 1:
            bad.append((k, hits))
    print(f"## Hit-count mismatches: {len(bad)} of {len(qs)} queries\n")
    if bad:
        table(["cat", "query"] + ls, [[k[1], f"`{k[2]}`"] + [bad_h.get(l, "-") for l in ls] for k, bad_h in bad])
    # score and top-10 comparisons vs base
    if base:
        sc, ov = collections.defaultdict(list), collections.defaultdict(list)
        sbad = []
        for k, per in qs.items():
            if a.base not in per or "top_ids" not in per[a.base]:
                continue
            b = per[a.base]
            for l in ls[1:]:
                q = per.get(l)
                if not q or "top_ids" not in q or not b["top_ids"]:
                    continue
                if q.get("hits") != b.get("hits"):
                    continue
                ov[(l, k[1])].append(len(set(b["top_ids"]) & set(q["top_ids"])) / max(1, len(b["top_ids"])))
                if b.get("max_score") is not None and q.get("max_score") is not None and abs(b["max_score"] - q["max_score"]) > 1e-3 * max(1, abs(b["max_score"])):
                    sbad.append((k, l, b["max_score"], q["max_score"]))
        if ov:
            print("## overlap@10 vs " + a.base + " (queries with equal hit counts; tie order makes <1.0 not necessarily wrong)\n")
            cats = sorted({c for (_, c) in ov})
            table(["cat"] + ls[1:], [[c] + [f2(statistics.fmean(ov[(l, c)]), 2) if ov.get((l, c)) else "-" for l in ls[1:]] for c in cats])
        if sbad:
            print(f"## max-score differences vs {a.base}: {len(sbad)} queries\n")
            table(["cat", "query", "engine", a.base + " max", "engine max"], [[k[1], f"`{k[2]}`", l, f2(x, 4), f2(y, 4)] for k, l, x, y in sbad])

    # ---- build / memory
    print("## Build and memory\n")
    rows = []
    for l in ls:
        d = res[l]
        mbf, maf = d.get("mem_before_index", {}), d.get("mem_after_index", {})
        rows.append([l, f2(d.get("load_s"), 1), f2(d.get("index", {}).get("ready_s"), 1), d.get("index", {}).get("form", "-"),
                     mb(mbf.get("used_memory")), mb(maf.get("used_memory")),
                     mb(maf.get("used_memory", 0) - mbf.get("used_memory", 0)) if maf and mbf else "-",
                     mb(maf.get("used_memory_rss")), idx_mb(maf)])
    table(["engine", "load s (no idx)", "index build s", "DDL form", "used MB before", "used MB after", "index delta MB", "RSS MB after", "GRAPH.MEMORY indices_sz_mb"], rows)
    if base:
        b = base["index"]["ready_s"]
        print("Index build time ratio vs " + a.base + ": " + ", ".join(f"{l} {res[l]['index']['ready_s'] / b:.2f}x" for l in ls[1:] if "index" in res[l]) + "\n")

    # ---- query tables
    for title, variant, fld in (("server-reported time, count variant", "count", "srv"),
                                ("server-reported time, top-10 variant", "top", "srv"),
                                ("client wall time, count variant", "count", "cli"),
                                ("client wall time, top-10 variant", "top", "cli")):
        per_cat = collections.defaultdict(lambda: collections.defaultdict(list))
        for k, per in qs.items():
            for l, q in per.items():
                s = (q.get(variant) or {}).get(fld)
                if s:
                    per_cat[k[1]][l].append((s["p50"], s["p99"], k))
        print(f"## Latency ms: {title} (median across instances of p50 / p99; ratio = geomean of per-query p50 ratios vs {a.base})\n")
        hdr = ["category"]
        for l in ls:
            hdr += [f"{l} p50", f"{l} p99"] + ([f"{l} p50x", f"{l} p99x"] if l != a.base else [])
        rows = []
        for cat, per in per_cat.items():
            row = [cat]
            for l in ls:
                v = per.get(l, [])
                row += [f2(statistics.median([x[0] for x in v]), 3) if v else "-", f2(statistics.median([x[1] for x in v]), 3) if v else "-"]
                if l != a.base:
                    r50, r99 = [], []
                    bm = {x[2]: x for x in per.get(a.base, [])}
                    for x in v:
                        if x[2] in bm:
                            r50.append(x[0] / bm[x[2]][0] if bm[x[2]][0] else None)
                            r99.append(x[1] / bm[x[2]][1] if bm[x[2]][1] else None)
                    g50, g99 = gmean(r50), gmean(r99)
                    row += [f"{g50:.2f}x" if g50 else "-", f"{g99:.2f}x" if g99 else "-"]
            rows.append(row)
        table(hdr, rows)

    # ---- concurrency / writes
    print("## Concurrency (16 client threads, mixed queries)\n")
    table(["engine", "qps", "p50 ms", "p99 ms", "errors"], [[l, f2(res[l].get("concurrency", {}).get("qps"), 0), f2(res[l].get("concurrency", {}).get("p50")),
                                                           f2(res[l].get("concurrency", {}).get("p99")), res[l].get("concurrency", {}).get("errors", "-")] for l in ls])
    print("## Writes with fulltext index present (ops/s; p50/p99 ms per op)\n")
    rows = []
    for l in ls:
        w = res[l].get("writes", {})
        row = [l]
        for k in ("create_batch1", "create_batch100", "update", "delete"):
            x = w.get(k)
            row.append(f"{x['ops_per_s']:.0f} ({x['p50_ms']:.2f}/{x['p99_ms']:.2f})" if x else "-")
        row.append(f"{w['create_batch100']['docs_per_s']:.0f}" if "create_batch100" in w else "-")
        row.append(w.get("update_visible_hits", "-"))
        rows.append(row)
    table(["engine", "create x1", "create x100 (batches/s)", "SET text", "DELETE", "docs/s in x100", "unique-token hits after update (want 1)"], rows)
    tf = [l for l in ls if "two_field" in res[l]]
    if tf:
        print("## Two-field index (title+text, first 100k docs)\n")
        table(["engine", "load s", "index build s", "server used MB after (whole process, includes the main graph)"], [[l, f2(res[l]["two_field"]["load_s"], 1), f2(res[l]["two_field"]["index"]["ready_s"], 1),
                                                                   mb(res[l]["two_field"]["memory"]["used_memory"])] for l in tf])
    if a.detail:
        print("## Per-query detail (server p50/p99 ms, count variant; hits)\n")
        rows = []
        for k, per in qs.items():
            row = [k[1], f"`{k[2]}`"]
            for l in ls:
                q = per.get(l)
                s = (q or {}).get("count", {}).get("srv") if q else None
                row.append(f"{f2(s['p50'], 3)}/{f2(s['p99'], 3)} h={q['hits']}" if s else "-")
            rows.append(row)
        table(["cat", "query"] + ls, rows)
