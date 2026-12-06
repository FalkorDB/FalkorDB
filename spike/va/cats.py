"""G1: perf report --sort dso,sym -n (flat, cpu-clock 10 kHz) -> us per query by category.
usage: cats.py <perf_full.txt> <queries> [hz]"""
import re, sys

SEARCH_OURS = ("vec_f32_staged", "search_into", "score_batch", "VectorSet>::query", "VectorIndex>::query")
KERNEL = ("sqeuclid", "simsimd_l2sq", "L2Sqr")
VECSIM = ("processCandidate", "greedySearch", "HNSWIndex", "priority_queue", "VisitedNodes", "vecsim_stl",
          "VecSim", "candidates", "BruteForce", "topKQuery")
GLUE_MAIN = ("DocTable", "RediSearch_", "vector_query_nodes", "get_attrs_by_idx_batch_into", "Value as core::clone",
             "pthread_mutex", "__aarch64_ldadd", "drop_glue::<graph::runtime::value::Value>", "IndexSpec", "QueryIterator",
             "NewVectorIterator", "HybridIterator", "VecSimQueryReply", "VecSimBatchIterator", "RSIndexResult", "Index_")
PARSE = ("parser", "lexer", "Lexer", "Parser", "binder", "Binder", "orx_", "ExprIR", "planner", "dec2flt", "FromStr")


def cat(dso, s):
    if any(k in s for k in KERNEL):
        return "distance kernel"
    if any(k in s for k in SEARCH_OURS):
        return "search: fetch + loop (ours)" if "vec_f32_staged" not in s else "search: vector fetch (ours)"
    if any(k in s for k in VECSIM):
        return "search: loop (vecsim)"
    if any(k in s for k in GLUE_MAIN):
        return "index glue, results, atomics"
    if dso == "libfalkordb.so" and any(k in s for k in PARSE):
        return "parse/bind/plan"
    if "jemalloc" in dso or s in ("malloc", "free", "malloc_usable_size", "calloc", "realloc") or "alloc" in s.lower():
        return "alloc"
    if dso == "[kernel.kallsyms]":
        return "kernel"
    if dso in ("redis-check-rdb", "libc.so.6", "[vdso]") or "ld-linux" in dso:
        return "redis/libc"
    return "other " + dso


rows = []
for line in open(sys.argv[1]):
    m = re.match(r"\s*([\d.]+)%\s+(\d+)\s+(\S+)\s+\[(.)\]\s+(.*)$", line)
    if m:
        rows.append((int(m.group(2)), m.group(3), m.group(5).strip()))
nq, hz = int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 10000.0
us = 1e6 / hz / nq
agg = {}
for c, d, s in rows:
    k = cat(d, s)
    agg[k] = agg.get(k, 0) + c
tot = sum(agg.values())
print(f"{sys.argv[1]}: {tot} samples, {tot * us:.1f} us CPU per query")
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print(f"  {k:32s} {v:7d} {v * us:7.1f} us/q")
