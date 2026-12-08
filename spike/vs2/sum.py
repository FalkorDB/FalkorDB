# VS2: reads (median us/query per arm and ef, ratio to the attribute store, rounds faster of N,
# differs, distance counts equal), the read stores' structure, SETs (second round), the allocator's
# bytes per SET, and the memory test's lines, from one machine's outputs.
import json, sys, statistics as st, glob, os
d = sys.argv[1]
arms = ["attr_store", "vs2", "vs1", "flat", "vs2_s4", "vs2_s100", "vs2_s100_dirpf"]
for f in sorted(glob.glob(os.path.join(d, "vector_store2_reads_*.out"))):
    L = [json.loads(l) for l in open(f) if l.startswith("{")]
    rows = [r for r in L if "arm" in r]
    rds = sorted({r["round"] for r in rows})
    for ef in sorted({r["ef"] for r in rows}):
        g = lambda a, rd=None: [r["us_per_q"] for r in rows if r["ef"] == ef and r["arm"] == a and (rd is None or r["round"] == rd)]
        med = {a: st.median(g(a)) for a in arms}
        wins = {a: sum(1 for rd in rds if g(a, rd)[0] < g("attr_store", rd)[0]) for a in arms}
        bad = sum(r["differs_from_attr_store"] for r in rows if r["ef"] == ef)
        deq = all(r["dist_equal"] for r in rows if r["ef"] == ef)
        nsd = st.median(r["ns_per_dist"] for r in rows if r["ef"] == ef and r["arm"] == "attr_store")
        print(os.path.basename(f), "ef", ef, "A", round(med["attr_store"], 1), f"({nsd:.0f} ns/dist)", " ".join(f"{a} {med[a]/med['attr_store']:.3f}x ({wins[a]}/{len(rds)})" for a in arms[1:]), "differs", bad, "dist_equal", deq)
    for r in L:
        if "state" in r or "alloc_bytes_per_set" in r:
            print(os.path.basename(f), r)
        if "set" in r and r["round"] == 1:
            print(os.path.basename(f), "SET", r["set"], "p50", r["ns_p50"], "p99", r["ns_p99"], "mean", r["ns_mean"], "copied", r.get("bytes_copied_per_set", "-"))
for f in sorted(glob.glob(os.path.join(d, "vector_store2_memory_*.out"))):
    for l in open(f):
        if l.startswith("{"):
            print(os.path.basename(f), l.strip())
