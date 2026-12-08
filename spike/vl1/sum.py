# VL1: reads (median us/query per arm and ef, ratio to A, rounds faster than A), memory, and the
# write replays (median wall, p50/p99 per edit, copies) from one machine's outputs.
import json, sys, statistics as st, glob, os
d = sys.argv[1]
for f in sorted(glob.glob(os.path.join(d, "packed_rows_reads_*.out"))):
    L = [json.loads(l) for l in open(f) if l.startswith("{")]
    rows = [r for r in L if "arm" in r]
    arms = ["A_records", "A1_count", "V_packed", "A0_csr"]
    rds = sorted({r["round"] for r in rows})
    for ef in sorted({r["ef"] for r in rows}):
        g = lambda a, rd=None: [r["us_per_q"] for r in rows if r["ef"] == ef and r["arm"] == a and (rd is None or r["round"] == rd)]
        med = {a: st.median(g(a)) for a in arms}
        wins = {a: sum(1 for rd in rds if g(a, rd)[0] < g("A_records", rd)[0]) for a in arms}
        bad = sum(r["differs_from_a"] for r in rows if r["ef"] == ef)
        deq = all(r["dist_equal_a"] for r in rows if r["ef"] == ef)
        print(os.path.basename(f), "ef", ef, "A", round(med["A_records"], 1), " ".join(f"{a} {med[a]/med['A_records']:.3f}x ({wins[a]}/{len(rds)})" for a in arms[1:]), "differs", bad, "dist_equal", deq)
    for r in L:
        if "memory" in r:
            print(os.path.basename(f), r["memory"], {k: (v["per_vector"] if isinstance(v, dict) else v) for k, v in r.items() if k not in ("memory", "main")})
for f in sorted(glob.glob(os.path.join(d, "packed_rows_writes_*.out"))):
    L = [json.loads(l) for l in open(f) if l.startswith("{")]
    for r in L:
        if "merge" in r or "log" in r:
            print(os.path.basename(f), r)
    reps = [r for r in L if "replay" in r]
    for name in ("W1_merge", "W2_w_inserts"):
        for form in ("A_records", "V_packed"):
            x = [r for r in reps if r["replay"] == name and r["form"] == form and r["round"] > 0]
            if not x:
                continue
            print(os.path.basename(f), name, form, "wall_ms", st.median(r["wall_ms"] for r in x), "p50", st.median(r["ns_p50"] for r in x), "p99", st.median(r["ns_p99"] for r in x), "mean", st.median(r["ns_mean"] for r in x), "blocks", x[0]["blocks_copied"], "bytes", x[0]["bytes_copied"], "equal", all(r["rows_equal_real"] for r in reps if r["replay"] == name and r["form"] == form))
