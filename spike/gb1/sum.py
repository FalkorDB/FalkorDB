# GB1: median us/query per arm and ef, ratio to A, plus correctness flags.
import json, sys, statistics as st
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"arm"')]
arms=["A_records","B_iterator","C_arrays","A0_csr"]
for ef in sorted({r["ef"] for r in rows}):
    med={a: st.median([r["us_per_q"] for r in rows if r["ef"]==ef and r["arm"]==a]) for a in arms}
    cpu={a: st.median([r["cpu_us_per_q"] for r in rows if r["ef"]==ef and r["arm"]==a]) for a in arms}
    # rounds where the arm was faster than A in the same round
    wins={a: sum(1 for rd in {r["round"] for r in rows} if [r for r in rows if r["ef"]==ef and r["arm"]==a and r["round"]==rd][0]["us_per_q"] < [r for r in rows if r["ef"]==ef and r["arm"]=="A_records" and r["round"]==rd][0]["us_per_q"]) for a in arms}
    bad=sum(r["differs_from_a"] for r in rows if r["ef"]==ef); deq=all(r["dist_equal_a"] for r in rows if r["ef"]==ef)
    rec={r["recall10"] for r in rows if r["ef"]==ef}; dist={r["dist_per_q"] for r in rows if r["ef"]==ef}
    print(f"ef {ef}: A {med['A_records']:.1f} us (cpu {cpu['A_records']:.1f}) | " + " | ".join(f"{a} {med[a]/med['A_records']:.3f}x (cpu {cpu[a]/cpu['A_records']:.3f}x, faster {wins[a]}/{len({r['round'] for r in rows})})" for a in arms[1:]) + f" | differs {bad} dist_equal {deq} recall {sorted(rec)} dist {sorted(dist)}")
