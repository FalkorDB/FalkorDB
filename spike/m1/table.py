"""M1 tables from out/rows.jsonl: per merge, memory by phase (server-reported) and the peak split
(computed from the merge's own structures). MiB = 2^20 bytes."""
import json, os, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
M = 2 ** 20


def mib(x):
    return "n/a" if x is None else f"{x / M:,.1f}"


rows = [json.loads(l) for l in open(os.path.join(OUT, "rows.jsonl"))]
merges = [r for r in rows if r["phase"] == "merge"]
other = {(r["tag"], r["phase"], r.get("cell")): r for r in rows if r["phase"] != "merge"}

for r in merges:
    s, b = r["stats"], r["before"]
    ph = {p["phase"]: p for p in r["phases"]}
    print(f"\n## {r['tag']}: deleted {s['m_deleted']:,}, inserted {s['m_inserted']:,}, re-pruned "
          f"{s['m_repruned']:,}, blocks copied {s['m_blocks_copied']:,}, wall {r['merge_wall_s']} s "
          f"(pauses included)")
    print(f"start: used {mib(b['used'])}, RSS {mib(b['rss'])}; after (settled): used "
          f"{mib(r['after']['used'])}, RSS {mib(r['after']['rss'])}")
    print(f"peak (50 ms samples): used {mib(r['peak_used'])} (+{mib(r['peak_used'] - b['used'])}) at "
          f"{r['peak_used_t']} s; RSS {mib(r['peak_rss'])} (+{mib(r['peak_rss'] - b['rss'])}) at {r['peak_rss_t']} s")
    print("| phase | t s | used above start | RSS above start | main' blocks shared / copied / new | "
          "copied MiB | new MiB | in-degree pages MiB |")
    print("|---|---|---|---|---|---|---|---|")
    for p in r["phases"]:
        u = None if p["used"] is None else p["used"] - b["used"]
        rs = None if p["rss"] is None else p["rss"] - b["rss"]
        print(f"| {p['phase']} {p['name']} | {p['t']} | {mib(u)} | {mib(rs)} | {p['blocks_shared']:,} / "
              f"{p['blocks_copied']:,} / {p['blocks_new']:,} | {mib(p['b_copied'])} | {mib(p['b_new'])} | "
              f"{mib(p['b_indeg'])} |")
    p5 = ph.get(5, {})
    lists = s["m1_lists_new_b"] + s["m1_lists_ids_b"] + s["m1_lists_hdr_b"] + s["m1_del_sets_b"]
    main2 = p5.get("b_copied", 0) + p5.get("b_indeg", 0)
    grow = p5.get("b_new", 0)
    ins = s["m1_ins_round_max_b"] + s["m1_scratch_b"] + s["m1_walk_b"]
    sets = s["m1_input_sets_b"]
    used_up = (p5.get("used") or 0) - b["used"]
    rss_up = (p5.get("rss") or 0) - b["rss"]
    print("\ncomputed, at the end of the merge (phase 5, everything alive):")
    print(f"  main' copies of main's blocks, directory and in-degree pages: {mib(main2)}")
    print(f"  main' new blocks (inserted ids past main's): {mib(grow)}")
    print(f"  delete step output: new lists {mib(s['m1_lists_new_b'])}, guard ids {mib(s['m1_lists_ids_b'])} "
          f"(by length {mib(s['m1_lists_ids_len_b'])}), headers {mib(s['m1_lists_hdr_b'])}, sets "
          f"{mib(s['m1_del_sets_b'])}; {s['m1_lists_n']:,} lists; sum {mib(lists)}")
    print(f"  arm C working set inside the step: {mib(s['m1_delstep_peak_b'])}")
    print(f"  insert rounds: largest round's outputs + reverse pairs {mib(s['m1_ins_round_max_b'])}, "
          f"scratch {mib(s['m1_scratch_b'])}, walk marks {mib(s['m1_walk_b'])} ({s['m1_rounds']} rounds)")
    print(f"  input sets (seen, new): {mib(sets)}")
    print(f"  frozen graphs consumed (alive at start, freed at publish): records "
          f"{mib(s['m1_frozen_rec_b'])}, aux {mib(s['m1_frozen_aux_b'])}")
    print(f"  main's records {mib(s['m1_main_rec_b'])}, in-degree {mib(s['m1_main_indeg_b'])}")
    comp = main2 + grow + lists + sets
    print(f"  phase 5 used above start {mib(used_up)}; computed alive then {mib(comp)}; other "
          f"(allocator rounding, not counted) {mib(used_up - comp)}; RSS above start {mib(rss_up)}; "
          f"RSS minus used growth {mib(rss_up - used_up)}")
