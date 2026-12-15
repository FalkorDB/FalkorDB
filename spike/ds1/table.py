"""DS1 tables from out/rows.jsonl: per arm, the deletes merge's peak over its start (live bytes and
RSS), the split (as M1's table.py: counters at phase 5 plus the largest insert round), the delete
step's time and the main' fingerprints. MiB = 2^20 bytes."""
import json, os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
M = 2 ** 20


def mib(x):
    return "n/a" if x is None else f"{x / M:,.1f}"


rows = [json.loads(l) for l in open(os.path.join(OUT, "rows.jsonl"))]
merges = {r["tag"]: r for r in rows if r["phase"] == "merge"}
order = [f"m1M_{a}" for a in ["A1", "K20k1", "K5k1", "A4", "K20k4"]] + [f"r2_{a}" for a in ["A1", "K20k1"]]
print("| arm | chunk | threads | peak live over start | peak RSS over start | main' | delete step held at phase 5 "
      "(lists / guard ids / headers / sets) | per-chunk transient (lists / guard ids (by length) / headers) | "
      "largest insert round | other | delete step wall s (net of pause) | CPU s | guard pass s | "
      "load avg at merge start / end | main' fp after delete step | main' fp end | main fp (ins cell end) |")
print("|" + "---|" * 17)
for a in order:
    r = merges.get(f"{a}_del")
    ri = merges.get(f"{a}_ins")
    if not r:
        continue
    s, b = r["stats"], r["before"]
    ph = {p["phase"]: p for p in r["phases"]}
    p5 = ph.get(5, {})
    chunk = s.get("ds1_chunk", 0)
    main2 = p5.get("b_copied", 0) + p5.get("b_indeg", 0) + p5.get("b_new", 0)
    if chunk:
        held = s["m1_del_sets_b"]
        held_s = f"0 / 0 / 0 / {mib(s['m1_del_sets_b'])}"
        trans = (f"{mib(s['m1_lists_new_b'])} / {mib(s['m1_lists_ids_b'])} ({mib(s['m1_lists_ids_len_b'])}) / "
                 f"{mib(s['m1_lists_hdr_b'])}")
    else:
        held = s["m1_lists_new_b"] + s["m1_lists_ids_b"] + s["m1_lists_hdr_b"] + s["m1_del_sets_b"]
        held_s = (f"{mib(s['m1_lists_new_b'])} / {mib(s['m1_lists_ids_b'])} ({mib(s['m1_lists_ids_len_b'])} by length) / "
                  f"{mib(s['m1_lists_hdr_b'])} / {mib(s['m1_del_sets_b'])}")
        trans = "-"
    ins = s["m1_ins_round_max_b"]
    pk = r["peak_used"] - b["used"]
    other = pk - (main2 + held + ins + s["m1_input_sets_b"])
    ls, le = r.get("load_start"), r.get("load_end")
    fp_main = ri["stats"].get("ds1_fp_end") if ri else None
    a = a.replace("m1M_", "")
    print(f"| {a} | {chunk:,} | {r['phases'] and ''}{'4' if a.endswith('4') else '1'} | +{mib(pk)} | +{mib(r['peak_rss'] - b['rss'])} | "
          f"{mib(main2)} | {mib(held)} ({held_s}) | {trans} | {mib(ins)} | {mib(other)} | "
          f"{s['ds1_ns_delete_net'] / 1e9:.2f} | {s['ds1_cpu_delete'] / 1e9:.2f} | {s['ds1_ns_guard'] / 1e9:.2f} | "
          f"{ls and round(ls[0], 1)} / {le and round(le[0], 1)} | {s['ds1_fp_delete']:x} | {s['ds1_fp_end']:x} | "
          f"{fp_main and format(fp_main, 'x')} |")
print()
for a in order:
    r = merges.get(f"{a}_del")
    if not r:
        continue
    s, b = r["stats"], r["before"]
    print(f"## {a}: deleted {s['m_deleted']:,}, inserted {s['m_inserted']:,}, affected {s['m1_lists_n']:,}, "
          f"no_room {s['m_no_room']}, stranded {s['m_stranded']}, rescued {s['m_rescued']}, lost {s['m_lost']}, "
          f"blocks copied {s['m_blocks_copied']:,}, merge wall {r['merge_wall_s']} s (pauses included); "
          f"peak live at {r['peak_used_t']} s, RSS at {r['peak_rss_t']} s; start used {mib(b['used'])}, RSS {mib(b['rss'])}")
    print("| phase | t s | live over start | RSS over start | main' blocks shared / copied / new |")
    print("|---|---|---|---|---|")
    for p in r["phases"]:
        u = None if p["used"] is None else p["used"] - b["used"]
        rs = None if p["rss"] is None else p["rss"] - b["rss"]
        print(f"| {p['phase']} {p['name']} | {p['t']} | {mib(u)} | {mib(rs)} | {p['blocks_shared']:,} / "
              f"{p['blocks_copied']:,} / {p['blocks_new']:,} |")
    print()
