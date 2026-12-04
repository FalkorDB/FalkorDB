"""W3b tables from spike/w3b/out/*.jsonl (spike, never merged)."""
import json, os

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def rows(name):
    p = os.path.join(O, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def lat(r):
    return f"{r['w_p50_ms']:.2f}/{r['w_p99_ms']:.2f}" if r.get("w_p99_ms") is not None else f"{r['w_p50_ms']:.2f}/{r['w_max_ms']:.2f}m"


cells = {k: {(r["start"], r["per"], r["readers"]): r for r in rows(f"{k}.cells.jsonl")} for k in ("slot", "a", "b")}
print("| start | vecs/q | readers | slot p50/p99 | id (a) | id (b) | apply us/vec slot / a / b | KiB copied per write slot / a / b |")
print("|---|---|---|---|---|---|---|---|")
for key in sorted(cells["slot"]):
    out = []
    for k in ("slot", "a", "b"):
        r = cells[k].get(key)
        out.append(r)
    if any(r is None for r in out):
        continue
    def ap(r):
        v = r["vstats"]
        return v["ns_apply"] / max(v["inserts"], 1) / 1e3
    def cow(r):
        v = r["vstats"]
        return (v["cow_bytes"] + v["w_clone_bytes"]) / max(v["publishes"], 1) / 1024
    print(f"| {key[0]} | {key[1]} | {key[2]} | {lat(out[0])} | {lat(out[1])} | {lat(out[2])} | "
          f"{ap(out[0]):.0f} / {ap(out[1]):.0f} / {ap(out[2]):.0f} | {cow(out[0]):.0f} / {cow(out[1]):.0f} / {cow(out[2]):.0f} |")

print()
print("split per inserted vector (us), 100/q no readers: search / prune / back; id-keyed blocks copied per write")
for key in sorted(cells["slot"]):
    if key[1] != 100 or key[2] != 0:
        continue
    s = []
    for k in ("slot", "a", "b"):
        r = cells[k].get(key)
        if not r:
            continue
        v = r["vstats"]
        n = max(v["inserts"], 1)
        extra = ""
        if "cow_blocks" in v:
            extra = f", blocks {v['cow_blocks'] / max(v['publishes'], 1):.0f}/write ({v['cow_block_bytes'] / max(v['publishes'], 1) / 1024:.0f} KiB), dir {v['cow_dir_bytes'] / max(v['publishes'], 1) / 1024:.1f} KiB"
        s.append(f"{k}: {v['ns_search'] / n / 1e3:.0f}/{v['ns_prune'] / n / 1e3:.1f}/{v['ns_back_edges'] / n / 1e3:.1f}{extra}")
    print(key[0], "; ".join(s))

print()
print("| mode | dels/write | writes | in frozen | write p50/p99 ms | remove us/write | probes/write | bitmap writes/write | dead-bitmap bytes cloned/write | frozen struct+list bytes/write | apply us/write |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k in ("a", "b"):
    for r in rows(f"{k}.del.jsonl"):
        p = r["per_write"]
        print(f"| ({k}) | {r['per']} | {r['nq']} | {r['in_frozen']}/{r['deletes']} | {lat(r)} | {p['ns_remove'] / 1e3:.1f} | {p['del_probes']:.0f} | {p['del_bm_writes']:.0f} | {p['dead_clone_bytes']:.0f} | {p['frozen_cow_bytes']:.0f} | {p['ns_apply'] / 1e3:.1f} |")
print()
print("| mode | after | k (=L) | p50/p99 ms | dist evals/q | extra lookups/q | graphs/q | dups |")
print("|---|---|---|---|---|---|---|---|")
for k in ("a", "b"):
    for r in rows(f"{k}.del.jsonl"):
        for tag, rr in (("0 deletes", r["reads_before"]), (f"{r['deletes']} deletes", r["reads_after"])):
            if tag == "0 deletes" and r["per"] != 1:
                continue
            for x in rr:
                print(f"| ({k}) | {tag} | {x['k']} | {x['p50_ms']:.2f}/{x['p99_ms']:.2f} | {x['evals_q']:.0f} | {x['lookups_q']:.0f} | {x['graphs_q']} | {x['dups']} |")
