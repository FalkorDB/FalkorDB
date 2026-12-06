"""VA: tables from out/va.jsonl (timed 'lat' rows of the rounds; 'warm' passes and 'prof_*' rows excluded).
Per build and ef: median [min-max] over rounds of p50, p99, server CPU per query. Then each of ours
interpolated (linearly in recall, between its two neighbouring ef points) to today's recall at ef 40, per
round, against today's ef 40 in the same round. Then memory and the SET / read checks.
usage: table.py [jsonl] [tag prefix of the rounds to use, default r]"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "va.jsonl")
pref = sys.argv[2] if len(sys.argv) > 2 else "r"
rows = [json.loads(l) for l in open(path)]
lat = [r for r in rows if r.get("what") == "lat" and r.get("tag", "").startswith(pref)
       and r.get("tag", "")[len(pref):].isdigit() and r.get("vflat", [0])[0] == 0]
ORDER = ["today", "before", "change1", "change12"]
LABEL = {"today": "today's", "before": "before", "change1": "change 1", "change12": "change 1+2"}


def fmt(xs, nd=3):
    return f"{np.median(xs):.{nd}f} [{min(xs):.{nd}f}-{max(xs):.{nd}f}]"


cells = {}
for r in lat:
    cells.setdefault((r["srv"], r["ef"]), []).append(r)
print(f"rounds per cell: {sorted({(k, len(v)) for k, v in cells.items()})}")
if lat:
    print(f"load average at timed cells: {min(r['load'] for r in lat):.1f}-{max(r['load'] for r in lat):.1f}")
print()
print("| build | ef | recall@10 | dist/query | graphs/query | p50 ms | p99 ms | server CPU us/query |")
print("|---|---|---|---|---|---|---|---|")
for (srv, ef), rs in sorted(cells.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1])):
    recs = sorted({r["recall"] for r in rs})
    print(f"| {LABEL[srv]} | {ef} | {'/'.join(f'{x:.4f}' for x in recs)} | {rs[0].get('evals', 'n/a')} | "
          f"{rs[0].get('graphs', 'n/a')} | {fmt([r['p50_ms'] for r in rs])} | {fmt([r['p99_ms'] for r in rs])} | "
          f"{fmt([r['server_cpu_us'] for r in rs], 1)} |")

by = {}
for r in lat:
    by.setdefault(r["tag"], {})[(r["srv"], r["ef"])] = r
print("\nEqual recall: each of ours interpolated per round to today's ef 40 recall (between its ef 30 and 40, or 20 and 30)")
res = {}
for tag in sorted(by, key=lambda x: int(x[len(pref):])):
    d = by[tag]
    if ("today", 40) not in d:
        continue
    tt = d[("today", 40)]
    for srv in ORDER[1:]:
        pts = sorted([(d[(srv, e)]["recall"], d[(srv, e)]) for e in (20, 30, 40) if (srv, e) in d], key=lambda x: x[0])
        for (r0, a), (r1, b) in zip(pts, pts[1:]):
            if r0 <= tt["recall"] <= r1:
                f = (tt["recall"] - r0) / (r1 - r0)
                v = {k: a[k] + f * (b[k] - a[k]) for k in ("p50_ms", "p99_ms", "server_cpu_us", "evals")}
                v["ef"] = a["ef"] + f * (b["ef"] - a["ef"])
                res.setdefault(srv, []).append((tag, v, tt))
                break
print("| build | at recall | ef (interp.) | dist/query | p50 ms | p50 / today's | p99 ms | server CPU us/query | CPU / today's |")
print("|---|---|---|---|---|---|---|---|---|")
tod = [tt for _, _, tt in res.get("before", res.get("change1", []))]
if tod:
    print(f"| today's ef 40 | {np.median([t['recall'] for t in tod]):.4f} | 40 | n/a | {fmt([t['p50_ms'] for t in tod])} | 1 | "
          f"{fmt([t['p99_ms'] for t in tod])} | {fmt([t['server_cpu_us'] for t in tod], 1)} | 1 |")
for srv in ORDER[1:]:
    if srv not in res:
        continue
    vs = res[srv]
    print(f"| {LABEL[srv]} | {np.median([t['recall'] for _, _, t in vs]):.4f} | {np.median([v['ef'] for _, v, _ in vs]):.1f} | "
          f"{np.median([v['evals'] for _, v, _ in vs]):.0f} | {fmt([v['p50_ms'] for _, v, _ in vs])} | "
          f"{fmt([v['p50_ms'] / t['p50_ms'] for _, v, t in vs])} | {fmt([v['p99_ms'] for _, v, _ in vs])} | "
          f"{fmt([v['server_cpu_us'] for _, v, _ in vs], 1)} | {fmt([v['server_cpu_us'] / t['server_cpu_us'] for _, v, t in vs])} |")

print("\nMemory (bytes; per vector = difference / nodes)")
mem = [r for r in rows if r.get("what") == "mem"]
last = {}
for r in mem:
    last[(r["srv"], r["tag"])] = r
print("| build | stage | nodes | used_memory | allocator_allocated | RSS (VmRSS) |")
print("|---|---|---|---|---|---|")
for (srv, tag), r in sorted(last.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1])):
    print(f"| {LABEL[srv]} | {tag} | {r['nodes']} | {r['used_memory']:,} | {r.get('allocator_allocated') or 0:,} | {r.get('VmRSS', 0):,} |")
for tag in ("loaded", "indexed"):
    for a, b in (("before", "change1"), ("change1", "change12"), ("before", "change12")):
        if (a, tag) in last and (b, tag) in last:
            ra, rb = last[(a, tag)], last[(b, tag)]
            n = ra["nodes"]
            print(f"{tag}: {LABEL[b]} - {LABEL[a]}: used_memory {(rb['used_memory'] - ra['used_memory']) / n:+.1f} B/node, "
                  f"allocated {((rb.get('allocator_allocated') or 0) - (ra.get('allocator_allocated') or 0)) / n:+.1f} B/node, "
                  f"RSS {(rb.get('VmRSS', 0) - ra.get('VmRSS', 0)) / n:+.1f} B/node")
for srv in ORDER:
    if (srv, "empty") in last and (srv, "loaded") in last:
        e, l = last[(srv, "empty")], last[(srv, "loaded")]
        print(f"{LABEL[srv]}: loaded - empty used_memory {(l['used_memory'] - e['used_memory']) / l['nodes']:.1f} B/node")

sg = [r for r in rows if r.get("what") == "setget"]
if sg:
    print("\nSingle-node SET of an int property / read by id (10,000 each, one client)")
    print("| build | SET p50 ms | SET p99 ms | SET server CPU us | read p50 ms | read p99 ms | read server CPU us |")
    print("|---|---|---|---|---|---|---|")
    for r in sg:
        s, g = r["set"], r["get"]
        print(f"| {LABEL[r['srv']]} ({r['tag']}) | {s['p50_ms']:.4f} | {s['p99_ms']:.4f} | {s['server_cpu_us']:.1f} | "
              f"{g['p50_ms']:.4f} | {g['p99_ms']:.4f} | {g['server_cpu_us']:.1f} |")
