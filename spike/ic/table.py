"""SPIKE IC: median and range per cell of `insert_cost`'s JSON lines. Usage: table.py <out file>."""
import json
import re
import statistics
import sys

rows = []
for line in open(sys.argv[1]):
    m = re.search(r"\{.*\}", line)
    if m:
        rows.append(json.loads(m.group(0)))


def cell(vals):
    vals = sorted(vals)
    med = statistics.median(vals)
    if len(vals) == 1:
        return f"{med:.1f}"
    return f"{med:.1f} ({vals[0]:.1f}-{vals[-1]:.1f})"


print("builds:")
for r in rows:
    if r["kind"] == "build":
        print(f"  {r['size']:>7}: {r['wall_s']} s wall, {r['cpu_s']} s CPU, {r['threads']} threads, load {r['load']}")

print("\ninserts (one thread, W's insert), median (min-max) over runs:")
keys = ["cpu_us", "dist", "dist_search", "dist_prune", "dist_back", "ns_per_dist",
        "us_search", "us_prune", "us_back", "us_cow", "cow_pages", "back_prunes"]
print("| size | L_build | runs | " + " | ".join(keys) + " |")
print("|" + "---|" * (len(keys) + 3))
cells = {}
for r in rows:
    if r["kind"] == "insert":
        cells.setdefault((r["size"], r["l_build"]), []).append(r)
for (size, lb), rs in sorted(cells.items()):
    print(f"| {size} | {lb} | {len(rs)} | " + " | ".join(cell([x[k] for x in rs]) for k in keys) + " |")
    print(f"   loads: {', '.join(x['load'] for x in rs)}", file=sys.stderr)

print("\nmerges (into the largest), median (min-max) over runs:")
mk = ["cpu_us_per_vec", "wall_us_per_vec", "dist_per_vec", "ns_per_dist", "cpu_search_ms", "ns_back_ms",
      "ns_apply_ms", "ns_entry_ms", "cpu_walk_ms", "ns_blocks_ms", "ns_delete_ms", "cpu_total_ms", "ns_total_ms",
      "blocks_copied", "blocks_total", "rounds", "repruned"]
print("| threads | runs | " + " | ".join(mk) + " |")
print("|" + "---|" * (len(mk) + 2))
mc = {}
for r in rows:
    if r["kind"] == "merge":
        mc.setdefault(r["threads"], []).append(r)
for th, rs in sorted(mc.items()):
    print(f"| {th} | {len(rs)} | " + " | ".join(cell([float(x[k]) for x in rs]) for k in mk) + " |")
    print(f"   merge loads ({th}): {', '.join(x['load'] for x in rs)}", file=sys.stderr)
