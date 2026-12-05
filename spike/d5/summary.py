"""SPIKE D5: one row per history run: wrong reads, D4 lines by kind, step/event and class, the walk's
counters and re-passes. usage: summary.py <run.json>... (each .err beside it)."""
import collections, json, re, sys

for jf in sys.argv[1:]:
    d = json.load(open(jf))
    c = d["counters"]
    lines = [l for l in open(jf[:-5] + ".err") if l.startswith("D4 ")]
    kinds = collections.Counter()
    for l in lines:
        k = l.split()[1]
        if k == "MSTEP":
            m = re.search(r"step=(\w+).*?class=(\w)", l)
            kinds[f"MSTEP {m.group(1)} {m.group(2)}"] += 1
        elif k in ("LOST", "FOUND", "GONE"):
            cls = re.search(r"class=(\w)", l)
            ev = re.search(r"ev=(\w+)", l)
            kinds[f"{k} {ev.group(1) if ev else '?'} {cls.group(1) if cls else ''}".strip()] += 1
        else:
            kinds[k] += 1
    walk = {k: c.get(k) for k in ("w_unmarked", "w_room", "w_evict", "w_failed", "w_dist", "w_visited")}
    print(f"{jf.split('/')[-1][:-5]}: bad {d['bad_reads']} of {d['reads_checked']}, end missing "
          f"{d['final_knn_missing']}, merges {c['m_published']} (discarded {c['m_discarded']}), rebases "
          f"{c['rebases']}, in-degree rescues {c['m_rescued']}, walk {walk}, repass {c['repass']}, "
          f"pass {d['pass']}")
    for k, v in sorted(kinds.items()):
        print(f"    {v:5d}  {k}")
