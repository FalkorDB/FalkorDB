"""SPIKE D7: D6's summary plus the longest window in ms (measured from `missing_ms` when the run has it,
else estimated as versions x 20 s / effective writes, marked "~"), and a compact line per run (`--short`).
SPIKE D6 (copied from D5, adds the writer guard's counters): one row per history run: wrong reads, D4 lines by kind, step/event and class, the walk's
counters and re-passes. usage: summary.py <run.json>... (each .err beside it)."""
import collections, json, re, sys


def window(d):
    best = 0
    for rs in d["missing_ranges"].values():
        rs = sorted(rs)
        s0, e0 = rs[0][0], rs[0][1]
        for a, b, _ in rs[1:]:
            if a - e0 <= 20:
                e0 = b
            else:
                best = max(best, e0 - s0 + 1); s0, e0 = a, b
        best = max(best, e0 - s0 + 1)
    return best


def window_ms(d):
    if "missing_ms" in d:
        return f"{max(d['missing_ms'].values(), default=0):.0f}"
    eff = sum(v for k, v in d["writes"].items() if not k.endswith("_noop"))
    return f"~{window(d) * d['seconds'] * 1000 / eff:.0f}" if d["missing_ranges"] else "0"


short = "--short" in sys.argv
for jf in [a for a in sys.argv[1:] if not a.startswith("--")]:
    d = json.load(open(jf))
    c = d["counters"]
    if short:
        lines = [l for l in open(jf[:-5] + ".err") if l.startswith("D4 LOST") or l.startswith("D4 FOUND")]
        lost = collections.Counter()
        found = collections.Counter()
        for l in lines:
            cls = re.search(r"class=(\w)", l); ev = re.search(r"ev=(\w+)", l)
            (lost if l.startswith("D4 LOST") else found)[f"{cls.group(1) if cls else '?'}:{ev.group(1) if ev else '?'}"] += 1
        print(f"{jf.split('/')[-1][:-5]}\tM {d['M']}\tbad {d['bad_reads']}/{d['reads_checked']}\tmissed {len(d['missing_ranges'])}"
              f"\twin {window(d)} v / {window_ms(d)} ms\tend_missing {d['final_knn_missing']}\tmerges {c['m_published']}"
              f"\tLOST {dict(lost)}\tFOUND {dict(found)}\twalk {c.get('w_unmarked')}/{c.get('w_room')}/{c.get('w_evict')}"
              f"\tguard {c.get('g_room')}/{c.get('g_nearest')}/{c.get('g_evict')}/{c.get('g_failed')}\tpass {d['pass']}")
        continue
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
    guard = {k: c.get(k) for k in ("g_room", "g_nearest", "g_evict", "g_failed")}
    walk = {k: c.get(k) for k in ("w_unmarked", "w_room", "w_evict", "w_failed", "w_dist", "w_visited")}
    print(f"{jf.split('/')[-1][:-5]}: bad {d['bad_reads']} of {d['reads_checked']}, end missing "
          f"{d['final_knn_missing']}, merges {c['m_published']} (discarded {c['m_discarded']}), rebases "
          f"{c['rebases']}, nodes missed {len(d['missing_ranges'])}, longest window (versions, gaps <= 20 merged) {window(d)}, in-degree rescues {c['m_rescued']}, guard {guard}, walk {walk}, repass {c['repass']}, "
          f"pass {d['pass']}")
    for k, v in sorted(kinds.items()):
        print(f"    {v:5d}  {k}")
