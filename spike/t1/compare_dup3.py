"""Compare one_cycle.jsonl (DUP 0) with one_cycle_dup3.jsonl (DUP 3), cell by cell."""
import json
from pathlib import Path

here = Path(__file__).parent
def load(name):
    out = {}
    for l in (here / name).read_text().splitlines():
        if l.startswith("{"):
            r = json.loads(l)
            out[(r["what"], r.get("arm", ""), r.get("pct", 0))] = r
    return out
a, b = load("one_cycle.jsonl"), load("one_cycle_dup3.jsonl")
print("| cell | DUP 0: dist, mean deg, unr, recall ef10/50/100 | DUP 3 |")
print("|---|---|---|")
for k in a:
    if k not in b:
        continue
    def f(r):
        return f"{r.get('dist_delete', '-')}, {r['mean_deg']:.2f}, {r['unreachable']}, " + "/".join(f"{x:.4f}" for x in r.get("recall", []))
    print(f"| {k[0]} {k[1]} {k[2]}% | {f(a[k])} | {f(b[k])} |")
