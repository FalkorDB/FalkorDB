"""R1: markdown tables from ~/r1/{main,ours}.jsonl (copied to spike/r1/out/)."""
import json, os, sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
rows = {e: [json.loads(l) for l in open(os.path.join(D, f"{e}.jsonl"))] for e in ("main", "ours")
        if os.path.exists(os.path.join(D, f"{e}.jsonl"))}


def reads(e, tag, ef, mode, clients):
    for r in rows.get(e, []):
        if (r["phase"] == "reads" and r["tag"] == tag and r["ef"] == ef and r["mode"] == mode
                and r["clients"] == clients):
            return r
    return None


print("| deleted | ef | engine | recall@10 | dist evals/query | graphs | 1 client p50 / p99 ms | 8 clients p50 / p99 ms | 8-client QPS |")
print("|---|---|---|---|---|---|---|---|---|")
for tag in ("del0", "del2", "del5"):
    for ef in (10, 40, 100):
        for e, mode, name in (("main", None, "main (HNSW)"), ("ours", 1, "ours, one hop"),
                              ("ours", 2, "ours, two hops")):
            a, b = reads(e, tag, ef, mode, 1), reads(e, tag, ef, mode, 8)
            if not a:
                continue
            print(f"| {tag[3:]}% | {ef} | {name} | {a['recall']:.4f} | {a.get('evals', '-')} | "
                  f"{a.get('graphs', '-')} | {a['p50_ms']:.2f} / {a['p99_ms']:.2f} | "
                  f"{b['p50_ms']:.2f} / {b['p99_ms']:.2f} | {b['qps']} |")

print()
print("| engine | phase | detail |")
print("|---|---|---|")
for e, rs in rows.items():
    for r in rs:
        if r["phase"] in ("load", "index", "mem", "writes", "delete"):
            d = {k: v for k, v in r.items() if k not in ("engine", "phase", "indexes")}
            print(f"| {e} | {r['phase']} | {json.dumps(d)} |")
