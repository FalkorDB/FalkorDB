"""R768: the table from rows.jsonl.  table.py <rows.jsonl>"""
import json, os, sys
import numpy as np

rows = [json.loads(x) for x in open(sys.argv[1])]
ARMS = [a for a in ("OB", "RB", "OL", "RL", "OB32", "RB32", "OL32", "RL32")
        if any(r["arm"] == a for r in rows)]
NAME = {"OB": "ours, built", "RB": "rel, built", "OL": "ours, loaded", "RL": "rel, loaded"}
NAME.update({a + "32": NAME[a] + ", M 32" for a in ("OB", "RB", "OL", "RL")})


def get(arm, phase, **kw):
    for r in rows:
        if r["arm"] == arm and r["phase"] == phase and all(r.get(k) == v for k, v in kw.items()):
            return r
    return {}


def fmt(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


lines = ["| | " + " | ".join(f"{a}: {NAME[a]}" for a in ARMS) + " |",
         "|---|" + "---|" * len(ARMS)]


def row(label, f):
    lines.append(f"| {label} | " + " | ".join(f(a) for a in ARMS) + " |")


row("server", lambda a: (lambda st: f"ours, mode 5, {st.get('env', {}).get('FALKORDB_VECTOR_MERGE_THREADS')} merge threads"
    if st.get("kind") == "ours" else f"v6.2.1, INDEX_WORKER_THREADS {st.get('workers', ['', '?'])[1]}")(get(a, "start")))
row("writes: count, s (vectors/s)", lambda a: (lambda w: f"{w.get('writes')}, {fmt(w.get('secs'))} "
    f"({fmt(round(w['vectors'] / w['secs']) if w.get('secs') else None)})")(get(a, "writes")))
row("write latency p50 / p99 / max, ms", lambda a: (lambda w: f"{fmt(w.get('p50_ms'))} / {fmt(w.get('p99_ms'))} / "
    f"{fmt(w.get('max_ms'))}")(get(a, "writes")))


def ready(a):
    b, s = get(a, "build"), get(a, "settle")
    if b:
        x = f"CREATE → answers {fmt(b.get('available_s'))} s"
        if "one_graph_s" in b:
            x += f"; one graph {fmt(b.get('one_graph_s'))} s"
        if "idle_s" in b:
            x += f"; idle {fmt(b.get('idle_s'))} s"
        return x
    if s:
        x = f"last write → answers {fmt(s.get('available_after_last_s'))} s"
        if "one_graph_s" in s:
            x += f"; one graph {fmt(s.get('one_graph_s'))} s"
        if "idle_s" in s:
            x += f"; idle {fmt(s.get('idle_s'))} s"
        return x
    return "–"


row("index ready", ready)
row("build time (built: CREATE → ready) or load time (loaded: first write → ready), s", lambda a: fmt((get(a, "build") or {}).get("done_s")) if get(a, "build")
    else fmt((get(a, "settle").get("load_secs") or 0) + (get(a, "settle").get("done_s") or 0)))
row("count(n) after (id(n) ≠ n.i)", lambda a: f"{fmt(get(a, 'count').get('count'))} ({fmt(get(a, 'count').get('id_ne_i'))})")
for ef in (10, 40, 100):
    row(f"recall@10, ef {ef}", lambda a, ef=ef: fmt(get(a, "recall", ef=ef).get("recall"), 4))
for ef in (10, 40, 100):
    row(f"idle KNN p50 / p99 ms, ef {ef}", lambda a, ef=ef: (lambda r: f"{fmt(r.get('p50_ms'), 2)} / "
        f"{fmt(r.get('p99_ms'), 2)}")(get(a, "recall", ef=ef)))
DIR = os.path.dirname(os.path.abspath(sys.argv[1]))


def warm(a, ef):
    """p50 / p99 of passes 2 and 3 only (the first pass is the cold one), from <arm>.lat_ef<ef>.npy."""
    path = os.path.join(DIR, f"{a}.lat_ef{ef}.npy")
    if not os.path.exists(path):
        return "–"
    L = np.load(path)[1000:]
    return f"{np.percentile(L, 50):.2f} / {np.percentile(L, 99):.2f}"


for ef in (10, 40, 100):
    row(f"idle KNN p50 / p99 ms, ef {ef}, passes 2-3 only", lambda a, ef=ef: warm(a, ef))
row("3 passes identical (ef 10 / 40 / 100)", lambda a: " / ".join(
    str(get(a, "recall", ef=ef).get("passes_identical")) for ef in (10, 40, 100)))
row("RSS peak, MiB", lambda a: fmt(get(a, "stop").get("rss_max_mib"), 0))
row("score against numpy's euclidean distance, max relative error (pairs)", lambda a: (lambda k: f"top1 {k.get('top1', {}).get('sqrt_max_rel', 0):.1e} "
    f"({k.get('top1', {}).get('pairs')}); top10 {k.get('top10', {}).get('sqrt_max_rel', 0):.1e} ({k.get('top10', {}).get('pairs')})")(get(a, "kernel")))
print("\n".join(lines))
print()
for o, r in (("OB", "RB"), ("OL", "RL"), ("OB32", "RB32"), ("OL32", "RL32")):
    if o in ARMS and r in ARMS:
        for ef in (10, 40, 100):
            x, y = get(o, "recall", ef=ef).get("recall"), get(r, "recall", ef=ef).get("recall")
            if x is not None and y is not None:
                print(f"{o} vs {r} ef {ef}: ours {x:.4f} rel {y:.4f} diff {x - y:+.4f}")
