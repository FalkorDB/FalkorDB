"""ST (#4030): the table of the arms (markdown), from the outputs.

  table.py <out dir> <arm> [<arm> ...]
"""
import contextlib, io, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stalls  # noqa: E402


def main():
    out, arms = sys.argv[1], sys.argv[2:]
    S = {}
    for a in arms:
        with contextlib.redirect_stdout(io.StringIO()):
            S[a] = stalls.arm_report(out, a)
        rows = stalls.load_jsonl(os.path.join(out, f"{a}.folds.jsonl"))
        vw = [r for r in rows if r["kind"] == "wq" and r["key"] == "mw" and 0 < r["entries"] < 5000]
        off = np.array([(r["run_ns"] - r["pre_ns"] - r["cpu_ns"]) / 1e6 for r in vw])
        S[a]["off"] = dict(n10=int((off > 10).sum()), n40=int((off > 40).sum()), max=round(float(off.max()), 1),
                           sum=round(float(off.clip(0).sum())))
        S[a]["build"] = {"S1": 1, "S2": 1, "S3": 1, "A1": 1}.get(a, 2 if a in ("S4", "A2", "S5") else 3)
    def row(name, f):
        print(f"| {name} | " + " | ".join(f(S[a]) for a in arms) + " |")
    print("| | " + " | ".join(arms) + " |")
    print("|---|" + "---|" * len(arms))
    row("build", lambda s: str(s["build"]))
    row("switch", lambda s: {"S": "off", "A": "drop", "Q": "QoS"}[s["arm"][0]])
    row("writes of 1,000: run less wait, p50 / p99 / max ms", lambda s: "{p50} / {p99} / {max}".format(**s["run_less_wait_ms"]))
    row("writes over 150 ms (no wait)", lambda s: str(s["stalls_150"]))
    row("writer off its CPU in a write: >10 ms / >40 ms, longest ms", lambda s: "{n10} / {n40}, {max}".format(**s["off"]))
    row("writer off its CPU, all writes of 1,000, ms", lambda s: str(s["off"]["sum"]))
    row("writes of 1,000, client: p50 / p99 / max ms", lambda s: "{p50} / {p99} / {max}".format(**s["client_1000_ms"]))
    row("reads: p99 / p99.9 / max ms (>10 ms)", lambda s: "{p99} / {p999} / {max} ({over10})".format(**s["reads_ms"]))
    row("PING: p99 / max ms", lambda s: "{p99} / {max}".format(**s["ping_ms"]))
    row("N: p99 / max ms", lambda s: "{p99} / {max}".format(**s["n_ms"]))
    row("writer's publish under the GIL (hold): p99 / max ms", lambda s: "{p99} / {max}".format(**s["hold_ms"]))
    row("writer's rebase: p99 / max ms", lambda s: "{p99} / {max}".format(**s["rebase_ms"]))
    row("vector-graph drops on the writer, per write: p99 / max ms", lambda s: "{p99} / {max}".format(**s["drop_ms"]))
    row("largest drop: role, ms (CPU ms), slots", lambda s: "{role}, {ms} ({cpu_ms}), {slots}".format(**s["top_drops"][0]))
    row("merge publish: max ms; fold publish: max ms", lambda s: f"{s['merge_publish_ms']['max']}; {s['fold_publish_ms']['max']}")


if __name__ == "__main__":
    main()
