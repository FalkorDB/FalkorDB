"""ST (#4030): the thread-state probe around each long write.

  states.py <out dir> <arm> [min run ms, default 70]

For every write of 1,000 vectors whose run less its planned wait is over the minimum, the `ststate`
rows taken during it (every 5 ms once it has run 50 ms): per snapshot, the writer thread's Mach run
state (1 running or runnable, 3 waiting, 4 uninterruptible) and CPU since the previous snapshot,
the number of the process's threads in each state, and the CPU the whole process got between two
snapshots against the wall time between them.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stalls  # noqa: E402


def main():
    out, arm = sys.argv[1], sys.argv[2]
    lo = float(sys.argv[3]) if len(sys.argv) > 3 else 70
    rows = stalls.load_jsonl(os.path.join(out, f"{arm}.folds.jsonl"))
    states = {}
    for r in rows:
        if r["kind"] == "ststate":
            states.setdefault(r["since"], []).append(r)
    vw = [r for r in rows if r["kind"] == "wq" and r["key"] == "mw" and 0 < r["entries"] < 5000]
    longw = [r for r in vw if (r["run_ns"] - r["pre_ns"]) / 1e6 > lo]
    print(f"== {arm}: {len(longw)} writes of 1,000 over {lo} ms; ststate rows {sum(len(v) for v in states.values())}")
    for w in longw:
        # The probe keys on the run's start as the watchdog saw it: the write's t_start, or the
        # moment its pre-commit wait ended.
        snaps = [s for k, v in states.items() if w["t_start"] <= k <= w["t_end"] for s in v]
        snaps.sort(key=lambda s: s["t"])
        print(f"  write: run {round(w['run_ns'] / 1e6, 1)} ms, pre {round(w['pre_ns'] / 1e6, 1)}, cpu "
              f"{round(w['cpu_ns'] / 1e6, 1)}, exec {round((w['fin_in'] - w['t_start']) / 1e6, 1)}, "
              f"gil {round(w['gil_ns'] / 1e6, 1)}, hold {round(w['hold_ns'] / 1e6, 1)}, tid {w['tid']}, "
              f"snapshots {len(snaps)}")
        prev = None
        for s in snaps:
            th = {t: (st, us) for t, st, us in s["th"]}
            n = {1: 0, 3: 0, 4: 0, 2: 0}
            for st, _ in th.values():
                n[st] = n.get(st, 0) + 1
            line = (f"    +{round((s['t'] - w['t_start']) / 1e6, 1):7} ms  writer state "
                    f"{th.get(w['tid'], ('-',))[0]}  threads running/runnable {n[1]} waiting {n[3]} "
                    f"uninterruptible {n[4]}")
            if prev is not None:
                pth = {t: us for t, _, us in prev["th"]}
                dt = (s["t"] - prev["t"]) / 1e3
                proc = sum(us - pth.get(t, us) for t, _, us in s["th"])
                wcpu = th.get(w["tid"], (0, 0))[1] - pth.get(w["tid"], 0)
                busy = sorted(((us - pth.get(t, us), t) for t, _, us in s["th"]), reverse=True)[:3]
                line += (f"  | wall {dt:.0f} us: process CPU {proc} us, writer CPU {wcpu} us, "
                         f"top {[(t, d) for d, t in busy]}")
            print(line)
            prev = s


if __name__ == "__main__":
    main()
