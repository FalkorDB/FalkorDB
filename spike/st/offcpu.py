"""ST (#4030): every write of 1,000 vectors whose writer was off its CPU over 10 ms, in every arm,
with the machine's `top` for that second (processes running system-wide, idle %, the busiest other
processes), and the bursts of over 10 running processes in `top.log`.

  offcpu.py <out dir> <arm> [<arm> ...]
"""
import gzip, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stalls  # noqa: E402


def load_top(out):
    p = os.path.join(out, "top.log")
    f = gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p)
    top, cur, run = {}, None, None
    for line in f:
        m = re.match(r"^Processes: (\d+) total, (\d+) running", line)
        if m:
            run = int(m.group(2))
            continue
        m = re.match(r"^2026/12/12 (\d\d:\d\d:\d\d)", line)
        if m:
            cur = m.group(1)
            top[cur] = {"running": run, "others": []}
            continue
        m = re.match(r"^CPU usage: .* ([\d.]+)% idle", line)
        if m and cur:
            top[cur]["idle"] = float(m.group(1))
            continue
        m = re.match(r"^\d+\s+(\S.{0,15}?)\s+([\d.]+)\s", line)
        if m and cur and "redis" not in m.group(1) and float(m.group(2)) >= 5:
            top[cur]["others"].append((m.group(1).strip(), float(m.group(2))))
    return top


def main():
    out, arms = sys.argv[1], sys.argv[2:]
    top = load_top(out)
    runs = sorted(v["running"] for v in top.values() if v.get("running") is not None)
    print(f"top: {len(top)} seconds; running median {runs[len(runs) // 2]}, p95 {runs[int(len(runs) * .95)]}, "
          f"max {runs[-1]}; bursts over 10: {[(k, v['running']) for k, v in sorted(top.items()) if (v.get('running') or 0) > 10]}")
    for a in arms:
        rows = stalls.load_jsonl(os.path.join(out, f"{a}.folds.jsonl"))
        vw = [r for r in rows if r["kind"] == "wq" and r["key"] == "mw" and 0 < r["entries"] < 5000]
        ev = [r for r in vw if r["run_ns"] - r["pre_ns"] - r["cpu_ns"] > 10e6]
        print(f"{a}: {len(ev)} writes off their CPU over 10 ms")
        for r in ev:
            t = r["t_start"] / 1e9
            k = time.strftime("%H:%M:%S", time.localtime(t))
            tp = top.get(k)
            print(f"  {k}.{int(t % 1 * 1000):03d} off {round((r['run_ns'] - r['pre_ns'] - r['cpu_ns']) / 1e6, 1)} ms "
                  f"of {round((r['run_ns'] - r['pre_ns']) / 1e6, 1)}; top: "
                  + ("none" if tp is None else f"running {tp['running']}, idle {tp.get('idle')}%, {tp['others'][:4]}"))


if __name__ == "__main__":
    main()
