"""ST (#4030): the stalls in one or more arms' outputs.

  stalls.py <out dir> <arm> [<arm> ...]

For each arm: every write of 1,000 vectors whose server run, less its planned pre-commit wait, is
over 150 ms (a stall), with its phases (the wq row's ST fields), the vector-graph drops, merges,
folds, reads and PINGs that overlap it, and the sample file the watchdog took; then the arm's
summary row (printed as JSON, one per arm, prefixed "SUMMARY").
"""
import gzip, io, json, os, sys
import numpy as np

STALL_MS = 150


def load_jsonl(path):
    if os.path.exists(path + ".gz"):
        f = gzip.open(path + ".gz", "rt")
    elif os.path.exists(path):
        f = open(path)
    else:
        return []
    return [json.loads(x) for x in f if x.strip()]


def load_npy(path):
    if os.path.exists(path + ".gz"):
        return np.load(io.BytesIO(gzip.open(path + ".gz").read()))
    if os.path.exists(path):
        return np.load(path)
    return None


def pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def ms(ns):
    return round(ns / 1e6, 1)


def arm_report(out, arm):
    rows = load_jsonl(os.path.join(out, f"{arm}.folds.jsonl"))
    merges = load_jsonl(os.path.join(out, f"{arm}.merges.jsonl"))
    reads = load_npy(os.path.join(out, f"{arm}.mw.reader.npy"))
    pings = load_npy(os.path.join(out, f"{arm}.ping.npy"))
    nlat = load_npy(os.path.join(out, f"{arm}.N.npy"))
    wq = [r for r in rows if r["kind"] == "wq"]
    vw = [r for r in wq if r["key"] == "mw" and 0 < r["entries"] < 5000]
    drops = [r for r in rows if r["kind"] == "stdrop"]
    samples = [r for r in rows if r["kind"] == "stsample"]
    folds = [r for r in rows if r["kind"] == "plfold"]
    own = [r["run_ns"] - r["pre_ns"] for r in vw]
    stalls = [r for r in vw if r["run_ns"] - r["pre_ns"] > STALL_MS * 1e6]
    print(f"== {arm}: {len(vw)} writes of 1,000; run less wait p50 {pct(np.array(own)/1e6, 50)} "
          f"p99 {pct(np.array(own)/1e6, 99)} max {ms(max(own)) if own else None} ms; "
          f"stalls over {STALL_MS} ms: {len(stalls)}; stdrop rows {len(drops)}; samples {len(samples)}")
    for r in stalls:
        t0, t1 = r.get("t_start", r["t_end"] - r["run_ns"]), r["t_end"]
        ph = {k: ms(r[k]) for k in ("pre_ns", "begin_ns", "gil_ns", "hold_ns", "rebase_ns",
                                    "prepare_ns", "mvpub_ns", "mstart_ns", "commit_ns", "repl_ns",
                                    "drop_ns", "cpu_ns") if k in r}
        if r.get("fin_in"):
            ph["exec_ms"] = ms(r["fin_in"] - t0)
            ph["finish_ms"] = ms(r["fin_out"] - r["fin_in"])
            ph["after_ms"] = ms(t1 - r["fin_out"])
        cum = sum(x["entries"] for x in wq if x["key"] == "mw" and x["t_end"] <= t1)
        print(f"  stall: run {ms(r['run_ns'])} ms, t_end {t1}, cum entries {cum}, tid {r.get('tid')}, "
              f"faults {r.get('minflt')}/{r.get('majflt')}, csw {r.get('nvcsw')}/{r.get('nivcsw')}, "
              f"drops {r.get('drop_n')}")
        print(f"    phases ms: {ph}")
        for d in drops:
            if d["t_end"] - d["ns"] < t1 and d["t_end"] > t0:
                print(f"    drop: {d['role']} {d['thread']} tid {d['tid']} {d['what']} {ms(d['ns'])} ms "
                      f"(cpu {ms(d['cpu_ns'])}) slots {d['slots']} own {d['own']} "
                      f"[{ms(d['t_end'] - d['ns'] - t0)}..{ms(d['t_end'] - t0)}]")
        for m in merges:
            if m["t_start"] < t1 and m["t_end"] > t0:
                print(f"    merge: [{ms(m['t_start'] - t0)}..{ms(m['t_end'] - t0)}] total {ms(m['ns_total'])} "
                      f"search {ms(m['ns_search'])} back {ms(m['ns_back'])} walk {ms(m['ns_walk'])} "
                      f"pub_hold {ms(m.get('ns_pub_hold', 0))} main_live {m['main_live']}")
        for f in folds:
            if f["t_start"] < t1 and f["t_end"] > t0:
                print(f"    fold: [{ms(f['t_start'] - t0)}..{ms(f['t_end'] - t0)}] cpu {ms(f['ns_cpu'])} "
                      f"wall {ms(f['ns_wall'])}")
        for s in samples:
            if t0 <= s["since"] <= t1 or s["since"] == t0:
                print(f"    sample: trigger at +{ms(s['t_trigger'] - t0)} ms, sampled {s['sampled']}")
        for name, a in (("reads", reads), ("pings", pings)):
            if a is None:
                continue
            m = (a[:, 0] * 1e9 < t1) & ((a[:, 0] + a[:, 1]) * 1e9 > t0)
            sel = a[m]
            if len(sel):
                print(f"    {name} overlapping: n {len(sel)}, max {round(float(sel[:, 1].max()) * 1000, 1)} ms")
    # The arm's summary.
    lat = json.load(open(os.path.join(out, f"{arm}.mw.writes.json")))["lat"] if os.path.exists(
        os.path.join(out, f"{arm}.mw.writes.json")) else []
    small = np.array([x[1] * 1000 for x in lat if x[2] < 5000])
    srow = dict(arm=arm, writes_1000=len(vw),
                run_less_wait_ms=dict(p50=pct(np.array(own) / 1e6, 50), p99=pct(np.array(own) / 1e6, 99),
                                      p999=pct(np.array(own) / 1e6, 99.9),
                                      max=ms(max(own)) if own else None),
                stalls_150=len(stalls), stalls_300=sum(1 for x in own if x > 300e6),
                client_1000_ms=dict(p50=pct(small, 50), p99=pct(small, 99), max=pct(small, 100)),
                reads_ms=None if reads is None else dict(p50=pct(reads[:, 1] * 1000, 50),
                                                         p99=pct(reads[:, 1] * 1000, 99),
                                                         p999=pct(reads[:, 1] * 1000, 99.9),
                                                         max=pct(reads[:, 1] * 1000, 100),
                                                         over10=int((reads[:, 1] > 0.01).sum())),
                ping_ms=None if pings is None else dict(p99=pct(pings[:, 1] * 1000, 99),
                                                        max=pct(pings[:, 1] * 1000, 100)),
                n_ms=None if nlat is None else dict(p99=pct(nlat[:, 1] * 1000, 99),
                                                    max=pct(nlat[:, 1] * 1000, 100)))
    by = {}
    for d in drops:
        k = (d["role"], d["what"])
        by.setdefault(k, []).append(d)
    srow["drops"] = {f"{k[0]}/{k[1]}": dict(n=len(v), total_ms=ms(sum(x["ns"] for x in v)),
                                             max_ms=ms(max(x["ns"] for x in v)),
                                             max_slots=max(x["slots"] for x in v))
                     for k, v in sorted(by.items())}
    big_drops = sorted(drops, key=lambda d: -d["ns"])[:5]
    srow["top_drops"] = [dict(role=d["role"], what=d["what"], ms=ms(d["ns"]), cpu_ms=ms(d["cpu_ns"]),
                              slots=d["slots"], own=d["own"]) for d in big_drops]
    if merges:
        pub = np.array([(m["t_end"] - m["t_merged"]) / 1e6 for m in merges])
        srow["merge_publish_ms"] = dict(n=len(pub), p99=pct(pub, 99), max=pct(pub, 100))
    if folds:
        fp = np.array([f.get("ns_pub_hold", 0) / 1e6 for f in folds])
        srow["fold_publish_ms"] = dict(n=len(fp), p99=pct(fp, 99), max=pct(fp, 100))
    vws = [r for r in vw if "gil_ns" in r]
    if vws:
        for k in ("gil_ns", "hold_ns", "rebase_ns", "prepare_ns", "mvpub_ns", "commit_ns", "drop_ns"):
            a = np.array([r[k] / 1e6 for r in vws])
            srow[k.replace("_ns", "_ms")] = dict(p50=pct(a, 50), p99=pct(a, 99), max=pct(a, 100))
        a = np.array([(r["t_end"] - r["fin_out"]) / 1e6 for r in vws if r.get("fin_out")])
        srow["after_finish_ms"] = dict(p50=pct(a, 50), p99=pct(a, 99), max=pct(a, 100))
    srow["samples"] = len(samples)
    print("SUMMARY " + json.dumps(srow))
    return srow


if __name__ == "__main__":
    for a in sys.argv[2:]:
        arm_report(sys.argv[1], a)
