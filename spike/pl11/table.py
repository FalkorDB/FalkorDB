"""PL11 (#4030): option (b), the master ships its built graphs and the replica installs them; master
and replica under C plus the inline rule, from spike/pl11/out. PL10's table plus the PL11 rows: the
effect's bytes, the master's encode, the replica's decode, check and install, the fallbacks, and
the section hashes on both sides.

  table.py <out dir> [arms...]

Per arm, a column for the master and one for the replica: the main thread (PING, and on the replica
each effects apply from its VFOLDLOG `effect` row), the backlog (1 s samples of fc_unfolded_vecs
against the cap, max(10% of main, 65,536)), the reads (the reader's samples, graphs per read from
the pl_qg histogram in the 1 s samples), the lag (master_repl_offset - slave0's acknowledged
offset in the master's samples; vector entries applied, master's mw_apply_entries against the
replica's at the same second), the wait decisions by reason, correctness after the drain and RSS.
"""
import bisect, gzip, json, os, sys
import numpy as np


def op(path, mode="rt"):
    return open(path, mode) if os.path.exists(path) else gzip.open(path + ".gz", mode)


def exists(path):
    return os.path.exists(path) or os.path.exists(path + ".gz")


OUT = sys.argv[1]
rows = [json.loads(x) for x in open(os.path.join(OUT, "rows.jsonl"))]
ARMS = sys.argv[2:] or ["R2", "B"]
ARMS = [a for a in ARMS if any(r["arm"] == a and r["phase"] == "drain" for r in rows)]
ROLES = ("master", "replica")


def get(arm, phase, **kw):
    return [r for r in rows if r["arm"] == arm and r["phase"] == phase and all(r.get(k) == v for k, v in kw.items())]


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def lat(a, f=2):
    a = np.asarray(a)
    return (f"{pct(a, 50):,.{f}f} / {pct(a, 99):,.{f}f} / {pct(a, 99.9):,.{f}f} / {a.max():,.{f}f}"
            if len(a) else "–")


def lat_pm(a, f=1):
    a = np.asarray(a)
    return f"{pct(a, 50):,.{f}f} / {pct(a, 99):,.{f}f} / {a.max():,.{f}f}" if len(a) else "–"


def hist_pct(h, p):
    tot = sum(h)
    if tot == 0:
        return float("nan")
    need, acc = tot * p / 100.0, 0
    for i, c in enumerate(h):
        acc += c
        if acc >= need:
            return i
    return len(h) - 1


def qg(s):
    return [s.get(f"pl_qg_{i}") or 0 for i in range(33)]


def hdesc(h):
    tot = sum(h)
    if not tot:
        return "–"
    mean = sum(i * c for i, c in enumerate(h)) / tot
    mx = max(i for i, c in enumerate(h) if c)
    return f"{mean:.2f}; p99 {hist_pct(h, 99)}, max {mx}{'+' if mx == 32 else ''}"


def hwin(S, ta, tb):
    """The pl_qg histogram between the samples answered nearest ta and tb."""
    a = [s for s in S if s["t_ans"] <= ta]
    b = [s for s in S if s["t_ans"] <= tb]
    if not a or not b:
        return []
    return [x - y for x, y in zip(qg(b[-1]), qg(a[-1]))]


def folds(arm, role):
    p = os.path.join(OUT, f"{arm}.{role}.folds.jsonl")
    if not exists(p):
        return []
    return [json.loads(x) for x in op(p) if x.startswith("{")]


col = {}
for a in ARMS:
    dr = get(a, "drain")[0]
    t0, t_last, t_end = dr["t0"], dr["t_last"], dr["t_end"]
    W = json.load(op(os.path.join(OUT, f"{a}.mw.writes.json")))
    wl = np.array([x[1] for x in W["lat"]]) * 1000
    wa = [x[0] for x in W["lat"]]
    big = [i for i, x in enumerate(W["lat"]) if x[2] >= 100_000]
    big_end = [wa[i] + W["lat"][i][1] for i in big]
    rss = json.load(op(os.path.join(OUT, f"{a}.rss.json")))
    stop = get(a, "stop")[0]
    SS = {r: json.load(op(os.path.join(OUT, f"{a}.{r}.samples.json"))) for r in ROLES}
    FL = {r: folds(a, r) for r in ROLES}
    eff = sorted([x for x in FL["replica"] if x.get("kind") == "effect"], key=lambda x: x["t_start"])
    # The replica's applies of the two big writes: the effects with 100,000 entries.
    beff = [x for x in eff if x["entries"] >= 100_000]
    beff_end = [(x["t_start"] + x["ns"]) / 1e9 for x in beff]
    native = any(r.get("main_live") for r in get(a, "count"))
    if not beff:
        # Today's engine (T): no FALKORDB_VECTOR_FOLD, so no effect rows. The replica's apply of each
        # big write: the longest replica PING sent from the master's big write's start to 60 s
        # after its end; it ends when that PING's reply comes.
        pgr = np.load(op(os.path.join(OUT, f"{a}.replica.ping.npy"), "rb"))
        for i, e in zip(big, big_end):
            w = pgr[(pgr[:, 0] >= wa[i]) & (pgr[:, 0] < e + 60)]
            k = int(np.argmax(w[:, 1]))
            beff.append({"t_start": int(w[k, 0] * 1e9), "ns": int(w[k, 1] * 1e9), "ping_only": True})
        beff_end = [(x["t_start"] + x["ns"]) / 1e9 for x in beff]
    for role in ROLES:
        c = {}
        S = SS[role]
        # Its own commits of the big writes: the master's write end, the replica's apply end.
        commits = big_end if role == "master" else beff_end
        # Main thread.
        pg = np.load(op(os.path.join(OUT, f"{a}.{role}.ping.npy"), "rb"))
        pin = pg[(pg[:, 0] >= t0) & (pg[:, 0] < t_end)]
        pm = pin[:, 1] * 1000
        c["ping"] = lat_pm(pm, 2) + f" ({len(pm):,})"
        c["ping_over"] = f"{int((pm > 10).sum())} / {int((pm > 100).sum())} / {int((pm > 1000).sum())}"
        if role == "replica" and eff:
            ein = [x for x in eff if t0 <= x["t_start"] / 1e9 < t_end + 120]
            small = [x for x in ein if 0 < x["entries"] < 100_000]
            c["fx_small"] = lat_pm([x["ns"] / 1e6 for x in small], 1) + f" ({len(small):,} applies with vectors)"
            c["fx_small_us"] = f"{np.mean([x['apply_ns'] / x['entries'] / 1e3 for x in small]):.1f}" if small else "–"
            nov = [x for x in ein if x["entries"] == 0]
            c["fx_novec"] = lat_pm([x["ns"] / 1e6 for x in nov], 2) + f" ({len(nov):,})"
            busy = sum(x["ns"] for x in ein) / 1e9
            c["fx_busy"] = f"{busy:,.1f} s of {t_end - t0:,.1f} s ({100 * busy / (t_end - t0):.0f}%)"
            c["fx_lock"] = f"max {max(x['lock_ns'] for x in ein) / 1e6:.1f} ms, total {sum(x['lock_ns'] for x in ein) / 1e9:.2f} s"
            for j, x in enumerate(beff):
                c[f"blk{j}"] = (f"{x['ns'] / 1e9:.2f} s (lock {x['lock_ns'] / 1e6:.1f} ms, apply {x['apply_ns'] / 1e9:.2f} s, "
                                f"commit {x['commit_ns'] / 1e6:.0f} ms); {x['entries']:,} entries, {x['apply_ns'] / x['entries'] / 1e3:.0f} µs each; "
                                f"{x['bytes'] / 2**20:.1f} MiB payload")
                s0 = x["t_start"] / 1e9
                pb = pg[(pg[:, 0] >= s0 - 0.2) & (pg[:, 0] < s0 + x["ns"] / 1e9)]
                c[f"blkping{j}"] = f"{pb[:, 1].max() * 1000:,.0f} ms (PINGs sent during it: {len(pb)})" if len(pb) else "–"
        if role == "replica" and not eff:
            fin = [s for s in S if t0 <= s["t"] <= t_end + 120]
            if fin:
                n_fx = fin[-1]["fx_applies"] - fin[0]["fx_applies"]
                busy = (fin[-1]["fx_ns"] - fin[0]["fx_ns"]) / 1e9
                c["fx_busy"] = f"{busy:,.1f} s of {t_end - t0:,.1f} s ({100 * busy / (t_end - t0):.0f}%), {n_fx:,} applies (fx_ counters)"
                c["fx_max"] = f"{fin[-1]['fx_ns_max'] / 1e9:.2f} s"
            for j, x in enumerate(beff):
                c[f"blk{j}"] = f"{x['ns'] / 1e9:.2f} s, the longest PING from the master's big write to 60 s after it (no effect rows in T)"
                c[f"blkping{j}"] = f"{x['ns'] / 1e6:,.0f} ms"
        if role == "master":
            for j, i in enumerate(big):
                if native:
                    c[f"blk{j}"] = f"write latency {W['lat'][i][1]:.2f} s (concurrent writer; main thread only for the publish)"
                else:
                    c[f"blk{j}"] = f"write latency {W['lat'][i][1]:.2f} s (locked writer: holds the GIL from its first mutation)"
                pb = pg[(pg[:, 0] >= wa[i]) & (pg[:, 0] < big_end[j])]
                c[f"blkping{j}"] = f"{pb[:, 1].max() * 1000:,.1f} ms (PINGs sent during it: {len(pb)})" if len(pb) else "–"
        # Backlog.
        def main_at(t):
            k = bisect.bisect_right([s["t"] for s in S], t) - 1
            return (S[max(0, k)].get("mw_main_live") or 0) if S else 0

        def cap_at(t):
            return max(int(0.1 * main_at(t)), 65_536)

        bl = [(s["t"], s.get("fc_unfolded_vecs") or 0) for s in S if t0 <= s["t"] <= t_last + 400]
        over = [(t, b) for t, b in bl if b > cap_at(t)]
        if native:
            c["peak"] = f"{max((b for _, b in bl), default=0):,}"
            c["over"] = f"{len(over)} s"
        for j, e in enumerate(commits if native else []):
            ov = []
            for t, b in bl:
                if t < e:
                    continue
                if b > cap_at(t):
                    ov.append((t, b))
                elif ov or t > e + 5:
                    break
            c[f"over{j}"] = (f"{len(ov)} s in a row; peak {max(b for _, b in ov):,}" if ov else "0 s")
        # Reads.
        rd = np.load(op(os.path.join(OUT, f"{a}.{role}.reader.npy"), "rb"))
        ms = rd[:, 1] * 1000
        inl = (rd[:, 0] >= t0) & (rd[:, 0] < t_end)
        c["reads"] = lat(ms[inl]) + f" ({int(inl.sum()):,})"
        c["reads_over"] = f"{int((ms[inl] > 10).sum())} / {int((ms[inl] > 100).sum())} / {int((ms[inl] > 1000).sum())}"
        c["reads_fail"] = f"{int((rd[:, 3] == 0).sum())} errors, {int((rd[:, 3] == 2).sum())} empty"
        c["gpr"] = hdesc(hwin(S, t0, t_end))
        for j, e in enumerate(commits):
            r30 = (rd[:, 0] >= e) & (rd[:, 0] < e + 30)
            c[f"r30_{j}"] = lat(ms[r30]) + f" ({int(r30.sum()):,})"
            c[f"g30_{j}"] = hdesc(hwin(S, e, e + 30))
        # Reads sent during the replica's big applies (on both servers).
        for j, x in enumerate(beff):
            s0, s1 = x["t_start"] / 1e9, (x["t_start"] + x["ns"]) / 1e9
            dur = (rd[:, 0] < s1) & (rd[:, 0] + rd[:, 1] > s0)
            c[f"rblk{j}"] = (f"{int(dur.sum())} reads; longest {ms[dur].max():,.0f} ms" if dur.any() else "none")
        after = (rd[:, 0] >= t_last) & (rd[:, 0] < t_last + 30)
        # Waits.
        ws = [x for x in FL[role] if x.get("kind") == "wait"]
        by = {}
        for x in ws:
            k = x["reason"]
            n, tot, mx, gil = by.get(k, (0, 0, 0, 0))
            by[k] = (n + 1, tot + x["ns"], max(mx, x["ns"]), gil + x.get("gil", 0))
        c["waits"] = "; ".join(f"{k} {n:,} ({tot / 1e9:.2f} s, max {mx / 1e6:.0f} ms, gil {g})" for k, (n, tot, mx, g) in sorted(by.items())) or "none"
        vs = json.load(op(os.path.join(OUT, f"{a}.{role}.vstats.json")))
        c["pc"] = (f"decisions {vs.get('pc_decisions')}, waited {vs.get('pc_waited')}, inline {vs.get('pc_inline')}, "
                   f"none {vs.get('pc_none')}, pc_gil {vs.get('pc_gil')}")
        if role == "master":
            inl_rows = [x for x in ws if x["reason"] == "inline_none"]
            c["would"] = "–"
        else:
            inl_rows = [x for x in ws if x["reason"] == "inline_none"]
            wo = [x for x in inl_rows if x.get("would_ns", 0) > 0]
            c["would"] = "–" if not inl_rows else (f"{len(wo):,} of {len(inl_rows):,} inline decisions were above S (a concurrent writer would have waited "
                          f"{sum(x['would_ns'] for x in wo) / 1e9:.1f} s in all, max {max((x['would_ns'] for x in wo), default=0) / 1e6:.0f} ms)")
        # Correctness.
        cnt = get(a, "count", role=role)
        if cnt:
            v = cnt[0]["vids"][0] if cnt[0]["vids"] else None
            c["count"] = (f"{cnt[0]['count']:,} V nodes; main live {cnt[0]['main_live']:,}; frozen {cnt[0]['frozen']}, W {cnt[0]['w_live']}"
                          if native else f"{cnt[0]['count']:,} V nodes (RediSearch's index: no VIDS)")
            c["vids"] = f"{v[3]:,} ids; sum {v[4]:,}; xor {v[6] & 0xFFFFFFFFFFFFFFFF:016x}" if v else "–"
        rc = get(a, "recall", role=role)
        if rc:
            c["recall"] = f"{rc[0]['recall40']:.4f} / {rc[0]['recall10']:.4f} (p99 {rc[0]['p99_ms']:.2f} ms, graphs {rc[0]['graphs']})"
        c["reads_after"] = lat(ms[after]) + f" ({int(after.sum()):,})"
        # RSS.
        R = np.array([x[1 + ROLES.index(role)] for x in rss]) / 2**20
        c["rss"] = f"{R.max():,.0f}"
        # SPIKE PL11: effect bytes (both arms), encode (master), decode, check, install (replica).
        if role == "replica" and eff:
            ein = [x for x in eff if t0 <= x["t_start"] / 1e9 < t_end + 120]
            small = [x for x in ein if 0 < x["entries"] < 100_000]
            c["bytes_big"] = ", ".join(f"{x['bytes'] / 2**20:.1f} MiB" for x in beff) or "–"
            c["bytes_small"] = (f"p50 {pct([x['bytes'] for x in small], 50) / 2**10:,.0f} KiB, p99 {pct([x['bytes'] for x in small], 99) / 2**10:,.0f} KiB ({len(small):,})"
                                if small else "–")
            dec = [x for x in FL[role] if x.get("kind") == "ship_dec"]
            ins = [x for x in FL[role] if x.get("kind") == "ship_inst"]
            if ins:
                bi = [x for x in ins if sum(x["entries"]) >= 100_000]
                si = [x for x in ins if sum(x["entries"]) < 100_000]
                bd = [x for x in dec if x["bytes"] >= 10 * 2**20]
                sd = [x for x in dec if x["bytes"] < 10 * 2**20]
                c["dec_big"] = ", ".join(f"{x['dec_ns'] / 1e6:,.1f} ms ({x['bytes'] / 2**20:.1f} MiB of sections)" for x in bd) or "–"
                c["dec_small"] = lat_pm([x["dec_ns"] / 1e6 for x in sd], 2) + f" ({len(sd):,})"
                c["inst_big"] = ", ".join(f"check {x['check_ns'] / 1e6:,.1f} ms, install {x['inst_ns'] / 1e6:,.2f} ms, verify {x['verify_ns'] / 1e6:,.1f} ms; graphs {x['graphs']} ({'/'.join(str(e) for e in x['entries'])} entries)" for x in bi) or "–"
                c["inst_small"] = ("check + install " + lat_pm([(x["check_ns"] + x["inst_ns"]) / 1e6 for x in si], 3)
                                   + "; verify " + lat_pm([x["verify_ns"] / 1e6 for x in si], 3) + f" ({len(si):,})")
                same = sum(x["same"] for x in ins)
                ng = sum(x["graphs"] for x in ins)
                c["same"] = f"{same:,} of {ng:,} installed graphs re-encode to the bytes received"
                # The master's hashes, in order, against the replica's.
                mh = [h for x in sorted((x for x in FL["master"] if x.get("kind") == "ship_enc"), key=lambda x: x["t"]) for h in x["hashes"]]
                rh = [h for x in sorted(ins, key=lambda x: x["t"]) for h in x["hashes"]]
                eq = sum(1 for p, q in zip(mh, rh) if p == q)
                mb = [x for x in FL["master"] if x.get("kind") == "ship_enc" and sum(x["entries"]) >= 100_000]
                bh_eq = all(any(h in x["hashes"] for x in bi) for y in mb for h in y["hashes"])
                c["hash"] = (f"{eq:,} of {len(mh):,} sections hash equal on both sides, in order (replica {len(rh):,}); "
                             f"the big writes' {sum(len(y['hashes']) for y in mb)} sections: {'equal' if bh_eq and mb else 'NOT equal'}")
                # The big applies without the check's re-encode and hashes.
                for j, x in enumerate(beff):
                    b = [y for y in bi if x["t_start"] <= y["t"] <= x["t_start"] + x["ns"]]
                    d = [y for y in bd if x["t_start"] <= y["t"] <= x["t_start"] + x["ns"]]
                    if b:
                        net = x["ns"] - sum(y["verify_ns"] for y in b)
                        c[f"blknet{j}"] = f"{net / 1e9:.3f} s ({x['ns'] / 1e9:.3f} s less {sum(y['verify_ns'] for y in b) / 1e6:.1f} ms of verify; decode {sum(y['dec_ns'] for y in d) / 1e6:.1f} ms incl. its hash)"
            fb = [x for x in FL[role] if x.get("kind") == "ship_fallback"]
        vs11 = json.load(op(os.path.join(OUT, f"{a}.{role}.vstats.json")))
        if role == "master" and vs11.get("sh_enc_writes"):
            enc = [x for x in FL[role] if x.get("kind") == "ship_enc"]
            be = [x for x in enc if sum(x["entries"]) >= 100_000]
            se = [x for x in enc if sum(x["entries"]) < 100_000]
            c["enc_big"] = ", ".join(f"encode {x['enc_ns'] / 1e6:,.1f} ms (+ hash {x['hash_ns'] / 1e6:,.1f} ms), {x['bytes'] / 2**20:.1f} MiB, {x['graphs']} graphs ({'/'.join(str(e) for e in x['entries'])} entries)" for x in be) or "–"
            c["enc_small"] = ("encode " + lat_pm([x["enc_ns"] / 1e6 for x in se], 3) + f" ({len(se):,}); bytes p50 {pct([x['bytes'] for x in se], 50) / 2**10:,.0f} KiB"
                              if se else "–")
        if vs11.get("sh_enc_writes") or vs11.get("sh_dec_effects"):
            c["sh"] = (f"enc writes {vs11.get('sh_enc_writes')}, graphs {vs11.get('sh_enc_graphs')}, unshippable {vs11.get('sh_unshippable')}; "
                       f"dec effects {vs11.get('sh_dec_effects')}, installs {vs11.get('sh_inst_applies')}, graphs {vs11.get('sh_inst_graphs')}, "
                       f"fallbacks {vs11.get('sh_fallbacks')}, mismatch {vs11.get('sh_mismatch')}")
        col[(a, role)] = c
    # Lag (one value per arm, in the replica's column).
    M, Rr = SS["master"], SS["replica"]
    lagb = [(s["t_info"], s["master_repl_offset"] - (s["slave0_offset"] or 0)) for s in M
            if s.get("slave0_offset") is not None and t0 <= s["t_info"] <= t_last + 400]
    rt = [s["t_ans"] for s in Rr]
    lage = []
    for s in M:
        if not (t0 <= s["t_ans"] <= t_last + 400):
            continue
        k = bisect.bisect_right(rt, s["t_ans"]) - 1
        if k >= 0:
            lage.append((s["t_ans"], (s.get("mw_apply_entries") or 0) - (Rr[k].get("mw_apply_entries") or 0), s["t_ans"] - Rr[k]["t_ans"]))
    c = col[(a, "replica")]
    if lagb:
        pk = max(lagb, key=lambda x: x[1])
        c["lag_b"] = f"peak {pk[1] / 2**20:,.1f} MiB at +{pk[0] - t0:.0f} s; median {np.median([x[1] for x in lagb]) / 2**20:,.2f} MiB; samples over 10 MiB: {sum(1 for x in lagb if x[1] > 10 * 2**20)}"
    if lage and native:
        pk = max(lage, key=lambda x: x[1])
        c["lag_e"] = f"peak {pk[1]:,} entries at +{pk[0] - t0:.0f} s; median {int(np.median([x[1] for x in lage])):,}; samples over 50,000: {sum(1 for x in lage if x[1] > 50_000)}"
    s_lag = [f"{beff_end[j] - big_end[j]:+.2f} s" for j in range(min(len(beff_end), len(big_end)))]
    c["lag_big"] = ", ".join(s_lag) or "–"
    c["caught"] = (f"caught up {dr['t_caught_up'] - t_last:.1f} s after the last write; one graph: master {dr['t_one_master'] - t_last:.1f} s, "
                   f"replica {dr['t_one_replica'] - t_last:.1f} s" if dr.get("t_caught_up") and dr.get("t_one_replica") else str(dr))
    tk = get(a, "topk_compare")
    if tk:
        t = tk[0]
        c["topk"] = (f"{t['differ_set']} of 200 differ as sets; same order {t['same_order']}; top 10 in the same order {t['top10_same_order']}; "
                     f"overlap mean {t['overlap_mean']:.4f}, min {t['overlap_min']:.4f}")
    c["rss_sum"] = f"{stop['rss_sum_max_mib']:,.0f} (watchdog tripped: {stop['killed']})"
    col[(a, "master")]["writes"] = lat(wl, 1) + f" ({len(wl)})"
    col[(a, "master")]["bigw"] = ", ".join(f"{W['lat'][i][1]:.2f} s" for i in big)
    for nm in ("N", "O"):
        p = os.path.join(OUT, f"{a}.{nm}.npy")
        if exists(p):
            A = np.load(op(p, "rb"))
            col[(a, "master")][nm] = lat_pm(A[:, 1] * 1000, 1) + f" ({len(A):,})"
    col[(a, "master")]["loadtime"] = f"{t_end - t0:.1f} s"

LABELS = [
    ("**main thread**", None),
    ("ping", "PING every 100 ms during the load: p50 / p99 / max ms (n)"),
    ("ping_over", "PINGs over 10 / 100 / 1,000 ms"),
    ("blk0", "big write 1: the main thread"),
    ("blkping0", "big write 1: longest PING sent during it"),
    ("blk1", "big write 2: the main thread"),
    ("blkping1", "big write 2: longest PING sent during it"),
    ("blknet0", "big write 1: the apply without the check's re-encode and hash"),
    ("blknet1", "big write 2: the apply without the check's re-encode and hash"),
    ("fx_small", "effects applies of 1,000 vectors: p50 / p99 / max ms (n)"),
    ("fx_small_us", "their apply per vector, µs (mean)"),
    ("fx_novec", "effects applies with no vector (N's writes, O's): p50 / p99 / max ms (n)"),
    ("fx_busy", "main thread in effects applies, from the load's start to 120 s after its end"),
    ("fx_lock", "time waiting for the graph's write lock (readers in flight)"),
    ("fx_max", "longest effects apply (fx_ns_max)"),
    ("**the effect and the sections**", None),
    ("bytes_big", "effect bytes, big writes (payload + sections)"),
    ("bytes_small", "effect bytes, writes of 1,000 vectors"),
    ("enc_big", "master: encode per big write"),
    ("enc_small", "master: encode per 1,000-vector write, p50 / p99 / max ms (n)"),
    ("dec_big", "replica: decode per big write (incl. a hash of the bytes)"),
    ("dec_small", "replica: decode per 1,000-vector write, p50 / p99 / max ms (n)"),
    ("inst_big", "replica: check, install and verify per big write"),
    ("inst_small", "replica: check + install / verify per 1,000-vector write, p50 / p99 / max ms (n)"),
    ("same", "replica: installed graphs that re-encode to the bytes received"),
    ("hash", "section hashes, master against replica"),
    ("sh", "VSTATS sh_ counters at the end"),
    ("**backlog**", None),
    ("peak", "most not in main (1 s samples)"),
    ("over", "1 s samples over the cap, whole load and drain"),
    ("over0", "over the cap from big write 1's commit"),
    ("over1", "over the cap from big write 2's commit"),
    ("**reads (KNN k 40)**", None),
    ("reads", "reads during the load: p50 / p99 / p99.9 / max ms (n)"),
    ("reads_over", "reads over 10 / 100 / 1,000 ms"),
    ("reads_fail", "reads that failed / returned no rows"),
    ("gpr", "graphs per read during the load: mean; p99, max"),
    ("rblk0", "reads that overlapped the replica's apply of big write 1"),
    ("rblk1", "reads that overlapped the replica's apply of big write 2"),
    ("r30_0", "reads in the 30 s after big write 1's commit (own): p50 / p99 / p99.9 / max ms (n)"),
    ("g30_0", "graphs per read in those 30 s"),
    ("r30_1", "reads in the 30 s after big write 2's commit (own)"),
    ("g30_1", "graphs per read in those 30 s"),
    ("reads_after", "reads in the 30 s after the last write"),
    ("**lag**", None),
    ("lag_b", "replication offset lag (master's offset - slave0's acked offset), 1 s samples"),
    ("lag_e", "vector entries applied, master minus replica, 1 s samples"),
    ("lag_big", "the replica's commit of each big write after the master's"),
    ("caught", "after the last write"),
    ("**waits**", None),
    ("waits", "wait decisions by reason (VFOLDLOG): count (total, max, with the GIL held)"),
    ("pc", "VSTATS pc_ counters at the end"),
    ("would", "inline decisions above S"),
    ("**after the drain**", None),
    ("count", "V nodes; index live entries"),
    ("vids", "index ids (VIDS fingerprint of main)"),
    ("recall", "recall@40 / recall@10 at k 40, 1,000 queries"),
    ("topk", "top 40 of 200 queries, master against replica"),
    ("**memory and the master's load**", None),
    ("rss", "RSS peak, MiB"),
    ("rss_sum", "both together, peak MiB"),
    ("writes", "vector writes: p50 / p99 / p99.9 / max ms (n)"),
    ("bigw", "big writes, client latency"),
    ("N", "N (no vector, same graph): p50 / p99 / max ms (n)"),
    ("O", "O (no vector, second graph): p50 / p99 / max ms (n)"),
    ("loadtime", "load time"),
]
heads = [f"{a} {r}" for a in ARMS for r in ROLES]
print("| | " + " | ".join(heads) + " |")
print("|---|" + "---|" * len(heads))
for k, lab in LABELS:
    if lab is None:
        print(f"| {k} |" + " |" * len(heads))
        continue
    cells = [col.get((a, r), {}).get(k, "–") for a in ARMS for r in ROLES]
    if all(x == "–" for x in cells):
        continue
    print(f"| {lab} | " + " | ".join(cells) + " |")
