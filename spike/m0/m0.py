"""M0: an exhaustive check of the vector index's write/merge protocol (#4030 design, not engine code).

Abstract model, no links or distances: each graph is a set of (id, version) records. It explores
every interleaving of queued writers (fork, ops, freeze, publish with the data-version check), a
background merge (snapshot main + a prefix of the frozen list, publish with an identity check, data
version kept) and a writer's rebase over a merge. After every publish the ids a reader sees must
equal the ids that are live at that data version, each with its newest vector.

Two ways to store deletes:
  b: tombstones in W, frozen with it; a tombstone hides the id in every older graph.
  a: a dead set per graph; a delete marks the copy where it lives, even in main or a frozen graph.

Bugs (each must be caught): pass --bug NAME.
"""

import argparse
import itertools
import sys
from collections import deque

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["a", "b"], default="b")
p.add_argument("--bug", default="")
p.add_argument("--ids", type=int, default=2)
p.add_argument("--ops", type=int, default=5)
p.add_argument("--merges", type=int, default=2)
p.add_argument("--writers", type=int, default=1)
p.add_argument("--par-merges", type=int, default=1)
p.add_argument("--max-states", type=int, default=400000)
p.add_argument("--reader", choices=["newest", "tomb_only"], default="newest")
args = p.parse_args()
MODE, BUG = args.mode, args.bug
IDS = tuple(range(1, args.ids + 1))

# graph = (gid, recs: frozenset((id, ver)), tomb: frozenset(id), dead: frozenset((id, ver)))
def g_new(gid):
    return (gid, frozenset(), frozenset(), frozenset())


def has_rec(g, x):
    return any(i == x for i, _ in g[1])


def rec_of(g, x):
    for r in g[1]:
        if r[0] == x:
            return r
    return None


def visible(main, frozen, w):
    """What a reader sees: {id: ver}. Also returns an error string for a duplicate live copy."""
    out = {}
    newest_first = [w] + list(reversed(frozen)) + [main]
    for x in IDS:
        if MODE == "b" and args.reader == "tomb_only":
            live = []
            for i, g in enumerate(newest_first):
                r = rec_of(g, x)
                if r is not None and not any(x in h[2] for h in newest_first[:i]):
                    live.append(r)
            if len(live) > 1:
                return out, f"two live copies of {x}: {live}"
            if live:
                out[x] = live[0][1]
        elif MODE == "b":
            for g in newest_first:
                r = rec_of(g, x)
                if r is not None:
                    out[x] = r[1]
                    break
                if x in g[2]:
                    break
        else:
            live = [rec_of(g, x) for g in newest_first if rec_of(g, x) and rec_of(g, x) not in g[3]]
            if len(live) > 1:
                return out, f"two live copies of {x}: {live}"
            if live:
                out[x] = live[0][1]
    return out, None


def older_has(main, frozen, x):
    return has_rec(main, x) or any(has_rec(g, x) for g in frozen)


def kill_live_copy(main, frozen, w, x):
    """mode a: mark x's live copy dead where it lives (W: drop the record). Returns new graphs and the killed rec."""
    r = rec_of(w, x)
    if r is not None:
        return main, frozen, (w[0], w[1] - {r}, w[2], w[3]), None
    for i in range(len(frozen) - 1, -1, -1):
        g = frozen[i]
        r = rec_of(g, x)
        if r is not None and r not in g[3]:
            if BUG == "a_frozen_delete_lost":
                return main, frozen, w, None
            g2 = (g[0], g[1], g[2], g[3] | {r})
            return main, frozen[:i] + (g2,) + frozen[i + 1:], w, r
    r = rec_of(main, x)
    if r is not None and r not in main[3]:
        return (main[0], main[1], main[2], main[3] | {r}), frozen, w, r
    return main, frozen, w, None


def op_upsert(ix, x, ver):
    main, frozen, w, killed = ix
    if MODE == "b":
        r = rec_of(w, x)
        recs = w[1] - {r} if r else w[1]
        tomb = w[2]
        if older_has(main, frozen, x) and BUG != "b_no_tomb_on_update":
            tomb = tomb | {x}
        w = (w[0], recs | {(x, ver)}, tomb, w[3])
    else:
        main, frozen, w, k = kill_live_copy(main, frozen, w, x)
        if k:
            killed = killed | {k}
        w = (w[0], w[1] | {(x, ver)}, w[2], w[3])
    return (main, frozen, w, killed)


def op_delete(ix, x):
    main, frozen, w, killed = ix
    if MODE == "b":
        r = rec_of(w, x)
        recs = w[1] - {r} if r else w[1]
        tomb = w[2] | {x} if older_has(main, frozen, x) else w[2]
        w = (w[0], recs, tomb, w[3])
    else:
        main, frozen, w, k = kill_live_copy(main, frozen, w, x)
        if k:
            killed = killed | {k}
    return (main, frozen, w, killed)


def merge_result(main, prefix, gid):
    if MODE == "b":
        recs = set()
        graphs = [main] + list(prefix)
        for x in IDS:
            for g in reversed(graphs):  # newest first
                r = rec_of(g, x)
                if r is not None:
                    recs.add(r)
                    break
                if x in g[2]:
                    if BUG == "b_merge_tomb_stops_early":
                        pass
                    break
        return (gid, frozenset(recs), frozenset(), frozenset())
    recs = set()
    for g in [main] + list(prefix):
        recs |= {r for r in g[1] if r not in g[3]}
    return (gid, frozenset(recs), frozenset(), frozenset())


# pub = (dv, main, frozen, w, truth: frozenset((id, ver)), retired: frozenset(gid))
# writer = (base_dv, base_main_gid, base_frozen_gids, (main, frozen, w, killed), truth, appended)
# merge = (snap_main, snap_prefix, result)
def init():
    pub = (0, g_new(0), (), g_new(1), frozenset(), frozenset())
    return (pub, (), (), 2, args.ops, args.merges, 1)  # writers, merges, next_gid, ops, merges_left, next_ver


def check(pub, where):
    dv, main, frozen, w, truth, retired = pub
    vis, err = visible(main, frozen, w)
    if err:
        return f"{where}: {err}"
    if vis != dict(truth):
        return f"{where}: reader sees {vis}, live is {dict(truth)}"
    gids = [main[0]] + [g[0] for g in frozen] + [w[0]]
    if len(set(gids)) != len(gids):
        return f"{where}: a graph appears twice {gids}"
    back = set(gids) & retired
    if back:
        return f"{where}: retired graphs {back} are back"
    return None


def succ(s):
    pub, writers, merges, ng, ops, mleft, nv = s
    dv, main, frozen, w, truth, retired = pub
    # a new writer forks
    if len(writers) < args.writers and ops > 0:
        wr = (dv, main[0], tuple(g[0] for g in frozen), (main, frozen, w, frozenset()), truth, 0, 0)
        yield ("fork", (pub, writers + (wr,), merges, ng, ops, mleft, nv))
    for i, wr in enumerate(writers):
        rest = writers[:i] + writers[i + 1:]
        bdv, bmain, bfrozen, ix, wtruth, app, done = wr
        # one op on the writer's own fork
        if ops > 0:
            for x in IDS:
                t2 = frozenset(r for r in wtruth if r[0] != x) | {(x, nv)}
                nwr = (bdv, bmain, bfrozen, op_upsert(ix, x, nv), t2, app, done + 1)
                yield (f"w{i} upsert {x}", (pub, rest + (nwr,), merges, ng, ops - 1, mleft, nv + 1))
                if any(r[0] == x for r in wtruth):
                    t3 = frozenset(r for r in wtruth if r[0] != x)
                    nwr = (bdv, bmain, bfrozen, op_delete(ix, x), t3, app, done + 1)
                    yield (f"w{i} delete {x}", (pub, rest + (nwr,), merges, ng, ops - 1, mleft, nv))
        # freeze W
        m_, f_, w_, k_ = ix
        if w_[1] or w_[2]:
            nix = (m_, f_ + (w_,), g_new(ng), k_)
            yield (f"w{i} freeze", (pub, rest + ((bdv, bmain, bfrozen, nix, wtruth, app + 1, done),), merges, ng + 1, ops, mleft, nv))
        # publish (a write that did nothing does not publish)
        if not done:
            continue
        if dv != bdv:
            yield (f"w{i} stale", (pub, rest, merges, ng, ops, mleft, nv))
            continue
        m_, f_, w_, k_ = ix
        if main[0] != bmain and BUG != "rebase_keeps_fork_index":
            # a merge published since the fork: rebase onto it
            live_gids = {g[0] for g in frozen}
            consumed = set(bfrozen) - live_gids
            nf = tuple(g for g in f_ if g[0] not in consumed)
            nm = main
            if MODE == "a" and BUG != "a_rebase_no_replay":
                nm = (main[0], main[1], main[2], main[3] | {r for r in k_ if r in main[1]})
            nix = (nm, nf, w_)
        else:
            nix = (m_, f_, w_)
        npub = (dv + 1, nix[0], nix[1], nix[2], wtruth, retired)
        yield (f"w{i} publish", (npub, rest, merges, ng, ops, mleft, nv))
    # a merge starts
    if len(merges) < args.par_merges and mleft > 0 and frozen:
        for k in range(1, len(frozen) + 1):
            prefix = frozen[:k]
            mg = (main, prefix, merge_result(main, prefix, ng))
            yield (f"merge start k={k}", (pub, writers, merges + (mg,), ng + 1, ops, mleft - 1, nv))
    for j, mg in enumerate(merges):
        rest = merges[:j] + merges[j + 1:]
        smain, sprefix, res = mg
        k = len(sprefix)
        same = main[0] == smain[0] and tuple(g[0] for g in frozen[:k]) == tuple(g[0] for g in sprefix)
        if BUG == "merge_no_identity_check":
            same = True
        if not same:
            yield (f"merge{j} discarded", (pub, writers, rest, ng, ops, mleft, nv))
            continue
        nm = res
        if MODE == "a" and BUG != "a_merge_no_carry":
            carry = set()
            for cur, snap in zip([main] + list(frozen[:k]), [smain] + list(sprefix)):
                carry |= cur[3] - snap[3]
            nm = (res[0], res[1], res[2], res[3] | {r for r in carry if r in res[1]})
        nfrozen = () if BUG == "merge_drops_new_frozen" else frozen[k:]
        nretired = retired | {smain[0]} | {g[0] for g in sprefix}
        npub = (dv, nm, nfrozen, w, truth, nretired)
        yield (f"merge{j} publish", (npub, writers, rest, ng, ops, mleft, nv))


def main():
    s0 = init()
    seen = {s0: None}
    q = deque([(s0, 0)])
    n = 0
    while q:
        s, d = q.popleft()
        n += 1
        if len(seen) > args.max_states:
            print(f"mode={MODE} reader={args.reader} bug={BUG or '-'} BOUND at {len(seen)} states: every trace of up to {d - 1} steps checked, no violation")
            return 2
        for label, t in succ(s):
            if t in seen:
                continue
            seen[t] = (s, label)
            if label.endswith("publish"):
                err = check(t[0], label)
                if err:
                    trace = []
                    cur = t
                    while seen[cur] is not None:
                        prev, lab = seen[cur]
                        trace.append(lab)
                        cur = prev
                    print(f"mode={MODE} bug={BUG or '-'} VIOLATION after {n} states: {err}")
                    print("  trace: " + " ; ".join(reversed(trace)))
                    return 1
            q.append((t, d + 1))
    print(f"mode={MODE} reader={args.reader} bug={BUG or '-'} ok (exhaustive): {len(seen)} states, ids={len(IDS)} ops={args.ops} merges={args.merges} writers={args.writers} par_merges={args.par_merges}")
    return 0


sys.exit(main())
