"""The vector scenario's ground truth and rules (falkorbench.vector).

Exact search is checked against a brute force written out in plain Python, on a small set
that has duplicate vectors (ties) and a zero vector (cosine's 1.0), over a live subset.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from falkorbench.vector import data
from falkorbench.vector import truth

check = pytest.importorskip("falkorbench.vector.check")  # imports redis, as every check does


def brute(metric, queries, vectors, live, k):
    """The top k by (distance, row), every distance a float64 sum over the float32 values."""
    top = []
    for q in queries.tolist():
        scored = []
        for row in live:
            x = vectors[row].tolist()
            if metric == "euclidean":
                d = sum((a - b) ** 2 for a, b in zip(q, x, strict=True))
            else:
                qn, xn = math.sqrt(sum(a * a for a in q)), math.sqrt(sum(b * b for b in x))
                dot = sum(a * b for a, b in zip(q, x, strict=True))
                d = 1.0 if qn == 0 or xn == 0 else 1.0 - dot / qn / xn
            scored.append((d, int(row)))
        top.append(sorted(scored)[:k])
    return top


def small(seed=7, n=400, d=12):
    rng = np.random.default_rng(seed)
    vectors = rng.integers(-3, 4, size=(n, d)).astype(np.float32)  # small integers: many ties
    vectors[50:60] = vectors[40]  # duplicates of one row
    vectors[3] = 0.0  # cosine's 1.0, which ranks among rows of a negative cosine
    queries = rng.integers(-3, 4, size=(25, d)).astype(np.float32)
    queries[0] = vectors[40]  # a query that is a duplicated row
    queries[1] = 0.0  # every cosine is 1.0: all ties, by row
    live = np.union1d(rng.choice(n, 300, replace=False), [3, 40])
    return queries, vectors, live


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_exact_search_is_the_brute_force(metric):
    queries, vectors, live = small()
    got = truth.exact(metric, queries, vectors, live, k=10)
    want = brute(metric, queries, vectors, live, 10)
    for i, rows in enumerate(want):
        assert got.kth[i] == pytest.approx(rows[-1][0], rel=1e-12, abs=1e-12)
        if metric == "euclidean":  # integer distances: exact, ties by row as the brute force
            assert got.rows[i].tolist() == [r for _, r in rows]
        else:  # the same distances, place by place
            dist = truth.distances(metric, queries[i : i + 1], vectors[got.rows[i]])[0]
            assert dist == pytest.approx([dd for dd, _ in rows], rel=1e-12, abs=1e-12)
    assert set(got.rows.ravel()) <= set(live.tolist())


def test_a_dead_row_is_never_a_neighbour():
    queries, vectors, _ = small()
    nearest = truth.exact("euclidean", queries[:1], vectors, np.arange(len(vectors))).rows[0]
    alive = np.setdiff1d(np.arange(len(vectors)), nearest[:3])
    assert not set(nearest[:3]) & set(truth.exact("euclidean", queries[:1], vectors, alive).rows[0])


def test_hits_count_ties_once_and_misses_not():
    queries, vectors, live = small()
    t = truth.exact("euclidean", queries, vectors, live, k=10)
    found = [list(rows) for rows in t.rows]
    assert truth.hits("euclidean", queries, vectors, t, found, live).tolist() == [10] * len(queries)
    # query 0 is row 40, duplicated at 50-59: any live copy at the k-th distance is a hit
    twins = [r for r in [40, *range(50, 60)] if r in set(live.tolist())]
    assert truth.hits("euclidean", queries[:1], vectors, t, [twins], live)[0] == len(twins)
    far = truth.exact("euclidean", queries[:1], vectors, live, k=len(live)).rows[0][-10:]
    assert truth.hits("euclidean", queries[:1], vectors, t, [list(far)], live)[0] == 0
    assert truth.hits("euclidean", queries[:1], vectors, t, [[twins[0]] * 10], live)[0] == 1
    assert truth.hits("euclidean", queries[:1], vectors, t, [[]], live)[0] == 0
    # a deleted row at distance 0 (a stale result) is not a hit, the live rows after it are
    dead = np.setdiff1d(np.arange(len(vectors)), live)
    stale = vectors.copy()
    stale[dead[0]] = queries[0]
    t0 = truth.exact("euclidean", queries[:1], stale, live, k=10)
    returned = [int(dead[0]), *t0.rows[0][:9].tolist()]
    assert truth.hits("euclidean", queries[:1], stale, t0, [returned], live)[0] == 9


def test_fvecs_reads_texmex_rows_and_refuses_another_dimension():
    rows = np.arange(12, dtype="<f4").reshape(3, 4)
    raw = np.hstack([np.full((3, 1), 4, "<i4"), rows.view("<i4")]).tobytes()
    assert np.array_equal(data.fvecs(raw, 4), rows)
    with pytest.raises(data.DataError):
        data.fvecs(raw, 2)


def test_a_file_that_is_not_the_pinned_one_is_an_error(tmp_path):
    source = tmp_path / "src" / "f.bin"
    source.parent.mkdir()
    source.write_bytes(b"vectors")
    good = data.File(source.as_uri(), 7, hashlib.sha256(b"vectors").hexdigest())
    assert data.fetch(good, tmp_path / "cache").read_bytes() == b"vectors"
    source.write_bytes(b"VECTORS")  # upstream changed: the cached copy is still checked
    (tmp_path / "cache" / "f.bin").write_bytes(b"VECTORS")
    with pytest.raises(data.DataError, match="pinned"):
        data.fetch(good, tmp_path / "cache")


def plan(n=1000, full=True):
    rng = np.random.default_rng(1)
    vectors = data.Vectors(
        rng.random((n, 4), dtype=np.float32),
        rng.random((3000, 4), dtype=np.float32),
        rng.random((8, 4), dtype=np.float32),
    )
    return check.Plan("sift", "euclidean", full, n, check.Params(), vectors)


def test_the_writes_after_the_last_recall_use_rows_no_state_holds():
    p = plan()
    assert len(p.deleted) == 50 and (p.paced, p.unwinds, p.own) == (100, 2, 2100)
    live = set(p.live["deleted"].tolist())
    assert not live & set(p.deleted.tolist())
    assert set(range(1000, 3100)) <= live  # the own-cost writes come before the last recall
    assert not set(p.pool.tolist()) & live
    each = p.writer + 2 * p.single + p.big  # every round of the windows its own rows
    assert len(set(p.pool.tolist())) == len(p.pool) == check.ROUNDS * each
    assert len({tuple(v) for v in p.all[p.pool].tolist()}) == len(p.pool)  # distinct vectors
    with pytest.raises(data.DataError):
        few = data.Vectors(p.vectors.base, p.vectors.extra[:2000], p.vectors.queries)
        check.Plan("sift", "euclidean", True, 1000, check.Params(), few)


def side(hits, **m):
    return SimpleNamespace(hits=hits, m=m)


def test_each_round_writes_its_own_rows_the_same_every_run():
    p, again = plan(), plan()
    rows = []
    for w in range(check.ROUNDS):
        creates, sets, targets = p.singles(w)
        assert len(creates) == len(sets) == len(targets) == p.single
        assert len(p.big_rows(w)) == p.big and len(p.writer_rows(w)) == p.writer
        assert set(targets.tolist()) <= set(p.live["deleted"].tolist())  # loaded, not deleted
        rows += [p.big_rows(w), p.writer_rows(w), creates, sets]
        same = (again.big_rows(w), again.writer_rows(w), *again.singles(w))
        mine = (p.big_rows(w), p.writer_rows(w), creates, sets, targets)
        assert all(np.array_equal(x, y) for x, y in zip(mine, same, strict=True))
    every = np.concatenate(rows)
    assert len(set(every.tolist())) == len(every) == len(p.pool)  # no row written twice
    assert not np.array_equal(p.singles(0)[2], p.singles(1)[2])  # each round sets other nodes


def test_recall_is_judged_paired_over_the_same_queries():
    same = np.array([8, 9, 10, 7] * 50)
    assert check.recall("r", same, same, 0.001, 2.0)["status"] == "ok"
    assert check.recall("r", same - 1, same, 0.001, 2.0)["status"] == "regression"
    assert check.recall("r", same + 1, same, 0.001, 2.0)["status"] == "improvement"
    noisy = same.copy()
    noisy[0] -= 1  # one query in 200: inside the margin
    assert check.recall("r", noisy, same, 0.001, 2.0)["status"] == "ok"
    # 0.002 lower on average, past the margin, but inside 2 standard errors of gaps of +-0.3
    swings = np.array([8, 2] * 100)
    swings[:4] -= 1
    found = check.recall("r", swings, np.full(200, 5), 0.001, 2.0)
    assert found["status"] == "ok" and found[check.BAR] > 0.04
    assert check.recall("r", swings, np.full(200, 5), 0.001, 0.0)["status"] == "regression"


def full_side(**m):
    """A side whose one writer reached its rate; the index reports no counters."""
    return side({}, **{"one writer": {"rate": check.Params().write_rate, "stats": None}, **m})


def test_memory_per_vector_holds_only_when_lower_by_its_share():
    p = plan()
    base = {"rss no index": 0, "rss index": 1_200 * p.n}

    def status(per_vector):
        c = full_side(**{"rss no index": 0, "rss index": per_vector * p.n})
        (row,) = [f for f in check.judge(p, c, full_side(**base)) if "dense ids" in f["name"]]
        return row["status"]

    assert status(1_100) == "improvement"  # the target: lower than the release's
    assert status(1_190) == "regression"  # lower, but by less than 2%: not the target
    assert status(1_300) == "regression"


def test_constraint_17_is_judged_against_target_2s_bar():
    """The candidate's p99.9 during the big write, against the baseline's p99.9 under one writer."""
    p = plan()

    def status(during_big_write):
        c = full_side(**{"reads during big write": {"p999": during_big_write}})
        b = full_side(
            **{"reads under one writer": {"p999": 10.0}, "reads during big write": {"p999": 1e9}}
        )
        (row,) = [f for f in check.judge(p, c, b) if f["name"].startswith("Constraint 17")]
        return row["status"]

    assert status(11.9) == "ok"
    assert status(13.0) == "regression"
    assert status(None) == "info"  # not measured: the run's error says why


def test_against_another_baseline_the_rows_are_a_regression_check():
    p = plan()
    hits = {"built k10": np.array([9, 9])}
    c = side({"built k10": hits["built k10"] - 1}, **{"rss no index": 0, "rss index": 1_190 * p.n})
    b = side(hits, **{"rss no index": 0, "rss index": 1_200 * p.n})
    by_name = {f["name"]: f for f in check.judge(p, c, b, targets=False)}
    assert by_name["Target 1 recall@10, built, ef 10"]["status"] == "regression"
    assert (
        by_name["Target 4 memory per vector, dense ids (no more than 2% above the baseline's)"][
            "status"
        ]
        == "ok"
    )
    higher = side({}, **{"rss no index": 0, "rss index": 1_300 * p.n})
    rows = [f for f in check.judge(p, higher, b, targets=False) if "dense ids" in f["name"]]
    assert [f["status"] for f in rows] == ["regression"]


def test_the_judge_uses_the_noise_bar():
    swings = np.array([8, 2] * 100)
    swings[:4] -= 1
    c, b = side({"deleted k10": swings}), side({"deleted k10": np.full(200, 5)})
    (row,) = [f for f in check.judge(plan(full=False), c, b) if f["metric"] == "recall"]
    assert row["status"] == "ok"


def test_knn_latency_is_judged_only_at_equal_or_higher_candidate_recall():
    p = plan()
    slow = {"idle": {"p99": 9.0}}

    def target_2_p99(candidate_hits):
        c = side({"loaded k40": candidate_hits}, **slow)
        b = side({"loaded k40": np.full(8, 9)}, idle={"p99": 1.0})
        (row,) = [f for f in check.judge(p, c, b) if f["name"].startswith("Target 2 KNN p99,")]
        return row

    assert target_2_p99(np.full(8, 9))["status"] == "regression"
    lower = target_2_p99(np.full(8, 8))
    assert lower["status"] == "info" and "not judged" in lower["name"]


def test_the_windows_after_the_deletes_are_gated_on_the_deleted_states_recall():
    """The writer and the big write read the graph the deletes left: their KNN rows are judged
    only where the candidate's recall there is not lower; the idle rows go by the loaded state."""
    p = plan()
    slow = {
        "idle": {"p99": 9.0},
        "reads during load": {"p99": 9.0},
        "reads under one writer": {"p999": 9.0},
        "reads during big write": {"p999": 9.0},
    }
    quick = {
        "idle": {"p99": 1.0},
        "reads during load": {"p99": 1.0},
        "reads under one writer": {"p999": 1.0},
    }

    def rows(loaded, deleted):
        c = full_side(**slow)
        c.hits.update({"loaded k40": np.full(8, loaded), "deleted k40": np.full(8, deleted)})
        b = full_side(**quick)
        b.hits.update({"loaded k40": np.full(8, 9), "deleted k40": np.full(8, 9)})
        found = check.judge(p, c, b)
        pick = (
            "Target 2 KNN p99,",
            "Target 5 KNN p99 ",
            "Target 2 KNN p99.9 under one writer",
            "Constraint 17",
        )
        return [next(f for f in found if f["name"].startswith(n)) for n in pick]

    idle, load, writer, big = rows(loaded=9, deleted=8)
    assert idle["status"] == load["status"] == "regression"
    assert writer["status"] == big["status"] == "info"
    assert "ef 40, deleted, is lower" in writer["name"] and "deleted, is lower" in big["name"]
    idle, load, writer, big = rows(loaded=8, deleted=9)
    assert idle["status"] == load["status"] == "info"
    assert "ef 40, loaded, is lower" in idle["name"] and "loaded, is lower" in load["name"]
    assert writer["status"] == big["status"] == "regression"


class Stats:
    """A server's GRAPH.DEBUG MVCC_STATS reply, or the error an older engine answers."""

    def __init__(self, reply):
        self.reply = reply

    def execute_command(self, *args):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_the_merge_counters_are_read_where_reported():
    counts = [
        "vector_fold",
        7,
        "vector_seal",
        4,
        "vector_merge_publish",
        4,
        "vector_write_wait",
        0,
        "concurrent_publish",
        9,
    ]
    assert check.index_stats(Stats(counts)) == dict(zip(counts[:8:2], counts[1:8:2], strict=True))
    assert check.index_stats(Stats(counts[2:])) is None  # not every counter: not reported
    assert check.index_stats(Stats(check.redis.ResponseError("unknown subcommand"))) is None
    asked = []
    error = check.redis.ResponseError("unknown")
    assert check.merged(Stats(error), 1, lambda: asked.append(1)) is None and not asked


def test_the_one_writer_window_needs_merges_and_no_waits():
    p = plan()

    def status(counts):
        c = side({}, **{"one writer": {"stats": counts}})
        (row,) = [
            f
            for f in check.judge(p, c, side({}))
            if f["name"].startswith("Target 2 load: 3 merges")
        ]
        return row["status"], row["name"]

    ok = {"vector_merge_publish": 3, "vector_seal": 3, "vector_write_wait": 0}
    assert status(ok)[0] == "info"  # held; the baseline (RediSearch) reports none
    assert status({**ok, "vector_merge_publish": 2})[0] == "regression"
    assert status({**ok, "vector_write_wait": 1})[0] == "regression"
    assert status(None) == ("info", status(None)[1]) and "not reported" in status(None)[1]


def test_the_delete_peak_is_judged_round_by_round_within_a_fixed_tolerance():
    def row(candidate):
        return check.peak("peak", candidate, [100.0, 104.0], 14.0)

    assert row([114.0, 90.0])["status"] == "ok"  # round 1 at the tolerance, not past it
    assert row([90.0, 118.5])["status"] == "regression"  # round 2 past it, round 1 well under
    found = row([90.0, 118.5])
    assert (found["candidate"], found["baseline"]) == (118.5, 104.0)  # the round furthest above
    assert row([85.0, 89.0])["status"] == "improvement"  # every round lower by more
    assert row([85.0, 95.0])["status"] == "ok"  # one round lower by less
    assert row([110.0])["status"] == "info"  # rounds that do not pair
    assert check.Params().peak_tolerance_bytes == 14_000_000  # 2 x |-11.2 - -4.0| MB, rounded


class Clock:
    """check's `time`, advanced only by its sleeps."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Merging:
    """MVCC_STATS over time: (from second, folds, seals, merges published). `after_knn` is what
    follows each KNN, from the second it is sent."""

    def __init__(self, clock, timeline, after_knn=()):
        self.clock, self.timeline, self.after_knn = clock, timeline, list(after_knn)
        self.knns = []

    def execute_command(self, *args):
        names = ("vector_fold", "vector_seal", "vector_merge_publish")
        counts = next(c for t, *c in reversed(self.timeline) if self.clock.now >= t)
        pairs = zip(names, counts, strict=True)
        return [x for pair in pairs for x in pair] + ["vector_write_wait", 0]

    def knn(self):
        self.knns.append(self.clock.now)
        if self.after_knn:
            self.timeline += [(self.clock.now + t, *c) for t, *c in self.after_knn.pop(0)]


def test_one_graph_again_is_a_knn_then_seals_merged_and_still_for_2_seconds(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(check, "time", clock)

    def merged(timeline, after_knn=()):
        clock.now, server = 0.0, Merging(clock, timeline, after_knn)
        return check.merged(server, 60, server.knn), server.knns, clock.now

    # The last fold leaves P open, with every sealed P merged: only the KNN has it sealed.
    folds = [(0, 1, 2, 1), (1, 2, 2, 2), (1.5, 3, 2, 2)]
    counts, (knn,), end = merged(folds, [[(0.3, 3, 3, 2), (1.3, 3, 3, 3)]])
    assert counts["vector_seal"] == counts["vector_merge_publish"] == 3
    assert 2.5 <= knn < 3.0 and knn + 3.3 <= end < knn + 3.8
    # A fold after the KNN starts P's second again: another KNN.
    late = [[(0.5, 4, 2, 2)], [(0.3, 4, 3, 3)]]
    counts, (first, second), end = merged(folds, late)
    assert counts["vector_seal"] == 3 and second >= first + 1.5 and end >= second + 2.3
    # Nothing to seal: the KNN, then 2 s.
    _, (knn,), end = merged([(0, 0, 0, 0)])
    assert 1.0 <= knn < 1.5 and knn + 2.0 <= end < knn + 2.5
    with pytest.raises(RuntimeError, match="one graph"):
        merged([(0, 4, 4, 3)])  # a sealed P never merges


def hdr(ms, interval):
    """HdrHistogram's recordValueWithExpectedInterval, one value at a time."""
    out = []
    for value in ms:
        missing = value - interval
        while missing >= interval:
            out.append(missing)
            missing -= interval
    return out


def test_a_held_read_stands_for_the_reads_a_client_would_have_made():
    ms = [0.4, 1.0, 1.9, 2.0, 7.5, 60.0]
    assert check.omitted(ms, 1.0).tolist() == pytest.approx(hdr(ms, 1.0))
    assert check.omitted(ms, 0.5).tolist() == pytest.approx(hdr(ms, 0.5))
    assert check.omitted([], 1.0).tolist() == []
    assert check.omitted(ms, 1e9).tolist() == []


def test_a_steady_drift_cancels_in_each_blocks_percentile_not_in_a_pooled_one():
    """Equal engines, A B B A blocks at 2.0, 2.4, 2.8 and 3.2 ms as the machine slows (#4344's
    review). Pooled, the candidate's outer blocks hold the tail, 3.2 against 2.8 ms; each block's
    percentile, then their mean, reads 2.6 on both sides, as the mean does."""
    a, b = [[2.0] * 100, [3.2] * 100], [[2.4] * 100, [2.8] * 100]
    assert [check.stats(x + y)["p99"] for x, y in (a, b)] == [3.2, 2.8]
    for q in ("p50", "p99", "p999"):
        assert check.blocked(a)[q] == pytest.approx(2.6) == check.blocked(b)[q]
    assert check.blocked(a)["n"] == 200 and check.blocked(a)["max"] == 3.2
    assert [x["p99"] for x in check.blocked(a)["blocks"]] == [2.0, 3.2]
    assert check.blocked([[1.0], []])["p99"] is None  # a block with no samples: no number


def test_a_sides_timed_rows_are_the_mean_of_its_blocks(monkeypatch, tmp_path):
    """Single writes and sets, idle reads and the reader windows, two blocks each at 2.0 and 3.2
    ms: every row reads 2.6, each block kept, the counts summed and the longest the longest."""
    side = check.Side("candidate", "image", plan(), tmp_path, None, 0)
    level = [2.0]
    monkeypatch.setattr(side, "write_one", lambda s, row: level[0])
    monkeypatch.setattr(side, "write_set", lambda s, node, row: 2 * level[0])
    monkeypatch.setattr(side, "knn_pass", lambda s, k: (None, [level[0]] * 50))
    monkeypatch.setattr(side, "settle", lambda s: None)
    for w, at in enumerate((2.0, 3.2)):
        level[0] = at
        side.singles(None, w)
        side.idle(None, 1)
        side.add("reads under one writer", {"ms": [at] * 100, "errors": w + 1})
    for name, mean in (("single writes", 2.6), ("single sets", 5.2), ("idle", 2.6)):
        row = side.m[name]
        assert row["p99"] == pytest.approx(mean) and len(row["blocks"]) == 2, name
    assert side.m["idle"]["n"] == 100
    reads = check.windows({"candidate": side}, 10.0)  # an interval of 10 ms: no read held
    row = side.m["reads under one writer"]
    assert row["p999"] == pytest.approx(2.6) and row["raw p99"] == pytest.approx(2.6)
    assert (row["n"], row["errors"], row["omitted"], row["longest"]) == (200, 3, 0, 3.2)
    assert len(row["blocks"]) == 2 and reads["candidate-reads-under-one-writer-2"][0] == 3.2


def test_a_window_with_one_stall_reads_as_the_stall():
    """Constraint 17 at 1M on today's engine: about 5,900 quick reads and one held for 58.8 s.
    Read as one sample in 5,900 its p99.9 is the quick reads'; with the omitted reads it is the
    stall's, and the reads alone stay beside it."""
    window = check.window({"ms": [0.55] * 5_900 + [58_800.0], "errors": 0}, 1.0)
    assert window["n"] == 5_901 and window["omitted"] == 58_799
    assert window["p999"] > 50_000 and window["p50"] > 20_000
    assert window["raw p999"] < 1 and window["longest"] == 58_800.0


def test_both_sides_count_omitted_reads_at_one_interval_from_their_idle_p99():
    def load(errors):
        return {"reads during load": {"blocks": [{"ms": [0.5, 3.0], "errors": errors}]}}

    c = side({}, idle={"p99": 0.61}, **load(0))
    b = side({}, idle={"p99": 0.48}, **load(1))
    reads = check.windows({"candidate": c, "baseline": b}, 0.5)
    assert c.m["read interval ms"] == b.m["read interval ms"] == 1.0  # 0.61 rounded up to 0.5s
    assert c.m["reads during load"]["omitted"] == b.m["reads during load"]["omitted"] == 2
    assert b.m["reads during load"]["errors"] == 1
    assert all("ms" not in x for x in c.m["reads during load"]["blocks"])
    assert reads["candidate-reads-during-load-1"].tolist() == [0.5, 3.0]
    assert check.read_interval({"idle": {"p99": 1.01}}, {}, 0.5) == 1.5
    assert check.read_interval({}, {}, 0.5) is None


def test_target_5_floors_are_the_larger_of_five_percent_and_the_absolute_floor():
    p = plan()

    def status(c, b):
        rows = check.judge(
            p,
            full_side(**{"reads during load": {"p99": c, "p999": c}}),
            full_side(**{"reads during load": {"p99": b, "p999": b}}),
        )
        # p99, then p99.9
        return [f["status"] for f in rows if f["name"].startswith("Target 5 KNN p99")]

    assert status(1.15, 1.0) == ["ok", "ok"]  # 0.15 ms: under both 0.2 and 0.5
    assert status(1.3, 1.0) == ["regression", "ok"]
    assert status(490.0, 480.0) == ["ok", "ok"]  # 2% of 480 ms: noise
    assert status(510.0, 480.0) == ["regression", "regression"]  # past 24 ms
    assert check.load_floor(None, 0.2, 0.05) == 0.2


def test_every_read_window_reports_its_reads_alone():
    window = {"n": 9, "errors": 0, "raw p99": 1.0, "raw p999": 2.0, "longest": 3.0}
    every = {name: window for name in check.WINDOWS}
    rows = [
        f
        for f in check.judge(plan(), side({}, **every), side({}, **every))
        if f["name"].startswith("KNN ") and "(reported)" in f["name"]
    ]
    assert len(rows) == 4 * len(check.WINDOWS) and {f["status"] for f in rows} == {"info"}
    assert {f["metric"] for f in rows} == {"p99_ms", "p999_ms", "max_ms", "count"}


def test_a_failed_or_missing_read_window_is_a_regression():
    p = plan()

    def status(**windows):
        (row,) = [
            f
            for f in check.judge(p, side({}, **windows), side({}))
            if f["name"].startswith("KNN reads")
        ]
        return row["status"]

    good = {"n": 9, "errors": 0}
    names = ("reads during load", "reads under one writer", "reads during big write")
    every = dict.fromkeys(names, good)
    assert status(**every) == "info"
    for name in names:  # one change at a time, from three good windows
        assert status(**{**every, name: {"n": 9, "errors": 1}}) == "regression"
        assert status(**{**every, name: {"n": 0, "errors": 0}}) == "regression"
        assert status(**{k: v for k, v in every.items() if k != name}) == "regression"


class Queue:
    """A reader process's queue, with what it put already in it."""

    def __init__(self, reply):
        self.reply = reply

    def get(self, timeout):
        return self.reply


def test_a_read_window_counts_the_reads_in_flight_inside_it():
    """A read held across the window's start counts, as does one still running at its end."""
    starts = [5.0, 9.0, 15.0, 19.9, 20.5]
    ms = [6000.0, 500.0, 1.0, 3000.0, 1.0]  # ends 11, 9.5, 15.001, 22.9, 20.501
    errors = [(5.0, 12.0), (8.0, 9.0), (21.0, 22.0)]
    me = SimpleNamespace(
        stop=SimpleNamespace(set=lambda: None),
        proc=SimpleNamespace(join=lambda t: None),
        out=Queue((starts, ms, errors)),
    )
    reads = check.Reader.during(me, 10.0, 20.0)
    assert sorted(reads["ms"]) == [1.0, 3000.0, 6000.0] and reads["errors"] == 1
    window = check.window(reads, None)  # no interval: no read stands for another
    assert window["n"] == 3 and window["longest"] == 6000.0 and window["omitted"] == 0


def test_a_sparse_cell_writes_exactly_its_vectors(monkeypatch):
    sent = []
    server = SimpleNamespace(query=lambda text: sent.append(text), stop=lambda: None)
    me = SimpleNamespace(
        plan=SimpleNamespace(n=2500, all=np.zeros((3000, 2), dtype=np.float32)),
        server=lambda name: server,
        index=lambda: "INDEX",
        settle=lambda s: 0,
        m={},
    )
    monkeypatch.setattr(check, "vec", lambda row: "v")
    check.Side.sparse(me)
    batches = [t.split("vs=[", 1)[1].split("]", 1)[0].count("v") for t in sent if "vs=[" in t]
    assert sum(batches) == 2 * 25 and me.m["sparse vectors"] == 25  # with and without the index


def test_an_rss_sampler_that_stopped_early_fails_the_phase(monkeypatch):
    samples = iter([(0.0, 100), (0.0, 120)])

    def sample(r):
        try:
            return next(samples)
        except StopIteration:
            raise check.redis.ConnectionError("gone") from None

    monkeypatch.setattr(check, "sample", sample)
    monkeypatch.setattr(check, "client", lambda port: SimpleNamespace(close=lambda: None))
    with pytest.raises(RuntimeError, match="stopped early"), check.PeakRss(0) as peak:
        peak.thread.join(5)
    samples = iter([(0.0, 100)] + [(0.0, 130)] * 1000)
    with check.PeakRss(0) as peak:
        time.sleep(0.3)
    assert peak.peak == 130


def test_an_invalid_baseline_window_leaves_target_2_and_constraint_17_unjudged():
    p = plan()
    few = {"vector_merge_publish": 2, "vector_seal": 2, "vector_write_wait": 0}
    c = side(
        {}, **{"reads under one writer": {"p999": 99.0}, "reads during big write": {"p999": 99.0}}
    )
    b = side({}, **{"one writer": {"stats": few}, "reads under one writer": {"p999": 1.0}})
    rows = [
        f
        for f in check.judge(p, c, b)
        if f["name"].startswith(("Target 2 KNN p99.9", "Constraint 17"))
    ]
    assert len(rows) == 2 and {f["status"] for f in rows} == {"info"}
    assert all("not the target's load" in f["name"] for f in rows)


def test_target_2s_p999_is_not_judged_on_a_window_that_is_not_its_load():
    p = plan()
    few = {"vector_merge_publish": 2, "vector_seal": 2, "vector_write_wait": 0}
    c = side({}, **{"one writer": {"stats": few}, "reads under one writer": {"p999": 99.0}})
    b = side({}, **{"reads under one writer": {"p999": 1.0}})
    (row,) = [f for f in check.judge(p, c, b) if f["name"].startswith("Target 2 KNN p99.9")]
    assert row["status"] == "info" and "not the target's load" in row["name"]


def test_the_load_invariant_covers_both_loads():
    assert check.loads({"load count": 1, "load count loaded": 0}) == 0
    assert check.loads({"load count": 0}) == 0
    assert check.loads({"load count": 1}) is None  # the second load never checked
    assert check.loads({"load count": 1, "load count loaded": 1}) == 1
    assert check.loads({}) is None


def test_a_writer_that_falls_behind_sends_fewer_and_stops_at_the_window(monkeypatch):
    clock = Clock()
    me = SimpleNamespace(p=check.Params())

    def slow(s, row):  # each write takes 4 ms: half the rate of 500 a second
        clock.now += 0.004
        return 4.0

    me.write_one = slow
    monkeypatch.setattr(check, "time", clock)
    ms = check.Side.paced(me, None, range(1000), rate=500.0, until=1.0)
    assert len(ms) == 250 and clock.now < 1.01


def test_a_writer_short_of_its_rate_leaves_target_2_and_constraint_17_unjudged():
    p = plan()
    slow = {"one writer": {"rate": 0.94 * p.params.write_rate, "stats": None}}  # past the slack

    def statuses(c, b):
        names = ("Target 2 KNN p99.9", "Constraint 17")
        return {
            f["name"].split(" KNN")[0]: f["status"]
            for f in check.judge(p, c, b)
            if f["name"].startswith(names)
        }

    reads = {"reads under one writer": {"p999": 10.0}, "reads during big write": {"p999": 99.0}}
    assert statuses(full_side(**reads), full_side(**reads)) == {
        "Target 2": "ok",
        "Constraint 17": "regression",
    }
    assert statuses(full_side(**reads, **slow), full_side(**reads)) == {
        "Target 2": "info",
        "Constraint 17": "regression",
    }
    assert statuses(full_side(**reads), full_side(**reads, **slow)) == {
        "Target 2": "info",
        "Constraint 17": "info",
    }


def test_a_download_takes_the_cached_name_only_when_it_matches_the_pin(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"pinned bytes")
    (tmp_path / "y.bin").write_bytes(b"pinned bytes")
    good = data.File((tmp_path / "x.bin").as_uri(), 12, hashlib.sha256(b"pinned bytes").hexdigest())
    wrong = data.File((tmp_path / "y.bin").as_uri(), 12, "0" * 64)
    cache = tmp_path / "cache"
    with pytest.raises(data.DataError, match="pinned"):
        data.fetch(wrong, cache)
    assert sorted(p.name for p in cache.iterdir()) == []  # nothing cached, no .part left
    (cache / "x.bin").write_bytes(b"stale bytes!")  # a bad cached file is fetched again
    assert data.fetch(good, cache).read_bytes() == b"pinned bytes"
    assert sorted(p.name for p in cache.iterdir()) == ["x.bin"]


def test_a_download_stops_one_byte_past_the_pinned_size(tmp_path, monkeypatch):
    """A server that sends more than the pinned file, here without end, fails the pin after
    one byte more, without filling the disk."""
    sent = []

    class Endless:
        def read(self, n):
            assert sum(sent) < 1_000, "read past the pin"
            sent.append(n)
            return b"x" * n

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: Endless())
    pin = data.File("https://example.invalid/f.bin", 7, hashlib.sha256(b"vectors").hexdigest())
    with pytest.raises(data.DataError, match="8 B sha256"):
        data.fetch(pin, tmp_path / "cache")
    assert sum(sent) == 8 and list((tmp_path / "cache").iterdir()) == []


def test_every_dataset_comes_over_https_and_sift_from_falkordbs_bucket():
    """SIFT's publisher serves it over plain FTP only; Cohere's copy stays with its publisher."""
    urls = [f.url for d in data.DATASETS.values() for f in d.files]
    assert len(urls) == 3 and all(u.startswith("https://") for u in urls)
    assert data.DATASETS["sift"].files[0].url == data.BUCKET_URL + "sift.tar.gz"
    assert data.BUCKET_URL.startswith("https://storage.googleapis.com/falkordb-benchmark-")
    assert all(f.url.startswith(data.COHERE_URL) for f in data.DATASETS["cohere"].files)


def test_a_sparse_cell_with_no_vectors_has_no_per_vector_value():
    p = plan()
    empty = {"rss sparse no index": 0, "rss sparse index": 4096, "sparse vectors": 0}
    (row,) = [
        f
        for f in check.judge(p, side({}, **empty), side({}, **empty))
        if f["name"].startswith("Target 4 memory per vector, 1 vector per")
    ]
    assert row["status"] == "info" and row["candidate"] is None


def test_an_error_inside_a_graph_reply_is_a_failed_query(monkeypatch):
    failed = check.redis.ResponseError("Query timed out")
    replies = iter([[["x"], [[1]], ["stats"]], [["x"], [[1]], failed], [["x"], [[1]], ["stats"]]])
    fake = SimpleNamespace(execute_command=lambda *args: next(replies))
    server = SimpleNamespace(r=fake)
    assert check.Server.query(server, "MATCH (n) RETURN n") == [[1]]
    with pytest.raises(check.redis.ResponseError, match="timed out"):
        check.Server.query(server, "MATCH (n) RETURN n")

    # the reader counts it as a failed read, not a read
    replies = iter([[["x"], [], ["stats"]], [["x"], [], failed], [["x"], [], ["stats"]]])
    monkeypatch.setattr(check, "client", lambda port: fake)
    calls, out = iter([False, False, True]), []
    stop = SimpleNamespace(is_set=lambda: next(calls))
    check._reader(0, ["KNN"], stop, SimpleNamespace(put=out.append))
    starts, ms, errors = out[1]
    assert out[0] == "reading" and len(starts) == len(ms) == 1 and len(errors) == 1


def test_cpu_steal_is_read_for_the_server_cpus_only():
    stat = (
        "cpu  100 0 50 800 10 0 5 40 0 0\n"
        "cpu0 10 0 5 80 1 0 1 3 0 0\n"
        "cpu1 20 0 5 70 1 0 1 7 0 0\n"
        "cpu2 70 0 40 650 8 0 3 30 0 0\n"
        "intr 12345\n"
    )
    assert check.steal_ticks(stat, [0, 1]) == (10, 100 + 104)
    assert check.steal_ticks(stat, []) == (40, 1005)  # no CPUs named: the all-CPU line
    assert check.steal_ticks(stat, [7]) is None and check.steal_ticks(None, [0]) is None
    assert check.steal_share((10, 200), (40, 300)) == 0.3
    assert check.steal_share(None, (40, 300)) is None and check.steal_share((1, 5), (1, 5)) is None


class Controls:
    """A control whose runs take these (scan, gather) ms, in order."""

    work, pinned = (3, 7), [11]

    def __init__(self, *halves):
        self.halves = iter(halves)

    def run(self):
        return next(self.halves)


def test_each_block_keeps_the_mean_of_the_two_controls_beside_it(monkeypatch):
    monkeypatch.setattr(check, "stat_now", lambda cpus: None)
    blocks = check.Blocks(None, [], 5)
    # drifting 2% a block: scans 1 ms a block, gathers 1 ms
    blocks.control = Controls((60.0, 40.0), (61.0, 41.0), (62.0, 42.0), (63.0, 43.0), (64.0, 44.0))
    a, b, ran = side({}), side({}), []
    steps = [(x, "w", lambda x=x: ran.append(x)) for x in check.order(a, b, "ABBA")]
    blocks.group("writer", steps)
    assert ran == [a, b, b, a]
    assert a.m["control"]["w"] == [101.0, 107.0] and b.m["control"]["w"] == [103.0, 105.0]
    assert a.m["control scan"]["w"] == [60.5, 63.5] and b.m["control scan"]["w"] == [61.5, 62.5]
    assert a.m["control gather"]["w"] == [40.5, 43.5] and b.m["control gather"]["w"] == [41.5, 42.5]
    assert blocks.report["groups"]["writer"] == [100.0, 102.0, 104.0, 106.0, 108.0]
    assert blocks.report["halves"]["writer"][1] == [61.0, 41.0]
    assert check.drift(a.m["control"]["w"], b.m["control"]["w"]) == 0.0  # linear: cancelled
    assert a.m["steal"]["w"] == [None, None]


def test_the_controls_first_run_is_dropped_and_its_sigma_taken_from_the_rest():
    runs = [(150.0, 50.0), (60.0, 40.0), (61.0, 41.0), (59.0, 39.0)]  # the first one cold
    blocks = check.Blocks(Controls(*runs), [11], 3, warmups=1)
    report = blocks.report
    assert report["warmups"] == [200.0] and report["repeats"] == [100.0, 102.0, 98.0]
    assert report["repeat_halves"] == [[60.0, 40.0], [61.0, 41.0], [59.0, 39.0]]
    assert report["sigma"] == pytest.approx(0.02)  # sd 2 over the mean 100
    assert report["work"] == [3, 7] and report["pinned"] == [11]
    assert check.sigma([100.0]) is None


def test_target_5s_flag_widens_to_two_standard_errors_of_the_loads_drift():
    p = check.Params()
    assert check.load_flag(p, None) == 0.025
    assert check.load_flag(p, 0.0147) == 0.025  # run 50342249493's last four: 1.79% is under it
    assert check.load_flag(p, 0.03) == pytest.approx(2 * 0.61 * 0.03)


def test_an_a_b_b_a_drift_has_a_standard_error_of_0_61_control_sigma(monkeypatch):
    """The 0.61 in Target 5's flag, from Blocks and drift: five controls of independent noise."""
    monkeypatch.setattr(check, "stat_now", lambda cpus: None)
    sd, trials = 0.02, 4000
    noise = np.random.default_rng(0).normal(1.0, sd, (trials, 5))
    drifts = []
    for row in noise:
        blocks = check.Blocks(None, [], 0)
        blocks.control = Controls(*((x * 100.0, 0.0) for x in row))
        a, b = side({}), side({})
        blocks.group("loads", [(x, "loads", lambda: None) for x in check.order(a, b, "ABBA")])
        drifts.append(check.drift(a.m["control"]["loads"], b.m["control"]["loads"]))
    assert np.std(drifts) / sd == pytest.approx(check.Params().abba_se, rel=0.05)


def test_a_run_gives_the_controls_sigma_to_the_judge_and_the_summary(monkeypatch, tmp_path):
    """main's wiring: the control on the last server CPU, its warm-up dropped, the sigma of the
    rest to judge (Target 5's flag) and to the summary."""
    monkeypatch.setenv("PERF_SERVER_CPUS", "0-3,8-11")
    monkeypatch.delenv("PERF_CLIENT_CPUS", raising=False)
    monkeypatch.setattr(check.kit, "machine", lambda: {"type": "n4-standard-16"})
    monkeypatch.setattr(check.kit, "pull", lambda image: None)
    monkeypatch.setattr(check.kit, "remove_labelled", lambda label: None)
    monkeypatch.setattr(check.data, "load", lambda name, cache: plan().vectors)
    monkeypatch.setattr(
        check, "Side", lambda which, image, *rest: SimpleNamespace(image=image, m={}, hits={})
    )
    monkeypatch.setattr(check, "alternated", lambda plan, a, b, blocks: None)
    on, judged = [], []
    monkeypatch.setattr(check, "judge", lambda plan, c, b, targets, sd: judged.append(sd) or [])
    runs = [(150.0, 50.0), (60.0, 40.0), (61.0, 41.0), (59.0, 39.0), (60.0, 40.0), (60.0, 40.0)]

    class Control(Controls):
        def __init__(self, dim, seconds, size, cpu):
            on.append(cpu)
            super().__init__(*runs)

        def close(self):
            pass

    monkeypatch.setattr(check, "Control", Control)
    image = "ghcr.io/falkordb/falkordb-server@sha256:" + "a" * 64
    release = "falkordb/falkordb-server@" + check.TARGETS_DIGEST
    args = ["--check", "vector-sift-l2", "--vectors", "1000", "--mode", "nightly"]
    args += ["--candidate", image, "--baseline", release, "--out", str(tmp_path)]
    assert check.main([*args, "--cache", str(tmp_path / "cache")]) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["error"] is None and on == [11]
    assert judged == [pytest.approx(math.sqrt(2) / 100)]  # 100, 102, 98, 100, 100: the warm-up out
    assert "σ 1.41% over 5 after a warm-up, Target 5's flag 2.5%" in result["summary"]
    report = json.loads((tmp_path / "raw" / "measures.json").read_text())["control"]
    assert report["warmups"] == [200.0] and report["pinned"] == [11]


def test_the_targets_are_judged_against_v6_4_1_by_its_digest(monkeypatch, tmp_path):
    """The baseline moved from v6.4.0 to v6.4.1 (2026-12-28): v6.4.1's image index digest makes
    the rows #4030's targets, and v6.4.0's, like any other image, a regression check."""
    monkeypatch.setattr(check.kit, "machine", lambda: {"type": "n4-standard-16"})
    monkeypatch.setattr(check.kit, "pull", lambda image: None)
    monkeypatch.setattr(check.kit, "remove_labelled", lambda label: None)
    monkeypatch.setattr(check.data, "load", lambda name, cache: plan().vectors)
    monkeypatch.setattr(
        check, "Side", lambda which, image, *rest: SimpleNamespace(image=image, m={}, hits={})
    )
    monkeypatch.setattr(check, "alternated", lambda plan, a, b, blocks: None)
    judged = []
    monkeypatch.setattr(
        check, "judge", lambda plan, c, b, targets, sd: judged.append(targets) or []
    )

    class Control(Controls):
        def __init__(self, dim, seconds, size, cpu):
            super().__init__(*[(60.0, 40.0)] * 6)

        def close(self):
            pass

    monkeypatch.setattr(check, "Control", Control)
    assert check.TARGETS_RELEASE == "v6.4.1"
    v641 = "sha256:cb5d1343400c7f1e1241e62f9c7c77a44ed7e7b5a142fd31cee3adbb648c4f7f"
    v640 = "sha256:c8284fd40c7168bd248df89ff18ab405630a91ca0db60fe56882cbd18e88a73d"
    for digest, out in ((v641, tmp_path / "v641"), (v640, tmp_path / "v640")):
        args = ["--check", "vector-sift-l2", "--vectors", "1000", "--mode", "nightly"]
        args += ["--candidate", "ghcr.io/falkordb/falkordb-server@sha256:" + "a" * 64]
        args += ["--baseline", "falkordb/falkordb-server@" + digest, "--out", str(out)]
        assert check.main([*args, "--cache", str(tmp_path / "cache")]) == 0
    summaries = [
        json.loads((tmp_path / d / "result.json").read_text())["summary"] for d in ("v641", "v640")
    ]
    assert judged == [True, False]
    assert summaries[0].endswith("; the targets judged against v6.4.1.")
    assert summaries[1].endswith("; a regression check: baseline not v6.4.1.")


def test_the_control_runs_off_cpu_0s_core():
    assert check.control_cpu(check.cpus("0-3,8-11")) == 11  # n4-standard-16: 3 and 11 one core
    assert check.control_cpu(check.cpus("0,2")) == 2
    assert check.control_cpu([]) is None


def test_drift_the_alternation_did_not_cancel():
    """(cB1 + cB2) / (cA1 + cA2) - 1 over the neighbour means."""
    assert check.drift([101.0, 107.0], [103.0, 105.0]) == 0.0  # a steady drift
    step = [100.0, 100.0, 110.0, 110.0, 110.0]  # one step, inside the first pair
    a, b = (
        [(step[0] + step[1]) / 2, (step[3] + step[4]) / 2],
        [(step[1] + step[2]) / 2, (step[2] + step[3]) / 2],
    )
    assert check.drift(a, b) == pytest.approx((105 + 110) / (100 + 110) - 1)  # 2.4%: left over
    assert check.drift(None, [1.0]) is None and check.drift([1.0], []) is None
    assert check.control({"control": {"x": [1.0, None]}}, "x") is None  # a block with no control
    assert check.control({"control": {"x": [1.0], "y": [2.0]}}, "x", "y") == [1.0, 2.0]
    assert check.spread([100.0, 101.0, 99.0, 100.0, 100.5]) == pytest.approx(0.02)


LABELS = ("idle", "loads", "writer", "singles", "big", "own 200k", "own 1M")


def bare(name):
    """A row's name without the note at its end."""
    return re.sub(r" \([^()]*\)$", "", name)


def each(value):
    """One list per block label, each its own."""
    return {label: list(value) for label in LABELS}


def numbers():
    """Every timed row's measure, 1.0 on both sides: each row judged."""
    one = {"p50": 1.0, "p99": 1.0, "p999": 1.0}
    keys = ("idle", "reads during load", "writes of 1000", "single writes", "single sets")
    keys += ("reads under one writer", "own 1M", "own 200k", "own unwind 1M", "own unwind 200k")
    return {k: dict(one) for k in keys}


def test_a_window_whose_drift_passes_half_its_margin_is_not_judged():
    p = plan()

    statuses = {}

    def flagged(drift, labels, side="baseline"):
        """The rows set aside when these labels' controls on this side drift so."""
        m = {w: {"control": each([100.0, 100.0]), **numbers()} for w in ("c", "b")}
        m["c"]["reads during big write"] = {"p999": 1.0}
        for label in labels:
            m["b" if side == "baseline" else "c"]["control"][label] = [100.0 * (1 + drift)] * 2
        found = check.judge(p, full_side(**m["c"]), full_side(**m["b"]))
        statuses.update({bare(f["name"]): f["status"] for f in found})
        return {bare(f["name"]) for f in found if check.DRIFTED in f["name"]}

    idle = {"Target 2 KNN p50, one graph, k 40", "Target 2 KNN p99, one graph, k 40"}
    load5 = {"Target 5 KNN p99 during the load, k 40", "Target 5 KNN p99.9 during the load, k 40"}
    unwind = {"Target 3 write p99, UNWIND of 1,000, during the load"}
    singles = {"Target 3 write p99, one vector CREATE", "Target 3 write p99, one vector SET"}
    writer = {"Target 2 KNN p99.9 under one writer, k 40"}
    own = {
        "Target 3 a write's own cost (p50), one vector, the full load over a fifth of it",
        "Target 3 a write's own cost (p50), UNWIND of 1,000, the full load over a fifth of it",
    }
    c17 = {f for f in flagged(0.11, ["writer"]) if f.startswith("Constraint 17")}
    assert len(c17) == 1
    flagged(0.0, [])
    every = idle | load5 | unwind | singles | writer | own | c17
    assert all(statuses[name] != "info" for name in every)  # all judged, so each can be set aside
    for labels, drift, rows in (
        (["idle"], 0.04, set()),  # under half of 10%
        (["idle"], 0.06, idle),
        (["idle"], -0.06, idle),  # either way
        (["loads"], 0.03, load5),  # Target 5's 2.5%, not the UNWIND's 5%
        (["loads"], -0.03, load5),
        (["loads"], 0.06, load5 | unwind),
        (["singles"], 0.06, singles),
        (["writer"], 0.06, set()),  # a 1.2x bar: 10%
        (["writer"], 0.11, writer | c17),  # Constraint 17's bar is the baseline's writer
        (["big"], 0.11, set()),  # the baseline's big writes judge nothing
        (["big", "singles"], 0.02, set()),
    ):
        assert flagged(drift, labels) == rows, (labels, drift)
    assert flagged(0.13, ["big"], "candidate") == c17  # 100/113: the baseline 11.5% faster
    assert flagged(0.06, ["own 1M"], "candidate") == own  # the candidate's 1M over its 200k
    assert flagged(0.06, ["own 1M"]) == set()  # the baseline's own cost is not judged
    halves = {"control scan": each([0.6]), "control gather": each([0.4])}
    found = check.judge(p, full_side(**{"control": each([1.0]), **halves}), full_side())
    controls = [f for f in found if f["name"].startswith("Control beside")]
    steal = [f for f in found if f["name"].startswith("CPU steal")]
    split = {f["name"]: f for f in found if f["name"].startswith("Control's")}
    assert len(controls) == len(steal) == 6 and len(split) == 12
    assert {f["metric"] for f in controls + list(split.values())} == {"control_ms"}
    assert {f["metric"] for f in steal} == {"steal_share"}
    assert {f["status"] for f in steal + controls + list(split.values())} == {"info"}
    scan = split["Control's scan half beside the blocks, KNN on one graph (reported)"]
    gather = split["Control's gather half beside the blocks, KNN on one graph (reported)"]
    assert (scan["candidate"], gather["candidate"], scan["baseline"]) == (0.6, 0.4, None)


def test_a_window_whose_own_blocks_disagree_past_its_margin_is_not_judged():
    """Run 52333036541: the baseline's two loads took 647 and 543 s, its controls 2.4% apart. A
    side's own blocks of a window apart by more than the bar's whole margin, as measured and
    against the control beside each, set its rows aside. A steady drift moves the blocks and the
    control together, and the control's own noise leaves the blocks together: both stay judged."""
    p = plan()
    reported = {}

    def apart(label, key, values, side="b", beside=None, blocks=None):
        """The rows set aside where this side's blocks of `label` read `values`, beside these
        controls ({side: [one per block]}, 100 each by default)."""
        m = {w: {"control": each([100.0, 100.0]), **numbers()} for w in ("c", "b")}
        m["c"]["reads during big write"] = {"p999": 1.0}
        m[side]["control"][label] = [100.0] * len(values)
        for w, controls in (beside or {}).items():
            m[w]["control"][label] = list(controls)
        if key == "load s":
            m[side]["load s"] = values
        else:
            q = check.BLOCK_MEASURES[label][1]
            parts = blocks or [{q: v} for v in values]
            m[side][key] = {**m[side].get(key, {}), "blocks": parts}
        found = check.judge(p, full_side(**m["c"]), full_side(**m["b"]))
        reported.update({f["name"]: f for f in found if f["metric"] == "spread_share"})
        reported["summary"] = check.summary(p, {}, found, True)
        assert not [f for f in found if check.DRIFTED in f["name"]]  # each case: no drift
        return {bare(f["name"]) for f in found if check.UNSETTLED in f["name"]}

    idle = {"Target 2 KNN p50, one graph, k 40", "Target 2 KNN p99, one graph, k 40"}
    load5 = {"Target 5 KNN p99 during the load, k 40", "Target 5 KNN p99.9 during the load, k 40"}
    unwind = {"Target 3 write p99, UNWIND of 1,000, during the load"}
    singles = {"Target 3 write p99, one vector CREATE", "Target 3 write p99, one vector SET"}
    writer = {"Target 2 KNN p99.9 under one writer, k 40"}
    c17 = {f"Constraint 17 KNN p99.9 during a {p.big:,}-vector write (bar: Target 2's), k 40"}
    own = {
        "Target 3 a write's own cost (p50), one vector, the full load over a fifth of it",
        "Target 3 a write's own cost (p50), UNWIND of 1,000, the full load over a fifth of it",
    }
    run = {"c": [19_572.0, 18_679.2], "b": [19_667.2, 19_209.3]}  # run 52333036541's loads
    assert apart("loads", "load s", [646.9, 542.6], beside=run) == load5 | unwind
    summary = reported.pop("summary")
    assert "3 not judged (blocks apart)" in summary
    loads = reported["Own blocks' spread, the four loads (reported)"]
    assert loads["baseline"] == pytest.approx(646.9 / 542.6 / (19_667.2 / 19_209.3) - 1, rel=1e-5)
    assert loads["candidate"] is None
    assert apart("loads", "load s", [547.9, 527.6], "c", beside=run) == set()  # 0.9% beside it
    assert apart("loads", "load s", [100.0, 106.0]) == load5  # past 5%, not the UNWIND's 10%
    trend = {"c": [100.0, 106.0], "b": [102.0, 104.0]}  # 2% a load, A B B A: no drift left
    assert apart("loads", "load s", [100.0, 106.0], "c", beside=trend) == set()
    noise = {"c": [107.5, 107.5], "b": [100.0, 115.0]}  # the control's own noise alone
    assert apart("loads", "load s", [100.0, 100.0], beside=noise) == set()
    assert apart("idle", "idle", [1.0, 1.0, 1.11, 1.0]) == idle  # past a 1.1x bar's 10%
    assert apart("idle", "idle", [1.0, 1.0, 1.09, 1.0]) == set()
    steady = [1.0, 1.045, 1.06, 1.105]  # the candidate's blocks 0, 3, 4, 7 at 1.5% a block
    trend = {"c": [100 * x for x in steady], "b": [101.5, 103.0, 107.5, 109.0]}  # 1, 2, 5, 6
    assert apart("idle", "idle", steady, "c", beside=trend) == set()
    assert apart("writer", "reads under one writer", [1.0, 1.19]) == set()  # a 1.2x bar: 20%
    assert apart("writer", "reads under one writer", [1.0, 1.21]) == writer | c17
    assert apart("singles", "single writes", [1.11, 1.0]) == singles  # either way
    assert apart("big", "reads during big write", [1.0, 1.21], "c") == c17
    stalls = [{"p50": 26_451.0, "raw p50": 1.0}, {"p50": 20_551.0, "raw p50": 1.0}]
    assert apart("big", "reads during big write", [1.0, 1.0], "c", blocks=stalls) == set()
    assert apart("own 1M", "own 1M", [1.0, 1.11], "c") == own
    assert apart("idle", "idle", [1.0]) == set()  # one block: no spread
    assert apart("idle", "idle", [1.0, 1.2], beside={"b": [100.0]}) == set()  # no control each
    reported.pop("summary")
    assert len(reported) == 6 and {f["status"] for f in reported.values()} == {"info"}
    window = check.window({"ms": [0.55] * 5_900 + [58_800.0], "errors": 0}, 1.0)
    assert window["p50"] > 20_000 and window["raw p50"] == 0.55  # the reads' own median


def test_target_5s_flag_takes_the_controls_own_sigma():
    p = plan()

    def flagged(drift, sd):
        m = {w: {"control": each([100.0, 100.0]), **numbers()} for w in ("c", "b")}
        m["b"]["control"]["loads"] = [100.0 * (1 + drift)] * 2
        found = check.judge(p, full_side(**m["c"]), full_side(**m["b"]), True, sd)
        return {bare(f["name"]) for f in found if check.DRIFTED in f["name"]}

    load5 = {"Target 5 KNN p99 during the load, k 40", "Target 5 KNN p99.9 during the load, k 40"}
    assert flagged(0.03, None) == flagged(0.03, 0.01) == load5  # 1.22% under 2.5%
    assert flagged(0.03, 0.03) == set()  # 3.66%
    assert flagged(0.04, 0.03) == load5


def test_the_control_halves_are_reported_not_judged():
    """A half that drifts with the whole control steady sets no row aside."""
    p = plan()
    m = {w: {"control": each([100.0, 100.0]), **numbers()} for w in ("c", "b")}
    m["c"]["control scan"], m["b"]["control scan"] = each([50.0]), each([80.0])
    m["c"]["control gather"], m["b"]["control gather"] = each([50.0]), each([20.0])
    found = check.judge(p, full_side(**m["c"]), full_side(**m["b"]))
    assert not [f for f in found if check.DRIFTED in f["name"]]
    split = [f for f in found if f["name"].startswith("Control's")]
    assert {f["status"] for f in split} == {"info"} and len(split) == 12


def test_rows_set_aside_for_drift_come_first_of_the_info_rows_and_are_counted(monkeypatch):
    monkeypatch.setattr(check.kit, "machine", lambda: {"type": "n4-standard-16"})
    p = plan()
    m = {w: {"control": each([100.0, 100.0]), **numbers()} for w in ("c", "b")}
    m["b"]["control"]["idle"] = [106.0, 106.0]
    m["b"]["load s"] = [646.9, 542.6]  # the loads' own blocks apart: three more rows set aside
    for x in ("steal", "control"):  # near-zero steal: ratios far from 1
        m["c"].setdefault(x, {})
    m["c"]["steal"] = each([0.003])
    m["b"]["steal"] = each([0.001])
    found = check.judge(p, full_side(**m["c"]), full_side(**m["b"]))
    kept = check.kit.select(check.rank(found))
    names = [f["name"] for f in kept]
    assert sum(check.DRIFTED in n for n in names) == 2  # both of Target 2's rows survive the cut
    assert sum(check.UNSETTLED in n for n in names) == 3  # and the loads' three
    info = [f for f in check.rank(found) if f["status"] == "info"]
    assert all(check.DRIFTED in f["name"] or check.UNSETTLED in f["name"] for f in info[:5])
    assert info[-1]["metric"] in ("control_ms", "steal_share", "spread_share")
    assert "2 not judged (drift), 3 not judged (blocks apart)" in check.summary(p, {}, found, True)


def test_counters_count_in_every_window_of_a_side():
    ok = {"vector_merge_publish": 3, "vector_seal": 3, "vector_write_wait": 0}
    assert check.waited([ok, ok], 3) == 1
    assert check.waited([ok, {**ok, "vector_write_wait": 1}], 3) == 0
    assert check.waited([ok, None], 3) is None and check.waited([], 3) is None


def test_the_summary_gives_the_controls_sigma_and_target_5s_flag(monkeypatch):
    monkeypatch.setattr(check.kit, "machine", lambda: {"type": "n4-standard-16"})
    p = plan()
    quiet = {"repeats": [20000.0, 20100.0], "sigma": 0.005, "warmups": [21000.0]}
    text = check.summary(p, {}, [], True, quiet)
    assert "A B B A on one VM" in text
    assert "control 20.1 s, σ 0.50% over 2 after a warm-up, Target 5's flag 2.5%" in text
    loud = {"repeats": [20000.0, 20400.0], "sigma": 0.03, "warmups": []}
    assert "σ 3.00% over 2, Target 5's flag 3.7%" in check.summary(p, {}, [], True, loud)


def test_the_longest_summary_fits_the_contracts_limit(monkeypatch):
    """At 1M with every clause and wide numbers, the interval at the end is not cut."""
    monkeypatch.setattr(check.kit, "machine", lambda: {"type": "n4-standard-16"})
    p = plan()
    p.n, p.vectors.queries = 1_000_000, np.zeros((10_000, 4), dtype=np.float32)
    idle = [{"p99": 123.45}, {"p99": 1234.56}]
    sides = {
        w: SimpleNamespace(m={"idle": {"blocks": idle}, "read interval ms": 12.5})
        for w in check.kit.SIDES
    }
    found = [{"status": "ok", "name": "x", check.BAR: 0.00123}] * 99
    found += [{"status": "info", "name": f"x ({check.DRIFTED})"}] * 99
    loud = {"repeats": [123456.0] * 5, "sigma": 0.1234, "warmups": [1.0]}
    for targets in (True, False):
        text = check.summary(p, sides, found, targets, loud)
        assert len(text) <= check.kit.SUMMARY_LIMIT, len(text)
        assert "every 12.5 ms" in text and "Target 5's flag 15.1%" in text
        assert "idle KNN p99 per block: candidate 123.45-1234.56 ms" in text


class Conn:
    """The control's end of its pipe: these asks, then the stop."""

    def __init__(self, *asks):
        self.asks, self.sent = [*asks, None], []

    def recv(self):
        return self.asks.pop(0)

    def send(self, value):
        self.sent.append(value)


def test_the_control_pins_itself_to_one_server_cpu_and_times_its_work(monkeypatch):
    pinned = []
    monkeypatch.setattr(
        check.os, "sched_setaffinity", lambda pid, cpus: pinned.append(cpus), raising=False
    )
    monkeypatch.setattr(check.os, "sched_getaffinity", lambda pid: {3}, raising=False)
    conn = Conn((1, 0), (0, 50_000), (2, 300))
    check._control(conn, 128, 1 << 20, 3)
    assert pinned == [[3]] and conn.sent[0] == ("ready", [3])
    halves = conn.sent[1:]  # (scan s, gather s) for each ask
    assert len(halves) == 3 and all(len(h) == 2 and min(h) >= 0 for h in halves)
    assert halves[0][0] > 0 and halves[1][1] > 0 and min(halves[2]) > 0
    # no gathers, no scans: next to nothing beside the other half
    assert halves[0][1] < halves[0][0] / 10 and halves[1][0] < halves[1][1] / 10


def test_the_scan_reads_every_row_and_the_gathers_the_order_given():
    x = np.arange(24, dtype=np.float32).reshape(6, 4)
    q, buf = np.zeros(4, dtype=np.float32), np.empty((4, 4), dtype=np.float32)
    assert check.scan(x, q, buf) == float((x.astype(np.float64) ** 2).sum())  # across two chunks
    order = np.array([5, 0, 3, 1, 4, 2])
    assert check.gather(x, order, 8, buf) == float(x[[5, 0, 3, 1, 4, 2, 5, 0], 0].sum())


class Sides(SimpleNamespace):
    """A side that records its steps."""

    def __getattr__(self, name):
        def step(*args):
            shown = [
                a if isinstance(a, int | str) else "keep" if isinstance(a, dict) else "x"
                for a in args
            ]
            self.log.append((self.which, name, *shown))
            if name == "load_window" and args[0] is not None:
                args[0][self.which] = SimpleNamespace(
                    stop=lambda: self.log.append((self.which, "stop"))
                )
            if name == "small":
                return SimpleNamespace(stop=lambda: self.log.append((self.which, "stop 200k")))
            if name == "warm":
                self.m["warm pass s"] = 1.0
            return None

        return step


def test_the_windows_alternate_a_b_b_a_and_each_side_writes_the_same_rounds(monkeypatch):
    monkeypatch.setattr(check, "unwind", lambda rows, vectors: f"rows from {rows[0]}")
    log, groups = [], []
    a = Sides(which="candidate", log=log, m={})
    b = Sides(which="baseline", log=log, m={})
    blocks = SimpleNamespace(
        group=lambda name, steps: groups.append(name) or [f() for _, _, f in steps]
    )
    check.alternated(plan(), a, b, blocks)
    assert groups == ["loads", "idle", "own candidate", "own baseline", "writer", "singles", "big"]
    steps = [entry[:2] for entry in log]
    loads = [e for e in log if e[1] == "load_window"]
    assert loads == [  # each side once alone, once beside the baseline's first, still up
        ("candidate", "load_window", "x", False),
        ("baseline", "load_window", "keep", False),
        ("baseline", "load_window", "x", True),
        ("candidate", "load_window", "keep", False),
    ]
    p = plan()
    big = [(e[0], e[-1]) for e in log if e[1] == "big_write"]
    texts = [f"rows from {p.big_rows(w)[0]}" for w in (0, 0, 1, 1)]
    assert big == list(zip(("candidate", "baseline", "baseline", "candidate"), texts, strict=True))
    assert texts[0] != texts[2]
    idle = [w for w, step in steps if step == "idle"]
    assert idle == ["candidate", "baseline", "baseline", "candidate"] * 2
    for name in ("writer", "singles"):
        assert [(e[0], e[-1]) for e in log if e[1] == name] == [
            ("candidate", 0),
            ("baseline", 0),
            ("baseline", 1),
            ("candidate", 1),
        ]
    own = [(e[0], e[3], e[4]) for e in log if e[1] == "own_block"]
    halves = [("200k", 0), ("1M", 0), ("1M", 1), ("200k", 1)]  # A B B A: 200k, 1M, 1M, 200k
    assert own == [(w, *h) for w in ("candidate", "baseline") for h in halves]
    built, deletes, sparse = (
        [w for w, s in steps if s == name] for name in ("built", "deletes", "sparse")
    )
    assert built == deletes == sparse == ["candidate", "baseline"]  # one side at a time
    assert steps.index(("candidate", "stop")) > steps.index(("candidate", "big_write"))
    assert steps[-2:] == [("candidate", "sparse"), ("baseline", "sparse")]


def test_a_control_calibrates_once_and_keeps_its_work():
    control = check.Control(4, 0.2, 1 << 20, None)
    try:
        work = control.work
        assert all(isinstance(n, int) and n >= 1 for n in work)
        assert min(control.run()) > 0 and min(control.run()) > 0 and control.work == work
    finally:
        control.close()
    assert not control.proc.is_alive()


def test_the_up_to_four_servers_take_four_ports(monkeypatch, tmp_path):
    monkeypatch.setattr(check, "Server", lambda *args: args[-1])  # the port slot it was given
    slots = []
    for slot, which in enumerate(check.kit.SIDES):
        side = check.Side(which, "image", plan(), tmp_path, None, slot)
        slots += [side.server("loaded-1"), side.server("loaded-2", second=True)]
    assert sorted(slots) == [0, 1, 2, 3]
