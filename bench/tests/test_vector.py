"""The vector scenario's ground truth and rules (falkorbench.vector).

Exact search is checked against a brute force written out in plain Python, on a small set
that has duplicate vectors (ties) and a zero vector (cosine's 1.0), over a live subset.
"""

from __future__ import annotations

import hashlib
import math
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
    assert len(set(p.pool.tolist())) == len(p.pool) == p.writer + 2 * p.single + p.big
    assert len({tuple(v) for v in p.all[p.pool].tolist()}) == len(p.pool)  # distinct vectors
    with pytest.raises(data.DataError):
        few = data.Vectors(p.vectors.base, p.vectors.extra[:2000], p.vectors.queries)
        check.Plan("sift", "euclidean", True, 1000, check.Params(), few)


def side(hits, **m):
    return SimpleNamespace(hits=hits, m=m)


def test_the_single_writes_are_the_same_rows_every_run():
    p = plan()
    creates, sets, targets = p.singles()
    assert len(creates) == len(sets) == len(targets) == p.single
    used = set(p.pool[: p.big + p.writer].tolist())
    assert not used & set(creates.tolist()) and not used & set(sets.tolist())
    assert not set(creates.tolist()) & set(sets.tolist())
    assert set(targets.tolist()) <= set(p.live["deleted"].tolist())  # loaded nodes, not deleted
    again = plan().singles()
    assert all(np.array_equal(x, y) for x, y in zip((creates, sets, targets), again, strict=True))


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

    assert status(1_100) == "improvement"  # the target: lower than v6.4.0's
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
    by_name = {f["name"]: f for f in check.judge(p, c, b, v640=False)}
    assert by_name["Target 1 recall@10, built, ef 10"]["status"] == "regression"
    assert (
        by_name["Target 4 memory per vector, dense ids (no more than 2% above the baseline's)"][
            "status"
        ]
        == "ok"
    )
    higher = side({}, **{"rss no index": 0, "rss index": 1_300 * p.n})
    rows = [f for f in check.judge(p, higher, b, v640=False) if "dense ids" in f["name"]]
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
        "vector_merge_publish",
        4,
        "vector_seal",
        4,
        "vector_write_wait",
        0,
        "concurrent_publish",
        9,
    ]
    assert check.index_stats(Stats(counts)) == dict(zip(counts[:6:2], counts[1:6:2], strict=True))
    assert check.index_stats(Stats(counts[2:])) is None  # not every counter: not reported
    assert check.index_stats(Stats(check.redis.ResponseError("unknown subcommand"))) is None
    assert check.merged(Stats(check.redis.ResponseError("unknown")), 1) is None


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
    """MVCC_STATS over time: (from second, seals, merges published)."""

    def __init__(self, clock, timeline):
        self.clock, self.timeline = clock, timeline

    def execute_command(self, *args):
        seal, publish = next((s, p) for t, s, p in reversed(self.timeline) if self.clock.now >= t)
        return ["vector_merge_publish", publish, "vector_seal", seal, "vector_write_wait", 0]


def test_one_graph_again_is_seals_merged_and_still_for_2_seconds(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(check, "time", clock)
    counts = check.merged(Merging(clock, [(0, 2, 1), (1, 2, 2), (1.5, 3, 2), (2.5, 3, 3)]), 60)
    assert counts["vector_merge_publish"] == 3 and 4.5 <= clock.now < 5.0
    clock.now = 0.0
    with pytest.raises(RuntimeError, match="one graph"):
        check.merged(Merging(clock, [(0, 4, 3)]), 60)  # a sealed P never merges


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


def test_a_window_with_one_stall_reads_as_the_stall():
    """Constraint 17 at 1M on today's engine: about 5,900 quick reads and one held for 58.8 s.
    Read as one sample in 5,900 its p99.9 is the quick reads'; with the omitted reads it is the
    stall's, and the reads alone stay beside it."""
    window = check.window({"ms": [0.55] * 5_900 + [58_800.0], "errors": 0}, 1.0)
    assert window["n"] == 5_901 and window["omitted"] == 58_799
    assert window["p999"] > 50_000 and window["p50"] > 20_000
    assert window["raw p999"] < 1 and window["longest"] == 58_800.0


def test_both_sides_count_omitted_reads_at_one_interval_from_their_idle_p99():
    c = side({}, idle={"p99": 0.61}, **{"reads during load": {"ms": [0.5, 3.0], "errors": 0}})
    b = side({}, idle={"p99": 0.48}, **{"reads during load": {"ms": [0.5, 3.0], "errors": 1}})
    reads = check.windows({"candidate": c, "baseline": b}, 0.5)
    assert c.m["read interval ms"] == b.m["read interval ms"] == 1.0  # 0.61 rounded up to 0.5s
    assert c.m["reads during load"]["omitted"] == b.m["reads during load"]["omitted"] == 2
    assert b.m["reads during load"]["errors"] == 1 and "ms" not in c.m["reads during load"]
    assert reads["candidate-reads-during-load"].tolist() == [0.5, 3.0]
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
