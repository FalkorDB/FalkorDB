"""`bench vector`: the 1M vector scenario (#4311), candidate against baseline.

Each target of #4030's Statements, measured on both images on the same VM. `vector-sift-l2`
alternates them, A B B A with the candidate first, a fixed control beside every block; the
recall-only checks run one image after the other. What each phase measures, the parameters and
the rules: bench/README.md, "Vector scenario". Raw numbers: <out>/raw/measures.json and
raw/rows.csv.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import multiprocessing
import os
import queue
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from pathlib import Path

import numpy as np
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from falkorbench import kit
from falkorbench.vector import data
from falkorbench.vector import truth

# check name -> (dataset, metric, every target or recall only)
CHECKS = {
    "vector-sift-l2": ("sift", "euclidean", True),
    "vector-sift-cos": ("sift", "cosine", False),
    "vector-cohere-l2": ("cohere", "euclidean", False),
    "vector-cohere-cos": ("cohere", "cosine", False),
}
# The release every target is judged against, by the digest of its image index (amd64 and
# arm64), the digest perf-nightly.yml pins a tag to: falkordb/falkordb-server:6.4.1. Numbers
# measured before it moved from v6.4.0 stay labelled v6.4.0.
TARGETS_RELEASE = "v6.4.1"
TARGETS_DIGEST = "sha256:cb5d1343400c7f1e1241e62f9c7c77a44ed7e7b5a142fd31cee3adbb648c4f7f"
IMAGE_MODULE = "/var/lib/falkordb/bin/falkordb.so"
PORT = 26400  # the server's, on the host network (Linux): never 6379
GRAPH, LABEL = "vec", "V"
BATCH = 1_000
SEED = 4311
STATES = ("built", "loaded", "deleted")
VECTORS = 1_000_000  # loaded, unless --vectors says fewer
# GRAPH.DEBUG MVCC_STATS counters a merging index reports. Proposed names (#4030's signatures,
# pending approval): a fold put graphs into P; a P was sealed; a merge published a new main; a
# write waited (once a write).
STATS = ("vector_fold", "vector_seal", "vector_merge_publish", "vector_write_wait")
BAR = "bar"  # a recall finding's gap bar: kept in raw/rows.csv, left out of result.json
ROUNDS = 2  # each side's whole windows in an A B B A group: the same writes, round by round
CONTROL_CHUNK = 1 << 24  # bytes the control's scan and gathers work through at a time
HALVES = ("scan", "gather")  # the control's two halves, timed apart
# Where a block keeps the controls beside it (Side.m), and the part of a control each key takes
PARTS = (("control", sum), *((f"control {h}", itemgetter(i)) for i, h in enumerate(HALVES)))


@dataclass(frozen=True)
class Params:
    """The readings of #4030 this scenario makes; each is one line (bench/README.md)."""

    m: int = 16  # the index options, the same on both sides: #4030's defaults
    ef_construction: int = 200
    ef_runtime: int = 10
    ks: tuple[int, ...] = (10, 40, 100)  # recall@10 from the first 10 rows of k = ef
    k_latency: int = 40  # latency is judged at k 40 (ef 40, recall about .96)
    write_rate: float = 500.0  # Target 2's p99.9: single-vector writes per second ...
    write_window_s: float = 180.0  # ... for this long (scaled, 30 s at least), beside one reader
    # ... the window is the target's load when it reaches the rate less this share
    rate_slack: float = 0.05
    min_merges: int = 3  # ... a window the merge keeps up with: merges published, no write waits
    paced_rate: float = 50.0  # Target 3's own cost: writes per second, slow enough that none waits
    paced_writes: int = 2_000  # at 1M; scaled with --vectors
    paced_unwinds: int = 20  # Target 3's own cost of an UNWIND of 1,000, at 1M; scaled ...
    paced_unwind_gap_s: float = 2.0  # ... one every this many seconds
    single_writes: int = 60_000  # Target 3's single-vector p99: CREATEs back to back, then SETs
    deleted: float = 0.05  # Targets 1 and 4: the share of the load deleted, then merged
    big_write: int = 100_000  # Constraint 17's write, at 1M; scaled with --vectors
    delete_rounds: int = 2  # Target 4: the deletes and their merge, this many times a side ...
    # ... each round's peak against the baseline's same round, within this. Fixed from an
    # equal-engine run (today's main against v6.4.0, both RediSearch, run 50071858907): the
    # paired round differences were -11.2 and -4.0 MB, twice their spread 14.4 MB, set at 14 MB
    # (#4030, Target 4).
    peak_tolerance_bytes: int = 14_000_000
    lower_by: float = 0.02  # Target 4: memory per vector is lower when lower by this share
    recall_margin: float = 0.001  # Target 1: the least recall gap judged ...
    recall_se: float = 2.0  # ... and the standard errors of the paired per-query gap it must pass
    # Reader windows count the reads a client would have made while one was held (coordinated
    # omission): a client asking every interval, the larger of the two sides' idle KNN p99 in
    # the run, rounded up to this step.
    read_interval_step_ms: float = 0.5
    index_workers: int = 0  # INDEX_WORKER_THREADS: #4030's targets are against RediSearch at 0
    # The latency gates: past ratio x the baseline and by more than the floor (kit.crossed).
    knn_ratio: float = 1.1  # Target 2: KNN p50 and p99 on one graph; Target 3: write p99
    knn_floor_ms: float = 0.05
    writer_ratio: float = 1.2  # Target 2: KNN p99.9 under one writer; Constraint 17 has its bar
    tail_floor_ms: float = 0.2  # p99.9 under a writer, single-write p99, Target 5's p99
    unwind_floor_ms: float = 5.0  # Target 3: p99 of the UNWINDs of 1,000
    load_p999_floor_ms: float = 0.5  # Target 5: KNN p99.9 during the load (ratio 1, "no worse")
    load_floor_share: float = 0.05  # ... Target 5's floors: the larger of these and this share of
    # the baseline's value
    growth_ratio: float = 1.1  # Target 3: a write's own cost, the full load against a fifth
    growth_floor_ms: float = 0.05
    settle_samples: int = 5  # settled: 1 s samples in a row under settle_cpu cores, RSS within 1%
    settle_cpu: float = 0.02
    settle_timeout_s: float = 1800.0
    # The alternation (README, "Method"): read-only blocks of whole passes over the queries,
    # about this long each (scaled with --vectors, 5 s at least) ...
    read_block_s: float = 45.0
    # ... and a fixed control before each group's first block and after every block: about this
    # long (scaled, 2 s at least), single-thread on one server CPU, half a streaming scan of
    # control_bytes, half random gathers of one dataset vector each
    control_s: float = 20.0
    control_bytes: int = 1 << 30
    # At the start, this many runs dropped (run 50342249493's first took 19.2 s, the four after
    # it 18.2 to 18.8 s) ...
    control_warmups: int = 1
    control_repeats: int = 5  # ... then this many back to back: the control's own sigma
    # A window is not judged where the drift its alternation did not cancel passes this share
    # of its bar's margin: 5% for the 1.1x bars, 10% for the 1.2x ones, 2.5% for Target 5 ...
    drift_share: float = 0.5
    # ... Target 5's widened to this many standard errors of the loads' drift where that is
    # more. The loads' A B B A drift over five controls c0..c4, each block the mean of the two
    # beside it, is (2 c2 - c0 - c4) / 4: its standard error is sqrt(6) / 4 = 0.61 of one
    # control's sigma
    drift_ses: float = 2.0
    abba_se: float = 0.61


def cpus(spec: str | None) -> list[int]:
    """A cpuset list (`0-7,16-23`) as CPU numbers."""
    out = []
    for part in filter(None, (spec or "").split(",")):
        low, _, high = part.partition("-")
        out += range(int(low), int(high or low) + 1)
    return out


def client(port: int) -> redis.Redis:
    """No timeout (a CREATE INDEX over 1M can take half an hour), no retries, RESP2."""
    return redis.Redis(
        port=port,
        socket_timeout=None,
        retry=Retry(NoBackoff(), 0),
        protocol=2,
        decode_responses=True,
    )


def sample(r: redis.Redis) -> tuple[float, int]:
    """(CPU seconds of every server thread, RSS bytes), from INFO: either engine, any host."""
    info = r.info()
    return info["used_cpu_sys"] + info["used_cpu_user"], int(info["used_memory_rss"])


def index_stats(r: redis.Redis, reset: bool = False) -> dict | None:
    """The merging index's counters since the last reset (GRAPH.DEBUG MVCC_STATS), or None
    where the server reports none of them (RediSearch: v6.4.0, today's main)."""
    try:
        reply = r.execute_command("GRAPH.DEBUG", "MVCC_STATS", *(["RESET"] if reset else []))
    except redis.ResponseError:
        return None
    counts = dict(zip(reply[::2], reply[1::2], strict=True)) if isinstance(reply, list) else {}
    return {k: int(counts[k]) for k in STATS} if all(k in counts for k in STATS) else None


def merged(r: redis.Redis, timeout_s: float, ask: Callable[[], object]) -> dict | None:
    """The counters once the index is one graph again (#4030, Constraint 12). Only a KNN has a P
    sealed that took nothing in for 1 s, so `ask` sends one, 1 s after the last fold. Then every
    sealed P is merged, and no count moved for 2 s."""
    seen, since, deadline = None, time.monotonic(), time.monotonic() + timeout_s
    asked = False  # since the last fold
    while time.monotonic() < deadline:
        now = index_stats(r)
        if now is None:
            return None
        counts = (now["vector_fold"], now["vector_seal"], now["vector_merge_publish"])
        if counts != seen:
            asked = asked and counts[0] == seen[0]
            seen, since = counts, time.monotonic()
        elif not asked and time.monotonic() - since >= 1.0:
            ask()
            asked, since = True, time.monotonic()
        elif asked and counts[1] == counts[2] and time.monotonic() - since >= 2.0:
            return now
        time.sleep(0.2)
    raise RuntimeError(f"the index did not merge into one graph in {timeout_s:.0f} s")


def vec(row: np.ndarray) -> str:
    """A float32 vector as a Cypher list: numpy's shortest text that reads back as the same float32."""
    return "[" + ",".join(row.astype(str)) + "]"


def knn(row: np.ndarray, k: int) -> str:
    return f"CYPHER q={vec(row)} CALL db.idx.vector.queryNodes('{LABEL}', 'v', {k}, vecf32($q)) YIELD node RETURN node.i"


def unwind(rows: np.ndarray, vectors: np.ndarray, ids: bool = False) -> str:
    """One write of these rows: each a node whose i is its row number in the plan's vectors."""
    vs = "[" + ",".join(vec(v) for v in vectors) + "]"
    text = f"CYPHER is={rows.tolist()} vs={vs} UNWIND range(0, size($vs) - 1) AS j CREATE (n:{LABEL} {{i: $is[j], v: vecf32($vs[j])}})"
    return text + " RETURN id(n)" if ids else text


def ahead(make, items, depth: int = 4):
    """make(item) for each item, made on a thread while the caller sends the one before."""
    made: queue.Queue = queue.Queue(depth)

    def run():
        try:
            for item in items:
                made.put(make(item))
        except Exception as exc:  # the caller raises it
            made.put(exc)
        made.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (text := made.get()) is not None:
        if isinstance(text, Exception):
            raise text
        yield text


def pct(values, q: float) -> float | None:
    return float(np.percentile(values, q, method="nearest")) if len(values) else None


def omitted(ms, interval_ms: float) -> np.ndarray:
    """The reads a client asking every `interval_ms` would have started while each of these was
    held, each waiting what was left: T - interval, T - 2 interval, ... while at least one
    interval (HdrHistogram's recordValueWithExpectedInterval). One reader that waits for its
    answer asks nothing while the server holds it, so a 60 s stall is otherwise one sample."""
    ms = np.asarray(ms, dtype=np.float64)
    extra = np.maximum(np.floor(ms / interval_ms).astype(np.int64) - 1, 0)
    which = np.repeat(np.arange(len(ms)), extra)
    step = np.arange(len(which)) - np.repeat(np.cumsum(extra) - extra, extra) + 1
    return ms[which] - step * interval_ms


WINDOWS = ("reads during load", "reads under one writer", "reads during big write")
AFTER_DELETES = ("reads under one writer", "reads during big write")  # on the graph they left
DRIFTED = "drift the interleaving did not cancel"  # a row's note where its window drifted
UNSETTLED = "one side's own blocks disagree past the bar's margin"  # ... where a block ran apart
# Each alternated window's measure per block, by its control label: a side whose own blocks of
# it differ past the bar's whole margin, as measured and against the control beside each, had
# a block run slower or faster than the control saw (run 52333036541: the baseline's loads
# took 647 and 543 s, its control 2.4% apart). A steady drift moves a side's blocks and the
# control together, the candidate's first and last by three blocks' worth, and A B B A cancels
# it. The reader windows' measure is the reads' own median: with the held reads, a longer stall
# would move it.
BLOCK_MEASURES = {
    "idle": ("idle", "p50"),
    "loads": ("load s", None),
    "writer": ("reads under one writer", "raw p50"),
    "singles": ("single writes", "p50"),
    "big": ("reads during big write", "raw p50"),
    "own 200k": ("own 200k", "p50"),
    "own 1M": ("own 1M", "p50"),
}


def windows(sides: dict, step: float) -> dict:
    """Each side's reader windows turned into their numbers (`window`), with one interval for
    both sides, kept in each side's measures; returns the reads themselves."""
    cm, bm = (sides[w].m if w in sides else {} for w in kit.SIDES)
    interval, reads = read_interval(cm, bm, step), {}
    for which, side in sides.items():
        for name in WINDOWS:
            blocks = (
                side.m.get(name, {}).get("blocks") if isinstance(side.m.get(name), dict) else None
            )
            if blocks and "ms" in blocks[0]:
                for i, part in enumerate(blocks, 1):
                    reads[f"{which}-{name.replace(' ', '-')}-{i}"] = np.asarray(part["ms"])
                each = [window(part, interval) for part in blocks]
                side.m[name] = {
                    **mean_of(each, ("p50", "p99", "p999", "raw p99", "raw p999")),
                    **{key: sum(e[key] for e in each) for key in ("n", "omitted", "errors")},
                    "longest": max_of(each, "longest"),
                    "blocks": each,
                }
                side.m["read interval ms"] = interval
    return reads


def read_interval(cm: dict, bm: dict, step: float) -> float | None:
    """The interval of the client the reader windows stand for: the larger of the two sides'
    idle KNN p99 in this run, rounded up to `step`."""
    idle = [v for v in (get(cm, "idle", "p99"), get(bm, "idle", "p99")) if v is not None]
    return math.ceil(max(idle) / step) * step if idle else None


def window(reads: dict, interval: float | None) -> dict:
    """A reader window's numbers from its reads: percentiles with the reads a client asking every
    `interval` would have made (none without an interval), and the reads' own percentiles,
    their longest and their count."""
    ms = np.asarray(reads["ms"], dtype=np.float64)
    extra = omitted(ms, interval) if interval else np.empty(0)
    own = stats(ms)
    return {
        **stats(np.concatenate([ms, extra])),
        "n": len(ms),
        "omitted": len(extra),
        "raw p50": own["p50"],
        "raw p99": own["p99"],
        "raw p999": own["p999"],
        "longest": own["max"],
        "errors": reads["errors"],
    }


def blocked(blocks: list) -> dict:
    """A side's blocks of one window: each block's own percentiles, then their mean. A B B A gives
    the candidate the first block and the last, so a steady drift cancels in each block's
    percentile as in the mean, while a pooled set's tails would come from its outer blocks
    (README, "Method"). Its longest is the longest of any; `blocks` keeps each block's."""
    each = [stats(b) for b in blocks]
    return {
        **mean_of(each, ("p50", "p99", "p999")),
        "n": sum(e["n"] for e in each),
        "max": max_of(each, "max"),
        "blocks": each,
    }


def mean_of(parts: list[dict], keys: tuple[str, ...]) -> dict:
    """Each key's mean over the parts; None where any part has none."""
    return {
        k: None
        if not parts or any(x[k] is None for x in parts)
        else float(np.mean([x[k] for x in parts]))
        for k in keys
    }


def max_of(parts: list[dict], key: str) -> float | None:
    values = [x[key] for x in parts if x[key] is not None]
    return max(values) if values else None


def stats(ms) -> dict:
    return {
        "n": len(ms),
        "p50": pct(ms, 50),
        "p99": pct(ms, 99),
        "p999": pct(ms, 99.9),
        "max": pct(ms, 100),
    }


def checked(reply):
    """A GRAPH reply, raising the error the server put inside it: a query that fails while it
    runs answers with its error as the reply's last element, and redis-py does not raise it."""
    if isinstance(reply, list) and reply and isinstance(reply[-1], redis.ResponseError):
        raise reply[-1]
    return reply


def _reader(port, texts, stop, out) -> None:
    """KNN reads back to back until `stop`: each read's start (monotonic s) and ms, and each
    failed read's start and end."""
    r, starts, ms, errors, i = client(port), [], [], [], 0
    checked(r.execute_command("GRAPH.RO_QUERY", GRAPH, texts[0]))
    out.put("reading")
    while not stop.is_set():
        t0 = time.monotonic()
        try:
            checked(r.execute_command("GRAPH.RO_QUERY", GRAPH, texts[i % len(texts)]))
            starts.append(t0)
            ms.append((time.monotonic() - t0) * 1e3)
        except redis.ResponseError:
            errors.append((t0, time.monotonic()))
        i += 1
    out.put((starts, ms, errors))


class Reader:
    """One reader in its own process, so the writer's client never delays its clock."""

    def __init__(self, port: int, texts: list[str]):
        ctx = multiprocessing.get_context("spawn")
        self.stop, self.out = ctx.Event(), ctx.Queue()
        self.proc = ctx.Process(
            target=_reader, args=(port, texts, self.stop, self.out), daemon=True
        )
        self.proc.start()
        try:  # reading before the window opens; a reader that died says so here
            started = self.out.get(timeout=120)
        except queue.Empty:
            started = None
        if started != "reading":
            self.proc.kill()
            raise RuntimeError(f"the reader did not start (exit code {self.proc.exitcode})")

    def during(self, start: float, end: float) -> dict:
        """Stop; the reads (their ms), and the count of failed reads, in flight at some time inside
        [start, end]: a read that began before a write and was held until after it counts. The
        window's numbers come once both sides ran (`window`)."""
        self.stop.set()
        starts, ms, errors = self.out.get(timeout=600)
        self.proc.join(60)
        inside = [m for s, m in zip(starts, ms, strict=True) if s <= end and s + m / 1e3 >= start]
        return {"ms": inside, "errors": sum(s <= end and e >= start for s, e in errors)}


class PeakRss:
    """The server's RSS, sampled 10 times a second on its own connection; `peak` its highest."""

    def __init__(self, port: int):
        self.r, self.stop, self.error = client(port), threading.Event(), None
        self.peak = sample(self.r)[1]
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self) -> None:
        try:
            while not self.stop.wait(0.1):
                self.peak = max(self.peak, sample(self.r)[1])
        except Exception as exc:  # handed to the phase in __exit__
            self.error = exc

    def __enter__(self) -> PeakRss:
        self.thread.start()
        return self

    def __exit__(self, kind, *exc) -> None:
        """A sampler that stopped early fails the phase: its peak would be a part's."""
        self.stop.set()
        self.thread.join(10)
        self.r.close()
        if self.error is not None and kind is None:
            raise RuntimeError(f"RSS sampling stopped early: {self.error!r}") from self.error


def steal_ticks(text: str | None, cpu_list: list[int]) -> tuple[int, int] | None:
    """(steal, every) jiffy from /proc/stat, summed over these CPUs' lines (the all-CPU line when
    none are named): user nice system idle iowait irq softirq steal, the first eight fields."""
    if not text:
        return None
    want = {f"cpu{c}" for c in cpu_list} or {"cpu"}
    steal = total = 0
    seen = False
    for line in text.splitlines():
        name, *fields = line.split() or [""]
        if name in want:
            values = [int(x) for x in fields[:8]]
            steal, total, seen = steal + values[7], total + sum(values), True
    return (steal, total) if seen else None


def stat_now(cpu_list: list[int]) -> tuple[int, int] | None:
    path = Path("/proc/stat")  # Linux only: elsewhere no steal is recorded
    return steal_ticks(path.read_text() if path.exists() else None, cpu_list)


def steal_share(before, after) -> float | None:
    """The share of the CPUs' time stolen between two readings."""
    if before is None or after is None or after[1] <= before[1]:
        return None
    return (after[0] - before[0]) / (after[1] - before[1])


def scan(x: np.ndarray, q: np.ndarray, buf: np.ndarray) -> float:
    """One streaming pass over x: every row's squared distance to q, a chunk at a time, in
    elementwise numpy (no BLAS: one thread)."""
    total = 0.0
    for start in range(0, len(x), len(buf)):
        part = buf[: min(len(buf), len(x) - start)]
        np.subtract(x[start : start + len(part)], q, out=part)
        np.square(part, out=part)
        total += float(part.sum())
    return total


def gather(x: np.ndarray, order: np.ndarray, n: int, buf: np.ndarray) -> float:
    """n rows of x read in a fixed random order: each a dataset vector's bytes at an address the
    one before does not predict (memory latency, where the scan is bandwidth)."""
    total, done = 0.0, 0
    while done < n:
        start = done % len(order)
        k = min(len(buf), n - done, len(order) - start)
        np.take(x, order[start : start + k], axis=0, out=buf[:k], mode="clip")
        total += float(buf[:k, 0].sum())
        done += k
    return total


def _control(conn, dim: int, size: int, cpu: int | None) -> None:
    """The control's process: pinned to `cpu`, a fixed array of `size` bytes in rows of `dim`;
    each (scans, gathers) asked of it answered with the seconds each half took."""
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, [cpu])
    rows = max(1, size // (4 * dim))
    x = np.random.default_rng(SEED).standard_normal((rows, dim), dtype=np.float32)
    order = np.random.default_rng(SEED + 1).permutation(rows)
    buf = np.empty((max(1, min(rows, CONTROL_CHUNK // (4 * dim))), dim), dtype=np.float32)
    q = x[0].copy()
    conn.send(
        ("ready", sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    )
    while (work := conn.recv()) is not None:
        scans, gathers = work
        t0 = time.perf_counter()
        for _ in range(scans):
            scan(x, q, buf)
        t1 = time.perf_counter()
        gather(x, order, gathers, buf)
        conn.send((t1 - t0, time.perf_counter() - t1))


class Control:
    """The fixed control (README, "Method"): the same work every time on one server CPU, timed.
    Its work is calibrated once to about `seconds`, half scan and half gathers, then kept."""

    def __init__(self, dim: int, seconds: float, size: int, cpu: int | None):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_control, args=(child, dim, size, cpu), daemon=True)
        self.proc.start()
        self.pinned = self.answer()[1]
        rows = max(1, size // (4 * dim))
        scan_s, gather_s = self.ask((1, 0))[0], self.ask((0, rows))[1] / rows
        self.work = (max(1, round(seconds / 2 / scan_s)), max(1, round(seconds / 2 / gather_s)))

    def answer(self, timeout_s: float = 900.0):
        try:
            if self.conn.poll(timeout_s):
                return self.conn.recv()
        except EOFError:
            pass  # the control process closed its end of the pipe: it died, as raised below
        self.close()
        raise RuntimeError(f"the control did not answer (exit code {self.proc.exitcode})")

    def ask(self, work: tuple[int, int]) -> tuple[float, float]:
        self.conn.send(work)
        return self.answer()

    def run(self) -> tuple[float, float]:
        """The fixed work's two halves (HALVES), ms."""
        scan_s, gather_s = self.ask(self.work)
        return scan_s * 1e3, gather_s * 1e3

    def close(self) -> None:
        with contextlib.suppress(OSError, ValueError):  # a control already gone
            self.conn.send(None)
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


def spread(values: list[float]) -> float:
    """Back-to-back repeats' spread: (longest - shortest) / median."""
    return float((max(values) - min(values)) / np.median(values))


def sigma(values: list[float]) -> float | None:
    """Back-to-back repeats' standard deviation over their mean; None under two."""
    return float(np.std(values, ddof=1) / np.mean(values)) if len(values) >= 2 else None


def load_flag(p: Params, sd: float | None) -> float:
    """The drift past which Target 5's rows are not judged: half its 5% margin, or `drift_ses`
    standard errors of the loads' drift where the control's own sigma makes that more."""
    least = p.drift_share * p.load_floor_share
    return least if sd is None else max(least, p.drift_ses * p.abba_se * sd)


def control_cpu(server: list[int]) -> int | None:
    """The control's CPU: the last of the server's. vm.py gives the server whole cores from the
    first, so this one is off CPU 0 and off its core (11 of 0-3,8-11 on an n4-standard-16)."""
    return server[-1] if server else None


class Blocks:
    """Alternated blocks (README, "Method"): the control before a group's first block and after
    each block. Each block keeps, on its side under its label, the mean of the two controls
    beside it, whole ("control") and by half ("control scan", "control gather"), and the CPU
    steal through it."""

    def __init__(
        self, control: Control | None, cpu_list: list[int], repeats: int, warmups: int = 0
    ):
        self.control, self.cpus = control, cpu_list
        self.report: dict = {"groups": {}, "halves": {}}
        if control:
            warm = [control.run() for _ in range(warmups)]
            runs = [control.run() for _ in range(repeats)]
            whole = [sum(r) for r in runs]
            self.report.update(
                work=list(control.work),
                pinned=control.pinned,
                warmups=[sum(r) for r in warm],
                repeats=whole,
                repeat_halves=[list(r) for r in runs],
                spread=spread(whole),
                sigma=sigma(whole),
            )

    def measure(self) -> tuple[float, float] | None:
        return self.control.run() if self.control else None

    def group(self, name: str, steps) -> None:
        """steps: (side, label, block) in their order."""
        seq = [self.measure()]
        for side, label, block in steps:
            before = stat_now(self.cpus)
            block()
            after = stat_now(self.cpus)
            seq.append(self.measure())
            pair = seq[-2:]
            for key, part in PARTS:
                near = None if None in pair else (part(pair[0]) + part(pair[1])) / 2
                side.m.setdefault(key, {}).setdefault(label, []).append(near)
            side.m.setdefault("steal", {}).setdefault(label, []).append(steal_share(before, after))
        self.report["groups"][name] = [None if x is None else sum(x) for x in seq]
        self.report["halves"][name] = [None if x is None else list(x) for x in seq]


def order(a, b, pattern: str) -> list:
    """A and B in an alternation's order, e.g. "ABBA"."""
    return [a if x == "A" else b for x in pattern]


class Server:
    """A fresh server from the image: its own server binary, the module, THREAD_COUNT given."""

    def __init__(
        self, image: str, name: str, threads: int, raw: Path, memory: str | None, slot: int = 0
    ):
        env = kit.image_env(image)
        binary = f"{env.get('FALKORDB_SERVER') or 'redis'}-server"
        host = sys.platform == "linux"  # Docker Desktop publishes instead
        port = PORT + slot  # a port per server up at once
        argv = ["--port", str(port if host else 6379), "--bind", "127.0.0.1" if host else "0.0.0.0"]
        argv += ["--save", "", "--appendonly", "no", "--protected-mode", "no"]
        argv += ["--loadmodule", IMAGE_MODULE, "THREAD_COUNT", str(threads)]
        argv += ["INDEX_WORKER_THREADS", str(Params.index_workers)]
        self.name, self.raw = name, raw
        self.box = kit.start(
            image,
            name,
            labels={"falkorbench-vector": str(os.getpid())},
            entrypoint=binary,
            command=argv,
            cpus=os.environ.get("PERF_SERVER_CPUS"),
            port=port if host else 6379,
            host_network=host,
            extra=["--memory", memory] if memory else [],
        )
        if not kit.wait_ping(self.box.port, 120, self.box):
            raise RuntimeError(f"{name} did not answer: {kit.state(name)}: {kit.logs(name, 20)}")
        self.port = self.box.port
        self.r = client(self.port)

    def query(self, text: str, read_only: bool = False) -> list:
        reply = checked(
            self.r.execute_command("GRAPH.RO_QUERY" if read_only else "GRAPH.QUERY", GRAPH, text)
        )
        return reply[1] if len(reply) == 3 else []

    def stop(self) -> None:
        """Keep its log in raw/, then remove it."""
        try:
            (self.raw / f"{self.name}.log").write_text(kit.logs(self.name))
        finally:
            kit.remove(self.name)


@dataclass
class Plan:
    """What one check does, the same on both sides, so one exact search serves both."""

    dataset: str
    metric: str
    full: bool
    n: int  # vectors loaded
    params: Params
    vectors: data.Vectors

    def __post_init__(self):
        p, scale = self.params, self.n / VECTORS
        self.paced = max(100, round(p.paced_writes * scale)) if self.full else 0
        # an even count: each graph's own cost comes in two blocks, half the UNWINDs each
        self.unwinds = 2 * max(1, round(p.paced_unwinds * scale / 2)) if self.full else 0
        self.own = self.paced + self.unwinds * BATCH  # extras each own-cost phase writes
        if self.own > len(self.vectors.extra):
            raise data.DataError(
                f"{self.own:,} own-cost writes, {len(self.vectors.extra):,} extras"
            )
        self.big = max(BATCH, round(p.big_write * scale))
        self.window = max(30.0, p.write_window_s * scale)
        self.writer = round(p.write_rate * self.window)
        self.single = max(BATCH, round(p.single_writes * scale))  # each loop: the same writes
        self.read_block = max(5.0, p.read_block_s * scale)
        self.control_s = max(2.0, p.control_s * scale)
        self.all = np.concatenate([self.vectors.base[: self.n], self.vectors.extra])
        rng = np.random.default_rng(SEED)
        self.deleted = np.sort(rng.choice(self.n, round(self.n * p.deleted), replace=False))
        dead = np.zeros(len(self.all), dtype=bool)
        dead[self.deleted] = True
        dead[self.n + self.own :] = (
            True  # extras past the own-cost writes come after the last recall
        )
        self.live = {
            "built": np.arange(self.n),
            "loaded": np.arange(self.n),
            "deleted": np.flatnonzero(~dead),
        }
        # distinct vectors not in the graph, for the writes after the last recall: the extras
        # left, the deleted rows, then loaded rows with noise, as many as the writes need. Each
        # of the ROUNDS a side writes takes its own: the big writes first, then the one writer's,
        # then the single writes' (CREATEs, then SETs).
        self.pool = np.concatenate([np.arange(self.n + self.own, len(self.all)), self.deleted])
        per_round = self.big + self.writer + 2 * self.single
        need = (ROUNDS * per_round - len(self.pool)) if self.full else 0
        if need > 0:
            copies = self.all[rng.choice(self.n, need)].astype(np.float64)
            noise = rng.normal(0.0, 0.01 * float(self.all[: self.n].std()), copies.shape)
            noisy = copies + noise
            self.pool = np.concatenate([self.pool, np.arange(len(self.all), len(self.all) + need)])
            self.all = np.concatenate([self.all, noisy.astype(np.float32)])
        self._truth: dict[str, truth.Truth] = {}

    def big_rows(self, w: int) -> np.ndarray:
        """Constraint 17's write in round w."""
        return self.pool[w * self.big : (w + 1) * self.big]

    def writer_rows(self, w: int) -> np.ndarray:
        """The one writer's rows in round w."""
        start = ROUNDS * self.big + w * self.writer
        return self.pool[start : start + self.writer]

    def singles(self, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Target 3's single writes in round w: the rows the CREATEs write, the rows the SETs
        write and the nodes they set. Fixed, so both sides write the same, round by round."""
        start = ROUNDS * (self.big + self.writer) + 2 * w * self.single
        live = self.live["deleted"]
        targets = np.random.default_rng(SEED + w).choice(live[live < self.n], self.single)
        creates = self.pool[start : start + self.single]
        return creates, self.pool[start + self.single : start + 2 * self.single], targets

    def truth(self, state: str) -> truth.Truth:
        """The exact top 10 of the state's rows; 'built' and 'loaded' hold the same rows."""
        key = "built" if state == "loaded" else state
        if key not in self._truth:
            q = self.vectors.queries
            self._truth[key] = truth.exact(self.metric, q, self.all, self.live[key])
        return self._truth[key]


class Side:
    """One image's servers and steps; `m` holds what it measured, as JSON."""

    def __init__(
        self,
        which: str,
        image: str,
        plan: Plan,
        raw: Path,
        memory: str | None = None,
        slot: int = 0,
    ):
        self.which, self.image, self.plan, self.p = which, image, plan, plan.params
        self.memory, self.slot = memory, slot
        self.m: dict = {"phases": []}
        self.hits: dict[str, np.ndarray] = {}  # "<state> k<k>" -> per-query hits
        self.ms: defaultdict[str, list[list[float]]] = defaultdict(list)  # a side's blocks, each
        self.threads = len(cpus(os.environ.get("PERF_SERVER_CPUS"))) or os.cpu_count() or 1
        self.raw = raw

    def server(self, phase: str, second: bool = False) -> Server:
        """A fresh server; up to two a side at once (the 1M graph, and a second load or the 200k
        graph beside it), each on its own port."""
        self.m["phases"].append(phase)
        return Server(
            self.image,
            f"vector-{self.which}-{phase}-{os.getpid()}",
            self.threads,
            self.raw,
            self.memory,
            self.slot + 2 * second,
        )

    def run(self) -> None:
        """The recall-only checks: every phase on this image, one after the other."""
        plan = self.plan
        self.built()
        s = self.server("loaded")
        try:
            s.query(self.index())
            self.ready(s)
            with PeakRss(s.port) as load:
                t0 = time.monotonic()
                self.m["writes of 1000"] = stats(self.load(s, plan.n))
                end = time.monotonic()
            self.m["load s"], self.m["load peak"] = end - t0, load.peak
            self.m["rss index"] = self.settle(s)
            self.m["load count loaded"] = self.count_ok(s)  # the ids the deletes use
            self.recall(s, "loaded")
            self.deletes(s, 1)
        finally:
            s.stop()

    # --- phases ---

    def built(self) -> None:
        """Load without the index, then CREATE it: the 'built' state; RSS with no index."""
        s = self.server("built")
        try:
            self.load(s, self.plan.n)
            self.m["load count"] = self.count_ok(s)
            self.m["rss no index"] = self.settle(s)
            t0 = time.monotonic()
            s.query(self.index())
            self.ready(s)
            self.m["build s"] = time.monotonic() - t0
            self.m["rss built"] = self.settle(s)
            self.m["options"] = s.query("CALL db.indexes() YIELD label, options RETURN options")
            self.m["config"] = {
                key: s.r.execute_command("GRAPH.CONFIG", "GET", key)[1]
                for key in ("THREAD_COUNT", "INDEX_WORKER_THREADS")
            }
            self.recall(s, "built")
        finally:
            s.stop()

    def deletes(self, s: Server, rounds: int) -> None:
        """Target 4's peak and the deleted state: the deletes and their merge, `rounds` times."""
        plan = self.plan
        peaks = [self.delete(s, plan.deleted)]  # ids = rows, as count_ok checked
        self.m["rss deleted"] = self.settle(s)
        self.recall(s, "deleted")
        for _ in range(rounds - 1):  # Target 4: each round against the baseline's same round
            ids = self.reinsert(s, plan.deleted)
            self.settle(s)
            peaks.append(self.delete(s, ids))
            self.settle(s)
        self.m["delete peaks"] = peaks

    # --- vector-sift-l2's blocks (alternated) ---

    def block(self, name: str, ms: list[float]) -> None:
        """One block of a timed window, kept beside this side's other blocks of it; the window's
        numbers are the mean of each block's (`blocked`)."""
        self.ms[name].append(ms)
        self.m[name] = blocked(self.ms[name])

    def add(self, name: str, part: dict) -> None:
        """A reader window's reads, one block of it, kept beside this side's other blocks of the
        same window (`windows` turns each into its numbers, then takes their mean)."""
        self.m.setdefault(name, {"blocks": []})["blocks"].append(part)

    def load_window(self, kept: dict | None, second: bool = False) -> None:
        """One whole 1M load through writes beside one reader, on a fresh server with the index:
        Target 5 and Target 3's UNWIND p99. The server stays up in `kept` when given; `second`:
        on the side's second port, beside its first load still up."""
        plan, p = self.plan, self.p
        s: Server | None = self.server(f"loaded-{len(self.m.get('load s', [])) + 1}", second)
        try:
            s.query(self.index())
            self.ready(s)
            reader = Reader(s.port, self.knn_texts(p.k_latency))
            with PeakRss(s.port) as load:
                t0 = time.monotonic()
                self.block("writes of 1000", self.load(s, plan.n))
                end = time.monotonic()
            self.m.setdefault("load s", []).append(end - t0)
            self.m.setdefault("load peaks", []).append(load.peak)
            self.m["load peak"] = max(self.m["load peaks"])
            self.add("reads during load", reader.during(t0, end))
            self.m["rss index"] = self.settle(s)
            count = self.count_ok(s)  # every load: the ids the deletes and SETs use
            self.m["load count loaded"] = min(count, self.m.get("load count loaded", 1))
            if kept is not None:
                kept[self.which], s = s, None
        finally:
            if s is not None:
                s.stop()

    def warm(self, s: Server) -> None:
        """The loaded state's recall: a pass at k 40 (its time sizes the read-only blocks), then
        the other ks. Recall is the same answer at any speed, so it is not alternated."""
        k = self.p.k_latency
        found, ms = self.knn_pass(s, k)
        self.score("loaded", k, found)
        self.m["warm pass s"] = sum(ms) / 1e3
        self.recall(s, "loaded", skip=k)

    def idle(self, s: Server, passes: int) -> None:
        """One read-only block: whole passes over the queries at k 40 (Target 2's p50 and p99)."""
        ms = [x for _ in range(passes) for x in self.knn_pass(s, self.p.k_latency)[1]]
        self.block("idle", ms)

    def small(self) -> Server:
        """Target 3's 200k graph: a fifth of the load on a settled index, up for its blocks."""
        s = self.server("200k", second=True)
        try:
            s.query(self.index())
            self.ready(s)
            self.load(s, self.plan.n // 5)
            self.settle(s)
        except BaseException:
            s.stop()
            raise
        return s

    def own_block(self, s: Server, at: str, half: int) -> None:
        """Half of Target 3's own-cost writes on one graph: paced single writes, then paced
        UNWINDs, so that none waits. The graph's other half is its other block."""
        plan, p = self.plan, self.p
        index_stats(s.r, reset=True)
        singles = np.array_split(np.arange(plan.n, plan.n + plan.paced), 2)[half]
        self.block(f"own {at}", self.paced(s, singles))
        chunks = np.split(np.arange(plan.n + plan.paced, plan.n + plan.own), plan.unwinds)
        mine = chunks[half * plan.unwinds // 2 : (half + 1) * plan.unwinds // 2]
        ms, t0 = [], time.monotonic()
        for i, rows in enumerate(mine):
            text = unwind(rows, plan.all[rows])
            time.sleep(max(0.0, t0 + i * p.paced_unwind_gap_s - time.monotonic()))
            t1 = time.monotonic()
            s.query(text)
            ms.append((time.monotonic() - t1) * 1e3)
        self.block(f"own unwind {at}", ms)
        self.m.setdefault(f"own stats {at}", []).append(self.merged(s))
        self.settle(s)

    def writer(self, s: Server, w: int) -> None:
        """One writer window, round w: single-vector writes at Target 2's rate beside one reader
        (Target 2's p99.9), the merge counters read at its end; then the server settles."""
        p, plan = self.p, self.plan
        reader = Reader(s.port, self.knn_texts(p.k_latency))
        index_stats(s.r, reset=True)
        t0 = time.monotonic()
        rows = plan.writer_rows(w)
        sent = len(self.paced(s, rows, rate=p.write_rate, until=t0 + plan.window))
        end = time.monotonic()
        counts = index_stats(s.r)  # at the window's end: a merge after it does not count
        self.add("reads under one writer", reader.during(t0, end))
        one = self.m.setdefault("one writer", {"rates": [], "writes": [], "stats": []})
        one["rates"].append(sent / (end - t0))
        one["rate"] = min(one["rates"])  # each window must reach the rate
        one["writes"].append(sent)
        one["stats"].append(counts)
        self.settle(s)

    def singles(self, s: Server, w: int) -> None:
        """One single-write window, round w: CREATEs back to back, then SETs (Target 3's p99)."""
        creates, sets, targets = self.plan.singles(w)
        self.block("single writes", [self.write_one(s, int(row)) for row in creates])
        self.block(
            "single sets",
            [self.write_set(s, int(t), int(row)) for t, row in zip(targets, sets, strict=True)],
        )
        self.settle(s)

    def big_write(self, s: Server, text: str) -> None:
        """Constraint 17's write beside one reader (its text built before the window opens)."""
        reader = Reader(s.port, self.knn_texts(self.p.k_latency))
        t0 = time.monotonic()
        s.query(text)
        took = time.monotonic() - t0
        self.m.setdefault("big write s", []).append(took)
        self.add("reads during big write", reader.during(t0, t0 + took))
        self.settle(s)

    def sparse(self) -> None:
        """Target 4's sparse cell, reported: 1 vector per 100 entities, with and without the index."""
        n = self.plan.n // 100
        for name, indexed in (("sparse no index", False), ("sparse index", True)):
            s = self.server(name.replace(" ", "-"))
            try:
                if indexed:
                    s.query(self.index())
                text = "UNWIND range(0, size($vs) * 100 - 1) AS j CREATE (:V {v: CASE WHEN j % 100 = 0 THEN vecf32($vs[j / 100]) END})"
                for start in range(0, n, 10):  # n vectors, the last batch cut at n
                    rows = self.plan.all[start : min(start + 10, n)]
                    s.query(f"CYPHER vs=[{','.join(vec(r) for r in rows)}] {text}")
                self.m[f"rss {name}"] = self.settle(s)
            finally:
                s.stop()
        self.m["sparse vectors"] = n

    # --- steps ---

    def index(self) -> str:
        p, dim = self.p, self.plan.all.shape[1]
        options = f"dimension: {dim}, similarityFunction: '{self.plan.metric}', M: {p.m}, efConstruction: {p.ef_construction}, efRuntime: {p.ef_runtime}"
        return f"CREATE VECTOR INDEX FOR (n:{LABEL}) ON (n.v) OPTIONS {{{options}}}"

    def load(
        self, s: Server, n: int, rows: np.ndarray | None = None, batch: int = BATCH
    ) -> list[float]:
        """Rows (default the first n of the dataset) in UNWIND writes, each row's i its number."""
        rows = np.arange(n) if rows is None else rows
        chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
        ms = []
        for text in ahead(lambda c: unwind(c, self.plan.all[c]), chunks):
            t0 = time.monotonic()
            s.query(text)
            ms.append((time.monotonic() - t0) * 1e3)
        return ms

    def write_one(self, s: Server, row: int) -> float:
        text = (
            f"CYPHER i={row} v={vec(self.plan.all[row])} CREATE (:{LABEL} {{i: $i, v: vecf32($v)}})"
        )
        t0 = time.monotonic()
        s.query(text)
        return (time.monotonic() - t0) * 1e3

    def write_set(self, s: Server, node: int, row: int) -> float:
        """One vector SET on a node loaded first (its id is its row, as count_ok checked)."""
        text = f"CYPHER id={node} v={vec(self.plan.all[row])} MATCH (n) WHERE id(n) = $id SET n.v = vecf32($v)"
        t0 = time.monotonic()
        s.query(text)
        return (time.monotonic() - t0) * 1e3

    def paced(
        self, s: Server, rows, rate: float | None = None, until: float | None = None
    ) -> list[float]:
        """Single-vector writes at `rate` per second (default the paced rate), each on its slot;
        none starts at `until` or later, so a writer that falls behind sends fewer."""
        gap, ms, t0 = 1.0 / (rate or self.p.paced_rate), [], time.monotonic()
        for i, row in enumerate(rows):
            time.sleep(max(0.0, t0 + i * gap - time.monotonic()))
            if until is not None and time.monotonic() >= until:
                break
            ms.append(self.write_one(s, int(row)))
        return ms

    def count_ok(self, s: Server) -> int:
        """1 when the graph holds every row once with id(n) = n.i, and 64 rows read back bit for bit."""
        text = f"MATCH (n:{LABEL}) RETURN count(n), count(CASE WHEN id(n) = n.i THEN 1 END)"
        nodes, matched = s.query(text, True)[0]
        rows = np.random.default_rng(SEED).choice(self.plan.n, min(64, self.plan.n), replace=False)
        reply = checked(
            s.r.execute_command(
                "GRAPH.RO_QUERY",
                GRAPH,
                f"MATCH (n) WHERE id(n) IN {rows.tolist()} RETURN n.i, n.v",
                "--compact",
            )
        )
        same = all(
            np.array_equal(np.array(v[1], dtype=np.float64), self.plan.all[i[1]].astype(np.float64))
            for i, v in reply[1]
        )
        return int(nodes == matched == self.plan.n and same and len(reply[1]) == len(rows))

    def delete(self, s: Server, ids: np.ndarray) -> int:
        """Delete these nodes in UNWINDs of 1,000: peak RSS from the first delete until the server
        settles (the index one graph again where it says so, then CPU and RSS quiet), sampled at
        10 Hz. The same end on both sides, counters or not."""
        with PeakRss(s.port) as peak:
            for start in range(0, len(ids), BATCH):
                batch = ids[start : start + BATCH].tolist()
                s.query(f"CYPHER ids={batch} UNWIND $ids AS x MATCH (n) WHERE id(n) = x DELETE n")
            self.settle(s)
        return peak.peak

    def reinsert(self, s: Server, rows: np.ndarray) -> np.ndarray:
        """These rows written again, in UNWINDs of 1,000; their new nodes' ids."""
        chunks = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
        return np.array(
            [row[0] for c in chunks for row in s.query(unwind(c, self.plan.all[c], ids=True))]
        )

    def knn_texts(self, k: int) -> list[str]:
        return [knn(q, k) for q in self.plan.vectors.queries]

    def knn_pass(self, s: Server, k: int) -> tuple[list[list[int]], list[float]]:
        found, ms = [], []
        for text in self.knn_texts(k):
            t0 = time.monotonic()
            rows = s.query(text, read_only=True)
            ms.append((time.monotonic() - t0) * 1e3)
            found.append([r[0] for r in rows])
        return found, ms

    def recall(self, s: Server, state: str, skip: int | None = None) -> None:
        for k in self.p.ks:
            if k != skip:
                found, ms = self.knn_pass(s, k)
                self.score(state, k, found)
                self.m[f"knn {state} k{k}"] = stats(ms)  # information beside k 40

    def score(self, state: str, k: int, found: list[list[int]]) -> None:
        plan = self.plan
        q, t, live = plan.vectors.queries, plan.truth(state), plan.live[state]
        h = truth.hits(plan.metric, q, plan.all, t, found, live)
        self.hits[f"{state} k{k}"] = h
        self.m[f"recall {state} k{k}"] = float(h.mean() / truth.K)

    def probe(self, s: Server) -> None:
        """One KNN."""
        s.query(knn(self.plan.vectors.queries[0], 1), read_only=True)

    def merged(self, s: Server) -> dict | None:
        """One graph again, where the index merges: its counters then."""
        return merged(s.r, self.p.settle_timeout_s, partial(self.probe, s))

    def ready(self, s: Server, timeout_s: float = 7200.0) -> None:
        """The index answers: OPERATIONAL in db.indexes(), and a KNN not under construction."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = s.query(
                f"CALL db.indexes() YIELD label, status WHERE label = '{LABEL}' RETURN status", True
            )
            if status and all(row[0] == "OPERATIONAL" for row in status):
                try:
                    self.probe(s)
                    return
                except redis.ResponseError as exc:
                    if "under construction" not in str(exc):
                        raise
            time.sleep(1.0)
        raise RuntimeError(f"the index did not finish building in {timeout_s:.0f} s")

    def settle(self, s: Server) -> int:
        """Settled RSS: the server under settle_cpu cores, RSS within 1%, settle_samples 1 s samples in a row."""
        p, window, last = self.p, [], None
        self.merged(s)  # one graph first, where the index merges
        deadline = time.monotonic() + p.settle_timeout_s
        while time.monotonic() < deadline:
            (cpu, rss), now = sample(s.r), time.monotonic()
            if last:
                window = [*window, ((cpu - last[1]) / (now - last[0]), rss)][-p.settle_samples :]
            last = (now, cpu)
            rsses = [r for _, r in window]
            if (
                len(window) == p.settle_samples
                and max(c for c, _ in window) < p.settle_cpu
                and max(rsses) - min(rsses) <= max(rsses) / 100
            ):
                return rss
            time.sleep(1.0)
        raise RuntimeError(f"the server did not settle in {p.settle_timeout_s:.0f} s")


def alternated(plan: Plan, a: Side, b: Side, blocks: Blocks) -> None:
    """Every target of vector-sift-l2 on both images on one VM, alternated A B B A with A the
    candidate (bench/README.md, "Method"). The builds, the deletes (whose peaks are judged) and
    the sparse cell stay one side at a time; every timed window alternates, whole."""
    p = plan.params
    for side in (a, b):
        side.built()
    kept: dict[str, Server] = {}
    small: dict[str, Server] = {}
    rounds = (0, 0, 1, 1)  # A B B A: both sides write round 0, then round 1
    try:
        # Target 5 and the UNWIND p99: four whole loads, never cut. Each side loads once alone
        # and once beside a resident 1M graph, the baseline's first, which stays up for what
        # follows, as does the candidate's second
        loads = ((a, None, False), (b, kept, False), (b, None, True), (a, kept, False))
        blocks.group(
            "loads",
            [(x, "loads", partial(x.load_window, keep, second)) for x, keep, second in loads],
        )
        for x in (a, b):
            x.warm(kept[x.which])
        passes = max(1, round(plan.read_block / a.m["warm pass s"]))  # the same work both sides
        blocks.group(
            "idle",
            [(x, "idle", partial(x.idle, kept[x.which], passes)) for x in order(a, b, "ABBAABBA")],
        )
        for x in (a, b):
            small[x.which] = x.small()
        for x in (a, b):  # Target 3's own cost: each side's 200k graph against its 1M graph
            graphs = {"200k": small[x.which], "1M": kept[x.which]}
            own = (("200k", 0), ("1M", 0), ("1M", 1), ("200k", 1))
            blocks.group(
                f"own {x.which}",
                [(x, f"own {at}", partial(x.own_block, graphs[at], at, h)) for at, h in own],
            )
        for x in (a, b):
            small.pop(x.which).stop()
        for x in (a, b):
            x.deletes(kept[x.which], p.delete_rounds)
        for name in ("writer", "singles"):
            steps = [
                (x, name, partial(getattr(x, name), kept[x.which], w))
                for x, w in zip(order(a, b, "ABBA"), rounds, strict=True)
            ]
            blocks.group(name, steps)
        texts = [unwind(plan.big_rows(w), plan.all[plan.big_rows(w)]) for w in range(ROUNDS)]
        blocks.group(
            "big",
            [
                (x, "big", partial(x.big_write, kept[x.which], texts[w]))
                for x, w in zip(order(a, b, "ABBA"), rounds, strict=True)
            ],
        )
    finally:
        for s in (*small.values(), *kept.values()):
            s.stop()
    for x in (a, b):
        x.sparse()


# --- judging ------------------------------------------------------------------


def latency(
    name: str, metric: str, c: float | None, b: float | None, threshold: float, floor: float
) -> dict:
    status = {1: "regression", -1: "improvement", 0: "ok"}[kit.crossed(c, b, threshold, floor)]
    if c is None or b is None:  # a phase that did not run: the run is an error, said there
        status = "info"
    return kit.finding(name, metric, c, b, status, threshold=threshold)


def recall(name: str, c: np.ndarray, b: np.ndarray, margin: float, se: float) -> dict:
    """Paired over the same queries: a gap counts past `se` standard errors and `margin`."""
    gap = (c - b) / truth.K
    bar = max(margin, se * gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else margin
    status = "regression" if gap.mean() < -bar else "improvement" if gap.mean() > bar else "ok"
    found = kit.finding(
        name, "recall", c.mean() / truth.K, b.mean() / truth.K, status, direction="lower_is_worse"
    )
    return {**found, BAR: float(bar)}


def judge(
    plan: Plan, c: Side, b: Side, targets: bool = True, control_sd: float | None = None
) -> list[dict]:
    """Every target's finding (bench/README.md, "Vector scenario", the rules). Against another
    baseline than TARGETS_RELEASE each is a regression check: memory per vector no higher, not lower.
    `control_sd`: the control's own sigma, which can widen Target 5's drift flag."""
    p, cm, bm = plan.params, c.m, b.m
    found = [held("load: every row once, read back bit for bit", cm, bm, loads)]
    for state in STATES:
        for k in p.ks:
            key = f"{state} k{k}"
            if key in c.hits and key in b.hits:
                name = f"Target 1 recall@{truth.K}, {state}, ef {k}"
                found.append(recall(name, c.hits[key], b.hits[key], p.recall_margin, p.recall_se))
    if not plan.full:
        return found

    def both(*path):
        return get(cm, *path), get(bm, *path)

    k, tail, unwind_floor = p.k_latency, p.tail_floor_ms, p.unwind_floor_ms
    # (name, metric, measure, its key, ratio, floor); "k" rows compare KNN at k 40
    rows = [
        ("k", "Target 2 KNN p50, one graph", "p50_ms", "idle", "p50", p.knn_ratio, p.knn_floor_ms),
        ("k", "Target 2 KNN p99, one graph", "p99_ms", "idle", "p99", p.knn_ratio, p.knn_floor_ms),
        (
            "k",
            "Target 2 KNN p99.9 under one writer",
            "p999_ms",
            "reads under one writer",
            "p999",
            p.writer_ratio,
            tail,
        ),
        (
            "",
            f"Target 3 write p99, UNWIND of {BATCH:,}, during the load",
            "p99_ms",
            "writes of 1000",
            "p99",
            p.knn_ratio,
            unwind_floor,
        ),
        (
            "",
            "Target 3 write p99, one vector CREATE",
            "p99_ms",
            "single writes",
            "p99",
            p.knn_ratio,
            tail,
        ),
        (
            "",
            "Target 3 write p99, one vector SET",
            "p99_ms",
            "single sets",
            "p99",
            p.knn_ratio,
            tail,
        ),
        (
            "k",
            "Target 5 KNN p99 during the load",
            "p99_ms",
            "reads during load",
            "p99",
            1.0,
            load_floor(get(bm, "reads during load", "p99"), tail, p.load_floor_share),
        ),
        (
            "k",
            "Target 5 KNN p99.9 during the load",
            "p999_ms",
            "reads during load",
            "p999",
            1.0,
            load_floor(
                get(bm, "reads during load", "p999"), p.load_p999_floor_ms, p.load_floor_share
            ),
        ),
    ]

    def fair(state: str) -> bool:
        """Equal ef is equal recall where the candidate's, in the index state a window reads, is
        not lower."""
        at = [f for f in found if f["name"] == f"Target 1 recall@{truth.K}, {state}, ef {k}"]
        return not at or at[0]["candidate"] >= at[0]["baseline"]

    for kind, name, metric, measure, q, ratio, floor in rows:
        row = latency(f"{name}, k {k}" if kind else name, metric, *both(measure, q), ratio, floor)
        state = read_state(measure)
        found.append(row if fair(state) or not kind else unfair(row, k, state))
    found.append(
        {
            **latency(
                f"Target 5 KNN p50 during the load, k {k} (a higher p50 is accepted)",
                "p50_ms",
                *both("reads during load", "p50"),
                1.0,
                0.0,
            ),
            "status": "info",
        }
    )
    for shape, key, floor in (
        ("one vector", "own", p.growth_floor_ms),
        (f"UNWIND of {BATCH:,}", "own unwind", unwind_floor),
    ):
        full, fifth = get(cm, f"{key} 1M", "p50"), get(cm, f"{key} 200k", "p50")
        grew = kit.crossed(full, fifth, p.growth_ratio, floor) == 1
        ratios = [
            get(m, f"{key} 1M", "p50") / get(m, f"{key} 200k", "p50")
            if get(m, f"{key} 200k", "p50") and get(m, f"{key} 1M", "p50") is not None
            else None
            for m in (cm, bm)
        ]
        status = "info" if ratios[0] is None else "regression" if grew else "ok"
        found.append(
            kit.finding(
                f"Target 3 a write's own cost (p50), {shape}, the full load over a fifth of it",
                "growth_ratio",
                *ratios,
                status,
                threshold=p.growth_ratio,
                ratio=ratios[0],
            )
        )
    for at in ("200k", "1M"):
        found.append(
            held(
                f"Target 3 own cost at {at}: no paced write waited",
                cm,
                bm,
                lambda m, at=at: waited(get(m, f"own stats {at}"), 0),
            )
        )
    found.append(
        held(
            f"Target 2 load: {p.min_merges} merges or more published, no write waited",
            cm,
            bm,
            lambda m: waited(get(m, "one writer", "stats"), p.min_merges),
        )
    )
    found.append(
        held(
            "KNN reads in each window: some, and none failed",
            cm,
            bm,
            lambda m: (
                int(all(get(m, w, "n") and not get(m, w, "errors") for w in WINDOWS))
                if any(w in m for w in WINDOWS)
                else None
            ),
        )
    )
    per = [
        (m["rss index"] - m["rss no index"]) / plan.n
        if "rss index" in m and "rss no index" in m
        else None
        for m in (cm, bm)
    ]
    if None not in per and targets:  # the target: lower than the release's
        status = "improvement" if per[0] < per[1] * (1 - p.lower_by) else "regression"
        name, threshold = (
            "Target 4 memory per vector, dense ids (lower than the baseline's)",
            1 - p.lower_by,
        )
    elif None not in per:  # a regression check: no higher than the baseline's
        status = {1: "regression", -1: "improvement", 0: "ok"}[kit.crossed(*per, 1 + p.lower_by, 0)]
        name, threshold = (
            f"Target 4 memory per vector, dense ids (no more than {p.lower_by:.0%} above the "
            "baseline's)",
            1 + p.lower_by,
        )
    if None not in per:
        found.append(kit.finding(name, "bytes_per_vector", *per, status, threshold=threshold))
    found.append(
        kit.finding(
            "Target 4 peak RSS during the load (reported)", "rss_bytes", *both("load peak"), "info"
        )
    )
    sparse = [
        (m["rss sparse index"] - m["rss sparse no index"]) / m["sparse vectors"]
        if "rss sparse index" in m and m.get("sparse vectors")
        else None
        for m in (cm, bm)
    ]
    found.append(
        kit.finding(
            "Target 4 memory per vector, 1 vector per 100 ids (reported)",
            "bytes_per_vector",
            *sparse,
            "info",
        )
    )
    found.append(
        peak(
            f"Target 4 peak RSS from the first {p.deleted:.0%} delete until settled, each of "
            f"{p.delete_rounds} rounds against the baseline's (within "
            f"{p.peak_tolerance_bytes / 1e6:g} MB)",
            get(cm, "delete peaks"),
            get(bm, "delete peaks"),
            p.peak_tolerance_bytes,
        )
    )
    # Constraint 17's bar is Target 2's: 1.2x the baseline's p99.9 under one writer
    cv, bar = get(cm, "reads during big write", "p999"), get(bm, "reads under one writer", "p999")
    row = latency(
        f"Constraint 17 KNN p99.9 during a {plan.big:,}-vector write (bar: Target 2's), k {k}",
        "p999_ms",
        cv,
        bar,
        p.writer_ratio,
        tail,
    )
    found.append(row if fair("deleted") else unfair(row, k, "deleted"))
    found.append(
        kit.finding(
            f"Target 2 load: writes a second under one writer ({p.write_rate:g} wanted, "
            f"{p.rate_slack:.0%} short at most)",
            "throughput",
            *both("one writer", "rate"),
            "info",
            direction="lower_is_worse",
        )
    )
    # Each reader window as measured, beside the judged percentiles that count held reads
    for name, label in zip(
        WINDOWS, ("during the load", "under one writer", "during the big write"), strict=True
    ):
        for metric, key, what, direction in (
            ("p99_ms", "raw p99", "p99 of the reads alone", "higher_is_worse"),
            ("p999_ms", "raw p999", "p99.9 of the reads alone", "higher_is_worse"),
            ("max_ms", "longest", "the longest read", "higher_is_worse"),
            ("count", "n", "reads completed", "lower_is_worse"),
        ):
            found.append(
                kit.finding(
                    f"KNN {label}, k {k}: {what} (reported)",
                    metric,
                    *both(name, key),
                    "info",
                    direction=direction,
                )
            )
    # A side whose one-writer window was not the target's load: Target 2's p99.9 compares
    # both windows, Constraint 17's bar is the baseline's
    invalid = [not at_load(m, p) for m in (cm, bm)]
    unjudged = ("Target 2 KNN p99.9 under one writer",) if any(invalid) else ()
    unjudged += ("Constraint 17",) if invalid[1] else ()
    found = [
        {**f, "name": f"{f['name']} (not judged: not the target's load)", "status": "info"}
        if f["name"].startswith(unjudged) and unjudged
        else f
        for f in found
    ]
    return found + drifted(found, cm, bm, p, control_sd)


def drifted(
    found: list[dict], cm: dict, bm: dict, p: Params, control_sd: float | None = None
) -> list[dict]:
    """The alternation's own rows, and its flags (in place): a window whose drift the alternation
    did not cancel passes `drift_share` of its bar's margin is not judged (Target 5's: `load_flag`),
    nor one where a side's own blocks run apart past the whole margin (`own_spread`)."""
    margin = {r: p.drift_share * (r - 1) for r in (p.knn_ratio, p.writer_ratio, p.growth_ratio)}
    knn, writer, growth = margin[p.knn_ratio], margin[p.writer_ratio], margin[p.growth_ratio]
    # (what the control compares, the first blocks, the second, [(rows it flags, past this)])
    groups = [
        (
            "KNN on one graph",
            (cm, "idle"),
            (bm, "idle"),
            [("Target 2 KNN p50, one graph", knn), ("Target 2 KNN p99, one graph", knn)],
        ),
        (
            "the four loads",
            (cm, "loads"),
            (bm, "loads"),
            [
                (f"Target 3 write p99, UNWIND of {BATCH:,}", knn),
                ("Target 5 KNN p99", load_flag(p, control_sd)),
            ],
        ),
        (
            "the one-writer windows",
            (cm, "writer"),
            (bm, "writer"),
            [("Target 2 KNN p99.9 under one writer", writer)],
        ),
        (
            "the single-write windows",
            (cm, "singles"),
            (bm, "singles"),
            [("Target 3 write p99, one vector", knn)],
        ),
        (
            "Constraint 17: the candidate's big writes, the baseline's one-writer windows",
            (cm, "big"),
            (bm, "writer"),
            [("Constraint 17", writer)],
        ),
        (
            "Target 3's own cost: the candidate's 200k blocks, its 1M blocks",
            (cm, "own 200k"),
            (cm, "own 1M"),
            [("Target 3 a write's own cost", growth)],
        ),
    ]
    rows = []
    for what, (m1, label1), (m2, label2), flags in groups:
        first, second = control(m1, label1), control(m2, label2)
        for (key, _), title in zip(
            PARTS, ("Control", *(f"Control's {h} half" for h in HALVES)), strict=True
        ):
            mean = [
                float(np.mean(x)) if x else None
                for x in (control(m1, label1, key=key), control(m2, label2, key=key))
            ]
            rows.append(
                kit.finding(
                    f"{title} beside the blocks, {what} (reported)", "control_ms", *mean, "info"
                )
            )
        d = drift(first, second)
        flagged = tuple(prefix for prefix, share in flags if d is not None and abs(d) > share)
        spreads = [own_spread(m1, label1), own_spread(m2, label2)]
        rows.append(
            kit.finding(f"Own blocks' spread, {what} (reported)", "spread_share", *spreads, "info")
        )
        apart = tuple(
            prefix
            for prefix, share in flags
            if any(x is not None and x > 2 * share for x in spreads)  # past the whole margin
        )
        for i, f in enumerate(found):
            if f["status"] == "info":
                continue
            for prefixes, note in ((flagged, DRIFTED), (apart, UNSETTLED)):
                if prefixes and f["name"].startswith(prefixes):
                    found[i] = {**f, "name": f"{f['name']} (not judged: {note})", "status": "info"}
                    break
    for what, labels in (
        ("KNN on one graph", ("idle",)),
        ("the four loads", ("loads",)),
        ("the one-writer windows", ("writer",)),
        ("the single-write windows", ("singles",)),
        ("the big writes", ("big",)),
        ("the own-cost blocks", ("own 200k", "own 1M")),
    ):
        rows.append(
            kit.finding(
                f"CPU steal on the server CPUs, {what}, the highest block (reported)",
                "steal_share",
                most(cm, labels),
                most(bm, labels),
                "info",
            )
        )
    return rows


def own_spread(m: dict, label: str) -> float | None:
    """How far a side's own blocks of a window ran apart where the control beside them did not
    follow: the smaller of the blocks' spread (the largest measure over the smallest, less 1;
    BLOCK_MEASURES) as measured and against the control beside each. None with fewer than two
    blocks, or without a control beside each."""
    key, q = BLOCK_MEASURES[label]
    values = get(m, key) if q is None else [b.get(q) for b in (get(m, key, "blocks") or [])]
    beside = control(m, label)
    if not values or len(values) < 2 or None in values or not beside or len(beside) != len(values):
        return None
    if min(values) <= 0 or min(beside) <= 0:
        return None
    relative = [v / c for v, c in zip(values, beside, strict=True)]
    return min(max(x) / min(x) - 1 for x in (values, relative))


def control(m: dict, *labels: str, key: str = "control") -> list[float] | None:
    """The controls beside a side's blocks under these labels (or one half of them, by `key`);
    None where any is missing."""
    values = [v for label in labels for v in (get(m, key, label) or [])]
    return values if values and None not in values else None


def drift(first: list[float] | None, second: list[float] | None) -> float | None:
    """The drift an alternation did not cancel: the mean control beside the second blocks over
    the mean beside the first, less 1. For A B B A, (cB1 + cB2) / (cA1 + cA2) - 1."""
    if not first or not second:
        return None
    return float(np.mean(second) / np.mean(first) - 1)


def most(m: dict, labels: tuple[str, ...]) -> float | None:
    """The highest CPU steal share through a side's blocks under these labels."""
    values = [v for label in labels for v in (get(m, "steal", label) or []) if v is not None]
    return max(values) if values else None


def peak(name: str, c: list | None, b: list | None, tolerance: float) -> dict:
    """Round by round: each candidate peak against the baseline's peak of the same round. A
    regression when any round is past it by more than `tolerance`, an improvement when every
    round is below it by more; the row shows the round furthest above."""
    if not c or not b or len(c) != len(b):
        return kit.finding(name, "rss_bytes", max(c) if c else None, max(b) if b else None, "info")
    gaps = [ci - bi for ci, bi in zip(c, b, strict=True)]
    worst = int(np.argmax(gaps))
    status = (
        "regression"
        if gaps[worst] > tolerance
        else "improvement"
        if max(gaps) < -tolerance
        else "ok"
    )
    return kit.finding(name, "rss_bytes", float(c[worst]), float(b[worst]), status)


def load_floor(baseline: float | None, floor: float, share: float) -> float:
    """Target 5's floor: the larger of the absolute floor and `share` of the baseline's value."""
    return max(floor, share * baseline) if baseline is not None else floor


def get(m: dict, *path):
    for key in path:
        m = m.get(key) if isinstance(m, dict) else None
    return m


def held(name: str, cm: dict, bm: dict, measure) -> dict:
    """A pass/fail row (1 held, 0 broken, None not measured), judged on the candidate."""
    cv, bv = measure(cm), measure(bm)
    status = kit.correctness_status(cv, bv)
    suffix = " (not reported)" if cv is None else ""
    return kit.finding(name + suffix, "invariant", cv, bv, status, direction="lower_is_worse")


def waited(counts: dict | list | None, merges: int) -> int | None:
    """1 when no write waited and at least `merges` merges published, in every window counted
    (a side's blocks keep a list); None: not reported."""
    many = counts if isinstance(counts, list) else [counts]
    if not many or None in many:
        return None
    return int(
        all(c["vector_write_wait"] == 0 and c["vector_merge_publish"] >= merges for c in many)
    )


def at_load(m: dict, p: Params) -> bool:
    """The one-writer window was Target 2's load: the writer reached its rate (less the slack),
    and the index's counters, where it reports them, say merges published and no write waited."""
    rate = get(m, "one writer", "rate")
    reached = rate is not None and rate >= (1 - p.rate_slack) * p.write_rate
    return reached and waited(get(m, "one writer", "stats"), p.min_merges) != 0


def read_state(window: str) -> str:
    """The index state whose recall gates a window's KNN rows: the writer and the big write run
    on the graph the deletes left, the other windows on the loaded graph."""
    return "deleted" if window in AFTER_DELETES else "loaded"


def unfair(row: dict, k: int, state: str) -> dict:
    """#4030: equal parameters are equal recall only where the candidate's is not lower."""
    return {
        **row,
        "name": f"{row['name']} (not judged: the candidate's recall at ef {k}, {state}, is lower)",
        "status": "info",
    }


def summary(
    plan: Plan | None, sides: dict, found: list[dict], targets: bool, control: dict | None = None
) -> str:
    """The method and its limits in one line, within the contract's SUMMARY_LIMIT: scale, the
    alternation, its control's sigma and Target 5's flag, the reader windows' interval, the baseline's
    standing."""
    if plan is None:
        return "no measurement: the datasets or the flags failed (see the error)"
    p, held = plan.params, sum(f["status"] in ("ok", "improvement") for f in found)
    bars = [f[BAR] for f in found if BAR in f]
    aside = sum(DRIFTED in f["name"] for f in found)
    apart = sum(UNSETTLED in f["name"] for f in found)
    drifted = (f", {aside} not judged (drift)" if aside else "") + (
        f", {apart} not judged (blocks apart)" if apart else ""
    )
    method = (
        "A B B A on one VM, candidate first"
        if plan.full
        else "One image after the other, a fresh server per phase"
    )
    text = (
        f"{plan.dataset} {plan.metric}, {plan.n:,} vectors, {len(plan.vectors.queries):,} queries, "
        f"M {p.m} efConstruction {p.ef_construction} efRuntime {p.ef_runtime}, on {kit.machine()['type']}: "
        f"{held} of {len(found)} rows held{drifted}. {method}"
    )
    repeats = (control or {}).get("repeats")
    if repeats:
        text += f"; control {np.median(repeats) / 1e3:.1f} s"
        if (sd := control.get("sigma")) is not None:
            warm = " after a warm-up" if control.get("warmups") else ""
            text += (
                f", σ {sd:.2%} over {len(repeats)}{warm}, Target 5's flag {load_flag(p, sd):.1%}"
            )
    if bars:
        text += f"; recall gaps count past {max(bars):.4f} (2 SE or {p.recall_margin:g})"
    idle = [
        [x["p99"] for x in (sides[w].m.get("idle") or {}).get("blocks", [])]
        for w in kit.SIDES
        if w in sides
    ]
    if all(idle) and len(idle) == 2:
        text += f"; idle KNN p99 per block: candidate {min(idle[0]):.2f}-{max(idle[0]):.2f} ms, baseline {min(idle[1]):.2f}-{max(idle[1]):.2f}"
    interval = next(
        (s.m["read interval ms"] for s in sides.values() if s.m.get("read interval ms")), None
    )
    if interval:
        text += f"; a held read counts as reads every {interval:g} ms"
    return text + (
        f"; the targets judged against {TARGETS_RELEASE}."
        if targets
        else f"; a regression check: baseline not {TARGETS_RELEASE}."
    )


def loads(m: dict) -> int | None:
    """1 when both loads held every row once with id(n) = n.i, read back bit for bit; 0 when
    either did not; None until both were checked."""
    counts = [m.get(k) for k in ("load count", "load count loaded")]
    return 0 if 0 in counts else None if None in counts else 1


def rank(findings: list[dict]) -> list[dict]:
    """Regressions worst first (furthest past their threshold), then the rest as judged. Of the
    info rows, which result.json keeps only so many of, a row drift or its own blocks set aside
    comes first, and the control, CPU steal and the blocks' spread beside the blocks last."""

    def worse(f):
        r, t = f.get("ratio"), f.get("threshold") or 1.0
        if r is None:
            return 0.0
        return -(t / r if f["direction"] == "lower_is_worse" and r else r / t)

    def tier(f):
        if DRIFTED in f["name"] or UNSETTLED in f["name"]:
            return 0
        return 2 if f["metric"] in ("control_ms", "steal_share", "spread_share") else 1

    return sorted(findings, key=lambda f: (tier(f), worse(f)))


# --- the check ----------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bench vector", description=__doc__.splitlines()[0])
    kit.add_args(parser)
    parser.add_argument(
        "--check", required=True, choices=sorted(CHECKS), help="which dataset and metric"
    )
    parser.add_argument(
        "--vectors", type=int, default=VECTORS, help="vectors loaded (fewer for a local try)"
    )
    parser.add_argument(
        "--memory", default=None, help="docker --memory for each server (a local try, e.g. 4g)"
    )
    parser.add_argument(
        "--queries", type=int, default=None, help="queries used (default every one)"
    )
    parser.add_argument(
        "--cache",
        default=os.environ.get(
            "FALKORBENCH_VECTOR_CACHE", str(Path.home() / ".cache/falkorbench/vector")
        ),
        help="dataset downloads",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset, metric, full = CHECKS[args.check]
    params, sides, errors, plan, blocks = Params(), {}, [], None, None
    client_cpus = cpus(os.environ.get("PERF_CLIENT_CPUS"))
    if client_cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, client_cpus)  # the readers inherit it

    def work():
        nonlocal plan, blocks
        if kit.input_errors(args):
            return
        raw = Path(args.out) / "raw"
        vectors = data.load(dataset, Path(args.cache).expanduser())
        if args.queries:
            vectors.queries = vectors.queries[: args.queries]
        plan = Plan(dataset, metric, full, min(args.vectors, len(vectors.base)), params, vectors)
        for slot, which in enumerate(kit.SIDES):
            sides[which] = Side(which, getattr(args, which), plan, raw, args.memory, slot)
            kit.pull(sides[which].image)
        if not full:
            for side in sides.values():
                side.run()
            return
        server = cpus(os.environ.get("PERF_SERVER_CPUS"))
        dim, size = plan.all.shape[1], params.control_bytes
        control = Control(dim, plan.control_s, size, control_cpu(server))
        try:
            blocks = Blocks(control, server, params.control_repeats, params.control_warmups)
            alternated(plan, sides["candidate"], sides["baseline"], blocks)
        finally:
            control.close()

    def build(error):
        if error:
            errors.append(error)
        targets = args.baseline.endswith(TARGETS_DIGEST)
        raw = Path(args.out) / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        artifacts = ["raw/measures.json", "raw/rows.csv"]
        reads = windows(sides, params.read_interval_step_ms)
        if reads:  # every read of every window, for a later look
            np.savez_compressed(raw / "reads.npz", **reads)
            artifacts.append("raw/reads.npz")
        found = []
        report = blocks.report if blocks else None
        if plan and len(sides) == 2:
            sd = (report or {}).get("sigma")
            found = judge(plan, sides["candidate"], sides["baseline"], targets, sd)
        measures = {w: s.m for w, s in sides.items()}
        (raw / "measures.json").write_text(
            json.dumps(
                {"params": asdict(params), "sides": measures, "control": report},
                indent=1,
                default=str,
            )
        )
        with (raw / "rows.csv").open("w", newline="") as f:
            fields = [*kit.finding("", "recall", 0, 0, "ok"), BAR]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(found)
        return kit.result(
            args.check,
            args,
            started=started,
            findings=[{k: v for k, v in f.items() if k != BAR} for f in rank(found)],
            summary=summary(plan, sides, found, targets, report),
            errors=errors,
            artifacts=artifacts,
        )

    started = kit.utc_now()
    kit.run_check(
        args.check,
        args,
        work,
        build,
        cleanup=lambda: kit.remove_labelled(f"falkorbench-vector={os.getpid()}"),
    )
    return 0
