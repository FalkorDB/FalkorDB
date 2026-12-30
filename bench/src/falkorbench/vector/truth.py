"""Exact search over the same vectors: the ground truth of every recall the scenario reports.

The distances are `vec_distance::distance`'s (graph/src/runtime/vec_distance.rs), computed in
float64 over the float32 vectors the server holds: euclidean ranks by the squared distance,
which orders rows as the distance does; cosine is 1 - cos, and 1.0 where either vector is zero,
as simsimd returns. Every live row is scored for every query, so the top k is exact.

A returned row is a hit when its exact distance is at most the k-th true distance, so a tie
at the k-th place (SIFT holds duplicate vectors) counts either row as found.
bench/tests/test_vector.py checks both against a brute force written out in plain Python.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K = 10  # recall@K: the first K rows a search returns, against the exact top K
BLOCK = 64  # queries per matrix product: 64 x 1M float64 is 512 MB
TIE = 1e-9  # relative slack on the k-th distance for a hit (float64 rounding only)


def distances(
    metric: str, queries: np.ndarray, rows: np.ndarray, norms2: np.ndarray | None = None
) -> np.ndarray:
    """(q, n) float64 distances from each query to each row, ranked as the metric ranks.
    `rows` may come as float64 already, with `norms2`, each row's squared norm."""
    q, x = queries.astype(np.float64), rows.astype(np.float64, copy=False)
    xx = (x * x).sum(1) if norms2 is None else norms2
    if metric == "euclidean":
        return np.maximum((q * q).sum(1)[:, None] - 2.0 * (q @ x.T) + xx[None, :], 0.0)
    if metric == "cosine":
        qn, xn = np.linalg.norm(q, axis=1), np.sqrt(xx)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = (q @ x.T) / qn[:, None] / xn[None, :]
        return np.where((qn[:, None] == 0) | (xn[None, :] == 0), 1.0, 1.0 - cos)
    raise ValueError(f"metric {metric!r}: euclidean or cosine")


@dataclass
class Truth:
    rows: np.ndarray  # (q, k) the exact top k, by distance then ascending row
    kth: np.ndarray  # (q,) each query's k-th distance


def exact(
    metric: str, queries: np.ndarray, vectors: np.ndarray, live: np.ndarray, k: int = K
) -> Truth:
    """The exact top k of `vectors[live]` for each query; rows are numbers into `vectors`."""
    live = np.asarray(live, dtype=np.int64)
    candidates = vectors[live].astype(np.float64)
    norms2 = (candidates * candidates).sum(1)
    top, kth = [], []
    for start in range(0, len(queries), BLOCK):
        d = distances(metric, queries[start : start + BLOCK], candidates, norms2)
        near = np.argpartition(d, k - 1, axis=1)[:, :k]
        # every row at the k-th distance competes for the last places, then ties go by row
        bound = np.take_along_axis(d, near, 1).max(1, keepdims=True)
        for i in range(len(d)):
            cut = np.flatnonzero(d[i] <= bound[i])
            order = np.lexsort((live[cut], d[i][cut]))[:k]
            top.append(live[cut][order])
            kth.append(d[i][cut][order][-1])
    return Truth(np.array(top), np.array(kth))


def hits(
    metric: str,
    queries: np.ndarray,
    vectors: np.ndarray,
    truth: Truth,
    found: list,
    live: np.ndarray,
) -> np.ndarray:
    """Per query, how many of its first k returned rows (distinct) are true neighbours. A row
    the state does not hold (a deleted one) is never a hit, however near it is."""
    k = truth.rows.shape[1]
    out = np.zeros(len(queries), dtype=np.int64)
    held = np.zeros(len(vectors), dtype=bool)  # built once: a lookup per returned row
    held[live] = True
    for i, rows in enumerate(found):
        rows = [r for r in dict.fromkeys(rows[:k]) if 0 <= r < len(held) and held[r]]
        if rows:
            d = distances(metric, queries[i : i + 1], vectors[np.asarray(rows, dtype=np.int64)])[0]
            out[i] = int((d <= truth.kth[i] + TIE * max(1.0, abs(truth.kth[i]))).sum())
    return out
