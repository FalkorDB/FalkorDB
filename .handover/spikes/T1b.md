# T1b: where C3's degree settles, and C3's delete step with batched distances (#4030)

**Setup.** Branch `spike/vector-engine`, local only, Rust test `delete_step_arms`, no server. 200k SIFT main (M 32, R 64, width 71, efC 200, alpha 1.1), merges on one thread, 1k queries. `FALKORDB_VECTOR_DUP=1`; `WALK`, `REPASS`, `DEAD` and `GUARD` at their defaults (off, off, 1, 1). Each cycle deletes 5% of live and re-inserts the same vectors under new ids, so the live vectors are always the 200k base set. One run per cell. Three of my processes ran at once (two in the second run), at load average 13 to 16, so the counts come first and CPU is a side column. Raw output: `spike/t1b/*.out`; tables: `spike/t1b/table.py`.

## 1. Batching C3's distances (one cycle)
T1's C3 already scored each (in-neighbour, dead node) row with `pool_batch`, so it was not computing one distance at a time. **C3** batches per node instead: one batch per affected node over every live out-neighbour of its dead neighbours, the matrix read from those rows. It saves 3% of the distances and no CPU, because the lookups cost what the batching saves. **C3f** keeps T1's rows but drops T1's bookkeeping: a flat matrix, a linear top-c pass in place of full sorts, and no hash maps. That cut the CPU by 27%. All three variants produce the same graph: the same degree, recall and evaluations per query.

| arm | 1%: distances, CPU ms | 5%: distances, CPU ms | ns per distance above B's floor (1% / 5%) |
|---|---|---|---|
| A | 53.6M, 1,109 | 179.2M, 3,378 | 17.3 / 15.4 |
| B (floor) | 0, 183 | 0, 620 | — |
| C3u (T1's code) | 5.97M, 424 | 26.8M, 1,725 | 40.5 / 41.3 |
| C3 (batched per node) | 5.86M, 411 | 25.9M, 1,746 | 39.0 / 43.5 |
| **C3f** | 5.97M, 310 | 26.8M, **1,257** | 21.3 / 23.8 |

At 5%, C3f's delete step takes 15% of A's distances and 37% of A's CPU. Above the floor, it takes 23% of A's CPU. The remaining gap per distance (24 against 15 ns) was not split. Two likely causes: rows of about 36 ids run as one 32-id batch plus a 4-id remainder, and each out-neighbour's vector is looked up in the store.

## 2. Forty cycles (every 5th)
Every cycle of both arms had 0 unreachable nodes and 0 nodes with no in-link, and the guard stranded or lost no node. C3/71 is T1's rule: a list is pruned only when it exceeds the width, 71. C3/64 prunes when a list exceeds R = 64. Main as built: mean degree 37.48, 1st percentile 11, 6.7% of lists at R or more, 0.7% at the width.

| cycle | C3/71 mean / p1 deg | ≥R / at width | r@10 ef 10 (evals) | delete dist, CPU s | C3/64 mean / p1 deg | ≥R / at width | r@10 ef 10 (evals) | delete dist, CPU s |
|---|---|---|---|---|---|---|---|---|
| 1 | 39.88 / 12 | .081 / .008 | .8799 (602) | 25.8M, 2.1 | 38.72 / 12 | .040 / .001 | .8745 (590) | 35.0M, 2.3 |
| 5 | 45.49 / 15 | .132 / .014 | .8885 (640) | 34.6M, 2.5 | 43.89 / 15 | .063 / .001 | .8818 (626) | 40.5M, 2.6 |
| 10 | 47.94 / 17 | .168 / .018 | .8904 (655) | 42.2M, 3.2 | 45.83 / 17 | .078 / .001 | .8876 (641) | 48.3M, 3.1 |
| 20 | 49.05 / 18 | .190 / .019 | .8890 (667) | 45.7M, 3.5 | 46.65 / 17 | .087 / .001 | .8850 (653) | 52.1M, 3.4 |
| 30 | 49.23 / 18 | .197 / .020 | .8934 (673) | 46.9M, 3.6 | 46.76 / 17 | .089 / .001 | .8892 (656) | 53.5M, 3.6 |
| 40 | 49.27 / 17 | .197 / .020 | .8905 (678) | 47.7M, 3.8 | 46.82 / 17 | .091 / .001 | .8841 (653) | 54.5M, 3.7 |

- **The degree settles.** C3/71 levels off at about 49.2 by cycle 25; over cycles 31 to 40 its slope is +0.002 per cycle. C3/64 levels off at about 46.7 by cycle 20, with a slope of +0.009. Both settle 9 to 12 links above a fresh build.
- **The delete step's cost grows, then settles,** because more lists overflow and get pruned. C3/71 goes from 10.9k to 22.8k prunes, and C3/64 from 22.2k to 34.2k. At steady state C3/71 computes about 47M distances per cycle and C3/64 about 54M. A computed 179M in its first cycle (T1: 183M per cycle over 10 cycles), so the steady state is 26% and 30% of A's.

## 3. Recall at equal cost (checkpoints)
The bar is the as-built main, measured at 12 ef points from 10 to 150. A fresh build over the cycle-40 live set, in its id order, gives the same curve within .002 (`bar_end`). Each cell below is recall@10 (evaluations per query), then Δ: the arm's recall minus the bar's at the same number of evaluations, interpolated linearly between the bar's neighbouring points.

| ef | bar | C3/71 c10 | c20 | c40 | C3/64 c10 | c20 | c40 |
|---|---|---|---|---|---|---|---|
| 10 | .8750 (574) | .8904 (655) Δ−.016 | .8890 (667) Δ−.022 | .8905 (678) Δ−.025 | .8876 (641) Δ−.014 | .8850 (653) Δ−.021 | .8841 (653) Δ−.022 |
| 20 | .9478 (837) | .9598 (964) Δ−.002 | .9611 (981) Δ−.003 | .9592 (991) Δ−.006 | .9560 (939) Δ−.003 | .9577 (957) Δ−.003 | .9570 (962) Δ−.005 |
| 50 | .9911 (1,540) | .9956 (1,782) Δ+.001 | .9952 (1,814) Δ+.000 | .9938 (1,834) Δ−.001 | .9943 (1,734) Δ+.000 | .9940 (1,770) Δ−.001 | .9936 (1,782) Δ−.001 |
| 100 | .9985 (2,530) | .9994 (2,924) Δ+.000 | .9993 (2,981) Δ+.000 | .9989 (3,012) Δ−.000 | .9995 (2,850) Δ+.001 | .9992 (2,910) Δ+.000 | .9990 (2,932) Δ−.000 |

**The answer is no at the low end.** At each fixed ef, both arms score above the bar, but they read 12 to 18% more nodes to do it. At equal evaluations, recall at ef 10 is .014 to .025 below a fresh build, and the gap grows from cycle 10 to cycle 20. At ef 20 it is .002 to .006 below, and at ef 50 and 100 it is within ±.001. C3/64 keeps the degree 2.5 lower for 14% more delete distances. Its recall at equal cost is about the same as C3/71's (−.022 against −.025 at cycle 40, ef 10, inside the noise).

For scale, a number from T1's run (A, cycle 10, `DUP=0`): .8601 at 649 evaluations, about −.044 against this bar at equal evaluations.

## What this does not establish
- **Noise and scale.** One run per cell, and the standard error of recall@10 over 1k queries is about .003, so the change from cycle 20 to cycle 40 at ef 10 is inside the noise. Nothing ran at 1M or on x86.
- **CPU times.** They come from a loaded Mac with my own processes running in parallel. The 40 cycles ran the per-node variant (C3), not C3f, so their CPU column is C3's. Their distances are about 3% below what C3f would compute for the same graph.
- **Why the low-ef curve drifts below a fresh build.** It is not diagnosed: the extra degree, lost long links, or the merge's insert step.
- **A was not rerun for 40 cycles.** Its −.044 comes from T1's 10 cycles at `DUP=0`.
- **What is not changed or measured.** The merge's insert step is unchanged, and memory is not measured (lists are fixed width).

## Commits and time
- `98e931c72`: the batched C3 per node, `C<c>/64`, `C<c>u`, the cycles' checkpoints, the share of lists at the limit, the truth by base index, `bar0` and `bar_end`, and `run.sh`.
- `de5e6b43d`: C3f, the bar curve at more ef points (`T1_BAR_EFS`), `run2.sh` and `table.py`.
- The results commit adds this file and `spike/t1b/*.out`, `*.env` and `load.log`.
- **Time:** 14:04 to 14:20 IST by `date`, about 16 of 40 minutes. Nothing failed or was skipped. All 40 cycles ran for both arms.
