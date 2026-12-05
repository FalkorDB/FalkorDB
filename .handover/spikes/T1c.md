# T1c: prune the lists C3 touches (#4030)

## Bottom line
- At cycle 20, C3p's recall at equal distances is **−.023 / −.006 / +.001 / −.000** from a fresh build at ef 10 / 20 / 50 / 100's cost (C3: −.022 / −.003 / +.000 / +.000). Its mean degree is **30.2** (fresh 37.5, C3 49.2; C3 at cycle 20 in this run: 49.05).
- Its delete step costs **72.2M distances and 1.78 s CPU** per 5% cycle at steady state (mean of cycles 16 to 20): **40%** of A's distances and **45%** of A's CPU, **154%** of C3's distances and **83%** of C3's CPU.

So pruning the touched lists does not make the graph as efficient as a fresh build. It removes C3's extra degree, then goes past the fresh build: the degree ends 7 below it, as A's re-prune does. The gap at ef 10's cost stays the same as C3's (−.023 against −.022). At ef 20 it is at the edge of equal (−.006). At ef 50 and 100 it is equal. Its degree has not settled: +0.064 per cycle over cycles 11 to 20.

**Setup.** Branch `spike/vector-engine`, Rust test `delete_step_arms`, no server. 200k SIFT main (M 32, R 64, width 71, efC 200, alpha 1.1), merges on one thread, 1k queries. `DUP=1 DEAD=1 WALK=1`, GUARD 1. **C3p** is C3f's code: after C3 adds its links, every list that gained a link is RobustPruned (alpha 1.1, to R 64) over its own live links plus the additions. That covers p's side and the side of d's in-neighbours. Lists that only lost dead links are not pruned (504 of 140,226 at cycle 20). Three processes ran at once: the one cycle, 20 cycles of C3p, and 20 cycles of C3f (C3 under the same settings and load). Load average was 2.8 at the start and 5.3 to 7.0 during the run, mostly my own three processes. Counts come first; CPU is a side column. Equal-cost deltas are linear on T1b's 12-point bar curve (`spike/t1b/bar0_curve.out`). C3p's ef-10 point (553 evaluations) sits below the bar's cheapest point (574), so its −.023 extrapolates the bar's first segment. Cross-check: C3p's own curve at 574 evaluations also gives −.023.

## One cycle (raw: `spike/t1c/one_cycle.out`)
Every cell had 0 unreachable nodes, 0 nodes with no in-link, 0 unmarked by the walk, and nothing stranded or lost.

| arm | del | lists pruned / rewritten | delete dist | CPU ms | mean / p1 deg | r@10 ef 10 / 50 / 100 | evals/q |
|---|---|---|---|---|---|---|---|
| A | 1% | 60,985 / 60,985 | 53.6M | 1,062 | 34.17 / 10 | .8642 / .9904 / .9983 | 550 / 1,467 / 2,415 |
| C3f | 1% | 2,449 / 60,985 | 6.0M | 348 | 37.92 / 11 | .8780 / .9911 / .9986 | 578 / 1,549 / 2,541 |
| **C3p** | 1% | 59,232 / 60,985 | 31.5M | 770 | 33.58 / 10 | .8618 / .9903 / .9983 | 541 / 1,439 / 2,367 |
| bar | 1% | | | | 37.47 / 11 | .8737 / .9917 / .9987 | 576 / 1,540 / 2,527 |
| A | 5% | 154,713 / 154,713 | 179.2M | 3,964 | 31.03 / 10 | .8437 / .9907 / .9982 | 546 / 1,441 / 2,375 |
| C3f | 5% | 10,845 / 154,713 | 26.8M | 1,466 | 39.52 / 12 | .8767 / .9925 / .9988 | 599 / 1,587 / 2,583 |
| **C3p** | 5% | 152,984 / 154,713 | 83.5M | 2,178 | 27.95 / 9 | .8350 / .9891 / .9978 | 501 / 1,307 / 2,153 |
| bar | 5% | | | | 37.48 / 11 | .8706 / .9914 / .9985 | 570 / 1,531 / 2,510 |

## Twenty cycles (every 5th; raw: `cycles_c3p.out`, `cycles_c3f.out`; tables: `table.out`)
Every cycle of both arms had 0 unreachable nodes, 0 nodes with no in-link, and nothing stranded, rescued or lost. This C3f run reproduces T1b's C3/71 graph exactly (same degree, recall and evaluations at every cycle). Its distances are 3% above T1b's, as T1b predicted.

| cycle | C3p mean / p1 deg | ≥R | r@10 ef 10 (evals) Δ | delete dist, CPU s | C3f mean / p1 deg | ≥R | r@10 ef 10 (evals) Δ | delete dist, CPU s |
|---|---|---|---|---|---|---|---|---|
| 1 | 29.40 / 9 | .014 | .8458 (520) −.008 | 83.2M, 2.34 | 39.88 / 12 | .081 | .8799 (602) −.006 | 26.7M, 1.42 |
| 5 | 28.83 / 8 | .019 | .8450 (531) −.013 | 65.1M, 1.74 | 45.49 / 15 | .132 | .8885 (640) −.013 | 35.8M, 1.86 |
| 10 | 29.45 / 8 | .026 | .8447 (546) −.019 | 69.2M, 1.85 | 47.94 / 17 | .168 | .8904 (655) −.016 | 43.6M, 2.28 |
| 15 | 29.87 / 8 | .030 | .8485 (554) −.018 | 71.5M, 2.12 | 48.74 / 18 | .183 | .8949 (666) −.016 | 46.5M, 2.12 |
| 20 | 30.15 / 8 | .032 | .8439 (553) −.023 | 72.7M, 1.81 | 49.05 / 18 | .190 | .8890 (667) −.022 | 47.2M, 2.09 |

**Checkpoints:** recall@10 (evaluations) and Δ against the 12-point bar at equal evaluations. C3 is this run's C3f, which is identical to T1b's C3/71 at these cycles.

| ef | bar | C3p c10 | C3p c20 | C3 c10 | C3 c20 |
|---|---|---|---|---|---|
| 10 | .8750 (574) | .8447 (546) −.019 | .8439 (553) −.023 | .8904 (655) −.016 | .8890 (667) −.022 |
| 20 | .9478 (837) | .9369 (788) −.003 | .9363 (803) −.006 | .9598 (964) −.002 | .9611 (981) −.003 |
| 50 | .9911 (1,540) | .9905 (1,449) +.003 | .9899 (1,485) +.001 | .9956 (1,782) +.001 | .9952 (1,814) +.000 |
| 100 | .9985 (2,530) | .9985 (2,403) +.000 | .9981 (2,469) −.000 | .9994 (2,924) +.000 | .9993 (2,981) +.000 |

- **The degree drops, then creeps up.** C3p prunes 99% of the lists it rewrites. Its degree falls to 28.6 by cycle 2 and then climbs about 0.06 per cycle, reaching 30.15 at cycle 20. It has not settled. Its delete distances climb with it, from 64.8M at cycle 2 to 72.7M at cycle 20.
- **CPU.** C3p computes 54% more distances than C3f but uses 17% less delete-step CPU. This was not split. C3p's graph is sparser, so C3's in × out matrices are smaller, and the prune's distances go through `pool_batch`. That is a guess, not measured.

## What this does not establish
- **Noise and scale.** One run per cell. The standard error of recall@10 is about .003, so the movement from cycle 10 to 20 is inside the noise. 200k only, Mac only, no x86.
- **Where C3p's degree settles,** and what its delete step costs once it has (20 cycles only).
- **The bar below 574 evaluations** is not measured: ef cannot go below k = 10. C3p's ef-10 delta is an extrapolation, cross-checked once.
- **A's steady state.** A ran one cycle here. "45% of A's CPU" uses that cycle from the same run; T1's 10 cycles of A averaged 183M distances per cycle, so the distance share holds within 2%.
- **CPU times** come from a Mac with three of my processes running at once.
- **Why the pruned lists end below a fresh build's degree.** A fresh build's lists also hold reverse links appended without a prune. That is consistent with A's 31.0, but not shown.

## Commits and time
- `6a39af022`: arm `C3p` (`delstep_code` flag 0x800, `prune_changed` in `delstep_c_batched`), `spike/t1c/run.sh` and `table.py`. The results commit adds this file and `spike/t1c/*.out`, `*.env`, `load.log` and `table.out`.
- **Time:** 16:04 to about 16:14 IST by `date`, about 10 of 30 minutes. All runs completed, and nothing was skipped.
