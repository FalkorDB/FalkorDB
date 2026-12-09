# FC1: fold the frozen graphs waiting behind main's merge into one pending graph (#4030)

Ran 22:40 to 23:05 IST 2026-12-09 by `date`, about 25 of 75 minutes, the builds included. Mac (Apple M5, 4
performance + 6 efficiency cores), shared: load averages 2.6-5.1 (run 1) and 2.9-4.6 (run 2) by
`spike/fc1/run*/load.log`. Binary: `cargo +1.100.0 test --release -p graph --no-run` on `365001f2a` plus this
spike's test, its mtime checked after each build (22:45:19, 22:51:53). One process per run:
- **run 1**, 22:45:34 to 22:49:50: ef 10 and 40 for every arm.
- **run 2**, 22:52:00 to 22:58:10: ef 10 / 15 / 20 / 30 / 40 / 60 / 100 / 150 for the folded arms and M, ef 10 / 20 /
  40 for A and A1. This is the run the equal-recall tables come from.

## What was folded

```
  as it is (A):     main 200k | F1 F2 F3 … F46 F47 F48 | W (empty)      a read searches 49 graphs
                                 4,000 vectors each

  folded (P1):      main 200k | P = F1 + F2 + … + F48 | W                a read searches 2 graphs
                                 P starts as a copy of F1 (its links and records); F2's vectors
                                 are inserted into it, then F3's, … F48's, one at a time, with
                                 W's own insert and settings (L_build = R = 64)

  part-way (P4):    main 200k | P = F1 … F45 | F46 F47 F48 | W           a read searches 5 graphs
  part-way (P2):    main 200k | P = F1 … F47 | F48 | W                   a read searches 3 graphs
                                 (graphs frozen since the fold's last pass, not folded yet)

  merged floor (M): one graph of main + F1 … F48, built by CREATE INDEX   1 graph
```

The 16-graph states are the same with 16.

**Built** (`vector.rs`, test module, on J2's harness):
- `fc1_fold(base, graphs, store, recount)`:
  - P is a copy of `base`. A freeze drops a frozen graph's in-degrees, and W's insert needs them for its
    reachability guard, so with `recount` they are recounted first (0.8-1.5 ms).
  - Then, per graph, oldest first, its tombstones and dead records mark the id dead in P, and its live
    records are inserted one at a time by `VectorIndex::insert`: W's insert, with the frozen graphs' params,
    which are W's (`FALKORDB_VECTOR_W_LBUILD=64`). An older record of the id in P is removed first, so the newest
    record per id wins.
  - **This harness has no deletes or rewrites.** The tombstone and newest-wins paths never ran.
  - It runs single-threaded, timed by thread CPU, wall and distance count per folded graph.
- **Incremental passes:** P4's P = F1 + … + F(n−3); P2's P = a copy of it + F(n−2), F(n−1); P1's P = a copy of that
  + Fn. So P1's P is what one fold of all n graphs builds. Each copy shares pages until written, and the
  copy-on-write cost is inside the fold's time.
- **`fold_backlog`:**
  - J2's `dead_checks_and_beams` setup, copied with the same seeds and order. A reproduces J2's recall,
    distances and lookups exactly: random 16 at ef 10, .9061 / 4,796 / 91,245; topics 48, .9814 / 14,919 / 758,831.
  - Arms, all through the existing per-graph search: A = `VectorSet::query`; A1, P1m, P4m = `query_j2` mode 1
    (the newest-graph map, rebuilt for each arm's list before its pass, outside the timing).
  - Every arm is warmed with one unmeasured pass. Then each round runs every arm in order, A first, over
    the 1,000 queries on one thread.
  - **Recall, distances and lookups were identical across rounds in every cell of both runs.**
- J1/J2's settings (`spike/fc1/run.sh`: MW's switches, `P1_EARLY=0`, `P1_STAMPS=1`).

## Bottom line

- **Folded, a read over the backlog costs about a tenth of today's at the same recall.**
  - At A's ef-10 recall, main + P (P1) takes **0.05-0.19x** A's time and **0.10-0.29x** its distances.
  - At A's ef-20 recall, **0.07-0.20x** and **0.11-0.31x**.
  - The more graphs were waiting, the larger the saving: 48 graphs 0.05-0.07x, 16 graphs 0.18-0.20x.
  - It holds on topics as well as random, where the joint search (J2) saved nothing on topics.
  - Absolute µs per query at A's ef-10 recall, A → P1:
    - random 16: 258 → 48; random 48: 932 → 67;
    - topics 16: 428 → 79; topics 48: **2,508 → 133**.
- **Graphs not folded yet cost a little.** P4 (P plus the 3 newest graphs) takes 0.09-0.33x A's time; P2,
  0.06-0.24x.
- **P1 is 1.2-1.7x the merged floor.** At equal recall, P1 takes 1.20-1.69x M's time (1.26-1.65x its
  distances), and P4 2.0-2.8x. M is one CREATE INDEX graph of everything, 0.04-0.13x A's time.
- **W's settings cost P no recall.**
  - At equal ef, P1 recalls more than M (e.g. ef 10: random 48 .8889 vs .8533; topics 48 .8965 vs
    .8765), because it searches two graphs.
  - P1 reaches every A target by ef 89 or lower, and .9982-.9997 at ef 150, M .9968-.9997.
- **Once folded, the newest-graph map adds almost nothing:**
  - P1m = P1 within 0.01x of A's time in every cell (e.g. 0.18x vs 0.19x);
  - P4m 0.30x vs P4 0.33x at random 16, equal at topics 48;
  - against A1, the map alone, which saves 15-62% on the graphs as they are (0.38-0.86x A).
  - **Why:** today's check does about one lookup per newer graph per distance. With 2-5 graphs that is 3-7
    lookups per distance, against 50 with 48 graphs.
- **The fold costs 54-107 µs of CPU per vector on one thread: 9,400-18,500 vectors/s.**
  - That is 2.7-5.3x MW's writer at full speed (3,500 vectors/s), and 1.8-3.2x a W insert in the same run
    (29.6-33.5 µs).
  - The cost grows with P: 38-49 µs per vector while P is 4-8k, and 66-125 µs for the last graph folded (P at
    60k-188k).
  - Distances per vector: 1,487-2,069, against a W insert's 767-820.
  - Runs 1 and 2 agree within 1-3%, except random 16 (62.6 vs 54.2 µs).
- **Surprise:** the per-vector fold cost on topics 48 (106.5 µs) is 1.5x random 48's (72.1). Topic-clustered
  inserts make denser neighbourhoods, so each insert's search and back-edge prunes do more distances (2,069 vs
  1,768 per vector).

## At equal recall (run 2)

Cost of each arm at A's recall at ef 10 / ef 20, against A's own cost there: distances, wall time (CPU in
brackets), and the ef at which the arm reaches it (linear between the two measured ef points that bracket the
recall).

**At A's ef-10 recall**

| state | A recall | A distances, µs/q | A1 | P1 | P1m | P2 | P4 | P4m | M |
|---|---|---|---|---|---|---|---|---|---|
| random, 16 | .9061 | 4,796, 258 | 1.00x, 0.85x (0.85x) | 0.23x, 0.19x (0.19x) at ef 11 | 0.23x, 0.18x (0.18x) at ef 11 | 0.28x, 0.23x (0.23x) at ef 11 | 0.39x, 0.33x (0.33x) at ef 11 | 0.39x, 0.30x (0.30x) at ef 11 | 0.15x, 0.12x (0.12x) at ef 14 |
| random, 48 | .9406 | 13,789, 932 | 1.00x, 0.71x (0.71x) | 0.10x, 0.07x (0.07x) at ef 16 | 0.10x, 0.07x (0.07x) at ef 16 | 0.12x, 0.09x (0.09x) at ef 15 | 0.17x, 0.12x (0.12x) at ef 15 | 0.17x, 0.12x (0.12x) at ef 15 | 0.07x, 0.05x (0.05x) at ef 23 |
| topics, 16 | .9680 | 5,267, 428 | 1.00x, 0.71x (0.71x) | 0.29x, 0.18x (0.18x) at ef 19 | 0.29x, 0.18x (0.18x) at ef 19 | 0.36x, 0.23x (0.23x) at ef 19 | 0.46x, 0.33x (0.33x) at ef 16 | 0.46x, 0.30x (0.30x) at ef 16 | 0.20x, 0.13x (0.13x) at ef 25 |
| topics, 48 | .9814 | 14,919, 2,508 | 1.00x, 0.38x (0.38x) | 0.16x, 0.05x (0.05x) at ef 36 | 0.16x, 0.05x (0.05x) at ef 36 | 0.19x, 0.06x (0.06x) at ef 34 | 0.25x, 0.09x (0.09x) at ef 32 | 0.25x, 0.09x (0.09x) at ef 32 | 0.10x, 0.04x (0.04x) at ef 39 |

**At A's ef-20 recall**

| state | A recall | A distances, µs/q | A1 | P1 | P1m | P2 | P4 | P4m | M |
|---|---|---|---|---|---|---|---|---|---|
| random, 16 | .9676 | 6,788, 381 | 1.00x, 0.86x (0.86x) | 0.23x, 0.19x (0.19x) at ef 22 | 0.23x, 0.18x (0.18x) at ef 22 | 0.28x, 0.23x (0.23x) at ef 22 | 0.40x, 0.32x (0.32x) at ef 22 | 0.40x, 0.30x (0.30x) at ef 22 | 0.16x, 0.13x (0.13x) at ef 28 |
| random, 48 | .9789 | 19,360, 1,415 | 1.00x, 0.75x (0.75x) | 0.11x, 0.07x (0.07x) at ef 30 | 0.11x, 0.07x (0.07x) at ef 30 | 0.13x, 0.09x (0.09x) at ef 29 | 0.18x, 0.12x (0.12x) at ef 29 | 0.18x, 0.12x (0.12x) at ef 29 | 0.08x, 0.06x (0.06x) at ef 47 |
| topics, 16 | .9901 | 7,313, 667 | 1.00x, 0.73x (0.73x) | 0.31x, 0.20x (0.20x) at ef 36 | 0.31x, 0.19x (0.19x) at ef 36 | 0.37x, 0.24x (0.24x) at ef 35 | 0.48x, 0.33x (0.33x) at ef 31 | 0.48x, 0.31x (0.31x) at ef 31 | 0.22x, 0.13x (0.13x) at ef 47 |
| topics, 48 | .9956 | 20,755, 3,746 | 1.00x, 0.40x (0.40x) | 0.22x, 0.07x (0.07x) at ef 89 | 0.22x, 0.07x (0.07x) at ef 89 | 0.26x, 0.09x (0.09x) at ef 86 | 0.32x, 0.12x (0.12x) at ef 80 | 0.32x, 0.12x (0.12x) at ef 80 | 0.13x, 0.04x (0.04x) at ef 92 |

**Absolute µs per query (distances) at equal recall,** run 2:

| state | target | A | A1 | P1 | P4 | M | P1 / M time | P4 / M time |
|---|---|---|---|---|---|---|---|---|
| random, 16 | ef-10 .9061 | 258 (4,796) | 219 | 48 (1,081) | 85 (1,876) | 31 (717) | 1.56x | 2.72x |
| random, 48 | ef-10 .9406 | 932 (13,789) | 664 | 67 (1,401) | 113 (2,331) | 48 (1,020) | 1.41x | 2.35x |
| topics, 16 | ef-10 .9680 | 428 (5,267) | 306 | 79 (1,521) | 142 (2,447) | 57 (1,057) | 1.40x | 2.52x |
| topics, 48 | ef-10 .9814 | 2,508 (14,919) | 942 | 133 (2,425) | 232 (3,785) | 90 (1,511) | 1.47x | 2.57x |
| random, 16 | ef-20 .9676 | 381 (6,788) | 326 | 74 (1,570) | 123 (2,682) | 51 (1,100) | 1.45x | 2.42x |
| random, 48 | ef-20 .9789 | 1,415 (19,360) | 1,059 | 101 (2,036) | 171 (3,407) | 84 (1,615) | 1.20x | 2.04x |
| topics, 16 | ef-20 .9901 | 667 (7,313) | 488 | 131 (2,271) | 223 (3,540) | 89 (1,613) | 1.47x | 2.51x |
| topics, 48 | ef-20 .9956 | 3,746 (20,755) | 1,502 | 276 (4,605) | 449 (6,666) | 164 (2,787) | 1.69x | 2.75x |

**Recall by ef** (run 2, P1 and M; the other arms in `spike/fc1/run2/tables.md`):

| state | arm | ef 10 | 15 | 20 | 30 | 40 | 60 | 100 | 150 |
|---|---|---|---|---|---|---|---|---|---|
| random, 16 | P1 | .8920 | .9413 | .9635 | .9826 | .9894 | .9963 | .9989 | .9997 |
| random, 16 | M | .8710 | .9203 | .9468 | .9726 | .9853 | .9952 | .9986 | .9997 |
| random, 48 | P1 | .8889 | .9352 | .9578 | .9793 | .9874 | .9940 | .9974 | .9982 |
| random, 48 | M | .8533 | .9040 | .9303 | .9609 | .9743 | .9879 | .9947 | .9968 |
| topics, 16 | P1 | .9186 | .9545 | .9716 | .9863 | .9929 | .9970 | .9987 | .9991 |
| topics, 16 | M | .8917 | .9339 | .9561 | .9798 | .9880 | .9941 | .9977 | .9988 |
| topics, 48 | P1 | .8965 | .9364 | .9567 | .9757 | .9853 | .9925 | .9968 | .9984 |
| topics, 48 | M | .8765 | .9222 | .9445 | .9694 | .9822 | .9914 | .9967 | .9980 |

A's recall: random 16 .9061 / .9676 / .9904, random 48 .9406 / .9789 / .9941, topics 16 .9680 / .9901 / .9973,
topics 48 .9814 / .9956 / .9986 at ef 10 / 20 / 40 (J2's).

## Same ef (run 1, ef 10; the A comparison J2 used)

| state | A µs/q (lookups/q) | A1 | P1 | P2 | P4 | M |
|---|---|---|---|---|---|---|
| random, 16 | 275 (91,245) | 0.82x | 0.19x (3,178) | 0.27x | 0.35x | 0.10x |
| random, 48 | 938 (695,544) | 0.73x | 0.06x (3,333) | 0.07x | 0.10x | 0.03x |
| topics, 16 | 440 (99,792) | 0.72x | 0.12x (3,342) | 0.16x | 0.25x | 0.07x |
| topics, 48 | 2,720 (758,831) | 0.36x | 0.02x (3,432) | 0.03x | 0.04x | 0.01x |

At the same ef the folded arms recall less than A (e.g. topics 48 at ef 10: P1 .8965, A .9814), so these ratios
overstate the saving. Use the equal-recall tables above. Every arm beat A in 3 of 3 rounds in every cell of
both runs (wall time).

## The fold (single thread, both runs)

| state | vectors folded | P live (P4 / P2 / P1) | CPU µs per vector, run 2 (run 1) | vectors/s (CPU), run 2 | distances per vector | per folded graph, first → last | W insert CPU µs / distances per vector (same run) |
|---|---|---|---|---|---|---|---|
| random, 16 | 60,000 | 52,000 / 60,000 / 64,000 | 54.2 (62.6) | 18,463 | 1,487 | 38.3 → 66.4 | 29.6 / 767 |
| random, 48 | 188,000 | 180,000 / 188,000 / 192,000 | 72.1 (73.5) | 13,864 | 1,768 | 38.0 → 92.8 | 29.7 / 786 |
| topics, 16 | 60,000 | 52,000 / 60,000 / 64,000 | 81.1 (83.4) | 12,329 | 1,737 | 49.2 → 106.6 | 32.7 / 791 |
| topics, 48 | 188,000 | 180,000 / 188,000 / 192,000 | 106.5 (107.4) | 9,391 | 2,069 | 45.2 → 124.5 | 33.5 / 820 |

- The in-degree recount: 0.8-1.5 ms per fold, once.
- Wall time equals CPU time within 0.5%.
- For scale:
  - K1 measured a W insert through the server at 38 / 55 / 78 µs with W at 1k / 4k / 16k (Mac);
  - MW's merge costs about 1,220 µs of CPU per vector (ARM, 4 threads, main 0.75-1M).

## What it does not establish

- **Fold CPU contending with main's merge** (and with readers) on the build pool. The fold ran alone on
  one thread. Whether a fold thread slows the merge into main, and so the backlog, is not measured.
- **Deletes and rewrites.** There are none in these states. The fold's tombstone path and its newest-wins
  removal never ran, and A1's dead path never fired (as in J2).
- **A P larger than ~190k.** MW's backlog reached 48 graphs of 5,000 at 1M, and P keeps growing for as long as
  main's merge runs. The fold's cost per vector rose with P (to 93-125 µs at 188k) and was not measured
  beyond.
- **ARM.** Mac only.
- **The next merge into main taking P** instead of 16-48 graphs: its time and the merged main's recall.
- **Publishing P as a version.** The readers' copy-on-write cost while a fold rewrites P's blocks is
  inside the fold's time, not seen from a reader.
- **P's entry point:** W's rule (the medoid recomputed at powers of two) was kept, not checked.
- **Insert order:** within a folded graph, records went in id order. For random that is the order W
  received them; for topics it is not.
- **Interpolation:** the equal-recall points are linear between two measured ef points (run 2's ef grid:
  10 / 15 / 20 / 30 / 40 / 60 / 100 / 150).
- **M** is a CREATE INDEX build of everything, not the main a real merge publishes.
- **Noise:** a shared Mac (load 2.6-5.1), 3 rounds, performance or efficiency core not pinned.
  - Recall and distances are deterministic.
  - Wall-time ratios within about ±10% are not distinguishable.
  - The equal-recall ratios found here (0.04-0.33x) are far outside that.
- **Generality:** SIFT d128 only, 1,000 queries, main 200k, F 4,000, W empty, one seed for topics.

## Commits

`93328d1b7`:
- `fc1_fold` and the test `fold_backlog` in `vector.rs`;
- `spike/fc1/run.sh`, `tables.py` and `binary.sha` (run 2's binary);
- `run1/` and `run2/` (raw output, stderr, load log, `run.env`, tables).

Then this report. Local only, nothing pushed.
