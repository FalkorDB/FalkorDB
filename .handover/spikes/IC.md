# Spike IC (#4030): why a merge insert costs several times a fold insert

**Question.** On the same machine, a fold insert costs 3–6x less CPU per vector than a merge insert. How does that gap split between graph size, search width (64 against 100) and the merge's own overhead? And is the extra cost more work (more distances) or slower work (µs per distance)?

**Setup.** Mac, 12-10, 22:49–23:05 IST, two runs. The test is `insert_cost` (`vector.rs`, test module), run by `spike/ic/run.sh`. Each cell is 5 repeats on one thread, timed by thread CPU.

## The staircase

Run 1 medians, CPU µs per vector, Mac. Run 2 is in brackets where it was repeated.

```
 fold insert, graph of 4k, width 64            37 µs   ▏
 + graph 50k                                   61      ▏+23   size
 + graph 300k                                 106 (104)▏+45   size
 + graph 1M (995k)                            153 (148)▏+47   size
 + width 100                                  202 (210)▏+49   width
 = merge's per-vector insert, 1 thread        195      ▏ −7   batched (one prune per reverse-link target)
 + merge's fixed part, over 5,000 vectors     269 (280)▏+75   walk 0.31 s, entry 0.035 s, delete step 0.027 s
 + 4 merge threads instead of 1               319 (322)▏+49   same distances, 18% more CPU
```

## Bottom line

- **Graph size is the largest step: +116 µs from 4k to 1M (4.1x).** About 60% of it is more work: distances per insert rise from 1,112 to 2,636 (2.4x). About 40% is slower work: ns per distance rise from 34 to 58 (1.7x). The slowdown starts between 16k and 50k vectors (8–25 MB of vectors), which points to the cache.
- **Search width, 64 to 100: +49 µs (1.32x).** All of it is more work: 2,636 to 3,686 distances, with ns per distance unchanged.
- **The merge's own insert costs the same as a plain insert at the same width and size.** Its per-vector part is 195 µs against 202. The merge's extra cost is entirely:
  - **A fixed part per merge, about 0.37 s at 1M on the Mac.** That's the reachability walk (0.31 s), the entry point (0.035 s) and the delete step (0.027 s, with no deletes). It's +75 µs per vector for a merge of 5,000, and would be +91 for one of 4,096 or +14 for one of 27,500 (computed, not measured). Earlier spikes reported about 1.05 s for this part on ARM.
  - **Running on 4 threads: +49 µs of CPU (+18%).** The distance counts are identical; each distance just costs more (70 against 83 ns). Wall time per vector drops from 269 to 151 µs.
- **Against the fold's real range.** WC's folds cost 43–92 µs per vector into P of up to tens of thousands. From a 50k fold insert (61 µs) to the 4-thread merge (319 µs), the 258 µs gap splits as:
  - size: 36% (+92);
  - fixed part at 5,000 vectors: 29% (+75);
  - width: 19% (+49);
  - threads: 19% (+49);
  - the batched insert: −3% (−7).
- **For fold rules, a fold insert's cost grows with the size of the graph it goes into:** 37 µs at 4k, 61 at 50k, 85 at 150k, 106 at 300k, 126 at 600k and 153 at 1M (width 64). Above 50k it adds 20–27 µs per step: 50k to 150k, to 300k, to 600k, to 1M.

## Table

Run 1 is `spike/ic/out/ic1.table.md`; run 2 (300k and 995k only) is `ic2.table.md`. Medians (min–max) over 5 repeats. Distance counts are deterministic, so they're identical across repeats and runs.

| target | width | CPU µs / vector | distances (search / prune / back edges) | ns / distance | search µs | back-edge µs | copy-on-write µs (pages) |
|---|---|---|---|---|---|---|---|
| 4k | 64 | 37.4 (37.3–37.7) | 1,112 (784 / 286 / 41) | 33.6 | 27.8 | 5.3 | 0.0 (0.0) |
| 16k | 64 | 45.7 (45.1–45.9) | 1,407 (1,039 / 300 / 68) | 32.5 | 35.0 | 6.1 | 0.0 (0.1) |
| 50k | 64 | 60.7 (59.3–63.0) | 1,649 (1,237 / 321 / 91) | 36.8 | 48.0 | 7.6 | 0.2 (0.3) |
| 150k | 64 | 84.6 (83.3–86.0) | 2,037 (1,517 / 335 / 185) | 41.5 | 69.2 | 10.0 | 0.5 (1.0) |
| 300k | 64 | 106.4 (101.2–110.2); run 2 103.6 | 2,248 (1,657 / 343 / 249) | 47.3; 46.1 | 87.7 | 13.2 | 1.1 (1.9) |
| 600k | 64 | 126.3 (120.8–131.7) | 2,467 (1,804 / 356 / 308) | 51.2 | 103.2 | 16.9 | 2.0 (3.7) |
| 995k | 64 | 153.1 (140.2–167.1); run 2 147.8 | 2,636 (1,873 / 366 / 397) | 58.1; 56.1 | 122.0 | 24.3 | 3.1 (5.5) |
| 995k | 100 | 201.9 (199.5–204.0); run 2 210.1 | 3,686 (2,617 / 610 / 459) | 54.8; 57.0 | 164.6 | 26.9 | 3.2 (5.9) |
| merge into 995k, 1 thread | 100 | 269.4 (267.8–277.5); run 2 279.9 | 3,837 | 70.2 | 175 (search + prune) | 19.0 | 28,719 of 31,250 blocks copied |
| merge into 995k, 4 threads | 100 | 318.7 (311.6–324.5); run 2 322.4; wall 150.6 | 3,837 | 83.1 | 221 (search + prune) | 18.9 | the same |

**The merge's phases, 1 thread, run 1, ms for 5,000 vectors:**
- search and prune 877, back edges 95, apply 1.3: per vector, 195 µs;
- walk 311 (no distances), entry point 35, delete step 27, block comparison 0.6: fixed, 374;
- total 1,347.

At 4 threads, search and prune take 1,106 ms of CPU; the rest is the same.

**Builds:** by the CREATE INDEX path, 8 threads: 4k 0.1 s; 50k 1.0 s; 300k 12.0 s; 600k 29.6 s; 995k 55.9 s wall, 337 s CPU (59.0 s in run 2). Peak RSS was 1.57 GB.

**Load:** the 1-minute load average was 2.3–2.9 for the 4k–300k cells and 7–17 for the 995k cells. Most of that is this run's own 8-thread build in the minute before, since the average lags. But the Mac is shared, so some may be other work. The two runs agree within 5% on every repeated cell. The per-cell loads are in `spike/ic/out/ic*.loads.txt`, with 10-second samples in `ic*.load`.

## What it doesn't establish

- **ARM.** Not run. The ARM merge's fixed part was about 1.05 s, and ARM's caches differ, so the size step's "slower work" share may be larger there.
- **The targets were built with main's build** (the batched CREATE INDEX path, width 100), not with W's insert. A P built by folds may have different neighbourhoods. FC1 measured 1,487–2,069 distances per fold insert into its P, against this run's 1,112–2,248 for 4k–300k.
- **"ns per distance" is CPU divided by distances.** It includes link reads, the visited set and sorting, not just vector reads. Its rise with size is consistent with cache misses, but it isn't isolated: no hardware counters were read.
- **The inserted vectors are SIFT1M's last 5,000 base vectors, not the query set.** The query file holds only 1,000 vectors, and the base's last 5,000 are outside every target (all targets are prefixes of at most 995k).
- **The merge ran at one size only (5,000, one round) and with no deletes.** The fixed part at other merge sizes is computed from its 0.37 s, not measured.
- **Two runs**, and the 4k–150k and 600k cells ran in one only, each with 5 repeats.

## Commits (`spike/vector-engine`, local, not pushed)

- `<pending>`: the `ic` counters (insert distances by phase and back-edge re-prunes, in `VectorIndex::insert_inner` and `back_edges`), the `insert_cost` test, and `spike/ic/` (run script, table script, outputs).
