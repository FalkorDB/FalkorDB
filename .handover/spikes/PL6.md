# PL6 (#4030): mode 5's writer cap on the Mac: no cap, and a paced writer

Ran 20:35 to 21:30 IST on 12-11, on the Mac. Approved at 20:35 IST.

**Why.** On ARM (AR), mode 5's hard cap held the full-speed writer for whole merges. Write p99 was 4.2-4.4 s and max 8.7-10 s, against the release's 1.4-1.5 s. So:
1. What happens with the writer cap off (no waits for graphs or vectors)?
2. Does pacing the writer keep write p99 and max low while reads and the backlog stay bounded?

## Bottom line

**1. With the cap off (N), the waits move from the writes to the reads and the tail.**
- **Writes:** flat, p99 114 ms and max 132 ms; the load took 93.5 s.
- **But nothing bounds the backlog:**
  - 305,000 vectors were not in main at the last write.
  - Graphs per read reached p99 8 and max 9, because sealed Ps (50,000 each) queue behind the merge.
  - Read p99 rose 50% (1.45 against 0.95-1.13 ms).
  - One graph came 38.8 s after the last write, against 8.7-9.1 s with the cap.
- **The total time is the same:** from the first write to one graph, 132.3 s against 130.9-136.3 with the cap. The merger's throughput sets it (7,300-7,500 vectors/s in every arm).

**2. Pacing removes the hard stops and keeps reads and the backlog where the cap kept them.**
- **No hard-cap hits** in any of the 6 paced runs.
- **Writes:** p99 307-352 ms and max 320-641 ms, against the hard cap's 1,192-1,641 ms and 2,948-3,304 ms. There were no writes over 1 s, against 12-15 per run with the cap.
- **Reads:** p99 0.94-1.04 ms, with at most 4 graphs per read.
- **Backlog:** the most not in main was 70,000-74,000.
- **One graph:** 6.2-6.8 s after the last write.
- **What sets the write p99:** the waits at r/2, above 3/4 of the cap. There a write cycle is n / (r/2), about 300 ms.

**A side finding:** on this driver, a write that waits 10 ms or more loses its cached plan and parses its 600 KB query again, which adds about 64 ms.
- The cause: the reader's distinct KNN texts evict the plan from the 25-entry plan cache.
- It costs the hard-cap arms too.
- Confirmed with `CACHE_SIZE 1000` (arm PK).

## What was run

- **Load:** 1M SIFT in 1,000 writes of UNWIND 1,000, one writer at full speed, one reader at KNN k 40 throughout. Mode 5, 2 merge threads (`FALKORDB_VECTOR_MERGE_THREADS=2`), so the Mac's merger:writer ratio (about 0.7) is close to ARM's.
- **Arms:**
  - **C:** mode 5 as it is, with the hard cap (more than 16 graphs besides main, or more than max(10% of main, 65,536) vectors not in main). The control.
  - **N:** the writer cap off (`FALKORDB_VECTOR_NOCAP=1`, new, off by default). No writer waits at all.
  - **P:** the paced writer (`FALKORDB_VECTOR_PACE=1`, new, off by default), with the hard cap left behind it as the backstop.
- **First build** (`pl6.so`, the source of `abe129254`): C, N, P, then Pb and Cb (20:44-20:58 IST), one server at a time. Every arm loaded a copy of the same bytes.
- **Second build** (`pl6b.so`, the source of `72833a33f`, which adds only the off-by-default spin switch). These arms were added to explain the side finding:
  - **P2:** P again.
  - **PS:** P with the paced wait spinning instead of sleeping (`FALKORDB_VECTOR_PACE_SPIN=1`).
  - **P3 and C3:** P and C again, with `GRAPH.DEBUG MVCC_STATS` around the load.
  - **PK:** P with `CACHE_SIZE 1000`.
  - Order: P2, PS (21:02-21:08), P3, C3 (21:08-21:14), PK (21:14-21:17).
- **Driver:** PL5's, copied to `spike/pl6/pl6.py`, with the 12 GB RSS cap. Runner `spike/pl6/run.sh`, run from a copy.

## The pacer as built

As proposed:
- **Soft limit S** = half the vector cap = max(5% of main, 32,768) vectors not in main. The hard cap is unchanged and stays as the backstop.
- **Merger rate r** = vectors merged / merge wall time over the last 4 published merges. Vectors are the records the merge took; wall time runs from merge start to publish. No pacing until the first merge publishes.
- **The wait.** Above S, a write waits until `t_next`; the write of n vectors then sets `t_next` = max(release, `t_next`) + n / r. Above 3/4 of the hard cap, r / 2. At or below S there is no wait, and `t_next` resets.
- **Where:** in `MvccGraph::wait_vector_cap`, where the hard-cap wait was, holding no lock and not the GIL. These writes run as concurrent writers, so the wait in `process_write_queued_query` is the one that runs. The hard-cap check follows the paced wait.
- **Logging:** each wait is a `wait` row in VFOLDLOG with `reason` (paced, cap_graphs, cap_vecs, cap_both), ns, backlog, r, n, half (r/2 used) and early.

**Changed from the proposal, and why:**
- **A write's n is charged at the next write's wait.** n is not known until the write has run. With one writer this gives the same schedule (write k+1 waits until write k's release + n_k / r).
- **The first write above S passes at once,** since `t_next` was reset.
- **A paced wait ends early when a merge publish brings the backlog to S or below,** and `t_next` resets. This follows "below S there is no wait". It ended 7-20 waits per run.

## The table (first build: C, Cb, N, P, Pb)

| | C: hard cap (control) | Cb: hard cap, repeat | N: no writer cap | P: paced | Pb: paced, repeat |
|---|---|---|---|---|---|
| **write latency p50 / p99 / p99.9 / max, ms** | 89.6 / **1,191.9** / 3,277.0 / **3,304.2** | 94.0 / **1,411.9** / 2,908.6 / **3,026.4** | 91.9 / **113.9** / 129.8 / **132.3** | 95.9 / **352.4** / 415.6 / **641.2** | 94.9 / **335.2** / 381.1 / **390.3** |
| writes over 1 s / over 0.5 s | 12 / 18 | 14 / 19 | 0 / 0 | 0 / 1 | 0 / 0 |
| **writer waits, paced** (count; total; max) | 0 | 0 | 0 | 330; 16.70 s; 242 ms | 297; 16.71 s; 219 ms |
| **writer waits, hard cap by graphs** | 0 | 0 | 0 | **0** | **0** |
| **writer waits, hard cap by vectors** | 20; 29.17 s; 3,147 ms | 19; 27.66 s; 2,865 ms | 0 | **0** | **0** |
| the pacer | – | – | – | r 2,993-9,063 vectors/s (median 6,494); 46 waits at r/2; 15 ended early; wait p50 43 ms | r 3,174-9,195 (median 6,917); 45 at r/2; 13 ended early; wait p50 50 ms |
| **reads during the load, p50 / p99 / p99.9 ms** | 0.50 / 0.98 / 1.72 | 0.52 / 0.95 / 1.56 | 0.67 / **1.45** / 1.96 | 0.51 / 1.04 / 2.57 | 0.51 / 0.94 / 1.33 |
| **graphs per read during the load: mean; median, p99, max** | 3.16; 3, 4, 5 | 3.16; 3, 4, 5 | **4.07; 4, 8, 9** | 3.14; 3, 4, 4 | 3.14; 3, 4, 4 |
| graphs per read, time-averaged split: main + merge input + sealed waiting + open P + fold inputs + waiting | 1 + 0.97 + 0.11 + 0.85 + 0.48 + 0.00 = 3.41 | 1 + 0.96 + 0.08 + 0.88 + 0.48 + 0.00 = 3.40 | 1 + 0.95 + **1.28** + 0.97 + 0.67 + 0.02 = 4.88 | 1 + 0.96 + 0.00 + 0.97 + 0.43 + 0.00 = 3.36 | 1 + 0.96 + 0.00 + 0.96 + 0.42 + 0.00 = 3.35 |
| reads in the 30 s after the last write, p50 / p99 / p99.9 ms | 0.34 / 0.57 / 0.84 | 0.34 / 0.57 / 0.82 | 0.65 / 0.98 / 1.35 | 0.34 / 0.49 / 0.75 | 0.34 / 0.56 / 0.86 |
| **load time, s** | 121.8 | 124.5 | **93.5** | 131.3 | 128.7 |
| merges: count; vectors p50, max | 55; 9,000, 48,000 | 56; 8,500, 47,000 | 51; 6,000, 50,000 | 63; 12,000, 36,000 | 63; 14,000, 38,000 |
| merge wall time p50, max | 0.87 s, 6.90 s | 0.89 s, 6.77 s | 0.69 s, 7.96 s | 1.44 s, 6.13 s | 1.64 s, 6.02 s |
| merge CPU per vector | 228 µs | 233 µs | 232 µs | 237 µs | 235 µs |
| seals: at a step's publish / on request / at P_MAX / quiet | 27 / 17 / 0 / 11 | 28 / 14 / 0 / 14 | 31 / 6 / **13** / 1 | 31 / 32 / 0 / 0 | 36 / 26 / 0 / 1 |
| **most vectors not in main** | 88,000 | 88,000 | **305,000** | 72,000 | 72,000 |
| not in main at the last write (sampled) | 82,000 | 78,000 | 305,000 | 72,000 | 52,000 |
| share of the load's 1 s samples above S / above 3/4 of the cap / above the cap | 79% / 52% / 25% | 80% / 47% / 22% | 76% / 72% / 66% | 68% / 9% / **0%** | 67% / 9% / **0%** |
| **last write → one graph, s** | 9.1 | 9.1 | **38.8** | 6.2 | 6.8 |
| first write → one graph, s | 130.9 | 133.6 | 132.3 | 137.5 | 135.6 |
| merger throughput during the load, vectors/s | 7,536 | 7,404 | 7,431 | 7,070 | 7,365 |
| a write's own time (latency less its waits), p50 / p99 / max, ms | 89.6 / 154.5 / 804.0 | 94.0 / 161.1 / 196.1 | 91.9 / 113.9 / 132.3 | 95.3 / 184.1 / 641.2 | 94.8 / 177.8 / 205.5 |
| writer CPU per vector | 91.1 µs | 96.4 µs | 93.0 µs | 113.2 µs | 111.5 µs |
| recall@10 ef 10 / 40 / 100 | .8274 / .9708 / .9948 | .8281 / .9738 / .9950 | .8254 / .9718 / .9945 | .8283 / .9704 / .9947 | .8259 / .9707 / .9950 |
| RSS peak, MiB | 1,698 | 1,675 | 1,656 | 1,699 | 1,663 |
| Mac load average (1 min) | 2.4-6.1 | 4.2-5.3 | 3.8-9.0 | 4.0-12.5 | 4.8-13.0 |

## The second build (P2, PS, P3, PK, C3): the main rows

| | P2: paced | PS: paced, the wait spins | P3: paced | PK: paced, CACHE_SIZE 1000 | C3: hard cap |
|---|---|---|---|---|---|
| **write latency p50 / p99 / p99.9 / max, ms** | 92.9 / 332.2 / 374.7 / 377.8 | 95.0 / 329.2 / 370.4 / 385.5 | 93.9 / 340.2 / 372.0 / 372.6 | 119.4 / **307.5** / 319.3 / **320.1** | 95.2 / 1,641.0 / 2,733.7 / 2,948.4 |
| writer waits (paced; hard cap by graphs; hard cap by vectors) | 308, 17.39 s, max 220 ms; 0; 0 | 329, 17.43 s, max 227 ms; 0; 0 | 315, 17.21 s, max 221 ms; 0; 0 | 540, 33.28 s, max 230 ms; 0; 0 | 0; 0; 20, 30.01 s, max 2,792 ms |
| **writes that waited 10 ms or more: the rest of the write after the wait, p50 / p99** | 90 / 110 ms | 91 / 111 ms | 90 / 112 ms | **27 / 42 ms** | 98 / 105 ms |
| reads during the load, p50 / p99 / p99.9 ms | 0.50 / 0.94 / 1.55 | 0.50 / 0.95 / 1.55 | 0.50 / 0.97 / 1.68 | 0.50 / 0.98 / 1.61 | 0.51 / 1.13 / 2.02 |
| graphs per read: mean; max | 3.13; 4 | 3.14; 5 | 3.14; 4 | 3.04; 4 | 3.14; 5 |
| load time, s | 127.3 | 129.6 | 127.9 | 129.2 | 127.6 |
| most vectors not in main | 72,000 | 74,000 | 71,000 | 74,000 | 89,000 |
| last write → one graph / first write → one graph, s | 6.8 / 134.1 | 6.6 / 136.2 | 6.6 / 134.6 | 6.6 / 135.8 | 8.7 / 136.3 |
| writer CPU per vector | 109.3 µs | 128.9 µs (the spin counts) | 110.0 µs | 95.2 µs | 96.9 µs |
| MVCC_STATS during the load | – | – | 1,000 concurrent writers, 1,000 publishes, 0 refused, 0 stale reruns | – | the same |
| recall@10 ef 10 / 40 / 100 | .8290 / .9723 / .9941 | .8243 / .9718 / .9952 | .8289 / .9718 / .9952 | .8223 / .9705 / .9953 | .8256 / .9723 / .9950 |
| Mac load average (1 min) | 2.1-4.7 | 3.5-5.3 | 2.5-12.9 | 3.6-5.6 | 4.8-11.2 |

**How to read the tables:**
- The full tables, with every PL5 row (reads during a merge, fold steps, the free merger's waits), are in `spike/pl6/out/`:
  - `table.md` and `extra.md` for the first build;
  - `table_b.md` and `extra_b.md` for the second.
  - They come from `spike/pl6/table.py` and `spike/pl6/extra.py`.
- **Every arm ended clean:** main held exactly 1,000,000 vectors, no fold step was discarded, and no arm hit the RSS cap.
- **"Not in main"** counts every entry in the frozen list: the merge's input, sealed Ps, the open P and the graphs waiting for the fold.
- **The load-average peaks of 11-13** came after the loads (recall and settle). During the loads it stayed under 9.

## Answers

### 1. The writer cap off (N): what the cap was holding back

- **Writes are flat:** p50 92 ms, p99 114 ms, max 132 ms, with no waits. The load took 93.5 s, against 122-128 s with the cap.
- **The backlog grows without bound.** The writer makes about 10,700 vectors/s and the merger takes about 7,400/s. By the last write, 305,000 vectors were not in main (with the cap: 78,000-89,000).
- **Graphs per read go up:** mean 4.07, p99 8, max 9 (with the cap: 3.14-3.16, p99 4, max 5).
  - The growth is sealed Ps waiting their turn: 1.28 graphs per read on average, against 0.08-0.11 with the cap.
  - While the merger is busy, the open P is sealed at P_MAX (50,000): 13 times in N, never in C. Each sealed P waits behind the merge as one more graph.
- **Reads pay for it:** p99 1.45 ms against 0.95-1.13 with the cap; p50 0.67 against 0.50-0.52; p99.9 1.96 against 1.56-2.02.
- **Merges:** p50 6,000 vectors, max 50,000 (P_MAX). Wall time p50 0.69 s, max 7.96 s. A merge ran 96% of the load.
- **Back to one graph:** 38.8 s after the last write, against 8.7-9.1 s with the cap. Reads in the 30 s after the last write are still slower (p99 0.98 against 0.55-0.57), because the merger is still draining.
- **The total time is the same:** from the first write to one graph, 132.3 s, against 130.9-136.3 s with the cap.
  - The merger's throughput sets it: 7,300-7,500 vectors/s in every arm.
  - The cap does not slow the load overall. It decides where the wait lands: on the writes (C), or on the reads and the time to one graph (N).

### 2. Pacing (P, Pb, P2, PS, P3, PK)

**Yes for the hard stop; the write p99 is about 3.5x a write.**
- **No hard-cap hits** in any of the 6 paced runs (the aim was 0). Not in main never went above the hard cap (0% of samples, against 22-25% with the cap). It was above 3/4 of the cap in 9-17% of samples.
- **Writes:**
  - p99 307-352 ms, against 1,192-1,641 ms with the cap: 3.4-5x lower.
  - max 320-641 ms, against 2,948-3,304 ms.
  - no write over 1 s, against 12-15 per run.
- **The waits:** 297-330 paced waits per run (540 in PK), 16.7-17.4 s in all (33.3 s in PK), max 219-242 ms, p50 43-50 ms. The hard cap's stops were 19-20 per run, 27.7-30.0 s in all, max 2.8-3.1 s.
- **Reads are as good as with the cap:** p99 0.94-1.04 ms against 0.95-1.13, p99.9 1.33-2.57 against 1.56-2.02. Graphs per read 3.04-3.14 with a max of 4-5, and no sealed P waiting (0.00). In the 30 s after the last write, p99 0.44-0.56.
- **Backlog:** the most not in main was 70,000-74,000 (with the cap: 88,000-89,000).
- **Back to one graph:** 6.2-6.8 s after the last write, against 8.7-9.1 with the cap and 38.8 with none.
- **The total time is about the same:** from the first write to one graph, 134.1-137.5 s paced, against 130.9-136.3 with the cap. On the first build the paced loads took 129-131 s against 122-125. On the second build P2, P3 and C3 took 127.3-127.9 s. So the difference is within the spread of these few runs.
- **What sets the write p99:** the waits at r/2, 45-82 per run, above 3/4 of the cap.
  - There a write cycle is n / (r/2), about 300 ms with r about 6,500/s.
  - At r it is about 150 ms, near a write's own 92 ms. That is why most paced waits are short (p50 43-50 ms).
  - A gentler step than r/2 would lower the p99, at the cost of the backlog going higher. Not tried.
- **P's max of 641 ms had no wait in it.** A fold step running at the same moment took 600 ms for 1,000 vectors, against a usual 60 ms, so the whole server stalled once. The cause is not traced. The other paced runs' max was 320-390 ms.

### The side finding: after a wait, a write parses its query again

**What the logs show.** A write's wait starts about 65 ms after the client sends it. That 65 ms is the read phase, which plans the query; then the write is queued, and the wait sits before `execute_query_write`.
- **Normally** the rest of the write takes 27 ms. After a wait of 10 ms or more it takes 89-98 ms, whatever the wait's length.
- **Seen in every arm with waits:** C, Cb, C3 (89-98 ms) and P, Pb, P2, PS, P3 (90-91 ms).
- **It is CPU on the writer thread:** writer CPU per vector is 109-113 µs in the paced runs against 91-97 in C and N.

**The cause: the plan cache.**
- The write is planned in the read phase and planned again by `get_plan(query)` in the write phase; the second lookup normally hits the cache.
- The plan cache holds 25 entries (`CACHE_SIZE`, default 25). The reader sends about 1,700 KNN queries a second, with 1,000 different texts.
- So a wait longer than about 15 ms lets the reader evict the write's plan, and the write parses its 600 KB query again: the same ~65 ms as its read phase.

**Confirmed by PK.** With `CACHE_SIZE 1000` the rest of a waited write takes 27 ms (p99 42), as with no wait.

**Ruled out:**
- **Sleeping:** PS spins instead of sleeping and still takes 91 ms.
- **Stale reruns:** MVCC_STATS shows 0 in P3 and C3; every write was a concurrent writer and published once.
- **The rebase over published folds:** 0.1 ms per rebase.

**What it means for pacing.** The write cycle is fixed by r, so PK's faster writes simply waited longer (540 waits, 33 s). Its p99 fell only from 332-352 to 307 ms, and its p50 rose to 119 ms. The effect belongs to this driver, which puts each vector in the query text. A client that passes vectors as parameters would hit the cache. It is not a cost of pacing.

## The test

**`pipeline6_paced_writer`** sits next to `pipeline5_seal_on_merger_request` in `graph/src/index/falkordb/vector.rs`. It is `#[ignore]` and run by name; logs are in `spike/pl6/logs/`.
- **Setup:** vector cap 1,000 (S 500, 3/4 at 750). Writes of 200, each instant. The backlog is a level the test sets. The merger's rate is 2,000 vectors/s; a slow merger publishes its next merge only at 3 s, bringing the backlog under S.
- **Checks:**
  - no pacing before the first merge;
  - above S the first write passes, then each waits about n / r (100 ms), never more than n / r + 40 ms, and 5 writes wait at least 5 × (n / r − 20 ms);
  - above 3/4 of the cap each waits about 2 n / r;
  - paced writes go on until the publish at 3 s, which ends the wait in progress;
  - below S no wait, and the first write back above S passes (`t_next` reset).
- **Results:**
  - It passes (3.0 s).
  - **Planted bug 20** (`FALKORDB_VECTOR_PACE_BUG=20`: a paced write waits until the backlog falls to S, which is the hard stop again) fails with: "write 0: a paced wait of 3010 ms, over n / r + 40 = 140 ms: the writer was held until the backlog fell (bug 20)".
  - The earlier order tests still pass on this build: `pipeline_order_with_out_of_order_folds`, `pipeline2_slots_min_merge_and_cap`, `pipeline3_one_graph_merge`, `pipeline4_continuous_fold_and_seal`, `pipeline5_seal_on_merger_request`.
  - Run on both builds. The logs in `spike/pl6/logs/` are from the second build; the first build's are in `abe129254`.

## What this does not establish

- **No ARM run.** On ARM a write takes about 2.5x as long as on the Mac (p50 237 ms in AR), and the merger is about 2.4x slower (3,100 against 7,400 vectors/s).
  - The paced cycle there would be about 320 ms at r and 650 ms at r/2. So write p99 would be about 0.65 s, if the r/2 waits set it as here, against the release's 1.4-1.5 s.
  - That is arithmetic, not measured.
- **Few runs:** C three times, P six times (two of them variants), N once.
- **One writer.** Charging a write's n at the next wait is exact only for one writer. Several writers would share `t_next` and charge each other's n.
- **Writes of 1,000 only.** No single-vector writes, no deletes or updates under load.
- **The pacer's constants are untuned:** S at half the cap, r/2 above 3/4, 4 merges for r.
- **The one 600 ms server-wide stall** in P is not traced.
- **The side finding is checked for this driver only.** Whether real clients' writes lose their plans this way depends on their query texts and the cache size.
- Clippy was not run.

## Notes on how it went

- **The test logs** for the first build were overwritten by the rerun on the second. The originals are in commit `abe129254`.
- **The driver was edited during a run.** To add arm PK, `spike/pl6/pl6.py` was edited while P3 ran. The bash runner copy was not touched. P3's Python process had already loaded its file, and C3 started after the edit with nothing of its own changed.

## Commits (local only, nothing pushed)

- `abe129254`: the two switches, both off by default.
  - `FALKORDB_VECTOR_NOCAP=1` and `FALKORDB_VECTOR_PACE=1`: the `pl6` module in `graph/src/index/falkordb/vector.rs` (`pace_wait`, `note_merge`, `written`, planted bug 20) and `fc::wait_until`.
  - The paced wait and its log rows in `MvccGraph::wait_vector_cap` (`graph/src/graph/mvcc_graph.rs`).
  - The merger's rate noted at each merge publish (`graph/src/index/falkordb/online_build.rs`).
  - The test `pipeline6_paced_writer`.
  - `spike/pl6/pl6.py`, `run.sh`, `table.py`, and the first build's logs.
- `72833a33f`: `FALKORDB_VECTOR_PACE_SPIN=1` (off by default), the driver's extra arms (P2, PS, P3, C3, PK; MVCC_STATS around the load; module arguments per arm), `spike/pl6/extra.py`, and the tests' logs on the second build.
- This report's commit: the outputs in `spike/pl6/out/` (reader samples gzipped) and this report.
