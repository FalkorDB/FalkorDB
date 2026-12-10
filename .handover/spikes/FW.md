# FW: how often and how long writes wait once the fold falls behind (#4030)

Ran 11:35 to about 12:05 IST, by `date`. Mac (Apple M5, 4 performance + 6 efficiency cores), shared.
- Load averages by `spike/fw/out/load.log`, every 10 s: 2.3-5.8 in C and S, up to 29.9 in T (CPU oversubscribed), 6.3-12.8 in T1.
- Binary: `cargo +1.100.0 build --release` on `9918c2f40`, giving `target/release/libfalkordb.dylib` with mtime 11:38:26, after the build finished.
- Data: SIFT1M base from the scratchpad's raw `sift1m_base.bin` (its first 200k checked equal to `.handover/data`'s), and the 1,000 queries the MF Mac smoke used. Exact top 10 over 1M, and over each half for T and T1, computed by `spike/fw/prep.py`. UNWIND texts from `spike/mf/mf.py prep`.
- Arms run:
  - C 11:39:20-11:42:00
  - S 11:42:00-11:49:29
  - T 11:49:29-11:51:27
  - T1 11:51:53-11:54:29 (added after the first three)
- One run each.

## What was run

```
  writer ─► W (freezes at 5,000: F 4,096, batches of 1,000) ─► frozen graph ─► fold ─► P ─► merge ─► main
                                     │
          cap: W full and 4 graphs waiting to be folded → W does not freeze, and the next write
               waits, holding no lock, until the fold publishes one graph (MF's code, N = 4)

  C   one graph, 4 merge threads                         MF's setup
  S   one graph, 1 merge thread                          the merge is slow, so P grows and the fold slows
  T   two graphs of 500k on one server, 4 merge threads  one writer and one reader each, sharing the CPU
  T1  two graphs of 500k, 1 merge thread each            both: slow merges and a shared CPU
```

- Settings: MF's (MW's plus `FALKORDB_VECTOR_FOLD=1`, `FALKORDB_VECTOR_FOLD_CAP=4`).
  - M 32, efC 200, `P1_STAMPS=1`, `P1_EARLY=0`, F 4,096 counting tombstones, K 1.
  - `INDEX_BUILD_THREAD_COUNT` 2 in C and S (as MF), 4 in T and T1, so each graph's merge and fold can run at once.
- The load: 1M by UNWINDs of 1,000. In T and T1, each graph gets one half, with its own writer client.
- One reader per graph throughout, KNN k 40 at ef 40. Then recall@10 at ef 10 / 40 / 100 on the 1,000 queries; T and T1 give the mean of the two graphs.
- No deletes.
- Driver `spike/fw/fw.py`: MF's `mf.py` for the Mac and two graphs. RSS comes from psutil at 1 Hz, with a 12 GiB kill switch that never fired. Table `spike/fw/table.py` → `spike/fw/out/table.out`.
- A merge-slowing arm (S2) was not needed: S engaged the cap.

## Bottom line

- **The cap engaged in one arm only, S (one graph, 1 merge thread): 9 waits, 1.0 s in all over a 112 s load (0.9%), 6-181 ms each (p50 121).**
  - 8 of the 9 came in one burst, 79-85 s into the load. P had grown to 255-295k vectors there, and the fold had slowed to about 111-138 µs per vector, roughly 7,200-9,000 vectors/s against the writer's 8,800.
  - In the burst the writer was held once per graph it froze (every 6 batches), for 22-181 ms each time, until the merge took P. Then the waits stopped. The 9th, 6 ms, was at the last batch.
  - What the writes saw:
    - 8 of 1,000 batches took over 250 ms (max 369 ms against C's 310);
    - batch p99 149 ms against C's 166;
    - load time 111.8 s against C's 117.0. S is faster, likely because one merge thread leaves more of the Mac's cores to the writer; not checked.
- **Reads during S's burst:** p50 / p99 0.98 / 1.56 ms, against C's 0.68 / 1.15 at the same point of the load. Up to 9.7 graphs per read (C: 4.4).
  - The cap bounds only the graphs waiting to be folded. A slow merge's own inputs are searched too: S's merges took up to 4 graphs, a 319k one among them.
  - So a read can search main, up to 4 graphs being merged, P, up to 4 waiting and W.
- **C, T and T1: no waits.**
  - Two graphs sharing the CPU did not make the folds fall behind. Each graph's writer ran at about 6,600-7,000 vectors/s, each main reached only 500k, and P peaked at 10k (T) and 175k (T1).
  - T's p99.9 read time rose to 10.7 ms with the Mac's load average at 29.9: an oversubscribed CPU (2 writers, 2 readers, 2 × 4 merge threads, 2 folds), not waits.
- **Recall was not hurt:** .819-.844 / .970-.982 / .994-.998 across arms (MF on ARM: .8353 / .9762 / .9960).
- **Ratio, not speed, decides the waits.** On the Mac the writer is 2.5x ARM's rate (8,500-8,900 against 3,478 vectors/s), and the fold is about 3x faster per vector (59-155 µs against 164-315).
  - In S the fold fell behind the writer only once P passed about 250k.
  - On ARM, MF's fold was already near the writer's rate at P 40-80k. So ARM with a slow merge would engage the cap earlier and longer. Not measured.

## Table (one run per arm; spike/fw/out/table.out; MF's column is ARM)

| | C: 4 merge threads | S: 1 merge thread | T: two graphs of 500k | T1: two graphs, 1 merge thread each | MF, **ARM** (4 merge threads) |
|---|---|---|---|---|---|
| load time, s | 117.0 | 111.8 | 75.8 (both graphs) | 71.1 | 287.5 |
| write batch p50 / p99 / max, ms | 114 / 166 / 310 | 110 / 149 / 369 | 145 / 263 / 309 | 142 / 185 / 256 | 289 / 351 / 375 |
| writer waits | 0 | **9** | 0 | 0 | 0 |
| waited: total; p50 / p99 / max ms | – | **1.0 s; 121 / 179 / 181** | – | – | – |
| P's size when the waits began | – | 221,000-295,000 (8 of 9 at 255-295k) | – | – | – |
| P's largest (live) | 20,000 | 301,000 | 10,000 | 175,000 | 80,000 |
| fold µs CPU per vector, median by P band (steps) | 59 (0-50k, 62) | 73 (0-50k, 51); 99 (50-100k, 38); 118 (100-200k, 52); 138 (200-400k, 31) | 72 (0-50k, 16) | 91 (0-50k, 84); 131 (50-100k, 43); 155 (100-200k, 31) | 201 (P < 50k), 315 (50-100k) |
| reads during the load, p50 / p99 / p99.9 ms | 0.52 / 1.10 / 2.34 | 0.71 / 1.37 / 1.95 | 0.65 / 2.17 / 10.71 | 0.86 / 1.46 / 3.55 | 1.79 / 2.94 / 3.78 |
| reads, last 60 s of the load | 0.69 / 1.17 / 2.52 | 0.90 / 1.47 / 2.83 | 0.73 / 2.23 / 10.86 | 0.95 / 1.59 / 4.32 | 2.43 / 3.46 / 4.10 |
| reads, 30 s after one graph | 0.32 / 0.38 / 0.54 | 0.33 / 0.38 / 0.61 (see below) | 0.29 / 0.41 / 0.83 | 0.29 / 0.38 / 0.69 | 1.25 / 1.67 / 2.65 |
| graphs per read during the load | 3.41 | 6.09 (up to 9.7) | 2.75 | 4.84 | 4.35 |
| last write → every frozen graph merged, s | 2.6 | **106.4** (see below) | 2.5 | 46.3 | 33.7 |
| merges | 138 | 23 | 185 (both) | 43 (both) | 79 |
| recall@10 ef 10 / 40 / 100 | .8194 / .9698 / .9939 | .8273 / .9753 / .9959 | .8357 / .9777 / .9970 | .8442 / .9819 / .9976 | .8353 / .9762 / .9960 |
| server RSS peak, MiB | 1,659 (sampled) | 1,667 | 1,643 | 1,596 | 2,063 (VmHWM) |

**S's waits** (`S.folds.jsonl`; P = P's live records after the last fold step before the wait):

| s into the load | waited ms | batches done | P |
|---|---|---|---|
| 79.1 | 22.2 | 718 | 255,000 |
| 79.8 | 98.9 | 724 | 260,000 |
| 80.6 | 164.2 | 730 | 265,000 |
| 81.5 | 154.2 | 736 | 271,000 |
| 82.4 | 87.9 | 742 | 277,000 |
| 83.3 | 157.0 | 748 | 283,000 |
| 84.2 | 180.6 | 754 | 289,000 |
| 85.1 | 121.5 | 760 | 295,000 |
| 111.8 | 6.2 | 1,000 | 221,000 |

**Reads by window, C against S** (p50 / p99 ms, graphs per read):

| window | C | S |
|---|---|---|
| 0-30 s | 0.33 / 0.80, 2.35 | 0.46 / 0.97, 4.11 |
| 30-60 s | 0.51 / 1.05, 3.30 | 0.72 / 1.20, 6.06 |
| 60-79 s | 0.63 / 1.13, 4.37 | 0.89 / 1.46, 8.01 |
| 79-86 s (S's burst) | 0.68 / 1.15, 4.42 | 0.98 / 1.56, 9.70 |
| 86-112 s | 0.73 / 1.17, 4.54 | 0.92 / 1.49, 8.19 |

**S's end of the load.**
- The driver's flush ran while the cap was engaged, so its two SETs left one record in W. The "one graph" its poll waits for (W empty) was not reached within the 300 s cap.
- Every frozen graph was merged 106.4 s after the last write, with W left holding 1 record (`S.samples.json`).
- S's merges at 1 thread took up to 319k vectors at once (73.6 s for 319k into 435k).
- S's "30 s after" read window starts at the 300 s cap.

## What it does not establish

- **Mac against ARM.** Both the writer and the fold are about 2.5-3x faster here. The fold-to-writer ratio decides the waits, and ARM's was thinner (MF). With a slow merge on ARM, the cap would engage earlier and for longer than in S. Not measured.
- **A fold behind for long.** S's shortfall lasted about 6 s, until the merge took P. A sustained one (a slower fold, or a merge taking minutes) would hold the writer to the fold's pace for as long as it lasts, at about one wait per frozen graph. The load time would then follow the fold's rate. Not measured.
- **One run per arm.**
- **No deletes or rewrites.**
- **The replica.** Writes applied on a replica, inline main-thread writes and bulk insert are not held (MF).
- **Shared counters.** VSTATS and the fold log are process-wide, so T's and T1's waits, folds and merges are the two graphs' sums. Their recall is the mean of the two graphs, each against its own half's exact top 10.
- **RSS** is psutil's, sampled once a second (macOS has no VmHWM), so the peaks are sampled.
- **Recall** is on 1,000 queries here, against MF's 10,000.

## Commits

`spike/fw/` (`prep.py`, `fw.py`, `run.sh`, `table.py`, and `out/`: rows, samples, reader latencies, write latencies, fold and merge logs, load log, `table.out`) and this report. Local only, nothing pushed.
