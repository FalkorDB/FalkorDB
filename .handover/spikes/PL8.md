# PL8 (#4030): fewer graphs from a big write

Ran 22:26 to 23:08 IST on 12-11, on the Mac. Approved at 22:25 IST.

**Why.** PL7 settled the writer rule (paced, no single wait over 250 ms). But right after each UNWIND 100,000 the reads searched that write's own 25 graphs (up to 33 per read), and read p99 in the 15-18 s after it was 2.4-2.6 ms against 1.6-1.9 with the hard cap. Pacing cannot fix that: the 25 graphs arrive at one commit. So: if a big write publishes one or two graphs instead of 25, what do the reads after it, and the big write's own latency, look like?

## Bottom line

**With one or two graphs per big write, the reads after it look like the reads at any other time, and the backlog is over the cap for 7-13 s instead of 15-18. G does it for about 2-2.5 s more on the big write (+12%), F for about 5-7 s more (+27-37%).** Each arm ran twice; the two runs agree.

- **Graphs per big commit:** B (as it is) 25. G (W grows to 50,000) 2 of 50,000. F (the writer folds its own frozen graphs) 3: 49,152 + 49,152 + 1,696.
- **The most graphs one read searched after a big write:** 32 or more in B (32-33 at most in the load). **5 in G and F**, the same as anywhere else in their load.
- **Reads in the 30 s after each big write, p99:** B 2.04-2.53 ms. **G 0.95-1.56. F 0.95-1.04.**
  - Over the whole load, read p99: B 1.66-1.78 ms, G 0.95-1.01, F 0.92-1.01.
  - PL7's B, for comparison: 2.07-2.35 after a big write, 1.71-1.74 over the load.
- **Reads from the commit until back under the cap, p99:** B 2.34-2.84 ms, over 16-19 s. **G 0.96-1.08, over 8-13 s. F 0.98-1.12, over 8-13 s.**
- **Why the backlog is over the cap for less time:**
  - In B the folder first folds 12 of the big write's graphs into one of 49,152 (2.9-3.1 s), and only then can the merger start, 2.8-3.0 s after the commit (as in PL7).
  - In G and F the big write's first graph is already full. It is sealed as it is, and the merger starts on it at the commit.
  - No fold step took a full graph. The largest fold step in G or F had 2 inputs and 35,696-37,000 entries.
- **The big write's own latency:**
  - Batch 2, a quiet Mac: **B2 18.4 / 18.6 s, G2 20.7 / 20.8 s, F2 25.2 / 25.3 s.**
  - Batch 1, with a busy background process: B 19.7 / 20.1 s, G 15.3 / 21.8 s, F 24.9 / 25.7 s.
  - **F's cost:** the writing thread re-inserts 90,112 of its 100,000 vectors into its fold graph, 5.2-5.6 s of CPU per big write.
  - **G's cost:** inserting into a W of up to 50,000 instead of 4,096 costs more per vector. The writer's CPU in the apply was 58.5-62.6 µs per vector in G's big writes, against 33.0-36.4 in B: about 2.5 s more per big write. Batch 2 shows the same 2.2-2.3 s in the latency.
  - G's 15.3 s in batch 1 is the planning noise PL7 already saw (12 s against 19 s): its whole-write CPU was 143 µs per vector against 177-207 in every other big write of B and G, with the same apply cost.
- **Everything else is the same in every arm:**
  - the 50 writes after each big write: p99 417-465 ms, max 418-470 (one exception in G2, below);
  - all writes: p99 418-432 ms, none over 1 s but the big writes;
  - last write to one graph: 6.5-7.5 s;
  - recall@10: .821-.829 / .971-.973 / .995;
  - RSS peak: 5.2-5.9 GB.

## What was run

- **Load:** PL7's: 1M SIFT, in order:
  - 300 writes of UNWIND 1,000;
  - one UNWIND 100,000 (the next 100 texts joined: a 60 MB query);
  - 300 of 1,000;
  - one of 100,000;
  - 200 of 1,000.
- **Setup:**
  - One writer at full speed, one reader at KNN k 40 throughout, and a PING every 100 ms from its own process.
  - Mode 5, 2 merge threads (`FALKORDB_VECTOR_MERGE_THREADS=2`), the decided writer rule (`FALKORDB_VECTOR_PACE=1`, `FALKORDB_VECTOR_PACE_MAXWAIT_MS=250`).
  - The 12 GB RSS cap. No arm came near it: the peak was 5.9 GB.
- **Arms:**
  - **B:** as it is: W freezes at 4,096, so 25 graphs per big write. The control (PL7's B).
  - **G:** `FALKORDB_VECTOR_W_MAX=50000` (new, off by default): a write's W keeps growing past 4,096, up to min(W_MAX, P_MAX), before it freezes.
  - **F:** `FALKORDB_VECTOR_W_FOLD=1` (new, off by default): W still freezes at 4,096, and the writing thread folds each frozen graph at once into one private graph, capped at P_MAX, before commit.
  - **G2, B2, F2:** each again, G first, since time was left.
- **Order:** F, G, B (22:32-22:43 IST); the Rust tests (22:44-22:55); G2, B2, F2 (22:54-23:05). One server at a time.
  - F went first so that a crash in the new code would show before B spent its 4 minutes.
- **Build:** release, `cargo +1.100.0 build --release`.
  - Every arm loaded a copy of the same bytes: `pl8.so`, sha256 `0c044d95…`, in `spike/pl8/logs/so_sha256.txt`.
  - It is the source of the code commit less the test (test-only code) and less one change to planted bug 23 made after the build (`&& acc.is_some()`, which only matters with `FALKORDB_VECTOR_PL8_BUG=23`).
- **Driver:** PL7's, copied to `spike/pl8/pl8.py`. Runner: `spike/pl8/run.sh`. Table: `spike/pl8/table.py`.
  - Each batch ran from its own copy of the driver and runner in the scratchpad, checked against the committed files with `cmp`.
  - New in the driver: around each big write the writer reads `GRAPH.DEBUG VSTATS`. With one writer nothing else commits in between, so the difference is that write's own: the graphs its commit published and its apply's thread CPU.
  - New counters in VSTATS (`mw_ns_apply_cpu`, `mw_apply_entries`, `mw_apply_graphs`, `mw_apply_graphs_max`, `mw_ns_f_fold_cpu`, `mw_f_fold_vecs`): the writer thread's CPU inside the per-commit apply (W insert, freezes, F's fold), and the graphs each commit published.
- **The Mac was busier during batch 1 than in PL7.** macOS's `mediaanalysisd` was using about 200% CPU during F, G and B (load average 2.2-9.4, against PL7's 2.0-8.1). It had stopped by batch 2 (load average 3.1-5.7). That is why B was run again here rather than compared with PL7's B, and why batch 2 is the cleaner comparison for latency. It probably also explains batch 1's PING maxima of 31-152 ms (below); batch 2's were 1.0-10.1 ms.

## G and F as built

**G (`FALKORDB_VECTOR_W_MAX`).** In the per-commit apply, W freezes at min(W_MAX, P_MAX) entries instead of F (4,096), and at commit as before. A write of 4,096 entries or fewer freezes only at its commit, as before. A 100,000 write publishes two graphs of exactly 50,000.

**F (`FALKORDB_VECTOR_W_FOLD`).**
- W freezes at 4,096 as before, but the frozen graph goes into the write's own fold graph instead of the list.
- The first frozen graph is the fold graph's start, as the folder's copy of its base. Each next one goes in with W's insert through the folder's own `fold_into`: tombstones and dead records first, then live records, an older record of the id removed first, so the newest wins.
- A frozen graph that would take the fold graph past P_MAX publishes it and starts the next.
- The commit publishes the fold graph(s), the remainder folded in when it fits. So a 100,000 write publishes 49,152 + 49,152 + 1,696 (12 frozen graphs of 4,096 is the most under 50,000).
- A published graph made of several frozen graphs keeps its in-degrees, as a fold's P does. The folder's copy of a base whose span is over 1 does not recount them.

**The folder and the merger needed no change.** In mode 5 the folder already seals an open entry that holds P_MAX entries as it is, with no fold, and seals an open P when the next graph alone would take it past P_MAX. So:
- G's 50,000 graphs were sealed at P_MAX as they came (G counted 4 seals at P_MAX, B and F 2 each), and the merger took each at once.
- F's 49,152 graphs are under P_MAX, but the graph behind each would take it past P_MAX (49,152 + 49,152, then 49,152 + 1,696). So each is sealed as it is and merged alone, and the 1,696 stays open for the small writes after it.
- In the logs (all six arms), the first merge after each big commit started at the commit in G and F, taking 50,000 or 49,152. In B it started 2.8-3.0 s after the commit: the folder first folded 12 of the big write's graphs into 49,152 (2.9-3.1 s), then 12 more (3.0-3.5 s) while the merger ran. No fold step in G or F took a full graph: the largest had 2 inputs and 35,696-37,000 entries.
- One side effect, from the code rather than measured: an open P in front of a big write's first graph is sealed at whatever size it has, since that graph cannot go into it, and is merged alone.

## The tables

| | B: W freezes at 4,096 (control) | G: W grows to 50,000 | F: the writer folds its graphs | B2: B again | G2: G again | F2: F again |
|---|---|---|---|---|---|---|
| **big write 1: its own latency** | 19.72 s | 15.33 s | 24.90 s | 18.41 s | 20.72 s | 25.22 s |
| graphs its commit published | 25 (freezes counted 25) | 2 (freezes counted 2) | 3 (freezes counted 3) | 25 (freezes counted 25) | 2 (freezes counted 2) | 3 (freezes counted 3) |
| its writer CPU per entry | 36.4 µs apply, 188.6 µs whole write | 62.6 µs apply, 143.1 µs whole write | 90.2 µs apply, 238.3 µs whole write; F's fold 5.64 s over 90,112 vectors | 34.4 µs apply, 177.3 µs whole write | 59.6 µs apply, 198.8 µs whole write | 88.7 µs apply, 245.6 µs whole write; F's fold 5.49 s over 90,112 vectors |
| most graphs a read searched after it (until the next big write) | 32+ | 5 | 5 | 32+ | 5 | 5 |
| the 50 writes after big write 1: p50 / p99 / max, ms | 414 / 465 / 470 | 402 / 423 / 430 | 400 / 417 / 420 | 408 / 433 / 434 | 399 / 417 / 418 | 414 / 441 / 443 |
| their waits by reason (count, total, max) | paced, cut at W_max 50, 12.55 s, max 252 ms | paced 9, 0.29 s, max 38 ms; paced, cut at W_max 31, 7.77 s, max 251 ms | paced 11, 0.63 s, max 174 ms; paced, cut at W_max 30, 7.52 s, max 251 ms | paced 1, 0.07 s, max 68 ms; paced, cut at W_max 49, 12.31 s, max 252 ms | paced 9, 0.30 s, max 38 ms; paced, cut at W_max 30, 7.53 s, max 252 ms | paced 10, 0.53 s, max 161 ms; paced, cut at W_max 29, 7.29 s, max 252 ms |
| most not in main after big write 1 (sampled) | 122,000 | 114,000 | 113,000 | 121,000 | 113,000 | 113,000 |
| above the hard cap from big write 1's commit (1 s samples) | 17 s in a row; peak 122,000 against a cap of 65,536 | 13 s in a row; peak 114,000 against a cap of 65,536 | 12 s in a row; peak 113,000 against a cap of 65,536 | 15 s in a row; peak 121,000 against a cap of 65,536 | 12 s in a row; peak 113,000 against a cap of 65,536 | 12 s in a row; peak 113,000 against a cap of 65,536 |
| reads from its commit until back under the cap, p50 / p99 / p99.9 ms | 0.56 / 2.84 / 3.96 (20,470 reads over 17 s) | 0.52 / 0.96 / 1.06 (23,675 reads over 13 s) | 0.52 / 1.03 / 2.13 (22,113 reads over 12 s) | 0.54 / 2.50 / 2.92 (20,274 reads over 16 s) | 0.50 / 0.96 / 1.19 (23,246 reads over 13 s) | 0.52 / 0.98 / 1.69 (22,821 reads over 13 s) |
| reads in the 30 s after big write 1, p50 / p99 / p99.9 ms | 0.54 / 2.53 / 3.61 | 0.53 / 0.96 / 1.49 | 0.53 / 1.02 / 2.00 | 0.52 / 2.14 / 2.83 | 0.50 / 0.95 / 1.49 | 0.52 / 0.95 / 1.54 |
| graphs per read in those 30 s: mean; p99, max | 5.55; p99 31, max 32+; most in any second until the next big write 32 | 3.40; p99 5, max 5; most in any second until the next big write 5 | 3.42; p99 5, max 5; most in any second until the next big write 5 | 5.16; p99 31, max 32+; most in any second until the next big write 32 | 3.39; p99 5, max 5; most in any second until the next big write 5 | 3.37; p99 5, max 5; most in any second until the next big write 5 |
| PING during big write 1: p99 / max ms (n) | 0.46 / 0.54 (197) | 0.43 / 3.63 (153) | 0.69 / 3.94 (249) | 0.40 / 0.49 (184) | 0.47 / 10.13 (207) | 0.23 / 0.41 (252) |
| **big write 2: its own latency** | 20.10 s | 21.78 s | 25.68 s | 18.55 s | 20.78 s | 25.33 s |
| graphs its commit published | 25 (freezes counted 25) | 2 (freezes counted 2) | 3 (freezes counted 3) | 25 (freezes counted 25) | 2 (freezes counted 2) | 3 (freezes counted 3) |
| its writer CPU per entry | 33.0 µs apply, 191.6 µs whole write | 58.5 µs apply, 207.1 µs whole write | 86.6 µs apply, 241.7 µs whole write; F's fold 5.45 s over 90,112 vectors | 33.3 µs apply, 178.9 µs whole write | 58.5 µs apply, 200.7 µs whole write | 84.0 µs apply, 245.5 µs whole write; F's fold 5.23 s over 90,112 vectors |
| most graphs a read searched after it (until the next big write) | 32+ | 5 | 5 | 32+ | 5 | 5 |
| the 50 writes after big write 2: p50 / p99 / max, ms | 407 / 430 / 433 | 405 / 431 / 431 | 404 / 430 / 435 | 408 / 432 / 434 | 404 / 587 / 705 | 420 / 440 / 443 |
| their waits by reason | paced, cut at W_max 50, 12.55 s, max 252 ms | paced 7, 0.57 s, max 200 ms; paced, cut at W_max 36, 9.03 s, max 252 ms | paced 6, 0.40 s, max 120 ms; paced, cut at W_max 36, 9.02 s, max 251 ms | paced, cut at W_max 50, 12.56 s, max 252 ms | paced 5, 0.40 s, max 157 ms; paced, cut at W_max 37, 9.29 s, max 252 ms | paced 7, 0.40 s, max 122 ms; paced, cut at W_max 34, 8.54 s, max 252 ms |
| most not in main after big write 2 (sampled) | 126,000 | 117,000 | 117,000 | 125,000 | 116,000 | 117,000 |
| above the hard cap from big write 2's commit (1 s samples) | 18 s in a row; peak 126,000 against a cap of 70,000 | 8 s in a row; peak 117,000 against a cap of 70,000 | 8 s in a row; peak 117,000 against a cap of 70,000 | 18 s in a row; peak 125,000 against a cap of 70,000 | 7 s in a row; peak 116,000 against a cap of 70,000 | 8 s in a row; peak 117,000 against a cap of 70,000 |
| reads from its commit until back under the cap | 0.56 / 2.34 / 2.98 (24,737 reads over 19 s) | 0.59 / 1.08 / 1.73 (13,159 reads over 8 s) | 0.59 / 1.09 / 1.47 (13,098 reads over 8 s) | 0.57 / 2.40 / 3.19 (23,938 reads over 18 s) | 0.58 / 1.08 / 1.89 (12,564 reads over 8 s) | 0.59 / 1.12 / 1.88 (12,981 reads over 8 s) |
| reads in the 30 s after big write 2, p50 / p99 / p99.9 ms | 0.54 / 2.04 / 2.88 | 0.55 / 1.56 / 2.79 | 0.56 / 1.04 / 1.59 | 0.54 / 2.05 / 2.90 | 0.55 / 1.09 / 5.83 | 0.54 / 1.02 / 1.49 |
| graphs per read in those 30 s | 5.17; p99 31, max 32+; most in any second until the next big write 32 | 3.43; p99 5, max 5; most in any second until the next big write 5 | 3.46; p99 5, max 5; most in any second until the next big write 5 | 5.36; p99 31, max 32+; most in any second until the next big write 32 | 3.44; p99 5, max 5; most in any second until the next big write 5 | 3.44; p99 5, max 5; most in any second until the next big write 5 |
| PING during big write 2: p99 / max ms (n) | 0.42 / 0.44 (201) | 0.36 / 43.47 (217) | 0.35 / 1.67 (257) | 0.22 / 0.35 (185) | 0.19 / 0.26 (208) | 0.22 / 0.29 (253) |
| **all writes: p50 / p99 / p99.9 / max, ms** | 101.8 / 432.5 / 19800.1 / 20,102.5 | 97.6 / 418.5 / 16611.0 / 21,775.7 | 102.8 / 421.0 / 25052.2 / 25,679.9 | 96.6 / 427.3 / 18439.7 / 18,546.7 | 94.1 / 418.2 / 20732.6 / 20,783.2 | 102.4 / 431.7 / 25238.2 / 25,328.8 |
| writes over 1 s / over 0.5 s | 2 / 2 | 2 / 2 | 2 / 3 | 2 / 2 | 2 / 3 | 2 / 2 |
| writer waits by reason (count, total, max) | paced 162, 9.44 s, max 213 ms; paced, cut at W_max 111, 27.86 s, max 252 ms | paced 210, 12.23 s, max 215 ms; paced, cut at W_max 67, 16.79 s, max 252 ms | paced 220, 12.45 s, max 210 ms; paced, cut at W_max 66, 16.54 s, max 251 ms | paced 150, 8.03 s, max 210 ms; paced, cut at W_max 107, 26.88 s, max 252 ms | paced 225, 11.95 s, max 221 ms; paced, cut at W_max 67, 16.83 s, max 252 ms | paced 187, 8.82 s, max 201 ms; paced, cut at W_max 63, 15.83 s, max 252 ms |
| writes let through over the hard cap (paced instead) | 82 | 59 | 58 | 79 | 58 | 55 |
| writer CPU per entry, all writes: apply (W insert, freezes, F's fold) / whole write, µs | 26.8 / 133.5 (1,000,000 entries; apply 26.8 s) | 31.4 / 128.1 (1,000,000 entries; apply 31.4 s) | 37.1 / 141.3 (1,000,000 entries; apply 37.1 s) | 25.9 / 127.0 (1,000,000 entries; apply 25.9 s) | 30.4 / 129.7 (1,000,000 entries; apply 30.4 s) | 36.5 / 146.1 (1,000,000 entries; apply 36.5 s) |
| the same, the two big writes only | 34.7 / 190.1 (200,000 entries; apply 6.9 s) | 60.5 / 175.1 (200,000 entries; apply 12.1 s) | 88.4 / 240.0 (200,000 entries; apply 17.7 s) | 33.9 / 178.1 (200,000 entries; apply 6.8 s) | 59.1 / 199.8 (200,000 entries; apply 11.8 s) | 86.4 / 245.5 (200,000 entries; apply 17.3 s) |
| the same, the small writes only | 24.9 / 119.4 (800,000 entries) | 24.1 / 116.3 (800,000 entries) | 24.2 / 116.7 (800,000 entries) | 23.9 / 114.2 (800,000 entries) | 23.2 / 112.1 (800,000 entries) | 24.0 / 121.2 (800,000 entries) |
| F's fold on the writer, in all | – | – | 11.09 s over 180,224 vectors (61.6 µs each) | – | – | 10.71 s over 180,224 vectors (59.5 µs each) |
| graphs published by all writes | 850 (most at one commit 25) | 804 (most at one commit 2) | 806 (most at one commit 3) | 850 (most at one commit 25) | 804 (most at one commit 2) | 806 (most at one commit 3) |
| the pacer: debt carried, cut waits | max 20.3 s; cut waits 111; writes paced over a cap 83; at r/2 109; ended early 10 | max 19.7 s; cut waits 67; writes paced over a cap 60; at r/2 104; ended early 11 | max 19.2 s; cut waits 66; writes paced over a cap 61; at r/2 104; ended early 8 | max 19.1 s; cut waits 107; writes paced over a cap 81; at r/2 99; ended early 4 | max 18.8 s; cut waits 67; writes paced over a cap 59; at r/2 102; ended early 8 | max 19.5 s; cut waits 63; writes paced over a cap 56; at r/2 83; ended early 6 |
| most not in main | 126,000 (sampled 126,000; at a write 126,000) | 118,000 (sampled 117,000; at a write 118,000) | 118,000 (sampled 117,000; at a write 118,000) | 125,000 (sampled 125,000; at a write 125,000) | 118,000 (sampled 116,000; at a write 118,000) | 117,000 (sampled 117,000; at a write 117,000) |
| 1 s samples above the hard cap | 35 s; most over the cap 56,464 (backlog 126,000) | 25 s; most over the cap 48,464 (backlog 117,000) | 24 s; most over the cap 47,464 (backlog 117,000) | 33 s; most over the cap 55,464 (backlog 125,000) | 23 s; most over the cap 47,464 (backlog 116,000) | 24 s; most over the cap 47,464 (backlog 117,000) |
| reads during the load, p50 / p99 / p99.9 ms | 0.47 / 1.78 / 3.09 | 0.47 / 1.01 / 2.20 | 0.46 / 1.01 / 2.49 | 0.46 / 1.66 / 2.64 | 0.45 / 0.95 / 1.68 | 0.44 / 0.92 / 1.21 |
| graphs per read during the load: mean; p99, max | 3.04; p99 27, max 32+ (most one read searched: 33) | 2.55; p99 4, max 5 (most one read searched: 5) | 2.40; p99 4, max 5 (most one read searched: 5) | 3.10; p99 27, max 32+ (most one read searched: 32) | 2.49; p99 4, max 5 (most one read searched: 5) | 2.39; p99 4, max 5 (most one read searched: 5) |
| reads in the 30 s after the last write | 0.34 / 0.52 / 0.74 | 0.33 / 0.55 / 0.79 | 0.33 / 0.56 / 0.93 | 0.34 / 0.85 / 8.28 | 0.34 / 0.58 / 0.84 | 0.35 / 0.51 / 0.84 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.16 / 0.64 / 30.69 (1,737) | 0.15 / 0.76 / 104.08 (1,599) | 0.15 / 1.42 / 152.05 (1,755) | 0.15 / 0.22 / 1.88 (1,636) | 0.15 / 0.34 / 10.13 (1,608) | 0.14 / 0.29 / 1.02 (1,725) |
| load time, s | 173.7 | 159.9 | 175.4 | 163.7 | 160.8 | 172.6 |
| last write → one graph / first write → one graph, s | 6.9 / 180.6 | 6.8 / 166.8 | 6.7 / 182.1 | 7.5 / 171.1 | 6.6 / 167.4 | 6.5 / 179.0 |
| merger throughput during the load, vectors/s | 5,508 | 5,839 | 5,319 | 5,842 | 5,807 | 5,389 |
| nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 ef 10 / 40 / 100 | .8209 / .9713 / .9951 | .8290 / .9713 / .9953 | .8231 / .9723 / .9951 | .8279 / .9714 / .9947 | .8281 / .9729 / .9947 | .8267 / .9712 / .9947 |
| RSS peak, MiB | 5,474 | 5,186 | 5,415 | 5,856 | 5,885 | 5,895 |
| Mac load average (1 min) | 4.8-8.3 | 5.0-9.4 | 2.2-9.0 | 3.7-4.9 | 3.1-5.7 | 3.4-5.7 |

**How to read the tables:** as PL7's.
- **"Graphs its commit published"** is `mw_apply_graphs` around that write; the writer's freeze counter agrees in every row.
- **"Its writer CPU per entry"** divides the write's apply CPU (writer thread, inside the per-commit apply) and its whole `GRAPH.QUERY` CPU by its 100,000 entries. The whole write includes planning the 60 MB query.
- **"Most graphs a read searched after it"** is the largest bucket of the reads' graph histogram that grew in any one second until the next big write. "32+" is the top bucket; the most in the whole load is `fc_q_graphs_max`, in the load row.
- **The full outputs are in `spike/pl8/out/`:** `rows.jsonl`; per arm the writes (with the VSTATS around each big write), reader samples (gzipped), PING samples, 1 s samples, the merge and fold logs; `table.md`.

## Answers

### What the reads after a big write look like

- **Graphs:** G and F take the big write's graphs out of the reads.
  - B, B2: 32 or more graphs per read in the seconds after each big write; 32-33 at most in the load.
  - G, F and their repeats: at most 5 graphs per read in the whole load, p99 4. The big write adds two or three graphs, and the merger works on the first one from the commit on.
- **Latency, the 30 s after each big write (p50 / p99 / p99.9, ms):**
  - B, B2: 0.52-0.54 / 2.04-2.53 / 2.83-3.61.
  - G, G2: 0.50-0.55 / 0.95-1.56 / 1.49-5.83. The p99 of 1.56 is one window (after G's second big write); the other three are 0.95-1.09. The p99.9 of 5.83 is the window after G2's second big write, which holds G2's 705 ms write (below).
  - F, F2: 0.52-0.56 / 0.95-1.04 / 1.49-2.00.
- **From the commit until back under the cap (p99, ms):**
  - B, B2: 2.34-2.84, over 16-19 s.
  - G, G2: 0.96-1.08, over 8-13 s.
  - F, F2: 0.98-1.12, over 8-13 s.
- **The whole load's reads (p50 / p99 / p99.9, ms):** B, B2 0.46-0.47 / 1.66-1.78 / 2.64-3.09; G, G2 0.45-0.47 / 0.95-1.01 / 1.68-2.20; F, F2 0.44-0.46 / 0.92-1.01 / 1.21-2.49.
- **The backlog still goes over the cap.** The big write is still 100,000 vectors at once, against a cap of 65,536-70,000.
  - What changes is how long: 7-13 s in a row in G and F, against 15-18 s in B. The merger starts at the commit instead of about 3 s later.
  - The peak is lower too: 113,000-117,000 against 121,000-126,000. The first merge publishes about 3 s sooner, while the writer goes on adding about 2,400 vectors a second, so about 7,000 fewer (arithmetic, not traced).
  - Over the whole load, 23-25 s over the cap in G and F against 33-35 s in B.

### The big write's own latency

- **Batch 2 (a quiet Mac):** B2 18.4 and 18.6 s; G2 20.7 and 20.8 s (+2.2 to +2.3 s); F2 25.2 and 25.3 s (+6.8 s).
- **Batch 1 (a busy Mac):** B 19.7 and 20.1 s; G 15.3 and 21.8 s; F 24.9 and 25.7 s (+5.2 to +5.6 s).
- **F's cost is steady:** its fold on the writer took 5.2-5.6 s of CPU per big write (90,112 vectors, 59.5-61.6 µs each). The big write's apply CPU was 84.0-90.2 µs per vector, against 33.0-36.4 in B.
- **G's cost is smaller:** the apply CPU was 58.5-62.6 µs per vector, against 33.0-36.4 in B. That is about 2.5 s per big write, which batch 2 shows in the latency.
- **G's 15.3 s in batch 1 is planning noise.** Its whole write took 143 µs of CPU per vector, against 177-207 in every other big write of B and G (F's 238-246 include its fold), with the same apply cost. PL7 saw the same swing (12 s against 19 s), probably the 60 MB query planned once instead of twice. Not traced.
- **The work moves; it does not grow.**
  - G: the folder re-inserted 744,000 vectors in all, against 923,224-925,224 in B (fold CPU 42.1-44.0 s against 54.4-58.4 s). G saves 12-14 s of folder CPU for about 5 s more on the writer.
  - F: the folder re-inserted 743,000-748,000 and the writer 180,224. F moves that work from the folder onto the writer, and so onto the big write's own latency.

### The W insert cost per vector, G against B

Writer thread CPU inside the per-commit apply (W insert, freezes, F's fold), per entry, µs; first run / repeat:

| | B / B2 | G / G2 | F / F2 |
|---|---|---|---|
| apply, all writes | 26.8 / 25.9 | 31.4 / 30.4 | 37.1 / 36.5 |
| apply, the two big writes | 34.7 / 33.9 | 60.5 / 59.1 | 88.4 / 86.4 (F's fold: 61.6 / 59.5 per folded vector) |
| apply, the small writes | 24.9 / 23.9 | 24.1 / 23.2 | 24.2 / 24.0 |
| whole write, all writes | 133.5 / 127.0 | 128.1 / 129.7 | 141.3 / 146.1 |
| whole write, the two big writes | 190.1 / 178.1 | 175.1 / 199.8 | 240.0 / 245.5 |

- **G's W insert costs 1.7x B's per vector in a big write** (59.1-60.5 against 33.9-34.7 µs): the insert searches a graph of up to 50,000 instead of up to 4,096. Not profiled further.
- **The small writes cost the same in every arm:** a write of 1,000 never reaches 4,096, so neither switch touches it.
- **"Whole write"** is the whole `GRAPH.QUERY` on the writer thread, planning the query included. The apply is about a fifth of it in B's big writes, a third in G's.

### Everything else

- **The 50 writes after each big write:** p99 417-465 ms and max 418-470 ms in every arm, except after G2's second big write: p99 587, max 705 ms.
  - The 705 ms write had one wait of 251 ms (a cut paced wait); the other 450 ms are not traced. PINGs during it took up to 6.5 ms.
  - Otherwise each of these writes is the 250 ms cut wait and the write's own ~160 ms.
- **All writes:** p99 418-432 ms; over 1 s only the two big writes, in every arm.
- **Writer waits:** none over 252 ms in any arm. B, B2 had 107-111 waits cut at W_max; G, F and their repeats 63-67. B has more because it stays over the cap longer.
- **Load time:** B, B2 163.7-173.7 s; G, G2 159.9-160.8 s; F, F2 172.6-175.4 s. The spread follows the big writes' own time.
- **Last write to one graph:** 6.5-7.5 s in every arm.
- **Recall@10 at ef 10 / 40 / 100:** .821-.829 / .971-.973 / .995 in every arm (PL7: .822-.826 / .971-.972 / .994-.995).
- **RSS peak:** 5,186-5,895 MiB. Batch 2's arms peaked about 400 MiB higher than batch 1's, all three of them; not looked into.
- **PING:**
  - Batch 1: p99 0.64-1.42 ms, max 30.7 ms (B), 104 ms (G), 152 ms (F).
  - Batch 2: p99 0.22-0.34 ms, max 1.0-10.1 ms.
  - G's 104 ms and F's 152 ms came during writes of 1,000, 89 s and 13 s into the load. F's came before its first big write, where F runs exactly the code B runs. So they are not the mechanism. They came with `mediaanalysisd` busy (above); PL7 also saw unexplained server-wide stalls of 9-28 ms.

## The test

**`pipeline8_big_write_graphs`** sits after `pipeline7_maxwait_debt` in `graph/src/index/falkordb/vector.rs`. It is `#[ignore]` and run by name; the logs are in `spike/pl8/logs/`.
- **Setup:** freeze size F 50, P_MAX 200, main 3,000 SIFT, mode 5. Three writes of 30, then one big write of 10 x F = 500 new vectors, plus:
  - 70 deletes: 60 of main's ids and 10 of the third small write's (more than F, so tombstones land past the first frozen graph, where F's fold has to carry them);
  - a delete then a rewrite of the same id, for 10 of main's ids and 5 of the third small write's.
  - 585 entries in all.
- **Arms, in one run:** B (both switches off), G (W_MAX = P_MAX), F.
- **Checks:**
  - a write of 30 publishes one graph in every arm (small writes unchanged);
  - B publishes one graph per F (12); G and F at most ceil(585 / 200) + 1 = 4, none over P_MAX, all 585 entries in them;
  - after the big write, the newest holder of each id decides (the deleted ids dead, nothing older showing through) and KNN (k = all) is the live set, each id once;
  - each rewritten id's newest holder is one of the big write's graphs, live; each deleted id's is one of them, dead;
  - then the folder and the merger run to one graph, checked at every step. A full graph (P_MAX entries) is never an input of a fold step; main ends with the live set.
- **Results:**
  - It passes: B 12 graphs, G 3 (200, 200, 185), F 3 (200, 200, 185); one graph after 9, 5 and 5 steps.
  - **Planted bug 23** (`FALKORDB_VECTOR_PL8_BUG=23`: F drops the last frozen graph) fails: "F the big write: 35 ids in the wrong state by position (bug 23)": the remainder's 35 new ids are gone.
  - **Planted bug 24** (F's fold carries the records but drops the frozen graph's tombstones) fails: "F the big write: 20 ids in the wrong state by position (bug 24): [50, 51, …]": 20 deleted ids whose older records show through again.
  - **Planted bug 25** (G ignores the cap) fails: "G: a published graph over P_MAX: [585] (bug 25)".
  - **The earlier tests still pass on this build:** `pipeline2_slots_min_merge_and_cap`, `pipeline3_one_graph_merge`, `pipeline4_continuous_fold_and_seal`, `pipeline5_seal_on_merger_request`, `pipeline6_paced_writer`, `pipeline7_maxwait_debt`, `pipeline_order_with_out_of_order_folds`. Planted bug 20 still fails `pipeline6_paced_writer`, and 21 and 22 still fail `pipeline7_maxwait_debt`.

## What changed from the brief, and why

1. **F publishes 49,152 + 49,152 + 1,696, not 50,000 + 50,000.** F folds whole frozen graphs of 4,096, and 12 of them is the most under 50,000. Its graphs are therefore under P_MAX, and the folder does not seal them for being full. It seals them anyway, because the next graph alone would take them past P_MAX, so the effect is the same.
2. **The test's deletes and rewrites of small-write ids are in the third small write, not the first.** With them in the first, arm B (both switches off, the folder's own path) failed: the first fold step copies the first small write's graph as its start, the deletes move its entry off a deleted record, and from the new entry 33 of P's 115 records cannot be reached, so KNN (k = all) misses them. That is the existing fold path at the test's tiny sizes (graphs of 30-50), not PL8's change, so the test avoids it and this report notes it below.
3. **The test checks "every vector comes out right" through the newest holder of each id and KNN (k = all),** as the earlier pipeline tests do. It does not compare the stored vector of a rewritten id: the search reads vectors from the attribute store.

## What this does not establish

- **Few runs:** each arm twice (B, G, F, then G2, B2, F2).
- **No ARM run.** On ARM the merger is about 2.4x slower (PL6), so the time over the cap is longer in every arm. Not measured.
- **One big-write size (100,000) and one shape (an UNWIND of new vectors).** A big write of deletes or rewrites puts tombstones in its graphs as well; the test covers that for correctness, not for speed.
- **G's cost for a W of 50,000 was measured as writer CPU only.** Its memory per write (a W of 50,000 with its in-degrees, private to the write) was not measured apart from the process RSS, which was no higher than B's in the same batch (G 5,186 against B 5,474 MiB; G2 5,885 against B2 5,856).
- **With several writers,** each one's W of up to 50,000 is private, so G's memory for writes in flight grows with the writers. Not measured.
- **The fold's entry problem in the test (change 2).** The first fold step's P lost reachability of 33 of 115 records when the deletes removed its entry. Found at the test's tiny sizes and without the server's settings (`FALKORDB_VECTOR_GUARD`, `DELSTEP`, and the rest). Whether it happens at real sizes was not checked. It is in the folder's path in every arm, B included.
- **The PING maxima of 31-152 ms in batch 1 are not traced.** They came during writes of 1,000, with `mediaanalysisd` busy. Nor is G2's 705 ms write after its second big write (250 ms of it a wait), nor why batch 2's RSS peaks were about 400 MiB above batch 1's in all three arms.
- **The big write's own time is noisy** (G: 15.3 and 21.8 s), probably from planning its 60 MB query, as in PL7. The apply CPU separates G's cost from B's cleanly, and batch 2's latencies agree with it; four big writes per arm are still few.
- **Only W_MAX = P_MAX = 50,000 was tried.** A W cap between 4,096 and 50,000 (fewer graphs than B, cheaper inserts than G) was not.

## Commits

On `spike/vector-engine`, not pushed:
- `8483c1124`: the switches `FALKORDB_VECTOR_W_MAX` (G) and `FALKORDB_VECTOR_W_FOLD` (F), both off by default; the per-commit apply counters in VSTATS; the test `pipeline8_big_write_graphs` with planted bugs 23, 24 and 25; the driver, runner and table; the tests' logs and the build's sha256.
- `0755933e4`: the run outputs and this report.
- The next commit adds only this list and the end time.
