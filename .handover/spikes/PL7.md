# PL7 (#4030): the paced writer after a big write, and a cap on any single wait

Ran 21:42 to 22:19 IST on 12-11, on the Mac. Approved at 21:35 IST.

**Why.** PL6's paced writer was measured only with writes of 1,000. The worry: after one write of 100,000, either the pacer charges the next small write 100,000 / r, or the backlog jumps over the hard cap and the next writes stop until merges drain it. Either way a small write could wait tens of seconds. So:
1. Under PL6's pacing, what happens to the writes after a big write?
2. Does a cap on any single wait, with the rest of the debt carried to later writes, fix it while the backlog and the reads stay acceptable?

## Bottom line

**1. Under PL6's pacing (A), the write after each big write was stopped for 8.5 s and 10.0 s, by the hard cap, not by the pacer.** A2, a repeat: 8.6 s and 10.3 s.
- **The pacer never charged the 100,000.** A big write's pacing decision is made after its read phase, which plans the 60 MB query. By then the merger had drained the backlog to S or below, which resets `t_next`. So the next write is charged nothing (PL6's rule: the first write above S passes at once).
- **The hard cap did the stopping.** The big write freezes 25 graphs (24 of 4,096 and one of 1,696), and puts 100,000 vectors outside main. Both limits are crossed: more than 16 graphs, and more than 65,536 (70,000 the second time) vectors. The next write waits until the first merge after the big write publishes.
  - That merge starts about 3 s after the commit, takes 49,152 vectors and runs for 6-8 s.
  - **H (the hard cap only) is the same:** stops of 8.6-8.9 s and 10.2 s (H, H2).
- **The 50 writes after each big write:**
  - A, A2: p99 5.4-6.0 s, max 8.7-10.5 s.
  - H, H2: p99 6.9-7.6 s, max 8.8-10.4 s.
  - In A and A2, a second hard stop of 2.6-2.8 s came 15 writes after the first big write. The pacer at r/2 let the backlog climb back to 65,848, just over the cap.
- **The reads while the backlog was over the cap** (8-11 s from the commit): p99 1.64-1.93 ms, against 1.41-1.50 for the whole load. The big write's 25 graphs put up to 26 graphs in a read. That comes from the big write itself, in every arm.

**2. Yes for the writes. The reads and the backlog pay a bounded price, about twice as long over the cap.**
- **B (pacing with each wait capped at 250 ms, run twice):**
  - **The 50 writes after each big write:** p50 408-411 ms, p99 430-450 ms, max 432-458 ms. Every one of them waited 250 ms (a paced wait cut at W_max) and then ran for about 155 ms.
  - **All writes:** none over 1 s but the two big writes themselves. No wait over 252 ms, except one of 315 ms during a server-wide stall (below).
  - **The debt was carried and paid:**
    - The write after each big write was charged 16.7 s and 19.5 s (B; B2 the same).
    - The next writes paid 12.7 s and 15.0 s of it, each at most 250 ms, until the backlog fell to S. That ends the debt.
    - For comparison, 100,000 / r was 12.4 s and 14.5 s at the r measured then (8,076 and 6,903 vectors/s).
- **The price.** The writer keeps going over the cap, at about 2,400 vectors/s:
  - **The backlog** peaked at 120,000-125,000, against 100,000 in A and H.
  - **It stayed over the cap 15-18 s from the commit,** against 8-11 s.
    - The cause: the merger publishes in steps of about 49,152 vectors, one every 5-8 s.
    - With the writer stopped, the first publish brings the backlog under the cap (100,000 − 49,152 = 50,848).
    - With the writer going on, the backlog is at about 122,000 when that publish comes, so 72,848 are left, still over the cap. It takes the second publish.
  - **Graphs per read** reached 33, against 26.
  - **Reads from the commit until back under the cap:** p99 2.39-2.59 ms against 1.64-1.93 in A and H; p50 the same (0.55-0.58 against 0.54-0.61). The p99.9 ranges overlap (2.97-3.59 against 1.95-3.90).
  - **Over the whole load:** read p99 1.71-1.74 ms against 1.41-1.50.
  - **The load took 169-172 s against 155-168 s.** Most of that spread is the big writes' own time: the two arms with a 12 s big write (A, H2) loaded in 155-156 s.
  - **Last write to one graph:** 6.6-7.0 s, against 6.6-8.6 s in A and H.
- **B100 (each wait capped at 100 ms):**
  - The 50 writes after a big write: p99 279-307 ms, max 280-312 ms.
  - But the backlog peaked at 134,000-142,000 and a read searched up to 40 graphs.
  - Reads from the commit until back under the cap: p99 3.17-3.24 ms, p99.9 3.78-4.07.
  - At 100 ms the cap cuts waits even with no debt above 3/4 of the cap (245 cut waits against 110 in B). There a write of 1,000 needs a cycle of about 300 ms at r/2, so the writer runs faster than r/2.
- **Single writes (S1, B's settings, 200k CREATEs of one vector):**
  - No waits at all.
  - The backlog never went above S: at most 6,314 not in main, against S = 32,768.
  - Write p50 / p99 / p99.9 / max: 0.2 / 0.4 / 0.6 / 7.4 ms (PL4's single writes, mode 4 with 4 merge threads: 0.2 / 0.5 / 0.6 / 18).
  - So pacing costs single writes nothing here, because it never engages.

## What was run

- **Load:** 1M SIFT, in order:
  - 300 writes of UNWIND 1,000;
  - one UNWIND 100,000 (the next 100 texts joined: a 60 MB query);
  - 300 of 1,000;
  - one of 100,000;
  - 200 of 1,000.
- **Setup:**
  - One writer at full speed, one reader at KNN k 40 throughout, and a PING every 100 ms from its own process.
  - Mode 5, 2 merge threads (`FALKORDB_VECTOR_MERGE_THREADS=2`).
  - The 12 GB RSS cap. No arm came near it: the peak was 5.7 GB.
- **Arms:**
  - **A:** PL6's pacing (`FALKORDB_VECTOR_PACE=1`, the hard cap a stop).
  - **B, B2:** pacing plus the per-wait cap (`FALKORDB_VECTOR_PACE_MAXWAIT_MS=250`, new, off by default).
  - **H:** the hard cap only (the control).
  - **B100:** the per-wait cap at 100 ms.
  - **S1:** B's settings, 200,000 CREATEs of one vector each. No recall: the ground truth is for 1M.
  - **A2, H2:** A and H again, added at the end since time was left.
- **Order:** A, B, H (21:48-21:59 IST); the Rust tests (22:00); B100, B2, S1 (22:01-22:10); A2, H2 (22:10-22:17). One server at a time.
- **Build:** release, `cargo +1.100.0 build --release`. Stock cargo 1.96 fails in native-deps on `map_or_default`, as ROLE.md says.
  - Every arm loaded a copy of the same bytes: `pl7.so`, sha256 `850e0e5d…`, in `spike/pl7/logs/so_sha256.txt`.
  - It is the source of commit `9713fa989` less the test, which is test-only code.
- **Driver:** PL6's, copied to `spike/pl7/pl7.py`. Runner: `spike/pl7/run.sh`.
  - Each batch ran from its own copy of both in the scratchpad; the copies matched the committed files, checked with `cmp`.
  - `pl7.py` was edited only to add A2 and H2, after the batches before had finished, and that batch ran from a new copy.
- **Every big-write arm ended clean:** 1,000,000 nodes, recall@10 at ef 10 / 40 / 100 of .822-.826 / .971-.972 / .994-.995 (PL6: .822-.829 / .970-.974 / .994-.995).

## The per-wait cap as built (`FALKORDB_VECTOR_PACE_MAXWAIT_MS`)

As proposed:
- **No paced wait is longer than W_max.** A wait cut short keeps its remainder in `t_next`, so the next writes pay it, each at most W_max.
- **Above the hard cap the writer does not stop.** It is paced at r/2, each wait at most W_max.

Changed from the proposal, and why:
1. **The first paced write after a reset is charged min(n, backlog − S) / r, not nothing.**
   - Without this, a big write that lands while the backlog is at or under S leaves no debt at all. That is exactly what happened in A.
   - With it, the write after each big write was charged min(100,000, 100,000 − 32,768) = 67,232 vectors at r/2: 16.7 s.
   - It also touches small writes: the first write above S now pays up to 1,000 / r, about 150 ms, instead of 0.
2. **More graphs than the graph cap (16) forces r/2,** as more vectors than 3/4 of the vector cap already does. "Above the hard cap" covers both of its limits. Here both were crossed together, so this changed no wait.
3. **The hard cap's own wait.**
   - When the pacer ran for the write (it knows r, and the backlog is above S), the write goes on with no hard-cap wait: the pacer already paces it at r/2.
   - Only when the pacer did not run (before the first merge publishes, or too many graphs while the vectors are at or under S) does the write wait while capped, for at most W_max.
   - So a write has at most one wait, and "at most W_max per wait" is also "at most W_max per write".
   - No bounded hard-cap wait happened in any run.

Kept from PL6:
- A paced wait still ends early when a publish brings the backlog to S or below, and `t_next` resets.
- That reset forgives the rest of the debt. It is what ended the debt in B, 20.6 s and 24.8 s after the commits.

Logging: with the switch on, every pacing decision is a `wait` row in VFOLDLOG, including those with ns 0. Each row has `reason` (paced or paced_cut), `cut`, `debt_ns`, `over`, `graphs_over`, `half` and `early`. A write let through over the cap also logs an `over_cap_paced` row (ns 0).

## The tables

| | A: PL6's pacing | A2 | H: hard cap only | H2 | B: pacing + per-wait cap 250 ms | B2: B again | B100: per-wait cap 100 ms |
|---|---|---|---|---|---|---|---|
| **big write 1: its own latency** | 12.19 s | 18.90 s | 19.17 s | 12.39 s | 19.16 s | 19.68 s | 20.15 s |
| the 50 writes after big write 1: p50 / p99 / max, ms | 93 / 5,799 / 8,652 | 99 / 5,981 / 8,785 | 94 / 7,146 / 9,115 | 97 / 6,859 / 8,827 | 409 / 431 / 434 | 411 / 436 / 438 | 259 / 279 / 280 |
| their waits by reason (count, total, max) | paced 18, 1.38 s, max 151 ms; hard cap by vectors 1, 2.59 s, max 2,593 ms; hard cap by both 1, 8.50 s, max 8,498 ms | paced 18, 1.38 s, max 161 ms; hard cap by vectors 1, 2.81 s, max 2,809 ms; hard cap by both 1, 8.62 s, max 8,624 ms | hard cap by vectors 1, 4.93 s, max 4,930 ms; hard cap by both 1, 8.95 s, max 8,948 ms | hard cap by vectors 1, 4.65 s, max 4,647 ms; hard cap by both 1, 8.65 s, max 8,647 ms | paced, cut at W_max 50, 12.53 s, max 251 ms | paced, cut at W_max 50, 12.53 s, max 251 ms | paced, cut at W_max 50, 5.03 s, max 101 ms |
| most not in main after big write 1 (sampled) | 100,000 | 100,000 | 100,000 | 100,000 | 120,000 | 121,000 | 134,000 |
| above the hard cap from big write 1's commit (1 s samples) | 8 s in a row; peak 100,000 against a cap of 65,536 | 9 s in a row; peak 100,000 against a cap of 65,536 | 9 s in a row; peak 100,000 against a cap of 65,536 | 9 s in a row; peak 100,000 against a cap of 65,536 | 16 s in a row; peak 120,000 against a cap of 65,536 | 15 s in a row; peak 121,000 against a cap of 65,536 | 15 s in a row; peak 134,000 against a cap of 65,536 |
| reads from its commit until back under the cap, p50 / p99 / p99.9 ms | 0.54 / 1.86 / 2.93 (10,909 reads over 9 s) | 0.55 / 1.69 / 3.07 (11,753 reads over 10 s) | 0.57 / 1.93 / 3.09 (11,361 reads over 10 s) | 0.56 / 1.76 / 3.90 (11,028 reads over 9 s) | 0.55 / 2.59 / 3.59 (20,256 reads over 16 s) | 0.57 / 2.46 / 3.01 (19,328 reads over 16 s) | 0.59 / 3.24 / 3.78 (17,007 reads over 16 s) |
| reads in the 30 s after big write 1, p50 / p99 / p99.9 ms | 0.51 / 1.63 / 2.22 | 0.54 / 1.58 / 2.66 | 0.54 / 1.74 / 2.69 | 0.54 / 1.62 / 2.81 | 0.51 / 2.35 / 3.42 | 0.53 / 2.07 / 2.94 | 0.54 / 2.85 / 3.71 |
| graphs per read in those 30 s: mean; p99, max | 4.89; p99 26, max 26; most in any second until the next big write 26 | 5.10; p99 26, max 26; most in any second until the next big write 26 | 5.10; p99 26, max 26; most in any second until the next big write 26 | 5.31; p99 26, max 26; most in any second until the next big write 26 | 5.36; p99 31, max 32+; most in any second until the next big write 32 | 5.26; p99 31, max 32+; most in any second until the next big write 32 | 5.78; p99 32, max 32+; most in any second until the next big write 32 |
| PING during big write 1: p99 / max ms (n) | 0.51 / 1.82 (122) | 0.30 / 0.48 (189) | 0.39 / 0.48 (192) | 0.31 / 0.76 (124) | 0.26 / 0.64 (191) | 0.29 / 0.53 (196) | 0.33 / 0.74 (202) |
| **big write 2: its own latency** | 19.41 s | 19.92 s | 19.25 s | 19.35 s | 20.19 s | 20.14 s | 20.58 s |
| the 50 writes after big write 2: p50 / p99 / max, ms | 215 / 5,442 / 10,160 | 221 / 5,527 / 10,480 | 93 / 7,522 / 10,371 | 96 / 7,582 / 10,404 | 408 / 430 / 432 | 411 / 450 / 458 | 261 / 307 / 312 |
| their waits by reason | paced 27, 3.22 s, max 206 ms; hard cap by vectors 1, 0.23 s, max 227 ms; hard cap by both 1, 10.00 s, max 9,996 ms | paced 28, 3.49 s, max 213 ms; hard cap by vectors 1, 0.00 s, max 4 ms; hard cap by both 1, 10.31 s, max 10,314 ms | hard cap by vectors 1, 4.41 s, max 4,406 ms; hard cap by both 1, 10.21 s, max 10,207 ms | hard cap by vectors 1, 4.49 s, max 4,487 ms; hard cap by both 1, 10.24 s, max 10,240 ms | paced, cut at W_max 50, 12.54 s, max 252 ms | paced, cut at W_max 50, 12.53 s, max 251 ms | paced, cut at W_max 50, 5.03 s, max 101 ms |
| most not in main after big write 2 (sampled) | 100,000 | 100,000 | 100,000 | 100,000 | 125,000 | 123,000 | 140,000 |
| above the hard cap from big write 2's commit (1 s samples) | 10 s in a row; peak 100,000 against a cap of 70,000 | 11 s in a row; peak 100,000 against a cap of 70,000 | 10 s in a row; peak 100,000 against a cap of 70,000 | 10 s in a row; peak 100,000 against a cap of 70,000 | 18 s in a row; peak 125,000 against a cap of 70,000 | 17 s in a row; peak 123,000 against a cap of 70,000 | 18 s in a row; peak 140,000 against a cap of 70,000 |
| reads from its commit until back under the cap | 0.56 / 1.71 / 2.16 (14,222 reads over 11 s) | 0.61 / 1.64 / 1.95 (14,109 reads over 11 s) | 0.56 / 1.78 / 2.54 (13,720 reads over 11 s) | 0.59 / 1.76 / 2.09 (13,677 reads over 11 s) | 0.57 / 2.39 / 3.38 (23,715 reads over 18 s) | 0.58 / 2.39 / 2.97 (22,589 reads over 18 s) | 0.66 / 3.17 / 4.07 (19,561 reads over 19 s) |
| reads in the 30 s after big write 2, p50 / p99 / p99.9 ms | 0.55 / 1.58 / 2.15 | 0.57 / 1.57 / 2.75 | 0.54 / 1.68 / 2.61 | 0.56 / 1.62 / 2.22 | 0.56 / 2.19 / 3.70 | 0.55 / 2.16 / 3.06 | 0.58 / 2.88 / 3.79 |
| graphs per read in those 30 s | 4.99; p99 26, max 26; most in any second until the next big write 26 | 5.32; p99 26, max 26; most in any second until the next big write 26 | 5.09; p99 26, max 26; most in any second until the next big write 26 | 5.07; p99 26, max 26; most in any second until the next big write 26 | 5.50; p99 31, max 32+; most in any second until the next big write 32 | 5.18; p99 31, max 32+; most in any second until the next big write 32 | 5.99; p99 32, max 32+; most in any second until the next big write 32 |
| PING during big write 2: p99 / max ms (n) | 0.26 / 0.35 (195) | 0.29 / 0.42 (199) | 0.49 / 14.92 (193) | 0.33 / 6.87 (193) | 0.91 / 7.31 (202) | 0.41 / 0.71 (201) | 1.59 / 3.92 (206) |
| **all writes: p50 / p99 / p99.9 / max, ms** | 93.2 / 359.2 / 13630.5 / 19,413.1 | 97.4 / 372.0 / 19104.6 / 19,917.4 | 94.2 / 3104.4 / 19186.0 / 19,245.8 | 96.8 / 2613.1 / 13778.3 / 19,347.7 | 97.9 / 427.3 / 19362.6 / 20,186.9 | 99.7 / 431.2 / 19772.8 / 20,138.6 | 103.8 / 284.6 / 20236.0 / 20,580.1 |
| writes over 1 s / over 0.5 s | 5 / 6 | 5 / 5 | 11 / 13 | 11 / 15 | 2 / 3 | 2 / 3 | 2 / 2 |
| writer waits by reason (count, total, max) | paced 242, 15.39 s, max 225 ms; hard cap by vectors 2, 2.82 s, max 2,593 ms; hard cap by both 2, 18.49 s, max 9,996 ms | paced 227, 15.14 s, max 220 ms; hard cap by vectors 2, 2.81 s, max 2,809 ms; hard cap by both 2, 18.94 s, max 10,314 ms | hard cap by vectors 11, 26.08 s, max 4,930 ms; hard cap by both 2, 19.16 s, max 10,207 ms | hard cap by vectors 11, 26.02 s, max 4,647 ms; hard cap by both 2, 18.89 s, max 10,240 ms | paced 169, 9.17 s, max 228 ms; paced, cut at W_max 109, 27.40 s, max 315 ms | paced 145, 8.50 s, max 215 ms; paced, cut at W_max 110, 27.56 s, max 251 ms | paced 118, 4.87 s, max 99 ms; paced, cut at W_max 245, 24.62 s, max 101 ms |
| writes let through over the hard cap (paced instead) | – | – | – | – | 81 | 81 | 172 |
| the pacer: debt carried, cut waits | max 0.0 s; cut waits 0; writes paced over a cap 2; at r/2 59; ended early 5 | max 0.0 s; cut waits 0; writes paced over a cap 2; at r/2 58; ended early 8 | – | – | max 19.5 s; cut waits 109; writes paced over a cap 82; at r/2 103; ended early 6 | max 19.6 s; cut waits 110; writes paced over a cap 82; at r/2 101; ended early 5 | max 27.6 s; cut waits 245; writes paced over a cap 172; at r/2 222; ended early 4 |
| most not in main | 100,000 (sampled 100,000; at a write 100,000) | 100,000 (sampled 100,000; at a write 100,000) | 100,000 (sampled 100,000; at a write 100,000) | 100,000 (sampled 100,000; at a write 100,000) | 125,000 (sampled 125,000; at a write 125,000) | 125,000 (sampled 123,000; at a write 125,000) | 142,000 (sampled 140,000; at a write 142,000) |
| 1 s samples above the hard cap | 23 s; most over the cap 34,464 (backlog 100,000) | 24 s; most over the cap 34,464 (backlog 100,000) | 45 s; most over the cap 34,464 (backlog 100,000) | 47 s; most over the cap 34,464 (backlog 100,000) | 34 s; most over the cap 55,000 (backlog 125,000) | 32 s; most over the cap 55,464 (backlog 123,000) | 45 s; most over the cap 70,000 (backlog 140,000) |
| reads during the load, p50 / p99 / p99.9 ms | 0.46 / 1.43 / 1.95 | 0.47 / 1.41 / 2.03 | 0.47 / 1.50 / 2.07 | 0.48 / 1.46 / 2.14 | 0.46 / 1.74 / 2.85 | 0.47 / 1.71 / 2.72 | 0.47 / 2.09 / 3.48 |
| graphs per read during the load: mean; p99, max | 3.17; p99 26, max 26 (most one read searched: 26) | 3.06; p99 26, max 26 (most one read searched: 26) | 3.11; p99 26, max 26 (most one read searched: 26) | 3.23; p99 26, max 26 (most one read searched: 26) | 3.06; p99 27, max 32+ (most one read searched: 33) | 3.07; p99 27, max 32+ (most one read searched: 33) | 3.16; p99 32, max 32+ (most one read searched: 40) |
| reads in the 30 s after the last write | 0.34 / 0.56 / 1.48 | 0.34 / 0.53 / 0.76 | 0.34 / 0.50 / 0.75 | 0.34 / 0.87 / 2.38 | 0.34 / 0.63 / 1.01 | 0.34 / 0.53 / 0.81 | 0.34 / 0.53 / 0.76 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.14 / 0.32 / 4.24 (1,553) | 0.15 / 0.55 / 9.57 (1,679) | 0.15 / 0.32 / 14.92 (1,613) | 0.14 / 0.37 / 27.79 (1,560) | 0.15 / 0.60 / 26.78 (1,690) | 0.15 / 0.39 / 9.80 (1,715) | 0.15 / 0.43 / 27.74 (1,694) |
| load time, s | 155.3 | 168.0 | 161.3 | 156.1 | 169.1 | 171.5 | 169.4 |
| last write → one graph / first write → one graph, s | 6.8 / 162.1 | 6.6 / 174.6 | 6.8 / 168.1 | 8.6 / 164.7 | 7.0 / 176.0 | 6.6 / 178.2 | 6.5 / 176.0 |
| merger throughput during the load, vectors/s | 5,989 | 5,542 | 5,939 | 6,139 | 5,654 | 5,579 | 5,471 |
| nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 ef 10 / 40 / 100 | .8232 / .9720 / .9949 | .8254 / .9716 / .9948 | .8259 / .9713 / .9946 | .8225 / .9706 / .9945 | .8254 / .9714 / .9944 | .8256 / .9708 / .9944 | .8249 / .9723 / .9945 |
| RSS peak, MiB | 5,492 | 5,494 | 5,683 | 5,433 | 5,370 | 5,616 | 5,499 |
| Mac load average (1 min) | 2.0-5.5 | 3.5-6.8 | 3.4-5.3 | 3.8-8.1 | 4.0-5.5 | 4.2-8.0 | 3.3-7.1 |

S1 (single writes):

| | S1: 200k single CREATEs, B's settings |
|---|---|
| **all writes: p50 / p99 / p99.9 / max, ms** | 0.2 / 0.4 / 0.6 / 7.4 |
| writes over 1 s / over 0.5 s | 0 / 0 |
| writer waits by reason (count, total, max) | none |
| most not in main | 6,314 (sampled 6,314; at a write 0) |
| 1 s samples above the hard cap | 0 s |
| reads during the load, p50 / p99 / p99.9 ms | 0.30 / 0.63 / 0.82 |
| graphs per read during the load: mean; p99, max | 2.51; p99 4, max 5 (most one read searched: 5) |
| reads in the 30 s after the last write | 0.26 / 0.33 / 0.55 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.13 / 0.29 / 6.25 (404) |
| load time, s | 40.4 |
| last write → one graph / first write → one graph, s | 1.7 / 42.1 |
| merger throughput during the load, vectors/s | 4,866 |
| nodes at the end | 200,000 |
| RSS peak, MiB | 450 |
| Mac load average (1 min) | 3.8-4.8 |

**How to read the tables:**
- **"Above the hard cap from the commit"** counts the 1 s samples in a row, from the big write's commit, in which the vectors not in main were over max(10% of main, 65,536). Main is counted from the published merges.
- **"Graphs per read … max 32+"** means the histogram's top bucket (32 or more). The most graphs one read searched is the `fc_q_graphs_max` gauge, given in the load row.
- **Waits are matched to the write in flight** by time. "Paced, cut at W_max" is a paced wait that W_max cut short.
- **Not in main** is the sampled `fc_unfolded_vecs` gauge (1 s), or the backlog at a write's pacing decision, whichever is higher.
- **The full outputs are in `spike/pl7/out/`:**
  - `rows.jsonl`;
  - per arm: writes, reader and PING samples, 1 s samples, the merge and fold logs (the fold log holds the wait rows);
  - `table.md` and `table_s1.md`, from `spike/pl7/table.py`.

## Answers

### 1. The writes after a big write under PL6's pacing (A; H as the control)

- **The big write itself took 12.2-20.6 s,** with no wait in it: 12.2 and 12.4 s for two of the 14 big writes (A's first, H2's first), 18.9-20.6 s for the rest. That is its own work: planning a 60 MB query and inserting 100,000 vectors.
  - During that time the one writer sends nothing else, and the merger drains the backlog. So each big write starts from a near-empty backlog and commits 100,000 at once.
- **The next write stopped for 8.5-8.6 s after the first big write and 10.0-10.3 s after the second (A, A2).**
  - The reason was the hard cap by both limits: 25 graphs over 16, and 100,000 vectors over 65,536 or 70,000.
  - The stop lasts until the first merge after the commit publishes. That merge starts about 3 s after the commit, takes 49,152 vectors (12 graphs of 4,096) and runs 6-8 s. Its publish brings the backlog to about 51,000, under the cap.
- **The pacing debt never came, because of a hole in PL6's pacer.**
  - The big write's own pacing decision is made after its read phase, seconds after it was sent.
  - By then the backlog was at or under S, so `t_next` reset. The next write found `t_next` empty and was charged nothing for the 100,000.
  - The evidence: B logs every decision and has no decision row for either big write, so the backlog was at or under S at that point. In A, the paced waits after the stop charge n = 1,000.
- **After the stop, A paced at r/2,** since the backlog was over 3/4 of the cap. After the first big write that let the backlog climb back to 65,848, over the 65,536 cap, and a second hard stop of 2.6 s followed (write 316; 2.8 s in A2). After the second big write the same happened, with a stop of 0.23 s (4 ms in A2).
- **The 50 writes after each big write:**
  - A, A2: p50 93-99 and 215-221 ms, p99 5.8-6.0 and 5.4-5.5 s, max 8.7-8.8 and 10.2-10.5 s.
  - H, H2: p99 6.9-7.6 s, max 8.8-10.4 s. H also had a second stop of 4.4-4.9 s within those 50 writes.
- **All writes:**
  - A, A2: p99 359-372 ms, 5 writes over 1 s: the two big writes, the write right after each, and write 316 (2.8 s, with the second stop).
  - H, H2: p99 2.6-3.1 s, 11 writes over 1 s. Without pacing, H also stops at the cap many times during the small writes.
- **The backlog:**
  - Peak 100,000 in both, the big write itself.
  - Over the cap 8-11 s in a row from each commit.
  - 23-24 s of the load over the cap in A, against 45-47 s in H (H goes over it during the small writes too).
- **The reads:**
  - The big write's 25 graphs put up to 26 graphs in a read (p99 26 in the 30 s after) in every arm, whatever the writer does.
  - Reads from the commit until back under the cap: p99 1.64-1.93 ms, p99.9 1.95-3.90.
  - Reads in the 30 s after: p99 1.57-1.74.
  - Over the whole load: p99 1.41-1.50.
- **PING:** p99 0.32-0.55 ms, max 4.2-27.8 ms over the load. The 27.8 ms is in H2, which has no pacing. The PINGs sent while the writer was waiting (283-451 per arm, every arm) had p99 0.21-0.51 ms and max 0.29-7.27 ms, so no wait, paced or hard cap, holds the GIL or the write lock.

### 2. The per-wait cap (B, B2; B100)

**It removes the long waits after a big write.**
- **The 50 writes after each big write:** p50 408-411, p99 430-450, max 432-458 ms. That is the 250 ms cut wait, then the write's own ~155 ms.
  - The ~155 ms includes PL6's side finding: a write that waited 10 ms or more plans its 600 KB query again, because the reader evicts its plan from the cache.
- **All writes:** p99 427-431 ms; over 1 s, only the two big writes.
- **Waits:** in B, 278 waits with ns > 0 (109 cut at W_max), max 315 ms. In B2, 255 (110 cut), max 251 ms. No hard-cap stop and no bounded hard-cap wait.
- **The 315 ms wait** was a 250 ms wait that woke 65 ms late. At the same moment a PING took 26.8 ms and that write took 916 ms, so the whole server stalled once.
  - B2 had a similar stall: a write of 681 ms with no wait in it, while a PING took 8.8 ms.
  - The cause is not traced. It is the same kind as PL6's P arm stall.

**The debt is paid, about n / r.**
- The write after each big write was charged 16.7 s (67,232 vectors at r/2) and 19.5 s.
- The writes after it paid 12.7 s and 15.0 s, 250 ms at a time (50 and 59 writes).
- Then the backlog fell to S, during a wait, which reset `t_next` and dropped the remaining 4-5 s.
- 100,000 / r was 12.4 s and 14.5 s at the r measured then (8,076 and 6,903 vectors/s), so the writes paid about n / r.
- The backlog did not run away: it fell to S 20.6 s and 24.8 s after the commits.

**What the reads and the backlog pay.**
- While debt remains, the writer runs at 1,000 vectors per ~410 ms, about 2,400 vectors/s. The merger's measured rate was 6,900-8,100 vectors/s.
- **The backlog** peaked at 120,000-125,000 (A and H: 100,000), 9-10 s after the commit.
- **Over the cap 15-18 s in a row from each commit,** against 8-11 s.
  - Most over the cap: 55,000 (A and H: 34,464).
  - It goes down at merge publishes only, about 49,152 at a time, one every 5-8 s, and needs two of them instead of one (the arithmetic is in the bottom line).
  - Over the whole load, 32-34 s over the cap, against 23-24 s in A and 45-47 s in H.
- **Graphs per read:** a read searched up to 33 graphs (A and H: 26), p99 31 in the 30 s after (A and H: 26). That is the small writes' graphs on top of the big write's 25.
- **Reads from the commit until back under the cap:** p50 0.55-0.58, p99 2.39-2.59, p99.9 2.97-3.59 ms. A and H: 0.54-0.61 / 1.64-1.93 / 1.95-3.90.
- **Reads in the 30 s after each big write:** p99 2.07-2.35 ms, against 1.57-1.74.
- **Over the whole load:** reads p50 0.46-0.47 and p99 1.71-1.74 ms, against 1.41-1.50. The load took 169-172 s against 155-168; first write to one graph 176-178 s against 162-175. Last write to one graph 6.6-7.0 s, against 6.6-8.6.
- **PING:** p99 0.39-0.60 ms, max 9.8 and 26.8 ms (the stalls above), against p99 0.32-0.55 and max 4.2-27.8 in A and H.

**B100: shorter waits, more backlog.**
- The 50 writes after a big write: p99 279-307 ms, max 280-312.
- The backlog peaked at 134,000-142,000 and a read searched up to 40 graphs. Reads from the commit until back under the cap: p99 3.17-3.24 ms, p99.9 3.78-4.07.
- A 100 ms cap also cuts the ordinary r/2 waits. A 1,000-vector write needs about a 300 ms cycle at r/2, about 150 ms of it its own. So above 3/4 of the cap the writer ran faster than r/2: 245 cut waits against 110 in B.

**So, does the per-wait cap fix it?**
- **For the writes, yes:** no small write waited more than W_max, against 8.5-10.2 s stops.
- **The price is on the reads for 15-18 s after a big write,** instead of 8-11 s: p99 about 2.4-2.6 ms against 1.6-1.9 ms, and up to 33 graphs per read against 26.
- Whether that price is acceptable is the engineer's call. These numbers are from the Mac. Each merge step there takes 5-8 s, and on ARM the merger is about 2.4x slower (PL6), so each step would take longer. That is arithmetic, not measured.

## The test

**`pipeline7_maxwait_debt`** sits next to `pipeline6_paced_writer` in `graph/src/index/falkordb/vector.rs`. It is `#[ignore]` and run by name; the logs are in `spike/pl7/logs/`.
- **Setup:** W_max 50 ms, vector cap 1,000 (S 500, 3/4 at 750), merger rate 2,000 vectors/s, the backlog a level the test sets (600, paced at r). A write of 2,000 vectors (1 s at r) is followed by writes of 20 (10 ms each), each instant.
- **Checks:**
  - **The first write above S** is charged min(n, backlog − S) / r (50 ms).
  - **After the big write:**
    - no wait longer than W_max + 15 ms;
    - the first wait is cut;
    - the waits until the debt is gone add up to (2,000 + the small writes' n) / r, within 10%;
    - the remainder carried after the first wait is over 800 ms.
  - **The hard cap's wait** is cut at W_max (50 ms) when the pacer did not run, and is 0 when it did.
  - **Over the vector cap, or the graph cap:** r/2.
  - **Below S:** no wait. Back above S, the write is charged min(n, backlog − S) / r.
- **Results:**
  - It passes: 25 writes paid the debt, 1,241 ms of waits against 1,240 wanted, max 51.2 ms.
  - **Planted bug 21** (`FALKORDB_VECTOR_PACE_BUG=21`: a cut wait's remainder dropped) fails with: "the debt was not paid: waits of 61 ms over 2 writes, want about (2000 + 20) / r = 1010 ms (bug 21 drops the remainder)".
  - **Planted bug 22** (the cap not applied to the hard cap's wait) fails with: "the hard cap's wait is not capped: the writer stops until a publish (bug 22)".
  - **The earlier tests still pass on this build:** `pipeline6_paced_writer` (and its planted bug 20 still fails it), `pipeline5_seal_on_merger_request`, `pipeline4_continuous_fold_and_seal`, `pipeline3_one_graph_merge`, `pipeline2_slots_min_merge_and_cap`, `pipeline_order_with_out_of_order_folds`.

## What this does not establish

- **Few runs:** A, H and B twice each; B100 and S1 once.
- **No ARM run.** The time over the cap is set by the merge steps: about 49,152 vectors, 5-8 s each on the Mac. On ARM each step would take longer and the writer is slower too. Not measured.
- **One writer.** With several writers, `t_next` and the debt are shared, and one writer's big write charges the others.
- **One big-write size (100,000), and the big writes always landed on a near-empty backlog.**
  - Here the big write's own 12-20 s let the merger drain everything first.
  - A big write that commits fast (vectors passed as parameters, so no 60 MB query to plan) would land on top of the usual 50,000-70,000 backlog. It would go further over the cap, for longer. Not measured.
- **The jump to 26 graphs per read after a big write is the big write's own 25 graphs,** in every arm. Pacing the writer cannot change it; only the fold and merge path can, for example by merging the big write's graphs sooner.
  - The first merge after the commit started about 3 s later.
  - Why it waits 3 s and takes 12 graphs at a time was not looked into.
- **Two big writes took 12.2-12.4 s** (A's first, H2's first), against 18.9-20.6 s for the other 12, with no wait in any of them. Not traced. PL6's plan-cache effect (the 60 MB query planned twice) would fit the 7 s, but that is not verified.
- **The single-vector arm never engaged pacing** (the backlog stayed under S). So it shows no cost when pacing is off, not the cost of pacing single writes over S.
- **The constants are untuned:** W_max at 250 and 100 only, S at half the cap, r/2 above 3/4. The min(n, backlog − S) charge was tried only in its one form.
- **The server-wide stalls are not traced:** B at 147 s, B2 at 20 s, and PINGs of 15-28 ms in H and H2, which have no pacing.

## Commits

On `spike/vector-engine`, not pushed:
- `9713fa989`: the switch `FALKORDB_VECTOR_PACE_MAXWAIT_MS` (off by default), the test `pipeline7_maxwait_debt` with planted bugs 21 and 22, the driver, runner and table, and the tests' logs.
- `4e5ea70d9`: the run outputs, the driver's repeat arms A2 and H2, and this report.
- The next commit adds only this list.
