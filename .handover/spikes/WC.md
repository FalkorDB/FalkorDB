# WC (#4030): design B, W frozen at every commit, against today's design (Mac)

**Question.** Is design B workable, and what does it gain or cost against today's design?
- Writers: latency and CPU per vector.
- Readers: latency, and graphs searched per read.
- Does the fold keep up with single-vector writes?
- What should the cap count?

## The picture

```
today (MF):  a write ──► W (shared, published at each commit, readers search it)
                          └─ at 4,096 entries ─► frozen graph ─► fold into P ─► merge into main

design B:    a write ──► W (private to the write; never published)
                          ├─ at 4,096 entries ─► frozen graph   (a 7,000 write: 4,096 + 2,904)
                          └─ at commit ────────► frozen graph   (a 1-vector write: a graph of 1)
             frozen graphs ─► the fold: all waiting graphs in one step ─► P (published once)
             P at 4,096 and no merge running ─► the merge takes P alone ─► main
             a read searches: main, the graph the merge is taking, P, the graphs not yet folded
```

So in design B, the work that today's writer does inside W (searching W to link a new vector) moves to the fold job. The writer only builds the small graph of its own write.

## Answer, in short
- **Single-vector writes, the case design B is for: it works, but reads pay at the tail.**
  - 200,002 one-vector graphs were frozen, and the fold kept up: 1.01–1.04 graphs per step on average, 56–66 µs of CPU per vector.
  - At most 21–48 graphs waited at any moment; the bound of 64 was never reached and the writer never waited.
  - The writer's own CPU per write drops by a tenth to a fifth: 159–163 µs against 180–197 in the today runs at similar load (248 in S0, under load).
  - Write latency is the same at p50 (0.20–0.23 ms). Throughput is about the same: 3,500–4,100 writes/s, set mostly by the one client.
  - **Reads during the load are slower at the tail.** They search 2.5 graphs instead of 2.1. p99 is 1.07–1.57 ms against 0.75–0.86, and p99.9 is 3.9–9.0 ms against 1.2–1.8 (S0b, S0c). The cause is not split.
  - Recall is identical: the final graph is the same, since both designs merge rounds of exactly 4,096.
- **Batch writes (1M in writes of 1,000): it works.**
  - Each write makes one graph of 1,000.
  - The writer's CPU per vector drops by a tenth to a fifth: 101–121 µs against 129–140.
  - The fold costs 43–75 µs per vector, against 81–92 for MF's.
  - Reads during the load are about the same as today's when no wait happens: p99 2.0–2.2 ms (B1b, B2, B2b) against 2.5–3.0.
  - Load times vary ±20% with the Mac's other load (101–161 s in all arms).
- **But the batch arms exposed a race between the fold and the merge.**
  - With the brief's rule (P keeps growing behind a running merge; the next merge takes it when none runs), a merge can take the P that a fold step is folding into. That step, up to 3.1 s of work, is then thrown away.
  - Meanwhile 17 graphs (17,000 entries) pile up past the 16,384 bound, and the writer waits 2.4–3.3 s.
  - This happened in 3 of the 4 runs with that rule (B1, B2, B2b; B2's first P-freeze build still let a second P grow), and B1b had none.
  - Today's design also discards steps (17–20 per run) and waited 0.42 s in total in B0, in short steps of one graph each.
- **The obvious fix, P freezes at F, removes the race but fails at 1M on the Mac.**
  - Arms B3 and B3b froze P at F whether or not a merge runs: 0 discarded steps and 0 waits.
  - But each merge then takes only ~5,000 vectors. Into a main of 500k–1M a merge that small costs 194 µs of wall time per vector, against 123–160 for the larger rounds.
  - So merges fall behind the load: full graphs queued up to 45. One read searched up to 44–47 graphs, reads' p99 rose to 3.5–4.2 ms, and one graph came 43–47 s after the last write. The server's RSS peak was 1,904–1,956 MiB against 1,606–1,661.
- **The fix not yet built:** the merge takes every full graph waiting, or waits for the fold step in flight. Either keeps rounds large without throwing work away.
- **What the cap should count.**
  - Single writes pile up graphs (48 graphs held only 48 entries), so only a graph bound sees them.
  - Batch writes pile up entries (17 graphs held 17,000), and the entry bound is what held the writer.
  - With P frozen at F, the full graphs waiting for a merge are searched by every read but are not "waiting to be folded", so neither count saw the 45.
  - So the bound should be on what a read pays: the graphs a read searches beyond main. Alongside it, an entry bound on the fold's backlog.

**Batch arms (1M, 1,000 writes of UNWIND 1,000).** B0 is today's design (MF's); B1 is design B as briefed; B2 is the first P-freeze build; B3 is the corrected P freeze. The second column of each pair is the repeat (`spike/wc/out/table.out`).

 | B0: 1M batches, today | B0b: repeat | B1: 1M batches, design B | B1b: repeat | B2: P frozen at F, first build | B2b: repeat | B3: P frozen at F (every full graph waits) | B3b: repeat |
|---|---|---|---|---|---|---|---|---|
| load time, s | 145.5 | 161.2 | 150.9 | 114.3 | 119.4 | 118.9 | 118.0 | 101.5 |
| vectors per second | 6,873 | 6,203 | 6,627 | 8,749 | 8,375 | 8,410 | 8,475 | 9,852 |
| write latency p50 / p99 / p99.9 / max, ms | 129.45 / 444.02 / 975.18 / 1733.3 | 147.61 / 420.14 / 625.04 / 865.6 | 126.83 / 411.74 / 3468.49 / 3567.5 | 111.36 / 171.63 / 231.33 / 277.6 | 109.60 / 213.06 / 2611.94 / 3081.0 | 110.13 / 218.90 / 1140.60 / 3526.0 | 115.74 / 175.72 / 244.30 / 268.8 | 99.28 / 133.90 / 164.69 / 176.1 |
| writer thread CPU per vector, µs | 129.3 | 139.6 | 120.5 | 110.1 | 108.9 | 109.8 | 113.5 | 100.6 |
| server CPU per vector during the load, µs | 571 | 623 | 611 | 553 | 550 | 550 | 511 | 455 |
| graphs frozen | 200 | 200 | 1,002 | 1,002 | 1,002 | 1,002 | 1,002 | 1,002 |
| fold steps | 64 published (17 discarded); 1.00 / 1 graphs per step (mean / max) | 72 published (20 discarded); 1.00 / 1 graphs per step (mean / max) | 823 published (27 discarded); 1.12 / 17 graphs per step (mean / max) | 894 published (36 discarded); 1.00 / 2 graphs per step (mean / max) | 808 published (28 discarded); 1.12 / 17 graphs per step (mean / max) | 840 published (33 discarded); 1.06 / 17 graphs per step (mean / max) | 801 published (0 discarded); 1.00 / 1 graphs per step (mean / max) | 801 published (0 discarded); 1.00 / 1 graphs per step (mean / max) |
| fold CPU | 29.5 s (7.6 wasted); 92 µs per vector folded (319,000) | 29.0 s (9.8 wasted); 81 µs per vector folded (360,000) | 68.8 s (5.1 wasted); 75 µs per vector folded (921,002) | 57.1 s (2.7 wasted); 64 µs per vector folded (893,002) | 56.5 s (4.4 wasted); 63 µs per vector folded (899,002) | 54.5 s (3.7 wasted); 62 µs per vector folded (886,002) | 40.5 s (0.0 wasted); 51 µs per vector folded (800,001) | 34.8 s (0.0 wasted); 43 µs per vector folded (800,001) |
| merges | 110 during the load, 111 in all; 322 s CPU | 104 during the load, 105 in all; 343 s CPU | 78 during the load, 79 in all; 325 s CPU | 106 during the load, 107 in all; 316 s CPU | 99 during the load, 101 in all; 309 s CPU | 112 during the load, 114 in all; 316 s CPU | 156 during the load, 201 in all; 359 s CPU | 159 during the load, 201 in all; 318 s CPU |
| most graphs / entries waiting to be folded | 4 / 0 | 4 / 0 | 17 / 17,000 | 3 / 2,000 | 17 / 17,000 | 17 / 17,000 | 3 / 1,002 | 3 / 2,000 |
| writer waits | 3; 0.42 s; p50 114, max 277 ms | 0 | 3; 7.13 s; p50 3243, max 3272 ms | 0 | 3; 5.54 s; p50 2390, max 2908 ms | 2; 4.26 s; p50 2131, max 3316 ms | 0 | 0 |
| reads during the load, p50 / p99 / p99.9 ms | 0.71 / 2.51 / 10.61 | 0.80 / 2.95 / 9.72 | 0.83 / 3.30 / 10.73 | 0.68 / 2.01 / 5.75 | 0.75 / 2.13 / 6.86 | 0.70 / 2.19 / 5.60 | 0.70 / 4.20 / 6.28 | 0.61 / 3.53 / 4.97 |
| graphs per read during the load | 3.92; per second p50 4.5, p99 10.7, max 10.8; one read max 11 | 3.79; per second p50 4.2, p99 8.2, max 8.9; one read max 9 | 4.23; per second p50 3.7, p99 20.0, max 20.0; one read max 20 | 3.12; per second p50 3.5, p99 3.9, max 3.9; one read max 5 | 4.40; per second p50 4.6, p99 20.6, max 20.9; one read max 21 | 4.11; per second p50 4.5, p99 21.0, max 21.0; one read max 21 | 7.36; per second p50 8.4, p99 44.5, max 45.4; one read max 47 | 6.99; per second p50 8.4, p99 42.0, max 42.7; one read max 44 |
| reads after one graph, ms | 0.38 / 1.25 / 6.51 | 0.33 / 0.54 / 1.06 | 0.32 / 0.75 / 1.54 | 0.35 / 1.21 / 8.65 | 0.33 / 0.53 / 1.44 | 0.65 / 2.53 / 10.74 | 0.33 / 0.43 / 0.88 | 0.33 / 0.71 / 5.04 |
| last write → one graph, s | 8.5 | 4.5 | 5.0 | 9.1 | 7.2 | 13.8 | 47.4 | 43.4 |
| recall@10 ef 10 / 40 / 100 | .8205 / .9701 / .9947 | .8212 / .9705 / .9940 | .8243 / .9695 / .9946 | .8252 / .9698 / .9948 | .8251 / .9698 / .9947 | .8257 / .9718 / .9944 | .8237 / .9684 / .9939 | .8237 / .9684 / .9939 |
| server RSS peak (sampled), MiB | 1,661 | 1,622 | 1,631 | 1,606 | 1,605 | 1,610 | 1,956 | 1,904 |
| Mac load average (1 min) | 16.0-37.3 | 20.4-62.3 | 9.2-44.3 | 10.7-36.6 | 13.3-35.0 | 9.0-37.1 | 4.0-9.6 | 5.5-19.7 |

**Single arms (200k CREATE, one per write).** S0 is today's design; S1 is design B. Repeats are b and c.

 | S0: 200k single, today | S0b: repeat | S1: 200k single, design B | S1b: repeat | S1c: repeat | S0c: repeat |
|---|---|---|---|---|---|---|
| load time, s | 78.5 | 56.9 | 54.4 | 56.7 | 56.2 | 49.2 |
| vectors per second | 2,548 | 3,515 | 3,676 | 3,527 | 3,559 | 4,065 |
| write latency p50 / p99 / p99.9 / max, ms | 0.29 / 1.34 / 7.20 / 65.0 | 0.23 / 0.70 / 1.59 / 20.7 | 0.22 / 0.77 / 2.91 / 82.4 | 0.23 / 0.79 / 2.79 / 46.2 | 0.20 / 1.27 / 5.80 / 54.2 | 0.22 / 0.58 / 1.12 / 65.3 |
| writer thread CPU per vector, µs | 248.1 | 197.2 | 159.8 | 163.1 | 158.6 | 179.8 |
| server CPU per vector during the load, µs | 754 | 636 | 675 | 690 | 626 | 570 |
| graphs frozen | 49 | 49 | 200,002 | 200,002 | 200,002 | 49 |
| fold steps | – | – | 197,376 published (0 discarded); 1.01 / 40 graphs per step (mean / max) | 198,768 published (0 discarded); 1.01 / 19 graphs per step (mean / max) | 191,768 published (0 discarded); 1.04 / 22 graphs per step (mean / max) | – |
| fold CPU | – | – | 12.2 s (0.0 wasted); 61 µs per vector folded (199,952) | 13.2 s (0.0 wasted); 66 µs per vector folded (199,952) | 11.3 s (0.0 wasted); 56 µs per vector folded (199,952) | – |
| merges | 49 during the load, 49 in all; 46 s CPU | 49 during the load, 49 in all; 44 s CPU | 49 during the load, 50 in all; 46 s CPU | 49 during the load, 50 in all; 45 s CPU | 49 during the load, 50 in all; 40 s CPU | 49 during the load, 49 in all; 38 s CPU |
| most graphs / entries waiting to be folded | 0 / 0 | 0 / 0 | 48 / 48 | 21 / 21 | 36 / 36 | 0 / 0 |
| writer waits | 0 | 0 | 0 | 0 | 0 | 0 |
| reads during the load, p50 / p99 / p99.9 ms | 0.39 / 1.66 / 8.00 | 0.32 / 0.86 / 1.79 | 0.36 / 1.07 / 3.86 | 0.38 / 1.08 / 4.24 | 0.34 / 1.57 / 8.96 | 0.29 / 0.75 / 1.22 |
| graphs per read during the load | 2.09; per second p50 2.2, p99 2.7, max 2.7; one read max 3 | 2.06; per second p50 2.2, p99 2.5, max 2.6; one read max 3 | 2.47; per second p50 2.7, p99 3.0, max 3.0; one read max 49 | 2.46; per second p50 2.6, p99 2.9, max 2.9; one read max 22 | 2.52; per second p50 2.6, p99 4.3, max 4.4; one read max 37 | 2.07; per second p50 2.2, p99 2.3, max 2.3; one read max 3 |
| reads after one graph, ms | 0.29 / 0.66 / 1.18 | 0.28 / 0.65 / 1.02 | 0.30 / 0.80 / 8.63 | 0.29 / 0.74 / 1.14 | 0.46 / 0.82 / 5.71 | 0.30 / 0.47 / 2.35 |
| last write → one graph, s | 0.4 | 0.6 | 0.6 | 0.6 | 0.6 | 0.4 |
| recall@10 ef 10 / 40 / 100 | .8798 / .9881 / .9986 | .8798 / .9881 / .9986 | .8798 / .9881 / .9986 | .8798 / .9881 / .9986 | .8814 / .9879 / .9985 | .8798 / .9881 / .9986 |
| server RSS peak (sampled), MiB | 336 | 334 | 418 | 407 | 430 | 337 |
| Mac load average (1 min) | 6.6-19.5 | 7.1-10.4 | 4.5-7.1 | 11.2-26.6 | 12.1-35.4 | 10.9-30.3 |

## What the findings rest on

**1. Single-vector writes (S0/S0b/S0c today, S1/S1b/S1c design B; 200k CREATE, one per write).**
- **Throughput is about 3,500–4,100 writes/s in both designs, set mostly by the one client's round trip.** S0's 78.5 s ran while the Mac's load average reached 19.5; S0b took 56.9 s and S0c 49.2 s, against design B's 54.4–56.7 s.
- **The fold kept up.**
  - Steps took 1.01–1.04 graphs on average, and at most 19–40 in one step.
  - CPU: 56–66 µs per vector folded, about 0.23 of a core at 3,500/s.
  - No step was discarded: P is taken by a merge only at exactly 4,096, and merges of 4,096 into a main of up to 200k take under a second.
- **The cost of publishing a P per write.** 197–199k fold publishes held the GIL for 0.96 s in total in S1 (about 5 µs each, max 760 µs). Today's design already publishes a version per write, since W is in it.
- **Reads.**
  - 2.5 graphs per read against 2.1.
  - A read searched up to 22–49 graphs at the worst moment of a run. The per-second average never passed 4.4, so these moments are short.
  - p99 and p99.9 are worse than today's in all three runs; see the answer above.

**2. Batch writes (B0/B0b today, B1/B1b design B; 1M, 1,000 writes of UNWIND 1,000).**
- **The writer does less:** its W holds at most 1,000 vectors instead of up to 4,096, so each insert searches a smaller graph.
- **The merges take P alone (28–38k at most), not everything behind them:** 78–107 merges against 104–111. Total merge CPU is the same, at 316–325 s against 322–343.
- **Reads during the load** are about the same: p99 2.0–3.3 ms against 2.5–3.0, and p99.9 5.6–10.7 against 9.7–10.6. B1's p99 of 3.30 comes from its wait windows, where reads searched 20 graphs.

**3. The race (B1, B2, B2b).** Taking B1's first wait as the example (`spike/wc/out/B1.folds.jsonl`, `B1.merges.jsonl`):
- At 57.2 s into the run, a fold step began folding 9 graphs into P (18,000), behind the merge then running.
- At 57.7 s that merge ended, and the next merge took P (18,000).
- The step ended at 60.3 s and was discarded (its base was gone).
- Meanwhile 17 graphs of 1,000 waited, so the writer was held 3.24 s, until the next step folded all 17 in 2.58 s.
- The second and third waits follow the same pattern.
- Today's design also discards steps (17–20 per run, MF's fold) and waited 3 times, 0.42 s in total, in B0. Its steps fold one graph at a time, so each step lost is short.
- B2 and B2b ran the first P-freeze build. It checked only the first graph behind the merge, so a second full P kept growing and was raced in the same way. That build's rule is planted bug 5, which the Rust test now fails on.

**4. P frozen at F (B3, B3b).**
- 0 discarded steps and 0 waits. P never exceeded 5,000.
- B3 ran 201 merges of 5,000. At main ≥ 500k each took 0.97 s at the median, 194 µs wall and 420 µs CPU per vector; B1's rounds cost 123 µs wall and 348 µs CPU.
- Graphs per read climbed from 3 at 40 s into the load to 43 at its end (main ~350k → 1M), then fell back to 1 over the 47 s after it (B3; B3b the same shape, to 42).
- The cap never engaged, because the queued graphs were full ones waiting for a merge, not graphs waiting to be folded.

## What it does not establish
- **The Mac was loaded by other work.** The 1-minute load average reached 20–62 during the batch arms (other sessions' compiles; `spike/wc/out/load.log`), so batch latencies and load times vary by ±20% between repeats.
  - Two runs per arm; three for the single arms.
  - S1b overlapped this spike's own test compile.
- **No ARM run.** MF's ARM fold cost about 300 µs per vector at P 40–80k. In design B, P stays under ~40k (B1) or ~5k (B3); on the Mac that cost 61–75 µs. Not measured on ARM.
- **The fix in finding 4** (the merge takes every full graph waiting, or waits for the step in flight) is not built or measured.
- **One writer client.**
  - Two writers, deletes, updates and label removals were exercised only in the Rust test, not under load.
  - Replicated writes and bulk insert do not pass the write-loop wait (as in MF).
- **"One graph" for design B needs `VFOLDLOG DRAIN`,** because there is no idle rule for a P under F. The settle times for design B are with DRAIN.
- **Why design B's single-write reads have a heavier p99.9** is not split. A guess: the extra P (0.4 graphs per read) and the per-write fold publishes.
- **Not rerun:** the module's other vector tests and clippy. MF's fold test passed before the P-freeze change, which touches only design B's paths; the new test passes on the final code.

## Commits
- `5249f3a71`: design B behind `FALKORDB_VECTOR_W_PER_COMMIT=1`, the many-graph fold, the merge-takes-P rule, the cap counts, `VFOLDLOG DRAIN`, the Rust test, and the driver, prep and table.
- This report's commit:
  - `FALKORDB_VECTOR_WC_PFREEZE` (fixed rule) and planted bug 5, plus the test's P-freeze step;
  - the repeat and B2/B3 arms in the driver;
  - `spike/wc/out/` (rows, samples, reader and write latencies, fold and merge logs, the load log, `table.out`) and the test logs.

Local only, nothing pushed.

## What was built (`5249f3a71`, plus the P-freeze switch in this report's commit; all behind switches, defaults unchanged)
- **`FALKORDB_VECTOR_W_PER_COMMIT=1`** (needs `FALKORDB_VECTOR_FOLD=1`), in `VectorSet::apply_per_commit`:
  - each changed node is removed, then inserted if it is added, as one unit, so W never freezes between a new id's tombstone and its record;
  - W freezes whenever it reaches F (4,096) entries, and once more at the end of the write if it holds any;
  - so a published version's W is always empty, and readers never search it.
- **The fold** (`fold_many`) takes the base and every graph behind it in one step, and publishes P once.
  - When the base is a P, P starts as a copy of it.
  - When the base is a lone graph, P starts as a copy of the largest input. The graphs older than that one are folded in under it: an id the start graph holds, as a record or a tombstone, keeps the start graph's state.
  - The graphs after it go in oldest first, so the newest state of each id wins.
- **The merge** starts when none runs and the first graph has F entries. It takes that graph alone.
  - The fold's base skips the first graph when it is ready for the next merge.
  - A fold step that would publish into the graph the next merge is about to take is discarded.
- **The cap.** Writes wait in the write loop (MF's `wait_vector_cap`) while more than 64 graphs or more than 16,384 entries (live + dead) wait to be folded.
  - Both counts are in every wait row of `VFOLDLOG`.
  - Both are kept as gauges and maxima in `VSTATS` (`fc_unfolded`, `fc_unfolded_vecs`, `fc_unfolded_max`, `fc_unfolded_vecs_max`), along with the most graphs one read searched (`fc_q_graphs_max`) and the graphs per fold step (`fc_inputs`).
- **`VFOLDLOG DRAIN`**: merges take the first graph whatever its size. Design B has no idle rule yet, so a P under F would otherwise stay; the driver sends this at the end of a design-B ingest.
- **Added after arm B1, `FALKORDB_VECTOR_WC_PFREEZE=1`:** every graph behind the running merge that has F entries waits for a merge as it is, and the fold's base is the first graph under F.
  - The first build checked only the first graph behind the merge (arms B2, B2b). Arms B3 and B3b ran the corrected rule.
  - See findings 3 and 4.
- **Rust test** `per_commit_freezes_folds_many_and_caps` (ignored by default; run by name). It checks:
  - a write of 7,000 makes two graphs, 4,096 and 2,904, and W is empty after it;
  - the next merge takes the 4,096 graph alone, and nothing is folded yet;
  - a write of one makes one graph of one;
  - single-entry writes of every kind (inserts, deletes of main's ids, label removals in the 7,000, updates, reissues): each makes at least one graph, W stays empty, and the cap holds exactly when more than 64 graphs wait;
  - one fold step takes all 65; P holds each id's newest state; KNN (k = all) is the live set before and after;
  - a writer's fork rebases over the fold and keeps its own graph;
  - the merge publishes over the fold, and P stays first;
  - P starts from the largest graph (a write of 600 with label removals and updates of older lone graphs' ids), and its state per id is right;
  - P grows to F with no merge running, then the merge takes P alone and the fold leaves it;
  - the vector bound at 1,000: a waiting writer is held at least 100 ms, until a fold publishes;
  - PFREEZE: with three full graphs behind a running merge, the fold's base is the first graph under F, and its step still publishes after the next merge takes the next full graph.
  - **Results:**
    - It passes (`spike/wc/logs/rust.wc_test.defaults.txt`).
    - Planted bug 4 (older graphs override the start graph) fails it on the 3 label-removed ids (`rust.wc_test.planted_bug4.txt`; run before step 8 was added).
    - Planted bug 5 (B2's first P-freeze build) fails it: the base is not the first graph under F (`rust.wc_test.planted_bug5.txt`).
    - MF's `fold_with_deletes_rewrites_and_the_cap` still passes with the new signatures (`rust.mf_test.defaults.txt`).
- **The driver** (`spike/wc/wc.py`) is FW's, with FW's arm C settings (MF's: F 4,096, merge K 1, 4 merge threads, 2 builder threads, fold on, cap 4 for today's design).
  - One reader runs KNN k 40 throughout, as in FW.
  - The batch load is MF's 1,000 writes of UNWIND 1,000 (1M SIFT).
  - The single load is 200,000 `CREATE (:V {e: vecf32([...])})`, SIFT rows 0–199,999, one per write. Its truth comes from `spike/wc/prep.py`.
