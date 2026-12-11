# PL4 (#4030): a continuous fold into an open P, sealed for the merger; and what merge threads cost reads (Mac)

**Part 1 question.** If folds run continuously into an open P, and the merger takes only sealed Ps, do batch reads match design B while keeping the pipeline's order and having no race? In PL3, batch reads during the load had p99 1.32-1.38 ms at 5.8 graphs per read, against design B's 1.14 ms at 3.1. The extra graphs came from the fold-above-4 trigger.

**Part 2 question.** How much do merge threads cost reads? Compare 2 merge threads with 4: read latency, merge wall time, backlog and writer waits.

## The picture: the open P and its seal

```
one ordered list (oldest left); a reader searches main plus every graph listed

 main | [P1 sealed] [P2 sealed] | P open | F F           a write freezes its graph(s) at commit: F
                                  ^^^^^^^^^^^^^^           one fold step takes the open P and every F
                                                           waiting at its start, and publishes the new P
 main | [P1 sealed] [P2 sealed] | P open                   in their place, once per step

 the open P reaches max(2% of main, 4,096) entries,        sealed: a filled slot, never changed again;
 or 50k, or 1 s passes with no commit  ──────────────►     the next step opens a new P

 the merger: takes the sealed head alone (P1), merges it, publishes; then P2.
 It never takes the open P, and never takes past an unsealed head.
```

## Bottom line

**Part 1: close to design B, but not matched at p99.**
- **Reads during the load:**
  - mode 4: p99 1.10-1.15 ms at 3.4-3.6 graphs per read (two runs);
  - design B, interleaved with it: 0.99-1.07 ms at 3.1;
  - p99.9 overlaps: 1.97-2.30 against 2.10-2.87.
- **Against PL3:** PL3 was at 1.32-1.38 ms with 5.8 graphs. The continuous fold removes most of that gap: 2.3 fewer graphs per read and 0.2 ms off p99. About 0.1 ms is left.
- **What is left: a sealed P waiting for the merger.**
  - The open P seals at the minimum, max(2% of main, 4,096), whether or not the merger is free.
  - When the merger is busy, the sealed P waits in its slot while a new open P grows behind it: 0.49-0.65 graphs per read on average.
  - Design B's P instead keeps growing until the merger is free, so its merges grow with the backlog (up to 34,000 vectors against mode 4's 19,000).
- **It shows most at the end of the load:**
  - at the last write, mode 4 had a merge in flight and 2-3 sealed Ps of 18,000-19,000 vectors behind it, plus the last open P; they were merged one at a time. Design B had a merge in flight and its one P;
  - so mode 4 took 7.2-9.0 s from the last write to one graph, against 3.7-3.9 s for design B;
  - reads in the 30 s after the last write had p99 0.96-1.06 ms, against 0.73-0.79.
- **What mode 4 does better:**
  - no fold step is discarded (design B discarded 29-30 per run: WC's race);
  - folds cost 50 µs per vector against 54-55.
- **The same in both:**
  - every merge took one graph and published;
  - main ended with exactly 1,000,000 vectors;
  - no writer waits;
  - load time 100-105 s;
  - recall@10 within 0.008 at ef 10 and 0.003 at ef 40 and 100;
  - RSS 1.7 GiB.
- **A possible next step, not built:** seal when the merger is free and the P is at least the minimum, waiting for the step in flight, instead of at the minimum. That keeps mode 4's order and no-discard property, and lets the P grow while the merger is busy, as design B's does.

**Part 2: 2 merge threads cannot keep up with this load on the Mac; 4 can.**
- **With 4 threads,** merges ran 91-92% of the load in both designs, and the backlog stayed under 80,000 vectors.
- **With 2 threads,** merges ran 97-98% of the load and the backlog grew until something stopped it:
  - **Mode 4** stopped it at its cap (vectors not in main above max(10% of main, 65,536)):
    - the writer waited 65 times, 35.7 s in all; load time 136 s instead of 100;
    - write p99 1.04 s;
    - reads p99 1.57 ms at 6.6 graphs per read, because sealed Ps queued (4.4 graphs on average);
    - 13.9 s from the last write to one graph.
  - **Design B's** cap (WC's fold cap, `FOLD_CAP` 4) did not bound it:
    - 12 writer waits, 3.0 s; load time 102 s;
    - the backlog reached 353,000 vectors, and one merge took 190,000 vectors and 26 s;
    - reads p99 1.79 ms; graphs per read mean 4.8, p99 20;
    - 28.4 s from the last write to one graph.
- **Why 2 threads fall behind** (computed from the table):
  - the merger with 2 threads used 1.9 cores (252 s of CPU in 98% of 136 s), at 252 µs per vector: about 7,500 vectors per second;
  - the writer adds about 10,000 per second (1,000,000 in 100 s);
  - with 4 threads it used 3.1 cores at 282 µs per vector: about 11,000 per second.
- **CPU per merged vector is lower with 2 threads** (252 against 282 µs in mode 4, 236 against 279 in design B). Each merge's wall time is longer (p50 0.87 s against 0.60 in mode 4).
- **Reads during a merge** were slower with 2 threads (p99 1.58 against 1.17 in mode 4, 1.81 against 1.00 in design B), with more graphs searched (mean 6.6 against 3.6 in mode 4). With no merge running, p99 was 0.42-0.58 ms in all four arms. Which of the two (more graphs, or the merge's threads) costs the reads was not separated.

**Single writes (200k, one vector per CREATE, 4 merge threads): the same in both designs.**
- Reads during the load 0.29 / 0.72-0.73 / 0.85 ms at 2.4 graphs per read; 49-50 merges of 4,096 vectors; no writer waits; load 39-40 s.
- Mode 4 took 1.4 s from the last write to one graph, against 0.6 s: mode 4 waits for its 1 s quiet seal, and design B ends with DRAIN.
- PL3's single-write arm (PS, its rule) was at 0.30 / 0.76 / 1.27 ms with 4.34 graphs.

## Part 1: mode 4 against design B (1M SIFT, UNWIND 1,000, 4 merge threads)

The runs were interleaved: M1, B1, M1b, B1b (15:09-15:19 IST, build `be19aa487`). The Mac's 1-minute load average stayed at or under 13.5 in every arm. Both design-B runs discarded fold steps (30 and 29: WC's race), but neither stalled the writer: no writer waits, write max 0.40 s. So nothing was rerun.

| | M1: mode 4 | M1b: mode 4, repeat | B1: design B | B1b: design B, repeat | PL3 cross-check (P1, P1b: PL3's rule; B1b: its design B; 07:28-07:37 IST, build 35de90501) |
|---|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.56 / 1.15 / 2.30 | 0.54 / 1.10 / 1.97 | 0.52 / 0.99 / 2.10 | 0.52 / 1.07 / 2.87 | P1 0.63 / 1.38 / 4.47; P1b 0.61 / 1.32 / 2.47; B1b 0.54 / 1.14 / 3.57 |
| reads in the 30 s after the last write, ms | 0.33 / 1.06 / 2.30 | 0.33 / 0.96 / 1.10 | 0.33 / 0.79 / 0.86 | 0.34 / 0.73 / 0.85 | P1 0.34 / 0.88 / 1.29; P1b 0.33 / 0.76 / 1.04; B1b – |
| graphs per read during the load: mean; median, p99, max | 3.56; median 4, p99 6, max 7 | 3.43; median 3, p99 6, max 7 | 3.10; median 3, p99 4, max 4 | 3.09; median 3, p99 4, max 4 | 5.80, 5.75; max 10 (P1, P1b); B1b 3.09, max 5 |
| graphs per read, time-averaged split (mode 4) | main 1 + merge input 0.91 + sealed waiting 0.65 + open P 0.93 + fold inputs behind it 0.44 + waiting 0.00 = 3.93 | main 1 + merge input 0.90 + sealed waiting 0.49 + open P 0.93 + fold inputs behind it 0.44 + waiting 0.00 = 3.77 | – | – | P1: main 1 + merge input 0.90 + folds in flight 2.42 + waiting 1.48 |
| reads during a merge / none running, p50 / p99 / p99.9 ms (reads) | 0.63 / 1.17 / 2.52 (140,008) / 0.30 / 0.42 / 0.91 (26,506) | 0.62 / 1.12 / 2.17 (144,755) / 0.31 / 0.46 / 0.77 (29,518) | 0.62 / 1.00 / 2.36 (148,633) / 0.31 / 0.45 / 0.74 (28,795) | 0.62 / 1.10 / 3.19 (150,081) / 0.31 / 0.43 / 0.73 (29,625) | p99 only: P1 1.43 / 0.74; P1b 1.35 / 0.65; B1b 1.18 / 0.50 |
| share of the load with a merge running | 92% | 91% | 92% | 91% | 90%, 89%; B1b 92% |
| merges | 119; vectors p50 6,000 (5,000-19,000); graphs per merge max 1 | 119; vectors p50 6,000 (3,000-19,000); graphs per merge max 1 | 115; vectors p50 5,000 (4,001-34,000); graphs per merge max 1 | 117; vectors p50 5,000 (5,000-32,000); graphs per merge max 1 | 96, 98 (one graph each, p50 5,000); B1b 111 |
| merge CPU | 282 µs per vector; 282 s; fixed part 7% | 279 µs per vector; 279 s; fixed part 7% | 279 µs per vector; 279 s; fixed part 6% | 281 µs per vector; 281 s; fixed part 6% | 278 s, 277 s; B1b 285 s |
| merge wall time | p50 0.60 s, max 3.00 s | p50 0.65 s, max 2.42 s | p50 0.51 s, max 3.52 s | p50 0.52 s, max 3.72 s | – |
| fold steps | 881 steps, 8.8/s during the load; graphs per step mean 2.00, max 2; 44.2 s CPU, 50 µs per vector (881,000); wall p50 47 ms | 881 steps, 8.6/s during the load; graphs per step mean 2.00, max 2; 45.3 s CPU, 51 µs per vector (881,000); wall p50 48 ms | 884 steps (8.6/s); graphs per step 1.00; 49.2 s CPU, 54 µs per vector; discarded 30 | 882 steps (8.4/s); graphs per step 1.00; 49.9 s CPU, 55 µs per vector; discarded 29 | P1, P1b: 229, 230 folds of 4.9 graphs, 55 µs per vector; B1b 890 steps of 1.00 |
| fold CPU µs per vector by P's size | P 0-5k: 42 (357); P 5-20k: 56 (524) | P 0-5k: 42 (356); P 5-20k: 58 (525) | – | – | – |
| seals | 118 at the minimum, 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | 118 at the minimum, 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | – | – | – (no seals in PL3) |
| writer waits | 0 | 0 | 0 | 0 | 0, 0; B1b 0 |
| load time, s | 100.0 | 102.0 | 102.6 | 104.8 | 101.9, 100.9; B1b 104.8 |
| write latency p50 / p99 / p99.9 / max, ms | 98.0 / 131.8 / 149.1 / 196.7 | 100.9 / 131.6 / 142.0 / 143.1 | 102.0 / 135.9 / 192.0 / 194.5 | 103.1 / 143.7 / 337.7 / 402.1 | P1b 99.5 / 133.7 / 142.0 / 147.8; B1b 102.8 / 147.7 / 220.0 / 846.2 |
| writer CPU per vector, µs | 99.0 | 101.4 | 101.8 | 103.5 | – |
| most not yet in main | 71,000 records in frozen graphs (sampled); 79,000 entries not in main (at publishes) | 73,000 records in frozen graphs (sampled); 77,000 entries not in main (at publishes) | 62,000 records in frozen graphs (sampled) | 58,000 records in frozen graphs (sampled) | – |
| last write → one graph, s | 9.0 | 7.2 | 3.9 | 3.7 | 5.5, 4.8; B1b 4.3 |
| recall@10 ef 10 / 40 / 100 | .8231 / .9729 / .9944 | .8188 / .9724 / .9944 | .8217 / .9701 / .9940 | .8263 / .9705 / .9943 | P1 .8236 / .9710 / .9946; B1b .8307 / .9704 / .9941 |
| RSS peak, MiB | 1,698 | 1,762 | 1,730 | 1,703 | 1,660, 1,640; B1b 1,643 |
| Mac load average (1 min) | 2.4-13.5 | 4.7-8.2 | 4.9-8.6 | 5.0-6.9 | 2.1-5.8; B1b 4.7-8.8 |

**Notes on the table:**
- **"Graphs per read"** counts the graphs a query searched. The split is time-averaged, from the list's composition at each publish, and it counts empty graphs that a query skips, so it reads higher than the query count (3.93 against 3.56 in M1).
- **The split's parts (mode 4):**
  - merge input: the graph the merger is merging;
  - sealed waiting: sealed Ps behind it, not yet taken;
  - open P;
  - fold inputs: the Fs a fold step is folding into the open P;
  - waiting: Fs not yet claimed.
- **At the last write** (from `merges.jsonl`, merge start and end against the last write's end, and `waiting_after`): M1 and M2 had a merge in flight and 3 sealed Ps of 17,000-19,000 behind it, then the last open P; M1b had 2. B1 and B1b had a merge in flight (34,000 and 32,000 vectors) and one P behind it.
- **Design B's end** follows WC's driver: DRAIN, then two writes with no net change. Mode 4's end has no DRAIN: the 1 s quiet rule seals the last open P. DRAIN took less than 0.1 s, so it does not explain the difference in time to one graph.
- **Folds:** a mode-4 step always took 2 graphs (the open P and the one F waiting), because one batch commit arrives about every 100 ms and a step takes about 47 ms. Design B's steps take 1 graph each, into its P.
- **Merge round cap:** 2% of main in mode 4, as in PL2 and PL3; design B runs WC's exact settings, without it.

## Part 2: 2 against 4 merge threads

The 2-thread runs ran after the 4-thread runs: M2 at 15:19, B2 at 15:22 IST, same build. The 4-thread columns are M1 and B1 from part 1.

| | M1: mode 4, 4 threads | M2: mode 4, 2 threads | B1: design B, 4 threads | B2: design B, 2 threads |
|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.56 / 1.15 / 2.30 | 0.73 / 1.57 / 2.28 | 0.52 / 0.99 / 2.10 | 0.72 / 1.79 / 2.35 |
| reads in the 30 s after the last write, ms | 0.33 / 1.06 / 2.30 | 0.35 / 0.73 / 0.89 | 0.33 / 0.79 / 0.86 | 0.51 / 0.90 / 1.14 |
| graphs per read during the load: mean; median, p99, max | 3.56; median 4, p99 6, max 7 | 6.56; median 7, p99 13, max 14 | 3.10; median 3, p99 4, max 4 | 4.77; median 4, p99 20, max 20 |
| graphs per read, time-averaged split (mode 4) | main 1 + merge input 0.91 + sealed waiting 0.65 + open P 0.93 + fold inputs behind it 0.44 + waiting 0.00 = 3.93 | main 1 + merge input 0.97 + sealed waiting 4.37 + open P 0.89 + fold inputs behind it 0.32 + waiting 0.00 = 7.55 | – | – |
| reads during a merge / none running, p50 / p99 / p99.9 ms (reads) | 0.63 / 1.17 / 2.52 (140,008) / 0.30 / 0.42 / 0.91 (26,506) | 0.74 / 1.58 / 2.32 (166,598) / 0.27 / 0.58 / 0.73 (11,137) | 0.62 / 1.00 / 2.36 (148,633) / 0.31 / 0.45 / 0.74 (28,795) | 0.76 / 1.81 / 2.41 (129,736) / 0.27 / 0.43 / 0.75 (12,353) |
| share of the load with a merge running | 92% | 98% | 92% | 97% |
| merges | 119; vectors p50 6,000 (5,000-19,000); graphs per merge max 1 | 126; vectors p50 6,000 (1,000-19,000); graphs per merge max 1 | 115; vectors p50 5,000 (4,001-34,000); graphs per merge max 1 | 46; vectors p50 5,000 (5,000-190,000); graphs per merge max 1 |
| merge CPU | 282 µs per vector; 282 s; fixed part 7% | 252 µs per vector; 252 s; fixed part 8% | 279 µs per vector; 279 s; fixed part 6% | 236 µs per vector; 236 s; fixed part 2% |
| merge wall time | p50 0.60 s, max 3.00 s | p50 0.87 s, max 3.19 s | p50 0.51 s, max 3.52 s | p50 0.48 s, max 25.98 s |
| fold steps | 881 steps, 8.8/s during the load; graphs per step mean 2.00, max 2; 44.2 s CPU, 50 µs per vector (881,000); wall p50 47 ms | 874 steps, 6.4/s during the load; graphs per step mean 2.00, max 2; 43.7 s CPU, 50 µs per vector (874,000); wall p50 49 ms | 884 steps (8.6/s); graphs per step 1.00; 49.2 s CPU, 54 µs per vector; discarded 30 | 735 steps (7.2/s); graphs per step 1.31; 81.5 s CPU, 84 µs per vector; discarded 12 |
| fold CPU µs per vector by P's size | P 0-5k: 42 (357); P 5-20k: 56 (524) | P 0-5k: 41 (375); P 5-20k: 57 (499) | – | – |
| seals | 118 at the minimum, 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | 123 at the minimum, 0 at P_MAX, 3 quiet, 0 lone; discarded folds 0 | – | – |
| writer waits | 0 | 65; 35.66 s; max 1142 ms; by reason vectors 65 (35.66 s) | 0 | 12; 3.02 s; max 907 ms; by reason fold cap 12 (3.02 s) |
| load time, s | 100.0 | 136.0 | 102.6 | 102.1 |
| write latency p50 / p99 / p99.9 / max, ms | 98.0 / 131.8 / 149.1 / 196.7 | 94.5 / 1037.2 / 1259.3 / 1309.0 | 102.0 / 135.9 / 192.0 / 194.5 | 96.2 / 286.6 / 543.4 / 1066.4 |
| writer CPU per vector, µs | 99.0 | 99.6 | 101.8 | 98.5 |
| most not yet in main | 71,000 records in frozen graphs (sampled); 79,000 entries not in main (at publishes) | 91,000 records in frozen graphs (sampled); 91,000 entries not in main (at publishes) | 62,000 records in frozen graphs (sampled) | 353,002 records in frozen graphs (sampled) |
| last write → one graph, s | 9.0 | 13.9 | 3.9 | 28.4 |
| recall@10 ef 10 / 40 / 100 | .8231 / .9729 / .9944 | .8270 / .9706 / .9940 | .8217 / .9701 / .9940 | .8302 / .9739 / .9947 |
| RSS peak, MiB | 1,698 | 1,663 | 1,730 | 1,867 |
| Mac load average (1 min) | 2.4-13.5 | 3.6-5.7 | 4.9-8.6 | 3.7-7.1 |

**Notes on the table:**
- **Mode 4's writer waits** are all for the vector cap. Design B's are all for WC's fold cap.
- **Design B with 2 threads, graphs per read:** a read's p99 and max were 20. Why it went that high was not examined.
- **Reads in the 30 s after the last write** cover different states: M2 reached one graph after 13.9 s, B2 after 28.4 s, and M1 after 9.0 s.

## Single writes (200k CREATE of one vector, 4 merge threads)

MS ran at 15:25 and BS at 15:26 IST, same build.

| | MS: mode 4 | BS: design B |
|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.29 / 0.72 / 0.85 | 0.29 / 0.73 / 0.85 |
| reads in the 30 s after the last write, ms | 0.27 / 0.35 / 0.63 | 0.25 / 0.33 / 0.58 |
| graphs per read during the load: mean; median, p99, max | 2.37; median 2, p99 4, max 5 | 2.36; median 2, p99 4, max 7 |
| graphs per read, time-averaged split (mode 4) | main 1 + merge input 0.30 + sealed waiting 0.00 + open P 0.97 + fold inputs behind it 0.31 + waiting 0.00 = 2.58 | – |
| reads during a merge / none running, p50 / p99 / p99.9 ms (reads) | 0.40 / 0.80 / 1.16 (27,694) / 0.28 / 0.40 / 0.64 (96,438) | 0.40 / 0.80 / 1.23 (26,012) / 0.28 / 0.40 / 0.68 (95,856) |
| share of the load with a merge running | 31% | 30% |
| merges | 49; vectors p50 4,096 (3,392-4,096); graphs per merge max 1 | 50; vectors p50 4,096 (1-4,096); graphs per merge max 1 |
| merge CPU | 177 µs per vector; 35 s; fixed part 6% | 177 µs per vector; 35 s; fixed part 6% |
| merge wall time | p50 0.26 s, max 0.42 s | p50 0.27 s, max 0.40 s |
| fold steps | 199,949 steps, 4993.0/s during the load; graphs per step mean 2.00, max 3; 9.3 s CPU, 47 µs per vector (199,951); wall p50 0 ms | 199,931 steps (5072.8/s); graphs per step 1.00; 9.2 s CPU, 46 µs per vector; discarded 0 |
| fold CPU µs per vector by P's size | P 0-5k: 47 (199,949) | – |
| seals | 48 at the minimum, 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | – |
| writer waits | 0 | 0 |
| load time, s | 40.0 | 39.4 |
| write latency p50 / p99 / p99.9 / max, ms | 0.2 / 0.5 / 0.6 / 18.0 | 0.2 / 0.5 / 0.6 / 9.0 |
| writer CPU per vector, µs | 136.8 | 134.2 |
| most not yet in main | 5,131 records in frozen graphs (sampled); 5,581 entries not in main (at publishes) | 4,822 records in frozen graphs (sampled) |
| last write → one graph, s | 1.4 | 0.6 |
| recall@10 ef 10 / 40 / 100 | .8782 / .9873 / .9986 | .8798 / .9881 / .9986 |
| RSS peak, MiB | 448 | 432 |
| Mac load average (1 min) | 3.5-4.9 | 3.1-3.9 |

**Notes on the table:**
- **Folds:** one mode-4 step per write (199,949 steps), each taking the open P and the new F (mean 2.00 graphs, max 3). Design B folds each F into its P (1.00).
- **RSS peak** (the server's): mode 4 was 16 MiB higher (448 against 432 MiB). One run each; not examined.

## The order test

**The Rust test** is `pipeline4_continuous_fold_and_seal` (#[ignore], run by name; logs in `spike/pl4/logs/`). Main holds 3,000 SIFT vectors; the minimum is 200, P_MAX 300, the cap 1,500.
- **Part 1: the open P grows, and is sealed at the minimum.**
  - Writes of 60 vectors each delete, rewrite and re-insert ids from main and from earlier writes.
  - One fold step runs at a time, and a write lands while each step runs.
  - The open P grows across 2 steps and is sealed between 200 and 300 entries.
  - The merger never takes the open P: `pl_merge_run` and `wants_merge` see only sealed graphs.
- **Part 2: deletes and rewrites across a seal.**
  - The sealed P's records are deleted and rewritten while it waits for the merger, and again while it is being merged (`begin_merge` to `finish_merge`).
  - Then the quiet rule seals the open P, and everything is merged.
- **Part 3: the seal at P_MAX.** With the minimum raised to 10,000, the open P is sealed at P_MAX, at no more than 300 entries.
- **Part 4: the quiet seal of a lone P.**
  - A small P is sealed by the quiet rule.
  - Two writes behind it are folded without it: a sealed P never changes again.
  - The merger takes them in order, down to an empty list.
- **Checked at every version:**
  - the newest holder of each id (by position) is live exactly when the id is;
  - KNN with k equal to everything returns the live set, each entity once;
  - the merge run holds only sealed graphs.
- **Results:**
  - It passes.
  - **Bug 15** (the merger takes the head even when it is the open P): "write 1: the merger never takes the open P (bug 15)".
  - **Bug 16** (a fold step starts at the first unclaimed graph, sealed or not): "a sealed P never changes again: a fold step took a sealed slot (bug 16)".
  - **Bug 17** (a fold drops a tombstone whose record is not in the P): "step 1: 1 ids in the wrong state by position (bug 17): [0]".
  - PL's `pipeline_order_with_out_of_order_folds`, PL2's `pipeline2_slots_min_merge_and_cap` and PL3's `pipeline3_one_graph_merge` still pass on this build.

**In the server:** every merge took one graph and published (119, 119, 126 merges in the mode-4 batch arms). Every batch arm ended with main holding exactly 1,000,000 vectors. No mode-4 fold step was discarded.

## What it does not establish

- **No ARM run.** The merge's fixed cost there is about 1.05 s at 1M, against 0.37 s on the Mac. Merges would run longer, and more sealed Ps would wait.
- **Few runs.** Two runs per design in part 1, one per arm in part 2. Mode 4's two p99s are both above design B's two, but the gaps between runs (0.03-0.16 ms) are close to the spread within one design (0.05-0.08 ms).
- **No deletes, updates or label removals under load.** They were exercised only in the Rust test.
- **Two writers, the replica and bulk insert:** not run.
- **The read target against the latest release is not checked.** The control is this branch's design B.
- **The thresholds are untuned:** the minimum max(2% of main, 4,096), P_MAX 50,000, the 1 s quiet rule, and the cap.
- **The fix for the sealed P waiting is not built or measured** (seal when the merger is free).
- **The round cap differs:** 2% of main in mode 4, none in design B, as in PL2 and PL3.
- **Design B ends with DRAIN**, mode 4 with the quiet rule.
- Clippy was not run.

## Commits (local only, nothing pushed)

- `be19aa487`: the continuous fold into an open P behind `FALKORDB_VECTOR_PIPELINE=4`, with modes 2 and 3 and the defaults unchanged.
  - Code in `graph/src/index/falkordb/vector.rs`, `online_build.rs` and `graph/src/graph/mvcc_graph.rs`:
    - the open P (`pl4_open`), its seal (`pl4_seal_if_full`) and the fold claim (`pl4_claim_fold`);
    - the merger taking only the sealed head;
    - the seal counters, the time-weighted split (`pl4_comp`) and the per-query graph histogram.
  - The Rust test and its three planted bugs (15, 16, 17), with test logs in `spike/pl4/logs/`.
- This report's commit:
  - `spike/pl4/pl4.py`, `run.sh` and `table.py`;
  - the outputs in `spike/pl4/out/` (reader samples gzipped);
  - this report.
