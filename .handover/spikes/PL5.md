# PL5 (#4030): the open P sealed on the merger's request; and what merge threads cost reads at a fixed write rate (Mac)

**Part 1 question.** If the open P is sealed only when the merger is free, do batch reads and the time back to one graph match design B, with no race? In PL4 (mode 4), the open P sealed at max(2% of main, 4,096) even while the merger was busy. The sealed P then waited, adding 0.49-0.65 graphs per read: p99 1.10-1.15 ms at 3.4-3.6 graphs, and 7.2-9.0 s from the last write to one graph. Design B had 0.99-1.07 ms at 3.1 graphs, and 3.7-3.9 s.

**Part 2 question.** What do the merge threads themselves cost readers, at a write rate that 2 threads keep up with? In PL4, 2 threads merged about 7,500 vectors/s against 10,000 written, so both designs fell behind and the threads' own cost was not separated.

## The picture: the seal on the merger's request

```
one ordered list (oldest left); a reader searches main plus every graph listed

merger busy:   main | [P1 merging] | P open, growing ....... | F        the open P is NOT sealed at the
                                                                       minimum; it keeps growing (sealed
                                                                       early only at P_MAX, 50,000)

merge of P1 publishes; the merger is free and asks:

  no fold step owns the open P:   main | [P sealed] | F       sealed at once (if it holds the minimum),
                                         ^ the merger takes it     the merger takes it
  a fold step owns the open P:    main | P open (step in flight) | F
                                         the seal waits for the step to publish, then the merger takes it
  the open P below the minimum:   it stays open; sealed at the step that reaches the minimum
                                  (the merger still free), or by the quiet second

never: the merger takes an open P; a step changes a sealed P; a seal in the middle of a step
```

## Bottom line

**Part 1: mode 5 matches design B, with no race.**
**Reads during the load:** mode 5 had p99 1.00-1.19 ms and p99.9 1.73-3.39 ms (three runs), against design B's 0.97-1.13 and 1.92-3.35, run interleaved with it. Both search 3.0-3.1 graphs per read.
- **The sealed P no longer waits:** the "sealed waiting" part of the split is 0.00 in all three mode-5 runs, against PL4's 0.49-0.65. A read's graphs are main, the merge's one input (0.90), the open P (0.94-0.95) and the F a step is folding into it (0.47-0.50).
- **Back to one graph:** 4.1-4.5 s after the last write, against design B's 2.9-4.5 s here and PL4's 7.2-9.0 s. Reads in the 30 s after the last write had p99 0.79-0.81 ms, against design B's 0.77-0.87 and PL4's 0.96-1.06.
- **No race:** no mode-5 fold step was discarded; design B discarded 30-37 per run (WC's race), without stalling its writer.
- **How the seals happened:** 87-95 per run at a fold step's publish with the merger free, 11-14 on the merger's request with no step in flight, 1 by the quiet second, none at P_MAX.
- **The seal's wait for a step:** when the merger went idle while a step owned the open P, it waited 84-92 times per run, 3.2 s in all, median 38-40 ms, max 62-84 ms. It also waited for the minimum 49-52 times, 6.0-6.1 s in all (median about 100 ms, max 348 ms).
- **Merges grow while the merger is busy:** median 5,000-6,000 vectors, up to 36,000-39,000, against design B's up to 24,000-34,000 and PL4's 19,000.
- **The same in both:** no writer waits; load time 102-108 s; recall@10 within 0.005 at ef 10 and 0.002 at ef 40 and 100; RSS 1.7 GiB; merge CPU 278-296 µs per vector against 285-291. Mac load average 4.2-7.7 in every arm, so nothing was rerun.

**Part 2: at 5,000 vectors/s both thread counts keep up; 4 threads cost reads more while a merge runs, and 2 threads give the better read tail overall.**
**Both keep up at 5,000 vectors/s:** no writer waits, every load took 199.9 s (the pace), and the most not yet in main stayed at 31,000-37,000 in mode 5 and 9,000-16,000 in design B.
- **While a merge runs, 4 threads cost reads more than 2:**
  - mode 5: p99 0.93 ms with 4 threads against 0.82 with 2, p99.9 1.45 against 1.05;
  - design B: p99 0.90 against 0.77, p99.9 2.12 against 0.99.
  - With no merge running, p99 was 0.43-0.46 ms in all four arms.
  - The graphs a read searches during a merge are the same with 2 or 4 threads (main, the merge's input, the open P, at most an F behind it), so this gap of about 0.11-0.13 ms at p99 is the merge threads competing with the reader.
- **But 4 threads merge in less time:** a merge ran 47% of the load with 4 threads against 69% with 2 (mode 5), and 62% against 79% (design B). Merge wall time p50 0.58 against 0.84 s (mode 5).
- **Over the whole load, 2 threads gave the better tail:** mode 5 p99 0.79 against 0.87 ms, p99.9 0.98 against 1.12; design B p99 0.75 against 0.84, p99.9 0.95 against 1.45.
- **4 threads use more CPU per merged vector:** 270 against 242 µs (mode 5), 298 against 263 (design B).
- **At this pace mode 5's merges are larger and cheaper than design B's:** median 6,000 (up to 20,000) against 5,000 (up to 10,000), with the fixed part 7-8% of merge CPU against 14-15%. Mode 5's merger idled waiting for the minimum (57 s with 2 threads, 100 s with 4); design B merged whatever P held when the merger was free (181-200 merges against 117).
- **Back to one graph:** 2.5-3.5 s in mode 5, against 1.2-2.3 s for design B (mode 5 waits for the quiet second to seal a last P below the minimum).
- **Recall:** mode 5's two arms gave identical recall (.8236 / .9700 / .9947); design B's .8200-.8203 / .9675-.9680 / .9941.

## Part 1: mode 5 against design B (1M SIFT, UNWIND 1,000, 4 merge threads, unpaced)

| | M1: mode 5 | M1b: mode 5, repeat | M1c: mode 5, third | B1: design B | B1b: design B, repeat | B1c: design B, third |
|---|---|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.50 / 1.02 / 2.15 | 0.61 / 1.19 / 3.39 | 0.53 / 1.00 / 1.73 | 0.52 / 1.07 / 3.35 | 0.56 / 1.13 / 2.78 | 0.50 / 0.97 / 1.92 |
| reads in the 30 s after the last write, ms | 0.32 / 0.81 / 0.96 | 0.34 / 0.79 / 0.95 | 0.33 / 0.81 / 0.93 | 0.34 / 0.87 / 1.51 | 0.33 / 0.77 / 1.02 | 0.35 / 0.71 / 0.85 |
| graphs per read during the load: mean; median, p99, max | 3.08; median 3, p99 4, max 4 | 3.09; median 3, p99 4, max 5 | 3.09; median 3, p99 4, max 5 | 3.09; median 3, p99 4, max 5 | 3.10; median 3, p99 4, max 5 | 3.03; median 3, p99 4, max 4 |
| graphs per read, time-averaged split (mode 5) | main 1 + merge input 0.90 + sealed waiting 0.00 + open P 0.94 + fold inputs behind it 0.47 + waiting 0.00 = 3.31 | main 1 + merge input 0.90 + sealed waiting 0.00 + open P 0.95 + fold inputs behind it 0.50 + waiting 0.00 = 3.35 | main 1 + merge input 0.90 + sealed waiting 0.00 + open P 0.94 + fold inputs behind it 0.47 + waiting 0.00 = 3.32 | – | – | – |
| reads during a merge / none running, p50 / p99 / p99.9 ms (reads) | 0.63 / 1.03 / 2.40 (146,316) / 0.30 / 0.48 / 0.87 (31,247) | 0.70 / 1.23 / 3.67 (142,638) / 0.31 / 0.60 / 0.84 (29,727) | 0.64 / 1.02 / 2.01 (147,909) / 0.32 / 0.52 / 0.83 (29,466) | 0.65 / 1.11 / 3.65 (146,938) / 0.30 / 0.43 / 0.74 (29,962) | 0.67 / 1.17 / 3.01 (145,450) / 0.30 / 0.51 / 0.89 (28,984) | 0.58 / 0.99 / 2.23 (163,157) / 0.33 / 0.46 / 0.73 (36,351) |
| share of the load with a merge running | 91% | 91% | 91% | 92% | 92% | 90% |
| merges | 107; vectors p50 6,000 (5,000-36,000); graphs per merge max 1 | 102; vectors p50 5,000 (5,000-39,000); graphs per merge max 1 | 107; vectors p50 6,000 (5,000-36,000); graphs per merge max 1 | 115; vectors p50 5,000 (5,000-34,000); graphs per merge max 1 | 111; vectors p50 5,000 (5,000-34,000); graphs per merge max 1 | 132; vectors p50 5,000 (5,000-24,000); graphs per merge max 1 |
| merge CPU | 278 µs per vector; 278 s; fixed part 6% | 296 µs per vector; 296 s; fixed part 5% | 283 µs per vector; 283 s; fixed part 6% | 285 µs per vector; 285 s; fixed part 6% | 291 µs per vector; 291 s; fixed part 6% | 287 µs per vector; 287 s; fixed part 8% |
| merge wall time | p50 0.55 s, max 4.16 s | p50 0.50 s, max 4.71 s | p50 0.58 s, max 3.92 s | p50 0.51 s, max 3.81 s | p50 0.51 s, max 3.95 s | p50 0.57 s, max 2.84 s |
| fold steps | 893 steps, 8.7/s during the load; graphs per step mean 2.00, max 2; 48.5 s CPU, 54 µs per vector (893,000); wall p50 51 ms | 898 steps, 8.3/s during the load; graphs per step mean 2.00, max 2; 54.3 s CPU, 61 µs per vector (898,000); wall p50 57 ms | 893 steps, 8.6/s during the load; graphs per step mean 2.00, max 2; 49.8 s CPU, 56 µs per vector (893,000); wall p50 53 ms | 884 steps (8.4/s); graphs per step 1.00; 50.4 s CPU, 55 µs per vector; discarded 37 | 888 steps (8.4/s); graphs per step 1.00; 52.5 s CPU, 57 µs per vector; discarded 37 | 867 steps (7.7/s); graphs per step 1.00; 45.6 s CPU, 51 µs per vector; discarded 30 |
| fold CPU µs per vector by P's size | P 0-5k: 43 (321); P 5-20k: 58 (484); P 20-50k: 76 (88) | P 0-5k: 45 (306); P 5-20k: 64 (468); P 20-50k: 84 (124) | P 0-5k: 45 (321); P 5-20k: 60 (487); P 20-50k: 76 (85) | – | – | – |
| seals | 95 at a step's publish (merger free), 11 on request (no step in flight), 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | 87 at a step's publish (merger free), 14 on request (no step in flight), 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | 93 at a step's publish (merger free), 13 on request (no step in flight), 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | – | – | – |
| the free merger's waits (seal waiting for a step / for the minimum) | for a fold step: 92, 3.25 s, median 38 ms, max 84 ms; for the minimum: 52, 6.09 s, median 99 ms, max 342 ms | for a fold step: 84, 3.16 s, median 40 ms, max 68 ms; for the minimum: 49, 6.14 s, median 109 ms, max 348 ms | for a fold step: 89, 3.24 s, median 40 ms, max 62 ms; for the minimum: 52, 6.02 s, median 97 ms, max 347 ms | – | – | – |
| writer waits | 0 | 0 | 0 | 0 | 0 | 0 |
| load time, s | 102.2 | 108.2 | 104.0 | 104.8 | 106.2 | 112.8 |
| write latency p50 / p99 / p99.9 / max, ms | 100.8 / 131.2 / 140.8 / 141.5 | 106.9 / 144.7 / 168.1 / 175.1 | 102.6 / 131.0 / 152.7 / 157.4 | 103.5 / 150.6 / 261.4 / 340.7 | 104.9 / 147.6 / 172.2 / 176.8 | 113.1 / 141.7 / 152.2 / 154.9 |
| writer CPU per vector, µs | 101.5 | 106.5 | 103.3 | 103.2 | 104.7 | 112.0 |
| most not yet in main | 68,000 records in frozen graphs (sampled); 69,000 entries not in main (at publishes) | 67,000 records in frozen graphs (sampled); 75,000 entries not in main (at publishes) | 64,000 records in frozen graphs (sampled); 66,000 entries not in main (at publishes) | 61,000 records in frozen graphs (sampled) | 57,000 records in frozen graphs (sampled) | 42,000 records in frozen graphs (sampled) |
| last write → one graph, s | 4.1 | 4.5 | 4.3 | 4.5 | 4.1 | 2.9 |
| recall@10 ef 10 / 40 / 100 | .8261 / .9710 / .9944 | .8232 / .9714 / .9950 | .8250 / .9710 / .9949 | .8235 / .9702 / .9946 | .8211 / .9710 / .9943 | .8212 / .9698 / .9945 |
| RSS peak, MiB | 1,690 | 1,713 | 1,684 | 1,703 | 1,736 | 1,721 |
| Mac load average (1 min) | 5.7-7.7 | 5.2-7.7 | 4.2-6.7 | 5.0-7.6 | 4.7-7.1 | 4.4-6.4 |

**PL4 cross-check** (PL4.md, mode 4, 15:09-15:19 IST, build `be19aa487`): reads during the load p50 / p99 / p99.9 0.56 / 1.15 / 2.30 and 0.54 / 1.10 / 1.97 ms; graphs per read 3.56 and 3.43; split: sealed waiting 0.65 and 0.49; merges p50 6,000 (up to 19,000); last write → one graph 9.0 and 7.2 s; no discarded fold steps. Its design B: 0.99-1.07 ms p99, 3.1 graphs, 3.7-3.9 s, 29-30 discarded steps.

**Notes:**
- The runs were interleaved: M1, B1, M1b, B1b (15:48-15:58 IST), then the third pair M1c, B1c (16:14-16:19) after part 2. Build `a217f5b5c`; every arm loaded a copy of the same bytes.
- "Seals at a step's publish (merger free)" are the merger's request answered by the step it waited for, or a step that reached the minimum while the merger was idle. "On request" are seals made at once when the merger went idle and no step owned the open P.
- The free merger's waits come from the `plhold` rows in `folds.jsonl`: a wait for a fold step opens when the idle merger finds a step owning an open P that will reach the minimum, and closes when the next merge starts.

## Part 2: 2 against 4 merge threads at 5,000 vectors/s (1M SIFT, UNWIND 1,000, 5 writes per second)

| | P2: mode 5, 2 threads, paced | P4: mode 5, 4 threads, paced | Q2: design B, 2 threads, paced | Q4: design B, 4 threads, paced |
|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.40 / 0.79 / 0.98 | 0.38 / 0.87 / 1.12 | 0.41 / 0.75 / 0.95 | 0.38 / 0.84 / 1.45 |
| reads in the 30 s after the last write, ms | 0.34 / 0.52 / 0.82 | 0.34 / 0.62 / 0.74 | 0.33 / 0.49 / 0.74 | 0.33 / 0.45 / 0.72 |
| graphs per read during the load: mean; median, p99, max | 2.64; median 3, p99 4, max 4 | 2.41; median 2, p99 4, max 4 | 2.70; median 3, p99 4, max 4 | 2.49; median 2, p99 4, max 5 |
| graphs per read, time-averaged split (mode 5) | main 1 + merge input 0.68 + sealed waiting 0.00 + open P 0.90 + fold inputs behind it 0.19 + waiting 0.00 = 2.77 | main 1 + merge input 0.47 + sealed waiting 0.00 + open P 0.89 + fold inputs behind it 0.19 + waiting 0.00 = 2.55 | – | – |
| reads during a merge / none running, p50 / p99 / p99.9 ms (reads) | 0.45 / 0.82 / 1.05 (297,664) / 0.34 / 0.46 / 0.74 (188,214) | 0.50 / 0.93 / 1.45 (168,330) / 0.35 / 0.45 / 0.69 (306,104) | 0.43 / 0.77 / 0.99 (357,141) / 0.32 / 0.43 / 0.77 (130,550) | 0.45 / 0.90 / 2.12 (241,162) / 0.33 / 0.43 / 0.66 (230,721) |
| share of the load with a merge running | 69% | 47% | 79% | 62% |
| merges | 117; vectors p50 6,000 (5,000-20,000); graphs per merge max 1 | 117; vectors p50 6,000 (5,000-20,000); graphs per merge max 1 | 181; vectors p50 5,000 (5,000-10,000); graphs per merge max 1 | 200; vectors p50 5,000 (4,001-6,000); graphs per merge max 1 |
| merge CPU | 242 µs per vector; 242 s; fixed part 8% | 270 µs per vector; 270 s; fixed part 7% | 263 µs per vector; 263 s; fixed part 14% | 298 µs per vector; 298 s; fixed part 15% |
| merge wall time | p50 0.84 s, max 3.63 s | p50 0.58 s, max 2.52 s | p50 0.84 s, max 2.06 s | p50 0.64 s, max 1.44 s |
| fold steps | 883 steps, 4.4/s during the load; graphs per step mean 2.00, max 2; 38.2 s CPU, 43 µs per vector (883,000); wall p50 43 ms | 883 steps, 4.4/s during the load; graphs per step mean 2.00, max 2; 37.8 s CPU, 43 µs per vector (883,000); wall p50 43 ms | 818 steps (4.1/s); graphs per step 1.00; 32.6 s CPU, 39 µs per vector; discarded 11 | 799 steps (4.0/s); graphs per step 1.00; 29.9 s CPU, 37 µs per vector; discarded 1 |
| fold CPU µs per vector by P's size | P 0-5k: 37 (351); P 5-20k: 48 (531); P 20-50k: 66 (1) | P 0-5k: 38 (351); P 5-20k: 46 (531); P 20-50k: 65 (1) | – | – |
| seals | 116 at a step's publish (merger free), 0 on request (no step in flight), 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | 116 at a step's publish (merger free), 0 on request (no step in flight), 0 at P_MAX, 1 quiet, 0 lone; discarded folds 0 | – | – |
| the free merger's waits (seal waiting for a step / for the minimum) | for a fold step: 116, 5.13 s, median 43 ms, max 66 ms; for the minimum: 116, 57.23 s, median 457 ms, max 992 ms | for a fold step: 116, 5.11 s, median 43 ms, max 65 ms; for the minimum: 117, 100.40 s, median 763 ms, max 1808 ms | – | – |
| writer waits | 0 | 0 | 0 | 0 |
| load time, s | 199.9 | 199.9 | 199.9 | 199.9 |
| write latency p50 / p99 / p99.9 / max, ms | 92.0 / 112.2 / 124.5 / 129.0 | 90.1 / 124.4 / 131.0 / 141.3 | 93.0 / 116.5 / 155.3 / 181.1 | 91.8 / 134.9 / 268.1 / 303.8 |
| writer CPU per vector, µs | 91.6 | 94.2 | 92.8 | 96.0 |
| most not yet in main | 37,000 records in frozen graphs (sampled); 37,000 entries not in main (at publishes) | 31,000 records in frozen graphs (sampled); 31,000 entries not in main (at publishes) | 16,000 records in frozen graphs (sampled) | 9,001 records in frozen graphs (sampled) |
| last write → one graph, s | 3.5 | 2.5 | 2.3 | 1.2 |
| recall@10 ef 10 / 40 / 100 | .8236 / .9700 / .9947 | .8236 / .9700 / .9947 | .8200 / .9675 / .9941 | .8203 / .9680 / .9941 |
| RSS peak, MiB | 1,676 | 1,715 | 1,658 | 1,641 |
| Mac load average (1 min) | 3.1-4.8 | 2.3-5.5 | 3.2-5.4 | 3.2-8.7 |

**Notes:**
- P2, P4, Q2, Q4 ran 15:58-16:14 IST on the same build, with the writer sending 5 writes of UNWIND 1,000 per second (each write at its slot). None fell behind, so the pace was not lowered.
- "Reads during a merge" are reads that started while any merge ran; "none running" the rest of the load.

## The order test

**The Rust test** is `pipeline5_seal_on_merger_request` (#[ignore], run by name; logs in `spike/pl5/logs/`). Main holds 3,000 SIFT vectors; the minimum is 200, P_MAX 600, the cap 3,000. The test's merger sets and clears the index's merge flag, as the server's does.
- **Part 1, the merger free:** writes of 60 that delete, rewrite and re-insert ids of main and of earlier writes; the first fold step to reach the minimum seals at its publish.
- **Part 2, the merger busy, then its request while a step runs:**
  - the merger takes the sealed P; records of that P are deleted and rewritten while it is merged;
  - the open P grows past the minimum (to 260 or more) and stays open;
  - a step claims the open P; the merge finishes; the merger's request (the merge starter: the claim, then the merger) seals nothing and starts no second step; `pl5_hold` reports the merger waiting for the step;
  - the step's publish seals the P, and the merger takes it.
- **Part 3, the request with no step in flight:** the merger busy, the open P past the minimum with nothing behind it; a write behind it deletes and rewrites the open P's records; the merge finishes; the request seals the open P at once (`SEAL_ASK`), and the merger takes it while the deletes wait behind it.
- **Part 4, the backstop:** the merger busy, the open P is sealed only at P_MAX (no sealed slot appears below 470 entries while the merger is busy); with a second open P past the minimum behind it, the merge finishes, the merger takes the P_MAX P, and the open P behind it stays open (one sealed P per request).
- **Part 5:** the quiet second and the requests seal the rest; everything merged down to an empty list.
- **Part 6:** a lone write below the minimum stays open with the merger free (`pl5_hold` reports the minimum), and the quiet second seals it.
- **Checked at every version:** the newest holder of each id (by position) is live exactly when the id is; KNN with k equal to everything returns the live set, each entity once; the merger's run holds only sealed graphs.
- **Results:**
  - It passes: seals at a step's publish 2, on request 2, at P_MAX 1, quiet 1.
  - **Bug 18** (the merger's request seals the open P while a fold step owns it): "the merger's request never seals the open P while a fold step owns it (bug 18)".
  - **Bug 19** (PL4's rule: the minimum seals while the merger is busy): "part 2 step 3: while the merger is busy the open P keeps growing past the minimum; a P was sealed at 253 entries (bug 19)".
  - **Bug 15** (the merger takes the open P): "write 1: the merger never takes the open P (bug 15)".
  - **Bug 17** (a fold drops a tombstone whose record is not in the P): "part 1 step at write 2: 1 ids in the wrong state by position (bug 17): [0]".
  - PL's, PL2's, PL3's and PL4's order tests still pass on this build.

**In the server:** every merge took one graph and published, every mode-5 arm ended with main holding exactly 1,000,000 vectors, and no mode-5 fold step was discarded.

## What it does not establish

- **No ARM run.** The merge's fixed cost there is about 1.05 s at 1M, against 0.37 s on the Mac.
- **Few runs.** Three runs per design in part 1, one per arm in part 2.
- **No deletes, updates or label removals under load:** exercised only in the Rust test.
- **Two writers, the replica and bulk insert:** not run.
- **The read target against the latest release is not checked.** The control is this branch's design B.
- **The thresholds are untuned:** the minimum max(2% of main, 4,096), P_MAX 50,000, the 1 s quiet rule, the cap.
- **One write pace in part 2** (5,000 vectors/s), with batches of 1,000. Single-vector writes were not run.
- **The threads' cost is the difference between arms,** not a per-query attribution: the reader does not record which graphs each query searched.
- **The round cap differs:** 2% of main in mode 5, none in design B, as in PL2-PL4. **Design B ends with DRAIN**, mode 5 with the quiet rule.
- Clippy was not run.

## Commits (local only, nothing pushed)

- `a217f5b5c`: the seal on the merger's request behind `FALKORDB_VECTOR_PIPELINE=5`, with modes 2-4 and the defaults unchanged.
  - Code in `graph/src/index/falkordb/vector.rs` and `graph/src/graph/mvcc_graph.rs`:
    - `pl::v5()`, and `v4()`/`v2()` widened to include mode 5;
    - the seal rule in `pl4_seal_if_full` (`pl5_merger_asks`), the counter `pl_seal_ask`, and `pl5_hold` for the free merger's waits (logged as `plhold` rows from the merge starter);
    - planted bugs 18 and 19.
  - The Rust test `pipeline5_seal_on_merger_request`, with its logs (defaults, planted bugs 15, 17, 18, 19, and the earlier order tests on this build) in `spike/pl5/logs/`.
  - `spike/pl5/pl5.py` (PL4's driver with mode 5 and a paced writer), `run.sh` and `table.py`.
- This report's commit: the outputs in `spike/pl5/out/` (reader samples gzipped) and this report.
