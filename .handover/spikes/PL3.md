# PL3 (#4030): a merge that always takes exactly one graph (Mac)

**Question.** If a merge always takes exactly one graph, do batch reads match the controls while out-of-order folds stay correct? In PL2, batch reads during the load had a p99 of 1.38 ms at 6.7 graphs per read, against 0.97–1.01 ms at 3.1–3.2 for the controls. The measured cause was the merger's multi-graph head run.

## The picture: Dvir's two-folder case, slot by slot

```
one ordered merge queue (oldest left); a reader searches main plus every graph listed

t0  main | F1 | F2 | F3 | F4            four writes: four filled slots
t1  main | [F1 F2] | [F3 F4]            folder 1 owns slot A (F1 F2), folder 2 owns slot B (F3 F4);
                                        readers still search F1-F4 until each fold publishes
t2  main | [F1 F2] | P2                 folder 2 publishes P2 first. Slot A is still a fold's:
                                        the merger starts nothing. No merge exists for P2; it
                                        waits in its slot.
t3  main | P1 | P2                      folder 1 publishes P1
t4  main' | P2                          the merger takes P1, alone, and merges it
t5  main''                              then P2, alone. Each slot merged once, oldest first.

a head below the minimum (max(2% of main, 4,096)), the merger free:
    main | F5 F6 F7 F8 F9 F10           a head fold takes F5... up to the graph that reaches the
    main | P | F10                      minimum, into one P at the head; the merger takes P alone
```

## Answer, in short

- **No: batch reads still do not match the control.** During the 1M batch load, PL3's reads had p99 1.32–1.38 ms and p99.9 2.47–4.47 ms, at 5.75–5.80 graphs per read (3 runs: P1, its repeat P1b, and P2 with 2 folders).
  - The same-session control, design B without the pipeline, on a quiet Mac (B1b): p99 1.14 ms, p99.9 3.57 ms, at 3.09 graphs.
  - PL2's session had design B at 0.97 / 1.86 ms and today's design at 1.01 / 1.60 ms, both at about 3.1-3.2 graphs (cross-check only).
  - So p99 is 16–21% above this session's control, and the p99.9 ranges overlap (PL3 2.47–4.47 against 3.57 in one control run).
- **The one-graph merge does what it should.** Every merge in every arm took exactly one graph (403 merges, all published, none discarded). The merge's input now accounts for 0.90 graphs per read, against PL2's 3.07.
- **But the folds now account for the extra graphs (measured).** Time-averaged over the load, a P1 read's 5.80 graphs are:
  - main 1;
  - the merge's input 0.90;
  - the inputs of a fold in flight 2.42: a fold claims about 5 graphs and keeps them listed for its 200 ms (p99 392 ms);
  - graphs waiting for a fold 1.48: a fold starts only once more than 4 are waiting.
  - Design B's control: main 1 + the merge's input 0.92 + the rest 1.18. Its fold runs continuously, about 1 graph per step.
  - So the one-graph merge moved about 2 graphs per read out of the merge and about 1 into the folds: 6.7 → 5.8, not to 3.1.
- **Reads during a merge are slower in every design.** p99 1.35–1.43 ms during a merge against 0.64–0.74 with none running in PL3, and 1.18 against 0.50 in the control. Merges ran 89–92% of the load in all of them.
- **The merger waits for the head fold, as expected.** 86–89 times per batch arm, 7.7–8.3 s in all; p50 88–107 ms, max 207–271 ms. Separately it waited for the minimum 22–24 times, 2.2 s in all, max 342 ms.
- **Order holds.**
  - The Rust test passes, and three planted bugs each fail it on the rule they break (below).
  - With 2 folders and the PL2 triggers (P2), no fold finished out of order in the server. My reading, not measured directly: after a fold claims its run, the next is claimed only once more than 4 graphs wait again, about 4 writes (~0.4 s) later, and a fold takes ~0.2 s.
  - So P2d delays every 4th fold by 800 ms. **175 of 331 folds then published while an older fold was still in flight.** Those Ps waited behind the empty head for p50 276 ms, max 1,077 ms (approximation, below). Every merge took exactly the head graph, none was discarded, main ended with exactly 1,000,000 vectors, and recall was normal (.8307 / .9700 / .9944).
- **Single writes (PS, 200k):** reads 0.30 / 0.76 / 1.27 ms at 4.34 graphs; 49 merges of 4,096 vectors, 37 s of merge CPU.
  - PL2's single-write arms were at p99.9 0.82–0.84 ms. PS's p99.9 is higher, but there was no same-session single-write control, and PS's p99.9 is the same with and without a merge running (1.25 against 1.27). Whether this is a regression is not established.

## The arms (one run each; `spike/pl3/out/table.out`, `spike/pl3/out/wc/table.out`, `spike/pl3/out/split.out`)

- **Order and build.**
  - P1, the control B1, P2 and PS ran from 07:28 to 07:37 IST on the 35de90501 build.
  - The control's Mac load average reached 31 at 07:32–07:33, from other work. B1 then hit WC's race: 37 fold steps were discarded, the writer was held 6 times (6.05 s), and one read searched 20 graphs. So P1b and B1b were repeated at 07:41–07:49 on a quiet Mac: B1b on a copy of the same build's bytes, P1b likewise.
  - P2d ran on a rebuild that adds only the off-by-default delay switch.
- **Settings:** M 32, efC 200, `P1_STAMPS=1`, `P1_EARLY=0`, 4 merge threads, one reader at KNN k 40, ef 40. Merge rounds are capped at 2% of main in the PL3 arms (MR), not in the controls, as in PL and PL2.

| | P1: 1M batches, 1 folder | P1b: repeat | P2: 2 folders | P2d: 2 folders, every 4th fold +800 ms | control B1b: design B (quiet) | control B1: design B (load 31) | PL2 B (cross-check) | PS: 200k single |
|---|---|---|---|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 ms | 0.63 / 1.38 / 4.47 | 0.61 / 1.32 / 2.47 | 0.62 / 1.33 / 3.09 | 0.76 / 1.72 / 3.57 | 0.54 / 1.14 / 3.57 | 0.66 / 2.86 / 11.13 | 0.63 / 1.38 / 2.31 | 0.30 / 0.76 / 1.27 |
| graphs per read: mean; one read max | 5.80; 10 | 5.75; 10 | 5.76; 10 | 8.33; 16 | 3.09; 5 | 4.03; 20 | 6.73; 13 | 4.34; 8 |
| split: main + merge input + folds in flight + waiting | 1 + 0.90 + 2.42 + 1.48 | 1 + 0.89 + 2.38 + 1.47 | 1 + 0.90 + 2.41 + 1.44 | 1 + 0.85 + 5.60 + 0.88 | 1 + 0.92 + 1.18 (rest) | 1 + 0.93 + 2.10 (rest) | 1 + 3.07 + 2.66 (rest) | 1 + 0.32 + 1.17 + 1.86 |
| reads p99 during a merge / none running, ms | 1.43 / 0.74 | 1.35 / 0.65 | 1.36 / 0.64 | 1.84 / 0.89 | 1.18 / 0.50 | 3.14 / 0.54 | 1.41 / 0.64 | 0.84 / 0.56 |
| share of the load with a merge running | 90% | 89% | 90% | 85% | 92% | 93% | 89% | 32% |
| reads in the 30 s after, ms | 0.34 / 0.88 / 1.29 | 0.33 / 0.76 / 1.04 | 0.33 / 0.85 / 0.96 | 0.33 / 1.05 / 1.21 | – | – | 0.33 / 1.09 / 1.24 | 0.25 / 0.32 / 0.62 |
| merges: count; vectors p50 (max); graphs per merge | 96; 5,000 (45,000); 1 | 98; 5,000 (37,000); 1 | 100; 5,000 (41,000); 1 | 60; 14,000 (42,000); 1 | 111 | 108 | 104; 6,000 (40,000); 4.0 mean | 49; 4,096; 1 |
| merge CPU, s | 278 | 277 | 277 | 282 | 285 | 304 | 268 | 37 |
| merger held by a head fold: count; total; p50 / p99 / max ms | 87; 8.04 s; 98 / 255 / 271 | 89; 8.29 s; 107 / 194 / 207 | 86; 7.68 s; 88 / 202 / 227 | 42; 15.52 s; 283 / 970 / 973 | – | – | – | 16,865; 0.64 s; max 1 |
| merger waiting for the minimum: count; total; max ms | 22; 2.24 s; 335 | 24; 2.23 s; 342 | 24; 2.27 s; 340 | 1; 0.34 s; 340 | – | – | – | see note |
| folds: tasks; graphs per task; µs per vector; wall p50 | 229; 4.9; 55; 199 ms | 230; 4.9; 54; 205 ms | 231; 4.9; 54; 200 ms | 331; 3.8; 57; 159 ms | 890 steps; 1.00; 55 | 785 steps; 1.14; 65 | 146; –; 55 | 50,000; 5.0; 42 |
| head folds; second-level re-insertions per vector written | 26; 0 | 30; 0 | 32; 0 | 2; 0.31 | – | – | – | 49; 0 |
| folds published before an older one | 0 | 0 | 0 | 175 of 331 | – | – | 0 | 0 |
| writer waits | 0 | 0 | 0 | 2, 1.05 s | 0 | 6, 6.05 s | 0 | 0 |
| load time, s | 101.9 | 100.9 | 100.9 | 103.9 | 104.8 | 131.7 | 99.7 | 40.9 |
| write latency p50 / p99 / p99.9 / max, ms | 97.9 / 138.4 / 524.9 / 824.2 | 99.5 / 133.7 / 142.0 / 147.8 | 99.0 / 133.7 / 172.1 / 214.1 | 102.1 / 142.3 / 419.4 / 961.7 | 102.8 / 147.7 / 220.0 / 846.2 | 107.8 / 518.4 / 1,172.5 / 3,846.2 | 98.7 / 133.4 / – / 141.0 | 0.17 / 0.52 / 0.95 / 66.3 |
| last write → one graph, s | 5.5 | 4.8 | 5.0 | 6.8 | 4.3 | 6.1 | 4.6 | 1.4 |
| recall@10 ef 10 / 40 / 100 | .8236 / .9710 / .9946 | .8251 / .9703 / .9946 | .8227 / .9712 / .9949 | .8307 / .9700 / .9944 | .8307 / .9704 / .9941 | .8246 / .9706 / .9946 | .8192 / .9690 / .9940 | .8782 / .9873 / .9986 |
| main's live nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | – | – | 1,000,000 | 200,000 |
| RSS peak, MiB | 1,660 | 1,640 | 1,695 | 1,670 | 1,643 | 1,626 | 1,611 | 360 |
| Mac load average (1 min) | 2.1–5.6 | 1.4–5.8 | 5.7–17.0 | 3.9–6.9 | 4.7–8.8 | 4.1–32.6 | 3.9–6.0 | 4.1–5.7 |

**Notes on the table:**
- **The split** (`table.py`): the merge's input is its graph count times the share of the load it ran. A fold's inputs count from its push to its publish. The rest are graphs waiting, unclaimed. "Graphs per read" counts the graphs a query searched; a query skips an empty graph, and design B never publishes W. For the controls and PL2, only the merge's input is split out (WC's fold steps carry no push time).
- **P1's write tail** (p99.9 525 ms, max 824 ms) comes from 4 writes over 300 ms, at 4 s and 20 s into the load. The repeat P1b's max was 148 ms, so I don't read it as the rule's.
- **The merger waiting for the minimum** is counted per episode, from the first commit that sees the merger free with a head below the minimum until the merge starts or a head fold is claimed. With single writes (PS), it opens and closes at almost every commit, so its count (16,856) and total (28.2 s) are not comparable with the batch arms.
- **The out-of-order waits in P2d** are approximate. For each P published while an older fold was in flight, the wait runs until the next fold to publish at a lower position. Positions shift as runs are replaced, and a head fold also counts.
- **P2d re-inserts 0.31 vectors per vector written at the second level.** Delayed folds let finished Ps join later runs, and a P that is not its run's largest graph is inserted again.

## What the findings rest on

**1. The Rust test** (`pipeline3_one_graph_merge`; `spike/pl3/logs/`). Main holds 3,000 SIFT vectors.
- **Part 1** (minimum 200, P_MAX 300), Dvir's case.
  - Four writes, F1 to F4. Each deletes, rewrites, re-labels and re-inserts ids of the ones before it and of main.
  - Folder 1 claims F1 F2, and folder 2 claims F3 F4. While both are folding, nothing is merged.
  - Folder 2 publishes P2 first, in slot B's place, flagged out of order. Then, with slot 1 empty:
    - `pl_merge_run` is empty;
    - `wants_merge` is false;
    - `merge_input` is `None`;
    - no head fold can be claimed.
  - Folder 1 publishes P1. The merger then takes P1 alone, then P2 alone. Each is merged exactly once, in that order.
- **Part 2** (minimum 500, P_MAX 800).
  - Six writes, F5 to F10, delete and rewrite ids already in main. No merge happens while the head is below the minimum.
  - The head fold takes F5 up to the graph that reaches the minimum, which is fewer than 6 graphs: F10 stays out. While it runs, the merger waits.
  - The fold's P is published at the head, and the merger takes it alone.
- **Part 3.**
  - Below the minimum and not quiet: no merge and no head fold.
  - After the quiet second, a head run of 2 is folded first, not merged. Then the single P is merged.
  - A quiet head of one graph is merged as it is.
- **Checked at every version:**
  - the newest holder of each id (by position) is live exactly when the id is;
  - KNN with k equal to everything returns the live set, with no node from two graphs.
  - A deleted entity therefore never comes back, and a rewritten one is found once, through its newest record. The store holds only the newest vector of an id, so there is no stale vector to return; staleness could only show as a duplicate or the wrong holder.
- **Results:**
  - It passes in 0.21 s.
  - Bug 12 (the merger takes the first ready graph anywhere): "slot 1 is empty: no merge starts, P2 waits in its slot (bug 12)".
  - Bug 13 (the merger takes the whole head run, PL2's rule): "the merge takes exactly one graph (bug 13)", left 2.
  - Bug 14 (the head fold ignores the minimum): "the head fold stops at the minimum: 6 graphs, 612 entries (bug 14)".
  - PL's `pipeline_order_with_out_of_order_folds` and PL2's `pipeline2_slots_min_merge_and_cap` still pass on this build.

**2. In the server:** every merge took one graph and published (96, 98, 100, 60 and 49 merges). Every batch arm ended with main holding exactly 1,000,000 vectors, and PS with 200,000.

## What it does not establish

- **No ARM run.** The merge's fixed cost there is about 1.05 s at 1M, against 0.37 s on the Mac, so merges and head-fold holds would run longer.
- **One run per arm.** P1 has one repeat, and the control has one disturbed run and one quiet one. p99.9 varies from 2.47 to 4.47 ms across three PL3 runs of the same rule.
- **No deletes, updates or label removals under load.** They were exercised only in the Rust test.
- **Two writers, the replica, bulk insert and the cap:** not run. No arm reached the cap except P2d (2 waits).
- **The read target against the latest release is not checked.** The controls are this branch's design B, plus PL2's numbers for today's design.
- **The thresholds are untuned:** N = 4, P_MAX 50,000, the minimum max(2% of main, 4,096), the cap, and the delay in P2d.
- **What the split points to is not built or measured:** folding sooner and smaller, as design B's continuous fold does (about 1 graph per step), so that fewer graphs wait and fewer are held by a fold in flight.
- **The first runner's tail broke** after `run.sh` was edited while it ran (bash reads a script as it goes). The arms had already finished. The repeats ran from a fresh runner, and the control repeat from the WC driver directly.
- Clippy was not run.

## Commits (local only, nothing pushed)

- `35de90501`: the one-graph merge behind `FALKORDB_VECTOR_PIPELINE=3`, with PL2's mode 2 and the defaults unchanged.
  - Code in `graph/src/index/falkordb/vector.rs`, `online_build.rs` and `graph/src/graph/mvcc_graph.rs`: head folds, the counters, and the merger's holds logged as `plhold` rows.
  - The Rust test and its three planted bugs, with test logs.
  - `spike/pl3/pl3.py`, `run.sh` and `table.py`.
- This report's commit:
  - the off-by-default `FALKORDB_VECTOR_PL_DELAY=<every>:<ms>` switch in `online_build.rs`, used only by P2d;
  - the P1b and P2d arms, and the table's split;
  - `spike/pl3/out/`: rows, samples, reader and write latencies, fold and merge logs, the load log and the tables, with large files gzipped;
  - the build logs.
