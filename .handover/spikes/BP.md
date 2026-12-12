# BP (#4030): one build pool per server, or build threads per graph

Started 18:11 IST on 12-12 (by `date`), on the Mac; item 8 of the run the engineer approved ("items 7–10 can run alongside"). Runs from 18:19:45 to 18:45:40 (`spike/bp/out/status`). Report finished 18:48 IST.

**Why.** In FW's arm T (two 500k graphs, 4 merge threads and a fold each) read p99.9 reached 10.7 ms with the load average at 29.9: an oversubscribed CPU, not waits (`.handover/spikes/FW.md`). When several graphs build vector indexes at once, should their merges and folds share one pool per server, or keep threads per graph as the spike does? And what default size should the pool have?

## Bottom line

**One pool per server, 4 threads by default on this Mac.** Every number below is from `spike/bp/out/table.md` unless another file is named.

- **The read tail follows how many build threads run at once, and per graph that number grows with the graphs: 3 build threads at K=1, 6 at K=2, 12 at K=4 (the most seen at one instant). The pool holds it at its size.**
  - Read p99 / p99.9 ms per graph: 0.92 / 1.22 (G1), 1.88-2.03 / 5.50-6.49 (G2, G2b), 6.72-7.12 / 19.97-21.23 (G4, G4b).
  - With a pool of 4: 0.95 / 1.51 (S4_1), 1.16-1.18 / 3.46-3.83 (S4_2, S4_2b), 2.30-2.45 / 5.46-6.39 (S4_4, S4_4b).
  - PING max: 51.1 and 20.4 ms in G4 and G4b, against 4.0 and 5.0 ms in S4_4 and S4_4b.
  - The most graphs one read searched: 12-14 in G4 and G4b, 5 in S4_4 and S4_4b (process-wide histogram, `pl_qg_*`).
- **At K ≤ 2 the pool of 4 costs nothing, and at K=1 it is faster.**
  - **K=1:** load 104.5 s against 126.1, writer waits 4.1 s against 35.4, merge 9,228 vectors/s against 7,547. A lone merge gets all 4 threads instead of its 2. The cost is p99.9 1.51 ms against 1.22.
  - **K=2:** load 72.5-74.2 s against 71.9-73.2, and merge 12,884-13,056 vectors/s against 12,873-13,097. Writer waits 26.0-26.2 s against 19.7-21.1.
- **At K=4 the pool of 4 is the trade.** The build is slower: 12,989-13,472 vectors/s against 16,794-16,973.
  - So the decided writer rule holds the writers back: waits of 123-132 s in all, against 3.0-4.0 s per graph.
  - Load time 63.3-66.4 s against 53.5-54.0, and write p50 252-267 ms against 175-183.
  - The backlog went over the cap for 26-41 s; never per graph.
  - The four graphs were treated alike: 197-203 waits and 30.5-33.6 s each; read p99 2.28-2.47 ms each.
- **The default size.**
  - **1 is too small.** 1 is main's `INDEX_BUILD_THREAD_COUNT` default. S1_2: merge 4,238 vectors/s, backlog over the cap 189 s with a peak of 226k, load 155.7 s (2.1x), 80.3 s from the last write to one main.
  - **2 is too small.** S2_2: 8,081 vectors/s, over the cap 51 s, load 114.9 s.
  - **4 is the smallest size that matched per graph at K=2, and the only size tried that kept read p99 under 2.5 ms at K=4.** At K=4:
    - 6 threads: p99 5.09, p99.9 19.51; waits 101 s; load 56.3 s.
    - 8 threads: 9.33, 25.27, PING max 86.5; waits 85 s; load 54.2 s.
    - 12 threads: 9.16, 20.77; waits 25 s; load 50.5 s.
  - 4 is this Mac's number of performance cores and 40% of its 10 cores. Whether the rule is "performance cores", "about half the cores" or a fixed 4 is unmeasured: one machine.
- **Folds never waited behind a merge.** With the pool at 2 or more, a fold waited in its queue p99 2.5-5.1 ms, max 18.6 ms. Those arms' merges took 0.96-7.31 s each on average, up to 13.45 s (`ns_total` in `*.merges.jsonl`). With one thread (S1_2) the wait was p99 122.5 ms, max 211.5 ms, behind the other graph's fold or a chunk.
- **Recall and ids are unchanged.** Recall@40 is 0.943-0.971 across arms. Within one K the arms span 0.001 (K=1), 0.007 (K=2) and 0.008 (K=4), with no order by arm kind. Every graph's ids match the expected 0..n-1 (count, sum, sum of squares; `GRAPH.DEBUG VIDS`). Peak RSS is 1,603-1,744 MiB in all arms.

## Table

`spike/bp/out/table.md` (one table per K; built by `spike/bp/table.py`; `out/summary.json` holds the same numbers unrounded). Each cell gives all graphs pooled first, then per graph. How to read it:
- **Load time:** the first write to the last write, all graphs.
- **Reads:** each graph's KNN k 40 client latencies while the load ran.
- **Pre-commit waits:** per graph, from the `wq` rows' `pre_ns` in `*.folds.jsonl.gz` (each row carries its graph). The VSTATS `pc_*` row is the pooled cross-check, and it agrees in every arm.
- **Backlog over the cap:** the 1 s samples in which a graph's entries not in main (`GRAPH.DEBUG VBP`) exceeded its cap, max(10% of main, 65,536), from the first write until every graph was one main. "any" counts the samples in which at least one graph was over.
- **Merge throughput:** live vectors of published merges divided by the time from the first write to the last merge's end; the second figure counts only the merges that ended during the load.
- **Build threads alive** (`bp_alive`, sampled each second):
  - per graph: the folder threads plus the scoped merge workers alive;
  - with the pool: the pool's threads.
- **Build threads busy** (`bp_busy_ns` over the load, and `bp_busy_max`):
  - per graph: a merge worker counts for its whole life, and a folder while it folds;
  - with the pool: a thread counts while it runs a task.
  - The merge's own thread is counted in neither.
- **Process CPU:** psutil user+system, differenced each second.
- **Load average:** the 1-minute figure. Arms ran back to back, so each arm's load average carries part of the previous arm's.

## What was run

- **Build:** `cargo +1.100.0 build --release` at 18:17:45 IST, of the tree committed as `641b8cee7`. Copied to the scratchpad as `bp1.dylib`, sha256 `520e69a901d0036e563cbf5973e8a3427100dbca598d0eec5bcbdd8366051d1e`. It holds the strings `FALKORDB_BP_POOL` and `VBP <graph>`. Every arm loaded that copy.
- **Load:** 1M SIFT split over K graphs (graph g holds base rows g·N/K to (g+1)·N/K).
  - Per graph: one writer sending its UNWIND 1,000 texts back to back (the last after `VFOLDLOG FREEZE`), and one reader at KNN k 40 back to back.
  - Server-wide: a PING every 100 ms.
  - After the load: a 5 s settle, then per graph the count, `VIDS` and recall@40/@10 on the first 200 queries against the exact top 40 of its own slice (`spike/bp/gt.py`; K=1's top 10 agrees with `gt10.npy` at 0.999).
- **Settings, ST's arm C:**
  - mode 5 (`PIPELINE=5`, `W_PER_COMMIT=1`), `FALKORDB_VECTOR_PRECOMMIT=1`, MAXWAIT 250 ms, W_MAX 50,000, 2 merge threads (`FALKORDB_VECTOR_MERGE_THREADS=2`);
  - the inline rule is in the code;
  - no ST trace;
  - the env is in each arm's `start` row in `out/rows.jsonl`.
- **The arms** (`spike/bp/bp.py`, `ARMS`; port 26591-26608):
  - **G-K (per graph, the spike as it is):** `INDEX_BUILD_THREAD_COUNT` max(2, K), so every graph's merge has a builder thread, each merge spawning its own 2 scoped workers per parallel phase, and `PL_FOLDERS` K, so every graph has a folder.
  - **Sn-K:** `FALKORDB_BP_POOL=n`, `INDEX_BUILD_THREAD_COUNT` K and `PL_FOLDERS` K. The builder and folder threads only hand work to the pool and wait. One index runs one merge at a time, so S4_1's single builder thread does not limit it.
- **Order:** G2, S4_2, G4, S4_4, S1_2, G1, S4_1, G2b, S4_2b; then S8_4, G4b, S6_4, S4_4b, S2_2; then S12_4, a pool as large as G4's 12 build threads.
  - One run each, except G2/S4_2 and G4/S4_4, which ran twice.
  - The smokes Gs and Ss (K=2, 40 writes per graph) are in `spike/bp/smoke/`.
- **The 12 GiB RSS kill never fired.** All stderr files are empty.

## How the pool schedules (`graph/src/index/falkordb/vector.rs`, `mod bp`; off unless `FALKORDB_BP_POOL` > 0)

- **What runs on it:** n threads (`vbp0`..) and two kinds of task.
  - **A fold step:** the whole `fold_many`, run from `run_pl_fold` through `bp::run_fold`.
  - **A merge chunk:** 16 items of a merge's parallel phase. `par_map` splits the search, back-link and delete phases into chunks and queues them as one entry.
- **Order:** folds first, oldest first. Then merge chunks, round-robin over the parallel phases in flight: one per running merge, so one per graph.
  - A fold waits for at most one running task per pool thread, never for a whole merge.
  - Merges share the pool evenly.
- **No cap per merge:** a lone merge may use every pool thread (why S4_1 beats G1).
- **What stays outside the pool:** the merge's own builder thread waits during the parallel phases. Its steps outside the search and back-link phases still run on it: 0.7-15.3% of merge wall time per arm (15.3% in S4_1, whose parallel phases ran on 4 threads; 5.1-6.9% in the G arms) (`*.merges.jsonl`: `ns_search` and `ns_back` against `ns_total`). So the bound is the pool's n threads plus up to K merge threads in those steps.
- **Gauges in every mode:** the `bp_*` keys in VSTATS.
- **Debug:** `GRAPH.DEBUG VBP <graph>` gives per graph: entries not in main, cap, frozen graphs, main live, W live. The fold row gains `bp_qwait` and the graph.
- **With the switch off,** the tree runs the same code as `af0b50e5c`, plus the gauges (two atomics per fold and per scoped merge worker) and the two fold-row fields. The G arms ran that way. Their cost against `af0b50e5c` was not measured.

## What is not established

- **Why the pool's writers wait more than per graph's at an equal budget.** S12_4 (12 pool threads) loaded faster than G4 (50.5 s against 53.5-54.0) and merged faster (17,569 vectors/s against 16,794-16,973), but its writers waited 25.4 s against 3.0-4.0 s.
  - The pool arms made fewer and larger merges: 120 merges of 8,333 vectors on average against 152 of 6,579. At 4 threads: 41 of 24,390.
  - Their backlog peaked higher: 59-66k against 37-53k.
  - Not traced.
- **The rule for other machines.** Only this Mac (Apple M5, 4 performance + 6 efficiency cores, shared). No GCE or ARM run, and no larger core count. Which cores macOS gave the pool's threads was not controlled.
- **More graphs, or unequal ones.** No run had K above 4, one busy writer with idle graphs, or graphs of unequal size.
- **Scheduling choices not varied:** folds first, chunks of 16, no per-merge cap (a cap of 2 per merge, as the spike has now, was not tried).
- **Repeats.** Only G2/S4_2 and G4/S4_4 ran twice; the others ran once.
  - The repeats agree within about 10% on the main rows: read p99 1.88/2.03 (G2/G2b), 1.18/1.16 (S4_2/S4_2b), 7.12/6.72 (G4/G4b), 2.45/2.30 (S4_4/S4_4b).
  - The PING max varies run to run: 23.9 against 4.2 in G2/G2b, and 51.1 against 20.4 in G4/G4b.
- **The replica.** Its applies are inline and wait for nothing (PL10). How it shares the pool was not run.
- **Pre-commit waits per graph come from the `wq` rows.** Other per-graph counters do not exist: VSTATS, the merge log and the fold counters are process-wide. Merge throughput is pooled only.
- **RSS** is psutil's, sampled once a second.

## Commits

- `641b8cee7`: the pool switch, the gauges, `VBP`, the driver, runner, table and ground-truth prep.
- `ad87c0c76`: the outputs, the S6_4 and S12_4 arms, the table per K and this report; the commit after it names it here.
- The driver gained arms S6_4 and S12_4 between batches. Each batch ran a scratchpad copy that was checked equal to the repo file with `cmp` before it started. The table script's grouping was edited after the runs.
- Local only, nothing pushed.
