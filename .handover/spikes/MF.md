# MF: folding and the cap, at 1M on ARM (#4030)

Ran 10:11 to 11:27 IST. The ARM run itself took 11:04:40 to 11:13:28.

**VM.** `lab-mf-arm`: t2a-standard-16 (16 Neoverse-N1 cores, 62 GB), debian-12-arm64, 100 GB, network `gh-runner`, 6 h then DELETE, lab ssh key in its metadata.
- Set up with `spike/b0/setup.sh`: Debian `redis-server` 7.0.15, clang-23, rustc 1.100.
- SIFT1M came from the public `sift.tar.gz` (sha256 `92f1270c…`), as VS2 and VL1 did.
- Ours was built from `git archive 5d5f8709d` plus `deps/` (`spike/mf/out/vm_info.txt`).
- **Deleted at 11:14:44 IST.** A filtered `gcloud compute instances list --filter=name=lab-mf-arm` returns nothing.

**Settings.** MW's, unchanged:
- M 32, efC 200, `P1_STAMPS=1`, `P1_EARLY=0`;
- F 4,096 counting tombstones, K 1, 4 merge threads;
- the index on the empty graph, then 1M by UNWINDs of 1,000;
- one reader throughout, KNN k 40 at ef 40;
- then 50,000 random deletes in 50 batches of 1,000.

Added for MF:
- `FALKORDB_VECTOR_FOLD=1` and `FALKORDB_VECTOR_FOLD_CAP=4`;
- `INDEX_BUILD_THREAD_COUNT 2`, so the fold job has a builder thread beside the merge's.

One run. Driver `spike/mf/mf.py` (MW's `mw.py`, with every change marked `MF`); tables `spike/mf/table.py` → `spike/mf/out/table.out`.

## The picture
A read searches main, the frozen graphs and W. MW merged every frozen graph into main. While a merge ran, graphs piled up behind it: 48 at the end of the ingest, and reads slowed with the pile.

Folding works on the graphs the running merge did not take:
- **The fold job** builds one pending graph P from them. It starts from a copy of the oldest, then inserts each newer graph's records, oldest first, with W's insert and W's settings.
  - Tombstones are carried into P, and the newest record of an id wins.
  - P is published after each graph it takes in.
  - The next merge takes P, plus any graphs not folded yet.
- So a read searches main, then the graphs the merge is taking, then P, then the few graphs not folded yet, then W.

**The cap** (option 3, N = 4):
- When W is full and 4 graphs are waiting to be folded into P, W does not freeze.
- The next write waits before it starts, holding no lock, until the fold publishes one graph.
- Reads, folds and merges go on during the wait.

## Bottom line
At MW's writer rate on ARM, **the fold kept up and the cap never engaged.**
- At most 3 graphs waited to be folded, in one sample, and at most 2 when a fold step started. The median was 0.
- **The writer waited 0 times.** Ingest took 287.5 s, against MW's 285.9 s.

**Reads, p99, against MW's 4-thread run:**

| Window | MF p99 | MW p99 | Graphs per read, MF / MW |
|---|---|---|---|
| During the ingest | 2.94 ms | 10.76 ms | |
| Last 60 s of the ingest | 3.46 ms | 13.36 ms | 6.6 / 36 |
| Last write → one graph | 2.83 ms | 13.64 ms | |
| The 30 s after | 1.67 ms | 2.26 ms | |

The 30 s after is the merged reference (2.26 ms in MW). At p99.9, the ingest's reads are 3.78 ms against 13.1. The worst window, the last 60 s of the ingest, is 2.1x this run's own merged graph and 1.5x MW's merged reference.

**Other results:**
- **One graph** was reached 33.7 s after the last write (MW: 56.4 s).
- **Recall@10** at ef 10 / 40 / 100: **.8353 / .9762 / .9960** (MW: .8135 / .9681 / .9944).
- **Peak RSS** was 2,063 MiB, **+116 MiB** over MW. The settled size is about the same: 1,253 MiB.

**The margin is thin.**
- The fold's cost per vector grows with P:
  - 164 µs of CPU per vector below 20k;
  - 238 µs at 20–40k;
  - about 300 µs at 40–80k.
- At 300 µs per vector, the fold handles **3,200–3,500 vectors/s**. That is about the writer's **3,478/s**.
- It kept up because a merge took P every 5–16 graphs, which held P at 80k or less.

A faster writer, or a merge slow enough to let P grow, would engage the cap. How long writes would then wait was not measured at 1M. Only the Mac smoke held a writer: 1 wait of 72 ms, at N = 1, with merges slowed on purpose.

## Numbers (one run; source `spike/mf/out/table.out`)
MW's column comes from MW's raw files (`spike/mw/out`), recomputed with MF's `table.py`, so both columns use the same windows. That is why MW's "last 60 s" row reads 36 graphs and 20.2k distances here. MW.md quoted 46 graphs and 25k distances, which were from its last 30 s window.

| | **MF: folding, cap 4, 4 merge threads** | MW: 4 merge threads |
|---|---|---|
| ingest s (vectors/s); batch p50 / p99 ms | **287.5 (3,478); 289 / 351** | 285.9 (3,498); 288 / 359 |
| writer CPU µs/vector | 286 | 284 |
| frozen-list entries, ingest: max / median / at last write | **7 / 3 / 6** | 48 / 12 / 48 |
| graphs waiting to be folded (the cap's count), sampled: max / median | 3 / 0 (2 at most at a fold's start) | – |
| writer waits: count, total, p50 / max | **0** (cap skips 0) | – |
| last write → one graph, s | **33.7** | 56.4 |
| reads during ingest, p50 / p99 / p99.9 ms | **1.79 / 2.94 / 3.78** (4.35 graphs, 3,448 dist) | 1.96 / 10.76 / 13.11 (9.66, 6,053) |
| reads, last 60 s of ingest | **2.43 / 3.46 / 4.10** (6.62 graphs, 5,117 dist) | 8.41 / 13.36 / 14.58 (36.1, 20,246) |
| reads, last write → one graph | **1.68 / 2.83 / 3.55** (2.45 graphs, 2,922 dist) | 5.81 / 13.64 / 14.69 (26.8, 15,675) |
| reads, the 30 s after | **1.25 / 1.67 / 2.65** (1,685 dist) | 1.39 / 2.26 / 2.78 (1,622) |
| reads during the deletes (1.5 s of writes) | 2.04 / 6.95 / 7.49 (639 reads) | 2.40 / 8.04 / 10.04 (499) |
| reads, last delete → one graph (two delete-only merges) | **2.87 / 4.22 / 4.80** (1 graph, 4,461 dist) | 5.19 / 7.77 / 8.99 (1 graph, 4,185) |
| reads, 30 s after the deletes | 1.28 / 1.69 / 2.70 | 1.45 / 2.52 / 2.83 |
| fold: µs CPU per vector; vectors/s while folding | 231 overall (164 at P < 20k, 238 at 20–40k, ~300 at 40–80k); 4,328 overall, ~3,200–3,500 at P ≥ 40k | – |
| fold: steps; vectors; CPU | 119 (100 published, 19 discarded because the merge took their base first); 595,000 (95,000 discarded, 21 s CPU); 137.5 s, running 43% of the ingest | – |
| fold: P's largest; publish under the GIL | 80,000 live, 16 graphs; hold p50 34 µs, max 69 µs | – |
| merges: count; entries taken median / max; records max | **79**; 1 / 3; 85,000 (0.10x main) | 62; 1 / 26; 130,000 (0.17x main) |
| merges: CPU per vector taken; wall in all | 925 µs; 299.9 s (running 93% of the ingest) | 1,071 µs; 324.5 s (95%) |
| recall@10 ef 10 / 40 / 100, after ingest (10k queries) | **.8353 / .9762 / .9960** | .8135 / .9681 / .9944 |
| recall@10, over the survivors after deletes (1k queries) | .8251 / .9744 / .9949 | .8110 / .9672 / .9934 |
| RSS MiB: VmHWM ingest / settled; VmHWM deletes / settled | **2,063** / 1,253; 2,652 / 1,340 | 1,946 / 1,281; 2,562 / 1,360 |

**Deletes.** 50 batches took 1.5 s (p50 31 ms) and froze 10 delete-only W's.
- The fold took 8 of these tombstone-only graphs into one P. Each step carried tombstones only, so 0 vectors were inserted.
- There were 2 delete-only merges:
  - the first took 5,000 tombstones in 6.99 s;
  - the second took P, with 45,000 tombstones, in 32.41 s.
- One graph was reached 38.2 s after the last delete. MW's figures were 6.8 s, 32.7 s and 38.4 s.
- Reads in that window are 1.8x faster than MW's at p50, at similar distances per read (4,461 against 4,185); see the guess below.

**Correctness counters** (`spike/mf/out/f4.vstats.json`):
- 0 rebase anomalies, 0 undone merges, 0 lost or stranded nodes;
- 81 merges started, 81 published;
- 66 writer rebases.

## What was built (`cca96cb83`, `5d5f8709d`; defaults unchanged, all behind `FALKORDB_VECTOR_FOLD`)
- **The fold job** (`online_build::run_vector_fold`) runs on the build pool beside the merge.
  - It works without a lock, then publishes under the GIL with `commit_vector_fold`.
  - A step is published only if its two inputs are still adjacent behind the merge, by identity.
  - The merge picks its input and records where that input ends under the GIL, so a fold publish cannot land between the two.
  - Frozen-list entries now have a *span*, the number of graphs they stand for. `merged`, `install_merge` and the writer's rebase count graphs by span, and a fold also counts as overtaking a writer.
- **The cap.**
  - In `apply`: when W is full and N graphs wait behind the base, W does not freeze.
  - The wait, `MvccGraph::wait_vector_cap`, sits in two places:
    - **in the write loop, before the session**, holding no lock;
    - in `escalate`, after the read lock is dropped.
  - The write-loop wait is needed because a write to a graph whose only indexes are native runs as a concurrent writer and never escalates.
  - Every wait is logged in `GRAPH.DEBUG VFOLDLOG`, with one JSON row per fold step and per wait.
- **The "waiting to be folded" count** is the entries behind the merge minus one, the base (P, or the oldest graph). The first version counted the base too; at N = 1 that held W with nothing to fold.
- **`VFOLDLOG FREEZE`** is a one-shot: the next write freezes a non-empty W. The driver sends it before a phase's last batch.
  - In MW, every W froze on a batch, because 5 batches reach F, so W was empty at the end.
  - With the cap, the last freeze need not fall on the last batch.
  - In this run it changed nothing: 200 freezes, as in MW, and no flush write was needed.
- **Rust test** `fold_with_deletes_rewrites_and_the_cap` (ignored by default because it sets process-wide switches; run by name).
  - **Setup.** Main holds 4,000 SIFT vectors. The frozen graphs have inserts, deletes, label removals, updates and reissued ids, touching main, older graphs and W itself. A merge takes 2 graphs; the 4 behind it are folded one step at a time, with writes between the steps.
  - **Checked at every step:**
    - KNN (k = all) returns exactly the live set, with no id coming from two graphs;
    - P holds every id's newest state, including the newest record winning by record identity and a tombstone for ids deleted since;
    - a writer's fork rebased over a fold keeps its own graph.
  - **Then:**
    - 60 ids are found at distance 0 by their current vector;
    - the merge publishes over the folds;
    - a second merge takes P, and `merged` advances by P's span;
    - at N = 2: W does not freeze, a waiting thread is held at least 100 ms until a fold publishes, and the next write freezes W.
  - **Results.**
    - It passes at defaults and at MW's settings.
    - Each planted bug fails it: P skipping tombstones, a fold not counted for rebases, and the oldest record winning.
    - The first run found a real bug: a record of the newer graph whose vector was deleted since was dropped from P without a tombstone. It is fixed in `fold_step`.
- **Mac smoke** (`spike/mf/smoke_mac.sh`, 200k, the 1,000 queries with their 200k truth; not a measurement).
  - At MW's settings every merge kept up on the Mac, so nothing was folded (40 merges of one graph each). So the smoke runs 1 merge thread with each merge held 400 ms.
  - **N = 1:**
    - 23 fold steps published;
    - 3 cap skips, 1 writer wait of 72 ms;
    - 0 rebase anomalies;
    - recall .8798 / .9889 / .9989, against .8801 / .9879 / .9990 without folding.
  - **N = 4:** 25 steps, no waits, recall .8796 / .9891 / .9989.
  - The smoke found the two bugs above: the wait only at `escalate`, and the base counted.

## What it does not establish
- **Repeats.** One run, ARM only. The reader, the writer, the merge, the fold and the server share 16 cores.
- **The cap under load.** It never engaged at 1M on ARM.
  - Holding a writer was measured only on the Mac (1 wait, 72 ms) and in the Rust test.
  - Not measured: how often and how long writes wait once the fold falls behind, and what that does to the ingest. Getting there takes a faster writer (two writers), a slower fold, or a merge slow enough that P grows past ~40k for long.
  - Writes outside the write loop do not wait: inline main-thread writes, replicated writes, bulk insert.
  - The write that fills W while capped still proceeds, so W can hold up to F plus one batch.
- **Why reads during the delete merges cost half of MW's** at the same distances (2.87 against 5.19 ms p50): not split. A guess: each candidate is checked against 1–2 frozen entries instead of 9 tombstone graphs, since folded tombstones sit in one P.
- **Why recall is higher** (.8353 against .8135 at ef 10) **and merges cost less per vector** (925 against 1,071 µs CPU): not established.
  - A guess for both: smaller merge rounds (at most 0.10x main, against 0.17x), with each merge taking one P instead of up to 26 graphs.
  - MW saw the larger-round graph read worse. B0's K 2 ingest read .8227 / .9709 / .9947.
- **The memory peak** (+116 MiB, +6%): not split. A guess: P's copy lives beside its inputs until it publishes, plus discarded steps.
- **The fold's thread is extra CPU:** 137.5 s over the ingest, 15% of it wasted on steps the merge overtook.
- **"One graph"** is read from counters, as in MW.
- **Module tests** (`spike/mf/logs/`):
  - At MW's settings, `merge_after_heavy_deletes_on_a_sparse_graph` (recall .7825 against .8251 rebuilt) and `churn_keeps_every_live_node_reachable` fail. Both fail with the same messages on the parent commit `ba322f8a6`, so they predate MF.
  - At defaults, `duplicates_stay_reachable` and `churn_keeps_every_live_node_reachable` fail, as MW recorded.
  - With `FOLD=1` and no cap, the same 224 pass.
  - Clippy not run.

## Commits
- `cca96cb83`: the fold job, the cap, the counters and `VFOLDLOG`, the Rust test, the driver and the VM scripts.
- `5d5f8709d`: the write-loop wait, the base-excluding count, `VFOLDLOG FREEZE`, the smoke and chain scripts.
- This report, with `spike/mf/out/` (raw rows, samples, reader latencies, merge and fold logs, `table.out`), `spike/mf/smoke_mac/` (rows, logs, `table.out`; reader files dropped), the Rust test logs and the final table script.

Local only, nothing pushed.
