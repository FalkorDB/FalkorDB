# AR2: both targets on ARM with the decided writer rule, against the release at 0 workers (#4030)

Ran 16:50 to 18:29 IST on 12-12 (by `date`). The measured runs took 17:05 to 18:25 IST (15:05 to 16:25 UTC on the VM). The VM was deleted at 18:26:32 IST.

## Verdict

**Ours meets both targets in every pairing.** Ours is PL10's head (`d264fa4f9`): mode 5, W up to 50,000 entries, the wait before commit set by the backlog (at most 250 ms), 4 merge threads. The release is v6.2.1 at 0 workers. The load is AR's: 1M SIFT in 1,000 writes of 1,000 from one writer at full speed, one reader at KNN k 40 back to back, and a PING every 100 ms.

**The write target** (ours' vector-write p99 within 1.1x of the release's): **met, at 0.35-0.37x.**

| vector writes, ms | p50 | p99 | p99.9 | max | load |
|---|---|---|---|---|---|
| R1: v6.2.1, 0 workers | 1,088.3 | 1,359.0 | 1,389.2 | 1,399.9 | 1,053.4 s |
| R2: v6.2.1, repeat | 1,105.7 | 1,423.4 | 1,485.6 | 1,512.8 | 1,079.0 s |
| O1: ours | 295.4 | **484.7** | 494.8 | 497.7 | 314.3 s |
| O2: ours, repeat | 321.3 | **501.7** | 535.0 | 537.7 | 334.7 s |

- **O1 against R1:** p99 485 against 1,359 (0.36x). Meets.
- **O2 against R2:** p99 502 against 1,423 (0.35x). Meets.
- **The strictest pairing, ours' worst against the release's best:** O2's 502 against R1's 1,359 (0.37x). Meets.
- **Pooled, O1+O2 against R1+R2:** p50 307 against 1,098 (0.28x); p99 498 against 1,406 (0.35x). Meets.
- **Two runs per side.** Two runs cannot settle a margin near 1.1x when runs differ by several percent. Here the runs differ by 3.5% at p99 for ours (485 / 502) and 4.7% for the release (1,359 / 1,423), and ours sits at 0.35-0.37x. So this verdict does not lean on the spread. It would if the margin were near 1.1x.
- **Against AR's old cap:** write p99 was 4,208 / 4,367 ms and max 8,697 / 10,007 ms there (`.handover/spikes/AR.md`, per-run table). Now p99 485 / 502 and max 498 / 538.

**The read target** (KNN p99 and p99.9 during the load no worse than the release's; a higher p50 accepted): **met.**

| reads during the load, ms | p50 | p99 | p99.9 | max | reads | over 10 / 100 / 1,000 ms |
|---|---|---|---|---|---|---|
| R1: v6.2.1, 0 workers | 1.21 | 3.06 | 1,049.62 | 1,214.44 | 150,403 | 1,001 / 999 / 290 |
| R2: v6.2.1, repeat | 1.23 | 3.12 | 1,103.96 | 1,331.55 | 148,390 | 1,001 / 999 / 353 |
| O1: ours | 1.76 | **2.46** | **3.25** | 25.76 | 180,688 | 8 / 0 / 0 |
| O2: ours, repeat | 1.89 | **2.66** | **3.43** | 23.74 | 179,546 | 20 / 0 / 0 |

- **O1 against R1:** p99 2.46 against 3.06 (0.80x); p99.9 3.25 against 1,049.62. Meets.
- **O2 against R2:** p99 2.66 against 3.12 (0.85x); p99.9 3.43 against 1,103.96. Meets.
- **The strictest pairing:** O2's p99 2.66 against R1's 3.06 (0.87x), and O2's p99.9 3.43 against R1's 1,049.62. Meets.
- **Pooled:** p50 1.82 against 1.22 (1.49x, the accepted cost); p99 2.59 against 3.09 (0.84x); p99.9 3.35 against 1,072.19.

**The p99 margin still depends on the release's cliff, as in AR.**
- 0.66-0.67% of the release's reads took over 100 ms, so its p99 sits just below them. Its p99.5 is already 793-810 ms.
- **New here, the PINGs:** the release blocks Redis's main thread at every write. In each release run, 998 of about 10,500 PINGs took over 100 ms, about one per write; PING p99 1,031 / 1,081 ms, max 1,190 / 1,328 ms. Ours: PING p99 0.56 / 0.88 ms, max 1.60 / 2.19 ms, none over 10 ms.
- **The release's reader spent most of the load waiting.** Its reads over 100 ms add up to 870 s of R1's 1,053 s load and 895 s of R2's 1,079 s (83%). It made its other ~149,000 reads in the gaps between writes. Ours' reader spent no time in reads over 100 ms.
- **When the reader lands behind writes more often, the release's p99 jumps to about 1 s.** In the big-write load below, with PL9's clients N and O also writing, the release's reader managed 8,925 reads in 1,095 s, 18% of them over 100 ms: p99 1,119.93 ms against ours' 2.88.

## Setup

- **VM:** `lab-ar2-arm`, t2a-standard-16 (16 Ampere Altra cores) in us-central1-a.
  - debian-12-arm64, 100 GB disk, network `gh-runner`;
  - `--max-run-duration 6h` with termination action DELETE, and the lab ssh key in its metadata (`spike/ar2/create.sh`).
  - Set up by `spike/ar2/setup.sh` (B0's `setup.sh`: Debian `redis-server` 7.0.15, clang-23, rustc 1.100, the venv with numpy, redis and psutil). SIFT1M from the public `sift.tar.gz`, turned into B0's npy files and MF's 1,000-row UNWIND texts, as AR did.
- **Toolchain:** the same as AR's. clang-23 package `1:23.1.8~++20261201073712+07d1eed783f3-1~exp1~20261201193723.106` in both setup logs (`spike/ar/out/setup.log.gz`, `spike/ar2/out/setup.log.gz`); rustc 1.100.0 (`spike/ar2/out/toolchain.txt`).
- **Builds:** release profile, each from `git archive` plus the same `deps/` (`spike/ar2/build.sh`).
  - **ours:** `git archive d264fa4f9`, with `spike/` left out of the archive. `spike/` holds 535 MB of earlier run outputs and is no build input: the workspace members are `graph`, `fuzz`, `runtime-fuzz-target` and `fuzz-support`, and no `.rs` or `.toml` file names it. Built in 406 s.
  - **rel:** tag v6.2.1, commit `617955cf6607`, built in 130 s. Its gitlinks for GraphBLAS, LAGraph and RediSearch and its `deps/native-deps.lock` are the same as `d264fa4f9`'s.
  - **sha256** (`spike/ar2/out/so.sha256`): ours `8ae9d52c43479daa705866b14254c716d2952ca5e8c06f7b8fb171e9cc35ca0e`, rel `dd5c76a778fea2f67d176413f6bb2730052d979bc3edf990ab2cb28a4d2a7dc7`.
  - **Ours has the new code:** its `.so` holds the strings `inline_none` and `precommit`, the release's does not (`spike/ar2/out/so.strings`). Every ours run logged `precommit` and `precommit_none` decision rows.
- **Servers:** one at a time, each with `THREAD_COUNT 16` (confirmed by `GRAPH.CONFIG GET` in each `start` row of `rows.jsonl`).
  - **rel:** `INDEX_WORKER_THREADS 0`, confirmed by `GRAPH.CONFIG GET`, and no `FALKORDB_` environment (the `env` of its `start` rows is empty).
  - **ours:** PL10's arm R environment with 4 merge threads: AR's mode-5 env, `FALKORDB_VECTOR_W_PER_COMMIT=1`, `FALKORDB_VECTOR_MERGE_THREADS=4`, `FALKORDB_VECTOR_PL_FOLDERS=1`, `FALKORDB_VECTOR_W_MAX=50000`, `FALKORDB_VECTOR_PACE_MAXWAIT_MS=250`, `FALKORDB_VECTOR_PRECOMMIT=1`, plus `INDEX_BUILD_THREAD_COUNT 2`. `GRAPH.DEBUG VMERGE THREADS 4` returned `[4, 1, 50]`.
- **Index:** M 32, efConstruction 200, euclidean, efRuntime 1, so ef = k (B0's convention).
- **Main load (AR's):** 1M SIFT by 1,000 writes of UNWIND 1,000 at full speed from one writer; one reader at KNN k 40 back to back; a PING every 100 ms (PL10's pinger). Then 30 s more of reads, then recall and idle latency at ef 10 / 40 / 100 with all 10,000 queries.
- **Big-write load (PL9's), once per engine:** 300 writes of 1,000, one of 100,000, 300 of 1,000, one of 100,000, 200 of 1,000, at full speed; the reader and PING as above; PL9's N (`CREATE (:Other {i: $i})` to the vector graph every 20 ms) and O (the same to a second graph). Recall reads `node.i` there, as PL9 did.
- **Order:** smoke runs first (Os, OBs, Rs, RBs: 30 writes of AR's load, or 20 + one of 10,000 + 20; 17:00-17:04 IST; rows in `spike/ar2/out/smoke_rows.jsonl`). Then one runner: R1 17:05, O1 17:24, R2 17:31, O2 17:50, OB 17:58, RB 18:06, done 18:25 IST (`spike/ar2/out/status`).
- **Scripts:** `spike/ar2/ar2.py` (AR's driver with the above), `run.sh`, `table.py`; `create.sh`, `setup.sh`, `build.sh`, `delete.sh`; `vm.sh`, `up.sh`, `down.sh`.

## The table (source `spike/ar2/out/table.out`)

| | R1: v6.2.1, 0 workers | O1: ours | R2: v6.2.1, repeat | O2: ours, repeat | OB: ours, big-write load | RB: v6.2.1, big-write load |
|---|---|---|---|---|---|---|
| vector writes, p50 / p99 / p99.9 / max ms (n) | 1,088.3 / 1,359.0 / 1,389.2 / 1,399.9 (1,000) | 295.4 / 484.7 / 494.8 / 497.7 (1,000) | 1,105.7 / 1,423.4 / 1,485.6 / 1,512.8 (1,000) | 321.3 / 501.7 / 535.0 / 537.7 (1,000) | 386.8 / 504.5 / 41,448.9 / 42,354.8 (802) | 1,119.7 / 1,397.6 / 113,629.0 / 119,351.0 (802) |
| writes of 1,000 in the big-write load | – | – | – | – | 386.2 / 503.8 / 512.9 / 517.1 (800) | 1,119.4 / 1,389.0 / 1,443.3 / 1,481.2 (800) |
| writes of 100,000 | – | – | – | – | 42.35 s, 41.22 s | 112.21 s, 119.35 s |
| load time, s (vectors/s) | 1,053.4 (949) | 314.3 (3,182) | 1,079.0 (927) | 334.7 (2,988) | 382.0 (2,618) | 1,095.0 (913) |
| ours' waits before commit: count; total; max | – | 699; 75.79 s; 250 ms | – | 748; 95.62 s; 250 ms | 554; 106.94 s; 250 ms | – |
| of them: ran to the deadline / ended early | – | 692 / 7 | – | 744 / 4 | 553 / 1 | – |
| decisions with no wait (`precommit_none`) / inline (`inline_none`) | – | 301 / 0 | – | 252 / 0 | 248 / 0 | – |
| waits with the GIL held (row `gil`; `pc_gil`) | – | 0; 0 | – | 0; 0 | 0; 0 | – |
| `VSTATS` at the end | – | decisions 1,000, waited 699, early 7, 75.79 s, max 250 ms | – | decisions 1,000, waited 748, early 4, 95.62 s, max 250 ms | decisions 802, waited 554, early 1, 106.94 s, max 250 ms | – |
| reads during the load, p50 / p99 / p99.9 / max ms (reads) | 1.21 / 3.06 / 1,049.62 / 1,214.44 (150,403) | 1.76 / 2.46 / 3.25 / 25.76 (180,688) | 1.23 / 3.12 / 1,103.96 / 1,331.55 (148,390) | 1.89 / 2.66 / 3.43 / 23.74 (179,546) | 1.77 / 2.88 / 3.75 / 49.14 (216,331) | 1.40 / 1,119.93 / 1,237.20 / 101,763.47 (8,925) |
| reads over 10 / 100 / 1,000 ms | 1,001 / 999 / 290 | 8 / 0 / 0 | 1,001 / 999 / 353 | 20 / 0 / 0 | 19 / 0 / 0 | 1,634 / 1,603 / 338 |
| the reader's time in reads over 100 ms | 870 s (83% of the load) | 0 | 895 s (83%) | 0 | 0 | 1,077 s (98%) |
| reader errors | 0 | 0 | 0 | 0 | 0 | 0 |
| graphs per read during the load: mean; median, p99, max | 1 | 3.41; 3, 4, 4 | 1 | 3.43; 3, 4, 5 | 2.97; 3, 5, 5 | 1 |
| backlog (not in main): peak, 1 s samples | – | 88,000 | – | 93,000 | 141,000 | – |
| 1 s samples over the cap, max(10% of main, 65,536) | – | 2 s | – | 24 s | 142 s (47 s and 59 s in a row after big writes 1 and 2) | – |
| last write → one graph, s | 0 (inline) | 21.9 | 0 (inline) | 23.3 | 24.7 | 0 (inline) |
| merges: count; vectors p50, max | – | 62; 6,500, 47,000 | – | 57; 8,000, 48,000 | 55; 6,000, 50,000 | – |
| PING during the load, p50 / p99 / p99.9 / max ms (n) | 0.14 / 1,031.26 / 1,144.95 / 1,189.95 (10,527) | 0.28 / 0.56 / 1.55 / 1.60 (3,144) | 0.13 / 1,081.15 / 1,197.47 / 1,328.22 (10,782) | 0.29 / 0.88 / 1.69 / 2.19 (3,348) | 0.26 / 0.97 / 1.83 / 1.96 (3,821) | 0.16 / 1,058.22 / 1,175.61 / 101,716.28 (10,950) |
| PINGs over 10 / 100 ms | 999 / 998 | 0 / 0 | 999 / 998 | 0 / 0 | 0 / 0 | 801 / 800 |
| N (no vector, same graph): p50 / p99 / max ms (n) | – | – | – | – | 0.5 / 304.0 / 24,930.4 (19,089) | 169.0 / 1,209.5 / 102,891.6 (1,643) |
| O (no vector, second graph): p50 / p99 / max ms (n) | – | – | – | – | 0.6 / 1.8 / 62.5 (19,104) | 0.5 / 853.6 / 101,756.3 (54,692) |
| reads in the 30 s after the last write, p50 / p99 / p99.9 / max ms | 1.24 / 1.68 / 2.65 / 2.85 | 1.52 / 2.58 / 3.13 / 15.36 | 1.26 / 2.12 / 2.70 / 3.23 | 1.64 / 2.73 / 3.43 / 15.07 | 1.66 / 2.88 / 3.41 / 15.04 | 1.27 / 1.87 / 2.88 / 23.15 |
| count(n) after | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 at ef 10 / 40 / 100 | .7769 / .9594 / .9921 | .8351 / .9759 / .9963 | .7769 / .9594 / .9921 | .8357 / .9758 / .9960 | .8350 / .9754 / .9960 | .7769 / .9594 / .9921 |
| RSS peak, MiB | 2,500 | 2,029 | 2,484 | 2,011 | 4,405 | 4,725 |
| load average (1 min), 1 s samples during the load | 1.0-1.4 | 0.9-4.6 | 1.0-1.5 | 0.9-5.1 | 1.7-5.0 | 1.0-1.5 |

**How to read the table:**
- **Reads during the load** are the reads sent from the writer's start to its end, without errors, as AR counted them. The release's first reads, before its first commit, return no rows and are counted (385-388 per run; ours 524-526), as in AR.
- **Waits** are the `wait` rows of `GRAPH.DEBUG VFOLDLOG`, one per write with vector entries (`graph/src/index/falkordb/vector.rs:1167-1178` at `d264fa4f9`): `precommit` ran to its deadline, `precommit_early` was ended by a publish, `precommit_none` did not wait. The deadline is the wait the backlog level sets, at most 250 ms. The `VSTATS` `pc_` counters agree with the rows in every run.
- **Graphs per read** is the `pl_qg` histogram between `VSTATS` at the writer's start and at its end. The release searches one index.
- **Backlog** is `fc_unfolded_vecs` in the 1 s samples, against the cap max(10% of `mw_main_live`, 65,536), as PL9 and PL10 counted it.
- **The reader's time in reads over 100 ms** is the sum of those reads' latencies over the load's length.

## Notes

**The wait works as a pacer on ARM.**
- 699 and 748 of the 1,000 writes had their level above S (half the cap), so they waited. 7 and 63 were at or over the cap, which sets the full 250 ms. The mean wait was 108 and 128 ms (`O1.folds.jsonl.gz`, `O2.folds.jsonl.gz`).
- In all, ours waited 76 and 96 s per run. That is about what AR's old cap made the writer wait (76.5 and 89.3 s), but now in steps of at most 250 ms instead of 19-20 waits of up to 8.3-9.6 s. The load took 314 / 335 s, as in AR (317 / 330 s).
- The backlog stayed near the cap: peak 88,000 / 93,000, over it 2 s in O1 and 24 s in O2. Why the two runs differ that much is not traced.
- A read searched at most 4-5 graphs (AR's old cap: p99 8, max 10-13).

**No wait held the GIL,** in 2,802 decisions over the three ours runs: every row has `gil` 0 and `pc_gil` is 0. There were no inline decisions: no replica, MULTI/EXEC or AOF load ran.

**Where ours' write time goes,** from the `wq` rows (PL9's server-side split):
- From the write's dequeue to the end of its publish: p50 124 / 149 ms, of which the work without the wait is p50 66 / 67 ms and p99 84 / 83 ms.
- The client sees about 171-172 ms more at p50. That part comes before the write reaches the graph's write queue. It scales with the text: about 17 s for a 100,000-vector write (client 42.35 s against 24.93 s from dequeue to publish). Which step it is, is not traced. It does not block the main thread: no PING took over 10 ms in any ours run.

**The release blocks the main thread at every write.** Each release run has 998 PINGs over 100 ms, about one per write, and the long PINGs are as long as a write: PING p99 1,031-1,081 ms against write p50 1,088-1,106. The cause is not traced in v6.2.1's code here. PL10 saw the same in today's engine at 0 workers: a locked writer holds the GIL from its first mutation (`.handover/spikes/PL10.md`, arm T).

**The big-write load, once per engine.**
- **Ours (OB):**
  - the 1,000-vector writes: p50 386, p99 504, max 517 ms;
  - each 100,000-vector write took 42.35 and 41.22 s at the client: 24.93 and 23.81 s from dequeue to publish, of which the apply used 23.5 and 22.3 s of CPU and the wait 0.25 s (the level was over the cap; `OB.mw.writes.json`, `OB.folds.jsonl.gz`);
  - N, on the vector graph, waits behind a big write in that graph's write queue: max 24.9 s, 515 N writes over 100 ms. O, on another graph, is unaffected: p99 1.8, max 62.5 ms;
  - reads unaffected: p99 2.88, p99.9 3.75, max 49 ms, at most 5 graphs;
  - the backlog was over the cap 142 s, 47 s and 59 s in a row after the two big writes. On the Mac, PL9's C had 12-13 s and 7-8 s with 2 merge threads. The ARM merger is slower (PL9's figure: about 2.4x), and this did not reach the reads. The split is not measured.
- **The release (RB):**
  - each big write took 112 and 119 s, and blocked the main thread for that long: PING max 101.7 s, O on the other graph max 101.8 s;
  - the 1,000-vector writes: p50 1,119, p99 1,389 ms;
  - all vector writes: p99 1,398 against ours' 505 (0.36x), p99.9 113,629 against 41,449 (0.36x).

**Recall and idle latency (after the load, 10,000 queries, one client):**

| ef | recall R1 / R2 | recall O1 / O2 | idle p50 / p99 ms: R1 | R2 | O1 | O2 |
|---|---|---|---|---|---|---|
| 10 | .7769 / .7769 | .8351 / .8357 | 0.78 / 1.02 | 0.84 / 1.48 | 0.78 / 1.03 | 0.87 / 1.21 |
| 40 | .9594 / .9594 | .9759 / .9758 | 1.22 / 1.63 | 1.28 / 1.68 | 1.27 / 1.67 | 1.34 / 1.74 |
| 100 | .9921 / .9921 | .9963 / .9960 | 2.03 / 2.97 | 2.04 / 2.92 | 2.15 / 2.99 | 2.25 / 3.04 |

- The same pattern as AR: at the same ef ours has the higher recall, so the read comparison during the load, both at ef 40, gives the release the easier setting (.9594 against .976).
- The release's recall is identical to AR's in all runs; ours' is within .001 of AR's.

## What this does not establish

- **One ARM type** (t2a, Ampere Altra), two runs per engine in the main load and one per engine in the big-write load.
- **The 1.1x write margin.** Two runs per side cannot settle a margin near 1.1x when the runs differ by 3.5-4.7% at p99. It does not need to here: ours is at 0.35-0.37x in every pairing.
- **One reader and one writer** in the main load. The release's p99 margin depends on how often reads land behind a write. With more readers, or a reader that waits behind writes more often, the release's p99 rises toward 1 s (RB: 1,120 ms); ours' was not measured that way.
- **No replica, MULTI/EXEC or AOF load:** the inline rule (`inline_none`) did not run. PL10 covers it on the Mac.
- **No deletes or updates under load.**
- **Equal-recall latency during the load** was not measured. Both engines ran at ef 40, where ours has the higher recall.
- **Not traced:** the ~170 ms of ours' write latency before the write queue; the release's main-thread block (only the PINGs show it); why O2's backlog was over the cap 24 s against O1's 2 s; and the ARM merger's share of OB's 142 s over the cap.
- **The big-write load ran once per engine,** with 4 merge threads (PL9 and PL10 used 2 on the Mac).

## The VM's deletion

`spike/ar2/delete.sh` at 18:26:32 IST deleted `lab-ar2-arm`, after every output was copied back and checked by sha256. A filtered `gcloud compute instances list --filter=name=lab-ar2-arm` afterwards returns no instance (`spike/ar2/out/delete.log`). No `gce-gh-*` instance was touched. No project number appears in any output: every gcloud line went through a filter, and the logs show `projects/<p>`.

## Commits

On `spike/vector-engine`, not pushed:
- `a5e23cc8f`: `spike/ar2/`: the driver `ar2.py`, `run.sh`, `table.py`, and the VM scripts.
- `efce018df`: the outputs in `spike/ar2/out/`, force-added because `.gitignore` excludes `out` (the large files gzipped), and this report.
- The next commit adds only this list and the end time.

Report finished 18:29 IST.
