# ST (#4030): the server stalls of 0.3-0.5 s

Started 17:13 IST on 12-12 (by `date`), on the Mac; approved earlier on 12-12. Runs from 17:22 to 18:04. Report finished 18:06 IST.

**Why.** In the write-pipeline loads on the Mac, a few vector writes took far longer than usual with no wait involved: PL9's C2 had a write of 1,000 vectors that took 515 ms on the server with no wait of its own, and the write behind it (client N) waited 510 ms (`.handover/spikes/PL9.md`); PL8's G2 had a 705 ms write, 450 ms of it untraced (`.handover/spikes/PL8.md`). Which thread stalls, in what code, how often, and who sees it?

## Bottom line

**The stall is not in the engine's code. It is the operating system not running the server's threads: the stalled writer is runnable but off its CPU, and the whole process gets about 40% less CPU in that second. It is not the drop of an old index version: every drop was timed, and the longest on a writer took 5.4 ms.** Reproduced at full size once in 13 runs on this Mac (S3: two writes back to back, 97.5 ms and 293.7 ms, the writer off its CPU 60 ms and 245 ms of them).

- **Which thread, and what it was doing.**
  - S3's stalled writer used 49 ms of CPU in a 294 ms write. All of it fell in the execution phase (dequeue to `finish_write`): the GIL wait, the publish, the rebase, the commit and the drops took under 0.1 ms together (its `wq` row).
  - The 97.5 ms write before it: 37 ms of CPU, the same phase.
  - Not a lock: in the one off-CPU episode the thread-state probe caught (A2, a write of 72.7 ms with 41.5 ms off its CPU), the writer was in Mach state 1 (running or runnable) at every 5 ms snapshot, never 3 (waiting) or 4 (uninterruptible), and it got 0.6-2.8 ms of CPU per 8 ms.
- **The whole process slows, not only the writer.**
  - The process's CPU in the second of the stall: 2.36 cores, against 3.9-4.3 in the seconds around it (S3's 1 s samples). PL9's C2 shows the same: 1.89 cores against 3.1-3.3 (`spike/pl9/out/C2.samples.json`).
  - During S3's stall: a write of N (no vector, normally 0.1 ms) took 9.6 ms with 0.12 ms of CPU; the merge running then took 2.74 s against 1.45-2.29 s for its neighbours; reads reached 15.7 ms; PINGs 5.3 ms.
  - During PL9's C2 stall: O's writes (another graph) ran 0.05-0.2 ms on the server but took 6-23 ms at the client; reads took 24-55 ms; the merge's walk took 168 ms against about 11.
- **What else ran.** At the A2 episode (17:42:21), `top` showed 48 processes running system-wide. Over the 1,535 s `top` logged (S4 to S8), the median was 4 and the 95th percentile 5; only one other second had over 12 (55 at 17:39:48, in S4's settle, after its writes). `contactsd` (31-49%), `AddressBookSourceSync`, `Mail`, `trustd` and an iCloud agent were busy that second and the next. Four smaller bursts (11-12 running) came with no writer off its CPU. The S3 stall came before `top` logging started.
- **How often.**
  - Writes of 1,000 vectors whose writer was off its CPU over 40 ms: S3 2, A2 1, none in the other 11 runs; over 10 ms: 7, all in the first six runs (17:23-17:43), none in the last seven (17:43-18:04). A write over 150 ms with no wait: 1 (S3's 294 ms) in 13 runs of 800 writes each.
  - In earlier spikes: 1 in PL9's 4 runs, 1 in PL8's 6, 0 in PL10's 2.
  - A normal write is on its CPU: over a whole run, the writer was off its CPU 6-29 ms in all, against 109 ms in A2 and 414 ms in S3.
- **Who sees it:** the writer and every write queued behind it (N), the reads, the merger and the folder. The main thread mostly not: PINGs up to 5.3 ms during S3's stall, 3.4 ms during PL9's.
- **The drop of an old version: measured, and not the cause.**
  - An old main of 0.7-1M entries takes 3-5 ms to drop (thread CPU equal to the wall time). The drop lands wherever the last reference is: on a reader about half the time, on the writer the other half, and then inside its rebase, under the GIL (p99 1.4-1.8 ms, max 3.4-5.4 ms of the writer's publish).
  - Drops of 0.6-1M entries: median 3.0-3.4 ms per run. In 7 of 13 runs one of them, always main at 655,000-657,000 entries, took 13.6-61.3 ms (mostly CPU; in S1 it came during the second big write). Never near 0.3 s.
  - The switch `FALKORDB_ST_ASYNC_DROP=1` (A1, A2) hands those drops to a background thread. It takes the drop out of the writer's publish: hold p99 0.15 / 0.20 ms against 1.08-1.98 in the S and Q runs; rebase max 0.10 / 0.18 ms against 3.3-5.4 in the S and Q runs. Nothing else in the table moves. A2 still had an off-CPU episode (41.5 ms), so the switch does not remove the stalls, as expected once the drops measured 5 ms.
- **The switch for the cause found:** `FALKORDB_ST_QOS=1` asks macOS to run the writer, reader, merger and folder threads at the user-interactive QoS class. Q1-Q3 had no write off its CPU over 10 ms, and nothing in the table moved. **But neither did the S runs interleaved with them (S5-S8: none either): the stalls stopped in all runs after 17:43, so the switch was never tested against a stall. Not established.**

## The table

| | S1 | S2 | S3 | A1 | S4 | A2 | S5 | Q1 | S6 | Q2 | S7 | Q3 | S8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| switch | off | off | off | drop | off | drop | off | QoS | off | QoS | off | QoS | off |
| writes of 1,000: run less wait, p50 / p99 / max ms | 26.88 / 33.08 / 47.9 | 27.68 / 33.31 / 49.6 | 27.97 / 42.44 / 293.7 | 27.97 / 33.88 / 48.3 | 27.55 / 34.35 / 50.4 | 28.11 / 44.34 / 72.7 | 27.95 / 35.26 / 48.7 | 27.57 / 34.6 / 56.5 | 27.69 / 35.7 / 47.9 | 27.45 / 35.08 / 49.6 | 27.26 / 33.73 / 46.8 | 27.0 / 34.33 / 51.4 | 26.97 / 32.82 / 48.6 |
| writes over 150 ms (no wait) | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writer off its CPU in a write: >10 ms / >40 ms, longest ms | 1 / 0, 15.8 | 1 / 0, 18.3 | 3 / 2, 244.8 | 0 / 0, 2.7 | 1 / 0, 15.4 | 1 / 1, 41.5 | 0 / 0, 2.7 | 0 / 0, 0.7 | 0 / 0, 8.8 | 0 / 0, 2.0 | 0 / 0, 0.9 | 0 / 0, 1.7 | 0 / 0, 1.5 |
| writer off its CPU, all writes of 1,000, ms | 26 | 23 | 414 | 11 | 29 | 109 | 18 | 6 | 20 | 13 | 9 | 11 | 8 |
| writes of 1,000, client: p50 / p99 / max ms | 105.89 / 351.87 / 369.56 | 109.61 / 352.48 / 361.86 | 114.51 / 358.24 / 422.06 | 109.71 / 349.92 / 361.27 | 109.88 / 360.5 / 366.46 | 126.33 / 357.34 / 369.29 | 111.96 / 355.59 / 370.31 | 112.91 / 356.2 / 374.24 | 110.9 / 356.48 / 370.12 | 108.04 / 354.21 / 386.42 | 109.47 / 354.35 / 368.88 | 109.64 / 356.14 / 384.98 | 107.75 / 356.37 / 367.43 |
| reads: p99 / p99.9 / max ms (>10 ms) | 0.94 / 1.24 / 38.84 (9) | 0.94 / 1.26 / 59.32 (4) | 0.97 / 1.89 / 76.87 (60) | 0.95 / 1.28 / 42.13 (8) | 0.93 / 1.25 / 37.08 (4) | 0.97 / 1.95 / 55.79 (13) | 0.94 / 1.28 / 75.1 (8) | 0.92 / 1.21 / 28.42 (12) | 0.93 / 1.26 / 40.69 (9) | 0.94 / 1.28 / 16.83 (6) | 0.93 / 1.23 / 24.33 (6) | 0.93 / 1.24 / 32.29 (7) | 0.94 / 1.27 / 100.38 (5) |
| PING: p99 / max ms | 0.23 / 4.51 | 0.22 / 11.51 | 0.46 / 33.75 | 0.26 / 37.17 | 0.2 / 2.78 | 0.44 / 4.97 | 0.23 / 2.55 | 0.23 / 3.12 | 0.23 / 10.22 | 0.22 / 3.31 | 0.25 / 2.9 | 0.23 / 2.66 | 0.25 / 98.43 |
| N: p99 / max ms | 255.75 / 12939.34 | 255.55 / 12953.67 | 254.13 / 13128.74 | 256.26 / 6855.76 | 258.81 / 6747.46 | 254.44 / 6840.39 | 215.68 / 13852.18 | 209.06 / 13343.9 | 254.95 / 13058.51 | 259.08 / 6758.87 | 257.07 / 6690.2 | 257.96 / 13032.83 | 257.95 / 6644.07 |
| writer's publish under the GIL (hold): p99 / max ms | 1.79 / 5.43 | 1.08 / 3.46 | 1.78 / 25.11 | 0.15 / 1.02 | 1.42 / 3.4 | 0.2 / 1.1 | 1.57 / 22.63 | 1.67 / 27.31 | 1.52 / 4.95 | 1.98 / 3.46 | 1.9 / 4.68 | 1.41 / 25.5 | 1.39 / 3.36 |
| writer's rebase: p99 / max ms | 1.76 / 5.38 | 0.75 / 3.42 | 1.72 / 4.37 | 0.04 / 0.1 | 1.4 / 3.37 | 0.04 / 0.18 | 1.5 / 3.87 | 1.59 / 3.6 | 1.45 / 3.36 | 1.93 / 3.42 | 1.85 / 4.65 | 0.67 / 4.45 | 1.37 / 3.32 |
| vector-graph drops on the writer, per write: p99 / max ms | 1.76 / 5.37 | 0.75 / 3.41 | 1.71 / 4.37 | 0.03 / 0.09 | 1.4 / 3.36 | 0.03 / 0.17 | 1.49 / 3.86 | 1.58 / 3.58 | 1.44 / 3.34 | 1.92 / 3.41 | 1.84 / 4.64 | 0.66 / 4.44 | 1.36 / 3.31 |
| largest drop: role, ms (CPU ms), slots | reader, 61.3 (47.7), 657000 | reader, 16.6 (14.9), 655000 | reader, 31.5 (27.8), 657000 | bgdrop, 52.4 (47.2), 656000 | reader, 7.0 (7.0), 800000 | bgdrop, 8.7 (5.7), 274000 | reader, 46.8 (27.8), 655000 | reader, 38.8 (25.0), 655000 | reader, 10.1 (6.7), 258000 | reader, 6.3 (6.3), 655000 | reader, 5.5 (4.7), 655000 | reader, 13.6 (10.7), 655000 | reader, 4.8 (3.8), 654000 |
| merge publish: max ms; fold publish: max ms | 0.03; 0.03 | 0.03; 0.02 | 0.03; 0.05 | 0.04; 0.02 | 0.03; 0.02 | 0.03; 0.03 | 0.03; 0.04 | 0.03; 0.02 | 0.06; 0.02 | 0.02; 0.02 | 0.05; 0.02 | 0.02; 0.02 | 0.02; 0.02 |

**How to read the table:**
- **Run less wait:** the server's time for a write of 1,000 vectors, from dequeue to the end of its publish, less its planned pre-commit wait (`wq` rows).
- **Writer off its CPU:** that time less the writer thread's CPU over the write (`CLOCK_THREAD_CPUTIME_ID`). For a normal write it is under a millisecond.
- **Hold:** the writer's publish under the GIL; **rebase** is inside it; **drops on the writer** are the vector-graph drops it paid for during the write.
- **Largest drop:** the longest `stdrop` row of the run, on any thread.
- Big writes (100,000) are not in the write rows.

## Each stall, with its evidence

### S3, 17:29:42.33 to .85 (two writes, 0.52 s in all)

| | write 1 | write 2 |
|---|---|---|
| run (no planned wait) | 97.5 ms | 293.7 ms |
| writer thread CPU | 37.2 ms | 49.0 ms |
| execution phase (dequeue to `finish_write`) | 95.4 ms | 292.9 ms |
| session begin / GIL wait / publish hold / drops | 0.0 / 0.0 / 0.5 / 0 ms | 0.0 / 0.0 / 0.05 / 0.001 ms |
| process: minor / major faults over the write | 78 / 0 | 111 / 0 |

- Between them, a write of N (`CREATE (:Other)`) took 9.6 ms with 0.12 ms of CPU.
- The process got 2.36 cores in that second (3.91, 4.04, 4.08, 4.04, 4.29 in the five before; 3.70, 3.66, 4.17 after). Load average 5.1-5.3.
- The merge running then (main at 178,000) took 2,740 ms: search 2,038, back-edges 617. Its neighbours took 1,451 ms (166,000) and 2,290 ms (193,000).
- The watchdog's sample began too late: the threshold was 150 ms then, so it began about 260 ms into write 2, and the writer appears in it only after its stall (16 of 649 samples in `execute_query`). From S4 on the threshold was 70 ms, with the thread-state probe from 50 ms.

### A2, 17:42:21.52 (one write, 72.7 ms)

- Run 72.7 ms after its planned wait of 104 ms; writer CPU 31.3 ms; the execution phase 72.2 ms.
- The probe's three snapshots, 53-69 ms into the write: the writer in state 1 (running or runnable) each time; 5-6 of the process's threads runnable and 166-167 waiting, none uninterruptible.
- Between snapshots: 8.3 ms of wall time gave the writer 2.8 ms of CPU, then 7.8 ms gave it 0.6 ms. The whole process got 12.3 and 12.1 ms of CPU in those intervals, 1.5 cores.
- `top`, that second: 48 processes running system-wide; `contactsd` 31%, `AddressBookSourceSync` 15%, then `contactsd` 49% the next second. The server's own CPU fell from 443% to 358-364%.

### PL9's C2, 6.3 s into its load (reread from its outputs)

- The write ran 515 ms with no wait. It is the only one of PL9's that did; its row has no CPU field (the trace did not exist then).
- The process got 1.89 cores in that second, against 3.13-3.29 in the four before (`C2.samples.json`).
- O's writes, on another graph, ran 0.05-0.2 ms on the server but took 6.7, 23.2, 7.6, 11.1, 22.1, 15.8 ms at the client during it: the time was outside the write, in getting the reply out.
- Reads took 24-55 ms; the merge before it took 633 ms against about 300 (walk 168 ms against 11).
- The merger's "min" hold of 337 ms ending 1.7 ms before the write's commit is a consequence, not a cause: that row means the merger was idle, waiting for input that the stalled writer had not committed (`vector.rs`, `HOLD_MIN_SINCE`: "the merger is free with a ready head below the minimum").

## What was run

- **Load:** PL9's arm C, master only, one server at a time (PL9's C showed the stall; PL10's R master did not): 1M SIFT in 300 writes of UNWIND 1,000, one of 100,000, 300 of 1,000, one of 100,000, 200 of 1,000; one reader at KNN k 40; a PING every 100 ms; N (`CREATE (:Other)` to `mw` every 20 ms) and O (the same to `o`). Mode 5, 2 merge threads, W_MAX 50,000, MAXWAIT 250, `FALKORDB_VECTOR_PRECOMMIT=1`.
- **Changed from PL9's driver:** no recall (not this spike's question), a 10 s settle instead of 30, the one-graph wait capped at 60 s, ports 26391-26399 and 26491-26504.
- **Order:** S1, S2, S3, A1 (build 1, watchdog at 150 ms); S4, A2, S5 (build 2: the thread-state probe from 50 ms, watchdog at 70 ms); Q1, S6, Q2, S7, Q3, S8 (build 3: the QoS switch). A first S4 was stopped 30 s in, to rebuild with the probe (its outputs in `out/discarded_S4/`). The smoke of build 2 (`spike/st/smoke2/`, 17:40:02-17:40:33) ran beside A2's first 30 s, on another port; A2's episode came at 17:42:21, after it.
- **Builds:** release, `cargo +1.100.0 build --release`, each copied to the scratchpad and loaded from there:
  - build 1 `de03f006…`, build 2 `2b931808…`, build 3 `397c7737…` (`spike/st/logs/so_sha256.txt`);
  - each holds its new strings (`grep -c -a -F`): build 1 `stdrop`, `stsample`, `FALKORDB_ST_ASYNC_DROP`; build 2 also `ststate`, `FALKORDB_ST_STATES_MS`; build 3 also `FALKORDB_ST_QOS`. And each run logged the rows of its build (`stdrop`, `ststate` in the smoke of build 2).
  - Builds 2 and 3 only add code that is off unless its env is set, so S runs on builds 1-3 run the same code.
- **Memory:** the driver's sampler kills the server past 12 GB RSS (PL9's); peak 5.3-6.1 GB per run (the `stop` rows). Not tripped.
- **Load average** every 10 s in `out/load.log`: 2.5-6.2 (1 min) over the runs. `top` every second from S4 on (`out/top.log.gz`).

## The trace (spike-only, `FALKORDB_ST=1`)

- **`stdrop` rows:** `VectorIndex` (main, P, a sealed or frozen graph, W) has a `Drop` (`graph/src/index/falkordb/vector.rs`, after `pub struct VectorIndex`). It times the drop of the records, ghosts, in-degree and degree pages and the dead set, and logs a row for every drop that took over 1 ms or whose records were its own with 10,000 entries or more: thread, role (writer, reader, merger, folder, bgdrop), time, thread CPU, entries, own.
- **`wq` rows,** new fields per queued write: thread CPU over the run; the process's minor and major faults and context switches over it; session begin; the GIL wait and the hold of the publish (`src/query_session.rs`, `publish_concurrent`); the rebase, the MvccGraph prepare, publish and merge start, the commit and the replicate (`src/graph_core.rs` `commit_and_replicate`, `graph/src/graph/mvcc_graph.rs` `commit`); `finish_write`'s entry and exit; vector drops on the thread; stale reruns.
- **The watchdog** (`st::start_watchdog`): per writer thread, the start of the current small write (under 4 MB of query), paused during the planned pre-commit wait. Past `FALKORDB_ST_SAMPLE_MS` it runs `/usr/bin/sample <pid> 1 1` (one per write, at most 12 per run), and past `FALKORDB_ST_STATES_MS` it snapshots every thread's Mach run state and CPU every 5 ms (`ststate` rows, `task_threads` and `thread_info`).
- **The switches:** `FALKORDB_ST_ASYNC_DROP=1` (A) and `FALKORDB_ST_QOS=1` (Q, `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)` the first time a thread takes a role).
- Analysis: `spike/st/stalls.py`, `states.py`, `table.py`, `sample_thread.py`.

## What is not established

- **One full-size stall in 13 runs.** The cause rests on S3's stall (writer off its CPU, the process's CPU down), PL9's C2 (the process's CPU down, the same pattern in O and the reads), and one 41.5 ms episode (A2) where the probe and `top` were on. The probe never ran during a stall over 0.1 s.
- **Why macOS left runnable threads waiting** with 47-58% of the machine idle on `top`'s 1 s average: not measured. A burst of 48 runnable processes, some at higher priority, or the scheduler's decay of CPU-heavy threads' priority, would do it; `powermetrics` and the scheduler's trace need root, so per-core use and run-queue latency were not recorded.
- **S3's stall had no `top`** and no probe (build 1). That `contactsd` and the others were busy then is not known; S3's link to a burst is by the pattern only.
- **PL8's 705 ms write** was not reread: PL8 logged no per-write server rows.
- **A main-thread stall in S8:** a PING of 98.4 ms and a read of 100.4 ms at 18:03:28.84, during the second big write, with no writer off its CPU. `top` that second: 22% system CPU on the machine (about 4% usual), 15% user. Not traced.
- **Writes off their CPU 15-18 ms** (S1, S2, S4, one each, about 40 ms writes): the same signature at a smaller size; no probe snapshot or burst in `top` for them (S4's came with 3 running).
- **The QoS switch** ran three times, interleaved with S6-S8, after the stalls had stopped in every arm (the last writer off its CPU over 10 ms was A2's, at 17:42). With no stall in its controls it shows only that it changes nothing else. Whether it removes the stalls is not established; the next test is the same pair at a time of day when the stalls come back, or with a synthetic burst (several CPU-bound processes started for 0.5 s every 10 s) in both arms.
- **Smaller findings, not traced:**
  - four writes of 1,000 held the GIL 22-27 ms in their publish, each right after a full 250 ms pre-commit wait (S3, S5, Q3: 22.6-25.5 ms in the replicate step, with no replica; Q1: 27.3 ms in MvccGraph's publish, which includes dropping the writer's handle on the old version), against 1.1-2.0 ms at p99;
  - the one slow drop of main at 655,000-657,000 entries (above): why that size, not traced;
  - the server holds 170 threads late in a run (`top`, A2), against about 80 early.
- **What would confirm it on ARM:** PL9's load on the t2a VM with this trace, and on Linux the stalled writer's run-queue wait from `/proc/self/task/<tid>/schedstat` (time waiting on a run queue) instead of Mach states. On a dedicated VM with no desktop daemons the prediction is no writer off its CPU over 40 ms.

## Commits

On `spike/vector-engine`, not pushed:
- `c6abc382d`: the trace (`stdrop` rows, the write phases, the watchdog sampler, thread roles), the drop switch, the driver, runner, stall analysis and sample extractor; build 1 is its source.
- `b47dec399`: the thread-state probe and the QoS switch, the arms and thresholds in the driver, `top` in the runner, the states, off-CPU and table scripts, and the sha256 of builds 1-3. Build 3 is its source; build 2 is the same without the QoS block.
- The next commit: the run outputs (`spike/st/out/`: rows, the table, per arm the fold logs with the `wq`, `stdrop` and `ststate` rows and the reader samples gzipped, PINGs, N and O, 1 s samples, merge logs, VSTATS; S3's stall sample; `top` and the load average; the stopped S4 in `out/discarded_S4/`), the two smokes, and this report. The one after it adds only its id here.
- The runs used copies of the driver in the scratchpad: S1-S3 the first version, A1 one with more arm names, S4-S5 and A2 one with the probe's env, Q1-S8 the committed one (checked with `cmp`).
