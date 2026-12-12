# PL9 (#4030): wait before commit

Ran 08:45 to 09:04 IST on 12-12, on the Mac; report finished 09:08. Approved at about 08:40 IST.

**Why.** The decided writer rule (PL7's B, at the door) makes every write to a graph with a native vector index wait, and its state is process-wide. The engineer decided a new rule on 12-12: C, "wait before commit". Only a write that added vector entries waits, after it ran and before its publish takes the GIL, for a time set by the backlog level alone. Does C keep the vector writes and the reads where PL8's G had them, while writes that touch no vector stop waiting for the pacer?

## Bottom line

**Yes. Under C, writes that touch no vector never waited (0 of about 8,450 per run), and the reads and the backlog are where D and PL8's G had them. Outside the big writes, N's p99 fell from 342 ms to 257-261 ms and its max from 446 to 285 ms. C's vector writes have a lower p99 than D's: 355-365 ms against 430-433.** Each arm ran twice, interleaved (D, C, D2, C2), and the two runs agree.

- **N (no vector, same graph), under C:** its own wait is 0 in every write. All its latency is time queued behind the one vector write ahead of it, and never longer than that write took. Outside the big writes: p99 257-261 ms, max 285 ms. Once (C2) it was 510 ms, behind a vector write that stalled 515 ms without waiting (below).
- **N under D:** it waits at the door itself: 303-309 waits, 51-53 s in all, max 251 ms. Outside the big writes: p99 342 ms, max 446-447 ms (its own wait plus one vector write).
- **N during a big write, both arms:** it queues behind the big write for that write's whole run, up to 14.1 s in C and 15.0 s in D. That is the graph's write queue, not the pacer, and C does not change it.
- **O (no vector, second graph):** not affected in either arm: p99 0.5-0.8 ms, max 17-37 ms, never queued, never waited.
- **Vector writes:**
  - all: p99 358-367 ms in C, 432-433 in D (PL8's G: 418);
  - the 50 after each big write: p99 360-378 ms in C, 358-443 in D (PL8's G: 417-587);
  - the big writes: 22.3-23.1 s in C (each with its own 250 ms wait), 14.8-24.1 s in D (PL8's G: 15.3-21.8). The spread is the planning swing that PL7 and PL8 saw (below), not the rule.
- **Reads:**
  - p99 over the load: 0.96-1.02 ms in C, 1.01-1.05 in D (PL8's G: 0.95-1.01);
  - in the 30 s after a big write: 0.99-1.13 ms in C, 1.03-1.13 in D (PL8's G: 0.95-1.56);
  - at most 5 graphs per read in every arm.
- **Backlog:**
  - over the cap after each big write: 12-13 s and 7-8 s in both arms, as in PL8's G;
  - peak: 123,000-124,000 in C, 120,000-121,000 in D (PL8's G: 118,000);
  - over the whole load: 28 s over the cap in C, 27 s in D (PL8's G: 23-25 s).
- **Surprising, in D (the decided rule):** most of the vector writes' pacing landed on N.
  - The pacer's state is process-wide. A door call is charged "the vectors written since the last call", whoever makes it.
  - So N's door call, coming right after a vector write's commit, paid for it: 303-309 of N's decisions were charged 1,000 vectors each. The vector writes' own paced decisions (295-308 per run) were charged none.
  - O's door calls, on a graph with no vector index, clear the shared state (from the code, below).
  - The vector writes are still held back, but indirectly: they queue behind N's door waits (p99 187 ms).
- **The test** `pipeline9_precommit_wait` passes. Planted bugs 26, 27 and 28 each fail it. The earlier pipeline tests still pass on this build.

## What was run

- **Load:** PL8's.
  - 1M SIFT: 300 writes of UNWIND 1,000, one of 100,000, 300 of 1,000, one of 100,000, 200 of 1,000.
  - One vector writer at full speed, one reader at KNN k 40, and a PING every 100 ms.
  - Mode 5, 2 merge threads, `FALKORDB_VECTOR_W_MAX=50000`, `FALKORDB_VECTOR_PACE_MAXWAIT_MS=250`, and the 12 GB RSS cap. The peak was 5.5 GB.
- **New, in both arms:**
  - **N:** `CREATE (:Other {i: $i})` to the vector graph `mw`, one every 20 ms, closed loop (each sent at its slot, or at once if the last was late). It runs from the vector writer's start until its last write returns. About 8,300-8,650 writes per run.
  - **O:** the same writes to graph `o`, which has no vector index.
- **Arms**, all loading one `.so`:
  - **D:** PL8's G. PL7's B rule at the door (`FALKORDB_VECTOR_PACE=1`).
  - **C:** `FALKORDB_VECTOR_PRECOMMIT=1`. The pacer is not set; with C on, it never runs anyway.
- **Order:** D, C, D2, C2, from 08:49 to 09:03 IST, one server at a time. Before them came two smoke arms of 100 writes each, Cs and Ds (08:45-08:47), which checked that the new logging works. They are not in the table; their rows are in `spike/pl9/logs/smoke_rows.jsonl`.
- **Build:** release, `cargo +1.100.0 build --release`.
  - Every arm loaded a copy of one build, `pl9.so`, sha256 `2abc7e92…` (in `spike/pl9/logs/so_sha256.txt`).
  - That build is the source of the code commit without the test, which is test-only code and was written after it.
- **Driver:** PL8's, copied to `spike/pl9/pl9.py`, plus clients N and O.
  - Recall reads `node.i` instead of `id(node)`, because N's nodes now share the graph's node ids.
  - Runner: `spike/pl9/run.sh`. Table: `spike/pl9/table.py`.
  - The runs used copies in the scratchpad, checked against the committed files with `cmp`.
- **Server-side split:** new in both arms is a `wq` row in `GRAPH.DEBUG VFOLDLOG` for every queued write. It holds:
  - the graph;
  - the time the write was queued behind other writes (enqueue to dequeue);
  - the door's wait (D) and the pre-commit wait (C);
  - the write's vector entries;
  - the time from dequeue to the end of its publish.
  The table splits N, O and the vector writes by these rows.
- **Load average:** the model-checking agent ran during the runs. The 1-minute load average was 4.4-7.7 (by arm: D 4.7-6.8, C 4.6-7.7, D2 4.6-5.5, C2 4.4-5.5; every 10 s in `out/load.log`). PL8's quiet batch 2 had 3.1-5.7.

## C as built

**The switch.** `FALKORDB_VECTOR_PRECOMMIT=1`, off by default.
- The code is `pl9` in `graph/src/index/falkordb/vector.rs` (`wait`, `precommit_then`).
- Three small hooks:
  - the write's vector entries, in `apply_vectors` (`falkordb_index.rs`);
  - the head's levels, in `MvccGraph::vector_levels` (`mvcc_graph.rs`);
  - the wait itself, in `QuerySession::publish_concurrent` (`src/query_session.rs`).

**Who waits.**
- A write's entries are counted where its apply freezes them. `apply_vectors` reads the index's entries not in main before and after each apply on the write's private version. It adds the difference to a per-thread list of (index, entries).
- The list is cleared at the start of each run of the write (`try_query_write`), so a stale run that runs again starts from nothing.
- A write whose list is empty gets no decision at all: `pl9::wait` returns before it reads the head.

**The door goes.** With C on, `MvccGraph::wait_vector_cap` returns at once, before the pacer and the hard cap. Both door waits call that function: `process_write_queued_query` (`src/graph_core.rs:1929`) and `escalate` (`src/query_session.rs:602`).

**How long.** For each index the write touched:
- level = the head's entries not in main (`self.graph.load()`, the published version) + this write's entries;
- S = cap / 2, with cap = `pl2_cap_vecs` = max(10% of main, 65,536);
- wait = 0 at or below S, otherwise W_max x min(1, (level - S) / (cap - S)), with W_max = `FALKORDB_VECTOR_PACE_MAXWAIT_MS` (250).

The write waits once, for the largest of its indexes' waits. Nothing is kept between writes: no rate, no debt, no `t_next`.

**When it ends.** `fc::wait_until(now + wait, done)`: at the deadline, or earlier once every index that asked for a wait is back at S or below. It re-checks at each fold or merge publish (`fc::notify`) and every 5 ms.

**Where it waits, and what it holds, from the code.**
1. **A concurrent writer holds a shared read lock and no GIL.**
   - The vector graph has no RediSearch index, so its writes run as concurrent writers.
   - `try_query_write` allows that only off the GIL: `session.allow_concurrent_write()` under `!holds_gil()`, at `src/graph_core.rs:937`.
   - `become_concurrent_writer` (`src/query_session.rs:479`) turns the reader into `Mode::ConcurrentWriter(guard)`.
   - That guard is an `ArcRwLockReadGuard`, the shared per-graph read lock. The enum documents it at `src/query_session.rs:89-91`: "Per-graph read lock only ... no GIL".
   - Every write in this load ran that way: `MVCC_STATS` counted 17,478-18,171 concurrent writers and publishes per run, no locked escalation and no stale rerun.
2. **The write reaches the publish.** It runs, and its `Commit` applies the vector changes to its private version. Then `finish_write` (`src/graph_core.rs:1677`) calls `publish_concurrent` (`src/query_session.rs:520`).
3. **The wait comes before the GIL.**
   - `publish_concurrent` takes the `ConcurrentWriter` guard out of the session (line 526).
   - With C on, `pl9::precommit_then` runs the wait first. Only after it comes `take_gil`, which drops the guard and calls `Gil::acquire()` (lines 532-540).
   - So during the wait the thread holds the shared read lock and nothing else. It holds no GIL: it is a pool worker, and the only GIL it takes on this path comes after the wait. It holds no write lock: a concurrent writer never takes one.
4. **It holds its turn in the write queue.** All of this runs inside the loop of `process_write_queued_query` (`src/graph_core.rs:1850`), which runs the graph's queued writes one at a time. So the next write to the graph starts only after the waiting write's publish.
5. **The wait checks the GIL itself.** `precommit_then` passes `holds_gil` to `pl9::wait`, which counts any wait that ran with the GIL held: `pc_gil` in `GRAPH.DEBUG VSTATS`, and `"gil"` in each decision's log row. Both were 0 in every C arm, over 1,604 decisions.

**Logged.** Each decision is a `wait` row in `VFOLDLOG`, with one of three reasons:
- `precommit`: the wait ran to its deadline;
- `precommit_early`: a publish ended it;
- `precommit_none`: no wait.

Each row also holds the level, the head's entries, the write's entries, S, the cap and the indexes.

## The table

| | D: PL8's G, the door | C: wait before commit | D2: D again | C2: C again |
|---|---|---|---|---|
| **N (no vector, same graph): latency p50 / p99 / max, ms** | 0.2 / 289.4 / 15,016.0 (8,653 writes) | 0.3 / 225.9 / 14,104.1 (8,487 writes) | 0.2 / 280.4 / 14,821.7 (8,301 writes) | 0.3 / 213.1 / 14,159.1 (8,428 writes) |
| N writes over 100 / 250 / 500 ms | 296 / 206 / 2 | 227 / 84 / 2 | 290 / 193 / 2 | 227 / 83 / 3 |
| N sent while no big write ran: p50 / p99 / max ms (n) | 0.2 / 342.7 / 446.7 (7,729) | 0.3 / 261.2 / 285.1 (7,652) | 0.2 / 342.1 / 445.8 (7,398) | 0.3 / 257.2 / 510.0 (7,541) |
| the same, server: queued behind other writes, p50 / p99 / max ms | 0.0 / 113.7 / 195.5 | 0.0 / 260.9 / 284.8 | 0.0 / 101.2 / 195.1 | 0.0 / 256.9 / 504.5 |
| those N queued over 1 ms: the write just ahead | 800 vector writes; none queued longer than it ran (+2 ms) | 800 vector writes; none longer | 800 vector writes; none longer | 800 vector writes; none longer |
| N, server: its own wait (door in D, pre-commit in C) | 309 of 8,654 waited; 52.52 s in all, max 251 ms | 0 of 8,488 waited | 303 of 8,302 waited; 50.83 s in all, max 251 ms | 0 of 8,429 waited |
| N's own waits by reason (count, total, max) | paced 226, 31.73 s, max 183 ms; paced, cut at W_max 83, 20.80 s, max 251 ms | none | paced 220, 30.04 s, max 174 ms; paced, cut at W_max 83, 20.80 s, max 251 ms | none |
| N's paced decisions that were charged vectors | 309 of 3,073; 309,000 vectors | – | 303 of 2,338; 303,000 vectors | – |
| N, server: dequeue to published, p50 / p99 / max ms | 0.07 / 182.55 / 251.42 | 0.07 / 2.58 / 19.63 | 0.06 / 174.16 / 251.39 | 0.07 / 2.49 / 10.55 |
| N sent during big write 1 / big write 2: max ms | 6,781 / 15,016 | 14,074 / 14,104 | 6,622 / 14,822 | 13,604 / 14,159 |
| **O (no vector, second graph): latency p50 / p99 / max, ms** | 0.3 / 0.8 / 36.5 (8,716 writes) | 0.3 / 0.5 / 17.2 (8,488 writes) | 0.3 / 0.6 / 23.2 (8,375 writes) | 0.2 / 0.8 / 23.2 (8,428 writes) |
| O writes over 100 ms; queued max; its own wait | 0; 0.1 ms; 0 of 8,717 waited | 0; 0.0 ms; 0 of 8,489 | 0; 0.0 ms; 0 of 8,376 | 0; 0.0 ms; 0 of 8,429 |
| **vector writes: p50 / p99 / p99.9 / max, ms** | 108.0 / 432.1 / 17,115.2 / 24,096.5 | 115.4 / 366.6 / 22,359.1 / 22,558.7 | 98.7 / 433.3 / 16,590.2 / 23,674.5 | 117.4 / 357.6 / 22,484.6 / 23,110.7 |
| vector writes of 1,000: p50 / p99 / max, ms | 107.9 / 429.9 / 446.1 | 115.1 / 364.6 / 382.9 | 98.6 / 432.5 / 446.1 | 117.0 / 355.3 / 629.2 |
| vector writes over 1 s / over 0.5 s | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 3 |
| vector writes, server: queued (behind N), p50 / p99 / max ms | 0.0 / 187.1 / 190.1 | 0.0 / 0.0 / 0.1 | 0.0 / 186.7 / 189.5 | 0.0 / 0.0 / 0.1 |
| vector writes, server: their own wait | 82 of 802 waited; 4.08 s in all, max 84 ms | 447 of 802 waited; 47.38 s in all, max 254 ms | 82 of 802 waited; 3.18 s in all, max 86 ms | 444 of 802 waited; 45.88 s in all, max 251 ms |
| their waits by reason (count, total, max) | paced 82, 4.08 s, max 84 ms (charged 0 vectors) | to the deadline 437, 46.58 s, max 254 ms; ended early by a publish 10, 0.80 s, max 135 ms | paced 82, 3.18 s, max 86 ms | to the deadline 434, 45.16 s, max 251 ms; ended early 10, 0.71 s, max 134 ms |
| vector writes of 1,000, server: dequeue to published (own wait included), p50 / p99 / max ms | 31.1 / 179.1 / 195.8 | 44.2 / 281.6 / 291.2 | 29.0 / 181.7 / 195.3 | 44.1 / 281.3 / 514.7 |
| C's decisions | – | 802; 447 above S, 84 at or over the cap; GIL held 0 | – | 802; 444 above S, 81 at or over the cap; GIL held 0 |
| **big write 1: its own latency** | 15.38 s | 22.31 s | 14.83 s | 22.33 s |
| its own wait (server) | 0 ms | 250 ms | 0 ms | 251 ms |
| its writer CPU per entry (apply / whole write), µs | 62.9 / 145.0 | 63.4 / 209.5 | 62.1 / 145.1 | 63.1 / 210.7 |
| graphs its commit published | 2 | 2 | 2 | 2 |
| the 50 vector writes after it: p50 / p99 / max, ms | 364 / 397 / 405 | 344 / 371 / 373 | 343 / 358 / 360 | 343 / 360 / 360 |
| their waits by reason | paced 36, 0.80 s, max 25 ms | to the deadline 50, 10.39 s, max 251 ms | paced 36, 0.16 s, max 6 ms | to the deadline 50, 10.39 s, max 251 ms |
| above the cap from its commit (1 s samples) | 13 s; peak 116,000 against 65,536 | 12 s; peak 117,000 | 13 s; peak 119,000 | 13 s; peak 116,000 |
| reads from its commit until back under the cap, p50 / p99 / p99.9 ms | 0.55 / 1.11 / 1.79 | 0.53 / 1.08 / 1.43 | 0.54 / 1.04 / 1.33 | 0.54 / 1.01 / 1.40 |
| reads in the 30 s after it, p50 / p99 / p99.9 ms | 0.57 / 1.09 / 1.88 | 0.51 / 1.03 / 1.42 | 0.53 / 1.03 / 1.67 | 0.53 / 0.99 / 1.50 |
| graphs per read in those 30 s: mean; p99, max | 3.40; 5, 5 | 3.40; 5, 5 | 3.39; 5, 5 | 3.43; 5, 5 |
| **big write 2: its own latency** | 24.10 s | 22.56 s | 23.67 s | 23.11 s |
| its own wait (server) | 0 ms | 250 ms | 0 ms | 250 ms |
| its writer CPU per entry (apply / whole write), µs | 67.6 / 226.7 | 62.9 / 213.9 | 65.3 / 225.1 | 61.1 / 215.9 |
| the 50 vector writes after it: p50 / p99 / max, ms | 420 / 443 / 446 | 351 / 378 / 383 | 422 / 442 / 446 | 344 / 365 / 367 |
| their waits by reason | paced 38, 2.95 s, max 81 ms | to the deadline 50, 11.53 s, max 254 ms | paced 38, 2.86 s, max 86 ms | to the deadline 50, 11.08 s, max 251 ms |
| above the cap from its commit (1 s samples) | 7 s; peak 118,000 against 70,000 | 8 s; peak 121,000 | 8 s; peak 119,000 | 7 s; peak 120,000 |
| reads from its commit until back under the cap | 0.63 / 1.10 / 2.16 | 0.63 / 1.15 / 2.64 | 0.64 / 1.25 / 1.67 | 0.58 / 1.07 / 1.31 |
| reads in the 30 s after it, p50 / p99 / p99.9 ms | 0.68 / 1.12 / 2.55 | 0.62 / 1.13 / 2.35 | 0.58 / 1.13 / 1.67 | 0.54 / 1.02 / 1.42 |
| graphs per read in those 30 s: mean; p99, max | 3.46; 5, 5 | 3.47; 5, 5 | 3.45; 5, 5 | 3.44; 5, 5 |
| **most not in main** | 120,000 | 124,000 | 121,000 | 123,000 |
| 1 s samples above the cap | 27 s | 28 s | 27 s | 28 s |
| **reads during the load, p50 / p99 / p99.9 ms** | 0.49 / 1.05 / 1.99 | 0.46 / 1.02 / 1.69 | 0.47 / 1.01 / 1.64 | 0.47 / 0.96 / 1.74 |
| graphs per read during the load: mean; p99, max | 2.57; 4, 5 | 2.48; 4, 5 | 2.55; 4, 5 | 2.47; 4, 5 |
| reads in the 30 s after the last write | 0.34 / 0.62 / 0.94 | 0.33 / 0.72 / 0.92 | 0.34 / 0.68 / 0.90 | 0.34 / 0.59 / 0.82 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.15 / 0.38 / 3.84 (1,745) | 0.15 / 0.35 / 7.41 (1,698) | 0.15 / 0.49 / 24.72 (1,677) | 0.15 / 0.34 / 15.32 (1,686) |
| load time, s | 174.5 | 169.8 | 167.7 | 168.6 |
| last write → one graph / first write → one graph, s | 6.1 / 180.6 | 7.8 / 177.6 | 6.1 / 173.8 | 7.3 / 175.9 |
| merger throughput during the load, vectors/s | 5,427 | 5,553 | 5,642 | 5,582 |
| V nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 ef 10 / 40 / 100 | .8263 / .9710 / .9948 | .8244 / .9719 / .9947 | .8294 / .9707 / .9951 | .8246 / .9728 / .9953 |
| RSS peak, MiB | 5,527 | 5,520 | 5,205 | 5,398 |
| Mac load average (1 min) | 4.7-6.8 | 4.6-7.7 | 4.6-5.5 | 4.4-5.5 |

**How to read the table:** as PL8's, plus the following.
- **Client side and server side.** "Latency" is the client's (`GRAPH.QUERY` round trip). "Server" rows come from the `wq` rows, one per queued write.
  - "Queued" is enqueue to dequeue: the time behind other writes to the same graph.
  - "Own wait" is the door's wait (D) or the pre-commit wait (C).
  - "Dequeue to published" covers the write's own run: its wait, execution and publish.
- **"N sent while no big write ran"** leaves out the N writes sent during one of the two big writes, which queue behind it for its whole run.
- **"The write just ahead"** is the write that ran just before an N write was dequeued. "None queued longer than it ran" means that N's queue time was never more than that write's dequeue-to-published time + 2 ms. So at most one write was ever ahead of an N write.
- **The full table** (unabridged labels) is `spike/pl9/out/table.md`. The outputs are in `spike/pl9/out/`: `rows.jsonl`, and per arm the vector writes, N and O samples, reader samples and fold logs (with the `wq` rows) gzipped, PING samples, 1 s samples and merge logs.

## Answers

### N: writes that touch no vector, on the vector graph

- **Under C, N never waits for the pacer.** Its own wait was 0 in all 16,917 N writes of C and C2.
- **What is left is the write queue.** Every N write that queued more than 1 ms (800 per run) had a vector write just ahead of it, and none queued longer than that write took. So:
  - Outside the big writes, N's latency is at most one vector write: its pre-commit wait (at most 254 ms) plus its run. p99 257-261 ms, max 285 ms.
  - The exception is C2's 510 ms. That N write queued behind a vector write that took 515 ms on the server with no wait of its own (below).
- **Under D, N waits at the door itself:** 303-309 waits, 51-53 s in all, max 251 ms. Its queue time is lower than under C (p99 101-114 ms against 257-261), because the vector write ahead of it waits less (below). But its own wait comes on top. Outside the big writes: p99 342 ms, max 446-447 ms, against C's 257-261 / 285.
- **During a big write, N waits for all of it in both arms.** N sent during big write 2 waited up to 14.1 s (C) and 15.0 s (D). The big write holds the graph's write queue from dequeue to publish, 15-24 s. The prediction "at most 250 ms plus that write's run" holds there too, but that write's run is the big write's.
- **N's latency counts:**
  - over 250 ms: 83-84 in C, 193-206 in D;
  - over 500 ms: 2-3 in both (the big writes, and C2's stalled write).

### O: the same writes to a second graph

O did not change in either arm: p99 0.5-0.8 ms, max 17.2-36.5 ms, never over 100 ms. It never queued (its graph has its own queue) and never waited: under D the door finds no vector index on `o`, and under C O has no vector entries.

### The vector writes

- **C's vector writes wait more, and still finish sooner.**
  - Under C, 444-447 of 802 waited, 46-47 s in all, max 254 ms.
  - Under D, 82 waited, 3-4 s, max 86 ms. In D, though, the vector writes queued behind N's door waits: p99 187 ms, max 190.
  - So a vector write of 1,000 took 355-365 ms at p99 under C against 430-433 under D (PL8's G: 418).
- **The 50 vector writes after each big write** all waited to their deadline under C (10.4-11.5 s over 50 writes). Their p99 was 360-378 ms, against 358-443 under D and 417-587 in PL8's G.
- **The big writes:**
  - Under C each waited 250 ms before its commit: its level (the head plus its own 100,000) was over the cap.
  - Their latency is 22.3-23.1 s under C and 14.8-24.1 s under D. The difference is in the "whole write" CPU, not in the rule. D's first big write took 145 µs of CPU per vector in both runs, against 210-227 for every other big write. The apply CPU was the same in all of them, 61-68 µs.
  - That is the planning swing PL7 and PL8 saw (PL8's G: 15.3 against 21.8 s). Not traced.
- **Only one vector write took over 0.5 s outside the big writes:** in C2, 629 ms on the client and 515 ms on the server, with no wait (its pre-commit wait was 0).
  - It came 6.3 s into the load. During it a merge took 632 ms against about 300 ms for its neighbours, the merger's hold for its minimum lasted 337 ms, a read took 55 ms, and PINGs reached 3.4 ms.
  - A server-wide stall, not the rule. Not traced; PL8's G2 had a similar 705 ms write.

### The reads and the backlog

**C keeps them where D and PL8's G had them.**

| | C, C2 | D, D2 | PL8's G, G2 |
|---|---|---|---|
| read p99 over the load, ms | 0.96-1.02 | 1.01-1.05 | 0.95-1.01 |
| read p99 in the 30 s after a big write, ms | 0.99-1.13 | 1.03-1.13 | 0.95-1.56 |
| read p99 from a big write's commit until under the cap, ms | 1.01-1.15 | 1.04-1.25 | 0.96-1.08 |
| most graphs a read searched | 5 | 5 | 5 |
| over the cap after big write 1 / big write 2, s in a row | 12-13 / 7-8 | 13 / 7-8 | 12-13 / 7-8 |
| most not in main | 123,000-124,000 | 120,000-121,000 | 118,000 |
| 1 s samples over the cap, whole load | 28 | 27 | 23-25 |

- **The peak is 3,000-4,000 higher under C than under D.** C has no debt: a write's wait depends only on the level when it commits, and is at most 250 ms. That lets the writer through a little faster while the backlog is high. Not traced further.
- **The whole-load time over the cap is 27-28 s in both arms here, against PL8's 23-25 s.** Both arms show it, so the cause is probably the busier Mac or the extra N and O load, not the rule. Not separated.
- **Everything else matches across arms:** recall@10 .824-.829 / .971-.973 / .995; one graph 6.1-7.8 s after the last write; merger throughput 5,427-5,642 vectors/s; RSS 5.2-5.5 GB.

### D: where the pacer's charges went

This shows the decided rule's state, not C. But it explains why D's numbers here differ from PL8's G for the writers, while the reads match.

**The vector writes paid none of their own pacing.**
- The door's pacer (`pl6::pace_wait_ext`) keeps one process-wide state: `seen` (the vectors written so far) and `t_next`.
- Each call is charged n = the vectors frozen since the last call, whoever made that call, and then sets `seen` to the total.
- With N on the same graph, N's door call comes right after a vector write's commit, so N is charged that write's 1,000 vectors. In 303-309 of N's paced decisions per run, n was 1,000 (303,000-309,000 vectors in all).
- The vector writes' own paced decisions (308 in D, 295 in D2) were charged 0. Their 82 waits per run (3-4 s in all) were the debt N's decisions left in `t_next`.

**O's door calls clear the shared state.** This is from the code: O's calls are not logged.
- On `o`, `vector_backlog` finds no vector index and returns (0, u64::MAX). `pace_wait_ext` first sets `seen` to the total, then, since 0 is at most S, sets `t_next` to `None` and returns.
- O calls about 50 times a second. So between two vector writes, a write to another graph can swallow the charge, and the debt, before N or the vector writer sees it. How many charges O swallowed was not counted.

**The vector writes are still held back, but only through the queue.** They queue behind N's door waits: p99 187 ms. So D's reads and backlog stay where PL8's G had them. But the pacing lands on whichever write calls the door next, including writes that touch no vector, and writes to other graphs reset it. C has none of this state.

## The test

**`pipeline9_precommit_wait`** sits after `pipeline8_big_write_graphs` in `graph/src/index/falkordb/vector.rs`. It is `#[ignore]` and run by name; its logs are in `spike/pl9/logs/`.

**Setup.**
- A head the test sets: two indexes, `V.a` and `V.b`, each with a vector cap of 1,000 (S 500). W_max is 100 ms.
- No merger runs, so nothing publishes unless the test publishes.
- Each write goes through `pl9::precommit_then`, the function the server calls, with a stand-in GIL: taking it sets a flag, and the publish clears it.
- A helper thread can publish at a set time. As a guard, it also publishes at 1.5 s, so that a wait with no deadline ends and the test ends.

**Checks, in order.**
- **(a)** A write with no vector entries never waits, even with both indexes over the cap. Two cases: no index listed, and an index listed with 0 entries.
- **(c)** Over the cap with no publish at all, the wait ends by W_max: 95-120 ms, not early.
- **(b)** A vector write waits only when level > S:
  - level = S (450 + 50): no wait, and a decided wait of 0;
  - level = S + 1: a decided wait under 1 ms;
  - levels 750, 1,000 and 3,050: waits of 50, 100 and 100 ms (within -5 / +20 ms);
  - a publish at 30 ms that brings the level to S ends the wait early (25-50 ms).
- **(d)** A write to both indexes (`V.a` asking 25 ms, `V.b` 75 ms) waits once, for 70-95 ms. Both indexes count as asking, and `V.b` decides.
- **In every write:**
  - the GIL is not held during the wait;
  - the publish comes after the wait ends.

**Results.**
- **It passes:** 8 decisions, 7 waited, 1 ended early, `pc_gil` 0.
- **Planted bug 26** (`FALKORDB_VECTOR_PL9_BUG=26`: a write with no vector entries waits as a vector write) fails (a):
  "(a) a write with no vector entries waited 100.4 ms as a vector write (bug 26)".
- **Planted bug 27** (no deadline: the wait lasts until the level falls to S) fails (c):
  "(c) with no publish the wait outlived W_max: 1500 ms (bug 27)". The 1.5 s is the guard's publish.
- **Planted bug 28** (the GIL taken before the wait) fails the GIL check at the first wait:
  "the GIL was held during the wait (bug 28): Pre { ... gil: true }".
- **The earlier tests still pass on this build:** `pipeline2_slots_min_merge_and_cap`, `pipeline3_one_graph_merge`, `pipeline4_continuous_fold_and_seal`, `pipeline5_seal_on_merger_request`, `pipeline6_paced_writer`, `pipeline7_maxwait_debt`, `pipeline8_big_write_graphs`, `pipeline_order_with_out_of_order_folds`.
- **The earlier planted bugs still fail:** 20 fails `pipeline6_paced_writer`, and 21 and 22 fail `pipeline7_maxwait_debt`.

## What changed from the brief, and why

1. **The early end uses the level, not the head's backlog alone.** A wait ends early once every index that asked for one has the head's entries plus this write's at S or below. The brief said "when a publish brings the head's backlog to S or below".
   - With the head alone, a write whose own entries take the level over S would end its wait at once, since the head is already at or below S. Its wait would then never run. With the level, the condition that ends a wait is the same as the one that gives no wait.
   - In practice it matters only in the band where the head is at or below S and the level is above it: small writes near S, and the big writes. The big writes waited their full 250 ms.
2. **W_max is 250 ms when `FALKORDB_VECTOR_PACE_MAXWAIT_MS` is unset.** C reads that variable, as the brief said. Both C arms set it to 250.
3. **C covers concurrent writers only.**
   - A write on a graph that has a RediSearch index escalates to a locked writer. It holds the GIL from its first mutation, so it cannot wait before commit without holding the GIL.
   - With C on, such a write gets no door either, so it is not paced at all.
   - This load has no such write: every write was concurrent, per `MVCC_STATS`.
4. **"The entries this write is about to publish"** are counted as the entries its applies froze. That is the change, per index, in the private version's entries not in main across each apply, kept per thread. It needs design B (W per commit), as every arm here has. In both arms the per-write log counts entries this way: a sum over the frozen list, read before and after each apply.
5. **The GIL check is a counter, a log field and a test assertion, not a debug assertion.**
   - `pl9::wait` takes the GIL check as an argument. The server passes `holds_gil()`.
   - The graph crate cannot take Redis's GIL, so the test passes a stand-in to the same `precommit_then` the server uses. Bug 28 is in `precommit_then`, so the server would take the GIL first too.
   - A count in VSTATS catches the same thing in a release build, where a debug assertion would not run.
6. **The door's `wait_vector_cap` now returns the time it waited,** for the `wq` row. Its behaviour is unchanged.
7. **Recall reads `node.i`,** because N's nodes take node ids in the same graph.

## What this does not establish

- **Few runs:** each arm twice, on the Mac only. No ARM run: the merger is about 2.4x slower there, so the backlog is higher for longer and C would wait more often.
- **One vector writer, closed loop, so at most one vector write was ever ahead of N.**
  - With k vector writers on one graph, their writes queue one after another in the same write queue. An N write could then wait for up to k of them, each up to 250 ms plus its run. Not measured.
  - The big writes hold the queue for their whole run (15-24 s) in both arms. C does not change that.
- **The wait holds the graph's shared read lock up to 250 ms longer.**
  - Anything that needs the graph's write lock meanwhile waits that much longer: index DDL, a constraint, a locked writer.
  - `parking_lot`'s lock is fair, so reads that arrive after such a request wait behind it too.
  - This load has no such request. Not measured.
- **Locked writers (graphs with a RediSearch index) get no wait under C, and no door either** (change 3).
- **The peak backlog is 3,000-4,000 higher under C** (123,000-124,000 against 120,000-121,000). Not traced; the time over the cap is the same.
- **D's charges.** O's door calls are not logged. Their effect (they reset `seen` and `t_next`) is read from the code, and how many charges they swallowed was not counted.
- **The C2 write of 515 ms with no wait,** 6.3 s into the load, is not traced. A merge, a read and PINGs were slow at the same time.
- **The big writes' own time swings with planning.** D's first big write took 14.8-15.4 s, with 145 µs of whole-write CPU per vector against 210-227 elsewhere, in both D runs and in neither C run. The apply CPU was equal in all of them. Not traced; PL7 and PL8 saw the same swing.
- **The Mac was busier than in PL8's batch 2** (load average 4.4-7.7, with the model-checking agent running). The 27-28 s over the cap in both arms, against PL8's 23-25, may come from that or from N and O. Not separated.

## Commits

On `spike/vector-engine`, not pushed:
- `fd69e5146`:
  - the switch `FALKORDB_VECTOR_PRECOMMIT` (C, off by default);
  - the per-write `wq` rows and the `pc_` counters;
  - the test `pipeline9_precommit_wait` with planted bugs 26, 27 and 28;
  - the driver, runner and table;
  - the tests' logs and the build's sha256.
- `4eca7267d`: the run outputs and this report.
- The next commit adds only this list and the end time.

Report finished 09:08 IST.
