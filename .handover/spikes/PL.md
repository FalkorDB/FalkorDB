# PL (#4030): the pipeline, Writer → Folder(s) → Merger, one ordered list per version (Mac)

**Question.** Does the pipeline hold up on design B?
- Order with deletes and rewrites, when folds finish out of order.
- Graphs per read during long merges, and re-folding.
- The extra fold CPU.
- WC's read-tail question: design B's single-write reads were slower at the tail.
- The idle rule for a part-full P.

## The picture

```
a version:  main │ F F F F F │ F F F F F │ F F        the writer claims a run of graphs once it
                   └ task A ─┘ └ task B ─┘             holds 4,096 entries or 8 graphs
folders:    A ──► P_A            B ──► P_B             each P goes in its own run's place,
            main │ F F F F F │ P_B │ F F               so B may finish first
a read:     main + the whole list; by position, the newest record or tombstone of an id wins
merger:     takes the ready run at the head only: [P_A, P_B] once A is done, never P_B alone
re-fold:    while a merge runs, more than 3 ready entries in a row ──► one P
cap:        writes wait while the list holds more than 16 graphs or 16,384 entries are unfolded
```

## Answer, in short
- **Order holds.**
  - The Rust test passes. Three planted bugs fail it: P put at the end of the list, the merger skipping a head that is not ready, and a re-fold of entries not in a row.
  - In the server, 13 (B2) and 140 (L) fold tasks published while an older re-fold was still running, so the list really was rewritten out of order.
  - Every arm ended with main holding exactly the vectors written (1,000,000 or 200,000), and recall is in line with the controls.
  - No fold of new graphs ever finished before an older fold of new graphs. Those tasks are short (5 graphs of 1,000, or 8 graphs of 1), so they never overlapped.
- **Batch writes (1M in writes of 1,000): the pipeline works, but reads search twice as many graphs and pay at the tail.**
  - Against the same-session controls:
    - reads during the load p99 1.67–1.70 ms, against 1.00 for design B without the pipeline and 1.24 for today's design;
    - p99.9 3.32–3.39 ms, against 2.12 and 2.80;
    - graphs per read 6.8–7.0, against 3.1 and 3.2.
  - Writer CPU (103–105 µs per vector), load time (104–106 s) and merge CPU (283–287 s) are the same as design B's.
  - Where the graphs come from, read from the rules (not split by measurement):
    - up to 4 graphs of 1,000 wait for the 4,096-entry trigger;
    - a task's 5 graphs stay in the list until its P is published (about 0.2 s);
    - up to 3 Ps wait before a re-fold.
  - The race WC found is gone by construction (no merge can take a graph a fold owns): 2 waits of 41 and 61 ms (B1), 0 (B2). But this session's design-B control did not hit the race either (0 waits; one run).
  - Merges grow with main on their own: 5,000 vectors each while main is under 500k, 15,000–27,500 near 1M.
  - Re-folds (10–12 per run, 4 Ps each) cost 29–34% more fold CPU than the first folds. Total fold CPU is 46 s, against 49 s for design B.
- **Single writes (200k CREATEs, one per write): reads match today's, but merges are tiny.**
  - Reads during the load: p99 0.70–0.73 ms and p99.9 0.85–1.12 ms, against 0.71 / 0.87 today and 0.74 / 0.87 for design B (same session). That holds even though a read searched 8.1 graphs (at most 16) against 2.05–2.38, because most of those graphs hold 1 to 8 vectors.
  - With no minimum size, the merger takes whatever is ready at the head as soon as it is free.
    - That made 2,393–2,599 merges of 24 vectors at the median (max 696), against 49 merges of 4,096.
    - Merge CPU was 59–63 s, against 37–38 s: 55–70% more.
    - Merges were capped at 2% rounds here and not in the controls, so not all of the gap is the merge size.
  - Writer CPU is 133–141 µs per vector, against 138 for design B and 178 today.
  - Recall at ef 10 is .871–.874, against .880 in both controls. At ef 40 and 100 it is within .003.
  - Re-folds fire about 7,000 times per run and cost 2.6–2.7 times the first folds. In absolute terms that is 4 s of fold CPU in all, about 20 µs per vector.
- **WC's read-tail question is answered: it was the Mac's load.** On a quiet Mac, design B without the pipeline read at p99 0.74 ms and p99.9 0.87 ms, against today's 0.71 and 0.87 (one run each). WC's design-B runs read at 1.07–1.57 and 3.9–9.0 ms while the load average reached 26–35.
- **Two folders against one changed little.**
  - Single-write tasks take under a millisecond.
  - In batch arms the second folder removed the queue wait behind a re-fold (p99 691 ms → 0) and B1's two writer waits.
  - But the merger was then held twice (0.98 s in all) by a head being re-folded.
- **When merges are slower than the load (L: 1 merge thread), the cap holds reads but not the backlog.**
  - The writer waited 53 times, 9.5 s in all (max 616 ms), always on the graph bound (17 graphs). The entry bound never fired: re-folded Ps are ready, so they do not count as unfolded.
  - Reads during the load were p99 2.29 ms and p99.9 3.31 ms, at 11.3 graphs per read (at most 18).
  - Re-folds kept folding their own output with the next Ps. One P grew to 440,000 vectors, and 840,000 vectors were re-inserted in all: 91 s of CPU, 2.6 times the first folds, at 108 µs per vector.
  - The merger then took runs of 225,000 and 460,000 vectors (104 s on one thread). One graph came 114 s after the last write.
- **The idle rule is the quiet second. No arm needed it, and it had a bug, now fixed.**
  - Every run's last write closed a full run (200,000 / 8 and 1,000 / 5), so no quiet-second task fired.
  - A smoke test with 3 single writes found the bug: the folder threads started only with the first task, so a load of fewer than 8 graphs was never folded (reads still found all three).
  - Fixed in this report's commit: the threads start when an index registers. On the fixed build, the same test folds the 3 graphs and merges them within 2 s of the last write (`spike/pl/out/quiet/`).

**The PL arms** (`spike/pl/out/table.out`; one run each):

| | B1: 1M batches, 1 folder | B2: 1M batches, 2 folders | L: 1M batches, 1 merge thread, 2 folders | S1: 200k single, 1 folder | S2: 200k single, 2 folders |
|---|---|---|---|---|---|
| load time, s | 103.9 | 106.3 | 109.3 | 39.0 | 42.4 |
| vectors per second | 9,625 | 9,407 | 9,149 | 5,128 | 4,717 |
| write latency p50 / p99 / p99.9 / max, ms | 101.91 / 139.25 / 206.39 / 241.9 | 104.11 / 140.69 / 146.92 / 170.1 | 95.43 / 583.55 / 772.00 / 772.2 | 0.17 / 0.49 / 0.64 / 15.4 | 0.18 / 0.52 / 0.90 / 15.1 |
| writer thread CPU per vector, µs | 102.8 | 105.1 | 99.1 | 132.6 | 141.1 |
| server CPU per vector during the load, µs | 503 | 513 | 425 | 606 | 652 |
| graphs frozen | 1,000 | 1,000 | 1,000 | 200,000 | 200,000 |
| fold tasks | 200 (0 by the quiet second); 5.0 / 5 graphs per task (mean / max); 35.1 s CPU, 44 µs per vector (800,000) | 200 (0 by the quiet second); 5.0 / 5 graphs per task (mean / max); 36.2 s CPU, 45 µs per vector (800,000) | 200 (0 by the quiet second); 5.0 / 5 graphs per task (mean / max); 34.6 s CPU, 43 µs per vector (800,000) | 25,000 (0 by the quiet second); 8.0 / 8 graphs per task (mean / max); 1.1 s CPU, 6 µs per vector (175,000) | 25,000 (0 by the quiet second); 8.0 / 8 graphs per task (mean / max); 1.1 s CPU, 6 µs per vector (175,000) |
| re-folds | 12; 4.0 / 4 entries per re-fold; 12.0 s CPU, 67 µs per vector (180,000 re-inserted) | 10; 4.0 / 4 entries per re-fold; 10.4 s CPU, 69 µs per vector (150,000 re-inserted) | 54; 4.0 / 4 entries per re-fold; 90.8 s CPU, 108 µs per vector (840,000 re-inserted) | 6,897; 4.0 / 4 entries per re-fold; 2.8 s CPU, 17 µs per vector (165,528 re-inserted) | 7,056; 4.0 / 4 entries per re-fold; 3.0 s CPU, 18 µs per vector (169,344 re-inserted) |
| extra fold CPU (re-folds) | 34% of the first folds' CPU | 29% of the first folds' CPU | 262% of the first folds' CPU | 256% of the first folds' CPU | 271% of the first folds' CPU |
| folds that finished before an older one | 0 of 212 tasks (0 before an older fold, 0 while an older re-fold ran); 0 discarded | 13 of 210 tasks (0 before an older fold, 13 while an older re-fold ran); 0 discarded | 140 of 254 tasks (0 before an older fold, 140 while an older re-fold ran); 0 discarded | 0 of 31,897 tasks (0 before an older fold, 0 while an older re-fold ran); 0 discarded | 0 of 32,056 tasks (0 before an older fold, 0 while an older re-fold ran); 0 discarded |
| fold task queue wait | p50 0.0, p99 691.1, max 733 ms | p50 0.0, p99 0.0, max 0 ms | p50 0.0, p99 48.4, max 549 ms | p50 0.0, p99 0.0, max 0 ms | p50 0.0, p99 0.0, max 1 ms |
| merger held by a head not ready | 0 times; 0.00 s in all | 2 times; 0.98 s in all | 3 times; 3.46 s in all | 0 times; 0.00 s in all | 0 times; 0.00 s in all |
| most graphs in the list (at a fold's publish) | 14; one read max 18 | 11; one read max 15 | 14; one read max 18 | 10; one read max 16 | 10; one read max 16 |
| merges | 111 during the load, 112 in all; 283 s CPU; vectors per merge p50 5,000, max 35,000; entries per merge p50 1, max 3 | 114 during the load, 115 in all; 287 s CPU; vectors per merge p50 5,000, max 45,000; entries per merge p50 1, max 3 | 18 during the load, 19 in all; 218 s CPU; vectors per merge p50 5,000, max 460,000; entries per merge p50 1, max 6 | 2598 during the load, 2599 in all; 59 s CPU; vectors per merge p50 24, max 688; entries per merge p50 1, max 4 | 2392 during the load, 2393 in all; 63 s CPU; vectors per merge p50 24, max 696; entries per merge p50 1, max 4 |
| most graphs in the list / entries unfolded (sampled at writes) | 17 / 14,000 | 15 / 7,000 | 17 / 11,000 | 15 / 9 | 15 / 9 |
| writer waits | 2; 0.08 s; p50 41, max 61 ms | 0 | 53; 9.46 s; p50 93, max 616 ms | 0 | 0 |
| reads during the load, p50 / p99 / p99.9 ms | 0.72 / 1.70 / 3.39 | 0.72 / 1.67 / 3.32 | 1.09 / 2.29 / 3.31 | 0.30 / 0.70 / 0.85 | 0.32 / 0.73 / 1.12 |
| reads in the 30 s after the last write, ms | 0.33 / 0.92 / 1.62 | 0.33 / 1.09 / 1.36 | 0.70 / 1.03 / 1.82 | 0.25 / 0.31 / 0.79 | 0.25 / 0.31 / 0.53 |
| graphs per read during the load | 7.04; per second p50 8.1, p99 14.6, max 15.1; one read max 18 | 6.79; per second p50 7.8, p99 11.8, max 11.9; one read max 15 | 11.30; per second p50 14.9, p99 17.1, max 17.2; one read max 18 | 8.15; per second p50 8.9, p99 9.5, max 9.6; one read max 16 | 8.08; per second p50 8.8, p99 9.4, max 9.4; one read max 16 |
| reads after one graph, ms | 0.33 / 0.66 / 2.71 | 0.33 / 0.45 / 0.98 | 0.34 / 0.47 / 1.46 | 0.25 / 0.32 / 0.78 | 0.25 / 0.31 / 0.53 |
| last write → one graph, s | 5.3 | 5.5 | 114.4 | 0.2 | 0.2 |
| recall@10 ef 10 / 40 / 100 | .8232 / .9706 / .9939 | .8165 / .9684 / .9937 | .8177 / .9703 / .9957 | .8713 / .9864 / .9985 | .8743 / .9856 / .9985 |
| main's live nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 200,000 | 200,000 |
| server RSS peak (sampled), MiB | 1,637 | 1,690 | 1,687 | 363 | 353 |
| Mac load average (1 min) | 3.7-7.5 | 5.5-12.4 | 3.1-8.6 | 3.7-4.9 | 4.0-4.9 |

**Same-session controls:** WC's driver and settings (no pipeline, no 2% merge rounds), on the same binary, run right after the PL arms (`spike/pl/out/wc/table.out`; one run each). B0 and S0 are today's design; B1 and S1 are design B.

| | B0: 1M batches, today | B1: 1M batches, design B | S0: 200k single, today | S1: 200k single, design B |
|---|---|---|---|---|
| load time, s | 126.0 | 105.7 | 48.0 | 41.3 |
| vectors per second | 7,937 | 9,461 | 4,167 | 4,843 |
| write latency p50 / p99 / p99.9 / max, ms | 122.74 / 181.46 / 194.65 / 205.1 | 105.18 / 138.53 / 145.48 / 152.7 | 0.22 / 0.54 / 0.73 / 12.8 | 0.18 / 0.51 / 0.65 / 14.2 |
| writer thread CPU per vector, µs | 123.7 | 104.8 | 178.4 | 137.9 |
| server CPU per vector during the load, µs | 543 | 516 | 555 | 559 |
| graphs frozen | 200 | 1,002 | 49 | 200,002 |
| fold steps | 33 published (28 discarded); 1.00 / 1 graphs per step (mean / max) | 884 published (31 discarded); 1.00 / 2 graphs per step (mean / max) | – | 199,925 published (0 discarded); 1.00 / 4 graphs per step (mean / max) |
| fold CPU | 10.6 s (9.8 wasted); 64 µs per vector folded (165,000) | 48.8 s (2.0 wasted); 55 µs per vector folded (883,002) | – | 9.8 s (0.0 wasted); 49 µs per vector folded (199,952) |
| merges | 138 during the load, 139 in all; 310 s CPU | 116 during the load, 117 in all; 286 s CPU | 49 during the load, 49 in all; 37 s CPU | 49 during the load, 50 in all; 38 s CPU |
| most graphs / entries waiting to be folded | 1 / 0 | 3 / 2,000 | 0 / 0 | 5 / 5 |
| writer waits | 0 | 0 | 0 | 0 |
| reads during the load, p50 / p99 / p99.9 ms | 0.55 / 1.24 / 2.80 | 0.54 / 1.00 / 2.12 | 0.29 / 0.71 / 0.87 | 0.31 / 0.74 / 0.87 |
| graphs per read during the load | 3.23; per second p50 3.8, p99 5.3, max 5.4; one read max 6 | 3.10; per second p50 3.4, p99 3.7, max 3.7; one read max 4 | 2.05; per second p50 2.2, p99 2.3, max 2.3; one read max 3 | 2.38; per second p50 2.6, p99 2.8, max 2.8; one read max 6 |
| reads after one graph, ms | 0.34 / 0.48 / 0.94 | 0.33 / 0.38 / 0.68 | 0.25 / 0.34 / 0.61 | 0.26 / 0.39 / 0.78 |
| last write → one graph, s | 3.1 | 3.7 | 0.4 | 0.6 |
| recall@10 ef 10 / 40 / 100 | .8203 / .9673 / .9935 | .8277 / .9697 / .9945 | .8798 / .9881 / .9986 | .8798 / .9881 / .9986 |
| server RSS peak (sampled), MiB | 1,635 | 1,627 | 339 | 440 |
| Mac load average (1 min) | 3.7-7.7 | 4.8-6.9 | 3.0-4.1 | 3.3-4.4 |

## What the findings rest on

**1. Order (`pipeline_order_with_out_of_order_folds`; `spike/pl/logs/`).**
- Main holds 3,000 SIFT vectors. Then come 12 writes, as two fold tasks: A (graphs 0–5) and B (6–11).
  - A deletes and removes labels from main's ids, and updates its own.
  - B deletes, updates and removes labels from ids A inserted, and re-inserts ids A deleted.
- B's fold is published first, in B's place (position 6, with older graphs still unfolded).
  - The merger's run is then empty, and a writer's fork made before B's fold rebases over it.
  - A's fold is published next, and the merger's run is A, B, in order.
- While that merge runs:
  - folds of 8 single-entry writes make Ps behind it;
  - a fold task in flight sits between them;
  - the writes after it delete ids that the in-flight task inserted.
  - The re-fold takes only the 5 ready entries in a row after the in-flight task, and never the merger's run.
- Then merges continue until one graph remains, followed by the cap check (17 graphs hold writes; a fold frees them).
- Checked at every version:
  - the newest holder of each id (record or tombstone, by position) is live exactly when the id is;
  - KNN with k equal to everything returns the live set, with no id from two graphs.
- **Results:**
  - Passes (`rust.pl_test.defaults.txt`, 0.19 s).
  - Planted bug 6 (P at the end of the list) fails it once A is folded after B: 13 ids are in the wrong state, B's deletes and re-inserts of A's ids among them (`planted_bug6.txt`).
  - Planted bug 7 (the merger takes the first ready run anywhere) fails on "the merger must not take B while A is folding" (`planted_bug7.txt`).
  - Planted bug 8 (the re-fold takes every ready entry, in a row or not) fails on "the re-fold takes only entries in a row" (`planted_bug8.txt`).
  - Bugs 7 and 8 fail on the rule they break, before any read could go wrong.
- Vectors are read from the attribute store, never from a graph. So an older record that wrongly wins shows up as a wrong live or dead state, which the test checks, not as a wrong distance.

**2. Batch writes (B1, B2).**
- Each write of 1,000 makes one graph. Every 5 writes the writer claims a run of 5,000 and pushes a fold task (200 tasks).
- A fold copies the largest graph and inserts the other four: 43–45 µs per vector, about 0.2 s per task.
- The merger is free when a P is ready at the head, so merges take one P of 5,000 while main is small. As merges slow, Ps queue behind the running one, are re-folded 4 at a time, and the next merge takes the larger P: 15,000–45,000 vectors, 2–3 entries.
- The two writer waits in B1 were at 17 graphs in the list (`B1.folds.jsonl`), while the one folder was busy with a re-fold and new runs queued behind it.

**3. Single writes (S1, S2).**
- Each write makes a graph of one; every 8 writes, a fold task of 8 (25,000 tasks); P of 8 is ready at once.
- The merger finds a ready head almost always, so it runs back to back: 2,599 merges in 39 s (S1). Each merge takes the run that became ready while the previous one ran, 1–4 entries, a median of 24 vectors.
- At most 15 graphs were in the list. No write waited.

**4. Slow merges (L).**
- 1 merge thread against 4.
- The 6 merges during the load took 5,000 → 225,000 vectors, and the one after it 460,000. That one ran 104 s on one thread into a main of 475,000 (`L.merges.jsonl`).
- Re-folds kept merging their output with the next Ps, so one P grew to 440,000.
- The merger was held 3 times, 3.5 s in all, by a head being re-folded.

## What it does not establish
- **The controls ran in the same session, after the PL arms, on the same binary.**
  - Their merges do not cap rounds at 2% (MR); the PL arms do. So their merge CPU and recall are not exactly comparable.
  - One run per arm. The Mac's 1-minute load average was 3.1–12.4 in the PL arms and 3.0–7.7 in the controls. In WC's arms it reached 20–62, so compare against the controls, not against WC.md's table.
  - This session's design-B batch control did not hit WC's race (0 waits). So whether the pipeline's batch reads beat design B's where the race happens is not shown.
- **The arms ran on the build before the quiet-second fix** (`f52e3ceca`). The fix only starts the folder threads earlier; in every arm a task was pushed within the first second, so the threads ran throughout.
- **The idle rule under load is not measured.** No arm ended on a part-full run. The quiet second was checked only by the smoke test.
- **Single writes: merges have no minimum size.**
  - The rule as briefed makes thousands of tiny merges. At 200k they cost 55–70% more merge CPU than the controls' 49 merges of 4,096, part of which may be the 2% round cap.
  - Not measured at 1M, where a merge's fixed part is about a second.
- **No fold of new graphs overlapped another**, so a fold of new graphs that finishes before an older one happened only in the Rust test. In the server, the out-of-order case was a fold finishing while an older re-fold ran.
- **One writer client, inserts only, under load.** Deletes, updates, label removals and two writers were exercised only in the Rust test. Replicated writes and bulk insert do not pass the write-loop wait (as in MF and WC).
- **No ARM run.**
- **Other tests** (the test binary of `f52e3ceca`; `spike/pl/logs/`):
  - MF's `fold_with_deletes_rewrites_and_the_cap` and WC's `per_commit_freezes_folds_many_and_caps` pass.
  - The module's vector tests (`index::falkordb::vector::tests::`) have 7 passing and 2 failing at defaults: `duplicates_stay_reachable` (7 live nodes unreachable) and `churn_keeps_every_live_node_reachable` (F 100, 1 missing at step 3,000).
  - With `DUP=1 WALK=1`, 8 pass and the churn test fails with the same message.
  - MW and MF recorded the same failures, with the same messages, on their parent commits, so they predate this spike.
  - Clippy was not run.
- **The read bar is not checked here.** The controls are this branch's today's design and design B, not the latest release.

## Commits
- `f52e3ceca`: the pipeline behind `FALKORDB_VECTOR_PIPELINE=1`, the Rust test and its planted bugs, the driver, table and test logs.
- This report's commit:
  - the quiet-second fix (folder threads start when an index registers);
  - the table's re-fold overlap count;
  - the controls' runner (`spike/pl/run_wc_control.sh`) and the smoke test (`spike/pl/quiet.sh`);
  - the other tests' logs;
  - `spike/pl/out/` (rows, samples, reader and write latencies, fold and merge logs, load logs, `table.out`, the controls' outputs, the smoke test).

Local only, nothing pushed.

## What was built (all behind switches; defaults unchanged)
- **`FALKORDB_VECTOR_PIPELINE=1`** needs design B (`FALKORDB_VECTOR_W_PER_COMMIT=1`, `FALKORDB_VECTOR_FOLD=1`).
  - `FALKORDB_VECTOR_PL_FOLDERS` sets the folder threads (1).
  - Merge rounds are capped by `FALKORDB_VECTOR_MERGE_ROUND_FRAC=0.02` in the arms.
- **The list** is MF's frozen list. Each graph carries `PlMark`: claimed (owned by one task), ready (the merger may take it) and its freeze time. Marks are shared by every version holding the graph, and a fold's copy starts with none.
  - A graph frozen with F entries is ready as it is.
  - A P is ready when it is made.
- **The writer** (`start_vector_merges` after each commit; `VectorSet::pl_claim_folds`):
  - claims each maximal run of unclaimed, unready graphs in pieces of 4,096 entries or 8 graphs;
  - also claims the rest of a run that can no longer grow (an entry follows it), or after the quiet second (folder 0 checks every 200 ms when idle), or with DRAIN;
  - marks a rest of one graph ready instead of folding it.
- **Folders** (`online_build::run_pl_fold`):
  - run WC's `fold_many` (start from the largest graph, older graphs under it, newer oldest first);
  - publish P in place of exactly the run (`install_pl_fold`, by identity);
  - then signal the merger.
- **The merger:**
  - When none runs, it claims the longest ready, unclaimed run from the head (`pl_merge_run`) and runs W4's merge on it.
  - When the head is not ready, nothing starts, and the time until the next merge is counted (`pl_head_blocked`).
- **Re-fold:** while a merge runs, the first run of more than 3 ready, unclaimed entries in a row is claimed and folded (`pl_claim_refold`).
- **The cap:** writes wait in the write loop (MF's `wait_vector_cap`) while the list holds more than `FALKORDB_VECTOR_WC_CAP_GRAPHS` (16) graphs or more than `FALKORDB_VECTOR_WC_CAP_VECS` (16,384) entries are unready.
- **Counters:**
  - `VSTATS` `pl_*`: tasks, re-folds, quiet-second tasks, full graphs made ready, out-of-order publishes, merger held, CPU and vectors per kind, claim failures, list and queue maxima;
  - a `plfold` row per task in `VFOLDLOG` (push, start and end times, inputs, P's position, the list's length).
- **Planted bugs** (`FALKORDB_VECTOR_FOLD_BUG`):
  - 6: P goes to the end of the list;
  - 7: the merger takes the first ready run anywhere, and its publish drops that run wherever it is;
  - 8: the re-fold takes every ready entry, in a row or not.
- **The driver** (`spike/pl/pl.py`) is WC's.
  - One reader runs KNN with k 40 throughout.
  - Workloads are 1M SIFT as 1,000 writes of UNWIND 1,000, or 200,000 single CREATEs.
  - Settings: M 32, efConstruction 200, 4 merge threads (1 in L), 2 builder threads, `P1_STAMPS=1`, `P1_EARLY=0`.
  - There is no DRAIN and no flush at the end.
