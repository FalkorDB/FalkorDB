# PL2 (#4030): the push pipeline with ordered merge slots (Mac)

**Question.** With four rule changes, does the push pipeline fix PL's three problems and keep its order?
- Problem 1: batch reads were worse than design B without the pipeline.
- Problem 2: single writes made thousands of tiny merges.
- Problem 3: with slow merges the backlog grew without bound, because the entry cap missed folded graphs.

## The picture

```
the merge queue (one slot per graph, commit order):

  [P 30k ][F 1k ][F 1k ][ reserved: fold of 3 ][F 1k ][F 1k ]
   filled  filled filled   empty until it        filled filled
                           publishes its P

writer:  every frozen graph fills its own slot (a full F of 4,096 too; nothing is "unready")
folder:  only while more than 4 graphs wait (besides main and the merge's inputs): takes the
         first run of filled slots in a row, under 50,000 entries, reserves one slot for it,
         starts P from the run's largest graph and inserts the rest
merger:  pops filled slots from the head, in order, once they hold max(2% of main, 4,096)
         entries, or after a quiet second; never past an empty (reserved) slot
cap:     writes wait above 16 graphs, or above max(10% of main, 65,536) entries not in main
         (folded graphs and the merge's inputs included)
readers: search main plus their version's list, as before
```

## Answer, in short

- **Problem 2, tiny merges: fixed.**
  - Single writes (200k): 49 merges of 4,096 vectors, 33 s of merge CPU. That matches today's design (49, 33 s) and design B (50, 34 s). PL made 2,393–2,599 merges of a median 24 vectors, costing 59–63 s.
  - Batch writes (1M): merges of a median 6,000 vectors (5,000–40,000) and 268 s of merge CPU, against 276–278 s for the controls.
- **Problem 3, the unbounded backlog: fixed. Writers pay for it.** This is arm L, with 1 merge thread.
  - Vectors not in main peaked at 91,000, inside the bound of max(10% of main, 65,536).
  - The index was one graph 13.5 s after the last write. In PL, one P grew to 440,000 vectors and one graph took 114 s.
  - The cost: the writer waited 25 times, 113.8 s in all (max 7.6 s), every time on the entry bound. It ran at the merge's pace: the load took 205.7 s, against PL L's 109.3 s.
- **Problem 1, batch reads: better than PL, still worse than both controls.**
  - Reads during the load, p99 / p99.9:
    - PL2: 1.38 / 2.31 ms, at 6.7 graphs per read;
    - design B: 0.97 / 1.86 ms, at 3.1 graphs;
    - today's design: 1.01 / 1.60 ms, at 3.2 graphs;
    - PL: 1.67–1.70 / 3.32–3.39 ms, at 6.8–7.0 graphs.
  - **Measured cause: the merge's inputs.** The merger pops the whole ready run at the head: a P plus the up to 3–4 graphs behind it that were never folded, 4 inputs per merge on average. A read searches a merge's inputs until the merge publishes, and merges ran for 89% of the load. On a time average, the merge's inputs account for 3.1 of the 6.7 graphs.
  - Reads that ran during a merge: p99 1.41 ms, against 0.64 with none running. Part of that gap is the 4 merge threads competing for the CPU, not the graph count.
  - Not fixed by these rules. **A rule to try (not built):** fold the head run into one graph before the merger pops it, so a merge takes one input. The fold of a head run took 207 ms at the median (max 403 ms), which bounds how long the merger would wait for its slot.
- **Single-write reads match the controls.** PL2's p99 / p99.9 during the load was 0.72 / 0.83 ms, against 0.71 / 0.84 for design B and 0.69 / 0.82 for today's design. It searched 4.95 graphs against 2.37 / 2.05, but most of them are tiny.
- **Order holds.**
  - The Rust test passes, and five planted bugs each fail it on the rule they break (below).
  - In the server, the one folder ran tasks in order, so nothing was published out of order there.
  - Every arm ended with main holding exactly the vectors written: 1,000,000 or 200,000.
- **How P starts:** shared copy-on-write. P is a clone of the run's largest graph, whose link blocks are shared (`CowVec`) and copied only when an insert touches them. A graph straight from a write also gets its in-degrees rebuilt.

## The arms (one run each; `spike/pl2/out/table.out`, `spike/pl2/out/wc/table.out`)

Same session, same binary (`9ef2d0743`), interleaved: S, S0, S1, B, B0, B1, L, from 23:31 to 23:46 IST. The controls are WC's driver: today's design (S0, B0) and design B without the pipeline (S1, B1). PL's numbers are a cross-check only.

| | PL2 B: 1M batches | B1: design B | B0: today | PL2 S: 200k single | S1: design B | S0: today |
|---|---|---|---|---|---|---|
| load time, s | 99.7 | 101.6 | 112.9 | 37.3 | 38.8 | 44.5 |
| write latency p50 / p99 / max, ms | 98.7 / 133.4 / 141.0 | 100.5 / 126.7 / 139.9 | 111.1 / 148.9 / 169.9 | 0.16 / 0.48 / 9.0 | 0.17 / 0.49 / 9.5 | 0.20 / 0.52 / 27.5 |
| writer CPU per vector, µs | 98.9 | 101.0 | 112.3 | 129.7 | 131.8 | 166.4 |
| reads during the load, p50 / p99 / p99.9 ms | 0.63 / 1.38 / 2.31 | 0.51 / 0.97 / 1.86 | 0.48 / 1.01 / 1.60 | 0.29 / 0.72 / 0.83 | 0.29 / 0.71 / 0.84 | 0.27 / 0.69 / 0.82 |
| reads in the 30 s after, ms | 0.33 / 1.09 / 1.24 | – | – | 0.25 / 0.36 / 0.84 | – | – |
| graphs per read during the load: mean; one read max | 6.73; 13 | 3.10; 5 | 3.22; 6 | 4.95; 11 | 2.37; 11 | 2.05; 3 |
| merges: count; vectors per merge; CPU | 104; p50 6,000 (5,000–40,000); 268 s | 115; 276 s | 141; 278 s | 49; 4,096 (3,392–4,096); 33 s | 50; 34 s | 49; 33 s |
| merge's fixed part (walk, entry, delete, blocks) | 14.4 s, 5% | – | – | 1.8 s, 5% | – | – |
| folds: tasks; CPU; µs per vector | 146; 32.1 s; 55 (51 into P 5–20k, 72 into 20–50k) | 886 steps; 47.3 s (+2.0 wasted); 53 | 31 steps; 8.2 s (+8.4 wasted); 53 | 49,951; 7.6 s; 38 | 199,918 steps; 9.1 s; 46 | – |
| vectors inserted by folds per vector written | 0.58 | 0.88 | – | 1.00 | 1.00 | – |
| most graphs in the list; most vectors not in main | 12; 76,000 | – | – | 11; 5,631 | – | – |
| writer waits | 0 | 0 | 0 | 0 | 0 | 0 |
| last write → one graph, s | 4.6 | 3.7 | 2.5 | 1.5 | 0.4 | 0.4 |
| recall@10 ef 10 / 40 / 100 | .8192 / .9690 / .9940 | .8257 / .9706 / .9942 | .8234 / .9678 / .9939 | .8776 / .9873 / .9986 | .8798 / .9881 / .9986 | .8798 / .9881 / .9986 |
| RSS peak, MiB | 1,611 | 1,626 | 1,675 | 364 | 431 | 343 |
| Mac load average (1 min) | 3.9–6.0 | 3.5–5.1 | 3.8–5.5 | 1.8–4.9 | 3.8–5.3 | 5.3–11.2 (the S arm before it) |

**L: 1M batches with 1 merge thread** (PL's L in brackets):
- **Load:** 205.7 s, 4,861 vectors/s (109.3 s).
- **Writer waits:**
  - 25 waits, 113.8 s in all, max 7.6 s, all on the entry bound (53 waits, 9.5 s, all on the graph bound).
  - Write latency p99 was 4.78 s.
  - The pattern: the writer adds about 32,000 vectors, waits for a merge to publish, and writes again.
- **Reads during the load:** 0.58 / 1.11 / 1.40 ms, at 7.67 graphs per read, at most 13 (2.29 / 3.31 ms at 11.3).
- **Backlog:** most graphs in the list 12; most vectors not in main 91,000.
- **Merges:** 37, of a median 32,000 vectors (5,000–47,000), 218 s CPU. Each took 6–12 s on one thread at main 100k–950k.
- **Folds:** 220 tasks, 52.2 s CPU, 59 µs per vector, 0.88 insertions per vector written.
- **After the load:** one graph 13.5 s after the last write (114.4 s).
- **Recall:** .8229 / .9687 / .9944. **RSS:** 1,582 MiB. **Load average:** 2.7–3.6.

## What the findings rest on

**1. The Rust test** (`pipeline2_slots_min_merge_and_cap`; `spike/pl2/logs/`). The limits are scaled down: P_MAX 300, a minimum merge of 500, a cap floor of 1,500 entries. Main holds 3,000 SIFT vectors.
- **Writes.**
  - Six writes delete, re-label and update ids in main and in their own graphs.
  - Six more delete, update and re-label those ids, and re-insert ids the first six deleted.
  - Later writes delete the new ids and re-insert the rest of the deleted ones.
- **Folds.**
  - Every frozen graph is ready.
  - Three folds (A, B, C) are claimed oldest first, each cut at P_MAX.
  - C publishes first, then B, then A.
  - While A's slot is empty, the merger pops nothing.
- **The merge.**
  - The merger pops A, B and C together once they hold the minimum.
  - Writes behind the running merge: 4 graphs wait, so no fold; a fifth claims one, and it never includes the merger's inputs.
- **The minimum.** After the merge, a run of 5 entries is below the minimum, and the merger waits until its graphs are a quiet second old.
- **The cap.**
  - 17 graphs hold writes, and one fold frees them.
  - Entries not in main, folded ones included, past the bound hold writes, and the merges free them.
- **Checked at every version:**
  - the newest holder of each id (by position) is live exactly when the id is;
  - KNN with k equal to everything returns the live set.
- **Results:**
  - Passes in 0.25 s.
  - Bug 6 (P goes to the end of the list): "B folded second: 2 ids in the wrong state by position: [41, 51]". C's re-inserts lose to B's older tombstones.
  - Bug 7 (the merger takes a ready run not at the head): "A's slot is empty: the merger waits".
  - Bug 9 (no minimum merge): "a run of 5 is below the minimum".
  - Bug 10 (the entry cap counts only graphs no fold made, PL's rule): "1517 entries not in main, folded included, pass 1500".
  - Bug 11 (no P_MAX): "the fold stops at P_MAX: 6 graphs, 393 entries".
  - PL's `pipeline_order_with_out_of_order_folds` still passes on this build (`rust.pl_test.mode1_on_pl2_build.txt`).

**2. Where batch reads' graphs come from** (`B.merges.jsonl`, `B.mw.reader.npy.gz`):
- Merges ran 89% of the load and took 4.0 graphs each on average.
- So a read searched about 3.1 merge inputs on average, plus main and the up to 4–5 graphs waiting behind the merge.
- Reads by whether a merge ran:

  | | reads | p50 | p99 | p99.9 |
  |---|---|---|---|---|
  | during a merge | 113,748 | 0.74 ms | 1.41 ms | 2.52 ms |
  | with none running | 30,069 | 0.36 ms | 0.64 ms | 1.18 ms |

**3. The counter "merger held by a head not ready" overstates the holds here.** It reads 49 times and 24.8 s in S, 34 times and 2.5 s in B, 4 times and 0.2 s in L. It runs from the moment the merger is free while a fold owns the head until the next merge starts, so it also covers the time the run spends growing to the minimum.
- The real hold is at most one fold task's wall time: B p50 207 ms, p99 362 ms, max 403 ms; L max 342 ms; S max 0.6 ms.
- The merger was free with a ready head run below the minimum 132 times in B and 176,275 times in S. Those are counts at commits, not episodes.

## What it does not establish

- **No ARM run.** The merge's fixed cost there is about 1.05 s at 1M, against 0.37 s on the Mac.
- **One run per arm.**
  - The Mac's 1-minute load average was 1.8–6.0, except S0, whose 5.3–11.2 is mostly the S arm just before it, since the average lags.
  - The PL2 arms cap merge insert rounds at 2% of main (MR); the controls don't, as in PL. So merge CPU and recall are not exactly comparable.
  - At ef 10, PL2's recall is .002–.007 lower than the controls'.
- **The thresholds are untuned:** N = 4, P_MAX 50,000, the minimum merge (2% of main, at least 4,096) and the cap (10% of main, at least 65,536) were each tried at one value.
  - The cap's 10% held the writer to the merge's pace in L. Whether that is the right trade is open.
- **Inserts only, one writer client.**
  - Deletes, updates, label removals and out-of-order publishes were exercised only in the Rust test.
  - Two writers were not run.
  - Replicated writes and bulk insert do not pass the write-loop wait.
- **The read bar against the latest release is not checked.** The controls are this branch's today's design and design B.
- **The quiet second ran once per arm,** at the end of each load (1 merge below the minimum per arm).
- **The batch read fix** (fold the head run before the merger pops it) is not built or measured.
- **This session's design-B control did not hit WC's race either:** 34 fold steps discarded (2.0 s), 0 writer waits.
- Clippy was not run.

## Commits (local only, nothing pushed)

- `9ef2d0743`: the pipeline's mode 2, behind `FALKORDB_VECTOR_PIPELINE=2` (PL's mode 1 and the defaults unchanged), with:
  - the Rust test and its planted bugs (9, 10, 11 new; 6 and 7 shared with PL);
  - the test logs;
  - the driver `spike/pl2/pl2.py`, the runner `spike/pl2/run.sh` and the table `spike/pl2/table.py`.
- This report's commit: `spike/pl2/out/`, with rows, samples, reader and write latencies, fold and merge logs, the load log, both tables and the controls' outputs, large files gzipped.

## What was built (all behind the switch)

- **Freeze:** every frozen graph is ready, a filled slot (`freeze_w`).
- **Fold claim** (`VectorSet::pl2_claim_fold`, after the merger in `start_vector_merges`):
  - It runs only when `pl2_waiting()` > 4. That counts the graphs in the list besides the merger's inputs, with each run a fold owns counted as one.
  - It takes the first run of at least two ready, unclaimed graphs in a row, each under P_MAX, and cuts the run where its total would pass P_MAX.
  - The fold is PL's `fold_many`: start from the largest graph, older ones under it, newer ones oldest first.
  - P takes its newest input's freeze time.
- **Merger** (`wants_merge`, `pl2_merge_ok`):
  - It takes the ready run at the head once it holds `pl2_min_merge()` entries, or `pl2_idle()` holds (no graph frozen in the last second; folder 0's 200 ms tick checks it), or DRAIN.
  - Its inputs are marked `by_merger`.
- **Cap** (`cap_reason`):
  - 1 = more than `WC_CAP_GRAPHS` (16) graphs in the list;
  - 2 = entries in the whole list above `pl2_cap_vecs()`.
  - The wait row in `VFOLDLOG` logs `why` and `main_live`.
- **Counters:** `pl_idle_merges`, `pl_below_min` and `pl_cut_by_pmax` in `VSTATS`.
