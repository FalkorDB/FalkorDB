# VE1: 1M reads through the vector store, end to end, on ARM (#4030)

Spike VE1, branch `spike/vector-engine`. Ran 12:49 to 14:45 IST on 12-15 by `date` (cap 4 hours, VM included).

## Bottom line

**At 1M on ARM, at equal recall (R's ef 40, recall@10 .9594; ours' ef 30, .9608 S / .9611 A):
S p50 1.064 / p99 1.522 ms against R's 1.243 / 1.684 (S/R strictest 0.917 / 1.010); A 1.139 /
1.570 (A/R 0.993 / 1.011); S/A 0.939. So the read target is met with the store.**

The other two points, the same way (medians of 6 rounds; strictest = ours' worst round against
R's best; S/A = p50 paired by round, median):
- **R's ef 10** (.7769; ours' ef 10, .8356 S / .8361 A, the lowest ours can go since k = ef >= 10):
  S 0.744 / 0.984 against R's 0.814 / 1.066 (S/R strictest **1.004 / 1.047**); A 0.820 / 1.084 (A/R
  1.090 / 1.096); S/A 0.943.
- **R's ef 100** (.9921; ours' ef 80, .9937 / .9936, the smallest swept ef that reaches it: ef 70
  gives .9918-.9920): S 1.742 / 2.792 against R's 1.991 / 2.921 (S/R strictest 0.924 / 0.984); A
  1.906 / 2.853 (A/R 0.989 / 1.008); S/A 0.931.

S's worst p50 or p99 ratio to R in any pairing is 1.047 (p99 at R's ef 10), inside 1.1x; A's is 1.096 at the same point.
S's p50 was below A's in all 6 rounds at all 12 swept ef (paired medians 0.914-0.956), its server
CPU per query 0.890-0.937 of A's, with the same recall and distances per query to within 0.2%.
The store costs **10.32 B per vector** at 1M (used_memory S - A = 10,321,144 / 10,322,440 B in the
two runs, against the structure's own 10,317,496 B in jemalloc's classes: 1 upper, 123 directories,
31,250 leaves; 9.01 B per vector requested). Settled RSS after the reads: S 1,293 / 1,284 MiB, A
1,264 / 1,257, R 2,257 / 2,260 (S/R 0.57).

## What was built (spike only, behind a switch, off by default)

`FALKORDB_VE1_STORE=1` gives every `AttributeStore` one VS2 store (`vs2::VecStore2`: root, upper
directory of 256, directory of 256, leaf of 32 pointers to each vector's own aligned allocation) per
vecf32 attribute. Commit `137c263f7`.

- **Versioned with the graph.** The stores are a field of `AttributeStore`, so they are cloned with
  it: a graph's new version (`new_version`, the writer's fork) shares every store node until a write
  copies its path (VS2's copy-on-write of root, upper, directory and leaf).
- **Kept by every write path** (`graph/src/graph/attribute_store.rs`): `insert_attrs_rows` (CREATE
  and the replica's rows), `insert_attrs` (SET), `import_attrs` and `import_attrs_resolved` (new
  nodes, bulk), `remove_all` (delete) and the RDB decode. After each entity's span changes, the
  store for each vector attribute is made to agree with the span: the span's own vector (the same
  allocation, one more count; no copy) when it has one of the store's dimension, absent otherwise. A
  store is created at the first vecf32 of an attribute.
- **Every index read goes through it.** `vec_f32`, `vec_f32_staged` and `vec_f32_staged_ahead` (the
  only ways the native index reads a vector) read the store when the attribute has one: the
  search's `score_batch` and `pool_batch` through VS2's two-stage read (directories resolved and
  each key's leaf slot prefetched; then the pointer read and the vector's lines prefetched), the
  build's and the merge's prunes through `vec_f32` (`VS2::get`). So search, CREATE INDEX build, W
  inserts, folds and merges all read the store. Nothing was left on the attribute store.
- **Not built:** the attribute store still holds the property's `Value` (pointing at the same
  allocation) instead of a marker, so S's memory is A's plus the store's structure; vecf32 on
  relationships also gets a store (the type is shared); `GRAPH.MEMORY` does not count the store.
- `GRAPH.DEBUG VE1 <graph>`: per store of the published version, [attribute, live, uppers,
  directories, leaves, requested bytes, jemalloc-class bytes].

## The rows test (Mac): S's rows are A's

`ve1_store_rows_identical` (`graph/src/index/falkordb/vector.rs`), run with AR2's index settings
(`spike/ve1/rust_test.sh`, RSS-capped at 12 GB):
- Two attribute stores, A (no store) and S (`AttributeStore::ve1_new`), each loaded with the first
  150,000 vectors of the 200k SIFT file by `insert_attrs_rows`.
- The CREATE INDEX path (`build_main`, 4 threads, batched) on each, then 1,000 queries at ef 10, 40
  and 100 on each: every row compared by id and distance bits, and every record of the two graphs
  (entry, live count, ids, every list, dead flags).
- Then 20,000 writes applied the same way to both, with the index updated on each (W inserts, W
  freezing at 4,000, merges of two frozen graphs at a time on 2 threads installed on both): 8,938
  creates, 4,970 SETs of a new vector over a vector, 1,671 SETs of another attribute, 2,848
  deletes, 1,573 deletes and re-creates of the same id. A version of S is held from before the
  writes and three more along the way. Then the rows and every graph again, and the store checked
  against the spans for every id, by allocation, in the newest version and in every held version;
  the version from before the writes still reads each id's original vector.
- **Result with no bug planted: no query result differs** (0 of 6,000 results, 60,000 rows: 1,000
  queries x 3 ef x built and after the writes), **0 graph records differ, 0 mirror mismatches**
  (`spike/ve1/out/mac/rust_test.txt`; repeated as the first pass of `rust_test_plant2.txt`).
- **Planted bug 1** (a SET over a vector leaves the old vector in the store): 1,438 of the 3,000
  query results after the writes differ (533 / 459 / 446 at ef 10 / 40 / 100), and 302,921 graph
  records and 18,523 mirror entries. The row check fails on it, as it must.
- **Planted bug 2** (a delete leaves the vector in the store): **the rows do not see it** (0
  results differ): a deleted node is tombstoned, and no query result here depended on its vector.
  The graphs do (27 records differ, so some index step read a deleted node's vector; which step
  was not traced) and so does the mirror (10,981 entries). The
  first run asserted on rows only and failed for that reason
  (`rust_test_plant2_rows_only_assert.txt`); the test now asserts rows for bug 1 and graphs or
  mirror for bug 2, and passes (`rust_test_plant2.txt`).
- The store's structure at 150,000 dense ids: 1 upper, 19 directories, 4,688 leaves: 9.03 B per
  vector requested, 10.34 B in jemalloc's classes (VS2's 9.0 / 10.3).

## The Mac smoke (200k, S and A, one run)

(`spike/ve1/out/mac/`) Both loaded 200 writes of 1,000 in about 21 s and reached one graph 0.6 s
after the last write. S and A built the same graph: identical recall and distances per query at
every ef. One round, the Mac shared: S's p50 0.89-0.94x A's at ef 10-100 (0.165 against 0.177 ms at
ef 10, 0.250 against 0.271 at ef 40, 0.426 against 0.463 at ef 100), CPU per query 0.88-0.95x. Its
p99 was higher at ef 10 and ef 100 (one round on a shared Mac; not a measurement).

## Setup (ARM, the measurement)

- **VM:** `lab-ve1-arm`, t2a-standard-16 (16 Neoverse-N1 cores, 62.7 GiB) in us-central1-a,
  debian-12-arm64, 100 GB, network `gh-runner`, `--max-run-duration 6h` with termination DELETE;
  created 12:52 IST by `spike/ve1/create.sh` (a copy of AR2's), set up by AR2's setup (B0's:
  Debian `redis-server` 7.0.15 with jemalloc 5.3.0, rustc 1.100.0, clang-23 package
  `1:23.1.8~++20261214115208+e41b3f38743e-1~exp1~20261214115220.108`, a newer build of clang 23.1.8
  than AR2's; both modules were built with it). SIFT1M from the public `sift.tar.gz` (sha256
  `92f1270c…`), into B0's npy files and MF's 1,000-row UNWIND texts, as AR2 did. Kernel THP
  `[always]`, Redis's default `disable-thp yes`, as in VA and AR2.
- **Builds** (release, on the VM, `spike/ve1/build.sh`), each from `git archive` plus the same
  `deps/` (identical gitlinks and lock): **rel** = tag v6.2.1 (`617955cf6607`, AR2's), 366 s; **ours**
  = `137c263f7` with `spike/` left out, 165 s. sha256 rel `5f6a90fd2d58…b771` (AR2's was built with
  the older clang, so its hash differs), ours `7d1434a5a893…1659`. Ours holds the string
  `FALKORDB_VE1_STORE`, rel does not (`out/vm/out/so.strings`).
- **Servers**, all three resident, one measured at a time, each `THREAD_COUNT 16`:
  - **S**: ours with AR2's ours environment (PL10's arm R: mode 5, W_MAX 50,000, the wait before
    commit, 4 merge threads, `INDEX_BUILD_THREAD_COUNT 2`, `P1_EARLY 0`) plus
    `FALKORDB_VE1_STORE=1`;
  - **A**: the same build and environment without `FALKORDB_VE1_STORE`: today's spike layout with
    change 1+2 (the aligned attribute store), the control;
  - **R**: v6.2.1, `INDEX_WORKER_THREADS 0`, no `FALKORDB_` environment.
- **Index and load:** M 32, efConstruction 200, euclidean, efRuntime 1, so ef = k (B0's
  convention), the first 10 rows scored against SIFT's top 10. Each server: the index on the
  empty graph, then AR2's 1,000 writes of UNWIND 1,000 from one writer at full speed; the three
  loads ran in parallel (so the load times are not a write comparison). Ours: the last write
  freezes W, then the driver waits for one graph (no frozen graph, W empty, no merge or fold
  running); every ours read cell then searched 1.000 graph per query (VSTATS).
- **Reads:** 10,000 SIFT queries, one client, in order, `GRAPH.RO_QUERY` with the vector as a
  literal (latency is the client's round trip, including parsing the 128 floats). Per server
  and round: a 2,000-query warm pass at ef 40, then each ef. R at ef 10, 40, 100; ours swept at
  ef 10, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100. Server CPU per query from `INFO cpu`
  (user + sys) over the cell.
- **Runs:** two runs (`spike/ve1/run.sh`): each starts the three servers fresh and loads them,
  then three read rounds in the order S, A, R (rounds 1-3 on run 1's graphs, 4-6 on run 2's), so
  six interleaved rounds per arm on two loads. Memory: RSS once settled (20 s within 1 MiB) after
  the load and after the reads; `used_memory`; the store's structure (`GRAPH.DEBUG VE1`).
- **Order and times** (IST): Mac test and smoke 13:00-13:08; VM smoke (20 writes) 13:09-13:12;
  run 1 13:12-13:54 (loads to 13:32), run 2 13:54-(end).

## Results on ARM

Source: `spike/ve1/out/table.out` (from `spike/ve1/table.py` over `out/vm/out/rows.jsonl`). Six
rounds per arm: rounds 1-3 on run 1's loads, 4-6 on run 2's. Recall@10 is per graph, so it is the
same in every round of a run; the two runs' graphs differ in the fourth decimal (S ef 10: .8356 /
.8358), shown as the range where it varies.

**Per arm, at R's ef and ours' equal-recall ef** (median [min-max] over 6 rounds; settled RSS
after the reads, runs 1 / 2):

| arm | ef | recall@10 | dist/query | p50 ms | p99 ms | p99.9 ms | server CPU us/query | RSS settled MiB |
|---|---|---|---|---|---|---|---|---|
| R | 10 | .7769 | | 0.814 [0.773-0.862] | 1.066 [1.036-1.415] | 2.166 [2.133-4.600] | 641.0 [607.2-685.7] | 2,257.0 / 2,259.9 |
| R | 40 | .9594 | | 1.243 [1.198-1.282] | 1.684 [1.621-1.794] | 2.691 [2.557-6.458] | 934.5 [890.1-965.9] | |
| R | 100 | .9921 | | 1.991 [1.961-2.068] | 2.921 [2.873-2.989] | 3.379 [3.261-3.444] | 1,427.7 [1,401.9-1,494.9] | |
| S | 10 | .8356-.8358 | 710.8 | 0.744 [0.728-0.776] | 0.984 [0.956-1.084] | 2.072 [2.040-4.257] | 576.4 [574.2-620.8] | 1,293.4 / 1,284.0 |
| S | 30 | .9608-.9610 | 1,360.6 | 1.064 [1.039-1.099] | 1.522 [1.486-1.637] | 2.430 [2.388-6.129] | 809.6 [777.4-833.5] | |
| S | 80 | .9937 | 2,799.9 | 1.742 [1.731-1.813] | 2.792 [2.688-2.827] | 3.120 [2.998-8.973] | 1,259.3 [1,231.9-1,310.6] | |
| A | 10 | .8352-.8361 | 712.0 | 0.820 [0.748-0.842] | 1.084 [0.994-1.135] | 2.209 [2.067-2.905] | 649.8 [597.7-675.1] | 1,263.9 / 1,257.0 |
| A | 30 | .9608-.9611 | 1,361.5 | 1.139 [1.109-1.190] | 1.570 [1.530-1.638] | 2.539 [2.489-5.835] | 883.5 [851.5-915.7] | |
| A | 80 | .9935-.9936 | 2,803.7 | 1.906 [1.849-1.939] | 2.853 [2.778-2.895] | 3.346 [3.247-10.987] | 1,415.7 [1,370.6-1,439.0] | |

Every ours cell searched 1.000 graph per query. The full sweep (ef 10, 20, 25, 30, 35, 40, 50, 60,
70, 80, 90, 100 for S and A) and every round are in `table.out`.

**At equal recall, against R** (ratios; strictest = ours' worst round / R's best round; paired =
round r against round r, median [min-max] of 6):

| R ef | arm (ef) | p50 strictest | p50 paired | p99 strictest | p99 paired | p99.9 strictest | CPU/query paired |
|---|---|---|---|---|---|---|---|
| 10 | S (10) | **1.004** | 0.928 [0.859-0.954] | **1.047** | 0.931 [0.690-0.951] | 1.995 | 0.929 [0.837-0.964] |
| 10 | A (10) | 1.090 | 0.988 [0.943-1.038] | 1.096 | 0.980 [0.796-1.034] | 1.362 | 0.999 [0.956-1.031] |
| 40 | S (30) | **0.917** | 0.867 [0.831-0.871] | **1.010** | 0.918 [0.864-0.933] | 2.397 | 0.874 [0.839-0.884] |
| 40 | A (30) | 0.993 | 0.921 [0.916-0.928] | 1.011 | 0.942 [0.913-0.952] | 2.283 | 0.947 [0.941-0.960] |
| 100 | S (80) | **0.924** | 0.879 [0.862-0.888] | **0.984** | 0.947 [0.925-0.972] | 2.752 | 0.879 [0.866-0.906] |
| 100 | A (80) | 0.989 | 0.951 [0.917-0.977] | 1.008 | 0.970 [0.944-1.008] | 3.370 | 0.987 [0.946-1.009] |

- The p99.9 "strictest" figures (1.4-3.4) come from round 1, the first round of run 1, where
  every arm had a slow tail at most ef (S ef 80 p99.9 8.97 ms, A 10.99, R ef 40 6.46, against 2.6-3.4
  in the other rounds; run 2's first round, round 4, did not). Paired by round, S's p99.9 is
  0.917-0.954x R's (medians). Round 1's tail was not traced.
- R's ef 100 point: interpolating linearly between ours' ef 70 (.9918) and ef 80 (.9937), S would
  reach .9921 at about 1.61 ms p50 (0.81x R's); not used for the verdict, the swept ef 80 is.

**S against A** (the store against the aligned attribute store), paired by round:

| ef | recall S / A | dist/query S / A | p50 S/A | p99 S/A | CPU S/A | rounds S faster (p50) |
|---|---|---|---|---|---|---|
| 10 | .8356 / .8361 | 710.8 / 712.0 | 0.943 [0.877-0.975] | 0.932 [0.867-0.969] | 0.937 [0.851-0.961] | 6 of 6 |
| 30 | .9608 / .9611 | 1,360.6 / 1,361.5 | 0.939 [0.908-0.950] | 0.977 [0.938-0.999] | 0.917 [0.891-0.930] | 6 of 6 |
| 40 | .9756 / .9759 | 1,666.0 / 1,668.2 | 0.938 [0.918-0.954] | 0.954 [0.899-0.996] | 0.918 [0.895-0.925] | 6 of 6 |
| 80 | .9937 / .9936 | 2,799.9 / 2,803.7 | 0.931 [0.900-0.940] | 0.970 [0.947-1.011] | 0.909 [0.871-0.918] | 6 of 6 |
| 100 | .9959 / .9960 | 3,324.9 / 3,329.3 | 0.914 [0.903-0.942] | 0.983 [0.968-0.999] | 0.890 [0.867-0.914] | 6 of 6 |

All 12 swept ef: p50 S/A 0.914-0.956 (medians), 6 of 6 rounds each; CPU 0.890-0.937. Worst S
round against best A round at the equal-recall ef: 1.037 (ef 10), 0.992 (ef 30), 0.980 (ef 80).
VS2 measured the store's search alone, in-process, at 0.83-0.86x A's search time; here the whole
query (parse, plan, the search, the reply, the client) is 0.91-0.96x at p50.

## Memory

| | S | A | R |
|---|---|---|---|
| RSS after the load, settled (runs 1 / 2), MiB | 1,640.0 / 1,633.6 | 1,616.5 / 1,613.9 | 2,567.9 / 2,571.6 |
| RSS after the reads, settled, MiB | **1,293.4 / 1,284.0** | **1,263.9 / 1,257.0** | **2,257.0 / 2,259.9** |
| used_memory after the reads, MiB | 1,138.8 | 1,129.0 | 1,957.7 |
| RSS peak during the load, MiB | 2,703.8 / 2,682.3 | 2,544.7 / 2,622.2 | 2,834.1 / 2,880.2 |

- **The store at 1M, dense ids:** 1 upper, 123 directories, 31,250 leaves; 9,005,984 B requested
  (9.01 B per vector), 10,317,496 B in jemalloc's classes (10.32 B per vector), as VS2 computed.
  The measured difference in `used_memory`, S - A, is 10,321,416 / 10,321,144 B (run 1, after the
  load / after the reads) and 10,322,968 / 10,322,440 B (run 2): the structure's class bytes to
  within 6 KB. The vectors are shared with the attribute store (one more count each, in their own
  header), so they cost nothing more.
- **RSS, S - A:** +23.5 / +29.5 MiB in run 1 and +19.8 / +27.1 MiB in run 2, two to three times
  the store's 9.8 MiB. jemalloc's `allocator_allocated` differs by 10.0-10.8 MB, its
  `allocator_resident` by 16.6-31.1 MB, so the rest is resident pages the allocator holds, not
  allocations. Why S holds more was not traced.
- The "after the load" figures include the plan cache's 25 load queries (each holds a 1,000-vector
  literal); the reads replace them, hence the drop of 310-350 MiB.
- Ours (S and A) settles at 0.56-0.57x R's RSS.

## Incidental: the loads

The three loads ran in parallel on the same VM, so these are not a write comparison. S: 310.0 /
303.5 s, 1,292.6 / 1,265.4 s of server CPU, one graph 22.9 / 21.3 s after the last write; A: 344.7
/ 335.7 s, 1,486.1 / 1,441.8 s, 25.2 / 23.1 s; R: 1,120.0 / 1,089.7 s, 1,129.9 / 1,097.5 s (indexes
inline). S used about 13% less CPU for the same load in both runs; its inserts, folds and merges
read the store. Not measured alone.

## What the numbers do not establish

- **One ARM type** (t2a, Neoverse-N1), one client, sequential queries; no concurrent readers, no x86.
- **Reads on a settled index only.** No reads during writes, deletes or merges with the store.
- **Six rounds on two loads per engine.** Within an arm the rounds differ by up to 7% in p50 for S
  and 11-13% for A and R at ef 10 (round 6 was slower for every arm); S's margin at R's ef 10
  (strictest 1.004 p50, 1.047 p99) is inside that spread, so at that point S is level with R, not
  shown faster. At R's ef 40 and 100, S's p50 is below R's in every pairing.
- **Equal recall at R's ef 10 is not equal:** ours' floor is ef 10 at .836 against R's .777.
- **The p99.9** rests on 10 queries per cell; run 1's first round had a slow tail in all three
  arms (cause not traced).
- **The marker was not built.** The attribute store still holds the vector's `Value`, so S's
  memory is A's plus the store; the design's attribute store would drop the 16-B `Value` per
  vector and keep a marker. Neither the marker's cost nor the read of other properties next to it
  was measured.
- **Write paths covered by the rows test, not by the server run:** SET, delete and re-create went
  through the store only in the Rust test (and CREATE in the server loads). RDB load and
  `GRAPH.EFFECT` replication with the store were not run; `GRAPH.MEMORY` does not count the store;
  relationship vecf32 attributes also get a store (not intended).
- **P1's early prefetch was off** (AR2's env, `P1_EARLY 0`), so the store's `vec_f32_staged_ahead`
  path was not exercised on the VM.
- **Sparse ids:** the 1M nodes hold ids 0..999,999, all with vectors, so the store is dense. VS2
  measured 1 in 4 and 1 in 100 in-process only.
- **The store's write cost** (SET, delete) was not timed here; VS2 timed it in-process.
- **The release's build here** used a newer clang-23 package than AR2's, so its `.so` hash differs
  from AR2's; its recall is AR2's to the digit.

## Commits (local, `spike/vector-engine`, not pushed)

- `137c263f7`: the store in the server behind `FALKORDB_VE1_STORE=1` (attribute store, VS2's
  `prefetch_slots`, `GRAPH.DEBUG VE1`), the rows test, the VM scripts and the driver. The VM built
  ours from this commit.
- `3ed3960af`: the Mac outputs (rows test, both planted bugs, the 200k smoke), the planted-bug
  assertion (test code only), the two-run runner, the table, the Mac prep and smoke scripts.
- The next commit: the VM outputs (`spike/ve1/out/vm/`, checked by sha256), `fetch.sh`, the table
  output, the VM delete log and this report.

## The VM's deletion

All outputs were copied back as two tars and checked by sha256 (`spike/ve1/out/vm/sha256.check`:
both match) before `spike/ve1/delete.sh` deleted `lab-ve1-arm` at 14:35 IST. A filtered
`gcloud compute instances list --filter=name=lab-ve1-arm` afterwards returned no instance
(`spike/ve1/out/delete.log`). No `gce-gh-*` instance was touched; every gcloud line went through
the filter, and the logs show `projects/<p>`.
