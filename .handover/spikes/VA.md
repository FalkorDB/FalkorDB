# VA: each vector in one allocation (change 1), and each store block in one allocation (change 1+2), A/B on the ARM VM at 200k (#4030)

Spike VA, branch `spike/vector-engine`. Scope as rescoped by the coordinator: 200k (SIFT1M's first 200,000
base vectors, P1's scale), ground truth by brute force over those 200k, on `lab-va-arm` (t2a-standard-16,
Ampere Altra, deleted at the end). The flat copy (VFLAT 1|2) is a diagnostic **control, never ours**.

## Bottom line

At 200k on ARM, at equal recall 0.9755 (ours ef 30, today's ef 40; the recall is identical, no
interpolation): p50 1.104 ms before, 1.051 ms with change 1, 1.027 ms with change 1+2, today's 1.074 ms:
the gap went from +2.8% (ours slower; per-round ratio 1.028 [0.996-1.033]) to -2.2% with change 1
(0.978 [0.941-0.986]) and -4.4% with change 1+2 (0.956 [0.945-0.968]). p99 1.411, 1.322, 1.301 ms, today's
1.333 ms. Server CPU per query 834.5, 782.2, 769.1 us, today's 774.8 us (ratio 1.074, 1.011, 0.994).
Store chain (directory to Value, both fetch functions) 125.3 -> 110.3 us/query with change 1 -> 75.1 with
change 1+2; first line 107.3 us/query before -> gone with change 1 (the data-prefetch instructions now carry
58.5 and 57.4 us/query). Memory: 32 bytes per vector less with change 1 (used_memory, -32.0 B/node after the load and after the build);
change 2 adds 6 bytes per entity back, net 26 bytes per vector-holding node less than before. The flat-copy
control (a diagnostic, not ours; P1's early prefetch off in all its cells) is faster than the same build's own store path
by 16.5% p50 before, 8.7% with change 1 and 6.8% with change 1+2 (ef 30): change 1+2 removes about two
thirds of the store's p50 cost over a flat copy (0.186 -> 0.067 ms) and 61% of its CPU cost (181 -> 70
us/query). With THP on (2 rounds; Redis turns it off by default), today's gets faster and ours do not:
p50 at equal recall 1.077, 1.018 and 0.974 of today's for before, change 1 and change 1+2.

Change 1 is resolved against before in every round (paired p50 ratio at ef 30 0.952 [0.914-0.990], 6 of 6
below 1; ef 20 and ef 40 also 6 of 6). Change 2 over change 1 is smaller and only mostly resolved: paired p50
ratio 0.977 [0.968-1.029] at ef 30 (5 of 6 below 1), 0.978 [0.973-0.996] at ef 20 (6 of 6), 0.989
[0.970-1.017] at ef 40 (4 of 6); server CPU 0.978 [0.967-1.044] at ef 30 (5 of 6).

## Setup

- VM: `lab-va-arm`, t2a-standard-16 (16 Ampere Altra cores), Redis 7.0.15 with jemalloc 5.3.0.
  The kernel's THP is `[always]`, but Redis keeps its default `disable-thp yes`, so the main rounds run
  without THP; the THP round set below starts Redis with `--disable-thp no`.
- Builds (release, built on the VM): today's engine `add693e1a` (RediSearch vector index, `INDEX_WORKER_THREADS
  4`); "before" `60b3a2cc1` (ours as G2 left it); "change 1" (f76875f7e + f9cb13708); "change 1+2"
  (2c78f5f2c). All `THREAD_COUNT 16`. All four servers resident, one measured at a time.
- Ours: MW's settings (`NATIVE_VECTOR TOMB DUP DEAD WALK=1 GUARD=2 W_LBUILD=64 DELSTEP=C3f WREWRITE=eager
  GHOST=0 F=4096 MERGE=1 MERGE_K=1 FREEZE_TOMBS=1`) plus `P1_STAMPS=1 P1_EARLY=2 MERGE_THREADS=4`; one graph
  per query in every timed cell (VSTATS `q_graphs` delta 1.0).
- Data: 200k nodes `(:V {i, e: vecf32(...)})`, loaded by UNWINDs of 1,000; index L2, M 32, efC 200.
- Reads: 10,000 SIFT queries, k 10, one client, sequential; recall@10 against brute force over the 200k.
  Server CPU per query = `used_cpu_user + used_cpu_sys` delta / queries.
- Rounds: 6 interleaved rounds, server order rotating; per server a 2,000-query warm pass at ef 40, then the
  timed cells (today's ef 30, 40, 50; ours ef 20, 30, 40). Load average at the timed cells 0.5-2.0.
- Scripts and raw rows: `spike/va/` (`va.py` driver, `rounds.sh`, `prof.sh`, `chain.sh`, `vflat.sh`,
  `thp.sh`, `table.py`, `vflat_table.py`, `cats.py` = G1's); rows in `spike/va/out/va.jsonl` and
  `va_thp.jsonl`; perf reports, categories and annotates in `spike/va/out/vm/`.

## What changed

- **Change 1** (`graph/src/runtime/f32_vector.rs`): a vecf32 is one immutable, refcounted allocation:
  an atomic count at the base, padding, data at +64, 64-byte aligned. `Value::VecF32(F32Vector)` holds the
  data pointer and a u32 length (`#[repr(C, packed(4))]`, 12 B), so `Value` stays 16 B. The store's MVCC is
  unchanged. The fetch paths (`vec_f32_staged`, `vec_f32_staged_ahead`, `vec_f32_chain_only`) lose the Arc
  stage: the Value gives the data address directly, and the data's lines are prefetched from it. RDB and
  effects formats are unchanged (decode builds a Vec, then one copy into the allocation).
- **Change 2, over change 1** (`graph/src/graph/attribute_store.rs`): each attribute-store block is one
  refcounted allocation `[header (count, lengths, capacities, dead, slack, heap_free) | 64 slots x 8 B |
  entries x 12 B | Values x 16 B]`, 64-byte aligned. When the entries or Values region outgrows its capacity
  the whole block is reallocated and copied (doubling). Copy-on-write is the same `make_mut` on the block's
  count; compaction, trim (exact relayout when full), remove, RDB and memory accounting are kept. The vector
  fetch paths compute addresses: block pointer, then the slot (its line prefetched together with the header
  line), then the entries, then the Value at an offset computed from the entries' capacity, then the data.

## Tests

- `cargo test -p graph` (Mac): before 919 passed, 2 failed, 21 ignored (lib); change 1 and change 1+2 920
  passed, 2 failed, 21 ignored (the one extra is change 1's own `one_allocation_shared_by_clones`). The same two
  failures in all three, with the same messages: `churn_keeps_every_live_node_reachable` ("7 live nodes
  unreachable") and `duplicates_stay_reachable` ("f=100 ... step 3000: 1 missing"). The other binaries pass
  in all three. Outputs: `spike/va/out/rust_{before,change1,change12}.txt`.
- P0 `tests/test_native_vector_spike.py`: 7 passed on change 1 and on change 1+2.
- `tests/test_e2e.py` on change 1+2: 123 passed.
- `tests/test_functions.py` has no vecf32 tests, so there was nothing there to run.
- The flow tests `test_vecsim` and `test_effects_values` did not run on the Mac: RLTest never reached the
  server ("Connection refused") with either valkey or redis-server. Not run, not passed.

## Reads: medians [min-max] over 6 rounds

| build | ef | recall@10 | dist/query | p50 ms | p99 ms | server CPU us/query |
|---|---|---|---|---|---|---|
| today's | 30 | 0.9583 | n/a | 0.961 [0.947-0.963] | 1.217 [1.178-1.464] | 710.0 [695.9-715.0] |
| today's | 40 | 0.9755 | n/a | 1.074 [1.069-1.076] | 1.333 [1.314-1.359] | 774.8 [768.3-781.9] |
| today's | 50 | 0.9847 | n/a | 1.188 [1.180-1.201] | 1.474 [1.456-1.951] | 852.5 [847.9-865.2] |
| before | 20 | 0.9512 | 833.3 | 0.946 [0.936-0.956] | 1.231 [1.214-1.247] | 734.3 [723.6-739.8] |
| before | 30 | 0.9755 | 1074.7 | 1.104 [1.069-1.108] | 1.411 [1.359-1.762] | 834.5 [808.3-841.2] |
| before | 40 | 0.9862 | 1303.3 | 1.234 [1.220-1.248] | 1.591 [1.555-1.667] | 921.6 [912.4-936.7] |
| change 1 | 20 | 0.9512 | 833.3 | 0.911 [0.885-0.931] | 1.169 [1.124-1.204] | 694.8 [671.7-709.5] |
| change 1 | 30 | 0.9755 | 1074.7 | 1.051 [1.011-1.058] | 1.322 [1.280-1.343] | 782.2 [747.8-796.3] |
| change 1 | 40 | 0.9862 | 1303.3 | 1.161 [1.129-1.176] | 1.471 [1.430-1.512] | 859.2 [828.4-872.3] |
| change 1+2 | 20 | 0.9512 | 833.3 | 0.891 [0.875-0.908] | 1.138 [1.127-1.155] | 680.6 [665.2-696.0] |
| change 1+2 | 30 | 0.9755 | 1074.7 | 1.027 [1.010-1.040] | 1.301 [1.257-1.404] | 769.1 [745.0-781.0] |
| change 1+2 | 40 | 0.9862 | 1303.3 | 1.142 [1.129-1.167] | 1.448 [1.411-1.477] | 839.6 [829.9-856.8] |

All three of ours have the same recall and the same mean distances per query at every ef: the changes
touch only where the data lives.

**At equal recall** (0.9755: ours ef 30, today's ef 40), per-round ratios to today's ef 40 in the same round:

| build | p50 ms | p50 / today's | p99 ms | server CPU us/query | CPU / today's |
|---|---|---|---|---|---|
| today's ef 40 | 1.074 [1.069-1.076] | 1 | 1.333 [1.314-1.359] | 774.8 [768.3-781.9] | 1 |
| before | 1.104 [1.069-1.108] | 1.028 [0.996-1.033] | 1.411 [1.359-1.762] | 834.5 [808.3-841.2] | 1.074 [1.052-1.083] |
| change 1 | 1.051 [1.011-1.058] | 0.978 [0.941-0.986] | 1.322 [1.280-1.343] | 782.2 [747.8-796.3] | 1.011 [0.956-1.028] |
| change 1+2 | 1.027 [1.010-1.040] | 0.956 [0.945-0.968] | 1.301 [1.257-1.404] | 769.1 [745.0-781.0] | 0.994 [0.970-0.999] |

**Paired, ours against ours, same round** (median [min-max], sign count of 6):

| ratio | ef | p50 | p99 | server CPU |
|---|---|---|---|---|
| change 1 / before | 20 | 0.963 [0.942-0.983], 6/6 < 1 | 0.940 [0.921-0.982] | 0.948 [0.928-0.959] |
| change 1 / before | 30 | 0.952 [0.914-0.990], 6/6 | 0.937 [0.748-0.955] | 0.941 [0.897-0.971] |
| change 1 / before | 40 | 0.939 [0.915-0.964], 6/6 | 0.912 [0.885-0.966] | 0.921 [0.902-0.956] |
| change 1+2 / change 1 | 20 | 0.978 [0.973-0.996], 6/6 | 0.981 [0.946-1.006] | 0.983 [0.958-1.000] |
| change 1+2 / change 1 | 30 | 0.977 [0.968-1.029], 5/6 | 0.980 [0.961-1.097] | 0.978 [0.967-1.044] |
| change 1+2 / change 1 | 40 | 0.989 [0.970-1.017], 4/6 | 0.983 [0.954-1.023] | 0.985 [0.956-1.015] |
| change 1+2 / before | 30 | 0.935 [0.921-0.961], 6/6 | 0.921 [0.741-1.000] | 0.921 [0.907-0.939] |

Per-round p50 at ef 30 (rounds 1-6): before 1.106 1.069 1.103 1.108 1.106 1.069; change 1 1.011 1.018 1.049
1.054 1.053 1.058; change 1+2 1.040 1.010 1.026 1.021 1.028 1.028; today's ef 40 1.074 1.069 1.074 1.072 1.076
1.073. Change 1 drifts upward over the rounds (1.011 -> 1.058) while the others do not; the cause is not
established. Before is bimodal (1.069 in rounds 2 and 6, where it ran last in the round, 1.103-1.108
otherwise).

## Memory (used_memory after the build, 200k nodes)

| build | loaded | indexed | loaded - empty, per node |
|---|---|---|---|
| before | 495,293,672 | 492,509,896 | 2461.1 B |
| change 1 | 488,893,576 | 486,108,744 | 2429.1 B |
| change 1+2 | 490,093,528 | 487,305,000 | 2435.1 B |

- change 1 - before: **-32.0 B per vector** (used_memory, both stages; allocator_allocated -35.0).
- change 1+2 - change 1: **+6.0 B per entity**; change 1+2 - before: -26.0 B per node.
- Both match jemalloc's size classes exactly. Before, a vector is an Arc (24 B, class 32) plus a ThinVec
  (16 + 512 B, class 640) = 672 B; change 1 is one 576-B allocation, class 640 = 640 B. A 64-entity block
  was 3200 B in four allocations (Arc'd struct 128 + slots 512 + entries 128 x 12 = 1536 + Values 64 x 16 =
  1024); change 2's single block is 64 + 512 + 1536 + 1024 = 3136 B, class 3584: +384 B per 64 entities =
  +6 B per entity. So change 2's per-entity store cost here is 56 B (3584 / 64) against 50 B before.
- Of change 1's 640 B per 128-dimension vector, 512 B are data; the rest is the 64-B header and the 640
  class's rounding (576 -> 640). Any header from 1 to 128 B lands in the same class at this dimension.
- RSS differences between builds are noise at this size (+33 to -60 B per node across stages, both signs).
- Ours' "indexed" used_memory is 2.8 MB *below* "loaded" in all three builds, while today's rises 209 MB
  (to 704 MB). Ours' index graph does not show in used_memory on these builds; why is not established. It is
  the same index code in all three of ours, so the differences above stand, but 704 vs 487 MB is not an
  index-memory comparison.

## Perf split (one profile per build, 5,000 queries, cpu-clock 10 kHz; us/query = samples x 0.02)

The VM has no PMU, so these are cpu-clock samples; a stalled load is charged to the instruction after it.
Categories from G1's `cats.py`, then the two fetch functions (`score_batch`, into which the early prefetch
is inlined, and `vec_f32_staged`) and `search_into` split by annotate.

| us/query at ef 30 (ours), ef 40 (today's) | today's | before | change 1 | change 1+2 |
|---|---|---|---|---|
| store chain (directory, block, slot, entries, Value; before also Arc) | n/a | 125.3 | 110.3 | 75.1 |
| first line (before: the ThinVec header) / data-prefetch issue (ours) | n/a | 107.3 | 58.5 | 57.4 |
| other in the two fetch functions | n/a | 27.7 | 26.2 | 27.1 |
| distance kernel | 100.9 | 46.7 | 58.8 | 59.9 |
| visited stamps (`search_into`) | (in loop) | 52.5 | 50.8 | 50.6 |
| rest of `search_into` and the loop | 152.5 (vecsim loop) | 55.8 | 54.9 | 55.5 |
| **search total** | **253.4** | **415.4** | **359.5** | **325.6** |
| search per distance | ~0.244 (P1's count, 1,037.7) | 0.387 | 0.335 | 0.303 |
| whole process per query (under perf) | 825.1 | 898.8 | 851.2 | 818.0 |
| everything outside the search | 571.7 | 483.4 | 491.7 | 492.4 |

At ef 40 the search totals are 494.8 / 429.0 / 401.7 us (0.380 / 0.329 / 0.308 us per distance; before's
0.380 matches P1's 0.376-0.391).

- Store chain, by stage (percent of each function's samples): before's `score_batch` 51% chain (directory
  7.7, block 5.8, slot 7.7, entries 11.7, heap length 4.5, Value 8.2, Arc 5.3) and 34% first line; its
  `vec_f32_staged` 45% chain, 49% first line. Change 1: 53% and 61% chain, 28% and 33% on the data prefetch.
  Change 1+2: `score_batch` 49% chain (directory 8.4, header + slot 21.6, entries 15.6, Value 3.4), 29% data
  prefetch; `vec_f32_staged` 45% chain (directory 4.9, header + slot 14.9, entries 20.9, Value 3.9), 46%
  data prefetch. Change 2's chain is shorter by one dependent load, the block struct's region pointers.
- The first-line stall is gone with change 1: no instruction after the Value read waits on the vector's
  header. The time that remains in the fetch lands on the instruction after the burst of data `prfm`s.
  Reading that as prefetch-queue saturation is a guess; there are no counters to confirm it.
- The distance kernel rises from 46.7 to 58.8 / 59.9 us/query: before, the stalled header read brought the
  data's first line in ahead of the kernel; now some of the data's misses are paid in the kernel.
- Visited stamps: the u32 load from a table indexed by the neighbour id, compared with a stack-held epoch
  (`ldr w11, [x8, x0, lsl #2]; cmp w11, w9` after the neighbour-id load and its bounds check), about 49% of
  `search_into` in all three builds, 51-53 us/query. Unchanged by these changes, as expected.
- Ours' search is still 72 us/query over today's (325.6 vs 253.4), but everything outside the search is 79
  us/query under today's, which is why change 1+2 ends level with today's in server CPU.

## The flat-copy control (VFLAT 1|2: a diagnostic, never ours)

3 interleaved rounds, 5,000 queries per cell (the first 5,000, so recall 0.9745 at ef 30 differs from the
10k figure), P1's early prefetch off (`VP1 EARLY 0`) in all cells, so mode 0 here is not the configuration of
the main rounds. Mode 0 = ours as built (the store); mode 1 = **control**: distances from a flat copy, no
store chain; mode 2 = **control**: the store chain walked to the Value, data read from the flat copy.

| build | mode | ef | p50 ms | p50 / mode 0 | server CPU us/query | CPU / mode 0 |
|---|---|---|---|---|---|---|
| today's | n/a | 40 | 1.087 [1.085-1.093] | | 791.7 [788.3-797.4] | |
| before | 0: ours | 30 | 1.128 [1.116-1.135] | 1 | 868.9 [851.1-869.3] | 1 |
| before | 1: control, flat only | 30 | 0.942 [0.927-0.943] | 0.835 [0.817-0.845] | 687.7 [676.9-695.0] | 0.791 [0.779-0.817] |
| before | 2: control, chain + flat data | 30 | 1.087 [1.081-1.092] | 0.963 [0.958-0.974] | 825.9 [823.8-826.7] | 0.951 [0.948-0.971] |
| change 1 | 0: ours | 30 | 1.053 [1.029-1.062] | 1 | 798.8 [768.9-811.3] | 1 |
| change 1 | 1: control, flat only | 30 | 0.967 [0.961-0.969] | 0.913 [0.911-0.942] | 713.2 [710.5-717.0] | 0.889 [0.879-0.933] |
| change 1 | 2: control, chain + flat data | 30 | 1.077 [1.051-1.077] | 1.022 [1.014-1.023] | 809.9 [791.7-818.6] | 1.014 [1.009-1.030] |
| change 1+2 | 0: ours | 30 | 1.016 [1.010-1.032] | 1 | 764.8 [759.1-772.8] | 1 |
| change 1+2 | 1: control, flat only | 30 | 0.949 [0.947-0.958] | 0.932 [0.928-0.940] | 694.5 [684.9-706.8] | 0.908 [0.902-0.915] |
| change 1+2 | 2: control, chain + flat data | 30 | 1.052 [1.038-1.061] | 1.028 [1.021-1.042] | 799.2 [773.2-803.8] | 1.040 [1.019-1.045] |

ef 40 shows the same pattern (mode 1 / mode 0 p50: 0.847, 0.904, 0.924); full table from
`spike/va/vflat_table.py`.

- The control's gap over the store shrinks from 16.5% of p50 (before) to 8.7% (change 1) and 6.8%
  (change 1+2); in server CPU from 181 to 86 to 70 us/query.
- Mode 2 (chain, then the flat copy's data) was faster than the store before (0.963) and is slower with
  either change (1.022, 1.028): once the Value points at the data, reading the data from the Value's own
  pointer beats reading it from a separate copy.

## THP on (one round set)

Two interleaved rounds after restarting all four servers with `--disable-thp no` (the kernel's THP is
`always`), loading and indexing again; rows in `spike/va/out/va_thp.jsonl`. THP took effect: AnonHugePages
after the build 250-338 MB per server, against 2-4 MB in the main rounds. The first cells of round 1 ran
while the 1-minute load average was still decaying from the index builds (6.3 -> 1.5); round 2 ran at
0.8-1.9 and agrees with round 1.

| build (THP on) | p50 ms at recall 0.9755 | p50 / today's | p99 ms | server CPU us/query | CPU / today's |
|---|---|---|---|---|---|
| today's ef 40 | 1.045 [1.037-1.053] | 1 | 1.296 [1.287-1.306] | 747.8 [739.9-755.7] | 1 |
| before ef 30 | 1.125 [1.122-1.128] | 1.077 [1.066-1.088] | 1.426 [1.423-1.430] | 857.3 [856.0-858.6] | 1.147 [1.133-1.160] |
| change 1 ef 30 | 1.064 [1.056-1.071] | 1.018 [1.017-1.019] | 1.341 [1.335-1.346] | 801.0 [796.8-805.3] | 1.071 [1.066-1.077] |
| change 1+2 ef 30 | 1.018 [1.013-1.022] | 0.974 [0.970-0.977] | 1.270 [1.269-1.271] | 762.3 [762.3-762.4] | 1.020 [1.009-1.030] |

- THP helps today's (p50 1.074 -> 1.045 ms, server CPU 774.8 -> 747.8 us) and not ours (before 1.104 ->
  1.125, change 1 1.051 -> 1.064, change 1+2 1.027 -> 1.018). These are different processes and layouts
  from the main rounds, two rounds only, so the per-build shifts are not established; the direction (today's
  gains, ours do not) is.
- With THP on, change 1+2 is the only one of ours under today's in p50 (0.974), and its CPU is 2% over.
- Paired at ef 30 (2 of 2 rounds below 1 each): change 1 / before 0.945, change 1+2 / change 1 0.957.
- Memory: used_memory differences are unchanged (-32.0 and +6.0 B per node); RSS after the build is 132-168 MB
  higher per server than without THP.

## Single-node SET and read by id (one pass of 10,000 each, one client)

| build | SET p50 ms | SET p99 ms | SET server CPU us | read p50 ms | read p99 ms | read server CPU us |
|---|---|---|---|---|---|---|
| before | 0.2794 | 0.4167 | 210.4 | 0.1826 | 0.3042 | 102.6 |
| change 1 | 0.2778 | 0.4126 | 210.1 | 0.1839 | 0.2887 | 105.4 |
| change 1+2 | 0.2798 | 0.4202 | 213.4 | 0.1848 | 0.2929 | 108.7 |
| today's | 0.2591 | 0.3935 | 187.5 | 0.1914 | 0.3091 | 109.8 |

`SET n.x = $v` on random nodes adds a new attribute, so under change 2 the first SET into each block
reallocates and copies it. No difference among ours is visible in p50 or p99 at this resolution; read server
CPU rises 102.6 -> 105.4 -> 108.7 us, but this is one pass each, not interleaved, so that difference is not
established.

## What the numbers do not establish

- 200k only, ARM (Ampere Altra) only, one client, sequential queries; not 1M, not x86, not concurrency.
- No hardware counters (the VM has no PMU): the perf split is cpu-clock with skid; the prefetch-saturation
  reading of the time on the data `prfm`s is a guess.
- One profile per build (5,000 queries); the split has no spread.
- Change 2 over change 1 is a 2-2.5% effect, not resolved in every round (5 of 6 at ef 30, 4 of 6 at ef 40).
- Change 1's upward drift across rounds is unexplained; before's bimodality likewise.
- Today's distance count was not measured here (the per-distance figure uses P1's uprobe count).
- The memory figures are specific to jemalloc's size classes and to 128 dimensions with two properties per
  node; other dimensions or allocators round differently. Ours' index graph is not visible in used_memory.
- Index build times (before 50.6 s, change 1 45.1 s, change 1+2 38.6 s, today's 27.6 s) are not a comparison:
  before and change 1 were built concurrently, change 1+2 alone.
- SET and read-by-id: one pass each, not interleaved.
- The flow tests did not run; `test_functions.py` has no vecf32 tests.
- The VFLAT cells run with P1's early prefetch off, so their mode 0 is not the main rounds' configuration.

## Commits (local, `spike/vector-engine`)

- f76875f7e spike(VA): change 1, each vecf32 in one allocation
- f9cb13708 spike(VA): change 1, test modules import F32Vector
- 2c78f5f2c spike(VA): change 2 over change 1, each attribute-store block in one refcounted allocation
- the commit holding this report: `spike(VA): report, driver, scripts and raw outputs`
