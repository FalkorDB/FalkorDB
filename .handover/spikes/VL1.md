# VL1: rows of their own length packed inside today's blocks (#4030)

Follows GB1. A graph's links read as a CSR took 0.55-0.59x the records' memory and read in
0.935-0.945x their time on ARM. A CSR is rebuilt, not edited. VL1 asks whether packing rows of
their own length inside today's blocks keeps those gains, and what block writes then cost under
copy-on-write. Today's directory, blocks of 32 ids and presence bitmap stay as they are. Only the
inside of a block changes: a row's links sit back to back instead of in 71 padded slots.

Two machines:
- **ARM, the measurement:** `lab-vl1-arm`, 13:52-14:04 IST.
  - t2a-standard-16: 16 Neoverse-N1 cores, 62 GB, Debian 12 (kernel 6.1, 4 KB pages),
    `--max-run-duration 6h`, termination DELETE.
  - Nothing else ran on it. Load averages, sampled every 20 s, were 1.6-3.6: the index build's 4
    threads. The searches and replays measured run on one thread.
  - Built (503 s) from the public reference commit `20aa0ea9a`. Its `deps/` pins match the local
    branch's (GraphBLAS `7d4d26327`, LAGraph `d01064de7`, RediSearch `994282d30`, checked).
  - `vector.rs` came from `412ca5d83` (sha256 `8fd0cf1c…`, checked); it is the only file outside
    `spike/` and `.handover/` that differs. The query file was checked too (sha256 `bd4faea0…`).
  - RUSTFLAGS as GB1's. SIFT1M was fetched from the public fvecs, sha256 identical to the Mac's
    (`ac8e11ed…`).
  - A first attempt, at about 08:40 IST, created nothing: gcloud needed an interactive login.
- **The Mac, correctness and first numbers:** Apple M5, shared. Load averages were 2.2-5.4 for
  the reads at 08:37-08:41 IST and 3.4-4.4 for the writes rerun at 08:46-08:48 IST.
  - Built with `cargo +1.100.0 test --release -p graph --no-run`: from the working tree at 08:37
    (committed at 08:38 as `eca303561`) for the reads and first writes, and on `412ca5d83` for
    the writes rerun (binary 08:46).

**Built** (`vl1` in `vector.rs`, never ours as is):
- **Reads.** GB1's graph: one graph by the CREATE INDEX path over the first N SIFT vectors
  (N 200k and 1M), M 32, each record's links sorted once in place. The same links are kept in
  four forms, read at each expansion of `search_into` (a switch, one graph):
  - **A, the records as today:** 71 slots per row, EMPTY-padded; a row's end is found by
    scanning for the first empty slot.
  - **A1, A plus a link count per row:** a `[u8; 32]` in each block's struct, so no scan.
  - **V, packed blocks:** in each block, the k + 1 row offsets as u16, two per word, then the
    rows' links back to back. It sits in today's directory (root, pages of 64 blocks, blocks of
    32 ids, presence bitmap, rank by popcount). A row costs the same chase as A, two half-word
    offsets, and a slice.
  - **A0, a plain Rust CSR:** the GB1 reference.
- Test `packed_rows_reads`:
  - every row checked equal in every form;
  - 1,000 queries at ef 10/40/100, 5 interleaved rounds with the order rotated;
  - results and distance counts checked against A's in every round;
  - `FALKORDB_VECTOR_P1_EARLY=0`, as GB1;
  - then bytes per vector, counted by length (directory: root, plus 16 + 512 B per page; blocks:
    16 B + the struct; data):
    - every form with dense ids;
    - A and V with ids spread 1 in 4 and 1 in 100 (id i relabelled 4i or 100i, its links too,
      every row checked);
    - for a CSR over spread ids, its offsets over the whole id range, computed.
- **Writes, from the real edits** (no synthetic log). `Records::set` and `Records::remove` log
  every edit while logging is on for the calling thread: new row, link appended, row replaced,
  removed. The merge writes main' on its calling thread (its workers only read), so the whole
  merge is captured.
  - Test `packed_rows_writes`: main of N - 4,096 vectors, then the next 4,096 inserted one at a
    time into W (F 4,096). W freezes once into one frozen graph; its edits are logged with a mark
    after each vector (**W2**). Then the real `merge` of that graph into main (4 threads), its
    edits logged (**W1**).
  - Each log is replayed into A (today's `Records`) and V, 5 rounds, the order alternating.
    Round 0 is a warm-up; medians are over rounds 1-4.
  - **W1** replays from the pre-merge main, with a copy held throughout (the published main).
    **W2** replays from empty, the held copy renewed at each mark (one version per vector).
  - Measured: each edit with `Instant`, the wall time, and the blocks and bytes copied, counted
    as `Records` counts them (a block's data + 8, plus directory pages and the root).
  - Every replayed row is checked equal to the real result (main', the frozen graph), so the
    forms agree with each other too.
- The first writes run had V's header rewrite allocate a `Vec` per edit, which is not part of the
  layout. `412ca5d83` encodes the offsets in place and reran the writes. The rerun's numbers are
  the ones below; the first run's are in `packed_rows_writes_{N}.out`: V 11.0 and 23.0 ms in W1,
  17.5 and 12.0 ms in W2. A's moved by 2% or less.

## Results on ARM (the measurement)

- **V keeps part of GB1's read gain on ARM: the part a link count alone gives.**
  - At 1M, V reads in 0.950-0.983x A's time (faster in 4-5 of 5 rounds), A1 in 0.944-0.962x and
    the CSR in 0.910-0.925x.
  - At 200k, V reads in A's time (0.988-1.000x), A1 in 0.977-0.983x and the CSR in 0.953-0.958x.
  - V gains at most what A1 gains (0.3-2.1% less in every cell): no scan for the first empty
    slot. The CSR's further 3-4% at 1M comes from skipping the directory, page, block and rank,
    which V keeps.
  - At 1M, V's and A's five rounds do not overlap at ef 40 (371.6-382.5 against 386.0-404.5 µs).
    They touch at ef 100 (735.7-758.6 against 758.3-774.9) and overlap at ef 10 (153.3-168.8
    against 158.3-178.1).
- **Memory:** the Mac's bytes per vector exactly, for every form and spread (the same graph and
  links per vector, 38.47 and 40.71).
- **The merge's writes (W1): V takes 1.29x A's replay time at 200k and 1.12x at 1M.** The same
  edits as on the Mac, count for count, copy the same blocks; V copies 0.55x and 0.58x the bytes.
  - The real merge took 1,218 ms and 2,717 ms. V's extra 13.9 ms and 19.2 ms are 1.1% and 0.7%
    of it, if the writes cost inside the merge what they cost replayed (not measured).
- **W inserts with a version per vector (W2): on ARM, V is not faster.** It takes 1.13x A's time
  at 200k and 1.03x at 1M, where the two forms' rounds touch (V 48.3-49.8 ms against A
  46.9-48.3). On the Mac V was 0.90x and 0.81x. Copying 0.37x and 0.30x of A's bytes did not pay
  here for V's moves inside a block. Why the machines differ was not measured.
- **Results identical:** ids and distance bits, every round of every cell. Distance counts equal,
  every row equal in all four forms. Every replayed row equals the real main' or the real frozen
  graph.

In-process search time per query on ARM (median of 5 rounds), and each form against A; every cell
differs 0, distance counts equal:

| N | ef | A, records µs | A1, count | V, packed | A0, Rust CSR |
|---|---|---|---|---|---|
| 200k | 10 | 100.6 | 0.982x (5) | 0.988x (4) | 0.958x (4) |
| 200k | 40 | 250.9 | 0.983x (5) | 1.000x (3) | 0.955x (5) |
| 200k | 100 | 500.7 | 0.977x (4) | 0.994x (4) | 0.953x (5) |
| 1M | 10 | 167.1 | 0.949x (5) | 0.952x (4) | 0.916x (5) |
| 1M | 40 | 394.1 | 0.944x (5) | 0.950x (5) | 0.910x (5) |
| 1M | 100 | 769.5 | 0.962x (5) | 0.983x (5) | 0.925x (5) |

In parentheses: rounds faster than A, of 5. GB1's CSR on ARM was 0.961-0.985x at 200k and
0.935-0.938x at 1M, with A at 110-545 and 165-794 µs.

Replays on ARM (median of rounds 1-4; the ranges do not overlap except W2 at 1M, where they
touch). `Instant` ticks every 40 ns here (every round's p50 and p99 is a multiple; a median of four
rounds can fall between):

| log | N | form | wall ms | ns per edit p50 / p99 / mean | blocks copied | bytes copied |
|---|---|---|---|---|---|---|
| W1 | 200k | A | 47.8 | 160 / 6,280 / 618 | 6,100 | 55.5 MB |
| W1 | 200k | V | 61.7 | 320 / 7,300 / 813 | 6,100 | 30.5 MB |
| W1 | 1M | A | 155.8 | 200 / 9,880 / 1,794 | 27,526 | 250.6 MB |
| W1 | 1M | V | 175.0 | 360 / 10,260 / 2,027 | 27,526 | 146.2 MB |
| W2 | 200k | A | 51.9 | 640 / 1,800 / 677 | 53,629 | 477.4 MB |
| W2 | 200k | V | 58.7 | 720 / 1,620 / 778 | 53,629 | 178.0 MB |
| W2 | 1M | A | 47.8 | 760 / 2,560 / 848 | 39,287 | 359.0 MB |
| W2 | 1M | V | 49.0 | 740 / 2,360 / 856 | 39,287 | 107.1 MB |

The edit logs on ARM equal the Mac's in every count (table below). The real merge copied 6,228
of 6,250 and 27,654 of 31,250 blocks, by its own count.

## Results on the Mac (correctness and first numbers)

- **V keeps GB1's memory gain:** 157.8 B per vector at 200k and 166.7 B at 1M, against A's
  285.8 B (0.55x and 0.58x). That equals a CSR to within 0.1 B: V's offsets are 17 words per
  block (about 2 B per vector) where a CSR's are 4 B per vector, and the directory and block
  structs are about 1.8 B per vector.
- **With spread ids, V keeps the same lead, and a CSR loses it.** At 1 in 4: V 163.4 / 172.4 B
  against A's 291.0 B. At 1 in 100: V 232.0 / 241.0 B against A's 358.2 B. A CSR's offsets over
  the id range would reach 554-563 B per vector at 1 in 100.
  - At 1 in 100 every block holds one id, so each vector carries a whole block struct (48 B) and
    a share of the directory (26 B) in both A and V.
- **On the Mac, V does not keep GB1's read gain:** 1.002-1.047x A's time, slower in all 5 rounds
  in 5 of the 6 cells.
  - A1 reads in A's time (0.986-1.015x), so dropping the scan for the first empty slot saves
    nothing measurable here. V's two half-word offsets cost a little more than that.
  - The CSR read in 0.974-0.991x, as in GB1 on the Mac (0.976-1.007x).
  - GB1 showed the Mac understating ARM's read differences; ARM decides (above).
- **Results identical:** ids and distance bits, every round of every cell. Distance counts were
  equal to A's in every form, and every row was equal in all four forms.
- **The merge's writes (W1) cost V more per edit, and copy about half the bytes.**
  - The same edits copy the same blocks in both forms: 6,100 at 200k and 27,526 at 1M. The
    merge's own count is 128 higher because it counts the 128 blocks its 4,096 new ids create.
  - V copies 0.55x and 0.58x A's bytes.
  - V's replay takes 1.66x A's wall time at 200k and 1.10x at 1M. An edit to a packed row moves
    the rest of the block's links; A writes in place inside its 71 slots.
  - The replayed writes alone are 6-22 ms; the real merge took 300-763 ms in all. V's extra
    4.1 ms at 200k and 1.9 ms at 1M is 1.4% and 0.25% of it, if it costs inside the merge what it
    costs replayed (not measured).
- **W's inserts with a version per vector (W2): V is faster.** V's wall time is 0.90x A's at 200k
  and 0.81x at 1M, because copying dominates. 85% of W2's edits at 200k first copy their block:
  A copies 116.6 KB per inserted vector, V 43.5 KB (at 1M: 87.6 KB and 26.2 KB).
- **No removes in either log.** The 4,096 inserts brought no deletes, so V's remove path ran only
  in its own tests, not on real edits.

In-process search time per query (median of 5 rounds), and each form against A. Mac, every cell
differs 0, distance counts equal:

| N | ef | A, records µs | A1, count | V, packed | A0, Rust CSR |
|---|---|---|---|---|---|
| 200k | 10 | 22.3 | 0.991x (3) | 1.027x (0) | 0.987x (5) |
| 200k | 40 | 60.0 | 0.987x (5) | 1.015x (0) | 0.980x (5) |
| 200k | 100 | 124.1 | 0.986x (5) | 1.002x (2) | 0.977x (5) |
| 1M | 10 | 35.0 | 0.994x (2) | 1.017x (0) | 0.991x (3) |
| 1M | 40 | 89.5 | 1.015x (0) | 1.047x (0) | 0.985x (4) |
| 1M | 100 | 192.7 | 1.002x (3) | 1.035x (0) | 0.974x (5) |

In parentheses: rounds faster than A, of 5.

Bytes per vector, by length (directory + block structs + data; links per vector 38.5 at 200k and
40.7 at 1M):

| N | ids | A, records | A1 | V, packed | CSR |
|---|---|---|---|---|---|
| 200k | dense | 285.8 | 286.8 | 157.8 | 157.9 |
| 200k | 1 in 4 | 291.0 | | 163.4 | 169.9 * |
| 200k | 1 in 100 | 358.2 | | 232.0 | 553.9 * |
| 1M | dense | 285.8 | 286.8 | 166.7 | 166.8 |
| 1M | 1 in 4 | 291.0 | | 172.4 | 178.8 * |
| 1M | 1 in 100 | 358.2 | | 241.0 | 562.8 * |

\* Computed (offsets over the whole id range), not built. Today's `Records::bytes` counts
56,950,960 B at 200k and 284,754,280 B at 1M (284.8 B per vector).

The edits:

| log | N | edits | new rows | link appended | replaced | removed | links written |
|---|---|---|---|---|---|---|---|
| W1, the merge | 200k | 72,595 | 4,096 | 42,027 | 26,472 | 0 | 3,142,203 |
| W1, the merge | 1M | 84,125 | 4,096 | 66,812 | 13,217 | 0 | 3,648,045 |
| W2, W inserts | 200k | 63,167 | 4,096 | 58,983 | 88 | 0 | 1,770,493 |
| W2, W inserts | 1M | 46,083 | 4,096 | 41,956 | 31 | 0 | 956,459 |

Replays (median of rounds 1-4; the A and V ranges do not overlap in any row). Each edit is timed
with `Instant`, whose ticks on this Mac are 41.67 ns (every value is a multiple), so a p50 of 41
or 83 ns is one or two ticks:

| log | N | form | wall ms | ns per edit p50 / p99 / mean | blocks copied | bytes copied |
|---|---|---|---|---|---|---|
| W1 | 200k | A | 6.2 | 41 / 584 / 68 | 6,100 | 55.5 MB |
| W1 | 200k | V | 10.3 | 83 / 688 / 124 | 6,100 | 30.5 MB |
| W1 | 1M | A | 19.6 | 42 / 792 / 215 | 27,526 | 250.6 MB |
| W1 | 1M | V | 21.5 | 84 / 875 / 238 | 27,526 | 146.2 MB |
| W2 | 200k | A | 17.8 | 250 / 500 / 233 | 53,629 | 477.4 MB |
| W2 | 200k | V | 16.1 | 208 / 417 / 207 | 53,629 | 178.0 MB |
| W2 | 1M | A | 14.3 | 250 / 646 / 248 | 39,287 | 359.0 MB |
| W2 | 1M | V | 11.5 | 167 / 417 / 190 | 39,287 | 107.1 MB |

The real merge: 4,096 inserted, one round, 300 / 328 ms at 200k and 763 / 731 ms at 1M (rerun /
first run), 6,228 of 6,250 and 27,654 of 31,250 blocks copied, by its own count. Every replayed
row equals the real main' (W1) or the real frozen graph (W2) in every round.

## What it does not establish

- **Why V's writes compare differently on the two machines.** W2: V took 0.81-0.90x A's time on
  the Mac and 1.03-1.13x on ARM, with the same edits and the same copies. Candidates, none
  measured: the copies' allocations and first-touch page faults under glibc, the moves inside a
  block on Neoverse-N1. W1 is 1.10-1.66x on the Mac and 1.12-1.29x on ARM.
- **The writes inside the merge.** The replay times the row writes alone, back to back, on one
  thread, with warm caches. Inside the merge they sit between searches and prunes. The merge
  itself was not rebuilt on V.
- **Allocator bytes.** Every byte count is by length. Blocks were built exact-fit (shrunk);
  allocator size classes and the spare capacity a splice leaves are not counted. A block is about
  9 KB in A and 5 KB in V.
- **Reads after writes.** V's reads were measured on freshly built blocks. After edits, a block's
  rows are still packed (a splice keeps them contiguous), but that was not measured.
- **Why W2 at 1M has fewer edits than at 200k.** The 4,096 vectors differ (SIFT ids from 995,904
  against 195,904), and so does W's graph. Not examined.
- **Removes, prefetch, sorted links.** No real removes were replayed. P1's early prefetch was off
  in every arm. Links were sorted in every form, as in GB1.
- **One seed, 1,000 queries, SIFT d128, M 32.** u16 offsets cap a block at 65,535 link words; a
  full block here holds at most 32 × 71 = 2,272 links.

## Commits (local, `spike/vector-engine`)

- `eca303561` the `vl1` module (generic directory over the block: `CBlock` for A1, `VBlock` for
  V), its hook in `search_into`, the edit log in `Records::set` and `Records::remove`, tests
  `packed_rows_reads` and `packed_rows_writes`, the VM scripts, the Mac 200k outputs.
- `9630284fe` the Mac 1M outputs, `sum.py`.
- `412ca5d83` V's header rewrite in place (no allocation per edit), the writes rerun
  (`packed_rows_writes_{N}_r2.*`, `run_writes.sh`).
- `e06daf10b` this report, Mac only.
- The next commit: the ARM outputs (`spike/vl1/vm/`) and the ARM section.

The VM `lab-vl1-arm` was deleted at 14:06 IST (instance list empty after). GB1's `lab-gb1-arm` was
deleted at 06:45 IST.
