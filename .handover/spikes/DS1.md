# DS1: the merge's delete step in chunks (#4030)

Branch `spike/vector-delete-chunks` (worktree `vector-merge-mem`, from `6a9936642`), local only. Ran 13:11 to 13:48 IST by
`date` (about 36 of 60 minutes, build included), on the Mac (10 cores, 32 GiB, Homebrew clang, rustc 1.100.0,
`redis-server` with `malloc=libc`). One run per arm. Driver `spike/ds1/ds1.py` (M1's `spike/m1/m1.py` with arms),
table `spike/ds1/table.py`, RSS watchdog `spike/ds1/watch.py`. Raw rows, 50 ms samples, the tests' logs, the module
hashes and the table are in `spike/ds1/out/`. `out/failed_start/` holds the first launch's tracebacks: it ran on the 200k file. Every server I started is stopped (ports 26921-26925 and 26931-26932,
plus a smoke on 26929).

**Bottom line.**

**Delete step in chunks of 20,000:**
- **Peak.** The merge peaks at **+329.6 MiB** above its start, against **+1,176.1** as built (round 2: +329.6 against
  +1,177.6). These are live bytes.
- **Split, chunked:** main' 273.1, one chunk's guard candidates and headers 18.5, the deleted and affected sets 3.1,
  allocator rounding of main''s copied blocks about 34.
- **Split, as built:** main' 273.1, the delete step 870.0 (new lists 190.4, guard candidates 639.1, headers 35.7,
  sets 4.8), rounding about 33.
- **Time.** The delete step takes **25.0 s against 22.4 s** on 1 thread (round 2, load average 4.4; indicative only).
  That is +12%, and the guard pass's recomputed candidates account for it: 3.33 s against 0.56.
- **main' is identical: yes.** At 1M its fingerprints after the step and at the merge's end are equal to as built.
  In the test every list and in-degree is equal for chunks of 1 to 500 on 1 and 4 threads, and the test fails on
  the planted bug.

**So chunking does bound the peak.** The delete step's share no longer grows with the number of affected nodes
(779,752 here), only with the chunk. Chunks of 5,000 peak at +319.0, where the last insert round (8.5) is the largest
transient. On 4 threads: +332.6 against +1,182.5. What is left of the peak is main' itself, a copy of every block of
main's records: 273.1 MiB plus about 34 of size-class rounding.

## Is this branch's delete step the same as `d264fa4f9`'s?
Yes, as far as this question goes. `git diff 6a9936642 d264fa4f9 -- graph/src/index/falkordb/vector.rs` is +13,980 /
−4,067 lines, all of it from later spikes (PL5 to PL10, AR, VL1).
- **The step itself.** It is `merge` at lines 3133-3255 on `6a9936642` and 7984-8095 on `d264fa4f9`. The only
  difference is M1's counters and pause, which this branch has and `d264fa4f9` does not.
- **What it calls.** These are byte-identical in both: `robust_prune`, `pool_batch`, `par_map`, `set_list`,
  `note_prune`, `links`, `vec_of`, `delstep`, and arms B, C and D.
- **One difference underneath.** On `d264fa4f9`, `Records::set` and `Records::remove` log each edit for VL1 when a
  thread-local switch is on. It is off by default, so the only cost is one thread-local read per call. It changes
  neither the lists nor the memory the step holds.

## The change (commits `6b58fce46`, `833450e58`)
- **The switch.** `FALKORDB_VECTOR_DELETE_CHUNK=n` changes arm A only. Unset or 0 runs the step as built.
  `delete_step_chunked` does three things in order:
  - It makes main' and applies the deletes first. The build as shipped does that after the repairs.
  - It repairs at most n affected nodes at a time, with arm A's exact code, reading the old main (which is
    immutable). It sets their new lists in main' in `affected` order, then drops them.
  - **The guard then runs once every list is set, as built.** Each node's guard candidates are recomputed from the
    old main, one chunk at a time and in parallel. They are filtered to drop ids already in the node's list and the
    entry, then checked serially against main''s in-degrees.
- **Candidates are recomputed, not freed per chunk.** The brief has the step free its candidates after each chunk.
  The as-built guard, though, checks in-degrees after *every* list is set, and a node with no in-link after chunk k
  can gain one from chunk k+1. So a guard that runs per chunk gives a different main'. Planted bug 30 is exactly
  that, and the test catches it. The cost is a second pass that reads the old main's lists, with no distance
  computations.
- **"Size the candidates by length" was not done.** The chunked step holds candidates for one chunk at most, so
  capacity against length is bounded by the chunk: 18.0 against 8.8 MiB at 20,000. The as-built arm was left
  unchanged as the control. M1's counter estimates that sizing by length would save 213 MiB as built
  (639 → 426); that was not measured.
- **Counters.** VSTATS `ds1_*` gives:
  - the chunk size;
  - the step's wall time minus the M1 pause inside it;
  - its CPU (this thread, plus the workers' when they ran);
  - the guard pass's wall time;
  - FNV-1a fingerprints of main''s lists after the step and at the merge's end.
- **The fingerprint bug and the second round.** Round 1 ran with full 64-bit fingerprints. VSTATS replies are
  i64, and the reply clamps anything above i64::MAX, so all of round 1's fingerprints read `7fffffffffffffff`. I
  rebuilt with 62-bit fingerprints (`833450e58`) and ran round 2 for A1 and K20k1.
- **One side effect on the as-built arm.** The refactor put the as-built step in a block, so its lists and candidates
  are now freed at the end of the step instead of when the merge returns. M1's phase 3 read +1,176 MiB; here it reads
  +310. So the as-built peak now comes at the end of the guard (+1,176.1) instead of in the last insert round
  (M1: +1,184.6, which includes that round's 8.5 MiB). The 870 MiB the step holds is the same in both.

### The test: does chunking change main'? (`ds1_delete_step_chunks_same_main`)
- **Setup.** A main of 6,000 random 16-d vectors with M 4 (R 8, a low degree, so the guard has work). 25% are deleted
  and 300 inserted, all in one frozen graph.
- **The check.** Each chunked merge's main' is compared with the as-built one on every list, every in-degree, the
  entry, the counts, and no_room / stranded / rescued / lost. That is done for chunks of 1, 7, 64 and 500, on 1 and
  4 threads.
- **Result.** It passes: 0 of 6,300 lists differ in all 8 cases (`out/test_ok.log`). With `DS1_BUG=30`, the guard
  after each chunk, it fails at its first case: 23 lists and 20 in-degrees differ (`out/test_bug30.log`, exit 101).
- **A first version proved nothing.** It used M 16 and 5% deletes. There the guard never fired, and the planted bug
  passed too, so I rebuilt the test as above.

## How it was run
- **M1's 1M cell, M1's settings.** B0's env plus GUARD 2, DUP 1, WALK 1, W_LBUILD 64, F 4096 and delete step A. The
  M1 pause is 3 s.
  - Load: 980,000 SIFT vectors, then CREATE VECTOR INDEX by C1's batched build on 4 threads.
  - Cell 1: 8,192 inserts and a merge.
  - Cell 2: 49,410 deletes (5% of 988,193) and 12,288 inserts reusing the deleted nodes' vectors, then the merge
    measured here.
- **The data had to be fetched again.** The only SIFT file left on the Mac has 200,000 vectors; M1's 1M file was
  in a scratchpad lost when the Mac rebooted. I downloaded SIFT1M (`sift_base.fvecs`, texmex). Its first 200,000
  vectors are byte-identical to the local 200k file.
- **Round 1: all five arms at once, to fit the cap.** Each arm had its own server; servers loaded and built
  together, and the five deletes-cell merges started within 1 s of each other.
  - Module sha256 `d0297822…` (64-bit fingerprints).
  - Load average at the merges: 6.6 (1 min) at the start, 6.9 to 9.6 at the end.
  - Peak RSS sum 6.9 GiB, under the 12 GiB cap.
- **Round 2: A1 and K20k1 again, alone.**
  - Module `c1d497ac…` (62-bit fingerprints).
  - Deletes by id seek (`UNWIND ... WHERE id(n) = i`), which is the same set in the same ascending order; M1's IN
    list scans every node per batch and took 10 minutes here.
  - Both servers ran together. Load average 4.4 at the merges' start, 3.7 at the end.
- **RSS is not usable this run.** macOS's compressor held about 979,000 pages (`memory_pressure`) while the servers
  idled through the deletes. Their RSS before the merge was 490 to 550 MiB against 1,110 MiB of live bytes, and the
  merge's touches brought compressed pages back. So "RSS over start" (A1: +1,774) overstates growth, and it is not
  comparable to M1's +1,093. Live bytes (`used_memory`, every Rust allocation through `RedisModule_Alloc`) are the
  measure below.

## Results: the deletes merge at 1M, MiB above its start
Arms: A = as built, K = chunked; the last digit is merge threads. Round 1 ran all five arms at once; round 2 is
"r2". Live bytes are `used_memory`. "Rest" is the peak minus the parts named, about M1's 33.9 MiB of size-class
rounding (30,881 copied blocks of 9,088 B, each in a 10,240 B class).

| arm | peak live over start | where the peak is | main' | delete step alive at the peak | insert round at the peak | rest |
|---|---|---|---|---|---|---|
| A1 | **+1,176.1** | end of the guard (43.5 s) | 273.1 | 870.0 (lists 190.4, candidates 639.1 [426.2 by length], headers 35.7, sets 4.8) | 0 | 32.6 |
| r2 A1 | **+1,177.6** | end of the guard (28.0 s) | 273.1 | 870.0 (same) | 0 | 34.1 |
| K20k1 | **+329.6** | guard pass (43.7 s) | 273.1 | 21.6 (one chunk's candidates 18.0 [8.8 by length], headers 0.5, sets 3.1) | 0 | 34.5 |
| r2 K20k1 | **+329.6** | guard pass (30.1 s) | 273.1 | 21.6 (same) | 0 | 34.5 |
| K5k1 | **+319.0** | last insert round (55.5 s) | 273.1 | 3.1 (sets; one chunk's candidates are 4.9, held earlier) | 8.5 | 33.9 |
| A4 | **+1,182.5** | end of the guard (22.0 s) | 273.1 | 876.4 (headers 42.1: 4 threads' result vectors) | 0 | 32.6 |
| K20k4 | **+332.6** | guard pass (25.1 s) | 273.1 | 22.3 (headers 1.2) | 0 | 36.8 |

The input sets (0.4) are counted in every row.

| arm | delete step wall s, without the pause | its CPU s | of which the guard pass, wall s | load avg (1 min) at merge start / end | main' identical to as built | peak RSS over start (not usable, see above) |
|---|---|---|---|---|---|---|
| A1 | 38.44 | 32.12 | 0.85 | 6.6 / 7.4 | (control) | +1,773.6 |
| K20k1 | 41.64 | 35.39 | 4.10 | 6.6 / 6.9 | not readable (clamped); counts equal | +911.2 |
| K5k1 | 42.37 | 35.80 | 4.12 | 6.6 / 7.4 | not readable (clamped); counts equal | +919.0 |
| A4 | 17.04 | 37.62 | 0.89 | 6.6 / 8.9 | (control) | +1,034.3 |
| K20k4 | 13.95 | 41.67 | 2.40 | 6.6 / 9.6 | not readable (clamped); counts equal | +863.8 |
| r2 A1 | **22.37** | 22.07 | 0.56 | 4.4 / 3.7 | (control) | +610.6 |
| r2 K20k1 | **25.00** | 24.68 | 3.33 | 4.4 / 3.7 | **yes**: after the step `2a1e77accfbec35e`, at the end `2d40443c97cbc20f`, both equal to A1's; both started from the same main (`37f2b2fdf7e3f5d0`) | −124.9 |

- **What "counts equal" covers.** Every round-1 arm has the same deleted (49,410), inserted (12,289), affected
  (779,752), no_room / stranded / rescued / lost (0), blocks copied (30,882) and main' bytes (273.1).
- **The time cost.** It is the guard's second pass over the old main. On 1 thread it adds 2.6 to 3.7 s of CPU (+10
  to 12%) to a 22 to 32 s step. On 4 threads it adds 4.0 s of CPU (+11%), and A4 against K20k4's wall times (17.0
  against 14.0 s) is noise from five merges running at once.
- **The whole merge.** It takes 38.3 s against 40.8 s in round 2. That includes the five 3-s M1 pauses inside it.

## What this does not establish
- **Platform.** This is the Mac with libc malloc only. The live-byte split does not depend on the allocator; RSS
  this run is unusable. In round 1 the compressor kept the idle servers below their live bytes. In round 2 they
  started at 2.1 GiB, 1.0 GiB above live, from memory the allocator kept after the deletes. Not measured on ARM or
  Linux.
- **Not M1's as-built peak.** This branch's as-built arm frees the step's lists at the end of the step; M1 held them
  until the merge returned. Under M1's lifetime the as-built peak is about 8.5 MiB higher (M1: +1,184.6). The chunked
  arm is unaffected.
- **Timing is indicative only.** One run per arm, on a shared Mac. In round 1 all five merges ran at once; in round 2,
  two. I did not check what else was running, VE1 included.
- **main' identity at 1M is shown for one arm only:** K20k1 on 1 thread (round 2). K5k1, A4 and K20k4 match on
  counts only, because their fingerprints were clamped. The test covers chunks of 1 to 500 on 4 threads with every
  list compared, but on a 6,000-node graph.
- **One guard path is untested.** At 1M, and in the test, the guard never ran out of room (no_room 0). The test
  exercises the guard's appends (planted bug 30 changes 23 lists), but not its no-room path under chunking.
- **Round 2 deleted by id seek, not M1's IN list.** It is the same set, in the same ascending order. Round 1's main
  is not shown to equal round 2's, since round 1's fingerprints were clamped. Within each round the arms started
  from equal state: equal counts in round 1, an equal fingerprint in round 2.
- **Byte counts.** The per-chunk sizes come from lengths and capacities, not from per-allocation counts. Spikes
  shorter than the 50 ms sampling interval would be missed.
- **Not tested:** readers holding old versions during the merge; any change to main' itself, which is now what is
  left of the peak.

## Commits
- `6b58fce46`: the switch, `delete_step_chunked`, the `ds1_*` counters, the test with planted bug 30, the driver, the
  watchdog and the table.
- `833450e58`: 62-bit fingerprints, the driver's id-seek deletes for round 2, and the table for both rounds.
- `f6af3af05`: this report and `spike/ds1/out/`; the next commit adds the watchdog's wider port range (26921-26940, used in round 2) and this line.
- Clippy was not run on this branch (M1 reported 43 pre-existing errors with rustc 1.100).
