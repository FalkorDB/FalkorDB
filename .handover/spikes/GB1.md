# GB1: the search's link reads from a GraphBLAS matrix, against the record blocks (#4030), Q1

Asked by design review 1 (12-07): try GraphBLAS as the index's topology storage, under MVCC. The
engineer approved Q1 only, on a VM (12-08); Q2 (building main' as a matrix) and Q3 (writes into a
versioned matrix) wait for it. Under the tiers, main and the frozen graphs never change once
built, so each could be one finished matrix shared by every version with no pending changes. Q1
asks whether the search can read a graph's links from such a matrix about as fast as from the
record blocks: same links, same queries, identical results.

Ran on the Mac (Apple M5, shared, load averages 3.0-4.1) 06:22-06:23 IST, correctness at 200k,
and on `lab-gb1-arm` (t2a-standard-16, 16 Ampere Altra cores, 62 GB, Debian 12, idle,
`--max-run-duration 6h`, termination DELETE; no other work, load averages 2.5-3.6 from the test's
own build threads) 06:36-06:43 IST, the measurement. GraphBLAS 10.5.3 (`deps/` pin
`7d4d26327`), the test's init (JIT off). Binaries: `cargo +1.100.0 test --release -p graph
--no-run` on `1275b2473` (Mac, mtime checked); on the VM, the public reference commit `20aa0ea9a`
(deps at the same pins) with `vector.rs` from `1275b2473` (sha256 checked: the only file outside
`spike/` and `.handover/` that differs), because uploads from the Mac ran at 16-28 KB/s; RUSTFLAGS
as VS1's (libstdc++ last on the link line, RediSearch's unused libuv/spdlog/fmt symbols
unresolved; `graph/build.rs` unchanged). SIFT1M on the VM from the public fvecs, sha256 identical
to the Mac's.

**Built** (`gb1` in `vector.rs`, never ours as is):
- One graph by the CREATE INDEX path over the first N SIFT vectors (N 200k and 1M), M 32, as VS1.
  Each record's links sorted once, in place (a matrix row's order), so every form visits
  neighbours in the same order; W empty, no frozen graphs, no deletes.
- Four forms of the same links, read at each expansion of `search_into` (a switch, one graph):
  - **A, the record blocks** as built today (blocks of 32 ids, presence bitmap, records of 71
    slots).
  - **B, a GraphBLAS matrix through its row iterator.** `GrB_BOOL`, iso, sparse (CSR by row), 32-bit
    indices asked for (row, column and offset hints), built with `GxB_Matrix_build_Scalar` from the
    (row, column) tuples. One `GxB_Iterator` per thread, attached once per search; each expansion
    calls `GxB_rowIterator_seekRow`, then `getColIndex` / `nextCol` per link, through the FFI (the
    library's exported functions; `GraphBLAS.h` also defines them as inline macros, which Rust
    cannot call), into a buffer.
  - **C, the same matrix's own arrays:** a copy unloaded once into a container
    (`GxB_unload_Matrix_into_Container`, then `GxB_Vector_unload` of p and i), read directly: the
    ceiling for a matrix without the per-row API.
  - **A0, a plain Rust CSR** (`Vec<u32>` offsets and links), to tell a CSR's layout from the API.
- Test `graphblas_link_reads`: every row checked equal in all four forms; 1,000 queries at ef
  10/40/100, 5 interleaved rounds with the order rotated (each arm once per round), results and
  distance counts checked against A's in every round; `FALKORDB_VECTOR_P1_EARLY=0` (as VS1).

## Results

- **A matrix read through its row iterator is as fast as the record blocks on ARM:** 0.984-0.999x
  A's time, faster in 4 or 5 of 5 rounds in every cell, at 200k and 1M. On the Mac it was
  1.03-1.04x (faster in 0-1 of 5 rounds): there the three FFI calls per link show.
- **Read as plain arrays, the matrix is faster than the records:** 0.935-0.945x on ARM at 1M
  (faster in 5 of 5 rounds in every cell; the ranges do not overlap A's), 0.935-0.990x at 200k.
  A plain Rust CSR reads the same (0.935-0.938x at 1M), so the gain is the CSR layout, not
  GraphBLAS: a record costs a directory, a page, a block and a rank before its links, then a scan
  for the first empty slot of 71; a CSR row costs two offsets.
- **The links take 0.55-0.59x the memory:** 158 B per vector at 200k and 167 B at 1M (38.5 and
  40.7 links, 4 B each, plus a 4 B offset), against the records' 285 B (71 fixed slots). GraphBLAS
  chose 32-bit row, column and offset indices as asked, and an iso value; its memory is exactly the
  two arrays (offsets `uint32`, indices `int32`), the same bytes as the Rust CSR.
- **Results identical** (ids and distance bits) and **distance counts equal** to A's in every
  round of every cell, on both machines; every row equal in all four forms.
- **Building the matrix from the links** (sorted tuples, `GxB_Matrix_build_Scalar` and a wait,
  GraphBLAS's own threads, JIT off): 11 ms at 200k and 19 ms at 1M on ARM, 5 ms at 200k on the Mac.
  The tuples were made before the timer; the index's own build took 37 s and 296 s.

In-process search time per query (median of 5 rounds), and each form against A:

| machine | N | ef | A, records µs | B, iterator | C, the matrix's arrays | A0, Rust CSR |
|---|---|---|---|---|---|---|
| ARM | 200k | 10 / 40 / 100 | 110 / 259 / 545 | 0.985x / 0.994x / 0.987x | 0.942x / 0.990x / 0.935x | 0.961x / 0.985x / 0.962x |
| ARM | 1M | 10 / 40 / 100 | 165 / 395 / 794 | 0.999x / 0.996x / 0.984x | 0.935x / 0.945x / 0.937x | 0.937x / 0.935x / 0.938x |
| Mac | 200k | 10 / 40 / 100 | 25 / 73 / 137 | 1.044x / 1.033x / 1.035x | 0.960x / 0.966x / 1.027x | 0.976x / 1.007x / 0.990x |

Rounds faster than A (of 5), ARM 200k / 1M: B 4-4-4 / 4-4-5, C 5-5-4 / 5-5-5, A0 5-5-4 / 5-5-5 (ef
10 / 40 / 100). Mac (shared, loaded; correctness was its purpose): B 0-1-1, C 3-3-3, A0 4-2-3.

Links per vector:

| N | links per vector | records | matrix (`GxB_Matrix_memoryUsage`) | its arrays (p + i) | Rust CSR |
|---|---|---|---|---|---|
| 200k | 38.5 | 284.8 B | 157.9 B | 157.9 B | 157.9 B |
| 1M | 40.7 | 284.8 B | 166.8 B | 166.8 B | 166.8 B |

## What it does not establish

- **Writes, and the matrix under MVCC.** The matrix here is finished and never changes. W, the
  merge's build of main' (Q2) and writes through a versioned matrix's pending changes (Q3) are not
  measured.
- **The iterator through inline code.** B calls the library's exported functions through the FFI,
  three calls a link. C callers get them as inline macros over the iterator's struct; a Rust port of
  those macros would sit between B and C. Not built.
- **Prefetch.** P1's guessed-expansion prefetch was off in every arm (as VS1). The records' guessed
  record can be prefetched; through the iterator nothing can be.
- **Sorted links.** Every form read the links in ascending id order (a matrix row's order); today's
  records keep them in prune order. Recall at ef 10 differs from VS1's for that reason, equally in
  every arm.
- **End-to-end.** The search alone, in-process, one thread. One seed, 1,000 queries, SIFT d128, M 32.
- **Indices past 2^31 rows,** where GraphBLAS would use 64-bit indices (8 B a link).
- **What a CSR costs to keep.** Rows of their own length are cheap to read but are rebuilt, not
  edited in place: the memory and read gains hold for graphs built once (main, frozen); whether
  the merge can build main' as arrays at the records' cost is Q2.

## Commits (local, `spike/vector-engine`)

- `1275b2473` the `gb1` module, its hook in `search_into`, test `graphblas_link_reads`, the VM
  scripts, the Mac 200k outputs.
- The next commit: the VM outputs (`spike/gb1/vm/`), `build_git.sh`, `sum.py`, this report.

The VM `lab-gb1-arm` was deleted at 06:45 IST (instance list empty after).
