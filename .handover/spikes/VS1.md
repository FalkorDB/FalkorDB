# VS1: a prototype vector store separate from the attribute store (#4030)

Asked by the engineer (12-07), reopening decision 20 as a spike only: can a store with
copy-on-write pages of about 4 KB, indexed directly by entity id, read as fast as change 1, and
what do a SET and its memory cost? It is also the disk-friendly shape (lifetime per page, packed
floats) and would make change 1's own pointer type unnecessary for stored vectors.

Ran on the Mac (Apple M5, shared, load averages 4.4-8.9) 21:45-21:47 IST (200k) and 21:50-21:52 IST (1M,
rerun after a fix), and on `lab-vs1-arm` (t2a-standard-16, 16 Ampere Altra cores, Debian 12, idle,
`--max-run-duration 6h`, termination DELETE) 20:20-20:27 UTC. Binaries: `cargo +1.100.0 test
--release -p graph --no-run` on `313ad86ca` (Mac 200k), `83726d3ef` (Mac 1M), and on the VM from
`git archive 9e49bc48c` plus `deps/` (RUSTFLAGS repeating the cargo config's Linux flag, with
`-lstdc++` last on the link line and RediSearch's unused libuv/spdlog/fmt symbols left unresolved;
`graph/build.rs` unchanged). SIFT1M on the VM converted from the public fvecs, sha256 identical
to the Mac's.

**Built** (`vs1` in `vector.rs`, never ours as is):
- Vectors of one attribute by entity id, in pages of 8 consecutive ids at d128 (4 KB of data); each
  vector padded to whole 64-byte lines, the page's data 64-byte aligned, so a vector is 8 lines as
  with change 1. A page is one std `Arc<[Line]>` (count and weak in a 64-byte header): lifetime per
  page, no count per vector. A directory holds 256 page pointers and their presence bits; the root
  is an `Arc<Vec<..>>` of directories. A snapshot is a clone; a write copies the root, the
  directory and the page on its path when a snapshot shares them.
- Read path: `score_batch` (every distance of the search) reads from it when `g2` mode is 3, staged
  like the attribute store's fetch: prefetch each key's directory slot, then read the page pointer
  and prefetch the vector's lines. Two dependent loads before the data (directory, page pointer),
  against the attribute store's block, slot, entry and `Value` (changes 1 and 2).
- Test `vector_store_reads`: one graph by the CREATE INDEX path over the first N SIFT vectors (N
  200k and 1M); the attribute store (changes 1 and 2, the branch's), the prototype and the flat copy
  (the diagnostic ceiling, never ours) hold the same vectors, checked equal for every id; 1,000
  queries at ef 10/40/100, 5 interleaved rounds with the order rotated, results checked identical to
  the attribute store's. Then 20,000 SETs of random ids into each store, each with a snapshot held
  across it as a published version would hold it (2 rounds); then the prototype's memory dense and
  with one id in 4.

## Results

- **Reads: the prototype takes 0.83-0.85x the attribute store's time on ARM and 0.78-0.92x on the
  Mac,** faster in every round but one (Mac 200k ef 10: 4 of 5). The flat copy, the ceiling, takes
  0.74-0.76x on ARM and 0.73-0.85x on the Mac: the prototype closes about 60% (ARM) to 80% (Mac 1M)
  of the gap. Results identical in every cell.
- **SETs cost about twice the attribute store's** in isolation: each copies 11 KB (200k) to 14 KB
  (1M): the root (8 B per directory, 3.9 KB at 1M ids), the directory (6 KB) and the page (4 KB).
- **Memory: 523 B per vector requested, dense; 2,092 B with one id in 4** (pages indexed by id hold
  absent ids).

In-process search time per query (median of 5), and against the attribute store:

| machine | N | ef | attribute store µs (ns/distance) | prototype | flat copy (ceiling) |
|---|---|---|---|---|---|
| ARM | 200k | 10 / 40 / 100 | 101 / 246 / 506 (174-198) | 0.833x / 0.843x / 0.843x | 0.755x / 0.762x / 0.741x |
| ARM | 1M | 10 / 40 / 100 | 151 / 377 / 764 (223-245) | 0.846x / 0.836x / 0.832x | 0.749x / 0.748x / 0.745x |
| Mac | 200k | 10 / 40 / 100 | 29 / 75 / 170 (49-65) | 0.869x / 0.918x / 0.851x | 0.772x / 0.851x / 0.803x |
| Mac | 1M | 10 / 40 / 100 | 43 / 112 / 245 (62-76) | 0.783x / 0.807x / 0.804x | 0.735x / 0.756x / 0.732x |

SET, ns per SET with a snapshot held, second round (the first has page-fault outliers):

| machine | N | attribute store p50 / p99 | prototype p50 / p99 | prototype bytes copied |
|---|---|---|---|---|
| ARM | 200k | 4,640 / 11,000 | 9,280 / 29,840 | 11,024 |
| ARM | 1M | 7,280 / 15,440 | 13,960 / 35,000 | 14,152 |
| Mac | 200k | 1,083 / 4,292 | 1,542 / 5,459 | 11,024 |
| Mac | 1M | 1,875 / 5,167 | 3,625 / 13,917 | 14,152 |

## What it does not establish

- **End-to-end latency.** This is the search alone, in-process, one thread. VA's server numbers put
  the search at a fraction of a query's CPU (change 1: 360 µs of 782 µs at 200k on ARM), so the
  query-level gain is smaller than the search's. Not measured through the server.
- **The baseline is changes 1 and 2** (the branch's attribute store). VA: change 1 alone is 1-2.5%
  slower than 1 and 2.
- **Memory under jemalloc.** The 4,160 B page (64 B header + 4 KB) falls in jemalloc's 5,120 B class,
  about 643 B per vector, the same as change 1's 640 B class. A page of exactly 4 KB (the count kept
  apart, or 7 vectors and the header) would be about 518-585 B. Sparse ids need slots allocated
  densely (an id-to-slot map), which adds a lookup. Not built.
- **Scale of the root.** The root grows 8 B per 2,048 ids and is copied on every SET: 39 KB at 10M
  ids. A store beyond ~1M ids needs another directory level.
- **What a real store also needs:** the attribute store's stub entry (so a vector SET writes both),
  a projected vector becoming a `Value` (copy, or a page reference), RDB and effects, deletes,
  vectors in lists, `GRAPH.MEMORY`, d768 and larger (one vector per page or more), and paging itself.
- One seed, 1,000 queries, SIFT d128 only.

## Commits (local, `spike/vector-engine`)

- `313ad86ca` the prototype, its read hook and test, `spike/vs1/run.sh`; `83726d3ef` SET values for
  1M.
- `ae15d2251` Mac outputs and the VM's scripts; `16f8fed91` VM outputs (`spike/vs1/vm/`) and
  `run_vm.sh`.
