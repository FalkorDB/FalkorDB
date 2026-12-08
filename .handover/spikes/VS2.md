# VS2: a vector store keyed by entity id, made of pointer leaves (#4030)

**The store.** One store per vector attribute, keyed by entity id like the attribute store, so
there is no internal id domain.
- **Shape:** a root, upper directories of 256 slots, directories of 256 slots, and leaves of 32
  pointers. Each pointer points at the vector's own allocation: change 1's `F32Vector`, the same
  object the attribute store holds today. The store can therefore share a vector with no copy.
- **Absence:** a null pointer means "no vector". A leaf exists only while one of its 32 ids has
  a vector, and likewise each directory and upper directory.
- **Snapshots:** a snapshot is a copy of the root pointer. A write copies the nodes on its path
  that a snapshot still shares: the root, the upper directory, the directory and the leaf. Copying
  a leaf takes one more count on each vector in it.
- **Deletes:** a delete clears the pointer. The vector is freed when the last version holding it
  is dropped, and a node left empty is dropped.
- **The attribute store** would keep only a marker for the property. The index reads vectors from
  the store by id and never goes through the marker.

Asked by design review 1, after the slot design was rejected; Dvir approved the spike ("go with
the vector store spike"). The questions: does it read as fast as the attribute store with dense
and sparse ids, and what do its memory, SETs and deletes cost under MVCC?

Two machines:
- **ARM, the measurement:** `lab-vs2-arm`, 23:05-23:29 IST.
  - t2a-standard-16: 16 Neoverse-N1 cores, 62 GB, Debian 12, glibc malloc,
    `--max-run-duration 6h`, termination DELETE.
  - Nothing else ran on it. Load averages during the reads were 1.0-3.3: the index build's 4
    threads. Every measured search, SET and delete runs on one thread.
  - Built (533 s) from the public reference commit `20aa0ea9a`, whose `deps/` pins match the local
    branch's, with `vector.rs` and `f32_vector.rs` from `8c64ccab0`. Their sha256 (`4bbc765a…`,
    `1f9704a4…`) were checked; they are the only files outside `spike/` and `.handover/` that
    differ. The query file (`bd4faea0…`) and SIFT1M (`ac8e11ed…`, from the public fvecs) also
    match the Mac's.
  - RUSTFLAGS as GB1's.
  - The memory test was rerun twice with `vector.rs` alone changed, to add two allocator
    controls: `3100f7e1f` (sha256 `6b833a0a…`) and the report commit's (`afb88292…`). Its structure
    bytes and checks repeated exactly, its in-use readings to within 3.5 KB; the delete timings
    varied (below).

The Mac (Apple M5, shared; load averages 2.0-6.3) ran 22:50-22:55 IST, for correctness and
first numbers, with the memory test rerun at 23:29 and 23:40 for the two controls. Its binaries
were built with `cargo +1.100.0 test --release -p graph --no-run` from the working tree at 22:49
(committed as `8c64ccab0`), then from each control's change.

**Built** (`vs2` in `vector.rs`, never ours as is):
- **Nodes and their bytes.** Requested bytes include the `Arc` counts; class is the jemalloc size
  class.
  - Leaf: 32 pointers of 8 B plus the dimension and a live count, 280 B requested, 320 B class.
  - Directory and upper directory: 256 pointers each, 2,064 B requested, 2,560 B class.
  - Root: an `Arc<Vec>` (40 B) plus 8 B per 2^21 ids.
- **Vector allocations.** A leaf entry holds one count of the vector's allocation;
  `F32Vector::into_raw` / `from_raw` were added so that the entry is 8 B.
- **Read path.** `score_batch`, where every distance of the search is taken, reads from VS2 when
  `g2` mode is 4-7, in two stages like VS1's `staged`:
  1. resolve root, upper directory and directory (expected in cache) and prefetch each key's leaf
     slot;
  2. read the pointer and prefetch the vector's lines.

  Modes 5 and 6 hold id k at key 4k and 100k. The read maps the index's id to its key with one
  multiply, so only the store's sparsity changes. Mode 7 is the 1-in-100 store with a third,
  earlier stage that prefetches the directory slot.
- **The dense baseline.** A, the attribute store, stays dense in every arm. In a real graph the
  ids between vector holders are other entities in the same attribute-store blocks, so A's chain
  does not change with sparsity. That is an assumption, not measured.
- **Test `vector_store2_reads`** (VS1's harness):
  - one graph by the CREATE INDEX path over the first N SIFT vectors (N 200k and 1M), M 32;
  - the VS2 stores are built from the attribute store's own vectors (clones, no data copied);
    every id is checked to hold the same allocation as the attribute store's in all three VS2
    stores, and the same floats in VS1 and the flat copy;
  - 1,000 queries at ef 10/40/100, 5 interleaved rounds with the order rotated; results and
    distance counts checked against A's in every round;
  - then 20,000 SETs of random ids, each with a snapshot held across it, 2 rounds, the second
    reported, for:
    - A's vector SET and A writing a small non-vector value (the marker) to another attribute;
    - VS1;
    - VS2 replacing a vector, dense and at 1 in 100.

    A and VS2 allocate the new vector inside the timed SET; VS1 copies it into its page.
  - then the allocator's bytes per SET (in use after the SET minus before, snapshot held) over
    1,000 SETs.
- **Test `vector_store2_memory`** (no graph):
  1. The structure's bytes with N keys dense and spread 1 in 4, 100 and 1,000, and after deleting
     50% and 90% of a dense store at random.
  2. Deletes and reuse under MVCC:
     - a dense store of fresh vectors, and a snapshot `pre`;
     - 50% of ids deleted at random, one version per delete with the previous one held (timed,
       bytes copied), and a snapshot `mid` after the first 25%;
     - new vectors written into half the freed ids, one version each;
     - every id checked in `pre` (bit for bit), `mid` and the newest version.
  3. Memory returns. The allocator's bytes in use (glibc `mallinfo2` on Linux, every zone's
     `size_in_use` on the Mac) are compared with what a store built fresh from the newest
     version's live content costs. They are compared once with `pre` and `mid` held (the control,
     which must fail) and once after dropping them (which must pass, within 1% of the deleted
     vectors' bytes). The fresh store's structure must match node for node.

     Two allocator controls were added after the first ARM run: a second fresh store (the
     allocator's own variation between two builds), and the vectors' block sizes in the newest
     version and the fresh store (`malloc_usable_size`, `malloc_size`).

## Results on ARM (the measurement)

- **Dense ids: VS2 reads in 0.828-0.857x the attribute store's time, faster in every round.**
  - That is level with VS1 (0.814-0.847x).
  - The flat copy, the ceiling, takes 0.737-0.778x. VS2 closes 60-71% of the gap to it.
  - Per round, VS2's slowest round beats A's fastest in every cell.
- **Ids spread 1 in 4: 0.860-0.887x, faster in every round.**
- **Ids spread 1 in 100: 0.957-0.995x with the two-stage read** (faster in 3-5 of 5 rounds).
  - Every leaf then holds one vector, and there are 12,208 directories at 1M (31 MB in their
    classes), likely too many to stay in cache; not measured.
  - The read with the directory slot prefetched first, three stages, gets 0.909-0.945x, faster in
    every round. That is the read to keep for sparse ids.
  - A stays dense in every arm. That is the assumption above: in a real graph the ids between
    vector holders are other entities in the same attribute-store blocks.
- **Memory: VS2's structure costs 9.0 B per vector dense** (10.3 B in jemalloc's classes), 36.0 B
  at 1 in 4, 305 B at 1 in 100 and 533 B at 1 in 1,000. The vectors cost what they cost today:
  576 B requested, 640 B class at d128. The table is below; the structure bytes are identical on
  both machines and at both sizes.
- **SETs cost about what A's do:**
  - Replacing a vector with a snapshot held takes 1.2-1.3x A's vector SET at p50 (6.0 against 5.0
    µs at 200k, 9.0 against 7.1 µs at 1M), 1.2-1.5x at p99. On the Mac it was 0.9x.
  - VS2 copies 4,456 B per SET by its own count (root 48, upper 2,064, directory 2,064, leaf 280),
    against VS1's 11,024-14,152 B.
  - Its allocator bytes per SET match A's at 1M (5,050 against 5,160 B) and are 1.6x at 200k
    (5,034 against 3,087).
  - A first vector on an entity costs A's marker write (5.5 / 7.3 µs) plus VS2's SET.
  - At 1 in 100, a SET takes 7.4 / 12.2 µs: the directory and leaf are colder.
- **Deletes and id reuse are correct under MVCC, and memory returns.**
  - With the previous version held, a delete takes 3.4-3.6 µs p50 (8.7-9.1 µs p99) at 200k
    and 7.0-7.4 µs (16.3-18.9 µs) at 1M, copying 4,456 B. A reuse SET costs about the same.
  - The snapshot before the deletes reads every original vector bit for bit. The snapshot after
    a quarter of them reads its own state. The newest reads "absent" for deleted ids, the new
    vector for reused ids and the original for the rest. This held for every id at both sizes on
    both machines.
  - Once the snapshots drop, the allocator's bytes in use are the newest version's own blocks.
    At 1M on ARM they are 3.13 MB below a store built fresh from the same content. glibc gave the
    fresh store's 64-byte-aligned vector blocks 3.13 MB more (`malloc_usable_size`: 449.9 MB
    against 446.7 MB). That accounts for the gap to within 8 KB, with the structure identical node
    for node.
  - The check as written (within 1% of the deleted vectors' bytes of a fresh store) therefore
    failed at 1M on ARM, on the low side. It passed on ARM at 200k and on the Mac at both sizes
    (+32.7 KB, two fresh stores equal to the byte).
  - **The control works:** with the pre-delete and middle snapshots held, the same check sees
    +64 MB (200k) and +319 MB (1M) on ARM, and +68 / +341 MB on the Mac. That is the deleted
    vectors (60 / 302 MB on ARM) plus the snapshots' own structure.
- **Results identical:** ids and distance bits in every round of every cell, distance counts equal.
  Every id holds the attribute store's own allocation in every VS2 store, and VS1's and the flat
  copy's floats are equal.

Search time per query on ARM against A (median of 5; rounds faster than A, of 5). Every cell
differs 0, distance counts equal:

| N | ef | A µs (ns per distance) | VS2 | VS1 | flat (ceiling) | VS2 1 in 4 | VS2 1 in 100 | 1 in 100, three stages |
|---|---|---|---|---|---|---|---|---|
| 200k | 10 | 108.1 (187) | 0.857 (5) | 0.828 (5) | 0.767 (5) | 0.862 (5) | 0.995 (4) | 0.944 (5) |
| 200k | 40 | 275.2 (207) | 0.842 (5) | 0.831 (5) | 0.778 (5) | 0.887 (5) | 0.994 (3) | 0.938 (5) |
| 200k | 100 | 556.3 (218) | 0.857 (5) | 0.814 (5) | 0.761 (5) | 0.860 (5) | 0.965 (4) | 0.945 (5) |
| 1M | 10 | 158.7 (234) | 0.841 (5) | 0.832 (5) | 0.750 (5) | 0.886 (5) | 0.989 (4) | 0.924 (5) |
| 1M | 40 | 395.1 (251) | 0.833 (5) | 0.847 (5) | 0.750 (5) | 0.874 (5) | 0.960 (5) | 0.923 (5) |
| 1M | 100 | 800.3 (256) | 0.828 (5) | 0.833 (5) | 0.737 (5) | 0.872 (5) | 0.957 (5) | 0.909 (5) |

Memory per vector. The structure is the root, upper directories, directories and leaves, with
counts at 1M; the vector is change 1's allocation. Each figure is requested / jemalloc class:

| ids | uppers / dirs / leaves (1M) | structure | vector d128 | total d128 | total d768 (vector 3,136 / 3,584) |
|---|---|---|---|---|---|
| dense | 1 / 123 / 31,250 | 9.0 / 10.3 | 576 / 640 | 585 / 650 | 3,145 / 3,594 |
| 1 in 4 | 2 / 489 / 125,000 | 36.0 / 41.3 | 576 / 640 | 612 / 681 | 3,172 / 3,625 |
| 1 in 100 | 48 / 12,208 / 1,000,000 | 305.3 / 351.4 | 576 / 640 | 881 / 991 | 3,441 / 3,935 |
| 1 in 1,000 | 477 / 122,071 / 1,000,000 | 532.9 / 633.7 | 576 / 640 | 1,109 / 1,274 | 3,669 / 4,218 |
| dense, 50% deleted at random | 1 / 123 / 31,250 | 18.0 / 20.6 per live vector | | | |
| dense, 90% deleted at random | 1 / 123 / 30,209 | 87.2 / 99.8 per live vector | | | |

What each node is: a leaf is 280 / 320 B and holds 32 ids; a directory or upper directory is
2,064 / 2,560 B. At 1 in 100 and beyond, every leaf holds one vector. At 1 in 1,000 every
directory holds about 8 vectors, so the directories cost as much as the leaves.

Against today and VS1:
- The attribute store costs a 16 B `Value` in the entry plus the same allocation: 592 / 656 B per
  vector, the entry's own bytes not counted. Under VS2 it would also keep a marker for the
  property; not built, not counted here.
- VS1: 523 B per vector requested with ids dense (4,160 B pages, about 643 B per vector in their
  5,120 B class), and 2,092 B with one id in 4.

SETs on ARM, second round, ns p50 / p99. In brackets, bytes copied per SET by the store's own
count:

| N | A vector SET | A marker SET (small value) | VS1 | VS2 dense | VS2 1 in 100 |
|---|---|---|---|---|---|
| 200k | 4,960 / 12,080 | 5,520 / 14,120 | 8,320 / 18,400 (11,024) | 6,000 / 14,640 (4,456) | 7,400 / 18,840 (4,528) |
| 1M | 7,120 / 15,480 | 7,280 / 16,320 | 16,000 / 32,720 (14,152) | 9,040 / 23,360 (4,456) | 12,160 / 32,880 (4,832) |

The allocator's bytes per SET, snapshot held (glibc; the new vector included):

| N | A vector | A marker | VS1 | VS2 | VS2 1 in 100 |
|---|---|---|---|---|---|
| 200k | 3,087 | 3,558 | 10,393 | 5,034 | 5,048 |
| 1M | 5,160 | 5,308 | 14,312 | 5,050 | 5,053 |

Deletes and reuse on ARM: one version per operation, the previous one held; ns p50 / p99, bytes
copied:

| N | delete | reuse SET (a new vector into a freed id) | bytes copied |
|---|---|---|---|
| 200k | 3,640 / 8,680 | 3,960 / 9,120 | 4,456 |
| 1M | 7,000 / 16,280 | 7,280 / 16,799 | 4,456 |

Three reruns (the two with the allocator controls, and one alongside the reads test's last,
untimed pass) gave 3,440-3,640 / 8,880-9,120 ns at 200k and 6,960-7,360 / 16,799-18,920 ns at
1M.

Memory returns. Bytes in use against a store built fresh from the newest version's live content:

| machine | N | deleted vectors | after the snapshots drop | check (±1% of deleted) | two fresh stores differ by | vector blocks, newest against fresh | with `pre` and `mid` held (control) |
|---|---|---|---|---|---|---|---|
| ARM | 200k | 60.4 MB | -191,168 B | passes | 165,712 B | -190,880 B | +64.2 MB, fails as it must |
| ARM | 1M | 302.1 MB | -3,126,256 B | fails (low side) | 201,696 B | -3,134,176 B | +318.9 MB, fails as it must |
| Mac | 200k | 65.3 MB | +32,672 B | passes | 0 | 0 | +68.2 MB, fails as it must |
| Mac | 1M | 326.6 MB | +32,720 B | passes | 0 | 0 | +340.7 MB, fails as it must |

On ARM at 1M, in use fell from 616.3 MB built to 462.0 MB after the deletes, the reuse and the
snapshots' drop: 154.3 MB. 250,000 vectors net at 604 B each would be 151.0 MB.


## Results on the Mac (correctness and first numbers)

Search time per query against A (median of 5; rounds faster than A, of 5). Every cell differs
0, distance counts equal:

| N | ef | A µs | VS2 | VS1 | flat (ceiling) | VS2 1 in 4 | VS2 1 in 100 | 1 in 100, three stages |
|---|---|---|---|---|---|---|---|---|
| 200k | 10 | 24.7 | 0.887 (5) | 0.891 (4) | 0.814 (5) | 0.891 (4) | 0.964 (2) | 0.968 (2) |
| 200k | 40 | 63.5 | 0.913 (5) | 0.888 (5) | 0.854 (5) | 0.934 (5) | 1.002 (3) | 1.030 (2) |
| 200k | 100 | 135.5 | 0.885 (5) | 0.855 (5) | 0.835 (5) | 0.917 (5) | 0.995 (2) | 0.973 (3) |
| 1M | 10 | 38.4 | 0.852 (4) | 0.784 (5) | 0.734 (5) | 0.875 (5) | 0.906 (5) | 0.898 (5) |
| 1M | 40 | 106.6 | 0.867 (5) | 0.798 (5) | 0.793 (5) | 0.847 (5) | 1.014 (3) | 1.006 (4) |
| 1M | 100 | 201.5 | 0.805 (5) | 0.917 (5) | 0.746 (5) | 0.851 (5) | 1.112 (4) | 0.945 (5) |

SETs on the Mac, second round, ns p50 / p99 (bytes copied per SET by the store's own count):

| N | A vector SET | A marker SET | VS1 | VS2 dense | VS2 1 in 100 |
|---|---|---|---|---|---|
| 200k | 1,000 / 1,958 | 1,041 / 1,417 | 1,417 / 3,083 (11,024) | 875 / 1,333 (4,456) | 2,083 / 5,375 (4,528) |
| 1M | 1,625 / 2,166 | 1,541 / 2,959 | 3,500 / 7,208 (14,152) | 1,500 / 3,416 (4,456) | 2,583 / 5,792 (4,832) |

The allocator's bytes per SET (Mac): A vector 4,288 / 5,888; A marker 4,665 / 6,271; VS1
13,184 / 16,384; VS2 6,080 / 6,080; VS2 1 in 100 6,080 / 6,464 (200k / 1M).

Deletes on the Mac: p50 / p99 750 / 1,042 ns at 200k and 1,209 / 2,500 ns at 1M, copying
4,456 B each. Reuse SETs: 792 / 1,792 and 1,250 / 3,667 ns. Every check passed at both sizes;
the memory-return numbers are in the ARM section's last table.

## What it does not establish

- **The root grows with the id count.** It holds one pointer per 2^21 ids: 8 B at up to 2M ids,
  424 B at 1 in 100 over 1M vectors, and 2,048 pointers (16 KB) at 2^32 ids. It is copied on the
  first write of each version: 384 B at 100M ids, 16 KB at 2^32. So strictly it does grow with
  the id count. A fifth level would bound it; that is one more load per read, cached when
  dense. Not built.
- **What a leaf copy costs in counts.** Copying a leaf takes one more count on each of its up to
  32 vectors, and dropping the old copy gives them back: 64 atomic updates on 32 vectors' header
  lines. That is part of VS2's SET and delete on ARM (1.2-1.3x A's SET there, 0.9x on the Mac). It
  was not timed apart. Every SET and delete here had its own snapshot, the worst case; SETs that
  share a version share the path copies.
- **The marker.** Not built. A's small-value SET stands in for it, timed separately.
- **jemalloc.** The size classes are computed from jemalloc's class rule, not measured under
  jemalloc. The measured allocator bytes are glibc's (ARM) and macOS's.
- **A with sparse ids.** A stayed dense in every arm (the assumption above).
- **The merge (the optional fifth question): skipped.** The merge's prunes read vectors through
  `pool_batch` and `vec_f32`, which go to the attribute store directly. Only `score_batch` is
  hooked, so a merge timed with VS2 would still read A for its prunes.
- **End-to-end.** The search alone, in-process, one thread. One seed, 1,000 queries, SIFT d128;
  d768 by arithmetic. No RDB, effects, `GRAPH.MEMORY` or vectors in lists.

## Commits (local, `spike/vector-engine`)

- `8c64ccab0`: the `vs2` module, its read hook, `F32Vector::into_raw` / `from_raw`, tests
  `vector_store2_reads` and `vector_store2_memory`, Mac 200k outputs.
- `c02061237`: Mac 1M outputs, the VM scripts.
- `3100f7e1f`: the second fresh store (allocator noise), Mac reruns (`*_r2`), the first ARM
  outputs.
- The next commit: the vectors' block sizes in the memory check (`vs2_block_size`), the Mac and
  ARM reruns (`*_r3`, `vm/r3/`), the remaining ARM outputs, and this report.
  - `spike/vs2/vm/early/` holds the memory test run on the VM alongside the reads test's last,
    untimed pass. Its numbers equal the sequential run's.

The VM `lab-vs2-arm` was deleted at 23:45 IST; the instance list was empty after.
