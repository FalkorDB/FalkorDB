# AR: the read target on ARM, mode 5 against the release at 0 workers (#4030)

Ran 16:21 to 20:20 IST on 12-11. The runs themselves took 16:39 to 17:43 IST (14:39 to 15:43 UTC on the VM).

## Verdict
**Mode 5 meets the read target in every pairing.** The target is that, during a full-speed 1M load, KNN p99 and p99.9 are no worse than the latest release (v6.2.1) at 0 workers, with a higher p50 accepted.

| reads during the load, ms | p50 | p99 | p99.9 | max |
|---|---|---|---|---|
| R1: v6.2.1, 0 workers | 1.25 | 3.16 | 1,082.57 | 1,264.05 |
| R2: v6.2.1, repeat | 1.27 | 3.33 | 1,127.71 | 1,323.16 |
| O1: mode 5, 4 merge threads | 1.83 | **2.75** | **3.43** | 24.13 |
| O2: mode 5, repeat | 1.84 | **2.70** | **3.53** | 29.90 |
| O3: mode 5, 2 merge threads | 1.81 | **2.60** | **3.36** | 26.30 |

- **O1 against R1:** p99 2.75 against 3.16 (0.87x), p99.9 3.43 against 1,082.57. Meets.
- **O2 against R2:** p99 2.70 against 3.33 (0.81x), p99.9 3.53 against 1,127.71. Meets.
- **Against the worse release run (R2):** O1 0.83x and O2 0.81x at p99. Both meet at p99.9.
- **The strictest pairing, ours' worst against the release's best:** O1's p99 2.75 against R1's 3.16 (0.87x), and O2's p99.9 3.53 against R1's 1,082.57. Meets.
- **Pooled, O1+O2 against R1+R2:**
  - p50 1.84 against 1.26 (1.46x). This is the accepted cost.
  - p99 2.73 against 3.24 (0.84x).
  - p99.9 3.48 against 1,103.61.

**Why the release's tail is so long.** In each release run, 999 reads during the load took more than 100 ms, about one read per write (1,000 writes of 1,000 vectors). That is 0.66-0.70% of the reads. Their length matches a write's: write p50 1,115-1,132 ms, against read p99.9 1,083-1,128 ms. My reading is that a read waits for a whole write's inline index update; that is not traced. No mode-5 read took more than 100 ms, and 9-26 per run took more than 10 ms.

**The p99 margin depends on that cliff.** The release's p99 sits just below its blocked reads, which make up 0.66-0.70% of the reads. Its p99.5 is already 806-852 ms. A reader that issued fewer reads per write would put the blocked reads above 1%, and the release's p99 would jump to about 1 s. The margin of 0.81-0.87x holds for this reader, one client back to back at about 140 reads/s against the release.

## Setup
- **VM:** `lab-ar-arm`, a t2a-standard-16 (16 Ampere Altra cores, 62 GB) in us-central1-a.
  - debian-12-arm64, 100 GB disk, network `gh-runner`.
  - `--max-run-duration 6h` with termination action DELETE, and the lab ssh key in its metadata.
  - Set up with `spike/b0/setup.sh`: Debian `redis-server` 7.0.15, clang-23, rustc 1.100, and the venv with numpy, redis and psutil.
- **Data:** SIFT1M from the public `sift.tar.gz`, turned into B0's npy files and MF's 1,000-row UNWIND texts.
- **Builds:** release profile, the same toolchain, each from `git archive` plus the same `deps/`.
  - **ours:** spike `e1beac0a2`, built in 406 s.
  - **rel:** tag **v6.2.1**, commit `617955cf6607`, built in 130 s.
  - v6.2.1 and the spike have identical gitlinks for GraphBLAS, LAGraph and RediSearch, and the same `deps/native-deps.lock`. So rel reused the native-deps cache.
- **Servers:** one at a time, never two at once, each with `THREAD_COUNT 16`.
  - **rel:** `INDEX_WORKER_THREADS 0`, confirmed by `GRAPH.CONFIG GET`, with no `FALKORDB_` environment.
  - **ours:** PL5's M1 environment (`FALKORDB_VECTOR_PIPELINE=5`, `W_PER_COMMIT=1`, `P1_STAMPS=1`, `P1_EARLY=0`, MR's 2% round cap), plus `INDEX_BUILD_THREAD_COUNT 2` and 1 folder. Merge threads were 4 (O1, O2) or 2 (O3).
- **Index:** M 32, efConstruction 200, euclidean, efRuntime 1, so ef = k for both engines. This is B0's convention.
- **Load:** each server took 1M SIFT by 1,000 writes of UNWIND 1,000, at full speed from one writer.
  - One reader ran KNN k 40 (ef 40) back to back throughout, cycling over the 10,000 SIFT queries.
  - Ours used the quiet second to reach one graph; the release indexes inline.
  - Then came 30 s more of reads, and recall plus idle latency at ef 10 / 40 / 100. Recall used all 10,000 queries, not 1,000.
- **Order:** R1, O1, R2, O2, O3, interleaved. The 1-minute load average stayed at 0.9-5.7.
- **Scripts:**
  - `spike/ar/ar.py`, the driver: PL5's, with a `rel` server kind;
  - `run.sh`, `table.py`;
  - `create.sh`, `setup.sh`, `build.sh`, `delete.sh`;
  - `vm.sh`, `up.sh`, `down.sh`.

## Per-run table (source `spike/ar/out/table.out`)
| | R1: v6.2.1, 0 workers | O1: mode 5, 4 threads | R2: v6.2.1, repeat | O2: mode 5, repeat | O3: mode 5, 2 threads |
|---|---|---|---|---|---|
| reads during the load, p50 / p99 / p99.9 / max ms (reads) | 1.25 / 3.16 / 1,082.57 / 1,264.05 (151,689) | 1.83 / 2.75 / 3.43 / 24.13 (174,102) | 1.27 / 3.33 / 1,127.71 / 1,323.16 (143,766) | 1.84 / 2.70 / 3.53 / 29.90 (180,449) | 1.81 / 2.60 / 3.36 / 26.30 (276,547) |
| reads in the 30 s after the last write, p50 / p99 / p99.9 / max ms | 1.27 / 1.73 / 2.69 / 8.38 | 1.73 / 2.77 / 3.32 / 5.72 | 1.27 / 1.93 / 2.71 / 11.11 | 1.50 / 2.58 / 3.11 / 14.84 | 1.72 / 2.74 / 3.29 / 10.52 |
| reads over 100 ms during the load | 999 (0.66%) | 0 | 999 (0.70%) | 0 | 0 |
| reader errors | 0 | 0 | 0 | 0 | 0 |
| load time, s (vectors/s) | 1,086.3 (921) | 317.3 (3,152) | 1,107.0 (903) | 330.3 (3,028) | 497.7 (2,009) |
| write latency p50 / p99 / max, ms | 1,115 / 1,417 / 1,456 | 237 / 4,208 / 8,697 | 1,132 / 1,476 / 1,509 | 237 / 4,367 / 10,007 | 237 / 11,275 / 22,299 |
| writer waits (count; total; max) | – | 19; 76.5 s; 8.3 s | – | 20; 89.3 s; 9.6 s | 24; 256.1 s; 21.9 s |
| graphs per read during the load: mean (median, p99, max) | 1 | 3.67 (4, 8, 13) | 1 | 3.69 (4, 8, 10) | 3.47 (3, 7, 10) |
| split: merge input / sealed waiting / open P / fold inputs / waiting | – | 0.96 / 0.18 / 0.79 / 0.72 / 0.16 | – | 0.96 / 0.21 / 0.76 / 0.72 / 0.17 | 0.99 / 0.47 / 0.51 / 0.47 / 0.10 |
| reads during a merge / none running, p99 ms | – | 2.76 / 1.92 | – | 2.72 / 1.96 | 2.60 / 1.82 |
| share of the load with a merge running | – | 96% | – | 96% | 99% |
| merges: count; vectors p50, max; CPU per vector | – | 59; 6,000, 48,000; 977 µs | – | 58; 6,500, 47,000; 989 µs | 43; 29,000, 50,000; 942 µs |
| fold steps discarded | – | 0 | – | 0 | 0 |
| last write → one graph, s | 0 (inline) | 27.8 | 0 (inline) | 20.1 | 36.2 |
| most vectors not yet in main | – | 88,000 | – | 91,000 | 89,000 |
| count(n) after | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 at ef 10 / 40 / 100 | .7769 / .9594 / .9921 | .8356 / .9761 / .9960 | .7769 / .9594 / .9921 | .8356 / .9760 / .9961 | .8348 / .9759 / .9961 |
| RSS peak, MiB | 2,449 | 2,195 | 2,496 | 2,203 | 2,023 |
| load average (1 min) during the run | 0.9-1.3 | 0.9-5.7 | 1.0-1.7 | 1.0-5.1 | 1.4-3.7 |

**Notes on the table:**
- **The cap held the writer on ARM** in every mode-5 run. With 4 threads, the merge ran 96% of the load and could not keep up with the full-speed writer.
  - O1 and O2 waited 19-20 times, 76-89 s in all, and up to 8.3-9.6 s at once.
  - That puts their write p99 at 4.2-4.4 s and max at 8.7-10.0 s, against the release's 1.4-1.5 s. Ours still loads 3.3-3.4x faster: 317-330 s against 1,086-1,107.
  - MF's 287.5 s load had no waits. Its cap was different (4 graphs waiting to be folded), and mode 5 caps vectors not in main at max(10% of main, 65,536).
- **O3, with 2 merge threads,** reads a little better than O1 and O2: p99 2.60 against 2.70-2.75, p99.9 3.36 against 3.43-3.53. But it keeps up worse.
  - The writer waited 24 times, 256 s in all (max 21.9 s), and write p99 was 11.3 s.
  - The load took 498 s against 317-330, and one graph came 36.2 s after the last write against 20.1-27.8.
  - Merges were larger (median 29,000 vectors), because the merger was free less often.
  - **Overall, O3 is worse than O1 and O2:** it reads slightly better and writes much worse.
- **The 30 s after the last write** is still merging for ours: one graph comes 20-36 s after. The release's 30 s window is its finished index, and there the release is faster (p99 1.73-1.93 ms against 2.58-2.77).

## Recall and idle latency (after the load, 10,000 queries, one client)
| ef | recall R1 / R2 | recall O1 / O2 / O3 | idle p50 / p99 ms, R1 | O1 | R2 | O2 | O3 |
|---|---|---|---|---|---|---|---|
| 10 | .7769 / .7769 | .8356 / .8356 / .8348 | 0.85 / 1.09 | 0.81 / 1.07 | 0.82 / 1.04 | 0.82 / 1.08 | 0.82 / 1.09 |
| 40 | .9594 / .9594 | .9761 / .9760 / .9759 | 1.26 / 1.66 | 1.29 / 1.83 | 1.27 / 1.70 | 1.31 / 2.41 | 1.32 / 2.15 |
| 100 | .9921 / .9921 | .9960 / .9961 / .9961 | 2.05 / 2.95 | 2.21 / 3.01 | 2.06 / 2.96 | 2.21 / 2.99 | 2.19 / 3.01 |

- **At the same ef, ours has the higher recall.** So the read comparison during the load, both at ef 40, gives the release the easier setting: .9594 against .976.
- **Idle p99 at equal recall** is interpolated linearly between ours' ef 10 and ef 40 points, at the release's ef 40 recall (.9594). It comes to about 1.74 ms (O1) and 2.25 ms (O2), against the release's 1.66-1.70.
  - With only three ef points, and ours' idle p99 at ef 40 varying from 1.83 to 2.41 between runs, this is rough.
  - The read target is defined during the load. At equal recall during the load, ours would sit at a lower ef than 40, so ours' margin there would be larger, not smaller. That is not measured.

## What this does not establish
- **One ARM type** (t2a, Ampere Altra), with two runs per engine at 4 threads and one at 2 threads.
- **One reader and one writer.** The release's p99 margin depends on how often reads land behind a write (see the verdict).
- **No deletes or updates under load,** no replica, and no single-write arm.
- **The read target only.** The mode-5 writer waits (max 8.7-10.0 s at 4 threads) are outside it, but they are the cap working on ARM, where the merge does not keep up with a full-speed writer.
- **Equal-recall latency during the load** was not measured. Both engines ran at ef 40.
- **The cause of the release's 1 s read tail** is my reading; it was not traced.

## The VM's deletion
`spike/ar/delete.sh` at 20:20:11 IST deleted `lab-ar-arm`. A filtered `gcloud compute instances list --filter=name=lab-ar-arm` afterwards returns no instance (`spike/ar/out/delete.log`). No `gce-gh-*` instance was touched. No project number appears in any output.

## Commits
- `3c3c4da00`: this report and `spike/ar/`: the driver `ar.py`, `run.sh`, `table.py`, and the VM scripts.
- `d78d7208f`: the outputs in `spike/ar/out/`, force-added because `.gitignore` excludes `out`. The large files are gzipped.
- This note on the commit list is a third commit.
