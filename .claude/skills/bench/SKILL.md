---
name: bench
description: Run the bench/ per-query performance, regression and coverage loop against the C module. Use when asked to benchmark queries, check for perf regressions, compare p99/memory with C, or choose between two data structures by instructions and bytes held.
---

# Bench loop

Repeatable per-query performance + regression + coverage loop. The harness is a
uv project under `bench/` — see `bench/README.md` for details.

## Full loop (run in this order)

```bash
# 0. once: install the harness's dependencies
uv sync --project bench

# 1. build the release module
cargo build --release

# 2. measure every query -> bench/results/current.csv (~2 min)
uv run --project bench bench measure

# 3. regression gate vs your baseline; exits 1 on a breach
uv run --project bench bench compare

# 4. coverage check: reports graph-crate line coverage, and fails if any query
#    stopped working (it runs the whole set once, so it doubles as validation)
uv run --project bench bench coverage
```

The gate's thresholds live in `bench/src/falkorbench/metrics.py` (`THRESHOLDS`):
the deterministic counters — instructions, cycles, branches, allocated and
deallocated bytes — are gated at +10%, the noisy miss counters at +25%.
Wall-clock (`ms`) is **not gated** by default (`GATED_BY_DEFAULT`): most queries
cost 0.02-0.3 ms, and two runs of identical code moved single rows 4x. It is
still shown, and `--metrics ms` opts into gating on it (at +25%). The CI reporter
divides it by the `RETURN 1` control row and prints only rows past ±50%, as a
coarse outlier net. `--threshold X` overrides every metric; `--metrics
instr,cycles` narrows the gate.

The branch and miss columns are gated too, whenever `pmc_tool` filled them in
(see below). Its counts are system-wide, so on a busy machine they can fail the
gate on their own; `--metrics instr,cycles,alloc_bytes,dealloc_bytes` leaves
them out.

After a confirmed improvement, promote the numbers:

```bash
cp bench/results/current.csv bench/baseline/rust.csv   # local only, baseline/ is git-ignored
```

Two traps in that baseline, neither currently automated away:

- It is one file and a branch switch does not change it, so after a checkout you
  compare against numbers from some other commit — silently.
- A baseline from a different machine is not comparable at all; per-host speed
  differences alone measured 1.46x on byte-identical engines.

## Drilling into one query

```bash
# re-measure a subset (rows merge into the existing CSV by query name)
uv run --project bench bench measure "CASE" "WITH pipeline"

# keep the server + graph up, then profile a query against it
uv run --project bench bench measure --keep-server "RETURN 1"
uv run --project bench bench profile --reuse "CASE"
```

`bench profile` records with samply and writes
`bench/results/profile_<name>.json.gz`; `--open-ui` opens the Firefox Profiler
instead of only saving. It names the query once — it reuses the harness's own
server, pid and query text.

## Operational notes

- `bench measure` starts its own redis-server on :6399 and builds the graph (10k
  Person ring + KNOWS edges, indexes, constraints, UDFs). If a server is already
  up with the graph, pass `--reuse --port <p>`. It refuses to start if the port is
  busy. `--reuse` also **skips the graph build** unless you pass `--setup`, so
  `--reuse` against a fresh server measures an empty database and reports numbers
  that look real (#3658). Start with `--keep-server`, then `--reuse` after it.
- Instructions/cycles come from `proc_pid_rusage` on macOS and `perf stat -p` on
  Linux. Neither works on a virtualised host with no PMU, in which case those
  columns are left **empty rather than zero** — a zero would read as a real
  measurement. Branch/L1D columns additionally need `bench/pmc_tool` (setuid
  root); without it they stay empty and that is fine.
- `bench coverage` uses port 6401 and an instrumented debug build. It reports a
  percentage but does not enforce a floor — it is a validator of the query set,
  not a coverage gate.
- Queries and graph setup are canonical in `bench/src/falkorbench/queries.py`; add
  queries there and they flow to measurement, comparison and coverage. Set
  `cg=True` to include one in the callgrind subset — that means it must run on the
  reduced CG_SETUP graph (1,000 :Person, a :KNOWS ring, 5,000 :Tmp) and must not
  drain a pool faster than it is refilled. `bench/tests/test_queries.py` enforces
  both, plus the rule that the sized "write N" queries stay LAST in the list —
  they inflate node capacity / matrix dimension to max(N) and would slow every
  full-graph query measured after them (algo.pageRank went 150x when they ran
  first).
- Run-to-run noise is ~1-2% on instructions and wider on cycles; micro-queries
  (<400k instr) can read 1.07x on a single shot. The instruction ratio over three
  reps is the stable signal.

## Comparing two data structures

For a choice inside the `graph` crate (a `Vec` or a `RoaringTreemap`, one map or
two), no query or server is needed. Write one `#[ignore]`d test that builds and
uses each candidate, and read two counters that the test build already has:

- **Instructions:** `crate::graph::graphblas::instr::read_instr()`, before and
  after. macOS only; elsewhere it returns `None`. On Linux, give each candidate its
  own test, run each under `perf stat -e instructions:u`, and subtract a run that
  only does the setup.
- **Bytes held:** `crate::graph::shared_vector::counting_allocator`. Call
  `start()`, build the structure, and read `live_bytes()` and `allocations()`
  while it is alive. It counts this thread's Rust allocations and shows what is
  held, not the peak. Keep the inputs alive until you have read it: freeing one that
  was allocated before `start()` lowers the count, even below zero. GraphBLAS memory
  is not in it: use `memory_usage()` there.

```bash
cargo test --release -p graph --lib <test_name> -- --ignored --nocapture --test-threads=1
```

- **Report both numbers.** One alone can pick the wrong structure. 50,000
  consecutive ids, added one at a time: a `Vec<u64>` holds 524,288 bytes and costs
  12 instructions an id to build and 6 to walk; a `RoaringTreemap` holds 8,672
  bytes and costs 104 and 92.
- **Measure the whole path** the code takes: build, combine and every walk. The
  structure that walks faster can cost more to build.
- **Use real sizes and id patterns:** small, typical and the largest it must
  serve, with dense and scattered ids. A bitmap's size depends on the pattern.
- The instruction counter covers the whole process, so keep `--test-threads=1`
  and run one measurement at a time.
- Build inputs outside the measured part, pass inputs and results through
  `std::hint::black_box`, and take the median of five runs.
- A library's default path can be its slow one, so try its bulk operations before
  ruling a structure out.

Then check the winner on a real query with the loop above. Put the numbers in the
PR's "Local review" note, and leave a one-off test out of the commit.
`graph/src/graph/graphblas/me_delta_bench.rs` is an example worth keeping: its
numbers explain a design choice in the code.

## Finding the current improvement targets

Generate them from a live run — a hardcoded ranking in a doc is stale the moment
anything merges, and a stale ranking sends people to work on rows that are already
fixed.

Labelling a PR `benchmark-cov` measures the PR, its base and the C engine and
posts one comparison comment. Nothing is compiled: all three modules come from
prebuilt images (`rc-pr-<N>-valkey`, `edge-rs` and `edge-c`), each measured on its own
runner in parallel inside one image built from the C engine's. Two readings per
side — the full query set on allocated bytes, and the `cg=True` subset with exact
callgrind instruction counts.

The callgrind table is **PR-vs-base only**. The C engine cannot be measured that
way: it busy-waits on a worker thread that valgrind schedules arbitrarily, which
showed up as 331,579,187 instructions of drift between two identical runs (this
module: ~100k) and rows that cost *more* on the run doing *fewer* queries. vs-C is
on allocated bytes, which thread scheduling does not affect.

Its one caveat: the base side is the `edge-rs` image, i.e. the tip of the trunk
when it was last built, not the PR's merge base. For a borderline row, confirm
locally against a real base build before acting on it.

For a vs-C reading locally you need a C module. The C engine is **`:edge-c`**, not
`:edge` — `:edge` now resolves to the Rust engine, sharing a digest with
`:edge-rs`. Build the `master` branch of this repo (it lands under `bin/`), or on
Linux copy one out of the image:

```bash
docker create --name c falkordb/falkordb-server:edge-c
docker cp c:/var/lib/falkordb/bin/falkordb.so /tmp/falkordb-c.so && docker rm c

uv run --project bench bench measure --out /tmp/rust.csv
uv run --project bench bench measure --c-compat --module /tmp/falkordb-c.so --out /tmp/c.csv
uv run --project bench bench compare /tmp/rust.csv /tmp/c.csv
```

### Reading the output

See the "Reading the output" section of `bench/README.md` — which columns to
trust, which C rows are artifacts rather than measurements, and how this harness
relates to (and deliberately deviates from) the team performance-toolbox
guidance. That is the single place it is written down.
