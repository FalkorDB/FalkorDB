# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FalkorDB-rs is a Rust implementation of FalkorDB, a graph database that runs as a Redis module. It implements the Cypher query language using GraphBLAS sparse matrices for efficient graph storage and traversal.

## Reference implementation and performance bar

The C implementation is the reference. It lives on the `master` branch of this
same repository; the easiest way to get a loadable C module is the published
image `docker.io/falkordb/falkordb-server:edge-c`, whose module sits at
`/var/lib/falkordb/bin/falkordb.so`. Note the tag: **`:edge-c`, not `:edge`** —
`:edge` now resolves to the Rust engine and shares a digest with `:edge-rs`, so
anything pointed at `:edge` expecting C is silently measuring Rust.

Extracting the `.so` from that image is the deliberate default rather than a
shortcut: `benchmark-cov.yml` compiles no engine at all, and measures published
images for all three sides (PR, base, C) so that what is measured is what was
shipped. A local `master` build is the alternative and puts a module under
`bin/` — use it when you need a C module on macOS, where the published image is
Linux-only.

Success criterion for performance work: p99 latency of all benchmark queries must be the same or better than C, and memory usage must match C with no per-entity overhead. Always benchmark against the C module and report real numbers.

Prefer general optimizations in shared paths (e.g. expression eval, runtime iterators) over op-specific special cases.

## Build Commands

```bash
# Build (debug)
cargo build

# Build (release)
cargo build --release

# Format check
cargo fmt --all -- --check

# Lint, as CI runs it (requires clang++; native-deps has its own, see Code Style)
CXX=${CXX:-clang++} cargo clippy --workspace --all-targets -- -D warnings
```

## Testing

**Unit tests (Rust):**
```bash
cargo test -p graph
```

**E2E and function tests (Python):**
```bash
# Activate virtualenv first
source venv/bin/activate
RELEASE=1 pytest tests/test_e2e.py tests/test_functions.py -vv
```

**TCK (Technology Compatibility Kit) tests:**
```bash
# Run all TCK tests
RELEASE=1 pytest tests/tck/test_tck.py -s

# Run specific TCK test subset
TCK_INCLUDE=tests/tck/features/expressions/list pytest tests/tck/test_tck.py -s
```

**MVCC and concurrency tests:**
```bash
RELEASE=1  pytest tests/test_mvcc.py tests/test_concurrency.py -vv
```

**Flow tests:**
```bash
# All flow tests
./flow.sh

# Single test, release build, quiet output (the usual way to run these)
RELEASE=1 VERBOSE=0 TEST=test_name ./flow.sh
```

## Dependencies

GraphBLAS, LAGraph and RediSearch are git submodules under `deps/`, built by
the `native-deps` crate:

```bash
git submodule update --init --recursive
cargo build   # graph/build.rs calls native-deps; nothing else to run
```

On macOS, export `CC`/`CXX` as Homebrew's clang first (see README): the system
clang has no OpenMP, and GraphBLAS would silently build single-threaded.

git owns those checkouts — `native-deps` only builds what is there. The gitlink
is the authoritative pin; `deps/native-deps.lock` mirrors it for contexts with
no `.git` (the Docker dep stages), and CI checks the two agree. The Docker images COPY the
submodules in, so any workflow feeding one needs `submodules: recursive`.

`native-deps` caches its output at
`${XDG_CACHE_HOME:-$HOME/.cache}/falkordb/native-deps/<dep>/<key>/`
(`$FALKORDB_DEPS_CACHE` overrides the root). The key covers the submodule revision, the GB_control
patch, the vendored PreJIT kernels, the recipe sources, `$CC`/`$CXX --version`,
the target triple and the OpenMP/sanitizer flavour — so worktrees share archives
and a compiler bump never yields a stale-ABI cache hit. Build them explicitly
with `cargo run --manifest-path native-deps/Cargo.toml`.

To bump a dependency, move the gitlink and stage it (`git add deps/<Name>`:
`lock` reads the pin from the index), then re-run
`cargo run --manifest-path native-deps/Cargo.toml -- lock`; CI enforces that
`deps/native-deps.lock` matches via `lock --check`.

Never hand-edit the generated kernels in `build/graphblas/PreJIT/`, or generate
them outside the Linux toolchain image; the `build` skill has the command and the reason.

Python tests require a virtualenv:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r tests/requirements.txt
```

## Architecture

### Crate Structure

- **`falkordb-rs`** (root `src/`) - Redis module integration, command handlers, response serialization
- **`graph`** (`graph/src/`) - Core graph database implementation, query processing, runtime

The `graph` crate knows nothing about its host: no Redis or Valkey module calls
in `graph/src/`, not even for logging. Those belong in the root crate. (The
RediSearch bindings name a few Redis types because its API takes them.)

### Query Processing Pipeline

Paths are under `graph/src/`. A query goes through the stages in this order:

| Stage | Where | What it does |
|---|---|---|
| Parser | `parser/cypher.rs` | Hand-written recursive descent; produces the AST in `parser/ast.rs` |
| Binder | `planner/binder.rs` | Semantic analysis; resolves variable names to numeric ids |
| Planner | `planner/mod.rs` | Turns the AST into the plan, a tree of `IR` operators |
| Optimizer | `planner/optimizer/` | Rewrites the plan, mostly one rule per file |
| Runtime | `runtime/runtime.rs`, `runtime/ops/` | Pull-based: each operator pulls batches of up to 1,024 rows |

### Graph Storage Model (`graph/src/graph/`)

- **graph.rs** - Main Graph struct: adjacency matrices, label matrices, relationship tensors, attribute stores
- **graphblas/matrix.rs** - GraphBLAS sparse matrix wrapper (FFI to C library)
- **graphblas/vector.rs** - GraphBLAS sparse vector wrapper
- **graphblas/tensor.rs** - 3D sparse structure for relationship storage (src × dst × edge_id)
- **graphblas/versioned_matrix.rs** - Copy-on-write matrix with version tracking
- **id_space.rs** - Which node and relationship ids are live, free or reserved
- **mvcc_graph.rs** - MVCC wrapper providing snapshot isolation for reads, serialized writes
- **attribute_store.rs** - Property storage for nodes and relationships

### Concurrency Model

- **Read queries**: Execute concurrently on thread pool using MVCC snapshots
- **Write queries**: Queued per graph; one thread-pool worker at a time drains the queue
- **ThreadedGraph** (`src/graph_core.rs`): Wraps MvccGraph with write queue for Redis integration

### Replication

When a replica applies a `GRAPH.EFFECT`, it uses the ids the primary sent. It
checks them (is this id live? was it ever allocated?), but it never works out
which id it would have chosen: the C and Rust engines reuse freed ids in
different orders. `GRAPH.BULK` is different: it replicates as the command itself,
so its id allocation has to stay deterministic.

### Redis Commands

The most used ones; the handlers are in `src/commands/`.

- `GRAPH.QUERY` - Read/write Cypher queries (blocks client, executes on thread pool)
- `GRAPH.RO_QUERY` - Read-only queries (errors on write operations)
- `GRAPH.EXPLAIN` - Show execution plan without executing
- `GRAPH.DELETE` - Delete a graph
- `GRAPH.LIST` - List all graphs
- `GRAPH.MEMORY` - Get memory usage

### Key Types

- **Value** (`runtime/value.rs`) - Runtime value enum: Null, Bool, Int, Float, String, List, Map, Node, Relationship, Path, Point, etc.
- **IR** (`planner/mod.rs`) - Intermediate representation nodes for execution plan
- **Batch** (`runtime/batch.rs`) and **Row** (`runtime/row.rs`) - Variable bindings flowing through the pipeline, as columns and as a single row
- **Pending** (`runtime/pending.rs`) - Batched mutations for transactional semantics

## Memory and collections

A graph can hold many millions of entities, so a collection that grows with
nodes, relationships or rows is a design decision. Before adding one (a `Vec`, a
hash set, a `collect()`), work out its bytes and its work per id at the largest
size it can reach. Give both in the PR's "Local review" note.

- Ask first whether it has to exist. A count, an iterator or a GraphBLAS
  operation often does the job.
- Pass an iterator along instead of collecting into a new structure just to loop
  over it, filter it or count it. Collect when you need to sort, go over
  expensive results more than once, or release a borrow or lock before changing
  the source. Say which in a comment if it isn't clear.
- A set of node or relationship ids is a `RoaringTreemap`, as in `id_space.rs`
  and `attribute_store.rs`. Keep it one from end to end: combine sets with union
  and difference, and don't copy one into a `Vec` or a hash set to filter it or
  walk it. A `Vec` of ids fits when order or duplicates matter, or when the list
  has a small fixed limit; a small, short-lived membership set may be a hash set.
- Keep state per path only when the answer needs it, as variable-length
  traversal does for the relationships a path has used. Otherwise keep it per
  node. Even then, share or undo the state instead of cloning it for each
  successor.
- Compare bytes as well as instructions. 50,000 consecutive ids hold 524 KB in a
  `Vec<u64>` that grew to fit them, and 8.7 KB in a `RoaringTreemap`.
- When the arithmetic doesn't settle which structure to use, measure both: the
  `bench` skill's "Comparing two data structures" counts instructions per id and
  bytes held, without a server or a query.

## Lean proofs

Do not update or generate Lean proofs (`proofs/`) as part of a code change, even
when the change touches a function a `-- RUST` comment in `proofs/` names. CI handles
it: `proof-impact.yml` lists the verified functions a PR changes, re-proves them,
and posts the resulting patch on the PR, which a maintainer applies with
`/proofs apply` (`proof-apply.yml`), including a patch the gate *holds* for
review (it changes a theorem statement or raises a coverage row); a patch whose
proofs fail is never committed, and the bot replies with why. Work on the proofs only when explicitly asked.
That covers same-repo PRs only: for a PR from a fork the bot reports which
verified functions changed but neither re-proves them nor applies a patch, so a
maintainer updates those proofs by hand (or from a same-repo branch).

## Reviewing

A review of a diff (`/code-review`, or a review subagent before a push) also
applies `REVIEW.md`. A PR description includes a short "Local review" note:
what the review found, what was fixed, what was declined and why. A correction
to a review goes in that note (or in the reply that declines a bot finding),
not into `REVIEW.md`.

After opening a PR, and after each push to it, wait for the AI reviews (Copilot,
CodeRabbit) to finish and read their new comments. Check each one against the
code. Fix the real problems, and reply on every thread with the fix or the reason
for declining. Decline hardening of rare paths. Stop when a round finds nothing on
a normal path; don't push again only to satisfy a bot.

## Issues, PRs and dependencies

- Every PR closes an issue, and each PR in a stack closes its own. CI checks PRs
  into `main` or a version branch.
- Name an issue or PR by what it does and point to others by number. Plan ids
  such as "Build A1" mean nothing to a reader on GitHub.
- Commit the fix and its regression test. Keep reproduction, investigation and
  one-off benchmark scripts out of the repo.
- When a dependency upgrade breaks something, fix our code to work with the new
  version. Pinning the old one is a stop-gap that a maintainer approves first.

## Adding a lesson to this file

Record a mistake first where it happened, in the "Local review" note or the
reply. It becomes a rule when it recurs across PRs or a maintainer asks for it.
Put it in the narrowest place that works: a lint or CI check, then the skill for
that task, then a `.claude/rules/` file with `paths` for one area, and here only
if most sessions need it. Write the rule and its reason, with at most one PR or
issue as evidence. Remove it once a check enforces it, or when no review or PR
has used it for several sprints. A person approves each change.

## Code Style

- Uses `rustfmt` with vertical function parameter layout (`fn_params_layout = "Vertical"`)
- Bring items into scope with `use`; do not write fully-qualified paths at the call
  site. Prefer `use crate::query_session::QuerySession;` and then
  `QuerySession::begin(graph)` over `crate::query_session::QuerySession::begin(graph)`
  (see `src/commands/explain.rs`)
- The parser (`cypher.rs`) is hand-written, not generated from Cypher.g4 grammar file
- GraphBLAS FFI bindings are in `graph/src/graph/graphblas/mod.rs` (generated below its bindgen marker; do not edit that part)
- A comment states the current rule or reason. What the code used to do, and the
  PR that changed it, go in the commit message
- Use full names (`row_offsets`, `rank_to_node`), also when porting C code that
  abbreviates them (`xadj`, `iperm`)
- Keep clippy clean under the strict set: pedantic, nursery and cargo, from
  `[workspace.lints]` in `Cargo.toml`, which CI enforces with `-D warnings`.
  Check it before every commit:
  ```bash
  CXX=${CXX:-clang++} cargo clippy --workspace --all-targets -- -D warnings
  cargo clippy --all-targets --manifest-path native-deps/Cargo.toml -- -D warnings
  ```
  Fix every warning. Where a lint is wrong or the shape is deliberate, put a
  scoped `#[allow(clippy::<lint>, reason = "...")]` on the narrowest item it
  covers (a bench/test module at most), never a crate-wide allow. Review
  `--fix` output: its `map_or` rewrites can delete comments inside match arms.

## Configuration

`src/config.rs` lists every setting. Two that come up often:

- `CACHE_SIZE` - Query plan cache size (default: 25, range: 0-1000)
- `IMPORT_FOLDER` - CSV import path (default: `/var/lib/FalkorDB/import/`)
