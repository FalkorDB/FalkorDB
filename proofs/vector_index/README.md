# vector_index: the native vector index of #4030

This project holds the Lean side of the native vector index (#4030). Its parts:

- [`VectorIndex/Statements.lean`](VectorIndex/Statements.lean) is the first Lean block of #4030's Statements, copied verbatim. It defines the operations callers use (`Engine`), what the index must hold at a version (`expected`), and the versions callers can reach (`Published`). It has no proofs and changes only when #4030's text does.
- [`VectorIndex/SharedVector.lean`](VectorIndex/SharedVector.lean) holds the coverage rows of `SharedVector`, in `graph/src/graph/shared_vector.rs`: a vecf32 value's floats in one allocation, shared by count. Every row is `[NOT COVERED]`. The allocation, its holder count and its bytes are raw memory; the Rust unit tests check them, and each row names its test.
- [`VectorIndex/Kernels.lean`](VectorIndex/Kernels.lean) lists the search's distance kernels (`graph/src/vector_kernels.rs`) for the coverage gate. It has no model: #4310 makes no Lean claim about their f32 arithmetic, which their tests check.
- [`VectorIndex/Graph.lean`](VectorIndex/Graph.lean) holds #4313's definitions, copied verbatim: one graph's entries and links, the stack of graphs a query searches, and what a built index keeps true. The later claims use them.
- [`VectorIndex/LinkBlocks.lean`](VectorIndex/LinkBlocks.lean) models the packed link blocks of `graph/src/index/falkordb/vector/link_blocks.rs`. It proves that a block reads back the lists it holds, and that an edit changes one list. The pages above the blocks, copy-on-write and bytes are not modelled; the Rust tests check them.
- [`VectorIndex/SearchGraph.lean`](VectorIndex/SearchGraph.lean) models `VectorSearchGraph`'s edits over `Graph`: what each does to every id's entry and links, and that the entry point keeps its record.
- [`VectorIndex/Search.lean`](VectorIndex/Search.lean) holds #4314's claims, copied unchanged, and models the KNN search of `graph/src/index/falkordb/vector/search.rs` over `Graph`. It proves both: the search returns at most k ids, each once, each live (`SearchSound`), and on one connected graph with n records, min k n of them (`SearchComplete`), whatever the distances.
- [`VectorIndex/Linker.lean`](VectorIndex/Linker.lean) lists the rules that choose links (`graph/src/index/falkordb/vector/linker.rs`) for the coverage gate. It has no model: #4315's claim holds whatever links they choose, and their tests check them.
- [`VectorIndex/Insert.lean`](VectorIndex/Insert.lean) holds #4315's claim, copied unchanged, and models the writes of `graph/src/index/falkordb/vector/insert.rs` as edits of `SearchGraph.lean`'s stored graph. It proves that a write changes one id's entry and no other's (`WriteEntries`), whatever links it picks.
- [`VectorIndex/FanOut.lean`](VectorIndex/FanOut.lean) holds the coverage rows of `fan_out` in `graph/src/index/falkordb/online_build.rs`, which runs a vector step's tasks on the caller's thread and the build pool, and of what it uses. It has no model: `fan_out` schedules tasks on threads, which the models leave out, and its tests check it.
- [`VectorIndex/DeleteStep.lean`](VectorIndex/DeleteStep.lean) holds #4316's claim, copied unchanged, and models the merge's delete step of `graph/src/index/falkordb/vector/delete_step.rs`. It proves that the step drops the deleted ids' entries, keeps every other id's and leaves no link to a deleted id (`DeleteStep`), whatever links the rule chooses; that its edits, in any chunks, make that graph from a main with no tombstone; and that chunks naming the same records set the same lists.
- [`VectorIndex/Rounds.lean`](VectorIndex/Rounds.lean) models the insert rounds of `graph/src/index/falkordb/vector/rounds.rs` (#4317), the merge's insert step and the CREATE build, as edits of `SearchGraph.lean`'s stored graph. It proves that the rounds, one after another, are the ids in their order, each round at most 2% of main' and, in a build, 3% of its batch (`schedule_flatten`, `schedule_bound`), that a round's links do not depend on the order its tasks finish in (`gather_order`), and that after the rounds exactly the ids given are records and no other entry changed (`rounds_entry`, `batch_entry`, `build_entry`).
- [`VectorIndex/Reachability.lean`](VectorIndex/Reachability.lean) holds #4318's claim, copied unchanged, and models the merge's walk of `graph/src/index/falkordb/vector/reachability.rs`. It proves that the walk ends, changes no entry and leaves the graph connected (`WalkConnects`), whatever links it picks and whatever its searches meet; and that with graphs newer than main, its entry point still leads to every live record, through dead ids in one hop (`walk_found`).
- [`VectorIndex/Version.lean`](VectorIndex/Version.lean) holds #4320's claim, copied unchanged, and models one index in one version of the graph (`graph/src/index/falkordb/vector/version.rs`), with its CREATE and DROP in `falkordb_index.rs`. It proves that CREATE reports the given options or the defaults, is under construction exactly when the label has entities, and changes none of them; that DROP leaves no index; and that the held ids and the graph count are those of the graphs a query searches (`createDrop`), whatever the operations that later Tasks add.
- [`VectorIndex/Staging.lean`](VectorIndex/Staging.lean) lists what a graph write stages for the vector indexes (`graph_writes.rs` and `pending_writes.rs` in `graph/src/index/falkordb/`, #4323) for the coverage gate. It has no model: #4323 makes no Lean claim, and its tests check each write path.
- [`VectorIndex/Build.lean`](VectorIndex/Build.lean) holds #4321's claim, copied unchanged, and models the CREATE build: the batches of `graph/src/index/falkordb/vector/build.rs`, one after another into main. It proves that a batch adds exactly its entities with a valid vector and leaves main connected (`insertBatch_spec`), and that the build ends with an index that holds, its options and every entity kept (`buildPublishes`), however the scan cuts the entities and whatever links the rounds and the walk pick. How a batch commits is `proofs/native_index`'s, as for a Range column. Writes between its batches are `VectorIndex/Write.lean`'s. Batches that cannot be made are not modelled; the Rust tests check them.
- [`VectorIndex/Query.lean`](VectorIndex/Query.lean) holds #4322's claim, copied unchanged, and models the KNN query on one version (`VectorIndexVersion::query`) with the lookup and the checks before it. It proves that a query is refused in the order #4030 fixes and otherwise returns the search's ids with their `vec_distance` scores in the rows' order (`queryIsSearch`), and that a built index of one graph gives min k n rows (`built_rows`). The order on scores is proved from Lean's own model of `Float`, with no axiom of ours.
- [`VectorIndex/Write.lean`](VectorIndex/Write.lean) holds #4324's claim, copied unchanged, and models a write query on a vector index (`graph/src/index/falkordb/vector/version.rs`): the graph its Commit ops write into, the graphs it freezes, and the version it publishes. It proves that an abandoned write leaves the version as it was, and that a write keeps the options and the building flag and leaves an index that holds (`writeKeeps`), whatever links it picks; that the write's graphs may move onto a version a job published meanwhile (`rebase_live`); and that a build whose batches, and the writes and folds beside it, take turns in any order ends with what the writes left (`build_keeps_writes`).
- [`VectorIndex/Jobs.lean`](VectorIndex/Jobs.lean) holds #4325's claim, copied unchanged, and models what the fold job publishes (`VectorIndexVersion::fold`, `next_fold` and `take_fold` in `graph/src/index/falkordb/vector/version.rs`). It proves that a fold and a seal keep who is live, the options, the building flag and every entity, and that a seal keeps every query (`foldSealKeep`), over any later version that still has the graphs the job read (`takeFold_newest`); that once the index is built, P holds less than 50,000 entries before the last graph a job takes (`nextFold_bound`); and that a job never misses a request (`rest_iff`). The pool, and who requests a job, are not modelled; the Rust tests check them.

Build it with `lake build` here, or `bash proofs/lean_ci.sh vector_index` from the repository root. It needs Lean core only, no Mathlib.

## Adding coverage rows

Every production function in a file this project covers needs a coverage row, a `-- RUST` comment:

```lean
-- RUST graph/src/graph/shared_vector.rs `SharedVector::new` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
```

The row gives, in order:

1. the Rust file;
2. the function, named as `bash proofs/coverage.sh --fns <file>` prints it;
3. a bucket: `PROVEN`, `CONDITIONAL`, `AXIOMATISED`, `MODELLED` or `NOT COVERED`;
4. the Lean names, or the reason it is not covered.

Put the row above the Lean definition that models the function. A function with no Lean of its own goes in the block at the end of its file.

Each Task of #4030's build plan asks its pull request to prove its own functions here, so the steps below are for those pull requests. A change to this code outside that plan leaves the proofs of the verified functions it changes to CI's proof bot, as `CLAUDE.md` says. The bot re-proves changed functions only, so a pull request that adds or removes a production function adds or removes its row itself, as above, or the coverage gate fails. For a pull request from a fork, the bot only reports which verified functions changed; a maintainer updates their proofs by hand or from a branch of this repository.

Such a pull request follows four steps:

1. Put its model in a new file under `VectorIndex/`, for example `VectorIndex/Graph.lean`.
2. Import that file from `VectorIndex.lean`.
3. Add a row for every new function there.
4. Check that `bash proofs/coverage.sh --unmatched` reports 0 unlisted and 0 unmatched, and that `bash proofs/lean_ci.sh vector_index` passes.

CI runs both in `lean-proofs.yml`.
