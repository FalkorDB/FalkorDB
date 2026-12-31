# graph_queries: the graph's own bookkeeping (ids, labels, types, deletes, constraints)

This project proves what `Graph` in `graph/src/graph/graph.rs` and `constraint.rs` promises about its own state, and shows with concrete counterexamples where it breaks. The graph keeps many structures that must agree with each other: the id spaces, the adjacency matrix, the per-type relationship tensors, each edge's type (kept in the endpoint index's type column since #3967), the node×label matrix and the per-label diagonals. Several user-facing behaviours depend on that agreement:

- `DELETE` and `DETACH DELETE` (the entity disappears from every structure, its id is recycled);
- `CREATE` reusing a deleted id (nothing of the old entity shows through);
- `type(r)`, `labels(n)`, degree and neighbour reads;
- `SET n:L` / `REMOVE n:L`;
- `GRAPH.CONSTRAINT CREATE` / `DROP`;
- commit-time validation of a write (`Graph::validate`) and `GRAPH.EFFECT` replay.

The Lean↔Rust map is the `-- RUST` comments in the Lean files, and every file starts with its own `file:line` table. This README explains *what* is proven and *why it matters*.

## The questions this project answers

**1. Does deleting a relationship erase everything about it?**

`deleteRels_clears` proves that it does: every deleted edge loses its type entry, its endpoints and its tensor entry, and its id goes into the recycle bin. `deleteRels_no_type` and `deleteImplicit_no_type` prove the type reads as absent afterwards.

- `type_cleared_after_registration` proves a delete after a type registration still clears the type (`getTypeIdMut_keeps_relTypes`: registration leaves every edge's type alone).
- Since #3967 a graph holds at most 65,535 relationship types with relationships (`maxTypeId` = 65534, `u16::MAX` marks an empty slot). `createRelsBulk_type_refused` proves a create whose type has no slot is refused before any id is taken, and `createRelsBulk_types` that every created edge reads back its type.

**2. Do the id spaces and the graph agree at commit?**

Since #2846 the graph keeps no counters of its own; two `IdSpace`s own the ids. `validate_ok_iff` proves `Graph::validate` accepts exactly when both id batches verify **and** every relationship the batch created still ends at two live nodes (#3022, `verifyCreatedRels_spec`). `markNodesLive_spec` proves `create_nodes` gives every new id a matrix row, and `rollIdBatches_spec` proves rolling to a new version re-anchors both batches with an empty ledger.

These theorems take the id-space behaviour as an argument (`IdSpaceContract`). It is not left as an assumption: `rustIdOps_contract` proves the contract for a line-by-line model of the five `id_space.rs` mutators, and `IdRustUse.lean` applies every such theorem to it (`markNodesLive_spec_rust`, `deleteRels_clears_rust`, …).

**3. Can a matrix be grown past what GraphBLAS accepts?**

No, provided the capacity it starts from is itself at most `GrB_INDEX_MAX` (an already-larger capacity is returned unchanged; every capacity the graph holds is). `growCap_le_max` proves `grow_cap` then never exceeds `GrB_INDEX_MAX`, `growCap_ge_needed` that it reaches every size `IdSpace::create` lets through, and `growCap_chunked` that it grows in whole chunks (or stops at the clamp).

**4. Does `first_node_with_relationships` find the right node?**

Yes, for every graph the engine builds. Two layers:

- `firstNodeWithRels_reads` (**no hypothesis on the graph**) says what the code computes from the matrices it reads: for any `nodes` the result is `None` when the adjacency matrix is empty, else the first id of the `take_while(id < nrows)` prefix of `nodes` whose adjacency row is non-empty or whose row of the maintained adjacency transpose `adjacency_matrix_t` is non-empty (`hasRead`). The GraphBLAS calls are the hypothesis structure `BulkOps`.
- `AdjExact` (the adjacency matrix is exactly the union of the relationship tensors, every endpoint a row) with `AdjT` (`adjacency_matrix_t` is exactly the transpose of the adjacency matrix) turns "read as having a relationship" into "has an edge": `firstNodeWithRels_spec` returns exactly the lowest node of the set with a relationship in either direction, and every early `None` is sound. `AdjInv.lean` proves `AdjExact` (inside the invariant `GInv`, which also carries "adjacency is `node_cap × node_cap`" and "every tensor edge is in the endpoint index with its own endpoints and type") holds for `Graph::new` (`GInv_newG`) and is kept by every mutator that touches the adjacency matrix or a tensor: `GInv_createRelsBulk`, `GInvX_deleteRels`, `GInv_commitDeletes` (`delete_implicit_edges` then `delete_relationships`; between the two the matrix is exact except for edges between two deleted nodes, which `GInvX` tracks, and the explicit pass removes them), `GInv_resize` / `GInv_growForNodes` / `GInv_createNodes`, `GInv_getRelMatMut`, `GInv_deleteNodes`. `Built_inv` closes it: every graph built by a sequence of these steps has `GInv`, and `Built_adjT` gives `AdjT`, so `firstNodeWithRels_built` states the result for it.

Two premises of the create step are discharged by its callers, not here: every endpoint is a node row (`require_live` in the effects apply, `validate` at commit) and a created id is not already in a tensor (`IdSpace::create` refuses a live id). **Trusted:** a graph decoded from an RDB. `Graph::restore` takes the adjacency matrix as decoded and nothing compares it with the tensors, so a corrupt file can break `AdjExact` (`GInv_rebuildNodeMs` proves the post-load resize keeps the invariant if the decoded graph has it; `AdjT` needs no such premise, since the load rebuilds `adjacency_matrix_t` from the decoded adjacency matrix, `AdjT_rebuildNodeMs`). `delete_implicit_edges`' model clears a pair of two deleted nodes even when an explicit same-type edge still holds it in its tensor; Rust leaves it for the explicit pass, which clears it, so the matrix after the commit is the same.

**5. Do labels stay consistent?**

`setLabelsProduct_spec`, `setLabelsBulk_spec`, `removeLabels_spec` and `deleteNodes_spec` prove the node×label matrix and the per-label diagonals stay in agreement (`LabCons`) through every label write and node delete. A deleted node keeps no label and no attributes. A label write at a node id at or beyond `node_cap` is dropped silently, in the node×label matrix and the label's diagonal alike (`setLabelsBulk_drops_out_of_bounds`); the two label specs assume `LabDim` (every label matrix and the node×label matrix have `node_cap` rows, and the latter one column per label).

**5b. Does a load keep the matrices it decodes?**

Yes. `rebuild_derived_matrices` takes `node_cap = max(node_cap, saved)` before resizing: `rebuild_never_shrinks` proves no node matrix ends smaller than decoded, and `rebuild_keeps_entries` that every decoded entry inside the resized dimensions survives (adjacency by its own bounds; `node_labels` and the label matrices as the label count and the square node cap, so a decoded matrix of an unexpected shape is outside the claim) (both for the node matrices only; the relationship tensors' half, that `Tensor::resize` never shrinks, is proven in `proofs/versioned_matrix`).

**6. Is each relationship reported once?**

`byType_both_once` proves `get_node_relationships_by_type(.., Both)` lists every incident edge exactly once, self-loops included. So does `get_node_relationships`: `nodeRels_once` proves it lists each incident edge once, and `nodeRels_eq_byType` that it equals the `Both` listing.

**7. Is a constraint identified by its property *set*?**

No. `cmatches_iff` proves constraint matching is plain equality of the property *list*, in order. So `UNIQUE (a, b)` and `UNIQUE (b, a)` are two constraints to Rust (`cmatches_order_sensitive`); C answers "Constraint already exists".

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `deleteRels_clears` | A deleted relationship loses its type entry, endpoints and tensor entry, and its id is recycled | `Delete.lean` |
| `type_cleared_after_registration` | Registering a type (constraint creation, a replica's schema record) does not stop a later delete from clearing the type | `Delete.lean` |
| `getTypeIdMut_keeps_relTypes`, `registerRelType_keeps_relTypes` | Registering a type changes no edge's type | `Schema.lean` |
| `createRelsBulk_types`, `createRelsBulk_type_refused`, `relTypesFit_full` | Each created edge reads back its type; a type past the 65,535-type limit is refused before anything changes (#3967) | `Delete.lean`, `Schema.lean` |
| `validate_ok_iff`, `verifyCreatedRels_spec` | Commit validation accepts exactly two verified batches whose created relationships end at live nodes; an error names a real offender | `Ids.lean` |
| `markNodesLive_spec`, `rollIdBatches_spec`, `newVersion_spec` | Creating nodes, rolling batches and opening a version move the ids exactly as intended | `Ids.lean` |
| `rustIdOps_contract` | The Rust `IdSpace` mutators satisfy the contract the theorems above assume | `IdRust.lean` |
| `growCap_le_max`, `growCap_ge_needed`, `growCap_chunked` | `grow_cap` always terminates, never passes `GrB_INDEX_MAX` (from a start at or below it), and reaches every legal size | `Schema.lean` |
| `firstNodeWithRels_reads` | `first_node_with_relationships` returns the lowest in-range node its matrices mark as having a relationship, for any graph | `FirstRel.lean` |
| `firstNodeWithRels_spec`, `firstNodeWithRels_built` | …which is the lowest node with a relationship, under `AdjExact` and `AdjT` / for every graph the mutators build | `FirstRel.lean`, `AdjInv.lean` |
| `GInv_createRelsBulk`, `GInvX_deleteRels`, `GInv_commitDeletes`, `Built_inv` | The adjacency matrix stays exactly the union of the tensors through every mutator | `AdjInv.lean` |
| `AdjT_createRelsBulk`, `AdjT_deleteRels`, `AdjT_commitDeletes`, `AdjT_rebuildNodeMs`, `Built_adjT`, `adjT_mem` | The maintained `adjacency_matrix_t` (#3591) stays exactly the adjacency's transpose through every mutator, `connect_pairs` / `disconnect_pairs` included | `AdjInv.lean` |
| `deleteImplicit_no_dangling`, `deleteImplicit_freed` | `DETACH DELETE` leaves no (non-explicit) edge touching a deleted node, and every edge it removes ends up in the recycle bin | `Delete.lean` |
| `createRelsBulk_endpoints`, `createRelsBulk_ragged`, `createRelsBulk_dup` | Bulk relationship creation records the right endpoints and refuses malformed batches (#2846) | `Delete.lean` |
| `setLabelsProduct_spec`, `deleteNodes_spec` | Label writes and node deletes keep the label matrices consistent | `Labels.lean` |
| `getOrCreate_spec` | The attribute dictionary never hands out an id that wraps when cast to `u16` | `Attrs.lean` |
| `byType_both_once` | Typed neighbour reads list each incident edge once | `Queries.lean` |
| `two_phase_eq`, `upsert_twice` | Constraint validation's two phases equal a one-pass update; a constraint announced twice is not duplicated | `Constraints.lean` |

### How `deleteRels_clears` is proved

1. **Model the type.** `G` (`Basic.lean`) is `struct Graph` with every GraphBLAS object replaced by its mathematical content. A matrix `Mat` is its dimensions plus a list of stored coordinates. A tensor `Ten` is a list of `(src, dst, edge_id)` triples. `proofs/versioned_matrix` proves this abstraction is sound (its `run_repr`).
2. **Model the failure mode.** `Mat.removeMask` removes the masked coordinates only when the mask and the matrix have the same dimensions; otherwise it changes nothing. That is what the release build does, because the `GrB_DIMENSION_MISMATCH` is only `debug_assert`ed.
3. **Model the function.** `deleteRels` follows `delete_relationships`. Phase 1 (`resolveRels`) finds each edge's type and endpoints without mutating. Phase 2 releases the ids through the id space `O`, filters the tensors, clears each edge's type (`relTypes`, the endpoint index's type column) and removes the mask from the adjacency matrix.
4. **Case structure.** There are three cases: an empty input, a refused release (`deleteRels_refused`: nothing changes), and success. In the success case each of the four facts follows from the definitions.
5. **Hypothesis.** `hC : IdSpaceContract O` is discharged by `rustIdOps_contract`, so `deleteRels_clears_rust` holds with no assumption. (Before #3967 a second hypothesis said the type matrix was as wide as the type table; the matrix is gone.)

## Bugs found

Each bug was reproduced against a live server and compared with C before it was recorded (see [`../FINDINGS.md`](../FINDINGS.md)).

| # | Theorem (counterexample) | What it means | Status |
|---|---|---|---|
| W4-graph-3 | `cmatches_order_sensitive` | `UNIQUE NODE L (a,b)` then `(b,a)` creates both; C says "Constraint already exists" | **Open** |

Also recorded, not a bug in this project's sense: `CREATE INDEX` on a new label reports `Labels added: 1` in Rust but not in C, because the label is interned before the indexer can refuse. C itself refuses `GRAPH.CONSTRAINT DROP … (b,a)` after reporting `(a,b)` exists. UDF `node.getNeighbors()` with no argument errors in Rust ("Error converting from js 'undefined' into type 'object'") while C answers (`udf/js_classes.rs`, outside this project).

## Files

| File | What's in it |
|---|---|
| `Basic.lean` | The abstract graph `G`, `Mat`, `Ten`, `Constraint` |
| `Schema.lean` | `grow_cap`/`resize`, label and type tables, `get_*_id_mut`, `register_relationship_type`, label/type checks, counts |
| `Attrs.lean` | Attribute-name dictionary (`get_or_create`, the `u16` cap), name↔id, store reads |
| `IdContract.lean` | `IdSpace` readers restated verbatim and the hypothesis `IdSpaceContract` |
| `IdRust.lean` | `rustIdOps` (the Rust `IdSpace` mutators) and `rustIdOps_contract` |
| `IdRustUse.lean` | Every contract-taking theorem instantiated at `rustIdOps` (`*_rust`) |
| `Ids.lean` | Id bounds, batches, `validate`, `create_nodes`, `new`, `restore`, `new_version`, derived-matrix rebuild |
| `Queries.lean` | Incident edges, degrees, `get_nodes`, label lookups, matrix builders |
| `Delete.lean` | `delete_relationships`, `delete_implicit_edges`, `create_relationships_bulk` |
| `Labels.lean` | Label writes and `delete_nodes` |
| `Index.lean` | Index glue, `index_info` with the native build pass, memory report, payload dispatch, plan cache |
| `Constraints.lean` | `constraint.rs` and constraint management; bug W4-graph-3 |
| `Accessors.lean` | Projections, newtypes, attribute getters |
| `FirstRel.lean` | `first_node_with_relationships` (#3022): the unconditional `firstNodeWithRels_reads` and the `AdjExact` + `AdjT` spec |
| `AdjInv.lean` | `GInv` (`AdjExact` + dimensions + endpoint-index agreement) through every mutator; `Built_inv`; `AdjT` (the adjacency transpose) through every mutator; `Built_adjT` |
| `Pinned.lean` | Facts mutation testing found no other theorem checked |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

The lakefile has no path dependencies. `IdRust.lean` copies `proofs/id_space`'s model into list form rather than importing it.

## Coverage

The project has 189 coverage rows (181 in `graph.rs`, 4 in `constraint.rs`, 3 in `schema_hash.rs`, 1 in `schema.rs`):

| Bucket | Rows |
|---|---|
| PROVEN | 179 |
| CONDITIONAL | 0 |
| AXIOMATISED | 10 |

- **AXIOMATISED:** functions that only hand off to code outside this project:
  - GraphBLAS fold and wait (`flush_for_bulk`, `fold_oversized_deltas`, `wait_all`; `proofs/versioned_matrix` proves folds keep the logical content);
  - RediSearch delegations (`is_indexed`, `is_edge_indexed`, `fulltext_query_nodes`, `fulltext_query_edges`, `cancel_indexing`);
  - mutex plumbing (`index_locks`, `set_indexer_graph`).
- **#3751:** the native Range index became unconditional. The rows whose bodies it touched (`new`, `new_version`, the attribute and label writers, `delete_relationships`, `create_index`, `create_index_sync`, `populate_indexes_sync`, `drop_index`, `index_info`, `memory_usage_report`) keep their models: the native index's staged changes (`docs.native`) and its column state are `proofs/native_index`'s and sit beside the modelled effects. `index_info` now passes every info through `add_native_build` (`indexInfo_spec`, `indexInfo_progress_le`).

## What the model does not cover

- Matrix dimensions are modelled only where they matter (`Mat.get`, `Mat.removeMask`); elsewhere a matrix is its coordinate set.
- Attribute *store* internals are abstract (they belong to `proofs/pending_commit` and `proofs/columnar`); attribute values are an abstract type `V`.
- The indexer is a parameter: index theorems hold for any indexer behaviour, and the native-index plumbing belongs to `proofs/native_index` and `proofs/index_layer`.
- `first_node_with_relationships` takes the GraphBLAS `mxv`/iterator spec as the hypothesis `BulkOps` (`proofs/graphblas_wrappers` proves `count_in_rows` against it).
- Concurrency is not modelled.

## Build and check

```bash
(cd proofs/graph_queries && lake build)    # this project
bash proofs/lean_ci.sh graph_queries     # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                  # repo-wide coverage report
```

**When you change `graph.rs`, `constraint.rs` or `id_space.rs`:**

1. Find the function's `-- RUST` comment in the Lean files (for `id_space.rs`, update `IdRust.lean` as well as `proofs/id_space`).
2. Update its Lean model to match.
3. Re-run the build.

If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR.
