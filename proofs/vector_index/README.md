# vector_index: the native vector index of #4030

This project holds the Lean side of the native vector index (#4030). It has three parts:

- [`VectorIndex/Statements.lean`](VectorIndex/Statements.lean) is the first Lean block of #4030's Statements, copied verbatim. It defines the operations callers use (`Engine`), what the index must hold at a version (`expected`), and the versions callers can reach (`Published`). It has no proofs and changes only when #4030's text does.
- [`VectorIndex/Store.lean`](VectorIndex/Store.lean) models the vector store, `VectorStore` in `graph/src/graph/vector_store.rs`, and proves what it reads back.
- [`VectorIndex/Attributes.lean`](VectorIndex/Attributes.lean) models how the attribute store (`graph/src/graph/attribute_store.rs`) keeps vecf32 values in those stores, and proves its writes keep each vector with its marker.

Build it with `lake build` here, or `bash proofs/lean_ci.sh vector_index` from the repository root. It needs Lean core only, no Mathlib.

## The vector store

A version of the store maps an entity id to its vector. The Rust keeps it as a radix tree:

- leaves of 32 vectors;
- directories of 256 leaves;
- upper nodes of 256 directories;
- a root array with one upper node per 2^21 ids, grown to fit the largest id set, and freed when the store is empty.

A write copies only the root array and its own path, so other versions keep theirs.

The model keeps that shape:

- `Tree V h` is the node `h` levels above the leaves: a leaf, a directory or an upper node;
- each Rust array is a function `Nat → Option _`, the root array included;
- `Store V` is the root array: slot `rootSlot id` holds `id`'s upper node.

A vector is abstract (`V`).

**1. Does the store read back what was written?**

Yes:

- `fresh_refines`: from an empty store, any sequence of `set` and `remove` reads as a plain map from id to vector updated the same way, and leaves the store well-formed.
- `run_refines`: the same from any well-formed store.

Pointwise:

- `storeGet_set_self`, `storeGet_set_other`: after `set`, `id` reads the new vector and every other id is unchanged.
- `storeSet_replaced`: `set` returns the vector it replaced.
- `storeGet_remove_self`, `storeGet_remove_other`, `storeRemove_removed`: the same for `remove`.
- `storeFetch_length`, `storeFetch_getElem`: `fetch` returns one entry per id, in order, each that id's vector.
- `fetchUnder_prefix`, `fetchUnder_suffix`: extending `out` keeps what it held and appends those entries; `fetch` clears `out` first (`fetchUnder_nil`).

**2. Does the tree keep its shape?**

`WF` is what the Rust keeps:

- each live count equals the slots in use;
- no slot past the array is used;
- no child is kept that holds nothing.

`StoreWF` adds that every upper node in the root array is well-formed and holds something: one left holding nothing leaves its slot.

`wf_set` and `wf_remove` show the tree's writes keep `WF`; `storeWF_set` and `storeWF_remove` show the store's keep `StoreWF`.

`holdsOnly_spec` proves `holds_only` means what `remove` needs: `id`'s vector is there, and nothing else is. That is why `remove` can drop a node whole without copying it. `remove_live_pos` proves a node that held more than `id`'s vector still holds something afterwards.

**3. Do ids that share an upper node stay apart?**

Yes. `low_ne_of_rootSlot_eq`: two different ids with the same root slot differ in the 21 bits their upper node resolves, so `get_set_other` and `get_remove_other` apply inside the node.

The array's length is not modelled: a slot past its end reads as none, as `Vec::get` does, and the Rust frees the array only when every slot is already none.

### What the model does not cover

- **The allocation of a vector and its holder count.** That `fetch` borrows a version's own allocation and never copies it (Constraint 1) is raw memory. The Rust unit tests check it; they also ran clean under Miri, run by hand and not in CI.
- **Bytes and counts.** `memory_usage` is tested against a counting allocator and a walk of the root array and tree; `len` against the walk.
- **Copy-on-write.** Versions are values here, so an older version is unchanged by construction. In the Rust, `Arc::make_mut` provides it. A test checks it, with a control that writes into a shared leaf and must fail.
- **`VectorStores`.** Its binary search over the attribute table is not modelled.
- **The prefetch.** Its hints change nothing a program observes but timing. A test checks that every version fetches the same allocations and bits after it, with the same counts, length, bytes and root, and that it keeps no memory; its control, a prefetch that takes a count, must fail. Another test records the lines it asks for: those a fetch reads, stage by stage, at the cache level each stage names.

Each of these has a `[NOT COVERED]` row naming the test that checks it.

## Vectors in the attribute store

An entity's span holds an entry per attribute: a value stored in its block, or a vector marker. The marked vector is in the attribute's `VectorStore`, under the entity's id. The model is one version: spans and stores are functions, and a vector (`V`) and every other value (`B`) are abstract.

`InStep` says each marker has its vector, and each vector its marker.

**1. Does every write keep them in step?**

Yes, from the empty store (`inStep_empty`):

- `inStep_setAttr`, `inStep_write`: setting attributes, as `insert_attrs` and `insert_attrs_rows` do. A vector, another value, and null (REMOVE) are each one case.
- `inStep_clear`: `remove_all` (DELETE).
- `inStep_replace`: replacing an entity's whole set, as the importers and the decoder do.

**2. Does a read return what was written?**

Yes:

- `read_setAttr_self`, `read_setAttr_other`: after a write, the attribute written reads its new value, and nothing else changes.
- `read_write_mem`, `read_write_absent`: the same for a write of several attributes, which must be distinct.
- `read_clear_self`, `read_clear_other`: after DELETE, the entity reads nothing, and the other entities are unchanged.
- `read_replace_mem`, `read_replace_absent`: after a replace, the entity reads exactly the new set.
- `marker_has_vector`: a marker's vector is always there, so `EntityVectors::get`'s `expect` never fires.

**What it rests on.** `holds_vectors` answers from a byte count, outside the model. When it says "no vector", a write skips its removals. The write theorems take as a hypothesis (`GuardSound`) that it says so only when no vector is held. The rows that depend on it are `CONDITIONAL`. The unit test `writes_keep_each_marker_and_its_vector_together` checks the byte count against the vectors held.

The model's span is a function, so it keeps one entry per attribute. The Rust's spans match it only because every write names each attribute at most once. Every span write requires that, and `update_vectors` asserts it in debug builds. The same `CONDITIONAL` rows name this condition too.

## Adding coverage rows

Every production function in a file this project covers needs a coverage row, a `-- RUST` comment:

```lean
-- RUST graph/src/graph/vector_store.rs `VectorStore::set` [PROVEN] run_refines, storeGet_set_self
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
