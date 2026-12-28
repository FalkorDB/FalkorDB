import FalkorNativeIndex.Rebase
/-!
# `GRAPH.MEMORY USAGE` counts the native index (#3569) and `VersionedIndex::batch_len` (#3568)

| Lean | Rust |
| --- | --- |
| `NumericIndex.memoryUsage` | `NumericIndex::memory_usage` (`numeric.rs`) = `tree.heap_bytes()` |
| `IndexColumn.memoryUsage` | `VersionedIndex::memory_usage` for `IndexColumn` (`falkordb_index.rs`) |
| `EN.memoryUsage` | `IndexEntry::memory_usage` (`versioned.rs`) |
| `memoryUsage` | `FalkorDbIndex::memory_usage` (`falkordb_index.rs`) |
| `IndexColumn.batchLen` | `VersionedIndex::batch_len` for `IndexColumn` (`falkordb_index.rs`) = `EncodedTuples::len` |

`CowBTree::heap_bytes` (a walk of every page) is proved in `proofs/cow_btree` (`heapBytes_eq`, for a tree
satisfying `TreeWF`; every tree reachable through the public API does: `Reachable_wf_asserted`); it is the
parameter `hb` here, so these theorems say how the sizes are combined, not what a page weighs. The
serialized size of a `RoaringTreemap` (`Written::since_last_indexer_step`) is the parameter `ser`.
-/
namespace NI

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::memory_usage` [PROVEN] Memory.memoryUsage: memoryUsage_add, memoryUsage_nil, memoryUsage_no_vectors (sum over every node and edge column and, #4544, every vector index; CCH not counted) (#3569)
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::memory_usage` [PROVEN] TI.memoryUsage: memoryUsage_two_trees
/-- `NumericIndex::memory_usage`: `hb` is `CowBTree::heap_bytes` of the tree. -/
def NumericIndex.memoryUsage (hb : NumericIndex → Nat) (ix : NumericIndex) : Nat := hb ix

-- RUST graph/src/index/falkordb/falkordb_index.rs `<IndexColumn as VersionedIndex>::memory_usage` [PROVEN] Memory.IndexColumn.memoryUsage (delegates to NumericIndex::memory_usage = CowBTree::heap_bytes, proved in cow_btree heapBytes_eq for a TreeWF tree (every reachable tree is: Reachable_wf_asserted); the walk is the parameter hb) (#3569)
def IndexColumn.memoryUsage (hb : NumericIndex → Nat) : IndexColumn → Nat
  | .numeric ix => ix.memoryUsage hb

-- RUST graph/src/index/falkordb/versioned.rs `IndexEntry::memory_usage` [PROVEN] Memory.EN.memoryUsage: memoryUsage_ready, memoryUsage_building, memoryUsage_building_quiet (the pages, plus the since set's serialized size while Building and non-empty; by_this_version not counted) (#3569)
/-- `IndexEntry::memory_usage`: the column's pages, plus, while `Building` with entities written since a batch
    last committed, their serialized size. `by_this_version` is not counted (a published version has it
    empty). -/
def EN.memoryUsage (hb : NumericIndex → Nat) (ser : List Nat → Nat) (e : EN) : Nat :=
  let written := match e.state with
    | .building _ w => if w.since.isEmpty then 0 else ser w.since
    | .ready => 0
  e.index.memoryUsage hb + written

/-- `FalkorDbIndex::memory_usage`: every node column, every edge column and (#4544) every native vector
    index; `vecs` is each vector index's `IndexEntry::memory_usage` (its graphs' allocations are not
    modelled: `<VectorIndexVersion as VersionedIndex>::memory_usage` is NOT COVERED). -/
def memoryUsage (hb : NumericIndex → Nat) (ser : List Nat → Nat) (nodeCols edgeCols : List EN) (vecs : List Nat) : Nat :=
  ((nodeCols ++ edgeCols).map (EN.memoryUsage hb ser)).sum + vecs.sum

theorem EN.memoryUsage_ready (hb : NumericIndex → Nat) (ser : List Nat → Nat) (e : EN)
    (h : e.state = .ready) : e.memoryUsage hb ser = e.index.memoryUsage hb := by
  simp [EN.memoryUsage, h]

theorem EN.memoryUsage_building (hb : NumericIndex → Nat) (ser : List Nat → Nat) (e : EN) (n : BuildCursor)
    (w : Written) (h : e.state = .building n w) :
    e.memoryUsage hb ser = e.index.memoryUsage hb + (if w.since.isEmpty then 0 else ser w.since) := by
  simp [EN.memoryUsage, h]

/-- Nothing written since the last batch: the pages alone. -/
theorem EN.memoryUsage_building_quiet (hb : NumericIndex → Nat) (ser : List Nat → Nat) (e : EN)
    (n : BuildCursor) (w : Written) (h : e.state = .building n w) (hs : w.since = []) :
    e.memoryUsage hb ser = e.index.memoryUsage hb := by
  simp [EN.memoryUsage, h, hs]

theorem memoryUsage_nil (hb : NumericIndex → Nat) (ser : List Nat → Nat) : memoryUsage hb ser [] [] [] = 0 := rfl

/-- The node columns, the edge columns and the vector indexes add. -/
theorem memoryUsage_add (hb : NumericIndex → Nat) (ser : List Nat → Nat) (ns es : List EN) (vs : List Nat) :
    memoryUsage hb ser ns es vs =
      (ns.map (EN.memoryUsage hb ser)).sum + (es.map (EN.memoryUsage hb ser)).sum + vs.sum := by
  simp [memoryUsage, List.map_append, List.sum_append]

/-- With no vector index, the columns alone (as before #4544). -/
theorem memoryUsage_no_vectors (hb : NumericIndex → Nat) (ser : List Nat → Nat) (ns es : List EN) :
    memoryUsage hb ser ns es [] =
      (ns.map (EN.memoryUsage hb ser)).sum + (es.map (EN.memoryUsage hb ser)).sum := by
  simp [memoryUsage_add]

-- RUST graph/src/index/falkordb/numeric.rs `<NumericIndex as RangeKind>::memory_usage` [PROVEN] two trees' pages summed: memoryUsage_two_trees (the page walk is cow_btree's heapBytes_eq)
-- RUST graph/src/index/falkordb/range.rs `RangeKind::memory_usage` [PROVEN] trait signature; impl: memoryUsage_two_trees
-- RUST graph/src/index/falkordb/range.rs `RangeIndex::memory_usage` [PROVEN] memoryUsage_two_trees; #3738 numeric + tag (RangeKinds.lean): RangeKinds.memoryUsage_kinds; #2527 + geo: RangeKinds.memoryUsage_kinds
/-- `NumericIndex::memory_usage` (`numeric.rs`) walks the two trees: with `ht` = `CowBTree::heap_bytes`
    of one tree, the parameter `hb` is `ht` of the scalar tree plus `ht` of the array tree (#2453). -/
theorem memoryUsage_two_trees (ht : List Nat → Nat) (ix : NumericIndex) :
    ix.memoryUsage (fun i => ht i.tree + ht i.arrayTree) = ht ix.tree + ht ix.arrayTree := rfl

/-- `batch_len`: the number of tuples in the batch (`EncodedTuples::len`; `IndexColumn.batchLen` is defined in `Batch.lean`, where the fit reads it). -/
theorem IndexColumn.batchLen_spec (b : EncodedTuples) : IndexColumn.batchLen b = b.scalar.length + b.array.length := rfl

end NI
