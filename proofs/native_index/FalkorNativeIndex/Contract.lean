import FalkorNativeIndex.Tree
import FalkorCowBTree.InsertBatchWF
import FalkorCowBTree.Extract
import FalkorCowBTree.ApiAssert

/-!
# The `CowBTree` contract of `Tree.lean`, discharged

`Tree.lean` models the tree as its sorted entry list, each operation as its content spec. Those specs
are proven in `proofs/cow_btree` for well-formed trees (`TreeWF`). Every tree the Rust API can build is well-formed (`CowBTree.Reachable_wf_asserted`: `new`,
`from_sorted`, then any sequence of `insert`, `remove`, `insert_batch`, `remove_batch`), so the
hypothesis the numeric-index rows rested on is discharged. Each theorem below, except
`contract_fromSorted` (which constructs its tree and needs no const assert), takes a reachable tree
on a configuration the const assert admits and shows the Rust operation (the cow_btree model) returns
a reachable tree whose entries are exactly this project's `t*` model of it.
-/

namespace NI

open CowBTree (Cfg Node Reachable constAssert HI SortedLe toList)

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::apply` [PROVEN] CowBTree content contract (Tree.lean) discharged since #3283: every reachable tree is TreeWF (cow_btree Reachable_wf_asserted; removeBatchTree_wf, insertBatch_wf, fromSorted_wf) and each op is its t* model (Contract.lean: contract_fromSorted/insert/remove/insertBatch/removeBatch/range); FalkorDbIndex.apply (with `place`): apply_empties, applyWrites_numeric (= sequential per column, filtered by the column's build state), applyWrites_state
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::apply_writes` [PROVEN] CowBTree content contract (Tree.lean) discharged since #3283: every reachable tree is TreeWF (cow_btree Reachable_wf_asserted; removeBatchTree_wf, insertBatch_wf, fromSorted_wf) and each op is its t* model (Contract.lean: contract_fromSorted/insert/remove/insertBatch/removeBatch/range); applyWrites/applyStep: applyWrites_numeric, applyWrites_state, writerRecord_eq_sequential
/-- `CowBTree::from_sorted` (`cow_btree/mod.rs`) is `tFromSorted`. -/
theorem contract_fromSorted (c : Cfg) (pairs : List Nat) (hs : Sorted pairs) (hlt : ∀ e ∈ pairs, e < HI) :
    Reachable c (CowBTree.fromSorted c pairs).2 (CowBTree.fromSorted c pairs).1 ∧
      toList (CowBTree.fromSorted c pairs).2 (CowBTree.fromSorted c pairs).1 = tFromSorted pairs :=
  ⟨.fromSorted pairs hs hlt, (CowBTree.fromSorted_wf c pairs hs hlt).2⟩

/-- `CowBTree::insert` (`cow_btree/mod.rs`) is `tInsert`. -/
theorem contract_insert (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (x : Nat) (hx : x < HI) :
    Reachable c (CowBTree.insert c h t x).2 (CowBTree.insert c h t x).1 ∧
      toList (CowBTree.insert c h t x).2 (CowBTree.insert c h t x).1 = tInsert (toList h t) x :=
  ⟨.insert x hr hx, (CowBTree.insert_spec c h t x (CowBTree.Reachable_wf_asserted c D ha hr) hx).2⟩

/-- `CowBTree::remove` (`cow_btree/mod.rs`) is `tRemove`. -/
theorem contract_remove (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (x : Nat) (hx : x < HI) :
    Reachable c (CowBTree.remove c h t x).2 (CowBTree.remove c h t x).1 ∧
      toList (CowBTree.remove c h t x).2 (CowBTree.remove c h t x).1 = tRemove (toList h t) x :=
  ⟨.remove x hr hx,
    (CowBTree.remove_spec c (CowBTree.constAssert_B4 ha) h t x (CowBTree.Reachable_wf_asserted c D ha hr) hx).2⟩

/-- `CowBTree::insert_batch` (`cow_btree/mod.rs`) is `tInsertBatch`. -/
theorem contract_insertBatch (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (batch : List Nat) (hb : SortedLe batch) (hlt : ∀ e ∈ batch, e < HI) :
    Reachable c (CowBTree.insertBatch c h t batch).2 (CowBTree.insertBatch c h t batch).1 ∧
      toList (CowBTree.insertBatch c h t batch).2 (CowBTree.insertBatch c h t batch).1 =
        tInsertBatch (toList h t) batch := by
  have hw := CowBTree.Reachable_wf_asserted c D ha hr
  obtain ⟨_, hs, hm⟩ := CowBTree.insertBatch_wf c h t batch hw hb hlt
  refine ⟨.insertBatch batch hr hb hlt, sorted_ext hs (sorted_insertBatch batch _ (CowBTree.TreeWF_sorted hw))
    (fun e => by rw [hm e, mem_insertBatch])⟩

/-- `CowBTree::remove_batch` (`cow_btree/mod.rs`) is `tRemoveBatch` (and does not panic on a
    sorted batch). -/
theorem contract_removeBatch (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (batch : List Nat) (hb : SortedLe batch) :
    ∃ t' h', CowBTree.removeBatchTree c h t batch = some (t', h') ∧ Reachable c h' t' ∧
      toList h' t' = tRemoveBatch (toList h t) batch := by
  obtain ⟨t', h', he, _, ht⟩ :=
    CowBTree.removeBatchTree_wf c (CowBTree.constAssert_B4 ha) h t batch (CowBTree.Reachable_wf_asserted c D ha hr) hb
  refine ⟨t', h', he, .removeBatch batch hr hb he, ?_⟩
  rw [ht]
  simp [tRemoveBatch]

/-- `CowBTree::range` (`cow_btree/mod.rs`, collected; `n` bounds the collection) is `tRange`. -/
theorem contract_range (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (lo hi n : Nat) (hn : (toList h t).length ≤ n) :
    CowBTree.rangeWith CowBTree.DocExtract h t lo hi n = tRange (toList h t) lo hi :=
  CowBTree.rangeDocs_spec c h t lo hi n (CowBTree.Reachable_wf_asserted c D ha hr) hn

/-! ## The write API's `assert!`s, discharged

`from_sorted` panics on input that is not strictly sorted and `insert_batch` on an unsorted batch
(`CowBTree.fromSortedTree`, `CowBTree.insertBatchTree`: `none` is the panic). The numeric index's only
callers are `add_sorted` (`numeric.rs`: an empty tree is bulk-built with `from_sorted`, else `insert_batch`),
and its input is always `sortDedup _` (`sortDedup_spec`: strictly sorted). The numeric tree's doc width is
`DOC_BYTES = 8` (`numeric.rs`), where the `doc_le_bytes` assert never fires (`CowBTree.docFits_eight`). -/

/-- `CowBTree::from_sorted` on strictly sorted input does not panic and is `tFromSorted`. -/
theorem contract_fromSorted_checked (c : Cfg) (pairs : List Nat) (hs : Sorted pairs) (hlt : ∀ e ∈ pairs, e < HI) :
    ∃ r, CowBTree.fromSortedTree c pairs = some r ∧ Reachable c r.2 r.1 ∧ toList r.2 r.1 = tFromSorted pairs :=
  ⟨_, CowBTree.fromSortedTree_sorted c pairs hs, (contract_fromSorted c pairs hs hlt).1,
    (contract_fromSorted c pairs hs hlt).2⟩

/-- `CowBTree::insert_batch` on a sorted batch does not panic and is `tInsertBatch`. -/
theorem contract_insertBatch_checked (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (batch : List Nat) (hb : SortedLe batch) (hlt : ∀ e ∈ batch, e < HI) :
    ∃ r, CowBTree.insertBatchTree c h t batch = some r ∧ Reachable c r.2 r.1 ∧
      toList r.2 r.1 = tInsertBatch (toList h t) batch :=
  ⟨_, CowBTree.insertBatchTree_sorted c h t batch hb, (contract_insertBatch c D ha hr batch hb hlt).1,
    (contract_insertBatch c D ha hr batch hb hlt).2⟩

/-- **`add_sorted` (`numeric.rs`) never trips an assert of the tree.** On strictly sorted, unique `new`
    (every caller passes `sortDedup _`, `sortDedup_spec`): into an empty tree it is `from_sorted`, into a
    non-empty one `insert_batch`, and neither panics. -/
theorem addSorted_no_panic (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (new : List Nat) (hn : Sorted new) (hlt : ∀ e ∈ new, e < HI) :
    (toList h t = [] →
      ∃ r, CowBTree.fromSortedTree c new = some r ∧ Reachable c r.2 r.1 ∧ toList r.2 r.1 = tFromSorted new) ∧
    (toList h t ≠ [] →
      ∃ r, CowBTree.insertBatchTree c h t new = some r ∧ Reachable c r.2 r.1 ∧
        toList r.2 r.1 = tInsertBatch (toList h t) new) :=
  ⟨fun _ => contract_fromSorted_checked c new hn hlt,
   fun _ => contract_insertBatch_checked c D ha hr new (List.Pairwise.imp (fun hab => Nat.le_of_lt hab) hn) hlt⟩

/-- The same for what the writers actually pass: `sortDedup new`. -/
theorem addSorted_sortDedup_no_panic (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) {h : Nat} {t : Node}
    (hr : Reachable c h t) (new : List Nat) (hlt : ∀ e ∈ new, e < HI) :
    (toList h t = [] →
      ∃ r, CowBTree.fromSortedTree c (sortDedup new) = some r ∧ Reachable c r.2 r.1) ∧
    (toList h t ≠ [] →
      ∃ r, CowBTree.insertBatchTree c h t (sortDedup new) = some r ∧ Reachable c r.2 r.1) := by
  have hs := (sortDedup_spec new).1
  have hl : ∀ e ∈ sortDedup new, e < HI := fun e he => hlt e ((sortDedup_spec new).2 e |>.1 he)
  obtain ⟨a, b⟩ := addSorted_no_panic c D ha hr (sortDedup new) hs hl
  exact ⟨fun h0 => let ⟨r, h1, h2, _⟩ := a h0; ⟨r, h1, h2⟩,
         fun h0 => let ⟨r, h1, h2, _⟩ := b h0; ⟨r, h1, h2⟩⟩

end NI
