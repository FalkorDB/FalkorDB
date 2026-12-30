import FalkorCowBTree.InsertBatchWF
import FalkorCowBTree.Assert

/-!
# The public-API `assert!`s of `insert_batch`, `from_sorted` and the doc width (`mod.rs`)

Three preconditions of the write API are enforced by `assert!` in every build and panic when violated:

* `insert_batch` asserts its batch is sorted ascending (`windows(2).all(|w| w[0] <= w[1])`);
* `from_sorted` asserts its input is strictly sorted (`windows(2).all(|w| w[0] < w[1])`);
* `doc_le_bytes` (the AoS leaf writer, used by `insert`, `insert_batch`, `from_sorted`) asserts the doc
  fits the configured `DOC_BYTES`.

`remove_batch`'s sorted-batch assert is modelled as a failure result (`removeBatchTree`: `none` is the
panic); the two other asserts are modelled the same way here: `insertBatchTree` and `fromSortedTree`
return `none` where Rust panics, and equal the unchecked bodies `insertBatch` / `fromSorted` otherwise.
The theorems about `insertBatch` / `fromSorted` (`insertBatch_wf`, `fromSorted_wf`) keep their sortedness
premises: they describe the non-panicking run, and the `…Tree` wrappers below say exactly when that run
happens.

The doc width cannot be a failure result: `doc_le_bytes` runs only when the leaf is laid out as AoS
(`Leaf::from_pairs` picks a compact layout instead when it saves bytes), so whether a doc of `2^(8·D)`
or more panics depends on the byte layout the model abstracts. It is therefore a **premise**:
`DocFits D e` (the doc of entry `e` fits `D` bytes) on every entry an `insert`, `insert_batch` or
`from_sorted` adds, stated by the `…_api` theorems below. The numeric index instantiates `D = 8`,
where `DocFits` is a tautology (`docFits_eight`).
-/

namespace CowBTree

/-! ## The doc width -/

/-- The doc of entry `e` fits `D` bytes: the `assert!` of `doc_le_bytes` (`mod.rs`) holds,
    `doc.to_le_bytes()[DOC_BYTES..]` all zero. -/
def DocFits (D e : Nat) : Prop := docOf e < 2 ^ (8 * D)

instance (D e : Nat) : Decidable (DocFits D e) := inferInstanceAs (Decidable (docOf e < 2 ^ (8 * D)))

/-- `doc_le_bytes` (`mod.rs`): the doc as `DOC_BYTES` little-endian bytes (value-level: the bytes
    decode back to `doc`, proven in `proofs/index_layer`), or `none` where it panics. -/
def docLeBytes (D doc : Nat) : Option Nat := if doc < 2 ^ (8 * D) then some doc else none

theorem docLeBytes_eq_none_iff (D doc : Nat) : docLeBytes D doc = none ↔ 2 ^ (8 * D) ≤ doc := by
  unfold docLeBytes; split <;> simp_all <;> omega

/-- With `DOC_BYTES = 4` a doc of `2^32` panics and `2^32 - 1` does not. -/
theorem docLeBytes_four : docLeBytes 4 4294967296 = none ∧ docLeBytes 4 4294967295 = some 4294967295 := by
  decide

/-- With the default `DOC_BYTES = 8` every `u64` doc fits (the numeric index's width). -/
theorem docFits_eight (e : Nat) : DocFits 8 e := by
  unfold DocFits docOf
  exact Nat.mod_lt _ (by unfold W; decide)

/-- `DocFits` of an entry is `docLeBytes` not panicking on its doc. -/
theorem docFits_iff (D e : Nat) : DocFits D e ↔ docLeBytes D (docOf e) = some (docOf e) := by
  unfold DocFits docLeBytes; split <;> simp_all

/-! ## `insert_batch` -/

/-- `CowBTree::insert_batch` with its `assert!` (`mod.rs`): `none` is the panic on an unsorted batch;
    an empty batch returns before the assert. -/
def insertBatchTree (c : Cfg) (h : Nat) (root : Node) (batch : List E) : Option (Node × Nat) :=
  if batch = [] then some (root, h)
  else if batch.Pairwise (· ≤ ·) then some (insertBatch c h root batch)
  else none

/-- **An unsorted batch panics.** -/
theorem insertBatchTree_unsorted (c : Cfg) (h : Nat) (t : Node) (batch : List E) (hb : ¬ SortedLe batch) :
    insertBatchTree c h t batch = none := by
  unfold insertBatchTree
  by_cases h0 : batch = []
  · subst h0; exact absurd List.Pairwise.nil hb
  · have : ¬ batch.Pairwise (· ≤ ·) := hb
    simp [h0, this]

/-- A sorted batch does not panic: the result is the unchecked `insertBatch`. -/
theorem insertBatchTree_sorted (c : Cfg) (h : Nat) (t : Node) (batch : List E) (hb : SortedLe batch) :
    insertBatchTree c h t batch = some (insertBatch c h t batch) := by
  unfold insertBatchTree
  by_cases h0 : batch = []
  · subst h0; simp [insertBatch]
  · have : batch.Pairwise (· ≤ ·) := hb
    simp [h0, this]

/-- The batch `[(5, 0), (1, 0)]` is unsorted, so `insert_batch` panics on it. -/
theorem insertBatchTree_unsorted_example (c : Cfg) (h : Nat) (t : Node) :
    insertBatchTree c h t [enc 5 0, enc 1 0] = none :=
  insertBatchTree_unsorted c h t _ (by unfold SortedLe enc W; decide)

/-- **`insert_batch` on every configuration the assert admits.** A sorted batch of `(u64, u64)` entries
    whose docs fit `DOC_BYTES` (no panic) leaves a well-formed tree holding exactly the old entries and
    the batch, strictly sorted. The sortedness premise is the `assert!`; `_hd` is the `doc_le_bytes`
    assert (a premise, see the file header). -/
theorem insertBatch_api (c : Cfg) (D : Nat) (_ha : constAssert c.L c.B D = true) (h : Nat) (t : Node)
    (batch : List E) (hw : TreeWF c h t) (hb : SortedLe batch) (hlt : ∀ e ∈ batch, e < HI)
    (_hd : ∀ e ∈ batch, DocFits D e) :
    ∃ t' h', insertBatchTree c h t batch = some (t', h') ∧ TreeWF c h' t' ∧ Sorted (toList h' t') ∧
      ∀ e, e ∈ toList h' t' ↔ e ∈ toList h t ∨ e ∈ batch :=
  ⟨_, _, insertBatchTree_sorted c h t batch hb, insertBatch_wf c h t batch hw hb hlt⟩

/-! ## `from_sorted` -/

/-- `CowBTree::from_sorted` with its `assert!` (`mod.rs`): `none` is the panic on input that is not
    strictly sorted (unsorted, or a duplicate). -/
def fromSortedTree (c : Cfg) (pairs : List E) : Option (Node × Nat) :=
  if pairs.Pairwise (· < ·) then some (fromSorted c pairs) else none

/-- **Input that is not strictly sorted panics** (unsorted or with a duplicate). -/
theorem fromSortedTree_unsorted (c : Cfg) (pairs : List E) (hs : ¬ Sorted pairs) :
    fromSortedTree c pairs = none := by
  have : ¬ pairs.Pairwise (· < ·) := hs
  simp [fromSortedTree, this]

/-- Strictly sorted input does not panic: the result is the unchecked `fromSorted`. -/
theorem fromSortedTree_sorted (c : Cfg) (pairs : List E) (hs : Sorted pairs) :
    fromSortedTree c pairs = some (fromSorted c pairs) := by
  have : pairs.Pairwise (· < ·) := hs
  simp [fromSortedTree, this]

/-- `[(3, 0), (1, 0)]` (unsorted) and `[(1, 0), (1, 0)]` (duplicate) both panic `from_sorted`. -/
theorem fromSortedTree_unsorted_example (c : Cfg) :
    fromSortedTree c [enc 3 0, enc 1 0] = none ∧ fromSortedTree c [enc 1 0, enc 1 0] = none :=
  ⟨fromSortedTree_unsorted c _ (by unfold Sorted enc W; decide),
   fromSortedTree_unsorted c _ (by unfold Sorted enc W; decide)⟩

/-- **`from_sorted`**: strictly sorted `(u64, u64)` input whose docs fit `DOC_BYTES` builds a well-formed
    tree holding exactly its input (no panic). -/
theorem fromSorted_api (c : Cfg) (D : Nat) (pairs : List E) (hs : Sorted pairs) (hlt : ∀ e ∈ pairs, e < HI)
    (_hd : ∀ e ∈ pairs, DocFits D e) :
    ∃ t' h', fromSortedTree c pairs = some (t', h') ∧ TreeWF c h' t' ∧ toList h' t' = pairs :=
  ⟨_, _, fromSortedTree_sorted c pairs hs, fromSorted_wf c pairs hs hlt⟩

/-! ## `insert` (doc width only: it has no sortedness assert) -/

/-- **`insert` on every configuration the assert admits**, for an entry whose doc fits `DOC_BYTES`. -/
theorem insert_api (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) (h : Nat) (t : Node) (x : E)
    (hw : TreeWF c h t) (hx : x < HI) (_hd : DocFits D x) :
    TreeWF c (insert c h t x).2 (insert c h t x).1 ∧
      toList (insert c h t x).2 (insert c h t x).1 = sins x (toList h t) := by
  have _ := ha
  exact insert_spec c h t x hw hx

/-! ## Reachable trees: the asserts are discharged by construction -/

/-- A checked `insert_batch` that does not panic (`some r`) on a reachable tree reaches a reachable tree. -/
theorem Reachable_insertBatchTree {c : Cfg} {h : Nat} {t : Node} (hr : Reachable c h t) (batch : List E)
    (hlt : ∀ e ∈ batch, e < HI) {r : Node × Nat} (he : insertBatchTree c h t batch = some r) :
    Reachable c r.2 r.1 := by
  by_cases hb : SortedLe batch
  · rw [insertBatchTree_sorted c h t batch hb] at he
    cases he
    exact .insertBatch batch hr hb hlt
  · rw [insertBatchTree_unsorted c h t batch hb] at he
    cases he

/-- A checked `from_sorted` that does not panic (`some r`) builds a reachable tree. -/
theorem Reachable_fromSortedTree {c : Cfg} (pairs : List E) (hlt : ∀ e ∈ pairs, e < HI) {r : Node × Nat}
    (he : fromSortedTree c pairs = some r) : Reachable c r.2 r.1 := by
  by_cases hs : Sorted pairs
  · rw [fromSortedTree_sorted c pairs hs] at he
    cases he
    exact .fromSorted pairs hs hlt
  · rw [fromSortedTree_unsorted c pairs hs] at he
    cases he

end CowBTree
