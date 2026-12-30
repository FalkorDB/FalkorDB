import FalkorNativeIndex.Disj
import FalkorNativeIndex.RangeKinds
set_option linter.unusedSimpArgs false

/-!
# `TagIndex` (`tag.rs`): the tag kind of a Range column

Two string trees of `(string, doc)` tuples: one tuple per indexed entity for a string value (`tree`), and one
per distinct string element of a list value (`array_tree`), keyed on the string itself (no dictionary, no
interning: equality is one exact point lookup). A tree is modelled as its content, the set of tuples it holds
(`StrTree`), and each tree operation as its content spec, as `Tree.lean` does for the numeric trees:
`insert_batch` adds the tuples, `remove_batch` drops them, a cursor over key ranges yields the docs of the
tuples whose string is in a range. The page format that proves those specs (prefix-compressed `StrLeaf`) is
`proofs/cow_btree`'s.
-/

namespace NI
namespace Tag

/-- A string tree, as the tuples it holds. -/
abbrev StrTree := List (String × Nat)

/-- `PageTree::insert_batch` on a sorted, distinct batch: the tree gains exactly the batch's tuples. -/
def stInsertBatch (t b : StrTree) : StrTree := t ++ b.filter (fun x => !t.contains x)
/-- `PageTree::remove_batch`: the tree loses exactly the batch's tuples. -/
def stRemoveBatch (t b : StrTree) : StrTree := t.filter (fun x => !b.contains x)
/-- `StrRanges::new(tree, ranges)`: one cursor per range, chained; a cursor yields the docs of the tuples whose
    string is in its range. -/
def rangesDocs (t : StrTree) (rs : List (Bnd × Bnd)) : List Nat :=
  rs.flatMap (fun r => (t.filter (fun x => inR r x.1)).map (·.2))

theorem mem_stInsertBatch (t b : StrTree) (x : String × Nat) : x ∈ stInsertBatch t b ↔ x ∈ t ∨ x ∈ b := by
  simp only [stInsertBatch, List.mem_append, List.mem_filter, Bool.not_eq_true', List.contains_iff_mem, Bool.not_eq_true, decide_eq_true_eq]
  by_cases h : x ∈ t <;> simp [h]

theorem mem_stRemoveBatch (t b : StrTree) (x : String × Nat) : x ∈ stRemoveBatch t b ↔ x ∈ t ∧ x ∉ b := by
  simp [stRemoveBatch]

theorem mem_rangesDocs (t : StrTree) (rs : List (Bnd × Bnd)) (d : Nat) :
    d ∈ rangesDocs t rs ↔ ∃ x ∈ t, x.2 = d ∧ U rs x.1 = true := by
  simp only [rangesDocs, List.mem_flatMap, List.mem_map, List.mem_filter, U, List.any_eq_true]
  constructor
  · rintro ⟨r, hr, x, ⟨hx, hi⟩, rfl⟩; exact ⟨x, hx, rfl, r, hr, hi⟩
  · rintro ⟨x, hx, rfl, r, hr, hi⟩; exact ⟨r, hr, x, ⟨hx, hi⟩, rfl⟩

/-- `TagIndex { tree, array_tree }`. -/
structure TI where
  tree : StrTree
  arrayTree : StrTree

namespace TI

-- RUST graph/src/index/falkordb/tag.rs `TagIndex::tree` [PROVEN] TI.treeOf: tree_spec
/-- `TagIndex::tree`: the tree holding keys of `kind`; any other kind is `unreachable!` (`none`). -/
def treeOf (ti : TI) : KeyKind → Option StrTree
  | .tag => some ti.tree
  | .tagArray => some ti.arrayTree
  | _ => none

-- RUST graph/src/index/falkordb/tag.rs `TagIndex::tree_mut` [PROVEN] TI.setTree: tree_spec
/-- `TagIndex::tree_mut`, as a functional update: write `t` to the tree of `kind`. -/
def setTree (ti : TI) : KeyKind → StrTree → Option TI
  | .tag, t => some { ti with tree := t }
  | .tagArray, t => some { ti with arrayTree := t }
  | _, _ => none

/-- **`tree` and `tree_mut` name the same slot, and only the two tag kinds have one.** -/
theorem tree_spec (ti : TI) :
    ti.treeOf .tag = some ti.tree ∧ ti.treeOf .tagArray = some ti.arrayTree ∧
    ti.treeOf .scalar = none ∧ ti.treeOf .array = none ∧ ti.treeOf .geo = none ∧
    ti.setTree .tag ti.tree = some ti ∧ ti.setTree .tagArray ti.arrayTree = some ti ∧
    (∀ t, (ti.setTree .tag t).map (·.treeOf .tag) = some (some t)) ∧
    (∀ t, (ti.setTree .tagArray t).map (·.treeOf .tagArray) = some (some t)) ∧
    (∀ k t, (k = .scalar ∨ k = .array ∨ k = .geo) → ti.setTree k t = none) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, fun _ => rfl, fun _ => rfl, ?_⟩
  · cases ti; rfl
  · cases ti; rfl
  · intro k t h; rcases h with rfl | rfl | rfl <;> rfl

/-- `TagIndex::rows_at`: the docs stored under the string `s` in the tree of `kind`. -/
def rowsAt (ti : TI) (kind : KeyKind) (s : String) : Option (List Nat) :=
  (ti.treeOf kind).map (fun t => rangesDocs t [(Bnd.incl s, Bnd.incl s)])

/-- **`rows_at` answers exactly the docs stored under the string** (an exact point lookup, not a superset). -/
theorem rowsAt_mem (ti : TI) (kind : KeyKind) (t : StrTree) (s : String) (d : Nat)
    (h : ti.treeOf kind = some t) : (∃ r, ti.rowsAt kind s = some r ∧ (d ∈ r ↔ (s, d) ∈ t)) := by
  refine ⟨rangesDocs t [(Bnd.incl s, Bnd.incl s)], by simp [rowsAt, h], ?_⟩
  rw [mem_rangesDocs]
  constructor
  · rintro ⟨x, hx, rfl, hu⟩
    have : x.1 = s := by
      simp only [U, inR, List.any_cons, List.any_nil, Bool.or_false, Bool.and_eq_true, Bnd.loOk, Bnd.hiOk,
        decide_eq_true_eq] at hu
      grind
    obtain ⟨a, b⟩ := x; simp only at this; subst this; exact hx
  · intro hx; refine ⟨(s, d), hx, rfl, ?_⟩
    simp [U, inR, Bnd.loOk, Bnd.hiOk]

-- RUST graph/src/index/falkordb/tag.rs `sorted_keys` [PROVEN] sortedKeys: mem_sortedKeys
/-- `sorted_keys`: `sort_unstable()` then `dedup()`: the batch's distinct tuples (membership is what the tree
    insert and remove read). -/
def sortedKeys (tuples : List (String × Nat)) : List (String × Nat) :=
  (tuples.mergeSort (fun a b => decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)))).eraseDups

theorem mem_sortedKeys (tuples : List (String × Nat)) (x : String × Nat) : x ∈ sortedKeys tuples ↔ x ∈ tuples := by
  simp [sortedKeys, List.mem_eraseDups, List.mem_mergeSort]

/-- `TagIndex::for_each_stored_key` (`strs v` is the string elements of a list value, in order): a string is
    one `Tag` key; a list is one `TagArray` key per string element, not deduplicated; anything else none. -/
def storedKeys (strs : Value → List String) (v : Value) : List (KeyKind × String) :=
  match v with
  | .string s => [(.tag, s)]
  | .list _ => (strs v).map (fun s => (.tagArray, s))
  | _ => []

theorem storedKeys_string (strs : Value → List String) (s : String) : storedKeys strs (.string s) = [(.tag, s)] := rfl
theorem storedKeys_list (strs : Value → List String) (es : List (Option Nat)) :
    storedKeys strs (.list es) = (strs (.list es)).map (fun s => (.tagArray, s)) := rfl
theorem storedKeys_other (strs : Value → List String) (v : Value) (h1 : ∀ s, v ≠ .string s)
    (h2 : ∀ es, v ≠ .list es) : storedKeys strs v = [] := by
  cases v <;> simp_all [storedKeys]

/-- `TagIndex::add_encoded`: per tree, when the batch has tuples, insert them sorted and distinct. -/
def addEncoded (ti : TI) (tags : KeyKind → List (String × Nat)) : TI :=
  let t1 := if (tags .tag).isEmpty then ti.tree else stInsertBatch ti.tree (sortedKeys (tags .tag))
  let t2 := if (tags .tagArray).isEmpty then ti.arrayTree else stInsertBatch ti.arrayTree (sortedKeys (tags .tagArray))
  ⟨t1, t2⟩

/-- `TagIndex::remove_encoded`. -/
def removeEncoded (ti : TI) (tags : KeyKind → List (String × Nat)) : TI :=
  let t1 := if (tags .tag).isEmpty then ti.tree else stRemoveBatch ti.tree (sortedKeys (tags .tag))
  let t2 := if (tags .tagArray).isEmpty then ti.arrayTree else stRemoveBatch ti.arrayTree (sortedKeys (tags .tagArray))
  ⟨t1, t2⟩

/-- **`add_encoded` adds exactly the batch's tuples to each tree.** -/
theorem addEncoded_spec (ti : TI) (tags : KeyKind → List (String × Nat)) (x : String × Nat) :
    (x ∈ (ti.addEncoded tags).tree ↔ x ∈ ti.tree ∨ x ∈ tags .tag) ∧
    (x ∈ (ti.addEncoded tags).arrayTree ↔ x ∈ ti.arrayTree ∨ x ∈ tags .tagArray) := by
  simp only [addEncoded]
  constructor
  · by_cases h : (tags .tag).isEmpty = true
    · simp [h, List.isEmpty_iff.1 h]
    · simp [h, mem_stInsertBatch, mem_sortedKeys]
  · by_cases h : (tags .tagArray).isEmpty = true
    · simp [h, List.isEmpty_iff.1 h]
    · simp [h, mem_stInsertBatch, mem_sortedKeys]

/-- **`remove_encoded` removes exactly the batch's tuples from each tree.** -/
theorem removeEncoded_spec (ti : TI) (tags : KeyKind → List (String × Nat)) (x : String × Nat) :
    (x ∈ (ti.removeEncoded tags).tree ↔ x ∈ ti.tree ∧ x ∉ tags .tag) ∧
    (x ∈ (ti.removeEncoded tags).arrayTree ↔ x ∈ ti.arrayTree ∧ x ∉ tags .tagArray) := by
  simp only [removeEncoded]
  constructor
  · by_cases h : (tags .tag).isEmpty = true
    · simp [h, List.isEmpty_iff.1 h]
    · simp [h, mem_stRemoveBatch, mem_sortedKeys]
  · by_cases h : (tags .tagArray).isEmpty = true
    · simp [h, List.isEmpty_iff.1 h]
    · simp [h, mem_stRemoveBatch, mem_sortedKeys]

/-- `TagIndex::is_empty`: neither tree holds a tuple. -/
def isEmpty (ti : TI) : Bool := ti.tree.isEmpty && ti.arrayTree.isEmpty

theorem isEmpty_iff (ti : TI) : ti.isEmpty = true ↔ ti.tree = [] ∧ ti.arrayTree = [] := by
  simp [isEmpty, List.isEmpty_iff]

/-- `TagIndex::memory_usage`: both trees' heap bytes (`hb` a tree's `heap_bytes`). -/
def memoryUsage (hb : StrTree → Nat) (ti : TI) : Nat := hb ti.tree + hb ti.arrayTree

theorem memoryUsage_two_trees (hb : StrTree → Nat) (ti : TI) : ti.memoryUsage hb = hb ti.tree + hb ti.arrayTree := rfl

/-- `TagIndex::scalars`: one cursor per range the selection names, over the scalar tree. -/
def scalars (ti : TI) (sel : StrSel) : List Nat := rangesDocs ti.tree sel.ranges

/-- **`scalars` yields exactly the docs whose stored string the selection selects** (no more: strings are
    exact, there is no superset; no fewer: every range of the selection is read). -/
theorem scalars_mem (ti : TI) (sel : StrSel) (d : Nat) :
    d ∈ ti.scalars sel ↔ ∃ s, (s, d) ∈ ti.tree ∧ sel.contains s = true := by
  rw [scalars, mem_rangesDocs]
  constructor
  · rintro ⟨x, hx, rfl, hu⟩; rw [ranges_spec] at hu; exact ⟨x.1, hx, hu⟩
  · rintro ⟨s, hs, hc⟩; exact ⟨(s, d), hs, rfl, by rw [ranges_spec]; exact hc⟩

/-- `TagIndex::lists_holding`: a point lookup into the array tree. -/
def listsHolding (ti : TI) (s : String) : List Nat := (ti.rowsAt .tagArray s).getD []

theorem listsHolding_mem (ti : TI) (s : String) (d : Nat) : d ∈ ti.listsHolding s ↔ (s, d) ∈ ti.arrayTree := by
  obtain ⟨r, hr, h⟩ := rowsAt_mem ti .tagArray ti.arrayTree s d rfl
  simp [listsHolding, hr, h]

end TI

end Tag
end NI
