import FalkorCowBTree.Lookup

/-!
# The const assert of `CowBTree::{default,new,from_sorted}` (`mod.rs`)

The const assert demands `BRANCH_MAX >= 4` and gates `DOC_BYTES` with
`is_read_width` (`mod.rs`). `Cfg` keeps the weaker `3 ≤ B` that `pack_branches` needs, so that the
`BRANCH_MAX = 3` configuration can still be stated; `constAssert` is the
assert a configuration must pass to build a tree at all.

* `constAssert_B4`, `asserted_single_child_underfull`: under the assert a branch merged down to one
  child is flagged under-full (`1 < BRANCH_MAX / 2`), the contract `remove` needs.
* `remove_spec_asserted`, `removeRet_spec_asserted`: `remove` keeps `TreeWF` and erases exactly the
  tuple on every configuration the assert admits — the `4 ≤ B` premise of `remove_spec` is discharged.
* `emptyTree`, `emptyTree_wf`, `emptyTree_toList`: `default` / `new` return a well-formed empty tree;
  `isEmpty_iff`: on a well-formed tree `is_empty` is exactly "holds no entry".
* `constAssert_rejects_B3`: the configuration `CowBTree::<2, 3>` is rejected by the assert.
-/

namespace CowBTree

-- RUST graph/src/index/falkordb/data_structures/cow_btree/mod.rs `is_read_width` [PROVEN] Assert.isReadWidth, constAssert (gates DOC_BYTES); bytes PROVEN in proofs/index_layer (isReadWidth_iff, readWidth_admitted)
/-- `is_read_width` (`mod.rs`): `matches!(width, 1 | 2 | 4 | 8)` (bytes proven in `proofs/index_layer`). -/
def isReadWidth (w : Nat) : Bool := w == 1 || w == 2 || w == 4 || w == 8

-- RUST graph/src/index/falkordb/data_structures/cow_btree/mod.rs `<PageTree<P, BRANCH_MAX> as Default>::default` [PROVEN] Assert.constAssert (the const assert, #2897 BRANCH_MAX >= 4, #3285 is_read_width), Cfg.ofAssert, constAssert_default; BRANCH_MAX=3 now rejected; the returned root: emptyTree (.leaf [], height 0), emptyTree_wf (TreeWF for every Cfg), emptyTree_toList
/-- The const assert (`mod.rs`): `LEAF_MAX >= 2 && LEAF_MAX <= 256 && BRANCH_MAX >= 4` and
    `is_read_width(DOC_BYTES)`. -/
def constAssert (L B D : Nat) : Bool := decide (2 ≤ L) && decide (L ≤ 256) && decide (4 ≤ B) && isReadWidth D

theorem constAssert_B4 {L B D : Nat} (h : constAssert L B D = true) : 4 ≤ B := by
  simp only [constAssert, Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1.2

/-- Every configuration the assert admits is a `Cfg`. -/
def Cfg.ofAssert (L B D : Nat) (h : constAssert L B D = true) : Cfg :=
  ⟨L, B, by simp only [constAssert, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨h.1.1.1, h.1.1.2⟩,
    by have := constAssert_B4 h; omega⟩

/-- **Under the assert, a single-child branch is flagged under-full** (`node.rs`), so its
    parent repairs it. -/
theorem asserted_single_child_underfull (c : Cfg) (D : Nat) (h : constAssert c.L c.B D = true) (n : Node) :
    branchUnderfull c [n] = true := by
  have := constAssert_B4 h
  simp only [branchUnderfull, List.length_singleton, decide_eq_true_eq]; omega

/-- **`CowBTree::remove` (`mod.rs`) is correct on every configuration the assert admits.** -/
theorem remove_spec_asserted (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) (h : Nat) (t : Node)
    (x : E) (hw : TreeWF c h t) (hx : x < HI) :
    TreeWF c (remove c h t x).2 (remove c h t x).1 ∧
    toList (remove c h t x).2 (remove c h t x).1 = (toList h t).erase x :=
  remove_spec c (constAssert_B4 ha) h t x hw hx

theorem removeRet_spec_asserted (c : Cfg) (D : Nat) (ha : constAssert c.L c.B D = true) (h : Nat) (t : Node)
    (x : E) (hw : TreeWF c h t) (hx : x < HI) :
    (removeRet c h t x).2 = decide (x ∈ toList h t) ∧
    toList (removeRet c h t x).1.2 (removeRet c h t x).1.1 = (toList h t).erase x :=
  removeRet_spec c (constAssert_B4 ha) h t x hw hx

/-- `BRANCH_MAX = 3` is rejected whatever the other parameters. -/
theorem constAssert_rejects_B3 (L D : Nat) : constAssert L 3 D = false := by
  simp [constAssert]

/-- The default configuration `CowBTree::<256, 256, 8>` passes. -/
theorem constAssert_default : constAssert 256 256 8 = true := rfl

/-! ## The empty tree and `is_empty` -/

-- RUST graph/src/index/falkordb/data_structures/cow_btree/mod.rs `CowBTree::new` [PROVEN] = default: emptyTree, emptyTree_wf, emptyTree_toList (same root); Assert.constAssert, Cfg.ofAssert
/-- `CowBTree::default` / `CowBTree::new` (`mod.rs`): `root: Node::Leaf(Leaf::from_pairs(&[]))`,
    at ghost height 0. -/
def emptyTree : Node × Nat := (.leaf [], 0)

/-- **`default` / `new` return a well-formed empty tree**, for every configuration. -/
theorem emptyTree_wf (c : Cfg) : TreeWF c emptyTree.2 emptyTree.1 :=
  ⟨by decide, sorted_nil, by simp, by simp, fun h => by cases h⟩

theorem emptyTree_toList : toList emptyTree.2 emptyTree.1 = [] := rfl

theorem emptyTree_isEmpty : isEmpty emptyTree.1 = true := rfl

/-- A well-formed non-root node holds at least one entry. -/
theorem WFb_nonroot_toList_ne_nil (c : Cfg) :
    ∀ (h : Nat) (n : Node) (lo hi : Nat), WFb c false h n lo hi → toList h n ≠ []
  | 0, .leaf es, _, _, hw => by simpa [toList] using hw.2.2.2.2 rfl
  | 0, .branch _ _, _, _, hw => by simp [WFb] at hw
  | _ + 1, .leaf _, _, _, hw => by simp [WFb] at hw
  | h + 1, .branch seps cs, lo, _, hw => by
    obtain ⟨_, h2, _, hc⟩ := hw
    cases cs with
    | nil => simp at h2
    | cons n0 rest =>
      obtain ⟨b, hb⟩ := COK_head hc
      have := WFb_nonroot_toList_ne_nil c h n0 lo b hb
      simp only [toList, List.map_cons, List.flatten_cons]
      intro he
      exact this (List.append_eq_nil_iff.1 he).1

/-- **`CowBTree::is_empty` (`mod.rs`) is correct on a well-formed tree**: it reports empty exactly
    when the tree holds no entry (a root branch has `>= 2` non-empty children, so it is never empty). -/
theorem isEmpty_iff (c : Cfg) {h : Nat} {n : Node} (hw : TreeWF c h n) :
    isEmpty n = true ↔ toList h n = [] := by
  cases n with
  | leaf es => simp [isEmpty, toList]
  | branch seps cs =>
    cases h with
    | zero => simp [TreeWF, WFb] at hw
    | succ h =>
      obtain ⟨_, h2, _, hc⟩ := hw
      cases cs with
      | nil => simp at h2
      | cons n0 rest =>
        obtain ⟨b, hb⟩ := COK_head hc
        have := WFb_nonroot_toList_ne_nil c h n0 0 b hb
        simp only [isEmpty, Bool.false_eq_true, false_iff]
        simp only [toList, List.map_cons, List.flatten_cons]
        intro he
        exact this (List.append_eq_nil_iff.1 he).1

end CowBTree
