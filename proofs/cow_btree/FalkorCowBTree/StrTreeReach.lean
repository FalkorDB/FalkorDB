import FalkorCowBTree.StrTreeFan2

/-!
# Every tree the API can build is well-formed (the string tree's reachability closure)

`TInvR t := TInvL t ∧ Fan2 t.h t.root` is the invariant of every tree a sequence of public
`PageTree` calls can produce. `Reach B t` is the inductive set of those trees: `empty`, then any
`from_sorted`, `insert`, `insert_batch`, `remove`, `remove_batch` applied to a reachable tree.

Side conditions of the constructors are exactly what the Rust enforces or what its callers guarantee:

* docs are `u64` in Rust, so `d < W64` holds of every call (a constructor side condition);
* `insert_batch` / `remove_batch` / `from_sorted` `assert!` their input sorted (`SB` / `SS`), and the
  call returned `some` (no panic);
* `Fits t'.h t'.root` (every leaf blob under 4 GiB) is the page writer's `expect`: a tree exists only
  if the writer did not panic. It is NOT derivable (a leaf holds up to `LEAF_MAX` tuples of
  caller-chosen `String` keys), so each constructor records it for its result;
* `remove_batch` runs with the fuel `fuelBound (szN t.h t.root)` (`PageTree.removeBatchR`). The Rust
  `merge_underfull` loops have no fuel; the model's has one. `removeBatch_fan2` shows that this fuel
  is enough (the loop measure is below it, so `mu_done` reaches the loop's exit before the fuel runs
  out, and the result is `Fan2`; with less fuel the claim is false). Independence of the result from the fuel above the bound is proved in `StrTreeFuel.lean`
  (`removeBatch_fuel_stable_of_leaf`) for every loop over branch children, and conditional on one
  hypothesis `LeafLoopStable` for the loop over leaf children (the leaf `combine` is idempotent on its
  own `.two` output); that hypothesis is a stated modelling gap.
-/

namespace StrTree
open StrLeaf

/-- The invariant of every reachable tree. -/
def TInvR (t : PageTree) : Prop := TInvL t ∧ Fan2 t.h t.root

/-- `remove_batch` with the fuel its loops need: `fuelBound (szN t.h t.root) = (size + 1)^3`. -/
def PageTree.removeBatchR (B : Nat) (t : PageTree) (rms : List Tup) : Option PageTree :=
  PageTree.removeBatch B (fuelBound (szN t.h t.root)) t rms

/-! ## Preservation lemmas -/

theorem empty_R : TInvR PageTree.empty := ⟨empty_L, fan2_empty⟩

theorem fromSorted_R (B : Nat) (hB : 4 ≤ B) (pairs : List Tup) (hss : SS pairs)
    (hd : ∀ t ∈ pairs, t.2 < W64) (t : PageTree) (h : PageTree.fromSorted B pairs = some t) :
    TInvR t := by
  obtain ⟨t', h1, h2, _⟩ := fromSorted_L B hB pairs hss hd
  rw [h1] at h
  cases h
  exact ⟨h2, fromSorted_fan2 B hB pairs _ h1⟩

theorem insert_R (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (hd : d < W64)
    (ht : TInvR t) : TInvR (t.insert B k d).2 :=
  ⟨insertL_spec B hB t k d hd ht.1, insert_fan2 B hB t k d ht.1 ht.2⟩

theorem insertBatch_R (B : Nat) (hB : 4 ≤ B) (t : PageTree) (adds : List Tup) (ht : TInvR t)
    (hsb : SB adds) (hd : ∀ x ∈ adds, x.2 < W64) (t' : PageTree)
    (h : PageTree.insertBatch B t adds = some t') : TInvR t' := by
  obtain ⟨t'', h1, h2, _⟩ := insertBatch_spec B hB t adds ht.1 hsb hd
  rw [h1] at h
  cases h
  exact ⟨h2, insertBatch_fan2 B hB t adds ht.1 ht.2 hsb _ h1⟩

theorem remove_R (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (ht : TInvR t) :
    TInvR (t.remove B k d).2 :=
  ⟨(remove_spec B hB t k d ht.1 ht.2).1, (remove_spec B hB t k d ht.1 ht.2).2.1⟩

theorem removeBatch_R (B : Nat) (hB : 4 ≤ B) (t : PageTree) (rms : List Tup) (ht : TInvR t)
    (hsb : SB rms) (t' : PageTree) (h : PageTree.removeBatchR B t rms = some t') : TInvR t' := by
  obtain ⟨t'', h1, h2, h3, _⟩ := removeBatch_fan2 B hB t rms hsb ht.1 ht.2 _ (Nat.le_refl _)
  unfold PageTree.removeBatchR at h
  rw [h1] at h
  cases h
  exact ⟨h2, h3⟩

/-! ## Reachable trees -/

/-- The trees the public API can produce, from the empty tree, for `BRANCH_MAX = B`. Every constructor
    states the call's side conditions (docs below `2^64` since a Rust doc is a `u64`; sorted input
    where the Rust `assert!`s it; the call returned a tree) and `Fits` of the result (the page
    writer's `expect` on the blob length did not panic). -/
inductive Reach (B : Nat) : PageTree → Prop
  | empty : Reach B PageTree.empty
  | fromSorted (pairs : List Tup) (t : PageTree) (hss : SS pairs) (hd : ∀ x ∈ pairs, x.2 < W64)
      (h : PageTree.fromSorted B pairs = some t) (hf : Fits t.h t.root) : Reach B t
  | insert (t : PageTree) (k : Bytes) (d : Nat) (hr : Reach B t) (hd : d < W64)
      (hf : Fits (t.insert B k d).2.h (t.insert B k d).2.root) : Reach B (t.insert B k d).2
  | insertBatch (t t' : PageTree) (adds : List Tup) (hr : Reach B t) (hsb : SB adds)
      (hd : ∀ x ∈ adds, x.2 < W64) (h : PageTree.insertBatch B t adds = some t')
      (hf : Fits t'.h t'.root) : Reach B t'
  | remove (t : PageTree) (k : Bytes) (d : Nat) (hr : Reach B t)
      (hf : Fits (t.remove B k d).2.h (t.remove B k d).2.root) : Reach B (t.remove B k d).2
  | removeBatch (t t' : PageTree) (rms : List Tup) (hr : Reach B t) (hsb : SB rms)
      (h : PageTree.removeBatchR B t rms = some t') (hf : Fits t'.h t'.root) : Reach B t'

/-- **Every reachable tree satisfies the invariant** (`TInvL`, and every branch below the root has
    two or more children). -/
theorem reach_inv {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) : TInvR t := by
  induction h with
  | empty => exact empty_R
  | fromSorted pairs t hss hd h hf => exact fromSorted_R B hB pairs hss hd t h
  | insert t k d _ hd _ ih => exact insert_R B hB t k d hd ih
  | insertBatch t t' adds _ hsb hd h _ ih => exact insertBatch_R B hB t adds ih hsb hd t' h
  | remove t k d _ _ ih => exact remove_R B hB t k d ih
  | removeBatch t t' rms _ hsb h _ ih => exact removeBatch_R B hB t rms ih hsb t' h

theorem reach_fits {B : Nat} {t : PageTree} (h : Reach B t) : Fits t.h t.root := by
  cases h with
  | empty => exact empty_twf.2
  | fromSorted _ _ _ _ _ hf => exact hf
  | insert _ _ _ _ _ hf => exact hf
  | insertBatch _ _ _ _ _ _ _ hf => exact hf
  | remove _ _ _ _ hf => exact hf
  | removeBatch _ _ _ _ _ _ hf => exact hf

/-- **Every reachable tree is `TWF`**: canonical leaf pages, docs below `2^64`, routing separators, and
    every leaf blob under 4 GiB (the last is the page writer's `expect`, carried by `Reach`). -/
theorem reach_twf {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) : TWF t.h t.root :=
  (TWF_iff _ _).2 ⟨(reach_inv hB h).1.1.1, reach_fits h⟩

/-- A reachable tree is also `TInvF` (`TWF`, and no empty leaf unless the root is a leaf). -/
theorem reach_invF {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) : TInvF t :=
  (TInvF_iff _).2 ⟨(reach_inv hB h).1.1, reach_fits h⟩

/-! ## Leaf pages are valid -/

/-- The leaf pages of a height-`h` node, left to right. -/
def leaves : Nat → SNode → List (List Nat)
  | _, .leaf b => [b]
  | 0, .branch _ _ => []
  | h + 1, .branch _ cs => (cs.map (leaves h)).flatten

/-- Every leaf page of a `TWFn` node is a `Valid` page of some tuple list. -/
theorem twfn_leaves_valid : ∀ (h : Nat) (n : SNode), TWFn h n → ∀ b ∈ leaves h n, ∃ ts, Valid b ts
  | 0, .leaf b, hw, x, hx => by
    simp only [leaves, List.mem_singleton] at hx
    subst hx; exact hw.1
  | 0, .branch _ _, hw, _, _ => absurd hw (by simp [TWFn])
  | h + 1, .leaf _, hw, _, _ => absurd hw (by simp [TWFn])
  | h + 1, .branch seps cs, hw, x, hx => by
    simp only [leaves, List.mem_flatten, List.mem_map] at hx
    obtain ⟨_, ⟨c, hc, rfl⟩, hxc⟩ := hx
    exact twfn_leaves_valid h c (twfn_children hw c hc) x hxc

/-- **Every leaf page of a reachable tree is `Valid`.** -/
theorem reach_valid {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) :
    ∀ b ∈ leaves t.h t.root, ∃ ts, Valid b ts :=
  twfn_leaves_valid t.h t.root (reach_inv hB h).1.1.1

end StrTree
