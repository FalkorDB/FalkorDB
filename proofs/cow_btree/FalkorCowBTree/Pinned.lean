import FalkorCowBTree.Assert
import FalkorCowBTree.StrLeafCursor
import FalkorCowBTree.StrLeafPacker
import FalkorCowBTree.Page
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace CowBTree.Pinned
open CowBTree StrLeaf

/-- The doc-array widths the const assert admits are exactly 1, 2, 4 and 8 bytes. -/
theorem isReadWidth_table (w : Nat) : isReadWidth w = true ↔ w = 1 ∨ w = 2 ∨ w = 4 ∨ w = 8 := by
  simp [isReadWidth, or_assoc]

/-! ### `StrRange::next` is fused -/

/-- A `next` that yields nothing marks the cursor done. -/
theorem next_none_done (c : Cur) (h : c.next.1 = none) : c.next.2.done = true := by
  induction c using Cur.next.induct with
  | case1 c hd => rw [Cur.next]; simp [hd]
  | case2 c hd hl => rw [Cur.next] at h; simp [hd, hl, Cur.readDoc] at h
  | case3 c hd hl c' hg => rw [Cur.next]; simp only [hd, hl, Bool.false_eq_true, ↓reduceIte]; split <;> simp_all
  | case4 c hd hl c' hg hp => rw [Cur.next]; simp only [hd, hl, Bool.false_eq_true, ↓reduceIte]; split <;> simp_all
  | case5 c hd hl c' hg hp ih =>
    have e : c.next = c'.next := by
      rw [Cur.next]; simp only [hd, hl, Bool.false_eq_true, ↓reduceIte]; split <;> simp_all
    rw [e] at h ⊢; exact ih h

/-- **An exhausted range stays exhausted**: after `next` returns nothing it returns nothing again,
and in particular never a doc past the upper bound. -/
theorem next_stays_none (c : Cur) (h : c.next.1 = none) : c.next.2.next.1 = none := by
  have hd := next_none_done c h
  rw [Cur.next]; simp [hd]

/-! ### `balanced_split`, `Packer::fits_whole` -/

/-- If the cut in the middle works, it is the one `balanced_split` takes. -/
theorem balancedSplit_middle (gs : List Group) (hal : ∀ g ∈ gs, alone g ≤ LEAF_BYTES)
    (x : List Group × List Group) (h : trySplit gs (tot gs) (tot gs / 2) = some x) :
    balancedSplit gs = some x := by
  have hany : gs.any (fun g => decide (LEAF_BYTES < alone g)) = false := by
    rw [List.any_eq_false]; intro g hg; simpa using hal g hg
  have hpos : 0 < tot gs := by
    unfold trySplit at h
    split at h
    · omega
    · cases h
  obtain ⟨n, hn⟩ : ∃ n, tot gs = n + 1 := ⟨tot gs - 1, by omega⟩
  simp only [balancedSplit, hany, Bool.false_eq_true, ↓reduceIte]
  rw [hn] at h ⊢
  simp [searchSplit, h]

/-- The size a page has after taking a whole group. -/
theorem size_group (w : PW) (k : Bytes) (n : Nat) (deltas : List Nat) :
    (w.group k n deltas).size = w.size + (w.headCost k + varintLen n + deltas.length) := by
  have hcg : w.closeGroup.openDocs = 0 := by
    unfold PW.closeGroup; split
    · rfl
    · omega
  have hs : w.closeGroup.size = w.size := PW.size_closeGroup w
  have hgr : w.closeGroup.groups = w.groups := PW.closeGroup_groups w
  have hk : w.closeGroup.key = w.key := PW.closeGroup_key w
  rw [← hs]
  simp only [PW.group, PW.openGroup, PW.size, PW.headCost, hcg, hgr, hk, Nat.lt_irrefl, ↓reduceIte,
    List.length_append, List.length_drop, ← varintLen_eq]
  split <;> simp [List.length_append] <;> omega

/-- **`fits_whole` says yes exactly when the page with the whole group is within both limits**
(`LEAF_MAX` tuples, `LEAF_BYTES` bytes, both inclusive). -/
theorem fitsWhole_iff (pk : PK) (k : Bytes) (n : Nat) (deltas : List Nat) :
    pk.fitsWhole k n deltas = true ↔
      (pk.page.group k n deltas).tuples ≤ LEAF_MAX ∧ (pk.page.group k n deltas).size ≤ LEAF_BYTES := by
  have ht : (pk.page.group k n deltas).tuples = pk.page.tuples + n := by
    have : pk.page.closeGroup.tuples = pk.page.tuples := by unfold PW.closeGroup; split <;> rfl
    simp [PW.group, PW.openGroup, this]
  rw [size_group, ht]
  simp [PK.fitsWhole]

/-- **`balanced_split` finds a split whenever some cut works** (and no string alone overruns a page):
the search walks every distance from the middle. -/
theorem balancedSplit_complete (gs : List Group) (hal : ∀ g ∈ gs, alone g ≤ LEAF_BYTES) (at_ : Nat)
    (y : List Group × List Group) (h : trySplit gs (tot gs) at_ = some y) :
    (balancedSplit gs).isSome = true := by
  have hany : gs.any (fun g => decide (LEAF_BYTES < alone g)) = false := by
    rw [List.any_eq_false]; intro g hg; simpa using hal g hg
  have hat : at_ < tot gs := by
    unfold trySplit at h
    split at h
    · omega
    · cases h
  have go : ∀ (rem d half : Nat) (k : Nat), d ≤ k → k < d + rem →
      (k ≤ half ∧ at_ = half - k ∨ at_ = half + k) → (searchSplit gs (tot gs) half rem d).isSome = true := by
    intro rem
    induction rem with
    | zero => intro d half k h1 h2 _; omega
    | succ rem ih =>
      intro d half k h1 h2 hk
      unfold searchSplit
      split
      · rfl
      · next hlo =>
        split
        · rfl
        · next hhi =>
          by_cases e : d = k
          · subst e
            rcases hk with ⟨hle, hk⟩ | hk
            · rw [ite_eq_left hle, ← hk, h] at hlo; cases hlo
            · rw [← hk, h] at hhi; cases hhi
          · exact ih (d + 1) half k (by omega) (by omega) hk
  simp only [balancedSplit, hany, Bool.false_eq_true, ↓reduceIte]
  rcases Nat.le_total at_ (tot gs / 2) with hle | hle
  · exact go _ 0 _ (tot gs / 2 - at_) (Nat.zero_le _) (by omega) (.inl ⟨by omega, by omega⟩)
  · exact go _ 0 _ (at_ - tot gs / 2) (Nat.zero_le _) (by omega) (.inr (by omega))

/-! ### `insert_one`: inserting several right siblings -/

/-- The insert loop splices all the new elements in at position `i`, in order. -/
theorem insEach_splice {α} (xs : List α) : ∀ (l : List α) (i : Nat), i ≤ l.length →
    insEach l i xs = l.take i ++ xs ++ l.drop i := by
  induction xs with
  | nil => intro l i _; simp [insEach]
  | cons x xs ih =>
    intro l i hi
    have e : insAt l i x = (l.take i ++ [x]) ++ l.drop i := by simp [insAt]
    have hlen : (l.take i ++ [x]).length = i + 1 := by simp; omega
    rw [insEach, ih _ _ (by rw [e]; simp; omega), e, List.take_left' hlen, List.drop_left' hlen]
    simp

end CowBTree.Pinned
