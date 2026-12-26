import VersionedMatrix.DeltaProofs
import VersionedMatrix.DeltaBook
import VersionedMatrix.RowFilter
import VersionedMatrix.Cow
import VersionedMatrix.TensorResize
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace VersionedMatrix.Pinned

/-! ### `Cow::replace` -/
section
open VMCow

/-- Freshly built contents are owned by the writer: the next write lands in the same handle,
without copying them again. -/
theorem replace_is_owned {α : Type} (H : Heap α) (c : Cow) (x : α) :
    derefMut (replace H c x).1 (replace H c x).2 = replace H c x := by
  simp [derefMut, replace]
end

/-! ### `VersionedMatrix::dup`, `set_product` -/
section
open VM

/-- `dup` arms no fold exactly when neither delta was marked for one. -/
theorem dup_arms_iff (v : VM) (a b : Bool) :
    (dup v a b).armed = none ↔ a = false ∧ b = false := by
  cases a <;> cases b <;> simp [dup]

/-- Either decision alone is enough for the next flush to fold that delta. -/
theorem flush_dup (v : VM) (a b : Bool) (h : a = true ∨ b = true) :
    flush (dup v a b) = { fold v a b with armed := none } := by
  cases a <;> cases b <;> simp_all [dup, flush, fold]

/-- A product with no rows or no columns does nothing at all, not even a pending fold. -/
theorem setProduct_nothing (NEW : Bool) (v : VM) (rows cols : List Nat) :
    setProduct NEW v [] cols = v ∧ setProduct NEW v rows [] = v := by
  simp [setProduct]

/-- While tombstones are pending, `set_product` keeps the layer invariants and adds exactly the
product, reviving deleted pairs, whether or not the caller declared them new. -/
theorem setProduct_with_tombstones {v : VM} (h : Inv v) (NEW : Bool) (rows cols : List Nat)
    (hr : rows ≠ []) (hc : cols ≠ []) (hd : (flush v).dm ≠ [])
    (hb : ∀ p ∈ product rows cols, inBounds v.nrows v.ncols p) (q : Nat × Nat) :
    Inv (setProduct NEW v rows cols) ∧
    (eff (setProduct NEW v rows cols) q ↔ q ∈ product rows cols ∨ eff v q) := by
  have hf := flush_inv h
  have hb' : ∀ p ∈ product rows cols, inBounds (flush v).nrows (flush v).ncols p := by
    simpa using hb
  have he : setProduct NEW v rows cols = setEach (flush v) (product rows cols) := by
    simp [setProduct, setAll, hr, hc, hd, flush_flush]
  have hs := setEach_inv_eff _ hf hb'
  rw [he]
  exact ⟨hs.1, by rw [hs.2.2.2 q, flush_eff h]⟩
end

/-! ### Shrinking, copy on write -/
section
open VM

/-- A shrink leaves no entry outside the new dimensions, in any layer. -/
theorem shrink_in_bounds (v : VM) (r c : Nat) (p : Nat × Nat)
    (h : p ∈ (shrink v r c).m ∨ p ∈ (shrink v r c).dp ∨ p ∈ (shrink v r c).dm) :
    p.1 < r ∧ p.2 < c := by
  simp only [shrink, List.mem_filter, decide_eq_true_eq, inBounds] at h
  rcases h with h | h | h <;> exact h.2
end

section
open VMCow

/-- After a mutable borrow the handle is the writer's own. -/
theorem derefMut_owned {α : Type} (H : Heap α) (c : Cow) : (derefMut H c).2.dup = false := by
  cases h : c.dup <;> simp [derefMut, h]
end

/-! ### `Delta<u64>::insert` -/
section
open VMDelta VMMat

/-- Inserting an absent key keeps the delta's entry counter exact. -/
theorem insertV_exact {α : Type} {d : Delta α} (h : Exact d) (hn : KeyNodup d.layer) {i j : Nat}
    (ha : (i, j) ∉ keys d.layer) (v : α) : Exact (insertV d i j v) := by
  simp only [Exact, insertV, layerMut] at *
  rw [nvals_setE_absent hn ha, h]
end

/-! ### `RowFilter` -/
section
open VMRowFilter

/-- The first row recorded in an empty filter sets nothing outside its own word. -/
theorem add_empty_other_word (row other : BitVec 64) (h : (slot other).1 ≠ (slot row).1) :
    ¬ holds (add .empty row) other := by
  simp [add, holds, test, upd, h]

/-- Exactly what `may_hold` answers on a bitmap: yes for a range spanning more than 64 rows,
otherwise yes only if some row of the range has its bit set (so no for a reversed range). -/
theorem mayHold_bits_iff (f : Nat → BitVec 64) (lo hi : Nat) :
    mayHold (.bits f) lo hi = true ↔
      lo + 64 ≤ hi ∨ ∃ r, lo ≤ r ∧ r ≤ hi ∧ test f (BitVec.ofNat 64 r) = true := by
  simp only [mayHold]
  split
  · next h =>
    simp only [Bool.false_eq_true, false_iff]
    rintro (h' | ⟨r, h1, h2, _⟩) <;> omega
  · next h =>
    split
    · next hw => simp only [true_iff]; exact Or.inl (by omega)
    · next hw =>
      rw [List.any_eq_true]
      constructor
      · rintro ⟨r, hr, ht⟩
        rw [List.mem_range'_1] at hr
        exact Or.inr ⟨r, hr.1, by omega, ht⟩
      · rintro (h' | ⟨r, h1, h2, ht⟩)
        · omega
        · exact ⟨r, List.mem_range'_1.2 ⟨h1, by omega⟩, ht⟩
end

/-! ### `Tensor` -/
section
open VMTensor VMTensorOps VMPolicy

/-- A new tensor has nothing pending: every layer is synced, both delta counters are exact and
zero-based, and no fold is latched or armed. -/
theorem newT_clean (r c : Nat) :
    let t := newT r c
    isSyncedT t = true ∧ t.nf = false ∧
    t.dpB.count = dpCount t ∧ t.dmB.count = dmCount t ∧
    t.dpB.tx = t.dpB.count ∧ t.dmB.tx = t.dmB.count ∧
    t.dpB.fold = false ∧ t.dmB.fold = false :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `is_synced` says yes only when every one of the tensor's matrices is. -/
theorem isSyncedT_iff (t : TT) :
    isSyncedT t = true ↔
      t.mSynced = true ∧ t.dpB.synced = true ∧ t.dmB.synced = true ∧ t.mtSynced = true ∧
      ∀ e ∈ t.me, e.synced = true := by
  simp [isSyncedT, and_assoc]

/-- `wait` leaves both forward deltas, the backward matrix and every `me` block synced;
only the committed base is left to `wait_base`. -/
theorem waitT_synced (t : TT) : isSyncedT (waitT t) = t.mSynced := by
  have h : (waitFwd t).dpB.synced = true ∧ (waitFwd t).dmB.synced = true ∧
      (waitFwd t).mSynced = t.mSynced := by
    have hl : ∀ (b : Bk) d, (latchB b d).synced = b.synced := by
      intro b d; unfold latchB; split <;> rfl
    unfold waitFwd
    split
    · next hs => simp only [Bool.and_eq_true] at hs; exact ⟨hs.1, hs.2, rfl⟩
    · exact ⟨hl _ _, hl _ _, rfl⟩
  have hme : (syncAll t.me).all (·.synced) = true := by simp [syncAll]
  simp [isSyncedT, waitT, h.1, h.2.1, h.2.2, hme]

/-- The rebuilt backward matrix has no pending work. -/
theorem rebuildBackward_synced (t : TT) : (rebuildBackward t).mtSynced = true := rfl

/-- `me_degree` counts exactly the pair's `me` row, including zero for a block never created. -/
theorem meDegree_eq_length {t : TT} (h : BlkInv t) (cur : Option Blk) (p : Pair) :
    (meDegree t cur p).1 = (t.st p).me.length := by
  unfold meDegree
  split
  · rfl
  · next hn =>
    cases hm : (t.st p).me with
    | nil => rfl
    | cons a l => exact absurd (h.present p (by simp [hm])) hn

/-- An armed `flush` leaves neither delta latched and empties each one that was. -/
theorem flushT_folds (t : TT) (h : t.nf = true) :
    (flushT t).dpB.fold = false ∧ (flushT t).dmB.fold = false ∧
    ∀ p ∈ t.ps, (t.dpB.fold = true → ((flushT t).st p).dp = none) ∧
                (t.dmB.fold = true → ((flushT t).st p).dm = false) := by
  refine ⟨?_, ?_, fun p hp => ⟨fun ha => ?_, fun hb => ?_⟩⟩
  · simp only [flushT, h, ite_true]; split <;> rfl
  · simp only [flushT, h, ite_true]; split <;> rfl
  · simp only [flushT, h, ite_true, ha, Bool.true_and]
    by_cases hc : 0 < dpCount t
    · rw [decide_eq_true hc]; cases t.dmB.fold && decide (0 < dmCount t) <;> rfl
    · have hn : (t.st p).dp = none := by
        cases hd : (t.st p).dp with
        | none => rfl
        | some v =>
          exact absurd (List.length_pos_of_mem (List.mem_filter.2 ⟨hp, by simp [hd]⟩)) hc
      rw [decide_eq_false hc]
      cases t.dmB.fold && decide (0 < dmCount t) <;> exact hn
  · simp only [flushT, h, ite_true, hb, Bool.true_and]
    by_cases hc : 0 < dmCount t
    · rw [decide_eq_true hc]; cases t.dpB.fold && decide (0 < dpCount t) <;> rfl
    · have hn : (t.st p).dm = false := by
        cases hd : (t.st p).dm with
        | false => rfl
        | true =>
          exact absurd (List.length_pos_of_mem (List.mem_filter.2 ⟨hp, hd⟩)) hc
      rw [decide_eq_false hc]
      cases t.dpB.fold && decide (0 < dpCount t) <;> exact hn

/-- A row scan returns exactly the live pairs whose row is in the range. -/
theorem mem_structuralIter_range (t : TT) (lo hi : Nat) (p : Nat × Nat) :
    p ∈ structuralIter t lo hi ↔
      p ∈ t.ps ∧ (lo ≤ p.1 ∧ p.1 ≤ hi) ∧ (effV (t.st p)).isSome = true := by
  rw [mem_structuralIter]
  simp [inRow]

/-- `fold_latched` leaves no decision latched on either forward delta. -/
theorem foldLatched_clears (t : TT) :
    (foldLatched t).dpB.fold = false ∧ (foldLatched t).dmB.fold = false := by
  unfold foldLatched
  simp only
  split
  · have h := flushT_folds { waitFwd t with nf := true } rfl
    exact ⟨h.1, h.2.1⟩
  · next hn => simpa using hn

/-- A forward delta that has outgrown the base is folded away at commit, whatever the size of
the other one. -/
theorem foldOversized_folds (t : TT) (p : Pair) (hp : p ∈ t.ps) :
    (deltaDominatesBase t.dpB.count (mCount t) = true → ((foldOversized t).st p).dp = none) ∧
    (deltaDominatesBase t.dmB.count (mCount t) = true → ((foldOversized t).st p).dm = false) := by
  constructor <;> intro h <;> unfold foldOversized <;> simp only [h, Bool.true_or, Bool.or_true,
    ite_true]
  · exact ((flushT_folds { t with
      dpB := latchB t.dpB true,
      dmB := latchB t.dmB (deltaDominatesBase t.dmB.count (mCount t)),
      nf := true } rfl).2.2 p hp).1 rfl
  · exact ((flushT_folds { t with
      dpB := latchB t.dpB (deltaDominatesBase t.dpB.count (mCount t)),
      dmB := latchB t.dmB true,
      nf := true } rfl).2.2 p hp).2 rfl
end

end VersionedMatrix.Pinned
