import VersionedMatrix.TensorOps
/-
# `Tensor::resize`, `encode`'s inline values, `EdgeIds::size_hint`, `Iter::new`/`seek`

| here | there (`tensor.rs`, main 1d15bf713) |
| --- | --- |
| `nrowsT`/`ncolsT` | `nrows` (:808) / `ncols` (:813) |
| `resizeT`  | `resize` (:821): clamp to `max` (:832-833), early return (:834), grow (:837-872) |
| `encVal`/`decVal` | value `encode` (:1473) puts in the C forward matrix / C's reading |
| `sizeHint` | `EdgeIds::size_hint` (:1717) |
| `baseStream`/`newTIt`/`seekTIt`/`outT` | `Iter::new` (:1745), `Iter::seek` (:1777), remaining output |

`resize` never shrinks: each
target dimension is clamped to `max(target, current)` (release; debug builds
also `debug_assert!` the caller never asks to shrink), and the grow path
re-emits every layer with unchanged contents. `resizeT_eq` / `resizeT_keeps_st`
prove the model: no pair state and no `me` row changes. So `resizeT_edges` (no entry
is ever dropped) and `resizeT_hasMultiEdge` hold for every tensor, and `resizeT_allInv` /
`resizeT_blkInv` say resize *preserves* `AllInv` / `BlkInv` (the input must already satisfy
them); no node-capacity precondition is needed. `dropFwd` models what a `GrB_Matrix_resize`
that shrinks `m`/`dp`/`dm`/`mt` but not `me` would do to a pair (a historical counterexample shape);
main's own unit test `tensor.rs::resize_never_shrinks` checks the shape.
-/
namespace VMTensorOps
open VMTensor

def inB (r c : Nat) (p : Pair) : Bool := decide (p.1 < r) && decide (p.2 < c)

/-- What `GrB_Matrix_resize` on `m`/`dp`/`dm` and `mt` does to one pair: drop
it from every forward layer and from `mt`; `me` is not touched. -/
def dropFwd (s : PairSt) : PairSt := { s with m := none, dp := none, dm := false, mt := false }

-- RUST graph/src/graph/graphblas/tensor.rs `Tensor::resize` [PROVEN] VMTensorOps.resizeT: resizeT_eq, resizeT_edges, resizeT_allInv, resizeT_blkInv, resizeT_hasMultiEdge, resizeT_dims (#3250 never shrinks, no entry dropped)
/-- `Tensor::resize` on main (:821, release semantics): clamp each dimension
to `max(target, current)` (:832-833), return if nothing grows (:834), else
re-emit every layer at the new dims with unchanged contents (:837-872; the
`grown` precondition always holds, `GBW.resize_clamp_grownOk`). -/
def resizeT (t : TT) (r c : Nat) : TT :=
  let r := max r t.nrows
  let c := max c t.ncols
  if r = t.nrows ∧ c = t.ncols then t
  else { t with nrows := r, ncols := c }

/-- Both branches are "same tensor, dims raised to the max". -/
theorem resizeT_eq (t : TT) (r c : Nat) :
    resizeT t r c = { t with nrows := max r t.nrows, ncols := max c t.ncols } := by
  by_cases h : max r t.nrows = t.nrows ∧ max c t.ncols = t.ncols
  · simp only [resizeT, ite_eq_left h]; rw [h.1, h.2]
  · simp only [resizeT, ite_eq_right h]

/-- Nothing but the dimensions changes: every pair state and every `me` block
is kept. -/
theorem resizeT_keeps_st (t : TT) (r c : Nat) :
    (resizeT t r c).st = t.st ∧ (resizeT t r c).me = t.me ∧ (resizeT t r c).ps = t.ps := by
  rw [resizeT_eq]; exact ⟨rfl, rfl, rfl⟩

/-- Kept as the old name: the grow case (now every case). -/
theorem resizeT_grow (t : TT) (r c : Nat) :
    (resizeT t r c).st = t.st ∧ (resizeT t r c).me = t.me :=
  ⟨(resizeT_keeps_st t r c).1, (resizeT_keeps_st t r c).2.1⟩

/-- **It never shrinks.** -/
theorem resizeT_dims (t : TT) (r c : Nat) :
    (resizeT t r c).nrows = max r t.nrows ∧ (resizeT t r c).ncols = max c t.ncols ∧
    t.nrows ≤ (resizeT t r c).nrows ∧ t.ncols ≤ (resizeT t r c).ncols := by
  rw [resizeT_eq]; exact ⟨rfl, rfl, Nat.le_max_right _ _, Nat.le_max_right _ _⟩

/-- **Resize never drops an entry** (#3246): every pair keeps exactly its edges. -/
theorem resizeT_edges (t : TT) (r c : Nat) (p : Pair) :
    edges ((resizeT t r c).st p) = edges (t.st p) := by
  rw [(resizeT_keeps_st t r c).1]

/-- The pair invariants (incl. promotion-completeness `single_me`) are preserved by every resize: the input must already satisfy `AllInv`, and no
node-capacity precondition is added. -/
theorem resizeT_allInv {t : TT} (hi : AllInv t) (r c : Nat) : AllInv (resizeT t r c) := by
  intro p; rw [(resizeT_keeps_st t r c).1]; exact hi p

theorem resizeT_blkInv {t : TT} (hb : BlkInv t) (r c : Nat) : BlkInv (resizeT t r c) := by
  rw [resizeT_eq]; exact ⟨hb.head, hb.nd, hb.width, hb.wval, hb.present, hb.fits⟩

theorem resizeT_hasMultiEdge (t : TT) (r c : Nat) :
    hasMultiEdge (resizeT t r c) = hasMultiEdge t := by
  rw [resizeT_eq]; rfl

-- RUST graph/src/graph/graphblas/tensor.rs `Tensor::nrows` [PROVEN] VMTensorOps.nrowsT: nrowsT_resizeT (#3250)
/-- `Tensor::nrows` / `ncols` (:808, :813): `m`'s dims. -/
def nrowsT (t : TT) : Nat := t.nrows
-- RUST graph/src/graph/graphblas/tensor.rs `Tensor::ncols` [PROVEN] VMTensorOps.ncolsT: nrowsT_resizeT (#3250)
def ncolsT (t : TT) : Nat := t.ncols

/-- What main's test `resize_never_shrinks` asserts through them. -/
theorem nrowsT_resizeT (t : TT) (r c : Nat) :
    nrowsT (resizeT t r c) = max r (nrowsT t) ∧ ncolsT (resizeT t r c) = max c (ncolsT t) :=
  ⟨(resizeT_dims t r c).1, (resizeT_dims t r c).2.1⟩

/-! ## What a shrink that skips `me` would do (`dropFwd`) -/

theorem effV_dropFwd (s : PairSt) : effV (dropFwd s) = none := rfl

/-! ## `encode`: the inline value written for C -/

def MSB : Nat := 2 ^ 63

-- RUST graph/src/graph/graphblas/tensor.rs `<Tensor as Encode<19>>::encode` [PROVEN] VMTensorOps.encVal: encVal_roundtrip, msb_or (+ count_correct for the total) for the rebuild branch; #3438 fast path (no dp/dm/multi-edge: write the committed m + two empties): TensorSave.fast_base_eq, encPR_eq_encMain (= the pre-#3438 rebuild under AllInv/BlkInv), encode_one_state (no TOCTOU), decode_same (FFI hypothesis MatrixRT)
/-- `f_vals` entry (:1508-1514): the id, or `ids.len() | MSB`. -/
def encVal (s : PairSt) : Option Nat :=
  match effV s with
  | some (.id i) => some i
  | some .multi => some (s.me.length + MSB)
  | none => none

/-- C's reading of that value: MSB set = multi-edge with that many ids. -/
def decVal (v : Nat) : Nat ⊕ Nat := if MSB ≤ v then .inr (v - MSB) else .inl v

/-- The encoding is unambiguous: real ids (`≤ GrB_INDEX_MAX < 2^63`) read back
as single edges, multi pairs as their id count; a pair absent from the forward
matrix writes nothing. -/
theorem encVal_roundtrip (s : PairSt) (h : Inv s) (hid : ∀ i, effV s = some (.id i) → i < MSB) :
    (∀ i, effV s = some (.id i) → (encVal s).map decVal = some (.inl i)) ∧
    (effV s = some .multi → (encVal s).map decVal = some (.inr (edges s).length) ∧ 2 ≤ (edges s).length) ∧
    (effV s = none → encVal s = none) := by
  refine ⟨fun i hi => ?_, fun hm => ?_, fun hn => by simp [encVal, hn]⟩
  · have := hid i hi; simp [encVal, hi, decVal]; omega
  · have h2 := h.multi_me hm
    refine ⟨?_, by simp [edges, hm]; exact h2⟩
    simp [encVal, hm, decVal, edges]

/-- The MSB mask (`1u64 << 63`) and `|` agree with `+` on counts below it. -/
theorem msb_or (n : Nat) (h : n < MSB) : n ||| MSB = n + MSB := by
  unfold MSB at *
  have := Nat.two_pow_add_eq_or_of_lt h 1
  simp at this; rw [Nat.or_comm, ← this]; omega

/-! ## `EdgeIds::size_hint` -/

inductive EdgeIds where
  | inline (o : Option Nat)
  | multi (rest : List Nat)

def remaining : EdgeIds → Nat
  | .inline o => o.toList.length
  | .multi l => l.length

-- RUST graph/src/graph/graphblas/tensor.rs `<EdgeIds as Iterator>::size_hint` [PROVEN] VMTensorOps.sizeHint: sizeHint_sound
/-- `Option::IntoIter` is exact; `versioned_matrix::Iter` has the default `(0, None)`. -/
def sizeHint : EdgeIds → Nat × Option Nat
  | .inline o => (o.toList.length, some o.toList.length)
  | .multi _ => (0, none)

theorem sizeHint_sound (e : EdgeIds) :
    (sizeHint e).1 ≤ remaining e ∧ ∀ u, (sizeHint e).2 = some u → remaining e ≤ u := by
  cases e <;> simp [sizeHint, remaining]

/-! ## `Tensor::Iter::new` / `seek` -/

/-- The base stream: forward (`fwd_iter`) or backward (`mt.iter`, value by `eff_get`). -/
def baseStream (t : TT) (transpose : Bool) (lo hi : Nat) : List (Pair × Option Val) :=
  if transpose then (t.ps.filter (fun p => inRow lo hi p.2 && (t.st p).mt)).map (fun p => (p, effV (t.st p)))
  else (fwdIter t lo hi).map (fun pv => (pv.1, some pv.2))

structure TIt where
  transpose : Bool
  base : List (Pair × Option Val)
  buf : List Nat
  pos : Nat
  src : Nat
  dst : Nat

-- RUST graph/src/graph/graphblas/tensor.rs `Tensor::iter` [PROVEN] VMTensorOps.newTIt: seek_eq_new; GBW Misc.iterExpand_eq_flatMap
-- RUST graph/src/graph/graphblas/tensor.rs `Iter::new` [PROVEN] VMTensorOps.newTIt: seek_eq_new, iterBwd_eff_get_isSome
def newTIt (t : TT) (lo hi : Nat) (tr : Bool) : TIt := ⟨tr, baseStream t tr lo hi, [], 0, 0, 0⟩
-- RUST graph/src/graph/graphblas/tensor.rs `Iter::seek` [PROVEN] VMTensorOps.seekTIt: seek_eq_new (+ VMIterSeek.seek_abs for the base)
/-- `seek`: the base iterator re-seeks (`VMIterSeek.seek_abs`: = a fresh one), buffer dropped. -/
def seekTIt (t : TT) (s : TIt) (lo hi : Nat) : TIt :=
  { s with base := baseStream t s.transpose lo hi, buf := [], pos := 0 }

/-- What the iterator still has to yield, as `(src, dst, id)`. -/
def outT (t : TT) (s : TIt) : List (Nat × Nat × Option Nat) :=
  (s.buf.drop s.pos).map (fun i => (s.src, s.dst, some i)) ++
  s.base.flatMap (fun pv => match pv.2 with
    | some .multi => ((t.st pv.1).me).map (fun i => (pv.1.1, pv.1.2, some i))
    | some (.id i) => [(pv.1.1, pv.1.2, some i)]
    | none => [(pv.1.1, pv.1.2, none)])

theorem seek_eq_new (t : TT) (s : TIt) (lo hi : Nat) :
    outT t (seekTIt t s lo hi) = outT t (newTIt t lo hi s.transpose) := by
  simp [outT, seekTIt, newTIt]

-- RUST graph/src/graph/graphblas/tensor.rs `<Iter as Iterator>::next` [PROVEN] graphblas_wrappers Misc.iterExpand_eq_flatMap / iterExpand_length; iterBwd_eff_get_isSome
/-- Backward iteration never hits the `unreachable!`: every `mt` pair has a
forward value (`iterBwd_eff_get_isSome`). -/
theorem iterBwd_eff_get_isSome {t : TT} (hi : AllInv t) (lo hi' : Nat) :
    ∀ pv ∈ baseStream t true lo hi', pv.2.isSome = true := by
  intro pv h
  simp only [baseStream, ite_eq_left] at h
  obtain ⟨p, hp, hpv⟩ := List.mem_map.1 h
  subst hpv
  have := (List.mem_filter.1 hp).2
  simp only [Bool.and_eq_true] at this
  exact mt_has_forward _ (hi p) this.2

end VMTensorOps
