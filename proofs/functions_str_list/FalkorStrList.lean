import FalkorStrList.Misc
import FalkorStrList.Entity
import FalkorCore.Int64
import FalkorCore.Range
import FalkorCore.Nesting
/-
# functions_str_list

String, list, entity and regex scalar functions: `string.rs`, `list.rs`, `entity.rs`, `internal.rs`
(`graph/src/runtime/functions/`), the list-comprehension arm of `eval.rs` and `RangeIter`.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/

namespace FalkorStrList
open FalkorCore

/-! ## Machine integers

Rust `i64` values are modelled as `Int` together with the range predicate
`InI64`. A debug build panics exactly when an arithmetic result leaves that
range; a release build (the `[profile.release]` in `Cargo.toml` sets no
`overflow-checks`) wraps, which is `wrap`. `asUsize` is Rust's `x as usize`
on a 64-bit target. -/

def I32MAX : Int := 2147483647
-- `I64MIN`/`I64MAX`, `InI64` (range) and `wrap` (release wrap) are proofs/core's
-- (`FalkorCore/Int64.lean`).
def asUsize (x : Int) : Nat := (x % 18446744073709551616).toNat
/-- C's `(int32_t)x` truncation, as used by `AR_SUBSCRIPT` / `AR_SLICE`. -/
def trunc32 (x : Int) : Int := (x + 2147483648) % 4294967296 - 2147483648

theorem asUsize_wrap64 (x : Int) (h0 : 0 ≤ x) (h1 : x < 18446744073709551616) :
    asUsize (wrap x) = x.toNat := by
  unfold asUsize wrap; omega

/-! ## `[l][i]` — `ExprIR::GetElement` (`eval.rs`) -/

/-- `eval.rs`: `normalized_index = if i < 0 { len + i } else { i }`,
then `values[normalized_index as usize]` under the guard `0 ≤ n < len`. -/
def getElementIdx (len : Nat) (i : Int) : Int := if i < 0 then (len : Int) + i else i

def getElement (l : List α) (i : Int) : Option α :=
  let n := getElementIdx l.length i
  if 0 ≤ n ∧ n < l.length then l[n.toNat]? else none

/-- `len + i` never overflows: `len ≤ i64::MAX` and `i < 0`. -/
theorem getElement_noOverflow (len : Nat) (i : Int) (hl : (len : Int) ≤ I64MAX)
    (hi : InI64 i) : InI64 (getElementIdx len i) := by
  unfold getElementIdx InI64 I64MAX at *; split <;> omega

/-- The unchecked `values[n as usize]` is in bounds whenever the guard holds, so
indexing is total (no panic for any `i : i64`, including `i64::MIN`). -/
theorem getElement_inBounds (l : List α) (i : Int)
    (h : 0 ≤ getElementIdx l.length i ∧ getElementIdx l.length i < l.length) :
    (getElementIdx l.length i).toNat < l.length := by omega

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/GetElement` [PROVEN] getElement_spec, getElement_noOverflow, getElement_inBounds (arm at eval.rs:886)
/-- Spec: non-negative indices count from the front, negative from the back
(`l[-1]` is the last element); anything outside `[-len, len)` is null. -/
theorem getElement_spec (l : List α) (i : Int) :
    getElement l i =
      if 0 ≤ i then l[i.toNat]?
      else if -(l.length : Int) ≤ i then l[(l.length + i).toNat]? else none := by
  unfold getElement getElementIdx
  by_cases h : i < 0
  · simp only [h, ite_true]
    have : ¬ 0 ≤ i := by omega
    simp only [this, ite_false]
    by_cases h2 : -(l.length : Int) ≤ i
    · simp only [h2, ite_true]; rw [ite_eq_left (by omega)]
    · simp only [h2, ite_false]; rw [ite_eq_right (by omega)]
  · simp only [h, ite_false]
    have : 0 ≤ i := by omega
    simp only [this, ite_true]
    by_cases h2 : i < l.length
    · simp [h2]
    · simp only [h2, and_false, ite_false]
      rw [List.getElem?_eq_none]; omega

/-- C truncates the index to `int32_t` before normalising (`list_funcs.c`,
`AR_SUBSCRIPT`). -/
def cGetElement (l : List α) (i : Int) : Option α := getElement l (trunc32 i)

/-- C and Rust disagree at `2^32`: C reads element 0, Rust returns null
(openCypher: null). Live: `RETURN [1,2,3][4294967296]` → C `1`, Rust `null`. -/
theorem cGetElement_truncates :
    cGetElement [1, 2, 3] 4294967296 = some 1 ∧ getElement [1, 2, 3] 4294967296 = none := by
  decide

/-! ## `[l][a..b]` — `get_elements` (`eval.rs`) -/

/-- `eval.rs`, the two normalisations, line by line. -/
def sliceStart (len : Nat) (s : Int) : Int := if s < 0 then max ((len : Int) + s) 0 else s
def sliceEnd (len : Nat) (e : Int) : Int := if e < 0 then max ((len : Int) + e) 0 else min e len

def getElements (l : List α) (s e : Int) : List α :=
  let s' := sliceStart l.length s
  let e' := sliceEnd l.length e
  if s' > e' then [] else (l.drop s'.toNat).take (e' - s').toNat

/-- Totality of `values[start as usize..end as usize]` (`eval.rs`): when
the `start > end` early return is not taken, `0 ≤ start ≤ end ≤ len`, so the
slice never panics — for every pair of `i64` bounds. -/
theorem getElements_bounds (len : Nat) (s e : Int) (h : ¬ sliceStart len s > sliceEnd len e) :
    0 ≤ sliceStart len s ∧ sliceStart len s ≤ sliceEnd len e ∧ sliceEnd len e ≤ len := by
  unfold sliceStart sliceEnd at *
  split <;> split <;> omega

theorem getElements_noOverflow (len : Nat) (x : Int) (hl : (len : Int) ≤ I64MAX)
    (hx : InI64 x) (hneg : x < 0) : InI64 ((len : Int) + x) := by
  simp only [InI64, I64MAX] at *; omega

/-- The clamp of the openCypher spec: negative bounds count from the end,
then everything is clamped into `[0, len]`. -/
def clampIdx (len : Nat) (x : Int) : Nat :=
  (if x < 0 then max ((len : Int) + x) 0 else min x len).toNat

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/GetElements` [PROVEN] getElements_spec, getElements_bounds (arm at eval.rs:926)
-- RUST graph/src/runtime/eval.rs `get_elements` [PROVEN] getElements_spec, getElements_bounds, getElements_noOverflow
/-- **Spec agreement.** `l[a..b]` is exactly the elements at positions
`clamp a ≤ k < clamp b`. Rust does not clamp `start` from above; the lemma
shows that an over-long start is caught by the `start > end` early return. -/
theorem getElements_spec (l : List α) (s e : Int) :
    getElements l s e =
      (l.drop (clampIdx l.length s)).take (clampIdx l.length e - clampIdx l.length s) := by
  unfold getElements sliceStart sliceEnd clampIdx
  by_cases hs : s < 0 <;> by_cases he : e < 0 <;> simp only [hs, he, ite_true, ite_false]
  all_goals
    split
    · -- early return: the spec side is empty too
      rename_i hgt
      by_cases hd : l.length ≤ (clampIdx l.length s)
      all_goals first
        | (rw [List.drop_eq_nil_of_le (by unfold clampIdx at *; simp only [hs] at *; omega)]; simp)
        | (rw [show ∀ a b : Nat, a ≤ b → a - b = 0 from fun a b h => by omega]; simp; omega)
    · rename_i hle
      congr 2 <;> omega

/-- C slice: both bounds truncated to `int32_t` (`list_funcs.c`, `AR_SLICE`).
Live: `RETURN [1,2,3][-9223372036854775808..9223372036854775807]` → C `[1, 2]`
(the bounds became `0..-1`), Rust `[1, 2, 3]` (spec). -/
def cGetElements (l : List α) (s e : Int) : List α := getElements l (trunc32 s) (trunc32 e)

theorem cGetElements_truncates :
    cGetElements [1, 2, 3] I64MIN I64MAX = [1, 2] ∧
    getElements [1, 2, 3] I64MIN I64MAX = [1, 2, 3] := by decide

/-! ## `list.remove(l, idx, count)` (`list.rs`, `remove_span` `list.rs`)

The span is computed by `remove_span`, which clamps the
end with `saturating_add`: `listRemove` / `removeSpan` below model that code.
-/

def removeNorm (len : Nat) (idx : Int) : Int := if idx < 0 then (len : Int) + idx else idx

/-- Spec (and C): drop `count` elements starting at the normalised index. -/
def listRemoveSpec (l : List α) (idx count : Int) : List α :=
  let len : Int := l.length
  let n := removeNorm l.length idx
  if n < 0 ∨ n ≥ len ∨ count ≤ 0 then l
  else l.take n.toNat ++ l.drop (n + count).toNat

/-- The normalised index is an `i64` for every list shorter than `i64::MAX` and every `i64` index. -/
theorem removeNorm_range (len : Nat) (idx : Int) (hl : (len : Int) ≤ I64MAX) (hi : InI64 idx) :
    InI64 (removeNorm len idx) := by
  unfold removeNorm at *; simp only [InI64, I64MAX] at *; split <;> omega

/-- `i64::saturating_add`. -/
def satAdd64 (a b : Int) : Int :=
  if a + b > I64MAX then I64MAX else if a + b < I64MIN then I64MIN else a + b

-- RUST graph/src/runtime/functions/list.rs `remove_span` [PROVEN] removeSpan: removeSpan_wf, removeSpan_clamps_huge_count, listRemove_eq_spec
/-- `remove_span` (`list.rs`): `None` when nothing is removed, else the
`start..end` span; `end = (normalized.saturating_add(count) as usize).min(len)`.
`normalized ≥ 0` there, so the saturated sum is non-negative and `as usize` is
the identity (`toNat`). -/
def removeSpan (len : Nat) (idx count : Int) : Option (Nat × Nat) :=
  let n := removeNorm len idx
  if n < 0 ∨ n ≥ (len : Int) ∨ count ≤ 0 then none
  else some (n.toNat, min (satAdd64 n count).toNat len)

/-- `list_remove` (`list.rs`) on a list argument: the original list when
`remove_span` is `None`, else `vs[..start] ++ vs[end..]`. The same in debug and
release: no arithmetic in it can overflow (`removeSpan_wf`). -/
def listRemove (l : List α) (idx count : Int) : List α :=
  match removeSpan l.length idx count with
  | none => l
  | some (s, e) => l.take s ++ l.drop e

/-- The unit test `remove_span_clamps_huge_count` (`list.rs`), as a theorem. -/
theorem removeSpan_clamps_huge_count :
    removeSpan 3 1 I64MAX = some (1, 3) ∧ removeSpan 3 (-1) I64MAX = some (2, 3) ∧
    removeSpan 3 0 2 = some (0, 2) ∧ removeSpan 3 3 1 = none ∧
    removeSpan 3 I64MIN 1 = none ∧ removeSpan 3 1 0 = none := by decide

/-- The span is well formed: `start < end ≤ len`, so `vs.len() - (end - start)`
and both slices are in bounds (no panic). -/
theorem removeSpan_wf (len : Nat) (idx count : Int) (s e : Nat)
    (hl : (len : Int) ≤ I64MAX)
    (h : removeSpan len idx count = some (s, e)) : s < e ∧ e ≤ len := by
  unfold removeSpan satAdd64 at h
  generalize removeNorm len idx = n at *
  unfold I64MAX I64MIN at *
  by_cases hg : n < 0 ∨ n ≥ (len : Int) ∨ count ≤ 0
  · rw [ite_eq_left hg] at h; cases h
  · rw [ite_eq_right hg] at h
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    split <;> (try split) <;> omega

/-- **Bug B fixed.** The debug overflow input now returns C's `[1]`. -/
theorem listRemove_huge_count : listRemove [1, 2, 3] 1 I64MAX = [1] := by decide

-- RUST graph/src/runtime/functions/list.rs `register::list_remove` [PROVEN] listRemove_eq_spec, listRemove_huge_count; BUG B, fixed by #2952
/-- `list.remove` equals the spec (and C) for every list shorter than
`i64::MAX` and every `i64` index and count, in debug and release alike. -/
theorem listRemove_eq_spec (l : List α) (idx count : Int)
    (hl : (l.length : Int) ≤ I64MAX) (hi : InI64 idx) (hc : InI64 count) :
    listRemove l idx count = listRemoveSpec l idx count := by
  have hn := removeNorm_range l.length idx hl hi
  unfold listRemove listRemoveSpec removeSpan
  generalize removeNorm l.length idx = n at *
  simp only [InI64, I64MAX] at *
  by_cases hg : n < 0 ∨ n ≥ (l.length : Int) ∨ count ≤ 0
  · simp only [ite_eq_left hg]
  · simp only [ite_eq_right hg]
    have hsat : (satAdd64 n count).toNat = min (n + count).toNat 9223372036854775807 := by
      unfold satAdd64; unfold I64MAX I64MIN
      split <;> (try split) <;> omega
    rw [hsat]
    congr 1
    have hM : (n + count).toNat ≤ 9223372036854775807 ∨ l.length ≤ min (n + count).toNat 9223372036854775807 := by omega
    rcases hM with hM | hM
    · rw [Nat.min_eq_left hM]
      by_cases hle : (n + count).toNat ≤ l.length
      · rw [Nat.min_eq_left hle]
      · rw [Nat.min_eq_right (by omega), List.drop_eq_nil_of_le (Nat.le_refl _),
          List.drop_eq_nil_of_le (by omega)]
    · rw [List.drop_eq_nil_of_le (as := l) (by omega), List.drop_eq_nil_of_le (as := l) (by omega)]

/-! ## `list.insert` / `list.insertListElements` normalisation
(`list.rs`, `list.rs`) -/

def insertNorm (len : Nat) (idx : Int) : Int := if idx < 0 then (len : Int) + idx + 1 else idx

-- RUST graph/src/runtime/functions/list.rs `register::list_insert` [PROVEN] insertNorm_safe, insertNorm_minus_one
-- RUST graph/src/runtime/functions/list.rs `register::list_insert_list_elements` [PROVEN] insertNorm_safe (same normalisation); the elements left without duplicates are distinct_from's, value_order Dedup.distinctFrom_spec
/-- `len + idx + 1` never overflows, and when the range guard passes the
position is a valid split point for `vs[..pos]` / `vs[pos..]`. -/
theorem insertNorm_safe (len : Nat) (idx : Int) (hl : (len : Int) < I64MAX) (hi : InI64 idx) :
    InI64 (insertNorm len idx) ∧
    (¬ (insertNorm len idx < 0 ∨ insertNorm len idx > len) → (insertNorm len idx).toNat ≤ len) := by
  unfold insertNorm at *; simp only [InI64, I64MAX] at *
  constructor
  · split <;> omega
  · intro h; split at * <;> omega

/-- `-1` inserts after the last element (C's `bounds_inclusive`). -/
theorem insertNorm_minus_one (len : Nat) : insertNorm len (-1) = len := by
  unfold insertNorm; simp only [show (-1 : Int) < 0 by decide, ite_true]; omega

/-! ## `head` / `last` / `tail` / `reverse` / `size` on lists (`list.rs`) -/

def head (l : List α) : Option α := if l.isEmpty then none else l[0]?
def last (l : List α) : Option α := l.getLast?
def tail (l : List α) : List α := if l.isEmpty then [] else l.drop 1

-- RUST graph/src/runtime/functions/list.rs `register::head` [PROVEN] head_eq
theorem head_eq (l : List α) : head l = l.head? := by cases l <;> rfl
-- RUST graph/src/runtime/functions/list.rs `register::tail` [PROVEN] tail_eq, tail_length
theorem tail_eq (l : List α) : tail l = l.tail := by cases l <;> rfl
theorem tail_length (l : List α) : (tail l).length = l.length - 1 := by
  rw [tail_eq]; simp
-- RUST graph/src/runtime/functions/list.rs `register::last` [PROVEN] last_eq_head_reverse
theorem last_eq_head_reverse (l : List α) : last l = l.reverse.head? := by
  unfold last; simp [List.head?_reverse]
-- RUST graph/src/runtime/functions/list.rs `register::reverse` [PROVEN] reverse_involutive, reverse_agrees_C
theorem reverse_involutive (l : List α) : l.reverse.reverse = l := List.reverse_reverse l
theorem size_concat (a b : List α) : (a ++ b).length = a.length + b.length := List.length_append

/-! ## Eager `range(start, end, step)` (`math.rs`) -/

/-! `rangeLen` (`math.rs`, the length `|end - start| / |step| + 1`, computed in `i128`, so no
overflow is possible) and `rangeList` (the `step_by` elements `start + k*step`) are the shared
definitions in `proofs/core` (`FalkorCore/Range.lean`). `(start..=end).step_by(step)` yields
`start + k*step` while it stays inside the range and never computes an element outside it, so the
eager list is modelled directly. -/
def rangeElems (start stop step : Int) : List Int := rangeList start step (rangeLen start stop step)

inductive ROut where
  | ok (l : List Int)
  | err (msg : String)
  deriving DecidableEq, Repr

def range (start stop step : Int) : ROut :=
  if step = 0 then .err "ArgumentError: step argument to range() can't be 0"
  else if (start > stop ∧ step > 0) ∨ (start < stop ∧ step < 0) then .ok []
  else if rangeLen start stop step > 4294967295 then .err "Range too large"
  else .ok (rangeElems start stop step)

/-- Every element of `range` lies between `start` and `end`, hence inside
`i64`: the eager `range` cannot overflow for any `i64` arguments (contrast
with the pre-#2899 lazy `RangeIter`, #2894; the current one is `rangeIter_eq_range`). -/
theorem range_elems_between (start stop step : Int) (hs : step ≠ 0)
    (hdir : ¬ ((start > stop ∧ step > 0) ∨ (start < stop ∧ step < 0)))
    (x : Int) (hx : x ∈ rangeElems start stop step) :
    min start stop ≤ x ∧ x ≤ max start stop := by
  unfold rangeElems rangeList at hx
  simp only [List.mem_map, List.mem_range] at hx
  obtain ⟨k, hk, rfl⟩ := hx
  rw [rangeLen_eq_cases] at hk
  have hk' : k ≤ (if stop ≥ start then stop - start else start - stop).natAbs / step.natAbs := by omega
  have hmul : k * step.natAbs ≤ (if stop ≥ start then stop - start else start - stop).natAbs :=
    (Nat.le_div_iff_mul_le (by omega)).mp hk'
  have hmulI : ((k * step.natAbs : Nat) : Int) ≤
      ((if stop ≥ start then stop - start else start - stop).natAbs : Int) := by exact_mod_cast hmul
  push_cast at hmulI
  by_cases hsg : step > 0
  · have hab : (step.natAbs : Int) = step := by omega
    have hup : stop ≥ start := by omega
    simp only [hup, ite_true] at hmulI
    rw [hab] at hmulI
    have : ((stop - start).natAbs : Int) = stop - start := by omega
    rw [this] at hmulI
    have h0 : 0 ≤ (k : Int) * step := Int.mul_nonneg (by omega) (by omega)
    constructor <;> omega
  · have hneg : step < 0 := by omega
    have hab : (step.natAbs : Int) = -step := by omega
    have hdn : start ≥ stop := by omega
    rw [hab] at hmulI
    by_cases heq : stop ≥ start
    · have : start = stop := by omega
      subst this
      have hk0 : k = 0 := by simp at hk'; omega
      subst hk0; simp
    · simp only [heq, ite_false] at hmulI
      have : ((start - stop).natAbs : Int) = start - stop := by omega
      rw [this] at hmulI
      have h0 : 0 ≤ (k : Int) * -step := Int.mul_nonneg (by omega) (by omega)
      rw [Int.mul_neg] at hmulI h0
      constructor <;> omega

theorem range_noOverflow (start stop step : Int) (h1 : InI64 start) (h2 : InI64 stop)
    (l : List Int) (hr : range start stop step = .ok l) : ∀ x ∈ l, InI64 x := by
  intro x hx
  unfold range at hr
  split at hr
  · cases hr
  · split at hr
    · cases hr; simp at hx
    · split at hr
      · cases hr
      · cases hr
        rename_i hs hdir _
        have := range_elems_between start stop step hs hdir x hx
        simp only [InI64] at *; omega

/-- The two C/TCK checks: first and last elements. -/
theorem range_examples :
    range 0 10 3 = .ok [0, 3, 6, 9] ∧ range 10 0 (-3) = .ok [10, 7, 4, 1] ∧
    range 10 0 I64MIN = .ok [10] ∧ range 1 0 1 = .ok [] := ⟨rfl, rfl, rfl, rfl⟩

/-! ## Lazy `RangeIter::next` (`eval.rs`)

The iterator model `rangeIter` (debug build, checked `+=`) and `rangeIter_of_inRange` are in
`proofs/core` (`FalkorCore/Range.lean`), shared with `expr_semantics`. -/

-- RUST graph/src/runtime/eval.rs `<RangeIter as Iterator>::next` [PROVEN] FalkorCore.rangeIter (core/FalkorCore/Range.lean, shared with expr_semantics) and FalkorCore.rangeIter_of_inRange (same file); defined in functions_str_list/FalkorStrList.lean: FalkorStrList.rangeIter_eq_range, FalkorStrList.rangeLazy_eq_range (lazy = eager range for every i64 input, never overflows), FalkorStrList.rangeIter_examples
/-- **#2894 / #2899, fixed**: the iterator `eval_iter_expr` builds yields exactly the list
the eager `range(a, b, step)` returns whenever that list is non-empty (the empty, `step = 0`
and "too large" cases return before the iterator exists; `rangeLazy_eq_range` below covers them
too), and never overflows — including `step = i64::MIN` and ranges ending on
`i64::MAX`/`i64::MIN`. -/
theorem rangeIter_eq_range (start stop step : Int) (h1 : InI64 start) (h2 : InI64 stop)
    (l : List Int) (hr : range start stop step = .ok l) (hne : l ≠ []) :
    rangeIter step (rangeLen start stop step) start = .ok l := by
  unfold range at hr
  split at hr
  · cases hr
  · split at hr
    · cases hr; exact absurd rfl hne
    · split at hr
      · cases hr
      · cases hr
        rename_i hs hdir _
        refine (rangeIter_of_inRange step _ start ?_).1
        intro k hk
        have hx : start + k * step ∈ rangeElems start stop step := by
          unfold rangeElems; exact List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩
        have := range_elems_between start stop step hs hdir _ hx
        simp only [InI64] at *; omega

/-- `eval_iter_expr`'s `range(..)` arm (`eval.rs`) for integer arguments: the early
returns first (`step = 0` is an error, a direction-incompatible range is empty, a length above
`u32::MAX` is "Range too large"), then the `RangeIter` of `rangeLen` elements. A null or
non-integer argument is rejected by `validate_args_type` before this point and is not
modelled. -/
def rangeLazy (start stop step : Int) : ROut :=
  if step = 0 then .err "ArgumentError: step argument to range() can't be 0"
  else if (start > stop ∧ step > 0) ∨ (start < stop ∧ step < 0) then .ok []
  else if rangeLen start stop step > 4294967295 then .err "Range too large"
  else match rangeIter step (rangeLen start stop step) start with
    | .ok l => .ok l
    | .error m => .err m

/-- **Every `i64` input**: `UNWIND range(a, b, step)` is exactly the eager `range(a, b, step)`,
empty ranges, `step = 0` and "Range too large" included, and the iterator never overflows (it
could only turn a `.ok` into the `"attempt to add with overflow"` error). -/
theorem rangeLazy_eq_range (start stop step : Int) (h1 : InI64 start) (h2 : InI64 stop) :
    rangeLazy start stop step = range start stop step := by
  unfold rangeLazy range
  by_cases hs : step = 0
  · simp [hs]
  by_cases hd : (start > stop ∧ step > 0) ∨ (start < stop ∧ step < 0)
  · simp [hs, hd]
  by_cases hl : rangeLen start stop step > 4294967295
  · simp [hs, hd, hl]
  have key : rangeIter step (rangeLen start stop step) start = .ok (rangeElems start stop step) := by
    refine (rangeIter_of_inRange step _ start ?_).1
    intro k hk
    have hx : start + k * step ∈ rangeElems start stop step := by
      unfold rangeElems; exact List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩
    have := range_elems_between start stop step hs hd _ hx
    simp only [InI64] at *; omega
  simp [hs, hd, hl, key]

/-- The examples of `range_iter_stops_at_i64_bounds` (`eval.rs` unit test) and
the former debug panic `UNWIND range(10, 0, i64::MIN)`. -/
theorem rangeIter_examples :
    rangeIter 1 (rangeLen (I64MAX - 1) I64MAX 1) (I64MAX - 1) = .ok [I64MAX - 1, I64MAX] ∧
    rangeIter (-1) (rangeLen (I64MIN + 1) I64MIN (-1)) (I64MIN + 1) = .ok [I64MIN + 1, I64MIN] ∧
    rangeIter I64MIN (rangeLen 10 0 I64MIN) 10 = .ok [10] ∧
    rangeIter I64MAX 2 (-1) = .ok [-1, I64MAX - 1] := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl

/-! ## Quantifiers `all/any/none/single` (`eval_quantifier`, `eval.rs`) -/

/-- The three predicate outcomes the loop at `eval.rs` counts. -/
inductive K where | t | f | n
  deriving DecidableEq, Repr

inductive QType where | all | any | none | single
  deriving DecidableEq, Repr

def cnt (xs : List K) (k : K) : Nat := (xs.filter (· == k)).length

/-- `eval_quantifier`, branch for branch. `.n` result is `Value::Null`. -/
def evalQuantifier : QType → Nat → Nat → Nat → K
  | .all, _, f, n => if f > 0 then .f else if n > 0 then .n else .t
  | .any, t, _, n => if t > 0 then .t else if n > 0 then .n else .f
  | .none, t, _, n => if t > 0 then .f else if n > 0 then .n else .t
  | .single, t, _, n =>
      if t = 1 ∧ n = 0 then .t else if t > 1 then .f else if n > 0 then .n else .f

/-- Kleene three-valued AND / OR / NOT (openCypher's logic). -/
def kand : K → K → K
  | .f, _ => .f | _, .f => .f | .n, _ => .n | _, .n => .n | .t, .t => .t
def kor : K → K → K
  | .t, _ => .t | _, .t => .t | .n, _ => .n | _, .n => .n | .f, .f => .f
def knot : K → K | .t => .f | .f => .t | .n => .n

def quant (q : QType) (xs : List K) : K := evalQuantifier q (cnt xs .t) (cnt xs .f) (cnt xs .n)

theorem cnt_cons (x : K) (xs : List K) (k : K) :
    cnt (x :: xs) k = cnt xs k + (if x = k then 1 else 0) := by
  unfold cnt; cases x <;> cases k <;> simp <;> omega

theorem fold_kand (xs : List K) :
    xs.foldr kand .t = (if cnt xs .f > 0 then .f else if cnt xs .n > 0 then .n else .t) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldr_cons, ih]; simp only [cnt_cons]
    cases x <;> by_cases hf : cnt xs .f > 0 <;> by_cases hn : cnt xs .n > 0 <;> simp [hf, hn, kand] <;> omega

theorem fold_kor (xs : List K) :
    xs.foldr kor .f = (if cnt xs .t > 0 then .t else if cnt xs .n > 0 then .n else .f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldr_cons, ih]; simp only [cnt_cons]
    cases x <;> by_cases hf : cnt xs .t > 0 <;> by_cases hn : cnt xs .n > 0 <;> simp [hf, hn, kor] <;> omega

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/Quantifier` [PROVEN] all_is_kand, any_is_kor, none_is_not_any, single_spec (arm at eval.rs:1230, ExprEval::eval_quantifier :1371; #3437 per-element ListLoop / columnar chunk = the same t/f/n counts)
-- RUST graph/src/runtime/eval.rs `eval_quantifier` [PROVEN] all_is_kand, any_is_kor, none_is_not_any, single_spec
/-- `all(x IN l WHERE p)` is the Kleene conjunction of the predicates. -/
theorem all_is_kand (xs : List K) : quant .all xs = xs.foldr kand .t := by
  rw [fold_kand]; rfl

/-- `any(x IN l WHERE p)` is the Kleene disjunction. -/
theorem any_is_kor (xs : List K) : quant .any xs = xs.foldr kor .f := by
  rw [fold_kor]; rfl

/-- `none(...) = NOT any(...)`. -/
theorem none_is_not_any (xs : List K) : quant .none xs = knot (quant .any xs) := by
  unfold quant evalQuantifier
  by_cases ht : cnt xs .t > 0 <;> by_cases hn : cnt xs .n > 0 <;> simp [ht, hn, knot]

/-- `single`: true iff exactly one true and no unknowns; false as soon as two
trues are seen (whatever the nulls); otherwise unknown if some null. -/
theorem single_spec (xs : List K) :
    quant .single xs =
      if cnt xs .t > 1 then .f
      else if cnt xs .n > 0 then .n
      else if cnt xs .t = 1 then .t else .f := by
  unfold quant evalQuantifier
  by_cases h1 : cnt xs .t > 1
  · simp only [h1, ite_true]; rw [ite_eq_right (by omega)]
  · simp only [h1, ite_false]
    by_cases h2 : cnt xs .n > 0
    · simp only [h2, ite_true]; rw [ite_eq_right (by omega)]
    · simp only [h2, ite_false]
      by_cases h3 : cnt xs .t = 1 <;> simp [h3] <;> omega

/-! ## `x IN list` — `Contains for ThinVec<Value>` (`value.rs`)

Parametric in the element comparison `cmp : α → α → (Ordering × Dis)`; the
comparison itself is `value_order`'s subject. -/

inductive Dis where | none | null | nan | disjoint
  deriving DecidableEq, Repr

/-- `value.rs`, with `is_null` accumulated left to right. -/
def containsLoop (cmp : α → Ordering × Dis) : Bool → List α → K
  | isNull, [] => if isNull then .n else .f
  | isNull, x :: xs =>
    let (res, dis) := cmp x
    let isNull := isNull || dis == .null
    if res == .eq then (if dis == .null then .n else .t) else containsLoop cmp isNull xs

def contains (cmp : α → Ordering × Dis) (xs : List α) : K := containsLoop cmp false xs

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/In` [PROVEN] contains_false_iff, contains_nil; #4198 the arm (eval.rs:983) calls ExprEval::in_list = list_contains: inList_eq_contains, inSet_contains_sound
/-- `IN` is true iff some element compares `Equal` *definitely* with no
earlier element comparing `Equal` under a NULL; false iff nothing compares
`Equal` and no comparison touched NULL. -/
theorem contains_false_iff (cmp : α → Ordering × Dis) (xs : List α) :
    contains cmp xs = .f ↔ ∀ x ∈ xs, (cmp x).1 ≠ .eq ∧ (cmp x).2 ≠ .null := by
  unfold contains
  suffices h : ∀ b, containsLoop cmp b xs = .f ↔ b = false ∧ ∀ x ∈ xs, (cmp x).1 ≠ .eq ∧ (cmp x).2 ≠ .null by
    simp [h]
  induction xs with
  | nil => intro b; cases b <;> simp [containsLoop]
  | cons x xs ih =>
    intro b
    simp only [containsLoop, List.forall_mem_cons]
    rcases hc : cmp x with ⟨r, d⟩
    by_cases hr : r = .eq
    · subst hr; cases d <;> simp
    · have : (r == Ordering.eq) = false := by cases r <;> simp_all
      simp only [this, Bool.false_eq_true, ite_false, ih]
      cases b <;> cases d <;> simp [hr]

/-- The empty list never contains anything, not even null. -/
theorem contains_nil (cmp : α → Ordering × Dis) : contains cmp [] = .f := rfl

/-! ## `x IN list` hashed — `InSet` / `ExprEval::in_list` (`eval.rs`, #4198)

The `In` arm of `eval_compound` calls `in_list`: a row-invariant list (a `Parameter` or
`Constant` node, ≥ `IN_SET_MIN_LEN` items) gets a per-query `InSet`, cached in
`Runtime::in_sets` by the list's address; otherwise, or when the set declines, it is
`list_contains`. The theorems show the hashed answer is the scan's (`contains`) for every
list and probe. -/

/-- The `Value`s `InSet` tells apart: `String`, `Int`, `Null`; `other r` is any other variant
with its `Value::order` rank `r`. -/
inductive IV where | str (s : String) | int (i : Int) | null | other (rank : Nat)

/-- `Value::order` (value.rs). -/
def IV.order : IV → Nat
  | .null => 32768 | .str _ => 2048 | .int _ => 8192 | .other r => r

/-- `compare_value(probe, item)` (value.rs) on these variants: the String/String and Int/Int arms,
the Null arm (type order, `ComparedNull`); `oc` is every remaining arm (Float, Bool, List, …). -/
def ivCmp (oc : IV → IV → Ordering × Dis) (a b : IV) : Ordering × Dis :=
  match a, b with
  | .str x, .str y => (compare x y, .none)
  | .int x, .int y => (compare x y, .none)
  | .null, _ => (compare a.order b.order, .null)
  | _, .null => (compare a.order b.order, .null)
  | _, _ => oc a b

/-- `InSet` (eval.rs); a hash set is modelled by its members. -/
inductive InSet where
  | strs (set : List String) (hasNull : Bool)
  | ints (set : List Int) (hasNull : Bool)

def IV.isNull : IV → Bool | .null => true | _ => false
def IV.strOrNull : IV → Bool | .str _ | .null => true | _ => false
def IV.intOrNull : IV → Bool | .int _ | .null => true | _ => false
def IV.asStr : IV → Option String | .str s => some s | _ => none
def IV.asInt : IV → Option Int | .int i => some i | _ => none

-- RUST graph/src/runtime/eval.rs `InSet::build` [PROVEN] InSet.build (strings+NULL, else ints+NULL, else none): inSet_contains_sound, inList_strs_null_example
/-- `InSet::build`: all strings (plus NULL), else all ints (plus NULL), else none. -/
def InSet.build (l : List IV) : Option InSet :=
  let hasNull := l.any IV.isNull
  if l.all IV.strOrNull then some (.strs (l.filterMap IV.asStr) hasNull)
  else if l.all IV.intOrNull then some (.ints (l.filterMap IV.asInt) hasNull)
  else none

-- RUST graph/src/runtime/eval.rs `InSet::contains` [PROVEN] InSet.contains (hash set as member list; other probe type: none): inSet_contains_sound (= Contains::contains over ivCmp, the String/Int/Null arms of compare_value), inSet_contains_null
/-- `InSet::contains`: `none` (probe of another type) leaves it to the scan. -/
def InSet.contains : InSet → IV → Option K
  | .strs set n, .str s => some (if s ∈ set then .t else if n then .n else .f)
  | .ints set n, .int i => some (if i ∈ set then .t else if n then .n else .f)
  | _, _ => none

-- RUST graph/src/runtime/eval.rs `ExprEval::in_list` [PROVEN] inList/inSetsEntryAfter (in_sets entry keyed by the list's address, or_insert_with build): inList_eq_contains (any guard; entry built from the same list: the Arc list is immutable and alive for the query), inSetsEntryAfter_coherent
/-- `ExprEval::in_list` on `Value::List(l)` (any other list value goes to `list_contains`
unchanged). `eligible` is the guard (`len ≥ IN_SET_MIN_LEN`, `Parameter`/`Constant` node,
`rt()` ok); `entry` is the `in_sets` entry for the list's address before the lookup
(`or_insert_with(|| build(l))`). -/
def inList (oc : IV → IV → Ordering × Dis) (eligible : Bool) (entry : Option (Option InSet))
    (l : List IV) (p : IV) : K :=
  if eligible then
    match ((entry.getD (InSet.build l)).bind (·.contains p)) with
    | some r => r
    | none => contains (ivCmp oc p) l
  else contains (ivCmp oc p) l

/-- The `in_sets` entry after the lookup: `or_insert_with` keeps a present entry. -/
def inSetsEntryAfter (entry : Option (Option InSet)) (l : List IV) : Option InSet :=
  entry.getD (InSet.build l)

theorem containsLoop_strs (oc : IV → IV → Ordering × Dis) (x : String) :
    ∀ (l : List IV) (b : Bool), l.all IV.strOrNull →
      containsLoop (ivCmp oc (.str x)) b l =
        if x ∈ l.filterMap IV.asStr then .t else if b || l.any IV.isNull then .n else .f := by
  intro l
  induction l with
  | nil => intro b _; cases b <;> simp [containsLoop]
  | cons v l ih =>
    intro b hall
    simp only [List.all_cons, Bool.and_eq_true] at hall
    cases v with
    | str y =>
      by_cases hxy : x = y
      · subst hxy; simp [containsLoop, ivCmp, IV.asStr]
      · have hc : compare x y ≠ .eq := fun h => hxy (Std.compare_eq_iff_eq.mp h)
        have hb : (compare x y == Ordering.eq) = false := by simpa using hc
        simp only [containsLoop, ivCmp, hb, Bool.false_eq_true, ite_false]
        rw [ih _ hall.2]
        simp [IV.asStr, IV.isNull, hxy]
    | null =>
      simp only [containsLoop, ivCmp]
      have hb : (compare (IV.str x).order IV.null.order == Ordering.eq) = false := rfl
      simp only [hb, Bool.false_eq_true, ite_false]
      rw [ih _ hall.2]
      simp [IV.asStr, IV.isNull]
    | int _ => simp [IV.strOrNull] at hall
    | other _ => simp [IV.strOrNull] at hall

theorem containsLoop_ints (oc : IV → IV → Ordering × Dis) (x : Int) :
    ∀ (l : List IV) (b : Bool), l.all IV.intOrNull →
      containsLoop (ivCmp oc (.int x)) b l =
        if x ∈ l.filterMap IV.asInt then .t else if b || l.any IV.isNull then .n else .f := by
  intro l
  induction l with
  | nil => intro b _; cases b <;> simp [containsLoop]
  | cons v l ih =>
    intro b hall
    simp only [List.all_cons, Bool.and_eq_true] at hall
    cases v with
    | int y =>
      by_cases hxy : x = y
      · subst hxy; simp [containsLoop, ivCmp, IV.asInt]
      · have hc : compare x y ≠ .eq := fun h => hxy (Std.compare_eq_iff_eq.mp h)
        have hb : (compare x y == Ordering.eq) = false := by simpa using hc
        simp only [containsLoop, ivCmp, hb, Bool.false_eq_true, ite_false]
        rw [ih _ hall.2]
        simp [IV.asInt, IV.isNull, hxy]
    | null =>
      simp only [containsLoop, ivCmp]
      have hb : (compare (IV.int x).order IV.null.order == Ordering.eq) = false := rfl
      simp only [hb, Bool.false_eq_true, ite_false]
      rw [ih _ hall.2]
      simp [IV.asInt, IV.isNull]
    | str _ => simp [IV.intOrNull] at hall
    | other _ => simp [IV.intOrNull] at hall

/-- The hashed answer, when the set gives one, is the linear scan's: `InSet` agrees with
`Contains::contains` for every list and probe. -/
theorem inSet_contains_sound (oc : IV → IV → Ordering × Dis) (l : List IV) (s : InSet) (p : IV)
    (r : K) (hb : InSet.build l = some s) (hc : s.contains p = some r) :
    r = contains (ivCmp oc p) l := by
  unfold InSet.build at hb
  by_cases hs : l.all IV.strOrNull
  · simp only [hs, ite_true, Option.some.injEq] at hb
    subst hb
    cases p with
    | str x =>
      simp only [InSet.contains, Option.some.injEq] at hc
      subst hc
      unfold contains; rw [containsLoop_strs oc x l false hs]; simp
    | _ => simp [InSet.contains] at hc
  · by_cases hi : l.all IV.intOrNull
    · simp only [hs, hi, ite_true, Bool.false_eq_true, ite_false, Option.some.injEq] at hb
      subst hb
      cases p with
      | int x =>
        simp only [InSet.contains, Option.some.injEq] at hc
        subst hc
        unfold contains; rw [containsLoop_ints oc x l false hi]; simp
      | _ => simp [InSet.contains] at hc
    · simp [hs, hi] at hb

/-- `in_list` is `list_contains`: whatever the guard, as long as the cached entry for the list's
address was built from that list (the list is immutable and kept alive by the parameter map or
the plan for the whole query, so no other list has its address while the entry exists). -/
theorem inList_eq_contains (oc : IV → IV → Ordering × Dis) (eligible : Bool)
    (entry : Option (Option InSet)) (l : List IV) (p : IV)
    (hcoh : ∀ e, entry = some e → e = InSet.build l) :
    inList oc eligible entry l p = contains (ivCmp oc p) l := by
  unfold inList
  have hg : entry.getD (InSet.build l) = InSet.build l := by
    cases entry with
    | none => rfl
    | some e => simpa using hcoh e rfl
  cases eligible with
  | false => rfl
  | true =>
    simp only [ite_true, hg]
    cases hb : InSet.build l with
    | none => rfl
    | some s =>
      cases hc : s.contains p with
      | none => simp [hc]
      | some r => simpa [hc] using inSet_contains_sound oc l s p r hb hc

/-- The lookup keeps the cache coherent: the entry after it is the list's own `build`. -/
theorem inSetsEntryAfter_coherent (entry : Option (Option InSet)) (l : List IV)
    (hcoh : ∀ e, entry = some e → e = InSet.build l) :
    inSetsEntryAfter entry l = InSet.build l := by
  cases entry with
  | none => rfl
  | some e => simpa [inSetsEntryAfter] using hcoh e rfl

/-- A probe of another type than the set (here `NULL`, or an `Int` against strings) is never
answered by the set. -/
theorem inSet_contains_null (s : InSet) : s.contains .null = none := by
  cases s <;> rfl

/-- A string list with a NULL and no match is `null`, as the scan says. -/
theorem inList_strs_null_example (oc : IV → IV → Ordering × Dis) :
    inList oc true none [.str "a", .null, .str "b"] (.str "c") = .n ∧
    inList oc true none [.str "a", .null, .str "b"] (.str "b") = .t ∧
    inList oc true none [.int 1, .int 2] (.int 3) = .f := by
  refine ⟨rfl, rfl, rfl⟩

/-! ## Comprehension / reduce / quantifier sources

`[x IN src ...]` (`eval.rs`) streams a list literal or
`range(..)` through `eval_iter_expr` (`eval.rs`) and evaluates any other source with
`eval_node`: `List` iterates, `Null` gives `null`, anything else is a type error (an
earlier version sent every source through `eval_iter_expr`, whose fallback arm is UNWIND's). Quantifiers (`eval.rs`) and `reduce` already returned
`Null` for a null source and raised for a scalar, as does C. -/

inductive Src where | null | scalar (i : Int) | list (l : List Int)
  deriving DecidableEq, Repr

/-- The syntactic shape of a comprehension source after #2954: a list literal or a
`range(..)` call with integer arguments (both yield a list: the only cases modelled; a null or
non-integer `range` argument fails `validate_args_type` inside `eval_iter_expr` with a type
error, which is not modelled here), or any other expression, given by the value `eval_node`
returns. -/
inductive CSrc where | literal (l : List Int) | range (l : List Int) | other (v : Src)
  deriving DecidableEq, Repr

/-- The value a source expression denotes. -/
def CSrc.val : CSrc → Src
  | .literal l | .range l => .list l
  | .other v => v

inductive COut where | null | list (l : List Int) | err
  deriving DecidableEq, Repr

/-- `ListComprehension` on main (no WHERE, identity projection): literal / `range`
stream, any other source is matched on its evaluated value. -/
def comprehensionRust : CSrc → COut
  | .literal l | .range l => .list l
  | .other .null => .null
  | .other (.scalar _) => .err
  | .other (.list l) => .list l

/-- C / openCypher, and Rust's own `reduce`/quantifier arms. -/
def comprehensionSpec : Src → COut
  | .null => .null
  | .scalar _ => .err
  | .list l => .list l

/-- Main agrees with C / openCypher on every source. -/
theorem comprehension_eq_spec (s : CSrc) : comprehensionRust s = comprehensionSpec s.val := by
  cases s with
  | literal l => rfl
  | range l => rfl
  | other v => cases v <;> rfl

/-- `[x IN null | x]` is `null`. -/
theorem comprehension_null : comprehensionRust (.other .null) = .null := rfl

/-- `[x IN 5 | x]` is a type error. -/
theorem comprehension_scalar_err (i : Int) : comprehensionRust (.other (.scalar i)) = .err := rfl

/-! ### The per-element loop of `ListComprehension` (`eval.rs`): WHERE and projection

For each element `row.insert(var, value)`, the predicate `eval_node(child(1))?` must be
`true` (keep), `false` or `null` (skip); any other value is a type error
(an earlier version skipped every non-`true` result by `_ => continue`). A kept
element is projected by `eval_node(child(2))?`, and the first `Err` ends the loop. -/

/-- What a WHERE predicate evaluates to: a boolean outcome, or any other value (`Value::name`). -/
inductive PV where | t | f | n | other (name : String)
  deriving DecidableEq, Repr

/-- The `match` on the predicate result (`eval.rs`): `Ok(true)` = keep. -/
def whereKeep : PV → Except String Bool
  | .t => .ok true
  | .f | .n => .ok false
  | .other nm => .error s!"Type mismatch: expected Boolean but was {nm}"

/-- The `for value in result` loop, one element at a time, errors propagating with `?`.
`pred`/`proj` are the element's `eval_node(child(1))` / `eval_node(child(2))`. -/
def comprehensionLoop {α β : Type} (pred : α → Except String PV) (proj : α → Except String β) :
    List α → Except String (List β)
  | [] => .ok []
  | x :: xs =>
    match pred x with
    | .error e => .error e
    | .ok p =>
      match whereKeep p with
      | .error e => .error e
      | .ok false => comprehensionLoop pred proj xs
      | .ok true =>
        match proj x with
        | .error e => .error e
        | .ok y =>
          match comprehensionLoop pred proj xs with
          | .error e => .error e
          | .ok rest => .ok (y :: rest)

section loop
variable {α β : Type} (pred : α → Except String PV) (proj : α → Except String β)

theorem comprehensionLoop_nil : comprehensionLoop pred proj [] = .ok [] := rfl

/-- A `false` or `null` predicate skips the element. -/
theorem comprehensionLoop_skip (x : α) (xs : List α) (h : pred x = .ok .f ∨ pred x = .ok .n) :
    comprehensionLoop pred proj (x :: xs) = comprehensionLoop pred proj xs := by
  rcases h with h | h <;> simp [comprehensionLoop, h, whereKeep]

/-- **Fixed by #3270.** A predicate that is neither boolean nor null is a type error. -/
theorem comprehensionLoop_nonbool (x : α) (xs : List α) (nm : String)
    (h : pred x = .ok (.other nm)) :
    comprehensionLoop pred proj (x :: xs) =
      .error s!"Type mismatch: expected Boolean but was {nm}" := by
  simp [comprehensionLoop, h, whereKeep]

/-- A predicate error ends the loop with that error. -/
theorem comprehensionLoop_pred_error (x : α) (xs : List α) (e : String)
    (h : pred x = .error e) : comprehensionLoop pred proj (x :: xs) = .error e := by
  simp [comprehensionLoop, h]

/-- A `true` predicate keeps the element: project it, then the rest. -/
theorem comprehensionLoop_keep (x : α) (xs : List α) (h : pred x = .ok .t) :
    comprehensionLoop pred proj (x :: xs) =
      (proj x).bind fun y => (comprehensionLoop pred proj xs).map (y :: ·) := by
  simp only [comprehensionLoop, h, whereKeep]
  cases proj x <;> cases comprehensionLoop pred proj xs <;> rfl

/-- No WHERE (`child(1)` is the constant `true`) and an identity projection: the list itself. -/
theorem comprehensionLoop_true_id (l : List α) :
    comprehensionLoop (fun _ => (.ok .t : Except String PV)) (fun x => (.ok x : Except String α)) l
      = .ok l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [comprehensionLoop, whereKeep, ih]

end loop

/-- `[x IN [1] WHERE 5 | x]` raises (#3270). -/
theorem comprehension_nonbool_raises :
    comprehensionLoop (fun _ => (.ok (.other "Integer") : Except String PV))
      (fun x => (.ok x : Except String Int)) [1] =
      .error "Type mismatch: expected Boolean but was Integer" := by
  simp only [comprehensionLoop, whereKeep]
  rfl

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/ListComprehension` [PROVEN] comprehensionFull (source dispatch comprehensionRust/CSrc, #2954; per-element WHERE and projection comprehensionLoop, eval_node results as Except parameters): comprehension_eq_spec, comprehension_null, comprehension_scalar_err, comprehensionFull_noWhere, comprehensionLoop_skip/keep/nonbool/pred_error/true_id; #3270 (3643a301c) non-boolean WHERE is an error (comprehension_nonbool_raises); Entity.comprehensionSourceCheck_err (arm at eval.rs:1236, ExprEval::eval_list_comprehension :1433); #3437 size(<comprehension>) counted (eval_node :593, eval_compound :1103): countLoop_eq_length, comprehensionCount_eq_size_of_fits; #4471 check_nesting(&acc) on the collecting path only (checkThen chk; comprehensionCount_eq_size_fails: COUNTEREXAMPLE to #3437's CountEqSize)
/-- #4471: `check_nesting(&acc)?` on the built list, then `Value::List(acc)`. `chk` is
`check_nesting` over the element type (`FalkorCore.Nest.fits` on engine values). -/
def checkThen {β : Type} (chk : List β → Except String Unit) (l : List β) :
    Except String (Option (List β)) :=
  (chk l).map (fun _ => some l)

/-- The whole `ListComprehension` arm: the source dispatch of `comprehensionRust`
(`none` = the arm pushes `Value::Null`) then the element loop, then (#4471) the nesting
check on the built list. -/
def comprehensionFull {β : Type} (chk : List β → Except String Unit)
    (pred : Int → Except String PV) (proj : Int → Except String β) :
    CSrc → Except String (Option (List β))
  | .literal l | .range l => (comprehensionLoop pred proj l).bind (checkThen chk)
  | .other .null => .ok none
  | .other (.scalar _) => .error "Type mismatch: expected List or Null but was Integer"
  | .other (.list l) => (comprehensionLoop pred proj l).bind (checkThen chk)

/-- With no WHERE and an identity projection the full arm is `comprehensionRust` (integer
elements always pass `check_nesting`: `FalkorCore.Nest.fits_scalar`). -/
theorem comprehensionFull_noWhere (s : CSrc) :
    comprehensionFull (fun _ => .ok ()) (fun _ => (.ok .t : Except String PV))
      (fun x => (.ok x : Except String Int)) s =
    match comprehensionRust s with
    | .list l => .ok (some l)
    | .null => .ok none
    | .err => .error "Type mismatch: expected List or Null but was Integer" := by
  cases s with
  | literal l => simp [comprehensionFull, comprehensionLoop_true_id, comprehensionRust, Except.map,
      checkThen, Except.bind]
  | range l => simp [comprehensionFull, comprehensionLoop_true_id, comprehensionRust, Except.map,
      checkThen, Except.bind]
  | other v =>
    cases v <;> simp [comprehensionFull, comprehensionLoop_true_id, comprehensionRust, Except.map,
      checkThen, Except.bind]

/-! ### `size(<list comprehension>)` (#3437): counted, never built

`eval_node` / `eval_compound` answer `size([x IN l WHERE p | e])` with
`eval_list_comprehension(.., count = true)`: the `LoopSink::Tally` arm of `list_loop_element`
checks each predicate result as the list does, still evaluates the projection of a kept
element (for its errors) and adds one; a null source is `Null`. -/

/-- The `LoopSink::Tally` per-element loop. -/
def countLoop {α β : Type} (pred : α → Except String PV) (proj : α → Except String β) :
    List α → Except String Nat
  | [] => .ok 0
  | x :: xs =>
    match pred x with
    | .error e => .error e
    | .ok p =>
      match whereKeep p with
      | .error e => .error e
      | .ok false => countLoop pred proj xs
      | .ok true =>
        match proj x with
        | .error e => .error e
        | .ok _ => (countLoop pred proj xs).map (· + 1)

/-- Counting gives the length of the list the comprehension builds, and the same error. -/
theorem countLoop_eq_length {α β : Type} (pred : α → Except String PV) (proj : α → Except String β)
    (l : List α) : countLoop pred proj l = (comprehensionLoop pred proj l).map List.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [countLoop, comprehensionLoop]
    cases pred x with
    | error e => rfl
    | ok p =>
      simp only
      cases whereKeep p with
      | error e => rfl
      | ok b =>
        cases b with
        | false => exact ih
        | true =>
          simp only
          cases proj x with
          | error e => rfl
          | ok y =>
            simp only [ih]
            cases comprehensionLoop pred proj xs <;> rfl

/-- `eval_list_comprehension(.., count = true)`: the source dispatch of `comprehensionFull`
(`none` = `Value::Null`), then the counting loop. -/
def comprehensionCount {β : Type} (pred : Int → Except String PV) (proj : Int → Except String β) :
    CSrc → Except String (Option Nat)
  | .literal l | .range l => (countLoop pred proj l).map some
  | .other .null => .ok none
  | .other (.scalar _) => .error "Type mismatch: expected List or Null but was Integer"
  | .other (.list l) => (countLoop pred proj l).map some

/-- #3437's property: the counting arm is `size` of the built list — same count, same
`null`, same error — on every source, predicate and projection; `chk` is the nesting check
the built list goes through (#4471), here the engine's, `FalkorCore.Nest.fits`. Kept as
stated; `comprehensionCount_eq_size_fails` refutes it on #4471's model. -/
def CountEqSize (F : Type) : Prop :=
  ∀ (pred : Int → Except String PV) (proj : Int → Except String (FalkorCore.V F)) (s : CSrc),
    comprehensionCount pred proj s =
      (comprehensionFull FalkorCore.Nest.fits pred proj s).map (Option.map List.length)

/-- **Counterexample (#4471).** `check_nesting(&acc)` runs only on the collecting path, so
`size([x IN [1] | v])` counts 1 while `[x IN [1] | v]` itself is refused, for `v` a list
`MAX_VALUE_NESTING` (4096) deep. Cypher: `RETURN size([x IN [1] | reduce(acc = [], i IN
range(1, 4095) | [acc])])` returns 1; the comprehension it counts fails with
"Value nesting exceeds the maximum depth of 4096". -/
theorem comprehensionCount_eq_size_fails (F : Type) : ¬ CountEqSize F := by
  intro h
  obtain ⟨v, hf⟩ : ∃ v : FalkorCore.V F, FalkorCore.Nest.fits [v] ≠ .ok () :=
    ⟨FalkorCore.Nest.nest .null 4096, by rw [Ne, FalkorCore.Nest.fits_nest]; decide⟩
  have := h (fun _ => .ok .t) (fun _ => .ok v) (.literal [1])
  revert this hf
  simp only [comprehensionCount, comprehensionFull, countLoop, comprehensionLoop, whereKeep,
    checkThen, Except.map, Except.bind]
  cases FalkorCore.Nest.fits [v] <;> simp

/-- What still holds: whenever the built list passes the nesting check (or the loop
fails first), counting is `size` of it — same count, same `null`, same error. -/
theorem comprehensionCount_eq_size_of_fits {β : Type} (chk : List β → Except String Unit)
    (pred : Int → Except String PV) (proj : Int → Except String β) (s : CSrc)
    (hc : ∀ l, chk l = .ok ()) :
    comprehensionCount pred proj s =
      (comprehensionFull chk pred proj s).map (Option.map List.length) := by
  cases s with
  | literal l | range l =>
    simp only [comprehensionCount, comprehensionFull, countLoop_eq_length]
    cases comprehensionLoop pred proj l <;> simp [Except.map, Except.bind, checkThen, hc]
  | other v =>
    cases v with
    | null | scalar _ => rfl
    | list l =>
      simp only [comprehensionCount, comprehensionFull, countLoop_eq_length]
      cases comprehensionLoop pred proj l <;> simp [Except.map, Except.bind, checkThen, hc]

/-! ### `ListLoop::new` (#3437): the dropped body parts

`ListLoop::new` (eval.rs) keeps the predicate unless it is `Constant(Bool(true))` and the
projection unless it is the loop variable itself; `list_loop_element` reads a dropped predicate
as `true` and a dropped projection as the element. `N` is the body node, `evP`/`evE` its
per-element `eval_node`. -/

/-- `ListLoop::new`: `isTrue` = `Constant(Bool(true))`, `isVar` = `Variable(v)` with
`v.id == var.id`. -/
def listLoopNew {N : Type} (isTrue isVar : N → Bool) (p q : Option N) : Option N × Option N :=
  (p.filter (fun n => !isTrue n), q.filter (fun n => !isVar n))

/-- `list_loop_element`'s `match predicate { Some(p) => check_predicate_result(eval_node(p)), None => 0 }` (slot 0 = `true`). -/
def predOf {N α : Type} (evP : N → α → Except String PV) : Option N → α → Except String PV
  | none, _ => .ok .t
  | some n, x => evP n x

/-- `list_loop_element`'s `match projection { Some(p) => eval_node(p), None => value }`. -/
def projOf {N α : Type} (evE : N → α → Except String α) : Option N → α → Except String α
  | none, x => .ok x
  | some n, x => evE n x

/-- **Dropping changes nothing**: when `Constant(true)` evaluates to `true` and the loop
variable to the element, the loop over `ListLoop::new`'s body is the loop over the original
predicate and projection. -/
theorem listLoopNew_eq {N α : Type} (isTrue isVar : N → Bool) (evP : N → α → Except String PV)
    (evE : N → α → Except String α) (hT : ∀ n x, isTrue n = true → evP n x = .ok .t)
    (hV : ∀ n x, isVar n = true → evE n x = .ok x) (p q : N) (l : List α) :
    comprehensionLoop (predOf evP (listLoopNew isTrue isVar (some p) (some q)).1)
        (projOf evE (listLoopNew isTrue isVar (some p) (some q)).2) l =
      comprehensionLoop (evP p) (evE q) l := by
  have h1 : predOf evP (listLoopNew isTrue isVar (some p) (some q)).1 = evP p := by
    funext x
    cases h : isTrue p <;> simp [listLoopNew, predOf, Option.filter, h, hT p x]
  have h2 : projOf evE (listLoopNew isTrue isVar (some p) (some q)).2 = evE q := by
    funext x
    cases h : isVar q <;> simp [listLoopNew, projOf, Option.filter, h, hV q x]
  rw [h1, h2]

/-- The same for the `size()` count (`LoopSink::Tally`). -/
theorem listLoopNew_count {N α : Type} (isTrue isVar : N → Bool) (evP : N → α → Except String PV)
    (evE : N → α → Except String α) (hT : ∀ n x, isTrue n = true → evP n x = .ok .t)
    (hV : ∀ n x, isVar n = true → evE n x = .ok x) (p q : N) (l : List α) :
    countLoop (predOf evP (listLoopNew isTrue isVar (some p) (some q)).1)
        (projOf evE (listLoopNew isTrue isVar (some p) (some q)).2) l =
      countLoop (evP p) (evE q) l := by
  rw [countLoop_eq_length, countLoop_eq_length, listLoopNew_eq isTrue isVar evP evE hT hV]

/-! ### `eval_iter_expr` (`eval.rs`): the three source shapes

`range(..)` (arguments already `eval_node`d and `validate_args_type`d: an error from either is
the `Except`), a list literal (each child `eval_node`d in order, `?` on the first error) and any
other expression (the UNWIND fallback). `none` is `Ok(None)` ("the row produces no rows"). -/

inductive IVal where | null | list (l : List Int) | scalar (a : Int)
  deriving DecidableEq, Repr

inductive IterSrc where
  | range (start stop step : Except String Int)
  | lit (elems : List (Except String Int))
  | other (v : Except String IVal)

def evalIterExpr : IterSrc → Except String (Option (List Int))
  | .range start stop step =>
    match start, stop, step with
    | .error e, _, _ => .error e
    | _, .error e, _ => .error e
    | _, _, .error e => .error e
    | .ok a, .ok b, .ok c =>
      match rangeLazy a b c with
      | .err m => .error m
      | .ok [] => .ok none
      | .ok l => .ok (some l)
  | .lit elems => (elems.mapM id).map some
  | .other v =>
    match v with
    | .error e => .error e
    | .ok (.list l) => .ok (some l)
    | .ok .null => .ok none
    | .ok (.scalar a) => .ok (some [a])

/-- A list literal with all elements fine yields them, in order (an empty literal is `Some([])`). -/
theorem evalIterExpr_lit (l : List Int) :
    evalIterExpr (.lit (l.map Except.ok)) = .ok (some l) := by
  have : (l.map (Except.ok : Int → Except String Int)).mapM id = .ok l := by
    induction l with
    | nil => rfl
    | cons x xs ih =>
      simp [List.mapM_cons, List.map, ih, Bind.bind, Except.bind]
      rfl
  simp [evalIterExpr, this, Except.map]

/-- The first failing literal element is the error. -/
theorem evalIterExpr_lit_error (e : String) :
    evalIterExpr (.lit [.error e]) = .error e := rfl

/-- The UNWIND fallback: a list iterates, null gives no rows, a scalar one row. -/
theorem evalIterExpr_other (l : List Int) (a : Int) :
    evalIterExpr (.other (.ok (.list l))) = .ok (some l) ∧
    evalIterExpr (.other (.ok .null)) = .ok none ∧
    evalIterExpr (.other (.ok (.scalar a))) = .ok (some [a]) := ⟨rfl, rfl, rfl⟩

/-- Argument errors propagate left to right. -/
theorem evalIterExpr_range_arg_error (e : String) (b c : Except String Int) :
    evalIterExpr (.range (.error e) b c) = .error e := rfl

/-- `range(a, b, step)` over `i64` arguments: the streamed rows are the eager `range` list
(`rangeLazy_eq_range`); an empty `range` is `None`, "no rows". -/
theorem evalIterExpr_range (a b c : Int) (h1 : InI64 a) (h2 : InI64 b) :
    evalIterExpr (.range (.ok a) (.ok b) (.ok c)) =
      match range a b c with
      | .err m => .error m
      | .ok [] => .ok none
      | .ok l => .ok (some l) := by
  simp only [evalIterExpr]
  rw [rangeLazy_eq_range a b c h1 h2]

/-- `reduce(acc = init, x IN l | body)` (`eval.rs`) is `foldl`. -/
def reduceList (body : β → α → β) (init : β) (l : List α) : β := l.foldl body init
-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compound/Reduce` [PROVEN] reduce_nil, reduce_append (arm at eval.rs:1239)
theorem reduce_nil (body : β → α → β) (init : β) : reduceList body init [] = init := rfl
theorem reduce_append (body : β → α → β) (init : β) (a b : List α) :
    reduceList body init (a ++ b) = reduceList body (reduceList body init a) b := List.foldl_append

/-! ## Strings

A Rust `String` is valid UTF-8, so it is modelled by its code points
(`Str := List Char`, what `.chars()` yields). Byte-level quantities — `s.len()`
in Rust, `strlen` in C — are `blen`, the sum of `Char.utf8Size`. The
bytes themselves are `String.utf8EncodeChar`. -/

abbrev Str := List Char

def blen (s : Str) : Nat := (s.map Char.utf8Size).sum

theorem blen_cons (c : Char) (s : Str) : blen (c :: s) = c.utf8Size + blen s := by
  simp [blen]

theorem length_le_blen (s : Str) : s.length ≤ blen s := by
  induction s with
  | nil => simp [blen]
  | cons c s ih => rw [blen_cons]; have := Char.utf8Size_pos c; simp; omega

/-- Dropping `k ≤ length` code points removes at least `k` bytes. -/
theorem blen_drop_le (s : Str) (k : Nat) : blen (s.drop k) + k ≤ blen s + (k - s.length) := by
  induction s generalizing k with
  | nil => simp [blen]
  | cons c s ih =>
    cases k with
    | zero => simp
    | succ k =>
      simp only [List.drop_succ_cons, blen_cons, List.length_cons]
      have := ih k; have := Char.utf8Size_pos c; omega

theorem length_drop_le_bytes (s : Str) (k : Nat) (hk : k < blen s) :
    (s.drop k).length ≤ blen s - k := by
  have h1 := length_le_blen (s.drop k)
  have h2 := blen_drop_le s k
  by_cases hkl : k ≤ s.length
  · omega
  · rw [List.drop_eq_nil_of_le (by omega)]; simp

inductive SOut where
  | ok (s : Str)
  | err (msg : String)
  deriving DecidableEq, Repr

/-! ### `substring` (`string.rs`) -/

/-- `string.rs`. Note the guard compares the *code point* index against
the *byte* length `s.len()`. -/
def substring2 (s : Str) (start : Int) : SOut :=
  if start < 0 then .err "start must be a non-negative integer"
  else if start ≥ blen s then .ok []
  else .ok (s.drop start.toNat)

/-- `string.rs`. -/
def substring3 (s : Str) (start length : Int) : SOut :=
  if start < 0 then .err "start must be a non-negative integer"
  else if start.toNat ≥ blen s then .ok []
  else if length < 0 then .err "length must be a non-negative integer"
  else .ok ((s.drop start.toNat).take length.toNat)

/-- C `AR_SUBSCRIPT`'s sibling `AR_SUBSTRING` (`string_funcs.c`): byte-length
guard, `length = MIN(length, suffix_len)` with `suffix_len` in *bytes*, then
code-point walks. -/
def cSubstring3 (s : Str) (start length : Int) : SOut :=
  if start < 0 then .err "start must be a non-negative integer"
  else if start ≥ blen s then .ok []
  else if length < 0 then .err "length must be a non-negative integer"
  else .ok ((s.drop start.toNat).take (min length.toNat (blen s - start.toNat)))

-- RUST graph/src/runtime/functions/string.rs `register::substring` [PROVEN] substring2_spec, substring3_spec, substring3_agrees_C
/-- **Spec** (openCypher, 0-based code points): the byte-length guard is
harmless — past the last code point `drop` is already empty. -/
theorem substring2_spec (s : Str) (start : Int) :
    substring2 s start =
      if start < 0 then .err "start must be a non-negative integer" else .ok (s.drop start.toNat) := by
  unfold substring2
  split
  · rfl
  · split
    · rw [List.drop_eq_nil_of_le]; have := length_le_blen s; omega
    · rfl

/-- Rust and C agree on every input: `take (min len suffix_bytes)` is
`take len` because a suffix has no more code points than bytes. -/
theorem substring3_agrees_C (s : Str) (start length : Int) :
    substring3 s start length = cSubstring3 s start length := by
  unfold substring3 cSubstring3
  split
  · rfl
  · rename_i h0
    have e : (start.toNat ≥ blen s) ↔ (start ≥ (blen s : Int)) := by omega
    by_cases hb : start ≥ (blen s : Int)
    · rw [ite_eq_left (e.mpr hb), ite_eq_left hb]
    · rw [ite_eq_right (fun h => hb (e.mp h)), ite_eq_right hb]
      split
      · rfl
      · congr 1
        have hk : start.toNat < blen s := by omega
        have := length_drop_le_bytes s start.toNat hk
        by_cases hm : length.toNat ≤ blen s - start.toNat
        · rw [Nat.min_eq_left hm]
        · rw [Nat.min_eq_right (by omega), List.take_of_length_le (by omega),
            List.take_of_length_le (by omega)]

theorem substring3_spec (s : Str) (start length : Int) (h0 : 0 ≤ start) (hl : 0 ≤ length) :
    substring3 s start length = .ok ((s.drop start.toNat).take length.toNat) := by
  unfold substring3
  rw [ite_eq_right (by omega)]
  split
  · rw [List.drop_eq_nil_of_le]; · simp
    have := length_le_blen s; omega
  · rw [ite_eq_right (by omega)]

/-- Shared divergence (Rust = C): a negative length is *not* rejected when the
start is already past the end — `substring('abc', 10, -1)` is `''`. -/
theorem substring3_negative_length_past_end :
    substring3 ['a', 'b', 'c'] 10 (-1) = .ok [] ∧
    substring3 ['a', 'b', 'c'] 0 (-1) = .err "length must be a non-negative integer" := by decide

/-- UTF-8: `substring('héllo', 1, 3)` is `'éll'` (code points, not bytes). -/
theorem substring_multibyte :
    substring3 "héllo".toList 1 3 = .ok "éll".toList ∧ substring2 "héllo".toList 5 = .ok [] := by
  decide

/-! ### `left` / `right` (`string.rs`) -/

def left (s : Str) (n : Int) : SOut :=
  if n < 0 then .err "length must be a non-negative integer" else .ok (s.take n.toNat)

/-- `string.rs`: `chars().count().saturating_sub(n as usize)`. -/
def right (s : Str) (n : Int) : SOut :=
  if n < 0 then .err "length must be a non-negative integer"
  else .ok (s.drop (s.length - n.toNat))

/-- C `AR_LEFT`: `strlen(s) <= newlen` (bytes) returns the whole string. -/
def cLeft (s : Str) (n : Int) : SOut :=
  if n < 0 then .err "length must be a non-negative integer"
  else if (blen s : Int) ≤ n then .ok s else .ok (s.take n.toNat)

/-- C `AR_RIGHT`: `start = str_length(s) - newlen` in `int64_t`. -/
def cRight (s : Str) (n : Int) : SOut :=
  if n < 0 then .err "length must be a non-negative integer"
  else if (s.length : Int) - n ≤ 0 then .ok s else .ok (s.drop ((s.length : Int) - n).toNat)

-- RUST graph/src/runtime/functions/string.rs `register::string_left` [PROVEN] left_agrees_C, left_right_spec
theorem left_agrees_C (s : Str) (n : Int) : left s n = cLeft s n := by
  unfold left cLeft
  split
  · rfl
  · split
    · rw [List.take_of_length_le]; have := length_le_blen s; omega
    · rfl

-- RUST graph/src/runtime/functions/string.rs `register::string_right` [PROVEN] right_agrees_C, left_right_spec
theorem right_agrees_C (s : Str) (n : Int) : right s n = cRight s n := by
  unfold right cRight
  split
  · rfl
  · split
    · rw [show s.length - n.toNat = 0 by omega]; rfl
    · congr 2; omega

theorem left_right_spec (s : Str) (n : Nat) :
    left s n = .ok (s.take n) ∧ right s n = .ok (s.drop (s.length - n)) ∧
    (s.drop (s.length - n)).length = min n s.length ∧
    s.take (s.length - n) ++ s.drop (s.length - n) = s := by
  refine ⟨?_, ?_, ?_, List.take_append_drop _ _⟩
  · unfold left; simp
  · unfold right; simp
  · simp; omega

/-! ### `size` / `reverse` (`list.rs`, `list.rs`) -/

/-- `size(s)` counts code points, like C's `str_length`. -/
def size (s : Str) : Nat := s.length

theorem str_size_concat (a b : Str) : size (a ++ b) = size a + size b := List.length_append
theorem size_reverse (s : Str) : size s.reverse = size s := List.length_reverse
-- RUST graph/src/runtime/functions/list.rs `register::size` [PROVEN] size_le_bytes, str_size_concat, size_reverse
theorem size_le_bytes (s : Str) : size s ≤ blen s := length_le_blen s

/-- C `AR_REVERSE` walks code points forward and writes each one's bytes
immediately to the left of what it already wrote. -/
def cReverseBytes (enc : Char → List UInt8) : Str → List UInt8 → List UInt8
  | [], acc => acc
  | c :: t, acc => cReverseBytes enc t (enc c ++ acc)

theorem cReverseBytes_eq (enc : Char → List UInt8) (s : Str) (acc : List UInt8) :
    cReverseBytes enc s acc = s.reverse.flatMap enc ++ acc := by
  induction s generalizing acc with
  | nil => rfl
  | cons c t ih => simp [cReverseBytes, ih, List.flatMap_append]

/-- **Rust and C reverse agree byte for byte**: C's output is the UTF-8
encoding of `s.chars().rev()`. -/
theorem reverse_agrees_C (s : Str) :
    cReverseBytes String.utf8EncodeChar s [] = s.reverse.flatMap String.utf8EncodeChar := by
  rw [cReverseBytes_eq]; simp

/-- Both reverse *code points*, not grapheme clusters: a combining accent
moves to the other letter (`reverse('éa')` = `'áe'`, live on both). -/
theorem reverse_moves_combining_mark :
    ['e', '́', 'a'].reverse = ['a', '́', 'e'] := by decide

/-! ### `trim` / `ltrim` / `rtrim` (`string.rs`) -/

def isSp (c : Char) : Bool := c == ' '
/-- `trim_start_matches(' ')` and C `AR_LTRIM`. Only U+0020 is trimmed. -/
def ltrim (s : Str) : Str := s.dropWhile isSp
/-- `trim_end_matches(' ')` and C `AR_RTRIM`. -/
def rtrim (s : Str) : Str := (s.reverse.dropWhile isSp).reverse
/-- Rust `trim_matches(' ')` strips the end first… -/
def trimRust (s : Str) : Str := ltrim (rtrim s)
/-- …C `AR_TRIM` is `AR_RTRIM(AR_LTRIM(s))`. -/
def trimC (s : Str) : Str := rtrim (ltrim s)

-- RUST graph/src/runtime/functions/string.rs `register::string_rtrim` [PROVEN] rtrim_cons, trim_agrees_C
theorem rtrim_cons (c : Char) (t : Str) :
    rtrim (c :: t) = if isSp c ∧ rtrim t = [] then [] else c :: rtrim t := by
  unfold rtrim
  rw [List.reverse_cons, List.dropWhile_append]
  by_cases he : (List.dropWhile isSp t.reverse).isEmpty
  · have he' : List.dropWhile isSp t.reverse = [] := List.isEmpty_iff.mp he
    rw [ite_eq_left he, he']
    by_cases hc : isSp c
    · simp [List.dropWhile, hc]
    · simp [List.dropWhile, hc]
  · have he' : List.dropWhile isSp t.reverse ≠ [] := fun h => he (List.isEmpty_iff.mpr h)
    rw [ite_eq_right he]
    simp [he']

-- RUST graph/src/runtime/functions/string.rs `register::string_trim` [PROVEN] trim_agrees_C
theorem trim_agrees_C (s : Str) : trimRust s = trimC s := by
  unfold trimRust trimC
  induction s with
  | nil => rfl
  | cons c t ih =>
    rw [rtrim_cons]
    by_cases hc : isSp c
    · have hl : ltrim (c :: t) = ltrim t := by simp [ltrim, List.dropWhile, hc]
      rw [hl, ← ih]
      by_cases hr : rtrim t = []
      · simp [hc, hr, ltrim]
      · simp [hc, hr, ltrim]
    · have hl : ltrim (c :: t) = c :: t := by simp [ltrim, List.dropWhile, hc]
      rw [hl, rtrim_cons]
      simp [hc, ltrim]

theorem ltrim_head (s : Str) : ∀ c, (ltrim s).head? = some c → c ≠ ' ' := by
  intro c h
  unfold ltrim at h
  have := List.head_dropWhile_not (p := isSp) (l := s)
  induction s with
  | nil => simp at h
  | cons x xs ih =>
    by_cases hx : isSp x
    · simp [List.dropWhile, hx] at h; exact ih h (by
        intro w; exact List.head_dropWhile_not (p := isSp) (l := xs) w)
    · simp [List.dropWhile, hx] at h; subst h; simpa [isSp] using hx

-- RUST graph/src/runtime/functions/string.rs `register::string_ltrim` [PROVEN] ltrim_idem, ltrim_head
theorem ltrim_idem (s : Str) : ltrim (ltrim s) = ltrim s := by
  unfold ltrim
  induction s with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : isSp x
    · simp only [List.dropWhile, hx]; exact ih
    · simp [List.dropWhile, hx]

/-- Only spaces: tabs and newlines survive (both engines). -/
theorem trim_only_spaces : trimRust ['\t', ' ', 'a', '\n'] = ['\t', ' ', 'a', '\n'] := by decide

/-! ### `split(s, delim)` (`string.rs`)

Rust delegates to std `str::split`, whose contract is: the pieces between
non-overlapping matches found left to right. `splitAux` is that contract
written as a character-at-a-time scanner (`cur` holds the piece so far,
reversed). C `AR_SPLIT` (`string_funcs.c`) is a different algorithm — find
the first match, emit the prefix, jump past the delimiter — and it is
`cSplit`. Its final `if(rest_len > 0 || delimiter_found)` push always fires for
a non-empty input: the loop is left either by `break` (not found, so
`rest_len ≥ dlen > 0`), by the loop condition after a successful iteration
(`delimiter_found`), or never entered (`rest_len = str_len > 0`); `cSplit`
therefore always emits the rest. C matches bytes and Rust code points; for a
valid UTF-8 delimiter the two coincide because UTF-8 is self-synchronising —
that step is assumed, not proven (see gaps). -/

theorem isPrefixOf_length {d s : Str} (h : d.isPrefixOf s = true) : d.length ≤ s.length :=
  (List.isPrefixOf_iff_prefix.mp h).length_le

def splitAux (d : Str) (hd : d ≠ []) (s cur : Str) : List Str :=
  if h : d.isPrefixOf s then cur.reverse :: splitAux d hd (s.drop d.length) []
  else match s with
    | [] => [cur.reverse]
    | c :: t => splitAux d hd t (c :: cur)
termination_by s.length
decreasing_by
  · have := isPrefixOf_length h
    have : d.length ≠ 0 := fun h0 => hd (List.length_eq_zero_iff.mp h0)
    simp only [List.length_drop]; omega
  · simp

/-- First position where `d` occurs (`strncmp(start + len, d, dlen) == 0`). -/
def findFirst (d : Str) : Str → Option Nat
  | [] => if d.isPrefixOf [] then some 0 else none
  | c :: t => if d.isPrefixOf (c :: t) then some 0 else (findFirst d t).map (· + 1)

theorem findFirst_le (d s : Str) (i : Nat) (h : findFirst d s = some i) : i + d.length ≤ s.length := by
  induction s generalizing i with
  | nil =>
    simp only [findFirst] at h; split at h
    · rename_i hp; cases h; have := isPrefixOf_length hp; simpa using this
    · cases h
  | cons c t ih =>
    simp only [findFirst] at h; split at h
    · rename_i hp; cases h; have := isPrefixOf_length hp; simpa using this
    · cases hf : findFirst d t with
      | none => simp [hf] at h
      | some j => simp [hf] at h; subst h; have := ih j hf; simp; omega

def cSplit (d : Str) (hd : d ≠ []) (s : Str) : List Str :=
  match hf : findFirst d s with
  | none => [s]
  | some i => s.take i :: cSplit d hd (s.drop (i + d.length))
termination_by s.length
decreasing_by
  have := findFirst_le d s i hf
  have : d.length ≠ 0 := fun h0 => hd (List.length_eq_zero_iff.mp h0)
  simp only [List.length_drop]; omega

/-- One unfolding of the scanner, stated against `findFirst`. -/
theorem splitAux_step (d : Str) (hd : d ≠ []) (s cur : Str) :
    splitAux d hd s cur =
      match findFirst d s with
      | none => [cur.reverse ++ s]
      | some i => (cur.reverse ++ s.take i) :: splitAux d hd (s.drop (i + d.length)) [] := by
  induction s generalizing cur with
  | nil =>
    rw [splitAux]
    simp only [findFirst]
    split <;> rename_i h <;> simp
  | cons c t ih =>
    rw [splitAux]
    simp only [findFirst]
    by_cases h : d.isPrefixOf (c :: t) = true
    · simp [h]
    · simp only [h, dite_false, ite_false, Bool.false_eq_true]
      rw [ih]
      cases findFirst d t with
      | none => simp
      | some j =>
        simp only [Option.map_some, List.reverse_cons, List.append_assoc, List.singleton_append,
          List.take_succ_cons, List.cons.injEq]
        rw [show j + 1 + d.length = (j + d.length) + 1 by omega, List.drop_succ_cons]
        try simp

/-- **Rust's `split` and C's `AR_SPLIT` agree** for every non-empty delimiter. -/
theorem splitAux_eq_cSplit (d : Str) (hd : d ≠ []) (s : Str) :
    splitAux d hd s [] = cSplit d hd s := by
  rw [splitAux_step, cSplit]
  split
  · split <;> simp_all
  · rename_i i hf
    split
    · simp_all
    · rename_i j hj
      have hij : i = j := by simp_all
      subst hij
      simp only [List.reverse_nil, List.nil_append]
      rw [splitAux_eq_cSplit d hd (s.drop (i + d.length))]
termination_by s.length
decreasing_by
  have := findFirst_le d s _ (by assumption)
  have : d.length ≠ 0 := fun h0 => hd (List.length_eq_zero_iff.mp h0)
  simp only [List.length_drop]; omega

/-- `string.rs`. -/
def splitRust (s d : Str) : List Str :=
  if s = [] then [[]]
  else if hd : d = [] then s.map (fun c => [c])
  else splitAux d hd s []

/-- C `AR_SPLIT`, branch order as written (delimiter first). -/
def splitC (s d : Str) : List Str :=
  if hd : d = [] then (if s = [] then [[]] else s.map (fun c => [c]))
  else if s = [] then [[]]
  else cSplit d hd s

-- RUST graph/src/runtime/functions/string.rs `register::split` [PROVEN] split_agrees_C, splitAux_eq_cSplit
theorem split_agrees_C (s d : Str) : splitRust s d = splitC s d := by
  unfold splitRust splitC
  by_cases hs : s = [] <;> by_cases hd : d = [] <;> simp [hs, hd, splitAux_eq_cSplit]

theorem split_examples :
    splitRust "a,b,".toList [','] = ["a".toList, "b".toList, []] ∧
    splitRust "aaa".toList "aa".toList = [[], ['a']] ∧
    splitRust [] [','] = [[]] ∧
    splitRust "hé".toList [] = [['h'], ['é']] := by decide +kernel

/-! ### `replace(s, search, repl)` (`string.rs`)

std `str::replace` with a non-empty pattern is `split` then join; with an
empty pattern it inserts `repl` before every code point and at the end. C
(`AR_REPLACE`) advances one *byte* per empty match, so it inserts `repl`
inside multi-byte sequences and produces invalid UTF-8. -/

def replaceRust (s f t : Str) : Str :=
  if hf : f = [] then t ++ s.flatMap (fun c => c :: t) else t.intercalate (splitAux f hf s [])

/-- C on bytes for an empty search string: a match at every byte offset
`0..=strlen`. -/
def cReplaceEmptyBytes (b t : List UInt8) : List UInt8 := t ++ b.flatMap (fun x => x :: t)

def utf8 (s : Str) : List UInt8 := s.flatMap String.utf8EncodeChar

/-- Rust's empty-pattern output is always valid UTF-8 (it is a `String`);
C's is not: `replace('é', '', '-')` gives bytes `2d c3 2d a9 2d`. Live:
C `-h-\xc3-\xa9-l-l-o-`, Rust `-h-é-l-l-o-`. A C bug; Rust is correct. -/
theorem cReplace_empty_breaks_utf8 :
    cReplaceEmptyBytes (utf8 ['é']) (utf8 ['-']) = [0x2d, 0xc3, 0x2d, 0xa9, 0x2d] ∧
    ByteArray.validateUTF8 ⟨#[0x2d, 0xc3, 0x2d, 0xa9, 0x2d]⟩ = false ∧
    utf8 (replaceRust ['é'] [] ['-']) = [0x2d, 0xc3, 0xa9, 0x2d] := by decide

theorem replace_examples :
    replaceRust "aaa".toList "aa".toList ['b'] = "ba".toList ∧
    replaceRust [] [] ['x'] = ['x'] ∧
    replaceRust "abc".toList ['b'] [] = "ac".toList := by decide +kernel

/-! ### `toLower` / `toUpper` (`string.rs`)

The per-character case tables are abstract, as parameters (no axiom): `full : Char → Str` is
std's *full* mapping (`char::to_lowercase` / `to_uppercase` may yield several code points), and
`cased`, `ign` are `char::is_cased` and `char::is_case_ignorable` (the Unicode `Cased` and
`Case_Ignorable` properties). C uses utf8proc's *simple* one-to-one mapping. C errors only on
invalid byte sequences, which a Rust `String` cannot contain.

`str::to_uppercase` is pointwise (`caseRust`). `str::to_lowercase` is pointwise except for
U+03A3 `Σ`, the one context-dependent mapping std hard-codes (`map_uppercase_sigma`, alloc
`str.rs`): `Σ` lowercases to the final `ς` when it is preceded by a cased letter (skipping
case-ignorable characters) and not followed by one, else to `σ` (`caseRustLower`). Only this
Greek rule is modelled, not Unicode's other context-sensitive casing. -/

/-- `str::to_uppercase` (`string.rs`): the full mapping of each character. -/
def caseRust (full : Char → Str) (s : Str) : SOut := .ok (s.flatMap full)

/-- `case_ignorable_then_cased` (alloc `str.rs`): skip the case-ignorable characters; the next
one, if any, must be cased. -/
def ciThenCased (cased ign : Char → Bool) : Str → Bool
  | [] => false
  | c :: r => if ign c then ciThenCased cased ign r else cased c

/-- `str::to_lowercase`'s loop: `before` is the already-read prefix, nearest character first
(`from[..i].chars().rev()`), and the rest is `from[i + 2..]`. -/
def lowerGo (full : Char → Str) (cased ign : Char → Bool) (before : Str) : Str → Str
  | [] => []
  | c :: r =>
    (if c = 'Σ' then
      (if ciThenCased cased ign before && !ciThenCased cased ign r then ['ς'] else ['σ'])
     else full c) ++ lowerGo full cased ign (c :: before) r

/-- Main (`string.rs`): `s.to_lowercase()`. -/
def caseRustLower (full : Char → Str) (cased ign : Char → Bool) (s : Str) : SOut :=
  .ok (lowerGo full cased ign [] s)

def caseC (simple : Char → Char) (s : Str) : SOut := .ok (s.map simple)

-- RUST graph/src/runtime/functions/string.rs `register::string_to_lower` [PROVEN] toLower_total, toLower_noSigma, toLower_accepts_replacement, toLower_lone_sigma, toLower_final_sigma, toLower_initial_sigma, toLower_medial_sigma (Σ -> ς at the end of a word: caseRustLower, with `Cased`/`Case_Ignorable` as parameters), lower_agrees_C_if_simple (premise: no Σ in the string); BUG D fixed by #2953
/-- **Bug D fixed.** Main never errors: every string, including one holding
U+FFFD, is case-mapped (`toLower('A�')` → `'a�'`, as C). -/
theorem toLower_total (full : Char → Str) (cased ign : Char → Bool) (s : Str) :
    caseRustLower full cased ign s = .ok (lowerGo full cased ign [] s) := rfl

-- RUST graph/src/runtime/functions/string.rs `register::string_to_upper` [PROVEN] toUpper_total, toUpper_accepts_replacement, case_agrees_C_if_simple, case_size_preserved_if_simple (caseRust: pointwise); BUG D fixed by #2953
theorem toUpper_total (full : Char → Str) (s : Str) :
    caseRust full s = .ok (s.flatMap full) := rfl

theorem lowerGo_noSigma (full : Char → Str) (cased ign : Char → Bool) (s : Str)
    (hs : 'Σ' ∉ s) : ∀ before, lowerGo full cased ign before s = s.flatMap full := by
  induction s with
  | nil => intro before; rfl
  | cons c t ih =>
    intro before
    have hc : c ≠ 'Σ' := fun h => hs (h ▸ List.mem_cons_self)
    have ht : 'Σ' ∉ t := fun h => hs (List.mem_cons_of_mem _ h)
    simp only [lowerGo, hc, ↓reduceIte, List.flatMap_cons, ih ht]

/-- Without a `Σ`, `toLower` is the pointwise full mapping. -/
theorem toLower_noSigma (full : Char → Str) (cased ign : Char → Bool) (s : Str) (hs : 'Σ' ∉ s) :
    caseRustLower full cased ign s = .ok (s.flatMap full) := by
  simp [caseRustLower, lowerGo_noSigma full cased ign s hs]

theorem toLower_accepts_replacement (full : Char → Str) (cased ign : Char → Bool) :
    caseRustLower full cased ign ['A', '�'] = .ok (full 'A' ++ full '�') := by
  simp [caseRustLower, lowerGo, ciThenCased]

theorem toUpper_accepts_replacement (full : Char → Str) :
    caseRust full ['A', '�'] = .ok (full 'A' ++ full '�') := by
  simp [caseRust]

/-- **A lone `Σ` lowercases to `σ`** (nothing precedes it), for every case table. -/
theorem toLower_lone_sigma (full : Char → Str) (cased ign : Char → Bool) :
    caseRustLower full cased ign ['Σ'] = .ok ['σ'] := by
  simp [caseRustLower, lowerGo]

/-- **Final sigma**: `toLower('ΑΣ') = 'ας'`. `Α` (U+0391) is cased, not case-ignorable, and
lowercases to `α` (the three premises are facts about the Unicode data the abstract tables stand
for); nothing follows the `Σ`, so it is word-final. -/
theorem toLower_final_sigma (full : Char → Str) (cased ign : Char → Bool)
    (hc : cased 'Α' = true) (hi : ign 'Α' = false) (hf : full 'Α' = ['α']) :
    caseRustLower full cased ign ['Α', 'Σ'] = .ok ['α', 'ς'] := by
  simp [caseRustLower, lowerGo, ciThenCased, hc, hi, hf]

/-- `toLower('ΣΑ') = 'σα'`: nothing precedes the `Σ`, so it is not word-final. -/
theorem toLower_initial_sigma (full : Char → Str) (cased ign : Char → Bool)
    (hf : full 'Α' = ['α']) :
    caseRustLower full cased ign ['Σ', 'Α'] = .ok ['σ', 'α'] := by
  simp [caseRustLower, lowerGo, ciThenCased, hf]

/-- `toLower('ΑΣΑ') = 'ασα'`: a cased letter follows, so the `Σ` is medial. -/
theorem toLower_medial_sigma (full : Char → Str) (cased ign : Char → Bool)
    (hc : cased 'Α' = true) (hi : ign 'Α' = false) (hf : full 'Α' = ['α']) :
    caseRustLower full cased ign ['Α', 'Σ', 'Α'] = .ok ['α', 'σ', 'α'] := by
  simp [caseRustLower, lowerGo, ciThenCased, hc, hi, hf]

/-- Main agrees with C on every string whenever the full mapping is the simple
one (no multi-code-point mappings); in particular on
strings holding U+FFFD, where pre-#2953 Rust errored. This is `toUpper`. -/
theorem case_agrees_C_if_simple (simple : Char → Char) (s : Str) :
    caseRust (fun c => [simple c]) s = caseC simple s := by
  simp only [caseRust, caseC]
  congr 1
  induction s with
  | nil => rfl
  | cons c t ih => simp [List.flatMap_cons, ih]

/-- `toLower` agrees with C's simple mapping on every string without a `Σ`. (With a `Σ` it does
not in general: C maps it to `σ` everywhere, Rust to `ς` at the end of a word; the premise
`'Σ' ∉ s` is needed.) -/
theorem lower_agrees_C_if_simple (simple : Char → Char) (cased ign : Char → Bool) (s : Str)
    (hs : 'Σ' ∉ s) : caseRustLower (fun c => [simple c]) cased ign s = caseC simple s := by
  rw [toLower_noSigma _ cased ign s hs, ← case_agrees_C_if_simple]; rfl

/-- If the full mapping were one-to-one, `size` would be preserved as in C;
it is not (`'ß' ↦ "SS"`), so `size(toUpper('ß'))` is 2 in Rust and 1 in C.
openCypher defers to the host (Neo4j/Java: full mapping, `"SS"`), so this is
a recorded divergence, not a bug. -/
theorem case_size_preserved_if_simple (full : Char → Str) (h : ∀ c, (full c).length = 1)
    (s : Str) : caseRust full s = .ok (s.flatMap full) ∧
    (s.flatMap full).length = s.length := by
  refine ⟨rfl, ?_⟩
  induction s with
  | nil => rfl
  | cons c t ih => simp only [List.flatMap_cons, List.length_append, h, List.length_cons]; rw [ih]; omega

/-! ### `=~` (`internal.rs`, `eval.rs`)

`Regex::is_match` is *unanchored*: it asks for a match anywhere. openCypher
(and Neo4j, following Java's `Pattern.matches`) requires the pattern to match
the whole string. Abstracting the regex engine as a span predicate
`m i j` ("the pattern matches `s[i..j]`"): -/

def isMatchRust (n : Nat) (m : Nat → Nat → Bool) : Bool :=
  (List.range (n + 1)).any fun i => (List.range (n + 1)).any fun j => i ≤ j && m i j
def isMatchSpec (n : Nat) (m : Nat → Nat → Bool) : Bool := m 0 n

-- RUST graph/src/runtime/functions/internal.rs `register::internal_regex_matches` [PROVEN] regex_spec_implies_rust, regexMatches_unanchored (BUG C)
/-- Rust is implied by the spec (never a false negative)… -/
theorem regex_spec_implies_rust (n : Nat) (m : Nat → Nat → Bool) (h : isMatchSpec n m = true) :
    isMatchRust n m = true := by
  unfold isMatchRust isMatchSpec at *
  simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨0, by omega, n, by omega, by omega, h⟩

/-- …but not conversely. Literal pattern `b` on `abc` (spans matching are
exactly `[1,2)`): **Bug C**, repro `bug_regex_match_unanchored`
(`'abc' =~ 'b'` → Rust `true`, spec `false`; C rejects `=~`). -/
theorem regexMatches_unanchored :
    let m : Nat → Nat → Bool := fun i j => i == 1 && j == 2
    isMatchRust 3 m = true ∧ isMatchSpec 3 m = false := by decide

/-! ### `string.replaceRegEx` replacement (`string.rs`, `eval.rs`)

Both call sites pass `NoExpand(repl)` to
`Regex::replace_all`, so the replacement is inserted verbatim (`$n`, `$name`, `${name}` are
not interpreted), like C. `NoExpand::replace_append` appends the string unchanged. Model:
each matched span `[i, j)` of the text is replaced by the replacement as it is. -/

/-- Replace the non-overlapping, ascending spans (`(start, stop)` offsets into the text)
by `r`, copying `r` literally (`NoExpand`). -/
def spliceLit (r : Str) : Nat → Str → List (Nat × Nat) → Str
  | _, t, [] => t
  | off, t, (i, j) :: rest =>
    t.take (i - off) ++ r ++ spliceLit r j (t.drop (j - off)) rest

/-- The replacement string reaches the output byte for byte: with no match the text is
unchanged and with one match at `[i, j)` the output is prefix ++ `r` ++ suffix, for every
`r` (in particular one containing `$`). -/
theorem spliceLit_single (r t : Str) (i j : Nat) :
    spliceLit r 0 t [(i, j)] = t.take i ++ r ++ t.drop j := by
  simp [spliceLit]

/-! The two replacers of `Regex::replace_all`. A plain `&str` replacement is *expanded*: `$name`
(the longest run of letters, digits and `_`) is the capture group of that name or number, `$$`
is `$`, and an unknown group is empty; `NoExpand` is appended unchanged. Passing a `&str` instead is the expanding behaviour. The model covers the `$name` and `$$` forms (not the
`${name}` form) with the capture lookup `cap` abstract. -/

inductive Repl where
  | expand (r : Str)
  | noExpand (r : Str)

def isNameChar (c : Char) : Bool := c.isAlphanum || c == '_'

/-- `$name` / `$$` expansion of a plain `&str` replacement. -/
def expandDollar (cap : Str → Str) : Nat → Str → Str
  | 0, _ => []
  | _ + 1, [] => []
  | n + 1, '$' :: '$' :: rest => '$' :: expandDollar cap n rest
  | n + 1, '$' :: rest =>
    let nm := rest.takeWhile isNameChar
    if nm.isEmpty then '$' :: expandDollar cap n rest
    else cap nm ++ expandDollar cap n (rest.drop nm.length)
  | n + 1, c :: rest => c :: expandDollar cap n rest

/-- What `Replacer::replace_append` adds for one match. -/
def appendRepl (cap : Str → Str) : Repl → Str
  | .noExpand r => r
  | .expand r => expandDollar cap r.length r

/-- `Regex::replace_all` over the ascending spans, with either replacer. -/
def spliceRepl (rep : Repl) (cap : Str → Str) : Nat → Str → List (Nat × Nat) → Str
  | _, t, [] => t
  | off, t, (i, j) :: rest =>
    t.take (i - off) ++ appendRepl cap rep ++ spliceRepl rep cap j (t.drop (j - off)) rest

/-- The call sites of `string.replaceRegEx` (`string.rs`, `eval.rs`) pass
`NoExpand(repl)`: that is the `callSite` replacer. -/
def callSite (r : Str) : Repl := .noExpand r

/-- `NoExpand` is the literal splice, whatever the capture groups are. -/
theorem spliceRepl_callSite (r : Str) (cap : Str → Str) (off : Nat) (t : Str)
    (sp : List (Nat × Nat)) : spliceRepl (callSite r) cap off t sp = spliceLit r off t sp := by
  induction sp generalizing off t with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨i, j⟩ := p
    simp only [callSite] at ih ⊢
    simp only [spliceRepl, spliceLit, appendRepl, ih]

/-- The default (`&str`) replacer is what bug E was: `'$0x'` names the group `0x`, which does not
exist, so `replaceRegEx('abc','b','$0x')` was `'ac'`. It differs from the call-site result
`'a$0xc'`, so the model does tell the two replacers apart. -/
theorem expand_differs_from_callSite :
    spliceRepl (.expand "$0x".toList) (fun _ => []) 0 "abc".toList [(1, 2)] = "ac".toList ∧
    spliceRepl (callSite "$0x".toList) (fun _ => []) 0 "abc".toList [(1, 2)] = "a$0xc".toList := by
  decide +kernel

/-- **Bug E, fixed (#3604).** `replaceRegEx('abc','b','$0x')` is `'a$0xc'` and
`replaceRegEx('abc','b','[$0]')` is `'a[$0]c'`, as in C (`$` is copied literally). The splice
itself copies the replacement by definition; what the fix changed is *which replacer* the call
sites pass, and that is `callSite = NoExpand` (`spliceRepl_callSite`; the other replacer
reproduces the bug, `expand_differs_from_callSite`). The call sites are pinned by the Rust
tests, not by this file. -/
theorem replaceRegex_literal :
    spliceLit "$0x".toList 0 "abc".toList [(1, 2)] = "a$0xc".toList ∧
    spliceLit "[$0]".toList 0 "abc".toList [(1, 2)] = "a[$0]c".toList := by decide +kernel

/-! ### `eval_compiled_regex` (`eval.rs`) and `check_string_or_null` (`eval.rs`)

A regex function whose constant pattern was compiled at bind time. The text (and, for
`replaceRegEx`, the replacement) are `eval_node`d and checked to be a String or Null (the
check is `value_of_type(String or Null)`, so the error names `Display for Type` of
`get_type`, `Entity.tyDisp`); a Null text then gives each kind's null result. The regex
engine (`Regex::is_match`, `regex_captures_list`, `replace_all`) is the `RegexOps` record. -/

-- RUST graph/src/runtime/eval.rs `ExprEval::eval_compiled_regex::check_string_or_null` [PROVEN] checkStringOrNull: checkStringOrNull_ok_iff, checkStringOrNull_err (message = Display of get_type, Entity.tyDisp)
/-- `check_string_or_null` (`eval.rs`). -/
def checkStringOrNull : Entity.EV → Except String Unit
  | .null => .ok ()
  | .str _ => .ok ()
  | v => .error s!"Type mismatch: expected String or Null but was {Entity.tyDisp v}"

theorem checkStringOrNull_ok_iff (v : Entity.EV) :
    checkStringOrNull v = .ok () ↔ (v = .null ∨ ∃ s, v = .str s) := by
  cases v <;> simp [checkStringOrNull]

theorem checkStringOrNull_err (v : Entity.EV) (h1 : v ≠ .null) (h2 : ∀ s, v ≠ .str s) :
    checkStringOrNull v =
      .error s!"Type mismatch: expected String or Null but was {Entity.tyDisp v}" := by
  cases v <;> simp_all [checkStringOrNull]

structure RegexOps where
  isMatch : String → Bool                  -- `rf.regex.is_match(s)`
  captures : String → Entity.EV            -- `regex_captures_list(&rf.regex, s)`
  replaceEmpty : String → String           -- `replace_all(text, "")`
  replaceNoExpand : String → String → String  -- `replace_all(text, NoExpand(repl))`

inductive RKind where | matches | matchList | replace
  deriving DecidableEq, Repr

/-- `eval_compiled_regex`, arm by arm. `text` / `repl` are the results of
`eval_node(child(0))` / `eval_node(child(1))` (`repl = none` when there is one child).
`Some(_) => unreachable!()` is the sentinel error `"unreachable"`
(`evalCompiledRegex_not_unreachable`). -/
def evalCompiledRegex (R : RegexOps) (kind : RKind) (text : Except String Entity.EV)
    (repl : Option (Except String Entity.EV)) : Except String Entity.EV :=
  match text with
  | .error e => .error e
  | .ok t =>
    match checkStringOrNull t with
    | .error e => .error e
    | .ok () =>
      match kind with
      | .matches =>
        match t with
        | .str s => .ok (.bool (R.isMatch s))
        | _ => .ok .null
      | .matchList =>
        match t with
        | .str s => .ok (R.captures s)
        | _ => .ok (.list [])
      | .replace =>
        let r : Except String (Option Entity.EV) :=
          match repl with
          | none => .ok none
          | some (.error e) => .error e
          | some (.ok r) =>
            match checkStringOrNull r with
            | .error e => .error e
            | .ok () => .ok (some r)
        match r with
        | .error e => .error e
        | .ok r =>
          match t with
          | .str s =>
            match r with
            | none => .ok (.str (R.replaceEmpty s))
            | some .null => .ok .null
            | some (.str rp) => .ok (.str (R.replaceNoExpand s rp))
            | some _ => .error "unreachable"
          | _ => .ok .null

section regexArm
variable (R : RegexOps)

theorem regex_matches_str (s : String) :
    evalCompiledRegex R .matches (.ok (.str s)) none = .ok (.bool (R.isMatch s)) := rfl

theorem regex_matches_null :
    evalCompiledRegex R .matches (.ok .null) none = .ok .null := rfl

theorem regex_matchList_str (s : String) :
    evalCompiledRegex R .matchList (.ok (.str s)) none = .ok (R.captures s) := rfl

/-- A null text gives the empty list (not null). -/
theorem regex_matchList_null :
    evalCompiledRegex R .matchList (.ok .null) none = .ok (.list []) := rfl

/-- A text that is neither String nor Null is a type error before any kind-specific work. -/
theorem regex_text_mismatch (k : RKind) (t : Entity.EV) (r : Option (Except String Entity.EV))
    (h1 : t ≠ .null) (h2 : ∀ s, t ≠ .str s) :
    evalCompiledRegex R k (.ok t) r =
      .error s!"Type mismatch: expected String or Null but was {Entity.tyDisp t}" := by
  have := checkStringOrNull_err t h1 h2
  cases k <;> simp [evalCompiledRegex, this]

/-- Evaluation errors of the text propagate. -/
theorem regex_text_error (k : RKind) (e : String) (r : Option (Except String Entity.EV)) :
    evalCompiledRegex R k (.error e) r = .error e := rfl

/-- `replaceRegEx(text, pattern)` with no replacement child: `replace_all(text, "")`. -/
theorem regex_replace_none (s : String) :
    evalCompiledRegex R .replace (.ok (.str s)) none = .ok (.str (R.replaceEmpty s)) := rfl

/-- A string replacement is spliced with `NoExpand` (#3604). -/
theorem regex_replace_str (s rp : String) :
    evalCompiledRegex R .replace (.ok (.str s)) (some (.ok (.str rp))) =
      .ok (.str (R.replaceNoExpand s rp)) := rfl

/-- A null replacement, or a null text, gives null. -/
theorem regex_replace_null (s : String) :
    evalCompiledRegex R .replace (.ok (.str s)) (some (.ok .null)) = .ok .null ∧
    evalCompiledRegex R .replace (.ok .null) (some (.ok (.str s))) = .ok .null := ⟨rfl, rfl⟩

/-- The replacement is checked even when the text is null (the check precedes the null
return): `replaceRegEx(null, p, 5)` is a type error. -/
theorem regex_replace_null_text_bad_repl :
    evalCompiledRegex R .replace (.ok .null) (some (.ok (.int 5))) =
      .error "Type mismatch: expected String or Null but was Integer" := by
  simp only [evalCompiledRegex]
  rfl

theorem tm_ne_unreachable (b : String) :
    ("Type mismatch: expected String or Null but was " ++ b) ≠ "unreachable" := by
  intro h
  have := congrArg String.length h
  simp [String.length_append] at this
  have h1 : "Type mismatch: expected String or Null but was ".length = 47 := by decide
  have h2 : "unreachable".length = 11 := by decide
  omega

/-- `unreachable!()` is never hit: with evaluated arguments the result is never the sentinel. -/
theorem evalCompiledRegex_not_unreachable (k : RKind) (t : Entity.EV)
    (r : Option (Except String Entity.EV)) (hr : ∀ e, r ≠ some (.error e)) :
    evalCompiledRegex R k (.ok t) r ≠ .error "unreachable" := by
  cases t <;> cases k <;> cases r with
  | none => simp [evalCompiledRegex, checkStringOrNull] <;> exact tm_ne_unreachable _
  | some r =>
    cases r with
    | error e => exact absurd rfl (hr e)
    | ok r => cases r <;> simp [evalCompiledRegex, checkStringOrNull] <;> exact tm_ne_unreachable _

/-- **Bug C, still open.** `=~` calls `Regex::is_match` (unanchored): the compiled arm answers
with `isMatchRust`, true for every text that has *some* matching span, where the spec asks for a
match of the whole text (`regexMatches_unanchored`: `'abc' =~ 'b'`). -/
theorem regex_matches_isMatchRust (m : String → Nat → Nat → Bool) (s : String) :
    evalCompiledRegex
      { isMatch := fun s => isMatchRust s.length (m s), captures := fun _ => .null,
        replaceEmpty := id, replaceNoExpand := fun s _ => s }
      .matches (.ok (.str s)) none = .ok (.bool (isMatchRust s.length (m s))) := rfl

end regexArm

/-! ### `string.join` length pre-computation (`string.rs`) -/

/-- `compute_join_length`, `i32` checked arithmetic as `Option`. -/
def joinLen (ls : List Nat) (dl : Nat) : Option Nat :=
  if ls = [] then some 0
  else
    let n := ls.length
    let total := dl * (n - 1) + ls.sum
    if (dl : Int) > I32MAX ∨ (n : Int) > I32MAX ∨ (total + 1 : Int) > I32MAX then none else some total

def joinStr (d : Str) : List Str → Str
  | [] => []
  | [x] => x
  | x :: y :: t => x ++ d ++ joinStr d (y :: t)

theorem joinStr_eq_intercalate (d : Str) (l : List Str) : joinStr d l = d.intercalate l := by
  induction l with
  | nil => rfl
  | cons x t ih =>
    cases t with
    | nil => simp [joinStr]
    | cons y t => simp [joinStr, ih, List.intercalate_cons_cons]

-- RUST graph/src/runtime/functions/string.rs `register::join_with_preallocate` [PROVEN] joinStr_length, joinStr_eq_intercalate
theorem joinStr_length (d : Str) (l : List Str) :
    (joinStr d l).length = (if l = [] then 0 else d.length * (l.length - 1)) + (l.map List.length).sum := by
  induction l with
  | nil => rfl
  | cons x t ih =>
    cases t with
    | nil => simp [joinStr]
    | cons y t =>
      simp only [joinStr, List.length_append, ih]
      simp [Nat.mul_succ]; omega

-- RUST graph/src/runtime/functions/string.rs `register::string_join` [PROVEN] joinLen_correct, joinStr_eq_intercalate
-- RUST graph/src/runtime/functions/string.rs `register::compute_join_length` [PROVEN] joinLen_correct
/-- The `debug_assert_eq!(result.len(), capacity)` at `string.rs` holds:
whenever `compute_join_length` succeeds its value is the joined length (here
in code points of a byte-alphabet model: the lengths are byte lengths in Rust
and the identity is the same). -/
theorem joinLen_correct (d : Str) (l : List Str) (c : Nat)
    (h : joinLen (l.map List.length) d.length = some c) : (joinStr d l).length = c := by
  rw [joinStr_length]
  unfold joinLen at h
  by_cases hl : l = []
  · subst hl; simp at h; simp [h]
  · have : l.map List.length ≠ [] := by simp [hl]
    simp only [this, ite_false, List.length_map] at h
    split at h
    · cases h
    · cases h; simp [hl]

/-! ### String `+` (the String arms of `add_slow`, `value.rs`) -/

-- RUST graph/src/runtime/value.rs `Value::add_slow` [PROVEN] str_concat_size, size_concat (String/List arms of add_slow)
theorem str_concat_size (a b : Str) : size (a ++ b) = size a + size b := List.length_append

/-! ### `STARTS WITH` / `ENDS WITH` / `CONTAINS` (`internal.rs`) -/

inductive SV where | str (s : Str) | int (i : Int) | null
  deriving DecidableEq, Repr

/-- `internal_starts_with`: any non-(String,String) pair is `Null`. -/
def startsWith : SV → SV → K
  | .str s, .str p => if p.isPrefixOf s then .t else .f
  | _, _ => .n

/-- A code-point prefix is a byte prefix (C compares bytes). The converse
needs UTF-8's prefix-freeness and is not proven here. -/
theorem prefix_chars_to_bytes (p s : Str) (h : p <+: s) : utf8 p <+: utf8 s := by
  obtain ⟨t, rfl⟩ := h
  exact ⟨utf8 t, by simp [utf8, List.flatMap_append]⟩

-- RUST graph/src/runtime/functions/internal.rs `register::internal_starts_with` [PROVEN] startsWith_nonString, startsWith_empty, prefix_chars_to_bytes
/-- openCypher: a non-string operand gives null. Rust follows the spec; C
raises "Type mismatch" (`RETURN 'abc' STARTS WITH 1`). -/
theorem startsWith_nonString : startsWith (.str ['a']) (.int 1) = .n ∧
    startsWith .null (.str []) = .n := ⟨rfl, rfl⟩

theorem startsWith_empty (s : Str) : startsWith (.str s) (.str []) = .t := by
  simp [startsWith]

/-! ### `list.sort` (`list.rs`, comparator)

`sort_by(Value::sort_cmp)` (an earlier `sort_by(|a, b| a.compare_value(b).0)` used `compare_floats`,
which returns `Less` whenever `partial_cmp` is `None`), whose float arm `sort_cmp_f64` (`value.rs`) puts NaN
above every number and equal to itself. -/

def cmpFloatModel (aNaN bNaN : Bool) (o : Ordering) : Ordering :=
  if aNaN || bNaN then .lt else o

/-- `sort_cmp_f64` (value.rs): `partial_cmp` (`o`, meaningful when neither is NaN),
else `a.is_nan().cmp(&b.is_nan())`. -/
def sortCmpF64Model (aNaN bNaN : Bool) (o : Ordering) : Ordering :=
  if aNaN || bNaN then compare aNaN bNaN else o

/-- Main's float comparator is antisymmetric (swapping the operands,
whose `partial_cmp` swaps too, reverses the answer) and NaN is equal to NaN and above
every number. The whole of `sort_cmp` is a total preorder: proofs/value_order
`Main.scMain_total`. -/
theorem listSort_float_cmp_antisymmetric (aNaN bNaN : Bool) (o : Ordering) :
    sortCmpF64Model bNaN aNaN o.swap = (sortCmpF64Model aNaN bNaN o).swap ∧
    sortCmpF64Model true true o = .eq ∧ sortCmpF64Model true false o = .gt ∧
    sortCmpF64Model false true o = .lt := by
  cases aNaN <;> cases bNaN <;> simp [sortCmpF64Model] <;> decide

end FalkorStrList
