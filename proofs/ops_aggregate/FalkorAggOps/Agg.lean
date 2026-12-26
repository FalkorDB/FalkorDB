/-
Aggregation functions (`graph/src/runtime/functions/aggregation.rs`) and the
two ways the Aggregate operator drives them (`graph/src/runtime/ops/aggregate.rs`):

* per row  — `run_agg_expr` (aggregate.rs): skip a `Null` argument
  (aggregate.rs), else call `batch_fn(runtime, &[v], 1, prev)`
  (aggregate.rs);
* per batch — the keyless fast path (aggregate.rs): one
  `batch_fn(runtime, column, num_active, prev)` call per input batch.

Every `*_batch` kernel is a left fold over its input slice that skips `Null`.
The headline theorems say the two drivers agree, and that splitting the input
into batches at any boundary gives the same accumulator (`*_hom`).
-/

namespace FalkorAggOps

/-- The slice of `runtime::value::Value` the numeric aggregates see.
`other n` stands for every non-numeric, non-null value (validated away before
`sum`/`avg`/`stDev` are called — aggregate.rs). -/
inductive V where
  | null
  | int (i : Int)
  | flt (f : Float)
  | other (n : Nat)
  deriving Inhabited

def V.isNull : V → Bool
  | .null => true
  | _ => false

/-- `Value::get_numeric` / the `as f64` casts in the kernels. -/
def V.num : V → Float
  | .int i => Float.ofInt i
  | .flt f => f
  | _ => 0.0

/-! ## A generic null-skipping fold, and the row/batch agreement theorem -/

/-- Shape of every `*_batch` kernel: `for val in inputs { if Null continue; step }`. -/
def skipFold {S : Type} (step : S → V → S) (acc : S) (xs : List V) : S :=
  xs.foldl (fun a v => if v.isNull then a else step a v) acc

/-- The per-row driver `run_agg_expr`: null arguments return early
(aggregate.rs), others call the kernel on a one-element slice. -/
def rowDriver {S : Type} (kernel : S → List V → S) (acc : S) (xs : List V) : S :=
  xs.foldl (fun a v => if v.isNull then a else kernel a [v]) acc

/-- The keyless fast path: one kernel call per batch (aggregate.rs). -/
def batchDriver {S : Type} (kernel : S → List V → S) (acc : S) (bs : List (List V)) : S :=
  bs.foldl kernel acc

theorem skipFold_append {S : Type} (step : S → V → S) (acc : S) (xs ys : List V) :
    skipFold step acc (xs ++ ys) = skipFold step (skipFold step acc xs) ys := by
  simp [skipFold, List.foldl_append]

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::consume_input_vectorized` [PROVEN] batchDriver_eq_join, vectorized_eq_rowwise, *_hom; fallback gets no implicit keys since analyze refuses them (analyzeOp_implicit, #3579); group id = insertion index (#2977): GroupId.insert_new_id, gid_inj, distinct_by_group_id_exact (fixed by #2977 c652e505e)
/-- Batch-boundary independence: any batching of the input column gives the
same accumulator as one big batch. -/
theorem batchDriver_eq_join {S : Type} (step : S → V → S) (acc : S) (bs : List (List V)) :
    batchDriver (skipFold step) acc bs = skipFold step acc bs.flatten := by
  induction bs generalizing acc with
  | nil => rfl
  | cons b bs ih =>
    simp [batchDriver] at *
    rw [ih, skipFold_append]

/-- Per-row driver = one batch. -/
theorem skipFold_cons {S : Type} (step : S → V → S) (acc : S) (x : V) (xs : List V) :
    skipFold step acc (x :: xs) = skipFold step (if x.isNull then acc else step acc x) xs := rfl

-- RUST graph/src/runtime/ops/aggregate.rs `VectorizableAgg::fold` [PROVEN] rowDriver_eq_batch (fold = batch_fn on a 1-slice)
-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::run_agg_expr` [PROVEN] rowDriver_eq_batch; DISTINCT branch keyed (node, group id) since #2977: GroupId.distinct_by_group_id_exact, fixed2977_collision_example; distinct_fold_clear_overcounts (BUG #2779, apply.rs:283)
theorem rowDriver_eq_batch {S : Type} (step : S → V → S) (acc : S) (xs : List V) :
    rowDriver (skipFold step) acc xs = skipFold step acc xs := by
  unfold rowDriver
  have : (fun a v => if v.isNull = true then a else skipFold step a [v]) =
      (fun a v => if v.isNull = true then a else step a v) := by
    funext a v; by_cases h : v.isNull <;> simp [h, skipFold]
  rw [this]; rfl

/-- Headline: vectorized (any batching) = row-at-a-time. -/
theorem vectorized_eq_rowwise {S : Type} (step : S → V → S) (acc : S) (bs : List (List V)) :
    batchDriver (skipFold step) acc bs = rowDriver (skipFold step) acc bs.flatten := by
  rw [batchDriver_eq_join, rowDriver_eq_batch]

/-! ## The kernels, line by line -/

/-- `count_batch` (aggregation.rs) with a column (`count(x)`). -/
def countStep (n : Int) (_ : V) : Int := n + 1
def countBatch (acc : Int) (xs : List V) : Int := skipFold countStep acc xs

/-- `count_batch` with no column (`count(*)`, aggregation.rs): adds `num_rows`. -/
def countStarBatch (acc : Int) (numRows : Nat) : Int := acc + numRows

-- RUST graph/src/runtime/functions/aggregation.rs `count_batch` [PROVEN] countBatch_spec, countStar_hom, countStar_rowwise, count_hom
theorem countBatch_spec (acc : Int) (xs : List V) :
    countBatch acc xs = acc + (xs.filter (fun v => !v.isNull)).length := by
  induction xs generalizing acc with
  | nil => simp [countBatch, skipFold]
  | cons x xs ih =>
    unfold countBatch; rw [skipFold_cons]
    by_cases h : x.isNull
    · simp only [h, ite_true]
      rw [show skipFold countStep acc xs = countBatch acc xs from rfl, ih]; simp [List.filter, h]
    · have h' : x.isNull = false := by simpa using h
      simp only [h', Bool.false_eq_true, ite_false]
      rw [show skipFold countStep (countStep acc x) xs = countBatch (countStep acc x) xs from rfl, ih]
      simp [List.filter, h, countStep]; omega

theorem countStar_hom (acc : Int) (m n : Nat) :
    countStarBatch (countStarBatch acc m) n = countStarBatch acc (m + n) := by
  simp [countStarBatch]; omega

/-- `count(*)` on the per-row path is `count(1)`: a non-null constant column
(cypher.rs `count(*)` → `Constant(Int 1)`), so it counts every row. -/
theorem countStar_rowwise (acc : Int) (n : Nat) :
    countBatch acc (List.replicate n (V.int 1)) = countStarBatch acc n := by
  rw [countBatch_spec]
  simp [countStarBatch, V.isNull]

/-- `sum_batch` (aggregation.rs): the accumulator is always `f64`. -/
def sumStep (t : Float) (v : V) : Float := t + v.num
def sumBatch (acc : Float) (xs : List V) : Float := skipFold sumStep acc xs

/-- `collect_batch` (aggregation.rs): the push loop, after the nesting check (`collectBatchE`). -/
def collectStep (l : List V) (v : V) : List V := l ++ [v]
def collectBatch (acc : List V) (xs : List V) : List V := skipFold collectStep acc xs

/-- The error `check_nesting` returns (value.rs). -/
def valueNestingError : String := "Value nesting exceeds the maximum depth of 4096"

/-- `collect_batch` (aggregation.rs, since #4471): `check_nesting(inputs)?`, then the push loop.
This file's `V` does not hold lists, so the check is the parameter `fits1 v`, "`check_nesting(&[v])`
is `Ok`": `check_nesting` accepts a slice iff it accepts each child alone (proofs/core
`FalkorCore.Nest.fits_ok_iff`), and accepts `Null` (`fits1 .null = true`). -/
def collectBatchE (fits1 : V → Bool) (acc xs : List V) : Except String (List V) :=
  if xs.all fits1 then .ok (collectBatch acc xs) else .error valueNestingError

-- RUST graph/src/runtime/functions/aggregation.rs `collect_batch` [PROVEN] collectBatchE/collectBatch (#4471: check_nesting(inputs)? first): collectBatch_spec, collect_hom, collectBatchE_spec, collectE_hom
theorem collectBatch_spec (acc xs : List V) :
    collectBatch acc xs = acc ++ xs.filter (fun v => !v.isNull) := by
  induction xs generalizing acc with
  | nil => simp [collectBatch, skipFold]
  | cons x xs ih =>
    unfold collectBatch; rw [skipFold_cons]
    by_cases h : x.isNull
    · simp only [h, ite_true]
      rw [show skipFold collectStep acc xs = collectBatch acc xs from rfl, ih]; simp [List.filter, h]
    · have h' : x.isNull = false := by simpa using h
      simp only [h', Bool.false_eq_true, ite_false]
      rw [show skipFold collectStep (collectStep acc x) xs
          = collectBatch (collectStep acc x) xs from rfl, ih]
      simp [List.filter, h, collectStep]

/-- An abstract `compare_value`: ordering + "compared against null" flag + "NaN
involved" flag (`DisjointOrNull::NaN`). -/
structure Cmp (α : Type) where
  ord : α → α → Ordering
  nullFlag : α → α → Bool
  nanFlag : α → α → Bool

/-- `max_batch` / `min_batch` (aggregation.rs; since #2917 7fdf06a0e): `best =
Null` takes the first value, then `val` replaces `best` when strictly greater (less) and
neither a null nor a NaN comparison. `want = .gt` for max, `.lt` for min. -/
def mmStep {α : Type} (c : Cmp α) (want : Ordering) (best : Option α) (v : α) : Option α :=
  match best with
  | none => some v
  | some b => if c.ord v b == want && !c.nullFlag v b && !c.nanFlag v b then some v else some b

-- RUST graph/src/runtime/functions/aggregation.rs `max_batch` [PROVEN] mmBatch (null and NaN comparisons ignored, #2917): minmax_hom
-- RUST graph/src/runtime/functions/aggregation.rs `min_batch` [PROVEN] mmBatch (null and NaN comparisons ignored, #2917): minmax_hom; proofs/value_order min_nan_ignored
def mmBatch {α : Type} (c : Cmp α) (want : Ordering) (best : Option α) (xs : List (Option α)) :
    Option α :=
  xs.foldl (fun a v => match v with | none => a | some v => mmStep c want a v) best

/-- The scalar `max` function body (aggregation.rs, since #2917): keep `a` (the new
value) when `b.compare_value(a)` is `Less` and not a NaN comparison, or a null comparison. -/
def maxScalar {α : Type} (c : Cmp α) (a : α) (b : Option α) : Option α :=
  match b with
  | none => some a
  | some b => if (c.ord b a == .lt && !c.nanFlag b a) || c.nullFlag b a then some a else some b

/-- For a comparison that is antisymmetric where no NaN is involved
(`ord b a = lt ↔ ord a b = gt`), whose NaN flag is symmetric, and that never flags two
non-null values as a null comparison, the scalar `max` and `max_batch` agree. The premises are
about the abstract comparison `c`; they are NOT instantiated for `Value` here. They hold for the
scalar kinds, but not for lists with a nested NaN: `Value::compare_list` (value.rs) drops the
inner NaN flag, so `[NaN]` vs `[5]` is `(Less, None)` in both directions and `anti` fails. The scalar
`max` body is dead code anyway (`batch_agg` is always preferred), so `max_batch` is covered by
`minmax_hom`, not by this theorem. -/
theorem maxScalar_eq_batch {α : Type} (c : Cmp α)
    (anti : ∀ a b, c.nanFlag a b = false → (c.ord b a = .lt ↔ c.ord a b = .gt))
    (nanSymm : ∀ a b, c.nanFlag b a = c.nanFlag a b)
    (noflag : ∀ a b, c.nullFlag a b = false) (a : α) (b : Option α) :
    maxScalar c a b = mmStep c .gt b a := by
  cases b with
  | none => rfl
  | some b =>
    simp only [maxScalar, mmStep, noflag, Bool.or_false, Bool.not_false, Bool.and_true, nanSymm a b]
    cases hn : c.nanFlag a b
    · by_cases h : c.ord b a = .lt
      · have := (anti a b hn).mp h; simp [h, this]
      · have : c.ord a b ≠ .gt := fun h' => h ((anti a b hn).mpr h')
        simp [h, this]
    · simp

/-- A NaN-like element: `0` plays NaN, `Less` against everything in both directions, with
the NaN flag set (as `compare_floats`). -/
def nanCmp : Cmp Nat where
  ord a b := if a == 0 || b == 0 then .lt else compare a b
  nullFlag _ _ := false
  nanFlag a b := a == 0 || b == 0

/-- **Fixed by #2917** for a scalar NaN: with NaN comparisons ignored, scalar `max` and `max_batch`
agree on the toy comparator `nanCmp` (one flagged NaN element over `Nat`); a NaN never replaces nor
is replaced. A NaN nested inside a list is not modelled (see `maxScalar_eq_batch`). -/
theorem maxScalar_eq_batch_nan : maxScalar nanCmp 0 (some 5) = mmStep nanCmp .gt (some 5) 0 ∧
    mmStep nanCmp .gt (some 5) 0 = some 5 ∧ mmStep nanCmp .gt (some 0) 5 = some 0 := by
  decide

/-- `avg_batch` (aggregation.rs) state `[sum, count, had_overflow]`. -/
structure AvgS where
  sum : Float
  count : Int
  ovf : Bool

-- RUST graph/src/runtime/functions/aggregation.rs `about_to_overflow` [PROVEN] Agg.aboutToOverflow: avgStep_switch_iff (avg_batch switches to incremental averaging exactly when ovf || about_to_overflow, and stays switched); avg_no_overflow_is_sum; #eval vs C (avg of [MAX,MAX,-MAX])
/-- `about_to_overflow` (aggregation.rs). -/
def aboutToOverflow (a b : Float) : Bool :=
  (if a < 0 then -1.0 else if a > 0 then 1.0 else if a.isNaN then a else
    -- signum(+0.0) = 1, signum(-0.0) = -1
    (if 1.0 / a < 0 then -1.0 else 1.0)) ==
  (if b < 0 then -1.0 else if b > 0 then 1.0 else if b.isNaN then b else
    (if 1.0 / b < 0 then -1.0 else 1.0)) &&
  a.abs >= (1.7976931348623157e308 - b.abs)

def avgStep (s : AvgS) (v : V) : AvgS :=
  let val := v.num
  let count := s.count + 1
  if s.ovf || aboutToOverflow s.sum val then
    let sum := s.sum / Float.ofInt count
    let sum := if s.ovf then sum * Float.ofInt (count - 1) else sum
    { sum := sum + val / Float.ofInt count, count, ovf := true }
  else
    { sum := s.sum + val, count, ovf := s.ovf }

def avgBatch (acc : AvgS) (xs : List V) : AvgS := skipFold avgStep acc xs

/-- How `about_to_overflow` is used (aggregation.rs, the `avg_batch` loop): the running
sum switches to incremental averaging exactly when it was already incremental or
`about_to_overflow(sum, val)`, and stays switched. -/
theorem avgStep_switch_iff (s : AvgS) (v : V) :
    (avgStep s v).ovf = (s.ovf || aboutToOverflow s.sum v.num) := by
  unfold avgStep
  by_cases h : (s.ovf || aboutToOverflow s.sum v.num) = true
  · simp [h]
  · have h' : (s.ovf || aboutToOverflow s.sum v.num) = false := by simpa using h
    simp [h']
    simpa [Bool.or_eq_false_iff] using (Bool.or_eq_false_iff.mp h').1

/-- `finalize_avg` (aggregation.rs). -/
def finalizeAvg (s : AvgS) : Option Float :=
  if s.count == 0 then none else if s.ovf then some s.sum else some (s.sum / Float.ofInt s.count)

def avgInit : AvgS := { sum := 0.0, count := 0, ovf := false }

-- RUST graph/src/runtime/functions/aggregation.rs `avg_batch` [PROVEN] avg_count, avg_no_overflow_is_sum, avg_hom
theorem avg_count (acc : AvgS) (xs : List V) :
    (avgBatch acc xs).count = acc.count + (xs.filter (fun v => !v.isNull)).length := by
  induction xs generalizing acc with
  | nil => simp [avgBatch, skipFold]
  | cons x xs ih =>
    unfold avgBatch; rw [skipFold_cons]
    by_cases h : x.isNull
    · simp only [h, ite_true]
      rw [show skipFold avgStep acc xs = avgBatch acc xs from rfl, ih]; simp [List.filter, h]
    · have h' : x.isNull = false := by simpa using h
      simp only [h', Bool.false_eq_true, ite_false]
      rw [show skipFold avgStep (avgStep acc x) xs = avgBatch (avgStep acc x) xs from rfl, ih]
      have : (avgStep acc x).count = acc.count + 1 := by
        simp only [avgStep]; split <;> rfl
      rw [this]; simp [List.filter, h]; omega

-- RUST graph/src/runtime/functions/aggregation.rs `finalize_avg` [PROVEN] avg_empty
/-- Empty (or all-null) input: `avg` is `null` (openCypher, C). -/
theorem avg_empty (xs : List V) (h : ∀ v ∈ xs, v.isNull = true) :
    finalizeAvg (avgBatch avgInit xs) = none := by
  have hc := avg_count avgInit xs
  have : xs.filter (fun v => !v.isNull) = [] := by
    rw [List.filter_eq_nil_iff]; intro v hv; simp [h v hv]
  rw [this] at hc
  have hc0 : (avgBatch avgInit xs).count = 0 := by rw [hc]; simp [avgInit]
  unfold finalizeAvg; simp [hc0]

/-- Below the overflow threshold `avg` accumulates a plain running sum. -/
theorem avg_no_overflow_is_sum (acc : AvgS) (xs : List V)
    (h : (avgBatch acc xs).ovf = false) :
    (avgBatch acc xs).sum = sumBatch acc.sum xs := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    simp only [avgBatch, sumBatch, skipFold, List.foldl] at *
    by_cases hx : x.isNull
    · simp [hx] at *; exact ih acc h
    · simp only [hx, Bool.false_eq_true, ↓reduceIte] at *
      -- ovf is monotone: once set it stays set
      have mono : ∀ (s : AvgS) (ys : List V), s.ovf = true →
          (ys.foldl (fun a v => if v.isNull = true then a else avgStep a v) s).ovf = true := by
        intro s ys hs
        induction ys generalizing s with
        | nil => exact hs
        | cons y ys ihy =>
          simp only [List.foldl]
          apply ihy
          split
          · exact hs
          · simp [avgStep, hs]
      by_cases hov : (acc.ovf || aboutToOverflow acc.sum x.num) = true
      · exfalso
        have : (avgStep acc x).ovf = true := by simp [avgStep, hov]
        have := mono _ xs this
        rw [this] at h; exact Bool.noConfusion h
      · simp only [Bool.not_eq_true] at hov
        have e : avgStep acc x = { sum := acc.sum + x.num, count := acc.count + 1, ovf := acc.ovf } := by
          simp [avgStep, hov]
        rw [e] at h ⊢
        exact ih _ h

/-- `stdev_batch` (aggregation.rs) state `[sum, values]`. -/
def stdevStep (s : Float × List Float) (v : V) : Float × List Float := (s.1 + v.num, s.2 ++ [v.num])
def stdevBatch (acc : Float × List Float) (xs : List V) := skipFold stdevStep acc xs

-- RUST graph/src/runtime/functions/aggregation.rs `finalize_stdev` [PROVEN] Agg.finalizeStdev: finalizeStdev_small (n<=1 -> 0.0), finalizeStdev_big (divisor n-1), stdev_empty
/-- `finalize_stdev` (aggregation.rs): `n ≤ 1` → `0.0` (C and openCypher). -/
def finalizeStdev (s : Float × List Float) : Float :=
  if s.2.length ≤ 1 then 0.0 else
    let mean := s.1 / Float.ofNat s.2.length
    Float.sqrt ((s.2.map (fun v => (v - mean) * (v - mean))).foldl (· + ·) 0.0
      / Float.ofNat (s.2.length - 1))

theorem stdev_empty : finalizeStdev (stdevBatch (0.0, []) []) = 0.0 := rfl

/-- `finalize_stdev` returns `0.0` for none or one value (aggregation.rs). -/
theorem finalizeStdev_small (s : Float × List Float) (h : s.2.length ≤ 1) : finalizeStdev s = 0.0 := by
  simp [finalizeStdev, h]

/-- Otherwise the sample divisor is `n - 1` and the mean `sum / n`. -/
theorem finalizeStdev_big (s : Float × List Float) (h : ¬ s.2.length ≤ 1) :
    finalizeStdev s =
      Float.sqrt ((s.2.map (fun v => (v - s.1 / Float.ofNat s.2.length) * (v - s.1 / Float.ofNat s.2.length))).foldl
        (· + ·) 0.0 / Float.ofNat (s.2.length - 1)) := by
  simp [finalizeStdev, h]

-- RUST graph/src/runtime/functions/aggregation.rs `finalize_stdevp` [PROVEN] Agg.finalizeStdevp: finalizeStdevp_empty, finalizeStdevp_nonempty (divisor n)
/-- `finalize_stdevp` (aggregation.rs): population variant, `n = 0` → `0.0`, divisor `n`. -/
def finalizeStdevp (s : Float × List Float) : Float :=
  if s.2.isEmpty then 0.0 else
    let mean := s.1 / Float.ofNat s.2.length
    Float.sqrt ((s.2.map (fun v => (v - mean) * (v - mean))).foldl (· + ·) 0.0
      / Float.ofNat s.2.length)

theorem finalizeStdevp_empty (sum : Float) : finalizeStdevp (sum, []) = 0.0 := rfl

theorem finalizeStdevp_nonempty (s : Float × List Float) (h : s.2.isEmpty = false) :
    finalizeStdevp s =
      Float.sqrt ((s.2.map (fun v => (v - s.1 / Float.ofNat s.2.length) * (v - s.1 / Float.ofNat s.2.length))).foldl
        (· + ·) 0.0 / Float.ofNat s.2.length) := by
  simp [finalizeStdevp, h]

/-- `percentile_batch` (aggregation.rs at 8621212fc) state
`[percentile, values]`. Since #3007 (1d3b029e1, closes #2980) the percentile
is stored only while `values` is still empty (aggregation.rs; the
scalar body, aggregation.rs, does the same), so the first non-null
row's percentile is the aggregate's, as in C (`agg_percentile.c`). -/
def pctStep (s : Float × List Float) (vp : V × Float) : Float × List Float :=
  if vp.1.isNull then s else (if s.2.isEmpty then vp.2 else s.1, s.2 ++ [vp.1.num])

-- RUST graph/src/runtime/functions/aggregation.rs `percentile_batch` [PROVEN] pctFold: pct_first_wins, pct_stable, pct_repro_first_row (W2-agg-4 fixed by #3007: first row's percentile, as C)
def pctFold (acc : Float × List Float) (xs : List (V × Float)) := xs.foldl pctStep acc

/-- Once a value has been collected the stored percentile never changes. -/
theorem pct_stable (q : Float) (l : List Float) (hl : l ≠ []) (xs : List (V × Float)) :
    (pctFold (q, l) xs).1 = q := by
  induction xs generalizing l with
  | nil => rfl
  | cons x xs ih =>
    simp only [pctFold, List.foldl] at *
    unfold pctStep
    by_cases hx : x.1.isNull
    · simp only [hx, ↓reduceIte]; exact ih l hl
    · have he : l.isEmpty = false := by cases l <;> simp_all
      simp only [hx, he, Bool.false_eq_true, ↓reduceIte]
      exact ih _ (by simp)

/-- **Fixed by #3007 (W2-agg-4)**: the stored percentile is the first non-null
row's. Leading null rows are skipped (they never reach the kernel's state), and
no later row can overwrite it. -/
theorem pct_first_wins (q : Float) (nulls : List (V × Float))
    (hn : ∀ x ∈ nulls, x.1.isNull = true) (v : V) (p : Float) (hv : v.isNull = false)
    (xs : List (V × Float)) :
    (pctFold (q, []) (nulls ++ (v, p) :: xs)).1 = p := by
  have hskip : pctFold (q, []) nulls = (q, []) := by
    induction nulls with
    | nil => rfl
    | cons y ys ih =>
      simp only [pctFold, List.foldl] at *
      have hy := hn y (by simp)
      simp only [pctStep, hy, ↓reduceIte]
      exact ih (fun x hx => hn x (by simp [hx]))
  simp only [pctFold, List.foldl_append] at *
  rw [hskip]
  simp only [List.foldl, pctStep, hv, Bool.false_eq_true, ↓reduceIte, List.isEmpty_nil,
    List.nil_append]
  exact pct_stable p [v.num] (by simp) xs

/-! #### The percentile is taken from the first row -/

/-- The `percentileDisc(x, x/10.0)` repro over x = 1..10: the percentile the
finalizer sees is row 1's on main (C's); the overwriting model gives row 10's. -/
def pctRow (k : Nat) : V × Float := (V.int k, Float.ofNat k / 10.0)
def pctRepro : List (V × Float) := [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map pctRow

theorem pct_repro_first_row :
    (pctFold (0.0, []) pctRepro).1 = Float.ofNat 1 / 10.0 :=
  pct_first_wins 0.0 [] (by simp) (V.int 1) _ rfl ([2, 3, 4, 5, 6, 7, 8, 9, 10].map pctRow)

/-! ### Batch homomorphisms for each concrete kernel -/

theorem count_hom (a : Int) (bs : List (List V)) :
    batchDriver countBatch a bs = rowDriver countBatch a bs.flatten :=
  vectorized_eq_rowwise countStep a bs
-- RUST graph/src/runtime/functions/aggregation.rs `sum_batch` [PROVEN] sum_hom (f64 accumulator: #eval of i64::MAX+1)
theorem sum_hom (a : Float) (bs : List (List V)) :
    batchDriver sumBatch a bs = rowDriver sumBatch a bs.flatten :=
  vectorized_eq_rowwise sumStep a bs
theorem collect_hom (a : List V) (bs : List (List V)) :
    batchDriver collectBatch a bs = rowDriver collectBatch a bs.flatten :=
  vectorized_eq_rowwise collectStep a bs

/-- `collect_batch` since #4471: the inputs pass `check_nesting`, then the non-null ones are
appended in order; else the nesting error. -/
theorem collectBatchE_spec (fits1 : V → Bool) (acc xs : List V) :
    collectBatchE fits1 acc xs =
      if xs.all fits1 then .ok (acc ++ xs.filter (fun v => !v.isNull))
      else .error valueNestingError := by
  simp only [collectBatchE, collectBatch_spec]

/-- `batchDriver` / `rowDriver` for a kernel that can fail (`?` in aggregate.rs). -/
def batchDriverE {S : Type} (kernel : S → List V → Except String S) (acc : S) :
    List (List V) → Except String S
  | [] => .ok acc
  | b :: bs => kernel acc b >>= fun a => batchDriverE kernel a bs
def rowDriverE {S : Type} (kernel : S → List V → Except String S) (acc : S) :
    List V → Except String S
  | [] => .ok acc
  | v :: vs => (if v.isNull then .ok acc else kernel acc [v]) >>= fun a => rowDriverE kernel a vs

theorem rowDriverE_collect (fits1 : V → Bool) (hn : fits1 .null = true) (a xs : List V) :
    rowDriverE (collectBatchE fits1) a xs =
      if xs.all fits1 then .ok (rowDriver collectBatch a xs) else .error valueNestingError := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih =>
    by_cases hnx : x.isNull = true
    · have : x = .null := by cases x <;> simp_all [V.isNull]
      subst this
      simp [rowDriverE, V.isNull, hn, ih, rowDriver, bind, Except.bind]
    · have hnx' : x.isNull = false := by simpa using hnx
      by_cases hx : fits1 x = true
      · simp [rowDriverE, hnx', hx, collectBatchE, ih, rowDriver, bind, Except.bind]
      · simp [rowDriverE, hnx', hx, collectBatchE, bind, Except.bind]

theorem batchDriverE_collect (fits1 : V → Bool) (a : List V) (bs : List (List V)) :
    batchDriverE (collectBatchE fits1) a bs =
      if bs.flatten.all fits1 then .ok (batchDriver collectBatch a bs)
      else .error valueNestingError := by
  induction bs generalizing a with
  | nil => rfl
  | cons b bs ih =>
    by_cases hb : b.all fits1 = true
    · simp only [batchDriverE, collectBatchE, hb, ite_true, bind, Except.bind, ih,
        List.flatten_cons, List.all_append, Bool.true_and, batchDriver, List.foldl_cons]
    · have hb' : b.all fits1 = false := by simpa using hb
      simp only [batchDriverE, collectBatchE, hb', bind, Except.bind, List.flatten_cons,
        List.all_append, Bool.false_and, Bool.false_eq_true, ite_false]

/-- `collect_hom` for #4471's `collect_batch`: one kernel call per batch and one per non-null
row give the same list, or both the nesting error. -/
theorem collectE_hom (fits1 : V → Bool) (hn : fits1 .null = true) (a : List V)
    (bs : List (List V)) :
    batchDriverE (collectBatchE fits1) a bs = rowDriverE (collectBatchE fits1) a bs.flatten := by
  rw [batchDriverE_collect, rowDriverE_collect fits1 hn, collect_hom]
theorem avg_hom (a : AvgS) (bs : List (List V)) :
    batchDriver avgBatch a bs = rowDriver avgBatch a bs.flatten :=
  vectorized_eq_rowwise avgStep a bs
-- RUST graph/src/runtime/functions/aggregation.rs `stdev_batch` [PROVEN] stdev_hom
theorem stdev_hom (a : Float × List Float) (bs : List (List V)) :
    batchDriver stdevBatch a bs = rowDriver stdevBatch a bs.flatten :=
  vectorized_eq_rowwise stdevStep a bs

theorem minmax_hom {α : Type} (c : Cmp α) (w : Ordering) (a : Option α)
    (bs : List (List (Option α))) :
    bs.foldl (mmBatch c w) a = mmBatch c w a bs.flatten := by
  induction bs generalizing a with
  | nil => rfl
  | cons b bs ih => simp [ih, mmBatch, List.foldl_append]

/-! ### Concrete checks mirroring live C-vs-Rust runs (both engines agree) -/

-- sum of two i64::MAX-ish ints is an f64 in both engines (C: AGG_SUM doubleval):
-- no integer overflow is possible, only precision loss.
#eval sumBatch 0.0 [.int 9223372036854775807, .int 1]           -- 9223372036854775808
-- avg overflow guard: [MAX, MAX] → MAX, [MAX, MAX, -MAX] → 5.99e307 (C: same)
#eval finalizeAvg (avgBatch avgInit [.flt 1.7976931348623157e308, .flt 1.7976931348623157e308])
#eval finalizeAvg (avgBatch avgInit
  [.flt 1.7976931348623157e308, .flt 1.7976931348623157e308, .flt (-1.7976931348623157e308)])
#eval finalizeAvg (avgBatch avgInit [])                         -- none
#eval finalizeStdev (stdevBatch (0.0, []) [.int 1, .int 2, .int 3, .int 4])  -- 1.29099…

end FalkorAggOps
