import FalkorAggOps.AggPlan
/-
Aggregate operator state: accumulator zeroing, `GroupKey` Eq/Hash,
`args_for`, `new` (graph/src/runtime/ops/aggregate.rs).
An environment is `Nat → Option Z` (slot ↦ bound value);
`Row::insert` = `upd`.
-/
namespace FalkorAggOps.AggPlan

variable {Z : Type}

abbrev Env (Z : Type) := Nat → Option Z
def upd (env : Env Z) (k : Nat) (z : Z) : Env Z := fun j => if j = k then some z else env j

-- The outermost aggregate calls of a tree, pre-order (no descent into an aggregate).
mutual
def outer : Ex Z → List (Fn Z × List (Ex Z))
  | .func f cs => if f.init.isSome then [(f, cs)] else outerL cs
  | .var _ | .const _ => []
  | .prop _ cs | .distinct cs | .other cs => outerL cs
def outerL : List (Ex Z) → List (Fn Z × List (Ex Z))
  | [] => []
  | e :: es => outer e ++ outerL es
end

/-! ## `set_agg_expr_zero` (aggregate.rs) — `none` = the `unreachable!()` / underflow panic -/

mutual
-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::set_agg_expr_zero` [PROVEN] setZero: setZero_eq, setZero_spec
def setZero : Ex Z → Env Z → Option (Env Z)
  | .func f cs, env =>
    match f.init with
    | some z => match cs.getLast? with
      | some (.var k) => some (upd env k z)
      | _ => none
    | none => setZeroL cs env
  | .var _, env | .const _, env => some env
  | .prop _ cs, env | .distinct cs, env | .other cs, env => setZeroL cs env
def setZeroL : List (Ex Z) → Env Z → Option (Env Z)
  | [], env => some env
  | e :: es, env => (setZero e env).bind (setZeroL es)
end

def stepZ (env : Env Z) (p : Fn Z × List (Ex Z)) : Option (Env Z) :=
  match p.1.init with
  | some z => match p.2.getLast? with
    | some (.var k) => some (upd env k z)
    | _ => none
  | none => none

mutual
theorem setZero_eq : ∀ (e : Ex Z) (env : Env Z), setZero e env = (outer e).foldlM stepZ env
  | .func f cs, env => by
      unfold setZero outer
      cases h : f.init with
      | some z => simp [stepZ, h]
      | none => simp [setZeroL_eq cs env]
  | .var _, _ => rfl
  | .const _, _ => rfl
  | .prop _ cs, env => by simp [setZero, outer, setZeroL_eq cs env]
  | .distinct cs, env => by simp [setZero, outer, setZeroL_eq cs env]
  | .other cs, env => by simp [setZero, outer, setZeroL_eq cs env]
theorem setZeroL_eq : ∀ (es : List (Ex Z)) (env : Env Z), setZeroL es env = (outerL es).foldlM stepZ env
  | [], _ => rfl
  | e :: es, env => by
      simp only [setZeroL, outerL, List.foldlM_append, setZero_eq e env]
      cases (outer e).foldlM stepZ env with
      | none => rfl
      | some env' => simp [setZeroL_eq es env']
end

/-- Every outermost aggregate call has its accumulator variable as last child. -/
def AccWF (l : List (Fn Z × List (Ex Z))) : Prop :=
  ∀ p ∈ l, ∃ k, p.2.getLast? = some (.var k)

theorem foldlM_stepZ_ok (l : List (Fn Z × List (Ex Z))) (env : Env Z) (hw : AccWF l)
    (hi : ∀ p ∈ l, p.1.init.isSome) : ∃ env', l.foldlM stepZ env = some env' := by
  induction l generalizing env with
  | nil => exact ⟨env, rfl⟩
  | cons p ps ih =>
    obtain ⟨k, hk⟩ := hw p (List.mem_cons_self ..)
    have hs := hi p (List.mem_cons_self ..)
    cases hz : p.1.init with
    | none => simp [hz] at hs
    | some z =>
      simp only [List.foldlM_cons, stepZ, hz, hk]
      exact ih _ (fun q hq => hw q (List.mem_cons_of_mem _ hq)) (fun q hq => hi q (List.mem_cons_of_mem _ hq))

mutual
theorem outer_agg : ∀ (e : Ex Z), ∀ p ∈ outer e, p.1.init.isSome
  | .func f cs => by
      unfold outer; split
      · rename_i h; intro p hp; simp at hp; subst hp; exact h
      · exact outerL_agg cs
  | .var _ => by simp [outer]
  | .const _ => by simp [outer]
  | .prop _ cs => by unfold outer; exact outerL_agg cs
  | .distinct cs => by unfold outer; exact outerL_agg cs
  | .other cs => by unfold outer; exact outerL_agg cs
theorem outerL_agg : ∀ (es : List (Ex Z)), ∀ p ∈ outerL es, p.1.init.isSome
  | [] => by simp [outerL]
  | e :: es => by
      intro p hp; simp only [outerL, List.mem_append] at hp
      rcases hp with hp | hp
      · exact outer_agg e p hp
      · exact outerL_agg es p hp
end

/-- **`set_agg_expr_zero`** writes `initial` into the accumulator slot of exactly the
outermost aggregate calls, in pre-order, and never panics on a well-formed plan. -/
theorem setZero_spec (e : Ex Z) (env : Env Z) (hw : AccWF (outer e)) :
    setZero e env = (outer e).foldlM stepZ env ∧ ∃ env', setZero e env = some env' := by
  rw [setZero_eq]
  exact ⟨rfl, foldlM_stepZ_ok _ env hw (outer_agg e)⟩

/-! ## `GroupKey` (aggregate.rs `eq`, `hash`) -/

-- RUST graph/src/runtime/ops/aggregate.rs `<GroupKey as PartialEq>::eq` [PROVEN] gkEq (veq = sort_cmp == Equal since #2917): gkEq_iff, Discharge.gkEq_spec (= GroupKey::eq on main), Discharge.veqMain_equiv (an equivalence on main)
/-- `GroupKey::eq` (aggregate.rs): same length and pairwise `veq`; on main (#2917
7fdf06a0e) `veq a b` is `a.sort_cmp(b) == Equal` (before: `Value::eq`). Instantiated in
`Discharge.lean`. -/
def gkEq (veq : Z → Z → Bool) : List Z → List Z → Bool
  | [], [] => true
  | a :: as, b :: bs => veq a b && gkEq veq as bs
  | _, _ => false

-- RUST graph/src/runtime/ops/aggregate.rs `<GroupKey as Hash>::hash` [PROVEN] gkHash: gkHash_consistent with hc discharged on main: Discharge.hc_main, Discharge.gk_hash_consistent_main (from proofs/value_order Main.main_hash_consistent)
/-- `for v in &self.0 { v.hash(state) }`. -/
def gkHash {S : Type} (hv : S → Z → S) (st : S) (vs : List Z) : S := vs.foldl hv st

theorem gkEq_iff (veq : Z → Z → Bool) (a b : List Z) :
    gkEq veq a b = true ↔ a.length = b.length ∧ ∀ i (h1 : i < a.length) (h2 : i < b.length),
      veq a[i] b[i] = true := by
  induction a generalizing b with
  | nil => cases b <;> simp [gkEq]
  | cons x xs ih =>
    cases b with
    | nil => simp [gkEq]
    | cons y ys =>
      simp only [gkEq, Bool.and_eq_true, ih, List.length_cons, Nat.add_right_cancel_iff]
      constructor
      · rintro ⟨hxy, hl, hall⟩
        refine ⟨hl, fun i h1 h2 => ?_⟩
        cases i with
        | zero => exact hxy
        | succ i => exact hall i (by simpa using h1) (by simpa using h2)
      · rintro ⟨hl, hall⟩
        exact ⟨hall 0 (by simp) (by simp), hl, fun i h1 h2 => hall (i + 1) (by simpa using h1) (by simpa using h2)⟩

/-- The `HashMap` contract: keys equal under `GroupKey::eq` hash equally, given that
`Value`'s `Hash` agrees with the element equality (hypothesis `hc`). Generic; on main the
hypothesis is discharged for `sort_cmp` in `Discharge.lean` (`hc_main`,
`gk_hash_consistent_main`). It was false for the pre-#2917 `Value::eq` (proofs/value_order
`hash_not_consistent_with_eq`). -/
theorem gkHash_consistent {S : Type} (veq : Z → Z → Bool) (hv : S → Z → S)
    (hc : ∀ s x y, veq x y = true → hv s x = hv s y) (st : S) (a b : List Z)
    (h : gkEq veq a b = true) : gkHash hv st a = gkHash hv st b := by
  induction a generalizing b st with
  | nil => cases b <;> simp_all [gkEq]
  | cons x xs ih =>
    cases b with
    | nil => simp [gkEq] at h
    | cons y ys =>
      simp only [gkEq, Bool.and_eq_true] at h
      simp only [gkHash, List.foldl_cons]
      rw [hc st x y h.1]
      exact ih _ ys h.2

/-! ## `VectorizableAgg::args_for` (aggregate.rs) -/

-- RUST graph/src/runtime/ops/aggregate.rs `VectorizableAgg::args_for` [PROVEN] argsFor: argsFor_spec
def argsFor (vt vd : List Z → Except String Unit) (value : Z) (extra : List Z) :
    Except String (List Z) := do
  let inputs := value :: extra
  vt inputs
  vd inputs
  pure inputs

/-- `[value] ++ extra_args`, type-checked first, then domain-checked (the guard that keeps
an out-of-range percentile from reaching the kernel). -/
theorem argsFor_spec (vt vd : List Z → Except String Unit) (v : Z) (extra : List Z) :
    argsFor vt vd v extra =
      (match vt (v :: extra) with
       | .error e => .error e
       | .ok () => match vd (v :: extra) with
         | .error e => .error e
         | .ok () => .ok (v :: extra)) := by
  unfold argsFor
  cases h1 : vt (v :: extra) <;> cases h2 : vd (v :: extra) <;>
    simp [h1, h2, bind, Except.bind, pure, Except.pure]

/-! ## `AggregateOp::new` (aggregate.rs) -/

structure AggSt (C E G A : Type) (Z : Type) where
  child : Option C
  defaultAcc : Option (Env Z)
  errors : List E
  groups : List G
  vectorized : Option A

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::new` [PROVEN] AggSt.new: aggNew_spec, foldlM_setZero
def AggSt.new {C E G A : Type} (child : C) (aggs : List (Ex Z)) : Option (AggSt C E G A Z) :=
  match aggs.foldlM (fun env t => setZero t env) (fun _ => none) with
  | some acc => some { child := some child, defaultAcc := some acc, errors := [], groups := [],
                       vectorized := none }
  | none => none

theorem foldlM_setZero (aggs : List (Ex Z)) (env : Env Z) :
    aggs.foldlM (fun env t => setZero t env) env = (outerL aggs).foldlM stepZ env := by
  rw [← setZeroL_eq]
  induction aggs generalizing env with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.foldlM_cons, setZeroL]
    cases setZero t env with
    | none => rfl
    | some e => exact ih e

/-- The built operator has not consumed its child, has no errors or groups, has not run the
analysis, and its default accumulator row is exactly the zeroing of every outermost aggregate
of every aggregation expression. -/
theorem aggNew_spec {C E G A : Type} (c : C) (aggs : List (Ex Z)) (s : AggSt C E G A Z)
    (h : AggSt.new c aggs = some s) :
    s.child = some c ∧ s.errors = [] ∧ s.groups = [] ∧ s.vectorized = none ∧
    s.defaultAcc = (outerL aggs).foldlM stepZ (fun _ => none) := by
  unfold AggSt.new at h
  have hfold := foldlM_setZero aggs (fun _ => none)
  split at h
  · rename_i acc hacc; cases h; rw [← hfold, hacc]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · cases h

end FalkorAggOps.AggPlan
