/-
# Rows, expressions and the Filter operator

Reference semantics shared by every pass model.
-/

namespace Falkor.Opt

structure Var where
  id : Nat
  scope : Nat
deriving DecidableEq, Repr

inductive Val where
  | null
  | bool (b : Bool)
  | int (i : Int)
  | str (s : String)
deriving DecidableEq, Repr

inductive Err where
  | divZero
  | typeMismatch
  /-- `Variable … not found` / `not a constant expression`: what the plan-time
  constant evaluator (`ExprEval::constant()`, no env, no runtime) returns for any
  non-constant leaf (eval.rs). -/
  | notFound
deriving DecidableEq, Repr

abbrev Row := List (Var × Val)

/-- First binding wins (a row built as `x ++ y` sees `x`'s columns first). -/
def Row.get (r : Row) (v : Var) : Val :=
  match r.find? (fun p => p.1 == v) with
  | some p => p.2
  | none => .null

def Row.binds (r : Row) (v : Var) : Prop := v ∈ r.map Prod.fst

inductive Expr where
  | lit (v : Val)
  | var (v : Var)
  | eq (a b : Expr)
  | neq (a b : Expr)
  | lt (a b : Expr)
  | gt (a b : Expr)
  | sub (a b : Expr)
  | div (a b : Expr)
  /-- one step of the `ExprIR::And` loop: `and a rest` -/
  | and (a b : Expr)
  /-- one step of the `ExprIR::Or` loop (dual of `and`): `or a rest` -/
  | or (a b : Expr)
  /-- `a ^ b` (`ExprIR::Pow`, eval.rs, since #2904) -/
  | pow (a b : Expr)
deriving Repr

-- RUST graph/src/planner/optimizer/push_filters_down.rs `routing_targets` [PROVEN] #4101 extraction of push_filters_down's child/vars/locked computation, unchanged: PushPlan.bv (branch_visible_variables, ids only), main_write_excluded, main_left_untouched (siblings of a writing branch locked); Passes.routesScoped_sound, id_only_routing_unsound
def Expr.vars : Expr → List Var
  | .lit _ => []
  | .var v => [v]
  | .eq a b | .neq a b | .lt a b | .gt a b | .sub a b | .div a b | .and a b | .or a b | .pow a b =>
    a.vars ++ b.vars

def cmpEq : Val → Val → Val
  | .null, _ | _, .null => .null
  | .int a, .int b => .bool (a == b)
  | .bool a, .bool b => .bool (a == b)
  | .str a, .str b => .bool (a == b)
  | _, _ => .bool false

def cmpLt : Val → Val → Val
  | .int a, .int b => .bool (decide (a < b))
  | .bool a, .bool b => .bool (!a && b)   -- `compare_value` (value.rs) orders Bool by `a.cmp(b)`: false < true
  | .str a, .str b => .bool (decide (a < b))
  | _, _ => .null   -- ComparedNull / Disjoint → NULL (eval.rs `Lt` arm)

def notV : Val → Val
  | .bool b => .bool (!b)
  | v => v

/-- The `ExprIR::And` step (eval.rs): evaluate left; `false` short-circuits,
an error propagates immediately (`?`), `null` is remembered, a non-boolean is a
type error. -/
def andStep (a : Except Err Val) (rest : Unit → Except Err Val) : Except Err Val :=
  match a with
  | .error e => .error e
  | .ok (.bool false) => .ok (.bool false)
  | .ok (.bool true) => rest ()
  | .ok .null =>
    match rest () with
    | .ok (.bool false) => .ok (.bool false)
    | .ok (.bool true) => .ok .null
    | .ok .null => .ok .null
    | .ok _ => .error .typeMismatch
    | .error e => .error e
  | .ok _ => .error .typeMismatch

/-- The `ExprIR::Or` step (eval.rs): `true` short-circuits, an error propagates, `false` continues,
`null` is remembered (`null OR true = true`, otherwise `null`), a non-boolean is a type error. -/
def orStep (a : Except Err Val) (rest : Unit → Except Err Val) : Except Err Val :=
  match a with
  | .error e => .error e
  | .ok (.bool true) => .ok (.bool true)
  | .ok (.bool false) => rest ()
  | .ok .null =>
    match rest () with
    | .ok (.bool true) => .ok (.bool true)
    | .ok (.bool false) => .ok .null
    | .ok .null => .ok .null
    | .ok _ => .error .typeMismatch
    | .error e => .error e
  | .ok _ => .error .typeMismatch

/-- `f64::powf` on two integers converted with `get_numeric`; the model has no
float values, so the result is left abstract. -/
instance : Inhabited Val := ⟨.null⟩

opaque powNum : Int → Int → Val

/-- `apply_pow` (math.rs, since #2904): a non-numeric non-null operand is a
type error (base checked first), a null operand gives null, else `powf`. -/
def powV : Val → Val → Except Err Val
  | .bool _, _ | .str _, _ => .error .typeMismatch
  | _, .bool _ | _, .str _ => .error .typeMismatch
  | .int i, .int j => .ok (powNum i j)
  | _, _ => .ok .null

/-- `Value - Value` on the modelled values. -/
def subV : Val → Val → Except Err Val
  | .int i, .int j => pure (.int (i - j))
  | .null, _ | _, .null => pure .null
  | _, _ => throw .typeMismatch

/-- `Value / Value` on the modelled values (integer division by zero errors). -/
def divV : Val → Val → Except Err Val
  | .int _, .int 0 => throw .divZero
  | .int i, .int j => pure (.int (i.tdiv j))
  | .null, _ | _, .null => pure .null
  | _, _ => throw .typeMismatch

def eval (r : Row) : Expr → Except Err Val
  | .lit v => .ok v
  | .var v => .ok (r.get v)
  | .eq a b => do let x ← eval r a; let y ← eval r b; pure (cmpEq x y)
  | .neq a b => do let x ← eval r a; let y ← eval r b; pure (notV (cmpEq x y))
  | .lt a b => do let x ← eval r a; let y ← eval r b; pure (cmpLt x y)
  | .gt a b => do let x ← eval r a; let y ← eval r b; pure (cmpLt y x)
  | .sub a b => do let x ← eval r a; let y ← eval r b; subV x y
  | .div a b => do let x ← eval r a; let y ← eval r b; divV x y
  | .and a b => andStep (eval r a) (fun _ => eval r b)
  | .or a b => orStep (eval r a) (fun _ => eval r b)
  | .pow a b => do let x ← eval r a; let y ← eval r b; powV x y

/-- n-ary AND: `And(c₁,…,cₙ)` — the loop over children, base `true`. -/
def andL : List Expr → Expr
  | [] => .lit (.bool true)
  | c :: cs => .and c (andL cs)

/-- The literal loop of eval.rs, for comparison with `andL`. -/
def andLoop (r : Row) : List Expr → Bool → Except Err Val
  | [], isNull => .ok (if isNull then .null else .bool true)
  | c :: cs, isNull =>
    match eval r c with
    | .error e => .error e
    | .ok (.bool false) => .ok (.bool false)
    | .ok (.bool true) => andLoop r cs isNull
    | .ok .null => andLoop r cs true
    | .ok _ => .error .typeMismatch

theorem andLoop_shape (r : Row) (cs : List Expr) (n : Bool) (v : Val)
    (h : andLoop r cs n = .ok v) : v = .null ∨ ∃ b, v = .bool b := by
  induction cs generalizing n with
  | nil => cases n <;> simp [andLoop] at h <;> subst h <;> simp
  | cons c cs ih =>
    simp only [andLoop] at h
    split at h
    · cases h
    · cases h; exact Or.inr ⟨false, rfl⟩
    · exact ih _ h
    · exact ih _ h
    · cases h

theorem andLoop_null_absorb (r : Row) (cs : List Expr) :
    andLoop r cs true =
      match andLoop r cs false with
      | .ok (.bool true) => .ok .null
      | x => x := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [andLoop]
    split
    · rfl
    · rfl
    · exact ih
    · rcases hs : andLoop r cs true with e | v
      · rfl
      · rcases andLoop_shape r cs true v hs with rfl | ⟨b, rfl⟩
        · rfl
        · cases b
          · rfl
          · rw [ih] at hs; split at hs <;> simp_all
    · rfl

/-- The fold `andL` is exactly the Rust loop. -/
theorem eval_andL (r : Row) (cs : List Expr) : eval r (andL cs) = andLoop r cs false := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [andL, eval, andStep, andLoop, ih]
    split
    · rfl
    · rfl
    · rfl
    · rw [andLoop_null_absorb]
      rcases hs : andLoop r cs false with e | v
      · rfl
      · rcases andLoop_shape r cs false v hs with rfl | ⟨b, rfl⟩
        · rfl
        · cases b <;> rfl
    · rfl

/-- FilterOp per-row verdict (filter.rs): `true` keeps, `false`/`null`
drop, anything else is "expected Boolean". -/
def passes (p : Expr) (r : Row) : Except Err Bool :=
  match eval r p with
  | .ok (.bool b) => .ok b
  | .ok .null => .ok false
  | .ok _ => .error .typeMismatch
  | .error e => .error e

def filterRows (p : Expr) : List Row → Except Err (List Row)
  | [] => .ok []
  | r :: rs => do
      let k ← passes p r
      let rest ← filterRows p rs
      pure (if k then r :: rest else rest)

/-- Outcome equivalence: same rows, or both fail (error message may differ). -/
def Same {α} : Except Err α → Except Err α → Prop
  | .ok a, .ok b => a = b
  | .error _, .error _ => True
  | _, _ => False

/-- `p` never errors on the given rows. -/
def NoErr (p : Expr) (xs : List Row) : Prop := ∀ r ∈ xs, ∃ b, passes p r = .ok b

def passB (p : Expr) (r : Row) : Bool :=
  match passes p r with
  | .ok b => b
  | .error _ => false

theorem filterRows_noErr (p : Expr) (xs : List Row) (h : NoErr p xs) :
    filterRows p xs = .ok (xs.filter (passB p)) := by
  induction xs with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨b, hb⟩ := h r (by simp)
    have ih' := ih (fun r' hr' => h r' (by simp [hr']))
    simp only [filterRows, hb, ih', List.filter, passB]
    cases b <;> rfl

/-! ## Expressions read only their variables -/

theorem eval_congr (e : Expr) (r₁ r₂ : Row) (h : ∀ v ∈ e.vars, r₁.get v = r₂.get v) :
    eval r₁ e = eval r₂ e := by
  induction e with
  | lit => rfl
  | var v => simp [eval, h v (by simp [Expr.vars])]
  | eq a b iha ihb | neq a b iha ihb | lt a b iha ihb | gt a b iha ihb
  | sub a b iha ihb | div a b iha ihb | and a b iha ihb | or a b iha ihb | pow a b iha ihb =>
    simp only [Expr.vars, List.mem_append] at h
    simp only [eval]
    rw [iha (fun v hv => h v (Or.inl hv)), ihb (fun v hv => h v (Or.inr hv))]

theorem get_append_left (x y : Row) (v : Var) (h : x.binds v) : (x ++ y).get v = x.get v := by
  unfold Row.get
  rw [List.find?_append]
  have : (x.find? fun p => p.1 == v).isSome := by
    rw [List.find?_isSome]
    simp only [Row.binds, List.mem_map] at h
    obtain ⟨p, hp, rfl⟩ := h
    exact ⟨p, hp, by simp⟩
  cases hx : x.find? (fun p => p.1 == v) with
  | none => simp [hx] at this
  | some p => simp

theorem get_append_right (x y : Row) (v : Var) (h : ¬ x.binds v) : (x ++ y).get v = y.get v := by
  unfold Row.get
  rw [List.find?_append]
  have : x.find? (fun p => p.1 == v) = none := by
    rw [List.find?_eq_none]
    intro p hp hpv
    apply h
    simp only [Row.binds, List.mem_map]
    exact ⟨p, hp, by simpa using hpv⟩
  simp [this]

/-! ## Relational operators -/

def cp (xs ys : List Row) : List Row := xs.flatMap (fun x => ys.map (fun y => x ++ y))

/-- A per-row expanding operator that keeps the input columns in front. -/
def extend (g : Row → List Row) (xs : List Row) : List Row :=
  xs.flatMap (fun x => (g x).map (fun e => x ++ e))

/-- Every variable `p` reads is bound in every row of `xs`. -/
def Covers (p : Expr) (xs : List Row) : Prop := ∀ x ∈ xs, ∀ v ∈ p.vars, x.binds v

theorem passB_append_left (p : Expr) (x y : Row) (h : ∀ v ∈ p.vars, x.binds v) :
    passB p (x ++ y) = passB p x := by
  unfold passB passes
  rw [eval_congr p (x ++ y) x (fun v hv => get_append_left x y v (h v hv))]

theorem passB_append_right (p : Expr) (x y : Row) (h : ∀ v ∈ p.vars, ¬ x.binds v) :
    passB p (x ++ y) = passB p y := by
  unfold passB passes
  rw [eval_congr p (x ++ y) y (fun v hv => get_append_right x y v (h v hv))]

-- RUST graph/src/planner/optimizer/push_filters_down.rs `Optimizer::push_conjuncts_down` [PROVEN] the pre-#4101 push_filters_down loop, unchanged: Basic.push_cp_left, push_cp_right, push_extend, push_sort_perm, merge_rust_same, merge_child_first_row; Passes.limit_skip_not_excluded, id_only_routing_unsound; PushPlan.main_left_untouched, main_write_excluded, fixed3352_plan; Pr2845.fixed_keeps_filter, main_sub_fixed; AndOf.flat_passes
-- RUST graph/src/planner/optimizer/push_filters_down.rs `rebuild_with_cp_split` [PROVEN] Basic.push_cp_left/right (CP associativity/regrouping of branches as the same identity); #3335 rebuilds the filter with ExprIR::and_of: AndOf.flat_passes (same Filter verdict, errors included), flat_eval
/-- **push_filters_down, CP left child**: a conjunct covered by the left branch
may be evaluated below the product. -/
theorem push_cp_left (p : Expr) (xs ys : List Row) (hc : Covers p xs) :
    (cp xs ys).filter (passB p) = cp (xs.filter (passB p)) ys := by
  unfold cp
  rw [List.filter_flatMap]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.filter_cons]
    rw [ih (fun x' hx' => hc x' (by simp [hx']))]
    have hx : ∀ y, passB p (x ++ y) = passB p x :=
      fun y => passB_append_left p x y (hc x (by simp))
    cases h : passB p x
    · simp [List.filter_map, hx, h, Function.comp_def]
    · simp [hx, h, List.filter_eq_self.mpr]

/-- **push_filters_down, CP right child**: needs the other branch not to bind
any variable the conjunct reads (rows of distinct branches are disjoint). -/
theorem push_cp_right (p : Expr) (xs ys : List Row)
    (hdis : ∀ x ∈ xs, ∀ v ∈ p.vars, ¬ x.binds v) :
    (cp xs ys).filter (passB p) = cp xs (ys.filter (passB p)) := by
  unfold cp
  rw [List.filter_flatMap]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons]
    rw [ih (fun x' hx' => hdis x' (by simp [hx']))]
    congr 1
    rw [List.filter_map]
    congr 1
    apply List.filter_congr
    intro y _
    simp [passB_append_right p x y (hdis x (by simp))]

/-- **push_filters_down through a per-row operator** (Unwind, CondTraverse,
Apply, ProcedureCall …): conjunct covered by the input. -/
theorem push_extend (p : Expr) (g : Row → List Row) (xs : List Row) (hc : Covers p xs) :
    (extend g xs).filter (passB p) = extend g (xs.filter (passB p)) := by
  unfold extend
  rw [List.filter_flatMap]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.filter_cons]
    rw [ih (fun x' hx' => hc x' (by simp [hx']))]
    have hx : ∀ y, passB p (x ++ y) = passB p x :=
      fun y => passB_append_left p x y (hc x (by simp))
    cases h : passB p x
    · simp [List.filter_map, hx, h, Function.comp_def]
    · simp [hx, h, List.filter_eq_self.mpr]

/-- Pushing below `Sort` keeps the multiset … -/
theorem push_sort_perm (p : Expr) (le : Row → Row → Bool) (xs : List Row) :
    ((xs.mergeSort le).filter (passB p)).Perm ((xs.filter (passB p)).mergeSort le) :=
  ((List.mergeSort_perm xs le).filter _).trans (List.mergeSort_perm _ le).symm

/-- … and both sides are sorted, so ORDER BY is still honoured. -/
theorem push_sort_sorted (p : Expr) (le : Row → Row → Bool)
    (trans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (total : ∀ a b, (le a b || le b a) = true) (xs : List Row) :
    ((xs.mergeSort le).filter (passB p)).Pairwise (fun a b => le a b = true) ∧
    ((xs.filter (passB p)).mergeSort le).Pairwise (fun a b => le a b = true) :=
  ⟨(List.pairwise_mergeSort trans total xs).filter _, List.pairwise_mergeSort trans total _⟩

/-- `Limit` commutes with a filter only when the verdict is constant over the
limited stream (the Apply-argument case: every conjunct reads only variables
the enclosing Apply fixed for this invocation). -/
theorem push_limit_const (p : Expr) (n : Nat) (xs : List Row) (b : Bool)
    (hconst : ∀ x ∈ xs, passB p x = b) :
    (xs.take n).filter (passB p) = (xs.filter (passB p)).take n := by
  have h1 : xs.filter (passB p) = if b then xs else [] := by
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]; rw [List.filter_eq_nil_iff]; intro x hx; simp [hconst x hx]
    · simp only [↓reduceIte]; rw [List.filter_eq_self]; intro x hx; simp [hconst x hx]
  have h2 : (xs.take n).filter (passB p) = if b then xs.take n else [] := by
    have hc : ∀ x ∈ xs.take n, passB p x = b := fun x hx => hconst x (List.mem_of_mem_take hx)
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]; rw [List.filter_eq_nil_iff]; intro x hx; simp [hc x hx]
    · simp only [↓reduceIte]; rw [List.filter_eq_self]; intro x hx; simp [hc x hx]
  rw [h1, h2]; cases b <;> simp

/-! ### Counterexamples: LIMIT / SKIP are not transparent (push_filters_down.rs
does not exclude them). -/

def vN : Var := ⟨0, 0⟩
def rowV (i : Int) : Row := [(vN, .int i)]
def gt1 : Expr := .gt (.var vN) (.lit (.int 1))

/-- `WITH n ORDER BY n.v LIMIT 2 MATCH (m) WHERE n.v > 1`: filter-after-limit keeps
one row, filter-before-limit keeps two. -/
theorem limit_not_transparent :
    ([rowV 1, rowV 2, rowV 3].take 2).filter (passB gt1) ≠
    ([rowV 1, rowV 2, rowV 3].filter (passB gt1)).take 2 := by decide

theorem skip_not_transparent :
    ([rowV 1, rowV 5].drop 1).filter (passB (.eq (.var vN) (.lit (.int 5)))) ≠
    ([rowV 1, rowV 5].filter (passB (.eq (.var vN) (.lit (.int 5))))).drop 1 := by decide

/-! ## Filter merging (push_filters_down.rs)

Stacked `Filter(outer p) → Filter(inner q)` is merged into one `AND`. The Rust code lists the *child* (inner) conjuncts first
(`for f in [&child_filter, &filter]`, since #3006): `mergeRust`.
-/

def stacked (p q : Expr) (xs : List Row) : Except Err (List Row) :=
  filterRows q xs >>= filterRows p

/-- The two orders give different outcomes on a concrete row: the query
`MATCH (n) WHERE n.v <> 1 MATCH (m) WHERE 1/(n.v-1) = 0`. HISTORICAL (pre-#3006): Rust then merged
outer-first to `AND(1/(n.v-1)=0, n.v<>1)` and failed with division by zero, while C returned rows.
Rust now merges child-first (`mergeRust`, `merge_rust_fixed_example`) and no longer fails here;
the theorem keeps only the order-sensitivity of the two `AND` spellings. -/
def qInner : Expr := .neq (.var vN) (.lit (.int 1))
def pOuter : Expr := .eq (.div (.lit (.int 1)) (.sub (.var vN) (.lit (.int 1)))) (.lit (.int 0))

theorem merge_order_rust_errors :
    stacked pOuter qInner [rowV 1, rowV 3] = .ok [rowV 3] ∧
    filterRows (.and pOuter qInner) [rowV 1, rowV 3] = .error .divZero ∧
    filterRows (.and qInner pOuter) [rowV 1, rowV 3] = .ok [rowV 3] := ⟨rfl, rfl, rfl⟩

/-- Per-row agreement of stacked vs child-first AND when the inner verdict is a
proper boolean (not NULL). -/
theorem merge_child_first_row (p q : Expr) (r : Row) (b : Bool) (hq : eval r q = .ok (.bool b)) :
    (do let k ← passes q r; if k then passes p r else pure false) = passes (.and q p) r := by
  unfold passes
  simp only [eval, hq, andStep]
  cases b
  · rfl
  · simp only [bind, Except.bind]
    split <;> simp_all

/-- The merged filter built by push_filters_down.rs since #3006: the child's
conjuncts, then the outer ones (`and_of` flattening is `AndOf.flat_passes`). -/
def mergeRust (p q : Expr) : Expr := .and q p

/-- #3006 on the counterexample of `merge_order_rust_errors`: the merged filter now
returns what the stacked filters return. -/
theorem merge_rust_fixed_example :
    filterRows (mergeRust pOuter qInner) [rowV 1, rowV 3] = stacked pOuter qInner [rowV 1, rowV 3] :=
  rfl

/-- #3006: on rows where the inner (child) filter yields a boolean, the merged
filter has the stacked outcome (same rows, or both fail). -/
theorem merge_rust_same (p q : Expr) (xs : List Row)
    (hq : ∀ r ∈ xs, ∃ b, eval r q = .ok (.bool b)) :
    Same (stacked p q xs) (filterRows (mergeRust p q) xs) := by
  induction xs with
  | nil => simp [stacked, filterRows, Same, bind, Except.bind]
  | cons r rs ih =>
    have ih := ih (fun r' h' => hq r' (by simp [h']))
    obtain ⟨b, hb⟩ := hq r (by simp)
    have hm := merge_child_first_row p q r b hb
    simp only [mergeRust] at ih ⊢
    have hpq : passes q r = .ok b := by simp [passes, hb]
    rw [hpq] at hm
    cases b with
    | false =>
      have hm' : passes (.and q p) r = .ok false := hm.symm
      simp only [stacked, filterRows, hpq, hm', bind, Except.bind, pure, Except.pure] at ih ⊢
      cases h1 : filterRows q rs <;> cases h2 : filterRows (.and q p) rs <;>
        simp_all [Same]
    | true =>
      have hm' : passes (.and q p) r = passes p r := by
        rw [← hm]; simp [bind, Except.bind]
      simp only [stacked, filterRows, hpq, hm', bind, Except.bind, pure, Except.pure] at ih ⊢
      cases hp : passes p r <;> cases h1 : filterRows q rs <;>
        cases h2 : filterRows (.and q p) rs <;> simp_all [Same, filterRows] <;>
        (rename_i a _ _; cases h3 : filterRows p a <;> simp_all [bind, Except.bind, Functor.map, Except.map])

/-! ## eliminate_true_filters -/

-- RUST graph/src/planner/optimizer/eliminate_true_filters.rs `Optimizer::eliminate_true_filters` [PROVEN] Basic.filter_true, filter_and_single; ConstEval.constTrue_filter (whole filter), andLoop_drop_constTrue (conjuncts; andLoop_drop_true with htrue discharged by constEval_sound since #2904); #3335 rebuilds the filter with ExprIR::and_of: AndOf.flat_passes (same Filter verdict, errors included), flat_eval
theorem filter_true (xs : List Row) : filterRows (.lit (.bool true)) xs = .ok xs := by
  induction xs with
  | nil => rfl
  | cons r rs ih => simp [filterRows, passes, eval, ih, bind, Except.bind, pure, Except.pure]

/-- Dropping conjuncts that evaluate to `true` on the row leaves the AND loop's
result unchanged (eliminate_true_filters.rs). -/
theorem andLoop_drop_true (r : Row) (keep : Expr → Bool) (cs : List Expr)
    (htrue : ∀ c ∈ cs, keep c = false → eval r c = .ok (.bool true)) (n : Bool) :
    andLoop r (cs.filter keep) n = andLoop r cs n := by
  induction cs generalizing n with
  | nil => rfl
  | cons c cs ih =>
    have ih' := fun n => ih (fun c' hc' hk => htrue c' (by simp [hc']) hk) n
    cases hk : keep c
    · simp [List.filter, hk, andLoop, htrue c (by simp) hk, ih']
    · simp only [List.filter, hk, andLoop]
      split <;> (try rfl) <;> exact ih' _

/-- `remaining.len() == 1`: `Filter(c)` for `Filter(AND(c))`. -/
theorem passes_and_single (c : Expr) (r : Row) :
    passes (andL [c]) r = passes c r := by
  unfold passes
  simp only [andL, eval]
  rcases eval r c with e | (_ | b | i | s) <;> (try cases b) <;> rfl

theorem filter_and_single (c : Expr) (xs : List Row) :
    filterRows (andL [c]) xs = filterRows c xs := by
  induction xs with
  | nil => rfl
  | cons r rs ih => simp only [filterRows, passes_and_single, ih]

/-- Whole-filter removal is sound when the filter is `true` on every row. Since
#2904, `ConstEval.constEval_sound` derives that hypothesis from the plan-time
constant evaluator's verdict (before #2904 it was false for `^`, issue #2902). -/
theorem eliminate_whole_filter (c : Expr) (xs : List Row)
    (hconst : ∀ r, eval r c = .ok (.bool true)) : filterRows c xs = .ok xs := by
  induction xs with
  | nil => rfl
  | cons r rs ih =>
    simp [filterRows, passes, hconst r, ih, bind, Except.bind, pure, Except.pure]

end Falkor.Opt
