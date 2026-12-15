import FalkorOptimizer.AndOf
/-
# Implied restrictions of a disjunction (push_filters_down.rs, #4101)

`add_implied_restrictions` appends to a Filter, for each input beneath it and each `OR`
conjunct, what the `OR` implies for that input alone (`implied_restriction`): from every
disjunct the conjuncts that cannot fail (`cannot_fail`) and read only the input's variables.
`push_conjuncts_down` then moves the new conjunct like any other.

* `cannotFail_ok`: a conjunct `cannot_fail` accepts evaluates to a Boolean or null, never an error.
* `implied_total`: so does the restriction.
* `implied_holds`: when the disjunction is true, the restriction is true.
* `implied_reads`: the restriction reads only the input's variables (by id, as Rust compares them).
* `restrict_same` / `add_implied_sound` (headline): appending the restrictions to the Filter's
  conjuncts never changes its verdict on a row, errors included. Pushing a conjunct down is then
  `Basic.push_cp_left`/`push_cp_right`/`push_extend`.
* `div_not_kept`: a conjunct that can fail (`1 / n.v = 0`) is not kept, since the restriction also
  runs on rows the disjunction never sees.

Modelled: a disjunct is its list of conjuncts (an `And`'s children, or the disjunct alone);
values are those of `Basic` (no paths, so `cannot_fail`'s path exclusion and its node/edge
property check are vacuous here; properties are variables). Not modelled: which inputs get a
restriction (`routing_targets`, the `Skip`/`Limit` and joined-`CartesianProduct` exclusions) and
`IN` lists and parameters (not in `Expr`).
-/
namespace Falkor.Opt.Implied
open Falkor.Opt Falkor.Opt.AndOf

/-- `Ok(Bool)` or `Ok(Null)`. -/
def BN (x : Except Err Val) : Prop := x = .ok .null ∨ ∃ b, x = .ok (.bool b)

/-- The operands `cannot_fail` accepts under a comparison: literals, variables and comparisons. -/
def operand : Expr → Bool
  | .lit _ | .var _ => true
  | .eq a b | .neq a b | .lt a b | .gt a b => operand a && operand b
  | _ => false

-- RUST graph/src/planner/optimizer/push_filters_down.rs `cannot_fail` [PROVEN] Implied.cannotFail (comparisons of literals/variables/comparisons under AND and OR): cannotFail_ok (Bool or null, never an error), orStep_bn, cannotFail_or, div_not_kept; IN-list, parameters, NOT, Le/Ge, property and path typing not in Expr; a comparison over an AND/OR operand (accepted by Rust) is rejected, the safe side
/-- `cannot_fail` (push_filters_down.rs): a comparison of operands, or an `AND` / `OR` of such. -/
def cannotFail : Expr → Bool
  | .eq a b | .neq a b | .lt a b | .gt a b => operand a && operand b
  | .and a b | .or a b => cannotFail a && cannotFail b
  | _ => false

theorem operand_ok (r : Row) : ∀ e : Expr, operand e = true → ∃ v, eval r e = .ok v
  | .lit v, _ => ⟨v, rfl⟩
  | .var v, _ => ⟨_, rfl⟩
  | .eq a b, h | .neq a b, h | .lt a b, h | .gt a b, h => by
    simp only [operand, Bool.and_eq_true] at h
    obtain ⟨x, hx⟩ := operand_ok r a h.1
    obtain ⟨y, hy⟩ := operand_ok r b h.2
    exact ⟨_, by simp only [eval, hx, hy]; rfl⟩

theorem cmpEq_bn (x y : Val) : cmpEq x y = .null ∨ ∃ b, cmpEq x y = .bool b := by
  cases x <;> cases y <;> simp [cmpEq]

theorem cmpLt_bn (x y : Val) : cmpLt x y = .null ∨ ∃ b, cmpLt x y = .bool b := by
  cases x <;> cases y <;> simp [cmpLt]

theorem andStep_bn (a b : Except Err Val) (ha : BN a) (hb : BN b) : BN (andStep a (fun _ => b)) := by
  rcases ha with rfl | ⟨x, rfl⟩ <;> rcases hb with rfl | ⟨y, rfl⟩ <;>
    (try cases x) <;> (try cases y) <;> simp [andStep, BN]

theorem orStep_bn (a b : Except Err Val) (ha : BN a) (hb : BN b) : BN (orStep a (fun _ => b)) := by
  rcases ha with rfl | ⟨x, rfl⟩ <;> rcases hb with rfl | ⟨y, rfl⟩ <;>
    (try cases x) <;> (try cases y) <;> simp [orStep, BN]

/-- **PROVEN**: a conjunct `cannot_fail` accepts evaluates to a Boolean or null on every row. -/
theorem cannotFail_ok (r : Row) : ∀ e : Expr, cannotFail e = true → BN (eval r e)
  | .eq a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    obtain ⟨x, hx⟩ := operand_ok r a h.1
    obtain ⟨y, hy⟩ := operand_ok r b h.2
    simp only [eval, hx, hy, bind, Except.bind, pure, Except.pure, BN]
    rcases cmpEq_bn x y with h | ⟨c, h⟩ <;> rw [h] <;> simp
  | .neq a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    obtain ⟨x, hx⟩ := operand_ok r a h.1
    obtain ⟨y, hy⟩ := operand_ok r b h.2
    simp only [eval, hx, hy, bind, Except.bind, pure, Except.pure, BN]
    rcases cmpEq_bn x y with h | ⟨c, h⟩ <;> rw [h] <;> simp [notV]
  | .lt a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    obtain ⟨x, hx⟩ := operand_ok r a h.1
    obtain ⟨y, hy⟩ := operand_ok r b h.2
    simp only [eval, hx, hy, bind, Except.bind, pure, Except.pure, BN]
    rcases cmpLt_bn x y with h | ⟨c, h⟩ <;> rw [h] <;> simp
  | .gt a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    obtain ⟨x, hx⟩ := operand_ok r a h.1
    obtain ⟨y, hy⟩ := operand_ok r b h.2
    simp only [eval, hx, hy, bind, Except.bind, pure, Except.pure, BN]
    rcases cmpLt_bn y x with h | ⟨c, h⟩ <;> rw [h] <;> simp
  | .and a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    exact andStep_bn _ _ (cannotFail_ok r a h.1) (cannotFail_ok r b h.2)
  | .or a b, h => by
    simp only [cannotFail, Bool.and_eq_true] at h
    exact orStep_bn _ _ (cannotFail_ok r a h.1) (cannotFail_ok r b h.2)

/-! ## Disjunctions and their restrictions -/

/-- A disjunct, as its conjuncts: one conjunct is the disjunct itself, more are an `And`
(`ExprIR::and_of` builds the same, `AndOf.flat_eval`). -/
def dval (r : Row) : List Expr → Except Err Val
  | [c] => eval r c
  | d => scL false (d.map (eval r)) false

/-- The `OR` loop over the disjuncts (eval.rs). -/
def dis (r : Row) (D : List (List Expr)) : Except Err Val := scL true (D.map (dval r)) false

/-- `ExprIR::or_of` of the restricted disjuncts: one is itself, more are an `Or`. -/
def rval (r : Row) (K : List (List Expr)) : Except Err Val :=
  match K with
  | [k] => dval r k
  | _ => scL true (K.map (dval r)) false

/-- `reads_only_vars`: every variable read has its id among the input's (ids only, as Rust). -/
def readsOnly (V : List Nat) (e : Expr) : Bool := e.vars.all (fun v => V.contains v.id)

/-- What one disjunct keeps. -/
def kept (V : List Nat) (d : List Expr) : List Expr :=
  d.filter (fun c => cannotFail c && readsOnly V c)

-- RUST graph/src/planner/optimizer/push_filters_down.rs `Optimizer::implied_restriction` [PROVEN] Implied.implied (kept conjuncts per disjunct, None when one keeps nothing): implied_holds (true where the OR is), implied_total (never fails), implied_reads (reads only the input's ids)
/-- `implied_restriction`: nothing when some disjunct keeps nothing. -/
def implied (V : List Nat) (D : List (List Expr)) : Option (List (List Expr)) :=
  if D.all (fun d => !(kept V d).isEmpty) then some (D.map (kept V)) else none

theorem scL_bn (sc : Bool) : ∀ (l : List (Except Err Val)) (n : Bool), (∀ x ∈ l, BN x) →
    BN (scL sc l n)
  | [], n, _ => by cases n <;> simp [scL, BN]
  | x :: l, n, h => by
    rcases h x (by simp) with rfl | ⟨b, rfl⟩
    · exact scL_bn sc l true (fun y hy => h y (by simp [hy]))
    · simp only [scL]
      split
      · exact Or.inr ⟨_, rfl⟩
      · exact scL_bn sc l n (fun y hy => h y (by simp [hy]))

theorem dval_bn (r : Row) (d : List Expr) (h : ∀ c ∈ d, cannotFail c = true) : BN (dval r d) := by
  match d, h with
  | [c], h => exact cannotFail_ok r c (h c (by simp))
  | [], _ => exact scL_bn _ _ _ (by simp)
  | _ :: _ :: _, h =>
    exact scL_bn _ _ _ (fun x hx => by
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
      exact cannotFail_ok r c (h c hc))

theorem kept_cannotFail (V : List Nat) (d : List Expr) : ∀ c ∈ kept V d, cannotFail c = true := by
  intro c hc
  simp only [kept, List.mem_filter, Bool.and_eq_true] at hc
  exact hc.2.1

/-- **PROVEN**: the restriction never fails: it is a Boolean or null on every row. -/
theorem implied_total (r : Row) (V : List Nat) (D K : List (List Expr)) (h : implied V D = some K) :
    BN (rval r K) := by
  simp only [implied] at h
  split at h
  · cases h
    have hk : ∀ k ∈ D.map (kept V), BN (dval r k) := by
      intro k hk
      obtain ⟨d, -, rfl⟩ := List.mem_map.mp hk
      exact dval_bn r _ (kept_cannotFail V d)
    unfold rval
    split
    · next k hK => exact hk k (by rw [hK]; simp)
    · exact scL_bn _ _ _ (fun x hx => by
        obtain ⟨k, hk', rfl⟩ := List.mem_map.mp hx
        exact hk k hk')
  · cases h

/-- **PROVEN**: the restriction reads only the input's variables. -/
theorem implied_reads (V : List Nat) (D K : List (List Expr)) (h : implied V D = some K) :
    ∀ k ∈ K, ∀ c ∈ k, ∀ v ∈ c.vars, v.id ∈ V := by
  simp only [implied] at h
  split at h
  · cases h
    intro k hk c hc v hv
    obtain ⟨d, -, rfl⟩ := List.mem_map.mp hk
    simp only [kept, List.mem_filter, Bool.and_eq_true, readsOnly, List.all_eq_true,
      List.contains_iff_mem] at hc
    exact hc.2.2 v hv
  · cases h

theorem scL_false_null_ne (l : List (Except Err Val)) : scL false l true ≠ .ok (.bool true) := by
  induction l with
  | nil => simp [scL]
  | cons x l ih =>
    rcases x with e | (_ | b | i | s) <;> simp only [scL] <;> try simp
    · exact ih
    · cases b <;> simp [ih]

theorem scL_false_true_inv : ∀ (l : List (Except Err Val)),
    scL false l false = .ok (.bool true) → ∀ x ∈ l, x = .ok (.bool true)
  | [], _ => by simp
  | x :: l, h => by
    rcases x with e | (_ | b | i | s) <;> simp only [scL] at h
    · cases h
    · exact absurd h (scL_false_null_ne l)
    · cases b
      · simp at h
      · simp only [Bool.true_eq_false, ite_false] at h
        intro y hy
        rcases List.mem_cons.mp hy with rfl | hy
        · rfl
        · exact scL_false_true_inv l h y hy
    · cases h
    · cases h

theorem scL_false_all_true : ∀ (l : List (Except Err Val)),
    (∀ x ∈ l, x = .ok (.bool true)) → scL false l false = .ok (.bool true)
  | [], _ => rfl
  | x :: l, h => by
    rw [h x (by simp)]
    simp only [scL, Bool.true_eq_false, ite_false]
    exact scL_false_all_true l (fun y hy => h y (by simp [hy]))

theorem scL_true_true_inv : ∀ (l : List (Except Err Val)) (n : Bool),
    scL true l n = .ok (.bool true) → .ok (.bool true) ∈ l
  | [], n, h => by cases n <;> simp [scL] at h
  | x :: l, n, h => by
    rcases x with e | (_ | b | i | s) <;> simp only [scL] at h
    · cases h
    · exact List.mem_cons_of_mem _ (scL_true_true_inv l true h)
    · cases b
      · simp only [Bool.false_eq_true, ite_false] at h
        exact List.mem_cons_of_mem _ (scL_true_true_inv l n h)
      · simp
    · cases h
    · cases h

theorem scL_true_of_mem : ∀ (l : List (Except Err Val)) (n : Bool), (∀ x ∈ l, BN x) →
    .ok (.bool true) ∈ l → scL true l n = .ok (.bool true)
  | [], _, _, h => by simp at h
  | x :: l, n, hb, h => by
    rcases List.mem_cons.mp h with rfl | hl
    · simp [scL]
    · have hb' : ∀ y ∈ l, BN y := fun y hy => hb y (by simp [hy])
      rcases hb x (by simp) with rfl | ⟨b, rfl⟩
      · exact scL_true_of_mem l true hb' hl
      · simp only [scL]
        split
        · simp_all
        · exact scL_true_of_mem l n hb' hl

theorem dval_true_inv (r : Row) (d : List Expr) (h : dval r d = .ok (.bool true)) :
    ∀ c ∈ d, eval r c = .ok (.bool true) := by
  match d, h with
  | [c], h => intro c' hc; simp at hc; subst hc; exact h
  | [], _ => simp
  | c1 :: c2 :: cs, h =>
    intro c hc
    exact scL_false_true_inv _ h _ (List.mem_map.mpr ⟨c, hc, rfl⟩)

theorem dval_true_of (r : Row) (d : List Expr) (h : ∀ c ∈ d, eval r c = .ok (.bool true)) :
    dval r d = .ok (.bool true) := by
  match d, h with
  | [c], h => exact h c (by simp)
  | [], _ => rfl
  | c1 :: c2 :: cs, h =>
    exact scL_false_all_true _ (fun x hx => by
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
      exact h c hc)

/-- **PROVEN**: on a row where the disjunction is true, the restriction is true. -/
theorem implied_holds (r : Row) (V : List Nat) (D K : List (List Expr)) (h : implied V D = some K)
    (hd : dis r D = .ok (.bool true)) : rval r K = .ok (.bool true) := by
  have hbn := implied_total r V D K h
  simp only [implied] at h
  split at h
  · cases h
    obtain ⟨d, hdD, hdt⟩ := List.mem_map.mp (scL_true_true_inv _ _ hd)
    have hkt : dval r (kept V d) = .ok (.bool true) := by
      apply dval_true_of
      intro c hc
      exact dval_true_inv r d hdt c (List.mem_filter.mp hc).1
    unfold rval at hbn ⊢
    split
    · next k hK =>
      have : d ∈ D := hdD
      have hk : kept V d ∈ D.map (kept V) := List.mem_map.mpr ⟨d, hdD, rfl⟩
      rw [hK] at hk
      simp at hk
      rw [← hk]; exact hkt
    · apply scL_true_of_mem
      · intro x hx
        obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hx
        obtain ⟨d', -, rfl⟩ := List.mem_map.mp hk
        exact dval_bn r _ (kept_cannotFail V d')
      · exact List.mem_map.mpr ⟨kept V d, List.mem_map.mpr ⟨d, hdD, rfl⟩, hkt⟩
  · cases h

theorem scL_false_bn_null : ∀ (xs : List (Except Err Val)), (∀ x ∈ xs, BN x) →
    scL false xs true = .ok (.bool false) ∨ scL false xs true = .ok .null
  | [], _ => by simp [scL]
  | x :: xs, h => by
    rcases h x (by simp) with rfl | ⟨b, rfl⟩
    · exact scL_false_bn_null xs (fun y hy => h y (by simp [hy]))
    · cases b
      · simp [scL]
      · simp only [scL, Bool.true_eq_false, ite_false]
        exact scL_false_bn_null xs (fun y hy => h y (by simp [hy]))

/-- **PROVEN**: appending conjuncts that cannot fail, and are true wherever the Filter's own
conjunction is, keeps the Filter's verdict on every row, errors included. -/
theorem restrict_same (l xs : List (Except Err Val)) (hx : ∀ x ∈ xs, BN x)
    (ht : scL false l false = .ok (.bool true) → ∀ x ∈ xs, x = .ok (.bool true)) :
    passesV (scL false (l ++ xs) false) = passesV (scL false l false) := by
  rw [scL_append]
  rcases h : scL false l false with e | (_ | b | i | s)
  · rfl
  · simp only [cont]
    rcases scL_false_bn_null xs hx with h' | h' <;> rw [h'] <;> rfl
  · cases b
    · rfl
    · simp only [cont, Bool.true_eq_false, ite_false]
      rw [scL_false_all_true xs (ht h)]
  · rfl
  · rfl

-- RUST graph/src/planner/optimizer/push_filters_down.rs `Optimizer::push_filters_down` [PROVEN] #4101: push_conjuncts_down, then add_implied_restrictions, then push_conjuncts_down again if it added any: Implied.add_implied_sound (the Filter with the restrictions appended has the same verdict, errors included), then the push theorems below; Basic.push_cp_left, push_cp_right, push_extend, push_sort_perm, push_sort_sorted, push_limit_const, limit_not_transparent, skip_not_transparent, merge_order_rust_errors, merge_child_first_row, merge_rust_fixed_example, merge_rust_same (#3006 merges child conjuncts first); Passes.limit_skip_not_excluded, id_only_routing_unsound; W6-opt-1 Case-2 walk (CallBoundary): Pr2845.fixed_keeps_filter; #3281 walk (stops at a two-child Optional, inherits branch_visible_variables; routing sets take copy destinations): Pr2845.keeps_filter_main, main_sub_fixed, main_eq_fixed, PushPlan.opt2_walk_stops, main_3352_fixed, main_748_fixed, main_997_fixed, main_controls; #3335 rebuilds the filter with ExprIR::and_of: AndOf.flat_passes (same Filter verdict, errors included), flat_eval; PushPlan (plan tree with writes and id-only routing; #3352 fixed by #2981, Case 2 inherits PushPlan.bv = branch_visible_variables): fixed3352_plan, fixed3352_inherits_outputs, fixed3352_rows_kept; #3582 write lock (Cfg.main: write ops excluded, siblings of a writing branch locked, CP split off when a branch writes — CP split not modelled): PushPlan.main_left_untouched, main_write_excluded, bug2556_push_not_cause; Passes.excludedChild (exclusion list with write kinds)
-- RUST graph/src/planner/optimizer/push_filters_down.rs `Optimizer::add_implied_restrictions` [PROVEN] Implied.add_implied_sound (restrictions appended with and_of keep the Filter verdict, errors included), restrict_same; which inputs get one (Skip/Limit, joined CartesianProduct, locked) not modelled
/-- **PROVEN** (headline, `add_implied_restrictions`): a Filter whose conjuncts `l` include the
disjunctions `Ds`, given restrictions each implied by one of them, keeps, drops and fails on
exactly the rows it did, once the restrictions are appended (`and_of(conjuncts ++ restrictions)`;
`AndOf.flat_passes` for the flattening). -/
theorem add_implied_sound (r : Row) (l : List (Except Err Val)) (Ds : List (List (List Expr)))
    (hD : ∀ D ∈ Ds, dis r D ∈ l) (Ks : List (List (List Expr)))
    (hK : ∀ K ∈ Ks, ∃ D ∈ Ds, ∃ V, implied V D = some K) :
    passesV (scL false (l ++ Ks.map (rval r)) false) = passesV (scL false l false) := by
  apply restrict_same
  · intro x hx
    obtain ⟨K, hK', rfl⟩ := List.mem_map.mp hx
    obtain ⟨D, -, V, hi⟩ := hK K hK'
    exact implied_total r V D K hi
  · intro ht x hx
    obtain ⟨K, hK', rfl⟩ := List.mem_map.mp hx
    obtain ⟨D, hDs, V, hi⟩ := hK K hK'
    exact implied_holds r V D K hi (scL_false_true_inv l ht _ (hD D hDs))

/-! ## Examples -/

def va : Var := ⟨0, 0⟩
def vb : Var := ⟨1, 0⟩
def i (n : Int) : Expr := .lit (.int n)

/-- #4079: `(a.v = 1 AND b.v = 2) OR (a.v = 2 AND b.v = 1)` implies `a.v = 1 OR a.v = 2` for `a`. -/
example : implied [0] [[.eq (.var va) (i 1), .eq (.var vb) (i 2)],
    [.eq (.var va) (i 2), .eq (.var vb) (i 1)]] =
    some [[.eq (.var va) (i 1)], [.eq (.var va) (i 2)]] := rfl

/-- A disjunct with nothing on `a` leaves nothing to imply. -/
example : implied [0] [[.eq (.var va) (i 1)], [.eq (.var vb) (i 1)]] = none := rfl

/-- **PROVEN**: a conjunct that can fail is not kept: `1 / a.v = 0` errors on `a.v = 0`, a row
the disjunction `(1 / a.v = 0 AND b.v = 1) OR a.v = 5` may never reach when `b.v <> 1`. -/
theorem div_not_kept :
    cannotFail (.eq (.div (i 1) (.var va)) (i 0)) = false ∧
    eval [(va, .int 0)] (.eq (.div (i 1) (.var va)) (i 0)) = .error .divZero ∧
    implied [0] [[.eq (.div (i 1) (.var va)) (i 0), .eq (.var vb) (i 1)], [.eq (.var va) (i 5)]] =
      none := ⟨rfl, rfl, rfl⟩

/-- Rust's `cannot_fail` accepts an `OR` of comparisons: `(a.v = 1 OR a.v = 2)` is kept, so the
restriction a disjunction implies for `a` keeps it. -/
theorem cannotFail_or : cannotFail (.or (.eq (.var va) (i 1)) (.eq (.var va) (i 2))) = true := rfl

example : implied [0] [[.or (.eq (.var va) (i 1)) (.eq (.var va) (i 2)), .eq (.var vb) (i 2)],
    [.eq (.var va) (i 3)]] =
    some [[.or (.eq (.var va) (i 1)) (.eq (.var va) (i 2))], [.eq (.var va) (i 3)]] := rfl

end Falkor.Opt.Implied
