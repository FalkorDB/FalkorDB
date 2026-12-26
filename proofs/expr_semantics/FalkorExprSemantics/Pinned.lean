import FalkorExprSemantics
import FalkorExprSemantics.BFS
/-!
# What mutation testing found unpinned

The type order, disjoint comparisons, arithmetic errors, empty `AND`/`OR`, the call path (struct
constructor, read-only check, determinism), `WHEN` truthiness and the `shortestPath` hop limits.
-/
namespace FalkorExpr.Pinned
open FalkorExpr FalkorExpr.Eval FalkorCore

/-! ### `OrderedEnum::order` and `compare_value` -/

section
variable {F : Type}

/-- `OrderedEnum::order` for the scalar types: strings sort below booleans, integers, floats
and, last, null. -/
theorem scalar_order (b : Bool) (i : Int) (f : F) (s : String) :
    (V.str s : V F).order = 2 ^ 11 ∧ (V.bool b : V F).order = 2 ^ 12 ∧
    (V.int i : V F).order = 2 ^ 13 ∧ (V.flt f : V F).order = 2 ^ 14 ∧
    (V.null : V F).order = 2 ^ 15 := ⟨rfl, rfl, rfl, rfl, rfl⟩

variable [FloatModel F]

/-- Values of unrelated types are never equal, and the comparison is not unknown: `1 = 'a'`
is false, not null. -/
theorem unrelated_types_not_equal (i : Int) (s : String) (b : Bool) :
    evalCmp .eq (.int i : V F) (.str s) = .bool false ∧
    evalCmp .eq (.bool b : V F) (.int i) = .bool false ∧
    evalCmp .eq (.str s : V F) (.bool b) = .bool false := by
  simp [evalCmp, compareValue]

/-! ### `Add`, `Sub`, `Mul`, `Div`, `Rem` on two strings -/

/-- Two strings can only be added, which concatenates them. -/
theorem string_arith (op : AOp) (a b : String) :
    vArith op (.str a : V F) (.str b) =
      if op = .add then .ok (.str (a ++ b)) else .error typeMismatch := by
  cases op <;> rfl

/-- Only `/` and `%` can fail on two integers: `+`, `-` and `*` accept a zero right operand. -/
theorem int_add_sub_mul_total (op : AOp) (a b : Int) (h : op = .add ∨ op = .sub ∨ op = .mul) :
    vArith op (.int a : V F) (.int b) = .ok (.int (op.int a b)) := by
  rcases h with h | h | h <;> subst h <;> simp [vArith, AOp.isDiv]

/-- A searched `WHEN` rejects exactly `false` and `null`. -/
theorem truthy_eq_false_iff (v : V F) : truthy v = false ↔ v = .bool false ∨ v = .null := by
  cases v with
  | bool b => cases b <;> simp [truthy]
  | _ => simp [truthy]

/-- `sign` of an integer is its sign. -/
theorem sign_int (n : Int) : signRust (.int n : V F) = .int n.sign := by
  rcases Int.lt_trichotomy n 0 with h | h | h
  · have : ¬ n > 0 := by omega
    simp [signRust, this, h, Int.sign_eq_neg_one_of_neg h]
  · subst h; simp [signRust]
  · simp [signRust, h, Int.sign_eq_one_of_pos h]
end

/-- The checked `abs` fails only on `i64::MIN`, and otherwise is the absolute value. -/
theorem checkedAbs_spec (a : Int) :
    checkedAbs a = if a = I64MIN then none else some (a.natAbs : Int) := by
  unfold checkedAbs
  split
  · rfl
  · split <;> congr 1 <;> omega

/-- `toInteger` of a string accepts the smallest `i64` too. -/
theorem toInteger_string_min : toIntegerString I64MIN = some I64MIN := by decide

/-! ### `eval_node` -/

variable {V : Type} (O : Ops V) (ev : Ev V) (c : Compound V) (env : Option (Nat → Option V))

/-- `AND` / `OR` over operands that are all boolean or null follow Kleene's table, starting
with no null seen: in particular an all-true `AND` is true and an all-false `OR` is false. -/
theorem and_or_kleene (cs : List (E V)) (vs : List V) (bs : List (Option Bool))
    (h1 : evalList O ev c env cs = .ok vs) (h2 : vs.mapM O.boolOf = some bs) :
    evalNode O ev c env (.and cs) = .ok (Eval.ofOB O (kleeneSpec false false bs)) ∧
    evalNode O ev c env (.or cs) = .ok (Eval.ofOB O (kleeneSpec true false bs)) := by
  simp only [evalNode]
  exact ⟨andOr_kleene O ev c env false cs vs bs false h1 h2,
    andOr_kleene O ev c env true cs vs bs false h1 h2⟩

/-- The struct constructor is used exactly when the call supplies one argument per slot (and
there is at least one slot); it reads the arguments as slots. -/
theorem func_struct_slots (params : String → Option V) (f : Fn V)
    (sf : List V → Except String V) (hf : f.structFn = some sf) (cs : List (E V)) :
    evalNode O (Ev.fromRuntime params) c env (.func f cs) =
      if f.structSlots ≠ 0 ∧ cs.length = f.structSlots then
        evalSlots O (Ev.fromRuntime params) c env cs >>= sf
      else evalList O (Ev.fromRuntime params) c env cs >>= callFn O f := by
  simp [evalNode, Ev.fromRuntime, Ev.rt, hf, bind, Except.bind]

/-- A map projection works on a node, on a relationship and on a map, each on its own
(#4471: the built map's values then pass `check_nesting`). -/
theorem mapProj_entity_or_map (params : String → Option V) (base : E V) (items : List (E V))
    (b : V) (hb : evalNode O (Ev.fromRuntime params) c env base = .ok b) (hn : O.isNull b = false)
    (h : (O.asNode b).isSome ∨ (O.asRel b).isSome ∨ (O.asMap b).isSome) :
    evalNode O (Ev.fromRuntime params) c env (.mapProj base items) =
      (do let kvs ← projLoop O (Ev.fromRuntime params) c env b items
          let _ ← O.checkChildren (O.mkMap kvs)
          .ok (O.mkMap kvs)) := by
  have h' : ((O.asNode b).isSome || (O.asRel b).isSome || (O.asMap b).isSome) = true := by
    rcases h with h | h | h <;> simp [h]
  have hrt : (Ev.fromRuntime params).rt = .ok params := rfl
  simp only [evalNode, hrt, hb, hn, h', bind, Except.bind, Bool.false_eq_true, ite_false, ite_true]

/-- A write function is refused in a read-only query, even with valid arguments. -/
theorem read_only_refuses_write (f : Fn V) (vs : List V) (hv : f.validate vs = .ok ())
    (hr : O.rtWrite = false) (hw : f.write = true) :
    callFn O f vs = .error "graph.RO_QUERY is to be executed only on read-only queries" := by
  simp [callFn, hv, hr, hw, bind, Except.bind]

/-- A function that does not write is called in every query, read-only ones included. -/
theorem reading_function_runs (f : Fn V) (vs : List V) (hv : f.validate vs = .ok ())
    (hw : f.write = false) : callFn O f vs = f.call vs := by
  simp [callFn, hv, hw, bind, Except.bind]

/-- A function is deterministic only when it is neither flagged volatile nor a UDF. -/
theorem isDeterministic_iff (f : Fn V) :
    f.isDeterministic = true ↔ f.nonDeterministic = false ∧ f.udf = false := by
  simp [Fn.isDeterministic]

/-- The ordering operators on two comparable values. -/
theorem cmpResult_comparable (o : Ordering) :
    cmpResult O .lt (o, .none) = O.bool (o == .lt) ∧
    cmpResult O .gt (o, .none) = O.bool (o == .gt) ∧
    cmpResult O .le (o, .none) = O.bool (o != .gt) ∧
    cmpResult O .ge (o, .none) = O.bool (o != .lt) := ⟨rfl, rfl, rfl, rfl⟩

/-- A searched `WHEN` takes its arm on `true` and skips it on `false` or `null`. -/
theorem searched_when (w : V) :
    (O.boolOf w = some (some true) → caseHit O none w = true) ∧
    (O.boolOf w = some (some false) ∨ O.boolOf w = some none → caseHit O none w = false) := by
  refine ⟨fun h => by simp [caseHit, h], fun h => ?_⟩
  rcases h with h | h <;> simp [caseHit, h]

/-- The struct path leaves a child unevaluated only if it is the literal `null`. -/
theorem isNullConst_only_literal_null (e : E V) (h : isNullConst O e = true) :
    ∃ v, e = .const v ∧ O.isNull v = true := by
  cases e with
  | const v => exact ⟨v, rfl, h⟩
  | _ => simp [isNullConst] at h

/-! ### `shortestPath`: hop limits -/

open FalkorExpr.BFS in
/-- The two searches together never go further than `max_hops`. -/
theorem search_within_max_hops (fN bN : Nat → List Nat) (maxLevel : Nat) :
    ∀ fuel (s s' : St) (m : Nat), search fN bN maxLevel fuel s = some (s', m) →
      s'.df + s'.db ≤ maxLevel := by
  intro fuel
  induction fuel with
  | zero => intro s s' m h; simp [search] at h
  | succ n ih =>
    intro s s' m h
    simp only [search] at h
    split at h
    · cases h
    · rename_i hg
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hg
      split at h
      · split at h
        · cases h; simp only; omega
        · exact ih _ _ _ h
      · split at h
        · cases h; simp only; omega
        · exact ih _ _ _ h

open FalkorExpr.BFS in
/-- A path with fewer than `min_hops` relationships is not returned. -/
theorem shortest_path_respects_min_hops (fN bN : Nat → List Nat) (rf : Nat → Nat → Option Nat)
    (maxLevel fuel minHops s d : Nat) (ns : List Nat) (hsd : ¬ (minHops = 0 ∧ s = d))
    (h : bfsNodes fN bN maxLevel fuel s d = some ns) (hl : ns.length - 1 < minHops) :
    evalShortestPath fN bN rf maxLevel fuel minHops (.node s) (.node d) = .ok none := by
  simp only [evalShortestPath, if_neg hsd, h, if_pos hl]

end FalkorExpr.Pinned
