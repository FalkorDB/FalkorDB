/-
Aggregate operator: expression analysis, accumulator zeroing/unbinding, `GroupKey`,
`args_for`, `new` (graph/src/runtime/ops/aggregate.rs).

`is_aggregate()` = `matches!(fn_type, FnType::Aggregation{..})` (functions/mod.rs), and the
`initial` value lives in that variant, so a function is aggregate iff `init = some z`.
-/
namespace FalkorAggOps.AggPlan

variable {Z : Type}

/-- Literal kinds that matter: `count(<non-null literal>)` is `count(*)` (aggregate.rs). -/
inductive Cst where
  | btrue | bfalse | int | float | str | null | other
  deriving DecidableEq

structure Fn (Z : Type) where
  isCount : Bool          -- `func.name.eq_ignore_ascii_case("count")`
  init : Option Z         -- `Some initial` iff `FnType::Aggregation`

inductive Ex (Z : Type) where
  | var (v : Nat)
  | const (c : Cst)
  | prop (attr : Nat) (cs : List (Ex Z))
  | func (f : Fn Z) (cs : List (Ex Z))
  | distinct (cs : List (Ex Z))
  | other (cs : List (Ex Z))

def Ex.children : Ex Z → List (Ex Z)
  | .var _ | .const _ => []
  | .prop _ cs | .func _ cs | .distinct cs | .other cs => cs

def isAggNode : Ex Z → Bool
  | .func f _ => f.init.isSome
  | _ => false

/-! ## `subtree_has_aggregate` (aggregate.rs) -/

mutual
-- RUST graph/src/runtime/ops/aggregate.rs `subtree_has_aggregate` [PROVEN] hasAgg: hasAgg_spec, hasAgg_iff
def hasAgg : Ex Z → Bool
  | .func f cs => if f.init.isSome then true else hasAggL cs
  | .var _ | .const _ => false
  | .prop _ cs | .distinct cs | .other cs => hasAggL cs
def hasAggL : List (Ex Z) → Bool
  | [] => false
  | e :: es => hasAgg e || hasAggL es
end

-- Pre-order node list (reference spec).
mutual
def nodes : Ex Z → List (Ex Z)
  | e@(.var _) | e@(.const _) => [e]
  | e@(.prop _ cs) | e@(.func _ cs) | e@(.distinct cs) | e@(.other cs) => e :: nodesL cs
def nodesL : List (Ex Z) → List (Ex Z)
  | [] => []
  | e :: es => nodes e ++ nodesL es
end

mutual
theorem hasAgg_spec : ∀ e : Ex Z, hasAgg e = (nodes e).any isAggNode
  | .var _ => rfl
  | .const _ => rfl
  | .prop _ cs => by simp [hasAgg, nodes, isAggNode, hasAggL_spec cs]
  | .func f cs => by
      cases h : f.init.isSome <;> simp [hasAgg, nodes, isAggNode, h, hasAggL_spec cs]
  | .distinct cs => by simp [hasAgg, nodes, isAggNode, hasAggL_spec cs]
  | .other cs => by simp [hasAgg, nodes, isAggNode, hasAggL_spec cs]
theorem hasAggL_spec : ∀ es : List (Ex Z), hasAggL es = (nodesL es).any isAggNode
  | [] => rfl
  | e :: es => by simp [hasAggL, nodesL, hasAgg_spec e, hasAggL_spec es]
end

/-- **`subtree_has_aggregate`**: true iff some node of the subtree (itself included) is an
aggregate call. -/
theorem hasAgg_iff (e : Ex Z) : hasAgg e = true ↔ ∃ n ∈ nodes e, isAggNode n = true := by
  rw [hasAgg_spec]; simp

/-! ## `analyze_agg_tree` (aggregate.rs) -/

inductive Input (Z : Type) where
  | var (v : Nat)
  | computed (e : Ex Z)

structure VAgg (Z : Type) where
  fn : Fn Z
  input : Option (Input Z)
  accVar : Nat
  distinct : Bool        -- `distinct_idx.is_some()`
  extra : List Cst       -- `extra_args`

def isVar : Ex Z → Option Nat | .var v => some v | _ => none
def isConst : Ex Z → Option Cst | .const c => some c | _ => none
def countStarLit : Cst → Bool
  | .btrue | .int | .float | .str => true
  | _ => false

/-- Single argument (aggregate.rs). `none` = whole analysis bails. -/
def singleArg (f : Fn Z) (arg : Ex Z) : Option (Option (Input Z)) :=
  match arg with
  | .var v => some (some (.var v))
  | .const c => if countStarLit c && f.isCount then some none
                else if hasAgg arg then none else some (some (.computed arg))
  | _ => if hasAgg arg then none else some (some (.computed arg))

/-- Multi-argument tail check (aggregate.rs): children `1..n-1` all constants. -/
def constsOf : List (Ex Z) → Option (List Cst)
  | [] => some []
  | e :: es => match isConst e, constsOf es with
    | some c, some cs => some (c :: cs)
    | _, _ => none

def multiArg (arg : Ex Z) : Option (Input Z) :=
  match arg with
  | .var v => some (.var v)
  | _ => if hasAgg arg then none else some (.computed arg)

def distinctInput (ds : List (Ex Z)) : Option (Input Z) :=
  match ds with
  | [inner] => match inner with
    | .var v => some (.var v)
    | _ => if hasAgg inner then none else some (.computed inner)
  | _ => none

/-- The per-shape body of aggregate.rs, once `acc` (the last child) is known. -/
def aggBody (f : Fn Z) (acc : Nat) (cs : List (Ex Z)) : Option (VAgg Z) :=
  match cs with
  | [.distinct ds, _] => (distinctInput ds).map fun i => ⟨f, some i, acc, true, []⟩
  | [_] => some ⟨f, none, acc, false, []⟩
  | [arg, _] => (singleArg f arg).map fun i => ⟨f, i, acc, false, []⟩
  | arg :: rest =>
    match constsOf rest.dropLast, multiArg arg with
    | some xs, some i => some ⟨f, some i, acc, false, xs⟩
    | _, _ => none
  | [] => none

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::analyze_agg_tree` [PROVEN] analyzeAgg/aggBody: analyzeAgg_shape, aggBody_fields, singleArg_computed, multiArg_computed, distinctInput_computed, countStar_no_input, multi_extra, constsOf_spec
def analyzeAgg (e : Ex Z) : Option (VAgg Z) :=
  match e with
  | .func f cs =>
    if f.init.isNone then none else
    match cs.getLast? with
    | none => none
    | some last =>
      match isVar last with
      | none => none
      | some acc => aggBody f acc cs
  | _ => none

theorem aggBody_fields (f : Fn Z) (acc : Nat) (cs : List (Ex Z)) (a : VAgg Z)
    (h : aggBody f acc cs = some a) : a.fn = f ∧ a.accVar = acc := by
  unfold aggBody at h
  split at h
  · simp only [Option.map_eq_some_iff] at h; obtain ⟨_, _, rfl⟩ := h; exact ⟨rfl, rfl⟩
  · cases h; exact ⟨rfl, rfl⟩
  · simp only [Option.map_eq_some_iff] at h; obtain ⟨_, _, rfl⟩ := h; exact ⟨rfl, rfl⟩
  · split at h
    · cases h; exact ⟨rfl, rfl⟩
    · cases h
  · cases h

/-- The fast path is only taken for an aggregate call whose last child is the accumulator. -/
theorem analyzeAgg_shape (e : Ex Z) (a : VAgg Z) (h : analyzeAgg e = some a) :
    ∃ cs, e = .func a.fn cs ∧ a.fn.init.isSome ∧ cs.getLast? = some (.var a.accVar) := by
  unfold analyzeAgg at h
  split at h
  · rename_i f cs
    split at h
    · cases h
    · rename_i hi
      split at h
      · cases h
      · rename_i last hl
        split at h
        · cases h
        · rename_i acc hv
          have hlast : last = .var acc := by cases last <;> simp_all [isVar]
          subst hlast
          obtain ⟨h1, h2⟩ := aggBody_fields f acc cs a h
          subst h1; subst h2
          exact ⟨cs, rfl, by cases hh : a.fn.init <;> simp_all, hl⟩
  · cases h

theorem constsOf_spec (es : List (Ex Z)) (xs : List Cst) (h : constsOf es = some xs) :
    es = xs.map Ex.const := by
  induction es generalizing xs with
  | nil => simp [constsOf] at h; subst h; rfl
  | cons e es ih =>
    unfold constsOf at h
    split at h
    · rename_i c cs hc hcs
      cases h; cases e <;> simp [isConst] at hc; subst hc; simp [ih cs hcs]
    · cases h

/-- A computed (column-evaluated) input never contains an aggregate call — the guard
the comments call "defence": the per-row path keeps every nested aggregate. -/
theorem singleArg_computed (f : Fn Z) (arg x : Ex Z) (h : singleArg f arg = some (some (.computed x))) :
    x = arg ∧ hasAgg x = false := by
  unfold singleArg at h
  split at h
  · cases h
  · split at h
    · cases h
    · split at h
      · cases h
      · rename_i hh; cases h; exact ⟨rfl, by simpa using hh⟩
  · split at h
    · cases h
    · rename_i hh; cases h; exact ⟨rfl, by simpa using hh⟩

theorem multiArg_computed (arg x : Ex Z) (h : multiArg arg = some (.computed x)) :
    x = arg ∧ hasAgg x = false := by
  unfold multiArg at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i hh; cases h; exact ⟨rfl, by simpa using hh⟩

theorem distinctInput_computed (ds : List (Ex Z)) (x : Ex Z) (h : distinctInput ds = some (.computed x)) :
    ds = [x] ∧ hasAgg x = false := by
  unfold distinctInput at h
  split at h
  · rename_i inner
    split at h
    · cases h
    · split at h
      · cases h
      · rename_i hh; cases h; exact ⟨rfl, by simpa using hh⟩
  · cases h

/-- `count(*)` (parsed as `count(1)`, cypher.rs) needs no input column. -/
theorem countStar_no_input (f : Fn Z) (z : Z) (acc : Nat) (hf : f.init = some z) (hc : f.isCount = true) :
    analyzeAgg (.func f [.const .int, .var acc]) = some ⟨f, none, acc, false, []⟩ := by
  simp [analyzeAgg, aggBody, hf, isVar, singleArg, countStarLit, hc]

/-- `percentileDisc(x, 0.5)`: the constant tail becomes `extra_args`, in order. -/
theorem multi_extra (f : Fn Z) (z : Z) (v acc : Nat) (cs : List Cst) (hf : f.init = some z)
    (hn : cs ≠ []) :
    analyzeAgg (.func f (.var v :: (cs.map Ex.const ++ [.var acc]))) =
      some ⟨f, some (.var v), acc, false, cs⟩ := by
  have hcs : ∀ cs : List Cst, constsOf (cs.map (Ex.const (Z := Z))) = some cs := by
    intro cs; induction cs with
    | nil => rfl
    | cons c cs ih => simp [constsOf, isConst, ih]
  obtain ⟨c, cs', rfl⟩ : ∃ c cs', cs = c :: cs' := by
    cases cs with
    | nil => exact absurd rfl hn
    | cons c cs' => exact ⟨c, cs', rfl⟩
  have hl : ((Ex.var v :: (c :: cs').map Ex.const) ++ [Ex.var (Z := Z) acc]).getLast? = some (.var acc) :=
    List.getLast?_concat
  have hd : ((c :: cs').map (Ex.const (Z := Z)) ++ [Ex.var acc]).dropLast = (c :: cs').map Ex.const :=
    List.dropLast_concat
  have e : Ex.var v :: ((c :: cs').map Ex.const ++ [Ex.var (Z := Z) acc]) =
      (Ex.var v :: (c :: cs').map Ex.const) ++ [Ex.var acc] := rfl
  unfold analyzeAgg
  rw [e]
  simp only [hf, Option.isNone_some, Bool.false_eq_true, ite_false, hl, isVar]
  rw [← e]
  generalize hR : (c :: cs').map (Ex.const (Z := Z)) ++ [Ex.var acc] = R at hd
  have hR2 : ∃ x y t, R = x :: y :: t := by
    subst hR; cases cs' <;> simp
  obtain ⟨x, y, t, rfl⟩ := hR2
  unfold aggBody
  simp only [hd, hcs, multiArg]

/-! ## `analyze` (aggregate.rs) -/

inductive KeyKind (Z : Type) where
  | var (v : Nat)
  | prop (v : Nat) (attr : Nat)
  | computed (e : Ex Z)

/-- One key (aggregate.rs). `none` = the whole operator bails. -/
def analyzeKey (e : Ex Z) : Option (KeyKind Z) :=
  match e with
  | .var v => some (.var v)
  | .prop attr cs =>
    match cs with
    | [c] => match c with
      | .var v => some (.prop v attr)
      | _ => some (.computed e)
    | _ => none
  | _ => if hasAgg e then none else some (.computed e)

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::analyze` [PROVEN] analyze/analyzeKey: analyze_spec, analyze_lengths, analyzeKey_spec; implicit-key guard (#3579): analyzeOp_implicit, analyzeOp_none
def analyze (keys aggs : List (Ex Z)) : Option (List (KeyKind Z) × List (VAgg Z)) :=
  match keys.mapM analyzeKey, aggs.mapM analyzeAgg with
  | some ks, some as => some (ks, as)
  | _, _ => none

/-- `analyze` succeeds iff every key and every aggregate expression is vectorizable; the
kinds are then in key/aggregate order (one per expression). -/
theorem analyze_spec (keys aggs : List (Ex Z)) (ks : List (KeyKind Z)) (as : List (VAgg Z)) :
    analyze keys aggs = some (ks, as) ↔
      keys.mapM analyzeKey = some ks ∧ aggs.mapM analyzeAgg = some as := by
  unfold analyze; split <;> simp_all

theorem mapM_length {α β : Type} (f : α → Option β) (xs : List α) (ys : List β)
    (h : xs.mapM f = some ys) : ys.length = xs.length := by
  induction xs generalizing ys with
  | nil => simp at h; subst h; rfl
  | cons x xs ih =>
    simp only [List.mapM_cons] at h
    cases hx : f x with
    | none => simp [hx] at h
    | some b =>
      cases hxs : xs.mapM f with
      | none => simp [hx, hxs] at h
      | some bs => simp [hx, hxs] at h; subst h; simp [ih _ hxs]

theorem analyze_lengths (keys aggs : List (Ex Z)) (ks : List (KeyKind Z)) (as : List (VAgg Z))
    (h : analyze keys aggs = some (ks, as)) : ks.length = keys.length ∧ as.length = aggs.length := by
  rw [analyze_spec] at h
  exact ⟨mapM_length _ _ _ h.1, mapM_length _ _ _ h.2⟩

/-- A key that is a bare variable or `var.prop` maps to the bulk kinds; a computed key is
aggregate-free. -/
theorem analyzeKey_spec (e : Ex Z) (k : KeyKind Z) (h : analyzeKey e = some k) :
    (∀ v, k = .var v → e = .var v) ∧ (∀ v a, k = .prop v a → e = .prop a [.var v]) ∧
    (∀ x, k = .computed x → x = e) := by
  unfold analyzeKey at h
  split at h
  · cases h; simp
  · split at h
    · split at h
      · cases h; simp
      · cases h; simp
    · cases h
  · split at h
    · cases h
    · cases h; simp

/-- `AggregateOp::analyze` (aggregate.rs since #3579): an aggregation with any implicit grouping
key (`implicit_keys`, abstract here) is refused, so it takes the per-row path; otherwise the
analysis is `analyze` on the explicit keys and the aggregations. -/
def analyzeOp {K : Type} (implicit : List K) (keys aggs : List (Ex Z)) :
    Option (List (KeyKind Z) × List (VAgg Z)) :=
  if implicit.isEmpty then analyze keys aggs else none

/-- With an implicit grouping key the vectorized path is never taken: `consume_input_vectorized`
may therefore hand its fallback an empty `ImplicitKeys`. -/
theorem analyzeOp_implicit {K : Type} (implicit : List K) (keys aggs : List (Ex Z))
    (h : implicit ≠ []) : analyzeOp implicit keys aggs = none := by
  cases implicit with
  | nil => exact absurd rfl h
  | cons _ _ => rfl

/-- Without implicit keys `analyze` is unchanged (`analyze_spec`, `analyze_lengths` apply). -/
theorem analyzeOp_none {K : Type} (keys aggs : List (Ex Z)) :
    analyzeOp ([] : List K) keys aggs = analyze keys aggs := rfl

/-! ## `max_variable_id` (aggregate.rs, #3579) -/

-- RUST graph/src/runtime/ops/aggregate.rs `max_variable_id` [PROVEN] VT/maxVarId (node own ids: Variable read, plus ExprIR::loop_vars: quantifier/comprehension var, reduce acc+iter; DFS max, 0 when none): maxVarId_ge, slot_fresh
/-- An expression tree for `max_variable_id`: each node carries the ids it reads or binds
itself (`Variable`: its id; a quantifier or list comprehension: its variable; `reduce`: its
accumulator and iterator; any other node: none). -/
inductive VT where
  | node (own : List Nat) (cs : List VT)

/-- The node's own id: the largest of the ids it reads or binds (`ExprIR::loop_vars`), `0` if
none (the Rust takes the max over the whole DFS walk, `unwrap_or(0)`). -/
def ownId (own : List Nat) : Nat := own.foldl max 0

mutual
/-- `max_variable_id`: the node's own id folded with `u32::max` over every child. -/
def maxVarId : VT → Nat
  | .node own cs => maxVarIdL (ownId own) cs
def maxVarIdL : Nat → List VT → Nat
  | a, [] => a
  | a, c :: cs => maxVarIdL (max a (maxVarId c)) cs
end

-- Every id the tree reads or binds, pre-order.
mutual
def allIds : VT → List Nat
  | .node own cs => own ++ allIdsL cs
def allIdsL : List VT → List Nat
  | [] => []
  | c :: cs => allIds c ++ allIdsL cs
end

theorem le_foldl_max (l : List Nat) (a : Nat) : a ≤ l.foldl max a ∧ ∀ x ∈ l, x ≤ l.foldl max a := by
  induction l generalizing a with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨h1, h2⟩ := ih (max a y)
    refine ⟨by simp only [List.foldl_cons]; omega, fun x hx => ?_⟩
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · omega
    · exact h2 x hx

mutual
theorem maxVarId_ge : ∀ t : VT, ∀ x ∈ allIds t, x ≤ maxVarId t
  | .node own cs => by
    intro x hx
    simp only [allIds, List.mem_append] at hx
    simp only [maxVarId]
    rcases hx with hx | hx
    · exact Nat.le_trans ((le_foldl_max own 0).2 x hx) (maxVarIdL_ge cs (ownId own)).1
    · exact (maxVarIdL_ge cs (ownId own)).2 x hx
theorem maxVarIdL_ge : ∀ (cs : List VT) (a : Nat), a ≤ maxVarIdL a cs ∧ ∀ x ∈ allIdsL cs, x ≤ maxVarIdL a cs
  | [], a => by simp [maxVarIdL, allIdsL]
  | c :: cs, a => by
    obtain ⟨h1, h2⟩ := maxVarIdL_ge cs (max a (maxVarId c))
    refine ⟨by simp only [maxVarIdL]; omega, fun x hx => ?_⟩
    simp only [allIdsL, List.mem_append] at hx
    simp only [maxVarIdL]
    rcases hx with hx | hx
    · have := maxVarId_ge c x hx; omega
    · exact h2 x hx
end

/-- **The slots are fresh** (`implicit_keys`, #3579): the first slot id, one above
`max_variable_id` of every key and aggregation tree, and every later one, is above every id
any of those trees reads or binds (a comprehension's or `reduce`'s own variables included), so
a slot is never read as an old-scope variable. -/
theorem slot_fresh (ts : List VT) (n : Nat) (t : VT) (ht : t ∈ ts) (x : Nat) (hx : x ∈ allIds t) :
    x < (ts.map maxVarId).foldl max 0 + 1 + n := by
  have h1 := maxVarId_ge t x hx
  have h2 := (le_foldl_max (ts.map maxVarId) 0).2 (maxVarId t) (List.mem_map_of_mem ht)
  omega

/-! ## `free_variables` (aggregate.rs, #3579) -/

-- RUST graph/src/runtime/ops/aggregate.rs `free_variables` [PROVEN] FT/freeVars (reads in DFS order minus every loop variable bound in the subtree, first occurrence kept; ids for Variable equality): freeVars_mem, freeVars_nodup, freeVars_nil_iff
/-- An expression tree for `free_variables`: each node carries the id it reads (`Variable`)
and the loop variables it binds (`ExprIR::loop_vars`: a quantifier's or comprehension's
variable, `reduce`'s accumulator and iterator). A `Variable` is identified by its id. -/
inductive FT where
  | node (read : Option Nat) (binds : List Nat) (cs : List FT)

mutual
/-- The ids read, in `walk::<Dfs>()` (pre-)order. -/
def readsOf : FT → List Nat
  | .node r _ cs => r.toList ++ readsOfL cs
def readsOfL : List FT → List Nat
  | [] => []
  | c :: cs => readsOf c ++ readsOfL cs
end

mutual
/-- Every loop variable bound anywhere in the tree (`bound` in the Rust). -/
def boundOf : FT → List Nat
  | .node _ b cs => b ++ boundOfL cs
def boundOfL : List FT → List Nat
  | [] => []
  | c :: cs => boundOf c ++ boundOfL cs
end

/-- One step of the Rust loop: push `x` unless it is bound or already pushed. -/
def fvStep (bound : List Nat) (acc : List Nat) (x : Nat) : List Nat :=
  if bound.contains x || acc.contains x then acc else acc ++ [x]

/-- `free_variables`: the reads, in order, without the bound ids and without repeats. -/
def freeVars (t : FT) : List Nat := (readsOf t).foldl (fvStep (boundOf t)) []

theorem fvStep_foldl_mem (bound : List Nat) (x : Nat) :
    ∀ (l acc : List Nat), x ∈ l.foldl (fvStep bound) acc ↔ x ∈ acc ∨ (x ∈ l ∧ x ∉ bound)
  | [], acc => by simp
  | y :: ys, acc => by
    rw [List.foldl_cons, fvStep_foldl_mem bound x ys]
    unfold fvStep
    by_cases hs : y ∈ bound ∨ y ∈ acc
    · have hc : (bound.contains y || acc.contains y) = true := by
        rcases hs with h | h <;> simp [h]
      simp only [hc, ite_true]
      constructor
      · rintro (h | ⟨h1, h2⟩)
        · exact .inl h
        · exact .inr ⟨List.mem_cons_of_mem _ h1, h2⟩
      · rintro (h | ⟨h1, h2⟩)
        · exact .inl h
        · rcases List.mem_cons.mp h1 with rfl | h1
          · rcases hs with h | h
            · exact absurd h h2
            · exact .inl h
          · exact .inr ⟨h1, h2⟩
    · have hb : y ∉ bound := fun h => hs (.inl h)
      have ha : y ∉ acc := fun h => hs (.inr h)
      have hc : (bound.contains y || acc.contains y) = false := by simp [hb, ha]
      simp only [hc, Bool.false_eq_true, ite_false]
      constructor
      · rintro (h | ⟨h1, h2⟩)
        · rcases List.mem_append.mp h with h | h
          · exact .inl h
          · have hxy : x = y := by simpa using h
            subst hxy
            exact .inr ⟨by simp, hb⟩
        · exact .inr ⟨List.mem_cons_of_mem _ h1, h2⟩
      · rintro (h | ⟨h1, h2⟩)
        · exact .inl (List.mem_append_left _ h)
        · rcases List.mem_cons.mp h1 with rfl | h1
          · exact .inl (List.mem_append_right _ (by simp))
          · exact .inr ⟨h1, h2⟩

theorem fvStep_foldl_nodup (bound : List Nat) :
    ∀ (l acc : List Nat), acc.Nodup → (l.foldl (fvStep bound) acc).Nodup
  | [], _, h => h
  | y :: ys, acc, h => by
    rw [List.foldl_cons]
    apply fvStep_foldl_nodup bound ys
    unfold fvStep
    split
    · exact h
    · rename_i hc
      have ha : y ∉ acc := fun hm => hc (by simp [hm])
      rw [List.nodup_append]
      refine ⟨h, by simp, ?_⟩
      intro a ha' b hb'
      have : b = y := by simpa using hb'
      subst this
      intro hab; subst hab; exact ha ha'

/-- **`free_variables` is exact**: an id is listed iff the tree reads it and no node of the
tree binds it (the binder gives each loop variable a fresh id, read only under its binder). -/
theorem freeVars_mem (t : FT) (x : Nat) :
    x ∈ freeVars t ↔ x ∈ readsOf t ∧ x ∉ boundOf t := by
  unfold freeVars; rw [fvStep_foldl_mem]; simp

/-- Each variable is listed once. -/
theorem freeVars_nodup (t : FT) : (freeVars t).Nodup :=
  fvStep_foldl_nodup _ _ _ List.nodup_nil

/-- A tree that reads nothing free is a constant for grouping: `free_variables` is empty
(`implicit_keys` skips it). -/
theorem freeVars_nil_iff (t : FT) :
    freeVars t = [] ↔ ∀ x ∈ readsOf t, x ∈ boundOf t := by
  constructor
  · intro h x hx
    apply Classical.byContradiction
    intro hb
    have := (freeVars_mem t x).2 ⟨hx, hb⟩
    simp [h] at this
  · intro h
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro x hx
    exact ((freeVars_mem t x).1 hx).2 (h x ((freeVars_mem t x).1 hx).1)

end FalkorAggOps.AggPlan
