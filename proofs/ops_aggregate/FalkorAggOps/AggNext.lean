import FalkorAggOps.AggState
/-
`AggregateOp::next` (aggregate.rs) and the bulk column extractors
`extract_key_columns` (:794) / `extract_agg_input_columns` (:843).

`batch.value_at`, `extract_node_ids`, `materialize_node_property_values` and
`VectorEval::eval_values` are parameters; the expression evaluator (`ExprEval::eval`) is a
parameter `ev`. Group iteration order is the `HashMap`'s (any list).
-/
namespace FalkorAggOps.AggPlan

variable {Z : Type}

/-! ## Column extraction -/

section Extract
variable {N : Type} (null : Z) (valueAt : Nat → Nat → Option Z)
  (nodeIds : Nat → Option (Nat → N)) (props : List N → Nat → List Z)

/-- One key column (inside `extract_key_columns`, aggregate.rs). `.error ()` = "this batch cannot take the bulk path". -/
def keyCol (evalC : Ex Z → Except Unit (List Z)) (active : List Nat) : KeyKind Z → Except Unit (List Z)
  | .var v => .ok (active.map fun r => (valueAt v r).getD null)
  | .prop v attr => match nodeIds v with
    | none => .error ()
    | some ids => .ok (props (active.map ids) attr)
  | .computed e => evalC e

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::extract_key_columns` [PROVEN] extractKeys/keyCol: extractKeys_spec, extractKeys_err
def extractKeys (evalC : Ex Z → Except Unit (List Z)) (active : List Nat) (ks : List (KeyKind Z)) :
    Except Unit (List (List Z)) :=
  ks.mapM (keyCol null valueAt nodeIds props evalC active)

/-- One aggregate input column (inside `extract_agg_input_columns`, aggregate.rs); `count(*)` gets an empty placeholder. -/
def aggCol (evalC : Ex Z → Except String (List Z)) (active : List Nat) : Option (Input Z) → Except String (List Z)
  | none => .ok []
  | some (.var v) => .ok (active.map fun r => (valueAt v r).getD null)
  | some (.computed e) => evalC e

-- RUST graph/src/runtime/ops/aggregate.rs `AggregateOp::extract_agg_input_columns` [PROVEN] extractAggs/aggCol: extractAggs_spec
def extractAggs (evalC : Ex Z → Except String (List Z)) (active : List Nat) (as : List (VAgg Z)) :
    Except String (List (List Z)) :=
  as.mapM (fun a => aggCol null valueAt evalC active a.input)

theorem mapM_ok_get {α β ε : Type} (f : α → Except ε β) (xs : List α) (ys : List β)
    (h : xs.mapM f = .ok ys) : ys.length = xs.length ∧ ∀ i (h1 : i < xs.length) (h2 : i < ys.length),
      f xs[i] = .ok ys[i] := by
  induction xs generalizing ys with
  | nil => simp [List.mapM_nil, pure, Except.pure] at h; subst h; simp
  | cons x xs ih =>
    simp only [List.mapM_cons, bind, Except.bind] at h
    cases hx : f x with
    | error e => simp [hx] at h
    | ok y =>
      simp only [hx] at h
      cases hxs : xs.mapM f with
      | error e => simp [hxs] at h
      | ok ys' =>
        simp only [hxs, pure, Except.pure, Except.ok.injEq] at h
        subst h
        obtain ⟨hl, hg⟩ := ih ys' hxs
        refine ⟨by simp [hl], fun i h1 h2 => ?_⟩
        cases i with
        | zero => simpa using hx
        | succ i => simpa using hg i (by simpa using h1) (by simpa using h2)

/-- **`extract_key_columns`**: on success, one column per key kind, in order; a
variable key's column is that variable's value at each active row (`Null` if out of range);
a property key reads the node id at each active row. -/
theorem extractKeys_spec (evalC : Ex Z → Except Unit (List Z)) (active : List Nat)
    (ks : List (KeyKind Z)) (cols : List (List Z))
    (h : extractKeys null valueAt nodeIds props evalC active ks = .ok cols) :
    cols.length = ks.length ∧ ∀ i (h1 : i < ks.length) (h2 : i < cols.length),
      keyCol null valueAt nodeIds props evalC active ks[i] = .ok cols[i] ∧
      (∀ v, ks[i] = .var v → cols[i] = active.map fun r => (valueAt v r).getD null) := by
  obtain ⟨hl, hg⟩ := mapM_ok_get _ _ _ h
  refine ⟨hl, fun i h1 h2 => ⟨hg i h1 h2, fun v hv => ?_⟩⟩
  have := hg i h1 h2
  rw [hv] at this; simp [keyCol] at this; exact this.symm

/-- A failing key kind fails the whole batch (it then takes the per-row path). -/
theorem extractKeys_err (evalC : Ex Z → Except Unit (List Z)) (active : List Nat)
    (ks : List (KeyKind Z)) (i : Nat) (hi : i < ks.length)
    (he : keyCol null valueAt nodeIds props evalC active ks[i] = .error ()) :
    extractKeys null valueAt nodeIds props evalC active ks = .error () := by
  cases h : extractKeys null valueAt nodeIds props evalC active ks with
  | error e => cases e; rfl
  | ok cols =>
    obtain ⟨hl, hg⟩ := mapM_ok_get _ _ _ h
    have := hg i hi (by omega); rw [he] at this; cases this

/-- **`extract_agg_input_columns`**: one column per aggregate, `[]` for `count(*)`, the
variable's values for a variable input, the evaluator's column otherwise; an evaluation error
is returned as is. -/
theorem extractAggs_spec (evalC : Ex Z → Except String (List Z)) (active : List Nat)
    (as : List (VAgg Z)) (cols : List (List Z))
    (h : extractAggs null valueAt evalC active as = .ok cols) :
    cols.length = as.length ∧ ∀ i (h1 : i < as.length) (h2 : i < cols.length),
      aggCol null valueAt evalC active as[i].input = .ok cols[i] ∧
      (as[i].input = none → cols[i] = []) := by
  obtain ⟨hl, hg⟩ := mapM_ok_get _ _ _ h
  refine ⟨hl, fun i h1 h2 => ⟨hg i h1 h2, fun hn => ?_⟩⟩
  have := hg i h1 h2
  rw [hn] at this; simp [aggCol] at this; exact this

end Extract

/-! ## Per-group output row (aggregate.rs, `AggregateOp::next`, since #3579) -/

def updAll (env : Env Z) (l : List (Nat × Z)) : Env Z := l.foldl (fun a p => upd a p.1 p.2) env

/-- A key = (output name, `Some original_var` when the key tree is a bare variable). -/
structure KeySpec where
  name : Nat
  orig : Option Nat

/-- `eval_env` (aggregate.rs since #3579): the group's accumulator row `acc` (accumulators, and
the slots / first-row variables of the implicit grouping keys written when the group was
created), then each grouping key that is a bare variable at its pre-projection id. It holds
only ids of the scope *before* the projection: the key row `key` (new-scope ids) is not merged
in, so a new-scope key at id `N` is never read as the old-scope variable `N` (#3571). -/
def evalEnv (keys : List KeySpec) (key acc : Env Z) : Env Z :=
  keys.foldl (fun c k => match k.orig, key k.name with
    | some o, some v => upd c o v
    | _, _ => c) acc

/-- One item of the loop: its name and its value over `env`, or the evaluation error. -/
def evalItem {E : Type} (ev : Ex Z → Env Z → Except E Z) (env : Env Z) (p : Nat × Ex Z) :
    Except E (Nat × Z) :=
  match ev p.2 env with
  | .ok v => .ok (p.1, v)
  | .error e => .error e

/-- The evaluation loop of `next` (aggregate.rs since #3579): every item (the aggregations, or
`implicit.items` with each implicit key replaced by `slot_read`: its slot, or for a guarded key
`CASE WHEN ok THEN slot ELSE <subtree> END`) is evaluated
over the same `eval_env`; nothing is written back between items (#3375). Returns the outputs
in order, or the first error. -/
def finishEval {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc : Env Z) : Except E (List (Nat × Z)) :=
  aggs.mapM (evalItem ev (evalEnv keys key acc))

/-- The emitted row (aggregate.rs since #3579): `out = key` (the projected keys and the
`copy_from_parent` copies), then every output inserted last, so an output wins over a key that
shares its id. No accumulator and no pre-projection key alias is written. Every slot of it is
bound (`Row::insert` sets the bit). -/
def finishGroup {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc : Env Z) : Except E (Env Z) :=
  match finishEval ev keys aggs key acc with
  | .error e => .error e
  | .ok outs => .ok (updAll key outs)

theorem finishEval_spec {E : Type} (ev : Ex Z → Env Z → Except E Z) (env : Env Z)
    (aggs : List (Nat × Ex Z)) (outs : List (Nat × Z))
    (h : aggs.mapM (evalItem ev env) = .ok outs) :
    outs.map Prod.fst = aggs.map Prod.fst ∧
      ∀ p ∈ aggs, ∀ v, ev p.2 env = .ok v → (p.1, v) ∈ outs := by
  induction aggs generalizing outs with
  | nil =>
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h; simp
  | cons p ps ih =>
    simp only [List.mapM_cons, bind, Except.bind] at h
    cases hv : ev p.2 env with
    | error e => simp [evalItem, hv] at h
    | ok val =>
      simp only [evalItem, hv] at h
      cases hps : ps.mapM (evalItem ev env) with
      | error e => simp [hps] at h
      | ok outs' =>
        simp only [hps, pure, Except.pure, Except.ok.injEq] at h
        subst h
        obtain ⟨hl, hm⟩ := ih outs' hps
        refine ⟨by simp [hl], fun q hq v hqv => ?_⟩
        rcases List.mem_cons.mp hq with rfl | hq'
        · rw [hv] at hqv; cases hqv; exact List.mem_cons_self ..
        · exact List.mem_cons_of_mem _ (hm q hq' v hqv)

/-- `finishEval` returns one output per item, in order, and each is the item evaluated over
`eval_env`. -/
theorem finishEval_outs {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc : Env Z) (outs : List (Nat × Z))
    (h : finishEval ev keys aggs key acc = .ok outs) :
    outs.map Prod.fst = aggs.map Prod.fst ∧
      ∀ p ∈ aggs, ∀ v, ev p.2 (evalEnv keys key acc) = .ok v → (p.1, v) ∈ outs :=
  finishEval_spec ev _ aggs outs h

theorem updAll_get (env : Env Z) (l : List (Nat × Z)) (n : Nat) (v : Z)
    (hn : (l.map Prod.fst).Nodup) (hm : (n, v) ∈ l) : updAll env l n = some v := by
  induction l generalizing env with
  | nil => simp at hm
  | cons p ps ih =>
    simp only [updAll, List.foldl_cons] at *
    simp only [List.map_cons, List.nodup_cons] at hn
    rcases List.mem_cons.mp hm with rfl | hm'
    · -- p = (n, v); later writes never touch n
      have keep : ∀ (l : List (Nat × Z)) (e : Env Z), (∀ q ∈ l, q.1 ≠ n) → e n = some v →
          l.foldl (fun a p => upd a p.1 p.2) e n = some v := by
        intro l; induction l with
        | nil => intro e _ he; exact he
        | cons q qs ihq =>
          intro e hq he; simp only [List.foldl_cons]
          apply ihq _ (fun r hr => hq r (List.mem_cons_of_mem _ hr))
          have := hq q (List.mem_cons_self ..)
          simp [upd, Ne.symm this, he]
      apply keep ps _ (fun q hq he => hn.1 (by have := List.mem_map_of_mem (f := Prod.fst) hq; rw [he] at this; exact this))
      simp [upd]
    · exact ih _ hn.2 hm'

/-- `updAll` leaves a slot no listed name touches. -/
theorem updAll_other (env : Env Z) (l : List (Nat × Z)) (n : Nat) (hn : n ∉ l.map Prod.fst) :
    updAll env l n = env n := by
  induction l generalizing env with
  | nil => rfl
  | cons p ps ih =>
    rw [List.map_cons, List.mem_cons, not_or] at hn
    have := ih (upd env p.1 p.2) hn.2
    unfold updAll at this ⊢
    rw [List.foldl_cons, this]
    simp [upd]; intro h; exact absurd h hn.1

/-- **Output bindings win** (aggregate.rs): on success, with distinct output
names, every aggregate output name is bound to the value computed for it — even when a key
shares its id. -/
theorem finishGroup_outputs {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc out : Env Z)
    (hnd : (aggs.map Prod.fst).Nodup)
    (h : finishGroup ev keys aggs key acc = .ok out) :
    ∃ outs : List (Nat × Z), outs.map Prod.fst = aggs.map Prod.fst ∧
      ∀ n v, (n, v) ∈ outs → out n = some v := by
  unfold finishGroup at h
  cases hc : finishEval ev keys aggs key acc with
  | error e => rw [hc] at h; cases h
  | ok outs =>
    rw [hc] at h
    simp only [Except.ok.injEq] at h
    have hl := (finishEval_outs ev keys aggs key acc _ hc).1
    refine ⟨outs, hl, fun n v hm => ?_⟩
    rw [← h]
    exact updAll_get _ _ n v (by rw [hl]; exact hnd) hm

/-- **Each output is its item over `eval_env`** (#3375 fixed by #3579): on success, with distinct
output names, an item whose expression evaluates to `v` over `eval_env` is bound to `v`; no other
item's output is read in between. -/
theorem finishGroup_outputs_eval {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc out : Env Z)
    (hnd : (aggs.map Prod.fst).Nodup)
    (h : finishGroup ev keys aggs key acc = .ok out) :
    ∀ p ∈ aggs, ∀ v, ev p.2 (evalEnv keys key acc) = .ok v → out p.1 = some v := by
  intro p hp v hv
  unfold finishGroup at h
  cases hc : finishEval ev keys aggs key acc with
  | error e => rw [hc] at h; cases h
  | ok outs =>
    rw [hc] at h
    simp only [Except.ok.injEq] at h
    obtain ⟨hl, hm⟩ := finishEval_outs ev keys aggs key acc _ hc
    rw [← h]
    exact updAll_get _ _ _ v (by rw [hl]; exact hnd) (hm p hp v hv)

/-- An evaluation error of any aggregation expression aborts the group with that error. -/
theorem finishGroup_err {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (key acc : Env Z) (n : Nat) (t : Ex Z) (e : E)
    (he : ∀ env, ev t env = .error e) :
    finishGroup ev keys [(n, t)] key acc = .error e := by
  simp [finishGroup, finishEval, evalItem, bind, Except.bind, List.mapM_cons, he]

/-- **Every grouping key is bound (#3150; since #3579 the row starts as the key row).** A key
whose name is not an aggregate output name is bound to its key value on the emitted row, a null
key included. The premise that no key name is an output name is the binder's (the projected
items get distinct ids `0, 1, …` in the new scope, binder.rs, `bind_projection`). Keys do not
overwrite each other: `key` is one row, so `WITH 1 AS a, 2 AS b RETURN b AS x, a AS y, count(*)`
keeps `x = 2, y = 1` (`keysBound_swap_3522`). -/
theorem finishGroup_keys_bound {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc out : Env Z)
    (hdisj : ∀ k ∈ keys, k.name ∉ aggs.map Prod.fst)
    (h : finishGroup ev keys aggs key acc = .ok out) :
    ∀ k ∈ keys, ∀ v, key k.name = some v → out k.name = some v := by
  intro k hk v hv
  unfold finishGroup at h
  cases hc : finishEval ev keys aggs key acc with
  | error e => rw [hc] at h; cases h
  | ok outs =>
    rw [hc] at h
    simp only [Except.ok.injEq] at h
    have hl := (finishEval_outs ev keys aggs key acc _ hc).1
    rw [← h, updAll_other _ _ _ (by rw [hl]; exact hdisj k hk)]
    exact hv

/-- **The emitted row binds only the new scope (#3333, #3368, #3369, #3372 fixed by #3579).** A
slot that is neither in the key row nor an output name is unbound on the emitted row: no
accumulator and no pre-projection key alias leaks into ids the next clause reuses. -/
theorem finishGroup_only_scope {E : Type} (ev : Ex Z → Env Z → Except E Z) (keys : List KeySpec)
    (aggs : List (Nat × Ex Z)) (key acc out : Env Z)
    (h : finishGroup ev keys aggs key acc = .ok out) :
    ∀ j, key j = none → j ∉ aggs.map Prod.fst → out j = none := by
  intro j hk hj
  unfold finishGroup at h
  cases hc : finishEval ev keys aggs key acc with
  | error e => rw [hc] at h; cases h
  | ok outs =>
    rw [hc] at h
    simp only [Except.ok.injEq] at h
    have hl := (finishEval_outs ev keys aggs key acc _ hc).1
    rw [← h, updAll_other _ _ _ (by rw [hl]; exact hj)]
    exact hk

/-! ## `next` after consumption (aggregate.rs) -/

def BATCH_SIZE : Nat := 1024

/-- Pack up to `n` finished groups; the first failing group aborts the call
(`return Some(Err(e))`, aggregate.rs). Returns (packed rows or error, rest). -/
def pack {G R E : Type} (fin : G → Except E R) : Nat → List G → List R → Except E (List R) × List G
  | 0, gs, acc => (.ok acc, gs)
  | _, [], acc => (.ok acc, [])
  | n + 1, g :: gs, acc => match fin g with
    | .ok r => pack fin n gs (acc ++ [r])
    | .error e => (.error e, gs)

structure NextSt (E G : Type) where
  errors : List E
  groups : List G

-- RUST graph/src/runtime/ops/aggregate.rs `<AggregateOp as Iterator>::next` [PROVEN] aggNext/finishGroup (since #3579: every item over the old-scope-only evalEnv, row = key row then outputs): aggNext_error_first, aggNext_ok, drain_all, finishGroup_outputs, finishGroup_outputs_eval, finishGroup_err, finishGroup_keys_bound, finishGroup_only_scope; keyed_empty, keyless_one_row; with binder ids (SlotReuse projLayout, finishVals/cell) AggRowSpec holds: aggRowSpec_main, aggRowSpec_layout, outputsOwnAcc_main, keysBound_main, emitsOnlyScope_main; #3375/#3333/#3369/#3368 fixed by #3579: fixed3579_3375_sum_own_acc, fixed3579_3375_avg, fixed3579_3333_next_var_free, fixed3579_3369_merge_slot_free, fixed3579_3368_merge_slot_free; fixed3522_null_key_bound, keysBound_swap_3522
/-- One call: drain an error first, then emit up to `BATCH_SIZE` groups, `None` when empty. -/
def aggNext {G R E : Type} (fin : G → Except E R) (s : NextSt E G) :
    Option (Except E (List R)) × NextSt E G :=
  match s.errors with
  | e :: es => (some (.error e), { s with errors := es })
  | [] =>
    match pack fin BATCH_SIZE s.groups [] with
    | (.error e, gs) => (some (.error e), { s with groups := gs })
    | (.ok rows, gs) => (if rows.isEmpty then none else some (.ok rows), { s with groups := gs })

/-- Errors are reported first, one per call, groups untouched. -/
theorem aggNext_error_first {G R E : Type} (fin : G → Except E R) (e : E) (es : List E) (gs : List G) :
    aggNext fin ⟨e :: es, gs⟩ = (some (.error e), ⟨es, gs⟩) := rfl

theorem pack_ok {G R E : Type} (fin : G → Except E R) (f : G → R) (hok : ∀ g, fin g = .ok (f g)) :
    ∀ n gs acc, pack fin n gs acc =
      (.ok (acc ++ (gs.take n).map fun g => f g), gs.drop n)
  | 0, gs, acc => by simp [pack]
  | n + 1, [], acc => by simp [pack]
  | n + 1, g :: gs, acc => by
    simp only [pack, hok g]
    rw [pack_ok fin f hok n gs (acc ++ [f g])]
    simp

/-- With error-free finishing, a call emits exactly the next `min(1024, remaining)` groups
in iteration order and returns `None` only when no group remains. -/
theorem aggNext_ok {G R E : Type} (fin : G → Except E R) (f : G → R) (hok : ∀ g, fin g = .ok (f g))
    (gs : List G) :
    aggNext fin ⟨[], gs⟩ =
      (if gs.isEmpty then none
       else some (.ok ((gs.take BATCH_SIZE).map fun g => f g)),
       ⟨[], gs.drop BATCH_SIZE⟩) := by
  unfold aggNext
  simp only [pack_ok fin f hok, List.nil_append]
  cases gs with
  | nil => rfl
  | cons g gs => simp [BATCH_SIZE]

/-- Draining `next` to exhaustion yields every group exactly once, in order. -/
def drain {G R : Type} (f : G → R) : Nat → List G → List R
  | 0, _ => []
  | fuel + 1, gs => if gs.isEmpty then [] else
      (gs.take BATCH_SIZE).map (fun g => f g) ++ drain f fuel (gs.drop BATCH_SIZE)

theorem drain_all {G R : Type} (f : G → R) :
    ∀ fuel (gs : List G), gs.length ≤ fuel * BATCH_SIZE →
      drain f fuel gs = gs.map fun g => f g
  | 0, gs, h => by
    have : gs = [] := List.eq_nil_of_length_eq_zero (Nat.le_zero.mp (by simpa using h))
    subst this; rfl
  | fuel + 1, gs, h => by
    unfold drain
    cases gs with
    | nil => rfl
    | cons g gs' =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false]
      have h' : (g :: gs').length ≤ fuel * BATCH_SIZE + BATCH_SIZE := by
        simpa [Nat.add_mul] using h
      rw [drain_all f fuel _ (by rw [List.length_drop]; omega)]
      rw [← List.map_append, List.take_append_drop]

end FalkorAggOps.AggPlan
