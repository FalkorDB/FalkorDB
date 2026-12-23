import FalkorBinder.Scopes
import FalkorBinder.BindExpr
import FalkorBinder.BindIR
import FalkorBinder.Pattern
import FalkorBinder.Projection
import FalkorBinder.Types
import FalkorBinder.Fold
/-!
# What mutation testing found unpinned

When the binder rejects an expression, which clauses may reuse a name, and what it leaves
behind after a projection.
-/
namespace FalkorBinder.Pinned
open FalkorBinder

/-! ### `bind_expr_node`: the three rejections -/

/-- A property read is rejected exactly when its subject is a path that is not a
variable-length relationship. -/
theorem prop_rejected_iff (C : Ctx) (st st1 : St) (locals : List Env) (k : Name) (cs : List NE)
    (bs : List BE) (h : bindL C st locals cs = .ok (bs, st1)) :
    (bindNode C st locals (.prop k cs)).isOk = false ↔
      ∃ v, firstVar bs = some v ∧ v.ty = .path ∧ (v.scope, v.id) ∉ C.varlen := by
  simp only [bindNode, h]
  cases firstVar bs with
  | none => simp [Except.isOk, Except.toBool]
  | some v =>
    simp only [Option.some.injEq, exists_eq_left']
    split <;> simp_all [Except.isOk, Except.toBool]

/-- A function call is rejected exactly when it is `exists` of a traversal pattern, or a
variable argument has an incompatible declared type and the function is not `hasLabels`. -/
theorem func_rejected_iff (C : Ctx) (st st1 : St) (locals : List Env) (name : Name)
    (tys : List Ty) (cs : List NE) (bs : List BE) (h : bindL C st locals cs = .ok (bs, st1)) :
    (bindNode C st locals (.func name tys cs)).isOk = false ↔
      (name = "exists" ∧ ∃ vs, BE.pattern vs ∈ bs) ∨
      (name ≠ "hasLabels" ∧ ∃ t v, (t, BE.var v) ∈ tys.zip bs ∧ C.compat v.ty t = false) := by
  have hp : (bs.any (fun b => match b with | .pattern _ => true | _ => false)) = true
      ↔ ∃ vs, BE.pattern vs ∈ bs := by
    rw [List.any_eq_true]
    constructor
    · rintro ⟨b, hb, hm⟩
      cases b <;> simp at hm
      exact ⟨_, hb⟩
    · rintro ⟨vs, hv⟩
      exact ⟨_, hv, rfl⟩
  have hv : ((tys.zip bs).any fun tb => match tb.2 with
        | .var v => !C.compat v.ty tb.1
        | _ => false) = true
      ↔ ∃ t v, (t, BE.var v) ∈ tys.zip bs ∧ C.compat v.ty t = false := by
    rw [List.any_eq_true]
    constructor
    · rintro ⟨⟨t, b⟩, hb, hm⟩
      cases b <;> simp at hm
      exact ⟨t, _, hb, hm⟩
    · rintro ⟨t, v, hm, hc⟩
      exact ⟨_, hm, by simp [hc]⟩
  rw [← hp, ← hv]
  simp only [bindNode, h]
  split
  · rename_i h1; simp only [Except.isOk, Except.toBool, true_iff]; exact Or.inl h1
  split
  · rename_i h2; simp only [Except.isOk, Except.toBool, true_iff]; exact Or.inr h2
  · rename_i h1 h2
    simp only [Except.isOk, Except.toBool, Bool.true_eq_false, false_iff, not_or]
    exact ⟨h1, h2⟩

/-! ### `bind_ir`: `LOAD CSV` and `FOREACH` may reuse a name -/

/-- `LOAD CSV … AS x` with `x` already in scope keeps that variable. -/
theorem loadCsv_reuses (S : Subs) (st st1 : St) (p d : NE) (x : Name) (v : Var)
    (he : seqE S.expr st [p, d] = .ok st1) (hx : st1.cur.find? x = some v) :
    bindIR S st (.loadCsv p d x) = .ok st1 := by
  have ht : ensureType v.ty .any = true := by simp [ensureType]
  simp [bindIR, he, defineName, hx, ht]

/-- `FOREACH (x IN …)` with `x` already in scope is accepted. -/
theorem foreach_reuses (S : Subs) (st st1 : St) (l : NE) (x : Name) (v : Var)
    (he : S.expr st l = .ok st1) (hx : st1.cur.find? x = some v) :
    (bindIR S st (.foreach l x [])).isOk = true := by
  have ht : ensureType v.ty .any = true := by simp [ensureType]
  simp [bindIR, he, defineName, hx, ht, bindIR.bindIRs, Except.isOk, Except.toBool]

/-! ### `bind_graph` -/

/-- A relationship's inline attributes are checked too: a name nothing declares is an error. -/
theorem rel_attr_unknown_rejected :
    (rustBind [] [.node "a" [], .rel "r" ["nope"], .node "b" []]).isOk = false := by decide

/-- A pattern predicate may name a variable of unknown type that already exists, and reads that
variable instead of declaring a second one. -/
theorem pattern_reuses_name (st : St) (n : Name) (v : Var) (h : st.cur.find? n = some v)
    (hv : v.ty = .any) : bindNames st [.named n] = .ok (st, [v]) := by
  have ht : ensureType v.ty .any = true := by simp [hv, ensureType]
  simp [bindNames, defineAlias, defineName, h, ht]

/-! ### Constant folding -/

open Fold in
/-- A call is folded to a constant only when its arguments have the declared number and types. -/
theorem foldCall_checks (f : List FalkorBinder.Fold.Val → Except String FalkorBinder.Fold.Val)
    (arity : Nat) (typeOk : List FalkorBinder.Fold.Val → Bool) (cs : List FE)
    (v : FalkorBinder.Fold.Val) (h : foldCall (some f) arity typeOk cs = some v) :
    ∃ args, collectConstArgs cs = some args ∧ args.length = arity ∧ typeOk args = true ∧
      f args = .ok v := by
  simp only [foldCall] at h
  cases hc : collectConstArgs cs with
  | none => rw [hc] at h; simp at h
  | some args =>
    rw [hc] at h
    simp only at h
    split at h
    · rename_i hok
      cases hf : f args with
      | error e => rw [hf] at h; simp at h
      | ok w =>
        rw [hf] at h
        simp only [Option.some.injEq] at h
        exact ⟨args, rfl, hok.1, hok.2, by rw [hf, h]⟩
    · simp at h

open Fold in
/-- In a map literal a later duplicate key wins. -/
theorem lastLookup_last (es : List (String × FE)) (k : String) (v : FE) :
    lastLookup (es ++ [(k, v)]) k = some v := by
  simp [lastLookup]

/-! ### `bind_projection` -/

/-- After `WITH` / `RETURN` the parent scope is no longer visible and no parent copy is
pending. -/
theorem projection_leaves_no_parent (st st' : St) (p : Proj) (h : bindProjection st p = .ok st') :
    st'.useParent = false ∧ st'.p2c = [] ∧ st'.cfp = [] := by
  unfold bindProjection at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (cases h; done)
    | (cases h; exact ⟨rfl, rfl, rfl⟩)

/-! ### Boolean operands -/

open Types in
/-- Every child of a node is validated: one bad child fails the whole expression. -/
theorem validateAll_iff : ∀ cs : List TE, validateAll cs = true ↔ ∀ c ∈ cs, validate c = true
  | [] => by simp [validateAll]
  | c :: cs => by simp [validateAll, validateAll_iff cs]

open Types in
/-- `AND`, `OR`, `XOR` and `NOT` refuse an operand that cannot be a boolean. -/
theorem logical_refuses_int (k : TK) (hk : k = .and ∨ k = .or ∨ k = .xor ∨ k = .not)
    (cs : List TE) : validate (.node k [.node (.const .int) cs]) = false := by
  rcases hk with rfl | rfl | rfl | rfl <;> cases cs <;>
    simp [validate, isLogical, mayBoolAll, mayBool]

open Types in
/-- A pattern, `shortestPath` or a regex match may be a boolean operand. -/
theorem pattern_and_regex_are_boolean (cs : List TE) :
    mayBool (.node .pattern cs) = true ∧ mayBool (.node .shortestPath cs) = true ∧
    mayBool (.node .regex cs) = true := by
  cases cs <;> simp [mayBool]

/-- A `CALL` body, with or without `UNION`, binds into the scope just above the live outer
ones. -/
theorem callBodyScope_eq (n : Nat) : callBodyScope n true = n ∧ callBodyScope n false = n := by
  simp [callBodyScope, unionBranchStack, queryBodyStack]

end FalkorBinder.Pinned
