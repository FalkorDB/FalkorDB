/-
# `fuse_anonymous_traverse` skips a plan with a `Delete` (#3577)

`fuse_anonymous_traverse.rs`: before looking for a fusable pair, the pass returns when any
operator of the plan is `IR::Delete`. Within a commit segment a deleted node or edge stays in
the matrices; the unfused chain of CondTraverses skips pending-deleted endpoints at every hop
(`CondTraverseOp::process_pairs`), while the fused product `F·A1·…·An` can only filter its
seed and its final destination (`expand_batch`). So:

- `fusesD_spec`: the pass fuses a pair only in a plan with no `Delete`, and only when
  `can_fuse` holds (`canFuse_spec` gives the preconditions of `fuse_same_support`);
- `unfusedP_nil`, `fusedP_nil`, `fuse_same_support_nil`: with nothing deleted the
  pending-aware chains are the committed ones, so fusion keeps the rows (`fuse_same_support`);
- `fusedP_sees_deleted_middle`: with a deleted intermediate the fused product would still
  reach past it, which the guard rules out.
-/
import FalkorOptimizer.References2
import FalkorOptimizer.Passes
import FalkorOptimizer.Helpers

namespace Falkor.Opt.FuseDelete

open Falkor.Opt Falkor.Opt.Refs Falkor.Opt.Passes

def isDelete : IR → Bool
  | .delete _ => true
  | _ => false

/-- `plan.root().indices_with(traverser).any(|idx| matches!(.., IR::Delete { .. }))`. -/
def hasDelete (plan : Plan) : Bool := plan.ops.any isDelete

/-- The pass's decision for a (parent, child) CondTraverse pair of `plan`: the `Delete` guard,
then `can_fuse` with `intermediate_unreferenced` = no operator of the plan reads the variable. -/
def fusesD (plan : Plan) (p c : CT) : Bool :=
  !hasDelete plan && canFuse p c (fun v => !wholeRead refsNew plan v)

theorem fusesD_spec (plan : Plan) (p c : CT) (h : fusesD plan p c = true) :
    (∀ ir ∈ plan.ops, isDelete ir = false) ∧
      canFuse p c (fun v => !wholeRead refsNew plan v) = true := by
  simp only [fusesD, hasDelete, Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false] at h
  exact ⟨fun ir hir => by simpa using h.1 ir hir, h.2⟩

/-- A plan with a `Delete` is never fused. -/
theorem fusesD_delete (plan : Plan) (p c : CT) (h : hasDelete plan = true) :
    fusesD plan p c = false := by
  simp [fusesD, h]

/-! ## Pending-aware chains (`D` = pending-deleted nodes) -/

/-- One collapsed hop that skips pending-deleted endpoints (`process_pairs`). -/
def travCollapsedP (D : List Nat) (E : List (Nat × Nat)) (a : Nat) : List Nat :=
  if D.contains a then [] else ((out E a).filter fun b => !D.contains b).eraseDups

/-- Two unfused hops: each one skips deleted nodes, the middle included. -/
def unfusedP (D : List Nat) (E : List (Nat × Nat)) (a : Nat) : List Nat :=
  (travCollapsedP D E a).flatMap (travCollapsedP D E)

/-- The fused product: seed and final destination filtered, the middle not (`expand_batch`). -/
def fusedP (D : List Nat) (E : List (Nat × Nat)) (a : Nat) : List Nat :=
  if D.contains a then []
  else ((((out E a).eraseDups).flatMap (out E)).filter fun b => !D.contains b).eraseDups

theorem filter_true' {α : Type} : ∀ l : List α, l.filter (fun _ => true) = l
  | [] => rfl
  | a :: l => by simp [filter_true' l]

theorem travCollapsedP_nil (E : List (Nat × Nat)) (a : Nat) :
    travCollapsedP [] E a = travCollapsed E a := by
  simp [travCollapsedP, travCollapsed, filter_true']

theorem unfusedP_nil (E : List (Nat × Nat)) (a : Nat) : unfusedP [] E a = unfused E a := by
  have : travCollapsedP [] E = travCollapsed E := funext (travCollapsedP_nil E)
  simp [unfusedP, unfused, this]

theorem fusedP_nil (E : List (Nat × Nat)) (a : Nat) : fusedP [] E a = fused E a := by
  simp [fusedP, fused, travCollapsed, filter_true']

/-- With nothing deleted (the only case the guard lets fuse), fusion keeps the rows. -/
theorem fuse_same_support_nil (E : List (Nat × Nat)) (a c : Nat) :
    c ∈ fusedP [] E a ↔ c ∈ unfusedP [] E a := by
  rw [fusedP_nil, unfusedP_nil]; exact fuse_same_support E a c

/-- Why the guard: `0→1→2` with `1` pending-deleted. The unfused chain stops at `1`, the
fused product still reaches `2`. -/
theorem fusedP_sees_deleted_middle :
    unfusedP [1] [(0, 1), (1, 2)] 0 = [] ∧ fusedP [1] [(0, 1), (1, 2)] 0 = [2] := by
  decide

end Falkor.Opt.FuseDelete
