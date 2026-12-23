import FalkorOptimizer.CallBoundary
import FalkorOptimizer.Passes
import FalkorOptimizer.SeekRewrite
import FalkorOptimizer.References
import FalkorOptimizer.PushPlan
/-!
# What mutation testing found unpinned

Both sides of an aggregate's projection pair count as a read, and when a filter may be routed
by the outer row's variables.
-/
namespace Falkor.Opt.Pinned
open Falkor.Opt Falkor.Opt.Refs

/-- An aggregation reads both the source and the target of each pair it carries through. -/
theorem refsNew_aggregate_projection (ns : List Var) (ks as : List (Var × Ex))
    (ps : List (Var × Var)) (c : Var × Var) (hc : c ∈ ps) :
    refsNew (.aggregate ns ks as ps) c.1 = true ∧ refsNew (.aggregate ns ks as ps) c.2 = true := by
  have h1 : ps.any (fun d => d.1 == c.1 || d.2 == c.1) = true :=
    List.any_eq_true.mpr ⟨c, hc, by simp⟩
  have h2 : ps.any (fun d => d.1 == c.2 || d.2 == c.2) = true :=
    List.any_eq_true.mpr ⟨c, hc, by simp⟩
  simp only [refsNew, h1, h2, Bool.or_true, and_self]

open PushPlan in
/-- A branch that reads the outer row (it holds an `Argument`) is routed with the outer
variables added to its own. -/
theorem avail_with_argument (inh : List Falkor.Opt.Var) (k : PushPlan.Op) (hi : inh ≠ [])
    (ha : hasArg k = true) (hr : (info k).2 = false) :
    avail inh k = (info k).1 ++ inh := by
  unfold avail
  cases h : info k with
  | mk vs reset =>
    rw [h] at hr
    simp at hr
    simp [hr, ha, hi]

open PushPlan in
/-- A join reads the outer row when either side does; an empty plan never does. -/
theorem hasArg_apply (l r : PushPlan.Op) :
    (hasArg (.apply l r) = true ↔ hasArg l = true ∨ hasArg r = true) ∧ hasArg .unit = false := by
  simp [hasArg]

open PushPlan in
/-- Only a branch that does not reset the row, holds an `Argument` and has something outer to
read gets the outer variables. -/
theorem avail_without_outer (inh : List Falkor.Opt.Var) (k : PushPlan.Op)
    (h : inh = [] ∨ (info k).2 = true ∨ hasArg k = false) : avail inh k = (info k).1 := by
  unfold avail
  cases hi : info k with
  | mk vs reset =>
    rw [hi] at h
    rcases h with h | h | h
    · simp [h]
    · simp at h; simp [h]
    · simp [h]

open PushPlan in
/-- A branch with its own output resets the row. -/
theorem info_resets (k : PushPlan.Op) (o : List Falkor.Opt.Var) (h : branchOut k = some o) :
    info k = (o, true) := by simp [info, h]

open PushPlan in
/-- Only `Apply` is a join, and the second branch of a join sees the first one's variables while
the first sees nothing. -/
theorem join_inherits (l r : PushPlan.Op) (inh : List Falkor.Opt.Var) :
    isApply (.apply l r) = true ∧ isApply .argument = false ∧
    childInh (.apply l r) 0 inh = [] ∧ childInh (.apply l r) 1 inh = bv l := by
  simp [isApply, childInh]

/-- A plan reads the outer row when it or any child is an `Argument`. -/
theorem seek_hasArg (cs : List Seek.Plan) (c : Seek.Plan) :
    Seek.hasArg (.node .argument cs) = true ∧ Seek.hasArgL [] = false ∧
    (Seek.hasArgL (c :: cs) = true ↔ Seek.hasArg c = true ∨ Seek.hasArgL cs = true) := by
  simp [Seek.hasArg, Seek.hasArgL]

/-- A conjunct moves into the index-seek rewrite only if it reads the scanned node, reads
another branch, and reads nothing else. -/
theorem movedPred_iff (p : Nat) (others : List Nat) (c : Falkor.Opt.Expr) :
    Seek.movedPred p others c = true ↔
      p ∈ Seek.exprVars c ∧ (∃ v ∈ Seek.exprVars c, v ∈ others) ∧
      ∀ v ∈ Seek.exprVars c, v = p ∨ v ∈ others := by
  simp [Seek.movedPred, and_assoc]

/-- No filter looks through a write operator. -/
theorem writes_block_filters :
    [Passes.Kind.create, .delete, .set, .remove, .commit, .forEach].all Passes.excludedChild
      = true := by decide

/-- A conjunct is pushable when each of its variables is provided by the child or inherited;
either is enough. -/
theorem pushable_iff (cv ch inh : List Nat) :
    Pr2845.pushable cv ch inh = true ↔ ∀ v ∈ cv, v ∈ ch ∨ v ∈ inh := by
  simp [Pr2845.pushable]

/-- The variable difference is taken by id. -/
theorem idsMinus_mem (xs ys : List Falkor.Opt.Var) (v : Falkor.Opt.Var) :
    v ∈ PushPlan.idsMinus xs ys ↔ v ∈ xs ∧ ∀ y ∈ ys, y.id ≠ v.id := by
  simp [PushPlan.idsMinus]

end Falkor.Opt.Pinned
