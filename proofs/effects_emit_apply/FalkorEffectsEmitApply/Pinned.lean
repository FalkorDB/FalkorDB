import FalkorEffectsEmitApply.CancelGap
/-!
# What mutation testing found unpinned

Which id ranges the replica accepts, and what creating and deleting a node do to its id.
-/
namespace FalkorEA.Pinned
open FalkorEA FalkorEA.CancelGap

/-- The ids taken past the entry boundary must be a run that starts at it: a hole anywhere is
refused. -/
theorem verifyRange_no_holes :
    verifyRange 5 [6, 5] = true ∧ verifyRange 5 [5, 7] = false ∧ verifyRange 5 [6, 7] = false := by
  decide

/-- A deleted node's id goes to the free list, so the node is no longer live. -/
theorem deleteNode_frees (σ : RG) (ids : List Nat) (i : Nat) (h : i ∈ ids) :
    (deleteNode σ ids).free i = true ∧ ¬ (deleteNode σ ids).live i := by
  have : (deleteNode σ ids).free i = true := by simp [deleteNode, h]
  exact ⟨this, fun l => by simp [RG.live, this] at l⟩

/-- Creating a fresh id moves the boundary to just past it. -/
theorem createOne_fresh_bound (σ : RG) (id : Nat) (lbls : List Nat) (h : σ.free id = false) :
    (createOne σ id lbls).bound = max σ.bound (id + 1) := by
  simp [createOne, h]

/-- Attribute ids must be strictly ascending: repeats are refused, short lists accepted. -/
theorem ascB_strict (a : Nat) :
    ascB [] = true ∧ ascB [a] = true ∧ ascB [a, a + 1] = true ∧ ascB [a, a] = false := by
  simp [ascB]

end FalkorEA.Pinned
