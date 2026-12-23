import PendingCommit.NameMap
import PendingCommit.PendingAttrs
import PendingCommit.PendingDeg
import PendingCommit.UniqueIndex
import PendingCommit.PendingCommitOp
import PendingCommit.CancelRust
/-!
# What mutation testing found unpinned

Staged writes reach the graph, the type and nesting limits, and the name table tags.
-/
namespace PendingCommit.Pinned
open PendingCommit

/-- `NameMap::tag`: labels 0, relationship types 1, property keys 2, so the three tables never
share a tag. -/
theorem kind_tags :
    NameMap.Kind.labels.tag = 0 ∧ NameMap.Kind.relTypes.tag = 1 ∧ NameMap.Kind.propKeys.tag = 2 :=
  ⟨rfl, rfl, rfl⟩

/-- A list at nesting depth 4096 is still checked element by element; depth 4097 is refused. -/
theorem list_depth_limit (items : List PA.PV) :
    PA.validateListProperty items 4096 = PA.validateItems 4096 items ∧
    PA.validateListProperty items 4097 = .error .nesting := by
  simp [PA.validateListProperty, PA.MAX_VALUE_NESTING]

open PC in
/-- What a commit staged is written: each non-empty group of new node and relationship
properties and of labels is handed to the graph. -/
theorem staged_writes_reach_graph {G : Type} (o : GOps G) (p : PS.P) (c : CS G) :
    (p.newN ≠ [] → (stNewN o p c).g = (o.importNodeAttrs c.g p.newN).1) ∧
    (p.newR ≠ [] → (stNewR o p c).g = (o.importRelAttrs c.g p.newR).1) ∧
    (p.setL ≠ [] → p.remL = [] →
      (stLabels o p c).map (·.g) = some (o.setLabels c.g (PA.flatten p.setL).1 (PA.flatten p.setL).2)) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h hr => ?_⟩
  · simp [stNewN, h]
  · simp [stNewR, h]
  · simp [stLabels, h, hr]

open PC in
/-- Staged existing-entity updates and deletions reach the graph, and fail when the graph
refuses them. -/
theorem staged_updates_reach_graph {G : Type} (o : GOps G) (p : PS.P) (c : CS G) :
    (p.existN ≠ [] → (stExistN o p c).map (·.g) = (o.setNodeAttrs c.g p.existN).map (·.1)) ∧
    (p.existR ≠ [] → (stExistR o p c).map (·.g) = (o.setRelAttrs c.g p.existR).map (·.1)) ∧
    (p.deletedN ≠ [] → (stDelNodes o p c).map (·.g) = o.deleteNodes c.g p.deletedN) ∧
    (p.deletedN ≠ [] →
      (stImplicit o p c).map (·.g) = (o.implicitEdges c.g p.deletedN p.deletedR).map (·.1)) ∧
    (p.deletedR ≠ [] → (stExplicit o p c).map (·.g) = (o.deleteRels c.g p.deletedR).map (·.1)) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
  · simp [stExistN, h, Function.comp_def]
  · simp [stExistR, h, Function.comp_def]
  · simp [stDelNodes, h, Function.comp_def]
  · simp [stImplicit, h, Function.comp_def]
  · simp [stExplicit, h, Function.comp_def]

open PC in
/-- The "properties set" and "properties removed" statistics grow by exactly what the graph
reports for each group of writes, new entities and existing ones alike. -/
theorem property_statistics {G : Type} (o : GOps G) (p : PS.P) (c : CS G) :
    (p.newN ≠ [] → (stNewN o p c).s.propsSet = c.s.propsSet + (o.importNodeAttrs c.g p.newN).2) ∧
    (p.newR ≠ [] → (stNewR o p c).s.propsSet = c.s.propsSet + (o.importRelAttrs c.g p.newR).2) ∧
    (p.existN ≠ [] → (stExistN o p c).map (fun d => (d.s.propsSet, d.s.propsRemoved)) =
      (o.setNodeAttrs c.g p.existN).map
        (fun r => (c.s.propsSet + r.2.2, c.s.propsRemoved + r.2.1))) ∧
    (p.existR ≠ [] → (stExistR o p c).map (fun d => (d.s.propsSet, d.s.propsRemoved)) =
      (o.setRelAttrs c.g p.existR).map
        (fun r => (c.s.propsSet + r.2.2, c.s.propsRemoved + r.2.1))) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
  · simp [stNewN, h]
  · simp [stNewR, h]
  · simp [stExistN, h, Function.comp_def]
  · simp [stExistR, h, Function.comp_def]

/-- A new relationship type fits while its id is at most 65534. -/
theorem new_type_ids_fit :
    PS.CancelRust.fitAux [] [0, 1] 65533 [] = true ∧
    PS.CancelRust.fitAux [] [0, 1, 2] 65533 [] = false := by decide

/-- A list is one level deeper than its deepest item. -/
theorem depth_list (xs : List PA.PV) : PA.depth (.list xs) = PA.maxDepth xs + 1 := by
  simp [PA.depth]

/-- The shape check, depth aside, rejects maps, graph entities and paths. -/
theorem not_properties (b : Bool) :
    PA.isValid .map b = false ∧ PA.isValid .node b = false ∧ PA.isValid .rel b = false ∧
    PA.isValid .path b = false ∧ PA.isValid .other b = false := by
  simp [PA.isValid]

/-- A type already registered at the highest id still fits. -/
theorem last_type_id_fits (tys : List Nat) (n : Nat) (h : tys.idxOf? n = some 65534) :
    PS.CancelRust.fitAux tys [n] 0 [] = true := by
  simp [PS.CancelRust.fitAux, h, GQ.maxTypeId]

open PS in
/-- A label counts for an existing node when it is staged on it, or committed and not staged for
removal; every pattern label must. -/
theorem hasLabelsUpd_iff (p : PS.P) (C : Nat → Nat → Bool) (ls : List Nat) (n : Nat) :
    hasLabelsUpd p C ls n = true ↔ ∀ l ∈ ls,
      l ∈ (PA.fget p.setL n).getD [] ∨
        ((PA.fget p.remL n).any (fun r => decide (l ∈ r)) = false ∧ C n l = true) := by
  simp [hasLabelsUpd]

open UQ in
/-- A node constraint holds trivially when its label does not exist, and is really checked when
it does. -/
theorem checkNode2_label {V Q : Type} [DecidableEq V] (ct : PC.CT) (props affected : List Nat)
    (member : Nat → Bool) (present : Nat → Nat → Bool) (attr : Nat → Nat → Option V)
    (isCand : Nat → Bool) (qf : List V → Option Q) (lookup : Q → List Nat) (scan : List Nat) :
    checkNode2 false ct props affected member present attr isCand qf lookup scan = true ∧
    checkNode2 true .mandatory props affected member present attr isCand qf lookup scan =
      checkMandatory props affected member present := by
  simp [checkNode2]

end PendingCommit.Pinned
