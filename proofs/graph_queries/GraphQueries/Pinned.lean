import GraphQueries.SchemaHash
import GraphQueries.Constraints
import GraphQueries.Index
import GraphQueries.Schema
import GraphQueries.Queries
import GraphQueries.Attrs
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace GQ.Pinned
open GQ
variable {V : Type}

/-! ### Schema hash -/

/-- Until it wraps, the schema hash is the plain sum of the label, type and key chains. -/
theorem schemaHash_sum (lc tc kc : Nat) (h : lc + tc + kc < 2 ^ 64) :
    SchemaHash.schemaHash lc tc kc = lc + tc + kc := by
  unfold SchemaHash.schemaHash; exact Nat.mod_eq_of_lt h

/-- Chain lengths are hashed as little-endian bytes. -/
theorem le64_bytes : SchemaHash.le64 0x0102030405060708 = [8, 7, 6, 5, 4, 3, 2, 1] := by decide

/-! ### Counts for names that have no matrix -/

/-- A relationship type that has no matrix has no entities to check. -/
theorem entityCount_unknown (g : G V) (l : String) (h : getRelMat g l = none) :
    entityCount g .rel l = 0 := by
  simp [entityCount, h]

/-- A native index build over a label or type that has no matrix has nothing to do. -/
theorem nativeBuildTotal_unknown (g : G V) (l : String) (hl : getLabelMat g l = none)
    (hr : getRelMat g l = none) (isNode : Bool) : nativeBuildTotal g isNode l = 0 := by
  cases isNode <;> simp [nativeBuildTotal, hl, hr]

/-! ### Constraints -/

/-- A constraint is replaced only by one of the same kind, entity, label and properties. -/
theorem sameKey_iff (c : Constraint) (ct : CType) (et : EType) (l : String) (p : List String) :
    sameKey c ct et l p = true ↔ c.ct = ct ∧ c.et = et ∧ c.label = l ∧ c.props = p := by
  simp [sameKey, and_assoc]

/-- Dropping constraint `i` removes that one and keeps all the others. -/
theorem swapRemove_perm {α : Type} (l : List α) (i : Nat) (h : i < l.length) :
    (swapRemove l i).Perm (l.eraseIdx i) := by
  unfold swapRemove
  split
  · next he =>
    rw [List.dropLast_eq_take, show l.length - 1 = i by omega,
      List.eraseIdx_eq_take_drop_succ, List.drop_of_length_le (by omega), List.append_nil]
  · next hne =>
    have hi : i + 1 < l.length := by omega
    have hne' : l.drop (i + 1) ≠ [] := by
      intro e; have := congrArg List.length e; simp at this; omega
    obtain ⟨mid, z, hz⟩ : ∃ mid z, l.drop (i + 1) = mid ++ [z] :=
      ⟨_, _, (List.dropLast_concat_getLast hne').symm⟩
    have hl : l = l.take i ++ l[i] :: (mid ++ [z]) := by
      rw [← hz, List.getElem_cons_drop, List.take_append_drop]
    have hlast : l.getLast? = some z := by
      rw [hl]; simp [List.getLast?_append, List.getLast?_cons]
    have hset : l.set i z = l.take i ++ z :: (mid ++ [z]) := by
      rw [List.set_eq_take_append_cons_drop, ite_eq_left h, hz]
    rw [hlast]
    simp only
    rw [hset, List.eraseIdx_eq_take_drop_succ, hz,
      show l.take i ++ z :: (mid ++ [z]) = (l.take i ++ z :: mid) ++ [z] by simp,
      List.dropLast_concat]
    exact List.Perm.append_left _ (List.perm_append_singleton z mid).symm

/-! ### Capacity and id limits -/

/-- The capacity arithmetic reports overflow exactly when the true result leaves `u64`. -/
theorem checked_arith (a b c : Nat) :
    (ckAdd a b = none ↔ 2 ^ 64 ≤ a + b) ∧ (ckNextMul c a = none ↔ 2 ^ 64 ≤ nextMul c a) := by
  unfold ckAdd ckNextMul
  constructor <;> split <;> simp <;> omega

/-- The last relationship type id leaves `u16::MAX` free as the column's empty marker. -/
theorem maxTypeId_eq : maxTypeId + 1 = 2 ^ 16 - 1 := by decide

/-- Two new relationship types do not both fit in the last free id. -/
theorem relTypesFit_counts_new (g : G V) (a b : String) (ha : getTypeId g a = none)
    (hb : getTypeId g b = none) (hab : a ≠ b) :
    relTypesFitAux g [a, b] maxTypeId [] = some b := by
  have h1 : edgeTypeSlot maxTypeId ≠ none := by decide
  have h2 : edgeTypeSlot (maxTypeId + 1) = none := by decide
  simp [relTypesFitAux, ha, hb, h1, h2, Ne.symm hab]

/-- The attribute name table takes new names up to `u16::MAX` of them. -/
theorem nmInsert_below_limit (nm : List String) (s : String) (h : nm.length < 2 ^ 16 - 1)
    (hs : s ∉ nm) : nmInsert nm s = nm ++ [s] := by
  have : ¬ nm.length ≥ MAXA := by unfold MAXA; omega
  simp [nmInsert, hs, this]

/-! ### Index writes, plan cache, relationship lookup -/

/-- The indexer is skipped only when there is nothing to add and nothing to remove. -/
theorem commitDocs_none_iff (adds rems : List (Nat × List Nat)) (names : List String)
    (fields : String → List Nat) (val : Nat → Nat → Option Nat) :
    commitDocs adds rems names fields val = none ↔ adds = [] ∧ rems = [] := by
  unfold commitDocs
  split
  · next h => simp [h]
  · next h => simp [h]

/-- A plan that fails either height guard is rejected, cached or not. -/
theorem getPlanChecked_rejects (cache : List (String × Nat)) (q : String) (u u' : Nat)
    (depthOk heightOk : Bool) (h : depthOk = false ∨ heightOk = false) :
    (getPlanChecked cache q u u' depthOk heightOk).1 = none := by
  have : (depthOk && heightOk) = false := by rcases h with h | h <;> simp [h]
  unfold getPlanChecked
  rw [this]
  split <;> rfl

/-- The relationships returned are those of the matching matrix whose endpoints are the bound
ones. -/
theorem mem_getRelationships (g : G V) (types srcL dstL : List String) (fromId toId : Option Nat)
    (p : Nat × Nat) :
    p ∈ getRelationships g types srcL dstL fromId toId ↔
      p ∈ relMatrix g types srcL dstL ∧
      (∀ f, fromId = some f → p.1 = f) ∧ (∀ t, toId = some t → p.2 = t) := by
  cases fromId <;> cases toId <;> simp [getRelationships, List.mem_filter]

end GQ.Pinned
