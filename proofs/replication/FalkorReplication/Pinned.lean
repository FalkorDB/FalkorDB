import FalkorReplication
/-!
# What mutation testing found unpinned

Each theorem here states a limit of the Rust that the other theorems of the project leave open.
-/
namespace Falkor.Pinned
open Falkor

/-- An accepted create names no id at or above `ID_LIMIT`, `2^60 - 1`. -/
theorem okCreate_id_limit (σ : GState) (b : Batch) (ids labels attrIds : List Nat) (rows : List Val)
    (h : okCreate σ b ids labels attrIds rows = true) : ∀ i ∈ ids, i < 2 ^ 60 - 1 := by
  simp only [okCreate, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  exact h.2

/-- The attribute dictionary takes its 65,535th name and refuses the next new one. -/
theorem attribute_limit (d : List String) (n : String) (hn : FalkorFaithful.idxOfF d n = none) :
    (d.length = 65534 → FalkorFaithful.internCapF FalkorFaithful.attrCap d n = some (65534, d ++ [n])) ∧
    (d.length = 65535 → FalkorFaithful.internCapF FalkorFaithful.attrCap d n = none) := by
  constructor <;> intro h <;> simp [FalkorFaithful.internCapF, hn, h, FalkorFaithful.attrCap]

end Falkor.Pinned
