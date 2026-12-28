import FalkorRuntimeDS.StringPool
import FalkorRuntimeDS.IdentifierLimits
import FalkorRuntimeDS.Cow
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace FalkorRuntimeDS.Pinned

/-! ### `StringPool` -/
section Pool
open FalkorRuntimeDS.StringPoolModel

/-- `prune` keeps only strings somebody outside the pool still holds. -/
theorem prune_drops_unheld (P : Pool) : ∀ e ∈ (prune P).entries, 0 < P.ext e.2 := by
  intro e he
  simp only [prune, List.mem_filter, decide_eq_true_eq] at he
  exact he.2

/-- The pointer `intern` hands out counts as held: a `prune` right after keeps the entry. -/
theorem intern_survives_prune (P : Pool) (s : String) :
    (s, (intern P s).2) ∈ (prune (intern P s).1).entries := by
  have hb : ∀ p, 0 < bump P.ext p p := fun p => by simp [bump]
  unfold intern
  cases h : lookup P.entries s with
  | some p => simp only [prune, List.mem_filter, decide_eq_true_eq]; exact ⟨lookup_mem h, hb p⟩
  | none =>
    simp only [prune, List.mem_filter, decide_eq_true_eq]
    exact ⟨List.mem_append_right _ (List.mem_singleton.2 rfl), hb _⟩

/-- Once the last outside holder releases a string, `prune` drops it. -/
theorem release_last_then_prune (P : Pool) (p : Nat) (s : String) (h : P.ext p = 1) :
    (s, p) ∉ (prune (release P p)).entries := by
  intro hm
  simp [prune, release, h] at hm

end Pool

/-! ### Identifier length, and the debug `Cow` flag -/

/-- Identifiers may be up to 512 bytes long. -/
theorem identifier_limit : IdentifierLimitsModel.MAX_IDENTIFIER_LEN = 512 := rfl

section Cow
open FalkorRuntimeDS.CowModel
variable {V : Type}

/-- A fresh debug `Cow` owns its value and a new version shares it (`dup`); both start with a
clean "branched" cell. -/
theorem dbg_fresh_cells (S : DState V) (h : Nat) (c : DCow) :
    ((dNew S h).2.dup = false ∧ (dNew S h).1.F.mem (dNew S h).2.b = false) ∧
    ((dNewVersion S c).2.dup = true ∧ (dNewVersion S c).1.F.mem (dNewVersion S c).2.b = false) := by
  simp [dNew, dNewVersion, alloc, upd]

end Cow
end FalkorRuntimeDS.Pinned
