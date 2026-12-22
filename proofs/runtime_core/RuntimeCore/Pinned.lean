import RuntimeCore.Accessors
import RuntimeCore.Emitter
import RuntimeCore.Budget
import RuntimeCore.QueryHolds
import RuntimeCore.RelAccessors
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace RuntimeCore.Pinned

/-- A degree by type counts the edges of the listed types, or every edge when none is listed. -/
theorem tyOk_iff (types : List String) (e : Accessors.Edge) :
    Accessors.tyOk types e = true ↔ types = [] ∨ e.ty ∈ types := by
  cases types <;> simp [Accessors.tyOk]

/-- A node deleted by this query has no edges. -/
theorem degree_gone (endp : Accessors.Edge → Nat) (E C : List Accessors.Edge)
    (D : Accessors.Edge → Bool) (types : List String) (v : Nat) :
    Accessors.degree endp E C D true types v = 0 := rfl

/-- `reset` forgets the parent batch and anything pending. -/
theorem reset_clears {β : Type} (s : Emitter.St β) :
    (Emitter.reset s).rows = [] ∧ (Emitter.reset s).pending = none ∧
    (Emitter.reset s).seeded = false := ⟨rfl, rfl, rfl⟩

/-- A plan with no `SKIP` above the operator skips nothing. -/
theorem effectiveSkip_none {α : Type} : Budget.effectiveSkip ([] : List (Budget.Anc α)) = 0 := rfl

/-- An attribute name the graph does not know has nothing staged. -/
theorem hitStaged_unknown (w : Accessors.W) (names : List Nat) (id : Nat) :
    QueryHolds.hitStaged w (names.map (·, none)) id = false := by
  simp [QueryHolds.hitStaged]

/-- Property names are limited to 512 bytes. -/
theorem identifier_limit : RelAccessors.MAX_IDENTIFIER_LEN = 512 := rfl

end RuntimeCore.Pinned
