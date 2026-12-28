import GraphblasWrappers.Codes
import GraphblasWrappers.GrbInfo
import GraphblasWrappers.Own
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace GBW.Pinned
open GBW

/-- The container guard frees the container and one vector for each of its five slots. -/
theorem freedByGuard_length (e : DecodeExit) : (freedByGuard e).length = 1 + 5 := by
  simp [freedByGuard]

/-- Only `GrB_SUCCESS` counts as success. -/
theorem info_ok_iff (i : Info) : i.ok = true ↔ i = .success := by
  cases i <;> simp [Info.ok]

/-- Whenever a wrapper carries on, what it saw is whether the call succeeded, however it
handles the code. -/
theorem run_reports_ok (d : Disposition) (i : Info) (b : Bool) (h : d.run i = some b) :
    b = i.ok := by
  cases d <;> simp only [Disposition.run] at h
  · split at h
    · next hi => cases h; exact hi.symm
    · cases h
  · exact (Option.some.inj h).symm
  · exact (Option.some.inj h).symm

/-- A clone keeps the matrix alive when the original is dropped: nothing is freed. -/
theorem clone_then_release (n : Nat) :
    liveRun ⟨n + 1, 0⟩ [.clone, .release] = some ⟨n + 1, 0⟩ := by
  simp [liveRun, arcStep]

end GBW.Pinned
