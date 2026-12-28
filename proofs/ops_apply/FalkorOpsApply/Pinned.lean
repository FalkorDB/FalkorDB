import FalkorOpsApply.Merge
import FalkorOpsApply.CartVhj
import FalkorOpsApply.MergeSlot
import FalkorOpsApply.Delete
import FalkorOpsApply.CreateBatch
import FalkorOpsApply.OpSep
import FalkorOpsApply.BatchRows
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace FalkorOpsApply.Pinned

/-! ### `MergeOp` -/
section
open Merge

/-- `SET` on a merged node writes that node and leaves every other one as it was. -/
theorem mem_setKey (g : Graph) (id v : Nat) (n : Node) :
    n ∈ setKey g id v ↔ ∃ m ∈ g, n = if m.id = id then { m with k := v } else m := by
  simp only [setKey, List.mem_map, beq_iff_eq]
  constructor <;> rintro ⟨m, hm, he⟩ <;> exact ⟨m, hm, he.symm⟩

/-- When the pattern was already created by an earlier row, `ON MATCH SET` writes the node the
cache remembers. -/
theorem createFallback_hit {α : Type} (cl : Clause α) (st : SState (α := α)) (r : α)
    (cv : Nat × Nat) (h : Merge.lookup st.cache (cl.op, cl.key r) = some cv) :
    (createFallback cl st r).1.g = applySet cl.onMatch r st.g cv.2 := by
  simp [createFallback, h]

/-- The create shortcut needs both nodes bound and every relationship either bound or invisible
(anonymous and in no path). -/
theorem allBoundMain_iff (nodesBound : Bool) (rels : List RelShape) :
    allBoundMain nodesBound rels = true ↔
      nodesBound = true ∧
      ∀ r ∈ rels, r.bound = true ∨ (r.named = false ∧ r.inPath = false) := by
  simp [allBoundMain]
end

section
open MergeSlot

/-- A cache hit is always for the same operator and the same pattern key. -/
theorem lookup_same_key (c : MergeSlot.Cache) (k : Nat × Key) (pairs : List (Nat × MV))
    (h : MergeSlot.lookup c k = some pairs) :
    ∃ e ∈ c, e.1.1 = k.1 ∧ norm e.1.2 = norm k.2 ∧ e.2 = pairs := by
  simp only [MergeSlot.lookup, Option.map_eq_some_iff] at h
  obtain ⟨e, he, rfl⟩ := h
  have hp := List.find?_some he
  simp only [decide_eq_true_eq] at hp
  exact ⟨e, List.mem_of_find?_eq_some he, hp.1, hp.2, rfl⟩

/-- A slot reads as its value when it is bound or holds something other than `null`. -/
theorem read_iff (r : MergeSlot.Row) (i : Nat) (v : MV) :
    r.read i = some v ↔ r.get i = some v ∧ (r.isBound i = true ∨ v ≠ .null) := by
  unfold MergeSlot.Row.read
  cases hg : r.get i with
  | none => simp
  | some w =>
    simp only [Option.some.injEq]
    split
    · next hc =>
      simp only [Option.some.injEq]
      constructor
      · intro e; subst e; exact ⟨rfl, by simpa using hc⟩
      · intro e; exact e.1
    · next hc =>
      constructor
      · intro e; cases e
      · rintro ⟨e, h⟩; subst e; exact absurd (by simpa using h) hc

/-- Unbinding a slot, or asking about one past the end of the row, gives "not bound". -/
theorem isBound_false (r : MergeSlot.Row) (i : Nat) :
    (r.unbind i).isBound i = false ∧ (r.bnd.length ≤ i → r.isBound i = false) := by
  constructor
  · by_cases h : i < r.bnd.length
    · simp [MergeSlot.Row.unbind, MergeSlot.Row.isBound, h]
    · simp [MergeSlot.Row.unbind, MergeSlot.Row.isBound, Nat.le_of_not_lt h]
  · intro h; simp [MergeSlot.Row.isBound, h]
end

/-! ### `DeleteOp`, `CreateOp`, `set_column` -/
section
open Delete

/-- A relationship counts as gone if it is pending deletion, or its id is recycled and it was not
created by this query. -/
theorem goneR_iff (st : Delete.St) (id : Nat) :
    goneR st id = true ↔ st.rd id = true ∨ (st.grd id = true ∧ st.rc id = false) := by
  simp [goneR]
end

section
open CreateBatch

/-- The deleted-endpoint check is skipped only when the pattern itself creates both endpoints:
with just one of them new, a deleted other end is refused. -/
theorem foldRels_checks_old_endpoint {W L A : Type} (c : Ctx W L A) (created : List Nat)
    (log : List (Ev W L)) (row : CreateBatch.Row W) (r : PRel A) (a b : Nat)
    (ha : row r.src = some (.node a)) (hb : row r.dst = some (.node b))
    (hnew : r.src ∉ created ∨ r.dst ∉ created) (hg : c.gone log a = true) :
    foldRels c created [r] (log, [row]) =
      .error "Failed to create relationship; endpoint was not found." := by
  have hs : (created.contains r.src && created.contains r.dst) = false := by
    rcases hnew with h | h <;> simp [h]
  simp only [foldRels, hs, createRel_gone c log row r a b ha hb hg, bind, Except.bind]
end

/-- `OPTIONAL MATCH` refuses to batch exactly the aggregate and the cartesian product. -/
theorem optionalBlacklisted_iff (k : OpSep.IRv) :
    OpSep.optionalBlacklisted k = true ↔ k = .aggregate ∨ k = .cartesianProduct := by
  cases k <;> simp [OpSep.optionalBlacklisted]

/-- After `set_column` the batch is wide enough for that column and no narrower than before. -/
theorem setColumn_ncols {V : Type} (b : BatchRows.Bat V) (id : Nat) (col : BatchRows.Col V) :
    id < (b.setColumn id col).ncols ∧ b.ncols ≤ (b.setColumn id col).ncols := by
  simp only [BatchRows.Bat.setColumn]; omega

/-- A new value hash join has probed nothing. -/
theorem vhjNew_matchPos : CartVhj.VhjSt.new.matchPos = 0 := rfl

end FalkorOpsApply.Pinned
