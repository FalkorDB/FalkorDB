import OpsTraverse.CTGlue
import OpsTraverse.IndexScan
import OpsTraverse.VarLenGlue
import OpsTraverse.UnionGlue
import OpsTraverse.AlgoSearch
import OpsTraverse.BspWire
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace OpsTraverse.Pinned

/-! ### `CondTraverseOp` -/
section
open OpsTraverse.CTGlue

/-- The operator produces rows unless a label is unknown or a needed iterator is missing: the
reverse one is needed only for an undirected pattern. -/
theorem buildState_matches_iff (resolve : List String → Option (List Nat))
    (typeId : String → Option Nat) (n : Nat) (fromL toL types : List String)
    (bidir tr fwdOk revOk : Bool) :
    (buildState resolve typeId n fromL toL types bidir tr fwdOk revOk).noMatch = false ↔
      (resolve fromL).isSome = true ∧ (resolve toL).isSome = true ∧ fwdOk = true ∧
      (bidir = true → revOk = true) := by
  cases h1 : resolve fromL <;> cases h2 : resolve toL <;> cases bidir <;> cases tr <;>
    cases fwdOk <;> cases revOk <;> simp [buildState, h1, h2]

/-- Only `OPTIONAL MATCH` appends the null-padded batch. -/
theorem ctPack_not_optional {C R : Type} (batched : C → Option (List (List R)))
    (emitted : C → List (List R)) (padded : C → List R) (c : C) (h : batched c = none) :
    ctPack batched emitted padded false c = emitted c := by
  simp [ctPack, h]
end

/-! ### `can_utilize_index`, edge index rows -/
section
open OpsTraverse.IndexScan

/-- A range goes to the index only if both of its bounds, when present, are indexable. -/
theorem canUse_range_iff (k : String) (lo hi : Option V) (a b : Bool) :
    canUse (.range k lo hi a b) = true ↔
      (∀ v, lo = some v → indexable v = true) ∧ (∀ v, hi = some v → indexable v = true) := by
  cases lo <;> cases hi <;> simp [canUse]

/-- A conjunction goes to the node index only if it is non-empty and every part does. -/
theorem canUse_and_iff (qs : List (IQ V)) :
    canUse (.and qs) = true ↔ qs ≠ [] ∧ ∀ q ∈ qs, canUse q = true := by
  cases qs <;> simp [canUse, canUseL_iff]

/-- The same on the edge index. -/
theorem canUseE_and_iff (qs : List (IQ V)) :
    canUseE (.and qs) = true ↔ qs ≠ [] ∧ ∀ q ∈ qs, canUseE q = true := by
  have h : ∀ qs : List (IQ V), canUseE.canUseEL qs = qs.all canUseE := by
    intro qs; induction qs with
    | nil => rfl
    | cons q qs ih => simp [canUseE.canUseEL, ih]
  cases qs <;> simp [canUseE, h]

/-- Array containment on the edge index takes floats, strings, booleans and exact integers,
nothing else. -/
theorem canUseE_arr_iff (k : String) (v : V) :
    canUseE (.arr k v) = true ↔
      v = .float ∨ (∃ s, v = .str s) ∨ (∃ b, v = .bool b) ∨
      ∃ i, v = .int i ∧ losesPrecision i = false := by
  cases v <;> simp [canUseE]

/-- An `IN` whose right side is not a list is never sent to the edge index. -/
theorem canUseE_inList_nonlist (k : String) (v : V) : canUseE (.inList k v) = false := by
  simp [canUseE]

/-- Which edges the scan keeps for a row: the bound endpoints must match, and a self-loop
pattern keeps only self-loops. -/
theorem mem_edgeRow (answer : Option (Except (List (Nat × Nat × Nat)) (List (Nat × Nat × Nat))))
    (all : List (Nat × Nat × Nat)) (holds : Nat × Nat × Nat → Bool)
    (confirm : Option (Nat × Nat × Nat → Bool)) (q : IQ V) (bFrom bTo : Option Nat)
    (sameAlias bidir : Bool) (s d e : Nat) :
    (s, d, e) ∈ edgeRow answer all holds confirm q bFrom bTo sameAlias false bidir ↔
      (s, d, e) ∈ orient bidir ((servedE (canUseE q) answer confirm).getD (all.filter holds)) ∧
      (∀ x, bFrom = some x → x = s) ∧ (∀ x, bTo = some x → x = d) ∧
      (sameAlias = true → s = d) := by
  cases bFrom <;> cases bTo <;> cases sameAlias <;>
    simp [edgeRow, List.mem_filter, and_assoc]
end

/-! ### `CondVarLenTraverseOp::expand_row` -/
section
open OpsTraverse.VarLenGlue

/-- A row is skipped only when an endpoint is bound to something that is not a node; unbound
endpoints and node endpoints are all walked. -/
theorem rowPlan_skips_iff (fromV toV : Option EV) (fb tb bidir : Bool) (mn mx : Option Nat) :
    rowPlan fromV toV fb tb bidir mn mx = none ↔
      (asNode fromV = none ∧ fb = true) ∨ (asNode toV = none ∧ tb = true) := by
  unfold rowPlan
  cases asNode fromV <;> cases asNode toV <;> cases fb <;> cases tb <;> simp
end

/-! ### `build_union_iter`, `sort_by(cmp_found_path)` -/

/-- An untyped pattern always finds its forward iterator. -/
theorem fwdOk_untyped {Ty : Type} (e : Ty → Bool) : UnionGlue.fwdOkOf e [] = true := rfl

section
open OpsTraverse.AlgoSearch OpsTraverse.Enum

/-- Found paths come out cheapest first, whichever order they were found in. -/
theorem sortR_two {F : Type} (o : Fl F) (x y : Fnd AlgoSearch.Edge F)
    (hxy : cmpF o x y = .lt) (hyx : cmpF o y x = .gt) :
    sortR o [x, y] = [x, y] ∧ sortR o [y, x] = [x, y] := by
  constructor <;> simp [sortR, List.mergeSort, List.merge, hxy, hyx]
end

/-! ### `build_path_batch`, `eval_shortest_path` -/

/-- Each relationship is followed by its endpoint on the other side, whichever way it points. -/
theorem pathElems_other_end {E : Type} (prev n : Nat) (e : E) (es : List (E × Nat × Nat)) :
    AlgoPaths.pathElems.go prev ((e, prev, n) :: es) =
      .rel e :: .node n :: AlgoPaths.pathElems.go n es ∧
    AlgoPaths.pathElems.go prev ((e, n, prev) :: es) =
      .rel e :: .node n :: AlgoPaths.pathElems.go n es := by
  constructor
  · simp [AlgoPaths.pathElems.go]
  · by_cases h : prev = n
    · subst h; simp [AlgoPaths.pathElems.go]
    · simp [AlgoPaths.pathElems.go, h]

/-- An undirected search expands the backward side exactly as the forward side. -/
theorem bwdN_undirected (rt : List String) (adj : NeighborIter.Row)
    (allT : List NeighborIter.Row)
    (typed : String → Option (NeighborIter.Row × NeighborIter.Row)) :
    BspWire.bwdN rt false adj allT typed = BspWire.fwdN rt false adj allT typed := rfl

end OpsTraverse.Pinned
