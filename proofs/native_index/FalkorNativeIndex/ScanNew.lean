import FalkorNativeIndex.Scan
set_option linter.unusedSimpArgs false

/-!
# The index scan ops after #3751: a decline is a checked scan, not an error

`NodeByIndexScanOp::next` / `EdgeByIndexScanOp::next` ask the native index first. Its rows are served as they
are; a still-building column is served by the filtered scan standing in for it (`ScanFilter`); and everything
else (the predicate is not index-shaped, or the index declines it: no column in this version, a shape no kind
serves) is a **label (type) scan that keeps the entities whose attributes satisfy the query**
(`node_holds` / `relationship_holds`, i.e. `IndexQuery::holds`). The op never raises `unsupported_by_native_index`
(that error is gone), so a decline costs a scan but not a wrong or a missing row. The extra labels of the node
pattern filter every path.
-/

namespace NI

/-- What the index serves for one row: its rows, the filtered scan, or nothing (`served`). -/
def served {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) : Option (List α) :=
  if utilize then
    match answer with
    | some (.ok rows) => some rows
    | some (.error f) => some (filtered f)
    | none => none
  else none

/-- `next`'s source of entities for one row: what is served, else the scan keeping what `holds` (the
    query's `node_holds` / `relationship_holds` on each entity); then the extra-label filter. -/
def scanOpH {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (all : List α) (holds extra : α → Bool) : List α :=
  (match served utilize answer filtered with
    | some rows => rows
    | none => all.filter holds).filter extra

/-- **A decline is the checked scan**: when the predicate is not index-shaped or the index declines it, the
    op returns exactly the entities of the label (type) that satisfy the query and carry the extra labels. -/
theorem scanOpH_declined {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (all : List α) (holds extra : α → Bool)
    (h : utilize = false ∨ answer = none) :
    scanOpH utilize answer filtered all holds extra = (all.filter holds).filter extra := by
  rcases h with rfl | rfl <;> simp [scanOpH, served]

/-- **What the index serves is returned as is** (rows, or the filtered scan of a building column), then
    the extra labels filter it. -/
theorem scanOpH_served {α} (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (all : List α) (holds extra : α → Bool) :
    (∀ rows, answer = some (.ok rows) → scanOpH true answer filtered all holds extra = rows.filter extra) ∧
    (∀ f, answer = some (.error f) → scanOpH true answer filtered all holds extra = (filtered f).filter extra) := by
  constructor <;> intro r h <;> subst h <;> simp [scanOpH, served]

/-- **The index declines exactly when `served` is empty**: `served` answers `none` for a non-index-shaped
    predicate or a declined one, and only then does the op fall back to the checked label scan. -/
theorem served_none_iff {α} (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) :
    served true answer filtered = none ↔ answer = none := by
  cases answer with
  | none => simp [served]
  | some a => cases a <;> simp [served]

/-- `NodeByIndexScanOp::next`, one row: `utilize` is `can_utilize_index`, the answer is
    `query_index_nodes`, the label scan is the pattern's labels' nodes. -/
def nodeScanOpH (g : G) (utilize : Bool) (label : String) (q : IndexQuery) (holds extra : Nat → Bool) : List Nat :=
  scanOpH utilize (queryIndexNumericNodes g label q) (nodeFilteredScan g label)
    ((g.labelNodes label).getD []) holds extra

/-- `EdgeByIndexScanOp::next`, one row. -/
def edgeScanOpH (g : G) (ep : Nat → Option (Nat × Nat)) (utilize : Bool) (t : String) (q : IndexQuery)
    (holds extra : Nat × Nat × Nat → Bool) : List (Nat × Nat × Nat) :=
  scanOpH utilize (queryIndexNumericEdges g ep t q) (edgeFilteredScan g t) ((g.typeEdges t).getD []) holds extra

/-- **A node scan the native index declines returns the label's nodes that satisfy the query.** -/
theorem nodeScanOpH_declined (g : G) (label : String) (q : IndexQuery) (holds extra : Nat → Bool)
    (h : g.idx.queryColumn .node label q = none) :
    nodeScanOpH g true label q holds extra = (((g.labelNodes label).getD []).filter holds).filter extra := by
  apply scanOpH_declined; right
  simp [queryIndexNumericNodes, h]

theorem edgeScanOpH_declined (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (holds extra : Nat × Nat × Nat → Bool) (h : g.idx.queryColumn .relationship t q = none) :
    edgeScanOpH g ep true t q holds extra = (((g.typeEdges t).getD []).filter holds).filter extra := by
  apply scanOpH_declined; right
  exact (queryIndexNumericEdges_none g ep t q).2 h

/-- The native index declines (`none`) exactly when it has no column or no kind serves the shape: never
    because a column is building. Only then does `nodeScanOpH` take the checked label scan. -/
theorem nodeServed_none_iff (g : G) (label : String) (q : IndexQuery) :
    served true (queryIndexNumericNodes g label q) (nodeFilteredScan g label) = none ↔
      g.idx.queryColumn .node label q = none := by
  rw [served_none_iff, queryIndexNumericNodes_spec]

theorem edgeServed_none_iff (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery) :
    served true (queryIndexNumericEdges g ep t q) (edgeFilteredScan g t) = none ↔
      g.idx.queryColumn .relationship t q = none := by
  rw [served_none_iff, queryIndexNumericEdges_none]

/-- A `Range` on an existing column is never declined and never read from RediSearch (there is none): the
    index serves the node op (rows or the filtered scan) whatever the column's build state, so the label
    scan is not taken. -/
theorem nodeServed_range (g : G) (label key : String) (mn mx : Option Value) (a b : Bool)
    (en : IndexEntry) (hen : g.idx.entry .node label key = some en)
    (hmn : ∀ v, mn = some v → isNumericKind v = true ∨ v = .null)
    (hmx : ∀ v, mx = some v → isNumericKind v = true ∨ v = .null) :
    (served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label)).isSome = true := by
  have h := queryColumn_range_served g.idx .node label key mn mx a b en hen hmn hmx
  have hn : served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label) ≠ none := by
    rw [Ne, nodeServed_none_iff]; intro h0; rw [h0] at h; simp at h
  cases hh : served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label) with
  | none => exact absurd hh hn
  | some _ => rfl

theorem edgeServed_range (g : G) (ep : Nat → Option (Nat × Nat)) (t key : String) (mn mx : Option Value)
    (a b : Bool) (en : IndexEntry) (hen : g.idx.entry .relationship t key = some en)
    (hmn : ∀ v, mn = some v → isNumericKind v = true ∨ v = .null)
    (hmx : ∀ v, mx = some v → isNumericKind v = true ∨ v = .null) :
    (served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t)).isSome = true := by
  have h := queryColumn_range_served g.idx .relationship t key mn mx a b en hen hmn hmx
  have hn : served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t) ≠ none := by
    rw [Ne, edgeServed_none_iff]; intro h0; rw [h0] at h; simp at h
  cases hh : served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t) with
  | none => exact absurd hh hn
  | some _ => rfl

end NI
