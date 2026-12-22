import OptimizerScan.ScanTree
import OptimizerScan.Index
import OptimizerScan.IdSeek
import OptimizerScan.EdgeInline
/-!
# What mutation testing found unpinned

When an index or id seek may replace a filter, and what the edge scan's endpoint check keeps.
-/
namespace OptimizerScan.Pinned
open OptimizerScan.Index

/-- `n.k IN [...]` with an array inside the list is not turned into an index lookup. -/
theorem in_nested_list_not_indexed (idx : Nat → List Nat) (ls : List Nat) (k : Nat) (r : R)
    (hn : nestedList r = true) (hr : hasR r = false) :
    trySingle idx ls (.inn (.prop k) r) = none := by
  cases h : findLabel idx ls k <;> simp [trySingle, hasT, hr, hn, h]

/-- A sum reads a property when either side does. -/
theorem hasT_add (a b : T) : hasT (.add a b) = true ↔ hasT a = true ∨ hasT b = true := by
  simp [hasT]

open IdSeek in
/-- An id seek's "does this mention the variable" test: `id(x)` and expressions over `x` do,
a literal does not. -/
theorem references_iff (x v : IdSeek.Var) (c : IdSeek.V) :
    (E.references x (.idOf v) = true ↔ v = x) ∧ (E.references x (.refs v) = true ↔ v = x) ∧
    E.references x (.lit c) = false := by
  simp [E.references]

/-- With both endpoints bound, the edge must start and end at exactly those nodes; a
self-loop pattern keeps only self-loops. -/
theorem endpointOK_iff (a b : Nat) (same : Bool) (e : EdgeE) :
    endpointOK (some a) (some b) false same e = true ↔
      a = e.src ∧ b = e.dst ∧ (same = true → e.src = e.dst) := by
  cases same <;> simp [endpointOK, and_assoc]

/-- `CONTAINS` uses the index only for a boolean, integer or string needle. -/
theorem contains_index_types (k : Nat) :
    canUtilize (.contains k .null) = false ∧ canUtilize (.contains k (.date 0)) = false ∧
    canUtilize (.contains k (.arr [])) = false := by
  simp [canUtilize]

/-- A comparison needs the post filter when either side does; an opaque atom does not by
itself. -/
theorem nonIdxA_cmp (op : Op) (l r : T) (n : Nat) :
    (nonIdxA (.cmp op l r) = true ↔ nonIdxT l = true ∨ nonIdxT r = true) ∧
    (nonIdxT (.add l r) = true ↔ nonIdxT l = true ∨ nonIdxT r = true) := by
  simp [nonIdxA, nonIdxT]

/-- An `OR` array probe needs both the `OR` and the probe. -/
theorem orProbe_needs_both (a : A) (as : List A) :
    (orProbe (.atom a) = true ↔ orA a = true ∧ probeA a = true) ∧
    (orProbe (.and as) = true ↔ as.any orA = true ∧ as.any probeA = true) := by
  simp only [orProbe, Bool.and_eq_true, and_self]

/-- An `OR` conjunct may choose the label when none is chosen yet. -/
theorem conjScan_first_label (idx : Nat → List Nat) (ls : List Nat) (bs : List A) (L : Nat) (q : IQ)
    (h : servedDisj idx ls (by exact bs) = some (L, q)) :
    conjScan idx ls none (.disj (by exact bs)) = some (L, q) := by
  simp [conjScan, h]

/-- `n.p IN [literals]` needs no post filter. -/
theorem in_literals_no_post (p : Nat) (b : Bool) :
    needsPostBase (.atom (.inn (.prop p) (.list [.lit (.b b)]))) = false := by
  simp [needsPostBase, scalarLit]

open ScanTree in
/-- Traversals and path builders are looked through; other operators are not. -/
theorem scan_transparent :
    ScanTree.transparent .condTraverse = true ∧ ScanTree.transparent .condVarLen = true ∧
    ScanTree.transparent .pathBuilder = true := by
  decide

end OptimizerScan.Pinned
