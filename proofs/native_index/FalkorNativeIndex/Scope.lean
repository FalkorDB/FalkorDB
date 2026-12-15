import FalkorNativeIndex.Query
import FalkorNativeIndex.OfFull
set_option linter.unusedSimpArgs false

/-!
# What the column pipeline covers: numeric values, and the shapes the numeric `Selection::of` serves

`queryColumn`, `combineColumns`, `ScanFilter`, `equalCandidates` and the scan theorems built on them
(`Query.lean`, `Scan.lean`, `ScanNew.lean`) are built on the **numeric** `Selection.of` (`Numeric.lean`)
over a column that holds numeric values only (`IndexColumn` has the one kind `numeric`).
`graph/src/index/falkordb/range.rs` serves more, and the pipeline theorems say nothing about it:

* **String values** (the tag kind, #3742): `n.a = 'x'` and `n.a >= 'x'` are served by Rust from the tag
  trees; the column here holds no string (`for_each_stored_key` keeps only `encode_numeric`) and
  `Selection.of` declines a string operand (`numericOf_declines_string`). The tag trees and `StrSel` are
  modelled separately (`Tag.lean`, `TagIndex.lean`, `StrSel.lean`) and are not connected to the column.
* **An `OR` with a range member** (`a = 1 OR a > 7`): Rust's `Selection::disjunction` takes every member
  through `Selection::of`; `Selection.disjunction` here accepts only `=` and `IN` members
  (`numericOf_declines_or_range`).
* **A point query** (`distance(n.loc, point(..)) < r`): Rust's `Selection::within` serves it from the geo
  share; `Selection.of` declines every `Point` (`numericOf_declines_point`).

The full `Selection::of` (strings, an `OR` of any members, nested combinators, points) is `Tag.ofF` /
`Tag.ofFull` (`OfFull.lean`, `Disj.lean`, `TagSel.lean`); on each of these three shapes it answers
(`ofFull_serves_*`). The pipeline theorems do **not** use it. A query the numeric `Selection.of` declines is
not an error and loses no row: the scan op falls back to a label scan filtered by the query itself
(`scanOpH_declined`, `ScanNew.lean`), so the gap costs a plan, not a result.
-/

namespace NI

/-- A string operand is declined by the numeric `Selection.of`; Rust serves it (the tag kind, #3742). -/
theorem numericOf_declines_string (k s : String) :
    Selection.of (.equal k (.string s)) = none := by
  simp [Selection.of, Selection.ofLeaf, Selection.equal, isNumericKind]

/-- `a = 1 OR a > 7` is declined by the numeric `Selection.of`; Rust serves it
    (`Selection::disjunction` takes each member through `Selection::of`). -/
theorem numericOf_declines_or_range (k : String) :
    Selection.of (.or [.equal k (.int 1), .range k (some (.int 7)) none false false]) = none := by
  simp [Selection.of, atoms, atomsGo, sameCombinator, Selection.disjunction, onOneAttribute, attrsOf,
    attrsOfAll, allSame, disjGo, disjMemberValues, pushEqualKeys, Selection.equal]

/-- A point query is declined by the numeric `Selection.of`; Rust serves it (`Selection::within`). -/
theorem numericOf_declines_point (k : String) (c r : Value) : Selection.of (.point k c r) = none := by
  simp [Selection.of, Selection.ofLeaf]

/-! The full `Selection::of` answers all three (`OfFull.lean`, `TagSel.lean`). -/

/-- The full selection serves a string equality. -/
theorem ofFull_serves_string (k s : String) : ∃ sel, Tag.ofFull (.equal k (.string s)) = some sel := by
  rw [Tag.ofFull_leaf _ (by simp) (by simp)]
  simp [Tag.ofLeafT, Tag.equalT]

/-- The full selection serves `a = 1 OR a > 7`. -/
theorem ofFull_serves_or_range :
    (Tag.ofF 8 (.or [.equal "a" (.int 1), .range "a" (some (.int 7)) none false false])).isSome = true := by
  decide

/-- The full selection serves a point query with a point centre and an integer radius. -/
theorem ofFull_serves_point (k : String) (j : Option Nat) (i : Int) :
    ∃ sel, Tag.ofFull (.point k (.point j) (.int i)) = some sel := by
  obtain ⟨sel, h, _⟩ := Tag.withinT_matches (fun _ => []) j (.int i) (Or.inl ⟨i, rfl⟩) .null
  exact ⟨sel, by rw [Tag.ofFull_leaf _ (by simp) (by simp)]; exact h⟩

end NI
