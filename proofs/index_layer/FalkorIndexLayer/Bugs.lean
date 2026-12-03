import FalkorIndexLayer.Model

/-! # Counterexamples: where index scan ≠ full scan + filter

Every theorem here is a concrete instance, closed by `decide`, of the model
disagreeing with the Cypher predicate. Each was reproduced on the live Rust
module (and compared with C) by `proofs/index_layer/repro.py`; the case name
is given in brackets. -/

namespace IndexLayer

def allF : Attr → Bool := fun _ => true

-- Unfold the (well-founded, hence kernel-opaque) model and evaluate.
set_option hygiene false in
macro "bugsimp" : tactic => `(tactic| (simp (config := { decide := true }) [indexHit, buildQ, buildEq,
  buildNumRange, buildStrRange, strBound, isStrVal, valueToNumeric, rsMatch, docOf, setRange,
  rsStore, holds, propOr, cyEqScalar, cyLt, cyLe, numOf, isTrue, inNum, inLex, lexLt, tagEnc,
  escaped, hexDigit, HEX, ENum.le, ENum.lt, ENum.eq, canUtilize, indexable, intLosesPrecision,
  scanEmits, expandIn, one, allF, fieldsA, fieldsB, both, both', MASK]))
def one (v : Val) : Props := fun k => if k = 0 then some v else none
/-- Label A indexes attribute 0, label B indexes attribute 1. -/
def fieldsA : Attr → Bool := fun k => k == 0
def fieldsB : Attr → Bool := fun k => k == 1
def both : Props := fun k => if k = 0 then some (.int 1) else if k = 1 then some (.int 2) else none
def both' : Props := fun k => if k = 0 then some (.int 1) else if k = 1 then some (.int 3) else none

/-- [bool_int_conflated] `Document::set` stores `true` as numeric 1.0
(`mod.rs`) and `value_to_numeric` maps `1` to 1.0 (`mod.rs`): the
index says `true = 1`. The optimizer drops the filter for a literal, so the
wrong row is returned. (C: same bug.) -/
theorem bug_bool_eq_int :
    indexHit allF (one (.bool true)) (.equal 0 (.int 1)) = true ∧
    holds (one (.bool true)) (.equal 0 (.int 1)) = false := by bugsimp

/-- Since #3076 the same query is exact: the date is not in the index, and not in the answer. -/
theorem fixed3076_temporal_in_numeric_range :
    indexHit allF (one (.temporal 0 5)) (.range 0 (some (.int 0)) none false false) = false ∧
    holds (one (.temporal 0 5)) (.range 0 (some (.int 0)) none false false) = false := by bugsimp

/-- [point_equality_empty] Since #2527 `is_indexable(Point)` is `holds_point_keys()`, false with
RediSearch: `n.p = point(...)` is not sent to the index (which has no `Equal`-`Point` arm) but
scans the label, and the kept filter returns exactly the equal points, as C does. -/
theorem fixed2527_point_equality :
    canUtilize (.equal 0 (.point 1 2)) = false ∧
    scanEmits allF true (one (.point 1 2)) (.equal 0 (.point 1 2)) = true ∧
    holds (one (.point 1 2)) (.equal 0 (.point 1 2)) = true := by bugsimp

/-- **The point-equality scan is exact**: with the filter kept, an entity is emitted iff its value
equals the point (any stored value, any point). -/
theorem point_equality_exact (fields : Attr → Bool) (p : Props) (k : Attr) (la lo : Int) :
    scanEmits fields true p (.equal k (.point la lo)) = holds p (.equal k (.point la lo)) := by
  simp [scanEmits, canUtilize, indexable]

/-- [empty_string_not_indexed] RediSearch does not index an empty TAG value
(`rsStore`), so `n.v = ''` misses it. (C: same.) -/
theorem bug_empty_string_not_indexed :
    indexHit allF (one (.str [])) (.equal 0 (.str [])) = false ∧
    holds (one (.str [])) (.equal 0 (.str [])) = true := by bugsimp

/-- `tag_encode_lower` is not order-preserving: `"a b" < "aA"` but
`"a_20b" > "aA"`. -/
theorem tagEnc_not_monotone :
    lexLt [97, 32, 98] [97, 65] = true ∧ lexLt (tagEnc [97, 32, 98]) (tagEnc [97, 65]) = false := by
  bugsimp

/-- [string_range_encoding_order] hence a lexicographic range over encoded
keys misses (or adds) strings containing escaped bytes. -/
theorem bug_string_range_order :
    indexHit allF (one (.str [97, 32, 98])) (.range 0 none (some (.str [97, 65])) false false) = false ∧
    holds (one (.str [97, 32, 98])) (.range 0 none (some (.str [97, 65])) false false) = true := by
  bugsimp

/-- [string_range_encoding_order_gt] …and returns wrong ones: `'a b' > 'a!'`
is false, the index says true. -/
theorem bug_string_range_order_gt :
    indexHit allF (one (.str [97, 32, 98])) (.range 0 (some (.str [97, 33])) none false false) = true ∧
    holds (one (.str [97, 32, 98])) (.range 0 (some (.str [97, 33])) none false false) = false := by
  bugsimp

/-- Since #3072 the same query selects nothing, as Cypher does. -/
theorem fixed3072_exclusive_equal_bounds :
    indexHit allF (one (.str [97])) (.range 0 (some (.str [97])) (some (.str [97])) false false) = false ∧
    holds (one (.str [97])) (.range 0 (some (.str [97])) (some (.str [97])) false false) = false := by
  bugsimp

/-- Since #3081 the same queries select the stored infinities, as Cypher
does: `n.v > 0` finds `+inf`, `n.v < 0` finds `-inf`. (The general statement
is `numRange_exact`, which now covers stored `±inf`.) -/
theorem fixed3081_open_bound_includes_inf :
    indexHit allF (one (.flt .posInf)) (.range 0 (some (.int 0)) none false false) = true ∧
    holds (one (.flt .posInf)) (.range 0 (some (.int 0)) none false false) = true ∧
    indexHit allF (one (.flt .negInf)) (.range 0 none (some (.int 0)) false false) = true ∧
    holds (one (.flt .negInf)) (.range 0 none (some (.int 0)) false false) = true := by bugsimp

/- Removed 2026-12-03 (#3751, origin/main add693e1a; re-run live, Rust = C): `bug_folded_temporal_constant`,
`bug_in_list_drops_item`, `bug_multilabel_and`, `bug_multilabel_or`. They were bugs of the RediSearch Range
query path (`build_query_node`, the `IN` expansion, the cross-label pushdown), which no longer exists:
Range is served by the native index, and a query it cannot answer exactly falls back to the checked
label scan whose predicate is `IndexQuery::holds` (`Holds.lean`: `holdsValues_and`/`_or`, `holdsValues_inList`). -/

end IndexLayer
