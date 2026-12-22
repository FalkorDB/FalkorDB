import FalkorParserGrammar.Model
import FalkorParserGrammar.C.Clauses
import FalkorParserGrammar.C.Pattern
import FalkorParserGrammar.C.Params
import FalkorParserGrammar.C.IR
/-!
# What mutation testing found unpinned

What literals, `IS [NOT] NULL`, `SKIP`/`LIMIT` counts, hop ranges and parameters parse to.
-/
namespace FalkorParserGrammar.Pinned
open FalkorParserGrammar

/-! ### Primaries and operators -/

/-- `true` and `false` parse to themselves and are not open for further descent, however the
keyword was spelled. -/
theorem primary_booleans (pe : List Tok → Out) (fuel : Nat) (s : Nat) (r : List Tok) :
    primary pe fuel (.kw .true_ :: r) = .ok (lf (.bool true), false) r ∧
    primary pe fuel (.kwAs .true_ s :: r) = .ok (lf (.bool true), false) r ∧
    primary pe fuel (.kw .false_ :: r) = .ok (lf (.bool false), false) r ∧
    primary pe fuel (.kwAs .false_ s :: r) = .ok (lf (.bool false), false) r :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- A list comprehension without `WHERE` parses, with `true` as its filter. -/
theorem listComp_no_where (pe : List Tok → Out) (v : Nat) (ts r : List Tok) (l : RT)
    (h : pe ts = .ok l (.rbrack :: r)) :
    listComp pe v ts = .ok (.node (.listComp v) [l, lf (.bool true), lf (.var v)], false) r := by
  simp [listComp, listCompTail, h]

/-- `x IS NOT NULL` and `x IS NULL` differ in the flag of `IsNull`. -/
theorem isLoop_null (res : RT) (a b c : Nat) :
    isLoop res [.kwAs .is_ a, .kwAs .not_ b, .kwAs .null c]
      = .ok (.node .isNull [lf (.bool true), res]) [] ∧
    isLoop res [.kwAs .is_ a, .kwAs .null c] = .ok (.node .isNull [lf (.bool false), res]) [] := by
  constructor <;> simp [isLoop]

/-! ### Clause counts, hop ranges, parameters -/

open C

/-- `SKIP` and `LIMIT` take a non-negative integer, zero included, or a parameter. -/
theorem countOk_int (i : Int) (cs : List ET) : countOk (.node (.int i) cs) = true ↔ 0 ≤ i := by
  simp [countOk, ET.root]

theorem countOk_param (p : Nat) (cs : List ET) : countOk (.node (.param p) cs) = true := by
  simp [countOk, ET.root]

/-- A hop range is bad only when its minimum exceeds its maximum: `*2..2` is fine. -/
theorem badRange_iff (mn mx : Nat) : badRange (some (mn, some mx)) = true ↔ mx < mn := by
  simp [badRange]

/-- `*1..1` is a plain single hop; every other range stays variable-length. -/
theorem normVL_spec (vl : Option (Nat × Option Nat)) :
    (vl = some (1, some 1) → normVL vl = none) ∧ (vl ≠ some (1, some 1) → normVL vl = vl) := by
  constructor <;> intro h <;> simp [normVL, h]

/-- Negating an integer literal negates it; `i64::MIN` stays itself instead of overflowing. -/
theorem negLit_int (i : Int) :
    negLit (.int i)
      = some (.int (if i = -9223372036854775808 then i else -i)) := by
  have h : minI64 = -9223372036854775808 := rfl
  simp only [negLit, h]
  split <;> rename_i hi <;> simp [hi]

/-- A parameter value that is not a plain literal is parsed without pattern predicates: only
`parse_expr(false)` is ever consulted. -/
theorem paramValue_no_pattern_predicate (o o' : Oracle) (h : o.pe false = o'.pe false)
    (evp : ET → Option LV) (n : Nat) : paramValueP o evp n = paramValueP o' evp n := by
  unfold paramValueP paramValueP.fallback
  rw [h]

/-- A query that does not start with `CYPHER` has no parameters and nothing is consumed. -/
theorem params_without_cypher (o : Oracle) (evp : ET → Option LV) (n f : Nat)
    (acc : List (Nat × LV)) (s : PS) (h : s.cur ≠ .ident nmCypher) :
    paramsP o evp n (f + 1) acc s = .ok acc s := by
  simp [paramsP, peek, run_bind, h]

/-! ### Validation checks -/

/-- A shortest path may ask for at most one hop as its minimum. -/
theorem minTooBig_iff (r : QRel Alias) :
    minTooBig r = true ↔ ∃ m, r.minH = some m ∧ 1 < m := by
  cases h : r.minH <;> simp [minTooBig, h]

/-- A `UNION` branch whose column names differ from the first one's is refused. -/
theorem union_columns_checked (b : IR) (bs : List IR) (cols : List Nat) (h : returnCols b ≠ cols) :
    vUnion (b :: bs) (some cols) ≠ .ok := by
  rw [vUnion]
  simp only [h, ite_false]
  cases vClause b [] <;> simp [V.andThen]

end FalkorParserGrammar.Pinned
