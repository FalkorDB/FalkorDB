import Columnar.BatchMisc
import Columnar.VecEval
import Columnar.Arith
import Columnar.Emitter
import Columnar.HasLabelsFn
import Columnar.CallBoundary
/-!
# What mutation testing found unpinned

Empty builders and batches, the right-hand cells of a planned merge, integer column
arithmetic, the `ExpandInto` record cap and the `hasLabels` flags.
-/
namespace Columnar.Pinned
open FalkorCore (V)
open Columnar

variable {F : Type}

/-! ### Empty builders and batches -/

/-- A new builder has no row origins. -/
theorem builder_new_no_origins : (BB.new : BB F).origins = [] ∧ (BB.new : BB F).anyOrigin = false :=
  ⟨rfl, rfl⟩

/-- A column added to fill up the width is absent: nothing marks it present or bound. -/
theorem growCols_new_column_absent (b : BB F) (n i : Nat) (h : b.cols.length ≤ i)
    (h' : i < (b.growCols n).cols.length) :
    (b.growCols n).cols[i].present = false ∧ (b.growCols n).cols[i].anyBound = false := by
  simp [BB.growCols, List.getElem_append_right h]

/-- No slot of a new or column-less batch is marked value-only. -/
theorem new_batches_bind_nothing (n i : Nat) :
    (Batch.new0 n : Batch F).vo i = false ∧ (Batch.rowsOnly n : Batch F).vo i = false := ⟨rfl, rfl⟩

/-- A batch built from no columns has no columns. -/
theorem fromColumns_nil [FloatModel F] :
    (Batch.fromColumns [] : Batch F).numColumns = 0 := rfl

/-- The first column installed into an empty batch decides its number of rows. -/
theorem setColumn_empty_len [FloatModel F] (b : Batch F) (id : Nat) (c : Column F)
    (h : b.len = 0) : (b.setColumn id c).len = (Batch.normCol c).len := by
  simp [Batch.setColumn, h]

/-! ### Building rows -/

/-- Copying a value-only slot keeps the column present once any value in it is not null. -/
theorem pushLeftOf_value_only (c : CB F) (base : Batch F) (id row : Nat) (col : Column F)
    (hc : base.cols[id]? = some col) (hu : col.isUnbound = false) (hv : base.vo id = true) :
    (c.pushLeftOf base id row).present = (c.present || !((col.get? row).getD .null).isNull) := by
  simp [CB.pushLeftOf, hc, hu, hv]

/-- `push_planned`: a slot the plan gives to right batch `i` receives that batch's value at its
cursor. -/
theorem pushPlanned_right (b : BB F) (left : Batch F) (lr : Nat) (rights : List (Batch F))
    (cursor : List Nat) (plan : List Src) (origin id i cur : Nat) (r : Batch F)
    (hp : plan[id]? = some (.right i)) (hr : rights[i]? = some r) (hc : cursor[i]? = some cur)
    (h : id < (b.pushPlanned left lr rights cursor plan origin).cols.length)
    (h2 : id < (b.growCols (max (planWidth plan) left.cols.length)).cols.length) :
    (b.pushPlanned left lr rights cursor plan origin).cols[id].values =
      (b.growCols (max (planWidth plan) left.cols.length)).cols[id].values ++
        [((r.column id).get? cur).getD .null] := by
  simp only [BB.pushPlanned, BB.finishRow, List.getElem_map, List.getElem_zip, List.getElem_range,
    hp, List.getD_eq_getElem?_getD, hr, hc, Option.getD_some]
  rfl

/-- A builder remembers that origins matter as soon as one row has a non-zero one. -/
theorem finishRow_anyOrigin (b : BB F) (origin : Nat) :
    (b.finishRow origin).anyOrigin = true ↔ b.anyOrigin = true ∨ origin ≠ 0 := by
  simp [BB.finishRow]

/-- A parent with any column, or with origins, is gathered into the output rows. -/
theorem shouldExpand_iff {V : Type} (b : Pr2845.Batch V) :
    Pr2845.shouldExpandNew b = true ↔ b.cols ≠ [] ∨ b.hasOrigins = true := by
  simp [Pr2845.shouldExpandNew, List.length_pos_iff]

/-- A call with a `DISTINCT` argument is never evaluated as a column. -/
theorem distinct_not_vectorized {Val : Type} (f : FalkorExpr.Eval.Fn Val)
    (cs : List (FalkorExpr.Eval.E Val)) :
    VecEval.fnGuard f (.distinct cs :: cs) = false := by
  simp [VecEval.fnGuard, VecEval.isDistinct]

/-! ### Integer column arithmetic -/

/-- Away from overflow, `+ - *` on integer columns are the mathematical operations. -/
theorem intOp_in_range (a b : Int) :
    (-2 ^ 63 ≤ a + b → a + b < 2 ^ 63 → intOp .add a b = a + b) ∧
    (-2 ^ 63 ≤ a - b → a - b < 2 ^ 63 → intOp .sub a b = a - b) ∧
    (-2 ^ 63 ≤ a * b → a * b < 2 ^ 63 → intOp .mul a b = a * b) := by
  have w : ∀ x : Int, -2 ^ 63 ≤ x → x < 2 ^ 63 → wrap x = x := by
    intro x h1 h2; unfold wrap; omega
  exact ⟨w _, w _, w _⟩

/-! ### `ExpandInto`'s record cap -/

/-- The trimmed batch brings the count up to the cap, never past it. -/
theorem expandTrim_count (cap produced n : Nat) (h : produced ≤ cap) :
    (expandTrim cap produced n).2 = min cap (produced + n) := by
  unfold expandTrim
  simp only
  split <;> omega

/-! ### `is_row_independent`, `hasLabels` -/

/-- A literal and a query parameter are the same on every row. -/
theorem constants_row_independent {Val : Type} (ks : Val → Bool) (ot : Nat → Bool) (v : Val)
    (x : String) :
    VecEval.rowIndep ks ot (.const v) = true ∧
    VecEval.rowIndep ks ot (.param x : FalkorExpr.Eval.E Val) = true := by
  simp [VecEval.rowIndep]

/-- `hasLabels` only reads, so read-only queries may call it, and it is deterministic. -/
theorem hasLabels_reads [FloatModel F] (rt : CoreOps.RT F)
    (dbg : HasLabelsFn.Ty → String) :
    (HasLabelsFn.hasLabelsFn rt dbg).write = false ∧
    (HasLabelsFn.hasLabelsFn rt dbg).isDeterministic = true := ⟨rfl, rfl⟩

end Columnar.Pinned
