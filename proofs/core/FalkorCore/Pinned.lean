import FalkorCore.Int64
import FalkorCore.Value
/-!
# What mutation testing found unpinned

The wrapping operations away from overflow, the type order and the `Value` kind tests.
-/
namespace FalkorCore.Pinned
open FalkorCore

/-- Away from overflow, the wrapping operations are the mathematical ones. -/
theorem wrapping_ops_in_range (a b : Int) :
    (InI64 (a + b) → wAdd a b = a + b) ∧ (InI64 (a - b) → wSub a b = a - b) ∧
    (InI64 (a * b) → wMul a b = a * b) :=
  ⟨wrap_id, wrap_id, wrap_id⟩

variable {F : Type}

/-- `is_null`, numbers and lists. -/
theorem kind_tests (v : V F) :
    (v.isNull = true ↔ v = .null) ∧
    (v.isNum = true ↔ (∃ i, v = .int i) ∨ (∃ f, v = .float f)) ∧
    (v.isList = true ↔ ∃ l, v = .list l) := by
  cases v <;> simp [V.isNull, V.isNum, V.isList]

/-- `OrderedEnum::order`: every type's place in the sort order. -/
theorem order_table (v : V F) : v.order = 2 ^ (match v with
    | .null => 15 | .bool _ => 12 | .int _ => 13 | .float _ => 14 | .str _ => 11 | .list _ => 3
    | .map _ => 0 | .node _ => 1 | .rel _ => 2 | .path _ => 4 | .point .. => 5 | .datetime _ => 6
    | .date _ => 7 | .time _ => 8 | .duration _ => 10 | .vec _ => 18) := by
  cases v <;> rfl

end FalkorCore.Pinned
