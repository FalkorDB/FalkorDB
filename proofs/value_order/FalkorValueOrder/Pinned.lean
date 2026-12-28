import FalkorValueOrder.Json
import FalkorValueOrder.Dedup
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace ValueOrder.Pinned
open FalkorCore ValueOrder ValueOrder.SC

/-! ### `compare_value` against null -/
theorem cmpV_null_left (b : V) : (cmpV .null b).2 = .comparedNull := by cases b <;> simp [cmpV, isNull]
theorem cmpV_null_right (a : V) : (cmpV a .null).2 = .comparedNull := by cases a <;> simp [cmpV, isNull]

/-! ### `compare_list`: when `=` on lists is null, false or true -/
/-- `[1, null] = [1, 2]` is null: the null decides nothing and nothing else differs. -/
theorem list_null_unknown : evalEq (.list [.int 1, .null]) (.list [.int 1, .int 2]) = none := by decide
/-- `[null, null] = [1, 2]` is null: every pair is unknown, so none settles it. -/
theorem list_all_null : evalEq (.list [.null, .null]) (.list [.int 1, .int 2]) = none := by decide
/-- `[null, 1] = [2, 3]` is false: every pair differs and one of them conclusively. -/
theorem list_all_differ : evalEq (.list [.null, .int 1]) (.list [.int 2, .int 3]) = some false := by decide
theorem list_differ_null_eq :
    evalEq (.list [.int 1, .null, .int 5]) (.list [.int 2, .int 3, .int 5]) = none := by decide
theorem list_null_length : evalEq (.list [.null]) (.list [.int 1, .int 2]) = some false := by decide
theorem list_disjoint_false : evalEq (.list [.int 1, .str 7]) (.list [.int 1, .int 2]) = some false := by decide
theorem list_equal_true : evalEq (.list [.int 1, .int 2]) (.list [.int 1, .int 2]) = some true := by decide
theorem list_differ_false : evalEq (.list [.int 1, .int 2]) (.list [.int 1, .int 3]) = some false := by decide

/-- `[{a:1}] = [{a:'x'}]` is false. `compare_map` answers `(Equal, Disjoint)`, so this reaches
`compare_list`'s `inconclusive_counter` branch; without it the lists would compare equal. -/
theorem list_of_maps_disjoint :
    cmpV (.list [.map [0] [.int 1]]) (.list [.map [0] [.str 7]]) = (.eq, .disjoint) := by decide
theorem list_of_maps_null :
    cmpV (.list [.map [0] [.int 1]]) (.list [.map [0] [.null]]) = (.eq, .comparedNull) := by decide

/-! ### `compare_map`, `compare_vecf32` -/
/-- Maps with different keys are never equal. -/
theorem map_keys_differ (k k' : Nat) (h : k ≠ k') (a b : V) :
    evalEq (.map [k] [a]) (.map [k'] [b]) = some false := by
  have hc : cmpN k k' ≠ .eq := by
    rcases Nat.lt_or_gt_of_ne h with h | h
    · simp [Main.cmpN_lt h]
    · simp [Main.cmpN_gt h]
  simp [evalEq, cmpV, keysCmp, h, hc]
theorem vec_order : sortCmp (.vecf32 [.num 1]) (.vecf32 [.num 2]) = .lt ∧
    sortCmp (.vecf32 [.num 2]) (.vecf32 [.num 1]) = .gt := by decide

/-! ### The type order's table (`OrderedEnum::order`) -/
theorem orderTag_table : allTags.map orderTag = allTags.map (fun t => 2 ^ (match t with
  | .null => 15 | .bool => 12 | .int => 13 | .float => 14 | .string => 11 | .list => 3 | .map => 0
  | .node => 1 | .rel => 2 | .path => 4 | .point => 5 | .datetime => 6 | .date => 7 | .time => 8
  | .duration => 10 | .vecf32 => 18)) := by decide

/-! ### The hypotheses hold for ordinary values -/
theorem wf_inhabited : wf (.list [.null, .bool true, .str 3, .node 4, .int 5, .list []]) = true := by decide
theorem sane_inhabited : sane .null ∧ sane (.bool true) ∧ sane (.str 3) ∧ sane (.node 4) ∧
    sane (.flt (.num 1)) := by simp [sane]

theorem order_table {F F32 : Type} (v : Glue.W F F32) : v.order = 2 ^ (match v with
  | .null => 15 | .bool _ => 12 | .int _ => 13 | .float _ => 14 | .str _ => 11 | .list _ => 3
  | .map _ => 0 | .node _ => 1 | .rel _ => 2 | .path _ => 4 | .point _ _ => 5 | .datetime _ => 6
  | .date _ => 7 | .time _ => 8 | .duration _ => 10 | .vecf32 _ => 18) := by cases v <;> rfl

/-! ### JSON -/
section
open Glue Json
variable {F F32 : Type} (E : JsonEnv F F32)
theorem fmt_vec_nonfinite (fl : F32) (h : E.isNaN32 fl = true ∨ E.isInf32 fl = true) :
    fmtJson E (.vecf32 [fl]) = "[null]" := by
  rcases h with h | h <;> simp [fmtJson, fmtS, sepJoin, h] <;> decide
/-- A relationship's `start` is its source and `end` its destination, without the type tag. -/
theorem rel_endpoints (R : EntityR) (r : Nat) : ∃ pre,
    relJson E R r = pre ++ "},\"start\":" ++ writeNodeJson E R (E.relEnds r).1 false ++
      ",\"end\":" ++ writeNodeJson E R (E.relEnds r).2 false ++ "}" := ⟨_, rfl⟩
end
end ValueOrder.Pinned
