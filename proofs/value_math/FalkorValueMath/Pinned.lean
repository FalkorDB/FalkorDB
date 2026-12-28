import FalkorValueMath.Misc
import FalkorValueMath.Registry
import FalkorValueMath.Procedures
import FalkorValueMath.Value
import FalkorValueMath.Conversion
import FalkorValueMath.TypeCheck
import FalkorValueMath.Nesting
import FalkorValueMath.AggScalar
/-!
# What mutation testing found unpinned

Memory accounting of lists and vectors, function flags and argument checking, duration
arithmetic, property validation, `toInteger` and the switch `avg` makes before overflowing.
-/
namespace ValueMath.Pinned
open ValueMath ValueMath.Reg ValueMath.Proc

/-! ### `Value::heap_size` and `amortized_heap_size` -/

theorem heapSizeList_sum (items : List HV) : heapSizeList items = (items.map heapSize).sum := by
  induction items with
  | nil => simp [heapSizeList]
  | cons x xs ih => simp [heapSizeList, ih]

/-- A list costs one 16-byte slot per element, plus what each element owns. -/
theorem heapSize_list (items : List HV) (cap rc : Nat) :
    heapSize (.list items cap rc) = 16 * items.length + (items.map heapSize).sum := by
  simp [heapSize, heapSizeList_sum, SZ_VALUE, Nat.mul_comm]

/-- A `vecf32` costs four bytes per float. -/
theorem heapSize_vec (len cap rc : Nat) : heapSize (.vec len cap rc) = 4 * len := by
  simp [heapSize, Nat.mul_comm]

/-- A vector is charged its whole allocation, a 64-byte header line and four bytes per float,
however many others hold it. -/
theorem amortized_vec (len cap rc : Nat) : amortized (.vec len cap rc) = 64 + 4 * len := by
  simp [amortized, VEC_HDR, Nat.mul_comm]

/-- Null, booleans, numbers and nodes are stored inline: they cost no heap either way. -/
theorem scalar_free : heapSize .scalar = 0 ∧ amortized .scalar = 0 := by
  simp [heapSize, amortized]

/-- A map is charged, per entry, the 8-byte key handle, the key's string, the 16-byte value slot
and whatever the value owns. -/
theorem heapSize_map (entries : List (Nat × Bool × Nat × HV)) (rc : Nat) :
    heapSize (.map entries rc) =
      (entries.map fun e => 8 + arcstrAlloc e.1 e.2.1 + 16 + heapSize e.2.2.2).sum := by
  have h : ∀ es, heapSizeMap es =
      (es.map fun e => 8 + arcstrAlloc e.1 e.2.1 + 16 + heapSize e.2.2.2).sum := by
    intro es
    induction es with
    | nil => simp [heapSizeMap]
    | cons e es ih =>
      obtain ⟨k, st, krc, v⟩ := e
      simp [heapSizeMap, ih, SZ_ARCSTR, SZ_VALUE]
  simp [heapSize, h]

/-! ### `register`: which procedures write -/

/-- Only the two full-text index procedures are writes; every other one can run read-only. -/
theorem write_procedures : (procRegs.filter (·.2.2)).map (·.1) =
    ["db.idx.fulltext.createNodeIndex", "db.idx.fulltext.drop"] := by decide +kernel

/-! ### `GraphFn` -/

variable (S : Sig)

/-- `is_aggregate` holds for aggregation functions and nothing else. -/
theorem isAggregate_iff (g : GraphFn S) : g.isAggregate = true ↔ g.fnType = .aggregation := by
  unfold GraphFn.isAggregate
  cases g.fnType <;> simp [FnType.tag]

/-- A new procedure has no pure and no struct-projection variant until one is set. -/
theorem newProcedure_plain (n : String) f w d a ft r :
    (GraphFn.newProcedure S n f w d a ft r).hasPure = false ∧
    (GraphFn.newProcedure S n f w d a ft r).hasStruct = false := ⟨rfl, rfl⟩

/-- A UDF has neither a pure nor a struct-projection variant. -/
theorem newUdf_plain (n : String) :
    (GraphFn.newUdf S n).hasPure = false ∧ (GraphFn.newUdf S n).hasStruct = false := ⟨rfl, rfl⟩

/-- After `set_struct_fn` the function reports that it has a struct-projection variant. -/
theorem setStructFn_hasStruct (Lo : Lower) (m m' : Fns S) (name : String) (slots : List String)
    (h : setStructFn S Lo m name slots = some m') :
    (Reg.lookup S m' (Lo.lower name)).map (·.hasStruct) = some true := by
  obtain ⟨hh, h1, _⟩ := update_spec S _ _ _ _ h
  rw [h1]
  have := (has_iff S m _).mp hh
  cases e : Reg.lookup S m (Lo.lower name) with
  | none => simp [e] at this
  | some g => rfl

/-! ### Argument checking -/

/-- A trailing `Optional` parameter may be left out; the required one before it may not. -/
theorem optional_may_be_omitted : validate (.fixed [.int, .optional .int]) 1 = true ∧
    validate (.fixed [.int, .optional .int]) 0 = false := by decide

/-- The error names the position (counted from 1) of the first required argument not given. -/
theorem missing_argument_position {F : Type} (i : Int) :
    validateArgsType (F := F) (.fixed [.int, .int]) [.int i] = some (.missing 2) ∧
    validateArgsType (F := F) (.fixed [.optional .int, .int]) [] = some (.missing 2) := by
  simp [validateArgsType, validateArgsType.go, valueOfType, tagMatch, Ty.isAny, Ty.isOpt]

/-- A number or a string type can never be a filter predicate. -/
theorem non_boolean_types : canReturnBoolean .int = false ∧ canReturnBoolean .string = false := by
  simp [canReturnBoolean]

/-! ### Duration arithmetic -/

/-- `duration ± duration` adds or subtracts months (years counted as twelve) and seconds
separately, and renormalises the months into years and months. -/
theorem duration_add_sub {F : Type} (o : FOps F) (t : TOps) (a b ya ma sa yb mb sb : Int)
    (ha : t.decompose a = .ok (ya, ma, sa)) (hb : t.decompose b = .ok (yb, mb, sb)) :
    add o t (.duration a) (.duration b) =
      (t.construct (Int.tdiv ((ya + yb) * 12 + (ma + mb)) 12)
        (Int.tmod ((ya + yb) * 12 + (ma + mb)) 12) (sa + sb)).map .duration ∧
    sub o t (.duration a) (.duration b) =
      (t.construct (Int.tdiv ((ya - yb) * 12 + (ma - mb)) 12)
        (Int.tmod ((ya - yb) * 12 + (ma - mb)) 12) (sa - sb)).map .duration := by
  simp only [add, addSlow, sub, durAdd, ha, hb, bind, Except.bind, Int.one_mul, Int.neg_mul,
    ← Int.sub_eq_add_neg]
  constructor
  · cases t.construct _ _ _ <;> rfl
  · cases t.construct _ _ _ <;> rfl

/-! ### Property writes -/

/-- Every scalar, temporal values included, can be stored as a property. -/
theorem temporal_properties_ok {F : Type} (t : Int) :
    validateProperty (F := F) (.datetime t) = .ok () ∧ validateProperty (F := F) (.date t) = .ok () ∧
    validateProperty (F := F) (.time t) = .ok () ∧
    validateProperty (F := F) (.duration t) = .ok () := by
  simp [validateProperty, isValidProperty]

/-- Null removes a property, but cannot be stored inside a list. -/
theorem null_property_top_only {F : Type} :
    validateProperty (F := F) .null = .ok () ∧
    validateProperty (F := F) (.list [.null]) = .error .invalid := by
  simp [validateProperty, validateListProperty, validateItems, validateItem, isValidProperty,
    MAX_VALUE_NESTING]

/-- The nesting cap is inclusive: since #4471 it is `check_nesting`'s, not the validator's. A list
built around a value `MAX_VALUE_NESTING - 1` deep (so `MAX` deep) is built, one level further is
refused; the validator accepts any depth it is handed. -/
theorem list_depth_cap {F : Type} :
    FalkorCore.Nest.fits [FalkorCore.Nest.nest (.null : FalkorCore.V F) (MAX_VALUE_NESTING - 1)] = .ok () ∧
    FalkorCore.Nest.fits [FalkorCore.Nest.nest (.null : FalkorCore.V F) MAX_VALUE_NESTING] ≠ .ok () ∧
    validateListProperty (F := F) [] = .ok () := by
  refine ⟨(FalkorCore.Nest.fits_nest _).2 (by decide), fun h => ?_, rfl⟩
  have := (FalkorCore.Nest.fits_nest _).1 h
  simp [MAX_VALUE_NESTING, FalkorCore.Nest.MAX_VALUE_NESTING] at this

/-! ### `toInteger` -/

theorem toInteger_bool {F : Type} (c : ConvOps F) (b : Bool) :
    toInteger c (.bool b) = .int (if b then 1 else 0) := rfl

/-- A float string is converted only when its value fits in an `i64`; otherwise `toInteger`
answers null. -/
theorem toInteger_float_range (f64Val : List Char → Option Int) (s : List Char) (fl : Int)
    (hs : s.isEmpty = false) (hi : parseI64 s = none) (hd : allDigits (stripSign s) = false)
    (hf : f64Val s = some fl) :
    rustToIntegerStr f64Val s = if fl ≥ TWO63 ∨ fl < -TWO63 then none else some fl := by
  simp [rustToIntegerStr, hs, hi, hd, hf]

/-! ### `avg` near overflow -/

/-- Values of opposite signs cannot overflow a sum. -/
theorem opposite_signs_do_not_overflow {F : Type} (M : Agg.FM F) (a b : F)
    (h : M.beq (M.signum a) (M.signum b) = false) : Agg.aboutToOverflow M a b = false := by
  simp [Agg.aboutToOverflow, h]

/-- `avg` turns to the incremental mean as soon as the sum is about to overflow, and stays
there. -/
theorem avg_overflow_mode {F : Type} (M : Agg.FM F) (val s : F) (c : Int) (ov : Bool)
    (h : ov = true ∨ Agg.aboutToOverflow M s val = true) :
    (Agg.avgStep M val (s, c, ov)).2.2 = true := by
  rcases h with h | h <;> simp [Agg.avgStep, h]

/-- Once in that mode, each step rescales the old mean and adds the new value's share. -/
theorem avg_incremental_step {F : Type} (M : Agg.FM F) (val s : F) (c : Int) :
    (Agg.avgStep M val (s, c, true)).1 =
      M.add (M.mul (M.div s (M.ofInt (c + 1))) (M.ofInt c)) (M.div val (M.ofInt (c + 1))) := by
  simp [Agg.avgStep]

/-! ### Integer parsing -/

/-- Every digit, `0` and `9` included, is read by the `i64` parser. -/
theorem parseI64_digits : parseI64 "0".toList = some 0 ∧ parseI64 "90".toList = some 90 ∧
    parseI64 "-109".toList = some (-109) ∧ parseI64 "+7".toList = some 7 := by
  decide +kernel

end ValueMath.Pinned
