/-
# `double_format.rs`: the exponent parser of the `%.*g` fast path

`format_g_into` (`graph/src/runtime/double_format.rs`) renders a double as C's `%.*g`
(`Compact.Env.fmt`). Its fast path splits ryu's shortest digits at the `e` and reads the
exponent with `parse_exponent`, modelled here on bytes (`Nat`) with Rust's `i32`
`checked_mul`/`checked_add`: the result is the signed decimal value of the digits, and
`None` for an empty or non-digit string or one past `i32::MAX`.
-/

namespace RedisLayer.DoubleFormat

def i32Max : Nat := 2147483647

def isDigit (c : Nat) : Bool := 48 ≤ c && c ≤ 57

/-- The digit loop of `parse_exponent`: `v.checked_mul(10)?.checked_add(c - b'0')?`. -/
def accum : List Nat → Nat → Option Nat
  | [], v => some v
  | c :: cs, v =>
    if isDigit c then
      if v * 10 ≤ i32Max then
        if v * 10 + (c - 48) ≤ i32Max then accum cs (v * 10 + (c - 48)) else none
      else none
    else none

-- RUST graph/src/runtime/double_format.rs `parse_exponent` [PROVEN] DoubleFormat.parseExp: parseExp_pos, parseExp_neg, parseExp_plus, parseExp_overflow, parseExp_nonDigit, parseExp_empty
/-- `parse_exponent`: optional `-`/`+`, then at least one digit. -/
def parseExp (s : List Nat) : Option Int :=
  match s with
  | [] => none
  | c :: rest =>
    let (neg, digits) := if c = 45 then (true, rest) else if c = 43 then (false, rest) else (false, s)
    if digits = [] then none
    else (accum digits 0).map fun v => if neg then -(v : Int) else (v : Int)

/-- The decimal value of a digit string. -/
def decVal (ds : List Nat) (v : Nat := 0) : Nat := ds.foldl (fun v c => v * 10 + (c - 48)) v

theorem decVal_ge (ds : List Nat) (v : Nat) : v ≤ decVal ds v := by
  induction ds generalizing v with
  | nil => simp [decVal]
  | cons c cs ih =>
    have := ih (v * 10 + (c - 48))
    simp only [decVal, List.foldl] at this ⊢
    omega

theorem accum_eq (ds : List Nat) (v : Nat) (hv : v ≤ i32Max) (hd : ∀ c ∈ ds, isDigit c = true) :
    accum ds v = if decVal ds v ≤ i32Max then some (decVal ds v) else none := by
  induction ds generalizing v with
  | nil => simp [accum, decVal, hv]
  | cons c cs ih =>
    have hc := hd c (by simp)
    have hge := decVal_ge cs (v * 10 + (c - 48))
    have hfold : decVal (c :: cs) v = decVal cs (v * 10 + (c - 48)) := rfl
    rw [hfold]
    simp only [accum, hc, ite_true]
    by_cases h1 : v * 10 ≤ i32Max
    · by_cases h2 : v * 10 + (c - 48) ≤ i32Max
      · simp only [h1, h2, ite_true]; exact ih _ h2 (fun x hx => hd x (by simp [hx]))
      · simp only [h1, h2, ite_true, ite_false]
        split <;> first | rfl | (exfalso; omega)
    · simp only [h1, ite_false]
      split <;> first | rfl | (exfalso; omega)

theorem accum_nonDigit (ds : List Nat) (v : Nat) (h : ∃ c ∈ ds, isDigit c = false) :
    accum ds v = none := by
  induction ds generalizing v with
  | nil => simp at h
  | cons c cs ih =>
    simp only [accum]
    by_cases hc : isDigit c = true
    · have h' : ∃ x ∈ cs, isDigit x = false := by
        obtain ⟨x, hx, hxd⟩ := h
        rcases List.mem_cons.1 hx with rfl | hx
        · simp [hc] at hxd
        · exact ⟨x, hx, hxd⟩
      simp only [hc, ite_true]
      split
      · split
        · exact ih _ h'
        · rfl
      · rfl
    · simp [hc]

/-- Unsigned digits read as their value. -/
theorem parseExp_pos (ds : List Nat) (hne : ds ≠ []) (hd : ∀ c ∈ ds, isDigit c = true)
    (hm : decVal ds ≤ i32Max) : parseExp ds = some (decVal ds : Int) := by
  match ds, hne with
  | c :: cs, _ =>
    have hc := hd c (by simp)
    have h45 : c ≠ 45 := by intro h; subst h; simp [isDigit] at hc
    have h43 : c ≠ 43 := by intro h; subst h; simp [isDigit] at hc
    simp only [parseExp, h45, h43, ite_false]
    rw [accum_eq _ _ (by decide) hd]
    simp [hm]

/-- `-digits` reads as the negated value. -/
theorem parseExp_neg (ds : List Nat) (hne : ds ≠ []) (hd : ∀ c ∈ ds, isDigit c = true)
    (hm : decVal ds ≤ i32Max) : parseExp (45 :: ds) = some (-(decVal ds : Int)) := by
  simp only [parseExp, ite_true, hne, ite_false]
  rw [accum_eq _ _ (by decide) hd]
  simp [hm]

/-- `+digits` reads as the value. -/
theorem parseExp_plus (ds : List Nat) (hne : ds ≠ []) (hd : ∀ c ∈ ds, isDigit c = true)
    (hm : decVal ds ≤ i32Max) : parseExp (43 :: ds) = some (decVal ds : Int) := by
  simp only [parseExp, show (43 : Nat) ≠ 45 by decide, ite_true, ite_false, hne]
  rw [accum_eq _ _ (by decide) hd]
  simp [hm]

/-- Past `i32::MAX` the checked arithmetic refuses, with or without a sign. -/
theorem parseExp_overflow (s : Option Nat) (ds : List Nat) (hne : ds ≠ [])
    (hd : ∀ c ∈ ds, isDigit c = true) (hm : i32Max < decVal ds)
    (hs : s = none ∨ s = some 45 ∨ s = some 43) :
    parseExp (s.toList ++ ds) = none := by
  rcases hs with rfl | rfl | rfl
  · match ds, hne with
    | c :: cs, _ =>
      have hc := hd c (by simp)
      have h45 : c ≠ 45 := by intro h; subst h; simp [isDigit] at hc
      have h43 : c ≠ 43 := by intro h; subst h; simp [isDigit] at hc
      simp only [Option.toList, List.nil_append, parseExp, h45, h43, ite_false]
      rw [accum_eq _ _ (by decide) hd]
      simp [show ¬ decVal (c :: cs) ≤ i32Max by omega]
  · simp only [Option.toList, List.singleton_append, parseExp, ite_true, hne, ite_false]
    rw [accum_eq _ _ (by decide) hd]; simp [show ¬ decVal ds ≤ i32Max by omega]
  · simp only [Option.toList, List.singleton_append, parseExp,
      show (43 : Nat) ≠ 45 by decide, ite_true, ite_false, hne]
    rw [accum_eq _ _ (by decide) hd]; simp [show ¬ decVal ds ≤ i32Max by omega]

/-- A non-digit after the optional sign is refused. -/
theorem parseExp_nonDigit (s : Option Nat) (ds : List Nat) (h : ∃ c ∈ ds, isDigit c = false)
    (hs : s = some 45 ∨ s = some 43) : parseExp (s.toList ++ ds) = none := by
  have hne : ds ≠ [] := by intro e; subst e; simp at h
  rcases hs with rfl | rfl
  · simp only [Option.toList, List.singleton_append, parseExp, ite_true, hne, ite_false]
    rw [accum_nonDigit _ _ h]; rfl
  · simp only [Option.toList, List.singleton_append, parseExp,
      show (43 : Nat) ≠ 45 by decide, ite_true, ite_false, hne]
    rw [accum_nonDigit _ _ h]; rfl

/-- Empty input, or a bare sign, is refused. -/
theorem parseExp_empty : parseExp [] = none ∧ parseExp [45] = none ∧ parseExp [43] = none := by
  decide

/-- ryu's exponents: `1.5e-9` → `-9`, `1e16` → `16`, `5e-324` → `-324`. -/
theorem parseExp_examples :
    parseExp [45, 57] = some (-9) ∧
    parseExp [49, 54] = some 16 ∧ parseExp [45, 51, 50, 52] = some (-324) := by
  decide

end RedisLayer.DoubleFormat
