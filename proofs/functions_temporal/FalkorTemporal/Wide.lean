import FalkorTemporal.CalendarLaws
/-!
# `civil_from_days_wide` over machine integers (value.rs)

`civilFromDaysI` models the function over unbounded `Int`. Here every `+ - * /` the Rust
does on `i64` is a *checked* operation (`ck`: `none` where a debug build panics and a
release build wraps), and the two `as u32` casts are checked to be exact. The theorem
`civilFromDaysW_eq` says: whenever `z + 719468` and the era product fit comfortably, no step
overflows and the result is exactly `civilFromDaysI z`. `civilFromDaysW_days` then discharges
the bound for every day number the callers can pass: all of them are `ts.div_euclid(86400)`
of an `i64` (`Value::format_datetime`, `Value::format_date`, `shift_months` via
`civil_from_days`, `decompose_duration` via `civil_from_days`), so `|z| ≤ 2^63/86400 + 1`
(about 1.07e14); `check_date_range` only narrows this further.
`div_euclid`/`rem_euclid` by a positive constant never overflow, and `/` of a nonnegative
number by a positive constant is Lean's `/`.
-/
namespace FalkorTemporal

/-- One checked `i64` result. -/
def ck (x : Int) : Option Int := if -2 ^ 63 ≤ x ∧ x < 2 ^ 63 then some x else none

/-- A checked `as u32` cast (exact only when the value is in `0..2^32`). -/
def ck32 (x : Int) : Option Int := if 0 ≤ x ∧ x < 2 ^ 32 then some x else none

/-- `civil_from_days_wide` with every i64 operation checked, line by line. -/
def civilFromDaysW (z0 : Int) : Option (Int × Int × Int) := do
  let z ← ck (z0 + 719468)
  let era := z / 146097                      -- div_euclid, positive divisor
  let doe := z % 146097                      -- rem_euclid
  let a ← ck (doe / 1460)
  let b ← ck (doe - a)
  let c ← ck (doe / 36524)
  let e ← ck (b + c)
  let f ← ck (doe / 146096)
  let g ← ck (e - f)
  let yoe := g / 365
  let h ← ck (era * 400)
  let y ← ck (yoe + h)
  let i ← ck (365 * yoe)
  let j ← ck (yoe / 4)
  let k ← ck (i + j)
  let l ← ck (yoe / 100)
  let m' ← ck (k - l)
  let doy ← ck (doe - m')
  let n ← ck (5 * doy)
  let o ← ck (n + 2)
  let mp := o / 153
  let p ← ck (153 * mp)
  let q ← ck (p + 2)
  let r ← ck (doy - q / 5)
  let s ← ck (r + 1)
  let d ← ck32 s
  let m ← ck32 (if mp < 10 then mp + 3 else mp - 9)
  if m ≤ 2 then
    let y' ← ck (y + 1)
    pure (y', m, d)
  else pure (y, m, d)

/-- Magnitude bound under which no operation of `civil_from_days_wide` overflows. -/
def WideOk (z : Int) : Prop := -2 ^ 62 ≤ z ∧ z ≤ 2 ^ 62

theorem ck_some (x : Int) (h : I64 x) : ck x = some x := by unfold ck; unfold I64 at h; simp only [h, and_self, ite_true]
theorem ck32_some (x : Int) (h : 0 ≤ x ∧ x < 2 ^ 32) : ck32 x = some x := by unfold ck32; simp only [h, and_self, ite_true]

/-- The last three statements of the function: the month and the `y + 1` step. -/
theorem civilFromDaysW_tail (y mp d : Int) :
    (if (if mp < 10 then mp + 3 else mp - 9) ≤ 2 then
      pure (y + 1, (if mp < 10 then mp + 3 else mp - 9), d)
     else pure (y, (if mp < 10 then mp + 3 else mp - 9), d)) =
    some ((if (if mp < 10 then mp + 3 else mp - 9) ≤ 2 then y + 1 else y),
      (if mp < 10 then mp + 3 else mp - 9), d) := by
  split <;> split <;> rfl

/-- No overflow and the same value as the unbounded model, for `|z| ≤ 2^62`. -/
theorem civilFromDaysW_eq (z : Int) (hz : WideOk z) :
    civilFromDaysW z = some (civilFromDaysI z) := by
  obtain ⟨hz0, hz1⟩ := hz
  have h0 := Int.emod_nonneg (z + 719468) (by decide : (146097:Int) ≠ 0)
  have h1 := Int.emod_lt_of_pos (z + 719468) (by decide : (0:Int) < 146097)
  have hdiv : 146097 * ((z + 719468) / 146097) + (z + 719468) % 146097 = z + 719468 :=
    Int.mul_ediv_add_emod _ _
  have hf := era_fwd _ h0 h1
  have hy := yoe_bounds _ h0 h1
  have hv := civil_valid z
  have hz2 : I64 (z + 719468) := by unfold I64; omega
  simp only [civilFromDaysI, ValidDate] at hv
  unfold civilFromDaysW civilFromDaysI
  simp only [ck_some _ hz2, bind, Option.bind]
  generalize (z + 719468) / 146097 = era at *
  generalize (z + 719468) % 146097 = doe at *
  obtain ⟨hv1, hv2, -, -⟩ := hv
  obtain ⟨hdoy0, hdoy1, hmp0, hmp1, hd1, -⟩ := hf
  unfold yoeOf doyOf mpOf dOf at *
  have hera : -2 ^ 50 ≤ era ∧ era ≤ 2 ^ 50 := by omega
  clear hdiv hz2 hz0 hz1
  simp (disch := ((try unfold I64); omega)) only [ck_some, ck32_some]
  exact civilFromDaysW_tail _ _ _

/-- Every day number a caller can pass is `ts.div_euclid(86400)` of an `i64` `ts`
(`format_datetime`, `format_date`, `shift_months`, `decompose_duration`): at most about
1.07e14 in magnitude, far inside `WideOk`. -/
theorem days_wideOk (t : Int) (h : I64 t) : WideOk (t / 86400) := by
  unfold I64 at h; unfold WideOk; omega

/-- **`civil_from_days_wide` never overflows `i64` (never panics in debug, never wraps in
release) on any day number a caller passes**, and then computes exactly the unbounded
`civilFromDaysI` model that the calendar theorems (`dfc_civil`, `civil_valid`, `civil_dfc`)
and the formatting theorems are about. -/
theorem civilFromDaysW_callers (t : Int) (h : I64 t) :
    civilFromDaysW (t / 86400) = some (civilFromDaysI (t / 86400)) :=
  civilFromDaysW_eq _ (days_wideOk t h)

/-- The widest range proved: any `|z| ≤ 2^62`, so `check_date_range`'s tighter bound
(about +-7.8e11 days, year +-2^31) is covered a fortiori. -/
theorem civilFromDaysW_total (z : Int) (hz : WideOk z) : (civilFromDaysW z).isSome = true := by
  rw [civilFromDaysW_eq z hz]; rfl

end FalkorTemporal
