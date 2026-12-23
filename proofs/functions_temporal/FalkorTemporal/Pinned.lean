import FalkorTemporal.Constructors
import FalkorTemporal.Components
import FalkorTemporal.SpatialFns
import FalkorTemporal.VectorExpr
/-!
# What mutation testing found unpinned

Durations with a clock part, component aliases and sub-second components, default date and
datetime fields, where the compact and colon forms take each field from, and the arities that
`register` declares, plus quarter days, month overflow, month bounds and integer column
subtraction.
-/
namespace FalkorTemporal.Pinned
open FalkorTemporal FalkorTemporal.Fns

/-! ### `construct_duration_secs` -/

/-- Weeks, days, hours, minutes and seconds add up with their usual lengths. -/
theorem constructDuration_clock (w d h m s : Int)
    (hw : -1000000 ≤ w ∧ w ≤ 1000000) (hd : -1000000 ≤ d ∧ d ≤ 1000000)
    (hh : -1000000 ≤ h ∧ h ≤ 1000000) (hm : -1000000 ≤ m ∧ m ≤ 1000000)
    (hs : -1000000 ≤ s ∧ s ≤ 1000000) :
    constructDuration 0 0 w d h m s = some (w * 604800 + d * 86400 + h * 3600 + m * 60 + s) := by
  have c : ∀ x : Int, -2 ^ 62 ≤ x → x ≤ 2 ^ 62 → chk x = some x := by
    intro x h1 h2; apply chk_of; unfold I64; omega
  have e : daysFromCivilT 1970 ((0 : Int) % 12 + 1) 1 * 86400 = 0 := by decide +kernel
  have t0 : chk32 0 = some 0 := by decide
  have t1 : chk32 (1970 + (0 : Int) / 12) = some 1970 := by decide
  have lo : minDateDays ≤ -100000000 := by rw [minDateDays_val]; decide
  have hi : 100000000 ≤ maxDateDays := by rw [maxDateDays_val]; decide
  have z : chk 0 = some 0 := by decide
  unfold constructDuration chkMul chkAdd
  simp only [Int.zero_mul, Int.add_zero, z, bind, Option.bind, t0, t1, e]
  rw [c (w * 7) (by omega) (by omega)]; dsimp only
  rw [c (w * 7 + d) (by omega) (by omega)]; dsimp only
  rw [c ((w * 7 + d) * 86400) (by omega) (by omega)]; dsimp only
  rw [c (h * 3600) (by omega) (by omega)]; dsimp only
  rw [c ((w * 7 + d) * 86400 + h * 3600) (by omega) (by omega)]; dsimp only
  rw [c (m * 60) (by omega) (by omega)]; dsimp only
  rw [c ((w * 7 + d) * 86400 + h * 3600 + m * 60) (by omega) (by omega)]; dsimp only
  rw [c ((w * 7 + d) * 86400 + h * 3600 + m * 60 + s) (by omega) (by omega)]; dsimp only
  rw [Int.zero_add, c ((w * 7 + d) * 86400 + h * 3600 + m * 60 + s) (by omega) (by omega)]
  dsimp only
  unfold checkDateRange
  rw [if_pos (by omega)]
  congr 1; omega

/-! ### Components -/

/-- A datetime has whole-second precision, and `quarterDay` is another name for
`dayOfQuarter`. -/
theorem datetime_subsecond_and_alias (K : ChronoDT) (t : Int) (h : K.valid t = true) :
    getDatetimeComponent K t "millisecond" = .ok (some 0) ∧
    getDatetimeComponent K t "microsecond" = .ok (some 0) ∧
    getDatetimeComponent K t "nanosecond" = .ok (some 0) ∧
    getDatetimeComponent K t "dayOfQuarter" = .ok (some (dayOfQuarter t)) ∧
    getDatetimeComponent K t "quarterDay" = .ok (some (dayOfQuarter t)) ∧
    getDateComponent K t "dayOfQuarter" = .ok (some (dayOfQuarter t)) ∧
    getDateComponent K t "quarterDay" = .ok (some (dayOfQuarter t)) := by
  unfold getDatetimeComponent getDateComponent
  simp only [h]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ### Building dates -/

/-- `date({quarter: q})` without `dayOfQuarter` is the first day of the quarter. -/
theorem quarter_without_day : quarterPath 2021 2 none = .ok (daysFromCivil 2021 4 1) := by
  decide +kernel

/-- Missing fields default to the first: month and day 1, and Monday of the given week. -/
theorem date_field_defaults (y : Int) (h : i32Ok y = true) (w : Int) :
    dateFromComponents (some y) none none none none none none = ymdPath y 1 1 ∧
    dateFromComponents (some y) none none (some w) none none none = weekPath y w 1 := by
  simp [dateFromComponents, h]

/-! ### `localdatetime`, `timestamp` -/

section
variable {F : Type} (N : Num F) (C : Chrono) (dfc : DFC)

/-- `localdatetime(map)` is midnight of the map's date plus its time of day. -/
theorem localdatetime_map (m : List (String × TV F)) (rest : List (TV F)) (d : Int) (t : Nat)
    (hd : dateFromMap N dfc m = .ok d) (ht : timeFromMap N m = .ok t) :
    localdatetimePure N C dfc (.map m :: rest) = .ok (.datetime (d * 86400 + t)) := by
  simp only [localdatetimePure, hd, ht]; rfl

/-- `localdatetime(string)` likewise adds the parsed time to the parsed date. -/
theorem localdatetime_string (s : String) (rest : List (TV F)) (d : Int) (t : Nat)
    (h : parseDatetime C s = .ok (d, t)) :
    localdatetimePure N C dfc (.str s :: rest) = .ok (.datetime (d * 86400 + t)) := by
  simp only [localdatetimePure, h]; rfl

/-- The struct form reads slots 0 to 6 as the date fields and 7 to 9 as the time fields. -/
theorem localdatetime_slots (args : List (TV F)) (d : Int) (t : Nat)
    (hd : dfc (slot N args 0) (slot N args 1) (slot N args 2) (slot N args 3) (slot N args 4)
      (slot N args 5) (slot N args 6) = .ok d)
    (ht : timeFromComponents (slot N args 7) (slot N args 8) (slot N args 9) = .ok t) :
    localdatetimeStructPure N dfc args = .ok (.datetime (d * 86400 + t)) := by
  simp only [localdatetimeStructPure, hd, ht]; rfl

/-- `timestamp()` is the clock in milliseconds. -/
theorem timestamp_no_args (now : Int) :
    timestampFn (F := F) now [] = .ok (.int now) := by simp [timestampFn]
end

/-! ### Which text each field of a date, time or duration comes from -/

section
variable (C : Chrono)

private theorem compactDate (s : String) (hW : s.contains 'W' = false)
    (hn : s.startsWith "-" = false) (hh : s.contains '-' = false) (hd : allDigits s = true) :
    parseDate C s = match s.length with
      | 4 => do let y ← pI32 C s s!"Invalid year: {s}"; ymd C y 1 1 s
      | 6 => do
          let y ← pI32 C (sub s 0 4) s!"Invalid year: {s}"
          let m ← pU32 C (sub s 4 2) s!"Invalid month: {s}"
          ymd C y m 1 s
      | 7 => do
          let y ← pI32 C (sub s 0 4) s!"Invalid year: {s}"
          let o ← pU32 C (sub s 4 3) s!"Invalid ordinal: {s}"
          match C.fromYo y o with
          | some z => .ok z
          | none => .error s!"Invalid ordinal date: {s}"
      | 8 => do
          let y ← pI32 C (sub s 0 4) s!"Invalid year: {s}"
          let m ← pU32 C (sub s 4 2) s!"Invalid month: {s}"
          let d ← pU32 C (sub s 6 2) s!"Invalid day: {s}"
          ymd C y m d s
      | _ => .error s!"Invalid date string: {s}" := by
  unfold parseDate
  simp only [hW, hn, hh, hd, digitsOnly_of_allDigits s hd, Bool.false_eq_true, ite_false,
    Bool.not_true]
  rfl

/-- `YYYY` is the first of January; `YYYYMM` and `YYYYMMDD` cut the month and day after the
four year digits. -/
theorem compact_date_fields :
    parseDate C "2015" = (pI32 C "2015" "Invalid year: 2015" >>= fun y => ymd C y 1 1 "2015") ∧
    parseDate C "201507" = (pI32 C "2015" "Invalid year: 201507" >>= fun y =>
      pU32 C "07" "Invalid month: 201507" >>= fun m => ymd C y m 1 "201507") ∧
    parseDate C "20150724" = (pI32 C "2015" "Invalid year: 20150724" >>= fun y =>
      pU32 C "07" "Invalid month: 20150724" >>= fun m =>
      pU32 C "24" "Invalid day: 20150724" >>= fun d => ymd C y m d "20150724") := by
  refine ⟨?_, ?_, ?_⟩ <;>
    rw [compactDate C _ (by simp) (by simp) (by simp) (by decide)] <;> rfl

/-- `hh:mm:ss` takes hour, minute and second from the three parts in order. -/
theorem colon_time_fields (s a b c : String) (hf : (s.splitOn ".").headD s = s)
    (hc : s.contains ':' = true) (hp : s.splitOn ":" = [a, b, c]) (h m sec t : Nat)
    (ha : C.parseU32 a = some h) (hb : C.parseU32 b = some m) (hs : C.parseU32 c = some sec)
    (ht : fromHms h m sec = some t) : parseTime C s = .ok t := by
  unfold parseTime
  simp only [hf, hc, hp, ite_true]
  simp [optPart, pU32, ha, hb, hs, ht, bind, Except.bind]

/-- `hhmm` and `hhmmss` cut two digits for each field. `hf` says there is no fraction. -/
theorem compact_time_fields (s : String) (hf : (s.splitOn ".").headD s = s)
    (hc : s.contains ':' = false) (hd : allDigits s = true) (hl : s.length = 4 ∨ s.length = 6)
    (h m sec t : Nat) (ha : C.parseU32 (sub s 0 2) = some h)
    (hb : C.parseU32 (sub s 2 2) = some m)
    (hs : if s.length = 6 then C.parseU32 (sub s 4 2) = some sec else sec = 0)
    (ht : fromHms h m sec = some t) : parseTime C s = .ok t := by
  unfold parseTime
  simp only [hf, hc, hd, digitsOnly_of_allDigits s hd, Bool.false_eq_true, ite_false,
    Bool.not_true]
  rcases hl with hl | hl <;> simp [hl] at hs ⊢
  · subst hs; simp [pU32, ha, hb, ht, bind, Except.bind]
  · simp [pU32, ha, hb, hs, ht, bind, Except.bind]

/-- A duration is read from just after the `P`. -/
theorem duration_after_P (s r : String) (hs : s.startsWith "P" = true)
    (hr : s.toList.drop 1 = r.toList) (hT : r.splitOn "T" = [r]) (a : DurAcc)
    (h : dateLoop C r.toList "" {} = .ok a) :
    parseDuration C s = .ok (a.years, a.months, 0, a.days, a.hours, a.minutes, a.seconds) := by
  unfold parseDuration
  simp only [hs, ite_true, hr, String.ofList_toList, hT, h, timeOpt, bind, Except.bind, pure,
    Except.pure]
end

/-! ### Calendar arithmetic -/

/-- The first day of each quarter is its day 1, and 31 December 2021 is day 92 of the last. -/
theorem dayOfQuarter_counts_from_one :
    dayOfQuarter (daysFromCivil 2021 1 1 * 86400) = 1 ∧
    dayOfQuarter (daysFromCivil 2021 4 1 * 86400) = 1 ∧
    dayOfQuarter (daysFromCivil 2021 12 31 * 86400) = 92 := by
  decide +kernel

/-- 31 December plus two months is 3 March: the month wraps into the next year and the
overflowing days roll into the following month. -/
theorem shiftMonths_over_year_end :
    shiftMonths (daysFromCivil 2020 12 31 * 86400) 0 2 = (daysFromCivil 2021 3 3, 0) ∧
    shiftMonths (daysFromCivil 2021 10 31 * 86400) 0 1 = (daysFromCivil 2021 12 1, 0) := by
  decide +kernel

/-- There is no month 0 or 13. -/
theorem month_out_of_range_errors :
    ymdPath 2021 0 1 = .err ∧ ymdPath 2021 13 1 = .err := by decide +kernel

/-! ### Integer columns, durations -/

/-- Integer column `-` is subtraction. -/
theorem column_sub : VExpr.valueArith .sub 10 3 = some 7 := by decide

/-- A duration string starts from zero in every field. -/
theorem duration_starts_at_zero :
    ({} : DurAcc) = ⟨0, 0, 0, 0, 0, 0⟩ := rfl

/-! ### `register` -/

/-- The arguments each temporal function takes, from fewest to most. -/
theorem temporal_arities : registered.map (fun r => (r.1, r.2.1, r.2.2.1)) =
    [("timestamp", 0, 0), ("date", 0, 1), ("localtime", 0, 1), ("localdatetime", 0, 1),
     ("duration", 1, 1), ("date.transaction", 0, 0), ("localtime.transaction", 0, 0),
     ("localdatetime.transaction", 0, 0)] := rfl

/-- The arguments each spatial and vector function takes. -/
theorem spatial_arities : Spatial2.registered =
    [("vecf32", 1), ("point", 1), ("distance", 2), ("vec.euclideanDistance", 2),
     ("vec.cosineDistance", 2)] := rfl

end FalkorTemporal.Pinned
