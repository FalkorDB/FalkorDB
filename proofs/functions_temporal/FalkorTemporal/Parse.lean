import FalkorTemporal.Fns
/-!
# String parsers of temporal.rs (parse_date_string :173, parse_time_string :308,
# parse_datetime_string :370, parse_duration_string :388)

Control flow followed line by line over Lean `String`; the integer parsers and the chrono
constructors are the abstract `Chrono` fields. `digits_only[..4]` etc. slice bytes of an
ASCII-digit string, i.e. characters: `String.take`/`drop` here.
-/
namespace FalkorTemporal.Fns

variable (C : Chrono)

def digitsOnly (s : String) : String := String.ofList (s.toList.filter Char.isDigit)

/-- `s[a..a+n]` on an ASCII string (bytes = chars). -/
def sub (s : String) (a n : Nat) : String := String.ofList ((s.toList.drop a).take n)

/-- `x.parse::<u32>().map_err(..)?` -/
def pU32 (x err : String) : Except String Nat :=
  match C.parseU32 x with | some n => .ok n | none => .error err
def pI32 (x err : String) : Except String Int :=
  match C.parseI32 x with | some n => .ok n | none => .error err

def ymd (y : Int) (m d : Nat) (s : String) : Except String Int :=
  match C.fromYmd y m d with | some z => .ok z | none => .error s!"Invalid date: {s}"

/-- `s.chars().all(|c| c.is_ascii_digit())` — the guard #3125 (`1ea868116`) added to the
compact branches (temporal.rs). `Char.isDigit` is ASCII `'0'..='9'`. -/
def allDigits (s : String) : Bool := s.toList.all Char.isDigit

-- RUST graph/src/runtime/functions/temporal.rs `parse_date_string` [PROVEN] Parse.parseDate (chrono/parse in Chrono structure): parseDate_ok (soundness), parseDate_negative, parseDate_compact_rejects, parseDate_compact_ok_allDigits, compact_junk_examples, parseDate_week_first (#3125 1ea868116)
/-- `parse_date_string` (temporal.rs). -/
def parseDate (s : String) : Except String Int :=
  if s.contains 'W' then C.parseWeek s
  else if s.startsWith "-" then .error s!"Unsupported date string: {s}"
  else
    let digits := digitsOnly s
    if s.contains '-' then
      match s.splitOn "-" with
      | [p0] => do let y ← pI32 C p0 s!"Invalid year: {s}"; ymd C y 1 1 s
      | [p0, p1] => do
          let y ← pI32 C p0 s!"Invalid year: {s}"
          let m ← pU32 C p1 s!"Invalid month: {s}"
          ymd C y m 1 s
      | [p0, p1, p2] => do
          let y ← pI32 C p0 s!"Invalid year: {s}"
          let m ← pU32 C p1 s!"Invalid month: {s}"
          let d ← pU32 C p2 s!"Invalid day: {s}"
          ymd C y m d s
      | _ => .error s!"Invalid date string: {s}"
    else if !allDigits s then .error s!"Invalid date string: {s}"   -- temporal.rs (#3125)
    else
      match digits.length with
      | 4 => do let y ← pI32 C digits s!"Invalid year: {s}"; ymd C y 1 1 s
      | 6 => do
          let y ← pI32 C (sub digits 0 4) s!"Invalid year: {s}"
          let m ← pU32 C ((sub digits 4 2)) s!"Invalid month: {s}"
          ymd C y m 1 s
      | 7 => do
          let y ← pI32 C (sub digits 0 4) s!"Invalid year: {s}"
          let o ← pU32 C ((sub digits 4 3)) s!"Invalid ordinal: {s}"
          match C.fromYo y o with
          | some z => .ok z
          | none => .error s!"Invalid ordinal date: {s}"
      | 8 => do
          let y ← pI32 C (sub digits 0 4) s!"Invalid year: {s}"
          let m ← pU32 C ((sub digits 4 2)) s!"Invalid month: {s}"
          let d ← pU32 C ((sub digits 6 2)) s!"Invalid day: {s}"
          ymd C y m d s
      | _ => .error s!"Invalid date string: {s}"

theorem ymd_ok (y : Int) (m d : Nat) (s : String) (z : Int) (h : ymd C y m d s = .ok z) :
    ValidDate y m d ∧ z = daysFromCivil y m d := by
  unfold ymd at h; split at h
  · rename_i z' hz; cases h; exact C.fromYmd_spec _ _ _ _ hz
  · cases h

theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-- Soundness of `parse_date_string`: a successful parse is a valid calendar date, or an
ordinal date chrono accepted, or the ISO-week path. -/
theorem parseDate_ok (s : String) (z : Int) (h : parseDate C s = .ok z) :
    (∃ y m d, ValidDate y m d ∧ z = daysFromCivil y m d) ∨ (∃ y o, C.fromYo y o = some z) ∨
    C.parseWeek s = .ok z := by
  unfold parseDate at h
  split at h
  · exact Or.inr (Or.inr h)
  split at h
  · cases h
  simp only at h
  split at h
  · split at h
    all_goals first
      | (cases h; done)
      | skip
    · obtain ⟨y, -, h⟩ := bind_ok h; exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
    · obtain ⟨y, -, h⟩ := bind_ok h; obtain ⟨m, -, h⟩ := bind_ok h
      exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
    · obtain ⟨y, -, h⟩ := bind_ok h; obtain ⟨m, -, h⟩ := bind_ok h
      obtain ⟨d, -, h⟩ := bind_ok h
      exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
  · split at h
    · cases h
    split at h
    · obtain ⟨y, -, h⟩ := bind_ok h; exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
    · obtain ⟨y, -, h⟩ := bind_ok h; obtain ⟨m, -, h⟩ := bind_ok h
      exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
    · obtain ⟨y, -, h⟩ := bind_ok h; obtain ⟨o, -, h⟩ := bind_ok h
      split at h
      · rename_i z' hz; cases h; exact Or.inr (Or.inl ⟨_, _, hz⟩)
      · cases h
    · obtain ⟨y, -, h⟩ := bind_ok h; obtain ⟨m, -, h⟩ := bind_ok h
      obtain ⟨d, -, h⟩ := bind_ok h
      exact Or.inl ⟨_, _, _, ymd_ok C _ _ _ _ _ h⟩
    · cases h

/-- A leading `-` (negative year) is rejected with the documented message. -/
theorem parseDate_negative (s : String) (hW : s.contains 'W' = false) (h : s.startsWith "-" = true) :
    parseDate C s = .error s!"Unsupported date string: {s}" := by
  simp [parseDate, hW, h]

/-- `if parts.len() > i { parts[i].parse()? } else { 0 }` -/
def optPart (parts : List String) (i : Nat) (err : String) : Except String Nat :=
  if parts.length > i then pU32 C (parts.getD i "") err else .ok 0

-- RUST graph/src/runtime/functions/temporal.rs `parse_time_string` [PROVEN] Parse.parseTime: parseTime_ok (result < 86400), parseTime_compact_rejects (#3125 1ea868116)
/-- `parse_time_string` (temporal.rs). -/
def parseTime (s0 : String) : Except String Nat :=
  let s := (s0.splitOn ".").headD s0
  let hms (h m sec : Nat) : Except String Nat :=
    match fromHms h m sec with | some t => .ok t | none => .error s!"Invalid time: {s}"
  if s.contains ':' then
    let parts := s.splitOn ":"
    do
      let hour ← pU32 C (parts.headD "") s!"Invalid hour: {s}"
      let minute ← optPart C parts 1 s!"Invalid minute: {s}"
      let second ← optPart C parts 2 s!"Invalid second: {s}"
      hms hour minute second
  else
    let digits := digitsOnly s
    if !allDigits s then .error s!"Invalid time string: {s}"   -- temporal.rs (#3125)
    else
    match digits.length with
    | 2 => do let h ← pU32 C digits s!"Invalid hour: {s}"; hms h 0 0
    | 4 => do
        let h ← pU32 C (sub digits 0 2) s!"Invalid hour: {s}"
        let m ← pU32 C ((sub digits 2 2)) s!"Invalid minute: {s}"
        hms h m 0
    | 6 => do
        let h ← pU32 C (sub digits 0 2) s!"Invalid hour: {s}"
        let m ← pU32 C ((sub digits 2 2)) s!"Invalid minute: {s}"
        let sec ← pU32 C ((sub digits 4 2)) s!"Invalid second: {s}"
        hms h m sec
    | _ => .error s!"Invalid time string: {s}"

theorem hms_ok (s : String) (h m sec t : Nat)
    (e : (match fromHms h m sec with | some t => Except.ok t | none => .error s!"Invalid time: {s}")
      = (Except.ok t : Except String Nat)) : t < 86400 := by
  split at e
  · rename_i t' ht; cases e; exact fromHms_lt _ _ _ _ ht
  · cases e

/-- Every successfully parsed time is a valid second of the day. -/
theorem parseTime_ok (s : String) (t : Nat) (h : parseTime C s = .ok t) : t < 86400 := by
  unfold parseTime at h; simp only at h
  split at h
  · obtain ⟨_, -, h⟩ := bind_ok h; obtain ⟨_, -, h⟩ := bind_ok h
    obtain ⟨_, -, h⟩ := bind_ok h; exact hms_ok _ _ _ _ _ h
  · split at h
    · cases h
    split at h
    · obtain ⟨_, -, h⟩ := bind_ok h; exact hms_ok _ _ _ _ _ h
    · obtain ⟨_, -, h⟩ := bind_ok h; obtain ⟨_, -, h⟩ := bind_ok h; exact hms_ok _ _ _ _ _ h
    · obtain ⟨_, -, h⟩ := bind_ok h; obtain ⟨_, -, h⟩ := bind_ok h
      obtain ⟨_, -, h⟩ := bind_ok h; exact hms_ok _ _ _ _ _ h
    · cases h

/-! ## The compact forms reject non-digits -/

theorem digitsOnly_of_allDigits (s : String) (h : allDigits s = true) : digitsOnly s = s := by
  unfold digitsOnly
  unfold allDigits at h
  rw [List.filter_eq_self.mpr (by simpa using h)]
  simp

/-- **#3125**: in the compact branch (no `W`, no leading `-`, no `-`) a string with any
non-digit character is rejected outright — it is no longer reduced to its digits. -/
theorem parseDate_compact_rejects (s : String) (hW : s.contains 'W' = false)
    (hn : s.startsWith "-" = false) (hh : s.contains '-' = false) (hd : allDigits s = false) :
    parseDate C s = .error s!"Invalid date string: {s}" := by
  simp [parseDate, hW, hn, hh, hd]

/-- The compact branch now dispatches on `s` itself: `digits_only == s` whenever the
branch gets past the guard, so nothing is silently dropped. -/
theorem parseDate_compact_ok_allDigits (s : String) (z : Int) (hW : s.contains 'W' = false)
    (hh : s.contains '-' = false) (h : parseDate C s = .ok z) :
    allDigits s = true ∧ digitsOnly s = s := by
  by_cases hd : allDigits s = true
  · exact ⟨hd, digitsOnly_of_allDigits s hd⟩
  · have hd' : allDigits s = false := by simpa using hd
    by_cases hn : s.startsWith "-" = true
    · simp [parseDate, hW, hn] at h
    · have hn' : s.startsWith "-" = false := by simpa using hn
      rw [parseDate_compact_rejects C s hW hn' hh hd'] at h; cases h

/-- Same guard for colon-less times (the fraction is stripped first). -/
theorem parseTime_compact_rejects (s0 : String) (hc : ((s0.splitOn ".").headD s0).contains ':' = false)
    (hd : allDigits ((s0.splitOn ".").headD s0) = false) :
    parseTime C s0 = .error s!"Invalid time string: {(s0.splitOn ".").headD s0}" := by
  unfold parseTime
  simp only
  generalize (s0.splitOn ".").headD s0 = s at hc hd ⊢
  simp [hc, hd]

/-- The `W` dispatch comes before the #3125 guard, so the guard does not reach
`parse_week_date`. That used to crash on `date('2020W1é')` (`&rest[..2]`, W2-temporal-3);
since #2950 it splits with `split_at_checked`
(temporal.rs, `weekSlice`) and errors (`weekSlice_err_iff`, `week_slice_errors`). -/
theorem parseDate_week_first (s : String) (hW : s.contains 'W' = true) :
    parseDate C s = C.parseWeek s := by
  simp [parseDate, hW]

/-- The Rust tests' junk dates (`compact_date_rejects_*` in the `temporal.rs` test module) are rejected (`localtime('xx123456yy')`
is `parseTime_compact_rejects`: core `String.splitOn` does not reduce on literals). -/
theorem compact_junk_examples :
    parseDate C "2o15o7o21" = .error "Invalid date string: 2o15o7o21" ∧
    parseDate C "hello20230506world" = .error "Invalid date string: hello20230506world" ∧
    parseDate C "+2015" = .error "Invalid date string: +2015" ∧
    parseDate C "2015 07 21" = .error "Invalid date string: 2015 07 21" :=
  ⟨parseDate_compact_rejects C _ (by simp) (by simp) (by simp) (by decide),
   parseDate_compact_rejects C _ (by simp) (by simp) (by simp) (by decide),
   parseDate_compact_rejects C _ (by simp) (by simp) (by simp) (by decide),
   parseDate_compact_rejects C _ (by simp) (by simp) (by simp) (by decide)⟩

-- RUST graph/src/runtime/functions/temporal.rs `parse_datetime_string` [PROVEN] Parse.parseDatetime: parseDatetime_ok, parseDatetime_noT
/-- `parse_datetime_string` (temporal.rs): split at the first `T`. -/
def parseDatetime (s : String) : Except String (Int × Nat) :=
  match s.splitOn "T" with
  | [] | [_] => do let d ← parseDate C s; pure (d, 0)
  | datePart :: rest => do
      let d ← parseDate C datePart
      let t ← parseTime C ("T".intercalate rest)
      pure (d, t)

theorem parseDatetime_ok (s : String) (d : Int) (t : Nat) (h : parseDatetime C s = .ok (d, t)) :
    t < 86400 := by
  unfold parseDatetime at h; split at h
  · obtain ⟨_, -, h⟩ := bind_ok h; cases h; decide
  · obtain ⟨_, -, h⟩ := bind_ok h; cases h; decide
  · obtain ⟨_, -, h⟩ := bind_ok h; obtain ⟨t', ht, h⟩ := bind_ok h; cases h
    exact parseTime_ok C _ _ ht

/-- Without a `T` the time is midnight and the date is `parse_date_string` of the whole. -/
theorem parseDatetime_noT (s : String) (h : s.splitOn "T" = [s]) :
    parseDatetime C s = (do let d ← parseDate C s; pure (d, 0)) := by
  simp [parseDatetime, h]

/-! ## `parse_duration_string` (temporal.rs) -/

/-- The seven accumulators `(years, months, 0, days, hours, minutes, seconds)`. -/
structure DurAcc where
  years : Int := 0
  months : Int := 0
  days : Int := 0
  hours : Int := 0
  minutes : Int := 0
  seconds : Int := 0

/-- `i64::checked_*`: `some x` iff `x` is in i64 range. -/
def chk64 (x : Int) : Option Int := if decide (-2 ^ 63 ≤ x) && decide (x < 2 ^ 63) then some x else none

/-- The date-part loop (temporal.rs): digits and `-` accumulate, a letter commits
the number; since #2987 `W`/`D` use `checked_mul`/`checked_add` and error on overflow. -/
def dateLoop : List Char → String → DurAcc → Except String DurAcc
  | [], buf, a =>
    -- since #3574 (e0a34e480): a trailing number with no unit (`P5`, `P1Y5`, `P-`) is an error
    if buf.isEmpty then .ok a else .error s!"Duration component has no unit: {buf}"
  | ch :: cs, buf, a =>
    if ch.isDigit || ch == '-' then dateLoop cs (buf.push ch) a
    else match C.parseI64 buf with
      | none => .error s!"Invalid number in duration: {buf}"
      | some n =>
        match ch with
        | 'Y' => dateLoop cs "" { a with years := n }
        | 'M' => dateLoop cs "" { a with months := n }
        | 'W' => match chk64 (n * 7) >>= fun w => chk64 (a.days + w) with
          | some d => dateLoop cs "" { a with days := d }
          | none => .error s!"Duration overflow: weeks={n}"
        | 'D' => match chk64 (a.days + n) with
          | some d => dateLoop cs "" { a with days := d }
          | none => .error s!"Duration overflow: days={n}"
        | _ => .error s!"Unknown duration component: {ch}"

/-- The time-part loop: also accepts `.`, and drops the fraction before parsing. -/
def timeLoop : List Char → String → DurAcc → Except String DurAcc
  | [], buf, a =>
    if buf.isEmpty then .ok a else .error s!"Duration component has no unit: {buf}"
  | ch :: cs, buf, a =>
    if ch.isDigit || ch == '-' || ch == '.' then timeLoop cs (buf.push ch) a
    else match C.parseI64 ((buf.splitOn ".").headD buf) with
      | none => .error s!"Invalid number in duration: {buf}"
      | some n =>
        match ch with
        | 'H' => timeLoop cs "" { a with hours := n }
        | 'M' => timeLoop cs "" { a with minutes := n }
        | 'S' => timeLoop cs "" { a with seconds := n }
        | _ => .error s!"Unknown duration time component: {ch}"

/-- `if let Some(tp) = time_part { ..loop.. }` -/
def timeOpt (tp : Option String) (a : DurAcc) : Except String DurAcc :=
  match tp with
  | none => .ok a
  | some tp => timeLoop C tp.toList "" a

-- RUST graph/src/runtime/functions/temporal.rs `parse_duration_string` [PROVEN] Parse.parseDuration/dateLoop/timeLoop: parseDuration_weeks, parseDuration_noP; #2987 checked W/D: dateLoop_week_overflow, dateLoop_day_overflow, dateLoop_days_i64, week_string_overflow_errors; W2-temporal-8 fixed (counterexample removed in bbee75955; the last revision that has them is 17ccc5412)
def parseDuration (s0 : String) : Except String (Int × Int × Int × Int × Int × Int × Int) :=
  if s0.startsWith "P" then
    let s := String.ofList (s0.toList.drop 1)
    let (datePart, timePart) := match s.splitOn "T" with
      | [] | [_] => (s, none)
      | d :: rest => (d, some ("T".intercalate rest))
    do
      let a ← dateLoop C datePart.toList "" {}
      let a ← timeOpt C timePart a
      pure (a.years, a.months, 0, a.days, a.hours, a.minutes, a.seconds)
  else .error s!"Duration string must start with 'P': {s0}"

/-- The weeks slot is always 0 (weeks are folded into days), and a string not starting
with `P` is rejected. -/
theorem parseDuration_weeks (s : String) (r : Int × Int × Int × Int × Int × Int × Int)
    (h : parseDuration C s = .ok r) : r.2.2.1 = 0 := by
  unfold parseDuration at h; split at h
  · simp only at h; obtain ⟨_, -, h⟩ := bind_ok h; obtain ⟨_, -, h⟩ := bind_ok h; cases h; rfl
  · cases h

theorem parseDuration_noP (s : String) (h : s.startsWith "P" = false) :
    parseDuration C s = .error s!"Duration string must start with 'P': {s}" := by
  simp [parseDuration, h]

/-! ### A trailing number with no unit is an error -/

/-- Date part ends while the number buffer is non-empty (`P5`, `P1Y5`, `P-`): error. Before
#3574 the buffer was silently dropped and `duration('P5')` was the zero duration. -/
theorem dateLoop_trailing_number (buf : String) (a : DurAcc) (h : buf.isEmpty = false) :
    dateLoop C [] buf a = .error s!"Duration component has no unit: {buf}" := by
  simp [dateLoop, h]

/-- Same for the time part (`PT5`, `P1DT2H3`). -/
theorem timeLoop_trailing_number (buf : String) (a : DurAcc) (h : buf.isEmpty = false) :
    timeLoop C [] buf a = .error s!"Duration component has no unit: {buf}" := by
  simp [timeLoop, h]

/-- A clean end (nothing buffered) still succeeds. -/
theorem dateLoop_end_ok (a : DurAcc) : dateLoop C [] "" a = .ok a := by simp [dateLoop]
theorem timeLoop_end_ok (a : DurAcc) : timeLoop C [] "" a = .ok a := by simp [timeLoop]

/-- The one-character string after `P` is `5`: `duration('P5')` errors. -/
theorem parseDuration_P5 :
    dateLoop C "5".toList "" {} = .error "Duration component has no unit: 5" := by
  have : "5".toList = ['5'] := by decide
  rw [this]
  simp [dateLoop, Char.isDigit]
  rfl

/-! ### The week/day accumulator never wraps -/

/-- `W` with a week count whose `n * 7` leaves i64 is an error, not a wrap
(W2-temporal-8 fixed). -/
theorem dateLoop_week_overflow (cs : List Char) (buf : String) (a : DurAcc) (n : Int)
    (hp : C.parseI64 buf = some n) (hov : chk64 (n * 7) = none) :
    dateLoop C ('W' :: cs) buf a = .error s!"Duration overflow: weeks={n}" := by
  simp [dateLoop, hp, hov, bind, Option.bind]

/-- `D` whose sum with the days so far leaves i64 is an error. -/
theorem dateLoop_day_overflow (cs : List Char) (buf : String) (a : DurAcc) (n : Int)
    (hp : C.parseI64 buf = some n) (hov : chk64 (a.days + n) = none) :
    dateLoop C ('D' :: cs) buf a = .error s!"Duration overflow: days={n}" := by
  simp [dateLoop, hp, hov]

/-- The repro `duration('P2635249153387078803W')`: once the number parses, main errors
(pre-#2987: `P5D`). -/
theorem week_string_overflow_errors (cs : List Char) (buf : String) (a : DurAcc)
    (hp : C.parseI64 buf = some 2635249153387078803) :
    dateLoop C ('W' :: cs) buf a =
      .error s!"Duration overflow: weeks={(2635249153387078803 : Int)}" :=
  dateLoop_week_overflow C cs buf a _ hp (by decide)

theorem chk64_some {x y : Int} (h : chk64 x = some y) : y = x ∧ -2 ^ 63 ≤ x ∧ x < 2 ^ 63 := by
  unfold chk64 at h
  split at h
  · rename_i hc; simp only [Bool.and_eq_true, decide_eq_true_eq] at hc; cases h; exact ⟨rfl, hc⟩
  · cases h

/-- Every `days` the main date-part loop returns lies in i64: no input can make it wrap
(an out-of-range sum is an error, `dateLoop_week_overflow`). -/
theorem dateLoop_days_i64 : ∀ (l : List Char) (buf : String) (a r : DurAcc),
    -2 ^ 63 ≤ a.days → a.days < 2 ^ 63 → dateLoop C l buf a = .ok r →
    -2 ^ 63 ≤ r.days ∧ r.days < 2 ^ 63
  | [], buf, a, r, h0, h1, h => by
    simp only [dateLoop] at h; split at h
    · cases h; exact ⟨h0, h1⟩
    · cases h
  | ch :: cs, buf, a, r, h0, h1, h => by
    unfold dateLoop at h
    split at h
    · exact dateLoop_days_i64 cs _ a r h0 h1 h
    · split at h
      · cases h
      · rename_i n _
        split at h
        · exact dateLoop_days_i64 cs _ _ r (by simpa using h0) (by simpa using h1) h
        · exact dateLoop_days_i64 cs _ _ r (by simpa using h0) (by simpa using h1) h
        · split at h
          · rename_i d hd
            cases hw : chk64 (n * 7) with
            | none => simp [hw, bind, Option.bind] at hd
            | some w =>
              simp only [hw, bind, Option.bind] at hd
              obtain ⟨-, hd0, hd1⟩ := chk64_some hd
              have := (chk64_some hd).1
              exact dateLoop_days_i64 cs _ _ r (by simp only; omega) (by simp only; omega) h
          · cases h
        · split at h
          · rename_i d hd
            obtain ⟨hdx, hd0, hd1⟩ := chk64_some hd
            exact dateLoop_days_i64 cs _ _ r (by simp only; omega) (by simp only; omega) h
          · cases h
        · cases h

end FalkorTemporal.Fns
