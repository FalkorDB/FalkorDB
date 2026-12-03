import FalkorTemporal.Parse
/-!
# Temporal constructors: `*_pure`, `*_struct_pure`, the clock `*_fn`s and `register`
(functions/temporal.rs)

`construct_duration_secs` (PROVEN in Duration.lean as `constructDuration`) and
`date_from_components` (Constructors.lean) are parameters, as is
`construct_duration_secs_float` (`cdsF`: f32/f64 arithmetic, NOT COVERED). `unreachable!()`
is the result `Res.unreachable`; the theorems show it is dead for every argument the
declared type admits. The clock is an argument (`now`, seconds; `nowMs`, milliseconds).

Since #3607 the binder's struct rewrite passes one child per slot plus a presence mask
(`rewriteArgs`); `*Struct_eq_map` prove the rewritten call equals the map call for
`date`, `localtime`, `localdatetime` and `duration`.
-/
namespace FalkorTemporal.Fns

inductive Res (α : Type) where
  | ok (a : α) | err (s : String) | unreachable

def ofExcept {α β : Type} (f : α → β) : Except String α → Res β
  | .ok a => .ok (f a)
  | .error e => .err e

variable {F : Type} (N : Num F) (C : Chrono) (dfc : DFC)

/-- `construct_duration_secs` signature (PROVEN as `constructDuration`). -/
abbrev CDS := Int → Int → Int → Int → Int → Int → Int → Except String Int

/-- `construct_duration_secs_float` signature (temporal.rs, f32 arithmetic; a parameter). -/
abbrev CDSF (F : Type) := List F → Except String Int

/-- `date.and_hms_opt(0,0,0).unwrap().and_utc().timestamp()`: midnight of day `d`
(`unwrap` cannot fail: 00:00:00 is always valid). -/
def midnight (d : Int) : Int := d * 86400

/-- `date_pure` (temporal.rs). -/
def datePure : List (TV F) → Res (TV F)
  | .map m :: _ => ofExcept (fun d => .date (midnight d))
      (match mapComponents m dateSlots [] false dateOrder with
       | .error e => .error e
       | .ok vals => dateFromValues dfc vals)
  | .str s :: _ => ofExcept (fun d => .date (midnight d)) (parseDate C s)
  | .null :: _ => .ok .null
  | _ => .unreachable

/-- `localtime_pure` (temporal.rs): the time on 1970-01-01, i.e. its second of day. -/
def localtimePure : List (TV F) → Res (TV F)
  | .map m :: _ => ofExcept (fun (t : Nat) => TV.time (t : Int))
      (match mapComponents m localtimeSlots subsecondKeys false localtimeOrder with
       | .error e => .error e
       | .ok vals => timeFromValues vals)
  | .str s :: _ => ofExcept (fun (t : Nat) => TV.time (t : Int)) (parseTime C s)
  | .null :: _ => .ok .null
  | _ => .unreachable

/-- `localdatetime_pure` (temporal.rs): all ten components are type-checked
(`int_components`) before the date and the time are built. -/
def localdatetimePure : List (TV F) → Res (TV F)
  | .map m :: _ =>
    match mapComponents m localdatetimeSlots subsecondKeys false localdatetimeOrder with
    | .error e => .err e
    | .ok vals =>
      match intComponents vals localdatetimeSlots localdatetimeOrder with
      | .error e => .err e
      | .ok c =>
        match dfc (c 0) (c 1) (c 2) (c 3) (c 4) (c 5) (c 6) with
        | .error e => .err e
        | .ok d => ofExcept (fun (t : Nat) => TV.datetime (midnight d + t))
            (timeFromComponents (c 7) (c 8) (c 9))
  | .str s :: _ => ofExcept (fun p => .datetime (midnight p.1 + p.2)) (parseDatetime C s)
  | .null :: _ => .ok .null
  | _ => .unreachable

/-- The seven duration fields, in `DURATION_SLOTS` order. -/
def durKeys : List String := ["years", "months", "weeks", "days", "hours", "minutes", "seconds"]

/-- `DURATION_ORDER` (temporal.rs). -/
def durOrder : List Nat := [0, 1, 2, 3, 4, 5, 6]

def upd {α : Type} (f : Nat → α) (i : Nat) (x : α) : Nat → α := fun j => if j = i then x else f j

/-- The loop of `duration_from_values` (temporal.rs): `ints`, `floats`, `any_float`, and
`bad`, the last non-numeric component (C overwrites its error slot). -/
def dvLoop (vals : Nat → Option (TV F)) : List String → Nat → (Nat → Int) → (Nat → F) → Bool →
    Option String → Except String ((Nat → Int) × (Nat → F) × Bool)
  | [], _, ints, fl, af, bad => match bad with
    | some e => .error e
    | none => .ok (ints, fl, af)
  | key :: ks, i, ints, fl, af, bad =>
    match vals i with
    | none => dvLoop vals ks (i + 1) ints fl af bad
    | some (.int n) => dvLoop vals ks (i + 1) (upd ints i n) (upd fl i (N.ofInt n)) af bad
    | some (.float f) => dvLoop vals ks (i + 1) ints (upd fl i f) true bad
    | some _ => dvLoop vals ks (i + 1) ints fl af (some s!"{key} must be a numerical value")

/-- `duration_from_values` (temporal.rs). -/
def durationFromValues (cds : CDS) (cdsF : CDSF F) (vals : Nat → Option (TV F)) : Res (TV F) :=
  match dvLoop N vals durKeys 0 (fun _ => 0) (fun _ => N.ofInt 0) false none with
  | .error e => .err e
  | .ok (ints, fl, af) =>
    ofExcept .duration
      (if af then cdsF ((List.range 7).map fl)
       else cds (ints 0) (ints 1) (ints 2) (ints 3) (ints 4) (ints 5) (ints 6))

/-- `duration_pure` (temporal.rs). -/
def durationPure (cds : CDS) (cdsF : CDSF F) : List (TV F) → Res (TV F)
  | .map m :: _ =>
    match mapComponents m durKeys [] true durOrder with
    | .error e => .err e
    | .ok vals => durationFromValues N cds cdsF vals
  | .str s :: _ =>
    match parseDuration C s with
    | .error e => .err e
    | .ok (y, mo, w, d, h, mi, se) => ofExcept .duration (cds y mo w d h mi se)
  | .null :: _ => .ok .null
  | _ => .unreachable

/-- `duration_struct_pure` (temporal.rs). -/
def durationStructPure (cds : CDS) (cdsF : CDSF F) (args : List (TV F)) : Res (TV F) :=
  durationFromValues N cds cdsF (structComponents args)

/-- `date_struct_pure` (temporal.rs). -/
def dateStructPure (args : List (TV F)) : Res (TV F) :=
  ofExcept (fun d => .date (midnight d))
    (match structInts args dateSlots dateOrder with
     | .error e => .error e
     | .ok c => dfc (c 0) (c 1) (c 2) (c 3) (c 4) (c 5) (c 6))

/-- `localtime_struct_pure` (temporal.rs). -/
def localtimeStructPure (args : List (TV F)) : Res (TV F) :=
  ofExcept (fun (t : Nat) => TV.time (t : Int))
    (match structInts args localtimeSlots localtimeOrder with
     | .error e => .error e
     | .ok c => timeFromComponents (c 0) (c 1) (c 2))

/-- `localdatetime_struct_pure` (temporal.rs): all ten components validated first. -/
def localdatetimeStructPure (args : List (TV F)) : Res (TV F) :=
  match structInts args localdatetimeSlots localdatetimeOrder with
  | .error e => .err e
  | .ok c =>
    match dfc (c 0) (c 1) (c 2) (c 3) (c 4) (c 5) (c 6) with
    | .error e => .err e
    | .ok d => ofExcept (fun (t : Nat) => TV.datetime (midnight d + t))
        (timeFromComponents (c 7) (c 8) (c 9))

/-! ### Theorems: dispatch, dead `unreachable!()` -/

/-- The declared argument type `Map | String | Null`. -/
def MSN : TV F → Prop
  | .map _ | .str _ | .null => True
  | _ => False

theorem ofExcept_ne {α β : Type} (f : α → β) (e : Except String α) : ofExcept f e ≠ .unreachable := by
  cases e <;> (intro h; cases h)

theorem pure_not_unreachable (cds : CDS) (cdsF : CDSF F) (a : TV F) (rest : List (TV F)) (h : MSN a) :
    datePure C dfc (a :: rest) ≠ .unreachable ∧ localtimePure C (a :: rest) ≠ .unreachable ∧
    localdatetimePure C dfc (a :: rest) ≠ .unreachable ∧
    durationPure N C cds cdsF (a :: rest) ≠ .unreachable := by
  cases a <;> simp [MSN] at h <;>
    simp only [datePure, localtimePure, localdatetimePure, durationPure, durationFromValues] <;>
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (repeat' split) <;>
    first | exact ofExcept_ne _ _ | (intro h; cases h)

theorem pure_null (cds : CDS) (cdsF : CDSF F) (rest : List (TV F)) :
    datePure C dfc (.null :: rest) = .ok .null ∧ localtimePure C (.null :: rest) = .ok .null ∧
    localdatetimePure C dfc (.null :: rest) = .ok .null ∧
    durationPure N C cds cdsF (.null :: rest) = .ok .null := ⟨rfl, rfl, rfl, rfl⟩

/-- A `date(...)` value is always a midnight timestamp. -/
theorem datePure_midnight (args : List (TV F)) (t : Int) (h : datePure C dfc args = .ok (.date t)) :
    t % 86400 = 0 := by
  unfold datePure at h
  split at h <;> (try cases h)
  all_goals (unfold ofExcept at h; split at h <;> cases h; simp [midnight])

theorem timeFromValues_ok (vals : Nat → Option (TV F)) (t : Nat) (h : timeFromValues vals = .ok t) :
    t < 86400 := by
  unfold timeFromValues at h; split at h
  · cases h
  · exact (timeFromComponents_ok _ _ _ _ h).1

/-- A `localtime(...)` value is a second of the day. -/
theorem localtimePure_range (args : List (TV F)) (t : Int)
    (h : localtimePure C args = .ok (.time t)) : 0 ≤ t ∧ t < 86400 := by
  unfold localtimePure at h
  split at h <;> (try cases h)
  · unfold ofExcept at h; split at h <;> cases h
    rename_i t' ht
    split at ht
    · cases ht
    · have := timeFromValues_ok _ _ ht; omega
  · unfold ofExcept at h; split at h <;> cases h
    rename_i t' ht; have := parseTime_ok C _ _ ht; omega

/-! ### The binder's rewrite (#3607): map form = slot form -/

/-- The presence mask the binder appends (`mask |= 1 << i` for each written slot `i`;
the bits are distinct, so `|` is `+`). -/
def maskFor (m : List (String × TV F)) : List String → Int
  | [] => 0
  | s :: ss => (if (m.lookup s).isSome then 1 else 0) + 2 * maskFor m ss

/-- The children `rewrite_struct_constructor` produces for a literal map `m` whose keys are
all slots (binder.rs): one per slot (`Constant(Null)` when absent), then the mask.
eval.rs evaluates them in place (a non-null constant is its value). -/
def rewriteArgs (keys : List String) (m : List (String × TV F)) : List (TV F) :=
  keys.map (fun s => (m.lookup s).getD .null) ++ [.int (maskFor m keys)]

theorem bitAt_maskFor (m : List (String × TV F)) :
    ∀ (keys : List String) (i : Nat),
      bitAt (maskFor m keys) i = (keys[i]?.any fun s => (m.lookup s).isSome)
  | [], i => by
    cases i <;> simp [maskFor, bitAt]
    rename_i i
    induction i with
    | zero => rfl
    | succ j ih => simp [bitAt, ih]
  | s :: ss, 0 => by
    simp only [maskFor, bitAt, List.getElem?_cons_zero, Option.any_some]
    cases (m.lookup s).isSome
    · simp
    · have : (1 + 2 * maskFor m ss) % 2 = 1 := by omega
      simp [this]
  | s :: ss, i + 1 => by
    simp only [maskFor, bitAt, List.getElem?_cons_succ]
    rw [← bitAt_maskFor m ss i]
    congr 1
    split <;> omega

theorem splitMask_append (xs : List (TV F)) (k : Int) : splitMask (xs ++ [.int k]) = (k, xs) := by
  simp [splitMask]

theorem lastMask_append (xs : List (TV F)) (k : Int) : lastMask (xs ++ [.int k]) = k := by
  simp [lastMask]

/-- The rewritten call's components are the map's: written slots `Some`, the rest `None`. -/
theorem structComponents_rewrite (keys : List String) (m : List (String × TV F)) :
    structComponents (rewriteArgs keys m) = fun i => keys[i]?.bind (List.lookup · m) := by
  funext i
  simp only [structComponents, rewriteArgs, splitMask_append, bitAt_maskFor, List.getElem?_map]
  cases keys[i]? with
  | none => simp
  | some s => cases h : m.lookup s <;> simp [h]

theorem siLoop_eq_icLoop (xs : List (TV F)) (k : Int) (keys : List String) :
    ∀ (order : List Nat) (out : Nat → Option Int) (bad : Option String),
      (∀ i ∈ order, i < xs.length) →
      siLoop (xs ++ [.int k]) k keys order out bad =
        icLoop (structComponents (xs ++ [.int k])) keys order out bad
  | [], _, _, _ => rfl
  | i :: is, out, bad, h => by
    have hi : i < xs.length := h i (by simp)
    have hr : ∀ j ∈ is, j < xs.length := fun j hj => h j (by simp [hj])
    have hg : (xs ++ [TV.int k]).getD i .null = xs[i] := by
      simp [List.getD, List.getElem?_append_left hi, List.getElem?_eq_getElem hi]
    simp only [siLoop, icLoop, structComponents, splitMask_append, hg]
    cases hb : bitAt k i with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact siLoop_eq_icLoop xs k keys is out bad hr
    | true =>
      simp only [↓reduceIte, List.getElem?_eq_getElem hi]
      cases intComponent xs[i] (keys.getD i "") with
      | error e => exact siLoop_eq_icLoop xs k keys is out _ hr
      | ok n => exact siLoop_eq_icLoop xs k keys is _ bad hr

/-- `struct_ints` is `int_components` of `struct_components` (the fused per-row path), for
any check `order` of slot indices. -/
theorem structInts_rewrite (keys : List String) (order : List Nat)
    (ho : ∀ i ∈ order, i < keys.length) (m : List (String × TV F)) :
    structInts (rewriteArgs keys m) keys order =
      intComponents (fun i => keys[i]?.bind (List.lookup · m)) keys order := by
  rw [← structComponents_rewrite keys m]
  simp only [structInts, intComponents, rewriteArgs, lastMask_append]
  exact siLoop_eq_icLoop _ _ keys order _ _ (by simpa using ho)

theorem position_of_mem (k : String) :
    ∀ (keys : List String), k ∈ keys → (∀ a ∈ keys, ieq a k = true → a = k) →
      ∃ i, position (fun s => ieq s k) keys = some i ∧ keys[i]? = some k
  | [], h, _ => by simp at h
  | s :: ss, h, hd => by
    simp only [position]
    by_cases e : ieq s k = true
    · have := hd s (by simp) e; subst this; exact ⟨0, by simp [e]⟩
    · have hs : s ≠ k := fun h' => by subst h'; exact e (ieq_refl s)
      have hk : k ∈ ss := by
        rcases List.mem_cons.1 h with h' | h'
        · exact absurd h'.symm hs
        · exact h'
      obtain ⟨i, hp, hi⟩ := position_of_mem k ss hk (fun a ha => hd a (by simp [ha]))
      exact ⟨i + 1, by simp [e, hp], by simpa using hi⟩

theorem lookup_none_of_not_mem {β : Type} (k : String) (l : List (String × β))
    (h : k ∉ l.map Prod.fst) : l.lookup k = none := by
  induction l with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    have hne : k ≠ a := fun e => h (by simp [e])
    have : (k == a) = false := by simp [hne]
    simp only [List.lookup, this]
    exact ih (fun hm => h (by simp [hm]))

theorem getElem?_inj_of_nodup {α : Type} :
    ∀ (l : List α) (i j : Nat) (a : α), l.Nodup → l[i]? = some a → l[j]? = some a → i = j
  | [], _, _, _, _, h, _ => by simp at h
  | x :: xs, i, j, a, hn, hi, hj => by
    rw [List.nodup_cons] at hn
    cases i with
    | zero =>
      cases j with
      | zero => rfl
      | succ j =>
        simp at hi hj; subst hi
        exact absurd (List.mem_of_getElem? hj) hn.1
    | succ i =>
      cases j with
      | zero =>
        simp at hi hj; subst hj
        exact absurd (List.mem_of_getElem? hi) hn.1
      | succ j =>
        simp at hi hj
        rw [getElem?_inj_of_nodup xs i j a hn.2 hi hj]

/-- The `map_components` loop on a map whose keys are distinct slot names. -/
theorem mcLoop_exact (keys extra : List String) (hkn : keys.Nodup)
    (hdist : ∀ a ∈ keys, ∀ b ∈ keys, ieq a b = true → a = b) (ext : Nat → Option (TV F)) :
    ∀ (m : List (String × TV F)) (out : Nat → Option (TV F)),
      (m.map Prod.fst).Nodup → (∀ k ∈ m.map Prod.fst, k ∈ keys) →
      (∀ j k, keys[j]? = some k → k ∈ m.map Prod.fst → out j = none) →
      mcLoop keys extra m out false ext =
        (fun j => (keys[j]?.bind (List.lookup · m)).or (out j), false, ext)
  | [], out, _, _, _ => by simp [mcLoop]
  | (k, v) :: kvs, out, hnd, hk, hout => by
    simp only [List.map_cons, List.nodup_cons] at hnd
    have hkk : k ∈ keys := hk k (by simp)
    obtain ⟨i, hp, hi⟩ := position_of_mem k keys hkk (fun a ha => hdist a ha k hkk)
    have hoi : out i = none := hout i k hi (by simp)
    simp only [mcLoop, hp, hoi]
    rw [mcLoop_exact keys extra hkn hdist ext kvs (setAt out i v) hnd.2
      (fun k' hk' => hk k' (by simp [hk']))]
    · congr 1
      funext j
      by_cases hj : j = i
      · subst hj
        rw [hi]
        simp [setAt, lookup_none_of_not_mem k kvs hnd.1, List.lookup]
      · simp only [setAt, hj, ↓reduceIte]
        cases hkj : keys[j]? with
        | none => rfl
        | some s =>
          have hs : s ≠ k := fun e => hj (getElem?_inj_of_nodup keys j i k hkn (e ▸ hkj) hi)
          have : (s == k) = false := by simp [hs]
          simp [List.lookup, this]
    · intro j k' hj hk'
      simp only [setAt]
      split
      · rename_i e; subst e
        rw [hi] at hj; cases hj; exact absurd hk' hnd.1
      · exact hout j k' hj (by simp [hk'])

/-- No sub-second key written: the sub-second scan finds nothing. -/
theorem extraBad_none :
    ∀ (ks : List String) (i : Nat) (bad : Option String),
      extraBad (fun _ => (none : Option (TV F))) ks i bad = bad
  | [], _, _ => rfl
  | _ :: ks, i, bad => by simp only [extraBad]; exact extraBad_none ks (i + 1) bad

/-- `map_components` on such a map: no error, slot `i` holds `map[keys[i]]`. -/
theorem mapComponents_exact (keys extra : List String) (numeric : Bool) (order : List Nat)
    (hkn : keys.Nodup) (hdist : ∀ a ∈ keys, ∀ b ∈ keys, ieq a b = true → a = b)
    (m : List (String × TV F)) (hnd : (m.map Prod.fst).Nodup) (hk : ∀ k ∈ m.map Prod.fst, k ∈ keys) :
    mapComponents m keys extra numeric order = .ok fun i => keys[i]?.bind (List.lookup · m) := by
  unfold mapComponents
  rw [mcLoop_exact keys extra hkn hdist _ m _ hnd hk (fun _ _ _ _ => rfl)]
  simp [extraBad_none]

theorem dateSlots_wf : dateSlots.Nodup ∧ ∀ a ∈ dateSlots, ∀ b ∈ dateSlots, ieq a b = true → a = b := by
  decide
theorem localtimeSlots_wf :
    localtimeSlots.Nodup ∧ ∀ a ∈ localtimeSlots, ∀ b ∈ localtimeSlots, ieq a b = true → a = b := by
  decide
theorem durKeys_wf : durKeys.Nodup ∧ ∀ a ∈ durKeys, ∀ b ∈ durKeys, ieq a b = true → a = b := by
  decide
theorem localdatetimeSlots_wf : localdatetimeSlots.Nodup ∧
    ∀ a ∈ localdatetimeSlots, ∀ b ∈ localdatetimeSlots, ieq a b = true → a = b := by
  decide

/-- The map form and the positional-slot form agree on dates: for a literal map with
distinct slot keys (the only maps the binder rewrites, `rewriteStruct_unknown`), the
rewritten call (slots + presence mask) gives the map call's value or error. -/
theorem dateStruct_eq_map (m : List (String × TV F)) (hnd : (m.map Prod.fst).Nodup)
    (hk : ∀ k ∈ m.map Prod.fst, k ∈ dateSlots) :
    datePure C dfc [.map m] = dateStructPure dfc (rewriteArgs dateSlots m) := by
  simp only [datePure, dateStructPure, structInts_rewrite dateSlots dateOrder (by decide),
    mapComponents_exact dateSlots [] false dateOrder dateSlots_wf.1 dateSlots_wf.2 m hnd hk,
    dateFromValues]
  rfl

theorem localtimeStruct_eq_map (m : List (String × TV F)) (hnd : (m.map Prod.fst).Nodup)
    (hk : ∀ k ∈ m.map Prod.fst, k ∈ localtimeSlots) :
    localtimePure C [.map m] = localtimeStructPure (rewriteArgs localtimeSlots m) := by
  simp only [localtimePure, localtimeStructPure,
    structInts_rewrite localtimeSlots localtimeOrder (by decide),
    mapComponents_exact localtimeSlots subsecondKeys false localtimeOrder localtimeSlots_wf.1
      localtimeSlots_wf.2
      m hnd hk, timeFromValues]
  rfl

/-- Hence `duration({..})` through the map equals the slot form (same components, same
`duration_from_values`). -/
theorem durationStruct_eq_map (cds : CDS) (cdsF : CDSF F) (m : List (String × TV F))
    (hnd : (m.map Prod.fst).Nodup) (hk : ∀ k ∈ m.map Prod.fst, k ∈ durKeys) :
    durationPure N C cds cdsF [.map m] = durationStructPure N cds cdsF (rewriteArgs durKeys m) := by
  simp only [durationPure, durationStructPure, structComponents_rewrite,
    mapComponents_exact durKeys [] true durOrder durKeys_wf.1 durKeys_wf.2 m hnd hk]

/-- Integer components keep the integer path: `duration_from_values` on written `Int`s
calls `construct_duration_secs` with them (absent = 0). -/
theorem durationFromValues_ints (cds : CDS) (cdsF : CDSF F) (n : Nat → Int) :
    durationFromValues N cds cdsF (fun i => if i < 7 then some (.int (n i)) else none) =
      ofExcept .duration (cds (n 0) (n 1) (n 2) (n 3) (n 4) (n 5) (n 6)) := by
  simp [durationFromValues, dvLoop, durKeys, upd]

/-- A written `null` is an error, not a default (#3607), on both forms. -/
theorem date_null_component_errors :
    datePure C dfc [.map [("month", (.null : TV F))]] = .err "month must be an integer value" ∧
    dateStructPure dfc (rewriteArgs dateSlots [("month", (.null : TV F))]) =
      .err "month must be an integer value" := by
  constructor <;> rfl

/-- An unknown key is an error on the map form (the binder leaves such calls alone). -/
theorem date_unknown_key_errors :
    datePure C dfc [.map [("year", (.int 2020 : TV F)), ("foo", .int 5)]] = .err unknownKey := by
  rfl

theorem localdatetimeStruct_eq_map (m : List (String × TV F)) (hnd : (m.map Prod.fst).Nodup)
    (hk : ∀ k ∈ m.map Prod.fst, k ∈ localdatetimeSlots) :
    localdatetimePure C dfc [.map m] = localdatetimeStructPure dfc (rewriteArgs localdatetimeSlots m) := by
  simp only [localdatetimePure, localdatetimeStructPure,
    structInts_rewrite localdatetimeSlots localdatetimeOrder (by decide),
    mapComponents_exact localdatetimeSlots subsecondKeys false localdatetimeOrder
      localdatetimeSlots_wf.1
      localdatetimeSlots_wf.2 m hnd hk]

/-- The map `{month: 13, hour: null}`. -/
def ldtMap : List (String × TV F) := [("month", .int 13), ("hour", .null)]

/-- Every component is type-checked before the date is built: the `null` hour is reported
even though month 13 is invalid, on the map form and the slot form alike. -/
theorem ldt_hour_error_first :
    localdatetimePure C dfc [.map (ldtMap : List (String × TV F))] = .err "hour must be an integer value" ∧
    localdatetimeStructPure dfc (rewriteArgs localdatetimeSlots (ldtMap : List (String × TV F))) =
      .err "hour must be an integer value" := by
  constructor <;> rfl

/-- #3607: with several bad components the error is the last one in C's check order,
whatever order the map was written in (tests/test_functions.py), on the map and slot forms. -/
theorem last_bad_component_wins (cds : CDS) (cdsF : CDSF F) :
    datePure C dfc [.map [("week", (.null : TV F)), ("year", .null), ("dayOfWeek", .null)]] =
      .err "dayOfWeek must be an integer value" ∧
    datePure C dfc [.map [("quarter", (.null : TV F)), ("dayOfQuarter", .null), ("day", .null)]] =
      .err "day must be an integer value" ∧
    dateStructPure dfc (rewriteArgs dateSlots
      [("week", (.null : TV F)), ("year", .null), ("dayOfWeek", .null)]) =
      .err "dayOfWeek must be an integer value" ∧
    localdatetimePure C dfc [.map [("hour", (.null : TV F)), ("year", .null)]] =
      .err "hour must be an integer value" ∧
    localdatetimeStructPure dfc (rewriteArgs localdatetimeSlots
      [("hour", (.null : TV F)), ("year", .null)]) = .err "hour must be an integer value" ∧
    localtimePure C [.map [("hour", (.int 1 : TV F)), ("nanosecond", .null), ("millisecond", .null)]] =
      .err "nanosecond must be an integer value" ∧
    durationPure N C cds cdsF [.map [("years", (.str "b" : TV F)), ("days", .str "a")]] =
      .err "days must be a numerical value" ∧
    durationPure N C cds cdsF [.map [("days", (.str "a" : TV F)), ("years", .str "b"), ("foo", .int 1)]] =
      .err "days must be a numerical value" := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ### Clock-reading functions (temporal.rs) -/

/-- `Utc::now()` / `transaction_timestamp` as a timestamp in seconds. -/
def todayMidnight (now : Int) : Int := midnight (now / 86400)   -- `date_naive()` (floor)
def timeOfDay (now : Int) : Int := now % 86400                  -- `.time()` on 1970-01-01

/-- `timestamp_fn` (temporal.rs): `now.timestamp_millis()`. -/
def timestampFn (nowMs : Int) (args : List (TV F)) : Res (TV F) :=
  if args = [] then .ok (.int nowMs) else .unreachable   -- `debug_assert!(args.is_empty())`

/-- `date_fn` (temporal.rs). -/
def dateFn (now : Int) (args : List (TV F)) : Res (TV F) :=
  if args = [] then .ok (.date (todayMidnight now)) else datePure C dfc args

/-- `localtime_fn` (temporal.rs). -/
def localtimeFn (now : Int) (args : List (TV F)) : Res (TV F) :=
  if args = [] then .ok (.time (timeOfDay now)) else localtimePure C args

/-- `localdatetime_fn` (temporal.rs). -/
def localdatetimeFn (now : Int) (args : List (TV F)) : Res (TV F) :=
  if args = [] then .ok (.datetime now) else localdatetimePure C dfc args

/-- `duration_fn` (temporal.rs). -/
def durationFn (cds : CDS) (cdsF : CDSF F) (args : List (TV F)) : Res (TV F) :=
  durationPure N C cds cdsF args

/-- `date.transaction` / `localtime.transaction` / `localdatetime.transaction`
 (temporal.rs), reading the runtime's `transaction_timestamp`. -/
def dateTransactionFn (txn : Int) : Res (TV F) := .ok (.date (todayMidnight txn))
def localtimeTransactionFn (txn : Int) : Res (TV F) := .ok (.time (timeOfDay txn))
def localdatetimeTransactionFn (txn : Int) : Res (TV F) := .ok (.datetime txn)

theorem clock_fns_shape (now : Int) :
    dateFn C dfc now ([] : List (TV F)) = .ok (.date (todayMidnight now)) ∧
    todayMidnight now % 86400 = 0 ∧ todayMidnight now ≤ now ∧ now < todayMidnight now + 86400 ∧
    0 ≤ timeOfDay now ∧ timeOfDay now < 86400 ∧ todayMidnight now + timeOfDay now = now := by
  refine ⟨by simp [dateFn], ?_⟩
  simp only [todayMidnight, timeOfDay, midnight]
  refine ⟨by simp, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- With arguments the clock is not read: the `*_fn` is the pure constructor. -/
theorem fns_with_args (now : Int) (args : List (TV F)) (h : args ≠ []) :
    dateFn C dfc now args = datePure C dfc args ∧ localtimeFn C now args = localtimePure C args ∧
    localdatetimeFn C dfc now args = localdatetimePure C dfc args := by
  simp [dateFn, localtimeFn, localdatetimeFn, h]

/-- The transaction functions are consistent within a query: they read one timestamp, and
`localdatetime.transaction() = date.transaction() + localtime.transaction()`. -/
theorem transaction_consistent (txn : Int) :
    (dateTransactionFn txn : Res (TV F)) = .ok (.date (todayMidnight txn)) ∧
    (localtimeTransactionFn txn : Res (TV F)) = .ok (.time (timeOfDay txn)) ∧
    todayMidnight txn + timeOfDay txn = txn := by
  refine ⟨rfl, rfl, ?_⟩; simp only [todayMidnight, timeOfDay, midnight]; omega

/-! ### `register` (temporal.rs) -/

/-- What `register` adds: `cypher_fn!` names with (arity range, non-deterministic flag),
then `set_pure_fn` and `set_struct_fn` (with the slot list) on four of them. -/
def registered : List (String × Nat × Nat × Bool) :=
  [("timestamp", 0, 0, true), ("date", 0, 1, true), ("localtime", 0, 1, true),
   ("localdatetime", 0, 1, true), ("duration", 1, 1, false), ("date.transaction", 0, 0, true),
   ("localtime.transaction", 0, 0, true), ("localdatetime.transaction", 0, 0, true)]
def pureFns : List String := ["date", "localtime", "localdatetime", "duration"]
def structSlots : List (String × List String) :=
  [("date", ["year", "month", "day", "week", "dayOfWeek", "quarter", "dayOfQuarter"]),
   ("localtime", ["hour", "minute", "second"]),
   ("localdatetime", ["year", "month", "day", "week", "dayOfWeek", "quarter", "dayOfQuarter",
     "hour", "minute", "second"]),
   ("duration", durKeys)]

/-- Names are distinct, every pure/struct target was registered first, and each struct
form's slot count is the arity its `*_struct_pure` asserts (7, 3, 10, 7). -/
theorem register_wf :
    (registered.map (·.1)).Nodup ∧ (∀ n ∈ pureFns, n ∈ registered.map (·.1)) ∧
    (∀ p ∈ structSlots, p.1 ∈ pureFns) ∧
    structSlots.map (fun p => p.2.length) = [7, 3, 10, 7] := by decide

/-- #3607: all four struct forms are masked (`set_struct_fn(.., true)`), so each takes its
slot count plus the presence mask: the arities `*_struct_pure` asserts (8, 4, 11, 8). -/
def structMasked : List (String × Bool) :=
  [("date", true), ("localtime", true), ("localdatetime", true), ("duration", true)]

theorem register_masked :
    structMasked.map (·.1) = structSlots.map (·.1) ∧ structMasked.all (·.2) ∧
    structSlots.map (fun p => p.2.length + 1) = [8, 4, 11, 8] := by decide

/-- Only `duration` is deterministic (constant-foldable without arguments). -/
theorem register_nondet : registered.filter (fun r => !r.2.2.2) = [("duration", 1, 1, false)] := by
  decide

end FalkorTemporal.Fns
