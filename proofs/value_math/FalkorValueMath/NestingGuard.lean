import FalkorValueMath.Nesting
/-!
# The list-length guard in `decode_value` (#4120)

`decode_value` (value.rs) reads a list's length off the wire and, before decoding any
element, refuses one the input cannot back (`Err`, `DErr.other`):

* `check_count_fits(r, "array", len, 8)` (serialization.rs): when the reader knows how many
  bytes are left (`Reader::remaining`, `Some` for `BufferedReader::from_slice` and
  `StreamReader`, the `GRAPH.RESTORE` readers; `None` for an RDB or the `GRAPH.COPY` pipe),
  `len * 8 > left` is refused (every element is at least its 8-byte type id).
* the reservation, `ThinVec::with_capacity(decode_capacity(len))`, is at most 1024 slots on
  every reader, so it refuses nothing.

The same file models `capacity_to_reserve` and `vec_for_entries` (serialization.rs), which
the other restore decoders size their vectors with: they refuse exactly what
`check_count_fits` refuses (`vecForEntries_none_iff`, `vecForEntries_admits`) and never reserve
more memory than the payload has bytes left (`vecForEntries_bounded`).

The vector arm's new `dim > (bytes.len() - 4) / 4` check is `readVec`'s `body.length < 4 * dim`
already (the same condition), so only the list arm changes.

| Lean | Rust |
| --- | --- |
| `decodeValueG (arrGuard rm sz)` | `decode_value(r, depth)` value.rs |
| `Rem`, `Rem.left` | `Reader::remaining` over the tokens left |
| `countFits` | `check_count_fits` (serialization.rs) |
| `decodeCapacity` | `decode_capacity` (serialization.rs) |
| `arrGuard` | `check_count_fits(r, "array", len, 8)` |
| `capacityToReserve`, `vecForEntries` | `capacity_to_reserve`, `vec_for_entries` (serialization.rs) |

`decodeValue` (Nesting.lean) is the same decoder with every length admitted. The guard only
refuses a length whose elements the input cannot hold (`arrGuard_sound`: each token takes at
least 8 bytes), so:

* `decodeValueG_refuses_past_cap`, `decodeValueG_reach` — the cap (#4471: an array at depth
  `≥ MAX`, before its length and the guard) and the recursion bound (`≤ MAX`), for any guard and
  any input;
* `decodeValueG_agrees` — below the cap, the `Ok` results are the uncapped decoder's results
  `within` the cap (as `decodeValue_agrees`);
* `decodeValueG_encode`, `decodeValueG_encode_deep` — an encoded value round-trips iff `within`,
  else the nesting error;
* `decode_value_guarded` — the same for the real guard `arrGuard`.
-/

namespace ValueMath
open FalkorCore

variable {F : Type}
variable (co : CodecOps F)

/-- `decode_value(r, depth)` (value.rs) with the list arm's guard `g len rest` (true =
admitted), checked after the length is read and before any element; the depth check
(`depth >= MAX_VALUE_NESTING`, #4471) opens the arm, before the length. -/
def decodeValueG (g : Nat → List (Tok F) → Bool) : Nat → Nat → List (Tok F) → Except DErr (V F × List (Tok F))
  | 0, _, _ => .error .other
  | fuel + 1, depth, toks =>
    match toks with
    | .u tag :: rest =>
      if tag = T_NULL then .ok (.null, rest)
      else if tag = T_BOOL then match rest with
        | .s i :: r => .ok (.bool (i ≠ 0), r) | _ => .error .other
      else if tag = T_INT64 then match rest with
        | .s i :: r => .ok (.int i, r) | _ => .error .other
      else if tag = T_DOUBLE then match rest with
        | .d f :: r => .ok (.float f, r) | _ => .error .other
      else if tag = T_STRING ∨ tag = T_INTERN + T_STRING then match rest with
        | .buf b :: r =>
          if b.getLast? = some 0 then .ok (.str (co.fromUtf8Lossy b.dropLast), r) else .error .other
        | _ => .error .other
      else if tag = T_ARRAY then
        if depth ≥ MAX_VALUE_NESTING then .error .nesting else
        match rest with
        | .u len :: r =>
          if g len r then (decodeN fuel (depth + 1) len r).map (fun (l, r') => (.list l, r'))
          else .error .other
        | _ => .error .other
      else if tag = T_POINT then match rest with
        | .d a :: .d b :: r => .ok (.point (co.narrow a) (co.narrow b), r) | _ => .error .other
      else if tag = T_VECTOR_F32 then match rest with
        | .buf b :: r => match readVec co b with
          | some v => .ok (.vec v, r)
          | none => .error .other
        | _ => .error .other
      else if tag = T_DATETIME then match rest with
        | .s i :: r => .ok (.datetime i, r) | _ => .error .other
      else if tag = T_DATE then match rest with
        | .s i :: r => .ok (.date i, r) | _ => .error .other
      else if tag = T_TIME then match rest with
        | .s i :: r => .ok (.time i, r) | _ => .error .other
      else if tag = T_DURATION then match rest with
        | .s i :: r => .ok (.duration i, r) | _ => .error .other
      else .error .other
    | _ => .error .other
where
  /-- `for _ in 0..len { items.push(decode_value(r, depth + 1)?) }`. -/
  decodeN : Nat → Nat → Nat → List (Tok F) → Except DErr (List (V F) × List (Tok F))
  | _, _, 0, r => .ok ([], r)
  | fuel, depth, n + 1, r => match decodeValueG g fuel depth r with
    | .ok (x, r') => (decodeN fuel depth n r').map (fun (xs, r'') => (x :: xs, r''))
    | .error e => .error e

/-! ## The real guard -/

/-- `Reader::remaining`: `unknown` is the trait default (`None`: an RDB, the `GRAPH.COPY`
pipe); `bytes w` is a reader over the whole payload (`BufferedReader::from_slice`,
`StreamReader`), where token `t` takes `w t` bytes. -/
inductive Rem (F : Type) where
  | unknown
  | bytes (w : Tok F → Nat)

def Rem.left : Rem F → List (Tok F) → Option Nat
  | .unknown, _ => none
  | .bytes w, r => some (r.map w).sum

/-- Every token takes at least 8 bytes: an 8-byte word (after a tag byte in the tagged
layout), and a buffer's bytes after its length (redis_layer `vecWrite`, `Stream.sRecord`). -/
def Rem.WF : Rem F → Prop
  | .unknown => True
  | .bytes w => ∀ t, 8 ≤ w t

-- RUST graph/src/graph/graphblas/serialization.rs `check_count_fits` [PROVEN] NestingGuard.countFits (usize::try_from total on 64-bit, an overflowing checked_mul is above any left: count * min_bytes ≤ left over Nat; None admits): arrGuard_sound, arrGuard_refuses, vecForEntries_none_iff
/-- `check_count_fits(r, what, count, min_bytes)` (serialization.rs) succeeds. On a reader that
knows the bytes left, `usize::try_from(count)` then `checked_mul(min_bytes)` then `<= left`: on
the 64-bit targets `try_from` is total, and an overflowing product is above any `left` (a
`usize`), so it is `count * min_bytes ≤ left` over `Nat`. A reader that cannot say admits all. -/
def countFits (left : Option Nat) (count minBytes : Nat) : Bool :=
  match left with
  | some k => decide (count * minBytes ≤ k)
  | none => true

/-- `MAX_DECODE_PREALLOC` (serialization.rs). -/
def MAX_DECODE_PREALLOC : Nat := 1024

-- RUST graph/src/graph/graphblas/serialization.rs `decode_capacity` [PROVEN] NestingGuard.decodeCapacity (min(count, MAX_DECODE_PREALLOC = 1024)): decodeCapacity_le, vecForEntries_bounded
/-- `decode_capacity(count)`: `min(count, 1024)` (`usize::try_from` is total on 64-bit). -/
def decodeCapacity (count : Nat) : Nat := min count MAX_DECODE_PREALLOC

/-- The list arm's guard: `check_count_fits(r, "array", len, 8)` (every element is at least
its 8-byte type id). The `ThinVec::with_capacity(decode_capacity(len))` that follows reserves
at most `MAX_DECODE_PREALLOC` slots and cannot fail (`decodeCapacity_le`), so it refuses
nothing. -/
def arrGuard (rm : Rem F) (len : Nat) (r : List (Tok F)) : Bool :=
  countFits (rm.left r) len 8

theorem decodeCapacity_le (count : Nat) : decodeCapacity count ≤ MAX_DECODE_PREALLOC :=
  Nat.min_le_right _ _

/-- A guard that admits every length the tokens left can back, on inputs of at most `N`
tokens. -/
def SoundUpTo (g : Nat → List (Tok F) → Bool) (N : Nat) : Prop :=
  ∀ n r, n ≤ r.length → r.length ≤ N → g n r = true

theorem sum_map_ge (w : Tok F → Nat) (hw : ∀ t, 8 ≤ w t) (r : List (Tok F)) :
    8 * r.length ≤ (r.map w).sum := by
  induction r with
  | nil => simp
  | cons t r ih => have := hw t; simp only [List.map_cons, List.sum_cons, List.length_cons]; omega

/-- **The guard admits what the input holds**: a length the tokens left can back passes
`check_count_fits` at 8 bytes a token, on any input whatever its size. -/
theorem arrGuard_sound (rm : Rem F) (hrm : rm.WF) (N : Nat) : SoundUpTo (arrGuard rm) N := by
  intro n r hn _
  cases rm with
  | unknown => simp [arrGuard, Rem.left, countFits]
  | bytes w =>
    have h8 := sum_map_ge w hrm r
    simp only [arrGuard, Rem.left, countFits, decide_eq_true_eq]
    omega

/-- **What the guard refuses**: on a reader that knows what is left, a length whose 8 bytes an
element the bytes left cannot hold (the `GRAPH.RESTORE` test `array count 3 exceeds the 16
bytes left`). -/
theorem arrGuard_refuses (w : Tok F → Nat) (len : Nat) (r : List (Tok F))
    (h : len * 8 > (r.map w).sum) : arrGuard (.bytes w) len r = false := by
  simp only [arrGuard, Rem.left, countFits, decide_eq_false_iff_not]
  omega

/-- The concrete refusal of value.rs's test: a list of 3 with 16 bytes left. -/
theorem arrGuard_refuses_3_of_16 :
    countFits (some 16) 3 8 = false := by decide

/-! ## `capacity_to_reserve` and `vec_for_entries` (serialization.rs)

The other decoders of the restore path (`Header`, `Schema`, `decode_schema_entry`,
`decode_payload_directory`, `AttributeStore::decode_with_count`) size their vectors with
`vec_for_entries(r, what, count, min_bytes)`: `capacity_to_reserve` (no reader length: the
`decode_capacity` cap; else `check_count_fits` and then exactly `count`), then, on a reader
that knows the bytes left, at most `left / size_of::<T>()` slots, then `try_reserve`, which
fails only past `isize::MAX` bytes. `none` is the `Err`. -/

def ISIZE_MAX : Nat := 2 ^ 63 - 1

-- RUST graph/src/graph/graphblas/serialization.rs `capacity_to_reserve` [PROVEN] NestingGuard.capacityToReserve (None: decode_capacity; Some: check_count_fits then exactly count): vecForEntries_none_iff, vecForEntries_admits, vecForEntries_examples
/-- `capacity_to_reserve(r, what, count, min_bytes)`. -/
def capacityToReserve (left : Option Nat) (count minBytes : Nat) : Option Nat :=
  match left with
  | none => some (decodeCapacity count)
  | some _ => if countFits left count minBytes then some count else none

-- RUST graph/src/graph/graphblas/serialization.rs `vec_for_entries` [PROVEN] NestingGuard.vecForEntries (capacity_to_reserve, held to left / size_of::<T>() on a reader that knows the bytes left, try_reserve Err past isize::MAX bytes): vecForEntries_none_iff (refuses exactly what check_count_fits refuses), vecForEntries_admits, vecForEntries_bounded (never more memory than the bytes left; the cap on a reader that cannot say), vecForEntries_examples
/-- `vec_for_entries::<T>(r, what, count, min_bytes)`, `sz = size_of::<T>()`: the capacity it
reserves. -/
def vecForEntries (left : Option Nat) (count minBytes sz : Nat) : Option Nat :=
  (capacityToReserve left count minBytes).bind fun n =>
    let n := match left with
      | some k => min n (k / max sz 1)
      | none => n
    if n * sz ≤ ISIZE_MAX then some n else none

/-- **Refuses exactly what `check_count_fits` refuses**: `vec_for_entries` fails iff the reader
knows the bytes left and `count` entries of `min_bytes` do not fit them, for any reader whose
bytes left fit memory (`left ≤ isize::MAX`) and any element of at most `isize::MAX / 1024`
bytes. -/
theorem vecForEntries_none_iff (left : Option Nat) (count minBytes sz : Nat)
    (hleft : ∀ k, left = some k → k ≤ ISIZE_MAX) (hsz : sz * MAX_DECODE_PREALLOC ≤ ISIZE_MAX) :
    vecForEntries left count minBytes sz = none ↔ countFits left count minBytes = false := by
  cases left with
  | none =>
    have hc := decodeCapacity_le count
    have : decodeCapacity count * sz ≤ ISIZE_MAX :=
      Nat.le_trans (by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left sz hc) hsz
    simp [vecForEntries, capacityToReserve, countFits, this]
  | some k =>
    have hk := hleft k rfl
    have hm : min count (k / max sz 1) * sz ≤ ISIZE_MAX := by
      have h1 : min count (k / max sz 1) * sz ≤ (k / max sz 1) * sz :=
        Nat.mul_le_mul_right _ (Nat.min_le_right _ _)
      have h2 : (k / max sz 1) * sz ≤ k := by
        rcases Nat.eq_zero_or_pos sz with h0 | hp
        · subst h0; simp
        · have : max sz 1 = sz := by omega
          rw [this]; exact Nat.div_mul_le_self k sz
      omega
    by_cases hf : countFits (some k) count minBytes = true
    · simp [vecForEntries, capacityToReserve, hf, hm]
    · simp only [Bool.not_eq_true] at hf
      simp [vecForEntries, capacityToReserve, hf]

/-- **Admits every count the input holds**: on a reader that knows what is left, `count`
entries of at least `min_bytes` bytes each inside those bytes pass, and are reserved in full
unless that would take more memory than the payload has bytes. -/
theorem vecForEntries_admits (k count minBytes sz : Nat) (hk : k ≤ ISIZE_MAX)
    (hfit : count * minBytes ≤ k) :
    vecForEntries (some k) count minBytes sz = some (min count (k / max sz 1)) := by
  have hm : min count (k / max sz 1) * sz ≤ ISIZE_MAX := by
    have h1 : min count (k / max sz 1) * sz ≤ (k / max sz 1) * sz :=
      Nat.mul_le_mul_right _ (Nat.min_le_right _ _)
    have h2 : (k / max sz 1) * sz ≤ k := by
      rcases Nat.eq_zero_or_pos sz with h0 | hp
      · subst h0; simp
      · have : max sz 1 = sz := by omega
        rw [this]; exact Nat.div_mul_le_self k sz
    omega
  simp [vecForEntries, capacityToReserve, countFits, hfit, hm]

/-- **Never reserves more memory than the payload has bytes left**, and never more than the cap
on a reader that cannot say. -/
theorem vecForEntries_bounded (left : Option Nat) (count minBytes sz n : Nat)
    (h : vecForEntries left count minBytes sz = some n) :
    (∀ k, left = some k → n * sz ≤ k) ∧ (left = none → n ≤ MAX_DECODE_PREALLOC) := by
  cases left with
  | none =>
    simp only [vecForEntries, capacityToReserve, Option.bind_some] at h
    split at h
    · cases h; exact ⟨fun _ h => (by cases h), fun _ => decodeCapacity_le count⟩
    · cases h
  | some k =>
    refine ⟨fun k' hk' => ?_, fun h' => (by cases h')⟩
    cases hk'
    simp only [vecForEntries, capacityToReserve] at h
    split at h
    · simp only [Option.bind_some] at h
      split at h
      · cases h
        have h1 : min count (k / max sz 1) * sz ≤ (k / max sz 1) * sz :=
          Nat.mul_le_mul_right _ (Nat.min_le_right _ _)
        have h2 : (k / max sz 1) * sz ≤ k := by
          rcases Nat.eq_zero_or_pos sz with h0 | hp
          · subst h0; simp
          · have : max sz 1 = sz := by omega
            rw [this]; exact Nat.div_mul_le_self k sz
        omega
      · cases h
    · simp at h

/-- The concrete cases of serialization.rs's test: 10 words in 80 bytes are reserved in full,
1000 64-byte slots in 8000 bytes are held to 125, 3 words in 16 bytes are refused, and a reader
that cannot say reserves the cap for `u64::MAX`. -/
theorem vecForEntries_examples :
    vecForEntries (some 80) 10 8 8 = some 10 ∧
    vecForEntries (some 8000) 1000 8 64 = some 125 ∧
    vecForEntries (some 16) 3 8 8 = none ∧
    capacityToReserve none (2 ^ 64 - 1) 8 = some MAX_DECODE_PREALLOC := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> decide

/-! ## The cap and the recursion bound, for any guard -/

theorem decodeValueG_refuses_past_cap (g : Nat → List (Tok F) → Bool) (fuel d : Nat) (toks : List (Tok F))
    (h : d ≥ MAX_VALUE_NESTING) : decodeValueG co g (fuel + 1) d (.u T_ARRAY :: toks) = .error .nesting := by
  unfold decodeValueG; simp [h, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]

/-- The deepest `decode_value` call a decode makes (ghost, mirrors `decodeValueG`). -/
def reachG (g : Nat → List (Tok F) → Bool) : Nat → Nat → List (Tok F) → Nat
  | 0, depth, _ => depth
  | fuel + 1, depth, toks =>
    match toks with
    | .u tag :: .u len :: r =>
      if tag = T_ARRAY ∧ depth < MAX_VALUE_NESTING then (if g len r then max depth (reachN fuel (depth + 1) len r) else depth)
      else depth
    | _ => depth
where
  reachN : Nat → Nat → Nat → List (Tok F) → Nat
  | _, depth, 0, _ => depth
  | fuel, depth, n + 1, r => max (reachG g fuel depth r) (match decodeValueG co g fuel depth r with
    | .ok (_, r') => reachN fuel depth n r'
    | .error _ => depth)

/-- **Bounded recursion**: from the top-level call, no call is made at a depth above
`MAX`, whatever the guard and the input. -/
theorem decodeValueG_reach (g : Nat → List (Tok F) → Bool) : ∀ (fuel d : Nat) (toks : List (Tok F)),
    d ≤ MAX_VALUE_NESTING → reachG co g fuel d toks ≤ MAX_VALUE_NESTING := by
  intro fuel
  induction fuel with
  | zero => intro d toks h; simp [reachG]; omega
  | succ f ih =>
    intro d toks h
    have hN : ∀ n d r, d ≤ MAX_VALUE_NESTING → reachG.reachN co g f d n r ≤ MAX_VALUE_NESTING := by
      intro n
      induction n with
      | zero => intro d r h; simp [reachG.reachN]; omega
      | succ n ihn =>
        intro d r h
        simp only [reachG.reachN]
        refine Nat.max_le.2 ⟨ih d r h, ?_⟩
        split
        · exact ihn _ _ h
        · exact h
    unfold reachG
    repeat' split
    all_goals first
      | exact h
      | (rename_i hc _; exact Nat.max_le.2 ⟨h, hN _ _ _ (by omega)⟩)

/-! ## Agreement with the unguarded decoder -/

/-- `n` elements consume at least `n` tokens, given that one value consumes at least one. -/
theorem decodeN_consumes (f : Nat)
    (hA : ∀ d toks x r', decodeValue co f d toks = .ok (x, r') → r'.length < toks.length) :
    ∀ d n r l r', decodeValue.decodeN co f d n r = .ok (l, r') → n + r'.length ≤ r.length := by
  intro d n
  induction n with
  | zero => intro r l r' h; simp [decodeValue.decodeN] at h; obtain ⟨-, rfl⟩ := h; simp
  | succ n ihn =>
    intro r l r' h
    simp only [decodeValue.decodeN] at h
    split at h
    · rename_i x r1 hx
      have h1 := hA _ _ _ _ hx
      cases hq : decodeValue.decodeN co f d n r1 with
      | error e => rw [hq] at h; cases h
      | ok q =>
        obtain ⟨l2, r2⟩ := q
        rw [hq] at h
        simp [Except.map] at h
        obtain ⟨-, rfl⟩ := h
        have := ihn _ _ _ hq
        omega
    · cases h

/-- A successful decode consumes at least one token. -/
theorem decodeValue_consumes : ∀ fuel d toks x r',
    decodeValue co fuel d toks = .ok (x, r') → r'.length < toks.length := by
  intro fuel
  induction fuel with
  | zero => intro d toks x r' h; unfold decodeValue at h; cases h
  | succ f ih =>
    intro d toks x r' h
    have hN := decodeN_consumes co f ih
    unfold decodeValue at h
    rcases toks with _ | ⟨t, rest⟩
    · cases h
    cases t with
    | s _ => cases h
    | d _ => cases h
    | buf _ => cases h
    | u tag =>
      simp only at h
      by_cases t0 : tag = T_NULL
      · rw [ite_eq_left t0] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t0] at h
      by_cases t1 : tag = T_BOOL
      · rw [ite_eq_left t1] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t1] at h
      by_cases t2 : tag = T_INT64
      · rw [ite_eq_left t2] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t2] at h
      by_cases t3 : tag = T_DOUBLE
      · rw [ite_eq_left t3] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t3] at h
      by_cases t4 : tag = T_STRING ∨ tag = T_INTERN + T_STRING
      · rw [ite_eq_left t4] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t4] at h
      by_cases t5 : tag = T_ARRAY
      · rw [ite_eq_left t5] at h
        by_cases hd : d ≥ MAX_VALUE_NESTING
        · rw [ite_eq_left hd] at h; cases h
        rw [ite_eq_right hd] at h
        split at h
        · rename_i len r
          cases hq : decodeValue.decodeN co f (d + 1) len r with
          | error e => rw [hq] at h; cases h
          | ok q =>
            obtain ⟨l, r2⟩ := q
            rw [hq] at h
            simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at h
            obtain ⟨-, rfl⟩ := h
            have := hN _ _ _ _ _ hq
            simp; omega
        · cases h
      rw [ite_eq_right t5] at h
      by_cases t6 : tag = T_POINT
      · rw [ite_eq_left t6] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t6] at h
      by_cases t7 : tag = T_VECTOR_F32
      · rw [ite_eq_left t7] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t7] at h
      by_cases t8 : tag = T_DATETIME
      · rw [ite_eq_left t8] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t8] at h
      by_cases t9 : tag = T_DATE
      · rw [ite_eq_left t9] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t9] at h
      by_cases t10 : tag = T_TIME
      · rw [ite_eq_left t10] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t10] at h
      by_cases t11 : tag = T_DURATION
      · rw [ite_eq_left t11] at h
        repeat' split at h
        all_goals first | (cases h; done) | (cases h; simp; done) | (cases h; simp; omega)
      rw [ite_eq_right t11] at h
      cases h

/-- What the guard changes: either nothing, or an `Err` (`other`) where the unguarded decoder
fails too, on any input the guard is sound for. -/
def GRel {α : Type} (a b : Except DErr α) : Prop :=
  a = b ∨ (a = .error .other ∧ ∀ p, b ≠ .ok p)

theorem decodeValueG_rel (g : Nat → List (Tok F) → Bool) (N : Nat) (hg : SoundUpTo g N) :
    ∀ fuel d toks, toks.length ≤ N →
      GRel (decodeValueG co g fuel d toks) (decodeValue co fuel d toks) := by
  intro fuel
  induction fuel with
  | zero => intro d toks _; left; simp [decodeValueG, decodeValue]
  | succ f ih =>
    have hN : ∀ n d r, r.length ≤ N →
        GRel (decodeValueG.decodeN co g f d n r) (decodeValue.decodeN co f d n r) := by
      intro n
      induction n with
      | zero => intro d r _; left; simp [decodeValueG.decodeN, decodeValue.decodeN]
      | succ n ihn =>
        intro d r hr
        simp only [decodeValueG.decodeN, decodeValue.decodeN]
        rcases ih d r hr with heq | ⟨hG, hO⟩
        · rw [heq]
          cases hv : decodeValue co f d r with
          | error e => left; rfl
          | ok q =>
            obtain ⟨x, r1⟩ := q
            have h1 := decodeValue_consumes co f d r x r1 hv
            rcases ihn d r1 (by omega) with heq2 | ⟨hG2, hO2⟩
            · left; simp only []; rw [heq2]
            · right
              simp only [hG2, Except.map, true_and]
              intro p hp
              cases hq : decodeValue.decodeN co f d n r1 with
              | error e => rw [hq] at hp; cases hp
              | ok q => exact hO2 q hq
        · rw [hG]
          right
          refine ⟨rfl, fun p hp => ?_⟩
          cases hv : decodeValue co f d r with
          | error e => rw [hv] at hp; cases hp
          | ok q => exact hO q hv
    intro d toks htoks
    rcases toks with _ | ⟨t, rest⟩
    · left; simp [decodeValueG, decodeValue]
    cases t with
    | s _ => left; simp [decodeValueG, decodeValue]
    | d _ => left; simp [decodeValueG, decodeValue]
    | buf _ => left; simp [decodeValueG, decodeValue]
    | u tag =>
      by_cases ta : tag = T_ARRAY
      · subst ta
        by_cases hd : d ≥ MAX_VALUE_NESTING
        · left
          rw [decodeValueG_refuses_past_cap co g _ _ _ hd, decodeValue_refuses_past_cap co _ _ _ hd]
        rcases rest with _ | ⟨t2, r⟩
        · left
          simp [decodeValueG, decodeValue, hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]
        cases t2 with
        | u len =>
          have hr : r.length ≤ N := by simp at htoks; omega
          have eG : decodeValueG co g (f + 1) d (.u T_ARRAY :: .u len :: r) =
              if g len r then (decodeValueG.decodeN co g f (d + 1) len r).map (fun (l, r') => (.list l, r'))
              else .error .other := by
            simp [decodeValueG, hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]
          have eO : decodeValue co (f + 1) d (.u T_ARRAY :: .u len :: r) =
              (decodeValue.decodeN co f (d + 1) len r).map (fun (l, r') => (.list l, r')) := by
            simp [decodeValue, hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]
          rw [eG, eO]
          by_cases hgl : g len r = true
          · rw [ite_eq_left hgl]
            rcases hN len (d + 1) r hr with heq | ⟨hG, hO⟩
            · left; rw [heq]
            · right
              simp only [hG, Except.map, true_and]
              intro p hp
              cases hq : decodeValue.decodeN co f (d + 1) len r with
              | error e => rw [hq] at hp; cases hp
              | ok q => exact hO q hq
          · simp only [hgl]
            right
            refine ⟨rfl, fun p hp => ?_⟩
            cases hq : decodeValue.decodeN co f (d + 1) len r with
            | error e => rw [hq] at hp; cases hp
            | ok q =>
              obtain ⟨l, r'⟩ := q
              have := decodeN_consumes co f (decodeValue_consumes co f) _ _ _ _ _ hq
              exact hgl (hg len r (by omega) hr)
        | _ => left; simp [decodeValueG, decodeValue, hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]
      · left
        unfold decodeValueG decodeValue
        simp only [ta, ite_false]
        rfl

/-! ## The headline properties, for the guarded decoder -/

/-- **Decodes exactly as before below the cap**: with a sound guard, `decode_value(r, d)`
succeeds with `(v, rest)` iff the uncapped decoder does and `v` is `within` the cap. -/
theorem decodeValueG_agrees (g : Nat → List (Tok F) → Bool) (N : Nat) (hg : SoundUpTo g N)
    (fuel d : Nat) (toks : List (Tok F)) (htoks : toks.length ≤ N) :
    (decodeValueG co g fuel d toks).toOption = capped d (decodeUncapped co fuel toks) := by
  rw [← decodeValue_agrees]
  rcases decodeValueG_rel co g N hg fuel d toks htoks with h | ⟨h1, h2⟩
  · rw [h]
  · rw [h1]
    cases hv : decodeValue co fuel d toks with
    | error e => rfl
    | ok p => exact absurd hv (h2 p)

/-- **Round-trip below the cap**: a storable value `within` the cap decodes to itself. -/
theorem decodeValueG_encode (g : Nat → List (Tok F) → Bool) (N : Nat) (hg : SoundUpTo g N)
    (fuel d : Nat) (v : V F) (rest : List (Tok F)) (hs : sizeOf v < fuel)
    (hst : Storable v) (hw : within d v = true) (hN : (encode co v ++ rest).length ≤ N) :
    decodeValueG co g fuel d (encode co v ++ rest) = .ok (v, rest) := by
  have h := decodeValue_encode co fuel d v rest hs hst hw
  rcases decodeValueG_rel co g N hg fuel d _ hN with h1 | ⟨-, h2⟩
  · rw [h1, h]
  · exact absurd h (h2 _)

theorem encode_length_pos (v : V F) : 1 ≤ (encode co v).length := by
  cases v <;> simp [encode]

theorem encodeList_length_ge (l : List (V F)) : l.length ≤ (encodeList co l).length := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    have := encode_length_pos co x
    simp only [encodeList, List.length_append, List.length_cons]; omega

/-- **Refused past the cap**: a storable value that is not `within` the cap is the nesting
error, not the guard's: every list length in an encoded value is backed by its elements. -/
theorem decodeValueG_encode_deep (g : Nat → List (Tok F) → Bool) (N : Nat) (hg : SoundUpTo g N) :
    ∀ (fuel d : Nat) (v : V F) (rest : List (Tok F)), sizeOf v < fuel → Storable v →
      within d v = false → (encode co v ++ rest).length ≤ N →
      decodeValueG co g fuel d (encode co v ++ rest) = .error .nesting := by
  intro fuel
  induction fuel with
  | zero => intro d v rest h; omega
  | succ f ih =>
    intro d v rest hs hst hw hlen
    have hN : ∀ (d' : Nat) (l : List (V F)) (r : List (Tok F)), sizeOf l < f → StorableList l →
        withinL d' l = false → (encodeList co l ++ r).length ≤ N →
        decodeValueG.decodeN co g f d' l.length (encodeList co l ++ r) = .error .nesting := by
      intro d' l
      induction l with
      | nil => intro r _ _ h; simp [withinL] at h
      | cons x xs ihl =>
        intro r hsz hsl hwl hl
        simp only [StorableList] at hsl
        simp only [encodeList, List.length_cons, List.append_assoc, decodeValueG.decodeN]
        simp only [encodeList, List.append_assoc] at hl
        have hl' : (encodeList co xs ++ r).length ≤ N := by
          simp only [List.length_append] at hl ⊢; omega
        by_cases hx : within d' x = true
        · rw [decodeValueG_encode co g N hg f d' x _ (by simp at hsz; omega) hsl.1 hx hl]
          have hxs : withinL d' xs = false := by simpa [withinL, hx] using hwl
          simp [ihl r (by simp at hsz; omega) hsl.2 hxs hl', Except.map]
        · rw [ih d' x _ (by simp at hsz; omega) hsl.1 (by simpa using hx) hl]
    cases v with
    | list l =>
      simp only [Storable] at hst
      simp only [encode, List.cons_append, List.nil_append] at hlen ⊢
      by_cases hd : d ≥ MAX_VALUE_NESTING
      · exact decodeValueG_refuses_past_cap co g _ _ _ hd
      have hd' : d < MAX_VALUE_NESTING := by omega
      have hwl : withinL (d + 1) l = false := by simpa [within, hd'] using hw
      have hl : (encodeList co l ++ rest).length ≤ N := by simp only [List.length_cons] at hlen; omega
      have hgl : g l.length (encodeList co l ++ rest) = true :=
        hg _ _ (by have := encodeList_length_ge co l; simp only [List.length_append]; omega) hl
      unfold decodeValueG
      simp [hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY, hgl,
        hN (d + 1) l rest (by simp at hs; omega) hst hwl hl, Except.map]
    | _ => simp [within] at hw

/-! ## The real guard -/

/-- `decode_value` over any reader (`rm`), on any input: below the cap it decodes exactly
what the unguarded decoder does, and an encoded value round-trips iff `within` the cap, else
the nesting error. -/
theorem decode_value_guarded (rm : Rem F) (hrm : rm.WF) (fuel d : Nat) (v : V F)
    (rest : List (Tok F)) (hs : sizeOf v < fuel) (hst : Storable v) :
    decodeValueG co (arrGuard rm) fuel d (encode co v ++ rest) =
      if within d v then .ok (v, rest) else .error .nesting := by
  have hg := arrGuard_sound rm hrm (encode co v ++ rest).length
  cases hw : within d v
  · exact decodeValueG_encode_deep co _ _ hg fuel d v rest hs hst hw (Nat.le_refl _)
  · exact decodeValueG_encode co _ _ hg fuel d v rest hs hst hw (Nat.le_refl _)

/-- Below the cap, `decode_value` over any reader accepts exactly what the uncapped decoder
accepts `within` the cap, on any input. -/
theorem decode_value_guarded_agrees (rm : Rem F) (hrm : rm.WF) (fuel d : Nat)
    (toks : List (Tok F)) :
    (decodeValueG co (arrGuard rm) fuel d toks).toOption = capped d (decodeUncapped co fuel toks) :=
  decodeValueG_agrees co _ _ (arrGuard_sound rm hrm toks.length) fuel d toks (Nat.le_refl _)

end ValueMath
