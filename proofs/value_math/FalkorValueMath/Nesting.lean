import FalkorValueMath.Misc
import FalkorCore.Nesting
/-!
# Bounded value nesting

| Lean | Rust |
| --- | --- |
| `MAX_VALUE_NESTING`, `valueNestingError` | value.rs, `value_nesting_error`  |
| `DErr`, `decodeValue`, `decodeValue.decodeN` | `decode_value(r, depth)` value.rs (the `for _ in 0..len` loop = `decodeN`) |
| `decode` | `Decode<19>::decode` value.rs (= `decode_value(r, 0)`) |
| `isValidProperty`, `validateListProperty`, `validateProperty` | pending.rs (copied from proofs/pending_commit `PA`, here over `V F` so the codec theorems apply) |

`depth` is the doc-comment's measure (`[]` and `{}` are 1, `[[]]` is 2, a scalar 0).
`within d v` says that no array decoded while decoding `v` at depth `d` sits at
`depth ≥ MAX_VALUE_NESTING` (#4471: the check is in the `T_ARRAY` arm, so an array
inside `MAX` others is refused, empty or not; a scalar is never refused).

* `decodeValue_refuses_past_cap` — an array at depth `≥ MAX` is the nesting error before its
  length is read, so the recursion never goes deeper than `MAX` (`decodeValue_reach`).
* `decodeValue_agrees` — otherwise it decodes exactly as a decoder without a cap: its `Ok` results
  are that decoder's results that are `within` the cap, and nothing else.
* `decode_encode` / `decode_encode_deep` — on an encoded value: round-trip iff `within`,
  else the nesting error. `within_of_depth` / `not_within_of_depth` place the cut exactly:
  `depth ≤ MAX` always loads, `depth ≥ MAX + 1` is always refused (`within_nest_empty`).
* **`stored_roundtrip`** — every value a property write accepts round-trips through the RDB
  codec (the save/load guarantee), given it nests at most `MAX` deep. Since #4471 that bound
  is not the validator's (`validateProperty_nest`) but `check_nesting`'s, which every place a
  query builds a list or map calls (`FalkorCore.Nest.fits_list_iff`).
-/

namespace ValueMath
open FalkorCore

variable {F : Type}

def MAX_VALUE_NESTING : Nat := 4096

/-- `value_nesting_error()` (value.rs). -/
def valueNestingError : String :=
  "Value nesting exceeds the maximum depth of " ++ toString MAX_VALUE_NESTING

-- RUST graph/src/runtime/value.rs `value_nesting_error` [PROVEN] Nesting.valueNestingError_text (decoder message and, since #4471, check_nesting's: proofs/core FalkorCore.Nest.valueNestingError; decodeValue_refuses_past_cap, decode_nest_deep)
theorem valueNestingError_text :
    valueNestingError = "Value nesting exceeds the maximum depth of 4096" := by
  have h : toString MAX_VALUE_NESTING = "4096" := rfl
  rw [valueNestingError, h]
  decide

/-- `Err(value_nesting_error())` vs every other decode error (reader errors, short vector
buffers, unknown tags). Running out of the model's fuel is `other` too. -/
inductive DErr | nesting | other
  deriving DecidableEq

variable (co : CodecOps F)

-- RUST graph/src/runtime/value.rs `decode_value` [PROVEN] Nesting.decodeValue (#4471: the cap is `depth >= MAX` in the T_ARRAY arm, before the length): decodeValue_refuses_past_cap, decodeValue_scalar_any_depth, decodeValue_reach (≤ MAX, any input), decodeValue_agrees (= pre-#3339 decoder ∩ within cap), decodeValue_encode/_encode_deep, within_of_depth/not_within_of_depth (exact cut), within_nest_empty, readVec_vecBytes (#3339 b080a44c1); #3643: readVec_exact (a vector buffer must be exactly 4 + 4*dim bytes); #4120 list arm guard (check_count_fits(r, "array", len, 8), then ThinVec::with_capacity(decode_capacity(len)), at most 1024 slots on every reader): NestingGuard.decodeValueG (arrGuard = countFits at 8 bytes an element): decodeValueG_refuses_past_cap, decodeValueG_reach, decodeValueG_agrees, decodeValueG_encode/_encode_deep, decode_value_guarded, decode_value_guarded_agrees (any input), arrGuard_sound, arrGuard_refuses, arrGuard_refuses_3_of_16, decodeCapacity_le; the vector arm's dim check is readVec's length check (message only); #4341 string arm = read_cstring (a buffer without its trailing NUL is refused): decodeValue_string_nul, decodeValue_string_unterminated_refused
/-- `decode_value(r, depth)` (value.rs): the old decoder with `depth + 1` for array
elements, and in the `T_ARRAY` arm the check `depth >= MAX_VALUE_NESTING` before the length. -/
def decodeValue : Nat → Nat → List (Tok F) → Except DErr (V F × List (Tok F))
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
        | .u len :: r => (decodeN fuel (depth + 1) len r).map (fun (l, r') => (.list l, r'))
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
  | fuel, depth, n + 1, r => match decodeValue fuel depth r with
    | .ok (x, r') => (decodeN fuel depth n r').map (fun (xs, r'') => (x :: xs, r''))
    | .error e => .error e

-- RUST graph/src/runtime/value.rs `<Value as Decode<19>>::decode` [PROVEN] Nesting.decode (= decodeValue 0): decode_encode, decode_reach, decode_nest_deep, stored_roundtrip; #4120 list guard: NestingGuard.decode_value_guarded, decode_value_guarded_agrees (d = 0)
/-- `Decode<19>::decode` (value.rs). -/
def decode (fuel : Nat) (toks : List (Tok F)) : Except DErr (V F × List (Tok F)) :=
  decodeValue co fuel 0 toks

/-! ## Strings (`read_cstring`, #4341) -/

/-- A string is its bytes and a NUL: the NUL is dropped and the rest read as UTF-8. -/
theorem decodeValue_string_nul (fuel d : Nat) (b : List Nat) (r : List (Tok F)) :
    decodeValue co (fuel + 1) d (.u T_STRING :: .buf (b ++ [0]) :: r)
      = .ok (.str (co.fromUtf8Lossy b), r) := by
  simp [decodeValue, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING]

/-- **#4341**: a string buffer without its trailing NUL (an empty one included) is refused,
no longer read as the bytes that are there. -/
theorem decodeValue_string_unterminated_refused (fuel d : Nat) (b : List Nat) (r : List (Tok F))
    (hb : b.getLast? ≠ some 0) :
    decodeValue co (fuel + 1) d (.u T_STRING :: .buf b :: r) = .error .other := by
  simp [decodeValue, hb, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING]

/-! ## The cap -/

/-- **Never past the cap**: an array at `depth ≥ MAX_VALUE_NESTING` (inside `MAX` others)
is `Err(value_nesting_error())`, its length unread. -/
theorem decodeValue_refuses_past_cap (fuel d : Nat) (toks : List (Tok F)) (h : d ≥ MAX_VALUE_NESTING) :
    decodeValue co (fuel + 1) d (.u T_ARRAY :: toks) = .error .nesting := by
  unfold decodeValue; simp [h, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY]

/-- #4471: a scalar is not refused at any depth (the old top-of-call check is gone). -/
theorem decodeValue_scalar_any_depth (fuel d : Nat) (r : List (Tok F)) :
    decodeValue co (fuel + 1) d (.u T_NULL :: r) = .ok (.null, r) := by
  unfold decodeValue; simp

/-- The deepest `decode_value` call a decode makes (ghost: mirrors `decodeValue`'s
call tree, including the elements decoded before an error stops the loop). -/
def reach : Nat → Nat → List (Tok F) → Nat
  | 0, depth, _ => depth
  | fuel + 1, depth, toks =>
    match toks with
    | .u tag :: .u len :: r =>
      if tag = T_ARRAY ∧ depth < MAX_VALUE_NESTING then max depth (reachN fuel (depth + 1) len r)
      else depth
    | _ => depth
where
  reachN : Nat → Nat → Nat → List (Tok F) → Nat
  | _, depth, 0, _ => depth
  | fuel, depth, n + 1, r => max (reach fuel depth r) (match decodeValue co fuel depth r with
    | .ok (_, r') => reachN fuel depth n r'
    | .error _ => depth)

/-- **Bounded recursion**: from the top-level call (`depth = 0`), no call is ever made
at a depth above `MAX` — whatever the input. -/
theorem decodeValue_reach : ∀ (fuel d : Nat) (toks : List (Tok F)), d ≤ MAX_VALUE_NESTING →
    reach co fuel d toks ≤ MAX_VALUE_NESTING := by
  intro fuel
  induction fuel with
  | zero => intro d toks h; simp [reach]; omega
  | succ f ih =>
    intro d toks h
    have hN : ∀ n d r, d ≤ MAX_VALUE_NESTING → reach.reachN co f d n r ≤ MAX_VALUE_NESTING := by
      intro n
      induction n with
      | zero => intro d r h; simp [reach.reachN]; omega
      | succ n ihn =>
        intro d r h
        simp only [reach.reachN]
        refine Nat.max_le.2 ⟨ih d r h, ?_⟩
        split
        · exact ihn _ _ h
        · exact h
    unfold reach
    split
    · split
      · rename_i hc; exact Nat.max_le.2 ⟨h, hN _ _ _ (by omega)⟩
      · exact h
    · exact h

theorem decode_reach (fuel : Nat) (toks : List (Tok F)) :
    reach co fuel 0 toks ≤ MAX_VALUE_NESTING :=
  decodeValue_reach co fuel 0 toks (by decide)

/-! ## Agreement with the old decoder below the cap -/

mutual
/-- `within d v`: decoding `v` at depth `d` never trips the check. -/
def within : Nat → V F → Bool
  | d, .list l => decide (d < MAX_VALUE_NESTING) && withinL (d + 1) l
  | _, _ => true
def withinL : Nat → List (V F) → Bool
  | _, [] => true
  | d, x :: xs => within d x && withinL d xs
end

theorem withinL_iff (d : Nat) (l : List (V F)) : withinL d l = true ↔ ∀ x ∈ l, within d x = true := by
  induction l with
  | nil => simp [withinL]
  | cons x xs ih => simp [withinL, ih]

/-- The old result, kept only when `within` the cap. -/
def capped (d : Nat) : Option (V F × List (Tok F)) → Option (V F × List (Tok F))
  | some (v, r) => if within d v then some (v, r) else none
  | none => none

def cappedN (d : Nat) : Option (List (V F) × List (Tok F)) → Option (List (V F) × List (Tok F))
  | some (l, r) => if withinL d l then some (l, r) else none
  | none => none

/-- **Decodes exactly as before below the cap**: `decode_value(r, d)` succeeds with
`(v, rest)` iff the pre-#3339 decoder does and `v` is `within` the cap at `d`. -/
theorem decodeValue_agrees : ∀ (fuel d : Nat) (toks : List (Tok F)),
    (decodeValue co fuel d toks).toOption = capped d (decodeUncapped co fuel toks) := by
  intro fuel
  induction fuel with
  | zero =>
    intro d toks
    simp [decodeValue, decodeUncapped, capped, Except.toOption]
  | succ f ih =>
    intro d toks
    have hN : ∀ n d r,
        (decodeValue.decodeN co f d n r).toOption = cappedN d (decodeUncapped.decodeN co f n r) := by
      intro n
      induction n with
      | zero => intro d r; simp [decodeValue.decodeN, decodeUncapped.decodeN, cappedN, withinL,
          Except.toOption]
      | succ n ihn =>
        intro d r
        have hx := ih d r
        simp only [decodeValue.decodeN, decodeUncapped.decodeN]
        rcases hp : decodeUncapped co f r with _ | ⟨x, r'⟩
        · rw [hp] at hx
          rcases hdv : decodeValue co f d r with e | ⟨x, r'⟩
          · simp [cappedN, Except.toOption]
          · rw [hdv] at hx; simp [capped, Except.toOption] at hx
        · rw [hp] at hx
          by_cases hw : within d x = true
          · simp only [capped, hw, ite_true] at hx
            have hdv : decodeValue co f d r = .ok (x, r') := by
              revert hx; cases decodeValue co f d r <;> simp [Except.toOption]
            rw [hdv]
            have h2 := ihn d r'
            rcases hq' : decodeUncapped.decodeN co f n r' with _ | ⟨xs, r''⟩
            · rw [hq'] at h2
              rcases hq : decodeValue.decodeN co f d n r' with e | q
              · simp [hq, hq', cappedN, Except.toOption, Except.map]
              · rw [hq] at h2; simp [cappedN, Except.toOption] at h2
            · rw [hq'] at h2
              by_cases hwl : withinL d xs = true
              · simp only [cappedN, hwl, ite_true] at h2
                have hq : decodeValue.decodeN co f d n r' = .ok (xs, r'') := by
                  revert h2; cases decodeValue.decodeN co f d n r' <;> simp [Except.toOption]
                simp [hq, hq', cappedN, withinL, hw, hwl, Except.toOption, Except.map]
              · simp only [cappedN, hwl] at h2
                rcases hq : decodeValue.decodeN co f d n r' with e | q
                · simp [hq, hq', cappedN, withinL, hw, hwl, Except.toOption, Except.map]
                · rw [hq] at h2; simp [Except.toOption] at h2
          · have hdv : ∃ e, decodeValue co f d r = .error e := by
              simp only [capped, hw] at hx
              revert hx; cases decodeValue co f d r <;> simp [Except.toOption]
            obtain ⟨e, hdv⟩ := hdv
            rw [hdv]
            rcases hq' : decodeUncapped.decodeN co f n r' with _ | ⟨xs, r''⟩
            · simp [hq', cappedN, Except.toOption]
            · simp [hq', cappedN, withinL, hw, Except.toOption]
    unfold decodeValue decodeUncapped
    split
    · rename_i tag rest
      by_cases t1 : tag = T_NULL
      · simp only [t1, ite_true]; simp [Except.toOption, capped, within]
      simp only [t1, ite_false]
      by_cases t2 : tag = T_BOOL
      · simp only [t2, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t2, ite_false]
      by_cases t3 : tag = T_INT64
      · simp only [t3, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t3, ite_false]
      by_cases t4 : tag = T_DOUBLE
      · simp only [t4, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t4, ite_false]
      by_cases t5 : tag = T_STRING ∨ tag = T_INTERN + T_STRING
      · simp only [t5, ite_true]; split <;> (try (split <;> rename_i hb <;> simp only [hb, ite_true, ite_false])) <;> simp [Except.toOption, capped, within]
      simp only [t5, ite_false]
      by_cases t6 : tag = T_ARRAY
      · simp only [t6, ite_true]
        by_cases hd : d ≥ MAX_VALUE_NESTING
        · rw [ite_cond_eq_true _ _ (eq_true hd)]
          split
          · rename_i len r
            cases hq' : decodeUncapped.decodeN co f len r with
            | none => simp [capped, Except.toOption]
            | some q =>
              have : ¬ d < MAX_VALUE_NESTING := by omega
              simp [capped, within, this, Except.toOption]
          · simp [Except.toOption, capped]
        rw [ite_cond_eq_false _ _ (eq_false hd)]
        have hd' : d < MAX_VALUE_NESTING := by omega
        split
        · rename_i len r
          have := hN len (d + 1) r
          cases hq : decodeValue.decodeN co f (d + 1) len r with
          | error e =>
            rw [hq] at this
            cases hq' : decodeUncapped.decodeN co f len r with
            | none => simp [hq', capped, Except.map, Except.toOption]
            | some q =>
              obtain ⟨l, r'⟩ := q
              rw [hq'] at this
              simp only [Except.toOption, cappedN] at this
              have hwl : withinL (d + 1) l = false := by
                cases hwx : withinL (d + 1) l
                · rfl
                · simp [hwx] at this
              simp [hq', capped, within, hwl, Except.map, Except.toOption]
          | ok q =>
            obtain ⟨l, r'⟩ := q
            rw [hq] at this
            cases hq' : decodeUncapped.decodeN co f len r with
            | none => rw [hq'] at this; simp [cappedN, Except.toOption] at this
            | some q' =>
              obtain ⟨l', r''⟩ := q'
              rw [hq'] at this
              simp only [Except.toOption, cappedN] at this
              by_cases hwl : withinL (d + 1) l' = true
              · simp only [hwl, ite_true, Option.some.injEq, Prod.mk.injEq] at this
                obtain ⟨rfl, rfl⟩ := this
                simp [hq', capped, within, hwl, hd', Except.map, Except.toOption]
              · simp [hwl] at this
        · simp [Except.toOption, capped]
      simp only [t6, ite_false]
      by_cases t7 : tag = T_POINT
      · simp only [t7, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t7, ite_false]
      by_cases t8 : tag = T_VECTOR_F32
      · simp only [t8, ite_true]
        split
        · rename_i b r
          rcases hv : readVec co b with _ | v <;> simp [hv, Except.toOption, capped, within]
        · simp [Except.toOption, capped]
      simp only [t8, ite_false]
      by_cases t9 : tag = T_DATETIME
      · simp only [t9, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t9, ite_false]
      by_cases t10 : tag = T_DATE
      · simp only [t10, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t10, ite_false]
      by_cases t11 : tag = T_TIME
      · simp only [t11, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t11, ite_false]
      by_cases t12 : tag = T_DURATION
      · simp only [t12, ite_true]; split <;> simp [Except.toOption, capped, within]
      simp only [t12, ite_false]
      simp [Except.toOption, capped]
    · simp [Except.toOption, capped]

theorem toOption_some {α ε : Type} {e : Except ε α} {a : α} (h : e.toOption = some a) : e = .ok a := by
  cases e <;> simp_all [Except.toOption]

/-! ## Encoded values -/

/-- **Round-trip below the cap**: a storable value `within` the cap decodes to itself. -/
theorem decodeValue_encode (fuel d : Nat) (v : V F) (rest : List (Tok F)) (hs : sizeOf v < fuel)
    (hst : Storable v) (hw : within d v = true) :
    decodeValue co fuel d (encode co v ++ rest) = .ok (v, rest) := by
  apply toOption_some
  rw [decodeValue_agrees, decodeUncapped_encode co fuel v rest hs hst]
  simp [capped, hw]

theorem decode_encode (fuel : Nat) (v : V F) (rest : List (Tok F)) (hs : sizeOf v < fuel)
    (hst : Storable v) (hw : within 0 v = true) :
    decode co fuel (encode co v ++ rest) = .ok (v, rest) :=
  decodeValue_encode co fuel 0 v rest hs hst hw

/-- **Refused past the cap**: a storable value that is not `within` the cap is the
nesting error, not some other failure. -/
theorem decodeValue_encode_deep : ∀ (fuel d : Nat) (v : V F) (rest : List (Tok F)), sizeOf v < fuel →
    Storable v → within d v = false → decodeValue co fuel d (encode co v ++ rest) = .error .nesting := by
  intro fuel
  induction fuel with
  | zero => intro d v rest h; omega
  | succ f ih =>
    intro d v rest hs hst hw
    have hN : ∀ (d' : Nat) (l : List (V F)) (r : List (Tok F)), sizeOf l < f → StorableList l →
        withinL d' l = false → decodeValue.decodeN co f d' l.length (encodeList co l ++ r) = .error .nesting := by
      intro d' l
      induction l with
      | nil => intro r _ _ h; simp [withinL] at h
      | cons x xs ihl =>
        intro r hsz hsl hwl
        simp only [StorableList] at hsl
        simp only [encodeList, List.length_cons, List.append_assoc, decodeValue.decodeN]
        by_cases hx : within d' x = true
        · rw [decodeValue_encode co f d' x _ (by simp at hsz; omega) hsl.1 hx]
          have hxs : withinL d' xs = false := by simpa [withinL, hx] using hwl
          simp [ihl r (by simp at hsz; omega) hsl.2 hxs, Except.map]
        · rw [ih d' x _ (by simp at hsz; omega) hsl.1 (by simpa using hx)]
    cases v with
    | list l =>
      simp only [Storable] at hst
      simp only [encode, List.cons_append, List.nil_append]
      by_cases hd : d ≥ MAX_VALUE_NESTING
      · exact decodeValue_refuses_past_cap co _ _ _ hd
      have hd' : d < MAX_VALUE_NESTING := by omega
      have hwl : withinL (d + 1) l = false := by simpa [within, hd'] using hw
      unfold decodeValue
      simp [hd, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_INTERN, T_ARRAY,
        hN (d + 1) l rest (by simp at hs; omega) hst hwl, Except.map]
    | _ => simp [within] at hw

/-! ## Depth -/

mutual
/-- The doc-comment's nesting measure on lists (`[]` is 1, `[[]]` is 2, scalars 0;
maps are not storable and are counted as 0 here). -/
def ldepth : V F → Nat
  | .list l => maxDepth l + 1
  | _ => 0
def maxDepth : List (V F) → Nat
  | [] => 0
  | x :: xs => max (ldepth x) (maxDepth xs)
end

theorem within_nonlist (d : Nat) (v : V F) (h : ∀ l, v ≠ .list l) : within d v = true := by
  cases v <;> simp_all [within]

/-- `depth ≤ MAX - d` ⇒ `within d`: nothing at depth ≤ MAX is refused. -/
theorem within_of_depth : ∀ (n : Nat) (v : V F) (d : Nat), sizeOf v < n → d + ldepth v ≤ MAX_VALUE_NESTING →
    within d v = true := by
  intro n
  induction n with
  | zero => intro v d h; omega
  | succ f ih =>
    intro v d hs h
    have hL : ∀ (l : List (V F)) (d : Nat), sizeOf l < f → d + maxDepth l ≤ MAX_VALUE_NESTING → withinL d l = true := by
      intro l
      induction l with
      | nil => intro _ _ _; rfl
      | cons x xs ihl =>
        intro d hsz hd
        simp only [maxDepth] at hd
        simp only [withinL, Bool.and_eq_true]
        exact ⟨ih x d (by simp at hsz; omega) (by omega), ihl d (by simp at hsz; omega) (by omega)⟩
    cases v with
    | list l =>
      simp only [ldepth] at h
      simp only [within, Bool.and_eq_true, decide_eq_true_eq]
      exact ⟨by omega, hL l (d + 1) (by simp at hs; omega) (by omega)⟩
    | _ => simp [within]

/-- `depth ≥ MAX + 1 - d` ⇒ refused (`d ≤ MAX`: the depth of any call the decoder makes,
`decodeValue_reach`). With `within_of_depth` the cut is exact since #4471: an innermost `[]`
counts as a level (`within_nest_empty`). -/
theorem not_within_of_depth : ∀ (n : Nat) (v : V F) (d : Nat), sizeOf v < n → d ≤ MAX_VALUE_NESTING →
    d + ldepth v ≥ MAX_VALUE_NESTING + 1 → within d v = false := by
  intro n
  induction n with
  | zero => intro v d h; omega
  | succ f ih =>
    intro v d hs hd0 h
    have hL : ∀ (l : List (V F)) (d : Nat), l ≠ [] → sizeOf l < f → d ≤ MAX_VALUE_NESTING →
        d + maxDepth l ≥ MAX_VALUE_NESTING + 1 → withinL d l = false := by
      intro l
      induction l with
      | nil => intro d h; exact absurd rfl h
      | cons x xs ihl =>
        intro d _ hsz hd0 hd
        simp only [maxDepth] at hd
        simp only [withinL, Bool.and_eq_false_iff]
        by_cases hx : ldepth x ≥ maxDepth xs
        · exact Or.inl (ih x d (by simp at hsz; omega) hd0 (by omega))
        · have hne : xs ≠ [] := by rintro rfl; simp [maxDepth] at hx
          exact Or.inr (ihl d hne (by simp at hsz; omega) hd0 (by omega))
    cases v with
    | list l =>
      simp only [ldepth] at h
      simp only [within, Bool.and_eq_false_iff, decide_eq_false_iff_not]
      by_cases hd : d < MAX_VALUE_NESTING
      · have hl : l ≠ [] := by rintro rfl; simp [maxDepth] at h; omega
        exact Or.inr (hL l (d + 1) hl (by simp at hs; omega) (by omega) (by omega))
      · exact Or.inl hd
    | _ => simp [ldepth] at h; omega

/-- `n` lists around `x` (the Rust tests' `nested(depth)` / `nested_tape(depth)`). -/
def nest : Nat → V F → V F
  | 0, x => x
  | k + 1, x => .list [nest k x]

theorem within_nest (k d : Nat) (x : V F) :
    within d (nest (k + 1) x) = (decide (d + k < MAX_VALUE_NESTING) && within (d + k + 1) x) := by
  induction k generalizing d with
  | zero => simp [nest, within, withinL]
  | succ k ih =>
    simp only [nest, within, withinL, Bool.and_true] at ih ⊢
    rw [ih (d + 1), show d + 1 + k = d + (k + 1) by omega]
    by_cases h : d + (k + 1) < MAX_VALUE_NESTING
    · have : d < MAX_VALUE_NESTING := by omega
      simp [h, this]
    · simp [h]

/-- The Rust tests `rdb_decode_accepts_the_cap` / `rdb_decode_refuses_one_past_the_cap`:
`k` arrays around a scalar decode iff `k ≤ MAX`. -/
theorem within_nest_scalar (k : Nat) (x : V F) (hx : ∀ l, x ≠ .list l) :
    within 0 (nest k x) = decide (k ≤ MAX_VALUE_NESTING) := by
  cases k with
  | zero => simp [nest, within_nonlist _ _ hx, MAX_VALUE_NESTING]
  | succ k =>
    rw [within_nest, within_nonlist _ _ hx]
    by_cases h : k + 1 ≤ MAX_VALUE_NESTING
    · simp [h]; omega
    · simp [h]; omega

/-- #4471: an empty list is a level too. `MAX` lists whose innermost is `[]` (depth `MAX`) decode;
one more (depth `MAX + 1`) is refused — the old decoder accepted it, the effects decoder and
`GRAPH.BULK` did not (tests `nested_tape_around_empty`). -/
theorem within_nest_empty :
    within 0 (nest (MAX_VALUE_NESTING - 1) (.list ([] : List (V F)))) = true ∧
    within 0 (nest MAX_VALUE_NESTING (.list ([] : List (V F)))) = false ∧
    ∀ k, ldepth (nest k (.list ([] : List (V F)))) = k + 1 := by
  have hd : ∀ k, ldepth (nest k (.list ([] : List (V F)))) = k + 1 := by
    intro k; induction k with
    | zero => rfl
    | succ k ih => simp [nest, ldepth, maxDepth, ih]
  refine ⟨?_, ?_, hd⟩
  · rw [show MAX_VALUE_NESTING - 1 = 4094 + 1 from rfl, within_nest]
    simp [within, withinL, MAX_VALUE_NESTING]
  · rw [show MAX_VALUE_NESTING = 4095 + 1 from rfl, within_nest]
    simp [within, MAX_VALUE_NESTING]

/-! ## Property writes (pending.rs) -/

/-- `is_valid_property` (pending.rs): a non-list primitive, or NULL when allowed. -/
def isValidProperty : V F → Bool → Bool
  | .null, allowNull => allowNull
  | .bool _, _ | .int _, _ | .float _, _ | .str _, _ | .point _ _, _ | .vec _, _
  | .datetime _, _ | .date _, _ | .time _, _ | .duration _, _ => true
  | _, _ => false

/-- The two error strings: the nesting message (pending.rs before #4471, kept for
`pending_commit`'s copy) and `INVALID_PROPERTY_MSG`. -/
inductive PErr | nesting | invalid
  deriving DecidableEq

mutual
/-- The `try_for_each` body of `validate_list_property` (pending.rs); a nested list is
`validate_list_property(inner)`. #4471 dropped the `depth` argument and its check. -/
def validateItems : List (V F) → Except PErr Unit
  | [] => .ok ()
  | x :: xs => match validateItem x with
    | .ok () => validateItems xs
    | .error e => .error e
def validateItem : V F → Except PErr Unit
  | .list inner => validateItems inner
  | v => if isValidProperty v false then .ok () else .error .invalid
end

/-- `validate_list_property(items)` (pending.rs). -/
def validateListProperty (items : List (V F)) : Except PErr Unit := validateItems items

/-- `validate_property` (pending.rs); `validate_node_property` (:124) and
`validate_relationship_property` (:129) are this function. -/
def validateProperty : V F → Except PErr Unit
  | .list items => validateListProperty items
  | v => if isValidProperty v true then .ok () else .error .invalid

def validateNodeProperty (v : V F) : Except PErr Unit := validateProperty v
def validateRelationshipProperty (v : V F) : Except PErr Unit := validateProperty v

theorem validateNode_eq (v : V F) : validateNodeProperty v = validateProperty v ∧
    validateRelationshipProperty v = validateProperty v := ⟨rfl, rfl⟩

mutual
/-- Every vector fits `Encode<19>`'s u32 dimension (needed by `Storable`; a property
write does not check it — a 2³²-element vector is 16 GiB). -/
def VecsFit : V F → Prop
  | .list l => VecsFitL l
  | .vec v => v.length < 2 ^ 32
  | _ => True
def VecsFitL : List (V F) → Prop
  | [] => True
  | x :: xs => VecsFit x ∧ VecsFitL xs
end

mutual
/-- The decoder's list depth is at most `check_nesting`'s height (maps and paths count there). -/
theorem ldepth_le_height : (v : V F) → ldepth v ≤ Nest.height v
  | .list l => by have := maxDepth_le_heightL l; simp only [ldepth, Nest.height]; omega
  | .null | .bool _ | .int _ | .float _ | .str _ | .map _ | .node _ | .rel _ | .path _ | .vec _
  | .point _ _ | .datetime _ | .date _ | .time _ | .duration _ => by simp [ldepth]
theorem maxDepth_le_heightL : (l : List (V F)) → maxDepth l ≤ Nest.heightL l
  | [] => by simp [maxDepth]
  | x :: xs => by
    have := ldepth_le_height x; have := maxDepth_le_heightL xs
    simp only [maxDepth, Nest.heightL]; omega
end

theorem validateItems_storable : ∀ (n : Nat) (l : List (V F)), sizeOf l < n →
    validateItems l = .ok () → VecsFitL l → StorableList l := by
  intro n
  induction n with
  | zero => intro l h; omega
  | succ f ih =>
    intro l hs h hv
    cases l with
    | nil => trivial
    | cons x xs =>
      simp only [validateItems] at h
      simp only [VecsFitL] at hv
      split at h
      · rename_i hx
        refine ⟨?_, ih xs (by simp at hs; omega) h hv.2⟩
        cases x with
        | list l' =>
          simp only [validateItem] at hx
          exact ih l' (by simp at hs; omega) hx hv.1
        | vec v => exact hv.1
        | map _ | node _ | rel _ | path _ => simp [validateItem, isValidProperty] at hx
        | _ => trivial
      · cases h

/-- **Accepted and built ⇒ within the cap**: a value nests at most `MAX` deep when it was built
through `check_nesting` (`Nest.height v ≤ MAX`, `FalkorCore.Nest.fits_list_iff`); since #4471 the
validator itself does not check depth (`validateProperty_nest`). -/
theorem validateProperty_depth (v : V F) (hn : Nest.height v ≤ MAX_VALUE_NESTING) :
    ldepth v ≤ MAX_VALUE_NESTING :=
  Nat.le_trans (ldepth_le_height v) hn

theorem validateProperty_storable (v : V F) (h : validateProperty v = .ok ()) (hv : VecsFit v) :
    Storable v := by
  cases v with
  | list l => exact validateItems_storable (sizeOf l + 1) l (by omega) h hv
  | vec v => exact hv
  | map _ | node _ | rel _ | path _ => simp [validateProperty, isValidProperty] at h
  | _ => trivial

/-- **The save/load guarantee**: every value a property write accepts (with vectors
that fit the u32 dimension), nesting at most `MAX` deep as every value a query holds does
(`check_nesting`), round-trips through `Encode<19>` / `Decode<19>`. -/
theorem stored_roundtrip (v : V F) (rest : List (Tok F)) (h : validateProperty v = .ok ())
    (hv : VecsFit v) (hn : Nest.height v ≤ MAX_VALUE_NESTING) :
    decode co (sizeOf v + 1) (encode co v ++ rest) = .ok (v, rest) :=
  decode_encode co _ v rest (by omega) (validateProperty_storable v h hv)
    (within_of_depth (sizeOf v + 1) v 0 (by omega) (by have := validateProperty_depth v hn; omega))

/-- `validate_list_property` on `k` lists around a primitive: accepted at every `k` (#4471:
the depth bound moved to `check_nesting`, which refuses to build `k > MAX`,
`FalkorCore.Nest.fits_nest`). -/
theorem validateItems_nest (k : Nat) (x : V F) (hx : ∀ l, x ≠ .list l) (hp : isValidProperty x false = true) :
    validateItems [nest k x] = .ok () := by
  induction k with
  | zero =>
    have : validateItem x = .ok () := by
      cases x with
      | list l => exact absurd rfl (hx l)
      | _ => simp_all [validateItem]
    simp [nest, validateItems, this]
  | succ k ih =>
    have e2 : validateItems [nest (k + 1) x] = match validateItem (.list [nest k x]) with
        | .ok () => validateItems [] | .error e => .error e := rfl
    have e3 : validateItem (.list [nest k x]) = validateItems [nest k x] := rfl
    rw [e2, e3, ih]; rfl

/-- A property of `k` lists around a primitive is accepted at every `k`. -/
theorem validateProperty_nest (k : Nat) (x : V F) (hx : ∀ l, x ≠ .list l) (hp : isValidProperty x false = true) :
    validateProperty (nest (k + 1) x) = .ok () :=
  validateItems_nest k x hx hp

/-! ## The decoder past the cap -/

/-- The decoder refuses an encoded `k`-fold nesting with `k > MAX_VALUE_NESTING`, with the
nesting error (before #3339 it decoded every depth). -/
theorem decode_nest_deep (k : Nat) (hk : k > MAX_VALUE_NESTING) :
    decode co (sizeOf (nest k (.null : V F)) + 1) (encode co (nest k .null)) = .error .nesting := by
  have hs : ∀ k, Storable (nest k (.null : V F)) := by
    intro k; induction k with
    | zero => trivial
    | succ k ih => exact ⟨ih, trivial⟩
  have := decodeValue_encode_deep co (sizeOf (nest k (.null : V F)) + 1) 0 (nest k .null) [] (by omega) (hs k)
    (by rw [within_nest_scalar k _ (by intro l h; cases h)]; simp; omega)
  simpa [decode] using this

end ValueMath
