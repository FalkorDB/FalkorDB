import FalkorEffectsCodec.Prim
/-
# The `SIValue` codec: `graph/src/effects/v3/value.rs`

| here | there |
| --- | --- |
| `Val`              | `runtime::value::Value` (`graph/src/runtime/value.rs`) — floats as their bit patterns, `i64` as its two's-complement bits |
| `T_*`              | `serialization::si_type` (`graph/src/graph/graphblas/serialization.rs`) |
| `encV` / `encL`    | `impl EffectEncode<3> for Value` (`value.rs`) |
| `Step`             | `read_one`'s `Option<Value>`: `None` = a frame was pushed (`value.rs`) |
| `readOne`          | `read_one` (`value.rs`); `depth` is `stack.len()`, `owed` the `&mut usize` |
| `Frame`            | `enum Frame::List { items, left }` (`value.rs`) |
| `deliver`          | the inner `loop` of `decode` (`value.rs`) |
| `loop`             | the outer `loop` of `decode` (`value.rs`), with fuel; `owed` is `decode`'s `owed` |
| `owedOf`           | the invariant the `owed` comment states: the sum of `left - 1` over the stack |
| `decodeV`          | `impl EffectDecode<3> for Value::decode` (`value.rs`) |
| `propValid`        | `pending::is_valid_property` (`graph/src/runtime/pending.rs`) |

`read_one`'s array arm first refuses an array inside `MAX_VALUE_NESTING` open frames
(`DecodeError::TooDeep`, #4471), before its count is read. It then checks the claimed width against
the whole stack, `guard_count(n + owed, MIN_VALUE_BYTES)`, where `owed` counts the
children the open frames still need after this one. So `capTrace_linear`: the
capacities one decode reserves sum to at most `remaining / 4`.

Floats: `f64::to_le_bytes`/`from_le_bytes` are the identity on the bit pattern
(`to_bits`/`from_bits`), so a float *is* its `BitVec 64` here and "roundtrips"
means bit-for-bit — NaN payloads and `-0.0` included. Lean's own `Float` is not
used: its runtime canonicalises NaN (`(Float.ofBits 0x7ff8000000000001).toBits
= 0x7ff8000000000000`), which Rust does not, so it would be the wrong model.

Fuel: the Rust `loop` has none. Every turn reads a 4-byte tag, so it runs at
most `remaining/4` times; `loop_fuel_enough` proves `decodeV`'s fuel
(`r.length + 1`) can never run out, so the fuel is not a semantic change.
-/

namespace FalkorCodec

/-- `si_type` constants (`serialization.rs`). -/
def T_MAP : Nat := 1
def T_ARRAY : Nat := 8
def T_DATETIME : Nat := 32
def T_DATE : Nat := 128
def T_TIME : Nat := 256
def T_DURATION : Nat := 1024
def T_STRING : Nat := 2048
def T_BOOL : Nat := 4096
def T_INT64 : Nat := 8192
def T_DOUBLE : Nat := 16384
def T_NULL : Nat := 32768
def T_POINT : Nat := 131072
def T_VECTOR_F32 : Nat := 262144
def T_INTERN : Nat := 524288
/-- `T_INTERN | T_STRING`. -/
def T_ISTRING : Nat := 526336

theorem T_ISTRING_eq : T_ISTRING = T_INTERN ||| T_STRING := by decide

/-- Tags are unambiguous: the fifteen values `read_one` dispatches on are
pairwise distinct, and each fits the 4-byte wire (`mod.rs` checks the
same thing on the Rust side). -/
def valueTags : List Nat :=
  [T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP, T_POINT,
   T_VECTOR_F32, T_DATETIME, T_DATE, T_TIME, T_DURATION]

theorem valueTags_nodup : valueTags.Nodup := by decide
theorem valueTags_fit : ∀ t ∈ valueTags, t < 2 ^ 32 := by decide

inductive Val where
  | null
  | bool (b : Bool)
  | int (x : BitVec 64)
  | float (bits : BitVec 64)
  | str (s : Bytes)
  | list (xs : List Val)
  | map (vals : List Val)
  | node (id : Nat)
  | rel (id : Nat)
  | path (xs : List Val)
  | vecf32 (xs : List (BitVec 32))
  | point (lat lon : BitVec 32)
  | datetime (x : BitVec 64)
  | date (x : BitVec 64)
  | time (x : BitVec 64)
  | duration (x : BitVec 64)
deriving Repr, Inhabited

/-- Encode errors: `EncodeError::BlockCountTooLarge` (`error.rs`) and the
`panic!` of `value.rs`. -/
inductive EErr where
  | blockCountTooLarge
  | headerShapeMismatch
  | endpointMisaligned
  | optionsFieldTypeMismatch
  | badFieldType
  | emptyIndexSchemaList
  | idList
  | panic
  /-- `EncodeError::RowShapeMismatch` (`error.rs`). -/
  | rowShapeMismatch
  /-- `EncodeError::EmptyRecord` (`error.rs`). -/
  | emptyRecord
deriving Repr, DecidableEq

def f32s (xs : List (BitVec 32)) : Bytes := xs.flatMap (fun f => w32 f.toNat)

-- `EffectEncode<3> for Value` (`value.rs`). `interned` is
-- `string_pool::global().is_interned` (`value.rs`), which only chooses the tag. The empty
-- string is never interned (`string_pool::intern` returns the static empty string unpooled),
-- so it is always written `T_STRING`, whatever the oracle says.
mutual
-- RUST graph/src/effects/v3/value.rs `<Value as EffectEncode<3>>::encode` [PROVEN] encV/encL: decodeV_encV, encV_total, encV_len (Map arm = panic modelled as error)
def encV (interned : Bytes → Bool) : Val → Except EErr Bytes
  | .null => .ok (w32 T_NULL)
  | .bool b => .ok (w32 T_BOOL ++ w8 (if b then 1 else 0))
  | .int x => .ok (w32 T_INT64 ++ w64 x.toNat)
  | .float f => .ok (w32 T_DOUBLE ++ w64 f.toNat)
  | .str s => .ok (w32 (if interned s && !s.isEmpty then T_ISTRING else T_STRING) ++ wString s)
  | .list xs =>
    -- `u32::try_from(items.len())` (`value.rs`)
    if xs.length < 2 ^ 32 then
      match encL interned xs with
      | .ok b => .ok (w32 T_ARRAY ++ w32 xs.length ++ b)
      | .error e => .error e
    else .error .blockCountTooLarge
  | .point la lo => .ok (w32 T_POINT ++ w32 la.toNat ++ w32 lo.toNat)
  | .vecf32 xs =>
    if xs.length < 2 ^ 32 then .ok (w32 T_VECTOR_F32 ++ w32 xs.length ++ f32s xs)
    else .error .blockCountTooLarge
  | .datetime x => .ok (w32 T_DATETIME ++ w64 x.toNat)
  | .date x => .ok (w32 T_DATE ++ w64 x.toNat)
  | .time x => .ok (w32 T_TIME ++ w64 x.toNat)
  | .duration x => .ok (w32 T_DURATION ++ w64 x.toNat)
  -- `other => panic!("value cannot appear in an effect")` (`value.rs`)
  | .map _ | .node _ | .rel _ | .path _ => .error .panic
def encL (interned : Bytes → Bool) : List Val → Except EErr Bytes
  | [] => .ok []
  | v :: vs =>
    match encV interned v with
    | .error e => .error e
    | .ok a => match encL interned vs with
      | .error e => .error e
      | .ok b => .ok (a ++ b)
end

/-! ## Decoder -/

inductive Step where
  | value (v : Val)
  | opened (n : Nat)

-- RUST graph/src/effects/reader.rs `Reader::f32` [PROVEN] f32 (bit pattern): f32_w32, f32_noPanic
def f32 : R (BitVec 32) := do let n ← u32; pure (BitVec.ofNat 32 n)
-- RUST graph/src/effects/reader.rs `Reader::i64` [PROVEN] i64: i64_w64, i64_noPanic
def i64 : R (BitVec 64) := do let n ← u64; pure (BitVec.ofNat 64 n)

/-- `for _ in 0..n { v.push(r.f32()?) }` (`value.rs`). -/
def readN : Nat → R α → R (List α)
  | 0, _ => pure []
  | n + 1, m => do let a ← m; let as ← readN n m; pure (a :: as)

/-- The smallest a value can encode to (`value.rs`). -/
def MIN_VALUE_BYTES : Nat := 4

/-- `MAX_VALUE_NESTING` (`graph/src/runtime/value.rs`). -/
def MAX_VALUE_NESTING : Nat := 4096

-- RUST graph/src/effects/v3/value.rs `read_one` [PROVEN] readOne/readBody (#3267: guard_count(n + owed); #4471: TooDeep at stack.len() >= MAX_VALUE_NESTING before n is read): readOne_scalar (any depth), readOne_list (honest bytes pass the whole-stack guard, depth < MAX), readOne_tooDeep, good_readOne, readOne_progress, readOne_opened_bound (4(n+owed) <= remaining), nest_decodes_iff
/-- `read_one` (`value.rs`), arm for arm and in the same order. `depth`
(`stack.len()`) and `owed` are read only by the array arm; its update `*owed += n - 1` is done by `loop` on
`.opened n`. `n + owed` cannot overflow the Rust `u64`: `n < 2^32`, and `owed` only
grows past a guard that bounds it by `remaining / 4`. -/
def readOne (utf8 : Bytes → Bool) (depth owed : Nat) : R Step := do
  let t ← u32
  if t = T_NULL then pure (.value .null)
  else if t = T_BOOL then do let b ← u8; pure (.value (.bool (b ≠ 0)))
  else if t = T_INT64 then do let x ← i64; pure (.value (.int x))
  else if t = T_DOUBLE then do let x ← i64; pure (.value (.float x))
  else if t = T_STRING ∨ t = T_ISTRING then do
    let s ← rString utf8; pure (.value (.str s))
  else if t = T_ARRAY then
    -- `if stack.len() >= MAX_VALUE_NESTING { return Err(DecodeError::TooDeep) }`
    if MAX_VALUE_NESTING ≤ depth then fail .tooDeep else do
    let n ← u32
    -- `r.guard_count(n + *owed as u64, MIN_VALUE_BYTES)?` — the result is dropped
    let _ ← guardCount (n + owed) MIN_VALUE_BYTES
    if n = 0 then pure (.value (.list []))
    -- `ThinVec::with_capacity(n)`, `Frame::List { left: n }`
    else pure (.opened n)
  else if t = T_MAP then fail (.badValueType T_MAP)
  else if t = T_POINT then do
    let la ← f32; let lo ← f32; pure (.value (.point la lo))
  else if t = T_VECTOR_F32 then do
    let n ← u32
    let n ← guardCount n 4
    let xs ← readN n f32
    pure (.value (.vecf32 xs))
  else if t = T_DATETIME then do let x ← i64; pure (.value (.datetime x))
  else if t = T_DATE then do let x ← i64; pure (.value (.date x))
  else if t = T_TIME then do let x ← i64; pure (.value (.time x))
  else if t = T_DURATION then do let x ← i64; pure (.value (.duration x))
  else fail (.badValueType t)

/-- `Frame::List { items, left }`. `items` is pushed at the end, as `ThinVec::push`. -/
structure Frame where
  items : List Val
  left : Nat

inductive Deliv where
  | done (v : Val)
  | more (st : List Frame)
  | panic

/-- The inner loop (`value.rs`). `*left -= 1` on `left = 0` is an
overflow panic in debug (and a wrap in release); it is modelled as `panic`
and `loop_noPanic` proves it cannot happen. -/
def deliver : Val → List Frame → Deliv
  | v, [] => .done v
  | v, f :: st =>
    if f.left = 0 then .panic
    else if f.left - 1 > 0 then .more (⟨f.items ++ [v], f.left - 1⟩ :: st)
    else deliver (.list (f.items ++ [v])) st

/-- The outer loop (`value.rs`). `owed` is `decode`'s counter: `read_one`
adds `n - 1` when it opens a frame of `n`, and the inner loop subtracts one when
a frame takes a child and still waits for more (`owed -= 1`, `value.rs`) — an
underflow there would be a debug panic, modelled as `panic`, and `loop_noPanic`
proves it cannot happen. -/
def loop (utf8 : Bytes → Bool) : Nat → List Frame → Nat → R Val
  | 0, _, _ => fun _ => .error .outOfFuel
  | fuel + 1, st, owed => fun r =>
    match readOne utf8 st.length owed r with
    | .error e => .error e
    | .ok (.opened n, r') => loop utf8 fuel (⟨[], n⟩ :: st) (owed + (n - 1)) r'
    | .ok (.value v, r') =>
      match deliver v st with
      | .done v => .ok (v, r')
      | .more st' => if owed = 0 then .error .panic else loop utf8 fuel st' (owed - 1) r'
      | .panic => .error .panic

-- RUST graph/src/effects/v3/value.rs `<Value as EffectDecode<3>>::decode` [PROVEN] decodeV/loop/deliver (#3267: owed counter, owedOf invariant): decodeV_encV, decodeV_safe (no panic incl. owed -= 1, consumes, fuel enough), capTrace_linear/decode_reserves_linear (reservations <= remaining/4), hostile_refused_second_level, nest_decodes_iff (#4471: depth <= MAX_VALUE_NESTING exactly)
def decodeV (utf8 : Bytes → Bool) : R Val := fun r => loop utf8 (r.length + 1) [] 0 r

/-- What `owed` is meant to be: the children the open frames still need beyond
the one being read now. -/
def owedOf (st : List Frame) : Nat := (st.map (fun f => f.left - 1)).sum

/-! ## Encoder facts -/

mutual
def cnt : Val → Nat
  | .list xs => 1 + cntL xs
  | _ => 1
def cntL : List Val → Nat
  | [] => 0
  | v :: vs => cnt v + cntL vs
end

-- The structural half of what a roundtrip needs that `encV` does not check:
-- string lengths fit `u64` (they do: they are in memory) and bodies are UTF-8
-- (they are: they are Rust `String`s).
mutual
def WFs (utf8 : Bytes → Bool) : Val → Prop
  | .str s => s.length + 1 < 2 ^ 64 ∧ utf8 s = true
  | .list xs => WFsL utf8 xs
  | _ => True
def WFsL (utf8 : Bytes → Bool) : List Val → Prop
  | [] => True
  | v :: vs => WFs utf8 v ∧ WFsL utf8 vs
end

-- List nesting: how many open frames the decoder needs for `v` (an empty
-- list still needs one).
mutual
def lvl : Val → Nat
  | .list xs => lvlL xs + 1
  | _ => 0
def lvlL : List Val → Nat
  | [] => 0
  | v :: vs => max (lvl v) (lvlL vs)
end

/-- What a roundtrip needs that `encV` does not check: `WFs`, and (#4471) no
more than `MAX_VALUE_NESTING` lists deep, which `check_nesting` guarantees for
every value a primary builds, so for every value it can encode. -/
def WF (utf8 : Bytes → Bool) (v : Val) : Prop := WFs utf8 v ∧ lvl v ≤ MAX_VALUE_NESTING

def WFL (utf8 : Bytes → Bool) : List Val → Prop
  | [] => True
  | v :: vs => WF utf8 v ∧ WFL utf8 vs

theorem f32s_length (xs : List (BitVec 32)) : (f32s xs).length = 4 * xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    unfold f32s at *
    rw [List.flatMap_cons, List.length_append, ih]
    simp [w32]; omega

mutual
theorem encV_len (I : Bytes → Bool) : ∀ v bs, encV I v = .ok bs → 4 * cnt v ≤ bs.length
  | .null, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .bool b, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .int x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .float x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .str s, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .list xs, bs, h => by
    simp only [encV] at h
    split at h
    · split at h
      · rename_i b hb
        simp at h; subst h
        have := encL_len I xs b hb
        simp [cnt, w32]; omega
      · cases h
    · cases h
  | .map _, bs, h => by simp [encV] at h
  | .node _, bs, h => by simp [encV] at h
  | .rel _, bs, h => by simp [encV] at h
  | .path _, bs, h => by simp [encV] at h
  | .vecf32 xs, bs, h => by
    simp only [encV] at h; split at h
    · simp at h; subst h; simp [cnt, w32]
    · cases h
  | .point a b, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .datetime x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .date x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .time x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
  | .duration x, bs, h => by simp [encV] at h; subst h; simp [cnt, w32]
theorem encL_len (I : Bytes → Bool) : ∀ xs bs, encL I xs = .ok bs →
    4 * cntL xs ≤ bs.length ∧ 4 * xs.length ≤ bs.length
  | [], bs, h => by simp [encL] at h; subst h; simp [cntL]
  | v :: vs, bs, h => by
    simp only [encL] at h
    split at h
    · cases h
    · rename_i a ha
      split at h
      · cases h
      · rename_i b hb
        cases h
        have h1 := encV_len I v a ha
        have h2 := encL_len I vs b hb
        have h3 : 1 ≤ cnt v := by cases v <;> simp [cnt] <;> omega
        simp [cntL]; omega
end

/-! ## Decoder facts -/

theorem f32_w32 (x : BitVec 32) (rest : Bytes) : f32 (w32 x.toNat ++ rest) = .ok (x, rest) := by
  simp [f32, u32_w32 x.isLt]

theorem i64_w64 (x : BitVec 64) (rest : Bytes) : i64 (w64 x.toNat ++ rest) = .ok (x, rest) := by
  simp [i64, u64_w64 x.isLt]

theorem readN_f32s (xs : List (BitVec 32)) (rest : Bytes) :
    readN xs.length f32 (f32s xs ++ rest) = .ok (xs, rest) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons, readN, f32s, List.flatMap_cons, List.append_assoc, bind_apply]
    rw [f32_w32]
    simp only
    rw [show List.flatMap (fun f => w32 f.toNat) xs = f32s xs from rfl, ih]
    rfl

/-- What the outer loop does with a finished value, by the inner loop's verdict. -/
def cont (utf8 : Bytes → Bool) : Deliv → Nat → Nat → R Val
  | .done v, _, _ => fun r => .ok (v, r)
  | .more st, fuel, owed => fun r => if owed = 0 then .error .panic else loop utf8 fuel st (owed - 1) r
  | .panic, _, _ => fun _ => .error .panic

theorem loop_value {utf8 fuel st owed r v r'}
    (h : readOne utf8 st.length owed r = .ok (.value v, r')) :
    loop utf8 (fuel + 1) st owed r = cont utf8 (deliver v st) fuel owed r' := by
  simp only [loop, h]
  cases deliver v st <;> rfl

theorem loop_opened {utf8 fuel st owed r n r'}
    (h : readOne utf8 st.length owed r = .ok (.opened n, r')) :
    loop utf8 (fuel + 1) st owed r = loop utf8 fuel (⟨[], n⟩ :: st) (owed + (n - 1)) r' := by
  simp only [loop, h]

attribute [local simp] u32_w32 u8_w8 i64_w64 f32_w32

/-- Every scalar arm of `readOne` reads back exactly what `encV` wrote. -/
theorem readOne_scalar (utf8 I : Bytes → Bool) (depth owed : Nat) (v : Val) (bs rest : Bytes)
    (h : encV I v = .ok bs) (hw : WFs utf8 v) (hl : ∀ xs, v ≠ .list xs) :
    readOne utf8 depth owed (bs ++ rest) = .ok (.value v, rest) := by
  cases v with
  | list xs => exact absurd rfl (hl xs)
  | null => simp [encV] at h; subst h; simp [readOne, T_NULL]
  | bool b =>
    simp [encV] at h; subst h
    cases b <;> simp [readOne, T_NULL, T_BOOL]
  | int x => simp [encV] at h; subst h; simp [readOne, T_NULL, T_BOOL, T_INT64]
  | float x =>
    simp [encV] at h; subst h; simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE]
  | str s =>
    simp [encV] at h; subst h
    simp only [WFs] at hw
    have hr : rString utf8 (w64 (s.length + 1) ++ (s ++ 0 :: rest)) = .ok (s, rest) := by
      simpa [wString] using rString_wString utf8 s rest hw.1 hw.2
    split <;>
      simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, wString, hr]
  | map _ => simp [encV] at h
  | node _ => simp [encV] at h
  | rel _ => simp [encV] at h
  | path _ => simp [encV] at h
  | vecf32 xs =>
    simp only [encV] at h; split at h
    · rename_i hlt
      simp at h; subst h
      have hr := readN_f32s xs rest
      have hg : guardCount xs.length 4 (f32s xs ++ rest) = .ok (xs.length, f32s xs ++ rest) := by
        simp [guardCount, f32s_length]; omega
      simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP,
        T_POINT, T_VECTOR_F32, hlt, hg, hr]
    · cases h
  | point a b =>
    simp [encV] at h; subst h
    simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP, T_POINT]
  | datetime x =>
    simp [encV] at h; subst h
    simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP,
      T_POINT, T_VECTOR_F32, T_DATETIME]
  | date x =>
    simp [encV] at h; subst h
    simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP,
      T_POINT, T_VECTOR_F32, T_DATETIME, T_DATE]
  | time x =>
    simp [encV] at h; subst h
    simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP,
      T_POINT, T_VECTOR_F32, T_DATETIME, T_DATE, T_TIME]
  | duration x =>
    simp [encV] at h; subst h
    simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, T_MAP,
      T_POINT, T_VECTOR_F32, T_DATETIME, T_DATE, T_TIME, T_DURATION]

/-- The list arm: an empty list is a value; a non-empty one opens a frame of
exactly its length and leaves the elements unread. The guard passes because the
children's bytes (`b`) and the `owed` siblings' bytes (in `rest`) are disjoint. -/
theorem readOne_list (utf8 : Bytes → Bool) (depth owed : Nat) (xs : List Val) (b rest : Bytes)
    (hd : depth < MAX_VALUE_NESTING)
    (hlt : xs.length < 2 ^ 32) (hb : 4 * xs.length ≤ b.length) (hr : 4 * owed ≤ rest.length) :
    readOne utf8 depth owed (w32 T_ARRAY ++ w32 xs.length ++ b ++ rest) =
      if xs.length = 0 then .ok (.value (.list []), b ++ rest)
      else .ok (.opened xs.length, b ++ rest) := by
  have hg : guardCount (xs.length + owed) MIN_VALUE_BYTES (b ++ rest) =
      .ok (xs.length + owed, b ++ rest) := by
    simp [guardCount, MIN_VALUE_BYTES]; omega
  simp only [List.append_assoc]
  simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, hlt, hg,
    Nat.not_le.mpr hd]
  split <;> rfl

/-- **#4471: the depth cap.** An array tag read inside `MAX_VALUE_NESTING` open
frames is refused with `TooDeep`, before its count is read, whatever follows. -/
theorem readOne_tooDeep (utf8 : Bytes → Bool) (depth owed : Nat) (rest : Bytes)
    (hd : MAX_VALUE_NESTING ≤ depth) :
    readOne utf8 depth owed (w32 T_ARRAY ++ rest) = .error .tooDeep := by
  simp [readOne, T_NULL, T_BOOL, T_INT64, T_DOUBLE, T_STRING, T_ISTRING, T_ARRAY, hd, fail]

theorem scalar_step (utf8 I : Bytes → Bool) (v : Val) (bs : Bytes) (h : encV I v = .ok bs)
    (hw : WFs utf8 v) (hl : ∀ xs, v ≠ .list xs) (fuel : Nat) (st : List Frame) (owed : Nat)
    (rest : Bytes) (hf : cnt v ≤ fuel) :
    loop utf8 fuel st owed (bs ++ rest) = cont utf8 (deliver v st) (fuel - cnt v) owed rest := by
  have hc : cnt v = 1 := by cases v <;> simp [cnt] <;> exact absurd rfl (hl _)
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  rw [loop_value (readOne_scalar utf8 I st.length owed v bs rest h hw hl), hc]
  rfl

theorem encL_nil {I : Bytes → Bool} {b : Bytes} (h : encL I [] = .ok b) : b = [] := by
  simp [encL] at h; exact h

theorem encL_cons {I : Bytes → Bool} {x : Val} {xs : List Val} {b : Bytes}
    (h : encL I (x :: xs) = .ok b) :
    ∃ a b', encV I x = .ok a ∧ encL I xs = .ok b' ∧ b = a ++ b' := by
  simp only [encL] at h
  split at h
  · cases h
  · rename_i a ha
    split at h
    · cases h
    · rename_i b' hb; cases h; exact ⟨a, b', ha, hb, rfl⟩

theorem encV_list {I : Bytes → Bool} {xs : List Val} {bs : Bytes} (h : encV I (.list xs) = .ok bs) :
    xs.length < 2 ^ 32 ∧ ∃ b, encL I xs = .ok b ∧ bs = w32 T_ARRAY ++ w32 xs.length ++ b := by
  simp only [encV] at h
  split at h
  · rename_i hlt
    split at h
    · rename_i b hb; cases h; exact ⟨hlt, b, hb, rfl⟩
    · cases h
  · cases h

mutual
/-- **The value roundtrip, generalised over whatever the decoder is in the
middle of.** Decoding `encV v` on top of any stack of open frames, with `owed`
siblings still to come in `rest`, consumes exactly those bytes and hands exactly
`v` to the innermost frame. -/
theorem loop_enc (utf8 I : Bytes → Bool) : ∀ (v : Val) (bs : Bytes), encV I v = .ok bs →
    WFs utf8 v → ∀ (fuel : Nat) (st : List Frame) (owed : Nat) (rest : Bytes), cnt v ≤ fuel →
    4 * owed ≤ rest.length → st.length + lvl v ≤ MAX_VALUE_NESTING →
    loop utf8 fuel st owed (bs ++ rest) = cont utf8 (deliver v st) (fuel - cnt v) owed rest
  | .list xs, bs, h, hw, fuel, st, owed, rest, hf, ho, hd => by
    obtain ⟨hlt, b, hb, rfl⟩ := encV_list h
    have hlen := (encL_len I xs b hb).2
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by simp [cnt] at hf; omega⟩
    simp only [lvl] at hd
    have hr := readOne_list utf8 st.length owed xs b rest (by omega) hlt hlen ho
    cases xs with
    | nil =>
      simp only [List.length_nil, ite_true] at hr ⊢
      rw [loop_value hr, encL_nil hb]
      simp [cnt, cntL]
    | cons x xs' =>
      simp only [List.length_cons, Nat.add_one_ne_zero, ite_false] at hr ⊢
      rw [loop_opened hr]
      have := loopL_enc utf8 I (x :: xs') b hb hw (by simp) [] f st owed rest
        (by simp only [cnt] at hf; omega) ho (by omega)
      simp only [List.length_cons] at this
      rw [this]
      simp only [List.nil_append, cnt]
      congr 1
      omega
  | .null, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .bool _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .int _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .float _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .str _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .map _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .node _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .rel _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .path _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .vecf32 _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .point _ _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .datetime _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .date _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .time _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf
  | .duration _, bs, h, hw, fuel, st, owed, rest, hf, _, _ =>
    scalar_step utf8 I _ bs h hw (by intro _ h; cases h) fuel st owed rest hf

/-- The frame half: the children of a non-empty list, read on top of the frame
that is waiting for them (which owes `xs.length - 1` beyond the one being read),
close that frame into exactly the list. -/
theorem loopL_enc (utf8 I : Bytes → Bool) : ∀ (xs : List Val) (bs : Bytes), encL I xs = .ok bs →
    WFsL utf8 xs → xs ≠ [] → ∀ (items : List Val) (fuel : Nat) (st : List Frame) (owed : Nat)
    (rest : Bytes), cntL xs ≤ fuel → 4 * owed ≤ rest.length →
    st.length + 1 + lvlL xs ≤ MAX_VALUE_NESTING →
    loop utf8 fuel (⟨items, xs.length⟩ :: st) (owed + (xs.length - 1)) (bs ++ rest) =
      cont utf8 (deliver (.list (items ++ xs)) st) (fuel - cntL xs) owed rest
  | [], _, _, _, hne, _, _, _, _, _, _, _, _ => absurd rfl hne
  | x :: xs', bs, h, hw, _, items, fuel, st, owed, rest, hf, ho, hd => by
    obtain ⟨a, b', ha, hb', rfl⟩ := encL_cons h
    simp only [WFsL] at hw
    simp only [cntL] at hf
    simp only [lvlL] at hd
    have hb'l := (encL_len I xs' b' hb').2
    rw [List.append_assoc, List.length_cons, Nat.add_sub_cancel,
      loop_enc utf8 I x a ha hw.1 fuel _ (owed + xs'.length) (b' ++ rest) (by omega)
        (by simp only [List.length_append]; omega) (by simp only [List.length_cons]; omega)]
    simp only [deliver, Nat.add_one_ne_zero, ite_false, Nat.add_sub_cancel]
    cases xs' with
    | nil =>
      rw [encL_nil hb']
      simp [cntL]
    | cons y ys =>
      simp only [List.length_cons, Nat.zero_lt_succ, ite_true, cont, gt_iff_lt]
      simp only [show ¬(owed + (ys.length + 1) = 0) by omega, ↓reduceIte]
      have := loopL_enc utf8 I (y :: ys) b' hb' hw.2 (by simp) (items ++ [x]) (fuel - cnt x) st
        owed rest (by simp only [cntL] at hf ⊢; omega) ho (by omega)
      simp only [List.length_cons, Nat.add_sub_cancel] at this
      rw [show owed + (ys.length + 1) - 1 = owed + ys.length by omega, this]
      simp only [List.append_assoc, List.singleton_append, cntL]
      congr 1
      omega
end

/-- **`read(write(v)) = v`**, for every value `encV` accepts: the decoder
consumes exactly the encoding, returns exactly `v` — bit-for-bit, since every
float is its bit pattern — and leaves `rest` untouched, so the next field
parses from the right offset. Still true with the whole-stack guard: an honest
encoding always has the bytes every open frame owes. Since #4471 `WF` includes
`lvl v ≤ MAX_VALUE_NESTING`: a deeper list is refused (`nest_decodes_iff`), and no
primary builds one (`check_nesting`, proofs/core `FalkorCore.Nest`). -/
theorem decodeV_encV (utf8 I : Bytes → Bool) (v : Val) (bs rest : Bytes)
    (h : encV I v = .ok bs) (hw : WF utf8 v) :
    decodeV utf8 (bs ++ rest) = .ok (v, rest) := by
  have hl := encV_len I v bs h
  unfold decodeV
  rw [loop_enc utf8 I v bs h hw.1 _ [] 0 rest (by simp; omega) (by simp) (by simpa using hw.2)]
  simp [deliver, cont]

/-! ## Hostile input: no panic, no over-read, the fuel never runs out -/

theorem readN_consumes (m : R α) (hm : Consumes m) : ∀ n, Consumes (readN n m)
  | 0 => pure_consumes _
  | n + 1 => bind_consumes hm (fun _ => bind_consumes (readN_consumes m hm n)
      (fun _ => pure_consumes _))

theorem readN_noPanic (m : R α) (hm : NoPanic m) : ∀ n, NoPanic (readN n m)
  | 0 => pure_noPanic _
  | n + 1 => bind_noPanic hm (fun _ => bind_noPanic (readN_noPanic m hm n)
      (fun _ => pure_noPanic _))

theorem f32_consumes : Consumes f32 := bind_consumes (rdU_consumes 4) (fun _ => pure_consumes _)
theorem i64_consumes : Consumes i64 := bind_consumes (rdU_consumes 8) (fun _ => pure_consumes _)
theorem f32_noPanic : NoPanic f32 := bind_noPanic (rdU_noPanic 4) (fun _ => pure_noPanic _)
theorem i64_noPanic : NoPanic i64 := bind_noPanic (rdU_noPanic 8) (fun _ => pure_noPanic _)

/-- Everything after `read_one`'s tag, as one function of the tag. -/
def readBody (utf8 : Bytes → Bool) (depth owed t : Nat) : R Step :=
  if t = T_NULL then pure (.value .null)
  else if t = T_BOOL then do let b ← u8; pure (.value (.bool (b ≠ 0)))
  else if t = T_INT64 then do let x ← i64; pure (.value (.int x))
  else if t = T_DOUBLE then do let x ← i64; pure (.value (.float x))
  else if t = T_STRING ∨ t = T_ISTRING then do
    let s ← rString utf8; pure (.value (.str s))
  else if t = T_ARRAY then
    if MAX_VALUE_NESTING ≤ depth then fail .tooDeep else do
    let n ← u32
    let _ ← guardCount (n + owed) MIN_VALUE_BYTES
    if n = 0 then pure (.value (.list []))
    else pure (.opened n)
  else if t = T_MAP then fail (.badValueType T_MAP)
  else if t = T_POINT then do
    let la ← f32; let lo ← f32; pure (.value (.point la lo))
  else if t = T_VECTOR_F32 then do
    let n ← u32
    let n ← guardCount n 4
    let xs ← readN n f32
    pure (.value (.vecf32 xs))
  else if t = T_DATETIME then do let x ← i64; pure (.value (.datetime x))
  else if t = T_DATE then do let x ← i64; pure (.value (.date x))
  else if t = T_TIME then do let x ← i64; pure (.value (.time x))
  else if t = T_DURATION then do let x ← i64; pure (.value (.duration x))
  else fail (.badValueType t)

theorem readOne_eq (utf8 : Bytes → Bool) (depth owed : Nat) :
    readOne utf8 depth owed = (u32 >>= readBody utf8 depth owed) := rfl

/-- The three hostile-input properties at once: only consumes a prefix, never
panics, never reports running out of fuel (the reader has no fuel of its own). -/
def Good (m : R α) : Prop :=
  Consumes m ∧ NoPanic m ∧ ∀ r, m r ≠ .error .outOfFuel

theorem good_pure (a : α) : Good (pure a : R α) := ⟨pure_consumes a, pure_noPanic a, by simp⟩
theorem good_fail {e : DErr} (h1 : e ≠ .panic) (h2 : e ≠ .outOfFuel) : Good (fail e : R α) :=
  ⟨fail_consumes e, fail_noPanic h1, by simp [h2]⟩
theorem good_bind {m : R α} {f : α → R β} (hm : Good m) (hf : ∀ a, Good (f a)) :
    Good (m >>= f) := by
  refine ⟨bind_consumes hm.1 (fun a => (hf a).1), bind_noPanic hm.2.1 (fun a => (hf a).2.1), ?_⟩
  intro r; simp only [bind_apply]; split
  · rename_i e he; intro h; cases h; exact hm.2.2 r he
  · exact (hf _).2.2 _
theorem good_ite {c : Prop} [Decidable c] {m₁ m₂ : R α} (h₁ : Good m₁) (h₂ : Good m₂) :
    Good (if c then m₁ else m₂) := by split <;> assumption
theorem good_take (n : Nat) : Good (take n) :=
  ⟨take_consumes n, take_noPanic n, by intro r; unfold take; split <;> simp⟩
theorem good_rdU (k : Nat) : Good (rdU k) := good_bind (good_take k) (fun _ => good_pure _)
theorem good_guard (c m : Nat) : Good (guardCount c m) :=
  ⟨guardCount_consumes c m, guardCount_noPanic c m, by
    intro r; unfold guardCount; split <;> simp⟩
theorem good_rString (utf8 : Bytes → Bool) : Good (rString utf8) := by
  unfold rString
  refine good_bind (good_rdU 8) (fun len => good_ite (good_fail (by decide) (by decide)) ?_)
  refine good_bind (good_take _) (fun raw => good_ite (good_fail (by decide) (by decide)) ?_)
  exact good_ite (good_pure _) (good_fail (by decide) (by decide))
theorem good_readN {m : R α} (hm : Good m) : ∀ n, Good (readN n m)
  | 0 => good_pure _
  | n + 1 => good_bind hm (fun _ => good_bind (good_readN hm n) (fun _ => good_pure _))
theorem good_f32 : Good f32 := good_bind (good_rdU 4) (fun _ => good_pure _)
theorem good_i64 : Good i64 := good_bind (good_rdU 8) (fun _ => good_pure _)

theorem good_readBody (utf8 : Bytes → Bool) (depth owed t : Nat) : Good (readBody utf8 depth owed t) := by
  have gv : ∀ {α} (m : R α) (k : α → Val), Good m → Good (m >>= fun x => pure (Step.value (k x))) :=
    fun m k hm => good_bind hm (fun _ => good_pure _)
  unfold readBody
  refine good_ite (good_pure _) (good_ite (gv _ _ (good_rdU 1)) (good_ite (gv _ _ good_i64)
    (good_ite (gv _ _ good_i64) (good_ite (gv _ _ (good_rString utf8)) (good_ite ?_
    (good_ite (good_fail (by decide) (by decide)) (good_ite ?_ (good_ite ?_
    (good_ite (gv _ _ good_i64) (good_ite (gv _ _ good_i64) (good_ite (gv _ _ good_i64)
    (good_ite (gv _ _ good_i64) (good_fail (by intro h; cases h) (by intro h; cases h))))))))))))))
  · exact good_ite (good_fail (by decide) (by decide)) (good_bind (good_rdU 4)
      (fun _ => good_bind (good_guard _ _) (fun _ => good_ite (good_pure _) (good_pure _))))
  · exact good_bind good_f32 (fun _ => good_bind good_f32 (fun _ => good_pure _))
  · exact good_bind (good_rdU 4) (fun _ => good_bind (good_guard _ _)
      (fun _ => good_bind (good_readN good_f32 _) (fun _ => good_pure _)))

theorem good_readOne (utf8 : Bytes → Bool) (depth owed : Nat) : Good (readOne utf8 depth owed) := by
  rw [readOne_eq]; exact good_bind (good_rdU 4) (good_readBody utf8 depth owed)

/-- `read_one` consumes at least its 4-byte tag, and only ever a prefix. -/
theorem readOne_progress {utf8 : Bytes → Bool} {depth owed : Nat} {r : Bytes} {s : Step} {r' : Bytes}
    (h : readOne utf8 depth owed r = .ok (s, r')) : ∃ pre, r = pre ++ r' ∧ 4 ≤ pre.length := by
  rw [readOne_eq] at h
  simp only [bind_apply, u32, rdU, take] at h
  by_cases hl : r.length < 4
  · simp [hl] at h
  · simp only [hl, ite_false, pure_apply] at h
    obtain ⟨p, hp⟩ := (good_readBody utf8 depth owed _).1 _ _ _ h
    refine ⟨r.take 4 ++ p, ?_, ?_⟩
    · rw [List.append_assoc, ← hp, List.take_append_drop]
    · simp; omega

/-- Where `readBody` can end: a `Step.opened n` only ever comes from the array
arm, after `guard_count` has accepted `n` together with the `owed` siblings. -/
def OpenedOk (owed : Nat) (s : Step) (r' : Bytes) : Prop :=
  ∀ n, s = .opened n → 1 ≤ n ∧ 4 * (n + owed) ≤ r'.length

def Ends (owed : Nat) (m : R Step) : Prop := ∀ r s r', m r = .ok (s, r') → OpenedOk owed s r'

theorem ends_value {α} (owed : Nat) (m : R α) (k : α → Val) :
    Ends owed (m >>= fun x => pure (Step.value (k x))) := by
  intro r s r' h; simp only [bind_apply] at h; split at h
  · cases h
  · simp at h; intro n hn; rw [← h.1] at hn; cases hn
theorem ends_fail (owed : Nat) (e : DErr) : Ends owed (fail e) := by intro r s r' h; cases h
theorem ends_pure_value (owed : Nat) (v : Val) : Ends owed (pure (Step.value v)) := by
  intro r s r' h; cases h; intro n hn; cases hn
theorem ends_ite {owed : Nat} {c : Prop} [Decidable c] {m₁ m₂ : R Step} (h₁ : Ends owed m₁)
    (h₂ : Ends owed m₂) : Ends owed (if c then m₁ else m₂) := by split <;> assumption
theorem ends_array (owed : Nat) :
    Ends owed (do let n ← u32; let _ ← guardCount (n + owed) MIN_VALUE_BYTES
                  if n = 0 then pure (Step.value (.list [])) else pure (Step.opened n)) := by
  intro r s r' h
  simp only [bind_apply] at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i c r2 hg
      obtain ⟨_, rfl, hb⟩ := guardCount_bound hg
      split at h
      · cases h; intro n hn; cases hn
      · cases h; intro n hn; cases hn; simp [MIN_VALUE_BYTES] at hb; constructor <;> omega

theorem ends_readBody (utf8 : Bytes → Bool) (depth owed t : Nat) :
    Ends owed (readBody utf8 depth owed t) := by
  unfold readBody
  refine ends_ite (ends_pure_value _ _) (ends_ite (ends_value _ _ _) (ends_ite (ends_value _ _ _)
    (ends_ite (ends_value _ _ _) (ends_ite (ends_value _ _ _) (ends_ite (ends_ite (ends_fail _ _) (ends_array _))
    (ends_ite (ends_fail _ _) (ends_ite ?_ (ends_ite ?_
    (ends_ite (ends_value _ _ _) (ends_ite (ends_value _ _ _) (ends_ite (ends_value _ _ _)
    (ends_ite (ends_value _ _ _) (ends_fail _ _)))))))))))))
  · intro r s r' h
    simp only [bind_apply] at h
    split at h
    · cases h
    · split at h
      · cases h
      · simp at h; intro n hn; rw [← h.1] at hn; cases hn
  · intro r s r' h
    simp only [bind_apply] at h
    split at h
    · cases h
    · split at h
      · cases h
      · split at h
        · cases h
        · simp at h; intro n hn; rw [← h.1] at hn; cases hn

/-- A frame is only opened for a count that is non-zero and that the bytes
still unread could hold at four bytes per child *together with* the `owed`
siblings: this is the bound on each `ThinVec::with_capacity(n)` (`value.rs`). -/
theorem readOne_opened_bound {utf8 : Bytes → Bool} {depth owed : Nat} {r : Bytes} {n : Nat}
    {r' : Bytes} (h : readOne utf8 depth owed r = .ok (.opened n, r')) :
    1 ≤ n ∧ 4 * (n + owed) ≤ r'.length := by
  rw [readOne_eq] at h
  simp only [bind_apply] at h
  split at h
  · cases h
  · exact ends_readBody utf8 depth owed _ _ _ _ h n rfl

/-- Every open frame is waiting on at least one child. -/
def FramesOk (st : List Frame) : Prop := ∀ f ∈ st, 1 ≤ f.left

/-- The inner loop never underflows `left`, and when it hands back a stack that
still waits (`.more`), exactly one owed child has just been supplied: that is
why `owed -= 1` there never underflows. -/
theorem deliver_ok : ∀ (v : Val) (st : List Frame), FramesOk st →
    deliver v st ≠ .panic ∧ ∀ st', deliver v st = .more st' → FramesOk st' ∧ owedOf st' + 1 = owedOf st
  | v, [], _ => by simp [deliver]
  | v, f :: st, h => by
    have hf : 1 ≤ f.left := h f (by simp)
    have hst : FramesOk st := fun g hg => h g (by simp [hg])
    simp only [deliver]
    rw [ite_eq_right (by omega)]
    split
    · rename_i hgt
      refine ⟨by simp, ?_⟩
      intro st' he; cases he
      refine ⟨?_, ?_⟩
      · intro g hg; simp at hg
        rcases hg with rfl | hg
        · simp; omega
        · exact hst g hg
      · simp only [owedOf, List.map_cons, List.sum_cons]; omega
    · rename_i hle
      obtain ⟨h1, h2⟩ := deliver_ok _ st hst
      refine ⟨h1, fun st' he => ?_⟩
      obtain ⟨h3, h4⟩ := h2 st' he
      refine ⟨h3, ?_⟩
      simp only [owedOf, List.map_cons, List.sum_cons] at h4 ⊢
      omega

/-- **The decoder never panics**, on any input whatsoever — neither the
`*left -= 1` of `value.rs`, which would underflow on a frame of zero, nor
the `owed -= 1` (`value.rs`): `owed` is always `owedOf` the stack. -/
theorem loop_noPanic (utf8 : Bytes → Bool) :
    ∀ fuel st owed r, FramesOk st → owed = owedOf st → loop utf8 fuel st owed r ≠ .error .panic
  | 0, _, _, _, _, _ => by simp [loop]
  | fuel + 1, st, owed, r, hst, ho => by
    simp only [loop]
    split
    · rename_i e he; intro h; cases h; exact (good_readOne utf8 _ owed).2.1 r he
    · rename_i n r' hr
      have hn := (readOne_opened_bound hr).1
      apply loop_noPanic utf8 fuel _ _ r'
      · intro f hf; simp at hf
        rcases hf with rfl | hf
        · exact hn
        · exact hst f hf
      · simp only [owedOf, List.map_cons, List.sum_cons] at ho ⊢; omega
    · rename_i v r' _
      obtain ⟨hp, hm⟩ := deliver_ok v st hst
      split
      · simp
      · rename_i st' hd
        obtain ⟨h1, h2⟩ := hm st' hd
        simp only [show ¬(owed = 0) by omega, ↓reduceIte]
        exact loop_noPanic utf8 fuel st' _ r' h1 (by omega)
      · rename_i hd; exact absurd hd hp

/-- **The fuel is never what stops the decoder**: four bytes per turn, so
`remaining / 4 + 1` turns always suffice. -/
theorem loop_fuel_enough (utf8 : Bytes → Bool) :
    ∀ fuel st owed r, r.length < 4 * fuel → loop utf8 fuel st owed r ≠ .error .outOfFuel
  | 0, _, _, r, h => by simp at h
  | fuel + 1, st, owed, r, h => by
    simp only [loop]
    split
    · rename_i e he; intro hh; cases hh; exact (good_readOne utf8 _ owed).2.2 r he
    · rename_i n r' hr
      obtain ⟨p, rfl, hp⟩ := readOne_progress hr
      exact loop_fuel_enough utf8 fuel _ _ r' (by simp at h; omega)
    · rename_i v r' hr
      obtain ⟨p, rfl, hp⟩ := readOne_progress hr
      split
      · simp
      · rename_i st' _
        split
        · simp
        · exact loop_fuel_enough utf8 fuel st' _ r' (by simp at h; omega)
      · simp

/-- `loop` only consumes. -/
theorem loop_consumes (utf8 : Bytes → Bool) :
    ∀ fuel st owed r v r', loop utf8 fuel st owed r = .ok (v, r') → ∃ pre, r = pre ++ r'
  | 0, _, _, _, _, _, h => by simp [loop] at h
  | fuel + 1, st, owed, r, v, r', h => by
    simp only [loop] at h
    split at h
    · cases h
    · rename_i n r1 hr
      obtain ⟨p, rfl, _⟩ := readOne_progress hr
      obtain ⟨q, rfl⟩ := loop_consumes utf8 fuel _ _ _ _ _ h
      exact ⟨p ++ q, by simp⟩
    · rename_i w r1 hr
      obtain ⟨p, rfl, _⟩ := readOne_progress hr
      split at h
      · cases h; exact ⟨p, rfl⟩
      · split at h
        · cases h
        · obtain ⟨q, rfl⟩ := loop_consumes utf8 fuel _ _ _ _ _ h
          exact ⟨p ++ q, by simp⟩
      · cases h

/-- **`Value::decode` on hostile bytes**: whatever `r` is, it neither panics nor
over-reads, and the modelling fuel is never the reason it stops. -/
theorem decodeV_safe (utf8 : Bytes → Bool) (r : Bytes) :
    decodeV utf8 r ≠ .error .panic ∧ decodeV utf8 r ≠ .error .outOfFuel ∧
    ∀ v r', decodeV utf8 r = .ok (v, r') → ∃ pre, r = pre ++ r' :=
  ⟨loop_noPanic utf8 _ [] 0 r (by simp [FramesOk]) (by simp [owedOf]),
   loop_fuel_enough utf8 _ [] 0 r (by omega),
   fun v r' h => loop_consumes utf8 _ [] 0 r v r' h⟩

/-! ## What the primary can hand the encoder -/

-- `pending::is_valid_property` (`graph/src/runtime/pending.rs`).
mutual
def propValid (allowNull : Bool) : Val → Bool
  | .null => allowNull
  | .bool _ | .int _ | .float _ | .str _ | .point _ _ | .vecf32 _
  | .datetime _ | .date _ | .time _ | .duration _ => true
  | .list xs => propValidL xs
  | _ => false
def propValidL : List Val → Bool
  | [] => true
  | v :: vs => propValid false v && propValidL vs
end

-- Container lengths fit the `u32` counts (`value.rs`, `value.rs`).
mutual
def Fits : Val → Prop
  | .list xs => xs.length < 2 ^ 32 ∧ FitsL xs
  | .vecf32 xs => xs.length < 2 ^ 32
  | _ => True
def FitsL : List Val → Prop
  | [] => True
  | v :: vs => Fits v ∧ FitsL vs
end

mutual
/-- A property value the engine accepts never reaches the `panic!` of
`value.rs`: maps, nodes, edges and paths are refused where the value is
stored, which is the only reason that arm is unreachable. -/
theorem encV_total (I : Bytes → Bool) : ∀ (v : Val) (a : Bool), propValid a v = true → Fits v →
    ∃ bs, encV I v = .ok bs
  | .null, _, _, _ => ⟨_, rfl⟩
  | .bool _, _, _, _ => ⟨_, rfl⟩
  | .int _, _, _, _ => ⟨_, rfl⟩
  | .float _, _, _, _ => ⟨_, rfl⟩
  | .str _, _, _, _ => ⟨_, rfl⟩
  | .point _ _, _, _, _ => ⟨_, rfl⟩
  | .datetime _, _, _, _ => ⟨_, rfl⟩
  | .date _, _, _, _ => ⟨_, rfl⟩
  | .time _, _, _, _ => ⟨_, rfl⟩
  | .duration _, _, _, _ => ⟨_, rfl⟩
  | .vecf32 xs, _, _, hf => by simp only [Fits] at hf; simp [encV, hf]
  | .map _, _, h, _ => by simp [propValid] at h
  | .node _, _, h, _ => by simp [propValid] at h
  | .rel _, _, h, _ => by simp [propValid] at h
  | .path _, _, h, _ => by simp [propValid] at h
  | .list xs, _, h, hf => by
    simp only [propValid] at h
    simp only [Fits] at hf
    obtain ⟨b, hb⟩ := encL_total I xs h hf.2
    exact ⟨w32 T_ARRAY ++ w32 xs.length ++ b, by simp [encV, hf.1, hb]⟩
theorem encL_total (I : Bytes → Bool) : ∀ (xs : List Val), propValidL xs = true → FitsL xs →
    ∃ bs, encL I xs = .ok bs
  | [], _, _ => ⟨[], rfl⟩
  | v :: vs, h, hf => by
    simp only [propValidL, Bool.and_eq_true] at h
    simp only [FitsL] at hf
    obtain ⟨a, ha⟩ := encV_total I v false h.1 hf.1
    obtain ⟨b, hb⟩ := encL_total I vs h.2 hf.2
    exact ⟨a ++ b, by simp [encL, ha, hb]⟩
end

/-! ## Depth and allocation on hostile input -/

/-- `[[[…[null]…]]]`, `d` deep. -/
def nest : Nat → Val
  | 0 => .null
  | d + 1 => .list [nest d]

theorem encV_nest (I : Bytes → Bool) : ∀ d, encV I (nest d) =
    .ok ((List.replicate d (w32 T_ARRAY ++ w32 1)).flatten ++ w32 T_NULL)
  | 0 => rfl
  | d + 1 => by
    simp only [nest, encV, List.length_singleton, encL, encV_nest I d]
    simp [List.replicate_succ]

theorem nest_wfs (utf8 : Bytes → Bool) : ∀ d, WFs utf8 (nest d)
  | 0 => trivial
  | d + 1 => by simp only [nest, WFs, WFsL]; exact ⟨nest_wfs utf8 d, trivial⟩

theorem lvl_nest : ∀ d, lvl (nest d) = d
  | 0 => rfl
  | d + 1 => by simp [nest, lvl, lvlL, lvl_nest d]

/-- `nest d` encodes to `8d + 4` bytes. -/
theorem nest_bytes_length : ∀ d,
    ((List.replicate d (w32 T_ARRAY ++ w32 1)).flatten ++ w32 T_NULL).length = 8 * d + 4
  | 0 => rfl
  | d + 1 => by
    have := nest_bytes_length d
    simp only [List.replicate_succ, List.flatten_cons, List.length_append] at this ⊢
    simp only [w32, le_length] at this ⊢
    omega

/-- `nest j`'s encoding read on top of `st`, which already holds `st.length` open
frames: if the two together pass the cap, the array that crosses it is refused. -/
theorem loop_nest_deep (utf8 : Bytes → Bool) : ∀ (j fuel : Nat) (st : List Frame),
    MAX_VALUE_NESTING < st.length + j → st.length ≤ MAX_VALUE_NESTING → j < fuel →
    loop utf8 fuel st 0 ((List.replicate j (w32 T_ARRAY ++ w32 1)).flatten ++ w32 T_NULL) =
      .error .tooDeep
  | 0, _, _, h1, h2, _ => by omega
  | j + 1, fuel, st, h1, h2, h3 => by
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
    simp only [List.replicate_succ, List.flatten_cons, List.append_assoc]
    by_cases hs : MAX_VALUE_NESTING ≤ st.length
    · simp only [loop, readOne_tooDeep utf8 st.length 0 _ hs]
    · have hl := nest_bytes_length j
      have hr := readOne_list utf8 st.length 0 [Val.null]
        ((List.replicate j (w32 T_ARRAY ++ w32 1)).flatten ++ w32 T_NULL) [] (by omega)
        (by decide) (by simp only [List.length_singleton]; omega) (by simp)
      simp only [List.length_singleton, List.append_nil, List.append_assoc, Nat.one_ne_zero,
        ite_false] at hr
      rw [loop_opened hr]
      exact loop_nest_deep utf8 j f _ (by simp only [List.length_cons]; omega)
        (by simp only [List.length_cons]; omega) (by omega)

/-- **The depth cap is exact** (#4471): `nest d`, `d` lists around a NULL, decodes
from its `8d + 4` bytes exactly when `d ≤ MAX_VALUE_NESTING`, and is refused with
`TooDeep` otherwise. Before #4471 every depth decoded (and dropping the result
recursed `d` deep). -/
theorem nest_decodes_iff (utf8 : Bytes → Bool) (d : Nat) :
    decodeV utf8 ((List.replicate d (w32 T_ARRAY ++ w32 1)).flatten ++ w32 T_NULL) =
      if d ≤ MAX_VALUE_NESTING then .ok (nest d, []) else .error .tooDeep := by
  split
  · rename_i hd
    have := decodeV_encV utf8 (fun _ => false) (nest d) _ [] (encV_nest _ d)
      ⟨nest_wfs utf8 d, by rw [lvl_nest]; exact hd⟩
    simpa using this
  · rename_i hd
    unfold decodeV
    exact loop_nest_deep utf8 d _ [] (by simp; omega) (by simp)
      (by rw [nest_bytes_length]; omega)

/-- The capacities `loop` asks for, turn by turn: `n` for every
`Frame::List` it pushes (`ThinVec::with_capacity(n)`, `value.rs`). A
mirror of `loop` that records instead of building. -/
def capTrace (utf8 : Bytes → Bool) : Nat → List Frame → Nat → Bytes → List Nat
  | 0, _, _, _ => []
  | fuel + 1, st, owed, r =>
    match readOne utf8 st.length owed r with
    | .error _ => []
    | .ok (.opened n, r') => n :: capTrace utf8 fuel (⟨[], n⟩ :: st) (owed + (n - 1)) r'
    | .ok (.value v, r') =>
      match deliver v st with
      | .more st' => if owed = 0 then [] else capTrace utf8 fuel st' (owed - 1) r'
      | _ => []

/-- **The reservations are linear in the input.** Whatever the bytes, the
capacities one decode reserves sum to at most a quarter of what is left once the
`owed` siblings are set aside: each claim is checked against the bytes no
ancestor has already claimed. -/
theorem capTrace_linear (utf8 : Bytes → Bool) :
    ∀ fuel st owed r, 4 * (capTrace utf8 fuel st owed r).sum ≤ r.length - 4 * owed
  | 0, _, _, _ => by simp [capTrace]
  | fuel + 1, st, owed, r => by
    simp only [capTrace]
    split
    · simp
    · rename_i n r' hr
      obtain ⟨hn, hb⟩ := readOne_opened_bound hr
      obtain ⟨p, rfl, hp⟩ := readOne_progress hr
      have ih := capTrace_linear utf8 fuel (⟨[], n⟩ :: st) (owed + (n - 1)) r'
      simp only [List.sum_cons, List.length_append]
      omega
    · rename_i v r' hr
      obtain ⟨p, rfl, hp⟩ := readOne_progress hr
      split
      · rename_i st' _
        split
        · simp
        · have ih := capTrace_linear utf8 fuel st' (owed - 1) r'
          simp only [List.length_append]
          omega
      · simp

/-- From the start of a value: at most `remaining / 4` elements reserved in all. -/
theorem decode_reserves_linear (utf8 : Bytes → Bool) (r : Bytes) :
    4 * (capTrace utf8 (r.length + 1) [] 0 r).sum ≤ r.length := by
  have := capTrace_linear utf8 (r.length + 1) [] 0 r
  omega

/-- `k` nested arrays, each claiming as many children as the bytes after it
could hold at four bytes each — the most a per-level `guard_count` lets through
(the Rust test `nested_lists_cannot_each_claim_the_whole_remaining_buffer`). -/
def hostile (k : Nat) : Bytes :=
  (List.range k).flatMap fun i => w32 T_ARRAY ++ w32 (2 * (k - i - 1))

#guard (hostile 100).length = 800

/-! ### On main: refused at the second level -/

def hostileCaps (k : Nat) : Nat := (capTrace (fun _ => true) (8 * k + 1) [] 0 (hostile k)).sum

/-- The first level's claim passes; the second level's children and the first
level's remaining siblings cannot both fit, so it is refused up front. -/
theorem hostile_refused_second_level :
    capTrace (fun _ => true) 81 [] 0 (hostile 10) = [18] ∧
    (match decodeV (fun _ => true) (hostile 10) with
     | .error e => e == .implausible 33 64 | .ok _ => false) = true := by
  decide

#guard capTrace (fun _ => true) 8001 [] 0 (hostile 1000) = [1998]
-- `ImplausibleCount` with 16 bytes consumed, as the Rust test asserts.
#guard match decodeV (fun _ => true) (hostile 1000) with
  | .error (.implausible _ rem) => rem == 8000 - 16 | _ => false

-- Bit-exact floats: NaN payloads and signed zero go through untouched, because
-- a float *is* its bit pattern on this wire.
def floatBack (bits : Nat) : Option Nat :=
  match decodeV (fun _ => true) (w32 T_DOUBLE ++ w64 bits) with
  | .ok (.float b, []) => some b.toNat
  | _ => none

#guard floatBack 0x7ff4000000000001 = some 0x7ff4000000000001  -- signalling NaN, payload 1
#guard floatBack 0xfff8000000000000 = some 0xfff8000000000000  -- negative quiet NaN
#guard floatBack 0x8000000000000000 = some 0x8000000000000000  -- -0.0

/-- The empty string is always written `T_STRING` (2048), even if the pool oracle claims it is
interned; a non-empty interned string is written `T_INTERN | T_STRING` (526336). -/
theorem encV_empty_string_plain (interned : Bytes → Bool) :
    encV interned (.str []) = .ok (w32 T_STRING ++ wString []) := by
  simp [encV]

theorem encV_interned_nonempty :
    encV (fun _ => true) (.str [97]) = .ok (w32 T_ISTRING ++ wString [97]) := by
  simp [encV]

end FalkorCodec
