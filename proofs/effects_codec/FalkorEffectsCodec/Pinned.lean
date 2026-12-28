import FalkorEffectsCodec.ModRs
import FalkorEffectsCodec.RecShape
import FalkorEffectsCodec.IdLink
/-!
# What mutation testing found unpinned

Mostly facts about the bytes themselves and about refusals, which a round-trip theorem cannot see
because the writer and the reader move together.
-/
namespace FalkorCodec.Pinned
open FalkorCodec

/-! ### The value tags are the `SIType` bits -/

/-- The type tags on the wire are the bits `serialization.rs` gives each `SIType`. -/
theorem value_tags :
    [T_MAP, T_ARRAY, T_DATETIME, T_DATE, T_TIME, T_DURATION, T_STRING, T_BOOL, T_INT64,
      T_DOUBLE, T_NULL, T_POINT, T_VECTOR_F32, T_INTERN] =
    [2 ^ 0, 2 ^ 3, 2 ^ 5, 2 ^ 7, 2 ^ 8, 2 ^ 10, 2 ^ 11, 2 ^ 12, 2 ^ 13, 2 ^ 14, 2 ^ 15,
      2 ^ 17, 2 ^ 18, 2 ^ 19] := by decide

/-! ### `Reader` -/

/-- `Reader::f64` consumes exactly eight bytes and returns their little-endian bit pattern. -/
theorem f64_eight_bytes (r : Rd) (h : 8 ≤ r.remaining) :
    r.f64.map (fun p => (p.1.toNat, p.2.pos)) = .ok (unle (r.rest.take 8), r.pos + 8) := by
  have hlt : unle (r.rest.take 8) < 2 ^ 64 := by
    have h2 := unle_lt (r.rest.take 8)
    have hl : (r.rest.take 8).length = 8 := by
      rw [List.length_take, ← Rd.remaining_eq]; omega
    rwa [hl] at h2
  have hn : ¬ r.remaining < 8 := by omega
  simp only [Rd.f64, Rd.bits, Rd.takeArray, Rd.take, hn, ite_false, exc_map_ok, BitVec.toNat_ofNat]
  exact congrArg (fun x => Except.ok (x, r.pos + 8)) (Nat.mod_eq_of_lt hlt)

/-- `Reader::i64` consumes eight bytes and `Reader::f32` four. -/
theorem i64_f32_widths (r : Rd) :
    (8 ≤ r.remaining → r.i64.map (fun p => p.2.pos) = .ok (r.pos + 8)) ∧
    (4 ≤ r.remaining → r.f32.map (fun p => p.2.pos) = .ok (r.pos + 4)) := by
  constructor <;> intro h
  · have hn : ¬ r.remaining < 8 := by omega
    simp only [Rd.i64, Rd.bits, Rd.takeArray, Rd.take, hn, ite_false, exc_map_ok]
  · have hn : ¬ r.remaining < 4 := by omega
    simp only [Rd.f32, Rd.bits, Rd.takeArray, Rd.take, hn, ite_false, exc_map_ok]

/-- A `u8`, `u16` and `u64` field take 1, 2 and 8 little-endian bytes. -/
theorem uint_field_bytes :
    bU8.enc 1 = .ok [1] ∧ bU16.enc 1 = .ok [1, 0] ∧ bU64.enc 1 = .ok [1, 0, 0, 0, 0, 0, 0, 0] :=
  ⟨rfl, rfl, rfl⟩

/-! ### `open_payload`, `maybe_compress` -/

/-- A flags byte with any bit besides `FLAG_COMPRESSED` is refused. -/
theorem openPayload_unknown_flags (Z : Codec) (flags : UInt8) (rest : Bytes)
    (h : 2 ≤ flags.toNat) :
    openPayload Z (3 :: flags :: rest) = .error (.unknownFlags flags.toNat) := by
  have key : ∀ f : Fin 256, 2 ≤ f.val → f.val &&& 254 ≠ 0 := by decide +kernel
  have hne : flags.toNat &&& 254 ≠ 0 := key ⟨flags.toNat, flags.toNat_lt⟩ h
  simp [openPayload, u8_cons, EFFECTS_VERSION, KNOWN_FLAGS, FLAG_COMPRESSED, hne]

/-- When `maybe_compress` answers `false` it has not touched the buffer, so `false` never
hides a compressed payload. -/
theorem maybeCompress_false_unchanged (Z : Codec) (buf : Bytes) (m : Nat)
    (h : (maybeCompress Z buf m).2 = false) : (maybeCompress Z buf m).1 = buf := by
  revert h
  unfold maybeCompress
  split
  · simp
  split
  · simp
  split
  · simp
  split
  · simp
  split
  · simp
  split <;> simp

/-! ### `build` -/

/-- `build` returns the number of records it wrote when every one of them encodes. -/
theorem build_count {Rec} (enc : Rec → Except EErr Bytes) (recs : List Rec) (bss : List Bytes)
    (buf : Bytes) (hl : recs.length = bss.length)
    (h : ∀ i (h1 : i < recs.length) (h2 : i < bss.length), enc recs[i] = .ok bss[i]) :
    build enc recs buf = (buf ++ bss.flatten, .ok recs.length) := by
  unfold build
  rw [build_ok enc recs bss buf 0 hl h]
  simp

/-! ### `describe` -/

/-- Past sixteen records, the last line says how many were not shown. -/
theorem describe_more {E A} (flags : Nat) (recs : List (Except E A)) (hf : Fused recs)
    (h : 16 < nOk recs) :
    (describe flags true recs).getLast? = some (.more (nOk recs - 16)) := by
  have hn := (describeLoop_spec recs 0 false [] hf).1
  simp only [Nat.zero_add] at hn
  have h' : DESCRIBE_RECORD_LIMIT < nOk recs := h
  simp only [describe, Bool.not_true, Bool.false_eq_true, ite_false]
  generalize describeLoop recs 0 false [] = D at hn ⊢
  obtain ⟨dec, st, ls⟩ := D
  subst hn
  simp only [gt_iff_lt, h', ite_true]
  rw [← List.cons_append, List.getLast?_append]
  rfl

/-- The header says decoding stopped exactly when some record did not decode. -/
theorem describeLoop_stopped {E A} : ∀ (rs : List (Except E A)) (d : Nat) (st : Bool)
    (ls : List Line),
    (describeLoop rs d st ls).2.1 =
      (st || rs.any (fun r => match r with | .error _ => true | .ok _ => false))
  | [], _, st, _ => by simp [describeLoop]
  | .ok _ :: rs, d, st, ls => by
    simp only [describeLoop, List.any_cons, Bool.false_or]
    exact describeLoop_stopped rs _ _ _
  | .error _ :: rs, d, st, ls => by
    simp only [describeLoop, List.any_cons, Bool.true_or, Bool.or_true]
    rw [describeLoop_stopped rs]; simp

/-! ### The hex dump -/

theorem chunks32_get : ∀ (i : Nat) (buf c : Bytes),
    (chunks32 buf)[i]? = some c ↔ 32 * i < buf.length ∧ c = (buf.drop (32 * i)).take 32 := by
  intro i
  induction i with
  | zero =>
    intro buf c
    rw [chunks32]
    by_cases h : buf = []
    · simp [h]
    · have : 0 < buf.length := List.length_pos_iff.mpr h
      simp [h, this, eq_comm]
  | succ i ih =>
    intro buf c
    rw [chunks32]
    by_cases h : buf = []
    · simp [h]
    · simp only [h, dite_false, List.getElem?_cons_succ]
      rw [ih, List.drop_drop, List.length_drop, show 32 + 32 * i = 32 * (i + 1) by omega,
        show (32 * i < buf.length - 32) ↔ 32 * (i + 1) < buf.length by omega]

/-- A version-3 buffer is described by the v3 format; any other version is only named. -/
theorem describeTop_version (v3lines : Bytes → List Line) (v : UInt8) (rest : Bytes) :
    (v = 3 → ((describeTop v3lines (v :: rest)).drop 1).take (v3lines (v :: rest)).length
        = (v3lines (v :: rest)).map .v3) ∧
    (v ≠ 3 → (describeTop v3lines (v :: rest))[1]? = some (.unknownVersion v.toNat)) := by
  constructor
  · intro h
    subst h
    have h3 : (3 : UInt8).toNat = 3 := rfl
    simp [describeTop, h3]
  · intro h
    have h3 : v.toNat ≠ 3 := fun x => h (UInt8.toNat_inj.mp x)
    simp [describeTop, h3]

/-- The hex lines are exactly the 32-byte rows of the first 2048 bytes, each labelled with
the offset it starts at. -/
theorem describeTop_hex (v3lines : Bytes → List Line) (buf : Bytes) (o : Nat) (c : Bytes) :
    DLine.hex o c ∈ describeTop v3lines buf ↔
      ∃ i, i < 64 ∧ o = 32 * i ∧ o < buf.length ∧ c = (buf.drop o).take 32 := by
  have L : DESCRIBE_BYTE_LIMIT / DESCRIBE_BYTES_PER_LINE = 64 := rfl
  have key : DLine.hex o c ∈ ((chunks32 buf).take 64).zipIdx.map
        (fun p => DLine.hex (p.2 * DESCRIBE_BYTES_PER_LINE) p.1) ↔
      ∃ i, i < 64 ∧ o = 32 * i ∧ o < buf.length ∧ c = (buf.drop o).take 32 := by
    simp only [List.mem_map, Prod.exists, List.mem_zipIdx_iff_getElem?, DLine.hex.injEq,
      DESCRIBE_BYTES_PER_LINE]
    constructor
    · rintro ⟨d, i, hget, ho, rfl⟩
      rw [List.getElem?_take] at hget
      split at hget
      case isFalse => cases hget
      rename_i hi
      obtain ⟨h1, h2⟩ := (chunks32_get _ _ _).mp hget
      have : o = 32 * i := by omega
      subst this
      exact ⟨i, hi, rfl, h1, h2⟩
    · rintro ⟨i, hi, rfl, h1, h2⟩
      refine ⟨c, i, ?_, by omega, rfl⟩
      rw [List.getElem?_take, ite_eq_left hi]
      exact (chunks32_get _ _ _).mpr ⟨h1, h2⟩
  cases buf with
  | nil => simp [describeTop]
  | cons v rest =>
    rw [← key]
    simp only [describeTop, List.head?_cons, L]
    have hbody : DLine.hex o c ∉ (if v.toNat = 3 then (v3lines (v :: rest)).map DLine.v3
        else [DLine.unknownVersion v.toNat]) := by
      split <;> simp
    have htail : DLine.hex o c ∉ (if (v :: rest).length > DESCRIBE_BYTE_LIMIT then
        [DLine.moreBytes ((v :: rest).length - DESCRIBE_BYTE_LIMIT)] else []) := by
      split <;> simp
    simp only [List.mem_append, List.mem_singleton, hbody, htail, or_false, false_or,
      reduceCtorEq]

/-- A tail note appears exactly when more than 2048 bytes came in, and counts the rest. -/
theorem describeTop_moreBytes (v3lines : Bytes → List Line) (buf : Bytes) (n : Nat) :
    DLine.moreBytes n ∈ describeTop v3lines buf ↔ 2048 < buf.length ∧ n = buf.length - 2048 := by
  have L : DESCRIBE_BYTE_LIMIT = 2048 := rfl
  cases buf with
  | nil => simp [describeTop]
  | cons v rest =>
    simp only [describeTop, List.head?_cons, L]
    have hbody : DLine.moreBytes n ∉ (if v.toNat = 3 then (v3lines (v :: rest)).map DLine.v3
        else [DLine.unknownVersion v.toNat]) := by
      split <;> simp
    have hhex : ∀ (l : List (Bytes × Nat)), DLine.moreBytes n ∉ l.map
        (fun p => DLine.hex (p.2 * DESCRIBE_BYTES_PER_LINE) p.1) := by
      intro l; simp
    simp only [List.mem_append, List.mem_singleton, hbody, hhex, or_false, false_or,
      reduceCtorEq]
    generalize (v :: rest).length = len
    split <;> simp <;> omega

/-! ### `update_opcode` -/

/-- A node update is opcode 1 (`UPDATE_NODE`), an edge update opcode 2 (`UPDATE_EDGE`). -/
theorem updateOpcode_table : updateOpcode .node = 1 ∧ updateOpcode .rel = 2 := ⟨rfl, rfl⟩

/-! ### Counted blocks: what a count promises is checked before anything is allocated -/

theorem readItems_implausible {α} (k minEach : Nat) (A : R α) (n : Nat) (hn : n < 2 ^ (8 * k))
    (rest : Bytes) (h : rest.length < n * minEach) :
    readItems k minEach A (le k n ++ rest) = .error (.implausible n rest.length) := by
  simp only [readItems, bind_apply]
  rw [rdU_le hn]
  simp [guardCount, h]

/-- A label count the bytes left cannot hold, at 4 bytes a label, is refused. -/
theorem rLabelSet_implausible (n : Nat) (hn : n < 65536) (rest : Bytes)
    (h : rest.length < n * 4) :
    rLabelSet (w16 n ++ rest) = .error (.implausible n rest.length) := by
  simp only [rLabelSet, bind_apply]
  rw [u16_w16 (by omega)]
  simp [guardCount, h]

/-- An attribute-id count the bytes left cannot hold, at 2 bytes an id, is refused. -/
theorem rAttrIds_implausible (n : Nat) (hn : n < 65536) (rest : Bytes)
    (h : rest.length < n * 2) :
    rAttrIds (w16 n ++ rest) = .error (.implausible n rest.length) := by
  simp only [rAttrIds, bind_apply]
  rw [u16_w16 (by omega)]
  simp [guardCount, h]

/-- A constraint property takes at least 11 bytes; a count promising more is refused. -/
theorem bProps_implausible (utf8 : Bytes → Bool) (n : Nat) (hn : n < 256) (rest : Bytes)
    (h : rest.length < n * 11) :
    (bProps utf8).dec (le 1 n ++ rest) = .error (.implausible n rest.length) := by
  have hn' : n < 2 ^ (8 * 1) := by simpa using hn
  simp only [bProps, bItems]
  exact readItems_implausible 1 11 _ n hn' rest h

/-- A stopword takes at least 9 bytes behind a `u64` count. -/
theorem bStopwords_implausible (utf8 : Bytes → Bool) (n : Nat) (hn : n < 2 ^ (8 * 8))
    (rest : Bytes) (h : rest.length < n * 9) :
    (bStopwords utf8).dec (le 8 n ++ rest) = .error (.implausible n rest.length) := by
  simp only [bStopwords, bItems]
  exact readItems_implausible 8 9 _ n hn rest h

/-- Index fields are counted by a `u16`: none is two zero bytes, 65536 do not fit. -/
theorem bFields_count (utf8 : Bytes → Bool) :
    (bFields utf8).enc [] = .ok [0, 0] ∧
    ∀ xs, 65536 ≤ xs.length → (bFields utf8).enc xs = .error .blockCountTooLarge := by
  refine ⟨rfl, fun xs h => ?_⟩
  simp only [bFields, bItems]
  rw [ite_eq_right (by omega)]

/-- Constraint properties are counted by a `u8`: none is one zero byte, a 256th is a panic
and not a count that wraps to 0. -/
theorem bProps_count (utf8 : Bytes → Bool) :
    (bProps utf8).enc [] = .ok [0] ∧
    ∀ xs, 256 ≤ xs.length → (bProps utf8).enc xs = .error .panic := by
  refine ⟨rfl, fun xs h => ?_⟩
  simp only [bProps, bItems]
  rw [ite_eq_right (by omega)]

/-- The entity, constraint-type and status tags accept every value they encode. -/
theorem tag_blocks_ok (e : Entity) (c : CType) (s : CStatus) :
    bSchemaTag.ok e ∧ bEntityTag.ok e ∧ bCType.ok c ∧ bStatus.ok s :=
  ⟨trivial, trivial, trivial, trivial⟩

/-! ### Options -/

/-- An absent optional field is always encodable; a present one needs its value to be. -/
theorem bOpt_ok {α} (A : Blk α) (o : Option α) :
    (bOpt A).ok o ↔ ∀ x, o = some x → A.ok x := by
  cases o <;> simp [bOpt]

/-- A vector index must carry vector options and no other index may: a mismatch is refused. -/
theorem createIndex_options_mismatch (C : IdCodec) (utf8 I : Bytes → Bool) (st : Entity)
    (schemas : List Ref) (ft : Nat) (fields : List Ref) (opts : TextT × Option VecT)
    (hc : checkIndex ft schemas = .ok ()) (h : opts.2.isSome ≠ decide (ft / 16 % 2 = 1)) :
    encRecord C utf8 I (.createIndex st schemas ft fields opts)
      = .error .optionsFieldTypeMismatch := by
  have h' : (opts.2.isSome != hasVector ft) = true := bne_iff_ne.mpr h
  simp only [encRecord, hc, thenE, h', ite_true]

/-- The similarity name is matched ignoring case, from `A` to `Z`. -/
theorem simCanon_uppercase :
    simCanon [73, 80] = IP ∧ simCanon [67, 79, 83, 73, 78, 69] = COSINE ∧
    asciiLower 65 = 97 ∧ asciiLower 90 = 122 := by decide

/-- The three similarity names, as bytes. -/
theorem similarity_names :
    [IP, COSINE, EUCLIDEAN] = ["ip", "cosine", "euclidean"].map
      (fun s => s.toList.map (fun c => UInt8.ofNat c.toNat)) := by decide +kernel

end FalkorCodec.Pinned
