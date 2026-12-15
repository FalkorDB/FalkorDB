import RedisLayer.RoundTrip
/-!
# `StreamReader` and `is_tagged_restore_payload` (`src/serializers/buffered_io.rs`, #4120)

`GRAPH.RESTORE` takes two payload layouts: the tagged one a Rust master writes (`VecWriter`,
`vecWrite`), read by `BufferedReader::from_slice`, and C's untagged stream layout
(`SerializerIO_FromStream`, `Stream_Write*`): every integer and double as 8 raw
little-endian bytes, every buffer as an 8-byte length then its bytes. `vec_load_graph`
picks the reader with `is_tagged_restore_payload`.

`pos` is folded into `rest = data[pos..]` as in `BufferedIO`. `usize::try_from(u64)` in
`read_buffer` cannot fail on the 64-bit targets FalkorDB builds for, so it is the identity.
-/
namespace RedisLayer.BufferedIO.Stream
open RedisLayer.BufferedIO

-- RUST src/serializers/buffered_io.rs `StreamReader::take` [PROVEN] Stream.take (checked_add + bound, else Err): take_append, take_ne_crash
-- RUST src/serializers/buffered_io.rs `StreamReader::take_array` [PROVEN] Stream.take 8: take_append, take_ne_crash
/-- `StreamReader::take`: `pos + n` checked against the payload, else `Err`. -/
def take (n : Nat) (r : Bytes) : Res (Bytes × Bytes) :=
  if n ≤ r.length then .ok (r.take n, r.drop n) else .err

-- RUST src/serializers/buffered_io.rs `<StreamReader as Reader>::read_unsigned` [PROVEN] Stream.readS .u: stream_roundtrip, readS_ne_crash
-- RUST src/serializers/buffered_io.rs `<StreamReader as Reader>::read_signed` [PROVEN] Stream.readS .s: stream_roundtrip, readS_ne_crash
-- RUST src/serializers/buffered_io.rs `<StreamReader as Reader>::read_double` [PROVEN] Stream.readS .d: stream_roundtrip, readS_ne_crash
-- RUST src/serializers/buffered_io.rs `<StreamReader as Reader>::read_buffer` [PROVEN] Stream.readS .buf (8-byte length, then take len): stream_roundtrip, readS_ne_crash, stream_cut_vecWrite_err
/-- `read_unsigned` / `read_signed` / `read_double` (`take_array` = `take 8`) and
`read_buffer`; the `W` argument only says which. -/
def readS : W → Bytes → Res (W × Bytes)
  | .u _, r => (take 8 r).bind fun (b, r) => .ok (.u (fromLE b), r)
  | .s _, r => (take 8 r).bind fun (b, r) => .ok (.s (ofU (fromLE b)), r)
  | .d _, r => (take 8 r).bind fun (b, r) => .ok (.d (fromLE b), r)
  | .buf _, r => (take 8 r).bind fun (lb, r) =>
      (take (fromLE lb) r).bind fun (ds, r) => .ok (.buf ds, r)

-- RUST src/serializers/buffered_io.rs `StreamReader::new` [PROVEN] Stream.readSeqS starts at pos 0 (rest = data): stream_roundtrip, stream_no_crash
def readSeqS : List W → Bytes → Res (List W × Bytes)
  | [], r => .ok ([], r)
  | x :: xs, r => (readS x r).bind fun (y, r) =>
      (readSeqS xs r).bind fun (ys, r) => .ok (y :: ys, r)

/-- C's `Stream_Write*` for one value (no tag). -/
def sRecord : W → Bytes
  | .u n => le 8 n
  | .s i => le 8 (toU i)
  | .d b => le 8 b
  | .buf ds => le 8 ds.length ++ ds

def streamWrite (xs : List W) : Bytes := (xs.map sRecord).flatten

theorem take_append (n : Nat) (a T : Bytes) (h : a.length = n) :
    take n (a ++ T) = .ok (a, T) := by
  subst h; simp [take]

/-- The stream reader reads back what C's stream writer wrote. -/
theorem stream_roundtrip (xs : List W) (hok : ∀ x ∈ xs, x.ok) (T : Bytes) : readSeqS xs (streamWrite xs ++ T) = .ok (xs, T) := by
  induction xs with
  | nil => simp [streamWrite, readSeqS]
  | cons x xs ih =>
    have hx : x.ok := hok x (by simp)
    have ih' := ih (fun y hy => hok y (by simp [hy]))
    simp only [streamWrite, List.map_cons, List.flatten_cons, List.append_assoc] at ih' ⊢
    cases x with
    | u n =>
      simp only [readSeqS, readS, sRecord,
        take_append 8 _ _ (le_length 8 n), Res.bind, ih', fromLE_le 8 n hx]
    | s i =>
      simp only [readSeqS, readS, sRecord,
        take_append 8 _ _ (le_length 8 _), Res.bind, ih', fromLE_le 8 _ (toU_lt i hx),
        ofU_toU i hx]
    | d b =>
      simp only [readSeqS, readS, sRecord,
        take_append 8 _ _ (le_length 8 b), Res.bind, ih', fromLE_le 8 b hx]
    | buf ds =>
      simp only [readSeqS, readS, sRecord, List.append_assoc,
        take_append 8 _ _ (le_length 8 _), Res.bind, fromLE_le 8 _ hx,
        take_append ds.length ds _ rfl, ih']

theorem bind_ne_crash {α β} (r : Res α) (hr : r ≠ .crash) (f : α → Res β)
    (hf : ∀ a, f a ≠ .crash) : r.bind f ≠ .crash := by
  cases r <;> simp_all [Res.bind]

theorem take_ne_crash (n : Nat) (r : Bytes) : take n r ≠ .crash := by
  unfold take; split <;> simp

theorem readS_ne_crash (x : W) (r : Bytes) : readS x r ≠ .crash := by
  have h1 : ∀ (g : Bytes × Bytes → W × Bytes) (r : Bytes),
      ((take 8 r).bind fun p => .ok (g p)) ≠ .crash :=
    fun g r => bind_ne_crash _ (take_ne_crash _ _) _ (fun _ => by simp)
  cases x with
  | u _ => exact h1 (fun p => (.u (fromLE p.1), p.2)) r
  | s _ => exact h1 (fun p => (.s (ofU (fromLE p.1)), p.2)) r
  | d _ => exact h1 (fun p => (.d (fromLE p.1), p.2)) r
  | buf _ =>
    exact bind_ne_crash _ (take_ne_crash _ _) _
      (fun _ => bind_ne_crash _ (take_ne_crash _ _) _ (fun _ => by simp))

/-- Bounds-checked: no input makes the stream reader crash. -/
theorem stream_no_crash (xs : List W) (r : Bytes) : readSeqS xs r ≠ .crash := by
  induction xs generalizing r with
  | nil => simp [readSeqS]
  | cons x xs ih =>
    simp only [readSeqS]
    exact bind_ne_crash _ (readS_ne_crash x r) _
      (fun p => bind_ne_crash _ (ih p.2) _ (fun _ => by simp))

-- RUST src/serializers/buffered_io.rs `is_tagged_restore_payload` [PROVEN] Stream.isTagged: isTagged_vecWrite (every Rust payload is tagged), isTagged_stream (a C payload is not, when its name length is not a multiple of 256 or the name starts with a non-NUL byte), isTagged_stream_nul_name, stream_cut_vecWrite_err
/-- `is_tagged_restore_payload`: a `TYPE_BYTES` byte, then an 8-byte length that fits in
what follows it. -/
def isTagged : Bytes → Bool
  | [] => false
  | t :: rest => t == TYPE_BYTES && decide (8 ≤ rest.length)
      && decide (fromLE (rest.take 8) ≤ rest.length - 8)

/-- Every payload a Rust master writes (`vec_save_graph`: the graph name first, as a buffer)
is read as tagged, so `vec_load_graph` reads it with `from_slice` as before #4120, and
`vec_roundtrip` (and graph_persist `load_encode`) still apply. -/
theorem isTagged_vecWrite (name : Bytes) (xs : List W) (hn : name.length < 256 ^ 8) :
    isTagged (vecWrite (.buf name :: xs)) = true := by
  rw [vecWrite_cons]
  simp only [record, List.cons_append, isTagged, List.append_assoc]
  have h8 : (le 8 name.length ++ (name ++ vecWrite xs)).take 8 = le 8 name.length := by
    simp
  rw [h8, fromLE_le 8 _ hn]
  simp [TYPE_BYTES]

theorem fromLE_append (a b : Bytes) : fromLE (a ++ b) = fromLE a + 256 ^ a.length * fromLE b := by
  induction a with
  | nil => simp [fromLE]
  | cons x a ih => simp [fromLE, ih, Nat.pow_succ]; rw [Nat.mul_add]; simp [Nat.mul_assoc, Nat.mul_comm]; omega

/-- A C stream payload (`streamWrite`, the graph name first) is never taken for the tagged
layout when its name length is not a multiple of 256, or its name does not start with a NUL
byte and the whole payload is under 2^56 bytes. -/
theorem isTagged_stream (name : Bytes) (xs : List W) (hn : name.length < 256 ^ 8)
    (h : name.length % 256 ≠ 0 ∨
      (∃ c cs, name = c :: cs ∧ c ≠ 0) ∧ (streamWrite (.buf name :: xs)).length ≤ 256 ^ 7) :
    isTagged (streamWrite (.buf name :: xs)) = false := by
  have hle : le 8 name.length = name.length % 256 :: le 7 (name.length / 256) := rfl
  have hs : streamWrite (.buf name :: xs)
      = name.length % 256 :: (le 7 (name.length / 256) ++ (name ++ streamWrite xs)) := by
    simp [streamWrite, sRecord, hle]
  rw [hs]
  have hunf : ∀ t rest, isTagged (t :: rest) = (t == TYPE_BYTES && decide (8 ≤ rest.length)
      && decide (fromLE (rest.take 8) ≤ rest.length - 8)) := fun _ _ => rfl
  rw [hunf]
  by_cases h0 : name.length % 256 = 0
  · rcases h with h | ⟨⟨c, cs, hc, hc0⟩, hlen⟩
    · exact absurd h0 h
    rw [hs] at hlen
    have hk : (le 7 (name.length / 256) ++ (name ++ streamWrite xs)).take 8
        = le 7 (name.length / 256) ++ [c] := by
      rw [List.take_append, le_length, List.take_of_length_le (by simp)]
      subst hc; simp
    rw [hk, fromLE_append]
    simp only [le_length, fromLE, Nat.mul_zero, Nat.add_zero]
    simp only [List.length_cons, List.length_append, le_length] at hlen
    have : c ≥ 1 := Nat.pos_of_ne_zero hc0
    have : 256 ^ 7 * c ≥ 256 ^ 7 := Nat.le_mul_of_pos_right _ this
    simp only [List.length_append, le_length, Bool.and_eq_false_iff, decide_eq_false_iff_not]
    right; omega
  · simp [h0, TYPE_BYTES]

/-- The one stream payload the check misreads: a name of 255 bytes plus C's NUL terminator
(256) that starts with a NUL byte reads as a tagged 1-byte buffer. The tagged reader then
meets a byte that is not a tag and refuses the payload (an error, not a wrong graph). -/
theorem isTagged_stream_nul_name (cs : Bytes) (hcs : cs.length = 254) :
    isTagged (streamWrite [.buf (0 :: cs ++ [0])]) = true := by
  have hl : (0 :: cs ++ [0]).length = 256 := by simp [hcs]
  simp only [streamWrite, List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil,
    List.append_nil, sRecord, hl]
  simp [le, isTagged, fromLE, TYPE_BYTES, hcs]

theorem le_succ_of_lt (k n : Nat) (h : n < 256 ^ k) : le (k + 1) n = le k n ++ [0] := by
  induction k generalizing n with
  | zero => simp at h; subst h; rfl
  | succ k ih =>
    have : n / 256 < 256 ^ k := by rw [Nat.pow_succ] at h; omega
    show n % 256 :: le (k + 1) (n / 256) = n % 256 :: le k (n / 256) ++ [0]
    rw [ih _ this]; rfl

/-- **A cut Rust payload is refused by the stream reader too.** `vec_load_graph` reads a
payload `is_tagged_restore_payload` rejects with `StreamReader`. Every prefix of a
`vec_save_graph` payload (the graph name first, a non-empty buffer: C strings keep their NUL)
that the check rejects is cut inside the name, and the stream reader's first read (the name
as a buffer) is then an `Err`: it reads the tag and seven length bytes as a length of
`256 * name.length`, which the bytes left cannot hold. Together with `isTagged_vecWrite` and
`from_slice_past_end_err`, a `GRAPH.RESTORE` of any cut Rust payload is an error. -/
theorem stream_cut_vecWrite_err (name : Bytes) (xs : List W) (hn1 : 1 ≤ name.length)
    (hn : name.length < 256 ^ 7) (p s : Bytes) (hp : p ++ s = vecWrite (.buf name :: xs))
    (ht : isTagged p = false) (b : Bytes) : readS (.buf b) p = .err := by
  have hfull : vecWrite (.buf name :: xs)
      = 0 :: (le 7 name.length ++ (0 :: (name ++ vecWrite xs))) := by
    rw [vecWrite_cons]
    simp [record, TYPE_BYTES, le_succ_of_lt 7 _ hn]
  rw [hfull] at hp
  by_cases h8 : 8 ≤ p.length
  · obtain ⟨rest, rfl⟩ : ∃ rest, p = 0 :: rest := by
      cases p with
      | nil => simp at h8
      | cons c rest => simp at hp; exact ⟨rest, by rw [hp.1]⟩
    simp only [List.cons_append, List.cons.injEq, true_and] at hp
    have htk : (0 :: rest).take 8 = 0 :: le 7 name.length := by
      have := congrArg (List.take 7) hp
      rw [List.take_append_of_le_length (by simp at h8; omega)] at this
      rw [show (8 : Nat) = 7 + 1 from rfl, List.take_succ_cons, this,
        List.take_append_of_le_length (by simp), List.take_of_length_le (by simp)]
    have hdr : (0 :: rest).drop 8 = rest.drop 7 := rfl
    have hfl : fromLE (0 :: le 7 name.length) = 256 * name.length := by
      simp [fromLE, fromLE_le 7 _ hn]
    have hcut : rest.length - 7 < 256 * name.length := by
      by_cases hr : 8 ≤ rest.length
      · have hk : rest.take 8 = le 8 name.length := by
          have := congrArg (List.take 8) hp
          rw [List.take_append_of_le_length hr] at this
          rw [this, le_succ_of_lt 7 _ hn, List.take_append]
          simp [List.take_of_length_le]
        have hn8 : name.length < 256 ^ 8 := Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by decide))
        simp only [isTagged, hk, fromLE_le 8 _ hn8, TYPE_BYTES] at ht
        simp [hr] at ht
        omega
      · omega
    simp only [readS, take, h8, ite_true, htk, Res.bind, hdr, hfl, List.length_drop]
    simp only [List.length_cons] at h8
    have hc : ¬(256 * name.length ≤ rest.length - 7) := by omega
    simp only [hc, ite_false]
  · simp [readS, take, h8, Res.bind]

end RedisLayer.BufferedIO.Stream
