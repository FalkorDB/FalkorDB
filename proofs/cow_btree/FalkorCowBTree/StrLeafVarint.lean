
/-!
# The string page, part 1: byte strings and varints (`str_leaf.rs`, #3738)

* `Bytes` is a Rust `&[u8]`: a `List Nat` whose entries are `< 256` (`ByteOK`).
* `lexLt` is the order Rust's `<` gives `&[u8]` (a prefix sorts first); `TupLt` is the tuple order
  `(string, doc)` the tree sorts by.
* `putVarint` / `varintLen` / `getVarint` are `put_varint` / `varint_len` / `get_varint`.
  A Rust read is `blob[*pos]` with `pos` an index; here a read is on the *stream* `blob.drop pos`
  and returns the unread rest (so `pos` is `blob.length - rest.length`). An out-of-bounds read,
  a Rust panic, is `none`.

Not modelled: `get_varint` on a corrupt page whose 10th byte carries more than one payload bit
(`u64 << 63` truncates there). Everything below is about bytes `put_varint` wrote.
-/

namespace StrLeaf

abbrev Bytes := List Nat

def ByteOK (s : Bytes) : Prop := ∀ b ∈ s, b < 256

/-- Lexicographic `<` on byte strings: Rust's `Ord for [u8]`. -/
def lexLt : Bytes → Bytes → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => if a < b then true else if a = b then lexLt as bs else false

theorem lexLt_irrefl : ∀ a : Bytes, lexLt a a = false
  | [] => rfl
  | x :: xs => by simp [lexLt, lexLt_irrefl xs]

theorem lexLt_asymm : ∀ a b : Bytes, lexLt a b = true → lexLt b a = false
  | [], [], h => by simp [lexLt] at h
  | [], _ :: _, _ => rfl
  | _ :: _, [], h => by simp [lexLt] at h
  | x :: xs, y :: ys, h => by
    simp only [lexLt] at h ⊢
    by_cases hxy : x < y
    · have : ¬ y < x := by omega
      have : y ≠ x := by omega
      simp [*]
    · by_cases he : x = y
      · subst he; simp at h ⊢; exact lexLt_asymm xs ys h
      · simp [hxy, he] at h

theorem lexLt_trans : ∀ a b c : Bytes, lexLt a b = true → lexLt b c = true → lexLt a c = true
  | [], [], _, h, _ => by simp [lexLt] at h
  | [], _ :: _, [], _, h => by simp [lexLt] at h
  | [], _ :: _, _ :: _, _, _ => rfl
  | _ :: _, [], _, h, _ => by simp [lexLt] at h
  | _ :: _, _ :: _, [], _, h => by simp [lexLt] at h
  | x :: xs, y :: ys, z :: zs, h1, h2 => by
    simp only [lexLt] at h1 h2 ⊢
    by_cases hxy : x < y
    · by_cases hyz : y < z
      · have : x < z := by omega
        simp [this]
      · by_cases he : y = z
        · subst he; simp [hxy]
        · simp [hyz, he] at h2
    · by_cases he : x = y
      · subst he
        simp at h1
        by_cases hyz : x < z
        · simp [hyz]
        · by_cases he2 : x = z
          · subst he2; simp at h2; simp [lexLt_trans xs ys zs h1 h2]
          · simp [hyz, he2] at h2
      · simp [hxy, he] at h1

theorem lexLt_total : ∀ a b : Bytes, a ≠ b → lexLt a b = true ∨ lexLt b a = true
  | [], [], h => absurd rfl h
  | [], _ :: _, _ => Or.inl rfl
  | _ :: _, [], _ => Or.inr rfl
  | x :: xs, y :: ys, h => by
    simp only [lexLt]
    by_cases hxy : x < y
    · simp [hxy]
    · by_cases he : x = y
      · subst he
        have : xs ≠ ys := fun e => by rw [e] at h; exact h rfl
        simpa using lexLt_total xs ys this
      · have : y < x := by omega
        simp [this]

/-- `(string, doc)`: a tuple of a page. -/
abbrev Tup := Bytes × Nat

/-- The tuple order: string first, then doc. -/
def TupLt (a b : Tup) : Prop := lexLt a.1 b.1 = true ∨ (a.1 = b.1 ∧ a.2 < b.2)

theorem TupLt_irrefl (a : Tup) : ¬ TupLt a a := by
  rintro (h | ⟨_, h⟩)
  · simp [lexLt_irrefl] at h
  · omega

theorem TupLt_trans {a b c : Tup} (h1 : TupLt a b) (h2 : TupLt b c) : TupLt a c := by
  rcases h1 with h1 | ⟨e1, d1⟩ <;> rcases h2 with h2 | ⟨e2, d2⟩
  · exact Or.inl (lexLt_trans _ _ _ h1 h2)
  · exact Or.inl (e2 ▸ h1)
  · exact Or.inl (e1 ▸ h2)
  · exact Or.inr ⟨e1.trans e2, by omega⟩

/-- A list of tuples sorted and distinct (`Page::build`'s input contract). -/
def SS (l : List Tup) : Prop := l.Pairwise TupLt

/-! ## `put_varint`, `varint_len`, `get_varint` -/

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `put_varint` [PROVEN] putVarint: getVarint_put, putVarint_byteOK, putVarint_length_le, putVarint_le_ten (StrLeafVarint)
/-- `put_varint`: 7 bits a byte, low first, high bit set on all but the last. -/
def putVarint (v : Nat) : List Nat :=
  if v < 128 then [v] else (v % 128 + 128) :: putVarint (v / 128)
termination_by v
decreasing_by omega

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `varint_len` [PROVEN] varintLen: varintLen_eq, varintLen_le_iff (StrLeafVarint)
/-- `varint_len`: `(64 - (v | 1).leading_zeros()).div_ceil(7)`. `64 - lz(x)` is the bit length of
    `x`, here `Nat.log2 x + 1`. -/
def varintLen (v : Nat) : Nat := ((Nat.log2 (v ||| 1) + 1) + 6) / 7

/-- `get_varint` on a stream: payload of byte `b` shifted by `sh`; a byte `< 0x80` ends it. -/
def getAux (sh acc : Nat) : List Nat → Option (Nat × List Nat)
  | [] => none
  | b :: s =>
    let acc' := acc + (b % 128) * 2 ^ sh
    if b < 128 then some (acc', s) else getAux (sh + 7) acc' s

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `get_varint` [PROVEN] getVarint: getVarint_put (round trip), rdV_put (StrLeafVarint, StrLeafFormat)
def getVarint (s : List Nat) : Option (Nat × List Nat) := getAux 0 0 s

theorem getAux_put (v : Nat) : ∀ (sh acc : Nat) (s : List Nat),
    getAux sh acc (putVarint v ++ s) = some (acc + v * 2 ^ sh, s) := by
  induction v using Nat.strongRecOn with
  | ind v ih =>
    intro sh acc s
    rw [putVarint]
    by_cases hv : v < 128
    · simp [hv, getAux, Nat.mod_eq_of_lt hv]
    · simp only [hv, ↓reduceIte, List.cons_append, getAux]
      have h1 : ¬ (v % 128 + 128 < 128) := by omega
      simp only [h1, ↓reduceIte]
      have : (v % 128 + 128) % 128 = v % 128 := by omega
      rw [this, ih (v / 128) (by omega)]
      congr 1
      have hd : v = v % 128 + 128 * (v / 128) := by omega
      rw [Nat.pow_add]
      have h2 : (2:Nat) ^ 7 = 128 := by decide
      rw [h2]
      generalize v % 128 = r at hd ⊢
      generalize v / 128 = q at hd ⊢
      subst hd
      generalize 2 ^ sh = A
      have e : q * (A * 128) = (128 * q) * A := by
        rw [Nat.mul_comm A 128, ← Nat.mul_assoc, Nat.mul_comm q 128]
      congr 1
      rw [Nat.add_mul r (128 * q) A, e, Nat.add_assoc]

/-- **`get_varint ∘ put_varint = id`**, and `get_varint` leaves the stream right after the varint. -/
theorem getVarint_put (v : Nat) (s : List Nat) : getVarint (putVarint v ++ s) = some (v, s) := by
  simp [getVarint, getAux_put]

theorem putVarint_ne_nil (v : Nat) : putVarint v ≠ [] := by
  rw [putVarint]; split <;> simp

theorem putVarint_byteOK (v : Nat) : ByteOK (putVarint v) := by
  induction v using Nat.strongRecOn with
  | ind v ih =>
    rw [putVarint]
    split
    · intro b hb; simp at hb; omega
    · intro b hb
      simp only [List.mem_cons] at hb
      rcases hb with rfl | hb
      · omega
      · exact ih (v / 128) (by omega) b hb

/-- Every byte of a varint but the last has its high bit set; the last does not. -/
theorem putVarint_len_pos (v : Nat) : 0 < (putVarint v).length := by
  rw [putVarint]; split <;> simp

theorem putVarint_length (v : Nat) : (putVarint v).length = if v < 128 then 1 else 1 + (putVarint (v / 128)).length := by
  rw [putVarint]
  by_cases h : v < 128 <;> simp [h] <;> omega

theorem putVarint_length_le (k v : Nat) : v < 2 ^ (7 * (k + 1)) → (putVarint v).length ≤ k + 1 := by
  induction k generalizing v with
  | zero =>
    intro h
    have : v < 128 := by simpa using h
    rw [putVarint_length]; simp [this]
  | succ k ih =>
    intro h
    rw [putVarint_length]
    split
    · omega
    · have := ih (v / 128) (by
        rw [Nat.mul_succ, Nat.pow_add] at h
        have : (2:Nat) ^ 7 = 128 := by decide
        rw [this] at h
        omega)
      omega

/-- A varint of a `u64` is at most 10 bytes. -/
theorem putVarint_le_ten (v : Nat) (h : v < 2 ^ 64) : (putVarint v).length ≤ 10 :=
  putVarint_length_le 9 v (by omega)

theorem putVarint_len_le_iff (l v : Nat) (hl : 1 ≤ l) : (putVarint v).length ≤ l ↔ v < 2 ^ (7 * l) := by
  constructor
  · induction l generalizing v with
    | zero => omega
    | succ l ih =>
      intro h
      rw [putVarint_length] at h
      by_cases hv : v < 128
      · have : 2 ^ 7 ≤ 2 ^ (7 * (l + 1)) := Nat.pow_le_pow_right (by omega) (by omega)
        omega
      · simp only [hv, ↓reduceIte] at h
        have hl' : 1 ≤ l := by
          have := putVarint_len_pos (v / 128)
          omega
        have := ih (v / 128) hl' (by omega)
        rw [Nat.mul_succ, Nat.pow_add]
        have h7 : (2:Nat) ^ 7 = 128 := by decide
        rw [h7]
        omega
  · intro h
    have := putVarint_length_le (l - 1) v (by rw [show l - 1 + 1 = l by omega]; exact h)
    omega

theorem lor_one_lt (v m : Nat) (hm : 1 ≤ m) : (v ||| 1) < 2 ^ m ↔ v < 2 ^ m := by
  constructor
  · intro h; exact Nat.lt_of_le_of_lt Nat.left_le_or h
  · intro h
    exact Nat.or_lt_two_pow h (Nat.one_lt_two_pow (by omega))

theorem varintLen_le_iff (l v : Nat) (hl : 1 ≤ l) : varintLen v ≤ l ↔ v < 2 ^ (7 * l) := by
  have hx : (v ||| 1) ≠ 0 := by
    intro h
    have := Nat.right_le_or (n := v) (m := 1)
    omega
  unfold varintLen
  rw [← lor_one_lt v (7 * l) (by omega), ← Nat.log2_lt hx]
  omega

theorem varintLen_pos (v : Nat) : 1 ≤ varintLen v := by unfold varintLen; omega

/-- **`varint_len` is exactly the length of `put_varint`'s output**: no byte-count estimate. -/
theorem varintLen_eq (v : Nat) : varintLen v = (putVarint v).length := by
  have h1 := putVarint_len_pos v
  have h2 := varintLen_pos v
  by_cases h : varintLen v < (putVarint v).length
  · have := (varintLen_le_iff _ v h2).1 (Nat.le_refl _)
    have := (putVarint_len_le_iff (varintLen v) v h2).2 this
    omega
  · by_cases h' : (putVarint v).length < varintLen v
    · have := (putVarint_len_le_iff _ v h1).1 (Nat.le_refl _)
      have := (varintLen_le_iff (putVarint v).length v h1).2 this
      omega
    · omega

end StrLeaf
