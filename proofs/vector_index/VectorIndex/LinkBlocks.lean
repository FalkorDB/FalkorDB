/-!
# Packed link blocks

A model of `graph/src/index/falkordb/vector/link_blocks.rs`: the links of 32 consecutive ids,
one row per id that has a record, back to back behind a table of row offsets.

* `storedOffset_header`: an offset packed into the header in front of the rows reads back.
* `offsets_fit`: 16-bit offsets reach the end of every block of an index with M up to 930,
  and not of a full one at 931.
* `links_spec`: a block that represents the lists `f` reads back `f`.
* `replaceRow_spec`: `replace_row`'s arithmetic turns a block that represents `f` into one that
  represents `f` with one slot changed, so every other list stays. A `Block` here is the rows
  behind the header; `splices_spec` is the same edit on the header and the rows together.
-/

namespace VectorIndex.LinkBlocks

/-! ## Offsets packed in words -/

/-- One word: offset `i` of `offsets` at bit `i * bits`, as the Rust fold ORs them. -/
def packWord (bits : Nat) : List Nat → Nat
  | [] => 0
  | offset :: rest => offset ||| (packWord bits rest <<< bits)

theorem packWord_shift (bits : Nat) (offset : Nat) (rest : List Nat) (h : offset < 2 ^ bits) :
    packWord bits (offset :: rest) >>> bits = packWord bits rest := by
  apply Nat.eq_of_testBit_eq
  intro i
  have : offset.testBit (bits + i) = false :=
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by omega) (by omega)))
  simp [packWord, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft, this]

theorem packWord_low (bits : Nat) (offset : Nat) (rest : List Nat) (h : offset < 2 ^ bits) :
    packWord bits (offset :: rest) % 2 ^ bits = offset := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < bits
  · simp [packWord, Nat.testBit_mod_two_pow, Nat.testBit_or, Nat.testBit_shiftLeft, hi,
      Nat.not_le.mpr hi]
  · have : offset.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by omega) (by omega)))
    simp [Nat.testBit_mod_two_pow, hi, this]

theorem readWord (bits : Nat) (offsets : List Nat) (h : ∀ o ∈ offsets, o < 2 ^ bits)
    (i : Nat) (hi : i < offsets.length) :
    (packWord bits offsets >>> (i * bits)) % 2 ^ bits = offsets[i] := by
  induction offsets generalizing i with
  | nil => simp at hi
  | cons offset rest ih =>
    have h0 : offset < 2 ^ bits := h offset (by simp)
    cases i with
    | zero => simpa using packWord_low bits offset rest h0
    | succ i =>
      have := ih (fun o ho => h o (by simp [ho])) i (by simpa using hi)
      rw [show (i + 1) * bits = bits + i * bits by rw [Nat.add_mul]; omega, Nat.shiftRight_add,
        packWord_shift bits offset rest h0]
      simpa using this

/-- `log2(bits of the link) - log2(bits of the offset)`: one word packs 2 to this many. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::log2_per_word` [PROVEN] log2PerWord_fills
def log2PerWord (log2Link log2Offset : Nat) : Nat := log2Link - log2Offset

/-- That many offsets fill the word. -/
theorem log2PerWord_fills (log2Link log2Offset : Nat) (h : log2Offset ≤ log2Link) :
    2 ^ log2PerWord log2Link log2Offset * 2 ^ log2Offset = 2 ^ log2Link := by
  rw [← Nat.pow_add, log2PerWord, Nat.sub_add_cancel h]

/-- The header words of `rows` rows. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::header_words` [PROVEN] headerWords_cover
def headerWords (log2Per rows : Nat) : Nat :=
  if rows = 0 then 0 else rows / 2 ^ log2Per + 1

/-- The header has a word for each of the `rows + 1` offsets. -/
theorem headerWords_cover (log2Per rows i : Nat) (hr : rows ≠ 0) (hi : i ≤ rows) :
    i / 2 ^ log2Per < headerWords log2Per rows := by
  simp only [headerWords, hr, ite_false]
  exact Nat.lt_succ_of_le (Nat.div_le_div_right hi)

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::header_word` [PROVEN] read_header
def headerWord (bits per : Nat) (offsets : List Nat) (word : Nat) : Nat :=
  packWord bits ((offsets.drop (word * per)).take per)

/-- Offset `i` read from its word. The Rust masks with `2 ^ bits - 1`. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::read` [PROVEN] read_header
def readOffset (bits per : Nat) (header : Nat → Nat) (i : Nat) : Nat :=
  (header (i / per) >>> (i % per * bits)) &&& (2 ^ bits - 1)

/-- Every offset below `2 ^ bits` reads back from the header words. -/
theorem read_header (bits per : Nat) (hper : 0 < per) (offsets : List Nat)
    (h : ∀ o ∈ offsets, o < 2 ^ bits) (i : Nat) (hi : i < offsets.length) :
    readOffset bits per (headerWord bits per offsets) i = offsets[i] := by
  have hmod := Nat.mod_lt i hper
  have hdiv := Nat.div_add_mod i per
  have hcomm : i / per * per = per * (i / per) := Nat.mul_comm ..
  have hlen : i % per < ((offsets.drop (i / per * per)).take per).length := by
    simp only [List.length_take, List.length_drop]
    omega
  rw [readOffset, headerWord, Nat.and_two_pow_sub_one_eq_mod,
    readWord bits _ (fun o ho => h o (List.mem_of_mem_drop (List.mem_of_mem_take ho))) _ hlen]
  simp only [List.getElem_take, List.getElem_drop]
  congr 1
  omega

/-- The words in front of a block's rows. -/
def header (bits log2Per rows : Nat) (offsets : List Nat) : List Nat :=
  (List.range (headerWords log2Per rows)).map (headerWord bits (2 ^ log2Per) offsets)

/-- `Block::offsets`: each of the `rows + 1` offsets, read from the front of the block's data.
    A block with no rows has no header, and its one offset is 0. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::offsets` [PROVEN] storedOffset_header
def storedOffset (bits log2Per rows : Nat) (data : List Nat) (i : Nat) : Nat :=
  if rows ≠ 0 ∧ i ≤ rows then readOffset bits (2 ^ log2Per) (fun word => data.getD word 0) i else 0

theorem storedOffset_header (bits log2Per rows : Nat) (offsets links : List Nat)
    (hrows : rows ≠ 0) (hlen : offsets.length = rows + 1) (h : ∀ o ∈ offsets, o < 2 ^ bits)
    (i : Nat) (hi : i ≤ rows) :
    storedOffset bits log2Per rows (header bits log2Per rows offsets ++ links) i
      = offsets[i]'(by omega) := by
  have hword := headerWords_cover log2Per rows i hrows hi
  rw [← read_header bits (2 ^ log2Per) (Nat.two_pow_pos _) offsets h i (by omega)]
  have : (header bits log2Per rows offsets ++ links).getD (i / 2 ^ log2Per) 0
      = headerWord bits (2 ^ log2Per) offsets (i / 2 ^ log2Per) := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_append_left (by simpa [header] using hword)]
    simp [header, hword]
  rw [storedOffset, if_pos ⟨hrows, hi⟩]
  simp only [readOffset]
  rw [this]

/-- `Vec::splice`: `new` in place of `start .. stop`. -/
def splice (data : List Nat) (start stop : Nat) (new : List Nat) : List Nat :=
  data.take start ++ new ++ data.drop stop

/-- `replace_row`'s two splices, on the header and the rows together: the row changes behind the
    old header, then the new header takes the old one's place. -/
theorem splices_spec (oldHeader newHeader rows new : List Nat) (start stop : Nat) :
    splice (splice (oldHeader ++ rows) (oldHeader.length + start) (oldHeader.length + stop) new)
      0 oldHeader.length newHeader = newHeader ++ splice rows start stop new := by
  simp [splice, List.take_length_add_append, List.drop_length_add_append, List.append_assoc]

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::max_offset` [PROVEN] offsets_fit
def maxOffset (bits : Nat) : Nat := 2 ^ bits - 1

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `OffsetWidth::for_max_links` [PROVEN] offsets_fit, offsets_16_bit_iff
def offsetBits (maxLinks : Nat) : Nat := if maxLinks * 32 ≤ 65535 then 16 else 32

/-- The longest list of an index: ⌈1.1R⌉ links, R = 2M, in integers as the Rust computes it. -/
def maxLinks (m : Nat) : Nat := 2 * m + (2 * m + 9) / 10

/-- 32 rows of at most `maxLinks m` links end within the offsets chosen for M, for any M whose full block
    of 4-byte links is addressable at all (under 2^32 links). -/
theorem offsets_fit (m total : Nat) (htotal : total ≤ 32 * maxLinks m) (hsmall : total < 2 ^ 32) :
    total ≤ maxOffset (offsetBits (maxLinks m)) := by
  unfold offsetBits maxOffset
  split <;> omega

/-- 16 bits exactly for M up to 930. -/
theorem offsets_16_bit_iff (m : Nat) : offsetBits (maxLinks m) = 16 ↔ m ≤ 930 := by
  unfold offsetBits maxLinks
  split <;> omega

/-! ## Rows -/

/-- What a block holds: the links of each slot that has a record. -/
abbrev Lists := Nat → Option (List Nat)

/-- The lists of the slots `from .. from + count` that have a record, in slot order. -/
def rowsIn (f : Lists) (start count : Nat) : List (List Nat) :=
  (List.range' start count).filterMap f

/-- A block: `offsets i` counts links from the end of the header, `data` is the rows. -/
structure Block where
  present : Nat → Bool
  offsets : Nat → Nat
  data : List Nat

/-- The number of present slots below `slot`: the Rust's popcount. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::row_of` [PROVEN] rowOf_eq
def Block.rowOf (b : Block) (slot : Nat) : Nat := (List.range' 0 slot).countP b.present

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::rows` [PROVEN] rows_eq
def Block.rows (b : Block) : Nat := b.rowOf 32

/-- `b` holds `f`: the presence bits, the rows back to back, and where each starts. -/
structure Represents (b : Block) (f : Lists) : Prop where
  present : ∀ slot, slot < 32 → b.present slot = (f slot).isSome
  data : b.data = (rowsIn f 0 32).flatten
  offsets : ∀ i, i ≤ (rowsIn f 0 32).length →
    b.offsets i = ((rowsIn f 0 32).take i).flatten.length

theorem countP_eq_rows (p : Nat → Bool) (f : Lists) (start count : Nat)
    (h : ∀ s, start ≤ s → s < start + count → p s = (f s).isSome) :
    (List.range' start count).countP p = (rowsIn f start count).length := by
  induction count generalizing start with
  | zero => simp [rowsIn]
  | succ n ih =>
    have h0 := h start (by omega) (by omega)
    have := ih (start + 1) (fun s h1 h2 => h s (by omega) (by omega))
    unfold rowsIn at this ⊢
    rw [List.range'_succ, List.countP_cons, List.filterMap_cons, this, h0]
    cases f start <;> simp

theorem rowOf_eq {b : Block} {f : Lists} (h : Represents b f) (slot : Nat) (hs : slot ≤ 32) :
    b.rowOf slot = (rowsIn f 0 slot).length :=
  countP_eq_rows _ _ _ _ (fun s _ h2 => h.present s (by omega))

theorem rows_eq {b : Block} {f : Lists} (h : Represents b f) :
    b.rows = (rowsIn f 0 32).length := rowOf_eq h 32 (Nat.le_refl _)

/-- A block's rows: those below a slot, the slot's own, those above. -/
theorem rowsIn_split (f : Lists) (slot : Nat) (hs : slot < 32) :
    rowsIn f 0 32 = rowsIn f 0 slot ++ ((f slot).toList ++ rowsIn f (slot + 1) (31 - slot)) := by
  unfold rowsIn
  have h1 : List.range' 0 32 = List.range' 0 slot ++ List.range' slot (32 - slot) := by
    have := List.range'_append_1 (s := 0) (m := slot) (n := 32 - slot)
    rw [Nat.zero_add] at this
    rw [this]; congr 1; omega
  have h2 : List.range' slot (32 - slot) = slot :: List.range' (slot + 1) (31 - slot) := by
    rw [show 32 - slot = (31 - slot) + 1 by omega, List.range'_succ]
  rw [h1, h2, List.filterMap_append, List.filterMap_cons]
  cases f slot <;> simp

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::contains` [PROVEN] links_spec
def Block.contains (b : Block) (slot : Nat) : Bool := b.present slot

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::links` [PROVEN] links_spec, storedOffset_header for the two offsets it reads
def Block.links (b : Block) (slot : Nat) : Option (List Nat) :=
  if b.contains slot then
    let start := b.offsets (b.rowOf slot)
    let stop := b.offsets (b.rowOf slot + 1)
    some ((b.data.drop start).take (stop - start))
  else none

/-- A block reads back the lists it holds, slot by slot. -/
theorem links_spec {b : Block} {f : Lists} (h : Represents b f) (slot : Nat) (hs : slot < 32) :
    b.links slot = f slot := by
  have hsplit := rowsIn_split f slot hs
  have hrow := rowOf_eq h slot (by omega)
  unfold Block.links Block.contains
  rw [h.present slot hs]
  cases hf : f slot with
  | none => simp
  | some row =>
    rw [hf] at hsplit
    simp only [Option.toList_some, List.singleton_append] at hsplit
    have hlen : (rowsIn f 0 32).length
        = (rowsIn f 0 slot).length + ((rowsIn f (slot + 1) (31 - slot)).length + 1) := by
      rw [hsplit]; simp
    have hstart := h.offsets (b.rowOf slot) (by omega)
    have hstop := h.offsets (b.rowOf slot + 1) (by omega)
    rw [hrow, hsplit] at hstart hstop
    rw [List.take_left] at hstart
    rw [List.take_length_add_append] at hstop
    simp only [List.take_succ_cons, List.take_zero, List.flatten_append, List.flatten_cons,
      List.flatten_nil, List.append_nil, List.length_append] at hstop
    simp only [Option.isSome_some, ite_true]
    rw [hrow, hstart, hstop, h.data, hsplit]
    simp [List.flatten_append]

/-- `replace_row`: `none` drops the slot's row. The offsets up to the row stay; those past it
    are the old ones of the same rows, moved by the change in the row's length. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::replace_row` [PROVEN] replaceRow_spec for the rows and their offsets, splices_spec and storedOffset_header for the header in front of them; offsets_fit says that its refusal of offsets past the width is never met; that refusal, and `Block::offsets`' of a block no edit leaves, are tested by a_broken_block_is_refused
def Block.replaceRow (b : Block) (slot : Nat) (links : Option (List Nat)) : Block :=
  let row := b.rowOf slot
  let rowsOut := (b.contains slot).toNat
  let rowsIn := links.isSome.toNat
  let new := links.getD []
  let start := b.offsets row
  let stop := b.offsets (row + rowsOut)
  { present := fun s => if s = slot then links.isSome else b.present s
    offsets := fun i =>
      if i ≤ row then b.offsets i
      else b.offsets (i + rowsOut - rowsIn) - stop + start + new.length
    data := splice b.data start stop new }

def update (f : Lists) (slot : Nat) (links : Option (List Nat)) : Lists :=
  fun s => if s = slot then links else f s

theorem rowsIn_update (f : Lists) (slot : Nat) (links : Option (List Nat)) (start count : Nat)
    (h : slot < start ∨ start + count ≤ slot) :
    rowsIn (update f slot links) start count = rowsIn f start count := by
  induction count generalizing start with
  | zero => simp [rowsIn]
  | succ n ih =>
    have hne : start ≠ slot := by omega
    have := ih (start + 1) (by omega)
    unfold rowsIn at this ⊢
    rw [List.range'_succ, List.filterMap_cons, List.filterMap_cons, this]
    simp [update, hne]

/-- Changing one slot changes that slot's list, and no other. -/
theorem replaceRow_spec {b : Block} {f : Lists} (h : Represents b f) (slot : Nat)
    (hs : slot < 32) (links : Option (List Nat)) :
    Represents (b.replaceRow slot links) (update f slot links) := by
  have hrow := rowOf_eq h slot (by omega)
  have hold := rowsIn_split f slot hs
  have hnew := rowsIn_split (update f slot links) slot hs
  rw [rowsIn_update f slot links 0 slot (Or.inr (by omega)),
    rowsIn_update f slot links (slot + 1) (31 - slot) (Or.inl (by omega)),
    show update f slot links slot = links by simp [update]] at hnew
  have hout : (b.contains slot).toNat = (f slot).toList.length := by
    rw [Block.contains, h.present slot hs]; cases f slot <;> rfl
  have hin : links.isSome.toNat = links.toList.length := by cases links <;> rfl
  have hflat : links.getD [] = links.toList.flatten := by cases links <;> simp
  have hoffsets := h.offsets
  have hdata := h.data
  rw [hold] at hoffsets hdata
  generalize rowsIn f 0 slot = below at *
  generalize rowsIn f (slot + 1) (31 - slot) = above at *
  generalize (f slot).toList = out at *
  have hstart : b.offsets below.length = below.flatten.length := by
    rw [hoffsets _ (by simp), List.take_left]
  have hstop : b.offsets (below.length + out.length)
      = below.flatten.length + out.flatten.length := by
    rw [hoffsets _ (by simp), List.take_length_add_append, List.take_left]
    simp
  refine ⟨?_, ?_, ?_⟩
  · intro s hs'
    by_cases e : s = slot
    · simp [Block.replaceRow, update, e]
    · simp [Block.replaceRow, update, e, h.present s hs']
  · rw [hnew]
    simp only [Block.replaceRow, splice, hrow, hout, hstart, hstop, hflat, hdata, List.flatten_append]
    rw [List.take_left, ← List.append_assoc below.flatten, List.drop_left' (by simp)]
    simp
  · intro i hi
    rw [hnew] at hi ⊢
    simp only [List.length_append] at hi
    simp only [Block.replaceRow, hrow, hout, hin, hstart, hstop, hflat]
    split
    · next hle =>
      rw [hoffsets i (by simp; omega), List.take_append_of_le_length hle,
        List.take_append_of_le_length hle]
    · next hgt =>
      have hin1 : links.toList.length ≤ 1 := by cases links <;> simp
      obtain ⟨k, rfl⟩ : ∃ k, i = below.length + (links.toList.length + k) :=
        ⟨i - below.length - links.toList.length, by omega⟩
      rw [show below.length + (links.toList.length + k) + out.length - links.toList.length
          = below.length + (out.length + k) by omega,
        hoffsets _ (by simp; omega)]
      simp only [List.take_length_add_append, List.flatten_append, List.length_append]
      omega

/-- The slot itself reads the new list, and every other slot what it read before. -/
theorem replaceRow_links {b : Block} {f : Lists} (h : Represents b f) (slot other : Nat)
    (hs : slot < 32) (ho : other < 32) (links : Option (List Nat)) :
    (b.replaceRow slot links).links other = if other = slot then links else b.links other := by
  rw [links_spec (replaceRow_spec h slot hs links) other ho, links_spec h other ho, update]

/-! ## A page's copy of a block's `present`

A page keeps each block's `present` beside the block, and `LinkBlocks::contains` reads it there.
Here one block's place in a page: the copied bits and the block, `none` for no block.
-/

/-- `Block::EMPTY`: no row. -/
def Block.empty : Block := { present := fun _ => false, offsets := fun _ => 0, data := [] }

/-- The bits agree with the lists the block holds, and a missing block holds none. -/
structure PageHolds (present : Nat → Bool) (block : Option Block) (f : Lists) : Prop where
  present : ∀ slot, slot < 32 → present slot = (f slot).isSome
  block : match block with
    | none => ∀ slot, slot < 32 → f slot = none
    | some b => Represents b f

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Page::empty` [PROVEN] empty_holds
def pageEmpty : (Nat → Bool) × Option Block := (fun _ => false, none)

theorem empty_holds : PageHolds pageEmpty.1 pageEmpty.2 (fun _ => none) :=
  ⟨fun _ _ => rfl, fun _ _ => rfl⟩

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Page::contains` [PROVEN] pageContains_spec
def pageContains (present : Nat → Bool) (slot : Nat) : Bool := present slot

/-- `Page::replace_row`: a remove that leaves no other bit drops the block; otherwise the block,
    or an empty one, takes the edit and its bits are copied. -/
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Page::replace_row` [PROVEN] pageReplaceRow_spec, for the block Block::replace_row's replaceRow_spec; Block::replace_row's refusal changes neither the block nor the bits (tested by a_page_says_which_ids_its_blocks_hold)
def pageReplaceRow (present : Nat → Bool) (block : Option Block) (slot : Nat)
    (links : Option (List Nat)) : (Nat → Bool) × Option Block :=
  if links.isNone && (List.range 32).all (fun s => s == slot || !present s) then
    (fun _ => false, none)
  else
    let b := (block.getD Block.empty).replaceRow slot links
    (b.present, some b)

theorem empty_represents {f : Lists} (h : ∀ slot, slot < 32 → f slot = none) :
    Represents Block.empty f := by
  have hnil : rowsIn f 0 32 = [] := by
    have := countP_eq_rows (fun _ => false) f 0 32 (fun s _ h2 => by simp [h s (by omega)])
    simp at this
    exact List.eq_nil_of_length_eq_zero this.symm
  refine ⟨fun s hs => by simp [Block.empty, h s hs], by simp [Block.empty, hnil], ?_⟩
  intro i _
  simp [Block.empty, hnil]

/-- The page reads what its block holds: whether a slot has a record. -/
theorem pageContains_spec {present : Nat → Bool} {block : Option Block} {f : Lists}
    (h : PageHolds present block f) (slot : Nat) (hs : slot < 32) :
    pageContains present slot = (f slot).isSome := h.present slot hs

/-- After an edit, the bits still agree with the block, which holds the lists with one slot
    changed. -/
theorem pageReplaceRow_spec {present : Nat → Bool} {block : Option Block} {f : Lists}
    (h : PageHolds present block f) (slot : Nat) (hs : slot < 32) (links : Option (List Nat)) :
    PageHolds (pageReplaceRow present block slot links).1 (pageReplaceRow present block slot links).2
      (update f slot links) := by
  unfold pageReplaceRow
  split
  · next hc =>
    simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, List.all_eq_true, List.mem_range,
      Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hc
    obtain ⟨rfl, hall⟩ := hc
    have hnone : ∀ s, s < 32 → update f slot none s = none := by
      intro s hs'
      by_cases e : s = slot
      · simp [update, e]
      · rcases hall s hs' with e' | hp
        · exact absurd e' e
        · have := h.present s hs'
          rw [hp] at this
          simp only [update, if_neg e]
          cases hf : f s with
          | none => rfl
          | some _ => rw [hf] at this; simp at this
    exact ⟨fun s hs' => by show false = _; rw [hnone s hs']; rfl, hnone⟩
  · have hb : Represents (block.getD Block.empty) f := by
      have hblock := h.block
      cases block with
      | none => exact empty_represents hblock
      | some b => exact hblock
    have hr := replaceRow_spec hb slot hs links
    exact ⟨hr.present, hr⟩

/-! ## Where an id is -/

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `locate` [PROVEN] locate_injective
def locate (id : Nat) : Nat × Nat × Nat := (id / 2048, id / 32 % 64, id % 32)

/-- Two ids never share a place. -/
theorem locate_injective (a b : Nat) (h : locate a = locate b) : a = b := by
  simp only [locate, Prod.mk.injEq] at h
  omega

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkWidth::pack` [NOT COVERED] the declaration; each width's is below
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `<u32 as LinkWidth>::pack` [NOT COVERED] an integer conversion that keeps the value, as `write_links` widens the graph first; tested by a_graph_widens_at_its_first_id_past_u32
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `<u64 as LinkWidth>::pack` [NOT COVERED] the value itself; tested by a_graph_widens_at_its_first_id_past_u32
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `Block::reserve` [NOT COVERED] allocated bytes are outside the model; tested by an_edit_of_a_clone_copies_only_its_own_block
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::new` [NOT COVERED] an empty root; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::root_index` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::page` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled (one block's place in a page is, as PageHolds); tested by a_graph_reads_back_what_its_edits_wrote and a_page_says_which_ids_its_blocks_hold
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::contains` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::links` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::set` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote and an_edit_of_a_clone_changes_nothing_the_older_graph_reaches, its error by a_broken_block_is_refused
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::remove` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote and an_edit_of_a_clone_changes_nothing_the_older_graph_reaches, its error by a_broken_block_is_refused
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::reach_page` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::blocks` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::ids` [NOT COVERED] the pages above the blocks, and their sharing, are not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::id_set` [NOT COVERED] the pages above the blocks, and roaring's sets, are not modelled; each block's `present` bits go in as they are; tested by a_record_set_holds_each_record_across_every_boundary and a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `push_stretch` [NOT COVERED] roaring's sets are not modelled; tested by a_record_set_holds_each_record_across_every_boundary, across 65,536 ids and 2³²
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::widen` [NOT COVERED] writes every record into wider blocks; tested by a_graph_widens_at_its_first_id_past_u32
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::shrink_to_fit` [NOT COVERED] allocated bytes are outside the model; tested by a_graph_holds_links_and_no_vector_payload and memory_usage_equals_the_allocators_live_bytes
-- RUST graph/src/index/falkordb/vector/link_blocks.rs `LinkBlocks::memory_usage` [NOT COVERED] allocated bytes are outside the model; tested by memory_usage_equals_the_allocators_live_bytes

end VectorIndex.LinkBlocks
