import FalkorCowBTree.StrLeafFormat

/-!
# The string page's restart points (`str_leaf.rs`: `Header::restart_offset`, `restart_key`)

A page stores, after its header, one `u32le` offset per `RESTART_EVERY` groups: restart `j` is
group `16 j`, written whole (its `shared` is `0`, because the encoder restarts the prefix chain
there). `StrRange::seek_restart` (`StrLeafCursor.lean`) binary-searches those restarts.

* `offs_getElem?`: entry `j` of the encoder's restart list is the byte length of the groups before
  group `16 j`.
* `restartOffset_encodePage` (**`Header::restart_offset`**): reading restart `j` of `encodePage gs`
  gives that byte length, as long as the group bytes fit a `u32` (the Rust writer `expect`s
  "a page under 4 GiB", so a page that would not fit is never built).
* `restartKey_encodePage` (**`restart_key`**): the string at restart `j` is the whole key of group
  `16 j`.
* `restart_rep`: a reader positioned at restart `j` (stream from the restart's offset, `16 j` groups
  consumed, key cleared as `seek_restart` does) is in step with the encoder on the groups from
  `16 j` on: `Rep p 0 [] e (gs.drop (16 j))` with `p.key = []`.
-/

namespace StrLeaf

theorem encGroups_append (a b : List Group) : encGroups (a ++ b) = b.foldl Enc.step (encGroups a) := by
  simp [encGroups, List.foldl_append]

/-- The bytes written for all groups are the bytes for the first `n`, then the rest of the stream. -/
theorem encGroups_split (gs : List Group) (n : Nat) :
    (encGroups gs).out = (encGroups (gs.take n)).out ++ stream (encGroups (gs.take n)) (gs.drop n) := by
  have h : encGroups gs = (gs.drop n).foldl Enc.step (encGroups (gs.take n)) := by
    rw [← encGroups_append, List.take_append_drop]
  rw [h, foldl_out]

/-- Entry `j` of the restart list is the byte length of the groups before group `16 j`: restart `j`
    points at group `16 j`. -/
theorem offs_getElem? : ∀ (n : Nat) (gs : List Group), gs.length = n → ∀ j, 16 * j < gs.length →
    (encGroups gs).offs[j]? = some (encGroups (gs.take (16 * j))).out.length := by
  intro n
  induction n with
  | zero => intro gs hl j hj; omega
  | succ n ih =>
    intro gs hl j hj
    rcases List.eq_nil_or_concat gs with h0 | ⟨L, g, hgs⟩
    · subst h0; simp at hl
    · rw [List.concat_eq_append] at hgs
      subst hgs
      have hLl : L.length = n := by simp at hl; omega
      have hstep : encGroups (L ++ [g]) = (encGroups L).step g := encGroups_append_one L g
      have hoffs : (encGroups (L ++ [g])).offs =
          if L.length % 16 = 0 then (encGroups L).offs ++ [(encGroups L).out.length] else (encGroups L).offs := by
        rw [hstep]; simp [Enc.step, encGroups_i, RESTART_EVERY]
      have hol := encGroups_offs_length L
      by_cases hlt : 16 * j < L.length
      · have := ih L hLl j hlt
        have hjl : j < (encGroups L).offs.length := by rw [hol]; omega
        rw [hoffs, List.take_append_of_le_length (by omega)]
        split
        · rw [List.getElem?_append_left hjl]; exact this
        · exact this
      · have hj16 : 16 * j = L.length := by simp at hj; omega
        have hmod : L.length % 16 = 0 := by omega
        rw [hoffs, if_pos hmod, hj16, List.take_left' (by simp)]
        have : (encGroups L).offs.length = j := by rw [hol]; omega
        rw [List.getElem?_append_right (by omega), this]
        simp

theorem encGroups_out_split_le (gs : List Group) (n : Nat) :
    (encGroups (gs.take n)).out.length ≤ (encGroups gs).out.length := by
  rw [encGroups_split gs n]; simp

/-- Four little-endian bytes read back. -/
theorem u32_read (n : Nat) (h : n < 4294967296) :
    n % 256 + 256 * (n / 256 % 256) + 65536 * (n / 65536 % 256) + 16777216 * (n / 16777216 % 256) = n := by
  omega

theorem flatMap_u32le_split (l : List Nat) (j v : Nat) (h : l[j]? = some v) :
    ∃ post, l.flatMap u32le = (l.take j).flatMap u32le ++ u32le v ++ post ∧
      ((l.take j).flatMap u32le).length = 4 * j ∧ j < l.length := by
  have hj : j < l.length := by
    by_cases hc : j < l.length
    · exact hc
    · rw [List.getElem?_eq_none (by omega)] at h; simp at h
  have hv : l[j] = v := by simpa [hj] using h
  have hsp : l = l.take j ++ v :: l.drop (j + 1) := by
    rw [← hv, List.getElem_cons_drop]
    exact (List.take_append_drop j l).symm
  refine ⟨(l.drop (j + 1)).flatMap u32le, ?_, ?_, hj⟩
  · conv => lhs; rw [hsp]
    simp [List.flatMap_append, List.append_assoc]
  · rw [flatMap_u32le_length]; simp; omega

/-- The blob's shape, for `gs ≠ []` within the `u16` header counts. -/
theorem encodePage_drop_data (gs : List Group) (hne : gs ≠ []) (ht : tot gs < 65536)
    (hn : gs.length < 65536) :
    (encodePage gs).drop (Header.read (encodePage gs)).data = (encGroups gs).out := by
  have := congrArg PT.rest (new_encodePage gs hne ht hn)
  simpa [PT.new] using this

theorem encodePage_data (gs : List Group) (hne : gs ≠ []) (ht : tot gs < 65536)
    (hn : gs.length < 65536) :
    (Header.read (encodePage gs)).data = 4 + 4 * (encGroups gs).offs.length := by
  rw [encodePage_read gs hne ht hn]
  simp [Header.data, Header.restarts, Header.SIZE, RESTART_EVERY, encGroups_offs_length]

/-- **`Header::restart_offset`**: restart `j` of the page of `gs` holds the byte length of the groups
    before group `16 j`, counted from the first group, provided the group bytes fit a `u32`. -/
theorem restartOffset_encodePage (gs : List Group) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (hout : (encGroups gs).out.length < 4294967296) (j : Nat) (hj : 16 * j < gs.length) :
    Header.restartOffset (encodePage gs) j = (encGroups (gs.take (16 * j))).out.length := by
  have hne : gs ≠ [] := by intro h; subst h; simp at hj
  have hg := offs_getElem? gs.length gs rfl j hj
  obtain ⟨post, hfm, hlen, hjl⟩ := flatMap_u32le_split _ j _ hg
  have hle := encGroups_out_split_le gs (16 * j)
  have hblob : encodePage gs = ((u16le (tot gs) ++ u16le gs.length) ++ ((encGroups gs).offs.take j).flatMap u32le) ++
      (u32le (encGroups (gs.take (16 * j))).out.length ++ (post ++ (encGroups gs).out)) := by
    rw [encodePage_blob gs hne, hfm]; simp [List.append_assoc]
  have h4 : (u16le (tot gs) ++ u16le gs.length).length = 4 := by simp [u16le]
  unfold Header.restartOffset
  rw [hblob, List.drop_left' (by simp only [List.length_append, h4, hlen, Header.SIZE])]
  simp only [u32le]
  generalize (encGroups (gs.take (16 * j))).out.length = n at hle ⊢
  simp only [List.cons_append, List.nil_append, List.getD_cons_zero, List.getD_cons_succ]
  omega

/-- The stream the reader sees from restart `j`: the groups from `16 j` on, laid out from an encoder
    state with `i = 16 j`. -/
theorem drop_restart (gs : List Group) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (hout : (encGroups gs).out.length < 4294967296) (j : Nat) (hj : 16 * j < gs.length) :
    (encodePage gs).drop ((Header.read (encodePage gs)).data + Header.restartOffset (encodePage gs) j) =
      stream (encGroups (gs.take (16 * j))) (gs.drop (16 * j)) := by
  have hne : gs ≠ [] := by intro h; subst h; simp at hj
  rw [restartOffset_encodePage gs ht hn hout j hj, ← List.drop_drop, encodePage_drop_data gs hne ht hn,
    encGroups_split gs (16 * j), List.drop_left]

/-- Only the index and previous string of an encoder state matter to the stream. -/
theorem stream_congr (gs : List Group) : ∀ e1 e2 : Enc, e1.i = e2.i → e1.prev = e2.prev →
    stream e1 gs = stream e2 gs := by
  induction gs with
  | nil => intro e1 e2 _ _; rfl
  | cons g gs ih =>
    intro e1 e2 hi hp
    simp only [stream, Enc.head, Enc.shared, hi, hp]
    congr 1
    exact ih _ _ (by simp [Enc.step, hi]) (by simp [Enc.step])

/-- At a restart (`i % 16 = 0`) the first head ignores the previous string. -/
theorem stream_restart (gs : List Group) (e1 e2 : Enc) (hi : e1.i = e2.i) (h0 : e1.i % RESTART_EVERY = 0) :
    stream e1 gs = stream e2 gs := by
  cases gs with
  | nil => rfl
  | cons g gs =>
    have h0' : e2.i % RESTART_EVERY = 0 := hi ▸ h0
    have hsh : e1.head g.key = e2.head g.key := by simp [Enc.head, Enc.shared, h0, h0']
    simp only [stream, hsh]
    congr 1
    exact stream_congr gs _ _ (by simp [Enc.step, hi]) (by simp [Enc.step])

theorem encGroups_take_i (gs : List Group) (n : Nat) (h : n ≤ gs.length) : (encGroups (gs.take n)).i = n := by
  rw [encGroups_i]; simp; omega

/-- **`restart_key`**: the string stored at restart `j` is the whole key of group `16 j`. -/
theorem restartKey_encodePage (gs : List Group) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (hout : (encGroups gs).out.length < 4294967296) (j : Nat) (hj : 16 * j < gs.length) :
    restartKey (encodePage gs) (Header.read (encodePage gs)) j = (gs[16 * j]'hj).key := by
  have hdr := drop_restart gs ht hn hout j hj
  unfold restartKey
  rw [hdr]
  have hdrop : gs.drop (16 * j) = gs[16 * j]'hj :: gs.drop (16 * j + 1) := List.drop_eq_getElem_cons hj
  rw [hdrop]
  have hi := encGroups_take_i gs (16 * j) (by omega)
  have hsh : (encGroups (gs.take (16 * j))).shared (gs[16 * j]'hj).key = 0 := by
    simp [Enc.shared, hi, RESTART_EVERY]
  simp only [stream]
  have := readGroupHead_head (encGroups (gs.take (16 * j))) (gs[16 * j]'hj)
    (deltaBytes 0 (gs[16 * j]'hj).docs ++ stream ((encGroups (gs.take (16 * j))).step (gs[16 * j]'hj)) (gs.drop (16 * j + 1)))
  simp only [Group.tail, List.append_assoc] at this ⊢
  rw [this]
  simp [hsh]

/-- **A reader at a restart is in step with the encoder**: the state `seek_restart` sets (stream from
    the restart's offset, `groups - 16 j` groups left, key cleared; `docs_left` and `prev_doc` are
    the `0` they have on entering the page) is `Rep` on the groups from `16 j` on, with the encoder
    state at `i = 16 j`. -/
theorem restart_rep (gs : List Group) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (hout : (encGroups gs).out.length < 4294967296) (j : Nat) (hj : 16 * j < gs.length) :
    Rep ⟨(encodePage gs).drop ((Header.read (encodePage gs)).data + Header.restartOffset (encodePage gs) j),
          (Header.read (encodePage gs)).groups - j * RESTART_EVERY, 0, 0, []⟩
      0 [] ⟨16 * j, [], [], []⟩ (gs.drop (16 * j)) := by
  have hne : gs ≠ [] := by intro h; subst h; simp at hj
  have hrd := encodePage_read gs hne ht hn
  have hdr := drop_restart gs ht hn hout j hj
  have hi := encGroups_take_i gs (16 * j) (by omega)
  refine ⟨rfl, rfl, ?_, rfl, ?_⟩
  · simp [hrd, RESTART_EVERY]; omega
  · simp only [deltaBytes, List.nil_append]
    rw [hdr]
    exact stream_restart _ _ _ hi (by simp [hi, RESTART_EVERY])

end StrLeaf
