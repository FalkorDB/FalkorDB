import FalkorCowBTree.StrLeafFormat

/-!
# The string page, part 3: `PageWriter` (`str_leaf.rs`, #3738)

`PageWriter` builds one page from tuples given in order and knows its encoded size exactly.
`PW` is its state (`data`, `restarts`, `groups`, `tuples`, `key`, `docs`, `open_docs`,
`last_doc`); each method is a state transformer. The four `Sink` methods are `PW.tuple`,
`PW.group`, `PW.open`, `PW.extend`.

`Act w gs` says the writer state `w` is the encoding of the group list `gs`, whose last group may
still be open (its docs not yet moved into `data`). The theorems prove each method keeps `Act` and
appends exactly the intended tuples (`flat gs`), `finish` equals `encodePage`, and `size`/`cost` are
exact.
-/

namespace StrLeaf

structure PW where
  data : List Nat := []
  restarts : List Nat := []
  groups : Nat := 0
  tuples : Nat := 0
  key : Bytes := []
  docs : List Nat := []
  openDocs : Nat := 0
  lastDoc : Nat := 0

namespace PW

/-- `PageWriter::size`: the page's size if it were finished now. -/
def size (w : PW) : Nat :=
  let open_ := if 0 < w.openDocs then varintLen w.openDocs + w.docs.length else 0
  Header.SIZE + 4 * w.restarts.length + w.data.length + open_

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::continues` [PROVEN] PW.continues: tuple_opn, pw_cont_le, pw_cont_le' (StrLeafWriter, StrLeafMerge, StrLeafPacker)
/-- `PageWriter::continues`: whether `key` continues the open group. -/
def continues (w : PW) (k : Bytes) : Bool := decide (0 < w.openDocs ∧ k = w.key)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::head_cost` [PROVEN] PW.headCost: size_tuple, head_length (StrLeafWriter)
/-- `PageWriter::head_cost`. -/
def headCost (w : PW) (k : Bytes) : Nat :=
  let restart := if w.groups % RESTART_EVERY = 0 then 4 else 0
  let shared := if w.groups % RESTART_EVERY = 0 then 0 else commonPrefix w.key k
  let suffix := k.length - shared
  restart + varintLen shared + varintLen suffix + suffix

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::cost` [PROVEN] PW.cost: size_tuple (StrLeafWriter)
/-- `PageWriter::cost`: how many bytes `tuple`ing `(key, doc)` would add. -/
def cost (w : PW) (k : Bytes) (doc : Nat) : Nat :=
  if w.continues k then
    varintLen (doc - w.lastDoc) + (varintLen (w.openDocs + 1) - varintLen w.openDocs)
  else w.headCost k + 1 + varintLen doc

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::close_group` [PROVEN] PW.closeGroup: closeGroup_closed, closeGroup_opened, act_close (StrLeafWriter)
/-- `PageWriter::close_group`. -/
def closeGroup (w : PW) : PW :=
  if 0 < w.openDocs then
    { w with data := w.data ++ putVarint w.openDocs ++ w.docs, docs := [], openDocs := 0 }
  else w

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::open_group` [PROVEN] PW.openGroup: openGroup_headed, openGroup_headed' (StrLeafWriter)
/-- `PageWriter::open_group`: close the open group and write the head of a new one for `key`. -/
def openGroup (w : PW) (k : Bytes) : PW :=
  let w := w.closeGroup
  let shared := if w.groups % RESTART_EVERY = 0 then 0 else commonPrefix w.key k
  { w with
    restarts := if w.groups % RESTART_EVERY = 0 then w.restarts ++ [w.data.length] else w.restarts,
    data := w.data ++ putVarint shared ++ putVarint (k.length - shared) ++ k.drop shared,
    key := w.key.take shared ++ k.drop shared,
    groups := w.groups + 1 }

/-- `PageWriter::finish`: the blob. -/
def finish (w : PW) : List Nat :=
  if w.tuples = 0 then []
  else
    let w := w.closeGroup
    Header.write ⟨w.tuples, w.groups⟩ ++ w.restarts.flatMap u32le ++ w.data

/-- `Sink::tuple` for `PageWriter`. -/
def tuple (w : PW) (k : Bytes) (doc : Nat) : PW :=
  if w.continues k then
    { w with docs := w.docs ++ putVarint (doc - w.lastDoc), openDocs := w.openDocs + 1,
             lastDoc := doc, tuples := w.tuples + 1 }
  else
    let w := w.openGroup k
    { w with docs := w.docs ++ putVarint doc, openDocs := w.openDocs + 1, lastDoc := doc,
             tuples := w.tuples + 1 }

/-- `Sink::group` for `PageWriter`: a whole group, its docs as stored. -/
def group (w : PW) (k : Bytes) (docs : Nat) (deltas : List Nat) : PW :=
  let w := w.openGroup k
  { w with data := w.data ++ putVarint docs ++ deltas, tuples := w.tuples + docs }

/-- `Sink::open` for `PageWriter`: a group left open for the tuples that follow. -/
def open_ (w : PW) (k : Bytes) (docs : Nat) (deltas : List Nat) (last : Nat) : PW :=
  let w := w.openGroup k
  { w with docs := w.docs ++ deltas, openDocs := docs, lastDoc := last, tuples := w.tuples + docs }

/-- `Sink::extend` for `PageWriter`: more docs for the open group. -/
def extend (w : PW) (_k : Bytes) (docs : Nat) (deltas : List Nat) (last : Nat) : PW :=
  { w with docs := w.docs ++ deltas, openDocs := w.openDocs + docs, lastDoc := last,
           tuples := w.tuples + docs }

/-! ## The state invariant -/

/-- Offsets after the encoder places a group head. -/
def offsAfter (e : Enc) : List Nat := if e.i % RESTART_EVERY = 0 then e.offs ++ [e.out.length] else e.offs

/-- No group open: everything is in `data`. -/
def Closed (w : PW) (gs : List Group) : Prop :=
  w.openDocs = 0 ∧ w.docs = [] ∧ w.data = (encGroups gs).out ∧ w.restarts = (encGroups gs).offs ∧
  w.groups = gs.length ∧ w.tuples = tot gs ∧ w.key = lastKey gs

/-- A group's head written, no doc yet. -/
def Headed (w : PW) (gs : List Group) (k : Bytes) : Prop :=
  w.openDocs = 0 ∧ w.docs = [] ∧ w.data = (encGroups gs).out ++ (encGroups gs).head k ∧
  w.restarts = offsAfter (encGroups gs) ∧ w.groups = gs.length + 1 ∧ w.tuples = tot gs ∧ w.key = k

/-- The last group `g` is open: its head is in `data`, its docs in `docs`. -/
def Opened (w : PW) (gs : List Group) (g : Group) : Prop :=
  g.docs ≠ [] ∧ w.openDocs = g.docs.length ∧ w.docs = deltaBytes 0 g.docs ∧
  w.lastDoc = lastD g.docs ∧ w.key = g.key ∧
  w.data = (encGroups gs).out ++ (encGroups gs).head g.key ∧
  w.restarts = offsAfter (encGroups gs) ∧ w.groups = gs.length + 1 ∧
  w.tuples = tot gs + g.docs.length

/-- The writer state encodes the group list `gs` (the last group possibly open). -/
def Act (w : PW) (gs : List Group) : Prop :=
  Closed w gs ∨ ∃ gs0 g, gs = gs0 ++ [g] ∧ Opened w gs0 g

theorem lastKey_append_one (gs : List Group) (g : Group) : lastKey (gs ++ [g]) = g.key := by
  simp [lastKey]

theorem enc_step_out (e : Enc) (g : Group) : (e.step g).out = e.out ++ e.head g.key ++ g.tail := rfl
theorem enc_step_offs (e : Enc) (g : Group) : (e.step g).offs = offsAfter e := rfl

theorem closed_init : Closed ({} : PW) [] := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem act_init : Act ({} : PW) [] := Or.inl closed_init

theorem closeGroup_closed {w : PW} {gs : List Group} (h : Closed w gs) : w.closeGroup = w := by
  simp [closeGroup, h.1]

theorem closeGroup_opened {w : PW} {gs : List Group} {g : Group} (h : Opened w gs g) :
    Closed w.closeGroup (gs ++ [g]) := by
  obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
  have hpos : 0 < w.openDocs := by rw [h1]; cases hd : g.docs with | nil => exact absurd hd h0 | cons => simp
  simp only [closeGroup, hpos, ↓reduceIte]
  unfold Closed
  rw [encGroups_append_one]
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_⟩
  · rw [h5, h1, h2, enc_step_out]; simp [Group.tail, List.append_assoc]
  · rw [h6, enc_step_offs]
  · simp [h7]
  · simp [h8, tot_append, tot]
  · simp [h4, lastKey_append_one]

theorem act_close {w : PW} {gs : List Group} (h : Act w gs) : Closed w.closeGroup gs := by
  rcases h with h | ⟨gs0, g, rfl, h⟩
  · rw [closeGroup_closed h]; exact h
  · exact closeGroup_opened h

theorem openGroup_headed {w : PW} {gs : List Group} (h : Closed w gs) (k : Bytes) :
    Headed (w.openGroup k) gs k := by
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := h
  have hc := closeGroup_closed ⟨h0, h1, h2, h3, h4, h5, h6⟩
  have hi : (encGroups gs).i = gs.length := encGroups_i gs
  have hp : (encGroups gs).prev = w.key := by rw [encGroups_prev, h6]
  have hsh : (if w.groups % RESTART_EVERY = 0 then 0 else commonPrefix w.key k) = (encGroups gs).shared k := by
    simp [Enc.shared, hi, hp, h4]
  simp only [openGroup, hc, Headed]
  rw [hsh]
  refine ⟨h0, h1, ?_, ?_, ?_, ?_, ?_⟩
  · simp [h2, Enc.head, List.append_assoc]
  · simp only [offsAfter, hi, h3, h2, h4]
  · simp [h4]
  · simp [h5]
  · have := shared_ok (encGroups gs) k
    rw [hp] at this
    exact take_append_drop_of _ _ _ this

theorem closeGroup_idem (w : PW) : w.closeGroup.closeGroup = w.closeGroup := by
  unfold closeGroup
  by_cases h : 0 < w.openDocs <;> simp [h]

theorem openGroup_close (w : PW) (k : Bytes) : w.closeGroup.openGroup k = w.openGroup k := by
  simp [openGroup, closeGroup_idem]

theorem openGroup_headed' {w : PW} {gs : List Group} (h : Act w gs) (k : Bytes) :
    Headed (w.openGroup k) gs k := by
  rw [← openGroup_close]; exact openGroup_headed (act_close h) k

theorem lastD_append_one (ds : List Nat) (d : Nat) : lastD (ds ++ [d]) = d := by simp [lastD]

theorem lastD_append (xs ys : List Nat) (h : ys ≠ []) : lastD (xs ++ ys) = lastD ys := by
  simp only [lastD, List.getLastD_eq_getLast?, List.getLast?_append]
  cases hy : ys.getLast? with
  | none => simp at hy; exact absurd hy h
  | some y => simp

theorem le_lastD {ds : List Nat} (h : ds.Pairwise (· ≤ ·)) : ∀ a ∈ ds, a ≤ lastD ds := by
  intro a ha
  rcases List.eq_nil_or_concat ds with rfl | ⟨L, x, rfl⟩
  · simp at ha
  · rw [List.concat_eq_append] at h ha ⊢
    rw [List.pairwise_append] at h
    rw [lastD_append_one]
    simp only [List.mem_append, List.mem_singleton] at ha
    rcases ha with ha | rfl
    · exact h.2.2 a ha x (by simp)
    · exact Nat.le_refl _

theorem pairwise_le_snoc (ds : List Nat) (d : Nat) (h : ds.Pairwise (· ≤ ·)) (hl : lastD ds ≤ d) :
    (ds ++ [d]).Pairwise (· ≤ ·) := by
  rw [List.pairwise_append]
  refine ⟨h, List.pairwise_singleton _ _, ?_⟩
  intro a ha b hb
  simp at hb; subst hb
  exact Nat.le_trans (le_lastD h a ha) hl

/-- **`Sink::tuple` on a `PageWriter`**: afterwards the last group is the open group of `key`, ending
    at `doc`, and the groups denote the old tuples followed by `(key, doc)`. The one premise is the
    debug assertion of `put_varint(doc - last_doc)`: a doc that continues a group does not go
    backwards. -/
theorem tuple_opn {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs) (k : Bytes) (d : Nat)
    (hd : w.continues k = true → w.lastDoc ≤ d) :
    ∃ gs0 g, Opened (w.tuple k d) gs0 g ∧ GOK (gs0 ++ [g]) ∧ flat (gs0 ++ [g]) = flat gs ++ [(k, d)] ∧
      g.key = k ∧ lastD g.docs = d := by
  by_cases hc : w.continues k = true
  · have hc' := hc
    simp only [continues, decide_eq_true_eq] at hc'
    rcases h with h | ⟨gs0, g, rfl, h⟩
    · exact absurd h.1 (by omega)
    · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
      have hk : k = g.key := by rw [← h4]; exact hc'.2
      refine ⟨gs0, ⟨g.key, g.docs ++ [d]⟩, ?_, ?_, ?_, hk.symm, by simp [lastD_append_one]⟩
      · have hdl := hd hc
        unfold Opened
        simp only [tuple, hc, ↓reduceIte]
        refine ⟨by simp, by simp [h1], ?_, by simp [lastD_append_one], h4, h5, h6, h7, ?_⟩
        · simp [h2, deltaBytes_append, h3, lastD, deltaBytes]
        · simp [h8, h1]; omega
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hok x (by simp [hx])
        · have hg := hok g (by simp)
          refine ⟨by simp, pairwise_le_snoc _ _ hg.2 ?_⟩
          have := hd hc; rw [h3] at this; exact this
      · subst hk; simp [flat_append, flat]
  · have hc' : w.continues k = false := by simpa using hc
    have hH := openGroup_headed' h k
    refine ⟨gs, ⟨k, [d]⟩, ?_, ?_, ?_, rfl, by simp [lastD]⟩
    · obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hH
      unfold Opened
      simp only [tuple, hc', Bool.false_eq_true, ↓reduceIte]
      refine ⟨by simp, by simp [h0], by simp [h1, deltaBytes], by simp [lastD], h6, h2, h3, h4, ?_⟩
      simp [h5]
    · intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hok x hx
      · exact ⟨by simp, by simp⟩
    · simp [flat_append, flat]

theorem tuple_act {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs) (k : Bytes) (d : Nat)
    (hd : w.continues k = true → w.lastDoc ≤ d) :
    ∃ gs', Act (w.tuple k d) gs' ∧ flat gs' = flat gs ++ [(k, d)] ∧ GOK gs' := by
  obtain ⟨gs0, g, ho, hg, hf, _, _⟩ := tuple_opn h hok k d hd
  exact ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho⟩, hf, hg⟩

/-- A group handed to a sink in its stored form: `ds` docs whose deltas are `deltas`, counted from
    `base`. -/
def Stored (base : Nat) (ds : List Nat) (n : Nat) (deltas : List Nat) : Prop :=
  ds ≠ [] ∧ Inc base ds ∧ n = ds.length ∧ deltas = deltaBytes base ds

/-- **`Sink::group` on a `PageWriter`**: appends the whole group `(key, ds)`. -/
theorem group_act {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs) (k : Bytes)
    (ds : List Nat) (n : Nat) (deltas : List Nat) (hs : Stored 0 ds n deltas) :
    Act (w.group k n deltas) (gs ++ [⟨k, ds⟩]) ∧ flat (gs ++ [⟨k, ds⟩]) = flat gs ++ ds.map (fun d => (k, d)) ∧
    GOK (gs ++ [⟨k, ds⟩]) := by
  obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
  have hH := openGroup_headed' h k
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hH
  refine ⟨Or.inl ?_, by simp [flat_append, flat], ?_⟩
  · unfold Closed
    simp only [group]
    rw [encGroups_append_one]
    refine ⟨h0, h1, ?_, ?_, ?_, ?_, ?_⟩
    · simp [h2, hs2, hs3, Group.tail, enc_step_out, List.append_assoc]
    · simp [h3, enc_step_offs]
    · simp [h4]
    · simp [h5, tot_append, tot, hs2]
    · simp [h6, lastKey_append_one]
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hok x hx
    · exact ⟨hs0, hs1.2⟩

/-- **`Sink::open` on a `PageWriter`**: appends the group and leaves it open. -/
theorem open_opened {w : PW} {gs : List Group} (h : Act w gs) (k : Bytes)
    (ds : List Nat) (n : Nat) (deltas : List Nat) (hs : Stored 0 ds n deltas) :
    Opened (w.open_ k n deltas (lastD ds)) gs ⟨k, ds⟩ := by
  obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
  have hH := openGroup_headed' h k
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hH
  unfold Opened
  simp only [open_]
  refine ⟨hs0, by simp [hs2], by simp [h1, hs3], by simp, h6, h2, h3, h4, ?_⟩
  simp [h5, hs2]

theorem open_act {w : PW} {gs : List Group} (h : Act w gs) (k : Bytes)
    (ds : List Nat) (n : Nat) (deltas : List Nat) (hs : Stored 0 ds n deltas) :
    Act (w.open_ k n deltas (lastD ds)) (gs ++ [⟨k, ds⟩]) :=
  Or.inr ⟨gs, ⟨k, ds⟩, rfl, open_opened h k ds n deltas hs⟩

/-- **`Sink::extend` on a `PageWriter`**: more docs `ds` for the open group, their deltas counted
    from the group's last doc. -/
theorem extend_act {w : PW} {gs0 : List Group} {g : Group} (h : Opened w gs0 g) (hok : GOK (gs0 ++ [g]))
    (ds : List Nat) (n : Nat) (deltas : List Nat) (hs : Stored (lastD g.docs) ds n deltas) :
    Opened (w.extend g.key n deltas (lastD ds)) gs0 ⟨g.key, g.docs ++ ds⟩ ∧
    GOK (gs0 ++ [⟨g.key, g.docs ++ ds⟩]) := by
  obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
  obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
  have hg := hok g (by simp)
  refine ⟨?_, ?_⟩
  · unfold Opened
    simp only [extend]
    refine ⟨by simp [hs0], by simp [h1, hs2], ?_, ?_, h4, h5, h6, h7, by simp [h8, hs2]; omega⟩
    · simp [h2, hs3, deltaBytes_append, lastD]
    · rw [lastD_append _ _ hs0]
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hok x (by simp [hx])
    · refine ⟨by simp [hs0], ?_⟩
      rw [List.pairwise_append]
      refine ⟨hg.2, hs1.2, fun a ha b hb => ?_⟩
      exact Nat.le_trans (le_lastD hg.2 a ha) (hs1.1 b hb)

/-- **`PageWriter::finish` is `encodePage`**: the blob a writer in state `Act w gs` produces is the
    canonical blob of the group list it holds, for any list of at most `u16` tuples and groups. -/
theorem finish_act {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs)
    (ht : tot gs < 65536) (hn : gs.length < 65536) : w.finish = encodePage gs := by
  have hc := act_close h
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hc
  have htot : w.tuples = tot gs := by
    rcases h with h | ⟨gs0, g, rfl, h⟩
    · exact h.2.2.2.2.2.1
    · simp [tot_append, tot, h.2.2.2.2.2.2.2.2]
  by_cases hz : w.tuples = 0
  · have : gs = [] := by
      by_cases hne : gs = []
      · exact hne
      · have := tot_pos_of_ne hok hne; omega
    subst this
    simp [finish, hz, encodePage]
  · have hne : gs ≠ [] := by intro e; subst e; simp [tot] at htot; exact hz htot
    simp only [finish, hz, ↓reduceIte, encodePage, hne]
    rw [h2, h3, h4, h5]

/-! ## The byte count is exact -/

theorem varintLen_mono {a b : Nat} (h : a ≤ b) : varintLen a ≤ varintLen b := by
  have h1 := varintLen_pos b
  have := (varintLen_le_iff (varintLen b) b h1).1 (Nat.le_refl _)
  exact (varintLen_le_iff (varintLen b) a h1).2 (by omega)

theorem size_closeGroup (w : PW) : w.closeGroup.size = w.size := by
  unfold closeGroup size
  by_cases h : 0 < w.openDocs
  · simp [h, ← varintLen_eq]; omega
  · simp [h]

/-- **`PageWriter::size` is the length `finish` produces** (the Rust test `the_writer_counts_bytes_exactly`). -/
theorem size_eq_finish {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs)
    (ht : tot gs < 65536) (hn : gs.length < 65536) (hpos : 0 < w.tuples) : w.size = w.finish.length := by
  have hf := finish_act h hok ht hn
  have hc := act_close h
  obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hc
  have hne : w.tuples ≠ 0 := by omega
  simp only [finish, hne, ↓reduceIte]
  rw [← size_closeGroup]
  simp only [List.length_append, flatMap_u32le_length, Header.write, u16le, List.length_cons,
    List.length_nil, size, h0, Header.SIZE, Nat.lt_irrefl, ↓reduceIte]
  omega

theorem closeGroup_groups (w : PW) : w.closeGroup.groups = w.groups := by
  unfold closeGroup; split <;> rfl

theorem closeGroup_key (w : PW) : w.closeGroup.key = w.key := by
  unfold closeGroup; split <;> rfl

theorem head_length (e : Enc) (k : Bytes) :
    (e.head k).length = varintLen (e.shared k) + varintLen (k.length - e.shared k) + (k.length - e.shared k) := by
  simp [Enc.head, varintLen_eq]; omega

/-- **`PageWriter::cost` is exact**: tuple-ing `(key, doc)` grows the page by exactly `cost` bytes
    (the Rust test `the_writer_counts_bytes_exactly`; its premise is the debug assertion that a doc
    continuing a group does not go backwards). -/
theorem size_tuple {w : PW} {gs : List Group} (h : Act w gs) (k : Bytes) (d : Nat)
    (hd : w.continues k = true → w.lastDoc ≤ d) : (w.tuple k d).size = w.size + w.cost k d := by
  by_cases hc : w.continues k = true
  · have hc' := hc
    simp only [continues, decide_eq_true_eq] at hc'
    have hdl := hd hc
    have hpos : 0 < w.openDocs + 1 := by omega
    simp only [tuple, cost, hc, ↓reduceIte, size, hc'.1, hpos, List.length_append,
      ← varintLen_eq]
    have := varintLen_mono (show w.openDocs ≤ w.openDocs + 1 by omega)
    omega
  · have hc' : w.continues k = false := by simpa using hc
    have hH := openGroup_headed' h k
    have hC := act_close h
    obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hH
    obtain ⟨c0, c1, c2, c3, c4, c5, c6⟩ := hC
    have hg : w.groups = gs.length := by rw [← closeGroup_groups]; exact c4
    have hkey : w.key = lastKey gs := by rw [← closeGroup_key]; exact c6
    have hsz : w.size = 4 + 4 * (encGroups gs).offs.length + (encGroups gs).out.length := by
      rw [← size_closeGroup]; simp [size, c0, c2, c3, Header.SIZE]
    have hi := encGroups_i gs
    have hp := encGroups_prev gs
    have hshared : (encGroups gs).shared k = (if w.groups % RESTART_EVERY = 0 then 0 else commonPrefix w.key k) := by
      simp [Enc.shared, hi, hp, hg, hkey]
    have hnew : (w.tuple k d).size = Header.SIZE + 4 * (offsAfter (encGroups gs)).length +
        ((encGroups gs).out ++ (encGroups gs).head k).length + (varintLen 1 + (putVarint d).length) := by
      simp only [tuple, hc', Bool.false_eq_true, ↓reduceIte]
      simp only [size, h2, h3, h0, h1, List.nil_append]
      simp
    rw [hnew, hsz]
    simp only [cost, hc', Bool.false_eq_true, ↓reduceIte, headCost, offsAfter, hi, List.length_append,
      head_length, hshared, ← hg, ← varintLen_eq, Header.SIZE]
    have : varintLen 1 = 1 := by decide
    by_cases hm : w.groups % RESTART_EVERY = 0 <;> simp [hm, this] <;> omega

end PW

theorem lastD_mem {ds : List Nat} (h : ds ≠ []) : lastD ds ∈ ds := by
  rcases List.eq_nil_or_concat ds with rfl | ⟨L, x, rfl⟩
  · exact absurd rfl h
  · rw [List.concat_eq_append, PW.lastD_append_one]; simp

theorem groups_le_tot {gs : List Group} (h : GOK gs) : gs.length ≤ tot gs := by
  induction gs with
  | nil => simp [tot]
  | cons g gs ih =>
    obtain ⟨h1, _, h3⟩ := GOK_cons h
    have := ih h3
    have : 0 < g.docs.length := by cases hd : g.docs with | nil => exact absurd hd h1 | cons => simp
    simp only [tot, List.map_cons, List.sum_cons, List.length_cons] at *; omega

/-- A page is written by feeding its tuples to `PageWriter::tuple`. -/
def writeAll (w : PW) (ts : List Tup) : PW := ts.foldl (fun w t => w.tuple t.1 t.2) w

/-- **Writing sorted tuples keeps the writer an encoding of their groups**: feeding `ts` (sorted and
    distinct after what `gs` already holds) to `tuple` one by one leaves a writer that encodes a
    group list denoting `flat gs ++ ts`. -/
theorem writeAll_act : ∀ (ts : List Tup) (w : PW) (gs : List Group), PW.Act w gs → GOK gs →
    SS (flat gs ++ ts) → ∃ gs', PW.Act (writeAll w ts) gs' ∧ flat gs' = flat gs ++ ts ∧ GOK gs' := by
  intro ts
  induction ts with
  | nil => intro w gs h hok _; exact ⟨gs, h, by simp, hok⟩
  | cons t ts ih =>
    intro w gs h hok hss
    have hd : w.continues t.1 = true → w.lastDoc ≤ t.2 := by
      intro hc
      simp only [PW.continues, decide_eq_true_eq] at hc
      rcases h with h | ⟨gs0, g, rfl, h⟩
      · exact absurd h.1 (by omega)
      · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
        have hm : (g.key, lastD g.docs) ∈ flat (gs0 ++ [g]) := by
          rw [flat_append]
          apply List.mem_append_right
          simp only [flat, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_map]
          exact ⟨lastD g.docs, lastD_mem h0, rfl⟩
        have := (List.pairwise_append.1 (show (flat (gs0 ++ [g]) ++ t :: ts).Pairwise TupLt from hss)).2.2
          _ hm t (by simp)
        rw [h3]
        rcases this with h | ⟨h, h'⟩
        · have : g.key = t.1 := by rw [← h4]; exact hc.2.symm
          rw [this] at h; simp [lexLt_irrefl] at h
        · exact Nat.le_of_lt h'
    obtain ⟨gs1, ha, hf, hg1⟩ := PW.tuple_act h hok t.1 t.2 hd
    have hss' : SS (flat gs1 ++ ts) := by
      rw [hf]; simpa using hss
    obtain ⟨gs2, hb, hf2, hg2⟩ := ih (w.tuple t.1 t.2) gs1 ha hg1 hss'
    exact ⟨gs2, hb, by rw [hf2, hf]; simp, hg2⟩

/-- **Page round trip, writer side**: building a page from sorted, distinct tuples with `PageWriter`
    and reading it back with `PageTuples` gives the tuples again. -/
theorem entries_writeAll (ts : List Tup) (hss : SS ts) (hn : ts.length < 65536) :
    entries (writeAll {} ts).finish = ts := by
  obtain ⟨gs, ha, hf, hok⟩ := writeAll_act ts {} [] PW.act_init (by intro g hg; simp at hg) (by simpa [flat] using hss)
  have hf' : flat gs = ts := by simpa [flat] using hf
  have ht : tot gs = ts.length := by rw [← flat_length, hf']
  have hgl := groups_le_tot hok
  have hfin := PW.finish_act ha hok (by omega) (by omega)
  unfold entries
  show entries (writeAll {} ts).finish = ts
  rw [hfin]
  by_cases hne : gs = []
  · subst hne; simp [encodePage, entries, drain, PT.new, Header.read, PT.nextDoc, PT.nextGroup]
    simpa [flat] using hf'.symm
  · rw [entries_encodePage gs hok hne (by omega) (by omega), hf']

end StrLeaf
