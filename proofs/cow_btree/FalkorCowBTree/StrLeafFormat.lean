import FalkorCowBTree.StrLeafVarint

/-!
# The string page, part 2: the byte format and its reader (`str_leaf.rs`, #3738)

```text
leaf    := header offset:u32le{⌈groups / RESTART_EVERY⌉} group*
header  := tuples:u16le groups:u16le
group   := shared:varint suffix_len:varint suffix:[u8] docs:varint delta:varint{docs}
```

This file models the layout and the *reader* (`Header`, `read_group_head`, `restart_key`,
`PageTuples`), and defines the **logical spec of a page**: `entries blob`, the `(string, doc)`
tuples a page denotes, read by `PageTuples` exactly as `StrLeaf::tuples` does. `encodePage gs` is the
canonical blob of a group list; `entries_encodePage` is the round trip. The writer is in
`StrLeafWriter.lean`.

Modelling conventions (see `StrLeafVarint.lean`): a position `pos` into `blob` is the stream
`blob.drop pos`; a read past the end (a Rust panic, only on a corrupt page) reads `0` / an empty
stream (`rdV`), so every function here is total and the theorems are about pages the writer built.
-/

namespace StrLeaf

/-- `get_varint` as a total function: a read past the end (a panic in Rust) yields `(0, [])`. -/
def rdV (s : List Nat) : Nat × List Nat := (getVarint s).getD (0, [])

theorem rdV_put (v : Nat) (s : List Nat) : rdV (putVarint v ++ s) = (v, s) := by
  simp [rdV, getVarint_put]

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `common_prefix` [PROVEN] commonPrefix: take_commonPrefix, commonPrefix_le_left, commonPrefix_le_right, shared_ok (StrLeafFormat)
/-- `common_prefix`: how many leading bytes the two strings share. -/
def commonPrefix : Bytes → Bytes → Nat
  | a :: as, b :: bs => if a = b then 1 + commonPrefix as bs else 0
  | _, _ => 0

theorem commonPrefix_le_left : ∀ a b : Bytes, commonPrefix a b ≤ a.length
  | [], _ => by simp [commonPrefix]
  | _ :: _, [] => by simp [commonPrefix]
  | a :: as, b :: bs => by
    simp only [commonPrefix]; split
    · have := commonPrefix_le_left as bs; simp; omega
    · simp

theorem commonPrefix_le_right : ∀ a b : Bytes, commonPrefix a b ≤ b.length
  | [], _ => by simp [commonPrefix]
  | _ :: _, [] => by simp [commonPrefix]
  | a :: as, b :: bs => by
    simp only [commonPrefix]; split
    · have := commonPrefix_le_right as bs; simp; omega
    · simp

/-- What the shared prefix is: both strings start with the same `commonPrefix` bytes. -/
theorem take_commonPrefix : ∀ a b : Bytes, a.take (commonPrefix a b) = b.take (commonPrefix a b)
  | [], _ => by simp [commonPrefix]
  | _ :: _, [] => by simp [commonPrefix]
  | a :: as, b :: bs => by
    simp only [commonPrefix]; split
    · rename_i h; subst h
      have := take_commonPrefix as bs
      rw [Nat.add_comm 1, List.take_succ_cons, List.take_succ_cons, this]
    · simp

/-- Truncating the previous string to the shared prefix and appending the rest of the next one gives
    the next one (`key.truncate(shared); key.extend_from_slice(&key[shared..])`). -/
theorem take_append_drop_of (prev k : Bytes) (sh : Nat) (h : prev.take sh = k.take sh) :
    prev.take sh ++ k.drop sh = k := by rw [h]; exact List.take_append_drop sh k

/-! ## Groups: the decoded form of a page -/

/-- `Group`: one string and the docs that hold it. -/
structure Group where
  key : Bytes
  docs : List Nat
deriving Repr, DecidableEq, Inhabited

/-- The tuples a group list denotes, in order. -/
def flat (gs : List Group) : List Tup := gs.flatMap (fun g => g.docs.map (fun d => (g.key, d)))

/-- Total docs of a group list. -/
def tot (gs : List Group) : Nat := (gs.map (fun g => g.docs.length)).sum

theorem flat_length (gs : List Group) : (flat gs).length = tot gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih => simp [flat, tot] at *

theorem flat_append (a b : List Group) : flat (a ++ b) = flat a ++ flat b := by simp [flat]
theorem tot_append (a b : List Group) : tot (a ++ b) = tot a + tot b := by simp [tot, List.sum_append]

/-- A well-formed group list: strings strictly increasing, each group's docs non-empty and strictly
    increasing. -/
def GWF (gs : List Group) : Prop :=
  gs.Pairwise (fun a b => lexLt a.key b.key = true) ∧
  ∀ g ∈ gs, g.docs ≠ [] ∧ g.docs.Pairwise (· < ·)

/-- What the reader needs of a group list: every group has a doc, and a group's docs do not decrease
    (so each stored delta is a non-negative number). Strictness of both orders is `GWF`. -/
def GOK (gs : List Group) : Prop := ∀ g ∈ gs, g.docs ≠ [] ∧ g.docs.Pairwise (· ≤ ·)

theorem GWF.gok {gs : List Group} (h : GWF gs) : GOK gs := fun g hg =>
  ⟨(h.2 g hg).1, (h.2 g hg).2.imp Nat.le_of_lt⟩

/-- Docs as stored: varint deltas, the first from `base`. -/
def deltaBytes : Nat → List Nat → List Nat
  | _, [] => []
  | b, d :: ds => putVarint (d - b) ++ deltaBytes d ds

theorem deltaBytes_append (b : Nat) (xs ys : List Nat) :
    deltaBytes b (xs ++ ys) = deltaBytes b xs ++ deltaBytes (xs.getLastD b) ys := by
  induction xs generalizing b with
  | nil => simp [deltaBytes]
  | cons x xs ih => simp only [List.cons_append, deltaBytes, ih, List.getLastD_cons, List.append_assoc]

/-- The `last` of a list of docs (the page's `last_doc`), `0` for none. -/
def lastD (ds : List Nat) : Nat := ds.getLastD 0

/-! ## The canonical encoding of a group list -/

/-- State of the encoder while it walks the groups: index of the next group, the previous string,
    the data bytes so far, the restart offsets so far. -/
structure Enc where
  i : Nat
  prev : Bytes
  out : List Nat
  offs : List Nat

def Enc.init : Enc := ⟨0, [], [], []⟩

/-- `RESTART_EVERY`. -/
def RESTART_EVERY : Nat := 16

/-- The shared prefix a new group stores: none at a restart, else the prefix with the previous string
    (`open_group`). -/
def Enc.shared (e : Enc) (k : Bytes) : Nat :=
  if e.i % RESTART_EVERY = 0 then 0 else commonPrefix e.prev k

/-- A group's head: shared length, suffix length, suffix. -/
def Enc.head (e : Enc) (k : Bytes) : List Nat :=
  putVarint (e.shared k) ++ putVarint (k.length - e.shared k) ++ k.drop (e.shared k)

/-- A group's docs: how many, then their deltas. -/
def Group.tail (g : Group) : List Nat := putVarint g.docs.length ++ deltaBytes 0 g.docs

def Enc.step (e : Enc) (g : Group) : Enc :=
  { i := e.i + 1, prev := g.key, out := e.out ++ e.head g.key ++ g.tail,
    offs := if e.i % RESTART_EVERY = 0 then e.offs ++ [e.out.length] else e.offs }

def encGroups (gs : List Group) : Enc := gs.foldl Enc.step Enc.init

theorem encGroups_append_one (gs : List Group) (g : Group) :
    encGroups (gs ++ [g]) = (encGroups gs).step g := by simp [encGroups]

theorem foldl_i (gs : List Group) : ∀ e : Enc, (gs.foldl Enc.step e).i = e.i + gs.length := by
  induction gs with
  | nil => intro e; simp
  | cons g gs ih => intro e; simp [List.foldl_cons, ih, Enc.step]; omega

theorem encGroups_i (gs : List Group) : (encGroups gs).i = gs.length := by
  simp [encGroups, foldl_i, Enc.init]

/-- The previous string after a group list: the last one's. -/
def lastKey (gs : List Group) : Bytes := (gs.getLast?.map Group.key).getD []

theorem foldl_prev (gs : List Group) : ∀ e : Enc,
    (gs.foldl Enc.step e).prev = (gs.getLast?.map Group.key).getD e.prev := by
  induction gs with
  | nil => intro e; simp
  | cons g gs ih =>
    intro e
    rw [List.foldl_cons, ih]
    cases gs with
    | nil => simp [Enc.step]
    | cons g' gs' =>
      have hne : (g' :: gs').getLast? ≠ none := by simp
      cases hl : (g' :: gs').getLast? with
      | none => exact absurd hl hne
      | some x =>
        have : (g :: g' :: gs').getLast? = some x := by simpa [List.getLast?_cons_cons] using hl
        simp [hl, this]

theorem encGroups_prev (gs : List Group) : (encGroups gs).prev = lastKey gs := by
  simp [encGroups, foldl_prev, Enc.init, lastKey]

/-! ## The page layout -/

/-- `u32::to_le_bytes`. -/
def u32le (n : Nat) : List Nat := [n % 256, n / 256 % 256, n / 65536 % 256, n / 16777216 % 256]

/-- `u16::to_le_bytes`. -/
def u16le (n : Nat) : List Nat := [n % 256, n / 256 % 256]

/-- A page's header (`Header`): tuple and group counts. -/
structure Header where
  tuples : Nat
  groups : Nat
deriving Repr, DecidableEq

def Header.SIZE : Nat := 4

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Header::read` [PROVEN] Header.read: encodePage_read (StrLeafFormat), header_valid (StrLeafPage)
/-- `Header::read`: an empty blob is the empty page. -/
def Header.read (blob : List Nat) : Header :=
  if blob.isEmpty then ⟨0, 0⟩
  else ⟨blob.getD 0 0 + 256 * blob.getD 1 0, blob.getD 2 0 + 256 * blob.getD 3 0⟩

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Header::write` [PROVEN] Header.write: encodePage_read, new_encodePage (StrLeafFormat)
/-- `Header::write`: two `u16le`s (Rust `expect`s each to fit a `u16`; the theorems carry that bound). -/
def Header.write (h : Header) : List Nat := u16le h.tuples ++ u16le h.groups

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Header::restarts` [PROVEN] Header.restarts: encGroups_offs_length use in new_encodePage (StrLeafFormat)
/-- `Header::restarts`: `groups.div_ceil(RESTART_EVERY)`. -/
def Header.restarts (h : Header) : Nat := (h.groups + (RESTART_EVERY - 1)) / RESTART_EVERY

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Header::data` [PROVEN] Header.data: new_encodePage, encodePage_read (StrLeafFormat)
/-- `Header::data`: where the first group starts. -/
def Header.data (h : Header) : Nat := Header.SIZE + 4 * h.restarts

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Header::restart_offset` [PROVEN] Header.restartOffset: restartOffset_encodePage, offs_getElem?, drop_restart (StrLeafRestart)
/-- `Header::restart_offset`: `u32le` at `SIZE + 4 r`. -/
def Header.restartOffset (blob : List Nat) (r : Nat) : Nat :=
  let b := blob.drop (Header.SIZE + 4 * r)
  b.getD 0 0 + 256 * b.getD 1 0 + 65536 * b.getD 2 0 + 16777216 * b.getD 3 0

/-- What precedes a group's docs: shared prefix length, the stored suffix, the doc count
    (`GroupHead`; the `suffix` range is here the bytes it covers). -/
structure GroupHead where
  shared : Nat
  suffix : Bytes
  docs : Nat

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `read_group_head` [PROVEN] readGroupHead: readGroupHead_head, nextGroup_rep (StrLeafFormat)
/-- `read_group_head` on the stream at the group; also the stream left at its first doc. -/
def readGroupHead (s : List Nat) : GroupHead × List Nat :=
  let (shared, s1) := rdV s
  let (len, s2) := rdV s1
  let (docs, s3) := rdV (s2.drop len)
  (⟨shared, s2.take len, docs⟩, s3)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `restart_key` [PROVEN] restartKey: restartKey_encodePage, restart_rep, stream_restart (StrLeafRestart)
/-- `restart_key`: the whole string stored at restart `r`. -/
def restartKey (blob : List Nat) (h : Header) (r : Nat) : Bytes :=
  (readGroupHead (blob.drop (h.data + Header.restartOffset blob r))).1.suffix

/-- The blob of a group list: header, restart offsets, groups. Empty for no groups (`finish` with no
    tuples). -/
def encodePage (gs : List Group) : List Nat :=
  if gs = [] then []
  else
    let e := encGroups gs
    Header.write ⟨tot gs, gs.length⟩ ++ e.offs.flatMap u32le ++ e.out

/-! ## `PageTuples`: the lazy reader -/

/-- `PageTuples`: `rest` is `blob.drop pos`. -/
structure PT where
  rest : List Nat
  groupsLeft : Nat
  docsLeft : Nat
  doc : Nat
  key : Bytes

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::new` [PROVEN] PT.new: new_encodePage (StrLeafFormat)
/-- `PageTuples::new`. -/
def PT.new (blob : List Nat) : PT :=
  let h := Header.read blob
  ⟨blob.drop h.data, h.groups, 0, 0, []⟩

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::next_group` [PROVEN] PT.nextGroup: nextGroup_rep (StrLeafFormat)
/-- `PageTuples::next_group`: the next group's doc count (`none` past the last group) and the new
    state; its string is then in `key`. -/
def PT.nextGroup (p : PT) : Option Nat × PT :=
  if p.groupsLeft = 0 then (none, p)
  else
    let (hd, rest) := readGroupHead p.rest
    (some hd.docs, { rest := rest, groupsLeft := p.groupsLeft - 1, docsLeft := hd.docs, doc := 0,
                     key := p.key.take hd.shared ++ hd.suffix })

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::group_doc` [PROVEN] PT.groupDoc: groupDoc_rep (StrLeafFormat)
/-- `PageTuples::group_doc`: the current group's next doc. -/
def PT.groupDoc (p : PT) : Option Nat × PT :=
  if p.docsLeft = 0 then (none, p)
  else
    let (d, rest) := rdV p.rest
    (some (p.doc + d), { p with rest := rest, doc := p.doc + d, docsLeft := p.docsLeft - 1 })

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::next_doc` [PROVEN] PT.nextDoc: drain_rep, entries_encodePage (StrLeafFormat)
/-- `PageTuples::next_doc`: the next tuple's doc, its string then in `key`. -/
def PT.nextDoc (p : PT) : Option Nat × PT :=
  if p.docsLeft = 0 then
    match p.nextGroup with
    | (none, p') => (none, p')
    | (some _, p') => p'.groupDoc
  else p.groupDoc

/-- The loop `while let Some(d) = tuples.next_doc() { out.push((tuples.key(), d)) }`, with fuel. -/
def drain : Nat → PT → List Tup
  | 0, _ => []
  | n + 1, p =>
    match p.nextDoc with
    | (none, _) => []
    | (some d, p') => (p'.key, d) :: drain n p'

/-- **The logical spec of a page**: the `(string, doc)` tuples its blob denotes, in order
    (`StrLeaf::tuples`). Each tuple takes at least one byte, so `blob.length + 1` is ample fuel. -/
def entries (blob : List Nat) : List Tup := drain (blob.length + 1) (PT.new blob)

/-! ## Reading what the encoder wrote -/

/-- The stream a reader sees after the groups `gs` seen from `e`. -/
def stream (e : Enc) : List Group → List Nat
  | [] => []
  | g :: gs => e.head g.key ++ g.tail ++ stream (e.step g) gs

theorem foldl_out (gs : List Group) : ∀ e : Enc, (gs.foldl Enc.step e).out = e.out ++ stream e gs := by
  induction gs with
  | nil => intro e; simp [stream]
  | cons g gs ih => intro e; simp [List.foldl_cons, ih, stream, Enc.step, List.append_assoc]

/-- The reader is in step with a stream: it has read `base` of the current group's docs, `ds` remain
    (stored as deltas from `base`), and the groups `gs` follow, laid out from the encoder state `e`
    whose previous string is the current key. -/
def Rep (p : PT) (base : Nat) (ds : List Nat) (e : Enc) (gs : List Group) : Prop :=
  p.doc = base ∧ p.docsLeft = ds.length ∧ p.groupsLeft = gs.length ∧ e.prev = p.key ∧
  p.rest = deltaBytes base ds ++ stream e gs

theorem commonPrefix_shared (e : Enc) (k : Bytes) (hp : e.prev.take (e.shared k) = k.take (e.shared k)) :
    e.prev.take (e.shared k) ++ k.drop (e.shared k) = k := take_append_drop_of _ _ _ hp

theorem shared_ok (e : Enc) (k : Bytes) : e.prev.take (e.shared k) = k.take (e.shared k) := by
  unfold Enc.shared
  split
  · simp
  · exact take_commonPrefix _ _

theorem readGroupHead_head (e : Enc) (g : Group) (s : List Nat) :
    readGroupHead (e.head g.key ++ putVarint g.docs.length ++ s) =
      (⟨e.shared g.key, g.key.drop (e.shared g.key), g.docs.length⟩, s) := by
  have hl : (g.key.drop (e.shared g.key)).length = g.key.length - e.shared g.key := by simp
  simp only [Enc.head, readGroupHead, List.append_assoc]
  rw [rdV_put, rdV_put]
  simp only []
  have : (g.key.drop (e.shared g.key) ++ (putVarint g.docs.length ++ s)).drop (g.key.length - e.shared g.key)
       = putVarint g.docs.length ++ s := by
    rw [← hl, List.drop_left]
  rw [this, rdV_put, ← hl]
  simp

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::key` [PROVEN] PT.key: nextGroup_rep, groupDoc_rep (StrLeafFormat)
/-- `next_group` on an encoded stream reads back the next group's string and doc count. -/
theorem nextGroup_rep (p : PT) (e : Enc) (g : Group) (gs : List Group) (base : Nat) (hrep : Rep p base [] e (g :: gs)) :
    (p.nextGroup).1 = some g.docs.length ∧
    Rep (p.nextGroup).2 0 g.docs (e.step g) gs ∧ (p.nextGroup).2.key = g.key := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hrep
  have hne : p.groupsLeft ≠ 0 := by simp [h3]
  simp only [PT.nextGroup, hne, ↓reduceIte]
  have hs : p.rest = (e.head g.key ++ putVarint g.docs.length) ++ (deltaBytes 0 g.docs ++ stream (e.step g) gs) := by
    rw [h5]; simp [stream, Group.tail, deltaBytes, List.append_assoc]
  rw [hs, readGroupHead_head]
  have hk : p.key.take (e.shared g.key) ++ g.key.drop (e.shared g.key) = g.key := by
    rw [← h4]; exact commonPrefix_shared e g.key (shared_ok e g.key)
  dsimp only
  refine ⟨rfl, ?_, hk⟩
  refine ⟨rfl, by simp, by simp [h3], by simp [Enc.step, hk], by simp [Enc.step, h4]⟩

theorem groupDoc_rep (p : PT) (base d : Nat) (ds : List Nat) (e : Enc) (gs : List Group)
    (hbd : base ≤ d) (hrep : Rep p base (d :: ds) e gs) :
    (p.groupDoc).1 = some d ∧ Rep (p.groupDoc).2 d ds e gs ∧ (p.groupDoc).2.key = p.key := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hrep
  have hne : p.docsLeft ≠ 0 := by simp [h2]
  simp only [PT.groupDoc, hne, ↓reduceIte]
  have hs : p.rest = putVarint (d - base) ++ (deltaBytes d ds ++ stream e gs) := by
    rw [h5]; simp [deltaBytes]
  rw [hs, rdV_put]
  have hd : p.doc + (d - base) = d := by omega
  dsimp only
  rw [hd]
  refine ⟨rfl, ?_, trivial⟩
  refine ⟨rfl, by simp [h2], h3, h4, rfl⟩

/-- Tuples a reader at `Rep p base ds e gs` still has to yield, given the current key. -/
def remaining (k : Bytes) (ds : List Nat) (gs : List Group) : List Tup := ds.map (fun d => (k, d)) ++ flat gs

theorem GOK_cons {g : Group} {gs : List Group} (h : GOK (g :: gs)) :
    g.docs ≠ [] ∧ g.docs.Pairwise (· ≤ ·) ∧ GOK gs :=
  ⟨(h g (by simp)).1, (h g (by simp)).2, fun x hx => h x (by simp [hx])⟩

theorem tot_pos_of_ne {gs : List Group} (h : GOK gs) (hne : gs ≠ []) : 0 < tot gs := by
  cases gs with
  | nil => exact absurd rfl hne
  | cons g gs =>
    obtain ⟨h1, _, _⟩ := GOK_cons h
    simp only [tot, List.map_cons, List.sum_cons]
    have : 0 < g.docs.length := by cases hd : g.docs with | nil => exact absurd hd h1 | cons => simp
    omega

/-- Docs still to read do not decrease and are all `≥ base`. -/
def Inc (base : Nat) (ds : List Nat) : Prop := (∀ d ∈ ds, base ≤ d) ∧ ds.Pairwise (· ≤ ·)

/-- **The reader decodes the encoder's stream**: from any state in step with the stream, `next_doc`
    yields the remaining tuples, in order. -/
theorem drain_rep : ∀ (n : Nat) (p : PT) (base : Nat) (ds : List Nat) (e : Enc) (gs : List Group),
    GOK gs → Inc base ds → Rep p base ds e gs → ds.length + tot gs ≤ n →
    drain n p = remaining p.key ds gs := by
  intro n
  induction n with
  | zero =>
    intro p base ds e gs hg _ _ hn
    have h1 : ds = [] := List.eq_nil_of_length_eq_zero (by omega)
    have h2 : gs = [] := by
      by_cases hne : gs = []
      · exact hne
      · have := tot_pos_of_ne hg hne; omega
    subst h1; subst h2; simp [drain, remaining, flat]
  | succ n ih =>
    intro p base ds e gs hg hinc hrep hn
    cases ds with
    | cons d ds' =>
      have hbd : base ≤ d := hinc.1 d (by simp)
      obtain ⟨hd1, hd2, hd3⟩ := groupDoc_rep p base d ds' e gs hbd hrep
      have hnd : p.docsLeft ≠ 0 := by have := hrep.2.1; simp at this; omega
      have hnext : p.nextDoc = p.groupDoc := by simp [PT.nextDoc, hnd]
      rw [drain, hnext]
      generalize hq : p.groupDoc = q at hd1 hd2 hd3
      obtain ⟨qa, qp⟩ := q
      simp only at hd1 hd2 hd3
      subst hd1
      dsimp only
      have hinc' : Inc d ds' := by
        refine ⟨fun x hx => ?_, (List.pairwise_cons.1 hinc.2).2⟩
        exact (List.pairwise_cons.1 hinc.2).1 x hx
      have := ih qp d ds' e gs hg hinc' hd2 (by simp at hn; omega)
      simp only [this, hd3, remaining, List.map_cons, List.cons_append]
    | nil =>
      cases gs with
      | nil =>
        have hz : p.groupsLeft = 0 := by have := hrep.2.2.1; simpa using this
        have hnd : p.docsLeft = 0 := by have := hrep.2.1; simpa using this
        simp [drain, PT.nextDoc, hnd, PT.nextGroup, hz, remaining, flat]
      | cons g gs' =>
        obtain ⟨hdn, hdi, hg'⟩ := GOK_cons hg
        obtain ⟨ng1, ng2, ng3⟩ := nextGroup_rep p e g gs' base hrep
        have hnd : p.docsLeft = 0 := by have := hrep.2.1; simpa using this
        have hnext : p.nextDoc = ((p.nextGroup).2).groupDoc := by
          simp only [PT.nextDoc, hnd, ↓reduceIte]
          generalize p.nextGroup = q at ng1
          obtain ⟨qa, qp⟩ := q
          simp only at ng1
          subst ng1
          rfl
        cases hgd : g.docs with
        | nil => exact absurd hgd hdn
        | cons d ds'' =>
          rw [hgd] at ng2
          have hdpair := (List.pairwise_cons.1 (hgd ▸ hdi))
          obtain ⟨hd1, hd2, hd3⟩ := groupDoc_rep (p.nextGroup).2 0 d ds'' (e.step g) gs' (Nat.zero_le _) ng2
          rw [drain, hnext]
          generalize hq : ((p.nextGroup).2).groupDoc = q at hd1 hd2 hd3
          obtain ⟨qa, qp⟩ := q
          simp only at hd1 hd2 hd3
          subst hd1
          dsimp only
          have hinc' : Inc d ds'' :=
            ⟨fun x hx => hdpair.1 x hx, hdpair.2⟩
          have hn' : ds''.length + tot gs' ≤ n := by
            simp only [tot, List.map_cons, List.sum_cons, hgd, List.length_cons] at hn; simp only [tot]; omega
          have := ih qp d ds'' (e.step g) gs' hg' hinc' hd2 hn'
          rw [this, hd3, ng3]
          simp [remaining, flat, hgd]

/-! ## The round trip -/

theorem deltaBytes_length_ge (ds : List Nat) : ∀ b : Nat, ds.length ≤ (deltaBytes b ds).length := by
  induction ds with
  | nil => intro b; simp [deltaBytes]
  | cons d ds ih =>
    intro b
    have := ih d
    have := putVarint_len_pos (d - b)
    simp [deltaBytes]; omega

theorem stream_length_ge (gs : List Group) : ∀ e : Enc, tot gs ≤ (stream e gs).length := by
  induction gs with
  | nil => intro e; simp [tot, stream]
  | cons g gs ih =>
    intro e
    have := ih (e.step g)
    have := deltaBytes_length_ge g.docs 0
    simp only [stream, Group.tail, tot, List.map_cons, List.sum_cons, List.length_append] at *
    omega

/-- Restart offsets recorded: one per `RESTART_EVERY` groups, `⌈n / 16⌉`. -/
theorem foldl_offs_length (gs : List Group) : ∀ e : Enc,
    (gs.foldl Enc.step e).offs.length = e.offs.length + ((e.i + gs.length + 15) / 16 - (e.i + 15) / 16) := by
  induction gs with
  | nil => intro e; simp
  | cons g gs ih =>
    intro e
    rw [List.foldl_cons, ih]
    simp only [Enc.step, List.length_cons, RESTART_EVERY]
    by_cases h : e.i % 16 = 0 <;> simp [h] <;> omega

theorem encGroups_offs_length (gs : List Group) : (encGroups gs).offs.length = (gs.length + 15) / 16 := by
  simp [encGroups, foldl_offs_length, Enc.init]

theorem u16_read (n : Nat) (h : n < 65536) : n % 256 + 256 * (n / 256 % 256) = n := by omega

theorem flatMap_u32le_length (l : List Nat) : (l.flatMap u32le).length = 4 * l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [u32le] at *; omega

theorem encodePage_blob (gs : List Group) (hne : gs ≠ []) :
    encodePage gs = (u16le (tot gs) ++ u16le gs.length) ++ ((encGroups gs).offs.flatMap u32le ++ (encGroups gs).out) := by
  simp [encodePage, hne, Header.write, List.append_assoc]

theorem encodePage_read (gs : List Group) (hne : gs ≠ []) (ht : tot gs < 65536) (hn : gs.length < 65536) :
    Header.read (encodePage gs) = ⟨tot gs, gs.length⟩ := by
  rw [encodePage_blob gs hne]
  simp [Header.read, u16le, u16_read _ ht, u16_read _ hn]

theorem new_encodePage (gs : List Group) (hne : gs ≠ []) (ht : tot gs < 65536) (hn : gs.length < 65536) :
    PT.new (encodePage gs) = ⟨(encGroups gs).out, gs.length, 0, 0, []⟩ := by
  have hrd := encodePage_read gs hne ht hn
  have hdata : (Header.read (encodePage gs)).data = 4 + 4 * (encGroups gs).offs.length := by
    rw [hrd]; simp [Header.data, Header.restarts, Header.SIZE, RESTART_EVERY, encGroups_offs_length]
  simp only [PT.new, hrd]
  rw [← hrd, hdata, encodePage_blob gs hne, List.drop_append]
  have h4 : (u16le (tot gs) ++ u16le gs.length).length = 4 := by simp [u16le]
  rw [h4, List.drop_of_length_le (by omega)]
  have h5 : 4 + 4 * (encGroups gs).offs.length - 4 = ((encGroups gs).offs.flatMap u32le).length := by
    rw [flatMap_u32le_length]; omega
  rw [h5, List.drop_append, List.drop_of_length_le (by omega)]
  simp [hrd]

/-- **Round trip of the page layout**: the tuples `entries` reads out of `encodePage gs` are exactly
    `flat gs`: every `(string, doc)` of the group list, in order. Needs the u16 header counts to fit
    (`Header::write` `expect`s that). -/
theorem entries_encodePage (gs : List Group) (hg : GOK gs) (hne : gs ≠ [])
    (ht : tot gs < 65536) (hn : gs.length < 65536) : entries (encodePage gs) = flat gs := by
  have hpt := new_encodePage gs hne ht hn
  have hrep : Rep (PT.new (encodePage gs)) 0 [] Enc.init gs := by
    rw [hpt]
    refine ⟨rfl, rfl, rfl, rfl, ?_⟩
    simp [encGroups, foldl_out, Enc.init, deltaBytes]
  have hlen : tot gs ≤ (encodePage gs).length := by
    rw [encodePage_blob gs hne]
    have := stream_length_ge gs Enc.init
    have h2 : (encGroups gs).out = stream Enc.init gs := by simp [encGroups, foldl_out, Enc.init]
    simp only [List.length_append]; rw [h2]; omega
  unfold entries
  rw [drain_rep (encodePage gs).length.succ _ 0 [] Enc.init gs hg ⟨by simp, List.Pairwise.nil⟩ hrep (by simp; omega)]
  rw [hpt]; simp [remaining]

end StrLeaf
