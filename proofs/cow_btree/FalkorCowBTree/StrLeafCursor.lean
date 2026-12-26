import FalkorCowBTree.StrLeafPage
import FalkorCowBTree.StrLeafRestart
import FalkorCowBTree.Cursor

/-!
# The string cursor (`str_cursor.rs`): `StrRange`, `StrRanges`, `PageTree::range` / `point`

The lazy cursor over the string tree. It owns a snapshot, descends the branches by their separators
(`Branch::child_index`), and inside a page binary-searches the restart points (`seek_restart`)
before decoding forward (`load_group`, `skip_group`, `past_hi`).

## Model

* A `Bound` is `Bound<ArcStr>` over the string's bytes; `<`/`<=` on strings are `lexLt`/`lexLe`.
* The tree is `SNode` (a page blob, or a branch of separators and children) with the height as a
  ghost parameter (as in `Model.lean`), so Lean sees structural recursion where Rust has `loop`.
* `StrRange` is `Cur`: `path` (the branches from the root with the child taken in each, top of the
  stack first), `page`, `at_` (`PagePos`), `hi`, `done`. A `PagePos` is a `PT` (`StrLeafFormat.lean`):
  its `pos` is the stream `blob.drop pos`, so `read_group_head(blob, &mut pos)` is `readGroupHead
  at_.rest`, `prev_doc` is `PT.doc`.
* `partition_point` is a count of the true prefix of a monotone predicate (as in `Model.lean`);
  `childIndex_eq_count` shows that on sorted separators it is the number of separators `<=` the
  target.
* The `while`/`loop` constructs are recursive functions whose termination is by the weight of the
  path (every page change strictly drops it) and the groups left.

## What is proved

* `StrLeafRestart.lean`: the restart table (`Header::restart_offset`, `restart_key`).
* `bsearch_spec`, `seekRestart_spec` (**`seek_restart`**): the search finds the partition point of
  the restart keys; the cursor lands on a restart whose preceding groups all come before `lo`, and
  fewer than a restart interval of groups from there come before `lo`.
* `enter_spec` (**`enter`**), `nextPageAux_rest` / `nextPage_spec` / `nextPage_rest` (**`next_page`**:
  moves to the next leaf in order), `loadGroup_spec` / `load_group_spec` (**`load_group`**),
  `skipGroup_spec` (**`skip_group`**), `pastHi_spec` (**`past_hi`**): the steps preserve the tuples the
  cursor still has to visit (`Rel`), and `childIndex_eq_count` (**`Branch::child_index`**).
* `skipLoop_spec`, `new_spec` (**`StrRange::new`**): the cursor lands on the first tuple at or after `lo`:
  its remaining tuples are `(toList root).dropWhile before_lo`.
* `next_spec` (**`Iterator::next`**), `range_yields`: the docs it yields until `None` are exactly
  those of the tuples whose string lies in the range, in `(string, doc)` order.
* `PageTree.range_yields`, `PageTree.point_yields` (**`PageTree::range`/`point`**): `point k` is the
  range `[k, k]`, the tuples with string `k`.
* `StrRanges`: `rs_yields` (`new`/`next`): the docs of the disjoint ranges, concatenated, each
  range opened only when the one before it is spent, over the one snapshot.
-/

namespace StrLeaf

/-! ## Bounds and tuple order -/

/-- `Bound<ArcStr>`, over the string's bytes. -/
inductive Bound where
  | included (k : Bytes)
  | excluded (k : Bytes)
  | unbounded

/-- Byte-slice `<=`. -/
def lexLe (a b : Bytes) : Bool := lexLt a b || decide (a = b)

/-- The `before_lo` closure of `StrRange::new`. -/
def keyBeforeLo : Bound → Bytes → Bool
  | .included k, key => lexLt key k
  | .excluded k, key => lexLe key k
  | .unbounded, _ => false

/-- The test of `StrRange::past_hi`. -/
def keyPastHi : Bound → Bytes → Bool
  | .included k, key => lexLt k key
  | .excluded k, key => lexLe k key
  | .unbounded, _ => false

/-- `2^64`: docs are `u64`. -/
def W64 : Nat := 18446744073709551616

/-- Rust's tuple `<=` on `(&key, doc)`. -/
def tupLe (a b : Tup) : Bool := lexLt a.1 b.1 || (decide (a.1 = b.1) && decide (a.2 ≤ b.2))

/-- `Branch::child_index`: the number of separators `<=` `(key, doc)`, as the length of the true
    prefix of `sep <= (key, doc)` (`partition_point` of a monotone predicate). -/
def childIndex (seps : List Tup) (k : Bytes) (d : Nat) : Nat :=
  (seps.takeWhile (fun s => tupLe s (k, d))).length

/-- The child `StrRange::new` takes in a branch: `Included(k)` routes with doc `0`, `Excluded(k)`
    with `u64::MAX`, `Unbounded` takes the first. -/
def routeIdx : Bound → List Tup → Nat
  | .included k, seps => childIndex seps k 0
  | .excluded k, seps => childIndex seps k (W64 - 1)
  | .unbounded, _ => 0

/-! ## The tree and the cursor state -/

/-- `Node<StrLeaf>`: a page's blob, or a branch with its separators and children. -/
inductive SNode where
  | leaf : List Nat → SNode
  | branch : List Tup → List SNode → SNode

instance : Inhabited SNode := ⟨.leaf []⟩

/-- A path frame: the height of the children, the branch's children, and the child taken. -/
abbrev Frame := Nat × List SNode × Nat

/-- Node count at height `h`, the termination measure. -/
def size : Nat → SNode → Nat
  | _, .leaf _ => 1
  | 0, .branch _ _ => 1
  | h + 1, .branch _ cs => 1 + (cs.map (size h)).sum

/-- What a frame still has to visit: the siblings after the child taken. -/
def frameWeight (f : Frame) : Nat := ((f.2.1.drop (f.2.2 + 1)).map (size f.1)).sum
def stackWeight (s : List Frame) : Nat := (s.map frameWeight).sum

/-- `StrRange`: the path from the root, the current page, where the cursor is in it (`PagePos`), the
    upper bound, and whether it is spent. -/
structure Cur where
  path : List Frame
  page : Option (List Nat)
  at_ : PT
  hi : Bound
  done : Bool

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `StrRange::enter` [PROVEN] Cur.enter: enter_spec, PRep_new (StrLeafCursor)
/-- `StrRange::enter`. -/
def Cur.enter (c : Cur) (page : List Nat) : Cur :=
  let h := Header.read page
  { c with at_ := ⟨page.drop h.data, h.groups, 0, 0, []⟩, page := some page }

/-- Descend to a leaf, taking child `pick seps` in each branch (the two `loop`s of `new` and
    `next_page`); returns the path and the leaf's page. Height `0` on a branch is a malformed tree. -/
def descendBy (pick : List Tup → Nat) : Nat → SNode → List Frame → List Frame × List Nat
  | _, .leaf b, path => (path, b)
  | 0, .branch _ _, path => (path, [])
  | h + 1, .branch seps cs, path =>
    descendBy pick h (cs.getD (pick seps) default) ((h, cs, pick seps) :: path)

/-- `next_page`'s pops and descent: the new path and the page entered, `none` when the path is
    spent. -/
def nextPageAux : List Frame → List Frame × Option (List Nat)
  | [] => ([], none)
  | (h, cs, c) :: path =>
    if c + 1 < cs.length then
      let r := descendBy (fun _ => 0) h (cs.getD (c + 1) default) ((h, cs, c + 1) :: path)
      (r.1, some r.2)
    else nextPageAux path

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `StrRange::next_page` [PROVEN] Cur.nextPage: nextPage_spec, nextPage_rest, nextPageAux_rest (StrLeafCursor)
/-- `StrRange::next_page`. -/
def Cur.nextPage (c : Cur) : Bool × Cur :=
  match nextPageAux c.path with
  | (p, none) => (false, { c with path := p })
  | (p, some b) => (true, Cur.enter { c with path := p } b)

theorem size_leaf (h : Nat) (b : List Nat) : size h (.leaf b) = 1 := by cases h <;> rfl

theorem size_getD_drop (h : Nat) : ∀ (cs : List SNode) (c : Nat),
    size h (cs.getD c default) + ((cs.drop (c + 1)).map (size h)).sum ≤ (cs.map (size h)).sum + 1
  | [], c => by simp [size_leaf, default]
  | x :: xs, 0 => by simp
  | x :: xs, c + 1 => by
    have := size_getD_drop h xs c
    simp only [List.getD_cons_succ, List.drop_succ_cons, List.map_cons, List.sum_cons]
    omega

theorem descendBy_weight (pick : List Tup → Nat) (h : Nat) : ∀ (n : SNode) (path : List Frame),
    stackWeight (descendBy pick h n path).1 < stackWeight path + size h n := by
  induction h with
  | zero => intro n path; cases n <;> simp [descendBy, size]
  | succ h ih =>
    intro n path
    cases n with
    | leaf b => simp [descendBy, size]
    | branch seps cs =>
      simp only [descendBy]
      have := ih (cs.getD (pick seps) default) ((h, cs, pick seps) :: path)
      have h2 := size_getD_drop h cs (pick seps)
      simp only [stackWeight, frameWeight, List.map_cons, List.sum_cons, size] at this h2 ⊢
      omega

theorem nextPageAux_weight : ∀ (path p' : List Frame) (b : List Nat),
    nextPageAux path = (p', some b) → stackWeight p' < stackWeight path
  | [], p', b, h => by simp [nextPageAux] at h
  | (h, cs, c) :: path, p', b, hn => by
    unfold nextPageAux at hn
    split at hn
    · rename_i hc
      simp only [Prod.mk.injEq] at hn
      obtain ⟨rfl, _⟩ := hn
      have := descendBy_weight (fun _ => 0) h (cs.getD (c + 1) default) ((h, cs, c + 1) :: path)
      have hd : cs.drop (c + 1) = cs[c + 1] :: cs.drop (c + 1 + 1) := List.drop_eq_getElem_cons hc
      have hg : cs.getD (c + 1) default = cs[c + 1] := by simp [hc]
      simp only [hg] at this ⊢
      simp only [stackWeight, frameWeight, List.map_cons, List.sum_cons] at this ⊢
      rw [hd]; simp only [List.map_cons, List.sum_cons]
      omega
    · have := nextPageAux_weight path p' b hn
      simp only [stackWeight, List.map_cons, List.sum_cons] at this ⊢
      omega

theorem nextPage_weight (c c' : Cur) (h : c.nextPage = (true, c')) :
    stackWeight c'.path < stackWeight c.path := by
  unfold Cur.nextPage at h
  split at h
  · simp at h
  · rename_i p b hp
    simp only [Prod.mk.injEq, true_and] at h
    subst h
    exact nextPageAux_weight _ _ _ hp

/-- The tail of `StrRange::load_group` once the page has a group left: read its head, rebuild the
    string from the shared prefix, set the doc count. -/
def Cur.readGroup (c : Cur) : Cur :=
  let hd := readGroupHead c.at_.rest
  { c with at_ := { rest := hd.2, groupsLeft := c.at_.groupsLeft - 1, docsLeft := hd.1.docs, doc := 0,
                    key := c.at_.key.take hd.1.shared ++ hd.1.suffix } }

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `StrRange::load_group` [PROVEN] Cur.loadGroup: loadGroup_spec, load_group_spec (StrLeafCursor)
/-- `StrRange::load_group`: move to the next page while this one has no group left, then read the next
    group; `false` when the tree is spent. -/
def Cur.loadGroup (c : Cur) : Bool × Cur :=
  if c.at_.groupsLeft = 0 then
    match hn : c.nextPage with
    | (false, c') => (false, c')
    | (true, c') => c'.loadGroup
  else (true, c.readGroup)
termination_by stackWeight c.path
decreasing_by exact nextPage_weight c c' hn

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `StrRange::skip_group` [PROVEN] Cur.skipGroup: skipGroup_spec (StrLeafCursor)
/-- `StrRange::skip_group`: read past the current group's docs, then load the next group. -/
def Cur.skipGroup (c : Cur) : Bool × Cur :=
  Cur.loadGroup { c with at_ := { c.at_ with rest := skipN c.at_.docsLeft c.at_.rest, docsLeft := 0 } }

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `StrRange::past_hi` [PROVEN] Cur.pastHi: pastHi_spec, keyPastHi_included (StrLeafCursor)
/-- `StrRange::past_hi`. -/
def Cur.pastHi (c : Cur) : Bool := keyPastHi c.hi c.at_.key

/-- What a successful `load_group` leaves: the path weight drops, or the path stays and a group
    is consumed. -/
def Meas (c : Cur) : Nat × Nat := (stackWeight c.path, c.at_.groupsLeft)

theorem loadGroup_meas : ∀ (w : Nat) (c c' : Cur), stackWeight c.path = w → c.loadGroup = (true, c') →
    Prod.Lex (· < ·) (· < ·) (Meas c') (Meas c) := by
  intro w
  induction w using Nat.strongRecOn with
  | ind w ih =>
    intro c c' hw h
    unfold Cur.loadGroup at h
    split at h
    · rename_i hz
      split at h
      · simp at h
      · rename_i c1 hn
        have hlt := nextPage_weight c c1 hn
        have := ih (stackWeight c1.path) (by omega) c1 c' rfl h
        rcases (Prod.lex_def.1 this) with h1 | ⟨h1, _⟩
        · exact Prod.lex_def.2 (Or.inl (by simp only [Meas] at h1 ⊢; omega))
        · exact Prod.lex_def.2 (Or.inl (by simp only [Meas] at h1 ⊢; omega))
    · rename_i hnz
      simp only [Prod.mk.injEq, true_and] at h
      subst h
      refine Prod.lex_def.2 (Or.inr ⟨rfl, ?_⟩)
      simp only [Meas, Cur.readGroup]
      omega

theorem skipGroup_meas (c c' : Cur) (h : c.skipGroup = (true, c')) :
    Prod.Lex (· < ·) (· < ·) (Meas c') (Meas c) := by
  have := loadGroup_meas _ _ c' rfl h
  simpa [Meas] using this

/-- The doc-reading arm of `Iterator::next`: `prev_doc += get_varint(..)`, `docs_left -= 1`. -/
def Cur.readDoc (c : Cur) : Option Nat × Cur :=
  let r := rdV c.at_.rest
  let doc := c.at_.doc + r.1
  (some doc, { c with at_ := { c.at_ with rest := r.2, doc := doc, docsLeft := c.at_.docsLeft - 1 } })

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs `<StrRange<BRANCH_MAX> as Iterator>::next` [PROVEN] Cur.next: next_spec, range_yields (StrLeafCursor)
/-- `Iterator::next` of `StrRange`: the next doc, and the cursor after it. -/
def Cur.next (c : Cur) : Option Nat × Cur :=
  if c.done then (none, c)
  else if c.at_.docsLeft > 0 then c.readDoc
  else
    match hl : c.loadGroup with
    | (false, c') => (none, { c' with done := true })
    | (true, c') => if c'.pastHi then (none, { c' with done := true }) else c'.next
termination_by Meas c
decreasing_by exact loadGroup_meas _ c c' rfl hl

/-- The loop of `StrRange::new` that skips whole groups while their string comes before `lo`, then
    checks `past_hi`. -/
def Cur.skipLoop (lo : Bound) (c : Cur) : Cur :=
  if keyBeforeLo lo c.at_.key then
    match hs : c.skipGroup with
    | (false, c') => { c' with done := true }
    | (true, c') => c'.skipLoop lo
  else if c.pastHi then { c with done := true } else c
termination_by Meas c
decreasing_by exact skipGroup_meas c c' hs

/-- The binary search of `seek_restart`: the first restart in `[lo, hi)` that does not come before
    `lo` (`before j` is `before_lo(restart_key(blob, h, j))`); `hi` if there is none. -/
def bsearch (before : Nat → Bool) (lo hi : Nat) : Nat :=
  if lo < hi then
    if before (lo + (hi - lo) / 2) then bsearch before (lo + (hi - lo) / 2 + 1) hi
    else bsearch before lo (lo + (hi - lo) / 2)
  else lo
termination_by hi - lo

/-- The jump of `seek_restart` to restart `r`: the position is the restart's offset, the groups
    left are those from group `16 r`, the key is cleared. -/
def Cur.restartTo (c : Cur) (blob : List Nat) (r : Nat) : Cur :=
  let h := Header.read blob
  { c with at_ := { c.at_ with rest := blob.drop (h.data + Header.restartOffset blob r),
                               groupsLeft := h.groups - r * RESTART_EVERY, key := [] } }

/-- `StrRange::seek_restart`: jump to the last restart whose string comes before `lo`. -/
def Cur.seekRestart (c : Cur) (before : Bytes → Bool) : Cur :=
  let blob := c.page.getD []
  let h := Header.read blob
  let lo := bsearch (fun j => before (restartKey blob h j)) 0 h.restarts
  if lo > 1 then c.restartTo blob (lo - 1) else c

/-- `StrRange::new`: descend to the page holding the first tuple at or after `lo`, enter it, seek
    its restart, then load and skip groups until the string is not before `lo`. -/
def Cur.new (H : Nat) (root : SNode) (lo hi : Bound) : Cur :=
  let r := descendBy (routeIdx lo) H root []
  let it := Cur.enter { path := r.1, page := none, at_ := ⟨[], 0, 0, 0, []⟩, hi := hi, done := false } r.2
  let it := match lo with
    | .unbounded => it
    | _ => it.seekRestart (keyBeforeLo lo)
  match it.loadGroup with
  | (false, it) => { it with done := true }
  | (true, it) => it.skipLoop lo

/-! ## Tuple order -/

theorem tupLe_iff (a b : Tup) : tupLe a b = true ↔ ¬ TupLt b a := by
  unfold tupLe TupLt
  constructor
  · intro h hc
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with h | ⟨he, hd⟩ <;> rcases hc with hc | ⟨he', hd'⟩
    · have := lexLt_asymm _ _ h; simp [hc] at this
    · rw [he'] at h; simp [lexLt_irrefl] at h
    · rw [he] at hc; simp [lexLt_irrefl] at hc
    · omega
  · intro h
    simp only [not_or, not_and] at h
    obtain ⟨h1, h2⟩ := h
    by_cases he : a.1 = b.1
    · have := h2 he.symm
      simp [he, show a.2 ≤ b.2 by omega]
    · rcases lexLt_total a.1 b.1 he with h3 | h3
      · simp [h3]
      · simp [h3] at h1

theorem TupLt_of_lt_le {a b c : Tup} (h1 : TupLt a b) (h2 : tupLe b c = true) : TupLt a c := by
  unfold tupLe at h2
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h2
  unfold TupLt at *
  rcases h2 with h2 | ⟨he, hd⟩ <;> rcases h1 with h1 | ⟨he', hd'⟩
  · exact Or.inl (lexLt_trans _ _ _ h1 h2)
  · exact Or.inl (he' ▸ h2)
  · exact Or.inl (he ▸ h1)
  · exact Or.inr ⟨he'.trans he, by omega⟩

theorem TupLt_of_lt_notLt {a b c : Tup} (h1 : TupLt a b) (h2 : ¬ TupLt c b) : TupLt a c :=
  TupLt_of_lt_le h1 ((tupLe_iff b c).2 h2)

theorem TupLt_of_le_lt {a b c : Tup} (h1 : tupLe a b = true) (h2 : TupLt b c) : TupLt a c := by
  unfold tupLe at h1
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h1
  unfold TupLt at *
  rcases h1 with h1 | ⟨he, hd⟩ <;> rcases h2 with h2 | ⟨he', hd'⟩
  · exact Or.inl (lexLt_trans _ _ _ h1 h2)
  · exact Or.inl (he' ▸ h1)
  · exact Or.inl (he ▸ h2)
  · exact Or.inr ⟨he.trans he', by omega⟩

/-! ## Routing: what `child_index` and `before_lo` say about the children -/

/-- `lo`'s routing target: the tuple `child_index` is asked about. -/
def target : Bound → Tup
  | .included k => (k, 0)
  | .excluded k => (k, W64 - 1)
  | .unbounded => ([], 0)

theorem before_route1 (lo : Bound) (hl : lo ≠ .unbounded) (t s : Tup) (h1 : TupLt t s)
    (h2 : tupLe s (target lo) = true) : keyBeforeLo lo t.1 = true := by
  have h3 := TupLt_of_lt_le h1 h2
  cases lo with
  | unbounded => exact absurd rfl hl
  | included k =>
    unfold TupLt at h3
    simp only [target] at h3
    rcases h3 with h3 | ⟨_, h3⟩
    · simpa [keyBeforeLo] using h3
    · omega
  | excluded k =>
    unfold TupLt at h3
    simp only [target] at h3
    rcases h3 with h3 | ⟨h3, _⟩
    · simp [keyBeforeLo, lexLe, h3]
    · simp [keyBeforeLo, lexLe, h3]

theorem before_route2 (lo : Bound) (t s : Tup) (hd : t.2 < W64) (h1 : TupLt (target lo) s)
    (h2 : ¬ TupLt t s) (hl : lo ≠ .unbounded) : keyBeforeLo lo t.1 = false := by
  have h3 := TupLt_of_lt_notLt h1 h2
  cases lo with
  | unbounded => exact absurd rfl hl
  | included k =>
    unfold TupLt at h3
    simp only [target] at h3
    rcases h3 with h3 | ⟨h3, _⟩
    · simpa [keyBeforeLo] using lexLt_asymm _ _ h3
    · simp [keyBeforeLo, ← h3, lexLt_irrefl]
  | excluded k =>
    unfold TupLt at h3
    simp only [target, W64] at h3 hd
    rcases h3 with h3 | ⟨_, h3⟩
    · have := lexLt_asymm _ _ h3
      have h4 : t.1 ≠ k := by intro he; rw [he] at h3; simp [lexLt_irrefl] at h3
      simp [keyBeforeLo, lexLe, this, h4]
    · omega

/-! ## The well-formed tree -/

/-- The siblings of a branch, with its separators: the first child holds tuples `<` the first
    separator, every tuple of the later children is `>=` it, and so on down the list. -/
def ChainOf (P : SNode → Prop) (tl : SNode → List Tup) : List Tup → List SNode → Prop
  | [], [c] => P c
  | s :: ss, c :: cs =>
    P c ∧ (∀ t ∈ tl c, TupLt t s) ∧ (∀ t ∈ (cs.map tl).flatten, ¬ TupLt t s) ∧ ChainOf P tl ss cs
  | _, _ => False

/-- All tuples of a node at height `h`, in stored order. -/
def toList : Nat → SNode → List Tup
  | _, .leaf b => entries b
  | 0, .branch _ _ => []
  | h + 1, .branch _ cs => (cs.map (toList h)).flatten

/-- A well-formed string tree of height `h`: leaves are canonical pages (docs below `2^64`, under 4 GiB,
    which the page writer `expect`s), and the
    separators of every branch (strictly increasing, as `partition_point` needs) route: everything
    in child `i` is below separator `i`, everything after child `i` is at or above it. -/
def TWF : Nat → SNode → Prop
  | 0, .leaf b => (∃ ts, Valid b ts) ∧ (∀ t ∈ entries b, t.2 < W64) ∧ b.length < 4294967296
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch seps cs => SS seps ∧ ChainOf (TWF h) (toList h) seps cs

theorem chain_len {P tl} : ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs → cs.length = seps.length + 1
  | [], [c], _ => rfl
  | [], [], h => by simp [ChainOf] at h
  | [], _ :: _ :: _, h => by simp [ChainOf] at h
  | s :: ss, [], h => by simp [ChainOf] at h
  | s :: ss, c :: cs, h => by
    have := chain_len h.2.2.2
    simp [this]

theorem chain_mem {P tl} : ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs → ∀ c ∈ cs, P c
  | [], [c], h, x, hx => by simp at hx; subst hx; exact h
  | [], [], h, _, _ => by simp [ChainOf] at h
  | [], _ :: _ :: _, h, _, _ => by simp [ChainOf] at h
  | s :: ss, [], h, _, _ => by simp [ChainOf] at h
  | s :: ss, c :: cs, h, x, hx => by
    rcases List.mem_cons.1 hx with rfl | hx
    · exact h.1
    · exact chain_mem h.2.2.2 x hx

/-- Sorted children separated by the chain make one sorted list. -/
theorem chain_sorted {P tl} (hP : ∀ c, P c → SS (tl c)) :
    ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs → SS (cs.map tl).flatten
  | [], [c], h => by simpa [SS] using hP c h
  | [], [], h => by simp [ChainOf] at h
  | [], _ :: _ :: _, h => by simp [ChainOf] at h
  | s :: ss, [], h => by simp [ChainOf] at h
  | s :: ss, c :: cs, h => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    have ih := chain_sorted hP h4
    simp only [List.map_cons, List.flatten_cons, SS]
    rw [List.pairwise_append]
    refine ⟨hP c h1, ih, fun a ha b hb => ?_⟩
    exact TupLt_of_lt_notLt (h2 a ha) (h3 b hb)

theorem chain_dom {P tl} (hP : ∀ c, P c → ∀ t ∈ tl c, t.2 < W64) :
    ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs → ∀ t ∈ (cs.map tl).flatten, t.2 < W64 := by
  intro seps cs h t ht
  simp only [List.mem_flatten, List.mem_map] at ht
  obtain ⟨l, ⟨c, hc, rfl⟩, hl⟩ := ht
  exact hP c (chain_mem h c hc) t hl

theorem TWF_props : ∀ (h : Nat) (n : SNode), TWF h n → SS (toList h n) ∧ ∀ t ∈ toList h n, t.2 < W64
  | 0, .leaf b, hw => by
    obtain ⟨⟨ts, hv⟩, hd, _⟩ := hw
    exact ⟨by simpa [toList, hv.entries] using hv.ss, by simpa [toList] using hd⟩
  | 0, .branch _ _, hw => by simp [TWF] at hw
  | _ + 1, .leaf _, hw => by simp [TWF] at hw
  | h + 1, .branch seps cs, hw => by
    obtain ⟨_, hc⟩ := hw
    refine ⟨chain_sorted (fun c hc => (TWF_props h c hc).1) hc, ?_⟩
    simpa [toList] using chain_dom (fun c hc => (TWF_props h c hc).2) hc

theorem routeIdx_eq (lo : Bound) (hl : lo ≠ .unbounded) (seps : List Tup) :
    routeIdx lo seps = (seps.takeWhile (fun s => tupLe s (target lo))).length := by
  cases lo with
  | unbounded => exact absurd rfl hl
  | included k => rfl
  | excluded k => rfl

theorem takeWhile_length_le {α} (p : α → Bool) : ∀ l : List α, (l.takeWhile p).length ≤ l.length
  | [] => by simp
  | a :: l => by
    simp only [List.takeWhile_cons]; split
    · have := takeWhile_length_le p l; simp; omega
    · simp

theorem routeIdx_lt (lo : Bound) (seps : List Tup) : routeIdx lo seps < seps.length + 1 := by
  cases lo with
  | unbounded => simp [routeIdx]
  | included k => have := takeWhile_length_le (fun s => tupLe s (k, 0)) seps; simp only [routeIdx, childIndex]; omega
  | excluded k => have := takeWhile_length_le (fun s => tupLe s (k, W64 - 1)) seps; simp only [routeIdx, childIndex]; omega

theorem chain_route_aux (lo : Bound) (hl : lo ≠ .unbounded) {P tl} :
    ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs →
      (∀ t ∈ (cs.map tl).flatten, t.2 < W64) →
      (seps.takeWhile (fun s => tupLe s (target lo))).length < cs.length ∧
      (∀ t ∈ ((cs.take (seps.takeWhile (fun s => tupLe s (target lo))).length).map tl).flatten,
          keyBeforeLo lo t.1 = true) ∧
      (∃ x, cs[(seps.takeWhile (fun s => tupLe s (target lo))).length]? = some x ∧ P x) ∧
      (∀ t ∈ ((cs.drop ((seps.takeWhile (fun s => tupLe s (target lo))).length + 1)).map tl).flatten,
          keyBeforeLo lo t.1 = false)
  | [], [c], h, hd => by simpa [ChainOf] using h
  | [], [], h, _ => by simp [ChainOf] at h
  | [], _ :: _ :: _, h, _ => by simp [ChainOf] at h
  | s :: ss, [], h, _ => by simp [ChainOf] at h
  | s :: ss, c0 :: cs, h, hd => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    have hd' : ∀ t ∈ (cs.map tl).flatten, t.2 < W64 := fun t ht => hd t (by simp at ht ⊢; exact Or.inr ht)
    obtain ⟨i1, i2, i3, i4⟩ := chain_route_aux lo hl h4 hd'
    by_cases hs : tupLe s (target lo) = true
    · simp only [List.takeWhile_cons, hs, ↓reduceIte, List.length_cons]
      refine ⟨by simp; omega, ?_, ?_, ?_⟩
      · intro t ht
        simp only [List.take_succ_cons, List.map_cons, List.flatten_cons, List.mem_append] at ht
        rcases ht with ht | ht
        · exact before_route1 lo hl t s (h2 t ht) hs
        · exact i2 t ht
      · simpa using i3
      · simpa using i4
    · have hs' : ¬ tupLe s (target lo) = true := hs
      simp only [List.takeWhile_cons, hs', ↓reduceIte, List.length_nil]
      have hts : TupLt (target lo) s := by
        refine Classical.byContradiction fun hc => hs' ?_
        exact (tupLe_iff s (target lo)).2 hc
      refine ⟨by simp, by simp, ⟨c0, by simp, h1⟩, ?_⟩
      intro t ht
      simp only [List.drop_succ_cons, List.drop_zero] at ht
      exact before_route2 lo t s (hd' t ht) hts (h3 t ht) hl

theorem chain_route (lo : Bound) {P tl} {seps : List Tup} {cs : List SNode} (h : ChainOf P tl seps cs)
    (hd : ∀ t ∈ (cs.map tl).flatten, t.2 < W64) :
    routeIdx lo seps < cs.length ∧
    (∀ t ∈ ((cs.take (routeIdx lo seps)).map tl).flatten, keyBeforeLo lo t.1 = true) ∧
    (∃ x, cs[routeIdx lo seps]? = some x ∧ P x) ∧
    (∀ t ∈ ((cs.drop (routeIdx lo seps + 1)).map tl).flatten, keyBeforeLo lo t.1 = false) := by
  by_cases hl : lo = .unbounded
  · subst hl
    simp only [routeIdx]
    cases seps with
    | nil =>
      cases cs with
      | nil => simp [ChainOf] at h
      | cons c cs' =>
        cases cs' with
        | nil => exact ⟨by simp, by simp, ⟨c, by simp, by simpa [ChainOf] using h⟩, by simp⟩
        | cons => simp [ChainOf] at h
    | cons s ss =>
      cases cs with
      | nil => simp [ChainOf] at h
      | cons c cs' => exact ⟨by simp, by simp, ⟨c, by simp, h.1⟩, by intro t ht; simp [keyBeforeLo]⟩
  · rw [routeIdx_eq lo hl]
    exact chain_route_aux lo hl h hd

/-! ## Paths -/

/-- Everything a path still has to visit: the siblings after the child taken in each frame. -/
def restStack (stk : List Frame) : List Tup :=
  (stk.map (fun f => ((f.2.1.drop (f.2.2 + 1)).map (toList f.1)).flatten)).flatten

theorem restStack_cons (f : Frame) (s : List Frame) :
    restStack (f :: s) = ((f.2.1.drop (f.2.2 + 1)).map (toList f.1)).flatten ++ restStack s := by
  simp [restStack]

/-- Every child in the path's branches is a well-formed subtree. -/
def PathWF (path : List Frame) : Prop := ∀ f ∈ path, ∀ ch ∈ f.2.1, TWF f.1 ch

theorem PathWF_cons {f : Frame} {path : List Frame} :
    PathWF (f :: path) ↔ (∀ ch ∈ f.2.1, TWF f.1 ch) ∧ PathWF path := by
  simp [PathWF]

theorem descendBy_wf (pick : List Tup → Nat) (hpick : ∀ seps, pick seps < seps.length + 1) :
    ∀ (h : Nat) (n : SNode) (path p' : List Frame) (b : List Nat), TWF h n → PathWF path →
      descendBy pick h n path = (p', b) → PathWF p' ∧ TWF 0 (.leaf b)
  | 0, .leaf b0, path, p', b, hw, hp, hd => by
    simp only [descendBy, Prod.mk.injEq] at hd
    obtain ⟨rfl, rfl⟩ := hd
    exact ⟨hp, hw⟩
  | 0, .branch _ _, _, _, _, hw, _, _ => by simp [TWF] at hw
  | _ + 1, .leaf _, _, _, _, hw, _, _ => by simp [TWF] at hw
  | h + 1, .branch seps cs, path, p', b, hw, hp, hd => by
    obtain ⟨_, hc⟩ := hw
    have hlen := chain_len hc
    have hlt : pick seps < cs.length := by have := hpick seps; omega
    have hg : cs.getD (pick seps) default = cs[pick seps] := by simp [hlt]
    simp only [descendBy] at hd
    rw [hg] at hd
    exact descendBy_wf pick hpick h _ _ p' b (chain_mem hc _ (List.getElem_mem hlt))
      (PathWF_cons.2 ⟨fun ch hch => chain_mem hc ch hch, hp⟩) hd

theorem nextPageAux_wf : ∀ (path p' : List Frame) (b : List Nat), PathWF path →
    nextPageAux path = (p', some b) → PathWF p' ∧ TWF 0 (.leaf b)
  | [], p', b, _, h => by simp [nextPageAux] at h
  | (h, cs, c) :: path, p', b, hp, hn => by
    obtain ⟨hf, hp'⟩ := PathWF_cons.1 hp
    unfold nextPageAux at hn
    split at hn
    · rename_i hc
      simp only [Prod.mk.injEq] at hn
      obtain ⟨rfl, h2⟩ := hn
      have h3 := Option.some.inj h2
      subst h3
      have hg : cs.getD (c + 1) default = cs[c + 1] := by simp [hc]
      rw [hg]
      exact descendBy_wf (fun _ => 0) (fun seps => by omega) h _ ((h, cs, c + 1) :: path) _ _ (hf _ (List.getElem_mem hc))
        (PathWF_cons.2 ⟨hf, hp'⟩) rfl
    · exact nextPageAux_wf path p' b hp' hn

/-- **Descent to the first tuple at or after `lo`** (`StrRange::new`'s first loop): from any
    well-formed subtree, the tuples from the entered page on, with the path's later siblings,
    drop to the same first tuple not before `lo` as the subtree's own tuples do. -/
theorem descend_new (lo : Bound) : ∀ (h : Nat) (n : SNode) (path p' : List Frame) (b : List Nat),
    TWF h n → (∀ t ∈ restStack path, keyBeforeLo lo t.1 = false) →
    descendBy (routeIdx lo) h n path = (p', b) →
    (entries b ++ restStack p').dropWhile (fun t => keyBeforeLo lo t.1) =
      (toList h n ++ restStack path).dropWhile (fun t => keyBeforeLo lo t.1)
  | 0, .leaf b0, path, p', b, hw, hr, hd => by
    simp only [descendBy, Prod.mk.injEq] at hd
    obtain ⟨rfl, rfl⟩ := hd
    rfl
  | 0, .branch _ _, _, _, _, hw, _, _ => by simp [TWF] at hw
  | _ + 1, .leaf _, _, _, _, hw, _, _ => by simp [TWF] at hw
  | h + 1, .branch seps cs, path, p', b, hw, hr, hd => by
    obtain ⟨_, hc⟩ := hw
    have hdom := chain_dom (fun c hc => (TWF_props h c hc).2) hc
    obtain ⟨hlt, hA, ⟨x, hx, hPx⟩, hD⟩ := chain_route lo hc hdom
    have hxg : cs[routeIdx lo seps] = x := by
      have := hx; rw [List.getElem?_eq_getElem hlt] at this; exact Option.some.inj this
    have hg : cs.getD (routeIdx lo seps) default = x := by simp [hlt, hxg]
    simp only [descendBy] at hd
    rw [hg] at hd
    have hr' : ∀ t ∈ restStack ((h, cs, routeIdx lo seps) :: path), keyBeforeLo lo t.1 = false := by
      intro t ht
      rw [restStack_cons] at ht
      rcases List.mem_append.1 ht with ht | ht
      · exact hD t ht
      · exact hr t ht
    have ih := descend_new lo h x _ p' b hPx hr' hd
    rw [ih]
    have hsp : cs = cs.take (routeIdx lo seps) ++ x :: cs.drop (routeIdx lo seps + 1) := by
      rw [← hxg, ← List.drop_eq_getElem_cons hlt, List.take_append_drop]
    have hl : toList (h + 1) (.branch seps cs) =
        ((cs.take (routeIdx lo seps)).map (toList h)).flatten ++ toList h x ++
          ((cs.drop (routeIdx lo seps + 1)).map (toList h)).flatten := by
      conv => lhs; simp only [toList]; rw [hsp]
      simp [List.map_append, List.flatten_append, List.append_assoc]
    rw [hl, restStack_cons]
    simp only []
    have e1 := CowBTree.dropWhile_route (fun t => keyBeforeLo lo t.1)
      ((cs.take (routeIdx lo seps)).map (toList h)).flatten (toList h x)
      (((cs.drop (routeIdx lo seps + 1)).map (toList h)).flatten ++ restStack path) hA
      (by intro t ht; rcases List.mem_append.1 ht with ht | ht; exact hD t ht; exact hr t ht)
    have e2 := CowBTree.dropWhile_route (fun t => keyBeforeLo lo t.1) [] (toList h x)
      (((cs.drop (routeIdx lo seps + 1)).map (toList h)).flatten ++ restStack path) (by simp)
      (by intro t ht; rcases List.mem_append.1 ht with ht | ht; exact hD t ht; exact hr t ht)
    simp only [List.nil_append] at e2
    rw [e2, List.append_assoc (_ ++ _) _ (restStack path), e1]

theorem entries_nil : entries [] = [] := by
  simp [entries, drain, PT.new, Header.read, PT.nextDoc, PT.nextGroup]

/-- `next_page`'s descent loop only takes first children, so the page it enters and the path it
    leaves hold exactly the tuples of the subtree and the path it started with. -/
theorem descendFirst_rest : ∀ (h : Nat) (n : SNode) (path p' : List Frame) (b : List Nat),
    descendBy (fun _ => 0) h n path = (p', b) → entries b ++ restStack p' = toList h n ++ restStack path
  | _, .leaf b0, path, p', b, hd => by
    simp only [descendBy, Prod.mk.injEq] at hd
    obtain ⟨rfl, rfl⟩ := hd
    simp [toList]
  | 0, .branch _ _, path, p', b, hd => by
    simp only [descendBy, Prod.mk.injEq] at hd
    obtain ⟨rfl, rfl⟩ := hd
    simp [toList, entries_nil]
  | h + 1, .branch seps cs, path, p', b, hd => by
    simp only [descendBy] at hd
    have ih := descendFirst_rest h _ _ _ _ hd
    rw [restStack_cons] at ih
    cases cs with
    | nil => simpa [toList, default, entries_nil] using ih
    | cons x xs => simpa [toList] using ih

/-- **`next_page` moves to the next leaf in order**: the page it enters, then the path it leaves,
    hold exactly what the path held; when it fails the path held nothing. -/
theorem nextPageAux_rest : ∀ (path : List Frame),
    (∀ p' b, nextPageAux path = (p', some b) → entries b ++ restStack p' = restStack path) ∧
    (∀ p', nextPageAux path = (p', none) → p' = [] ∧ restStack path = [])
  | [] => by simp [nextPageAux, restStack]
  | (h, cs, c) :: path => by
    obtain ⟨ih1, ih2⟩ := nextPageAux_rest path
    unfold nextPageAux
    split
    · rename_i hc
      refine ⟨?_, by simp⟩
      intro p' b hn
      simp only [Prod.mk.injEq] at hn
      obtain ⟨rfl, h2⟩ := hn
      have h3 := Option.some.inj h2
      subst h3
      have := descendFirst_rest h (cs.getD (c + 1) default) ((h, cs, c + 1) :: path) _ _ rfl
      rw [restStack_cons] at this
      rw [this, restStack_cons]
      have hd : cs.drop (c + 1) = cs[c + 1] :: cs.drop (c + 1 + 1) := List.drop_eq_getElem_cons hc
      have hg : cs.getD (c + 1) default = cs[c + 1] := by simp [hc]
      rw [hg]
      simp only [hd, List.map_cons, List.flatten_cons, List.append_assoc]
    · rename_i hc
      refine ⟨fun p' b hn => ?_, fun p' hn => ?_⟩
      · rw [restStack_cons]; dsimp only; rw [List.drop_of_length_le (by omega)]
        simpa using ih1 p' b hn
      · obtain ⟨h1, h2⟩ := ih2 p' hn
        refine ⟨h1, ?_⟩
        rw [restStack_cons]; dsimp only; rw [List.drop_of_length_le (by omega)]
        simpa using h2

/-! ## What a cursor still has to visit -/

/-- The reader is mid-page: it has read some docs of the current group, and the groups `gs` follow. -/
def PRep (p : PT) (ts : List Tup) : Prop :=
  ∃ base ds e gs, GOK gs ∧ Inc base ds ∧ Rep p base ds e gs ∧ ts = remaining p.key ds gs

theorem PRep_new {b : List Nat} {ts : List Tup} (hv : Valid b ts) : PRep (PT.new b) ts := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  by_cases hne : gs = []
  · subst hne
    refine ⟨0, [], Enc.init, [], fun g hg => by simp at hg, ⟨by simp, List.Pairwise.nil⟩, ?_, ?_⟩
    · simp [Rep, encodePage, PT.new, Header.read, Enc.init, stream, deltaBytes]
    · simp [remaining, flat, PT.new, Header.read, encodePage]
  · have hpt := new_encodePage gs hne ht hn
    have hrep : Rep (PT.new (encodePage gs)) 0 [] Enc.init gs := by
      rw [hpt]
      refine ⟨rfl, rfl, rfl, rfl, ?_⟩
      simp [encGroups, foldl_out, Enc.init, deltaBytes]
    refine ⟨0, [], Enc.init, gs, hw.gok, ⟨by simp, List.Pairwise.nil⟩, hrep, ?_⟩
    simp [remaining, hpt]

theorem PRep_head {p : PT} {ts : List Tup} (h : PRep p ts) (hd : 0 < p.docsLeft) :
    ∃ d ts', ts = (p.key, d) :: ts' := by
  obtain ⟨base, ds, e, gs, _, _, hrep, rfl⟩ := h
  have h2 := hrep.2.1
  cases ds with
  | nil => simp at h2; omega
  | cons d ds' => exact ⟨d, ds'.map (fun d => (p.key, d)) ++ flat gs, by simp [remaining]⟩

theorem PRep_exh {p : PT} {ts : List Tup} (h : PRep p ts) (hg : p.groupsLeft = 0) (hd : p.docsLeft = 0) :
    ts = [] := by
  obtain ⟨base, ds, e, gs, _, _, hrep, rfl⟩ := h
  have h2 := hrep.2.1
  have h3 := hrep.2.2.1
  have : ds = [] := List.eq_nil_of_length_eq_zero (by omega)
  have : gs = [] := List.eq_nil_of_length_eq_zero (by omega)
  subst_vars
  simp [remaining, flat]

/-- The tuples the cursor has still to visit are `ts`: the rest of the current page (read from the
    reader state), then what the path's frames still hold. The cursor is in a page, and every
    subtree in its path is well-formed. -/
def Rel (c : Cur) (ts : List Tup) : Prop :=
  c.page ≠ none ∧ PathWF c.path ∧ ∃ tp, PRep c.at_ tp ∧ ts = tp ++ restStack c.path

theorem enter_prep (c : Cur) (b : List Nat) (ts : List Tup) (hv : Valid b ts) :
    PRep (c.enter b).at_ ts := PRep_new hv

theorem nextPage_spec (c c1 : Cur) (ok : Bool) (ts : List Tup) (hn : c.nextPage = (ok, c1))
    (hr : Rel c ts) (hg : c.at_.groupsLeft = 0) (hd : c.at_.docsLeft = 0) :
    (ok = false → ts = [] ∧ Rel c1 [] ∧ c1.hi = c.hi ∧ c1.done = c.done) ∧
    (ok = true → Rel c1 ts ∧ c1.at_.docsLeft = 0 ∧ c1.hi = c.hi ∧ c1.done = c.done) := by
  obtain ⟨hpg, hpw, tp, hprep, hts⟩ := hr
  have htp : tp = [] := PRep_exh hprep hg hd
  subst htp
  simp only [List.nil_append] at hts
  subst hts
  obtain ⟨r1, r2⟩ := nextPageAux_rest c.path
  unfold Cur.nextPage at hn
  rcases hq : nextPageAux c.path with ⟨p, o⟩
  rw [hq] at hn
  cases o with
  | none =>
    simp only [Prod.mk.injEq] at hn
    obtain ⟨rfl, rfl⟩ := hn
    obtain ⟨hp0, hp1⟩ := r2 p hq
    subst hp0
    refine ⟨fun _ => ⟨hp1, ⟨hpg, by simp [PathWF], [], hprep, by simp [restStack]⟩, rfl, rfl⟩, by simp⟩
  | some b =>
    simp only [Prod.mk.injEq] at hn
    obtain ⟨rfl, rfl⟩ := hn
    obtain ⟨hw1, hw2⟩ := nextPageAux_wf c.path p b hpw hq
    obtain ⟨ts0, hv⟩ := hw2.1
    have hrest := r1 p b hq
    refine ⟨by simp, fun _ => ⟨⟨by simp [Cur.enter], hw1, entries b, ?_, hrest.symm⟩, rfl, rfl, rfl⟩⟩
    have := PRep_new hv
    rw [hv.entries]; exact this

/-- `Cur.readGroup` is `PageTuples::next_group` on the reader. -/
theorem readGroup_at (c : Cur) (h : c.at_.groupsLeft ≠ 0) : c.readGroup.at_ = (c.at_.nextGroup).2 := by
  simp [Cur.readGroup, PT.nextGroup, h]

/-- **`load_group`** (page-level steps): with no doc left in the current group, it moves on without
    losing or reordering a tuple; it fails only when nothing is left, and on success the cursor
    sits on the first doc of the next group. -/
theorem loadGroup_spec : ∀ (w : Nat) (c : Cur) (ts : List Tup), stackWeight c.path = w → Rel c ts →
    c.at_.docsLeft = 0 →
    (∀ c', c.loadGroup = (false, c') → ts = [] ∧ Rel c' [] ∧ c'.hi = c.hi ∧ c'.done = c.done) ∧
    (∀ c', c.loadGroup = (true, c') → Rel c' ts ∧ 0 < c'.at_.docsLeft ∧ c'.hi = c.hi ∧ c'.done = c.done) := by
  intro w
  induction w using Nat.strongRecOn with
  | ind w ih =>
    intro c ts hw hr hd
    by_cases hg : c.at_.groupsLeft = 0
    · refine ⟨fun c' h => ?_, fun c' h => ?_⟩
      · rw [Cur.loadGroup, if_pos hg] at h
        split at h
        · rename_i c1 hq
          simp only [Prod.mk.injEq, true_and] at h; subst h
          exact (nextPage_spec c c1 false ts hq hr hg hd).1 rfl
        · rename_i c1 hq
          obtain ⟨a1, a2, a3, a4⟩ := (nextPage_spec c c1 true ts hq hr hg hd).2 rfl
          have hlt := nextPage_weight c c1 hq
          obtain ⟨i1, _⟩ := ih (stackWeight c1.path) (by omega) c1 ts rfl a1 a2
          obtain ⟨j1, j2, j3, j4⟩ := i1 c' h
          exact ⟨j1, j2, j3.trans a3, j4.trans a4⟩
      · rw [Cur.loadGroup, if_pos hg] at h
        split at h
        · simp at h
        · rename_i c1 hq
          obtain ⟨a1, a2, a3, a4⟩ := (nextPage_spec c c1 true ts hq hr hg hd).2 rfl
          have hlt := nextPage_weight c c1 hq
          obtain ⟨_, i2⟩ := ih (stackWeight c1.path) (by omega) c1 ts rfl a1 a2
          obtain ⟨j1, j2, j3, j4⟩ := i2 c' h
          exact ⟨j1, j2, j3.trans a3, j4.trans a4⟩
    · have hl : c.loadGroup = (true, c.readGroup) := by rw [Cur.loadGroup]; simp [hg]
      refine ⟨fun c' h => by rw [hl] at h; simp at h, fun c' h => ?_⟩
      rw [hl] at h
      simp only [Prod.mk.injEq, true_and] at h
      subst h
      obtain ⟨hpg, hpw, tp, hprep, hts⟩ := hr
      obtain ⟨base, ds, e, gs, hgok, hinc, hrep, htp⟩ := hprep
      have hds : ds = [] := List.eq_nil_of_length_eq_zero (by have := hrep.2.1; omega)
      subst hds
      have hgs : gs ≠ [] := by
        intro h0; subst h0; have := hrep.2.2.1; simp at this; omega
      obtain ⟨g, gs', rfl⟩ := List.exists_cons_of_ne_nil hgs
      obtain ⟨ng1, ng2, ng3⟩ := nextGroup_rep c.at_ e g gs' base hrep
      obtain ⟨hdn, hdi, hgok'⟩ := GOK_cons hgok
      have hat := readGroup_at c hg
      have hrep' : Rep c.readGroup.at_ 0 g.docs (e.step g) gs' := by rw [hat]; exact ng2
      have hkey : c.readGroup.at_.key = g.key := by rw [hat]; exact ng3
      have hdl : 0 < c.readGroup.at_.docsLeft := by
        rw [hrep'.2.1]; cases hgd : g.docs with
        | nil => exact absurd hgd hdn
        | cons => simp
      refine ⟨⟨hpg, hpw, remaining g.key g.docs gs', ⟨0, g.docs, e.step g, gs', hgok', ⟨fun d _ => Nat.zero_le d, hdi⟩,
        hrep', by rw [hkey]⟩, ?_⟩, hdl, rfl, rfl⟩
      rw [hts, htp]
      show _ = _ ++ restStack c.path
      simp [remaining, flat]

theorem dropWhile_take_all {α} (p : α → Bool) (n : Nat) (l : List α) (h : ∀ x ∈ l.take n, p x = true) :
    l.dropWhile p = (l.drop n).dropWhile p := by
  have := List.take_append_drop n l
  conv => lhs; rw [← this]
  rw [List.dropWhile_append, CowBTree.dropWhile_all p _ h]
  simp

/-- **`skip_group`**: it drops exactly the current group's remaining docs (all of the cursor's
    string), then loads the next group as `load_group` does. -/
theorem skipGroup_spec (c : Cur) (ts : List Tup) (hr : Rel c ts) :
    (∀ t ∈ ts.take c.at_.docsLeft, t.1 = c.at_.key) ∧
    (∀ c', c.skipGroup = (false, c') →
      ts.drop c.at_.docsLeft = [] ∧ Rel c' [] ∧ c'.hi = c.hi ∧ c'.done = c.done) ∧
    (∀ c', c.skipGroup = (true, c') →
      Rel c' (ts.drop c.at_.docsLeft) ∧ 0 < c'.at_.docsLeft ∧ c'.hi = c.hi ∧ c'.done = c.done) := by
  obtain ⟨hpg, hpw, tp, ⟨base, ds, e, gs, hgok, hinc, hrep, htp⟩, hts⟩ := hr
  have hdl : c.at_.docsLeft = ds.length := hrep.2.1
  have hts' : ts = ds.map (fun d => (c.at_.key, d)) ++ (flat gs ++ restStack c.path) := by
    rw [hts, htp]; simp [remaining, List.append_assoc]
  have htake : ts.take c.at_.docsLeft = ds.map (fun d => (c.at_.key, d)) := by
    rw [hts', hdl]; exact List.take_left' (by simp)
  have hdrop : ts.drop c.at_.docsLeft = flat gs ++ restStack c.path := by
    rw [hts', hdl]; exact List.drop_left' (by simp)
  have hskip := skipDocs_rep hrep
  have hrel0 : Rel { c with at_ := { c.at_ with rest := skipN c.at_.docsLeft c.at_.rest, docsLeft := 0 } }
      (flat gs ++ restStack c.path) :=
    ⟨hpg, hpw, flat gs, ⟨base, [], e, gs, hgok, ⟨by simp, List.Pairwise.nil⟩, hskip.2, by simp [remaining]⟩, rfl⟩
  obtain ⟨l1, l2⟩ := loadGroup_spec _ _ _ rfl hrel0 rfl
  refine ⟨?_, fun c' h => ?_, fun c' h => ?_⟩
  · rw [htake]; intro t ht; simp only [List.mem_map] at ht; obtain ⟨d, _, rfl⟩ := ht; rfl
  · obtain ⟨a1, a2, a3, a4⟩ := l1 c' h
    exact ⟨by rw [hdrop]; exact a1, a2, a3, a4⟩
  · obtain ⟨a1, a2, a3, a4⟩ := l2 c' h
    exact ⟨by rw [hdrop]; exact a1, a2, a3, a4⟩

theorem Rel_head {c : Cur} {ts : List Tup} (hr : Rel c ts) (hd : 0 < c.at_.docsLeft) :
    ∃ d ts', ts = (c.at_.key, d) :: ts' := by
  obtain ⟨_, _, tp, hp, hts⟩ := hr
  obtain ⟨d, tp', htp⟩ := PRep_head hp hd
  exact ⟨d, tp' ++ restStack c.path, by rw [hts, htp]; rfl⟩

theorem skipLoop_spec (lo : Bound) (c : Cur) : ∀ ts, Rel c ts → 0 < c.at_.docsLeft → c.done = false →
    ∃ ts', Rel (c.skipLoop lo) ts' ∧ ts' = ts.dropWhile (fun t => keyBeforeLo lo t.1) ∧
      (c.skipLoop lo).hi = c.hi ∧
      ((c.skipLoop lo).done = true → ts'.takeWhile (fun t => !keyPastHi c.hi t.1) = []) ∧
      ((c.skipLoop lo).done = false →
        0 < (c.skipLoop lo).at_.docsLeft ∧ keyPastHi c.hi (c.skipLoop lo).at_.key = false) := by
  fun_induction Cur.skipLoop lo c
  · rename_i c hb c' hn
    intro ts hr hdl hdone
    obtain ⟨s1, s2, s3⟩ := skipGroup_spec c ts hr
    obtain ⟨a1, a2, a3, a4⟩ := s2 c' hn
    have hP : ∀ x ∈ ts.take c.at_.docsLeft, (fun t : Tup => keyBeforeLo lo t.1) x = true := by
      intro x hx; show keyBeforeLo lo x.1 = true; rw [s1 x hx]; exact hb
    refine ⟨[], a2, ?_, a3, by simp, by simp⟩
    rw [dropWhile_take_all _ _ ts hP, a1]; rfl
  · rename_i c hb c' hn ih
    intro ts hr hdl hdone
    obtain ⟨s1, s2, s3⟩ := skipGroup_spec c ts hr
    obtain ⟨a1, a2, a3, a4⟩ := s3 c' hn
    have hP : ∀ x ∈ ts.take c.at_.docsLeft, (fun t : Tup => keyBeforeLo lo t.1) x = true := by
      intro x hx; show keyBeforeLo lo x.1 = true; rw [s1 x hx]; exact hb
    obtain ⟨ts', b1, b2, b3, b4, b5⟩ := ih (ts.drop c.at_.docsLeft) a1 a2 (a4.trans hdone)
    refine ⟨ts', b1, ?_, b3.trans a3, ?_, ?_⟩
    · rw [b2, dropWhile_take_all _ _ ts hP]
    · intro hd; rw [← a3]; exact b4 hd
    · intro hd; rw [← a3]; exact b5 hd
  · rename_i c hb hp
    intro ts hr hdl hdone
    obtain ⟨d, ts1, hts⟩ := Rel_head hr hdl
    have hbf : keyBeforeLo lo c.at_.key = false := by simpa using hb
    have hpa : keyPastHi c.hi c.at_.key = true := hp
    refine ⟨ts, hr, ?_, rfl, ?_, by simp⟩
    · rw [hts]; simp [hbf]
    · intro _; rw [hts]; simp [hpa]
  · rename_i c hb hp
    intro ts hr hdl hdone
    obtain ⟨d, ts1, hts⟩ := Rel_head hr hdl
    have hbf : keyBeforeLo lo c.at_.key = false := by simpa using hb
    have hpa : keyPastHi c.hi c.at_.key = false := by simpa [Cur.pastHi] using hp
    refine ⟨ts, hr, ?_, rfl, by simp [hdone], fun _ => ⟨hdl, hpa⟩⟩
    rw [hts]; simp [hbf]

/-- A cursor in a state `next` can run from: it has the tuples `ts` to visit, and the current group's
    string is within `hi` (checked when the group was loaded). -/
def Good (c : Cur) (ts : List Tup) : Prop :=
  Rel c ts ∧ (c.done = false → 0 < c.at_.docsLeft → keyPastHi c.hi c.at_.key = false)

/-- What `next` can still yield: the visit list up to the first tuple past `hi`, nothing if spent. -/
def out (c : Cur) (ts : List Tup) : List Tup :=
  if c.done then [] else ts.takeWhile (fun t => !keyPastHi c.hi t.1)

theorem readDoc_eq (c : Cur) (h : c.at_.docsLeft ≠ 0) :
    c.readDoc = ((c.at_.groupDoc).1, { c with at_ := (c.at_.groupDoc).2 }) := by
  simp [Cur.readDoc, PT.groupDoc, h]

theorem out_done {c : Cur} {ts : List Tup} (h : c.done = true) : out c ts = [] := by simp [out, h]

theorem out_live {c : Cur} {ts : List Tup} (h : c.done = false) :
    out c ts = ts.takeWhile (fun t => !keyPastHi c.hi t.1) := by simp [out, h]

/-- **`Iterator::next`**: it stops exactly when nothing within `hi` is left, and otherwise yields the
    doc of the first tuple, leaving a cursor that visits the rest. -/
theorem next_spec (c : Cur) : ∀ ts, Good c ts →
    (c.next.1 = none → out c ts = []) ∧
    (∀ d, c.next.1 = some d → ∃ k ts', ts = (k, d) :: ts' ∧ Good c.next.2 ts' ∧ c.next.2.hi = c.hi ∧
      out c ts = (k, d) :: out c.next.2 ts') := by
  fun_induction Cur.next c
  · rename_i c hdone
    intro ts _
    exact ⟨fun _ => out_done hdone, fun d hd => by simp at hd⟩
  · rename_i c hnd hdl
    intro ts hg
    obtain ⟨⟨hpg, hpw, tp, ⟨base, ds, e, gs, hgok, hinc, hrep, htp⟩, hts⟩, hgd⟩ := hg
    have hdone : c.done = false := by simpa using hnd
    have hne : c.at_.docsLeft ≠ 0 := by omega
    have hpast := hgd hdone hdl
    have hdl' : c.at_.docsLeft = ds.length := hrep.2.1
    cases ds with
    | nil => simp at hdl'; omega
    | cons d0 ds' =>
      have hbd := hinc.1 d0 (by simp)
      obtain ⟨g1, g2, g3⟩ := groupDoc_rep c.at_ base d0 ds' e gs hbd hrep
      rw [readDoc_eq c hne]
      refine ⟨by simp [g1], fun d hd => ?_⟩
      simp only [g1, Option.some.injEq] at hd
      subst hd
      have hinc' : Inc d0 ds' := ⟨fun x hx => (List.pairwise_cons.1 hinc.2).1 x hx, (List.pairwise_cons.1 hinc.2).2⟩
      have hkey : (c.at_.groupDoc).2.key = c.at_.key := g3
      have hts' : ts = (c.at_.key, d0) :: (remaining c.at_.key ds' gs ++ restStack c.path) := by
        rw [hts, htp]; simp [remaining]
      have hnd' : ({ c with at_ := (c.at_.groupDoc).2 } : Cur).done = false := hdone
      have hout : out c ts = (c.at_.key, d0) ::
          out ({ c with at_ := (c.at_.groupDoc).2 } : Cur) (remaining c.at_.key ds' gs ++ restStack c.path) := by
        rw [out_live hdone, out_live hnd', hts']
        simp [hpast]
      exact ⟨c.at_.key, _, hts', ⟨⟨hpg, hpw, remaining c.at_.key ds' gs, ⟨d0, ds', e, gs, hgok, hinc', g2, by
        simp only [hkey]⟩, rfl⟩, fun _ hd2 => by simpa [hkey] using hpast⟩, rfl, hout⟩
  · rename_i c hnd hnl c' hn
    intro ts hg
    have hdone : c.done = false := by simpa using hnd
    have hz : c.at_.docsLeft = 0 := by omega
    obtain ⟨l1, _⟩ := loadGroup_spec _ c ts rfl hg.1 hz
    obtain ⟨h1, _, _, _⟩ := l1 c' hn
    refine ⟨fun _ => ?_, fun d hd => by simp at hd⟩
    rw [h1, out_live hdone]; rfl
  · rename_i c hnd hnl c' hn hp
    intro ts hg
    have hdone : c.done = false := by simpa using hnd
    have hz : c.at_.docsLeft = 0 := by omega
    obtain ⟨_, l2⟩ := loadGroup_spec _ c ts rfl hg.1 hz
    obtain ⟨h1, h2, h3, h4⟩ := l2 c' hn
    obtain ⟨d, ts1, hts⟩ := Rel_head h1 h2
    have hpa : keyPastHi c.hi c'.at_.key = true := by rw [← h3]; exact hp
    refine ⟨fun _ => ?_, fun d hd => by simp at hd⟩
    rw [out_live hdone, hts]; simp [hpa]
  · rename_i c hnd hnl c' hn hp ih
    intro ts hg
    have hdone : c.done = false := by simpa using hnd
    have hz : c.at_.docsLeft = 0 := by omega
    obtain ⟨_, l2⟩ := loadGroup_spec _ c ts rfl hg.1 hz
    obtain ⟨h1, h2, h3, h4⟩ := l2 c' hn
    have hpa : keyPastHi c'.hi c'.at_.key = false := by simpa [Cur.pastHi] using hp
    have hd' : c'.done = false := h4.trans hdone
    obtain ⟨i1, i2⟩ := ih ts ⟨h1, fun _ _ => hpa⟩
    have hout : out c ts = out c' ts := by rw [out_live hdone, out_live hd', h3]
    refine ⟨fun h => by rw [hout]; exact i1 h, fun d hd => ?_⟩
    obtain ⟨k, ts', a1, a2, a3, a4⟩ := i2 d hd
    exact ⟨k, ts', a1, a2, a3.trans h3, by rw [hout]; exact a4⟩

/-! ## Running a cursor to exhaustion -/

/-- `c` yields the docs `ds` and then `None`: the `collect()` of the iterator. -/
inductive Cur.Yields : Cur → List Nat → Prop
  | stop (c : Cur) : c.next.1 = none → Cur.Yields c []
  | step (c : Cur) (d : Nat) (c' : Cur) (ds : List Nat) :
      c.next = (some d, c') → Cur.Yields c' ds → Cur.Yields c (d :: ds)

theorem Cur.Yields.unique {c : Cur} {ds : List Nat} (h : c.Yields ds) : ∀ {ds'}, c.Yields ds' → ds = ds' := by
  induction h with
  | stop c hn =>
    intro ds' h2
    cases h2 with
    | stop _ _ => rfl
    | step _ d c' ds hn2 _ => rw [hn2] at hn; simp at hn
  | step c d c' ds hn _ ih =>
    intro ds' h2
    cases h2 with
    | stop _ hn2 => rw [hn] at hn2; simp at hn2
    | step _ d2 c2 ds2 hn2 h3 =>
      rw [hn] at hn2
      simp only [Prod.mk.injEq, Option.some.injEq] at hn2
      obtain ⟨rfl, rfl⟩ := hn2
      rw [ih h3]

/-- A cursor in a good state yields the docs of `out`, in order. -/
theorem yields_of_out : ∀ (n : Nat) (c : Cur) (ts : List Tup), (out c ts).length = n → Good c ts →
    c.Yields ((out c ts).map Prod.snd) := by
  intro n
  induction n with
  | zero =>
    intro c ts hl hg
    have : out c ts = [] := List.eq_nil_of_length_eq_zero hl
    rw [this]
    refine Cur.Yields.stop c ?_
    rcases hq : c.next with ⟨o, c1⟩
    cases o with
    | none => rfl
    | some d =>
      obtain ⟨k, ts', a1, a2, a3, a4⟩ := (next_spec c ts hg).2 d (by rw [hq])
      rw [this] at a4; simp at a4
  | succ n ih =>
    intro c ts hl hg
    rcases hq : c.next with ⟨o, c1⟩
    cases o with
    | none =>
      have := (next_spec c ts hg).1 (by rw [hq])
      rw [this] at hl; simp at hl
    | some d =>
      obtain ⟨k, ts', a1, a2, a3, a4⟩ := (next_spec c ts hg).2 d (by rw [hq])
      rw [hq] at a2 a4
      simp only at a2 a4
      rw [a4] at hl ⊢
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
      exact Cur.Yields.step c d c1 _ hq (ih c1 ts' hl a2)

/-! ## The binary search of `seek_restart` -/

theorem bsearch_spec (P : Nat → Bool) (n : Nat)
    (hmono : ∀ i j, i ≤ j → j < n → P j = true → P i = true) :
    ∀ (k lo hi : Nat), hi - lo = k → lo ≤ hi → hi ≤ n → (∀ i, i < lo → P i = true) →
      (∀ i, hi ≤ i → i < n → P i = false) →
      lo ≤ bsearch P lo hi ∧ bsearch P lo hi ≤ hi ∧ (∀ i, i < bsearch P lo hi → P i = true) ∧
      (∀ i, bsearch P lo hi ≤ i → i < n → P i = false) := by
  intro k
  induction k using Nat.strongRecOn with
  | ind k ih =>
    intro lo hi hk hlh hhn h1 h2
    rw [bsearch]
    by_cases hlt : lo < hi
    · simp only [hlt, ↓reduceIte]
      have hmid1 : lo ≤ lo + (hi - lo) / 2 := by omega
      have hmid2 : lo + (hi - lo) / 2 < hi := by omega
      by_cases hp : P (lo + (hi - lo) / 2) = true
      · simp only [hp, ↓reduceIte]
        have := ih (hi - (lo + (hi - lo) / 2 + 1)) (by omega) (lo + (hi - lo) / 2 + 1) hi rfl (by omega) hhn
          (fun i hi' => by
            by_cases hl : i < lo
            · exact h1 i hl
            · exact hmono i _ (by omega) (by omega) hp) h2
        exact ⟨by omega, this.2.1, this.2.2.1, this.2.2.2⟩
      · simp only [hp, Bool.false_eq_true, ↓reduceIte]
        have := ih (lo + (hi - lo) / 2 - lo) (by omega) lo (lo + (hi - lo) / 2) rfl hmid1 (by omega) h1
          (fun i hi' hin => by
            by_cases hl : hi ≤ i
            · exact h2 i hl hin
            · by_cases hpi : P i = true
              · exact absurd (hmono _ i hi' hin hpi) hp
              · simpa using hpi)
        exact ⟨this.1, by omega, this.2.2.1, this.2.2.2⟩
    · simp only [hlt, ↓reduceIte]
      exact ⟨Nat.le_refl _, by omega, h1, fun i hi' hin => h2 i (by omega) hin⟩

/-! ## `seek_restart` -/

theorem GWF_key_lt {gs : List Group} (hw : GWF gs) {i j : Nat} (hi : i < gs.length) (hj : j < gs.length)
    (hij : i < j) : lexLt gs[i].key gs[j].key = true :=
  (List.pairwise_iff_getElem.1 hw.1) i j hi hj hij

theorem read_groups (gs : List Group) (ht : tot gs < 65536) (hn : gs.length < 65536) :
    (Header.read (encodePage gs)).groups = gs.length := by
  by_cases hne : gs = []
  · subst hne; simp [encodePage, Header.read]
  · rw [encodePage_read gs hne ht hn]

/-- **`StrRange::seek_restart`**. Given a monotone `before` (a string that comes before the bound
    makes every smaller string come before it), a cursor just entered into the page of `gs` is left
    at group `n`: either the start of the page, or a restart `16 (lo - 1)` where `lo` is the partition
    point of the restart keys. The groups before `n` all come before `lo`, and every group from
    `n + 16` on does not, so at most a restart interval of groups lies between the cursor and the
    first string at or after `lo`; the reader there is in step with the encoder on the rest. -/
theorem seekRestart_spec {gs : List Group} (hw : GWF gs) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (hout : (encGroups gs).out.length < 4294967296) (before : Bytes → Bool)
    (hbm : ∀ a b, lexLt a b = true → before b = true → before a = true) (c : Cur)
    (hpage : c.page = some (encodePage gs)) (hat : c.at_ = PT.new (encodePage gs)) :
    ∃ n, PRep (c.seekRestart before).at_ (flat (gs.drop n)) ∧
      (c.seekRestart before).page = c.page ∧ (c.seekRestart before).path = c.path ∧
      (c.seekRestart before).hi = c.hi ∧ (c.seekRestart before).done = c.done ∧
      (c.seekRestart before).at_.docsLeft = 0 ∧
      (∀ g ∈ gs.take n, before g.key = true) ∧ (∀ g ∈ gs.drop (n + 16), before g.key = false) := by
  have hrd := read_groups gs ht hn
  have hv : PRep (PT.new (encodePage gs)) (flat gs) := PRep_new ⟨gs, hw, ht, hn, rfl, rfl⟩
  -- restart keys, indexed
  have hrk : ∀ j (hj : 16 * j < gs.length),
      restartKey (encodePage gs) (Header.read (encodePage gs)) j = (gs[16 * j]'hj).key :=
    fun j hj => restartKey_encodePage gs ht hn hout j hj
  have hmono : ∀ i j (hi : 16 * i < gs.length) (hj : 16 * j < gs.length), i ≤ j →
      before (gs[16 * j]'hj).key = true → before (gs[16 * i]'hi).key = true := by
    intro i j hi hj hij hb
    by_cases he : i = j
    · subst he; exact hb
    · exact hbm _ _ (GWF_key_lt hw hi hj (by omega)) hb
  have hmonoG : ∀ i j (hi : i < gs.length) (hj : j < gs.length), i ≤ j →
      before gs[j].key = true → before gs[i].key = true := by
    intro i j hi hj hij hb
    by_cases he : i = j
    · subst he; exact hb
    · exact hbm _ _ (GWF_key_lt hw hi hj (by omega)) hb
  obtain ⟨N, hN⟩ : ∃ N, N = (Header.read (encodePage gs)).restarts := ⟨_, rfl⟩
  have hNe : N = (gs.length + 15) / 16 := by
    rw [hN]; simp [Header.restarts, hrd, RESTART_EVERY]
  obtain ⟨P, hPdef⟩ : ∃ P : Nat → Bool,
      P = fun j => before (restartKey (encodePage gs) (Header.read (encodePage gs)) j) := ⟨_, rfl⟩
  have hPk : ∀ j (hj : 16 * j < gs.length), P j = before (gs[16 * j]'hj).key := by
    intro j hj; rw [hPdef]; simp only [hrk j hj]
  have hP : ∀ i j, i ≤ j → j < N → P j = true → P i = true := by
    intro i j hij hjN hb
    have hj : 16 * j < gs.length := by omega
    have hi : 16 * i < gs.length := by omega
    rw [hPk j hj] at hb; rw [hPk i hi]
    exact hmono i j hi hj hij hb
  obtain ⟨b1, b2, b3, b4⟩ := bsearch_spec P N hP (N - 0) 0 N rfl (by omega) (Nat.le_refl _)
    (fun i hi => by omega) (fun i hi hin => by omega)
  obtain ⟨L, hL⟩ : ∃ L, L = bsearch P 0 N := ⟨_, rfl⟩
  rw [← hL] at b1 b2 b3 b4
  have hM : ∀ M (h1 : L ≤ M) (h2 : M < N), before (gs[16 * M]'(by omega)).key = false := by
    intro M hM1 hM2
    have := b4 M hM1 hM2
    rw [hPk M (by omega)] at this; exact this
  -- the unchanged cursor, and the jump
  have hcase : (c.seekRestart before) = if L > 1 then c.restartTo (encodePage gs) (L - 1) else c := by
    unfold Cur.seekRestart
    rw [hpage, hL, hPdef, hN]
    rfl
  by_cases hL1 : L > 1
  · rw [hcase, if_pos hL1]
    have hr : 16 * (L - 1) < gs.length := by omega
    have hrep := restart_rep gs ht hn hout (L - 1) hr
    have hat' : (c.restartTo (encodePage gs) (L - 1)).at_ =
        ⟨(encodePage gs).drop ((Header.read (encodePage gs)).data + Header.restartOffset (encodePage gs) (L - 1)),
          (Header.read (encodePage gs)).groups - (L - 1) * RESTART_EVERY, 0, 0, []⟩ := by
      simp [Cur.restartTo, hat, PT.new]
    refine ⟨16 * (L - 1), ?_, rfl, rfl, rfl, rfl, by rw [hat'], ?_, ?_⟩
    · refine ⟨0, [], ⟨16 * (L - 1), [], [], []⟩, gs.drop (16 * (L - 1)),
        fun g hg => hw.gok g (List.mem_of_mem_drop hg), ⟨by simp, List.Pairwise.nil⟩, ?_, by simp [remaining]⟩
      rw [hat']
      exact hrep
    · intro g hg
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
      simp only [List.length_take, List.getElem_take] at hi ⊢
      have hi' : i < gs.length := by omega
      have h0 : before (gs[16 * (L - 1)]'hr).key = true := by
        have := b3 (L - 1) (by omega)
        rw [hPk (L - 1) hr] at this; exact this
      exact hmonoG i (16 * (L - 1)) hi' hr (by omega) h0
    · intro g hg
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
      simp only [List.length_drop, List.getElem_drop] at hi ⊢
      have hi' : 16 * (L - 1) + 16 + i < gs.length := by omega
      have hl : 16 * L < gs.length := by omega
      have h0 := hM L (Nat.le_refl _) (by omega)
      by_cases hb : before gs[16 * (L - 1) + 16 + i].key = true
      · have := hmonoG (16 * L) (16 * (L - 1) + 16 + i) hl hi' (by omega) hb
        rw [h0] at this; simp at this
      · simpa using hb
  · rw [hcase, if_neg hL1]
    refine ⟨0, by simpa [hat] using hv, rfl, rfl, rfl, rfl, by simp [hat, PT.new], by simp, ?_⟩
    intro g hg
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
    simp only [List.length_drop, List.getElem_drop] at hi ⊢
    have hi' : 0 + 16 + i < gs.length := by omega
    have hl : 16 < gs.length := by omega
    have h0 := hM 1 (by omega) (by omega)
    have h16 : before (gs[16]'hl).key = false := by simpa using h0
    by_cases hb : before gs[0 + 16 + i].key = true
    · have := hmonoG 16 (0 + 16 + i) hl hi' (by omega) hb
      rw [h16] at this; simp at this
    · simpa using hb

theorem dropWhile_append_all {α} (p : α → Bool) (A X : List α) (h : ∀ x ∈ A, p x = true) :
    (A ++ X).dropWhile p = X.dropWhile p := by
  rw [List.dropWhile_append, CowBTree.dropWhile_all p _ h]; simp

theorem out_le_blob (gs : List Group) : (encGroups gs).out.length ≤ (encodePage gs).length := by
  by_cases hne : gs = []
  · subst hne; simp [encGroups, Enc.init]
  · rw [encodePage_blob gs hne]; simp only [List.length_append]; omega

theorem keyBeforeLo_mono (lo : Bound) (a b : Bytes) (h : lexLt a b = true) (hb : keyBeforeLo lo b = true) :
    keyBeforeLo lo a = true := by
  cases lo with
  | unbounded => simp [keyBeforeLo] at hb
  | included k => exact lexLt_trans _ _ _ h hb
  | excluded k =>
    simp only [keyBeforeLo, lexLe, Bool.or_eq_true, decide_eq_true_eq] at hb ⊢
    rcases hb with hb | rfl
    · exact Or.inl (lexLt_trans _ _ _ h hb)
    · exact Or.inl h

theorem mem_flat {gs : List Group} {t : Tup} : t ∈ flat gs ↔ ∃ g ∈ gs, ∃ d ∈ g.docs, t = (g.key, d) := by
  simp [flat, List.mem_flatMap, List.mem_map, eq_comm]

/-- The seek of `StrRange::new` (the optional `seek_restart`) leaves the first tuple not before `lo`
    where it was. -/
theorem seek_step (lo : Bound) (it0 : Cur) (b0 : List Nat) (ts0 R : List Tup) (hv : Valid b0 ts0)
    (hsz : b0.length < 4294967296) (hpage : it0.page = some b0) (hat : it0.at_ = PT.new b0)
    (hrel : Rel it0 (ts0 ++ R)) (hR : R = restStack it0.path) :
    ∃ ts1, Rel (match lo with | .unbounded => it0 | _ => it0.seekRestart (keyBeforeLo lo)) ts1 ∧
      ts1.dropWhile (fun t => keyBeforeLo lo t.1) = (ts0 ++ R).dropWhile (fun t => keyBeforeLo lo t.1) ∧
      (match lo with | .unbounded => it0 | _ => it0.seekRestart (keyBeforeLo lo)).at_.docsLeft = 0 ∧
      (match lo with | .unbounded => it0 | _ => it0.seekRestart (keyBeforeLo lo)).hi = it0.hi ∧
      (match lo with | .unbounded => it0 | _ => it0.seekRestart (keyBeforeLo lo)).done = it0.done := by
  have main : lo ≠ .unbounded →
      ∃ ts1, Rel (it0.seekRestart (keyBeforeLo lo)) ts1 ∧
        ts1.dropWhile (fun t => keyBeforeLo lo t.1) = (ts0 ++ R).dropWhile (fun t => keyBeforeLo lo t.1) ∧
        (it0.seekRestart (keyBeforeLo lo)).at_.docsLeft = 0 ∧
        (it0.seekRestart (keyBeforeLo lo)).hi = it0.hi ∧ (it0.seekRestart (keyBeforeLo lo)).done = it0.done := by
    intro _
    obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
    have hout : (encGroups gs).out.length < 4294967296 := Nat.lt_of_le_of_lt (out_le_blob gs) hsz
    obtain ⟨n, s1, s2, s3, s4, s5, s6, s7, s8⟩ :=
      seekRestart_spec hw ht hn hout (keyBeforeLo lo) (keyBeforeLo_mono lo) it0 hpage hat
    refine ⟨flat (gs.drop n) ++ restStack it0.path, ⟨by rw [s2, hpage]; simp, by rw [s3]; exact hrel.2.1,
      flat (gs.drop n), s1, by rw [s3]⟩, ?_, s6, s4, s5⟩
    have hsplit : flat gs = flat (gs.take n) ++ flat (gs.drop n) := by rw [← flat_append, List.take_append_drop]
    have hP : ∀ x ∈ flat (gs.take n), (fun t : Tup => keyBeforeLo lo t.1) x = true := by
      intro x hx
      obtain ⟨g, hg, d, _, rfl⟩ := mem_flat.1 hx
      exact s7 g hg
    rw [hR, hsplit, List.append_assoc, dropWhile_append_all _ _ _ hP]
  cases lo with
  | unbounded =>
    refine ⟨ts0 ++ R, ?_, rfl, by simp [hat, PT.new], rfl, rfl⟩
    exact hrel
  | included k => exact main (by simp)
  | excluded k => exact main (by simp)

/-- **`StrRange::new`** on a well-formed tree: the cursor lands on the first tuple at or after `lo`: it
    visits exactly `(toList root).dropWhile before_lo`, is in a state `next` can run from, and its
    upper bound is `hi`; if it is spent already, nothing within `hi` is left. -/
theorem new_spec (H : Nat) (root : SNode) (lo hi : Bound) (hw : TWF H root) :
    ∃ ts', Good (Cur.new H root lo hi) ts' ∧
      ts' = (toList H root).dropWhile (fun t => keyBeforeLo lo t.1) ∧
      (Cur.new H root lo hi).hi = hi ∧
      ((Cur.new H root lo hi).done = true → ts'.takeWhile (fun t => !keyPastHi hi t.1) = []) := by
  rcases hq : descendBy (routeIdx lo) H root [] with ⟨p0, b0⟩
  have hd := descend_new lo H root [] p0 b0 hw (by simp [restStack]) hq
  obtain ⟨hpw, hleaf⟩ := descendBy_wf (routeIdx lo) (routeIdx_lt lo) H root [] p0 b0 hw (by simp [PathWF]) hq
  obtain ⟨⟨ts0, hv⟩, hdoms, hsz⟩ := hleaf
  have hent := hv.entries
  have hrs : restStack ([] : List Frame) = [] := rfl
  rw [hrs, List.append_nil] at hd
  unfold Cur.new
  simp only [hq]
  have hrel0 : Rel (Cur.enter { path := p0, page := none, at_ := ⟨[], 0, 0, 0, []⟩, hi := hi, done := false } b0)
      (ts0 ++ restStack p0) :=
    ⟨by simp [Cur.enter], hpw, ts0, PRep_new hv, rfl⟩
  obtain ⟨ts1, r1, r2, r3, r4, r5⟩ := seek_step lo
    (Cur.enter { path := p0, page := none, at_ := ⟨[], 0, 0, 0, []⟩, hi := hi, done := false } b0) b0 ts0
    (restStack p0) hv hsz rfl rfl hrel0 rfl
  generalize (match lo with
    | .unbounded => Cur.enter { path := p0, page := none, at_ := ⟨[], 0, 0, 0, []⟩, hi := hi, done := false } b0
    | _ => (Cur.enter { path := p0, page := none, at_ := ⟨[], 0, 0, 0, []⟩, hi := hi, done := false } b0).seekRestart
        (keyBeforeLo lo)) = it1 at r1 r2 r3 r4 r5 ⊢
  have hT0 : ts1.dropWhile (fun t => keyBeforeLo lo t.1) = (toList H root).dropWhile (fun t => keyBeforeLo lo t.1) := by
    rw [r2, ← hd, hent]
  have h4 : it1.hi = hi := r4
  have h5 : it1.done = false := r5
  obtain ⟨l1, l2⟩ := loadGroup_spec _ it1 ts1 rfl r1 r3
  rcases hl : it1.loadGroup with ⟨ok, it2⟩
  cases ok with
  | false =>
    obtain ⟨a1, a2, a3, a4⟩ := l1 it2 hl
    simp only [hl]
    refine ⟨[], ⟨a2, fun h => by simp at h⟩, ?_, by simpa [h4] using a3, by simp⟩
    rw [← hT0, a1]; rfl
  | true =>
    obtain ⟨a1, a2, a3, a4⟩ := l2 it2 hl
    simp only [hl]
    obtain ⟨ts', b1, b2, b3, b4, b5⟩ := skipLoop_spec lo it2 ts1 a1 a2 (a4.trans h5)
    refine ⟨ts', ⟨b1, fun hdn hdl => ?_⟩, by rw [b2, hT0], by rw [b3, a3, h4], fun hdn => ?_⟩
    · have := (b5 hdn).2; rw [a3, h4] at this; rw [b3, a3, h4]; exact this
    · have := b4 hdn; rwa [a3, h4] at this

/-! ## The range: the docs of the tuples whose string lies between the bounds -/

/-- `lo` holds of a string: the string is not before the lower bound. -/
def loOK : Bound → Bytes → Bool
  | .included k, key => !lexLt key k
  | .excluded k, key => lexLt k key
  | .unbounded, _ => true

/-- `hi` holds of a string: the string is not past the upper bound. -/
def hiOK : Bound → Bytes → Bool
  | .included k, key => !lexLt k key
  | .excluded k, key => lexLt key k
  | .unbounded, _ => true

theorem not_keyBeforeLo (lo : Bound) (key : Bytes) : (!keyBeforeLo lo key) = loOK lo key := by
  cases lo with
  | unbounded => rfl
  | included k => rfl
  | excluded k =>
    simp only [keyBeforeLo, lexLe, loOK]
    by_cases h1 : lexLt key k = true
    · have := lexLt_asymm _ _ h1; simp [h1, this]
    · by_cases h2 : key = k
      · subst h2; simp [lexLt_irrefl]
      · rcases lexLt_total key k h2 with h | h
        · exact absurd h h1
        · simp [h1, h2, h]

theorem not_keyPastHi (hi : Bound) (key : Bytes) : (!keyPastHi hi key) = hiOK hi key := by
  cases hi with
  | unbounded => rfl
  | included k => rfl
  | excluded k =>
    simp only [keyPastHi, lexLe, hiOK]
    by_cases h1 : lexLt k key = true
    · have := lexLt_asymm _ _ h1; simp [h1, this]
    · by_cases h2 : k = key
      · subst h2; simp [lexLt_irrefl]
      · rcases lexLt_total k key h2 with h | h
        · exact absurd h h1
        · simp [h1, h2, h]

theorem keyBeforeLo_tup_mono (lo : Bound) {a b : Tup} (h : TupLt a b) (hb : keyBeforeLo lo b.1 = true) :
    keyBeforeLo lo a.1 = true := by
  rcases h with h | ⟨he, _⟩
  · exact keyBeforeLo_mono lo _ _ h hb
  · rw [he]; exact hb

theorem keyPastHi_tup_mono (hi : Bound) {a b : Tup} (h : TupLt a b) (ha : keyPastHi hi a.1 = true) :
    keyPastHi hi b.1 = true := by
  rcases h with h | ⟨he, _⟩
  · cases hi with
    | unbounded => simp [keyPastHi] at ha
    | included k => exact lexLt_trans _ _ _ ha h
    | excluded k =>
      simp only [keyPastHi, lexLe, Bool.or_eq_true, decide_eq_true_eq] at ha ⊢
      rcases ha with ha | rfl
      · exact Or.inl (lexLt_trans _ _ _ ha h)
      · exact Or.inl h
  · rw [← he]; exact ha

theorem takeWhile_filter_of (q : Tup → Bool) (hq : ∀ a b, TupLt a b → q b = true → q a = true) (r : Tup → Bool) :
    ∀ l : List Tup, SS l → (∀ t ∈ l, r t = true) → l.takeWhile q = l.filter (fun t => r t && q t)
  | [], _, _ => rfl
  | a :: l, hs, hr => by
    have hs' := List.pairwise_cons.1 hs
    rw [List.takeWhile_cons, List.filter_cons]
    have ra := hr a List.mem_cons_self
    by_cases qa : q a = true
    · simp only [qa, ↓reduceIte, ra, Bool.true_and]
      rw [takeWhile_filter_of q hq r l hs'.2 (fun t ht => hr t (List.mem_cons_of_mem _ ht))]
    · have qa' : q a = false := by simpa using qa
      simp only [qa', Bool.false_eq_true, ↓reduceIte, Bool.and_false]
      symm; rw [List.filter_eq_nil_iff]
      intro e he
      have : q e = false := by
        by_cases h : q e = true
        · exact absurd (hq a e (hs'.1 e he) h) qa
        · simpa using h
      simp [this]

/-- On sorted tuples, skipping those before `lo` and then taking those not past `hi` is the filter
    for both bounds. -/
theorem dropTake_filter (p q : Tup → Bool) (hp : ∀ a b, TupLt a b → p b = true → p a = true)
    (hq : ∀ a b, TupLt a b → q b = true → q a = true) :
    ∀ l : List Tup, SS l → (l.dropWhile p).takeWhile q = l.filter (fun t => !p t && q t)
  | [], _ => rfl
  | a :: l, hs => by
    have hs' := List.pairwise_cons.1 hs
    rw [List.dropWhile_cons, List.filter_cons]
    by_cases pa : p a = true
    · simp only [pa, ↓reduceIte, Bool.not_true, Bool.false_and, Bool.false_eq_true]
      exact dropTake_filter p q hp hq l hs'.2
    · have pa' : p a = false := by simpa using pa
      simp only [pa', Bool.false_eq_true, ↓reduceIte, Bool.not_false, Bool.true_and]
      have hall : ∀ t ∈ a :: l, (fun t => !p t) t = true := by
        intro t ht
        rcases List.mem_cons.1 ht with rfl | ht
        · simp [pa']
        · have : p t = false := by
            by_cases h : p t = true
            · exact absurd (hp a t (hs'.1 t ht) h) pa
            · simpa using h
          simp [this]
      have := takeWhile_filter_of q hq (fun t => !p t) (a :: l) hs hall
      rw [List.filter_cons] at this
      simpa [pa'] using this

theorem out_new_eq (c : Cur) (ts : List Tup) (hi : Bound) (hh : c.hi = hi)
    (hd : c.done = true → ts.takeWhile (fun t => !keyPastHi hi t.1) = []) :
    out c ts = ts.takeWhile (fun t => !keyPastHi hi t.1) := by
  by_cases h : c.done = true
  · rw [out_done h, hd h]
  · have h' : c.done = false := by simpa using h
    rw [out_live h', hh]

/-- **The headline: `StrRange::next`, collected until `None`, yields exactly the docs of the tuples
    whose string lies in the range, in `(string, doc)` order**, on every well-formed tree. -/
theorem range_yields (H : Nat) (root : SNode) (lo hi : Bound) (hw : TWF H root) :
    (Cur.new H root lo hi).Yields
      (((toList H root).filter (fun t => loOK lo t.1 && hiOK hi t.1)).map Prod.snd) := by
  obtain ⟨ts', hg, hts, hhi, hdone⟩ := new_spec H root lo hi hw
  have hss := (TWF_props H root hw).1
  have hfil := dropTake_filter (fun t : Tup => keyBeforeLo lo t.1) (fun t : Tup => !keyPastHi hi t.1)
    (fun a b h hb => keyBeforeLo_tup_mono lo h hb)
    (fun a b h hb => by
      have : keyPastHi hi b.1 = false := by simpa using hb
      by_cases ha : keyPastHi hi a.1 = true
      · have := keyPastHi_tup_mono hi h ha; simp_all
      · simpa using ha)
    (toList H root) hss
  have hout := out_new_eq _ ts' hi hhi hdone
  have hy := yields_of_out _ (Cur.new H root lo hi) ts' rfl hg
  rw [hout, hts, hfil] at hy
  have hfe : (fun t : Tup => loOK lo t.1 && hiOK hi t.1) = (fun t : Tup => !keyBeforeLo lo t.1 && !keyPastHi hi t.1) := by
    funext t; rw [← not_keyBeforeLo, ← not_keyPastHi]
  rw [hfe]; exact hy

/-- The tuples of the range: every tuple whose string passes both bounds. -/
theorem range_yields_spec (H : Nat) (root : SNode) (lo hi : Bound) (hw : TWF H root) :
    (Cur.new H root lo hi).Yields
      ((((toList H root).filter (fun t => loOK lo t.1 && hiOK hi t.1))).map Prod.snd) :=
  range_yields H root lo hi hw

/-! ## `PageTree::range` and `point` -/

/-- A string page tree: its height (ghost) and root. -/
structure PageTree where
  h : Nat
  root : SNode

/-- `PageTree::range`: the cursor of `StrRange::new` over this root. -/
def PageTree.range (t : PageTree) (lo hi : Bound) : Cur := Cur.new t.h t.root lo hi

/-- `PageTree::point`: the range from `key` to `key`, both included. -/
def PageTree.point (t : PageTree) (key : Bytes) : Cur := t.range (.included key) (.included key)

theorem PageTree.range_eq (t : PageTree) (lo hi : Bound) : t.range lo hi = Cur.new t.h t.root lo hi := rfl

theorem PageTree.point_eq (t : PageTree) (key : Bytes) :
    t.point key = Cur.new t.h t.root (.included key) (.included key) := rfl

/-- **`PageTree::range`** yields the docs of the tuples between the bounds. -/
theorem PageTree.range_yields (t : PageTree) (lo hi : Bound) (hw : TWF t.h t.root) :
    (t.range lo hi).Yields (((toList t.h t.root).filter (fun x => loOK lo x.1 && hiOK hi x.1)).map Prod.snd) :=
  StrLeaf.range_yields t.h t.root lo hi hw

/-- **`PageTree::point`** yields the docs under `key`, in doc order. -/
theorem PageTree.point_yields (t : PageTree) (key : Bytes) (hw : TWF t.h t.root) :
    (t.point key).Yields (((toList t.h t.root).filter (fun x => decide (x.1 = key))).map Prod.snd) := by
  have := t.range_yields (.included key) (.included key) hw
  have hfe : (fun x : Tup => decide (x.1 = key)) =
      (fun x : Tup => loOK (.included key) x.1 && hiOK (.included key) x.1) := by
    funext x
    simp only [loOK, hiOK]
    by_cases h : x.1 = key
    · subst h; simp [lexLt_irrefl]
    · rcases lexLt_total x.1 key h with h1 | h1
      · simp [h, h1, lexLt_asymm _ _ h1]
      · simp [h, h1, lexLt_asymm _ _ h1]
  rw [hfe]; exact this

/-! ## `StrRanges` -/

/-- `StrRanges`: the snapshot, the ranges not yet opened, the open one. -/
structure Rs where
  tree : PageTree
  ranges : List (Bound × Bound)
  current : Option Cur

/-- `StrRanges::new`. -/
def Rs.new (t : PageTree) (ranges : List (Bound × Bound)) : Rs := ⟨t, ranges, none⟩

/-- `StrRanges::next`: the open range's next doc, else open the next range and go again. -/
def Rs.next (r : Rs) : Option Nat × Rs :=
  let x : Option Nat × Option Cur := match r.current with
    | none => (none, none)
    | some c => ((c.next).1, some (c.next).2)
  match x.1 with
  | some d => (some d, { r with current := x.2 })
  | none =>
    match hr : r.ranges with
    | [] => (none, { r with current := x.2 })
    | (lo, hi) :: rest => Rs.next { r with ranges := rest, current := some (r.tree.range lo hi) }
termination_by r.ranges.length
decreasing_by simp [hr]

/-- The ranges iterator yields `ds` and then `None`. -/
inductive Rs.Yields : Rs → List Nat → Prop
  | stop (r : Rs) : r.next.1 = none → Rs.Yields r []
  | step (r : Rs) (d : Nat) (r' : Rs) (ds : List Nat) : r.next = (some d, r') → Rs.Yields r' ds →
      Rs.Yields r (d :: ds)

theorem Rs.Yields.of_next_eq {r r2 : Rs} (h : r.next = r2.next) {ds : List Nat} (hy : r2.Yields ds) :
    r.Yields ds := by
  cases hy with
  | stop _ hn => exact Rs.Yields.stop r (by rw [h]; exact hn)
  | step _ d r' ds hn hy' => exact Rs.Yields.step r d r' ds (by rw [h]; exact hn) hy'

theorem Rs.next_cons (t : PageTree) (lo hi : Bound) (rest : List (Bound × Bound)) (cur : Option Cur)
    (hcur : cur = none ∨ ∃ c, cur = some c ∧ c.next.1 = none) :
    Rs.next ⟨t, (lo, hi) :: rest, cur⟩ = Rs.next ⟨t, rest, some (t.range lo hi)⟩ := by
  rw [Rs.next]
  rcases hcur with rfl | ⟨c, rfl, hc⟩
  · simp
  · simp [hc]

theorem rs_yields_aux (t : PageTree) (D : Bound → Bound → List Nat)
    (hD : ∀ lo hi, (t.range lo hi).Yields (D lo hi)) :
    ∀ (ranges : List (Bound × Bound)) (cur : Option Cur),
      (cur = none ∨ ∃ c, cur = some c ∧ c.next.1 = none) →
      Rs.Yields ⟨t, ranges, cur⟩ (ranges.flatMap (fun p => D p.1 p.2)) := by
  intro ranges
  induction ranges with
  | nil =>
    intro cur hc
    refine Rs.Yields.stop _ ?_
    rw [Rs.next]
    rcases hc with rfl | ⟨c, rfl, hc⟩
    · simp
    · simp [hc]
  | cons p rest ih =>
    intro cur hc
    obtain ⟨lo, hi⟩ := p
    refine Rs.Yields.of_next_eq (Rs.next_cons t lo hi rest cur hc) ?_
    -- the opened range, then the rest
    have hB : ∀ (c : Cur) (ds : List Nat), c.Yields ds →
        Rs.Yields ⟨t, rest, some c⟩ (ds ++ rest.flatMap (fun p => D p.1 p.2)) := by
      intro c ds hy
      induction hy with
      | stop c hn =>
        simpa using ih (some c) (Or.inr ⟨c, rfl, hn⟩)
      | step c d c' ds hn _ ih2 =>
        refine Rs.Yields.step _ d ⟨t, rest, some c'⟩ _ ?_ ih2
        rw [Rs.next]
        simp [hn]
    simpa using hB (t.range lo hi) (D lo hi) (hD lo hi)

/-- **`StrRanges::new` / `next`**: given that each range's cursor yields its docs `D lo hi`, the
    iterator yields the concatenation of the ranges' docs in order, opening each range only when
    the one before it is spent, all over the one snapshot `t`. -/
theorem rs_yields (t : PageTree) (D : Bound → Bound → List Nat)
    (hD : ∀ lo hi, (t.range lo hi).Yields (D lo hi)) (ranges : List (Bound × Bound)) :
    (Rs.new t ranges).Yields (ranges.flatMap (fun p => D p.1 p.2)) :=
  rs_yields_aux t D hD ranges none (Or.inl rfl)

/-- **The string ranges iterator, end to end**: over a well-formed tree, the docs of every
    `(lo, hi)` in `ranges`, each the tuples whose string lies in it, concatenated in order. (The
    ranges are disjoint by contract, so no doc repeats; the equation holds regardless.) -/
theorem rs_yields_spec (t : PageTree) (hw : TWF t.h t.root) (ranges : List (Bound × Bound)) :
    (Rs.new t ranges).Yields (ranges.flatMap (fun p =>
      ((toList t.h t.root).filter (fun x => loOK p.1 x.1 && hiOK p.2 x.1)).map Prod.snd)) :=
  rs_yields t _ (fun lo hi => t.range_yields lo hi hw) ranges

/-! ## The small functions -/

/-- **`StrRange::enter`**: the cursor is in the page, at its first group, with the header's group
    count, nothing read: the reader state of `PageTuples::new`. -/
theorem enter_spec (c : Cur) (b : List Nat) :
    (c.enter b).at_ = PT.new b ∧ (c.enter b).page = some b ∧ (c.enter b).path = c.path ∧
    (c.enter b).hi = c.hi ∧ (c.enter b).done = c.done := ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- **`StrRange::past_hi`**: the current string is beyond the upper bound exactly when it fails the
    bound (`Included(k)`: `key > k`; `Excluded(k)`: `key >= k`; `Unbounded`: never). -/
theorem pastHi_spec (c : Cur) : c.pastHi = !hiOK c.hi c.at_.key := by
  unfold Cur.pastHi
  rw [← not_keyPastHi]; simp

theorem keyPastHi_included (k key : Bytes) : keyPastHi (.included k) key = lexLt k key := rfl
theorem keyPastHi_excluded (k key : Bytes) : keyPastHi (.excluded k) key = (lexLt k key || decide (k = key)) := rfl
theorem keyPastHi_unbounded (key : Bytes) : keyPastHi .unbounded key = false := rfl

/-- **`Branch::child_index`** on sorted separators is the number of separators `<=` the target. -/
theorem childIndex_eq_count (seps : List Tup) (hs : SS seps) (k : Bytes) (d : Nat) :
    childIndex seps k d = (seps.filter (fun s => tupLe s (k, d))).length := by
  unfold childIndex
  induction seps with
  | nil => rfl
  | cons s ss ih =>
    have hs' := List.pairwise_cons.1 hs
    rw [List.takeWhile_cons, List.filter_cons]
    by_cases h : tupLe s (k, d) = true
    · simp only [h, ↓reduceIte, List.length_cons]
      rw [ih hs'.2]
    · have h' : tupLe s (k, d) = false := by simpa using h
      simp only [h', Bool.false_eq_true, ↓reduceIte, List.length_nil]
      symm
      rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
      intro b hb
      by_cases hb' : tupLe b (k, d) = true
      · exfalso
        have h1 := TupLt_of_lt_le (hs'.1 b hb) hb'
        have h2 : TupLt (k, d) s := by
          refine Classical.byContradiction fun hc => h ?_
          exact (tupLe_iff s (k, d)).2 hc
        exact TupLt_irrefl _ (TupLt_trans h2 h1)
      · simpa using hb'

/-- **`StrRange::next_page`** (tree level): the page it enters is the next leaf in order. -/
theorem nextPage_rest (c : Cur) (ts : List Tup) (hr : Rel c ts) (hg : c.at_.groupsLeft = 0)
    (hd : c.at_.docsLeft = 0) (c1 : Cur) (hn : c.nextPage = (true, c1)) :
    Rel c1 ts ∧ c1.at_.docsLeft = 0 :=
  let h := (nextPage_spec c c1 true ts hn hr hg hd).2 rfl
  ⟨h.1, h.2.1⟩

/-- **`StrRange::load_group`**: with the current group spent it loads the next one, keeping the
    tuples still to visit; it fails exactly when none is left. -/
theorem load_group_spec (c : Cur) (ts : List Tup) (hr : Rel c ts) (hd : c.at_.docsLeft = 0) :
    (c.loadGroup.1 = false ↔ ts = []) ∧
    (c.loadGroup.1 = true → Rel c.loadGroup.2 ts ∧ 0 < c.loadGroup.2.at_.docsLeft) := by
  obtain ⟨l1, l2⟩ := loadGroup_spec _ c ts rfl hr hd
  rcases hq : c.loadGroup with ⟨ok, c'⟩
  cases ok with
  | false =>
    obtain ⟨a1, _⟩ := l1 c' hq
    exact ⟨⟨fun _ => a1, fun _ => rfl⟩, by simp⟩
  | true =>
    obtain ⟨a1, a2, _⟩ := l2 c' hq
    refine ⟨⟨by simp, fun h => ?_⟩, fun _ => ⟨a1, a2⟩⟩
    obtain ⟨d, ts1, hts⟩ := Rel_head a1 a2
    rw [hts] at h; simp at h

/-! ## The well-formedness predicate is satisfiable -/

theorem TWF_empty_leaf : TWF 0 (.leaf []) :=
  ⟨⟨[], by simpa [empty_eq] using empty_valid⟩, by simp [entries_nil], by decide⟩

theorem TWF_two_leaves : TWF 1 (.branch [([], 0)] [.leaf [], .leaf []]) :=
  ⟨List.Pairwise.cons (fun _ h => by simp at h) List.Pairwise.nil,
    TWF_empty_leaf, by simp [toList, entries_nil], by simp [toList, entries_nil], TWF_empty_leaf⟩

end StrLeaf
