import FalkorCowBTree.StrLeafMerge

/-!
# `StrLeafPacker`: `encode`, `decode`, `concat_groups`, `split_groups`, `balanced_split`

The group-level helpers of `str_leaf.rs` that `StrLeaf::combine` and `Packer::finish` use to move
tuples between pages. All are stated on the tuples they carry (`flat`): none loses, repeats or
reorders a tuple.

* `Pg b ts`: the blob `b` is the page of the tuples `ts` (a canonical `encodePage` of a well-formed
  group list within the `u16` header counts); `pg_entries`: reading `b` back gives `ts`.
* `encode` / `decode`: `pg_encode`, `entries_decode`.
* `concat_groups`: `flat_concatGroups`.
* `split_groups`: `splitAux_spec` (both halves are well-formed groups, the left holds `at` tuples).
* `balanced_split`: `balancedSplit_spec` (two non-empty pages that both fit, jointly the same tuples).
-/

namespace StrLeaf

/-! ## What a page blob holds -/

/-- The blob `b` is the page of the tuples `ts`. -/
def Pg (b : List Nat) (ts : List Tup) : Prop :=
  ∃ gs, GOK gs ∧ gs.length < 65536 ∧ tot gs < 65536 ∧ b = encodePage gs ∧ flat gs = ts

theorem pg_entries {b : List Nat} {ts : List Tup} (h : Pg b ts) : entries b = ts := by
  obtain ⟨gs, hg, hn, ht, rfl, rfl⟩ := h
  by_cases hne : gs = []
  · subst hne; simp [encodePage, entries, drain, PT.new, Header.read, PT.nextDoc, PT.nextGroup, flat]
  · exact entries_encodePage gs hg hne ht hn

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::count` [PROVEN] Page::count (trait): StrLeaf instance count_valid (StrLeafPage)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<StrLeaf as Page>::count` [PROVEN] count: count_valid (StrLeafPage)
/-- `StrLeaf::count` reads the header: the number of tuples. -/
def count (blob : List Nat) : Nat := (Header.read blob).tuples

theorem pg_count {b : List Nat} {ts : List Tup} (h : Pg b ts) : count b = ts.length := by
  obtain ⟨gs, hg, hn, ht, rfl, rfl⟩ := h
  by_cases hne : gs = []
  · subst hne; simp [count, encodePage, Header.read, flat]
  · simp [count, encodePage_read gs hne ht hn, flat_length]

theorem pg_finish {w : PW} {gs : List Group} (h : PW.Act w gs) (hok : GOK gs) (ht : tot gs < 65536)
    (hn : gs.length < 65536) : Pg w.finish (flat gs) :=
  ⟨gs, hok, hn, ht, PW.finish_act h hok ht hn, rfl⟩

theorem pg_writeAll {ts : List Tup} (hss : SS ts) (hn : ts.length < 65536) : Pg (writeAll {} ts).finish ts := by
  obtain ⟨gs, ha, hf, hok⟩ := writeAll_act ts {} [] PW.act_init (by intro g hg; simp at hg) (by simpa [flat] using hss)
  have hf' : flat gs = ts := by simpa [flat] using hf
  have ht : tot gs = ts.length := by rw [← flat_length, hf']
  have hgl := groups_le_tot hok
  have := pg_finish ha hok (by omega) (by omega)
  rwa [hf'] at this

/-! ## `encode`, `decode` -/

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `encode` [PROVEN] encode: pg_encode (StrLeafPacker)
/-- `encode`: a page written from the groups' tuples in order. -/
def encode (gs : List Group) : List Nat := (writeAll {} (flat gs)).finish

theorem pg_encode {gs : List Group} (hss : SS (flat gs)) (ht : tot gs < 65536) :
    Pg (encode gs) (flat gs) :=
  pg_writeAll hss (by rw [flat_length]; exact ht)

/-- Append one tuple to a group list: onto the last group if its string is the tuple's. -/
def push (gs : List Group) (t : Tup) : List Group :=
  match gs.reverse with
  | g :: r => if g.key = t.1 then r.reverse ++ [⟨g.key, g.docs ++ [t.2]⟩] else gs ++ [⟨t.1, [t.2]⟩]
  | [] => [⟨t.1, [t.2]⟩]

/-- The groups of a tuple list (`decode`'s loop: a tuple with the previous one's string joins its
    group, any other starts one). -/
def regroup (ts : List Tup) : List Group := ts.foldl push []

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `decode` [PROVEN] decode: entries_decode, gok_decode (StrLeafPacker)
/-- `decode`. -/
def decode (blob : List Nat) : List Group := regroup (entries blob)

theorem flat_push (gs : List Group) (t : Tup) : flat (push gs t) = flat gs ++ [t] := by
  unfold push
  cases hr : gs.reverse with
  | nil => 
    have : gs = [] := by simpa using congrArg List.reverse hr
    subst this; simp [flat]
  | cons g r =>
    have hgs : gs = r.reverse ++ [g] := by
      have := congrArg List.reverse hr; simpa using this
    by_cases hk : g.key = t.1
    · simp only [hk, ↓reduceIte]
      rw [hgs]; obtain ⟨a, b⟩ := t
      simp only at hk; subst hk
      simp [flat, List.flatMap_append]
    · simp only [hk, ↓reduceIte]
      simp [flat_append, flat]

theorem flat_foldl_push (ts : List Tup) : ∀ gs : List Group, flat (ts.foldl push gs) = flat gs ++ ts := by
  induction ts with
  | nil => intro gs; simp
  | cons t ts ih => intro gs; simp [List.foldl_cons, ih, flat_push]

theorem flat_regroup (ts : List Tup) : flat (regroup ts) = ts := by
  rw [regroup, flat_foldl_push]; simp [flat]

theorem gok_push {gs : List Group} (h : GOK gs) (t : Tup) (hs : SS (flat gs ++ [t])) : GOK (push gs t) := by
  unfold push
  cases hr : gs.reverse with
  | nil => intro g hg; simp at hg; subst hg; simp
  | cons g r =>
    have hgs : gs = r.reverse ++ [g] := by
      have := congrArg List.reverse hr; simpa using this
    by_cases hk : g.key = t.1
    · simp only [hk, ↓reduceIte]
      intro x hx
      simp only [List.mem_append, List.mem_reverse, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact h x (by rw [hgs]; simp [hx])
      · have hg := h g (by rw [hgs]; simp)
        refine ⟨by simp, ?_⟩
        rw [List.pairwise_append]
        refine ⟨hg.2, by simp, fun a ha b hb => ?_⟩
        simp only [List.mem_singleton] at hb; subst hb
        have hm : (g.key, a) ∈ flat gs := by
          rw [hgs, flat_append]
          apply List.mem_append_right
          simp only [flat, List.flatMap_cons, List.flatMap_nil, List.append_nil]
          exact List.mem_map.2 ⟨a, ha, rfl⟩
        have := (List.pairwise_append.1 hs).2.2 _ hm t (by simp)
        rcases this with h1 | ⟨h1, h2⟩
        · rw [hk] at h1; simp [lexLt_irrefl] at h1
        · exact Nat.le_of_lt h2
    · simp only [hk, ↓reduceIte]
      intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact h x hx
      · simp

theorem entries_decode (b : List Nat) : flat (decode b) = entries b := flat_regroup _

theorem gok_foldl_push (ts : List Tup) : ∀ gs : List Group, GOK gs → SS (flat gs ++ ts) →
    GOK (ts.foldl push gs) := by
  induction ts with
  | nil => intro gs h _; simpa using h
  | cons t ts ih =>
    intro gs h hs
    rw [List.foldl_cons]
    have h1 : SS (flat gs ++ [t]) := by
      have : (flat gs ++ [t]).Sublist (flat gs ++ t :: ts) := by simp
      exact List.Pairwise.sublist this hs
    refine ih (push gs t) (gok_push h t h1) ?_
    rw [flat_push]; simpa using hs

/-- Reading a page and regrouping its tuples gives well-formed groups. -/
theorem gok_decode {b : List Nat} (h : SS (entries b)) : GOK (decode b) := by
  unfold decode regroup
  exact gok_foldl_push _ [] (by intro g hg; simp at hg) (by simpa [flat] using h)

/-! ## `concat_groups` -/

/-- Append one group: its tuples join the last group if its string is the same. -/
def pushG (a : List Group) (g : Group) : List Group :=
  match a.reverse with
  | l :: r => if l.key = g.key then r.reverse ++ [⟨l.key, l.docs ++ g.docs⟩] else a ++ [g]
  | [] => [g]

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `concat_groups` [PROVEN] concatGroups: flat_concatGroups (StrLeafPacker)
/-- `concat_groups`: `a` then `b`, joining a string that ends `a` and starts `b`. -/
def concatGroups (a b : List Group) : List Group := b.foldl pushG a

theorem flat_pushG (a : List Group) (g : Group) : flat (pushG a g) = flat a ++ flat [g] := by
  unfold pushG
  cases hr : a.reverse with
  | nil =>
    have : a = [] := by simpa using congrArg List.reverse hr
    subst this; simp [flat]
  | cons l r =>
    have hgs : a = r.reverse ++ [l] := by
      have := congrArg List.reverse hr; simpa using this
    by_cases hk : l.key = g.key
    · simp only [hk, ↓reduceIte]
      rw [hgs]; simp only [hk, flat, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
        List.append_nil, List.map_append, List.append_assoc]
    · simp only [hk, ↓reduceIte]
      simp [flat_append]

theorem flat_foldl_pushG (b : List Group) : ∀ a : List Group, flat (b.foldl pushG a) = flat a ++ flat b := by
  induction b with
  | nil => intro a; simp [flat]
  | cons g b ih => intro a; rw [List.foldl_cons, ih, flat_pushG]; simp [flat]

/-- **`concat_groups` keeps the tuples**: `a`'s, then `b`'s. -/
theorem flat_concatGroups (a b : List Group) : flat (concatGroups a b) = flat a ++ flat b :=
  flat_foldl_pushG b a

/-! ## `split_groups` -/

/-- `split_groups` from `seen` tuples already placed: groups wholly before `at_` go left, those wholly
    after go right, and the one `at_` falls inside is cut. -/
def splitAux (at_ : Nat) : Nat → List Group → List Group × List Group
  | _, [] => ([], [])
  | seen, g :: gs =>
    if at_ ≤ seen then
      match splitAux at_ seen gs with | (l, r) => (l, g :: r)
    else if seen + g.docs.length ≤ at_ then
      match splitAux at_ (seen + g.docs.length) gs with | (l, r) => (g :: l, r)
    else
      match splitAux at_ at_ gs with
      | (l, r) => (⟨g.key, g.docs.take (at_ - seen)⟩ :: l, ⟨g.key, g.docs.drop (at_ - seen)⟩ :: r)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `split_groups` [PROVEN] splitGroups: splitAux_spec (StrLeafPacker)
/-- `split_groups`: `groups` split after `at_` tuples. -/
def splitGroups (gs : List Group) (at_ : Nat) : List Group × List Group := splitAux at_ 0 gs

theorem flat_cons' (g : Group) (gs : List Group) :
    flat (g :: gs) = g.docs.map (fun d => (g.key, d)) ++ flat gs := by simp [flat]

/-- **`split_groups` splits the tuples**: the two halves are `gs`'s tuples cut after `at_` of them. -/
theorem splitAux_spec (at_ : Nat) : ∀ (gs : List Group) (seen : Nat), seen ≤ at_ →
    flat (splitAux at_ seen gs).1 ++ flat (splitAux at_ seen gs).2 = flat gs ∧
    (flat (splitAux at_ seen gs).1).length = min (at_ - seen) (tot gs) := by
  intro gs
  induction gs with
  | nil => intro seen _; simp [splitAux, flat, tot]
  | cons g gs ih =>
    intro seen hseen
    have htot : tot (g :: gs) = g.docs.length + tot gs := by simp [tot]
    unfold splitAux
    by_cases h1 : at_ ≤ seen
    · simp only [h1, ↓reduceIte]
      obtain ⟨a, b⟩ := ih seen hseen
      have h0 : at_ - seen = 0 := by omega
      have hfl : flat (splitAux at_ seen gs).1 = [] := List.eq_nil_of_length_eq_zero (by rw [b, h0]; simp)
      refine ⟨?_, by rw [h0]; simp [hfl]⟩
      have e1 := flat_cons' g (splitAux at_ seen gs).2
      rw [e1, flat_cons' g gs, ← a, hfl]; simp
    · by_cases h2 : seen + g.docs.length ≤ at_
      · simp only [h1, h2, ↓reduceIte]
        obtain ⟨a, b⟩ := ih (seen + g.docs.length) h2
        refine ⟨?_, ?_⟩
        · rw [flat_cons', flat_cons', ← a]; simp [List.append_assoc]
        · rw [flat_cons', List.length_append, List.length_map, b, htot]; omega
      · simp only [h1, h2, ↓reduceIte]
        obtain ⟨a, b⟩ := ih at_ (Nat.le_refl _)
        have hfl : flat (splitAux at_ at_ gs).1 = [] :=
          List.eq_nil_of_length_eq_zero (by rw [b]; simp)
        refine ⟨?_, ?_⟩
        · have e1 := flat_cons' ⟨g.key, g.docs.take (at_ - seen)⟩ (splitAux at_ at_ gs).1
          have e2 := flat_cons' ⟨g.key, g.docs.drop (at_ - seen)⟩ (splitAux at_ at_ gs).2
          have key : (g.docs.take (at_ - seen)).map (fun d => (g.key, d)) ++
              (g.docs.drop (at_ - seen)).map (fun d => (g.key, d)) = g.docs.map (fun d => (g.key, d)) := by
            rw [← List.map_append, List.take_append_drop]
          rw [e1, e2, flat_cons' g gs, hfl, ← a, hfl]
          simp only [List.append_nil, List.nil_append]
          rw [← List.append_assoc, key]
        · rw [flat_cons', List.length_append, List.length_map, hfl, htot]
          simp only [List.length_take, List.length_nil]
          omega

/-! ## `balanced_split` -/

/-- `LEAF_MAX`, `LEAF_BYTES`, `LEAF_MIN`, `LEAF_MIN_BYTES` (`str_leaf.rs`, `page.rs`). -/
def LEAF_MAX : Nat := 256
def LEAF_BYTES : Nat := 4096
def LEAF_MIN : Nat := LEAF_MAX / 4
def LEAF_MIN_BYTES : Nat := LEAF_BYTES / 4

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `StrLeaf::fits` [PROVEN] fits: fits_valid (StrLeafPacker, StrLeafPage)
/-- `StrLeaf::fits`: within both limits. -/
def fits (blob : List Nat) : Bool := decide (count blob ≤ LEAF_MAX ∧ blob.length ≤ LEAF_BYTES)

/-- `balanced_split`'s `alone`: the size of a page holding just this group's first tuple. -/
def alone (g : Group) : Nat :=
  let page : PW := {}
  page.cost g.key (g.docs.headD 0) + page.size

/-- One candidate cut of `balanced_split`: `at_` strictly inside, both halves encoded and fitting. -/
def trySplit (gs : List Group) (total at_ : Nat) : Option (List Group × List Group) :=
  if 0 < at_ ∧ at_ < total then
    match splitGroups gs at_ with
    | (l, r) => if fits (encode l) && fits (encode r) then some (l, r) else none
  else none

/-- The search of `balanced_split`: distances `0, 1, …` from the middle, `half - d` before `half + d`. -/
def searchSplit (gs : List Group) (total half : Nat) : Nat → Nat → Option (List Group × List Group)
  | 0, _ => none
  | rem + 1, d =>
    match (if d ≤ half then trySplit gs total (half - d) else none) with
    | some x => some x
    | none =>
      match trySplit gs total (half + d) with
      | some x => some x
      | none => searchSplit gs total half rem (d + 1)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `balanced_split` [PROVEN] balancedSplit: balancedSplit_spec (StrLeafPacker)
/-- `balanced_split`: two non-empty pages that both fit, as near the middle as possible; `none` if
    none does (or a string alone overruns the budget). -/
def balancedSplit (gs : List Group) : Option (List Group × List Group) :=
  if gs.any (fun g => decide (LEAF_BYTES < alone g)) then none
  else searchSplit gs (tot gs) (tot gs / 2) (tot gs) 0

theorem trySplit_spec {gs : List Group} {total at_ : Nat} {l r : List Group}
    (h : trySplit gs total at_ = some (l, r)) (ht : total = tot gs) :
    flat l ++ flat r = flat gs ∧ flat l ≠ [] ∧ flat r ≠ [] ∧ fits (encode l) = true ∧ fits (encode r) = true := by
  unfold trySplit at h
  by_cases hc : 0 < at_ ∧ at_ < total
  · simp only [hc, and_self, ↓reduceIte] at h
    have hs := splitAux_spec at_ gs 0 (Nat.zero_le _)
    generalize hq : splitGroups gs at_ = q at h
    have hq' : splitAux at_ 0 gs = q := hq
    rw [hq'] at hs
    obtain ⟨l', r'⟩ := q
    simp only at hs h
    by_cases hf : (fits (encode l') && fits (encode r')) = true
    · simp only [hf, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [Bool.and_eq_true] at hf
      refine ⟨hs.1, ?_, ?_, hf.1, hf.2⟩
      · intro e; have := hs.2; rw [e] at this; simp at this; omega
      · intro e
        have h1 := congrArg List.length hs.1
        rw [e, List.append_nil, flat_length gs] at h1
        have h2 := hs.2
        omega
    · simp [hf] at h
  · simp [hc] at h

theorem searchSplit_spec {gs : List Group} {total half : Nat} (ht : total = tot gs) :
    ∀ (rem d : Nat) (l r : List Group), searchSplit gs total half rem d = some (l, r) →
    flat l ++ flat r = flat gs ∧ flat l ≠ [] ∧ flat r ≠ [] ∧ fits (encode l) = true ∧ fits (encode r) = true := by
  intro rem
  induction rem with
  | zero => intro d l r h; simp [searchSplit] at h
  | succ rem ih =>
    intro d l r h
    unfold searchSplit at h
    cases h1 : (if d ≤ half then trySplit gs total (half - d) else none) with
    | some x =>
      rw [h1] at h
      simp only [Option.some.injEq] at h
      subst h
      by_cases hd : d ≤ half
      · simp only [hd, ↓reduceIte] at h1; exact trySplit_spec h1 ht
      · simp [hd] at h1
    | none =>
      rw [h1] at h
      cases h2 : trySplit gs total (half + d) with
      | some x =>
        rw [h2] at h
        simp only [Option.some.injEq] at h
        subst h
        exact trySplit_spec h2 ht
      | none =>
        rw [h2] at h
        exact ih _ l r h

/-- **`balanced_split`**: a split is two non-empty pages, both within the page limits, whose tuples
    are together exactly the group list's, in order. -/
theorem balancedSplit_spec {gs : List Group} {l r : List Group} (h : balancedSplit gs = some (l, r)) :
    flat l ++ flat r = flat gs ∧ flat l ≠ [] ∧ flat r ≠ [] ∧ fits (encode l) = true ∧ fits (encode r) = true := by
  unfold balancedSplit at h
  by_cases hc : gs.any (fun g => decide (LEAF_BYTES < alone g)) = true
  · simp [hc] at h
  · simp only [hc, Bool.false_eq_true, ↓reduceIte] at h
    exact searchSplit_spec rfl _ _ l r h

/-! ## The `Packer` -/

/-- A page `b` of the non-empty tuples `ts`, within `LEAF_MAX`. -/
def GoodPg (b : List Nat) (ts : List Tup) : Prop := Pg b ts ∧ ts ≠ [] ∧ ts.length ≤ LEAF_MAX

theorem act_tuples {w : PW} {gs : List Group} (h : PW.Act w gs) : w.tuples = tot gs := by
  rcases h with h | ⟨gs0, g, rfl, h⟩
  · exact h.2.2.2.2.2.1
  · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
    rw [h8]; simp [tot_append, tot]

/-- `Packer`: finished pages, and the page being written. -/
structure PK where
  pages : List (List Nat) := []
  page : PW := {}

namespace PK

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Sink::tuple` [PROVEN] SinkLaws.tuple: pwSink_laws, pkSink_laws (StrLeafMerge, StrLeafPacker)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<PageWriter as Sink>::tuple` [PROVEN] PW.tuple: tuple_opn, tuple_act (StrLeafWriter)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<Packer as Sink>::tuple` [PROVEN] PK.tuple: pk_tuple (StrLeafPacker)
/-- `Sink::tuple` for `Packer`: close the page at `LEAF_MAX` tuples or when the tuple would overrun
    `LEAF_BYTES`, then write the tuple. -/
def tuple (pk : PK) (k : Bytes) (d : Nat) : PK :=
  if 0 < pk.page.tuples ∧ (pk.page.tuples = LEAF_MAX ∨ LEAF_BYTES < pk.page.size + pk.page.cost k d) then
    { pages := pk.pages ++ [pk.page.finish], page := PW.tuple {} k d }
  else { pk with page := pk.page.tuple k d }

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Packer::fits_whole` [PROVEN] PK.fitsWhole: pkSink_laws.group / open_ (StrLeafPacker)
/-- `Packer::fits_whole`. -/
def fitsWhole (pk : PK) (k : Bytes) (docs : Nat) (deltas : List Nat) : Bool :=
  decide (pk.page.tuples + docs ≤ LEAF_MAX ∧
    pk.page.size + (pk.page.headCost k + varintLen docs + deltas.length) ≤ LEAF_BYTES)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Packer::tuples_of` [PROVEN] PK.tuplesLoop: tuplesLoop_spec (StrLeafPacker)
/-- The loop of `tuples_of` / `extend_or_split`: the group's stored docs, one tuple at a time. -/
def tuplesLoop (k : Bytes) : Nat → List Nat → Nat → PK → PK
  | 0, _, _, pk => pk
  | n + 1, ds, doc, pk => match rdV ds with | (d, r) => tuplesLoop k n r (doc + d) (pk.tuple k (doc + d))

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Sink::group` [PROVEN] SinkLaws.group: pwSink_laws, pkSink_laws (StrLeafMerge, StrLeafPacker)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<PageWriter as Sink>::group` [PROVEN] PW.group: group_act (StrLeafWriter)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<Packer as Sink>::group` [PROVEN] PK.group: pkSink_laws.group (StrLeafPacker)
/-- `Sink::group` for `Packer`. -/
def group (pk : PK) (k : Bytes) (docs : Nat) (deltas : List Nat) : PK :=
  if pk.fitsWhole k docs deltas then { pk with page := pk.page.group k docs deltas }
  else tuplesLoop k docs deltas 0 pk

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Sink::open` [PROVEN] SinkLaws.open_: pwSink_laws, pkSink_laws (StrLeafMerge, StrLeafPacker)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<PageWriter as Sink>::open` [PROVEN] PW.open_: open_opened, open_act (StrLeafWriter)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<Packer as Sink>::open` [PROVEN] PK.open_: pkSink_laws.open_ (StrLeafPacker)
/-- `Sink::open` for `Packer`. -/
def open_ (pk : PK) (k : Bytes) (docs : Nat) (deltas : List Nat) (last : Nat) : PK :=
  if pk.fitsWhole k docs deltas then { pk with page := pk.page.open_ k docs deltas last }
  else tuplesLoop k docs deltas 0 pk

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Sink::extend` [PROVEN] SinkLaws.extend: pwSink_laws, pkSink_laws (StrLeafMerge, StrLeafPacker)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<PageWriter as Sink>::extend` [PROVEN] PW.extend: extend_act (StrLeafWriter)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<Packer as Sink>::extend` [PROVEN] PK.extend: pkSink_laws.extend (StrLeafPacker)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Packer::extend_or_split` [PROVEN] PK.extend: pkSink_laws.extend, tuplesLoop_spec (StrLeafPacker)
/-- `Sink::extend` for `Packer` (`extend_or_split`). -/
def extend (pk : PK) (k : Bytes) (docs : Nat) (deltas : List Nat) (last : Nat) : PK :=
  let open_ := pk.page.openDocs
  let cost := deltas.length + varintLen (open_ + docs) - varintLen open_
  if pk.page.continues k = true ∧ pk.page.tuples + docs ≤ LEAF_MAX ∧ pk.page.size + cost ≤ LEAF_BYTES then
    { pk with page := pk.page.extend k docs deltas last }
  else tuplesLoop k docs deltas pk.page.lastDoc pk

end PK

/-- The `Packer` sink. -/
def pkSink : Sink PK := ⟨PK.tuple, PK.group, PK.open_, PK.extend⟩

/-- The packer holds exactly `em`: its finished pages, then the open page. -/
def pkRel (pk : PK) (em : List Tup) : Prop :=
  ∃ cur, pwRel pk.page cur ∧ pk.page.tuples ≤ LEAF_MAX ∧ (∀ b ∈ pk.pages, ∃ ts, GoodPg b ts) ∧
    em = pk.pages.flatMap entries ++ cur

/-- ... and the group of `k` is open in the page, its last doc `d`. -/
def pkOpn (pk : PK) (em : List Tup) (k : Bytes) (d : Nat) : Prop :=
  ∃ cur, pwOpn pk.page cur k d ∧ pk.page.tuples ≤ LEAF_MAX ∧ (∀ b ∈ pk.pages, ∃ ts, GoodPg b ts) ∧
    em = pk.pages.flatMap entries ++ cur

theorem pw_cont_le' {w : PW} {gs : List Group} (h : PW.Act w gs) (k : Bytes) (d : Nat)
    (hlt : ∀ t ∈ flat gs, LeK t k d) : w.continues k = true → w.lastDoc ≤ d := by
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
    have := hlt _ hm
    rw [h3]
    have hk : g.key = k := by rw [← h4]; exact hc.2.symm
    rcases this with h | ⟨_, h'⟩
    · rw [hk] at h; simp [lexLt_irrefl] at h
    · exact h'

theorem pk_tuple {pk : PK} {em : List Tup} (h : pkRel pk em) (k : Bytes) (d : Nat)
    (hl : ∀ t ∈ em, LeK t k d) : pkOpn (pk.tuple k d) (em ++ [(k, d)]) k d := by
  obtain ⟨cur, ⟨gs, ha, hg, hf⟩, hb, hp, hem⟩ := h
  subst hf
  have hcur : ∀ t ∈ flat gs, LeK t k d := fun t ht => hl t (by rw [hem]; exact List.mem_append_right _ ht)
  unfold PK.tuple
  by_cases hc : 0 < pk.page.tuples ∧ (pk.page.tuples = LEAF_MAX ∨ LEAF_BYTES < pk.page.size + pk.page.cost k d)
  · simp only [hc, and_self, ↓reduceIte]
    have ht := act_tuples ha
    have hgl := groups_le_tot hg
    have hpg := pg_finish ha hg (by unfold LEAF_MAX at hb; omega) (by unfold LEAF_MAX at hb; omega)
    obtain ⟨gs0, g, ho, hg', hf', hk, hl'⟩ := PW.tuple_opn PW.act_init (by intro g hg; simp at hg) k d
      (by intro hc'; simp [PW.continues] at hc')
    refine ⟨[(k, d)], ⟨gs0, g, ho, hg', by simpa [flat] using hf', hk, hl'⟩, ?_, ?_, ?_⟩
    · simp [PW.tuple, PW.openGroup, PW.closeGroup, LEAF_MAX, PW.continues]
    · intro b hb'
      rcases List.mem_append.1 hb' with h | h
      · exact hp b h
      · simp only [List.mem_singleton] at h; subst h
        refine ⟨flat gs, hpg, ?_, ?_⟩
        · intro e
          have : tot gs = 0 := by rw [← flat_length, e]; rfl
          omega
        · rw [flat_length]; unfold LEAF_MAX at hb ⊢; omega
    · simp [hem, pg_entries hpg]
  · simp only [hc, ↓reduceIte]
    obtain ⟨gs0, g, ho, hg', hf', hk, hl'⟩ := PW.tuple_opn ha hg k d (pw_cont_le' ha k d hcur)
    refine ⟨flat gs ++ [(k, d)], ⟨gs0, g, ho, hg', hf', hk, hl'⟩, ?_, hp, by simp [hem]⟩
    have hz : pk.page.tuples ≠ LEAF_MAX ∨ pk.page.tuples = 0 := by
      by_cases h0 : pk.page.tuples = 0
      · exact Or.inr h0
      · left; intro e; exact hc ⟨by omega, Or.inl e⟩
    have : (pk.page.tuple k d).tuples = pk.page.tuples + 1 := by
      simp only [PW.tuple]; split <;> simp [PW.openGroup, PW.closeGroup] <;> split <;> simp
    rw [this]; unfold LEAF_MAX at hb hz ⊢; omega

theorem rdV_deltaBytes (base d : Nat) (ds : List Nat) :
    rdV (deltaBytes base (d :: ds)) = (d - base, deltaBytes d ds) := by
  simp [deltaBytes, rdV_put]

/-- **Splitting a stored group into tuples** (`tuples_of`, and `extend_or_split`'s fallback): reading
    the stored deltas back and feeding each doc to `Packer::tuple` writes the docs, and leaves the group
    open at the last. -/
theorem tuplesLoop_spec (k : Bytes) : ∀ (ds : List Nat) (base : Nat) (pk : PK) (em : List Tup),
    ds ≠ [] → Inc base ds → pkRel pk em → (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    pkOpn (PK.tuplesLoop k ds.length (deltaBytes base ds) base pk) (em ++ gt k ds) k (lastD ds) := by
  intro ds
  induction ds with
  | nil => intro _ _ _ h; exact absurd rfl h
  | cons d ds ih =>
    intro base pk em _ hi hr hfr
    have hbd : base ≤ d := hi.1 d (by simp)
    have h1 : pkOpn (pk.tuple k d) (em ++ [(k, d)]) k d :=
      pk_tuple hr k d (fun t ht => hfr t ht d (by simp))
    simp only [List.length_cons, PK.tuplesLoop, rdV_deltaBytes]
    have hdd : base + (d - base) = d := by omega
    rw [hdd]
    by_cases hne : ds = []
    · subst hne
      simpa [PK.tuplesLoop, gt, lastD] using h1
    · have hinc : Inc d ds := ⟨fun x hx => (List.pairwise_cons.1 hi.2).1 x hx, (List.pairwise_cons.1 hi.2).2⟩
      have hr' : pkRel (pk.tuple k d) (em ++ [(k, d)]) := by
        obtain ⟨cur, ho, hb, hp, he⟩ := h1
        refine ⟨cur, ?_, hb, hp, he⟩
        obtain ⟨gs0, g, ho', hg, hf, _, _⟩ := ho
        exact ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho'⟩, hg, hf⟩
      have := ih d (pk.tuple k d) (em ++ [(k, d)]) hne hinc hr' (by
        intro t ht d' hd'
        rcases List.mem_append.1 ht with h | h
        · exact hfr t h d' (List.mem_cons_of_mem _ hd')
        · have : t = (k, d) := by simpa using h
          subst this
          exact Or.inr ⟨rfl, (List.pairwise_cons.1 hi.2).1 d' hd'⟩)
      have hl : lastD (d :: ds) = lastD ds := by
        have := PW.lastD_append [d] ds hne
        simpa using this
      rw [hl]
      simpa [gt, List.append_assoc] using this

theorem pk_rel_of_opn {pk : PK} {em : List Tup} {k : Bytes} {d : Nat} (h : pkOpn pk em k d) : pkRel pk em := by
  obtain ⟨cur, ⟨gs0, g, ho, hg, hf, _, _⟩, hb, hp, he⟩ := h
  exact ⟨cur, ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho⟩, hg, hf⟩, hb, hp, he⟩

theorem tuples_group_le (w : PW) (k : Bytes) (docs : Nat) (deltas : List Nat) :
    (w.group k docs deltas).tuples = w.tuples + docs := by
  simp [PW.group, PW.openGroup, PW.closeGroup]; split <;> simp

theorem tuples_open_le (w : PW) (k : Bytes) (docs : Nat) (deltas : List Nat) (last : Nat) :
    (w.open_ k docs deltas last).tuples = w.tuples + docs := by
  simp [PW.open_, PW.openGroup, PW.closeGroup]; split <;> simp

theorem pkSink_laws : SinkLaws pkSink pkRel pkOpn where
  opn_rel := fun _ _ _ _ h => pk_rel_of_opn h
  tuple := by
    intro pk em k d h hlt
    exact pk_tuple h k d (fun t ht => LeK_of_lt (hlt t ht))
  group := by
    intro pk em k ds n deltas h hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkRel (pk.group k n deltas) _
    unfold PK.group
    by_cases hf : pk.fitsWhole k n deltas = true
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, hw, hb, hp, he⟩ := h
      simp only [PK.fitsWhole, decide_eq_true_eq] at hf
      obtain ⟨gs, ha, hg, hfl⟩ := hw
      obtain ⟨h1, h2, h3⟩ := PW.group_act ha hg k ds n deltas ⟨hs0, hs1, hs2, hs3⟩
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨_, h1, h3, by rw [h2, hfl]⟩, ?_, hp, by simp [he]⟩
      simp only
      rw [tuples_group_le]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have := tuplesLoop_spec k ds 0 pk em hs0 (by simpa using hs1) h hfr
      rw [← hs2, ← hs3] at this
      exact pk_rel_of_opn (by simpa [gt] using this)
  open_ := by
    intro pk em k ds n deltas h hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkOpn (pk.open_ k n deltas (lastD ds)) _ k (lastD ds)
    unfold PK.open_
    by_cases hf : pk.fitsWhole k n deltas = true
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, hw, hb, hp, he⟩ := h
      simp only [PK.fitsWhole, decide_eq_true_eq] at hf
      obtain ⟨gs, ha, hg, hfl⟩ := hw
      have ho := PW.open_opened ha k ds n deltas ⟨hs0, hs1, hs2, hs3⟩
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨gs, ⟨k, ds⟩, ho, ?_, ?_, rfl, rfl⟩, ?_, hp, by simp [he]⟩
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hg x hx
        · exact ⟨hs0, hs1.2⟩
      · rw [flat_append, hfl]; simp [flat]
      · simp only
        rw [tuples_open_le]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have := tuplesLoop_spec k ds 0 pk em hs0 (by simpa using hs1) h hfr
      rw [← hs2, ← hs3] at this
      simpa [gt] using this
  extend := by
    intro pk em k b ds n deltas h hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkOpn (pk.extend k n deltas (lastD ds)) _ k (lastD ds)
    unfold PK.extend
    by_cases hf : pk.page.continues k = true ∧ pk.page.tuples + n ≤ LEAF_MAX ∧
        pk.page.size + (deltas.length + varintLen (pk.page.openDocs + n) - varintLen pk.page.openDocs) ≤ LEAF_BYTES
    · simp only [hf, and_self, ↓reduceIte]
      obtain ⟨cur, ⟨gs0, g, ho, hg, hfl, hk, hl⟩, hb, hp, he⟩ := h
      have := PW.extend_act ho hg ds n deltas (by rw [hl]; exact ⟨hs0, hs1, hs2, hs3⟩)
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨gs0, ⟨g.key, g.docs ++ ds⟩, this.1, this.2, ?_, ?_, ?_⟩, ?_, hp,
        by simp [he]⟩
      · rw [← hfl, flat_append, flat_append]; simp [flat, hk, List.append_assoc]
      · exact hk
      · exact PW.lastD_append _ _ hs0
      · simp only [PW.extend]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, ⟨gs0, g, ho, hg, hfl, hk, hl⟩, hb, hp, he⟩ := h
      have hlast : pk.page.lastDoc = b := by rw [ho.2.2.2.1, hl]
      have hr : pkRel pk em := pk_rel_of_opn ⟨cur, ⟨gs0, g, ho, hg, hfl, hk, hl⟩, hb, hp, he⟩
      have := tuplesLoop_spec k ds b pk em hs0 hs1 hr hfr
      rw [← hs2, ← hs3, ← hlast] at this
      simpa [gt] using this

/-- `StrLeaf::is_underfull`. -/
def isUnderfull (blob : List Nat) : Bool := decide (count blob < LEAF_MIN ∧ blob.length < LEAF_MIN_BYTES)

/-- The tail of `Packer::finish`: a last page under the merge threshold shares its tuples with the one
    before it, if both halves stay within the page budget. -/
def rebalance (ps : List (List Nat)) : List (List Nat) :=
  match ps.reverse with
  | b :: a :: rest =>
    if isUnderfull b then
      match balancedSplit (concatGroups (decode a) (decode b)) with
      | some (l, r) => rest.reverse ++ [encode l, encode r]
      | none => ps
    else ps
  | _ => ps

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageWriter::finish` [PROVEN] PW.finish: finish_act (= encodePage), size_eq_finish (StrLeafWriter)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `Packer::finish` [PROVEN] PK.finish: pk_finish_spec, rebalance_spec (StrLeafPacker)
/-- `Packer::finish`. -/
def PK.finish (pk : PK) : List (List Nat) :=
  rebalance (if 0 < pk.page.tuples then pk.pages ++ [pk.page.finish] else pk.pages)

theorem rebalance_spec (ps : List (List Nat)) (hg : ∀ b ∈ ps, ∃ ts, GoodPg b ts)
    (hss : SS (ps.flatMap entries)) :
    (rebalance ps).flatMap entries = ps.flatMap entries ∧ ∀ b ∈ rebalance ps, ∃ ts, GoodPg b ts := by
  unfold rebalance
  cases hr : ps.reverse with
  | nil => exact ⟨by first | trivial | rfl, hg⟩
  | cons b r =>
    cases r with
    | nil => exact ⟨by first | trivial | rfl, hg⟩
    | cons a rest =>
      simp only
      have hps : ps = rest.reverse ++ [a, b] := by
        have := congrArg List.reverse hr; simpa using this
      by_cases hu : isUnderfull b = true
      · simp only [hu, ↓reduceIte]
        cases hbs : balancedSplit (concatGroups (decode a) (decode b)) with
        | none => exact ⟨by first | trivial | rfl, hg⟩
        | some lr =>
          obtain ⟨l, r⟩ := lr
          simp only
          obtain ⟨ta, hta⟩ := hg a (by rw [hps]; simp)
          obtain ⟨tb, htb⟩ := hg b (by rw [hps]; simp)
          have ea := pg_entries hta.1
          have eb := pg_entries htb.1
          obtain ⟨hs1, hne1, hne2, hf1, hf2⟩ := balancedSplit_spec hbs
          rw [flat_concatGroups, entries_decode, entries_decode, ea, eb] at hs1
          have hsub : SS (ta ++ tb) := by
            have : (ta ++ tb).Sublist (ps.flatMap entries) := by
              rw [hps]
              simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, ea, eb]
              exact List.sublist_append_right _ _
            exact List.Pairwise.sublist this hss
          have hlen : (ta ++ tb).length ≤ 2 * LEAF_MAX := by
            have := hta.2.2; have := htb.2.2; simp only [List.length_append]; omega
          have hl : SS (flat l) := List.Pairwise.sublist (by rw [← hs1]; exact List.sublist_append_left _ _) hsub
          have hr' : SS (flat r) := List.Pairwise.sublist (by rw [← hs1]; exact List.sublist_append_right _ _) hsub
          have hll : (flat l).length ≤ (ta ++ tb).length := by rw [← hs1]; simp
          have hrl : (flat r).length ≤ (ta ++ tb).length := by rw [← hs1]; simp
          have pl := pg_encode (gs := l) hl (by rw [← flat_length]; unfold LEAF_MAX at hlen; omega)
          have pr := pg_encode (gs := r) hr' (by rw [← flat_length]; unfold LEAF_MAX at hlen; omega)
          have cl := pg_count pl
          have cr := pg_count pr
          simp only [fits, decide_eq_true_eq] at hf1 hf2
          refine ⟨?_, ?_⟩
          · rw [hps]
            simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, ea, eb,
              pg_entries pl, pg_entries pr]
            simp only [List.append_assoc, hs1]
          · intro x hx
            simp only [List.mem_append, List.mem_reverse, List.mem_cons, List.not_mem_nil, or_false] at hx
            rcases hx with hx | rfl | rfl
            · exact hg x (by rw [hps]; simp [hx])
            · exact ⟨_, pl, hne1, by rw [← cl]; exact hf1.1⟩
            · exact ⟨_, pr, hne2, by rw [← cr]; exact hf2.1⟩
      · simp only [hu, Bool.false_eq_true, ↓reduceIte]
        exact ⟨by first | trivial | rfl, hg⟩

theorem pk_finish_spec {pk : PK} {em : List Tup} (h : pkRel pk em) (hss : SS em) :
    pk.finish.flatMap entries = em ∧ ∀ b ∈ pk.finish, ∃ ts, GoodPg b ts := by
  obtain ⟨cur, ⟨gs, ha, hg, hf⟩, hb, hp, he⟩ := h
  unfold PK.finish
  have key : ∀ ps, (∀ b ∈ ps, ∃ ts, GoodPg b ts) → ps.flatMap entries = em → 
      (rebalance ps).flatMap entries = em ∧ ∀ b ∈ rebalance ps, ∃ ts, GoodPg b ts := by
    intro ps h1 h2
    have := rebalance_spec ps h1 (by rw [h2]; exact hss)
    exact ⟨by rw [this.1, h2], this.2⟩
  by_cases ht : 0 < pk.page.tuples
  · simp only [ht, ↓reduceIte]
    have htot := act_tuples ha
    have hgl := groups_le_tot hg
    have hpg := pg_finish ha hg (by unfold LEAF_MAX at hb; omega) (by unfold LEAF_MAX at hb; omega)
    apply key
    · intro b hb'
      rcases List.mem_append.1 hb' with h | h
      · exact hp b h
      · simp only [List.mem_singleton] at h; subst h
        refine ⟨flat gs, hpg, ?_, ?_⟩
        · intro e
          have : tot gs = 0 := by rw [← flat_length, e]; rfl
          omega
        · rw [flat_length]; unfold LEAF_MAX at hb ⊢; omega
    · simp [he, pg_entries hpg, hf]
  · simp only [ht, ↓reduceIte]
    have h0 : pk.page.tuples = 0 := by omega
    have hz : flat gs = [] := List.eq_nil_of_length_eq_zero (by rw [flat_length, ← act_tuples ha, h0])
    exact key pk.pages hp (by rw [he, ← hf, hz]; simp)

end StrLeaf
