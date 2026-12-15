import FalkorCowBTree.StrLeafPacker

/-!
# `StrLeafPage`: `StrLeaf` as a `Page` (`str_leaf.rs`, `page.rs`)

The page operations the string tree asks of its leaves (`<StrLeaf as Page>`), on a page's blob, and what
each does to the tuples it holds. A page is described by its logical content: `Valid b ts` says the blob
`b` is the canonical encoding of the well-formed group list denoting the strictly sorted tuples `ts`;
`pg_entries` reads it back.

* `added_spec` / `removed_spec`: `StrLeaf::added` / `removed` are the merge of the batch (`merge_spec`),
  `none` exactly when the batch changes nothing.
* `insert_spec`, `remove_spec`, `mergeBatch_spec`, `removeBatch_spec`: the trait methods through those.
* `build_spec`: `Page::build` writes sorted distinct tuples back as pages that read as those tuples.
* `combine_spec`: two siblings become one page or two balanced pages, same tuples, separator = first
  tuple of the second.
* `empty`, `count`, `min`, `is_underfull`, `heap_bytes`, `key_heap_bytes`, `header`, `fits`, `as_key`:
  `empty_valid`, `count_valid`, `min_valid`, ...
* `PCombined.map` (`page.rs`).
-/

namespace StrLeaf

/-- The blob `b` is the canonical page of the strictly sorted tuples `ts`. -/
def Valid (b : List Nat) (ts : List Tup) : Prop :=
  ∃ gs, GWF gs ∧ tot gs < 65536 ∧ gs.length < 65536 ∧ b = encodePage gs ∧ flat gs = ts

theorem Valid.pg {b : List Nat} {ts : List Tup} (h : Valid b ts) : Pg b ts := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := h
  exact ⟨gs, hw.gok, hn, ht, rfl, rfl⟩

theorem ss_flat_gwf : ∀ {gs : List Group}, GWF gs → SS (flat gs) := by
  intro gs
  induction gs with
  | nil => intro _; exact List.Pairwise.nil
  | cons g gs ih =>
    intro h
    obtain ⟨hk, hd⟩ := h
    have hk' := List.pairwise_cons.1 hk
    have hg := hd g (by simp)
    have ih' := ih ⟨hk'.2, fun g' hg' => hd g' (List.mem_cons_of_mem _ hg')⟩
    show (flat (g :: gs)).Pairwise TupLt
    rw [flat_cons', List.pairwise_append]
    refine ⟨?_, ih', ?_⟩
    · rw [List.pairwise_map]
      exact List.Pairwise.imp (fun h => Or.inr ⟨rfl, h⟩) hg.2
    · intro a ha b hb
      simp only [List.mem_map] at ha
      obtain ⟨d, _, rfl⟩ := ha
      simp only [flat, List.mem_flatMap, List.mem_map] at hb
      obtain ⟨g', hg', d', _, rfl⟩ := hb
      exact Or.inl (hk'.1 g' hg')

theorem Valid.ss {b : List Nat} {ts : List Tup} (h : Valid b ts) : SS ts := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := h
  exact ss_flat_gwf hw

theorem Valid.entries {b : List Nat} {ts : List Tup} (h : Valid b ts) : entries b = ts := pg_entries h.pg

/-! ## `empty`, `count`, `min`, `is_underfull`, sizes -/

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::empty` [PROVEN] Page::empty (trait): StrLeaf instance empty_eq, empty_valid (StrLeafPage); the u64 impl is Page.lean
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<StrLeaf as Page>::empty` [PROVEN] empty: empty_eq, empty_valid (StrLeafPage)
/-- `StrLeaf::empty`: `PageWriter::default().finish()`. -/
def empty : List Nat := (({} : PW)).finish

theorem empty_eq : empty = [] := by simp [empty, PW.finish]

/-- **`empty` is the empty page**: it holds no tuples. -/
theorem empty_valid : Valid empty [] :=
  ⟨[], ⟨List.Pairwise.nil, by simp⟩, by simp [tot], by simp, by simp [empty_eq, encodePage], rfl⟩

/-- **`StrLeaf::count`** reads the header and gets the number of tuples. -/
theorem count_valid {b : List Nat} {ts : List Tup} (h : Valid b ts) : count b = ts.length := pg_count h.pg

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<StrLeaf as Page>::min` [PROVEN] minT: min_valid (StrLeafPage)
/-- `Page::min`: the first tuple (the Rust panics on an empty page, modelled by the default). -/
def minT (blob : List Nat) : Tup :=
  match (PT.new blob).nextDoc with
  | (some d, p') => (p'.key, d)
  | (none, _) => ([], 0)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::min` [PROVEN] Page::min (trait): StrLeaf instance min_valid (StrLeafPage)
/-- **`min` is the first tuple** of a non-empty page. -/
theorem min_valid {b : List Nat} {t : Tup} {ts : List Tup} (h : Pg b (t :: ts)) : minT b = t := by
  have he := pg_entries h
  unfold entries at he
  unfold minT
  rw [drain] at he
  cases hn : (PT.new b).nextDoc with
  | mk o p' =>
    cases o with
    | none => simp [hn] at he
    | some d => simp only [hn, List.cons.injEq] at he ⊢; rw [he.1]

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::is_underfull` [PROVEN] Page::is_underfull (trait): StrLeaf instance isUnderfull_valid (StrLeafPage)
/-- **`is_underfull`**: under both merge thresholds. -/
theorem isUnderfull_valid {b : List Nat} {ts : List Tup} (h : Pg b ts) :
    isUnderfull b = decide (ts.length < LEAF_MIN ∧ b.length < LEAF_MIN_BYTES) := by
  simp [isUnderfull, pg_count h]

/-- **`fits`**: within both limits. -/
theorem fits_valid {b : List Nat} {ts : List Tup} (h : Pg b ts) :
    fits b = decide (ts.length ≤ LEAF_MAX ∧ b.length ≤ LEAF_BYTES) := by
  simp [fits, pg_count h]

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `StrLeaf::header` [PROVEN] header: header_valid (StrLeafPage)
/-- `StrLeaf::header`: `Header::read` of the blob. -/
def header (blob : List Nat) : Header := Header.read blob

theorem header_valid {b : List Nat} {ts : List Tup} (h : Pg b ts) : (header b).tuples = ts.length := pg_count h

/-- `StrLeaf::heap_bytes`: the blob. -/
def heapBytes (blob : List Nat) : Nat := blob.length

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<StrLeaf as Page>::key_heap_bytes` [PROVEN] keyHeapBytes: keyHeapBytes_eq (StrLeafPage)
/-- `StrLeaf::key_heap_bytes`: the `ArcStr` allocation, its two-word header and the bytes. -/
def keyHeapBytes (key : Bytes) : Nat := 2 * 8 + key.length

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::key_heap_bytes` [PROVEN] Page::key_heap_bytes (trait): StrLeaf instance keyHeapBytes_eq (StrLeafPage)
theorem keyHeapBytes_eq (key : Bytes) : keyHeapBytes key = 16 + key.length := rfl
theorem heapBytes_eq (b : List Nat) : heapBytes b = b.length := rfl

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `as_key` [PROVEN] asKey: asKey_id (StrLeafPage)
/-- `as_key`: the string of a page's bytes (the model's keys are the bytes, `ArcStr` being UTF-8). -/
def asKey (bytes : Bytes) : Bytes := bytes

theorem asKey_id (bytes : Bytes) : asKey bytes = bytes := rfl

/-! ## `added` and `removed` -/

theorem pk_empty : pkRel ({} : PK) [] :=
  ⟨[], ⟨[], PW.act_init, by intro g hg; simp at hg, rfl⟩, by simp [LEAF_MAX], by simp, by simp⟩

theorem pw_empty : pwRel ({} : PW) [] := ⟨[], PW.act_init, by intro g hg; simp at hg, rfl⟩

/-- `StrLeaf::added`: the page with `batch` added, as one page or several; `none` if all are there. -/
def added (blob : List Nat) (batch : List Tup) : Option (List (List Nat)) :=
  match merge pkSink true blob batch {} with
  | (ch, pk) => if ch then some pk.finish else none

/-- `StrLeaf::removed`: the page without `batch`; `none` if none of it is there. -/
def removed (blob : List Nat) (batch : List Tup) : Option (List Nat) :=
  match merge pwSink false blob batch {} with
  | (ch, w) => if ch then some w.finish else none

/-- **`added` is the merge of the batch into the page**: `none` exactly when the batch adds nothing;
    otherwise the pages read as the strictly sorted union, each non-empty and within `LEAF_MAX`. -/
theorem added_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    (added blob batch = none ↔ ¬ Changed true ts batch) ∧
    ∀ ps, added blob batch = some ps → ∃ R, IsMerge true ts batch R ∧ ps.flatMap entries = R ∧
      ∀ b ∈ ps, ∃ t, GoodPg b t := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  obtain ⟨R, hM, hrel, hch⟩ := merge_spec pkSink_laws.toK true gs hw ht hn batch hsb {} pk_empty
  unfold added
  rcases hm : merge pkSink true (encodePage gs) batch {} with ⟨ch, pk⟩
  rw [hm] at hrel hch
  simp only at hrel hch
  by_cases hc : ch = true
  · simp only [hc, ↓reduceIte]
    have hfin := pk_finish_spec hrel hM.1
    refine ⟨by simp [hch.1 hc], fun ps hps => ?_⟩
    simp only [Option.some.injEq] at hps
    subst hps
    exact ⟨R, hM, hfin.1, hfin.2⟩
  · have : ch = false := by simpa using hc
    simp only [this, Bool.false_eq_true, ↓reduceIte]
    refine ⟨by simp; intro h; exact hc (hch.2 h), by simp⟩

/-- **`removed` is the merge of the batch out of the page**: `none` exactly when the batch removes
    nothing; otherwise the page reads as the strictly sorted difference. -/
theorem removed_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    (removed blob batch = none ↔ ¬ Changed false ts batch) ∧
    ∀ p, removed blob batch = some p → ∃ R, IsMerge false ts batch R ∧ Pg p R := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  obtain ⟨R, hM, hrel, hch⟩ := merge_spec pwSink_laws.toK false gs hw ht hn batch hsb {} pw_empty
  unfold removed
  rcases hm : merge pwSink false (encodePage gs) batch {} with ⟨ch, w⟩
  rw [hm] at hrel hch
  simp only at hrel hch
  by_cases hc : ch = true
  · simp only [hc, ↓reduceIte]
    refine ⟨by simp [hch.1 hc], fun p hp => ?_⟩
    simp only [Option.some.injEq] at hp
    subst hp
    obtain ⟨gs', ha, hg', hf'⟩ := hrel
    have hnd : R.Nodup := List.Pairwise.imp (fun h => fun e => by subst e; exact TupLt_irrefl _ h) hM.1
    have hsub : R ⊆ flat gs := fun x hx => by
      have := (hM.2 x).1 hx
      simpa using this.1
    have hlen := hnd.length_le_of_subset hsub
    rw [flat_length] at hlen
    have hgl := groups_le_tot hg'
    have hft : flat gs' = R := hf'
    have htot : tot gs' = R.length := by rw [← flat_length, hft]
    exact ⟨R, hM, gs', hg', by omega, by omega, PW.finish_act ha hg' (by omega) (by omega), hft⟩
  · have : ch = false := by simpa using hc
    simp only [this, Bool.false_eq_true, ↓reduceIte]
    refine ⟨by simp; intro h; exact hc (hch.2 h), by simp⟩

/-! ## The `Page` methods built on them -/

/-- `PageInsert` (`page.rs`). -/
inductive PageInsert where
  | fit (p : List Nat)
  | split (left : List Nat) (rights : List (Tup × List Nat))

/-- `<StrLeaf as Page>::insert`. -/
def insertP (blob : List Nat) (k : Bytes) (d : Nat) : Option PageInsert :=
  match added blob [(k, d)] with
  | none => none
  | some [] => none
  | some (left :: rest) =>
    let rights := rest.map (fun p => (minT p, p))
    if rights = [] then some (.fit left) else some (.split left rights)

/-- `<StrLeaf as Page>::remove`: the page without the tuple, and whether it is under-full. -/
def removeP (blob : List Nat) (k : Bytes) (d : Nat) : Option (List Nat × Bool) :=
  match removed blob [(k, d)] with
  | none => none
  | some p => some (p, isUnderfull p)

/-- `<StrLeaf as Page>::merge_batch`. -/
def mergeBatch (blob : List Nat) (batch : List Tup) : List (List Nat) := (added blob batch).getD [blob]

/-- `<StrLeaf as Page>::remove_batch`. -/
def removeBatch (blob : List Nat) (batch : List Tup) : List Nat := (removed blob batch).getD blob

theorem sb_single (t : Tup) : SB [t] := by simp [SB]

theorem changed_single_add (ts : List Tup) (t : Tup) : Changed true ts [t] ↔ t ∉ ts := by
  simp [Changed]

theorem changed_single_rm (ts : List Tup) (t : Tup) : Changed false ts [t] ↔ t ∈ ts := by
  simp [Changed]

/-- **`insert`**: `none` if the tuple is already there; otherwise the pages (the left one, then the
    right ones each led by its separator = its first tuple) hold the page's tuples and the new one, in
    order, each non-empty and within `LEAF_MAX`. -/
theorem insert_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) (k : Bytes) (d : Nat) :
    (insertP blob k d = none ↔ (k, d) ∈ ts) ∧
    (∀ p, insertP blob k d = some (.fit p) → ∃ R, IsMerge true ts [(k, d)] R ∧ entries p = R ∧ ∃ t, GoodPg p t) ∧
    (∀ left rights, insertP blob k d = some (.split left rights) → ∃ R, IsMerge true ts [(k, d)] R ∧
      (left :: rights.map Prod.snd).flatMap entries = R ∧ (∀ b ∈ left :: rights.map Prod.snd, ∃ t, GoodPg b t) ∧
      ∀ r ∈ rights, r.1 = minT r.2) := by
  obtain ⟨hnone, hsome⟩ := added_spec hv (sb_single (k, d))
  rw [changed_single_add] at hnone
  have hA : added blob [(k, d)] = none ↔ (k, d) ∈ ts := by
    rw [hnone]; exact Classical.not_not
  unfold insertP
  cases ha : added blob [(k, d)] with
  | none =>
    refine ⟨⟨fun _ => hA.1 ha, fun _ => rfl⟩, by simp, by simp⟩
  | some ps =>
    have hnin : (k, d) ∉ ts := fun h => by have := hA.2 h; rw [ha] at this; simp at this
    obtain ⟨R, hM, he, hg⟩ := hsome ps ha
    have hkR : (k, d) ∈ R := (hM.2 _).2 (Or.inr (by simp))
    cases ps with
    | nil => rw [← he] at hkR; simp at hkR
    | cons l rest =>
      simp only
      refine ⟨⟨fun h => by split at h <;> simp at h, fun h => absurd h hnin⟩, ?_, ?_⟩
      · intro p hp
        by_cases hr : rest.map (fun p => (minT p, p)) = []
        · simp only [hr, ↓reduceIte, Option.some.injEq, PageInsert.fit.injEq] at hp
          subst hp
          have : rest = [] := by simpa using hr
          subst this
          exact ⟨R, hM, by simpa using he, hg _ (by simp)⟩
        · simp [hr] at hp
      · intro left rights hp
        by_cases hr : rest.map (fun p => (minT p, p)) = []
        · simp [hr] at hp
        · simp only [hr, ↓reduceIte, Option.some.injEq, PageInsert.split.injEq] at hp
          obtain ⟨rfl, rfl⟩ := hp
          refine ⟨R, hM, ?_, ?_, ?_⟩
          · simpa [Function.comp_def] using he
          · simpa [Function.comp_def] using hg
          · intro r hr'
            simp only [List.mem_map] at hr'
            obtain ⟨p, _, rfl⟩ := hr'
            rfl

/-- **`remove`**: `none` if the tuple is not there; otherwise the page without it, and whether that page
    is under-full. -/
theorem remove_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) (k : Bytes) (d : Nat) :
    (removeP blob k d = none ↔ (k, d) ∉ ts) ∧
    ∀ p u, removeP blob k d = some (p, u) → ∃ R, IsMerge false ts [(k, d)] R ∧ Pg p R ∧ u = isUnderfull p := by
  obtain ⟨hnone, hsome⟩ := removed_spec hv (sb_single (k, d))
  rw [changed_single_rm] at hnone
  unfold removeP
  cases hr : removed blob [(k, d)] with
  | none => exact ⟨by simpa using hnone.1 hr |> fun h => h, by simp⟩
  | some p =>
    refine ⟨⟨fun h => by simp at h, fun h => ?_⟩, fun p' u h => ?_⟩
    · exfalso
      have := hnone.2 h
      rw [hr] at this; simp at this
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨R, hM, hp⟩ := hsome _ hr
      exact ⟨R, hM, hp, rfl⟩

/-- **`merge_batch`**: the batch merged in, as pages (the page itself if it adds nothing). -/
theorem mergeBatch_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    ∃ R, IsMerge true ts batch R ∧ (mergeBatch blob batch).flatMap entries = R := by
  obtain ⟨hnone, hsome⟩ := added_spec hv hsb
  unfold mergeBatch
  cases ha : added blob batch with
  | none =>
    have hc : ¬ Changed true ts batch := hnone.1 ha
    have hb : ∀ e ∈ batch, e ∈ ts := by
      intro e he; exact Classical.byContradiction fun hn => hc ⟨e, he, hn⟩
    refine ⟨ts, ⟨hv.ss, fun x => ?_⟩, by simp [hv.entries]⟩
    simp only [↓reduceIte]
    constructor
    · exact Or.inl
    · rintro (h | h)
      · exact h
      · exact hb x h
  | some ps =>
    obtain ⟨R, hM, he, _⟩ := hsome ps ha
    exact ⟨R, hM, by simpa using he⟩

/-- **`remove_batch`**: the page without the batch (the page itself if none of it is there). -/
theorem removeBatch_spec {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    ∃ R, IsMerge false ts batch R ∧ Pg (removeBatch blob batch) R := by
  obtain ⟨hnone, hsome⟩ := removed_spec hv hsb
  unfold removeBatch
  cases hr : removed blob batch with
  | none =>
    have hc : ¬ Changed false ts batch := hnone.1 hr
    have hb : ∀ e ∈ batch, e ∉ ts := by
      intro e he hin; exact hc ⟨e, he, hin⟩
    refine ⟨ts, ⟨hv.ss, fun x => ?_⟩, hv.pg⟩
    simp only [Bool.false_eq_true, ↓reduceIte]
    constructor
    · intro h; exact ⟨h, fun hx => hb x hx h⟩
    · exact fun h => h.1
  | some p =>
    obtain ⟨R, hM, hp⟩ := hsome p hr
    exact ⟨R, hM, hp⟩

/-! ## `build` -/

/-- The loop of `<StrLeaf as Page>::build`: a tuple equal to the one just written is skipped. -/
def buildLoop : List Tup → Option Tup → PK → PK
  | [], _, pk => pk
  | t :: ts, last, pk => buildLoop ts (some t) (if last = some t then pk else pk.tuple t.1 t.2)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Page::build` [PROVEN] Page::build (trait): StrLeaf instance build_spec, buildLoop_spec (StrLeafPage); the u64 impl is Page.lean
-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `<StrLeaf as Page>::build` [PROVEN] build: build_spec, buildLoop_spec (StrLeafPage)
/-- `<StrLeaf as Page>::build`. -/
def build (ts : List Tup) : List (List Nat) := (buildLoop ts none {}).finish

theorem buildLoop_spec : ∀ (ts : List Tup) (last : Option Tup) (pk : PK) (pre : List Tup),
    pkRel pk pre → SS (pre ++ ts) → (∀ x, last = some x → x ∈ pre) →
    ∃ pk', buildLoop ts last pk = pk' ∧ pkRel pk' (pre ++ ts) := by
  intro ts
  induction ts with
  | nil => intro last pk pre h _ _; exact ⟨pk, by simp [buildLoop], by simpa using h⟩
  | cons t ts ih =>
    intro last pk pre h hss hl
    have hlt : ∀ x ∈ pre, TupLt x t := fun x hx =>
      (List.pairwise_append.1 hss).2.2 x hx t (by simp)
    have hlast : last ≠ some t := by
      intro e; have := hl t e; exact TupLt_irrefl t (hlt t this)
    simp only [buildLoop, hlast, ↓reduceIte]
    have h1 := pk_tuple h t.1 t.2 (fun x hx => LeK_of_lt (hlt x hx))
    have h2 := pk_rel_of_opn h1
    obtain ⟨pk', hp', hr'⟩ := ih (some t) (pk.tuple t.1 t.2) (pre ++ [t]) h2
      (by simpa using hss) (by intro x hx; simp at hx; subst hx; simp)
    exact ⟨pk', hp', by simpa using hr'⟩

/-- **`build` writes the tuples back**: sorted distinct tuples become pages, each non-empty and within
    `LEAF_MAX`, that read as those tuples in order. -/
theorem build_spec {ts : List Tup} (hss : SS ts) :
    (build ts).flatMap entries = ts ∧ ∀ b ∈ build ts, ∃ t, GoodPg b t := by
  obtain ⟨pk', hp', hr⟩ := buildLoop_spec ts none {} [] pk_empty (by simpa using hss) (by simp)
  unfold build
  rw [hp']
  simpa using pk_finish_spec hr (by simpa using hss)

/-! ## `combine` -/

/-- `Combined` (`page.rs`): two siblings as one, or as two and the separator (the second's first tuple). -/
inductive PCombined (T K : Type) where
  | one (t : T)
  | two (l : T) (sep : K) (r : T)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/page.rs `Combined::map` [PROVEN] PCombined.map: PCombined.map_map, map_id, map_one, map_two (StrLeafPage)
/-- `Combined::map`: the same outcome, each sibling wrapped by `f`. -/
def PCombined.map {T U K : Type} (f : T → U) : PCombined T K → PCombined U K
  | .one t => .one (f t)
  | .two l sep r => .two (f l) sep (f r)

theorem PCombined.map_one {T U K : Type} (f : T → U) (t : T) : (PCombined.one t : PCombined T K).map f = .one (f t) := rfl
theorem PCombined.map_two {T U K : Type} (f : T → U) (l : T) (sep : K) (r : T) :
    (PCombined.two l sep r).map f = .two (f l) sep (f r) := rfl

/-- **`Combined::map` changes only the siblings**: it keeps the shape and the separator, and
    composes. -/
theorem PCombined.map_map {T U V K : Type} (f : T → U) (g : U → V) (c : PCombined T K) :
    (c.map f).map g = c.map (g ∘ f) := by cases c <;> rfl

theorem PCombined.map_id {T K : Type} (c : PCombined T K) : c.map id = c := by cases c <;> rfl

/-- `<StrLeaf as Page>::combine`. -/
def combine (a b : List Nat) : PCombined (List Nat) Tup :=
  if count b = 0 then .one a
  else if count a = 0 then .one b
  else
  let both := concatGroups (decode a) (decode b)
  let one := encode both
  if fits one = true ∨ count one < 2 then .one one
  else
    match balancedSplit both with
    | some (l, r) => let right := encode r; .two (encode l) (minT right) right
    | none => .two a (minT b) b

/-- **`combine`**: the two sibling pages' tuples, in order, as one page, or as two non-empty pages with
    the second's first tuple as separator. -/
theorem combine_spec {a b : List Nat} {ta tb : List Tup} (ha : Valid a ta) (hb : Valid b tb)
    (hab : SS (ta ++ tb)) (hla : ta.length ≤ LEAF_MAX) (hlb : tb.length ≤ LEAF_MAX) :
    (∀ p, combine a b = .one p → Pg p (ta ++ tb)) ∧
    (∀ p sep q, combine a b = .two p sep q → ∃ t1 t2, Pg p t1 ∧ Pg q t2 ∧ t1 ++ t2 = ta ++ tb ∧
      t1 ≠ [] ∧ t2 ≠ [] ∧ ∃ x xs, t2 = x :: xs ∧ sep = x) := by
  have hflat : flat (concatGroups (decode a) (decode b)) = ta ++ tb := by
    rw [flat_concatGroups, entries_decode, entries_decode, ha.entries, hb.entries]
  have htot : tot (concatGroups (decode a) (decode b)) < 65536 := by
    rw [← flat_length, hflat]; simp only [List.length_append]; unfold LEAF_MAX at hla hlb; omega
  have hone := pg_encode (gs := concatGroups (decode a) (decode b)) (by rw [hflat]; exact hab) htot
  rw [hflat] at hone
  have hcb := count_valid hb
  have hca := count_valid ha
  unfold combine
  by_cases hb0 : count b = 0
  · have htb : tb = [] := List.eq_nil_of_length_eq_zero (by rw [← hcb]; exact hb0)
    subst htb
    refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
    · simp only [hb0, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp; simpa using ha.pg
    · simp [hb0] at hp
  by_cases ha0 : count a = 0
  · have hta : ta = [] := List.eq_nil_of_length_eq_zero (by rw [← hca]; exact ha0)
    subst hta
    refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
    · simp only [hb0, ha0, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp; simpa using hb.pg
    · simp [hb0, ha0] at hp
  have hna : ta ≠ [] := by intro e; rw [e] at hca; exact ha0 (by simpa using hca)
  have hnb : tb ≠ [] := by intro e; rw [e] at hcb; exact hb0 (by simpa using hcb)
  simp only [hb0, ha0, ↓reduceIte]
  refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
  · by_cases hc : fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
    · simp only [hc, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp; exact hone
    · simp only [hc, ↓reduceIte] at hp
      cases hbs : balancedSplit (concatGroups (decode a) (decode b)) with
      | none => simp [hbs] at hp
      | some lr => obtain ⟨l, r⟩ := lr; simp [hbs] at hp
  · by_cases hc : fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
    · simp [hc] at hp
    · simp only [hc, ↓reduceIte] at hp
      cases hbs : balancedSplit (concatGroups (decode a) (decode b)) with
      | none =>
        simp only [hbs, PCombined.two.injEq] at hp
        obtain ⟨rfl, rfl, rfl⟩ := hp
        exact ⟨ta, tb, ha.pg, hb.pg, rfl, hna, hnb, by
          obtain ⟨x, xs, rfl⟩ := List.exists_cons_of_ne_nil hnb
          exact ⟨x, xs, rfl, (min_valid hb.pg).symm ▸ rfl⟩⟩
      | some lr =>
        obtain ⟨l, r⟩ := lr
        simp only [hbs, PCombined.two.injEq] at hp
        obtain ⟨hp1, hp2, hp3⟩ := hp
        obtain ⟨hs1, hne1, hne2, hf1, hf2⟩ := balancedSplit_spec hbs
        rw [hflat] at hs1
        have hl : SS (flat l) := List.Pairwise.sublist (by rw [← hs1]; exact List.sublist_append_left _ _) hab
        have hr' : SS (flat r) := List.Pairwise.sublist (by rw [← hs1]; exact List.sublist_append_right _ _) hab
        have hll : (flat l).length ≤ (ta ++ tb).length := by rw [← hs1]; simp
        have hrl : (flat r).length ≤ (ta ++ tb).length := by rw [← hs1]; simp
        have pl := pg_encode (gs := l) hl (by rw [← flat_length]; simp only [List.length_append] at hll; unfold LEAF_MAX at hla hlb; omega)
        have pr := pg_encode (gs := r) hr' (by rw [← flat_length]; simp only [List.length_append] at hrl; unfold LEAF_MAX at hla hlb; omega)
        refine ⟨flat l, flat r, by rw [← hp1]; exact pl, by rw [← hp3]; exact pr, hs1, hne1, hne2, ?_⟩
        obtain ⟨x, xs, hx⟩ := List.exists_cons_of_ne_nil hne2
        refine ⟨x, xs, hx, ?_⟩
        rw [← hp2]
        exact min_valid (b := encode r) (t := x) (ts := xs) (by rw [← hx]; exact pr)

end StrLeaf
