import FalkorCowBTree.StrLeafPage

/-!
# `StrLeafValid`: every page the string leaf emits is `Valid`

`Valid b ts` (`StrLeafPage`) says the blob `b` is `encodePage gs` for a *well-formed* group list: strictly
increasing strings, strictly increasing docs. The writer-side theorems (`Pg`) only know the group list is
`GOK` (docs non-decreasing, no empty group). This file closes the gap: the group list a `PageWriter`
holds never has two groups of one string, so every page that `added`, `removed`, `build`, `combine`
write is `Valid`, and no later operation needs a `Valid` premise on pages the code itself wrote.

* `GKS gs`: group strings strictly increasing (the part of `GWF` the writer can break).
* `PW.Rdy w k`: the writer may be handed a tuple of string `k` without opening a second group of it.
* `SinkLawsK` (in `StrLeafMerge`) carries `Rdy` through the merge; `pwSinkK_laws` / `pkSinkK_laws` show
  the `PageWriter` and `Packer` meet it, keeping `GKS` of the group list they hold.
* `added_valid`, `removed_valid`, `insert_valid`, `remove_valid`, `mergeBatch_valid`, `removeBatch_valid`,
  `combine_valid`, `build_valid`, `build_valid_sb`.
-/

namespace StrLeaf

/-- Group strings strictly increasing. -/
def GKS (gs : List Group) : Prop := gs.Pairwise (fun a b => lexLt a.key b.key = true)

theorem GKS_nil : GKS [] := List.Pairwise.nil

theorem gks_snoc {gs : List Group} (h : GKS gs) {k : Bytes} (hk : ∀ a ∈ gs, lexLt a.key k = true)
    (ds : List Nat) : GKS (gs ++ [⟨k, ds⟩]) := by
  unfold GKS
  rw [List.pairwise_append]
  refine ⟨h, List.pairwise_singleton _ _, fun a ha b hb => ?_⟩
  simp only [List.mem_singleton] at hb
  subst hb
  exact hk a ha

theorem gks_replace {gs0 : List Group} {g : Group} (h : GKS (gs0 ++ [g])) (ds : List Nat) :
    GKS (gs0 ++ [⟨g.key, ds⟩]) := by
  unfold GKS at *
  rw [List.pairwise_append] at h ⊢
  obtain ⟨h1, _, h3⟩ := h
  refine ⟨h1, List.pairwise_singleton _ _, fun a ha b hb => ?_⟩
  simp only [List.mem_singleton] at hb
  subst hb
  exact h3 a ha g (by simp)

theorem gks_all : ∀ {gs : List Group}, GKS gs → ∀ {k : Bytes}, lexLt (lastKey gs) k = true →
    ∀ a ∈ gs, lexLt a.key k = true := by
  intro gs
  induction gs with
  | nil => intro _ _ _ a ha; simp at ha
  | cons g gs ih =>
    intro h k hk a ha
    have hp := List.pairwise_cons.1 h
    cases gs with
    | nil =>
      simp only [List.mem_singleton] at ha
      subst ha
      simpa [lastKey] using hk
    | cons g2 gs2 =>
      have hl : lastKey (g :: g2 :: gs2) = lastKey (g2 :: gs2) := by
        simp [lastKey, List.getLast?_cons_cons]
      have ih' := ih hp.2 (k := k) (by rw [← hl]; exact hk)
      rcases List.mem_cons.1 ha with h1 | ha
      · rw [h1]; exact lexLt_trans _ _ _ (hp.1 g2 (by simp)) (ih' g2 (by simp))
      · exact ih' a ha

theorem keys_of_flat {gs : List Group} (hok : GOK gs) {k : Bytes} (h : ∀ t ∈ flat gs, lexLt t.1 k = true) :
    ∀ a ∈ gs, lexLt a.key k = true := by
  intro a ha
  obtain ⟨hne, _⟩ := hok a ha
  obtain ⟨d, ds, hd⟩ := List.exists_cons_of_ne_nil hne
  have : (a.key, d) ∈ flat gs := by
    simp only [flat, List.mem_flatMap, List.mem_map]
    exact ⟨a, ha, d, by rw [hd]; simp, rfl⟩
  exact h _ this

/-- A group list with `GOK`, strict strings and a strictly sorted denotation is well-formed. -/
theorem sublist_flatMap_mem {α β : Type} {l : List α} {a : α} (f : α → List β) (h : a ∈ l) :
    (f a).Sublist (l.flatMap f) := by
  rw [List.flatMap_def]
  exact List.sublist_flatten_of_mem (List.mem_map_of_mem h)

theorem gwf_of {gs : List Group} (hok : GOK gs) (hks : GKS gs) (hss : SS (flat gs)) : GWF gs := by
  refine ⟨hks, fun g hg => ⟨(hok g hg).1, ?_⟩⟩
  have hsub : (g.docs.map (fun d => (g.key, d))).Sublist (flat gs) :=
    sublist_flatMap_mem (fun g => g.docs.map (fun d => (g.key, d))) hg
  have := List.Pairwise.sublist hsub hss
  rw [List.pairwise_map] at this
  exact this.imp (fun h => TupLt_same_key.1 h)

/-! ## The writer's readiness -/

namespace PW

/-- The writer may be handed a tuple of string `k`: it holds no group, or its last string sorts
    strictly below `k`, or its open group is the one of `k`. -/
def Rdy (w : PW) (k : Bytes) : Prop :=
  w.groups = 0 ∨ lexLt w.key k = true ∨ (0 < w.openDocs ∧ w.key = k)

theorem act_groups {w : PW} {gs : List Group} (h : Act w gs) : w.groups = gs.length := by
  rcases h with h | ⟨gs0, g, rfl, h⟩
  · exact h.2.2.2.2.1
  · rw [h.2.2.2.2.2.2.2.1]; simp

theorem act_key {w : PW} {gs : List Group} (h : Act w gs) (_hne : gs ≠ []) : w.key = lastKey gs := by
  rcases h with h | ⟨gs0, g, rfl, h⟩
  · exact h.2.2.2.2.2.2
  · rw [lastKey_append_one]; exact h.2.2.2.2.1

theorem opened_pos {w : PW} {gs : List Group} {g : Group} (h : Opened w gs g) : 0 < w.openDocs := by
  rw [h.2.1]
  cases hd : g.docs with
  | nil => exact absurd hd h.1
  | cons => simp

theorem opened_rdy {w : PW} {gs : List Group} {g : Group} (h : Opened w gs g) {k : Bytes} {d : Nat}
    (hlt : TupLt (g.key, lastD g.docs) (k, d)) : w.Rdy k := by
  rcases hlt with h1 | ⟨h1, _⟩
  · right; left; rw [h.2.2.2.2.1]; exact h1
  · right; right; exact ⟨opened_pos h, by rw [h.2.2.2.2.1]; exact h1⟩

theorem rdy_mono {w : PW} {k k' : Bytes} (h : w.Rdy k) (hk : lexLt k k' = true) : w.Rdy k' := by
  rcases h with h | h | ⟨_, h1⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl (lexLt_trans _ _ _ h hk))
  · exact Or.inr (Or.inl (by rw [h1]; exact hk))

theorem rdy_of_flat {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs) {k : Bytes}
    (hlt : ∀ t ∈ flat gs, lexLt t.1 k = true) : w.Rdy k := by
  rcases List.eq_nil_or_concat gs with rfl | ⟨L, x, rfl⟩
  · exact Or.inl (by rw [act_groups h]; rfl)
  · simp only [List.concat_eq_append] at h hok hlt ⊢
    refine Or.inr (Or.inl ?_)
    rw [act_key h (by simp), lastKey_append_one]
    exact keys_of_flat hok hlt x (by simp)

/-- **`Sink::tuple` on a `PageWriter` keeps the strings strictly increasing**, given the writer is ready for
    the tuple's string. -/
theorem tuple_opnK {w : PW} {gs : List Group} (h : Act w gs) (hok : GOK gs) (hks : GKS gs) (k : Bytes)
    (d : Nat) (hr : w.Rdy k) (hd : w.continues k = true → w.lastDoc ≤ d) :
    ∃ gs0 g, Opened (w.tuple k d) gs0 g ∧ GOK (gs0 ++ [g]) ∧ GKS (gs0 ++ [g]) ∧
      flat (gs0 ++ [g]) = flat gs ++ [(k, d)] ∧ g.key = k ∧ lastD g.docs = d := by
  by_cases hc : w.continues k = true
  · have hc' := hc
    simp only [continues, decide_eq_true_eq] at hc'
    rcases h with h | ⟨gs0, g, rfl, h⟩
    · exact absurd h.1 (by omega)
    · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
      have hk : k = g.key := by rw [← h4]; exact hc'.2
      refine ⟨gs0, ⟨g.key, g.docs ++ [d]⟩, ?_, ?_, gks_replace hks _, ?_, hk.symm, by simp [lastD_append_one]⟩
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
    have hlt : ∀ a ∈ gs, lexLt a.key k = true := by
      rcases hr with h0 | h0 | ⟨h0, h1⟩
      · have : gs = [] := List.eq_nil_of_length_eq_zero (by have := act_groups h; omega)
        subst this; simp
      · by_cases hne : gs = []
        · subst hne; simp
        · exact gks_all hks (by rw [← act_key h hne]; exact h0)
      · exact absurd (by simp [continues, h0, h1]) hc
    have hH := openGroup_headed' h k
    refine ⟨gs, ⟨k, [d]⟩, ?_, ?_, gks_snoc hks hlt [d], ?_, rfl, by simp [lastD]⟩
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

end PW

/-! ## `PageWriter` meets `SinkLawsK` -/

/-- The writer holds exactly `em`, as a group list with strictly increasing strings. -/
def pwRelK (w : PW) (em : List Tup) : Prop := ∃ gs, PW.Act w gs ∧ GOK gs ∧ GKS gs ∧ flat gs = em

/-- ... and the group of `k` is open, its last doc `d`. -/
def pwOpnK (w : PW) (em : List Tup) (k : Bytes) (d : Nat) : Prop :=
  ∃ gs0 g, PW.Opened w gs0 g ∧ GOK (gs0 ++ [g]) ∧ GKS (gs0 ++ [g]) ∧ flat (gs0 ++ [g]) = em ∧
    g.key = k ∧ lastD g.docs = d

theorem pwK_empty : pwRelK ({} : PW) [] := ⟨[], PW.act_init, by intro g hg; simp at hg, GKS_nil, rfl⟩

theorem pwSinkK_laws : SinkLawsK pwSink pwRelK pwOpnK PW.Rdy where
  opn_rel := by
    intro w em k d ⟨gs0, g, ho, hg, hks, hf, _, _⟩
    exact ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho⟩, hg, hks, hf⟩
  opn_rdy := by
    intro w em k d ⟨gs0, g, ho, _, _, _, hk, _⟩
    exact Or.inr (Or.inr ⟨PW.opened_pos ho, by rw [ho.2.2.2.2.1, hk]⟩)
  rdy_mono := fun _ _ _ h hk => PW.rdy_mono h hk
  rdy_lt := by
    intro w em k ⟨gs, ha, hg, _, hf⟩ hlt
    subst hf
    exact PW.rdy_of_flat ha hg hlt
  tuple := by
    intro w em k d ⟨gs, ha, hg, hks, hf⟩ hr hlt
    subst hf
    obtain ⟨gs0, g, ho, hg', hks', hf', hk, hl⟩ := PW.tuple_opnK ha hg hks k d hr (pw_cont_le ha k d hlt)
    exact ⟨gs0, g, ho, hg', hks', hf', hk, hl⟩
  group := by
    intro w em k ds n deltas ⟨gs, ha, hg, hks, hf⟩ hstr hs _
    subst hf
    obtain ⟨h1, h2, h3⟩ := PW.group_act ha hg k ds n deltas hs
    exact ⟨_, h1, h3, gks_snoc hks (keys_of_flat hg hstr) ds, h2⟩
  open_ := by
    intro w em k ds n deltas ⟨gs, ha, hg, hks, hf⟩ hstr hs _
    subst hf
    refine ⟨gs, ⟨k, ds⟩, PW.open_opened ha k ds n deltas hs, ?_, gks_snoc hks (keys_of_flat hg hstr) ds,
      by simp [flat_append, flat], rfl, rfl⟩
    intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hg x hx
    · exact ⟨hs.1, hs.2.1.2⟩
  extend := by
    intro w em k b ds n deltas ⟨gs0, g, ho, hg, hks, hf, hk, hl⟩ hs _
    subst hf; subst hk
    have := PW.extend_act ho hg ds n deltas (by rw [hl]; exact hs)
    refine ⟨gs0, ⟨g.key, g.docs ++ ds⟩, this.1, this.2, gks_replace hks _, ?_, rfl, ?_⟩
    · simp [flat_append, flat]
    · exact PW.lastD_append _ _ hs.1

/-! ## Writing tuples one by one -/

/-- `Pg` with strictly increasing strings. -/
def PgK (b : List Nat) (ts : List Tup) : Prop :=
  ∃ gs, GOK gs ∧ GKS gs ∧ gs.length < 65536 ∧ tot gs < 65536 ∧ b = encodePage gs ∧ flat gs = ts

theorem PgK.pg {b : List Nat} {ts : List Tup} (h : PgK b ts) : Pg b ts := by
  obtain ⟨gs, hg, _, hn, ht, hb, hf⟩ := h
  exact ⟨gs, hg, hn, ht, hb, hf⟩

/-- A page that is `PgK` of strictly sorted tuples is `Valid`. -/
theorem PgK.valid {b : List Nat} {ts : List Tup} (h : PgK b ts) (hss : SS ts) : Valid b ts := by
  obtain ⟨gs, hg, hks, hn, ht, hb, hf⟩ := h
  subst hf
  exact ⟨gs, gwf_of hg hks hss, ht, hn, hb, rfl⟩

theorem PW.opened_not_closed {w : PW} {gs : List Group} {g : Group} {gs' : List Group}
    (h : PW.Opened w gs g) (hc : PW.Closed w gs') : False := by
  have := PW.opened_pos h
  have := hc.1
  omega

/-- **Feeding sorted tuples to `PageWriter::tuple` keeps the strings strictly increasing.** (`hcl`: a closed
    writer holds no group, as when it starts empty.) -/
theorem writeAllK : ∀ (ts : List Tup) (w : PW) (gs : List Group), PW.Act w gs → GOK gs → GKS gs →
    (PW.Closed w gs → gs = []) → SS (flat gs ++ ts) →
    ∃ gs', PW.Act (writeAll w ts) gs' ∧ flat gs' = flat gs ++ ts ∧ GOK gs' ∧ GKS gs' := by
  intro ts
  induction ts with
  | nil => intro w gs h hok hks _ _; exact ⟨gs, h, by simp, hok, hks⟩
  | cons t ts ih =>
    intro w gs h hok hks hcl hss
    have hlast : ∀ gs0 g, gs = gs0 ++ [g] → PW.Opened w gs0 g → TupLt (g.key, lastD g.docs) t := by
      intro gs0 g hg ho
      have hm : (g.key, lastD g.docs) ∈ flat gs := by
        rw [hg, flat_append]
        apply List.mem_append_right
        simp only [flat, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_map]
        exact ⟨lastD g.docs, lastD_mem ho.1, rfl⟩
      exact (List.pairwise_append.1 (show (flat gs ++ t :: ts).Pairwise TupLt from hss)).2.2 _ hm t (by simp)
    have hr : w.Rdy t.1 := by
      rcases h with h | ⟨gs0, g, hg, h⟩
      · have e := hcl h
        exact Or.inl (by rw [h.2.2.2.2.1, e]; rfl)
      · exact PW.opened_rdy h (hlast gs0 g hg h)
    have hd : w.continues t.1 = true → w.lastDoc ≤ t.2 := by
      intro hc
      simp only [PW.continues, decide_eq_true_eq] at hc
      rcases h with h | ⟨gs0, g, hg, h⟩
      · exact absurd h.1 (by omega)
      · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
        have := hlast gs0 g hg ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩
        rw [h3]
        rcases this with h | ⟨h, h'⟩
        · have : g.key = t.1 := by rw [← h4]; exact hc.2.symm
          rw [this] at h; simp [lexLt_irrefl] at h
        · exact Nat.le_of_lt h'
    obtain ⟨gs0, g, ho, hg1, hk1, hf1, _, _⟩ := PW.tuple_opnK h hok hks t.1 t.2 hr hd
    have hss' : SS (flat (gs0 ++ [g]) ++ ts) := by
      rw [hf1]; simpa using hss
    obtain ⟨gs2, hb, hf2, hg2, hk2⟩ := ih (w.tuple t.1 t.2) (gs0 ++ [g]) (Or.inr ⟨gs0, g, rfl, ho⟩) hg1 hk1
      (fun hc => absurd hc (fun hc => PW.opened_not_closed ho hc)) hss'
    exact ⟨gs2, hb, by rw [hf2, hf1]; simp, hg2, hk2⟩

theorem pgk_writeAll {ts : List Tup} (hss : SS ts) (hn : ts.length < 65536) : PgK (writeAll {} ts).finish ts := by
  obtain ⟨gs, ha, hf, hok, hks⟩ := writeAllK ts {} [] PW.act_init (by intro g hg; simp at hg) GKS_nil
    (fun _ => rfl) (by simpa [flat] using hss)
  have hf' : flat gs = ts := by simpa [flat] using hf
  have ht : tot gs = ts.length := by rw [← flat_length, hf']
  have hgl := groups_le_tot hok
  exact ⟨gs, hok, hks, by omega, by omega, PW.finish_act ha hok (by omega) (by omega), hf'⟩

theorem pgk_encode {gs : List Group} (hss : SS (flat gs)) (ht : tot gs < 65536) :
    PgK (encode gs) (flat gs) :=
  pgk_writeAll hss (by rw [flat_length]; exact ht)

theorem pgk_empty : PgK [] [] := ⟨[], fun g hg => by simp at hg, GKS_nil, by simp, by simp [tot], by simp [encodePage], rfl⟩

/-! ## `removed` -/

theorem removed_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    (removed blob batch = none ↔ ¬ Changed false ts batch) ∧
    ∀ p, removed blob batch = some p → ∃ R, IsMerge false ts batch R ∧ Valid p R := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  obtain ⟨R, hM, hrel, hch⟩ := merge_spec pwSinkK_laws false gs hw ht hn batch hsb {} pwK_empty
  unfold removed
  rcases hm : merge pwSink false (encodePage gs) batch {} with ⟨ch, w⟩
  rw [hm] at hrel hch
  simp only at hrel hch
  by_cases hc : ch = true
  · simp only [hc, ↓reduceIte]
    refine ⟨by simp [hch.1 hc], fun p hp => ?_⟩
    simp only [Option.some.injEq] at hp
    subst hp
    obtain ⟨gs', ha, hg', hks', hf'⟩ := hrel
    have hnd : R.Nodup := List.Pairwise.imp (fun h => fun e => by subst e; exact TupLt_irrefl _ h) hM.1
    have hsub : R ⊆ flat gs := fun x hx => by
      have := (hM.2 x).1 hx
      simpa using this.1
    have hlen := hnd.length_le_of_subset hsub
    rw [flat_length] at hlen
    have hgl := groups_le_tot hg'
    have htot : tot gs' = R.length := by rw [← flat_length, hf']
    refine ⟨R, hM, ?_⟩
    exact (show PgK w.finish R from ⟨gs', hg', hks', by omega, by omega, PW.finish_act ha hg' (by omega) (by omega), hf'⟩).valid hM.1
  · have : ch = false := by simpa using hc
    simp only [this, Bool.false_eq_true, ↓reduceIte]
    refine ⟨by simp; intro h; exact hc (hch.2 h), by simp⟩

/-! ## `Packer` meets `SinkLawsK` -/

/-- A page `b` of the non-empty tuples `ts`, within `LEAF_MAX`, with strictly increasing strings. -/
def GoodK (b : List Nat) (ts : List Tup) : Prop := PgK b ts ∧ ts ≠ [] ∧ ts.length ≤ LEAF_MAX

def pkRelK (pk : PK) (em : List Tup) : Prop :=
  ∃ cur, pwRelK pk.page cur ∧ pk.page.tuples ≤ LEAF_MAX ∧ (∀ b ∈ pk.pages, ∃ ts, GoodK b ts) ∧
    em = pk.pages.flatMap entries ++ cur

def pkOpnK (pk : PK) (em : List Tup) (k : Bytes) (d : Nat) : Prop :=
  ∃ cur, pwOpnK pk.page cur k d ∧ pk.page.tuples ≤ LEAF_MAX ∧ (∀ b ∈ pk.pages, ∃ ts, GoodK b ts) ∧
    em = pk.pages.flatMap entries ++ cur

theorem pkK_empty : pkRelK ({} : PK) [] := ⟨[], pwK_empty, by simp [LEAF_MAX], by simp, by simp⟩

theorem pkK_rel_of_opn {pk : PK} {em : List Tup} {k : Bytes} {d : Nat} (h : pkOpnK pk em k d) : pkRelK pk em := by
  obtain ⟨cur, ⟨gs0, g, ho, hg, hks, hf, _, _⟩, hb, hp, he⟩ := h
  exact ⟨cur, ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho⟩, hg, hks, hf⟩, hb, hp, he⟩

theorem pk_tupleK {pk : PK} {em : List Tup} (h : pkRelK pk em) (k : Bytes) (d : Nat) (hR : pk.page.Rdy k)
    (hl : ∀ t ∈ em, LeK t k d) : pkOpnK (pk.tuple k d) (em ++ [(k, d)]) k d := by
  obtain ⟨cur, ⟨gs, ha, hg, hks, hf⟩, hb, hp, hem⟩ := h
  subst hf
  have hcur : ∀ t ∈ flat gs, LeK t k d := fun t ht => hl t (by rw [hem]; exact List.mem_append_right _ ht)
  unfold PK.tuple
  by_cases hc : 0 < pk.page.tuples ∧ (pk.page.tuples = LEAF_MAX ∨ LEAF_BYTES < pk.page.size + pk.page.cost k d)
  · simp only [hc, and_self, ↓reduceIte]
    have ht := act_tuples ha
    have hgl := groups_le_tot hg
    have hpg : PgK pk.page.finish (flat gs) :=
      ⟨gs, hg, hks, by unfold LEAF_MAX at hb; omega, by unfold LEAF_MAX at hb; omega,
        PW.finish_act ha hg (by unfold LEAF_MAX at hb; omega) (by unfold LEAF_MAX at hb; omega), rfl⟩
    obtain ⟨gs0, g, ho, hg', hks', hf', hk, hl'⟩ := PW.tuple_opnK PW.act_init (by intro g hg; simp at hg) GKS_nil k d
      (Or.inl rfl) (by intro hc'; simp [PW.continues] at hc')
    refine ⟨[(k, d)], ⟨gs0, g, ho, hg', hks', by simpa [flat] using hf', hk, hl'⟩, ?_, ?_, ?_⟩
    · simp [PW.tuple, PW.openGroup, PW.closeGroup, LEAF_MAX, PW.continues]
    · intro b hb'
      rcases List.mem_append.1 hb' with h | h
      · exact hp b h
      · simp only [List.mem_singleton] at h; subst h
        refine ⟨flat gs, ⟨hpg, ?_, ?_⟩⟩
        · intro e
          have : tot gs = 0 := by rw [← flat_length, e]; rfl
          omega
        · rw [flat_length]; unfold LEAF_MAX at hb ⊢; omega
    · simp [hem, pg_entries hpg.pg]
  · simp only [hc, ↓reduceIte]
    obtain ⟨gs0, g, ho, hg', hks', hf', hk, hl'⟩ := PW.tuple_opnK ha hg hks k d hR (pw_cont_le' ha k d hcur)
    refine ⟨flat gs ++ [(k, d)], ⟨gs0, g, ho, hg', hks', hf', hk, hl'⟩, ?_, hp, by simp [hem]⟩
    have hz : pk.page.tuples ≠ LEAF_MAX ∨ pk.page.tuples = 0 := by
      by_cases h0 : pk.page.tuples = 0
      · exact Or.inr h0
      · left; intro e; exact hc ⟨by omega, Or.inl e⟩
    have : (pk.page.tuple k d).tuples = pk.page.tuples + 1 := by
      simp only [PW.tuple]; split <;> simp [PW.openGroup, PW.closeGroup] <;> split <;> simp
    rw [this]; unfold LEAF_MAX at hb hz ⊢; omega

theorem pkK_rdy_of_opn {pk : PK} {em : List Tup} {k : Bytes} {d : Nat} (h : pkOpnK pk em k d) : pk.page.Rdy k := by
  obtain ⟨cur, ⟨gs0, g, ho, _, _, _, hk, _⟩, _⟩ := h
  exact Or.inr (Or.inr ⟨PW.opened_pos ho, by rw [ho.2.2.2.2.1, hk]⟩)

theorem pkK_rdy_lt {pk : PK} {em : List Tup} {k : Bytes} (h : pkRelK pk em)
    (hlt : ∀ t ∈ em, lexLt t.1 k = true) : pk.page.Rdy k := by
  obtain ⟨cur, ⟨gs, ha, hg, _, hf⟩, _, _, hem⟩ := h
  subst hf
  exact PW.rdy_of_flat ha hg (fun t ht => hlt t (by rw [hem]; exact List.mem_append_right _ ht))

theorem tuplesLoopK_spec (k : Bytes) : ∀ (ds : List Nat) (base : Nat) (pk : PK) (em : List Tup),
    ds ≠ [] → Inc base ds → pkRelK pk em → pk.page.Rdy k → (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    pkOpnK (PK.tuplesLoop k ds.length (deltaBytes base ds) base pk) (em ++ gt k ds) k (lastD ds) := by
  intro ds
  induction ds with
  | nil => intro _ _ _ h; exact absurd rfl h
  | cons d ds ih =>
    intro base pk em _ hi hr hrd hfr
    have hbd : base ≤ d := hi.1 d (by simp)
    have h1 : pkOpnK (pk.tuple k d) (em ++ [(k, d)]) k d :=
      pk_tupleK hr k d hrd (fun t ht => hfr t ht d (by simp))
    simp only [List.length_cons, PK.tuplesLoop, rdV_deltaBytes]
    have hdd : base + (d - base) = d := by omega
    rw [hdd]
    by_cases hne : ds = []
    · subst hne
      simpa [PK.tuplesLoop, gt, lastD] using h1
    · have hinc : Inc d ds := ⟨fun x hx => (List.pairwise_cons.1 hi.2).1 x hx, (List.pairwise_cons.1 hi.2).2⟩
      have hr' : pkRelK (pk.tuple k d) (em ++ [(k, d)]) := pkK_rel_of_opn h1
      have := ih d (pk.tuple k d) (em ++ [(k, d)]) hne hinc hr' (pkK_rdy_of_opn h1) (by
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

theorem pkSinkK_laws : SinkLawsK pkSink pkRelK pkOpnK (fun pk k => pk.page.Rdy k) where
  opn_rel := fun _ _ _ _ h => pkK_rel_of_opn h
  opn_rdy := fun _ _ _ _ h => pkK_rdy_of_opn h
  rdy_mono := fun _ _ _ h hk => PW.rdy_mono h hk
  rdy_lt := fun _ _ _ h hlt => pkK_rdy_lt h hlt
  tuple := by
    intro pk em k d h hR hlt
    exact pk_tupleK h k d hR (fun t ht => LeK_of_lt (hlt t ht))
  group := by
    intro pk em k ds n deltas h hstr hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkRelK (pk.group k n deltas) _
    unfold PK.group
    by_cases hf : pk.fitsWhole k n deltas = true
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, hw, hb, hp, he⟩ := h
      simp only [PK.fitsWhole, decide_eq_true_eq] at hf
      obtain ⟨gs, ha, hg, hks, hfl⟩ := hw
      obtain ⟨h1, h2, h3⟩ := PW.group_act ha hg k ds n deltas ⟨hs0, hs1, hs2, hs3⟩
      have hlt : ∀ a ∈ gs, lexLt a.key k = true :=
        keys_of_flat hg (fun t ht => hstr t (by rw [he, ← hfl]; exact List.mem_append_right _ ht))
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨_, h1, h3, gks_snoc hks hlt ds, by rw [h2, hfl]⟩, ?_, hp, by simp [he]⟩
      simp only
      rw [tuples_group_le]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have := tuplesLoopK_spec k ds 0 pk em hs0 (by simpa using hs1) h (pkK_rdy_lt h hstr) hfr
      rw [← hs2, ← hs3] at this
      exact pkK_rel_of_opn (by simpa [gt] using this)
  open_ := by
    intro pk em k ds n deltas h hstr hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkOpnK (pk.open_ k n deltas (lastD ds)) _ k (lastD ds)
    unfold PK.open_
    by_cases hf : pk.fitsWhole k n deltas = true
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, hw, hb, hp, he⟩ := h
      simp only [PK.fitsWhole, decide_eq_true_eq] at hf
      obtain ⟨gs, ha, hg, hks, hfl⟩ := hw
      have ho := PW.open_opened ha k ds n deltas ⟨hs0, hs1, hs2, hs3⟩
      have hlt : ∀ a ∈ gs, lexLt a.key k = true :=
        keys_of_flat hg (fun t ht => hstr t (by rw [he, ← hfl]; exact List.mem_append_right _ ht))
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨gs, ⟨k, ds⟩, ho, ?_, gks_snoc hks hlt ds, ?_, rfl, rfl⟩, ?_, hp, by simp [he]⟩
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hg x hx
        · exact ⟨hs0, hs1.2⟩
      · rw [flat_append, hfl]; simp [flat]
      · simp only
        rw [tuples_open_le]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have := tuplesLoopK_spec k ds 0 pk em hs0 (by simpa using hs1) h (pkK_rdy_lt h hstr) hfr
      rw [← hs2, ← hs3] at this
      simpa [gt] using this
  extend := by
    intro pk em k b ds n deltas h hs hfr
    obtain ⟨hs0, hs1, hs2, hs3⟩ := hs
    show pkOpnK (pk.extend k n deltas (lastD ds)) _ k (lastD ds)
    unfold PK.extend
    by_cases hf : pk.page.continues k = true ∧ pk.page.tuples + n ≤ LEAF_MAX ∧
        pk.page.size + (deltas.length + varintLen (pk.page.openDocs + n) - varintLen pk.page.openDocs) ≤ LEAF_BYTES
    · simp only [hf, and_self, ↓reduceIte]
      obtain ⟨cur, ⟨gs0, g, ho, hg, hks, hfl, hk, hl⟩, hb, hp, he⟩ := h
      have := PW.extend_act ho hg ds n deltas (by rw [hl]; exact ⟨hs0, hs1, hs2, hs3⟩)
      refine ⟨cur ++ ds.map (fun d => (k, d)), ⟨gs0, ⟨g.key, g.docs ++ ds⟩, this.1, this.2, gks_replace hks _, ?_, ?_, ?_⟩,
        ?_, hp, by simp [he]⟩
      · rw [← hfl, flat_append, flat_append]; simp [flat, hk, List.append_assoc]
      · exact hk
      · exact PW.lastD_append _ _ hs0
      · simp only [PW.extend]; unfold LEAF_MAX at hf ⊢; omega
    · simp only [hf, ↓reduceIte]
      obtain ⟨cur, ⟨gs0, g, ho, hg, hks, hfl, hk, hl⟩, hb, hp, he⟩ := h
      have hlast : pk.page.lastDoc = b := by rw [ho.2.2.2.1, hl]
      have hr : pkRelK pk em := pkK_rel_of_opn ⟨cur, ⟨gs0, g, ho, hg, hks, hfl, hk, hl⟩, hb, hp, he⟩
      have := tuplesLoopK_spec k ds b pk em hs0 hs1 hr
        (pkK_rdy_of_opn ⟨cur, ⟨gs0, g, ho, hg, hks, hfl, hk, hl⟩, hb, hp, he⟩) hfr
      rw [← hs2, ← hs3, ← hlast] at this
      simpa [gt] using this

/-! ## `Packer::finish` -/

theorem rebalance_specK (ps : List (List Nat)) (hg : ∀ b ∈ ps, ∃ ts, GoodK b ts)
    (hss : SS (ps.flatMap entries)) :
    (rebalance ps).flatMap entries = ps.flatMap entries ∧ ∀ b ∈ rebalance ps, ∃ ts, GoodK b ts := by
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
          have ea := pg_entries hta.1.pg
          have eb := pg_entries htb.1.pg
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
          have plk := pgk_encode (gs := l) hl (by rw [← flat_length]; unfold LEAF_MAX at hlen; omega)
          have prk := pgk_encode (gs := r) hr' (by rw [← flat_length]; unfold LEAF_MAX at hlen; omega)
          have pl := plk.pg
          have pr := prk.pg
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
            · exact ⟨_, plk, hne1, by rw [← cl]; exact hf1.1⟩
            · exact ⟨_, prk, hne2, by rw [← cr]; exact hf2.1⟩
      · simp only [hu, Bool.false_eq_true, ↓reduceIte]
        exact ⟨by first | trivial | rfl, hg⟩

theorem pk_finish_specK {pk : PK} {em : List Tup} (h : pkRelK pk em) (hss : SS em) :
    pk.finish.flatMap entries = em ∧ ∀ b ∈ pk.finish, ∃ ts, GoodK b ts := by
  obtain ⟨cur, ⟨gs, ha, hg, hks, hf⟩, hb, hp, he⟩ := h
  unfold PK.finish
  have key : ∀ ps, (∀ b ∈ ps, ∃ ts, GoodK b ts) → ps.flatMap entries = em →
      (rebalance ps).flatMap entries = em ∧ ∀ b ∈ rebalance ps, ∃ ts, GoodK b ts := by
    intro ps h1 h2
    have := rebalance_specK ps h1 (by rw [h2]; exact hss)
    exact ⟨by rw [this.1, h2], this.2⟩
  by_cases ht : 0 < pk.page.tuples
  · simp only [ht, ↓reduceIte]
    have htot := act_tuples ha
    have hgl := groups_le_tot hg
    have hpg : PgK pk.page.finish (flat gs) :=
      ⟨gs, hg, hks, by unfold LEAF_MAX at hb; omega, by unfold LEAF_MAX at hb; omega,
        PW.finish_act ha hg (by unfold LEAF_MAX at hb; omega) (by unfold LEAF_MAX at hb; omega), rfl⟩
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
    · simp [he, pg_entries hpg.pg, hf]
  · simp only [ht, ↓reduceIte]
    have h0 : pk.page.tuples = 0 := by omega
    have hz : flat gs = [] := List.eq_nil_of_length_eq_zero (by rw [flat_length, ← act_tuples ha, h0])
    exact key pk.pages hp (by rw [he, ← hf, hz]; simp)

/-- A page of non-empty strictly sorted tuples within `LEAF_MAX`, in canonical form. -/
def GoodV (b : List Nat) (ts : List Tup) : Prop := Valid b ts ∧ ts ≠ [] ∧ ts.length ≤ LEAF_MAX

/-- **Every page `Packer::finish` returns is `Valid`**, non-empty and within `LEAF_MAX`. -/
theorem pk_finish_valid {pk : PK} {em : List Tup} (h : pkRelK pk em) (hss : SS em) :
    pk.finish.flatMap entries = em ∧ ∀ b ∈ pk.finish, ∃ ts, GoodV b ts := by
  obtain ⟨h1, h2⟩ := pk_finish_specK h hss
  refine ⟨h1, fun b hb => ?_⟩
  obtain ⟨ts, hg, hne, hle⟩ := h2 b hb
  have he : entries b = ts := pg_entries hg.pg
  have hsub : ts.Sublist em := by
    rw [← h1, ← he]; exact sublist_flatMap_mem entries hb
  exact ⟨ts, hg.valid (List.Pairwise.sublist hsub hss), hne, hle⟩

/-! ## `added`, `removed` and the `Page` methods built on them -/

/-- **`added`, every page `Valid`**: `none` exactly when the batch adds nothing; otherwise the pages read as
    the strictly sorted union, each `Valid`, non-empty and within `LEAF_MAX`. -/
theorem added_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    (added blob batch = none ↔ ¬ Changed true ts batch) ∧
    ∀ ps, added blob batch = some ps → ∃ R, IsMerge true ts batch R ∧ ps.flatMap entries = R ∧
      ∀ b ∈ ps, ∃ t, GoodV b t := by
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  obtain ⟨R, hM, hrel, hch⟩ := merge_spec pkSinkK_laws true gs hw ht hn batch hsb {} pkK_empty
  unfold added
  rcases hm : merge pkSink true (encodePage gs) batch {} with ⟨ch, pk⟩
  rw [hm] at hrel hch
  simp only at hrel hch
  by_cases hc : ch = true
  · simp only [hc, ↓reduceIte]
    have hfin := pk_finish_valid hrel hM.1
    refine ⟨by simp [hch.1 hc], fun ps hps => ?_⟩
    simp only [Option.some.injEq] at hps
    subst hps
    exact ⟨R, hM, hfin.1, hfin.2⟩
  · have : ch = false := by simpa using hc
    simp only [this, Bool.false_eq_true, ↓reduceIte]
    refine ⟨by simp; intro h; exact hc (hch.2 h), by simp⟩

/-- **`insert`** (every page `Valid`): `none` if the tuple is already there; otherwise the pages (the left one, then the
    right ones each led by its separator = its first tuple) hold the page's tuples and the new one, in
    order, each non-empty and within `LEAF_MAX`. -/
theorem insert_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) (k : Bytes) (d : Nat) :
    (insertP blob k d = none ↔ (k, d) ∈ ts) ∧
    (∀ p, insertP blob k d = some (.fit p) → ∃ R, IsMerge true ts [(k, d)] R ∧ entries p = R ∧ ∃ t, GoodV p t) ∧
    (∀ left rights, insertP blob k d = some (.split left rights) → ∃ R, IsMerge true ts [(k, d)] R ∧
      (left :: rights.map Prod.snd).flatMap entries = R ∧ (∀ b ∈ left :: rights.map Prod.snd, ∃ t, GoodV b t) ∧
      ∀ r ∈ rights, r.1 = minT r.2) := by
  obtain ⟨hnone, hsome⟩ := added_valid hv (sb_single (k, d))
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

/-- **`remove`** (the page `Valid`): `none` if the tuple is not there; otherwise the page without it, and whether that page
    is under-full. -/
theorem remove_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) (k : Bytes) (d : Nat) :
    (removeP blob k d = none ↔ (k, d) ∉ ts) ∧
    ∀ p u, removeP blob k d = some (p, u) → ∃ R, IsMerge false ts [(k, d)] R ∧ Valid p R ∧ u = isUnderfull p := by
  obtain ⟨hnone, hsome⟩ := removed_valid hv (sb_single (k, d))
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

/-- **`merge_batch`, every page `Valid`**: the batch merged in, as pages (the page itself if it adds
    nothing, so `GoodV` there needs the page to be `GoodV`). -/
theorem mergeBatch_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    ∃ R, IsMerge true ts batch R ∧ (mergeBatch blob batch).flatMap entries = R ∧
      (∀ b ∈ mergeBatch blob batch, ∃ t, Valid b t) ∧
      ((ts ≠ [] ∧ ts.length ≤ LEAF_MAX) → ∀ b ∈ mergeBatch blob batch, ∃ t, GoodV b t) := by
  obtain ⟨hnone, hsome⟩ := added_valid hv hsb
  unfold mergeBatch
  cases ha : added blob batch with
  | none =>
    have hc : ¬ Changed true ts batch := hnone.1 ha
    have hb : ∀ e ∈ batch, e ∈ ts := by
      intro e he; exact Classical.byContradiction fun hn => hc ⟨e, he, hn⟩
    refine ⟨ts, ⟨hv.ss, fun x => ?_⟩, by simp [hv.entries], ?_, ?_⟩
    · simp only [↓reduceIte]
      constructor
      · exact Or.inl
      · rintro (h | h)
        · exact h
        · exact hb x h
    · intro b hb'
      simp only [Option.getD_none, List.mem_singleton] at hb'
      subst hb'
      exact ⟨ts, hv⟩
    · intro hg b hb'
      simp only [Option.getD_none, List.mem_singleton] at hb'
      subst hb'
      exact ⟨ts, hv, hg.1, hg.2⟩
  | some ps =>
    obtain ⟨R, hM, he, hg⟩ := hsome ps ha
    refine ⟨R, hM, by simpa using he, ?_, ?_⟩
    · intro b hb'
      simp only [Option.getD_some] at hb'
      obtain ⟨t, ht⟩ := hg b hb'
      exact ⟨t, ht.1⟩
    · intro _ b hb'
      simp only [Option.getD_some] at hb'
      exact hg b hb'

/-- **`remove_batch`, the page `Valid`**: the page without the batch (the page itself if none of it is
    there). -/
theorem removeBatch_valid {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup} (hsb : SB batch) :
    ∃ R, IsMerge false ts batch R ∧ Valid (removeBatch blob batch) R := by
  obtain ⟨hnone, hsome⟩ := removed_valid hv hsb
  unfold removeBatch
  cases hr : removed blob batch with
  | none =>
    have hc : ¬ Changed false ts batch := hnone.1 hr
    have hb : ∀ e ∈ batch, e ∉ ts := by
      intro e he hin; exact hc ⟨e, he, hin⟩
    refine ⟨ts, ⟨hv.ss, fun x => ?_⟩, hv⟩
    simp only [Bool.false_eq_true, ↓reduceIte]
    constructor
    · intro h; exact ⟨h, fun hx => hb x hx h⟩
    · exact fun h => h.1
  | some p =>
    obtain ⟨R, hM, hp⟩ := hsome p hr
    exact ⟨R, hM, hp⟩

/-! ## `combine` -/

/-- **`combine`, every page `Valid`**: the two sibling pages' tuples, in order, as one page, or as two
    non-empty pages within `LEAF_MAX` with the second's first tuple as separator; every page written is
    `Valid`, and a pair left as it was keeps the siblings' own `Valid`ity. -/
theorem combine_valid {a b : List Nat} {ta tb : List Tup} (ha : Valid a ta) (hb : Valid b tb)
    (hab : SS (ta ++ tb)) (hla : ta.length ≤ LEAF_MAX) (hlb : tb.length ≤ LEAF_MAX) :
    (∀ p, combine a b = .one p → Valid p (ta ++ tb) ∧ (ta ++ tb ≠ [] → GoodV p (ta ++ tb))) ∧
    (∀ p sep q, combine a b = .two p sep q → ∃ t1 t2, GoodV p t1 ∧ GoodV q t2 ∧ t1 ++ t2 = ta ++ tb ∧
      ∃ x xs, t2 = x :: xs ∧ sep = x) := by
  have hflat : flat (concatGroups (decode a) (decode b)) = ta ++ tb := by
    rw [flat_concatGroups, entries_decode, entries_decode, ha.entries, hb.entries]
  have htot : tot (concatGroups (decode a) (decode b)) < 65536 := by
    rw [← flat_length, hflat]; simp only [List.length_append]; unfold LEAF_MAX at hla hlb; omega
  have hone := pgk_encode (gs := concatGroups (decode a) (decode b)) (by rw [hflat]; exact hab) htot
  rw [hflat] at hone
  have hcb := count_valid hb
  have hca := count_valid ha
  have hcnt := pg_count hone.pg
  unfold combine
  by_cases hb0 : count b = 0
  · have htb : tb = [] := List.eq_nil_of_length_eq_zero (by rw [← hcb]; exact hb0)
    subst htb
    refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
    · simp only [hb0, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp; simp only [List.append_nil]; exact ⟨ha, fun h => ⟨ha, h, hla⟩⟩
    · simp [hb0] at hp
  by_cases ha0 : count a = 0
  · have hta : ta = [] := List.eq_nil_of_length_eq_zero (by rw [← hca]; exact ha0)
    subst hta
    refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
    · simp only [hb0, ha0, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp; simp only [List.nil_append]; exact ⟨hb, fun h => ⟨hb, h, hlb⟩⟩
    · simp [hb0, ha0] at hp
  have hna : ta ≠ [] := by intro e; rw [e] at hca; exact ha0 (by simpa using hca)
  have hnb : tb ≠ [] := by intro e; rw [e] at hcb; exact hb0 (by simpa using hcb)
  have hlen2 : 2 ≤ (ta ++ tb).length := by
    simp only [List.length_append]
    have : 0 < ta.length := List.length_pos_iff.2 hna
    have : 0 < tb.length := List.length_pos_iff.2 hnb
    omega
  simp only [hb0, ha0, ↓reduceIte]
  refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
  · by_cases hc : fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
    · simp only [hc, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp
      refine ⟨hone.valid hab, fun _ => ⟨hone.valid hab, by intro e; rw [e] at hlen2; simp at hlen2, ?_⟩⟩
      rcases hc with hc | hc
      · simp only [fits, decide_eq_true_eq] at hc
        rw [← hcnt]; exact hc.1
      · omega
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
        exact ⟨ta, tb, ⟨ha, hna, hla⟩, ⟨hb, hnb, hlb⟩, rfl, by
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
        have pl := pgk_encode (gs := l) hl (by rw [← flat_length]; simp only [List.length_append] at hll; unfold LEAF_MAX at hla hlb; omega)
        have pr := pgk_encode (gs := r) hr' (by rw [← flat_length]; simp only [List.length_append] at hrl; unfold LEAF_MAX at hla hlb; omega)
        have cl := pg_count pl.pg
        have cr := pg_count pr.pg
        simp only [fits, decide_eq_true_eq] at hf1 hf2
        refine ⟨flat l, flat r, ⟨by rw [← hp1]; exact pl.valid hl, hne1, by rw [← cl]; exact hf1.1⟩,
          ⟨by rw [← hp3]; exact pr.valid hr', hne2, by rw [← cr]; exact hf2.1⟩, hs1, ?_⟩
        obtain ⟨x, xs, hx⟩ := List.exists_cons_of_ne_nil hne2
        refine ⟨x, xs, hx, ?_⟩
        rw [← hp2]
        exact min_valid (b := encode r) (t := x) (ts := xs) (by rw [← hx]; exact pr.pg)

/-! ## `build` -/

theorem pkK_rdy_after {pk : PK} {em : List Tup} {k : Bytes} {d : Nat} (h : pkOpnK pk em k d) {k' : Bytes}
    {d' : Nat} (hlt : TupLt (k, d) (k', d')) : pk.page.Rdy k' := by
  rcases hlt with h1 | ⟨h1, _⟩
  · exact PW.rdy_mono (pkK_rdy_of_opn h) h1
  · simp only at h1; rw [← h1]; exact pkK_rdy_of_opn h

/-- The loop of `Page::build`, on a sorted batch that may repeat tuples: it writes each distinct tuple once. -/
theorem buildLoopK_spec : ∀ (ts : List Tup) (last : Option Tup) (pk : PK) (pre : List Tup),
    pkRelK pk pre → SS pre → pre.getLast? = last → SB (pre ++ ts) →
    (∀ k d, (∀ y ∈ pre, TupLt y (k, d)) → pk.page.Rdy k) →
    ∃ pk' pre', buildLoop ts last pk = pk' ∧ pkRelK pk' pre' ∧ SS pre' ∧ ∀ x, x ∈ pre' ↔ x ∈ pre ++ ts := by
  intro ts
  induction ts with
  | nil => intro last pk pre h hs _ _ _; exact ⟨pk, pre, by simp [buildLoop], h, hs, by simp⟩
  | cons t ts ih =>
    intro last pk pre h hss hlast hsb hrdy
    have hcross : ∀ y ∈ pre, TupLe y t := fun y hy =>
      (List.pairwise_append.1 hsb).2.2 y hy t (by simp)
    by_cases hlt : last = some t
    · subst hlt
      have hlast' := hlast
      rw [List.getLast?_eq_some_iff] at hlast'
      obtain ⟨ys, hys⟩ := hlast'
      have hmem : t ∈ pre := by rw [hys]; simp
      simp only [buildLoop, ↓reduceIte]
      have hsb' : SB (pre ++ ts) := List.Pairwise.sublist (by simp) hsb
      obtain ⟨pk', pre', hb, hr, hs, hm⟩ := ih (some t) pk pre h hss hlast hsb' hrdy
      refine ⟨pk', pre', hb, hr, hs, fun x => ?_⟩
      rw [hm]
      simp only [List.mem_append, List.mem_cons]
      constructor
      · rintro (h | h)
        · exact Or.inl h
        · exact Or.inr (Or.inr h)
      · rintro (h | h | h)
        · exact Or.inl h
        · exact Or.inl (h ▸ hmem)
        · exact Or.inr h
    · have hlt' : ∀ y ∈ pre, TupLt y t := by
        intro y hy
        rcases List.eq_nil_or_concat pre with e | ⟨L, x, e⟩
        · rw [e] at hy; simp at hy
        · rw [e, List.concat_eq_append] at hy hlast hss hcross
          have hxt : TupLt x t := by
            rcases hcross x (by simp) with e' | e'
            · exfalso; apply hlt; rw [← hlast]; simp [e']
            · exact e'
          rcases List.mem_append.1 hy with hy | hy
          · have := (List.pairwise_append.1 hss).2.2 y hy x (by simp)
            exact TupLt_trans this hxt
          · simp only [List.mem_singleton] at hy; subst hy; exact hxt
      simp only [buildLoop, hlt, ↓reduceIte]
      have h1 := pk_tupleK h t.1 t.2 (hrdy t.1 t.2 hlt') (fun x hx => LeK_of_lt (hlt' x hx))
      have hss' : SS (pre ++ [t]) := by
        unfold SS
        rw [List.pairwise_append]
        refine ⟨hss, List.pairwise_singleton _ _, fun a ha b hb => ?_⟩
        simp only [List.mem_singleton] at hb; subst hb; exact hlt' a ha
      obtain ⟨pk', pre', hb, hr, hs, hm⟩ := ih (some t) (pk.tuple t.1 t.2) (pre ++ [t]) (pkK_rel_of_opn h1) hss'
        (by simp) (by simpa using hsb) (by
          intro k d hall
          exact pkK_rdy_after h1 (hall t (by simp)))
      refine ⟨pk', pre', hb, hr, hs, fun x => ?_⟩
      rw [hm]
      simp only [List.append_assoc, List.singleton_append]

/-- `build` on a sorted batch with repeats: the pages hold exactly the distinct tuples, in order, each
    `Valid`, non-empty and within `LEAF_MAX`. -/
theorem build_valid_sb {ts : List Tup} (hsb : SB ts) :
    ∃ R, (SS R ∧ ∀ x, x ∈ R ↔ x ∈ ts) ∧ (build ts).flatMap entries = R ∧ ∀ b ∈ build ts, ∃ t, GoodV b t := by
  obtain ⟨pk', pre', hb, hr, hs, hm⟩ := buildLoopK_spec ts none {} [] pkK_empty List.Pairwise.nil rfl
    (by simpa using hsb) (fun _ _ _ => Or.inl rfl)
  unfold build
  rw [hb]
  obtain ⟨h1, h2⟩ := pk_finish_valid hr hs
  exact ⟨pre', ⟨hs, by simpa using hm⟩, h1, h2⟩

/-- **`build` on sorted distinct tuples, every page `Valid`**. -/
theorem build_valid {ts : List Tup} (hss : SS ts) :
    (build ts).flatMap entries = ts ∧ ∀ b ∈ build ts, ∃ t, GoodV b t := by
  obtain ⟨R, ⟨hR, hm⟩, h1, h2⟩ := build_valid_sb (ts := ts) (List.Pairwise.imp (fun h => Or.inr h) hss)
  have : R = ts := ss_ext hR hss hm
  subst this
  exact ⟨h1, h2⟩

end StrLeaf
