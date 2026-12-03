import FalkorCowBTree.StrTreeInv

/-!
# The single remove of the string tree preserves the invariant (`Node::remove_one`, `PageTree::remove`)
-/

namespace StrTree
open StrLeaf

/-! ## Page facts -/

theorem valid_nil_eq {b : List Nat} (hv : Valid b []) : b = [] := by
  obtain ⟨gs, hw, _, _, rfl, hf⟩ := hv
  by_cases hg : gs = []
  · subst hg; simp [encodePage]
  · exfalso
    obtain ⟨g, gs', rfl⟩ := List.exists_cons_of_ne_nil hg
    have hd := (hw.2 g (by simp)).1
    obtain ⟨d, ds, hds⟩ := List.exists_cons_of_ne_nil hd
    simp [flat, hds] at hf

/-- An emptied page is under-full (so `remove_one` flags it and the parent repairs it). -/
theorem isUnderfull_nil {b : List Nat} (hv : Valid b []) : isUnderfull b = true := by
  have := isUnderfull_valid hv.pg
  rw [this, valid_nil_eq hv]
  simp [LEAF_MIN, LEAF_MAX, LEAF_MIN_BYTES, LEAF_BYTES]

/-- **`combine` of two pages, every page `Valid` and non-empty**, when the pair is not both empty and the
    join is not an over-budget unsplittable page (`hreg`; for a pair of non-empty pages `combine_valid`
    needs no such hypothesis). -/
theorem combine_good {a b : List Nat} {ta tb : List Tup} (ha : Valid a ta) (hb : Valid b tb)
    (hab : SS (ta ++ tb)) (hla : ta.length ≤ LEAF_MAX) (hlb : tb.length ≤ LEAF_MAX)
    (hne : ta ++ tb ≠ [])
    (hreg : ¬ (fits (encode (concatGroups (decode a) (decode b))) = true ∨
                count (encode (concatGroups (decode a) (decode b))) < 2) →
            balancedSplit (concatGroups (decode a) (decode b)) ≠ none) :
    (∀ p, combine a b = .one p → GoodV p (ta ++ tb)) ∧
    (∀ p sep q, combine a b = .two p sep q → ∃ t1 t2, GoodV p t1 ∧ GoodV q t2 ∧ t1 ++ t2 = ta ++ tb ∧
      ∃ x xs, t2 = x :: xs ∧ sep = x) := by
  have hflat : flat (concatGroups (decode a) (decode b)) = ta ++ tb := by
    rw [flat_concatGroups, entries_decode, entries_decode, ha.entries, hb.entries]
  have htot : tot (concatGroups (decode a) (decode b)) < 65536 := by
    rw [← flat_length, hflat]; simp only [List.length_append]; unfold LEAF_MAX at hla hlb; omega
  have hone := pgk_encode (gs := concatGroups (decode a) (decode b)) (by rw [hflat]; exact hab) htot
  rw [hflat] at hone
  have hcnt := pg_count hone.pg
  unfold combine
  refine ⟨fun p hp => ?_, fun p sep q hp => ?_⟩
  · by_cases hc : fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
    · simp only [hc, ↓reduceIte, PCombined.one.injEq] at hp
      subst hp
      refine ⟨hone.valid hab, hne, ?_⟩
      rcases hc with hc | hc
      · simp only [fits, decide_eq_true_eq] at hc
        rw [← hcnt]; exact hc.1
      · unfold LEAF_MAX; omega
    · simp only [hc, ↓reduceIte] at hp
      cases hbs : balancedSplit (concatGroups (decode a) (decode b)) with
      | none => exact absurd hbs (hreg hc)
      | some lr => obtain ⟨l, r⟩ := lr; simp [hbs] at hp
  · by_cases hc : fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
    · simp [hc] at hp
    · simp only [hc, ↓reduceIte] at hp
      cases hbs : balancedSplit (concatGroups (decode a) (decode b)) with
      | none => exact absurd hbs (hreg hc)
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


/-! ## The shapes `remove` works with -/

/-- Every branch has at least two children (a leaf is a leaf): a branch with one child is only ever the
    transient result of a merge, which the parent immediately repairs. -/
def Fan2 : Nat → SNode → Prop
  | 0, .leaf _ => True
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => 2 ≤ cs.length ∧ ∀ c ∈ cs, Fan2 h c

/-- A **weak** node: what `remove_one` hands up when it flags under-flow. A leaf may be anything (even
    empty); a branch has at least one child, each a full node (no empty leaf, every branch fan-out >= 2). -/
def Wk : Nat → SNode → Prop
  | 0, .leaf _ => True
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => cs ≠ [] ∧ ∀ c ∈ cs, NE h c ∧ Fan2 h c

/-- `Page::combine` of `a` with an emptied page and `a` itself alone needs `balanced_split` to find a split
    when the join is over budget (`combine_good`): this is that hypothesis for the pair `(a, empty)`
    and `(empty, a)`, which is where `combine_with_sibling` meets an emptied leaf. It holds of every page
    the writer produces (a page of two or more tuples fits its byte budget, or splits); it is the one
    reachability fact about pages that `TInvL` does not carry. -/
def HC (a b : List Nat) : Prop :=
  ¬ (fits (encode (concatGroups (decode a) (decode b))) = true ∨
      count (encode (concatGroups (decode a) (decode b))) < 2) →
    balancedSplit (concatGroups (decode a) (decode b)) ≠ none

/-- A page that can be paired with an emptied sibling (either side). -/
def Reg (b : List Nat) : Prop := HC [] b ∧ HC b []

/-- Every leaf page of a node is `Reg`. -/
def RegT : Nat → SNode → Prop
  | 0, .leaf b => Reg b
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => ∀ c ∈ cs, RegT h c

theorem ss_length_le {R ts : List Tup} (hs : SS R) (hsub : ∀ y ∈ R, y ∈ ts) : R.length ≤ ts.length := by
  have hnd : R.Nodup := List.Pairwise.imp (fun {a b} (h : TupLt a b) (e : a = b) => TupLt_irrefl a (e ▸ h)) hs
  exact List.Nodup.length_le_of_subset hnd hsub

/-- `Node::remove_one`'s outcome. The result is a weak node, full whenever the flag is clear. -/
def RmPost (h : Nat) (lo hi : Option Tup) (n : SNode) (x : Tup) : Option (SNode × Bool) → Prop
  | none => x ∉ toList h n
  | some (n', u) => x ∈ toList h n ∧ QT h lo hi n' ∧ LeafOK h n' ∧ Wk h n' ∧
      (u = false → NE h n' ∧ Fan2 h n') ∧ (∀ t, t ∈ toList h n' ↔ t ∈ toList h n ∧ t ≠ x)

/-- The leaf case of `Node::remove_one`. -/
theorem removeOne_leaf (B : Nat) (b : List Nat) (lo hi : Option Tup) (k : Bytes) (d : Nat)
    (hq : QT 0 lo hi (.leaf b)) (hL : LeafOK 0 (.leaf b)) :
    RmPost 0 lo hi (.leaf b) (k, d) (removeOne B 0 (.leaf b) k d) := by
  obtain ⟨hq1, hq2⟩ := hq
  obtain ⟨⟨ts, hv⟩, hdocs⟩ := hq1
  have he : entries b = ts := hv.entries
  have hL' : ts.length ≤ LEAF_MAX := by have : (entries b).length ≤ LEAF_MAX := hL; rwa [he] at this
  obtain ⟨hnone, hsome⟩ := remove_valid hv k d
  simp only [removeOne]
  cases hp : removeP b k d with
  | none =>
    simp only [RmPost, toList_leaf, he]
    exact hnone.1 hp
  | some r =>
    obtain ⟨p, u⟩ := r
    have hmem : (k, d) ∈ ts := Classical.byContradiction fun hc => by
      have := hnone.2 hc; rw [hp] at this; simp at this
    obtain ⟨R, ⟨hRss, hRm⟩, hpR, hu⟩ := hsome p u hp
    have hm : ∀ y, y ∈ R ↔ y ∈ ts ∧ y ≠ (k, d) := fun y => by simpa using hRm y
    have hpe : entries p = R := hpR.entries
    simp only [RmPost, toList_leaf, he, hpe]
    refine ⟨hmem, ?_, ?_, trivial, ?_, fun t => (hm t).trans (by rfl)⟩
    · refine qt_leaf.2 ⟨⟨⟨R, hpR⟩, fun y hy => ?_⟩, fun y hy => ?_⟩
      · rw [hpe] at hy; exact hdocs y (by rw [he]; exact ((hm y).1 hy).1)
      · rw [hpe] at hy; exact hq2 y (by rw [toList_leaf, he]; exact ((hm y).1 hy).1)
    · show (entries p).length ≤ LEAF_MAX
      rw [hpe]; exact Nat.le_trans (ss_length_le hRss (fun y hy => ((hm y).1 hy).1)) hL'
    · intro hu0
      refine ⟨?_, trivial⟩
      show entries p ≠ []
      rw [hpe]
      intro hR0
      rw [hR0] at hpR
      have := isUnderfull_nil hpR
      rw [← hu, hu0] at this
      simp at this


/-! ## A bounded branch is a bounded chain -/

theorem sep_bounds {P : SNode → Prop} {tl : SNode → List Tup} (lo hi : Option Tup) :
    ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs → (∀ c ∈ cs, tl c ≠ []) →
    (∀ t ∈ (cs.map tl).flatten, InB lo hi t) → ∀ s ∈ seps, LtB lo s ∧ HiOk hi s
  | [], [_], _, _, _, s, hs => by simp at hs
  | [], [], h, _, _, _, _ => by simp [ChainOf] at h
  | [], _ :: _ :: _, h, _, _, _, _ => by simp [ChainOf] at h
  | _ :: _, [], h, _, _, _, _ => by simp [ChainOf] at h
  | s :: ss, c :: cs, h, hne, hin, s', hs' => by
    obtain ⟨_, h2, h3, h4⟩ := h
    rcases List.mem_cons.1 hs' with rfl | hs'
    · obtain ⟨t, ht⟩ := List.exists_mem_of_ne_nil _ (hne c (by simp))
      have hlen := chain_len h4
      obtain ⟨c2, rest, hcs⟩ : ∃ c2 rest, cs = c2 :: rest := by
        cases cs with
        | nil => simp at hlen
        | cons c2 rest => exact ⟨c2, rest, rfl⟩
      subst hcs
      obtain ⟨u, hu⟩ := List.exists_mem_of_ne_nil _ (hne c2 (by simp))
      have hin1 := hin t (by simp [ht])
      have hin2 := hin u (by simp [hu])
      refine ⟨fun l hl => ?_, fun v hv => ?_⟩
      · exact TupLt_of_le_lt ((tupLe_iff l t).2 (hin1.1 l hl)) (h2 t ht)
      · have hnl : ¬ TupLt u s' := h3 u (by simp [hu])
        exact TupLt_of_le_lt ((tupLe_iff s' u).2 hnl) (hin2.2 v hv)
    · exact sep_bounds lo hi h4 (fun c hc => hne c (List.mem_cons_of_mem _ hc))
        (fun t ht => hin t (by simp at ht ⊢; exact Or.inr ht)) s' hs'

/-- A good branch with no empty leaf, whose tuples lie in `[lo, hi)`, is a chain over `[lo, hi)`. -/
theorem qt_chain {h : Nat} {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (hq : QT (h + 1) lo hi (.branch seps cs)) (hn : NE (h + 1) (.branch seps cs)) :
    ChainK (QT h) lo hi seps cs := by
  unfold QT
  rw [chainK_iff_chainOf]
  obtain ⟨hq1, hq2⟩ := hq
  obtain ⟨hss, hch⟩ := hq1
  have hne : ∀ c ∈ cs, toList h c ≠ [] := fun c hc => NE_toList_ne h c (hn.2 c hc)
  have hin : ∀ t ∈ (cs.map (toList h)).flatten, InB lo hi t := fun t ht => hq2 t (by simpa [toList] using ht)
  exact ⟨hss, hch, sep_bounds lo hi hch hne hin, hin⟩


/-! ## `Node::combine` -/

/-- What `Node::combine` of a left node `A` and right node `Bn` yields, for the bounds `[m1, m2)` they
    jointly cover: one good node holding both, or two good nodes in a chain, with no empty leaf and every
    branch fan-out >= 2. -/
def CombPost (h : Nat) (m1 m2 : Option Tup) (A Bn : SNode) : PCombined SNode Tup → Prop
  | .one m => QT h m1 m2 m ∧ NE h m ∧ Fan2 h m ∧ LeafOK h m ∧ toList h m = toList h A ++ toList h Bn
  | .two l s r => ChainK (QT h) m1 m2 [s] [l, r] ∧ (NE h l ∧ Fan2 h l ∧ LeafOK h l) ∧
      (NE h r ∧ Fan2 h r ∧ LeafOK h r) ∧ toList h l ++ toList h r = toList h A ++ toList h Bn

theorem qt0_of_good {p : List Nat} {T : List Tup} {lo hi : Option Tup} (hg : GoodV p T)
    (hd : ∀ t ∈ T, t.2 < W64) (hin : ∀ t ∈ T, InB lo hi t) :
    QT 0 lo hi (.leaf p) ∧ NE 0 (.leaf p) ∧ Fan2 0 (.leaf p) ∧ LeafOK 0 (.leaf p) := by
  have he : entries p = T := hg.1.entries
  refine ⟨qt_leaf.2 ⟨⟨⟨T, hg.1⟩, fun t ht => hd t (by rwa [he] at ht)⟩, fun t ht => hin t (by rwa [he] at ht)⟩,
    ?_, trivial, ?_⟩
  · show entries p ≠ []
    rw [he]; exact hg.2.1
  · show (entries p).length ≤ LEAF_MAX
    rw [he]; exact hg.2.2

/-- The leaf case of `Node::combine`. -/
theorem nodeCombine_leaf (B : Nat) (a b : List Nat) (sep : Tup) (m1 m2 : Option Tup)
    (hA : QT 0 m1 (some sep) (.leaf a)) (hB : QT 0 (some sep) m2 (.leaf b))
    (hl : LtB m1 sep) (hh : HiOk m2 sep)
    (lA : LeafOK 0 (.leaf a)) (lB : LeafOK 0 (.leaf b))
    (ha0 : entries a = [] → entries b ≠ [] ∧ Reg b) (hb0 : entries b = [] → entries a ≠ [] ∧ Reg a) :
    CombPost 0 m1 m2 (.leaf a) (.leaf b) (nodeCombine B (.leaf a) sep (.leaf b)) := by
  obtain ⟨⟨⟨ta, hva⟩, hda⟩, hqa⟩ := hA
  obtain ⟨⟨⟨tb, hvb⟩, hdb⟩, hqb⟩ := hB
  have hea : entries a = ta := hva.entries
  have heb : entries b = tb := hvb.entries
  have hla : ta.length ≤ LEAF_MAX := by have : (entries a).length ≤ LEAF_MAX := lA; rwa [hea] at this
  have hlb : tb.length ≤ LEAF_MAX := by have : (entries b).length ≤ LEAF_MAX := lB; rwa [heb] at this
  have hqa' : ∀ t ∈ ta, InB m1 (some sep) t := fun t ht => hqa t (by simp [toList_leaf, hea, ht])
  have hqb' : ∀ t ∈ tb, InB (some sep) m2 t := fun t ht => hqb t (by simp [toList_leaf, heb, ht])
  have hda' : ∀ t ∈ ta, t.2 < W64 := fun t ht => hda t (by rw [hea]; exact ht)
  have hdb' : ∀ t ∈ tb, t.2 < W64 := fun t ht => hdb t (by rw [heb]; exact ht)
  have hab : SS (ta ++ tb) := by
    refine List.pairwise_append.2 ⟨hva.ss, hvb.ss, fun x hx y hy => ?_⟩
    exact TupLt_of_lt_notLt (HiOk_some.1 (hqa' x hx).2) (LoOk_some.1 (hqb' y hy).1)
  have hall : ∀ t ∈ ta ++ tb, InB m1 m2 t ∧ t.2 < W64 := by
    intro t ht
    rcases List.mem_append.1 ht with ht | ht
    · refine ⟨⟨(hqa' t ht).1, fun u hu => TupLt_trans (HiOk_some.1 (hqa' t ht).2) (hh u hu)⟩, hda' t ht⟩
    · refine ⟨⟨fun l hlm hlt => LoOk_some.1 (hqb' t ht).1 (TupLt_trans hlt (hl l hlm)), (hqb' t ht).2⟩, hdb' t ht⟩
  have hcomb : (∀ p, combine a b = .one p → GoodV p (ta ++ tb)) ∧
      (∀ p s q, combine a b = .two p s q → ∃ t1 t2, GoodV p t1 ∧ GoodV q t2 ∧ t1 ++ t2 = ta ++ tb ∧
        ∃ x xs, t2 = x :: xs ∧ s = x) := by
    by_cases hne : ta ≠ [] ∧ tb ≠ []
    · exact combine_valid hva hvb hab hla hlb hne.1 hne.2
    · refine combine_good hva hvb hab hla hlb ?_ ?_
      · intro h0
        by_cases h1' : ta = []
        · rw [h1'] at hea
          exact (ha0 hea).1 (by rw [heb]; simpa [h1'] using h0)
        · have h2' : tb = [] := by
            exact Classical.byContradiction fun hc => hne ⟨h1', hc⟩
          rw [h2'] at heb
          exact (hb0 heb).1 (by rw [hea]; simpa [h2'] using h0)
      · by_cases h1' : ta = []
        · have ha' : a = [] := valid_nil_eq (h1' ▸ hva)
          subst ha'
          rw [h1'] at hea
          exact (ha0 hea).2.1
        · have h2' : tb = [] := by
            exact Classical.byContradiction fun hc => hne ⟨h1', hc⟩
          have hb' : b = [] := valid_nil_eq (h2' ▸ hvb)
          subst hb'
          rw [h2'] at heb
          exact (hb0 heb).2.2
  simp only [nodeCombine]
  cases hc : combine a b with
  | one p =>
    simp only [PCombined.map_one, CombPost]
    have hg := hcomb.1 p hc
    obtain ⟨q1, q2, q3, q4⟩ := qt0_of_good hg (fun t ht => (hall t ht).2) (fun t ht => (hall t ht).1)
    refine ⟨q1, q2, q3, q4, ?_⟩
    simp [toList_leaf, hg.1.entries, hea, heb]
  | two p s q =>
    simp only [PCombined.map_two, CombPost]
    obtain ⟨t1, t2, g1, g2, hcat, x, xs, ht2, hs⟩ := hcomb.2 p s q hc
    rw [hs]
    have hsorted : SS (t1 ++ x :: xs) := by rw [← ht2, hcat]; exact hab
    obtain ⟨_, hs2, hs3⟩ := List.pairwise_append.1 hsorted
    have hs2' := List.pairwise_cons.1 hs2
    have h1all : ∀ t ∈ t1, InB m1 m2 t ∧ t.2 < W64 := fun t ht => hall t (by rw [← hcat]; simp [ht])
    have h2all : ∀ t ∈ t2, InB m1 m2 t ∧ t.2 < W64 := fun t ht => hall t (by rw [← hcat]; simp [ht])
    have hltx : ∀ t ∈ t1, TupLt t x := fun t ht => hs3 t ht x (by simp)
    obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ g1.2.1
    have hxall : InB m1 m2 x := (h2all x (by rw [ht2]; simp)).1
    obtain ⟨q1, q2, q3, q4⟩ := qt0_of_good g1 (fun t ht => (h1all t ht).2)
      (fun t ht => ⟨(h1all t ht).1.1, HiOk_some.2 (hltx t ht)⟩)
    obtain ⟨r1, r2, r3, r4⟩ := qt0_of_good g2 (fun t ht => (h2all t ht).2)
      (fun t ht => ⟨LoOk_some.2 (by
        rw [ht2] at ht
        rcases List.mem_cons.1 ht with rfl | ht
        · exact TupLt_irrefl _
        · exact TupLt_asymm' (hs2'.1 t ht)), (h2all t ht).1.2⟩)
    refine ⟨⟨fun l hlm => ?_, hxall.2, q1, r1⟩, ⟨q2, q3, q4⟩, ⟨r2, r3, r4⟩, ?_⟩
    · exact TupLt_of_le_lt ((tupLe_iff l y).2 ((h1all y hy).1.1 l hlm)) (hltx y hy)
    · simp only [toList_leaf, g1.1.entries, g2.1.entries]
      rw [hcat, hea, heb]


/-- The branch case of `Node::combine`: the children and separators are joined (the parent separator `sep`
    becomes an internal one) and, when more than `BRANCH_MAX`, cut at the midpoint. -/
theorem nodeCombine_branch (B : Nat) (hB : 4 ≤ B) (h : Nat) (s1 s2 : List Tup) (c1 c2 : List SNode)
    (sep : Tup) (m1 m2 : Option Tup)
    (hA : QT (h + 1) m1 (some sep) (.branch s1 c1)) (hB' : QT (h + 1) (some sep) m2 (.branch s2 c2))
    (hl : LtB m1 sep) (hh : HiOk m2 sep)
    (wA : Wk (h + 1) (.branch s1 c1)) (wB : Wk (h + 1) (.branch s2 c2))
    (lA : LeafOK (h + 1) (.branch s1 c1)) (lB : LeafOK (h + 1) (.branch s2 c2)) :
    CombPost (h + 1) m1 m2 (.branch s1 c1) (.branch s2 c2) (nodeCombine B (.branch s1 c1) sep (.branch s2 c2)) := by
  have neA : NE (h + 1) (.branch s1 c1) := ⟨wA.1, fun c hc => (wA.2 c hc).1⟩
  have neB : NE (h + 1) (.branch s2 c2) := ⟨wB.1, fun c hc => (wB.2 c hc).1⟩
  have chA := qt_chain hA neA
  have chB := qt_chain hB' neB
  have hlen := chainK_len chA
  have hc := (chainK_append_iff (Q := QT h) hlen).2 ⟨chA, chB, hl, hh⟩
  have hne1 : c1 ≠ [] := wA.1
  have hne2 : c2 ≠ [] := wB.1
  have hl1 : 0 < c1.length := List.length_pos_iff.2 hne1
  have hl2 : 0 < c2.length := List.length_pos_iff.2 hne2
  have allNE : ∀ c ∈ c1 ++ c2, NE h c ∧ Fan2 h c := fun c hc' => by
    rcases List.mem_append.1 hc' with h1 | h1
    · exact wA.2 c h1
    · exact wB.2 c h1
  have allL : ∀ c ∈ c1 ++ c2, LeafOK h c := fun c hc' => by
    rcases List.mem_append.1 hc' with h1 | h1
    · exact lA c h1
    · exact lB c h1
  have htl : (((c1 ++ c2).map (toList h)).flatten) = toList (h + 1) (.branch s1 c1) ++ toList (h + 1) (.branch s2 c2) := by
    simp [toList_branch]
  simp only [nodeCombine]
  by_cases hle : (c1 ++ c2).length ≤ B
  · simp only [hle, if_true, CombPost]
    refine ⟨qt_branch hc, ⟨fun he => hne1 (List.append_eq_nil_iff.1 he).1, fun c hc' => (allNE c hc').1⟩,
      ⟨by simp only [List.length_append]; omega, fun c hc' => (allNE c hc').2⟩, fun c hc' => allL c hc', ?_⟩
    rw [toList_branch]; exact htl
  · simp only [hle, if_false, CombPost]
    have hgt : B < (c1 ++ c2).length := by omega
    obtain ⟨L, R, hLt, hHi⟩ := chainK_split hc ((c1 ++ c2).length / 2) (by omega) (by omega)
    refine ⟨⟨hLt, hHi, qt_branch L, qt_branch R⟩, ⟨⟨?_, fun c hc' => (allNE c (List.mem_of_mem_take hc')).1⟩,
      ⟨?_, fun c hc' => (allNE c (List.mem_of_mem_take hc')).2⟩, fun c hc' => allL c (List.mem_of_mem_take hc')⟩,
      ⟨⟨?_, fun c hc' => (allNE c (List.mem_of_mem_drop hc')).1⟩,
      ⟨?_, fun c hc' => (allNE c (List.mem_of_mem_drop hc')).2⟩, fun c hc' => allL c (List.mem_of_mem_drop hc')⟩, ?_⟩
    · intro he
      have := congrArg List.length he
      simp only [List.length_take, List.length_nil] at this; omega
    · simp only [List.length_take]; omega
    · intro he
      have := congrArg List.length he
      simp only [List.length_drop, List.length_nil] at this; omega
    · simp only [List.length_drop]; omega
    · rw [toList_branch, toList_branch, ← htl, ← List.flatten_append, ← List.map_append, List.take_append_drop]

/-- **`Node::combine`**: the pair of weak siblings, `A` in `[m1, sep)` and `Bn` in `[sep, m2)`, become one
    or two good nodes over `[m1, m2)` holding the same tuples, with no empty leaf. For a pair of leaves
    that is `Page::combine` (`combine_valid`, or `combine_good` when one is emptied). -/
theorem nodeCombine_spec (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (A Bn : SNode) (sep : Tup) (m1 m2 : Option Tup),
    QT h m1 (some sep) A → QT h (some sep) m2 Bn → LtB m1 sep → HiOk m2 sep → Wk h A → Wk h Bn →
    LeafOK h A → LeafOK h Bn →
    (∀ a b, A = .leaf a → Bn = .leaf b → (entries a = [] → entries b ≠ [] ∧ Reg b) ∧
      (entries b = [] → entries a ≠ [] ∧ Reg a)) →
    CombPost h m1 m2 A Bn (nodeCombine B A sep Bn)
  | 0, .leaf a, .leaf b, sep, m1, m2, hA, hB', hl, hh, _, _, lA, lB, hp =>
    nodeCombine_leaf B a b sep m1 m2 hA hB' hl hh lA lB (hp a b rfl rfl).1 (hp a b rfl rfl).2
  | 0, .leaf _, .branch _ _, _, _, _, _, _, _, _, _, wB, _, _, _ => absurd wB (by simp [Wk])
  | 0, .branch _ _, _, _, _, _, _, _, _, _, wA, _, _, _, _ => absurd wA (by simp [Wk])
  | h + 1, .leaf _, _, _, _, _, _, _, _, _, wA, _, _, _, _ => absurd wA (by simp [Wk])
  | h + 1, .branch _ _, .leaf _, _, _, _, _, _, _, _, _, wB, _, _, _ => absurd wB (by simp [Wk])
  | h + 1, .branch s1 c1, .branch s2 c2, sep, m1, m2, hA, hB', hl, hh, wA, wB, lA, lB, _ =>
    nodeCombine_branch B hB h s1 s2 c1 c2 sep m1 m2 hA hB' hl hh wA wB lA lB

/-! ## List surgery of `combine_with_sibling` -/

theorem wk_of_nd : ∀ (h : Nat) (c : SNode), NE h c → Fan2 h c → Wk h c
  | 0, .leaf _, _, _ => trivial
  | 0, .branch _ _, hn, _ => absurd hn (by simp [NE])
  | _ + 1, .leaf _, hn, _ => absurd hn (by simp [NE])
  | _ + 1, .branch _ _, hn, hf => ⟨hn.1, fun c hc => ⟨hn.2 c hc, hf.2 c hc⟩⟩

theorem delAt_eq {α} (l : List α) (i : Nat) : delAt l i = l.take i ++ l.drop (i + 1) := rfl
theorem setAt_eq {α} (l : List α) (i : Nat) (x : α) : setAt l i x = l.take i ++ [x] ++ l.drop (i + 1) := by
  simp [setAt]

theorem delAt_setAt_succ {α} (l : List α) (li : Nat) (m : α) (h : li + 1 < l.length) :
    delAt (setAt l li m) (li + 1) = l.take li ++ [m] ++ l.drop (li + 2) := by
  obtain ⟨s1, s2, s3⟩ := setAt_take_drop l li m (by omega)
  rw [delAt_eq, s1]
  have : (setAt l li m).drop (li + 1 + 1) = l.drop (li + 2) := by
    rw [← List.drop_drop, s2]; simp [List.drop_drop]
  rw [this]

theorem setAt_setAt_succ {α} (l : List α) (li : Nat) (a b : α) (h : li + 1 < l.length) :
    setAt (setAt l li a) (li + 1) b = l.take li ++ [a, b] ++ l.drop (li + 2) := by
  obtain ⟨s1, s2, s3⟩ := setAt_take_drop l li a (by omega)
  rw [setAt_eq, s1]
  have : (setAt l li a).drop (li + 1 + 1) = l.drop (li + 2) := by
    rw [← List.drop_drop, s2]; simp [List.drop_drop]
  rw [this]; simp

theorem cs_pair (cs : List SNode) (li : Nat) (h : li + 1 < cs.length) :
    cs.take li ++ [cs.getD li default, cs.getD (li + 1) default] ++ cs.drop (li + 2) = cs := by
  rw [getD_eq_get cs li (by omega), getD_eq_get cs (li + 1) h]
  have h1 := List.take_append_drop li cs
  rw [List.drop_eq_getElem_cons (by omega : li < cs.length)] at h1
  have h2 : cs.drop (li + 1) = cs[li + 1] :: cs.drop (li + 2) := List.drop_eq_getElem_cons h
  rw [h2] at h1
  simpa using h1

theorem mem_take_getD (l : List SNode) (n : Nat) (c : SNode) (hc : c ∈ l.take n) :
    ∃ j, j < n ∧ j < l.length ∧ l.getD j default = c := by
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hc
  simp only [List.length_take] at hj
  refine ⟨j, by omega, by omega, ?_⟩
  rw [getD_eq_get l j (by omega)]; simp

theorem mem_drop_getD (l : List SNode) (n : Nat) (c : SNode) (hc : c ∈ l.drop n) :
    ∃ j, n ≤ j ∧ j < l.length ∧ l.getD j default = c := by
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hc
  simp only [List.length_drop] at hj
  refine ⟨n + j, by omega, by omega, ?_⟩
  rw [getD_eq_get l (n + j) (by omega)]; simp

theorem getD_setAt_ne (l : List SNode) (i j : Nat) (x : SNode) (hi : i < l.length) (hij : j ≠ i) :
    (setAt l i x).getD j default = l.getD j default := by
  have : setAt l i x = l.set i x := by
    rw [setAt, List.set_eq_take_append_cons_drop]; simp [hi]
  rw [this]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm hij)]

theorem getD_setAt_eq (l : List SNode) (i : Nat) (x : SNode) (hi : i < l.length) :
    (setAt l i x).getD i default = x := by
  have : setAt l i x = l.set i x := by
    rw [setAt, List.set_eq_take_append_cons_drop]; simp [hi]
  rw [this]
  simp [List.getD_eq_getElem?_getD, List.getElem?_set_self hi]

/-! ## `Branch::rebalance` -/

/-- The result of `combine_with_sibling` for the pair `(li, li + 1)`. -/
def pairStep (B : Nat) (seps : List Tup) (cs : List SNode) (li : Nat) : List Tup × List SNode :=
  match nodeCombine B (cs.getD li default) (seps.getD li default) (cs.getD (li + 1) default) with
  | .one m => (delAt seps li, delAt (setAt cs li m) (li + 1))
  | .two l s r => (setAt seps li s, setAt (setAt cs li l) (li + 1) r)

theorem rebalance_eq (B : Nat) (seps : List Tup) (cs : List SNode) (ci : Nat) (hlen : 2 ≤ cs.length)
    (hci : ci < cs.length) :
    rebalance B seps cs ci = pairStep B seps cs (if ci + 1 < cs.length then ci else ci - 1) := by
  have hnl : ¬ cs.length < 2 := by omega
  unfold rebalance combineWithSibling pairStep
  rw [if_neg hnl]
  by_cases hc : ci + 1 < cs.length
  · simp only [hc, if_true]
    cases nodeCombine B (cs.getD ci default) (seps.getD ci default) (cs.getD (ci + 1) default) <;> rfl
  · have hc1 : ci - 1 + 1 = ci := by omega
    simp only [hc, if_false, hc1]
    cases nodeCombine B (cs.getD (ci - 1) default) (seps.getD (ci - 1) default) (cs.getD ci default) <;> rfl

/-- One `combine_with_sibling` step on the pair `(li, li + 1)`, one of which is the weak child `ci`. -/
theorem pairStep_spec (B : Nat) (hB : 4 ≤ B) (h : Nat) {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (ci li : Nat) (hC : ChainK (QT h) lo hi seps cs) (hli : li + 1 < cs.length) (hcl : ci = li ∨ ci = li + 1)
    (wk : Wk h (cs.getD ci default))
    (hN : ∀ j, j < cs.length → j ≠ ci →
      NE h (cs.getD j default) ∧ Fan2 h (cs.getD j default) ∧ RegT h (cs.getD j default))
    (hL : ∀ c ∈ cs, LeafOK h c) :
    ChainK (QT h) lo hi (pairStep B seps cs li).1 (pairStep B seps cs li).2 ∧
    (∀ c ∈ (pairStep B seps cs li).2, NE h c ∧ Fan2 h c) ∧
    (∀ c ∈ (pairStep B seps cs li).2, LeafOK h c) ∧
    (pairStep B seps cs li).2 ≠ [] ∧
    (((pairStep B seps cs li).2).map (toList h)).flatten = (cs.map (toList h)).flatten := by
  have hlen := chainK_len hC
  obtain ⟨m1, m2, qA, qB, lA, hB2, hctx⟩ := chainK_window li hC hli
  have hA : cs.getD li default ∈ cs := getD_mem cs li (by omega)
  have hB1 : cs.getD (li + 1) default ∈ cs := getD_mem cs (li + 1) hli
  have strongOther : ∀ j, j < cs.length → j ≠ ci → Wk h (cs.getD j default) := fun j hj hne =>
    wk_of_nd h _ (hN j hj hne).1 (hN j hj hne).2.1
  have wkA : Wk h (cs.getD li default) := by
    rcases hcl with rfl | rfl
    · exact wk
    · exact strongOther li (by omega) (by omega)
  have wkB : Wk h (cs.getD (li + 1) default) := by
    rcases hcl with rfl | rfl
    · exact strongOther (ci + 1) hli (by omega)
    · exact wk
  have hp : ∀ a b, cs.getD li default = .leaf a → cs.getD (li + 1) default = .leaf b →
      (entries a = [] → entries b ≠ [] ∧ Reg b) ∧ (entries b = [] → entries a ≠ [] ∧ Reg a) := by
    intro a b ha hb
    rcases hcl with rfl | rfl
    · -- the weak child is `a`; `b` is a full sibling
      have := hN (ci + 1) hli (by omega)
      rw [hb] at this
      cases h with
      | zero =>
        obtain ⟨hn, _, hr⟩ := this
        have hn' : entries b ≠ [] := hn
        have hr' : Reg b := hr
        exact ⟨fun _ => ⟨hn', hr'⟩, fun he => absurd he hn'⟩
      | succ h' => simp [NE] at this
    · have := hN li (by omega) (by omega)
      rw [ha] at this
      cases h with
      | zero =>
        obtain ⟨hn, _, hr⟩ := this
        have hn' : entries a ≠ [] := hn
        have hr' : Reg a := hr
        exact ⟨fun he => absurd he hn', fun _ => ⟨hn', hr'⟩⟩
      | succ h' => simp [NE] at this
  have hcomb := nodeCombine_spec B hB h _ _ _ m1 m2 qA qB lA hB2 wkA wkB (hL _ hA) (hL _ hB1) hp
  have hold : cs.take li ++ [cs.getD li default, cs.getD (li + 1) default] ++ cs.drop (li + 2) = cs := cs_pair cs li hli
  have hothers : ∀ c ∈ cs.take li ++ cs.drop (li + 2), NE h c ∧ Fan2 h c ∧ LeafOK h c := by
    intro c hc
    rcases List.mem_append.1 hc with hc | hc
    · obtain ⟨j, hj1, hj2, rfl⟩ := mem_take_getD cs li c hc
      have := hN j hj2 (by omega)
      exact ⟨this.1, this.2.1, hL _ (getD_mem cs j hj2)⟩
    · obtain ⟨j, hj1, hj2, rfl⟩ := mem_drop_getD cs (li + 2) c hc
      have := hN j hj2 (by omega)
      exact ⟨this.1, this.2.1, hL _ (getD_mem cs j hj2)⟩
  have hothers_t : ∀ c ∈ cs.take li, NE h c ∧ Fan2 h c ∧ LeafOK h c := fun c hc => hothers c (List.mem_append_left _ hc)
  have hothers_d : ∀ c ∈ cs.drop (li + 2), NE h c ∧ Fan2 h c ∧ LeafOK h c := fun c hc => hothers c (List.mem_append_right _ hc)
  unfold pairStep
  have hflat : ∀ ms : List SNode, (ms.map (toList h)).flatten = toList h (cs.getD li default) ++ toList h (cs.getD (li + 1) default) →
      ((cs.take li ++ ms ++ cs.drop (li + 2)).map (toList h)).flatten = (cs.map (toList h)).flatten := by
    intro ms hms
    have e := congrArg (fun l => (l.map (toList h)).flatten) hold
    simp only [List.map_append, List.flatten_append, List.map_cons, List.map_nil, List.flatten_cons,
      List.flatten_nil, List.append_nil] at e
    simp only [List.map_append, List.flatten_append, hms]
    rw [← e]
  cases hn : nodeCombine B (cs.getD li default) (seps.getD li default) (cs.getD (li + 1) default) with
  | one m =>
    rw [hn] at hcomb
    obtain ⟨q1, q2, q3, q4, q5⟩ := hcomb
    simp only
    have hc2 := hctx [] [m] q1
    rw [List.append_nil] at hc2
    rw [delAt_setAt_succ cs li m hli, delAt_eq]
    refine ⟨hc2, ?_, ?_, ?_, ?_⟩
    · intro c hc
      simp only [List.mem_append, List.mem_singleton] at hc
      rcases hc with (hc | rfl) | hc
      · exact ⟨(hothers_t c hc).1, (hothers_t c hc).2.1⟩
      · exact ⟨q2, q3⟩
      · exact ⟨(hothers_d c hc).1, (hothers_d c hc).2.1⟩
    · intro c hc
      simp only [List.mem_append, List.mem_singleton] at hc
      rcases hc with (hc | rfl) | hc
      · exact (hothers_t c hc).2.2
      · exact q4
      · exact (hothers_d c hc).2.2
    · simp
    · exact hflat [m] (by simpa using q5)
  | two l s r =>
    rw [hn] at hcomb
    obtain ⟨q1, ⟨l1, l2, l3⟩, ⟨r1, r2, r3⟩, q5⟩ := hcomb
    simp only
    have hc2 := hctx [s] [l, r] q1
    rw [setAt_setAt_succ cs li l r hli, setAt_eq]
    refine ⟨hc2, ?_, ?_, ?_, ?_⟩
    · intro c hc
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with (hc | rfl | rfl) | hc
      · exact ⟨(hothers_t c hc).1, (hothers_t c hc).2.1⟩
      · exact ⟨l1, l2⟩
      · exact ⟨r1, r2⟩
      · exact ⟨(hothers_d c hc).1, (hothers_d c hc).2.1⟩
    · intro c hc
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with (hc | rfl | rfl) | hc
      · exact (hothers_t c hc).2.2
      · exact l3
      · exact r3
      · exact (hothers_d c hc).2.2
    · simp
    · exact hflat [l, r] (by simpa using q5)

/-- **`Branch::rebalance`** of a child chain with one weak child `ci`: the repaired chain holds the same
    tuples, every child is a full node (no empty leaf, fan-out >= 2), and at least one child remains. -/
theorem rebalance_spec (B : Nat) (hB : 4 ≤ B) (h : Nat) {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (ci : Nat) (hC : ChainK (QT h) lo hi seps cs) (hci : ci < cs.length) (hlen : 2 ≤ cs.length)
    (wk : Wk h (cs.getD ci default))
    (hN : ∀ j, j < cs.length → j ≠ ci →
      NE h (cs.getD j default) ∧ Fan2 h (cs.getD j default) ∧ RegT h (cs.getD j default))
    (hL : ∀ c ∈ cs, LeafOK h c) :
    ChainK (QT h) lo hi (rebalance B seps cs ci).1 (rebalance B seps cs ci).2 ∧
    (∀ c ∈ (rebalance B seps cs ci).2, NE h c ∧ Fan2 h c) ∧
    (∀ c ∈ (rebalance B seps cs ci).2, LeafOK h c) ∧
    (rebalance B seps cs ci).2 ≠ [] ∧
    ((rebalance B seps cs ci).2.map (toList h)).flatten = (cs.map (toList h)).flatten := by
  rw [rebalance_eq B seps cs ci hlen hci]
  by_cases hc : ci + 1 < cs.length
  · simp only [hc, if_true]
    exact pairStep_spec B hB h ci ci hC hc (Or.inl rfl) wk hN hL
  · simp only [hc, if_false]
    exact pairStep_spec B hB h ci (ci - 1) hC (by omega) (Or.inr (by omega)) wk hN hL

/-! ## `Node::remove_one` -/

theorem lt_of_not_ge_len {n m : Nat} (h : ¬ n < m) : m ≤ n := by omega

/-- **`Node::remove_one` preserves well-formedness**: the tuple is removed (`none` if it was not there),
    the result is a weak node — full whenever the under-flow flag is clear — and the leaf and `Reg`
    side conditions are what `combine` needs when `rebalance` meets an emptied leaf. Needs
    `BRANCH_MAX >= 4` (a one-child branch is under-full, so its parent repairs it) and fan-out >= 2. -/
theorem removeOne_spec (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (n : SNode) (lo hi : Option Tup) (k : Bytes) (d : Nat),
    QT h lo hi n → (h = 0 ∨ NE h n) → Fan2 h n → LeafOK h n → RegT h n → InB lo hi (k, d) →
    RmPost h lo hi n (k, d) (removeOne B h n k d)
  | 0, .leaf b, lo, hi, k, d, hq, _, _, hL, _, _ => removeOne_leaf B b lo hi k d hq hL
  | 0, .branch _ _, _, _, _, _, hq, _, _, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .leaf _, _, _, _, _, hq, _, _, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .branch seps cs, lo, hi, k, d, hq, hne, hF, hLk, hR, hx => by
    have hne' : NE (h + 1) (.branch seps cs) := hne.resolve_left (by omega)
    obtain ⟨hcs_ne, hcs_NE⟩ := hne'
    obtain ⟨hF2, hFc⟩ := hF
    have hC : ChainK (QT h) none none seps cs := twfn_branch.1 hq.1
    obtain ⟨hilt, a, b, hqc, hinb, hctx, hout1, hout2⟩ :=
      qb_route (P := TWFn h) (tl := toList h) k d hC ⟨LoOk_none _, HiOk_none _⟩
    obtain ⟨i, hi_def⟩ : ∃ i, i = childIndex seps k d := ⟨_, rfl⟩
    rw [← hi_def] at hilt hqc hctx hout1 hout2
    have hcmem : cs.getD i default ∈ cs := getD_mem cs i hilt
    have IH := removeOne_spec B hB h (cs.getD i default) a b k d hqc (Or.inr (hcs_NE _ hcmem))
      (hFc _ hcmem) (hLk _ hcmem) (hR _ hcmem) hinb
    have hold : ∀ t, t ∈ toList (h + 1) (.branch seps cs) ↔ t ∈ ((cs.take i).map (toList h)).flatten ∨
        t ∈ toList h (cs.getD i default) ∨ t ∈ ((cs.drop (i + 1)).map (toList h)).flatten := by
      intro t
      have := mem_splice (toList h) (cs.take i) [cs.getD i default] (cs.drop (i + 1)) t
      rw [cs_splice cs i hilt] at this
      simpa [toList_branch] using this
    have hxA : (k, d) ∉ ((cs.take i).map (toList h)).flatten := fun hm => TupLt_irrefl _ (hout1 _ hm)
    have hxD : (k, d) ∉ ((cs.drop (i + 1)).map (toList h)).flatten := fun hm => TupLt_irrefl _ (hout2 _ hm)
    have hlenS : seps.length + 1 = cs.length := (chainK_len hC).symm
    rcases hres : removeOne B h (cs.getD i default) k d with _ | ⟨c', u'⟩
    · rw [hres] at IH
      simp only [RmPost] at IH
      simp only [removeOne, ← hi_def, hres, RmPost]
      intro hm
      rcases (hold _).1 hm with hm | hm | hm
      · exact hxA hm
      · exact IH hm
      · exact hxD hm
    · rw [hres] at IH
      simp only [RmPost] at IH
      obtain ⟨hmem, hq', hL', hW', hu', hct⟩ := IH
      simp only [removeOne, ← hi_def, hres, RmPost]
      -- the chain with the child replaced
      have hC1 := hctx [] [c'] hq'
      have hsetAt : setAt cs i c' = cs.take i ++ [c'] ++ cs.drop (i + 1) := setAt_eq cs i c'
      have hseps : seps.take i ++ [] ++ seps.drop i = seps := by simp
      rw [hseps, ← hsetAt] at hC1
      have hlen1 : (setAt cs i c').length = cs.length := (setAt_take_drop cs i c' hilt).2.2
      have hmem1 : ∀ t, t ∈ ((setAt cs i c').map (toList h)).flatten ↔
          t ∈ ((cs.take i).map (toList h)).flatten ∨ t ∈ toList h c' ∨ t ∈ ((cs.drop (i + 1)).map (toList h)).flatten := by
        intro t
        have := mem_splice (toList h) (cs.take i) [c'] (cs.drop (i + 1)) t
        rw [← hsetAt] at this
        simpa using this
      have hLk1 : ∀ c ∈ setAt cs i c', LeafOK h c := by
        intro c hc
        rw [hsetAt] at hc
        simp only [List.mem_append, List.mem_singleton] at hc
        rcases hc with (hc | rfl) | hc
        · exact hLk c (List.mem_of_mem_take hc)
        · exact hL'
        · exact hLk c (List.mem_of_mem_drop hc)
      have hstrong1 : ∀ j, j < cs.length → j ≠ i →
          NE h ((setAt cs i c').getD j default) ∧ Fan2 h ((setAt cs i c').getD j default) ∧
            RegT h ((setAt cs i c').getD j default) := by
        intro j hj hji
        rw [getD_setAt_ne cs i j c' hilt hji]
        exact ⟨hcs_NE _ (getD_mem cs j hj), hFc _ (getD_mem cs j hj), hR _ (getD_mem cs j hj)⟩
      -- the repaired child list
      have hr : ∀ (r : List Tup × List SNode),
          r = (if u' = true then rebalance B seps (setAt cs i c') i else (seps, setAt cs i c')) →
          ChainK (QT h) none none r.1 r.2 ∧ (∀ c ∈ r.2, NE h c ∧ Fan2 h c) ∧ (∀ c ∈ r.2, LeafOK h c) ∧
          r.2 ≠ [] ∧ (r.2.map (toList h)).flatten = ((setAt cs i c').map (toList h)).flatten ∧
          (u' = false → r = (seps, setAt cs i c')) := by
        intro r hr
        by_cases hu : u' = true
        · rw [if_pos hu] at hr
          rw [hr]
          have hwk : Wk h ((setAt cs i c').getD i default) := by
            rw [getD_setAt_eq cs i c' hilt]; exact hW'
          obtain ⟨r1, r2, r3, r4, r5⟩ := rebalance_spec B hB h i hC1 (by omega) (by omega) hwk
            (fun j hj hji => hstrong1 j (by omega) hji) hLk1
          exact ⟨r1, r2, r3, r4, r5, fun h0 => by simp [hu] at h0⟩
        · have hu0 : u' = false := by simpa using hu
          rw [if_neg hu] at hr
          subst hr
          obtain ⟨hn', hf'⟩ := hu' hu0
          refine ⟨hC1, ?_, hLk1, ?_, rfl, fun _ => rfl⟩
          · intro c hc
            rw [hsetAt] at hc
            simp only [List.mem_append, List.mem_singleton] at hc
            rcases hc with (hc | rfl) | hc
            · exact ⟨hcs_NE c (List.mem_of_mem_take hc), hFc c (List.mem_of_mem_take hc)⟩
            · exact ⟨hn', hf'⟩
            · exact ⟨hcs_NE c (List.mem_of_mem_drop hc), hFc c (List.mem_of_mem_drop hc)⟩
          · rw [hsetAt]; simp
      obtain ⟨hrC, hrN, hrL, hrne, hrfl, hrid⟩ := hr _ rfl
      generalize (if u' = true then rebalance B seps (setAt cs i c') i else (seps, setAt cs i c')) = r at hrC hrN hrL hrne hrfl hrid ⊢
      have hcont : ∀ t, t ∈ toList (h + 1) (SNode.branch r.1 r.2) ↔
          t ∈ toList (h + 1) (SNode.branch seps cs) ∧ t ≠ (k, d) := by
        intro t
        show t ∈ (r.2.map (toList h)).flatten ↔ _
        rw [hrfl, hmem1, hold]
        constructor
        · rintro (ht | ht | ht)
          · exact ⟨Or.inl ht, fun e => hxA (by rw [← e]; exact ht)⟩
          · obtain ⟨hm1, hm2⟩ := (hct t).1 ht
            exact ⟨Or.inr (Or.inl hm1), hm2⟩
          · exact ⟨Or.inr (Or.inr ht), fun e => hxD (by rw [← e]; exact ht)⟩
        · rintro ⟨ht | ht | ht, hne⟩
          · exact Or.inl ht
          · exact Or.inr (Or.inl ((hct t).2 ⟨ht, hne⟩))
          · exact Or.inr (Or.inr ht)
      refine ⟨(hold _).2 (Or.inr (Or.inl hmem)), ⟨twfn_branch.2 hrC, fun t ht => hq.2 t ((hcont t).1 ht).1⟩,
        hrL, ⟨hrne, fun c hc => hrN c hc⟩, fun hu => ?_, hcont⟩
      have hu' : ¬ r.2.length < B / 2 := by simpa [brIsUnderfull] using hu
      exact ⟨⟨hrne, fun c hc => (hrN c hc).1⟩, ⟨by omega, fun c hc => (hrN c hc).2⟩⟩

/-! ## `PageTree::remove` -/

/-- **The root-collapse loop** (`while let Node::Branch(b) = &root && b.children.len() == 1`): a weak
    root becomes a full tree (no empty leaf unless a root leaf, fan-out >= 2), with the same tuples. -/
theorem collapse_spec : ∀ (h : Nat) (n : SNode), TWFn h n → Wk h n → LeafOK h n →
    TWFn (collapse h n).2 (collapse h n).1 ∧ ((collapse h n).2 = 0 ∨ NE (collapse h n).2 (collapse h n).1) ∧
    Fan2 (collapse h n).2 (collapse h n).1 ∧ LeafOK (collapse h n).2 (collapse h n).1 ∧
    toList (collapse h n).2 (collapse h n).1 = toList h n
  | 0, .leaf b, tw, _, lk => by simp only [collapse]; exact ⟨tw, Or.inl trivial, trivial, lk, trivial⟩
  | 0, .branch _ _, tw, _, _ => absurd tw (by simp [TWFn])
  | h + 1, .leaf _, tw, _, _ => absurd tw (by simp [TWFn])
  | h + 1, .branch seps cs, tw, wk, lk => by
    obtain ⟨hne, hc⟩ := wk
    cases cs with
    | nil => exact absurd rfl hne
    | cons c1 rest =>
      cases rest with
      | nil =>
        have tw1 : TWFn h c1 := chain_mem tw.2 c1 (by simp)
        have := collapse_spec h c1 tw1 (wk_of_nd h c1 (hc c1 (by simp)).1 (hc c1 (by simp)).2)
          (lk c1 (by simp))
        simp only [collapse]
        simpa [toList_branch] using this
      | cons c2 rest2 =>
        simp only [collapse]
        refine ⟨tw, Or.inr ⟨hne, fun c hc' => (hc c hc').1⟩, ⟨by simp, fun c hc' => (hc c hc').2⟩, lk, trivial⟩

/-- **`PageTree::remove`**: removes exactly the tuple (the flag says whether it was there), and the tree
    is again well-formed (`TInvL`, fan-out >= 2). `BRANCH_MAX >= 4` is the const assert; `hR` is the
    page-reachability condition of `Reg`. -/
theorem remove_spec (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (ht : TInvL t)
    (hF : Fan2 t.h t.root) (hR : RegT t.h t.root) :
    TInvL (t.remove B k d).2 ∧ Fan2 (t.remove B k d).2.h (t.remove B k d).2.root ∧
    ((t.remove B k d).1 = true ↔ (k, d) ∈ toList t.h t.root) ∧
    ∀ x, x ∈ toList (t.remove B k d).2.h (t.remove B k d).2.root ↔
      x ∈ toList t.h t.root ∧ x ≠ (k, d) := by
  have hspec := removeOne_spec B hB t.h t.root none none k d (TInv_qt ht.1) ht.1.2 hF ht.2 hR
    ⟨LoOk_none _, HiOk_none _⟩
  unfold PageTree.remove
  rcases hres : removeOne B t.h t.root k d with _ | ⟨n', u⟩
  · rw [hres] at hspec
    simp only [RmPost] at hspec
    refine ⟨ht, hF, ⟨fun h => by simp at h, fun h => absurd h hspec⟩, fun x => ?_⟩
    exact ⟨fun hx => ⟨hx, fun e => hspec (e ▸ hx)⟩, fun h => h.1⟩
  · rw [hres] at hspec
    simp only [RmPost] at hspec
    obtain ⟨hmem, hq', hL', hW', _, hct⟩ := hspec
    obtain ⟨c1, c2, c3, c4, c5⟩ := collapse_spec t.h n' hq'.1 hW' hL'
    refine ⟨⟨⟨c1, c2⟩, c4⟩, c3, ⟨fun _ => hmem, fun _ => rfl⟩, fun x => ?_⟩
    show x ∈ toList (collapse t.h n').2 (collapse t.h n').1 ↔ _
    rw [c5]; exact hct x

/-- `PageTree::remove` preserves `TWF` (the page-size clause included) when the page writer did not panic. -/
theorem remove_twf (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (ht : TInvL t)
    (hF : Fan2 t.h t.root) (hR : RegT t.h t.root)
    (hfit : Fits (t.remove B k d).2.h (t.remove B k d).2.root) : TInvF (t.remove B k d).2 :=
  (TInvF_iff _).2 ⟨(remove_spec B hB t k d ht hF hR).1.1, hfit⟩

/-! ## Why the two extra hypotheses are needed

`remove_spec` assumes, besides `TInvL`, that every branch has fan-out >= 2 (`Fan2`) and that every leaf
page can be paired with an emptied sibling (`Reg`). Neither is implied by `TInvL`, and each is exactly
what keeps an empty non-root leaf out of the tree. -/

/-- **`Fan2` is needed.** A one-child branch whose only child is an emptied leaf (what `remove_one` hands
    up when a branch with a single one-tuple leaf loses it; `TInvL` allows such a branch) is joined with
    its sibling by `Node::combine`, which plants the empty leaf inside the merged branch: `Node::min` would
    then panic. Reachable trees never hold a one-child branch below the root (`Fan2`). -/
theorem bug_oneChild_emptyLeaf (B : Nat) (hB : 2 ≤ B) (sep : Tup) (b : List Nat) :
    nodeCombine B (.branch [] [.leaf []]) sep (.branch [] [.leaf b]) =
      .one (.branch [sep] [.leaf [], .leaf b]) ∧
    ¬ NE 1 (.branch [sep] [.leaf [], .leaf b]) := by
  refine ⟨?_, ?_⟩
  · simp only [nodeCombine, List.cons_append, List.nil_append, List.length_cons, List.length_nil]
    rw [if_pos (by omega)]
  · intro h
    have := h.2 (.leaf []) (by simp)
    simp [NE, entries_nil] at this

/-- **`Reg` is needed.** When the join of an emptied page with its sibling `b` is over budget and
    `balanced_split` finds no split, `Page::combine` keeps the two pages as they were: the emptied page
    survives as an empty non-root leaf. (The Rust page writer never produces such a `b`; a page of two or
    more tuples closes at `LEAF_BYTES`. But `remove` can push a page over budget -- dropping a tuple moves
    the restart boundaries -- and nothing proved here keeps `balanced_split` from failing on it.) -/
theorem combine_empty_stuck {b : List Nat} (hn : ¬ HC [] b) : combine [] b = .two [] (minT b) b := by
  unfold HC at hn
  obtain ⟨hc, hq⟩ := Classical.not_imp.1 hn
  have hq' : balancedSplit (concatGroups (decode []) (decode b)) = none := Classical.byContradiction hq
  unfold combine
  simp only [hc, ↓reduceIte, hq']

end StrTree
