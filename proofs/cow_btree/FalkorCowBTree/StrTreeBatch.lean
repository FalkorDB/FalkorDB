import FalkorCowBTree.StrTreeInv

/-!
# `Node::apply_batch` and `PageTree::insert_batch` over the real string pages

`applyBatch` (the route sweep, the recursion into the children that receive entries, the re-pack with
`pack_branches`) and `PageTree::insert_batch` (`insertBatch`, with the early return on an empty batch and
the `build_root` over the fragments) preserve `TInvL` (`TWFn`, no empty leaf except an empty root leaf,
every leaf within `LEAF_MAX`), and add exactly the batch to the members.

The batch is `SB` (sorted, repeats allowed: the Rust assert is `windows(2).all(w[0] <= w[1])`), so it may
repeat itself and tuples already present.
-/

namespace StrTree
open StrLeaf

/-- `Node::apply_batch`'s outcome on `n` with `batch`: the fragments are good nodes of height `h` with no
    empty leaf and all leaves within `LEAF_MAX`, their concatenated tuples are strictly sorted, and they
    are exactly the node's tuples together with the batch. -/
def AP (B h : Nat) (n : SNode) (batch : List Tup) : Prop :=
  (∀ f ∈ applyBatch B h n batch, TWFn h f ∧ NE h f ∧ LeafOK h f) ∧
  SS ((applyBatch B h n batch).map (toList h)).flatten ∧
  ∀ t, t ∈ ((applyBatch B h n batch).map (toList h)).flatten ↔ t ∈ toList h n ∨ t ∈ batch

/-- What a branch hands the sweep for one child: the child itself when nothing routes to it, else its
    `apply_batch`. -/
def slotFrags (B h : Nat) (n : SNode) (sl : List Tup) : List SNode :=
  if sl = [] then [n] else applyBatch B h n sl

/-! ## The leaf case -/

/-- **`merge_batch`, every page `GoodV`** for a non-empty batch (also for an empty page, where the batch
    certainly changes it). -/
theorem mergeBatch_good {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup}
    (hsb : SB batch) (hne : batch ≠ []) (hl : ts.length ≤ LEAF_MAX) :
    ∃ R, IsMerge true ts batch R ∧ (mergeBatch blob batch).flatMap entries = R ∧
      ∀ b ∈ mergeBatch blob batch, ∃ t, GoodV b t := by
  by_cases hts : ts = []
  · obtain ⟨hnone, hsome⟩ := added_valid hv hsb
    cases ha : added blob batch with
    | none =>
      exfalso
      have hc := hnone.1 ha
      apply hc
      obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ hne
      simp only [Changed, ite_true]
      exact ⟨e, he, by simp [hts]⟩
    | some ps =>
      obtain ⟨R, hM, he, hg⟩ := hsome ps ha
      refine ⟨R, hM, ?_, ?_⟩
      · unfold mergeBatch; rw [ha]; simpa using he
      · unfold mergeBatch; rw [ha]; simpa using hg
  · obtain ⟨R, hM, he, _, hg⟩ := mergeBatch_valid hv hsb
    exact ⟨R, hM, he, hg ⟨hts, hl⟩⟩

theorem ap_leaf (B : Nat) (b : List Nat) (lo hi : Option Tup) (batch : List Tup)
    (hq : QT 0 lo hi (.leaf b)) (hl : LeafOK 0 (.leaf b)) (hsb : SB batch) (hne : batch ≠ [])
    (hin : ∀ t ∈ batch, InB lo hi t ∧ t.2 < W64) : AP B 0 (.leaf b) batch := by
  obtain ⟨⟨⟨ts, hv⟩, hdocs⟩, hq2⟩ := hq
  have he : entries b = ts := hv.entries
  have hlen : ts.length ≤ LEAF_MAX := by
    have : (entries b).length ≤ LEAF_MAX := hl
    rwa [he] at this
  obtain ⟨R, hM, hflat, hgood⟩ := mergeBatch_good hv hsb hne hlen
  have hm : ∀ u, u ∈ R ↔ u ∈ ts ∨ u ∈ batch := fun u => by simpa using hM.2 u
  have hRd : ∀ u ∈ R, u.2 < W64 := fun u hu => by
    rcases (hm u).1 hu with h | h
    · exact hdocs u (by simp [he, h])
    · exact (hin u h).2
  have hsub : ∀ p ∈ mergeBatch b batch, ∀ u ∈ entries p, u ∈ R := fun p hp u hu =>
    hflat ▸ List.mem_flatMap.2 ⟨p, hp, hu⟩
  have hfl : (((mergeBatch b batch).map SNode.leaf).map (toList 0)).flatten = R := by
    rw [List.map_map]
    have := flatMap_entries_eq (mergeBatch b batch)
    simp only [Function.comp_def]
    rw [this, hflat]
  unfold AP
  simp only [applyBatch]
  refine ⟨?_, ?_, ?_⟩
  · intro f hf
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hf
    obtain ⟨t, hgv, hne', hle⟩ := hgood p hp
    have hpe : entries p = t := hgv.entries
    refine ⟨⟨⟨t, hgv⟩, fun u hu => hRd u (hsub p hp u hu)⟩, ?_, ?_⟩
    · show entries p ≠ []
      rw [hpe]; exact hne'
    · show (entries p).length ≤ LEAF_MAX
      rw [hpe]; exact hle
  · rw [hfl]; exact hM.1
  · intro t
    rw [hfl, hm]
    simp [toList_leaf, he]

/-! ## `pack_branches` and `build_root` keep `LeafOK` -/

theorem packBranchesF_leafOK (B h : Nat) : ∀ (fuel : Nat) (rest : List SNode),
    (∀ n ∈ rest, LeafOK h n) → ∀ m ∈ packBranchesF B h fuel rest, LeafOK (h + 1) m
  | 0, rest, _, m, hm => by simp [packBranchesF] at hm
  | fuel + 1, rest, hl, m, hm => by
    by_cases hr : rest = []
    · subst hr; simp [packBranchesF] at hm
    · have hrew : packBranchesF B h (fuel + 1) rest =
          SNode.branch (((rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)).drop 1).map (nodeMin h))
            (rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)) ::
            packBranchesF B h fuel (rest.drop (if rest.length = B + 1 then B - 1 else min rest.length B)) := by
        simp only [packBranchesF, hr, if_false]
      rw [hrew] at hm
      rcases List.mem_cons.1 hm with rfl | hm
      · intro c hc
        exact hl c (List.mem_of_mem_take hc)
      · exact packBranchesF_leafOK B h fuel _ (fun n hn => hl n (List.mem_of_mem_drop hn)) m hm

theorem buildRootF_leafOK (B : Nat) : ∀ (fuel h : Nat) (frags : List SNode),
    (∀ n ∈ frags, LeafOK h n) → frags ≠ [] →
    LeafOK (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1
  | _, h, [], _, hne => absurd rfl hne
  | _, h, [n], hl, _ => by
    simp only [buildRootF]
    exact hl n (by simp)
  | 0, h, n :: m :: rest, hl, _ => by
    simp only [buildRootF]
    exact hl n (by simp)
  | fuel + 1, h, n :: m :: rest, hl, _ => by
    have hne : packBranches B h (n :: m :: rest) ≠ [] := by
      intro he
      have : packBranchesF B h (n :: m :: rest).length (n :: m :: rest) = [] := he
      unfold packBranchesF at this
      simp at this
    have := buildRootF_leafOK B fuel (h + 1) (packBranches B h (n :: m :: rest))
      (packBranchesF_leafOK B h _ _ hl) hne
    simpa only [buildRootF] using this

/-! ## One child's slice -/

theorem slot_spec (B h : Nat) (lo hi : Option Tup) (n : SNode) (sl : List Tup)
    (hq : QT h lo hi n) (hne : NE h n) (hl : LeafOK h n) (hin : ∀ t ∈ sl, InB lo hi t ∧ t.2 < W64)
    (hap : sl ≠ [] → AP B h n sl) :
    (∀ f ∈ slotFrags B h n sl, TWFn h f ∧ NE h f ∧ LeafOK h f) ∧
    SS ((slotFrags B h n sl).map (toList h)).flatten ∧
    (∀ t, t ∈ ((slotFrags B h n sl).map (toList h)).flatten ↔ t ∈ toList h n ∨ t ∈ sl) ∧
    ∀ t ∈ ((slotFrags B h n sl).map (toList h)).flatten, InB lo hi t := by
  by_cases hs : sl = []
  · subst hs
    unfold slotFrags
    rw [if_pos rfl]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro f hf
      simp only [List.mem_singleton] at hf
      subst hf
      exact ⟨hq.1, hne, hl⟩
    · simpa using (TWFn_props h n hq.1).1
    · simp
    · intro t ht
      simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil] at ht
      exact hq.2 t ht
  · obtain ⟨a1, a2, a3⟩ := hap hs
    unfold slotFrags
    rw [if_neg hs]
    refine ⟨a1, a2, a3, fun t ht => ?_⟩
    rcases (a3 t).1 ht with h | h
    · exact hq.2 t h
    · exact (hin t h).1

/-! ## The routing sweep -/

theorem sweep_split (u : Tup) (l : List Tup) (hsb : SB l) :
    l.takeWhile (fun e => tupLtB e u) ++ l.drop (l.takeWhile (fun e => tupLtB e u)).length = l ∧
    (∀ t ∈ l.takeWhile (fun e => tupLtB e u), TupLt t u) ∧
    (∀ t ∈ l.drop (l.takeWhile (fun e => tupLtB e u)).length, ¬ TupLt t u) := by
  have e : l.drop (l.takeWhile (fun e => tupLtB e u)).length = l.dropWhile (fun e => tupLtB e u) := by
    have := List.takeWhile_append_dropWhile (p := fun e => tupLtB e u) (l := l)
    have h2 : ((l.takeWhile (fun e => tupLtB e u)) ++ (l.dropWhile (fun e => tupLtB e u))).drop
        (l.takeWhile (fun e => tupLtB e u)).length = l.dropWhile (fun e => tupLtB e u) :=
      List.drop_left' rfl
    rwa [this] at h2
  rw [e]
  refine ⟨List.takeWhile_append_dropWhile, fun t ht => (tupLtB_iff t u).1 (List.all_eq_true.1 List.all_takeWhile t ht), ?_⟩
  clear e
  induction l with
  | nil => simp
  | cons a l' ih =>
    obtain ⟨hs1, hs2⟩ := SB_cons.1 hsb
    by_cases ha : tupLtB a u = true
    · simp only [List.dropWhile_cons, ha, decide_true]
      exact ih hs2
    · simp only [List.dropWhile_cons, ha, decide_false]
      intro t ht
      rcases List.mem_cons.1 ht with rfl | ht
      · intro hlt; exact ha ((tupLtB_iff _ _).2 hlt)
      · intro hlt
        exact ha ((tupLtB_iff _ _).2 (TupLe_lt_trans (hs1 t ht) hlt))

/-- **The sweep plus the recursion**: for a chain of children, the fragments `apply_batch` collects from the
    children (each child's slice recursed into, or the child shared) are good, have strictly sorted
    concatenated tuples inside `[lo, hi)`, and hold the children's tuples and the batch. -/
theorem applyChain (B h : Nat)
    (IH : ∀ n a b batch, QT h a b n → NE h n → LeafOK h n → SB batch → batch ≠ [] →
      (∀ t ∈ batch, InB a b t ∧ t.2 < W64) → AP B h n batch) :
    ∀ (lo hi : Option Tup) (seps : List Tup) (cs : List SNode) (batch : List Tup),
    ChainK (QT h) lo hi seps cs → (∀ c ∈ cs, NE h c ∧ LeafOK h c) → SB batch →
    (∀ t ∈ batch, InB lo hi t ∧ t.2 < W64) →
    (∀ f ∈ (route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2), TWFn h f ∧ NE h f ∧ LeafOK h f) ∧
    SS (((route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2)).map (toList h)).flatten ∧
    (∀ t, t ∈ (((route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2)).map (toList h)).flatten ↔
      t ∈ (cs.map (toList h)).flatten ∨ t ∈ batch) ∧
    ∀ t ∈ (((route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2)).map (toList h)).flatten,
      InB lo hi t
  | _, _, [], [], _, hc, _, _, _ => absurd (chainK_len hc) (by simp)
  | _, _, [], _ :: _ :: _, _, hc, _, _, _ => absurd (chainK_len hc) (by simp)
  | _, _, _ :: _, [], _, hc, _, _, _ => absurd (chainK_len hc) (by simp)
  | _, _, _ :: _, [_], _, hc, _, _, _ => absurd (chainK_len hc) (by simp)
  | lo, hi, [], [n], batch, hc, hn, hsb, hin => by
    have := slot_spec B h lo hi n batch hc (hn n (by simp)).1 (hn n (by simp)).2 hin
      (fun hne => IH n lo hi batch hc (hn n (by simp)).1 (hn n (by simp)).2 hsb hne hin)
    simpa [route] using this
  | lo, hi, s :: ss, n :: m :: ns, batch, hc, hn, hsb, hin => by
    obtain ⟨h1, h2, h3, h4⟩ := hc
    obtain ⟨hA, hB', hC⟩ := sweep_split s batch hsb
    simp only [route, List.head?_cons, Option.getD_some, List.tail_cons]
    obtain ⟨sl, hsl⟩ : ∃ sl, sl = batch.takeWhile (fun e => tupLtB e s) := ⟨_, rfl⟩
    rw [← hsl] at hA hB' hC ⊢
    obtain ⟨rest, hrest⟩ : ∃ rest, rest = batch.drop sl.length := ⟨_, rfl⟩
    rw [← hrest] at hA hC ⊢
    have hsl_sub : sl.Sublist batch := hA ▸ List.sublist_append_left sl rest
    have hrest_sub : rest.Sublist batch := hA ▸ List.sublist_append_right sl rest
    have hsbs : SB sl := SB_sublist hsl_sub hsb
    have hsbr : SB rest := SB_sublist hrest_sub hsb
    have hslin : ∀ t ∈ sl, InB lo (some s) t ∧ t.2 < W64 := fun t ht =>
      ⟨⟨(hin t (hsl_sub.subset ht)).1.1, HiOk_some.2 (hB' t ht)⟩, (hin t (hsl_sub.subset ht)).2⟩
    have hrin : ∀ t ∈ rest, InB (some s) hi t ∧ t.2 < W64 := fun t ht =>
      ⟨⟨LoOk_some.2 (hC t ht), (hin t (hrest_sub.subset ht)).1.2⟩, (hin t (hrest_sub.subset ht)).2⟩
    have hn0 := hn n (by simp)
    have hslot := slot_spec B h lo (some s) n sl h3 hn0.1 hn0.2 hslin
      (fun hne => IH n lo (some s) sl h3 hn0.1 hn0.2 hsbs hne hslin)
    obtain ⟨r1, r2, r3, r4⟩ := applyChain B h IH (some s) hi ss (m :: ns) rest h4
      (fun c hc => hn c (List.mem_cons_of_mem _ hc)) hsbr hrin
    obtain ⟨g1, g2, g3, g4⟩ := hslot
    simp only [List.flatMap_cons, List.map_append, List.flatten_append]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro f hf
      rcases List.mem_append.1 hf with hf | hf
      · exact g1 f hf
      · exact r1 f hf
    · refine List.pairwise_append.2 ⟨g2, r2, fun a ha b hb => ?_⟩
      have ha' := HiOk_some.1 (g4 a ha).2
      have hb' := LoOk_some.1 (r4 b hb).1
      exact TupLt_of_lt_notLt ha' hb'
    · intro t
      have hbm : t ∈ batch ↔ t ∈ sl ∨ t ∈ rest := by
        rw [← hA]; simp
      have hc : t ∈ ((n :: m :: ns).map (toList h)).flatten ↔
          t ∈ toList h n ∨ t ∈ ((m :: ns).map (toList h)).flatten := by
        show t ∈ toList h n ++ _ ↔ _
        exact List.mem_append
      rw [List.mem_append, g3 t, r3 t, hc, hbm]
      constructor
      · rintro ((h | h) | (h | h))
        · exact Or.inl (Or.inl h)
        · exact Or.inr (Or.inl h)
        · exact Or.inl (Or.inr h)
        · exact Or.inr (Or.inr h)
      · rintro ((h | h) | (h | h))
        · exact Or.inl (Or.inl h)
        · exact Or.inr (Or.inl h)
        · exact Or.inl (Or.inr h)
        · exact Or.inr (Or.inr h)
    · intro t ht
      rcases List.mem_append.1 ht with ht | ht
      · exact InB_mono (LoW_refl lo) (HiW_of_lt h2) (g4 t ht)
      · exact InB_mono (LoW_of_lt h1) (HiW_refl hi) (r4 t ht)

/-! ## `Node::apply_batch` -/

/-- **`Node::apply_batch` preserves well-formedness**: for a good node `n` of height `h` in `[lo, hi)`
    (no empty leaf unless it is an empty leaf of height `0`, every leaf within `LEAF_MAX`) and a non-empty
    sorted batch of tuples in `[lo, hi)` with docs below `2^64`, the fragments are good, have no empty leaf,
    are within `LEAF_MAX`, have strictly sorted concatenated tuples, and hold exactly `n`'s tuples and the
    batch's. -/
theorem applyBatch_spec (B : Nat) (hB : 3 ≤ B) : ∀ (h : Nat) (n : SNode) (lo hi : Option Tup) (batch : List Tup),
    QT h lo hi n → (h = 0 ∨ NE h n) → LeafOK h n → SB batch → batch ≠ [] →
    (∀ t ∈ batch, InB lo hi t ∧ t.2 < W64) → AP B h n batch
  | 0, .leaf b, lo, hi, batch, hq, _, hl, hsb, hne, hin => ap_leaf B b lo hi batch hq hl hsb hne hin
  | 0, .branch _ _, _, _, _, hq, _, _, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .leaf _, _, _, _, hq, _, _, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .branch seps cs, lo, hi, batch, hq, hne, hl, hsb, hbne, hin => by
    have hne' : NE (h + 1) (.branch seps cs) := hne.resolve_left (by omega)
    obtain ⟨hcs_ne, hcs_NE⟩ := hne'
    have hC : ChainK (QT h) none none seps cs := twfn_branch.1 hq.1
    have hlc : ∀ c ∈ cs, LeafOK h c := hl
    have hcond : ∀ c ∈ cs, NE h c ∧ LeafOK h c := fun c hc => ⟨hcs_NE c hc, hlc c hc⟩
    obtain ⟨r1, r2, r3, _⟩ := applyChain B h
      (fun n a b batch hq hne hl hsb hbne hin =>
        applyBatch_spec B hB h n a b batch hq (Or.inr hne) hl hsb hbne hin)
      none none seps cs batch hC hcond hsb (fun t ht => ⟨⟨LoOk_none _, HiOk_none _⟩, (hin t ht).2⟩)
    have hfl : (applyBatch B (h + 1) (.branch seps cs) batch) =
        packBranches B h ((route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2)) := rfl
    obtain ⟨p1, p2, _, _⟩ := packBranches_spec B hB h _ (fun n hn => ⟨(r1 n hn).1, (r1 n hn).2.1⟩) r2
    have pl : ∀ m ∈ packBranches B h ((route seps cs batch).flatMap (fun p => slotFrags B h p.1 p.2)),
        LeafOK (h + 1) m := packBranchesF_leafOK B h _ _ (fun n hn => (r1 n hn).2.2)
    unfold AP
    rw [hfl]
    refine ⟨fun f hf => ⟨(p1 f hf).1, (p1 f hf).2, pl f hf⟩, ?_, fun t => ?_⟩
    · rw [p2]; exact r2
    · rw [p2, r3 t]
      rfl

/-! ## `PageTree::insert_batch` -/

/-- **`PageTree::insert_batch` preserves the tree invariant.** For `BRANCH_MAX ≥ 4`, a tree with
    `TInvL` and a sorted batch (the Rust `assert!`, `adjLe`, holds) of tuples with docs below `2^64`:
    the call returns a tree (no panic) with `TInvL`, whose tuples are the old ones and the batch. An empty
    batch returns the tree itself. -/
theorem insertBatch_spec (B : Nat) (hB : 4 ≤ B) (t : PageTree) (adds : List Tup) (ht : TInvL t)
    (hsb : SB adds) (hd : ∀ x ∈ adds, x.2 < W64) :
    ∃ t', PageTree.insertBatch B t adds = some t' ∧ TInvL t' ∧
      ∀ x, x ∈ toList t'.h t'.root ↔ x ∈ toList t.h t.root ∨ x ∈ adds := by
  unfold PageTree.insertBatch
  by_cases he : adds = []
  · subst he
    simp only [ite_true]
    exact ⟨t, rfl, ht, by simp⟩
  · have hadj : adjLe adds = true := (adjLe_iff adds).2 hsb
    simp only [he, hadj, Bool.false_eq_true, ite_false]
    obtain ⟨hf1, hf2, hf3⟩ := applyBatch_spec B (by omega) t.h t.root none none adds (TInv_qt ht.1)
      ht.1.2 ht.2 hsb he (fun x hx => ⟨⟨LoOk_none _, HiOk_none _⟩, hd x hx⟩)
    have hfne : applyBatch B t.h t.root adds ≠ [] := by
      intro hnil
      obtain ⟨e, hee⟩ := List.exists_mem_of_ne_nil _ he
      have := (hf3 e).2 (Or.inr hee)
      rw [hnil] at this
      simp at this
    obtain ⟨a, b, c, _⟩ := buildRoot_spec B (by omega) t.h _ hfne (fun n hn => ⟨(hf1 n hn).1, (hf1 n hn).2.1⟩) hf2
    have hl : buildRoot B t.h (applyBatch B t.h t.root adds) =
        buildRootF B (applyBatch B t.h t.root adds).length t.h (applyBatch B t.h t.root adds) := rfl
    have hlo := buildRootF_leafOK B (applyBatch B t.h t.root adds).length t.h _ (fun n hn => (hf1 n hn).2.2) hfne
    refine ⟨_, rfl, ⟨⟨a, Or.inr b⟩, hlo⟩, fun x => ?_⟩
    show x ∈ toList (buildRoot B t.h (applyBatch B t.h t.root adds)).2 (buildRoot B t.h (applyBatch B t.h t.root adds)).1 ↔ _
    rw [c]; exact hf3 x

end StrTree
