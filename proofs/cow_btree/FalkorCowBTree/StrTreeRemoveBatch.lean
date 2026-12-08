import FalkorCowBTree.StrTreeInv

/-!
# `Node::remove_batch` and its repair loops preserve the string-tree invariant

`PageTree::remove_batch` (`mod.rs`) and `Node::remove_batch`, `strip_empty`, `merge_underfull`,
`merge_underfull_below`, `combine_with_sibling` and `Node::combine` (`node.rs`), over the model of
`StrTreeModel.lean`.

Headline: `removeBatch_spec` (`PageTree::remove_batch` preserves `TInvL`, content = old minus batch, for every
fuel). Pieces: `rb_node` (`Node::remove_batch`, post `RbPost`), `rb_strip` (`strip_empty`), `rb_muLoop` /
`rb_mUB` / `rb_mergeUnderfull` (`merge_underfull`, `merge_underfull_below`), `rb_cws`
(`combine_with_sibling`), `rb_combine` (`Node::combine`), `rb_collapse` (root collapse).
-/

namespace StrTree
open StrLeaf

/-- A good child: well-formed in `[lo, hi)`, no empty leaf, every leaf within `LEAF_MAX`. -/
def rbQN (h : Nat) (lo hi : Option Tup) (n : SNode) : Prop := QT h lo hi n ∧ NE h n ∧ LeafOK h n

theorem rbQN_mono {h : Nat} {a b a' b' : Option Tup} {n : SNode} (hl : LoW a a') (hh : HiW b b')
    (hq : rbQN h a b n) : rbQN h a' b' n := ⟨QT_mono hl hh hq.1, hq.2⟩

/-- Weaken the child predicate of a chain, knowing only the children it holds. -/
theorem rb_chain_of_all {Q Q' : Option Tup → Option Tup → SNode → Prop} :
    ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK Q lo hi seps cs → (∀ c ∈ cs, ∀ a b, Q a b c → Q' a b c) → ChainK Q' lo hi seps cs
  | _, _, [], [n], h, hc => hc n (by simp) _ _ h
  | _, _, [], [], h, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], h, _ => by simp [ChainK] at h
  | _, _, s :: ss, n :: ns, h, hc =>
    ⟨h.1, h.2.1, hc n (by simp) _ _ h.2.2.1,
      rb_chain_of_all h.2.2.2 (fun c hcm => hc c (List.mem_cons_of_mem _ hcm))⟩

/-- The chain shape over `(child, slice)` pairs: the same separators, a slot predicate on each pair. -/
def RbPChain {β : Type} (R : Option Tup → Option Tup → SNode × β → Prop) :
    Option Tup → Option Tup → List Tup → List (SNode × β) → Prop
  | lo, hi, [], [p] => R lo hi p
  | lo, hi, s :: ss, p :: ps => LtB lo s ∧ HiOk hi s ∧ R lo (some s) p ∧ RbPChain R (some s) hi ss ps
  | _, _, _, _ => False

/-- Map a chain of pairs through `g`, slot by slot. -/
theorem rb_chain_mapP {β : Type} {Q Q' : Option Tup → Option Tup → SNode → Prop}
    {R : Option Tup → Option Tup → SNode × β → Prop} (g : SNode × β → SNode) :
    ∀ {lo hi : Option Tup} {seps : List Tup} (ps : List (SNode × β)),
    (∀ a b p, p ∈ ps → Q a b p.1 → R a b p → Q' a b (g p)) →
    ChainK Q lo hi seps (ps.map Prod.fst) → RbPChain R lo hi seps ps → ChainK Q' lo hi seps (ps.map g)
  | _, _, [], [], _, h, _ => by simp [ChainK] at h
  | _, _, [], [p], hg, h, h2 => by
    simp only [List.map_cons, List.map_nil, ChainK, RbPChain] at h h2 ⊢; exact hg _ _ p (by simp) h h2
  | _, _, [], _ :: _ :: _, _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], _, h, _ => by simp [ChainK] at h
  | _, _, s :: ss, p :: ps, hg, h, h2 => by
    simp only [List.map_cons, ChainK, RbPChain] at h h2 ⊢
    exact ⟨h.1, h.2.1, hg _ _ p (by simp) h.2.2.1 h2.2.2.1,
      rb_chain_mapP g ps (fun a b p' hp' => hg a b p' (List.mem_cons_of_mem _ hp')) h.2.2.2 h2.2.2.2⟩

/-- Add a slot-free property of every pair to a pair chain. -/
theorem rb_pchain_and {β : Type} {R : Option Tup → Option Tup → SNode × β → Prop} (S : SNode × β → Prop) :
    ∀ {lo hi : Option Tup} {seps : List Tup} {ps : List (SNode × β)},
    RbPChain R lo hi seps ps → (∀ p ∈ ps, S p) → RbPChain (fun a b p => R a b p ∧ S p) lo hi seps ps
  | _, _, [], [], h, _ => by simp [RbPChain] at h
  | _, _, [], [p], h, hs => ⟨h, hs p (by simp)⟩
  | _, _, [], _ :: _ :: _, h, _ => by simp [RbPChain] at h
  | _, _, _ :: _, [], h, _ => by simp [RbPChain] at h
  | _, _, s :: ss, p :: ps, h, hs =>
    ⟨h.1, h.2.1, ⟨h.2.2.1, hs p (by simp)⟩,
      rb_pchain_and S h.2.2.2 (fun q hq => hs q (List.mem_cons_of_mem _ hq))⟩

/-! ### The routing sweep -/

theorem rb_drop_eq (batch : List Tup) (s : Tup) :
    batch.drop (batch.takeWhile (fun e => tupLtB e s)).length = batch.dropWhile (fun e => tupLtB e s) := by
  have := List.takeWhile_append_dropWhile (p := fun e => tupLtB e s) (l := batch)
  have h2 : ((batch.takeWhile (fun e => tupLtB e s)) ++ (batch.dropWhile (fun e => tupLtB e s))).drop
      (batch.takeWhile (fun e => tupLtB e s)).length = batch.dropWhile (fun e => tupLtB e s) :=
    List.drop_left' rfl
  rwa [this] at h2

/-- Every slice the sweep hands out is a sub-list of the batch. -/
theorem rb_route_sublist : ∀ (seps : List Tup) (cs : List SNode) (batch : List Tup),
    ∀ p ∈ route seps cs batch, p.2.Sublist batch
  | _, [], _, p, hp => by simp [route] at hp
  | _, [_], batch, p, hp => by simp [route] at hp; subst hp; exact List.Sublist.refl _
  | seps, ch :: c2 :: cs, batch, p, hp => by
    simp only [route, List.mem_cons] at hp
    rcases hp with rfl | hp
    · exact List.takeWhile_sublist _
    · exact (rb_route_sublist _ _ _ p hp).trans (List.drop_sublist _ _)

theorem rb_dropWhile_ge (s : Tup) : ∀ l : List Tup, SB l → ∀ x ∈ l.dropWhile (fun e => tupLtB e s), ¬ TupLt x s
  | [], _, x, hx => by simp at hx
  | a :: l, hsb, x, hx => by
    by_cases ha : tupLtB a s = true
    · rw [List.dropWhile_cons, if_pos ha] at hx
      exact rb_dropWhile_ge s l (SB_cons.1 hsb).2 x hx
    · rw [List.dropWhile_cons, if_neg ha] at hx
      have ha' : ¬ TupLt a s := fun h => ha ((tupLtB_iff a s).2 h)
      rcases List.mem_cons.1 hx with rfl | hx
      · exact ha'
      · intro hlt
        exact ha' (TupLe_lt_trans ((SB_cons.1 hsb).1 x hx) hlt)

/-- **The slices of the sweep lie in the slots of their children**: slice `i` is in `[seps[i-1], seps[i])`. -/
theorem rb_route_chain : ∀ (seps : List Tup) (cs : List SNode) (batch : List Tup) (lo : Option Tup),
    cs.length = seps.length + 1 → SS seps → SB batch → (∀ s ∈ seps, LtB lo s) →
    (∀ t ∈ batch, LoOk lo t) →
    RbPChain (fun a b p => ∀ t ∈ p.2, InB a b t) lo none seps (route seps cs batch)
  | [], [], _, _, h, _, _, _, _ => by simp at h
  | [], [ch], batch, lo, _, _, _, _, hlo => by
    simp only [route, RbPChain]
    exact fun t ht => ⟨hlo t ht, HiOk_none t⟩
  | [], _ :: _ :: _, _, _, h, _, _, _, _ => by simp at h
  | _ :: _, [], _, _, h, _, _, _, _ => by simp at h
  | _ :: _, [_], _, _, h, _, _, _, _ => by simp at h
  | s :: ss, ch :: c2 :: cs, batch, lo, hlen, hss, hsb, hlt, hlo => by
    have hlen' : (c2 :: cs).length = ss.length + 1 := by simpa using hlen
    obtain ⟨hs1, hs2⟩ := List.pairwise_cons.1 hss
    simp only [route, List.head?_cons, Option.getD_some, List.tail_cons, RbPChain]
    refine ⟨hlt s (by simp), HiOk_none s, fun t ht => ⟨hlo t ((List.takeWhile_sublist _).subset ht), ?_⟩, ?_⟩
    · have := List.all_eq_true.1 List.all_takeWhile t ht
      exact HiOk_some.2 ((tupLtB_iff t s).1 this)
    · refine rb_route_chain ss (c2 :: cs) _ (some s) hlen' hs2 ?_ ?_ ?_
      · exact SB_sublist (List.drop_sublist _ _) hsb
      · intro s' hs'; exact LtB_some.2 (hs1 s' hs')
      · intro t ht
        rw [rb_drop_eq] at ht
        exact LoOk_some.2 (rb_dropWhile_ge s batch hsb t ht)

/-! ### `strip_empty` -/

/-- A drained node: an empty leaf page. -/
def RbDrn (n : SNode) : Prop := ∃ bb, n = .leaf bb ∧ ∃ ts, Valid bb ts ∧ ts = []

/-- What a child of the sweep's output is: drained, or good in its slot. -/
def rbKd (h : Nat) (lo hi : Option Tup) (n : SNode) : Prop := RbDrn n ∨ rbQN h lo hi n

theorem rb_drn_empty {n : SNode} (hd : RbDrn n) : isEmptyNode n = true := by
  obtain ⟨bb, rfl, ts, hv, rfl⟩ := hd
  simp [isEmptyNode, count_valid hv]

theorem rb_drn_toList {n : SNode} (hd : RbDrn n) (h : Nat) : toList h n = [] := by
  obtain ⟨bb, rfl, ts, hv, rfl⟩ := hd
  simp [toList_leaf, hv.entries]

theorem rb_qn_not_empty {h : Nat} {a b : Option Tup} {n : SNode} (hq : rbQN h a b n) : isEmptyNode n = false := by
  obtain ⟨⟨hw, _⟩, hne, _⟩ := hq
  cases n with
  | branch _ _ => rfl
  | leaf bb =>
    cases h with
    | zero =>
      obtain ⟨⟨ts, hv⟩, _⟩ := hw
      have h1 : entries bb ≠ [] := hne
      rw [hv.entries] at h1
      simp only [isEmptyNode, decide_eq_false_iff_not, count_valid hv]
      exact fun h0 => h1 (List.length_eq_zero_iff.1 h0)
    | succ _ => exact absurd hw (by simp [TWFn])

theorem rbKd_mono {h : Nat} {a b a' b' : Option Tup} {n : SNode} (hl : LoW a a') (hh : HiW b b')
    (hq : rbKd h a b n) : rbKd h a' b' n := hq.imp_right (rbQN_mono hl hh)

theorem rbKd_empty {h : Nat} {a b : Option Tup} {n : SNode} (hq : rbKd h a b n) :
    isEmptyNode n = true → RbDrn n := by
  intro he
  rcases hq with hd | hq
  · exact hd
  · rw [rb_qn_not_empty hq] at he; exact absurd he (by simp)

theorem rbKd_qn {h : Nat} {a b : Option Tup} {n : SNode} (hq : rbKd h a b n) (he : isEmptyNode n = false) :
    rbQN h a b n := by
  rcases hq with hd | hq
  · rw [rb_drn_empty hd] at he; exact absurd he (by simp)
  · exact hq

theorem rb_delAt_take {α} (l : List α) (i : Nat) : (delAt l i).take i = l.take i := by
  unfold delAt
  by_cases hl : i ≤ l.length
  · exact List.take_left' (by simp; omega)
  · have h1 : l.take i = l := List.take_of_length_le (by omega)
    have h2 : l.drop (i + 1) = [] := List.drop_eq_nil_of_le (by omega)
    simp [h1, h2]

theorem rb_take_succ_not_empty (cs : List SNode) (i : Nat) (hi : i < cs.length)
    (h1 : ∀ c ∈ cs.take i, isEmptyNode c = false) (h2 : isEmptyNode (cs.getD i default) = false) :
    ∀ c ∈ cs.take (i + 1), isEmptyNode c = false := by
  intro c hc
  rw [List.take_succ, List.getElem?_eq_getElem hi] at hc
  simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hc
  rcases hc with hc | rfl
  · exact h1 c hc
  · rw [getD_eq_get cs i hi] at h2; exact h2

/-- **`strip_empty`**: the surviving children are a good chain over the same bounds (or none survive),
    holding the same tuples. -/
theorem rb_strip (h : Nat) : ∀ (n : Nat) (lo hi : Option Tup) (seps : List Tup) (cs : List SNode) (i : Nat),
    cs.length - i = n → ChainK (rbKd h) lo hi seps cs → i ≤ cs.length →
    (∀ c ∈ cs.take i, isEmptyNode c = false) →
    ((stripEmpty seps cs i).2 = [] ∨ ChainK (rbQN h) lo hi (stripEmpty seps cs i).1 (stripEmpty seps cs i).2) ∧
    (((stripEmpty seps cs i).2.map (toList h)).flatten = (cs.map (toList h)).flatten) := by
  intro n
  induction n using Nat.strongRecOn with
  | _ n ih =>
  intro lo hi seps cs i hn hc hi1 hne
  have hlen := chainK_len hc
  rw [stripEmpty]
  by_cases hi2 : i < cs.length
  · simp only [hi2, dite_true]
    have hmem : isEmptyNode (cs.getD i default) = true → RbDrn (cs.getD i default) := by
      have := chainK_mem (P := fun c => isEmptyNode c = true → RbDrn c) (Q := rbKd h)
        (fun a b n hq => rbKd_empty hq) hc _ (getD_mem cs i hi2)
      exact this
    by_cases he : isEmptyNode (cs.getD i default) = true
    · simp only [he, if_true]
      have hd := hmem he
      have hflat : ((delAt cs i).map (toList h)).flatten = (cs.map (toList h)).flatten :=
        delAt_flatten (toList h) cs i hi2 (rb_drn_toList hd h)
      by_cases h2 : 2 ≤ cs.length
      · have hsne : seps.isEmpty = false := by
          cases seps with
          | nil => simp at hlen; omega
          | cons => rfl
        simp only [hsne, Bool.false_eq_true, ite_false]
        have hc' := chainK_delete (Q := rbKd h) (fun a b a' b' n hl hh hq => rbKd_mono hl hh hq) hc i h2 hi2
        have hlen' : (delAt cs i).length = cs.length - 1 := by
          simp [delAt]; omega
        have := ih (cs.length - 1 - i) (by omega) lo hi _ _ i (by omega) hc' (by omega)
          (by rw [rb_delAt_take]; exact hne)
        rw [hflat] at this
        exact this
      · have h1 : cs.length = 1 := by omega
        have hdel : delAt cs i = [] := by
          simp [delAt]; omega
        have hs : (if seps.isEmpty = true then seps else delAt seps (min i (seps.length - 1))) = [] := by
          have : seps = [] := by
            cases seps with
            | nil => rfl
            | cons => simp at hlen; omega
          simp [this]
        rw [hdel, hs]
        rw [stripEmpty]
        simp only [List.length_nil, Nat.not_lt_zero, dite_false]
        refine ⟨Or.inl trivial, ?_⟩
        rw [← hflat, hdel]
    · have he' : isEmptyNode (cs.getD i default) = false := by simpa using he
      simp only [he, Bool.false_eq_true, ite_false]
      exact ih (cs.length - (i + 1)) (by omega) lo hi seps cs (i + 1) rfl hc (by omega)
        (rb_take_succ_not_empty cs i hi2 hne he')
  · simp only [hi2, dite_false]
    refine ⟨Or.inr ?_, trivial⟩
    have hall : ∀ c ∈ cs, isEmptyNode c = false := by
      have : cs.take i = cs := List.take_of_length_le (by omega)
      rw [this] at hne; exact hne
    exact rb_chain_of_all hc (fun c hcm a b hq => rbKd_qn hq (hall c hcm))

/-! ### A branch is a chain of good children -/

theorem rb_seps_in (h : Nat) (lo hi : Option Tup) : ∀ (seps : List Tup) (cs : List SNode),
    ChainOf (TWFn h) (toList h) seps cs → (∀ c ∈ cs, toList h c ≠ []) →
    (∀ t ∈ (cs.map (toList h)).flatten, InB lo hi t) → ∀ s ∈ seps, LtB lo s ∧ HiOk hi s
  | [], [c], _, _, _, s, hs => by simp at hs
  | [], [], hc, _, _, _, _ => by simp [ChainOf] at hc
  | [], _ :: _ :: _, hc, _, _, _, _ => by simp [ChainOf] at hc
  | _ :: _, [], hc, _, _, _, _ => by simp [ChainOf] at hc
  | s :: ss, c :: cs', hc, hne, hin, s', hs' => by
    obtain ⟨_, h1, h2, h3⟩ := hc
    have hl := chain_len h3
    obtain ⟨c2, rest, rfl⟩ := List.exists_cons_of_ne_nil (show cs' ≠ [] by intro e; subst e; simp at hl)
    rcases List.mem_cons.1 hs' with rfl | hs'
    · obtain ⟨t0, ht0⟩ := List.exists_mem_of_ne_nil _ (hne c (by simp))
      obtain ⟨t1, ht1⟩ := List.exists_mem_of_ne_nil _ (hne c2 (by simp))
      have i0 := hin t0 (by simp [ht0])
      have i1 := hin t1 (by simp [ht1])
      refine ⟨fun l hl => ?_, fun u hu => ?_⟩
      · exact TupLt_of_le_lt ((tupLe_iff l t0).2 (i0.1 l hl)) (h1 t0 ht0)
      · exact TupLt_of_le_lt ((tupLe_iff s' t1).2 (h2 t1 (by simp [ht1]))) (i1.2 u hu)
    · refine rb_seps_in h lo hi ss (c2 :: rest) h3 (fun c' hc' => hne c' (List.mem_cons_of_mem _ hc')) ?_ s' hs'
      intro t ht
      exact hin t (by rw [List.map_cons, List.flatten_cons]; exact List.mem_append.2 (Or.inr ht))

/-- A chain with the tuples confined to `[lo, hi)`, and no empty child, is a chain over `[lo, hi)`. -/
theorem rb_chain_bound {h : Nat} {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (hc : ChainK (QT h) none none seps cs) (hne : ∀ c ∈ cs, NE h c)
    (hin : ∀ t ∈ (cs.map (toList h)).flatten, InB lo hi t) : ChainK (QT h) lo hi seps cs := by
  have h1 := (chainK_iff_chainOf (P := TWFn h) (tl := toList h)).1 hc
  exact (chainK_iff_chainOf (P := TWFn h) (tl := toList h)).2
    ⟨h1.1, h1.2.1, rb_seps_in h lo hi seps cs h1.2.1 (fun c hc' => NE_toList_ne h c (hne c hc')) hin, hin⟩

/-- **A good branch is a good chain** (over its own bounds), and conversely. -/
theorem rb_branch_iff {h : Nat} {lo hi : Option Tup} {seps : List Tup} {cs : List SNode} :
    rbQN (h + 1) lo hi (.branch seps cs) ↔ ChainK (rbQN h) lo hi seps cs := by
  constructor
  · rintro ⟨⟨hw, hin⟩, ⟨hne, hnec⟩, hlo⟩
    have hC := twfn_branch.1 hw
    have hb := rb_chain_bound hC hnec (by simpa [toList] using hin)
    exact rb_chain_of_all hb (fun c hcm a b hq => ⟨hq, hnec c hcm, hlo c hcm⟩)
  · intro hc
    have hq : ChainK (QT h) lo hi seps cs := rb_chain_of_all hc (fun c _ a b hq => hq.1)
    have hlen := chainK_len hc
    refine ⟨qt_branch hq, ⟨?_, fun c hcm => ?_⟩, fun c hcm => ?_⟩
    · intro e; subst e; simp at hlen
    · exact (chainK_mem (P := NE h) (fun a b n hq => hq.2.1) hc c hcm)
    · exact (chainK_mem (P := LeafOK h) (fun a b n hq => hq.2.2) hc c hcm)

/-! ### `Node::combine` -/

/-- What `Node::combine` hands back for two siblings in `[lo, sep)` and `[sep, hi)`: one good node, or a
    good two-node chain, holding the siblings' tuples in order. -/
def RbComb (h : Nat) (lo hi : Option Tup) (a b : SNode) : PCombined SNode Tup → Prop
  | .one m => rbQN h lo hi m ∧ toList h m = toList h a ++ toList h b
  | .two l s r => ChainK (rbQN h) lo hi [s] [l, r] ∧ toList h l ++ toList h r = toList h a ++ toList h b

theorem rb_leaf_qn {p : List Nat} {t : List Tup} {lo hi : Option Tup} (hv : Valid p t) (hne : t ≠ [])
    (hl : t.length ≤ LEAF_MAX) (hd : ∀ x ∈ t, x.2 < W64) (hin : ∀ x ∈ t, InB lo hi x) :
    rbQN 0 lo hi (.leaf p) := by
  have he : entries p = t := hv.entries
  refine ⟨⟨⟨⟨t, hv⟩, by rw [he]; exact hd⟩, ?_⟩, ?_, ?_⟩
  · rw [toList_leaf, he]; exact hin
  · show entries p ≠ []
    rw [he]; exact hne
  · show (entries p).length ≤ LEAF_MAX
    rw [he]; exact hl

theorem rb_combine_leaf {pa pb : List Nat} {lo hi : Option Tup} {sep : Tup}
    (ha : rbQN 0 lo (some sep) (.leaf pa)) (hb : rbQN 0 (some sep) hi (.leaf pb))
    (hlo : LtB lo sep) (hhi : HiOk hi sep) :
    RbComb 0 lo hi (.leaf pa) (.leaf pb) ((StrLeaf.combine pa pb).map SNode.leaf) := by
  obtain ⟨⟨⟨⟨ta, hva⟩, hda⟩, hina⟩, hnea, hlea⟩ := ha
  obtain ⟨⟨⟨⟨tb, hvb⟩, hdb⟩, hinb⟩, hneb, hleb⟩ := hb
  have ea : entries pa = ta := hva.entries
  have eb : entries pb = tb := hvb.entries
  have hnea' : ta ≠ [] := by rw [← ea]; exact hnea
  have hneb' : tb ≠ [] := by rw [← eb]; exact hneb
  have hlea' : ta.length ≤ LEAF_MAX := by rw [← ea]; exact hlea
  have hleb' : tb.length ≤ LEAF_MAX := by rw [← eb]; exact hleb
  rw [toList_leaf] at hina hinb
  rw [ea] at hina hda; rw [eb] at hinb hdb
  have hab : SS (ta ++ tb) := by
    refine List.pairwise_append.2 ⟨hva.ss, hvb.ss, fun x hx y hy => ?_⟩
    exact TupLt_of_lt_notLt (HiOk_some.1 (hina x hx).2) (LoOk_some.1 (hinb y hy).1)
  have hall : ∀ x ∈ ta ++ tb, InB lo hi x ∧ x.2 < W64 := by
    intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · exact ⟨InB_mono (LoW_refl lo) (HiW_of_lt hhi) (hina x hx), hda x hx⟩
    · exact ⟨InB_mono (LoW_of_lt hlo) (HiW_refl hi) (hinb x hx), hdb x hx⟩
  obtain ⟨hone, htwo⟩ := combine_valid hva hvb hab hlea' hleb'
  rcases hc : StrLeaf.combine pa pb with p | ⟨p, x, q⟩
  · obtain ⟨hv, hg⟩ := hone p hc
    obtain ⟨_, hne, hl⟩ := hg (fun h0 => hnea' (List.append_eq_nil_iff.1 h0).1)
    simp only [PCombined.map_one, RbComb, toList_leaf, ea, eb]
    exact ⟨rb_leaf_qn hv hne hl (fun x hx => (hall x hx).2) (fun x hx => (hall x hx).1), by rw [hv.entries]⟩
  · obtain ⟨t1, t2, ⟨hv1, hn1, hl1⟩, ⟨hv2, hn2, hl2⟩, heq, x', xs, rfl, rfl⟩ := htwo p x q hc
    simp only [PCombined.map_two, RbComb, toList_leaf, hv1.entries, hv2.entries, ea, eb, heq]
    refine ⟨?_, trivial⟩
    have hs : SS (t1 ++ (x :: xs)) := by rw [heq]; exact hab
    obtain ⟨hs1, hs2, hs3⟩ := List.pairwise_append.1 hs
    obtain ⟨hx1, hx2⟩ := List.pairwise_cons.1 hs2
    have hm1 : ∀ y ∈ t1, y ∈ ta ++ tb := fun y hy => heq ▸ List.mem_append_left _ hy
    have hm2 : ∀ y ∈ x :: xs, y ∈ ta ++ tb := fun y hy => heq ▸ List.mem_append_right _ hy
    obtain ⟨y0, hy0⟩ := List.exists_mem_of_ne_nil _ hn1
    have hy0x : TupLt y0 x := hs3 y0 hy0 x (by simp)
    show LtB lo x ∧ HiOk hi x ∧ rbQN 0 lo (some x) (.leaf p) ∧ rbQN 0 (some x) hi (.leaf q)
    refine ⟨fun l hl => ?_, (hall x (hm2 x (by simp))).1.2, ?_, ?_⟩
    · exact TupLt_of_le_lt ((tupLe_iff l y0).2 ((hall y0 (hm1 y0 hy0)).1.1 l hl)) hy0x
    · exact rb_leaf_qn hv1 hn1 hl1 (fun y hy => (hall y (hm1 y hy)).2)
        (fun y hy => ⟨(hall y (hm1 y hy)).1.1, HiOk_some.2 (hs3 y hy x (by simp))⟩)
    · refine rb_leaf_qn hv2 hn2 hl2 (fun y hy => (hall y (hm2 y hy)).2) (fun y hy => ⟨LoOk_some.2 ?_, (hall y (hm2 y hy)).1.2⟩)
      rcases List.mem_cons.1 hy with rfl | hy
      · exact TupLt_irrefl _
      · exact TupLt_asymm' (hx1 y hy)

/-- **`Node::combine` of two siblings** is one good node or a good pair, with the siblings' tuples. -/
theorem rb_combine (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (lo hi : Option Tup) (sep : Tup) (a b : SNode),
    rbQN h lo (some sep) a → rbQN h (some sep) hi b → LtB lo sep → HiOk hi sep →
    RbComb h lo hi a b (nodeCombine B a sep b)
  | 0, lo, hi, sep, .leaf pa, .leaf pb, ha, hb, hlo, hhi => by
    simpa [nodeCombine] using rb_combine_leaf ha hb hlo hhi
  | 0, _, _, _, .branch _ _, _, ha, _, _, _ => absurd ha.1.1 (by simp [TWFn])
  | 0, _, _, _, .leaf _, .branch _ _, _, hb, _, _ => absurd hb.1.1 (by simp [TWFn])
  | h + 1, _, _, _, .leaf _, _, ha, _, _, _ => absurd ha.1.1 (by simp [TWFn])
  | h + 1, _, _, _, .branch _ _, .leaf _, _, hb, _, _ => absurd hb.1.1 (by simp [TWFn])
  | h + 1, lo, hi, sep, .branch s1 c1, .branch s2 c2, ha, hb, hlo, hhi => by
    have ca := rb_branch_iff.1 ha
    have cb := rb_branch_iff.1 hb
    have hall : ChainK (rbQN h) lo hi (s1 ++ sep :: s2) (c1 ++ c2) :=
      (chainK_append_iff (chainK_len ca)).2 ⟨ca, cb, hlo, hhi⟩
    have hlen := chainK_len hall
    have hcont : ∀ (ss : List Tup) (cs : List SNode), cs = c1 ++ c2 →
        toList (h + 1) (.branch ss cs) = toList (h + 1) (.branch s1 c1) ++ toList (h + 1) (.branch s2 c2) := by
      intro ss cs hcs; subst hcs; simp [toList_branch]
    unfold nodeCombine
    by_cases hle : (c1 ++ c2).length ≤ B
    · simp only [hle, ite_true, RbComb]
      exact ⟨rb_branch_iff.2 hall, hcont _ _ rfl⟩
    · simp only [hle, ite_false, RbComb]
      have hl2 : B + 1 ≤ (c1 ++ c2).length := by omega
      obtain ⟨k1, k2, k3, k4⟩ := chainK_split hall ((c1 ++ c2).length / 2) (by omega) (by omega)
      refine ⟨⟨k3, k4, rb_branch_iff.2 k1, rb_branch_iff.2 k2⟩, ?_⟩
      simp only [toList_branch]
      rw [← List.flatten_append, ← List.map_append, List.take_append_drop]
      simp [toList_branch]

/-! ### `combine_with_sibling` -/

/-- `combine_with_sibling`'s body once the pair `(li, ri)` is chosen. -/
def rbCwsAt (B : Nat) (seps : List Tup) (cs : List SNode) (li ri : Nat) : List Tup × List SNode × Nat :=
  match nodeCombine B (cs.getD li default) (seps.getD li default) (cs.getD ri default) with
  | .one m => (delAt seps li, delAt (setAt cs li m) ri, li)
  | .two l s r => (setAt seps li s, setAt (setAt cs li l) ri r, ri)

theorem rb_cws_eq (B : Nat) (seps : List Tup) (cs : List SNode) (ci : Nat) :
    combineWithSibling B seps cs ci =
      rbCwsAt B seps cs (if ci + 1 < cs.length then ci else ci - 1) (if ci + 1 < cs.length then ci + 1 else ci) := rfl

theorem rb_setAt_pair (cs : List SNode) (li : Nat) (l r : SNode) (hli : li + 1 < cs.length) :
    setAt (setAt cs li l) (li + 1) r = cs.take li ++ [l, r] ++ cs.drop (li + 2) := by
  have h1 : (cs.take li).length = li := by simp; omega
  simp only [setAt, List.take_append, List.drop_append, h1, List.length_take]
  have h2 : (cs.take li).take (li + 1) = cs.take li := List.take_of_length_le (by omega)
  have h3 : (cs.take li).drop (li + 2) = [] := List.drop_eq_nil_of_le (by omega)
  simp [h2, h3, List.drop_drop, Nat.add_comm, Nat.add_left_comm]

theorem rb_delAt_setAt (cs : List SNode) (li : Nat) (m : SNode) (hli : li + 1 < cs.length) :
    delAt (setAt cs li m) (li + 1) = cs.take li ++ [m] ++ cs.drop (li + 2) := by
  have h1 : (cs.take li).length = li := by simp; omega
  simp only [delAt, setAt, List.take_append, List.drop_append, h1, List.length_take]
  have h2 : (cs.take li).take (li + 1) = cs.take li := List.take_of_length_le (by omega)
  have h3 : (cs.take li).drop (li + 1 + 1) = [] := List.drop_eq_nil_of_le (by omega)
  simp [h2, h3, List.drop_drop, Nat.add_comm, Nat.add_left_comm]

theorem rb_splice_flat (f : SNode → List Tup) (cs : List SNode) (li : Nat) (hli : li + 1 < cs.length)
    (ms : List SNode)
    (hms : (ms.map f).flatten = f (cs.getD li default) ++ f (cs.getD (li + 1) default)) :
    ((cs.take li ++ ms ++ cs.drop (li + 2)).map f).flatten = (cs.map f).flatten := by
  have hd : cs.drop li = cs.getD li default :: cs.getD (li + 1) default :: cs.drop (li + 2) := by
    rw [getD_eq_get cs li (by omega), getD_eq_get cs (li + 1) hli,
      List.drop_eq_getElem_cons (by omega), List.drop_eq_getElem_cons (by omega)]
  have hc : cs = cs.take li ++ (cs.getD li default :: cs.getD (li + 1) default :: cs.drop (li + 2)) := by
    conv => lhs; rw [← List.take_append_drop li cs, hd]
  have hrhs : (cs.map f).flatten = ((cs.take li).map f).flatten ++ (f (cs.getD li default) ++
      f (cs.getD (li + 1) default)) ++ ((cs.drop (li + 2)).map f).flatten := by
    conv => lhs; rw [hc]
    simp [List.append_assoc]
  rw [hrhs]
  simp only [List.map_append, List.flatten_append, hms]

/-- **`combine_with_sibling`**: the repaired child list is still a good chain over the same bounds,
    holding the same tuples. -/
theorem rb_cws (B : Nat) (hB : 4 ≤ B) (h : Nat) {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (hc : ChainK (rbQN h) lo hi seps cs) (ci : Nat) (h2 : 2 ≤ cs.length) (hci : ci < cs.length) :
    ChainK (rbQN h) lo hi (combineWithSibling B seps cs ci).1 (combineWithSibling B seps cs ci).2.1 ∧
    (((combineWithSibling B seps cs ci).2.1.map (toList h)).flatten = (cs.map (toList h)).flatten) := by
  have core : ∀ li, li + 1 < cs.length →
      ChainK (rbQN h) lo hi (rbCwsAt B seps cs li (li + 1)).1 (rbCwsAt B seps cs li (li + 1)).2.1 ∧
      (((rbCwsAt B seps cs li (li + 1)).2.1.map (toList h)).flatten = (cs.map (toList h)).flatten) := by
    intro li hli
    obtain ⟨m1, m2, q1, q2, l1, h2', hctx⟩ := chainK_window li hc hli
    have hcomb := rb_combine B hB h m1 m2 _ _ _ q1 q2 l1 h2'
    unfold rbCwsAt
    rcases hn : nodeCombine B (cs.getD li default) (seps.getD li default) (cs.getD (li + 1) default) with m | ⟨l, s, r⟩
    · rw [hn] at hcomb
      simp only [RbComb] at hcomb
      obtain ⟨hq, hct⟩ := hcomb
      have := hctx [] [m] hq
      simp only [rb_delAt_setAt cs li m hli]
      refine ⟨by simpa [delAt] using this, ?_⟩
      exact rb_splice_flat (toList h) cs li hli [m] (by simpa using hct)
    · rw [hn] at hcomb
      simp only [RbComb] at hcomb
      obtain ⟨hq, hct⟩ := hcomb
      have := hctx [s] [l, r] hq
      simp only [rb_setAt_pair cs li l r hli]
      refine ⟨?_, ?_⟩
      · have e : setAt seps li s = seps.take li ++ [s] ++ seps.drop (li + 1) := by simp [setAt]
        simpa [e] using this
      · exact rb_splice_flat (toList h) cs li hli [l, r] (by simpa using hct)
  rw [rb_cws_eq]
  by_cases hc1 : ci + 1 < cs.length
  · simp only [hc1, ite_true]
    exact core ci hc1
  · simp only [hc1, ite_false]
    have := core (ci - 1) (by omega)
    have e : ci - 1 + 1 = ci := by omega
    rw [e] at this
    exact this

/-! ### `merge_underfull` and `merge_underfull_below` -/

/-- Element-wise: each new child is the old one or its image under `f`. -/
def RbRel (f : SNode → SNode) : List SNode → List SNode → Prop
  | [], [] => True
  | c :: cs, c' :: cs' => (c' = c ∨ c' = f c) ∧ RbRel f cs cs'
  | _, _ => False

theorem rbRel_refl (f : SNode → SNode) : ∀ l : List SNode, RbRel f l l
  | [] => trivial
  | _ :: l => ⟨Or.inl rfl, rbRel_refl f l⟩

theorem rbRel_map (f : SNode → SNode) : ∀ l : List SNode, RbRel f l (l.map f)
  | [] => trivial
  | _ :: l => ⟨Or.inr rfl, rbRel_map f l⟩

theorem rbRel_append (f : SNode → SNode) : ∀ (a a' b b' : List SNode),
    RbRel f a a' → RbRel f b b' → RbRel f (a ++ b) (a' ++ b')
  | [], [], _, _, _, hb => hb
  | [], _ :: _, _, _, h, _ => absurd h (by simp [RbRel])
  | _ :: _, [], _, _, h, _ => absurd h (by simp [RbRel])
  | _ :: a, _ :: a', b, b', ha, hb => ⟨ha.1, rbRel_append f a a' b b' ha.2 hb⟩

theorem rbRel_mapRange (f : SNode → SNode) (cs : List SNode) (left n : Nat) :
    RbRel f cs (mapRange f cs left n) := by
  have h : cs = cs.take left ++ (cs.drop left).take n ++ cs.drop (left + n) := by
    rw [List.append_assoc, ← List.drop_drop, List.take_append_drop, List.take_append_drop]
  unfold mapRange
  conv => lhs; rw [h]
  exact rbRel_append f _ _ _ _ (rbRel_append f _ _ _ _ (rbRel_refl f _) (rbRel_map f _)) (rbRel_refl f _)

theorem rb_chain_rel {Q : Option Tup → Option Tup → SNode → Prop} {f : SNode → SNode}
    (hf : ∀ a b c, Q a b c → Q a b (f c)) :
    ∀ {lo hi : Option Tup} {seps : List Tup} {cs cs' : List SNode},
    ChainK Q lo hi seps cs → RbRel f cs cs' → ChainK Q lo hi seps cs'
  | _, _, [], [], _, h, _ => by simp [ChainK] at h
  | _, _, [], [c], [], _, hr => by simp [RbRel] at hr
  | _, _, [], [c], [c'], h, hr => by
    obtain ⟨hr1, _⟩ := hr
    rcases hr1 with rfl | rfl
    · exact h
    · exact hf _ _ _ h
  | _, _, [], [c], _ :: _ :: _, _, hr => by simp [RbRel] at hr
  | _, _, [], _ :: _ :: _, _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], _, h, _ => by simp [ChainK] at h
  | _, _, s :: ss, c :: cs, [], _, hr => by simp [RbRel] at hr
  | _, _, s :: ss, c :: cs, c' :: cs', h, hr => by
    obtain ⟨hr1, hr2⟩ := hr
    refine ⟨h.1, h.2.1, ?_, rb_chain_rel hf h.2.2.2 hr2⟩
    rcases hr1 with rfl | rfl
    · exact h.2.2.1
    · exact hf _ _ _ h.2.2.1

theorem rb_rel_flat (h : Nat) (f : SNode → SNode) :
    ∀ {cs cs' : List SNode}, RbRel f cs cs' → (∀ c ∈ cs, toList h (f c) = toList h c) →
    (cs'.map (toList h)).flatten = (cs.map (toList h)).flatten
  | [], [], _, _ => rfl
  | [], _ :: _, hr, _ => absurd hr (by simp [RbRel])
  | _ :: _, [], hr, _ => absurd hr (by simp [RbRel])
  | c :: cs, c' :: cs', hr, hf => by
    obtain ⟨hr1, hr2⟩ := hr
    simp only [List.map_cons, List.flatten_cons]
    rw [rb_rel_flat h f hr2 (fun x hx => hf x (List.mem_cons_of_mem _ hx))]
    rcases hr1 with rfl | rfl
    · rfl
    · rw [hf c (by simp)]

/-- **The `merge_underfull` loop**, for a repair `f` of the children that keeps them good and keeps
    their tuples: the child list stays a good chain with the same tuples, for every fuel. -/
theorem rb_muLoop (B : Nat) (hB : 4 ≤ B) (h : Nat) (f : SNode → SNode)
    (hf : ∀ lo hi n, rbQN h lo hi n → rbQN h lo hi (f n) ∧ toList h (f n) = toList h n) :
    ∀ (fuel : Nat) {lo hi : Option Tup} (seps : List Tup) (cs : List SNode) (i : Nat),
    ChainK (rbQN h) lo hi seps cs →
    ChainK (rbQN h) lo hi (muLoop B f fuel seps cs i).1 (muLoop B f fuel seps cs i).2 ∧
    (((muLoop B f fuel seps cs i).2.map (toList h)).flatten = (cs.map (toList h)).flatten)
  | 0, _, _, seps, cs, i, hc => by simp only [muLoop]; exact ⟨hc, trivial⟩
  | fuel + 1, lo, hi, seps, cs, i, hc => by
    simp only [muLoop]
    by_cases hg : 1 < cs.length ∧ i < cs.length
    · simp only [hg, and_self, ite_true]
      have hcws := rb_cws B hB h hc i (by omega) hg.2
      have hflatf : ∀ c ∈ (combineWithSibling B seps cs i).2.1, toList h (f c) = toList h c := by
        intro c hcm
        exact (chainK_mem (P := fun c => toList h (f c) = toList h c)
          (fun a b n hq => (hf a b n hq).2) hcws.1 c hcm)
      by_cases hu : nodeIsUnderfull B (cs.getD i default) = true
      · simp only [hu, ite_true]
        have hmr : ∀ l n, ChainK (rbQN h) lo hi (combineWithSibling B seps cs i).1
            (mapRange f (combineWithSibling B seps cs i).2.1 l n) ∧
            (((mapRange f (combineWithSibling B seps cs i).2.1 l n).map (toList h)).flatten =
              (cs.map (toList h)).flatten) := fun l n =>
          ⟨rb_chain_rel (f := f) (fun a b c hq => (hf a b c hq).1) hcws.1 (rbRel_mapRange f _ l n),
            (rb_rel_flat h f (rbRel_mapRange f _ l n) hflatf).trans hcws.2⟩
        exact ⟨(rb_muLoop B hB h f hf fuel _ _ _ (hmr _ _).1).1,
          ((rb_muLoop B hB h f hf fuel _ _ _ (hmr _ _).1).2).trans (hmr _ _).2⟩
      · simp only [hu]
        exact rb_muLoop B hB h f hf fuel _ _ _ hc
    · simp only [hg, ite_false]
      exact ⟨hc, trivial⟩

/-- **`merge_underfull_below`** keeps a node good and keeps its tuples. -/
theorem rb_mUB (B : Nat) (hB : 4 ≤ B) (fuel : Nat) :
    ∀ (h : Nat) (lo hi : Option Tup) (n : SNode), rbQN h lo hi n →
    rbQN h lo hi (mergeUnderfullBelow B fuel h n) ∧ toList h (mergeUnderfullBelow B fuel h n) = toList h n
  | 0, lo, hi, n, hq => by cases n <;> exact ⟨hq, rfl⟩
  | h + 1, lo, hi, .leaf b, hq => ⟨hq, rfl⟩
  | h + 1, lo, hi, .branch seps cs, hq => by
    simp only [mergeUnderfullBelow]
    by_cases hany : cs.any (nodeIsUnderfull B) = true
    · simp only [hany, ite_true]
      have hc := rb_branch_iff.1 hq
      have hr := rb_muLoop B hB h (mergeUnderfullBelow B fuel h) (rb_mUB B hB fuel h) fuel seps cs 0 hc
      exact ⟨rb_branch_iff.2 hr.1, by simp only [toList_branch]; rw [hr.2]⟩
    · simp only [hany]
      exact ⟨hq, rfl⟩

/-- **`merge_underfull`** on the children of a node of height `h + 1`. -/
theorem rb_mergeUnderfull (B : Nat) (hB : 4 ≤ B) (fuel h : Nat) {lo hi : Option Tup} {seps : List Tup}
    {cs : List SNode} (hc : ChainK (rbQN h) lo hi seps cs) :
    ChainK (rbQN h) lo hi (mergeUnderfull B fuel h seps cs).1 (mergeUnderfull B fuel h seps cs).2 ∧
    (((mergeUnderfull B fuel h seps cs).2.map (toList h)).flatten = (cs.map (toList h)).flatten) :=
  rb_muLoop B hB h (mergeUnderfullBelow B fuel h) (rb_mUB B hB fuel h) fuel seps cs 0 hc

/-! ### Slices belong to their children -/

theorem rb_pchain_in : ∀ {lo hi : Option Tup} {seps : List Tup} {ps : List (SNode × List Tup)},
    RbPChain (fun a b p => ∀ t ∈ p.2, InB a b t) lo hi seps ps → ∀ t ∈ (ps.map Prod.snd).flatten, InB lo hi t
  | _, _, [], [], h, _, _ => by simp [RbPChain] at h
  | _, _, [], [p], h, t, ht => by
    simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil] at ht
    exact h t ht
  | _, _, [], _ :: _ :: _, h, _, _ => by simp [RbPChain] at h
  | _, _, _ :: _, [], h, _, _ => by simp [RbPChain] at h
  | _, _, s :: ss, p :: ps, h, t, ht => by
    simp only [List.map_cons, List.flatten_cons, List.mem_append] at ht
    rcases ht with ht | ht
    · exact InB_mono (LoW_refl _) (HiW_of_lt h.2.1) (h.2.2.1 t ht)
    · exact InB_mono (LoW_of_lt h.1) (HiW_refl _) (rb_pchain_in h.2.2.2 t ht)

/-- **A removed tuple that is in a child is in that child's slice**: the slices partition the batch by
    slot, and the children's tuples lie in their slots. -/
theorem rb_same (h : Nat) : ∀ {lo hi : Option Tup} {seps : List Tup} {ps : List (SNode × List Tup)},
    ChainK (rbQN h) lo hi seps (ps.map Prod.fst) →
    RbPChain (fun a b p => ∀ t ∈ p.2, InB a b t) lo hi seps ps →
    ∀ t p0, p0 ∈ ps → t ∈ toList h p0.1 → t ∈ (ps.map Prod.snd).flatten → t ∈ p0.2
  | _, _, [], [], hc, _, _, _, _, _, _ => by simp [ChainK] at hc
  | _, _, [], [p], _, _, t, p0, hp0, _, ht => by
    simp only [List.mem_singleton] at hp0; subst hp0
    simpa using ht
  | _, _, [], _ :: _ :: _, hc, _, _, _, _, _, _ => by simp [ChainK] at hc
  | _, _, _ :: _, [], hc, _, _, _, _, _, _ => by simp [ChainK] at hc
  | _, _, s :: ss, p :: ps, hc, hp, t, p0, hp0, ht0, ht => by
    simp only [List.map_cons, ChainK] at hc
    simp only [RbPChain] at hp
    have hq : ChainK (QT h) (some s) _ ss (ps.map Prod.fst) :=
      rb_chain_of_all hc.2.2.2 (fun c _ a b hq => hq.1)
    have hin := (chainK_iff_chainOf (P := TWFn h) (tl := toList h)).1 hq |>.2.2.2
    have hrest : ∀ p1 ∈ ps, ∀ t ∈ toList h p1.1, InB (some s) _ t := fun p1 hp1 t ht1 =>
      hin t (List.mem_flatten.2 ⟨toList h p1.1, List.mem_map.2 ⟨p1.1, List.mem_map.2 ⟨p1, hp1, rfl⟩, rfl⟩, ht1⟩)
    simp only [List.map_cons, List.flatten_cons, List.mem_append] at ht
    rcases List.mem_cons.1 hp0 with rfl | hp0
    · rcases ht with ht | ht
      · exact ht
      · have := rb_pchain_in hp.2.2.2 t ht
        exact absurd (HiOk_some.1 (hc.2.2.1.1.2 t ht0).2) (LoOk_some.1 this.1)
    · have hi0 := hrest p0 hp0 t ht0
      rcases ht with ht | ht
      · exact absurd (HiOk_some.1 (hp.2.2.1 t ht).2) (LoOk_some.1 hi0.1)
      · exact rb_same h hc.2.2.2 hp.2.2.2 t p0 hp0 ht0 ht

/-! ### `Node::remove_batch` -/

/-- **What `Node::remove_batch` returns** for a node `n` of height `h` and the batch `rms`: its tuples are
    exactly the old ones minus the batch, and the node is either *drained* (an empty leaf page, which the
    parent's `strip_empty` drops, or the root becomes the empty tree), or well-formed (`TWFn`), with no
    empty leaf (`NE`) and every leaf page within `LEAF_MAX` (`LeafOK`). -/
def RbPost (h : Nat) (rms : List Tup) (n n' : SNode) : Prop :=
  (∀ t, t ∈ toList h n' ↔ (t ∈ toList h n ∧ t ∉ rms)) ∧ (RbDrn n' ∨ (TWFn h n' ∧ NE h n' ∧ LeafOK h n'))

theorem rb_leaf (b : List Nat) (rms : List Tup) (hw : TWFn 0 (.leaf b)) (hl : LeafOK 0 (.leaf b)) (hsb : SB rms) :
    RbPost 0 rms (.leaf b) (.leaf (StrLeaf.removeBatch b rms)) := by
  obtain ⟨⟨ts, hv⟩, hd⟩ := hw
  have eb : entries b = ts := hv.entries
  have hl' : ts.length ≤ LEAF_MAX := by have : (entries b).length ≤ LEAF_MAX := hl; rwa [eb] at this
  obtain ⟨R, hM, hvR⟩ := removeBatch_valid hv hsb
  have eR : entries (StrLeaf.removeBatch b rms) = R := hvR.entries
  have hcont : ∀ t, t ∈ toList 0 (.leaf (StrLeaf.removeBatch b rms)) ↔ (t ∈ toList 0 (.leaf b) ∧ t ∉ rms) := by
    intro t
    simp only [toList_leaf, eR, eb]
    simpa using hM.2 t
  refine ⟨hcont, ?_⟩
  by_cases hR : R = []
  · exact Or.inl ⟨_, rfl, R, hvR, hR⟩
  · refine Or.inr ⟨⟨⟨R, hvR⟩, ?_⟩, ?_, ?_⟩
    · intro t ht
      rw [eR] at ht
      exact hd t (by rw [eb]; exact ((hM.2 t).1 ht).1)
    · show entries _ ≠ []
      rw [eR]; exact hR
    · show (entries _).length ≤ LEAF_MAX
      rw [eR]
      have hnd : R.Nodup := List.Pairwise.imp (fun h => fun e => by subst e; exact TupLt_irrefl _ h) hM.1
      have := hnd.length_le_of_subset (fun x hx => ((hM.2 x).1 hx).1)
      omega

theorem rb_mem_flat_fst {f : SNode → List Tup} {ps : List (SNode × List Tup)} {cs : List SNode}
    (h : ps.map Prod.fst = cs) (t : Tup) : t ∈ (cs.map f).flatten ↔ ∃ p ∈ ps, t ∈ f p.1 := by
  subst h
  simp only [List.map_map, List.mem_flatten, List.mem_map, Function.comp_apply]
  constructor
  · rintro ⟨l, ⟨p, hp, rfl⟩, ht⟩; exact ⟨p, hp, ht⟩
  · rintro ⟨p, hp, ht⟩; exact ⟨f p.1, ⟨p, hp, rfl⟩, ht⟩

theorem rb_mem_flat_map {f : SNode → List Tup} {ps : List (SNode × List Tup)} (g : SNode × List Tup → SNode)
    (t : Tup) : t ∈ ((ps.map g).map f).flatten ↔ ∃ p ∈ ps, t ∈ f (g p) := by
  simp only [List.map_map, List.mem_flatten, List.mem_map, Function.comp_apply]
  constructor
  · rintro ⟨l, ⟨p, hp, rfl⟩, ht⟩; exact ⟨p, hp, ht⟩
  · rintro ⟨p, hp, ht⟩; exact ⟨f (g p), ⟨p, hp, rfl⟩, ht⟩

/-- The tail of `Node::remove_batch`: `strip_empty`, the all-drained collapse to an empty leaf, and
    `merge_underfull`. -/
theorem rb_finish (B : Nat) (hB : 4 ≤ B) (fuel h : Nat) (seps : List Tup) (cs : List SNode) (rms : List Tup)
    (kids : List SNode) (hkd : ChainK (rbKd h) none none seps kids)
    (hflat : ∀ t, t ∈ (kids.map (toList h)).flatten ↔ (t ∈ (cs.map (toList h)).flatten ∧ t ∉ rms)) :
    RbPost (h + 1) rms (.branch seps cs)
      (let st := stripEmpty seps kids 0
       if st.2 = [] then SNode.leaf StrLeaf.empty
       else
         let mu := mergeUnderfull B fuel h st.1 st.2
         SNode.branch mu.1 mu.2) := by
  obtain ⟨hs1, hs2⟩ := rb_strip h _ none none seps kids 0 rfl hkd (Nat.zero_le _) (by simp)
  by_cases hst : (stripEmpty seps kids 0).2 = []
  · simp only [hst, ite_true]
    refine ⟨fun t => ?_, Or.inl ⟨StrLeaf.empty, rfl, [], empty_valid, rfl⟩⟩
    have h0 : (kids.map (toList h)).flatten = [] := by rw [← hs2, hst]; rfl
    have := hflat t
    rw [h0] at this
    simp only [toList_leaf, StrLeaf.empty_eq, entries_nil, List.not_mem_nil, false_iff]
    intro hm
    exact absurd (this.2 hm) (by simp)
  · simp only [hst, ite_false]
    have hchain := hs1.resolve_left hst
    obtain ⟨hm1, hm2⟩ := rb_mergeUnderfull B hB fuel h hchain
    have hq := rb_branch_iff.2 hm1
    refine ⟨fun t => ?_, Or.inr ⟨hq.1.1, hq.2.1, hq.2.2⟩⟩
    show t ∈ ((mergeUnderfull B fuel h _ _).2.map (toList h)).flatten ↔ _
    rw [hm2, hs2]
    exact hflat t

/-- **`Node::remove_batch` preserves well-formedness** (for every `fuel`): the result holds the old tuples
    minus the batch and is drained or well-formed with no empty leaf. -/
theorem rb_node (B : Nat) (hB : 4 ≤ B) (fuel : Nat) :
    ∀ (h : Nat) (n : SNode) (rms : List Tup), TWFn h n → (h = 0 ∨ NE h n) → LeafOK h n → SB rms →
    RbPost h rms n (nodeRemoveBatch B fuel h n rms)
  | 0, .leaf b, rms, hw, _, hl, hsb => by simpa [nodeRemoveBatch] using rb_leaf b rms hw hl hsb
  | 0, .branch _ _, _, hw, _, _, _ => absurd hw (by simp [TWFn])
  | h + 1, .leaf _, _, hw, _, _, _ => absurd hw (by simp [TWFn])
  | h + 1, .branch seps cs, rms, hw, hne, hl, hsb => by
    have hne' : NE (h + 1) (.branch seps cs) := hne.resolve_left (by omega)
    have hC : ChainK (rbQN h) none none seps cs :=
      rb_branch_iff.1 ⟨⟨hw, fun t _ => ⟨LoOk_none t, HiOk_none t⟩⟩, hne', hl⟩
    have hlen := chainK_len hC
    have hcsne : cs ≠ [] := hne'.1
    have hps1 := route_map_fst seps cs rms hcsne
    have hpc0 := rb_route_chain seps cs rms none hlen hw.1 hsb (fun s _ => LtB_none s) (fun t _ => LoOk_none t)
    have hflat_rms := route_flatten seps cs rms hcsne
    have hsubl := rb_route_sublist seps cs rms
    have hcgood : ∀ c ∈ cs, TWFn h c ∧ NE h c ∧ LeafOK h c := fun c hc =>
      chainK_mem (P := fun c => TWFn h c ∧ NE h c ∧ LeafOK h c) (fun a b n hq => ⟨hq.1.1, hq.2.1, hq.2.2⟩) hC c hc
    obtain ⟨ps, hps⟩ : ∃ ps, ps = route seps cs rms := ⟨_, rfl⟩
    rw [← hps] at hps1 hpc0 hflat_rms hsubl
    have hCps : ChainK (rbQN h) none none seps (ps.map Prod.fst) := by rw [hps1]; exact hC
    have hpc := rb_pchain_and (fun p => SB p.2) hpc0 (fun p hp => SB_sublist (hsubl p hp) hsb)
    have hpost : ∀ p ∈ ps, RbPost h p.2 p.1
        (if p.2 = [] then p.1 else nodeRemoveBatch B fuel h p.1 p.2) := by
      intro p hp
      have hp1 : p.1 ∈ cs := by rw [← hps1]; exact List.mem_map.2 ⟨p, hp, rfl⟩
      obtain ⟨g1, g2, g3⟩ := hcgood p.1 hp1
      by_cases hp2 : p.2 = []
      · simp only [hp2, ite_true]
        exact ⟨fun t => by simp, Or.inr ⟨g1, g2, g3⟩⟩
      · simp only [hp2, ite_false]
        exact rb_node B hB fuel h p.1 p.2 g1 (Or.inr g2) g3 (SB_sublist (hsubl p hp) hsb)
    have hkd : ChainK (rbKd h) none none seps
        (ps.map (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B fuel h p.1 p.2)) := by
      refine rb_chain_mapP _ ps (fun a b p hp hq hr => ?_) hCps hpc
      obtain ⟨hcont, hd⟩ := hpost p hp
      rcases hd with hd | ⟨d1, d2, d3⟩
      · exact Or.inl hd
      · exact Or.inr ⟨⟨d1, fun t ht => hq.1.2 t ((hcont t).1 ht).1⟩, d2, d3⟩
    have hsame := rb_same h hCps hpc0
    have hkids : ∀ t, t ∈ ((ps.map (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B fuel h p.1 p.2)).map
        (toList h)).flatten ↔ (t ∈ (cs.map (toList h)).flatten ∧ t ∉ rms) := by
      intro t
      rw [rb_mem_flat_fst hps1 t, rb_mem_flat_map]
      constructor
      · rintro ⟨p, hp, ht⟩
        obtain ⟨hcont, _⟩ := hpost p hp
        obtain ⟨h1, h2⟩ := (hcont t).1 ht
        refine ⟨⟨p, hp, h1⟩, fun hr => h2 ?_⟩
        rw [← hflat_rms] at hr
        exact hsame t p hp h1 hr
      · rintro ⟨⟨p, hp, ht⟩, hr⟩
        obtain ⟨hcont, _⟩ := hpost p hp
        refine ⟨p, hp, (hcont t).2 ⟨ht, fun h2 => hr ?_⟩⟩
        rw [← hflat_rms]
        exact List.mem_flatten.2 ⟨p.2, List.mem_map.2 ⟨p, hp, rfl⟩, h2⟩
    simp only [nodeRemoveBatch]
    rw [← hps]
    exact rb_finish B hB fuel h seps cs rms _ hkd hkids

/-! ### The root collapse and `PageTree::remove_batch` -/

/-- **The root-collapse loop** (`while root is a branch with one child`) keeps a well-formed tree
    well-formed and keeps its tuples. -/
theorem rb_collapse : ∀ (h : Nat) (n : SNode), TWFn h n → NE h n → LeafOK h n →
    TWFn (collapse h n).2 (collapse h n).1 ∧ NE (collapse h n).2 (collapse h n).1 ∧
    LeafOK (collapse h n).2 (collapse h n).1 ∧
    toList (collapse h n).2 (collapse h n).1 = toList h n
  | 0, n, hw, hn, hl => by simp [collapse]; exact ⟨hw, hn, hl⟩
  | h + 1, .leaf _, hw, _, _ => absurd hw (by simp [TWFn])
  | h + 1, .branch seps cs, hw, hn, hl => by
    have hC : ChainK (rbQN h) none none seps cs :=
      rb_branch_iff.1 ⟨⟨hw, fun t _ => ⟨LoOk_none t, HiOk_none t⟩⟩, hn, hl⟩
    match cs, hC, hn, hl with
    | [], _, hn, _ => exact absurd rfl hn.1
    | [ch], hC, hn, hl =>
      have hs0 : seps = [] := List.length_eq_zero_iff.1 (by have := chainK_len hC; simp only [List.length_cons, List.length_nil] at this; omega)
      subst hs0
      have hq : rbQN h none none ch := hC
      have := rb_collapse h ch hq.1.1 hq.2.1 hq.2.2
      simpa [collapse, toList_branch] using this
    | c1 :: c2 :: rest, hC, hn, hl =>
      simp only [collapse]
      exact ⟨hw, hn, hl, trivial⟩

theorem rb_leafAt0 (r : SNode × Nat) (hw : TWFn r.2 r.1) : leafAt0 r = r := by
  obtain ⟨n, h⟩ := r
  cases n with
  | leaf b =>
    cases h with
    | zero => rfl
    | succ _ => exact absurd hw (by simp [TWFn])
  | branch _ _ => rfl

/-- **`PageTree::remove_batch` preserves the invariant** (for every `fuel` of the repair loops): the
    result is `TInvL` and holds exactly the old tuples minus the batch. -/
theorem removeBatch_spec (B : Nat) (hB : 4 ≤ B) (t : PageTree) (rms : List Tup) (hsb : SB rms)
    (ht : TInvL t) (fuel : Nat) :
    ∃ t', PageTree.removeBatch B fuel t rms = some t' ∧ TInvL t' ∧
      ∀ x, x ∈ toList t'.h t'.root ↔ (x ∈ toList t.h t.root ∧ x ∉ rms) := by
  unfold PageTree.removeBatch
  by_cases hnil : rms = []
  · subst hnil
    exact ⟨t, by simp, ht, fun x => by simp⟩
  · have hadj : adjLe rms = true := (adjLe_iff rms).2 hsb
    simp only [hnil, hadj, ite_false]
    obtain ⟨⟨hw, hne⟩, hl⟩ := ht
    obtain ⟨hcont, hd⟩ := rb_node B hB fuel t.h t.root rms hw hne hl hsb
    rcases hd with hd | ⟨d1, d2, d3⟩
    · obtain ⟨bb, hbb, ts, hv, rfl⟩ := hd
      rw [hbb]
      have hcol : collapse t.h (SNode.leaf bb) = (SNode.leaf bb, t.h) := by cases t.h <;> rfl
      simp only [hcol, leafAt0]
      refine ⟨_, rfl, ⟨⟨⟨⟨[], hv⟩, ?_⟩, Or.inl rfl⟩, ?_⟩, fun x => ?_⟩
      · intro x hx; rw [hv.entries] at hx; simp at hx
      · show (entries bb).length ≤ LEAF_MAX
        rw [hv.entries]; simp [LEAF_MAX]
      · rw [← hcont x, hbb]; simp [toList_leaf]
    · obtain ⟨c1, c2, c3, c4⟩ := rb_collapse t.h _ d1 d2 d3
      rw [rb_leafAt0 _ c1]
      refine ⟨_, rfl, ⟨⟨c1, Or.inr c2⟩, c3⟩, fun x => ?_⟩
      show x ∈ toList (collapse t.h _).2 (collapse t.h _).1 ↔ _
      rw [c4]; exact hcont x

end StrTree
