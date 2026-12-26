import FalkorCowBTree.StrTreeInv

/-!
# `LeafOK` (every leaf page within `LEAF_MAX`) for the insert path, `build_root` and `from_sorted`

`TInvL t := TInv t ∧ LeafOK t.h t.root` (`StrTreeInv.lean`). The page operations hand back pages that are
`GoodV` (`StrLeafValid.lean`: valid, non-empty, at most `LEAF_MAX` tuples), so the leaves a write creates
are `LeafOK`; the branches it builds only re-arrange existing children and the new leaves.

* `insertOneL` : `Node::insert_one` hands up `LeafOK` nodes (the replacement and every split sibling),
  from a `TWFn` + `LeafOK` input;
* `packBranches_L`, `buildRoot_L` : `pack_branches` / `build_root` of `LeafOK` fragments are `LeafOK`;
* `insertL_spec` : `PageTree.insert` preserves `TInvL`; `fromSorted_L`, `empty_L`.
-/

namespace StrTree
open StrLeaf

/-! ## Utilities -/

theorem LeafOK_branch {h : Nat} {seps : List Tup} {cs : List SNode} :
    LeafOK (h + 1) (.branch seps cs) ↔ ∀ c ∈ cs, LeafOK h c := Iff.rfl

theorem LeafOK_leaf {h : Nat} {b : List Nat} :
    LeafOK h (.leaf b) ↔ h = 0 ∧ (entries b).length ≤ LEAF_MAX := by
  cases h <;> simp [LeafOK]

/-- A branch is `LeafOK` iff it has a height above 0 and all children are (`leafOK_branch_iff`). -/
theorem leafOK_branch_iff {h : Nat} {seps : List Tup} {cs : List SNode} :
    LeafOK h (.branch seps cs) ↔ ∃ h', h = h' + 1 ∧ ∀ c ∈ cs, LeafOK h' c := by
  cases h with
  | zero => simp [LeafOK]
  | succ h' => simp [LeafOK]

theorem mem_insAt {α} {l : List α} {i : Nat} {x y : α} (h : y ∈ insAt l i x) : y ∈ l ∨ y = x := by
  unfold insAt at h
  simp only [List.mem_append, List.mem_cons] at h
  rcases h with h | h | h
  · exact Or.inl (List.mem_of_mem_take h)
  · exact Or.inr h
  · exact Or.inl (List.mem_of_mem_drop h)

theorem mem_setAt {α} {l : List α} {i : Nat} {x y : α} (h : y ∈ setAt l i x) : y ∈ l ∨ y = x := by
  unfold setAt at h
  simp only [List.mem_append, List.mem_cons] at h
  rcases h with h | h | h
  · exact Or.inl (List.mem_of_mem_take h)
  · exact Or.inr h
  · exact Or.inl (List.mem_of_mem_drop h)

/-- `LeafOK` is preserved by `Vec::insert` / `v[i] = x` of a `LeafOK` node. -/
theorem LeafOK_insAt {h : Nat} {cs : List SNode} {i : Nat} {x : SNode}
    (hc : ∀ c ∈ cs, LeafOK h c) (hx : LeafOK h x) : ∀ c ∈ insAt cs i x, LeafOK h c := fun c hm =>
  (mem_insAt hm).elim (hc c) (fun e => e ▸ hx)

theorem LeafOK_replace {h : Nat} {cs : List SNode} {i : Nat} {x : SNode}
    (hc : ∀ c ∈ cs, LeafOK h c) (hx : LeafOK h x) : ∀ c ∈ setAt cs i x, LeafOK h c := fun c hm =>
  (mem_setAt hm).elim (hc c) (fun e => e ▸ hx)

theorem mem_insRights : ∀ (rs : List (Tup × SNode)) (seps : List Tup) (cs : List SNode) (p : Nat) (x : SNode),
    x ∈ (insRights seps cs p rs).2 → x ∈ cs ∨ x ∈ rs.map Prod.snd
  | [], seps, cs, p, x, hx => Or.inl hx
  | (s, r) :: rs, seps, cs, p, x, hx => by
    rcases mem_insRights rs _ _ _ x hx with h | h
    · rcases mem_insAt h with h | h
      · exact Or.inl h
      · exact Or.inr (by simp [h])
    · exact Or.inr (by simp [h])

theorem LeafOK_insRights {h : Nat} {cs : List SNode} {rs : List (Tup × SNode)} {seps : List Tup} {p : Nat}
    (hc : ∀ c ∈ cs, LeafOK h c) (hr : ∀ r ∈ rs, LeafOK h r.2) :
    ∀ c ∈ (insRights seps cs p rs).2, LeafOK h c := fun c hm =>
  (mem_insRights rs seps cs p c hm).elim (hc c) (fun h' => by
    obtain ⟨r, hr', rfl⟩ := List.mem_map.1 h'
    exact hr r hr')

/-- Children of a `TWFn` branch are `TWFn`. -/
theorem twfn_children {h : Nat} {seps : List Tup} {cs : List SNode} (hq : TWFn (h + 1) (.branch seps cs)) :
    ∀ c ∈ cs, TWFn h c :=
  fun c hc => chainK_mem (P := TWFn h) (fun _ _ _ hq => hq.1) (twfn_branch.1 hq) c hc

/-! ## `pack_branches` / `build_root` -/

theorem packBranchesF_L (B h : Nat) : ∀ (fuel : Nat) (rest : List SNode), (∀ n ∈ rest, LeafOK h n) →
    ∀ m ∈ packBranchesF B h fuel rest, LeafOK (h + 1) m
  | 0, _, _, m, hm => by simp [packBranchesF] at hm
  | fuel + 1, rest, hr, m, hm => by
    unfold packBranchesF at hm
    by_cases he : rest = []
    · simp [he] at hm
    · simp only [he, ite_false, List.mem_cons] at hm
      rcases hm with rfl | hm
      · exact fun c hc => hr c (List.mem_of_mem_take hc)
      · exact packBranchesF_L B h fuel _ (fun n hn => hr n (List.mem_of_mem_drop hn)) m hm

/-- **`pack_branches` of `LeafOK` fragments is `LeafOK`.** -/
theorem packBranches_L (B h : Nat) (rest : List SNode) (hr : ∀ n ∈ rest, LeafOK h n) :
    ∀ m ∈ packBranches B h rest, LeafOK (h + 1) m :=
  packBranchesF_L B h rest.length rest hr

theorem buildRootF_L (B : Nat) :
    ∀ (fuel h : Nat) (frags : List SNode), frags ≠ [] → (∀ n ∈ frags, LeafOK h n) →
    LeafOK (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1
  | _, h, [], hne, _ => absurd rfl hne
  | _, h, [n], _, hn => by simp only [buildRootF]; exact hn n (by simp)
  | 0, h, n :: m :: rest, _, hn => by simp only [buildRootF]; exact hn n (by simp)
  | fuel + 1, h, n :: m :: rest, _, hn => by
    have hp := packBranches_L B h (n :: m :: rest) hn
    have hne : packBranches B h (n :: m :: rest) ≠ [] := by
      intro he
      have := hp
      unfold packBranches packBranchesF at he
      simp at he
    simp only [buildRootF]
    exact buildRootF_L B fuel (h + 1) _ hne hp

/-- **`build_root` of `LeafOK` (non-empty) fragments of height `h` is `LeafOK`.** -/
theorem buildRoot_L (B h : Nat) (frags : List SNode) (hne : frags ≠ []) (hn : ∀ n ∈ frags, LeafOK h n) :
    LeafOK (buildRoot B h frags).2 (buildRoot B h frags).1 :=
  buildRootF_L B frags.length h frags hne hn

/-! ## `Node::insert_one` -/

/-- What `insert_one` hands up, for `LeafOK`. -/
def InsLOK (h : Nat) : SNode × Bool × Option (List (Tup × SNode)) → Prop
  | (n', _, none) => LeafOK h n'
  | (n', _, some rs) => LeafOK h n' ∧ ∀ r ∈ rs, LeafOK h r.2

theorem insertOne_leafL (B : Nat) (b : List Nat) (k : Bytes) (d : Nat)
    (hq : TWFn 0 (.leaf b)) (hl : LeafOK 0 (.leaf b)) : InsLOK 0 (insertOne B 0 (.leaf b) k d) := by
  obtain ⟨⟨ts, hv⟩, _⟩ := hq
  obtain ⟨_, hfit, hsplit⟩ := insert_valid hv k d
  simp only [insertOne]
  cases hp : insertP b k d with
  | none => exact hl
  | some r =>
    cases r with
    | fit p =>
      obtain ⟨R, _, _, t, hgv, _, hle⟩ := hfit p hp
      show (entries p).length ≤ LEAF_MAX
      rw [hgv.entries]; exact hle
    | split left rights =>
      obtain ⟨R, _, _, hgood, _⟩ := hsplit left rights hp
      have hok : ∀ b' ∈ left :: rights.map Prod.snd, (entries b').length ≤ LEAF_MAX := by
        intro b' hb'
        obtain ⟨t, hgv, _, hle⟩ := hgood b' hb'
        rw [hgv.entries]; exact hle
      refine ⟨hok left (by simp), fun r hr => ?_⟩
      obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hr
      exact hok r'.2 (List.mem_cons_of_mem _ (List.mem_map_of_mem hr'))

/-- **`Node::insert_one` preserves `LeafOK`**: the replacement node and every split sibling it hands up
    are `LeafOK` (for a `TWFn`, `LeafOK` input). -/
theorem insertOneL (B : Nat) : ∀ (h : Nat) (n : SNode) (k : Bytes) (d : Nat),
    TWFn h n → LeafOK h n → InsLOK h (insertOne B h n k d)
  | 0, .leaf b, k, d, hq, hl => insertOne_leafL B b k d hq hl
  | 0, .branch _ _, _, _, hq, _ => absurd hq (by simp [TWFn])
  | h + 1, .leaf _, _, _, hq, _ => absurd hq (by simp [TWFn])
  | h + 1, .branch seps cs, k, d, hq, hl => by
    have hcw := twfn_children hq
    have hcl : ∀ c ∈ cs, LeafOK h c := hl
    have hilt : childIndex seps k d < cs.length := by
      have hC : ChainK (QT h) none none seps cs := twfn_branch.1 hq
      exact (qb_route (P := TWFn h) (tl := toList h) k d hC ⟨LoOk_none _, HiOk_none _⟩).1
    have hcm := getD_mem cs _ hilt
    have IH := insertOneL B h (cs.getD (childIndex seps k d) default) k d (hcw _ hcm) (hcl _ hcm)
    rcases hres : insertOne B h (cs.getD (childIndex seps k d) default) k d with ⟨c', ins, sp⟩
    rw [hres] at IH
    simp only [insertOne, hres]
    cases sp with
    | none =>
      exact fun c hc => LeafOK_replace hcl IH c hc
    | some rs =>
      obtain ⟨hc', hrs⟩ := IH
      have hall := LeafOK_insRights (seps := seps) (p := childIndex seps k d) (LeafOK_replace (i := childIndex seps k d) hcl hc') hrs
      by_cases hle : (insRights seps (setAt cs (childIndex seps k d) c') (childIndex seps k d) rs).2.length ≤ B
      · simp only [hle, ite_true, InsLOK]
        exact hall
      · simp only [hle, ite_false, InsLOK]
        refine ⟨fun c hc => hall c (List.mem_of_mem_take hc), fun r hr => ?_⟩
        simp only [List.mem_singleton] at hr
        subst hr
        exact fun c hc => hall c (List.mem_of_mem_drop hc)

/-! ## `PageTree::insert` -/

/-- **`PageTree::insert` preserves `TInvL`** (and `insert_spec` says what it inserts). -/
theorem insertL_spec (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (hd : d < W64)
    (ht : TInvL t) : TInvL (t.insert B k d).2 := by
  obtain ⟨hti, htl⟩ := ht
  refine ⟨(insert_spec B hB t k d hd hti).1, ?_⟩
  have hL := insertOneL B t.h t.root k d hti.1 htl
  have hspec := insertOne_spec B hB t.h t.root none none k d (TInv_qt hti) hti.2 hd ⟨LoOk_none _, HiOk_none _⟩
  unfold PageTree.insert
  rcases hres : insertOne B t.h t.root k d with ⟨n', ins, sp⟩
  rw [hres] at hL hspec
  cases sp with
  | none => exact hL
  | some rs =>
    obtain ⟨hch, hnes, hmem, hins, hnot⟩ := hspec
    obtain ⟨hl1, hl2⟩ := hL
    have hall : ∀ n ∈ n' :: rs.map Prod.snd, LeafOK t.h n := by
      intro n hn
      simp only [List.mem_cons, List.mem_map] at hn
      rcases hn with rfl | ⟨r, hr, rfl⟩
      · exact hl1
      · exact hl2 r hr
    have hgood : ∀ n ∈ n' :: rs.map Prod.snd, TWFn t.h n ∧ NE t.h n := fun n hn =>
      ⟨chainK_mem (P := TWFn t.h) (fun a b n hq => hq.1) hch n hn, hnes n hn⟩
    simp only
    by_cases hle : (n' :: rs.map Prod.snd).length ≤ B
    · simp only [hle, ite_true]
      exact hall
    · simp only [hle, ite_false]
      exact buildRoot_L B t.h _ (by simp) hall

/-! ## `from_sorted`, `empty` -/

theorem empty_L : TInvL PageTree.empty :=
  ⟨empty_inv, by
    show (entries StrLeaf.empty).length ≤ LEAF_MAX
    simp [StrLeaf.empty_eq, entries_nil]⟩

theorem fromSorted_L (B : Nat) (hB : 4 ≤ B) (pairs : List Tup) (hss : SS pairs)
    (hd : ∀ t ∈ pairs, t.2 < W64) :
    ∃ t, PageTree.fromSorted B pairs = some t ∧ TInvL t ∧ toList t.h t.root = pairs := by
  obtain ⟨t, h1, h2, h3⟩ := fromSorted_spec B hB pairs hss hd
  refine ⟨t, h1, ⟨h2, ?_⟩, h3⟩
  unfold PageTree.fromSorted at h1
  have hadj : adjLt pairs = true := (adjLt_iff pairs).2 hss
  by_cases hp : pairs = []
  · simp [hp] at h1
    obtain ⟨_, h1⟩ := h1
    subst h1
    exact empty_L.2
  · simp [hp] at h1
    obtain ⟨_, h1⟩ := h1
    subst h1
    obtain ⟨hfl, hgood⟩ := build_valid hss
    have hne : (build pairs).map SNode.leaf ≠ [] := by
      intro he
      have : build pairs = [] := List.map_eq_nil_iff.1 he
      rw [this] at hfl; simp at hfl; exact hp hfl
    have := buildRoot_L B 0 _ hne (by
      intro n hn
      obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hn
      obtain ⟨t, hgv, _, hle⟩ := hgood b' hb'
      show (entries b').length ≤ LEAF_MAX
      rw [hgv.entries]; exact hle)
    exact this


end StrTree
