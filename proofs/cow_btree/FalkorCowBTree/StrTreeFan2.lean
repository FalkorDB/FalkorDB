import FalkorCowBTree.StrTreeRemove
import FalkorCowBTree.StrTreeRemoveBatch
import FalkorCowBTree.StrTreeBatch
import FalkorCowBTree.StrTreeLeafOK

/-!
# `Fan2` (every branch has at least two children) is preserved by every write

`remove_spec` (`StrTreeRemove.lean`) needs the string tree to satisfy `Fan2` (no one-child branch below
the root) and returns it. Here `Fan2` is shown to be established by `empty` / `from_sorted` and preserved
by `insert`, `insert_batch` and `remove_batch` (`remove` is `remove_spec` itself), so every tree reachable
through the API satisfies it.

* `pack_branches` never emits a one-child branch from two or more fragments (`packF_fan2`), nor does
  `build_root` (`buildRootF_fan2`);
* `insert_one` hands up `Fan2` nodes (`insertOne_fan2`): a split's halves each hold at least two children;
* `apply_batch` hands up `Fan2` fragments (`applyBatch_fan2`);
* `remove_batch` (`removeBatch_fan2`): the node-level induction with the weak postcondition `Wk2` (a
  `Fan2` node or a chain of one-child branches ending in one), and the `merge_underfull` loop, which
  with enough fuel leaves every child of a branch with two or more children `Fan2`.
-/

namespace StrTree
open StrLeaf

theorem fan2_empty : Fan2 PageTree.empty.h PageTree.empty.root := trivial

/-! ## `pack_branches` and `build_root` -/

theorem packF_fan2 (B h : Nat) (hB : 3 ≤ B) : ∀ (fuel : Nat) (rest : List SNode), rest.length ≤ fuel →
    (rest.length = 0 ∨ 2 ≤ rest.length) → (∀ n ∈ rest, Fan2 h n) →
    (∀ m ∈ packBranchesF B h fuel rest, Fan2 (h + 1) m) ∧
    (rest ≠ [] → packBranchesF B h fuel rest ≠ []) ∧
    (2 ≤ rest.length → 2 * (packBranchesF B h fuel rest).length ≤ rest.length)
  | 0, rest, hl, _, _ => by
    have : rest = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst this
    simp [packBranchesF]
  | fuel + 1, rest, hl, h2, hn => by
    by_cases hr : rest = []
    · subst hr; simp [packBranchesF]
    · have hlen : 0 < rest.length := List.length_pos_iff.2 hr
      have hrew : packBranchesF B h (fuel + 1) rest =
          SNode.branch (((rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)).drop 1).map (nodeMin h))
            (rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)) ::
            packBranchesF B h fuel (rest.drop (if rest.length = B + 1 then B - 1 else min rest.length B)) := by
        simp only [packBranchesF, hr, if_false]
      rw [hrew]
      generalize htake : (if rest.length = B + 1 then B - 1 else min rest.length B) = take
      have hT1 : rest.length = B + 1 → take = B - 1 := fun hc => by rw [if_pos hc] at htake; omega
      have hT2 : rest.length ≠ B + 1 → take = min rest.length B := fun hc => by rw [if_neg hc] at htake; omega
      have h2' : 2 ≤ rest.length := by omega
      have htk2 : 2 ≤ take := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have htkle : take ≤ rest.length := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have hrem : (rest.drop take).length = 0 ∨ 2 ≤ (rest.drop take).length := by
        have hd : (rest.drop take).length = rest.length - take := by simp
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have hdrop : (rest.drop take).length ≤ fuel := by
        have hd : (rest.drop take).length = rest.length - take := by simp
        omega
      obtain ⟨ih1, ih2, ih4⟩ := packF_fan2 B h hB fuel (rest.drop take) hdrop hrem
        (fun n hn' => hn n (List.mem_of_mem_drop hn'))
      have hlt : (rest.take take).length = take := List.length_take_of_le htkle
      refine ⟨?_, fun _ => by simp, ?_⟩
      · intro m hm
        rcases List.mem_cons.1 hm with rfl | hm
        · exact ⟨by omega, fun c hc => hn c (List.mem_of_mem_take hc)⟩
        · exact ih1 m hm
      · intro _
        simp only [List.length_cons]
        have hd : (rest.drop take).length = rest.length - take := by simp
        rcases hrem with h0 | h0
        · have h00 : rest.drop take = [] := List.eq_nil_of_length_eq_zero h0
          have : (packBranchesF B h fuel (rest.drop take)).length = 0 := by
            rw [h00]; cases fuel <;> simp [packBranchesF]
          omega
        · have := ih4 h0
          omega

theorem packBranches_fan2 (B h : Nat) (hB : 3 ≤ B) (rest : List SNode)
    (h2 : rest.length = 0 ∨ 2 ≤ rest.length) (hn : ∀ n ∈ rest, Fan2 h n) :
    (∀ m ∈ packBranches B h rest, Fan2 (h + 1) m) ∧ (rest ≠ [] → packBranches B h rest ≠ []) ∧
    (2 ≤ rest.length → 2 * (packBranches B h rest).length ≤ rest.length) :=
  packF_fan2 B h hB rest.length rest (Nat.le_refl _) h2 hn

/-- **`build_root` of `Fan2` fragments is `Fan2`** (at the height it returns). -/
theorem buildRootF_fan2 (B : Nat) (hB : 3 ≤ B) :
    ∀ (fuel h : Nat) (frags : List SNode), frags.length ≤ fuel → frags ≠ [] →
    (∀ n ∈ frags, Fan2 h n) →
    Fan2 (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1
  | _, h, [], _, hne, _ => absurd rfl hne
  | _, h, [n], _, _, hn => by
    simp only [buildRootF]
    exact hn n (by simp)
  | 0, h, n :: m :: rest, hl, _, _ => by simp at hl
  | fuel + 1, h, n :: m :: rest, hl, _, hn => by
    obtain ⟨p1, p3, p4⟩ := packBranches_fan2 B h hB (n :: m :: rest) (Or.inr (by simp)) hn
    have hne : packBranches B h (n :: m :: rest) ≠ [] := p3 (by simp)
    have hlen : (packBranches B h (n :: m :: rest)).length ≤ fuel := by
      have := p4 (by simp)
      simp only [List.length_cons] at this hl
      omega
    simp only [buildRootF]
    exact buildRootF_fan2 B hB fuel (h + 1) _ hlen hne p1

theorem buildRoot_fan2 (B : Nat) (hB : 3 ≤ B) (h : Nat) (frags : List SNode) (hne : frags ≠ [])
    (hn : ∀ n ∈ frags, Fan2 h n) : Fan2 (buildRoot B h frags).2 (buildRoot B h frags).1 :=
  buildRootF_fan2 B hB frags.length h frags (Nat.le_refl _) hne hn

/-! ## `from_sorted` -/

theorem fromSorted_fan2 (B : Nat) (hB : 4 ≤ B) (pairs : List Tup) (t : PageTree)
    (h : PageTree.fromSorted B pairs = some t) : Fan2 t.h t.root := by
  unfold PageTree.fromSorted at h
  by_cases ha : adjLt pairs = false
  · simp [ha] at h
  · have hadj : adjLt pairs = true := by simpa using ha
    by_cases hp : pairs = []
    · simp [hp] at h
      obtain ⟨_, h1⟩ := h
      subst h1; exact fan2_empty
    · simp [hp] at h
      obtain ⟨_, h1⟩ := h
      subst h1
      have hne : (build pairs).map SNode.leaf ≠ [] := by
        intro he
        have hb : build pairs = [] := List.map_eq_nil_iff.1 he
        have hss : SS pairs := (adjLt_iff pairs).1 (by simpa using ha)
        have hfl := (build_valid hss).1
        rw [hb] at hfl
        simp at hfl
        exact hp hfl
      exact buildRoot_fan2 B (by omega) 0 _ hne (by
        intro n hn
        obtain ⟨b', _, rfl⟩ := List.mem_map.1 hn
        trivial)

/-! ## `insert` -/

theorem insRights_len : ∀ (rs : List (Tup × SNode)) (seps : List Tup) (cs : List SNode) (p : Nat),
    (insRights seps cs p rs).2.length = cs.length + rs.length
  | [], seps, cs, p => by simp [insRights]
  | (s, r) :: rs, seps, cs, p => by
    rw [insRights, insRights_len rs]
    simp [insAt]
    omega

theorem setAt_len {α} (l : List α) (i : Nat) (x : α) (h : i < l.length) : (setAt l i x).length = l.length :=
  (setAt_take_drop l i x h).2.2

/-- What `insert_one` hands up, for `Fan2`. -/
def InsFan (h : Nat) : SNode × Bool × Option (List (Tup × SNode)) → Prop
  | (n', _, none) => Fan2 h n'
  | (n', _, some rs) => Fan2 h n' ∧ rs ≠ [] ∧ ∀ r ∈ rs, Fan2 h r.2

theorem insertOne_leaf_fan2 (B : Nat) (b : List Nat) (k : Bytes) (d : Nat) :
    InsFan 0 (insertOne B 0 (.leaf b) k d) := by
  simp only [insertOne]
  cases hp : insertP b k d with
  | none => trivial
  | some r =>
    cases r with
    | fit p => trivial
    | split left rights =>
      refine ⟨trivial, ?_, fun r hr => ?_⟩
      · have := insertP_split_ne hp
        simpa using this
      · obtain ⟨r', _, rfl⟩ := List.mem_map.1 hr
        exact (trivial : Fan2 0 (SNode.leaf r'.2))

/-- **`Node::insert_one` preserves `Fan2`**: the replacement and every split sibling it hands up are `Fan2`,
    and a split carries at least one sibling. -/
theorem insertOne_fan2 (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (n : SNode) (k : Bytes) (d : Nat),
    TWFn h n → Fan2 h n → InsFan h (insertOne B h n k d)
  | 0, .leaf b, k, d, _, _ => insertOne_leaf_fan2 B b k d
  | 0, .branch _ _, _, _, hq, _ => absurd hq (by simp [TWFn])
  | h + 1, .leaf _, _, _, hq, _ => absurd hq (by simp [TWFn])
  | h + 1, .branch seps cs, k, d, hq, hf => by
    have hcw := twfn_children hq
    have hcl : ∀ c ∈ cs, Fan2 h c := hf.2
    have hlen2 : 2 ≤ cs.length := hf.1
    have hilt : childIndex seps k d < cs.length := by
      have hC : ChainK (QT h) none none seps cs := twfn_branch.1 hq
      exact (qb_route (P := TWFn h) (tl := toList h) k d hC ⟨LoOk_none _, HiOk_none _⟩).1
    have hcm := getD_mem cs _ hilt
    have IH := insertOne_fan2 B hB h (cs.getD (childIndex seps k d) default) k d (hcw _ hcm) (hcl _ hcm)
    rcases hres : insertOne B h (cs.getD (childIndex seps k d) default) k d with ⟨c', ins, sp⟩
    rw [hres] at IH
    simp only [insertOne, hres]
    have hc'fan : Fan2 h c' := by
      cases sp with
      | none => exact IH
      | some rs => exact IH.1
    have hset : ∀ c ∈ setAt cs (childIndex seps k d) c', Fan2 h c := fun c hc =>
      (mem_setAt hc).elim (hcl c) (fun e => e ▸ hc'fan)
    cases sp with
    | none =>
      simp only [InsFan]
      refine ⟨?_, hset⟩
      rw [setAt_len _ _ _ hilt]; exact hlen2
    | some rs =>
      obtain ⟨hc', hrne, hrs⟩ := IH
      have hall : ∀ c ∈ (insRights seps (setAt cs (childIndex seps k d) c') (childIndex seps k d) rs).2, Fan2 h c :=
        fun c hm => (mem_insRights rs seps _ _ c hm).elim (hset c) (fun h' => by
          obtain ⟨r, hr', rfl⟩ := List.mem_map.1 h'
          exact hrs r hr')
      have hlen := insRights_len rs seps (setAt cs (childIndex seps k d) c') (childIndex seps k d)
      rw [setAt_len _ _ _ hilt] at hlen
      by_cases hle : (insRights seps (setAt cs (childIndex seps k d) c') (childIndex seps k d) rs).2.length ≤ B
      · simp only [hle, ite_true, InsFan]
        exact ⟨by omega, hall⟩
      · simp only [hle, ite_false, InsFan]
        refine ⟨⟨?_, fun c hc => hall c (List.mem_of_mem_take hc)⟩, by simp, fun r hr => ?_⟩
        · simp only [List.length_take]; omega
        · simp only [List.mem_singleton] at hr
          subst hr
          refine ⟨?_, fun c hc => hall c (List.mem_of_mem_drop hc)⟩
          simp only [List.length_drop]; omega

/-- **`PageTree::insert` preserves `Fan2`**: a root split puts the old root and its (at least one) right
    siblings under a new root, or `build_root` over them, and a split halves with at least two children
    each. -/
theorem insert_fan2 (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (ht : TInvL t)
    (hf : Fan2 t.h t.root) : Fan2 (t.insert B k d).2.h (t.insert B k d).2.root := by
  have hI := insertOne_fan2 B hB t.h t.root k d ht.1.1 hf
  unfold PageTree.insert
  rcases hres : insertOne B t.h t.root k d with ⟨n', ins, sp⟩
  rw [hres] at hI
  cases sp with
  | none => exact hI
  | some rs =>
    obtain ⟨h1, h2, h3⟩ := hI
    have hall : ∀ n ∈ n' :: rs.map Prod.snd, Fan2 t.h n := by
      intro n hn
      simp only [List.mem_cons, List.mem_map] at hn
      rcases hn with rfl | ⟨r, hr, rfl⟩
      · exact h1
      · exact h3 r hr
    have hlen : 2 ≤ (n' :: rs.map Prod.snd).length := by
      cases rs with
      | nil => exact absurd rfl h2
      | cons r rs' => simp
    simp only
    by_cases hle : (n' :: rs.map Prod.snd).length ≤ B
    · simp only [hle, ite_true]
      exact ⟨hlen, hall⟩
    · simp only [hle, ite_false]
      exact buildRoot_fan2 B (by omega) t.h _ (by simp) hall

/-! ## `insert_batch` -/

theorem mergeBatch_ne {blob : List Nat} {ts : List Tup} (hv : Valid blob ts) {batch : List Tup}
    (hsb : SB batch) (hne : batch ≠ []) : mergeBatch blob batch ≠ [] := by
  obtain ⟨R, hM, hflat, _⟩ := mergeBatch_valid hv hsb
  have hm : ∀ u, u ∈ R ↔ u ∈ ts ∨ u ∈ batch := fun u => by simpa using hM.2 u
  intro he
  obtain ⟨e, he'⟩ := List.exists_mem_of_ne_nil _ hne
  have : e ∈ R := (hm e).2 (Or.inr he')
  rw [← hflat, he] at this
  simp at this

theorem flatMap_len_ge {α β : Type} (l : List α) (f : α → List β) (h : ∀ a ∈ l, f a ≠ []) :
    l.length ≤ (l.flatMap f).length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have h1 : f a ≠ [] := h a (by simp)
    have h2 := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have h3 : 0 < (f a).length := List.length_pos_iff.2 h1
    omega

/-- **`Node::apply_batch` hands up `Fan2` fragments**, at least one of them, for a non-empty sorted batch. -/
theorem applyBatch_fan2 (B : Nat) (hB : 3 ≤ B) : ∀ (h : Nat) (n : SNode) (batch : List Tup),
    TWFn h n → Fan2 h n → SB batch → batch ≠ [] →
    (∀ m ∈ applyBatch B h n batch, Fan2 h m) ∧ applyBatch B h n batch ≠ []
  | 0, .leaf b, batch, hq, _, hsb, hne => by
    obtain ⟨⟨ts, hv⟩, _⟩ := hq
    refine ⟨fun m hm => ?_, ?_⟩
    · obtain ⟨p, _, rfl⟩ := List.mem_map.1 hm
      exact (trivial : Fan2 0 (SNode.leaf p))
    · simp only [applyBatch]
      intro he
      exact mergeBatch_ne hv hsb hne (List.map_eq_nil_iff.1 he)
  | 0, .branch _ _, _, hq, _, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .leaf _, _, hq, _, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .branch seps cs, batch, hq, hf, hsb, hne => by
    have hcw := twfn_children hq
    have hcl : ∀ c ∈ cs, Fan2 h c := hf.2
    have hcs : cs ≠ [] := by
      intro e; have := hf.1; rw [e] at this; simp at this
    have hps1 := route_map_fst seps cs batch hcs
    have hsubl := rb_route_sublist seps cs batch
    have key : ∀ p ∈ route seps cs batch,
        (∀ m ∈ (if p.2 = [] then [p.1] else applyBatch B h p.1 p.2), Fan2 h m) ∧
        (if p.2 = [] then [p.1] else applyBatch B h p.1 p.2) ≠ [] := by
      intro p hp
      have hp1 : p.1 ∈ cs := by rw [← hps1]; exact List.mem_map.2 ⟨p, hp, rfl⟩
      by_cases hp2 : p.2 = []
      · simp only [hp2, ite_true]
        exact ⟨fun m hm => by simp only [List.mem_singleton] at hm; subst hm; exact hcl _ hp1, by simp⟩
      · simp only [hp2, ite_false]
        exact applyBatch_fan2 B hB h p.1 p.2 (hcw _ hp1) (hcl _ hp1) (SB_sublist (hsubl p hp) hsb) hp2
    have hlen : 2 ≤ ((route seps cs batch).flatMap
        (fun p => if p.2 = [] then [p.1] else applyBatch B h p.1 p.2)).length := by
      have := flatMap_len_ge (route seps cs batch) (fun p => if p.2 = [] then [p.1] else applyBatch B h p.1 p.2)
        (fun p hp => (key p hp).2)
      have hl : (route seps cs batch).length = cs.length := by
        have := congrArg List.length hps1
        simpa using this
      have := hf.1
      omega
    have hall : ∀ m ∈ (route seps cs batch).flatMap
        (fun p => if p.2 = [] then [p.1] else applyBatch B h p.1 p.2), Fan2 h m := by
      intro m hm
      obtain ⟨p, hp, hm'⟩ := List.mem_flatMap.1 hm
      exact (key p hp).1 m hm'
    obtain ⟨p1, p3, _⟩ := packBranches_fan2 B h hB _ (Or.inr hlen) hall
    simp only [applyBatch]
    exact ⟨p1, p3 (by intro e; rw [e] at hlen; simp at hlen)⟩

/-- **`PageTree::insert_batch` preserves `Fan2`** (an empty batch returns the tree itself). -/
theorem insertBatch_fan2 (B : Nat) (hB : 4 ≤ B) (t : PageTree) (adds : List Tup) (ht : TInvL t)
    (hf : Fan2 t.h t.root) (hsb : SB adds) (t' : PageTree) (h' : PageTree.insertBatch B t adds = some t') :
    Fan2 t'.h t'.root := by
  unfold PageTree.insertBatch at h'
  by_cases he : adds = []
  · simp only [he, ite_true, Option.some.injEq] at h'
    subst h'; exact hf
  · have hadj : adjLe adds = true := (adjLe_iff adds).2 hsb
    simp [he, hadj] at h'
    subst h'
    obtain ⟨a1, a2⟩ := applyBatch_fan2 B (by omega) t.h t.root adds ht.1.1 hf hsb he
    exact buildRoot_fan2 B (by omega) t.h _ a2 a1

/-! ## `remove_batch`: the weak shapes -/

/-- A **weak** node for `remove_batch`: a `Fan2` node, or a chain of one-child branches ending in a leaf
    or in a `Fan2` branch. A branch with one child is what `merge_underfull` carries up (the parent, which
    sees it as under-full, joins it with a sibling), and what the root collapse removes. -/
def Wk2 : Nat → SNode → Prop
  | 0, .leaf _ => True
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => (2 ≤ cs.length ∧ ∀ c ∈ cs, Fan2 h c) ∨ ∃ c, cs = [c] ∧ Wk2 h c

/-- What `merge_underfull_below` accepts: a leaf, or a branch of two or more weak children (what
    `Node::combine` builds from two weak siblings). -/
def PreW : Nat → SNode → Prop
  | 0, .leaf _ => True
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => 2 ≤ cs.length ∧ ∀ c ∈ cs, Wk2 h c

/-- Node count of a node of height `h` (the loop measure). -/
def szN : Nat → SNode → Nat
  | 0, _ => 1
  | _ + 1, .leaf _ => 1
  | h + 1, .branch _ cs => 1 + (cs.map (szN h)).sum

/-- Node count of a child list. -/
def lsz (h : Nat) (cs : List SNode) : Nat := (cs.map (szN h)).sum

/-- Number of under-full nodes in a list. -/
def ufc (B : Nat) (cs : List SNode) : Nat := cs.countP (nodeIsUnderfull B)

theorem fan2_wk2 : ∀ (h : Nat) (n : SNode), Fan2 h n → Wk2 h n
  | 0, .leaf _, _ => trivial
  | 0, .branch _ _, hf => absurd hf (by simp [Fan2])
  | h + 1, .leaf _, hf => absurd hf (by simp [Fan2])
  | h + 1, .branch _ _, hf => Or.inl hf

theorem wk2_leaf0 {n : SNode} (h : Wk2 0 n) : ∃ b, n = .leaf b := by
  cases n with
  | leaf b => exact ⟨b, rfl⟩
  | branch _ _ => exact absurd h (by simp [Wk2])

theorem wk2_branch {h : Nat} {n : SNode} (hw : Wk2 (h + 1) n) :
    ∃ seps cs, n = .branch seps cs ∧ cs ≠ [] ∧ ∀ c ∈ cs, Wk2 h c := by
  cases n with
  | leaf _ => exact absurd hw (by simp [Wk2])
  | branch seps cs =>
    rcases hw with ⟨h2, hc⟩ | ⟨c, rfl, hc⟩
    · exact ⟨seps, cs, rfl, fun e => by rw [e] at h2; simp at h2, fun c hm => fan2_wk2 h c (hc c hm)⟩
    · exact ⟨seps, [c], rfl, by simp, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact hc⟩

theorem wk2_fan2 {h : Nat} {seps : List Tup} {cs : List SNode} (hw : Wk2 (h + 1) (.branch seps cs))
    (h2 : 2 ≤ cs.length) : Fan2 (h + 1) (.branch seps cs) := by
  rcases hw with hf | ⟨c, rfl, _⟩
  · exact hf
  · simp at h2

/-- **A weak node that is not under-full is `Fan2`** (a one-child branch is under-full for
    `BRANCH_MAX >= 4`). -/
theorem wk2_nuf (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (c : SNode), Wk2 h c →
    (h = 0 ∨ nodeIsUnderfull B c = false) → Fan2 h c
  | 0, .leaf _, _, _ => trivial
  | 0, .branch _ _, hw, _ => absurd hw (by simp [Wk2])
  | h + 1, .leaf _, hw, _ => absurd hw (by simp [Wk2])
  | h + 1, .branch seps cs, hw, hu => by
    rcases hw with hf | ⟨c, rfl, _⟩
    · exact hf
    · rcases hu with hu | hu
      · omega
      · simp [nodeIsUnderfull, brIsUnderfull] at hu
        omega

/-! ### `Node::combine` of two weak siblings -/

/-- What `combine` of two weak siblings of height `h` hands back. -/
def CombW (B h : Nat) (a b : SNode) : PCombined SNode Tup → Prop
  | .one m => PreW h m ∧ szN h m + 1 ≤ szN h a + szN h b
  | .two l _ r => PreW h l ∧ PreW h r ∧ szN h l + szN h r = szN h a + szN h b ∧
      (h = 0 ∨ (fill l + fill r = fill a + fill b ∧ nodeIsUnderfull B l = false ∧ nodeIsUnderfull B r = false))

theorem nodeCombine_wk (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (a b : SNode) (sep : Tup),
    Wk2 h a → Wk2 h b → CombW B h a b (nodeCombine B a sep b)
  | 0, a, b, sep, ha, hb => by
    obtain ⟨pa, rfl⟩ := wk2_leaf0 ha
    obtain ⟨pb, rfl⟩ := wk2_leaf0 hb
    simp only [nodeCombine]
    cases StrLeaf.combine pa pb with
    | one t => simp [PCombined.map, CombW, PreW, szN]
    | two l s r => simp [PCombined.map, CombW, PreW, szN]
  | h + 1, a, b, sep, ha, hb => by
    obtain ⟨s1, c1, rfl, hc1, hw1⟩ := wk2_branch ha
    obtain ⟨s2, c2, rfl, hc2, hw2⟩ := wk2_branch hb
    have l1 : 1 ≤ c1.length := List.length_pos_iff.2 hc1
    have l2 : 1 ≤ c2.length := List.length_pos_iff.2 hc2
    have hall : ∀ c ∈ c1 ++ c2, Wk2 h c := fun c hc => by
      rcases List.mem_append.1 hc with hc | hc
      · exact hw1 c hc
      · exact hw2 c hc
    unfold nodeCombine
    by_cases hle : (c1 ++ c2).length ≤ B
    · simp only [hle, ite_true]
      simp only [CombW, PreW, szN, List.map_append, List.sum_append, List.length_append]
      refine ⟨⟨by omega, hall⟩, by omega⟩
    · simp only [hle, ite_false]
      simp only [CombW, PreW, szN, List.map_append, List.sum_append, List.length_append, List.length_take,
        List.length_drop, fill, brIsUnderfull, nodeIsUnderfull]
      have hl : B + 1 ≤ c1.length + c2.length := by simp at hle; omega
      have hsz : (((c1 ++ c2).take ((c1.length + c2.length) / 2)).map (szN h)).sum +
          (((c1 ++ c2).drop ((c1.length + c2.length) / 2)).map (szN h)).sum =
          (c1.map (szN h)).sum + (c2.map (szN h)).sum := by
        rw [← List.sum_append, ← List.map_append, List.take_append_drop, List.map_append, List.sum_append]
      refine ⟨⟨by omega, fun c hc => hall c (List.mem_of_mem_take hc)⟩,
        ⟨by omega, fun c hc => hall c (List.mem_of_mem_drop hc)⟩, by omega, Or.inr ⟨by omega, ?_, ?_⟩⟩
      · simp only [decide_eq_false_iff_not]; omega
      · simp only [decide_eq_false_iff_not]; omega

/-! ### One step of the `merge_underfull` loop -/


theorem cws_left (B : Nat) (seps : List Tup) (cs : List SNode) (i : Nat) (h1 : 1 < cs.length) (hi : i < cs.length) :
    combineWithSibling B seps cs i =
      rbCwsAt B seps cs (if i + 1 < cs.length then i else i - 1) ((if i + 1 < cs.length then i else i - 1) + 1) := by
  rw [rb_cws_eq]
  by_cases hc : i + 1 < cs.length
  · simp [hc]
  · have : i - 1 + 1 = i := by omega
    simp [hc, this]

theorem mu_step_one (B : Nat) (f : SNode → SNode) (k : Nat) (seps : List Tup) (cs : List SNode) (i : Nat)
    (h1 : 1 < cs.length) (hi : i < cs.length) (hu : nodeIsUnderfull B (cs.getD i default) = true) (left : Nat)
    (hl : left = if i + 1 < cs.length then i else i - 1) (m : SNode)
    (hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default) = .one m) :
    muLoop B f (k + 1) seps cs i = muLoop B f k (delAt seps left) (cs.take left ++ [f m] ++ cs.drop (left + 2)) left := by
  have hl1 : left + 1 < cs.length := by split at hl <;> omega
  simp only [muLoop, show (1 < cs.length ∧ i < cs.length) from ⟨h1, hi⟩, and_self, ite_true, hu]
  rw [cws_left B seps cs i h1 hi, ← hl]
  unfold rbCwsAt
  rw [hn]
  simp only []
  have e1 := rb_delAt_setAt cs left m hl1
  have htl : (cs.take left).length = left := by simp; omega
  have hlen1 : (cs.take left ++ [m] ++ cs.drop (left + 2)).length < cs.length := by simp; omega
  have hmr : mapRange f (cs.take left ++ [m] ++ cs.drop (left + 2)) left 1 =
      cs.take left ++ [f m] ++ cs.drop (left + 2) := by
    simp [mapRange, List.drop_append, htl]
  simp only [e1, hlen1, ite_true, hmr, show ((1 : Nat) == 2) = false from rfl, Bool.false_and]

theorem mu_step_two (B : Nat) (f : SNode → SNode) (k : Nat) (seps : List Tup) (cs : List SNode) (i : Nat)
    (h1 : 1 < cs.length) (hi : i < cs.length) (hu : nodeIsUnderfull B (cs.getD i default) = true) (left : Nat)
    (hl : left = if i + 1 < cs.length then i else i - 1) (l : SNode) (s : Tup) (r : SNode)
    (hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default) = .two l s r) :
    ∃ i', muLoop B f (k + 1) seps cs i =
        muLoop B f k (setAt seps left s) (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) i' ∧
      (i' = left ∨ (fill (f l) = fill (cs.getD left default) ∧ fill (f r) = fill (cs.getD (left + 1) default))) := by
  have hl1 : left + 1 < cs.length := by split at hl <;> omega
  simp only [muLoop, show (1 < cs.length ∧ i < cs.length) from ⟨h1, hi⟩, and_self, ite_true, hu]
  rw [cws_left B seps cs i h1 hi, ← hl]
  unfold rbCwsAt
  rw [hn]
  simp only []
  have e1 := rb_setAt_pair cs left l r hl1
  have htl : (cs.take left).length = left := by simp; omega
  have hlen1 : ¬ (cs.take left ++ [l, r] ++ cs.drop (left + 2)).length < cs.length := by simp; omega
  have hmr : mapRange f (cs.take left ++ [l, r] ++ cs.drop (left + 2)) left 2 =
      cs.take left ++ [f l, f r] ++ cs.drop (left + 2) := by
    simp [mapRange, List.drop_append, htl]
  have g1 : (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)).getD left default = f l := by
    rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_right (by omega), htl]
    simp
  have g2 : (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)).getD (left + 1) default = f r := by
    rw [List.getD_eq_getElem?_getD, List.append_assoc, List.getElem?_append_right (by omega), htl]
    simp
  simp only [e1, hlen1, ite_false, hmr, g1, g2, show ((2 : Nat) == 2) = true from rfl, Bool.true_and]
  refine ⟨_, rfl, ?_⟩
  by_cases hb : ((fill (cs.getD left default), fill (cs.getD (left + 1) default)) ==
      (fill (f l), fill (f r))) = true
  · right
    simp only [beq_iff_eq, Prod.mk.injEq] at hb
    exact ⟨hb.1.symm, hb.2.symm⟩
  · left
    simp only [hb]


/-! ### Arithmetic for the fuel bound -/


theorem enc_lt (S x y x' y' : Nat) (hy : y ≤ S) (h : x < x' ∨ (x = x' ∧ y < y')) :
    x * (S + 1) + y < x' * (S + 1) + y' := by
  rcases h with hlt | ⟨rfl, hlt⟩
  · have : (x + 1) * (S + 1) ≤ x' * (S + 1) := Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul] at this
    omega
  · omega

theorem enc_lt_top (S x y : Nat) (hx : x ≤ S) (hy : y ≤ S) : x * (S + 1) + y < (S + 1) * (S + 1) := by
  have : (x + 1) * (S + 1) ≤ (S + 1) * (S + 1) := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul] at this
  omega

theorem enc3_top (S x y z : Nat) (hx : x ≤ S) (hy : y ≤ S) (hz : z ≤ S) :
    (x * (S + 1) + y) * (S + 1) + z < (S + 1) * (S + 1) * (S + 1) := by
  have h1 := enc_lt_top S x y hx hy
  have : (x * (S + 1) + y + 1) * (S + 1) ≤ (S + 1) * (S + 1) * (S + 1) := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul] at this
  omega

theorem szN_pos : ∀ (h : Nat) (n : SNode), 1 ≤ szN h n
  | 0, _ => by simp [szN]
  | _ + 1, .leaf _ => by simp [szN]
  | _ + 1, .branch _ _ => by simp [szN]

theorem lsz_append (h : Nat) (a b : List SNode) : lsz h (a ++ b) = lsz h a + lsz h b := by
  simp [lsz, List.map_append, List.sum_append]

theorem lsz_cons (h : Nat) (a : SNode) (b : List SNode) : lsz h (a :: b) = szN h a + lsz h b := by
  simp [lsz]

theorem len_le_lsz (h : Nat) : ∀ cs : List SNode, cs.length ≤ lsz h cs
  | [] => by simp [lsz]
  | c :: cs => by
    have := len_le_lsz h cs
    have := szN_pos h c
    rw [lsz_cons]; simp only [List.length_cons]; omega

theorem szN_le_branch (h : Nat) (seps : List Tup) (cs : List SNode) (c : SNode) (hc : c ∈ cs) :
    szN h c ≤ szN (h + 1) (.branch seps cs) := by
  have : ∀ l : List SNode, c ∈ l → szN h c ≤ lsz h l := by
    intro l
    induction l with
    | nil => intro hm; simp at hm
    | cons a l ih =>
      intro hm
      rw [lsz_cons]
      rcases List.mem_cons.1 hm with rfl | hm
      · omega
      · have := ih hm; omega
  have := this cs hc
  show szN h c ≤ 1 + lsz h cs
  omega

theorem ufc_append (B : Nat) (a b : List SNode) : ufc B (a ++ b) = ufc B a + ufc B b := by
  simp [ufc, List.countP_append]

theorem ufc_cons (B : Nat) (a : SNode) (b : List SNode) :
    ufc B (a :: b) = (if nodeIsUnderfull B a = true then 1 else 0) + ufc B b := by
  simp only [ufc, List.countP_cons]; omega

theorem ufc_le (B : Nat) (cs : List SNode) : ufc B cs ≤ cs.length := List.countP_le_length

theorem win_eq (cs : List SNode) (left : Nat) (hl : left + 1 < cs.length) :
    cs = cs.take left ++ cs.getD left default :: cs.getD (left + 1) default :: cs.drop (left + 2) := by
  have hd : cs.drop left = cs.getD left default :: cs.getD (left + 1) default :: cs.drop (left + 2) := by
    rw [getD_eq_get cs left (by omega), getD_eq_get cs (left + 1) hl,
      List.drop_eq_getElem_cons (by omega), List.drop_eq_getElem_cons (by omega)]
  conv => lhs; rw [← List.take_append_drop left cs, hd]

theorem getD_take_app (cs ys : List SNode) (left j : Nat) (hj : j < left) (hl : left ≤ cs.length) :
    (cs.take left ++ ys).getD j default = cs.getD j default := by
  have h1 : (cs.take left).length = left := by simp; omega
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_left (by omega),
    List.getElem?_take_of_lt hj]

/-- The loop measure: nodes, then under-full nodes, then children left to scan (base `S + 1`). -/
def meas (S B h : Nat) (cs : List SNode) (i : Nat) : Nat :=
  (lsz h cs * (S + 1) + ufc B cs) * (S + 1) + (cs.length - i)

/-- What the loop needs of the repair `f` (`merge_underfull_below` at the children's height `h`), for the
    nodes `Node::combine` can hand it, of at most `S` nodes: it keeps a weak node weak, never grows it
    (in nodes or in fan-out) and keeps its under-flow flag unless it shrank it. -/
def FOk (B h S : Nat) (f : SNode → SNode) : Prop :=
  ∀ n, PreW h n → szN h n ≤ S →
    Wk2 h (f n) ∧ szN h (f n) ≤ szN h n ∧
    (szN h (f n) = szN h n → nodeIsUnderfull B (f n) = nodeIsUnderfull B n) ∧ fill (f n) ≤ fill n

/-- The step lemma with the window chosen: the pair `(left, left + 1)`. -/
theorem mu_pair (B : Nat) (seps : List Tup) (cs : List SNode) (i : Nat) (h1 : 1 < cs.length) (hi : i < cs.length) :
    ∃ left, left = (if i + 1 < cs.length then i else i - 1) ∧ left + 1 < cs.length ∧ (left = i ∨ left + 1 = i) :=
  ⟨_, rfl, by split <;> omega, by split <;> omega⟩

/-- **The `merge_underfull` loop keeps its children weak** (for every fuel): the child list stays non-empty
    and weak, never grows, and loses nodes for every child it drops. -/
theorem mu_inv (B : Nat) (hB : 4 ≤ B) (h S : Nat) (f : SNode → SNode) (hf : FOk B h S f) :
    ∀ (k : Nat) (seps : List Tup) (cs : List SNode) (i : Nat),
    cs ≠ [] → (∀ c ∈ cs, Wk2 h c) → lsz h cs ≤ S →
    (muLoop B f k seps cs i).2 ≠ [] ∧ (∀ c ∈ (muLoop B f k seps cs i).2, Wk2 h c) ∧
    lsz h (muLoop B f k seps cs i).2 + (cs.length - (muLoop B f k seps cs i).2.length) ≤ lsz h cs ∧
    (muLoop B f k seps cs i).2.length ≤ cs.length
  | 0, seps, cs, i, hne, hw, hS => by
    simp only [muLoop]
    exact ⟨hne, hw, by omega, Nat.le_refl _⟩
  | k + 1, seps, cs, i, hne, hw, hS => by
    by_cases hg : 1 < cs.length ∧ i < cs.length
    · by_cases hu : nodeIsUnderfull B (cs.getD i default) = true
      · obtain ⟨left, hl, hl1, hli⟩ := mu_pair B seps cs i hg.1 hg.2
        have hwa : Wk2 h (cs.getD left default) := hw _ (getD_mem cs _ (by omega))
        have hwb : Wk2 h (cs.getD (left + 1) default) := hw _ (getD_mem cs _ hl1)
        have hwin : lsz h cs = lsz h (cs.take left) + szN h (cs.getD left default) +
            szN h (cs.getD (left + 1) default) + lsz h (cs.drop (left + 2)) := by
          conv => lhs; rw [win_eq cs left hl1]
          simp only [lsz_append, lsz_cons]; omega
        have htl : (cs.take left).length = left := by simp; omega
        have hdl : (cs.drop (left + 2)).length = cs.length - (left + 2) := by simp
        have hmem : ∀ c ∈ cs.take left ++ cs.drop (left + 2), c ∈ cs := fun c hc => by
          rcases List.mem_append.1 hc with hc | hc
          · exact List.mem_of_mem_take hc
          · exact List.mem_of_mem_drop hc
        have comb := nodeCombine_wk B hB h _ _ (seps.getD left default) hwa hwb
        rcases hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default)
          with m | ⟨l, s, r⟩
        · rw [mu_step_one B f k seps cs i hg.1 hg.2 hu left hl m hn]
          rw [hn] at comb
          obtain ⟨hpm, hsz⟩ := comb
          have hfm := hf m hpm (by omega)
          have IH := mu_inv B hB h S f hf k (delAt seps left) (cs.take left ++ [f m] ++ cs.drop (left + 2))
            left (by simp) (fun c hc => by
              rcases List.mem_append.1 hc with hc | hc
              · rcases List.mem_append.1 hc with hc | hc
                · exact hw c (List.mem_of_mem_take hc)
                · simp only [List.mem_singleton] at hc; subst hc; exact hfm.1
              · exact hw c (List.mem_of_mem_drop hc))
            (by simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega)
          have hlen : (cs.take left ++ [f m] ++ cs.drop (left + 2)).length + 1 = cs.length := by
            simp only [List.length_append, List.length_singleton, htl, hdl]; omega
          have hls : lsz h (cs.take left ++ [f m] ++ cs.drop (left + 2)) + 1 ≤ lsz h cs := by
            simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
          obtain ⟨i1, i2, i3, i4⟩ := IH
          refine ⟨i1, i2, by omega, by omega⟩
        · obtain ⟨i', hst, _⟩ := mu_step_two B f k seps cs i hg.1 hg.2 hu left hl l s r hn
          rw [hst]
          rw [hn] at comb
          obtain ⟨hpl, hpr, hsz, _⟩ := comb
          have hfl := hf l hpl (by omega)
          have hfr := hf r hpr (by omega)
          have IH := mu_inv B hB h S f hf k (setAt seps left s) (cs.take left ++ [f l, f r] ++ cs.drop (left + 2))
            i' (by simp) (fun c hc => by
              rcases List.mem_append.1 hc with hc | hc
              · rcases List.mem_append.1 hc with hc | hc
                · exact hw c (List.mem_of_mem_take hc)
                · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
                  rcases hc with rfl | rfl
                  · exact hfl.1
                  · exact hfr.1
              · exact hw c (List.mem_of_mem_drop hc))
            (by simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega)
          have hlen : (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)).length = cs.length := by
            simp only [List.length_append, List.length_cons, List.length_nil, htl, hdl]; omega
          have hls : lsz h (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) ≤ lsz h cs := by
            simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
          obtain ⟨i1, i2, i3, i4⟩ := IH
          refine ⟨i1, i2, by omega, by omega⟩
      · simp only [muLoop, hg, and_self, ite_true, hu]
        exact mu_inv B hB h S f hf k seps cs (i + 1) hne hw hS
    · simp only [muLoop, hg, ite_false]
      exact ⟨hne, hw, by omega, Nat.le_refl _⟩

theorem meas_lt (S B h : Nat) (cs cs' : List SNode) (i i' : Nat) (hS' : lsz h cs' ≤ S)
    (hlex : lsz h cs' < lsz h cs ∨ (lsz h cs' = lsz h cs ∧
      (ufc B cs' < ufc B cs ∨ (ufc B cs' = ufc B cs ∧ cs'.length - i' < cs.length - i)))) :
    meas S B h cs' i' < meas S B h cs i := by
  unfold meas
  have h1 := len_le_lsz h cs'
  have h2 := ufc_le B cs'
  apply enc_lt S _ _ _ _ (by omega)
  rcases hlex with h3 | ⟨e, h3 | ⟨e2, h4⟩⟩
  · left; exact enc_lt S _ _ _ _ (by omega) (Or.inl h3)
  · left; exact enc_lt S _ _ _ _ (by omega) (Or.inr ⟨e, h3⟩)
  · right; refine ⟨?_, by omega⟩
    rw [e, e2]

theorem ufc_win (B : Nat) (cs : List SNode) (left : Nat) (hl : left + 1 < cs.length) :
    ufc B cs = ufc B (cs.take left) + ((if nodeIsUnderfull B (cs.getD left default) = true then 1 else 0) +
      (if nodeIsUnderfull B (cs.getD (left + 1) default) = true then 1 else 0)) + ufc B (cs.drop (left + 2)) := by
  conv => lhs; rw [win_eq cs left hl]
  simp only [ufc_append, ufc_cons]
  have : ufc B [] = 0 := rfl
  omega

/-- A branch's under-full flag depends on its fan-out only. -/
theorem nuf_of_fill (B : Nat) {n m : SNode} (hn : ∃ s c, n = .branch s c) (hm : ∃ s c, m = .branch s c)
    (hf : fill n = fill m) : nodeIsUnderfull B n = nodeIsUnderfull B m := by
  obtain ⟨s1, c1, rfl⟩ := hn
  obtain ⟨s2, c2, rfl⟩ := hm
  simp only [fill] at hf
  simp [nodeIsUnderfull, brIsUnderfull, hf]

theorem wk2_isbranch {h : Nat} (hh : 1 ≤ h) {n : SNode} (hw : Wk2 h n) : ∃ s c, n = .branch s c := by
  cases h with
  | zero => omega
  | succ h =>
    obtain ⟨s, c, rfl, _⟩ := wk2_branch hw
    exact ⟨s, c, rfl⟩

theorem prew_isbranch {h : Nat} (hh : 1 ≤ h) {n : SNode} (hw : PreW h n) : ∃ s c, n = .branch s c := by
  cases h with
  | zero => omega
  | succ h =>
    cases n with
    | leaf _ => exact absurd hw (by simp [PreW])
    | branch s c => exact ⟨s, c, rfl⟩

/-- **Enough fuel: the loop ends with every child not under-full** (when two or more remain). -/
theorem mu_done (B : Nat) (hB : 4 ≤ B) (h : Nat) (hh : 1 ≤ h) (S : Nat) (f : SNode → SNode)
    (hf : FOk B h S f) :
    ∀ (k : Nat) (seps : List Tup) (cs : List SNode) (i : Nat),
    (∀ c ∈ cs, Wk2 h c) → (∀ j, j < i → j < cs.length → nodeIsUnderfull B (cs.getD j default) = false) →
    lsz h cs ≤ S → meas S B h cs i < k →
    2 ≤ (muLoop B f k seps cs i).2.length → ∀ c ∈ (muLoop B f k seps cs i).2, nodeIsUnderfull B c = false
  | 0, seps, cs, i, hw, hinv, hS, hm, _ => by omega
  | k + 1, seps, cs, i, hw, hinv, hS, hm, hlen2 => by
    by_cases hg : 1 < cs.length ∧ i < cs.length
    · by_cases hu : nodeIsUnderfull B (cs.getD i default) = true
      · obtain ⟨left, hl, hl1, hli⟩ := mu_pair B seps cs i hg.1 hg.2
        have hwa : Wk2 h (cs.getD left default) := hw _ (getD_mem cs _ (by omega))
        have hwb : Wk2 h (cs.getD (left + 1) default) := hw _ (getD_mem cs _ hl1)
        have hwin : lsz h cs = lsz h (cs.take left) + szN h (cs.getD left default) +
            szN h (cs.getD (left + 1) default) + lsz h (cs.drop (left + 2)) := by
          conv => lhs; rw [win_eq cs left hl1]
          simp only [lsz_append, lsz_cons]; omega
        have hufw := ufc_win B cs left hl1
        have htl : (cs.take left).length = left := by simp; omega
        have hdl : (cs.drop (left + 2)).length = cs.length - (left + 2) := by simp
        have hinv' : ∀ (ys : List SNode) (j : Nat), j < left → j < (cs.take left ++ ys).length →
            nodeIsUnderfull B ((cs.take left ++ ys).getD j default) = false := fun ys j hj _ => by
          rw [getD_take_app cs ys left j hj (by omega)]
          exact hinv j (by omega) (by omega)
        have comb := nodeCombine_wk B hB h _ _ (seps.getD left default) hwa hwb
        rcases hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default)
          with m | ⟨l, s, r⟩
        · rw [mu_step_one B f k seps cs i hg.1 hg.2 hu left hl m hn] at hlen2 ⊢
          rw [hn] at comb
          obtain ⟨hpm, hsz⟩ := comb
          have hfm := hf m hpm (by omega)
          have hls : lsz h (cs.take left ++ [f m] ++ cs.drop (left + 2)) + 1 ≤ lsz h cs := by
            simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
          have hlenn : (cs.take left ++ [f m] ++ cs.drop (left + 2)).length + 1 = cs.length := by
            simp only [List.length_append, List.length_singleton, htl, hdl]; omega
          refine mu_done B hB h hh S f hf k _ _ left (fun c hc => ?_) (fun j hj hjl => ?_) (by omega) ?_ hlen2
          · rcases List.mem_append.1 hc with hc | hc
            · rcases List.mem_append.1 hc with hc | hc
              · exact hw c (List.mem_of_mem_take hc)
              · simp only [List.mem_singleton] at hc; subst hc; exact hfm.1
            · exact hw c (List.mem_of_mem_drop hc)
          · rw [List.append_assoc]
            exact hinv' _ j hj (by rw [← List.append_assoc]; exact hjl)
          · exact Nat.lt_of_lt_of_le (meas_lt S B h cs _ i left (by omega) (Or.inl (by omega))) (by omega)
        · obtain ⟨i', hst, hi'⟩ := mu_step_two B f k seps cs i hg.1 hg.2 hu left hl l s r hn
          rw [hst] at hlen2 ⊢
          rw [hn] at comb
          obtain ⟨hpl, hpr, hsz, hcomb⟩ := comb
          have hfl := hf l hpl (by omega)
          have hfr := hf r hpr (by omega)
          obtain ⟨hf1, hnl, hnr⟩ := hcomb.resolve_left (by omega)
          have hia : nodeIsUnderfull B (cs.getD left default) = true ∨
              nodeIsUnderfull B (cs.getD (left + 1) default) = true := by
            rcases hli with e | e
            · left; rw [e]; exact hu
            · right; rw [e]; exact hu
          have hi'l : i' = left := by
            rcases hi' with e | ⟨e1, e2⟩
            · exact e
            · exfalso
              have fa := hfl.2.2.2
              have fb := hfr.2.2.2
              have ea : fill (cs.getD left default) = fill l := by omega
              have eb : fill (cs.getD (left + 1) default) = fill r := by omega
              have ua := nuf_of_fill B (wk2_isbranch hh hwa) (prew_isbranch hh hpl) ea
              have ub := nuf_of_fill B (wk2_isbranch hh hwb) (prew_isbranch hh hpr) eb
              rcases hia with e | e
              · rw [ua, hnl] at e; exact absurd e (by simp)
              · rw [ub, hnr] at e; exact absurd e (by simp)
          subst hi'l
          have hls : lsz h (cs.take i' ++ [f l, f r] ++ cs.drop (i' + 2)) ≤ lsz h cs := by
            simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
          have hlenn : (cs.take i' ++ [f l, f r] ++ cs.drop (i' + 2)).length = cs.length := by
            simp only [List.length_append, List.length_cons, List.length_nil, htl, hdl]; omega
          refine mu_done B hB h hh S f hf k _ _ i' (fun c hc => ?_) (fun j hj hjl => ?_) (by omega) ?_ hlen2
          · rcases List.mem_append.1 hc with hc | hc
            · rcases List.mem_append.1 hc with hc | hc
              · exact hw c (List.mem_of_mem_take hc)
              · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
                rcases hc with rfl | rfl
                · exact hfl.1
                · exact hfr.1
            · exact hw c (List.mem_of_mem_drop hc)
          · rw [List.append_assoc]
            exact hinv' _ j hj (by rw [← List.append_assoc]; exact hjl)
          · refine Nat.lt_of_lt_of_le (meas_lt S B h cs _ i i' (by omega) ?_) (by omega)
            by_cases hlt : lsz h (cs.take i' ++ [f l, f r] ++ cs.drop (i' + 2)) < lsz h cs
            · exact Or.inl hlt
            · right
              refine ⟨by omega, Or.inl ?_⟩
              have e1 : szN h (f l) = szN h l := by simp only [lsz_append, lsz_cons] at hlt hls; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
              have e2 : szN h (f r) = szN h r := by simp only [lsz_append, lsz_cons] at hlt hls; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
              have u1 := hfl.2.2.1 e1
              have u2 := hfr.2.2.1 e2
              rw [hnl] at u1
              rw [hnr] at u2
              have : ufc B (cs.take i' ++ [f l, f r] ++ cs.drop (i' + 2)) =
                  ufc B (cs.take i') + ufc B (cs.drop (i' + 2)) := by
                simp only [ufc_append, ufc_cons, u1, u2]
                have : ufc B [] = 0 := rfl
                simp; omega
              rw [this, hufw]
              rcases hia with e | e
              · rw [if_pos e]; split <;> omega
              · rw [if_pos e]; split <;> omega
      · simp only [muLoop, hg, and_self, ite_true, hu] at hlen2 ⊢
        refine mu_done B hB h hh S f hf k seps cs (i + 1) hw (fun j hj hjl => ?_) hS ?_ hlen2
        · by_cases hji : j < i
          · exact hinv j hji hjl
          · have : j = i := by omega
            subst this
            simpa using hu
        · refine Nat.lt_of_lt_of_le (meas_lt S B h cs cs i (i + 1) hS (Or.inr ⟨rfl, Or.inr ⟨rfl, by omega⟩⟩)) (by omega)
    · simp only [muLoop, hg, ite_false] at hlen2 ⊢
      intro c hc
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hc
      rw [← getD_eq_get cs j hj]
      exact hinv j (by omega) hj

/-- Fuel that suffices for a loop over a child list of at most `S` nodes (every nested loop is smaller). -/
def fuelBound (S : Nat) : Nat := (S + 1) * (S + 1) * (S + 1)

/-- A non-empty weak child list that is all non-under-full once it has two children makes a weak branch. -/
theorem wk2_of_loop (B : Nat) (hB : 4 ≤ B) (h : Nat) (seps : List Tup) (cs : List SNode) (hne : cs ≠ [])
    (hw : ∀ c ∈ cs, Wk2 h c) (hnuf : 2 ≤ cs.length → h = 0 ∨ ∀ c ∈ cs, nodeIsUnderfull B c = false) :
    Wk2 (h + 1) (.branch seps cs) := by
  by_cases hl : 2 ≤ cs.length
  · left
    exact ⟨hl, fun c hc => wk2_nuf B hB h c (hw c hc) ((hnuf hl).imp id (fun e => e c hc))⟩
  · cases cs with
    | nil => exact absurd rfl hne
    | cons c rest =>
      cases rest with
      | nil => exact Or.inr ⟨c, rfl, hw c (by simp)⟩
      | cons d rest' => simp at hl

/-- **The whole `merge_underfull` loop**, given enough fuel: the repaired children make a weak branch
    (every child `Fan2` once there are two or more), and the loop never grows the children. -/
theorem mu_loop (B : Nat) (hB : 4 ≤ B) (h S : Nat) (f : SNode → SNode) (hf : FOk B h S f) (N : Nat)
    (hN : fuelBound S ≤ N) (seps : List Tup) (cs : List SNode) (hne : cs ≠ []) (hw : ∀ c ∈ cs, Wk2 h c)
    (hS : lsz h cs ≤ S) :
    Wk2 (h + 1) (.branch (muLoop B f N seps cs 0).1 (muLoop B f N seps cs 0).2) ∧
    lsz h (muLoop B f N seps cs 0).2 + (cs.length - (muLoop B f N seps cs 0).2.length) ≤ lsz h cs ∧
    (muLoop B f N seps cs 0).2.length ≤ cs.length := by
  obtain ⟨i1, i2, i3, i4⟩ := mu_inv B hB h S f hf N seps cs 0 hne hw hS
  refine ⟨wk2_of_loop B hB h _ _ i1 i2 (fun h2 => ?_), i3, i4⟩
  by_cases hh : h = 0
  · exact Or.inl hh
  · right
    have h1 := len_le_lsz h cs
    have h2' := ufc_le B cs
    have hm : meas S B h cs 0 < N := by
      have := enc3_top S (lsz h cs) (ufc B cs) (cs.length - 0) hS (by omega) (by omega)
      unfold meas fuelBound at *
      omega
    exact mu_done B hB h (by omega) S f hf N seps cs 0 hw (fun j hj _ => by omega) hS hm h2

theorem mergeUnderfullBelow_zero (B N : Nat) (n : SNode) : mergeUnderfullBelow B N 0 n = n := by
  cases n <;> rfl

/-- **`merge_underfull_below` meets the loop's needs** (`FOk`), given enough fuel. -/
theorem mub_ok (B : Nat) (hB : 4 ≤ B) (N S : Nat) (hN : fuelBound S ≤ N) :
    ∀ h, FOk B h S (mergeUnderfullBelow B N h)
  | 0 => fun n hp hs => by
    rw [mergeUnderfullBelow_zero]
    obtain ⟨b, rfl⟩ : ∃ b, n = .leaf b := by
      cases n with
      | leaf b => exact ⟨b, rfl⟩
      | branch _ _ => exact absurd hp (by simp [PreW])
    exact ⟨trivial, Nat.le_refl _, fun _ => rfl, Nat.le_refl _⟩
  | h + 1 => fun n hp hs => by
    cases n with
    | leaf _ => exact absurd hp (by simp [PreW])
    | branch seps cs =>
      obtain ⟨h2, hcw⟩ := hp
      have hne : cs ≠ [] := fun e => by rw [e] at h2; simp at h2
      have hS : lsz h cs ≤ S := by
        have : szN (h + 1) (SNode.branch seps cs) = 1 + lsz h cs := rfl
        omega
      by_cases hany : cs.any (nodeIsUnderfull B) = true
      · simp only [mergeUnderfullBelow, hany, ite_true]
        obtain ⟨w, sz, ln⟩ := mu_loop B hB h S _ (mub_ok B hB N S hN h) N hN seps cs hne hcw hS
        refine ⟨w, ?_, fun heq => ?_, ?_⟩
        · show 1 + lsz h _ ≤ 1 + lsz h cs
          omega
        · have hl : (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).2.length = cs.length := by
            have : lsz h (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).2 = lsz h cs := by
              have : szN (h + 1) (SNode.branch (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).1
                  (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).2) =
                  1 + lsz h (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).2 := rfl
              have h' : szN (h + 1) (SNode.branch seps cs) = 1 + lsz h cs := rfl
              omega
            omega
          simp [nodeIsUnderfull, brIsUnderfull, hl]
        · show (muLoop B (mergeUnderfullBelow B N h) N seps cs 0).2.length ≤ cs.length
          exact ln
      · simp only [mergeUnderfullBelow, hany]
        have hnu : ∀ c ∈ cs, nodeIsUnderfull B c = false := fun c hc => by
          by_cases e : nodeIsUnderfull B c = true
          · exact absurd (List.any_eq_true.2 ⟨c, hc, e⟩) hany
          · simpa using e
        refine ⟨Or.inl ⟨h2, fun c hc => wk2_nuf B hB h c (hcw c hc) (Or.inr (hnu c hc))⟩, Nat.le_refl _,
          fun _ => rfl, Nat.le_refl _⟩

/-! ### `strip_empty` -/

theorem delAt_sublist (cs : List SNode) (i : Nat) : (delAt cs i).Sublist cs := by
  unfold delAt
  have h1 : (cs.drop (i + 1)).Sublist (cs.drop i) := List.drop_sublist_drop_left _ (by omega)
  have h2 : (cs.take i ++ cs.drop (i + 1)).Sublist (cs.take i ++ cs.drop i) :=
    List.Sublist.append (List.Sublist.refl _) h1
  rw [List.take_append_drop] at h2
  exact h2

/-- `strip_empty` returns a sub-list of the children, with no empty child in it. -/
theorem stripEmpty_sub (seps : List Tup) (cs : List SNode) (i : Nat)
    (h0 : ∀ c ∈ cs.take i, isEmptyNode c = false) :
    (stripEmpty seps cs i).2.Sublist cs ∧ ∀ c ∈ (stripEmpty seps cs i).2, isEmptyNode c = false := by
  rw [stripEmpty]
  by_cases hi : i < cs.length
  · simp only [hi, dif_pos]
    by_cases he : isEmptyNode (cs.getD i default) = true
    · simp only [he, ite_true]
      have hl : (delAt cs i).length = cs.length - 1 := by simp [delAt]; omega
      have := stripEmpty_sub (if seps.isEmpty then seps else delAt seps (min i (seps.length - 1))) (delAt cs i) i
        (by rw [rb_delAt_take]; exact h0)
      exact ⟨this.1.trans (delAt_sublist cs i), this.2⟩
    · simp only [he, ite_false]
      have := stripEmpty_sub seps cs (i + 1) (by
        intro c hc
        rw [List.take_succ, List.getElem?_eq_getElem hi] at hc
        simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hc
        rcases hc with hc | rfl
        · exact h0 c hc
        · rw [← getD_eq_get cs i hi]; simpa using he)
      exact this
  · simp only [hi, dif_neg, not_false_eq_true]
    refine ⟨List.Sublist.refl _, fun c hc => h0 c ?_⟩
    rw [List.take_of_length_le (by omega)]
    exact hc
termination_by cs.length - i
decreasing_by
  · simp only [delAt, List.length_append, List.length_take, List.length_drop]; omega
  · omega

/-! ### `Node::remove_batch` -/

theorem fuelBound_mono {a b : Nat} (h : a ≤ b) : fuelBound a ≤ fuelBound b := by
  unfold fuelBound
  have h1 : a + 1 ≤ b + 1 := by omega
  exact Nat.mul_le_mul (Nat.mul_le_mul h1 h1) h1

theorem sum_map_le {α : Type} (l : List α) (f g : α → Nat) (h : ∀ a ∈ l, f a ≤ g a) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have := h a (by simp)
    have := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    omega

theorem sublist_sum_le : ∀ {l1 l2 : List Nat}, l1.Sublist l2 → l1.sum ≤ l2.sum
  | _, _, .slnil => Nat.le_refl _
  | _, _, .cons a h => by have := sublist_sum_le h; simp only [List.sum_cons]; omega
  | _, _, .cons_cons a h => by have := sublist_sum_le h; simp only [List.sum_cons]; omega

/-- What `Node::remove_batch` hands up, for `Fan2`: a drained (empty) leaf or a weak node, and no bigger
    than the node it replaces. -/
def FPost (h : Nat) (n n' : SNode) : Prop :=
  (isEmptyNode n' = true ∨ Wk2 h n') ∧ szN h n' ≤ szN h n

/-- **`Node::remove_batch` keeps every branch at two or more children, up to a weak result**: for a `Fan2`
    node of height `h` and any batch, with `fuel` at least `fuelBound (szN h n)` (the loop measure's range:
    `(size + 1)^3`), the result is empty or weak (a `Fan2` node, or a chain of one-child branches ending in
    one) and not bigger than the input. -/
theorem nodeRB_fan2 (B : Nat) (hB : 4 ≤ B) (N : Nat) : ∀ (h : Nat) (n : SNode) (rms : List Tup),
    TWFn h n → Fan2 h n → fuelBound (szN h n) ≤ N → FPost h n (nodeRemoveBatch B N h n rms)
  | 0, .leaf b, rms, _, _, _ => by
    simp only [nodeRemoveBatch, FPost, szN]
    exact ⟨Or.inr trivial, Nat.le_refl _⟩
  | 0, .branch _ _, _, hq, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .leaf _, _, hq, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .branch seps cs, rms, hq, hf, hN => by
    have hcw := twfn_children hq
    have hcl : ∀ c ∈ cs, Fan2 h c := hf.2
    have hcs : cs ≠ [] := fun e => by have := hf.1; rw [e] at this; simp at this
    have hps1 := route_map_fst seps cs rms hcs
    have hcsz : szN (h + 1) (SNode.branch seps cs) = 1 + lsz h cs := rfl
    have hpost : ∀ p ∈ route seps cs rms, FPost h p.1
        (if p.2 = [] then p.1 else nodeRemoveBatch B N h p.1 p.2) := by
      intro p hp
      have hp1 : p.1 ∈ cs := by rw [← hps1]; exact List.mem_map.2 ⟨p, hp, rfl⟩
      by_cases hp2 : p.2 = []
      · simp only [hp2, ite_true]
        exact ⟨Or.inr (fan2_wk2 h _ (hcl _ hp1)), Nat.le_refl _⟩
      · simp only [hp2, ite_false]
        exact nodeRB_fan2 B hB N h p.1 p.2 (hcw _ hp1) (hcl _ hp1)
          (Nat.le_trans (fuelBound_mono (szN_le_branch h seps cs _ hp1)) hN)
    obtain ⟨kids, hkids⟩ : ∃ kids, kids = (route seps cs rms).map
        (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B N h p.1 p.2) := ⟨_, rfl⟩
    have hK1 : ∀ c ∈ kids, isEmptyNode c = true ∨ Wk2 h c := by
      intro c hc
      rw [hkids] at hc
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hc
      exact (hpost p hp).1
    have hK2 : lsz h kids ≤ lsz h cs := by
      have : lsz h kids ≤ ((route seps cs rms).map (fun p => szN h p.1)).sum := by
        rw [hkids]
        unfold lsz
        rw [List.map_map]
        exact sum_map_le _ _ _ (fun p hp => (hpost p hp).2)
      have e : lsz h cs = ((route seps cs rms).map (fun p => szN h p.1)).sum := by
        have h1 : lsz h ((route seps cs rms).map Prod.fst) = lsz h cs := by rw [hps1]
        rw [← h1]
        unfold lsz
        simp [List.map_map, Function.comp_def]
      omega
    simp only [nodeRemoveBatch]
    rw [← hkids]
    obtain ⟨hsub, hne⟩ := stripEmpty_sub seps kids 0 (by simp)
    have hst1 : ∀ c ∈ (stripEmpty seps kids 0).2, Wk2 h c := by
      intro c hc
      rcases hK1 c (hsub.subset hc) with e | e
      · exact absurd e (by simp [hne c hc])
      · exact e
    have hst2 : lsz h (stripEmpty seps kids 0).2 ≤ lsz h kids := by
      unfold lsz
      exact sublist_sum_le (hsub.map (szN h))
    by_cases hst : (stripEmpty seps kids 0).2 = []
    · simp only [hst, ite_true]
      refine ⟨Or.inl (rb_drn_empty ⟨StrLeaf.empty, rfl, [], empty_valid, rfl⟩), ?_⟩
      simp only [szN]
      omega
    · simp only [hst, ite_false]
      have hS : lsz h (stripEmpty seps kids 0).2 ≤ szN (h + 1) (SNode.branch seps cs) := by omega
      obtain ⟨w, sz, _⟩ := mu_loop B hB h _ _ (mub_ok B hB N _ hN h) N hN (stripEmpty seps kids 0).1
        (stripEmpty seps kids 0).2 hst hst1 hS
      refine ⟨Or.inr w, ?_⟩
      show 1 + lsz h (muLoop B (mergeUnderfullBelow B N h) N (stripEmpty seps kids 0).1
        (stripEmpty seps kids 0).2 0).2 ≤ szN (h + 1) (SNode.branch seps cs)
      omega

/-! ### The root collapse and `PageTree::remove_batch` -/

/-- **The root-collapse loop turns a weak root into a `Fan2` one.** -/
theorem collapse_fan2 : ∀ (h : Nat) (n : SNode), Wk2 h n → Fan2 (collapse h n).2 (collapse h n).1
  | 0, .leaf _, _ => by simp only [collapse]; exact trivial
  | 0, .branch _ _, hw => absurd hw (by simp [Wk2])
  | h + 1, .leaf _, hw => absurd hw (by simp [Wk2])
  | h + 1, .branch seps cs, hw => by
    cases cs with
    | nil => rcases hw with ⟨h2, _⟩ | ⟨c, hc, _⟩ <;> simp at *
    | cons c1 rest =>
      cases rest with
      | nil =>
        rcases hw with ⟨h2, _⟩ | ⟨c, hc, hwc⟩
        · simp at h2
        · simp only [List.cons.injEq, and_true] at hc
          subst hc
          simp only [collapse]
          exact collapse_fan2 h c1 hwc
      | cons c2 rest2 =>
        simp only [collapse]
        rcases hw with hf | ⟨c, hc, _⟩
        · exact hf
        · simp at hc

theorem leafAt0_fan2 (p : SNode × Nat) (hf : Fan2 p.2 p.1) : Fan2 (leafAt0 p).2 (leafAt0 p).1 := by
  obtain ⟨n, h⟩ := p
  cases n with
  | leaf b => exact (trivial : Fan2 0 (SNode.leaf b))
  | branch _ _ => exact hf

/-- **`PageTree::remove_batch` preserves `Fan2`** (and `TInvL`, with the removed content, by
    `removeBatch_spec`). The model's `merge_underfull` loops run on a fuel; the Rust `while` loops do not.
    The result is `Fan2` when the fuel is at least `fuelBound (szN t.h t.root) = (size + 1)^3`, where
    `szN` counts the tree's nodes: the loop's measure (nodes, under-full nodes, children left to scan)
    is below that bound, so no loop in the call runs dry. (For a smaller fuel the claim is false: a
    loop stopped early leaves under-full, possibly one-child, children.) -/
theorem removeBatch_fan2 (B : Nat) (hB : 4 ≤ B) (t : PageTree) (rms : List Tup) (hsb : SB rms)
    (ht : TInvL t) (hf : Fan2 t.h t.root) (fuel : Nat) (hfuel : fuelBound (szN t.h t.root) ≤ fuel) :
    ∃ t', PageTree.removeBatch B fuel t rms = some t' ∧ TInvL t' ∧ Fan2 t'.h t'.root ∧
      ∀ x, x ∈ toList t'.h t'.root ↔ (x ∈ toList t.h t.root ∧ x ∉ rms) := by
  obtain ⟨t', h1, h2, h3⟩ := removeBatch_spec B hB t rms hsb ht fuel
  refine ⟨t', h1, h2, ?_, h3⟩
  unfold PageTree.removeBatch at h1
  by_cases hnil : rms = []
  · simp only [hnil, ite_true, Option.some.injEq] at h1
    subst h1; exact hf
  · have hadj : adjLe rms = true := (adjLe_iff rms).2 hsb
    simp [hnil, hadj] at h1
    subst h1
    have hp := nodeRB_fan2 B hB fuel t.h t.root rms ht.1.1 hf hfuel
    rcases hp.1 with he | hw
    · -- drained: an empty leaf
      have : ∃ b, nodeRemoveBatch B fuel t.h t.root rms = .leaf b := by
        generalize nodeRemoveBatch B fuel t.h t.root rms = n' at he
        cases n' with
        | leaf b => exact ⟨b, rfl⟩
        | branch _ _ => simp [isEmptyNode] at he
      obtain ⟨b, hb⟩ := this
      rw [hb]
      have hcol : collapse t.h (SNode.leaf b) = (SNode.leaf b, t.h) := by cases t.h <;> rfl
      simp only [hcol, leafAt0]
      exact (trivial : Fan2 0 (SNode.leaf b))
    · exact leafAt0_fan2 _ (collapse_fan2 t.h _ hw)

/-- **`PageTree::remove` preserves `Fan2`**: `remove_spec` returns it (under the same `RegT` hypothesis). -/
theorem remove_fan2 (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (ht : TInvL t)
    (hF : Fan2 t.h t.root) (hR : RegT t.h t.root) :
    Fan2 (t.remove B k d).2.h (t.remove B k d).2.root :=
  (remove_spec B hB t k d ht hF hR).2.1

end StrTree
