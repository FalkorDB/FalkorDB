import OptimizerScan.IndexSound
/-!
# The fallback scan keeps what the pushed query holds on

`NodeByIndexScanOp::next` / `EdgeByIndexScanOp::next` (`node_by_index_scan.rs`,
`edge_by_index_scan.rs`) answer from the index when `can_utilize_index` accepts the evaluated query.
Otherwise (a value no index lookup answers exactly, an empty `IN` list, ...) they scan the label and
keep the entities `Runtime::node_holds` / `relationship_holds` keep, i.e. the entities
`IndexQuery::holds` (`qholds`) accepts; the planner may have dropped the filter it pushed, or kept
it, and the scan must not lose a row the filter would keep.

This file proves the half of that contract the headline theorems need: **whatever `try_filter_pushdown`
pushes, `qholds` accepts every node the filter it replaces accepts** (`pushAnd_holds`,
`pushOr_holds`, `servedDisj_holds`, `conjScan_holds`, `trySingle_holds`, `holds_merge`). The proof
does not mention the index: it is the fallback's correctness, independent of any index.
-/
namespace OptimizerScan.Index

/-- The conjunct shapes of an AND the headline theorem covers: a covered atom with no strict
string comparison, or (#4101) an `OR` of covered atoms. -/
def goodConj : A → Bool
  | .disj bs => bs.all goodA
  | a => goodA a && !strictStr a

/-- Literals the array tree answers exactly for membership: non-lossy Int, String, Bool
(`Q.contains` is built for `b`/`i`/`s`, `build_query_node` `ArrayContains` arm). -/
def goodC : V → Bool
  | .i x => !lossy x
  | .s _ => true
  | .b _ => true
  | _ => false

/-- `x IN n.k`, with a literal `x` and the bare property on the right. -/
def goodAC : A → Bool
  | .inn (.lit c) (.term (.prop _)) => goodC c
  | _ => false

/-- The conjuncts the AND branch handles with array-contains: a covered atom (no strict string
bound), an `OR` of covered atoms (#4101), or an array-contains. -/
def okA (a : A) : Prop := goodConj a = true ∨ goodAC a = true

/-- The filter shapes `utilize_sound_ac` adds: a single array-contains atom, or an AND whose
conjuncts are covered atoms (no strict string bound), `OR`s of covered atoms (#4101) or
array-contains atoms. -/
def goodFAC : F → Bool
  | .atom a => goodAC a
  | .and as => as.all (fun a => goodConj a || goodAC a)
  | .or _ => false

section
variable (idx : Nat → List Nat) (L : Nat)

theorem holds_ne_null (op : Op) (v c : V) (h : op.holds v c = true) : v ≠ V.null := by
  rintro rfl
  cases op <;> simp [Op.holds, eq3, ord3] at h

/-- A comparison against a literal that holds on the property is accepted by the query
`build_op_query` builds from it. -/
theorem holds_buildOp (op : Op) (k : Nat) (c : V) (n : Node)
    (h : op.holds (n.prop k) c = true) :
    qholds (evalIQ (buildOp op k (.lit c))) n = true := by
  have hn := holds_ne_null op _ _ h
  cases op <;>
    simp_all [buildOp, evalIQ, evalC, evalT, qholds, qraises, qvalues, loHolds, hiHolds, Op.holds]

theorem inList_items (p : V) (vs : List V) (h : inList p vs = true) :
    p ≠ V.null ∧ inList p (inListItems vs) = true := by
  have hy : ∃ y ∈ vs, eq3 p y = some true := by
    simpa [inList, List.any_eq_true] using h
  obtain ⟨y, hy, hpy⟩ := hy
  have hp : p ≠ V.null := by rintro rfl; simp [eq3] at hpy
  refine ⟨hp, ?_⟩
  unfold inListItems
  split
  · exact h
  · next hn =>
    have hyp : isPrim y = true := by
      have hn' : ¬ (vs.any (fun v => !isPrim v && v != V.null) = true) := fun h' => hn (by simp [h'])
      simp only [List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne, ne_eq,
        not_exists, not_and] at hn'
      have := hn' y hy
      cases hy' : isPrim y
      · have hyn : y ≠ V.null := by rintro rfl; simp [eq3] at hpy
        exact (this hy' hyn).elim
      · rfl
    simp only [inList, List.any_eq_true]
    exact ⟨y, List.mem_filter.mpr ⟨hy, hyp⟩, by simp [hpy]⟩

/-- What `try_single_filter_scan` pushes for a covered atom is accepted by every node the atom
accepts. -/
theorem trySingle_holds (opq : Nat → Node → Bool) (a : A) (ha : goodA a = true ∨ goodAC a = true)
    (L' : Nat) (q : IQ) (h : trySingle idx [L] a = some (L', q)) (n : Node)
    (hv : evalA opq n a = true) : qholds (evalIQ q) n = true := by
  rcases ha with hg | hg
  · match a, hg with
    | .cmp op (.prop k) (.lit c), hg =>
      simp only [trySingle, hasT, firstP, findLabel_single, Option.bind_eq_bind] at h
      by_cases hk : k ∈ idx L <;> simp [hk] at h
      obtain ⟨rfl, rfl⟩ := h
      exact holds_buildOp op k c n (by simpa [evalA, evalT] using hv)
    | .cmp op (.lit c) (.prop k), hg =>
      simp only [trySingle, hasT, firstP, findLabel_single, Option.bind_eq_bind] at h
      by_cases hk : k ∈ idx L <;> simp [hk] at h
      obtain ⟨rfl, rfl⟩ := h
      refine holds_buildOp op.flip k c n ?_
      rw [holds_flip']
      simpa [evalA, evalT] using hv
    | .inn (.prop k) (.list ts), hg =>
      simp only [goodA] at hg
      have hnt : ts.any hasT = false := by
        simp only [List.any_eq_false]
        intro t ht
        have := List.all_eq_true.mp hg t ht
        cases t <;> simp_all [goodLitT, hasT]
      have hnest : nestedList (.list ts) = false := by
        simp only [nestedList, List.any_eq_false]
        intro t ht
        have := List.all_eq_true.mp hg t ht
        rcases t with _ | ⟨_ | _ | _ | _ | _ | _⟩ | _ | _ | _ | _ <;> simp_all [goodLitT, goodV]
      simp only [trySingle, hasT, hasR, hnt, firstP, findLabel_single, Option.bind_eq_bind,
        anyPropR, hnest] at h
      by_cases hk : k ∈ idx L <;> simp [hk] at h
      obtain ⟨rfl, rfl⟩ := h
      have hmap : ts.map (evalT n) = ts.map evalC :=
        List.map_congr_left (fun t ht => evalT_good n t (List.all_eq_true.mp hg t ht))
      simp only [evalA, evalT, hmap] at hv
      obtain ⟨hne, hin⟩ := inList_items _ _ hv
      simp [evalIQ, listVals, qholds, qraises, qvalues, hin]
    | .opq i, _ => simp [trySingle] at h
  · match a, hg with
    | .inn (.lit c) (.term (.prop k)), hg =>
      simp only [trySingle, hasT, hasR, findLabel, List.find?, Option.bind_eq_bind] at h
      by_cases hk : k ∈ idx L
      · simp [hk] at h
        obtain ⟨rfl, rfl⟩ := h
        cases hp : n.prop k <;>
          simp_all [evalA, evalT, evalIQ, evalC, qholds, qraises, qvalues]
      · simp [hk] at h

theorem holds_and2 (a b : IQ) (n : Node) (ha : qholds (evalIQ a) n = true)
    (hb : qholds (evalIQ b) n = true) : qholds (evalIQ (.and [a, b])) n = true := by
  simp only [evalIQ, evalIQs, qholds, qraises, qvalues, raisesAny, valuesAll, Bool.or_false,
    Bool.and_true] at ha hb ⊢
  generalize qraises (evalIQ a) n = ra at *
  generalize qraises (evalIQ b) n = rb at *
  generalize qvalues (evalIQ a) n = va at *
  generalize qvalues (evalIQ b) n = vb at *
  cases ra <;> cases rb <;> cases va <;> cases vb <;> simp_all

/-- `merge_range_queries` keeps what both queries hold on. -/
theorem holds_merge (a b : IQ) (n : Node) (ha : qholds (evalIQ a) n = true)
    (hb : qholds (evalIQ b) n = true) : qholds (evalIQ (mergeRange a b)) n = true := by
  cases a <;> cases b <;> simp only [mergeRange] <;> (try exact holds_and2 _ _ n ha hb)
  rename_i k lo hi il ih k' lo' hi' il' ih'
  split
  · next hkk =>
    subst hkk
    split
    · exact holds_and2 _ _ n ha hb
    · simp only [evalIQ, qholds, qraises, qvalues, Bool.false_or] at ha hb ⊢
      rcases lo with _ | l <;> rcases lo' with _ | l' <;> rcases hi with _ | h <;>
        rcases hi' with _ | h' <;> simp_all
  · exact holds_and2 _ _ n ha hb

theorem holds_or_cons (q : Q) (qs : List Q) (n : Node) :
    qholds (.or (q :: qs)) n = (qholds q n || qholds (.or qs) n) := by
  simp only [qholds, qraises, qvalues, raisesAny, valuesAny]
  cases qraises q n <;> cases qvalues q n <;> cases raisesAny qs n <;> cases valuesAny qs n <;> rfl

theorem holds_or_of_any (n : Node) :
    ∀ qs : List Q, qs.any (fun q => qholds q n) = true → qholds (.or qs) n = true
  | [], h => by simp at h
  | q :: qs, h => by
    rw [holds_or_cons]
    simp only [List.any_cons, Bool.or_eq_true] at h
    rcases h with h | h
    · simp [h]
    · simp [holds_or_of_any n qs h]

/-- **PROVEN**: the OR branch pushes a union every disjunct of which accepts what that disjunct
accepts. -/
theorem pushOr_holds (opq : Nat → Node → Bool) :
    ∀ (as : List A) (lab : Option Nat) (qs : List IQ),
    (∀ a ∈ as, goodA a = true) → pushOr idx [L] as = some (lab, qs) →
    ∀ n : Node, as.any (evalA opq n) = true → (evalIQs qs).any (fun q => qholds q n) = true
  | [], lab, qs, _, h, n, hv => by simp at hv
  | a :: as, lab, qs, hg, h, n, hv => by
    simp only [pushOr] at h
    split at h
    · next L' q _ qs' hs hr =>
      simp at h; obtain ⟨-, rfl, rfl⟩ := h
      simp only [evalIQs, List.any_cons, Bool.or_eq_true] at hv ⊢
      rcases hv with hv | hv
      · exact Or.inl (trySingle_holds idx L opq a (Or.inl (hg a (by simp))) L' q hs n hv)
      · exact Or.inr (pushOr_holds opq as _ qs' (fun b hb => hg b (by simp [hb])) hr n
          (by simpa using hv))
    · simp at h

/-- **PROVEN** (`served_disjunction`): the OR query accepts what the disjunction accepts. -/
theorem servedDisj_holds (opq : Nat → Node → Bool) (bs : List A) (L' : Nat) (q : IQ)
    (hg : ∀ b ∈ bs, goodA b = true) (h : servedDisj idx [L] bs = some (L', q)) (n : Node)
    (hv : evalA opq n (.disj bs) = true) : qholds (evalIQ q) n = true := by
  unfold servedDisj at h
  split at h
  · cases h
  · split at h
    · next L0 q0 qs hpo =>
      split at h
      · next k _ =>
        split at h
        · cases h
          have := pushOr_holds idx L opq bs _ _ hg hpo n (by simpa [evalA_disj] using hv)
          exact holds_or_of_any n _ (by simpa [evalIQs] using this)
        · cases h
      · cases h
    · cases h

theorem conjScan_nondisj (ls : List Nat) (m : Option (Nat × IQ)) (a : A) (h : isDisj a = false) :
    conjScan idx ls m a = trySingle idx ls a := by
  cases a <;> simp_all [conjScan, isDisj]

/-- **PROVEN**: what one conjunct of an AND contributes accepts what the conjunct accepts. -/
theorem conjScan_holds (opq : Nat → Node → Bool) (m : Option (Nat × IQ)) (a : A) (L' : Nat)
    (q : IQ) (hg : goodConj a = true ∨ goodAC a = true) (h : conjScan idx [L] m a = some (L', q))
    (n : Node) (hv : evalA opq n a = true) : qholds (evalIQ q) n = true := by
  cases hd : isDisj a with
  | true =>
    cases a <;> simp [isDisj] at hd
    rename_i bs
    have hs : servedDisj idx [L] bs = some (L', q) := by
      simp only [conjScan] at h
      cases hs : servedDisj idx [L] bs with
      | none => rw [hs] at h; cases h
      | some p =>
        obtain ⟨L1, q1⟩ := p
        rw [hs] at h; cases m <;> simp_all
    have hgb : ∀ b ∈ bs, goodA b = true := by
      rcases hg with hg | hg
      · simpa [goodConj] using hg
      · simp [goodAC] at hg
    exact servedDisj_holds idx L opq bs _ _ hgb hs n hv
  | false =>
    rw [conjScan_nondisj idx [L] m a hd] at h
    refine trySingle_holds idx L opq a ?_ L' q h n hv
    rcases hg with hg | hg
    · exact Or.inl (by cases a <;> simp_all [goodConj, isDisj])
    · exact Or.inr hg

/-- The query merged so far, as a predicate: no query holds for everything. -/
def mH (m : Option (Nat × IQ)) (n : Node) : Bool :=
  match m with
  | none => true
  | some (_, q) => qholds (evalIQ q) n

/-- **PROVEN** (the AND branch): the merged query accepts every node the whole conjunction
accepts, and the leftover conjuncts (all of which the node satisfies) are returned. The
fallback scan keeps the node whatever the index does, so the Filter the planner may drop is never
the only thing keeping a row. -/
theorem pushAnd_holds (opq : Nat → Node → Bool) :
    ∀ (as : List (Nat × A)) (m : Option (Nat × IQ)) (rem : List (Nat × A)),
    (∀ p ∈ as, okA p.2) → ∀ n : Node,
    (mH m n && rem.all (fun p => evalA opq n p.2) && as.all (fun p => evalA opq n p.2)) = true →
    (mH (pushAnd idx [L] as m rem).1 n &&
      (pushAnd idx [L] as m rem).2.all (fun p => evalA opq n p.2)) = true
  | [], m, rem, _, n, h => by simpa [pushAnd] using h
  | (i, a) :: as, m, rem, hg, n, h => by
    have hga : okA a := hg (i, a) (by simp)
    have hgs : ∀ p ∈ as, okA p.2 := fun p hp => hg p (by simp [hp])
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨⟨hm, hr⟩, hav, has⟩ := h
    simp only [pushAnd]
    split
    · next L' q hs =>
      have hq := conjScan_holds idx L opq m a L' q hga hs n hav
      have hm' : mH (mergeInto m L' q) n = true := by
        cases m with
        | none => simpa [mergeInto, mH] using hq
        | some p =>
          obtain ⟨L1, q1⟩ := p
          simp only [mH, mergeInto] at hm ⊢
          exact holds_merge _ _ n hm hq
      apply pushAnd_holds opq as _ _ hgs n
      split
      · simp [hm', hr, hav, has]
      · simp [hm', hr, has]
    · apply pushAnd_holds opq as _ _ hgs n
      simp [hm, hr, hav, has]

/-- `build_op_query` for a literal is exactly the comparison, as `IndexQuery::holds` reads it. -/
theorem qholds_buildOp (op : Op) (k : Nat) (c : V) (n : Node) :
    qholds (evalIQ (buildOp op k (.lit c))) n = op.holds (n.prop k) c := by
  cases h : op.holds (n.prop k) c
  · cases op <;> cases hp : n.prop k <;> cases c <;>
      simp_all [buildOp, evalIQ, evalC, evalT, qholds, qraises, qvalues, loHolds, hiHolds, Op.holds]
  · exact holds_buildOp op k c n h

theorem hasAll_erase (ls : List Nat) (L : Nat) (n : Node) (hL : L ∈ ls) :
    hasAll ls n = (decide (L ∈ n.labels) && hasAll (ls.erase L) n) := by
  unfold hasAll
  rw [Bool.eq_iff_iff]
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro h; exact ⟨h L hL, fun x hx => h x (List.mem_of_mem_erase hx)⟩
  · rintro ⟨h1, h2⟩ x hx
    by_cases hxL : x = L
    · subst hxL; exact h1
    · exact h2 x (List.mem_erase_of_ne hxL |>.mpr hx)

/-- **PROVEN** (the index scan's rows, served or not): when the index serves the query it returns
the label's nodes `holds` accepts (`hserve`), and when it does not (`can_utilize_index` refuses)
the fallback scan keeps exactly those, so either way `NodeByIndexScanOp` yields the nodes of its
labels that satisfy the query. -/
theorem idxScan_rows (opq : Nat → Node → Bool) (ls : List Nat) (L : Nat) (q : IQ) (n : Node)
    (hL : L ∈ ls)
    (hserve : canUtilize (evalIQ q) = true →
      idxSel idx L (evalIQ q) n = (decide (L ∈ n.labels) && qholds (evalIQ q) n)) :
    (Plan.idxScan ls L q).sel idx opq n = (hasAll ls n && qholds (evalIQ q) n) := by
  simp only [Plan.sel]
  rw [hasAll_erase ls L n hL]
  cases hcu : canUtilize (evalIQ q)
  · simp only [Bool.false_eq_true, ite_false]
    cases decide (L ∈ n.labels) <;> cases hasAll (ls.erase L) n <;> simp
  · have hh : hitSel idx L (evalIQ q) n = idxSel idx L (evalIQ q) n :=
      hitSel_eq idx L _ n (fun h => by rw [hserve hcu] at h; simp at h; exact h.2)
    simp only [ite_true, hh, hserve hcu]
    cases decide (L ∈ n.labels) <;> cases hasAll (ls.erase L) n <;> simp

/-- **PROVEN**: for a comparison with a faithful literal on a property the index covers, the index
scan yields exactly the nodes of its labels satisfying the comparison. -/
theorem idxScan_buildOp_rows (opq : Nat → Node → Bool) (ls : List Nat) (L k : Nat) (op : Op)
    (c : V) (n : Node) (hL : L ∈ ls) (hc : goodV c = true) (hv : faithV (n.prop k) = true)
    (hk : k ∈ idx L) :
    (Plan.idxScan ls L (buildOp op k (.lit c))).sel idx opq n =
      (hasAll ls n && op.holds (n.prop k) c) := by
  rw [idxScan_rows idx opq ls L _ n hL, qholds_buildOp]
  intro _
  by_cases hl : L ∈ n.labels
  · have := sel_buildOp idx L k n op c hc hv hk hl
    unfold qsem at this
    rw [this, qholds_buildOp]; simp [hl]
  · simp [idxSel, hl]

/-- An integer past 2^53 is one no index lookup answers exactly, so the scan declines and checks the
predicate itself (before #3751 it returned every node of the label and relied on the Filter): it
keeps the node holding that value and drops the one holding another. -/
example :
    (Plan.idxScan [0] 0 (.eq 1 (.lit (.i (2 ^ 60))))).sel (fun _ => [1]) (fun _ _ => true)
        ⟨[0], fun _ => .i (2 ^ 60)⟩ = true ∧
    (Plan.idxScan [0] 0 (.eq 1 (.lit (.i (2 ^ 60))))).sel (fun _ => [1]) (fun _ _ => true)
        ⟨[0], fun _ => .i 7⟩ = false := by
  decide

end
end OptimizerScan.Index
