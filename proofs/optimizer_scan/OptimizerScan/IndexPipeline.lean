import OptimizerScan.IndexHolds
/-!
# End-to-end soundness of `utilize_index` on a single-label scan
-/
namespace OptimizerScan.Index

section
variable (idx : Nat → List Nat) (L : Nat)

theorem rangeOK_merge (a b : IQ) (ha : rangeOK idx L a = true) (hb : rangeOK idx L b = true) :
    rangeOK idx L (mergeRange a b) = true := by
  cases a <;> cases b <;> simp only [mergeRange] <;> (try rfl)
  rename_i k lo hi il ih k' lo' hi' il' ih'
  split
  · next hkk =>
    subst hkk
    split
    · rfl
    · next hc =>
      simp only [rangeOK, Bool.and_eq_true, decide_eq_true_eq] at ha hb
      rcases lo with _ | l <;> rcases lo' with _ | l' <;> rcases hi with _ | h <;>
        rcases hi' with _ | h' <;> simp_all [rangeOK]
  · rfl

theorem cu_and2 (a b : IQ) :
    canUtilize (evalIQ (.and [a, b])) = (canUtilize (evalIQ a) && canUtilize (evalIQ b)) := by
  simp [evalIQ, evalIQs, canUtilize, canAll]

theorem cu_merge (a b : IQ) (ha : canUtilize (evalIQ a) = true) (hb : canUtilize (evalIQ b) = true) :
    canUtilize (evalIQ (mergeRange a b)) = true := by
  cases a <;> cases b <;> simp only [mergeRange] <;> (try (rw [cu_and2, ha, hb]; rfl))
  rename_i k lo hi il ih k' lo' hi' il' ih'
  split
  · split
    · rw [cu_and2, ha, hb]; rfl
    · simp only [evalIQ, canUtilize, Bool.and_eq_true] at ha hb ⊢
      rcases lo with _ | l <;> rcases lo' with _ | l' <;> rcases hi with _ | h <;>
        rcases hi' with _ | h' <;> simp_all
  · rw [cu_and2, ha, hb]; rfl

theorem isArrayContains_good (a : A) (h : goodA a = true) : isArrayContains a = false := by
  match a, h with
  | .cmp _ (.prop _) (.lit _), _ => rfl
  | .cmp _ (.lit _) (.prop _), _ => rfl
  | .inn (.prop _) (.list _), _ => rfl
  | .opq _, _ => rfl

/-- No `IN`, in the conjunct or (for an `OR` conjunct) in any of its disjuncts. -/
def innFree : A → Bool
  | .disj bs => bs.all (fun b => !isInn b)
  | a => !isInn a

def mSem (m : Option (Nat × IQ)) (n : Node) : Bool :=
  match m with
  | none => true
  | some (_, q) => qsem idx L q n

theorem buildSome_any (F : List Nat) (n : Node) :
    ∀ qs : List Q, (buildSome F qs).any (· n) = qs.any (fun q => bsel F q n)
  | [] => by simp [buildSome]
  | q :: qs => by
    simp only [buildSome, List.any_cons]
    cases h : build F q <;> simp [bsel, h, buildSome_any F n qs]

/-- **PROVEN** (the OR branch): every disjunct converted, the union selects exactly the
disjunction. -/
theorem pushOr_spec (opq : Nat → Node → Bool) :
    ∀ (as : List A) (lab : Option Nat) (qs : List IQ),
    (∀ a ∈ as, goodA a = true) → pushOr idx [L] as = some (lab, qs) →
    (lab = none ↔ as = []) ∧ (∀ L0, lab = some L0 → L0 = L) ∧ (qs = [] ↔ as = []) ∧
    (∀ n : Node, Faithful n → L ∈ n.labels →
      (evalIQs qs).any (fun q => bsel (idx L) q n) = as.any (evalA opq n)) ∧
    ((∀ a ∈ as, isInn a = false) → canAll (evalIQs qs) = true)
  | [], lab, qs, _, h => by
    simp [pushOr] at h; obtain ⟨rfl, rfl⟩ := h; simp [evalIQs, canAll]
  | a :: as, lab, qs, hg, h => by
    simp only [pushOr] at h
    split at h
    · next L' q _ qs' hs hr =>
      simp at h; obtain ⟨-, rfl, rfl⟩ := h
      obtain ⟨hL', hex, -, hcu, -⟩ := trySingle_spec idx L opq a L' q (hg a (by simp)) hs
      subst L'
      obtain ⟨-, -, -, ih4, ih5⟩ :=
        pushOr_spec opq as _ qs' (fun b hb => hg b (by simp [hb])) hr
      refine ⟨by simp, fun L0 h => by simp at h; rw [← h], by simp, fun n hn hL => ?_,
        fun hni => ?_⟩
      · simp only [evalIQs, List.any_cons, List.any_cons]
        rw [ih4 n hn hL]
        have := hex n hn hL
        simp only [qsem, idxSel, hL, decide_true, Bool.true_and] at this
        rw [this]
      · simp only [evalIQs, canAll]
        rw [hcu (hni a (by simp)), ih5 (fun b hb => hni b (by simp [hb]))]; rfl
    · simp at h

theorem qsem_or (qs : List IQ) (n : Node) (hL : L ∈ n.labels) :
    qsem idx L (.or qs) n = (evalIQs qs).any (fun q => bsel (idx L) q n) := by
  have : qsem idx L (.or qs) n =
      (decide (L ∈ n.labels) && (buildSome (idx L) (evalIQs qs)).any (· n)) := rfl
  rw [this, buildSome_any]; simp [hL]

/-- **PROVEN** (`served_disjunction`, #4101): an `OR` conjunct of covered atoms is served on `L`
by the union of its disjuncts' queries, which selects exactly the disjunction, is not a range
(so merging it is an intersection), and is usable by the runtime when no disjunct is an `IN`. -/
theorem servedDisj_spec (opq : Nat → Node → Bool) (bs : List A) (L' : Nat) (q : IQ)
    (hg : ∀ b ∈ bs, goodA b = true) (h : servedDisj idx [L] bs = some (L', q)) :
    L' = L ∧ (∀ n : Node, Faithful n → L ∈ n.labels → qsem idx L q n = evalA opq n (.disj bs)) ∧
      rangeOK idx L q = true ∧
      ((∀ b ∈ bs, isInn b = false) → canUtilize (evalIQ q) = true) := by
  unfold servedDisj at h
  split at h
  · cases h
  · split at h
    · next L0 q0 qs hpo =>
      split at h
      · next k _ =>
        split at h
        · cases h
          obtain ⟨-, hlab, -, hany, hcan⟩ := pushOr_spec idx L opq bs _ _ hg hpo
          refine ⟨hlab L' rfl, fun n hn hL => ?_, rfl, fun hni => ?_⟩
          · rw [qsem_or idx L _ n hL, hany n hn hL, evalA_disj]
          · simp only [evalIQ, canUtilize]
            rw [hcan hni]; rfl
        · cases h
      · cases h
    · cases h

/-- **PROVEN** (one conjunct of the AND branch): what a conjunct contributes is on `L`, selects
exactly the conjunct, is well-formed, is usable unless it holds an `IN`, and is never an
array-contains. -/
theorem conjScan_spec (opq : Nat → Node → Bool) (m : Option (Nat × IQ)) (a : A) (L' : Nat) (q : IQ)
    (hg : goodConj a = true) (h : conjScan idx [L] m a = some (L', q)) :
    L' = L ∧ (∀ n : Node, Faithful n → L ∈ n.labels → qsem idx L q n = evalA opq n a) ∧
      rangeOK idx L q = true ∧ (innFree a = true → canUtilize (evalIQ q) = true) ∧
      isArrayContains a = false := by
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
    simp only [goodConj, List.all_eq_true] at hg
    obtain ⟨h1, h2, h3, h4⟩ := servedDisj_spec idx L opq bs _ _ hg hs
    refine ⟨h1, h2, h3, fun hi => h4 (fun b hb => ?_), rfl⟩
    simp only [innFree, List.all_eq_true, Bool.not_eq_true'] at hi
    exact hi b hb
  | false =>
    rw [conjScan_nondisj idx [L] m a hd] at h
    have hg' : goodA a = true ∧ strictStr a = false := by
      cases a <;> simp_all [goodConj, isDisj]
    obtain ⟨h1, h2, h3, h4, -⟩ := trySingle_spec idx L opq a L' q hg'.1 h
    refine ⟨h1, h2, h3 hg'.2, fun hi => h4 ?_, isArrayContains_good a hg'.1⟩
    cases a <;> simp_all [innFree, isDisj]

/-- **PROVEN** (the AND branch of `try_filter_pushdown`): on a single-label scan, the merged
query and the leftover conjuncts together select exactly the conjunction; every merged query
stays on `L` and well-formed, and is usable by the runtime when no conjunct holds an `IN`.
Conjuncts are tagged with their position (`.enumerate()`); `OR` conjuncts are served by
`served_disjunction` since #4101. -/
theorem pushAnd_spec (opq : Nat → Node → Bool) :
    ∀ (as : List (Nat × A)) (m : Option (Nat × IQ)) (rem : List (Nat × A)),
    (∀ p ∈ as, goodConj p.2 = true) →
    (∀ L0 q0, m = some (L0, q0) → L0 = L ∧ rangeOK idx L q0 = true) →
    (∀ L0 q0, (pushAnd idx [L] as m rem).1 = some (L0, q0) → L0 = L ∧ rangeOK idx L q0 = true) ∧
    (∀ n : Node, Faithful n → L ∈ n.labels →
      (mSem idx L (pushAnd idx [L] as m rem).1 n &&
          (pushAnd idx [L] as m rem).2.all (fun p => evalA opq n p.2))
        = (mSem idx L m n && rem.all (fun p => evalA opq n p.2) &&
            as.all (fun p => evalA opq n p.2))) ∧
    ((∀ p ∈ as, innFree p.2 = true) → (∀ L0 q0, m = some (L0, q0) → canUtilize (evalIQ q0) = true) →
      ∀ L0 q0, (pushAnd idx [L] as m rem).1 = some (L0, q0) → canUtilize (evalIQ q0) = true)
  | [], m, rem, _, hm => by
    refine ⟨hm, fun n _ _ => by simp [pushAnd], fun _ h => h⟩
  | (i, a) :: as, m, rem, hg, hm => by
    have hga : goodConj a = true := hg (i, a) (by simp)
    have hgs : ∀ p ∈ as, goodConj p.2 = true := fun p hp => hg p (by simp [hp])
    simp only [pushAnd]
    split
    · next L' q hs =>
      obtain ⟨hL', hex, hro, hcu, hac⟩ := conjScan_spec idx L opq m a L' q hga hs
      subst L'
      simp only [hac, Bool.false_eq_true, ite_false]
      have hm' : ∀ L0 q0, mergeInto m L q = some (L0, q0) →
            L0 = L ∧ rangeOK idx L q0 = true := by
        intro L0 q0 h
        cases m with
        | none => simp [mergeInto] at h; obtain ⟨rfl, rfl⟩ := h; exact ⟨rfl, hro⟩
        | some p =>
          obtain ⟨L1, q1⟩ := p
          simp [mergeInto] at h; obtain ⟨rfl, rfl⟩ := h
          have := hm L1 q1 rfl
          exact ⟨this.1, rangeOK_merge idx L _ _ this.2 hro⟩
      obtain ⟨ih1, ih2, ih3⟩ := pushAnd_spec opq as _ rem hgs hm'
      refine ⟨ih1, fun n hn hL => ?_, fun hni hcm => ih3 (fun p hp => hni p (by simp [hp])) ?_⟩
      · rw [ih2 n hn hL]
        cases m with
        | none =>
          simp only [mSem, mergeInto, hex n hn hL, List.all_cons]
          cases evalA opq n a <;> simp
        | some p =>
          obtain ⟨L1, q1⟩ := p
          have := hm L1 q1 rfl
          simp only [mSem, mergeInto]
          rw [sel_merge idx L n _ _ this.2 hro hn hL, hex n hn hL]
          simp only [List.all_cons]
          cases qsem idx L q1 n <;> cases rem.all (fun p => evalA opq n p.2) <;>
            cases evalA opq n a <;> simp
      · intro L0 q0 h
        have hcq := hcu (hni (i, a) (by simp))
        cases m with
        | none => simp [mergeInto] at h; obtain ⟨rfl, rfl⟩ := h; exact hcq
        | some p =>
          obtain ⟨L1, q1⟩ := p
          simp [mergeInto] at h; obtain ⟨rfl, rfl⟩ := h
          exact cu_merge _ _ (hcm L1 q1 rfl) hcq
    · obtain ⟨ih1, ih2, ih3⟩ := pushAnd_spec opq as m (rem ++ [(i, a)]) hgs hm
      refine ⟨ih1, fun n hn hL => ?_, fun hni hcm => ih3 (fun p hp => hni p (by simp [hp])) hcm⟩
      rw [ih2 n hn hL]
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true]
      cases mSem idx L m n <;> cases rem.all (fun p => evalA opq n p.2) <;>
        cases evalA opq n a <;> simp

theorem all_insPos (g : Nat × A → Bool) (p : Nat × A) :
    ∀ ps : List (Nat × A), (insPos p ps).all g = (g p && ps.all g)
  | [] => by simp [insPos]
  | q :: qs => by
    simp only [insPos]
    split
    · rfl
    · simp only [List.all_cons, all_insPos g p qs]
      cases g p <;> cases g q <;> simp

/-- `remaining.sort_by_key(..)` only reorders the leftovers. -/
theorem all_sortPos (g : Nat × A → Bool) :
    ∀ ps : List (Nat × A), (sortPos ps).all g = ps.all g
  | [] => rfl
  | p :: ps => by simp only [sortPos, all_insPos, all_sortPos g ps, List.all_cons]

/-- `sort_by_key(.. Or ..)` only reorders the conjuncts. -/
theorem all_orsLast (g : Nat × A → Bool) (ps : List (Nat × A)) :
    (orsLast ps).all g = ps.all g := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    simp only [orsLast, List.all_append] at ih ⊢
    simp only [List.filter_cons]
    cases hd : isDisj p.2 <;> simp only [Bool.not_true, Bool.not_false, ite_true, ite_false,
      Bool.false_eq_true, List.all_cons] <;> rw [← ih] <;>
      cases g p <;> simp

theorem all_tagged (g : A → Bool) :
    ∀ (i : Nat) (as : List A), (tagged i as).all (fun p => g p.2) = as.all g
  | _, [] => rfl
  | i, a :: as => by simp only [tagged, List.all_cons, all_tagged g (i + 1) as]

theorem all_conjs (g : A → Bool) (as : List A) :
    (orsLast (tagged 0 as)).all (fun p => g p.2) = as.all g := by
  rw [all_orsLast, all_tagged]

theorem mem_conjs (g : A → Bool) (as : List A) (h : as.all g = true) :
    ∀ p ∈ orsLast (tagged 0 as), g p.2 = true := by
  rw [← all_conjs g as] at h
  exact List.all_eq_true.mp h

theorem all_rem (g : A → Bool) (r : List (Nat × A)) :
    ((sortPos r).map Prod.snd).all g = r.all (fun p => g p.2) := by
  rw [List.all_map]; exact all_sortPos _ r

theorem needsPost_inn (a : A) (h : goodA a = true) (hi : isInn a = true) : nonIdxA a = true := by
  match a, h with
  | .inn (.prop _) (.list _), _ => rfl
  | .cmp _ (.prop _) (.lit _), _ => simp [isInn] at hi
  | .cmp _ (.lit _) (.prop _), _ => simp [isInn] at hi
  | .opq _, _ => simp [isInn] at hi

theorem cu_inList (k : Nat) (ts : List T) (hne : ts ≠ []) (hts : ts.all scalarLit = true) :
    canUtilize (evalIQ (.inList k (.list ts))) = true := by
  have hgood : ∀ t ∈ ts, isPrim (evalC t) = true ∧ isIndexable (evalC t) = true := by
    intro t ht
    have := List.all_eq_true.mp hts t ht
    rcases t with _ | ⟨_ | _ | _ | _ | _ | _⟩ | _ | _ | _ | _ <;>
      simp_all [scalarLit, evalC, evalT, isPrim, isIndexable]
  have hitems : inListItems (ts.map evalC) = ts.map evalC :=
    inListItems_prims _ (List.all_eq_true.mpr (fun c hc => by
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hc; exact (hgood t ht).1))
  simp only [evalIQ, listVals, hitems, canUtilize]
  have hall : (ts.map evalC).all isIndexable = true :=
    List.all_eq_true.mpr (fun c hc => by
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hc; exact (hgood t ht).2)
  rw [hall]
  cases ts with
  | nil => exact absurd rfl hne
  | cons _ _ => rfl

theorem innFree_of_good (a : A) (hg : goodConj a = true) (hn : nonIdxA a = false) :
    innFree a = true := by
  cases a with
  | disj bs =>
    simp only [innFree, List.all_eq_true, Bool.not_eq_true']
    intro b hb
    simp only [goodConj, List.all_eq_true] at hg
    rw [nonIdxA_disj, List.any_eq_false] at hn
    cases hi : isInn b
    · rfl
    · exact absurd (needsPost_inn b (hg b hb) hi) (by simpa using hn b hb)
  | _ =>
    simp only [goodConj, Bool.and_eq_true] at hg
    simp only [innFree, Bool.not_eq_true']
    cases hi : isInn _
    · rfl
    · exact absurd (needsPost_inn _ hg.1 hi) (by simpa using hn)

/-- The filter shapes the headline theorem covers: AND of covered atoms with no strict string
comparison and (#4101) of `OR`s of covered atoms, OR of covered atoms, or a single covered atom. -/
def goodF : F → Bool
  | .atom a => goodA a
  | .and as => as.all goodConj
  | .or as => as.all goodA

theorem hasAll_single (n : Node) : hasAll [L] n = decide (L ∈ n.labels) := by
  simp [hasAll]

theorem utilize_some (ls : List Nat) (f : F) (L' : Nat) (q : IQ) (rem : List A)
    (h : tryPushdown idx ls f = some (L', q, rem)) :
    utilize idx ls f =
      (if rem.isEmpty then (if needsPost f then .filter f (.idxScan ls L' q) else .idxScan ls L' q)
       else if needsPost f then .filter f (.idxScan ls L' q) else .filter (.and rem) (.idxScan ls L' q)) := by
  simp [utilize, h]

theorem tp_atom (ls : List Nat) (a : A) (L' : Nat) (q : IQ) (rem : List A)
    (h : tryPushdown idx ls (.atom a) = some (L', q, rem)) :
    trySingle idx ls a = some (L', q) ∧ rem = (if isArrayContains a then [a] else []) := by
  simp only [tryPushdown] at h
  cases hs : trySingle idx ls a with
  | none => simp [hs] at h
  | some p => obtain ⟨L2, q2⟩ := p; simp [hs] at h; obtain ⟨rfl, rfl, rfl⟩ := h; simp

theorem tp_and (ls : List Nat) (as : List A) (L' : Nat) (q : IQ) (rem : List A)
    (h : tryPushdown idx ls (.and as) = some (L', q, rem)) :
    (pushAnd idx ls (orsLast (tagged 0 as)) none []).1 = some (L', q) ∧
      rem = (sortPos (pushAnd idx ls (orsLast (tagged 0 as)) none []).2).map Prod.snd := by
  simp only [tryPushdown] at h
  cases hs : pushAnd idx ls (orsLast (tagged 0 as)) none [] with
  | mk m r =>
    cases m with
    | none => simp [hs] at h
    | some p => obtain ⟨L2, q2⟩ := p; simp [hs] at h; obtain ⟨rfl, rfl, rfl⟩ := h; simp

theorem tp_or (ls : List Nat) (as : List A) (L' : Nat) (q : IQ) (rem : List A)
    (h : tryPushdown idx ls (.or as) = some (L', q, rem)) :
    ∃ qs, pushOr idx ls as = some (some L', qs) ∧ q = .or qs ∧ rem = [] := by
  simp only [tryPushdown] at h
  cases hs : pushOr idx ls as with
  | none => simp [hs] at h
  | some p =>
    obtain ⟨lab, qs⟩ := p
    cases lab with
    | none => simp [hs] at h
    | some L2 => simp [hs] at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨qs, rfl, rfl, rfl⟩

/-- **PROVEN** (the fallback scan never loses a row): whatever `try_filter_pushdown` pushes, the
pushed query is accepted (`qholds`, i.e. `IndexQuery::holds`) by every node the filter accepts. So
when `can_utilize_index` refuses the evaluated query, the scan that keeps the entities
`node_holds` accepts keeps every row the Filter would, whether or not the planner kept that Filter. -/
theorem tryPushdown_holds (opq : Nat → Node → Bool) (f : F)
    (hf : goodF f = true ∨ goodFAC f = true) (L' : Nat) (q : IQ) (rem : List A)
    (hp : tryPushdown idx [L] f = some (L', q, rem)) (n : Node) (hv : evalF opq n f = true) :
    qholds (evalIQ q) n = true := by
  cases f with
  | atom a =>
    obtain ⟨hs, -⟩ := tp_atom idx [L] a L' q rem hp
    refine trySingle_holds idx L opq a ?_ L' q hs n hv
    rcases hf with hf | hf <;> simp [goodF, goodFAC] at hf
    · exact Or.inl hf
    · exact Or.inr hf
  | and as =>
    obtain ⟨h1, -⟩ := tp_and idx [L] as L' q rem hp
    have hok : ∀ p ∈ orsLast (tagged 0 as), okA p.2 := by
      intro p hp'
      rcases hf with hf | hf
      · exact Or.inl (mem_conjs goodConj as (by simpa [goodF] using hf) p hp')
      · have := mem_conjs (fun a => goodConj a || goodAC a) as (by simpa [goodFAC] using hf) p hp'
        simpa [okA] using this
    have hall : (orsLast (tagged 0 as)).all (fun p => evalA opq n p.2) = true := by
      rw [all_conjs]; simpa [evalF] using hv
    have := pushAnd_holds idx L opq _ none [] hok n (by simp [mH, hall])
    rw [h1] at this
    exact (by simpa [mH] using this : _ ∧ _).1
  | or as =>
    obtain ⟨qs, hpo, rfl, -⟩ := tp_or idx [L] as L' q rem hp
    have hg : ∀ a ∈ as, goodA a = true := by
      rcases hf with hf | hf
      · exact fun a ha => List.all_eq_true.mp (by simpa [goodF] using hf) a ha
      · simp [goodFAC] at hf
    exact holds_or_of_any n _ (pushOr_holds idx L opq as _ qs hg hpo n (by simpa [evalF] using hv))

/-- **PROVEN** (headline, `utilize_index` soundness): on a single-label scan whose property
values are Null/Int/String, for filters built from `n.k op literal`, `literal op n.k`,
`n.k IN [literals]` (non-lossy Int or String literals) and unindexable conjuncts, combined by
AND (no strict string bound) or OR, the rewritten plan selects exactly the nodes the original
`Filter → NodeByLabelScan` does. Every counterexample in `IndexCex` breaks one hypothesis:
two labels (C6 fixed by #4101, `tryPushdown_or_one_label`), a Bool value (C1; C2, temporal, fixed by #3076), a Date literal or computed
constant (C4), a computed attribute side (C7, C7', C8: fixed by #3068, now agree), array-contains
(C10, the hypothesis only: array-contains in an AND keeps its filter since #3736); C11 (strict
string bound in an AND) was fixed by #3072. -/
theorem utilize_sound (opq : Nat → Node → Bool) (f : F) (hf : goodF f = true)
    (n : Node) (hn : Faithful n) :
    (utilize idx [L] f).sel idx opq n = (reference [L] f).sel idx opq n := by
  by_cases hL : L ∈ n.labels
  case neg =>
    have hr : (reference [L] f).sel idx opq n = false := by
      simp [reference, Plan.sel, hasAll_single, hL]
    rw [hr]
    unfold utilize
    have hsc : ∀ L' q, L' = L → (Plan.idxScan [L] L' q).sel idx opq n = false := by
      intro L' q h; subst h
      simp [Plan.sel, hitSel, idxSel, hasAll_single, hL]
    split
    · simp [Plan.sel, hasAll_single, hL]
    · next L' q rem hp =>
      have hL' : L' = L := by
        unfold tryPushdown at hp
        cases f with
        | atom a =>
          simp only at hp; split at hp
          · next L2 q2 hs => simp at hp; obtain ⟨rfl, -⟩ := hp; exact (trySingle_spec idx L opq a _ _ hf hs).1
          · simp at hp
        | and as =>
          simp only at hp; split at hp
          · next L2 q2 rem2 he =>
            simp at hp; obtain ⟨rfl, -⟩ := hp
            have := (pushAnd_spec idx L opq _ none [] (mem_conjs goodConj as hf)
              (by simp)).1 L2 q2 (by rw [he])
            exact this.1
          · simp at hp
        | or as =>
          simp only at hp; split at hp
          · next L2 qs he =>
            simp at hp; obtain ⟨rfl, -⟩ := hp
            exact (pushOr_spec idx L opq as _ qs (fun a ha => List.all_eq_true.mp hf a ha) he).2.1 L2 rfl
          · simp at hp
      subst L'
      simp only
      split <;> (try split) <;> simp [Plan.sel, hitSel, idxSel, hasAll_single, hL]
  case pos =>
    have hsel : ∀ q, (Plan.idxScan [L] L q).sel idx opq n =
        (if canUtilize (evalIQ q) then hitSel idx L (evalIQ q) n else qholds (evalIQ q) n) := by
      intro q
      simp [Plan.sel, hL, hasAll]
    have href : (reference [L] f).sel idx opq n = evalF opq n f := by
      simp [reference, Plan.sel, hasAll_single, hL]
    rw [href]
    cases hp : tryPushdown idx [L] f with
    | none => simp [utilize, hp, Plan.sel, hasAll_single, hL]
    | some t =>
      obtain ⟨L', q, rem⟩ := t
      rw [utilize_some idx [L] f L' q rem hp]
      have hH := tryPushdown_holds idx L opq f (Or.inl hf) L' q rem hp n
      -- facts common to all three shapes
      have key : L' = L ∧ (∀ m : Node, Faithful m → L ∈ m.labels →
            (qsem idx L q m && rem.all (evalA opq m)) = evalF opq m f) ∧
          (needsPost f = false → canUtilize (evalIQ q) = true) := by
        cases f with
        | atom a =>
          obtain ⟨hs, hrem⟩ := tp_atom idx [L] a L' q rem hp
          obtain ⟨rfl, hex, -, hcu, hin⟩ := trySingle_spec idx L opq a L' q hf hs
          refine ⟨rfl, fun m hm hLm => ?_, fun hk => ?_⟩
          · simp [hrem, isArrayContains_good a hf, hex m hm hLm, evalF]
          · cases hia : isInn a
            · exact hcu hia
            · match a, hf, hia with
              | .inn (.prop k) (.list ts), hg, _ =>
                rw [hin ts k rfl]
                replace hk := needsPost_false hk
                simp only [needsPostBase] at hk
                split at hk
                · next hc =>
                  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at hc
                  exact cu_inList k ts hc.1 hc.2
                · simp at hk
        | and as =>
          obtain ⟨h1, h2⟩ := tp_and idx [L] as L' q rem hp
          obtain ⟨hlab, heq, hcu⟩ :=
            pushAnd_spec idx L opq _ none [] (mem_conjs goodConj as hf) (by simp)
          obtain ⟨rfl, -⟩ := hlab L' q h1
          refine ⟨rfl, fun m hm hLm => ?_, fun hk => ?_⟩
          · have := heq m hm hLm
            rw [h1] at this
            rw [h2, all_rem]
            simpa [mSem, evalF, all_conjs] using this
          · refine hcu (mem_conjs innFree as ?_) (by simp) L' q h1
            replace hk := needsPost_false hk
            simp only [needsPostBase, List.any_eq_false, Bool.not_eq_true] at hk
            exact List.all_eq_true.mpr (fun a ha =>
              innFree_of_good a (List.all_eq_true.mp hf a ha) (hk a ha))
        | or as =>
          obtain ⟨qs, hpo, rfl, rfl⟩ := tp_or idx [L] as L' q rem hp
          obtain ⟨-, hlab, hqe, hany, hcan⟩ :=
            pushOr_spec idx L opq as _ qs (fun a ha => List.all_eq_true.mp hf a ha) hpo
          obtain rfl := hlab L' rfl
          have hne : qs ≠ [] := by
            intro h
            have := hqe.mp h
            subst this
            simp [pushOr] at hpo
          refine ⟨rfl, fun m hm hLm => ?_, fun hk => ?_⟩
          · simp only [qsem, idxSel, evalIQ, bsel, build, hLm, decide_true, Bool.true_and,
              List.all_nil, Bool.and_true, evalF]
            rw [buildSome_any, hany m hm hLm]
          · simp only [evalIQ, canUtilize]
            rw [hcan (fun a ha => ?_)]
            · cases qs with
              | nil => exact absurd rfl hne
              | cons _ _ => rfl
            · cases hi : isInn a
              · rfl
              · have := needsPost_inn a (List.all_eq_true.mp hf a ha) hi
                replace hk := needsPost_false hk
                simp only [needsPostBase, List.any_eq_false, Bool.not_eq_true] at hk
                exact absurd this (by simpa using hk a ha)
      obtain ⟨rfl, hsem, hcu⟩ := key
      have hs := hsem n hn hL
      -- #4198: the confirmation keeps a subset of the hits, and every hit the filter accepts
      have hle : hitSel idx L' (evalIQ q) n = true → qsem idx L' q n = true := fun h => by
        simp only [hitSel, Bool.and_eq_true] at h; exact h.1
      have heq : evalF opq n f = true → hitSel idx L' (evalIQ q) n = qsem idx L' q n :=
        fun he => hitSel_eq idx L' _ n (fun _ => hH he)
      have bridge : ∀ X : Bool, (qsem idx L' q n && X) = evalF opq n f →
          (hitSel idx L' (evalIQ q) n && X) = evalF opq n f := by
        intro X hx
        cases hh : hitSel idx L' (evalIQ q) n <;> cases hq : qsem idx L' q n <;>
          cases he : evalF opq n f <;> cases X <;> simp_all
      have sel_filter : ∀ (g : F) (p : Plan), (Plan.filter g p).sel idx opq n =
          (p.sel idx opq n && evalF opq n g) := fun _ _ => rfl
      cases hk : needsPost f <;> cases hr : rem.isEmpty <;>
        simp only [ite_true, ite_false, Bool.false_eq_true, sel_filter, hsel]
      · rw [ite_eq_left (hcu hk)]; exact bridge _ hs
      · have : rem = [] := List.isEmpty_iff.mp hr
        subst this
        rw [ite_eq_left (hcu hk)]; simpa using bridge true (by simpa using hs)
      · split <;> cases hh : hitSel idx L' (evalIQ q) n <;> cases hq : qsem idx L' q n <;>
          cases hf' : evalF opq n f <;> simp_all
      · split <;> cases hh : hitSel idx L' (evalIQ q) n <;> cases hq : qsem idx L' q n <;>
          cases hf' : evalF opq n f <;> simp_all

/-- **PROVEN** (#4101, the OR branch's label check): every disjunct of a served OR is served on
the one label the OR is answered from. Before #4101 the first disjunct's label was used for all
(C6: `(n:A:B) WHERE n.a = 1 OR n.b = 9` lost the `b` rows). -/
theorem pushOr_one_label (ls : List Nat) :
    ∀ (as : List A) (lab : Option Nat) (qs : List IQ), pushOr idx ls as = some (lab, qs) →
      ∀ a ∈ as, ∃ L q, trySingle idx ls a = some (L, q) ∧ lab = some L
  | [], _, _, _ => by simp
  | a :: as, lab, qs, h => by
    simp only [pushOr] at h
    split at h
    · next L' q lab0 qs' hs hr =>
      split at h
      · next hall =>
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, -⟩ := h
        intro b hb
        rcases List.mem_cons.mp hb with rfl | hb
        · exact ⟨L', q, hs, rfl⟩
        · obtain ⟨L2, q2, h2, rfl⟩ := pushOr_one_label ls as lab0 qs' hr b hb
          simp only [Option.all_some, beq_iff_eq] at hall
          subst hall
          exact ⟨L2, q2, h2, rfl⟩
      · cases h
    · cases h

/-- **PROVEN** (#4101): `try_filter_pushdown` serves an OR only when all its disjuncts are
served on one label; disjuncts on two labels leave the Filter in place. -/
theorem tryPushdown_or_one_label (ls : List Nat) (as : List A) (L : Nat) (q : IQ) (rem : List A)
    (h : tryPushdown idx ls (.or as) = some (L, q, rem)) :
    ∀ a ∈ as, ∃ q', trySingle idx ls a = some (L, q') := by
  obtain ⟨qs, hpo, -, -⟩ := tp_or idx ls as L q rem h
  intro a ha
  obtain ⟨L2, q2, h2, he⟩ := pushOr_one_label idx ls as _ qs hpo a ha
  cases he
  exact ⟨q2, h2⟩

/-- #4101: `n.v = 1 AND (n.a = 1 OR n.a = 2)` on `L(v, a)` is one index lookup, the OR
intersected with the equality, and no Filter is left (it used to stay a Filter over the
`v` lookup). -/
example : tryPushdown (fun _ => [1, 2]) [0]
    (.and [.disj [.cmp .eq (.prop 2) (.lit (.i 1)), .cmp .eq (.prop 2) (.lit (.i 2))],
           .cmp .eq (.prop 1) (.lit (.i 1))]) =
    some (0, .and [.eq 1 (.lit (.i 1)), .or [.eq 2 (.lit (.i 1)), .eq 2 (.lit (.i 2))]], []) := rfl

/-- #4101: an OR over two attributes, `n.v = 1 AND (n.a = 1 OR n.b = 2)`, is not served; it
stays a leftover conjunct. -/
example : tryPushdown (fun _ => [1, 2, 3]) [0]
    (.and [.disj [.cmp .eq (.prop 2) (.lit (.i 1)), .cmp .eq (.prop 3) (.lit (.i 2))],
           .cmp .eq (.prop 1) (.lit (.i 1))]) =
    some (0, .eq 1 (.lit (.i 1)),
      [.disj [.cmp .eq (.prop 2) (.lit (.i 1)), .cmp .eq (.prop 3) (.lit (.i 2))]]) := rfl

/-- #4101: on `(n:A:B)` with `A(v)`, `B(a)`, the OR on `B`'s `a` does not join `A`'s lookup
chosen by `n.v = 1`; it stays a leftover. -/
example : tryPushdown (fun L => if L = 0 then [1] else [2]) [0, 1]
    (.and [.disj [.cmp .eq (.prop 2) (.lit (.i 1)), .cmp .eq (.prop 2) (.lit (.i 2))],
           .cmp .eq (.prop 1) (.lit (.i 1))]) =
    some (0, .eq 1 (.lit (.i 1)),
      [.disj [.cmp .eq (.prop 2) (.lit (.i 1)), .cmp .eq (.prop 2) (.lit (.i 2))]]) := rfl

/-- #4101: an OR with an array-contains disjunct is not served from an AND (#4041). -/
example : tryPushdown (fun _ => [1, 2]) [0]
    (.and [.disj [.inn (.lit (.i 1)) (.term (.prop 2)), .cmp .eq (.prop 2) (.lit (.i 2))],
           .cmp .eq (.prop 1) (.lit (.i 1))]) =
    some (0, .eq 1 (.lit (.i 1)),
      [.disj [.inn (.lit (.i 1)) (.term (.prop 2)), .cmp .eq (.prop 2) (.lit (.i 2))]]) := rfl

/-! ## `n.k IN $param` (#4198) -/

/-- #4198: `needs_post_filter` keeps no Filter above `n.k IN $p`… -/
theorem needsPost_param (k : Nat) (v : V) :
    needsPost (.atom (.inn (.prop k) (.term (.param v)))) = false := rfl

/-- …but still keeps it above `n.k IN x` for a variable `x` bound elsewhere. -/
theorem needsPost_var (k : Nat) (v : V) :
    needsPost (.atom (.inn (.prop k) (.term (.var v)))) = true := rfl

theorem buildEq_prim (F : List Nat) (k : Nat) (c : V) (hk : k ∈ F) (hc : isPrim c = true) :
    buildEq F k c = some (fun n => enc (n.prop k) == enc c) := by
  cases c <;> simp_all [isPrim, valueToNumeric, enc]

theorem anyBuild_prims (F : List Nat) (k : Nat) (hk : k ∈ F) (n : Node) :
    ∀ vs : List V, vs.all isPrim = true →
      (vs.filterMap (buildEq F k)).any (· n) = vs.any (fun c => enc (n.prop k) == enc c)
  | [], _ => rfl
  | c :: vs, hp => by
    simp only [List.all_cons, Bool.and_eq_true] at hp
    simp only [List.filterMap_cons, buildEq_prim F k c hk hp.1, List.any_cons,
      anyBuild_prims F k hk n vs hp.2]

/-- A member the filter accepts has the node value's key. -/
theorem member_key (w c : V) (hw : faithV w = true) (hc : isPrim c = true)
    (h : (eq3 w c == some true) = true) : (enc w == enc c) = true := by
  cases w <;> cases c <;> simp_all [eq3, enc, isPrim, faithV]

/-- A member with the node value's key that the filter rejects shares a key with a `Bool`, and so
does the value: the only false hits are `Bool`/`0`/`1` collisions. -/
theorem member_falseHit (w c : V) (hw : faithV w = true) (hc : isPrim c = true)
    (h : (enc w == enc c) = true) (hn : (eq3 w c == some true) = false) :
    boolKey w = true ∧ boolKey c = true := by
  cases w <;> cases c <;> simp_all [eq3, enc, isPrim, faithV, boolKey]
  all_goals (rename_i x y; cases y <;> simp_all [bI])

theorem hitSel_inList (k : Nat) (vs : List V) (n : Node) (hk : k ∈ idx L)
    (hp : vs.all isPrim = true) (hw : faithV (n.prop k) = true) :
    hitSel idx L (.inList k vs) n = (decide (L ∈ n.labels) && inList (n.prop k) vs) := by
  have hsel : idxSel idx L (.inList k vs) n =
      (decide (L ∈ n.labels) && vs.any (fun c => enc (n.prop k) == enc c)) := by
    simp only [idxSel, bsel, build, anyBuild_prims _ k hk n vs hp]
  have hq : qholds (.inList k vs) n = inList (n.prop k) vs := by
    simp [qholds, qraises, qvalues]
  have h1 : inList (n.prop k) vs = true → vs.any (fun c => enc (n.prop k) == enc c) = true := by
    simp only [inList, List.any_eq_true]
    rintro ⟨c, hc, he⟩
    exact ⟨c, hc, member_key _ c hw (List.all_eq_true.mp hp c hc) he⟩
  have h2 : vs.any (fun c => enc (n.prop k) == enc c) = true → inList (n.prop k) vs = false →
      boolKey (n.prop k) = true ∧ vs.any boolKey = true := by
    simp only [inList, List.any_eq_true, List.any_eq_false]
    rintro ⟨c, hc, he⟩ hn
    have := member_falseHit _ c hw (List.all_eq_true.mp hp c hc) he (by simpa using hn c hc)
    exact ⟨this.1, c, hc, this.2⟩
  have hm : mayFalse (.inList k vs) = vs.any boolKey := rfl
  have hkeys : qkeys (.inList k vs) = [k] := rfl
  unfold hitSel confirmHit
  rw [hsel, hq, hm, hkeys]
  cases hl : decide (L ∈ n.labels)
  · simp
  · cases hi : inList (n.prop k) vs
    · cases ha : vs.any (fun c => enc (n.prop k) == enc c)
      · simp
      · obtain ⟨hb, hv⟩ := h2 ha hi
        simp [hb, hv]
    · rw [h1 hi]; simp

/-- **PROVEN** (#4198, `n.k IN $p` drops its Filter): on a single-label scan with `k` indexed and
Null/Int/String/list values, `n.k IN $p` without its Filter selects exactly what
`Filter → NodeByLabelScan` does, for **any** parameter: Bool members, `0`/`1`, integers past 2^53,
`NULL`s, nested lists, an empty list (a non-list parameter selects nothing on both sides; both raise
"IN operator requires a list" at run time, `evalIQE`). It rests on the confirmation: a `Bool`
member's hit on a `0`/`1` value (or the reverse) is dropped by `confirms_hit` (`param_needs_confirm`). -/
theorem utilize_param_sound (opq : Nat → Node → Bool) (k : Nat) (v : V) (hk : k ∈ idx L)
    (n : Node) (hn : Faithful n) :
    (utilize idx [L] (.atom (.inn (.prop k) (.term (.param v))))).sel idx opq n =
      (reference [L] (.atom (.inn (.prop k) (.term (.param v))))).sel idx opq n := by
  have hfl : findLabel idx [L] k = some L := by simp [findLabel, hk]
  have hu : utilize idx [L] (.atom (.inn (.prop k) (.term (.param v)))) =
      .idxScan [L] L (.inList k (.term (.param v))) := by
    simp [utilize, tryPushdown, trySingle, hasT, hasR, hfl, nestedList, anyPropR, isArrayContains,
      needsPost_param]
  rw [hu]
  simp only [Plan.sel, reference, evalF, evalA, evalT, hasAll, List.all_cons, List.all_nil,
    Bool.and_true, List.erase_cons_head]
  cases v with
  | arr xs =>
    have hp : (xs.map P.toV).all isPrim = true := by
      simp only [List.all_map, List.all_eq_true]
      intro x _; cases x <;> rfl
    have hev : evalIQ (.inList k (.term (.param (.arr xs)))) = .inList k (xs.map P.toV) := by
      simp [evalIQ, listVals, evalC, evalT, inListItems_prims _ hp]
    rw [hev]
    split
    · rw [hitSel_inList idx L k _ n hk hp (hn k)]
    · simp [qholds, qraises, qvalues]
  | _ =>
    simp [evalIQ, listVals, evalC, evalT, inListItems, canUtilize, qholds, qraises, qvalues, inList]

/-- …and the confirmation is what makes it so: on `n.v IN $p` with `$p = [true]`, the index's key
for `true` is `1`'s, so it hits the node holding `v: 1`; `confirms_hit` drops it, as the Filter
would have (`1 IN [true]` is false). -/
theorem param_needs_confirm :
    let n : Node := { labels := [0], prop := fun _ => .i 1 }
    idxSel (fun _ => [0]) 0 (.inList 0 [.b true]) n = true ∧
      hitSel (fun _ => [0]) 0 (.inList 0 [.b true]) n = false ∧
      (reference [0] (.atom (.inn (.prop 0) (.term (.param (.arr [.b true])))))).sel
        (fun _ => [0]) (fun _ _ => true) n = false := by
  decide

end
end OptimizerScan.Index
