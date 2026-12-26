import FalkorValueOrder.Main
/-!
# `list.dedup` and `list.insertListElements` (#4236): `distinct_from` (functions/list.rs)

`distinct_from(existing, values)` returns the elements of `values` that `existing` does
not hold, each once, in order; `list.dedup` is the case `existing = []`. "Holds" is
`sort_cmp == Equal`, as for grouping. Up to `DEDUP_LINEAR_LIMIT` (16) elements in all it
scans; past that it uses a `HashSet<DedupKey>`, whose hash is `Hash for Value`, or
nothing at all for an element of more than `DEDUP_HASH_LIMIT` values.

| here | there (graph/src/runtime/functions/list.rs) |
| --- | --- |
| `budget`, `budgetL` | `within_budget`: what is left of the budget, `none` once it ran out |
| `keyEq`, `keyWords` | `DedupKey`'s `PartialEq` and `Hash` |
| `distinctFrom`, `scanLoop`, `setLoop` | `distinct_from` and its two paths |

The hasher is any function `hf` of the words written (one seeded `RandomState` per call).
Values are the modelled variants of `V` and well formed (`SC.wf`); Path/Rel/temporal arms
are not modelled, as in `hwords` and `sc`.
-/
namespace ValueOrder.Dedup
open FalkorCore ValueOrder FalkorCore.Laws ValueOrder.SC ValueOrder.Main

/-! ## `within_budget` -/

mutual
-- RUST graph/src/runtime/functions/list.rs `within_budget` [PROVEN] Dedup.budget/budgetL: Dedup.budget_eq (true iff the value is made of at most `budget` values, which is also what it takes); Path arm = List arm, not modelled
/-- `within_budget`: `checked_sub(1)`, then the nested values in turn. -/
def budget : V → Nat → Option Nat
  | _, 0 => none
  | .list xs, b + 1 => budgetL xs b
  | .map _ vs, b + 1 => budgetL vs b
  | _, b + 1 => some b

/-- `items.iter().all(|item| within_budget(item, budget))`. -/
def budgetL : List V → Nat → Option Nat
  | [], b => some b
  | x :: xs, b => match budget x b with
    | none => none
    | some b' => budgetL xs b'
end

/-- Taking `m` and then `n` is taking `m + n`. -/
theorem take_add (m n b : Nat) :
    (if m ≤ b then (if n ≤ b - m then some (b - m - n) else none) else none) =
      if m + n ≤ b then some (b - (m + n)) else none := by
  by_cases h : m + n ≤ b
  · rw [ite_eq_left (by omega : m ≤ b), ite_eq_left (by omega : n ≤ b - m), ite_eq_left h,
      Nat.sub_sub]
  · rw [ite_eq_right h]
    by_cases hm : m ≤ b
    · rw [ite_eq_left hm, ite_eq_right (by omega)]
    · rw [ite_eq_right hm]

theorem budgetL_eq (n : Nat)
    (ih : ∀ v b, vsize v ≤ n → budget v b = if vsize v ≤ b then some (b - vsize v) else none) :
    ∀ xs b, vsizeL xs ≤ n →
      budgetL xs b = if vsizeL xs ≤ b then some (b - vsizeL xs) else none
  | [], b, _ => by simp [budgetL, vsizeL]
  | x :: xs, b, h => by
    simp only [vsizeL] at h
    simp only [budgetL, ih x b (by omega)]
    refine Eq.trans ?_ (take_add (vsize x) (vsizeL xs) b)
    by_cases hx : vsize x ≤ b
    · rw [ite_eq_left hx, ite_eq_left hx]
      exact budgetL_eq n ih xs (b - vsize x) (by omega)
    · rw [ite_eq_right hx, ite_eq_right hx]

/-- The value itself takes one, the values nested in it the rest. -/
theorem take_succ (n b : Nat) :
    (if n ≤ b then some (b - n) else none) =
      if 1 + n ≤ b + 1 then some (b + 1 - (1 + n)) else none := by
  by_cases h : n ≤ b
  · rw [ite_eq_left h, ite_eq_left (by omega)]; congr 1; omega
  · rw [ite_eq_right h, ite_eq_right (by omega)]

theorem budget_eq_aux : ∀ n v b, vsize v ≤ n →
    budget v b = if vsize v ≤ b then some (b - vsize v) else none
  | 0, v, _, h => absurd h (by have := vsize_pos v; omega)
  | n + 1, v, 0, _ => by have := vsize_pos v; simp [budget]; omega
  | n + 1, v, b + 1, h => by
    have L := budgetL_eq n (budget_eq_aux n)
    cases v with
    | list xs =>
      simp only [vsize] at h
      simp only [budget, L xs b (by omega)]
      exact take_succ (vsizeL xs) b
    | map ks vs =>
      simp only [vsize] at h
      simp only [budget, L vs b (by omega)]
      exact take_succ (vsizeL vs) b
    | _ => simp [budget, vsize]

/-- **`within_budget`** succeeds exactly when the value, itself included, is made of at
most `b` values, and then takes that many. -/
theorem budget_eq (v : V) (b : Nat) :
    budget v b = if vsize v ≤ b then some (b - vsize v) else none :=
  budget_eq_aux (vsize v) v b (Nat.le_refl _)

/-! ## Equal elements hold equally many values -/

theorem vsizeL_of_lexA : ∀ xs ys : List V,
    (∀ x ∈ xs, ∀ y ∈ ys, scMain x y = .eq → vsize x = vsize y) →
    lexA scMain xs ys = .eq → vsizeL xs = vsizeL ys
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp [lexA] at h
  | _ :: _, [], _, h => by simp [lexA] at h
  | x :: xs, y :: ys, H, h => by
    simp only [lexA, thn_eq_eq] at h
    simp only [vsizeL, H x (by simp) y (by simp) h.1,
      vsizeL_of_lexA xs ys (fun a ha b hb => H a (by simp [ha]) b (by simp [hb])) h.2]

theorem vsize_scalar (a : V) (h : isComp a = false) : vsize a = 1 := by
  cases a <;> simp_all [isComp, vsize]

theorem vsize_consistent : ∀ n (a b : V), vsize a ≤ n → vsize b ≤ n → wf a = true → wf b = true →
    scMain a b = .eq → vsize a = vsize b
  | 0, a, _, ha, _, _, _, _ => absurd ha (by have := vsize_pos a; omega)
  | n + 1, a, b, sa, sb, wa, wb, h => by
    have ih := vsize_consistent n
    by_cases hr : rank a = rank b
    · cases hca : isComp a
      · have hcb : isComp b = false := by rw [← rank_isComp hr]; exact hca
        rw [vsize_scalar a hca, vsize_scalar b hcb]
      · have pa : Pn (n + 1) a := ⟨sa, wa⟩
        have pb : Pn (n + 1) b := ⟨sb, wb⟩
        cases a with
        | list xs =>
          obtain ⟨ys, rfl⟩ := rank_list hr
          unfold scMain at h; simp only [sc, scList_eq] at h
          have hx := Pn_list pa; have hy := Pn_list pb
          simp only [vsize]
          rw [vsizeL_of_lexA xs ys (fun x hxm y hym e =>
            ih x y (hx x hxm).1 (hy y hym).1 (hx x hxm).2 (hy y hym).2 e) h]
        | map ka va =>
          obtain ⟨kb, vb, rfl⟩ := rank_map hr
          unfold scMain at h; simp only [sc, thn_eq_eq] at h
          obtain ⟨_, h2, h3⟩ := h
          have hk := lexA_cmpN_eq ka kb h2
          subst hk
          obtain ⟨la, hx⟩ := Pn_map pa; obtain ⟨lb, hy⟩ := Pn_map pb
          rw [scVals_eq, zipNe_eq_lexA _ _ _ (by omega)] at h3
          simp only [vsize]
          rw [vsizeL_of_lexA va vb (fun x hxm y hym e =>
            ih x y (hx x hxm).1 (hy y hym).1 (hx x hxm).2 (hy y hym).2 e) h3]
        | vecf32 xs => obtain ⟨ys, rfl⟩ := rank_vec hr; rfl
        | point x y => obtain ⟨x', y', rfl⟩ := rank_point hr; rfl
        | _ => simp [isComp] at hca
    · unfold scMain at h
      rw [sc_rank_ne scF32 a b hr] at h
      exact absurd ((cmpN_eq_iff _ _).1 h) hr

/-! ## `DedupKey` -/

/-- `DEDUP_LINEAR_LIMIT`. -/
def LINEAR_LIMIT : Nat := 16
/-- `DEDUP_HASH_LIMIT`. -/
def HASH_LIMIT : Nat := 4096

-- RUST graph/src/runtime/functions/list.rs `<DedupKey as PartialEq>::eq` [PROVEN] Dedup.keyEq (sort_cmp == Equal): Dedup.keyEq_refl, Dedup.keyEq_symm, Dedup.keyEq_trans (the `Eq` contract, every wf value)
/-- `DedupKey::eq`. -/
def keyEq (a b : V) : Bool := decide (scMain a b = .eq)

-- RUST graph/src/runtime/functions/list.rs `<DedupKey as Hash>::hash` [PROVEN] Dedup.keyWords (Value::hash, or nothing over DEDUP_HASH_LIMIT values): Dedup.keyWords_consistent (equal keys write equal words, every wf value); Path/Rel/temporal arms not modelled (as Hash::hash)
/-- `DedupKey::hash`: the words it writes. -/
def keyWords (v : V) : List UInt64 :=
  if (budget v HASH_LIMIT).isSome then hwords v else []

theorem keyEq_refl (a : V) (wa : wf a = true) : keyEq a a = true := by
  simp [keyEq, (scMain_total a a a wa wa wa).1]

theorem keyEq_symm (a b : V) (wa : wf a = true) (wb : wf b = true) :
    keyEq a b = keyEq b a := by
  have h := (scMain_total a b a wa wb wa).2.1
  simp only [keyEq, h]
  cases scMain a b <;> rfl

theorem keyEq_trans (a b d : V) (wa : wf a = true) (wb : wf b = true) (wd : wf d = true)
    (h1 : keyEq a b = true) (h2 : keyEq b d = true) : keyEq a d = true := by
  have h1' := h1; have h2' := h2
  rw [keyEq_symm a b wa wb] at h1'; rw [keyEq_symm b d wb wd] at h2'
  simp only [keyEq, decide_eq_true_eq] at *
  have le := (scMain_total a b d wa wb wd).2.2 (by simp [h1]) (by simp [h2])
  have ge := (scMain_total d b a wd wb wa).2.2 (by simp [h2']) (by simp [h1'])
  rw [(scMain_total a d a wa wd wa).2.1] at ge
  cases h : scMain a d <;> simp_all [Ordering.swap]

/-- **Equal keys write equal words**: both are within `DEDUP_HASH_LIMIT`, and `Value::hash`
agrees with `sort_cmp`, or neither is and both write nothing. -/
theorem keyWords_consistent (a b : V) (wa : wf a = true) (wb : wf b = true)
    (h : keyEq a b = true) : keyWords a = keyWords b := by
  simp only [keyEq, decide_eq_true_eq] at h
  have hs := vsize_consistent (vsize a + vsize b) a b (by omega) (by omega) wa wb h
  simp only [keyWords, budget_eq, hs, main_hash_consistent a b wa wb h]

/-! ## `distinct_from` -/

/-- The `len <= DEDUP_LINEAR_LIMIT` path: scan `existing`, then what is kept. -/
def scanLoop (existing : List V) : List V → List V → List V
  | [], out => out
  | v :: vs, out =>
      scanLoop existing vs (if (existing ++ out).any (fun s => keyEq s v) then out else out ++ [v])

/-- `HashSet::contains`: a stored key with the same hash that the probe equals. -/
def mem (hf : List UInt64 → UInt64) (seen : List V) (v : V) : Bool :=
  seen.any (fun s => hf (keyWords s) == hf (keyWords v) && keyEq v s)

/-- `HashSet::insert`: the set afterwards. A key already held stays as it is. -/
def ins (hf : List UInt64 → UInt64) (seen : List V) (v : V) : List V :=
  if mem hf seen v then seen else seen ++ [v]

/-- The hashed path, once `seen` holds `existing`. -/
def setLoop (hf : List UInt64 → UInt64) : List V → List V → List V → List V
  | [], _, out => out
  | v :: vs, seen, out =>
      setLoop hf vs (ins hf seen v) (if mem hf seen v then out else out ++ [v])

-- RUST graph/src/runtime/functions/list.rs `distinct_from` [PROVEN] Dedup.distinctFrom (scanLoop/setLoop, any hasher): Dedup.distinctFrom_eq_scan (both paths give the scan's result), Dedup.distinctFrom_spec (sublist of values, pairwise distinct, nothing existing holds, nothing lost)
/-- `distinct_from`; `seen.extend(existing)` is one `insert` each. -/
def distinctFrom (hf : List UInt64 → UInt64) (existing values : List V) : List V :=
  if existing.length + values.length ≤ LINEAR_LIMIT then scanLoop existing values []
  else setLoop hf values (existing.foldl (ins hf) []) []

/-- Every element is well formed. -/
def WF (xs : List V) : Prop := ∀ x ∈ xs, wf x = true

/-- For well-formed keys the hash never hides an equal one. -/
theorem mem_eq (hf : List UInt64 → UInt64) (v : V) (wv : wf v = true) :
    ∀ seen : List V, WF seen → mem hf seen v = seen.any (fun s => keyEq s v)
  | [], _ => rfl
  | s :: seen, w => by
    have ws := w s (by simp)
    have ih := mem_eq hf v wv seen (fun x hx => w x (by simp [hx]))
    simp only [mem] at ih
    simp only [mem, List.any_cons, ih, keyEq_symm v s wv ws]
    cases he : keyEq s v
    · simp
    · simp [keyWords_consistent s v ws wv he]

/-- `seen` and `ref` hold the same keys. -/
def Same (seen ref : List V) : Prop :=
  ∀ v, wf v = true → seen.any (fun s => keyEq s v) = ref.any (fun s => keyEq s v)

theorem WF_snoc {xs : List V} {v : V} (w : WF xs) (wv : wf v = true) : WF (xs ++ [v]) := by
  intro x hx
  rcases List.mem_append.1 hx with h | h
  · exact w x h
  · simp at h; subst h; exact wv

/-- Inserting keeps the set equal to the list of everything inserted so far. -/
theorem ins_same (hf : List UInt64 → UInt64) {seen ref : List V} (v : V) (wv : wf v = true)
    (w : WF seen) (wr : WF ref) (h : Same seen ref) :
    WF (ins hf seen v) ∧ Same (ins hf seen v) (ref ++ [v]) := by
  unfold ins
  rw [mem_eq hf v wv seen w]
  by_cases hm : seen.any (fun s => keyEq s v) = true
  · rw [ite_eq_left hm]
    refine ⟨w, fun u wu => ?_⟩
    rw [h u wu, List.any_append]
    cases hvu : keyEq v u
    · simp [hvu]
    · rw [h v wv, List.any_eq_true] at hm
      obtain ⟨s, hs, hsv⟩ := hm
      have : ref.any (fun s => keyEq s u) = true :=
        List.any_eq_true.2 ⟨s, hs, keyEq_trans s v u (wr s hs) wv wu hsv hvu⟩
      simp [this]
  · rw [ite_eq_right hm]
    exact ⟨WF_snoc w wv, fun u wu => by rw [List.any_append, List.any_append, h u wu]⟩

theorem extend_same (hf : List UInt64 → UInt64) :
    ∀ (xs seen ref : List V), WF xs → WF seen → WF ref → Same seen ref →
      WF (xs.foldl (ins hf) seen) ∧ Same (xs.foldl (ins hf) seen) (ref ++ xs)
  | [], seen, ref, _, w, _, h => by simpa using ⟨w, h⟩
  | x :: xs, seen, ref, wx, w, wr, h => by
    have wx0 := wx x (by simp)
    obtain ⟨w', h'⟩ := ins_same hf x wx0 w wr h
    have := extend_same hf xs (ins hf seen x) (ref ++ [x]) (fun y hy => wx y (by simp [hy]))
      w' (WF_snoc wr wx0) h'
    simpa using this

theorem setLoop_eq (hf : List UInt64 → UInt64) (existing : List V) (we : WF existing) :
    ∀ (vs seen out : List V), WF vs → WF seen → WF out → Same seen (existing ++ out) →
      setLoop hf vs seen out = scanLoop existing vs out
  | [], _, _, _, _, _, _ => rfl
  | v :: vs, seen, out, wv, w, wo, h => by
    have wv0 := wv v (by simp)
    have wvs : WF vs := fun y hy => wv y (by simp [hy])
    have wr : WF (existing ++ out) := fun x hx =>
      (List.mem_append.1 hx).elim (we x) (wo x)
    simp only [setLoop, scanLoop, mem_eq hf v wv0 seen w, h v wv0]
    by_cases hm : (existing ++ out).any (fun s => keyEq s v) = true
    · have hi : ins hf seen v = seen := by
        unfold ins; rw [mem_eq hf v wv0 seen w, h v wv0, ite_eq_left hm]
      rw [ite_eq_left hm, hi]
      exact setLoop_eq hf existing we vs seen out wvs w wo h
    · rw [ite_eq_right hm]
      obtain ⟨w', h'⟩ := ins_same hf v wv0 w wr h
      exact setLoop_eq hf existing we vs _ _ wvs w' (WF_snoc wo wv0) (by simpa using h')

/-- **Both paths return what the scan returns**, for every hasher: neither the length of
the lists nor the size of an element changes the result. -/
theorem distinctFrom_eq_scan (hf : List UInt64 → UInt64) (existing values : List V)
    (we : WF existing) (wv : WF values) :
    distinctFrom hf existing values = scanLoop existing values [] := by
  unfold distinctFrom
  split
  · rfl
  · obtain ⟨w, h⟩ := extend_same hf existing [] [] we (by simp [WF]) (by simp [WF])
      (fun _ _ => rfl)
    exact setLoop_eq hf existing we values _ [] wv w (by simp [WF]) (by simpa using h)

theorem scanLoop_sublist (existing : List V) :
    ∀ (vs out : List V), ∃ ks, scanLoop existing vs out = out ++ ks ∧ ks.Sublist vs
  | [], out => ⟨[], by simp [scanLoop], List.Sublist.slnil⟩
  | v :: vs, out => by
    simp only [scanLoop]
    split
    · obtain ⟨ks, h1, h2⟩ := scanLoop_sublist existing vs out; exact ⟨ks, h1, h2.cons v⟩
    · obtain ⟨ks, h1, h2⟩ := scanLoop_sublist existing vs (out ++ [v])
      exact ⟨v :: ks, by simp [h1], h2.cons_cons v⟩

theorem scanLoop_distinct (existing : List V) :
    ∀ (vs out : List V), out.Pairwise (fun a b => keyEq a b = false) →
      (∀ s ∈ existing, ∀ v ∈ out, keyEq s v = false) →
      (scanLoop existing vs out).Pairwise (fun a b => keyEq a b = false) ∧
      ∀ s ∈ existing, ∀ v ∈ scanLoop existing vs out, keyEq s v = false
  | [], _, h1, h2 => by simpa [scanLoop] using ⟨h1, h2⟩
  | v :: vs, out, h1, h2 => by
    simp only [scanLoop]
    split
    · exact scanLoop_distinct existing vs out h1 h2
    · rename_i hn
      have hn' : ∀ s, s ∈ existing ∨ s ∈ out → keyEq s v = false := by
        intro s hs
        cases hk : keyEq s v
        · rfl
        · exact absurd (List.any_eq_true.2 ⟨s, List.mem_append.2 hs, hk⟩) hn
      refine scanLoop_distinct existing vs (out ++ [v]) ?_ ?_
      · rw [List.pairwise_append]
        refine ⟨h1, by simp, ?_⟩
        intro a ha b hb
        simp at hb; subst hb
        exact hn' a (.inr ha)
      · intro s hs u hu
        rcases List.mem_append.1 hu with h | h
        · exact h2 s hs u h
        · simp at h; subst h; exact hn' s (.inl hs)

theorem scanLoop_complete (existing : List V) :
    ∀ (vs out : List V), WF vs →
      ∀ v ∈ vs, ∃ s ∈ existing ++ scanLoop existing vs out, keyEq s v = true
  | [], _, _, _, h => by simp at h
  | x :: vs, out, w, v, hv => by
    simp only [scanLoop]
    rcases List.mem_cons.1 hv with rfl | hv
    · split
      · rename_i hm
        obtain ⟨s, hs, he⟩ := List.any_eq_true.1 hm
        obtain ⟨ks, hk, _⟩ := scanLoop_sublist existing vs out
        refine ⟨s, ?_, he⟩
        rw [hk]
        rcases List.mem_append.1 hs with h | h <;> simp [h]
      · obtain ⟨ks, hk, _⟩ := scanLoop_sublist existing vs (out ++ [v])
        exact ⟨v, by rw [hk]; simp, keyEq_refl v (w v (by simp))⟩
    · exact scanLoop_complete existing vs _ (fun y hy => w y (by simp [hy])) v hv

/-- **`distinct_from` spec**, for every hasher: a subsequence of `values`, no two of it
equal, none of it equal to an element of `existing`, and every element of `values` equal
to one of `existing` or of the result. -/
theorem distinctFrom_spec (hf : List UInt64 → UInt64) (existing values : List V)
    (we : WF existing) (wv : WF values) :
    (distinctFrom hf existing values).Sublist values ∧
    (distinctFrom hf existing values).Pairwise (fun a b => keyEq a b = false) ∧
    (∀ s ∈ existing, ∀ v ∈ distinctFrom hf existing values, keyEq s v = false) ∧
    ∀ v ∈ values, ∃ s ∈ existing ++ distinctFrom hf existing values, keyEq s v = true := by
  rw [distinctFrom_eq_scan hf existing values we wv]
  obtain ⟨ks, h1, h2⟩ := scanLoop_sublist existing values []
  obtain ⟨d1, d2⟩ := scanLoop_distinct existing values [] (by simp) (by simp)
  exact ⟨by simpa [h1] using h2, d1, d2, scanLoop_complete existing values [] wv⟩

/-- The pairs `Value::eq` got wrong: `{a:null,b:1}`/`{a:0,b:2}`, `2^53` as a float and
`2^53+1`, and vectors that differ in the sign of a zero are kept apart, though `==`; two
NaNs are one, though not `==`. -/
theorem dedup_pr_cases :
    (keyEq (.map [0, 1] [.null, .int 1]) (.map [0, 1] [.int 0, .int 2]) = false ∧
      eqV (.map [0, 1] [.null, .int 1]) (.map [0, 1] [.int 0, .int 2]) = true) ∧
    (keyEq (.flt (.num P53)) (.int (P53 + 1)) = false ∧
      eqV (.flt (.num P53)) (.int (P53 + 1)) = true) ∧
    (keyEq (.vecf32 [.num 0]) (.vecf32 [.negZero]) = false ∧
      eqV (.vecf32 [.num 0]) (.vecf32 [.negZero]) = true) ∧
    (keyEq (.flt F.qnan) (.flt F.qnan) = true ∧ eqV (.flt F.qnan) (.flt F.qnan) = false) := by
  decide

#print axioms distinctFrom_eq_scan
#print axioms distinctFrom_spec

end ValueOrder.Dedup
