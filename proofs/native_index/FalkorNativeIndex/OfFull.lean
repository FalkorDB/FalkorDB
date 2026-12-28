import FalkorNativeIndex.Disj
set_option linter.unusedSimpArgs false

/-!
# `Selection::of` with its recursion through nested `AND`/`OR` (`range.rs`), #3751

`Selection::of` serves a leaf directly (`ofLeafT`), and an `OR`/`AND` through `Selection::disjunction` /
`Selection::conjunction` over its `atoms`, each member again going through `Selection::of`. The model is
`ofF` with a fuel; `ofFull q := ofF (sizeOf q + 1) q`. `atoms_sizeOf` shows every atom is strictly smaller
than its combinator, and `ofF_fuel` that any fuel above `sizeOf` gives the same answer, so the fuel never runs
out and `ofFull_or` / `ofFull_and` are the exact unrolled equations of the Rust.
-/

namespace NI
namespace Tag

-- RUST graph/src/index/falkordb/range.rs `Selection::conjunction` [PROVEN] OfFull.conjunctionWith (Selection::of as a parameter, instantiated by ofFull): conjunctionWith_matches, ofFull_and_matches; old TagSel.conjunctionT is its ofAtomT instance | NOTE: the full copy; the pipeline theorems (queryColumn_*, ScanFilter, combine_*, equalCandidates, *FilteredScan_agrees) do NOT use it, they use the numeric Selection.of (Scope.lean)
/-- `Selection::conjunction`, with `Selection::of` as `sel`. -/
def conjunctionWith (sel : IndexQuery → Option SelT) (cs : List IndexQuery) : Option SelT :=
  if !onOneAttribute cs then Option.none
  else
    let sels := cs.map sel
    if sels.any (fun s => match s with | some s => s.isEmpty | Option.none => false) then some SelT.empty
    else
      match sels.mapM (fun s => s) with
      | Option.none => Option.none
      | some [] => Option.none
      | some (s :: ss) => some (ss.foldl SelT.and s)

-- RUST graph/src/index/falkordb/range.rs `Selection::of` [PROVEN] OfFull.ofF/ofFull (fuel = sizeOf+1; unrolls the nested AND/OR recursion): ofFull_or, ofFull_and, ofFull_leaf, ofF_fuel, atoms_sizeOf, ofFull_and_matches; leaves = TagSel.ofLeafT: equalT_numeric, equalT_string_matches, equalToAnyT_matches, rangeT_string_matches | NOTE: the full copy; the pipeline theorems (queryColumn_*, ScanFilter, combine_*, equalCandidates, *FilteredScan_agrees) do NOT use it, they use the numeric Selection.of (Scope.lean)
/-- `Selection::of`, `n` levels of nesting deep. -/
def ofF : Nat → IndexQuery → Option SelT
  | 0, _ => Option.none
  | n + 1, q =>
    match q with
    | .or _ => (atoms q).bind (disjunctionWith (ofF n))
    | .and _ => (atoms q).bind (conjunctionWith (ofF n))
    | _ => ofLeafT q

/-- `Selection::of` (the fuel is never exhausted: `ofF_fuel`, `atoms_sizeOf`). -/
noncomputable def ofFull (q : IndexQuery) : Option SelT := ofF (sizeOf q + 1) q

/-! ### The fuel suffices -/

theorem atomsGo_sizeOf (n : Nat) (IH : ∀ q, sizeOf q ≤ n → ∀ r, atoms q = some r → ∀ x ∈ r, sizeOf x ≤ sizeOf q) (b : Bool) :
    ∀ (ms : List IndexQuery), (∀ m ∈ ms, sizeOf m ≤ n) → ∀ r, atomsGo b ms = some r →
      ∀ x ∈ r, ∃ m ∈ ms, sizeOf x ≤ sizeOf m
  | [], _, r, h, x, hx => by simp [atomsGo] at h; subst h; simp at hx
  | m :: ms, hn, r, h, x, hx => by
    unfold atomsGo at h
    split at h
    · cases ha : atoms m with
      | none => simp [ha] at h
      | some a =>
        cases hr : atomsGo b ms with
        | none => simp [ha, hr] at h
        | some r' =>
          simp [ha, hr] at h; subst h
          rcases List.mem_append.1 hx with hx | hx
          · exact ⟨m, List.mem_cons_self, IH m (hn m List.mem_cons_self) a ha x hx⟩
          · obtain ⟨m', hm', hle⟩ := atomsGo_sizeOf n IH b ms (fun m hm => hn m (List.mem_cons_of_mem _ hm)) r' hr x hx
            exact ⟨m', List.mem_cons_of_mem _ hm', hle⟩
    · cases hr : atomsGo b ms with
      | none => simp [hr] at h
      | some r' =>
        simp [hr] at h; subst h
        rcases List.mem_cons.1 hx with rfl | hx
        · exact ⟨x, List.mem_cons_self, Nat.le_refl _⟩
        · obtain ⟨m', hm', hle⟩ := atomsGo_sizeOf n IH b ms (fun m hm => hn m (List.mem_cons_of_mem _ hm)) r' hr x hx
          exact ⟨m', List.mem_cons_of_mem _ hm', hle⟩

theorem atoms_sizeOf : ∀ (n : Nat) (q : IndexQuery), sizeOf q ≤ n → ∀ r, atoms q = some r →
    ∀ x ∈ r, sizeOf x ≤ sizeOf q
  | 0, q, hq, r, h, x, hx => by
    cases q <;> simp [atoms] at h hq ⊢ <;> (try subst h) <;> (try simp at hx) <;> omega
  | n + 1, q, hq, r, h, x, hx => by
    have IH := atoms_sizeOf n
    cases q with
    | and ms =>
      simp only [atoms] at h
      split at h
      · simp at h
      · have hm : ∀ m ∈ ms, sizeOf m ≤ n := by
          intro m hm; have := List.sizeOf_lt_of_mem hm; simp at hq; omega
        obtain ⟨m, hm', hle⟩ := atomsGo_sizeOf n IH true ms hm r h x hx
        have := List.sizeOf_lt_of_mem hm'; simp; omega
    | or ms =>
      simp only [atoms] at h
      split at h
      · simp at h
      · have hm : ∀ m ∈ ms, sizeOf m ≤ n := by
          intro m hm; have := List.sizeOf_lt_of_mem hm; simp at hq; omega
        obtain ⟨m, hm', hle⟩ := atomsGo_sizeOf n IH false ms hm r h x hx
        have := List.sizeOf_lt_of_mem hm'; simp; omega
    | _ => simp [atoms] at h; subst h; simp at hx; subst hx; exact Nat.le_refl _

theorem atoms_lt (c : List IndexQuery → IndexQuery) (hc : c = .or ∨ c = .and) (ms : List IndexQuery) (r : List IndexQuery)
    (hr : atoms (c ms) = some r) (x : IndexQuery) (hx : x ∈ r) : sizeOf x < sizeOf (c ms) := by
  rcases hc with rfl | rfl
  · simp only [atoms] at hr
    split at hr
    · simp at hr
    · obtain ⟨y, hy, hle⟩ := atomsGo_sizeOf (sizeOf (IndexQuery.or ms)) (atoms_sizeOf (sizeOf (IndexQuery.or ms))) false ms
        (fun m hm => by have := List.sizeOf_lt_of_mem hm; simp; omega) r hr x hx
      have := List.sizeOf_lt_of_mem hy; simp; omega
  · simp only [atoms] at hr
    split at hr
    · simp at hr
    · obtain ⟨y, hy, hle⟩ := atomsGo_sizeOf (sizeOf (IndexQuery.and ms)) (atoms_sizeOf (sizeOf (IndexQuery.and ms))) true ms
        (fun m hm => by have := List.sizeOf_lt_of_mem hm; simp; omega) r hr x hx
      have := List.sizeOf_lt_of_mem hy; simp; omega

theorem memberScalars_congr (s1 s2 : IndexQuery → Option SelT) (ms : List IndexQuery)
    (h : ∀ x ∈ ms, s1 x = s2 x) : disjunctionWith s1 ms = disjunctionWith s2 ms := by
  have : ms.mapM (memberScalars s1) = ms.mapM (memberScalars s2) := by
    induction ms with
    | nil => rfl
    | cons m ms ih =>
      have h1 : memberScalars s1 m = memberScalars s2 m := by
        simp [memberScalars, h m List.mem_cons_self]
      simp only [List.mapM_cons, h1, ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]
  simp only [disjunctionWith, this]

theorem conjunctionWith_congr (s1 s2 : IndexQuery → Option SelT) (ms : List IndexQuery)
    (h : ∀ x ∈ ms, s1 x = s2 x) : conjunctionWith s1 ms = conjunctionWith s2 ms := by
  have : ms.map s1 = ms.map s2 := List.map_congr_left h
  simp only [conjunctionWith, this]

/-- **Any fuel above `sizeOf` gives the same `Selection::of`**: the fuel is only a termination device. -/
theorem ofF_fuel : ∀ (n : Nat) (q : IndexQuery), sizeOf q < n → ∀ n', sizeOf q < n' → ofF n q = ofF n' q
  | 0, q, hq, n', hn' => by omega
  | m + 1, q, hq, 0, hn' => by omega
  | m + 1, q, hq, m' + 1, hn' => by
    cases q with
    | or ms =>
      simp only [ofF]
      cases hr : atoms (.or ms) with
      | none => rfl
      | some r =>
        simp only [Option.bind_some]
        apply memberScalars_congr
        intro x hx
        have := atoms_lt .or (Or.inl rfl) ms r hr x hx
        exact ofF_fuel m x (by omega) m' (by omega)
    | and ms =>
      simp only [ofF]
      cases hr : atoms (.and ms) with
      | none => rfl
      | some r =>
        simp only [Option.bind_some]
        apply conjunctionWith_congr
        intro x hx
        have := atoms_lt .and (Or.inr rfl) ms r hr x hx
        exact ofF_fuel m x (by omega) m' (by omega)
    | _ => simp [ofF]

/-- **`Selection::of` on an `OR`** is `disjunction` of its `atoms`, each member again through `of`. -/
theorem ofFull_or (ms : List IndexQuery) :
    ofFull (.or ms) = (atoms (.or ms)).bind (disjunctionWith ofFull) := by
  unfold ofFull
  simp only [ofF]
  cases hr : atoms (.or ms) with
  | none => rfl
  | some r =>
    simp only [Option.bind_some]
    apply memberScalars_congr
    intro x hx
    have := atoms_lt .or (Or.inl rfl) ms r hr x hx
    exact ofF_fuel _ x (by omega) (sizeOf x + 1) (by omega)

/-- **`Selection::of` on an `AND`** is `conjunction` of its `atoms`, each conjunct again through `of`. -/
theorem ofFull_and (ms : List IndexQuery) :
    ofFull (.and ms) = (atoms (.and ms)).bind (conjunctionWith ofFull) := by
  unfold ofFull
  simp only [ofF]
  cases hr : atoms (.and ms) with
  | none => rfl
  | some r =>
    simp only [Option.bind_some]
    apply conjunctionWith_congr
    intro x hx
    have := atoms_lt .and (Or.inr rfl) ms r hr x hx
    exact ofF_fuel _ x (by omega) (sizeOf x + 1) (by omega)

/-- On every leaf, `Selection::of` is `ofLeafT`. -/
theorem ofFull_leaf (q : IndexQuery) (h1 : ∀ ms, q ≠ .or ms) (h2 : ∀ ms, q ≠ .and ms) : ofFull q = ofLeafT q := by
  unfold ofFull
  cases q with
  | or ms => exact absurd rfl (h1 ms)
  | and ms => exact absurd rfl (h2 ms)
  | _ => simp [ofF]

/-- **A conjunction on one attribute selects exactly what every conjunct selects** (generic in `Selection::of`). -/
theorem conjunctionWith_matches (sel0 : IndexQuery → Option SelT) (strs : Value → List String) (hs : StrsOk strs) (cs : List IndexQuery) (sel : SelT)
    (h : conjunctionWith sel0 cs = some sel) (v : Value) :
    sel.matches strs v = true ↔ ∀ c ∈ cs, ∃ s, sel0 c = some s ∧ s.matches strs v = true := by
  unfold conjunctionWith at h
  by_cases ho : onOneAttribute cs = true
  · simp only [ho, Bool.not_true, Bool.false_eq_true, ite_false] at h
    split at h
    · rename_i hany
      simp at h; subst h
      simp only [empty_matches, Bool.false_eq_true, false_iff]
      simp only [List.any_eq_true, List.mem_map] at hany
      obtain ⟨o, ⟨c, hc, rfl⟩, ho'⟩ := hany
      intro hall
      obtain ⟨s, hs', hm⟩ := hall c hc
      rw [hs'] at ho'
      simp [isEmpty_matches strs s ho' v] at hm
    · split at h
      · simp at h
      · simp at h
      · rename_i s ss hm
        simp at h; subst h
        obtain ⟨h1, h2⟩ := mapM_id_mem _ _ hm
        rw [foldl_andT_matches strs hs v,
          show (SelT.matches strs s v && ss.all fun x => SelT.matches strs x v) =
            (s :: ss).all (fun x => SelT.matches strs x v) from rfl, List.all_eq_true]
        constructor
        · intro hall c hc
          obtain ⟨x, hx, hxr⟩ := h1 (sel0 c) (List.mem_map_of_mem hc)
          exact ⟨x, hx, hall x hxr⟩
        · intro hall x hx
          obtain ⟨c, hc, hcx⟩ := List.mem_map.1 (h2 x hx)
          obtain ⟨y, hy, hym⟩ := hall c hc
          rw [hcx] at hy
          cases hy
          exact hym
  · simp [ho] at h

/-- **`Selection::of` on an `AND` selects exactly what every atom selects, each through `of`** (nested
    `OR`s and ranges included). -/
theorem ofFull_and_matches (strs : Value → List String) (hs : StrsOk strs) (ms : List IndexQuery) (sel : SelT)
    (h : ofFull (.and ms) = some sel) (v : Value) :
    ∃ cs, atoms (.and ms) = some cs ∧
      (sel.matches strs v = true ↔ ∀ c ∈ cs, ∃ s, ofFull c = some s ∧ s.matches strs v = true) := by
  rw [ofFull_and] at h
  cases ha : atoms (.and ms) with
  | none => simp [ha] at h
  | some cs =>
    simp only [ha, Option.bind_some] at h
    exact ⟨cs, rfl, conjunctionWith_matches ofFull strs hs cs sel h v⟩

end Tag
end NI
