import FalkorNativeIndex.TagSel
set_option linter.unusedSimpArgs false

/-!
# `KeySet::or_all`, `KeySet::or`, `Scalars::or_all` (`numeric.rs`, `range.rs`)

A union of predicates on one scalar attribute (`a = 1 OR a < 5`): every set becomes windows, the windows are
sorted and merged where they overlap or touch (`prev_hi.saturating_add(1)`), and a union of single keys stays a set
of keys. `Scalars::or_all` unites each kind's share on its own.
-/

namespace NI
namespace Tag

/-- A well-formed key set: every key and window lies in `u64` and a window is non-empty
    (`of_windows`' `debug_assert`, `range_keys` returning `Empty` for crossed bounds). -/
def _root_.NI.KeySet.WF : KeySet → Prop
  | .empty => True
  | .point k => k < W
  | .range lo hi => lo ≤ hi ∧ hi < W
  | .keys ks => ∀ k ∈ ks, k < W
  | .windows ws => ∀ w ∈ ws, w.1 ≤ w.2 ∧ w.2 < W

/-- The windows `or_all` collects from one set (`match set { Empty => {}, Point .. }`). -/
def orWindows : KeySet → List (Nat × Nat)
  | .empty => []
  | .point k => [(k, k)]
  | .range lo hi => [(lo, hi)]
  | .keys ks => ks.map (fun k => (k, k))
  | .windows ws => ws

/-- `u64::saturating_add(1)`. -/
def satAdd1 (x : Nat) : Nat := min (x + 1) (W - 1)

/-- One step of the merge loop of `or_all` (the output as a stack, head = `merged.last_mut()`). -/
def orStep (out : List (Nat × Nat)) (w : Nat × Nat) : List (Nat × Nat) :=
  match out with
  | (plo, phi) :: rest => if w.1 ≤ satAdd1 phi then (plo, max phi w.2) :: rest else w :: out
  | [] => [w]

/-- `windows.sort_unstable()`: lexicographic on `(lo, hi)`. -/
def winLe (a b : Nat × Nat) : Bool := decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2))

-- RUST graph/src/index/falkordb/numeric.rs `KeySet::or_all` [PROVEN] KeySet.orAll: KeySet.orAll_contains, orWindows_un, orStep_spec
/-- `KeySet::or_all`. -/
def _root_.NI.KeySet.orAll (sets : List KeySet) : KeySet :=
  let windows := sets.flatMap orWindows
  if windows.all (fun w => w.1 == w.2) then KeySet.ofKeys (windows.map (fun w => w.1))
  else KeySet.ofWindows (((windows.mergeSort winLe).foldl orStep []).reverse)

-- RUST graph/src/index/falkordb/numeric.rs `KeySet::or` [PROVEN] KeySet.or: KeySet.orAll_contains (WF)
/-- `KeySet::or`. -/
def _root_.NI.KeySet.or (a b : KeySet) : KeySet := KeySet.orAll [a, b]

-- RUST graph/src/index/falkordb/range.rs `Scalars::or_all` [PROVEN] Scalars.orAll: Scalars.orAll_kinds, orAll_tag, orAll_numeric, orAll_geo
/-- `Scalars::or_all`: each kind united once. -/
def Scalars.orAll (sets : List Scalars) : Scalars :=
  ⟨KeySet.orAll (sets.map (·.numeric)), StrSel.orAll (sets.map (·.tag)), KeySet.orAll (sets.map (·.geo))⟩

/-- A key in some window. -/
def Un (l : List (Nat × Nat)) (k : Nat) : Bool := l.any (fun w => decide (w.1 ≤ k ∧ k ≤ w.2))

theorem orStep_spec (out : List (Nat × Nat)) (w : Nat × Nat) (hw : w.1 ≤ w.2 ∧ w.2 < W)
    (hout : ∀ e ∈ out, e.1 ≤ e.2 ∧ e.2 < W) (hd : ∀ h, out.head? = some h → h.1 ≤ w.1) (k : Nat) :
    Un (orStep out w) k = (Un out k || decide (w.1 ≤ k ∧ k ≤ w.2)) := by
  cases out with
  | nil => simp [orStep, Un]
  | cons h rest =>
    have h1 := hd h rfl
    have h2 := hout h List.mem_cons_self
    by_cases hj : w.1 ≤ satAdd1 h.2
    · simp only [orStep, hj, ite_true, Un, List.any_cons]
      have : w.1 ≤ h.2 + 1 := by simp [satAdd1] at hj; omega
      generalize rest.any (fun w => decide (w.1 ≤ k ∧ k ≤ w.2)) = R
      cases R <;> rw [Bool.eq_iff_iff] <;> simp <;> omega
    · simp only [orStep, hj, ite_false, Un, List.any_cons, Bool.or_comm]

theorem orStep_head (out : List (Nat × Nat)) (w h : Nat × Nat) (hh : (orStep out w).head? = some h) :
    h = w ∨ ∃ h0, out.head? = some h0 ∧ h.1 = h0.1 := by
  cases out with
  | nil => simp [orStep] at hh; exact Or.inl hh.symm
  | cons h0 rest =>
    by_cases hj : w.1 ≤ satAdd1 h0.2
    · simp only [orStep, hj, ite_true, List.head?_cons, Option.some.injEq] at hh
      subst hh; exact Or.inr ⟨h0, rfl, rfl⟩
    · simp only [orStep, hj, ite_false, List.head?_cons, Option.some.injEq] at hh
      exact Or.inl hh.symm

theorem orStep_wf (out : List (Nat × Nat)) (w : Nat × Nat) (hw : w.1 ≤ w.2 ∧ w.2 < W)
    (hout : ∀ e ∈ out, e.1 ≤ e.2 ∧ e.2 < W) : ∀ e ∈ orStep out w, e.1 ≤ e.2 ∧ e.2 < W := by
  cases out with
  | nil => intro e he; simp [orStep] at he; subst he; exact hw
  | cons h rest =>
    by_cases hj : w.1 ≤ satAdd1 h.2
    · simp only [orStep, hj, ite_true]
      intro e he
      rcases List.mem_cons.1 he with rfl | he
      · have := hout h List.mem_cons_self; simp only [Nat.max_def]; split <;> omega
      · exact hout e (List.mem_cons_of_mem _ he)
    · simp only [orStep, hj, ite_false]
      intro e he
      rcases List.mem_cons.1 he with rfl | he
      · exact hw
      · exact hout e he

theorem orFold_spec : ∀ (l out : List (Nat × Nat)), l.Pairwise (fun a b => a.1 ≤ b.1) →
    (∀ w ∈ l, w.1 ≤ w.2 ∧ w.2 < W) → (∀ e ∈ out, e.1 ≤ e.2 ∧ e.2 < W) →
    (∀ h, out.head? = some h → ∀ r ∈ l, h.1 ≤ r.1) → ∀ k,
    Un (l.foldl orStep out) k = (Un out k || Un l k)
  | [], out, _, _, _, _, k => by simp [Un]
  | r :: rest, out, hp, hw, ho, hd, k => by
    rw [List.pairwise_cons] at hp
    simp only [List.foldl_cons]
    rw [orFold_spec rest (orStep out r) hp.2 (fun w hw' => hw w (List.mem_cons_of_mem _ hw'))
      (orStep_wf out r (hw r List.mem_cons_self) ho) ?_ k,
      orStep_spec out r (hw r List.mem_cons_self) ho (fun h hh => hd h hh r List.mem_cons_self) k]
    · simp [Un, List.any_cons, Bool.or_assoc]
    · intro h hh r' hr'
      rcases orStep_head out r h hh with rfl | ⟨h0, h0e, h1⟩
      · exact hp.1 r' hr'
      · rw [h1]; exact hd h0 h0e r' (List.mem_cons_of_mem _ hr')

theorem winLe_sorted (ws : List (Nat × Nat)) :
    (ws.mergeSort winLe).Pairwise (fun a b => a.1 ≤ b.1) := by
  have := List.pairwise_mergeSort (le := winLe)
    (fun a b c h1 h2 => by simp only [winLe, decide_eq_true_eq] at h1 h2 ⊢; omega)
    (fun a b => by simp only [winLe, Bool.or_eq_true, decide_eq_true_eq]; omega) ws
  refine List.Pairwise.imp (fun h => ?_) this
  simp only [winLe, decide_eq_true_eq] at h; omega

theorem orWindows_wf (s : KeySet) (h : s.WF) : ∀ w ∈ orWindows s, w.1 ≤ w.2 ∧ w.2 < W := by
  cases s with
  | empty => simp [orWindows]
  | point k => intro w hw; simp [orWindows] at hw; subst hw; exact ⟨Nat.le_refl _, h⟩
  | range lo hi => intro w hw; simp [orWindows] at hw; subst hw; exact h
  | keys ks => intro w hw; simp [orWindows] at hw; obtain ⟨k, hk, rfl⟩ := hw; exact ⟨Nat.le_refl _, h k hk⟩
  | windows ws => exact h

theorem orWindows_un (s : KeySet) (k : Nat) : Un (orWindows s) k = s.contains k := by
  cases s with
  | empty => simp [orWindows, Un, KeySet.contains]
  | point k' =>
    rw [Bool.eq_iff_iff]; simp only [orWindows, Un, KeySet.contains, List.any_cons, List.any_nil, Bool.or_false,
      decide_eq_true_eq, beq_iff_eq]; omega
  | range lo hi => simp [orWindows, Un, KeySet.contains]
  | keys ks =>
    rw [Bool.eq_iff_iff]
    simp only [orWindows, Un, KeySet.contains, List.any_eq_true, List.mem_map, decide_eq_true_eq]
    constructor
    · rintro ⟨w, ⟨x, hx, rfl⟩, h1, h2⟩
      have : x = k := by omega
      exact this ▸ hx
    · intro h; exact ⟨(k, k), ⟨k, h, rfl⟩, Nat.le_refl _, Nat.le_refl _⟩
  | windows ws => simp [orWindows, Un, KeySet.contains]

theorem flatMap_un (sets : List KeySet) (k : Nat) :
    Un (sets.flatMap orWindows) k = sets.any (fun s => s.contains k) := by
  induction sets with
  | nil => rfl
  | cons s ss ih =>
    simp only [List.flatMap_cons, Un, List.any_append, List.any_cons] at ih ⊢
    rw [ih]; have := orWindows_un s k; simp only [Un] at this; rw [this]

theorem windows_contains (ws : List (Nat × Nat)) (k : Nat) : (KeySet.windows ws).contains k = Un ws k := rfl

/-- **`KeySet::or_all` selects what any of its sets selects** (for keys in `u64`): the sorted, merged
    windows hold exactly the keys some member held, and a union of single keys is the set of those keys. -/
theorem _root_.NI.KeySet.orAll_contains (sets : List KeySet) (hwf : ∀ s ∈ sets, s.WF) (k : Nat) :
    (KeySet.orAll sets).contains k = sets.any (fun s => s.contains k) := by
  have hw : ∀ w ∈ sets.flatMap orWindows, w.1 ≤ w.2 ∧ w.2 < W := by
    intro w hw
    obtain ⟨s, hs, hw⟩ := List.mem_flatMap.1 hw
    exact orWindows_wf s (hwf s hs) w hw
  unfold KeySet.orAll
  rw [← flatMap_un]
  generalize sets.flatMap orWindows = ws at hw
  dsimp only
  split
  · rename_i hall
    rw [ofKeys_contains, Bool.eq_iff_iff]
    simp only [List.all_eq_true, beq_iff_eq] at hall
    simp only [Un, List.any_eq_true, List.mem_map, decide_eq_true_eq]
    constructor
    · rintro ⟨w, hw', h⟩
      have := hall w hw'
      exact ⟨w, hw', by omega, by omega⟩
    · rintro ⟨w, hw', h1, h2⟩
      have := hall w hw'
      exact ⟨w, hw', by omega⟩
  · rw [ofWindows_contains, windows_contains]
    have hs := winLe_sorted ws
    have hperm : ∀ w, w ∈ ws.mergeSort winLe ↔ w ∈ ws := fun w => List.mem_mergeSort
    have := orFold_spec (ws.mergeSort winLe) [] hs (fun w h => hw w ((hperm w).1 h)) (by simp) (by simp) k
    have hr : ∀ l : List (Nat × Nat), Un l.reverse k = Un l k := by intro l; simp [Un, List.any_reverse]
    rw [hr, this]
    have hu : Un (ws.mergeSort winLe) k = Un ws k := by
      cases h : Un ws k
      · simp only [Un, Bool.eq_false_iff, ne_eq, List.any_eq_true, not_exists, not_and] at h ⊢
        intro x hx; exact h x ((hperm x).1 hx)
      · simp only [Un, List.any_eq_true] at h ⊢
        obtain ⟨x, hx, hh⟩ := h; exact ⟨x, (hperm x).2 hx, hh⟩
    rw [hu]; simp [Un]

/-- **`Scalars::or_all` unites each kind's share on its own**: the numeric keys, the strings and the geo
    cells of the result are the unions of the members'. -/
theorem Scalars.orAll_kinds (sets : List Scalars) :
    (Scalars.orAll sets).numeric = KeySet.orAll (sets.map (·.numeric)) ∧
    (Scalars.orAll sets).tag = StrSel.orAll (sets.map (·.tag)) ∧
    (Scalars.orAll sets).geo = KeySet.orAll (sets.map (·.geo)) := ⟨rfl, rfl, rfl⟩

/-- A string is in the union iff some member's string share holds it (no premise needed). -/
theorem Scalars.orAll_tag (sets : List Scalars) (v : Value) :
    tagIn (Scalars.orAll sets).tag v = sets.any (fun sc => tagIn sc.tag v) := by
  cases v <;> simp [tagIn, Scalars.orAll, orAll_contains, List.any_map, Function.comp_def]

/-- A numeric key `k < 2^64` is in the union iff some (well-formed) member's numeric share holds it. -/
theorem Scalars.orAll_numeric (sets : List Scalars) (hwf : ∀ s ∈ sets, s.numeric.WF) (k : Nat) :
    (Scalars.orAll sets).numeric.contains k = sets.any (fun sc => sc.numeric.contains k) := by
  simp only [Scalars.orAll]
  rw [KeySet.orAll_contains _ (by simpa using hwf)]
  simp [List.any_map, Function.comp_def]

theorem Scalars.orAll_geo (sets : List Scalars) (hwf : ∀ s ∈ sets, s.geo.WF) (k : Nat) :
    (Scalars.orAll sets).geo.contains k = sets.any (fun sc => sc.geo.contains k) := by
  simp only [Scalars.orAll]
  rw [KeySet.orAll_contains _ (by simpa using hwf)]
  simp [List.any_map, Function.comp_def]

end Tag
end NI
