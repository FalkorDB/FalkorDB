import FalkorNativeIndex.KeySetOr
set_option linter.unusedSimpArgs false

/-!
# `Selection::disjunction` (`range.rs`), #3751

An `OR` of predicates on scalars on one attribute (`a = 1 OR a IN [2, 'x']`, `a = 1 OR a > 7`): every member
is selected by `Selection::of`, a member selecting lists (or declined) declines the union, and the scalar
shares are united kind by kind (`Scalars::or_all`). The model takes `Selection::of` as the function `sel`, and
every statement holds for any `sel` (the recursion of `of` through nested `AND`/`OR` is not unrolled here).
-/

namespace NI
namespace Tag

/-- The scalar share of one member, `none` for a declined or list-selecting member. -/
def memberScalars (sel : IndexQuery → Option SelT) (m : IndexQuery) : Option Scalars :=
  match sel m with
  | some (.scalars sc) => some sc
  | _ => none

-- RUST graph/src/index/falkordb/range.rs `Selection::disjunction` [PROVEN] Disj.disjunctionWith (Selection::of as parameter; instantiated by OfFull.ofFull, see ofFull_or): disjunctionWith_spec, disjunctionWith_matches | NOTE: the full copy; the pipeline theorems (queryColumn_*, ScanFilter, combine_*, equalCandidates, *FilteredScan_agrees) do NOT use it, they use the numeric Selection.of (Scope.lean)
/-- `Selection::disjunction`, with `Selection::of` as `sel`. -/
def disjunctionWith (sel : IndexQuery → Option SelT) (members : List IndexQuery) : Option SelT :=
  if !onOneAttribute members then none
  else (members.mapM (memberScalars sel)).map (fun scs => .scalars (Scalars.orAll scs))

/-- **A union is declined exactly when the members are not on one attribute, or one is declined or selects
    lists**; otherwise it is the kind-by-kind union of the members' scalar shares. -/
theorem disjunctionWith_spec (sel : IndexQuery → Option SelT) (members : List IndexQuery) :
    (disjunctionWith sel members = none ↔
      onOneAttribute members = false ∨ ∃ m ∈ members, memberScalars sel m = none) ∧
    ∀ r, disjunctionWith sel members = some r →
      onOneAttribute members = true ∧ ∃ scs, members.mapM (memberScalars sel) = some scs ∧
        r = .scalars (Scalars.orAll scs) := by
  have hm : ∀ l : List IndexQuery, (l.mapM (memberScalars sel) = none ↔ ∃ m ∈ l, memberScalars sel m = none) := by
    intro l
    induction l with
    | nil => simp
    | cons m ms ih =>
      cases h : memberScalars sel m with
      | none => simp [List.mapM_cons, h]
      | some a =>
        cases h2 : ms.mapM (memberScalars sel) with
        | none => simp [List.mapM_cons, h, h2]; exact ih.1 h2
        | some b => simp [List.mapM_cons, h, h2]; intro x hx; intro hx2; exact (by
            have := ih.2 ⟨x, hx, hx2⟩; simp [h2] at this)
  constructor
  · unfold disjunctionWith
    cases ho : onOneAttribute members <;> simp [ho]
    exact hm members
  · intro r hr
    unfold disjunctionWith at hr
    cases ho : onOneAttribute members <;> simp [ho] at hr
    obtain ⟨scs, h1, h2⟩ := hr
    exact ⟨rfl, scs, h1, h2.symm⟩

/-- **The union selects what any member selects** (numeric and geo shares well-formed, as `range_keys` and
    `of_windows` build them): for a value with numeric keys in `u64` and a point cell in `u64`, the union
    holds it iff some member's scalar share does. -/
theorem disjunctionWith_matches (sel : IndexQuery → Option SelT) (members : List IndexQuery) (strs : Value → List String)
    (scs : List Scalars) (h : members.mapM (memberScalars sel) = some scs)
    (hwf : ∀ sc ∈ scs, sc.numeric.WF ∧ sc.geo.WF) (v : Value) (hv : v.WF)
    (hg : ∀ k, v = .point (some k) → k < W) :
    (SelT.scalars (Scalars.orAll scs)).matches strs v = scs.any (fun sc => sc.contains v) := by
  simp only [SelT.matches, Scalars.contains]
  have hn : isScalarIn (Scalars.orAll scs).numeric v = scs.any (fun sc => isScalarIn sc.numeric v) := by
    rw [isScalarIn_eq, KeySet.matchesValue]
    cases he : encodeNumeric v with
    | none => simp [Scalars.orAll, he, isScalarIn_eq, KeySet.matchesValue]
    | some k =>
      have := Scalars.orAll_numeric scs (fun s hs => (hwf s hs).1) k
      simp only [Option.any_some, he] at this ⊢
      rw [this]; simp [isScalarIn_eq, KeySet.matchesValue, he]
  have hgeo : geoIn (Scalars.orAll scs).geo v = scs.any (fun sc => geoIn sc.geo v) := by
    cases v with
    | point k =>
      cases k with
      | none => simp [geoIn]
      | some k =>
        simp only [geoIn]
        rw [Scalars.orAll_geo scs (fun s hs => (hwf s hs).2) k]
    | _ => simp [geoIn]
  rw [hn, hgeo, Scalars.orAll_tag]
  have any3 : ∀ (l : List Scalars), ((l.any (fun sc => isScalarIn sc.numeric v) || l.any (fun sc => tagIn sc.tag v)) ||
      l.any (fun sc => geoIn sc.geo v)) = l.any (fun sc => isScalarIn sc.numeric v || tagIn sc.tag v || geoIn sc.geo v) := by
    intro l
    induction l with
    | nil => simp
    | cons sc rest ih =>
      simp only [List.any_cons]
      rw [← ih]
      cases isScalarIn sc.numeric v <;> cases tagIn sc.tag v <;> cases geoIn sc.geo v <;> simp [Bool.or_assoc, Bool.or_comm, Bool.or_left_comm]
  exact any3 scs

end Tag
end NI
