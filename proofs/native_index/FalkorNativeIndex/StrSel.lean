import FalkorNativeIndex.Tag
set_option linter.unusedSimpArgs false

/-!
# `StrSel` (`tag.rs`): the strings a tag predicate selects

`Set` / `Window` / `Any` and their builders (`or`, `or_all`, `intersect`), `ranges` (the key ranges a
column reads), `merge_ranges` and `intersect_ranges`. `Set` is kept as membership (the Rust keeps it sorted
and distinct, `binary_search`); `Any`'s members are flat (the Rust invariant "never themselves unions").
-/

namespace NI
namespace Tag

/-- One end of a string window: `Bound<Arc<String>>`. -/
inductive Bnd where
  | unb
  | incl (s : String)
  | excl (s : String)
deriving DecidableEq, Repr

/-- `s` is at or past a lower end. -/
def Bnd.loOk : Bnd → String → Bool
  | .unb, _ => true
  | .incl b, s => decide (b ≤ s)
  | .excl b, s => decide (b < s)

/-- `s` is at or before an upper end. -/
def Bnd.hiOk : Bnd → String → Bool
  | .unb, _ => true
  | .incl b, s => decide (s ≤ b)
  | .excl b, s => decide (s < b)

/-- `StrSel`: a set of strings (`Set`, sorted and distinct; `binary_search` on it is membership), a
    window (`Window`), or the union of members (`Any`: a union with a window in it, `v = 'a' OR v > 'x'`;
    the members are never themselves unions, which every constructor below keeps). -/
inductive StrSel where
  | set (ss : List String)
  | window (lo hi : Bnd)
  | any (ms : List StrSel)
deriving Repr

-- RUST graph/src/index/falkordb/tag.rs `StrSel::none` [PROVEN] TagSel.StrSel.none (.set []): tagIn_none
/-- `StrSel::none`. -/
def StrSel.none : StrSel := .set []

-- RUST graph/src/index/falkordb/tag.rs `StrSel::window` [PROVEN] TagSel.StrSel.ofBounds: rangeT_string_matches
/-- `StrSel::window`: `None` leaves a side open. -/
def StrSel.ofBounds (mn mx : Option String) (incMin incMax : Bool) : StrSel :=
  let bnd := fun (v : Option String) (inc : Bool) => match v with
    | Option.none => Bnd.unb
    | Option.some v => if inc then Bnd.incl v else Bnd.excl v
  .window (bnd mn incMin) (bnd mx incMax)

mutual
-- RUST graph/src/index/falkordb/tag.rs `StrSel::set` [PROVEN] TagSel.StrSel.set (sorted, dedup: binary_search = membership): StrSel.contains, eqSel_nil_matches, equalT_string_matches
-- RUST graph/src/index/falkordb/tag.rs `StrSel::contains` [PROVEN] StrSel.contains: containsAny_eq, ofSet_contains, contains_ofWindows (the semantic reference)
/-- `StrSel::contains` (a `Set` is a `binary_search`, modelled as membership: the Rust keeps it sorted). -/
def StrSel.contains : StrSel → String → Bool
  | .set ss, s => decide (s ∈ ss)
  | .window lo hi, s => lo.loOk s && hi.hiOk s
  | .any ms, s => StrSel.containsAny ms s
/-- `members.iter().any(|member| member.contains(s))`. -/
def StrSel.containsAny : List StrSel → String → Bool
  | [], _ => false
  | m :: ms, s => m.contains s || StrSel.containsAny ms s
end

-- RUST graph/src/index/falkordb/tag.rs `is_empty_window` [PROVEN] TagSel.emptyWindow: isEmpty_contains (an empty window holds no string)
/-- `is_empty_window`. -/
def emptyWindow : Bnd → Bnd → Bool
  | .incl lo, .incl hi => decide (hi < lo)
  | .incl lo, .excl hi | .excl lo, .incl hi | .excl lo, .excl hi => decide (hi ≤ lo)
  | _, _ => false

mutual
-- RUST graph/src/index/falkordb/tag.rs `StrSel::is_empty` [PROVEN] StrSel.isEmpty: isEmpty_contains, allEmpty_containsAny
/-- `StrSel::is_empty`. -/
def StrSel.isEmpty : StrSel → Bool
  | .set ss => ss.isEmpty
  | .window lo hi => emptyWindow lo hi
  | .any ms => StrSel.allEmpty ms
/-- `members.iter().all(Self::is_empty)`. -/
def StrSel.allEmpty : List StrSel → Bool
  | [] => true
  | m :: ms => m.isEmpty && StrSel.allEmpty ms
end

-- RUST graph/src/index/falkordb/tag.rs `cmp_lo` [PROVEN] TagSel.loGt (cmp_lo == Greater): loGt_true, loGt_false, maxLo_loOk
/-- `cmp_lo(a, b) == Greater`: `a` starts later than `b`. -/
def loGt : Bnd → Bnd → Bool
  | .unb, _ => false
  | _, .unb => true
  | .incl x, .incl y | .excl x, .excl y | .incl x, .excl y => decide (y < x)
  | .excl x, .incl y => decide (y ≤ x)

-- RUST graph/src/index/falkordb/tag.rs `cmp_hi` [PROVEN] TagSel.hiLt (cmp_hi == Less): hiLt_true, hiLt_false, minHi_hiOk
/-- `cmp_hi(a, b) == Less`: `a` ends earlier than `b`. -/
def hiLt : Bnd → Bnd → Bool
  | .unb, _ => false
  | _, .unb => true
  | .incl x, .incl y | .excl x, .excl y | .incl x, .excl y => decide (x < y)
  | .excl x, .incl y => decide (x ≤ y)

/-- `cmp::max_by(a, b, cmp_lo)` (the second on a tie). -/
def Bnd.maxLo (a b : Bnd) : Bnd := if loGt a b then a else b
/-- `cmp::min_by(a, b, cmp_hi)` (the first on a tie). -/
def Bnd.minHi (a b : Bnd) : Bnd := if hiLt b a then b else a

/-- The `joins` closure of `merge_ranges`: a range ending at `hi` and one starting at `lo` leave no key
    between them. -/
def joins : Bnd → Bnd → Bool
  | .unb, _ => true
  | _, .unb => true
  | .excl x, .excl y => decide (y < x)
  | .incl x, .incl y | .incl x, .excl y | .excl x, .incl y => decide (y ≤ x)

/-- One step of the loop of `merge_ranges`, the output kept as a stack (head = `out.last_mut()`). -/
def mergeStep (out : List (Bnd × Bnd)) (r : Bnd × Bnd) : List (Bnd × Bnd) :=
  match out with
  | (plo, phi) :: rest =>
    if joins phi r.1 then (plo, if hiLt phi r.2 then r.2 else phi) :: rest else r :: out
  | [] => [r]

-- RUST graph/src/index/falkordb/tag.rs `merge_ranges` [PROVEN] mergeRanges: mergeRanges_spec, mergeRanges_ord, mergeStep_spec, fold_spec
/-- `merge_ranges`: sort by `cmp_lo` (stable), then join what overlaps or meets. -/
def mergeRanges (rs : List (Bnd × Bnd)) : List (Bnd × Bnd) :=
  ((rs.mergeSort (fun a b => !loGt a.1 b.1)).foldl mergeStep []).reverse

-- RUST graph/src/index/falkordb/tag.rs `intersect_ranges` [PROVEN] intersectRanges: intersectRanges_spec
/-- `intersect_ranges`: the two-pointer loop over disjoint ranges in key order. -/
def intersectRanges : List (Bnd × Bnd) → List (Bnd × Bnd) → List (Bnd × Bnd)
  | (alo, ahi) :: as, (blo, bhi) :: bs =>
    let out := if emptyWindow (alo.maxLo blo) (ahi.minHi bhi) then [] else [(alo.maxLo blo, ahi.minHi bhi)]
    if hiLt ahi bhi then out ++ intersectRanges as ((blo, bhi) :: bs)
    else if hiLt bhi ahi then out ++ intersectRanges ((alo, ahi) :: as) bs
    else out ++ intersectRanges as bs
  | _, _ => []
termination_by a b => a.length + b.length

mutual
-- RUST graph/src/index/falkordb/tag.rs `StrSel::ranges` [PROVEN] StrSel.ranges: ranges_spec, rangesAny_spec, ranges_ord, mergeRanges_ord
/-- `StrSel::ranges`: a point per string of a set, the window itself (none for an empty one), or the
    members' ranges merged. -/
def StrSel.ranges : StrSel → List (Bnd × Bnd)
  | .set ss => ss.map (fun s => (Bnd.incl s, Bnd.incl s))
  | .window lo hi => if emptyWindow lo hi then [] else [(lo, hi)]
  | .any ms => mergeRanges (StrSel.rangesAny ms)
/-- `members.iter().flat_map(Self::ranges)`. -/
def StrSel.rangesAny : List StrSel → List (Bnd × Bnd)
  | [] => []
  | m :: ms => m.ranges ++ StrSel.rangesAny ms
end

/-- `StrSel::set` sorts and dedups; membership is what is kept (sortedness is the Rust's invariant). -/
def StrSel.ofSet (ss : List String) : StrSel := .set ((ss.mergeSort (fun a b => decide (a ≤ b))).eraseDups)

-- RUST graph/src/index/falkordb/tag.rs `StrSel::or_all` [PROVEN] StrSel.orAll: orAll_contains (flat-member union = membership in any)
/-- `StrSel::or_all`. -/
def StrSel.orAll (sets : List StrSel) : StrSel :=
  let sets := sets.filter (fun s => !s.isEmpty)
  if sets.all (fun s => match s with | .set _ => true | _ => false) then
    StrSel.ofSet (sets.flatMap (fun s => match s with | .set ss => ss | _ => []))
  else
    let members := sets.flatMap (fun s => match s with | .any inner => inner | o => [o])
    match members with
    | [m] => m
    | _ => .any members

-- RUST graph/src/index/falkordb/tag.rs `StrSel::or` [PROVEN] StrSel.or: orAll_contains
/-- `StrSel::or`. -/
def StrSel.or (a b : StrSel) : StrSel := StrSel.orAll [a, b]

-- RUST graph/src/index/falkordb/tag.rs `StrSel::intersect` [PROVEN] StrSel.intersect: intersect_contains
/-- `StrSel::intersect`. -/
def StrSel.intersect : StrSel → StrSel → StrSel
  | .set a, b => .set (a.filter b.contains)
  | b, .set a => .set (a.filter b.contains)
  | .window alo ahi, .window blo bhi => .window (alo.maxLo blo) (ahi.minHi bhi)
  | a, b =>
    match intersectRanges a.ranges b.ranges with
    | [] => StrSel.none
    | [w] => .window w.1 w.2
    | ws => .any (ws.map (fun w => .window w.1 w.2))

theorem loGt_true (a b : Bnd) (h : loGt a b = true) (s : String) (ha : a.loOk s = true) : b.loOk s = true := by
  cases a <;> cases b <;> simp_all [loGt, Bnd.loOk]
  · exact Std.le_trans (Std.le_of_lt h) ha
  · exact Std.lt_of_lt_of_le h ha
  · exact Std.le_trans h (Std.le_of_lt ha)
  · exact Std.lt_trans h ha

theorem loGt_false (a b : Bnd) (h : loGt a b = false) (s : String) (hb : b.loOk s = true) : a.loOk s = true := by
  cases a <;> cases b <;> simp_all [loGt, Bnd.loOk]
  · exact Std.le_trans (Std.not_lt.1 h) hb
  · exact Std.le_of_lt (Std.lt_of_le_of_lt (Std.not_lt.1 h) hb)
  · exact Std.lt_of_lt_of_le (Std.not_le.1 h) hb
  · exact Std.lt_of_le_of_lt (Std.not_lt.1 h) hb

theorem hiLt_true (a b : Bnd) (h : hiLt a b = true) (s : String) (ha : a.hiOk s = true) : b.hiOk s = true := by
  cases a <;> cases b <;> simp_all [hiLt, Bnd.hiOk]
  · exact Std.le_trans ha (Std.le_of_lt h)
  · exact Std.lt_of_le_of_lt ha h
  · exact Std.le_trans (Std.le_of_lt ha) h
  · exact Std.lt_trans ha h

theorem hiLt_false (a b : Bnd) (h : hiLt a b = false) (s : String) (hb : b.hiOk s = true) : a.hiOk s = true := by
  cases a <;> cases b <;> simp_all [hiLt, Bnd.hiOk]
  · exact Std.le_trans hb (Std.not_lt.1 h)
  · exact Std.le_of_lt (Std.lt_of_lt_of_le hb (Std.not_lt.1 h))
  · exact Std.lt_of_le_of_lt hb (Std.not_le.1 h)
  · exact Std.lt_of_lt_of_le hb (Std.not_lt.1 h)

/-- The later of two lower ends admits exactly what both admit. -/
theorem maxLo_loOk (a b : Bnd) (s : String) : (a.maxLo b).loOk s = (a.loOk s && b.loOk s) := by
  unfold Bnd.maxLo
  cases h : loGt a b
  · simp only [Bool.false_eq_true, ite_false]
    cases hb : b.loOk s
    · simp
    · simp [loGt_false a b h s hb]
  · simp only [ite_true]
    cases ha : a.loOk s
    · simp
    · simp [loGt_true a b h s ha]

/-- The earlier of two upper ends admits exactly what both admit. -/
theorem minHi_hiOk (a b : Bnd) (s : String) : (a.minHi b).hiOk s = (a.hiOk s && b.hiOk s) := by
  unfold Bnd.minHi
  cases h : hiLt b a
  · simp only [Bool.false_eq_true, ite_false]
    cases ha : a.hiOk s
    · simp
    · simp [hiLt_false b a h s ha]
  · simp only [ite_true]
    cases hb : b.hiOk s
    · simp
    · simp [hiLt_true b a h s hb]


/-! ## `is_empty`, `contains` and `or_all` -/

theorem emptyWindow_ok (lo hi : Bnd) (h : emptyWindow lo hi = true) (s : String) :
    (lo.loOk s && hi.hiOk s) = false := by
  cases lo <;> cases hi <;> simp_all [emptyWindow, Bnd.loOk, Bnd.hiOk] <;> grind

theorem containsAny_eq (ms : List StrSel) (s : String) :
    StrSel.containsAny ms s = ms.any (fun m => m.contains s) := by
  induction ms with
  | nil => rfl
  | cons m ms ih => simp [StrSel.containsAny, ih]

mutual
/-- **`is_empty` is sound**: what it calls empty holds no string, so answering it without a cursor
    (and emptying a conjunction with it) loses nothing. -/
theorem isEmpty_contains : ∀ (t : StrSel), t.isEmpty = true → ∀ s, t.contains s = false
  | .set ss, h, s => by cases ss <;> simp_all [StrSel.isEmpty, StrSel.contains]
  | .window lo hi, h, s => emptyWindow_ok lo hi h s
  | .any ms, h, s => by
    simp only [StrSel.isEmpty] at h
    simp only [StrSel.contains]
    exact allEmpty_containsAny ms h s
theorem allEmpty_containsAny : ∀ (ms : List StrSel), StrSel.allEmpty ms = true → ∀ s,
    StrSel.containsAny ms s = false
  | [], _, _ => rfl
  | m :: ms, h, s => by
    simp only [StrSel.allEmpty, Bool.and_eq_true] at h
    simp only [StrSel.containsAny, isEmpty_contains m h.1 s, allEmpty_containsAny ms h.2 s, Bool.or_self]
end

/-- `StrSel::set` keeps exactly the strings given. -/
theorem ofSet_contains (ss : List String) (s : String) : (StrSel.ofSet ss).contains s = decide (s ∈ ss) := by
  simp [StrSel.ofSet, StrSel.contains, List.mem_eraseDups, List.mem_mergeSort]

/-- **`or_all` selects what any of its sets selects**: a union of string predicates on one attribute,
    whether it stays a set, becomes one member, or an `Any` of the flattened members. -/
theorem orAll_contains (sets : List StrSel) (s : String) :
    (StrSel.orAll sets).contains s = sets.any (fun t => t.contains s) := by
  unfold StrSel.orAll
  have hf : ∀ t ∈ sets, ((!t.isEmpty) = false) → t.contains s = false := by
    intro t _ h; exact isEmpty_contains t (by simpa using h) s
  have key : (sets.filter (fun t => !t.isEmpty)).any (fun t => t.contains s) = sets.any (fun t => t.contains s) := by
    induction sets with
    | nil => rfl
    | cons t ts ih =>
      by_cases he : t.isEmpty = true
      · simp [List.filter_cons, he, isEmpty_contains t he s, ih (fun u hu h => hf u (List.mem_cons_of_mem _ hu) h)]
      · have : t.isEmpty = false := by simpa using he
        simp [List.filter_cons, this, ih (fun u hu h => hf u (List.mem_cons_of_mem _ hu) h)]
  rw [← key]
  generalize sets.filter (fun t => !t.isEmpty) = l
  dsimp only
  split
  · rename_i hall
    rw [ofSet_contains]
    induction l with
    | nil => simp
    | cons t ts ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      cases t with
      | set ss =>
        have := ih hall.2
        simp only [List.flatMap_cons, List.mem_append, Bool.decide_or, List.any_cons, StrSel.contains, this]
      | window lo hi => simp at hall
      | any ms => simp at hall
  · have hmem : ∀ l : List StrSel, ((l.flatMap (fun t => match t with | .any inner => inner | o => [o])).any
        (fun m => m.contains s)) = l.any (fun t => t.contains s) := by
      intro l
      induction l with
      | nil => rfl
      | cons t ts ih =>
        cases t <;> simp [List.flatMap_cons, List.any_append, ih, StrSel.contains, containsAny_eq]
    rw [← hmem]
    generalize (l.flatMap (fun t => match t with | .any inner => inner | o => [o])) = members
    split
    · simp_all
    · simp [StrSel.contains, containsAny_eq]

/-! ## Bound lemmas -/

theorem joins_cover (hi lo : Bnd) (h : joins hi lo = true) (s : String) :
    hi.hiOk s = true ∨ lo.loOk s = true := by
  cases hi <;> cases lo <;> simp_all [joins, Bnd.hiOk, Bnd.loOk] <;> grind

theorem not_joins (hi lo : Bnd) (h : joins hi lo = false) (s : String)
    (h1 : hi.hiOk s = true) (h2 : lo.loOk s = true) : False := by
  cases hi <;> cases lo <;> simp_all [joins, Bnd.hiOk, Bnd.loOk] <;> grind

theorem loGt_trans (a b c : Bnd) : loGt a b = false → loGt b c = false → loGt a c = false := by
  cases a <;> cases b <;> cases c <;> simp [loGt] <;> grind

theorem loGt_asymm (a b : Bnd) : ¬ (loGt a b = true ∧ loGt b a = true) := by
  cases a <;> cases b <;> simp [loGt] <;> grind

/-! ## `merge_ranges` -/

/-- A string in a range. -/
def inR (r : Bnd × Bnd) (s : String) : Bool := r.1.loOk s && r.2.hiOk s
/-- A string in some range of the list. -/
def U (l : List (Bnd × Bnd)) (s : String) : Bool := l.any (fun r => inR r s)

theorem mergeStep_spec (out : List (Bnd × Bnd)) (r : Bnd × Bnd)
    (hd : ∀ h, out.head? = some h → loGt h.1 r.1 = false) (s : String) :
    U (mergeStep out r) s = (U out s || inR r s) := by
  cases out with
  | nil => simp [mergeStep, U]
  | cons h rest =>
    have hd' := hd h rfl
    by_cases hj : joins h.2 r.1 = true
    · have hc := joins_cover _ _ hj s
      have F1 := loGt_false h.1 r.1 hd' s
      have F2 := hiLt_true h.2 r.2
      have F3 := hiLt_false h.2 r.2
      simp only [mergeStep, hj, ite_true, U, List.any_cons, inR]
      cases hh : hiLt h.2 r.2
      · simp only [Bool.false_eq_true, ite_false]
        have := F3 hh s
        cases a1 : h.1.loOk s <;> cases a2 : h.2.hiOk s <;> cases a3 : r.1.loOk s <;> cases a4 : r.2.hiOk s <;>
          simp_all
      · simp only [ite_true]
        have := F2 hh s
        cases a1 : h.1.loOk s <;> cases a2 : h.2.hiOk s <;> cases a3 : r.1.loOk s <;> cases a4 : r.2.hiOk s <;>
          simp_all
    · simp only [Bool.not_eq_true] at hj
      simp [mergeStep, hj, U, List.any_cons, Bool.or_comm]

theorem mergeStep_head (out : List (Bnd × Bnd)) (r h : Bnd × Bnd) (hh : (mergeStep out r).head? = some h) :
    h = r ∨ ∃ h0, out.head? = some h0 ∧ h.1 = h0.1 := by
  cases out with
  | nil => simp [mergeStep] at hh; exact Or.inl hh.symm
  | cons h0 rest =>
    by_cases hj : joins h0.2 r.1 = true
    · simp only [mergeStep, hj, ite_true, List.head?_cons, Option.some.injEq] at hh
      subst hh; exact Or.inr ⟨h0, rfl, rfl⟩
    · simp only [Bool.not_eq_true] at hj
      simp only [mergeStep, hj, Bool.false_eq_true, ite_false, List.head?_cons, Option.some.injEq] at hh
      exact Or.inl hh.symm

theorem fold_spec : ∀ (l out : List (Bnd × Bnd)), l.Pairwise (fun a b => loGt a.1 b.1 = false) →
    (∀ h, out.head? = some h → ∀ r ∈ l, loGt h.1 r.1 = false) → ∀ s,
    U (l.foldl mergeStep out) s = (U out s || U l s)
  | [], out, _, _, s => by simp [U]
  | r :: rest, out, hp, hd, s => by
    rw [List.pairwise_cons] at hp
    simp only [List.foldl_cons]
    rw [fold_spec rest (mergeStep out r) hp.2 ?_ s,
      mergeStep_spec out r (fun h hh => hd h hh r List.mem_cons_self) s]
    · simp [U, List.any_cons, Bool.or_assoc]
    · intro h hh r' hr'
      rcases mergeStep_head out r h hh with rfl | ⟨h0, h0e, h1⟩
      · exact hp.1 r' hr'
      · rw [h1]; exact hd h0 h0e r' (List.mem_cons_of_mem _ hr')

/-- Sorted by `cmp_lo`, as `sort_by` leaves it. -/
theorem sorted_lo (rs : List (Bnd × Bnd)) :
    (rs.mergeSort (fun a b => !loGt a.1 b.1)).Pairwise (fun a b => loGt a.1 b.1 = false) := by
  have := List.pairwise_mergeSort (le := fun (a b : Bnd × Bnd) => !loGt a.1 b.1)
    (fun a b c h1 h2 => by
      simp only [Bool.not_eq_true'] at h1 h2 ⊢; exact loGt_trans _ _ _ h1 h2)
    (fun a b => by
      cases h1 : loGt a.1 b.1 <;> cases h2 : loGt b.1 a.1 <;> simp
      exact loGt_asymm _ _ ⟨h1, h2⟩) rs
  simpa using this

/-- **`merge_ranges` keeps exactly the strings in some range.** -/
theorem mergeRanges_spec (rs : List (Bnd × Bnd)) (s : String) : U (mergeRanges rs) s = U rs s := by
  unfold mergeRanges
  have h := fold_spec (rs.mergeSort (fun a b => !loGt a.1 b.1)) [] (sorted_lo rs) (by simp) s
  have hr : ∀ l : List (Bnd × Bnd), U l.reverse s = U l s := by
    intro l; simp [U, List.any_reverse]
  rw [hr, h]
  have : U (rs.mergeSort (fun a b => !loGt a.1 b.1)) s = U rs s := by
    cases h : U rs s
    · simp only [U, Bool.eq_false_iff, ne_eq, List.any_eq_true, not_exists, not_and] at h ⊢
      intro x hx; exact h x (List.mem_mergeSort.1 hx)
    · simp only [U, List.any_eq_true] at h ⊢
      obtain ⟨x, hx, hh⟩ := h; exact ⟨x, List.mem_mergeSort.2 hx, hh⟩
  rw [this]; simp [U]

/-- Ranges in order, each wholly before the next ones: no string is at or below an earlier range's end
    and at or above a later one's start. -/
def Ord2 : List (Bnd × Bnd) → Prop
  | [] => True
  | r :: rest => (∀ r' ∈ rest, ∀ s, r.2.hiOk s = true → r'.1.loOk s = true → False) ∧ Ord2 rest

/-- The same on the stack `merge_ranges` builds (head = last). -/
def StackOrd : List (Bnd × Bnd) → Prop
  | [] => True
  | h :: rest => (∀ e ∈ rest, ∀ s, e.2.hiOk s = true → h.1.loOk s = true → False) ∧ StackOrd rest

theorem mergeStep_ord (out : List (Bnd × Bnd)) (r : Bnd × Bnd) (ho : StackOrd out)
    (hd : ∀ h, out.head? = some h → loGt h.1 r.1 = false) : StackOrd (mergeStep out r) := by
  cases out with
  | nil => simp [mergeStep, StackOrd]
  | cons h rest =>
    by_cases hj : joins h.2 r.1 = true
    · simp only [mergeStep, hj, ite_true]
      exact ⟨ho.1, ho.2⟩
    · simp only [Bool.not_eq_true] at hj
      simp only [mergeStep, hj, Bool.false_eq_true, ite_false]
      refine ⟨?_, ho⟩
      intro e he s h1 h2
      rcases List.mem_cons.1 he with rfl | he
      · exact not_joins _ _ hj s h1 h2
      · exact ho.1 e he s h1 (loGt_false h.1 r.1 (hd h rfl) s h2)

theorem fold_ord : ∀ (l out : List (Bnd × Bnd)), l.Pairwise (fun a b => loGt a.1 b.1 = false) →
    (∀ h, out.head? = some h → ∀ r ∈ l, loGt h.1 r.1 = false) → StackOrd out →
    StackOrd (l.foldl mergeStep out)
  | [], out, _, _, ho => ho
  | r :: rest, out, hp, hd, ho => by
    rw [List.pairwise_cons] at hp
    simp only [List.foldl_cons]
    refine fold_ord rest (mergeStep out r) hp.2 ?_ (mergeStep_ord out r ho (fun h hh => hd h hh r List.mem_cons_self))
    intro h hh r' hr'
    rcases mergeStep_head out r h hh with rfl | ⟨h0, h0e, h1⟩
    · exact hp.1 r' hr'
    · rw [h1]; exact hd h0 h0e r' (List.mem_cons_of_mem _ hr')

theorem ord2_append_single : ∀ (l : List (Bnd × Bnd)) (h : Bnd × Bnd), Ord2 l →
    (∀ e ∈ l, ∀ s, e.2.hiOk s = true → h.1.loOk s = true → False) → Ord2 (l ++ [h])
  | [], h, _, _ => by simp [Ord2]
  | e :: l, h, ho, hb => by
    simp only [List.cons_append, Ord2]
    refine ⟨?_, ord2_append_single l h ho.2 (fun x hx => hb x (List.mem_cons_of_mem _ hx))⟩
    intro r' hr' s h1 h2
    rcases List.mem_append.1 hr' with hr' | hr'
    · exact ho.1 r' hr' s h1 h2
    · rw [List.mem_singleton.1 hr'] at h2; exact hb e List.mem_cons_self s h1 h2

theorem ord2_of_stack : ∀ (st : List (Bnd × Bnd)), StackOrd st → Ord2 st.reverse
  | [], _ => by simp [Ord2]
  | h :: rest, ho => by
    simp only [List.reverse_cons]
    exact ord2_append_single _ h (ord2_of_stack rest ho.2)
      (fun e he s h1 h2 => ho.1 e (List.mem_reverse.1 he) s h1 h2)

/-- **`merge_ranges` returns ranges in key order, each wholly before the next ones**, which is what
    `intersect_ranges` needs of its inputs. -/
theorem mergeRanges_ord (rs : List (Bnd × Bnd)) : Ord2 (mergeRanges rs) := by
  unfold mergeRanges
  exact ord2_of_stack _ (fold_ord _ [] (sorted_lo rs) (by simp) trivial)

/-! ## `ranges` -/

mutual
/-- **`ranges` selects exactly what the selection selects**: a cursor per range reads every selected
    string and no other. -/
theorem ranges_spec : ∀ (t : StrSel) (s : String), U t.ranges s = t.contains s
  | .set ss, s => by
    simp only [StrSel.ranges, StrSel.contains, U, inR, List.any_map, Function.comp_def, Bnd.loOk, Bnd.hiOk]
    cases h : decide (s ∈ ss)
    · simp only [decide_eq_false_iff_not] at h
      simp only [List.any_eq_false]; intro x hx
      have : x ≠ s := fun e => h (e ▸ hx)
      simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]; intro h1 h2; exact this (by grind)
    · simp only [decide_eq_true_eq] at h
      simp only [List.any_eq_true]; exact ⟨s, h, by simp [Std.le_refl]⟩
  | .window lo hi, s => by
    simp only [StrSel.ranges, StrSel.contains]
    by_cases he : emptyWindow lo hi = true
    · simp [he, U, emptyWindow_ok lo hi he s]
    · simp [he, U, inR]
  | .any ms, s => by
    simp only [StrSel.ranges, StrSel.contains]
    rw [mergeRanges_spec, rangesAny_spec ms s, containsAny_eq]
theorem rangesAny_spec : ∀ (ms : List StrSel) (s : String),
    U (StrSel.rangesAny ms) s = StrSel.containsAny ms s
  | [], s => by simp [StrSel.rangesAny, StrSel.containsAny, U]
  | m :: ms, s => by
    simp only [StrSel.rangesAny, StrSel.containsAny]
    have h1 := ranges_spec m s
    have h2 := rangesAny_spec ms s
    simp only [U, List.any_append] at h1 h2 ⊢
    rw [h1, h2]
end

theorem ranges_ord (t : StrSel) (h : ∀ ss, t ≠ .set ss) : Ord2 t.ranges := by
  cases t with
  | set ss => exact absurd rfl (h ss)
  | window lo hi => simp only [StrSel.ranges]; split <;> simp [Ord2]
  | any ms => exact mergeRanges_ord _

/-! ## `intersect_ranges` -/

theorem intersectRanges_spec : ∀ (n : Nat) (a b : List (Bnd × Bnd)), a.length + b.length ≤ n →
    Ord2 a → Ord2 b → ∀ s, U (intersectRanges a b) s = (U a s && U b s)
  | 0, a, b, hn, _, _, s => by
    have ha : a = [] := List.length_eq_zero_iff.1 (by omega)
    subst ha; simp [intersectRanges, U]
  | n + 1, a, b, hn, oa, ob, s => by
    cases a with
    | nil => simp [intersectRanges, U]
    | cons ahd as =>
      cases b with
      | nil => simp [intersectRanges, U]
      | cons bhd bs =>
        obtain ⟨alo, ahi⟩ := ahd
        obtain ⟨blo, bhi⟩ := bhd
        have win : U (if emptyWindow (alo.maxLo blo) (ahi.minHi bhi) then [] else [(alo.maxLo blo, ahi.minHi bhi)]) s
            = (inR (alo, ahi) s && inR (blo, bhi) s) := by
          by_cases he : emptyWindow (alo.maxLo blo) (ahi.minHi bhi) = true
          · simp only [he, ite_true, U, List.any_nil]
            have := emptyWindow_ok _ _ he s
            rw [maxLo_loOk, minHi_hiOk] at this
            simp only [inR]
            revert this
            cases alo.loOk s <;> cases ahi.hiOk s <;> cases blo.loOk s <;> cases bhi.hiOk s <;> simp
          · simp only [he, Bool.false_eq_true, ite_false, U, List.any_cons, List.any_nil, Bool.or_false, inR,
              maxLo_loOk, minHi_hiOk]
            cases alo.loOk s <;> cases ahi.hiOk s <;> cases blo.loOk s <;> cases bhi.hiOk s <;> simp
        -- no head of one side meets a later range of the other past its end
        have clash_b : ∀ r' ∈ bs, hiLt ahi bhi = true → inR (alo, ahi) s = true → inR r' s = false := by
          intro r' hr' hl ha
          simp only [inR, Bool.and_eq_true] at ha
          cases h2 : inR r' s
          · rfl
          · exfalso
            simp only [inR, Bool.and_eq_true] at h2
            exact ob.1 r' hr' s (hiLt_true _ _ hl s ha.2) h2.1
        have clash_a : ∀ r' ∈ as, hiLt bhi ahi = true → inR (blo, bhi) s = true → inR r' s = false := by
          intro r' hr' hl hb
          simp only [inR, Bool.and_eq_true] at hb
          cases h2 : inR r' s
          · rfl
          · exfalso
            simp only [inR, Bool.and_eq_true] at h2
            exact oa.1 r' hr' s (hiLt_true _ _ hl s hb.2) h2.1
        have uas : ∀ r', r' ∈ as → True := fun _ _ => trivial
        rw [intersectRanges]
        by_cases hl : hiLt ahi bhi = true
        · rw [if_pos hl]
          have hrec := intersectRanges_spec n as ((blo, bhi) :: bs) (by simp at hn ⊢; omega) oa.2 ob s
          simp only [U, List.any_append] at hrec win ⊢
          rw [win, hrec]
          have c := clash_b
          simp only [U, List.any_cons, Bool.and_eq_true] at c ⊢
          generalize inR (alo, ahi) s = A at *
          generalize inR (blo, bhi) s = B at *
          generalize as.any (fun r => inR r s) = AS at *
          have hbs : bs.any (fun r => inR r s) = true → A = true → False := by
            intro h h2
            obtain ⟨r', hr', hh⟩ := List.any_eq_true.1 h
            have := c r' hr' hl h2
            simp_all
          cases A <;> cases B <;> cases AS <;> cases hh : bs.any (fun r => inR r s) <;> simp_all
        · rw [if_neg hl]
          by_cases hl2 : hiLt bhi ahi = true
          · rw [if_pos hl2]
            have hrec := intersectRanges_spec n ((alo, ahi) :: as) bs (by simp at hn ⊢; omega) oa ob.2 s
            simp only [U, List.any_append] at hrec win ⊢
            rw [win, hrec]
            have c := clash_a
            simp only [U, List.any_cons, Bool.and_eq_true] at c ⊢
            generalize inR (alo, ahi) s = A at *
            generalize inR (blo, bhi) s = B at *
            generalize bs.any (fun r => inR r s) = BS at *
            have has : as.any (fun r => inR r s) = true → B = true → False := by
              intro h h2
              obtain ⟨r', hr', hh⟩ := List.any_eq_true.1 h
              have := c r' hr' hl2 h2
              simp_all
            cases A <;> cases B <;> cases BS <;> cases hh : as.any (fun r => inR r s) <;> simp_all
          · rw [if_neg hl2]
            have hrec := intersectRanges_spec n as bs (by simp at hn ⊢; omega) oa.2 ob.2 s
            simp only [U, List.any_append] at hrec win ⊢
            rw [win, hrec]
            have cb : ∀ r' ∈ bs, inR (alo, ahi) s = true → inR r' s = false := by
              intro r' hr' ha
              simp only [inR, Bool.and_eq_true] at ha
              cases h2 : inR r' s
              · rfl
              · exfalso
                simp only [inR, Bool.and_eq_true] at h2
                exact ob.1 r' hr' s (hiLt_false bhi ahi (by simpa using hl2) s ha.2) h2.1
            have ca : ∀ r' ∈ as, inR (blo, bhi) s = true → inR r' s = false := by
              intro r' hr' hb
              simp only [inR, Bool.and_eq_true] at hb
              cases h2 : inR r' s
              · rfl
              · exfalso
                simp only [inR, Bool.and_eq_true] at h2
                exact oa.1 r' hr' s (hiLt_false ahi bhi (by simpa using hl) s hb.2) h2.1
            simp only [U, List.any_cons, Bool.and_eq_true] at cb ca ⊢
            generalize inR (alo, ahi) s = A at *
            generalize inR (blo, bhi) s = B at *
            have hbs : bs.any (fun r => inR r s) = true → A = true → False := by
              intro h h2
              obtain ⟨r', hr', hh⟩ := List.any_eq_true.1 h
              have := cb r' hr' h2
              simp_all
            have has : as.any (fun r => inR r s) = true → B = true → False := by
              intro h h2
              obtain ⟨r', hr', hh⟩ := List.any_eq_true.1 h
              have := ca r' hr' h2
              simp_all
            cases A <;> cases B <;> cases hh1 : as.any (fun r => inR r s) <;> cases hh2 : bs.any (fun r => inR r s) <;> simp_all

theorem contains_ofWindows (ws : List (Bnd × Bnd)) (s : String) :
    (match ws with
      | [] => StrSel.none
      | [w] => StrSel.window w.1 w.2
      | ws => StrSel.any (ws.map (fun (w : Bnd × Bnd) => StrSel.window w.1 w.2))).contains s = U ws s := by
  match ws with
  | [] => simp [StrSel.none, StrSel.contains, U]
  | [w] => simp [StrSel.contains, U, inR]
  | w :: w' :: rest =>
    simp only [StrSel.contains, containsAny_eq, U, List.any_map, Function.comp_def, inR]

/-- **`StrSel::intersect` selects what both select** (a conjunction of string predicates): a set is
    filtered by the other side, two windows meet in one, and anything else is intersected as the
    disjoint ordered key ranges it selects. -/
theorem intersect_contains (a b : StrSel) (s : String) :
    (a.intersect b).contains s = (a.contains s && b.contains s) := by
  have gen : ∀ a b : StrSel, (∀ ss, a ≠ .set ss) → (∀ ss, b ≠ .set ss) →
      (match intersectRanges a.ranges b.ranges with
        | [] => StrSel.none
        | [w] => StrSel.window w.1 w.2
        | ws => StrSel.any (ws.map (fun (w : Bnd × Bnd) => StrSel.window w.1 w.2))).contains s = (a.contains s && b.contains s) := by
    intro a b ha hb
    rw [contains_ofWindows,
      intersectRanges_spec _ a.ranges b.ranges (Nat.le_refl _) (ranges_ord a ha) (ranges_ord b hb) s,
      ranges_spec, ranges_spec]
  cases a with
  | set ss =>
    simp only [StrSel.intersect, StrSel.contains, List.mem_filter]
    by_cases h : s ∈ ss <;> simp [h]
  | window alo ahi =>
    cases b with
    | set ss =>
      simp only [StrSel.intersect, StrSel.contains, List.mem_filter]
      by_cases h : s ∈ ss <;> simp [h, Bool.and_comm]
    | window blo bhi =>
      simp only [StrSel.intersect, StrSel.contains, maxLo_loOk, minHi_hiOk]
      cases alo.loOk s <;> cases ahi.hiOk s <;> cases blo.loOk s <;> cases bhi.hiOk s <;> rfl
    | any ms => exact gen (.window alo ahi) (.any ms) (by simp) (by simp)
  | any ms =>
    cases b with
    | set ss =>
      simp only [StrSel.intersect, StrSel.contains, List.mem_filter]
      by_cases h : s ∈ ss <;> simp [h, Bool.and_comm]
    | window blo bhi => exact gen (.any ms) (.window blo bhi) (by simp) (by simp)
    | any ms' => exact gen (.any ms) (.any ms') (by simp) (by simp)

end Tag
end NI
