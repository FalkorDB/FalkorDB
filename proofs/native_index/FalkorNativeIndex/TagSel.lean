import FalkorNativeIndex.Tag
import FalkorNativeIndex.Rows
import FalkorNativeIndex.StrSel
set_option linter.unusedSimpArgs false

/-!
# `Selection` with the tag kind (#3738, `range.rs`, `tag.rs`)

Since #3738 a `Selection::Scalars` carries a `Scalars { numeric: KeySet, tag: StrSel }`, one share per
kind, and a `ListsHolding` probe is a `ColumnKey` (a number's encoding or a string). This file models the
new `Selection` (`SelT`) and its builders, and proves two things about them:

* **The numeric share is the old `Selection`, exactly.** `lift` embeds the numeric-only `Selection`
  (`Numeric.lean`) into `SelT`; on numeric and `NULL` operands every builder returns the lifted old
  selection (`equalT_numeric`, `rangeT_numeric`, `listsHoldingT_numeric`), `matchesT` of a lifted
  selection is the old `matches` (`matchesT_lift`), and `lookupT` of a lifted selection is the old
  `lookupSel` (`lookupT_lift`). So every theorem about the numeric path (`lookupSel_fromEntries`,
  `range_agrees`, `equalToAny_agrees`, ...) still describes what the new code does for numbers.
* **The tag share is Cypher's string semantics.** `n.v = 's'` selects exactly the string `'s'`
  (`equalT_string_matches`); a string range exactly the strings in the window, in codepoint order
  (`rangeT_string_matches`; Lean's `String.<` is codepoint-lexicographic, which is Rust's byte order on
  UTF-8); bounds of two kinds select nothing (`rangeT_mixed`); `'s' IN n.v` exactly the lists holding
  `'s'` (`listsHoldingT_string_matches`); an `IN` list or a union of equalities is the union of its
  equalities (`equalToAnyT_matches`, `disjunctionT_matches`); a conjunction is the meet of its conjuncts
  (`andT_matches`, `conjunctionT_matches`); and a decline is exactly a value no kind holds
  (`equalT_none_iff`, `equalToAnyT_none_iff`).

`Value.list` in this project keeps only its elements' numeric keys, so a list's *string* elements are a
parameter `strs : Value → List String` (what `TagIndex::for_each_stored_key` emits as `TagArray` keys),
empty on a non-list (`StrsOk`). The string trees themselves (`StrTree`, `StrRanges`) are not modelled:
`lookupT` takes the tag kind's lookups as functions.
-/

namespace NI
namespace Tag

/-! ## `StrSel` (`tag.rs`): see StrSel.lean -/

/-! ## `Scalars` and `Selection` (`range.rs`) -/

-- RUST graph/src/index/falkordb/range.rs `Scalars::numeric` [PROVEN] TagSel Scalars ⟨ks, StrSel.none⟩ (= lift): matchesT_lift, equalT_numeric, rangeT_numeric; #2527 geo share empty: geoIn_empty
-- RUST graph/src/index/falkordb/range.rs `Scalars::tag` [PROVEN] TagSel Scalars ⟨KeySet.empty, t⟩: equalT_string_matches, rangeT_string_matches; #2527 geo share empty: geoIn_empty
-- RUST graph/src/index/falkordb/range.rs `Scalars::geo` [PROVEN] TagSel Scalars ⟨KeySet.empty, StrSel.none, ks⟩: equalT_point_matches, rangeT_point, withinT_matches
/-- `Scalars`: the numeric keys, the strings and (since #2527) the geo cells a scalar predicate selects. -/
structure Scalars where
  numeric : KeySet
  tag : StrSel
  geo : KeySet
deriving Repr

-- RUST graph/src/index/falkordb/range.rs `Scalars::none` [PROVEN] TagSel.Scalars.none (= SelT.empty share): empty_matches, tagIn_none; #2527 geo share KeySet.empty: geoIn_empty
/-- `Scalars::none`. -/
def Scalars.none : Scalars := ⟨.empty, StrSel.none, .empty⟩

-- RUST graph/src/index/falkordb/range.rs `Scalars::is_empty` [PROVEN] TagSel.Scalars.isEmpty: isEmpty_matches, isEmpty_contains; #2527 && geo == Empty: isEmpty_matches
/-- `Scalars::is_empty`. -/
def Scalars.isEmpty (sc : Scalars) : Bool := sc.numeric == .empty && sc.tag.isEmpty && sc.geo == .empty

-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::is_scalar_in` [PROVEN] TagSel.tagIn (a string the StrSel holds): tagIn_none, equalT_string_matches, rangeT_string_matches
/-- `TagIndex::is_scalar_in`: a string the selection holds. -/
def tagIn (t : StrSel) : Value → Bool
  | .string s => t.contains s
  | _ => false

-- RUST graph/src/index/falkordb/geo.rs `<GeoIndex as RangeKind>::is_scalar_in` [PROVEN] TagSel.geoIn: geoIn_cell, geoIn_ofKeys, geoIn_empty
/-- `GeoIndex::is_scalar_in` (`geo.rs`): a point whose Morton key the set holds (a `NaN` point has none). -/
def geoIn (ks : KeySet) : Value → Bool
  | .point (some k) => ks.contains k
  | _ => false

-- RUST graph/src/index/falkordb/range.rs `Scalars::contains` [PROVEN] TagSel.Scalars.contains (isScalarIn numeric || tagIn tag): matchesT_lift, isScalarIn_string, scalars_contains_not_list; #2527 || geoIn geo (GeoIndex::is_scalar_in): geoIn_ofKeys, geoIn_cell, matchesT_lift
/-- `Scalars::contains`. -/
def Scalars.contains (sc : Scalars) (v : Value) : Bool := isScalarIn sc.numeric v || tagIn sc.tag v || geoIn sc.geo v

-- RUST graph/src/index/falkordb/range.rs `Scalars::and` [PROVEN] TagSel.Scalars.and (kind by kind): andT_matches, keyset_and_contains, intersect_contains; #2527 geo shares intersected (KeySet.and): andT_matches, keyset_and_contains
/-- `Scalars::and`: kind by kind. -/
def Scalars.and (a b : Scalars) : Scalars := ⟨a.numeric.and b.numeric, a.tag.intersect b.tag, a.geo.and b.geo⟩

/-- `Selection` since #3738. -/
inductive SelT where
  | scalars (sc : Scalars)
  | listsHolding (first : ColumnKey) (rest : List ColumnKey)
deriving Repr

-- RUST graph/src/index/falkordb/range.rs `Selection::empty` [PROVEN] TagSel.SelT.empty: empty_matches; old Selection.empty: queryColumn_null_equal
/-- `Selection::empty`. -/
def SelT.empty : SelT := .scalars Scalars.none

-- RUST graph/src/index/falkordb/range.rs `Selection::is_empty` [PROVEN] TagSel.SelT.isEmpty (both shares empty): isEmpty_matches, isEmpty_contains
/-- `Selection::is_empty`. -/
def SelT.isEmpty : SelT → Bool
  | .scalars sc => sc.isEmpty
  | _ => false

-- RUST graph/src/index/falkordb/range.rs `is_held_by` [PROVEN] TagSel.isHeldBy (Encoded: isListHolding; Tag: a string element): isHeldBy_list, listsHoldingT_string_matches
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::is_list_holding` [PROVEN] TagSel.isHeldBy .tag (a string element of the list): isHeldBy_list, listsHoldingT_string_matches
/-- `is_held_by`: a list holding the element. `strs v` is the string elements of the list `v`. -/
def isHeldBy (strs : Value → List String) : ColumnKey → Value → Bool
  | .encoded k, v => isListHolding k v
  | .tag s, v => decide (s ∈ strs v)

-- RUST graph/src/index/falkordb/range.rs `Selection::matches` [PROVEN] TagSel.SelT.matches: matchesT_lift (= old Selection.matches on numbers: lookupSel_fromEntries, selection_and_matches), andT_matches
/-- `Selection::matches`. -/
def SelT.matches (strs : Value → List String) : SelT → Value → Bool
  | .scalars sc, v => sc.contains v
  | .listsHolding f r, v => (f :: r).all (fun e => isHeldBy strs e v)

/-- What `strs` must be: a non-list has no string elements. -/
def StrsOk (strs : Value → List String) : Prop := ∀ v, (∃ es, v = .list es) ∨ strs v = []

/-- The numeric-only `Selection` (`Numeric.lean`) as a `SelT`: no string share. -/
def lift : Selection → SelT
  | .scalars ks => .scalars ⟨ks, StrSel.none, .empty⟩
  | .listsHolding f r => .listsHolding (.encoded f) (r.map .encoded)

/-- `Kind::of` returns `Tag` for a string. -/
def isStr : Value → Bool
  | .string _ => true
  | _ => false

/-- `Kind::of` returns `Geo` for a point (#2527). -/
def isPt : Value → Bool
  | .point _ => true
  | _ => false

-- RUST graph/src/index/falkordb/range.rs `Selection::equal` [PROVEN] TagSel.equalT: equalT_numeric (= old Selection.equal: equal_numeric, point_agrees), equalT_null, equalT_none_iff, equalT_string_matches; #2527 a point: its Morton cell in the geo share (NaN -> empty): equalT_point_matches, equalT_point_nan
/-- `Selection::equal`. A point selects its grid cell (#2527), a superset of the equal points that the
    retained Filter narrows; a `NaN` point selects nothing. -/
def equalT (v : Value) : Option SelT :=
  match v with
  | .string s => some (.scalars ⟨.empty, .set [s], .empty⟩)
  | .point k => some (.scalars ⟨.empty, StrSel.none, k.elim .empty .point⟩)
  | _ => if isNumericKind v then some (.scalars ⟨pointKeys v, StrSel.none, .empty⟩)
         else if v == .null then some SelT.empty else Option.none

-- RUST graph/src/index/falkordb/range.rs `EqualValues::push` [PROVEN] TagSel.pushEq (numbers by key, strings by value, a decline at a value no kind holds): pushEq_spec, pushEq_none_iff; #2527 points by Morton key (third accumulator): pushEq_spec, pushEq_none_iff
/-- `EqualValues::push`: the numeric keys, the strings and the geo cells, or a decline at a value no
    kind holds. -/
def pushEq : List Value → List Nat × List String × List Nat → Option (List Nat × List String × List Nat)
  | [], acc => some acc
  | v :: vs, (ks, ss, cs) =>
    match v with
    | .string s => pushEq vs (ks, ss ++ [s], cs)
    | .point k => pushEq vs (ks, ss, cs ++ k.toList)
    | _ => if isNumericKind v then pushEq vs (ks ++ (encodeNumeric v).toList, ss, cs)
           else if v == .null then pushEq vs (ks, ss, cs) else Option.none

-- RUST graph/src/index/falkordb/range.rs `EqualValues::selection` [PROVEN] TagSel.eqSel (KeySet.ofKeys, StrSel.set): eqSel_nil_matches, pushEq_spec, equalToAnyT_matches; #2527 geo share KeySet.ofKeys: eqSel_nil_matches, geoIn_ofKeys
/-- `EqualValues::selection` (`StrSel::set` sorts and dedups; membership is what it keeps). -/
def eqSel (acc : List Nat × List String × List Nat) : SelT :=
  .scalars ⟨KeySet.ofKeys acc.1, .set acc.2.1, KeySet.ofKeys acc.2.2⟩

-- RUST graph/src/index/falkordb/range.rs `Selection::equal_to_any` [PROVEN] TagSel.equalToAnyT: equalToAnyT_matches (union of the equalities), equalToAnyT_none_iff (a value no kind holds declines the list)
/-- `Selection::equal_to_any`. -/
def equalToAnyT (values : List Value) : Option SelT := (pushEq values ([], [], [])).map eqSel

/-- The string of a bound (`as_str`). -/
def strOf : Option Value → Option String
  | some (.string s) => some s
  | _ => Option.none

-- RUST graph/src/index/falkordb/range.rs `Selection::range` [PROVEN] TagSel.rangeT: rangeT_numeric (= old Selection.range: range_agrees, queryColumn_range_served), rangeT_string_matches, rangeT_mixed; #2527 point bounds: the whole grid in the geo share: rangeT_point, rangeT_point_mixed; rangeT_numeric (no point bound)
-- RUST graph/src/index/falkordb/range.rs `Kind::same` [PROVEN] TagSel.rangeT (bounds of two kinds answer empty): rangeT_mixed, rangeT_numeric; #2527 a point bound with a number or string bound answers empty: rangeT_point_mixed
/-- `Selection::range`: a bound no kind holds declines; a `NULL` bound, or bounds of two kinds, answer
    empty; string bounds a window of the tag kind; point bounds every point (#2527: the Morton key does
    not follow the point order, and the retained Filter narrows); else the numeric window. -/
def rangeT (mn mx : Option Value) (incMin incMax : Bool) : Option SelT :=
  let bounds := mn.toList ++ mx.toList
  if bounds.any (fun b => !isNumericKind b && !isStr b && !isPt b && b != Value.null) then Option.none
  else if bounds.any (fun b => b == Value.null) then some SelT.empty
  else if (bounds.any isNumericKind && bounds.any isStr) || (bounds.any isNumericKind && bounds.any isPt) ||
      (bounds.any isStr && bounds.any isPt) then some SelT.empty
  else if bounds.any isStr then
    some (.scalars ⟨.empty, StrSel.ofBounds (strOf mn) (strOf mx) incMin incMax, .empty⟩)
  else if bounds.any isPt then some (.scalars ⟨.empty, StrSel.none, .range 0 (W - 1)⟩)
  else some (.scalars ⟨rangeKeys mn mx incMin incMax, StrSel.none, .empty⟩)

-- RUST graph/src/index/falkordb/range.rs `Selection::lists_holding` [PROVEN] TagSel.listsHoldingT: listsHoldingT_numeric (= old listsHoldingOf: lookupSel_fromEntries), listsHoldingT_string_matches, listsHoldingT_none; #2527 no point is held in a list: listsHoldingT_point
/-- `Selection::lists_holding`. -/
def listsHoldingT (v : Value) : Option SelT :=
  match v with
  | .string s => some (.listsHolding (.tag s) [])
  | _ => if isNumericKind v then
           some ((encodeNumeric v).elim SelT.empty (fun k => .listsHolding (.encoded k) []))
         else Option.none

/-- The loop of `Selection::disjunction`. -/
def disjGoT : List IndexQuery → List Nat × List String × List Nat → Option (List Nat × List String × List Nat)
  | [], acc => some acc
  | m :: ms, acc =>
    match disjMemberValues m with
    | Option.none => Option.none
    | some vs => (pushEq vs acc).bind (disjGoT ms)

/-- `Selection::disjunction`. -/
def disjunctionT (members : List IndexQuery) : Option SelT :=
  if !onOneAttribute members then Option.none else (disjGoT members ([], [], [])).map eqSel

-- RUST graph/src/index/falkordb/range.rs `Selection::and` [PROVEN] TagSel.SelT.and: andT_matches (what both select, kind by kind; a scalar and a list selection select nothing together)
/-- `Selection::and`. -/
def SelT.and : SelT → SelT → SelT
  | .scalars a, .scalars b => .scalars (a.and b)
  | .listsHolding f r, .listsHolding f' r' => .listsHolding f (r ++ [f'] ++ r')
  | _, _ => SelT.empty

/-- `cover_of` (`geo.rs`): the Morton windows covering the bounding box of the disk of `radius` metres
    around the point `centre`. Float geodesy over coordinates the model does not keep (`Value.point` holds
    only the key): left abstract, so no theorem depends on which cells it returns. -/
opaque coverOf : Value → Value → List (Nat × Nat)

-- RUST graph/src/index/falkordb/range.rs `Selection::within` [PROVEN] TagSel.withinT (point centre: the cover windows in the geo share; NULL centre or radius: empty; else declined; the cover is the abstract coverOf): withinT_matches, withinT_null, withinT_not_point | NOTE: the full copy; the pipeline theorems (queryColumn_*, ScanFilter, combine_*, equalCandidates, *FilteredScan_agrees) do NOT use it, they use the numeric Selection.of (Scope.lean)
/-- `Selection::within` (#2527): a `NULL` centre or radius, or a radius that is not a number, selects
    nothing; a centre that is not a point declines; else the cells of the cover (`KeySet::of_windows`). -/
def withinT (centre radius : Value) : Option SelT :=
  if centre == .null || radius == .null then some SelT.empty
  else match centre with
    | .point _ => match radius with
      | .int _ | .float _ => some (.scalars ⟨.empty, StrSel.none, KeySet.ofWindows (coverOf centre radius)⟩)
      | _ => some SelT.empty
    | _ => Option.none

/-- `Selection::of` on a leaf. -/
def ofLeafT : IndexQuery → Option SelT
  | .equal _ v => equalT v
  | .range _ mn mx a b => rangeT mn mx a b
  | .inList _ (some items) => if items.isEmpty then Option.none else equalToAnyT items
  | .inList _ Option.none => Option.none
  | .arrayContains _ v => listsHoldingT v
  | .point _ c r => withinT c r
  | .or _ => Option.none
  | .and _ => Option.none

/-- `Selection::of` on a conjunct. -/
def ofAtomT : IndexQuery → Option SelT
  | .or ms => (atoms (.or ms)).bind disjunctionT
  | .and _ => Option.none
  | q => ofLeafT q

/-- `Selection::conjunction`. -/
def conjunctionT (cs : List IndexQuery) : Option SelT :=
  if !onOneAttribute cs then Option.none
  else
    let sels := cs.map ofAtomT
    if sels.any (fun s => match s with | some s => s.isEmpty | Option.none => false) then some SelT.empty
    else
      match sels.mapM (fun s => s) with
      | Option.none => Option.none
      | some [] => Option.none
      | some (s :: ss) => some (ss.foldl SelT.and s)

/-- `Selection::of`. -/
def ofT (q : IndexQuery) : Option SelT :=
  match q with
  | .or _ => (atoms q).bind disjunctionT
  | .and _ => (atoms q).bind conjunctionT
  | _ => ofLeafT q

/-! ## The numeric share is the old `Selection` -/

theorem isScalarIn_empty (v : Value) : isScalarIn .empty v = false := by
  rw [isScalarIn_eq, KeySet.matchesValue]; cases encodeNumeric v <;> rfl

theorem tagIn_none (v : Value) : tagIn StrSel.none v = false := by
  cases v <;> simp [tagIn, StrSel.none, StrSel.contains]

theorem geoIn_empty (v : Value) : geoIn .empty v = false := by
  cases v with
  | point k => cases k <;> rfl
  | _ => rfl

/-- **A lifted selection matches what the old one did.** -/
theorem matchesT_lift (strs : Value → List String) (sel : Selection) (v : Value) :
    (lift sel).matches strs v = sel.matches v := by
  cases sel with
  | scalars ks => simp [lift, SelT.matches, Scalars.contains, tagIn_none, geoIn_empty, Selection.matches]
  | listsHolding f r =>
    simp only [lift, SelT.matches, Selection.matches, List.all_cons, List.all_map]
    rfl

theorem equalT_numeric (v : Value) (h : isNumericKind v = true) : equalT v = (Selection.equal v).map lift := by
  cases v <;> simp_all [equalT, Selection.equal, isNumericKind, lift, StrSel.none]

theorem equalT_null : equalT .null = some SelT.empty := rfl

/-- **`Equal` declines exactly at a value no kind holds** (neither a number nor a string nor `NULL`). -/
theorem equalT_none_iff (v : Value) : equalT v = Option.none ↔ indexable v = false ∧ v ≠ .null := by
  cases v <;> simp [equalT, indexable, isNumericKind]

theorem listsHoldingT_numeric (v : Value) (h : isNumericKind v = true) :
    listsHoldingT v = (Selection.listsHoldingOf v).map lift := by
  cases v <;> simp_all [listsHoldingT, Selection.listsHoldingOf, isNumericKind] <;>
    (cases encodeNumeric _ <;> rfl)

/-- A probe that is neither a number nor a string (`NULL` included) declines, as before. -/
theorem listsHoldingT_none (v : Value) (h : indexable v = false) : listsHoldingT v = Option.none := by
  cases v <;> simp_all [listsHoldingT, indexable, isNumericKind]

/-- **On bounds that are neither strings nor points, `range` is the old numeric `range`.** -/
theorem rangeT_numeric (mn mx : Option Value) (a b : Bool)
    (h : ∀ x ∈ mn.toList ++ mx.toList, isStr x = false) (hpt : ∀ x ∈ mn.toList ++ mx.toList, isPt x = false) :
    rangeT mn mx a b = (Selection.range mn mx a b).map lift := by
  have hs : (mn.toList ++ mx.toList).any isStr = false := by
    simp only [List.any_eq_false]; intro x hx; simp [h x hx]
  have hp : (mn.toList ++ mx.toList).any isPt = false := by
    simp only [List.any_eq_false]; intro x hx; simp [hpt x hx]
  have hL : ∀ L : List Value, (∀ x ∈ L, isStr x = false) → (∀ x ∈ L, isPt x = false) →
      L.any (fun b => !isNumericKind b && !isStr b && !isPt b && b != Value.null) =
      L.any (fun b => !isNumericKind b && b != Value.null) := by
    intro L
    induction L with
    | nil => intro _ _; rfl
    | cons x xs ih =>
      intro hx hx2
      simp only [List.any_cons]
      rw [ih (fun y hy => hx y (List.mem_cons_of_mem _ hy)) (fun y hy => hx2 y (List.mem_cons_of_mem _ hy)),
        hx x List.mem_cons_self, hx2 x List.mem_cons_self]
      simp
  have he' := hL _ h hpt
  unfold rangeT Selection.range
  dsimp only
  rw [he', hs, hp]
  simp only [Bool.and_false, Bool.false_eq_true, ite_false]
  split
  · rfl
  · split
    · rfl
    · simp [lift, StrSel.none]

/-- A `SelT` that `is_empty` says is empty matches nothing. -/
theorem isEmpty_matches (strs : Value → List String) (sel : SelT) (h : sel.isEmpty = true) (v : Value) :
    sel.matches strs v = false := by
  cases sel with
  | listsHolding => simp [SelT.isEmpty] at h
  | scalars sc =>
    obtain ⟨n, t, g⟩ := sc
    simp only [SelT.isEmpty, Scalars.isEmpty, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, ht⟩, rfl⟩ := h
    have h1 : isScalarIn .empty v = false := isScalarIn_empty v
    have h2 : tagIn t v = false := by cases v <;> simp [tagIn, isEmpty_contains t ht]
    simp [SelT.matches, Scalars.contains, h1, h2, geoIn_empty]

theorem empty_matches (strs : Value → List String) (v : Value) : SelT.empty.matches strs v = false :=
  isEmpty_matches strs _ (by decide) v

/-! ## The tag share is string semantics -/

/-- **`n.v = 's'` selects exactly the string `'s'`.** -/
theorem equalT_string_matches (strs : Value → List String) (s : String) (v : Value) :
    ∃ sel, equalT (.string s) = some sel ∧ (sel.matches strs v = true ↔ v = .string s) := by
  refine ⟨_, rfl, ?_⟩
  cases v <;> simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn, StrSel.contains, geoIn_empty]

/-- A string in a window with these ends. -/
def inWindow (mn mx : Option String) (incMin incMax : Bool) (s : String) : Prop :=
  (∀ b, mn = some b → if incMin then b ≤ s else b < s) ∧ (∀ b, mx = some b → if incMax then s ≤ b else s < b)

/-- **A range with string bounds selects exactly the strings between them** (and no number). -/
theorem rangeT_string_matches (strs : Value → List String) (mn mx : Option String) (a b : Bool)
    (hsome : mn.isSome ∨ mx.isSome) (v : Value) :
    ∃ sel, rangeT (mn.map .string) (mx.map .string) a b = some sel ∧
      (sel.matches strs v = true ↔ ∃ s, v = .string s ∧ inWindow mn mx a b s) := by
  have hstr : ∀ x ∈ (mn.map Value.string).toList ++ (mx.map Value.string).toList, ∃ s, x = .string s := by
    intro x hx
    cases mn <;> cases mx <;> simp at hx <;>
      first | exact ⟨_, hx⟩ | (rcases hx with hx | hx <;> exact ⟨_, hx⟩)
  have h1 : ((mn.map Value.string).toList ++ (mx.map Value.string).toList).any
      (fun b => !isNumericKind b && !isStr b && !isPt b && b != Value.null) = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨s, rfl⟩ := hstr x hx; simp [isStr]
  have h5 : ((mn.map Value.string).toList ++ (mx.map Value.string).toList).any isPt = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨s, rfl⟩ := hstr x hx; simp [isPt]
  have h2 : ((mn.map Value.string).toList ++ (mx.map Value.string).toList).any (fun b => b == Value.null) = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨s, rfl⟩ := hstr x hx; simp
  have h3 : ((mn.map Value.string).toList ++ (mx.map Value.string).toList).any isNumericKind = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨s, rfl⟩ := hstr x hx; simp [isNumericKind]
  have h4 : ((mn.map Value.string).toList ++ (mx.map Value.string).toList).any isStr = true := by
    cases mn <;> cases mx <;> simp_all [isStr]
  refine ⟨_, by simp only [rangeT, h1, h2, h3, h4, h5]; rfl, ?_⟩
  have hso : ∀ o : Option String, strOf (o.map Value.string) = o := by intro o; cases o <;> rfl
  simp only [hso]
  cases v with
  | string s =>
    simp only [SelT.matches, Scalars.contains, isScalarIn_eq, KeySet.matchesValue, encodeNumeric,
      Option.any_none, Bool.false_or, tagIn, StrSel.ofBounds, StrSel.contains, Value.string.injEq,
      exists_eq_left', inWindow, Bool.and_eq_true, geoIn, Bool.or_false]
    constructor
    · rintro ⟨hl, hh⟩
      refine ⟨fun b' hb => ?_, fun b' hb => ?_⟩
      · subst hb; cases a <;> simpa [Bnd.loOk] using hl
      · subst hb; cases b <;> simpa [Bnd.hiOk] using hh
    · rintro ⟨hl, hh⟩
      refine ⟨?_, ?_⟩
      · cases mn with
        | none => rfl
        | some m => have := hl m rfl; cases a <;> simpa [Bnd.loOk] using this
      · cases mx with
        | none => rfl
        | some m => have := hh m rfl; cases b <;> simpa [Bnd.hiOk] using this
  | _ => simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn, geoIn_empty]

/-- **Bounds of two kinds select nothing** (`n.v >= 1 AND n.v < 'z'`: Cypher orders a number only
    with numbers and a string only with strings). -/
theorem rangeT_mixed (x : Value) (s : String) (hx : isNumericKind x = true) (a b : Bool) :
    rangeT (some x) (some (.string s)) a b = some SelT.empty ∧
    rangeT (some (.string s)) (some x) a b = some SelT.empty := by
  cases x <;> simp_all [rangeT, isNumericKind, isStr]

/-- **`'s' IN n.v` selects exactly the lists holding `'s'`.** -/
theorem listsHoldingT_string_matches (strs : Value → List String) (s : String) (v : Value) :
    ∃ sel, listsHoldingT (.string s) = some sel ∧ (sel.matches strs v = true ↔ s ∈ strs v) := by
  refine ⟨_, rfl, ?_⟩
  simp [SelT.matches, isHeldBy]

/-! ## Unions and conjunctions -/

/-- What `n.v = b` selects for a value `b`, as `equal` builds it (nothing for a decline). -/
def eqMatches (strs : Value → List String) (b v : Value) : Bool := (equalT b).any (fun s => s.matches strs v)

theorem beq_dec_comm (a b : Nat) : (a == b) = decide (b = a) := by
  by_cases h : a = b
  · subst h; simp
  · simp [h, Ne.symm h]

theorem geoIn_ofKeys (l : List Nat) (v : Value) :
    geoIn (KeySet.ofKeys l) v = (match v with | .point (some k) => decide (k ∈ l) | _ => false) := by
  cases v with
  | point k => cases k <;> simp [geoIn, ofKeys_contains]
  | _ => rfl

theorem geoIn_cell (c : Option Nat) (v : Value) :
    geoIn (c.elim .empty KeySet.point) v = (match v with | .point (some k) => decide (k ∈ c.toList) | _ => false) := by
  cases v with
  | point k => cases k <;> cases c <;> simp [geoIn, Option.elim, KeySet.contains, beq_dec_comm]
  | _ => cases c <;> rfl

theorem pushEq_spec (strs : Value → List String) : ∀ (vs : List Value) (acc acc' : List Nat × List String × List Nat),
    pushEq vs acc = some acc' → ∀ v,
      (eqSel acc').matches strs v = ((eqSel acc).matches strs v || vs.any (fun b => eqMatches strs b v))
  | [], acc, acc', h, v => by simp [pushEq] at h; subst h; simp
  | b :: vs, (ks, ss, cs), acc', h, v => by
    have key : ∀ ks' ss' cs', pushEq vs (ks', ss', cs') = some acc' →
        (eqSel (ks', ss', cs')).matches strs v = ((eqSel (ks, ss, cs)).matches strs v || eqMatches strs b v) →
        (eqSel acc').matches strs v =
          ((eqSel (ks, ss, cs)).matches strs v || (b :: vs).any (fun b => eqMatches strs b v)) := by
      intro ks' ss' cs' hp he
      rw [pushEq_spec strs vs _ _ hp v, he, List.any_cons, Bool.or_assoc]
    have hsc : ∀ (n : KeySet) (t : StrSel) (g : KeySet), (SelT.scalars ⟨n, t, g⟩).matches strs v =
        (isScalarIn n v || tagIn t v || geoIn g v) := by
      intro n t g; rfl
    cases b with
    | string s =>
      apply key ks (ss ++ [s]) cs (by simpa [pushEq] using h)
      simp only [eqSel, hsc, eqMatches, equalT, Option.any_some]
      cases v with
      | point k => cases k <;> simp [tagIn, isScalarIn_empty, geoIn_empty, geoIn, KeySet.contains]
      | _ => simp [tagIn, StrSel.contains, isScalarIn_empty, geoIn_empty, geoIn, Bool.or_assoc]
    | point c =>
      apply key ks ss (cs ++ c.toList) (by simpa [pushEq] using h)
      simp only [eqSel, hsc, eqMatches, equalT, Option.any_some, geoIn_ofKeys, geoIn_cell]
      cases v with
      | point k =>
        cases k with
        | none => simp [isScalarIn_empty, tagIn]
        | some k =>
          simp only [List.mem_append, isScalarIn_empty, tagIn_none, Bool.false_or, Bool.or_false]
          by_cases h1 : k ∈ cs <;> by_cases h2 : k ∈ c.toList <;> simp [h1, h2]
      | _ => simp [isScalarIn_empty, tagIn_none]
    | null =>
      apply key ks ss cs (by simpa [pushEq, isNumericKind] using h)
      simp [eqMatches, equalT, isNumericKind, empty_matches]
    | int i | float x | bool c =>
      apply key (ks ++ (encodeNumeric _).toList) ss cs (by simpa [pushEq, isNumericKind] using h)
      simp only [eqSel, hsc, eqMatches, equalT, isNumericKind, ite_true, Option.any_some]
      simp only [isScalarIn_eq, KeySet.matchesValue, tagIn_none, geoIn_empty, Bool.or_false]
      cases hv : encodeNumeric v with
      | none => simp
      | some k =>
        simp only [Option.any_some, ofKeys_contains, List.mem_append, pointKeys]
        cases encodeNumeric _ <;> simp [KeySet.contains] <;>
          (cases decide (k ∈ ks) <;> cases tagIn (StrSel.set ss) v <;> cases geoIn (KeySet.ofKeys cs) v <;>
            simp [beq_dec_comm])
    | _ => simp [pushEq, isNumericKind] at h

theorem pushEq_none_iff : ∀ (vs : List Value) (acc : List Nat × List String × List Nat),
    pushEq vs acc = Option.none ↔ ∃ b ∈ vs, equalT b = Option.none
  | [], acc => by simp [pushEq]
  | b :: vs, (ks, ss, cs) => by
    cases b <;> simp [pushEq, isNumericKind, equalT, pushEq_none_iff vs]

theorem eqSel_nil_matches (strs : Value → List String) (v : Value) : (eqSel ([], [], [])).matches strs v = false := by
  have : isScalarIn (KeySet.ofKeys []) v = false := by
    simp [isScalarIn_eq, KeySet.matchesValue]; cases encodeNumeric v <;> simp [ofKeys_contains]
  have hg : geoIn (KeySet.ofKeys []) v = false := by
    rw [geoIn_ofKeys]; cases v with
    | point k => cases k <;> simp
    | _ => rfl
  simp [eqSel, SelT.matches, Scalars.contains, this, hg, tagIn]; cases v <;> simp [tagIn, StrSel.contains]

/-- **`n.v IN [b, ...]` selects what `n.v = b OR ...` does: numbers by key, strings by value** — and
    declines exactly when some member is a value no kind holds. -/
theorem equalToAnyT_matches (strs : Value → List String) (items : List Value) (sel : SelT)
    (h : equalToAnyT items = some sel) (v : Value) :
    sel.matches strs v = items.any (fun b => eqMatches strs b v) := by
  unfold equalToAnyT at h
  cases hp : pushEq items ([], [], []) with
  | none => simp [hp] at h
  | some acc =>
    simp [hp] at h; subst h
    rw [pushEq_spec strs items _ _ hp v, eqSel_nil_matches, Bool.false_or]

theorem equalToAnyT_none_iff (items : List Value) :
    equalToAnyT items = Option.none ↔ ∃ b ∈ items, indexable b = false ∧ b ≠ .null := by
  simp only [equalToAnyT, Option.map_eq_none_iff, pushEq_none_iff, equalT_none_iff]

/-- The values a union's members name. -/
def memberValuesT : List IndexQuery → List Value
  | [] => []
  | m :: ms => (disjMemberValues m).getD [] ++ memberValuesT ms

theorem disjGoT_spec (strs : Value → List String) : ∀ (ms : List IndexQuery) (acc acc' : List Nat × List String × List Nat),
    disjGoT ms acc = some acc' → ∀ v,
      (eqSel acc').matches strs v = ((eqSel acc).matches strs v || (memberValuesT ms).any (fun b => eqMatches strs b v))
  | [], acc, acc', h, v => by simp [disjGoT] at h; subst h; simp [memberValuesT]
  | m :: ms, acc, acc', h, v => by
    simp only [disjGoT] at h
    cases hm : disjMemberValues m with
    | none => simp [hm] at h
    | some vs =>
      simp only [hm, Option.bind_eq_some_iff] at h
      obtain ⟨mid, hp, hg⟩ := h
      rw [disjGoT_spec strs ms mid acc' hg v, pushEq_spec strs vs acc mid hp v]
      simp [memberValuesT, hm, List.any_append, Bool.or_assoc]

/-- **A union of `=`s and `IN` lists on one attribute selects the union of its equalities**, strings
    included (`n.v = 1 OR n.v = 'a'` reads both kinds). -/
theorem disjunctionT_matches (strs : Value → List String) (ms : List IndexQuery) (sel : SelT)
    (h : disjunctionT ms = some sel) (v : Value) :
    onOneAttribute ms = true ∧ sel.matches strs v = (memberValuesT ms).any (fun b => eqMatches strs b v) := by
  unfold disjunctionT at h
  by_cases ho : onOneAttribute ms = true
  · simp only [ho, Bool.not_true, Bool.false_eq_true, ite_false] at h
    cases hg : disjGoT ms ([], [], []) with
    | none => simp [hg] at h
    | some acc =>
      simp [hg] at h; subst h
      exact ⟨ho, by rw [disjGoT_spec strs ms _ _ hg v, eqSel_nil_matches, Bool.false_or]⟩
  · simp [ho] at h

/-- `isScalarIn` holds only for a non-list, non-string value. -/
theorem isScalarIn_string (ks : KeySet) (s : String) : isScalarIn ks (.string s) = false := by
  simp [isScalarIn_eq, KeySet.matchesValue, encodeNumeric]

theorem isScalarIn_list (ks : KeySet) (es : List (Option Nat)) : isScalarIn ks (.list es) = false := by
  simp [isScalarIn_eq, KeySet.matchesValue, encodeNumeric]

theorem isHeldBy_list (strs : Value → List String) (hs : StrsOk strs) (e : ColumnKey) (v : Value)
    (h : isHeldBy strs e v = true) : ∃ es, v = .list es := by
  cases e with
  | encoded k =>
    rw [isHeldBy, isListHolding_iff] at h
    cases v <;> simp [arrayKeys] at h ⊢
  | tag s =>
    rcases hs v with hv | hv
    · exact hv
    · simp [isHeldBy, hv] at h

theorem scalars_contains_not_list (sc : Scalars) (es : List (Option Nat)) : sc.contains (.list es) = false := by
  simp [Scalars.contains, isScalarIn_list, tagIn, geoIn]

/-- **`Selection::and` selects what both select** — kind by kind on scalars (a number is never a
    string), and nothing for a scalar and a list selection. -/
theorem andT_matches (strs : Value → List String) (hs : StrsOk strs) (a b : SelT) (v : Value) :
    (a.and b).matches strs v = (a.matches strs v && b.matches strs v) := by
  cases a with
  | scalars sa =>
    cases b with
    | scalars sb =>
      simp only [SelT.and, SelT.matches, Scalars.contains, Scalars.and]
      have hk : isScalarIn (sa.numeric.and sb.numeric) v = (isScalarIn sa.numeric v && isScalarIn sb.numeric v) := by
        have := selection_and_matches (.scalars sa.numeric) (.scalars sb.numeric) v
        simpa [Selection.and, Selection.matches] using this
      rw [hk]
      cases v with
      | string s =>
        simp only [isScalarIn_string, tagIn, intersect_contains, geoIn]; simp
      | point k =>
        cases k with
        | none => simp [tagIn, geoIn]
        | some k =>
          have hp : isScalarIn sa.numeric (.point (some k)) = false := by
            simp [isScalarIn_eq, KeySet.matchesValue, encodeNumeric]
          have hq : isScalarIn sb.numeric (.point (some k)) = false := by
            simp [isScalarIn_eq, KeySet.matchesValue, encodeNumeric]
          simp [tagIn, geoIn, hp, hq, keyset_and_contains]
      | _ => simp [tagIn, geoIn]
    | listsHolding f r =>
      simp only [SelT.and, empty_matches]
      cases hm : (SelT.listsHolding f r).matches strs v
      · simp
      · have : isHeldBy strs f v = true := by simp [SelT.matches] at hm; exact hm.1
        obtain ⟨es, rfl⟩ := isHeldBy_list strs hs f v this
        simp [SelT.matches, scalars_contains_not_list]
  | listsHolding f r =>
    cases b with
    | scalars sb =>
      simp only [SelT.and, empty_matches]
      cases hm : (SelT.listsHolding f r).matches strs v
      · simp
      · have : isHeldBy strs f v = true := by simp [SelT.matches] at hm; exact hm.1
        obtain ⟨es, rfl⟩ := isHeldBy_list strs hs f v this
        simp [SelT.matches, scalars_contains_not_list]
    | listsHolding f' r' =>
      simp only [SelT.and, SelT.matches, List.all_cons, List.all_append, List.all_nil, Bool.and_true]
      simp only [Bool.and_assoc]

theorem foldl_andT_matches (strs : Value → List String) (hs : StrsOk strs) (v : Value) :
    ∀ (ss : List SelT) (s : SelT),
      (ss.foldl SelT.and s).matches strs v = (s.matches strs v && ss.all (fun x => x.matches strs v))
  | [], s => by simp
  | x :: xs, s => by
    rw [List.foldl_cons, foldl_andT_matches strs hs v xs, andT_matches strs hs, List.all_cons, Bool.and_assoc]

theorem mapM_id_mem {α : Type} : ∀ (l : List (Option α)) (r : List α), l.mapM (fun s => s) = some r →
    (∀ o ∈ l, ∃ x, o = some x ∧ x ∈ r) ∧ (∀ x ∈ r, some x ∈ l)
  | [], r, h => by simp at h; subst h; simp
  | o :: l, r, h => by
    cases o with
    | none => simp [List.mapM_cons] at h
    | some a =>
      cases hl : l.mapM (fun s => s) with
      | none => simp [List.mapM_cons, hl] at h
      | some r' =>
        simp [List.mapM_cons, hl] at h; subst h
        obtain ⟨ih1, ih2⟩ := mapM_id_mem l r' hl
        refine ⟨?_, ?_⟩
        · intro o ho
          rcases List.mem_cons.1 ho with rfl | ho
          · exact ⟨a, rfl, List.mem_cons_self⟩
          · obtain ⟨x, hx, hxr⟩ := ih1 o ho; exact ⟨x, hx, List.mem_cons_of_mem _ hxr⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem _ (ih2 x hx)

/-- **A conjunction on one attribute selects exactly what every conjunct selects**, strings
    included; a conjunct selecting nothing by construction empties it (sound: it matches nothing). -/
theorem conjunctionT_matches (strs : Value → List String) (hs : StrsOk strs) (cs : List IndexQuery) (sel : SelT)
    (h : conjunctionT cs = some sel) (v : Value) :
    sel.matches strs v = true ↔ ∀ c ∈ cs, ∃ s, ofAtomT c = some s ∧ s.matches strs v = true := by
  unfold conjunctionT at h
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
          obtain ⟨x, hx, hxr⟩ := h1 (ofAtomT c) (List.mem_map_of_mem hc)
          exact ⟨x, hx, hall x hxr⟩
        · intro hall x hx
          obtain ⟨c, hc, hcx⟩ := List.mem_map.1 (h2 x hx)
          obtain ⟨y, hy, hym⟩ := hall c hc
          rw [hcx] at hy
          cases hy
          exact hym
  · simp [ho] at h

/-! ## `RangeIndex::lookup` -/

-- RUST graph/src/index/falkordb/range.rs `RangeIndex::lists_holding` [PROVEN] TagSel.listsT (Encoded -> numeric lists_holding, Tag -> tag lists_holding): lookupT_lift, mem_listsHolding
/-- `RangeIndex::lists_holding` (private): the lists holding one element, in the kind that holds it.
    `tagLists` is `TagIndex::lists_holding`. -/
def listsT (ix : NumericIndex) (tagLists : String → List Nat) : ColumnKey → List Nat
  | .encoded k => ix.listsHolding k
  | .tag s => tagLists s

-- RUST graph/src/index/falkordb/range.rs `RangeIndex::lookup` [PROVEN] TagSel.lookupT: lookupT_lift (numbers: = old NumericIndex.lookupSel; lookupLists_mem, lookupSel_fromEntries, lookup_mem), lookupT_scalars_mem; the string trees abstracted as functions; #2527 non-empty shares as streams (one: alone; several: chained): lookupT_scalars_mem (geo share), lookupT_lift
-- RUST graph/src/index/falkordb/docs.rs `DistinctIter::disjoint` [PROVEN] TagSel.lookupT scalar arm (both shares: chained, no doc in common): lookupT_scalars_mem; dedupe = false (DistinctDisjoint.lean): distinctGoD_false_spec, chainRem_disjoint, chainRem_initial (no doc in common -> = distinctDocs)
-- RUST graph/src/index/falkordb/geo.rs `<GeoIndex as RangeKind>::scalars` [PROVEN] docs_in over the geo tree: TagSel.lookupT geo stream (geoScalars): lookupT_scalars_mem; docs_in = NumericIndex.lookup (lookup_mem, windowIter_initial)
/-- `RangeIndex::lookup`. A scalar share that is empty is not read; with both shares the two streams
    are chained (`DistinctIter::disjoint`: a scalar is of one kind, so they share no doc).
    `tagScalars` is `TagIndex::scalars`. -/
def lookupT (ix : NumericIndex) (tagScalars : StrSel → List Nat) (tagLists : String → List Nat)
    (geoScalars : KeySet → List Nat) : SelT → List Nat
  | .scalars sc =>
    let streams := (if sc.numeric == .empty then [] else [ix.lookup sc.numeric]) ++
      (if sc.tag.isEmpty then [] else [tagScalars sc.tag]) ++
      (if sc.geo == .empty then [] else [geoScalars sc.geo])
    match streams with
    | [] => ix.lookup .empty
    | [s] => s
    | ss => ss.flatten
  | .listsHolding first rest =>
    rest.foldl (fun found e =>
      if found.isEmpty then found else (listsT ix tagLists e).filter (fun d => found.contains d))
      (listsT ix tagLists first)

/-- **On a lifted (numeric) selection, `lookup` is the old `lookupSel`**, whatever the tag and geo
    kinds hold: every theorem about the numeric lookup (`lookupSel_fromEntries`, ...) describes the new code. -/
theorem lookupT_lift (ix : NumericIndex) (ts : StrSel → List Nat) (tl : String → List Nat)
    (gs : KeySet → List Nat) (s : Selection) :
    lookupT ix ts tl gs (lift s) = ix.lookupSel s := by
  cases s with
  | scalars ks =>
    simp only [lift, lookupT, NumericIndex.lookupSel, StrSel.none, StrSel.isEmpty, List.isEmpty_nil]
    cases h : ks == KeySet.empty
    · simp
    · simp at h; subst h; simp
  | listsHolding f r =>
    simp only [lift, lookupT, NumericIndex.lookupSel, NumericIndex.lookupLists, List.foldl_map, listsT]

/-- **A scalar lookup returns the numeric, tag and geo shares' docs** (`DistinctIter::disjoint` chains
    them: a scalar is of one kind), each read only when it can hold one. -/
theorem lookupT_scalars_mem (ix : NumericIndex) (ts : StrSel → List Nat) (tl : String → List Nat)
    (gs : KeySet → List Nat) (sc : Scalars) (hT : sc.tag.isEmpty = true → ts sc.tag = [])
    (hN : sc.numeric = .empty → ix.lookup sc.numeric = []) (hG : sc.geo = .empty → gs sc.geo = []) (d : Nat) :
    d ∈ lookupT ix ts tl gs (.scalars sc) ↔ d ∈ ix.lookup sc.numeric ∨ d ∈ ts sc.tag ∨ d ∈ gs sc.geo := by
  have hG' : sc.geo = .empty → gs .empty = [] := fun h => by have := hG h; rwa [h] at this
  have hN' : sc.numeric = .empty → ix.lookup .empty = [] := fun h => by have := hN h; rwa [h] at this
  simp only [lookupT]
  cases hn : (sc.numeric == KeySet.empty) <;> cases ht : sc.tag.isEmpty <;> cases hg : (sc.geo == KeySet.empty) <;>
    simp only [beq_iff_eq, beq_eq_false_iff_ne] at hn hg
  · simp [hn, ht, hg]
  · simp [hn, ht, hg, hG' hg]
  · simp [hn, ht, hg, hT ht]
  · simp [hn, ht, hg, hT ht, hG' hg]
  · simp [hn, ht, hg, hN' hn]
  · simp [hn, ht, hg, hN' hn, hG' hg]
  · simp [hn, ht, hg, hN' hn, hT ht]
  · simp [hn, ht, hg, hN' hn, hT ht, hG' hg]

/-! ## The geo share (#2527) -/

/-- **`n.v = p` selects exactly the points with `p`'s Morton key** — every point equal to `p` (equal
    coordinates, equal key), and no number, string or list; the retained Filter drops the other
    points of the cell. -/
theorem equalT_point_matches (strs : Value → List String) (k : Nat) (v : Value) :
    ∃ sel, equalT (.point (some k)) = some sel ∧ (sel.matches strs v = true ↔ v = .point (some k)) := by
  refine ⟨_, rfl, ?_⟩
  cases v with
  | point j =>
    cases j with
    | none => simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn, Option.elim]
    | some j =>
      simp only [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn, Option.elim,
        KeySet.contains, Bool.false_or, beq_iff_eq, Value.point.injEq, Option.some.injEq]
      exact ⟨fun h => h.symm, fun h => h.symm⟩
  | _ => simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn, Option.elim]

/-- **A point with no key (`NaN` coordinates) selects nothing**: it equals no point. -/
theorem equalT_point_nan : equalT (.point Option.none) = some SelT.empty := rfl

-- RUST graph/src/index/falkordb/geo.rs `<GeoIndex as RangeKind>::is_list_holding` [PROVEN] uninhabited (Infallible): listsHoldingT_point
-- RUST graph/src/index/falkordb/geo.rs `<GeoIndex as RangeKind>::lists_holding` [PROVEN] uninhabited (Infallible): no point is held in a list, listsHoldingT_point
/-- **`p IN n.v` declines** (`Kind::Geo` has no array tree), so a list of points is answered by a scan. -/
theorem listsHoldingT_point (k : Option Nat) : listsHoldingT (.point k) = Option.none := rfl

/-- **Point bounds select every point** (and nothing else): the Morton key does not follow Cypher's
    point order, so a range over points reads the whole geo kind and the Filter decides. -/
theorem rangeT_point (mn mx : Option Value) (a b : Bool)
    (hpt : ∀ x ∈ mn.toList ++ mx.toList, isPt x = true) (hne : mn.isSome ∨ mx.isSome) :
    rangeT mn mx a b = some (.scalars ⟨.empty, StrSel.none, .range 0 (W - 1)⟩) := by
  have hall : ∀ x ∈ mn.toList ++ mx.toList, ∃ k, x = .point k := by
    intro x hx; have := hpt x hx; cases x <;> simp_all [isPt]
  have h1 : (mn.toList ++ mx.toList).any (fun b => !isNumericKind b && !isStr b && !isPt b && b != Value.null)
      = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨k, rfl⟩ := hall x hx; simp [isPt]
  have h2 : (mn.toList ++ mx.toList).any (fun b => b == Value.null) = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨k, rfl⟩ := hall x hx; simp
  have h3 : (mn.toList ++ mx.toList).any isNumericKind = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨k, rfl⟩ := hall x hx; simp [isNumericKind]
  have h4 : (mn.toList ++ mx.toList).any isStr = false := by
    simp only [List.any_eq_false]; intro x hx; obtain ⟨k, rfl⟩ := hall x hx; simp [isStr]
  have h5 : (mn.toList ++ mx.toList).any isPt = true := by
    cases mn <;> cases mx <;> simp_all
  simp only [rangeT, h1, h2, h3, h4, h5]; rfl

/-- **Point and number (or string) bounds select nothing**: Cypher orders a point only with points. -/
theorem rangeT_point_mixed (k : Option Nat) (x : Value) (hx : isNumericKind x = true ∨ isStr x = true)
    (a b : Bool) :
    rangeT (some (.point k)) (some x) a b = some SelT.empty ∧
    rangeT (some x) (some (.point k)) a b = some SelT.empty := by
  rcases hx with hx | hx <;> cases x <;> simp_all [rangeT, isNumericKind, isStr, isPt]

/-- **`distance(n.v, c) < r` selects exactly the points whose key lies in a window of the cover**
    of the disk (`cover_of`, abstract); the retained Filter computes the distance. -/
theorem withinT_matches (strs : Value → List String) (k : Option Nat) (r : Value)
    (hr : (∃ i, r = .int i) ∨ (∃ x, r = .float x)) (v : Value) :
    ∃ sel, withinT (.point k) r = some sel ∧
      (sel.matches strs v = true ↔
        ∃ j, v = .point (some j) ∧ ∃ w ∈ coverOf (.point k) r, w.1 ≤ j ∧ j ≤ w.2) := by
  have hsel : withinT (.point k) r =
      some (.scalars ⟨.empty, StrSel.none, KeySet.ofWindows (coverOf (.point k) r)⟩) := by
    rcases hr with ⟨i, rfl⟩ | ⟨x, rfl⟩ <;> rfl
  refine ⟨_, hsel, ?_⟩
  cases v with
  | point j =>
    cases j with
    | none => simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn]
    | some j =>
      simp only [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn, ofWindows_contains,
        Bool.false_or]
      simp [KeySet.contains]
  | _ => simp [SelT.matches, Scalars.contains, isScalarIn_empty, tagIn_none, geoIn]

/-- **A `NULL` centre or radius selects nothing; a radius that is not a number selects nothing; a
    centre that is not a point declines** (the planner keeps the Filter). -/
theorem withinT_null (c r : Value) (h : c = .null ∨ r = .null) : withinT c r = some SelT.empty := by
  rcases h with rfl | rfl <;> simp [withinT]

theorem withinT_not_point (c r : Value) (hc : ∀ k, c ≠ .point k) (hn : c ≠ .null) (hr : r ≠ .null) :
    withinT c r = Option.none := by
  cases c <;> simp_all [withinT]

end Tag
end NI
