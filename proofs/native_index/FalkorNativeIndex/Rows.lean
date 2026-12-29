import FalkorNativeIndex.Memory
import FalkorNativeIndex.Scan
import FalkorNativeIndex.Unique
import FalkorNativeIndex.Decline
import FalkorNativeIndex.Cch
import FalkorNativeIndex.Rebase
set_option linter.unusedSimpArgs false

namespace NI

theorem ctn_ite (p : Prop) [Decidable p] (A : KeySet) (k : Nat) :
    (if p then A else KeySet.empty).contains k = (decide p && A.contains k) := by
  by_cases h : p <;> simp [h, KeySet.contains]

theorem point_contains (kk k : Nat) : (KeySet.point kk).contains k = (kk == k) := rfl
theorem keys_contains (ks : List Nat) (k : Nat) : (KeySet.keys ks).contains k = decide (k ∈ ks) := rfl

theorem ofKeys_filter_contains (ks : List Nat) (o : KeySet) (k : Nat) :
    (KeySet.ofKeys (ks.filter (fun x => o.contains x))).contains k = (decide (k ∈ ks) && o.contains k) := by
  rw [ofKeys_contains]
  by_cases h1 : k ∈ ks <;> by_cases h2 : o.contains k = true <;> simp [List.mem_filter, h1, h2]

theorem keyset_and_contains (a b : KeySet) (k : Nat) : (a.and b).contains k = (a.contains k && b.contains k) := by
  have pt : ∀ (o : KeySet) (kk : Nat), (if o.contains kk = true then KeySet.point kk else KeySet.empty).contains k =
      ((kk == k) && o.contains k) := by
    intro o kk; rw [ctn_ite]
    by_cases h : kk = k
    · subst h; simp [KeySet.contains]
    · simp [KeySet.contains, beq_false_of_ne h]
  have win : ∀ x y : KeySet, (KeySet.ofWindows (overlaps x.windowsOf y.windowsOf)).contains k =
      ((KeySet.windows x.windowsOf).contains k && (KeySet.windows y.windowsOf).contains k) := by
    intro x y; rw [ofWindows_contains, overlaps_contains]
  rcases a with _ | ka | ⟨lo, hi⟩ | ks | wa <;> rcases b with _ | kb | ⟨lo', hi'⟩ | ks' | wb
  -- a = empty
  · simp [KeySet.and, KeySet.contains]
  · simp only [KeySet.and]; rw [ctn_ite]; simp [KeySet.contains]
  · simp [KeySet.and, KeySet.contains]
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp [KeySet.contains]
  · simp [KeySet.and, KeySet.contains]
  -- a = point
  · simp only [KeySet.and]; rw [ctn_ite]; simp [KeySet.contains]
  · simp only [KeySet.and]; rw [ctn_ite]
    by_cases h : ka = k
    · subst h
      by_cases h2 : kb = ka <;> simp [KeySet.contains, h2]
    · simp [KeySet.contains, beq_false_of_ne h]
  · simp only [KeySet.and]; rw [pt]; rfl
  · simp only [KeySet.and]; rw [pt]; rfl
  · simp only [KeySet.and]; rw [pt]; rfl
  -- a = range
  · simp [KeySet.and, KeySet.contains]
  · simp only [KeySet.and]; rw [pt, Bool.and_comm]; rfl
  · simp only [KeySet.and]
    by_cases hc : max lo lo' ≤ min hi hi'
    · rw [if_pos hc, Bool.eq_iff_iff]
      simp only [KeySet.contains, Bool.and_eq_true, decide_eq_true_eq]; omega
    · rw [if_neg hc, Bool.eq_iff_iff]
      simp only [KeySet.contains, Bool.and_eq_true, decide_eq_true_eq, Bool.false_eq_true]
      constructor
      · intro h; exact h.elim
      · rintro ⟨⟨h1, h2⟩, h3, h4⟩; omega
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp only [KeySet.contains]; rw [Bool.and_comm]
  · simp only [KeySet.and]; rw [win]; simp [KeySet.windowsOf, KeySet.contains]
  -- a = keys
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp [KeySet.contains]
  · simp only [KeySet.and]; rw [pt, Bool.and_comm]; rfl
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp [KeySet.contains]
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp [KeySet.contains]
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp [KeySet.contains]
  -- a = windows (#2527)
  · simp [KeySet.and, KeySet.contains]
  · simp only [KeySet.and]; rw [pt, Bool.and_comm]; rfl
  · simp only [KeySet.and]; rw [win]; simp [KeySet.windowsOf, KeySet.contains]
  · simp only [KeySet.and]; rw [ofKeys_filter_contains]; simp only [KeySet.contains]; rw [Bool.and_comm]
  · simp only [KeySet.and]; rw [win]; simp [KeySet.windowsOf]

/-! ## `atoms` (`range.rs`) -/

mutual
theorem atomsGo_notSame (b : Bool) : ∀ (ms as : List IndexQuery), atomsGo b ms = some as →
    ∀ a ∈ as, sameCombinator b a = false
  | [], as, h => by
    simp only [atomsGo, Option.some.injEq] at h
    subst h; simp
  | m :: ms, as, h => by
    unfold atomsGo at h
    by_cases hs : sameCombinator b m = true
    · rw [if_pos hs] at h
      cases h1 : atoms m with
      | none => simp [h1] at h
      | some a1 =>
        cases h2 : atomsGo b ms with
        | none => simp [h1, h2] at h
        | some r =>
          simp only [h1, h2, Option.bind_some, Option.map_some, Option.some.injEq] at h
          subst h
          intro a ha
          rcases List.mem_append.1 ha with ha | ha
          · exact atoms_same m b a1 hs h1 a ha
          · exact atomsGo_notSame b ms r h2 a ha
    · rw [if_neg hs] at h
      cases h2 : atomsGo b ms with
      | none => simp [h2] at h
      | some r =>
        simp only [h2, Option.map_some, Option.some.injEq] at h
        subst h
        intro a ha
        rcases List.mem_cons.1 ha with rfl | ha
        · simpa using hs
        · exact atomsGo_notSame b ms r h2 a ha
theorem atoms_same : ∀ (m : IndexQuery) (b : Bool) (as : List IndexQuery), sameCombinator b m = true →
    atoms m = some as → ∀ a ∈ as, sameCombinator b a = false
  | .and ms, b, as, hs, h => by
    simp only [sameCombinator] at hs
    subst hs
    unfold atoms at h
    by_cases he : ms.isEmpty = true
    · simp [he] at h
    · rw [if_neg he] at h
      exact atomsGo_notSame true ms as h
  | .or ms, b, as, hs, h => by
    simp only [sameCombinator, Bool.not_eq_true'] at hs
    have hb : b = false := by simpa using hs
    subst hb
    unfold atoms at h
    by_cases he : ms.isEmpty = true
    · simp [he] at h
    · rw [if_neg he] at h
      exact atomsGo_notSame false ms as h
  | .equal _ _, b, as, hs, h => by simp [sameCombinator] at hs
  | .range .., b, as, hs, h => by simp [sameCombinator] at hs
  | .inList .., b, as, hs, h => by simp [sameCombinator] at hs
  | .arrayContains .., b, as, hs, h => by simp [sameCombinator] at hs
  | .point .., b, as, hs, h => by simp [sameCombinator] at hs
end

/-- **No atom of an `AND` is itself an `AND`** (`conjunction`'s `debug_assert!`, `range.rs`): the
    members that are `And`s are opened, so `Selection.ofAtom`'s decline of an `And` conjunct is never
    reached from `Selection.of`. -/
theorem atoms_and_no_and (ms as : List IndexQuery) (h : atoms (.and ms) = some as) :
    ∀ a ∈ as, sameCombinator true a = false := atoms_same (.and ms) true as rfl h

theorem atoms_or_no_or (ms as : List IndexQuery) (h : atoms (.or ms) = some as) :
    ∀ a ∈ as, sameCombinator false a = false := atoms_same (.or ms) false as rfl h

/-! ## `Selection::and` (`range.rs`) -/

theorem encodeNumeric_list (es : List (Option Nat)) : encodeNumeric (.list es) = none := by
  simp [encodeNumeric]

theorem arrayKeys_nl (v : Value) (h : ∀ es, v ≠ .list es) : arrayKeys v = [] := by
  cases v <;> first | exact absurd rfl (h _) | rfl

/-- **`Selection::and` is the intersection of what the two select**: an entity matches the conjunction
    iff it matches both. A value is a scalar or a list, never both, so a scalar and a list selection select
    nothing together. -/
theorem not_list_holding (v : Value) (hnl : ∀ es, v ≠ .list es) (key : Nat) : isListHolding key v = false := by
  cases hh : isListHolding key v with
  | false => rfl
  | true =>
    have := (isListHolding_iff key v).1 hh
    simp [arrayKeys_nl v hnl] at this

theorem selection_and_matches (a b : Selection) (v : Value) :
    (Selection.and a b).matches v = (a.matches v && b.matches v) := by
  cases a with
  | scalars ka =>
    cases b with
    | scalars kb =>
      simp only [Selection.and, Selection.matches, isScalarIn_eq, KeySet.matchesValue]
      cases encodeNumeric v with
      | none => rfl
      | some k => simp [keyset_and_contains]
    | listsHolding f r =>
      simp only [Selection.and, Selection.matches, Selection.empty, isScalarIn_eq, KeySet.matchesValue]
      cases hv : encodeNumeric v with
      | none => simp
      | some k =>
        have hnl : ∀ es, v ≠ .list es := by rintro es rfl; rw [encodeNumeric_list] at hv; cases hv
        simp [not_list_holding v hnl, KeySet.contains]
  | listsHolding f r =>
    cases b with
    | scalars kb =>
      simp only [Selection.and, Selection.matches, Selection.empty, isScalarIn_eq, KeySet.matchesValue]
      cases hv : encodeNumeric v with
      | none => simp
      | some k =>
        have hnl : ∀ es, v ≠ .list es := by rintro es rfl; rw [encodeNumeric_list] at hv; cases hv
        simp [not_list_holding v hnl, KeySet.contains]
    | listsHolding f' r' =>
      simp only [Selection.and, Selection.matches]
      simp [List.all_append, Bool.and_assoc]

/-! ## `DistinctIter` (`numeric.rs`)

The streams of a union across attributes, read one after another, each doc yielded once. State: the
streams not started, the rest of the current stream, the docs yielded so far. -/

-- RUST graph/src/index/falkordb/docs.rs `<DistinctIter as Iterator>::next` [PROVEN] Rows.lean distinctGo/distinctRem: distinctGo_spec, distinctIter_next_spec (yields the first not-yet-yielded doc and leaves the rest; None only when nothing is left); drained = distinctDocs (Query.lean distinctDocs_mem); #3738 dedupe flag (DistinctDisjoint.lean distinctGoD): distinctGoD_true (dedupe on = distinctGo), distinctGoD_false_spec (dedupe off: the chained streams, nothing remembered), chainRem_disjoint
/-- `DistinctIter::next`'s loop (`numeric.rs`), with a fuel that every iteration spends (each one
    consumes a doc of the current stream or starts a stream, so it terminates). -/
def distinctGo : Nat → List Nat → List (List Nat) → List Nat →
    Option (Nat × List (List Nat) × List Nat × List Nat)
  | 0, _, _, _ => none
  | n + 1, seen, streams, d :: ds =>
    if d ∈ seen then distinctGo n seen streams ds else some (d, streams, ds, d :: seen)
  | _ + 1, _, [], [] => none
  | n + 1, seen, s :: ss, [] => distinctGo n seen ss s

/-- What the iterator still has to yield: the rest of the current stream, then the later streams, each doc
    once and none already yielded. -/
def distinctRem (seen : List Nat) (streams : List (List Nat)) (cur : List Nat) : List Nat :=
  ((cur ++ streams.flatten).filter (fun x => !seen.contains x)).eraseDups

theorem distinctGo_spec : ∀ (fuel : Nat) (seen : List Nat) (streams : List (List Nat)) (cur : List Nat),
    cur.length + (streams.map (fun s => s.length + 1)).sum < fuel →
    (∀ d st cu se, distinctGo fuel seen streams cur = some (d, st, cu, se) →
      se = d :: seen ∧ distinctRem seen streams cur = d :: distinctRem se st cu) ∧
    (distinctGo fuel seen streams cur = none → distinctRem seen streams cur = []) := by
  intro fuel
  induction fuel with
  | zero => intro seen streams cur h; omega
  | succ n ih =>
    intro seen streams cur hf
    cases cur with
    | cons d ds =>
      by_cases hd : d ∈ seen
      · have hf' : ds.length + (streams.map (fun s => s.length + 1)).sum < n := by
          simp only [List.length_cons] at hf; omega
        obtain ⟨h1, h2⟩ := ih seen streams ds hf'
        have hrem : distinctRem seen streams (d :: ds) = distinctRem seen streams ds := by
          unfold distinctRem
          simp [List.cons_append, List.filter_cons, hd]
        simp only [distinctGo, hd, ite_true]
        refine ⟨fun d' st cu se h => ?_, fun h => ?_⟩
        · obtain ⟨a, b⟩ := h1 d' st cu se h
          exact ⟨a, by rw [hrem]; exact b⟩
        · rw [hrem]; exact h2 h
      · simp only [distinctGo, hd, ite_false]
        refine ⟨fun d' st cu se h => ?_, fun h => by simp at h⟩
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl, rfl⟩ := h
        refine ⟨rfl, ?_⟩
        unfold distinctRem
        have hc : seen.contains d = false := by simpa using hd
        rw [List.cons_append, List.filter_cons, hc]
        simp only [Bool.not_false, ite_true, List.eraseDups_cons]
        congr 1
        rw [List.filter_filter]
        congr 1
        apply List.filter_congr
        intro x _
        by_cases hx : x = d <;> simp [hx, List.contains_cons]
    | nil =>
      cases streams with
      | nil =>
        simp only [distinctGo]
        refine ⟨fun d st cu se h => by simp at h, fun _ => ?_⟩
        simp [distinctRem]
      | cons s ss =>
        have hf' : s.length + (ss.map (fun s => s.length + 1)).sum < n := by
          simp only [List.map_cons, List.sum_cons, List.length_nil] at hf; omega
        obtain ⟨h1, h2⟩ := ih seen ss s hf'
        have hrem : distinctRem seen (s :: ss) [] = distinctRem seen ss s := by
          unfold distinctRem; simp
        simp only [distinctGo]
        refine ⟨fun d' st cu se h => ?_, fun h => ?_⟩
        · obtain ⟨a, b⟩ := h1 d' st cu se h
          exact ⟨a, by rw [hrem]; exact b⟩
        · rw [hrem]; exact h2 h

/-- **`DistinctIter::next` yields the first not-yet-yielded doc and leaves the rest**; `None` only when
    nothing is left. So draining it enumerates each doc of the streams once, at its first appearance
    (`distinctDocs`). -/
theorem distinctIter_next_spec (seen : List Nat) (streams : List (List Nat)) (cur : List Nat) :
    (∀ d st cu se, distinctGo (cur.length + (streams.map (fun s => s.length + 1)).sum + 1) seen streams cur =
      some (d, st, cu, se) → distinctRem seen streams cur = d :: distinctRem se st cu) ∧
    (distinctGo (cur.length + (streams.map (fun s => s.length + 1)).sum + 1) seen streams cur = none →
      distinctRem seen streams cur = []) := by
  obtain ⟨h1, h2⟩ := distinctGo_spec (cur.length + (streams.map (fun s => s.length + 1)).sum + 1) seen streams cur
    (Nat.lt_succ_self _)
  exact ⟨fun d st cu se h => (h1 d st cu se h).2, h2⟩

-- RUST graph/src/index/falkordb/docs.rs `DistinctIter::new` [PROVEN] cross-attribute union (#3737): the streams in order, nothing yielded: Rows.lean distinctRem_initial (distinctRem [] streams [] = distinctDocs streams); #3738 dedupe = true: distinctGoD_true
/-- Started from nothing, the iterator's remaining output is the union `distinctDocs`. -/
theorem distinctRem_initial (streams : List (List Nat)) : distinctRem [] [] [] = [] ∧
    distinctRem [] streams [] = distinctDocs streams := by
  refine ⟨by simp [distinctRem], ?_⟩
  unfold distinctRem distinctDocs
  simp only [List.nil_append]
  congr 1
  exact List.filter_eq_self.2 (fun x _ => by simp)

/-! ## What the builder asks of a version (`versioned.rs`) -/

-- RUST graph/src/index/falkordb/versioned.rs `Graph::index_generation` [PROVEN] Rows.lean indexGenerationId (the entry's generation and whether it is Building; a column: indexGeneration, #4544 a vector index: VEN): indexGenerationId_column, indexGenerationId_vector
/-- `Graph::index_generation` (`versioned.rs`) on a column: the entry's generation and whether it is `Building`. -/
def indexGeneration (en : Option EN) : Option (Nat × Bool) := en.map (fun e => (e.generation, e.isBuilding))

/-- `Graph::index_generation`, dispatched on `IndexId` (`col`/`vec` as in `indexBuildReadId`). -/
def indexGenerationId (col : EntityType → IndexKey → Option EN) (vec : EntityType → IndexKey → Option VEN) :
    IndexId → Option (Nat × Bool)
  | .column e k => indexGeneration (col e k)
  | .vector e k => (vec e k).map (fun v => (v.generation, v.building))

theorem indexGenerationId_column (col : EntityType → IndexKey → Option EN)
    (vec : EntityType → IndexKey → Option VEN) (e : EntityType) (k : IndexKey) :
    indexGenerationId col vec (.column e k) = (col e k).map (fun c => (c.generation, c.isBuilding)) := rfl

theorem indexGenerationId_vector (col : EntityType → IndexKey → Option EN)
    (vec : EntityType → IndexKey → Option VEN) (e : EntityType) (k : IndexKey) :
    indexGenerationId col vec (.vector e k) = (vec e k).map (fun v => (v.generation, v.building)) := rfl

-- RUST graph/src/index/falkordb/versioned.rs `Graph::building_since` [PROVEN] Rows.lean buildingSince: buildingSince_iff (Building here, absent or another generation in `older`)
/-- `Graph::building_since` (`versioned.rs`): the generation of an entry that is `Building` here and,
    in `older`, absent or another generation. -/
def buildingSince (ours older : Option EN) : Option Nat :=
  (ours.filter (fun o => o.isBuilding && older.all (fun t => t.generation != o.generation))).map (·.generation)

theorem buildingSince_iff (ours older : Option EN) (g : Nat) :
    buildingSince ours older = some g ↔
      ∃ o, ours = some o ∧ o.isBuilding = true ∧ o.generation = g ∧ ∀ t, older = some t → t.generation ≠ g := by
  unfold buildingSince
  cases ours with
  | none => simp
  | some o =>
    cases older with
    | none => simp [Option.filter]
    | some t =>
      by_cases hb : o.isBuilding = true <;> by_cases hg : t.generation = o.generation <;>
        simp [Option.filter, hb, hg] <;> omega

-- RUST graph/src/index/falkordb/versioned.rs `Graph::indexes_to_build_since` [PROVEN] Rows.lean indexesToBuildSince, over the columns: mem_indexesToBuildSince, indexesToBuildSince_idle; and #4321 vectorIndexesToBuild, over the vector indexes: mem_vectorIndexesToBuild
/-- `Graph::indexes_to_build_since` (`versioned.rs`): the indexes `ours` holds `Building` that `older`
    does not hold as the same index, with their generations. -/
def indexesToBuildSince {α : Type} (names : List α) (ours older : α → Option EN) : List (α × Nat) :=
  names.filterMap (fun n => (buildingSince (ours n) (older n)).map (fun g => (n, g)))

theorem mem_indexesToBuildSince {α : Type} (names : List α) (ours older : α → Option EN) (n : α) (g : Nat) :
    (n, g) ∈ indexesToBuildSince names ours older ↔ n ∈ names ∧ buildingSince (ours n) (older n) = some g := by
  simp only [indexesToBuildSince, List.mem_filterMap, Option.map_eq_some_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨m, hm, g', hg', rfl, rfl⟩; exact ⟨hm, hg'⟩
  · rintro ⟨hn, hg⟩; exact ⟨n, hn, g, hg, rfl, rfl⟩

/-- With no entry `Building` the answer is empty (the early return of `indexes_to_build_since`). -/
theorem indexesToBuildSince_idle {α : Type} (names : List α) (ours older : α → Option EN)
    (h : ∀ n, ∀ o, ours n = some o → o.isBuilding = false) : indexesToBuildSince names ours older = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  rintro ⟨n, g⟩ hm
  obtain ⟨_, hg⟩ := (mem_indexesToBuildSince names ours older n g).1 hm
  obtain ⟨o, ho, hb, _⟩ := (buildingSince_iff _ _ _).1 hg
  rw [h n o ho] at hb; cases hb

/-- `Graph::building_since` on a vector index (`VEN`). -/
def vectorBuildingSince (ours older : Option VEN) : Option Nat :=
  (ours.filter (fun o => o.building && older.all (fun t => t.generation != o.generation))).map (·.generation)

-- RUST graph/src/index/falkordb/versioned.rs `Graph::vector_indexes_to_build` [PROVEN] Rows.lean vectorIndexesToBuild: mem_vectorIndexesToBuild; with no older version (a load), vectorIndexesToBuild_load
/-- `Graph::vector_indexes_to_build` (`versioned.rs`): the vector indexes `ours` holds `Building` that
    `older` does not hold as the same index, or every one of them with no `older`. -/
def vectorIndexesToBuild {α : Type} (names : List α) (ours : α → Option VEN) (older : Option (α → Option VEN)) :
    List (α × Nat) :=
  names.filterMap (fun n => (vectorBuildingSince (ours n) (older.bind (· n))).map (fun g => (n, g)))

theorem mem_vectorIndexesToBuild {α : Type} (names : List α) (ours : α → Option VEN)
    (older : Option (α → Option VEN)) (n : α) (g : Nat) :
    (n, g) ∈ vectorIndexesToBuild names ours older ↔ n ∈ names ∧
      ∃ o, ours n = some o ∧ o.building = true ∧ o.generation = g ∧
        ∀ t, older.bind (· n) = some t → t.generation ≠ g := by
  simp only [vectorIndexesToBuild, vectorBuildingSince, List.mem_filterMap, Option.map_eq_some_iff,
    Option.filter_eq_some_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨m, hm, g', ⟨o, ⟨ho, hc⟩, rfl⟩, rfl, rfl⟩
    simp only [Bool.and_eq_true, Option.all_eq_true, bne_iff_ne] at hc
    exact ⟨hm, o, ho, hc.1, rfl, fun t ht => hc.2 t ht⟩
  · rintro ⟨hn, o, ho, hb, rfl, h⟩
    refine ⟨n, hn, _, ⟨o, ⟨ho, ?_⟩, rfl⟩, rfl, rfl⟩
    simp only [Bool.and_eq_true, Option.all_eq_true, bne_iff_ne]
    exact ⟨hb, fun t ht => h t ht⟩

/-- A load hands over every vector index it holds `Building`. -/
theorem vectorIndexesToBuild_load {α : Type} (names : List α) (ours : α → Option VEN) (n : α) (o : VEN)
    (hn : n ∈ names) (ho : ours n = some o) (hb : o.building = true) :
    (n, o.generation) ∈ vectorIndexesToBuild names ours none :=
  (mem_vectorIndexesToBuild names ours none n _).2 ⟨hn, o, ho, hb, rfl, fun _ h => by simp at h⟩

/-! ## The accessors of the managed index and the builder's sizing -/

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::is_ready` [PROVEN] FalkorDbIndex.isReady (Rows.lean): isReady_iff, isReady_readyNumeric
-- RUST graph/src/graph/graph.rs `Graph::native_column_ready` [PROVEN] FalkorDbIndex.isReady (Rows.lean, returns is_ready; the BuildingIndexPlan record is a counter no theorem reads, #4133): isReady_iff, isReady_readyNumeric
/-- `FalkorDbIndex::is_ready` (`falkordb_index.rs`): the column exists and is not `Building`. -/
def FalkorDbIndex.isReady (x : FalkorDbIndex) (e : EntityType) (l a : String) : Bool :=
  (x.entry e l a).any (fun en => !en.isBuilding)

theorem isReady_iff (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    x.isReady e l a = true ↔ ∃ en, x.entry e l a = some en ∧ en.isBuilding = false := by
  unfold FalkorDbIndex.isReady
  cases h : x.entry e l a <;> simp

/-- `is_ready` is the gate `query_column` answers rows behind: a `Ready` column's answer is rows. -/
theorem isReady_readyNumeric (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    x.isReady e l a = (x.readyNumeric e l a).isSome := by
  unfold FalkorDbIndex.isReady FalkorDbIndex.readyNumeric
  cases h : x.entry e l a with
  | none => simp
  | some en => cases hb : en.isBuilding <;> simp [hb]

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::has_building_columns` [PROVEN] FalkorDbIndex.hasBuildingColumns (Rows.lean): hasBuildingColumns_iff
/-- `FalkorDbIndex::has_building_columns` (`falkordb_index.rs`): some column of either kind is
    `Building`. -/
def FalkorDbIndex.hasBuildingColumns (x : FalkorDbIndex) : Bool :=
  x.nodeColumns.any (fun p => p.2.isBuilding) || x.edgeColumns.any (fun p => p.2.isBuilding)

theorem hasBuildingColumns_iff (x : FalkorDbIndex) :
    x.hasBuildingColumns = true ↔
      (∃ p ∈ x.nodeColumns, p.2.isBuilding = true) ∨ (∃ p ∈ x.edgeColumns, p.2.isBuilding = true) := by
  simp [FalkorDbIndex.hasBuildingColumns, List.any_eq_true]

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::column` [PROVEN] reaches the RangeIndex of the entry: column_is_numeric (FalkorDbIndex.numeric)
/-- `FalkorDbIndex::column` / `column_mut` (`falkordb_index.rs`) reach the `RangeIndex` of the
    entry (`IndexColumn::Range`, the only variant): the model's `numeric`/`setNumeric`. -/
theorem column_is_numeric (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    x.numeric e l a = (x.entry e l a).map (fun en => en.index.ix) := rfl

-- RUST graph/src/index/falkordb/online_build.rs `Sizing::batch` [PROVEN] Rows.lean sizingBatch: sizingBatch_spec (read, between floor and limit)
/-- `Sizing::batch` (`online_build.rs`): `read`, between `floor` and `limit`. -/
def sizingBatch (floor read limit : Nat) : Nat := max (min read limit) floor

theorem sizingBatch_spec (floor read limit : Nat) :
    floor ≤ sizingBatch floor read limit ∧ sizingBatch floor read limit ≤ max limit floor ∧
    (floor ≤ read → read ≤ limit → sizingBatch floor read limit = read) := by
  unfold sizingBatch
  refine ⟨by omega, by omega, by intro h1 h2; omega⟩

-- RUST graph/src/index/falkordb/range.rs `RangeIndex::query` [PROVEN] NumericIndex.queryRange: queryRange_isSome_iff | SCOPE: numeric values only (strings are the tag kind, #3742: not modelled in the column) and only the shapes the numeric Selection.of serves; Rust also serves an OR with a range member and point queries, which this model declines (Scope.lean: numericOf_declines_string/_or_range/_point; the full Tag.ofFull answers them: ofFull_serves_*, but is not used by this row's theorems); a decline is a checked scan (scanOpH_declined)
/-- `RangeIndex::query` (`range.rs`): `Selection::of(query).map(|s| self.lookup(s))`. -/
def NumericIndex.queryRange (ix : NumericIndex) (q : IndexQuery) : Option (List Nat) :=
  (Selection.of q).map ix.lookupSel

theorem queryRange_isSome_iff (ix : NumericIndex) (q : IndexQuery) :
    (ix.queryRange q).isSome = (Selection.of q).isSome := by
  simp [NumericIndex.queryRange]

end NI
