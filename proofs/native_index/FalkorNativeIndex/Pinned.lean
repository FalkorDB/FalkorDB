import FalkorNativeIndex.Build
import FalkorNativeIndex.CchTopo
import FalkorNativeIndex.Query
import FalkorNativeIndex.ScanNew
import FalkorNativeIndex.OfFull
import FalkorNativeIndex.TagIndex
import FalkorNativeIndex.Rebase
import FalkorNativeIndex.Writes
set_option linter.unusedSimpArgs false
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace NI.Pinned
open NI

/-! ### `scan`: where the next edge batch resumes -/

/-- An edge batch skips no edge: every edge at or after the start that lies before the cursor `scan`
returns (or any such edge, when it returns none) has its tuples in the batch. -/
theorem scan_edge_no_skip (g : G) (label attr : String) (s d entities : Nat) (col : IndexColumn)
    (t : List (Nat × Nat × Nat)) (idx : Nat) (hl : g.typeEdges label = some t) (ha : g.attrId attr = some idx)
    (hasc : t.Pairwise pairLe) (e : Nat × Nat × Nat) (he : e ∈ t) (hstart : ¬ pairLt e (s, d, 0))
    (hcur : ∀ m, (scan g label attr (.edge s d) entities col).2 = some m →
      (BuildCursor.edge e.1 e.2.1).precedes m = true) :
    ∀ x ∈ tupleOf col (fun a => g.relAttr a idx) e.2.2,
      x ∈ (scan g label attr (.edge s d) entities col).1.scalar := by
  intro x hx
  obtain ⟨c, _, h2, h3, h4⟩ := scanEdges_below_cursor g label attr s d entities col EncodedTuples.empty
    t idx hl ha hasc
  have hc : e ∈ c := by
    cases hr : (scanEdges g label attr s d entities col EncodedTuples.empty).2 with
    | none => exact h4 hr e he hstart
    | some m =>
      refine (h3 m hr e he hstart).2 (hcur (.edge m.1 m.2) ?_)
      simp [scan, hr]
  refine ((scan_sorted g label attr (.edge s d) entities col).2 x).2 ?_
  show x ∈ (scanEdges g label attr s d entities col EncodedTuples.empty).1.scalar
  rw [h2]
  exact List.mem_append_right _ (List.mem_flatMap.2 ⟨e, hc, hx⟩)

/-! ### `nested_dissection_order`: what the backend is handed, and what is done with its answer -/

/-- Node 0 isolated, one edge `1 — 2`: the backend sees the two connected nodes renumbered `0, 1`
as a CSR (`offsets`, `neighbours`), and its order is mapped back behind the isolated node. -/
theorem ndOrder_backend_sees_renumbered_csr :
    ndOrder (fun n off nb => if n = 2 ∧ off = [0, 1, 2] ∧ nb = [1, 0] then some [1, 0] else none)
      (fun l x => l.contains x) ⟨3, [0, 0, 1, 2], [2, 1]⟩ = some [0, 2, 1] := by decide

/-- A backend answer of the right length over the connected nodes is accepted: the isolated nodes,
then the backend's order mapped back to node ids. An answer of another length is an error. -/
theorem ndOrder_accepts_iff_length (backend : Nat → List Nat → List Nat → Option (List Nat))
    (bs : List Nat → Nat → Bool) (skel : Cch.Csr) (hn : skel.n ≤ MAX_NODES)
    (hsym : skel.isSymmetricSimple bs = true) (iso conn ord : List Nat)
    (hp : (List.range skel.n).partition (fun node => (skel.rowD node).isEmpty) = (iso, conn))
    (hne : conn ≠ [])
    (hb : backend conn.length (flatRows (conn.map (fun node => (skel.rowD node).map (fun nb => conn.idxOf nb)))).1
      (flatRows (conn.map (fun node => (skel.rowD node).map (fun nb => conn.idxOf nb)))).2 = some ord) :
    (ord.length = conn.length → (∀ i ∈ ord, i < conn.length) →
      ndOrder backend bs skel = some (iso ++ ord.map (fun i => conn.getD i 0))) ∧
    (ord.length ≠ conn.length → ndOrder backend bs skel = none) := by
  have hwf : skel.isWellFormed = true := by
    unfold Cch.Csr.isSymmetricSimple at hsym
    exact (Bool.and_eq_true _ _ ▸ hsym).1
  have hne' : conn.isEmpty = false := by cases conn <;> simp at hne ⊢
  have key : ndOrder backend bs skel =
      if ord.length ≠ conn.length then none else (mapIds conn ord).map (fun xs => iso ++ xs) := by
    have hn' : ¬ skel.n > MAX_NODES := by omega
    unfold ndOrder
    simp only [hn', ite_false, hwf, hsym, Bool.true_eq_false, hp, hne', Bool.false_eq_true, hb]
  constructor
  · intro hl hr
    rw [key, mapIds_spec]
    simp [hl, hr]
    exact hr
  · intro hl; rw [key]; simp [hl]

/-! ### `on_one_attribute` and `Selection::conjunction` -/

/-- A member naming no attribute (an empty `AND`/`OR`) means the list is not on one attribute. -/
theorem onOneAttribute_no_attribute (qs : List IndexQuery) (q : IndexQuery) (hq : q ∈ qs)
    (h : attrsOf q = none) : onOneAttribute qs = false := by
  have : qs.mapM attrsOf = none := by
    induction qs with
    | nil => cases hq
    | cons a as ih =>
      rcases List.mem_cons.1 hq with rfl | hq
      · simp [List.mapM_cons, h]
      · simp [List.mapM_cons, ih hq]
  simp [onOneAttribute, this]

/-- An `AND` with a member the index declines, and no member that selects nothing, is declined too:
it is never answered as empty. -/
theorem conjunction_declines (sel : IndexQuery → Option Tag.SelT) (cs : List IndexQuery) (q : IndexQuery)
    (hq : q ∈ cs) (hd : sel q = none) (hne : ∀ c ∈ cs, ∀ s, sel c = some s → s.isEmpty = false) :
    Tag.conjunctionWith sel cs = none := by
  have hany : ((cs.map sel).any (fun s => match s with | some s => s.isEmpty | Option.none => false)) = false := by
    rw [List.any_eq_false]
    intro s hs
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hs
    cases h : sel c with
    | none => simp
    | some v => simp [hne c hc v h]
  have hm : ∀ l : List IndexQuery, q ∈ l → (l.map sel).mapM (fun s => s) = none := by
    intro l
    induction l with
    | nil => intro h; cases h
    | cons a as ih =>
      intro h
      rcases List.mem_cons.1 h with rfl | h
      · simp [List.mapM_cons, hd]
      · simp [List.mapM_cons, ih h]
  unfold Tag.conjunctionWith
  split
  · rfl
  · simp only [hm cs hq]
    split
    · next h => exact absurd (hany.symm.trans h) (by decide)
    · rfl

/-! ### `query_column`: one column, or one per attribute -/

/-- A query over several attributes goes to one column per attribute: an `AND` intersects them,
an `OR` unites them. -/
theorem queryColumn_multi (x : FalkorDbIndex) (e : EntityType) (l : String) (cs : List IndexQuery)
    (a : String) (rest : List String) (k : String) (hk : k ∈ rest) (hne : k ≠ a) :
    (attrsOf (.and cs) = some (a :: rest) → x.queryColumn e l (.and cs) = x.combineColumns e l cs false) ∧
    (attrsOf (.or cs) = some (a :: rest) → x.queryColumn e l (.or cs) = x.combineColumns e l cs true) := by
  have hany : rest.any (fun k => k != a) = true := List.any_eq_true.2 ⟨k, hk, by simp [hne]⟩
  constructor <;> intro h <;> simp only [FalkorDbIndex.queryColumn, h, hany, ite_true]

/-- A query naming one attribute, however many times, is served by that column alone: its rows are
one lookup of the whole query's selection. -/
theorem queryColumn_same_attribute (x : FalkorDbIndex) (e : EntityType) (l : String) (q : IndexQuery)
    (a : String) (rest : List String) (hat : attrsOf q = some (a :: rest)) (hall : ∀ k ∈ rest, k = a) :
    x.queryColumn e l q = (x.entry e l a).bind (fun en => (Selection.of q).map (fun sel =>
      if en.isBuilding then .error (ScanFilter.one a sel) else .ok (en.index.lookup sel))) := by
  have hany : rest.any (fun k => k != a) = false := by
    rw [List.any_eq_false]; intro k hk; simp [hall k hk]
  unfold FalkorDbIndex.queryColumn
  simp only [hat, hany, Bool.false_eq_true, ite_false]
  cases x.entry e l a with
  | none => rfl
  | some en =>
    cases Selection.of q with
    | none => rfl
    | some sel => by_cases hb : en.isBuilding = true <;> simp [hb]

/-! ### `shares_bool_key`, `may_return_false_hits` -/

/-- **The ambiguous values are exactly those stored under a `Bool`'s key**: the `Bool`s and the numbers
equal to one as a key. No string, list or other number is re-checked. -/
theorem ambiguous_iff_bool_key (d : Value) (hd : d.WF) :
    ambiguousV d = true ↔ ∃ b, encodeNumeric d = encodeNumeric (.bool b) := by
  refine ⟨fun h => ?_, fun ⟨b, h⟩ => falseHit_ambiguous d hd b h⟩
  cases d with
  | bool b => exact ⟨b, rfl⟩
  | int i =>
    simp only [ambiguousV, sharesBoolKey, Bool.false_or, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with rfl | rfl
    · exact ⟨false, by decide⟩
    · exact ⟨true, by decide⟩
  | float f =>
    simp only [ambiguousV, sharesBoolKey, Bool.false_or, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with (rfl | rfl) | rfl
    · exact ⟨false, by decide⟩
    · exact ⟨false, by decide⟩
    · exact ⟨true, by decide⟩
  | _ => simp [ambiguousV, sharesBoolKey] at h

/-- Only an `IN` list (possibly inside `AND`/`OR`) can return false hits: a hit of an equality,
range, `CONTAINS` or distance predicate with nothing staged is kept without a re-check. -/
theorem no_false_hits_outside_in (get : String → Option Value) (holds : Bool) (q : IndexQuery)
    (h : (∃ k v, q = .equal k v) ∨ (∃ k a b c d, q = .range k a b c d) ∨ (∃ k v, q = .arrayContains k v) ∨
      (∃ k a b, q = .point k a b)) : confirmsHit q false get holds = true := by
  apply confirmsHit_exact
  rcases h with ⟨_, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ <;> rfl

/-! ### `tag.rs`: `or_all`, `is_empty_window`, `sorted_keys` -/

/-- The union of string sets is one set holding exactly their strings. -/
theorem orAll_of_sets (ls : List (List String)) :
    ∃ ss, Tag.StrSel.orAll (ls.map Tag.StrSel.set) = .set ss ∧ ∀ s, s ∈ ss ↔ ∃ l ∈ ls, s ∈ l := by
  have hall : ((ls.map Tag.StrSel.set).filter (fun s => !s.isEmpty)).all
      (fun s => match s with | .set _ => true | _ => false) = true := by
    rw [List.all_eq_true]
    intro s hs
    obtain ⟨l, _, rfl⟩ := List.mem_map.1 (List.mem_filter.1 hs).1
    rfl
  refine ⟨_, by unfold Tag.StrSel.orAll; exact ite_eq_left hall, fun s => ?_⟩
  simp only [List.mem_eraseDups, List.mem_mergeSort, List.mem_flatMap, List.mem_filter, List.mem_map]
  constructor
  · rintro ⟨a, ⟨⟨l, hl, rfl⟩, _⟩, hs⟩; exact ⟨l, hl, hs⟩
  · rintro ⟨l, hl, hs⟩
    refine ⟨.set l, ⟨⟨l, hl, rfl⟩, ?_⟩, hs⟩
    cases l with
    | nil => cases hs
    | cons _ _ => simp [Tag.StrSel.isEmpty]

/-- A window from an included string is reported empty exactly when that string is not in it. -/
theorem emptyWindow_incl_lo (lo : String) (hi : Tag.Bnd) :
    Tag.emptyWindow (.incl lo) hi = true ↔ hi.hiOk lo = false := by
  cases hi <;> simp [Tag.emptyWindow, Tag.Bnd.hiOk, Std.not_le, Std.not_lt]

/-- A window up to an included string is reported empty exactly when that string is not in it. -/
theorem emptyWindow_incl_hi (lo : Tag.Bnd) (hi : String) :
    Tag.emptyWindow lo (.incl hi) = true ↔ lo.loOk hi = false := by
  cases lo <;> simp [Tag.emptyWindow, Tag.Bnd.loOk, Std.not_le, Std.not_lt]

/-- **`sorted_keys` gives strictly increasing `(string, doc)` pairs**: sorted and distinct. -/
theorem sortedKeys_strictly_increasing (tuples : List (String × Nat)) :
    (Tag.TI.sortedKeys tuples).Pairwise (fun a b => a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)) := by
  have hle : (tuples.mergeSort (fun a b => decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)))).Pairwise
      (fun a b => decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)) = true) := by
    apply List.pairwise_mergeSort
    · intro a b c h1 h2
      simp only [decide_eq_true_eq] at *
      rcases h1 with h1 | ⟨h1, h1'⟩ <;> rcases h2 with h2 | ⟨h2, h2'⟩
      · exact .inl (String.lt_trans h1 h2)
      · exact .inl (h2 ▸ h1)
      · exact .inl (h1 ▸ h2)
      · exact .inr ⟨h1.trans h2, Nat.le_trans h1' h2'⟩
    · intro a b
      simp only [Bool.or_eq_true, decide_eq_true_eq]
      by_cases h1 : a.1 < b.1
      · exact .inl (.inl h1)
      by_cases h2 : b.1 < a.1
      · exact .inr (.inl h2)
      have h : a.1 = b.1 := String.le_antisymm (Std.not_lt.1  h2) (Std.not_lt.1  h1)
      rcases Nat.le_total a.2 b.2 with h' | h'
      · exact .inl (.inr ⟨h, h'⟩)
      · exact .inr (.inr ⟨h.symm, h'⟩)
  have dd : ∀ (n : Nat) (l : List (String × Nat)), l.length ≤ n →
      l.Pairwise (fun a b => decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)) = true) →
      l.eraseDups.Pairwise (fun a b => a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)) := by
    intro n
    induction n with
    | zero => intro l hl _; cases l with
      | nil => simp
      | cons _ _ => simp at hl
    | succ n ih =>
      intro l hl hp
      cases l with
      | nil => simp
      | cons a as =>
        rw [List.eraseDups_cons, List.pairwise_cons]
        refine ⟨fun b hb => ?_, ih _ ?_ (hp.of_cons.filter _)⟩
        · rw [List.mem_eraseDups, List.mem_filter] at hb
          have hab := List.rel_of_pairwise_cons hp hb.1
          have hne : ¬ b = a := by simpa using hb.2
          simp only [decide_eq_true_eq] at hab
          rcases hab with h | ⟨h, h'⟩
          · exact .inl h
          · refine .inr ⟨h, Nat.lt_of_le_of_ne h' (fun e => hne ?_)⟩
            exact Prod.ext h.symm e.symm
        · exact Nat.le_trans (List.length_filter_le _ _) (by simpa using hl)
  exact dd _ _ (Nat.le_refl _) hle

/-! ### Selections: emptiness and declining -/

/-- Only the empty key set is an empty selection: any other one is looked up. -/
theorem selection_isEmpty_iff (s : Selection) : s.isEmpty = true ↔ s = Selection.empty := by
  cases s with
  | scalars k => cases k <;> simp [Selection.isEmpty, Selection.empty]
  | listsHolding f r => simp [Selection.isEmpty, Selection.empty]

private theorem mapM_declines {α β} (f : α → Option β) (q : α) (hd : f q = none) :
    ∀ l : List α, q ∈ l → (l.map f).mapM (fun s => s) = none := by
  intro l
  induction l with
  | nil => intro h; cases h
  | cons a as ih =>
    intro h
    rcases List.mem_cons.1 h with rfl | h
    · simp [List.mapM_cons, hd]
    · simp [List.mapM_cons, ih h]

/-- The numeric `AND` declines, rather than answering empty, when a member is declined and no member
selects nothing. -/
theorem selection_conjunction_declines (cs : List IndexQuery) (q : IndexQuery) (hq : q ∈ cs)
    (hd : Selection.ofAtom q = none) (hne : ∀ c ∈ cs, ∀ s, Selection.ofAtom c = some s → s.isEmpty = false) :
    Selection.conjunction cs = none := by
  have hany : ((cs.map Selection.ofAtom).any
      (fun s => match s with | some s => s.isEmpty | Option.none => false)) = false := by
    rw [List.any_eq_false]
    intro s hs
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hs
    cases h : Selection.ofAtom c with
    | none => simp
    | some v => simp [hne c hc v h]
  unfold Selection.conjunction
  split
  · rfl
  · simp only [mapM_declines Selection.ofAtom q hd cs hq]
    split
    · next h => exact absurd (hany.symm.trans h) (by decide)
    · rfl

/-- The same for the string and list kinds' `AND`. -/
theorem tag_conjunction_declines (cs : List IndexQuery) (q : IndexQuery) (hq : q ∈ cs)
    (hd : Tag.ofAtomT q = none) (hne : ∀ c ∈ cs, ∀ s, Tag.ofAtomT c = some s → s.isEmpty = false) :
    Tag.conjunctionT cs = none := by
  have hany : ((cs.map Tag.ofAtomT).any
      (fun s => match s with | some s => s.isEmpty | Option.none => false)) = false := by
    rw [List.any_eq_false]
    intro s hs
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hs
    cases h : Tag.ofAtomT c with
    | none => simp
    | some v => simp [hne c hc v h]
  unfold Tag.conjunctionT
  split
  · rfl
  · simp only [mapM_declines Tag.ofAtomT q hd cs hq]
    split
    · next h => exact absurd (hany.symm.trans h) (by decide)
    · rfl

/-! ### `chunks_exact`, staleness, pending writes, catch-up cost -/

/-- **`chunks_exact` covers every full chunk**: nothing but the incomplete tail is left out. -/
theorem chunksExact_covers (n : Nat) (hn : 0 < n) (l : List Value) :
    (chunksExact n hn l).flatten = l.take (n * (l.length / n)) := by
  have go : ∀ (f : Nat) (l : List Value), l.length ≤ f →
      (chunksGo n f l).flatten = l.take (n * (l.length / n)) := by
    intro f
    induction f with
    | zero => intro l hl; cases l with
      | nil => simp [chunksGo]
      | cons _ _ => simp at hl
    | succ f ih =>
      intro l hl
      unfold chunksGo
      split
      · next h =>
        rw [List.flatten_cons, ih _ (by rw [List.length_drop]; omega), List.length_drop]
        have e : l.length / n = (l.length - n) / n + 1 := Nat.div_eq_sub_div hn h
        rw [e, Nat.mul_add, Nat.mul_one, Nat.add_comm (n * _) n, List.take_add]
      · next h => rw [Nat.div_eq_of_lt (by omega)]; simp
  exact go _ _ (Nat.le_refl _)

/-- A writer's fork may be published exactly when it was made from the version now published. -/
theorem isStale_false_iff {R : Type} (pub fork : V R) : isStale pub fork = false ↔ fork.version = pub.version + 1 := by
  unfold isStale
  rw [bne_eq_false_iff_eq]
  exact eq_comm

/-- Staged writes are empty only when neither nodes nor relationships have any. -/
theorem pendingWrites_isEmpty_iff (p : PendingIndexWrites) : p.isEmpty = true ↔ p.nodes = [] ∧ p.edges = [] := by
  simp [PendingIndexWrites.isEmpty, List.isEmpty_iff]

/-- Catching up by inserting costs at least the batch being inserted, so a catch-up limit below the
batch's size refuses it. -/
theorem catchUpWork_insert_ge_batch (written batchLen read : Nat) :
    batchLen ≤ catchUpWork .insert written batchLen read := by simp [catchUpWork]

/-! ### `may_return_false_hits` through `AND`/`OR`, and the confirmed scan ops -/

/-- An `AND` or `OR` may return false hits as soon as one of its members may. -/
theorem mayReturnFalseHits_combinator (cs : List IndexQuery) :
    (mayReturnFalseHits (.and cs) = true ↔ ∃ c ∈ cs, mayReturnFalseHits c = true) ∧
    (mayReturnFalseHits (.or cs) = true ↔ ∃ c ∈ cs, mayReturnFalseHits c = true) := by
  have h : ∀ l : List IndexQuery, mayReturnFalseHitsAny l = true ↔ ∃ c ∈ l, mayReturnFalseHits c = true := by
    intro l
    induction l with
    | nil => simp [mayReturnFalseHitsAny]
    | cons a as ih => simp [mayReturnFalseHitsAny, ih]
  exact ⟨by simpa [mayReturnFalseHits] using h cs, by simpa [mayReturnFalseHits] using h cs⟩

/-- A node index scan confirms the index's rows when false hits are possible **or** an attribute write
is staged; either is enough. -/
theorem nodeScanOpH_confirms (g : G) (label : String) (q : IndexQuery) (staged : Bool)
    (holds confirm extra : Nat → Bool) (rows : List Nat)
    (h : queryIndexNumericNodes g label q = some (.ok rows))
    (hc : mayReturnFalseHits q = true ∨ staged = true) :
    nodeScanOpH g true label q staged holds confirm extra = (rows.filter confirm).filter extra := by
  have : (mayReturnFalseHits q || staged) = true := by simpa using hc
  simp [nodeScanOpH, this, scanOpH, served, h]

/-- The same for a relationship index scan. -/
theorem edgeScanOpH_confirms (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (staged : Bool) (holds confirm extra : Nat × Nat × Nat → Bool) (rows : List (Nat × Nat × Nat))
    (h : queryIndexNumericEdges g ep t q = some (.ok rows))
    (hc : mayReturnFalseHits q = true ∨ staged = true) :
    edgeScanOpH g ep true t q staged holds confirm extra = (rows.filter confirm).filter extra := by
  have : (mayReturnFalseHits q || staged) = true := by simpa using hc
  simp [edgeScanOpH, this, scanOpH, served, h]

/-! ### `group`: one group of members per attribute -/

/-- Adding a member to its attribute's group keeps every other member where it was. -/
theorem pushGroup_mem (acc : List (String × List IndexQuery)) (k k' : String) (child q : IndexQuery) :
    (∃ p ∈ pushGroup acc k child, p.1 = k' ∧ q ∈ p.2) ↔
      (∃ p ∈ acc, p.1 = k' ∧ q ∈ p.2) ∨ (k' = k ∧ q = child) := by
  unfold pushGroup
  split
  · next h =>
    obtain ⟨w, hw, hwk⟩ := List.any_eq_true.1 h
    have hwk : w.1 = k := by simpa using hwk
    constructor
    · rintro ⟨p, hp, hk, hq⟩
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hp
      by_cases e : a.1 = k
      · simp [e] at hk hq
        rcases hq with hq | hq
        · exact .inl ⟨a, ha, e.trans hk, hq⟩
        · exact .inr ⟨hk.symm, hq⟩
      · simp [e] at hk hq; exact .inl ⟨a, ha, hk, hq⟩
    · rintro (⟨a, ha, hk, hq⟩ | ⟨hk, hq⟩)
      · refine ⟨_, List.mem_map.2 ⟨a, ha, rfl⟩, ?_⟩
        by_cases e : a.1 = k
        · simp [e]; exact ⟨e ▸ hk, .inl hq⟩
        · simp [e]; exact ⟨hk, hq⟩
      · exact ⟨_, List.mem_map.2 ⟨w, hw, rfl⟩, by simp [hwk, hk, hq]⟩
  · simp only [List.mem_append, List.mem_singleton]
    constructor
    · rintro ⟨p, hp | rfl, hk, hq⟩
      · exact .inl ⟨p, hp, hk, hq⟩
      · exact .inr ⟨hk.symm, by simpa using hq⟩
    · rintro (⟨p, hp, h⟩ | ⟨hk, hq⟩)
      · exact ⟨p, .inl hp, h⟩
      · exact ⟨(k, [child]), .inr rfl, hk.symm, by simp [hq]⟩

/-- A member naming one attribute, however many times, joins that attribute's group. -/
theorem groupLeaf_one_attribute (acc : List (String × List IndexQuery)) (child : IndexQuery) (k : String)
    (ks : List String) (hat : attrsOf child = some (k :: ks)) (hall : ∀ k' ∈ ks, k' = k) :
    groupLeaf acc child = some (pushGroup acc k child) := by
  have hany : ks.any (fun k' => k' != k) = false := by
    rw [List.any_eq_false]; intro x hx; simp [hall x hx]
  simp [groupLeaf, hat, hany]

/-! ### A column's view of the graph -/

/-- A relationship is in a column exactly when the column's first key names its type; a node when the
column's label is one of its labels. -/
theorem ver_has (g : G) (k : IndexKey) (id : Nat) :
    ((g.ver .relationship k).has id = true ↔ ∃ t, g.types.idxOf? k.1 = some t ∧ g.relType id = t) ∧
    ((g.ver .node k).has id = true ↔ ∃ l, g.labels.idxOf? k.1 = some l ∧ l ∈ g.nodeLabels id) := by
  constructor
  · simp only [G.ver]; cases g.types.idxOf? k.1 <;> simp
  · simp only [G.ver]; cases g.labels.idxOf? k.1 <;> simp

/-- A batch whose index is gone from the version changes nothing and reports that nothing is left
to build. -/
theorem applyBatch_no_index {R : Type} (v : V R) (work : EncodedTuples) (next : Option BuildCursor)
    (h : v.entry = none) : V.applyBatch v work next = (v, false) := by
  simp [V.applyBatch, h]

end NI.Pinned
