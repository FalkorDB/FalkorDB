import FalkorNativeIndex.Build
import FalkorNativeIndex.Query
set_option linter.unusedSimpArgs false

/-!
# Index DDL (`graph_writes.rs`), the graph's index entry points
# (`graph.rs`), the scan routing (`node_by_index_scan.rs`,
# `edge_by_index_scan.rs`), and folded-roots MVCC (`graph.rs`)
-/

namespace NI

/-- **Specification** (no Rust counterpart: `build_column`/`collect_*_entries` became
    batches, `Build.lean`): the `(value, id)` pairs of every node of the label matrix that has `attr`. -/
def collectNodeEntries (g : G) (label attr : String) : List (Value × Nat) :=
  match g.labelNodes label, g.attrId attr with
  | some lm, some idx => lm.filterMap (fun n => (g.nodeAttr n idx).map (fun v => (v, n)))
  | _, _ => []

/-- **Specification**: the `(value, edge_id)` pairs of every edge of the type that has `attr`. -/
def collectEdgeEntries (g : G) (typeName attr : String) : List (Value × Nat) :=
  match g.attrId attr with
  | none => []
  | some idx =>
    let edgeIds := ((g.typeEdges typeName).getD []).map (·.2.2)
    edgeIds.filterMap (fun eid => (g.relAttr eid idx).map (fun v => (v, eid)))

/-- The entries of an entity kind. -/
def collectEntries (g : G) (e : EntityType) (label attr : String) : List (Value × Nat) :=
  match e with
  | .node => collectNodeEntries g label attr
  | .relationship => collectEdgeEntries g label attr

/-- What the graph's matrices are assumed to promise (an assumption about GraphBLAS iteration order,
    taken as a hypothesis, not proven here; the guarantee is the row-major iteration order of
    GraphBLAS's `GxB_Iterator` API, see its User Guide section): the label matrix is iterated in
    strictly ascending row order, a tensor by `(src, dst)`. -/
structure G.Ordered (g : G) : Prop where
  nodes : ∀ label lm, g.labelNodes label = some lm → lm.Pairwise (· < ·)
  edges : ∀ label t, g.typeEdges label = some t → t.Pairwise pairLe

/-- Entity counts fit a `usize` budget (ids are `u64`). -/
structure G.Fits (g : G) : Prop where
  nodes : ∀ label lm, g.labelNodes label = some lm → lm.length ≤ usizeMax
  edges : ∀ label t, g.typeEdges label = some t → t.length ≤ usizeMax

-- RUST graph/src/index/falkordb/graph_writes.rs `finish_build` [PROVEN] finishBuild (one unlimited indexer batch): finishBuild_entry (a column Building from the start ends Ready = from_entries of the live pairs; others untouched), finishBuild_idle (no column, or Ready: nothing changes), finishBuild_fields; createIndex_finish_ready (CREATE INDEX then finish_build of each attribute: every column Ready = from_entries)
/-- `finish_build` (`graph_writes.rs`): one indexer batch with no limit on its size into the column,
    which, if it is `Building`, reaches the end and flips it `Ready`. -/
def finishBuild (g : G) (e : EntityType) (label attr : String) : G :=
  (g.indexerPrepare (.column e (label, attr)) usizeMax).1

-- RUST graph/src/index/falkordb/graph_writes.rs `build_in_one_batch` [PROVEN] buildInOneBatch: buildInOneBatch_entry (the column exists, is Ready, its index = from_entries of the live pairs; others untouched), scan_all
/-- `build_in_one_batch` (`graph_writes.rs`): create the column `Building`, then `finish_build`. -/
def buildInOneBatch (g : G) (e : EntityType) (label attr : String) : G :=
  finishBuild { g with idx := g.idx.createBuilding e label attr } e label attr

/-- `Graph::native_build_total` (`graph.rs`; proven in graph_queries `Index.nativeBuildTotal`): the
    label matrix's `nvals`, or the tensor's `edge_count`, 0 when absent. -/
def G.buildTotal (g : G) : EntityType → String → Nat
  | .node, label => ((g.labelNodes label).getD []).length
  | .relationship, label => ((g.typeEdges label).getD []).length

-- RUST graph/src/index/falkordb/graph_writes.rs `create_index` [PROVEN] createIndex (each column created Building for the background builder, #2355, or Ready and empty when the label has no entity): createIndex_entry, createIndex_entry_building, createIndex_not_ready, createIndex_empty_ready (an empty label's column is Ready = from_entries of the live pairs, none), createIndex_nonrange (Vector: only without the `vector-index` feature; with it, FalkorDbIndex::create_vector_index, proofs/vector_index), createIndex_fields, createIndex_finish_ready
/-- `create_index` (`graph_writes.rs`): each listed attribute's column created `Building`, its cursor at
    the start, for the background builder to fill (`online_build.rs`, the online build, #2355); or
    `Ready` and empty (`create_column`) if the label has no entity. -/
def createIndex (g : G) (t : FalkorDbIndex.IndexType) (e : EntityType) (label : String) (attrs : List String) : G :=
  if t = .range then
    let hasEntities := decide (0 < g.buildTotal e label)
    { g with idx := attrs.foldl (fun x a =>
        if hasEntities then x.createBuilding e label a else x.createNumeric e label a) g.idx }
  else g

/-- Every listed attribute's column built in one unlimited batch each (`build_in_one_batch`): what the RDB load
    builds for a label's Range fields (`populate`, `graph_writes.rs`), and what `create_index` did before
    the online build (#2355). -/
def buildColumns (g : G) (e : EntityType) (label : String) (attrs : List String) : G :=
  attrs.foldl (fun g a => buildInOneBatch g e label a) g

/-- An index field: just its type. -/
structure Field where
  ty : FalkorDbIndex.IndexType

-- RUST graph/src/index/falkordb/graph_writes.rs `populate` [PROVEN] populate: populate_builds (= buildInOneBatch), populate_skips; populate_eq_buildColumns (= buildColumns of the Range fields' attributes), so buildColumns_builds / _ready / _nodeScan_agrees hold for it
/-- `populate` (`graph_writes.rs`). -/
def populate (g : G) (e : EntityType) (label : String) (fields : List (String × List Field)) : G :=
  fields.foldl (fun g af => if af.2.any (fun f => f.ty == .range) then buildInOneBatch g e label af.1 else g) g

theorem collectNodeEntries_spec (g : G) (label attr : String) (v : Value) (n : Nat) :
    (v, n) ∈ collectNodeEntries g label attr ↔
      ∃ lm idx, g.labelNodes label = some lm ∧ g.attrId attr = some idx ∧ n ∈ lm ∧ g.nodeAttr n idx = some v := by
  unfold collectNodeEntries
  cases h1 : g.labelNodes label <;> cases h2 : g.attrId attr <;> simp [Option.map_eq_some_iff]
  constructor
  · rintro ⟨a, ha, w, hw, rfl, rfl⟩; exact ⟨ha, hw⟩
  · rintro ⟨ha, hw⟩; exact ⟨n, ha, v, hw, rfl, rfl⟩

theorem collectEdgeEntries_spec (g : G) (t attr : String) (v : Value) (n : Nat) :
    (v, n) ∈ collectEdgeEntries g t attr ↔
      ∃ idx, g.attrId attr = some idx ∧ n ∈ ((g.typeEdges t).getD []).map (·.2.2) ∧ g.relAttr n idx = some v := by
  unfold collectEdgeEntries
  cases h2 : g.attrId attr with
  | none => simp
  | some idx =>
    simp only [List.mem_filterMap, Option.map_eq_some_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨eid, hmem, w, hw, rfl, rfl⟩; exact ⟨idx, rfl, hmem, hw⟩
    · rintro ⟨i, hi, hmem, hw⟩
      have := Option.some.inj hi; subst this
      exact ⟨n, hmem, v, hw, rfl, rfl⟩

/-! ### A batch of unlimited size reads everything -/

theorem tupleOf_numeric (ix : NumericIndex) (f : Nat → Option Value) (n : Nat) :
    tupleOf (.numeric ix) f n = encodePairs (match f n with | some v => [(v, n)] | none => []) := by
  unfold tupleOf encodePairs
  cases f n with
  | none => simp
  | some v => cases hv : encodeNumeric v <;> simp [IndexColumn.encodeValue, hv]

theorem encodePairs_filterMap (ix : NumericIndex) (f : Nat → Option Value) :
    ∀ ids : List Nat, encodePairs (ids.filterMap (fun n => (f n).map (fun v => (v, n)))) =
      ids.flatMap (tupleOf (.numeric ix) f) := by
  intro ids
  induction ids with
  | nil => simp [encodePairs]
  | cons n ns ih =>
    rw [List.flatMap_cons, ← ih, tupleOf_numeric]
    cases hf : f n with
    | none => simp [hf, encodePairs, List.filterMap_cons]
    | some v => simp [hf, encodePairs, List.filterMap_cons]; cases encodeNumeric v <;> simp

theorem tupleOfArr_numeric (ix : NumericIndex) (f : Nat → Option Value) (n : Nat) :
    tupleOfArr (.numeric ix) f n = encodeArrayPairs (match f n with | some v => [(v, n)] | none => []) := by
  unfold tupleOfArr encodeArrayPairs
  cases f n with
  | none => simp
  | some v => cases v <;> simp [arrayKeys]

theorem encodeArrayPairs_filterMap (ix : NumericIndex) (f : Nat → Option Value) :
    ∀ ids : List Nat, encodeArrayPairs (ids.filterMap (fun n => (f n).map (fun v => (v, n)))) =
      ids.flatMap (tupleOfArr (.numeric ix) f) := by
  intro ids
  induction ids with
  | nil => simp [encodeArrayPairs]
  | cons n ns ih =>
    rw [List.flatMap_cons, ← ih, tupleOfArr_numeric]
    cases hf : f n with
    | none => simp [hf, encodeArrayPairs, List.filterMap_cons]
    | some v => simp [hf, encodeArrayPairs, List.filterMap_cons]

theorem edgeLoop_all_array (budget : Nat) (index : Nat → EncodedTuples → EncodedTuples) (f : Nat → List Nat)
    (hidx : ∀ e out, (index e out).array = out.array ++ f e) :
    ∀ (es : List (Nat × Nat × Nat)) (read : Nat) (out : EncodedTuples), read + es.length ≤ budget →
      (edgeLoop budget index read es out).1.array = out.array ++ es.flatMap (fun e => f e.2.2) := by
  intro es
  induction es with
  | nil => intro read out _; simp [edgeLoop]
  | cons x es ih =>
    intro read out hb
    obtain ⟨s, d, eid⟩ := x
    simp only [List.length_cons] at hb
    have hr : read < budget := by omega
    by_cases h1 : read + 1 = budget
    · have hes : es = [] := by
        cases es with
        | nil => rfl
        | cons _ _ => simp at hb; omega
      subst hes
      simp [edgeLoop, hr, h1, hidx]
    · have := ih (read + 1) (index eid out) (by omega)
      simp only [edgeLoop, hr, h1, ite_true, ite_false]
      rw [this, hidx]; simp [List.append_assoc]

theorem edgeLoop_all (budget : Nat) (index : Nat → EncodedTuples → EncodedTuples) (f : Nat → List Nat)
    (hidx : ∀ e out, (index e out).scalar = out.scalar ++ f e) :
    ∀ (es : List (Nat × Nat × Nat)) (read : Nat) (out : EncodedTuples), read + es.length ≤ budget →
      (edgeLoop budget index read es out).2 = [] ∧
      (edgeLoop budget index read es out).1.scalar = out.scalar ++ es.flatMap (fun e => f e.2.2) := by
  intro es
  induction es with
  | nil => intro read out _; simp [edgeLoop]
  | cons x es ih =>
    intro read out hb
    obtain ⟨s, d, eid⟩ := x
    simp only [List.length_cons] at hb
    have hr : read < budget := by omega
    by_cases h1 : read + 1 = budget
    · have hes : es = [] := by
        cases es with
        | nil => rfl
        | cons _ _ => simp at hb; omega
      subst hes
      simp [edgeLoop, hr, h1, hidx]
    · have := ih (read + 1) (index eid out) (by omega)
      simp only [edgeLoop, hr, h1, ite_true, ite_false]
      refine ⟨this.1, ?_⟩
      rw [this.2, hidx]; simp [List.append_assoc]

theorem dropWhile_none {α} (p : α → Bool) (l : List α) (h : ∀ x ∈ l, p x = false) : l.dropWhile p = l := by
  cases l with
  | nil => rfl
  | cons x xs => simp [List.dropWhile_cons, h x (by simp)]

/-- A node batch from the start with a budget that covers the label reads every node, and ends. -/
theorem scanNodes_all (g : G) (hf : g.Fits) (label attr : String) (ix : NumericIndex) :
    (scanNodes g label attr 0 usizeMax (.numeric ix) EncodedTuples.empty).1.scalar =
      encodePairs (collectNodeEntries g label attr) ∧
    (scanNodes g label attr 0 usizeMax (.numeric ix) EncodedTuples.empty).2 = none := by
  cases hl : g.labelNodes label with
  | none => simp [scanNodes_missing g label attr 0 usizeMax _ _ (Or.inl hl), collectNodeEntries, hl, encodePairs, EncodedTuples.empty]
  | some lm =>
    cases ha : g.attrId attr with
    | none => simp [scanNodes_missing g label attr 0 usizeMax _ _ (Or.inr ha), collectNodeEntries, hl, ha, encodePairs, EncodedTuples.empty]
    | some idx =>
      obtain ⟨h1, h2⟩ := scanNodes_tuples g label attr 0 usizeMax (.numeric ix) EncodedTuples.empty lm idx hl ha
      have hlen := hf.nodes label lm hl
      have hn : nodesFrom lm 0 = lm := by simp [nodesFrom]
      rw [hn] at h1 h2
      rw [List.take_of_length_le hlen] at h1
      rw [List.drop_of_length_le hlen] at h2
      refine ⟨?_, by simpa using h2⟩
      rw [h1]
      simp only [collectNodeEntries, hl, ha, EncodedTuples.empty, List.nil_append]
      exact (encodePairs_filterMap ix _ lm).symm

/-- ... and its array tuples are a list value's elements. -/
theorem scanNodes_all_array (g : G) (hf : g.Fits) (label attr : String) (ix : NumericIndex) :
    (scanNodes g label attr 0 usizeMax (.numeric ix) EncodedTuples.empty).1.array =
      encodeArrayPairs (collectNodeEntries g label attr) := by
  cases hl : g.labelNodes label with
  | none => simp [scanNodes_missing g label attr 0 usizeMax _ _ (Or.inl hl), collectNodeEntries, hl, encodeArrayPairs, EncodedTuples.empty]
  | some lm =>
    cases ha : g.attrId attr with
    | none => simp [scanNodes_missing g label attr 0 usizeMax _ _ (Or.inr ha), collectNodeEntries, hl, ha, encodeArrayPairs, EncodedTuples.empty]
    | some idx =>
      have h1 := scanNodes_tuples_array g label attr 0 usizeMax (.numeric ix) EncodedTuples.empty lm idx hl ha
      have hlen := hf.nodes label lm hl
      have hn : nodesFrom lm 0 = lm := by simp [nodesFrom]
      rw [hn] at h1
      rw [List.take_of_length_le hlen] at h1
      rw [h1]
      simp only [collectNodeEntries, hl, ha, EncodedTuples.empty, List.nil_append]
      exact (encodeArrayPairs_filterMap ix _ lm).symm

/-- An edge batch from the first pair with a budget that covers the type reads every edge, and ends. -/
theorem scanEdges_all (g : G) (hf : g.Fits) (label attr : String) (ix : NumericIndex) :
    (scanEdges g label attr 0 0 usizeMax (.numeric ix) EncodedTuples.empty).1.scalar =
      encodePairs (collectEdgeEntries g label attr) ∧
    (scanEdges g label attr 0 0 usizeMax (.numeric ix) EncodedTuples.empty).2 = none := by
  have hcol : g.typeEdges label = none → collectEdgeEntries g label attr = [] := by
    intro h; unfold collectEdgeEntries; cases g.attrId attr <;> simp [h]
  cases hl : g.typeEdges label with
  | none => simp [scanEdges_missing g label attr 0 0 usizeMax _ _ (Or.inl hl), hcol hl, encodePairs, EncodedTuples.empty]
  | some t =>
    cases ha : g.attrId attr with
    | none => simp [scanEdges_missing g label attr 0 0 usizeMax _ _ (Or.inr ha), collectEdgeEntries, hl, ha, encodePairs, EncodedTuples.empty]
    | some idx =>
      have hlen := hf.edges label t hl
      have hfilter : t.filter (fun e => decide (0 ≤ e.1)) = t := by simp
      have hdrop : skipEdges t 0 0 = t := by
        unfold skipEdges; rw [hfilter]; exact dropWhile_none _ _ (by intro x _; simp [skipP])
      obtain ⟨h1, h2⟩ := edgeLoop_all usizeMax
        (fun (eid : Nat) (out : EncodedTuples) => pushAttr (.numeric ix) (fun e => g.relAttr e idx) out eid)
        (tupleOf (.numeric ix) (fun e => g.relAttr e idx)) (fun e out => pushAttr_scalar _ _ _ _) t 0
        EncodedTuples.empty (by simpa using hlen)
      simp only [scanEdges, hl, ha, hdrop]
      refine ⟨?_, by simp [h1]⟩
      rw [h2]
      simp only [collectEdgeEntries, hl, ha, Option.getD_some, EncodedTuples.empty, List.nil_append]
      rw [encodePairs_filterMap ix _ (t.map (·.2.2)), List.flatMap_map]

theorem scanEdges_all_array (g : G) (hf : g.Fits) (label attr : String) (ix : NumericIndex) :
    (scanEdges g label attr 0 0 usizeMax (.numeric ix) EncodedTuples.empty).1.array =
      encodeArrayPairs (collectEdgeEntries g label attr) := by
  have hcol : g.typeEdges label = none → collectEdgeEntries g label attr = [] := by
    intro h; unfold collectEdgeEntries; cases g.attrId attr <;> simp [h]
  cases hl : g.typeEdges label with
  | none => simp [scanEdges_missing g label attr 0 0 usizeMax _ _ (Or.inl hl), hcol hl, encodeArrayPairs, EncodedTuples.empty]
  | some t =>
    cases ha : g.attrId attr with
    | none => simp [scanEdges_missing g label attr 0 0 usizeMax _ _ (Or.inr ha), collectEdgeEntries, hl, ha, encodeArrayPairs, EncodedTuples.empty]
    | some idx =>
      have hlen := hf.edges label t hl
      have hfilter : t.filter (fun e => decide (0 ≤ e.1)) = t := by simp
      have hdrop : skipEdges t 0 0 = t := by
        unfold skipEdges; rw [hfilter]; exact dropWhile_none _ _ (by intro x _; simp [skipP])
      have h2 := edgeLoop_all_array usizeMax
        (fun (eid : Nat) (out : EncodedTuples) => pushAttr (.numeric ix) (fun e => g.relAttr e idx) out eid)
        (tupleOfArr (.numeric ix) (fun e => g.relAttr e idx)) (fun e out => pushAttr_array _ _ _ _) t 0
        EncodedTuples.empty (by simpa using hlen)
      simp only [scanEdges, hl, ha, hdrop]
      rw [h2]
      simp only [collectEdgeEntries, hl, ha, Option.getD_some, EncodedTuples.empty, List.nil_append]
      rw [encodeArrayPairs_filterMap ix _ (t.map (·.2.2)), List.flatMap_map]

theorem prepareBatch_building (g : G) (e : EntityType) (k : IndexKey) (budget : Nat) (c : IndexColumn)
    (from_ : BuildCursor) (h : g.idx.entry e k.1 k.2 = some ⟨c, .building from_⟩) :
    g.prepareBatch e k budget =
      ({ g with idx := g.idx.setEntry e k (⟨(c.addEncoded (c.indexerRead g (e, k) from_ budget).1).1,
            (match (c.indexerRead g (e, k) from_ budget).2 with | none => .ready | some n => .building n)⟩ : IndexEntry) },
        true) := by
  unfold G.prepareBatch FalkorDbIndex.applyIndexerBatch
  rw [h]
  simp [IndexEntry.cursor, IndexEntry.indexerApply, IndexEntry.isBuilding, h]
  try rfl

/-- **A batch changes nothing on a column that is gone, `Ready` or otherwise not `Building`.** -/
theorem prepareBatch_idle (g : G) (e : EntityType) (k : IndexKey) (budget : Nat)
    (h : g.idx.entry e k.1 k.2 = none ∨ ∃ c, g.idx.entry e k.1 k.2 = some ⟨c, .ready⟩) :
    g.prepareBatch e k budget = (g, false) := by
  unfold G.prepareBatch
  rcases h with h | ⟨c, h⟩ <;> simp [h, IndexEntry.cursor]

theorem entry_setEntry (x : FalkorDbIndex) (e e' : EntityType) (k : IndexKey) (en : IndexEntry) (l' a' : String) :
    (x.setEntry e k en).entry e' l' a' =
      if e = e' ∧ k = (l', a') then (x.entry e k.1 k.2).map (fun _ => en) else x.entry e' l' a' := by
  unfold FalkorDbIndex.setEntry FalkorDbIndex.columnsMut FalkorDbIndex.entry
  rw [columns_setColumns]
  by_cases h : e = e'
  · subst h; simp only [ite_true, true_and, hmGet_update]
    by_cases hk : k = (l', a')
    · subst hk; simp
    · simp [hk]
  · simp [h]

theorem sortDedup_idem (l : List Nat) : sortDedup (sortDedup l) = sortDedup l :=
  (sortDedup_unique (sortDedup l) (sortDedup l) (sortDedup_spec l).1 (fun _ => Iff.rfl)).symm

/-- The whole-column batch of a fresh column: every entity's tuple, sorted and unique, and no cursor
    (the scan reached the end). -/
theorem scan_all (g : G) (hf : g.Fits) (e : EntityType) (label attr : String) :
    scan g label attr (BuildCursor.new e) usizeMax (.numeric NumericIndex.new) =
      (⟨sortDedup (encodePairs (collectEntries g e label attr)),
        sortDedup (encodeArrayPairs (collectEntries g e label attr))⟩, none) := by
  cases e with
  | node =>
    obtain ⟨t1, t2⟩ := scanNodes_all g hf label attr NumericIndex.new
    unfold scan BuildCursor.new
    simp only [t2, Option.map_none]
    congr 1
    unfold EncodedTuples.sortDedup
    rw [t1, scanNodes_all_array g hf label attr NumericIndex.new]; rfl
  | relationship =>
    obtain ⟨t1, t2⟩ := scanEdges_all g hf label attr NumericIndex.new
    unfold scan BuildCursor.new
    simp only [t2, Option.map_none]
    congr 1
    unfold EncodedTuples.sortDedup
    rw [t1, scanEdges_all_array g hf label attr NumericIndex.new]; rfl

theorem addTree_nil (n : List Nat) : addTree [] n = n := by
  unfold addTree
  by_cases h : n.isEmpty = true
  · have : n = [] := List.isEmpty_iff.1 h
    subst this; simp
  · simp [h, tIsEmpty, tFromSorted]

/-- **`finish_build` builds a column `Building` from the start**: afterwards it is `Ready`, and its
    index is `from_entries` of the label's live `(value, id)` pairs. Other columns are untouched. -/
theorem finishBuild_entry (g : G) (hf : g.Fits) (e : EntityType) (label attr : String)
    (h : g.idx.entry e label attr = some ⟨.numeric NumericIndex.new, .building (BuildCursor.new e)⟩)
    (e' : EntityType) (l a : String) :
    (finishBuild g e label attr).idx.entry e' l a =
      if e = e' ∧ (label, attr) = (l, a) then
        some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label attr)), .ready⟩
      else g.idx.entry e' l a := by
  unfold finishBuild G.indexerPrepare
  have hscan : (IndexColumn.numeric NumericIndex.new).indexerRead g (e, (label, attr)) (BuildCursor.new e) usizeMax =
      (⟨sortDedup (encodePairs (collectEntries g e label attr)),
        sortDedup (encodeArrayPairs (collectEntries g e label attr))⟩, none) := scan_all g hf e label attr
  simp only
  rw [prepareBatch_building _ e (label, attr) usizeMax _ _ h, hscan]
  show (g.idx.setEntry e (label, attr) _).entry e' l a = _
  rw [entry_setEntry]
  by_cases hk : e = e' ∧ (label, attr) = (l, a)
  · rw [ite_eq_left hk, ite_eq_left hk]
    simp only [h, Option.map_some]
    congr 1
    simp only [IndexColumn.addEncoded, NumericIndex.addEncoded, EncodedTuples.sortDedup, sortDedup_idem,
      NumericIndex.new, NumericIndex.addTrees, addTree_nil, NumericIndex.fromEntries, tFromSorted]
  · rw [ite_eq_right hk, ite_eq_right hk]

/-- `finish_build` changes nothing on a column that is gone or already `Ready` (an empty label's
    column, which `create_index` made `Ready`). -/
theorem finishBuild_idle (g : G) (e : EntityType) (label attr : String)
    (h : g.idx.entry e label attr = none ∨ ∃ c, g.idx.entry e label attr = some ⟨c, .ready⟩) :
    finishBuild g e label attr = g := by
  unfold finishBuild G.indexerPrepare
  simp only
  rw [prepareBatch_idle g e (label, attr) usizeMax h]

/-- **`build_in_one_batch` builds the column**: afterwards it exists, is `Ready`, and its index is
    `from_entries` of the label's live `(value, id)` pairs (`collect*_entries`), so every theorem about
    a column built from the live graph (`range_agrees`, `point_agrees`, `inList_agrees`) applies. Other
    columns are untouched. -/
theorem buildInOneBatch_entry (g : G) (hf : g.Fits) (e : EntityType) (label attr : String) (e' : EntityType)
    (l a : String) :
    (buildInOneBatch g e label attr).idx.entry e' l a =
      if e = e' ∧ (label, attr) = (l, a) then
        some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label attr)), .ready⟩
      else g.idx.entry e' l a := by
  unfold buildInOneBatch
  rw [finishBuild_entry { g with idx := g.idx.createBuilding e label attr } ⟨hf.nodes, hf.edges⟩ e label attr
    (entry_createBuilding g.idx e label attr)]
  by_cases hk : e = e' ∧ (label, attr) = (l, a)
  · rw [ite_eq_left hk, ite_eq_left hk]; rfl
  · rw [ite_eq_right hk, ite_eq_right hk]
    show (g.idx.createBuilding e label attr).entry e' l a = _
    unfold FalkorDbIndex.createBuilding
    rw [entry_insertColumn, ite_eq_right hk]

theorem createIndex_nonrange (g : G) (t : FalkorDbIndex.IndexType) (h : t ≠ .range) (e l attrs) :
    createIndex g t e l attrs = g := by simp [createIndex, h]

/-- `create_index` changes only the index: the graph's data is as it was. -/
theorem createIndex_fields (g : G) (e : EntityType) (label : String) (attrs : List String) :
    ∃ i, createIndex g .range e label attrs = { g with idx := i } := by
  simp only [createIndex, ↓reduceIte]; exact ⟨_, rfl⟩

theorem foldInsert_entry (e : EntityType) (label : String) (c : IndexColumn) (st : BuildState) :
    ∀ (attrs : List String) (x : FalkorDbIndex) (e' : EntityType) (l a : String),
      (attrs.foldl (fun x a => x.insertColumn e label a c st) x).entry e' l a =
        if e = e' ∧ l = label ∧ a ∈ attrs then some ⟨c, st⟩ else x.entry e' l a := by
  intro attrs
  induction attrs with
  | nil => intro x e' l a; simp
  | cons b bs ih =>
    intro x e' l a
    simp only [List.foldl_cons]
    rw [ih, entry_insertColumn]
    by_cases he : e = e' <;> by_cases hl : l = label <;> by_cases hab : a = b <;> by_cases hbs : a ∈ bs <;>
      simp_all [eq_comm]

/-- Each column `create_index` lists is created empty: `Building`, its cursor at the start, if the label
    has an entity, else `Ready`; every other column is as it was. -/
theorem createIndex_entry (g : G) (e : EntityType) (label : String) (attrs : List String) (e' : EntityType)
    (l a : String) :
    (createIndex g .range e label attrs).idx.entry e' l a =
      if e = e' ∧ l = label ∧ a ∈ attrs then
        some ⟨.numeric NumericIndex.new,
          if 0 < g.buildTotal e label then .building (BuildCursor.new e) else .ready⟩
      else g.idx.entry e' l a := by
  simp only [createIndex, ↓reduceIte]
  by_cases hpos : 0 < g.buildTotal e label
  · simp only [hpos, decide_true, ite_true]
    exact foldInsert_entry e label _ _ attrs g.idx e' l a
  · simp only [hpos, decide_false, ite_false, Bool.false_eq_true]
    exact foldInsert_entry e label _ _ attrs g.idx e' l a

/-- On a label with an entity, each column `create_index` lists is created `Building`, empty, its
    cursor at the start; every other column is as it was. -/
theorem createIndex_entry_building (g : G) (e : EntityType) (label : String) (attrs : List String)
    (hne : 0 < g.buildTotal e label) (e' : EntityType) (l a : String) :
    (createIndex g .range e label attrs).idx.entry e' l a =
      if e = e' ∧ l = label ∧ a ∈ attrs then some ⟨.numeric NumericIndex.new, .building (BuildCursor.new e)⟩
      else g.idx.entry e' l a := by
  rw [createIndex_entry]; simp only [hne, ite_true]

/-- ... so a column `create_index` creates on a label with an entity serves no reads until its build
    is over: `readyNumeric` declines it, and the planner and the scan operators scan instead. -/
theorem createIndex_not_ready (g : G) (e : EntityType) (label : String) (attrs : List String) (a : String)
    (h : a ∈ attrs) (hne : 0 < g.buildTotal e label) :
    (createIndex g .range e label attrs).idx.readyNumeric e label a = none := by
  unfold FalkorDbIndex.readyNumeric
  rw [createIndex_entry_building g e label attrs hne]
  simp [h, IndexEntry.isBuilding]

/-- A label with no entity has no live pair. -/
theorem collectEntries_empty (g : G) (e : EntityType) (label attr : String) (hz : g.buildTotal e label = 0) :
    collectEntries g e label attr = [] := by
  cases e with
  | node =>
    simp only [collectEntries, collectNodeEntries]
    cases hl : g.labelNodes label with
    | none => simp
    | some lm =>
      have : lm = [] := by simpa [G.buildTotal, hl] using hz
      subst this
      cases g.attrId attr <;> simp
  | relationship =>
    simp only [collectEntries, collectEdgeEntries]
    have : (g.typeEdges label).getD [] = [] := List.eq_nil_of_length_eq_zero (by simpa [G.buildTotal] using hz)
    cases g.attrId attr <;> simp [this]

theorem fromEntries_nil : NumericIndex.fromEntries [] = NumericIndex.new := rfl

/-- **An empty label's column serves reads at once, and correctly**: it is `Ready`, and what
    `readyNumeric` serves is `from_entries` of the label's live pairs (there are none), exactly what a
    finished build holds (`buildInOneBatch_entry`). -/
theorem createIndex_empty_ready (g : G) (e : EntityType) (label : String) (attrs : List String) (a : String)
    (h : a ∈ attrs) (hz : g.buildTotal e label = 0) :
    (createIndex g .range e label attrs).idx.readyNumeric e label a =
      some (NumericIndex.fromEntries (collectEntries g e label a)) := by
  unfold FalkorDbIndex.readyNumeric
  rw [createIndex_entry, collectEntries_empty g e label a hz, fromEntries_nil]
  simp [h, hz, IndexEntry.isBuilding, IndexColumn.ix]

/-- `finish_build` changes the index only (graph data, hence `Fits`, are kept). -/
theorem finishBuild_fields (g : G) (e : EntityType) (label attr : String) :
    ∃ i, finishBuild g e label attr = { g with idx := i } := by
  unfold finishBuild G.indexerPrepare
  simp only
  unfold G.prepareBatch
  split
  · exact ⟨_, rfl⟩
  · split
    · exact ⟨_, rfl⟩
    · exact ⟨_, rfl⟩

/-- One `finish_build` of a listed attribute, from a state where every listed column is still as
    `create_index` left it on a label with an entity or already built: its column is built, the
    others keep their entry, and the graph data is `g`'s. -/
theorem finishBuild_step (g : G) (hf : g.Fits) (e : EntityType) (label : String) (attrs : List String)
    (i : FalkorDbIndex) (c : String) (hc : c ∈ attrs)
    (hq : ∀ b ∈ attrs, i.entry e label b = some ⟨.numeric NumericIndex.new, .building (BuildCursor.new e)⟩ ∨
      i.entry e label b = some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label b)), .ready⟩) :
    ∃ i', finishBuild { g with idx := i } e label c = { g with idx := i' } ∧
      i'.entry e label c = some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label c)), .ready⟩ ∧
      ∀ b, b ≠ c → i'.entry e label b = i.entry e label b := by
  obtain ⟨i', hi'⟩ := finishBuild_fields { g with idx := i } e label c
  refine ⟨i', hi', ?_⟩
  rcases hq c hc with hB | hR
  · have key := finishBuild_entry { g with idx := i } ⟨hf.nodes, hf.edges⟩ e label c hB
    rw [hi'] at key
    refine ⟨?_, fun b hb => ?_⟩
    · have := key e label c; simp only [and_self, ite_true] at this; exact this
    · have := key e label b
      have hk : ¬ (e = e ∧ (label, c) = (label, b)) := fun h => hb (by simp at h; exact h.symm)
      rw [ite_eq_right hk] at this; exact this
  · have hid := finishBuild_idle { g with idx := i } e label c (Or.inr ⟨_, hR⟩)
    rw [hid] at hi'
    have : i' = i := by cases hi'; rfl
    subst this
    exact ⟨hR, fun _ _ => rfl⟩

/-- **CREATE INDEX with `finish_index_builds`** (`index_ddl.rs`, a caller that keeps the global lock):
    `create_index` then `finish_build` of each attribute leaves every listed column `Ready`, holding
    `from_entries` of the label's live pairs, whether the label had an entity or not. -/
theorem createIndex_finish_ready (g : G) (hf : g.Fits) (e : EntityType) (label : String) (attrs : List String)
    (a : String) (h : a ∈ attrs) :
    (attrs.foldl (fun y b => finishBuild y e label b) (createIndex g .range e label attrs)).idx.readyNumeric
        e label a = some (NumericIndex.fromEntries (collectEntries g e label a)) := by
  let B : Option IndexEntry := some ⟨.numeric NumericIndex.new, .building (BuildCursor.new e)⟩
  let R : String → Option IndexEntry :=
    fun b => some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label b)), .ready⟩
  have main : ∀ (L : List String), (∀ c ∈ L, c ∈ attrs) → ∀ (i : FalkorDbIndex),
      (∀ b ∈ attrs, i.entry e label b = B ∨ i.entry e label b = R b) →
      ∃ i', L.foldl (fun y b => finishBuild y e label b) { g with idx := i } = { g with idx := i' } ∧
        (∀ b ∈ attrs, i'.entry e label b = B ∨ i'.entry e label b = R b) ∧
        ∀ b, (b ∈ L ∨ i.entry e label b = R b) → i'.entry e label b = R b := by
    intro L
    induction L with
    | nil =>
      intro _ i hq
      refine ⟨i, rfl, hq, fun b hb => ?_⟩
      rcases hb with hb | hb
      · simp at hb
      · exact hb
    | cons c cs ih =>
      intro hL i hq
      have hc : c ∈ attrs := hL c List.mem_cons_self
      obtain ⟨i1, h1, hc1, hk1⟩ := finishBuild_step g hf e label attrs i c hc hq
      have hq1 : ∀ b ∈ attrs, i1.entry e label b = B ∨ i1.entry e label b = R b := by
        intro b hb
        by_cases hbc : b = c
        · subst hbc; exact Or.inr hc1
        · rw [hk1 b hbc]; exact hq b hb
      obtain ⟨i2, h2, hq2, hr2⟩ := ih (fun x hx => hL x (List.mem_cons_of_mem _ hx)) i1 hq1
      refine ⟨i2, ?_, hq2, fun b hb => hr2 b ?_⟩
      · simp only [List.foldl_cons]; rw [h1, h2]
      · by_cases hbc : b = c
        · subst hbc; exact Or.inr hc1
        · rcases hb with hb | hb
          · exact Or.inl (by simp [hbc] at hb; exact hb)
          · exact Or.inr (by rw [hk1 b hbc]; exact hb)
  obtain ⟨i0, h0⟩ := createIndex_fields g e label attrs
  have hq0 : ∀ b ∈ attrs, i0.entry e label b = B ∨ i0.entry e label b = R b := by
    intro b hb
    have := createIndex_entry g e label attrs e label b
    rw [h0] at this
    simp only [hb, and_self, ite_true] at this
    rw [this]
    by_cases hpos : 0 < g.buildTotal e label
    · left; simp [hpos, B]
    · right
      have hz : g.buildTotal e label = 0 := by omega
      simp only [hpos, ite_false, R, collectEntries_empty g e label b hz, fromEntries_nil]
  obtain ⟨i', h', _, hr⟩ := main attrs (fun _ h => h) i0 hq0
  rw [h0, h']
  unfold FalkorDbIndex.readyNumeric
  show (i'.entry e label a).bind _ = _
  rw [hr a (Or.inl h)]
  simp [R, IndexEntry.isBuilding, IndexColumn.ix]

/-- A build changes the index only (graph data, hence `Fits`, are kept). -/
theorem buildInOneBatch_fields (g : G) (e : EntityType) (label attr : String) :
    ∃ i, buildInOneBatch g e label attr = { g with idx := i } := by
  unfold buildInOneBatch
  obtain ⟨i, hi⟩ := finishBuild_fields { g with idx := g.idx.createBuilding e label attr } e label attr
  exact ⟨i, by rw [hi]⟩

theorem fits_of_fields (g g' : G) (hf : g.Fits) (h1 : g'.labelNodes = g.labelNodes) (h2 : g'.typeEdges = g.typeEdges) :
    g'.Fits := ⟨fun l lm h => hf.nodes l lm (by rw [← h1]; exact h), fun l t h => hf.edges l t (by rw [← h2]; exact h)⟩

theorem buildInOneBatch_fits (g : G) (hf : g.Fits) (e : EntityType) (label attr : String) :
    (buildInOneBatch g e label attr).Fits := by
  obtain ⟨i, hi⟩ := buildInOneBatch_fields g e label attr
  rw [hi]; exact fits_of_fields g _ hf rfl rfl

/-- Building a list of columns changes the index only. -/
theorem foldBuild_fields (e : EntityType) (label : String) :
    ∀ (ys : List String) (y : G), ∃ i, ys.foldl (fun g a => buildInOneBatch g e label a) y = { y with idx := i } := by
  intro ys; induction ys with
  | nil => intro y; exact ⟨_, rfl⟩
  | cons z zs ih =>
    intro y; simp only [List.foldl_cons]
    obtain ⟨i, hi⟩ := buildInOneBatch_fields y e label z
    obtain ⟨j, hj⟩ := ih (buildInOneBatch y e label z)
    refine ⟨j, ?_⟩; rw [hj, hi]

theorem buildColumns_fields (g : G) (e : EntityType) (label : String) (attrs : List String) :
    ∃ i, buildColumns g e label attrs = { g with idx := i } := by
  unfold buildColumns; exact foldBuild_fields e label attrs g

/-- `buildColumns` builds every listed attribute's column from the live graph, each `Ready` (later
    builds of *other* attributes do not disturb it; the graph data read is unchanged by building). -/
theorem buildColumns_builds (g : G) (hf : g.Fits) (e : EntityType) (label : String) :
    ∀ (attrs : List String) (a : String), a ∈ attrs →
      (buildColumns g e label attrs).idx.entry e label a =
        some ⟨.numeric (NumericIndex.fromEntries (collectEntries g e label a)), .ready⟩ := by
  intro attrs
  unfold buildColumns
  have data := foldBuild_fields e label
  have fitsF : ∀ (ys : List String) (y : G), y.Fits → (ys.foldl (fun g a => buildInOneBatch g e label a) y).Fits := by
    intro ys y hy; obtain ⟨i, hi⟩ := data ys y; rw [hi]; exact fits_of_fields y _ hy rfl rfl
  have keep : ∀ (ys : List String) (y : G), y.Fits → ∀ (a : String), a ∉ ys →
      (ys.foldl (fun g a => buildInOneBatch g e label a) y).idx.entry e label a = y.idx.entry e label a := by
    intro ys; induction ys with
    | nil => intro y _ a _; rfl
    | cons z zs ih =>
      intro y hy a ha
      simp only [List.foldl_cons]
      rw [ih _ (buildInOneBatch_fits y hy e label z) a (fun h => ha (List.mem_cons_of_mem _ h)),
        buildInOneBatch_entry y hy]
      have : z ≠ a := fun h => ha (h ▸ List.mem_cons_self)
      simp [this]
  have hcoll : ∀ (y y' : G) (a : String), y'.labelNodes = y.labelNodes → y'.typeEdges = y.typeEdges →
      y'.attrNames = y.attrNames → y'.nodeAttr = y.nodeAttr → y'.relAttr = y.relAttr →
      collectEntries y' e label a = collectEntries y e label a := by
    intro y y' a h1 h2 h3 h4 h5
    cases e <;> simp [collectEntries, collectNodeEntries, collectEdgeEntries, G.attrId, h1, h2, h3, h4, h5]
  induction attrs generalizing g with
  | nil => intro a h; simp at h
  | cons b bs ih =>
    intro a h
    simp only [List.foldl_cons]
    have hf1 := buildInOneBatch_fits g hf e label b
    by_cases hb : a ∈ bs
    · rw [ih _ hf1 a hb]
      obtain ⟨i, hi⟩ := buildInOneBatch_fields g e label b
      rw [hcoll g _ a (by rw [hi]) (by rw [hi]) (by rw [hi]) (by rw [hi]) (by rw [hi])]
    · have : a = b := by simp at h; exact h.resolve_right hb
      subst this
      rw [keep bs _ hf1 a hb, buildInOneBatch_entry g hf]
      simp

/-- ... so a column `buildColumns` built serves reads: it is `Ready`, and `readyNumeric` is its
    `from_entries` index. -/
theorem buildColumns_ready (g : G) (hf : g.Fits) (e : EntityType) (label : String) (attrs : List String) (a : String)
    (h : a ∈ attrs) :
    (buildColumns g e label attrs).idx.readyNumeric e label a =
      some (NumericIndex.fromEntries (collectEntries g e label a)) := by
  unfold FalkorDbIndex.readyNumeric
  rw [buildColumns_builds g hf e label attrs a h]
  simp [IndexEntry.isBuilding, IndexColumn.ix]

/-- `populate` builds a column exactly for the attributes with a Range field. -/
theorem populate_skips (g : G) (e : EntityType) (label : String) (af : String × List Field)
    (h : af.2.any (fun f => f.ty == .range) = false) : populate g e label [af] = g := by
  unfold populate; simp only [List.foldl_cons, List.foldl_nil]; rw [h]; rfl

theorem populate_builds (g : G) (e : EntityType) (label : String) (af : String × List Field)
    (h : af.2.any (fun f => f.ty == .range) = true) : populate g e label [af] = buildInOneBatch g e label af.1 := by
  unfold populate; simp only [List.foldl_cons, List.foldl_nil]; rw [h]; rfl

/-- `populate` builds exactly the columns of a label's Range fields, each in one batch: it is `buildColumns` of
    their attributes, in order. So the `buildColumns_*` theorems hold for what the RDB load builds. -/
theorem populate_eq_buildColumns (g : G) (e : EntityType) (label : String) (fields : List (String × List Field)) :
    populate g e label fields =
      buildColumns g e label ((fields.filter (fun af => af.2.any (fun f => f.ty == .range))).map Prod.fst) := by
  induction fields generalizing g with
  | nil => rfl
  | cons af rest ih =>
    unfold populate buildColumns at *
    simp only [List.foldl_cons, List.filter_cons]
    by_cases h : af.2.any (fun f => f.ty == .range) = true
    · simp only [h, ↓reduceIte, List.map_cons, List.foldl_cons]
      exact ih _
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      exact ih _

/-! ## The graph's entry points (`graph.rs`) -/

/-- The slice of `IndexDocs` (`index_docs.rs`) the native index owns. -/
structure IndexDocs where
  native : PendingIndexWrites

/-- `Graph::apply_index_writes` (`graph.rs`): `apply` with the graph's `place` (a node by its
    id, an edge by its endpoints, `None` for an edge this unit deleted). -/
def applyIndexWrites (g : G) (docs : IndexDocs) : G × IndexDocs :=
  let r := g.idx.apply docs.native g.place
  ({ g with idx := r.1 }, ⟨r.2⟩)

/-- `Graph::commit_index_docs` (`graph.rs`): the native part, then the RediSearch documents
    (`commit_index` / `commit_edge_index`: the RediSearch C API, AXIOMATISED in index_layer). -/
def commitIndexDocs (g : G) (docs : IndexDocs) : G × IndexDocs := applyIndexWrites g docs

-- RUST graph/src/graph/graph.rs `Graph::apply_index_writes` [PROVEN] applyIndexWrites_spec (Ddl.lean)
theorem applyIndexWrites_spec (g : G) (docs : IndexDocs) :
    (applyIndexWrites g docs).1.idx = (g.idx.apply docs.native g.place).1 ∧
      (applyIndexWrites g docs).2.native.isEmpty = true :=
  ⟨rfl, apply_empties _ _ _⟩

theorem commitIndexDocs_native (g : G) (docs : IndexDocs) :
    commitIndexDocs g docs = applyIndexWrites g docs := rfl

-- RUST graph/src/graph/graph.rs `Graph::query_index_nodes` [PROVEN] queryIndexNumericNodes (raw docs mapped to NodeId, identity): queryIndexNumericNodes_spec, nodeScan_building_agrees
/-- `Graph::query_index_numeric_nodes` (`graph.rs`): `query_numeric`'s three-way answer,
    raw docs mapped to `NodeId` (the map is the identity here). -/
def queryIndexNumericNodes (g : G) (label : String) (q : IndexQuery) : Option (Except (ScanFilter String) (List Nat)) :=
  (g.idx.queryColumn .node label q).map (fun a => a.map (fun rows => rows.map id))

-- RUST graph/src/graph/graph.rs `Graph::query_index_edges` [PROVEN] queryIndexNumericEdges (endpoints from the edge_id reverse index; an unknown id skipped; a ScanFilter passes through): queryIndexNumericEdges_scan/_none, edgeScan_building_agrees
/-- `Graph::query_index_numeric_edges` (`graph.rs`): endpoints from the `edge_id → (src, dst)`
    reverse index; an id it does not know (a deleted, not reused edge) is skipped. The map runs on
    `Ok` only, so a `ScanFilter` passes through untouched. -/
def queryIndexNumericEdges (g : G) (endpoints : Nat → Option (Nat × Nat)) (typeName : String) (q : IndexQuery) :
    Option (Except (ScanFilter String) (List (Nat × Nat × Nat))) :=
  (g.idx.queryColumn .relationship typeName q).map (fun a =>
    a.map (fun rows => rows.filterMap (fun eid => (endpoints eid).map (fun sd => (sd.1, sd.2, eid)))))

theorem queryIndexNumericNodes_spec (g : G) (label : String) (q : IndexQuery) :
    queryIndexNumericNodes g label q = g.idx.queryColumn .node label q := by
  unfold queryIndexNumericNodes
  cases h : g.idx.queryColumn .node label q with
  | none => rfl
  | some a => cases a <;> simp [Except.map]

theorem queryIndexNumericEdges_spec (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (r : List Nat) (h : g.idx.queryColumn .relationship t q = some (.ok r)) (s d eid : Nat) :
    (∃ out, queryIndexNumericEdges g ep t q = some (.ok out) ∧ (s, d, eid) ∈ out) ↔ eid ∈ r ∧ ep eid = some (s, d) := by
  unfold queryIndexNumericEdges
  rw [h]
  simp only [Option.map_some, Except.map, Option.some.injEq, Except.ok.injEq, exists_eq_left',
    List.mem_filterMap, Option.map_eq_some_iff]
  constructor
  · rintro ⟨e, he, ⟨a, b⟩, hab, heq⟩
    simp only [Prod.mk.injEq] at heq
    obtain ⟨rfl, rfl, rfl⟩ := heq
    exact ⟨he, hab⟩
  · rintro ⟨he, hab⟩; exact ⟨eid, he, (s, d), hab, rfl⟩

/-- A `ScanFilter` (column still building) passes through the edge wrapper unchanged. -/
theorem queryIndexNumericEdges_scan (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (f : ScanFilter String) :
    queryIndexNumericEdges g ep t q = some (.error f) ↔ g.idx.queryColumn .relationship t q = some (.error f) := by
  unfold queryIndexNumericEdges
  cases h : g.idx.queryColumn .relationship t q with
  | none => simp
  | some a => cases a <;> simp [Except.map]

theorem queryIndexNumericEdges_none (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery) :
    queryIndexNumericEdges g ep t q = none ↔ g.idx.queryColumn .relationship t q = none := by
  unfold queryIndexNumericEdges; cases g.idx.queryColumn .relationship t q <;> simp

/-- **Node index scan ≡ label scan + filter on the native route**: a numeric `Range` on a column built
    from a label's `(value, id)` pairs (no `Bool` values) returns exactly the ids the Filter keeps. -/
theorem nodeScan_native_agrees (g : G) (label key : String) (min max : Option Value) (a b : Bool)
    (hcol : g.idx.readyNumeric .node label key = some (NumericIndex.fromEntries (collectNodeEntries g label key)))
    (hwf : ∀ p ∈ collectNodeEntries g label key, p.1.WF ∧ NotBool p.1 ∧ p.2 < W)
    (hmin : ∀ v, min = some v → GoodBound v) (hmax : ∀ v, max = some v → GoodBound v)
    (hsome : min.isSome ∨ max.isSome) (id : Nat) (hid : id < W) :
    ∃ hit, queryIndexNumericNodes g label (.range key min max a b) = some (.ok hit) ∧
      (id ∈ hit ↔ ∃ v, (v, id) ∈ collectNodeEntries g label key ∧ rangeFilter v min max a b) := by
  have hnum : ∀ v, GoodBound v → isNumericKind v = true := by
    intro v hv; cases v <;> simp [GoodBound, isNumericKind] at hv ⊢
  have hnb : (min.toList ++ max.toList).any (fun v => !isNumericKind v && v != Value.null) = false := by
    simp only [List.any_eq_false, List.mem_append, Option.mem_toList, Option.mem_def]
    rintro v (hv | hv)
    · simp [hnum v (hmin v hv)]
    · simp [hnum v (hmax v hv)]
  have hnn : (min.toList ++ max.toList).any (fun v => v == Value.null) = false := by
    simp only [List.any_eq_false, List.mem_append, Option.mem_toList, Option.mem_def]
    rintro v (hv | hv)
    · have := hnum v (hmin v hv); cases v <;> simp_all [isNumericKind]
    · have := hnum v (hmax v hv); cases v <;> simp_all [isNumericKind]
  have hsel : Selection.of (.range key min max a b) = some (.scalars (rangeKeys min max a b)) := by
    simp [Selection.of, Selection.ofLeaf, Selection.range, hnb, hnn]
  refine ⟨_, ?_, range_agrees _ hwf min max a b hmin hmax hsome id hid⟩
  rw [queryIndexNumericNodes_spec, queryColumn_of_ready _ _ _ _ key (by simp [attrsOf]) _ hcol, hsel]
  rfl

/-- **Once a column is built, a node range scan ≡ label scan + filter on the native route**: the column
    `buildColumns` built (one unlimited indexer batch, as the RDB load builds it) serves reads, and answers
    exactly the ids the Filter keeps. -/
theorem buildColumns_nodeScan_agrees (g : G) (hf : g.Fits) (label key : String) (attrs : List String)
    (hk : key ∈ attrs) (min max : Option Value) (a b : Bool)
    (hwf : ∀ p ∈ collectNodeEntries g label key, p.1.WF ∧ NotBool p.1 ∧ p.2 < W)
    (hmin : ∀ v, min = some v → GoodBound v) (hmax : ∀ v, max = some v → GoodBound v)
    (hsome : min.isSome ∨ max.isSome) (id : Nat) (hid : id < W) :
    ∃ hit, queryIndexNumericNodes (buildColumns g .node label attrs) label (.range key min max a b) = some (.ok hit) ∧
      (id ∈ hit ↔ ∃ v, (v, id) ∈ collectNodeEntries g label key ∧ rangeFilter v min max a b) := by
  obtain ⟨i, hi⟩ := buildColumns_fields g .node label attrs
  have hready := buildColumns_ready g hf .node label attrs key hk
  have hcol : (buildColumns g .node label attrs).idx.readyNumeric .node label key =
      some (NumericIndex.fromEntries (collectNodeEntries (buildColumns g .node label attrs) label key)) := by
    rw [hready, hi]; rfl
  have := nodeScan_native_agrees (buildColumns g .node label attrs) label key min max a b hcol
  rw [hi] at this
  rw [hi]
  exact this (fun p hp => hwf p hp) hmin hmax hsome id hid

/-- **Node `IN` scan ≡ label scan + `IN` filter on the native route** (#2383): a non-empty `IN` list
    of guarded numerics on a column built from a label's `(value, id)` pairs (no `Bool` values) is
    served whole and returns exactly the ids whose value equals some member. -/
theorem nodeScan_native_inList_agrees (g : G) (label key : String) (items : List Value) (hne : items ≠ [])
    (hcol : g.idx.readyNumeric .node label key = some (NumericIndex.fromEntries (collectNodeEntries g label key)))
    (hwf : ∀ p ∈ collectNodeEntries g label key, p.1.WF ∧ NotBool p.1 ∧ p.2 < W)
    (hgood : ∀ b ∈ items, GoodBound b) (id : Nat) (hid : id < W) :
    ∃ hit, queryIndexNumericNodes g label (.inList key (some items)) = some (.ok hit) ∧
      (id ∈ hit ↔ ∃ v, (v, id) ∈ collectNodeEntries g label key ∧ ∃ b ∈ items, cmpPred .eq v b = some true) := by
  have hs : (Selection.equalToAny items).isSome = true := by
    rw [equalToAny_isSome_iff]
    intro v hv
    left
    have := hgood v hv
    cases v <;> simp [GoodBound, isNumericKind] at this ⊢
  obtain ⟨sel, hr⟩ := Option.isSome_iff_exists.1 hs
  have hne' : items.isEmpty = false := by simpa using hne
  have hof : Selection.of (.inList key (some items)) = some sel := by
    simp [Selection.of, Selection.ofLeaf, hne', hr]
  refine ⟨(NumericIndex.fromEntries (collectNodeEntries g label key)).lookupSel sel, ?_,
    equalToAny_agrees _ hwf items (fun b hb => Or.inl (hgood b hb)) sel hr id hid⟩
  rw [queryIndexNumericNodes_spec, queryColumn_of_ready _ _ _ _ key (by simp [attrsOf]) _ hcol, hof]
  rfl

/-! ## Folded-roots MVCC -/

/-- `Graph::new_version` (`graph.rs`): the index is a field of the version and is cloned
    with it (`O(1)` per column: root `Arc` bumps; pages are immutable once built, cow_btree
    `Snapshot.lean`), so as a value the new version's index *is* the old one. -/
def newVersion (g : G) : G := { g with idx := g.idx }

/-- A unit of work on the private version: graph writes (each staging its changes) then one apply. -/
structure Unit where
  stage : G → G × PendingIndexWrites   -- the writes: new graph state and staged native changes
  refused : Bool                        -- a refused write drops the private version

/-- The committed version after one unit (`ThreadedGraph` swaps the `Arc` on success). -/
def runUnit (committed : G) (u : Unit) : G :=
  let priv := newVersion committed
  let (priv, staged) := u.stage priv
  let priv := (applyIndexWrites priv ⟨staged⟩).1
  if u.refused then committed else priv

/-- **Snapshots are values** (model-level only): `runUnit` returns a new `G` and never mutates its
    argument, so a reader's held version `v` answers any query the same after any sequence of later
    units, refused or not. This is persistence by construction in the model (the proof is `rfl`, and
    `_later` is deliberately unused); it does not by itself establish snapshot isolation of the Rust.
    The content of that claim is that the pages a held tree root reaches are never mutated in place,
    which is `snapshot_isolated` / `snapshot_reads_committed` in `proofs/cow_btree`
    (`FalkorCowBTree/Snapshot.lean`), together with `newVersion` cloning the index in `O(1)`. -/
theorem snapshot_isolated (v : G) (units : List Unit) (e : EntityType) (label : String) (q : IndexQuery) :
    let _later := units.foldl runUnit v
    v.idx.queryColumn e label q = v.idx.queryColumn e label q := rfl

/-- **The committed index is the applied staged changes**: a successful unit publishes exactly the
    private version's index with its staged changes applied once; a refused one publishes nothing. -/
theorem runUnit_spec (c : G) (u : Unit) :
    (runUnit c u).idx = if u.refused then c.idx
      else ((u.stage (newVersion c)).1.idx.apply (u.stage (newVersion c)).2 (u.stage (newVersion c)).1.place).1 := by
  unfold runUnit applyIndexWrites
  by_cases h : u.refused <;> simp [h]

/-- The fork shares the committed index (no copy until a column is written). -/
theorem newVersion_idx (g : G) : (newVersion g).idx = g.idx := rfl

/-! ## Glue: what each delegating function returns -/

theorem indexColumn_delegates (ix : NumericIndex) (v : Value) (id : Nat) (es : List (Value × Nat))
    (ps : EncodedTuples) :
    (IndexColumn.numeric ix).add v id = .numeric (ix.add v id) ∧
    (IndexColumn.numeric ix).remove v id = .numeric (ix.remove v id) ∧
    (IndexColumn.numeric ix).addBatch es = (.numeric (ix.addBatch es).1, (ix.addBatch es).2) ∧
    (IndexColumn.numeric ix).removeBatch es = (.numeric (ix.removeBatch es).1, (ix.removeBatch es).2) ∧
    (IndexColumn.numeric ix).addEncoded ps = (.numeric (ix.addEncoded ps).1, (ix.addEncoded ps).2) ∧
    (IndexColumn.numeric ix).removeEncoded ps = (.numeric (ix.removeEncoded ps).1, (ix.removeEncoded ps).2) ∧
    (IndexColumn.numeric ix).isEmpty = ix.isEmpty ∧
    (IndexColumn.numeric ix).storedKeys v = forEachStoredKey v ∧
    (IndexColumn.numeric ix).pushEncoded v id ps = pushStored v id ps :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `IndexColumn::encode_value`: the scalar tree and key of a numeric value; nothing for a list, a
    temporal, a string. -/
theorem encodeValue_numeric (ix : NumericIndex) (v : Value) :
    (IndexColumn.numeric ix).encodeValue v =
      if isNumericKind v then (encodeNumeric v).map (fun k => (KeyKind.scalar, k)) else none := rfl

theorem nodeLabelIdsInto_spec (g : G) (id : Nat) (out : List Nat) : nodeLabelIdsInto g id out = g.nodeLabels id := rfl
theorem edgeType_spec (g : G) (id : Nat) : edgeType g id = g.typeName (g.relType id) := rfl
theorem edgeAttrsSet_spec (g : G) (attrs : List (Nat × List (Nat × Value))) (t : Nat) :
    edgeAttrsSet g attrs = edgeAttrsSetWith g attrs none ∧ edgeAttrsSetOfType g t attrs = edgeAttrsSetWith g attrs (some t) :=
  ⟨rfl, rfl⟩
theorem columnsMut_spec (x : FalkorDbIndex) (e : EntityType) (f) :
    (x.columnsMut e f).columns e = f (x.columns e) := by cases e <;> rfl

end NI
