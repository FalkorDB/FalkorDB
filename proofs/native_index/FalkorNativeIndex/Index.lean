import FalkorNativeIndex.Numeric
set_option linter.unusedSimpArgs false

/-!
# `IndexColumn`, `BuildCursor`, `IndexEntry`, `FalkorDbIndex`
# (`graph/src/index/falkordb/falkordb_index.rs`, `versioned.rs`; `query_numeric` is in `Query.lean`)

A `HashMap<K, V>` is an association list with unique keys (`hmGet`/`hmInsert`/`hmRemove`); its
iteration order (`drain`) is arbitrary, so every theorem about a whole map is stated per key.
-/

namespace NI

/-! ## `HashMap` -/

def hmGet {K V} [DecidableEq K] (m : List (K × V)) (k : K) : Option V := (m.find? (fun p => p.1 == k)).map (·.2)
def hmInsert {K V} [DecidableEq K] (m : List (K × V)) (k : K) (v : V) : List (K × V) :=
  (k, v) :: m.filter (fun p => !(p.1 == k))
def hmRemove {K V} [DecidableEq K] (m : List (K × V)) (k : K) : List (K × V) := m.filter (fun p => !(p.1 == k))
def hmUpdate {K V} [DecidableEq K] (m : List (K × V)) (k : K) (f : V → V) : List (K × V) :=
  m.map (fun p => if p.1 == k then (p.1, f p.2) else p)

theorem find_filter_ne {K V} [DecidableEq K] (m : List (K × V)) (k k' : K) (h : k ≠ k') :
    (m.filter (fun p => !(p.1 == k))).find? (fun p => p.1 == k') = m.find? (fun p => p.1 == k') := by
  induction m with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨pk, pv⟩ := p
    by_cases h1 : pk = k
    · subst h1; simp [List.filter_cons, h, ih]
    · by_cases h2 : pk = k'
      · subst h2; simp [List.filter_cons, h1]
      · simp [List.filter_cons, h1, h2, ih]

theorem find_filter_eq {K V} [DecidableEq K] (m : List (K × V)) (k : K) :
    (m.filter (fun p => !(p.1 == k))).find? (fun p => p.1 == k) = none := by
  induction m with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨pk, pv⟩ := p
    by_cases h1 : pk = k
    · subst h1; simp [List.filter_cons, ih]
    · simp [List.filter_cons, h1, ih]

theorem hmGet_insert {K V} [DecidableEq K] (m : List (K × V)) (k k' : K) (v : V) :
    hmGet (hmInsert m k v) k' = if k = k' then some v else hmGet m k' := by
  unfold hmGet hmInsert
  by_cases h : k = k'
  · subst h; simp
  · simp [h, find_filter_ne m k k' h]

theorem hmGet_remove {K V} [DecidableEq K] (m : List (K × V)) (k k' : K) :
    hmGet (hmRemove m k) k' = if k = k' then none else hmGet m k' := by
  unfold hmGet hmRemove
  by_cases h : k = k'
  · subst h; simp [find_filter_eq]
  · simp [h, find_filter_ne m k k' h]

theorem hmGet_update {K V} [DecidableEq K] (m : List (K × V)) (k k' : K) (f : V → V) :
    hmGet (hmUpdate m k f) k' = if k = k' then (hmGet m k').map f else hmGet m k' := by
  unfold hmGet hmUpdate
  induction m with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨pk, pv⟩ := p
    by_cases h1 : pk = k <;> by_cases h2 : pk = k'
    · subst h1 h2; simp
    · subst h1; simp [h2] at *; exact ih
    · subst h2; simp [h1, Ne.symm h1]
    · simp [h1, h2] at *; exact ih

/-! ## Columns -/

inductive EntityType where
  | node | relationship
deriving DecidableEq, Repr

/-- `IndexKey = (label, attribute)`. -/
abbrev IndexKey := String × String

-- RUST graph/src/index/falkordb/falkordb_index.rs `<IndexColumn as VersionedIndex>::entry` [PROVEN] IndexColumn impl of the trait fn: FalkorDbIndex.entry (entry_spec)
-- RUST graph/src/index/falkordb/falkordb_index.rs `<IndexColumn as VersionedIndex>::entry_mut` [PROVEN] IndexColumn impl: FalkorDbIndex.setEntry (the slot written back): entry_setEntry
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::entry` [PROVEN] trait signature; the IndexColumn impl is modelled as FalkorDbIndex.entry (entry_spec)
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::entry_mut` [PROVEN] trait signature; the IndexColumn impl is FalkorDbIndex.setEntry (entry_setEntry)
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::indexer_read` [PROVEN] trait signature; the IndexColumn impl: scan (scanNodes_below_cursor, scanEdges_below_cursor)
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::indexer_add` [PROVEN] trait signature; the IndexColumn impl: addEncoded_spec
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::writer_rebase` [PROVEN] trait signature; the IndexColumn impl: Rebase.writerRebase_spec; contract rebase_index_spec, rebase_inv
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::indexer_catch_up` [PROVEN] trait signature; the IndexColumn impl: Rebase.indexerCatchUp_spec; contract catchUp_spec, catchUp_inv
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::indexer_insert` [PROVEN] trait signature; the IndexColumn impl: Rebase.indexerInsert_mem (#3568)
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::batch_len` [PROVEN] trait signature; the IndexColumn impl: Memory.batchLen_spec
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::memory_usage` [PROVEN] trait signature; the IndexColumn impl: Memory.IndexColumn.memoryUsage; IndexEntry::memory_usage: Memory.EN.memoryUsage_*
-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::writer_record` [PROVEN] trait signature (its contract is stateLog_removes/stateLog_adds/building_reuse_removed); the IndexColumn impl: writerRecord_eq_sequential
/-- `IndexColumn` (`falkordb_index.rs`): `Range(RangeIndex)`; the model's `numeric` is the
    `RangeIndex { numeric }` (its only kind so far, `range.rs`), so the column's methods are the
    `RangeIndex` ones, which the `NumericIndex` defs of `Numeric.lean` model. -/
inductive IndexColumn where
  | numeric (ix : NumericIndex)
deriving Repr

def IndexColumn.ix : IndexColumn → NumericIndex
  | .numeric ix => ix

-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::add` [PROVEN] IndexColumn.add: indexColumn_delegates (glue)
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::add` [PROVEN] IndexChanges.add: add_remove_spec, push_spec
-- RUST graph/src/index/falkordb/geo.rs `<GeoIndex as RangeKind>::add_encoded` [PROVEN] RangeKinds.add geo arm (addTree on the geo slot): addEncoded_geo
/-- `IndexColumn::add`. -/
def IndexColumn.add (c : IndexColumn) (v : Value) (id : Nat) : IndexColumn :=
  match c with | .numeric ix => .numeric (ix.add v id)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::remove` [PROVEN] IndexColumn.remove: indexColumn_delegates (glue)
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::remove` [PROVEN] IndexChanges.remove: add_remove_spec, push_spec
/-- `IndexColumn::remove`. -/
def IndexColumn.remove (c : IndexColumn) (v : Value) (id : Nat) : IndexColumn :=
  match c with | .numeric ix => .numeric (ix.remove v id)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::add_batch` [PROVEN] IndexColumn.addBatch: indexColumn_delegates (glue)
/-- `IndexColumn::add_batch`. -/
def IndexColumn.addBatch (c : IndexColumn) (es : List (Value × Nat)) : IndexColumn × EncodedTuples :=
  match c with | .numeric ix => let r := ix.addBatch es; (.numeric r.1, r.2)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::remove_batch` [PROVEN] IndexColumn.removeBatch: indexColumn_delegates (glue)
/-- `IndexColumn::remove_batch`. -/
def IndexColumn.removeBatch (c : IndexColumn) (es : List (Value × Nat)) : IndexColumn × EncodedTuples :=
  match c with | .numeric ix => let r := ix.removeBatch es; (.numeric r.1, r.2)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::encode_value` [PROVEN] IndexColumn.encodeValue: indexColumn_delegates, encodeValue_spec; #3738 strings (Tag.lean encodeValueK): encodeValueK_string, encodeValueK_numeric, encodeValueK_none
-- RUST graph/src/index/falkordb/range.rs `RangeIndex::encode_value` [PROVEN] IndexColumn.encodeValue (scalar tree and key, none for a list/temporal/map): encodeValue_numeric, encodeValue_spec; #3738 strings (Tag.lean encodeValueK): encodeValueK_string, encodeValueK_numeric, encodeValueK_none; #2527 a point -> (Geo, Morton key), NaN -> none: encodeValueK_point, encodeValueK_numeric
/-- `IndexColumn::encode_value` (`RangeIndex::encode_value` `range.rs`): the scalar tree
    and key `value` takes, or `None` when no kind indexes it as a scalar (a list, a temporal, a map). -/
def IndexColumn.encodeValue (c : IndexColumn) (v : Value) : Option (KeyKind × Nat) :=
  match c with
  | .numeric _ => if isNumericKind v then (encodeNumeric v).map (fun k => (KeyKind.scalar, k)) else none
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::for_each_stored_key` [PROVEN] IndexColumn.storedKeys: indexColumn_delegates, storedKeys_spec; #3738 delegates to RangeIndex (RangeKinds.storedKeys_encoded)
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::for_each_stored_key` [PROVEN] FalkorDbIndex.storedKeys: storedKeys_spec (the staging gate: nothing without a column)
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::for_each_stored_key` [PROVEN] storedKeys: storedKeys_string, storedKeys_list, storedKeys_other
/-- `IndexColumn::for_each_stored_key`: each key a stored value takes in this column, and
    its kind (`encode::for_each_stored_key`). -/
def IndexColumn.storedKeys (c : IndexColumn) (v : Value) : List (KeyKind × Nat) :=
  match c with | .numeric _ => forEachStoredKey v
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::push_encoded` [PROVEN] IndexColumn.pushEncoded: pushAttr_scalar, tupleOf_numeric (appends enc key id iff the column indexes the value)
/-- `IndexColumn::push_encoded`: append the tuples `(v, id)` takes in this column to `out`,
    each with the tuples of its kind. A tuple is its tree entry `enc key id`. -/
def IndexColumn.pushEncoded (c : IndexColumn) (v : Value) (id : Nat) (out : EncodedTuples) : EncodedTuples :=
  match c with | .numeric _ => pushStored v id out
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::add_encoded` [PROVEN] IndexColumn.addEncoded: indexColumn_delegates (glue), addEncoded_spec
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::add_encoded` [PROVEN] TI.addEncoded: addEncoded_spec, mem_stInsertBatch
/-- `IndexColumn::add_encoded`. -/
def IndexColumn.addEncoded (c : IndexColumn) (tuples : EncodedTuples) : IndexColumn × EncodedTuples :=
  match c with | .numeric ix => let r := ix.addEncoded tuples; (.numeric r.1, r.2)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::remove_encoded` [PROVEN] IndexColumn.removeEncoded: indexColumn_delegates (glue), removeEncoded_spec
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::remove_encoded` [PROVEN] TI.removeEncoded: removeEncoded_spec, mem_stRemoveBatch
/-- `IndexColumn::remove_encoded`. -/
def IndexColumn.removeEncoded (c : IndexColumn) (tuples : EncodedTuples) : IndexColumn × EncodedTuples :=
  match c with | .numeric ix => let r := ix.removeEncoded tuples; (.numeric r.1, r.2)
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::is_empty` [PROVEN] IndexColumn.isEmpty: indexColumn_delegates (glue)
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::is_empty` [PROVEN] FalkorDbIndex.isEmpty: isEmpty_spec', new_empty
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::is_empty` [PROVEN] IndexChanges.isEmpty: new_isEmpty
-- RUST graph/src/index/falkordb/pending_writes.rs `PendingIndexWrites::is_empty` [PROVEN] PendingIndexWrites.isEmpty: clear_isEmpty, apply_empties
-- RUST graph/src/index/falkordb/tuples.rs `EncodedTuples::is_empty` [PROVEN] EncodedTuples.isEmpty: encodedTuples_spec; #3738 tag slots (Tag.lean ET): et_spec, et_scalars
-- RUST graph/src/index/falkordb/tag.rs `<TagIndex as RangeKind>::is_empty` [PROVEN] TI.isEmpty: isEmpty_iff
/-- `IndexColumn::is_empty`. -/
def IndexColumn.isEmpty (c : IndexColumn) : Bool :=
  match c with | .numeric ix => ix.isEmpty
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::rows_at` [PROVEN] IndexColumn.rowsAt (= NumericIndex.pointKey): rows_mem; #3738 delegates to RangeIndex::rows_at (tag kinds: TagSel tagIn / isHeldBy)
-- RUST graph/src/index/falkordb/range.rs `RangeIndex::rows_at` [PROVEN] IndexColumn.rowsAt (scalar: lookup (point key); array: listsHolding): rows_mem, rowsAt_array; #3738 tag kind: tagIn / isHeldBy .tag (TagSel); #2527 geo kind: geoIn (Scalars.contains): geoIn_cell
-- RUST graph/src/index/falkordb/tag.rs `TagIndex::rows_at` [PROVEN] TI.rowsAt: rowsAt_mem
/-- `IndexColumn::rows_at` (`RangeIndex::rows_at` `range.rs`): the ids stored under
    `key` in the tree of `kind`. -/
def IndexColumn.rowsAt (c : IndexColumn) (kind : KeyKind) (key : Nat) : List Nat :=
  match c with
  | .numeric ix => match kind with
    | .scalar => ix.lookup (.point key)
    | .array => ix.listsHolding key
-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexColumn::lookup` [PROVEN] IndexColumn.lookup (= RangeIndex::lookup): lookupSel_fromEntries
/-- `IndexColumn::lookup`: the entities a selection selects. -/
def IndexColumn.lookup (c : IndexColumn) (sel : Selection) : List Nat :=
  match c with | .numeric ix => ix.lookupSel sel

/-! ## Build state (`versioned.rs`, `BuildCursor` in `falkordb_index.rs`) -/

/-- `BuildCursor` (`falkordb_index.rs`): where a building column's next batch resumes, and an
    entity's place in that order. -/
inductive BuildCursor where
  | node (id : Nat)
  | edge (src dst : Nat)
deriving DecidableEq, Repr

namespace BuildCursor
-- RUST graph/src/index/falkordb/falkordb_index.rs `BuildCursor::precedes` [PROVEN] BuildCursor.precedes: precedes_spec (node by id, edge by (src, dst) tuple <); the unreachable! on a kind mix is a PRECONDITION (SameKind): precedesChecked is the panic (none), precedesChecked_mixed, precedesChecked_eq_none_iff, precedesChecked_of_sameKind (= some precedes); discharged for every column: kind_new, kind_place, scan_kind, sameKind_of_ofKind, place_precedes_ok; `precedes` itself answers false on a mix, which is not Rust's behaviour
/-- `BuildCursor::precedes`: a node by its id, an edge by its `(src, dst)` pair
    (Rust's tuple `<`, lexicographic). On a node/edge mix Rust reaches `unreachable!` and panics; this
    total function answers `false` there, which is **not** Rust's behaviour: it is meaningful only under
    the precondition `SameKind` (the panic domain is `precedesChecked`, which returns `none` there).
    `kind_new`/`kind_place`/`scan_kind` (`Build.lean`) show every cursor and place is of its column's kind. -/
def precedes : BuildCursor → BuildCursor → Bool
  | node a, node n => decide (a < n)
  | edge s d, edge ns nd => decide (s < ns ∨ (s = ns ∧ d < nd))
  | _, _ => false
/-- Both cursors are of one kind: the precondition of `precedes` (a node and an edge are never in one
    column, `unreachable!("a node and an edge are never in one column")`). -/
def SameKind : BuildCursor → BuildCursor → Prop
  | node _, node _ => True
  | edge _ _, edge _ _ => True
  | _, _ => False
/-- `BuildCursor::precedes` with its `unreachable!`: `none` is the panic on a node/edge mix. -/
def precedesChecked : BuildCursor → BuildCursor → Option Bool
  | node a, node n => some (decide (a < n))
  | edge s d, edge ns nd => some (decide (s < ns ∨ (s = ns ∧ d < nd)))
  | _, _ => none
/-- On cursors of one kind `precedes` does not panic and is `precedesChecked`. -/
theorem precedesChecked_of_sameKind (a b : BuildCursor) (h : SameKind a b) :
    precedesChecked a b = some (precedes a b) := by
  cases a <;> cases b <;> simp_all [SameKind, precedesChecked, precedes]
/-- **A node cursor against an edge cursor (either way) panics.** -/
theorem precedesChecked_mixed (id s d : Nat) :
    precedesChecked (node id) (edge s d) = none ∧ precedesChecked (edge s d) (node id) = none := ⟨rfl, rfl⟩
theorem precedesChecked_eq_none_iff (a b : BuildCursor) : precedesChecked a b = none ↔ ¬ SameKind a b := by
  cases a <;> cases b <;> simp [SameKind, precedesChecked]
/-- `BuildCursor::new`: the first node, or the first pair. -/
def new : EntityType → BuildCursor
  | .node => node 0
  | .relationship => edge 0 0
/-- Whether the cursor is of `entity`'s kind. -/
def OfKind : EntityType → BuildCursor → Prop
  | .node, node _ => True
  | .relationship, edge _ _ => True
  | _, _ => False
end BuildCursor

/-- `BuildState<BuildCursor>` (`versioned.rs`). -/
inductive BuildState where
  | building (next : BuildCursor)
  | ready
deriving DecidableEq, Repr

/-- `IndexEntry<IndexColumn>` (`versioned.rs`): the column and its build state. -/
structure IndexEntry where
  index : IndexColumn
  state : BuildState
deriving Repr

namespace IndexEntry
/-- `IndexEntry::new` (`versioned.rs`). -/
def new (index : IndexColumn) (state : BuildState) : IndexEntry := ⟨index, state⟩
-- RUST graph/src/index/falkordb/versioned.rs `IndexEntry::is_building` [PROVEN] IndexEntry.isBuilding: isBuilding_spec
/-- `is_building` (`versioned.rs`). -/
def isBuilding (en : IndexEntry) : Bool := match en.state with | .building _ => true | .ready => false
-- RUST graph/src/index/falkordb/versioned.rs `IndexEntry::cursor` [PROVEN] IndexEntry.cursor: cursor_spec
/-- `cursor` (`versioned.rs`). -/
def cursor (en : IndexEntry) : Option BuildCursor :=
  match en.state with | .building next => some next | .ready => none
/-- `indexer_apply` (`versioned.rs`): add a batch (`indexer_add` = `add_encoded`), then move the
    cursor to `next` or flip `Ready`; `false`, changing nothing, if not `Building`. -/
def indexerApply (en : IndexEntry) (work : EncodedTuples) (next : Option BuildCursor) :
    IndexEntry × EncodedTuples × Bool :=
  if en.isBuilding then
    let r := en.index.addEncoded work
    (⟨r.1, match next with | none => .ready | some n => .building n⟩, r.2, true)
  else (en, work, false)
end IndexEntry

/-- `FalkorDbIndex`. -/
structure FalkorDbIndex where
  nodeColumns : List (IndexKey × IndexEntry)
  edgeColumns : List (IndexKey × IndexEntry)
deriving Repr

namespace FalkorDbIndex

/-- `new`. -/
def new : FalkorDbIndex := ⟨[], []⟩
/-- `is_empty`. -/
def isEmpty (x : FalkorDbIndex) : Bool := x.nodeColumns.isEmpty && x.edgeColumns.isEmpty
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::columns` [PROVEN] columns: columns_setColumns, node_edge_independent
/-- `columns`. -/
def columns (x : FalkorDbIndex) : EntityType → List (IndexKey × IndexEntry)
  | .node => x.nodeColumns
  | .relationship => x.edgeColumns
/-- `columns_mut`, as a functional update. -/
def setColumns (x : FalkorDbIndex) : EntityType → List (IndexKey × IndexEntry) → FalkorDbIndex
  | .node, m => { x with nodeColumns := m }
  | .relationship, m => { x with edgeColumns := m }
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::columns_mut` [PROVEN] columnsMut/setColumns: columnsMut_spec, columns_setColumns
def columnsMut (x : FalkorDbIndex) (e : EntityType) (f : List (IndexKey × IndexEntry) → List (IndexKey × IndexEntry)) :
    FalkorDbIndex := x.setColumns e (f (x.columns e))
/-- `has_indexes`, asked of the columns: the Rust asks the label counts, which say the same
    (`LabelIdx.hasIndexes_eq`). -/
def hasColumns (x : FalkorDbIndex) (e : EntityType) : Bool := !(x.columns e).isEmpty
-- RUST graph/src/index/falkordb/tuples.rs `EncodedTuples::len` [PROVEN] EncodedTuples.len: encodedTuples_spec; #3738 tag slots (Tag.lean ET): et_spec, et_scalars
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::len` [PROVEN] len: len_spec
/-- `len`. -/
def len (x : FalkorDbIndex) : Nat := x.nodeColumns.length + x.edgeColumns.length
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::entry` [PROVEN] FalkorDbIndex.entry: entry_spec (hmGet of the entity map)
/-- `entry`; also the trait's `VersionedIndex::entry` (`entry_mut`
    names the same slot to change: `setEntry`). -/
def entry (x : FalkorDbIndex) (e : EntityType) (label attr : String) : Option IndexEntry :=
  hmGet (x.columns e) (label, attr)
/-- The slot `entry_mut` hands out, written back. -/
def setEntry (x : FalkorDbIndex) (e : EntityType) (k : IndexKey) (en : IndexEntry) : FalkorDbIndex :=
  x.columnsMut e (fun m => hmUpdate m k (fun _ => en))
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::insert_column` [PROVEN] LabelIdx.insertColumn: columns_insert, labels_insert, inv_insert, insertColumn_created
/-- `insert_column`: put `column` at `(entity, label, attr)` in `state`, replacing. -/
def insertColumn (x : FalkorDbIndex) (e : EntityType) (label attr : String) (column : IndexColumn)
    (state : BuildState) : FalkorDbIndex :=
  x.columnsMut e (fun m => hmInsert m (label, attr) (IndexEntry.new column state))
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::create_column` [PROVEN] createNumeric (Ready; CREATE INDEX on a label with no entity, Ddl.createIndex_empty_ready, and the RDB-load path): numeric_createNumeric, entry_createNumeric (create_numeric until #3736; the column is a RangeIndex holding only its numeric kind)
/-- `create_numeric`: an empty numeric column, `Ready`. -/
def createNumeric (x : FalkorDbIndex) (e : EntityType) (label attr : String) : FalkorDbIndex :=
  x.insertColumn e label attr (.numeric NumericIndex.new) .ready
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::create_building` [PROVEN] createBuilding: entry_createBuilding (Building at BuildCursor.new), numeric_createBuilding, node_edge_independent
/-- `create_building`: an empty numeric column, `Building` from the start. -/
def createBuilding (x : FalkorDbIndex) (e : EntityType) (label attr : String) : FalkorDbIndex :=
  x.insertColumn e label attr (.numeric NumericIndex.new) (.building (BuildCursor.new e))
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::drop_column` [PROVEN] LabelIdx.dropColumn: columns_drop, labels_drop, inv_drop
/-- `drop_column`. -/
def dropColumn (x : FalkorDbIndex) (e : EntityType) (label attr : String) : FalkorDbIndex :=
  x.columnsMut e (fun m => hmRemove m (label, attr))

/-- `IndexType` — only `Range` has native columns. -/
inductive IndexType where
  | range | fulltext | vector
deriving DecidableEq, Repr

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::create_unpopulated` [PROVEN] createUnpopulated: createUnpopulated_creates, createUnpopulated_nonrange
/-- `create_unpopulated`. -/
def createUnpopulated (x : FalkorDbIndex) (t : IndexType) (e : EntityType) (label : String) (attrs : List String) :
    FalkorDbIndex :=
  if t = .range then attrs.foldl (fun x a => x.createNumeric e label a) x else x
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::drop_index` [PROVEN] dropIndex: dropIndex_removes, dropIndex_nonrange (Vector: only without the `vector-index` feature; with it, VectorIndex.Version.drop in proofs/vector_index)
/-- `drop_index`. -/
def dropIndex (x : FalkorDbIndex) (t : IndexType) (e : EntityType) (label : String) (attrs : List String) :
    FalkorDbIndex :=
  if t = .range then attrs.foldl (fun x a => x.dropColumn e label a) x else x
/-- `numeric`. -/
def numeric (x : FalkorDbIndex) (e : EntityType) (label attr : String) : Option NumericIndex :=
  (x.entry e label attr).map (fun en => en.index.ix)
/-- `numeric_mut`: the column to mutate, if any; mutation is `setNumeric` (the state is
    kept). -/
def numericMut (x : FalkorDbIndex) (e : EntityType) (label attr : String) : Option NumericIndex :=
  x.numeric e label attr
def setNumeric (x : FalkorDbIndex) (e : EntityType) (label attr : String) (f : NumericIndex → NumericIndex) :
    FalkorDbIndex :=
  x.columnsMut e (fun m => hmUpdate m (label, attr) (fun en => ⟨.numeric (f en.index.ix), en.state⟩))
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::has_column` [PROVEN] hasColumn: hasColumn_spec
/-- `has_column`. -/
def hasColumn (x : FalkorDbIndex) (e : EntityType) (label attr : String) : Bool :=
  (x.entry e label attr).isSome
/-- `encode_value`'s staging counterpart `for_each_stored_key`: each key `value` takes in column
    `(entity, label, attr)` and its kind; nothing when there is no such column. -/
def storedKeys (x : FalkorDbIndex) (e : EntityType) (label attr : String) (v : Value) : List (KeyKind × Nat) :=
  match x.entry e label attr with
  | none => []
  | some en => en.index.storedKeys v
/-- The column's `encode_value` (`IndexColumn::encode_value` through `entry`), used by `equal_candidates`. -/
def encodeValue (x : FalkorDbIndex) (e : EntityType) (label attr : String) (v : Value) : Option (KeyKind × Nat) :=
  (x.entry e label attr).bind (fun en => en.index.encodeValue v)
/-- The `Ready` numeric column, the only one a read is served from. -/
def readyNumeric (x : FalkorDbIndex) (e : EntityType) (label attr : String) : Option NumericIndex :=
  (x.entry e label attr).bind (fun en => if en.isBuilding then none else some en.index.ix)
-- RUST graph/src/index/falkordb/versioned.rs `FalkorDbIndex::apply_indexer_batch` [PROVEN] FalkorDbIndex.applyIndexerBatch: applyIndexerBatch_missing, indexerApply_idle/_building, entry_setEntry
/-- `apply_indexer_batch` (`versioned.rs`) for the column `(e, k)`: `false`, changing nothing, if
    the column is gone or no longer `Building`. -/
def applyIndexerBatch (x : FalkorDbIndex) (e : EntityType) (k : IndexKey) (work : EncodedTuples)
    (next : Option BuildCursor) : FalkorDbIndex × Bool :=
  match x.entry e k.1 k.2 with
  | none => (x, false)
  | some en =>
    let r := en.indexerApply work next
    (x.setEntry e k r.1, r.2.2)

end FalkorDbIndex

/-! ## Accessor theorems -/

open FalkorDbIndex

theorem columns_setColumns (x : FalkorDbIndex) (e e' : EntityType) (m) :
    (x.setColumns e m).columns e' = if e = e' then m else x.columns e' := by
  cases e <;> cases e' <;> rfl

theorem entry_setColumns (x : FalkorDbIndex) (e e' : EntityType) (m) (k : IndexKey) :
    (x.setColumns e m).entry e' k.1 k.2 = if e = e' then hmGet m k else x.entry e' k.1 k.2 := by
  unfold entry; rw [columns_setColumns]; split <;> rfl

theorem entry_insertColumn (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) (c st) :
    (x.insertColumn e l a c st).entry e' l' a' =
      if e = e' ∧ (l, a) = (l', a') then some ⟨c, st⟩ else x.entry e' l' a' := by
  unfold insertColumn columnsMut entry
  rw [columns_setColumns]
  by_cases h : e = e'
  · subst h; simp only [ite_true, true_and, hmGet_insert]
    by_cases h2 : (l, a) = (l', a') <;> simp [h2, IndexEntry.new]
  · simp [h]

theorem numeric_createBuilding (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) :
    (x.createBuilding e l a).numeric e' l' a' =
      if e = e' ∧ (l, a) = (l', a') then some NumericIndex.new else x.numeric e' l' a' := by
  unfold createBuilding numeric
  rw [entry_insertColumn]
  by_cases h : e = e' ∧ (l, a) = (l', a')
  · simp only [ite_eq_left h, Option.map_some]; rfl
  · simp only [ite_eq_right h]

/-- A fresh column is `Building` from the start of its entity's build order. -/
theorem entry_createBuilding (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    (x.createBuilding e l a).entry e l a = some ⟨.numeric NumericIndex.new, .building (BuildCursor.new e)⟩ := by
  unfold createBuilding; rw [entry_insertColumn]; simp

/-- `create_numeric` (RDB load) is `Ready`, `create_building` is not, so a read of it is declined. -/
theorem entry_createNumeric (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    (x.createNumeric e l a).entry e l a = some ⟨.numeric NumericIndex.new, .ready⟩ := by
  unfold createNumeric; rw [entry_insertColumn]; simp

theorem numeric_createNumeric (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) :
    (x.createNumeric e l a).numeric e' l' a' =
      if e = e' ∧ (l, a) = (l', a') then some NumericIndex.new else x.numeric e' l' a' := by
  unfold createNumeric numeric
  rw [entry_insertColumn]
  by_cases h : e = e' ∧ (l, a) = (l', a')
  · simp only [ite_eq_left h, Option.map_some]; rfl
  · simp only [ite_eq_right h]

theorem numeric_dropColumn (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) :
    (x.dropColumn e l a).numeric e' l' a' =
      if e = e' ∧ (l, a) = (l', a') then none else x.numeric e' l' a' := by
  unfold dropColumn columnsMut numeric entry
  rw [columns_setColumns]
  by_cases h : e = e'
  · subst h; simp only [ite_true, true_and, hmGet_remove]
    by_cases h2 : (l, a) = (l', a') <;> simp [h2]
  · simp [h]

/-- Node and relationship columns never collide (`falkordb_index.rs`, #51). -/
theorem node_edge_independent (x : FalkorDbIndex) (l a l' a' : String) :
    (x.createBuilding .relationship l a).numeric .node l' a' = x.numeric .node l' a' := by
  rw [numeric_createBuilding]; simp

theorem setNumeric_numeric (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) (f) :
    (x.setNumeric e l a f).numeric e' l' a' =
      if e = e' ∧ (l, a) = (l', a') then (x.numeric e' l' a').map f else x.numeric e' l' a' := by
  unfold setNumeric columnsMut numeric entry
  rw [columns_setColumns]
  by_cases h : e = e'
  · subst h; simp only [ite_true, true_and, hmGet_update]
    by_cases h2 : (l, a) = (l', a') <;> simp [h2, Option.map_map, IndexColumn.ix]
    · rfl
  · simp [h]

/-- `numeric_mut`'s write keeps the build state. -/
theorem setNumeric_state (x : FalkorDbIndex) (e e' : EntityType) (l a l' a' : String) (f) :
    ((x.setNumeric e l a f).entry e' l' a').map (·.state) = (x.entry e' l' a').map (·.state) := by
  unfold setNumeric columnsMut entry
  rw [columns_setColumns]
  by_cases h : e = e'
  · subst h; simp only [ite_true, hmGet_update]
    by_cases h2 : (l, a) = (l', a') <;> simp [h2, Option.map_map, Function.comp_def]
  · simp [h]

theorem encodeValue_spec (x : FalkorDbIndex) (e : EntityType) (l a : String) (v : Value) :
    x.encodeValue e l a v =
      if x.hasColumn e l a then (if isNumericKind v then (encodeNumeric v).map (fun k => (KeyKind.scalar, k)) else none)
      else none := by
  unfold encodeValue hasColumn
  cases h : x.entry e l a with
  | none => simp
  | some c => obtain ⟨⟨_⟩, _⟩ := c; simp [IndexColumn.encodeValue]

theorem storedKeys_spec (x : FalkorDbIndex) (e : EntityType) (l a : String) (v : Value) :
    x.storedKeys e l a v = if x.hasColumn e l a then forEachStoredKey v else [] := by
  unfold storedKeys hasColumn
  cases h : x.entry e l a with
  | none => simp
  | some c => obtain ⟨⟨_⟩, _⟩ := c; simp [IndexColumn.storedKeys]

theorem hasColumns_spec (x : FalkorDbIndex) (e : EntityType) : x.hasColumns e = !(x.columns e).isEmpty := rfl
theorem isEmpty_spec' (x : FalkorDbIndex) : x.isEmpty = (x.nodeColumns.isEmpty && x.edgeColumns.isEmpty) := rfl
theorem len_spec (x : FalkorDbIndex) : x.len = x.nodeColumns.length + x.edgeColumns.length := rfl
theorem new_empty : FalkorDbIndex.new.isEmpty = true ∧ FalkorDbIndex.new.len = 0 := ⟨rfl, rfl⟩
theorem isBuilding_spec (c : IndexColumn) (st : BuildState) :
    (IndexEntry.new c st).isBuilding = true ↔ ∃ n, st = .building n := by
  cases st <;> simp [IndexEntry.new, IndexEntry.isBuilding]
theorem cursor_spec (c : IndexColumn) (st : BuildState) :
    (IndexEntry.new c st).cursor = match st with | .building n => some n | .ready => none := rfl
theorem precedes_spec (a b : Nat) (s d ns nd : Nat) :
    (BuildCursor.node a).precedes (.node b) = decide (a < b) ∧
    (BuildCursor.edge s d).precedes (.edge ns nd) = decide (s < ns ∨ (s = ns ∧ d < nd)) := ⟨rfl, rfl⟩
theorem entry_spec (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    x.entry e l a = hmGet (x.columns e) (l, a) := rfl

/-- `indexer_apply` on a column that is not `Building` changes nothing and reports `false`. -/
theorem indexerApply_idle (en : IndexEntry) (work : EncodedTuples) (next : Option BuildCursor)
    (h : en.isBuilding = false) : en.indexerApply work next = (en, work, false) := by
  simp [IndexEntry.indexerApply, h]

/-- `indexer_apply` on a `Building` column adds the batch and moves the cursor to `next`, or flips the
    column `Ready` when there is none. -/
theorem indexerApply_building (en : IndexEntry) (work : EncodedTuples) (next : Option BuildCursor)
    (h : en.isBuilding = true) :
    (en.indexerApply work next).2.2 = true ∧
    (en.indexerApply work next).1.index = (en.index.addEncoded work).1 ∧
    (en.indexerApply work next).1.state = (match next with | none => .ready | some n => .building n) := by
  simp [IndexEntry.indexerApply, h]

/-- `apply_indexer_batch` on a missing column changes nothing. -/
theorem applyIndexerBatch_missing (x : FalkorDbIndex) (e : EntityType) (k : IndexKey) (work : EncodedTuples)
    (next : Option BuildCursor) (h : x.entry e k.1 k.2 = none) :
    x.applyIndexerBatch e k work next = (x, false) := by
  simp [FalkorDbIndex.applyIndexerBatch, h]

theorem new_cursor : BuildCursor.new .node = .node 0 ∧ BuildCursor.new .relationship = .edge 0 0 := ⟨rfl, rfl⟩
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::column_mut` [PROVEN] reaches the RangeIndex of the entry to change: numericMut_spec, setNumeric_numeric, setNumeric_state
theorem numericMut_spec (x : FalkorDbIndex) (e : EntityType) (l a : String) : x.numericMut e l a = x.numeric e l a := rfl
theorem hasColumn_spec (x : FalkorDbIndex) (e : EntityType) (l a : String) :
    x.hasColumn e l a = (x.numeric e l a).isSome := by
  simp [hasColumn, numeric, Option.isSome_map]

theorem createUnpopulated_nonrange (x : FalkorDbIndex) (t : IndexType) (h : t ≠ .range) (e l attrs) :
    x.createUnpopulated t e l attrs = x := by simp [createUnpopulated, h]
theorem dropIndex_nonrange (x : FalkorDbIndex) (t : IndexType) (h : t ≠ .range) (e l attrs) :
    x.dropIndex t e l attrs = x := by simp [dropIndex, h]

/-- `drop_index` of a Range index removes each listed column. -/
theorem dropIndex_removes (x : FalkorDbIndex) (e : EntityType) (l : String) :
    ∀ (attrs : List String) (a : String), a ∈ attrs → (x.dropIndex .range e l attrs).numeric e l a = none := by
  intro attrs
  unfold dropIndex; simp only [ite_true]
  induction attrs generalizing x with
  | nil => intro a h; simp at h
  | cons b bs ih =>
    intro a h
    simp only [List.foldl_cons]
    by_cases hb : a ∈ bs
    · exact ih _ a hb
    · have : a = b := by simp at h; exact h.resolve_right hb
      subst this
      -- later drops do not resurrect it
      have keep : ∀ (ys : List String) (y : FalkorDbIndex), y.numeric e l a = none →
          (ys.foldl (fun x a => x.dropColumn e l a) y).numeric e l a = none := by
        intro ys; induction ys with
        | nil => intro y h; exact h
        | cons c cs ih2 => intro y h; simp only [List.foldl_cons]; apply ih2; rw [numeric_dropColumn]; split <;> simp_all
      apply keep; rw [numeric_dropColumn]; simp

/-- `create_unpopulated` of a Range index leaves each listed column present and empty. -/
theorem createUnpopulated_creates (x : FalkorDbIndex) (e : EntityType) (l : String) :
    ∀ (attrs : List String) (a : String), a ∈ attrs →
      (x.createUnpopulated .range e l attrs).numeric e l a = some NumericIndex.new := by
  intro attrs
  unfold createUnpopulated; simp only [ite_true]
  induction attrs generalizing x with
  | nil => intro a h; simp at h
  | cons b bs ih =>
    intro a h
    simp only [List.foldl_cons]
    by_cases hb : a ∈ bs
    · exact ih _ a hb
    · have : a = b := by simp at h; exact h.resolve_right hb
      subst this
      have keep : ∀ (ys : List String) (y : FalkorDbIndex), y.numeric e l a = some NumericIndex.new →
          (ys.foldl (fun x a => x.createNumeric e l a) y).numeric e l a = some NumericIndex.new := by
        intro ys; induction ys with
        | nil => intro y h; exact h
        | cons c cs ih2 => intro y h; simp only [List.foldl_cons]; apply ih2; rw [numeric_createNumeric]; split <;> simp_all
      apply keep; rw [numeric_createNumeric]; simp

end NI
