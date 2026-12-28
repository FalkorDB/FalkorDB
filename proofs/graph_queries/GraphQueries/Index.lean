import GraphQueries.Labels
/-
# Index glue, memory report, payload dispatch, plan cache

The `Indexer` (RediSearch-backed, proofs/index_layer) is a parameter:
`IX` records the answers the graph code consumes. Every theorem below holds
for *any* indexer behaviour.

| here | there (graph.rs) |
| --- | --- |
| `createIndex`     | `create_index`  / `create_index_sync`  |
| `syncDocs`        | `populate_indexes_sync`  (one label/type) |
| `commitDocs`      | `commit_index_kind`  (via `commit_index` , `commit_index_locked` ) |
| `commitEdgeDocs`  | `commit_edge_index_locked`  (via `commit_edge_index` ) |
| `commitIndexDocs` | `commit_index_docs`  (native apply, then `commit_index`/`commit_edge_index` per non-empty kind) |
| `dropIndex`, `noSuchIndexMsg` | `drop_index`  (the `no such index` message) |
| `indexInfo`       | `index_info`  (each info through `add_native_build`, #3751) |
| `memEstimate`, `labelPass` | `memory_usage_report`  sampling arithmetic and seen-dedup |
| `encodeOp`        | `encode_payload`  dispatch |
| `getPlan`         | `get_plan`  cache decision |
-/
namespace GQ
variable {V : Type}

/-- `create_index` / `create_index_sync`: register the label (or type),
ask the indexer (`res`), then on success register the attribute names.
The label is registered **before** the indexer can refuse. -/
def createIndex (chunk : Nat) (hc : 0 < chunk) (g : G V) (isNode : Bool) (label : String)
    (attrs : List String) (res : Bool) : G V × Bool :=
  let g1 := if isNode then (getLabelMatMut chunk hc g label).1 else (getRelMatMut chunk hc g label).1
  if res then ({ g1 with attrs := attrs.foldl nmInsert g1.attrs }, true) else (g1, false)

theorem foldl_nmInsert_mem (nm attrs : List String) (s : String) (h : s ∈ nm) :
    s ∈ attrs.foldl nmInsert nm := by
  induction attrs generalizing nm with
  | nil => exact h
  | cons a l ih =>
    apply ih; unfold nmInsert; split
    · exact h
    · split
      · exact h
      · simp [h]

theorem foldl_nmInsert_has (nm attrs : List String) (s : String) (hs : s ∈ attrs)
    (hcap : nm.length + attrs.length ≤ MAXA) : s ∈ attrs.foldl nmInsert nm := by
  induction attrs generalizing nm with
  | nil => cases hs
  | cons a l ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.1 hs with rfl | hl
    · apply foldl_nmInsert_mem; unfold nmInsert; split
      · assumption
      · split
        · simp at hcap; omega
        · simp
    · apply ih _ hl; unfold nmInsert; split
      · simp at hcap ⊢; omega
      · split
        · simp at hcap ⊢; omega
        · simp at hcap ⊢; omega

theorem resize_attrs (chunk : Nat) (hc : 0 < chunk) (g : G V) : (resize chunk hc g).attrs = g.attrs := by
  simp only [resize]; (repeat' split) <;> rfl
theorem internLabel_attrs (g : G V) (s : String) : (internLabel g s).1.attrs = g.attrs := by
  unfold internLabel; split <;> rfl
theorem getLabelMatMut_attrs (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) :
    (getLabelMatMut chunk hc g s).1.attrs = g.attrs := by
  have h1 := internLabel_attrs g s
  unfold getLabelMatMut
  generalize internLabel g s = p at h1 ⊢
  obtain ⟨g1, id⟩ := p
  simp only at h1 ⊢
  split
  · rw [resize_attrs]; exact h1
  · exact h1

-- RUST graph/src/graph/graph.rs `Graph::create_index` [PROVEN] Index.createIndex_node_spec; the native vector dispatch (`native_vector`, create_vector_index): Index.createIndexNative: createIndexNative_spec, createIndexNative_bad_options (Rust also calls graph_writes::create_index for the native column: proofs/native_index)
-- RUST graph/src/graph/graph.rs `Graph::create_index_sync` [PROVEN] Index.createIndex_node_spec (same state effect, no spawn) (also falkordb_index.create_unpopulated: proofs/native_index)
/-- The label is registered whether or not the indexer accepts the index
(Rust replies `Labels added: 1` to `CREATE INDEX` on a new label; C does not). -/
theorem createIndex_node_spec (chunk : Nat) (hc : 0 < chunk) (g : G V) (label : String)
    (attrs : List String) (res : Bool) (h : LInv g)
    (hcap : g.attrs.length + attrs.length ≤ MAXA) :
    let r := createIndex chunk hc g true label attrs res
    (getLabelId r.1 label).isSome ∧ r.2 = res ∧ (res = true → ∀ a ∈ attrs, a ∈ r.1.attrs) := by
  obtain ⟨-, hl2⟩ := getLabelMatMut_spec chunk hc g label h
  have hk := getLabelMatMut_attrs chunk hc g label
  cases res with
  | false =>
    refine ⟨?_, rfl, fun h => by cases h⟩
    show (getLabelId (getLabelMatMut chunk hc g label).1 label).isSome = true
    rw [hl2]; rfl
  | true =>
    refine ⟨?_, rfl, fun _ a ha => ?_⟩
    · show (getLabelId (getLabelMatMut chunk hc g label).1 label).isSome = true
      rw [hl2]; rfl
    · show a ∈ attrs.foldl nmInsert (getLabelMatMut chunk hc g label).1.attrs
      apply foldl_nmInsert_has _ _ _ ha; rw [hk]; exact hcap

/-- `create_index` with its native vector dispatch (#4544): with the `vector-index` feature a Vector index
(`vec`) goes to `create_vector_index`, which refuses options that are not vector options (`optsOk = false`)
before it registers the label; otherwise it registers the label, asks `FalkorDbIndex::create_vector_index`
(`res`) and on success registers the attribute names, the same steps as `createIndex`. Without `vec` it is
`createIndex` (`res` is the RediSearch indexer's answer). -/
def createIndexNative (chunk : Nat) (hc : 0 < chunk) (g : G V) (isNode : Bool) (label : String)
    (attrs : List String) (vec optsOk res : Bool) : G V × Bool :=
  if vec && !optsOk then (g, false) else createIndex chunk hc g isNode label attrs res

/-- Every path that reaches an index (any non-vector index, or a vector index with vector options) is
`createIndex`, so `createIndex_node_spec` holds of it. -/
theorem createIndexNative_spec (chunk : Nat) (hc : 0 < chunk) (g : G V) (label : String)
    (attrs : List String) (vec optsOk res : Bool) (hok : vec = true → optsOk = true) (h : LInv g)
    (hcap : g.attrs.length + attrs.length ≤ MAXA) :
    let r := createIndexNative chunk hc g true label attrs vec optsOk res
    (getLabelId r.1 label).isSome ∧ r.2 = res ∧ (res = true → ∀ a ∈ attrs, a ∈ r.1.attrs) := by
  have hv : (vec && !optsOk) = false := by cases vec <;> cases optsOk <;> simp_all
  simp only [createIndexNative, hv]
  exact createIndex_node_spec chunk hc g label attrs res h hcap

/-- A native vector index without vector options is refused and changes nothing, the label included. -/
theorem createIndexNative_bad_options (chunk : Nat) (hc : 0 < chunk) (g : G V) (isNode : Bool)
    (label : String) (attrs : List String) (res : Bool) :
    createIndexNative chunk hc g isNode label attrs true false res = (g, false) := rfl

/-- `populate_indexes_sync`: a document per entity carrying ≥ 1 indexed
attribute, holding exactly the present fields. -/
def syncDocs (ents : List Nat) (attrs : List Nat) (present : Nat → Nat → Bool) : List (Nat × List Nat) :=
  ents.filterMap (fun n => let fs := attrs.filter (present n); if fs = [] then none else some (n, fs))

-- RUST graph/src/graph/graph.rs `Graph::populate_indexes_sync` [PROVEN] Index.syncDocs_mem (RediSearch gets redisearch_fields(snapshot.fields) = native_index's redisearchFields; the native columns are built by graph_writes::populate: proofs/native_index)
theorem syncDocs_mem (ents attrs : List Nat) (present : Nat → Nat → Bool) (n : Nat) (hn : n ∈ ents)
    (hnd : ents.Nodup) :
    (∃ fs, (n, fs) ∈ syncDocs ents attrs present) ↔ ∃ a ∈ attrs, present n a = true := by
  simp only [syncDocs, List.mem_filterMap]
  constructor
  · rintro ⟨fs, m, -, hm⟩
    split at hm
    · cases hm
    · rename_i hne; cases hm
      obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil _ hne
      exact ⟨a, (List.mem_filter.1 ha).1, (List.mem_filter.1 ha).2⟩
  · rintro ⟨a, ha, hp⟩
    have hne : attrs.filter (present n) ≠ [] := List.ne_nil_of_mem (List.mem_filter.2 ⟨ha, hp⟩)
    exact ⟨attrs.filter (present n), n, hn, by simp [hne]⟩

/-- `commit_index_kind`: one document per queued id (fields filled when
present), removals passed through; nothing queued → no indexer call. -/
def commitDocs (adds : List (Nat × List Nat)) (rems : List (Nat × List Nat)) (names : List String)
    (fields : String → List Nat) (val : Nat → Nat → Option Nat) :
    Option (List (String × List (Nat × List (Nat × Nat))) × List (String × List Nat)) :=
  if adds = [] ∧ rems = [] then none else
  some (adds.map (fun (slot, ids) => let nm := (names[slot]?).getD ""
          (nm, ids.map (fun id => (id, (fields nm).filterMap (fun k => (val id k).map (k, ·)))))),
        rems.map (fun (slot, ids) => ((names[slot]?).getD "", ids)))

-- RUST graph/src/graph/graph.rs `Graph::commit_index` [PROVEN] Index.commitDocs_noop, commitDocs_every_id (takes lock, = commit_index_kind)
-- RUST graph/src/graph/graph.rs `Graph::commit_index_kind` [PROVEN] Index.commitDocs_noop, commitDocs_every_id
theorem commitDocs_noop (names : List String) (fields : String → List Nat) (val : Nat → Nat → Option Nat) :
    commitDocs [] [] names fields val = none := rfl

-- RUST graph/src/graph/graph.rs `Graph::commit_index_locked` [PROVEN] Index.commitDocs_every_id
theorem commitDocs_every_id (adds rems : List (Nat × List Nat)) (names : List String)
    (fields : String → List Nat) (val : Nat → Nat → Option Nat) (r : _)
    (h : commitDocs adds rems names fields val = some r) (slot id : Nat) (ids : List Nat)
    (hs : (slot, ids) ∈ adds) (hi : id ∈ ids) :
    ∃ nm docs, (nm, docs) ∈ r.1 ∧ ∃ fs, (id, fs) ∈ docs := by
  unfold commitDocs at h
  split at h
  · cases h
  · cases h
    exact ⟨_, _, List.mem_map.2 ⟨_, hs, rfl⟩, _, List.mem_map.2 ⟨id, hi, rfl⟩⟩

-- RUST graph/src/graph/graph.rs `Graph::commit_index_docs` [PROVEN] Index.commitIndexDocs: commitIndexDocs_skip, commitIndexDocs_native_first, commitIndexDocs_empty (apply_index_writes = native index, proofs/index_layer; commit_index/commit_edge_index = commitDocs/commitEdgeDocs)
/-- `commit_index_docs` (graph.rs): first `apply_index_writes` (the native index's
staged `docs.native`; its semantics belong to
proofs/native_index), then the RediSearch node documents iff `node_adds`/`node_removes` is
non-empty, then the edge documents iff `edge_adds`/`edge_removes` is non-empty. The ops
are the calls made, in order. -/
def commitIndexDocs (nodeAddsEmpty nodeRemsEmpty edgeAddsEmpty edgeRemsEmpty : Bool) : List String :=
  ["apply_index_writes"] ++
  (if nodeAddsEmpty && nodeRemsEmpty then [] else ["commit_index"]) ++
  (if edgeAddsEmpty && edgeRemsEmpty then [] else ["commit_edge_index"])

/-- A kind with no documents is skipped before its indexer lock is taken. -/
theorem commitIndexDocs_skip (a b c d : Bool) :
    ("commit_index" ∈ commitIndexDocs a b c d ↔ ¬(a && b)) ∧
    ("commit_edge_index" ∈ commitIndexDocs a b c d ↔ ¬(c && d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

/-- The native part is applied first, before either RediSearch publish. -/
theorem commitIndexDocs_native_first (a b c d : Bool) :
    (commitIndexDocs a b c d).head? = some "apply_index_writes" := by
  simp [commitIndexDocs]

/-- Nothing queued: only the (no-op on empty) native apply runs, no indexer is called. -/
theorem commitIndexDocs_empty : commitIndexDocs true true true true = ["apply_index_writes"] := rfl

/-- `commit_edge_index_locked`: an edge's document key is the `(src, dst, id)`
found by scanning the type's tensor; ids no longer in the tensor are skipped. -/
def commitEdgeDocs (tn : Ten) (ids : List Nat) : List (Nat × Nat × Nat) :=
  ids.filterMap (fun id => (tn.find? (·.2.2 == id)).map (fun x => (x.1, x.2.1, id)))

-- RUST graph/src/graph/graph.rs `Graph::commit_edge_index` [PROVEN] Index.commitEdgeDocs_mem (takes lock)
theorem commitEdgeDocs_mem (tn : Ten) (ids : List Nat) (s d e : Nat) (hnd : (tn.map (·.2.2)).Nodup) :
    (s, d, e) ∈ commitEdgeDocs tn ids ↔ e ∈ ids ∧ (s, d, e) ∈ tn := by
  simp only [commitEdgeDocs, List.mem_filterMap, Option.map_eq_some_iff]
  constructor
  · rintro ⟨id, hid, x, hx, he⟩
    obtain ⟨xs, xd, xe⟩ := x
    simp only [Prod.mk.injEq] at he
    obtain ⟨rfl, rfl, rfl⟩ := he
    have := List.find?_some hx; simp at this; subst this
    exact ⟨hid, List.mem_of_find?_eq_some hx⟩
  · rintro ⟨hid, hm⟩
    refine ⟨e, hid, (s, d, e), ?_, rfl⟩
    induction tn with
    | nil => cases hm
    | cons y tn ih =>
      simp only [List.map_cons, List.nodup_cons] at hnd
      rcases List.mem_cons.1 hm with rfl | hm'
      · simp
      · have : y.2.2 ≠ e := fun h => hnd.1 (h ▸ List.mem_map_of_mem hm')
        simp [this, ih hnd.2 hm']

-- RUST graph/src/index/falkordb/falkordb_index.rs `IndexDdlError::no_such_index` [PROVEN] Index.noSuchIndexMsg (with `NoSuchIndex`'s Display): dropIndex_none_noattr, noSuchIndexMsg_named
/-- The "no such index" text (`IndexDdlError::no_such_index`, falkordb_index.rs): `:L` when no attribute
is named (`db.idx.fulltext.drop('L')`, as C), else `:L(a, b)`. -/
def noSuchIndexMsg (label : String) (attrs : List String) : String :=
  let a := if attrs = [] then "" else "(" ++ ", ".intercalate attrs ++ ")"
  "Unable to drop index on :" ++ label ++ a ++ ": no such index."

/-- Any named attribute list is shown in parentheses, even a single empty name. -/
theorem noSuchIndexMsg_named (label : String) (attrs : List String) (h : attrs ≠ []) :
    noSuchIndexMsg label attrs =
      "Unable to drop index on :" ++ label ++ ("(" ++ ", ".intercalate attrs ++ ")") ++ ": no such index." := by
  simp [noSuchIndexMsg, h]

/-- `drop_index`: empty attrs expand to the index type's fields; a UNIQUE
constraint over any of them blocks the drop; otherwise the indexer decides.
`res` is the indexer's answer (#3680: `Indexer::drop_index` returns a `Result`,
propagated by `?`; `.ok d` is the number of fields dropped, 0 when none / no index). -/
def dropIndex (dependsOn : String → Bool) (fieldsOfType : List String) (label : String)
    (attrs : List String) (res : Except String Nat) : Except String Nat :=
  let eff := if attrs = [] then fieldsOfType else attrs
  if eff.any dependsOn then .error "Index supports constraint"
  else match res with
    | .error e => .error e
    | .ok dropped => if dropped > 0 then .ok dropped else .error (noSuchIndexMsg label attrs)

-- RUST graph/src/graph/graph.rs `Graph::drop_index` [PROVEN] Index.dropIndex_protects, Index.dropIndex_none_noattr, Index.dropIndex_indexer, Constraints.drop_blocked; the native vector dispatch: Index.dropVectorIndex_eq (no constraint depends on a Vector index; FalkorDbIndex::drop_vector_index's count is the answer) (the native column is dropped by falkordb_index.drop_index after the indexer confirmed the drop: proofs/native_index)
theorem dropIndex_protects (dependsOn : String → Bool) (fieldsOfType : List String) (label : String)
    (attrs : List String) (res : Except String Nat)
    (a : String) (ha : a ∈ (if attrs = [] then fieldsOfType else attrs)) (hd : dependsOn a = true) :
    dropIndex dependsOn fieldsOfType label attrs res = .error "Index supports constraint" := by
  unfold dropIndex
  rw [ite_eq_left (List.any_eq_true.2 ⟨a, ha, hd⟩)]

/-- Dropping an index that does not exist (no constraint in the way)
reports `Unable to drop index on :L: no such index.` when no attribute was named, as C. -/
theorem dropIndex_none_noattr (dependsOn : String → Bool) (fieldsOfType : List String)
    (label : String) (h : fieldsOfType.any dependsOn = false) :
    dropIndex dependsOn fieldsOfType label [] (.ok 0) =
      .error ("Unable to drop index on :" ++ label ++ ": no such index.") := by
  simp [dropIndex, h, noSuchIndexMsg]

/-- #3680: an indexer error (rebuilding the remaining fields failed) is the reply; a
positive count is returned as is. -/
theorem dropIndex_indexer (dependsOn : String → Bool) (fieldsOfType : List String) (label : String)
    (attrs : List String) (h : (if attrs = [] then fieldsOfType else attrs).any dependsOn = false) :
    (∀ e, dropIndex dependsOn fieldsOfType label attrs (.error e) = .error e) ∧
    (∀ d, 0 < d → dropIndex dependsOn fieldsOfType label attrs (.ok d) = .ok d) := by
  refine ⟨fun e => ?_, fun d hd => ?_⟩
  · unfold dropIndex; simp only at h ⊢; rw [if_neg (by simp [h])]
  · unfold dropIndex; simp only at h ⊢; rw [if_neg (by simp [h])]; simp [hd]

/-- `drop_index`'s native vector path (#4544): `FalkorDbIndex::drop_vector_index` dropped `dropped`
indexes; none is `no such index`. -/
def dropVectorIndex (label : String) (attrs : List String) (dropped : Nat) : Except String Nat :=
  if dropped > 0 then .ok dropped else .error (noSuchIndexMsg label attrs)

/-- The vector path is `dropIndex` with no constraint depending on the index
(`constraint_depends_on_index` is false for any non-Range index) and the native count as the answer. -/
theorem dropVectorIndex_eq (fieldsOfType : List String) (label : String) (attrs : List String) (dropped : Nat) :
    dropVectorIndex label attrs dropped = dropIndex (fun _ => false) fieldsOfType label attrs (.ok dropped) := by
  simp [dropVectorIndex, dropIndex]

/-- With attributes named, the message lists them all: `:L(a, b)`. -/
example : noSuchIndexMsg "L" ["a", "b"] = "Unable to drop index on :L(a, b): no such index." := by
  decide +kernel

/-- An attribute named with an empty name is still shown: `:L()`. -/
example : noSuchIndexMsg "L" [""] = "Unable to drop index on :L(): no such index." := by
  decide +kernel

/-! ## `add_native_build` / `native_build_total` (#3585; unconditional since #3751)

Both run only from `index_info`: a label with a `Building` native index reports that build's
progress. Since #4544 the loop is over every field of the info, and a Range field's column
(`IndexId::Column`) and, with the `vector-index` feature, a Vector field's native vector index
(`IndexId::Vector`) both count; a Fulltext field never does. Each index's own state is
`Graph::index_build_read` (proofs/native_index), taken here as the per-field answer
`Option Nat` (`none` = not a `Building` native index). -/

/-- The `IndexInfo` fields `add_native_build` reads and writes: `pending: i32`,
`progress: u64`, `total: u64` (graph/src/index/mod.rs). -/
structure BuildInfo where
  pending : Int
  progress : Nat
  total : Nat

-- RUST graph/src/graph/graph.rs `Graph::native_build_total` [PROVEN] Index.nativeBuildTotal (nvals of the label matrix / edge_count of the tensor, 0 when absent): addNativeBuild_pending, addNativeBuild_progress_le
/-- `native_build_total` (graph.rs): the label's `nvals` / the type's `edge_count`; a name
without a matrix counts 0. -/
def nativeBuildTotal (g : G V) (isNode : Bool) (label : String) : Nat :=
  if isNode then ((getLabelMat g label).map (·.ents.length)).getD 0
  else ((getRelMat g label).map Ten.edgeCount).getD 0

/-- An index field's type (`IndexType`, graph/src/index/mod.rs). -/
inductive FieldTy where
  | range | fulltext | vector
deriving DecidableEq

/-- What `add_native_build` takes from one field `(ty, read)`, `read` being `index_build_read` of the
field's `IndexId`: whether the field has a native index (Range or Vector; a Fulltext field is skipped
with `continue`, its read never taken) and its read. -/
def nbField (f : FieldTy × Option Nat) : Bool × Option Nat := (f.1 != .fulltext, f.2)

/-- One turn of `add_native_build`'s loop over the info's fields: the pair is
`(has a native index, index_build_read)` (`nbField`); the accumulator is `(indexes, least read)`. -/
def nbStep (acc : Option (Int × Nat)) (a : Bool × Option Nat) : Option (Int × Nat) :=
  if a.1 then
    match a.2 with
    | some read => some (match acc with | none => (1, read) | some (columns, least) => (columns + 1, min least read))
    | none => acc
  else acc

def nbFold (attrs : List (Bool × Option Nat)) : Option (Int × Nat) := attrs.foldl nbStep none

-- RUST graph/src/graph/graph.rs `Graph::add_native_build` [PROVEN] Index.addNativeBuild (#3585, unconditional since #3751; per field, Range and Vector since #4544: nbField, nbCount_fields): addNativeBuild_none, addNativeBuild_pending, addNativeBuild_progress_le, addNativeBuild_progress_min, nbFold_cols; index_build_read is proofs/native_index
/-- `add_native_build` (graph.rs); `attrs` is the info's fields through `nbField`. -/
def addNativeBuild (g : G V) (isNode : Bool) (label : String) (attrs : List (Bool × Option Nat))
    (info : BuildInfo) : BuildInfo :=
  match nbFold attrs with
  | none => info
  | some (columns, least) =>
    let total := nativeBuildTotal g isNode label
    let done := min least total
    { pending := info.pending + columns,
      progress := if info.pending > 0 then min done info.progress else done,
      total := total }

/-- Fields that are building native indexes. -/
def nbCount (attrs : List (Bool × Option Nat)) : Nat :=
  (attrs.filter (fun a => a.1 && a.2.isSome)).length

/-- Each building Range or Vector field counts, a Fulltext field never (#4544): so a field with both a
Range column and a Vector index that are building counts twice, once per index. -/
theorem nbCount_fields (fs : List (FieldTy × Option Nat)) :
    nbCount (fs.map nbField) = (fs.filter (fun f => f.1 != .fulltext && f.2.isSome)).length := by
  induction fs with
  | nil => rfl
  | cons f l ih =>
    simp only [nbCount, List.map_cons, List.filter_cons, nbField] at ih ⊢
    split <;> simp_all

theorem nbCount_cons (r : Bool) (rd : Option Nat) (l : List (Bool × Option Nat)) :
    nbCount ((r, rd) :: l) = nbCount l + (if r && rd.isSome then 1 else 0) := by
  simp only [nbCount, List.filter_cons]
  by_cases h : (r && rd.isSome) = true <;> simp [h] <;> omega

theorem nbFold_cols : ∀ (attrs : List (Bool × Option Nat)) (acc : Option (Int × Nat)),
    (attrs.foldl nbStep acc).map (·.1) =
      (match acc with
       | none => if nbCount attrs = 0 then none else some (nbCount attrs : Int)
       | some (c, _) => some (c + nbCount attrs))
  | [], acc => by cases acc <;> simp [nbCount]
  | a :: l, acc => by
    obtain ⟨r, rd⟩ := a
    have ih := nbFold_cols l (nbStep acc (r, rd))
    simp only [List.foldl_cons, ih, nbCount_cons]
    cases r <;> cases rd <;> cases acc <;> simp [nbStep] <;> omega

/-- No building Range column: the info is untouched (the label is not under native construction). -/
theorem addNativeBuild_none (g : G V) (isNode : Bool) (label : String)
    (attrs : List (Bool × Option Nat)) (info : BuildInfo) (h : nbCount attrs = 0) :
    addNativeBuild g isNode label attrs info = info := by
  have := nbFold_cols attrs none
  have hn : nbFold attrs = none := by
    unfold nbFold
    cases hf : attrs.foldl nbStep none with
    | none => rfl
    | some x => rw [hf] at this; simp [h] at this
  simp [addNativeBuild, hn]

/-- Each building Range column counts as one pending index, and the label's total is reported once. -/
theorem addNativeBuild_pending (g : G V) (isNode : Bool) (label : String)
    (attrs : List (Bool × Option Nat)) (info : BuildInfo) (h : 0 < nbCount attrs) :
    (addNativeBuild g isNode label attrs info).pending = info.pending + nbCount attrs ∧
    (addNativeBuild g isNode label attrs info).total = nativeBuildTotal g isNode label := by
  have := nbFold_cols attrs none
  have hne : ¬ nbCount attrs = 0 := by omega
  cases hf : attrs.foldl nbStep none with
  | none => rw [hf] at this; simp [hne] at this
  | some x =>
    obtain ⟨c, l⟩ := x
    rw [hf] at this
    simp [hne] at this
    simp only [addNativeBuild, nbFold, hf]
    simp [this]

/-- The reported progress never exceeds the label's entities (so `m/n` shows `m ≤ n`). -/
theorem addNativeBuild_progress_le (g : G V) (isNode : Bool) (label : String)
    (attrs : List (Bool × Option Nat)) (info : BuildInfo) (h : 0 < nbCount attrs) :
    (addNativeBuild g isNode label attrs info).progress ≤ nativeBuildTotal g isNode label := by
  have := nbFold_cols attrs none
  have hne : ¬ nbCount attrs = 0 := by omega
  cases hf : attrs.foldl nbStep none with
  | none => rw [hf] at this; simp [hne] at this
  | some x =>
    obtain ⟨c, l⟩ := x
    simp only [addNativeBuild, nbFold, hf]
    split <;> omega

/-- While RediSearch has a field pending, the progress shown is the smaller of the two. -/
theorem addNativeBuild_progress_min (g : G V) (isNode : Bool) (label : String)
    (attrs : List (Bool × Option Nat)) (info : BuildInfo) (h : 0 < nbCount attrs)
    (hp : 0 < info.pending) :
    (addNativeBuild g isNode label attrs info).progress ≤ info.progress := by
  have := nbFold_cols attrs none
  have hne : ¬ nbCount attrs = 0 := by omega
  cases hf : attrs.foldl nbStep none with
  | none => rw [hf] at this; simp [hne] at this
  | some x =>
    obtain ⟨c, l⟩ := x
    simp only [addNativeBuild, nbFold, hf]
    simp [hp]
    omega

/-- What `index_info` takes from one indexer entry: the label (or type), each field's
`(has a native index, Graph::index_build_read)` (`nbField`), and the `IndexInfo` fields the native pass touches. -/
structure InfoIn where
  label : String
  attrs : List (Bool × Option Nat)
  info : BuildInfo

-- RUST graph/src/graph/graph.rs `Graph::index_info` [PROVEN] Index.indexInfo (each info through add_native_build, unconditional since #3751; the infos are the indexer's with FalkorDbIndex::vector_index_info's native vector fields merged in, #4544): indexInfo_length, indexInfo_spec, indexInfo_progress_le; per info Index.addNativeBuild_none / _pending / _progress_le
/-- `index_info`: node infos tagged `NODE`, then edge infos tagged `RELATIONSHIP`, each passed through
`add_native_build` with its own label/type (`EntityType::Node` / `Relationship`). -/
def indexInfo (g : G V) (nodeInfos edgeInfos : List InfoIn) : List (String × BuildInfo) :=
  nodeInfos.map (fun i => ("NODE", addNativeBuild g true i.label i.attrs i.info)) ++
  edgeInfos.map (fun i => ("RELATIONSHIP", addNativeBuild g false i.label i.attrs i.info))

theorem indexInfo_length (g : G V) (a b : List InfoIn) : (indexInfo g a b).length = a.length + b.length := by
  simp [indexInfo]

/-- **`indexInfo_spec`**: every reported entry is a node (resp. relationship) info passed through
`add_native_build`, tagged by entity type; one entry per input, nodes first. -/
theorem indexInfo_spec (g : G V) (a b : List InfoIn) (t : String) (r : BuildInfo) :
    (t, r) ∈ indexInfo g a b ↔
      (t = "NODE" ∧ ∃ i ∈ a, r = addNativeBuild g true i.label i.attrs i.info) ∨
      (t = "RELATIONSHIP" ∧ ∃ i ∈ b, r = addNativeBuild g false i.label i.attrs i.info) := by
  simp only [indexInfo, List.mem_append, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro (⟨i, hi, h1, h2⟩ | ⟨i, hi, h1, h2⟩)
    · exact .inl ⟨h1.symm, i, hi, h2.symm⟩
    · exact .inr ⟨h1.symm, i, hi, h2.symm⟩
  · rintro (⟨h1, i, hi, h2⟩ | ⟨h1, i, hi, h2⟩)
    · exact .inl ⟨i, hi, h1.symm, h2.symm⟩
    · exact .inr ⟨i, hi, h1.symm, h2.symm⟩

/-- A reported node entry whose label has a building Range column shows at most the label's entities as
progress (`m/n` with `m ≤ n`), whatever else the other fields do. -/
theorem indexInfo_progress_le (g : G V) (a b : List InfoIn) (r : BuildInfo) (i : InfoIn) (hi : i ∈ a)
    (hr : r = addNativeBuild g true i.label i.attrs i.info) (h : 0 < nbCount i.attrs) :
    ("NODE", r) ∈ indexInfo g a b ∧ r.progress ≤ nativeBuildTotal g true i.label :=
  ⟨(indexInfo_spec g a b "NODE" r).2 (.inl ⟨rfl, i, hi, hr⟩),
   hr ▸ addNativeBuild_progress_le g true i.label i.attrs i.info h⟩

/-! ## `memory_usage_report` -/

/-- `(sampled_mem * count / sampled_count)`, 0 when nothing was sampled. -/
def memEstimate (sampled cnt sc : Nat) : Nat := if sc > 0 then sampled * cnt / sc else 0

theorem memEstimate_exact (sampled cnt : Nat) (h : cnt > 0) : memEstimate sampled cnt cnt = sampled := by
  simp [memEstimate, h, Nat.mul_div_cancel _ h]

/-- The `seen` pass over label matrices: a node is attributed to its first
label only; returns (per-label unprocessed counts, final seen set). -/
def labelPass : List (List Nat) → List Nat → List Nat × List Nat
  | [], seen => ([], seen)
  | rows :: rest, seen =>
    let fresh := (rows.filter (· ∉ seen))
    let r := labelPass rest (seen ++ fresh)
    (fresh.length :: r.1, r.2)

-- RUST graph/src/graph/graph.rs `Graph::memory_usage_report` [PROVEN] Index.labelPass_total, memEstimate_exact, unlabeled_le (indices_sz = RediSearch estimate + the native columns, an opaque summand)
/-- Every labeled node is counted under exactly one label: the counts sum to
the number of distinct labeled nodes (`total_labeled`). -/
theorem labelPass_total : ∀ (ls : List (List Nat)) (seen : List Nat),
    (∀ r ∈ ls, r.Nodup) →
    (labelPass ls seen).1.sum + seen.length = (labelPass ls seen).2.length
  | [], seen, _ => by simp [labelPass]
  | rows :: rest, seen, h => by
    simp only [labelPass, List.sum_cons]
    have := labelPass_total rest (seen ++ rows.filter (· ∉ seen)) (fun r hr => h r (by simp [hr]))
    simp only [List.length_append] at this; omega

/-- `unlabeled_count = node_count.saturating_sub(total_labeled)`. -/
def unlabeled (nodeCount total : Nat) : Nat := nodeCount - total
theorem unlabeled_le (a b : Nat) : unlabeled a b ≤ a := Nat.sub_le a b

/-! ## `encode_payload` dispatch -/

inductive EState | nodes | deletedNodes | edges | deletedEdges | labelsMatrices | relationMatrices
  | adjMatrix | lblsMatrix | other deriving DecidableEq

/-- What each payload state writes: (store, upper id bound) or the matrix it encodes. -/
def encodeOp (g : G V) : EState → String × Nat
  | .nodes => ("node_attrs", maxNodeId g)
  | .deletedNodes => ("deleted_nodes", g.delNodes.length)
  | .edges => ("relationship_attrs", maxRelId g)
  | .deletedEdges => ("deleted_relationships", g.delRels.length)
  | .labelsMatrices => ("label_matrices", g.labelMs.length)
  | .relationMatrices => ("relation_matrices", g.relMs.length)
  | .adjMatrix => ("adjacency", 0)
  | .lblsMatrix => ("node_labels", 0)
  | .other => ("", 0)

-- RUST graph/src/graph/graph.rs `Graph::encode_payload` [PROVEN] Index.encodeOp_nodes
theorem encodeOp_nodes (g : G V) (h : g.nodeCount ≠ 0) : (encodeOp g .nodes).2 + 1 = nodeBound g :=
  maxNodeId_lt g h

/-! ## `get_plan` cache decision -/

/-- Hit iff a cached plan exists for the stripped query text under the same
UDF version; a miss re-plans and caches only if the UDF version did not move
while planning. Returns (cached?, new cache). -/
def getPlan (cache : List (String × Nat)) (q : String) (udf udfAfter : Nat) : Bool × List (String × Nat) :=
  if (q, udf) ∈ cache then (true, cache)
  else (false, if udfAfter = udf then (q, udf) :: cache.filter (·.1 != q) else cache)

-- RUST graph/src/graph/graph.rs `Graph::get_plan` [PROVEN] Index.getPlan_hit, getPlan_stale, getPlan_then_hit (parser/planner abstract); #3305 depth/height guards: getPlanChecked: getPlanChecked_ok, getPlanChecked_reject_keeps_cache
theorem getPlan_hit (cache : List (String × Nat)) (q : String) (u u' : Nat) (h : (q, u) ∈ cache) :
    getPlan cache q u u' = (true, cache) := by simp [getPlan, h]

theorem getPlan_stale (cache : List (String × Nat)) (q : String) (u u' : Nat) (h : (q, u) ∉ cache) :
    (getPlan cache q u u').1 = false := by simp [getPlan, h]

theorem getPlan_then_hit (cache : List (String × Nat)) (q : String) (u : Nat) :
    (getPlan (getPlan cache q u u).2 q u u).1 = true := by
  unfold getPlan; by_cases h : (q, u) ∈ cache <;> simp [h]

/-- `get_plan` with the #3305 height guards, both run inside `optimize` on either
path: `depthOk` is `Planner::check_depth` on the planned (or cached) tree,
`heightOk` is `Planner::check_height` on the optimized tree. A rejection returns
`Err` (`none`) before the miss path caches, so the cache is unchanged; otherwise
it is `getPlan`. -/
def getPlanChecked (cache : List (String × Nat)) (q : String) (udf udfAfter : Nat)
    (depthOk heightOk : Bool) : Option Bool × List (String × Nat) :=
  if (q, udf) ∈ cache then
    (if depthOk && heightOk then some true else none, cache)
  else if depthOk && heightOk then
    (some false, (getPlan cache q udf udfAfter).2)
  else (none, cache)

/-- **PROVEN**: when both guards pass, the decision and cache are `getPlan`'s. -/
theorem getPlanChecked_ok (cache : List (String × Nat)) (q : String) (u u' : Nat) :
    getPlanChecked cache q u u' true true =
      (some (getPlan cache q u u').1, (getPlan cache q u u').2) := by
  unfold getPlanChecked getPlan; by_cases h : (q, u) ∈ cache <;> simp [h]

/-- **PROVEN**: a rejected query never touches the plan cache. -/
theorem getPlanChecked_reject_keeps_cache (cache : List (String × Nat)) (q : String)
    (u u' : Nat) (d h : Bool) (hr : (getPlanChecked cache q u u' d h).1 = none) :
    (getPlanChecked cache q u u' d h).2 = cache := by
  unfold getPlanChecked at *
  by_cases hm : (q, u) ∈ cache
  · simp [hm]
  · cases d <;> cases h <;> simp_all

/-- `is_synced`: conjunction over every matrix and tensor. -/
def isSynced (flags : List Bool) : Bool := flags.all id
-- RUST graph/src/graph/graph.rs `Graph::is_synced` [PROVEN] Index.isSynced_iff
theorem isSynced_iff (flags : List Bool) : isSynced flags = true ↔ ∀ b ∈ flags, b = true := by
  simp [isSynced]

end GQ
