import VectorIndex.SearchGraph

/-!
# One vector index in one version: CREATE, DROP and what the index holds (#4320)

#4320's claim, copied unchanged, and a model of one index of
`graph/src/index/falkordb/falkordb_index.rs` in one version of the graph
(`graph/src/index/falkordb/vector/version.rs`) that proves it (`createDrop`).

A version is the label's entities, the attribute's values, and the index if there is one. #4030's
`Engine` has more operations than this Task adds: a query, a write, the jobs, a save and a load.
`Later` is those, any at all, and the claim holds whatever they are.

What the model leaves out:
- A statement that names several attributes: the model has one. The `Indexer`, which has the
  definition of every index, checks them all before any changes.
- The generation, by which a job tells an index from one dropped before it: tested by
  a_vector_index_created_again_is_a_new_index.
- The refusals' texts, and the row of the index in `db.indexes()`: the `Indexer`'s, tested by
  test29_vector_option_limits and vector_ddl_takes_the_range_route.
-/

namespace VectorIndex4030

/-- #4320, for L5 and L7: CREATE reports the given options or the defaults, builds unless
    the label is empty (then it holds at once), and changes no entity; DROP removes the
    options; `held` lists the live ids once; `graphs` counts the graphs a query searches. -/
def CreateDrop (M : Model) : Prop :=
  (∀ v g u, M.create v g = .ok u → M.options u = some g.resolve ∧
    (M.building u = true ↔ M.ids v ≠ []) ∧ M.ids u = M.ids v ∧ M.prop u = M.prop v ∧
    (M.ids v = [] → Holds M g.resolve u)) ∧
  (∀ v, M.options (M.drop v) = none ∧ M.ids (M.drop v) = M.ids v ∧ M.prop (M.drop v) = M.prop v) ∧
  (∀ v, (M.held v).Nodup ∧ (∀ x, x ∈ M.held v ↔ Live (M.stack v) x) ∧ M.graphs v = (M.stack v).length)

end VectorIndex4030

namespace VectorIndex.Version

open VectorIndex4030 VectorIndex.SearchGraph

/-- A stored graph and the ids that have an entry in it, each once: `record_set` and `tombstones`
    together. -/
structure Listed where
  graph : Stored
  ids : List EntityId
  once : ids.Nodup
  complete : ∀ x, x ∈ ids ↔ (graph.toGraph.entry x).isSome

def Listed.empty : Listed :=
  { graph := Stored.empty, ids := [], once := List.nodup_nil
    complete := fun x => by simp [empty_entry] }

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::graphs_not_in_main` [MODELLED] Index.newer, reversed: `sealed`, `open` and `unfolded` one after another, oldest first; tested by held_ids_and_the_counts_follow_the_newest_entry
structure Index where
  given : Given
  building : Bool
  main : Listed
  /-- Every other graph, newest first. -/
  newer : List Listed

structure Version where
  /-- The label's entities. -/
  ids : List EntityId
  prop : EntityId → Option Val
  index : Option Index

-- RUST graph/src/index/falkordb/vector/version.rs `refuses` [CONDITIONAL] refuses_zero, refuses_defaults; which values the released engine refuses is measured, not proved: tested by create_refuses_what_the_released_engine_does and tests/flow/test_index_create.py's test29_vector_option_limits
def refuses (g : Given) : Bool :=
  decide (0 < g.dim) &&
    (g.m.getD 16 == 1 || decide (32767 < g.m.getD 16) || g.dim * 4 % 2 ^ 64 == 0)

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::new` [CONDITIONAL] Index.new: createDrop (nothing held, one graph); the M that main is made with, 16 for a 0, is not modelled, tested by options_are_the_given_ones_or_the_defaults
def Index.new (g : Given) (building : Bool) : Index :=
  { given := g, building := building, main := Listed.empty, newer := [] }

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::create_vector_index` [CONDITIONAL] createDrop; `has_entities` is whether the label's matrix (the type's tensor) has an entry, GraphBLAS's count; the `Indexer` refuses before it (`v.index.isSome`, `refuses`); the generation is not modelled, tested by a_vector_index_created_again_is_a_new_index and vector_ddl_takes_the_range_route
def create (v : Version) (g : Given) : Except String Version :=
  if v.index.isSome then .error "already indexed"
  else if refuses g then .error "refused options"
  else .ok { v with index := some (Index.new g (!v.ids.isEmpty)) }

/-- `FalkorDbIndex::drop_index` (its row is in proofs/native_index) for a Vector index, one attribute;
    tested by vector_ddl_takes_the_range_route. -/
def drop (v : Version) : Version := { v with index := none }

/-- The ids whose newest entry is a record, as the test-only `held_ids` collects them: each graph
    adds its records that no newer graph decided. -/
def heldFrom (decided : EntityId → Bool) : List Listed → List EntityId
  | [] => []
  | g :: gs =>
    g.ids.filter (fun x => !decided x && g.graph.toGraph.entry x == some .record) ++
      heldFrom (fun x => decided x || (g.graph.toGraph.entry x).isSome) gs

-- RUST graph/src/index/falkordb/vector/version.rs `entry_count` [MODELLED] g.ids.length: `Listed.once` and `Listed.complete` say that each id with an entry counts once, a record its own graph's tombstone hides included; tested by held_ids_and_the_counts_follow_the_newest_entry
def Listed.hasEntry (g : Listed) : Bool := !g.ids.isEmpty

/-- The graphs a query searches, newest first. -/
def Index.searched (i : Index) : List Listed := i.newer.filter Listed.hasEntry ++ [i.main]

def stack (v : Version) : Stack :=
  match v.index with
  | none => []
  | some i => i.searched.map (·.graph.toGraph)

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::graph_count` [CONDITIONAL] Index.graphCount: createDrop (graphCount_eq), on entry_count, whose row is MODELLED
def Index.graphCount (i : Index) : Nat := 1 + (i.newer.filter Listed.hasEntry).length

/-- #4030's operations that later Tasks add. -/
structure Later where
  W : Type
  label : String
  query : Version → Nat → Array Float → Except String (List (EntityId × Float))
  write : Version → W → Version × Bool
  build : Version → Version
  fold : Version → Version
  sealOpen : Version → Version
  merge : Version → Version
  save : Version → ByteArray
  load : ByteArray → Option Version

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::options` [CONDITIONAL] createDrop (`options`); as ResolvedVectorOptions::new
-- RUST graph/src/index/falkordb/vector/version.rs `ResolvedVectorOptions::new` [CONDITIONAL] createDrop: #4030's Given.resolve; the metric arrives in lower case (runtime.rs's map_to_index_options) and is one of the three names; tested by options_are_the_given_ones_or_the_defaults. `db.indexes()` fills the defaults in procedures.rs, tested by tests/flow/test_index_create.py's test29_vector_option_limits
def model (l : Later) : Model where
  V := Version
  W := l.W
  label := l.label
  ids := Version.ids
  prop := Version.prop
  options v := v.index.map (·.given.resolve)
  building v := (v.index.map Index.building).getD false
  held v := (v.index.map fun i => heldFrom (fun _ => false) (i.newer ++ [i.main])).getD []
  query := l.query
  write := l.write
  create := create
  drop := drop
  build := l.build
  fold := l.fold
  sealOpen := l.sealOpen
  merge := l.merge
  graphs v := (v.index.map Index.graphCount).getD 0
  save := l.save
  load := l.load
  stack := stack

theorem heldFrom_mem (gs : List Listed) (decided : EntityId → Bool) (x : EntityId) :
    x ∈ heldFrom decided gs ↔
      decided x = false ∧ newest (gs.map (·.graph.toGraph)) x = some .record := by
  induction gs generalizing decided with
  | nil => simp [heldFrom, newest]
  | cons g gs ih =>
    have hc := g.complete x
    simp only [heldFrom, List.mem_append, List.mem_filter, ih, List.map_cons, newest]
    cases he : g.graph.toGraph.entry x with
    | none => simp [hc, he]
    | some e => cases e <;> cases decided x <;> simp [hc, he]

theorem heldFrom_nodup (gs : List Listed) (decided : EntityId → Bool) :
    (heldFrom decided gs).Nodup := by
  induction gs generalizing decided with
  | nil => simp [heldFrom]
  | cons g gs ih =>
    refine List.nodup_append.2 ⟨g.once.filter _, ih _, ?_⟩
    intro a ha b hb hab
    subst hab
    have hrecord : g.graph.toGraph.entry a = some .record := by
      simpa using (Bool.and_eq_true_iff.1 (List.mem_filter.1 ha).2).2
    have := ((heldFrom_mem gs _ a).1 hb).1
    simp [hrecord] at this

/-- A graph with no entry decides no id, so a query need not search it. -/
theorem newest_filter (gs : List Listed) (rest : Stack) (x : EntityId) :
    newest ((gs.filter Listed.hasEntry).map (·.graph.toGraph) ++ rest) x
      = newest (gs.map (·.graph.toGraph) ++ rest) x := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    by_cases h : g.hasEntry
    · simp [List.filter_cons, h, newest, ih]
    · have hnil : g.ids = [] := by simpa [Listed.hasEntry] using h
      have hnone : g.graph.toGraph.entry x = none := by
        have := g.complete x
        simpa [hnil] using this
      simp [List.filter_cons, h, newest, ih, hnone]

theorem graphCount_eq (i : Index) : i.graphCount = i.searched.length := by
  simp [Index.graphCount, Index.searched, Nat.add_comm]

/-- An index whose graph is empty is right for a label with no entities. -/
theorem holds_new (l : Later) (v : Version) (g : Given) (building : Bool) (h : v.ids = []) :
    Holds (model l) g.resolve { v with index := some (Index.new g building) } := by
  refine ⟨fun x => ?_, Stored.empty.toGraph, ?_, ?_, ?_⟩
  · simp [Live, model, stack, Index.searched, Index.new, Listed.empty, newest, empty_entry,
      Engine.expected, h]
  · simp [model, stack, Index.searched, Index.new, Listed.empty]
  · simp [empty_entry]
  · simp [empty_entry]

/-- #4320's claim, whatever the later Tasks' operations are. -/
theorem createDrop (l : Later) : CreateDrop (model l) := by
  refine ⟨fun v g u h => ?_, fun v => ⟨rfl, rfl, rfl⟩, fun v => ?_⟩
  · simp only [model, create] at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    refine ⟨rfl, ?_, rfl, rfl, holds_new l v g _⟩
    simp [model, Index.new]
  · cases hi : v.index with
    | none => simp [model, stack, hi, Live, newest]
    | some i =>
      refine ⟨by simpa [model, hi] using heldFrom_nodup _ _, fun x => ?_, ?_⟩
      · simp only [model, hi, Option.map_some, Option.getD_some, heldFrom_mem, true_and, Live,
          stack, Index.searched, List.map_append, newest_filter]
      · simp [model, stack, hi, graphCount_eq]

/-- Dimension 0 refuses no M: the index holds nothing. -/
theorem refuses_zero (g : Given) (h : g.dim = 0) : refuses g = false := by simp [refuses, h]

/-- With no M given, or with 0 for the default, only a dimension of 2⁶² or more is refused. -/
theorem refuses_defaults (g : Given) (hm : g.m = none ∨ g.m = some 0) (hd : g.dim < 2 ^ 62) :
    refuses g = false := by
  rcases hm with h | h <;> simp [refuses, h] <;> omega

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::entries_not_in_main` [NOT COVERED] the sum of entry_count, which no claim reads; tested by held_ids_and_the_counts_follow_the_newest_entry
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::memory_usage` [NOT COVERED] allocated bytes are outside the model; tested by memory_usage_is_what_every_graph_allocated
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::entry` [NOT COVERED] a map lookup; tested by a_vector_index_created_again_is_a_new_index
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::entry_mut` [NOT COVERED] a map lookup, with no caller until #4321
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::writer_record` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::writer_rebase` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_catch_up` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_insert` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::batch_len` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_read` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_add` [NOT COVERED] unreachable!: no indexer batch and no writer reaches a vector index through it
-- RUST graph/src/index/mod.rs `IndexType::in_redisearch` [NOT COVERED] whether RediSearch holds Vector indexes depends on the build; tested by vector_ddl_takes_the_range_route
-- RUST graph/src/index/indexer.rs `Indexer::vector_options` [NOT COVERED] a map lookup; tested by vector_ddl_takes_the_range_route
-- RUST graph/src/graph/graph.rs `Graph::vector_index_options` [NOT COVERED] `Indexer::vector_options` of the entity's `Indexer`; tested by vector_ddl_takes_the_range_route

end VectorIndex.Version
