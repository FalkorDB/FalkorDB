import VectorIndex.Graph

/-!
# `VectorSearchGraph`: what each edit does to an id's entry and links

A model of `graph/src/index/falkordb/vector/search_graph.rs` over #4313's `Graph`. The stored
graph is a map from ids to lists (`LinkBlocks`), a set of ids (a `RoaringTreemap`) and an entry point.

The rows marked CONDITIONAL rest on two contracts, which the Rust unit tests check against plain
maps (`a_graph_reads_back_what_its_edits_wrote`):

* `LinkBlocks` is a map: `set` and `remove` change one id's list. `VectorIndex/LinkBlocks.lean`
  proves this inside a block; the pages above the blocks are not modelled.
* `RoaringTreemap`, from the roaring crate, is a set.
-/

namespace VectorIndex.SearchGraph

open VectorIndex4030

structure Stored where
  records : EntityId → Option (List EntityId)
  tombstones : EntityId → Bool
  entryPoint : Option EntityId

def set {α : Type} (f : EntityId → α) (id : EntityId) (value : α) : EntityId → α :=
  fun x => if x = id then value else f x

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::entry` [CONDITIONAL] insertRecord_entry, insertTombstone_entry; LinkBlocks is a map and RoaringTreemap a set
def Stored.entry (g : Stored) (id : EntityId) : Option Entry :=
  if g.tombstones id then some .tombstone
  else if (g.records id).isSome then some .record
  else none

/-- The stored graph as #4313's `Graph`. A deleted record's links are still there. -/
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::has_record` [CONDITIONAL] insertRecord_entry, removeRecord_entry; LinkBlocks is a map
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::links` [CONDITIONAL] insertRecord_links, setLinks_links; LinkBlocks is a map
def Stored.toGraph (g : Stored) : Graph :=
  { entry := g.entry, links := fun id => (g.records id).getD [], entryPoint := g.entryPoint }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::new` [CONDITIONAL] empty_entry; LinkBlocks::new is an empty map, and the offset width it picks is offsets_fit in LinkBlocks.lean
def Stored.empty : Stored := { records := fun _ => none, tombstones := fun _ => false, entryPoint := none }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::insert_record` [CONDITIONAL] insertRecord_entry, insertRecord_links, write_entryPoint; LinkBlocks is a map and RoaringTreemap a set
def Stored.insertRecord (g : Stored) (id : EntityId) (links : List EntityId) : Stored :=
  { g with records := set g.records id (some links), tombstones := set g.tombstones id false }

/-- Called on an id that has a record; the Rust returns an error for any other. -/
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::set_links` [CONDITIONAL] setLinks_entry, setLinks_links, write_entryPoint; LinkBlocks is a map
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::write_links` [CONDITIONAL] insertRecord_links, setLinks_links; LinkBlocks is a map and LinkBlocks::widen keeps it, tested by a_graph_widens_at_its_first_id_past_u32
def Stored.setLinks (g : Stored) (id : EntityId) (links : List EntityId) : Stored :=
  { g with records := set g.records id (some links) }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::remove_record` [CONDITIONAL] removeRecord_entry, removeRecord_links, removeRecord_entryPoint; LinkBlocks is a map; the bool it returns is not modelled, tested by a_graph_reads_back_what_its_edits_wrote
def Stored.removeRecord (g : Stored) (id : EntityId) : Stored :=
  { g with
    records := set g.records id none
    entryPoint := if (g.records id).isSome ∧ g.entryPoint = some id then none else g.entryPoint }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::insert_tombstone` [CONDITIONAL] insertTombstone_entry, insertTombstone_links; RoaringTreemap is a set
def Stored.insertTombstone (g : Stored) (id : EntityId) : Stored :=
  { g with tombstones := set g.tombstones id true }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::insert_tombstones` [CONDITIONAL] insertTombstones_entry, insertTombstones_links; RoaringTreemap is a set, and the record count beside it is not modelled (its row); tested against plain sets by a_graph_reads_back_what_its_edits_wrote
def Stored.insertTombstones (g : Stored) (ids : EntityId → Bool) : Stored :=
  { g with tombstones := fun x => g.tombstones x || ids x }

-- RUST graph/src/index/falkordb/vector/search_graph.rs `for_each_id` [NOT COVERED] a walk over the roaring crate's bitmaps, the set `insertTombstones` reads; tested by a_graph_reads_back_what_its_edits_wrote, with ids past u32
-- RUST graph/src/index/falkordb/vector/search_graph.rs `try_for_each_id` [NOT COVERED] `for_each_id` until its function's first error; tested by a_fold_keeps_every_ids_newest_entry and a_fold_without_a_records_vector_says_so
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::tombstones` [NOT COVERED] a field read; the fold reads it, tested by a_fold_keeps_every_ids_newest_entry

/-- Called on an id that has a record; the Rust returns an error for any other. -/
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::set_entry_point` [CONDITIONAL] setEntryPoint_holds; LinkBlocks is a map
def Stored.setEntryPoint (g : Stored) (id : EntityId) : Stored := { g with entryPoint := some id }

theorem empty_entry (id : EntityId) : Stored.empty.toGraph.entry id = none := by
  simp [Stored.empty, Stored.toGraph, Stored.entry]

/-- Inserting makes the id's entry a record, a tombstone of it included, and no other's. -/
theorem insertRecord_entry (g : Stored) (id x : EntityId) (links : List EntityId) :
    (g.insertRecord id links).toGraph.entry x
      = if x = id then some .record else g.toGraph.entry x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.entry, Stored.insertRecord, set, h]

theorem insertRecord_links (g : Stored) (id x : EntityId) (links : List EntityId) :
    (g.insertRecord id links).toGraph.links x = if x = id then links else g.toGraph.links x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.insertRecord, set, h]

/-- Rewriting a record's links changes no entry: a deleted record stays deleted. -/
theorem setLinks_entry (g : Stored) (id x : EntityId) (links : List EntityId)
    (hrecord : (g.records id).isSome) :
    (g.setLinks id links).toGraph.entry x = g.toGraph.entry x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.entry, Stored.setLinks, set, h, hrecord]

theorem setLinks_links (g : Stored) (id x : EntityId) (links : List EntityId) :
    (g.setLinks id links).toGraph.links x = if x = id then links else g.toGraph.links x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.setLinks, set, h]

/-- Removing a record leaves the id a tombstone if it had one, else no entry. -/
theorem removeRecord_entry (g : Stored) (id x : EntityId) :
    (g.removeRecord id).toGraph.entry x
      = if x = id then (if g.tombstones id then some .tombstone else none)
        else g.toGraph.entry x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.entry, Stored.removeRecord, set, h]

/-- A removed record has no links, and every other keeps its own, links to the id included. -/
theorem removeRecord_links (g : Stored) (id x : EntityId) :
    (g.removeRecord id).toGraph.links x = if x = id then [] else g.toGraph.links x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.removeRecord, set, h]

/-- A tombstone hides the id, whatever it was, and no other. -/
theorem insertTombstone_entry (g : Stored) (id x : EntityId) :
    (g.insertTombstone id).toGraph.entry x
      = if x = id then some .tombstone else g.toGraph.entry x := by
  by_cases h : x = id <;> simp [Stored.toGraph, Stored.entry, Stored.insertTombstone, set, h]

/-- A tombstone keeps every record's links, so a search can pass through a deleted one. -/
theorem insertTombstone_links (g : Stored) (id x : EntityId) :
    (g.insertTombstone id).toGraph.links x = g.toGraph.links x := rfl

/-- Tombstones at once hide each of the ids, whatever it was, and no other. -/
theorem insertTombstones_entry (g : Stored) (ids : EntityId → Bool) (x : EntityId) :
    (g.insertTombstones ids).toGraph.entry x
      = if ids x then some .tombstone else g.toGraph.entry x := by
  by_cases h : ids x <;> simp [Stored.toGraph, Stored.entry, Stored.insertTombstones, h]

theorem insertTombstones_links (g : Stored) (ids : EntityId → Bool) (x : EntityId) :
    (g.insertTombstones ids).toGraph.links x = g.toGraph.links x := rfl

/-- The entry point, if there is one, has a record. -/
def EntryPointHolds (g : Stored) : Prop :=
  ∀ e, g.entryPoint = some e → (g.records e).isSome

theorem setEntryPoint_holds (g : Stored) (id : EntityId) (h : (g.records id).isSome) :
    EntryPointHolds (g.setEntryPoint id) := by
  intro e he
  simp only [Stored.setEntryPoint, Option.some.injEq] at he
  exact he ▸ h

theorem removeRecord_entryPoint (g : Stored) (id : EntityId) (h : EntryPointHolds g) :
    EntryPointHolds (g.removeRecord id) := by
  intro e he
  simp only [Stored.removeRecord] at he
  split at he
  · cases he
  · next hne =>
    have hrecord := h e he
    have : e ≠ id := fun heq => hne (heq ▸ ⟨hrecord, he⟩)
    simp [Stored.removeRecord, set, this, hrecord]

theorem write_entryPoint (g : Stored) (id : EntityId) (links : List EntityId)
    (h : EntryPointHolds g) :
    EntryPointHolds (g.insertRecord id links) ∧ EntryPointHolds (g.setLinks id links) := by
  constructor <;> intro e he <;> have := h e he <;> by_cases heq : e = id <;>
    simp [Stored.insertRecord, Stored.setLinks, set, heq, this]

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/search_graph.rs `Links::iter` [NOT COVERED] an iterator over the stored list; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::iter_links` [NOT COVERED] `Links::iter` over `VectorSearchGraph::links`, empty for an id with no record; tested by a_dead_record_gives_each_linker_its_closest_links_and_each_link_its_closest_linkers, whose lists are written out
-- RUST graph/src/index/falkordb/vector/search_graph.rs `treemap_bytes` [NOT COVERED] allocated bytes are outside the model; tested by memory_usage_equals_the_allocators_live_bytes
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::record_ids` [NOT COVERED] an iterator over the blocks; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::record_set` [NOT COVERED] the blocks' bits as a roaring set, `LinkBlocks::id_set`; tested against the records read back by a_graph_reads_back_what_its_edits_wrote, and by a_record_set_holds_each_record_across_every_boundary
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::record_count` [NOT COVERED] a counter of the records no tombstone hides, kept beside the map and not modelled; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::tombstone_count` [NOT COVERED] the roaring crate's count; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::entry_point` [NOT COVERED] a field read; tested by a_graph_reads_back_what_its_edits_wrote
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::max_links` [NOT COVERED] a field read; tested by a_reverse_link_uses_the_room_then_prunes
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::shrink_to_fit` [NOT COVERED] allocated bytes are outside the model; tested by memory_usage_equals_the_allocators_live_bytes
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::memory_usage` [NOT COVERED] allocated bytes are outside the model; tested by memory_usage_equals_the_allocators_live_bytes

end VectorIndex.SearchGraph
