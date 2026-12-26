import VectorIndex.SearchGraph

/-!
# Writing into one graph: which entries change (#4315)

#4315's claim, copied unchanged, and a model of `GraphWriter` in
`graph/src/index/falkordb/vector/insert.rs` that proves it: a write changes one id's entry, and no
other's (L1's part at one graph).

A write edits the stored graph (`Stored`, in `SearchGraph.lean`) in this order:

| here | there |
| --- | --- |
| `Edit.links` | `VectorSearchGraph::set_links`: a reverse link, a prune, a repair, the guard |
| `Edit.entryPoint` | `VectorSearchGraph::set_entry_point` |
| `applyAll` | the edits of one step, one after the other |
| `insert` | `GraphWriter::insert`: a record's removal and its repairs, the new record, its reverse links |
| `tombstone` | `GraphWriter::insert_tombstone` |

What the model leaves out:
- Which links are chosen. `Choice` holds the edits, any at all, as a function of the graph they
  start from. So the claim holds whatever the search, the prune, the repair and the guard pick.
- The in-links `GraphWriter` keeps, which only the choices read.
- A panic. `set_links` and `set_entry_point` panic on an id with no record; here they change nothing.
-/

namespace VectorIndex4030

/-- A write changes one id's entry, and no other's. -/
def WriteEntries (insert tombstone : Graph → EntityId → Graph) : Prop :=
  ∀ g x y, (insert g x).entry x = some .record ∧ (tombstone g x).entry x = some .tombstone ∧
    (y ≠ x → (insert g x).entry y = g.entry y ∧ (tombstone g x).entry y = g.entry y)

end VectorIndex4030

namespace VectorIndex.Insert

open VectorIndex4030 VectorIndex.SearchGraph

inductive Edit where
  | links (id : EntityId) (links : List EntityId)
  | entryPoint (id : EntityId)

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::set_links` [CONDITIONAL] Insert.Edit.links: apply_entry; VectorSearchGraph's edits are `Stored`'s (their CONDITIONAL rows in SearchGraph.lean); the linkers it updates are not modelled, tested by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::link_if_room` [CONDITIONAL] Insert.Edit.links: apply_entry; as GraphWriter::set_links; the room is tested by a_reverse_link_uses_the_room_then_prunes
def apply (g : Stored) : Edit → Stored
  | .links id links => if (g.records id).isSome then g.setLinks id links else g
  | .entryPoint id => if (g.records id).isSome then g.setEntryPoint id else g

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::set_or_prune` [CONDITIONAL] Insert.applyAll: applyAll_entry, whatever the prune leaves; as GraphWriter::set_links; the links it leaves are tested by a_reverse_link_uses_the_room_then_prunes and a_prune_replaces_a_dead_link_and_the_guard_asks_the_neighbours
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::guard` [CONDITIONAL] Insert.applyAll: applyAll_entry; as GraphWriter::set_links; what it keeps reachable is tested by rewrites_strand_no_id
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::relink` [CONDITIONAL] Insert.applyAll: applyAll_entry; as GraphWriter::set_links; its choice is tested by a_stranded_id_goes_to_the_closest_host_with_room_or_a_link_to_spare and the_last_resort_looks_at_a_capped_number_of_records
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::link_from` [CONDITIONAL] Insert.applyAll: applyAll_entry; as GraphWriter::relink
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::replace_spare` [CONDITIONAL] Insert.applyAll: applyAll_entry; as GraphWriter::relink
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::move_entry_point` [CONDITIONAL] Insert.Edit.entryPoint: apply_entry; VectorSearchGraph's edits are `Stored`'s; its choice is tested by a_deleted_entry_point_is_replaced and a_deleted_or_rewritten_entry_point_cuts_nothing_off
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::choose_entry_point` [CONDITIONAL] Insert.applyAll: applyAll_entry; VectorSearchGraph's edits are `Stored`'s; its choice is tested by the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable
def applyAll (g : Stored) (edits : List Edit) : Stored := edits.foldl apply g

/-- What a write picks, from the graph each step starts from: a removed record's repairs, the new
    record's links, the edits after it, and those after a tombstone. -/
structure Choice where
  repairs : Stored → EntityId → List Edit
  links : Stored → EntityId → List EntityId
  after : Stored → EntityId → List Edit
  afterTombstone : Stored → EntityId → List Edit

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::remove` [CONDITIONAL] Insert.remove: remove_entry (no other id's entry changes); VectorSearchGraph's edits are `Stored`'s; the repairs are tested by rewrites_strand_no_id
def remove (c : Choice) (g : Stored) (x : EntityId) : Stored :=
  applyAll (g.removeRecord x) (c.repairs (g.removeRecord x) x)

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::insert` [CONDITIONAL] Insert.insert: insert_entry, writeEntries (#4315's WriteEntries), for any choice of links; VectorSearchGraph's edits are `Stored`'s (their CONDITIONAL rows in SearchGraph.lean); tested by an_id_is_what_its_last_write_made_it
def insert (c : Choice) (g : Stored) (x : EntityId) : Stored :=
  let cleared := if (g.records x).isSome then remove c g x else g
  let written := cleared.insertRecord x (c.links cleared x)
  applyAll written (c.after written x)

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::insert_tombstone` [CONDITIONAL] Insert.tombstone: tombstone_entry, writeEntries (#4315's WriteEntries); VectorSearchGraph's edits are `Stored`'s (their CONDITIONAL rows in SearchGraph.lean); tested by an_id_is_what_its_last_write_made_it
def tombstone (c : Choice) (g : Stored) (x : EntityId) : Stored :=
  applyAll (g.insertTombstone x) (c.afterTombstone (g.insertTombstone x) x)

/-- New links, or a new entry point, change no entry: a deleted record stays deleted. -/
theorem apply_entry (g : Stored) (edit : Edit) (y : EntityId) :
    (apply g edit).toGraph.entry y = g.toGraph.entry y := by
  cases edit with
  | links id links =>
    simp only [apply]
    split
    · next h => exact setLinks_entry g id y links h
    · rfl
  | entryPoint id =>
    simp only [apply]
    split <;> rfl

theorem applyAll_entry (edits : List Edit) (g : Stored) (y : EntityId) :
    (applyAll g edits).toGraph.entry y = g.toGraph.entry y := by
  induction edits generalizing g with
  | nil => rfl
  | cons edit rest ih => exact (ih (apply g edit)).trans (apply_entry g edit y)

theorem remove_entry (c : Choice) (g : Stored) (x y : EntityId) (h : y ≠ x) :
    (remove c g x).toGraph.entry y = g.toGraph.entry y := by
  rw [remove, applyAll_entry, removeRecord_entry, if_neg h]

theorem insert_entry (c : Choice) (g : Stored) (x y : EntityId) :
    (insert c g x).toGraph.entry y = if y = x then some .record else g.toGraph.entry y := by
  simp only [insert]
  rw [applyAll_entry, insertRecord_entry]
  split
  · rfl
  · next h =>
    split
    · exact remove_entry c g x y h
    · rfl

theorem tombstone_entry (c : Choice) (g : Stored) (x y : EntityId) :
    (tombstone c g x).toGraph.entry y = if y = x then some .tombstone else g.toGraph.entry y := by
  rw [tombstone, applyAll_entry, insertTombstone_entry]

/-- A stored graph with `g`'s entries and entry point. -/
def store (g : Graph) : Stored :=
  { records := fun id => (g.entry id).map fun _ => g.links id
    tombstones := fun id => g.entry id = some .tombstone
    entryPoint := g.entryPoint }

theorem store_entry (g : Graph) (id : EntityId) : (store g).toGraph.entry id = g.entry id := by
  cases h : g.entry id with
  | none => simp [Stored.toGraph, Stored.entry, store, h]
  | some entry => cases entry <;> simp [Stored.toGraph, Stored.entry, store, h]

/-- #4315's claim, whatever links a write picks. -/
theorem writeEntries (c : Choice) :
    WriteEntries (fun g x => (insert c (store g) x).toGraph)
      (fun g x => (tombstone c (store g) x).toGraph) := by
  intro g x y
  simp only [insert_entry, tombstone_entry, store_entry, if_true, true_and]
  intro h
  simp [h]

/-! ## Not covered

The links a write picks, which the claim does not depend on. Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::new` [NOT COVERED] lists the linkers of a graph it does not change; tested by the_same_writes_give_the_same_lists
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::count` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::add` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::remove` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::over_main` [NOT COVERED] as GraphWriter::new, with counts; tested by the_same_writes_give_the_same_lists
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::with` [NOT COVERED] reads the in-links of a graph it does not change; tested by the_same_writes_give_the_same_lists
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::linkers` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::graph` [NOT COVERED] a field read; every test reads through it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::into_graph` [NOT COVERED] a field moved out
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::is_live` [NOT COVERED] `VectorSearchGraph::entry` is a record; tested by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::live_ids` [NOT COVERED] an iterator over the records; tested by the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::links` [NOT COVERED] a copy of the stored list; tested by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::replace_dead` [NOT COVERED] the live ids a list leads to; tested by a_prune_replaces_a_dead_link_and_the_guard_asks_the_neighbours and a_rewrite_relinks_what_a_dead_link_led_to
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::is_stranded` [NOT COVERED] the linkers are not modelled; tested by the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable

end VectorIndex.Insert
