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
| `opened` | `GraphWriter::rewriting`'s open: its tombstones at once, then the entry point's hand-over |
| `insertAsIs` | `GraphWriter::insert_as_is`: a record a newer graph decides, with the links given |

What the model leaves out:
- Which ids a newer graph decides: the writer never scores, relinks or edits them, which only the
  choices read.
- Which links are chosen. `Choice` holds the edits, any at all, as a function of the graph they
  start from. So the claim holds whatever the search, the prune, the repair and the guard pick.
- The in-links `GraphWriter` keeps, which only the choices read.
- An error. A writer that returns one is dropped, and its graph with it. `set_links` and
  `set_entry_point` return one for an id with no record; here they change nothing.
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

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::set_or_prune` [CONDITIONAL] Insert.applyAll: applyAll_entry, whatever the prune leaves; as GraphWriter::set_links; the links it leaves are tested by a_reverse_link_uses_the_room_then_prunes, a_prune_replaces_a_dead_link_and_the_guard_asks_the_neighbours and a_prune_keeps_ids_a_newer_graph_decides_while_there_is_room; the live ids a decided id cut past the room led to go to the guard, tested by the same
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

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::insert` [CONDITIONAL] Insert.insert: insert_entry, writeEntries (#4315's WriteEntries), for any choice of links; VectorSearchGraph's edits are `Stored`'s (their CONDITIONAL rows in SearchGraph.lean); tested by an_id_is_what_its_last_write_made_it; its refusal of an id a newer graph decides by an_id_a_newer_graph_decides_is_not_inserted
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

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::rewriting` [CONDITIONAL] Insert.opened: opened_entry, the entries tombstones one at a time give; the tombstones go in at once as `Stored.insertTombstones` (VectorSearchGraph::insert_tombstones, its row in SearchGraph.lean), then GraphWriter::with's edits of lists and the entry point, which change no entry (apply_entry); the linkers it counts, and lists for the ids given, are not modelled; tested by a_writer_opened_with_tombstones_gives_their_entries and the_same_writes_give_the_same_lists
/-- `GraphWriter::rewriting`'s open: the tombstones `ids` at once, then edits of lists and the
    entry point, any at all. -/
def opened (edits : Stored → List Edit) (g : Stored) (ids : List EntityId) : Stored :=
  applyAll (g.insertTombstones fun x => decide (x ∈ ids))
    (edits (g.insertTombstones fun x => decide (x ∈ ids)))

theorem opened_entry (edits : Stored → List Edit) (g : Stored) (ids : List EntityId)
    (y : EntityId) :
    (opened edits g ids).toGraph.entry y
      = if y ∈ ids then some .tombstone else g.toGraph.entry y := by
  rw [opened, applyAll_entry, insertTombstones_entry]
  simp

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::insert_as_is` [CONDITIONAL] Insert.insertAsIs: insertAsIs_entry, insertAsIs_links; VectorSearchGraph::insert_record is `Stored.insertRecord` (its CONDITIONAL row in SearchGraph.lean); that a newer graph must decide the id is tested by an_id_no_newer_graph_decides_is_not_written_as_it_is; the links kept by ids_a_newer_graph_decides_are_passed_and_never_read
/-- An id a newer graph decides, written as it is: a record with the links given. -/
def insertAsIs (g : Stored) (x : EntityId) (links : List EntityId) : Stored := g.insertRecord x links

theorem insertAsIs_entry (g : Stored) (x y : EntityId) (links : List EntityId) :
    (insertAsIs g x links).toGraph.entry y = if y = x then some .record else g.toGraph.entry y :=
  insertRecord_entry g x y links

theorem insertAsIs_links (g : Stored) (x y : EntityId) (links : List EntityId) :
    (insertAsIs g x links).toGraph.links y = if y = x then links else g.toGraph.links y :=
  insertRecord_links g x y links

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

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::new` [NOT COVERED] as GraphWriter::with, keeping the linkers; tested by the_same_writes_give_the_same_lists
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::count` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it and the_same_writes_give_the_same_lists, whose rewriting writer lists half the ids
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::add` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it and the_same_writes_give_the_same_lists, whose rewriting writer lists half the ids
-- RUST graph/src/index/falkordb/vector/insert.rs `InLinks::remove` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it and the_same_writes_give_the_same_lists, whose rewriting writer lists half the ids
-- RUST graph/src/index/falkordb/vector/insert.rs `are_dense` [NOT COVERED] the in-links are not modelled; its bound is tested by link_counts_are_an_array_while_the_ids_are_dense
-- RUST graph/src/index/falkordb/vector/insert.rs `DenseCounts::index` [NOT COVERED] the in-links are not modelled; compared with a plain map by link_counts_are_a_plain_maps
-- RUST graph/src/index/falkordb/vector/insert.rs `DenseCounts::reach` [NOT COVERED] the in-links are not modelled; compared with a plain map by link_counts_are_a_plain_maps, its growth both ways by an_empty_mains_array_grows_down and link_counts_are_an_array_while_the_ids_are_dense
-- RUST graph/src/index/falkordb/vector/insert.rs `LinkCounts::map_for` [NOT COVERED] a map's capacity; bytes are outside the model
-- RUST graph/src/index/falkordb/vector/insert.rs `LinkCounts::get` [NOT COVERED] the in-links are not modelled; compared with a plain map by link_counts_are_a_plain_maps
-- RUST graph/src/index/falkordb/vector/insert.rs `LinkCounts::increment` [NOT COVERED] the in-links are not modelled; compared with a plain map by link_counts_are_a_plain_maps and, the array turned into a map, link_counts_are_an_array_while_the_ids_are_dense and the_lists_are_the_same_in_every_version
-- RUST graph/src/index/falkordb/vector/insert.rs `LinkCounts::get_mut` [NOT COVERED] the in-links are not modelled; compared with a plain map by link_counts_are_a_plain_maps and a_writer_that_cannot_go_on_says_why
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::over_main` [NOT COVERED] as GraphWriter::rewriting, with no id; tested by the_same_writes_give_the_same_lists
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::with` [NOT COVERED] reads the in-links (the_same_writes_give_the_same_lists); an entry point that is not live (a newer graph decides it, or rewriting's tombstones delete it) moves, and the new one links to what the old one led to, through one more dead record (led_to): what no live record links to first, in its room or in place of a spare link, then the rest while it has room (hand_over): entry-point and list edits, which change no entry (apply_entry); tested by an_entry_point_a_newer_graph_decides_hands_over_while_it_can, a_dead_entry_points_hand_over_keeps_a_closed_group_reachable and a_dead_entry_points_hand_over_passes_a_dead_link, with every writer, and ids_a_newer_graph_decides_are_passed_and_never_read
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::hand_over` [NOT COVERED] the end of GraphWriter::with: the new entry point's links to what the old one led to, list edits, which change no entry (apply_entry); tested as GraphWriter::with
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::newer` [NOT COVERED] a field read; tested by ids_a_newer_graph_decides_are_passed_and_never_read
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::newer_has` [NOT COVERED] `VectorSearchGraph::entry` in each newer graph, as the search's `met` reads it; tested by ids_a_newer_graph_decides_are_passed_and_never_read
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::linkers` [NOT COVERED] the in-links are not modelled; compared with a recount by an_id_is_what_its_last_write_made_it and the_same_writes_give_the_same_lists, whose rewriting writer lists half the ids
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::graph` [NOT COVERED] a field read; every test reads through it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::into_graph` [NOT COVERED] a field moved out
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::is_live` [NOT COVERED] `VectorSearchGraph::is_live` over the writer's graph and newer graphs
-- RUST graph/src/index/falkordb/vector/insert.rs `VectorSearchGraph::is_live` [NOT COVERED] `VectorSearchGraph::entry` is a record and no newer graph has an entry; tested by an_id_is_what_its_last_write_made_it and ids_a_newer_graph_decides_are_passed_and_never_read
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::live_ids` [NOT COVERED] `VectorSearchGraph::live_ids` over the writer's graph and newer graphs
-- RUST graph/src/index/falkordb/vector/insert.rs `VectorSearchGraph::live_ids` [NOT COVERED] an iterator over the records `VectorSearchGraph::is_live` keeps, borrowing the graphs alone so the open counts in-links as it reads; tested by the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable and a_counting_writer_opens_without_listing_the_live_ids
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::iter_links` [NOT COVERED] an iterator over the stored list; every test of the walk reads through it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::links` [NOT COVERED] a copy of the stored list; tested by an_id_is_what_its_last_write_made_it
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::list` [NOT COVERED] as GraphWriter::links, on the stack; tested by an_id_is_what_its_last_write_made_it and an_insert_allocates_only_for_what_is_kept
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::led_to` [NOT COVERED] the live ids a dead entry point led to, through one more dead record, in its list's order; tested by a_dead_entry_points_hand_over_passes_a_dead_link and an_entry_point_and_its_link_deleted_together_leave_every_record_findable
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::replace_dead` [NOT COVERED] the live ids a list leads to; tested by a_prune_replaces_a_dead_link_and_the_guard_asks_the_neighbours and a_rewrite_relinks_what_a_dead_link_led_to
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::is_stranded` [NOT COVERED] the linkers are not modelled; tested by the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable

end VectorIndex.Insert
