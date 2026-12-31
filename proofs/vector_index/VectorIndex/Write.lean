import VectorIndex.Build
import VectorIndex.Fold

/-!
# A write query on a vector index: from its Commit ops to the version it publishes (#4324)

#4324's claim, copied unchanged, and a model of the write path that proves it (`writeKeeps`):
`VectorIndexVersion::apply_write` at each Commit op, the freeze of a full W, and the publish
(`graph/src/index/falkordb/vector/version.rs`).

| here | there |
| --- | --- |
| `Data` | what the index reads of a version: the entities of its label or relationship type, and their attribute |
| `wanted` | the vector the index must hold for an entity, if any |
| `CommitOp` | a Commit op: the data it leaves, and `ChangedVectors`, the entities staged for the index |
| `Base` | the graphs under the write's own, and whether the index is being built |
| `Own` | the write's own graphs: its open W, and those it froze |
| `applyWrite` | `VectorIndexVersion::apply_write` |
| `commitOps` | every Commit op of the write, one after another |
| `write` | the commit, or an abandoned write |

`Follows` is what one graph after another keeps true: from data `d` to data `d'`, an entity the graphs
have an entry for is a record exactly if the index must hold it in `d'`, and any other must be held in
`d'` exactly if in `d`. A write's graphs follow it (`commitOps_follows`), and graphs that do may go on
top of any graphs that are right for `d` (`follows_live`). So the same lemma gives the publish and the
rebase onto a version a job published meanwhile (`rebase_live`). `Follows` is also all that a build asks
of the writes committed between its batches (`build_keeps_writes`).

What the model leaves out:
- **What is staged** (#4323). `CommitOp` asks of the staging that it names every entity whose vector the
  Commit op changed, as put in only one with the index's label or type, and as taken out only one the
  index must not hold. Tested by the module `staged_vectors` of falkordb_index_tests.rs, and by
  any_three_changes_leave_the_index_what_it_must_hold.
- **A write that another overtook.** Its commit is refused, and it runs again
  (proofs/versioned_matrix). Tested by a_write_that_another_overtook_runs_again.
- The links, but for the claim holding whatever they are, and that an insert reads the vectors of the
  records it meets, which is why the tombstones go in first.
- Other indexes of the graph, and the threads.
-/

namespace VectorIndex4030

/-- #4324, for L1 and L4: an abandoned write returns `v`; a write keeps the options and
    the building flag, and a write on a built index that holds still holds. -/
def WriteKeeps (M : Model) : Prop :=
  (∀ v w, (M.write v w).2 = false → (M.write v w).1 = v) ∧
  ∀ v w, M.options (M.write v w).1 = M.options v ∧ M.building (M.write v w).1 = M.building v ∧
    ∀ o, M.options v = some o → M.building v = false → Holds M o v → Holds M o (M.write v w).1

end VectorIndex4030

namespace VectorIndex.Write

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Insert VectorIndex.Version VectorIndex.Fold

/-- What a vector index reads of a version of the graph. -/
structure Data where
  /-- The label's entities. -/
  ids : List EntityId
  fits : ∀ x ∈ ids, x < 2 ^ 64
  prop : EntityId → Option Val

/-- The vector the index must hold for `x`. -/
def wanted (o : Options) (d : Data) (x : EntityId) : Option (Array Float) :=
  if x ∈ d.ids then valid o (d.prop x) else none

/-- A Commit op of a write. `added` and `removed` are what it staged. -/
structure CommitOp where
  change : Data → Data
  added : Data → List EntityId
  removed : Data → List EntityId
  /-- An entity whose vector it changes is staged. -/
  stages : ∀ o d x, wanted o (change d) x ≠ wanted o d x → x ∈ added d ∨ x ∈ removed d
  addedHas : ∀ d, ∀ x ∈ added d, x ∈ (change d).ids
  removedOut : ∀ o d, ∀ x ∈ removed d, wanted o (change d) x = none

/-- The write's own graphs, each with an entry at least. -/
structure Own where
  openWrite : Option Listed
  /-- Newest first. -/
  frozen : List Listed

def Own.none : Own := ⟨.none, []⟩

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::own_graphs` [MODELLED] Own.graphs, reversed: the frozen graphs, then the open W; tested by a_write_freezes_its_graph_at_50_000_entries
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::frozen_graphs` [MODELLED] Own.frozen, reversed: the last `own_frozen` of `unfolded`; tested by a_write_freezes_its_graph_at_50_000_entries and random_writes_and_jobs_leave_exactly_what_the_index_must_hold
/-- Newest first. -/
def Own.graphs (own : Own) : List Listed := own.openWrite.toList ++ own.frozen

def graphsOf (gs : List Listed) : List Graph := gs.map (·.graph.toGraph)

def entryOf (live : Bool) : Entry := if live then .record else .tombstone

/-- `GraphWriter::insert` for an entity the index must hold, `insert_tombstone` for any other. -/
def writeOne (c : Choice) (g : Stored) (x : EntityId) (live : Bool) : Stored :=
  if live then insert c g x else tombstone c g x

theorem writeOne_entry (c : Choice) (g : Stored) (x : EntityId) (live : Bool) (y : EntityId) :
    (writeOne c g x live).toGraph.entry y
      = if y = x then some (entryOf live) else g.toGraph.entry y := by
  cases live
  · exact tombstone_entry c g x y
  · exact insert_entry c g x y

/-- A graph after one write, and its ids: the write's comes to them if it had no entry. -/
def Listed.write (c : Choice) (l : Listed) (x : EntityId) (live : Bool) : Listed where
  graph := writeOne c l.graph x live
  ids := if x ∈ l.ids then l.ids else x :: l.ids
  once := by
    split
    · exact l.once
    · next h => exact List.nodup_cons.2 ⟨h, l.once⟩
  complete := fun y => by
    rw [writeOne_entry]
    by_cases hy : y = x
    · subst hy
      by_cases h : y ∈ l.ids <;> simp [h]
    · by_cases h : x ∈ l.ids <;> simp [h, hy, l.complete y]

/-- `FULL_WRITE`. -/
def full : Nat := 50000

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::write_entry` [CONDITIONAL] Write.writeEntry: writeEntry_newest (x's newest entry is the one written, no other id's changes, whether or not W is frozen), writeEntry_bound (no W has more than 50,000 entries); GraphWriter's insert and insert_tombstone are Insert.lean's (their CONDITIONAL rows); the count it keeps is `ids.length`, tested by a_write_freezes_its_graph_at_50_000_entries
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::freeze_write` [CONDITIONAL] Write.writeEntry's freeze and Write.write: freezing changes no graph and no order (`Own.graphs`), writeEntry_newest; shrink_to_fit's row is in SearchGraph.lean; tested by a_write_freezes_its_graph_at_50_000_entries
/-- An entry for `x` in the open W, or in a new one. A full one is frozen. -/
def writeEntry (c : Choice) (own : Own) (x : EntityId) (live : Bool) : Own :=
  let written := Listed.write c (own.openWrite.getD Listed.empty) x live
  if written.ids.length = full then ⟨none, written :: own.frozen⟩ else ⟨some written, own.frozen⟩

theorem writeEntry_newest (c : Choice) (own : Own) (x : EntityId) (live : Bool) (y : EntityId) :
    newest (graphsOf (writeEntry c own x live).graphs) y
      = if y = x then some (entryOf live) else newest (graphsOf own.graphs) y := by
  have h : graphsOf (writeEntry c own x live).graphs
      = (Listed.write c (own.openWrite.getD Listed.empty) x live).graph.toGraph
        :: graphsOf own.frozen := by
    simp only [writeEntry]
    split <;> simp [Own.graphs, graphsOf]
  rw [h]
  simp only [newest, Listed.write, writeOne_entry]
  by_cases hy : y = x
  · simp [hy]
  · cases ho : own.openWrite <;>
      simp [hy, Own.graphs, graphsOf, newest, ho, Listed.empty, empty_entry]

theorem writeEntry_bound (c : Choice) (own : Own) (x : EntityId) (live : Bool)
    (h : ∀ g ∈ own.openWrite, g.ids.length < full) (hf : ∀ g ∈ own.frozen, g.ids.length = full) :
    (∀ g ∈ (writeEntry c own x live).openWrite, g.ids.length < full) ∧
      ∀ g ∈ (writeEntry c own x live).frozen, g.ids.length = full := by
  have hlen : (Listed.write c (own.openWrite.getD Listed.empty) x live).ids.length ≤ full := by
    have hold : (own.openWrite.getD Listed.empty).ids.length < full := by
      cases ho : own.openWrite with
      | none => simp [Listed.empty, full]
      | some g => exact h g (by simp [ho])
    simp only [Listed.write]
    split
    · exact Nat.le_of_lt hold
    · exact hold
  simp only [writeEntry]
  split
  · next he => exact ⟨by simp, by simpa [he] using hf⟩
  · next he => exact ⟨by simpa using Nat.lt_of_le_of_ne hlen he, hf⟩

/-- Entries one after another: each id written gets its own, and no other changes. -/
theorem writeEntries_newest (c : Choice) (live : EntityId → Bool) (ids : List EntityId) (own : Own)
    (y : EntityId) :
    newest (graphsOf (ids.foldl (fun own x => writeEntry c own x (live x)) own).graphs) y
      = if y ∈ ids then some (entryOf (live y)) else newest (graphsOf own.graphs) y := by
  induction ids generalizing own with
  | nil => simp
  | cons x rest ih =>
    rw [List.foldl_cons, ih, writeEntry_newest]
    by_cases hr : y ∈ rest <;> by_cases hx : y = x <;> simp [hr, hx]

/-- The graphs a write goes on top of, newest first, and whether the index is being built. -/
structure Base where
  building : Bool
  graphs : Stack

/-- Unless the index is being built, it holds what it must for the data `d`. -/
def Base.Right (o : Options) (d : Data) (b : Base) : Prop :=
  b.building = false → ∀ x, Live b.graphs x ↔ (wanted o d x).isSome = true

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::holds` [CONDITIONAL] Write.holds: applyWrite_follows; the newest entry over all the graphs, the write's own first; tested by a_write_adds_an_entry_only_for_a_vector_it_changes
/-- Whether the index holds `x`. -/
def holds (own : Own) (b : Base) (x : EntityId) : Bool :=
  decide (newest (graphsOf own.graphs ++ b.graphs) x = some .record)

/-- Whether the write gives `x` a record, of the staged entities: one put in, with a valid vector. -/
def recorded (o : Options) (d : Data) (added : List EntityId) (x : EntityId) : Bool :=
  decide (x ∈ added) && (valid o (d.prop x)).isSome

/-- The staged entities that get an entry: each that gets a record, and of the others those the index
    holds. While it is being built, all of them. -/
def toWrite (o : Options) (b : Base) (d : Data) (own : Own) (added removed : List EntityId) :
    List EntityId :=
  (added ++ removed).filter fun x => recorded o d added x || b.building || holds own b x

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::apply_write` [CONDITIONAL] Write.applyWrite: applyWrite_follows, writeKeeps, for any links; which vectors are valid is `WriteOptions::retain_valid_vectors` (Rounds.lean); that an insert reads the vectors of W's records, so the tombstones go first, is not modelled: tested by a_write_and_a_build_batch_keep_each_others_work; what it skips by a_write_adds_an_entry_only_for_a_vector_it_changes, and that it skips nothing while the index builds by a_write_and_a_build_batch_keep_each_others_work
/-- The tombstones, then the records. -/
def applyWrite (c : Choice) (o : Options) (b : Base) (d : Data) (own : Own)
    (added removed : List EntityId) : Own :=
  let live := recorded o d added
  let ids := toWrite o b d own added removed
  (ids.filter (fun x => !live x) ++ ids.filter live).foldl
    (fun own x => writeEntry c own x (live x)) own

theorem applyWrite_newest (c : Choice) (o : Options) (b : Base) (d : Data) (own : Own)
    (added removed : List EntityId) (y : EntityId) :
    newest (graphsOf (applyWrite c o b d own added removed).graphs) y
      = if y ∈ toWrite o b d own added removed then some (entryOf (recorded o d added y))
        else newest (graphsOf own.graphs) y := by
  simp only [applyWrite, writeEntries_newest]
  have : (y ∈ (toWrite o b d own added removed).filter (fun x => !recorded o d added x) ++
      (toWrite o b d own added removed).filter (recorded o d added))
      ↔ y ∈ toWrite o b d own added removed := by
    simp only [List.mem_append, List.mem_filter]
    cases recorded o d added y <;> simp
  simp only [this]

/-- A staged entity gets a record exactly if the index must hold it. -/
theorem recorded_wanted (o : Options) (d : Data) (op : CommitOp) (x : EntityId)
    (h : x ∈ op.added d ++ op.removed d) :
    recorded o (op.change d) (op.added d) x = (wanted o (op.change d) x).isSome := by
  by_cases ha : x ∈ op.added d
  · simp [recorded, ha, wanted, op.addedHas d x ha]
  · have hr : x ∈ op.removed d := (List.mem_append.1 h).resolve_left ha
    simp [recorded, ha, op.removedOut o d x hr]

/-- The graphs `gs` take an index that is right for the data `d` to one that is right for `d'`. -/
def Follows (o : Options) (d d' : Data) (gs : List Graph) : Prop :=
  ∀ x, (∀ e, newest gs x = some e → e = entryOf (wanted o d' x).isSome) ∧
    (newest gs x = none → (wanted o d' x).isSome = (wanted o d x).isSome)

theorem follows_none (o : Options) (d : Data) : Follows o d d (graphsOf Own.none.graphs) :=
  fun x => by simp [Own.none, Own.graphs, graphsOf, newest]

/-- Graphs that follow go on top of any that are right. -/
theorem follows_live (o : Options) (d d' : Data) (gs : List Graph) (below : Stack)
    (h : Follows o d d' gs) (hb : ∀ x, Live below x ↔ (wanted o d x).isSome = true) (x : EntityId) :
    Live (gs ++ below) x ↔ (wanted o d' x).isSome = true := by
  rw [Live, Fold.newest_append]
  cases hn : newest gs x with
  | none =>
    rw [(h x).2 hn]
    exact hb x
  | some e =>
    rw [(h x).1 e hn]
    cases (wanted o d' x).isSome <;> simp [entryOf]

/-- One Commit op of a write that began at `d0`. -/
theorem applyWrite_follows (c : Choice) (o : Options) (b : Base) (d0 d : Data) (op : CommitOp)
    (hb : b.Right o d0) (own : Own) (h : Follows o d0 d (graphsOf own.graphs)) :
    Follows o d0 (op.change d)
      (graphsOf (applyWrite c o b (op.change d) own (op.added d) (op.removed d)).graphs) := by
  intro x
  rw [applyWrite_newest]
  by_cases hstaged : x ∈ op.added d ++ op.removed d
  · have hrecorded := recorded_wanted o d op x hstaged
    by_cases hw : x ∈ toWrite o b (op.change d) own (op.added d) (op.removed d)
    · simp only [hw, ite_true, hrecorded]
      exact ⟨fun e he => (Option.some.inj he).symm, fun he => by simp at he⟩
    · -- Skipped: the index must not hold it, and does not.
      simp only [hw, ite_false]
      simp only [toWrite, List.mem_filter, hstaged, true_and, hrecorded, Bool.or_eq_true, not_or, holds,
        decide_eq_true_eq, Bool.not_eq_true] at hw
      obtain ⟨⟨hout, hbuilt⟩, hnot⟩ := hw
      rw [Fold.newest_append] at hnot
      rw [hout]
      refine ⟨fun e he => ?_, fun he => ?_⟩
      · cases e <;> simp_all [entryOf]
      · have hlive : ¬ Live b.graphs x := by simpa [Live, he] using hnot
        rw [hb hbuilt x] at hlive
        simpa using hlive
  · -- Not staged: its vector did not change.
    have hw : x ∉ toWrite o b (op.change d) own (op.added d) (op.removed d) :=
      fun hw => hstaged (List.mem_filter.1 hw).1
    have hkeep : wanted o (op.change d) x = wanted o d x :=
      Classical.byContradiction fun hne => hstaged (List.mem_append.2 (op.stages o d x hne))
    simp only [hw, ite_false, hkeep]
    exact h x

/-- A write query: its Commit ops, and whether it commits. -/
structure Write where
  ops : List CommitOp
  commits : Bool

/-- The data and the write's graphs after each Commit op, each with the graphs it finds under the
    write's own: a write that takes the lock moves onto what jobs published, and goes on. -/
def commitOps (c : Choice) (o : Options) : List (CommitOp × Base) → Data × Own → Data × Own
  | [], now => now
  | (op, b) :: rest, (d, own) =>
    commitOps c o rest (op.change d, applyWrite c o b (op.change d) own (op.added d) (op.removed d))

theorem commitOps_follows (c : Choice) (o : Options) (d0 : Data) (ops : List (CommitOp × Base))
    (hb : ∀ op ∈ ops, op.2.Right o d0) (now : Data × Own)
    (h : Follows o d0 now.1 (graphsOf now.2.graphs)) :
    Follows o d0 (commitOps c o ops now).1 (graphsOf (commitOps c o ops now).2.graphs) := by
  induction ops generalizing now with
  | nil => exact h
  | cons op rest ih =>
    exact ih (fun op' h' => hb op' (List.mem_cons_of_mem _ h')) _
      (applyWrite_follows c o op.2 d0 now.1 op.1 (hb op (List.mem_cons_self ..)) now.2 h)

def dataOf (v : Version) : Data := ⟨v.ids, v.fits, v.prop⟩

def Version.with (v : Version) (d : Data) : Version :=
  { v with ids := d.ids, fits := d.fits, prop := d.prop }

/-- With no index, a Commit op only changes the data. -/
def dataAfter (ops : List CommitOp) (d : Data) : Data :=
  ops.foldl (fun d op => op.change d) d

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::publish` [CONDITIONAL] Write.write's `unfolded`: writeKeeps; the write's graphs, the open W frozen, become the version's, newest first here; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::apply_vector_writes` [CONDITIONAL] Write.commitOps: writeKeeps, for each index alone, whatever order the map gives them in, with its entity kind's attributes; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold and a_write_adds_an_entry_only_for_a_vector_it_changes
/-- The index a write began from, as its Commit ops find it. -/
def baseOf (i : Index) : Base := ⟨i.building, graphsOf i.newer ++ [i.main.graph.toGraph]⟩

/-- A write query on `v`: the version it publishes, or `v` if it is abandoned. -/
def write (c : Choice) (v : Version) (w : Write) : Version × Bool :=
  if w.commits then
    match v.index with
    | none => (Version.with v (dataAfter w.ops (dataOf v)), true)
    | some i =>
      let after := commitOps c i.given.resolve (w.ops.map (·, baseOf i)) (dataOf v, Own.none)
      ({ Version.with v after.1 with
          index := some { i with unfolded := after.2.graphs ++ i.unfolded } }, true)
  else (v, false)

/-! ## A write that an AOF replays -/

/-- Whether the ops stage any entity's vector. -/
def staged : List CommitOp → Data → Bool
  | [], _ => false
  | op :: ops, d => !(op.added d).isEmpty || !(op.removed d).isEmpty || staged ops (op.change d)

/-- The data changes, and the index builds if the write staged a vector. Its graphs stay as they are:
    they are empty in the engine, as every index that a replay reaches holds nothing yet. -/
def replay (v : Version) (w : Write) : Version :=
  if w.commits then
    { Version.with v (dataAfter w.ops (dataOf v)) with
      index := v.index.map fun i => { i with building := i.building || staged w.ops (dataOf v) } }
  else v

theorem unstaged_wanted (o : Options) (ops : List CommitOp) (d : Data) (h : staged ops d = false)
    (x : EntityId) : wanted o (dataAfter ops d) x = wanted o d x := by
  induction ops generalizing d with
  | nil => rfl
  | cons op ops ih =>
    simp only [staged, Bool.or_eq_false_iff, Bool.not_eq_false', List.isEmpty_iff] at h
    obtain ⟨⟨hadded, hremoved⟩, hrest⟩ := h
    refine (ih (op.change d) hrest).trans (Classical.byContradiction fun hne => ?_)
    simpa [hadded, hremoved] using op.stages o d x hne

theorem mem_expected (l : Later) (o : Options) (v : Version) (x : EntityId) :
    x ∈ (model l).expected o v ↔ (wanted o (dataOf v) x).isSome = true := by
  simp only [Engine.expected, model, List.mem_filter, wanted, dataOf]
  by_cases h : x ∈ v.ids <;> simp [h]

/-- A query passes over a graph with no entry, which hides nothing. -/
theorem live_stack (v : Version) (i : Index) (h : v.index = some i) (x : EntityId) :
    Live (stack v) x ↔ Live (baseOf i).graphs x := by
  simp only [Live, baseOf, stack, h, Index.searched, List.map_append, newest_filter, graphsOf, List.map_cons,
    List.map_nil]

/-- `Holds`, on the graphs with no entry too. -/
theorem holds_iff (l : Later) (o : Options) (v : Version) (i : Index) (hi : v.index = some i) :
    Holds (model l) o v ↔
      (∀ x, Live (graphsOf i.newer ++ [i.main.graph.toGraph]) x ↔ x ∈ (model l).expected o v) ∧
        ConnectedUnder (graphsOf i.newer) i.main.graph.toGraph := by
  have hstack : stack v = graphsOf (i.newer.filter Listed.hasEntry) ++ [i.main.graph.toGraph] := by
    simp [stack, hi, Index.searched, graphsOf]
  have hlive : ∀ rest x, newest (graphsOf (i.newer.filter Listed.hasEntry) ++ rest) x
      = newest (graphsOf i.newer ++ rest) x := fun rest x => newest_filter i.newer rest x
  have hnone : ∀ x, newest (graphsOf (i.newer.filter Listed.hasEntry)) x = newest (graphsOf i.newer) x :=
    fun x => by simpa using hlive [] x
  show ((∀ x, Live (stack v) x ↔ _) ∧ ∃ g, (stack v).getLast? = some g ∧
    ConnectedUnder (stack v).dropLast g) ↔ _
  rw [hstack]
  simp only [Live, hlive, List.getLast?_append, List.getLast?_singleton, Option.some_or,
    Option.some.injEq, exists_eq_left', List.dropLast_concat]
  refine and_congr_right fun _ => ⟨fun h => ?_, fun h => ?_⟩
  · exact h.mono fun x hx => (hnone x).trans hx
  · exact h.mono fun x hx => (hnone x).symm.trans hx

/-- A write on a built index that holds: `Holds`, in this file's words. -/
theorem write_holds (c : Choice) (v : Version) (i : Index) (ops : List CommitOp)
    (hi : v.index = some i)
    (hlive : ∀ x, Live (stack v) x ↔ (wanted i.given.resolve (dataOf v) x).isSome = true) (x : EntityId) :
    let after := commitOps c i.given.resolve (ops.map (·, baseOf i)) (dataOf v, Own.none)
    Live (graphsOf (after.2.graphs ++ i.newer) ++ [i.main.graph.toGraph]) x
      ↔ (wanted i.given.resolve after.1 x).isSome = true := by
  intro after
  have hbase : ∀ y, Live (baseOf i).graphs y ↔ (wanted i.given.resolve (dataOf v) y).isSome = true :=
    fun y => (live_stack v i hi y).symm.trans (hlive y)
  have h := follows_live _ _ _ _ _ (commitOps_follows c i.given.resolve (dataOf v)
    (ops.map (·, baseOf i)) (fun op hop => by
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hop
      exact fun _ => hbase)
    (dataOf v, Own.none) (follows_none _ _)) hbase x
  have : graphsOf (after.2.graphs ++ i.newer) ++ [i.main.graph.toGraph]
      = graphsOf after.2.graphs ++ (baseOf i).graphs := by simp [baseOf, graphsOf]
  rw [this]
  exact h

/-- #4324's claim, whatever links the inserts pick and whatever the other Tasks' operations are. -/
theorem writeKeeps (l : Later) (c : Choice) :
    WriteKeeps (model { l with W := Write, write := write c, replay := replay }) := by
  refine ⟨fun (v : Version) (w : Write) (h : (write c v w).2 = false) => ?_,
    fun (v : Version) (w : Write) => ?_⟩
  · show (write c v w).1 = v
    unfold write at h ⊢
    split at h
    · split at h <;> simp at h
    · next hw => simp [hw]
  · cases hw : w.commits with
    | false =>
      have h : (write c v w).1 = v := by simp [write, hw]
      refine ⟨congrArg (fun v => v.index.map (·.given.resolve)) h,
        congrArg (fun v => (v.index.map (·.building)).getD false) h, fun o _ _ hv => ?_⟩
      rw [show ((model { l with W := Write, write := write c, replay := replay }).write v w).1 = v from h]
      exact hv
    | true =>
      cases hi : v.index with
      | none =>
        have h : (write c v w).1.index = none := by simp [write, hw, hi, Version.with]
        refine ⟨?_, ?_, fun o ho => ?_⟩
        · simp [model, h, hi]
        · simp [model, h, hi]
        · simp [model, hi] at ho
      | some i =>
        let after := commitOps c i.given.resolve (w.ops.map (·, baseOf i)) (dataOf v, Own.none)
        have h : (write c v w).1 = { Version.with v after.1 with
            index := some { i with unfolded := after.2.graphs ++ i.unfolded } } := by
          simp only [write, hw, hi, ite_true, after]
        refine ⟨by simp [model, h, hi], by simp [model, h, hi], ?_⟩
        intro o ho _ hv
        have hlive := hv.1
        have ho : i.given.resolve = o := by simpa [model, hi] using ho
        subst ho
        have hholds := write_holds c v i w.ops hi
          (fun x => (hlive x).trans (mem_expected _ _ v x))
        refine (holds_iff _ _ (write c v w).1 _ (by rw [h])).2 ⟨fun x => ?_, ?_⟩
        · have hdata : dataOf (write c v w).1 = after.1 := by rw [h]; rfl
          have hexpected := mem_expected { l with W := Write, write := write c, replay := replay }
            i.given.resolve (write c v w).1 x
          rw [hdata] at hexpected
          simpa only [Index.newer, List.append_assoc] using (hholds x).trans hexpected.symm
        · refine ((holds_iff _ _ v i hi).1 hv).2.mono fun x hx => ?_
          simp only [Index.newer, graphsOf, List.map_append, List.append_assoc] at hx ⊢
          rw [Fold.newest_append] at hx
          revert hx
          cases newest (after.2.graphs.map (·.graph.toGraph)) x <;> simp

/-- A replayed write keeps the options, ends no build, and leaves an index that is still built as it must
    be: it staged nothing, so no vector changed. -/
theorem replayKeeps (l : Later) (c : Choice) (v : Version) (w : Write) :
    let M := model { l with W := Write, write := write c, replay := replay }
    M.options (replay v w) = M.options v ∧
      (M.building v = true → M.building (replay v w) = true) ∧
      ∀ o, M.options v = some o → M.building (replay v w) = false → Holds M o v → Holds M o (replay v w) := by
  intro M
  cases hw : w.commits with
  | false =>
    have h : replay v w = v := by simp [replay, hw]
    rw [h]
    exact ⟨rfl, id, fun _ _ _ => id⟩
  | true =>
    have hindex : (replay v w).index
        = v.index.map fun i => { i with building := i.building || staged w.ops (dataOf v) } := by
      simp [replay, hw]
    have hdata : dataOf (replay v w) = dataAfter w.ops (dataOf v) := by simp [replay, hw, Version.with, dataOf]
    have hstack : stack (replay v w) = stack v := by
      cases hi : v.index <;> simp [stack, hindex, hi, Index.searched, Index.newer]
    refine ⟨?_, ?_, fun o ho hb hv => ?_⟩
    · cases hi : v.index <;> simp [M, model, hindex, hi]
    · cases hi : v.index <;> simp +contextual [M, model, hindex, hi]
    · have hv' : (∀ x, Live (stack v) x ↔ x ∈ M.expected o v) ∧ _ := hv
      refine ⟨fun x => ?_, ?_⟩
      · show Live (stack (replay v w)) x ↔ _
        rw [hstack]
        refine (hv'.1 x).trans ?_
        cases hi : v.index with
        | none => simp [M, model, hi] at ho
        | some i =>
          have hs : staged w.ops (dataOf v) = false := by
            have : (i.building || staged w.ops (dataOf v)) = false := by simpa [M, model, hindex, hi] using hb
            exact (Bool.or_eq_false_iff.1 this).2
          refine (mem_expected _ o v x).trans (Iff.trans ?_ (mem_expected _ o (replay v w) x).symm)
          rw [hdata, unstaged_wanted o w.ops _ hs x]
      · show ∃ g, (stack (replay v w)).getLast? = some g ∧ ConnectedUnder (stack (replay v w)).dropLast g
        rw [hstack]
        exact hv'.2

-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::writer_rebase` [CONDITIONAL] `VectorIndexVersion::rebase_onto`, the row below, with the published copy as `head`; tested by a_write_and_a_build_batch_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::rebase_onto` [CONDITIONAL] Write.rebase_live: a job changes no data, so the version it published is right for the data the write began from, and the write's graphs may go on top of it; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
/-- The write's graphs moved onto `head`, a version that is right for the data the write began from,
    whichever such versions its Commit ops found. -/
theorem rebase_live (c : Choice) (o : Options) (d0 : Data) (ops : List (CommitOp × Base))
    (hb : ∀ op ∈ ops, op.2.Right o d0) (head : Stack)
    (hhead : ∀ x, Live head x ↔ (wanted o d0 x).isSome = true) (x : EntityId) :
    let after := commitOps c o ops (d0, Own.none)
    Live (graphsOf after.2.graphs ++ head) x ↔ (wanted o after.1 x).isSome = true :=
  follows_live _ _ _ _ _ (commitOps_follows c o d0 ops hb (d0, Own.none) (follows_none _ _)) hhead x

/-- Writes one after another: the graphs of both. -/
theorem follows_append (o : Options) (d d' d'' : Data) (newer older : List Graph)
    (h : Follows o d d' older) (h' : Follows o d' d'' newer) : Follows o d d'' (newer ++ older) := by
  intro x
  rw [Fold.newest_append]
  cases hn : newest newer x with
  | some e => exact ⟨fun e' he => (h' x).1 e' (by simpa [hn] using he), fun he => by simp at he⟩
  | none =>
    have hsame := (h' x).2 hn
    simp only [Option.orElse_none]
    exact ⟨fun e he => hsame ▸ (h x).1 e he, fun he => hsame.trans ((h x).2 he)⟩

/-! ## A build with writes and folds beside it

The build's batches, the writes and the folds take turns. A batch stands at the version it read. The writes that
commit before it publishes come after it here: they change nothing of main, and the batch changes nothing
of the graphs above main. A write that a batch overtook also comes after it: it moves onto what the batch
published, and a batch changes no data.
-/

/-- A vector index while it builds. -/
structure Building where
  data : Data
  /-- The graphs of the writes committed since CREATE, newest first. -/
  newer : List Graph
  main : Graph
  /-- The entities whose place the build's cursor has passed, of the label or not. -/
  passed : EntityId → Bool

/-- As CREATE makes it, on the data `d`. -/
def Building.new (d : Data) : Building := ⟨d, [], Stored.empty.toGraph, fun _ => false⟩

inductive Step (o : Options) : Building → Building → Prop
  | write (b : Building) (d : Data) (gs : List Graph) (h : Follows o b.data d gs) :
      Step o b { b with data := d, newer := gs ++ b.newer }
  /-- A batch moves the cursor past the places `range`: of the entities there, those that main has no
      entry for, that no newer graph decides and that have a valid vector become main's. -/
  | batch (b : Building) (range : EntityId → Bool) (main : Graph)
      (h : ∀ x, main.entry x = if range x = true ∧ b.main.entry x = none ∧ newest b.newer x = none ∧
        (wanted o b.data x).isSome = true then some .record else b.main.entry x) :
      Step o b { b with main := main, passed := fun x => b.passed x || range x }
  /-- A fold: other graphs, with each id's newest entry as it was (Jobs.lean's `takeFold_newest`). -/
  | fold (b : Building) (gs : List Graph) (h : ∀ x, newest gs x = newest b.newer x) :
      Step o b { b with newer := gs }

inductive Steps (o : Options) : Building → Building → Prop
  | refl (b : Building) : Steps o b b
  | step (a b c : Building) : Steps o a b → Step o b c → Steps o a c

/-- `VectorIndexVersion::insert_batch` is such a step, whatever links the rounds and the walk choose.
    `ids` are what the batch read, `order` those of them the rounds put in. -/
theorem insertBatch_step (o : Options) (b : Building) (main : Stored) (hmain : main.toGraph = b.main)
    (choose : Stored → EntityId → List EntityId) (edits : Stored → List Edit) (largest count : Nat)
    (walk : Reachability.Choice) (range : EntityId → Bool) (ids order : List EntityId)
    (hids : ∀ x, x ∈ ids ↔ x ∈ b.data.ids ∧ range x = true)
    (horder : ∀ x, x ∈ order ↔ x ∈ ids ∧ main.toGraph.entry x = none ∧
      (newest b.newer x).isSome = false ∧ (valid o (b.data.prop x)).isSome = true) :
    Step o b { b with
      main := Reachability.walk [] (List.range (2 ^ 64)) walk
        (Rounds.rounds choose edits main
          ((Rounds.schedule largest count order).map Prod.snd)).toGraph
      passed := fun x => b.passed x || range x } := by
  refine .batch b range _ fun x => ?_
  rw [(Reachability.walk_found [] (List.range (2 ^ 64)) walk _).1,
    Rounds.batch_entry choose edits (fun x => (valid o (b.data.prop x)).isSome)
      (fun x => (newest b.newer x).isSome) largest count main ids order horder x, hmain]
  have : (x ∈ ids ∧ b.main.entry x = none ∧ (newest b.newer x).isSome = false ∧
        (valid o (b.data.prop x)).isSome = true) ↔
      (range x = true ∧ b.main.entry x = none ∧ newest b.newer x = none ∧
        (wanted o b.data x).isSome = true) := by
    rw [hids, wanted]
    by_cases hx : x ∈ b.data.ids <;> simp [hx]
  simp only [this]

/-- What the steps keep true: a newer graph's entry for an entity is right, and main is right about each
    entity that no newer graph decides and that the cursor has passed. -/
structure Right (o : Options) (b : Building) : Prop where
  newer : ∀ x e, newest b.newer x = some e → e = entryOf (wanted o b.data x).isSome
  main : ∀ x, newest b.newer x = none →
    (b.main.entry x = some .record ↔ b.passed x = true ∧ (wanted o b.data x).isSome = true)
  noTombstone : ∀ x, b.main.entry x ≠ some .tombstone

theorem right_new (o : Options) (d : Data) : Right o (.new d) :=
  ⟨fun x e h => by simp [Building.new, newest] at h, fun x _ => by simp [Building.new, empty_entry],
    fun x => by simp [Building.new, empty_entry]⟩

theorem step_right (o : Options) (b b' : Building) (h : Step o b b') (hb : Right o b) : Right o b' := by
  cases h with
  | write d gs h =>
    refine ⟨fun x e he => ?_, fun x hx => ?_, hb.noTombstone⟩
    · simp only [Fold.newest_append] at he ⊢
      cases hn : newest gs x with
      | some e' => exact (h x).1 e (by simpa [hn] using he)
      | none => rw [(h x).2 hn]; exact hb.newer x e (by simpa [hn] using he)
    · simp only [Fold.newest_append] at hx ⊢
      cases hn : newest gs x with
      | some e' => simp [hn] at hx
      | none => rw [(h x).2 hn]; exact hb.main x (by simpa [hn] using hx)
  | batch range main h =>
    refine ⟨hb.newer, fun x hx => ?_, fun x => ?_⟩
    · have hold := hb.main x hx
      have hno := hb.noTombstone x
      simp only [h x]
      cases he : b.main.entry x with
      | none => cases hr : range x <;> cases hw : (wanted o b.data x).isSome <;> simp_all
      | some e => cases e <;> cases hr : range x <;> simp_all
    · simp only [h x]
      split
      · simp
      · exact hb.noTombstone x
  | fold gs h =>
    exact ⟨fun x e he => hb.newer x e ((h x).symm.trans he),
      fun x hx => hb.main x ((h x).symm.trans hx), hb.noTombstone⟩

theorem steps_right (o : Options) (b b' : Building) (h : Steps o b b') (hb : Right o b) : Right o b' := by
  induction h with
  | refl => exact hb
  | step _ _ _ hstep ih => exact step_right o _ _ hstep ih

/-- Once the cursor has passed every place, the index holds what it must for the data the writes left,
    however the writes, the folds and the batches took turns. -/
theorem build_keeps_writes (o : Options) (d : Data) (b : Building) (h : Steps o (.new d) b)
    (hall : ∀ x, b.passed x = true) (x : EntityId) :
    Live (b.newer ++ [b.main]) x ↔ (wanted o b.data x).isSome = true := by
  have hb := steps_right o _ b h (right_new o d)
  rw [Live, Fold.newest_append]
  cases hn : newest b.newer x with
  | some e =>
    rw [hb.newer x e hn]
    cases (wanted o b.data x).isSome <;> simp [entryOf]
  | none =>
    have := hb.main x hn
    simp only [hall x, true_and] at this
    rw [← this]
    cases he : b.main.entry x <;> simp [newest, he]

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::leave_to_builds` [CONDITIONAL] Write.replay: replayKeeps (it may start a build, ends none, and leaves an index that is still built right); then a build from `Building.new d`, with `d` what the replayed writes left: build_keeps_writes; on no build starting before the replay is over (`Builder::set_replaying`, below), tested by a_build_starts_once_the_replay_is_over; the new generation tested by a_replayed_vector_starts_the_build_of_an_empty_index

/-! ## Not covered -/

-- RUST graph/src/index/falkordb/online_build.rs `Builder::set_replaying` [NOT COVERED] when builds start, outside this model: those of a replay wait in `waiting` and are queued when it ends; tested by a_build_starts_once_the_replay_is_over
-- RUST graph/src/index/falkordb/online_build.rs `set_replaying` [NOT COVERED] `Builder::set_replaying`, if the module started its builder; Redis's loading events call it; tested by tests/flow/test_rdb_load.py's test_an_aof_is_one_load_and_its_writes_wait_for_the_build
-- RUST graph/src/index/falkordb/online_build.rs `is_replaying` [NOT COVERED] whether the server loads an AOF, outside the models; tested by tests/flow/test_rdb_load.py's test_an_aof_is_one_load_and_its_writes_wait_for_the_build
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::write_options` [NOT COVERED] a W's links are any at all in the model; its search width is what an insert into W keeps (#4030's L_build)
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::graphs_but_main` [NOT COVERED] the order of the graphs, `Index.searched` in the model; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::own_entries` [NOT COVERED] a sum of entry counts, which no claim reads; tested by a_write_freezes_its_graph_at_50_000_entries

end VectorIndex.Write
