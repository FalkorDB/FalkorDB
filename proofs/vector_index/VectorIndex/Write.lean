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
| `wanted` | `Covered::vectors`: the vector the index must hold for an entity, if any |
| `CommitOp` | a Commit op: the data it leaves, and the entities staged for the index |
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
- **Which entities are staged.** `CommitOp.stages` asks of the staging (#4323) that it names every
  entity whose vector the Commit op changed. Tested by the module `staged_vectors` of
  falkordb_index_tests.rs.
- **A write that another overtook.** Its commit is refused, and it runs again
  (proofs/versioned_matrix). Tested by a_write_that_another_overtook_runs_again.
- **An index dropped and created again in the write.** The published version's index of that name is
  another one (another generation), so nothing is compared with it. Tested by
  a_write_adds_an_entry_only_for_a_vector_it_changes.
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

-- RUST graph/src/index/falkordb/vector/version.rs `Covered::vectors` [CONDITIONAL] Write.wanted: writeKeeps (what it gives is what `expected` asks); the vector is the attribute store's (AttributeBatchRead.lean's row), and whether an entity has the label or the type is what the staging says (Staging.lean) or what the graph's own lookup does; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold and a_value_the_index_cannot_hold_only_takes_the_entity_out
-- RUST graph/src/index/falkordb/vector/rounds.rs `is_valid` [CONDITIONAL] Write.wanted (#4030's `valid`), for a vector as long as the dimension: writeKeeps; tested by a_value_the_index_cannot_hold_only_takes_the_entity_out and an_id_with_no_valid_vector_is_left_out
/-- The vector the index must hold for `x`. -/
def wanted (o : Options) (d : Data) (x : EntityId) : Option (Array Float) :=
  if x ∈ d.ids then valid o (d.prop x) else none

/-- A Commit op of a write. -/
structure CommitOp where
  change : Data → Data
  staged : Data → List EntityId
  /-- An entity whose vector it changes is staged (#4323). -/
  stages : ∀ o d x, wanted o (change d) x ≠ wanted o d x → x ∈ staged d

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

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::wrote` [CONDITIONAL] Write.wrote: applyWrite_follows
/-- Whether the write has an entry for `x`. -/
def wrote (own : Own) (x : EntityId) : Bool := (newest (graphsOf own.graphs) x).isSome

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

-- RUST graph/src/graph/shared_vector.rs `SharedVector::same_bits` [CONDITIONAL] Write.Same: applyWrite_follows; a comparison of f32 bits, which the model leaves out: a vector for a vector is enough here; tested by a_write_adds_an_entry_only_for_a_vector_it_changes and set_unchanged_vector
/-- Whether two vectors have the same bits. Only that it tells a vector from none matters here. -/
structure Same where
  same : Option (Array Float) → Option (Array Float) → Bool
  sound : ∀ a b, same a b = true → a.isSome = b.isSome

/-- The staged entities that get an entry: not one that is as it was before the write, if the write has
    none for it. `before` is `none` where the published version is not known to be the one the write
    began from. -/
def toWrite (s : Same) (o : Options) (before : Option Data) (d : Data) (own : Own)
    (staged : List EntityId) : List EntityId :=
  staged.filter fun x =>
    wrote own x || !(before.elim false fun before => s.same (wanted o before x) (wanted o d x))

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::apply_write` [CONDITIONAL] Write.applyWrite: applyWrite_follows, writeKeeps, for any links; that a vector with the same bits needs no new entry is `Same.sound` here, SharedVector::same_bits there; the batches it reads the vectors in are not modelled, nor is that an insert reads the vectors of W's records, so the tombstones go first: tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold; what it skips by a_write_adds_an_entry_only_for_a_vector_it_changes
/-- The tombstones, then the records. -/
def applyWrite (c : Choice) (s : Same) (o : Options) (before : Option Data) (d : Data) (own : Own)
    (staged : List EntityId) : Own :=
  let live := fun x => (wanted o d x).isSome
  let ids := toWrite s o before d own staged
  (ids.filter (fun x => !live x) ++ ids.filter live).foldl
    (fun own x => writeEntry c own x (live x)) own

theorem applyWrite_newest (c : Choice) (s : Same) (o : Options) (before : Option Data) (d : Data)
    (own : Own) (staged : List EntityId) (y : EntityId) :
    newest (graphsOf (applyWrite c s o before d own staged).graphs) y
      = if y ∈ toWrite s o before d own staged then some (entryOf (wanted o d y).isSome)
        else newest (graphsOf own.graphs) y := by
  simp only [applyWrite, writeEntries_newest]
  have : (y ∈ (toWrite s o before d own staged).filter (fun x => !(wanted o d x).isSome) ++
      (toWrite s o before d own staged).filter (fun x => (wanted o d x).isSome))
      ↔ y ∈ toWrite s o before d own staged := by
    simp only [List.mem_append, List.mem_filter]
    cases (wanted o d y).isSome <;> simp
  simp only [this]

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
theorem applyWrite_follows (c : Choice) (s : Same) (o : Options) (d0 d : Data) (op : CommitOp)
    (before : Option Data) (hb : ∀ b ∈ before, b = d0) (own : Own)
    (h : Follows o d0 d (graphsOf own.graphs)) :
    Follows o d0 (op.change d)
      (graphsOf (applyWrite c s o before (op.change d) own (op.staged d)).graphs) := by
  intro x
  rw [applyWrite_newest]
  by_cases hw : x ∈ toWrite s o before (op.change d) own (op.staged d)
  · simp only [hw, ite_true]
    exact ⟨fun e he => (Option.some.inj he).symm, fun he => by simp at he⟩
  · simp only [hw, ite_false]
    by_cases hstaged : x ∈ op.staged d
    · -- Skipped: the write has no entry for it, and it is as it was before the write.
      have hskip : wrote own x = false ∧ ∃ b, before = some b ∧
          s.same (wanted o b x) (wanted o (op.change d) x) = true := by
        simp only [toWrite, List.mem_filter, hstaged, true_and, Bool.or_eq_true, not_or] at hw
        obtain ⟨h1, h2⟩ := hw
        refine ⟨by simpa using h1, ?_⟩
        cases before with
        | none => simp at h2
        | some b => exact ⟨b, rfl, by simpa using h2⟩
      obtain ⟨hnone, b, hbefore, hsame⟩ := hskip
      have hb0 : b = d0 := hb b (by simp [hbefore])
      subst hb0
      have hn : newest (graphsOf own.graphs) x = none := by simpa [wrote] using hnone
      exact ⟨fun e he => by simp [hn] at he, fun _ => (s.sound _ _ hsame).symm⟩
    · -- Not staged: its vector did not change.
      have hkeep : wanted o (op.change d) x = wanted o d x :=
        Classical.byContradiction fun hne => hstaged (op.stages o d x hne)
      rw [hkeep]
      exact h x

/-- A write query: its Commit ops, whether each finds the published version it began from, and whether
    it commits. -/
structure Write where
  ops : List (CommitOp × Bool)
  commits : Bool

/-- The data and the write's graphs after each Commit op. -/
def commitOps (c : Choice) (s : Same) (o : Options) (d0 : Data) :
    List (CommitOp × Bool) → Data × Own → Data × Own
  | [], now => now
  | (op, known) :: rest, (d, own) =>
    let before := if known then some d0 else none
    commitOps c s o d0 rest
      (op.change d, applyWrite c s o before (op.change d) own (op.staged d))

theorem commitOps_follows (c : Choice) (s : Same) (o : Options) (d0 : Data)
    (ops : List (CommitOp × Bool)) (now : Data × Own)
    (h : Follows o d0 now.1 (graphsOf now.2.graphs)) :
    Follows o d0 (commitOps c s o d0 ops now).1 (graphsOf (commitOps c s o d0 ops now).2.graphs) := by
  induction ops generalizing now with
  | nil => exact h
  | cons op rest ih =>
    refine ih _ (applyWrite_follows c s o d0 now.1 op.1 _ (fun b hb => ?_) now.2 h)
    cases hk : op.2 <;> simp_all

def dataOf (v : Version) : Data := ⟨v.ids, v.fits, v.prop⟩

def Version.with (v : Version) (d : Data) : Version :=
  { v with ids := d.ids, fits := d.fits, prop := d.prop }

/-- With no index, a Commit op only changes the data. -/
def dataAfter (ops : List (CommitOp × Bool)) (d : Data) : Data :=
  ops.foldl (fun d op => op.1.change d) d

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::publish` [CONDITIONAL] Write.write's `newer`: writeKeeps; the write's graphs, the open W frozen, become the version's, newest first here; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::apply_vector_writes` [CONDITIONAL] Write.commitOps: writeKeeps, for each index alone, whatever order the map gives them in; `before` is the published version while its data version is the fork's less one, and no other write is published then (proofs/versioned_matrix), so its data is what the write began from (`applyWrite_follows`'s `hb`); tested by a_write_that_another_overtook_runs_again and a_write_adds_an_entry_only_for_a_vector_it_changes
/-- A write query on `v`: the version it publishes, or `v` if it is abandoned. -/
def write (c : Choice) (s : Same) (v : Version) (w : Write) : Version × Bool :=
  if w.commits then
    match v.index with
    | none => (Version.with v (dataAfter w.ops (dataOf v)), true)
    | some i =>
      let after := commitOps c s i.given.resolve (dataOf v) w.ops (dataOf v, Own.none)
      ({ Version.with v after.1 with
          index := some { i with newer := after.2.graphs ++ i.newer } }, true)
  else (v, false)

theorem mem_expected (l : Later) (o : Options) (v : Version) (x : EntityId) :
    x ∈ (model l).expected o v ↔ (wanted o (dataOf v) x).isSome = true := by
  simp only [Engine.expected, model, List.mem_filter, wanted, dataOf]
  by_cases h : x ∈ v.ids <;> simp [h]

/-- A query passes over a graph with no entry, which hides nothing. -/
theorem live_stack (v : Version) (i : Index) (h : v.index = some i) (x : EntityId) :
    Live (stack v) x ↔ Live (graphsOf i.newer ++ [i.main.graph.toGraph]) x := by
  simp only [Live, stack, h, Index.searched, List.map_append, newest_filter, graphsOf, List.map_cons,
    List.map_nil]

/-- A write on a built index that holds: `Holds`, in this file's words. -/
theorem write_holds (c : Choice) (s : Same) (v : Version) (i : Index) (ops : List (CommitOp × Bool))
    (hi : v.index = some i)
    (hlive : ∀ x, Live (stack v) x ↔ (wanted i.given.resolve (dataOf v) x).isSome = true) (x : EntityId) :
    let after := commitOps c s i.given.resolve (dataOf v) ops (dataOf v, Own.none)
    Live (graphsOf (after.2.graphs ++ i.newer) ++ [i.main.graph.toGraph]) x
      ↔ (wanted i.given.resolve after.1 x).isSome = true := by
  intro after
  have hbelow : ∀ y, Live (graphsOf i.newer ++ [i.main.graph.toGraph]) y
      ↔ (wanted i.given.resolve (dataOf v) y).isSome = true := fun y =>
    (live_stack v i hi y).symm.trans (hlive y)
  have h := follows_live _ _ _ _ _ (commitOps_follows c s i.given.resolve (dataOf v) ops
    (dataOf v, Own.none) (follows_none _ _)) hbelow x
  simpa only [graphsOf, List.map_append, List.append_assoc] using h

/-- #4324's claim, whatever links the inserts pick and whatever the other Tasks' operations are. -/
theorem writeKeeps (l : Later) (c : Choice) (s : Same) :
    WriteKeeps (model { l with W := Write, write := write c s }) := by
  refine ⟨fun (v : Version) (w : Write) (h : (write c s v w).2 = false) => ?_,
    fun (v : Version) (w : Write) => ?_⟩
  · show (write c s v w).1 = v
    unfold write at h ⊢
    split at h
    · split at h <;> simp at h
    · next hw => simp [hw]
  · cases hw : w.commits with
    | false =>
      have h : (write c s v w).1 = v := by simp [write, hw]
      refine ⟨congrArg (fun v => v.index.map (·.given.resolve)) h,
        congrArg (fun v => (v.index.map (·.building)).getD false) h, fun o _ _ hv => ?_⟩
      rw [show ((model { l with W := Write, write := write c s }).write v w).1 = v from h]
      exact hv
    | true =>
      cases hi : v.index with
      | none =>
        have h : (write c s v w).1.index = none := by simp [write, hw, hi, Version.with]
        refine ⟨?_, ?_, fun o ho => ?_⟩
        · simp [model, h, hi]
        · simp [model, h, hi]
        · simp [model, hi] at ho
      | some i =>
        let after := commitOps c s i.given.resolve (dataOf v) w.ops (dataOf v, Own.none)
        have h : (write c s v w).1 = { Version.with v after.1 with
            index := some { i with newer := after.2.graphs ++ i.newer } } := by
          simp only [write, hw, hi, ite_true, after]
        refine ⟨by simp [model, h, hi], by simp [model, h, hi], ?_⟩
        intro o ho _ ⟨hlive, g, hlast, hconnected⟩
        have ho : i.given.resolve = o := by simpa [model, hi] using ho
        subst ho
        have hholds := write_holds c s v i w.ops hi
          (fun x => (hlive x).trans (mem_expected _ _ v x))
        refine ⟨fun x => ?_, i.main.graph.toGraph, ?_, ?_⟩
        · have hstack : Live (stack (write c s v w).1) x
              ↔ Live (graphsOf (after.2.graphs ++ i.newer) ++ [i.main.graph.toGraph]) x := by
            rw [h]
            exact live_stack { Version.with v after.1 with
              index := some { i with newer := after.2.graphs ++ i.newer } } _ rfl x
          have hdata : dataOf (write c s v w).1 = after.1 := by rw [h]; rfl
          have hexpected := mem_expected { l with W := Write, write := write c s }
            i.given.resolve (write c s v w).1 x
          rw [hdata] at hexpected
          exact (hstack.trans (hholds x)).trans hexpected.symm
        · show (stack (write c s v w).1).getLast? = _
          rw [h]
          simp [stack, Index.searched]
        · have hlast : (stack v).getLast? = some g := hlast
          have : i.main.graph.toGraph = g := by simpa [stack, hi, Index.searched] using hlast
          exact this ▸ hconnected

-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::writer_rebase` [CONDITIONAL] `VectorIndexVersion::rebase_onto`, the row below, with the published copy as `head`; tested by a_write_and_a_build_batch_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::rebase_onto` [CONDITIONAL] Write.rebase_live: a job changes no data, so the version it published is right for the data the write began from, and the write's graphs may go on top of it; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
/-- The write's graphs moved onto `head`, a version that is right for the data the write began from:
    they give what they gave on the version it began from. -/
theorem rebase_live (c : Choice) (s : Same) (o : Options) (d0 : Data) (ops : List (CommitOp × Bool))
    (head : Stack) (hhead : ∀ x, Live head x ↔ (wanted o d0 x).isSome = true) (x : EntityId) :
    let after := commitOps c s o d0 ops (d0, Own.none)
    Live (graphsOf after.2.graphs ++ head) x ↔ (wanted o after.1 x).isSome = true :=
  follows_live _ _ _ _ _ (commitOps_follows c s o d0 ops (d0, Own.none) (follows_none _ _)) hhead x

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

/-! ## A build with writes beside it

The build's batches and the writes take turns. A batch stands at the version it read. The writes that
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

theorem steps_right (o : Options) (b b' : Building) (h : Steps o b b') (hb : Right o b) : Right o b' := by
  induction h with
  | refl => exact hb
  | step _ _ _ hstep ih => exact step_right o _ _ hstep ih

/-- Once the cursor has passed every place, the index holds what it must for the data the writes left,
    however the writes and the batches took turns. -/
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

/-! ## Not covered -/

-- RUST graph/src/index/falkordb/vector/version.rs `Covered::new` [NOT COVERED] looks up the label's or the type's id and the entity kind's attribute store: `Data`, given in the model; tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::write_options` [NOT COVERED] a W's links are any at all in the model; its search width is what an insert into W keeps (#4030's L_build)
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::own_entries` [NOT COVERED] a sum of entry counts, which no claim reads; tested by a_write_freezes_its_graph_at_50_000_entries
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::set_forked_from` [NOT COVERED] keeps a weak pointer to the graph a fork was made from, `CommitOp`'s `known` in the model; tested by a_write_adds_an_entry_only_for_a_vector_it_changes

end VectorIndex.Write
