import VectorIndex.Reachability
import VectorIndex.Rounds
import VectorIndex.Version

/-!
# The CREATE build: from a version to its built index (#4321)

#4321's claim, copied unchanged, and a model of the build that proves it (`buildPublishes`): the
batches that the indexer's job (`online_build.rs`) puts into main, one after another, each as
`graph/src/index/falkordb/vector/build.rs` makes it.

| here | there |
| --- | --- |
| `Choices.batches` | the cursor's scan: the batches it cuts the label's entities into |
| `insertBatch` | `VectorIndexVersion::insert_batch`: the rounds over one batch, then the walk |
| `runBatches` | the job's batches, each into the main that the one before it published |
| `build` | what the last batch publishes: main goes in the index, which is no longer `Building` |

The rounds are `Rounds.rounds` and the walk is `Reachability.walk`, so the claim holds whatever links
they choose, and however the scan cuts the entities (`Choices.cover`; proofs/native_index's
`scanNodes_below_cursor` and `scanEdges_below_cursor` say that each batch starts where the one before
it ended).

What it proves beside the claim: a batch adds exactly those of its ids that have a valid vector, and
leaves main connected (`insertBatch_spec`), so main is searchable after every batch, not only the last.

What the model leaves out:
- **Writes during the build.** The batches here read one version, and the build publishes at that
  version, so the index has no graph but main. Batches with writes between them, and the graphs the
  writes put above main, are `Write.build_keeps_writes`.
- **How a batch commits.** That it goes into the published copy of the same generation, or is
  discarded, is proofs/native_index's `Online.lean` and `Batch.lean`, for every kind of index.
- **A batch that cannot be made, or is no longer wanted**: it publishes nothing; tested by
  a_vector_batch_that_cannot_be_made_ends_the_build and a_vector_batch_nobody_wants_publishes_nothing.
- The threads: `Rounds.gather_order`.
-/

namespace VectorIndex4030

/-- #4321, for L5 (and L1 from the build on): the build's last publish ends the build, keeps
    the options and every entity, and holds. -/
def BuildPublishes (M : Model) : Prop :=
  ∀ v, M.building (M.build v) = false ∧ M.options (M.build v) = M.options v ∧
    M.ids (M.build v) = M.ids v ∧ M.prop (M.build v) = M.prop v ∧
    ∀ o, M.options v = some o → Holds M o (M.build v)

end VectorIndex4030

namespace VectorIndex.Build

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Version

/-- How the scan cuts the entities, and what the rounds and the walk pick. The claim holds for any. -/
structure Choices where
  batches : List EntityId → List (List EntityId)
  cover : ∀ ids x, x ∈ (batches ids).flatten ↔ x ∈ ids
  /-- How many records main holds as a batch starts, and the most ids a round of the batch takes. -/
  count : Stored → Nat
  largest : List EntityId → Nat
  links : Stored → EntityId → List EntityId
  edits : Stored → List Insert.Edit
  walk : Stored → Reachability.Choice

/-- A graph with no tombstone, stored: the links of its records. -/
def store (g : Graph) : Stored :=
  { records := fun x => if g.entry x = some .record then some (g.links x) else none
    tombstones := fun _ => false
    entryPoint := g.entryPoint }

theorem store_entry {g : Graph} (ht : ∀ x, g.entry x ≠ some .tombstone) (x : EntityId) :
    (store g).toGraph.entry x = g.entry x := by
  have := ht x
  cases h : g.entry x with
  | none => simp [store, Stored.toGraph, Stored.entry, h]
  | some e => cases e <;> simp_all [store, Stored.toGraph, Stored.entry]

theorem store_reach {g : Graph} (ht : ∀ x, g.entry x ≠ some .tombstone) {x z : EntityId}
    (h : Reach g x z) : g.entry x = some .record → Reach (store g).toGraph x z := by
  induction h with
  | refl x => exact fun _ => .refl x
  | step x y z hy hrecord _ ih =>
    intro hx
    refine .step x y z ?_ (by rw [store_entry ht]; exact hrecord) (ih hrecord)
    simpa [store, Stored.toGraph, hx] using hy

theorem store_connected {g : Graph} (h : Connected g) : Connected (store g).toGraph := by
  refine ⟨fun x => by rw [store_entry h.1]; exact h.1 x, fun x hx => ?_⟩
  rw [store_entry h.1] at hx
  obtain ⟨e, he, hrecord, hreach⟩ := h.2 x hx
  exact ⟨e, he, by rw [store_entry h.1]; exact hrecord, store_reach h.1 hreach hrecord⟩

/-- Whether entity `x` has a vector of the index's dimension: `retain_valid_vectors`. -/
def hasVector (v : Version) (o : Options) (x : EntityId) : Bool := (valid o (v.prop x)).isSome

/-- The ids the rounds of a batch put in, in their order: any that holds the same ids would do. -/
def order (v : Version) (o : Options) (main : Stored) (ids : List EntityId) : List EntityId :=
  ids.filter fun x => (main.toGraph.entry x).isNone && hasVector v o x

def afterRounds (c : Choices) (v : Version) (o : Options) (main : Stored) (ids : List EntityId) :
    Stored :=
  Rounds.rounds c.links c.edits main
    ((Rounds.schedule (c.largest ids) (c.count main) (order v o main ids)).map Prod.snd)

-- RUST graph/src/index/falkordb/vector/build.rs `VectorIndexVersion::insert_batch` [CONDITIONAL] Build.insertBatch: insertBatch_spec (exactly the batch's entities with a valid vector are added to main, which stays connected); the rounds and the walk are Rounds.lean's and Reachability.lean's, for any links they choose; tested by a_vector_index_builds_in_batches_the_same_on_any_number_of_threads
-- RUST graph/src/index/falkordb/vector/build.rs `VectorBatch::read` [CONDITIONAL] Choices.batches: the ids that `scan_entities` (proofs/native_index's row) visits from the cursor on; that the vectors are the read version's is tested by a_vector_index_builds_in_batches_the_same_on_any_number_of_threads
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_read` [CONDITIONAL] `VectorBatch::read`, the row above
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_add` [CONDITIONAL] Build.runBatches: the batch goes into the main that the one before it left: insertBatch_spec
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::indexer_catch_up` [CONDITIONAL] Write.Step.batch: a batch changes main alone, and the graphs of the writes committed while it ran stay above it: build_keeps_writes; tested by a_vector_build_and_the_writers_beside_it_keep_out_of_each_others_way and a_write_and_a_build_batch_keep_each_others_work
def insertBatch (c : Choices) (v : Version) (o : Options) (main : Stored) (ids : List EntityId) :
    Stored :=
  let rounds := afterRounds c v o main ids
  store (Reachability.walk [] (List.range (2 ^ 64)) (c.walk rounds) rounds.toGraph)

/-- What each batch finds in main: no tombstone, and ids that are `u64`s. -/
def Fits (main : Stored) : Prop :=
  (∀ x, main.toGraph.entry x ≠ some .tombstone) ∧ ∀ x, 2 ^ 64 ≤ x → main.toGraph.entry x = none

theorem afterRounds_entry (c : Choices) (v : Version) (o : Options) (main : Stored)
    (ids : List EntityId) (ht : ∀ x, main.toGraph.entry x ≠ some .tombstone) (x : EntityId) :
    (afterRounds c v o main ids).toGraph.entry x
      = if x ∈ ids ∧ hasVector v o x = true then some .record else main.toGraph.entry x := by
  have h := Rounds.batch_entry c.links c.edits (hasVector v o) (fun _ => false) (c.largest ids)
    (c.count main) main ids (order v o main ids) (fun y => by simp [order]) x
  rw [afterRounds, h]
  cases he : main.toGraph.entry x with
  | none => simp
  | some e => cases e with
    | record => simp
    | tombstone => exact absurd he (ht x)

theorem insertBatch_spec (c : Choices) (v : Version) (o : Options) (main : Stored)
    (ids : List EntityId) (hids : ∀ x ∈ ids, x < 2 ^ 64) (hmain : Fits main) :
    (∀ x, (insertBatch c v o main ids).toGraph.entry x
      = if x ∈ ids ∧ hasVector v o x = true then some .record else main.toGraph.entry x) ∧
    Fits (insertBatch c v o main ids) ∧ Connected (insertBatch c v o main ids).toGraph := by
  have hentry := afterRounds_entry c v o main ids hmain.1
  have hwalk := Reachability.walk_connects (c.walk (afterRounds c v o main ids))
    (afterRounds c v o main ids).toGraph
    (fun x hx => by
      rw [hentry, hmain.2 x hx, ite_eq_right fun h => Nat.not_lt.2 hx (hids x h.1)])
    (fun x => by
      rw [hentry]
      split
      · simp
      · exact hmain.1 x)
  have hall : ∀ x, (insertBatch c v o main ids).toGraph.entry x
      = if x ∈ ids ∧ hasVector v o x = true then some .record else main.toGraph.entry x :=
    fun x => by rw [insertBatch, store_entry hwalk.2.1, hwalk.1, hentry]
  refine ⟨hall, ⟨fun x => ?_, fun x hx => ?_⟩, store_connected hwalk.2⟩
  · rw [hall]
    split
    · simp
    · exact hmain.1 x
  · rw [hall, hmain.2 x hx, ite_eq_right fun h => Nat.not_lt.2 hx (hids x h.1)]

/-- The build's batches, one after another. -/
def runBatches (c : Choices) (v : Version) (o : Options) : Stored → List (List EntityId) → Stored
  | main, [] => main
  | main, ids :: rest => runBatches c v o (insertBatch c v o main ids) rest

theorem runBatches_spec (c : Choices) (v : Version) (o : Options) (bs : List (List EntityId))
    (main : Stored) (hids : ∀ x ∈ bs.flatten, x < 2 ^ 64) (hmain : Fits main)
    (hconnected : Connected main.toGraph) :
    (∀ x, (runBatches c v o main bs).toGraph.entry x
      = if x ∈ bs.flatten ∧ hasVector v o x = true then some .record else main.toGraph.entry x) ∧
    Connected (runBatches c v o main bs).toGraph := by
  induction bs generalizing main with
  | nil => exact ⟨fun x => by simp [runBatches], hconnected⟩
  | cons ids rest ih =>
    simp only [List.flatten_cons, List.mem_append] at hids
    obtain ⟨hentry, hfits, hc⟩ := insertBatch_spec c v o main ids (fun x h => hids x (.inl h)) hmain
    obtain ⟨hrest, hdone⟩ := ih (insertBatch c v o main ids) (fun x h => hids x (.inr h)) hfits hc
    refine ⟨fun x => ?_, hdone⟩
    rw [runBatches, hrest, hentry]
    by_cases h1 : x ∈ rest.flatten <;> by_cases h2 : x ∈ ids <;> by_cases h3 : hasVector v o x = true <;>
      simp [h1, h2, h3]

theorem built_spec (c : Choices) (v : Version) (o : Options) :
    (∀ x, (runBatches c v o Stored.empty (c.batches v.ids)).toGraph.entry x
      = if x ∈ v.ids ∧ hasVector v o x = true then some .record else none) ∧
    Connected (runBatches c v o Stored.empty (c.batches v.ids)).toGraph := by
  have h := runBatches_spec c v o (c.batches v.ids) Stored.empty
    (fun x hx => v.fits x ((c.cover v.ids x).1 hx))
    ⟨fun x => by simp [empty_entry], fun x _ => empty_entry x⟩
    ⟨fun x => by simp [empty_entry], fun x hx => by simp [empty_entry] at hx⟩
  exact ⟨fun x => by rw [h.1, empty_entry]; simp only [c.cover], h.2⟩

def built (c : Choices) (v : Version) (o : Options) : Listed :=
  { graph := runBatches c v o Stored.empty (c.batches v.ids)
    ids := (List.range (2 ^ 64)).filter fun x => decide (x ∈ v.ids ∧ hasVector v o x = true)
    once := List.nodup_range.filter _
    complete := fun x => by
      rw [(built_spec c v o).1]
      simp only [List.mem_filter, List.mem_range, decide_eq_true_eq]
      by_cases h : x ∈ v.ids ∧ hasVector v o x = true
      · simp [h, v.fits x h.1]
      · simp [h] }

/-- What the build's last batch publishes: one new version, which changes no data. -/
def build (c : Choices) (v : Version) : Version :=
  { v with index := v.index.map fun i =>
      { i with
        building := false, main := built c v i.given.resolve, unfolded := [], opened := none, sealed := [] } }

/-- #4321's claim, however the scan cuts the entities, and whatever the rounds and the walk pick and
    the later Tasks' operations are. -/
theorem buildPublishes (l : Later) (c : Choices) :
    BuildPublishes (model { l with build := build c }) := by
  intro v
  cases hi : v.index with
  | none => simp [model, build, hi]
  | some i =>
    refine ⟨by simp [model, build, hi], by simp [model, build, hi], rfl, rfl, fun o ho => ?_⟩
    have ho : i.given.resolve = o := by simpa [model, hi] using ho
    subst ho
    refine ⟨fun x => ?_, (built c v i.given.resolve).graph.toGraph, ?_, ?_⟩
    · have hentry := (built_spec c v i.given.resolve).1 x
      simp only [model, build, hi, stack, Index.searched, Index.newer, Option.map_some, List.filter_nil,
        Option.toList_none, List.nil_append, List.map_cons, List.map_nil, Live, newest, built, Engine.expected,
        List.mem_filter, hentry, hasVector]
      by_cases h : x ∈ v.ids ∧ (valid i.given.resolve (v.prop x)).isSome = true <;> simp [h]
    · simp [model, build, hi, stack, Index.searched, Index.newer]
    · exact (built_spec c v i.given.resolve).2.under _

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/online_build.rs `Builder::spawn` [NOT COVERED] runs a task on the pool: threads are outside the model; tested by a_vector_index_builds_in_batches_the_same_on_any_number_of_threads
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::main_write_options` [NOT COVERED] the options as WriteOptions, a 0 being the default; tested by options_are_the_given_ones_or_the_defaults
end VectorIndex.Build
