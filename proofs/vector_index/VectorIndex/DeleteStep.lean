import VectorIndex.Insert

/-!
# The merge's delete step (#4316)

#4316's claim, copied unchanged, and a model of `DeleteStep` in
`graph/src/index/falkordb/vector/delete_step.rs` that proves it: the step drops the deleted ids'
entries, keeps every other id's, and leaves no link to a deleted id (L1's part at the merge).

| here | there |
| --- | --- |
| `scoredLinks` | `DeleteStep::scored_links`: a dead record's links that are kept and that no newer graph decides |
| `sideOne`, `sideTwo` | the rule's two sides, in `DeleteStep::list` and `DeleteStep::joins` |
| `addNew` | `DeleteStep::list`'s `add`: a link goes on the end unless the list holds it |
| `newList` | `DeleteStep::list`: an affected record's new list, from main alone |
| `next` | main' as the step leaves it, id by id |
| `start`, `setLists`, `runChunks` | `DeleteStep::start`, `VectorSearchGraph::set_lists`, `DeleteStep::run` with `Run::chunk`: the edits, in chunks |

`next` is the claim's graph: its entries are the claim's by definition, and `deleteStep` proves
that its lists link to no deleted id. `runChunks_toGraph` shows that the edits, in any chunks, make
`next` from a main with no tombstone, so `runDeleteStep` is the claim of what the Rust's edits
make. `chunks_change_nothing` shows that where the chunks start and end changes no list. That each
list is computed from main alone, and never from main', is taken as given here: the model computes
it that way, and the Rust is tested for it on 1 and 4 threads.

What the model leaves out:
- Which links the rule chooses. `Rule` holds `closest` and `prune` as any functions that choose
  among the ids they are given, as `Linker::closest` and `Linker::prune` do. So the claim holds
  whatever they choose by f32 distances.
- The linkers a dead record offers its links to (`Linkers`): any lists at all.
- The pool's tasks and threads: each list is computed from main alone, in whichever task.
- The entry point, which the claim does not constrain: `next` takes it as given; it is tested.
- The errors, each of which ends the step with no main'. `DeleteStep::new` refuses a main that
  holds a tombstone, so `runChunks_toGraph` assumes none. `DeleteStep::list` returns an error if a
  deleted link of main has no record, or an owner that gains links has no vector; `DeleteStep::start`
  if the entry point it picks has no record. Each merge leaves main with none of these.
-/

namespace VectorIndex4030

/-- #4316, for L1: the delete step drops the deleted ids' entries, keeps every other
    id's, and leaves no link to a deleted id. -/
def DeleteStep (step : Graph → (EntityId → Bool) → Graph) : Prop :=
  ∀ g del x, (step g del).entry x = (if del x then none else g.entry x) ∧
    ∀ y ∈ (step g del).links x, del y = false

end VectorIndex4030

namespace VectorIndex.DeleteStep

open VectorIndex4030 VectorIndex.SearchGraph

/-- How the rule chooses, by f32 distances in the Rust: any functions that choose among the ids
    they are given. -/
structure Rule where
  /-- `Linker::closest`: some of `among`, for `to`. -/
  closest : EntityId → List EntityId → List EntityId
  closest_sub : ∀ to among y, y ∈ closest to among → y ∈ among
  /-- `Linker::prune` of `Linker::candidates`: some of the candidates, for their owner. -/
  prune : EntityId → List EntityId → List EntityId
  prune_sub : ∀ owner candidates y, y ∈ prune owner candidates → y ∈ candidates
  /-- ⌈1.1R⌉, `VectorSearchGraph::max_links`. -/
  maxLinks : Nat

/-- What the step is given: the ids P deletes or rewrites, those a graph newer than P decides,
    and the linkers each dead record offers its links to. -/
structure Input where
  del : EntityId → Bool
  newer : EntityId → Bool
  linkers : EntityId → List EntityId

-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::can_measure` [CONDITIONAL] DeleteStep.scoredLinks: its filter; RoaringTreemap is a set
-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::scored_links` [CONDITIONAL] DeleteStep.scoredLinks: scoredLinks_kept; LinkBlocks is a map and RoaringTreemap a set
def scoredLinks (g : Graph) (i : Input) (d : EntityId) : List EntityId :=
  (g.links d).filter fun y => !i.del y && !i.newer y

def sideOne (r : Rule) (g : Graph) (i : Input) (owner d : EntityId) : List EntityId :=
  r.closest owner (scoredLinks g i d)

-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::joins` [MODELLED] DeleteStep.sideTwo: the choice it makes, not its table's layout; no theorem rests on what it returns, as sideTwo_kept holds of any choice; tested by chunks_and_threads_change_nothing against `repair_links`
def sideTwo (r : Rule) (g : Graph) (i : Input) (owner d : EntityId) : List EntityId :=
  (scoredLinks g i d).filter fun w => decide (owner ∈ r.closest w (i.linkers d))

def addNew (list links : List EntityId) : List EntityId :=
  links.foldl (fun l y => if y ∈ l then l else l ++ [y]) list

-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::list` [CONDITIONAL] DeleteStep.newList: newList_kept (no link to a deleted id), whatever Linker::closest and Linker::prune choose among what they are given; LinkBlocks is a map and RoaringTreemap a set; every link of main is to one of its records (an error if a deleted one is not: a_step_that_cannot_go_on_says_why); the order is tested by a_dead_record_gives_each_linker_its_closest_links_and_each_link_its_closest_linkers
-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::lists` [CONDITIONAL] DeleteStep.newList, for each of `owners`; as DeleteStep::list
def newList (r : Rule) (g : Graph) (i : Input) (owner : EntityId) : List EntityId :=
  let kept := (g.links owner).filter fun y => !i.del y
  if i.newer owner then kept else
    let dead := (g.links owner).filter i.del
    let list := addNew kept (dead.flatMap fun d => sideOne r g i owner d ++ sideTwo r g i owner d)
    if list.length ≤ r.maxLinks then list else
      let links := r.prune owner (list.filter fun y => !i.newer y)
      links ++ ((list.filter i.newer).mergeSort).take (r.maxLinks - links.length)

/-- Main' id by id: a deleted id has no entry and no links, an affected record has its new list,
    and every other id is as it was. -/
def next (r : Rule) (g : Graph) (i : Input) (entryPoint : Option EntityId) : Graph :=
  { entry := fun x => if i.del x then none else g.entry x
    links := fun x =>
      if i.del x then [] else if (g.links x).any i.del then newList r g i x else g.links x
    entryPoint := entryPoint }

theorem scoredLinks_kept (g : Graph) (i : Input) (d y : EntityId) (h : y ∈ scoredLinks g i d) :
    i.del y = false := by
  simp only [scoredLinks, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h.2.1

theorem sideTwo_kept (r : Rule) (g : Graph) (i : Input) (owner d y : EntityId)
    (h : y ∈ sideTwo r g i owner d) : i.del y = false :=
  scoredLinks_kept g i d y (List.mem_filter.mp h).1

theorem mem_addNew (list links : List EntityId) (y : EntityId) (h : y ∈ addNew list links) :
    y ∈ list ∨ y ∈ links := by
  induction links generalizing list with
  | nil => exact Or.inl h
  | cons link rest ih =>
    simp only [addNew, List.foldl_cons] at h
    rcases ih _ h with h | h
    · split at h
      · exact Or.inl h
      · rcases List.mem_append.mp h with h | h
        · exact Or.inl h
        · exact Or.inr (List.mem_singleton.mp h ▸ List.mem_cons_self)
    · exact Or.inr (List.mem_cons_of_mem _ h)

/-- A new list links to no deleted id, whatever the rule chooses. -/
theorem newList_kept (r : Rule) (g : Graph) (i : Input) (owner y : EntityId)
    (h : y ∈ newList r g i owner) : i.del y = false := by
  have kept : ∀ y, y ∈ (g.links owner).filter (fun y => !i.del y) → i.del y = false := by
    intro y h
    simpa using (List.mem_filter.mp h).2
  have list : ∀ y, y ∈ addNew ((g.links owner).filter fun y => !i.del y)
      (((g.links owner).filter i.del).flatMap
        fun d => sideOne r g i owner d ++ sideTwo r g i owner d) → i.del y = false := by
    intro y h
    rcases mem_addNew _ _ y h with h | h
    · exact kept y h
    · obtain ⟨d, -, h⟩ := List.mem_flatMap.mp h
      rcases List.mem_append.mp h with h | h
      · exact scoredLinks_kept g i d y (r.closest_sub owner _ y h)
      · exact sideTwo_kept r g i owner d y h
  simp only [newList] at h
  split at h
  · exact kept y h
  · split at h
    · exact list y h
    · rcases List.mem_append.mp h with h | h
      · exact list y (List.mem_filter.mp (r.prune_sub owner _ y h)).1
      · exact list y (List.mem_filter.mp (List.mem_mergeSort.mp (List.mem_of_mem_take h))).1

/-- #4316's claim, whatever the rule chooses and whatever the linkers and the entry point. -/
theorem deleteStep (r : Rule) (newer : EntityId → Bool) (linkers : EntityId → List EntityId)
    (entryPoint : Graph → (EntityId → Bool) → Option EntityId) :
    DeleteStep (fun g del => next r g ⟨del, newer, linkers⟩ (entryPoint g del)) := by
  intro g del x
  refine ⟨rfl, ?_⟩
  intro y hy
  simp only [next] at hy
  split at hy
  · simp at hy
  · split at hy
    · exact newList_kept r g _ x y hy
    · next hany =>
      have := List.any_eq_false.mp (Bool.eq_false_iff.mpr hany) y hy
      simpa using this

/-! ## The edits, in chunks -/

-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::start` [CONDITIONAL] DeleteStep.start: start_records; VectorSearchGraph's edits are `Stored`'s; the entry point is not modelled, tested by the_entry_point_moves_to_a_kept_record
def start (s : Stored) (dead : List EntityId) : Stored := dead.foldl Stored.removeRecord s

-- RUST graph/src/index/falkordb/vector/delete_step.rs `VectorSearchGraph::set_lists` [CONDITIONAL] DeleteStep.setLists: setLists_records; VectorSearchGraph's edits are `Stored`'s
def setLists (lists : EntityId → List EntityId) (s : Stored) (owners : List EntityId) : Stored :=
  owners.foldl (fun s x => Insert.apply s (.links x (lists x))) s

-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::run` [CONDITIONAL] DeleteStep.runChunks: runDeleteStep (#4316's DeleteStep), runChunks_toGraph, chunks_change_nothing; the pool's tasks are not modelled: each list is computed from main alone, tested on 1 and 4 threads by chunks_and_threads_change_nothing
-- RUST graph/src/index/falkordb/vector/delete_step.rs `Run::chunk` [CONDITIONAL] DeleteStep.runChunks: as DeleteStep::run
def runChunks (lists : EntityId → List EntityId) (s : Stored) (chunks : List (List EntityId)) :
    Stored :=
  chunks.foldl (setLists lists) s

theorem apply_links_records (s : Stored) (id x : EntityId) (links : List EntityId) :
    (Insert.apply s (.links id links)).records x
      = if x = id ∧ (s.records id).isSome then some links else s.records x := by
  by_cases hrecord : (s.records id).isSome <;> by_cases h : x = id <;>
    simp [Insert.apply, Stored.setLinks, SearchGraph.set, hrecord, h]

theorem apply_links_tombstones (s : Stored) (id : EntityId) (links : List EntityId) :
    (Insert.apply s (.links id links)).tombstones = s.tombstones := by
  simp only [Insert.apply]
  split <;> rfl

theorem setLists_records (lists : EntityId → List EntityId) (s : Stored)
    (owners : List EntityId) (x : EntityId) :
    (setLists lists s owners).records x
      = if x ∈ owners ∧ (s.records x).isSome then some (lists x) else s.records x := by
  induction owners generalizing s with
  | nil => simp [setLists]
  | cons owner rest ih =>
    simp only [setLists, List.foldl_cons] at ih ⊢
    rw [ih, apply_links_records]
    by_cases hx : x = owner <;> by_cases hrest : x ∈ rest <;>
      by_cases hrecord : (s.records x).isSome <;> simp_all

theorem setLists_tombstones (lists : EntityId → List EntityId) (s : Stored)
    (owners : List EntityId) : (setLists lists s owners).tombstones = s.tombstones := by
  induction owners generalizing s with
  | nil => rfl
  | cons owner rest ih =>
    simp only [setLists, List.foldl_cons] at ih ⊢
    rw [ih, apply_links_tombstones]

/-- Each record a chunk names has its list, set from main: no chunk reads another's. -/
theorem runChunks_records (lists : EntityId → List EntityId) (s : Stored)
    (chunks : List (List EntityId)) (x : EntityId) :
    (runChunks lists s chunks).records x
      = if x ∈ chunks.flatten ∧ (s.records x).isSome then some (lists x) else s.records x := by
  induction chunks generalizing s with
  | nil => simp [runChunks]
  | cons chunk rest ih =>
    simp only [runChunks, List.foldl_cons] at ih ⊢
    rw [ih, setLists_records]
    by_cases hchunk : x ∈ chunk <;> by_cases hrest : x ∈ rest.flatten <;>
      by_cases hrecord : (s.records x).isSome <;> simp_all

theorem runChunks_tombstones (lists : EntityId → List EntityId) (s : Stored)
    (chunks : List (List EntityId)) : (runChunks lists s chunks).tombstones = s.tombstones := by
  induction chunks generalizing s with
  | nil => rfl
  | cons chunk rest ih =>
    simp only [runChunks, List.foldl_cons] at ih ⊢
    rw [ih, setLists_tombstones]

/-- Chunks that name the same records, in any sizes and order, set the same lists, when each list
    is computed from main. -/
theorem chunks_change_nothing (lists : EntityId → List EntityId) (s : Stored)
    (chunks other : List (List EntityId)) (h : ∀ x, x ∈ chunks.flatten ↔ x ∈ other.flatten) :
    (runChunks lists s chunks).records = (runChunks lists s other).records := by
  funext x
  simp only [runChunks_records, h x]

theorem start_records (s : Stored) (dead : List EntityId) (x : EntityId) :
    (start s dead).records x = if x ∈ dead then none else s.records x := by
  induction dead generalizing s with
  | nil => simp [start]
  | cons id rest ih =>
    simp only [start, List.foldl_cons] at ih ⊢
    rw [ih]
    by_cases hx : x = id <;> by_cases hrest : x ∈ rest <;>
      simp_all [Stored.removeRecord, SearchGraph.set]

theorem start_tombstones (s : Stored) (dead : List EntityId) :
    (start s dead).tombstones = s.tombstones := by
  induction dead generalizing s with
  | nil => rfl
  | cons id rest ih =>
    simp only [start, List.foldl_cons] at ih ⊢
    rw [ih]
    rfl

/-- The edits make `next` from a main with no tombstone, when `dead` lists the deleted records
    and the chunks the affected ones, as `DeleteStep::new` does. -/
theorem runChunks_toGraph (r : Rule) (m : Stored) (i : Input) (dead : List EntityId)
    (chunks : List (List EntityId)) (entryPoint : Option EntityId)
    (htombstones : ∀ x, m.tombstones x = false)
    (hdead : ∀ x, x ∈ dead ↔ i.del x = true ∧ (m.records x).isSome)
    (hchunks : ∀ x, x ∈ chunks.flatten ↔
      i.del x = false ∧ (m.records x).isSome ∧ (m.toGraph.links x).any i.del = true) :
    let s := runChunks (newList r m.toGraph i) (start m dead) chunks
    (∀ x, s.toGraph.entry x = (next r m.toGraph i entryPoint).entry x) ∧
      ∀ x, s.toGraph.links x = (next r m.toGraph i entryPoint).links x := by
  intro s
  -- What the edits leave in each id's place.
  have hrecords : ∀ x, s.records x =
      if i.del x = true then none
      else if (m.toGraph.links x).any i.del = true ∧ (m.records x).isSome = true
        then some (newList r m.toGraph i x)
      else m.records x := by
    intro x
    simp only [s, runChunks_records, start_records]
    have hd := hdead x
    have hc := hchunks x
    by_cases hdel : i.del x = true
    · have hout : x ∉ chunks.flatten := fun h => by
        have := (hc.mp h).1
        simp_all
      by_cases hrecord : (m.records x).isSome = true
      · have hin : x ∈ dead := hd.mpr ⟨hdel, hrecord⟩
        simp [hout, hin, hdel]
      · cases hm : m.records x with
        | none => simp [hout, hdel]
        | some _ => simp [hm] at hrecord
    · have hout : x ∉ dead := fun h => hdel (hd.mp h).1
      have hc' : x ∈ chunks.flatten ↔
          (m.toGraph.links x).any i.del = true ∧ (m.records x).isSome = true := by
        rw [hc]
        constructor
        · exact fun h => ⟨h.2.2, h.2.1⟩
        · exact fun h => ⟨Bool.eq_false_iff.mpr hdel, h.2, h.1⟩
      simp only [hout, ite_false, hdel, Bool.false_eq_true]
      by_cases hin : x ∈ chunks.flatten
      · have hboth := hc'.mp hin
        rw [if_pos ⟨hin, hboth.2⟩, if_pos hboth]
      · rw [if_neg (fun h => hin h.1), if_neg ((not_congr hc').mp hin)]
  have htomb : ∀ x, s.tombstones x = false := by
    intro x
    simp only [s, runChunks_tombstones, start_tombstones, htombstones]
  -- A record with a deleted link has a record: an id with none has no links.
  have hany : ∀ x, (m.toGraph.links x).any i.del = true → (m.records x).isSome = true := by
    intro x h
    cases hm : m.records x with
    | none => simp [Stored.toGraph, hm] at h
    | some _ => rfl
  constructor
  · intro x
    show s.entry x = (if i.del x then none else m.entry x)
    rw [Stored.entry, Stored.entry, htomb, htombstones]
    simp only [Bool.false_eq_true, ite_false]
    rw [hrecords x]
    by_cases hdel : i.del x = true
    · rw [if_pos hdel, if_pos hdel]
      rfl
    · rw [if_neg hdel, if_neg hdel]
      by_cases hboth : (m.toGraph.links x).any i.del = true ∧ (m.records x).isSome = true
      · rw [if_pos hboth, if_pos hboth.2]
        rfl
      · rw [if_neg hboth]
  · intro x
    show (s.records x).getD [] = (if i.del x then [] else
      if (m.toGraph.links x).any i.del then newList r m.toGraph i x else m.toGraph.links x)
    rw [hrecords x]
    by_cases hdel : i.del x = true
    · rw [if_pos hdel, if_pos hdel]
      rfl
    · rw [if_neg hdel, if_neg hdel]
      by_cases ha : (m.toGraph.links x).any i.del = true
      · rw [if_pos ⟨ha, hany x ha⟩, if_pos ha]
        rfl
      · rw [if_neg (fun h => ha h.1), if_neg ha]
        rfl

/-- #4316's claim of what the Rust's edits make, in any chunks. -/
theorem runDeleteStep (r : Rule) (m : Stored) (i : Input) (dead : List EntityId)
    (chunks : List (List EntityId)) (htombstones : ∀ x, m.tombstones x = false)
    (hdead : ∀ x, x ∈ dead ↔ i.del x = true ∧ (m.records x).isSome)
    (hchunks : ∀ x, x ∈ chunks.flatten ↔
      i.del x = false ∧ (m.records x).isSome ∧ (m.toGraph.links x).any i.del = true) (x : EntityId) :
    let s := runChunks (newList r m.toGraph i) (start m dead) chunks
    s.toGraph.entry x = (if i.del x then none else m.toGraph.entry x) ∧
      ∀ y ∈ s.toGraph.links x, i.del y = false := by
  intro s
  obtain ⟨hentry, hlinks⟩ :=
    runChunks_toGraph r m i dead chunks none htombstones hdead hchunks
  have claim := deleteStep r i.newer i.linkers (fun _ _ => none) m.toGraph i.del x
  refine ⟨(hentry x).trans claim.1, ?_⟩
  intro y hy
  exact claim.2 y ((hlinks x) ▸ hy)

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/delete_step.rs `Linkers::of` [NOT COVERED] one dead record's linkers, any lists here; tested by chunks_and_threads_change_nothing and a_step_that_cannot_go_on_says_why
-- RUST graph/src/index/falkordb/vector/delete_step.rs `DeleteStep::new` [NOT COVERED] the scan that lists the dead and the affected records, which runChunks_toGraph takes as its hypotheses `hdead` and `hchunks`, and the linkers, any lists here; tested by chunks_and_threads_change_nothing against a scan of every list, and its tombstone refusal by main_holds_no_tombstone

end VectorIndex.DeleteStep
