import VectorIndex.DeleteStep
import VectorIndex.Jobs
import VectorIndex.Reachability

/-!
# The merge job (#4326)

#4326's claim, copied unchanged, and a model of what the merger publishes that proves it (`mergeKeeps`):
`VectorIndexVersion::merge` in `graph/src/index/falkordb/vector/merge.rs`, which makes main', and
`take_merge` in `version.rs`, which `MergeJob::step` in `merger.rs` calls.

| here | there |
| --- | --- |
| `inserted` | the delete step on main, then the insert rounds over P's records |
| `merged` | `VectorIndexVersion::merge`: the same, then `GraphWriter::connect` |
| `newerThanP` | the graphs newer than the oldest sealed P, whose entries hide main's |
| `Index.takeMerge` | `VectorIndexVersion::take_merge`: main' in the place of main and P |

A merge reads one version and publishes over a later one. `takeMerge_right` asks three things of that
version: what `take_merge` checks, the same main and the same oldest sealed P; that main has no tombstone,
as no build or merge leaves one there (`Connected`); and that no id has lost its entry in the graphs above
them, as writes, folds and seals add entries and take none away.

What the model leaves out:
- **When a job runs**, but for the count of its requests (`Jobs.rest_iff`). Tested by
  the_end_of_a_build_seals_p_and_merges_it.
- **The identity of the graphs.** The Rust compares addresses; here they are the same graphs.
- **A merge that cannot be made** publishes nothing: tested by
  a_merge_that_cannot_be_made_leaves_the_index_as_it_was.
-/

namespace VectorIndex4030

/-- #4326, for L1 and L3: a merge keeps the options, the building flag and every entity,
    and an index that holds still holds; with no writes, folds, seals and merges leave an
    index that is built with one graph. -/
def MergeKeeps (M : Model) : Prop :=
  (∀ v, M.options (M.merge v) = M.options v ∧ M.building (M.merge v) = M.building v ∧
    M.ids (M.merge v) = M.ids v ∧ M.prop (M.merge v) = M.prop v ∧
    ∀ o, Holds M o v → Holds M o (M.merge v)) ∧
  ∀ v, M.options v ≠ none → M.building v = false →
    ∃ n, M.graphs (Nat.repeat (fun x => M.merge (M.sealOpen (M.fold x))) n v) = 1

end VectorIndex4030

namespace VectorIndex.Merge

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Version VectorIndex.Write VectorIndex.Search
  VectorIndex.Reachability

/-! ## The walk under newer graphs -/

theorem newest_none (newer : Stack) (x : EntityId) :
    newest newer x = none ↔ ∀ h ∈ newer, h.entry x = none := by
  induction newer with
  | nil => simp [newest]
  | cons a gs ih => cases ha : a.entry x <;> simp [newest, ha, ih]

/-- What a search meets, it reaches through records: without a tombstone, a dead id is one too. -/
theorem found_reach_under {newer : Stack} {ids : List EntityId} {g : Graph} {e x : EntityId}
    (ht : ∀ x, g.entry x ≠ some .tombstone) (h : Found newer ids g e x) : Reach g e x := by
  have hrecord : ∀ z, live newer ids g z = true → g.entry z = some .record := fun z hz => by
    simp only [live, Bool.and_eq_true] at hz
    exact ((isLive_iff newer g z).mp hz.2).1
  induction h with
  | entry => exact .refl e
  | led x z _ hz ih =>
    obtain ⟨y, hy, hzy⟩ := List.mem_flatMap.mp hz
    unfold hop at hzy
    split at hzy
    · rename_i hl
      simp only [List.mem_singleton] at hzy
      subst hzy
      exact reach_snoc ih hy (hrecord _ hl)
    · split at hzy
      · rename_i hd
        obtain ⟨hzl, hlive⟩ := List.mem_filter.mp hzy
        have hyr : g.entry y = some .record := by
          cases hent : g.entry y with
          | none => simp [met, hent] at hd
          | some entry => cases entry with
            | record => rfl
            | tombstone => exact absurd hent (ht y)
        exact reach_snoc (reach_snoc ih hy hyr) hzl (hrecord _ hlive)
      · cases hzy

theorem walk_connects_under (newer : Stack) (ids : List EntityId) (c : Reachability.Choice) (g : Graph)
    (hids : ∀ x, g.entry x = some .record → x ∈ ids) (ht : ∀ x, g.entry x ≠ some .tombstone) :
    ConnectedUnder newer (walk newer ids c g) := by
  obtain ⟨hentry, hfound⟩ := walk_found newer ids c g
  have ht' : ∀ x, (walk newer ids c g).entry x ≠ some .tombstone := fun x => by
    rw [hentry]; exact ht x
  refine ⟨ht', fun x hx hn => ?_⟩
  rw [hentry] at hx
  have hl : live newer ids g x = true := by
    simp only [live, Bool.and_eq_true, List.contains_iff_mem]
    exact ⟨hids x hx, (isLive_iff newer g x).mpr ⟨hx, (newest_none newer x).mp hn⟩⟩
  obtain ⟨e, he, hel, hf⟩ := hfound x hl
  simp only [live, Bool.and_eq_true] at hel
  exact ⟨e, he, by rw [hentry]; exact ((isLive_iff newer g e).mp hel.2).1, found_reach_under ht' hf⟩

/-- Stored, a graph leads where it did. -/
theorem store_reach {g : Graph} {x z : EntityId} (h : Reach g x z) :
    g.entry x = some .record → Reach (Insert.store g).toGraph x z := by
  induction h with
  | refl x => exact fun _ => .refl x
  | step x y z hy hrecord _ ih =>
    intro hx
    refine .step x y z ?_ (by rw [Insert.store_entry]; exact hrecord) (ih hrecord)
    simpa [Insert.store, Stored.toGraph, hx] using hy

theorem store_under {newer : Stack} {g : Graph} (h : ConnectedUnder newer g) :
    ConnectedUnder newer (Insert.store g).toGraph := by
  refine ⟨fun x => by rw [Insert.store_entry]; exact h.1 x, fun x hx hn => ?_⟩
  rw [Insert.store_entry] at hx
  obtain ⟨e, he, hrecord, hreach⟩ := h.2 x hx hn
  exact ⟨e, he, by rw [Insert.store_entry]; exact hrecord, store_reach hreach hrecord⟩

/-! ## The model -/

/-- What a merge picks, which the claim does not depend on. -/
structure Choices where
  rule : DeleteStep.Rule
  linkers : EntityId → List EntityId
  /-- The entry point of main' until the walk. -/
  entryPoint : Option EntityId
  /-- The links a decided record keeps, and those the rounds choose. -/
  kept : EntityId → List EntityId
  links : Stored → EntityId → List EntityId
  edits : Stored → List Insert.Edit
  largest : Nat
  count : Stored → Nat
  walk : Stored → Reachability.Choice

/-- What main' has for `x`: P's record, nothing for what P deleted, or main's entry. -/
def mergedEntry (main p : Graph) (x : EntityId) : Option Entry :=
  match p.entry x with
  | some .record => some .record
  | some .tombstone => none
  | none => main.entry x

/-- Main' before the walk: the delete step's, with P's live records in it, those a newer graph decides
    first and as they are. -/
def inserted (c : Choices) (newer : Stack) (main p : Listed) : Stored :=
  let (m, pending) := (main.graph.toGraph, p.graph.toGraph)
  let step := Insert.store (DeleteStep.next c.rule m
    ⟨fun x => (pending.entry x).isSome, fun x => (newest newer x).isSome, c.linkers⟩ c.entryPoint)
  let live := p.ids.filter fun x => pending.entry x == some .record
  let decided := live.filter fun x => (newest newer x).isSome
  let start := decided.foldl (fun g x => Insert.insertAsIs g x (c.kept x)) step
  Rounds.rounds c.links c.edits start ((Rounds.schedule c.largest (c.count start)
    (live.filter fun x => (newest newer x).isNone)).map Prod.snd)

theorem insertAsIs_all (kept : EntityId → List EntityId) (ids : List EntityId) (g : Stored)
    (x : EntityId) :
    (ids.foldl (fun g x => Insert.insertAsIs g x (kept x)) g).toGraph.entry x
      = if x ∈ ids then some .record else g.toGraph.entry x := by
  induction ids generalizing g with
  | nil => simp
  | cons id ids ih =>
    simp only [List.foldl_cons, ih, Insert.insertAsIs_entry, List.mem_cons]
    by_cases h : x ∈ ids <;> by_cases h' : x = id <;> simp [h, h']

theorem inserted_entry (c : Choices) (newer : Stack) (main p : Listed) (x : EntityId) :
    (inserted c newer main p).toGraph.entry x
      = mergedEntry main.graph.toGraph p.graph.toGraph x := by
  have hp := p.complete x
  simp only [inserted, Rounds.rounds_entry, Rounds.schedule_flatten, insertAsIs_all, Insert.store_entry,
    DeleteStep.next, List.mem_filter, mergedEntry]
  obtain ⟨entry, he⟩ : ∃ entry, p.graph.toGraph.entry x = entry := ⟨_, rfl⟩
  obtain ⟨decided, hn⟩ : ∃ decided, newest newer x = decided := ⟨_, rfl⟩
  simp only [he, hn] at hp ⊢
  cases entry with
  | none => simp
  | some e =>
    simp only [Option.isSome_some, iff_true] at hp
    cases e <;> cases decided <;> simp [hp]

def mergedIds (main p : Listed) : List EntityId :=
  (Jobs.union [p.ids, main.ids]).filter fun x =>
    (mergedEntry main.graph.toGraph p.graph.toGraph x).isSome

theorem mergedIds_mem (main p : Listed) (x : EntityId) :
    x ∈ mergedIds main p ↔ (mergedEntry main.graph.toGraph p.graph.toGraph x).isSome := by
  have hm := main.complete x
  have hp := p.complete x
  simp only [mergedIds, List.mem_filter, Jobs.union_mem, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, and_iff_right_iff_imp]
  intro h
  unfold mergedEntry at h
  cases he : p.graph.toGraph.entry x with
  | some e => exact .inl (hp.2 (by simp [he]))
  | none => exact .inr (hm.2 (by simpa [he] using h))

-- RUST graph/src/index/falkordb/vector/merge.rs `VectorIndexVersion::merge` [CONDITIONAL] Merge.merged: merged_entry, merged_connected and merged_live, over any main without a tombstone and any links that the delete step and the rounds pick; the threads are not modelled; tested by merges_leave_one_graph_the_same_on_any_pool
/-- Main', made of main and P under the graphs `newer` than P. -/
def merged (c : Choices) (newer : Stack) (main p : Listed) : Listed where
  graph :=
    let g := inserted c newer main p
    Insert.store (walk newer (mergedIds main p) (c.walk g) g.toGraph)
  ids := mergedIds main p
  once := (Jobs.union_nodup _ (by simp [p.once, main.once])).filter _
  complete := fun x => by
    rw [mergedIds_mem, Insert.store_entry, (walk_found newer (mergedIds main p) _ _).1, inserted_entry]

theorem merged_entry (c : Choices) (newer : Stack) (main p : Listed) (x : EntityId) :
    (merged c newer main p).graph.toGraph.entry x
      = mergedEntry main.graph.toGraph p.graph.toGraph x := by
  rw [merged, Insert.store_entry, (walk_found newer (mergedIds main p) _ _).1, inserted_entry]

/-- L3's part: main' leads to each of its records that no newer graph decides. -/
theorem merged_connected (c : Choices) (newer : Stack) (main p : Listed)
    (ht : ∀ x, main.graph.toGraph.entry x ≠ some .tombstone) :
    ConnectedUnder newer (merged c newer main p).graph.toGraph := by
  refine store_under (walk_connects_under newer _ _ _ (fun x hx => ?_) fun x => ?_)
  · rw [inserted_entry] at hx
    exact (mergedIds_mem main p x).2 (by simp [hx])
  · rw [inserted_entry, mergedEntry]
    have := ht x
    split <;> simp_all

/-- Under any graphs, main' decides who is live as P over main does. -/
theorem merged_live (c : Choices) (newer above : Stack) (main p : Listed) (x : EntityId) :
    Live (above ++ [(merged c newer main p).graph.toGraph]) x
      ↔ Live (above ++ [p.graph.toGraph, main.graph.toGraph]) x := by
  simp only [Live, Fold.newest_append]
  cases newest above x with
  | some e => simp
  | none =>
    simp only [Option.orElse_none, newest, merged_entry, mergedEntry]
    cases p.graph.toGraph.entry x with
    | none => simp
    | some e => cases e <;> simp

/-! ## The publish -/

/-- The graphs newer than the oldest sealed P. -/
def newerThanP (i : Index) : List Listed := i.unfolded ++ i.opened.toList ++ i.sealed.dropLast

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::take_merge` [CONDITIONAL] Merge.Index.takeMerge: takeMerge_right, over any version with the main and the oldest sealed P that the merge read, whose newer graphs lost no entry; that it refuses any other version is tested by a_merge_publishes_only_over_what_it_read
/-- `main'` in the place of main and the oldest sealed P. -/
def Index.takeMerge (i : Index) (main' : Listed) : Index :=
  { i with main := main', sealed := i.sealed.dropLast }

theorem newer_eq (i : Index) (p : Listed) (hp : i.sealed.getLast? = some p) :
    i.newer = newerThanP i ++ [p] := by
  obtain ⟨rest, hrest⟩ := List.getLast?_eq_some_iff.1 hp
  simp [Index.newer, newerThanP, hrest]

/-- A merge that read `read`, published over a later version `i`: the same main and oldest sealed P, and
    no id lost its entry in the graphs above them, as no write, fold or seal takes one away. Who is
    live stays, and main' leads to all it must under the graphs `i` has. -/
theorem takeMerge_right (c : Choices) (read i : Index) (p : Listed)
    (hp : i.sealed.getLast? = some p) (hmain : i.main = read.main)
    (hlater : ∀ x, newest (graphsOf (newerThanP i)) x = none →
      newest (graphsOf (newerThanP read)) x = none)
    (ht : ∀ x, i.main.graph.toGraph.entry x ≠ some .tombstone) :
    let after := Index.takeMerge i (merged c (graphsOf (newerThanP read)) read.main p)
    (∀ x, Live (graphsOf after.newer ++ [after.main.graph.toGraph]) x
      ↔ Live (graphsOf i.newer ++ [i.main.graph.toGraph]) x) ∧
    ConnectedUnder (graphsOf after.newer) after.main.graph.toGraph := by
  intro after
  have hnewer : after.newer = newerThanP i := by
    simp [after, Index.takeMerge, Index.newer, newerThanP]
  refine ⟨fun x => ?_, ?_⟩
  · rw [hnewer, newer_eq i p hp, hmain]
    have := merged_live c (graphsOf (newerThanP read)) (graphsOf (newerThanP i)) read.main p x
    simpa [after, Index.takeMerge, graphsOf] using this
  · rw [hnewer]
    exact (merged_connected c _ _ _ (hmain ▸ ht)).mono hlater

/-- A merge published over the version it read. Without a sealed P, or while the index builds, nothing
    changes. -/
def merge (c : Index → Choices) (v : Version) : Version :=
  { v with index := v.index.map fun i =>
      if i.building then i else match i.sealed.getLast? with
        | none => i
        | some p => Index.takeMerge i (merged (c i) (graphsOf (newerThanP i)) i.main p) }

def modelWithMerge (l : Later) (fc : Fold.FoldChoice) (count : Index → Nat) (c : Index → Choices) : Model :=
  model { l with fold := Jobs.fold fc count, sealOpen := Jobs.sealOpen, merge := merge c }

/-- The graphs left to fold, seal and merge: each round of the three takes at least one step off. -/
def left (i : Index) : Nat := 2 * i.unfolded.length + i.opened.toList.length + i.sealed.length

def round (fc : Fold.FoldChoice) (count : Index → Nat) (c : Index → Choices) (v : Version) : Version :=
  merge c (Jobs.sealOpen (Jobs.fold fc count v))

theorem round_less (fc : Fold.FoldChoice) (count : Index → Nat) (c : Index → Choices)
    (hcount : ∀ i, i.unfolded ≠ [] → i.opened = none → 0 < count i) (v : Version) (i : Index) (hi : v.index = some i)
    (hb : i.building = false) :
    ∃ i', (round fc count c v).index = some i' ∧ i'.building = false ∧
      left i' ≤ left i - 1 := by
  let kept := i.unfolded.length - count i
  let p := Jobs.folded fc i.opened (i.unfolded.drop kept)
  let sealed := p.toList ++ i.sealed
  have hindex : (Jobs.sealOpen (Jobs.fold fc count v)).index
      = some { i with unfolded := i.unfolded.take kept, opened := none, sealed := sealed } := by
    simp [Jobs.sealOpen, Jobs.fold, hi, Jobs.Index.takeFold, Jobs.Index.sealOpen, sealed, p, kept]
  have hafter : ∃ i', (round fc count c v).index = some i' ∧ i'.building = false ∧
      i'.unfolded = i.unfolded.take kept ∧ i'.opened = none ∧ i'.sealed = sealed.dropLast := by
    cases hs : sealed.getLast? with
    | none =>
      have : sealed = [] := List.getLast?_eq_none_iff.1 hs
      refine ⟨{ i with unfolded := i.unfolded.take kept, opened := none, sealed := sealed }, ?_, hb, rfl,
        rfl, by simp [this]⟩
      simp [round, merge, hindex, hb, hs]
    | some q =>
      let read := { i with unfolded := i.unfolded.take kept, opened := none, sealed := sealed }
      refine ⟨Index.takeMerge read (merged (c read) (graphsOf (newerThanP read)) read.main q), ?_, hb, rfl,
        rfl, rfl⟩
      simp [round, merge, hindex, hb, hs, read]
  obtain ⟨i', h', hb', hu, ho, hs⟩ := hafter
  refine ⟨i', h', hb', ?_⟩
  have hp : p.toList.length ≤ 1 := by cases p <;> simp
  simp only [left, hu, ho, hs, List.length_take, List.length_dropLast, sealed, List.length_append,
    Option.toList_none, List.length_nil]
  by_cases hempty : i.unfolded = []
  · have : p = i.opened := by
      simp only [p, hempty, List.drop_nil]
      cases i.opened <;> rfl
    simp only [this, hempty, List.length_nil]
    omega
  · have : 0 < i.unfolded.length := List.length_pos_iff.2 hempty
    cases ho : i.opened with
    | none =>
      have := hcount i hempty ho
      simp only [kept, Option.toList_none, List.length_nil]
      omega
    | some q =>
      simp only [kept, Option.toList_some, List.length_cons, List.length_nil]
      omega

theorem repeat_succ' {α : Type} (f : α → α) (n : Nat) (a : α) :
    Nat.repeat f (n + 1) a = Nat.repeat f n (f a) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [Nat.repeat] at ih ⊢; rw [ih]

theorem rounds_end (fc : Fold.FoldChoice) (count : Index → Nat) (c : Index → Choices)
    (hcount : ∀ i, i.unfolded ≠ [] → i.opened = none → 0 < count i) (n : Nat) (v : Version) (i : Index)
    (hi : v.index = some i) (hb : i.building = false) (hn : left i ≤ n) :
    ∃ i', (Nat.repeat (round fc count c) n v).index = some i' ∧ i'.newer = [] := by
  induction n generalizing v i with
  | zero =>
    refine ⟨i, hi, ?_⟩
    simp only [left] at hn
    have hu : i.unfolded = [] := List.length_eq_zero_iff.1 (by omega)
    have ho : i.opened.toList = [] := List.length_eq_zero_iff.1 (by omega)
    have hs : i.sealed = [] := List.length_eq_zero_iff.1 (by omega)
    simp [Index.newer, hu, ho, hs]
  | succ n ih =>
    obtain ⟨i', h', hb', hless⟩ := round_less fc count c hcount v i hi hb
    rw [repeat_succ']
    exact ih _ i' h' hb' (by omega)

/-- #4326's claim, whatever links a merge picks, however many graphs a fold takes, as long as it takes one
    when there is one and no P is open, and whatever the other Tasks' operations are. A P that is full
    already is sealed with nothing folded. -/
theorem mergeKeeps (l : Later) (fc : Fold.FoldChoice) (count : Index → Nat) (c : Index → Choices)
    (hcount : ∀ i, i.unfolded ≠ [] → i.opened = none → 0 < count i) :
    MergeKeeps (modelWithMerge l fc count c) := by
  refine ⟨fun (v : Version) => ?_, fun (v : Version) hv hb => ?_⟩
  · cases hi : v.index with
    | none =>
      have hsame : merge c v = v := by cases v; simp_all [merge]
      refine ⟨?_, ?_, rfl, rfl, fun o h => ?_⟩
      · show (merge c v).index.map _ = _; rw [hsame]; rfl
      · show ((merge c v).index.map _).getD _ = _; rw [hsame]; rfl
      · show Holds (modelWithMerge l fc count c) o (merge c v); rw [hsame]; exact h
    | some i =>
      by_cases hsame : merge c v = v
      · refine ⟨?_, ?_, rfl, rfl, fun o h => ?_⟩
        · show (merge c v).index.map _ = _; rw [hsame]; rfl
        · show ((merge c v).index.map _).getD _ = _; rw [hsame]; rfl
        · show Holds (modelWithMerge l fc count c) o (merge c v); rw [hsame]; exact h
      · have hbuilding : i.building = false := by
          cases hb : i.building with
          | false => rfl
          | true => exact absurd (by cases v; simp_all [merge]) hsame
        obtain ⟨p, hp⟩ : ∃ p, i.sealed.getLast? = some p := by
          cases hs : i.sealed.getLast? with
          | some p => exact ⟨p, rfl⟩
          | none => exact absurd (by cases v; simp_all [merge]) hsame
        have hafter : (merge c v).index
            = some (Index.takeMerge i (merged (c i) (graphsOf (newerThanP i)) i.main p)) := by
          simp [merge, hi, hbuilding, hp]
        refine ⟨?_, ?_, rfl, rfl, fun o h => ?_⟩
        · show (merge c v).index.map _ = v.index.map _; rw [hafter, hi]; rfl
        · show ((merge c v).index.map _).getD _ = (v.index.map _).getD _; rw [hafter, hi]; rfl
        · have h := (holds_iff _ o v i hi).1 h
          obtain ⟨hlive, hconnected⟩ := takeMerge_right (c i) i i p hp rfl (fun _ h => h) h.2.1
          refine (holds_iff _ o (merge c v) _ hafter).2 ?_
          exact ⟨fun x => (hlive x).trans (h.1 x), hconnected⟩
  · obtain ⟨i, hi⟩ : ∃ i, v.index = some i := by
      cases hi : v.index with
      | some i => exact ⟨i, rfl⟩
      | none => exact absurd (by simp [modelWithMerge, model, hi]) hv
    have hbuilding : i.building = false := by simpa [modelWithMerge, model, hi] using hb
    obtain ⟨i', h', hempty⟩ := rounds_end fc count c hcount (left i) v i hi hbuilding (Nat.le_refl _)
    refine ⟨left i, ?_⟩
    show ((Nat.repeat (round fc count c) (left i) v).index.map Index.graphCount).getD _ = 1
    rw [h']
    simp [Index.graphCount, hempty]

/-- The same for the count of the fold job, `nextFold`, whatever the graphs' `size`s are. -/
theorem mergeKeeps_nextFold (l : Later) (fc : Fold.FoldChoice) (size : Listed → Nat) (c : Index → Choices) :
    MergeKeeps (modelWithMerge l fc (fun i => Jobs.nextFold (size i.main) i.sealed.isEmpty i.building
      ((i.opened.map size).getD 0) (i.unfolded.reverse.map size)) c) :=
  mergeKeeps l fc _ c fun i hu ho => by
    simp only [ho, Option.map_none, Option.getD_none]
    exact Jobs.nextFold_pos _ _ _ _ (by simpa using hu)

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/merger.rs `<MergeJob as IndexJob>::target` [NOT COVERED] a field
-- RUST graph/src/index/falkordb/vector/merger.rs `<MergeJob as IndexJob>::requests` [NOT COVERED] a field
-- RUST graph/src/index/falkordb/vector/merger.rs `<MergeJob as IndexJob>::step` [NOT COVERED] `merged` of the version read, unless the index builds; its publish is `takeMerge_right`'s; tested by every_write_beside_a_merge_keeps_its_effect, a_merge_that_cannot_be_made_leaves_the_index_as_it_was and nothing_merges_before_the_builds_last_batch
-- RUST graph/src/index/falkordb/vector/folder.rs `FoldJob::merger` [NOT COVERED] the merger of the same index; tested by the_end_of_a_build_seals_p_and_merges_it
-- RUST graph/src/index/falkordb/vector/search_graph.rs `VectorSearchGraph::newer_ids_as_one_graph` [NOT COVERED] the ids that any of the graphs has an entry for, and one graph of tombstones for them; tested by a_merge_reads_no_vector_that_a_newer_graph_decides
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::oldest_sealed` [NOT COVERED] an element of a list; tested by merges_leave_one_graph_the_same_on_any_pool
-- RUST graph/src/index/falkordb/online_build.rs `Builder::workers` [NOT COVERED] the pool as `Workers`; tested by merges_leave_one_graph_the_same_on_any_pool
end VectorIndex.Merge
