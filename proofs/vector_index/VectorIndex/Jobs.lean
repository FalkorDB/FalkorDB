import VectorIndex.Query
import VectorIndex.Write

/-!
# The fold job and the seal (#4325)

#4325's claim, copied unchanged, and a model of what the folder publishes that proves it
(`foldSealKeep`): `VectorIndexVersion::next_fold`, which makes a fold, and `take_fold` in
`graph/src/index/falkordb/vector/version.rs`, which `FoldJob::step` in `folder.rs` calls.

| here | there |
| --- | --- |
| `folded` | `VectorIndexVersion::fold`: P with the oldest unfolded graphs in it, or the only one as it is |
| `Index.takeFold` | `VectorIndexVersion::take_fold`: P' in the place of what the job read |
| `Index.sealOpen` | the same, when it seals P |
| `nextFold` | `VectorIndexVersion::graphs_to_fold`: how many graphs a job takes |

A job reads one version and publishes over a later one, which has more unfolded graphs, another main
(a build batch's, a merge's) or fewer sealed Ps. `takeFold_newest` asks of that version only what
`take_fold` checks: the same P, and the graphs folded still the oldest unfolded ones. It says that each
id's newest entry among the graphs above main stays, tombstones of ids that main lacks included. So
main does not matter, and a fold may take turns with a build's batches (`Write.Step.fold`).

A fold that also seals is `fold`, then `sealOpen`.

What the model leaves out:
- **When a job runs**, but for the count of its requests (`RunRequests`): who requests it, and the pool. Tested by
  the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query.
- **The identity of the graphs.** The Rust compares addresses; here they are the same graphs.
- **A fold that cannot be made** publishes nothing: tested by
  a_fold_that_fails_changes_nothing_and_the_next_one_succeeds.
-/

namespace VectorIndex4030

/-- #4325, for L1, L5 and L7: a fold or a seal keeps who is live, the options, the
    building flag and every entity, and an index that holds still holds; a seal also keeps
    every query and the graph count. -/
def FoldSealKeep (M : Model) : Prop :=
  ∀ v, (∀ f ∈ [M.fold, M.sealOpen], (∀ x, Live (M.stack (f v)) x ↔ Live (M.stack v) x) ∧
      M.options (f v) = M.options v ∧ M.building (f v) = M.building v ∧
      M.ids (f v) = M.ids v ∧ M.prop (f v) = M.prop v ∧ ∀ o, Holds M o v → Holds M o (f v)) ∧
    M.graphs (M.sealOpen v) = M.graphs v ∧ ∀ k q, M.query (M.sealOpen v) k q = M.query v k q

end VectorIndex4030

namespace VectorIndex.Jobs

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Version VectorIndex.Fold VectorIndex.Write

/-- The ids of lists, each once. -/
def union : List (List EntityId) → List EntityId
  | [] => []
  | ids :: rest => ids ++ (union rest).filter fun x => decide (x ∉ ids)

theorem union_mem (lists : List (List EntityId)) (x : EntityId) :
    x ∈ union lists ↔ ∃ ids ∈ lists, x ∈ ids := by
  induction lists with
  | nil => simp [union]
  | cons ids rest ih =>
    by_cases h : x ∈ ids <;> simp [union, ih, h]

theorem union_nodup (lists : List (List EntityId)) (h : ∀ ids ∈ lists, ids.Nodup) :
    (union lists).Nodup := by
  induction lists with
  | nil => simp [union]
  | cons ids rest ih =>
    refine List.nodup_append.2 ⟨h ids (List.mem_cons_self ..),
      (ih fun ids h' => h ids (List.mem_cons_of_mem _ h')).filter _, ?_⟩
    intro a ha b hb hab
    subst hab
    simp [ha] at hb

theorem newest_isSome (gs : List Listed) (x : EntityId) :
    (newest (graphsOf gs) x).isSome ↔ ∃ g ∈ gs, x ∈ g.ids := by
  induction gs with
  | nil => simp [graphsOf, newest]
  | cons g gs ih =>
    simp only [graphsOf, List.map_cons, newest] at ih ⊢
    have hc := g.complete x
    cases he : g.graph.toGraph.entry x with
    | none => simp [he] at hc; simp [hc, ih]
    | some e => simp [he] at hc; simp [hc]

/-- P with `gs`, newest first, folded into it. -/
def foldInto (c : FoldChoice) (p : Listed) (gs : List Listed) : Listed where
  graph := foldMany c p.graph (graphsOf gs)
  ids := union ((gs ++ [p]).map (·.ids))
  once := union_nodup _ fun ids h => by
    obtain ⟨g, _, rfl⟩ := List.mem_map.1 h
    exact g.once
  complete := fun x => by
    have h := newest_isSome gs x
    have hp := p.complete x
    simp only [union_mem, foldMany, fold_entry, after, combine]
    cases hn : newest (graphsOf gs) x with
    | none =>
      simp only [hn, Option.isSome_none, Bool.false_eq_true, false_iff] at h
      simp only [Option.orElse_none, ← hp, List.mem_map, List.mem_append, List.mem_singleton]
      constructor
      · rintro ⟨_, ⟨g, hg | rfl, rfl⟩, hx⟩
        · exact absurd ⟨g, hg, hx⟩ h
        · exact hx
      · exact fun hx => ⟨_, ⟨p, .inr rfl, rfl⟩, hx⟩
    | some e =>
      simp only [hn, Option.isSome_some, true_iff] at h
      obtain ⟨g, hg, hx⟩ := h
      simp only [Option.orElse_some, Option.isSome_some, iff_true]
      exact ⟨_, List.mem_map.2 ⟨g, List.mem_append_left _ hg, rfl⟩, hx⟩

theorem foldInto_newest (c : FoldChoice) (p : Listed) (gs : List Listed) (rest : Stack) (x : EntityId) :
    newest ((foldInto c p gs).graph.toGraph :: rest) x
      = newest (graphsOf gs ++ p.graph.toGraph :: rest) x := by
  rw [Fold.newest_append]
  simp only [newest, foldInto, foldMany, fold_entry, after, combine]
  cases newest (graphsOf gs) x <;> rfl

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::fold` [CONDITIONAL] Jobs.folded: folded_newest, foldSealKeep, for any links; VectorSearchGraph::fold's row is in Fold.lean; no graph to fold gives P as it is; when P last took a graph in is not modelled, and whether P is then sealed is `sealRule` (Fold.lean) on P' and that time: both tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query, a_fold_that_fails_changes_nothing_and_the_next_one_succeeds and a_fold_and_a_build_batch_keep_each_others_work
/-- P once the graphs `gs`, newest first, are folded into it. One graph folded into no P is that P. -/
def folded (c : FoldChoice) (p : Option Listed) (gs : List Listed) : Option Listed :=
  match p, gs with
  | p, [] => p
  | none, [g] => some g
  | p, gs => some (foldInto c (p.getD Listed.empty) gs)

theorem folded_newest (c : FoldChoice) (p : Option Listed) (gs : List Listed) (rest : Stack)
    (x : EntityId) :
    newest (graphsOf (folded c p gs).toList ++ rest) x
      = newest (graphsOf gs ++ (graphsOf p.toList ++ rest)) x := by
  have hempty : ∀ g g' : Listed, ∀ gs, newest (graphsOf [foldInto c Listed.empty (g :: g' :: gs)] ++ rest) x
      = newest (graphsOf (g :: g' :: gs) ++ rest) x := by
    intro g g' gs
    have h := foldInto_newest c Listed.empty (g :: g' :: gs) rest x
    have hnone : newest (Listed.empty.graph.toGraph :: rest) x = newest rest x := by
      simp [newest, Listed.empty, empty_entry]
    rw [Fold.newest_append _ (_ :: rest), hnone, ← Fold.newest_append] at h
    exact h
  match p, gs with
  | none, [] => simp [folded, graphsOf]
  | some p, [] => simp [folded, graphsOf]
  | none, [g] => simp [folded, graphsOf]
  | none, g :: g' :: gs => exact hempty g g' gs
  | some p, g :: gs => simpa [folded, graphsOf] using foldInto_newest c p (g :: gs) rest x

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::take_fold` [CONDITIONAL] Jobs.Index.takeFold and Index.sealOpen: takeFold_newest (over any version with the P it read and the graphs it folded the oldest unfolded ones, whatever main, the sealed Ps and the newer graphs are), foldSealKeep; that it refuses any other version is tested by a_fold_over_other_graphs_is_refused
/-- `P'` in the place of the P that a job read and the graphs it folded; `newer` are those above them. -/
def Index.takeFold (i : Index) (p : Option Listed) (newer : List Listed) : Index :=
  { i with unfolded := newer, opened := p }

/-- Each id's newest entry stays, in the graphs above main alone and over any graphs. -/
theorem takeFold_newest (c : FoldChoice) (i : Index) (read : Option Listed) (gs newer : List Listed)
    (hread : i.opened = read) (hgs : i.unfolded = newer ++ gs) (rest : Stack) (x : EntityId) :
    newest (graphsOf (Index.takeFold i (folded c read gs) newer).newer ++ rest) x
      = newest (graphsOf i.newer ++ rest) x := by
  subst hread
  have h := folded_newest c i.opened gs (graphsOf i.sealed ++ rest) x
  simp only [Index.takeFold, Index.newer, hgs, graphsOf, List.map_append, List.append_assoc] at h ⊢
  rw [Fold.newest_append, h, ← Fold.newest_append]

def Index.sealOpen (i : Index) : Index :=
  { i with opened := none, sealed := i.opened.toList ++ i.sealed }

/-- A seal moves no graph. -/
theorem sealOpen_newer (i : Index) : (Index.sealOpen i).newer = i.newer := by
  simp [Index.sealOpen, Index.newer]

/-- A fold of the `count` oldest unfolded graphs, published over the version it read. -/
def fold (c : FoldChoice) (count : Index → Nat) (v : Version) : Version :=
  { v with index := v.index.map fun i =>
      let kept := i.unfolded.length - count i
      Index.takeFold i (folded c i.opened (i.unfolded.drop kept)) (i.unfolded.take kept) }

def sealOpen (v : Version) : Version := { v with index := v.index.map Index.sealOpen }

/-- `Version.lean`'s model with these jobs and #4322's query, whose `Reads` are the graph's data's and
    the index's options'. -/
def modelWithJobs (l : Later) (c : FoldChoice) (count : Index → Nat)
    (reads : Data → Option Given → Query.Reads) : Model :=
  model { l with
    query := fun v => Query.query l.label (reads (dataOf v) (v.index.map (·.given))) v
    fold := fold c count
    sealOpen := sealOpen }

theorem fold_live (c : FoldChoice) (count : Index → Nat) (v : Version) (x : EntityId) :
    Live (stack (fold c count v)) x ↔ Live (stack v) x := by
  cases hi : v.index with
  | none => simp [fold, stack, hi]
  | some i =>
    rw [live_stack v i hi, live_stack (fold c count v) _ (by simp only [fold, hi, Option.map_some]; rfl)]
    simp only [Live, baseOf]
    rw [takeFold_newest c i i.opened _ _ rfl (List.take_append_drop _ _).symm]
    rfl

/-- The graphs above main decide the same ids after a fold. -/
theorem fold_newer (c : FoldChoice) (count : Index → Nat) (v : Version) (x : EntityId) :
    newest (stack (fold c count v)).dropLast x = newest (stack v).dropLast x := by
  cases hi : v.index with
  | none => simp [fold, stack, hi]
  | some i =>
    have h := takeFold_newest c i i.opened _ _ rfl
      (List.take_append_drop (i.unfolded.length - count i) _).symm [] x
    have hfilter : ∀ i : Index, newest ((i.newer.filter Listed.hasEntry).map (·.graph.toGraph)) x
        = newest (graphsOf i.newer) x := fun i => by simpa [graphsOf] using newest_filter i.newer [] x
    simp only [List.append_nil] at h
    simp only [stack, fold, hi, Option.map_some, Index.searched, List.map_append, List.map_cons, List.map_nil,
      List.dropLast_concat, hfilter]
    exact h

theorem sealOpen_stack (v : Version) : stack (sealOpen v) = stack v := by
  cases hi : v.index with
  | none => simp [sealOpen, stack, hi]
  | some i =>
    simp only [sealOpen, stack, hi, Option.map_some, Index.searched, sealOpen_newer]
    rfl

/-- A job leaves main alone, the last graph of the stack. -/
theorem stack_last (v : Version) : (stack v).getLast? = v.index.map (·.main.graph.toGraph) := by
  cases hi : v.index <;> simp [stack, hi, Index.searched]

/-- #4325's claim, whatever links the fold picks, however many graphs it takes, and whatever the other
    Tasks' operations are. -/
theorem foldSealKeep (l : Later) (c : FoldChoice) (count : Index → Nat)
    (reads : Data → Option Given → Query.Reads) : FoldSealKeep (modelWithJobs l c count reads) := by
  intro (v : Version)
  have hkeeps : ∀ f : Version → Version, (∀ x, Live (stack (f v)) x ↔ Live (stack v) x) →
      (f v).ids = v.ids → (f v).prop = v.prop → (stack (f v)).getLast? = (stack v).getLast? →
      (∀ x, newest (stack (f v)).dropLast x = newest (stack v).dropLast x) →
      ∀ o, Holds (modelWithJobs l c count reads) o v → Holds (modelWithJobs l c count reads) o (f v) := by
    intro f hlive hids hprop hlast hnewer o ⟨h, g, hg, hc⟩
    refine ⟨fun x => (hlive x).trans ((h x).trans ?_), g, hlast.trans hg,
      hc.mono fun x hx => (hnewer x).symm.trans hx⟩
    simp only [Engine.expected, modelWithJobs, model, hids, hprop]
  refine ⟨fun f hf => ?_, ?_, fun k q => ?_⟩
  · have hf : f = fold c count ∨ f = sealOpen := by
      rcases List.mem_cons.1 hf with h | h
      · exact .inl h
      · exact .inr (List.mem_singleton.1 h)
    rcases hf with rfl | rfl
    · have hlast : (stack (fold c count v)).getLast? = (stack v).getLast? := by
        rw [stack_last, stack_last]
        cases hi : v.index <;> simp [fold, hi, Index.takeFold]
      refine ⟨fold_live c count v, ?_, ?_, rfl, rfl, hkeeps _ (fold_live c count v) rfl rfl hlast
        (fold_newer c count v)⟩ <;>
        cases hi : v.index <;> simp [modelWithJobs, model, fold, hi, Index.takeFold]
    · have hlive : ∀ x, Live (stack (sealOpen v)) x ↔ Live (stack v) x := by simp [sealOpen_stack]
      refine ⟨hlive, ?_, ?_, rfl, rfl, hkeeps _ hlive rfl rfl (by rw [sealOpen_stack])
        (by simp [sealOpen_stack])⟩ <;>
        cases hi : v.index <;> simp [modelWithJobs, model, sealOpen, hi, Index.sealOpen]
  · cases hi : v.index <;>
      simp [modelWithJobs, model, sealOpen, hi, Index.graphCount, sealOpen_newer]
  · have hgiven : (sealOpen v).index.map (·.given) = v.index.map (·.given) := by
      cases hi : v.index <;> simp [sealOpen, hi, Index.sealOpen]
    show Query.query _ (reads _ ((sealOpen v).index.map (·.given))) (sealOpen v) k q = _
    rw [hgiven]
    simp only [Query.query, sealOpen_stack]
    cases hi : v.index <;> simp [modelWithJobs, model, Query.query, sealOpen, hi, Index.sealOpen, dataOf]

/-! ## How many graphs a job takes -/

/-- How many of the graphs with `sizes` entries, oldest first, go into a P of `opened`, up to and
    including the first that makes it large enough to seal. -/
def upToFull (main : Nat) (mergerFree building : Bool) : Nat → List Nat → Nat
  | _, [] => 0
  | opened, size :: sizes =>
    if (sealRule (opened + size) main mergerFree building 0).isSome then 1
    else upToFull main mergerFree building (opened + size) sizes + 1

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::graphs_to_fold` [PROVEN] Jobs.nextFold: nextFold_bound (once the index is built, if the job takes a graph, P has less than 50,000 entries before the last one it takes, so less than that and one graph's after it), nextFold_building (all of them while the index builds); the sum is over entry counts, no less than the ids; tested by a_fold_takes_no_more_graphs_than_p_has_room_for
/-- How many of them a job folds: none if P is large enough as it is. -/
def nextFold (main : Nat) (mergerFree building : Bool) (opened : Nat) (sizes : List Nat) : Nat :=
  if (sealRule opened main mergerFree building 0).isSome then 0
  else upToFull main mergerFree building opened sizes

theorem upToFull_bound (main : Nat) (mergerFree : Bool) (sizes : List Nat) (opened : Nat)
    (h : opened < 50000) :
    opened + (sizes.take (upToFull main mergerFree false opened sizes - 1)).sum < 50000 := by
  induction sizes generalizing opened with
  | nil => simpa [upToFull] using h
  | cons size sizes ih =>
    unfold upToFull
    split
    · simpa using h
    · next hs =>
      rw [seal_iff] at hs
      have hsmall : opened + size < 50000 := by
        refine Nat.lt_of_not_le fun hfull => hs ⟨by omega, .inr (.inl hfull)⟩
      have := ih (opened + size) hsmall
      cases hn : upToFull main mergerFree false (opened + size) sizes with
      | zero => simpa using h
      | succ n =>
        simp only [hn, Nat.add_sub_cancel] at this ⊢
        simp only [List.take_succ_cons, List.sum_cons]
        omega

/-- With no open P, a job takes a graph if there is one. -/
theorem nextFold_pos (main : Nat) (mergerFree building : Bool) (sizes : List Nat) (h : sizes ≠ []) :
    0 < nextFold main mergerFree building 0 sizes := by
  obtain ⟨size, rest, rfl⟩ := List.exists_cons_of_ne_nil h
  have hempty : sealRule 0 main mergerFree building 0 = none := by
    cases building with
    | true => exact seal_building 0 main 0 mergerFree
    | false =>
      have := mt (seal_iff 0 main 0 mergerFree).1 (fun hs => hs.1 rfl)
      simpa using this
  simp only [nextFold, hempty, Option.isSome_none, Bool.false_eq_true, ite_false, upToFull]
  split <;> omega

/-- Once the index is built, P is not full before the last graph that a job takes, however large the
    build left it. -/
theorem nextFold_bound (main : Nat) (mergerFree : Bool) (sizes : List Nat) (opened : Nat)
    (h : 0 < nextFold main mergerFree false opened sizes) :
    opened + (sizes.take (nextFold main mergerFree false opened sizes - 1)).sum < 50000 := by
  unfold nextFold at h ⊢
  split at h
  · simp at h
  · next hs =>
    rw [ite_eq_right hs]
    rw [seal_iff] at hs
    exact upToFull_bound _ _ _ _ (Nat.lt_of_not_le fun hfull => hs ⟨by omega, .inr (.inl hfull)⟩)

/-- While the index builds, a job takes every unfolded graph. -/
theorem nextFold_building (main : Nat) (mergerFree : Bool) (sizes : List Nat) (opened : Nat) :
    nextFold main mergerFree true opened sizes = sizes.length := by
  have all : ∀ opened, upToFull main mergerFree true opened sizes = sizes.length := by
    induction sizes with
    | nil => intro; rfl
    | cons size sizes ih => intro opened; simp [upToFull, seal_building, ih]
  simp [nextFold, seal_building, all]

/-! ## The requests to run a job

`RunRequests` is a count of the requests since the job last rested. Each operation is one atomic step. A job reads
the count, then the published version, which so has what those requests were about; and it ends only if
the count is still the one it read. -/

-- RUST graph/src/index/falkordb/jobs.rs `RunRequests::add` [PROVEN] Jobs.request: requests_start_one (of any number of requests to a job at rest, the first alone starts it), requests_count
/-- The count after a request, and whether the caller starts the job. -/
def request (count : Nat) : Nat × Bool := (count + 1, count == 0)

/-- The count after `n` requests, and how many of them started a job. -/
def requests : Nat → Nat → Nat × Nat
  | 0, count => (count, 0)
  | n + 1, count =>
    let after := requests n (request count).1
    (after.1, after.2 + if (request count).2 then 1 else 0)

theorem requests_count (n count : Nat) : (requests n count).1 = count + n := by
  induction n generalizing count with
  | zero => rfl
  | succ n ih => simp only [requests, request, ih]; omega

/-- While a job is on the pool or runs, no request starts another. -/
theorem requests_start_none (n count : Nat) (h : 0 < count) : (requests n count).2 = 0 := by
  induction n generalizing count with
  | zero => rfl
  | succ n ih =>
    have : ¬ count = 0 := by omega
    simp [requests, request, ih, this]

theorem requests_start_one (n : Nat) : (requests (n + 1) 0).2 = 1 := by
  simp [requests, request, requests_start_none]

-- RUST graph/src/index/falkordb/jobs.rs `RunRequests::run_step` [PROVEN] Jobs.rest: rest_iff (a job ends only if no request came since it read the count, and then the next one starts it), so none is lost; that the count is read before the step runs is not modelled, tested by requests_start_one_job_and_none_is_lost
/-- The count after a job that read `seen` asks to end, and whether it does. -/
def rest (seen count : Nat) : Nat × Bool := if count = seen then (0, true) else (count, false)

/-- `n` requests came while the job ran. -/
theorem rest_iff (seen n : Nat) :
    ((rest seen (requests n seen).1).2 = true ↔ n = 0) ∧
    ((rest seen (requests n seen).1).2 = true → (request (rest seen (requests n seen).1).1).2 = true) := by
  rw [requests_count]
  by_cases h : n = 0 <;> simp [rest, request, h]

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/versioned.rs `VersionedIndex::describe` [NOT COVERED] an index's name in a warning, unless its kind has its own
-- RUST graph/src/index/falkordb/jobs.rs `<JobError as From<WriteError>>::from` [NOT COVERED] an error conversion that keeps `NotWanted` apart, as `BatchError`'s does
-- RUST graph/src/index/falkordb/jobs.rs `JobTarget::new` [NOT COVERED] a constructor; tested by a_fold_of_a_dropped_index_publishes_nothing
-- RUST graph/src/index/falkordb/jobs.rs `JobTarget::read` [NOT COVERED] the published version, or an error once the graph is gone or the builder has stopped; tested by a_fold_of_a_dropped_index_publishes_nothing
-- RUST graph/src/index/falkordb/jobs.rs `JobTarget::entry` [NOT COVERED] a map lookup, and the generation's; tested by a_fold_of_a_dropped_index_publishes_nothing
-- RUST graph/src/index/falkordb/jobs.rs `JobTarget::publish` [NOT COVERED] `MvccGraph::commit_job` holding the host's lock: puts what a step made into the index, if it is still of the job's generation, and counts the job; tested by a_fold_that_fails_changes_nothing_and_the_next_one_succeeds and a_fold_of_a_dropped_index_publishes_nothing
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::target` [NOT COVERED] a declaration
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::requests` [NOT COVERED] a declaration
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::step` [NOT COVERED] a declaration; the folder's is below
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::request` [NOT COVERED] `RunRequests::add`, and the job on the pool; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::submit` [NOT COVERED] the job on the pool; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/jobs.rs `IndexJob::run` [NOT COVERED] a step in `RunRequests::run_step`, and a log line if it failed; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query and a_fold_that_fails_changes_nothing_and_the_next_one_succeeds
-- RUST graph/src/index/falkordb/vector/folder.rs `FoldJob::new` [NOT COVERED] a constructor; tested by a_write_and_a_fold_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/folder.rs `FoldJob::request_seal` [NOT COVERED] `IndexJob::request` for a query, if `VectorIndexVersion::is_seal_due`; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/vector/folder.rs `FoldJob::request_all` [NOT COVERED] requests a fold of each index with unfolded graphs; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/vector/folder.rs `<FoldJob as IndexJob>::target` [NOT COVERED] a field
-- RUST graph/src/index/falkordb/vector/folder.rs `<FoldJob as IndexJob>::requests` [NOT COVERED] a field
-- RUST graph/src/index/falkordb/vector/folder.rs `<FoldJob as IndexJob>::step` [NOT COVERED] `folded` with `nextFold`'s count and the seal rule, on the version read; its publish is `takeFold_newest`'s; tested by a_write_and_a_fold_keep_each_others_work, a_fold_and_a_build_batch_keep_each_others_work and a_fold_of_a_dropped_index_publishes_nothing
-- RUST graph/src/graph/mvcc_graph.rs `MvccGraph::commit_job` [NOT COVERED] publishes what a job made in a build version, as an indexer batch's commit does (proofs/native_index's Batch.lean); tested by random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/jobs.rs `JobTarget::entry_mut` [NOT COVERED] `JobTarget::entry`, to change; tested by a_fold_of_a_dropped_index_publishes_nothing and a_write_and_a_fold_keep_each_others_work
-- RUST graph/src/index/falkordb/online_build.rs `Job::request_fold` [NOT COVERED] `IndexJob::request` as a build ends
-- RUST graph/src/index/falkordb/online_build.rs `start_jobs` [NOT COVERED] if the module started its builder, `Builder::enqueue` for each of `Graph::indexes_to_build_since`, and `FoldJob::request_all`
-- RUST graph/src/index/falkordb/online_build.rs `request_seal` [NOT COVERED] `FoldJob::request_seal`, if the module started its builder; tested by tests/flow/test_vecsim.py's test18_writes_beside_folds_and_merges_are_kept

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::vector_source` [NOT COVERED] an attribute store and an id; tested by a_write_and_a_fold_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/version.rs `<VectorIndexVersion as VersionedIndex>::describe` [NOT COVERED] the index's name in a warning; tested by a_fold_that_fails_changes_nothing_and_the_next_one_succeeds
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::has_unfolded` [NOT COVERED] whether `unfolded` is empty; tested by a_write_and_a_fold_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::seal_inputs` [NOT COVERED] what `sealRule` is given: the merger is free if no sealed P waits; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query and a_fold_takes_no_more_graphs_than_p_has_room_for
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::next_fold` [NOT COVERED] `folded` with `nextFold`'s count, or none if that neither folds nor seals; tested by a_fold_takes_no_more_graphs_than_p_has_room_for and a_fold_and_a_build_batch_keep_each_others_work
-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::is_seal_due` [NOT COVERED] whether `sealRule` seals P as it is, if no graph is unfolded; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/vector/version.rs `idle_since` [NOT COVERED] a time; tested by the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query
-- RUST graph/src/index/falkordb/vector/version.rs `Fold::count_in_stats` [NOT COVERED] two counters; tested by tests/flow/test_vecsim.py
end VectorIndex.Jobs
