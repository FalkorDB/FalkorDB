import VectorIndex.Insert

/-!
# Insert rounds: which ids go in, and when (#4317)

A model of the merge's insert step and the CREATE build in
`graph/src/index/falkordb/vector/rounds.rs`, and of `GraphWriter::insert_round` in `insert.rs`, as
edits of `SearchGraph.lean`'s stored graph.

| here | there |
| --- | --- |
| `roundSize` | `Run::round_size`: at most ⌊2% of main'⌋ ids, `largest` and those left, but at least one. `largest` is `largest_round`: ⌊3% of a build's batch⌋, or no limit in a merge |
| `schedule` | the rounds `Run::rounds` runs, each with the records main' holds when it starts |
| `gather` | a round's links: each task's links of its ids, by task (`fan_out`'s results), read in task order |
| `insertRound` | `GraphWriter::insert_round` |
| `rounds` | the rounds over main' |

What it proves:
- the rounds, one after another, are the order (`schedule_flatten`), so an order that holds each id
  once, as `insert_order`'s does, puts each in once; a round holds at least one id, and at most
  max(1, ⌊count / 50⌋), count being main''s records when the round starts, and max(1, `largest`)
  (`schedule_bound`);
- a round's links do not depend on which task searched which id, nor on the order the tasks
  finished in (`gather_eq`): Constraint 18's part here, since each id's links are a function of the
  graph before the round and the id. A merge's seeds also read where the round ends, which that
  graph fixes too, given the order: the round starts after the order's ids it holds, and
  `schedule` sizes it by its record count and a limit that is the same for every round;
- after the rounds the ids are records, and every other id's entry is what it was
  (`rounds_entry`); a build's batch adds to main exactly the ids given that have a valid vector, that
  main lacks and that no newer graph decides (`batch_entry`), so from an empty main, with no newer
  graph, main holds exactly those with a valid vector (`build_entry`), L1's part at one graph.

What it leaves out:
- Which links are chosen. `choose` is any function of the graph before the round and the id (the
  search and the prune), and `edits` any edits after the records go in (the reverse links, the
  prunes, the guard and the entry point), which change no entry (`applyAll_entry`).
- The threads, and the pool. `fan_out`'s row is in `FanOut.lean`.
- The record count. `schedule` adds each round's ids to it by definition. That holds because main'
  holds none of the order's ids (`Run::rounds` returns an error if it does), so each insert adds one
  record.
- Whether the rounds are still wanted: rounds that are not stop with an error, and give no main'.
- `insert_order`'s sort: `batch_entry` reads the order only for which ids it holds.
-/

namespace VectorIndex.Rounds

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Insert

-- RUST graph/src/index/falkordb/vector/rounds.rs `Run::round_size` [PROVEN] Rounds.roundSize: roundSize_pos (a round takes an id while one is left), schedule_bound (at most max(1, ⌊count / 50⌋) and max(1, largest)); tested by a_round_takes_at_most_2_percent_of_main_and_3_of_the_builds_batch
/-- How many ids a round takes, `left` of them left, with main' holding `count` records. -/
def roundSize (largest count left : Nat) : Nat := min left (max 1 (min (count / 50) largest))

theorem roundSize_pos (largest count left : Nat) (h : 0 < left) :
    0 < roundSize largest count left := by
  unfold roundSize
  omega

/-- The rounds over `ids`, each with the records main' holds when it starts. Every id is new to
    main', so each round adds its ids to the count. -/
def schedule (largest count : Nat) (ids : List EntityId) : List (Nat × List EntityId) :=
  if _h : ids = [] then []
  else (count, ids.take (roundSize largest count ids.length))
    :: schedule largest (count + roundSize largest count ids.length)
      (ids.drop (roundSize largest count ids.length))
termination_by ids.length
decreasing_by
  all_goals
    have hl : 0 < ids.length := List.length_pos_iff.mpr (by assumption)
    have := roundSize_pos largest count ids.length hl
    simp only [List.length_drop]
    omega

theorem schedule_flatten (largest count : Nat) (ids : List EntityId) :
    ((schedule largest count ids).map Prod.snd).flatten = ids := by
  rw [schedule.eq_def]
  split
  · next h => simp [h]
  · next h =>
    simp only [List.map_cons, List.flatten_cons]
    rw [schedule_flatten]
    exact List.take_append_drop _ _
termination_by ids.length
decreasing_by
  all_goals
    have hl : 0 < ids.length := List.length_pos_iff.mpr (by assumption)
    have := roundSize_pos largest count ids.length hl
    simp only [List.length_drop]
    omega

theorem schedule_bound (largest count : Nat) (ids : List EntityId) :
    ∀ r ∈ schedule largest count ids,
      0 < r.2.length ∧ r.2.length ≤ max 1 (r.1 / 50) ∧ r.2.length ≤ max 1 largest := by
  rw [schedule.eq_def]
  split
  · simp
  · next h =>
    intro r hr
    simp only [List.mem_cons] at hr
    rcases hr with hr | hr
    · have hpos := List.length_pos_iff.mpr h
      have := roundSize_pos largest count ids.length hpos
      subst hr
      simp only [List.length_take]
      unfold roundSize at *
      omega
    · exact schedule_bound _ _ _ r hr
termination_by ids.length
decreasing_by
  all_goals
    have hl : 0 < ids.length := List.length_pos_iff.mpr (by assumption)
    have := roundSize_pos largest count ids.length hl
    simp only [List.length_drop]
    omega

/-- A round's slots, one per task, once the tasks at the places in `done` wrote theirs, in that
    order: task `i` wrote `links i`, the links of its ids. -/
def gather {β : Type} (slots : Nat → Option β) (links : Nat → β) (done : List Nat) :
    Nat → Option β :=
  done.foldl (fun s i => fun j => if j = i then some (links j) else s j) slots

/-- The slots depend on which places were written, never on the order. -/
theorem gather_eq {β : Type} (slots : Nat → Option β) (links : Nat → β) (done : List Nat) :
    gather slots links done = fun j => if j ∈ done then some (links j) else slots j := by
  induction done generalizing slots with
  | nil => funext j; simp [gather]
  | cons i rest ih =>
    funext j
    have step := congrFun (ih (fun j => if j = i then some (links j) else slots j)) j
    simp only [gather, List.foldl_cons] at step ⊢
    rw [step]
    by_cases hr : j ∈ rest <;> by_cases hi : j = i <;> simp [hr, hi]

/-- Two orders of the same places give the same slots: the tasks may finish in any order, on any
    number of threads. -/
theorem gather_order {β : Type} (slots : Nat → Option β) (links : Nat → β) (a b : List Nat)
    (h : ∀ i, i ∈ a ↔ i ∈ b) : gather slots links a = gather slots links b := by
  rw [gather_eq, gather_eq]
  funext j
  simp [h j]

/-- Every record of the round, with its links. -/
def writeAll (g : Stored) (round : List (EntityId × List EntityId)) : Stored :=
  round.foldl (fun g r => g.insertRecord r.1 r.2) g

theorem writeAll_entry (round : List (EntityId × List EntityId)) (g : Stored) (y : EntityId) :
    (writeAll g round).toGraph.entry y
      = if y ∈ round.map Prod.fst then some .record else g.toGraph.entry y := by
  induction round generalizing g with
  | nil => simp [writeAll]
  | cons r rest ih =>
    have step := ih (g.insertRecord r.1 r.2)
    simp only [writeAll, List.foldl_cons] at step ⊢
    rw [step, insertRecord_entry]
    by_cases hr : y ∈ rest.map Prod.fst <;> by_cases hi : y = r.1 <;> simp [hr, hi]

-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::link_round` [CONDITIONAL] Rounds.insertRound: the body of GraphWriter::insert_round, whose row says what holds
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::insert_round` [CONDITIONAL] Rounds.insertRound: insertRound_entry (the round's ids become records and no other entry changes), for any reverse links, prunes, guard and entry point; VectorSearchGraph's edits are `Stored`'s; tested by a_round_links_what_its_searches_missed_and_its_own_links_once
def insertRound (edits : Stored → List Edit) (g : Stored) (round : List (EntityId × List EntityId)) :
    Stored :=
  applyAll (writeAll g round) (edits (writeAll g round))

theorem insertRound_entry (edits : Stored → List Edit) (g : Stored)
    (round : List (EntityId × List EntityId)) (y : EntityId) :
    (insertRound edits g round).toGraph.entry y
      = if y ∈ round.map Prod.fst then some .record else g.toGraph.entry y := by
  rw [insertRound, applyAll_entry, writeAll_entry]

-- RUST graph/src/index/falkordb/vector/rounds.rs `Run::rounds` [CONDITIONAL] Rounds.schedule: schedule_flatten, schedule_bound; Rounds.gather: gather_eq, gather_order (the tasks' links, read in task order, do not depend on the order the tasks finish in; that `rounds` takes each id's links from them is not modelled); Rounds.rounds: rounds_entry; it refuses a main' that holds one of the order's ids, as `schedule`'s count assumes; tested by the_lists_do_not_depend_on_the_threads, rounds_that_cannot_go_on_say_why and rounds_nobody_wants_stop
-- RUST graph/src/index/falkordb/vector/rounds.rs `GraphWriter::insert_pending` [CONDITIONAL] Rounds.rounds: rounds_entry (P's live ids that no newer graph decides, which main' holds none of, become records, and no other id's entry changes); the decided ones go in first (GraphWriter::insert_decided's row); tested by the_lists_do_not_depend_on_the_threads and a_merge_passes_over_the_ids_a_newer_graph_decides
/-- The rounds over main': a round's links are `choose`'s, from the graph before the round. -/
def rounds (choose : Stored → EntityId → List EntityId) (edits : Stored → List Edit) :
    Stored → List (List EntityId) → Stored
  | g, [] => g
  | g, r :: rest => rounds choose edits (insertRound edits g (r.map fun id => (id, choose g id))) rest

theorem rounds_entry (choose : Stored → EntityId → List EntityId) (edits : Stored → List Edit)
    (rs : List (List EntityId)) (g : Stored) (y : EntityId) :
    (rounds choose edits g rs).toGraph.entry y
      = if y ∈ rs.flatten then some .record else g.toGraph.entry y := by
  induction rs generalizing g with
  | nil => simp [rounds]
  | cons r rest ih =>
    simp only [rounds]
    rw [ih, insertRound_entry]
    have hm : y ∈ (r.map fun id => (id, choose g id)).map Prod.fst ↔ y ∈ r := by simp
    by_cases hr : y ∈ rest.flatten <;> by_cases hi : y ∈ r <;> simp [hr, hi]

-- RUST graph/src/index/falkordb/vector/rounds.rs `GraphWriter::insert_new` [CONDITIONAL] Rounds.batch_entry: exactly the ids given that have a valid vector, that main lacks and that no newer graph decides become records, and no other entry changes, whatever links are chosen; Rounds.build_entry: from an empty main; VectorSearchGraph's edits are `Stored`'s; tested by an_id_with_no_valid_vector_is_left_out and a_batch_passes_over_the_ids_main_or_a_newer_graph_has
-- RUST graph/src/index/falkordb/vector/rounds.rs `WriteOptions::retain_valid_vectors` [CONDITIONAL] Rounds.batch_entry's hypothesis `h`: it keeps exactly the ids given that have a valid vector; tested by an_id_with_no_valid_vector_is_left_out
-- RUST graph/src/index/falkordb/vector/rounds.rs `insert_order` [CONDITIONAL] Rounds.batch_entry's hypothesis `h`: a sort that drops repeats, which keeps the ids it gets, each once; that it sorts them by `order_key` is not modelled; tested by ids_given_cluster_by_cluster_recall_as_well_as_dealt_ids
/-- A batch of the CREATE build adds to main `g` exactly the ids given that have a valid vector, that
    `g` has no entry for and that no newer graph decides. `count` is what `schedule` starts from. -/
theorem batch_entry (choose : Stored → EntityId → List EntityId) (edits : Stored → List Edit)
    (valid decided : EntityId → Bool) (largest count : Nat) (g : Stored)
    (ids order : List EntityId)
    (h : ∀ y, y ∈ order ↔
      y ∈ ids ∧ g.toGraph.entry y = none ∧ decided y = false ∧ valid y = true) (y : EntityId) :
    (rounds choose edits g ((schedule largest count order).map Prod.snd)).toGraph.entry y
      = if y ∈ ids ∧ g.toGraph.entry y = none ∧ decided y = false ∧ valid y = true then some .record
        else g.toGraph.entry y := by
  rw [rounds_entry, schedule_flatten]
  simp only [h y]

/-- L1's part for the CREATE build: from an empty main, with no newer graph, main holds exactly the
    ids given that have a valid vector. -/
theorem build_entry (choose : Stored → EntityId → List EntityId) (edits : Stored → List Edit)
    (valid : EntityId → Bool) (largest : Nat) (ids order : List EntityId)
    (h : ∀ y, y ∈ order ↔ y ∈ ids ∧ valid y = true) (y : EntityId) :
    (rounds choose edits Stored.empty ((schedule largest 0 order).map Prod.snd)).toGraph.entry y
      = if y ∈ ids ∧ valid y = true then some .record else none := by
  rw [batch_entry choose edits valid (fun _ => false) largest 0 Stored.empty ids order
    (by simpa [empty_entry] using h)]
  simp [empty_entry]

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/rounds.rs `Run::choose_links` [NOT COVERED] the search and the prune: `choose` in the model, any function of the graph before the round and the id; tested by a_merge_keeps_the_links_an_id_has_in_p and ip_links_are_euclidean
-- RUST graph/src/index/falkordb/vector/rounds.rs `main_l_build` [NOT COVERED] max(efConstruction / 2, R), saturating; tested by main_l_build_is_half_ef_construction_or_r
-- RUST graph/src/index/falkordb/vector/rounds.rs `position_in_order` [NOT COVERED] an id's position in the insert order, by a binary search on `order_key`, which sorts it: whether a seed or a decided record's link goes in, and by which round; tested by a_merge_keeps_the_links_an_id_has_in_p and a_merge_passes_over_the_ids_a_newer_graph_decides
-- RUST graph/src/index/falkordb/vector/rounds.rs `order_key` [NOT COVERED] a bijection of the ids (splitmix64's finalizer), which only orders them; tested by ids_given_cluster_by_cluster_recall_as_well_as_dealt_ids
-- RUST graph/src/index/falkordb/vector/insert.rs `GraphWriter::options` [NOT COVERED] a field read
-- RUST graph/src/index/falkordb/vector/rounds.rs `GraphWriter::insert_decided` [NOT COVERED] P's live ids that a newer graph decides go in through `insert_as_is`, Insert.lean's row, and the others are what `rounds` inserts; tested by a_merge_passes_over_the_ids_a_newer_graph_decides and rounds_that_cannot_go_on_say_why
-- RUST graph/src/index/falkordb/vector/rounds.rs `Run::insert_round` [NOT COVERED] each id of the round with the links the tasks chose for it, in task order, into `GraphWriter::insert_round`; tested by the_lists_do_not_depend_on_the_threads and rounds_that_cannot_go_on_say_why

end VectorIndex.Rounds
