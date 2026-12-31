import VectorIndex.Insert

/-!
# The fold and the seal rule (#4319)

#4319's claim, copied unchanged, and a model of `fold` in
`graph/src/index/falkordb/vector/fold.rs` that proves it: folding the oldest frozen graph g into
the open P keeps every id's newest entry (`foldKeeps`), whatever links the writer picks and
whatever the newer graphs decide; so does folding several of the oldest at once
(`foldManyKeeps`). Then a model of the seal rule, `sealRule` (`seal` is a Lean keyword), and what
it decides.

The Rust fold takes a prefix of the oldest frozen graphs, and reads them as one graph g, each id's
newest entry among them (`combine`). It opens a writer over P, with the prefix's tombstones and one graph
that has an entry for each id the graphs newer than the prefix decide,
and runs a loop over the prefix's live records. `loops` is them as they run:

| here | there |
| --- | --- |
| `opened` (Insert.lean) | `GraphWriter::rewriting` with g's tombstones: all at once, before the writer reads a list |
| `recordStep` | for each of g's live records a newer graph decides, nothing if P's entry is a record, else `writer.insert_as_is` with P's links; then `writer.insert` for each of the rest |

`loops_entry` and `loopsKeep` prove #4319's claim for them, for any g whose tombstones and
live records the lists hold, and `loopsKeepMany` for a prefix. `fold` takes each loop's ids at
once (`tombstoneAll`, `insertLive`), which reaches graphs whose ids are unbounded; `foldKeeps` is
the claim as #4319 states it, over that form, and `foldManyKeeps` the same for a prefix.

What the model leaves out:
- The links. `FoldChoice` gives every list after the inserts, any at all, as a function of the
  graph they start from; the claim holds whatever they are. So is the entry point.
- The vectors, and which graphs are newer: an insert and an insert as it is both make a record,
  and the step that leaves P's record as it is keeps one.
- The error of a missing vector, which ends the fold with no P. In a version, L1 rules it out.
-/

namespace VectorIndex4030

/-- #4319, for L1: folding the oldest frozen graph g into the open P keeps every id's
    newest entry, whatever lies below. -/
def FoldKeeps (fold : Graph → Graph → Graph) : Prop :=
  ∀ p g rest, newest (fold p g :: rest) = newest (g :: p :: rest)

/-- #4319, for L1: folding the oldest frozen graphs gs, newest first, into the open P at
    once keeps every id's newest entry, whatever lies below. -/
def FoldManyKeeps (foldMany : Graph → List Graph → Graph) : Prop :=
  ∀ p gs rest, newest (foldMany p gs :: rest) = newest (gs ++ p :: rest)

end VectorIndex4030

namespace VectorIndex.Fold

open VectorIndex4030 VectorIndex.SearchGraph VectorIndex.Insert

/-- x's entry once g is folded into p: g's, or else p's. -/
def after (p : Stored) (g : Graph) (x : EntityId) : Option Entry :=
  (g.entry x).orElse fun _ => p.toGraph.entry x

def isTombstone (g : Graph) (x : EntityId) : Bool := g.entry x == some .tombstone

def isRecord (g : Graph) (x : EntityId) : Bool := g.entry x == some .record

/-- Tombstones the ids `ids` holds. Their records keep their links. -/
def tombstoneAll (p : Stored) (ids : EntityId → Bool) : Stored :=
  { p with tombstones := fun x => p.tombstones x || ids x }

/-- What the writer's inserts pick: every list, and the entry point. -/
structure FoldChoice where
  links : Stored → EntityId → List EntityId
  entryPoint : Stored → Option EntityId

/-- Inserts the ids `ids` holds: each a record, a tombstone of it gone. Every list may change,
    and no other id's entry does. -/
def insertLive (c : FoldChoice) (p : Stored) (ids : EntityId → Bool) : Stored :=
  { records := fun x => if ids x then some (c.links p x) else (p.records x).map fun _ => c.links p x
    tombstones := fun x => if ids x then false else p.tombstones x
    entryPoint := c.entryPoint p }

-- RUST graph/src/index/falkordb/vector/fold.rs `VectorSearchGraph::fold` [CONDITIONAL] Fold.loops: loopsKeepMany (a prefix at once: `unfolded` reversed is `gs`, newest first), loopsKeep (one graph: #4319's FoldKeeps for the loops as they run), for any links, any open edits and any ids a newer graph decides, from P (hq); Fold.foldMany: foldManyKeeps (#4319's FoldManyKeeps as stated), and Fold.fold: foldKeeps (#4319's FoldKeeps as stated), over unbounded graphs; the sets that pick each id's newest entry in the prefix are not modelled, ht and hr state what they give, checked against the prefix's newest entry by a_fold_keeps_every_ids_newest_entry over random prefixes; nor are the sets that part the records a newer graph decides from the rest, recordStep's `decided`, whose writes as they are come first and change no list an insert reads; GraphWriter's rewriting (its open), insert and insert_as_is are Insert.lean's (their CONDITIONAL rows); VectorSearchGraph's edits are `Stored`'s; tested by a_fold_keeps_every_ids_newest_entry, a_fold_passes_over_what_a_newer_graph_of_the_same_commit_deleted, a_decided_record_keeps_the_links_p_has_for_it and entry_points_deleted_in_turn_leave_every_record_findable
def fold (c : FoldChoice) (p : Stored) (g : Graph) : Stored :=
  insertLive c (tombstoneAll p (isTombstone g)) (isRecord g)

theorem tombstoneAll_entry (p : Stored) (ids : EntityId → Bool) (x : EntityId) :
    (tombstoneAll p ids).toGraph.entry x = if ids x then some .tombstone else p.toGraph.entry x := by
  by_cases h : ids x <;> simp [tombstoneAll, Stored.toGraph, Stored.entry, h]

theorem insertLive_entry (c : FoldChoice) (p : Stored) (ids : EntityId → Bool) (x : EntityId) :
    (insertLive c p ids).toGraph.entry x = if ids x then some .record else p.toGraph.entry x := by
  by_cases h : ids x <;> cases hr : p.records x <;>
    simp [insertLive, Stored.toGraph, Stored.entry, h, hr]

/-- The fold gives every id g's entry, or else P's. -/
theorem fold_entry (c : FoldChoice) (p : Stored) (g : Graph) (x : EntityId) :
    (fold c p g).toGraph.entry x = after p g x := by
  simp only [fold, insertLive_entry, tombstoneAll_entry, isRecord, isTombstone, after]
  by_cases hr : g.entry x = some .record
  · simp [hr]
  by_cases ht : g.entry x = some .tombstone
  · simp [ht]
  have hn : g.entry x = none := by
    cases h : g.entry x with
    | none => rfl
    | some e => cases e <;> simp_all
  simp [hn]

/-- #4319's claim, whatever links the fold picks. -/
theorem foldKeeps (c : FoldChoice) : FoldKeeps (fun p g => (fold c (store p) g).toGraph) := by
  intro p g rest
  funext x
  simp only [newest, fold_entry, after, store_entry]
  cases g.entry x <;> rfl

/-- One step of the fold's record loop: `GraphWriter::insert` for an id no newer graph decides;
    for one it does, nothing if P's entry for it is a record, else `GraphWriter::insert_as_is`
    with the links P has for it. -/
def recordStep (c : Choice) (decided : EntityId → Bool) (p : Stored) (x : EntityId) : Stored :=
  if decided x then
    if p.toGraph.entry x = some .record then p else insertAsIs p x ((p.records x).getD [])
  else insert c p x

theorem recordStep_entry (c : Choice) (decided : EntityId → Bool) (p : Stored) (x y : EntityId) :
    (recordStep c decided p x).toGraph.entry y = if y = x then some .record else p.toGraph.entry y := by
  unfold recordStep
  split
  · split
    · split <;> simp_all
    · exact insertAsIs_entry p x y _
  · exact insert_entry c p x y

/-- A loop of `recordStep` over a list gives each id the entry `insertLive` does, whatever each
    step picks and whichever ids a newer graph decides. -/
theorem recordSteps_entry (c : Choice) (decided : EntityId → Bool) (ids : List EntityId)
    (p : Stored) (x : EntityId) :
    (ids.foldl (recordStep c decided) p).toGraph.entry x
      = if x ∈ ids then some .record else p.toGraph.entry x := by
  induction ids generalizing p with
  | nil => simp
  | cons id rest ih =>
    rw [List.foldl_cons, ih, recordStep_entry]
    by_cases hx : x ∈ rest <;> by_cases he : x = id <;> simp [hx, he]

/-- The Rust fold as it runs: a writer opened with g's tombstones, then a loop over g's live
    records. -/
def loops (c : Choice) (decided : EntityId → Bool) (edits : Stored → List Edit) (p : Stored)
    (tombstones records : List EntityId) : Stored :=
  records.foldl (recordStep c decided) (opened edits p tombstones)

/-- The two loops give every id g's entry, or else P's, as `fold` does. -/
theorem loops_entry (c : Choice) (decided : EntityId → Bool) (edits : Stored → List Edit)
    (p : Stored) (g : Graph)
    (tombstones records : List EntityId)
    (ht : ∀ x, x ∈ tombstones ↔ g.entry x = some .tombstone)
    (hr : ∀ x, x ∈ records ↔ g.entry x = some .record) (x : EntityId) :
    (loops c decided edits p tombstones records).toGraph.entry x = after p g x := by
  simp only [loops, recordSteps_entry, opened_entry, after, ht, hr]
  cases g.entry x with
  | none => simp
  | some e => cases e <;> simp

/-- #4319's claim for the loops, for any g whose tombstones and live records they run over. They
    start from `q`, which holds P's entries (`hq`); the open's edits of lists and the entry point,
    `GraphWriter::with`'s, are `opened`'s, and change no entry. -/
theorem loopsKeep (c : Choice) (decided : EntityId → Bool) (edits : Stored → List Edit)
    (p g : Graph) (q : Stored)
    (hq : ∀ x, q.toGraph.entry x = p.entry x) (rest : List Graph)
    (tombstones records : List EntityId)
    (ht : ∀ x, x ∈ tombstones ↔ g.entry x = some .tombstone)
    (hr : ∀ x, x ∈ records ↔ g.entry x = some .record) :
    newest ((loops c decided edits q tombstones records).toGraph :: rest)
      = newest (g :: p :: rest) := by
  funext x
  simp only [newest, loops_entry c decided edits q g tombstones records ht hr, after, hq]
  cases g.entry x <;> rfl

/-! ## A prefix of graphs at once

The Rust `fold` takes the oldest unfolded graphs, a prefix of the stack, with one writer. It reads
them as one graph, `combine`: each id's newest entry among them. Then it opens the writer with
that graph's tombstones and runs the loop over its live records. Folding the prefix is folding them one by one, oldest
first: `foldManyKeeps` and `loopsKeepMany`. -/

/-- The graphs `gs`, newest first, read as one: each id's newest entry among them. Their links
    are not read. -/
def combine (gs : List Graph) : Graph :=
  { entry := newest gs, links := fun _ => [], entryPoint := none }

theorem newest_append (gs : List Graph) (s : Stack) (x : EntityId) :
    newest (gs ++ s) x = (newest gs x).orElse fun _ => newest s x := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.cons_append, newest, ih]
    cases g.entry x <;> rfl

def foldMany (c : FoldChoice) (p : Stored) (gs : List Graph) : Stored := fold c p (combine gs)

/-- #4319's claim for a prefix, whatever links the fold picks. -/
theorem foldManyKeeps (c : FoldChoice) :
    FoldManyKeeps (fun p gs => (foldMany c (store p) gs).toGraph) := by
  intro p gs rest
  funext x
  rw [newest_append]
  simp only [foldMany, newest, fold_entry, after, store_entry, combine]
  cases newest gs x <;> rfl

/-- The same for the loops as they run, over the prefix's combined tombstones and live records,
    from a `q` that holds P's entries (`hq`, as in `loopsKeep`). -/
theorem loopsKeepMany (c : Choice) (decided : EntityId → Bool) (edits : Stored → List Edit)
    (p : Graph) (q : Stored)
    (hq : ∀ x, q.toGraph.entry x = p.entry x) (gs rest : List Graph)
    (tombstones records : List EntityId)
    (ht : ∀ x, x ∈ tombstones ↔ newest gs x = some .tombstone)
    (hr : ∀ x, x ∈ records ↔ newest gs x = some .record) :
    newest ((loops c decided edits q tombstones records).toGraph :: rest)
      = newest (gs ++ p :: rest) := by
  funext x
  rw [newest_append]
  simp only [newest, loops_entry c decided edits q (combine gs) tombstones records ht hr, after, hq,
    combine]
  cases newest gs x <;> rfl

/-! ## The seal rule -/

inductive Seal where
  | mergerFree
  | full
  | idle
deriving DecidableEq

/-- `mergerFree`: no merge running and no sealed P waiting. The time is in nanoseconds. -/
-- RUST graph/src/index/falkordb/vector/fold.rs `SealInputs::seal` [PROVEN] Fold.sealRule: seal_iff (sealed exactly when P holds an entry and a trigger holds), seal_building, seal_trigger, seal_idle_waits (the idle trigger waits for a free merger); in Nat, `open * 50` cannot overflow, and the Rust's saturating_mul gives the same comparison; tested by each_seal_trigger_fires_at_its_boundary
def sealRule (opened main : Nat) (mergerFree building : Bool) (idle : Nat) : Option Seal :=
  if building || opened == 0 then none
  else if mergerFree && 4096 ≤ opened && main ≤ opened * 50 then some .mergerFree
  else if 50000 ≤ opened then some .full
  else if mergerFree && 1000000000 ≤ idle then some .idle
  else none

/-- Never while the index builds. -/
theorem seal_building (opened main idle : Nat) (mergerFree : Bool) :
    sealRule opened main mergerFree true idle = none := by
  simp [sealRule]

/-- P is sealed exactly when it holds an entry and one trigger holds: the merger is free (no merge
    running and no sealed P waiting) and P holds at least max(2% of main, 4,096); P holds 50,000; or
    the merger is free and 1 s passed with no new input. -/
theorem seal_iff (opened main idle : Nat) (mergerFree : Bool) :
    (sealRule opened main mergerFree false idle).isSome ↔ opened ≠ 0 ∧
      ((mergerFree ∧ 4096 ≤ opened ∧ main ≤ opened * 50) ∨ 50000 ≤ opened ∨
        (mergerFree ∧ 1000000000 ≤ idle)) := by
  unfold sealRule
  by_cases h0 : opened = 0
  · simp [h0]
  by_cases ha : mergerFree = true ∧ 4096 ≤ opened ∧ main ≤ opened * 50
  · obtain ⟨hm, hl, hr⟩ := ha
    simp [h0, hm, hl, hr]
  · have hb : (mergerFree && decide (4096 ≤ opened) && decide (main ≤ opened * 50)) = false := by
      cases mergerFree <;> simp_all
    by_cases hf : 50000 ≤ opened
    · simp [h0, hb, hf]
    · rw [hb]
      by_cases hi : mergerFree = true ∧ 1000000000 ≤ idle
      · obtain ⟨hm, hi⟩ := hi
        simp [h0, hf, hm, hi]
      · have hc : (mergerFree && decide (1000000000 ≤ idle)) = false := by
          cases mergerFree <;> simp_all
        simp only [hc]
        simp [h0, hf, hi, ha]

/-- While a sealed P waits for the merger, P is not sealed for being idle, however long: only by size. -/
theorem seal_idle_waits (opened main idle : Nat) (h : opened < 50000) :
    sealRule opened main false false idle = none := by
  simp [sealRule, Nat.not_le.2 h]

/-- Which trigger: the merger's first, then 50,000, then the time. -/
theorem seal_trigger (opened main idle : Nat) (mergerFree : Bool) (h : opened ≠ 0) :
    sealRule opened main mergerFree false idle =
      if mergerFree ∧ 4096 ≤ opened ∧ main ≤ opened * 50 then some .mergerFree
      else if 50000 ≤ opened then some .full
      else if mergerFree ∧ 1000000000 ≤ idle then some .idle
      else none := by
  simp [sealRule, h, Bool.and_assoc]

end VectorIndex.Fold
