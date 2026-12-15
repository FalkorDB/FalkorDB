/-
# Scan selection and hop ordering: `select_scan_node`, `reorder_labels`, label-primary reorder

Semantics used: a row is an assignment `σ : Nat → Nat` of node/edge ids to variables, and a
`CondTraverse` hop, a label check and a `Filter` are each a *test* on the finished row
(generate-and-test). Under that reading a chain of hops is the conjunction of its hop
predicates, so what the pass must preserve is: the same hops (up to orientation) and the
same filters, all applied somewhere. Expansion order (which operator *binds* a variable)
only affects cost — it is the modelling gap stated in `OptimizerScan.lean`.

| here | there |
| --- | --- |
| `Hop`, `Hop.holds`         | `IR::CondTraverse { relationship, transposed, .. }` and `CondTraverseOp` reading the relation matrix, or its transpose when `transposed` (`runtime/ops/cond_traverse.rs`) |
| `Hop.swap`                 | `swap_relationship(rel, rel.to, rel.from)` + `transposed = true`, `select_scan_node.rs` |
| `pick`, `order`            | the greedy hop ordering loop, `select_scan_node.rs` |
| `hasAll`                   | label conjunction checked by `NodeByLabelScan` / `get_nodes(labels)` |
| `reorderLabels`            | `reorder_labels` (stable sort by schema id), `optimizer/reorder_labels.rs` |
| `withPrimary`              | `IndexSubject::with_primary_label`, `utilize_index.rs` |
| `placeFilters`             | re-attachment of inter-CT filters "as soon as their inputs are bound", `select_scan_node.rs` |
-/
namespace OptimizerScan.ScanOrder

/-- A hop `(src)-[e:rel]->(dst)` evaluated on a row; `transposed` reads the relation backwards. -/
structure Hop where
  src : Nat
  dst : Nat
  edge : Nat
  rel : Nat
  transposed : Bool
  deriving DecidableEq, Repr

/-- The relationship store: `E r a b e` iff edge `e` of type `r` goes from `a` to `b`. -/
abbrev Store := Nat → Nat → Nat → Nat → Bool

/-- `CondTraverseOp`: storage direction `from → to`, or the transposed matrix. -/
def Hop.holds (E : Store) (σ : Nat → Nat) (h : Hop) : Bool :=
  if h.transposed then E h.rel (σ h.dst) (σ h.src) (σ h.edge)
  else E h.rel (σ h.src) (σ h.dst) (σ h.edge)

/-- `swap_relationship` + flipping `transposed` (`select_scan_node.rs`). -/
def Hop.swap (h : Hop) : Hop :=
  { h with src := h.dst, dst := h.src, transposed := !h.transposed }

-- RUST graph/src/planner/optimizer/select_scan_node.rs `swap_relationship` [PROVEN] ScanOrder.swap_holds, swap_swap
/-- **PROVEN**: swapping a hop's endpoints and flipping `transposed` tests the same edge. -/
theorem swap_holds (E : Store) (σ : Nat → Nat) (h : Hop) : h.swap.holds E σ = h.holds E σ := by
  cases h with
  | mk s d e r t => cases t <;> simp [Hop.swap, Hop.holds]

theorem swap_swap (h : Hop) : h.swap.swap = h := by
  cases h; simp [Hop.swap]

/-- A chain of hops and filters, run as tests in order. -/
inductive Op
  | hop (h : Hop)
  | filter (p : (Nat → Nat) → Bool)

def Op.holds (E : Store) (σ : Nat → Nat) : Op → Bool
  | .hop h => h.holds E σ
  | .filter p => p σ

def run (E : Store) (ops : List Op) (rows : List (Nat → Nat)) : List (Nat → Nat) :=
  rows.filter (fun σ => ops.all (Op.holds E σ))

/-- **PROVEN** (reordering is sound): running any permutation of the same operators selects
the same rows, in the same order. -/
theorem run_perm (E : Store) (ops ops' : List Op) (hp : ops.Perm ops') (rows : List (Nat → Nat)) :
    run E ops rows = run E ops' rows := by
  unfold run
  congr 1
  funext σ
  exact List.Perm.all_eq hp

/-- **PROVEN**: sequencing = conjunction — running `ops₁` then `ops₂` is running `ops₁ ++ ops₂`,
so a filter placed right after the hop that binds its inputs selects what it would at the end. -/
theorem run_append (E : Store) (a b : List Op) (rows : List (Nat → Nat)) :
    run E b (run E a rows) = run E (a ++ b) rows := by
  simp only [run, List.filter_filter, List.all_append]
  congr 1; funext σ; exact Bool.and_comm _ _

/-! ### The greedy ordering (`select_scan_node.rs`) -/

/-- Pick the first pending hop with an already-bound endpoint (the Rust loop picks the
best-scoring such hop; which one is chosen does not matter for soundness, so the model
takes the first; the scoring is MODELLED only as "some admissible hop"). -/
def pick (bound : List Nat) : List Hop → Option (Hop × List Hop)
  | [] => none
  | h :: hs =>
    if h.src ∈ bound ∨ h.dst ∈ bound then some (h, hs)
    else match pick bound hs with
      | some (h', rest) => some (h', h :: rest)
      | none => none

/-- Orient the picked hop to start from its bound endpoint (`select_scan_node.rs`). -/
def orient (bound : List Nat) (h : Hop) : Hop :=
  if h.src ∈ bound then h else h.swap

/-- The ordering loop with fuel = number of hops; `none` is `orderable = false`
(the rewrite is abandoned and the plan left alone). -/
def order : Nat → List Nat → List Hop → Option (List Hop)
  | _, _, [] => some []
  | 0, _, _ :: _ => none
  | fuel + 1, bound, hs@(_ :: _) =>
    match pick bound hs with
    | none => none
    | some (h, rest) =>
      let h' := orient bound h
      match order fuel (h'.dst :: h'.edge :: bound) rest with
      | none => none
      | some tail => some (h' :: tail)

theorem pick_perm (bound : List Nat) :
    ∀ hs h rest, pick bound hs = some (h, rest) → hs.Perm (h :: rest)
  | [], _, _, hp => by simp [pick] at hp
  | x :: xs, h, rest, hp => by
    simp only [pick] at hp
    split at hp
    · simp at hp; obtain ⟨rfl, rfl⟩ := hp; exact List.Perm.refl _
    · split at hp
      · next h' rest' heq =>
        simp at hp; obtain ⟨rfl, rfl⟩ := hp
        have := pick_perm bound xs h' rest' heq
        exact (List.Perm.cons x this).trans (List.Perm.swap h' x rest')
      · simp at hp

/-- Undo orientation: every ordered hop is the original or its swap. -/
def canon (h : Hop) : Hop := if h.transposed then h.swap else h

theorem holds_orient (E : Store) (σ : Nat → Nat) (bound : List Nat) (h : Hop) :
    (orient bound h).holds E σ = h.holds E σ := by
  unfold orient; split
  · rfl
  · exact swap_holds E σ h

-- RUST graph/src/planner/optimizer/select_scan_node.rs `Optimizer::select_scan_node` [PROVEN] ScanOrder.order_sound, ScanTree.startKeyLt/equality_beats_late (start-point key, #3821 equality tie-break), order_length, pick_perm, run_perm, place_wellScoped, initialBound_wellScoped, initialBound_keeps_row, runScoped_wellScoped, salvage_wellScoped, Salvage.salvaged_wellScoped/premise_of_spine (sound only with an honest initial_bound, and only when the salvaged filters read bound variables); FIXED by #3523 (lines 1070-1075: best_node seeded only when no outer child is kept; initialBound_wellScoped, initialBound_keeps_row); CONFIRMED BUG #2972, open fix PR #3099 (Salvage.premise_fails, salvage_loses_row): a planner scan with an Unwind child is pruned whole (is_planner_scan_subtree:377, argument_leaf_of:338 keeps only an Argument) while its Filter reading the Unwind variable is salvaged: WITH 1 AS k MATCH (b:B) WHERE b.v = k MATCH (b)-[:H]->(c:C) Rust 0, C 1; #2981 no-swap leaf (lines 1402-1477): filters of a pruned scan for another node go above the traverse (filters_above): Salvage.leafSteps, leafSteps_same, leafSteps_other_wellScoped, Leaf2981.fixed2981_filter_above_hop; #3594 transparent outer child moved beneath the new scan (lines 1005-1057, seed 1198-1224): ScanOrder.initialBoundOuter, initialBoundOuter_none, outerSeed_transparent_no_chain, initialBoundOuter_wellScoped; the no-swap leaf salvages only from a planner scan (line 1564, 17547791c): Salvage.leafSteps3594, leafSteps3594_planner, leafSteps3594_transparent_wellScoped, transparent_filters_once
/-- **PROVEN** (hop ordering is sound): whatever order and orientation the greedy loop
produces, the ordered chain tests exactly the conjunction of the original hops. -/
theorem order_sound (E : Store) (σ : Nat → Nat) :
    ∀ fuel bound hs out, order fuel bound hs = some out →
      out.all (Hop.holds E σ) = hs.all (Hop.holds E σ)
  | _, _, [], out, h => by
    cases ‹Nat› <;> simp [order] at h <;> subst h <;> rfl
  | 0, _, _ :: _, _, h => by simp [order] at h
  | fuel + 1, bound, x :: xs, out, h => by
    simp only [order] at h
    split at h
    · simp at h
    · next hp rest hpk =>
      split at h
      · simp at h
      · next tail ht =>
        simp at h; subst h
        have ih := order_sound E σ fuel _ rest tail ht
        have hperm := pick_perm bound (x :: xs) hp rest hpk
        rw [List.all_cons, ih, holds_orient, ← List.all_cons]
        exact (List.Perm.all_eq hperm).symm

/-- **PROVEN**: the ordered chain has as many hops as the pattern — nothing dropped or
duplicated (`ordered.len() == hop_count`). -/
theorem order_length : ∀ fuel bound hs out, order fuel bound hs = some out → out.length = hs.length
  | _, _, [], out, h => by
    cases ‹Nat› <;> simp [order] at h <;> subst h <;> rfl
  | 0, _, _ :: _, _, h => by simp [order] at h
  | fuel + 1, bound, x :: xs, out, h => by
    simp only [order] at h
    split at h
    · simp at h
    · next hp rest hpk =>
      split at h
      · simp at h
      · next tail ht =>
        simp at h; subst h
        have := order_length fuel _ rest tail ht
        have hperm := pick_perm bound (x :: xs) hp rest hpk
        have hl := hperm.length_eq
        simp at hl
        simp [this, hl]

/-- A pattern `(a)-[e0]->(b)-[e1]->(c)` ordered from `c` (the chain reversal of the header
diagram of `select_scan_node.rs`): both hops come out transposed. -/
example :
    order 2 [2] [⟨0, 1, 10, 0, false⟩, ⟨1, 2, 11, 0, false⟩] =
      some [⟨2, 1, 11, 0, true⟩, ⟨1, 0, 10, 0, true⟩] := by decide

/-- A hop with no bound endpoint cannot be placed: the rewrite is abandoned. -/
example : order 1 [7] [⟨0, 1, 10, 0, false⟩] = none := by decide

/-! ### Labels -/

def hasAll (ls : List Nat) (labels : List Nat) : Bool := ls.all (· ∈ labels)

/-- **PROVEN**: the label check is order-insensitive, so `reorder_labels`' stable sort by schema
id cannot change which nodes a `NodeByLabelScan` yields. -/
theorem hasAll_perm (ls ls' labels : List Nat) (hp : ls.Perm ls') :
    hasAll ls labels = hasAll ls' labels := List.Perm.all_eq hp

/-- Insertion sort by key, stable (`sort_by_key`, `reorder_labels.rs`): an element goes before the
first one whose key is at least its own, so equal keys keep their input order. -/
def insertBy (key : Nat → Nat) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if key x ≤ key y then x :: y :: ys else y :: insertBy key x ys

def sortBy (key : Nat → Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => insertBy key x (sortBy key xs)

theorem insertBy_perm (key : Nat → Nat) (x : Nat) : ∀ ys, (insertBy key x ys).Perm (x :: ys)
  | [] => List.Perm.refl _
  | y :: ys => by
    simp only [insertBy]; split
    · exact List.Perm.refl _
    · exact ((insertBy_perm key x ys).cons y).trans (List.Perm.swap x y ys)

theorem sortBy_perm (key : Nat → Nat) : ∀ xs, (sortBy key xs).Perm xs
  | [] => List.Perm.refl _
  | x :: xs => (insertBy_perm key x _).trans ((sortBy_perm key xs).cons x)

/-- `reorder_labels` as a function on one scan's label list. -/
def reorderLabels (key : Nat → Nat) (ls : List Nat) : List Nat := sortBy key ls

/-- Ties keep the input order: labels the schema has not registered (all one key) stay as
written, `MATCH (n:L0:L1)` is `[L0, L1]`. -/
theorem reorderLabels_ties : reorderLabels (fun _ => 99) [0, 1] = [0, 1] := by decide

/-- Registered labels come first by schema id and the unregistered ones follow in input order
(`MATCH (n:C:B:Z:A)` with `Z` registered: `Z` then `C B A`). -/
theorem reorderLabels_mixed :
    reorderLabels (fun l => if l = 25 then 0 else 99) [2, 1, 25, 0] = [25, 2, 1, 0] := by decide

-- RUST graph/src/planner/optimizer/reorder_labels.rs `Optimizer::reorder_labels` [PROVEN] ScanOrder.reorderLabels_sound, sortBy_perm; reorderLabels_ties, reorderLabels_mixed (stable: equal keys keep input order, unregistered labels last in input order)
/-- **PROVEN** (`reorder_labels` is sound). -/
theorem reorderLabels_sound (key : Nat → Nat) (ls labels : List Nat) :
    hasAll (reorderLabels key ls) labels = hasAll ls labels :=
  hasAll_perm _ _ _ (sortBy_perm key ls)

/-- `with_primary_label`: `label` first, then the others in order, without `label`. -/
def withPrimary (label : Nat) (ls : List Nat) : List Nat := label :: ls.filter (· != label)

-- RUST graph/src/planner/optimizer/utilize_index.rs `IndexSubject::with_primary_label` [PROVEN] (edge impl of IndexSubject) ScanOrder.withPrimary_sound (same list operation; edge has exactly one type)
-- RUST graph/src/planner/optimizer/utilize_index.rs `<Arc<QueryNode<ArcStr, Variable>> as IndexSubject>::with_primary_label` [PROVEN] (edge impl of IndexSubject) ScanOrder.withPrimary_sound (same list operation; edge has exactly one type)
-- RUST graph/src/planner/optimizer/utilize_index.rs `<Arc<QueryRelationship<ArcStr, ArcStr, Variable>> as IndexSubject>::with_primary_label` [PROVEN] (edge impl of IndexSubject) ScanOrder.withPrimary_sound (same list operation; edge has exactly one type)
-- RUST graph/src/planner/optimizer/utilize_index.rs `reorder_subject_labels` [PROVEN] ScanOrder.withPrimary_sound
/-- **PROVEN**: moving the indexed label first keeps the label set — provided the label is one
of the pattern's labels, which `find` over `all_labels()` guarantees. -/
theorem withPrimary_sound (label : Nat) (ls labels : List Nat) (h : label ∈ ls) :
    hasAll (withPrimary label ls) labels = hasAll ls labels := by
  unfold hasAll withPrimary
  rw [Bool.eq_iff_iff]
  simp only [List.all_cons, Bool.and_eq_true, List.all_eq_true, List.mem_filter, bne_iff_ne,
    decide_eq_true_eq]
  constructor
  · rintro ⟨hl, hr⟩ x hx
    by_cases hxl : x = label
    · subst hxl; exact hl
    · exact hr x ⟨hx, hxl⟩
  · intro hall
    exact ⟨hall label h, fun x hx => hall x hx.1⟩

/-- `NodeByIndexScanOp` checks the primary label through the index and the rest
(`labels.skip(1)`) explicitly: together that is the full label set. -/
theorem primary_split (label : Nat) (ls labels : List Nat) (h : label ∈ ls) :
    (decide (label ∈ labels) && hasAll (ls.filter (· != label)) labels) = hasAll ls labels := by
  have := withPrimary_sound label ls labels h
  simpa [hasAll, withPrimary] using this


/-! ### Binding-aware semantics and filter placement (`select_scan_node.rs`)

Generate-and-test hides one thing: a `Filter` evaluated before its variable is bound reads
Null and drops the row. `runScoped` is the sequential semantics with a bound set `B`: a hop
binds its endpoints and edge, a filter passes only if every variable it reads is bound. -/

inductive Step
  | hop (h : Hop)
  | filt (vs : List Nat) (p : (Nat → Nat) → Bool)

def runScoped (E : Store) (σ : Nat → Nat) : List Nat → List Step → Bool
  | _, [] => true
  | B, .hop h :: rest => h.holds E σ && runScoped E σ (h.src :: h.dst :: h.edge :: B) rest
  | B, .filt vs p :: rest => (vs.all (· ∈ B) && p σ) && runScoped E σ B rest

/-- Every filter reads only variables bound before it. -/
def wellScoped : List Nat → List Step → Prop
  | _, [] => True
  | B, .hop h :: rest => wellScoped (h.src :: h.dst :: h.edge :: B) rest
  | B, .filt vs _ :: rest => (∀ v ∈ vs, v ∈ B) ∧ wellScoped B rest

def fullHolds (E : Store) (σ : Nat → Nat) : Step → Bool
  | .hop h => h.holds E σ
  | .filt _ p => p σ

/-- **PROVEN**: on a well-scoped chain the sequential (binding-aware) run agrees with
generate-and-test, so `order_sound`/`run_perm` carry over. -/
theorem runScoped_wellScoped (E : Store) (σ : Nat → Nat) :
    ∀ B steps, wellScoped B steps → runScoped E σ B steps = steps.all (fullHolds E σ)
  | _, [], _ => rfl
  | B, .hop h :: rest, hw => by
    simp only [runScoped, List.all_cons, fullHolds]
    rw [runScoped_wellScoped E σ _ rest hw]
  | B, .filt vs p :: rest, ⟨hv, hw⟩ => by
    simp only [runScoped, List.all_cons, fullHolds]
    have : vs.all (· ∈ B) = true := List.all_eq_true.mpr (fun v h => by simpa using hv v h)
    rw [this, runScoped_wellScoped E σ B rest hw, Bool.true_and]

/-- Filter placement after each hop (`select_scan_node.rs`): emit the hop, add its
destination and edge to `placed`, then emit every pending filter whose variables are all in
`placed`. Returns the steps and the filters left over (non-empty ⇒ rewrite abandoned). -/
def place : List Nat → List Hop → List (List Nat × ((Nat → Nat) → Bool)) →
    List Step × List (List Nat × ((Nat → Nat) → Bool))
  | _, [], fs => ([], fs)
  | placed, h :: hs, fs =>
    let placed' := h.dst :: h.edge :: placed
    let now := fs.filter (fun f => f.1.all (· ∈ placed'))
    let later := fs.filter (fun f => !f.1.all (· ∈ placed'))
    let (rest, left) := place placed' hs later
    (.hop h :: now.map (fun f => .filt f.1 f.2) ++ rest, left)

theorem wellScoped_filts (B : List Nat) (fs : List (List Nat × ((Nat → Nat) → Bool)))
    (hf : ∀ f ∈ fs, ∀ v ∈ f.1, v ∈ B) (rest : List Step) (hr : wellScoped B rest) :
    wellScoped B (fs.map (fun f => Step.filt f.1 f.2) ++ rest) := by
  induction fs with
  | nil => simpa using hr
  | cons f fs ih =>
    simp only [List.map_cons, List.cons_append, wellScoped]
    exact ⟨hf f (by simp), ih (fun g hg => hf g (by simp [hg]))⟩

/-- **PROVEN** (placement is sound *if the initial bound set is honest*): when every
variable in `placed` is really bound by the operators below (`placed ⊆ B`), the emitted
chain is well-scoped. -/
theorem place_wellScoped : ∀ (placed B : List Nat) (hs : List Hop) fs,
    (∀ v ∈ placed, v ∈ B) → wellScoped B (place placed hs fs).1
  | _, _, [], _, _ => trivial
  | placed, B, h :: hs, fs, hpl => by
    simp only [place]
    apply wellScoped_filts
    · intro f hf v hv
      have := (List.mem_filter.mp hf).2
      have hv' := List.all_eq_true.mp this v hv
      simp only [decide_eq_true_eq, List.mem_cons] at hv'
      simp only [List.mem_cons]
      rcases hv' with h1 | h1 | h1
      · exact Or.inr (Or.inl h1)
      · exact Or.inr (Or.inr (Or.inl h1))
      · exact Or.inr (Or.inr (Or.inr (hpl v h1)))
    · apply place_wellScoped
      intro v hv
      simp only [List.mem_cons] at hv ⊢
      rcases hv with h1 | h1 | h1
      · exact Or.inr (Or.inl h1)
      · exact Or.inr (Or.inr (Or.inl h1))
      · exact Or.inr (Or.inr (Or.inr (hpl v h1)))

/-! #### Salvaged filters: re-attached above the re-ordered hops

When `select_scan_node` discards a planner scan subtree, `filters_of` takes the `Filter`s off its
spine (`select_scan_node.rs`). On a swap they go back *above* the re-ordered
chain or above the reversed CondTraverse, never inside the new scan
(their variable is the old scan endpoint, which the hops now bind). At the top of the chain every
variable the hops bind is bound, so the result is well-scoped, and by `run_append` the filters
are applied exactly as before (generate-and-test is a conjunction) — *provided* they read only
variables the chain binds, which `Salvage.lean` shows false for a pruned scan that carried an
`Unwind` (one concrete tree). -/

/-- The variables bound after running a chain from bound set `B`. -/
def boundAfter : List Nat → List Step → List Nat
  | B, [] => B
  | B, .hop h :: rest => boundAfter (h.src :: h.dst :: h.edge :: B) rest
  | B, .filt _ _ :: rest => boundAfter B rest

/-- **PROVEN**: appending filters above a well-scoped chain keeps it well-scoped when the filters
    read only variables the chain (or what is below it) binds.
    The statement is unchanged. Whether Rust's salvaged filters meet the premise `hf` is taken up in
    `Salvage.lean`, which models `filters_of`'s output with the variables each filter reads:
    `premise_of_spine` gives a sufficient condition under which it holds (it is not decided there), and
    `premise_fails` / `salvage_loses_row` refute it for one concrete tree, `Filter → NodeByLabelScan → Unwind`
    (the `Unwind` is pruned with the scan, `prune`); the refutation is that single case, not every planner scan
    with a non-`Argument` child. -/
theorem salvage_wellScoped : ∀ (B : List Nat) (steps : List Step), wellScoped B steps →
    ∀ (fs : List (List Nat × ((Nat → Nat) → Bool))), (∀ f ∈ fs, ∀ v ∈ f.1, v ∈ boundAfter B steps) →
    wellScoped B (steps ++ fs.map (fun f => Step.filt f.1 f.2))
  | B, [], _, fs, hf => by
    simpa using wellScoped_filts B fs hf [] trivial
  | B, .hop h :: rest, hw, fs, hf => by
    simp only [List.cons_append, wellScoped]
    exact salvage_wellScoped _ rest hw fs hf
  | B, .filt vs p :: rest, ⟨hv, hw⟩, fs, hf => by
    simp only [List.cons_append, wellScoped]
    exact ⟨hv, salvage_wellScoped B rest hw fs hf⟩

/-- **PROVEN**: the hops bind their endpoints, so a salvaged filter over any hop endpoint is placeable. -/
theorem boundAfter_hop : ∀ (B : List Nat) (steps : List Step) (h : Hop), Step.hop h ∈ steps →
    h.src ∈ boundAfter B steps ∧ h.dst ∈ boundAfter B steps
  | B, [], h, hm => by simp at hm
  | B, .hop h' :: rest, h, hm => by
    simp only [boundAfter]
    rcases List.mem_cons.1 hm with he | hm
    · cases he
      have mono : ∀ (B' : List Nat) (st : List Step) v, v ∈ B' → v ∈ boundAfter B' st := by
        intro B' st
        induction st generalizing B' with
        | nil => intro v hv; exact hv
        | cons s st ih =>
          intro v hv
          cases s with
          | hop h2 => exact ih _ v (by simp [hv])
          | filt _ _ => exact ih B' v hv
      exact ⟨mono _ rest _ (by simp), mono _ rest _ (by simp)⟩
    · exact boundAfter_hop _ rest h hm
  | B, .filt _ _ :: rest, h, hm => by
    simp only [boundAfter]
    rcases List.mem_cons.1 hm with he | hm
    · cases he
    · exact boundAfter_hop B rest h hm

/-! #### The seed bound set `initial_bound` (`select_scan_node.rs`)

`best_node` is bound only by the scan built for it (`make_scan_subtree`, used only when
`existing_child` is `None`, line 1198). The seed is `{best_node}` without a kept
child and exactly the kept child's variables (`collect_subtree_variables`) with one. -/

/-- `initial_bound`: `child = some vs` is a kept child binding `vs`. -/
def initialBound (best : Nat) : Option (List Nat) → List Nat
  | none => [best]
  | some vs => vs

/-- **PROVEN** (#3523): the seed is honest — when the operators below the first hop bind the
kept child's variables, or (no kept child) the new scan binds `best`, every filter placement
from `initialBound` is well-scoped. -/
theorem initialBound_wellScoped (best : Nat) (child : Option (List Nat)) (B : List Nat)
    (hchild : ∀ vs, child = some vs → ∀ v ∈ vs, v ∈ B)
    (hbest : child = none → best ∈ B) (hs : List Hop) fs :
    wellScoped B (place (initialBound best child) hs fs).1 := by
  apply place_wellScoped
  cases child with
  | none => intro v hv; simp [initialBound] at hv; subst hv; exact hbest rfl
  | some vs => intro v hv; exact hchild vs rfl v hv

/-! #### The outer subtree beneath the new scan (`select_scan_node.rs`)

When the new scan carries `preserved_argument` (an `Argument` leaf, or a whole outer
`Unwind`/`Project` subtree that binds none of the chain's variables), the seed also takes the ids
that subtree binds (`collect_subtree_variables` plus every operator's `collect_output_aliases`),
less, when the subtree is a transparent row source, every id of the chain's relationships and
endpoints (an id it shares with one is a variable it dropped). -/

/-- The ids the outer subtree adds to the seed: `outer` less `chain` when `transparent`. -/
def outerSeed (outer chain : List Nat) (transparent : Bool) : List Nat :=
  if transparent then outer.filter (fun v => v ∉ chain) else outer

/-- `initial_bound` since #3594: the #3523 seed plus, when an outer subtree is preserved beneath
the new scan, `outerSeed` of its ids. -/
def initialBoundOuter (best : Nat) (child : Option (List Nat)) (preserved : Option (List Nat))
    (chain : List Nat) (transparent : Bool) : List Nat :=
  initialBound best child ++ (preserved.map (fun o => outerSeed o chain transparent)).getD []

/-- **PROVEN** (#3594): with nothing preserved beneath the new scan the seed is the #3523 one. -/
theorem initialBoundOuter_none (best : Nat) (child : Option (List Nat)) (chain : List Nat) (t : Bool) :
    initialBoundOuter best child none chain t = initialBound best child := by
  simp [initialBoundOuter]

/-- **PROVEN** (#3594): a transparent outer subtree never seeds a chain id, so the hop ordering
cannot start from a chain variable the outer rows do not carry. -/
theorem outerSeed_transparent_no_chain (outer chain : List Nat) (v : Nat)
    (hv : v ∈ outerSeed outer chain true) : v ∉ chain := by
  simp only [outerSeed, ite_true, List.mem_filter, decide_eq_true_eq] at hv
  exact hv.2

/-- **PROVEN** (#3594): the extended seed is honest as before — when the kept child (or the new
scan for `best`) binds the #3523 seed, and the subtree preserved beneath the scan binds the ids it
seeds, every filter placement from `initialBoundOuter` is well-scoped. -/
theorem initialBoundOuter_wellScoped (best : Nat) (child preserved : Option (List Nat))
    (chain : List Nat) (t : Bool) (B : List Nat)
    (hchild : ∀ vs, child = some vs → ∀ v ∈ vs, v ∈ B)
    (hbest : child = none → best ∈ B)
    (houter : ∀ o, preserved = some o → ∀ v ∈ outerSeed o chain t, v ∈ B) (hs : List Hop) fs :
    wellScoped B (place (initialBoundOuter best child preserved chain t) hs fs).1 := by
  apply place_wellScoped
  intro v hv
  simp only [initialBoundOuter, List.mem_append] at hv
  rcases hv with hv | hv
  · cases child with
    | none => simp [initialBound] at hv; subst hv; exact hbest rfl
    | some vs => exact hchild vs rfl v hv
  · cases preserved with
    | none => simp at hv
    | some o => exact houter o rfl v (by simpa using hv)

/-! #### Counterexample: the dishonest initial bound set

A seed holding `best_node.alias.id` *and* the variables of an existing (outer-context) child is
dishonest: when that child is kept, no scan for
`best_node` is built (`subtree = existing_child.clone().unwrap_or_else(..)`, line 1198), so
`best_node` is not bound, yet its inline-attribute Filter is placed as soon as the first hop
runs. Query (C returns 1):
`MATCH (b:A) WITH b LIMIT 1 MATCH (b)<-[]-(d)-[:R]->(c {v:1})-[:R]->(z) RETURN count(*)`.
Variables: b=0, d=1, c=2, z=3, edges 10, 11, 12. -/

def exHops : List Hop := [⟨0, 1, 10, 0, true⟩, ⟨1, 2, 11, 0, false⟩, ⟨2, 3, 12, 0, false⟩]
/-- The one edge set: d→b, d→c, c→z (node ids = variable ids here). -/
def exE : Store := fun _ a b e =>
  (a == 1 && b == 0 && e == 10) || (a == 1 && b == 2 && e == 11) || (a == 2 && b == 3 && e == 12)
def exσ : Nat → Nat := id
/-- `c.v = 1` holds for the only match. -/
def exFilter : List Nat × ((Nat → Nat) → Bool) := ([2], fun _ => true)

/-- Honest seed `[b]` (what the Limit child binds): the filter lands after `d→c`, the run
finds the row. -/
example : runScoped exE exσ [0] (place [0] exHops [exFilter]).1 = true := by decide
/-- **PROVEN** (#3523): the seed for the kept `Limit` child (binding `b`) is `[b]`, so the pass
now finds the row of the former counterexample. -/
theorem initialBound_keeps_row :
    initialBound 2 (some [0]) = [0] ∧
    runScoped exE exσ [0] (place (initialBound 2 (some [0])) exHops [exFilter]).1 = true := by
  decide

end OptimizerScan.ScanOrder
