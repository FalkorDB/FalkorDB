import FalkorEffectsEmitApply.Basic

/-!
# The emitter: `gather_rows`, the record stream, and the gate in front of it

Models `graph/src/effects/v3/emit.rs` (`for_each_record` and its digests) and
the gate that decides whether it runs at all (`runtime/ops/commit.rs`,
`Pending::effects_count` at `runtime/pending.rs`).
-/

namespace FalkorEA

/-! ## Attribute lookup and `gather_rows` (`emit.rs`) -/

/-- The value an entity holds for attribute `a`, or `Null` (a pad). -/
def lookupAttr : List (Nat × Val) → Nat → Val
  | [],           _ => .null
  | (k, v) :: as, a => if k = a then v else lookupAttr as a

/-- `gather_rows`' inner loop, as written: `j` walks `pairs` forward while
    `pairs[j].0 < attr_id`; a hit pushes the value and advances `j`, a miss
    pushes `Null` and leaves `j` where it is. `ps` is `pairs[j..]`. -/
def mergeRow : List Nat → List (Nat × Val) → List Val
  | [],      _  => []
  | a :: as, ps =>
    match ps.dropWhile (fun p => decide (p.1 < a)) with
    | (k, v) :: rest => if k = a then v :: mergeRow as rest
                        else .null :: mergeRow as ((k, v) :: rest)
    | []             => .null :: mergeRow as []

/-- `gather_rows` for one id: absent from the map → a row of pads. -/
def gatherOne (attrIds : List Nat) (pairs : Option (List (Nat × Val))) : List Val :=
  match pairs with
  | none    => attrIds.map (fun _ => Val.null)
  | some ps => mergeRow attrIds ps

def gatherRows (attrIds : List Nat) (look : Nat → Option (List (Nat × Val)))
    (ids : List Nat) : List Val :=
  ids.flatMap (fun i => gatherOne attrIds (look i))

theorem lookupAttr_dropWhile (a b : Nat) (hab : a ≤ b) :
    ∀ ps : List (Nat × Val),
      lookupAttr (ps.dropWhile (fun p => decide (p.1 < a))) b = lookupAttr ps b := by
  intro ps
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨k, v⟩ := p
    by_cases h : k < a
    · have hne : ¬ k = b := by omega
      simp [List.dropWhile, h, lookupAttr, hne, ih]
    · simp [List.dropWhile, h]

theorem dropWhile_head (a : Nat) : ∀ (ps : List (Nat × Val)) (k : Nat) (v : Val) (rest : List (Nat × Val)),
    ps.dropWhile (fun p => decide (p.1 < a)) = (k, v) :: rest → ¬ k < a := by
  intro ps
  induction ps with
  | nil => intro k v rest h; simp at h
  | cons p tl ih =>
    obtain ⟨k', v'⟩ := p
    intro k v rest h
    by_cases hk : k' < a
    · simp only [List.dropWhile, hk, decide_true] at h; exact ih k v rest h
    · simp only [List.dropWhile, hk, decide_false, List.cons.injEq, Prod.mk.injEq] at h
      rw [← h.1.1]; exact hk

theorem lookupAttr_absent (a : Nat) : ∀ l : List (Nat × Val),
    (∀ q ∈ l, a < q.1) → lookupAttr l a = .null := by
  intro l
  induction l with
  | nil => intro _; rfl
  | cons q tl ih =>
    obtain ⟨k, v⟩ := q
    intro h
    have hk : ¬ k = a := by have := h (k, v) (List.mem_cons_self ..); simp at this; omega
    simp only [lookupAttr, hk, ↓reduceIte]
    exact ih (fun q hq => h q (List.mem_cons_of_mem _ hq))

theorem pairwise_dropWhile {α} (R : α → α → Prop) (f : α → Bool) :
    ∀ l : List α, l.Pairwise R → (l.dropWhile f).Pairwise R := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons x xs ih =>
    intro h
    simp only [List.dropWhile]
    cases f x
    · exact h
    · exact ih (List.pairwise_cons.mp h).2

/-- **`gather_rows` is the lookup it replaces.** For an entity whose staged
    pairs are strictly ascending by attribute id (what `Pending`'s sorted vec
    keeps) and a strictly ascending shape (built from those very vectors), the
    linear merge produces exactly `attr_ids.map(lookup)` — the quadratic
    per-cell search that `emit.rs` says it replaced. No cell is taken
    from the wrong attribute and none is skipped. -/
theorem mergeRow_eq_lookup :
    ∀ (as : List Nat) (ps : List (Nat × Val)),
      as.Pairwise (· < ·) → (ps.map Prod.fst).Pairwise (· < ·) →
      mergeRow as ps = as.map (lookupAttr ps) := by
  intro as
  induction as with
  | nil => intro ps _ _; rfl
  | cons a as ih =>
    intro ps has hps
    have hlt : ∀ b ∈ as, a < b := (List.pairwise_cons.mp has).1
    have has' := (List.pairwise_cons.mp has).2
    have hd : ((ps.dropWhile (fun p => decide (p.1 < a))).map Prod.fst).Pairwise (· < ·) := by
      rw [List.pairwise_map] at hps ⊢
      exact pairwise_dropWhile _ _ ps hps
    have key : ∀ b, a ≤ b →
        lookupAttr (ps.dropWhile (fun p => decide (p.1 < a))) b = lookupAttr ps b :=
      fun b hb => lookupAttr_dropWhile a b hb ps
    simp only [mergeRow, List.map_cons]
    have hhead := dropWhile_head a ps
    revert hd key hhead
    generalize ps.dropWhile (fun p => decide (p.1 < a)) = d
    intro hd key hhead
    cases d with
    | nil =>
      simp only [List.cons.injEq]
      refine ⟨by rw [← key a (Nat.le_refl a)]; try rfl, ?_⟩
      rw [ih [] has' (by simp)]
      refine List.map_congr_left (fun b hb => ?_)
      rw [← key b (Nat.le_of_lt (hlt b hb))]; try rfl
    | cons p rest =>
      obtain ⟨k, v⟩ := p
      have hrest : (rest.map Prod.fst).Pairwise (· < ·) :=
        (List.pairwise_cons.mp (by simpa using hd)).2
      by_cases hk : k = a
      · subst hk
        dsimp only
        rw [ite_eq_left rfl]
        simp only [List.cons.injEq]
        refine ⟨by rw [← key k (Nat.le_refl k)]; simp [lookupAttr], ?_⟩
        rw [ih rest has' hrest]
        refine List.map_congr_left (fun b hb => ?_)
        have hb' := hlt b hb
        rw [← key b (Nat.le_of_lt hb')]
        have : ¬ k = b := by omega
        simp [lookupAttr, this]
      · dsimp only
        rw [ite_eq_right hk]
        simp only [List.cons.injEq]
        have hka : a < k := by have := hhead k v rest rfl; omega
        have hrk : ∀ q ∈ rest, a < q.1 := by
          intro q hq
          have hd' : List.Pairwise (· < ·) (k :: rest.map Prod.fst) := by simpa using hd
          have : k < q.1 := (List.pairwise_cons.mp hd').1 q.1 (List.mem_map_of_mem hq)
          omega
        refine ⟨by rw [← key a (Nat.le_refl a)]; simp [lookupAttr, hk, lookupAttr_absent a rest hrk], ?_⟩
        rw [ih ((k, v) :: rest) has' hd]
        refine List.map_congr_left (fun b hb => ?_)
        rw [← key b (Nat.le_of_lt (hlt b hb))]

/-- A width-`n` shape yields `n` cells per id, so `rows.len() == ids.len() * n`
    — the shape check the decoder and `check_attr_shape` (`apply.rs`)
    apply to it. -/
theorem mergeRow_length : ∀ (as : List Nat) (ps : List (Nat × Val)),
    (mergeRow as ps).length = as.length := by
  intro as
  induction as with
  | nil => intro _; rfl
  | cons a as ih =>
    intro ps
    simp only [mergeRow]
    split
    · split <;> simp [ih]
    · simp [ih]

theorem gatherRows_length (attrIds : List Nat) (look : Nat → Option (List (Nat × Val))) :
    ∀ ids : List Nat, (gatherRows attrIds look ids).length = ids.length * attrIds.length := by
  intro ids
  induction ids with
  | nil => simp [gatherRows]
  | cons i is ih =>
    have h1 : (gatherOne attrIds (look i)).length = attrIds.length := by
      unfold gatherOne; cases look i <;> simp [mergeRow_length]
    simp only [gatherRows, List.flatMap_cons, List.length_append] at ih ⊢
    rw [h1, ih]; simp only [List.length_cons, Nat.add_mul, Nat.one_mul]; omega

/-- A counterexample kept as a regression: an **unsorted** staged vector makes
    the merge skip a cell the lookup would have found. The ascending invariant
    of `Pending`'s attribute vectors is load-bearing, not an optimisation. -/
example : mergeRow [1, 2] [(2, .int 20), (1, .int 10)] ≠ [1, 2].map (lookupAttr [(2, .int 20), (1, .int 10)]) := by
  decide

/-! ## The record stream (`for_each_record`, `emit.rs`)

    Records are abstracted to their opcode and the ids they name — enough to
    decide *whether* the stream is empty and what the replica's schema
    dictionaries end up as, which is where the gate bug lives. -/

inductive Rec where
  | addLabel (id : Nat) (name : Name)
  | addRelType (id : Nat) (name : Name)
  | addAttribute (id : Nat) (name : Name)
  | createNode (ids : List Nat) (labels : List Nat)
  | createEdge (ids : List Nat) (rel : Nat)
  | updateNode (ids : List Nat)
  | updateEdge (ids : List Nat)
  | setLabels (ids : List Nat) (labels : List Nat)
  | removeLabels (ids : List Nat) (labels : List Nat)
  | deleteEdge (ids : List Nat)
  | deleteNode (ids : List Nat) (labels : List Nat)
deriving Repr, DecidableEq

/-- The graph's schema dictionaries at commit time, and the baseline `Pending`
    took before the query ran (`SchemaBaseline`). -/
structure Schema where
  labels : List Name
  types  : List Name
  attrs  : List Name
deriving Repr, DecidableEq

/-- `Pending`, cut to the fields `effects_count` and `for_each_record` read. -/
structure Pending where
  createdNodes      : List Nat
  createdRelTypes   : List (Name × List Nat)   -- `created_rels_by_type`
  deletedNodes      : List Nat
  deletedRels       : List Nat
  newNodesAttrs     : List Nat                  -- keys of `new_nodes_attrs`
  existingNodesAttrs : List Nat
  newRelsAttrs      : List Nat
  existingRelsAttrs : List Nat
  setLabels         : List (Nat × List Nat)
  removeLabels      : List (Nat × List Nat)
  cancelledNodes    : List Nat
  cancelledRels     : List (Name × Nat)         -- (type name, id)
  baseline          : Schema
  /-- `staged_labels_removed` (#3459): removals that only cancelled a staged add. -/
  stagedLabelsRemoved : Nat := 0
deriving Repr

-- RUST graph/src/runtime/pending.rs `Pending::effects_count` [PROVEN] Emit.effectsCount (one term per staged relationship: the id-list lengths of `createdRelTypes` = `created_rel_types.len()`, effectsCount_per_relationship; counts 2 per cancelled node/relationship since #3461), Emit.gate_zero_stream, Emit.gate_ships_of_cancelled, Emit.gate_ships_cancelled, Emit.cancelled_edge_attr_ships, Emit.gate_keeps_staged_removal (#3459: + staged_labels_removed), Emit.fixed2946_schema_only_no_payload (W2-effects-1: the cancelled half fixed by #3461; #2946, schema-only writes, fixed by #4383: not counted here, they keep the baseline and are not published)
/-- `Pending::effects_count` (`runtime/pending.rs`), term for term (`created_rel_types.len()` is the
    number of staged relationships: the sum of the id-list lengths of `createdRelTypes`).
    Since #3461 (f203972c5) a cancelled node or relationship counts twice (its
    create and its delete); since #3459 `staged_labels_removed` is added. Note
    what is still **not** summed: the schema registered since `baseline`. -/
def effectsCount (p : Pending) : Nat :=
  p.createdNodes.length + (p.createdRelTypes.map (fun q => q.2.length)).sum + p.deletedNodes.length
  + p.deletedRels.length
  + 2 * p.cancelledNodes.length + 2 * p.cancelledRels.length
  + p.newNodesAttrs.length + p.existingNodesAttrs.length
  + p.newRelsAttrs.length + p.existingRelsAttrs.length
  + (p.setLabels.map (fun q => q.2.length)).sum
  + (p.removeLabels.map (fun q => q.2.length)).sum
  + p.stagedLabelsRemoved

def suffixRecs (mk : Nat → Name → Rec) (base : Nat) : List Name → List Rec
  | []      => []
  | n :: ns => mk base n :: suffixRecs mk (base + 1) ns

/-- `emit_schema_additions` (`emit.rs`): every dictionary entry past the
    baseline, with its offset as id. -/
def schemaAdditions (g : Schema) (b : Schema) : List Rec :=
  suffixRecs .addLabel b.labels.length (g.labels.drop b.labels.length)
  ++ suffixRecs .addRelType b.types.length (g.types.drop b.types.length)
  ++ suffixRecs .addAttribute b.attrs.length (g.attrs.drop b.attrs.length)

def idxOf (l : List Name) (n : Name) : Option Nat :=
  match l.findIdx? (· == n) with
  | some i => some i
  | none   => none

/-- `digest_cancelled` (`emit.rs`), ids only. A cancelled edge of a type
    the graph never registered is skipped (`emit.rs`). -/
def digestCancelled (p : Pending) (g : Schema) : List Rec :=
  if p.cancelledNodes.isEmpty && p.cancelledRels.isEmpty then [] else
  let edges := p.cancelledRels.filterMap
    (fun (t, i) => (idxOf g.types t).map (fun r => (r, i)))
  (if p.cancelledNodes.isEmpty then [] else [Rec.createNode p.cancelledNodes []])
  ++ edges.map (fun (r, i) => Rec.createEdge [i] r)
  ++ edges.map (fun (_, i) => Rec.deleteEdge [i])
  ++ (if p.cancelledNodes.isEmpty then [] else [Rec.deleteNode p.cancelledNodes []])

/-- `for_each_record`, at the granularity of "which digests say something".
    Each digest is empty exactly when its source is (`digest_labels` also drops
    empty label vectors, and a created node's labels ride in its CREATE_NODE). -/
def forEachRecord (p : Pending) (g : Schema) : List Rec :=
  schemaAdditions g p.baseline
  ++ (if p.createdNodes.isEmpty then [] else [Rec.createNode p.createdNodes []])
  ++ (p.createdRelTypes.filter (fun q => !q.2.isEmpty)).filterMap
       (fun (t, ids) => (idxOf g.types t).map (fun r => Rec.createEdge ids r))
  ++ (if (p.existingNodesAttrs.filter (fun i => !p.deletedNodes.contains i)).isEmpty then []
      else [Rec.updateNode (p.existingNodesAttrs.filter (fun i => !p.deletedNodes.contains i))])
  ++ (if (p.existingRelsAttrs.filter (fun i => !p.deletedRels.contains i)).isEmpty then []
      else [Rec.updateEdge (p.existingRelsAttrs.filter (fun i => !p.deletedRels.contains i))])
  ++ ((p.setLabels.filter (fun q => !p.createdNodes.contains q.1 && !q.2.isEmpty)).map
       (fun q => Rec.setLabels [q.1] q.2))
  ++ ((p.removeLabels.filter (fun q => !q.2.isEmpty)).map (fun q => Rec.removeLabels [q.1] q.2))
  ++ (if p.deletedRels.isEmpty then [] else [Rec.deleteEdge p.deletedRels])
  ++ (if p.deletedNodes.isEmpty then [] else [Rec.deleteNode p.deletedNodes []])
  ++ digestCancelled p g

-- RUST graph/src/runtime/ops/commit.rs `<CommitOp as Iterator>::next` [PROVEN] Emit.commitShips/commitAnnounced/commitNext/runSegs, Emit.commitShips_eq_iff, commitShips_eq_iff_buf, commitShips_after_payload (W2-effects-1: fixed by #3461/#3459, the gate counts cancelled entities and staged_labels_removed: gate_ships_of_cancelled, gate_keeps_staged_removal; #2946 fixed by #4383, a segment with no payload yet keeps the schema baseline and a later payload announces its names: fixed2946_schema_only_no_payload, fixed2946_run_schema_only, fixed2946_first_payload_announces, fixed2946_later_segment_announces)
/-- `CommitOp` (`runtime/ops/commit.rs`) with `build_effects` set: build when
    `estimated > 0 || buf_ref.is_some()` (#4383: once an earlier segment, or index DDL,
    built a payload, every later segment builds too, if only to announce names).
    `hasBuf` = the query's effects buffer already exists. -/
def commitShips (p : Pending) (g : Schema) (hasBuf : Bool) : List Rec :=
  if effectsCount p > 0 || hasBuf then forEachRecord p g else []

/-- `announced` (`CommitOp::next`, #4383): with `build_effects` it is whether this segment
    built; without, `estimated > 0` (the count is kept for `modified`, nothing is built). -/
def commitAnnounced (build : Bool) (p : Pending) (hasBuf : Bool) : Bool :=
  if build then effectsCount p > 0 || hasBuf else effectsCount p > 0

/-- One `CommitOp::next` commit, with `build_effects` set: the segment's records, the
    schema baseline for the next segment (`set_schema_baseline` only `if announced`),
    and whether the buffer exists afterwards (`get_or_insert_with` only when building). -/
def commitNext (b : Schema) (hasBuf : Bool) (p : Pending) (g : Schema) :
    List Rec × Schema × Bool :=
  let p' := { p with baseline := b }
  (commitShips p' g hasBuf, if commitAnnounced true p' hasBuf then g else b,
   hasBuf || effectsCount p' > 0)

/-- A query's segments in order (each with the schema its commit sees): the records
    built, the final baseline, and whether a buffer exists. -/
def runSegs : Schema → Bool → List (Pending × Schema) → List Rec × Schema × Bool
  | b, h, []            => ([], b, h)
  | b, h, (p, g) :: ss  =>
    let r := commitNext b h p g
    let rest := runSegs r.2.1 r.2.2 ss
    (r.1 ++ rest.1, rest.2)

/-! ## What the gate drops -/

theorem sum_zero_nil {α : Type} : ∀ l : List (α × List Nat),
    (l.map (fun q => q.2.length)).sum = 0 → ∀ q ∈ l, q.2 = [] := by
  intro l
  induction l with
  | nil => intro _ q hq; simp at hq
  | cons x xs ih =>
    intro h q hq
    simp only [List.map_cons, List.sum_cons] at h
    rcases List.mem_cons.mp hq with rfl | hq'
    · exact List.eq_nil_of_length_eq_zero (by omega)
    · exact ih (by omega) q hq'

theorem filter_nil_of_sub {α} (p : α → Bool) (l : List α) (h : l = []) : l.filter p = [] := by
  subst h; rfl

-- RUST graph/src/effects/v3/emit.rs `for_each_record` [PROVEN] Emit.gate_zero_stream, Emit.commitShips_eq_iff (record-opcode granularity); emit-then-apply with cancellation (CancelGap): #3448 (fixed by #3459): no RemoveLabels for a created/cancelled node is staged any more, ReplayApplies holds: fixed3448_replay_applies; when every allocated relationship type is registered, relIdsCovered_of_registered proves each id reaches a CREATE_EDGE; since #3461 commit registers every cancelled type: relIdsCovered_after_commit (#3447 fixed)
/-- **The gate is complete for everything it counts, and blind to exactly two
    things.** When `effects_count` is zero, the stream the emitter *would* have
    written consists of the schema additions and the cancelled pairs, nothing
    else. So `commitShips` (with no buffer yet) skips a non-empty stream precisely when the query
    registered a name or cancelled an entity and did nothing `effects_count`
    sees. -/
theorem gate_zero_stream (p : Pending) (g : Schema) (h : effectsCount p = 0) :
    forEachRecord p g = schemaAdditions g p.baseline ++ digestCancelled p g := by
  unfold effectsCount at h
  have h1 : p.createdNodes = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h2 := sum_zero_nil p.createdRelTypes (by omega)
  have hc : p.createdRelTypes.filter (fun q => !q.2.isEmpty) = [] := by
    rw [List.filter_eq_nil_iff]; intro q hq; simp [h2 q hq]
  have h3 : p.deletedNodes = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h4 : p.deletedRels = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h11 : p.cancelledNodes = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h12 : p.cancelledRels = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h6 : p.existingNodesAttrs = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h8 : p.existingRelsAttrs = [] := List.eq_nil_of_length_eq_zero (by omega)
  have h9 := sum_zero_nil p.setLabels (by omega)
  have h10 := sum_zero_nil p.removeLabels (by omega)
  have hs : p.setLabels.filter (fun q => !p.createdNodes.contains q.1 && !q.2.isEmpty) = [] := by
    rw [List.filter_eq_nil_iff]; intro q hq; simp [h9 q hq]
  have hr : p.removeLabels.filter (fun q => !q.2.isEmpty) = [] := by
    rw [List.filter_eq_nil_iff]; intro q hq; simp [h10 q hq]
  simp [forEachRecord, h1, hc, h3, h4, h6, h8, hr]
  exact fun a b hm => h9 (a, b) hm

/-- The gate before any payload: the commit builds what the emitter would write
    **iff** the count is positive or the would-be stream is empty. -/
theorem commitShips_eq_iff (p : Pending) (g : Schema) :
    commitShips p g false = forEachRecord p g ↔ effectsCount p > 0 ∨ forEachRecord p g = [] := by
  unfold commitShips
  by_cases h : effectsCount p > 0
  · simp [h]
  · simp only [h, Bool.or_false, decide_false, Bool.false_eq_true, ↓reduceIte, false_or]
    exact ⟨fun e => e.symm, fun e => e.symm⟩

/-- The gate in general (#4383): it builds the whole stream iff the count is positive, a
    payload already exists, or the stream is empty. -/
theorem commitShips_eq_iff_buf (p : Pending) (g : Schema) (hasBuf : Bool) :
    commitShips p g hasBuf = forEachRecord p g ↔
      effectsCount p > 0 ∨ hasBuf = true ∨ forEachRecord p g = [] := by
  cases hasBuf
  · simpa using commitShips_eq_iff p g
  · simp [commitShips]

/-- **#4383**: once the query has a payload, every later segment builds its whole stream,
    so the names it registers are announced (`CREATE (:C) WITH 1 AS x OPTIONAL MATCH (n:Nope)
    SET n:L`). -/
theorem commitShips_after_payload (p : Pending) (g : Schema) :
    commitShips p g true = forEachRecord p g := by
  simp [commitShips]

/-! ### Counterexamples (both reproduced against the real code)

    `graph/tests/lean_effects_emit_apply.rs`:
    `fully_cancelled_write_ships_nothing_and_next_payload_is_refused` and
    `schema_only_write_ships_nothing_and_next_payload_is_refused`. -/

/-- `CREATE (a:A {p: 1}) DELETE a` on an empty graph: label `A` and attribute
    `p` are registered, node 0 is reserved and cancelled; `effects_count = 0`. -/
def pCancelled : Pending :=
  { createdNodes := [], createdRelTypes := [], deletedNodes := [], deletedRels := [],
    newNodesAttrs := [], existingNodesAttrs := [], newRelsAttrs := [], existingRelsAttrs := [],
    setLabels := [], removeLabels := [], cancelledNodes := [0], cancelledRels := [],
    baseline := ⟨[], [], []⟩ }

def gCancelled : Schema := ⟨["A"], [], ["p"]⟩

/-- **#3461**: the same write now ships its whole stream. -/
theorem gate_ships_cancelled :
    effectsCount pCancelled = 2 ∧
    commitShips pCancelled gCancelled false =
      [.addLabel 0 "A", .addAttribute 0 "p", .createNode [0] [], .deleteNode [0] []] := by
  decide

/-- **#3461**: any segment that cancelled a node or a relationship passes the
    gate, so its cancelled pairs (and the schema it registered) ship. -/
theorem gate_ships_of_cancelled (p : Pending) (g : Schema)
    (hasBuf : Bool) (h : p.cancelledNodes ≠ [] ∨ p.cancelledRels ≠ []) :
    commitShips p g hasBuf = forEachRecord p g := by
  have hpos : effectsCount p > 0 := by
    unfold effectsCount
    rcases h with h | h
    · have := List.length_pos_iff.mpr h; omega
    · have := List.length_pos_iff.mpr h; omega
  simp [commitShips, hpos]

/-- `OPTIONAL MATCH (n:Nope) SET n:L6`: `L6` registered, nothing else. -/
def pSchemaOnly : Pending := { pCancelled with cancelledNodes := [] }
def gSchemaOnly : Schema := ⟨["L6"], [], []⟩

/-- **#2946 (W2-effects-1) fixed by #4383**, the commit half: a segment that only registered
    names, with no payload yet, builds nothing, creates no buffer and leaves the schema
    baseline where it was, so its names are still "new" to whichever segment ships next.
    (A write that ends with no payload and changed no data is then not published at all:
    redis_layer `GraphCore.fixed2946_schema_only_discarded`.) -/
theorem fixed2946_schema_only_no_payload (p : Pending) (b g : Schema) (h : effectsCount p = 0) :
    commitNext b false p g = ([], b, false) := by
  have h' : effectsCount { p with baseline := b } = 0 := by simpa [effectsCount] using h
  simp [commitNext, commitShips, commitAnnounced, h']

/-- Any run of such segments: no records, no buffer, the baseline unmoved. -/
theorem fixed2946_run_schema_only (b g0 : Schema) (ss : List (Pending × Schema))
    (h : ∀ q ∈ ss, effectsCount q.1 = 0) : runSegs b false ss = ([], b, false) := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    obtain ⟨p, g⟩ := s
    have hp : effectsCount p = 0 := h (p, g) (List.mem_cons_self)
    have ih' := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [runSegs, fixed2946_schema_only_no_payload p b g hp, ih', List.nil_append]

/-- A schema-only segment before any payload leaves the rest of the run as if it were not there. -/
theorem runSegs_cons_schema_only (b : Schema) (q : Pending) (gq : Schema)
    (ss : List (Pending × Schema)) (hq : effectsCount q = 0) :
    runSegs b false ((q, gq) :: ss) = runSegs b false ss := by
  simp only [runSegs, fixed2946_schema_only_no_payload q b gq hq, List.nil_append]

/-- So the first segment that does build announces every name since the query's
    baseline, including those the schema-only segments before it registered. -/
theorem fixed2946_first_payload_announces (b : Schema) (ss : List (Pending × Schema))
    (hs : ∀ q ∈ ss, effectsCount q.1 = 0) (p : Pending) (g : Schema) (rest : List (Pending × Schema))
    (hp : effectsCount { p with baseline := b } > 0) :
    ∃ tail, (runSegs b false (ss ++ (p, g) :: rest)).1 =
      schemaAdditions g b ++ tail := by
  have hrun : runSegs b false (ss ++ (p, g) :: rest) = runSegs b false ((p, g) :: rest) := by
    induction ss with
    | nil => rfl
    | cons s ss ih =>
      obtain ⟨q, gq⟩ := s
      rw [List.cons_append, runSegs_cons_schema_only b q gq _ (hs (q, gq) List.mem_cons_self)]
      exact ih (fun x hx => hs x (List.mem_cons_of_mem _ hx))
  have hs1 : commitShips { p with baseline := b } g false = forEachRecord { p with baseline := b } g := by
    simp [commitShips, hp]
  rw [hrun]
  simp only [runSegs, commitNext, hs1, forEachRecord, List.append_assoc]
  exact ⟨_, rfl⟩

/-- The repro of #2946, `OPTIONAL MATCH (n:Nope) SET n:L6` as one segment then
    `CREATE (:K6)` as the next (in one query): the payload announces `L6` at id 0 and `K6`
    at id 1. Before #4383 the first commit moved the baseline past `L6`, so this payload
    said only `ADD_SCHEMA 1 "K6"`. -/
theorem fixed2946_later_segment_announces :
    let pK6 : Pending := { pSchemaOnly with createdNodes := [0] }
    (runSegs ⟨[], [], []⟩ false [(pSchemaOnly, gSchemaOnly), (pK6, ⟨["L6", "K6"], [], []⟩)]).1 =
      [.addLabel 0 "L6", .addLabel 1 "K6", .createNode [0] []] := by
  decide

/-- `created_rel_types` maps each staged relationship id to its type, so the count has one term
per relationship, not per type: two relationships of one type count 2. -/
theorem effectsCount_per_relationship :
    effectsCount { pSchemaOnly with createdRelTypes := [("T0", [0, 1])] } = 2 := by decide

/-! ### Why a registration must reach the replica or not happen

    The replica checks every `ADD_SCHEMA` id against the id its own dictionary
    assigns (`apply_add_schema`, `apply.rs`; `verify_id`, `apply.rs`).
    A registration the primary keeps but never ships shifts every later id by one. -/

/-- `get_label_id_mut` then `verify_id`: get-or-create, and the id must match. -/
def applyAddName (dict : List Name) (id : Nat) (n : Name) : Option (List Name) :=
  match idxOf dict n with
  | some i => if i = id then some dict else none
  | none   => if dict.length = id then some (dict ++ [n]) else none

/-- **#2946 fixed by #4383**: `OPTIONAL MATCH (n:Nope) SET n:L6` alone is not published
    (`fixed2946_schema_only_no_payload`; redis_layer `GraphCore.fixed2946_schema_only_discarded`),
    so the primary's dictionary stays `[]`; the next query, `CREATE (:K6)`, ships
    `ADD_SCHEMA 0 "K6"`, which the replica accepts with the same id. -/
theorem next_payload_accepted :
    schemaAdditions ⟨["K6"], [], []⟩ ⟨[], [], []⟩ = [.addLabel 0 "K6"] ∧
    applyAddName [] 0 "K6" = some ["K6"] := by
  decide

/-- **#3461**: the same write, with `T1` now registered at commit, ships `T1`,
    `p4` and the cancelled edge pair. -/
theorem cancelled_edge_attr_ships :
    let p : Pending := { pCancelled with cancelledNodes := [0, 1], cancelledRels := [("T1", 0)] }
    let g : Schema := ⟨[], ["T1"], ["p4"]⟩
    effectsCount p = 6 ∧
    commitShips p g false = [.addRelType 0 "T1", .addAttribute 0 "p4", .createNode [0, 1] [],
      .createEdge [0] 0, .deleteEdge [0], .deleteNode [0, 1] []] := by
  decide

/-- #3459: a removal that only cancelled a staged add is counted, so `MATCH (n) SET n:L6 REMOVE n:L6`
on a committed node without `L6` (nothing else staged, `L6` newly registered) still ships `L6`'s
registration. -/
theorem gate_keeps_staged_removal :
    let p : Pending := { pSchemaOnly with stagedLabelsRemoved := 1 }
    effectsCount p = 1 ∧ commitShips p gSchemaOnly false = [.addLabel 0 "L6"] := by
  refine ⟨rfl, ?_⟩
  decide

end FalkorEA
