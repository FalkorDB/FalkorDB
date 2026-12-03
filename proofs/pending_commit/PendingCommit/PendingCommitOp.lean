import PendingCommit.PendingDocs
import PendingCommit.Labels
import RuntimeCore.Accessors
/-
# `Pending::commit` and constraint enforcement (pending.rs: `Pending::commit` to `check_edge_constraint`)

* `constraintHas_eq` — `constraint_node_has_label` (:1556) answers from the
  staged label sets, then "created ⇒ no committed label", then the matrix; when
  created nodes carry no committed labels (fresh ids; reclaimed ids carry
  tombstones) that is exactly `Labels.overlay`, the query's own view.
* `scan_ok` — the `seen` map scan of a UNIQUE check, the label-scan reference
  (cab3cf192 :1412-1429, :1485-1502): passes iff no two distinct entities with a full
  composite key share it.
* `checkNode_spec`, `check_spec` — `check_node_constraint` /
  `check_edge_constraint` as the label-scan reference: MANDATORY passes iff every affected member
  has every property; UNIQUE iff, when some affected member participates, the
  label's (type's) scan passes. Membership of an edge created in this batch
  comes from `created_rel_types`. UNIQUE goes through
  `unique_violated` (index lookup per member, `query_for`/`lookup`): `UniqueIndex.lean`, whose
  `uniqueViolated_agrees` shows it equals this label-scan spec under the
  constraint's pre-commit invariant; `check` stays as that reference spec, and
  `UQ.checkMandatory_eq_old` shows MANDATORY is unchanged.
* `affected_spec`, `enforce_spec` — `enforce_constraints` (:1500): affected =
  (created ∪ staged-attr ∪ staged-label nodes) \ deleted, edges likewise; the
  query fails iff some constraint that is not FAILED (OPERATIONAL or
  UNDER CONSTRUCTION) has a failing check (`enforce_operational`,
  `enforce_underConstruction`, `enforce_skips_failed`).
* `commit_spec` — `Pending::commit` (:1367), graph operations uninterpreted
  (`GOps`): the statistics it adds are `|created_nodes|`,
  `|created_rel_types|`, `staged_labels_removed + Σ|remove_labels|`, the attribute writers' counts,
  `|deleted_nodes|` and the implicit + actually-deleted explicit edges;
  `deleted_relationships` becomes the implicit ∪ actually-deleted edges, the
  explicit set is handed to both deleters, and the batch's index documents are
  absorbed into the deferred set.
-/
namespace PendingCommit.PC
open PA PS PD

/-! ## Labels for constraints -/

def constraintHas (p : P) (C : Nat → Nat → Bool) (n l : Nat) : Bool :=
  if ((fget p.remL n).getD []).contains l then false
  else if ((fget p.setL n).getD []).contains l then true
  else if n ∈ p.created then false
  else C n l

/-- **`constraintHas_eq`**. -/
theorem constraintHas_eq (p : P) (C : Nat → Nat → Bool) (hC : ∀ n ∈ p.created, ∀ l, C n l = false) (n l : Nat) :
    constraintHas p C n l = Labels.overlay (C n) ⟨(fget p.setL n).getD [], (fget p.remL n).getD []⟩ l := by
  unfold constraintHas Labels.overlay
  simp only
  split
  · rfl
  · split
    · rfl
    · split
      · rename_i h; rw [hC n h l]
      · rfl

/-! ## The UNIQUE scan -/

def lookupK : List (List Nat × Nat) → List Nat → Option Nat
  | [], _ => none
  | (k, v) :: s, k' => if k = k' then some v else lookupK s k'

def scan (key : Nat → List Nat) : List (List Nat × Nat) → List Nat → Bool
  | _, [] => true
  | seen, x :: xs =>
    if key x = [] then scan key seen xs
    else match lookupK seen (key x) with
      | some ex => if ex ≠ x then false else scan key ((key x, x) :: seen) xs
      | none => scan key ((key x, x) :: seen) xs

theorem lookupK_some_mem : ∀ (seen : List (List Nat × Nat)) k v, lookupK seen k = some v → (k, v) ∈ seen
  | [], _, _, h => by simp [lookupK] at h
  | (a, b) :: s, k, v, h => by
    simp only [lookupK] at h; split at h
    · cases h; rename_i h'; subst h'; simp
    · exact List.mem_cons_of_mem _ (lookupK_some_mem s k v h)

theorem scan_gen (key : Nat → List Nat) : ∀ (l : List Nat) (seen : List (List Nat × Nat)), l.Nodup →
    (∀ p ∈ seen, p.2 ∉ l) →
    (scan key seen l = true ↔ ((l.filter (key · ≠ [])).map key).Nodup ∧
      ∀ x ∈ l, key x ≠ [] → lookupK seen (key x) = none)
  | [], _, _, _ => by simp [scan]
  | x :: xs, seen, hnd, hs => by
    simp only [List.nodup_cons] at hnd
    have hs' : ∀ p ∈ seen, p.2 ∉ xs := fun p hp hm => hs p hp (List.mem_cons_of_mem _ hm)
    simp only [scan]
    by_cases hk : key x = []
    · rw [ite_eq_left hk, scan_gen key xs seen hnd.2 hs']
      simp [hk]
    · rw [ite_eq_right hk]
      have hs2 : ∀ p ∈ (key x, x) :: seen, p.2 ∉ xs := by
        intro p hp; simp at hp; rcases hp with rfl | hp
        · exact hnd.1
        · exact hs' p hp
      cases hl : lookupK seen (key x) with
      | some ex =>
        have hex : ex ≠ x := fun e => hs (key x, ex) (lookupK_some_mem _ _ _ hl) (by simp [e])
        simp only [hex, ne_eq, not_false_eq_true, ite_true, Bool.false_eq_true, false_iff, not_and]
        intro _ h; exact absurd (h x (by simp) hk) (by simp [hl])
      | none =>
        rw [scan_gen key xs _ hnd.2 hs2]
        simp only [List.filter_cons, ne_eq, hk, not_false_eq_true, decide_true, ite_true, List.map_cons,
          List.nodup_cons, List.mem_cons, forall_eq_or_imp, hl]
        have e : ∀ y, lookupK ((key x, x) :: seen) (key y) = if key x = key y then some x else lookupK seen (key y) :=
          fun y => rfl
        constructor
        · rintro ⟨hn, hall⟩
          refine ⟨⟨fun hm => ?_, hn⟩, fun _ => trivial, fun a ha hka => ?_⟩
          · obtain ⟨y, hy, hky⟩ := List.mem_map.1 hm
            have hy' := List.mem_filter.1 hy
            have := hall y hy'.1 (by simpa using hy'.2)
            rw [e, ite_eq_left hky.symm] at this; cases this
          · have := hall a ha hka; rw [e] at this
            split at this
            · cases this
            · exact this
        · rintro ⟨⟨hnm, hn⟩, -, hall⟩
          refine ⟨hn, fun y hy hky => ?_⟩
          rw [e, ite_eq_right ?_]
          · exact hall y hy hky
          · intro heq; exact hnm (List.mem_map.2 ⟨y, List.mem_filter.2 ⟨hy, by simpa using hky⟩, heq.symm⟩)

/-- **`scan_ok`**. -/
theorem scan_ok (key : Nat → List Nat) (l : List Nat) (h : l.Nodup) :
    scan key [] l = true ↔ ((l.filter (key · ≠ [])).map key).Nodup := by
  rw [scan_gen key l [] h (by simp)]; simp [lookupK]

/-! ## Checks -/

inductive CT where
  | mandatory
  | unique
  deriving DecidableEq

/-- One constraint's check over the affected entities. `member e`: label/type
membership; `present e prop`: non-null property; `key e`: composite key
(`[]` when a property is null/absent); `all`: the label matrix (relationship
tensor) listing used by the UNIQUE scan. -/
def check (ct : CT) (props : List Nat) (affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (key : Nat → List Nat) (all : List Nat) : Bool :=
  affected.all fun e => !member e ||
    match ct with
    | .mandatory => props.all (present e)
    | .unique => key e = [] || scan key [] all

/-- `check_node_constraint` (:1580): no such label ⇒ nothing to check. -/
def checkNode (labelExists : Bool) (ct : CT) (props affected : List Nat) (member : Nat → Bool)
    (present : Nat → Nat → Bool) (key : Nat → List Nat) (all : List Nat) : Bool :=
  !labelExists || check ct props affected member present key all

/-- `check_edge_constraint` (:1672): type from `created_rel_types` for edges
created in this batch, else the graph. -/
def edgeMember (p : P) (gHasType : Nat → Bool) (ty : Nat) (e : Nat) : Bool :=
  match fget p.relTypes e with
  | some t => t == ty
  | none => gHasType e

/-- **`check_spec`** (for both `checkNode` and `check_edge_constraint`). -/
theorem check_spec (ct : CT) (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (key : Nat → List Nat) (all : List Nat) (hnd : all.Nodup) :
    check ct props affected member present key all = true ↔
      ∀ e ∈ affected, member e = true →
        (ct = .mandatory → ∀ q ∈ props, present e q = true) ∧
        (ct = .unique → key e ≠ [] → ((all.filter (key · ≠ [])).map key).Nodup) := by
  unfold check
  simp only [List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true']
  constructor
  · intro h e he hm
    have := h e he
    simp only [hm, Bool.true_eq_false, false_or] at this
    cases ct with
    | mandatory =>
      refine ⟨fun _ => by simpa [List.all_eq_true] using this, fun h => absurd h (by decide)⟩
    | unique =>
      refine ⟨fun h => absurd h (by decide), fun _ hk => ?_⟩
      simp only [hk, decide_false, Bool.false_or] at this
      exact (scan_ok key all hnd).1 this
  · intro h e he
    cases hm : member e
    · exact .inl rfl
    · right
      obtain ⟨h1, h2⟩ := h e he hm
      cases ct with
      | mandatory => simpa [List.all_eq_true] using h1 rfl
      | unique =>
        by_cases hk : key e = []
        · simp [hk]
        · simp only [hk, decide_false, Bool.false_or]; exact (scan_ok key all hnd).2 (h2 rfl hk)

theorem checkNode_spec (labelExists : Bool) (ct : CT) (props affected : List Nat) (member : Nat → Bool)
    (present : Nat → Nat → Bool) (key : Nat → List Nat) (all : List Nat) :
    checkNode labelExists ct props affected member present key all =
      (!labelExists || check ct props affected member present key all) := rfl

theorem edgeMember_spec (p : P) (gHasType : Nat → Bool) (ty e : Nat) :
    edgeMember p gHasType ty e = match getRelType p e with | some t => t == ty | none => gHasType e := rfl

/-! ## `enforce_constraints` -/

def affectedNodes (p : P) : List Nat :=
  (p.created ++ p.newN.map (·.1) ++ p.existN.map (·.1) ++ p.setL.map (·.1)).filter (· ∉ p.deletedN)

def affectedEdges (p : P) : List Nat :=
  (p.relsByType.flatMap (fun g => g.2.map (·.1)) ++ p.newR.map (·.1) ++ p.existR.map (·.1)).filter (· ∉ p.deletedR)

theorem affected_spec (p : P) (n : Nat) :
    (n ∈ affectedNodes p ↔ (n ∈ p.created ∨ (fget p.newN n).isSome ∨ (fget p.existN n).isSome ∨
      (fget p.setL n).isSome) ∧ n ∉ p.deletedN) := by
  have key : ∀ {V : Type} (m : FMap V), n ∈ m.map (·.1) ↔ (fget m n).isSome := by
    intro V m
    induction m with
    | nil => simp [fget]
    | cons q m ih =>
      obtain ⟨c, d⟩ := q
      simp only [List.map_cons, List.mem_cons, fget]
      by_cases hc : c = n
      · simp [hc]
      · simp [hc, Ne.symm hc, ih]
  simp only [affectedNodes, List.mem_filter, List.mem_append, decide_eq_true_eq, key]
  constructor
  · rintro ⟨(((h | h) | h) | h), hd⟩ <;> simp_all
  · rintro ⟨(h | h | h | h), hd⟩ <;> simp_all

/-- `ConstraintStatus` (graph/constraint.rs). -/
inductive CStatus where
  | underConstruction
  | operational
  | failed
  deriving DecidableEq

structure Constraint where
  status : CStatus
  isNode : Bool
  ok : Bool   -- the value of `checkNode` / `check_edge_constraint` for it

/-- `enforce_constraints` (:1500): no constraints ⇒ `Ok`; otherwise the check of
every constraint that has not failed, in order, `?` on the first failure. Since
#3854 an UNDER CONSTRUCTION constraint binds writes too (C's
`Schema_EnforceConstraints` skips only `CT_FAILED`); before, only OPERATIONAL
ones were checked. -/
def enforce (cs : List Constraint) : Bool := cs.all fun c => c.status == .failed || c.ok

theorem enforce_spec (cs : List Constraint) :
    enforce cs = true ↔ ∀ c ∈ cs, c.status ≠ .failed → c.ok = true := by
  simp only [enforce, List.all_eq_true, Bool.or_eq_true, beq_iff_eq]
  constructor
  · intro h c hc hf; rcases h c hc with h | h
    · exact absurd h hf
    · exact h
  · intro h c hc
    by_cases hf : c.status = .failed
    · exact .inl hf
    · exact .inr (h c hc hf)

/-- The pre-#3854 guarantee still holds: a failing OPERATIONAL constraint fails the query. -/
theorem enforce_operational (cs : List Constraint) (h : enforce cs = true) :
    ∀ c ∈ cs, c.status = .operational → c.ok = true := fun c hc ho =>
  (enforce_spec cs).1 h c hc (by rw [ho]; decide)

/-- #3854: a failing UNDER CONSTRUCTION constraint now fails the query, closing the
window in which a write committed between the settle's read and its publish was
checked by neither side. -/
theorem enforce_underConstruction (cs : List Constraint) (h : enforce cs = true) :
    ∀ c ∈ cs, c.status = .underConstruction → c.ok = true := fun c hc hu =>
  (enforce_spec cs).1 h c hc (by rw [hu]; decide)

/-- A FAILED constraint never blocks a write. -/
theorem enforce_skips_failed (cs : List Constraint) :
    enforce cs = enforce (cs.filter (·.status ≠ .failed)) := by
  apply Bool.eq_iff_iff.2
  rw [enforce_spec, enforce_spec]
  constructor
  · intro h c hc hf; exact h c (List.mem_filter.1 hc).1 hf
  · intro h c hc hf; exact h c (List.mem_filter.2 ⟨hc, by simpa using hf⟩) hf

/-! ## `Pending::commit` -/

structure Stats where
  nodesCreated : Nat
  relsCreated : Nat
  labelsRemoved : Nat
  propsSet : Nat
  propsRemoved : Nat
  nodesDeleted : Nat
  relsDeleted : Nat

/-- The graph-side operations, uninterpreted (`none` = `Err`). -/
structure GOps (G : Type) where
  createNodes : G → List Nat → Option G
  createRels : G → FMap (List (Nat × Nat × Nat)) → Option G
  /-- `Graph::get_type_id_mut` (graph.rs): get-or-create a relationship type; infallible. -/
  registerType : G → Nat → G
  setLabels : G → List Nat → List Nat → G
  removeLabels : G → List Nat → List Nat → G
  importNodeAttrs : G → FMap (List Entry) → G × Nat
  setNodeAttrs : G → FMap (List Entry) → Option (G × Nat × Nat)
  importRelAttrs : G → FMap (List Entry) → G × Nat
  setRelAttrs : G → FMap (List Entry) → Option (G × Nat × Nat)
  deleteNodes : G → List Nat → Option G
  implicitEdges : G → List Nat → List Nat → Option (G × List Nat)
  deleteRels : G → List Nat → Option (G × List Nat)
  /-- `Graph::apply_index_writes` (graph.rs): applies the staged native-index changes
  (`index_docs.native`) to this version; a no-op without `index-falkordb`. Its semantics are
  proofs/index_layer's. -/
  applyIndexWrites : G → G
  constraintsOk : G → P → Bool

structure CS (G : Type) where
  g : G
  s : Stats
  imp : List Nat
  act : List Nat

variable {G : Type}

/-- #3030 (pending.rs, first block of `Pending::commit`): an entity created and deleted within this
segment never reaches the graph, yet the query created and deleted it, so both are counted (as C
does) along with the properties it was created with (`cancelled_properties`). -/
def stCancelled (p : P) (c : CS G) : CS G :=
  if !p.cancelledN.isEmpty || !p.cancelledR.isEmpty then
    { c with s := { c.s with nodesCreated := c.s.nodesCreated + p.cancelledN.length,
                             nodesDeleted := c.s.nodesDeleted + p.cancelledN.length,
                             relsCreated := c.s.relsCreated + p.cancelledR.length,
                             relsDeleted := c.s.relsDeleted + p.cancelledR.length,
                             propsSet := c.s.propsSet + p.cancelledP } }
  else c

def stCreate (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.created = [] then some c
  else (o.createNodes c.g p.created).map fun g => { c with g := g, s := { c.s with nodesCreated := c.s.nodesCreated + p.created.length } }

def stRels (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.relTypes = [] then some c
  else (o.createRels c.g p.relsByType).map fun g => { c with g := g, s := { c.s with relsCreated := c.s.relsCreated + p.relTypes.length } }

/-- The types of `cancelled_relationships`, each once, in first-seen order
(the `FxHashSet` at pending.rs). -/
def cancelledTypes (p : P) : List Nat :=
  p.cancelledR.foldl (fun seen c => if c.2.1 ∈ seen then seen else seen ++ [c.2.1]) []

/-- #3461 (pending.rs): register the type of every cancelled edge, so a
type whose every edge a cascade cancelled is still in the schema. -/
def stCancelTypes (o : GOps G) (p : P) (c : CS G) : CS G :=
  { c with g := (cancelledTypes p).foldl o.registerType c.g }

def stLabels (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  let g3 := if p.setL = [] then c.g else o.setLabels c.g (flatten p.setL).1 (flatten p.setL).2
  -- `labels_removed += self.staged_labels_removed` (pending.rs, #3459)
  let s3 : Stats := { c.s with labelsRemoved := c.s.labelsRemoved + p.stagedRem }
  if p.remL = [] then some { c with g := g3, s := s3 }
  else some { c with g := o.removeLabels g3 (flatten p.remL).1 (flatten p.remL).2,
                     s := { s3 with labelsRemoved := s3.labelsRemoved + (flatten p.remL).1.length } }

def stNewN (o : GOps G) (p : P) (c : CS G) : CS G :=
  if p.newN = [] then c else
    let r := o.importNodeAttrs c.g p.newN; { c with g := r.1, s := { c.s with propsSet := c.s.propsSet + r.2 } }
def stExistN (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.existN = [] then some c else (o.setNodeAttrs c.g p.existN).map fun r =>
    { c with g := r.1, s := { c.s with propsSet := c.s.propsSet + r.2.2, propsRemoved := c.s.propsRemoved + r.2.1 } }
def stNewR (o : GOps G) (p : P) (c : CS G) : CS G :=
  if p.newR = [] then c else
    let r := o.importRelAttrs c.g p.newR; { c with g := r.1, s := { c.s with propsSet := c.s.propsSet + r.2 } }
def stExistR (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.existR = [] then some c else (o.setRelAttrs c.g p.existR).map fun r =>
    { c with g := r.1, s := { c.s with propsSet := c.s.propsSet + r.2.2, propsRemoved := c.s.propsRemoved + r.2.1 } }
def stAttrs (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  (stExistN o p (stNewN o p c)).bind fun c6 => stExistR o p (stNewR o p c6)

def stDelNodes (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.deletedN = [] then some c else (o.deleteNodes c.g p.deletedN).map fun g =>
    { c with g := g, s := { c.s with nodesDeleted := c.s.nodesDeleted + p.deletedN.length } }
/-- `explicit_rels = take(deleted_relationships)` happens before the cascade,
which is handed the explicit set for dedup. -/
def stImplicit (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.deletedN = [] then some c else (o.implicitEdges c.g p.deletedN p.deletedR).map fun r =>
    { c with g := r.1, s := { c.s with relsDeleted := c.s.relsDeleted + r.2.length }, imp := r.2 }
def stExplicit (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  if p.deletedR = [] then some c else (o.deleteRels c.g p.deletedR).map fun r =>
    { c with g := r.1, s := { c.s with relsDeleted := c.s.relsDeleted + r.2.length }, act := r.2 }
def stDelete (o : GOps G) (p : P) (c : CS G) : Option (CS G) :=
  (stDelNodes o p c).bind fun c9 => (stImplicit o p c9).bind (stExplicit o p)

/-- `Pending::commit` (:1362): once every write is done, `apply_index_writes` (:1465, once
for the whole `Commit`, since #3307) and then `enforce_constraints` (:1471, fn :1484) on that graph;
the index-document absorb (:1478) is `PD.absorb_spec`. -/
def finish (o : GOps G) (p : P) (c : CS G) : Option (P × G × Stats) :=
  let p' := { p with deletedR := c.imp.foldl sins [] ++ c.act }
  let g' := o.applyIndexWrites c.g
  if o.constraintsOk g' p' then some (p', g', c.s) else none

def commit (o : GOps G) (p : P) (g0 : G) (s0 : Stats) : Option (P × G × Stats) :=
  (stCreate o p (stCancelled p ⟨g0, s0, [], []⟩)).bind fun c1 => (stRels o p c1).bind fun c2 =>
    (stLabels o p (stCancelTypes o p c2)).bind fun c3 =>
    (stAttrs o p c3).bind fun c4 => (stDelete o p c4).bind (finish o p)

theorem stCreate_s (o : GOps G) (p : P) (c c' : CS G) (h : stCreate o p c = some c') :
    c'.s = { c.s with nodesCreated := c.s.nodesCreated + p.created.length } ∧ c'.imp = c.imp ∧ c'.act = c.act := by
  unfold stCreate at h; split at h
  · rename_i he; cases h; simp [he]
  · obtain ⟨g, -, rfl⟩ := Option.map_eq_some_iff.1 h; exact ⟨rfl, rfl, rfl⟩

theorem stRels_s (o : GOps G) (p : P) (c c' : CS G) (h : stRels o p c = some c') :
    c'.s = { c.s with relsCreated := c.s.relsCreated + p.relTypes.length } ∧ c'.imp = c.imp ∧ c'.act = c.act := by
  unfold stRels at h; split at h
  · rename_i he; cases h; simp [he]
  · obtain ⟨g, -, rfl⟩ := Option.map_eq_some_iff.1 h; exact ⟨rfl, rfl, rfl⟩

theorem stLabels_s (o : GOps G) (p : P) (c c' : CS G) (h : stLabels o p c = some c') :
    c'.s = { c.s with labelsRemoved := c.s.labelsRemoved + p.stagedRem + (p.remL.map (·.2.length)).sum } ∧
      c'.imp = c.imp ∧ c'.act = c.act := by
  have hf := (flatten_spec p.remL).1
  unfold stLabels at h; dsimp only at h; split at h
  · rename_i he; cases h; simp [he]
  · cases h; exact ⟨by rw [hf], rfl, rfl⟩

/-- Fields a step does not touch. -/
def Keeps (c c' : CS G) : Prop :=
  c'.s.nodesCreated = c.s.nodesCreated ∧ c'.s.relsCreated = c.s.relsCreated ∧
  c'.s.labelsRemoved = c.s.labelsRemoved ∧ c'.s.nodesDeleted = c.s.nodesDeleted ∧
  c'.s.relsDeleted = c.s.relsDeleted ∧ c'.imp = c.imp ∧ c'.act = c.act

theorem keeps_trans {c1 c2 c3 : CS G} (a : Keeps c1 c2) (b : Keeps c2 c3) : Keeps c1 c3 := by
  obtain ⟨a1, a2, a3, a4, a5, a6, a7⟩ := a; obtain ⟨b1, b2, b3, b4, b5, b6, b7⟩ := b
  exact ⟨b1.trans a1, b2.trans a2, b3.trans a3, b4.trans a4, b5.trans a5, b6.trans a6, b7.trans a7⟩

theorem stAttrs_s (o : GOps G) (p : P) (c c' : CS G) (h : stAttrs o p c = some c') : Keeps c c' := by
  have kn : ∀ c, Keeps c (stNewN o p c) := fun c => by unfold stNewN; split <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have kr : ∀ c, Keeps c (stNewR o p c) := fun c => by unfold stNewR; split <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have ke : ∀ c c', stExistN o p c = some c' → Keeps c c' := fun c c' h => by
    unfold stExistN at h; split at h
    · cases h; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have kx : ∀ c c', stExistR o p c = some c' → Keeps c c' := fun c c' h => by
    unfold stExistR at h; split at h
    · cases h; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  unfold stAttrs at h
  obtain ⟨c6, h6, h7⟩ := Option.bind_eq_some_iff.1 h
  exact keeps_trans (keeps_trans (kn c) (ke _ _ h6)) (keeps_trans (kr c6) (kx _ _ h7))

theorem stDelete_s (o : GOps G) (p : P) (c c' : CS G) (h : stDelete o p c = some c') (hi : c.imp = []) (ha : c.act = []) :
    c'.s.nodesCreated = c.s.nodesCreated ∧ c'.s.relsCreated = c.s.relsCreated ∧
    c'.s.labelsRemoved = c.s.labelsRemoved ∧ c'.s.nodesDeleted = c.s.nodesDeleted + p.deletedN.length ∧
    c'.s.relsDeleted = c.s.relsDeleted + c'.imp.length + c'.act.length := by
  unfold stDelete at h
  obtain ⟨c9, h9, h'⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c10, h10, h11⟩ := Option.bind_eq_some_iff.1 h'
  have e9 : c9.s.nodesCreated = c.s.nodesCreated ∧ c9.s.relsCreated = c.s.relsCreated ∧
      c9.s.labelsRemoved = c.s.labelsRemoved ∧ c9.s.nodesDeleted = c.s.nodesDeleted + p.deletedN.length ∧
      c9.s.relsDeleted = c.s.relsDeleted ∧ c9.imp = [] ∧ c9.act = [] := by
    unfold stDelNodes at h9; split at h9
    · rename_i he; cases h9; simp [he, hi, ha]
    · obtain ⟨g, -, rfl⟩ := Option.map_eq_some_iff.1 h9; exact ⟨rfl, rfl, rfl, rfl, rfl, hi, ha⟩
  have e10 : c10.s.nodesCreated = c.s.nodesCreated ∧ c10.s.relsCreated = c.s.relsCreated ∧
      c10.s.labelsRemoved = c.s.labelsRemoved ∧ c10.s.nodesDeleted = c.s.nodesDeleted + p.deletedN.length ∧
      c10.s.relsDeleted = c.s.relsDeleted + c10.imp.length ∧ c10.act = [] := by
    obtain ⟨a1, a2, a3, a4, a5, a6, a7⟩ := e9
    unfold stImplicit at h10; split at h10
    · cases h10; exact ⟨a1, a2, a3, a4, by simp [a5, a6], a7⟩
    · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h10
      exact ⟨a1, a2, a3, a4, by simp [a5], a7⟩
  obtain ⟨b1, b2, b3, b4, b5, b6⟩ := e10
  unfold stExplicit at h11; split at h11
  · cases h11; exact ⟨b1, b2, b3, b4, by simp [b5, b6]⟩
  · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h11
    exact ⟨b1, b2, b3, b4, by simp [b5] <;> omega⟩

theorem stCancelled_s (p : P) (c : CS G) :
    (stCancelled p c).s.nodesCreated = c.s.nodesCreated + p.cancelledN.length ∧
    (stCancelled p c).s.relsCreated = c.s.relsCreated + p.cancelledR.length ∧
    (stCancelled p c).s.labelsRemoved = c.s.labelsRemoved ∧
    (stCancelled p c).s.nodesDeleted = c.s.nodesDeleted + p.cancelledN.length ∧
    (stCancelled p c).s.relsDeleted = c.s.relsDeleted + p.cancelledR.length ∧
    (stCancelled p c).s.propsSet =
      c.s.propsSet + (if p.cancelledN = [] ∧ p.cancelledR = [] then 0 else p.cancelledP) ∧
    (stCancelled p c).imp = c.imp ∧ (stCancelled p c).act = c.act ∧ (stCancelled p c).g = c.g := by
  unfold stCancelled
  cases hn : p.cancelledN <;> cases hr : p.cancelledR <;> simp

/-- **`commit_spec`**. Since #3030 the cancelled nodes and relationships (created and deleted in
this segment) count as created and deleted. -/
theorem commit_spec (o : GOps G) (p : P) (g0 : G) (s0 : Stats) (r : P × G × Stats)
    (h : commit o p g0 s0 = some r) :
    r.2.2.nodesCreated = s0.nodesCreated + p.cancelledN.length + p.created.length ∧
    r.2.2.relsCreated = s0.relsCreated + p.cancelledR.length + p.relTypes.length ∧
    r.2.2.labelsRemoved = s0.labelsRemoved + p.stagedRem + (p.remL.map (·.2.length)).sum ∧
    r.2.2.nodesDeleted = s0.nodesDeleted + p.cancelledN.length + p.deletedN.length ∧
    (∃ imp act : List Nat, r.1.deletedR = imp.foldl sins [] ++ act ∧
      r.2.2.relsDeleted = s0.relsDeleted + p.cancelledR.length + imp.length + act.length) ∧
    r.1.deletedN = p.deletedN ∧ r.1.created = p.created ∧ o.constraintsOk r.2.1 r.1 = true := by
  unfold commit at h
  obtain ⟨c1, h1, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c2, h2, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c3, h3, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c4, h4, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c5, h5, h6⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨z1, z2, z3, z4, z5, -, z7, z8, -⟩ := stCancelled_s p (⟨g0, s0, [], []⟩ : CS G)
  obtain ⟨e1, i1, a1⟩ := stCreate_s o p _ c1 h1
  obtain ⟨e2, i2, a2⟩ := stRels_s o p _ c2 h2
  obtain ⟨e3, i3, a3⟩ := stLabels_s o p _ c3 h3
  simp only [stCancelTypes] at e3 i3 a3
  obtain ⟨f1, f2, f3, f4, f5, i4, a4⟩ := stAttrs_s o p _ c4 h4
  have hi : c4.imp = [] := by rw [i4, i3, i2, i1, z7]
  have ha : c4.act = [] := by rw [a4, a3, a2, a1, z8]
  obtain ⟨d1, d2, d3, d4, d5⟩ := stDelete_s o p _ c5 h5 hi ha
  unfold finish at h6
  dsimp only at h6
  split at h6
  · rename_i hok; cases h6
    simp only [e1, e2, e3] at f1 f2 f3 f4 f5
    simp only at z1 z2 z3 z4 z5
    refine ⟨by simp [d1, f1, z1], by simp [d2, f2, z2], by simp [d3, f3, z3], by simp [d4, f4, z4],
      ⟨c5.imp, c5.act, rfl, by simp [d5, f5, z5]⟩, rfl, rfl, hok⟩
  · cases h6

theorem stDelete_props (o : GOps G) (p : P) (c c' : CS G) (h : stDelete o p c = some c') :
    c'.s.propsSet = c.s.propsSet := by
  unfold stDelete at h
  obtain ⟨c9, h9, h'⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c10, h10, h11⟩ := Option.bind_eq_some_iff.1 h'
  have e9 : c9.s.propsSet = c.s.propsSet := by
    unfold stDelNodes at h9; split at h9
    · cases h9; rfl
    · obtain ⟨g, -, rfl⟩ := Option.map_eq_some_iff.1 h9; rfl
  have e10 : c10.s.propsSet = c9.s.propsSet := by
    unfold stImplicit at h10; split at h10
    · cases h10; rfl
    · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h10; rfl
  rw [← e9, ← e10]
  unfold stExplicit at h11; split at h11
  · cases h11; rfl
  · obtain ⟨r, -, rfl⟩ := Option.map_eq_some_iff.1 h11; rfl

/-- **`commit_cancelled_props`** (#3030): with no staged attributes left to import (e.g.
`CREATE (a:L {v: 1, w: 2}) DELETE a`, whose node's attrs were unwound into
`cancelled_properties`), `Properties set` is exactly the cancelled entities' properties.
The four emptiness premises `hn`, `he`, `hr`, `hx` are required: this does NOT show the additive
behaviour (cancelled properties plus the imported attribute maps) when cancelled entities
coexist with other attribute writes, so the `commit` COVERAGE row is CONDITIONAL on them. -/
theorem commit_cancelled_props (o : GOps G) (p : P) (g0 : G) (s0 : Stats) (r : P × G × Stats)
    (h : commit o p g0 s0 = some r) (hc : p.cancelledN ≠ [] ∨ p.cancelledR ≠ [])
    (hn : p.newN = []) (he : p.existN = []) (hr : p.newR = []) (hx : p.existR = []) :
    r.2.2.propsSet = s0.propsSet + p.cancelledP := by
  unfold commit at h
  obtain ⟨c1, h1, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c2, h2, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c3, h3, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c4, h4, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c5, h5, h6⟩ := Option.bind_eq_some_iff.1 h
  have z := (stCancelled_s p (⟨g0, s0, [], []⟩ : CS G)).2.2.2.2.2.1
  have hif : (if p.cancelledN = [] ∧ p.cancelledR = [] then 0 else p.cancelledP) = p.cancelledP := by
    rw [if_neg]; rintro ⟨a, b⟩; rcases hc with hc | hc <;> contradiction
  rw [hif] at z
  have e1 := congrArg Stats.propsSet (stCreate_s o p _ c1 h1).1
  have e2 := congrArg Stats.propsSet (stRels_s o p _ c2 h2).1
  have e3 := congrArg Stats.propsSet (stLabels_s o p _ c3 h3).1
  simp only [stCancelTypes] at e3
  have e4 : c4 = c3 := by
    simp only [stAttrs, stNewN, stExistN, stNewR, stExistR, hn, he, hr, hx, if_true,
      Option.bind_some] at h4
    exact (Option.some.inj h4).symm
  have e5 := stDelete_props o p _ c5 h5
  unfold finish at h6; dsimp only at h6
  split at h6
  · cases h6; simp only at e1 e2 e3 z ⊢; rw [e5, e4, e3, e2, e1, z]
  · cases h6

/-- The `properties_set` the four attribute stages of `Pending::commit` add, computed from the graph
alone: `import_node_attrs`' count, `set_nodes_attributes`' set count, `import_relationship_attrs`'
count, `set_relationships_attributes`' set count, each 0 when its map is empty (`none` = an `Err`). -/
def attrsSet (o : GOps G) (p : P) (g : G) : Option Nat :=
  let a : G × Nat := if p.newN = [] then (g, 0) else o.importNodeAttrs g p.newN
  (if p.existN = [] then some (a.1, 0) else (o.setNodeAttrs a.1 p.existN).map fun r => (r.1, r.2.2)).bind
    fun b =>
      let c : G × Nat := if p.newR = [] then (b.1, 0) else o.importRelAttrs b.1 p.newR
      (if p.existR = [] then some 0 else (o.setRelAttrs c.1 p.existR).map (·.2.2)).map
        fun d => a.2 + b.2 + c.2 + d

theorem stAttrs_props (o : GOps G) (p : P) (c c' : CS G) (h : stAttrs o p c = some c') :
    attrsSet o p c.g = some (c'.s.propsSet - c.s.propsSet) ∧ c.s.propsSet ≤ c'.s.propsSet := by
  unfold stAttrs at h
  obtain ⟨c6, h6, h7⟩ := Option.bind_eq_some_iff.1 h
  unfold attrsSet
  by_cases hn : p.newN = [] <;> by_cases he : p.existN = [] <;> by_cases hr : p.newR = [] <;>
    by_cases hx : p.existR = [] <;>
    simp only [stNewN, stExistN, stNewR, stExistR, hn, he, hr, hx, ite_true, ite_false,
      Option.some.injEq, Option.map_eq_some_iff] at h6 h7 ⊢ <;>
    first
    | (obtain ⟨r6, e6, rfl⟩ := h6) | (subst h6) | skip
  all_goals first
    | (obtain ⟨r7, e7, rfl⟩ := h7) | (subst h7) | skip
  all_goals simp_all [Option.bind] <;> omega

/-- **`commit_props_spec`** (#3030): `Properties set` is additive. A successful commit reports the
stats' `properties_set`, plus `cancelled_properties` when any node or relationship was cancelled
(the guard of the first block), plus exactly what the four attribute stages count (`attrsSet`, a
function of the graph alone), whatever other attribute writes the commit carries. -/
theorem commit_props_spec (o : GOps G) (p : P) (g0 : G) (s0 : Stats) (r : P × G × Stats)
    (h : commit o p g0 s0 = some r) :
    ∃ g3 k, attrsSet o p g3 = some k ∧
      r.2.2.propsSet = s0.propsSet + (if p.cancelledN = [] ∧ p.cancelledR = [] then 0 else p.cancelledP) + k := by
  unfold commit at h
  obtain ⟨c1, h1, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c2, h2, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c3, h3, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c4, h4, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c5, h5, h6⟩ := Option.bind_eq_some_iff.1 h
  have z := (stCancelled_s p (⟨g0, s0, [], []⟩ : CS G)).2.2.2.2.2.1
  have e1 := congrArg Stats.propsSet (stCreate_s o p _ c1 h1).1
  have e2 := congrArg Stats.propsSet (stRels_s o p _ c2 h2).1
  have e3 := congrArg Stats.propsSet (stLabels_s o p _ c3 h3).1
  simp only [stCancelTypes] at e3
  obtain ⟨ha, hle⟩ := stAttrs_props o p c3 c4 h4
  have e5 := stDelete_props o p _ c5 h5
  refine ⟨c3.g, _, ha, ?_⟩
  unfold finish at h6; dsimp only at h6
  split at h6
  · cases h6; simp only at e1 e2 e3 z ⊢; rw [e5]; rw [e3, e2, e1, z] at hle ⊢; omega
  · cases h6

theorem mem_foldl_cancelledTypes (l : List (Nat × Nat × Nat × Nat)) (seen : List Nat) (t : Nat) :
    t ∈ l.foldl (fun seen c => if c.2.1 ∈ seen then seen else seen ++ [c.2.1]) seen ↔
      t ∈ seen ∨ ∃ c ∈ l, c.2.1 = t := by
  induction l generalizing seen with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons]; rw [ih]
    split
    · constructor
      · rintro (h | ⟨c, hc, rfl⟩)
        · exact .inl h
        · exact .inr ⟨c, List.mem_cons_of_mem _ hc, rfl⟩
      · rintro (h | ⟨c, hc, rfl⟩)
        · exact .inl h
        · rcases List.mem_cons.mp hc with rfl | hc
          · exact .inl (by assumption)
          · exact .inr ⟨c, hc, rfl⟩
    · simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false]
      constructor
      · rintro ((h | rfl) | ⟨c, hc, rfl⟩)
        · exact .inl h
        · exact .inr ⟨x, .inl rfl, rfl⟩
        · exact .inr ⟨c, .inr hc, rfl⟩
      · rintro (h | ⟨c, (rfl | hc), rfl⟩)
        · exact .inl (.inl h)
        · exact .inl (.inr rfl)
        · exact .inr ⟨c, hc, rfl⟩

/-- Every cancelled relationship's type is in `cancelledTypes`. -/
theorem cancelledTypes_complete (p : P) (c : Nat × Nat × Nat × Nat) (hc : c ∈ p.cancelledR) :
    c.2.1 ∈ cancelledTypes p :=
  (mem_foldl_cancelledTypes p.cancelledR [] c.2.1).mpr (.inr ⟨c, hc, rfl⟩)

theorem foldl_registers (o : GOps G) (reg : G → Nat → Prop)
    (hreg : ∀ g t, reg (o.registerType g t) t) (hmono : ∀ g t u, reg g u → reg (o.registerType g t) u) :
    ∀ (ts : List Nat) (g : G) (u : Nat), (reg g u ∨ u ∈ ts) → reg (ts.foldl o.registerType g) u := by
  intro ts
  induction ts with
  | nil => intro g u h; simpa using h
  | cons t ts ih =>
    intro g u h
    apply ih
    rcases h with h | h
    · exact .inl (hmono _ _ _ h)
    · rcases List.mem_cons.mp h with rfl | h
      · exact .inl (hreg _ _)
      · exact .inr h

/-- **`stCancelTypes_registers`** (#3461, fix of #3447 `CancelledTypeRegistered`):
given get-or-create semantics for `get_type_id_mut` (it registers its type and
keeps every registered one), after the step every cancelled relationship's type
is registered, whether or not a surviving edge of that type exists. -/
theorem stCancelTypes_registers (o : GOps G) (reg : G → Nat → Prop)
    (hreg : ∀ g t, reg (o.registerType g t) t) (hmono : ∀ g t u, reg g u → reg (o.registerType g t) u)
    (p : P) (c : CS G) : ∀ x ∈ p.cancelledR, reg (stCancelTypes o p c).g x.2.1 := fun x hx =>
  foldl_registers o reg hreg hmono _ _ _ (.inr (cancelledTypes_complete p x hx))

/-- The step keeps every type already registered (by `create_relationships_bulk`). -/
theorem stCancelTypes_mono (o : GOps G) (reg : G → Nat → Prop)
    (hmono : ∀ g t u, reg g u → reg (o.registerType g t) u) (p : P) (c : CS G) (u : Nat)
    (h : reg c.g u) : reg (stCancelTypes o p c).g u := by
  unfold stCancelTypes
  generalize cancelledTypes p = ts
  induction ts generalizing c with
  | nil => exact h
  | cons t ts ih => exact ih { c with g := o.registerType c.g t } (hmono _ _ _ h)

/-! ## `node_has_changes` (pending.rs)

The O(1) guard the runtime uses to skip building the `get_node_labels` /
`get_node_attrs` copies: true iff the node is a key of one of the four staged maps
(`has` skips an empty map before hashing, which cannot change the answer: an empty map
has no key). When it is false, both overlays (`update_node_labels`, `update_node_attrs`)
are the identity. -/

/-- inner `fn has` (:788): `!m.is_empty() && m.contains_key(&id)`. -/
def hasKey {V : Type} (m : FMap V) (id : Nat) : Bool := !m.isEmpty && (fget m id).isSome

/-- `Pending::node_has_changes` (:784). -/
def nodeHasChanges (p : P) (id : Nat) : Bool :=
  hasKey p.setL id || hasKey p.remL id || hasKey p.newN id || hasKey p.existN id

/-- **`hasKey_eq`**: the empty-map short-cut changes nothing. -/
theorem hasKey_eq {V : Type} (m : FMap V) (id : Nat) : hasKey m id = (fget m id).isSome := by
  cases m with
  | nil => simp [hasKey, fget]
  | cons q m => simp [hasKey]

/-- **`nodeHasChanges_spec`**: true iff `id` is a key of `set_labels`, `remove_labels`,
`new_nodes_attrs` or `existing_nodes_attrs`. -/
theorem nodeHasChanges_spec (p : P) (id : Nat) :
    nodeHasChanges p id = true ↔
      ((fget p.setL id).isSome ∨ (fget p.remL id).isSome ∨ (fget p.newN id).isSome ∨
        (fget p.existN id).isSome) := by
  simp [nodeHasChanges, hasKey_eq, Bool.or_eq_true, or_assoc]

/-- **`nodeHasChanges_false_labels`**: no staged change ⇒ `update_node_labels` leaves the
committed label test untouched (`Labels.overlay` over empty staged sets is the matrix). -/
theorem nodeHasChanges_false_labels (p : P) (id : Nat) (h : nodeHasChanges p id = false)
    (C : Nat → Bool) (l : Nat) :
    Labels.overlay C ⟨(fget p.setL id).getD [], (fget p.remL id).getD []⟩ l = C l := by
  have h' : ¬ ((fget p.setL id).isSome ∨ (fget p.remL id).isSome ∨ (fget p.newN id).isSome ∨
      (fget p.existN id).isSome) := fun hh => by
    have := (nodeHasChanges_spec p id).mpr hh; rw [h] at this; cases this
  simp only [not_or, Option.not_isSome_iff_eq_none] at h'
  obtain ⟨h1, h2, -, -⟩ := h'
  simp [Labels.overlay, h1, h2]

/-- **`nodeHasChanges_false_attrs`**: no staged change ⇒ `update_node_attrs` is the identity. -/
theorem nodeHasChanges_false_attrs (p : P) (id : Nat) (h : nodeHasChanges p id = false)
    (nm : Nat → Option String) (o : OM) : updA nm p.newN p.existN id o = o := by
  have h' : ¬ ((fget p.setL id).isSome ∨ (fget p.remL id).isSome ∨ (fget p.newN id).isSome ∨
      (fget p.existN id).isSome) := fun hh => by
    have := (nodeHasChanges_spec p id).mpr hh; rw [h] at this; cases this
  simp only [not_or, Option.not_isSome_iff_eq_none] at h'
  obtain ⟨-, -, h3, h4⟩ := h'
  simp [updA, h3, h4]

/-- The guard is only sufficient, not necessary: a staged set of an already-committed
label changes nothing but still trips it. -/
theorem nodeHasChanges_overapprox :
    ∃ p : P, nodeHasChanges p 0 = true ∧
      ∀ l, Labels.overlay (fun _ => true) ⟨(fget p.setL 0).getD [], (fget p.remL 0).getD []⟩ l = true := by
  refine ⟨(⟨[], [], [], [], [], [], [], [], [], [], [], [], [(0, [1])], [], 0, 0⟩ : P), by decide, ?_⟩
  intro l; simp [Labels.overlay, fget]

/-- `(fget m id).isSome` is key membership. -/
theorem fget_isSome_eq {V : Type} (m : FMap V) (id : Nat) :
    (fget m id).isSome = decide (id ∈ m.map (·.1)) := by
  induction m with
  | nil => simp [fget]
  | cons q m ih =>
    by_cases h : q.1 = id
    · simp [fget, h]
    · simp [fget, h, ih, Ne.symm h]

/-- **`nodeHasChanges_eq_core`**: this project's model of `Pending::node_has_changes` is
proofs/runtime_core's `RuntimeCore.Accessors.nodeHasChanges` on the four staged maps' key sets,
so the guard theorems proved there (`differs_spec`, `not_differs_labels`, `not_differs_attrs`)
apply to it, and `nodeHasChanges_spec`/`_false_*` here to the same function. -/
theorem nodeHasChanges_eq_core (p : P) (id : Nat) :
    nodeHasChanges p id = RuntimeCore.Accessors.nodeHasChanges
      ⟨p.setL.map (·.1), p.remL.map (·.1), p.newN.map (·.1), p.existN.map (·.1)⟩ id := by
  simp [nodeHasChanges, RuntimeCore.Accessors.nodeHasChanges, hasKey_eq,
    RuntimeCore.Accessors.hasKey_eq, fget_isSome_eq]

end PendingCommit.PC
