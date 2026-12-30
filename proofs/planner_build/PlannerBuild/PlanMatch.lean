import PlannerBuild.Anchor
/-
# `plan_match`: per-component operator choice (mod.rs)

Inline maps are lowered once: `lowerInline_once` (a map is lowered at most once —
the `And(p, p)` duplicate is gone), `lowerInline_two_maps` (two maps on one alias are both
lowered), `stripNode_spec`/`stripRel_spec`/`stripEndpoints_spec`, `firstRel_lowers_from`/`_to`
and `chainRel_lowers_from`/`_to` (both endpoints lowered for every operator kind, bound or
not), `firstRel_edge_pred`/`chainRel_edge_pred` (a fixed hop's edge map is a Filter directly
above an operator that emits every parallel edge), `walk_keeps_edge_attrs`,
`firstRel_stripped`/`chainRel_stripped`/`planComp_stripped`/`planMatch_stripped`.

Expressions and the WHERE (`plan_filter`, FilterPlan.lean) are parameters;
operators are recorded with the relationship they traverse.
-/
namespace PlannerBuild.E

structure QN where
  alias : V
  labels : List String := []
  attrs : List (String × Ex) := []
  /-- Identity of the attrs map (`Arc::as_ptr(attrs)`), the third component of
  `lower_inline_attrs`'s key. No default: a literal must name an identity, because two distinct
  non-empty maps given the same one share a lowering key and the second is dropped (`0` is fine
  where `attrs = []`, which is never lowered). -/
  ptr : Nat

inductive Kind | fixed | varLen | shortest
  deriving DecidableEq

structure QR where
  alias : V
  named : Bool
  frm : QN
  to : QN
  kind : Kind := .fixed
  attrs : List (String × Ex) := []
  ptr : Nat
  /-- In `lifted_rels` (mod.rs): `lift_cross_entity_attrs` moved part of this edge's map
  into a Filter above the pattern (#2981). Set by `liftPattern`, never by a pattern literal. -/
  lifted : Bool := false

structure Comp where
  nodes : List QN
  rels : List QR
  paths : List (V × List V) := []

structure MSt where
  visited : List V
  verified : List (V × List String)

def MSt.bound (st : MSt) (v : V) : Bool := st.visited.contains v

/-! ## Label bookkeeping -/

def lookupV (m : List (V × List String)) (v : V) : List String :=
  match m.find? (fun p => p.1 == v) with
  | some p => p.2
  | none => []

-- RUST graph/src/planner/mod.rs `Planner::mark_labels_verified` [PROVEN] E.markLabels: unverified_after_mark, markLabels_mono; soundness vs graph: RemoveVerified.VerifiedSound (REMOVE never unmarks: bug3450_remove_keeps_verified_label, open #3450, property RemoveKeepsVerifiedSound)
/-- `mark_labels_verified`: no entry for an empty label list; else union in (the Rust also skips a
label repeated inside `labels`; the inputs are `OrderSet`s, so duplicate-free). -/
def markLabels (st : MSt) (v : V) (ls : List String) : MSt :=
  if ls.isEmpty then st
  else
    let old := lookupV st.verified v
    { st with verified := (v, old ++ ls.filter (fun l => !old.contains l)) :: st.verified }

def unverified (st : MSt) (n : QN) : List String :=
  n.labels.filter fun l => !(lookupV st.verified n.alias).contains l

theorem lookupV_cons_self (m : List (V × List String)) (v : V) (ls : List String) :
    lookupV ((v, ls) :: m) v = ls := by simp [lookupV]

theorem lookupV_cons_other (m : List (V × List String)) (v w : V) (ls : List String) (h : w ≠ v) :
    lookupV ((v, ls) :: m) w = lookupV m w := by
  simp only [lookupV, List.find?_cons]
  have : (v == w) = false := by rw [beq_eq_false_iff_ne]; exact fun e => h e.symm
  simp [this]

/-- After marking, the marked labels are verified… -/
theorem unverified_after_mark (st : MSt) (n : QN) (h : n.labels ≠ []) :
    unverified (markLabels st n.alias n.labels) n = [] := by
  unfold markLabels unverified
  have : n.labels.isEmpty = false := by cases hl : n.labels <;> simp_all
  simp only [this, Bool.false_eq_true, ↓reduceIte, lookupV_cons_self]
  rw [List.filter_eq_nil_iff]
  intro l hl
  by_cases hc : (lookupV st.verified n.alias).contains l <;> simp [hl]

/-- …and what was verified stays verified. -/
theorem markLabels_mono (st : MSt) (v w : V) (ls : List String) (l : String)
    (h : (lookupV st.verified w).contains l) : (lookupV (markLabels st v ls).verified w).contains l := by
  unfold markLabels
  split
  · exact h
  · by_cases hw : w = v
    · subst hw; simp only [lookupV_cons_self]; simp_all
    · simp only [lookupV_cons_other _ _ _ _ hw]; exact h

-- RUST graph/src/planner/mod.rs `Planner::unverified_labels` [PROVEN] E.unverified_spec, unverified_mark_self
theorem unverified_spec (st : MSt) (n : QN) (l : String) :
    l ∈ unverified st n ↔ l ∈ n.labels ∧ ¬ (lookupV st.verified n.alias).contains l := by
  simp [unverified]

/-! ## Operators -/

inductive MP
  | arg
  | allScan (n : QN) (cs : List MP)
  | labelScan (n : QN) (cs : List MP)
  | filter (e : Ex) (c : MP)
  | pathB (ps : List (V × List V)) (c : MP)
  | cvlt (r : QR) (expandInto : Bool) (pathVar : Option V) (cs : List MP)
  | shortest (r : QR) (cs : List MP)
  | expandInto (r : QR) (emit : Bool) (cs : List MP)
  | condTr (r : QR) (emit : Bool) (cs : List MP)
  | cp (cs : List MP)

def scanOf (n : QN) : MP := if n.labels.isEmpty then .allScan n [] else .labelScan n []

/-- A scan on top of `res` (#3102: `tree!(IR::AllNodeScan(..), res)`, mod.rs). -/
def scanOn (n : QN) (res : MP) : MP := if n.labels.isEmpty then .allScan n [res] else .labelScan n [res]

def withF : Option Ex → MP → MP
  | some e, c => .filter e c
  | none, c => c

/-- `emit_relationship`: a named edge, one whose attrs were lifted (#2981), or one a named path
lists (by id only, mod.rs). -/
def emitRel (c : Comp) (r : QR) : Bool :=
  r.named || r.lifted || c.paths.any fun p => p.2.any fun v => v.id == r.alias.id

/-- Strip the inline-attribute filters: the operator actually chosen. -/
def MP.core : MP → MP
  | .filter _ c => c.core
  | p => p

/-- The stack of `Filter`s above the operator, top first. -/
def MP.peel : MP → List Ex
  | .filter e c => e :: c.peel
  | _ => []

theorem core_withF (f : Option Ex) (c : MP) : (withF f c).core = c.core := by
  cases f <;> rfl

theorem peel_withF (f : Option Ex) (c : MP) : (withF f c).peel = f.toList ++ c.peel := by
  cases f <;> rfl

def MP.isCtEi : MP → Bool
  | .expandInto .. | .condTr .. => true
  | _ => false

/-! ## Lowering inline attributes once -/

/-- `lowered_attrs` (mod.rs): (alias id, scope, attrs-map identity) already lowered. -/
abbrev LW := List (Nat × Nat × Nat)

def lwKey (alias : V) (ptr : Nat) : Nat × Nat × Nat := (alias.id, alias.scope, ptr)

-- RUST graph/src/planner/mod.rs `lower_inline_attrs` [PROVEN] E.lowerInline: lowerInline_fresh, lowerInline_once (at most once per (alias, map)), lowerInline_two_maps (identity, not equality), lowerInline_mem/_mono/_other
/-- `lower_inline_attrs` (mod.rs): `HashSet::insert` returns false on a repeat → `None`;
otherwise the key is recorded and the map is lowered with `inline_attrs_to_filter`. -/
def lowerInline (lw : LW) (alias : V) (attrs : List (String × Ex)) (ptr : Nat) : Option Ex × LW :=
  if lw.contains (lwKey alias ptr) then (none, lw)
  else (inlineAttrsToFilter alias attrs, lw ++ [lwKey alias ptr])

def lowerN (lw : LW) (n : QN) : Option Ex × LW := lowerInline lw n.alias n.attrs n.ptr

theorem lowerInline_fresh (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat)
    (h : lw.contains (lwKey a p) = false) :
    lowerInline lw a as p = (inlineAttrsToFilter a as, lw ++ [lwKey a p]) := by
  simp only [lowerInline, h, Bool.false_eq_true, ↓reduceIte]

theorem lowerInline_mem (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat) :
    (lowerInline lw a as p).2.contains (lwKey a p) = true := by
  cases h : lw.contains (lwKey a p)
  · simp only [lowerInline, h, Bool.false_eq_true, ↓reduceIte, List.contains_append,
      List.contains_cons, beq_self_eq_true, Bool.true_or, Bool.or_true]
  · simp only [lowerInline, h, ↓reduceIte]

theorem lowerInline_of_mem (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat)
    (h : lw.contains (lwKey a p) = true) : lowerInline lw a as p = (none, lw) := by
  simp only [lowerInline, h, ↓reduceIte]

/-- A map is lowered **at most once**: a second request for the same (alias, map) yields nothing. -/
theorem lowerInline_once (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat) :
    (lowerInline (lowerInline lw a as p).2 a as p).1 = none := by
  rw [lowerInline_of_mem _ _ _ _ (lowerInline_mem lw a as p)]

theorem lowerInline_mono (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat) (k : Nat × Nat × Nat)
    (h : lw.contains k = true) : (lowerInline lw a as p).2.contains k = true := by
  cases h' : lw.contains (lwKey a p)
  · simp only [lowerInline, h', Bool.false_eq_true, ↓reduceIte, List.contains_append, h,
      Bool.true_or]
  · simp only [lowerInline, h', ↓reduceIte, h]

theorem lowerInline_other (lw : LW) (a : V) (as : List (String × Ex)) (p : Nat) (k : Nat × Nat × Nat)
    (hk : k ≠ lwKey a p) : (lowerInline lw a as p).2.contains k = lw.contains k := by
  cases h' : lw.contains (lwKey a p)
  · have : (k == lwKey a p) = false := by simpa using hk
    simp only [lowerInline, h', Bool.false_eq_true, ↓reduceIte, List.contains_append,
      List.contains_cons, List.contains_nil, Bool.or_false, this]
  · simp only [lowerInline, h', ↓reduceIte]

/-- Identity, not equality: two distinct maps on one alias are both lowered
(`(a {x:1})-->(c), (a {x:2})-->(d)`). -/
theorem lowerInline_two_maps (a : V) (as bs : List (String × Ex)) (p q : Nat) (hpq : p ≠ q) :
    (lowerInline (lowerInline [] a as p).2 a bs q).1 = inlineAttrsToFilter a bs := by
  have : (lowerInline [] a as p).2.contains (lwKey a q) = false := by
    rw [lowerInline_other _ _ _ _ _ (by simp [lwKey]; exact fun h => hpq h.symm)]; rfl
  rw [lowerInline_fresh _ _ _ _ this]

-- RUST graph/src/planner/mod.rs `strip_node_attrs` [PROVEN] E.stripNode: stripNode_spec (attrs [], alias/labels/map identity kept), stripNode_self (same node when nothing to strip)
/-- `strip_node_attrs` (mod.rs): the same node when there is nothing to strip. -/
def stripNode (n : QN) : QN := if n.attrs.isEmpty then n else { n with attrs := [] }

-- RUST graph/src/planner/mod.rs `strip_rel_attrs` [PROVEN] E.stripRel: stripRel_spec (edge and endpoint attrs [], alias/named/kind, endpoint alias/labels and the attrs-map identities kept; the model's QR carries no relationship types, direction, hop bounds or all_shortest_paths, so those are outside the claim)
/-- `strip_rel_attrs` (mod.rs). `Arc::ptr_eq(&from, &rel.from)` holds exactly when
`strip_node_attrs` returned its argument, i.e. when `from` has no attrs (`stripNode_self`). -/
def stripRel (r : QR) : QR :=
  if r.attrs.isEmpty && r.frm.attrs.isEmpty && r.to.attrs.isEmpty then r
  else { r with attrs := [], frm := stripNode r.frm, to := stripNode r.to }

-- RUST graph/src/planner/mod.rs `strip_endpoint_attrs` [PROVEN] E.stripEndpoints: stripEndpoints_spec (edge attrs kept, endpoint attrs [], same fields as stripRel_spec kept; relationship types/direction/hop bounds not modelled), walk_keeps_edge_attrs
/-- `strip_endpoint_attrs` (mod.rs): the walks keep their edge's own attrs. -/
def stripEndpoints (r : QR) : QR :=
  if r.frm.attrs.isEmpty && r.to.attrs.isEmpty then r
  else { r with frm := stripNode r.frm, to := stripNode r.to }

theorem stripNode_self (n : QN) (h : n.attrs = []) : stripNode n = n := by simp [stripNode, h]

theorem stripNode_spec (n : QN) :
    (stripNode n).attrs = [] ∧ (stripNode n).alias = n.alias ∧ (stripNode n).labels = n.labels ∧
    (stripNode n).ptr = n.ptr := by
  unfold stripNode; split <;> simp_all

theorem stripRel_spec (r : QR) :
    (stripRel r).attrs = [] ∧ (stripRel r).frm.attrs = [] ∧ (stripRel r).to.attrs = [] ∧
    (stripRel r).alias = r.alias ∧ (stripRel r).named = r.named ∧ (stripRel r).kind = r.kind ∧
    (stripRel r).frm.alias = r.frm.alias ∧ (stripRel r).to.alias = r.to.alias ∧
    (stripRel r).frm.labels = r.frm.labels ∧ (stripRel r).to.labels = r.to.labels ∧
    (stripRel r).ptr = r.ptr ∧ (stripRel r).frm.ptr = r.frm.ptr ∧ (stripRel r).to.ptr = r.to.ptr := by
  unfold stripRel
  split
  · rename_i h; simp only [Bool.and_eq_true, List.isEmpty_iff] at h; simp [h]
  · simp [(stripNode_spec r.frm), (stripNode_spec r.to)]

theorem stripEndpoints_spec (r : QR) :
    (stripEndpoints r).attrs = r.attrs ∧ (stripEndpoints r).frm.attrs = [] ∧
    (stripEndpoints r).to.attrs = [] ∧ (stripEndpoints r).alias = r.alias ∧
    (stripEndpoints r).named = r.named ∧ (stripEndpoints r).kind = r.kind ∧
    (stripEndpoints r).frm.alias = r.frm.alias ∧ (stripEndpoints r).to.alias = r.to.alias ∧
    (stripEndpoints r).frm.labels = r.frm.labels ∧ (stripEndpoints r).to.labels = r.to.labels ∧
    (stripEndpoints r).ptr = r.ptr ∧ (stripEndpoints r).frm.ptr = r.frm.ptr ∧
    (stripEndpoints r).to.ptr = r.to.ptr := by
  unfold stripEndpoints
  split
  · rename_i h; simp only [Bool.and_eq_true, List.isEmpty_iff] at h; simp [h]
  · simp [(stripNode_spec r.frm), (stripNode_spec r.to)]

/-! ## Stripped plans: no operator carries a predicate-position inline map -/

/-- Scans and fixed-length operators carry no inline attrs at all; walks carry only
their edge's own (they prune per edge with them). This is what
`optimizer/references.rs` relies on when it treats these operators as reading
nothing (proofs/optimizer_rewrites `References.refsNew_complete`). -/
def MP.stripped : MP → Bool
  | .arg => true
  | .allScan n cs | .labelScan n cs => n.attrs.isEmpty && strippedL cs
  | .filter _ c | .pathB _ c => c.stripped
  | .cvlt r _ _ cs | .shortest r cs => r.frm.attrs.isEmpty && r.to.attrs.isEmpty && strippedL cs
  | .expandInto r _ cs | .condTr r _ cs =>
      r.attrs.isEmpty && r.frm.attrs.isEmpty && r.to.attrs.isEmpty && strippedL cs
  | .cp cs => strippedL cs
where
  strippedL : List MP → Bool
    | [] => true
    | c :: cs => c.stripped && strippedL cs

theorem stripped_withF (f : Option Ex) (c : MP) : (withF f c).stripped = c.stripped := by
  cases f <;> rfl

theorem scanOf_stripNode (n : QN) : (scanOf (stripNode n)).stripped = true := by
  unfold scanOf; split <;> simp [MP.stripped, MP.stripped.strippedL, (stripNode_spec n).1]

theorem scanOn_stripped (n : QN) (res : MP) (h : n.attrs.isEmpty = true) (hr : res.stripped = true) :
    (scanOn n res).stripped = true := by
  unfold scanOn; split <;> simp [MP.stripped, MP.stripped.strippedL, h, hr]

/-! ## Relationship order -/

def tier (r : QR) : Nat :=
  match r.kind with
  | .fixed => 0
  | .varLen => 1
  | .shortest => 2

/-- `(base, has_bound, unfiltered)` (mod.rs); `has_bound` is 0 when an endpoint is
bound; `unfiltered` only distinguishes hops leaving a bound node. `base` is shifted by one from the
Rust's `i32` (-1 for the promoted walk `lead`, #3593; then fixed 0, var-length 1, shortest 2), and
the WHERE variables are keyed by `(id, scope)` since #3593. -/
def relKey (st : MSt) (filterVars : List V) (lead : Option V) (r : QR) : Nat × Nat × Nat :=
  let base := if r.kind = .shortest then tier r + 1
    else if lead = some r.alias then 0 else tier r + 1
  let hb := if st.bound r.frm.alias || st.bound r.to.alias then 0 else 1
  let unf := if hb = 0 then
      (if [r.frm, r.to].any (fun n => !n.attrs.isEmpty || filterVars.contains n.alias) then 0 else 1)
    else 0
  (base, hb, unf)

def keyLe (a b : Nat × Nat × Nat) : Bool :=
  a.1 < b.1 || (a.1 == b.1 && (a.2.1 < b.2.1 || (a.2.1 == b.2.1 && a.2.2 ≤ b.2.2)))

def sortRels (st : MSt) (fv : List V) (lead : Option V) (rs : List QR) : List QR :=
  rs.mergeSort fun a b => keyLe (relKey st fv lead a) (relKey st fv lead b)

theorem keyLe_trans (a b c : Nat × Nat × Nat) (h1 : keyLe a b = true) (h2 : keyLe b c = true) :
    keyLe a c = true := by
  obtain ⟨a1, a2, a3⟩ := a; obtain ⟨b1, b2, b3⟩ := b; obtain ⟨c1, c2, c3⟩ := c
  simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at *
  omega

theorem keyLe_total (a b : Nat × Nat × Nat) : (keyLe a b || keyLe b a) = true := by
  obtain ⟨a1, a2, a3⟩ := a; obtain ⟨b1, b2, b3⟩ := b
  simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  omega

/-- The order is a permutation, sorted by key: the promoted walk (#3593) first, then fixed-length
hops, then variable-length, then shortest paths; within a tier, hops touching a bound node first
(mod.rs). -/
theorem sortRels_spec (st : MSt) (fv : List V) (lead : Option V) (rs : List QR) :
    (sortRels st fv lead rs).Perm rs ∧
    (sortRels st fv lead rs).Pairwise
      (fun a b => keyLe (relKey st fv lead a) (relKey st fv lead b) = true) := by
  refine ⟨List.mergeSort_perm _ _, ?_⟩
  exact List.pairwise_mergeSort
    (fun a b c h1 h2 => keyLe_trans (relKey st fv lead a) (relKey st fv lead b) (relKey st fv lead c) h1 h2)
    (fun a b => keyLe_total (relKey st fv lead a) (relKey st fv lead b)) rs

/-- Fixed-length, then variable-length, then shortest: every hop but the promoted walk keeps its
tier, and the promoted walk precedes them all (`sortRels_lead_first`). -/
theorem sortRels_tiers (st : MSt) (fv : List V) (lead : Option V) (rs : List QR) :
    (sortRels st fv lead rs).Pairwise
      (fun a b => lead ≠ some b.alias → tier a ≤ tier b ∨ lead = some a.alias) := by
  apply (sortRels_spec st fv lead rs).2.imp
  intro a b h hb
  by_cases ha : lead = some a.alias
  · exact Or.inr ha
  · left
    simp only [keyLe, relKey, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    simp only [ha, hb, if_false, ite_self] at h
    have : tier a + 1 ≤ tier b + 1 := by
      revert h; split <;> split <;> omega
    omega

/-- Without a promoted walk: the pre-#3593 statement, fixed-length < variable-length < shortest. -/
theorem sortRels_tiers_none (st : MSt) (fv : List V) (rs : List QR) :
    (sortRels st fv none rs).Pairwise (fun a b => tier a ≤ tier b) :=
  (sortRels_tiers st fv none rs).imp fun h => (h (by simp)).resolve_right (by simp)

/-- **PROVEN** (#3593): the promoted walk sorts before every other hop. -/
theorem sortRels_lead_first (st : MSt) (fv : List V) (x : V) (rs : List QR) :
    (sortRels st fv (some x) rs).Pairwise
      (fun a b => b.alias = x → b.kind ≠ .shortest → a.alias = x) := by
  apply (sortRels_spec st fv (some x) rs).2.imp
  intro a b h hb hk
  subst hb
  refine Decidable.byContradiction fun ha => ?_
  have ha' : some b.alias ≠ some a.alias := by simpa [eq_comm] using ha
  simp only [keyLe, relKey, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  simp only [hk, ha', if_false, if_true] at h
  revert h; split <;> omega

/-! ## The first relationship of a component -/

def visit (st : MSt) (r : QR) : MSt :=
  let st := { st with visited := st.visited ++ [r.frm.alias, r.to.alias, r.alias] }
  markLabels (markLabels st r.frm.alias r.frm.labels) r.to.alias r.to.labels

def isWalk (r : QR) : Bool := r.kind != .fixed

/-- The pattern the operator embeds (mod.rs). -/
def opRel (r : QR) : QR := if isWalk r then stripEndpoints r else stripRel r

/-- The edge predicate (mod.rs): walks never get one. -/
def edgePred (lw : LW) (r : QR) : Option Ex × LW :=
  if isWalk r then (none, lw) else lowerInline lw r.alias r.attrs r.ptr

/-- `emit_rel(relationship) || edge_pred.is_some()`. -/
def opEmit (c : Comp) (lw : LW) (r : QR) : Bool := emitRel c r || (edgePred lw r).1.isSome

/-- The operator of the first hop (mod.rs), before any Filter. -/
def firstOp (st : MSt) (c : Comp) (lw : LW) (r : QR) : MP :=
  match r.kind with
  | .shortest => .shortest (opRel r) []
  | .varLen =>
    if st.bound r.frm.alias then
      .cvlt (opRel r) (r.frm.alias.id != r.to.alias.id && st.bound r.to.alias) none []
    else .cvlt (opRel r) false none [scanOf (opRel r).frm]
  | .fixed =>
    if r.frm.alias.id = r.to.alias.id then
      .expandInto (opRel r) (opEmit c lw r)
        (if st.bound r.frm.alias then [] else [scanOf (opRel r).frm])
    else if st.bound r.frm.alias && st.bound r.to.alias then .expandInto (opRel r) (opEmit c lw r) []
    else .condTr (opRel r) (opEmit c lw r) []

/-- Edge Filter on a CondTraverse/ExpandInto (mod.rs), then both endpoints'
inline attrs, `to` then `from`, **whether or not they are bound** (mod.rs). -/
def topFilters (lw : LW) (r : QR) (op : MP) : MP × LW :=
  let (ep, lw) := edgePred lw r
  let res := if op.isCtEi then withF ep op else op
  let (ft, lw) := lowerN lw r.to
  let res := withF ft res
  let (ff, lw) := lowerN lw r.frm
  (withF ff res, lw)

def firstRel (st : MSt) (c : Comp) (lw : LW) (r : QR) : MP × LW :=
  topFilters lw r (firstOp st c lw r)

/-- The operator chosen for the first hop (attribute filters stripped). -/
theorem firstOp_isCtEi (st : MSt) (c : Comp) (lw : LW) (r : QR) :
    (firstOp st c lw r).isCtEi = (r.kind == .fixed) := by
  unfold firstOp
  cases hk : r.kind <;> by_cases h1 : st.bound r.frm.alias <;> by_cases h2 : st.bound r.to.alias <;>
    by_cases h3 : r.frm.alias.id = r.to.alias.id <;> simp [h1, h2, h3, MP.isCtEi]

theorem firstOp_core (st : MSt) (c : Comp) (lw : LW) (r : QR) :
    (firstOp st c lw r).core = firstOp st c lw r := by
  unfold firstOp
  cases hk : r.kind <;> by_cases h1 : st.bound r.frm.alias <;> by_cases h2 : st.bound r.to.alias <;>
    by_cases h3 : r.frm.alias.id = r.to.alias.id <;> simp [h1, h2, h3, MP.core]

theorem topFilters_core (lw : LW) (r : QR) (op : MP) : (topFilters lw r op).1.core = op.core := by
  unfold topFilters
  cases op.isCtEi <;> simp [core_withF]

-- RUST graph/src/planner/mod.rs `Planner::plan_match` [PROVEN] E.firstRel_core/chainRel_core (operator table firstOp/chainOp), chainRel_selfloop_unbound (#2999 fixed by #3102: ExpandInto(Scan(res))), orderRels_perm/orderRels_eq_reference (self_loops_after_binders call, mod.rs:1917), sortRels_spec/tiers, planComp_binds, labelStep_spec/verifies, nodeOnly_*, elide_*, planMatch_join/cp; #2390: firstRel_/chainRel_lowers_from/_to, firstRel_/chainRel_edge_pred, walk_keeps_edge_attrs, planComp_stripped/planMatch_stripped; Match.selfloop_scan_keeps_chain; #3335: bound filters as Filter(and_of(bound_filters)) (planMatch, planMatch_join; meaning AndOf.tv_andOf); PathBind: BindsAllPaths refuted for a named path over a bound node-only component (nodeOnly_bound_no_paths, boundNode_path_not_built; bugs #2311/#2727/#2737/#2743/#2744/#2725: bug2311_optional_path_null, bug2737_optional_path_null, bug2743_bound_path_drops_rows, bug2744_bound_path_unfed_argument, bug2727_alias_path_drops_rows, bug2725_call_then_bound_path_loses_var); unbound case unbound_path_built; #2981 cross-entity inline attrs lifted to filters (planMatch = planFrom over Lift.liftPattern; QR.lifted emits the edge): planMatch_nolift, planMatch_join_nolift, q2923_lifted, q2923_bound_not_lifted, lifted_rel_emitted, PathBind.planMatch_nodeOnly (keepNode); #3593 promoted walk (orderRels st fv lead = selfLoopsAfterBinders ∘ leadOrder ∘ sortRels): leadingWalk_spec, sortRels_lead_first, sortRels_tiers (sortRels_tiers_none = pre-#3593 statement), leadOrder_spec, leadOrder_perm, outwardGo_outward, planOrder_lead, ex2558_walk_leads (planComp/planMatch over WI, WI.forClause)
/-- The operator chosen for the first hop (attribute filters stripped): `firstOp`'s table. -/
theorem firstRel_core (st : MSt) (c : Comp) (lw : LW) (r : QR) :
    (firstRel st c lw r).1.core = firstOp st c lw r := by
  rw [firstRel, topFilters_core, firstOp_core]

theorem edgePred_lw (lw : LW) (r : QR) (k : Nat × Nat × Nat) (h : lw.contains k = true) :
    (edgePred lw r).2.contains k = true := by
  unfold edgePred; split
  · exact h
  · exact lowerInline_mono _ _ _ _ _ h

/-- The filters stacked above the operator, top first: `from`'s, `to`'s, then the edge's
(fixed-length only). -/
theorem topFilters_peel (lw : LW) (r : QR) (op : MP) (hop : op.peel = []) :
    (topFilters lw r op).1.peel =
      (lowerN (lowerN (edgePred lw r).2 r.to).2 r.frm).1.toList ++
      (lowerN (edgePred lw r).2 r.to).1.toList ++
      (if op.isCtEi then (edgePred lw r).1.toList else []) := by
  unfold topFilters
  cases op.isCtEi <;> simp [peel_withF, hop]

theorem firstOp_peel (st : MSt) (c : Comp) (lw : LW) (r : QR) : (firstOp st c lw r).peel = [] := by
  unfold firstOp
  cases hk : r.kind <;> by_cases h1 : st.bound r.frm.alias <;> by_cases h2 : st.bound r.to.alias <;>
    by_cases h3 : r.frm.alias.id = r.to.alias.id <;> simp [h1, h2, h3, MP.peel]

/-- **#2390's fix.** Both endpoints' inline attrs become Filters above the first hop for every
operator kind and whether or not the endpoint was bound by an earlier clause — as long as
that (alias, map) was not already lowered in this clause. Before #2390 a bound `from` of a
var-length / shortest-path hop got none. -/
theorem firstRel_lowers_from (st : MSt) (c : Comp) (lw : LW) (r : QR) (f : Ex)
    (hk : (lowerN (edgePred lw r).2 r.to).2.contains (lwKey r.frm.alias r.frm.ptr) = false)
    (hf : inlineAttrsToFilter r.frm.alias r.frm.attrs = some f) :
    f ∈ (firstRel st c lw r).1.peel := by
  unfold firstRel
  rw [topFilters_peel _ _ _ (firstOp_peel st c lw r)]
  simp only [lowerN] at hk ⊢
  rw [lowerInline_fresh _ _ _ _ hk, hf]; simp

theorem firstRel_lowers_to (st : MSt) (c : Comp) (lw : LW) (r : QR) (f : Ex)
    (hk : (edgePred lw r).2.contains (lwKey r.to.alias r.to.ptr) = false)
    (hf : inlineAttrsToFilter r.to.alias r.to.attrs = some f) :
    f ∈ (firstRel st c lw r).1.peel := by
  unfold firstRel
  rw [topFilters_peel _ _ _ (firstOp_peel st c lw r)]
  simp only [lowerN] at hk ⊢
  rw [lowerInline_fresh _ _ _ _ hk, hf]; simp

/-- A fixed-length hop with an inline edge map: the predicate is a Filter right above the
operator, and the operator is told to emit every parallel edge (`emit_relationship`), so the
Filter can test each one (mod.rs). -/
theorem firstRel_edge_pred (st : MSt) (c : Comp) (lw : LW) (r : QR) (f : Ex)
    (hfix : r.kind = .fixed) (hk : lw.contains (lwKey r.alias r.ptr) = false)
    (hf : inlineAttrsToFilter r.alias r.attrs = some f) :
    f ∈ (firstRel st c lw r).1.peel ∧ opEmit c lw r = true := by
  have he : edgePred lw r = (some f, lw ++ [lwKey r.alias r.ptr]) := by
    simp [edgePred, isWalk, hfix, lowerInline_fresh _ _ _ _ hk, hf]
  refine ⟨?_, by simp [opEmit, he]⟩
  unfold firstRel
  rw [topFilters_peel _ _ _ (firstOp_peel st c lw r), firstOp_isCtEi, he]
  simp [hfix]

/-- A walk keeps its edge's own attrs on the pattern (it prunes per edge) and gets no edge Filter. -/
theorem walk_keeps_edge_attrs (lw : LW) (r : QR) (h : isWalk r = true) :
    (opRel r).attrs = r.attrs ∧ (opRel r).frm.attrs = [] ∧ (opRel r).to.attrs = [] ∧
    (edgePred lw r).1 = none := by
  simp [opRel, edgePred, h, stripEndpoints_spec]

theorem opRel_stripped (r : QR) :
    (opRel r).frm.attrs = [] ∧ (opRel r).to.attrs = [] ∧ (isWalk r = false → (opRel r).attrs = []) := by
  unfold opRel; split
  · rename_i h; exact ⟨(stripEndpoints_spec r).2.1, (stripEndpoints_spec r).2.2.1, by simp [h]⟩
  · exact ⟨(stripRel_spec r).2.1, (stripRel_spec r).2.2.1, fun _ => (stripRel_spec r).1⟩

theorem topFilters_stripped (lw : LW) (r : QR) (op : MP) :
    (topFilters lw r op).1.stripped = op.stripped := by
  unfold topFilters
  cases op.isCtEi <;> simp [stripped_withF]

/-- Every operator of the first hop carries a stripped pattern. -/
theorem firstRel_stripped (st : MSt) (c : Comp) (lw : LW) (r : QR) :
    (firstRel st c lw r).1.stripped = true := by
  unfold firstRel; rw [topFilters_stripped]
  obtain ⟨h1, h2, h3⟩ := opRel_stripped r
  have hs : (scanOf (opRel r).frm).stripped = true := by
    unfold scanOf; split <;> simp [MP.stripped, MP.stripped.strippedL, h1]
  have h3' : r.kind = .fixed → (opRel r).attrs = [] := fun hk => h3 (by simp [isWalk, hk])
  unfold firstOp
  cases hk : r.kind <;> by_cases hb1 : st.bound r.frm.alias <;> by_cases hb2 : st.bound r.to.alias <;>
    by_cases h4 : r.frm.alias.id = r.to.alias.id <;>
    simp [hb1, hb2, h4, MP.stripped, MP.stripped.strippedL, h1, h2, hs, h3', hk]

def xOne : Ex := .node (.const (.int 1)) []
end PlannerBuild.E
