import PendingCommit.PendingAttrs
/-
# `Pending` bookkeeping (pending.rs: `struct Pending` and its accessors)

The struct with every field as a finite set (`RoaringTreemap`: a duplicate-free
list) or finite map (`FxHashMap`: `PA.FMap`), and each accessor/mutator as a
function on it. Relationship type names (`ArcStr`) are `Nat`s.

* attribute staging, generic over node/relationship (`stageOne`, `stageAll`,
  `clearA`, `getA`, `updA`): `setAttr_spec` (the staged list becomes
  `Props.upsert old k v`, validation error leaves `Pending` unchanged),
  `setAttrs_spec`, `clearA_spec`, `getA_spec` (new-entity map first, the
  `has_*_attrs` short-cut changes nothing), `updA_spec` (overlay of the staged
  list on the committed map, last write per name, `Null` removes).
* sets: `created_nodes`, `deleted_*`, `is_*`, `has_*` — membership lemmas.
* created relationships: `RelInv` (`created_rel_types` is exactly the index of
  `created_rels_by_type`, rel ids unique) is kept by `created_relationship`
  (fresh id) and `remove_pending_relationships_for_node`, which removes
  exactly the incident edges (`removeRels_spec`);
  `get_created_relationship_endpoints` answers from the unique entry.
* degrees: `pendingDeg_spec` (created, not deleted edges); `pending_deleted_*degree` skips edges created
  since the last commit, so it asks the committed graph only for committed ids (`deletedDeg_skips_created`,
  `fixed2769_created_deleted`).
-/
namespace PendingCommit.PS
open PA

def sins (s : List Nat) (x : Nat) : List Nat := if x ∈ s then s else x :: s

theorem mem_sins (s : List Nat) (x y : Nat) : y ∈ sins s x ↔ y = x ∨ y ∈ s := by
  unfold sins; split
  · rename_i h; constructor
    · exact .inr
    · rintro (rfl | h'); exact h; exact h'
  · simp

theorem sins_nodup (s : List Nat) (h : s.Nodup) (x : Nat) : (sins s x).Nodup := by
  unfold sins; split
  · exact h
  · rename_i hx; exact List.nodup_cons.2 ⟨hx, h⟩

/-- `struct Pending` (pending.rs). Since #2846 it keeps no id boundary
(`node_entry`/`rel_entry` are gone): the graph holds the batch.
`created` (`created_nodes`, :316) is what the allocator must not reissue —
reserved, not yet recorded by the id space; `taken`
(`taken_relationship_ids`, :326) is its relationship mirror and loses an id
at cancellation (`remove_pending_relationships_for_node`, :902). -/
structure P where
  created : List Nat
  relsByType : FMap (List (Nat × Nat × Nat))
  relTypes : FMap Nat
  taken : List Nat
  deletedN : List Nat
  deletedR : List Nat
  cancelledN : List Nat
  cancelledR : List (Nat × Nat × Nat × Nat)
  newN : FMap (List Entry)
  existN : FMap (List Entry)
  newR : FMap (List Entry)
  existR : FMap (List Entry)
  setL : FMap (List Nat)
  remL : FMap (List Nat)
  /-- `staged_labels_removed` (#3459): removals that only cancelled a staged add. -/
  stagedRem : Nat
  /-- `existing_nodes_by_attr` (#3751): per attribute id, the existing nodes it was set on in this
  segment (a superset of the staged ones: clearing a node's attributes leaves it listed). -/
  byAttr : FMap (List Nat)

/-! ## Sets -/

/-- `created_nodes` (:557). -/
def createdNodes (p : P) (ids : List Nat) : P := { p with created := ids.foldl sins p.created }
/-- `deleted_node` (:835), `deleted_relationship` (:1068), `deleted_relationships_bulk` (:1075). -/
def deletedNode (p : P) (id : Nat) : P := { p with deletedN := sins p.deletedN id }
def deletedRel (p : P) (id : Nat) : P := { p with deletedR := sins p.deletedR id }
def deletedRelsBulk (p : P) (ids : List Nat) : P := { p with deletedR := ids.foldl sins p.deletedR }
def isNodeCreated (p : P) (id : Nat) : Bool := decide (id ∈ p.created)              -- :1093
def isNodeDeleted (p : P) (id : Nat) : Bool := decide (id ∈ p.deletedN)             -- :1205
def isRelDeleted (p : P) (id : Nat) : Bool := decide (id ∈ p.deletedR)              -- :1219
def deletedNodes (p : P) : List Nat := p.deletedN                                   -- :1214
def hasDeletedNodes (p : P) : Bool := !p.deletedN.isEmpty                            -- :1190
def hasDeletedRels (p : P) : Bool := !p.deletedR.isEmpty                             -- :1195
def hasCreatedRels (p : P) : Bool := !p.relTypes.isEmpty                             -- :1200
def isRelCreated (p : P) (id : Nat) : Bool := (fget p.relTypes id).isSome            -- :1168
def getRelType (p : P) (id : Nat) : Option Nat := fget p.relTypes id                -- :1085

theorem foldl_sins (ids s : List Nat) (y : Nat) : y ∈ ids.foldl sins s ↔ y ∈ s ∨ y ∈ ids := by
  induction ids generalizing s with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih, mem_sins]; simp only [List.mem_cons]
    constructor
    · rintro ((h | h) | h)
      · exact .inr (.inl h)
      · exact .inl h
      · exact .inr (.inr h)
    · rintro (h | h | h)
      · exact .inl (.inr h)
      · exact .inl (.inl h)
      · exact .inr h

-- RUST graph/src/runtime/pending.rs `Pending::created_nodes` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::deleted_node` [PROVEN] PS.sets_spec; leaves set_labels (which get_pending_nodes_with_labels now filters by deletion: PS.pendingWithLabels_live, #3453 fixed by #3467)
-- RUST graph/src/runtime/pending.rs `Pending::deleted_relationship` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::deleted_relationships_bulk` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::get_relationship_type` [PROVEN] PS.sets_spec, createdRel_spec
-- RUST graph/src/runtime/pending.rs `Pending::is_node_created` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::is_relationship_created` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::has_deleted_nodes` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::has_deleted_relationships` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::has_created_relationships` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::is_node_deleted` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::deleted_nodes` [PROVEN] PS.sets_spec
-- RUST graph/src/runtime/pending.rs `Pending::is_relationship_deleted` [PROVEN] PS.sets_spec
theorem sets_spec (p : P) (ids : List Nat) (id y : Nat) :
    (y ∈ (createdNodes p ids).created ↔ y ∈ p.created ∨ y ∈ ids) ∧
    (y ∈ (deletedNode p id).deletedN ↔ y = id ∨ y ∈ p.deletedN) ∧
    (y ∈ (deletedRel p id).deletedR ↔ y = id ∨ y ∈ p.deletedR) ∧
    (y ∈ (deletedRelsBulk p ids).deletedR ↔ y ∈ p.deletedR ∨ y ∈ ids) ∧
    (isNodeCreated p y = true ↔ y ∈ p.created) ∧ (isNodeDeleted p y = true ↔ y ∈ p.deletedN) ∧
    (isRelDeleted p y = true ↔ y ∈ p.deletedR) ∧ deletedNodes p = p.deletedN ∧
    (hasDeletedNodes p = true ↔ p.deletedN ≠ []) ∧ (hasDeletedRels p = true ↔ p.deletedR ≠ []) ∧
    (hasCreatedRels p = true ↔ p.relTypes ≠ []) ∧
    (isRelCreated p y = true ↔ (getRelType p y).isSome) := by
  refine ⟨foldl_sins _ _ _, mem_sins _ _ _, mem_sins _ _ _, foldl_sins _ _ _, by simp [isNodeCreated],
    by simp [isNodeDeleted], by simp [isRelDeleted], rfl, ?_, ?_, ?_, by simp [isRelCreated, getRelType]⟩
  · simp [hasDeletedNodes]
  · simp [hasDeletedRels]
  · simp [hasCreatedRels]

/-! ## Attribute staging, generic over the (new, existing) pair -/

/-- `set_*_attribute` (:595, :1005): validate, pick the map, upsert. `none` = `Err`. -/
def stageOne (valid : Val → Bool) (isNew : Bool) (nw ex : FMap (List Entry)) (id k : Nat) (v : Val) :
    Option (FMap (List Entry) × FMap (List Entry)) :=
  if !valid v then none
  else if isNew then some (fset nw id (PA.rustUpsert ((fget nw id).getD []) k v), ex)
  else some (nw, fset ex id (PA.rustUpsert ((fget ex id).getD []) k v))

/-- `set_*_attributes` (:568, :979): validate all, skip empty, replace the list. -/
def stageAll (valid : Val → Bool) (isNew : Bool) (nw ex : FMap (List Entry)) (id : Nat) (attrs : List Entry) :
    Option (FMap (List Entry) × FMap (List Entry)) :=
  if !(attrs.all (fun e => valid e.2)) then none
  else if attrs = [] then some (nw, ex)
  else if isNew then some (fset nw id attrs, ex) else some (nw, fset ex id attrs)

/-- `clear_node_attributes` (:615). -/
def clearA (nw ex : FMap (List Entry)) (id : Nat) : FMap (List Entry) × FMap (List Entry) := (frem nw id, frem ex id)

/-- `has_node_attrs` / `has_relationship_attrs` (:633, :639). -/
def hasA (nw ex : FMap (List Entry)) : Bool := !(nw.isEmpty && ex.isEmpty)

-- RUST graph/src/runtime/pending.rs `Pending::has_node_attrs` [PROVEN] PS.hasA_spec
-- RUST graph/src/runtime/pending.rs `Pending::has_relationship_attrs` [PROVEN] PS.hasA_spec
theorem hasA_spec (nw ex : FMap (List Entry)) : hasA nw ex = true ↔ nw ≠ [] ∨ ex ≠ [] := by
  cases nw <;> cases ex <;> simp [hasA]

/-- `get_*_attribute` (:644, :1026). -/
def getA (nw ex : FMap (List Entry)) (id k : Nat) : Option Val :=
  if nw.isEmpty && ex.isEmpty then none
  else match (fget nw id).bind (fun a => PA.lookupSorted a k) with
    | some v => some v
    | none => (fget ex id).bind (fun a => PA.lookupSorted a k)

def SortedMap (m : FMap (List Entry)) : Prop := ∀ id a, fget m id = some a → Sorted a

-- RUST graph/src/runtime/pending.rs `Pending::set_relationship_attribute` [PROVEN] PS.setAttr_spec
/-- **`setAttr_spec`**. -/
theorem setAttr_spec (valid : Val → Bool) (isNew : Bool) (nw ex : FMap (List Entry)) (hn : SortedMap nw)
    (he : SortedMap ex) (id k : Nat) (v : Val) :
    (valid v = false → stageOne valid isNew nw ex id k v = none) ∧
    (valid v = true → ∃ nw' ex', stageOne valid isNew nw ex id k v = some (nw', ex') ∧
      SortedMap nw' ∧ SortedMap ex' ∧
      (if isNew then fget nw' id = some (upsert ((fget nw id).getD []) k v) ∧ ex' = ex
       else fget ex' id = some (upsert ((fget ex id).getD []) k v) ∧ nw' = nw) ∧
      ∀ j, j ≠ id → fget nw' j = fget nw j ∧ fget ex' j = fget ex j) := by
  have sd : ∀ (m : FMap (List Entry)), SortedMap m → Sorted ((fget m id).getD []) := by
    intro m hm; cases e : fget m id with
    | none => simp [Sorted]
    | some a => exact hm id a e
  have hset : ∀ (m : FMap (List Entry)), SortedMap m →
      SortedMap (fset m id (upsert ((fget m id).getD []) k v)) := by
    intro m hm j a e
    simp only [fget_fset] at e
    split at e
    · cases e; exact upsert_sorted _ _ _ (sd m hm)
    · exact hm j a e
  refine ⟨fun h => by simp [stageOne, h], fun h => ?_⟩
  cases isNew
  · refine ⟨nw, fset ex id (upsert ((fget ex id).getD []) k v), ?_, hn, hset ex he, by simp,
      fun j hj => ⟨rfl, by simp [hj]⟩⟩
    simp [stageOne, h, PA.rustUpsert_eq _ (sd ex he)]
  · refine ⟨fset nw id (upsert ((fget nw id).getD []) k v), ex, ?_, hset nw hn, he, by simp,
      fun j hj => ⟨by simp [hj], rfl⟩⟩
    simp [stageOne, h, PA.rustUpsert_eq _ (sd nw hn)]

-- RUST graph/src/runtime/pending.rs `Pending::set_relationship_attributes` [PROVEN] PS.setAttrs_spec
/-- **`setAttrs_spec`**: any invalid value is an error with nothing staged; an
empty list stages nothing; otherwise the entity's list is replaced. -/
theorem setAttrs_spec (valid : Val → Bool) (isNew : Bool) (nw ex : FMap (List Entry)) (id : Nat) (attrs : List Entry) :
    stageAll valid isNew nw ex id attrs =
      if attrs.all (fun e => valid e.2) then
        (if attrs = [] then some (nw, ex) else if isNew then some (fset nw id attrs, ex) else some (nw, fset ex id attrs))
      else none := by
  unfold stageAll; by_cases h : attrs.all (fun e => valid e.2) <;> simp [h]

-- RUST graph/src/runtime/pending.rs `Pending::clear_node_attributes` [PROVEN] PS.clearA_spec
-- RUST graph/src/runtime/pending.rs `Pending::clear_relationship_attributes` [PROVEN] PS.clearA_spec (same on the relationship maps; #3524)
theorem clearA_spec (nw ex : FMap (List Entry)) (id j : Nat) :
    fget (clearA nw ex id).1 j = (if j = id then none else fget nw j) ∧
    fget (clearA nw ex id).2 j = (if j = id then none else fget ex j) := by simp [clearA]

-- RUST graph/src/runtime/pending.rs `Pending::get_node_attribute` [PROVEN] PS.getA_spec, Props.read_your_writes_existing
-- RUST graph/src/runtime/pending.rs `Pending::get_relationship_attribute` [PROVEN] PS.getA_spec
/-- **`getA_spec`**: the staged value from the new-entity map, else from the
existing-entity map (`Some(Null)` for a staged removal). -/
theorem getA_spec (nw ex : FMap (List Entry)) (hn : SortedMap nw) (he : SortedMap ex) (id k : Nat) :
    getA nw ex id k = match (fget nw id).bind (fun a => get a k) with
      | some v => some v
      | none => (fget ex id).bind (fun a => get a k) := by
  have l1 : (fget nw id).bind (fun a => PA.lookupSorted a k) = (fget nw id).bind (fun a => get a k) := by
    cases e : fget nw id with
    | none => rfl
    | some a => exact PA.lookupSorted_eq a (hn id a e) k
  have l2 : (fget ex id).bind (fun a => PA.lookupSorted a k) = (fget ex id).bind (fun a => get a k) := by
    cases e : fget ex id with
    | none => rfl
    | some a => exact PA.lookupSorted_eq a (he id a e) k
  unfold getA; rw [l1, l2]
  split
  · rename_i h
    simp only [Bool.and_eq_true, List.isEmpty_iff] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [fget]
  · rfl

/-! ## `update_*_attrs`: overlay onto an `OrderMap<name, Value>` -/

abbrev OM := List (String × Val)
def oget : OM → String → Option Val
  | [], _ => none
  | (a, b) :: m, s => if a = s then some b else oget m s
def oins (m : OM) (s : String) (v : Val) : OM :=
  if (oget m s).isSome then m.map (fun p => if p.1 = s then (s, v) else p) else m ++ [(s, v)]
def orem (m : OM) (s : String) : OM := m.filter (·.1 != s)

theorem oget_map (m : OM) (s t : String) (v : Val) :
    oget (m.map (fun p => if p.1 = s then (s, v) else p)) t =
      if t = s then (if (oget m s).isSome then some v else none) else oget m t := by
  induction m with
  | nil => simp [oget]
  | cons p m ih =>
    obtain ⟨a, b⟩ := p
    by_cases ha : a = s
    · subst ha; by_cases ht : a = t
      · subst ht; simp [oget]
      · simp [oget, ht, ih, Ne.symm ht]
    · simp only [List.map_cons, ha, ite_false, oget, ih]
      by_cases ht : a = t
      · subst ht; simp [ha]
      · simp [ht]

theorem oget_append (m : OM) (s t : String) (v : Val) :
    oget (m ++ [(s, v)]) t = match oget m t with | some x => some x | none => if s = t then some v else none := by
  induction m with
  | nil => simp [oget]
  | cons p m ih => obtain ⟨a, b⟩ := p; simp only [List.cons_append, oget]; split <;> simp_all

theorem oget_oins (m : OM) (s t : String) (v : Val) : oget (oins m s v) t = if t = s then some v else oget m t := by
  unfold oins
  split
  · rename_i h; rw [oget_map]; simp [h]
  · rename_i h
    rw [oget_append]
    by_cases ht : t = s
    · subst ht; simp at h; simp [h]
    · cases oget m t <;> simp [Ne.symm ht, ht]

theorem oget_orem (m : OM) (s t : String) : oget (orem m s) t = if t = s then none else oget m t := by
  induction m with
  | nil => simp [orem, oget]
  | cons p m ih =>
    obtain ⟨a, b⟩ := p
    simp only [orem] at ih ⊢
    by_cases ha : a = s
    · subst ha; simp only [List.filter_cons, bne_self_eq_false, Bool.false_eq_true, ite_false, ih, oget]
      by_cases ht : t = a
      · simp [ht]
      · simp [ht, Ne.symm ht]
    · simp only [List.filter_cons, bne_iff_ne, ne_eq, ha, not_false_eq_true, ite_true, oget, ih]
      by_cases ht : a = t
      · subst ht; simp [ha]
      · simp [ht]

/-- One staged entry applied (`update_node_attrs` loop body, :673-681). -/
def updStep (nm : Nat → Option String) (o : OM) (e : Entry) : OM :=
  match nm e.1 with
  | none => o
  | some s => if e.2.isNull then orem o s else oins o s e.2

/-- `update_node_attrs` / `update_relationship_attrs` (:662, :1044). -/
def updA (nm : Nat → Option String) (nw ex : FMap (List Entry)) (id : Nat) (o : OM) : OM :=
  match fget nw id with
  | some a => a.foldl (updStep nm) o
  | none => match fget ex id with
    | some a => a.foldl (updStep nm) o
    | none => o

/-- Reference: the last staged write naming `s` wins (`Null` = absent). -/
def lastFor (nm : Nat → Option String) (s : String) (r : Option Val) (es : List Entry) : Option Val :=
  es.foldl (fun r e => if nm e.1 = some s then (if e.2.isNull then none else some e.2) else r) r

theorem fold_upd (nm : Nat → Option String) (s : String) : ∀ (es : List Entry) (o : OM),
    oget (es.foldl (updStep nm) o) s = lastFor nm s (oget o s) es
  | [], _ => rfl
  | e :: es, o => by
    simp only [List.foldl_cons, lastFor] at *
    rw [fold_upd nm s es]
    unfold lastFor; congr 1
    unfold updStep
    cases h : nm e.1 with
    | none => simp
    | some t =>
      by_cases hn : e.2.isNull
      · simp only [hn, ite_true, oget_orem]
        by_cases hs : s = t
        · subst hs; simp
        · simp [hs, Ne.symm hs]
      · simp only [hn, Bool.false_eq_true, ite_false, oget_oins]
        by_cases hs : s = t
        · subst hs; simp
        · simp [hs, Ne.symm hs]

-- RUST graph/src/runtime/pending.rs `Pending::update_node_attrs` [PROVEN] PS.updA_spec
-- RUST graph/src/runtime/pending.rs `Pending::update_relationship_attrs` [PROVEN] PS.updA_spec
/-- **`updA_spec`**: the overlay reads, per name, the last staged write for it. -/
theorem updA_spec (nm : Nat → Option String) (nw ex : FMap (List Entry)) (id : Nat) (o : OM) (s : String) :
    oget (updA nm nw ex id o) s =
      lastFor nm s (oget o s) ((match fget nw id with | some a => some a | none => fget ex id).getD []) := by
  unfold updA
  cases fget nw id with
  | some a => exact fold_upd nm s a o
  | none => cases fget ex id with
    | some a => exact fold_upd nm s a o
    | none => rfl

/-! ## `existing_nodes_by_attr`: which existing nodes had an attribute set (#3751)

`set_node_attributes` / `set_node_attribute` record, for a node that is not created this segment,
each attribute they stage in `existing_nodes_by_attr` (`entry(attr).or_default().insert(id)`);
`get_pending_nodes_with_labels` reads the nodes of the attributes that matter to a scan from it
instead of walking every updated node. `ByAttrInv` is what that read relies on: every staged
attribute of an existing node lists the node. Nothing but `clear_node_attributes` /
`delete_pending_node` (removals from `existing_nodes_attrs`) and `end_segment` (the clear) touches
either map otherwise, so the index may keep stale entries (a superset) but never lacks one. -/

/-- `existing_nodes_by_attr.entry(k).or_default().insert(id)`. -/
def byAdd (m : FMap (List Nat)) (k id : Nat) : FMap (List Nat) :=
  fset m k (sins ((fget m k).getD []) id)

theorem mem_byAdd (m : FMap (List Nat)) (k id j n : Nat) :
    n ∈ (fget (byAdd m k id) j).getD [] ↔ n ∈ (fget m j).getD [] ∨ (j = k ∧ n = id) := by
  unfold byAdd
  rw [fget_fset]
  by_cases hj : j = k
  · subst hj; simp [mem_sins, or_comm]
  · simp [hj]

theorem mem_foldl_byAdd (id : Nat) : ∀ (es : List Entry) (m : FMap (List Nat)) (j n : Nat),
    n ∈ (fget (es.foldl (fun m e => byAdd m e.1 id) m) j).getD [] ↔
      n ∈ (fget m j).getD [] ∨ (n = id ∧ j ∈ es.map (·.1))
  | [], m, j, n => by simp
  | e :: es, m, j, n => by
    rw [List.foldl_cons, mem_foldl_byAdd id es (byAdd m e.1 id) j n, mem_byAdd]
    simp only [List.map_cons, List.mem_cons]
    constructor
    · rintro ((h | ⟨h1, h2⟩) | ⟨h1, h2⟩)
      · exact .inl h
      · exact .inr ⟨h2, .inl h1⟩
      · exact .inr ⟨h1, .inr h2⟩
    · rintro (h | ⟨h1, h2 | h2⟩)
      · exact .inl (.inl h)
      · exact .inl (.inr ⟨h2, h1⟩)
      · exact .inr ⟨h1, h2⟩

-- RUST graph/src/runtime/pending.rs `Pending::set_node_attributes` [PROVEN] PS.setNodeAttrs (validate, skip empty, a created node to new_nodes_attrs, any other node to existing_nodes_attrs + existing_nodes_by_attr): setNodeAttrs_stage (the two maps are PS.stageAll, = setAttrs_spec), setNodeAttrs_byAttr (the node is listed under every attribute of its new list, nothing recorded is lost, nothing else added), setNodeAttrs_inv (ByAttrInv kept)
/-- `Pending::set_node_attributes` (`existing_nodes_by_attr` included): validate all, skip an
empty list; a created node's list goes to `new_nodes_attrs`, any other node's to
`existing_nodes_attrs` and each of its attributes is recorded in `existing_nodes_by_attr`. -/
def setNodeAttrs (valid : Val → Bool) (p : P) (id : Nat) (attrs : List Entry) : Option P :=
  if !(attrs.all (fun e => valid e.2)) then none
  else if attrs = [] then some p
  else if id ∈ p.created then some { p with newN := fset p.newN id attrs }
  else some { p with byAttr := attrs.foldl (fun m e => byAdd m e.1 id) p.byAttr,
                     existN := fset p.existN id attrs }

-- RUST graph/src/runtime/pending.rs `Pending::set_node_attribute` [PROVEN] PS.setNodeAttr: setNodeAttr_stage (= PS.stageOne, setAttr_spec; PA.rustUpsert_eq, Props.stage_sorted_lastWrite), setNodeAttr_byAttr, setNodeAttr_inv (ByAttrInv kept for sorted staged lists)
/-- `Pending::set_node_attribute`: validate, then record the attribute for a non-created node
and upsert it into the map the node's `created` membership picks. -/
def setNodeAttr (valid : Val → Bool) (p : P) (id k : Nat) (v : Val) : Option P :=
  if !valid v then none
  else if id ∈ p.created then
    some { p with newN := fset p.newN id (PA.rustUpsert ((fget p.newN id).getD []) k v) }
  else
    some { p with byAttr := byAdd p.byAttr k id,
                  existN := fset p.existN id (PA.rustUpsert ((fget p.existN id).getD []) k v) }

/-- `Pending::clear_node_attributes` (`new_nodes_attrs` / `existing_nodes_attrs` removals;
`existing_nodes_by_attr` keeps its entries). -/
def clearNodeAttrs (p : P) (id : Nat) : P :=
  { p with newN := frem p.newN id, existN := frem p.existN id }

/-- **`setNodeAttrs_stage`**: on the two attribute maps `set_node_attributes` is `stageAll`
(`setAttrs_spec`): the `existing_nodes_by_attr` bookkeeping changes neither the verdict nor the maps. -/
theorem setNodeAttrs_stage (valid : Val → Bool) (p : P) (id : Nat) (attrs : List Entry) :
    (setNodeAttrs valid p id attrs).map (fun q => (q.newN, q.existN)) =
      stageAll valid (decide (id ∈ p.created)) p.newN p.existN id attrs := by
  unfold setNodeAttrs stageAll
  by_cases h : attrs.all (fun e => valid e.2) = true
  · by_cases he : attrs = []
    · simp [h, he]
    · by_cases hc : id ∈ p.created <;> simp [h, he, hc]
  · simp [h]

/-- **`setNodeAttr_stage`**: likewise for one attribute (`setAttr_spec`'s `stageOne`). -/
theorem setNodeAttr_stage (valid : Val → Bool) (p : P) (id k : Nat) (v : Val) :
    (setNodeAttr valid p id k v).map (fun q => (q.newN, q.existN)) =
      stageOne valid (decide (id ∈ p.created)) p.newN p.existN id k v := by
  unfold setNodeAttr stageOne
  by_cases h : valid v = true
  · by_cases hc : id ∈ p.created <;> simp [h, hc]
  · simp [h]

/-- **`setNodeAttrs_byAttr`**: an existing node that gets a non-empty list is recorded under every
attribute of it; nothing already recorded is lost; and nothing else is added (only this node, only
under its attributes). A created node leaves `existing_nodes_by_attr` alone. -/
theorem setNodeAttrs_byAttr (valid : Val → Bool) (p q : P) (id : Nat) (attrs : List Entry)
    (h : setNodeAttrs valid p id attrs = some q) :
    (∀ j n, n ∈ (fget p.byAttr j).getD [] → n ∈ (fget q.byAttr j).getD []) ∧
    (id ∉ p.created → ∀ e ∈ attrs, id ∈ (fget q.byAttr e.1).getD []) ∧
    (∀ j n, n ∈ (fget q.byAttr j).getD [] →
      n ∈ (fget p.byAttr j).getD [] ∨ (id ∉ p.created ∧ n = id ∧ j ∈ attrs.map (·.1))) := by
  unfold setNodeAttrs at h
  split at h
  · cases h
  split at h
  · cases h; exact ⟨fun _ _ h => h, fun _ e he => by
      rename_i hv hne; simp_all, fun _ _ h => .inl h⟩
  split at h
  · cases h; exact ⟨fun _ _ h => h, fun hn => absurd ‹id ∈ p.created› hn, fun _ _ h => .inl h⟩
  · rename_i hc
    cases h
    refine ⟨fun j n hn => ?_, fun _ e he => ?_, fun j n hn => ?_⟩
    · exact (mem_foldl_byAdd id attrs _ j n).2 (.inl hn)
    · exact (mem_foldl_byAdd id attrs _ e.1 id).2 (.inr ⟨rfl, List.mem_map.2 ⟨e, he, rfl⟩⟩)
    · rcases (mem_foldl_byAdd id attrs _ j n).1 hn with h | ⟨h1, h2⟩
      · exact .inl h
      · exact .inr ⟨hc, h1, h2⟩

theorem setNodeAttr_byAttr (valid : Val → Bool) (p q : P) (id k : Nat) (v : Val)
    (h : setNodeAttr valid p id k v = some q) :
    (∀ j n, n ∈ (fget p.byAttr j).getD [] → n ∈ (fget q.byAttr j).getD []) ∧
    (id ∉ p.created → id ∈ (fget q.byAttr k).getD []) ∧
    (∀ j n, n ∈ (fget q.byAttr j).getD [] →
      n ∈ (fget p.byAttr j).getD [] ∨ (id ∉ p.created ∧ n = id ∧ j = k)) := by
  unfold setNodeAttr at h
  split at h
  · cases h
  split at h
  · cases h; exact ⟨fun _ _ h => h, fun hn => absurd ‹id ∈ p.created› hn, fun _ _ h => .inl h⟩
  · rename_i hc
    cases h
    refine ⟨fun j n hn => ?_, fun _ => ?_, fun j n hn => ?_⟩
    · exact (mem_byAdd _ _ _ j n).2 (.inl hn)
    · exact (mem_byAdd _ _ _ k id).2 (.inr ⟨rfl, rfl⟩)
    · rcases (mem_byAdd _ _ _ j n).1 hn with h | ⟨h1, h2⟩
      · exact .inl h
      · exact .inr ⟨hc, h2, h1⟩

/-- The superset invariant `get_pending_nodes_with_labels` relies on: every attribute staged on an
existing node lists that node in `existing_nodes_by_attr`. -/
def ByAttrInv (p : P) : Prop :=
  ∀ id a e, fget p.existN id = some a → e ∈ a → id ∈ (fget p.byAttr e.1).getD []

theorem byAttrInv_empty (p : P) (h : p.existN = []) : ByAttrInv p := by
  intro id a e hf; simp [h, fget] at hf

/-- `set_node_attributes` keeps the invariant. -/
theorem setNodeAttrs_inv (valid : Val → Bool) (p q : P) (id : Nat) (attrs : List Entry)
    (hI : ByAttrInv p) (h : setNodeAttrs valid p id attrs = some q) : ByAttrInv q := by
  obtain ⟨hmono, hnew, -⟩ := setNodeAttrs_byAttr valid p q id attrs h
  unfold setNodeAttrs at h
  split at h
  · cases h
  split at h
  · cases h; exact hI
  split at h
  · cases h; exact hI
  · rename_i hc
    cases h
    intro j a e hf he
    simp only [fget_fset] at hf
    by_cases hj : j = id
    · subst hj; simp only [ite_true, Option.some.injEq] at hf; subst hf
      exact hnew hc e he
    · simp only [hj, ite_false] at hf
      exact hmono _ _ (hI j a e hf he)

/-- `set_node_attribute` keeps the invariant (the staged lists are sorted, so the upsert only
replaces or adds the one attribute). -/
theorem setNodeAttr_inv (valid : Val → Bool) (p q : P) (id k : Nat) (v : Val)
    (hI : ByAttrInv p) (hs : SortedMap p.existN) (h : setNodeAttr valid p id k v = some q) :
    ByAttrInv q := by
  obtain ⟨hmono, hnew, -⟩ := setNodeAttr_byAttr valid p q id k v h
  unfold setNodeAttr at h
  split at h
  · cases h
  split at h
  · cases h; exact hI
  · rename_i hc
    cases h
    intro j a e hf he
    simp only [fget_fset] at hf
    by_cases hj : j = id
    · subst hj; simp only [ite_true, Option.some.injEq] at hf; subst hf
      have hsd : Sorted ((fget p.existN j).getD []) := by
        cases hg : fget p.existN j with
        | none => simp [Sorted]
        | some a => exact hs j a hg
      rw [PA.rustUpsert_eq _ hsd] at he
      -- an entry of `upsert l k v` is `(k, v)` or one of `l`
      have key : ∀ (l : List Entry) (x : Entry), x ∈ upsert l k v → x = (k, v) ∨ x ∈ l := by
        intro l; induction l with
        | nil => intro x hx; simp [upsert] at hx; exact .inl hx
        | cons y l ih =>
          intro x hx
          unfold upsert at hx
          split at hx
          · rcases List.mem_cons.1 hx with rfl | hx; exact .inl rfl; exact .inr hx
          split at hx
          · rcases List.mem_cons.1 hx with rfl | hx
            · exact .inl rfl
            · exact .inr (List.mem_cons_of_mem _ hx)
          · rcases List.mem_cons.1 hx with rfl | hx
            · exact .inr (List.mem_cons_self ..)
            · rcases ih x hx with h | h; exact .inl h; exact .inr (List.mem_cons_of_mem _ h)
      rcases key _ e he with rfl | hmem
      · exact hnew hc
      · cases hg : fget p.existN j with
        | none => rw [hg] at hmem; simp at hmem
        | some a' => rw [hg] at hmem; exact hmono _ _ (hI j a' e hg hmem)
    · simp only [hj, ite_false] at hf
      exact hmono _ _ (hI j a e hf he)

/-- `clear_node_attributes` / `delete_pending_node` (removals from `existing_nodes_attrs`) keep the
invariant: the index may then list more nodes than are staged, never fewer. -/
theorem clearNodeAttrs_inv (p : P) (id : Nat) (hI : ByAttrInv p) : ByAttrInv (clearNodeAttrs p id) := by
  intro j a e hf he
  simp only [clearNodeAttrs, fget_frem] at hf
  by_cases hj : j = id
  · simp [hj] at hf
  · simp only [hj, ite_false] at hf
    exact hI j a e hf he

end PendingCommit.PS
