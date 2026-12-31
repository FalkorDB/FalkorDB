import GraphQueries.IdContract
/-
# Id spaces, construction and versioning

`Graph` keeps two `IdSpace`s (`node_ids`/`relationship_ids`, graph.rs)
and no counter of its own. `nodeIds g`/`relIds g` reassemble one from `G`'s
fields; `setNodeIds`/`setRelIds` write one back. Every mutation goes through
`O : IdSpaceOps`, whose behaviour is the hypothesis `IdSpaceContract O`
(IdContract.lean; proofs/id_space owns its proof). Errors carry the entity
kind (`NodeOpError::node`/`relationship`, graph.rs) as `Except String`.

| here | there (graph.rs) |
| --- | --- |
| `nodeBound`/`relBound` | `node_id_bound`  / `relationship_id_bound`  |
| `maxNodeId`/`maxRelId` | `max_node_id`  / `max_relationship_id`  (`IdSpace::max_id`) |
| `nodeIds`/`relIds` | `node_id_space`  / `relationship_id_space`  |
| `cancelNodeId`/`cancelRelId` | `cancel_node_id`  / `cancel_relationship_id`  |
| `openIdBatches` | `open_id_batches`  |
| `rollIdBatches` | `roll_id_batches`  |
| `verifyIdBatches` / `validateGraph` | `verify_id_batches`  / `validate`  (#3022: then `verify_created_relationships`) |
| `verifyCreatedRels`, `nodeLive` | `verify_created_relationships`  (#3022) |
| `growForNodes` | `grow_for_nodes`  |
| `createNodes` | `create_nodes`  |
| `newG` | `Graph::new`  |
| `restoreCaps`, `clampTiers`, `fromNamesIdx` | `Graph::restore`  (id spaces :966-967, caps :973-974, tier clamp :951-955, `NameMap::from_names` , #3757) |
| `newVersion` | `new_version`  |
| `rebuildNodeMs` | `rebuild_derived_matrices`  (node half; `rebuild_backward` is a GraphBLAS transpose; #3967: no type-matrix half, `restore` records the types) |
-/
namespace GQ
variable {V : Type}

def nodeIds (g : G V) : IdS := ⟨g.nodeCount, g.delNodes, g.nodeEB, g.nodeTaken⟩
def relIds (g : G V) : IdS := ⟨g.relCount, g.delRels, g.relEB, g.relTaken⟩
def setNodeIds (g : G V) (s : IdS) : G V :=
  { g with nodeCount := s.live, delNodes := s.recycled, nodeEB := s.entryBound, nodeTaken := s.taken }
def setRelIds (g : G V) (s : IdS) : G V :=
  { g with relCount := s.live, delRels := s.recycled, relEB := s.entryBound, relTaken := s.taken }

/-- `node_id_bound` (:1707) = `node_ids.bound()`. -/
def nodeBound (g : G V) : Nat := (nodeIds g).bound
def relBound (g : G V) : Nat := (relIds g).bound
/-- `max_node_id` (:1783) = `node_ids.max_id()`. -/
def maxNodeId (g : G V) : Nat := (nodeIds g).maxId
def maxRelId (g : G V) : Nat := (relIds g).maxId

theorem nodeBound_eq (g : G V) : nodeBound g = g.nodeCount + g.delNodes.length := rfl
-- RUST graph/src/graph/graph.rs `Graph::relationship_count` [PROVEN] Ids.relBound_eq (IdSpace::live)
theorem relBound_eq (g : G V) : relBound g = g.relCount + g.delRels.length := rfl

-- RUST graph/src/graph/graph.rs `Graph::max_node_id` [PROVEN] Ids.maxNodeId_lt
theorem maxNodeId_lt (g : G V) (h : g.nodeCount ≠ 0) : maxNodeId g + 1 = nodeBound g := by
  simp [maxNodeId, IdS.maxId, nodeIds, h, nodeBound, IdS.bound]; omega
-- RUST graph/src/graph/graph.rs `Graph::relationship_id_bound` [PROVEN] Ids.maxRelId_lt, returnRel_bound || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
-- RUST graph/src/graph/graph.rs `Graph::max_relationship_id` [PROVEN] Ids.maxRelId_lt
theorem maxRelId_lt (g : G V) (h : g.relCount ≠ 0) : maxRelId g + 1 = relBound g := by
  simp [maxRelId, IdS.maxId, relIds, h, relBound, IdS.bound]; omega
-- RUST graph/src/graph/graph.rs `Graph::node_id_space` [PROVEN] Ids.openNodeSpace_eq
/-- `node_id_space` (:1693) is a read-only view: the space it lends is
exactly the graph's fields. -/
theorem openNodeSpace_eq (g : G V) : (nodeIds g).bound = g.nodeCount + g.delNodes.length ∧
    setNodeIds g (nodeIds g) = g := ⟨rfl, rfl⟩
-- RUST graph/src/graph/graph.rs `Graph::relationship_id_space` [PROVEN] Ids.openRelSpace_eq
theorem openRelSpace_eq (g : G V) : (relIds g).bound = g.relCount + g.delRels.length ∧
    setRelIds g (relIds g) = g := ⟨rfl, rfl⟩

/-- `cancel_node_id` (:1549): `node_ids.cancel(id).map_err(NodeOpError::node)`. -/
def cancelNodeId (O : IdSpaceOps) (g : G V) (id : Nat) : Except String (G V) :=
  match O.cancel (nodeIds g) id with
  | some s => .ok (setNodeIds g s)
  | none => .error "node"
/-- `cancel_relationship_id` (:1562). -/
def cancelRelId (O : IdSpaceOps) (g : G V) (id : Nat) : Except String (G V) :=
  match O.cancel (relIds g) id with
  | some s => .ok (setRelIds g s)
  | none => .error "relationship"

def isNodeDeleted (g : G V) (id : Nat) : Bool := (nodeIds g).isFree id
def isRelDeleted (g : G V) (id : Nat) : Bool := (relIds g).isFree id

-- RUST graph/src/graph/graph.rs `Graph::cancel_node_id` [PROVEN] Ids.returnNode_bound, isNodeDeleted_return, cancelNodeId_err (IdSpaceContract hypothesis) || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
/-- Handing back a reserved (fresh, never-counted) id advances the boundary
by exactly one, which is what keeps `[0, bound)` dense; the live count does
not move. -/
theorem returnNode_bound (O : IdSpaceOps) (hC : IdSpaceContract O) (g r : G V) (id : Nat)
    (h : cancelNodeId O g id = .ok r) (hn : id ∉ g.delNodes) :
    nodeBound r = nodeBound g + 1 ∧ r.nodeCount = g.nodeCount := by
  unfold cancelNodeId at h
  split at h
  · rename_i s hs
    cases h
    obtain ⟨h1, h2⟩ := hC.cancel_ok _ _ _ hs
    simp only [nodeIds] at h1 h2
    simp [nodeBound, IdS.bound, nodeIds, setNodeIds, h1, h2, ins, hn]; omega
  · cases h
-- RUST graph/src/graph/graph.rs `Graph::cancel_relationship_id` [PROVEN] Ids.returnRel_bound, cancelRelId_err; Accessors.isRelDeleted_return || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
theorem returnRel_bound (O : IdSpaceOps) (hC : IdSpaceContract O) (g r : G V) (id : Nat)
    (h : cancelRelId O g id = .ok r) (hn : id ∉ g.delRels) :
    relBound r = relBound g + 1 ∧ r.relCount = g.relCount := by
  unfold cancelRelId at h
  split at h
  · rename_i s hs
    cases h
    obtain ⟨h1, h2⟩ := hC.cancel_ok _ _ _ hs
    simp only [relIds] at h1 h2
    simp [relBound, IdS.bound, relIds, setRelIds, h1, h2, ins, hn]; omega
  · cases h
-- RUST graph/src/graph/graph.rs `Graph::is_node_deleted` [PROVEN] Ids.isNodeDeleted_return || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
/-- A cancelled id is free afterwards. -/
theorem isNodeDeleted_return (O : IdSpaceOps) (hC : IdSpaceContract O) (g r : G V) (id : Nat)
    (h : cancelNodeId O g id = .ok r) : isNodeDeleted r id = true := by
  unfold cancelNodeId at h
  split at h
  · rename_i s hs
    cases h
    obtain ⟨h1, -⟩ := hC.cancel_ok _ _ _ hs
    simp only [isNodeDeleted, IdS.isFree, nodeIds, setNodeIds, h1, ins]
    by_cases hh : id ∈ g.delNodes <;> simp [hh]
  · cases h
/-- A refusal names the node space. -/
theorem cancelNodeId_err (O : IdSpaceOps) (g : G V) (id : Nat) (h : O.cancel (nodeIds g) id = none) :
    cancelNodeId O g id = .error "node" := by simp [cancelNodeId, h]
theorem cancelRelId_err (O : IdSpaceOps) (g : G V) (id : Nat) (h : O.cancel (relIds g) id = none) :
    cancelRelId O g id = .error "relationship" := by simp [cancelRelId, h]

/-! ## Batches -/

-- RUST graph/src/graph/graph.rs `Graph::verify_id_batches` [PROVEN] Ids.verifyIdBatches: verifyIdBatches_ok_iff, validate_ok_iff, rollIdBatches_spec, rollIdBatches_refused || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
/-- `verify_id_batches` (:1679): node first, then relationship; the error
names which. -/
def verifyIdBatches (O : IdSpaceOps) (g : G V) : Except String Unit :=
  if !O.verify (nodeIds g) then .error "node"
  else if !O.verify (relIds g) then .error "relationship" else .ok ()
/-- The `live` closure of `verify_created_relationships` (:1651-1656):
`n < bound && !(check_free && free.contains(n))`, `check_free = !free.is_empty()`. -/
def liveB (g : G V) (n : Nat) : Bool :=
  decide (n < (nodeIds g).bound) && !(!(nodeIds g).recycled.isEmpty && decide (n ∈ (nodeIds g).recycled))

/-- The loop body (:1660-1669): not skipped as freed (`skip_freed && is_free(id)`,
`skip_freed = !rels.recycled().is_empty()`), and `endpoints_for_edge(id)`
(:3439) is not `Some` with both ends live. -/
def offends (g : G V) (id : Nat) : Bool :=
  !(!(relIds g).recycled.isEmpty && (relIds g).isFree id) &&
  !((g.endpoints id).any (fun p => liveB g p.1 && liveB g p.2))

/-- `rels.taken()` iterates a `RoaringTreemap`, i.e. in ascending order; `taken` is a plain list
here, so it is sorted before the search. -/
def sortedTaken (g : G V) : List Nat := (relIds g).taken.mergeSort (fun a b => decide (a ≤ b))

theorem mem_sortedTaken (g : G V) (x : Nat) : x ∈ sortedTaken g ↔ x ∈ (relIds g).taken := by
  simp [sortedTaken]

-- RUST graph/src/graph/graph.rs `Graph::verify_created_relationships` [PROVEN] Ids.verifyCreatedRels/liveB/offends: liveB_iff, skip_iff, offends_iff, verifyCreatedRels_spec (accepts iff every created, unfreed relationship ends at two live nodes, #3022)
/-- `verify_created_relationships` (`verify_created_relationships`, #3022): the first id of the
batch's `taken` in ascending order that `offends` is `DanglingRelationship { id }`. -/
def verifyCreatedRels (g : G V) : Except Nat Unit :=
  match (sortedTaken g).find? (offends g) with
  | some id => .error id
  | none => .ok ()

/-- A node is live between batches: below the boundary and not free (the space is
dense once `verify_id_batches` has passed; `proofs/id_space` `verify_ok_iff`). -/
def nodeLive (g : G V) (n : Nat) : Prop := n < (nodeIds g).bound ∧ n ∉ (nodeIds g).recycled

/-- The empty-bin fast path changes nothing: `live` is `nodeLive`. -/
theorem liveB_iff (g : G V) (n : Nat) : liveB g n = true ↔ nodeLive g n := by
  unfold liveB nodeLive
  cases h : (nodeIds g).recycled with
  | nil => simp
  | cons a t => simp

/-- …and `skip_freed && is_free(id)` is `is_free(id)`. -/
theorem skip_iff (g : G V) (id : Nat) :
    (!(relIds g).recycled.isEmpty && (relIds g).isFree id) = true ↔ id ∈ (relIds g).recycled := by
  unfold IdS.isFree
  cases h : (relIds g).recycled with
  | nil => simp
  | cons a t => simp

theorem offends_iff (g : G V) (id : Nat) :
    offends g id = true ↔
      id ∉ (relIds g).recycled ∧ ¬ ∃ s d, g.endpoints id = some (s, d) ∧ nodeLive g s ∧ nodeLive g d := by
  unfold offends
  rw [Bool.and_eq_true, Bool.not_eq_true', Bool.not_eq_true']
  have e1 : (!(relIds g).recycled.isEmpty && (relIds g).isFree id) = false ↔ id ∉ (relIds g).recycled := by
    rw [← skip_iff]; simp
  have e2 : ((g.endpoints id).any (fun p => liveB g p.1 && liveB g p.2)) = false ↔
      ¬ ∃ s d, g.endpoints id = some (s, d) ∧ nodeLive g s ∧ nodeLive g d := by
    cases he : g.endpoints id with
    | none => simp
    | some p =>
      obtain ⟨s, d⟩ := p
      simp only [Option.any_some, Bool.and_eq_false_iff, Option.some.injEq, Prod.mk.injEq]
      constructor
      · rintro h ⟨s', d', ⟨rfl, rfl⟩, h1, h2⟩
        rw [← liveB_iff] at h1 h2
        rcases h with h | h <;> simp_all
      · intro h
        cases h1 : liveB g s
        · exact .inl rfl
        · cases h2 : liveB g d
          · exact .inr rfl
          · exact absurd ⟨s, d, ⟨rfl, rfl⟩, (liveB_iff g s).mp h1, (liveB_iff g d).mp h2⟩ h
  rw [e1, e2]

/-- **`verify_created_relationships` accepts exactly** when every relationship the
batch took and did not free again ends at two live nodes; otherwise it names an
offender from `taken`. -/
theorem verifyCreatedRels_spec (g : G V) :
    (verifyCreatedRels g = .ok () ↔
      ∀ id ∈ (relIds g).taken, id ∉ (relIds g).recycled →
        ∃ s d, g.endpoints id = some (s, d) ∧ nodeLive g s ∧ nodeLive g d) ∧
    (∀ id, verifyCreatedRels g = .error id → id ∈ (relIds g).taken ∧ id ∉ (relIds g).recycled ∧
        ¬ ∃ s d, g.endpoints id = some (s, d) ∧ nodeLive g s ∧ nodeLive g d) := by
  unfold verifyCreatedRels
  constructor
  · cases hf : (sortedTaken g).find? (offends g) with
    | some id =>
      simp only [reduceCtorEq, false_iff, Classical.not_forall]
      have hm := (mem_sortedTaken g id).mp (List.mem_of_find?_eq_some hf)
      have := (offends_iff g id).mp (List.find?_some hf)
      exact ⟨id, hm, this.1, this.2⟩
    | none =>
      simp only [true_iff]
      intro id hm hr
      have := List.find?_eq_none.mp hf id ((mem_sortedTaken g id).mpr hm)
      apply Classical.byContradiction; intro hn
      exact this ((offends_iff g id).mpr ⟨hr, hn⟩)
  · intro id h
    cases hf : (sortedTaken g).find? (offends g) with
    | none => rw [hf] at h; cases h
    | some id' =>
      rw [hf] at h; cases h
      exact ⟨(mem_sortedTaken g _).mp (List.mem_of_find?_eq_some hf),
        (offends_iff g _).mp (List.find?_some hf)⟩

/-- The reported offender is the lowest one (Rust returns the first in ascending order). -/
theorem verifyCreatedRels_lowest (g : G V) (id : Nat) (h : verifyCreatedRels g = .error id) :
    ∀ id' ∈ (relIds g).taken, offends g id' = true → id ≤ id' := by
  unfold verifyCreatedRels at h
  cases hf : (sortedTaken g).find? (offends g) with
  | none => rw [hf] at h; cases h
  | some id =>
    rw [hf] at h; cases h
    intro id' hm ho
    have hsorted : (sortedTaken g).Pairwise (fun a b => decide (a ≤ b) = true) :=
      List.pairwise_mergeSort (le := fun a b => decide (a ≤ b))
        (fun a b c h1 h2 => by simp at *; omega) (fun a b => by simp; omega) _
    obtain ⟨-, as, bs, hsplit, hnone⟩ := List.find?_eq_some_iff_append.mp hf
    have hm' : id' ∈ as ++ id :: bs := hsplit ▸ (mem_sortedTaken g id').mpr hm
    have hsorted' : (as ++ id :: bs).Pairwise (fun a b => decide (a ≤ b) = true) := hsplit ▸ hsorted
    rcases List.mem_append.mp hm' with h1 | h1
    · have := hnone id' h1; simp [ho] at this
    · rcases List.mem_cons.mp h1 with rfl | h2
      · exact Nat.le_refl _
      · have := (List.pairwise_cons.mp (List.pairwise_append.mp hsorted').2.1).1 id' h2
        simpa using this

-- RUST graph/src/graph/graph.rs `Graph::validate` [PROVEN] Ids.validateGraph: validate_ok_iff (verify_id_batches then verify_created_relationships, #3022)
/-- `validate` (:1629): `verify_id_batches()?`, then (#3022)
`verify_created_relationships()` (`NodeOpError::DanglingRelationship`). -/
def validateGraph (O : IdSpaceOps) (g : G V) : Except String Unit :=
  match verifyIdBatches O g with
  | .error e => .error e
  | .ok () => match verifyCreatedRels g with
    | .error id => .error s!"dangling relationship {id}"
    | .ok () => .ok ()

/-- `open_id_batches` (:1592). -/
def openIdBatches (O : IdSpaceOps) (g : G V) : Except String (G V) :=
  match O.openBatch (nodeIds g) with
  | none => .error "node"
  | some n =>
    let g1 := setNodeIds g n
    match O.openBatch (relIds g1) with
    | none => .error "relationship"
    | some r => .ok (setRelIds g1 r)

/-- `roll_id_batches` (:1611): verify, then open. -/
def rollIdBatches (O : IdSpaceOps) (g : G V) : Except String (G V) :=
  match verifyIdBatches O g with
  | .error e => .error e
  | .ok () => openIdBatches O g

theorem verifyIdBatches_ok_iff (O : IdSpaceOps) (g : G V) :
    verifyIdBatches O g = .ok () ↔ O.verify (nodeIds g) = true ∧ O.verify (relIds g) = true := by
  unfold verifyIdBatches
  cases h1 : O.verify (nodeIds g) <;> cases h2 : O.verify (relIds g) <;> simp

/-- **`validate` accepts exactly** two verified id batches whose created
relationships all still end at live nodes (#3022). -/
theorem validate_ok_iff (O : IdSpaceOps) (g : G V) :
    validateGraph O g = .ok () ↔ O.verify (nodeIds g) = true ∧ O.verify (relIds g) = true ∧
      ∀ id ∈ (relIds g).taken, id ∉ (relIds g).recycled →
        ∃ s d, g.endpoints id = some (s, d) ∧ nodeLive g s ∧ nodeLive g d := by
  rw [← (verifyCreatedRels_spec g).1, ← and_assoc, ← verifyIdBatches_ok_iff]
  unfold validateGraph
  cases verifyIdBatches O g with
  | error e => simp
  | ok u => cases u; cases verifyCreatedRels g <;> simp

-- RUST graph/src/graph/graph.rs `Graph::open_id_batches` [PROVEN] Ids.rollIdBatches_spec (open half) || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
-- RUST graph/src/graph/graph.rs `Graph::roll_id_batches` [PROVEN] Ids.rollIdBatches_spec, rollIdBatches_refused || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
/-- Rolling never opens over an unverified batch, and when it succeeds the
two id spaces keep their live counts and free sets, re-anchored at the
current boundary with an empty ledger. -/
theorem rollIdBatches_spec (O : IdSpaceOps) (hC : IdSpaceContract O) (g r : G V)
    (h : rollIdBatches O g = .ok r) :
    verifyIdBatches O g = .ok () ∧
    nodeIds r = ⟨g.nodeCount, g.delNodes, nodeBound g, []⟩ ∧
    relIds r = ⟨g.relCount, g.delRels, relBound g, []⟩ := by
  unfold rollIdBatches at h
  split at h
  · cases h
  · rename_i hv
    refine ⟨hv, ?_⟩
    unfold openIdBatches at h
    simp only at h
    split at h
    · cases h
    · rename_i n hn
      split at h
      · cases h
      · rename_i rr hr
        cases h
        obtain ⟨a1, a2, a3, a4⟩ := hC.open_ok _ _ hn
        obtain ⟨b1, b2, b3, b4⟩ := hC.open_ok _ _ hr
        simp only [relIds, setNodeIds] at b1 b2 b3 b4
        simp only [nodeIds] at a1 a2 a3 a4
        simp [nodeIds, relIds, setRelIds, setNodeIds, a1, a2, a3, a4, b1, b2, b3, b4,
          nodeBound, relBound, IdS.bound]

theorem rollIdBatches_refused (O : IdSpaceOps) (g : G V) (e : String)
    (h : verifyIdBatches O g = .error e) : rollIdBatches O g = .error e := by
  simp [rollIdBatches, h]

/-! ## Creating nodes -/

/-- `grow_for_nodes` (:1765), up to the final `resize`. -/
def mnl2 (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) : G V :=
  match nodes.max? with
  | some m =>
    if m + 1 > g.nodeCap then
      resizeNodeMs ({ g with nodeCap := growCap chunk g.nodeCap (m + 1) hc } : G V)
    else g
  | none => g

/-- `grow_for_nodes` (:1765). -/
def growForNodes (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) : G V :=
  resize chunk hc (mnl2 chunk hc g nodes)

theorem resize_nodeCap_ge (chunk : Nat) (hc : 0 < chunk) (g : G V) :
    g.nodeCap ≤ (resize chunk hc g).nodeCap ∧ (resize chunk hc g).nodeCount = g.nodeCount ∧
    (resize chunk hc g).delNodes = g.delNodes := by
  have := growCap_ge_cap chunk g.nodeCap g.nodeCount hc
  simp only [resize]; (repeat' split) <;> simp [resizeNodeMs] <;> omega

theorem mnl2_spec (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat)
    (hlim : ∀ n ∈ nodes, n < grbMax) :
    (∀ n ∈ nodes, n < (mnl2 chunk hc g nodes).nodeCap) ∧
    (mnl2 chunk hc g nodes).nodeCount = g.nodeCount ∧
    (mnl2 chunk hc g nodes).delNodes = g.delNodes := by
  unfold mnl2
  cases hm : nodes.max? with
  | none =>
    have := List.max?_eq_none_iff.1 hm; subst this; simp
  | some m =>
    have hle := (List.max?_eq_some_iff.1 hm).2
    simp only
    split
    · have hm' := hlim m (List.max?_mem hm)
      have hg := growCap_ge_needed chunk g.nodeCap (m + 1) hc (by omega)
      simp only [resizeNodeMs]
      refine ⟨fun n hn => ?_, ?_, ?_⟩
      · have := hle n hn; omega
      all_goals simp
    · rename_i hgt
      refine ⟨fun n hn => ?_, ?_, ?_⟩
      · have := hle n hn; omega
      all_goals simp

-- RUST graph/src/graph/graph.rs `Graph::grow_for_nodes` [PROVEN] Ids.growForNodes_spec
/-- `grow_for_nodes` only sizes: every id fits, the id-space halves are untouched. -/
theorem growForNodes_spec (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat)
    (hlim : ∀ n ∈ nodes, n < grbMax) :
    let r := growForNodes chunk hc g nodes
    (∀ n ∈ nodes, n < r.nodeCap) ∧ r.nodeCount = g.nodeCount ∧ r.delNodes = g.delNodes := by
  obtain ⟨a1, a2, a3⟩ := mnl2_spec chunk hc g nodes hlim
  obtain ⟨b1, b2, b3⟩ := resize_nodeCap_ge chunk hc (mnl2 chunk hc g nodes)
  simp only [growForNodes]
  exact ⟨fun n hn => Nat.lt_of_lt_of_le (a1 n hn) b1, by rw [b2, a2], by rw [b3, a3]⟩

/-- `create_nodes` (:1746): `node_ids.create(nodes)` then `grow_for_nodes`. -/
def createNodes (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) :
    Except String (G V) :=
  match O.create (nodeIds g) nodes with
  | none => .error "node"
  | some s => .ok (growForNodes chunk hc (setNodeIds g s) nodes)

-- RUST graph/src/graph/graph.rs `Graph::node_count` [PROVEN] Ids.markNodesLive_spec / nodeBound_eq (IdSpace::live) || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
-- RUST graph/src/graph/graph.rs `Graph::node_cap` [PROVEN] Ids.markNodesLive_spec (cap covers ids) || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
/-- After `create_nodes`, every new node id fits the matrices, the count
moved by the batch size, and the bin lost exactly the batch (the former
`markNodesLive_spec`, now through the id space). -/
theorem markNodesLive_spec (O : IdSpaceOps) (hC : IdSpaceContract O) (chunk : Nat) (hc : 0 < chunk)
    (g r : G V) (nodes : List Nat) (hnd : nodes.Nodup)
    (h : createNodes O chunk hc g nodes = .ok r) :
    (∀ n ∈ nodes, n < r.nodeCap) ∧ r.nodeCount = g.nodeCount + nodes.length ∧
    (∀ x, x ∈ r.delNodes ↔ x ∈ g.delNodes ∧ x ∉ nodes) := by
  unfold createNodes at h
  split at h
  · cases h
  · rename_i s hs
    cases h
    obtain ⟨a1, a2⟩ := hC.create_ok _ _ _ hnd hs
    have hlim : ∀ n ∈ nodes, n < grbMax := fun n hn => by
      apply Nat.lt_of_not_le; intro hge
      rw [hC.create_refuses_limit _ _ n hn hge] at hs; cases hs
    obtain ⟨b1, b2, b3⟩ := growForNodes_spec chunk hc (setNodeIds g s) nodes hlim
    simp only [nodeIds] at a1 a2
    refine ⟨b1, by rw [b2]; simp [setNodeIds, a1], fun x => ?_⟩
    rw [b3]; simp [setNodeIds, a2, diff]

/-- An id live before the batch is refused, and the graph is not touched. -/
theorem createNodes_refused (O : IdSpaceOps) (hC : IdSpaceContract O) (chunk : Nat) (hc : 0 < chunk)
    (g : G V) (nodes : List Nat) (n : Nat) (hn : n ∈ nodes) (hl : n ∉ g.delNodes) (hb : n < g.nodeEB) :
    createNodes O chunk hc g nodes = .error "node" := by
  simp [createNodes, hC.create_refuses_live (nodeIds g) nodes n hn hl hb]
theorem createNodes_ok (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat)
    (s : IdS) (hs : O.create (nodeIds g) nodes = some s) :
    createNodes O chunk hc g nodes = .ok (growForNodes chunk hc (setNodeIds g s) nodes) := by
  simp [createNodes, hs]

/-! ## Construction -/

def newG (n e version : Nat) (name : String) : G V :=
  { name, nodeCap := n, relCap := e, nodeCount := 0, relCount := 0, delNodes := [], delRels := [],
    zero := Mat.empty 0 0, adj := Mat.empty n n, adjT := Mat.empty n n, nodeLabels := Mat.empty 0 0,
    relTypes := fun _ => none, labelMs := [], relMs := [], endpoints := fun _ => none, attrs := [],
    nodeAttrs := fun _ => [], relAttrs := fun _ => [], labels := [], labelsIndex := fun _ => none,
    types := [], constraints := [], version, schemaVersion := 0 }

-- RUST graph/src/graph/graph.rs `Graph::new` [PROVEN] Ids.newG_spec; adjacency transpose: AdjInv.AdjT_newG; chains (#3757): SchemaHash.newGC_inv (falkordb_index = FalkorDbIndex::new(): proofs/native_index)
/-- `Graph::new` (:818): both id spaces are `IdSpace::new()` (id_space.rs). -/
theorem newG_spec (n e v : Nat) (name : String) :
    let g : G V := newG n e v name
    LInv g ∧ TInv g ∧ nodeBound g = 0 ∧ relBound g = 0 ∧ maxNodeId g = 0 ∧
    nodeIds g = IdS.new ∧ relIds g = IdS.new := by
  simp [newG, LInv, TInv, nodeBound, relBound, maxNodeId, idx, nodeIds, relIds, IdS.new,
    IdS.bound, IdS.maxId]

/-- `restore` caps (:1000-1001): `IdSpace::restored(count, deleted).bound()
.next_multiple_of(chunk).max(64)`. -/
def restoreCap (chunk count ndel : Nat) : Nat := max (nextMul chunk (count + ndel)) 64

/-- `restore`'s id spaces (:993-994) and caps: the restored space opens a
batch exactly at the decoded boundary, and the cap covers it. -/
theorem restore_ids (chunk count : Nat) (del : List Nat) :
    let s := IdS.restored count del
    s.live = count ∧ s.recycled = del ∧ s.entryBound = s.bound ∧ s.taken = [] ∧
    s.bound ≤ restoreCap chunk count del.length := by
  have := nextMul_ge chunk (count + del.length)
  simp [IdS.restored, IdS.bound, restoreCap]; omega

theorem restoreCap_covers (chunk count ndel : Nat) :
    count + ndel ≤ restoreCap chunk count ndel ∧ 64 ≤ restoreCap chunk count ndel := by
  have := nextMul_ge chunk (count + ndel)
  unfold restoreCap; omega

/-- Tier clamp (:978-981): `acc = len; for slot in starts.rev() { acc = min(acc, slot); slot = acc }`. -/
def clampTiers (len s0 s1 s2 : Nat) : Nat × Nat × Nat :=
  let a2 := min len s2
  let a1 := min a2 s1
  let a0 := min a1 s0
  (a0, a1, a2)

theorem clampTiers_mono (len s0 s1 s2 : Nat) :
    let r := clampTiers len s0 s1 s2
    r.1 ≤ r.2.1 ∧ r.2.1 ≤ r.2.2 ∧ r.2.2 ≤ len := by
  simp only [clampTiers]; omega

/-- `NameMap::from_names` (schema.rs, #3757) builds the label (and type) index by
`ids.entry(name).or_insert(id)` over `names.iter().enumerate()`: a name listed twice keeps
its first position. -/
def fromNamesIdx : List String → Nat → (String → Option Nat) → (String → Option Nat)
  | [], _, m => m
  | a :: l, i, m =>
    fromNamesIdx l (i + 1) (if (m a).isSome then m else fun t => if t = a then some i else m t)

theorem orInsert_idx (p : List String) (m : String → Option Nat) (a : String)
    (hm : ∀ t, m t = idx p t) (t : String) :
    (if (m a).isSome then m else fun t => if t = a then some p.length else m t) t =
      idx (p ++ [a]) t := by
  rw [idx_append, ← hm t]
  by_cases hs : (m a).isSome = true
  · simp only [hs, ↓reduceIte]
    cases hmt : m t with
    | some i => rfl
    | none =>
      by_cases ha : a = t
      · subst ha; simp [hmt] at hs
      · simp [ha]
  · simp only [hs, Bool.false_eq_true, ↓reduceIte]
    have hma : m a = none := by simpa using hs
    by_cases ha : t = a
    · subst ha; simp [hma]
    · have : a ≠ t := fun e => ha e.symm
      cases hmt : m t <;> simp [ha, this]

theorem fromNamesIdx_spec : ∀ (l p : List String) (m : String → Option Nat),
    (∀ t, m t = idx p t) → ∀ s, fromNamesIdx l p.length m s = idx (p ++ l) s
  | [], p, m, hm, s => by simpa [fromNamesIdx] using hm s
  | a :: l, p, m, hm, s => by
    have := fromNamesIdx_spec l (p ++ [a]) _ (orInsert_idx p m a hm) s
    simpa [fromNamesIdx] using this

/-- **`restore_LInv_any`** (#3757): `restore` re-establishes the label-table invariant
(`labelsIndex = idx labels`, first position) from *any* decoded label list, duplicates
included. -/
theorem restore_LInv_any (labels : List String) (s : String) :
    fromNamesIdx labels 0 (fun _ => none) s = idx labels s := by
  have := fromNamesIdx_spec labels [] (fun _ => none) (fun t => by simp [idx]) s
  simpa using this

/-- `restore` re-establishes the label-table invariant from a duplicate-free
decoded label list. -/
theorem restore_LInv (labels : List String) (_h : labels.Nodup) (s : String) :
    fromNamesIdx labels 0 (fun _ => none) s = idx labels s :=
  restore_LInv_any labels s

/-- `restore`'s endpoint index: every decoded edge is resolvable, provided
edge ids are unique (they are: one tensor entry per id). -/
def fillEndpoints (es : List (Nat × Nat × Nat)) (ep : Nat → Option (Nat × Nat)) : Nat → Option (Nat × Nat) :=
  es.foldl (fun f (s, d, e) => fun x => if x = e then some (s, d) else f x) ep

theorem fillEndpoints_spec : ∀ (es : List (Nat × Nat × Nat)) (ep : Nat → Option (Nat × Nat)) (e : Nat),
    (es.map (·.2.2)).Nodup →
    fillEndpoints es ep e = match es.find? (·.2.2 == e) with
      | some t => some (t.1, t.2.1) | none => ep e
  | [], _, _, _ => rfl
  | (s, d, e') :: es, ep, e, hn => by
    simp only [List.map_cons, List.nodup_cons] at hn
    show fillEndpoints es (fun x => if x = e' then some (s, d) else ep x) e = _
    rw [fillEndpoints_spec es _ e hn.2]
    simp only [List.find?_cons]
    by_cases he : e' = e
    · subst he
      have : es.find? (·.2.2 == e') = none := by
        rw [List.find?_eq_none]; intro x hx; simp only [beq_iff_eq]
        intro hxe; exact hn.1 (hxe ▸ List.mem_map_of_mem hx)
      simp [this]
    · have : (e' == e) = false := by simp [he]
      simp only [this]
      cases es.find? (·.2.2 == e) <;> simp [Ne.symm he]

/-- `new_version` (:1006): same logical graph, `version + 1`
(`dup`/`Arc` clones share content — proofs/versioned_matrix `Cow`), and each
id space cloned with a fresh batch (`IdSpace::new_version`). -/
def newVersion (g : G V) : G V :=
  setRelIds (setNodeIds { g with version := g.version + 1 } (nodeIds g).newVersion) (relIds g).newVersion

-- RUST graph/src/graph/graph.rs `Graph::new_version` [PROVEN] Ids.newVersion_spec (fresh batch per version; the adjacency transpose dup'd with the rest: AdjInv.AdjT_newVersion); chains copied (#3757): SchemaHash.newVersionGC_inv, newVersionGC_model (falkordb_index cloned: proofs/native_index)
/-- The fork has the same live ids and free sets, a batch opened at the
current boundary, and an empty ledger — the previous batch's `taken` never
reaches a published version. -/
theorem newVersion_spec (g : G V) :
    (newVersion g).version = g.version + 1 ∧
    nodeIds (newVersion g) = ⟨g.nodeCount, g.delNodes, nodeBound g, []⟩ ∧
    relIds (newVersion g) = ⟨g.relCount, g.delRels, relBound g, []⟩ ∧
    ({ newVersion g with version := g.version, nodeEB := g.nodeEB, nodeTaken := g.nodeTaken, relEB := g.relEB, relTaken := g.relTaken } : G V) = g := by
  simp [newVersion, setNodeIds, setRelIds, nodeIds, relIds, IdS.newVersion, IdS.restored,
    nodeBound, relBound, IdS.bound]

/-! ### Node half of `rebuild_derived_matrices` `node_cap.max(saved)`

Decoded matrices keep the saving server's `node_cap` (up to 25% past the highest id
under `grow_cap`), while `restore` sets `node_cap` from that id. The rebuild
takes `node_cap.max(saved)` before `resize_node_matrices`, so a load never shrinks a
node matrix. Tensor dimensions are not modelled on `Ten`; the tensor half
(`Tensor::resize` never shrinks) is proven in `versioned_matrix`. -/

def maxL : List Nat → Nat
  | [] => 0
  | x :: xs => max x (maxL xs)

theorem le_maxL : ∀ {l : List Nat} {x : Nat}, x ∈ l → x ≤ maxL l
  | _ :: _, _, .head _ => Nat.le_max_left _ _
  | y :: ys, x, .tail _ h => by have := le_maxL h; simp [maxL]; omega

/-- `saved` (:1046-1056, in `rebuild_derived_matrices`): the largest node dimension of the decoded matrices. -/
def savedDim (g : G V) : Nat :=
  maxL (g.adj.nr :: g.adj.nc :: g.nodeLabels.nr :: g.labelMs.map (·.nr))

/-- `self.node_cap = self.node_cap.max(saved); self.resize_node_matrices()`, then the adjacency
transpose rebuilt from the resized adjacency matrix (`adjacency_matrix_t = from_matrix(
adjacancy_matrix.extract().transpose())`: the RDB does not carry it, `restore` leaves it `0 × 0`). -/
def rebuildNodeMs (g : G V) : G V :=
  let r := resizeNodeMs { g with nodeCap := max g.nodeCap (savedDim g) }
  { r with adjT := r.adj.transpose }

/-- **A load never shrinks a node matrix**: the node cap only grows, and
the adjacency matrix, `node_labels` and every label matrix end at least as large as
they were decoded. -/
theorem rebuild_never_shrinks (g : G V) :
    let r := rebuildNodeMs g
    g.nodeCap ≤ r.nodeCap ∧ g.adj.nr ≤ r.adj.nr ∧ g.adj.nc ≤ r.adj.nc ∧
    g.nodeLabels.nr ≤ r.nodeLabels.nr ∧ (∀ m ∈ g.labelMs, m.nr ≤ r.nodeCap) ∧
    ∀ m ∈ r.labelMs, m.nr = r.nodeCap := by
  have h1 : g.adj.nr ≤ savedDim g := le_maxL (by simp)
  have h2 : g.adj.nc ≤ savedDim g := le_maxL (by simp)
  have h3 : g.nodeLabels.nr ≤ savedDim g := le_maxL (by simp)
  have h4 : ∀ m ∈ g.labelMs, m.nr ≤ savedDim g := fun m hm =>
    le_maxL (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_map_of_mem hm))))
  simp only [rebuildNodeMs, resizeNodeMs, Mat.resize]
  refine ⟨by omega, by omega, by omega, by omega, fun m hm => by have := h4 m hm; omega, ?_⟩
  intro m hm
  simp only [List.mem_map] at hm
  obtain ⟨m', _, rfl⟩ := hm
  rfl

-- RUST graph/src/graph/graph.rs `Graph::rebuild_derived_matrices` [PROVEN] Ids.rebuild_keeps_relTypes; the adjacency transpose rebuilt from the resized adjacency (#3591): AdjInv.AdjT_rebuildNodeMs (no hypothesis on the decoded graph) (the type column lives in the endpoint index since #3967; restored by endpoint_index EndpointGraph.restoreT); #3250 node half Ids.rebuildNodeMs (node_cap = max(node_cap, saved)): rebuild_never_shrinks, rebuild_keeps_entries (tensor rebuild_backward = GraphBLAS transpose; tensor dims not on Ten; Tensor::resize in versioned_matrix)
/-- **#3967: `rebuild_derived_matrices` has no type half.** Every edge's type is recorded by
`restore` with its endpoints (`EndpointGraph.restoreT_getType` in `endpoint_index`), and the
rebuild leaves the type column and the endpoints as they were. -/
theorem rebuild_keeps_relTypes (g : G V) :
    (rebuildNodeMs g).relTypes = g.relTypes ∧ (rebuildNodeMs g).endpoints = g.endpoints ∧
    (rebuildNodeMs g).relMs = g.relMs ∧ (rebuildNodeMs g).types = g.types := by
  simp [rebuildNodeMs, resizeNodeMs]

/-- …and keeps every decoded entry that lies inside the dimensions the load resizes to: for
`adj` its own `nr × nc`; for `node_labels` its own rows and the label count as columns; for a label
matrix its own rows and, label matrices being square (`nodeCap × nodeCap`), its rows as columns.
Scope: this does not cover a decoded `node_labels` with more columns than labels, or a non-square
label matrix, whose extra columns `Mat.resize` does cut; the statement makes no claim about them. -/
theorem rebuild_keeps_entries (g : G V) :
    (∀ p ∈ g.adj.ents, p.1 < g.adj.nr → p.2 < g.adj.nc → p ∈ (rebuildNodeMs g).adj.ents) ∧
    (∀ p ∈ g.nodeLabels.ents, p.1 < g.nodeLabels.nr → p.2 < g.labelMs.length →
      p ∈ (rebuildNodeMs g).nodeLabels.ents) ∧
    (∀ k (hk : k < g.labelMs.length), ∀ p ∈ (g.labelMs[k]).ents, p.1 < (g.labelMs[k]).nr →
      p.2 < (g.labelMs[k]).nr → p ∈ ((rebuildNodeMs g).labelMs[k]'(by simp [rebuildNodeMs, resizeNodeMs, hk])).ents) := by
  have h1 : g.adj.nr ≤ savedDim g := le_maxL (by simp)
  have h2 : g.adj.nc ≤ savedDim g := le_maxL (by simp)
  have h3 : g.nodeLabels.nr ≤ savedDim g := le_maxL (by simp)
  refine ⟨fun p hp a b => ?_, fun p hp a b => ?_, fun k hk p hp a b => ?_⟩
  · simp only [rebuildNodeMs, resizeNodeMs, Mat.resize, List.mem_filter]
    exact ⟨hp, by simp; omega⟩
  · simp only [rebuildNodeMs, resizeNodeMs, Mat.resize, List.mem_filter]
    exact ⟨hp, by simp; omega⟩
  · have h4 : (g.labelMs[k]).nr ≤ savedDim g :=
      le_maxL (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        (List.mem_map_of_mem (List.getElem_mem hk)))))
    simp only [rebuildNodeMs, resizeNodeMs, List.getElem_map, Mat.resize, List.mem_filter]
    exact ⟨hp, by simp; omega⟩

/-- `trim_attr_stores` (:1078): arena slop only — the logical stores are unchanged. -/
def trimAttrStores (g : G V) : G V := g
-- RUST graph/src/graph/graph.rs `Graph::trim_attr_stores` [PROVEN] Ids.trimAttrStores_id (private since #3641; called by finish_version)
theorem trimAttrStores_id (g : G V) : trimAttrStores g = g := rfl

-- RUST graph/src/graph/graph.rs `Graph::end_id_quarantine` [PROVEN] Ids.endIdQuarantine (#3641): endIdQuarantine_id (IdSpace::end_quarantine empties only `quarantined`, outside IdS: proofs/id_space IdSpace.endQuarantine_spec)
/-- `end_id_quarantine` (graph.rs, #3641): `node_ids.end_quarantine()` then
`relationship_ids.end_quarantine()`. `IdSpace::end_quarantine` empties the `quarantined` set and
changes no other field (proofs/id_space `IdSpace.endQuarantine_spec`); `quarantined` only makes
`reserve` skip ids (`reserve_not_quarantined`) and is not part of `IdS`, so on this project's
state (`live`, `recycled`, `entry_bound`, `taken`, both spaces) the call is the identity. -/
def endIdQuarantine (g : G V) : G V := g
theorem endIdQuarantine_id (g : G V) : endIdQuarantine g = g := rfl

-- RUST graph/src/graph/graph.rs `Graph::finish_version` [PROVEN] Ids.finishVersion (= endIdQuarantine ∘ trimAttrStores, #3641): finishVersion_id (neither changes the logical graph)
/-- `finish_version` (graph.rs, #3641): what a version does once, before it is published
(`MvccGraph::prepare`): `trim_attr_stores` then `end_id_quarantine`. Neither changes the logical
graph, so publishing a version loses nothing: counters, recycle bins, matrices, schema and
attribute stores are exactly those of the fork. -/
def finishVersion (g : G V) : G V := endIdQuarantine (trimAttrStores g)
theorem finishVersion_id (g : G V) : finishVersion g = g := rfl

end GQ
