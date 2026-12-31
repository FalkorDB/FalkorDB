import GraphQueries.Constraints
/-
# Accessors and newtype glue (graph.rs)

Each Rust accessor is a one-line projection or a call into a function
modelled elsewhere; the theorem states exactly what it returns.

| here | there (graph.rs) |
| --- | --- |
| `labelIdToUsize`… | `From` impls :227,:233,:239,:245,:251,:257; `NodeOpError::from` ; `Plan::new`  |
| `nameOf`… `constraintsOf` | `name` , `node_count` , `relationship_count` , `property_key_count` , `node_cap` , `labels_count` , `get_labels` , `get_label_by_id` , `get_types` , `get_type` , `get_attrs` , `node_attribute_count` , `deleted_*` , `label_matrices` , `adjacency_matrix` , `relationship_tensors` , `relationship_matrices_iter` , `relationship_attrs` , `constraints(_mut)` :4484/:4488 |
| `getNodeAttribute`… | `get_node_attribute` , `_by_idx` , `get_node_attributes_by_idx` , relationship twins :3480/:3493/:3514, `get_node_attrs` , `get_node_all_attrs` , `_by_id` , `get_node_attr_count` , relationship twins :3639-3663, `get_*_attribute_id` :1506/:1519/:1532, `get_*_attribute_names` :5150/:5156, `build_global_attrs` , `estimate_entity_attr_size`  |
-/
namespace GQ
variable {V : Type}

/-! ## Newtypes: `LabelId`/`TypeId` → usize, `NodeId`/`RelationshipId` ↔ u64 are identity wrappers. -/
structure NodeId where v : Nat deriving DecidableEq
def nodeIdOf (x : Nat) : NodeId := ⟨x⟩
def nodeIdTo (n : NodeId) : Nat := n.v
-- RUST graph/src/graph/graph.rs `<NodeId as From<u64>>::from` [PROVEN] Accessors.nodeId_roundtrip
-- RUST graph/src/graph/graph.rs `<u64 as From<NodeId>>::from` [PROVEN] Accessors.nodeId_roundtrip
-- RUST graph/src/graph/graph.rs `<RelationshipId as From<u64>>::from` [PROVEN] Accessors.nodeId_roundtrip (RelId)
-- RUST graph/src/graph/graph.rs `<u64 as From<RelationshipId>>::from` [PROVEN] Accessors.nodeId_roundtrip (RelId)
theorem nodeId_roundtrip (x : Nat) : nodeIdTo (nodeIdOf x) = x := rfl
theorem nodeId_roundtrip' (n : NodeId) : nodeIdOf (nodeIdTo n) = n := rfl
/-- `RelationshipId`, `LabelId`, `TypeId` are the same shape. -/
abbrev RelId := NodeId

/-- `NodeOpError` (graph.rs): `IdSpace { kind, source }`;
`DanglingRelationship { id }` (graph.rs), raised by
`verify_created_relationships` (`Ids.verifyCreatedRels`). -/
inductive NodeOpError | graph (s : String) | idSpace (kind : String) (code : Nat)
  | danglingRelationship (id : Nat) deriving DecidableEq
def nodeOpErrorOf (s : String) : NodeOpError := .graph s
-- RUST graph/src/graph/graph.rs `<NodeOpError as From<String>>::from` [PROVEN] Accessors.nodeOpErrorOf_spec
theorem nodeOpErrorOf_spec (s : String) : nodeOpErrorOf s = .graph s := rfl
/-- `NodeOpError::node` (:382) / `::relationship` (:391): the id-space refusal
tagged with its entity kind — the `Except String` tag used in Ids.lean. -/
def nodeOpErrorNode (code : Nat) : NodeOpError := .idSpace "node" code
def nodeOpErrorRel (code : Nat) : NodeOpError := .idSpace "relationship" code
-- RUST graph/src/graph/graph.rs `NodeOpError::node` [PROVEN] Accessors.nodeOpErrorKind_spec
-- RUST graph/src/graph/graph.rs `NodeOpError::relationship` [PROVEN] Accessors.nodeOpErrorKind_spec
theorem nodeOpErrorKind_spec (c : Nat) :
    nodeOpErrorNode c = .idSpace "node" c ∧ nodeOpErrorRel c = .idSpace "relationship" c ∧
    nodeOpErrorNode c ≠ nodeOpErrorRel c := by
  simp [nodeOpErrorNode, nodeOpErrorRel]

structure Plan where
  cached : Bool
  paramsOffset : Nat
def planNew (cached : Bool) (off : Nat) : Plan := ⟨cached, off⟩
-- RUST graph/src/graph/graph.rs `Plan::new` [PROVEN] Accessors.planNew_spec
theorem planNew_spec (c : Bool) (o : Nat) : (planNew c o).cached = c ∧ (planNew c o).paramsOffset = o :=
  ⟨rfl, rfl⟩

/-! ## Graph field accessors -/

def propertyKeyCount (g : G V) : Nat := g.attrs.length
def nodeAttributeCount (g : G V) : Nat := g.attrs.length
def labelsCount (g : G V) : Nat := g.labels.length
def labelById (g : G V) (i : Nat) : Option String := g.labels[i]?   -- `None` = index panic
def typeById (g : G V) (i : Nat) : Option String := g.types[i]?

-- RUST graph/src/graph/graph.rs `Graph::property_key_count` [PROVEN] Accessors.propertyKeyCount_eq
-- RUST graph/src/graph/graph.rs `Graph::node_attribute_count` [PROVEN] Accessors.propertyKeyCount_eq
theorem propertyKeyCount_eq (g : G V) : propertyKeyCount g = nodeAttributeCount g := rfl

-- RUST graph/src/graph/graph.rs `Graph::get_labels` [PROVEN] Accessors.labelById_getLabelId
-- RUST graph/src/graph/graph.rs `Graph::get_label_by_id` [PROVEN] Accessors.labelById_getLabelId
theorem labelById_getLabelId (g : G V) (h : LInv g) (s : String) (i : Nat)
    (hi : getLabelId g s = some i) : labelById g i = some s := by
  unfold labelById; rw [getLabelId, h.1] at hi; exact idx_get _ _ _ hi

-- RUST graph/src/graph/graph.rs `Graph::get_types` [PROVEN] Accessors.typeById_getTypeId
-- RUST graph/src/graph/graph.rs `Graph::get_type` [PROVEN] Accessors.typeById_getTypeId
theorem typeById_getTypeId (g : G V) (s : String) (i : Nat) (hi : getTypeId g s = some i) :
    typeById g i = some s := idx_get _ _ _ hi

-- RUST graph/src/graph/graph.rs `Graph::labels_count` [PROVEN] Accessors.labelsCount_eq
theorem labelsCount_eq (g : G V) (h : LInv g) : labelsCount g = g.labelMs.length := h.2.symm

-- RUST graph/src/graph/graph.rs `Graph::deleted_nodes_count` [PROVEN] Accessors.deletedCounts
-- RUST graph/src/graph/graph.rs `Graph::deleted_nodes` [PROVEN] Accessors.deletedCounts
-- RUST graph/src/graph/graph.rs `Graph::deleted_relationships_count` [PROVEN] Accessors.deletedCounts
-- RUST graph/src/graph/graph.rs `Graph::deleted_relationships` [PROVEN] Accessors.deletedCounts
theorem deletedCounts (g : G V) : nodeBound g - g.nodeCount = g.delNodes.length ∧
    relBound g - g.relCount = g.delRels.length := by
  simp [nodeBound, relBound, nodeIds, relIds, IdS.bound]

/-! ## Attribute accessors (one shared dictionary) -/

def getNodeAttribute (g : G V) (n : Nat) (s : String) : Option V := attrByName g.attrs g.nodeAttrs n s
def getRelAttribute (g : G V) (e : Nat) (s : String) : Option V := attrByName g.attrs g.relAttrs e s
def getNodeAttributeByIdx (g : G V) (n i : Nat) : Option V := byIdx g.nodeAttrs n i
def getRelAttributeByIdx (g : G V) (e i : Nat) : Option V := byIdx g.relAttrs e i
def getNodeAttrs (g : G V) (n : Nat) : List String := attrNames g.attrs g.nodeAttrs n
def getRelAttrs (g : G V) (e : Nat) : List String := attrNames g.attrs g.relAttrs e
def getNodeAllAttrs (g : G V) (n : Nat) : List (String × V) := attrPairs g.attrs g.nodeAttrs n
def getRelAllAttrs (g : G V) (e : Nat) : List (String × V) := attrPairs g.attrs g.relAttrs e
def getNodeAllAttrsById (g : G V) (n : Nat) : List (Nat × V) := g.nodeAttrs n
def getRelAllAttrsById (g : G V) (e : Nat) : List (Nat × V) := g.relAttrs e
def getNodeAttrCount (g : G V) (n : Nat) : Nat := attrCount g.nodeAttrs n
def getRelAttrCount (g : G V) (e : Nat) : Nat := attrCount g.relAttrs e
def getNodeAttributesByIdx (g : G V) (ids : List Nat) (i : Nat) (d : V) (out : List V) : List V :=
  batchByIdx g.nodeAttrs ids i d out
def getRelAttributesByIdx (g : G V) (ids : List Nat) (i : Nat) (d : V) (out : List V) : List V :=
  batchByIdx g.relAttrs ids i d out
/-- `get_node_attribute_id`, `get_relationship_attribute_id`, `get_global_attribute_id`:
three names for one dictionary lookup. -/
def getGlobalAttributeId (g : G V) (s : String) : Option Nat := getAttrId g.attrs s
/-- `get_node_attribute_names` / `get_relationship_attribute_names` / `build_global_attrs`. -/
def attributeNames (g : G V) : List String := g.attrs
def estimateSize (mem : Nat → Nat) (n : Nat) : Nat := mem n

-- RUST graph/src/graph/graph.rs `Graph::get_node_attribute_id` [PROVEN] Accessors.getNodeAttribute_spec (getGlobalAttributeId)
-- RUST graph/src/graph/graph.rs `Graph::get_node_attribute` [PROVEN] Accessors.getNodeAttribute_spec
-- RUST graph/src/graph/graph.rs `Graph::get_node_attribute_by_idx` [PROVEN] Accessors.getNodeAttribute_spec (byIdx)
/-- Name lookup = id lookup then indexed read (no `u16` aliasing under the cap). -/
theorem getNodeAttribute_spec (g : G V) (n : Nat) (s : String) (h : g.attrs.length ≤ MAXA) :
    getNodeAttribute g n s = (getGlobalAttributeId g s).bind (getNodeAttributeByIdx g n) :=
  attrByName_spec _ _ _ _ h
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attribute_id` [PROVEN] Accessors.getRelAttribute_spec
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attribute` [PROVEN] Accessors.getRelAttribute_spec
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attribute_by_idx` [PROVEN] Accessors.getRelAttribute_spec (byIdx)
-- RUST graph/src/graph/graph.rs `Graph::node_attrs` [PROVEN] Accessors (nodeAttrs projection) getNodeAttribute_spec
-- RUST graph/src/graph/graph.rs `Graph::relationship_attrs` [PROVEN] Accessors (relAttrs projection) getRelAttribute_spec
theorem getRelAttribute_spec (g : G V) (e : Nat) (s : String) (h : g.attrs.length ≤ MAXA) :
    getRelAttribute g e s = (getGlobalAttributeId g s).bind (getRelAttributeByIdx g e) :=
  attrByName_spec _ _ _ _ h

-- RUST graph/src/graph/graph.rs `Graph::get_attrs` [PROVEN] Accessors.node_rel_same_id
-- RUST graph/src/graph/graph.rs `Graph::get_global_attribute_id` [PROVEN] Accessors.node_rel_same_id
-- RUST graph/src/graph/graph.rs `Graph::get_node_attribute_names` [PROVEN] Accessors.node_rel_same_id
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attribute_names` [PROVEN] Accessors.node_rel_same_id
-- RUST graph/src/graph/graph.rs `Graph::build_global_attrs` [PROVEN] Accessors.node_rel_same_id
/-- One dictionary: node and relationship stores resolve a name to the same id. -/
theorem node_rel_same_id (g : G V) (s : String) :
    getGlobalAttributeId g s = getAttrId g.attrs s ∧ attributeNames g = g.attrs := ⟨rfl, rfl⟩

-- RUST graph/src/graph/graph.rs `Graph::get_node_attrs` [PROVEN] Accessors.getNodeAttrs_eq
-- RUST graph/src/graph/graph.rs `Graph::get_node_all_attrs` [PROVEN] Accessors.getNodeAttrs_eq
theorem getNodeAttrs_eq (g : G V) (n : Nat) : (getNodeAllAttrs g n).map (·.1) = getNodeAttrs g n :=
  attrPairs_names _ _ _
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attrs` [PROVEN] Accessors.getRelAttrs_eq
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_all_attrs` [PROVEN] Accessors.getRelAttrs_eq
theorem getRelAttrs_eq (g : G V) (e : Nat) : (getRelAllAttrs g e).map (·.1) = getRelAttrs g e :=
  attrPairs_names _ _ _
-- RUST graph/src/graph/graph.rs `Graph::get_node_all_attrs_by_id` [PROVEN] Accessors.getNodeAttrCount_eq
-- RUST graph/src/graph/graph.rs `Graph::get_node_attr_count` [PROVEN] Accessors.getNodeAttrCount_eq
theorem getNodeAttrCount_eq (g : G V) (n : Nat) : getNodeAttrCount g n = (getNodeAllAttrsById g n).length := rfl
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_all_attrs_by_id` [PROVEN] Accessors.getRelAttrCount_eq
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attr_count` [PROVEN] Accessors.getRelAttrCount_eq
theorem getRelAttrCount_eq (g : G V) (e : Nat) : getRelAttrCount g e = (getRelAllAttrsById g e).length := rfl
-- RUST graph/src/graph/graph.rs `Graph::get_node_attributes_by_idx` [PROVEN] Accessors.getNodeAttributesByIdx_spec
theorem getNodeAttributesByIdx_spec (g : G V) (ids : List Nat) (i : Nat) (d : V) (out : List V)
    (k : Nat) (hk : k < ids.length) :
    (getNodeAttributesByIdx g ids i d out)[out.length + k]? = some ((getNodeAttributeByIdx g ids[k] i).getD d) :=
  batchByIdx_get _ _ _ _ _ _ hk
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_attributes_by_idx` [PROVEN] Accessors.getRelAttributesByIdx_spec
theorem getRelAttributesByIdx_spec (g : G V) (ids : List Nat) (i : Nat) (d : V) (out : List V)
    (k : Nat) (hk : k < ids.length) :
    (getRelAttributesByIdx g ids i d out)[out.length + k]? = some ((getRelAttributeByIdx g ids[k] i).getD d) :=
  batchByIdx_get _ _ _ _ _ _ hk
-- RUST graph/src/graph/graph.rs `Graph::estimate_entity_attr_size` [PROVEN] Accessors.estimateSize_eq
theorem estimateSize_eq (mem : Nat → Nat) (n : Nat) : estimateSize mem n = mem n := rfl

-- RUST graph/src/graph/graph.rs `Graph::add_constraint_raw` [PROVEN] Accessors.addRaw_spec
theorem addRaw_spec (cs : List Constraint) (c : Constraint) :
    addRaw cs c = cs ++ [c] ∧ (addRaw cs c).length = cs.length + 1 := ⟨rfl, by simp [addRaw]⟩
-- RUST graph/src/graph/graph.rs `Graph::is_relationship_deleted` [PROVEN] Accessors.isRelDeleted_return; Delete.deleteRels_clears || IdSpaceContract discharged: IdRust.rustIdOps_contract (instances in IdRustUse)
theorem isRelDeleted_return (O : IdSpaceOps) (hC : IdSpaceContract O) (g r : G V) (id : Nat)
    (h : cancelRelId O g id = .ok r) : isRelDeleted r id = true := by
  unfold cancelRelId at h
  split at h
  · rename_i s hs
    cases h
    obtain ⟨h1, -⟩ := hC.cancel_ok _ _ _ hs
    simp only [isRelDeleted, IdS.isFree, relIds, setRelIds, h1, ins]
    by_cases hh : id ∈ g.delRels <;> simp [hh]
  · cases h
-- RUST graph/src/graph/graph.rs `Graph::type_edge_count` [PROVEN] Accessors.typeEdgeCount_eq
theorem typeEdgeCount_eq (g : G V) (i : Nat) (t : Ten) (h : g.relMs[i]? = some t) :
    typeEdgeCount g i = some t.length := by simp [typeEdgeCount, h, Ten.edgeCount]
-- RUST graph/src/graph/graph.rs `Graph::label_node_count_by_idx` [PROVEN] Accessors.labelNodeCountByIdx_eq
theorem labelNodeCountByIdx_eq (g : G V) (i : Nat) (m : Mat) (h : g.labelMs[i]? = some m) :
    labelNodeCountByIdx g i = some m.nvals := by simp [labelNodeCountByIdx, h]

end GQ
