import GraphQueries.Ids
/-
# Read-side queries

| here | there (graph.rs) |
| --- | --- |
| `nodeRels`        | `get_node_relationships`  |
| `nodeRelsByType`  | `get_node_relationships_by_type`  |
| `inDeg`/`outDeg`/`..ByType` | `get_node_indegree`  / `_by_type`  / `get_node_outdegree`  / `_by_type`  |
| `getNodesAll`/`getNodesOne`/`getNodesMany` | the three arms of `get_nodes`  |
| `nodeLabelIds`/`nodeLabelNames` | `get_node_label_ids`  / `get_node_labels`  |
| `srcDestRels`     | `get_src_dest_relationships`  |
| `relMatUnrestricted` | `build_relationship_matrix_unrestricted`  (`set_pattern` = pattern union) |
| `resolveLabelIds` | `resolve_label_ids`  |
| `relMatrix`       | `build_relationship_matrix`  (`rmxm`/`lmxm` by a label diagonal = row / column restriction) |
| `getRelationships`| `get_relationships`  |
| `relTypeId`       | `get_relationship_type_id`  (`expect` = `none`) |
| `relEndpoints`    | `endpoints_for_edge`  / `get_relationship_endpoints`  |
| `allEdges`        | `get_all_edges`  |
| `adjMatrix`/`symAdj` | `build_adjacency_matrix`  / `build_symmetric_adjacency_matrix`  |
-/
namespace GQ
variable {V : Type}

/-! ## Incident edges -/

-- RUST graph/src/graph/graph.rs `Graph::get_node_relationships` [PROVEN] Queries.nodeRels (incoming half drops src == dest): nodeRels_once (every incident edge of a tensor exactly once, self-loops included), nodeRels_eq_byType, inc_filter_agree
/-- `get_node_relationships` (graph.rs): per tensor the outgoing
half, then the incoming half minus its self-loops (`src != dest`; a self-loop is on the diagonal
of both halves and the outgoing one already produced it). -/
def nodeRels (g : G V) (n : Nat) : Ten :=
  g.relMs.flatMap (fun t => Ten.out t n ++ (Ten.inc t n).filter (fun e => e.1 != e.2.1))

inductive Dir | outgoing | incoming | both deriving DecidableEq

/-- `EdgeDirection::from_str` (graph.rs). -/
def dirOfStr : String → Option Dir
  | "outgoing" => some .outgoing | "incoming" => some .incoming | "both" => some .both | _ => none

-- RUST graph/src/graph/graph.rs `<EdgeDirection as std::str::FromStr>::from_str` [PROVEN] Queries.dirOfStr_spec
theorem dirOfStr_spec : dirOfStr "outgoing" = some .outgoing ∧ dirOfStr "incoming" = some .incoming ∧
    dirOfStr "both" = some .both ∧ dirOfStr "Both" = none := by decide

def selMats (g : G V) (types : List String) : List Ten :=
  if types = [] then g.relMs else types.filterMap (getRelMat g)

/-- One tensor's arm of `get_node_relationships_by_type`: with both halves,
the incoming half drops `src == n` (the self-loops the outgoing half already
produced). -/
def oneByType (n : Nat) (d : Dir) (t : Ten) : Ten :=
  match d with
  | .outgoing => Ten.out t n
  | .incoming => Ten.inc t n
  | .both => Ten.out t n ++ (Ten.inc t n).filter (·.1 != n)

def nodeRelsByType (g : G V) (n : Nat) (types : List String) (d : Dir) : Ten :=
  (selMats g types).flatMap (oneByType n d)

-- RUST graph/src/graph/graph.rs `Graph::get_node_relationships_by_type` [PROVEN] Queries.byType_both_once, byType_out, byType_in; #3084 restructured the matrix selection (all-types walked in place, typed gathered) = selMats unchanged
/-- `get_node_relationships_by_type(.., Both)` reports every incident edge
exactly once, self-loops included. -/
theorem byType_both_once (t : Ten) (n : Nat) (x : Nat × Nat × Nat) (hnd : t.Nodup) (hm : x ∈ t)
    (hi : x.1 = n ∨ x.2.1 = n) : (oneByType n .both t).count x = 1 := by
  obtain ⟨s, d, e⟩ := x
  simp only at hi
  by_cases hs : s = n
  · subst hs
    simp only [oneByType, Ten.out, Ten.inc, List.count_append]
    rw [List.count_filter (by simp), hnd.count_of_mem hm, List.count_eq_zero.2 (by simp)]
  · have hd := hi.resolve_left hs; subst hd
    simp only [oneByType, Ten.out, Ten.inc, List.count_append]
    rw [List.count_eq_zero.2 (by simp [hs]), List.count_filter (by simp [hs]),
      List.count_filter (by simp), hnd.count_of_mem hm]

/-- On the incoming half of `n` (every entry's `dest` is `n`) the two spellings of the self-loop
filter agree: `get_node_relationships` filters `src != dest`, `get_node_relationships_by_type` filters
`src != id`. -/
theorem inc_filter_agree (t : Ten) (n : Nat) :
    (Ten.inc t n).filter (fun e => e.1 != e.2.1) = (Ten.inc t n).filter (·.1 != n) := by
  apply List.filter_congr
  intro e he
  simp only [Ten.inc, List.mem_filter, beq_iff_eq] at he
  rw [he.2]

/-- `get_node_relationships` reports every incident edge of one tensor exactly
once, a self-loop included. -/
theorem nodeRels_once (t : Ten) (n : Nat) (x : Nat × Nat × Nat) (hnd : t.Nodup) (hm : x ∈ t)
    (hi : x.1 = n ∨ x.2.1 = n) :
    (Ten.out t n ++ (Ten.inc t n).filter (fun e => e.1 != e.2.1)).count x = 1 := by
  rw [inc_filter_agree]; exact byType_both_once t n x hnd hm hi

/-- Outgoing-only / incoming-only by type list = the plain out / in scans. -/
theorem byType_out (g : G V) (n : Nat) (types : List String) :
    nodeRelsByType g n types .outgoing = (selMats g types).flatMap (Ten.out · n) := by
  rfl
theorem byType_in (g : G V) (n : Nat) (types : List String) :
    nodeRelsByType g n types .incoming = (selMats g types).flatMap (Ten.inc · n) := by
  rfl

def inDeg (g : G V) (n : Nat) : Nat := (g.relMs.map (Ten.colDegree · n)).sum
def outDeg (g : G V) (n : Nat) : Nat := (g.relMs.map (Ten.rowDegree · n)).sum
def inDegByType (g : G V) (n : Nat) (types : List String) : Nat :=
  ((types.filterMap (getRelMat g)).map (Ten.colDegree · n)).sum
def outDegByType (g : G V) (n : Nat) (types : List String) : Nat :=
  ((types.filterMap (getRelMat g)).map (Ten.rowDegree · n)).sum

theorem sum_len {α} (f : α → List β) : ∀ (l : List α), (l.map (fun t => (f t).length)).sum = (l.flatMap f).length
  | [] => rfl
  | a :: l => by simp only [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append, sum_len f l]

theorem selMats_nil (g : G V) : selMats g [] = g.relMs := ite_eq_left rfl
theorem selMats_ne (g : G V) (types : List String) (h : types ≠ []) :
    selMats g types = types.filterMap (getRelMat g) := ite_eq_right h

/-- `get_node_relationships` is `get_node_relationships_by_type` over every type, both directions. -/
theorem nodeRels_eq_byType (g : G V) (n : Nat) : nodeRels g n = nodeRelsByType g n [] .both := by
  simp only [nodeRels, nodeRelsByType, selMats_nil, inc_filter_agree]
  rfl

-- RUST graph/src/graph/graph.rs `Graph::relationship_matrices_iter` [PROVEN] Queries.inDeg_eq (relMs iteration)
-- RUST graph/src/graph/graph.rs `Graph::get_node_indegree` [PROVEN] Queries.inDeg_eq
-- RUST graph/src/graph/graph.rs `Graph::relationship_tensors` [PROVEN] Queries.inDeg_eq (relMs projection)
/-- Degrees count exactly the edges the incident-edge scans enumerate. -/
theorem inDeg_eq (g : G V) (n : Nat) : inDeg g n = (nodeRelsByType g n [] .incoming).length := by
  rw [byType_in, selMats_nil]; exact sum_len (Ten.inc · n) g.relMs
-- RUST graph/src/graph/graph.rs `Graph::get_node_outdegree` [PROVEN] Queries.outDeg_eq
theorem outDeg_eq (g : G V) (n : Nat) : outDeg g n = (nodeRelsByType g n [] .outgoing).length := by
  rw [byType_out, selMats_nil]; exact sum_len (Ten.out · n) g.relMs
-- RUST graph/src/graph/graph.rs `Graph::get_node_indegree_by_type` [PROVEN] Queries.inDegByType_eq
theorem inDegByType_eq (g : G V) (n : Nat) (types : List String) (h : types ≠ []) :
    inDegByType g n types = (nodeRelsByType g n types .incoming).length := by
  rw [byType_in, selMats_ne g types h]; exact sum_len (Ten.inc · n) _
-- RUST graph/src/graph/graph.rs `Graph::get_node_outdegree_by_type` [PROVEN] Queries.outDegByType_eq
theorem outDegByType_eq (g : G V) (n : Nat) (types : List String) (h : types ≠ []) :
    outDegByType g n types = (nodeRelsByType g n types .outgoing).length := by
  rw [byType_out, selMats_ne g types h]; exact sum_len (Ten.out · n) _

/-! ## Node scans -/

def getNodesAll (g : G V) (lo : Nat) : List Nat :=
  if g.nodeCount = 0 then [] else
  ((List.range (maxNodeId g + 1)).filter (lo ≤ ·)).filter (fun n => n ∉ g.delNodes)

-- RUST graph/src/graph/graph.rs `Graph::get_nodes` [PROVEN] Queries.getNodesAll_mem, getNodesAll_empty, getNodesMany_mem, getNodesMany_missing
/-- Unfiltered `MATCH (n)`: the ids `[lo, max_node_id]` not in the bin. -/
theorem getNodesAll_mem (g : G V) (lo n : Nat) (h : g.nodeCount ≠ 0) :
    n ∈ getNodesAll g lo ↔ lo ≤ n ∧ n < nodeBound g ∧ n ∉ g.delNodes := by
  have := maxNodeId_lt g h
  simp only [getNodesAll, h, ite_false, List.mem_filter, List.mem_range, decide_eq_true_eq]
  rw [this]
  constructor
  · rintro ⟨⟨a, b⟩, c⟩; exact ⟨b, a, c⟩
  · rintro ⟨a, b, c⟩; exact ⟨⟨b, a⟩, c⟩

theorem getNodesAll_empty (g : G V) (lo : Nat) (h : g.nodeCount = 0) : getNodesAll g lo = [] := by
  simp [getNodesAll, h]

def getNodesOne (g : G V) (lab : String) (lo : Nat) : List Nat :=
  match getLabelMat g lab with
  | some m => (m.rowsFrom lo).map (·.1)
  | none => []

/-- Several labels: the first matrix `eWiseMult`'d with the rest (pattern
intersection); a missing label gives the 0×0 zero matrix. -/
def getNodesMany (g : G V) (labs : List String) (lo : Nat) : List Nat :=
  match labs.mapM (getLabelMat g) with
  | some (m :: ms) => ((m.ents.filter (fun p => ms.all (fun m' => decide (p ∈ m'.ents)))).filter (lo ≤ ·.1)).map (·.1)
  | _ => []

theorem getNodesMany_mem (g : G V) (labs : List String) (lo n : Nat) (m : Mat) (ms : List Mat)
    (h : labs.mapM (getLabelMat g) = some (m :: ms)) :
    n ∈ getNodesMany g labs lo ↔ ∃ c, (n, c) ∈ m.ents ∧ (∀ m' ∈ ms, (n, c) ∈ m'.ents) ∧ lo ≤ n := by
  simp only [getNodesMany, h, List.mem_map, List.mem_filter, List.all_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨a, c⟩, ⟨⟨h1, h2⟩, h3⟩, rfl⟩; exact ⟨c, h1, h2, h3⟩
  · rintro ⟨c, h1, h2, h3⟩; exact ⟨(n, c), ⟨⟨h1, h2⟩, h3⟩, rfl⟩

theorem getNodesMany_missing (g : G V) (labs : List String) (lo : Nat)
    (h : labs.mapM (getLabelMat g) = none) : getNodesMany g labs lo = [] := by
  simp [getNodesMany, h]

def nodeLabelIds (g : G V) (n : Nat) : List Nat := (g.nodeLabels.row n).map (·.2)
def nodeLabelNames (g : G V) (n : Nat) : List String := (nodeLabelIds g n).map (g.labels[·]?.getD "")

-- RUST graph/src/graph/graph.rs `Graph::get_node_label_ids` [PROVEN] Queries.nodeLabelIds_mem
theorem nodeLabelIds_mem (g : G V) (n l : Nat) : l ∈ nodeLabelIds g n ↔ (n, l) ∈ g.nodeLabels.ents := by
  simp [nodeLabelIds, Mat.row]

-- RUST graph/src/graph/graph.rs `Graph::get_node_labels` [PROVEN] Queries.nodeLabelNames_mem
theorem nodeLabelNames_mem (g : G V) (n l : Nat) (s : String) (h : g.labels[l]? = some s)
    (hm : (n, l) ∈ g.nodeLabels.ents) : s ∈ nodeLabelNames g n := by
  simp only [nodeLabelNames, List.mem_map]
  exact ⟨l, (nodeLabelIds_mem g n l).2 hm, by simp [h]⟩

/-! ## Relationship matrices -/

def srcDestRels (g : G V) (s d : Nat) (types : List String) : List Nat :=
  ((if types = [] then g.types else types).filterMap (getRelMat g)).flatMap (Ten.pair · s d)

-- RUST graph/src/graph/graph.rs `Graph::get_src_dest_relationships` [PROVEN] Queries.srcDestRels_mem
theorem srcDestRels_mem (g : G V) (s d e : Nat) (types : List String) :
    e ∈ srcDestRels g s d types ↔
    ∃ t ∈ (if types = [] then g.types else types), ∃ tn, getRelMat g t = some tn ∧ (s, d, e) ∈ tn := by
  simp only [srcDestRels, List.mem_flatMap, List.mem_filterMap, Ten.pair, List.mem_map,
    List.mem_filter, Bool.and_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨tn, ⟨t, ht, hg⟩, ⟨⟨s', d', e'⟩, ⟨hm, rfl, rfl⟩, rfl⟩⟩; exact ⟨t, ht, tn, hg, hm⟩
  · rintro ⟨t, ht, tn, hg, hm⟩; exact ⟨tn, ⟨t, ht, hg⟩, ⟨(s, d, e), ⟨hm, rfl, rfl⟩, rfl⟩⟩

def relBase (g : G V) (types : List String) : List (Nat × Nat) :=
  match types.filterMap (getRelMat g) with
  | [] => g.adj.ents
  | m :: rest => Ten.pattern m ++ rest.flatMap Ten.pattern

def relMatUnrestricted (g : G V) (types : List String) : Option (List (Nat × Nat)) :=
  if types ≠ [] ∧ types.filterMap (getRelMat g) = [] then none else some (relBase g types)

theorem relBase_mem (g : G V) (types : List String) (h : types.filterMap (getRelMat g) ≠ []) (s d : Nat) :
    (s, d) ∈ relBase g types ↔ ∃ tn ∈ types.filterMap (getRelMat g), ∃ e, (s, d, e) ∈ tn := by
  unfold relBase
  split
  · rename_i hms; exact absurd hms h
  · rename_i m rest hms
    rw [hms]
    simp only [Ten.pattern, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_cons]
    constructor
    · rintro (⟨⟨a, b, e⟩, hm, he⟩ | ⟨tn, htn, ⟨a, b, e⟩, hm, he⟩) <;> cases he
      · exact ⟨m, Or.inl rfl, e, hm⟩
      · exact ⟨tn, Or.inr htn, e, hm⟩
    · rintro ⟨tn, (rfl | htn), e, hm⟩
      · exact Or.inl ⟨(s, d, e), hm, rfl⟩
      · exact Or.inr ⟨tn, htn, (s, d, e), hm, rfl⟩

-- RUST graph/src/graph/graph.rs `Graph::build_relationship_matrix_unrestricted` [PROVEN] Queries.relMatUnrestricted_mem, relMatUnrestricted_none (#3471: the delta-minus mask is now structural, Descriptor::SC: a stored entry of fwd_dm hides the base entry whatever its value, which is what the logical-set model of set_pattern assumes)
theorem relMatUnrestricted_mem (g : G V) (types : List String) (h : types ≠ [])
    (r : List (Nat × Nat)) (hr : relMatUnrestricted g types = some r) (s d : Nat) :
    (s, d) ∈ r ↔ ∃ tn ∈ types.filterMap (getRelMat g), ∃ e, (s, d, e) ∈ tn := by
  simp only [relMatUnrestricted] at hr
  split at hr
  · cases hr
  · rename_i hne
    cases hr
    exact relBase_mem g types (fun hm => hne ⟨h, hm⟩) s d

theorem relMatUnrestricted_none (g : G V) (types : List String) :
    relMatUnrestricted g types = none ↔ types ≠ [] ∧ types.filterMap (getRelMat g) = [] := by
  simp only [relMatUnrestricted]
  split
  · simp_all
  · simp_all

def resolveLabelIds (g : G V) (labs : List String) : Option (List Nat) := labs.mapM (getLabelId g)

-- RUST graph/src/graph/graph.rs `Graph::resolve_label_ids` [PROVEN] Queries.resolveLabelIds_none
theorem resolveLabelIds_none (g : G V) (labs : List String) (s : String) (hs : s ∈ labs)
    (h : getLabelId g s = none) : resolveLabelIds g labs = none := by
  unfold resolveLabelIds
  induction labs with
  | nil => cases hs
  | cons a l ih =>
    rcases List.mem_cons.1 hs with rfl | hl
    · simp [h]
    · simp only [List.mapM_cons]; rw [ih hl]; cases getLabelId g a <;> rfl

def diagAll (ms : List Mat) (n : Nat) : Bool := ms.all (fun m => decide ((n, n) ∈ m.ents))

/-- `build_relationship_matrix`: union of the types' patterns (adjacency if
none given), rows restricted to nodes carrying every source label, columns to
nodes carrying every destination label; any unknown name → zero matrix. -/
def relMatrix (g : G V) (types srcL dstL : List String) : List (Nat × Nat) :=
  match srcL.mapM (getLabelMat g), dstL.mapM (getLabelMat g) with
  | some sm, some dm =>
    if types ≠ [] ∧ types.filterMap (getRelMat g) = [] then [] else
    (relBase g types).filter (fun p => (sm = [] || diagAll sm p.1) && (dm = [] || diagAll dm p.2))
  | _, _ => []

-- RUST graph/src/graph/graph.rs `Graph::build_relationship_matrix` [PROVEN] Queries.relMatrix_mem
theorem relMatrix_mem (g : G V) (types srcL dstL : List String) (sm dm : List Mat)
    (hs : srcL.mapM (getLabelMat g) = some sm) (hd : dstL.mapM (getLabelMat g) = some dm)
    (ht : types ≠ []) (a b : Nat) :
    (a, b) ∈ relMatrix g types srcL dstL ↔
    (∃ tn ∈ types.filterMap (getRelMat g), ∃ e, (a, b, e) ∈ tn) ∧
    (∀ m ∈ sm, (a, a) ∈ m.ents) ∧ (∀ m ∈ dm, (b, b) ∈ m.ents) := by
  simp only [relMatrix, hs, hd]
  by_cases hh : types.filterMap (getRelMat g) = []
  · simp [ht, hh]
  · have hne : ¬(types ≠ [] ∧ types.filterMap (getRelMat g) = []) := fun h => hh h.2
    rw [ite_eq_right hne]
    simp only [List.mem_filter, Bool.and_eq_true, Bool.or_eq_true, diagAll, List.all_eq_true,
      decide_eq_true_eq]
    rw [relBase_mem g types hh]
    apply and_congr Iff.rfl
    apply and_congr
    · constructor
      · rintro (h | h)
        · have : sm = [] := by simpa using h
          subst this; simp
        · exact h
      · intro h; exact Or.inr h
    · constructor
      · rintro (h | h)
        · have : dm = [] := by simpa using h
          subst this; simp
        · exact h
      · intro h; exact Or.inr h

def getRelationships (g : G V) (types srcL dstL : List String) (fromId toId : Option Nat) :
    List (Nat × Nat) :=
  (relMatrix g types srcL dstL).filter (fun p =>
    (match fromId with | some f => p.1 == f | none => true) &&
    (match toId with | some t => p.2 == t | none => true))

-- RUST graph/src/graph/graph.rs `Graph::get_relationships` [PROVEN] Queries.getRelationships_all
theorem getRelationships_all (g : G V) (types srcL dstL : List String) :
    getRelationships g types srcL dstL none none = relMatrix g types srcL dstL := by
  simp [getRelationships]

/-- `get_relationship_type_id`: the type column's entry, `expect`ed (#3967). -/
def relTypeId (g : G V) (e : Nat) : Option Nat := g.relTypes e

-- RUST graph/src/graph/graph.rs `Graph::get_relationship_type_id` [PROVEN] Queries.relTypeId_unique, relTypeId_none (type read from the endpoint index type column, #3967)
/-- An edge whose type-column entry is `t` (one type per edge: the column is a function
of the edge id), `get_relationship_type_id` returns it. -/
theorem relTypeId_unique (g : G V) (e t : Nat) (h : g.relTypes e = some t) :
    relTypeId g e = some t := by simp [relTypeId, h]

/-- An edge with no type (deleted, never created) is the `expect` panic. -/
theorem relTypeId_none (g : G V) (e : Nat) (h : g.relTypes e = none) :
    relTypeId g e = none := by simp [relTypeId, h]

def relEndpoints (g : G V) (e : Nat) : Option (Nat × Nat) := g.endpoints e
-- RUST graph/src/graph/graph.rs `Graph::endpoints_for_edge` [PROVEN] Queries.relEndpoints_eq, Delete.createRelsBulk_endpoints
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_endpoints` [PROVEN] Queries.relEndpoints_eq (panic = none)
theorem relEndpoints_eq (g : G V) (e : Nat) : relEndpoints g e = g.endpoints e := rfl

def allEdges (g : G V) (s : String) : Ten := (getRelMat g s).getD []
-- RUST graph/src/graph/graph.rs `Graph::get_relationship_matrix` [PROVEN] Queries.allEdges_unknown, srcDestRels_mem (getRelMat)
-- RUST graph/src/graph/graph.rs `Graph::get_all_edges` [PROVEN] Queries.allEdges_unknown
theorem allEdges_unknown (g : G V) (s : String) (h : s ∉ g.types) : allEdges g s = [] := by
  simp [allEdges, getRelMat, h]

-- RUST graph/src/graph/graph.rs `Graph::adjacency_matrix` [PROVEN] Queries.adjMatrix (adj projection)
-- RUST graph/src/graph/graph.rs `Graph::adjacency_matrix_t` [PROVEN] G.adjT projection; FirstRel.adjT_mem (row d = the sources of the relationships into d, under AdjT), Built_adjT (AdjT holds for every built graph), AdjT_rebuildNodeMs
def adjMatrix (g : G V) (types : List String) : List (Nat × Nat) :=
  match types with
  | [] => g.adj.ents
  | [t] => match getTypeId g t with
    | some i => Ten.pattern (g.relMs[i]?.getD [])
    | none => []
  | ts => ts.flatMap (fun t => match getTypeId g t with
    | some i => Ten.pattern (g.relMs[i]?.getD [])
    | none => [])

-- RUST graph/src/graph/graph.rs `Graph::build_adjacency_matrix` [PROVEN] Queries.adjMatrix_single
/-- The single-type fast path agrees with the general union. -/
theorem adjMatrix_single (g : G V) (t : String) :
    adjMatrix g [t] = [t].flatMap (fun t => match getTypeId g t with
      | some i => Ten.pattern (g.relMs[i]?.getD []) | none => []) := by
  simp [adjMatrix]

def symAdj (g : G V) (types : List String) : List (Nat × Nat) :=
  adjMatrix g types ++ (adjMatrix g types).map (fun p => (p.2, p.1))

-- RUST graph/src/graph/graph.rs `Graph::build_symmetric_adjacency_matrix` [PROVEN] Queries.symAdj_symm
theorem symAdj_symm (g : G V) (types : List String) (a b : Nat) :
    (a, b) ∈ symAdj g types ↔ (b, a) ∈ symAdj g types := by
  simp only [symAdj, List.mem_append, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro (h | ⟨⟨x, y⟩, h, rfl, rfl⟩)
    · exact Or.inr ⟨(a, b), h, rfl, rfl⟩
    · exact Or.inl h
  · rintro (h | ⟨⟨x, y⟩, h, rfl, rfl⟩)
    · exact Or.inr ⟨(b, a), h, rfl, rfl⟩
    · exact Or.inl h

end GQ
