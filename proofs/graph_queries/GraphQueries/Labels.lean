import GraphQueries.Delete
/-
# Label writes and node deletion

`node_labels_matrix` (node × label) and the per-label diagonals
`labels_matices[l]` must agree: `LabCons`. `set_all`/`set_product`/`remove`
are set insert/delete on logical contents (proofs/versioned_matrix
`VM.setAll`, `VM.setProduct`, `VM.remove`, all proven against `eff`).

| here | there (graph.rs) |
| --- | --- |
| `setLabelsProduct` | `set_node_labels_product`  |
| `setLabelsBulk`    | `set_nodes_labels_bulk`  |
| `removeLabels`     | `remove_nodes_labels`  |
| `deleteNodes`      | `delete_nodes`  |
-/
namespace GQ
variable {V : Type}

def lm (g : G V) (l : Nat) : Mat := (g.labelMs[l]?).getD (Mat.empty 0 0)

-- RUST graph/src/graph/graph.rs `Graph::label_matrices` [PROVEN] Labels.LabCons (labelMs projection)
/-- The two label representations agree. -/
def LabCons (g : G V) : Prop := ∀ n l, (n, n) ∈ (lm g l).ents ↔ (n, l) ∈ g.nodeLabels.ents

/-- Insert a list of coordinates one by one with `Mat.set`: an entry outside the matrix's
dimensions is dropped (`set_all` on a versioned matrix, `GrB_Matrix_setElement` rejects an
out-of-range index; the caller sees nothing). -/
def addPairs (m : Mat) (ps : List (Nat × Nat)) : Mat := ps.foldl (fun m p => m.set p.1 p.2) m

/-- The diagonal `(id, id)` of each id, as the per-label matrices store a label. -/
def addDiag (m : Mat) (ids : List Nat) : Mat := addPairs m (ids.map (fun i => (i, i)))

theorem Mat.set_nr (m : Mat) (i j : Nat) : (m.set i j).nr = m.nr := by
  unfold Mat.set; split <;> rfl

theorem Mat.set_nc (m : Mat) (i j : Nat) : (m.set i j).nc = m.nc := by
  unfold Mat.set; split <;> rfl

theorem Mat.mem_set (m : Mat) (i j a b : Nat) :
    (a, b) ∈ (m.set i j).ents ↔ (a, b) ∈ m.ents ∨ (a = i ∧ b = j ∧ i < m.nr ∧ j < m.nc) := by
  unfold Mat.set
  by_cases h : i < m.nr ∧ j < m.nc ∧ (i, j) ∉ m.ents
  · rw [if_pos h]
    simp only [List.mem_append, List.mem_singleton, Prod.mk.injEq]
    constructor
    · rintro (h1 | ⟨h1, h2⟩)
      · exact Or.inl h1
      · exact Or.inr ⟨h1, h2, h.1, h.2.1⟩
    · rintro (h1 | ⟨h1, h2, -⟩)
      · exact Or.inl h1
      · exact Or.inr ⟨h1, h2⟩
  · rw [if_neg h]
    constructor
    · exact Or.inl
    · rintro (h1 | ⟨rfl, rfl, h2, h3⟩)
      · exact h1
      · exact Classical.byContradiction fun hn => h ⟨h2, h3, hn⟩

theorem addPairs_nr (m : Mat) (ps : List (Nat × Nat)) : (addPairs m ps).nr = m.nr := by
  induction ps generalizing m with
  | nil => rfl
  | cons p ps ih => simp only [addPairs, List.foldl_cons] at ih ⊢; rw [ih, Mat.set_nr]

theorem addPairs_nc (m : Mat) (ps : List (Nat × Nat)) : (addPairs m ps).nc = m.nc := by
  induction ps generalizing m with
  | nil => rfl
  | cons p ps ih => simp only [addPairs, List.foldl_cons] at ih ⊢; rw [ih, Mat.set_nc]

/-- A pair is in the result iff it was there, or is a requested pair inside the dimensions. -/
theorem mem_addPairs (m : Mat) (ps : List (Nat × Nat)) (a b : Nat) :
    (a, b) ∈ (addPairs m ps).ents ↔ (a, b) ∈ m.ents ∨ ((a, b) ∈ ps ∧ a < m.nr ∧ b < m.nc) := by
  induction ps generalizing m with
  | nil => simp [addPairs]
  | cons p ps ih =>
    simp only [addPairs, List.foldl_cons] at ih ⊢
    rw [ih, Mat.mem_set, Mat.set_nr, Mat.set_nc, List.mem_cons]
    constructor
    · rintro ((h | ⟨h1, h2, h3, h4⟩) | ⟨h1, h2, h3⟩)
      · exact Or.inl h
      · exact Or.inr ⟨Or.inl (by simp [h1, h2]), h1 ▸ h3, h2 ▸ h4⟩
      · exact Or.inr ⟨Or.inr h1, h2, h3⟩
    · rintro (h | ⟨h1 | h1, h2, h3⟩)
      · exact Or.inl (Or.inl h)
      · obtain ⟨rfl, rfl⟩ : a = p.1 ∧ b = p.2 := by simpa [Prod.ext_iff] using h1
        exact Or.inl (Or.inr ⟨rfl, rfl, h2, h3⟩)
      · exact Or.inr ⟨h1, h2, h3⟩

theorem lm_mapIdx (g : G V) (F : Nat → Mat → Mat) (l : Nat) :
    ((g.labelMs.mapIdx F)[l]?).getD (Mat.empty 0 0) =
      match g.labelMs[l]? with | some m => F l m | none => Mat.empty 0 0 := by
  rw [List.getElem?_mapIdx]; cases g.labelMs[l]? <;> rfl

/-- The label matrices and the node × label matrix have the dimensions the schema gives them
(`resize`, `get_label_matrix_mut`): each label matrix is `node_cap × node_cap`, the same rows as
the node × label matrix, which has a column for every label. A write at a row outside them is
dropped by every one of these matrices alike. -/
def LabDim (g : G V) : Prop :=
  g.labelMs.length ≤ g.nodeLabels.nc ∧ ∀ m ∈ g.labelMs, m.nr = g.nodeLabels.nr ∧ m.nc = g.nodeLabels.nr

/-- `set_node_labels_product` (`all_new = false`, the per-entry path of `set_all`): every pair
`(id, label)` is set in the node × label matrix and the diagonal `(id, id)` in each label's
matrix; a pair outside the matrices' dimensions is dropped. -/
def setLabelsProduct (g : G V) (ids lids : List Nat) : G V :=
  { g with labelMs := g.labelMs.mapIdx (fun l m => if l ∈ lids then addDiag m ids else m)
           nodeLabels := addPairs g.nodeLabels (ids.flatMap (fun i => lids.map (i, ·))) }

theorem lm_none (g : G V) (hc : LabCons g) (n l : Nat) (hm : g.labelMs[l]? = none) :
    (n, l) ∉ g.nodeLabels.ents := by
  intro h; have := (hc n l).2 h; simp [lm, hm, Mat.empty] at this

theorem lt_of_some (g : G V) (l : Nat) (hl : l < g.labelMs.length) : g.labelMs[l]? ≠ none := by
  simp [List.getElem?_eq_getElem hl]

theorem labDim_of_get (g : G V) (hd : LabDim g) (l : Nat) (m : Mat) (hm : g.labelMs[l]? = some m) :
    m.nr = g.nodeLabels.nr ∧ m.nc = g.nodeLabels.nr ∧ l < g.nodeLabels.nc := by
  have hl : l < g.labelMs.length := by
    exact Classical.byContradiction fun h => by
      rw [List.getElem?_eq_none (Nat.le_of_not_lt h)] at hm; cases hm
  have hmem : m ∈ g.labelMs := List.mem_of_getElem? hm
  exact ⟨(hd.2 m hmem).1, (hd.2 m hmem).2, by have := hd.1; omega⟩

-- RUST graph/src/graph/graph.rs `Graph::set_node_labels_product` [PROVEN] Labels.setLabelsProduct_spec (premise LabDim: label matrices and the node×label matrix share the node_cap rows, one node×label column per label; a row beyond them is dropped, the `all_new = false` path) || the native index's staged `docs.native` (graph_writes, proofs/native_index) is staged beside the modelled effect and changes no graph structure modelled here || #4133 only narrows the RediSearch staging to Fulltext/Vector (has_redisearch_*): the abstract index predicate / unmodelled RediSearch docs
/-- **`set_node_labels_product` keeps the label matrices and the node × label matrix in
agreement**, and every `(id, label)` with `id` inside the matrices' rows is set. A row at or
beyond them (`g.nodeLabels.nr`, the node capacity) is dropped, in all the matrices together.
Premise `LabDim g`: the dimensions the schema gives these matrices (see `LabDim`). -/
theorem setLabelsProduct_spec (g : G V) (ids lids : List Nat) (hc : LabCons g) (hd : LabDim g)
    (hl : ∀ l ∈ lids, l < g.labelMs.length) :
    LabCons (setLabelsProduct g ids lids) ∧
    ∀ i ∈ ids, i < g.nodeLabels.nr → ∀ l ∈ lids, (i, l) ∈ (setLabelsProduct g ids lids).nodeLabels.ents := by
  refine ⟨fun n l => ?_, fun i hi hir l hl' => ?_⟩
  · simp only [lm, setLabelsProduct]
    rw [lm_mapIdx, mem_addPairs]
    cases hm : g.labelMs[l]? with
    | none =>
      have hnl := lm_none g hc n l hm
      have : l ∉ lids := fun h => lt_of_some g l (hl l h) hm
      simp [Mat.empty, hnl, this]
    | some m =>
      obtain ⟨h1, h2, h3⟩ := labDim_of_get g hd l m hm
      have h0 : (n, n) ∈ m.ents ↔ (n, l) ∈ g.nodeLabels.ents := by simpa [lm, hm] using hc n l
      simp only
      split
      · rename_i hli
        simp only [addDiag, mem_addPairs, List.mem_map, List.mem_flatMap, Prod.mk.injEq, h0, h1, h2]
        constructor
        · rintro (h | ⟨⟨i, hi, h5, -⟩, h4, -⟩)
          · exact Or.inl h
          · exact Or.inr ⟨⟨i, hi, l, hli, h5, rfl⟩, h4, h3⟩
        · rintro (h | ⟨⟨i, hi, l', hl'', h5, h6⟩, h4, -⟩)
          · exact Or.inl h
          · exact Or.inr ⟨⟨i, hi, h5, h5⟩, h4, h4⟩
      · rename_i hli
        simp only [h0, List.mem_flatMap, List.mem_map, Prod.mk.injEq]
        constructor
        · exact Or.inl
        · rintro (h | ⟨⟨i, hi, l', hl'', h5, rfl⟩, -⟩)
          · exact h
          · exact absurd hl'' hli
  · rw [setLabelsProduct]
    refine (mem_addPairs _ _ _ _).2 (Or.inr ⟨?_, hir, ?_⟩)
    · exact List.mem_flatMap.2 ⟨i, hi, List.mem_map.2 ⟨l, hl', rfl⟩⟩
    · have := hd.1; have := hl l hl'; omega

/-- `set_nodes_labels_bulk` (`all_new = false`, after `resize`): each `(id, label)` pair is set
in the node × label matrix and `(id, id)` in that label's matrix; a pair outside the matrices'
dimensions is dropped (`set_all`). -/
def setLabelsBulk (g : G V) (pairs : List (Nat × Nat)) : G V :=
  { g with labelMs := g.labelMs.mapIdx (fun l m => addDiag m ((pairs.filter (·.2 == l)).map (·.1)))
           nodeLabels := addPairs g.nodeLabels pairs }

theorem diag_mem (pairs : List (Nat × Nat)) (n l : Nat) :
    (n, n) ∈ ((pairs.filter (·.2 == l)).map (·.1)).map (fun i => (i, i)) ↔ (n, l) ∈ pairs := by
  simp only [List.map_map, List.mem_map, List.mem_filter, beq_iff_eq, Function.comp, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨a, b⟩, ⟨h, rfl⟩, rfl, -⟩; exact h
  · intro h; exact ⟨(n, l), ⟨h, rfl⟩, rfl, rfl⟩

-- RUST graph/src/graph/graph.rs `Graph::set_nodes_labels_bulk` [PROVEN] Labels.setLabelsBulk_spec, setLabelsBulk_drops_out_of_bounds, addDiag_drops_out_of_bounds, label_write_at_row_20_dropped (premise LabDim: label matrices and the node×label matrix share the node_cap rows, one node×label column per label; a row beyond them is dropped) || the native index's staged `docs.native` (graph_writes, proofs/native_index) is staged beside the modelled effect and changes no graph structure modelled here || #4133 only narrows the RediSearch staging to Fulltext/Vector (has_redisearch_*): the abstract index predicate / unmodelled RediSearch docs
/-- `set_nodes_labels_bulk` keeps the label matrices and the node × label matrix in agreement
(premise `LabDim g`, see `LabDim`). -/
theorem setLabelsBulk_spec (g : G V) (pairs : List (Nat × Nat)) (hc : LabCons g) (hd : LabDim g)
    (hl : ∀ p ∈ pairs, p.2 < g.labelMs.length) : LabCons (setLabelsBulk g pairs) := by
  intro n l
  simp only [lm, setLabelsBulk]
  rw [lm_mapIdx, mem_addPairs]
  cases hm : g.labelMs[l]? with
  | none =>
    have hnl := lm_none g hc n l hm
    have : (n, l) ∉ pairs := fun h => lt_of_some g l (hl _ h) hm
    simp [Mat.empty, hnl, this]
  | some m =>
    obtain ⟨h1, h2, h3⟩ := labDim_of_get g hd l m hm
    have h0 : (n, n) ∈ m.ents ↔ (n, l) ∈ g.nodeLabels.ents := by simpa [lm, hm] using hc n l
    simp only [addDiag, mem_addPairs, diag_mem, h0, h1, h2]
    constructor
    · rintro (h | ⟨h, h4, -⟩)
      · exact Or.inl h
      · exact Or.inr ⟨h, h4, h3⟩
    · rintro (h | ⟨h, h4, -⟩)
      · exact Or.inl h
      · exact Or.inr ⟨h, h4, h4⟩

/-- A label write at a node id at or beyond `node_cap` is dropped silently: nothing is stored in
the node × label matrix (Rust: cap 2, `set_nodes_labels_bulk([(20, A)])` leaves
`label_node_count` 0 and `get_nodes` empty). -/
theorem setLabelsBulk_drops_out_of_bounds (g : G V) (pairs : List (Nat × Nat)) (i l : Nat)
    (hi : g.nodeLabels.nr ≤ i) (hn : (i, l) ∉ g.nodeLabels.ents) :
    (i, l) ∉ (setLabelsBulk g pairs).nodeLabels.ents := by
  simp only [setLabelsBulk, mem_addPairs]
  rintro (h | ⟨-, h, -⟩)
  · exact hn h
  · omega

/-- The same row is dropped from the label's diagonal matrix. -/
theorem addDiag_drops_out_of_bounds (m : Mat) (ids : List Nat) (i : Nat) (hi : m.nr ≤ i)
    (hn : (i, i) ∉ m.ents) : (i, i) ∉ (addDiag m ids).ents := by
  simp only [addDiag, mem_addPairs]
  rintro (h | ⟨-, h, -⟩)
  · exact hn h
  · omega

/-- The counterexample as a fact about the matrices: a diagonal write at row 20 of a 2 × 2
label matrix stores nothing, and a pair at row 20 of a 2 × 1 node × label matrix stores nothing. -/
theorem label_write_at_row_20_dropped :
    (addDiag (Mat.empty 2 2) [20]).ents = [] ∧ (addPairs (Mat.empty 2 1) [(20, 0)]).ents = [] := by
  decide

def removeLabels (g : G V) (pairs : List (Nat × Nat)) : G V :=
  { g with labelMs := g.labelMs.mapIdx (fun l m => { m with ents := m.ents.filter (fun p => !(p.1 = p.2 ∧ (p.1, l) ∈ pairs)) })
           nodeLabels := { g.nodeLabels with ents := g.nodeLabels.ents.filter (· ∉ pairs) } }

-- RUST graph/src/graph/graph.rs `Graph::remove_nodes_labels` [PROVEN] Labels.removeLabels_spec || the native index's staged `docs.native` (graph_writes, proofs/native_index) is staged beside the modelled effect and changes no graph structure modelled here || #4133 only narrows the RediSearch staging to Fulltext/Vector (has_redisearch_*): the abstract index predicate / unmodelled RediSearch docs
theorem removeLabels_spec (g : G V) (pairs : List (Nat × Nat)) (hc : LabCons g) :
    LabCons (removeLabels g pairs) ∧ ∀ p ∈ pairs, p ∉ (removeLabels g pairs).nodeLabels.ents := by
  refine ⟨fun n l => ?_, fun p hp => by simp [removeLabels, hp]⟩
  have h0 := hc n l
  simp only [lm, removeLabels] at h0 ⊢
  rw [lm_mapIdx]
  cases hm : g.labelMs[l]? with
  | none =>
    simp only [hm, Option.getD_none, Mat.empty, List.not_mem_nil, false_iff] at h0 ⊢
    simp only [List.mem_filter, not_and]; intro h; exact absurd h h0
  | some m =>
    simp only [hm, Option.getD_some] at h0
    simp only [List.mem_filter, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq, h0]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨h1, fun h => h2 ⟨trivial, h⟩⟩
    · rintro ⟨h1, h2⟩; exact ⟨h1, fun h => h2 h.2⟩

/-- `delete_nodes` (:2300): `node_ids.release(dn, dn)` (:2309-2311) judges
and frees in one step, then the `(node, label)` pairs read per deleted row,
per-pair removal from both label structures, and the attribute rows
dropped. `.error "node"` = refused, nothing moved. -/
def deleteNodes (O : IdSpaceOps) (g : G V) (dn : List Nat) : Except String (G V × List (Nat × Nat)) :=
  match O.release (nodeIds g) dn dn with
  | none => .error "node"
  | some sp =>
  let pairs := dn.flatMap (fun n => g.nodeLabels.row n)
  let g1 := removeLabels (setNodeIds g sp) pairs
  .ok ({ g1 with nodeAttrs := fun n => if n ∈ dn then [] else g.nodeAttrs n }, pairs)

theorem deleteNodes_spec (O : IdSpaceOps) (g : G V) (dn : List Nat) (r : G V) (pairs : List (Nat × Nat))
    (h : deleteNodes O g dn = .ok (r, pairs)) (hc : LabCons g) :
    LabCons r ∧ (∀ n l, (n, l) ∈ pairs ↔ n ∈ dn ∧ (n, l) ∈ g.nodeLabels.ents) ∧
    (∀ n ∈ dn, ∀ l, (n, l) ∉ r.nodeLabels.ents ∧ (n, n) ∉ (lm r l).ents ∧ r.nodeAttrs n = []) ∧
    (∀ n ∉ dn, ∀ l, (n, l) ∈ r.nodeLabels.ents ↔ (n, l) ∈ g.nodeLabels.ents) := by
  unfold deleteNodes at h
  split at h
  · cases h
  · rename_i sp _
    have hc : LabCons (setNodeIds g sp) := hc
    cases h
    have hp : ∀ n l, (n, l) ∈ dn.flatMap (fun n => g.nodeLabels.row n) ↔ n ∈ dn ∧ (n, l) ∈ g.nodeLabels.ents := by
      intro n l
      simp only [List.mem_flatMap, Mat.row, List.mem_filter, beq_iff_eq]
      constructor
      · rintro ⟨n', hn', hm, rfl⟩; exact ⟨hn', hm⟩
      · rintro ⟨hn, hm⟩; exact ⟨n, hn, hm, rfl⟩
    obtain ⟨hc', hrm⟩ := removeLabels_spec g (dn.flatMap (fun n => g.nodeLabels.row n)) hc
    refine ⟨fun n l => hc' n l, hp, fun n hn l => ⟨?_, ?_, by simp [hn]⟩, fun n hn l => ?_⟩
    · intro hm
      have h2 := (List.mem_filter.1 hm).1
      exact hrm _ ((hp n l).2 ⟨hn, h2⟩) hm
    · intro hm
      have := (hc' n l).1 hm
      exact hrm _ ((hp n l).2 ⟨hn, (List.mem_filter.1 this).1⟩) this
    · simp only [removeLabels, List.mem_filter, decide_eq_true_eq, hp, not_and]
      constructor
      · exact fun h => h.1
      · exact fun h => ⟨h, fun h' => absurd h' hn⟩

theorem deleteNodes_refused (O : IdSpaceOps) (hC : IdSpaceContract O) (g : G V) (dn : List Nat)
    (n : Nat) (hn : n ∈ dn) (hd : n ∈ g.delNodes) :
    deleteNodes O g dn = .error "node" := by
  simp [deleteNodes, hC.release_refuses_recycled (nodeIds g) dn dn n hn hd]

/-- The id half: the deleted ids are free afterwards and the live count
drops by exactly the batch (no double count — `dn` is a set). -/
theorem deleteNodes_ids (O : IdSpaceOps) (hC : IdSpaceContract O) (g : G V) (dn : List Nat) (r : G V)
    (pairs : List (Nat × Nat)) (h : deleteNodes O g dn = .ok (r, pairs)) :
    r.nodeCount = g.nodeCount - dn.length ∧ ∀ n ∈ dn, n ∈ r.delNodes := by
  unfold deleteNodes at h
  split at h
  · cases h
  · rename_i sp hsp
    cases h
    obtain ⟨h1, h2⟩ := hC.release_ok _ _ _ _ hsp
    simp only [nodeIds] at h1 h2
    refine ⟨by simp [removeLabels, setNodeIds, h2], fun n hn => ?_⟩
    simp only [removeLabels, setNodeIds, h1, union, List.mem_append, List.mem_filter]
    by_cases hh : n ∈ g.delNodes
    · exact Or.inl hh
    · exact Or.inr ⟨hn, decide_eq_true hh⟩

/-! ## `Graph::label_node_ids` (#4401) -/

-- RUST graph/src/graph/graph.rs `Graph::label_node_ids` [PROVEN] Labels.labelNodeIds: labelNodeIds_none_iff (`labels_matices[label]` panics iff out of range), labelNodeIds_lm, mem_labelNodeIds_iff (premises LabCons + LabDiag: exactly the nodes carrying the label); the iteration order of `iter(0, u64::MAX)` is not modelled
/-- `label_node_ids`: the row of every stored entry of the label's matrix (`None` = the index
`labels_matices[label.0]` panics). -/
def labelNodeIds (g : G V) (l : Nat) : Option (List Nat) := g.labelMs[l]?.map (fun m => m.ents.map Prod.fst)

/-- A label matrix stores only diagonal entries `(n, n)` (what `addDiag` writes). -/
def LabDiag (g : G V) : Prop := ∀ l p, p ∈ (lm g l).ents → p.1 = p.2

theorem labelNodeIds_none_iff (g : G V) (l : Nat) :
    labelNodeIds g l = none ↔ g.labelMs.length ≤ l := by
  simp [labelNodeIds]

theorem labelNodeIds_lm (g : G V) (l : Nat) (hl : l < g.labelMs.length) :
    labelNodeIds g l = some ((lm g l).ents.map Prod.fst) := by
  simp [labelNodeIds, lm, List.getElem?_eq_getElem hl]

/-- **PROVEN**: on a consistent graph, `label_node_ids(l)` yields exactly the nodes whose
node×label row holds `l` (what `node_has_label_id` tests). -/
theorem mem_labelNodeIds_iff (g : G V) (hc : LabCons g) (hd : LabDiag g) (l : Nat)
    (hl : l < g.labelMs.length) (n : Nat) :
    n ∈ (lm g l).ents.map Prod.fst ↔ (n, l) ∈ g.nodeLabels.ents := by
  rw [← hc n l, List.mem_map]
  constructor
  · rintro ⟨p, hp, rfl⟩
    have := hd l p hp
    have e : p = (p.1, p.1) := by ext <;> simp [this]
    rw [e] at hp; exact hp
  · intro h; exact ⟨(n, n), h, rfl⟩

end GQ
