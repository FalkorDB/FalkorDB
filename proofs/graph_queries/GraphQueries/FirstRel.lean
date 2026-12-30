import GraphQueries.Accessors
/-
# `Graph::first_node_with_relationships` (graph.rs, #3022)

The `DELETE_NODE` arm of `apply_record` refuses a node that still has a
relationship. The Rust answers it in bulk: one `Aᵀ·x` over the adjacency matrix
(outgoing) and one over its maintained transpose `adjacency_matrix_t`
(incoming, #3591), and only when one of them is non-zero re-seeks an iterator per
matrix to find the lowest such node.

The GraphBLAS side is a hypothesis (`BulkOps`): what `count_in_rows` and a
seek-then-`next` return, stated as the GraphBLAS `mxv` / iterator spec.
`proofs/versioned_matrix` proves `VersionedMatrix::count_in_rows` reduces to the
per-layer `Matrix::count_in_rows`, and `proofs/graphblas_wrappers` reduces that to
`GrB_mxv` + `GrB_Vector_reduce`. The graph-level facts it relies on are `AdjExact`:
the adjacency matrix holds exactly the `(src, dst)` pairs some tensor holds (it loses
a pair with its last edge of any type), and every edge's endpoints are rows of it; and
`AdjT`: `adjacency_matrix_t` is its transpose (AdjInv.lean proves it for every built
graph, `Built_adjT`, and after any load, `AdjT_rebuildNodeMs`).

| here | there (graph.rs) |
| --- | --- |
| `firstNodeWithRels` | `first_node_with_relationships`  |
| `BulkOps.countInRows` / `countInRowsT` | `adj.count_in_rows(&x)` / `adj_t.count_in_rows(&x)` (`VersionedMatrix::count_in_rows`) over `x = Vector::from_sorted_indices(n, &ids)` |
| `BulkOps.outNext` / `incNext` | `out.seek(id, id); out.next().is_some()` / `inc.seek(id, id); inc.next().is_some()` over `adj.iter(0, 0)` / `adj_t.iter(0, 0)` |

Headlines. `firstNodeWithRels_reads`: for any graph and any `nodes` the result is `None` for an
empty adjacency matrix, else the first id of the `take_while(id < nrows)` prefix that the
matrices read as having a relationship (`hasRead`: adjacency row or adjacency-transpose
row non-empty); no hypothesis on the graph.
`firstNodeWithRels_spec`: under `AdjExact` and `AdjT`, exactly the lowest node of `nodes` with a
relationship in either direction (`List.find? hasRel nodes`). `AdjInv.lean` proves every graph
the mutators build has `AdjExact` (a graph decoded from an RDB is trusted).
-/
namespace GQ
variable {V : Type}

/-- A node has a relationship: some tensor holds an edge out of it or into it. -/
def hasRel (g : G V) (n : Nat) : Bool := g.relMs.any (fun t => t.any (fun e => e.1 == n || e.2.1 == n))

/-- The adjacency matrix is exact and sized: what `first_node_with_relationships`'
doc relies on ("a pair leaves it when its last edge of any type goes"). -/
structure AdjExact (g : G V) : Prop where
  exact : ∀ s d, (s, d) ∈ g.adj.ents ↔ ∃ t ∈ g.relMs, ∃ e ∈ t, e.1 = s ∧ e.2.1 = d
  rows  : ∀ t ∈ g.relMs, ∀ e ∈ t, e.1 < g.adj.nr ∧ e.2.1 < g.adj.nr

/-- `adjacency_matrix_t` is the transpose of `adjacancy_matrix` (#3591). -/
def AdjT (g : G V) : Prop := Mat.IsT g.adjT g.adj

/-- Row `d` of the transpose holds exactly the sources of the relationships into `d`. -/
theorem adjT_mem (g : G V) (h : AdjT g) (s d : Nat) : (d, s) ∈ g.adjT.ents ↔ (s, d) ∈ g.adj.ents :=
  h.2.2 d s

/-- **Hypothesis** (GraphBLAS `GrB_mxv` over `PLUS_PAIR`, `GrB_Vector_reduce`, the
row iterator's seek): the four bulk queries over the indicator of `S`. -/
structure BulkOps (g : G V) where
  countInRows : List Nat → Nat
  countInRows_spec : ∀ S, countInRows S = (g.adj.ents.filter (fun p => decide (p.1 ∈ S))).length
  countInRowsT : List Nat → Nat
  countInRowsT_spec : ∀ S, countInRowsT S = (g.adjT.ents.filter (fun p => decide (p.1 ∈ S))).length
  outNext : Nat → Bool
  outNext_spec : ∀ id, outNext id = true ↔ g.adj.row id ≠ []
  incNext : Nat → Bool
  incNext_spec : ∀ id, incNext id = true ↔ g.adjT.row id ≠ []

/-- `first_node_with_relationships` (graph.rs). -/
def firstNodeWithRels (g : G V) (B : BulkOps g) (nodes : List Nat) : Option Nat :=
  if nodes.isEmpty || g.adj.nvals == 0 then none else
  let n := g.adj.nr
  let ids := nodes.takeWhile (· < n)
  if ids.isEmpty then none else
  if B.countInRows ids == 0 && B.countInRowsT ids == 0 then none else
  ids.find? (fun id => B.outNext id || B.incNext id)

theorem out_iff (g : G V) (hx : AdjExact g) (id : Nat) :
    g.adj.row id ≠ [] ↔ ∃ t ∈ g.relMs, ∃ e ∈ t, e.1 = id := by
  unfold Mat.row
  constructor
  · intro h
    obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ h
    rw [List.mem_filter] at hp
    obtain ⟨t, ht, e, he, h1, _⟩ := (hx.exact p.1 p.2).mp hp.1
    exact ⟨t, ht, e, he, by rw [h1]; simpa using hp.2⟩
  · rintro ⟨t, ht, e, he, rfl⟩ hnil
    have := (hx.exact e.1 e.2.1).mpr ⟨t, ht, e, he, rfl, rfl⟩
    have : (e.1, e.2.1) ∈ g.adj.ents.filter (·.1 == e.1) := List.mem_filter.mpr ⟨this, by simp⟩
    rw [hnil] at this; cases this

theorem hasRel_iff (g : G V) (n : Nat) :
    hasRel g n = true ↔ (∃ t ∈ g.relMs, ∃ e ∈ t, e.1 = n) ∨ ∃ t ∈ g.relMs, ∃ e ∈ t, e.2.1 = n := by
  unfold hasRel
  simp only [List.any_eq_true, Bool.or_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨t, ht, e, he, h | h⟩
    · exact .inl ⟨t, ht, e, he, h⟩
    · exact .inr ⟨t, ht, e, he, h⟩
  · rintro (⟨t, ht, e, he, h⟩ | ⟨t, ht, e, he, h⟩)
    · exact ⟨t, ht, e, he, .inl h⟩
    · exact ⟨t, ht, e, he, .inr h⟩

theorem row_ne_nil_iff (m : Mat) (id : Nat) : m.row id ≠ [] ↔ ∃ s, (id, s) ∈ m.ents := by
  unfold Mat.row
  constructor
  · intro h
    obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ h
    rw [List.mem_filter] at hp
    have : p.1 = id := by simpa using hp.2
    exact ⟨p.2, by rw [← this]; exact hp.1⟩
  · rintro ⟨s, hs⟩ hnil
    have : (id, s) ∈ m.ents.filter (·.1 == id) := List.mem_filter.mpr ⟨hs, by simp⟩
    rw [hnil] at this; cases this

/-- Under `AdjExact` and `AdjT`, row `id` of the transpose is non-empty iff some edge ends at `id`. -/
theorem incT_iff (g : G V) (hx : AdjExact g) (hT : AdjT g) (id : Nat) :
    g.adjT.row id ≠ [] ↔ ∃ t ∈ g.relMs, ∃ e ∈ t, e.2.1 = id := by
  rw [row_ne_nil_iff]
  constructor
  · rintro ⟨s, hs⟩
    obtain ⟨t, ht, e, he, _, h2⟩ := (hx.exact s id).mp ((adjT_mem g hT s id).mp hs)
    exact ⟨t, ht, e, he, h2⟩
  · rintro ⟨t, ht, e, he, rfl⟩
    exact ⟨e.1, (adjT_mem g hT e.1 e.2.1).mpr ((hx.exact e.1 e.2.1).mpr ⟨t, ht, e, he, rfl, rfl⟩)⟩

/-! ## What the function returns, with no hypothesis on the graph -/

/-- What the function *reads* about a node: its adjacency row is non-empty, or its row of the
adjacency transpose is. -/
def hasRead (g : G V) (n : Nat) : Bool :=
  !(g.adj.row n).isEmpty || !(g.adjT.row n).isEmpty

/-- The per-id probe is `hasRead`, with no hypothesis on the graph. -/
theorem probe_eq_hasRead (g : G V) (B : BulkOps g) (id : Nat) :
    (B.outNext id || B.incNext id) = hasRead g id := by
  unfold hasRead
  congr 1
  · apply Bool.eq_iff_iff.mpr
    have := B.outNext_spec id
    simp only [ne_eq] at this ⊢
    simp [this]
  · apply Bool.eq_iff_iff.mpr
    have := B.incNext_spec id
    simp only [ne_eq] at this ⊢
    simp [this]

/-- Under `AdjExact` and `AdjT`, what is read is `hasRel`. -/
theorem hasRead_eq_hasRel (g : G V) (hx : AdjExact g) (hT : AdjT g) (n : Nat) :
    hasRead g n = hasRel g n := by
  apply Bool.eq_iff_iff.mpr
  rw [hasRel_iff, ← out_iff g hx, ← incT_iff g hx hT]
  simp [hasRead]

/-- The per-id predicate the `find` uses is `hasRel`. -/
theorem probe_iff (g : G V) (hx : AdjExact g) (hT : AdjT g) (B : BulkOps g) (id : Nat) :
    (B.outNext id || B.incNext id) = hasRel g id := by
  rw [probe_eq_hasRead, hasRead_eq_hasRel g hx hT]

theorem count_ne_zero_iff (m : Mat) (S : List Nat) :
    (m.ents.filter (fun p => decide (p.1 ∈ S))).length ≠ 0 ↔ ∃ i ∈ S, m.row i ≠ [] := by
  constructor
  · intro h
    obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil (m.ents.filter (fun p => decide (p.1 ∈ S)))
      (fun e => h (by simp [e]))
    rw [List.mem_filter] at hp
    exact ⟨p.1, by simpa using hp.2, (row_ne_nil_iff m p.1).mpr ⟨p.2, hp.1⟩⟩
  · rintro ⟨i, hi, hr⟩ h0
    obtain ⟨s, hs⟩ := (row_ne_nil_iff m i).mp hr
    have : (i, s) ∈ m.ents.filter (fun p => decide (p.1 ∈ S)) :=
      List.mem_filter.mpr ⟨hs, by simpa using hi⟩
    rw [List.length_eq_zero_iff.mp h0] at this; cases this

/-- The early exit is taken iff no id of the set is read. -/
theorem untouched_iff (g : G V) (B : BulkOps g) (ids : List Nat) :
    (B.countInRows ids == 0 && B.countInRowsT ids == 0) = true ↔ ∀ i ∈ ids, hasRead g i = false := by
  rw [Bool.and_eq_true, beq_iff_eq, beq_iff_eq, B.countInRows_spec, B.countInRowsT_spec]
  constructor
  · rintro ⟨h1, h2⟩ i hi
    have a1 : g.adj.row i = [] :=
      Classical.byContradiction fun h => (count_ne_zero_iff g.adj ids).mpr ⟨i, hi, h⟩ h1
    have a2 : g.adjT.row i = [] :=
      Classical.byContradiction fun h => (count_ne_zero_iff g.adjT ids).mpr ⟨i, hi, h⟩ h2
    simp [hasRead, a1, a2]
  · intro h
    refine ⟨Classical.byContradiction fun hc => ?_, Classical.byContradiction fun hc => ?_⟩
    · obtain ⟨i, hi, hr⟩ := (count_ne_zero_iff g.adj ids).mp hc
      have := h i hi
      simp [hasRead, List.isEmpty_iff, hr] at this
    · obtain ⟨i, hi, hr⟩ := (count_ne_zero_iff g.adjT ids).mp hc
      have := h i hi
      simp [hasRead, List.isEmpty_iff, hr] at this

/-- An id past the matrices has no relationship. -/
theorem hasRel_lt (g : G V) (hx : AdjExact g) (n : Nat) (h : hasRel g n = true) : n < g.adj.nr := by
  rcases (hasRel_iff g n).mp h with ⟨t, ht, e, he, rfl⟩ | ⟨t, ht, e, he, rfl⟩
  · exact (hx.rows t ht e he).1
  · exact (hx.rows t ht e he).2

/-- On an ascending list, the `take_while(id < n)` prefix loses no `hasRel` id. -/
theorem find_takeWhile (g : G V) (hx : AdjExact g) :
    ∀ (nodes : List Nat), nodes.Pairwise (· < ·) →
      (nodes.takeWhile (· < g.adj.nr)).find? (hasRel g) = nodes.find? (hasRel g)
  | [], _ => rfl
  | x :: xs, hs => by
    rw [List.pairwise_cons] at hs
    by_cases hx' : x < g.adj.nr
    · rw [List.takeWhile_cons_of_pos (by simpa using hx'), List.find?_cons, List.find?_cons,
        find_takeWhile g hx xs hs.2]
    · rw [List.takeWhile_cons_of_neg (by simpa using hx'), List.find?_nil]
      symm; apply List.find?_eq_none.mpr
      intro y hy
      have hy' : ¬ y < g.adj.nr := by
        rcases List.mem_cons.mp hy with rfl | hy
        · exact hx'
        · have := hs.1 y hy; omega
      intro hr; exact hy' (hasRel_lt g hx y (by simpa using hr))

/-- If nothing among `ids` has a relationship, `find?` says so. -/
theorem find_none_of (g : G V) (ids : List Nat) (h : ∀ i ∈ ids, hasRel g i = false) :
    ids.find? (hasRel g) = none :=
  List.find?_eq_none.mpr (fun i hi => by simp [h i hi])

-- RUST graph/src/graph/graph.rs `Graph::first_node_with_relationships` [PROVEN] FirstRel.firstNodeWithRels_reads: for ANY graph and any nodes (no hypothesis), the result is none when the adjacency matrix is empty, else the first id of the take_while(id < nrows) prefix of nodes that the matrices it reads mark (adjacency row non-empty, or adjacency_matrix_t row non-empty, #3591); GraphBLAS count_in_rows / seek+next as the hypothesis structure BulkOps (proofs/graphblas_wrappers, versioned_matrix) || Meaning: firstNodeWithRels_spec (= lowest node of the set with a relationship either way) and firstNodeWithRels_spec_inv hold under AdjExact (adjacency = union of the relation tensors, endpoints in range) and AdjT (adjacency_matrix_t = its transpose: AdjInv.Built_adjT for every built graph, AdjT_rebuildNodeMs after any load). AdjInv.lean proves every graph.rs mutator that touches the adjacency matrix or a tensor keeps it (GInv_createRelsBulk, GInv_deleteRels via GInvX_deleteRels, GInv_commitDeletes for delete_implicit_edges then delete_relationships, GInv_resize / GInv_createNodes, GInv_getRelMatMut, GInv_deleteNodes) and the empty graph has it (GInv_newG), so Built_inv + Built_adjT / firstNodeWithRels_built: every query-built graph has both || Trusted: a graph decoded from an RDB (decoder/mod.rs decodes the adjacency matrix and Graph::restore takes it as is; nothing compares it with the tensors); GInv_rebuildNodeMs proves rebuild_derived_matrices keeps GInv if the decoded graph is AdjExact. Premises of the create step, discharged by its callers: endpoints are node rows (require_live in effects apply, validate at commit) and created ids are not in a tensor (IdSpace::create refuses a live id) (#3022)
/-- **What `first_node_with_relationships` returns, for any graph and ascending `nodes`**
(given only the GraphBLAS bulk-query spec): `None` if the adjacency matrix is empty, else the
first id of the `take_while(id < nrows)` prefix that is read as having a relationship. -/
theorem firstNodeWithRels_reads (g : G V) (B : BulkOps g) (nodes : List Nat) :
    firstNodeWithRels g B nodes =
      if g.adj.nvals == 0 then none
      else (nodes.takeWhile (· < g.adj.nr)).find? (hasRead g) := by
  generalize hid : nodes.takeWhile (· < g.adj.nr) = ids
  unfold firstNodeWithRels
  simp only [hid]
  by_cases h0 : (g.adj.nvals == 0) = true
  · simp [h0]
  · simp only [h0, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
    by_cases hn : nodes.isEmpty = true
    · have : nodes = [] := List.isEmpty_iff.mp hn
      subst this; simp at hid; subst hid; simp
    · simp only [hn, Bool.false_eq_true, ↓reduceIte]
      by_cases h1 : ids.isEmpty = true
      · simp only [h1, ↓reduceIte]; rw [List.isEmpty_iff.mp h1]; rfl
      · simp only [h1, Bool.false_eq_true, ↓reduceIte]
        by_cases h2 : (B.countInRows ids == 0 && B.countInRowsT ids == 0) = true
        · simp only [h2, ↓reduceIte]
          symm; apply List.find?_eq_none.mpr
          intro i hi hr
          rw [(untouched_iff g B ids).mp h2 i hi] at hr; cases hr
        · simp only [Bool.not_eq_true] at h2
          simp only [h2, Bool.false_eq_true, ↓reduceIte]
          congr 1; funext id; exact probe_eq_hasRead g B id

/-- **`first_node_with_relationships` returns exactly the lowest node of `nodes`
with a relationship in either direction** (given the GraphBLAS bulk-query spec,
an exact adjacency matrix, its exact transpose and ascending `nodes`). Each early
`None` is sound: an empty set, an empty adjacency matrix (hence no edge at all),
ids all past the matrices, or both bulk counts zero. -/
theorem firstNodeWithRels_spec (g : G V) (hx : AdjExact g) (hT : AdjT g) (B : BulkOps g)
    (nodes : List Nat) (hs : nodes.Pairwise (· < ·)) :
    firstNodeWithRels g B nodes = nodes.find? (hasRel g) := by
  rw [firstNodeWithRels_reads, ← find_takeWhile g hx nodes hs]
  by_cases h0 : (g.adj.nvals == 0) = true
  · simp only [h0, ↓reduceIte]; symm; apply find_none_of; intro i _
    cases hr : hasRel g i
    · rfl
    · exfalso
      rcases (hasRel_iff g i).mp hr with ⟨t, ht, e, he, _⟩ | ⟨t, ht, e, he, _⟩ <;>
      · have := (hx.exact e.1 e.2.1).mpr ⟨t, ht, e, he, rfl, rfl⟩
        have h' := (Mat.nvals_eq_zero _).mp (by simpa using h0)
        rw [h'] at this; cases this
  · simp only [Bool.not_eq_true] at h0
    simp only [h0, Bool.false_eq_true, ↓reduceIte]
    congr 1; funext id; exact hasRead_eq_hasRel g hx hT id

end GQ
