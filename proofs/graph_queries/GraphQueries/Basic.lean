/-
# Abstract property-graph state for `graph/src/graph/graph.rs`

GraphBLAS objects are represented by their mathematical content, the
abstraction `proofs/versioned_matrix` justifies (`VM.run_repr`: a
`VersionedMatrix<bool>`'s logical contents behave as a plain set of
coordinates; `VMTensor.edges`: a `Tensor` pair holds a set of edge ids):

| here | there |
| --- | --- |
| `Mat` (+ `nr`,`nc` dims) | `VersionedMatrix<bool>` — `(m ∖ dm) ∪ dp` as a coordinate list |
| `Ten` | `Tensor` — `(src, dst, edge_id)` triples |
| `Mat.get` | `VersionedMatrix::get` (versioned_matrix.rs); `None` out of bounds = GrB_INVALID_INDEX (matrix.rs) |
| `Mat.row`, `Ten.out`, `Ten.inc` | `iter(i, i)`, `Tensor::iter(i, i, false/true)` (original orientation) |
| `G` | `struct Graph` (graph.rs) |
| `G.adjT`, `Mat.transpose`, `Mat.IsT` | `adjacency_matrix_t`, the adjacency transpose (#3591) |
| `Mat.removePairs` | one matrix of `disconnect_pairs`: `remove` per pair up to `MAX_PAIRS_DISCONNECTED_ONE_BY_ONE`, else `remove_mask` |

Machine integers: ids are `Nat`; every u64 count in `G` stays far below 2^64
(ids are dense, see `Ids.lean`), so wrap never happens; the one narrowing cast
(`usize as u16` on attribute ids) is modelled explicitly in `Attrs.lean`.
-/
namespace GQ

/-- A boolean sparse matrix: dimensions plus its stored coordinates. -/
structure Mat where
  nr : Nat
  nc : Nat
  ents : List (Nat × Nat)
deriving Repr, DecidableEq, Inhabited

/-- Number of distinct elements (each value counted at its last occurrence). -/
def distinctCount : List (Nat × Nat) → Nat
  | [] => 0
  | x :: xs => (if x ∈ xs then 0 else 1) + distinctCount xs

theorem distinctCount_eq_zero : ∀ l : List (Nat × Nat), distinctCount l = 0 → l = []
  | [], _ => rfl
  | x :: xs, h => by
    simp only [distinctCount] at h
    have h2 := distinctCount_eq_zero xs (by omega)
    subst h2
    simp at h

theorem distinctCount_eq_length : ∀ l : List (Nat × Nat), l.Nodup → distinctCount l = l.length
  | [], _ => rfl
  | x :: xs, h => by
    have hx := (List.nodup_cons.mp h)
    simp [distinctCount, hx.1, distinctCount_eq_length xs hx.2]; omega

namespace Mat
def empty (r c : Nat) : Mat := ⟨r, c, []⟩
/-- `get` (versioned_matrix.rs): `GrB_Matrix_extractElement` fails
(→ `None`) outside the dimensions. -/
def get (m : Mat) (i j : Nat) : Bool :=
  decide (i < m.nr) && decide (j < m.nc) && decide ((i, j) ∈ m.ents)
/-- `GrB_Matrix_nvals` counts distinct coordinates, so duplicates in the list form are
collapsed (`Mat.set` never adds one, but the field is a plain list). -/
def nvals (m : Mat) : Nat := distinctCount m.ents
theorem nvals_eq_zero (m : Mat) : m.nvals = 0 ↔ m.ents = [] :=
  ⟨distinctCount_eq_zero _, fun h => by simp [nvals, h, distinctCount]⟩
theorem nvals_of_nodup (m : Mat) (h : m.ents.Nodup) : m.nvals = m.ents.length :=
  distinctCount_eq_length _ h
def row (m : Mat) (i : Nat) : List (Nat × Nat) := m.ents.filter (·.1 == i)
def rowsFrom (m : Mat) (lo : Nat) : List (Nat × Nat) := m.ents.filter (lo ≤ ·.1)
/-- `set` when in bounds (GraphBLAS rejects out-of-range indices). -/
def set (m : Mat) (i j : Nat) : Mat :=
  if i < m.nr ∧ j < m.nc ∧ (i, j) ∉ m.ents then { m with ents := m.ents ++ [(i, j)] } else m
def remove (m : Mat) (i j : Nat) : Mat := { m with ents := m.ents.filter (· != (i, j)) }
/-- `remove_mask` (versioned_matrix.rs): `eWiseMult` / masked transpose
require equal dimensions; on `GrB_DIMENSION_MISMATCH` the release build
(`debug_assert_eq!` only, matrix.rs) leaves the matrix unchanged. -/
def removeMask (m : Mat) (mr mc : Nat) (mask : List (Nat × Nat)) : Mat :=
  if mr = m.nr ∧ mc = m.nc then { m with ents := m.ents.filter (fun p => p ∉ mask) } else m
def resize (m : Mat) (r c : Nat) : Mat :=
  ⟨r, c, m.ents.filter (fun p => p.1 < r ∧ p.2 < c)⟩
/-- `Matrix::transpose` (`extract().transpose()` in `rebuild_derived_matrices`). -/
def transpose (m : Mat) : Mat := ⟨m.nc, m.nr, m.ents.map Prod.swap⟩

-- RUST graph/src/graph/graph.rs `Graph::disconnect_pairs` [PROVEN] Mat.removePairs (both paths, adjacency and its transpose): removePairs_eq (on a cap × cap matrix, one-by-one = mask = the pairs removed), IsT_removePairs (the transpose stays the transpose); used by Delete.deleteRels / deleteImplicit, AdjInv.AdjT_deleteRels, AdjT_deleteImplicit
/-- `MAX_PAIRS_DISCONNECTED_ONE_BY_ONE` (graph.rs). -/
def maxPairsOneByOne : Nat := 10000

/-- One matrix of `Graph::disconnect_pairs` (graph.rs): up to `maxPairsOneByOne` pairs are
removed one `remove` at a time, a larger batch through a `cap × cap` mask (`remove_mask`). -/
def removePairs (m : Mat) (cap : Nat) (ps : List (Nat × Nat)) : Mat :=
  if ps.length ≤ maxPairsOneByOne then ps.foldl (fun m p => m.remove p.1 p.2) m
  else m.removeMask cap cap ps

theorem foldl_remove (ps : List (Nat × Nat)) (m : Mat) :
    ps.foldl (fun m p => m.remove p.1 p.2) m = { m with ents := m.ents.filter (fun p => p ∉ ps) } := by
  induction ps generalizing m with
  | nil =>
    obtain ⟨r, c, es⟩ := m
    simp only [List.not_mem_nil, not_false_eq_true, decide_true, List.foldl_nil, mk.injEq, true_and]
    exact (List.filter_eq_self.2 (fun _ _ => rfl)).symm
  | cons a ps ih =>
    rw [List.foldl_cons, ih]
    simp only [remove, List.filter_filter, mk.injEq, true_and]
    apply List.filter_congr
    intro p _
    by_cases h : p = a <;> simp [h]

/-- On a `cap × cap` matrix both paths of `disconnect_pairs` remove exactly the pairs given. -/
theorem removePairs_eq (m : Mat) (cap : Nat) (ps : List (Nat × Nat)) (h1 : m.nr = cap)
    (h2 : m.nc = cap) : m.removePairs cap ps = m.removeMask cap cap ps := by
  unfold removePairs
  split
  · rw [foldl_remove]; simp [removeMask, h1, h2]
  · rfl

/-- `t` is the transpose of `m`: swapped dimensions, and `(i, j)` stored in `t` iff `(j, i)` in `m`. -/
def IsT (t m : Mat) : Prop := t.nr = m.nc ∧ t.nc = m.nr ∧ ∀ i j, (i, j) ∈ t.ents ↔ (j, i) ∈ m.ents

theorem IsT_empty (r c : Nat) : IsT (empty c r) (empty r c) := by simp [IsT, empty]

theorem IsT_transpose (m : Mat) : IsT m.transpose m := by
  refine ⟨rfl, rfl, fun i j => ?_⟩
  simp only [transpose, List.mem_map, Prod.exists, Prod.swap_prod_mk, Prod.mk.injEq]
  constructor
  · rintro ⟨a, b, h, rfl, rfl⟩; exact h
  · intro h; exact ⟨j, i, h, rfl, rfl⟩

theorem IsT_set (t m : Mat) (i j : Nat) (h : IsT t m) : IsT (t.set j i) (m.set i j) := by
  obtain ⟨h1, h2, h3⟩ := h
  have hc : (j < t.nr ∧ i < t.nc ∧ (j, i) ∉ t.ents) ↔ (i < m.nr ∧ j < m.nc ∧ (i, j) ∉ m.ents) := by
    rw [h1, h2, h3]; constructor <;> (rintro ⟨a, b, c⟩; exact ⟨b, a, c⟩)
  unfold set
  split <;> split
  · refine ⟨h1, h2, fun a b => ?_⟩
    simp only [List.mem_append, List.mem_singleton, Prod.mk.injEq, h3]
    constructor
    · rintro (h | ⟨rfl, rfl⟩)
      · exact Or.inl h
      · exact Or.inr ⟨rfl, rfl⟩
    · rintro (h | ⟨rfl, rfl⟩)
      · exact Or.inl h
      · exact Or.inr ⟨rfl, rfl⟩
  · rename_i a b; exact absurd (hc.1 a) b
  · rename_i a b; exact absurd (hc.2 b) a
  · exact ⟨h1, h2, h3⟩

-- RUST graph/src/graph/graph.rs `Graph::connect_pairs` [PROVEN] Mat.IsT_foldl_set (`set_all` of the pairs and of the swapped pairs keeps the transpose); the adjacency half is Delete.createRelsBulk's `adj` fold (foldl_set_get), AdjInv.AdjT_createRelsBulk
theorem IsT_foldl_set {α : Type} (t m : Mat) (es : List α) (f : α → Nat × Nat) (h : IsT t m) :
    IsT (es.foldl (fun t y => t.set (f y).2 (f y).1) t) (es.foldl (fun m y => m.set (f y).1 (f y).2) m) := by
  induction es generalizing t m with
  | nil => exact h
  | cons y es ih => exact ih _ _ (IsT_set t m _ _ h)

theorem IsT_resize (t m : Mat) (r c : Nat) (h : IsT t m) : IsT (t.resize c r) (m.resize r c) := by
  obtain ⟨-, -, h3⟩ := h
  refine ⟨rfl, rfl, fun i j => ?_⟩
  simp only [resize, List.mem_filter, decide_eq_true_eq, h3]
  constructor <;> (rintro ⟨a, b, c⟩; exact ⟨a, c, b⟩)

theorem IsT_removePairs (t m : Mat) (cap : Nat) (ps : List (Nat × Nat)) (h : IsT t m) :
    IsT (t.removePairs cap (ps.map Prod.swap)) (m.removePairs cap ps) := by
  have hmem : ∀ i j, ((i, j) ∉ ps.map Prod.swap) ↔ ((j, i) ∉ ps) := by
    intro i j
    simp only [List.mem_map, Prod.exists, Prod.swap_prod_mk, Prod.mk.injEq, not_exists, not_and]
    constructor
    · intro hn hp; exact hn j i hp rfl rfl
    · rintro hn a b hp rfl rfl; exact hn hp
  have hfilt : IsT { t with ents := t.ents.filter (fun p => p ∉ ps.map Prod.swap) }
      { m with ents := m.ents.filter (fun p => p ∉ ps) } := by
    obtain ⟨h1, h2, h3⟩ := h
    refine ⟨h1, h2, fun i j => ?_⟩
    simp only [List.mem_filter, decide_eq_true_eq, h3, hmem]
  unfold removePairs
  simp only [List.length_map]
  split
  · rw [foldl_remove, foldl_remove]; exact hfilt
  · have h1 := h.1
    have h2 := h.2.1
    unfold removeMask
    split <;> split
    · exact hfilt
    · rename_i a b; exact absurd ⟨a.2.trans h2, a.1.trans h1⟩ b
    · rename_i a b; exact absurd ⟨b.2.trans h1.symm, b.1.trans h2.symm⟩ a
    · exact h
end Mat

/-- A relationship tensor's logical content. -/
abbrev Ten := List (Nat × Nat × Nat)

namespace Ten
def out (t : Ten) (n : Nat) : Ten := t.filter (·.1 == n)
def inc (t : Ten) (n : Nat) : Ten := t.filter (·.2.1 == n)
def pair (t : Ten) (s d : Nat) : List Nat := (t.filter (fun e => e.1 == s && e.2.1 == d)).map (·.2.2)
def edgeCount (t : Ten) : Nat := t.length
def rowDegree (t : Ten) (n : Nat) : Nat := (out t n).length
def colDegree (t : Ten) (n : Nat) : Nat := (inc t n).length
def pattern (t : Ten) : List (Nat × Nat) := t.map (fun e => (e.1, e.2.1))
end Ten

/-- Constraint (constraint.rs). -/
inductive CType | unique | mandatory deriving DecidableEq, Repr
inductive CStatus | underConstruction | operational | failed deriving DecidableEq, Repr
inductive EType | node | rel deriving DecidableEq, Repr

structure Constraint where
  id : Nat
  ct : CType
  et : EType
  label : String
  props : List String
  status : CStatus
deriving DecidableEq, Repr

/-- `struct Graph` (graph.rs). Attribute values are abstract (`V`), the
attribute store is the map `entity → [(attr id, value)]`. Indexers are not
part of the state; their behaviour is a parameter of each index theorem.

The graph keeps no counters of its own: `node_ids` /
`relationship_ids : IdSpace` (graph.rs). Their four fields are
spelled out here — `nodeCount`/`delNodes` are `node_ids.live`/`.recycled`,
`nodeEB`/`nodeTaken` its `entry_bound`/`taken` (id_space.rs) — and
reassembled by `nodeIds`/`relIds` (Ids.lean). -/
structure G (V : Type) where
  name : String
  nodeCap : Nat
  relCap : Nat
  nodeCount : Nat
  relCount : Nat
  delNodes : List Nat
  delRels : List Nat
  nodeEB : Nat := 0
  nodeTaken : List Nat := []
  relEB : Nat := 0
  relTaken : List Nat := []
  zero : Mat
  adj : Mat
  /-- `adjacency_matrix_t`: the transpose of `adj`, kept in step by `connect_pairs` /
  `disconnect_pairs`, resized with it and rebuilt from it after a load (`AdjT`, AdjInv.lean). -/
  adjT : Mat
  nodeLabels : Mat
  /-- The endpoint index's type column (`edge_endpoints.get_type`, #3967): edge id ↦ type
  index, `none` for a missing, deleted or never-typed edge. -/
  relTypes : Nat → Option Nat
  labelMs : List Mat
  relMs : List Ten
  endpoints : Nat → Option (Nat × Nat)
  attrs : List String
  nodeAttrs : Nat → List (Nat × V)
  relAttrs : Nat → List (Nat × V)
  labels : List String
  labelsIndex : String → Option Nat
  types : List String
  constraints : List Constraint
  version : Nat
  schemaVersion : Nat

end GQ
