import FalkorIndexLayer.IndexM
import FalkorIndexLayer.Iter
/-!
# `Index::add_document`, `delete_document`, `delete_edge_document` (`graph/src/index/mod.rs`, #3751)

A label whose indexes are all Range has no RediSearch spec (`Index.spec = none`): the native index holds
them. The three document entry points are then no-ops, and a document handed to `add_document` is **not**
marked consumed, so its `Drop` frees it (it was never given to RediSearch). With a spec, `add_document`
replaces the document under its key (`REDISEARCH_ADD_REPLACE`) and marks it consumed unconditionally
(RediSearch owns and frees it), and the deletes remove the document under the 16- or 48-hex-byte key.
-/
namespace IndexLayer.Documents
open IndexLayer IndexLayer.Iter IndexLayer.Meta

/-- `add_document`: the new document table and the document's `consumed` flag. -/
def addDocument (x : Idx) (t : Table) (id : Nat) (d : Doc) (consumed : Bool) : Table × Bool :=
  if x.spec.isNone then (t, consumed) else (t.add id d, true)

/-- `delete_document`: the new table. -/
def deleteDocument (x : Idx) (t : Table) (id : Nat) : Table :=
  if x.spec.isNone then t else t.del id

/-- `delete_edge_document`: the new edge-document table. -/
def deleteEdgeDocument (x : Idx) (t : ETable) (s d e : Nat) : ETable :=
  if x.spec.isNone then t else t.del (s, d, e)

-- RUST graph/src/index/mod.rs `Index::add_document` [PROVEN] Documents.addDocument_nospec (no spec: dropped, not consumed), addDocument_spec (ADD_REPLACE + consumed), addDocument_replace; Table.add; commit_lookup
/-- **No spec: a document is dropped, not consumed** (so `Drop` frees it exactly once). -/
theorem addDocument_nospec (x : Idx) (t : Table) (id : Nat) (d : Doc) (c : Bool) (h : x.spec = none) :
    addDocument x t id d c = (t, c) := by simp [addDocument, h]

/-- **With a spec: the document replaces any under its id, and is consumed.** -/
theorem addDocument_spec (x : Idx) (t : Table) (id : Nat) (d : Doc) (c : Bool) (n : Nat)
    (h : x.spec = some n) : addDocument x t id d c = (t.add id d, true) := by simp [addDocument, h]

/-- `REDISEARCH_ADD_REPLACE`: adding twice under one id keeps the last. -/
theorem addDocument_replace (x : Idx) (t : Table) (id : Nat) (d d' : Doc) (c c' : Bool) (n : Nat)
    (h : x.spec = some n) :
    (addDocument x (addDocument x t id d c).1 id d' c').1 id = some d' := by
  simp [addDocument, h, Table.add]

-- RUST graph/src/index/mod.rs `Index::delete_document` [PROVEN] Documents.deleteDocument_nospec/_spec/_other/_self; Iter.delKey_spec
theorem deleteDocument_nospec (x : Idx) (t : Table) (id : Nat) (h : x.spec = none) :
    deleteDocument x t id = t := by simp [deleteDocument, h]

/-- **With a spec, the delete removes exactly that id** (under key `delKey id`, 16 hex bytes). -/
theorem deleteDocument_spec (x : Idx) (t : Table) (id : Nat) (n : Nat) (h : x.spec = some n) :
    deleteDocument x t id = t.del id ∧ delKey id = nodeKey id ∧ (delKey id).length = 16 := by
  exact ⟨by simp [deleteDocument, h], delKey_spec id⟩

theorem deleteDocument_other (x : Idx) (t : Table) (id j : Nat) (hj : j ≠ id) :
    deleteDocument x t id j = t j := by
  unfold deleteDocument; split <;> simp [Table.del, hj]

theorem deleteDocument_self (x : Idx) (t : Table) (id : Nat) (n : Nat) (h : x.spec = some n) :
    deleteDocument x t id id = none := by simp [deleteDocument, h, Table.del]

-- RUST graph/src/index/mod.rs `Index::delete_edge_document` [PROVEN] Documents.deleteEdgeDocument_nospec/_spec/_other; Iter.delEdgeKey_spec
theorem deleteEdgeDocument_nospec (x : Idx) (t : ETable) (s d e : Nat) (h : x.spec = none) :
    deleteEdgeDocument x t s d e = t := by simp [deleteEdgeDocument, h]

/-- **With a spec, the edge delete removes exactly the `(src, dst, edge_id)` triple** (key `delEdgeKey`,
48 hex bytes), leaving every other triple. -/
theorem deleteEdgeDocument_spec (x : Idx) (t : ETable) (s d e : Nat) (n : Nat) (h : x.spec = some n) :
    deleteEdgeDocument x t s d e = t.del (s, d, e) ∧ delEdgeKey s d e = edgeKey s d e ∧
      (delEdgeKey s d e).length = 48 := by
  exact ⟨by simp [deleteEdgeDocument, h], delEdgeKey_spec s d e⟩

theorem deleteEdgeDocument_other (x : Idx) (t : ETable) (s d e : Nat) (y : Nat × Nat × Nat) (hy : y ≠ (s, d, e)) :
    deleteEdgeDocument x t s d e y = t y := by
  unfold deleteEdgeDocument; split <;> simp [ETable.del, hy]

end IndexLayer.Documents
