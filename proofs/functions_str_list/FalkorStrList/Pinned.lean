import FalkorStrList
/-!
# What mutation testing found unpinned

The endpoints `startNode` / `endNode` return, degrees of deleted nodes, `DELETE` touching only its
node, and the length limit of `string.join`.
-/
namespace FalkorStrList.Pinned
open FalkorStrList FalkorStrList.Entity

/-- `startNode` is the relationship's source and `endNode` its destination. -/
theorem start_end_node (r : RT) (e : Nat) (h : r.delRels e = none) :
    startNode r [.rel e] = .ok (.node (r.relEnds e).1) ∧
    endNode r [.rel e] = .ok (.node (r.relEnds e).2) := by
  simp [startNode, endNode, RT.getRelEnds, h]

/-- A node this query has deleted has no degree, by either record of the deletion. -/
theorem degree_of_deleted (r : RT) (n : Nat) (ts : List String)
    (h : r.pendingDeleted n = true ∨ (r.delNodes n).isSome = true) :
    r.inDegree n ts = 0 ∧ r.outDegree n ts = 0 := by
  rcases h with h | h <;> simp [RT.inDegree, RT.outDegree, h]

/-- Deleting one node leaves what is remembered about every other node alone. -/
theorem deleteNode_other (r : RT) (n m : Nat) (h : m ≠ n) :
    (deleteNode r n).delNodes m = r.delNodes m ∧
    (deleteNode r n).pendingDeleted m = r.pendingDeleted m := by
  simp [deleteNode, h]

/-- `DELETE` records the node as deleted by this query. -/
theorem deleteNode_marks (r : RT) (n : Nat) : (deleteNode r n).pendingDeleted n = true := by
  simp [deleteNode]

/-- The longest delimiter `string.join` allows is `i32::MAX` bytes. -/
theorem join_delimiter_limit : joinLen [0] 2147483647 = some 0 ∧ joinLen [0] 2147483648 = none := by
  simp [joinLen, I32MAX]

/-- `string.join` accepts a result of at most `i32::MAX - 1` bytes and refuses a longer one. -/
theorem join_length_limit :
    joinLen [2147483646] 0 = some 2147483646 ∧ joinLen [2147483647] 0 = none ∧
    joinLen [1073741823, 1073741823] 1 = none := by
  simp [joinLen, I32MAX]

end FalkorStrList.Pinned
