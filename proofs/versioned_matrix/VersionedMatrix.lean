/-
# proofs/versioned_matrix

Models `VersionedMatrix`, `Tensor`, `Cow` and `MvccGraph` (`graph/src/graph/graphblas/versioned_matrix.rs`,
`tensor.rs`, `cow.rs`, `mvcc_graph.rs`): the delta layers and their fold policy, the relationship
tensor, copy-on-write handles and snapshot isolation across forks and commits.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import VersionedMatrix.Delta
import VersionedMatrix.DeltaProofs
import VersionedMatrix.Iter
import VersionedMatrix.Cow
import VersionedMatrix.Tensor
import VersionedMatrix.TensorProofs
import VersionedMatrix.Policy
import VersionedMatrix.RowFilter
import VersionedMatrix.Mat
import VersionedMatrix.DeltaBook
import VersionedMatrix.VMOps
import VersionedMatrix.IterSeek
import VersionedMatrix.TensorBlocks
import VersionedMatrix.TensorOps
import VersionedMatrix.TensorResize
import VersionedMatrix.CowGlue
import VersionedMatrix.CountRows
import VersionedMatrix.TensorSave
import VersionedMatrix.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/graphblas/tensor.rs `<EdgeIds as Iterator>::next` [PROVEN] graphblas_wrappers Misc.expand
-- RUST graph/src/graph/graphblas/tensor.rs `<Tensor as Decode<19>>::decode` [PROVEN] graphblas_wrappers Decode.checkLayers_merge_in_bounds (#2996); Decode.decodeCheck_ok_iff / decodeCheck_accepts_encoded: promotion completeness (single_me/multi_me) enforced on decode (#3033); #3643 edge id >= DecodeLimits.edge_bound refused: Decode.decodeCheckL, decodeCheckL_none, decodeCheckL_ok_iff, decodeCheckL_accepts_encoded, edge_bound_test
