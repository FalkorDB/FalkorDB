/-
# GraphBLAS FFI wrappers

Models the Rust side of the GraphBLAS C API in `graph/src/graph/graphblas/{matrix,vector,mod}.rs` and
the decode and iterator code of `tensor.rs`: status-code handling, `Arc<Handle>` ownership, row
iterators, blob and tensor decoding, `delta_lmxm`, `Encode<19>` of a matrix. The C calls are
axiomatised as hypotheses; the wrapper logic is proved.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import GraphblasWrappers.GrbInfo
import GraphblasWrappers.Index
import GraphblasWrappers.Own
import GraphblasWrappers.RowIter
import GraphblasWrappers.Codes
import GraphblasWrappers.Decode
import GraphblasWrappers.Misc
import GraphblasWrappers.Glue
import GraphblasWrappers.Serial
import GraphblasWrappers.Bulk
import GraphblasWrappers.DeltaLmxm
import GraphblasWrappers.CountLink
import GraphblasWrappers.EncodeDup
import GraphblasWrappers.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::contains` [PROVEN] GrbInfo.Disposition.propagate (== SUCCESS -> bool)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<u64>::get` [PROVEN] GrbInfo.Disposition.propagate (non-success -> None)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<bool>::get` [PROVEN] GrbInfo.Disposition.propagate (non-success -> None)
-- RUST graph/src/graph/graphblas/matrix.rs `Iter::attach` [AXIOMATISED] GxB_Iterator_new (assert, OOM only) + rowIterator_attach (debugAssert)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<T> as Drop>::drop` [AXIOMATISED] GrB_Vector_free / GxB_Iterator_free, single owner
-- RUST graph/src/graph/graphblas/vector.rs `<Iter<T> as Drop>::drop` [AXIOMATISED] GrB_Vector_free / GxB_Iterator_free, single owner
-- RUST graph/src/graph/graphblas/matrix.rs `ContainerHeader::parse::at` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `index_width` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `index_at` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `check_structure` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `Index::from_le` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `<u32 as Index>::from_le` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `<u64 as Index>::from_le` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `typed` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `check_rows` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `blob_i64` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `check_blob_header` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `deserialize_untrusted` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `Component::read` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `Component::type_name` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/vector.rs `Component::load` [NOT COVERED] (#3643): not modelled yet
-- RUST graph/src/graph/graphblas/matrix.rs `shutdown` [AXIOMATISED] LAGraph_Finalize; rc ignored (Disposition: ignore)
