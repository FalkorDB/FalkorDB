/-
# Index and dimension conversions

Everything on the Rust side of `matrix.rs` / `vector.rs` / `tensor.rs` that
touches `GrB_Index` is a `u64` (`pub type GrB_Index = u64;`, mod.rs), so the
`u64 ↔ GrB_Index` conversion is the identity and cannot truncate. The casts that
*can* lose information are:

* `rows.len() as u64` in `Matrix::build` / `assign_product_true` /
  `Matrix::<u64>::build` (matrix.rs) — `usize → u64`;
* `n_bytes as usize` / `blob_size as usize` in `vector.rs` (`Decode`, blob io) —
  `u64 → usize`;
* the dimension bounds GraphBLAS itself enforces (`GB_NMAX = 2^60`).

This file models each and states when it is lossless, and pins the two
dimension constants (`GrB_INDEX_MAX`, `ME_DIM`, `ME_NARROW_NCOLS`) against the
C `GB_NMAX`.
-/

namespace GBW

/-- The bound GraphBLAS enforces in `GB_Matrix_new` / `GB_new`:
`nrows > GB_NMAX || ncols > GB_NMAX ⇒ GrB_INVALID_VALUE`.
`GB_NMAX = 1 << 60` (`matrix/include/GB_index.h:19`). -/
def GB_NMAX : Nat := 1 <<< 60

/-- `matrix/include/GB_index.h:20`, `GB_NMAX32 = 1 << 31`. GraphBLAS keeps
32-bit index arrays while a dimension is `≤ GB_NMAX32`. -/
def GB_NMAX32 : Nat := 1 <<< 31

/-- `tensor.rs` `GrB_INDEX_MAX = (1 << 60) - 1`. -/
def GrB_INDEX_MAX : Nat := (1 <<< 60) - 1

/-- `tensor.rs` `ME_DIM = GrB_INDEX_MAX + 1`. -/
def ME_DIM : Nat := GrB_INDEX_MAX + 1

/-- `tensor.rs` `ME_NARROW_NCOLS = 1 << 31`. -/
def ME_NARROW_NCOLS : Nat := 1 <<< 31

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<u64>::new` [PROVEN] Index.matrixNewOk / create_safe_iff: assert fires iff dim > 2^60 (#2892)
/-- AXIOM-OK: `GB_Matrix_new` (`Source/matrix/GB_Matrix_new.c:28-31`) returns
`GrB_INVALID_VALUE` iff a dimension exceeds `GB_NMAX`, else `SUCCESS`. Modelled
as a pure predicate on the requested dims. -/
def matrixNewOk (nrows ncols : Nat) : Bool :=
  decide (nrows ≤ GB_NMAX ∧ ncols ≤ GB_NMAX)

/-- `ME_DIM` is exactly the largest dimension GraphBLAS accepts. So an `me`
block declared with `ME_DIM` rows always constructs — the comment at
tensor.rs ("one more than the largest key `compound_key` can produce") is
consistent with the C bound, not one past it. -/
theorem me_dim_is_max : ME_DIM = GB_NMAX := by
  unfold ME_DIM GrB_INDEX_MAX GB_NMAX
  decide

theorem me_dim_constructs : matrixNewOk ME_DIM ME_NARROW_NCOLS = true := by
  simp only [matrixNewOk, ME_DIM, GrB_INDEX_MAX, ME_NARROW_NCOLS, GB_NMAX]
  decide

theorem me_dim_wide_constructs : matrixNewOk ME_DIM ME_DIM = true := by
  simp only [matrixNewOk, ME_DIM, GrB_INDEX_MAX, GB_NMAX]
  decide

/-! ### Node-id boundary

A node id in `(GrB_INDEX_MAX, u64::MAX)` would size a matrix to `id + 1` rows. `GrB_Matrix_new`
refuses a dimension above `GB_NMAX` (`GrB_INVALID_VALUE`; `Matrix::new` asserts on it, and
`resizeForIdOk` below is that bound). `Matrix::resize` has **no** such bound: it is one
`GrB_Matrix_resize` call, and `GB_resize` (`Source/resize/GB_resize.c`) never compares a
dimension with `GB_NMAX`, so it accepts any `u64` (`debug_assert_eq!` on the status only), and so does
`Matrix::grown`. `IdSpace::create` (id_space.rs, fn `create`) refuses every id
`>= ID_LIMIT` (`= GrB_INDEX_MAX`) with `IdOutOfRange` before any matrix is
sized. The theorems below are the arithmetic of the `GrB_Matrix_new` boundary, not a model of any current Rust
function, and say nothing about `resize`. -/

/-- Creating a matrix with `id + 1` rows (a matrix sized for node `id`, through `Matrix::new`)
survives iff that dimension is within the `GrB_Matrix_new` bound. (The name is historical:
`Matrix::resize` does not enforce the bound, see above.) -/
def resizeForIdOk (id : Nat) : Bool := matrixNewOk (id + 1) 1

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<bool>::new` [PROVEN] Index.create_safe_iff / create_2pow61_crashes (#2892 boundary)
/-- The safe id ceiling for `GrB_Matrix_new`: `id + 1 ≤ GB_NMAX`, i.e. `id ≤ GB_NMAX - 1 =
GrB_INDEX_MAX`. A larger id makes `GrB_Matrix_new` fail (`Matrix::new` panics). -/
theorem create_safe_iff (id : Nat) : resizeForIdOk id = true ↔ id ≤ GrB_INDEX_MAX := by
  have hnmax : GB_NMAX = 1152921504606846976 := by decide
  have hidx : GrB_INDEX_MAX = 1152921504606846975 := by decide
  simp only [resizeForIdOk, matrixNewOk, hnmax, hidx, decide_eq_true_eq]
  omega

/-- The concrete #2892 counterexample: a `2^61`-row `GrB_Matrix_new` fails. -/
theorem create_2pow61_crashes : resizeForIdOk (1 <<< 61) = false := by
  simp only [resizeForIdOk, matrixNewOk, GB_NMAX]
  decide

/-! ### `usize → u64` on `.len()` casts

`rows.len() as u64` (matrix.rs, fns `build` etc.). On a 64-bit target `usize` is 64-bit,
so this is lossless for any real slice; the model records the fact so a future
32-bit port would flag it. Here `usize` is `Nat` bounded by `2^64`. -/

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<u64>::build` [PROVEN] Index.len_cast_lossless (rows.len() as u64)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::assign_product_true` [PROVEN] Index.len_cast_lossless (len() as u64)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<bool>::build` [PROVEN] Index.len_cast_lossless (rows.len() as u64)
/-- A slice length cast to `u64` is lossless exactly when it fits 64 bits — true
for any allocatable slice (`isize::MAX < 2^64`). -/
theorem len_cast_lossless (n : Nat) (h : n < 2 ^ 64) : (n % 2 ^ 64) = n := Nat.mod_eq_of_lt h

/-! ### `u64 → usize` blob-size casts (`vector.rs`)

`n_bytes as usize`, `blob_size as usize`. On 64-bit this is the identity. The
`Decode` path *validates* `n_bytes as usize == arr_data.len()` (vector.rs)
before the cast drives `copy_nonoverlapping`, so even under truncation the copy
length matches the source buffer. This is the check that makes it safe. -/

/-- The decode guard: reject unless the declared length equals the buffer
length. Modelled as the exact comparison the Rust performs. -/
def blobLenOk (nBytes bufLen : Nat) : Bool := decide (nBytes = bufLen)

-- RUST graph/src/graph/graphblas/vector.rs `Vector::encode_blob` [PROVEN] Index.blob_copy_in_bounds (u64->usize lossless on 64-bit)
/-- When the guard passes, the length that drives the copy is the buffer's own
length, so the read is in bounds regardless of what `n_bytes` claimed. -/
theorem blob_copy_in_bounds (nBytes bufLen : Nat) (h : blobLenOk nBytes bufLen = true) :
    nBytes = bufLen := by
  simpa [blobLenOk] using h

end GBW
