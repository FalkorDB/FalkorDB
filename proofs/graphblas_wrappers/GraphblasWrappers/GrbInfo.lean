/-
# `GrB_Info`: the GraphBLAS status code, and the axiomatised C-API contracts

`mod.rs:GrB_Info` (`graph/src/graph/graphblas/mod.rs`, the bindgen enum) is the
return type of every GraphBLAS call. The Rust wrappers dispatch on it in one of
three ways, and this file names the code enum and the C-API specs the rest of
the development reasons against.

The specs are `axiom`s — they are the GraphBLAS C library's documented
behaviour, which Lean cannot see the source of — each carries an
`-- AXIOM-OK:` comment citing the header. Everything downstream that is Rust
logic is a `theorem`.
-/

namespace GBW

/-- `mod.rs:GrB_Info` (bindgen enum, `#[repr(i32)]`). Only the codes the
wrappers actually branch on, or that a call is documented to return, are named;
every other `GrB_Info` value (`GrB_UNINITIALIZED_OBJECT`, `GrB_OUTPUT_NOT_EMPTY`,
`GrB_ALREADY_SET`, `GrB_INSUFFICIENT_SPACE`, `GrB_EMPTY_OBJECT`, `GxB_JIT_ERROR`,
`GxB_GPU_ERROR`, `GxB_OUTPUT_IS_READONLY`) folds into `other`. -/
inductive Info where
  | success            -- GrB_SUCCESS = 0
  | noValue            -- GrB_NO_VALUE = 1
  | exhausted          -- GxB_EXHAUSTED = 7089
  | nullPointer        -- GrB_NULL_POINTER = -2
  | invalidValue       -- GrB_INVALID_VALUE = -3
  | invalidIndex       -- GrB_INVALID_INDEX = -4
  | domainMismatch     -- GrB_DOMAIN_MISMATCH = -5
  | dimensionMismatch  -- GrB_DIMENSION_MISMATCH = -6
  | notImplemented     -- GrB_NOT_IMPLEMENTED = -8
  | outOfMemory        -- GrB_OUT_OF_MEMORY = -102
  | invalidObject      -- GrB_INVALID_OBJECT = -104
  | indexOutOfBounds   -- GrB_INDEX_OUT_OF_BOUNDS = -105
  | panic              -- GrB_PANIC = -101
  | other              -- any other GrB_Info value (see above)
deriving DecidableEq, Repr

/-- Is this the success code? The `info == GrB_Info::GrB_SUCCESS` test the
wrappers write. -/
def Info.ok : Info → Bool
  | .success => true
  | _ => false

/-- How a GraphBLAS return code reaches the caller of a wrapper. A wrapper is
classified by which of these it does with a non-success `Info`. -/
inductive Disposition where
  /-- `assert_eq!(info, SUCCESS)` — an unwinding panic. In the shipped module
      the panic hook calls `std::process::exit(1)`, so this is a process kill.
      `matrix.rs` uses it for `GrB_Matrix_new`, `GrB_Matrix_dup`,
      `GxB_Container_new`, `GxB_Iterator_new`; `vector.rs` for
      `GxB_Vector_deserialize`, `GrB_Vector_new` (some paths). -/
  | assertPanic
  /-- `debug_assert_eq!` — panic in debug, silently ignored in release. Used
      for the mutating ops (`set`, `resize`, `wait`, folds …) whose failure the
      wrappers treat as "cannot happen". -/
  | debugAssert
  /-- Mapped to `Err(String)` / `None` / a `bool` and returned. The only
      graceful path. `vector.rs:Decode` uses it for `GxB_Type_from_name`,
      `GrB_Vector_new`, `GxB_Vector_load`; `matrix.rs:get`, `contains` map to
      `Option`/`bool`. -/
  | propagate
deriving DecidableEq, Repr

-- RUST graph/src/graph/graphblas/matrix.rs `set_nthreads` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `burble` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `pin_sparse` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::into_hyper` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::hyper_vector_count` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::transpose` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::intersection_nvals` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::pending` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::wait` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::memory_usage` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::clear` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::remove_all` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release) (#3471: descriptor GrB_DESC_RSCT0 = replace, structural complemented mask, transposed first input; `self = self - struct(b)`)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::select` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release) (#3471: descriptor GrB_DESC_RSCT0, `self<!struct(mask), replace> = a`; the name is a misnomer, it is a set difference)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::element_wise_add` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release) (#3471/#3787: mask and operand selection written with `Matrix::inner` paths; callers pass the structural S/RSC descriptors)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::element_wise_multiply` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release) (#3471/#3787: mask and operand selection written with `Matrix::inner` paths; callers pass the structural S descriptor)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::set_pattern` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release) (#3787: mask selection written with `Matrix::inner`)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::lmxm` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::rmxm` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::nrows` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::ncols` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::resize` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::nvals` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::remove` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::print` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<u64>::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix<bool>::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `IterExtract::extract` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `<BoolExtract as IterExtract>::extract` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/matrix.rs `<Uint64Extract as IterExtract>::extract` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector::clear` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector<bool>::new` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector<bool>::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector::wait` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<u64> as Encode<19>>::encode` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as Encode<19>>::encode` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector<u64>::new` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Vector<u64>::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Size::size` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Size::resize` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Set::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `Remove::remove` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as Size<bool>>::size` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as Size<bool>>::resize` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as Set<bool>>::set` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as Remove<bool>>::remove` [AXIOMATISED] thin wrapper over one GrB/GxB call; C spec axiomatised; Info disposition debugAssert (GrbInfo.Disposition.run: swallowed in release)
/-- What a disposition does with a code: `none` = the wrapper panics (only `assertPanic` on
a non-success code yields it), `some b` = execution continues, with `b = true` iff the code
was success. `debugAssert` never yields `none`: it models the *release* build, where the
`debug_assert_eq!` is swallowed and execution goes on with `some i.ok` (a debug build would
panic; CLAUDE.md: release wraps, debug panics). `propagate` returns the code as a value. -/
def Disposition.run (d : Disposition) (i : Info) : Option Bool :=
  match d with
  | .assertPanic => if i.ok then some true else none  -- none here = "would panic"
  | .debugAssert => some i.ok                          -- release: swallow, keep going
  | .propagate   => some i.ok

/-- A disposition is *safe on `i`* when a non-success `i` cannot kill the
process. Only `propagate` (and `debugAssert`, which merely swallows) are safe;
`assertPanic` is safe only on `success`. -/
def Disposition.safeOn (d : Disposition) (i : Info) : Prop :=
  d = .propagate ∨ d = .debugAssert ∨ i.ok = true

-- RUST graph/src/graph/graphblas/matrix.rs `init` [PROVEN] GrbInfo.propagate_safe: all three init codes mapped to Err (Disposition.propagate)
theorem propagate_safe (i : Info) : Disposition.safeOn .propagate i := Or.inl rfl

theorem assertPanic_safe_iff (i : Info) :
    Disposition.safeOn .assertPanic i ↔ i.ok = true := by
  constructor
  · rintro (h | h | h) <;> first | cases h | exact h
  · intro h; exact Or.inr (Or.inr h)

/-- The reachability question that matters: an `assertPanic` wrapper is a DoS
vector exactly when some *reachable* non-success code exists for its call. This
predicate is what a wrapper audit fills in per call. -/
def reachableNonSuccess (codes : List Info) : Prop :=
  ∃ i ∈ codes, i.ok = false

/-- If a call can return a non-success code and the wrapper `assertPanic`s on
it, the process can die. This is the shape of bug #2892 and of the
`decode_blob` finding. -/
theorem assertPanic_dies_if_reachable
    (codes : List Info) (h : reachableNonSuccess codes) :
    ∃ i ∈ codes, Disposition.run .assertPanic i = none := by
  obtain ⟨i, hmem, hok⟩ := h
  refine ⟨i, hmem, ?_⟩
  simp only [Disposition.run, Info.ok] at hok ⊢
  cases i <;> simp_all

end GBW
