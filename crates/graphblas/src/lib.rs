//! A thin, typed, safe layer over the GraphBLAS C API.
//!
//! This crate is the only code allowed to call `graphblas-sys`, and the only
//! code allowed to contain `unsafe` on the GraphBLAS side of the engine. The
//! engine depends on this crate and never sees the sys crate.
//!
//! # Rules
//!
//! * **C argument order, verbatim.** Every operation is a free function whose
//!   parameters are in the order the C API lists them:
//!   `(C, Mask, accum, op, A, B, desc)`. Nothing is defaulted or chosen on the
//!   caller's behalf: no hidden accumulator, operator or descriptor.
//! * **The mask names its mode.** [`Mask`] is built as `Mask::NONE`,
//!   `Mask::structural(m)`, `Mask::structural_complement(m)`,
//!   `Mask::valued(m)` or `Mask::valued_complement(m)`; the descriptor's mask
//!   bits are derived from it. Valued masks are `bool` only (see the casting
//!   rule), or [`AsBool`] of a built-in type.
//! * **Each setting travels with its argument.** A C descriptor mixes
//!   settings of the output, the mask and each input. Here `GrB_REPLACE` is
//!   [`Mask::replace`], a transposed input is `a.t()` ([`Transposed`]), and
//!   [`Desc`] keeps only hints about the operation itself. The crate builds
//!   the descriptor, so a field it does not set stays at GraphBLAS's
//!   default.
//! * **Every slot can grow.** The output ([`Output`]), the inputs
//!   ([`Operand`]) and the accumulator ([`Accumulates`]: [`NoAccum`] or a
//!   `&BinaryOp`) are sealed traits, [`Mask`] and [`Desc`] are types with
//!   constructors. A new option is a new implementation, method or
//!   constructor, never a new parameter.
//! * **Operators carry their domains.** [`UnaryOp<X, Z>`],
//!   [`BinaryOp<X, Y, Z>`], [`IndexUnaryOp<X, Y, Z>`], [`Monoid<T>`] and
//!   [`Semiring<X, Y, Z>`] are typed handles, checked against the matrices
//!   they are applied to through [`Accepts`] and [`Produces`].
//! * **No silent casts.** GraphBLAS casts among built-in types silently;
//!   this layer refuses, exactly as GraphBLAS itself refuses for user-defined
//!   types. A cast is spelled where it happens: `&op.typecast()` lets
//!   GraphBLAS cast at that operator's edges in that call, with no copy
//!   ([`Typecast`]), and [`matrix::cast`] / [`vector::cast`] store a
//!   converted copy. Operators that never read a value are typed with
//!   [`Pattern`] and accept any input type.
//! * **Aliasing is spelled.** `&mut c` with `&a` cannot alias; the marker
//!   [`Itself`] in an input or mask slot says "the output matrix here".
//! * **Built-ins need no `unsafe`.** Each is a [`Lazy`] static that reads
//!   the C symbol once after [`init`] and panics if read before it.
//! * **Failures are `Result`s.** [`Error`] carries an [`ErrorKind`], matched
//!   from the status the C call returned, and GraphBLAS's message for it.
//!   Queries that cannot fail on a live handle return the value.
//! * **User-defined objects are statics.** A type is declared with
//!   [`user_type!`], operators with [`user_ops!`]; each is created on first
//!   use and lives as long as the process.
//!
//! # Layout
//!
//! * [`matrix`] holds [`Matrix<T>`] and every operation whose output is a matrix.
//! * [`vector`] holds [`Vector<T>`] and every operation whose output is a
//!   vector (including `mxv` and `vxm`).
//! * [`scalar`] holds [`Scalar<T>`].
//! * Operators, masks, built-ins and initialisation are at the root.
//!
//! # What does not compile
//!
//! An operator over one type on a matrix of another (GraphBLAS would cast;
//! `&PLUS_TIMES_SEMIRING_FP64.typecast()` says so and compiles):
//!
//! ```compile_fail,E0271
//! use graphblas::*;
//! let a = Matrix::<i64>::new(2, 2).unwrap();
//! let mut c = Matrix::<f64>::new(2, 2).unwrap();
//! mxm(&mut c, Mask::NONE, NoAccum, &PLUS_TIMES_SEMIRING_FP64, &a, &a, Desc::NONE).unwrap();
//! ```
//!
//! A valued mask of a non-`bool` matrix (spell the cast: `Mask::valued(AsBool(&m))`):
//!
//! ```compile_fail,E0277
//! use graphblas::*;
//! let m = Matrix::<u64>::new(2, 2).unwrap();
//! let _ = Mask::<'_, graphblas::__sys::GrB_Matrix>::valued(&m);
//! ```
//!
//! An operand of another crate's making, which could hand C any pointer:
//!
//! ```compile_fail,E0050
//! use graphblas::{__sys::GrB_Matrix, *};
//! struct Local;
//! impl<'a> Operand<'a, Local, GrB_Matrix> for AsBool<Local> {
//!     type Elem = bool;
//!     fn raw(self, output: GrB_Matrix) -> GrB_Matrix {
//!         output
//!     }
//! }
//! ```
//!
//! An accumulator of the wrong type for the output:
//!
//! ```compile_fail,E0277
//! use graphblas::*;
//! let a = Matrix::<f64>::new(2, 2).unwrap();
//! let mut c = Matrix::<f64>::new(2, 2).unwrap();
//! matrix::apply(&mut c, Mask::NONE, &PLUS_UINT64, &IDENTITY_FP64, &a, Desc::NONE).unwrap();
//! ```
//!
//! A union of two element types (`ewise_add` copies entries through; again
//! `&PLUS_UINT64.typecast()` compiles):
//!
//! ```compile_fail,E0271
//! use graphblas::*;
//! let a = Matrix::<u64>::new(2, 2).unwrap();
//! let b = Matrix::<f64>::new(2, 2).unwrap();
//! let mut c = Matrix::<u64>::new(2, 2).unwrap();
//! matrix::ewise_add(&mut c, Mask::NONE, NoAccum, &PLUS_UINT64, &a, &b, Desc::NONE).unwrap();
//! ```
//!
//! # Thread safety
//!
//! [`Matrix`] and [`Vector`] are `Send`, not `Sync`: GraphBLAS allows
//! concurrent use of one object only when every use is read-only and no
//! work is pending. [`Frozen`] is that state as a type: `freeze` gives up
//! write access, and [`Frozen::read`] finishes the pending work once before
//! any thread sees the object. Operators and built-ins are immutable after
//! creation and are `Send + Sync`.
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(clippy::undocumented_unsafe_blocks)]

/// The generated bindings, reachable from inside this crate only.
pub(crate) use graphblas_sys as sys;

/// For the exported `user_type!` macro only; not part of the API.
#[doc(hidden)]
pub use graphblas_sys as __sys;
/// The index type of the C API, as it appears in this crate's signatures.
pub use sys::GrB_Index;
/// For the exported macros only; not part of the API.
#[doc(hidden)]
pub mod __sealed {
    pub use crate::sealed::Sealed;
}
#[doc(hidden)]
pub use types::user_defined::UserTypeCell as __UserTypeCell;

mod builtin;
mod container;
mod error;
mod frozen;
mod handle;
mod index;
mod init;
mod iter;
mod lazy;
mod mask;
mod operand;
mod ops;
pub mod scalar;
mod settings;
mod types;
mod unloaded;

/// The supertraits that keep [`GrbType`], [`Operand`], [`AsMask`] and the
/// typecast rules closed to this crate: every implementation hands a raw
/// pointer to C, or says what C will do with one.
mod sealed {
    /// Closes the element-type and freezable traits. Re-exported, hidden,
    /// because `user_type!` implements it for the caller's type.
    pub trait Sealed {}

    /// Marks the types that may implement the traits whose safe methods
    /// hand a raw handle to C (`Operand`, `AsMask`). Never re-exported.
    pub trait Handle {}

    /// An argument of those methods. Sealing the type alone is not enough:
    /// another crate could still implement the trait with its own type as
    /// a parameter (`Operand<'_, Local, _> for AsBool<Local>`) and return
    /// any pointer. No other crate can name `Token`, so none can write the
    /// method, and none can implement the trait.
    #[derive(Clone, Copy)]
    pub struct Token;

    /// The cases of [`TypecastFrom`](crate::TypecastFrom), GraphBLAS's
    /// typecast rule. Never re-exported: no other crate can add a cast
    /// GraphBLAS does not make.
    pub trait Casts<Source> {}

    /// The cases of [`Produces`](crate::Produces). Never re-exported:
    /// `reduce` into a user-defined scalar trusts them for the size of what
    /// GraphBLAS writes.
    #[diagnostic::on_unimplemented(
        message = "an operator whose output is `{Self}` does not write `{C}` elements",
        label = "the output's elements are `{C}`, the operator produces `{Self}`",
        note = "GraphBLAS would cast one built-in type to another silently; write `.typecast()` on the operator to allow it in this call"
    )]
    pub trait ProducesRule<C> {}

    /// The cases of [`PassesThrough`](crate::PassesThrough). Never
    /// re-exported.
    pub trait PassesThroughRule<E, Z> {}
}

pub mod matrix;
pub mod vector;

#[cfg(test)]
mod tests;

pub use container::{Array, Container, Header, Part};
pub use error::{Error, ErrorKind, Result};
pub use frozen::{Freezable, Frozen, FrozenMatrix, FrozenVector};
pub use index::{IndexRange, Indices};
#[doc(hidden)]
pub use init::start_with as __start_with;
pub use init::{
    Allocators, JitControl, WaitMode, init, is_initialized, set_burble, set_jit, set_nthreads,
};
pub use iter::{Positions, RowIter, VectorIter};
pub use lazy::Lazy;
pub use mask::{AsBool, AsMask, Desc, Mask, MaskRef, ValuedMask};
pub use matrix::{Matrix, mxm};
pub use operand::{Accumulates, Itself, MatrixInput, NoAccum, Operand, Output, Transposed};
pub use ops::*;
pub use scalar::Scalar;
pub use settings::{IntegerWidth, Orientation, Sparsity};
pub use types::{
    Accepts, BuiltinPattern, BuiltinType, Domain, GrbType, MonoidTypecast, PassesThrough, Pattern,
    Produces, Typecast, TypecastFrom,
};
pub use unloaded::{UnloadError, Unloaded};
pub use vector::{Vector, mxv, vxm};
