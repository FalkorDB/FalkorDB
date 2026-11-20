//! The arguments of an operation other than the mask and the operator: the
//! output, the inputs, and the accumulator.
//!
//! Each is a sealed trait, so a plain value fills the slot (`&mut c`, `&a`,
//! `&PLUS_UINT64`) and a new option can come later as one more
//! implementation, without changing any signature. Every setting a C
//! descriptor carries about an argument travels with that argument: a
//! transposed input is `a.t()` ([`Transposed`]), and the crate derives the
//! descriptor from it.
//!
//! `&mut c` with `&a` cannot alias, so `C = C * B` is not expressible with
//! references. The C API allows the alias and handles it per operation
//! (`apply` rewrites values in place; `mxm`, `transpose`, `select` and the
//! element-wise operations compute a temporary and transplant it).
//! [`Itself`] names the alias in an input slot, and [`Operand::Elem`] ties
//! the aliased input's element type to the output's at compile time.

use std::ptr::null_mut;

use crate::{
    lazy::Lazy,
    matrix::Matrix,
    ops::BinaryOp,
    sealed::{Handle, Token},
    sys::{GrB_BinaryOp, GrB_Matrix, GrB_Vector},
    types::{Accepts, GrbType, Produces},
    vector::Vector,
};

/// The output of an operation, whose element type is `C`: `&mut Matrix<C>`
/// or `&mut Vector<C>`. Sealed.
pub trait Output<C, R>: Handle {
    /// The raw handle to write.
    #[doc(hidden)]
    fn raw(
        self,
        _: Token,
    ) -> R;
}

impl<T> Handle for &mut Matrix<T> {}

impl<T: GrbType> Output<T, GrB_Matrix> for &mut Matrix<T> {
    fn raw(
        self,
        _: Token,
    ) -> GrB_Matrix {
        self.as_raw()
    }
}

impl<T> Handle for &mut Vector<T> {}

impl<T: GrbType> Output<T, GrB_Vector> for &mut Vector<T> {
    fn raw(
        self,
        _: Token,
    ) -> GrB_Vector {
        self.as_raw()
    }
}

/// "Use the output object in this slot." Accepted wherever an input matrix
/// or a mask is expected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Itself;

impl Itself {
    /// The output object, transposed, in an input slot.
    #[must_use]
    pub const fn t(self) -> Transposed<Self> {
        Transposed(self)
    }
}

/// An input operand of an operation whose output has element type `C` and
/// raw handle kind `R` (`GrB_Matrix` or `GrB_Vector`).
///
/// Implemented by `&Matrix<T>` / `&Vector<T>` (`Elem = T`), by [`Itself`]
/// (`Elem = C`), and by [`Transposed`] of a matrix or of `Itself`. Sealed:
/// an implementation hands a raw handle to C.
pub trait Operand<'a, C, R>: Handle {
    /// The operand's element type.
    type Elem: GrbType;

    /// The raw handle to pass, given the output's.
    #[doc(hidden)]
    fn raw(
        self,
        output: R,
        _: Token,
    ) -> R;

    /// Whether the operation reads this input transposed: the
    /// `GrB_INP0` / `GrB_INP1` = `GrB_TRAN` bit of the slot it is in.
    #[doc(hidden)]
    fn transposed(
        &self,
        _: Token,
    ) -> bool {
        false
    }
}

impl<T> Handle for &Matrix<T> {}
impl<T> Handle for &Vector<T> {}
impl Handle for Itself {}

impl<'a, T: GrbType, C> Operand<'a, C, GrB_Matrix> for &'a Matrix<T> {
    type Elem = T;

    fn raw(
        self,
        _output: GrB_Matrix,
        _: Token,
    ) -> GrB_Matrix {
        self.as_raw()
    }
}

impl<'a, T: GrbType, C> Operand<'a, C, GrB_Vector> for &'a Vector<T> {
    type Elem = T;

    fn raw(
        self,
        _output: GrB_Vector,
        _: Token,
    ) -> GrB_Vector {
        self.as_raw()
    }
}

impl<C: GrbType, R> Operand<'_, C, R> for Itself {
    type Elem = C;

    fn raw(
        self,
        output: R,
        _: Token,
    ) -> R {
        output
    }
}

/// A matrix input read transposed: `a.t()` ([`Matrix::t`]) or
/// [`Itself::t`].
///
/// The operation sets `GrB_TRAN` on whichever input slot it is in, so it
/// cannot name the wrong one: in `vxm (w, .., u, A, ..)` the matrix is the
/// second input, which is where its bit goes. Made only by `t()`, so it is
/// never transposed twice.
#[derive(Clone, Copy, Debug)]
pub struct Transposed<M>(M);

impl<M> Handle for Transposed<M> {}

impl<T> Matrix<T> {
    /// This matrix, transposed, as an input: `Aᵀ`. No work is done; the
    /// operation reads it transposed.
    #[must_use]
    pub const fn t(&self) -> Transposed<&Self> {
        Transposed(self)
    }
}

impl<'a, C, M: Operand<'a, C, GrB_Matrix>> Operand<'a, C, GrB_Matrix> for Transposed<M> {
    type Elem = M::Elem;

    fn raw(
        self,
        output: GrB_Matrix,
        _: Token,
    ) -> GrB_Matrix {
        self.0.raw(output, Token)
    }

    fn transposed(
        &self,
        _: Token,
    ) -> bool {
        true
    }
}

/// The matrix input of an operation whose output is a vector (`mxv`,
/// `vxm`): `&Matrix<T>` or `a.t()`. [`Itself`] is not one, since the
/// output is a vector. Sealed.
pub trait MatrixInput<'a>: Handle {
    /// The matrix's element type.
    type Elem: GrbType;

    /// The raw handle to pass.
    #[doc(hidden)]
    fn raw(
        self,
        _: Token,
    ) -> GrB_Matrix;

    /// Whether the operation reads it transposed.
    #[doc(hidden)]
    fn transposed(
        &self,
        _: Token,
    ) -> bool {
        false
    }
}

impl<'a, T: GrbType> MatrixInput<'a> for &'a Matrix<T> {
    type Elem = T;

    fn raw(
        self,
        _: Token,
    ) -> GrB_Matrix {
        self.as_raw()
    }
}

impl<'a, T: GrbType> MatrixInput<'a> for Transposed<&'a Matrix<T>> {
    type Elem = T;

    fn raw(
        self,
        _: Token,
    ) -> GrB_Matrix {
        self.0.as_raw()
    }

    fn transposed(
        &self,
        _: Token,
    ) -> bool {
        true
    }
}

/// No accumulator: `C<M> = T`, the result replaces what the output held
/// at each position the mask lets through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoAccum;

impl Handle for NoAccum {}

/// The accumulator of an operation whose output holds `C` and whose result
/// holds `T`. Sealed.
///
/// [`NoAccum`], or a `&BinaryOp<X, Y, W>` that reads the output's entry as
/// its first input and the result's as its second, `c = accum(c, t)`, and
/// writes `W` into the output; `op.typecast()` lets GraphBLAS cast at each
/// of the three.
///
/// Where only the result has an entry the accumulator is not called: the
/// entry is cast straight to the output's type, which is why every
/// operation also requires its result to convert to the output.
pub trait Accumulates<C, T>: Handle {
    /// The C `accum` argument: null for [`NoAccum`].
    #[doc(hidden)]
    fn raw(
        self,
        _: Token,
    ) -> GrB_BinaryOp;
}

impl<C, T> Accumulates<C, T> for NoAccum {
    fn raw(
        self,
        _: Token,
    ) -> GrB_BinaryOp {
        null_mut()
    }
}

impl<X, Y, Z> Handle for &BinaryOp<X, Y, Z> {}
impl<X, Y, Z> Handle for &Lazy<BinaryOp<X, Y, Z>> {}

impl<X: Accepts<C>, Y: Accepts<T>, W: Produces<C>, C, T> Accumulates<C, T> for &BinaryOp<X, Y, W> {
    fn raw(
        self,
        _: Token,
    ) -> GrB_BinaryOp {
        self.as_raw()
    }
}

/// A built-in or [`user_ops!`](crate::user_ops) operator, a [`Lazy`]
/// static: a generic slot does not dereference it the way a `&BinaryOp`
/// parameter would.
impl<X: Accepts<C>, Y: Accepts<T>, W: Produces<C>, C, T> Accumulates<C, T>
    for &Lazy<BinaryOp<X, Y, W>>
{
    fn raw(
        self,
        _: Token,
    ) -> GrB_BinaryOp {
        self.as_raw()
    }
}
