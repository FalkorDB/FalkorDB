//! [`Vector<T>`] and every operation whose output is a vector, mirroring
//! [`matrix`](crate::matrix) one for one, plus `mxv` and `vxm`.

use std::{
    fmt,
    marker::PhantomData,
    mem::{MaybeUninit, forget},
    ptr::null_mut,
};

use crate::{
    Result, Scalar,
    error::{check, expect_success},
    frozen::{Freezable, Frozen},
    handle::{self, run},
    index::Indices,
    init::{self, WaitMode},
    mask::{Desc, Mask, MaskMode, Transposes, descriptor},
    operand::{Accumulates, MatrixInput, Operand, Output},
    ops::{BinaryOp, IndexUnaryOp, Monoid, Semiring, UnaryOp, op_or_null},
    sealed::{Sealed, Token},
    settings::{IntegerWidth, Sparsity},
    sys::{self, GrB_Index, GrB_Info, GrB_Vector, GxB_Option_Field},
    types::{Accepts, BuiltinType, Domain, GrbType, PassesThrough, Produces},
};

/// `GrB_Vector_size` on a raw handle.
fn raw_size(v: GrB_Vector) -> GrB_Index {
    let mut n = 0;
    // SAFETY: a live vector and a valid out-pointer.
    let info = unsafe { sys::GrB_Vector_size(&raw mut n, v) };
    expect_success(info, "GrB_Vector_size");
    n
}

/// An owned `GrB_Vector` whose entries are `T`. See [`Matrix`] for the
/// contract on `T` and on `&self` methods.
pub struct Vector<T> {
    raw: GrB_Vector,
    _elem: PhantomData<T>,
}

// SAFETY: a GraphBLAS handle is not tied to the thread that created it; the
// wrapper holds nothing else. Deliberately not `Sync`.
unsafe impl<T: Send> Send for Vector<T> {}

impl<T> Sealed for Vector<T> {}

// SAFETY: as for `Matrix<T>`: with nothing pending, every `&self` method and
// every input or mask slot only reads the vector.
unsafe impl<T: GrbType> Freezable for Vector<T> {
    unsafe fn materialize(&self) -> Result<()> {
        handle::wait(self.raw, WaitMode::Materialize)
    }
}

impl<T: GrbType> Vector<T> {
    /// An empty vector of length `size`.
    ///
    /// # Errors
    ///
    /// Size over `GrB_INDEX_MAX + 1`, out of memory, not initialised.
    pub fn new(size: GrB_Index) -> Result<Self> {
        init::ensure_initialized()?;
        let mut raw = null_mut();
        // SAFETY: a valid out-pointer and a live type handle.
        check(unsafe { sys::GrB_Vector_new(&raw mut raw, T::grb_type(), size) })?;
        // SAFETY: just created with `T`'s type; owned here from now on.
        Ok(unsafe { Self::from_raw(raw) })
    }

    /// Take ownership of a raw handle.
    ///
    /// # Safety
    ///
    /// `raw` is a live, non-null vector whose GraphBLAS type is `T`'s, and
    /// nothing else uses or frees it afterwards: the result owns it alone.
    pub unsafe fn from_raw(raw: GrB_Vector) -> Self {
        debug_assert!(!raw.is_null());
        Self {
            raw,
            _elem: PhantomData,
        }
    }

    /// Take ownership of a raw handle if its element type is `T`'s;
    /// otherwise hand it back untouched. For a handle another library made,
    /// where the type is that library's promise and not this crate's.
    ///
    /// # Safety
    ///
    /// `raw` is a live, non-null vector and nothing else uses or frees it
    /// afterwards.
    ///
    /// # Errors
    ///
    /// `Err(raw)` when the element type is not `T`'s.
    pub unsafe fn try_from_raw(raw: GrB_Vector) -> std::result::Result<Self, GrB_Vector> {
        if handle::has_type(raw, T::grb_type()) {
            // SAFETY: live and owned by the caller's promise; of `T`'s type
            // by the check.
            Ok(unsafe { Self::from_raw(raw) })
        } else {
            Err(raw)
        }
    }

    /// Give up ownership; the caller must free the handle with GraphBLAS.
    #[must_use]
    pub const fn into_raw(self) -> GrB_Vector {
        let raw = self.raw;
        forget(self);
        raw
    }

    /// The raw handle, still owned here. For the LAGraph wrapper and for the
    /// engine's domain wrapper while it migrates; not for new code.
    #[must_use]
    pub const fn as_raw(&self) -> GrB_Vector {
        self.raw
    }

    #[must_use]
    pub fn size(&self) -> GrB_Index {
        raw_size(self.raw)
    }

    /// Number of stored entries. Finishes pending work first.
    ///
    /// # Errors
    ///
    /// Out of memory while finishing the pending work, the one way it can
    /// fail; the vector is unusable afterwards (GraphBLAS frees its content).
    pub fn nvals(&self) -> Result<GrB_Index> {
        let mut n = 0;
        // SAFETY: a live vector and a valid out-pointer.
        check(unsafe { sys::GrB_Vector_nvals(&raw mut n, self.raw) })?;
        Ok(n)
    }

    /// A copy, pending work included.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn dup(&self) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: a valid out-pointer and a live vector.
        handle::check_read(unsafe { sys::GrB_Vector_dup(&raw mut raw, self.raw) })?;
        // SAFETY: a fresh vector of `T`'s type, owned here from now on.
        Ok(unsafe { Self::from_raw(raw) })
    }

    /// Remove every entry.
    ///
    /// # Errors
    ///
    /// Never in practice.
    pub fn clear(&mut self) -> Result<()> {
        // SAFETY: a live vector.
        self.check(unsafe { sys::GrB_Vector_clear(self.raw) })
    }

    /// Change the length, dropping entries that fall outside.
    ///
    /// # Errors
    ///
    /// Size over `GrB_INDEX_MAX + 1`, out of memory.
    pub fn resize(
        &mut self,
        size: GrB_Index,
    ) -> Result<()> {
        // SAFETY: a live vector.
        self.check(unsafe { sys::GrB_Vector_resize(self.raw, size) })
    }

    /// Finish pending work.
    ///
    /// # Errors
    ///
    /// Out of memory while assembling.
    pub fn wait(
        &mut self,
        mode: WaitMode,
    ) -> Result<()> {
        handle::wait(self.raw, mode)
    }

    /// Give up write access for a handle that can be cloned and read from
    /// several threads; see [`Matrix::freeze`](crate::Matrix::freeze).
    #[must_use]
    pub fn freeze(self) -> Frozen<Self> {
        Frozen::new(self)
    }

    /// Whether the vector has pending work.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        handle::is_pending(self.raw)
    }

    /// `w(i) = x`.
    ///
    /// # Errors
    ///
    /// Index out of range, out of memory.
    pub fn set_element(
        &mut self,
        i: GrB_Index,
        x: T,
    ) -> Result<()> {
        // SAFETY: a live vector of `T`'s type.
        self.check(unsafe { T::vector_set_element(self.raw, x, i) })
    }

    /// Delete the entry at `i` if there is one.
    ///
    /// # Errors
    ///
    /// Index out of range.
    pub fn remove_element(
        &mut self,
        i: GrB_Index,
    ) -> Result<()> {
        // SAFETY: a live vector.
        self.check(unsafe { sys::GrB_Vector_removeElement(self.raw, i) })
    }

    /// The entry at `i`, or `None` when there is none. Finishes pending work
    /// first.
    ///
    /// # Errors
    ///
    /// Index out of range.
    pub fn extract_element(
        &self,
        i: GrB_Index,
    ) -> Result<Option<T>> {
        let mut x = MaybeUninit::<T>::uninit();
        // SAFETY: a live vector of `T`'s type and room for one `T`.
        let info = unsafe { T::vector_extract_element(x.as_mut_ptr(), self.raw, i) };
        match info {
            // SAFETY: GraphBLAS wrote the value on success.
            GrB_Info::GrB_SUCCESS => Ok(Some(unsafe { x.assume_init() })),
            GrB_Info::GrB_NO_VALUE => Ok(None),
            other => handle::check_read(other).map(|()| None),
        }
    }

    /// Whether an entry is stored at `i`; never reads the value. Pending
    /// work may not be visible.
    ///
    /// # Errors
    ///
    /// Index out of range.
    pub fn contains(
        &self,
        i: GrB_Index,
    ) -> Result<bool> {
        // SAFETY: a live vector.
        match unsafe { sys::GxB_Vector_isStoredElement(self.raw, i) } {
            GrB_Info::GrB_SUCCESS => Ok(true),
            GrB_Info::GrB_NO_VALUE => Ok(false),
            other => handle::check_read(other).map(|()| false),
        }
    }

    /// Bulk-load `w(indices[k]) = values[k]` into an empty vector.
    /// Duplicates are combined with `dup`; with `dup = None` a duplicate is
    /// an error.
    ///
    /// # Panics
    ///
    /// If the two slices differ in length.
    ///
    /// # Errors
    ///
    /// The vector is not empty, an index is out of range, a duplicate with
    /// no `dup`, out of memory.
    pub fn build(
        &mut self,
        indices: &[GrB_Index],
        values: &[T],
        dup: Option<&BinaryOp<T, T, T>>,
    ) -> Result<()> {
        assert_eq!(
            indices.len(),
            values.len(),
            "indices and values differ in length"
        );
        // SAFETY: a live vector of `T`'s type; two slices of the stated
        // length that outlive the call.
        self.check(unsafe {
            T::vector_build(
                self.raw,
                indices.as_ptr(),
                values.as_ptr(),
                indices.len() as GrB_Index,
                op_or_null(dup),
            )
        })
    }

    /// Bulk-load the pattern `indices` with every entry equal to `value`, as
    /// an iso vector. Duplicates are allowed.
    ///
    /// # Errors
    ///
    /// The vector is not empty, an index is out of range, out of memory.
    pub fn build_iso(
        &mut self,
        indices: &[GrB_Index],
        value: T,
    ) -> Result<()> {
        let scalar = Scalar::from_value(value)?;
        // SAFETY: a live vector of `T`'s type, a live scalar of the same
        // type, a slice of the stated length that outlives the call.
        self.check(unsafe {
            sys::GxB_Vector_build_Scalar(
                self.raw,
                indices.as_ptr(),
                scalar.as_raw(),
                indices.len() as GrB_Index,
            )
        })
    }

    /// Every stored entry as `(indices, values)`, in storage order, which
    /// is index order only when the vector is not jumbled. Finishes pending
    /// work first. See [`Matrix::extract_tuples`] on when to use it.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn extract_tuples(&self) -> Result<(Vec<GrB_Index>, Vec<T>)> {
        let capacity = handle::entry_count(self.nvals()?);
        let mut idx = Vec::with_capacity(capacity);
        let mut vals = Vec::<T>::with_capacity(capacity);
        let mut n = capacity as GrB_Index;
        // SAFETY: a live vector of `T`'s type and two buffers with room for
        // `n` entries; GraphBLAS writes at most `n` and stores how many.
        let info = unsafe {
            T::vector_extract_tuples(idx.as_mut_ptr(), vals.as_mut_ptr(), &raw mut n, self.raw)
        };
        handle::check_read(info)?;
        let n = handle::entry_count(n);
        debug_assert!(n <= capacity);
        // SAFETY: GraphBLAS initialised the first `n` elements of each.
        unsafe {
            idx.set_len(n);
            vals.set_len(n);
        }
        Ok((idx, vals))
    }

    /// Bytes GraphBLAS holds for this vector.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        handle::memory_usage(self.raw)
    }

    /// Whether the vector is iso (one shared value).
    #[must_use]
    pub fn is_iso(&self) -> bool {
        handle::is_iso(self.raw)
    }

    /// The current storage format.
    #[must_use]
    pub fn sparsity(&self) -> Sparsity {
        handle::sparsity(self.raw)
    }

    /// Pin or free the storage format.
    ///
    /// # Errors
    ///
    /// Never in practice.
    pub fn set_sparsity(
        &mut self,
        control: Sparsity,
    ) -> Result<()> {
        handle::set_sparsity(self.raw, control)
    }

    /// The width GraphBLAS actually uses for indices.
    #[must_use]
    pub fn index_width(&self) -> IntegerWidth {
        IntegerWidth::from_bits(self.get_i32(GxB_Option_Field::GxB_ROWINDEX_INTEGER_BITS))
    }

    /// `Ok` on success, else the error with this vector's message.
    pub(crate) fn check(
        &self,
        info: GrB_Info,
    ) -> Result<()> {
        handle::check(info, self.raw)
    }

    /// `GrB_Vector_get_INT32` for a field that cannot fail on a live handle.
    fn get_i32(
        &self,
        field: GxB_Option_Field,
    ) -> i32 {
        handle::get_i32(self.raw, field)
    }
}

impl<T> Drop for Vector<T> {
    fn drop(&mut self) {
        // SAFETY: `raw` is owned by this value and freed exactly once.
        let _ = unsafe { sys::GrB_Vector_free(&raw mut self.raw) };
    }
}

impl<T: GrbType> fmt::Debug for Vector<T> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "Vector<{}>({} @ {:p})", T::NAME, self.size(), self.raw)
    }
}

// ───────────────────────────── operations ─────────────────────────────

/// `w<mask> = accum(w, A * u)` over `semiring`; types as in
/// [`matrix::mxm`](crate::matrix::mxm).
///
/// `A` is the first input; `a.t()` uses `Aᵀ`.
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn mxv<'a, Out, Acc, In, A, U, C, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    semiring: &Semiring<X, Y, Z>,
    a: In,
    u: U,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    In: MatrixInput<'a, Elem = A>,
    A: GrbType,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    X: Accepts<A>,
    Y: Accepts<U::Elem>,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::first(a.transposed(Token));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles whose types match the semiring's domains, or
        // cast to them by GraphBLAS's rule; aliasing allowed.
        unsafe {
            sys::GrB_mxv(
                w,
                m,
                accum.raw(Token),
                semiring.as_raw(),
                a.raw(Token),
                u.raw(w, Token),
                d,
            )
        }
    })
}

/// `w<mask> = accum(w, u * A)` over `semiring`; types as in
/// [`matrix::mxm`](crate::matrix::mxm).
///
/// `A` is the second input; `a.t()` uses `Aᵀ`, setting `GrB_INP1`, the
/// slot it is in.
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn vxm<'a, Out, Acc, In, U, A, C, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    semiring: &Semiring<X, Y, Z>,
    u: U,
    a: In,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    In: MatrixInput<'a, Elem = A>,
    A: GrbType,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    X: Accepts<U::Elem>,
    Y: Accepts<A>,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::both(false, a.transposed(Token));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: as in `mxv`.
        unsafe {
            sys::GrB_vxm(
                w,
                m,
                accum.raw(Token),
                semiring.as_raw(),
                u.raw(w, Token),
                a.raw(Token),
                d,
            )
        }
    })
}

/// `w<mask> = accum(w, u ⊕ v)`: set union; see
/// [`matrix::ewise_add`](crate::matrix::ewise_add).
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn ewise_add<'a, Out, Acc, U, V, C, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    op: &BinaryOp<X, Y, Z>,
    u: U,
    v: V,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    V: Operand<'a, C, GrB_Vector>,
    X: Accepts<U::Elem> + PassesThrough<U::Elem, Z>,
    Y: Accepts<V::Elem> + PassesThrough<V::Elem, Z>,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles of one element type, or cast to the
        // operator's by GraphBLAS's rule; aliasing allowed.
        unsafe {
            sys::GrB_Vector_eWiseAdd_BinaryOp(
                w,
                m,
                accum.raw(Token),
                op.as_raw(),
                u.raw(w, Token),
                v.raw(w, Token),
                d,
            )
        }
    })
}

/// `w<mask> = accum(w, u ⊗ v)`: set intersection; see
/// [`matrix::ewise_mult`](crate::matrix::ewise_mult).
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn ewise_mult<'a, Out, Acc, U, V, C, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    op: &BinaryOp<X, Y, Z>,
    u: U,
    v: V,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    V: Operand<'a, C, GrB_Vector>,
    X: Accepts<U::Elem>,
    Y: Accepts<V::Elem>,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles whose types match the operator's domains, or
        // cast to them by GraphBLAS's rule; aliasing allowed.
        unsafe {
            sys::GrB_Vector_eWiseMult_BinaryOp(
                w,
                m,
                accum.raw(Token),
                op.as_raw(),
                u.raw(w, Token),
                v.raw(w, Token),
                d,
            )
        }
    })
}

/// `w<mask> = accum(w, op(u))`. With `u = Itself`, no mask and no
/// accumulator, GraphBLAS rewrites the values in place.
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn apply<'a, Out, Acc, U, C, X, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    op: &UnaryOp<X, Z>,
    u: U,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    X: Accepts<U::Elem>,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles whose types match the operator's domains, or
        // cast to them by GraphBLAS's rule; aliasing allowed.
        unsafe { sys::GrB_Vector_apply(w, m, accum.raw(Token), op.as_raw(), u.raw(w, Token), d) }
    })
}

/// `w<mask> = accum(w, op(u, i, 0, y))`.
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn apply_index<'a, Out, Acc, U, C, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    op: &IndexUnaryOp<X, Y, Z>,
    u: U,
    y: Y,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, Z::Declared>,
    C: GrbType,
    U: Operand<'a, C, GrB_Vector>,
    X: Accepts<U::Elem>,
    Y: GrbType,
    Z: Produces<C> + Domain,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles whose types match the operator's domains, or
        // cast to them by GraphBLAS's rule, `y` passed through the entry
        // point of its own type; aliasing allowed.
        unsafe { Y::vector_apply_index(w, m, accum.raw(Token), op.as_raw(), u.raw(w, Token), y, d) }
    })
}

/// `w<mask> = accum(w, u[op(u, i, 0, y)])`: keep the entries the predicate
/// accepts, values unchanged. As for
/// [`matrix::select`](crate::matrix::select), the predicate may be
/// `op.typecast()`.
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn select<'a, Out, Acc, T, U, X, Y, Z>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    op: &IndexUnaryOp<X, Y, Z>,
    u: U,
    y: Y,
    desc: Desc,
) -> Result<()>
where
    Out: Output<T, GrB_Vector>,
    Acc: Accumulates<T, T>,
    T: GrbType,
    U: Operand<'a, T, GrB_Vector, Elem = T>,
    X: Accepts<T>,
    Y: GrbType,
    Z: Produces<bool>,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: as in `apply_index`.
        unsafe { Y::vector_select(w, m, accum.raw(Token), op.as_raw(), u.raw(w, Token), y, d) }
    })
}

/// `w<mask>(indices) = accum(w(indices), x)`.
///
/// # Errors
///
/// Index out of range, out of memory.
pub fn assign_scalar<Out, Acc, T>(
    w: Out,
    mask: Mask<'_, GrB_Vector>,
    accum: Acc,
    x: T,
    indices: Indices<'_>,
    desc: Desc,
) -> Result<()>
where
    T: GrbType,
    Out: Output<T, GrB_Vector>,
    Acc: Accumulates<T, T>,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    let indices = indices.raw(|| raw_size(w));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: a live vector of `T`'s type; an index list that outlives
        // the call.
        unsafe {
            T::vector_assign_scalar(
                w,
                m,
                accum.raw(Token),
                x,
                indices.as_ptr(),
                indices.len(),
                d,
            )
        }
    })
}

/// `w<mask>(indices) = accum(w(indices), u)` (`GrB_Vector_assign`).
///
/// # Errors
///
/// Dimension mismatch, index out of range, out of memory.
pub fn assign<'a, Out, Acc, T, U>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    u: U,
    indices: Indices<'_>,
    desc: Desc,
) -> Result<()>
where
    Out: Output<T, GrB_Vector>,
    Acc: Accumulates<T, T>,
    T: GrbType,
    U: Operand<'a, T, GrB_Vector, Elem = T>,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    let indices = indices.raw(|| raw_size(w));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles of one element type; an index list that
        // outlives the call; aliasing allowed.
        unsafe {
            sys::GrB_Vector_assign(
                w,
                m,
                accum.raw(Token),
                u.raw(w, Token),
                indices.as_ptr(),
                indices.len(),
                d,
            )
        }
    })
}

/// `w<mask> = accum(w, u(indices))`: a sub-vector (`GrB_Vector_extract`).
///
/// # Errors
///
/// Dimension mismatch, index out of range, out of memory.
pub fn extract<'a, Out, Acc, T, U>(
    w: Out,
    mask: Mask<'a, GrB_Vector>,
    accum: Acc,
    u: U,
    indices: Indices<'_>,
    desc: Desc,
) -> Result<()>
where
    Out: Output<T, GrB_Vector>,
    Acc: Accumulates<T, T>,
    T: GrbType,
    U: Operand<'a, T, GrB_Vector, Elem = T>,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    // `All` spans the input's size.
    let u_raw = u.raw(w, Token);
    let indices = indices.raw(|| raw_size(u_raw));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles of one element type; an index list that
        // outlives the call; aliasing allowed.
        unsafe {
            sys::GrB_Vector_extract(
                w,
                m,
                accum.raw(Token),
                u_raw,
                indices.as_ptr(),
                indices.len(),
                d,
            )
        }
    })
}

/// `c = accum(c, ⊕ u)`: fold every entry of `u` with `monoid` into the
/// scalar `c`; see [`matrix::reduce`](crate::matrix::reduce).
///
/// # Errors
///
/// Out of memory.
pub fn reduce<Acc, U, C, M>(
    c: &mut C,
    accum: Acc,
    monoid: &Monoid<M>,
    u: &Vector<U>,
    desc: Desc,
) -> Result<()>
where
    C: GrbType,
    M: Accepts<U> + Produces<C> + Domain,
    Acc: Accumulates<C, M::Declared>,
{
    let d = descriptor(MaskMode::NONE, Transposes::default(), desc);
    // SAFETY: `c` is a valid `C`, written through the entry point of its
    // own type; live handles whose types are the monoid's, or cast to it by
    // GraphBLAS's rule.
    check(unsafe { C::vector_reduce(c, accum.raw(Token), monoid.as_raw(), u.raw, d) })
}

/// `w<mask> = accum(w, (w's type) u)`: copy `u` into `w`, converting the
/// element type; see [`matrix::cast`](crate::matrix::cast).
///
/// # Errors
///
/// Dimension mismatch, out of memory.
pub fn cast<Out, Acc, U, C>(
    w: Out,
    mask: Mask<'_, GrB_Vector>,
    accum: Acc,
    u: &Vector<U>,
    desc: Desc,
) -> Result<()>
where
    Out: Output<C, GrB_Vector>,
    Acc: Accumulates<C, C>,
    U: BuiltinType,
    C: BuiltinType,
{
    let w = w.raw(Token);
    let transposes = Transposes::default();
    let indices = Indices::All.raw(|| raw_size(w));
    run(w, &mask, transposes, desc, |w, m, d| {
        // SAFETY: live handles of built-in types, which GraphBLAS casts
        // between; `GrB_ALL` with the output's size.
        unsafe {
            sys::GrB_Vector_assign(
                w,
                m,
                accum.raw(Token),
                u.raw,
                indices.as_ptr(),
                indices.len(),
                d,
            )
        }
    })
}
