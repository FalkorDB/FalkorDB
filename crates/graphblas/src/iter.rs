//! Walking a matrix's entries row by row, and a vector's in index order.
//!
//! The iterators wrap `GxB_Iterator`. Attaching one copies the object's
//! array pointers into the iterator (`GB_Iterator_attach.c`), so the object
//! must stay alive and unchanged while the iterator lives. Each iterator
//! therefore holds its object either by borrow (`&Matrix<T>`) or by an owned
//! [`Frozen`] clone, which nothing can write. The owned form is for callers
//! that keep an iterator across calls, such as a query runtime's operators.
//!
//! Attaching finishes the object's pending work first, if it has any. A
//! frozen object has none once [`Frozen::read`] has succeeded, which is why
//! the frozen forms return a `Result`: they read first, and the attach that
//! follows only reads.
//!
//! Prefer whole-matrix operations (`mxm`, `select`, `reduce`, ...) where
//! one exists; these are for work that is per entry by nature.

use std::{
    marker::PhantomData,
    ops::{Bound, RangeBounds},
    ptr::null_mut,
};

use crate::{
    Frozen, GrbType, Matrix, Result, Vector,
    error::{Error, check},
    matrix::raw_nrows,
    sys::{self, GrB_Index, GrB_Info, GrB_Matrix, GrB_Vector, GxB_Iterator},
};

/// A fresh, unattached `GxB_Iterator`.
fn new_iterator() -> Result<GxB_Iterator> {
    let mut iterator = null_mut();
    // SAFETY: a valid out-pointer.
    check(unsafe { sys::GxB_Iterator_new(&raw mut iterator) })?;
    Ok(iterator)
}

/// Free an iterator made by [`new_iterator`]; null is skipped.
fn free_iterator(iterator: &mut GxB_Iterator) {
    if !iterator.is_null() {
        // SAFETY: a live iterator, freed once: GraphBLAS nulls the handle.
        let info = unsafe { sys::GxB_Iterator_free(iterator) };
        debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
    }
}

/// The inclusive row span of `rows`, or `None` when it holds no row.
fn inclusive_span(rows: &impl RangeBounds<GrB_Index>) -> Option<(GrB_Index, GrB_Index)> {
    let first = match rows.start_bound() {
        Bound::Included(&row) => row,
        Bound::Excluded(&row) => row.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let last = match rows.end_bound() {
        Bound::Included(&row) => row,
        Bound::Excluded(&row) => row.checked_sub(1)?,
        Bound::Unbounded => GrB_Index::MAX,
    };
    (first <= last).then_some((first, last))
}

/// The entries of a matrix's rows, as `(row, col, value)` in row-major
/// order, within a row range that [`seek`](Self::seek) can move.
///
/// `S` is how the matrix is held: `&Matrix<T>` from
/// [`Matrix::row_iter`], or a [`FrozenMatrix<T>`](crate::FrozenMatrix) clone from
/// [`Frozen::row_iter`].
///
/// The iterator starts detached, with no `GxB_Iterator` behind it, and
/// yields nothing until a `seek` to a non-empty range attaches one. The
/// attach and the matching free cost far more than scanning a short row, so
/// a caller that knows a range is empty can skip it, and a caller that scans
/// many rows of one matrix reuses one attached iterator through `seek`.
///
/// A row iterator needs a matrix stored by row. One stored by column, which
/// every `n x 1` matrix is unless told otherwise, fails the first `seek`
/// with [`NotImplemented`](crate::ErrorKind::NotImplemented); set
/// [`Orientation::ByRow`](crate::Orientation::ByRow) on it first.
///
/// ```
/// # use graphblas::*;
/// # unsafe { init(None) }.unwrap();
/// let mut m = Matrix::<u64>::new(3, 3)?;
/// m.set_element(2, 0, 20)?;
/// m.set_element(0, 1, 1)?;
/// let entries: Vec<_> = m.rows(..)?.collect();
/// assert_eq!(entries, [(0, 1, 1), (2, 0, 20)]);
/// # Ok::<(), Error>(())
/// ```
///
/// The iterator points into the matrix's arrays, so the matrix cannot be
/// written while one is alive:
///
/// ```compile_fail,E0502
/// # use graphblas::*;
/// let mut m = Matrix::<u64>::new(3, 3).unwrap();
/// let rows = m.rows(..).unwrap();
/// m.set_element(0, 0, 1).unwrap();
/// drop(rows);
/// ```
pub struct RowIter<S, T> {
    /// Keeps the matrix alive and unwritten; read through `matrix` only.
    _source: S,
    matrix: GrB_Matrix,
    /// Its row count, fixed while the iterator holds it.
    nrows: GrB_Index,
    /// Null until the first `seek` to a non-empty range.
    iterator: GxB_Iterator,
    /// The last row of the current range, inclusive.
    last_row: GrB_Index,
    /// No entry left in the current range.
    depleted: bool,
    _elem: PhantomData<fn() -> T>,
}

// SAFETY: the iterator's state is plain data plus pointers into the
// matrix, and the matrix is kept by `S`: sending the iterator is sending
// `S`. Not `Sync`: every method that reads takes `&mut self`.
unsafe impl<S: Send, T> Send for RowIter<S, T> {}

impl<S, T> Drop for RowIter<S, T> {
    fn drop(&mut self) {
        // Runs before `_source` is dropped, so the matrix outlives the
        // iterator that points into it.
        free_iterator(&mut self.iterator);
    }
}

impl<S, T: GrbType> RowIter<S, T> {
    fn detached(
        source: S,
        matrix: GrB_Matrix,
    ) -> Self {
        Self {
            _source: source,
            matrix,
            nrows: raw_nrows(matrix),
            iterator: null_mut(),
            last_row: 0,
            depleted: true,
            _elem: PhantomData,
        }
    }

    /// Attach the `GxB_Iterator`, if this is still detached.
    fn attach(&mut self) -> Result<()> {
        if !self.iterator.is_null() {
            return Ok(());
        }
        let mut iterator = new_iterator()?;
        // SAFETY: a live iterator and a live matrix that `_source` keeps
        // alive and unwritten for as long as the iterator exists.
        let info = unsafe { sys::GxB_rowIterator_attach(iterator, self.matrix, null_mut()) };
        if info != GrB_Info::GrB_SUCCESS {
            free_iterator(&mut iterator);
            let message = if info == GrB_Info::GrB_NOT_IMPLEMENTED {
                "a row iterator needs a matrix stored by row; this one is stored by column"
            } else {
                ""
            };
            return Err(Error::from_info(info, message.to_owned()));
        }
        self.iterator = iterator;
        Ok(())
    }

    /// Move to the first entry of `rows`: every entry in that range comes
    /// next, then nothing.
    ///
    /// An empty range, or one starting past the last row, attaches nothing,
    /// so it cannot fail; it only leaves the iterator with no entries.
    ///
    /// # Errors
    ///
    /// On the first `seek` to a non-empty range, while attaching: out of
    /// memory (creating the iterator, or finishing a borrowed matrix's
    /// pending work), or [`NotImplemented`](crate::ErrorKind::NotImplemented)
    /// for a matrix stored by column. A failed attach can be retried.
    pub fn seek(
        &mut self,
        rows: impl RangeBounds<GrB_Index>,
    ) -> Result<()> {
        // A range starting past the last row is empty too. It must not reach
        // GraphBLAS: `GxB_rowIterator_seekRow` casts the row to `int64_t`
        // (`GB_Iterator_rc_seek.c`), so a row from 2^63 up turns negative,
        // passes its bounds check and is read out of bounds.
        let Some((first_row, last_row)) =
            inclusive_span(&rows).filter(|&(first_row, _)| first_row < self.nrows)
        else {
            self.depleted = true;
            return Ok(());
        };
        self.attach()?;
        self.last_row = last_row.min(self.nrows - 1);
        // SAFETY: an attached iterator.
        let info = unsafe { sys::GxB_rowIterator_seekRow(self.iterator, first_row) };
        self.settle(info);
        Ok(())
    }

    /// After a move that returned `info`: step over empty rows still in
    /// range, then record whether an entry in range is under the iterator.
    fn settle(
        &mut self,
        mut info: GrB_Info,
    ) {
        // SAFETY: an attached iterator, for all three calls; `getRowIndex`
        // is only asked after a move that returned `GrB_NO_VALUE` or
        // `GrB_SUCCESS`, which leave it on a row.
        unsafe {
            while info == GrB_Info::GrB_NO_VALUE
                && sys::GxB_rowIterator_getRowIndex(self.iterator) < self.last_row
            {
                info = sys::GxB_rowIterator_nextRow(self.iterator);
            }
            debug_assert!(matches!(
                info,
                GrB_Info::GrB_SUCCESS | GrB_Info::GrB_NO_VALUE | GrB_Info::GxB_EXHAUSTED
            ));
            self.depleted = info != GrB_Info::GrB_SUCCESS
                || sys::GxB_rowIterator_getRowIndex(self.iterator) > self.last_row;
        }
    }

    /// The position under the iterator, then step past it.
    fn advance(&mut self) -> Option<(GrB_Index, GrB_Index)> {
        if self.depleted {
            return None;
        }
        // SAFETY: not depleted, so attached and on an entry in range.
        unsafe {
            let position = (
                sys::GxB_rowIterator_getRowIndex(self.iterator),
                sys::GxB_rowIterator_getColIndex(self.iterator),
            );
            if sys::GxB_rowIterator_nextCol(self.iterator) != GrB_Info::GrB_SUCCESS {
                let info = sys::GxB_rowIterator_nextRow(self.iterator);
                self.settle(info);
            }
            Some(position)
        }
    }

    /// The positions alone, `(row, col)`, without reading the values: for a
    /// matrix used as a pattern. Consumes entries from this iterator.
    pub const fn positions(&mut self) -> Positions<'_, S, T> {
        Positions(self)
    }
}

impl<S, T: GrbType> Iterator for RowIter<S, T> {
    type Item = (GrB_Index, GrB_Index, T);

    fn next(&mut self) -> Option<Self::Item> {
        if self.depleted {
            return None;
        }
        // SAFETY: not depleted, so attached and on an entry of a `T`
        // matrix; the value is read before `advance` moves on.
        let value = unsafe { T::iterator_get(self.iterator) };
        let (row, col) = self.advance()?;
        Some((row, col, value))
    }
}

/// The `(row, col)` positions of a [`RowIter`], from
/// [`RowIter::positions`].
pub struct Positions<'a, S, T>(&'a mut RowIter<S, T>);

impl<S, T: GrbType> Iterator for Positions<'_, S, T> {
    type Item = (GrB_Index, GrB_Index);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.advance()
    }
}

impl<T: GrbType> Matrix<T> {
    /// A detached [`RowIter`] over this matrix: it yields nothing until a
    /// [`seek`](RowIter::seek).
    #[must_use]
    pub fn row_iter(&self) -> RowIter<&Self, T> {
        RowIter::detached(self, self.as_raw())
    }

    /// The entries of `rows`. Finishes the matrix's pending work, if any.
    ///
    /// # Errors
    ///
    /// As [`RowIter::seek`].
    pub fn rows(
        &self,
        rows: impl RangeBounds<GrB_Index>,
    ) -> Result<RowIter<&Self, T>> {
        let mut iter = self.row_iter();
        iter.seek(rows)?;
        Ok(iter)
    }
}

impl<T: GrbType> Frozen<Matrix<T>> {
    /// A detached [`RowIter`] that owns a clone of this matrix, so it can
    /// outlive `self`.
    ///
    /// # Errors
    ///
    /// As [`Frozen::read`]: the matrix is read here, so that attaching
    /// later only reads.
    pub fn row_iter(&self) -> Result<RowIter<Self, T>> {
        let raw = self.read()?.as_raw();
        Ok(RowIter::detached(self.clone(), raw))
    }

    /// The entries of `rows`, through an iterator that owns a clone of this
    /// matrix.
    ///
    /// # Errors
    ///
    /// As [`Frozen::read`] and [`RowIter::seek`].
    pub fn rows(
        &self,
        rows: impl RangeBounds<GrB_Index>,
    ) -> Result<RowIter<Self, T>> {
        let mut iter = self.row_iter()?;
        iter.seek(rows)?;
        Ok(iter)
    }
}

/// The entries of a vector, as `(index, value)` in index order.
///
/// `S` is how the vector is held: `&Vector<T>` from [`Vector::entries`], or
/// a [`FrozenVector<T>`](crate::FrozenVector) clone from [`Frozen::entries`].
pub struct VectorIter<S, T> {
    /// Keeps the vector alive and unwritten.
    _source: S,
    iterator: GxB_Iterator,
    depleted: bool,
    _elem: PhantomData<fn() -> T>,
}

// SAFETY: as for `RowIter`.
unsafe impl<S: Send, T> Send for VectorIter<S, T> {}

impl<S, T> Drop for VectorIter<S, T> {
    fn drop(&mut self) {
        free_iterator(&mut self.iterator);
    }
}

impl<S, T: GrbType> VectorIter<S, T> {
    fn new(
        source: S,
        vector: GrB_Vector,
    ) -> Result<Self> {
        let mut iterator = new_iterator()?;
        // SAFETY: a live iterator and a live vector that `source` keeps
        // alive and unwritten for as long as the iterator exists; `seek` is
        // only called once attached.
        let info = unsafe {
            let info = sys::GxB_Vector_Iterator_attach(iterator, vector, null_mut());
            if info == GrB_Info::GrB_SUCCESS {
                sys::GxB_Vector_Iterator_seek(iterator, 0)
            } else {
                free_iterator(&mut iterator);
                return Err(Error::from_info(info, String::new()));
            }
        };
        debug_assert!(matches!(
            info,
            GrB_Info::GrB_SUCCESS | GrB_Info::GxB_EXHAUSTED
        ));
        Ok(Self {
            _source: source,
            iterator,
            depleted: info != GrB_Info::GrB_SUCCESS,
            _elem: PhantomData,
        })
    }
}

impl<S, T: GrbType> Iterator for VectorIter<S, T> {
    type Item = (GrB_Index, T);

    fn next(&mut self) -> Option<Self::Item> {
        if self.depleted {
            return None;
        }
        // SAFETY: not depleted, so on an entry of a `T` vector.
        unsafe {
            let entry = (
                sys::GxB_Vector_Iterator_getIndex(self.iterator),
                T::iterator_get(self.iterator),
            );
            let info = sys::GxB_Vector_Iterator_next(self.iterator);
            debug_assert!(matches!(
                info,
                GrB_Info::GrB_SUCCESS | GrB_Info::GxB_EXHAUSTED
            ));
            self.depleted = info != GrB_Info::GrB_SUCCESS;
            Some(entry)
        }
    }
}

impl<T: GrbType> Vector<T> {
    /// The entries, in index order. Finishes the vector's pending work, if
    /// any.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn entries(&self) -> Result<VectorIter<&Self, T>> {
        VectorIter::new(self, self.as_raw())
    }
}

impl<T: GrbType> Frozen<Vector<T>> {
    /// The entries, in index order, through an iterator that owns a clone
    /// of this vector.
    ///
    /// # Errors
    ///
    /// As [`Frozen::read`], and out of memory.
    pub fn entries(&self) -> Result<VectorIter<Self, T>> {
        let raw = self.read()?.as_raw();
        VectorIter::new(self.clone(), raw)
    }
}
