//! Index selection for `assign` and `extract`.

use std::ops::{Bound, RangeBounds};

use crate::sys::{self, GrB_Index};

/// Which rows (or columns, or vector positions) an `assign` / `extract`
/// touches: every index, an explicit list, or a contiguous range.
///
/// Lists may be unsorted and may repeat. Strided ranges (`GxB_STRIDE`,
/// `GxB_BACKWARDS`) are not offered.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Indices<'a> {
    /// `GrB_ALL`.
    All,
    /// An explicit index list.
    List(&'a [GrB_Index]),
    /// A contiguous range, made by [`Indices::range`]: `GxB_RANGE`, with
    /// no list to allocate.
    Range(IndexRange),
}

/// A contiguous range of indices, kept as Rust's bounds until the
/// dimension it spans is known. Made by [`Indices::range`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexRange {
    start: Bound<GrB_Index>,
    end: Bound<GrB_Index>,
}

impl Indices<'_> {
    /// The indices of a Rust range: `2..5`, `2..=4`, `3..` (to the end of
    /// the dimension) or `..`. An index past the dimension is an
    /// [`IndexOutOfBounds`](crate::ErrorKind::IndexOutOfBounds) error of
    /// the call, as in a list; an empty range selects nothing.
    pub fn range(range: impl RangeBounds<GrB_Index>) -> Self {
        Self::Range(IndexRange {
            start: range.start_bound().cloned(),
            end: range.end_bound().cloned(),
        })
    }

    /// The `(I, ni)` pair the C API takes; `dim` gives the dimension `All`
    /// and an open-ended range span, queried only for them.
    pub(crate) fn raw(
        self,
        dim: impl FnOnce() -> GrB_Index,
    ) -> RawIndices {
        match self {
            Self::All => RawIndices {
                // SAFETY: a by-value read of a pointer `GrB_init` set and
                // nothing writes afterwards.
                list: unsafe { sys::GrB_ALL },
                len: dim(),
                bounds: [0; 2],
            },
            Self::List(list) => RawIndices {
                list: list.as_ptr(),
                len: list.len() as GrB_Index,
                bounds: [0; 2],
            },
            Self::Range(range) => RawIndices {
                list: std::ptr::null(),
                len: sys::GxB_RANGE,
                bounds: range.inclusive_bounds(dim),
            },
        }
    }
}

impl IndexRange {
    /// `[first, last]`, both included, as `GxB_RANGE` reads them; an empty
    /// range is `[1, 0]`, which GraphBLAS takes as zero indices.
    fn inclusive_bounds(
        self,
        dim: impl FnOnce() -> GrB_Index,
    ) -> [GrB_Index; 2] {
        const EMPTY: [GrB_Index; 2] = [1, 0];
        let first = match self.start {
            Bound::Included(first) => first,
            Bound::Excluded(before) => match before.checked_add(1) {
                Some(first) => first,
                None => return EMPTY,
            },
            Bound::Unbounded => 0,
        };
        let last = match self.end {
            Bound::Included(last) => last,
            Bound::Excluded(end) => match end.checked_sub(1) {
                Some(last) => last,
                None => return EMPTY,
            },
            Bound::Unbounded => match dim().checked_sub(1) {
                Some(last) => last,
                None => return EMPTY,
            },
        };
        if first > last { EMPTY } else { [first, last] }
    }
}

/// An index selection as the C API takes it. A range points into
/// `bounds`, so the value has to stay in place while the call runs: bind
/// it to a local and pass [`as_ptr`](Self::as_ptr) and [`len`](Self::len).
pub struct RawIndices {
    /// The list, `GrB_ALL`, or null for a range.
    list: *const GrB_Index,
    /// The list's length, the dimension for `GrB_ALL`, or `GxB_RANGE`.
    len: GrB_Index,
    bounds: [GrB_Index; 2],
}

impl RawIndices {
    /// `I`: valid for as long as `self` is borrowed.
    pub const fn as_ptr(&self) -> *const GrB_Index {
        if self.list.is_null() {
            self.bounds.as_ptr()
        } else {
            self.list
        }
    }

    /// `ni`.
    pub const fn len(&self) -> GrB_Index {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::Indices;

    fn bounds(
        indices: Indices<'_>,
        dim: u64,
    ) -> [u64; 2] {
        let Indices::Range(range) = indices else {
            panic!("not a range")
        };
        range.inclusive_bounds(|| dim)
    }

    #[test]
    fn rust_ranges_become_inclusive_bounds() {
        assert_eq!(bounds(Indices::range(2..5), 9), [2, 4]);
        assert_eq!(bounds(Indices::range(2..=4), 9), [2, 4]);
        assert_eq!(bounds(Indices::range(3..), 9), [3, 8]);
        assert_eq!(bounds(Indices::range(..), 9), [0, 8]);
        assert_eq!(bounds(Indices::range(..2), 9), [0, 1]);
    }

    #[test]
    #[allow(
        clippy::reversed_empty_ranges,
        reason = "a reversed range is one of the cases"
    )]
    fn empty_ranges_select_nothing() {
        for empty in [
            bounds(Indices::range(0..0), 9),
            bounds(Indices::range(5..5), 9),
            bounds(Indices::range(5..2), 9),
            bounds(Indices::range(..), 0),
            bounds(Indices::range(3..), 0),
        ] {
            assert_eq!(empty, [1, 0]);
        }
    }
}
