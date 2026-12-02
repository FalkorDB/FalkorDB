//! A dense array out of a vector: `GxB_Vector_unload`.
//!
//! [`Vector::unload`] moves a dense vector's values out in O(1) as an
//! [`Unloaded<T>`], a `[T]` the caller reads and writes in place. The
//! array stays GraphBLAS's memory: whoever allocated it, from whichever
//! arena, GraphBLAS frees it. [`Unloaded::into_vector`] moves it back
//! into a vector in O(1), and dropping it frees it.
//!
//! # How the memory goes back
//!
//! An unloaded array is always kept next to an empty vector, its *home*:
//! for [`Vector::unload`] the vector it came from, which unloading leaves
//! empty. Freeing the array is loading it back into the home with the
//! `handling` code GraphBLAS reported, then freeing the home: GraphBLAS
//! then frees the array as it would have, or not at all when the array was
//! read-only (shared with whoever loaded it that way). Nothing is
//! allocated on the way back, so dropping cannot fail.
//!
//! [`Container::take`](crate::Container::take) hands out its parts the
//! same way, as untyped [`Array`](crate::Array)s.

use std::{
    error,
    ffi::{c_int, c_void},
    fmt,
    marker::PhantomData,
    mem::forget,
    ops::Deref,
    ptr::null_mut,
    slice,
};

use crate::{
    Error, GrbType, Result, Vector,
    error::check,
    sys::{self, GrB_Info, GrB_Type, GrB_Vector},
};

/// A dense array GraphBLAS allocated, with the empty vector it goes back
/// into; see the module documentation.
pub struct RawArray {
    /// Empty while it holds the array; freed with it.
    pub home: GrB_Vector,
    /// Null once the array has been loaded somewhere.
    pub data: *mut c_void,
    pub element_type: GrB_Type,
    /// Number of elements.
    pub len: u64,
    /// Bytes allocated, at least `len` elements' worth.
    pub size: u64,
    /// GraphBLAS's `handling` code: read-only or not, and the arena.
    pub handling: c_int,
}

// SAFETY: plain memory and an empty vector that nothing else references,
// and GraphBLAS handles are not tied to a thread. Not `Sync`: dropping
// calls GraphBLAS.
unsafe impl Send for RawArray {}

impl RawArray {
    /// Unload `from`'s values, keeping `home` to give them back to.
    ///
    /// # Safety
    ///
    /// `from` and `home` are live vectors, and `home` is empty and owned by
    /// the caller. On success the result owns `home` (it may be `from`
    /// itself); on error nothing changed hands.
    ///
    /// # Errors
    ///
    /// [`InvalidObject`](crate::ErrorKind::InvalidObject) when `from` does
    /// not hold every entry; out of memory, while finishing pending work.
    pub unsafe fn unload(
        from: GrB_Vector,
        home: GrB_Vector,
    ) -> Result<Self> {
        let mut array = Self {
            home,
            data: null_mut(),
            element_type: null_mut(),
            len: 0,
            size: 0,
            handling: 0,
        };
        // SAFETY: a live vector and valid out-pointers.
        let info = unsafe {
            sys::GxB_Vector_unload(
                from,
                &raw mut array.data,
                &raw mut array.element_type,
                &raw mut array.len,
                &raw mut array.size,
                &raw mut array.handling,
                null_mut(),
            )
        };
        if let Err(error) = check(info) {
            // Not ours yet: the caller keeps `home`.
            forget(array);
            return Err(error);
        }
        Ok(array)
    }

    /// Move the array into `target`, which takes it over. On success
    /// `self` holds nothing but its home.
    ///
    /// # Safety
    ///
    /// `target` is a live vector.
    pub unsafe fn load_into(
        &mut self,
        target: GrB_Vector,
    ) -> GrB_Info {
        // SAFETY: a live vector and an array GraphBLAS can adopt with its
        // handling: one it unloaded, or one allocated with its default
        // malloc and the default handling.
        let info = unsafe {
            sys::GxB_Vector_load(
                target,
                &raw mut self.data,
                self.element_type,
                self.len,
                self.size,
                self.handling,
                null_mut(),
            )
        };
        if info == GrB_Info::GrB_SUCCESS {
            // A read-only array is left in `data`; it is `target`'s now.
            self.data = null_mut();
        }
        info
    }

    /// Load the array back into its home and hand the home over, holding
    /// the array.
    fn into_home(mut self) -> GrB_Vector {
        let home = self.home;
        // SAFETY: the home is live; it got the array from GraphBLAS with
        // these values, which loading accepts.
        let info = unsafe { self.load_into(home) };
        assert_eq!(
            info,
            GrB_Info::GrB_SUCCESS,
            "GraphBLAS refused an array back"
        );
        forget(self);
        home
    }

    pub const fn is_read_only(&self) -> bool {
        self.handling >= sys::GxB_Option_Field::GxB_IS_READONLY as c_int
    }
}

impl Drop for RawArray {
    fn drop(&mut self) {
        // SAFETY: the home is live and owned here; loading the array into
        // it lets GraphBLAS free it from its arena, or leave it alone when
        // read-only. Then the home is freed, once.
        unsafe {
            if !self.data.is_null() {
                let info = self.load_into(self.home);
                // Never for an array GraphBLAS handed out: leaked, then,
                // rather than freed through the wrong allocator.
                debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
            }
            let info = sys::GrB_Vector_free(&raw mut self.home);
            debug_assert_eq!(info, GrB_Info::GrB_SUCCESS);
        }
    }
}

/// The values of a dense vector, out of it: a `[T]` in GraphBLAS's
/// memory. Made by [`Vector::unload`].
///
/// Dereferences to `&[T]`; [`as_mut_slice`](Self::as_mut_slice) writes in
/// place. [`into_vector`](Self::into_vector) gives the values back to a
/// vector in O(1), and dropping frees them through GraphBLAS.
pub struct Unloaded<T> {
    raw: RawArray,
    _elem: PhantomData<T>,
}

// SAFETY: no `&self` method calls GraphBLAS: shared access is a `&[T]`.
unsafe impl<T: Sync> Sync for Unloaded<T> {}

impl<T: GrbType> Vector<T> {
    /// Move the values out as a `[T]`, in O(1), if the vector holds every
    /// entry. A vector with one value for all (iso) is expanded first,
    /// O(size).
    ///
    /// # Errors
    ///
    /// The vector comes back in the error, with the same values, when it
    /// is not dense
    /// ([`InvalidObject`](crate::ErrorKind::InvalidObject)) or its memory
    /// is not aligned for `T` ([`InvalidValue`](crate::ErrorKind::InvalidValue),
    /// only possible with a user allocator and a user-defined type). Out
    /// of memory while finishing pending work leaves it unusable, as any
    /// failed wait does.
    pub fn unload(self) -> Result<Unloaded<T>, UnloadError<T>> {
        let raw = self.as_raw();
        // SAFETY: a live vector; on success the array keeps it as its home
        // and owns it from then on.
        match unsafe { RawArray::unload(raw, raw) } {
            Ok(array) if array.data.cast::<T>().is_aligned() || array.data.is_null() => {
                forget(self);
                Ok(Unloaded {
                    raw: array,
                    _elem: PhantomData,
                })
            }
            Ok(array) => {
                // Back where it was: the home is `self`.
                let _ = array.into_home();
                Err(UnloadError {
                    error: Error::from_info(
                        GrB_Info::GrB_INVALID_VALUE,
                        format!("the values are not aligned for {}", T::NAME),
                    ),
                    vector: self,
                })
            }
            Err(error) => Err(UnloadError {
                error,
                vector: self,
            }),
        }
    }
}

impl<T: GrbType> Unloaded<T> {
    /// Number of values.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.raw.len).expect("an array in memory fits in usize")
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.raw.len == 0
    }

    /// Whether the array is shared with whoever loaded it read-only
    /// (`GxB_IS_READONLY`); this crate never loads one that way.
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.raw.is_read_only()
    }

    /// The values, to write in place; `None` for a read-only array.
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        if self.is_read_only() {
            return None;
        }
        let len = self.len();
        if len == 0 {
            return Some(&mut []);
        }
        // SAFETY: GraphBLAS allocated and filled `len` values of `T`'s type
        // at `data`, aligned (checked by `unload`), and nothing else
        // references them; the borrow of `self` keeps them alive.
        Some(unsafe { slice::from_raw_parts_mut(self.raw.data.cast::<T>(), len) })
    }

    /// The vector again, of the same length, holding these values; O(1).
    ///
    /// It comes back in the full format, and GraphBLAS adds full to its
    /// sparsity control (`GB_vector_load`): one pinned to sparse is no
    /// longer.
    #[must_use]
    pub fn into_vector(self) -> Vector<T> {
        // The `RawArray` is moved out of `self` whole.
        let home = self.raw.into_home();
        // SAFETY: the vector the values came from, now holding them again,
        // of `T`'s type, and owned by nobody else.
        unsafe { Vector::from_raw(home) }
    }
}

impl<T: GrbType> Deref for Unloaded<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        // SAFETY: GraphBLAS allocated and filled `len` values of `T`'s type
        // at `data`: unloading refuses a vector with a missing entry and
        // expands an iso one, and `GrbType` makes GraphBLAS's size `T`'s.
        // Aligned, as `unload` checked. The borrow keeps them alive.
        unsafe { slice::from_raw_parts(self.raw.data.cast::<T>(), len) }
    }
}

impl<T: GrbType + fmt::Debug> fmt::Debug for Unloaded<T> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// A refused [`Vector::unload`]: the reason, and the vector back.
///
/// Converts into [`Error`] for `?`, dropping the vector.
pub struct UnloadError<T> {
    error: Error,
    vector: Vector<T>,
}

impl<T> UnloadError<T> {
    #[must_use]
    pub const fn error(&self) -> &Error {
        &self.error
    }

    /// The vector, as it was before the call.
    #[must_use]
    pub fn into_vector(self) -> Vector<T> {
        self.vector
    }
}

impl<T> From<UnloadError<T>> for Error {
    fn from(refused: UnloadError<T>) -> Self {
        refused.error
    }
}

impl<T> fmt::Debug for UnloadError<T> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("UnloadError")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<T> fmt::Display for UnloadError<T> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        fmt::Display::fmt(&self.error, f)
    }
}

impl<T> error::Error for UnloadError<T> {}
