//! SPIKE VA (#4030), change 1: a `vecf32` value in one allocation.
//!
//! Before: `Value::VecF32(Arc<ThinVec<f32>>)`, two allocations: the `Arc`'s (counts and a
//! pointer) and the `ThinVec`'s (length, capacity, then the data at +16, so 512 B of d128 data
//! spans 9 cache lines). Reaching the data from a `Value` took two dependent loads.
//!
//! Change 1: one immutable, refcounted allocation per vector: the count, padding, then the
//! data at +64, the allocation 64-byte aligned. The `Value` variant holds the data pointer and
//! the length as a `u32` beside the enum's tag (`Value` stays 16 bytes), so a reader goes from
//! the `Value` it has loaded straight to the data lines and never reads the allocation's header.
//! A clone bumps the count, the last drop frees; nothing changes a vector in place.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fmt;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

/// Bytes before the data: the reference count, then padding to one cache line.
const HEADER: usize = 64;
/// Alignment of the allocation, so the data starts on a cache line.
const ALIGN: usize = 64;

/// An immutable, reference-counted `f32` vector in one allocation (see the module docs).
///
/// Packed to 4-byte alignment so that, inside `Value`, the length sits in the four bytes after
/// the tag and the pointer in the next eight: 12 bytes, and `Value` stays 16.
#[repr(C, packed(4))]
pub struct F32Vector {
    len: u32,
    data: NonNull<f32>,
}

// SAFETY: the data is never written after construction, and the count is atomic; this is
// `Arc<[f32]>`'s contract.
unsafe impl Send for F32Vector {}
unsafe impl Sync for F32Vector {}

impl F32Vector {
    fn layout(len: usize) -> Layout {
        Layout::from_size_align(HEADER + len * size_of::<f32>(), ALIGN).expect("vecf32 too large")
    }

    /// Heap bytes of one vector of `len` floats, as requested from the allocator.
    #[must_use]
    pub const fn alloc_size(len: usize) -> usize {
        HEADER + len * size_of::<f32>()
    }

    /// A new vector holding a copy of `values`.
    #[must_use]
    pub fn from_slice(values: &[f32]) -> Self {
        let len = u32::try_from(values.len()).expect("vecf32 longer than u32::MAX");
        let layout = Self::layout(values.len());
        // SAFETY: the layout has a non-zero size (the header).
        let base = unsafe { alloc(layout) };
        if base.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `base` is a fresh allocation of `HEADER + 4 * len` bytes, aligned for the
        // count; the data starts `HEADER` bytes in and does not overlap `values`.
        unsafe {
            base.cast::<AtomicUsize>().write(AtomicUsize::new(1));
            let data = base.add(HEADER).cast::<f32>();
            std::ptr::copy_nonoverlapping(values.as_ptr(), data, values.len());
            Self {
                len,
                data: NonNull::new_unchecked(data),
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The first float's address (64-byte aligned when the allocator honours the layout).
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const f32 {
        let data = self.data;
        data.as_ptr()
    }

    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &[f32] {
        // SAFETY: `len` floats were written at `data` on construction and are never changed;
        // the allocation lives while `self` holds a count.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len()) }
    }

    #[inline]
    fn count(&self) -> &AtomicUsize {
        // SAFETY: the count sits `HEADER` bytes before the data, in the same allocation.
        unsafe { &*self.as_ptr().cast::<u8>().sub(HEADER).cast::<AtomicUsize>() }
    }

    /// The number of holders of this allocation.
    #[must_use]
    pub fn strong_count(this: &Self) -> usize {
        this.count().load(Ordering::Relaxed)
    }

    /// SPIKE VS2 (#4030): this holder as a bare data pointer; its count stays taken.
    #[must_use]
    pub fn into_raw(self) -> NonNull<f32> {
        let data = self.data;
        std::mem::forget(self);
        data
    }

    /// SPIKE VS2 (#4030): a holder from [`Self::into_raw`]'s pointer, taking over its count.
    ///
    /// # Safety
    /// `data` came from `into_raw` of a vector of `len` floats whose count was not given back.
    #[must_use]
    pub const unsafe fn from_raw(
        data: NonNull<f32>,
        len: usize,
    ) -> Self {
        Self { len: len as u32, data }
    }
}

impl Clone for F32Vector {
    #[inline]
    fn clone(&self) -> Self {
        let old = self.count().fetch_add(1, Ordering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self {
            len: self.len,
            data: self.data,
        }
    }
}

impl Drop for F32Vector {
    #[inline]
    fn drop(&mut self) {
        if self.count().fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        fence(Ordering::Acquire);
        let layout = Self::layout(self.len());
        // SAFETY: this was the last holder; the allocation starts `HEADER` bytes before the
        // data and was made with `layout`.
        unsafe { dealloc(self.as_ptr().cast::<u8>().cast_mut().sub(HEADER), layout) };
    }
}

impl Deref for F32Vector {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl Default for F32Vector {
    fn default() -> Self {
        Self::from_slice(&[])
    }
}

impl fmt::Debug for F32Vector {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl From<&[f32]> for F32Vector {
    fn from(values: &[f32]) -> Self {
        Self::from_slice(values)
    }
}

impl From<Vec<f32>> for F32Vector {
    fn from(values: Vec<f32>) -> Self {
        Self::from_slice(&values)
    }
}

impl FromIterator<f32> for F32Vector {
    fn from_iter<I: IntoIterator<Item = f32>>(iter: I) -> Self {
        let values: Vec<f32> = iter.into_iter().collect();
        Self::from_slice(&values)
    }
}

#[cfg(test)]
mod tests {
    use super::F32Vector;

    #[test]
    fn one_allocation_shared_by_clones() {
        let a: F32Vector = (0..128).map(|i| i as f32).collect();
        assert_eq!(a.len(), 128);
        assert_eq!(a.as_ptr() as usize % 64, 0, "data 64-byte aligned");
        assert_eq!(a[5], 5.0);
        let b = a.clone();
        assert_eq!(F32Vector::strong_count(&a), 2);
        assert_eq!(a.as_ptr(), b.as_ptr());
        drop(a);
        assert_eq!(F32Vector::strong_count(&b), 1);
        assert_eq!(&b[..3], &[0.0, 1.0, 2.0]);
        let e = F32Vector::default();
        assert!(e.is_empty());
        assert_eq!(size_of::<F32Vector>(), 12);
    }
}
