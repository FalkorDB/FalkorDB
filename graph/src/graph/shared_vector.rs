//! A vecf32 value's floats (#4030): one allocation, shared by count.
//!
//! A [`SharedVector`] is one allocation: a 64-byte header (the holder count,
//! the length and the squared norm), then the floats. The allocation asks for 64-byte alignment, so
//! the floats start on a cache line and a d128 vector is exactly 8 lines. The
//! header needs only its fields' alignment, so an allocator that returns less
//! (a libc-malloc server, until #3612) costs the line alignment, never
//! soundness. Nothing writes the floats after construction, so the squared
//! norm, taken once then, stays theirs.
//! A read takes the length from the header.
//! Holders share the allocation by count: a clone takes one more count on the
//! same allocation, so a read of a vector from the attribute store copies no
//! floats, and the last holder to go frees it.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fmt::{self, Debug, Formatter};
use std::ops::Deref;
use std::process::abort;
use std::ptr::{NonNull, copy_nonoverlapping};
use std::slice::from_raw_parts;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

use crate::vector_kernels::squared_norm;

/// Bytes of a cache line, and the alignment of a vector's floats.
const CACHE_LINE: usize = 64;

/// Bytes before a vector's floats: its [`VectorHeader`], padded to a line.
/// A vector's allocation starts this many bytes before [`SharedVector::as_ptr`].
pub const VECTOR_HEADER_BYTES: usize = CACHE_LINE;
const _: () = assert!(size_of::<VectorHeader>() <= VECTOR_HEADER_BYTES);

/// The header at the start of a vector's allocation; the floats start
/// [`VECTOR_HEADER_BYTES`] in.
#[repr(C)]
struct VectorHeader {
    /// Holders of the allocation: each `SharedVector`, so each attribute
    /// entry that holds it, in every version, and each value a query holds.
    holders: AtomicUsize,
    /// The number of floats.
    len: usize,
    /// The floats' squared norm, by `vector_kernels::squared_norm`.
    squared_norm: f32,
}

/// One immutable `f32` vector in one allocation, shared by count.
///
/// The allocation is a 64-byte header, then the floats. A
/// clone takes one more count on the same allocation; the last one dropped
/// frees it. Nothing may write the floats after [`SharedVector::new`] or
/// [`SharedVector::try_from_fn`]: the header's squared norm, taken there, would
/// go stale.
pub struct SharedVector {
    /// The allocation's start: its header. The floats start
    /// [`VECTOR_HEADER_BYTES`] in.
    header: NonNull<VectorHeader>,
}

// SAFETY: the floats are never written after construction, and the holder
// count is atomic: `Arc<[f32]>`'s contract.
unsafe impl Send for SharedVector {}
// SAFETY: as for `Send`; a shared reference only reads.
unsafe impl Sync for SharedVector {}

impl SharedVector {
    /// A new allocation holding a copy of `values`.
    #[must_use]
    pub fn new(values: &[f32]) -> Self {
        let (vector, floats) = Self::allocate(values.len());
        // SAFETY: `allocate` left room for `values.len()` floats at `floats`,
        // in a fresh allocation that does not overlap `values`.
        unsafe { copy_nonoverlapping(values.as_ptr(), floats.as_ptr(), values.len()) };
        vector.with_norm()
    }

    /// A new allocation of `len` floats, float `i` being `next(i)`, each
    /// written straight into the allocation: a decoder needs no buffer of its
    /// own to copy from.
    ///
    /// # Errors
    /// The first error `next` returns. The allocation is freed first.
    pub fn try_from_fn<E>(
        len: usize,
        mut next: impl FnMut(usize) -> Result<f32, E>,
    ) -> Result<Self, E> {
        let (vector, floats) = Self::allocate(len);
        for i in 0..len {
            // On an error `vector` drops and frees the allocation.
            let value = next(i)?;
            // SAFETY: `allocate` left room for `len` floats at `floats`.
            unsafe { floats.add(i).write(value) };
        }
        Ok(vector.with_norm())
    }

    /// Writes the squared norm of the floats, which the caller has written,
    /// into the header: the last write to the allocation.
    fn with_norm(self) -> Self {
        let norm = squared_norm(self.as_slice());
        // SAFETY: the header is this allocation's, which no other holder can
        // reach yet, and no reference to it is live.
        unsafe { (&raw mut (*self.header.as_ptr()).squared_norm).write(norm) };
        self
    }

    /// A new allocation for `len` floats: the header written, holding one
    /// count, and the address of the first float, which is not written.
    ///
    /// The caller writes all `len` floats before anything reads them. Until
    /// then the vector may only be dropped: its drop reads the header alone.
    fn allocate(len: usize) -> (Self, NonNull<f32>) {
        let layout = Self::layout(len);
        // SAFETY: the layout's size is at least the header's, so not zero.
        let Some(block) = NonNull::new(unsafe { alloc(layout) }) else {
            handle_alloc_error(layout)
        };
        let header = block.cast::<VectorHeader>();
        // SAFETY: `block` starts a fresh allocation of `layout`, aligned at
        // least as malloc's minimum, which the header's fields need: the
        // header, then `len` floats from `VECTOR_HEADER_BYTES` in.
        let floats = unsafe {
            header.write(VectorHeader {
                holders: AtomicUsize::new(1),
                len,
                squared_norm: 0.0,
            });
            block.add(VECTOR_HEADER_BYTES).cast::<f32>()
        };
        (Self { header }, floats)
    }

    /// The layout of a vector of `len` floats: the header, then the floats,
    /// asking for a cache line's alignment.
    fn layout(len: usize) -> Layout {
        len.checked_mul(size_of::<f32>())
            .and_then(|floats| floats.checked_add(VECTOR_HEADER_BYTES))
            .and_then(|size| Layout::from_size_align(size, CACHE_LINE).ok())
            .expect("a vector's allocation size overflows")
    }

    /// Bytes this vector's allocation requested from the allocator: its
    /// layout's size, so what the memory report counts is what `new`
    /// allocated.
    pub(crate) fn allocation_bytes(&self) -> usize {
        Self::layout(self.len()).size()
    }

    const fn header(&self) -> &VectorHeader {
        // SAFETY: `new` wrote the header, and the allocation lives while
        // `self` holds a count.
        unsafe { self.header.as_ref() }
    }

    /// v·v, taken when the vector was made: the search's cosine reads it with
    /// the floats, from the header line.
    #[must_use]
    pub const fn squared_norm(&self) -> f32 {
        self.header().squared_norm
    }

    /// The number of floats. Callers outside this module read it from the
    /// slice, through `Deref`.
    const fn len(&self) -> usize {
        self.header().len
    }

    /// The first float's address, `VECTOR_HEADER_BYTES` into the allocation:
    /// 64-byte aligned when the allocator honours the layout. It reads no
    /// header, so a prefetch can find the allocation from it alone.
    pub(crate) const fn as_ptr(&self) -> *const f32 {
        // SAFETY: the floats start `VECTOR_HEADER_BYTES` into the allocation,
        // which lives while `self` holds a count.
        unsafe {
            self.header
                .cast::<u8>()
                .add(VECTOR_HEADER_BYTES)
                .cast::<f32>()
                .as_ptr()
        }
    }

    const fn as_slice(&self) -> &[f32] {
        // SAFETY: `new` wrote `len` floats right after the header and nothing
        // changes them; the allocation lives while `self` holds a count.
        unsafe { from_raw_parts(self.as_ptr(), self.len()) }
    }

    /// Whether both have the same dimension and the same bits in every element: -0.0 is not 0.0.
    pub(crate) fn same_bits(
        &self,
        other: &Self,
    ) -> bool {
        let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
        self.len() == other.len() && self.iter().zip(&**other).all(same)
    }

    /// Whether `a` and `b` are the same allocation.
    #[cfg(test)]
    pub(crate) fn ptr_eq(
        a: &Self,
        b: &Self,
    ) -> bool {
        a.header == b.header
    }

    /// The number of holders of this allocation.
    #[cfg(test)]
    pub(crate) fn holders(&self) -> usize {
        self.header().holders.load(Ordering::Acquire)
    }
}

impl Debug for SharedVector {
    /// The floats, as a slice prints them.
    fn fmt(
        &self,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        Debug::fmt(self.as_slice(), f)
    }
}

impl Clone for SharedVector {
    fn clone(&self) -> Self {
        // A new holder is made from an existing one, so the count cannot reach
        // zero meanwhile, and nothing it guards is read here: `Relaxed`, as in
        // `Arc::clone`.
        let before = self.header().holders.fetch_add(1, Ordering::Relaxed);
        if before > isize::MAX as usize {
            abort();
        }
        Self {
            header: self.header,
        }
    }
}

impl Drop for SharedVector {
    fn drop(&mut self) {
        if self.header().holders.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        // Every other holder's last use happens before the free, as in `Arc`'s drop.
        fence(Ordering::Acquire);
        let layout = Self::layout(self.len());
        // SAFETY: this was the last holder, and the allocation, which starts at
        // the header, was made with `layout`.
        unsafe { dealloc(self.header.as_ptr().cast::<u8>(), layout) };
    }
}

impl Deref for SharedVector {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

/// A test-only global allocator: the system's, plus a per-thread count of the
/// bytes live and of the allocations made, off unless a test turns it on for
/// its own thread with
/// [`counting_allocator::start`]. It is the allocator of the graph crate's
/// unit-test binary, so every allocation of the code under test is counted,
/// as each reaches Redis's allocator in the module (Constraint 20).
#[cfg(test)]
pub mod counting_allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::marker::PhantomData;

    struct CountingAllocator;

    thread_local! {
        /// This thread's live bytes while counting, `None` while not.
        static LIVE_BYTES: Cell<Option<isize>> = const { Cell::new(None) };
        /// The most this thread's live bytes reached while counting.
        static PEAK_BYTES: Cell<isize> = const { Cell::new(0) };
        /// This thread's allocations while counting, freed or not.
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    fn note(delta: isize) {
        // `try_with`: an allocation during the thread's teardown is not counted.
        let _ = LIVE_BYTES.try_with(|live| {
            if let Some(bytes) = live.get() {
                live.set(Some(bytes + delta));
                let _ = PEAK_BYTES.try_with(|peak| peak.set(peak.get().max(bytes + delta)));
            }
        });
    }

    // SAFETY: every call goes to `System`, unchanged; the count is bookkeeping.
    // `alloc_zeroed` and `realloc` keep their defaults, which call these two.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(
            &self,
            layout: Layout,
        ) -> *mut u8 {
            // SAFETY: the caller's contract, passed on.
            let block = unsafe { System.alloc(layout) };
            if !block.is_null() {
                note(layout.size() as isize);
                if matches!(LIVE_BYTES.try_with(|live| live.get().is_some()), Ok(true)) {
                    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
                }
            }
            block
        }

        unsafe fn dealloc(
            &self,
            block: *mut u8,
            layout: Layout,
        ) {
            // SAFETY: the caller's contract, passed on.
            unsafe { System.dealloc(block, layout) };
            note(-(layout.size() as isize));
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    /// Counts this thread's allocations from [`start`] until dropped. Not
    /// `Send`: the count belongs to the thread that started it.
    pub struct Count(PhantomData<*const ()>);

    /// Starts counting this thread's live bytes and allocations from zero.
    #[must_use]
    pub fn start() -> Count {
        LIVE_BYTES.with(|live| live.set(Some(0)));
        PEAK_BYTES.with(|peak| peak.set(0));
        ALLOCATIONS.with(|count| count.set(0));
        Count(PhantomData)
    }

    impl Count {
        /// Bytes this thread allocated since [`start`] and has not freed.
        #[must_use]
        pub fn live_bytes(&self) -> isize {
            LIVE_BYTES.with(Cell::get).unwrap_or_default()
        }

        /// The most [`Count::live_bytes`] reached since [`start`], at any allocation.
        #[must_use]
        pub fn peak_bytes(&self) -> isize {
            PEAK_BYTES.with(Cell::get)
        }

        /// Allocations this thread made since [`start`], freed or not: an
        /// allocation freed before the check shows here, not in
        /// [`Count::live_bytes`].
        #[must_use]
        pub fn allocations(&self) -> usize {
            ALLOCATIONS.with(Cell::get)
        }
    }

    impl Drop for Count {
        fn drop(&mut self) {
            LIVE_BYTES.with(|live| live.set(None));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::vector_kernels::{Kernel, Metric};

    #[test]
    fn a_vector_built_in_place_allocates_once_and_an_error_frees_it() {
        let floats = [1.5, -2.5, f32::NAN, -0.0];
        let count = counting_allocator::start();
        let built = SharedVector::try_from_fn(floats.len(), |i| Ok::<_, ()>(floats[i])).unwrap();
        assert_eq!(count.allocations(), 1, "no buffer besides the vector's own");
        assert_eq!(
            built.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            floats.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
        drop(built);

        let failed =
            SharedVector::try_from_fn(
                floats.len(),
                |i| if i == 2 { Err(i) } else { Ok(floats[i]) },
            );
        assert_eq!(failed.err(), Some(2));
        assert_eq!(count.live_bytes(), 0, "an error frees the allocation");
    }

    #[test]
    fn a_shared_vector_is_one_cache_line_aligned_allocation() {
        let count = counting_allocator::start();
        for len in [0, 1, 3, 16, 128, 769] {
            let values: Vec<f32> = (0..len).map(|i| i as f32 - 2.5).collect();
            let before = count.live_bytes();
            let a = SharedVector::new(&values);
            assert_eq!(
                count.live_bytes() - before,
                isize::try_from(a.allocation_bytes()).unwrap(),
                "allocation_bytes is what the allocator holds"
            );
            assert_eq!(
                a.as_ptr() as usize % CACHE_LINE,
                0,
                "the floats start on a line"
            );
            assert_eq!((a.len(), a.is_empty()), (len, len == 0));
            assert_eq!(&*a, values.as_slice());
            assert_eq!(a.allocation_bytes(), 64 + 4 * len);
            let b = a.clone();
            assert!(
                SharedVector::ptr_eq(&a, &b),
                "a clone is the same allocation"
            );
            assert_eq!(a.holders(), 2);
            drop(a);
            assert_eq!(b.holders(), 1);
            assert!(!SharedVector::ptr_eq(&b, &SharedVector::new(&values)));
            drop(b);
            assert_eq!(count.live_bytes(), before, "the last holder frees it");
        }
    }

    /// A vector's squared norm is the search kernel's own at this process's
    /// level, made by `new` or decoded by `try_from_fn` as a load does, so the
    /// search's cosine of a stored vector against itself is exactly 0.
    #[test]
    fn a_vector_keeps_the_search_kernels_squared_norm() {
        let kernel = Kernel::new(Metric::Cosine);
        for d in [1, 7, 16, 33, 128, 768] {
            let values: Vec<f32> = (0..d).map(|i| (i * 37 % 101) as f32 / 7.0 - 7.0).collect();
            let decoded = SharedVector::try_from_fn(d, |i| Ok::<_, ()>(values[i])).unwrap();
            for v in [SharedVector::new(&values), decoded] {
                let norm = v.squared_norm();
                assert_eq!(norm.to_bits(), kernel.squared_norm(&v).to_bits(), "d {d}");
                assert_eq!(kernel.one(&v, norm, &v, norm), 0.0, "d {d}");
            }
        }
    }

    /// The stored norm's cost when vectors are made: 1M d768 vectors kept, on
    /// one thread, by `new` (a write) and `try_from_fn` (a load), against the
    /// same without `with_norm`; five alternating rounds, the median (slowest
    /// to fastest). Run it in release:
    ///
    /// `cargo test -p graph --release -- --ignored norm_cost_when_made --nocapture`
    #[test]
    #[ignore = "a measurement: run it in release, with --ignored --nocapture"]
    fn norm_cost_when_made() {
        const D: usize = 768;
        let sources: Vec<Vec<f32>> = (0..1024)
            .map(|s| (0..D).map(|i| ((s * 31 + i) % 97) as f32 / 7.0).collect())
            .collect();
        // `new` (a copy) and `try_from_fn` (a float at a time), without the norm.
        let bare = |load: bool, s: &[f32]| {
            let (vector, floats) = SharedVector::allocate(D);
            if load {
                let next = |i: usize| Ok::<_, ()>(s[i]);
                for i in 0..D {
                    // SAFETY: `allocate` left room for `D` floats.
                    unsafe { floats.add(i).write(next(i).unwrap()) };
                }
            } else {
                // SAFETY: `allocate` left room for `D` floats; `s` holds `D`.
                unsafe { copy_nonoverlapping(s.as_ptr(), floats.as_ptr(), D) };
            }
            vector
        };
        let ns = |make: &dyn Fn(&[f32]) -> SharedVector| {
            let start = Instant::now();
            let kept: Vec<_> = sources
                .iter()
                .cycle()
                .take(1_000_000)
                .map(|s| make(s))
                .collect();
            start.elapsed().as_secs_f64() * 1e9 / kept.len() as f64
        };
        for (name, load) in [("write", false), ("load", true)] {
            let with = |s: &[f32]| {
                if load {
                    SharedVector::try_from_fn(D, |i| Ok::<_, ()>(s[i])).unwrap()
                } else {
                    SharedVector::new(s)
                }
            };
            let rounds = (0..5).map(|_| (ns(&with), ns(&|s| bare(load, s))));
            let (mut a, mut b): (Vec<f64>, Vec<f64>) = rounds.unzip();
            a.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            let [a, b] = [a, b].map(|r| format!("{:.0} ns ({:.0}-{:.0})", r[2], r[4], r[0]));
            println!("{name}: {a} a vector, {b} without the norm");
        }
    }
}
