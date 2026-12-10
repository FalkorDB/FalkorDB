//! The counting allocator of the spikes (S1's `bench.rs`): live heap bytes of the test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

thread_local! {
    /// P7: this thread's allocations are a harness stand-in and are not counted.
    static UNCOUNTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn counted() -> bool {
    !UNCOUNTED.try_with(std::cell::Cell::get).unwrap_or(false)
}

/// Run `work` with its allocations and frees left out of [`live`]. What it allocates must be
/// freed (or reallocated) inside such a scope too.
pub fn uncounted<R>(work: impl FnOnce() -> R) -> R {
    UNCOUNTED.with(|flag| flag.set(true));
    let result = work();
    UNCOUNTED.with(|flag| flag.set(false));
    result
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(
        &self,
        l: Layout,
    ) -> *mut u8 {
        if counted() {
            LIVE.fetch_add(l.size() as isize, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(
        &self,
        p: *mut u8,
        l: Layout,
    ) {
        if counted() {
            LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
        }
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(
        &self,
        p: *mut u8,
        l: Layout,
        n: usize,
    ) -> *mut u8 {
        if counted() {
            LIVE.fetch_add(n as isize - l.size() as isize, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

pub fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}
