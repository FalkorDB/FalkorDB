//! Prefetch hints: start loading a cache line before the read that needs it,
//! so that the misses of a batch of reads overlap instead of following one
//! another. The attribute store's batch read of vectors uses these
//! (`AttributeStore::prefetch_vectors`), and so does the vector search (#4314).
//!
//! A hint never faults, whatever the address, and changes nothing a program
//! can observe but timing: callers may hint at addresses past an allocation's
//! end, computed with wrapping arithmetic, and never dereferenced.

#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::arch::asm;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::x86_64::{_MM_HINT_T0, _MM_HINT_T1, _mm_prefetch};

/// The line size the hints step by: 64 bytes on x86_64 and on the Arm
/// servers the index targets. Apple's cores use 128-byte lines, where a range
/// costs up to twice the hints it needs; the hints still cover it.
pub const CACHE_LINE: usize = 64;

/// The cache a hint loads its line into.
///
/// | level | aarch64 | x86_64 |
/// |---|---|---|
/// | [`CacheLevel::L1`] | `prfm pldl1keep` | `prefetcht0` |
/// | [`CacheLevel::L2`] | `prfm pldl2keep` | `prefetcht1` |
///
/// Other targets, and Miri, emit nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLevel {
    /// The first level: for the few lines a read needs first, such as the
    /// path to a vector and its header.
    L1,
    /// The second: for a batch's floats. Measured for #4351 on an Apple M5,
    /// 32 random vectors read from memory took 0.47-0.52x the time without a
    /// prefetch with their floats sent here, against 0.61-0.82x with them
    /// sent to the first level, at d128 and d768. A d128 batch fits the first
    /// level and still gained, so the limit is more likely the misses the
    /// first level keeps in flight; that was not measured, nor was x86_64.
    L2,
}

/// Starts loading the cache line holding `address` into `level` (see
/// [`CacheLevel`] for the instruction).
#[inline]
pub fn prefetch_line(
    address: *const u8,
    level: CacheLevel,
) {
    #[cfg(test)]
    recording::note(address, level);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: a prefetch never faults, whatever the address; SSE is part of
    // the x86_64 baseline.
    unsafe {
        match level {
            CacheLevel::L1 => _mm_prefetch::<_MM_HINT_T0>(address.cast()),
            CacheLevel::L2 => _mm_prefetch::<_MM_HINT_T1>(address.cast()),
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm` never faults, whatever the address, and writes no
    // register or memory.
    unsafe {
        match level {
            CacheLevel::L1 => asm!(
                "prfm pldl1keep, [{address}]",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly),
            ),
            CacheLevel::L2 => asm!(
                "prfm pldl2keep, [{address}]",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly),
            ),
        }
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
    let _ = (address, level);
}

/// Starts loading into `level` each line that holds any of the `bytes` bytes
/// from `start`: the line holding `start` through the line holding the last
/// byte, whether or not `start` is on a line. Nothing for 0 bytes.
#[inline]
pub fn prefetch_lines(
    start: *const u8,
    bytes: usize,
    level: CacheLevel,
) {
    if bytes == 0 {
        return;
    }
    let end = start.wrapping_add(bytes);
    let mut line = start.wrapping_sub(start.addr() % CACHE_LINE);
    while line < end {
        prefetch_line(line, level);
        line = line.wrapping_add(CACHE_LINE);
    }
}

/// The lines asked for, recorded per thread in test builds, so a test can
/// compare what a prefetch asks for with what a read reads.
#[cfg(test)]
pub mod recording {
    use std::cell::RefCell;

    use super::CacheLevel;

    thread_local! {
        /// The lines `prefetch_line` was asked for on this thread, while
        /// [`prefetched`] records them.
        static PREFETCHED: RefCell<Option<Vec<(usize, CacheLevel)>>> = const { RefCell::new(None) };
    }

    /// Called by every `prefetch_line` in a test build.
    pub(super) fn note(
        address: *const u8,
        level: CacheLevel,
    ) {
        PREFETCHED.with_borrow_mut(|lines| {
            if let Some(lines) = lines {
                lines.push((address.addr(), level));
            }
        });
    }

    /// The addresses `run` asked to prefetch, with their levels, in order.
    pub fn prefetched(run: impl FnOnce()) -> Vec<(usize, CacheLevel)> {
        PREFETCHED.set(Some(Vec::new()));
        run();
        PREFETCHED.take().expect("recording")
    }
}

#[cfg(test)]
mod tests {
    use super::recording::prefetched;
    use super::*;

    /// `prefetch_lines` asks for every line its range touches, once each and
    /// at the level given, starting from the line that holds the first byte:
    /// a range that starts inside a line still reaches its last line, and an
    /// empty range asks for nothing, wherever it starts.
    #[test]
    fn prefetch_lines_asks_for_every_line_its_range_touches() {
        #[repr(align(64))]
        struct Lines([u8; 10 * CACHE_LINE]);
        let buffer = Lines([0; 10 * CACHE_LINE]);
        let base = buffer.0.as_ptr();
        // (offset of the first byte, bytes, lines touched)
        let ranges = [
            (0, 0, 0..0),
            (16, 0, 0..0),
            (0, 1, 0..1),
            (0, 64, 0..1),
            (0, 65, 0..2),
            (63, 1, 0..1),
            (63, 2, 0..2),
            (16, 64, 0..2),
            (64, 64, 1..2),
            (16, 512, 0..9),
            (0, 512, 0..8),
        ];
        for level in [CacheLevel::L1, CacheLevel::L2] {
            for (offset, bytes, touched) in ranges.clone() {
                let expected: Vec<_> = touched
                    .map(|line| (base.addr() + line * CACHE_LINE, level))
                    .collect();
                assert_eq!(
                    prefetched(|| prefetch_lines(base.wrapping_add(offset), bytes, level)),
                    expected,
                    "{bytes} bytes from offset {offset}"
                );
            }
        }
    }
}
