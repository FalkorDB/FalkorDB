//! Prefetch hints for the search (#4030, Design: "Prefetch"): start loading a cache line before
//! the search reads it.
//!
//! A hint only. It never faults, whatever the address, null or unmapped included, and it changes
//! no result: `prfm pldl1keep` on Arm, `prefetcht0` on x86, nothing elsewhere.

#[cfg(target_arch = "aarch64")]
use core::arch::asm;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

/// The line the helpers step by: 64 bytes, the line of x86 cores and of Arm's Neoverse cores.
/// Apple's M cores have 128-byte lines, where every other hint is redundant, not wrong.
pub const LINE: usize = 64;

/// Start loading the line that holds `p` into L1.
#[inline]
pub fn line(p: *const u8) {
    // SAFETY: `prfm` is a hint: it reads nothing architecturally and never faults.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly)
        );
    }
    // SAFETY: `prefetcht0` is a hint: it reads nothing architecturally and never faults.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(p.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Start loading every line of `[p, p + len)`.
#[inline]
pub fn range(
    p: *const u8,
    len: usize,
) {
    let (first, lines) = span(p.addr(), len);
    let first = p.wrapping_sub(p.addr() - first);
    for k in 0..lines {
        line(first.wrapping_add(k * LINE));
    }
}

/// The lines `[addr, addr + len)` touches: the first one's address, and how many. A range that
/// does not start on a line touches one line more than its length alone needs.
const fn span(
    addr: usize,
    len: usize,
) -> (usize, usize) {
    let first = addr & !(LINE - 1);
    if len == 0 {
        return (first, 0);
    }
    let last = addr.saturating_add(len - 1) & !(LINE - 1);
    (first, (last - first) / LINE + 1)
}

#[cfg(test)]
mod tests {
    use core::ptr;

    use super::*;

    #[test]
    fn a_range_covers_every_line_it_touches() {
        // A d128 vector on a line boundary is 8 lines; off the boundary it touches a ninth.
        assert_eq!(span(4096, 512), (4096, 8));
        assert_eq!(span(4100, 512), (4096, 9));
        assert_eq!(span(0, 1), (0, 1));
        assert_eq!(span(63, 1), (0, 1));
        assert_eq!(span(63, 2), (0, 2));
        assert_eq!(span(64, 64), (64, 1));
        assert_eq!(span(100, 0), (64, 0));
        assert_eq!(span(usize::MAX - 10, 100), (usize::MAX & !(LINE - 1), 1));
    }

    /// A load from these addresses faults, so this test fails if a helper ever emits a load
    /// instead of a hint.
    #[test]
    fn a_hint_never_faults() {
        line(ptr::null());
        line(ptr::without_provenance(0x10));
        line(ptr::without_provenance(usize::MAX));
        range(ptr::null(), 1 << 20);
        range(ptr::without_provenance(usize::MAX - 100), 4096);
        let v = vec![1.0f32; 768];
        range(v.as_ptr().cast(), size_of_val(v.as_slice()));
        range(v.as_ptr().cast(), 0);
        assert!(
            v.iter().all(|&x| x == 1.0),
            "a hint changes nothing it touches"
        );
    }
}
