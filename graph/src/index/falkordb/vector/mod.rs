//! The native vector index (#4030): Vamana over the vector store.
//!
//! So far, the search's building blocks: its distance kernels ([`kernels`]) and prefetch hints
//! ([`prefetch`]). Pure code, with no engine calls.

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub(crate) mod kernels;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub(crate) mod prefetch;
