//! The native vector index (#4030): Vamana over the vector store.
//!
//! So far, the search's distance kernels ([`kernels`]). Pure code, with no engine calls. The
//! search's prefetch hints are the vector store's.

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub(crate) mod kernels;
