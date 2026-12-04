//! Toy lab for in-house vector index experiments (spike code, never merges into the engine).
pub mod dist;
pub mod harness;
pub mod source;
pub mod store;
pub mod vamana;

pub use source::{ContigVectors, VectorSource};
pub use store::{NeighborStore, PagedStore, PlainStore};
pub use vamana::{Params, Vamana};
pub mod par;
pub mod rp;
