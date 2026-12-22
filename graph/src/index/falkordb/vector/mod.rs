//! The native vector index (#4030).
//!
//! [`search_graph`] is one Vamana graph's storage: entity ids and links, no vectors. Its links sit
//! in [`link_blocks`]. This is pure code: nothing here calls the engine.

mod link_blocks;

pub mod search_graph;
