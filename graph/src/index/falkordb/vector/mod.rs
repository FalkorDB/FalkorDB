//! The native vector index (#4030).
//!
//! [`search_graph`] is one Vamana graph's storage: entity ids and links, no vectors. Its links sit
//! in [`link_blocks`]. [`search`] is the KNN search over a version's graphs. This is pure code:
//! nothing here calls the engine.
//! [`linker`] holds the rules that choose links, and [`insert`] writes into one graph: inserts,
//! rewrites and tombstones.

pub mod insert;

mod link_blocks;

pub mod linker;

pub mod search;

pub mod search_graph;
