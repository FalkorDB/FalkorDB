//! The native vector index (#4030).
//!
//! [`search_graph`] is one Vamana graph's storage: entity ids and links, no vectors. Its links sit
//! in [`link_blocks`]. [`search`] is the KNN search over a version's graphs. This is pure code:
//! nothing here calls the engine.
//! [`linker`] holds the rules that choose links, and [`insert`] writes into one graph: inserts,
//! rewrites and tombstones. [`fold`] folds the oldest frozen graphs into the open P, and holds
//! the seal rule. [`delete_step`] is the merge's first step. [`rounds`] inserts many records into
//! main at once, on the build pool, through [`fan_out`](super::online_build::fan_out). [`reachability`]
//! ends a merge: main's entry point, and a link to every record a search from it could not reach.

pub mod delete_step;

pub mod fold;

pub mod insert;

mod link_blocks;

pub mod linker;

pub mod reachability;

pub mod rounds;

pub mod search;

pub mod search_graph;
