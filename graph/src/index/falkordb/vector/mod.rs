//! The native vector index (#4030).
//!
//! [`search_graph`] is one Vamana graph's storage: entity ids and links, no vectors. Its links sit
//! in [`link_blocks`]. [`search`] is the KNN search over a version's graphs. This is pure code:
//! nothing here calls the engine.
//! [`linker`] holds the rules that choose links, and [`insert`] writes into one graph: inserts,
//! rewrites and tombstones. [`fold`] folds the oldest frozen graphs into the open P, and holds
//! the seal rule. [`delete_step`] is the merge's first step. [`rounds`] inserts many records into
//! main at once, on its caller's thread and the build pool's, through
//! [`fan_out`](super::online_build::fan_out). [`reachability`] ends a merge: main's entry point, and a link to every record a search from it could not reach.
//! [`error`] is what they return when they cannot go on.
//! [`version`] is one index in one version of the graph: its options, and the graphs a query
//! searches.

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4326"))]
pub mod delete_step;

pub mod error;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4325"))]
pub mod fold;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4321"))]
pub mod insert;

mod link_blocks;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4321"))]
pub mod linker;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4321"))]
pub mod reachability;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4321"))]
pub mod rounds;

#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4321"))]
pub mod search;

pub mod search_graph;

#[cfg_attr(
    not(any(test, feature = "vector-index")),
    expect(
        dead_code,
        reason = "CREATE makes no native vector index without the feature"
    )
)]
pub mod version;
