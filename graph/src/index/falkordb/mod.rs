//! The FalkorDB index (the in-repo replacement for RediSearch).
//!
//! The only Range index: [`data_structures`] is its substrate (the CoW B⁺-tree), and the index
//! proper is the [`range`] column with its numeric ([`encode`]), [`tag`] and [`geo`] kinds, and the
//! hooks that turn graph writes into index changes. Fulltext indexes are RediSearch's, and so are
//! Vector indexes unless the `vector-index` feature is on, which makes them [`vector`]'s.
//! The [`cch`] shortest-path index's state is a field of the same
//! [`FalkorDbIndex`](falkordb_index::FalkorDbIndex).

pub mod data_structures;

pub mod cch;

pub mod docs;

pub mod encode;

pub mod falkordb_index;

pub mod geo;

pub mod graph_writes;

#[expect(dead_code, reason = "no caller until the folder")]
pub mod jobs;

pub mod numeric;

pub mod online_build;

pub mod pending_writes;

pub mod range;

pub mod tag;

pub mod timer;

pub mod tuples;

pub mod unique;

pub(crate) mod vector;

pub mod versioned;
