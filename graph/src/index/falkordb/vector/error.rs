//! Why the vector index's code cannot go on: something it keeps true does not hold. That is a bug,
//! never a user's input.

use thiserror::Error;

/// Why a graph cannot be written any further. The graph may be half written, so the caller drops
/// it, publishes nothing and reports the error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WriteError {
    #[error("id {0} has no vector of the index's dimension")]
    NoVector(u64),
    #[error("id {0} has no record")]
    NoRecord(u64),
    #[error("{links} links are too many for id {id}")]
    TooManyLinks { id: u64, links: usize },
    #[error("the block that holds id {0} is broken, or too small for its links")]
    BrokenBlock(u64),
    #[error("id {id} is not among those that link to id {link}")]
    NotLinked { id: u64, link: u64 },
    #[error("no link can make way for one to id {0}")]
    NoSpareLink(u64),
    #[error("id {0} is in the graph already")]
    AlreadyIn(u64),
    #[error("a newer graph decides id {0}")]
    NewerDecides(u64),
    #[error("no newer graph decides id {0}")]
    NoNewerDecides(u64),
    #[error("main holds a tombstone")]
    MainHasTombstone,
    #[error("the linkers given are not those of the deleted id {0}")]
    OtherLinkers(u64),
    #[error("a task still holds the round that ended")]
    RoundHeld,
}

/// Why a search gives no rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SearchError {
    #[error("the query has {got} dimensions, the index {expected}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("id {0} has no score")]
    NoScore(u64),
}
