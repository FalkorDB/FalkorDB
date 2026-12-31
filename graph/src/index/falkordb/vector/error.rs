//! Why the vector index's code cannot go on: something it keeps true does not hold. That is a bug,
//! never a user's input. Only [`WriteError::NotWanted`] is no bug.

#[cfg(test)]
use std::{error, fmt, panic::Location};

use thiserror::Error;

/// Why a graph cannot be written any further. The graph may be half written, so the caller drops
/// it, publishes nothing and reports the error, unless it is [`Self::NotWanted`].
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
    #[error("a task of the build pool did not end")]
    TaskLost,
    /// Not a bug, so nothing to report: the index was dropped, the graph is gone, or the builder has stopped.
    #[error("the work is no longer wanted")]
    NotWanted,
}

/// Why a search gives no rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SearchError {
    #[error("the query has {got} dimensions, the index {expected}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("id {0} has no score")]
    NoScore(u64),
}

/// What a test returns, so that it can use `?`.
#[cfg(test)]
pub type TestResult<T = ()> = Result<T, TestError>;

/// An error in a test, and the line of the `?` that met it, which `?` alone does not report.
#[cfg(test)]
pub struct TestError(String);

#[cfg(test)]
impl fmt::Debug for TestError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
impl<E: error::Error> From<E> for TestError {
    #[track_caller]
    fn from(error: E) -> Self {
        Self(format!("{}: {error:?}", Location::caller()))
    }
}
