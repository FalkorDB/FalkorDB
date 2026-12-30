//! What the background jobs of an index share, whatever its kind (#4030, Design "The write pipeline").

use thiserror::Error;

use super::vector::error::WriteError;
use crate::graph::mvcc_graph::CommitError;

/// Why a job's step published nothing, though there may be something to do. What it made is thrown
/// away. Only [`Self::Vector`] and [`Self::Commit`] are failures, which only a bug makes happen.
#[derive(Debug, PartialEq, Eq, Error)]
pub(crate) enum JobError {
    /// The index was dropped, or dropped and created again, its graph is gone, or the builder has
    /// stopped.
    #[error("the job is no longer wanted")]
    NotWanted,
    #[error("what the job read is no longer the published index's")]
    Overtaken,
    /// The job could not write a vector index's graph.
    #[error(transparent)]
    Vector(WriteError),
    #[error(transparent)]
    Commit(#[from] CommitError),
}

impl From<WriteError> for JobError {
    fn from(error: WriteError) -> Self {
        match error {
            WriteError::NotWanted => Self::NotWanted,
            error => Self::Vector(error),
        }
    }
}
