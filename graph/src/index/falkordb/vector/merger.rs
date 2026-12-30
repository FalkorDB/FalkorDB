//! The merger: the job that makes a new main of a vector index's main and its oldest sealed P
//! ([`VectorIndexVersion::merge`]). What it shares with other jobs is in
//! [`jobs`](crate::index::falkordb::jobs).
//!
//! **What requests a merge** ([`IndexJob::request`]): a fold that sealed P, or found one sealed already,
//! whose merge failed or still runs. The merger goes on until no P is sealed.
//!
//! **Its publish requests a fold**, as the folder may have a P to seal: while one waits for its merge,
//! another is sealed only at 50,000 entries.
//!
//! **During the build** nothing merges: a batch skips the ids a newer graph decides, so those entries
//! have to stay there. An index has at most one merger at a time ([`RunRequests`]), so once it is built
//! nothing else changes main or the oldest sealed P, and a merge is never overtaken.

use std::sync::Arc;

use super::folder::FoldJob;
use super::version::{VectorIndexVersion, VectorSchedules};
use crate::index::falkordb::jobs::{IndexJob, JobError, JobTarget, RunRequests};
#[cfg(feature = "vector-index")]
use crate::mvcc_stats::{self, Event};

/// The merger of one index.
pub struct MergeJob {
    pub(super) target: JobTarget<VectorIndexVersion>,
    pub(super) schedules: Arc<VectorSchedules>,
}

impl IndexJob for MergeJob {
    type Index = VectorIndexVersion;

    const NAME: &'static str = "merge";

    fn target(&self) -> &JobTarget<VectorIndexVersion> {
        &self.target
    }

    fn requests(&self) -> &RunRequests {
        &self.schedules.merge
    }

    /// Merges the oldest sealed P into main, on this thread and those of the pool that are free, and
    /// publishes that. Returns whether there was one.
    ///
    /// # Errors
    ///
    /// If it published nothing though there may be a merge to make.
    fn step(&self) -> Result<bool, JobError> {
        let target = &self.target;
        let version = target.read()?;
        let entry = target.entry(&version)?;
        let source = VectorIndexVersion::vector_source(&version, &target.name);
        let (Some((attributes, attribute)), false) = (source, entry.is_building()) else {
            return Ok(false);
        };
        let is_wanted = || {
            #[cfg(test)]
            target.builder.run_before_wanted();
            (target.read()).is_ok_and(|version| target.entry(&version).is_ok())
        };
        let workers = target.builder.workers(&is_wanted);
        let Some(main) = entry.index.merge(attributes, attribute, &workers)? else {
            return Ok(false);
        };
        // The main that is thrown away, the old one or a refused new one, is held here until the lock is
        // released: freeing it is long work.
        let main = Arc::new(main);
        target.publish(|index| index.take_merge(&entry.index, Arc::clone(&main)))?;
        #[cfg(feature = "vector-index")]
        mvcc_stats::record(Event::VectorMerge);
        let folder = FoldJob {
            target: target.clone(),
            schedules: Arc::clone(&self.schedules),
        };
        folder.request();
        Ok(true)
    }
}
