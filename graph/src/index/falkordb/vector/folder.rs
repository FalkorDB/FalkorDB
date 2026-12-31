//! The folder: the job that folds the graphs commits added to a vector index into the open P, oldest
//! first, and seals P when the seal rule says ([`SealInputs::seal`]). What it shares with other jobs is
//! in [`jobs`](crate::index::falkordb::jobs).
//!
//! **What requests a fold** ([`IndexJob::request`]): a commit whose version has unfolded graphs,
//! the build's last batch, as P is not sealed before, and the end of P's idle second, from the
//! builder's timer, which is not set while a sealed P waits.
//!
//! An index has at most one folder at a time ([`RunRequests`]), so nothing else changes P or the oldest
//! unfolded graphs, and a fold is never overtaken.
//!
//! [`SealInputs::seal`]: super::fold::SealInputs::seal

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use super::version::{VectorIndexVersion, VectorName, VectorSchedules};
use crate::graph::graph::Graph;
use crate::graph::mvcc_graph::MvccGraph;
use crate::index::falkordb::jobs::{IndexJob, JobError, JobTarget, RunRequests};
use crate::index::falkordb::online_build::Builder;
use crate::index::falkordb::versioned::IndexEntry;

/// When the folder of one index runs.
#[derive(Default)]
pub struct FoldSchedule {
    requests: RunRequests,
    /// The timer is to request a fold.
    timer_set: AtomicBool,
}

/// The folder of one index.
#[derive(Clone)]
pub struct FoldJob {
    target: JobTarget<VectorIndexVersion>,
    schedules: Arc<VectorSchedules>,
}

impl FoldJob {
    /// The folder of the index on `name` in `graph`, whose entry in some published version is `entry`.
    pub fn new(
        builder: &Arc<Builder>,
        graph: Weak<MvccGraph>,
        name: &VectorName,
        entry: &IndexEntry<VectorIndexVersion>,
    ) -> Self {
        Self {
            target: JobTarget::new(builder, graph, name, entry),
            schedules: Arc::clone(&entry.index.schedules),
        }
    }

    /// Requests a fold of each vector index that has unfolded graphs in `version`, the one published in
    /// `graph`.
    pub fn request_all(
        builder: &Arc<Builder>,
        graph: &Arc<MvccGraph>,
        version: &Graph,
    ) {
        for (name, entry) in &version.falkordb_index.vector_indexes {
            if entry.index.has_unfolded() {
                Self::new(builder, Arc::downgrade(graph), name, entry).request();
            }
        }
    }

    /// Has the timer request a fold when P, in `index`, has been idle for long enough, unless a sealed P
    /// waits. One timer at a time: if P takes a graph in before then, the fold it requests sets the next.
    fn set_timer(
        &self,
        index: &VectorIndexVersion,
    ) {
        let schedule = &self.schedules.fold;
        if let Some(due) = index.idle_seal_due()
            && !schedule.timer_set.swap(true, Ordering::AcqRel)
        {
            let folder = self.clone();
            self.target.builder.run_at(due, move || {
                let schedule = &folder.schedules.fold;
                schedule.timer_set.store(false, Ordering::Release);
                folder.request();
            });
        }
    }
}

impl IndexJob for FoldJob {
    type Index = VectorIndexVersion;

    const NAME: &'static str = "fold";

    fn target(&self) -> &JobTarget<VectorIndexVersion> {
        &self.target
    }

    fn requests(&self) -> &RunRequests {
        &self.schedules.fold.requests
    }

    /// Makes and publishes the next fold, if there is one, and returns whether there was. If not, sets
    /// the timer for P's idle second.
    ///
    /// # Errors
    ///
    /// If it published nothing though there may be a fold to make.
    fn step(&self) -> Result<bool, JobError> {
        let version = self.target.read()?;
        let entry = self.target.entry(&version)?;
        let source = VectorIndexVersion::vector_source(&version, &self.target.name);
        let Some((attributes, attribute)) = source else {
            return Ok(false);
        };
        let index = &entry.index;
        let Some(fold) = index.next_fold(entry.is_building(), attributes, attribute)? else {
            self.set_timer(index);
            return Ok(false);
        };
        self.target.publish(|index| index.take_fold(&fold))?;
        #[cfg(feature = "vector-index")]
        fold.count_in_stats();
        Ok(true)
    }
}
