//! The folder: the job that folds the graphs commits added to a vector index into the open P, oldest
//! first, and seals P when the seal rule says ([`SealInputs::seal`]). What it shares with other jobs is
//! in [`jobs`](crate::index::falkordb::jobs).
//!
//! **What requests a fold** ([`IndexJob::request`]): a commit whose version has unfolded graphs,
//! the build's last batch, as P is not sealed before, a merge, as it lets the next P be sealed, and a
//! query that finds P due for its seal, as once P is idle. An idle P waits for one of the last two: only a
//! query gains from its seal.
//!
//! An index has at most one folder at a time ([`RunRequests`]), so nothing else changes P or the oldest
//! unfolded graphs, and a fold is never overtaken.
//!
//! [`SealInputs::seal`]: super::fold::SealInputs::seal

use std::sync::{Arc, OnceLock, Weak};

use super::merger::MergeJob;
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
    /// The graph, for a query that requests a seal, as it has one version of the graph alone. The first
    /// job leaves it: there is no P to seal before.
    graph: OnceLock<Weak<MvccGraph>>,
}

/// The folder of one index.
#[derive(Clone)]
pub struct FoldJob {
    pub(super) target: JobTarget<VectorIndexVersion>,
    pub(super) schedules: Arc<VectorSchedules>,
}

impl FoldJob {
    /// The folder of the index on `name` in `graph`, whose entry in some published version is `entry`.
    pub fn new(
        builder: &Arc<Builder>,
        graph: Weak<MvccGraph>,
        name: &VectorName,
        entry: &IndexEntry<VectorIndexVersion>,
    ) -> Self {
        let schedules = Arc::clone(&entry.index.schedules);
        schedules.fold.graph.get_or_init(|| Weak::clone(&graph));
        Self {
            target: JobTarget::new(builder, graph, name, entry),
            schedules,
        }
    }

    /// The merger of the same index.
    pub(crate) fn merger(&self) -> MergeJob {
        MergeJob {
            target: self.target.clone(),
            schedules: Arc::clone(&self.schedules),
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

    /// Requests the seal of P in the index on `name`, if it is due in `version`, which a query reads.
    /// The query does not wait for it. The folder asks the published version again, so an old `version`
    /// costs a step that does nothing.
    #[cfg(feature = "vector-index")]
    pub fn request_seal(
        builder: &Arc<Builder>,
        version: &Graph,
        name: &VectorName,
    ) {
        if let Some(entry) = version.falkordb_index.vector_indexes.get(name)
            && entry.index.is_seal_due()
            && let Some(graph) = entry.index.schedules.fold.graph.get()
        {
            Self::new(builder, Weak::clone(graph), name, entry).request();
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

    /// Makes and publishes the next fold, if there is one, and returns whether there was.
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
            return Ok(false);
        };
        self.target.publish(|index| index.take_fold(&fold))?;
        #[cfg(feature = "vector-index")]
        fold.count_in_stats();
        // A sealed P waits for its merge. One whose merge failed is merged again after this fold.
        if fold.seal || index.oldest_sealed().is_some() {
            self.merger().request();
        }
        Ok(true)
    }
}
