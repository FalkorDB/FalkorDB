//! What the background jobs of an index share, whatever its kind (#4030, Design "The write pipeline").
//! They run on the builder's pool ([`online_build`]).
//!
//! **A job** ([`IndexJob`]) takes one step after another until one finds nothing to do. A step reads the
//! published version with no lock held ([`JobTarget::read`]), makes something of it, and publishes that
//! in one new version ([`JobTarget::publish`]).
//!
//! **During the build** jobs and batches publish side by side. A batch that a job overtook catches up
//! ([`VersionedIndex::indexer_catch_up`]): it keeps its own copy of what the batches build, and takes the
//! rest from the published version. So a job must not change what the batches build: such a batch would
//! undo the change.
//!
//! **A step that fails** ([`JobError::Vector`], [`JobError::Commit`]) publishes nothing, and the job
//! logs one warning. The index answers as before, and the next request runs the job again.
//!
//! [`online_build`]: super::online_build

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use thiserror::Error;

use super::online_build::Builder;
use super::vector::error::WriteError;
use super::versioned::{IndexEntry, VersionedIndex};
use crate::graph::graph::Graph;
use crate::graph::mvcc_graph::{CommitError, MvccGraph};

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

/// How many requests to run a job came since it last rested. One index has one of these for each kind
/// of job. While the count is above 0 the job is on the pool, or runs, so there is never a second one.
#[derive(Default)]
pub(crate) struct RunRequests(AtomicUsize);

impl RunRequests {
    /// Adds a request. Returns whether it is the first: the caller then puts the job on the pool. A job
    /// that is there already sees the request.
    pub fn add(&self) -> bool {
        self.0.fetch_add(1, Ordering::AcqRel) == 0
    }

    /// Runs one `step` of the job. Returns whether the job has to run again: the step says so, or a
    /// request came since it began. If not, the job rests, and the count is 0.
    pub fn run_step(
        &self,
        step: impl FnOnce() -> bool,
    ) -> bool {
        // Read before the step reads the published version, which then has what each of these requests
        // was about.
        let seen = self.0.load(Ordering::Acquire);
        let rests = || (self.0).compare_exchange(seen, 0, Ordering::AcqRel, Ordering::Acquire);
        step() || rests().is_err()
    }
}

/// A background job of one index. It takes one [`Self::step`] after another until one finds nothing to
/// do, and rests until the next [`Self::request`].
pub(crate) trait IndexJob: Sized + Send + 'static {
    type Index: VersionedIndex;

    /// What a warning calls the job.
    const NAME: &'static str;

    fn target(&self) -> &JobTarget<Self::Index>;

    /// The requests to run this job on this index.
    fn requests(&self) -> &RunRequests;

    /// Makes the next piece of the job's work and publishes it ([`JobTarget::publish`]), and returns
    /// whether there was one.
    ///
    /// # Errors
    ///
    /// If it published nothing though there may be something to do.
    fn step(&self) -> Result<bool, JobError>;

    /// Has the job run at least once more from now on, and starts it if it rests.
    fn request(self) {
        let is_first = self.requests().add();
        if is_first {
            self.submit();
        }
    }

    /// Puts the job on the pool.
    fn submit(self) {
        let builder = Arc::clone(&self.target().builder);
        builder.spawn(move || self.run());
    }

    /// One step, on a worker of the pool, and a warning if it failed. The job goes back to the pool's
    /// end while it publishes, and for a request that came during the step.
    fn run(self) {
        let step = || match self.step() {
            Ok(published) => published,
            Err(JobError::NotWanted | JobError::Overtaken) => false,
            Err(why) => {
                let (job, target) = (Self::NAME, self.target());
                let index = Self::Index::describe(&target.name);
                target.builder.host.warn(&format!(
                    "{index}: a {job} was not published ({why}). The index answers as before, and the \
                     next {job} tries again."
                ));
                false
            }
        };
        let runs_again = self.requests().run_step(step);
        if runs_again {
            self.submit();
        }
    }
}

/// One generation of one index of kind `K`, as its jobs reach it.
#[derive(Clone)]
pub(crate) struct JobTarget<K: VersionedIndex> {
    pub builder: Arc<Builder>,
    /// Held weakly, so that a job does not keep a deleted graph.
    graph: Weak<MvccGraph>,
    pub name: K::Name,
    generation: u64,
}

impl<K: VersionedIndex> JobTarget<K> {
    /// The index on `name` in `graph`, whose entry in some published version is `entry`.
    pub fn new(
        builder: &Arc<Builder>,
        graph: Weak<MvccGraph>,
        name: &K::Name,
        entry: &IndexEntry<K>,
    ) -> Self {
        Self {
            builder: Arc::clone(builder),
            graph,
            name: name.clone(),
            generation: entry.generation,
        }
    }

    /// The published version.
    ///
    /// # Errors
    ///
    /// [`JobError::NotWanted`] if the graph is gone, or the builder has stopped.
    pub fn read(&self) -> Result<Arc<Graph>, JobError> {
        let graph = self.graph.upgrade().filter(|_| !self.builder.stopped());
        Ok(graph.ok_or(JobError::NotWanted)?.read())
    }

    /// The index in `version`.
    ///
    /// # Errors
    ///
    /// [`JobError::NotWanted`] if `version` does not have this generation of it.
    pub fn entry<'version>(
        &self,
        version: &'version Graph,
    ) -> Result<&'version IndexEntry<K>, JobError> {
        let entry = K::entry(&version.falkordb_index, &self.name);
        let entry = entry.filter(|entry| entry.generation == self.generation);
        entry.ok_or(JobError::NotWanted)
    }

    /// [`Self::entry`], to change.
    fn entry_mut<'version>(
        &self,
        version: &'version mut Graph,
    ) -> Result<&'version mut IndexEntry<K>, JobError> {
        let entry = K::entry_mut(&mut version.falkordb_index, &self.name);
        let entry = entry.filter(|entry| entry.generation == self.generation);
        entry.ok_or(JobError::NotWanted)
    }

    /// Publishes what a step made ([`MvccGraph::commit_job`]), and counts the job. `change` puts it into
    /// the index, once it has checked that what the step read is still there. The caller keeps what it
    /// read until this returns, so that what `change` takes out of the index is not freed under the
    /// host's lock.
    ///
    /// # Errors
    ///
    /// What `change` returns, [`JobError::Commit`] if the version is refused, or
    /// [`JobError::NotWanted`]. Nothing is published.
    pub fn publish(
        &self,
        change: impl FnOnce(&mut K) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        let graph = self.graph.upgrade().ok_or(JobError::NotWanted)?;
        let (mut change, mut published) = (Some(change), Err(JobError::NotWanted));
        self.builder.host.publish(&mut || {
            // The builder may have stopped while the job waited for the lock.
            let Some(change) = change.take().filter(|_| !self.builder.stopped()) else {
                return;
            };
            #[cfg(test)]
            if self.builder.refuse_publish.swap(false, Ordering::SeqCst) {
                published = Err(CommitError::Stale.into());
                return;
            }
            published = graph.commit_job(|version| {
                let entry = self.entry_mut(version)?;
                change(&mut entry.index)?;
                entry.count_job();
                Ok(())
            });
        });
        published
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However many requests come, one job is on the pool, and it ends only if it has seen the last.
    #[test]
    fn requests_start_one_job_and_none_is_lost() {
        let requests = RunRequests::default();
        assert!(requests.add());
        assert!((0..1_000).all(|_| !requests.add()));
        let step = || {
            assert!(!requests.add(), "a request while the job runs");
            false
        };
        assert!(requests.run_step(step), "the job runs again for it");
        assert!(requests.run_step(|| true), "and as long as the step asks");
        assert!(!requests.run_step(|| false));
        assert!(requests.add(), "the next request starts another");
    }
}
