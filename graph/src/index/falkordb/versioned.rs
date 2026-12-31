//! What every native index carries, whatever its kind: its build state, and the two sides that
//! change it, writers and indexer batches.
//!
//! A kind ([`IndexColumn`], for one) implements [`VersionedIndex`]: how it
//! records a writer's changes, and how it reads and adds an indexer batch. The lifecycle around
//! those operations is written once here, over [`IndexEntry<K>`], and never names a kind.

use std::fmt;
use std::sync::Arc;

use roaring::RoaringTreemap;
use thiserror::Error;

use crate::entity_type::EntityType;
use crate::graph::graph::Graph;

use super::falkordb_index::{FalkorDbIndex, IndexColumn, IndexKey};
use super::online_build::Workers;
use super::tuples::EncodedTuples;
use super::vector::error::WriteError;
use super::vector::version::VectorIndexVersion;

/// Build state of a versioned index, generic over its kind's cursor.
///
/// An index is filled by indexer batches. A batch reads the next entities from the cursor at the
/// values they hold *then* ([`VersionedIndex::indexer_read`]), adds them, and moves the cursor past
/// them ([`IndexEntry::indexer_apply`]). The batch that reaches the end flips the index
/// [`Ready`](Self::Ready). While [`Building`](Self::Building), no read is served from the index: a
/// Range column answers with a [`ScanFilter`](super::falkordb_index::ScanFilter) and the read path
/// scans instead, and a KNN query is refused. `CREATE INDEX` leaves its index `Building` for the
/// background builder ([`online_build`](super::online_build)); an RDB load fills a column in one
/// batch over every entity, so it is `Ready` once the graph is loaded.
///
/// A vector index keeps the batches' vectors in a graph of their own, main, and writers' in newer
/// graphs, whose entry for an entity decides over main's. So a batch and a writer change different
/// parts of it, and what follows is about the other kinds.
///
/// A `Building` index holds exactly the current tuples of the entities below its cursor, and
/// nothing at or above it. Live writes keep that true ([`VersionedIndex::writer_record`]). An
/// addition for an entity below the cursor is applied, and one for an entity at or above it is
/// not, since the batch that reaches the entity reads its value then. Every removal is applied,
/// because an id's place can move past the cursor within one unit of work: an edge behind it is
/// deleted and its id reused by an edge ahead of it, so the place no longer tells whether the
/// index holds the deleted edge's tuples. Removing a tuple the index does not hold changes
/// nothing. Additions are dropped before a unit's changes collapse to the last per tuple, so a
/// tuple the unit removed and added back, as the reused id's new edge can, is still removed. This
/// is how C populates an index (`src/index/index_construct.c`), in batches interleaved with
/// writes.
///
/// While `Building`, the index also keeps which entities writers changed in it ([`Written`]), so a
/// batch read before them, or a writer's fork made before a batch, can take them again. A `Ready`
/// index keeps none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BuildState<C> {
    /// Some entities are not indexed yet, so no read is served from the index.
    Building {
        /// Where the next indexer batch resumes.
        next: C,
        /// How many entities the build's batches have read ([`IndexerBatch::read`]), which sizes
        /// the builder's next batch. Only a batch moves it, as it moves `next`: a writer's rebase
        /// takes the published copy's, and a batch's catch-up the batch's. Entities created or
        /// deleted behind the cursor do not change it.
        read: u64,
        /// The entities writers changed in the index.
        written: Written,
    },
    /// Every entity is indexed — the index serves reads.
    Ready,
}

impl<C: Copy> BuildState<C> {
    /// `Building` from `next`, with no entity read or written yet.
    pub(crate) fn building(next: C) -> Self {
        Self::Building {
            next,
            read: 0,
            written: Written::default(),
        }
    }

    /// Where the next indexer batch resumes, or `None` once `Ready`.
    pub(crate) const fn next(&self) -> Option<C> {
        match self {
            Self::Building { next, .. } => Some(*next),
            Self::Ready => None,
        }
    }
}

/// The entities writers changed in a `Building` index, every staged change counted, even one the
/// cursor kept out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Written {
    /// Since a batch last committed on the index. A batch read before some of them were written
    /// catches up on them at its commit ([`VersionedIndex::indexer_catch_up`]).
    pub(crate) since_last_indexer_step: Arc<RoaringTreemap>,
    /// By this version, until it is published. A writer whose fork batches have moved past
    /// re-applies them as it escalates ([`VersionedIndex::writer_rebase`]); published, they join
    /// `since_last_indexer_step`.
    pub(crate) by_this_version: RoaringTreemap,
}

/// The name of any versioned index: what the builder's jobs, a commit's report of what it created
/// and every per-index dispatch key on.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum IndexId {
    /// A tuple column: `(label, attr)` of a node label or a relationship type.
    Column(EntityType, IndexKey),
    /// A vector index: `(label, attr)` of a node label or a relationship type.
    Vector(EntityType, IndexKey),
}

/// One versioned index: the kind's own structure plus its build state.
///
/// The kind (`K`) is only the data: a column's tuples, a vector index's graphs. The build state is
/// the entry's, as are the generation and the batch count, so the build's rules are written once
/// here for every kind. That is why a kind's operations are handed the state
/// ([`VersionedIndex::writer_record`] and the rest) rather than reading it from `self`.
#[derive(Clone)]
pub(crate) struct IndexEntry<K: VersionedIndex> {
    pub(crate) index: K,
    pub(crate) state: BuildState<K::Cursor>,
    /// Which build of which index this is. An index dropped and created again under the same name has
    /// another, and so has one whose build an AOF's replay starts.
    pub(crate) generation: u64,
    /// Indexer batches applied to this index. Only a batch moves it, so a batch's copy one ahead
    /// of the published copy means no other batch committed on the index since the batch's
    /// version was made.
    indexer_commits: u64,
    /// Background jobs published on this index, other than its build's batches: a vector index's
    /// folds, seals and merges. They change no entity and leave what the batches build alone, so
    /// they are counted apart: a writer they overtook rebases ([`Graph::overtaken`]), and a batch
    /// they overtook is caught up on, not discarded ([`Self::discarded_against`]).
    job_commits: u64,
}

/// One indexer batch of index `name`: the work it read, and where the index's next batch resumes
/// (`None`: the batch reached the end).
pub(crate) struct IndexerBatch<K: VersionedIndex> {
    pub(crate) name: K::Name,
    pub(crate) work: K::Batch,
    pub(crate) next: Option<K::Cursor>,
    /// How many entities the batch read, counted as its budget. A node batch that stops short of the
    /// end reads exactly that many ([`VersionedIndex::indexer_read`]); an edge batch also reads the
    /// rest of the multi-edge pair it stops in, so it can read more. One that reaches the end flips
    /// the index `Ready`, after which the count is not read.
    pub(crate) read: u64,
    /// The most writers' changes the batch's commit catches up on, if it has to: entities
    /// refreshed, or tuples inserted, the batch's and those of the written entities it reads
    /// again, as [`CatchUp`] chooses. Past it the commit publishes nothing
    /// ([`Discarded::CatchUpTooLarge`]). `None`: no limit.
    pub(crate) catch_up_limit: Option<u64>,
}

/// An indexer batch of any kind, as a builder's job keeps it from the version it was applied
/// to ([`Graph::indexer_prepare_with`]) to its commit
/// ([`MvccGraph::commit_indexer_batch`](crate::graph::mvcc_graph::MvccGraph::commit_indexer_batch)).
pub(crate) struct PreparedBatch(Prepared);

/// [`PreparedBatch`] by kind.
enum Prepared {
    Column(IndexerBatch<IndexColumn>),
    Vector(IndexerBatch<VectorIndexVersion>),
}

impl PreparedBatch {
    /// Have the batch's commit publish nothing rather than catch up on more than `limit` of
    /// writers' changes under the host's locks ([`IndexerBatch::catch_up_limit`]).
    pub(crate) const fn limit_catch_up(
        &mut self,
        limit: u64,
    ) {
        match &mut self.0 {
            Prepared::Column(batch) => batch.catch_up_limit = Some(limit),
            Prepared::Vector(batch) => batch.catch_up_limit = Some(limit),
        }
    }
}

/// Why an indexer batch could not be added to its index ([`VersionedIndex::indexer_add`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub(crate) enum BatchError {
    /// Not a bug, so nothing to report: the index was dropped, the graph is gone, or the builder
    /// has stopped.
    #[error("the batch is no longer wanted")]
    NotWanted,
    /// A vector index could not be written: a bug.
    #[error(transparent)]
    Vector(WriteError),
}

impl From<WriteError> for BatchError {
    fn from(error: WriteError) -> Self {
        match error {
            WriteError::NotWanted => Self::NotWanted,
            error => Self::Vector(error),
        }
    }
}

/// How an indexer batch went in: what its commit published, given what committed since its
/// version was made ([`Graph::indexer_fit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexerCommit {
    /// Nothing committed since: the batch's version was published as it is.
    Same,
    /// Only other indexes' batches and jobs committed since: the batch's index was put into a new build
    /// version of the published one, which was published.
    Swap,
    /// Writers, or jobs of the batch's index, committed since, and no other batch on it: the index as
    /// the batch left it, caught up on what they changed in it, was put into a new build version of
    /// the published one, which was published.
    CatchUp(CatchUp),
    /// The batch's own work was discarded and nothing was published, for the reason given. The
    /// index's next batch starts from the published index's cursor.
    Discarded(Discarded),
}

/// How an indexer batch caught up with writes committed after it was read
/// ([`IndexerCommit::CatchUp`]). A column's takes the cheaper way, as [`REFRESH_COST`] decides, and
/// a vector index's always refreshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CatchUp {
    /// What the writers changed was put in the batch's index: a column refreshes the entities.
    Refresh,
    /// The batch was inserted into the published index, without the entities the writers
    /// changed. Those of them in the batch's range were then added with their published values.
    Insert,
}

/// The cost of refreshing one entity, counted in inserted tuples; both happen under the host's
/// locks. When writers committed after a batch was read, the batch refreshes the entities they
/// changed if `changed * REFRESH_COST` is less than its tuple count, and inserts itself otherwise
/// ([`CatchUp`]).
///
/// The real ratio depends on how the batch's values are spread over the column. Measured on 2M
/// nodes with batches of 10,000 (`0742bcefb`, the online build's first branch):
///
/// - refreshing an entity cost 0.5–1.8 µs;
/// - inserting a tuple cost 0.31–0.35 µs when the values were scattered, and 0.010–0.015 µs when
///   they were consecutive.
///
/// That is a ratio of about 2–5 for scattered values and 40–100 for consecutive ones. At 10, the
/// wrong choice costs about 1.5 ms of extra lock time either way.
pub(crate) const REFRESH_COST: u64 = 10;

/// Whether a batch of `batch` tuples refreshes the `written` entities or inserts itself: refresh
/// if that is cheaper, counting each entity as [`REFRESH_COST`] tuples.
const fn catch_up_by(
    written: u64,
    batch: usize,
) -> CatchUp {
    if written.saturating_mul(REFRESH_COST) < batch as u64 {
        CatchUp::Refresh
    } else {
        CatchUp::Insert
    }
}

/// Why an indexer batch's own work was discarded ([`IndexerCommit::Discarded`]): it published
/// nothing, and the index's next batch starts from the published cursor. Nothing a writer
/// committed is discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Discarded {
    /// The index was dropped, or dropped and created again.
    Gone,
    /// Another batch committed on the same index since. The builder runs one job per generation of
    /// an index, so this is a bug in that exclusion. It leaves nothing wrong: the later batch
    /// publishes nothing.
    AnotherBatch,
    /// Writers changed more of the index while the batch was read than its commit may catch up
    /// on ([`PreparedBatch::limit_catch_up`]). The index is unchanged, and still `Building`.
    CatchUpTooLarge,
}

/// What a kind of index does on each side of its lifecycle. The state those operations move is
/// [`IndexEntry<K>`]'s, the same for every kind: `self` is the kind's data alone, so each operation
/// is handed the state.
pub(crate) trait VersionedIndex: Clone + Sized {
    /// Where a `Building` index's next batch resumes, and an entity's place in that order.
    type Cursor: Copy + Eq + fmt::Debug;
    /// One unit of work's staged changes to one index.
    type Changes;
    /// What one indexer batch read, ready to add.
    type Batch;
    /// How an index of this kind is found in a version's [`FalkorDbIndex`].
    type Name: Clone + fmt::Debug;
    /// Buffers [`writer_record`](Self::writer_record) reuses from one index to the next.
    type Scratch: Default;

    /// What a warning about index `name` calls it.
    fn describe(name: &Self::Name) -> String {
        format!("native index {name:?}")
    }

    /// Index `name` in `index`, if it exists.
    fn entry<'a>(
        index: &'a FalkorDbIndex,
        name: &Self::Name,
    ) -> Option<&'a IndexEntry<Self>>;

    /// Index `name` in `index`, if it exists, to change.
    fn entry_mut<'a>(
        index: &'a mut FalkorDbIndex,
        name: &Self::Name,
    ) -> Option<&'a mut IndexEntry<Self>>;

    /// Writer side: apply one unit of work's `changes`. While `state` is `Building`, an addition
    /// is applied only for an entity `place` puts below the cursor, and every removal is applied,
    /// wherever `place` puts its entity or if it has none: removing a tuple the index does not hold
    /// changes nothing. Additions are dropped before the changes collapse to the last per tuple,
    /// so a dropped addition cannot cancel an earlier removal of the same tuple ([`BuildState`]
    /// says why).
    ///
    /// While `Building`, the id of every entity a change names goes into the state's
    /// [`Written::by_this_version`], whether the change is applied or not.
    fn writer_record(
        &mut self,
        state: &mut BuildState<Self::Cursor>,
        changes: Self::Changes,
        place: impl Fn(u64) -> Option<Self::Cursor>,
        scratch: &mut Self::Scratch,
    );

    /// Writer side, as it escalates: this is `published`'s copy of index `name`, which batches moved
    /// on after the writer's fork was made. Re-apply `written`, the entities the fork changed in
    /// it: their tuples as `published` has them come out, and as `fork` has them go in, while
    /// `state` is `Building` only for an entity `fork` places below the cursor.
    ///
    /// If the index was `Ready` in the fork already, only a background job can have moved it on, and
    /// `written` is empty: a kind with jobs takes the fork's changes from `fork`. A vector index does
    /// so always, as it holds them in graphs of their own.
    fn writer_rebase(
        &mut self,
        state: &BuildState<Self::Cursor>,
        name: &Self::Name,
        written: &RoaringTreemap,
        published: &Graph,
        fork: &Graph,
    );

    /// Indexer side, under the lock: this is the batch's copy of index `name`, read on
    /// `batch_version`, and writers committed since. Catch it up on `written`, the entities they
    /// changed in it: their tuples as `batch_version` has them come out, and as `published` has
    /// them go in, while `state` is `Building` only for an entity `published` places below the
    /// cursor. A vector index holds the writers' changes in graphs of their own, and takes those
    /// from `published` instead.
    fn indexer_catch_up(
        &mut self,
        state: &BuildState<Self::Cursor>,
        name: &Self::Name,
        written: &RoaringTreemap,
        batch_version: &Graph,
        published: &Graph,
    );

    /// Indexer side, off the lock: read index `name`'s batch from `from`, at most `budget`
    /// entities, at the values `version` holds. Also returns where the next batch resumes, or
    /// `None` when this one reaches the end.
    fn indexer_read(
        &self,
        version: &Graph,
        name: &Self::Name,
        from: Self::Cursor,
        budget: usize,
    ) -> (Self::Batch, Option<Self::Cursor>);

    /// Indexer side, off the lock: add `batch`, read from this same version. A kind that takes long
    /// over it shares the work with `workers`, and stops once the batch is not wanted.
    ///
    /// # Errors
    /// If the batch cannot be added, or is no longer wanted ([`BatchError::NotWanted`]). The index
    /// is unchanged.
    fn indexer_add(
        &mut self,
        batch: &mut Self::Batch,
        workers: &Workers<'_>,
    ) -> Result<(), BatchError>;

    /// Heap bytes this index's own structure holds in this version: every page it reaches,
    /// counted once, whether or not another version shares it. So the sizes of two versions that
    /// share pages do not add up; each says what that version would cost alone.
    fn memory_usage(&self) -> usize;
}

impl<K: VersionedIndex> IndexEntry<K> {
    pub(crate) const fn new(
        index: K,
        state: BuildState<K::Cursor>,
        generation: u64,
    ) -> Self {
        Self {
            index,
            state,
            generation,
            indexer_commits: 0,
            job_commits: 0,
        }
    }

    /// Counts a background job other than a batch, as it is published.
    pub(crate) const fn count_job(&mut self) {
        self.job_commits += 1;
    }

    /// Whether some entities are not indexed yet.
    pub(crate) const fn is_building(&self) -> bool {
        matches!(self.state, BuildState::Building { .. })
    }

    /// Where the next indexer batch resumes, or `None` once the index is `Ready`.
    pub(crate) const fn cursor(&self) -> Option<K::Cursor> {
        self.state.next()
    }

    /// Apply one unit of work's `changes`, as this index's state allows
    /// ([`VersionedIndex::writer_record`]).
    pub(crate) fn writer_record(
        &mut self,
        changes: K::Changes,
        place: impl Fn(u64) -> Option<K::Cursor>,
        scratch: &mut K::Scratch,
    ) {
        self.index
            .writer_record(&mut self.state, changes, place, scratch);
    }

    /// Heap bytes this index holds in this version: its structure ([`VersionedIndex::memory_usage`])
    /// and, while `Building`, the entities written since a batch last committed on it
    /// ([`Written::since_last_indexer_step`]), by their serialized size.
    /// [`Written::by_this_version`] is not counted: a published version, which is what
    /// `GRAPH.MEMORY USAGE` reads, always has it empty ([`Self::publish`]).
    pub(crate) fn memory_usage(&self) -> usize {
        let written = match &self.state {
            BuildState::Building { written, .. } if !written.since_last_indexer_step.is_empty() => {
                written.since_last_indexer_step.serialized_size()
            }
            _ => 0,
        };
        self.index.memory_usage() + written
    }

    /// Add an indexer batch's `work`, read from this same version, then move the cursor to `next`
    /// and count the `read` entities, or flip the index `Ready` when `next` is `None`. `false`,
    /// changing nothing, if the index is not `Building`.
    ///
    /// # Errors
    /// As [`VersionedIndex::indexer_add`]. Nothing is changed.
    fn indexer_apply(
        &mut self,
        work: &mut K::Batch,
        next: Option<K::Cursor>,
        read: u64,
        workers: &Workers<'_>,
    ) -> Result<bool, BatchError> {
        if !self.is_building() {
            return Ok(false);
        }
        self.index.indexer_add(work, workers)?;
        self.indexer_commits += 1;
        match (next, &mut self.state) {
            (
                Some(next),
                BuildState::Building {
                    next: cursor,
                    read: so_far,
                    written,
                },
            ) => {
                *cursor = next;
                *so_far = so_far.saturating_add(read);
                // The batch read every entity at this version's values, writers' changes included.
                if !written.since_last_indexer_step.is_empty() {
                    written.since_last_indexer_step = Arc::default();
                }
            }
            _ => self.state = BuildState::Ready,
        }
        Ok(true)
    }

    /// Ready this copy to be published: while `Building`, the entities this version changed join
    /// [`Written::since_last_indexer_step`].
    pub(crate) fn publish(&mut self) {
        if let BuildState::Building { written, .. } = &mut self.state {
            let mine = std::mem::take(&mut written.by_this_version);
            if !mine.is_empty() {
                *Arc::make_mut(&mut written.since_last_indexer_step) |= mine;
            }
        }
    }

    /// Why this copy of an index, which an indexer batch moved on, cannot go in over `published`,
    /// the published copy under its name: gone or created again (another generation), or moved
    /// on by another batch since. `None` if it follows it: the same index, one batch ahead.
    fn discarded_against(
        &self,
        published: Option<&Self>,
    ) -> Option<Discarded> {
        match published {
            Some(published) if published.generation == self.generation => {
                (published.indexer_commits + 1 != self.indexer_commits)
                    .then_some(Discarded::AnotherBatch)
            }
            _ => Some(Discarded::Gone),
        }
    }
}

impl FalkorDbIndex {
    /// Apply one indexer batch to this version ([`IndexEntry::indexer_apply`]). `false`, changing
    /// nothing, if the index is gone or no longer `Building`.
    ///
    /// # Errors
    /// As [`VersionedIndex::indexer_add`]. Nothing is changed.
    pub(crate) fn apply_indexer_batch<K: VersionedIndex>(
        &mut self,
        batch: &mut IndexerBatch<K>,
        workers: &Workers<'_>,
    ) -> Result<bool, BatchError> {
        K::entry_mut(self, &batch.name).map_or(Ok(false), |entry| {
            entry.indexer_apply(&mut batch.work, batch.next, batch.read, workers)
        })
    }
}

impl Graph {
    /// [`Self::indexer_prepare_with`] on this thread alone.
    #[cfg(test)]
    pub(crate) fn indexer_prepare(
        &mut self,
        id: &IndexId,
        budget: usize,
    ) -> Option<PreparedBatch> {
        let prepared = self.indexer_prepare_with(id, budget, &Workers::none());
        prepared.expect("the batch can be made")
    }

    /// One indexer batch of index `id` on this version: read its next entities at the values this
    /// version holds, at most `budget` of them, add them to the index and move its cursor. Returns
    /// the batch, for its commit, or `None`, changing nothing, if the index is not `Building`.
    ///
    /// # Errors
    /// As [`VersionedIndex::indexer_add`]. The version is unchanged.
    pub(crate) fn indexer_prepare_with(
        &mut self,
        id: &IndexId,
        budget: usize,
        workers: &Workers<'_>,
    ) -> Result<Option<PreparedBatch>, BatchError> {
        let prepared = match id {
            IndexId::Column(entity, key) => self
                .prepare_batch::<IndexColumn>((*entity, key.clone()), budget, workers)?
                .map(Prepared::Column),
            IndexId::Vector(entity, key) => self
                .prepare_batch::<VectorIndexVersion>((*entity, key.clone()), budget, workers)?
                .map(Prepared::Vector),
        };
        Ok(prepared.map(PreparedBatch))
    }

    /// How `batch`, applied to this version, a build version of an older published one
    /// ([`Self::new_build_version`]), fits `published`, the current one:
    /// - its index was dropped or created again since, or another batch committed on it:
    ///   [`IndexerCommit::Discarded`];
    /// - otherwise, a writer committed, or a fold of its index: [`IndexerCommit::CatchUp`], unless
    ///   the catch-up would do more than the batch's limit ([`Discarded::CatchUpTooLarge`]);
    /// - otherwise, nothing committed since: [`IndexerCommit::Same`];
    /// - otherwise only other indexes' batches and jobs did: [`IndexerCommit::Swap`].
    pub(crate) fn indexer_fit(
        &self,
        published: &Self,
        batch: &PreparedBatch,
    ) -> IndexerCommit {
        match &batch.0 {
            Prepared::Column(batch) => self.batch_fit(published, batch, |written| {
                let tuples = batch.work.len();
                // An insert adds the tuples of the entities no writer changed, and reads again every
                // written entity in the batch's range. Capping that at the batch's `read`, its
                // budget, lets nothing past the limit: only a budget above the limit is given one
                // (SIZING).
                match catch_up_by(written, tuples) {
                    CatchUp::Refresh => (CatchUp::Refresh, written),
                    CatchUp::Insert => (CatchUp::Insert, tuples as u64 + written.min(batch.read)),
                }
            }),
            // It takes the writers' graphs, and P, as they are, however many entities they hold.
            Prepared::Vector(batch) => self.batch_fit(published, batch, |_| (CatchUp::Refresh, 0)),
        }
    }

    /// [`Self::indexer_fit`] for one kind. `catch_up` says how the batch catches up on that many
    /// written entities, and how much work it is, for the batch's limit.
    fn batch_fit<K: VersionedIndex>(
        &self,
        published: &Self,
        batch: &IndexerBatch<K>,
        catch_up: impl FnOnce(u64) -> (CatchUp, u64),
    ) -> IndexerCommit {
        let Some(ours) = K::entry(&self.falkordb_index, &batch.name) else {
            return IndexerCommit::Discarded(Discarded::Gone);
        };
        let theirs = K::entry(&published.falkordb_index, &batch.name);
        if let Some(why) = ours.discarded_against(theirs) {
            return IndexerCommit::Discarded(why);
        }
        if published.version != self.version
            || theirs.is_some_and(|theirs| theirs.job_commits != ours.job_commits)
        {
            let written = theirs.map_or(0, |theirs| match &theirs.state {
                BuildState::Building { written, .. } => written.since_last_indexer_step.len(),
                BuildState::Ready => 0,
            });
            let (how, work) = catch_up(written);
            if batch.catch_up_limit.is_some_and(|limit| work > limit) {
                return IndexerCommit::Discarded(Discarded::CatchUpTooLarge);
            }
            return IndexerCommit::CatchUp(how);
        }
        // No writer and no job of this index committed, so only batches and other indexes' jobs can
        // have changed an index since, and none did if none was published.
        if published
            .falkordb_index
            .batch_published_since(&self.falkordb_index)
        {
            IndexerCommit::Swap
        } else {
            IndexerCommit::Same
        }
    }

    /// A new build version of `published` with `batch`'s index as this version has it, in place
    /// of its own: for a batch that only other indexes' batches and jobs committed after
    /// ([`IndexerCommit::Swap`]).
    pub(crate) fn with_batch_index(
        &self,
        published: &Self,
        batch: &PreparedBatch,
    ) -> Self {
        let mut version = published.new_build_version();
        match &batch.0 {
            Prepared::Column(batch) => version.take_index::<IndexColumn>(self, &batch.name),
            Prepared::Vector(batch) => version.take_index::<VectorIndexVersion>(self, &batch.name),
        }
        version
    }

    /// Used when writers committed, or a fold of `batch`'s index did, after this version was made
    /// ([`IndexerCommit::CatchUp`]).
    /// Returns a new build version of `published` in which `batch`'s index is caught up with what
    /// those writers changed, the way `how` says:
    /// - [`CatchUp::Refresh`]: this version's copy, with the changed entities refreshed
    ///   ([`VersionedIndex::indexer_catch_up`]);
    /// - [`CatchUp::Insert`], a column's alone: `published`'s copy, with the batch inserted
    ///   ([`IndexColumn::indexer_insert`]).
    pub(crate) fn caught_up_onto(
        &self,
        published: &Self,
        batch: &PreparedBatch,
        how: CatchUp,
    ) -> Self {
        let mut version = published.new_build_version();
        match &batch.0 {
            Prepared::Column(IndexerBatch { name, work, .. }) => match how {
                CatchUp::Refresh => version.catch_up_index::<IndexColumn>(self, published, name),
                CatchUp::Insert => version.insert_batch_into_column(self, published, name, work),
            },
            Prepared::Vector(batch) => {
                version.catch_up_index::<VectorIndexVersion>(self, published, &batch.name);
            }
        }
        version
    }

    /// The [`CatchUp::Insert`] case of [`Self::caught_up_onto`]: take `published`'s copy of column
    /// `name` and insert `work`, the batch read on `batch_version`
    /// ([`IndexColumn::indexer_insert`]). The index's build then goes on from where the batch left
    /// it.
    fn insert_batch_into_column(
        &mut self,
        batch_version: &Self,
        published: &Self,
        name: &(EntityType, IndexKey),
        work: &EncodedTuples,
    ) {
        let (Some(ours), Some(theirs)) = (
            IndexColumn::entry(&batch_version.falkordb_index, name),
            IndexColumn::entry(&published.falkordb_index, name),
        ) else {
            return;
        };
        let BuildState::Building {
            next: from,
            written,
            ..
        } = &theirs.state
        else {
            return;
        };
        let mut merged = theirs.clone();
        merged.index.indexer_insert(
            name,
            work,
            &written.since_last_indexer_step,
            *from,
            ours.cursor(),
            published,
        );
        // The batch's state: its cursor and read count, with nothing written since it.
        merged.state = ours.state.clone();
        merged.indexer_commits = ours.indexer_commits;
        if let Some(slot) = IndexColumn::entry_mut(&mut self.falkordb_index, name) {
            *slot = merged;
        }
    }

    /// [`Self::caught_up_onto`] for one kind: index `name` as `batch_version` has it, caught up on
    /// `published`'s writes, in place of this version's copy.
    fn catch_up_index<K: VersionedIndex>(
        &mut self,
        batch_version: &Self,
        published: &Self,
        name: &K::Name,
    ) {
        let (Some(ours), Some(theirs)) = (
            K::entry(&batch_version.falkordb_index, name),
            K::entry(&published.falkordb_index, name),
        ) else {
            return;
        };
        let none = Arc::default();
        let written = match &theirs.state {
            BuildState::Building { written, .. } => &written.since_last_indexer_step,
            BuildState::Ready => &none,
        };
        let mut caught = ours.clone();
        caught.job_commits = theirs.job_commits;
        caught
            .index
            .indexer_catch_up(&caught.state, name, written, batch_version, published);
        if let Some(slot) = K::entry_mut(&mut self.falkordb_index, name) {
            *slot = caught;
        }
    }

    /// For a writer's fork that no other writer's commit made stale, as it escalates: rebase it onto
    /// the indexer batches and jobs committed since it was made. Each index here that one moved on in
    /// `published` becomes `published`'s copy, with what the fork changed in it put back
    /// ([`VersionedIndex::writer_rebase`]). An index none moved on keeps the fork's copy, and so does
    /// one the fork created, or dropped and created again. Neither changes data, so what the writer
    /// read still holds.
    pub(crate) fn rebase_onto_indexer_batches(
        &mut self,
        published: &Self,
    ) {
        for name in self.falkordb_index.column_names() {
            self.rebase_index::<IndexColumn>(published, &name);
        }
        let vector_indexes = self.falkordb_index.vector_indexes.keys();
        for name in vector_indexes.cloned().collect::<Vec<_>>() {
            if self.overtaken::<VectorIndexVersion>(published, &name)
                && let Some(ours) = VectorIndexVersion::entry_mut(&mut self.falkordb_index, &name)
            {
                // The rebase moves frozen graphs only, and would lose an open one.
                ours.index.freeze_write();
            }
            self.rebase_index::<VectorIndexVersion>(published, &name);
        }
    }

    /// Whether [`Self::rebase_onto_indexer_batches`] has anything to do: whether an indexer batch
    /// or a job moved on, in `published`, an index of this version. Every escalating write asks, so
    /// it looks no index up unless one was published since this version was made.
    pub(crate) fn overtaken_by_indexer_batches(
        &self,
        published: &Self,
    ) -> bool {
        let index = &self.falkordb_index;
        published.falkordb_index.batch_published_since(index)
            && (index
                .column_names()
                .iter()
                .any(|name| self.overtaken::<IndexColumn>(published, name))
                || index
                    .vector_indexes
                    .keys()
                    .any(|name| self.overtaken::<VectorIndexVersion>(published, name)))
    }

    /// Whether an indexer batch or a job moved on, in `published`, index `name`: the same index (the
    /// same generation), with more batches or jobs committed on it. Neither moves on a column that is
    /// `Ready`.
    fn overtaken<K: VersionedIndex>(
        &self,
        published: &Self,
        name: &K::Name,
    ) -> bool {
        match (
            K::entry(&self.falkordb_index, name),
            K::entry(&published.falkordb_index, name),
        ) {
            (Some(ours), Some(theirs)) => {
                let moves = |entry: &IndexEntry<K>| (entry.indexer_commits, entry.job_commits);
                theirs.generation == ours.generation && moves(theirs) != moves(ours)
            }
            _ => false,
        }
    }

    /// [`Self::rebase_onto_indexer_batches`] for one index.
    fn rebase_index<K: VersionedIndex>(
        &mut self,
        published: &Self,
        name: &K::Name,
    ) {
        if !self.overtaken::<K>(published, name) {
            return;
        }
        let (Some(ours), Some(theirs)) = (
            K::entry(&self.falkordb_index, name),
            K::entry(&published.falkordb_index, name),
        ) else {
            return;
        };
        let written = match &ours.state {
            BuildState::Building { written, .. } => written.by_this_version.clone(),
            BuildState::Ready => RoaringTreemap::new(),
        };
        let mut rebased = theirs.clone();
        rebased
            .index
            .writer_rebase(&rebased.state, name, &written, published, self);
        if let BuildState::Building {
            written: theirs, ..
        } = &mut rebased.state
        {
            theirs.by_this_version = written;
        }
        if let Some(slot) = K::entry_mut(&mut self.falkordb_index, name) {
            *slot = rebased;
        }
    }

    /// Put index `name` as `from` has it in place of this version's copy.
    fn take_index<K: VersionedIndex>(
        &mut self,
        from: &Self,
        name: &K::Name,
    ) {
        if let (Some(theirs), Some(ours)) = (
            K::entry(&from.falkordb_index, name),
            K::entry_mut(&mut self.falkordb_index, name),
        ) {
            *ours = theirs.clone();
        }
    }

    /// [`Self::indexer_prepare_with`] for one kind: read the batch from the index's cursor, then
    /// apply it to the same version. Returns the batch, or `None` if the index is not `Building`.
    fn prepare_batch<K: VersionedIndex>(
        &mut self,
        name: K::Name,
        budget: usize,
        workers: &Workers<'_>,
    ) -> Result<Option<IndexerBatch<K>>, BatchError> {
        let entry = K::entry(&self.falkordb_index, &name);
        let Some((entry, from)) = entry.and_then(|entry| Some((entry, entry.cursor()?))) else {
            return Ok(None);
        };
        let (work, next) = entry.index.indexer_read(self, &name, from, budget);
        let mut batch = IndexerBatch {
            name,
            work,
            next,
            read: budget as u64,
            catch_up_limit: None,
        };
        let applied = self
            .falkordb_index
            .apply_indexer_batch(&mut batch, workers)?;
        Ok(applied.then_some(batch))
    }

    /// How many entities the batches of index `id` have read in this version
    /// ([`BuildState::Building`]), or `None` if it is not `Building`, so also whether it is.
    pub(crate) fn index_build_read(
        &self,
        id: &IndexId,
    ) -> Option<u64> {
        match id {
            IndexId::Column(entity, (label, attr)) => {
                self.falkordb_index.building_read(*entity, label, attr)
            }
            IndexId::Vector(entity, key) => {
                let name = (*entity, key.clone());
                match VectorIndexVersion::entry(&self.falkordb_index, &name)?.state {
                    BuildState::Building { read, .. } => Some(read),
                    BuildState::Ready => None,
                }
            }
        }
    }

    /// The generation of index `id` ([`IndexEntry::generation`]), and whether this version holds
    /// it `Building`, if it holds the index at all: which index a builder's job for it builds, and
    /// whether that build is still going.
    pub(crate) fn index_generation(
        &self,
        id: &IndexId,
    ) -> Option<(u64, bool)> {
        match id {
            IndexId::Column(entity, key) => {
                IndexColumn::entry(&self.falkordb_index, &(*entity, key.clone()))
                    .map(|entry| (entry.generation, entry.is_building()))
            }
            IndexId::Vector(entity, key) => {
                VectorIndexVersion::entry(&self.falkordb_index, &(*entity, key.clone()))
                    .map(|entry| (entry.generation, entry.is_building()))
            }
        }
    }

    /// The indexes this version holds `Building` that `older` does not hold as the same index,
    /// with their generations: created since, or dropped and created again. A graph just loaded has
    /// no `older` version, so it gives every one. What a commit or a load hands the builder, so each
    /// build starts once, however many commits it spans. Every writer's commit asks, so with no
    /// index `Building` here it answers without looking any index up by name.
    pub(crate) fn indexes_to_build_since(
        &self,
        older: Option<&Self>,
    ) -> Vec<(IndexId, u64)> {
        let index = &self.falkordb_index;
        let columns = index.has_building_columns().then(|| index.column_names());
        let columns = columns.into_iter().flatten().filter_map(|name| {
            let generation = self.building_since::<IndexColumn>(older, &name)?;
            Some((IndexId::Column(name.0, name.1), generation))
        });
        let vector_indexes = index.vector_indexes.iter();
        let building = vector_indexes.filter(|(_, entry)| entry.is_building());
        let vector_indexes = building.filter_map(|(name, _)| {
            let generation = self.building_since::<VectorIndexVersion>(older, name)?;
            Some((IndexId::Vector(name.0, name.1.clone()), generation))
        });
        columns.chain(vector_indexes).collect()
    }

    /// [`Self::indexes_to_build_since`] for one index: its generation if it is `Building` here,
    /// and in `older` absent or another generation.
    fn building_since<K: VersionedIndex>(
        &self,
        older: Option<&Self>,
        name: &K::Name,
    ) -> Option<u64> {
        K::entry(&self.falkordb_index, name)
            .filter(|ours| {
                ours.is_building()
                    && older
                        .and_then(|older| K::entry(&older.falkordb_index, name))
                        .is_none_or(|theirs| theirs.generation != ours.generation)
            })
            .map(|ours| ours.generation)
    }
}
