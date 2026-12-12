//! The background index builder: builds every `Building` index, in every graph, in batches, on a
//! pool of its own.
//!
//! A commit that brings in a `Building` index starts a [`Job`] for it ([`MvccGraph::commit`]). A
//! job builds one generation of one index ([`IndexEntry::generation`]): it runs one batch on the
//! pool, and submits itself again while that generation is `Building`, unless the batch's version
//! was refused ([`Step::Failed`]). An index dropped, or dropped and created again, is another
//! generation, so its job ends, and the commit that created the new one started a job of its own.
//! Each generation is started once, so no two jobs build one index. A job holds its graph weakly:
//! once the graph is gone, so is the job. Nothing here knows about Redis: a batch publishes
//! through the builder's [`BuildHost`].
//!
//! **A batch holds no lock while it reads.** It reads on a new build version of the published one
//! ([`Graph::new_build_version`]), which only it holds, and then publishes through the host
//! ([`MvccGraph::commit_indexer_batch`]). What committed meanwhile decides how the batch goes in;
//! the rules writers and batches follow so that every published version stays correct, in whatever
//! order they commit, are on [`BuildState`](super::versioned::BuildState). A batch's commit keeps
//! the data version, so it never makes a writer's fork stale.
//!
//! **Stopping.** Only the Redis shutdown handler stops the builder, and only where the server tears
//! its modules down (`RS_GLOBAL_DTORS`: the sanitizer runs). [`stop`] waits a bounded time for the
//! pool's workers, since one may be waiting for the GIL, which the shutdown handler holds, and says
//! whether they all exited: the handler tears GraphBLAS down only then, so a worker left behind may
//! still free what it holds. A batch checks for the stop before it reads and again once it holds
//! what publishing needs: after the stop, one that has not started reading does not, and one that
//! waited to publish publishes nothing. One already reading goes on, inside the stop's wait or
//! left behind by it. The stop is for good.
//!
//! [`IndexEntry::generation`]: super::versioned::IndexEntry::generation
//! [`MvccGraph::commit`]: crate::graph::mvcc_graph::MvccGraph::commit
//! [`MvccGraph::commit_indexer_batch`]: crate::graph::mvcc_graph::MvccGraph::commit_indexer_batch

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use super::versioned::{CatchUp, Discarded, IndexId, IndexerCommit, PreparedBatch};
use crate::graph::graph::Graph;
use crate::graph::mvcc_graph::{CommitError, MvccGraph};
use crate::mvcc_stats::{self, Event};
use crate::threadpool::ThreadPool;
#[cfg(test)]
use parking_lot::{FairMutex, FairMutexGuard, Mutex};

/// What the builder needs of the host its graphs live in: one for every graph, given to the builder
/// as it starts ([`start`]). The Redis module's takes the GIL; this crate's tests have one of
/// their own.
pub trait BuildHost: Send + Sync {
    /// Run `f`, which publishes a batch, holding what a writer holds to publish a version: the
    /// host's global lock.
    fn publish(
        &self,
        f: &mut dyn FnMut(),
    );

    /// Report what an operator should see: a batch whose version was refused, after which its
    /// index's build stops. The default writes to stderr; the Redis host logs it.
    fn warn(
        &self,
        message: &str,
    ) {
        eprintln!("{message}");
    }
}

/// The host of this crate's tests, without Redis: its global lock is a mutex of its own, in the
/// place of the GIL. A writer holds it to commit ([`Self::lock`]), and a batch publishes holding
/// it. Fair, so that writers committing back to back do not keep a batch out. Only tests use it,
/// until the crate runs on its own somewhere.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct LocalHost {
    global: FairMutex<()>,
}

#[cfg(test)]
impl LocalHost {
    /// The global lock, which a writer holds to commit.
    pub(crate) fn lock(&self) -> FairMutexGuard<'_, ()> {
        self.global.lock()
    }
}

#[cfg(test)]
impl BuildHost for LocalHost {
    fn publish(
        &self,
        f: &mut dyn FnMut(),
    ) {
        let _global = self.lock();
        f();
    }
}

/// How a job sizes its batches ([`Sizing::batch`]).
///
/// A build goes in batches, not in one pass, because it runs while writers write. Each batch's
/// commit catches up, under the host's global lock, on what writers changed in its index while it
/// read, and holds what it read in memory until then: a batch bounds both. A job's batches grow:
/// each reads as many entities as the index's batches have read so far, between `floor` and the
/// job's limit ([`Job::limit`]). With no writers they go 10,000, 10,000, 20,000, 40,000, ...,
/// doubling, and reach the 4M cap on the 11th, once 5.12M entities are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sizing {
    /// The fewest entities a batch reads.
    pub(crate) floor: usize,
    /// The most entities a batch reads.
    pub(crate) cap: usize,
    /// The most writers' changes a batch larger than `floor` catches up on at its commit, under
    /// the host's locks ([`PreparedBatch::limit_catch_up`]). A batch that would catch up on more
    /// publishes nothing, and its job's next batch is half its size ([`Step::TooLarge`]).
    ///
    /// [`PreparedBatch::limit_catch_up`]: super::versioned::PreparedBatch::limit_catch_up
    pub(crate) catch_up_max: u64,
}

/// The builder's sizing.
///
/// A batch costs about the pages of its column it touches, and a batch of scattered values
/// touches most of them once the column is large. Batches of a fixed size make the build
/// quadratic: 4,988 and 11,798 instructions per entity at 1M and 4M nodes, with 10,000-entity
/// batches. A batch as large as what the build has read so far spreads each one over as many
/// entities as the column holds: 1,472, 1,488 and 1,499 at 1M, 4M and 8M.
/// - `floor`: 10,000 entities, the earlier online build's step (0742bcefb).
/// - `cap`: 4M entities. A batch holds its tuples until it commits, 16 bytes each, so 64 MB. At
///   8M it costs 1,499 per entity against 1,501 uncapped; a cap of 1M cost 1,736.
/// - `catch_up_max`: 10,000. Inserting 10,000 scattered tuples into an 8M-entity column holds
///   the locks for about 13 ms, and a batch at the floor never does more than that.
pub(crate) const SIZING: Sizing = Sizing {
    floor: 10_000,
    cap: 4_000_000,
    catch_up_max: 10_000,
};

/// The batch size every builder uses instead of its own sizing, or 0 for its own
/// ([`set_test_sizing`]).
static TEST_BATCH: AtomicUsize = AtomicUsize::new(0);

/// How long each batch holds its read before it publishes, in milliseconds ([`set_test_sizing`]).
static TEST_BATCH_DELAY_MS: AtomicU64 = AtomicU64::new(0);

/// Make every batch read `batch` entities and then sleep `delay_ms` before it publishes, or with
/// a `batch` of 0 go back to the builder's own sizing (and no sleep).
///
/// For a concurrency test of a whole server (`GRAPH.DEBUG INDEX_BUILD`). A graph small enough
/// for a test builds in one batch of [`SIZING`]'s floor, so no write ever lands between two of
/// its batches; small batches put many writes between them. The sleep is a large batch's read
/// time: the batch holds the version it read, no lock, while writers commit and the index is
/// dropped or created again, which its publish then catches up on or finds gone. Slower builds
/// are all it costs: every size keeps the index right, which is what the builder's own tests
/// check over sizes ([`Sizing::fixed`]).
pub fn set_test_sizing(
    batch: usize,
    delay_ms: u64,
) {
    TEST_BATCH.store(batch, Ordering::Relaxed);
    TEST_BATCH_DELAY_MS.store(if batch == 0 { 0 } else { delay_ms }, Ordering::Relaxed);
}

impl Sizing {
    /// How many entities a batch reads, when its index's batches have read `read` and its job's
    /// [`Job::limit`] is `limit`: `read`, between `floor` and `limit`.
    pub(crate) fn batch(
        self,
        read: u64,
        limit: usize,
    ) -> usize {
        usize::try_from(read)
            .unwrap_or(usize::MAX)
            .min(limit)
            .max(self.floor)
    }
}

/// What a job's batch did, and so what the job does next ([`Job::step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// The batch was published, and the job's generation is still `Building`. The next batch may
    /// be twice as large. Also when another batch on the index was published instead
    /// ([`Discarded::AnotherBatch`]): a bug in the one job per generation, which leaves nothing
    /// wrong.
    More,
    /// The batch published nothing: writers changed more of its index while it was read than its
    /// commit may catch up on ([`Sizing::catch_up_max`]). The next batch is half its size.
    TooLarge,
    /// The batch's version was refused, which only a bug makes happen, and the job ends, leaving
    /// its generation `Building`. Reads on the index keep scanning, as they do while it is built,
    /// and never reach another index. Writers keep adding the entities they write in it to the set
    /// a batch clears, and no batch comes any more: the set grows until the index is dropped, or
    /// the graph is deleted or loaded again, and each writer's commit that writes the index copies
    /// it. An RDB load builds the index without the builder. A `CREATE INDEX` after a drop, or
    /// replayed from an AOF or a replication stream, starts another job, which the same bug may
    /// refuse too. A job that ran again instead could fail forever, reading a batch and logging a
    /// warning each time.
    Failed,
    /// The job's generation is `Ready`: its build is over.
    Done,
    /// The job is over before its generation is `Ready`, for a reason outside it: the builder has
    /// stopped, the graph is gone, or the index was dropped, or dropped and created again, which
    /// is another generation that a job of its own builds.
    Cancelled,
}

/// Runs jobs on a pool of its own. The builder is one ([`start`], [`stop`], [`enqueue`]); tests
/// make their own.
pub(crate) struct Builder {
    sizing: Sizing,
    host: Arc<dyn BuildHost>,
    pool: OnceLock<ThreadPool>,
    /// Set by the stop, for good. A batch checks it before it reads and again before it publishes:
    /// one that has not started reading does not, and one that waited to publish publishes
    /// nothing.
    stopped: AtomicBool,
    /// Run once by the next batch while it reads, holding what it holds then, on the batch's
    /// version: for a test that needs a batch held there, or what it read.
    #[cfg(test)]
    pub(crate) while_reading: Mutex<Option<Box<dyn FnOnce(&Graph) + Send>>>,
    /// Once set, the next batch's version is refused, as only a bug refuses one: for a test of
    /// what a job does then ([`Step::Failed`]).
    #[cfg(test)]
    pub(crate) refuse_publish: AtomicBool,
}

impl Builder {
    pub(crate) fn new(
        sizing: Sizing,
        host: Arc<dyn BuildHost>,
    ) -> Arc<Self> {
        Arc::new(Self {
            sizing,
            host,
            pool: OnceLock::new(),
            stopped: AtomicBool::new(false),
            #[cfg(test)]
            while_reading: Mutex::new(None),
            #[cfg(test)]
            refuse_publish: AtomicBool::new(false),
        })
    }

    /// The sizing a batch uses now: the test's ([`set_test_sizing`]) while one is set, otherwise
    /// the builder's own.
    fn sizing(&self) -> Sizing {
        match TEST_BATCH.load(Ordering::Relaxed) {
            0 => self.sizing,
            batch => Sizing::fixed(batch),
        }
    }

    /// Start the pool with `threads` workers (at least one). Once: a later start does nothing, and
    /// a start after the stop runs nothing.
    pub(crate) fn start(
        &self,
        threads: usize,
    ) {
        self.pool
            .get_or_init(|| ThreadPool::named(threads.max(1), "falkordb-index-build"));
    }

    /// Stop, for good, and wait up to `wait` for the pool's workers
    /// ([`ThreadPool::shutdown_within`]): one waiting for what its host needs to publish may be
    /// waiting on the caller, and is left behind. Whether every worker exited: one left behind may
    /// still be reading a graph version, or freeing what its batch holds.
    pub(crate) fn stop_within(
        &self,
        wait: Duration,
    ) -> bool {
        self.stopped.store(true, Ordering::SeqCst);
        self.pool
            .get()
            .is_none_or(|pool| pool.shutdown_within(wait))
    }

    /// Start the job that builds generation `generation` of index `id` of `graph`. Never blocks:
    /// the builder's is called from [`MvccGraph::commit`], under the host's global lock.
    ///
    /// [`MvccGraph::commit`]: crate::graph::mvcc_graph::MvccGraph::commit
    pub(crate) fn enqueue(
        self: &Arc<Self>,
        graph: Weak<MvccGraph>,
        id: IndexId,
        generation: u64,
    ) {
        self.submit(Job::new(Arc::clone(self), graph, id, generation));
    }

    /// Run `job`'s next batch on the pool. A builder takes jobs once started: the module's is
    /// started before any graph exists ([`start`]), and a test starts its own.
    fn submit(
        &self,
        job: Job,
    ) {
        debug_assert!(
            self.pool.get().is_some(),
            "a job was submitted before the builder started"
        );
        if let Some(pool) = self.pool.get() {
            pool.spawn(move || job.run(), None);
        }
    }

    /// Whether the builder was stopped ([`Self::stop_within`]).
    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Publish a batch's version ([`MvccGraph::commit_indexer_batch`]). A test can have it
    /// refused.
    fn commit(
        &self,
        mvcc: &MvccGraph,
        prepared: Graph,
        batch: &PreparedBatch,
    ) -> Result<IndexerCommit, CommitError> {
        #[cfg(test)]
        if self.refuse_publish.swap(false, Ordering::SeqCst) {
            return Err(CommitError::Stale);
        }
        mvcc.commit_indexer_batch(prepared, batch)
    }
}

/// The build of one generation of one index: one batch at a time on its builder's pool, until that
/// generation is `Ready` or gone, or a batch's version is refused ([`Step::Failed`]).
pub(crate) struct Job {
    builder: Arc<Builder>,
    /// Held weakly, so the job does not keep a deleted graph alive: once the key is deleted and no
    /// query or batch still holds the graph, it is freed, and the job's next batch finds it gone
    /// and ends. A strong handle would keep the whole graph in memory, and the job building it,
    /// until its index is `Ready`.
    graph: Weak<MvccGraph>,
    id: IndexId,
    generation: u64,
    /// The most entities the next batch reads: the cap at first, half the size of a batch writers
    /// made too large to commit, and twice as many after each batch that published, up to the cap.
    pub(crate) limit: usize,
}

impl Job {
    pub(crate) fn new(
        builder: Arc<Builder>,
        graph: Weak<MvccGraph>,
        id: IndexId,
        generation: u64,
    ) -> Self {
        let limit = builder.sizing.cap;
        Self {
            builder,
            graph,
            id,
            generation,
            limit,
        }
    }

    /// One batch, on a worker of the pool, then the job submits itself again unless it is over.
    fn run(mut self) {
        match self.step() {
            Step::More | Step::TooLarge => {
                let builder = Arc::clone(&self.builder);
                builder.submit(self);
            }
            Step::Done | Step::Cancelled | Step::Failed => {}
        }
    }

    /// One batch of the job's index, published: as many entities as the index's batches have read,
    /// between the floor and [`Self::limit`] ([`Sizing::batch`]), which the batch then moves. A
    /// batch larger than the floor publishes nothing if its commit would catch up on more than
    /// [`Sizing::catch_up_max`] of writers' changes ([`Step::TooLarge`]).
    pub(crate) fn step(&mut self) -> Step {
        let sizing = self.builder.sizing();
        let Read {
            mvcc,
            prepared,
            batch,
            entities,
        } = match self.read() {
            Ok(read) => read,
            Err(step) => return step,
        };
        let mut step = Step::Cancelled;
        // Kept until the batch is over, so that what only they hold is freed with no lock of the
        // host's held. A batch of scattered values copies most of its column:
        // - `_built`, the batch's index: the commit takes `prepared` and frees it under the lock
        //   unless it publishes it as it is, and with it the pages the batch copied. A clone of an
        //   index shares its pages, so they are freed with this instead.
        // - `_replaced`, the version published when the batch commits: the one its commit replaces,
        //   and with it the column's old pages, or the one still published if nothing is.
        // On an 8M-entity column, a large batch's publish held the GIL for about 1.6 ms with the
        // replaced version's pages freed inside it, and 0.01 ms with them kept (a log of each
        // publish's hold, release build).
        let _built = prepared.falkordb_index.clone();
        let mut prepared = Some(prepared);
        #[allow(
            clippy::collection_is_never_read,
            reason = "only held, so its pages are freed after the GIL is released (see above)"
        )]
        let mut _replaced = None;
        let (builder, host, id, generation) =
            (&self.builder, &self.builder.host, &self.id, self.generation);
        host.publish(&mut || {
            // A batch that waited for what publishing needs while the builder stopped publishes
            // nothing.
            if builder.stopped() {
                return;
            }
            let Some(prepared) = prepared.take() else {
                return;
            };
            _replaced = Some(mvcc.read());
            let committed = builder.commit(&mvcc, prepared, &batch);
            mvcc_stats::record(match &committed {
                Ok(IndexerCommit::Same) => Event::BatchSame,
                Ok(IndexerCommit::Swap) => Event::BatchSwap,
                Ok(IndexerCommit::CatchUp(CatchUp::Refresh)) => Event::BatchCatchUpRefresh,
                Ok(IndexerCommit::CatchUp(CatchUp::Insert)) => Event::BatchCatchUpInsert,
                Ok(IndexerCommit::Discarded(Discarded::Gone)) => Event::BatchGone,
                Ok(IndexerCommit::Discarded(Discarded::AnotherBatch)) => Event::BatchAnotherBatch,
                Ok(IndexerCommit::Discarded(Discarded::CatchUpTooLarge)) => Event::BatchTooLarge,
                Err(_) => Event::BatchFailed,
            });
            step = match committed {
                Ok(IndexerCommit::Discarded(Discarded::CatchUpTooLarge)) => Step::TooLarge,
                Ok(_) => standing(&mvcc.read(), id, generation).unwrap_or(Step::More),
                // Validation refused the version, or another was published while this commit ran,
                // which only a host publishing without its global lock allows.
                Err(e) => {
                    host.warn(&format!(
                        "native index: an indexer batch of {id:?} was not published ({e}); its \
                         build has stopped, and the index is left under construction, so reads \
                         on it scan. Loading the graph from an RDB builds it."
                    ));
                    Step::Failed
                }
            };
        });
        self.limit = match step {
            Step::More => self.limit.saturating_mul(2).min(sizing.cap),
            Step::TooLarge => (entities / 2).max(sizing.floor),
            Step::Failed | Step::Done | Step::Cancelled => self.limit,
        };
        step
    }

    /// The batch's read, with no lock of the host's held, or what the job does instead if there is
    /// nothing to read.
    fn read(&self) -> Result<Read, Step> {
        let sizing = self.builder.sizing();
        if self.builder.stopped() {
            return Err(Step::Cancelled);
        }
        let Some(mvcc) = self.graph.upgrade() else {
            return Err(Step::Cancelled);
        };
        let mut prepared = mvcc.read().new_build_version();
        if let Some(step) = standing(&prepared, &self.id, self.generation) {
            return Err(step);
        }
        let read = prepared.index_build_read(&self.id).unwrap_or(0);
        // The cap too: a test's sizing ([`set_test_sizing`]) can be smaller than the limit the job
        // grew to under another.
        let entities = sizing.batch(read, self.limit.min(sizing.cap));
        // Never `None`: the index is `Building` in this version.
        let Some(mut batch) = prepared.indexer_prepare(&self.id, entities) else {
            return Err(Step::Cancelled);
        };
        // A batch at the floor catches up on whatever writers changed: none can be smaller.
        if entities > sizing.floor {
            batch.limit_catch_up(sizing.catch_up_max);
        }
        let delay_ms = TEST_BATCH_DELAY_MS.load(Ordering::Relaxed);
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        #[cfg(test)]
        let hold = self.builder.while_reading.lock().take();
        #[cfg(test)]
        if let Some(hold) = hold {
            hold(&prepared);
        }
        Ok(Read {
            mvcc,
            prepared,
            batch,
            entities,
        })
    }
}

/// What a batch's read hands its publish ([`Job::read`]).
struct Read {
    /// The job's graph, held until the batch is over.
    mvcc: Arc<MvccGraph>,
    /// A new build version of the graph's published one, with the batch applied.
    prepared: Graph,
    batch: PreparedBatch,
    /// How many entities the batch was to read ([`Sizing::batch`]): the last batch reads fewer.
    entities: usize,
}

/// What a job for generation `generation` of index `id` does next, as `graph` holds it: `None`
/// while that generation is `Building`; [`Step::Done`] once it is `Ready`; [`Step::Cancelled`] if
/// the index was dropped, or holds another generation.
fn standing(
    graph: &Graph,
    id: &IndexId,
    generation: u64,
) -> Option<Step> {
    match graph.index_generation(id) {
        Some((g, true)) if g == generation => None,
        Some((g, false)) if g == generation => Some(Step::Done),
        _ => Some(Step::Cancelled),
    }
}

/// How long [`stop`] waits for the builder's workers.
const STOP_WAIT: Duration = Duration::from_secs(2);

/// The builder: the one every graph's commits start jobs on, once started.
static BUILDER: OnceLock<Arc<Builder>> = OnceLock::new();

/// Start the builder: its pool, with `threads` workers (at least one), and the host its batches
/// publish through. The module calls it as it loads, before any graph exists. Once: a later start
/// does nothing.
pub fn start(
    threads: usize,
    host: Arc<dyn BuildHost>,
) {
    BUILDER
        .get_or_init(|| Builder::new(SIZING, host))
        .start(threads);
}

/// Stop the builder, for good ([`Builder::stop_within`]): its workers get [`STOP_WAIT`], since the
/// Redis shutdown handler calls this holding the GIL.
///
/// Whether every worker exited: GraphBLAS may be torn down only then.
#[must_use]
pub fn stop() -> bool {
    BUILDER
        .get()
        .is_none_or(|builder| builder.stop_within(STOP_WAIT))
}

/// Start the build of generation `generation` of index `id` of `graph` ([`Builder::enqueue`]).
/// Before the builder starts, nothing: the module starts it before any graph exists, and no unit
/// test starts it. Tests share a process, so its jobs would build other tests' indexes while they
/// run; a test that runs jobs makes a builder of its own.
pub(crate) fn enqueue(
    graph: Weak<MvccGraph>,
    id: IndexId,
    generation: u64,
) {
    if let Some(builder) = BUILDER.get() {
        builder.enqueue(graph, id, generation);
    }
}

/// SPIKE W4: run a merge of vector index `key` of `graph` on the builder's pool; whether it was
/// queued (no builder: unit tests, so the caller clears the index's merge flag).
pub(crate) fn enqueue_vector_merge(
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
) -> bool {
    let Some(builder) = BUILDER.get() else {
        return false;
    };
    let Some(pool) = builder.pool.get() else {
        return false;
    };
    let b = Arc::clone(builder);
    pool.spawn(move || run_vector_merge(&b, &graph, &key, None), None);
    true
}

/// SPIKE PL: run a merge of the claimed head run `run` of vector index `key`; whether it was
/// queued (when not, the caller releases the run and clears the merge flag).
pub(crate) fn enqueue_vector_merge_pl(
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
    run: Vec<Arc<super::vector::VectorIndex>>,
) -> bool {
    let Some(builder) = BUILDER.get() else {
        return false;
    };
    let Some(pool) = builder.pool.get() else {
        return false;
    };
    let b = Arc::clone(builder);
    pool.spawn(move || run_vector_merge(&b, &graph, &key, Some(run)), None);
    true
}

/// SPIKE PL: a fold task: a claimed run of one index, pushed by the writer (or a re-fold).
struct PlTask {
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
    run: Vec<Arc<super::vector::VectorIndex>>,
    refold: bool,
    t_push: u64,
}

static PL_Q: std::sync::Mutex<std::collections::VecDeque<PlTask>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static PL_CV: std::sync::Condvar = std::sync::Condvar::new();
static PL_THREADS: OnceLock<()> = OnceLock::new();
#[allow(clippy::type_complexity)]
static PL_REG: std::sync::Mutex<Vec<(Weak<MvccGraph>, super::falkordb_index::IndexKey)>> =
    std::sync::Mutex::new(Vec::new());

/// SPIKE PL: start the folder threads, once (`FALKORDB_VECTOR_PL_FOLDERS`). No builder (unit
/// tests): none.
fn pl_start_folders() -> bool {
    if BUILDER.get().is_none() {
        return false;
    }
    PL_THREADS.get_or_init(|| {
        for i in 0..super::vector::pl::folders() {
            std::thread::Builder::new()
                .name(format!("vfold{i}"))
                .spawn(move || {
                    // SPIKE BP: a folder is a build thread unless the pool runs the folds.
                    let _alive = (!super::vector::bp::on()).then(super::vector::bp::Alive::new);
                    pl_folder(i);
                })
                .expect("a folder thread");
        }
    });
    true
}

/// SPIKE PL: remember an index for the quiet-second check, and start the folders (folder 0 runs
/// the check: a write of a few graphs pushes no task, so the threads must not wait for one).
pub(crate) fn pl_register(
    graph: Weak<MvccGraph>,
    key: &super::falkordb_index::IndexKey,
) {
    pl_start_folders();
    let mut r = PL_REG.lock().unwrap();
    if !r.iter().any(|(g, k)| Weak::ptr_eq(g, &graph) && k == key) {
        r.retain(|(g, _)| g.strong_count() > 0);
        r.push((graph, key.clone()));
    }
}

/// SPIKE PL: queue a fold task for the folders (started on first use). No builder (unit tests):
/// the run is released.
pub(crate) fn pl_push(
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
    run: Vec<Arc<super::vector::VectorIndex>>,
    refold: bool,
) {
    use super::vector::{pl, w4};
    if !pl_start_folders() {
        for g in &run {
            g.pl.release();
        }
        return;
    }
    pl::add(if refold { pl::REFOLDS } else { pl::TASKS }, 1);
    let mut q = PL_Q.lock().unwrap();
    q.push_back(PlTask { graph, key, run, refold, t_push: w4::unix_ns() });
    pl::max(pl::QUEUE_MAX, q.len() as u64);
    drop(q);
    PL_CV.notify_one();
}

/// SPIKE PL: a folder: fold tasks in queue order; folder 0, when idle for 200 ms, runs the
/// quiet-second check.
fn pl_folder(i: usize) {
    let _st_role = super::vector::st::role("folder");
    loop {
        let task = {
            let mut q = PL_Q.lock().unwrap();
            loop {
                if let Some(t) = q.pop_front() {
                    break Some(t);
                }
                let (g, to) = PL_CV.wait_timeout(q, Duration::from_millis(200)).unwrap();
                q = g;
                if to.timed_out() && i == 0 && q.is_empty() {
                    break None;
                }
            }
        };
        if BUILDER.get().is_some_and(|b| b.stopped()) {
            return;
        }
        match task {
            Some(t) => run_pl_fold(t),
            None => pl_tick(),
        }
    }
}

/// SPIKE PL: the quiet second: an index whose newest unclaimed graph froze over a second ago
/// gets its runs folded whatever their size.
fn pl_tick() {
    use super::vector::{self, pl, w4};
    let reg: Vec<_> = PL_REG.lock().unwrap().clone();
    let now = w4::unix_ns();
    for (graph, key) in reg {
        let Some(mvcc) = graph.upgrade() else {
            continue;
        };
        let read = mvcc.read();
        let Some(set) = read.falkordb_index.vector_set(&key) else {
            continue;
        };
        // SPIKE PL4: the quiet second seals the open P (`pl4_claim_fold`, from the merge starter).
        if vector::pl::v4() {
            if set.pl2_idle() && set.pl4_open().is_some() {
                mvcc.start_vector_merges(&read);
            }
            continue;
        }
        // SPIKE PL2: the quiet second releases a head run below the minimum.
        if vector::pl::v2() {
            if set.pl2_idle() && !set.frozen.is_empty() && !set.merge_running() {
                mvcc.start_vector_merges(&read);
            }
            continue;
        }
        let t = set.pl_newest_free_frozen();
        if t == 0 || now.saturating_sub(t) < pl::QUIET_NS {
            continue;
        }
        for run in set.pl_claim_folds(true) {
            pl::add(pl::QUIET_TASKS, 1);
            pl_push(Weak::clone(&graph), key.clone(), run, false);
        }
        mvcc.start_vector_merges(&read);
    }
}

/// SPIKE PL: one fold task: P from the run ([`vector::fold_many`]: a copy of its largest graph,
/// the others inserted oldest first), with no lock; published in place of exactly the run under
/// the host's global lock; then the merger is signalled. One JSON row per task.
fn run_pl_fold(t: PlTask) {
    use super::vector::{self, fc, pl, w4};
    let release = |run: &[Arc<vector::VectorIndex>]| {
        for g in run {
            g.pl.release();
        }
    };
    let (Some(mvcc), Some(builder)) = (t.graph.upgrade(), BUILDER.get()) else {
        release(&t.run);
        return;
    };
    let read = mvcc.read();
    if read.falkordb_index.vector_set(&t.key).is_none() {
        release(&t.run);
        return;
    }
    fc::add(fc::STARTED, 1);
    fc::add(fc::INPUTS, t.run.len() as u64);
    let t_start = w4::unix_ns();
    let wall = std::time::Instant::now();
    // SPIKE BP: with the server pool on, the fold runs there (ahead of merge chunks) and this
    // folder thread waits; `bp_qwait` is its time in the pool's queue.
    let ((p, n, cpu, dist), bp_qwait) = if vector::bp::on() {
        vector::bp::run_fold(|| vector::fold_many(&t.run[0], &t.run[1..], read.node_attrs()))
    } else {
        let _busy = vector::bp::Busy::new();
        (vector::fold_many(&t.run[0], &t.run[1..], read.node_attrs()), 0)
    };
    // SPIKE PL3: `FALKORDB_VECTOR_PL_DELAY=<every>:<ms>`: every `every`-th fold task waits `ms`
    // before it publishes, so that with two folders a later fold finishes first (out of order)
    // in the server. Off by default.
    if let Some((every, ms)) = std::env::var("FALKORDB_VECTOR_PL_DELAY").ok().and_then(|v| {
        let (a, b) = v.split_once(':')?;
        Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?))
    }) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if every > 0 && N.fetch_add(1, Ordering::Relaxed) % every == 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
    let ns_wall = wall.elapsed().as_nanos() as u64;
    let (p_live, p_span) = (p.live(), p.span);
    // SPIKE PL4: P is sealed only once it holds the minimum or `P_MAX`; otherwise it stays the
    // open P, the next step's base.
    let sealed = if vector::pl::v4() {
        read.falkordb_index
            .vector_set(&t.key)
            .is_some_and(|s| s.pl4_seal_if_full(&p, false))
    } else {
        p.pl.set_ready();
        true
    };
    // SPIKE PL2: P froze when its newest input did (the quiet second reads it).
    let t_in = t.run.iter().map(|g| g.pl.t_frozen.load(std::sync::atomic::Ordering::SeqCst)).max().unwrap_or(0);
    p.pl.t_frozen.store(t_in, std::sync::atomic::Ordering::SeqCst);
    let p = Arc::new(p);
    let mut outcome = None;
    let mut ns_hold = 0u64;
    builder.host.publish(&mut || {
        if builder.stopped() {
            return;
        }
        let h = std::time::Instant::now();
        let (r, _replaced) = mvcc.commit_vector_pl_fold(&t.key, &t.run, &p);
        ns_hold = h.elapsed().as_nanos() as u64;
        outcome = Some(r);
    });
    let placed = match outcome {
        Some(Ok(Some(Some(x)))) => Some(x),
        _ => None,
    };
    if let Some((at, ooo, len)) = placed {
        // SPIKE PL3: the head's fold published: the merger no longer waits for it.
        if at == 0 && vector::pl::v3() {
            pl::hold_close(&pl::HOLD_FOLD_SINCE, "fold");
        }
        fc::add(fc::PUBLISHED, 1);
        fc::max(fc::P_MAX, p_live);
        pl::max(pl::LIST_MAX, len as u64);
        if ooo {
            pl::add(pl::OUT_OF_ORDER, 1);
        }
    } else {
        fc::add(fc::DISCARDED, 1);
        pl::add(pl::DISCARDED, 1);
        release(&t.run);
    }
    if let Some(Err(ref e)) = outcome {
        builder.host.warn(&format!("vector fold not published: {e}"));
    }
    fc::add(fc::VECTORS, n);
    fc::add(fc::NS_CPU, cpu);
    fc::add(fc::NS_WALL, ns_wall);
    fc::add(fc::DIST, dist);
    fc::add(fc::NS_PUB_GIL, ns_hold);
    if t.refold {
        pl::add(pl::NS_CPU_REFOLD, cpu);
        pl::add(pl::VEC_REFOLD, n);
    } else {
        pl::add(pl::NS_CPU_FOLD, cpu);
        pl::add(pl::VEC_FOLD, n);
    }
    let in_entries: u64 = t.run.iter().map(|g| g.live() + g.dead_count()).sum();
    let in_spans: u64 = t.run.iter().map(|g| u64::from(g.span)).sum();
    let (at, ooo, len) = placed.map_or((-1i64, false, 0usize), |(a, o, l)| (a as i64, o, l));
    fc::LOG.lock().unwrap().push(format!(
        concat!(
            "{{\"kind\":\"plfold\",\"refold\":{},\"t_push\":{},\"t_start\":{},\"t_end\":{},",
            "\"published\":{},\"inputs\":{},\"in_entries\":{},\"in_spans\":{},\"vectors\":{},",
            "\"ns_cpu\":{},\"ns_wall\":{},\"dist\":{},\"p_live\":{},\"p_span\":{},\"at\":{},",
            "\"out_of_order\":{},\"list_len\":{},\"ns_pub_hold\":{},\"sealed\":{},",
            "\"bp_qwait\":{},\"key\":\"{}\"}}"
        ),
        u8::from(t.refold), t.t_push, t_start, w4::unix_ns(), u8::from(placed.is_some()),
        t.run.len(), in_entries, in_spans, n, cpu, ns_wall, dist, p_live, p_span, at,
        u8::from(ooo), len, ns_hold, u8::from(sealed), bp_qwait,
        t.graph.upgrade().map_or(0, |g| Arc::as_ptr(&g) as usize),
    ));
    drop(read);
    fc::notify();
    if !builder.stopped() {
        let now = mvcc.read();
        mvcc.start_vector_merges(&now);
    }
}

/// SPIKE W4: one merge: read the published version with no lock, build main', publish it under
/// the host's global lock ([`MvccGraph::commit_vector_merge`]), then start another if the index
/// still wants one.
fn run_vector_merge(
    builder: &Builder,
    graph: &Weak<MvccGraph>,
    key: &super::falkordb_index::IndexKey,
    pl_run: Option<Vec<Arc<super::vector::VectorIndex>>>,
) {
    let _st_role = super::vector::st::role("merger");
    use super::vector::{self, w4};
    let Some(mvcc) = graph.upgrade() else {
        return;
    };
    let mut read = mvcc.read();
    let Some(set) = read.falkordb_index.vector_set(key) else {
        return;
    };
    let flag = set.merging_flag();
    let end_cell = set.merge_end_cell();
    // SPIKE PL: the run the starter claimed (at the head: nothing is ever put before it).
    let pl_claimed = pl_run.clone();
    let pl_input = pl_run.map(|run| vector::MergeInput {
        main: Arc::clone(&set.main),
        consumed: run,
        merged: set.merged,
        read_frozen: Arc::clone(&set.frozen),
        d4_id: vector::d4::MERGE_ID.fetch_add(1, Ordering::Relaxed) + 1,
    });
    let is_pl = pl_input.is_some();
    if is_pl {
        vector::pl::merge_starts();
    }
    let Some(mut input) = pl_input.or_else(|| set.merge_input()) else {
        flag.store(false, Ordering::SeqCst);
        return;
    };
    // SPIKE MF: with folding, the merge takes its input and marks its prefix under the host's
    // global lock, where folds publish, so no fold replaces a graph the merge took.
    if vector::fc::on() && !is_pl {
        let mut picked = None;
        builder.host.publish(&mut || {
            let now = mvcc.read();
            if let Some(inp) = now.falkordb_index.vector_set(key).and_then(vector::VectorSet::merge_input) {
                end_cell.store(inp.end(), Ordering::SeqCst);
                picked = Some((now, inp));
            }
        });
        let Some((now, inp)) = picked else {
            flag.store(false, Ordering::SeqCst);
            return;
        };
        if inp.consumed.len() != input.consumed.len()
            || !inp.consumed.iter().zip(&input.consumed).all(|(a, b)| Arc::ptr_eq(a, b))
        {
            vector::fc::add(vector::fc::MERGE_REPICKS, 1);
        }
        read = now;
        input = inp;
        // A fold may start now, behind this merge.
        mvcc.start_vector_merges(&read);
    }
    w4::add(w4::STARTED, 1);
    let t_start = w4::unix_ns();
    let bug = w4::bug();
    // SPIKE MW: what this merge takes.
    let taken_recs: u64 = input.consumed.iter().map(|g| g.slots() as u64).sum();
    let taken_live: u64 = input.consumed.iter().map(|g| g.live()).sum();
    let taken_tombs: u64 = input.consumed.iter().map(|g| g.dead_count()).sum();
    let (main_live, main_recs) = (input.main.live(), input.main.slots());
    let threads = w4::threads();
    let (main2, stats) = vector::merge(&input, read.node_attrs(), threads, bug);
    let t_merged = w4::unix_ns();
    stats.record();
    let delay = w4::delay_ms();
    if delay > 0 {
        let t = std::time::Instant::now();
        std::thread::sleep(Duration::from_millis(delay));
        w4::add(w4::NS_DELAY, t.elapsed().as_nanos() as u64);
    }
    let mut main2 = Some(Arc::new(main2));
    let mut outcome = None;
    let mut _replaced = None;
    let mut t_locked = 0u64;
    let mut ns_hold = 0u64;
    let mut waiting_after = u64::MAX;
    builder.host.publish(&mut || {
        if builder.stopped() {
            return;
        }
        let Some(m) = main2.take() else {
            return;
        };
        t_locked = w4::unix_ns();
        let t = std::time::Instant::now();
        let (r, replaced) = mvcc.commit_vector_merge(key, &input, m, bug);
        let ns = t.elapsed().as_nanos() as u64;
        w4::add(w4::NS_GIL, ns);
        w4::max(w4::NS_GIL_MAX, ns);
        ns_hold = ns;
        // SPIKE MF: the prefix is gone from the list, or the merge is discarded: no merge runs.
        end_cell.store(0, Ordering::SeqCst);
        let now = mvcc.read();
        if let Some(s) = now.falkordb_index.vector_set(key) {
            waiting_after = s.frozen.len() as u64;
            vector::mw::set_state(s);
        }
        _replaced = Some(replaced);
        outcome = Some(r);
    });
    end_cell.store(0, Ordering::SeqCst);
    // SPIKE PL6: the merger's rate for the paced writer, before the writers wake.
    if matches!(outcome, Some(Ok(Some(true)))) {
        vector::pl6::note_merge(taken_recs, w4::unix_ns().saturating_sub(t_start));
    }
    vector::fc::notify();
    let t_end = w4::unix_ns();
    vector::mw::LOG.lock().unwrap().push(format!(
        concat!(
            "{{\"t_start\":{},\"t_merged\":{},\"t_locked\":{},\"t_end\":{},\"published\":{},",
            "\"threads\":{},\"main_live\":{},\"main_recs\":{},\"taken_graphs\":{},",
            "\"read_frozen\":{},\"taken_recs\":{},\"taken_live\":{},\"taken_tombs\":{},",
            "\"waiting_after\":{},\"deleted\":{},\"inserted\":{},\"repruned\":{},\"rounds\":{},",
            "\"ns_delete\":{},\"ns_search\":{},\"ns_apply\":{},\"ns_back\":{},\"ns_entry\":{},",
            "\"ns_walk\":{},\"ns_blocks\":{},\"ns_total\":{},\"ns_pub_hold\":{},",
            "\"cpu_total\":{},\"cpu_walk\":{},\"dist_total\":{},\"walk_visited\":{},",
            "\"walk_rescued\":{},\"stranded\":{},\"lost\":{},\"blocks_copied\":{},\"blocks_total\":{}}}"
        ),
        t_start, t_merged, t_locked, t_end, u8::from(matches!(outcome, Some(Ok(Some(true))))),
        threads, main_live, main_recs, input.consumed.len(),
        input.read_frozen.len(), taken_recs, taken_live, taken_tombs,
        if waiting_after == u64::MAX { -1 } else { waiting_after as i64 },
        stats.deleted, stats.inserted, stats.repruned, stats.rounds,
        stats.ns_delete, stats.ns_search, stats.ns_apply, stats.ns_back, stats.ns_entry,
        stats.ns_walk, stats.ns_blocks, stats.ns_total, ns_hold,
        stats.cpu_total, stats.cpu_walk, stats.dist_total, stats.walk_visited,
        stats.walk_room + stats.walk_evict, stats.stranded, stats.lost, stats.blocks_copied,
        stats.blocks_total,
    ));
    // SPIKE PL: a discarded merge gives its run back.
    if !matches!(outcome, Some(Ok(Some(true)))) {
        for g in pl_claimed.iter().flatten() {
            g.pl.release();
        }
    }
    match outcome {
        Some(Ok(Some(true))) => w4::add(w4::PUBLISHED, 1),
        Some(Ok(Some(false))) => w4::add(w4::DISCARDED, 1),
        Some(Ok(None)) => w4::add(w4::GONE, 1),
        Some(Err(ref e)) => builder.host.warn(&format!("vector merge not published: {e}")),
        None => {}
    }
    w4::LOG.lock().unwrap().push((
        t_start,
        w4::unix_ns(),
        u64::from(matches!(outcome, Some(Ok(Some(true))))),
    ));
    flag.store(false, Ordering::SeqCst);
    drop(read);
    drop(input);
    if !builder.stopped() {
        let now = mvcc.read();
        mvcc.start_vector_merges(&now);
    }
}

/// SPIKE MF: run the fold of vector index `key` of `graph` on the builder's pool; whether it was
/// queued (no builder: unit tests, so the caller clears the index's fold flag).
pub(crate) fn enqueue_vector_fold(
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
) -> bool {
    let Some(builder) = BUILDER.get() else {
        return false;
    };
    let Some(pool) = builder.pool.get() else {
        return false;
    };
    let b = Arc::clone(builder);
    pool.spawn(move || run_vector_fold(&b, &graph, &key), None);
    true
}

/// SPIKE MF: the fold job: while a merge runs and two entries wait behind it, fold the second
/// into a copy of the first ([`vector::fold_step`]) with no lock, publish it under the host's
/// global lock ([`MvccGraph::commit_vector_fold`]), and go on. One JSON row per step.
fn run_vector_fold(
    builder: &Builder,
    graph: &Weak<MvccGraph>,
    key: &super::falkordb_index::IndexKey,
) {
    use super::vector::{self, fc, w4};
    let Some(mvcc) = graph.upgrade() else {
        return;
    };
    fc::add(fc::JOBS, 1);
    let flag = {
        let read = mvcc.read();
        let Some(set) = read.falkordb_index.vector_set(key) else {
            return;
        };
        set.folding_flag()
    };
    loop {
        if builder.stopped() {
            break;
        }
        let read = mvcc.read();
        let Some(set) = read.falkordb_index.vector_set(key) else {
            break;
        };
        let Some((base, next)) = set.fold_input() else {
            break;
        };
        let unfolded_before = set.unfolded();
        fc::add(fc::STARTED, 1);
        fc::add(fc::INPUTS, next.len() as u64);
        let t_start = w4::unix_ns();
        let t = std::time::Instant::now();
        // SPIKE WC: every waiting graph in one step; MF: one graph per step.
        let (p, n, cpu, dist) = if vector::wc::on() {
            vector::fold_many(&base, &next, read.node_attrs())
        } else {
            vector::fold_step(&base, &next[0], read.node_attrs())
        };
        let wall = t.elapsed().as_nanos() as u64;
        let (p_live, p_span, base_span) = (p.live(), p.span, base.span);
        let p = Arc::new(p);
        let mut outcome = None;
        let mut ns_hold = 0u64;
        builder.host.publish(&mut || {
            if builder.stopped() {
                return;
            }
            let t = std::time::Instant::now();
            let (r, _replaced) = mvcc.commit_vector_fold(key, &base, &next, Arc::clone(&p));
            ns_hold = t.elapsed().as_nanos() as u64;
            outcome = Some(r);
        });
        let published = matches!(outcome, Some(Ok(Some(true))));
        fc::add(if published { fc::PUBLISHED } else { fc::DISCARDED }, 1);
        fc::add(fc::VECTORS, n);
        fc::add(fc::NS_CPU, cpu);
        fc::add(fc::NS_WALL, wall);
        fc::add(fc::DIST, dist);
        fc::add(fc::NS_PUB_GIL, ns_hold);
        if published {
            fc::max(fc::P_MAX, p_live);
        }
        if let Some(Err(ref e)) = outcome {
            builder.host.warn(&format!("vector fold not published: {e}"));
        }
        fc::LOG.lock().unwrap().push(format!(
            concat!(
                "{{\"kind\":\"fold\",\"t_start\":{},\"t_end\":{},\"published\":{},",
                "\"vectors\":{},\"ns_cpu\":{},\"ns_wall\":{},\"dist\":{},\"p_live\":{},",
                "\"p_span\":{},\"base_span\":{},\"unfolded_before\":{},\"ns_pub_hold\":{},",
                "\"inputs\":{}}}"
            ),
            t_start, w4::unix_ns(), u8::from(published), n, cpu, wall, dist, p_live, p_span,
            base_span, unfolded_before, ns_hold, next.len(),
        ));
        drop(read);
        fc::notify();
    }
    flag.store(false, Ordering::SeqCst);
    // A graph may have frozen after the last check: start again if there is work.
    if !builder.stopped() {
        let now = mvcc.read();
        mvcc.start_vector_merges(&now);
    }
}

/// SPIKE C1: build main of vector index `key` of `graph` on the builder's pool; whether it was
/// queued (no builder: unit tests, so the caller clears the index's flag).
pub(crate) fn enqueue_vector_build(
    graph: Weak<MvccGraph>,
    key: super::falkordb_index::IndexKey,
) -> bool {
    let Some(builder) = BUILDER.get() else {
        return false;
    };
    let Some(pool) = builder.pool.get() else {
        return false;
    };
    let b = Arc::clone(builder);
    pool.spawn(move || run_vector_build(&b, &graph, &key), None);
    true
}

/// SPIKE C1: one build: read the published version with no lock, build main from its label's
/// nodes on the merge's threads, publish it under the host's global lock
/// ([`MvccGraph::commit_vector_build`]): installed only if the published index is still building
/// on the main this build read. Discarded otherwise (the index was dropped or re-created), and the
/// next commit starts another build if one is still wanted.
fn run_vector_build(
    builder: &Builder,
    graph: &Weak<MvccGraph>,
    key: &super::falkordb_index::IndexKey,
) {
    use super::vector::{self, c1, w4};
    let Some(mvcc) = graph.upgrade() else {
        return;
    };
    let read = mvcc.read();
    let Some(set) = read.falkordb_index.vector_set(key) else {
        return;
    };
    let flag = set.merging_flag();
    if !set.building {
        flag.store(false, Ordering::SeqCst);
        return;
    }
    c1::add(c1::STARTED, 1);
    let read_main = Arc::clone(&set.main);
    let (params, attr) = set.params_attr();
    let t = std::time::Instant::now();
    let nodes: Vec<u64> = read
        .get_label_matrix(&key.0)
        .map_or_else(Vec::new, |lm| lm.iter(0, u64::MAX).map(|(n, _)| n).collect());
    let threads = w4::threads();
    let c0 = std::time::Instant::now();
    let cpu0 = thread_cpu_ns();
    let (main2, workers_cpu) =
        vector::build_main(params, attr, read.node_attrs(), &nodes, threads, c1::batched());
    let cpu = thread_cpu_ns() - cpu0 + workers_cpu;
    let _ = c0;
    let ns = t.elapsed().as_nanos() as u64;
    c1::add(c1::NODES, main2.live());
    c1::add(c1::NS_BUILD, ns);
    c1::set(c1::NS_LAST, ns);
    c1::set(c1::CPU_LAST, cpu);
    c1::set(c1::THREADS_LAST, threads as u64);
    eprintln!(
        "VBUILD job {:?} nodes={} threads={threads} batched={} {:.1}s cpu {:.1}s",
        key,
        main2.live(),
        c1::batched(),
        ns as f64 / 1e9,
        cpu as f64 / 1e9
    );
    let delay = c1::DELAY_SET.load(Ordering::Relaxed);
    if delay > 0 {
        std::thread::sleep(Duration::from_millis(delay));
    }
    let mut main2 = Some(Arc::new(main2));
    let mut outcome = None;
    let mut _replaced = None;
    builder.host.publish(&mut || {
        if builder.stopped() {
            return;
        }
        let Some(m) = main2.take() else {
            return;
        };
        let t = std::time::Instant::now();
        let (r, replaced) = mvcc.commit_vector_build(key, &read_main, m);
        c1::add(c1::NS_GIL, t.elapsed().as_nanos() as u64);
        _replaced = Some(replaced);
        outcome = Some(r);
    });
    match outcome {
        Some(Ok(Some(true))) => c1::add(c1::PUBLISHED, 1),
        Some(Ok(Some(false))) => c1::add(c1::DISCARDED, 1),
        Some(Ok(None)) => c1::add(c1::GONE, 1),
        Some(Err(ref e)) => builder.host.warn(&format!("vector build not published: {e}")),
        None => {}
    }
    flag.store(false, Ordering::SeqCst);
    drop(read);
    drop(read_main);
    if !builder.stopped() {
        // A discarded build of an index still building (re-created meanwhile) starts again; a
        // published one may let a merge start.
        let now = mvcc.read();
        mvcc.start_vector_merges(&now);
    }
}

/// This thread's CPU time, ns.
fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts);
    }
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

impl Sizing {
    /// Every batch reads `n` entities, and none limits its catch-up: for tests that set where
    /// batches stop ([`set_test_sizing`] too).
    pub(crate) const fn fixed(n: usize) -> Self {
        Self {
            floor: n,
            cap: n,
            catch_up_max: u64::MAX,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// A batch reads what its index's batches have read, between the floor and its job's limit.
    /// A fixed sizing reads its size whatever the count.
    #[test]
    fn a_batch_reads_what_its_index_has_read_between_the_floor_and_its_limit() {
        let sizing = Sizing {
            floor: 10,
            cap: 1_000,
            catch_up_max: 0,
        };
        for (read, limit, batch) in [
            (0, 1_000, 10),
            (9, 1_000, 10),
            (400, 1_000, 400),
            (400, 200, 200),
            (400, 10, 10),
            (5_000, 1_000, 1_000),
            (5_000, 500, 500),
            (u64::MAX, 1_000, 1_000),
        ] {
            assert_eq!(
                sizing.batch(read, limit),
                batch,
                "{read} read, limit {limit}"
            );
        }
        assert_eq!(Sizing::fixed(7).batch(5_000, 7), 7);
        assert_eq!(Sizing::fixed(7).batch(0, 7), 7);
    }

    /// A batch publishes on a local host holding its global lock: not while a writer holds it.
    #[test]
    fn a_local_host_publishes_holding_its_global_lock() {
        let host = LocalHost::default();
        let published = AtomicBool::new(false);
        thread::scope(|scope| {
            let writer = host.lock();
            scope.spawn(|| host.publish(&mut || published.store(true, Ordering::SeqCst)));
            thread::sleep(Duration::from_millis(100));
            assert!(
                !published.load(Ordering::SeqCst),
                "published while a writer held the lock"
            );
            drop(writer);
        });
        assert!(published.load(Ordering::SeqCst));
    }
}
