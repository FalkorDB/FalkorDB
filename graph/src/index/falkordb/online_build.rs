//! The background index builder: builds every `Building` index, in every graph, in batches, on a
//! pool of its own.
//!
//! A commit that brings in a `Building` index starts a [`BuildJob`] for it
//! ([`MvccGraph::commit`]), and so does a load that leaves one ([`MvccGraph::from_graph`]). A job
//! builds one generation of one index ([`IndexEntry::generation`]): it runs one batch after another
//! on the pool ([`Builder::run_steps`]) while that generation is `Building`, unless a batch fails
//! ([`Step::Failed`]).
//! An index dropped, or dropped and created again, is another generation, so its job ends, and the
//! commit that created the new one started a job of its own. Each generation is started once, so no
//! two jobs build one index. A job holds its graph weakly: once the graph is gone, so is the job.
//! Nothing here knows about Redis: a batch publishes through the builder's [`BuildHost`].
//!
//! A batch of a vector index is long, so it shares its work with the pool's other workers
//! ([`fan_out`]), and stops partway once its index is no longer wanted ([`Workers::is_wanted`]).
//!
//! The folds, seals and merges of vector indexes run on the pool too ([`FoldJob`], [`MergeJob`]).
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
//! left behind by it, but a vector index's stops at its next round. The stop is for good.
//!
//! [`IndexEntry::generation`]: super::versioned::IndexEntry::generation
//! [`MvccGraph::commit`]: crate::graph::mvcc_graph::MvccGraph::commit
//! [`MvccGraph::commit_indexer_batch`]: crate::graph::mvcc_graph::MvccGraph::commit_indexer_batch
//! [`MvccGraph::from_graph`]: crate::graph::mvcc_graph::MvccGraph::from_graph
//! [`MergeJob`]: super::vector::merger::MergeJob

use std::fmt::Display;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use super::jobs::IndexJob;
use super::vector::folder::FoldJob;
use super::vector::version::VectorIndexVersion;
#[cfg(feature = "vector-index")]
use super::vector::version::VectorName;
use super::versioned::{
    BatchError, CatchUp, Discarded, IndexId, IndexerCommit, PreparedBatch, VersionedIndex,
};
use crate::graph::graph::Graph;
use crate::graph::mvcc_graph::{CommitError, MvccGraph};
use crate::mvcc_stats::{self, Event};
use crate::threadpool::ThreadPool;
use parking_lot::Mutex;
#[cfg(test)]
use parking_lot::{FairMutex, FairMutexGuard};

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

    /// Report what an operator should see: a batch that could not be made, or whose version was
    /// refused, after which its index's build stops. The default writes to stderr; the Redis host
    /// logs it.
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
/// job's limit ([`BuildJob::limit`]). With no writers they go 10,000, 10,000, 20,000, 40,000, ...,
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
///   8M it costs 1,499 per entity against 1,501 uncapped; a cap of 1M cost 1,736. For a vector
///   index it bounds how long a batch runs, and holds the version it reads: minutes at 4M.
/// - `catch_up_max`: 10,000. Inserting 10,000 scattered tuples into an 8M-entity column holds
///   the locks for about 13 ms, and a batch at the floor never does more than that.
pub(crate) const SIZING: Sizing = Sizing {
    floor: 10_000,
    cap: 4_000_000,
    catch_up_max: 10_000,
};

/// The largest batch [`set_test_sizing`] is given: the builder's own largest, [`SIZING`]'s
/// cap, so a test's batch holds no more in memory than a build's own does.
pub const MAX_TEST_BATCH: usize = SIZING.cap;

/// The batch size every builder uses instead of its own sizing, or 0 for its own
/// ([`set_test_sizing`]).
static TEST_BATCH: AtomicUsize = AtomicUsize::new(0);

/// How long each batch holds its read before it publishes, in milliseconds ([`set_test_sizing`]).
static TEST_BATCH_DELAY_MS: AtomicU64 = AtomicU64::new(0);

/// Make batches read `batch` entities ([`Sizing::test`]) and then sleep `delay_ms` before they
/// publish, or with a `batch` of 0 go back to the builder's own sizing (and no sleep).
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
    /// [`BuildJob::limit`] is `limit`: `read`, between `floor` and `limit`.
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

/// What a job's batch did, and so what the job does next ([`BuildJob::step`]).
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
    /// The batch could not be made ([`BatchError`]), or its version was refused, which only a bug
    /// makes happen, and the job ends, leaving its generation `Building`: reads on the index go on
    /// as while it is built, and never reach another index. Writers keep adding the entities they
    /// write in a Range column to the set a batch clears, and no batch comes any more: the set
    /// grows until the index is dropped, or the graph is deleted or loaded again, and each writer's
    /// commit that writes the index copies it. A load builds a Range column without the builder,
    /// and starts another job for a vector index. So does a `CREATE INDEX` after a drop, or
    /// replayed from an AOF or a replication stream, of either kind; the same bug may refuse that
    /// job too. A job that ran again instead could fail forever, reading a batch and logging a
    /// warning each time.
    Failed,
    /// The job's generation is `Ready`: its build is over.
    Done,
    /// The job is over before its generation is `Ready`, for a reason outside it: the builder has
    /// stopped, the graph is gone, or the index was dropped, or dropped and created again, which
    /// is another generation that a job of its own builds.
    Cancelled,
}

/// Runs jobs on a pool of its own. The builder is one ([`start`], [`stop`], [`start_jobs`]); tests
/// make their own.
pub(crate) struct Builder {
    sizing: Sizing,
    pub(crate) host: Arc<dyn BuildHost>,
    pool: OnceLock<ThreadPool>,
    /// Set by the stop, for good. A batch checks it before it reads and again before it publishes:
    /// one that has not started reading does not, and one that waited to publish publishes
    /// nothing.
    stopped: AtomicBool,
    /// While the host replays a log ([`Self::set_replaying`]), the builds to start once that is over:
    /// each one's graph, index and generation. Under a lock of its own, as `GRAPH.COPY` starts the
    /// builds of its copy on a worker, without the host's global lock.
    waiting: Mutex<Option<Vec<(Weak<MvccGraph>, IndexId, u64)>>>,
    /// Run once by the next batch while it reads, holding what it holds then, on the batch's
    /// version: for a test that needs a batch held there, or what it read.
    #[cfg(test)]
    pub(crate) while_reading: Mutex<Option<Box<dyn FnOnce(&Graph) + Send>>>,
    /// Once set, the next batch's version is refused, as only a bug refuses one: for a test of
    /// what a job does then ([`Step::Failed`]).
    #[cfg(test)]
    pub(crate) refuse_publish: AtomicBool,
    /// Run each time a batch or a merge asks whether it is still wanted, before the answer: for a
    /// test that acts in the middle of one.
    #[cfg(test)]
    pub(crate) before_wanted: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// How many runners vector indexes' batches and merges queued on the pool ([`fan_out`]).
    #[cfg(test)]
    pub(crate) runners: AtomicUsize,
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
            waiting: Mutex::new(None),
            #[cfg(test)]
            while_reading: Mutex::new(None),
            #[cfg(test)]
            refuse_publish: AtomicBool::new(false),
            #[cfg(test)]
            before_wanted: Mutex::new(None),
            #[cfg(test)]
            runners: AtomicUsize::new(0),
        })
    }

    /// The sizing a batch uses now: the test's ([`set_test_sizing`]) while one is set, otherwise
    /// the builder's own.
    fn sizing(&self) -> Sizing {
        match TEST_BATCH.load(Ordering::Relaxed) {
            0 => self.sizing,
            batch => Sizing::test(batch),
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

    /// The host replays a log of writes from now on (Redis: an AOF, as it loads), or no longer does. No
    /// build starts during a replay, so a replayed write may leave its vectors to one
    /// ([`Graph::apply_index_writes`]). The builds that waited start when it ends.
    pub(crate) fn set_replaying(
        self: &Arc<Self>,
        is_replaying: bool,
    ) {
        if is_replaying {
            self.waiting.lock().get_or_insert_default();
            return;
        }
        let waiting = self.waiting.lock().take();
        for (graph, id, generation) in waiting.into_iter().flatten() {
            self.enqueue(graph, id, generation);
        }
    }

    /// Start the [`BuildJob`] that builds generation `generation` of index `id` of `graph`, or have it
    /// wait for the end of a replay ([`Self::set_replaying`]). Never blocks: [`MvccGraph::commit`]
    /// calls it under the host's global lock.
    ///
    /// [`MvccGraph::commit`]: crate::graph::mvcc_graph::MvccGraph::commit
    pub(crate) fn enqueue(
        self: &Arc<Self>,
        graph: Weak<MvccGraph>,
        id: IndexId,
        generation: u64,
    ) {
        if let Some(waiting) = self.waiting.lock().as_mut() {
            waiting.push((graph, id, generation));
            return;
        }
        let mut job = BuildJob::new(Arc::clone(self), graph, id, generation);
        self.run_steps(move || matches!(job.step(), Step::More | Step::TooLarge));
    }

    /// Run a job on the pool: its `step`, again and again until one returns `false`. After each step
    /// the job goes to the back of the pool's queue, so jobs take turns, however few the workers.
    pub(crate) fn run_steps(
        self: &Arc<Self>,
        mut step: impl FnMut() -> bool + Send + 'static,
    ) {
        let builder = Arc::clone(self);
        self.spawn(move || {
            if step() {
                builder.run_steps(step);
            }
        });
    }

    /// Run `task` on the pool. The module's builder is started before any graph exists ([`start`]). One
    /// that is not started drops the task: a test that has one takes its jobs' steps itself.
    pub(crate) fn spawn(
        &self,
        task: impl FnOnce() + Send + 'static,
    ) {
        if let Some(pool) = self.pool.get() {
            pool.spawn(task, None);
        }
    }

    /// Whether the builder was stopped ([`Self::stop_within`]).
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// This builder's pool, for a job's work that goes on while `is_wanted`.
    pub(crate) fn workers<'job>(
        self: &Arc<Self>,
        is_wanted: &'job dyn Fn() -> bool,
    ) -> Workers<'job> {
        let builder = Arc::clone(self);
        Workers {
            spawn: Arc::new(move |task| {
                #[cfg(test)]
                builder.runners.fetch_add(1, Ordering::Relaxed);
                builder.spawn(task);
            }),
            is_wanted,
        }
    }

    /// Runs the test's [`Self::before_wanted`].
    #[cfg(test)]
    pub(crate) fn run_before_wanted(&self) {
        let before = self.before_wanted.lock().clone();
        if let Some(before) = before {
            before();
        }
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

/// Runs a task on the build pool (`Builder::spawn`, #4321), some time later or never.
pub type Spawn = Arc<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;

/// What work that is shared with the build pool gets from its caller.
pub struct Workers<'job> {
    pub spawn: Spawn,
    /// Whether the work is still wanted. Work in rounds asks before each one.
    pub is_wanted: &'job dyn Fn() -> bool,
}

impl Workers<'_> {
    /// No other worker: the caller's thread does all of the work.
    pub fn none() -> Self {
        Self::on(Arc::new(drop))
    }

    /// The pool `spawn` runs tasks on, for work that stays wanted.
    pub fn on(spawn: Spawn) -> Self {
        Self {
            spawn,
            is_wanted: &|| true,
        }
    }
}

/// How many items one [`fan_out`] task takes.
pub const TASK_ITEMS: usize = 16;

/// What the threads of one [`fan_out`] share. A runner, a job on the pool that does one task, holds
/// it only while it does so.
struct FanOut<S, R, W> {
    /// What the work reads. Fields drop in this order, so the state is let go of before `results`:
    /// once that channel closes, only the caller holds the state.
    state: Arc<S>,
    work: W,
    items: usize,
    /// The first task that nobody has taken.
    next: AtomicUsize,
    /// Queues a runner on the pool.
    spawn: Spawn,
    /// Where each task sends its number and what it returned.
    results: Sender<(usize, R)>,
}

impl<S, R, W> FanOut<S, R, W>
where
    S: Send + Sync + 'static,
    R: Send + 'static,
    W: Fn(&S, Range<usize>) -> R + Send + Sync + 'static,
{
    /// Takes the next task, if one is left.
    fn take_task(&self) -> Option<usize> {
        let task = self.next.fetch_add(1, Ordering::Relaxed);
        (task * TASK_ITEMS < self.items).then_some(task)
    }

    /// Does `task` and sends what it returned.
    fn do_task(
        &self,
        task: usize,
    ) {
        let start = task * TASK_ITEMS;
        let result = (self.work)(&self.state, start..self.items.min(start + TASK_ITEMS));
        // Nobody receives it if the caller panicked.
        _ = self.results.send((task, result));
    }

    /// Queues a runner on the pool, if a task is left. Once a pool thread gets to it, it takes a
    /// task, queues the next runner, and then does its task. So one runner at most waits in the
    /// queue, and the runners fill the free threads, however many there are.
    ///
    /// The runner takes its task before it queues the next one, so this ends on a pool that runs a
    /// job at once too: each runner leaves one task fewer.
    fn queue_runner(self: &Arc<Self>) {
        if self.next.load(Ordering::Relaxed) * TASK_ITEMS >= self.items {
            return;
        }
        let fan_out = Arc::downgrade(self);
        (self.spawn)(Box::new(move || {
            let Some(fan_out) = fan_out.upgrade() else {
                return;
            };
            if let Some(task) = fan_out.take_task() {
                fan_out.queue_runner();
                fan_out.do_task(task);
            }
        }));
    }
}

/// Runs `work` over `0..items`, on this thread and on the pool, and returns `state`, which the work
/// reads, with what each task returned, in task order (the task over the first items first).
///
/// The items are split into tasks of [`TASK_ITEMS`]. No task is given to a thread: whoever is free
/// takes the next one. This thread takes tasks until none is left. The pool's threads help: a
/// runner does one task, if one is left when a pool thread gets to it. Each queues the next one when
/// it starts, so a job queued meanwhile, such as a fold, has one runner at most ahead of it.
///
/// The runners may never run: this thread may be the pool's only one, or the others may be busy. So
/// this thread does every task they have not taken, and then waits only for the runners at work.
/// `None` if a runner panicked; a panic on this thread goes on to the caller.
///
/// A runner still queued once this returns holds neither `state` nor `work`, and does nothing.
pub fn fan_out<S, R>(
    spawn: &Spawn,
    state: S,
    items: usize,
    work: impl Fn(&S, Range<usize>) -> R + Send + Sync + 'static,
) -> Option<(S, Vec<R>)>
where
    S: Send + Sync + 'static,
    R: Send + 'static,
{
    let tasks = items.div_ceil(TASK_ITEMS);
    let state = Arc::new(state);
    let (sender, receiver) = channel();
    let fan_out = Arc::new(FanOut {
        state: Arc::clone(&state),
        work,
        items,
        next: AtomicUsize::new(0),
        spawn: Arc::clone(spawn),
        results: sender,
    });
    // This thread does a single task itself.
    if tasks > 1 {
        fan_out.queue_runner();
    }
    // This thread works too, as the runners may never run.
    while let Some(task) = fan_out.take_task() {
        fan_out.do_task(task);
    }
    drop(fan_out);
    // Tasks end in any order. The channel closes once the last runner at work lets go.
    let mut results: Vec<Option<R>> = (0..tasks).map(|_| None).collect();
    for (task, result) in receiver {
        results[task] = Some(result);
    }
    let results = results.into_iter().collect::<Option<_>>()?;
    Some((Arc::into_inner(state)?, results))
}

/// A pool of `threads` threads, as the builder's.
#[cfg(test)]
#[must_use]
pub fn test_spawn(threads: usize) -> Spawn {
    let pool = ThreadPool::new(threads);
    Arc::new(move |task| pool.spawn(task, None))
}

/// The build of one generation of one index: one batch at a time on its builder's pool, until that
/// generation is `Ready` or gone, or a batch's version is refused ([`Step::Failed`]).
pub(crate) struct BuildJob {
    builder: Arc<Builder>,
    /// Held weakly, so the job does not keep a deleted graph alive: once the key is deleted and no
    /// query still holds the graph, it is freed, and the job's batch, or its next one, finds it
    /// gone and ends. A strong handle would keep the whole graph in memory, and the job building
    /// it, until its index is `Ready`.
    graph: Weak<MvccGraph>,
    id: IndexId,
    generation: u64,
    /// The most entities the next batch reads: the cap at first, half the size of a batch writers
    /// made too large to commit, and twice as many after each batch that published, up to the cap.
    pub(crate) limit: usize,
}

impl BuildJob {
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

    /// Starts the build of each `Building` index that `version`, published in `graph`, has and
    /// `replaced` has not, new or created again ([`Graph::indexes_to_build_since`]): a job per
    /// generation. Only the commit that brings an index in starts one, so a commit made during the
    /// build starts none. A graph just loaded replaces nothing.
    pub(crate) fn start_all(
        builder: &Arc<Builder>,
        graph: &Arc<MvccGraph>,
        replaced: Option<&Graph>,
        version: &Graph,
    ) {
        for (id, generation) in version.indexes_to_build_since(replaced) {
            builder.enqueue(Arc::downgrade(graph), id, generation);
        }
    }

    /// One batch of the job's index, published: as many entities as the index's batches have read,
    /// between the floor and [`Self::limit`] ([`Sizing::batch`]), which the batch then moves. A
    /// batch larger than the floor publishes nothing if its commit would catch up on more than
    /// [`Sizing::catch_up_max`] of writers' changes ([`Step::TooLarge`]).
    pub(crate) fn step(&mut self) -> Step {
        let sizing = self.builder.sizing();
        let Read {
            version: _read,
            prepared,
            batch,
            entities,
        } = match self.read() {
            Ok(read) => read,
            Err(step) => return step,
        };
        let Some(mvcc) = self.graph.upgrade() else {
            return Step::Cancelled;
        };
        let mut step = Step::Cancelled;
        // Kept until the batch is over, so that what only they hold is freed with no lock of the
        // host's held:
        // - `_read`, the version the batch read, with whatever writers replaced since: much, after
        //   a vector index's long batch.
        // - `_built`, the batch's index: the commit takes `prepared` and frees it under the lock
        //   unless it publishes it as it is, and with it the pages the batch copied. A clone of an
        //   index shares its pages, so they are freed with this instead.
        // - `_replaced`, the version published when the batch commits: the one its commit replaces,
        //   and with it the column's old pages, or the one still published if nothing is. A batch
        //   of scattered values copies most of its column. On an 8M-entity column, a large batch's
        //   publish held the GIL for about 1.6 ms with the replaced version's pages freed inside
        //   it, and 0.01 ms with them kept (a log of each publish's hold, release build).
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
                    self.warn(&e);
                    Step::Failed
                }
            };
        });
        self.limit = match step {
            Step::More => self.limit.saturating_mul(2).min(sizing.cap),
            Step::TooLarge => (entities / 2).max(sizing.floor),
            Step::Failed | Step::Done | Step::Cancelled => self.limit,
        };
        if step == Step::Done {
            self.request_fold(&mvcc);
        }
        step
    }

    /// Requests a fold of the index, if a vector index, that the last batch has just made `Ready`: P
    /// was not sealed until now.
    fn request_fold(
        &self,
        mvcc: &Arc<MvccGraph>,
    ) {
        if let IndexId::Vector(entity, key) = &self.id {
            let (version, name) = (mvcc.read(), (*entity, key.clone()));
            if let Some(entry) = VectorIndexVersion::entry(&version.falkordb_index, &name) {
                FoldJob::new(&self.builder, Weak::clone(&self.graph), &name, entry).request();
            }
        }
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
        let version = mvcc.read();
        let mut prepared = version.new_build_version();
        // Not held while the batch reads: a batch of a deleted graph is not wanted.
        drop(mvcc);
        if let Some(step) = standing(&prepared, &self.id, self.generation) {
            return Err(step);
        }
        let read = prepared.index_build_read(&self.id).unwrap_or(0);
        // The cap too: a test's sizing ([`set_test_sizing`]) can be smaller than the limit the job
        // grew to under another.
        let entities = sizing.batch(read, self.limit.min(sizing.cap));
        let is_wanted = || self.is_wanted();
        let workers = self.builder.workers(&is_wanted);
        let mut batch = match prepared.indexer_prepare_with(&self.id, entities, &workers) {
            Ok(Some(batch)) => batch,
            // Never `Ok(None)`: the index is `Building` in this version.
            Ok(None) | Err(BatchError::NotWanted) => return Err(Step::Cancelled),
            Err(error) => {
                self.warn(&error);
                return Err(Step::Failed);
            }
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
            version,
            prepared,
            batch,
            entities,
        })
    }

    /// Whether the published version still waits for this build, and the builder runs.
    fn is_wanted(&self) -> bool {
        #[cfg(test)]
        self.builder.run_before_wanted();
        let graph = self.graph.upgrade().filter(|_| !self.builder.stopped());
        graph.is_some_and(|mvcc| standing(&mvcc.read(), &self.id, self.generation).is_none())
    }

    /// Reports `why` the job ends with its index still under construction.
    fn warn(
        &self,
        why: &dyn Display,
    ) {
        let id = &self.id;
        self.builder.host.warn(&format!(
            "native index: a batch of {id:?} was not published ({why}), so its build has stopped \
             and the index is left under construction. Drop it and create it again, or load the \
             graph again, to start another build."
        ));
    }
}

/// What a batch's read hands its publish ([`BuildJob::read`]).
struct Read {
    /// The published version the batch read.
    version: Arc<Graph>,
    /// A new build version of it, with the batch applied.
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

/// Starts the jobs that a writer's commit leaves to do, once it has published `version` over
/// `replaced` in `graph`: each kind of job picks its indexes.
///
/// Before the builder starts, nothing: the module starts it before any graph exists, and no unit
/// test starts it. Tests share a process, so its jobs would build other tests' indexes while they
/// run; a test that runs jobs makes a builder of its own.
pub(crate) fn start_jobs(
    graph: &Arc<MvccGraph>,
    replaced: &Graph,
    version: &Graph,
) {
    let Some(builder) = BUILDER.get() else {
        return;
    };
    BuildJob::start_all(builder, graph, Some(replaced), version);
    FoldJob::request_all(builder, graph, version);
}

/// The host tells the builder that it starts or ends the replay of a log
/// ([`Builder::set_replaying`]).
pub fn set_replaying(is_replaying: bool) {
    if let Some(builder) = BUILDER.get() {
        builder.set_replaying(is_replaying);
    }
}

/// Whether the host replays a log ([`set_replaying`]). As [`start_jobs`], `false` before the builder
/// starts.
#[cfg(feature = "vector-index")]
pub(crate) fn is_replaying() -> bool {
    BUILDER
        .get()
        .is_some_and(|builder| builder.waiting.lock().is_some())
}

/// Has P sealed in the vector index on `name`, if a query finds in `version` that it is due
/// ([`FoldJob::request_seal`]). As [`start_jobs`], nothing before the builder starts.
#[cfg(feature = "vector-index")]
pub(crate) fn request_seal(
    version: &Graph,
    name: &VectorName,
) {
    if let Some(builder) = BUILDER.get() {
        FoldJob::request_seal(builder, version, name);
    }
}

/// Start the builds a load left to do in `graph` ([`BuildJob::start_all`]): those of its vector
/// indexes whose label has entities. A load leaves them empty and `Building`, where it fills the
/// Range columns itself. As [`start_jobs`], nothing before the builder starts.
pub(crate) fn enqueue_loaded(graph: &Arc<MvccGraph>) {
    if let Some(builder) = BUILDER.get() {
        BuildJob::start_all(builder, graph, None, &graph.read());
    }
}

impl Sizing {
    /// A test's sizing ([`set_test_sizing`]): batches of `batch` entities. Up to the builder's
    /// floor that is [`Self::fixed`], as a test wants: a batch at the floor never limits its
    /// catch-up anyway. Above it, the builder's own sizing ([`SIZING`]) with `batch` as its cap:
    /// a batch limits its catch-up as a build's own does, and one that would catch up on too much
    /// halves, so a test's batch holds no more than a build's own and never retries at one size.
    pub(crate) const fn test(batch: usize) -> Self {
        if batch <= SIZING.floor {
            Self::fixed(batch)
        } else {
            Self {
                cap: batch,
                ..SIZING
            }
        }
    }

    /// Every batch reads `n` entities, and none limits its catch-up: for tests that set where
    /// batches stop (`set_test_sizing` too).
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
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Barrier;
    use std::sync::mpsc::TryRecvError;
    use std::time::Instant;
    use std::{hint, iter, thread};

    use super::*;

    /// Each item once, the results in task order, and the state back, held by nobody else. The
    /// fan-out runs on a thread of its own, or as a task of the pool, as a build's batch does.
    /// None waits for a task that has not started: one pool never runs any, one has every thread
    /// busy until the fan-out is over, and one has a single thread, the fan-out's own. One runs a
    /// job at once, on the thread that queues it.
    #[test]
    fn a_fan_out_ends_on_any_pool() {
        let (sender, receiver) = channel();
        let start = |on: &Spawn, spawn: &Spawn| {
            let (sender, spawn) = (sender.clone(), Arc::clone(spawn));
            on(Box::new(move || {
                let runs: Vec<AtomicUsize> = (0..100).map(|_| AtomicUsize::new(0)).collect();
                let work = |runs: &Arc<Vec<AtomicUsize>>, range: Range<usize>| {
                    let start = range.start;
                    range.for_each(|item| _ = runs[item].fetch_add(1, Ordering::Relaxed));
                    start
                };
                let (runs, starts) = fan_out(&spawn, Arc::new(runs), 100, work).unwrap();
                let runs = Arc::into_inner(runs).unwrap();
                let runs: Vec<usize> = runs.into_iter().map(AtomicUsize::into_inner).collect();
                let none = fan_out(&spawn, (), 0, |(), _| {}).unwrap();
                sender.send((runs, starts, none)).unwrap();
            }));
        };
        let check = |pool: &str| {
            let seen = receiver.recv_timeout(Duration::from_secs(10)).expect(pool);
            let starts = (0..7).map(|task| task * TASK_ITEMS).collect();
            assert_eq!(seen, (vec![1; 100], starts, ((), vec![])), "{pool}");
        };
        let own_thread = test_spawn(1);
        start(&own_thread, &Workers::none().spawn);
        check("a pool that runs nothing");
        let at_once: Spawn = Arc::new(|task| task());
        start(&own_thread, &at_once);
        check("a pool that runs a job at once");

        let busy = test_spawn(2);
        let until_over = Arc::new(Mutex::new(()));
        let not_over = until_over.lock();
        for _ in 0..2 {
            let until_over = Arc::clone(&until_over);
            busy(Box::new(move || drop(until_over.lock())));
        }
        start(&own_thread, &busy);
        check("a busy pool");
        drop(not_over);

        for threads in [1, 2, 4] {
            let pool = test_spawn(threads);
            start(&pool, &pool);
            check(&format!("a pool of {threads}"));
        }
    }

    /// Two tasks start together, one on this thread and one on the pool's, whose result comes
    /// later: the fan-out waits for it.
    #[test]
    fn a_fan_out_waits_for_the_tasks_at_work() {
        let this = thread::current().id();
        let work = move |both: &Barrier, range: Range<usize>| {
            both.wait();
            if thread::current().id() != this {
                thread::sleep(Duration::from_millis(100));
            }
            range.start
        };
        let starts = fan_out(&test_spawn(1), Barrier::new(2), 2 * TASK_ITEMS, work);
        assert_eq!(starts.map(|(_, starts)| starts), Some(vec![0, TASK_ITEMS]));
    }

    /// One runner at most waits in the pool's queue, and every pool thread helps: each task here
    /// waits until all four threads have one.
    #[test]
    fn a_fan_out_queues_one_runner_at_a_time() {
        let (waiting, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let queue = Arc::new((waiting, most));
        let (counted, pool) = (Arc::clone(&queue), test_spawn(3));
        let spawn: Spawn = Arc::new(move |runner| {
            let (waiting, most) = &*counted;
            most.fetch_max(waiting.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            let counted = Arc::clone(&counted);
            pool(Box::new(move || {
                counted.0.fetch_sub(1, Ordering::SeqCst);
                runner();
            }));
        });
        let (sender, receiver) = channel();
        thread::spawn(move || {
            let work = |all: &Barrier, range: Range<usize>| {
                all.wait();
                range.start
            };
            let done = fan_out(&spawn, Barrier::new(4), 32 * TASK_ITEMS, work);
            sender.send(done.map(|(_, starts)| starts))
        });
        let starts = receiver.recv_timeout(Duration::from_secs(10));
        let expected = (0..32).map(|task| task * TASK_ITEMS).collect();
        assert_eq!(starts, Ok(Some(expected)));
        assert_eq!(queue.1.load(Ordering::SeqCst), 1, "runners waited at once");
    }

    /// A job queued during a fan-out starts before its last task is taken. Task 0 queues the job,
    /// tasks 1 and 2 end once it is queued, and the others once it has started. One runner at most
    /// is ahead of the job, so one of the pool's two threads at most is held by the others.
    #[test]
    fn a_job_queued_during_a_fan_out_starts_before_its_last_task() {
        const TASKS: usize = 6;
        #[derive(Default)]
        struct Seen {
            is_queued: AtomicBool,
            taken: AtomicUsize,
            taken_at_start: OnceLock<usize>,
        }
        let wait_until = |is_so: &dyn Fn() -> bool| {
            let start = Instant::now();
            while !is_so() && start.elapsed() < Duration::from_secs(10) {
                thread::yield_now();
            }
        };
        let pool = test_spawn(2);
        let queue = Arc::clone(&pool);
        let work = move |seen: &Arc<Seen>, range: Range<usize>| {
            seen.taken.fetch_add(1, Ordering::SeqCst);
            match range.start / TASK_ITEMS {
                0 => {
                    let job = Arc::clone(seen);
                    queue(Box::new(move || {
                        _ = job.taken_at_start.set(job.taken.load(Ordering::SeqCst));
                    }));
                    seen.is_queued.store(true, Ordering::SeqCst);
                }
                1 | 2 => wait_until(&|| seen.is_queued.load(Ordering::SeqCst)),
                _ => wait_until(&|| seen.taken_at_start.get().is_some()),
            }
        };
        let done = fan_out(&pool, Arc::new(Seen::default()), TASKS * TASK_ITEMS, work);
        let taken = done.and_then(|(seen, _)| seen.taken_at_start.get().copied());
        assert!(
            taken.is_some_and(|taken| taken < TASKS),
            "{taken:?} of {TASKS} tasks were taken"
        );
    }

    /// The state comes back every time, also when a worker lets go last. That needs [`FanOut`] to
    /// drop its state before its sender.
    #[test]
    fn a_fan_out_gives_its_state_back_every_time() {
        let pool = test_spawn(4);
        for round in 0..2_000 {
            let work = |(): &(), _: Range<usize>| {
                let start = Instant::now();
                while start.elapsed() < Duration::from_micros(2) {
                    hint::spin_loop();
                }
            };
            let done = fan_out(&pool, (), 5 * TASK_ITEMS, work);
            assert!(done.is_some(), "round {round}");
        }
    }

    /// A task that panics on a worker leaves no result: the fan-out ends with none.
    #[test]
    fn a_fan_out_that_loses_a_task_gives_nothing() {
        let spawn: Spawn = Arc::new(|task| {
            _ = catch_unwind(AssertUnwindSafe(task));
        });
        let lost = fan_out(&spawn, (), 33, |(), range| assert_ne!(range.start, 0));
        assert!(lost.is_none());
    }

    /// Two jobs on one worker take turns: after each step a job goes to the back of the pool's queue. A
    /// step that returns `false` is its job's last, and the pool lets go of the job.
    #[test]
    fn jobs_take_turns_until_their_last_step() {
        let builder = Builder::new(SIZING, Arc::new(LocalHost::default()));
        builder.start(1);
        // The worker waits until both jobs are on the queue.
        let both_queued = Arc::new(Mutex::new(()));
        let not_yet = both_queued.lock();
        let worker = Arc::clone(&both_queued);
        builder.spawn(move || drop(worker.lock()));
        let (sender, receiver) = channel();
        for (job, mut steps_left) in [("first", 3), ("second", 2)] {
            let sender = sender.clone();
            builder.run_steps(move || {
                steps_left -= 1;
                sender.send(job).is_ok() && steps_left > 0
            });
        }
        drop(sender);
        drop(not_yet);
        let next_step = || receiver.recv_timeout(Duration::from_secs(10)).ok();
        // One more than there are, so that a job that never ends does not hold the test.
        let steps: Vec<_> = iter::from_fn(next_step).take(6).collect();
        assert_eq!(steps, ["first", "second", "first", "second", "first"]);
        let nobody_sends = Err(TryRecvError::Disconnected);
        assert_eq!(receiver.try_recv(), nobody_sends, "a job is still held");
    }

    /// A test's batch up to the builder's floor is fixed; above it, the builder's own sizing
    /// capped at it, so its catch-up is limited as a build's own is.
    #[test]
    fn a_test_sizing_above_the_floor_limits_its_catch_up() {
        let small = Sizing::test(25);
        assert_eq!((small.floor, small.cap), (25, 25));
        let large = Sizing::test(MAX_TEST_BATCH);
        assert_eq!(
            (large.floor, large.cap, large.catch_up_max),
            (SIZING.floor, MAX_TEST_BATCH, SIZING.catch_up_max)
        );
        assert_eq!(large.batch(0, MAX_TEST_BATCH), SIZING.floor);
    }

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
