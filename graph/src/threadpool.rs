//! Thread pool for parallel query execution.
//!
//! This module provides a global thread pool used to execute queries off
//! the Redis main thread. This prevents long-running queries from blocking
//! Redis command processing.
//!
//! ## Architecture
//!
//! ```text
//! Redis Main Thread                Thread Pool
//!       |                              |
//!   GRAPH.QUERY ───spawn()───>  [shared MPMC queue]
//!       |                       /     |        \
//!       |                  [Worker 1] [Worker 2] [Worker N]
//!   BlockedClient <──────────── result
//! ```
//!
//! ## Scheduling
//!
//! All workers consume from a single shared MPMC channel. Whichever worker
//! is idle picks up the next job, so a long-running job on one worker does
//! not block jobs queued behind it. This avoids the head-of-line blocking
//! that arose with per-worker SPSC queues + round-robin dispatch (e.g. a
//! write-queue drain held its assigned worker, blocking unrelated jobs that
//! happened to be dispatched to the same worker).
//!
//! ## Initialization
//!
//! The pool is stored in a global `OnceLock` and must be initialized once
//! via [`init_thread_pool`] before any calls to [`spawn`].
//!
//! ## Other instances
//!
//! [`ThreadPool`] is also a type of its own, for work that must not take a
//! query thread. An instance can name its workers ([`ThreadPool::named`]),
//! and can stop without waiting forever for a job that blocks
//! ([`ThreadPool::shutdown_within`]).

use std::{
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crossfire::{MRx, MTx, mpmc::List};
use parking_lot::{Mutex, RwLock};

use crate::thread_id::set_pool_thread;

/// A closure dispatched to a worker thread. `None` is a sentinel that asks
/// the receiving worker to exit its recv loop so it can be joined.
type Job = Option<Box<dyn FnOnce() + Send + 'static>>;

/// A pool of worker threads for executing jobs.
pub struct ThreadPool {
    /// Interior mutability only: the pool lives in a `&'static OnceLock`,
    /// so reaching the workers via `&self` from `shutdown` needs a lock
    /// to call `drain(..).join()`. Never touched by `spawn` — the hot
    /// path is lock-free.
    workers: Mutex<Vec<JoinHandle<()>>>,
    sender: MTx<List<Job>>,
    size: usize,
    /// Set, under the write lock, by the same step that queues the exit
    /// sentinels. [`Self::try_spawn`] checks it under the read lock, so a job is
    /// either queued ahead of the sentinels or handed back, never queued behind
    /// them where no worker will take it.
    closing: RwLock<bool>,
}

unsafe impl Sync for ThreadPool {}

impl ThreadPool {
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self::with_names(size, None)
    }

    /// [`Self::new`], its workers named `{name}-0`, `{name}-1`, ….
    #[must_use]
    pub fn named(
        size: usize,
        name: &str,
    ) -> Self {
        Self::with_names(size, Some(name))
    }

    fn with_names(
        size: usize,
        name: Option<&str>,
    ) -> Self {
        let mut workers = Vec::with_capacity(size);
        // Unlimited channel, bounded by admission: `spawn` runs on the Redis
        // main thread, which holds the GIL, so a send that could wait on a full
        // channel deadlocks against every running worker waiting for that same
        // GIL to escalate its write. Queries are counted instead by a
        // [`QueueSlot`], taken before dispatch, which is what bounds this queue.
        let (sender, receiver): (MTx<List<Job>>, MRx<List<Job>>) =
            crossfire::mpmc::unbounded_blocking();
        for i in 0..size {
            let rx = receiver.clone();
            let mut builder = thread::Builder::new();
            if let Some(name) = name {
                builder = builder.name(format!("{name}-{i}"));
            }
            let worker = builder.spawn(move || {
                set_pool_thread();
                while let Ok(job) = rx.recv() {
                    match job {
                        Some(j) => {
                            // Isolate panics: a single panicking job must not
                            // kill the worker thread. A dead worker would shrink
                            // the pool and, once all workers die, make `spawn`
                            // fail its dispatch on the Redis main thread —
                            // unwinding across the extern "C" boundary and
                            // aborting the whole server.
                            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(j)).is_err() {
                                eprintln!("thread pool: job panicked and was contained");
                            }
                        }
                        None => break,
                    }
                }
            });
            workers.push(worker.expect("spawn a pool worker"));
        }
        Self {
            workers: Mutex::new(workers),
            sender,
            size,
            closing: RwLock::new(false),
        }
    }

    pub fn spawn<F>(
        &self,
        job: F,
        _idx: Option<usize>,
    ) where
        F: FnOnce() + Send + 'static,
    {
        if self.sender.send(Some(Box::new(job))).is_err() {
            // The channel only disconnects once every worker has exited, i.e.
            // during pool shutdown. Drop the job and log rather than panicking:
            // on the Redis command path this runs on the main server thread,
            // where a panic would unwind across the extern "C" boundary and
            // abort the process.
            eprintln!("thread pool: dropping job, no workers available to dispatch to");
        }
    }
    /// [`Self::spawn`] that hands the job back instead of queueing it behind a shutdown.
    pub fn try_spawn<F>(
        &self,
        job: F,
        idx: Option<usize>,
    ) -> Result<(), F>
    where
        F: FnOnce() + Send + 'static,
    {
        let closing = self.closing.read();
        if *closing {
            return Err(job);
        }
        self.spawn(job, idx);
        Ok(())
    }

    /// Stop [`Self::try_spawn`] accepting jobs and queue one exit sentinel per worker.
    fn close(&self) {
        let mut closing = self.closing.write();
        *closing = true;
        for _ in 0..self.size {
            let _ = self.sender.send(None);
        }
    }

    /// Drain queued work, signal every worker to exit, and join them.
    ///
    /// Joining matters under sanitizers: pthread TLS destructors only fire
    /// on a clean thread exit (`pthread_exit`/return from the start
    /// routine), not when the process is torn down via `exit(2)`. Without
    /// the join, LSan reports every per-thread allocation as leaked.
    pub fn shutdown(&self) {
        self.close();
        let mut workers = self.workers.lock();
        for worker in workers.drain(..) {
            let _ = worker.join();
        }
    }

    /// [`Self::shutdown`], waiting at most `timeout` for the workers: one still running a job by
    /// then is left behind, to exit when its job returns. For jobs that may block on what the
    /// caller holds. Whether every worker exited in time.
    ///
    /// A worker left behind is kept, not detached, so a later call waits for it again and reports
    /// it until it has exited.
    pub fn shutdown_within(
        &self,
        timeout: Duration,
    ) -> bool {
        self.close();
        let deadline = Instant::now() + timeout;
        let mut workers = self.workers.lock();
        while Instant::now() < deadline && !workers.iter().all(JoinHandle::is_finished) {
            thread::sleep(Duration::from_millis(1));
        }
        let (exited, running): (Vec<_>, Vec<_>) =
            workers.drain(..).partition(JoinHandle::is_finished);
        for worker in exited {
            let _ = worker.join();
        }
        *workers = running;
        workers.is_empty()
    }
}

static GLOBAL_THREAD_POOL: OnceLock<ThreadPool> = OnceLock::new();

pub fn spawn<F>(
    job: F,
    idx: Option<usize>,
) where
    F: FnOnce() + Send + 'static,
{
    GLOBAL_THREAD_POOL
        .get()
        .expect("Thread pool not initialized")
        .spawn(job, idx);
}

/// [`spawn`] for a caller that may run with no pool (before init, e.g. in unit tests).
///
/// The job comes back as `Err` instead of panicking, for the caller to run or drop itself: when
/// there is no pool, and once [`shutdown`] has begun, since a job queued behind its exit
/// sentinels would never be taken. A job accepted before that is queued ahead of them and runs.
pub fn try_spawn<F>(
    job: F,
    idx: Option<usize>,
) -> Result<(), F>
where
    F: FnOnce() + Send + 'static,
{
    match GLOBAL_THREAD_POOL.get() {
        Some(pool) => pool.try_spawn(job, idx),
        None => Err(job),
    }
}

/// Initialize the global thread pool with a specific size.
/// Must be called before any `spawn` calls. Returns `Ok(())` if the pool
/// was successfully initialized, or `Err(())` if it was already initialized.
#[allow(clippy::result_unit_err)]
pub fn init_thread_pool(size: usize) -> Result<(), ()> {
    GLOBAL_THREAD_POOL
        .set(ThreadPool::new(size))
        .map_err(|_| ())
}

/// Drain pending work, signal every worker to exit, and join them.
/// No-op if the pool was never initialized. Intended for module shutdown
/// under sanitizers so per-worker TLS destructors fire.
pub fn shutdown() {
    if let Some(pool) = GLOBAL_THREAD_POOL.get() {
        pool.shutdown();
    }
}

/// Queries admitted but not yet picked up for execution — waiting in the pool
/// queue, or (for a write) anywhere until the graph's write drainer dequeues it.
static QUEUED_QUERIES: AtomicU64 = AtomicU64::new(0);

/// One admitted, still-queued query's share of [`QUEUED_QUERIES`].
///
/// Taken on the Redis main thread before the query is dispatched, carried with
/// it (inside the pool job, then inside the graph's write message), and dropped
/// once a worker or the write drainer starts executing it. Dropping is the only
/// release, so every path that discards a queued query — a failed send, a pool
/// shutting down, a graph freed with writes still queued, a panicking job —
/// gives its slot back exactly once.
#[must_use]
pub struct QueueSlot {
    counter: &'static AtomicU64,
}

impl QueueSlot {
    /// Admit one more query unless `max` are already queued. Never waits.
    ///
    /// `max` is `MAX_QUEUED_QUERIES` as configured, so the count is a `u64` too
    /// and the two compare without a conversion.
    #[must_use]
    pub fn try_acquire(max: u64) -> Option<Self> {
        Self::try_acquire_in(&QUEUED_QUERIES, max)
    }

    fn try_acquire_in(
        counter: &'static AtomicU64,
        max: u64,
    ) -> Option<Self> {
        let mut n = counter.load(Ordering::Acquire);
        while n < max {
            match counter.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Self { counter }),
                Err(seen) => n = seen,
            }
        }
        None
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        let prev = self.counter.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "queued-query counter released below zero");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_id::is_pool_thread;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;

    /// A bounded shutdown returns on time with a worker blocked in a job, and reports it. It keeps
    /// the worker: a repeat call reports it again while its job runs, and joins it once the job
    /// returns.
    #[test]
    fn shutdown_within_leaves_a_blocked_job_behind() {
        let pool = Arc::new(ThreadPool::new(1));
        let (release, blocked) = mpsc::channel::<()>();
        let (started, has_started) = mpsc::channel();
        pool.spawn(
            move || {
                started.send(()).unwrap();
                let _ = blocked.recv();
            },
            None,
        );
        has_started.recv().unwrap();
        let (done, shutdown) = mpsc::channel();
        let stopping = Arc::clone(&pool);
        thread::spawn(move || {
            done.send(stopping.shutdown_within(Duration::from_millis(50)))
                .unwrap();
        });
        let exited = shutdown.recv_timeout(Duration::from_secs(2));
        let again = pool.shutdown_within(Duration::from_millis(20));
        drop(release);
        assert_eq!(
            exited,
            Ok(false),
            "returned in time, the blocked worker left behind"
        );
        assert!(!again, "a repeat call still reports the blocked worker");
        assert!(
            pool.shutdown_within(Duration::from_secs(2)),
            "joined once its job returned"
        );
    }

    /// A named pool's workers carry the name, numbered from 0.
    #[test]
    fn named_workers_carry_the_name() {
        let pool = ThreadPool::named(1, "named-pool");
        let (tx, rx) = mpsc::channel();
        pool.spawn(
            move || {
                tx.send(thread::current().name().map(str::to_owned))
                    .unwrap();
            },
            None,
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)),
            Ok(Some("named-pool-0".to_owned()))
        );
        assert!(pool.shutdown_within(Duration::from_secs(2)));
    }

    /// A worker knows it is one; the thread that made the pool does not.
    #[test]
    fn workers_know_they_are_workers() {
        let pool = ThreadPool::new(1);
        let (tx, rx) = mpsc::channel();
        pool.spawn(move || tx.send(is_pool_thread()).unwrap(), None);
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(true));
        assert!(!is_pool_thread());
        assert!(pool.shutdown_within(Duration::from_secs(2)));
    }

    #[test]
    fn queue_slot_bounds_and_releases() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let slots: Vec<_> = (0..3)
            .map(|_| QueueSlot::try_acquire_in(&COUNTER, 3).expect("under the limit"))
            .collect();
        assert_eq!(COUNTER.load(Ordering::Acquire), 3);
        assert!(QueueSlot::try_acquire_in(&COUNTER, 3).is_none());
        // A rejected admission takes nothing.
        assert_eq!(COUNTER.load(Ordering::Acquire), 3);
        // Lowering the limit below the queued count rejects; raising admits.
        assert!(QueueSlot::try_acquire_in(&COUNTER, 1).is_none());
        let extra = QueueSlot::try_acquire_in(&COUNTER, 4).expect("raised limit");
        drop(extra);
        drop(slots);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
        assert!(QueueSlot::try_acquire_in(&COUNTER, 1).is_some());
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    /// A job a worker sends while shutdown is draining is queued behind the exit
    /// sentinels, where no worker will ever take it. `try_spawn` must hand it back
    /// so the caller runs or drops it, rather than accept it and lose it.
    #[test]
    fn try_spawn_during_shutdown_hands_the_job_back() {
        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let pool = Arc::new(ThreadPool::new(2));
        let finalized = Arc::new(AtomicUsize::new(0));
        let (started, has_started) = mpsc::channel();
        let (result, got) = mpsc::channel();
        let sender = Arc::clone(&pool);
        let tracked = Tracked(Arc::clone(&finalized));
        pool.spawn(
            move || {
                started.send(()).unwrap();
                // Submit only once shutdown has begun. `close` sets the flag and queues the
                // exit sentinels under one write lock, so a set flag means they are queued.
                let deadline = Instant::now() + Duration::from_secs(10);
                while !*sender.closing.read() {
                    assert!(Instant::now() < deadline, "shutdown never began");
                    thread::sleep(Duration::from_millis(1));
                }
                let job = move || drop(tracked);
                result.send(sender.try_spawn(job, None).err()).unwrap();
            },
            None,
        );
        has_started.recv().unwrap();
        pool.shutdown();
        let returned = got.recv().unwrap();
        assert!(
            returned.is_some(),
            "try_spawn accepted a job after shutdown began"
        );
        // The job came back unrun: it is the caller's, and dropping it finalizes it.
        assert_eq!(finalized.load(Ordering::SeqCst), 0);
        drop(returned);
        assert_eq!(finalized.load(Ordering::SeqCst), 1);
    }
}
