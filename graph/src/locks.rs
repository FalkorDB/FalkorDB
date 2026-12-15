//! The one thing this crate needs from its host's locks.
//!
//! Everything else — which graph is locked, when the locks are taken and released,
//! what they even are — is the host's business. Under Redis they are the module GIL
//! and a per-graph `RwLock`; nothing here knows that.
//!
//! ## Ordering rule
//!
//! **global lock → per-graph lock → indexer lock.** One direction, always. A
//! background task that took the indexer lock and then reached for the host's global
//! lock deadlocked the server for six hours (issue #726). That inversion is now
//! unrepresentable here: this crate cannot take the global lock at all, so code that
//! holds the indexer lock has nothing to invert against. Host FFI that *does* need
//! the global lock (RediSearch index *creation*, which registers a timer) documents
//! it as a precondition and relies on the caller having escalated. Index teardown
//! needs no global lock (`SpecHandle::drop`).
//!
//! ## Two-phase locking (mirrors C's `QueryCtx_AcquireWriteLock`)
//!
//! A write query cannot know up front that it will write, so it starts as a
//! *reader* — per-graph read lock only, concurrent with other readers through its
//! match phase — and **escalates** on its first mutation: release read, take the
//! global lock, take the per-graph write lock, in that order. Taking the global lock
//! while still holding the read lock is the #726 AB-BA against a main-thread command
//! holding the GIL and waiting for the write lock.
//!
//! Escalation is **idempotent** and **sticky**: once a writer, a query stays one
//! until it ends. Once it holds the exclusive lock, it holds it to the end, so
//! everything after that — including reads of the shared, non-MVCC index — sees an
//! exclusively locked graph. A write with no shared work may never take it (below).
//!
//! ## Writing beside the readers
//!
//! A write builds into its own version, which no reader sees until it is published, so
//! the exclusive lock is only needed for what is *not* versioned: RediSearch's
//! Fulltext and Vector indexes, which a `Commit` changes in place. The plan says, at each
//! escalation, whether this one has any of that to publish (`shared`). When it has none,
//! the host may let the write go on beside the readers and take its global lock only to
//! publish the version; a later escalation that does have shared work still takes the
//! exclusive lock then, and finds out whether its version is still current.
//!
//! ## Publishing
//!
//! **global lock → publish.** [`MvccGraph`](crate::graph::mvcc_graph::MvccGraph)'s commits take
//! `&self` and are only made while the global lock is held, so the global lock serializes every
//! publish; a commit also publishes by compare-and-swap, so one that slipped past it is refused.

use crate::graph::graph::Graph;

/// The one thing a query plan can ask its host to do: become a writer.
///
/// Implemented by whatever value the host uses to hold a query's locks, and handed
/// to [`Runtime::new`](crate::runtime::runtime::Runtime::new); operators reach it
/// through [`Runtime::upgrade_to_write`](crate::runtime::runtime::Runtime::upgrade_to_write).
/// No `Send`/`Sync`: a query's locks belong to one thread and are never shared.
pub trait WriteEscalation {
    /// Escalate this query to writer mode, acquiring the global lock and the
    /// per-graph write lock in the host's required order.
    ///
    /// Must be **idempotent**: a no-op when the query already holds the write lock,
    /// or when it is already writing beside the readers and `shared` is `false`; a
    /// `shared` call from beside the readers takes the write lock. `Err` means the
    /// escalation could not be honoured (e.g. the graph was deleted while no
    /// per-graph lock was held), and the caller must abort instead of mutating.
    ///
    /// `fork` is the version the query builds into, for the host to check
    /// against the published graph (and bring onto what was published since)
    /// once it holds the write lock.
    ///
    /// `shared` says whether the caller is about to change state outside `fork`
    /// (RediSearch documents, index DDL). When it is `false`, the host may leave the
    /// query beside the readers ([`crate::locks`]) instead of taking the write lock;
    /// when it is `true`, the host takes the write lock, whatever it did before.
    fn upgrade_to_write(
        &self,
        fork: &mut Graph,
        shared: bool,
    ) -> Result<(), String>;
}
