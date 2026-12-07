//! Counters of how MVCC writes and native index builds went, process-wide, for
//! `GRAPH.DEBUG MVCC_STATS`.
//!
//! A concurrency test can only trust a run that reached the interleavings it is about: a write
//! that published beside the readers, one refused at its publish and run again, a build batch that
//! caught up on writers' changes, a read that scanned an index still being built. Timing decides
//! whether a run reaches them, and their results look the same as a run that did not, so each
//! outcome is counted where it happens and the test asks for the counts. One relaxed atomic add
//! per outcome; nothing reads them but that command.
//!
//! Only with the `test_hooks` feature, which only test builds turn on. Without it [`record`]
//! is an empty inline function, so a shipped build counts nothing and has no command to ask.

#[cfg(feature = "test_hooks")]
use std::sync::atomic::{AtomicU64, Ordering};

/// One counted outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A write's first run lost its version to another writer and ran again.
    StaleRerun,
    /// A write ran again as a writer for the whole query after losing too many runs.
    StaleRerunAsWriter,
    /// A write took the per-graph write lock (the path Fulltext and Vector graphs keep).
    LockedEscalation,
    /// A write became a concurrent writer: it builds beside the readers.
    ConcurrentWriter,
    /// A concurrent writer published its version.
    ConcurrentPublish,
    /// A concurrent writer's version was refused at its publish, so it runs again.
    ConcurrentPublishRefused,
    /// An indexer batch published with nothing committed since it read.
    BatchSame,
    /// An indexer batch swapped its column into a version another column's batch published.
    BatchSwap,
    /// An indexer batch caught up on writers' changes by refreshing what they changed.
    BatchCatchUpRefresh,
    /// An indexer batch caught up on writers' changes by inserting itself into theirs.
    BatchCatchUpInsert,
    /// An indexer batch's index was dropped or created again while it read.
    BatchGone,
    /// Another batch on the same index published first.
    BatchAnotherBatch,
    /// An indexer batch had more to catch up on than its limit, and its job halved its size.
    BatchTooLarge,
    /// An indexer batch's version was refused, which only a bug does; its build stopped.
    BatchFailed,
    /// A plan made on a `Ready` column ran on a version where it is building again, so its index
    /// scan scanned with the column's filter instead. Plans are optimized again on the version
    /// they run on, so a read meets this only through a write whose plan and fork differ.
    BuildingIndexScan,
    /// A query was planned with no index scan on a native column, because the column was still
    /// being built: a read or write that ran beside a build, answered by a scan.
    BuildingIndexPlan,
}

#[cfg(feature = "test_hooks")]
impl Event {
    /// Every event, in the order `GRAPH.DEBUG MVCC_STATS` lists them.
    pub const ALL: [Self; 16] = [
        Self::StaleRerun,
        Self::StaleRerunAsWriter,
        Self::LockedEscalation,
        Self::ConcurrentWriter,
        Self::ConcurrentPublish,
        Self::ConcurrentPublishRefused,
        Self::BatchSame,
        Self::BatchSwap,
        Self::BatchCatchUpRefresh,
        Self::BatchCatchUpInsert,
        Self::BatchGone,
        Self::BatchAnotherBatch,
        Self::BatchTooLarge,
        Self::BatchFailed,
        Self::BuildingIndexScan,
        Self::BuildingIndexPlan,
    ];

    /// The name `GRAPH.DEBUG MVCC_STATS` reports it under.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::StaleRerun => "stale_rerun",
            Self::StaleRerunAsWriter => "stale_rerun_as_writer",
            Self::LockedEscalation => "locked_escalation",
            Self::ConcurrentWriter => "concurrent_writer",
            Self::ConcurrentPublish => "concurrent_publish",
            Self::ConcurrentPublishRefused => "concurrent_publish_refused",
            Self::BatchSame => "batch_same",
            Self::BatchSwap => "batch_swap",
            Self::BatchCatchUpRefresh => "batch_catch_up_refresh",
            Self::BatchCatchUpInsert => "batch_catch_up_insert",
            Self::BatchGone => "batch_gone",
            Self::BatchAnotherBatch => "batch_another_batch",
            Self::BatchTooLarge => "batch_too_large",
            Self::BatchFailed => "batch_failed",
            Self::BuildingIndexScan => "building_index_scan",
            Self::BuildingIndexPlan => "building_index_plan",
        }
    }
}

#[cfg(feature = "test_hooks")]
static COUNTS: [AtomicU64; Event::ALL.len()] = [const { AtomicU64::new(0) }; Event::ALL.len()];

/// Count one `event`.
#[cfg(feature = "test_hooks")]
pub fn record(event: Event) {
    COUNTS[event as usize].fetch_add(1, Ordering::Relaxed);
}

/// Count nothing: a build without `test_hooks` keeps no counts.
#[cfg(not(feature = "test_hooks"))]
#[inline(always)]
pub const fn record(_event: Event) {}

/// Every event's count, in [`Event::ALL`] order.
#[cfg(feature = "test_hooks")]
#[must_use]
pub fn snapshot() -> Vec<(&'static str, u64)> {
    Event::ALL
        .iter()
        .map(|&event| (event.name(), COUNTS[event as usize].load(Ordering::Relaxed)))
        .collect()
}

/// Set every count back to zero.
#[cfg(feature = "test_hooks")]
pub fn reset() {
    for count in &COUNTS {
        count.store(0, Ordering::Relaxed);
    }
}

#[cfg(all(test, feature = "test_hooks"))]
mod tests {
    use super::*;

    #[test]
    fn every_event_is_listed_once_at_its_own_place() {
        for (i, event) in Event::ALL.iter().enumerate() {
            assert_eq!(*event as usize, i, "{event:?}");
        }
    }
}
