//! Counters of how MVCC writes and native index builds went, process-wide, for
//! `GRAPH.DEBUG MVCC_STATS`.
//!
//! A concurrency test can only trust a run that reached the interleavings it is about: a write
//! that published beside the readers, one refused at its publish and run again, a build batch that
//! caught up on writers' changes, a read that scanned an index still being built. Timing decides
//! whether a run reaches them, and their results look the same as a run that did not, so each
//! outcome is counted where it happens and the test asks for the counts. One relaxed atomic add
//! per outcome; nothing reads them but that command. In every build: 128 bytes for the process,
//! nothing per graph or entity, and about 0.5% of write throughput measured.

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
    /// An indexer batch swapped its index into a version another index's batch or job published.
    BatchSwap,
    /// An indexer batch caught up on writers' changes, or a fold's, by taking them into its own copy of
    /// the index.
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
    /// A published version carried index DDL: its node or edge index map is not the one of the
    /// version it replaced. Counted once for each of the two maps that changed, not per
    /// statement, and for DDL of any index kind.
    IndexDdlPublish,
    /// A published version's new or rebuilt Fulltext or Vector index started its first
    /// population, which only the publish may start.
    IndexPopulationStarted,
    /// A population batch found its index replaced or dropped since the population began, and
    /// stopped: the version that did it starts its own.
    IndexPopulationStale,
    /// A RediSearch spec lost its last holder, which freed it: the spec of a dropped, rebuilt or
    /// rolled-back index.
    IndexSpecRetired,
    /// A fold put the graphs that commits added to a vector index into its open one, P.
    #[cfg(feature = "vector-index")]
    VectorFold,
    /// A vector index's P was sealed: it takes no more graphs, and waits for its merge.
    #[cfg(feature = "vector-index")]
    VectorSeal,
    /// A merge made a new main of a vector index's main and its oldest sealed P.
    #[cfg(feature = "vector-index")]
    VectorMerge,
    /// A write waited, as a vector index it had just written to was too far ahead of its merges. Counted
    /// as the wait begins.
    #[cfg(feature = "vector-index")]
    VectorWriteWait,
}

/// How many events there are.
const EVENTS: usize = 20 + VECTOR_EVENTS;
#[cfg(feature = "vector-index")]
const VECTOR_EVENTS: usize = 4;
#[cfg(not(feature = "vector-index"))]
const VECTOR_EVENTS: usize = 0;

impl Event {
    /// Every event, in the order `GRAPH.DEBUG MVCC_STATS` lists them.
    pub const ALL: [Self; EVENTS] = [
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
        Self::IndexDdlPublish,
        Self::IndexPopulationStarted,
        Self::IndexPopulationStale,
        Self::IndexSpecRetired,
        #[cfg(feature = "vector-index")]
        Self::VectorFold,
        #[cfg(feature = "vector-index")]
        Self::VectorSeal,
        #[cfg(feature = "vector-index")]
        Self::VectorMerge,
        #[cfg(feature = "vector-index")]
        Self::VectorWriteWait,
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
            Self::IndexDdlPublish => "index_ddl_publish",
            Self::IndexPopulationStarted => "index_population_started",
            Self::IndexPopulationStale => "index_population_stale",
            Self::IndexSpecRetired => "index_spec_retired",
            #[cfg(feature = "vector-index")]
            Self::VectorFold => "vector_fold",
            #[cfg(feature = "vector-index")]
            Self::VectorSeal => "vector_seal",
            #[cfg(feature = "vector-index")]
            Self::VectorMerge => "vector_merge_publish",
            #[cfg(feature = "vector-index")]
            Self::VectorWriteWait => "vector_write_wait",
        }
    }
}

static COUNTS: [AtomicU64; Event::ALL.len()] = [const { AtomicU64::new(0) }; Event::ALL.len()];

/// Count one `event`.
pub fn record(event: Event) {
    COUNTS[event as usize].fetch_add(1, Ordering::Relaxed);
}

/// Every event's count, in [`Event::ALL`] order.
#[must_use]
pub fn snapshot() -> Vec<(&'static str, u64)> {
    Event::ALL
        .iter()
        .map(|&event| (event.name(), COUNTS[event as usize].load(Ordering::Relaxed)))
        .collect()
}

/// Set every count back to zero.
pub fn reset() {
    for count in &COUNTS {
        count.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_event_is_listed_once_at_its_own_place() {
        for (i, event) in Event::ALL.iter().enumerate() {
            assert_eq!(*event as usize, i, "{event:?}");
        }
    }
}
