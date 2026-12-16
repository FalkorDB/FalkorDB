//! SPIKE P31: document frequencies that settle after deletes.
//!
//! A segment's frequencies count the documents it was built from, so a document deleted later
//! stays in them until a merge drops it. Here each container of a version also has the deletes
//! already taken off ([`Settled`]): the set of those deletes, and by the segment's own term
//! ordinals how many of them hold each term. A frequency is the segment's less that count.
//!
//! - **The writer** does nothing for this: the delete set it marks is the list of work, and what is
//!   not settled is that set less [`Settled::through`]. There is no queue to fill up.
//! - **Off the writer** the terms of a deleted document are read from the segment, which stores
//!   them by document as term ordinals ([`Segment::for_each_document_ordinal`]), into a copy of the
//!   counts that shares what it does not change.
//! - **Published** with the segment of a sealed head, or alone by a timer when deletes have waited
//!   for the interval ([`spike_settle_interval`]). One settling is under way at a time, so each
//!   starts from the counts the one before it published.
//! - **A merge** that is published between the two takes the containers away. Its output has no
//!   settled deletes, and those made since the merge began are unsettled in it. The settling that
//!   found a container gone is not complete, and another follows at once.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::segment::Segment;
use super::term_table::IdTrie;
use super::DeleteSet;
use super::maintenance::ContainerId;

static SETTLE_COUNTS: AtomicBool = AtomicBool::new(false);
static INTERVAL_MICROSECONDS: AtomicU64 = AtomicU64::new(5_000_000);
static FREQUENCIES_WHEN_NEEDED: AtomicBool = AtomicBool::new(false);

pub fn spike_set_settle_counts(on: bool) {
    SETTLE_COUNTS.store(on, Ordering::Relaxed);
}

pub fn spike_settle_counts() -> bool {
    SETTLE_COUNTS.load(Ordering::Relaxed)
}

/// How long a delete may wait before its counts are published without a seal.
pub fn spike_set_settle_interval(interval: Duration) {
    INTERVAL_MICROSECONDS.store(interval.as_micros() as u64, Ordering::Relaxed);
}

pub fn spike_settle_interval() -> Duration {
    Duration::from_micros(INTERVAL_MICROSECONDS.load(Ordering::Relaxed))
}

/// A query that gives no scores does not add up its keys' frequencies: each place puts the keys
/// in order by what it holds of them itself.
pub fn spike_set_frequencies_when_needed(on: bool) {
    FREQUENCIES_WHEN_NEEDED.store(on, Ordering::Relaxed);
}

static RESERVE_RESULTS: AtomicBool = AtomicBool::new(false);

/// A term or union read to its end makes room for all its hits at once, from the keys'
/// frequencies, instead of growing the result as it goes.
pub fn spike_set_reserve_results(on: bool) {
    RESERVE_RESULTS.store(on, Ordering::Relaxed);
}

pub fn spike_reserve_results() -> bool {
    RESERVE_RESULTS.load(Ordering::Relaxed)
}

pub fn spike_frequencies_when_needed() -> bool {
    FREQUENCIES_WHEN_NEEDED.load(Ordering::Relaxed)
}

/// Checks only: wait this long between working corrections out and publishing them, so merges
/// overtake them.
pub static PUBLISH_DELAY_MICROSECONDS: AtomicU64 = AtomicU64::new(0);

/// Checks only, a deliberate mistake each: 1, settled deletes are not remembered, so the next
/// settling takes them off again; 2, a merge passes the deletes made while it ran on as settled;
/// 3, every version reads the newest counts; 4, the timer never publishes.
pub static P31_BREAK: AtomicU8 = AtomicU8::new(0);

pub fn broken(fault: u8) -> bool {
    P31_BREAK.load(Ordering::Relaxed) == fault
}

/// For the third mistake: the newest counts of every container.
static NEWEST: Mutex<Option<HashMap<ContainerId, Arc<Settled>>>> = Mutex::new(None);

/// The deletes of one sealed container that its frequencies no longer count.
#[derive(Clone, Default)]
pub struct Settled {
    pub through: DeleteSet,
    /// By the segment's term ordinal: how many documents of `through` hold the term.
    counts: IdTrie<u32, 32>,
}

impl Settled {
    pub fn count(
        &self,
        ordinal: usize,
    ) -> u32 {
        *self.counts.get(ordinal)
    }

    /// The second mistake: `through` marked settled with nothing counted.
    pub fn without_counts(through: DeleteSet) -> Self {
        Self {
            through,
            ..Self::default()
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.counts.heap_bytes() + self.through.heap_bytes()
    }
}

/// The settled count of term `ordinal` in `container`.
pub fn settled_count(
    container: ContainerId,
    settled: Option<&Arc<Settled>>,
    ordinal: usize,
) -> u32 {
    if broken(3)
        && let Some(newest) = NEWEST.lock().unwrap().as_ref().and_then(|newest| newest.get(&container).cloned())
    {
        return newest.count(ordinal);
    }
    settled.map_or(0, |settled| settled.count(ordinal))
}

/// How many of `deleted` are not in `settled`.
pub fn unsettled(
    deleted: &DeleteSet,
    settled: Option<&Arc<Settled>>,
) -> u64 {
    deleted.len() - settled.map_or(0, |settled| settled.through.len())
}

/// `settled` with the rest of `deleted` taken in; `None` when there is nothing to take.
pub fn settle(
    container: ContainerId,
    segment: &Segment,
    deleted: &DeleteSet,
    settled: Option<&Arc<Settled>>,
) -> Option<Arc<Settled>> {
    let mut next = settled.map_or_else(Settled::default, |settled| (**settled).clone());
    let added = deleted.added_since(&next.through);
    if added.is_empty() {
        return None;
    }
    let mut terms = 0u64;
    for &slot in &added {
        segment.for_each_document_ordinal(slot, |ordinal| {
            *next.counts.get_mut(ordinal) += 1;
            terms += 1;
        });
    }
    if !broken(1) {
        next.through = deleted.clone();
    }
    COUNTERS.documents.fetch_add(added.len() as u64, Ordering::Relaxed);
    COUNTERS.terms.fetch_add(terms, Ordering::Relaxed);
    let next = Arc::new(next);
    if broken(3) {
        NEWEST.lock().unwrap().get_or_insert_default().insert(container, next.clone());
    }
    Some(next)
}

/// Forget what an earlier store left for the third mistake.
pub fn forget_newest() {
    *NEWEST.lock().unwrap() = None;
}

/// Corrections for the containers of one published version.
pub struct Settling {
    pub corrections: Vec<(ContainerId, Arc<Settled>)>,
    /// The writer's commits the corrections cover.
    pub commit_sequence: u64,
    pub started: Instant,
}

/// One publish of corrections.
#[derive(Clone, Copy)]
pub struct Publish {
    pub at: Instant,
    /// Every delete of the writer's commits up to this one is settled; `None` when a merge took a
    /// container away meanwhile.
    pub through: Option<u64>,
    pub with_seal: bool,
}

#[derive(Default)]
pub struct Counters {
    /// Deleted documents taken off, and the terms they held.
    pub documents: AtomicU64,
    pub terms: AtomicU64,
    pub nanoseconds: AtomicU64,
    pub longest_nanoseconds: AtomicU64,
    /// Publishes that installed a segment too, and those the timer or an overtaken one added.
    pub with_seals: AtomicU64,
    pub alone: AtomicU64,
    /// Corrections whose container a merge had taken away.
    pub overtaken: AtomicU64,
}

pub static COUNTERS: Counters = Counters {
    documents: AtomicU64::new(0),
    terms: AtomicU64::new(0),
    nanoseconds: AtomicU64::new(0),
    longest_nanoseconds: AtomicU64::new(0),
    with_seals: AtomicU64::new(0),
    alone: AtomicU64::new(0),
    overtaken: AtomicU64::new(0),
};

impl Counters {
    pub fn take(&self) -> String {
        let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
        let (documents, terms, nanoseconds) = (take(&self.documents), take(&self.terms), take(&self.nanoseconds));
        let per = |of: u64| nanoseconds as f64 / of.max(1) as f64;
        format!(
            "{documents} deletes settled, {terms} terms, {:.1} ms in all, {:.2} us a delete, longest settling {:.2} ms; {} publishes with a seal, {} alone, {} corrections overtaken by a merge",
            nanoseconds as f64 / 1e6,
            per(documents) / 1e3,
            take(&self.longest_nanoseconds) as f64 / 1e6,
            take(&self.with_seals),
            take(&self.alone),
            take(&self.overtaken),
        )
    }
}

/// When the timer is due: deletes are waiting, and have for the whole interval.
#[derive(Default)]
pub struct Waiting {
    since: Option<Instant>,
}

impl Waiting {
    /// `last` is when the newest complete settling read its version: what waits now came later.
    pub fn due(
        &mut self,
        waiting: bool,
        last: Option<Instant>,
        interval: Duration,
    ) -> bool {
        if !waiting {
            self.since = None;
            return false;
        }
        let seen = *self.since.get_or_insert_with(Instant::now);
        let since = last.map_or(seen, |last| last.max(seen));
        self.since = Some(since);
        since.elapsed() >= interval
    }
}
