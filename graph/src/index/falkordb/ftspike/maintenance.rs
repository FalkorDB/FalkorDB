//! SPIKE P1 (throwaway, never merged): the half of the storage design S1 left out. Off-lock
//! seal, off-lock merge, the maintenance commit, writer rebase, readers on old versions.
//!
//! The shape:
//!
//! * A [`Version`] is one immutable index version: the term table, the document table, the
//!   active [`Head`], and a list of [`Container`]s. A container is either a *frozen* head
//!   (waiting for its seal job) or a *sealed* segment; each has its own delete set.
//! * Every head has a container id from birth, and the document table stores that id as the
//!   document's home. Freezing a head is therefore O(1), and sealing it keeps the id: the seal's
//!   maintenance commit swaps the representation and touches nothing else.
//! * A [`Store`] publishes versions. Readers load the published `Arc` and never lock. One writer
//!   at a time forks the published version ([`Store::begin`]), changes its fork, and commits.
//!   The commit lock is held only to publish.
//! * Maintenance work is a [`MaintenanceJob`] taken under the commit lock, run with no lock at
//!   all, and published by [`Store::commit_maintenance`] as a [`MaintenanceResult`].
//! * A maintenance result is a function of the version it is applied to
//!   ([`Version::apply_maintenance`]): the store applies it to the published version, and a
//!   writer that forked before it applies the very same result to its own fork at commit. That
//!   is the whole of the rebase.

use std::collections::{BTreeMap, HashSet};
use super::Term;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;

use super::settling::{self, Settled, Settling, spike_settle_counts};
use super::shared_head::{self, KeyPlace, KeyPlaces, SharedHead, spike_shared_head};
use super::term_table::{self, NO_TERM, HEAD_BY_ID, IdTrie, LIGHT_PRIVATE_HEADS};
use super::backends::{PH_LOOKUP, 
    Backend, DocsOps, FwdOps, PH_DELETE, PH_DOCS, PH_FORWARD, PH_POST_INSERT, PH_POST_REMOVE,
    PH_FORK, PH_PUBLISH, PH_RETIRE, PH_TERMS_DEC, PH_TERMS_INC, PostOps, TermsOps, prof_since,
};
use super::segment::{DROPPED, NO_ENTITY, Row, Segment};
use super::{
    DEFERRED_EXACT, DEFERRED_STALE, DeleteSet, DfArray, Doc, TermDictionary, retire, retire_if, spike_deferred_deletes,
    spike_slots,
};

pub type ContainerId = u32;

/// How a merge tells the document table that its documents moved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HomeUpdate {
    /// Rewrite the home of every surviving document, under the commit lock: O(merged documents).
    RewriteDocumentTable,
    /// Leave the document table alone and record `input id -> output id` in the version:
    /// O(retired ids). The table then holds ids of containers that no longer exist.
    Alias,
}

/// How a writer's commit gets on top of the maintenance commits published since it forked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RebaseStrategy {
    /// Apply the missed maintenance results to the writer's fork: O(what maintenance moved),
    /// whatever the writer did.
    ApplyResults,
    /// Drop the fork, take the published version and apply the writer's changes again:
    /// O(what the writer changed), whatever maintenance did. This is the shape of the engine's
    /// existing `VersionedIndex::writer_rebase`.
    ReplayChanges,
}

/// P7: keep document-frequency changes in the head that made them (as the buffered tree does)
/// instead of writing every one into the version-wide term table. The table then moves only when
/// a head is sealed, which folds the head's changes in off the commit lock.
static DELTA_TERMS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn spike_set_delta_terms(on: bool) {
    DELTA_TERMS.store(on, Ordering::Relaxed);
}

pub fn spike_delta_terms() -> bool {
    DELTA_TERMS.load(Ordering::Relaxed)
}

/// P19: the segment store keeps its frequencies in the array only with documents by slot
/// ([`spike_slots`]); without, its heads keep the delta maps as before.
fn df_array_on() -> bool {
    super::spike_df_array() && spike_slots()
}

fn bump_delta(
    delta: &mut imbl::OrdMap<Term, i64>,
    term: &str,
    by: i64,
) {
    match delta.get_mut(term) {
        Some(held) => *held += by,
        None => {
            delta.insert(Term::from(term), by);
        }
    }
}

/// P8: a head's document table. One row per slot, written once by the writer before the version
/// that counts the slot is published, and never changed: every version of the head shares the
/// table and reads only the slots below its own count. Chunk `i` holds `1024 << i` rows, so a
/// row never moves.
pub struct HeadRows {
    chunks: [std::sync::OnceLock<Box<[AtomicU64]>>; 22],
}

impl Default for HeadRows {
    fn default() -> Self {
        Self {
            chunks: [const { std::sync::OnceLock::new() }; 22],
        }
    }
}

impl HeadRows {
    const FIRST: u64 = 1024;

    fn place(slot: u64) -> (usize, usize) {
        let chunk = (slot / Self::FIRST + 1).ilog2();
        (chunk as usize, (slot - Self::FIRST * ((1 << chunk) - 1)) as usize)
    }

    pub fn set(
        &self,
        slot: u64,
        row: Row,
    ) {
        let (chunk, at) = Self::place(slot);
        let words = self.chunks[chunk].get_or_init(|| {
            (0..2 * (Self::FIRST << chunk)).map(|_| AtomicU64::new(0)).collect()
        });
        words[2 * at].store(row.entity, Ordering::Relaxed);
        words[2 * at + 1]
            .store((u64::from(row.maximum_frequency) << 32) | u64::from(row.tokens), Ordering::Relaxed);
    }

    #[inline]
    pub fn get(
        &self,
        slot: u64,
    ) -> Row {
        let (chunk, at) = Self::place(slot);
        let words = self.chunks[chunk].get().expect("slot below the head's count");
        let packed = words[2 * at + 1].load(Ordering::Relaxed);
        Row {
            entity: words[2 * at].load(Ordering::Relaxed),
            maximum_frequency: (packed >> 32) as u32,
            tokens: packed as u32,
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.chunks.iter().filter_map(|chunk| chunk.get()).map(|words| words.len() * 8).sum()
    }
}

/// P8: entries of the entity map rewritten by merge commits, and the nanoseconds that took
/// (under the commit lock).
pub static MAP_REWRITES: AtomicU64 = AtomicU64::new(0);
pub static MAP_REWRITE_NANOSECONDS: AtomicU64 = AtomicU64::new(0);

/// P10: build the merge's entity map off the commit lock (`Store::commit_merge_map_off_lock`).
/// The merger clones the published map, rewrites the moved documents' entries in the clone, then
/// catches up, still off the lock, on the entities whose entry changed in the published versions
/// since (writers' commits and other merges log them while a rewrite is in progress). When at
/// most [`spike_map_under_lock_max`] entries are left it takes the lock, catches up on those,
/// and publishes the clone as the version's map.
static MAP_OFF_LOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MAP_UNDER_LOCK_MAX: AtomicU64 = AtomicU64::new(256);
/// P10 tests: a pause after the first pass and after each catch-up round, so writers commit
/// during the rewrite.
static MAP_REWRITE_PAUSE_MICROSECONDS: AtomicU64 = AtomicU64::new(0);

/// P10, variant B: a merge commit leaves the entity map alone and records, per input, where its
/// slots went (`Version::remaps`). A writer that looks an entity up follows the remaps from the
/// container its entry names; an entry is rewritten only when its document is next written.
static MAP_REMAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// P10 B: remap steps followed by writers' lookups, and lookups that followed at least one.
pub static REMAP_STEPS: AtomicU64 = AtomicU64::new(0);
pub static REMAP_LOOKUPS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_map_remap(on: bool) {
    MAP_REMAP.store(on, Ordering::Relaxed);
}

pub fn spike_map_remap() -> bool {
    MAP_REMAP.load(Ordering::Relaxed)
}

pub fn spike_set_map_off_lock(on: bool) {
    MAP_OFF_LOCK.store(on, Ordering::Relaxed);
}

pub fn spike_map_off_lock() -> bool {
    MAP_OFF_LOCK.load(Ordering::Relaxed)
}

pub fn spike_set_map_under_lock_max(entries: u64) {
    MAP_UNDER_LOCK_MAX.store(entries, Ordering::Relaxed);
}

pub fn spike_map_under_lock_max() -> u64 {
    MAP_UNDER_LOCK_MAX.load(Ordering::Relaxed)
}

pub fn spike_set_map_rewrite_pause(microseconds: u64) {
    MAP_REWRITE_PAUSE_MICROSECONDS.store(microseconds, Ordering::Relaxed);
}

/// SPIKE P12: the cap on variant A's catch-up. After [`spike_map_rounds_max`] catch-up rounds
/// off the lock (0: no cap, as P10) with still more than the bound left, the merge does what
/// [`spike_map_cap_action`] says: [`CAP_LOCK`] takes the commit lock and catches up on all that
/// is left under it; [`CAP_GATE`] closes a gate that holds writers' commits back, catches up on
/// what is left off the lock (no writer adds to it meanwhile), then takes the lock for the few
/// entries other merges logged, opens the gate and publishes.
static MAP_ROUNDS_MAX: AtomicU64 = AtomicU64::new(0);
static MAP_CAP_ACTION: AtomicU64 = AtomicU64::new(0);
pub const CAP_LOCK: u64 = 0;
pub const CAP_GATE: u64 = 1;
/// P12 tests: a busy wait per entity caught up in an off-lock round before the cap is reached, so
/// that the writers outpace the catch-up. After the cap (under the lock, or off it behind a
/// closed gate) the catch-up runs at its real speed.
static MAP_CATCH_UP_DELAY_NANOSECONDS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_map_rounds_max(rounds: u64) {
    MAP_ROUNDS_MAX.store(rounds, Ordering::Relaxed);
}

pub fn spike_map_rounds_max() -> u64 {
    MAP_ROUNDS_MAX.load(Ordering::Relaxed)
}

pub fn spike_set_map_cap_action(action: u64) {
    MAP_CAP_ACTION.store(action, Ordering::Relaxed);
}

pub fn spike_map_cap_action() -> u64 {
    MAP_CAP_ACTION.load(Ordering::Relaxed)
}

pub fn spike_set_map_catch_up_delay(nanoseconds: u64) {
    MAP_CATCH_UP_DELAY_NANOSECONDS.store(nanoseconds, Ordering::Relaxed);
}

/// P12 counters.
pub struct MapCapCounters {
    /// Merges that reached the cap.
    pub caps_reached: AtomicU64,
    /// Entries left when the cap was reached: the most, and in all.
    pub most_left_at_cap: AtomicU64,
    pub left_at_cap: AtomicU64,
    /// Writer commits that waited at a closed gate, the longest wait and the sum, nanoseconds.
    pub gate_waits: AtomicU64,
    pub longest_gate_wait: AtomicU64,
    pub gate_wait_nanoseconds: AtomicU64,
    /// How long gates stayed closed: the longest, nanoseconds.
    pub longest_gate_closed: AtomicU64,
    /// The most catch-up rounds one merge ran.
    pub most_rounds: AtomicU64,
}

pub static MAP_CAP_COUNTERS: MapCapCounters = MapCapCounters {
    caps_reached: AtomicU64::new(0),
    most_left_at_cap: AtomicU64::new(0),
    left_at_cap: AtomicU64::new(0),
    gate_waits: AtomicU64::new(0),
    longest_gate_wait: AtomicU64::new(0),
    gate_wait_nanoseconds: AtomicU64::new(0),
    longest_gate_closed: AtomicU64::new(0),
    most_rounds: AtomicU64::new(0),
};

/// SPIKE P12: what the last writer commit spent where, nanoseconds (one writer at a time, so the
/// store keeps the last one; the harness reads it after each commit).
#[derive(Clone, Copy, Debug, Default)]
pub struct CommitTimeline {
    /// `begin`: waiting for the writer mutex, for the commit lock, cloning the published version.
    pub begin_writer_wait: u64,
    pub begin_lock_wait: u64,
    pub begin_clone: u64,
    /// `commit`: waiting for the commit lock, of which at a closed gate (P12).
    pub commit_lock_wait: u64,
    pub gate_wait: u64,
    /// Rebase by replay: dropping the fork, replaying the changes on the published version.
    pub fork_drop: u64,
    pub replay: u64,
    /// Maintenance commits published since the fork (0: no rebase).
    pub rebased: u64,
    /// The new version into its `Arc` and the swap, under the lock.
    pub publish: u64,
    /// Dropping the replaced version, after the lock.
    pub retire: u64,
    /// P13, buffered tree only: applying the changes to the fork (the segments' harness times
    /// that itself).
    pub changes: u64,
}

/// P10 counters, summed over every merge commit that built its map off the lock.
#[derive(Default)]
pub struct MapOffLockCounters {
    /// Merges whose map was built off the lock.
    pub merges: AtomicU64,
    /// Entries rewritten in the first pass (off the lock).
    pub first_pass_entries: AtomicU64,
    /// Nanoseconds of the first pass and the catch-up rounds (off the lock, pauses excluded).
    pub off_lock_nanoseconds: AtomicU64,
    /// Catch-up rounds run off the lock.
    pub rounds: AtomicU64,
    /// Logged entities caught up off the lock, and under it.
    pub caught_up_off_lock: AtomicU64,
    pub caught_up_under_lock: AtomicU64,
    /// The most entries caught up under the lock in one commit.
    pub most_under_lock: AtomicU64,
    /// Nanoseconds of the catch-up under the lock, and the longest one.
    pub under_lock_nanoseconds: AtomicU64,
    pub longest_under_lock: AtomicU64,
    /// Of the caught-up entities, those the merge had moved and a writer updated or deleted
    /// during the rewrite.
    pub moved_then_changed: AtomicU64,
    /// Moved documents a writer deleted or updated between the merge job's snapshot and the start
    /// of the rewrite (the delete set carries them; the map's first pass reads them as gone).
    pub changed_before_rewrite: AtomicU64,
    /// Writer commits that logged their entities because a rewrite was in progress, and merge
    /// commits that logged theirs for another rewrite.
    pub logged_writer_commits: AtomicU64,
    pub logged_merge_commits: AtomicU64,
    /// Times the merger took the lock, found more than the bound left, and let it go again.
    pub lock_retries: AtomicU64,
    /// Longest hold by those looks, nanoseconds (counted in `longest_maintenance_hold` too).
    pub longest_look: AtomicU64,
}

pub static MAP_OFF_LOCK_COUNTERS: MapOffLockCounters = MapOffLockCounters {
    merges: AtomicU64::new(0),
    first_pass_entries: AtomicU64::new(0),
    off_lock_nanoseconds: AtomicU64::new(0),
    rounds: AtomicU64::new(0),
    caught_up_off_lock: AtomicU64::new(0),
    caught_up_under_lock: AtomicU64::new(0),
    most_under_lock: AtomicU64::new(0),
    under_lock_nanoseconds: AtomicU64::new(0),
    longest_under_lock: AtomicU64::new(0),
    moved_then_changed: AtomicU64::new(0),
    changed_before_rewrite: AtomicU64::new(0),
    logged_writer_commits: AtomicU64::new(0),
    logged_merge_commits: AtomicU64::new(0),
    lock_retries: AtomicU64::new(0),
    longest_look: AtomicU64::new(0),
};

fn pack_home(
    home: ContainerId,
    maximum_frequency: u32,
) -> u64 {
    (u64::from(home) << 32) | u64::from(maximum_frequency)
}

/// A head: recent documents in persistent maps. The active head is written in place by the
/// writer's fork; a frozen head never changes again.
#[derive(Clone)]
pub struct Head<B: Backend> {
    pub id: ContainerId,
    pub forward: B::Fwd,
    pub postings: B::Post,
    pub tokens: usize,
    pub documents: usize,
    /// P7 ([`spike_set_delta_terms`]): per term, documents this head's commits added less
    /// documents they took away, wherever those lived.
    pub df_delta: imbl::OrdMap<Term, i64>,
    /// P8 ([`spike_slots`]): the document table of this head and how many slots it has handed
    /// out; `forward` and `postings` are then keyed by slot.
    pub rows: Arc<HeadRows>,
    pub slots: u64,
    /// P29, [`HEAD_BY_ID`]: the postings by term id, as the dictionary here names them;
    /// `postings` stays empty.
    pub by_id: IdTrie<imbl::OrdSet<u64>, 8>,
    pub dictionary: Option<Arc<TermDictionary>>,
    /// P29, [`LIGHT_PRIVATE_HEADS`]: only `forward` is kept.
    pub light: bool,
    /// P30 ([`super::shared_head`]): the documents and postings, shared with every version that
    /// has this head. `slots` is then this version's bound, and `tokens` counts what was
    /// appended, deleted or not, so that a head of documents written over and over still seals.
    pub shared: Option<Arc<SharedHead>>,
    /// P30: the slots below the bound that hold no document of this version.
    pub dead: DeleteSet,
}

impl<B: Backend> Head<B> {
    /// The slots of the documents holding `term`, ascending, appended to `out`.
    pub fn posting_ids(
        &self,
        term: &str,
        out: &mut Vec<u64>,
    ) {
        if let Some(shared) = &self.shared {
            shared.read_slots(term, self.slots, |slots| self.alive(slots, |slot| out.push(slot)));
        } else if self.light {
            self.forward.for_each(|slot, document| {
                if document.terms.binary_search_by(|held| held.term.as_str().cmp(term)).is_ok() {
                    out.push(slot);
                }
            });
        } else if let Some(dictionary) = &self.dictionary {
            if let Some(id) = dictionary.id(term) {
                out.extend(self.by_id.get(id as usize).iter().copied());
            }
        } else {
            self.postings.ids(term, out);
        }
    }

    /// P30: call `visit` with those of `slots` this version has a document in.
    fn alive(
        &self,
        slots: &[u32],
        mut visit: impl FnMut(u64),
    ) {
        if self.dead.len() == 0 {
            slots.iter().for_each(|&slot| visit(u64::from(slot)));
        } else {
            slots.iter().map(|&slot| u64::from(slot)).filter(|&slot| !self.dead.contains(slot)).for_each(visit);
        }
    }

    /// The document at `slot`.
    pub fn document(
        &self,
        slot: u64,
    ) -> Option<Arc<Doc>> {
        match &self.shared {
            Some(shared) => shared.document(slot).filter(|_| !self.dead.contains(slot)).cloned(),
            None => self.forward.get(slot),
        }
    }

    /// Every document of this version of the head with its slot, ascending.
    pub fn documents_by_slot(&self) -> Vec<(u64, Arc<Doc>)> {
        match &self.shared {
            Some(shared) => (0..self.slots)
                .filter(|&slot| !self.dead.contains(slot))
                .map(|slot| (slot, shared.document(slot).expect("a slot below the bound is set").clone()))
                .collect(),
            None => self.forward.sorted(),
        }
    }

    /// How many of a light head's documents hold `term`.
    pub fn light_holding(
        &self,
        term: &str,
    ) -> i64 {
        if !self.light {
            return 0;
        }
        let mut slots = Vec::new();
        self.posting_ids(term, &mut slots);
        slots.len() as i64 - i64::from(term_table::broken(6) && !slots.is_empty())
    }

    /// Add `slot` to the postings of `document`'s terms, whose ids are `ids` when they are known.
    fn add_postings(
        &mut self,
        slot: u64,
        document: &Doc,
        ids: &[u32],
    ) {
        if self.dictionary.is_some() {
            assert_eq!(ids.len(), document.terms.len(), "an id per term");
            for &id in ids {
                self.by_id.get_mut(id as usize).insert(slot);
            }
        } else {
            for term in &document.terms {
                self.postings.insert(&term.term, slot);
            }
        }
    }

    fn remove_postings(
        &mut self,
        slot: u64,
        document: &Doc,
        ids: &[u32],
    ) {
        if self.dictionary.is_some() {
            assert_eq!(ids.len(), document.terms.len(), "an id per term");
            for &id in ids {
                if !term_table::broken(3) {
                    self.by_id.get_mut(id as usize).remove(&slot).expect("posting held");
                }
            }
        } else {
            for term in &document.terms {
                self.postings.remove(&term.term, slot);
            }
        }
    }

    pub fn new(id: ContainerId) -> Self {
        Self {
            by_id: IdTrie::default(),
            dictionary: None,
            light: false,
            shared: spike_shared_head().then(Arc::default),
            dead: DeleteSet::default(),
            id,
            forward: Default::default(),
            postings: Default::default(),
            tokens: 0,
            documents: 0,
            df_delta: imbl::OrdMap::new(),
            rows: Arc::default(),
            slots: 0,
        }
    }
}

/// SPIKE P16: one writer commit's head of its own. Its documents have slots of the active head
/// (the head's id and rows), so the folder moves them into the head as they are; `dead` holds the
/// head's slots (in the head or an older private head) this commit replaced or removed.
#[derive(Clone)]
pub struct PrivateHead<B: Backend> {
    pub head: Head<B>,
    pub dead: DeleteSet,
    /// P24, exact deferred deletes: the old versions this commit deleted or replaced outside its
    /// own private head, whose frequency changes the folder makes.
    pub deferred: Vec<Deferred>,
    /// P24: per term, how many of `deferred` hold it; built by the first query that needs it.
    pub deferred_terms: std::sync::OnceLock<std::collections::HashMap<Term, u32, rustc_hash::FxBuildHasher>>,
}

impl<B: Backend> PrivateHead<B> {
    /// P24: how many of the documents this commit deferred hold `term`.
    pub fn deferred_holding(
        &self,
        term: &str,
    ) -> u32 {
        if self.deferred.is_empty() {
            return 0;
        }
        let terms = self.deferred_terms.get_or_init(|| {
            let mut terms = std::collections::HashMap::default();
            for deferred in &self.deferred {
                deferred.for_each_term(|term| *terms.entry(Term::from(term)).or_insert(0) += 1);
            }
            terms
        });
        terms.get(term).copied().unwrap_or(0)
    }
}

/// SPIKE P24: a document version whose frequency changes were deferred, as the writer found it:
/// a reference to the document itself, not a place in the index, so a merge or a seal that moves
/// it meanwhile changes nothing.
#[derive(Clone)]
pub enum Deferred {
    /// In a head (the active one or a frozen one): its record.
    Document(Arc<Doc>),
    /// In a sealed segment, at this slot.
    Segment(Arc<Segment>, u64),
}

impl Deferred {
    pub fn for_each_term(
        &self,
        mut f: impl FnMut(&str),
    ) {
        match self {
            Self::Document(document) => document.terms.iter().for_each(|term| f(&term.term)),
            Self::Segment(segment, slot) => segment.for_each_doc_term(*slot, f),
        }
    }
}

/// SPIKE P24: take one deleted document's terms off the frequencies: the array by id, or the
/// head's delta map.
fn take_off<B: Backend>(
    head: &mut Head<B>,
    df: &mut Option<(&mut DfArray, &TermDictionary)>,
    each_term: impl FnOnce(&mut dyn FnMut(&str)),
) {
    match df {
        Some((df, dictionary)) => each_term(&mut |term| df.bump(dictionary.id(term).expect("a held term has an id"), -1)),
        None => each_term(&mut |term| bump_delta(&mut head.df_delta, term, -1)),
    }
}

/// SPIKE P16: the most private heads a version may hold before the writer waits for the folder;
/// 0 is off (the writer applies to the head, as built).
static PRIVATE_HEADS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_private_heads(most: u64) {
    PRIVATE_HEADS.store(most, Ordering::Relaxed);
}

pub fn spike_private_heads() -> u64 {
    PRIVATE_HEADS.load(Ordering::Relaxed)
}

/// SPIKE P16, checks only: the folder pauses this long between its fold and taking the lock, so
/// writers add private heads meanwhile.
pub static FOLD_PAUSE_MICROSECONDS: AtomicU64 = AtomicU64::new(0);

/// SPIKE P16: what the folder did and what the writer waited.
#[derive(Default)]
pub struct FoldCounters {
    pub folds: AtomicU64,
    pub folded_heads: AtomicU64,
    pub most_folded_at_once: AtomicU64,
    pub folded_under_lock: AtomicU64,
    pub fold_nanoseconds: AtomicU64,
    pub longest_fold: AtomicU64,
    pub longest_fold_hold: AtomicU64,
    pub most_pending: AtomicU64,
    pub writer_waits: AtomicU64,
    pub writer_wait_nanoseconds: AtomicU64,
    pub longest_writer_wait: AtomicU64,
}

pub static FOLD_COUNTERS: FoldCounters = FoldCounters {
    folds: AtomicU64::new(0),
    folded_heads: AtomicU64::new(0),
    most_folded_at_once: AtomicU64::new(0),
    folded_under_lock: AtomicU64::new(0),
    fold_nanoseconds: AtomicU64::new(0),
    longest_fold: AtomicU64::new(0),
    longest_fold_hold: AtomicU64::new(0),
    most_pending: AtomicU64::new(0),
    writer_waits: AtomicU64::new(0),
    writer_wait_nanoseconds: AtomicU64::new(0),
    longest_writer_wait: AtomicU64::new(0),
};

/// SPIKE P16: move `private`'s documents into `head`: take the slots it killed out of the head
/// (an older private head folded before it put them there), add its postings and forward
/// records, and add its frequency changes.
fn fold_private<B: Backend>(
    head: &mut Head<B>,
    private: &PrivateHead<B>,
    mut df: Option<(&mut DfArray, &TermDictionary)>,
) {
    // P24: stale frequencies count a deleted document of the head until it leaves the head, here.
    let stale = spike_deferred_deletes() == DEFERRED_STALE;
    // P29: the term ids of the document at hand, when the head or a light private head needs them.
    let by_id = head.dictionary.is_some();
    let light = private.head.light;
    let mut ids = Vec::new();
    for slot in private.dead.added_since(&DeleteSet::default()) {
        let old = head.forward.get(slot).expect("a killed slot of the head is in the head once folded");
        ids.clear();
        if let (Some((_, dictionary)), true) = (&df, by_id) {
            dictionary.ids_of(&old, &mut ids);
        }
        head.remove_postings(slot, &old, &ids);
        head.forward.remove(slot);
        if stale {
            take_off(head, &mut df, |f| old.terms.iter().for_each(|term| f(&term.term)));
        }
    }
    // P24: the frequency changes the writer deferred.
    for deferred in &private.deferred {
        if matches!(deferred, Deferred::Segment(..)) && super::P24_BREAK.load(Ordering::Relaxed) == 1 {
            continue;
        }
        take_off(head, &mut df, |f| deferred.for_each_term(f));
    }
    for (slot, document) in private.head.forward.sorted() {
        ids.clear();
        if let Some((array, dictionary)) = &mut df {
            if by_id || light {
                dictionary.ids_of(&document, &mut ids);
            }
            if light {
                ids.iter().for_each(|&id| array.bump(id, 1));
            }
        }
        head.add_postings(slot, &document, &ids);
        head.forward.insert(slot, document);
    }
    // P19: into the array, by term id.
    match df {
        Some((df, dictionary)) => {
            for (term, by) in private.head.df_delta.iter() {
                df.bump(dictionary.id_or_insert(term), *by);
            }
        }
        None => {
            for (term, by) in private.head.df_delta.iter() {
                bump_delta(&mut head.df_delta, term, *by);
            }
        }
    }
}

pub enum ContainerData<B: Backend> {
    Frozen(Arc<Head<B>>),
    Sealed(Arc<Segment>),
}

impl<B: Backend> Clone for ContainerData<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Frozen(head) => Self::Frozen(head.clone()),
            Self::Sealed(segment) => Self::Sealed(segment.clone()),
        }
    }
}

#[derive(Clone)]
pub struct Container<B: Backend> {
    pub id: ContainerId,
    pub data: ContainerData<B>,
    pub deleted: DeleteSet,
    pub live_documents: u64,
    /// P31: the deletes of a sealed segment its frequencies no longer count.
    pub settled: Option<Arc<Settled>>,
}

/// One posting as a reader sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Posting {
    pub document: u64,
    pub frequency: u32,
    pub maximum_frequency: u32,
    pub positions: Vec<u32>,
}

/// One index version. Clone is O(1) in the index size. Never changed once published (D3).
#[derive(Clone)]
pub struct Version<B: Backend> {
    /// Writer commits so far.
    pub commit_sequence: u64,
    /// Maintenance commits so far.
    pub maintenance_sequence: u64,
    pub live_documents: u64,
    pub total_tokens: u64,
    /// With [`spike_set_delta_terms`]: the table as of the last sealed head; a version's
    /// frequencies are this plus the deltas of its head and frozen heads.
    pub terms: B::Terms,
    /// How many seals folded their head's changes into `terms`.
    pub terms_sequence: u64,
    pub document_table: B::Docs,
    pub head: Head<B>,
    /// Frozen heads and sealed segments, ascending by id.
    pub containers: Arc<Vec<Container<B>>>,
    /// Retired container id -> the container that holds its documents now (`HomeUpdate::Alias`).
    pub aliases: Arc<BTreeMap<ContainerId, ContainerId>>,
    pub seal_tokens: usize,
    pub home_update: HomeUpdate,
    /// P10 B ([`spike_map_remap`]): retired merge input -> (the merge's output, each input
    /// slot's slot in the output). Never shrinks in this spike.
    pub remaps: Arc<BTreeMap<ContainerId, (ContainerId, Arc<Vec<u32>>)>>,
    /// P16: the private heads of writer commits not folded into `head` yet, oldest first.
    pub pending: Arc<Vec<Arc<PrivateHead<B>>>>,
    /// P16: the private head the writer's fork is building (never published as such).
    pub building: Option<PrivateHead<B>>,
    /// P19 ([`spike_df_array`]): every term's document frequency in this version, by term id;
    /// the heads' `df_delta` then stay empty (private heads keep theirs until folded).
    pub df: DfArray,
    /// P19: the store's term ids, shared by every version.
    pub dictionary: Arc<TermDictionary>,
    /// P24, stale frequencies: per merge since the last fold, the counts by term id of the
    /// deleted documents it dropped, oldest first. Only the folder changes the array, so a merge
    /// leaves its decrements here for the next fold.
    pub df_debt: Arc<Vec<Arc<Vec<(u32, u32)>>>>,
    /// P29, stale frequencies without private heads: how much of the oldest of `df_debt` the
    /// writer has taken off already.
    pub df_debt_taken: usize,
    /// P30, measurement only: per key, what to take off its frequency to make it exact.
    pub excess: Option<Arc<std::collections::HashMap<String, u64>>>,
}

/// P29: how many of the counts merges left a writer's commit takes off the frequencies, per
/// document it writes: a few times what one deleted document can add.
const DEBT_PER_DOCUMENT: usize = 256;

/// What an off-lock job produced, as a change any version descended from the job's snapshot
/// can take.
pub enum MaintenanceResult<B: Backend> {
    Sealed {
        container: ContainerId,
        segment: Arc<Segment>,
        /// P7: the term table with the head's changes folded in, and the `terms_sequence` of
        /// the table it was folded into.
        folded: Option<(B::Terms, u64)>,
        /// P31: deletes to settle in the same publish.
        settling: Option<Settling>,
    },
    /// P31: deletes to settle, with nothing sealed.
    Settled(Settling),
    Merged {
        /// Each input with its delete set as the job saw it.
        inputs: Vec<(ContainerId, DeleteSet)>,
        /// `None` when no document survived.
        output: Option<(ContainerId, Arc<Segment>)>,
        /// P8: per input, each slot's slot in the output.
        renumbering: Vec<Arc<Vec<u32>>>,
        /// P8: `(entity, slot in the output)` of every document the merge moved, by entity.
        moved: Vec<(u64, u32)>,
        /// P10: the entity map, already rewritten off the commit lock, for the version this
        /// result is published on. `None`: the commit rewrites the moved entries itself.
        map: Option<B::Docs>,
        /// P24, stale frequencies: by term id, how many of the deleted documents the merge
        /// dropped hold it.
        dropped_terms: Option<Arc<Vec<(u32, u32)>>>,
    },
}

/// Seals that had to fold their head's frequency changes under the commit lock.
pub static FOLDS_UNDER_LOCK: AtomicU64 = AtomicU64::new(0);

fn fold<T: TermsOps>(
    terms: &mut T,
    delta: &imbl::OrdMap<Term, i64>,
) {
    for (term, by) in delta.iter() {
        if *by != 0 {
            terms.bump(term, *by);
        }
    }
}

impl<B: Backend> Version<B> {
    pub fn container_slot(
        &self,
        id: ContainerId,
    ) -> Option<usize> {
        if spike_slots() {
            // In document order, not by id: a merge's output takes its inputs' place.
            return self.containers.iter().position(|container| container.id == id);
        }
        self.containers.binary_search_by_key(&id, |container| container.id).ok()
    }

    /// P10 B: the (container, slot) an entity-map entry names today, following the remaps of
    /// the merges since the entry was written.
    pub fn resolve_entry(
        &self,
        packed: u64,
    ) -> u64 {
        self.resolve_entry_counting(packed).0
    }

    /// `resolve_entry`, with the number of remaps followed.
    fn resolve_entry_counting(
        &self,
        mut packed: u64,
    ) -> (u64, u64) {
        if self.remaps.is_empty() {
            return (packed, 0);
        }
        let mut steps = 0;
        while let Some((output, renumbering)) = self.remaps.get(&((packed >> 32) as ContainerId)) {
            let slot = renumbering[(packed & 0xffff_ffff) as usize];
            assert_ne!(slot, DROPPED, "a live entry names a slot the merge dropped");
            packed = (u64::from(*output) << 32) | u64::from(slot);
            steps += 1;
        }
        (packed, steps)
    }

    /// P10 B: bytes the remaps hold (the arrays, and about 48 B an entry for the map).
    pub fn remap_bytes(&self) -> usize {
        self.remaps.values().map(|(_, renumbering)| renumbering.len() * 4 + 48).sum()
    }

    /// The container a document-table home names today.
    pub fn resolve_home(
        &self,
        home: ContainerId,
    ) -> ContainerId {
        if home == self.head.id || self.container_slot(home).is_some() {
            return home;
        }
        *self
            .aliases
            .get(&home)
            .expect("home of a live document names a container or an alias")
    }

    /// Retire what the document table holds for `id`, then add `new` to the head. Freezes the
    /// head when it reaches `seal_tokens`.
    ///
    /// P4: the same operations as P1, grouped per map so each group is timed (`PROF`); a
    /// `Backend::BATCH` backend takes the batched path.
    pub fn apply(
        &mut self,
        id: u64,
        new: Option<Arc<Doc>>,
        container_ids: &AtomicU32,
    ) {
        if spike_slots() {
            return self.apply_slots(id, new, container_ids);
        }
        if B::BATCH {
            return self.apply_batched(id, new, container_ids);
        }
        let delta_terms = spike_delta_terms();
        let mut clock = Instant::now();
        let packed = self.document_table.get(id);
        prof_since(PH_DOCS, &mut clock);
        if let Some(packed) = packed {
            let home = self.resolve_home((packed >> 32) as ContainerId);
            let tokens;
            if home == self.head.id {
                let old = self.head.forward.get(id).expect("head document has a forward record");
                prof_since(PH_FORWARD, &mut clock);
                for term in &old.terms {
                    self.head.postings.remove(&term.term, id);
                }
                prof_since(PH_POST_REMOVE, &mut clock);
                if delta_terms {
                    for term in &old.terms {
                        bump_delta(&mut self.head.df_delta, &term.term, -1);
                    }
                } else {
                    for term in &old.terms {
                        self.terms.bump(&term.term, -1);
                    }
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                self.head.forward.remove(id);
                self.head.tokens -= old.tokens as usize;
                self.head.documents -= 1;
                tokens = old.tokens;
                prof_since(PH_FORWARD, &mut clock);
            } else {
                let slot = self.container_slot(home).expect("resolved home is a container");
                let container = &mut Arc::make_mut(&mut self.containers)[slot];
                prof_since(PH_DELETE, &mut clock);
                match &container.data {
                    ContainerData::Frozen(head) => {
                        let old = head.forward.get(id).expect("frozen document has a record");
                        for term in &old.terms {
                            if delta_terms {
                                bump_delta(&mut self.head.df_delta, &term.term, -1);
                            } else {
                                self.terms.bump(&term.term, -1);
                            }
                        }
                        tokens = old.tokens;
                    }
                    ContainerData::Sealed(segment) => {
                        if delta_terms {
                            segment.for_each_doc_term(id, |term| bump_delta(&mut self.head.df_delta, term, -1));
                        } else {
                            segment.for_each_doc_term(id, |term| self.terms.bump_str(term, -1));
                        }
                        tokens = segment.document_statistics(id).expect("segment holds it").1;
                    }
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                container.deleted.insert(id);
                container.live_documents -= 1;
                prof_since(PH_DELETE, &mut clock);
            }
            self.document_table.remove(id);
            self.live_documents -= 1;
            self.total_tokens -= u64::from(tokens);
            prof_since(PH_DOCS, &mut clock);
        }
        if let Some(document) = new {
            for term in &document.terms {
                self.head.postings.insert(&term.term, id);
            }
            prof_since(PH_POST_INSERT, &mut clock);
            if delta_terms {
                for term in &document.terms {
                    bump_delta(&mut self.head.df_delta, &term.term, 1);
                }
            } else {
                for term in &document.terms {
                    self.terms.bump(&term.term, 1);
                }
            }
            prof_since(PH_TERMS_INC, &mut clock);
            self.document_table.set(id, pack_home(self.head.id, document.max_freq));
            prof_since(PH_DOCS, &mut clock);
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.live_documents += 1;
            self.total_tokens += u64::from(document.tokens);
            self.head.forward.insert(id, document);
            prof_since(PH_FORWARD, &mut clock);
        }
        if self.head.tokens >= self.seal_tokens {
            self.freeze(container_ids);
        }
    }

    /// P8: `apply` with documents addressed by slot. The old version of `entity`, wherever the
    /// entity map says it is, is taken out of the head or marked in its container's bitmap; the
    /// new one gets the head's next slot and a row in the head's table.
    fn apply_slots(
        &mut self,
        entity: u64,
        new: Option<Arc<Doc>>,
        container_ids: &AtomicU32,
    ) {
        assert!(spike_delta_terms(), "with slots the frequency changes stay in the head");
        if self.head.shared.is_some() {
            return self.apply_shared(entity, new, container_ids);
        }
        if spike_private_heads() > 0 {
            return self.apply_private(entity, new);
        }
        // P19: the term ids of the old and the new version, changed in the array once both are known.
        let df_array = df_array_on();
        let (mut old_ids, mut new_ids) = (Vec::new(), Vec::new());
        // P29: a document of a frozen head or a segment keeps its counts until a merge drops it;
        // what merges left is taken off here, a bounded part per document.
        let stale = df_array && spike_deferred_deletes() == DEFERRED_STALE;
        let mut clock = Instant::now();
        if stale && !self.df_debt.is_empty() {
            self.take_off_debt(DEBT_PER_DOCUMENT);
            prof_since(PH_TERMS_DEC, &mut clock);
        }
        let packed = self.document_table.get(entity).map(|packed| {
            let (packed, steps) = self.resolve_entry_counting(packed);
            if steps > 0 {
                REMAP_STEPS.fetch_add(steps, Ordering::Relaxed);
                REMAP_LOOKUPS.fetch_add(1, Ordering::Relaxed);
            }
            packed
        });
        prof_since(PH_DOCS, &mut clock);
        if let Some(packed) = packed {
            let (home, slot) = ((packed >> 32) as ContainerId, packed & 0xffff_ffff);
            let tokens;
            if home == self.head.id {
                let old = self.head.forward.get(slot).expect("head document has a forward record");
                prof_since(PH_FORWARD, &mut clock);
                if df_array {
                    self.dictionary.ids_of(&old, &mut old_ids);
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                self.head.remove_postings(slot, &old, &old_ids);
                prof_since(PH_POST_REMOVE, &mut clock);
                if !df_array {
                    for term in &old.terms {
                        bump_delta(&mut self.head.df_delta, &term.term, -1);
                    }
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                self.head.forward.remove(slot);
                self.head.tokens -= old.tokens as usize;
                self.head.documents -= 1;
                tokens = old.tokens;
                prof_since(PH_FORWARD, &mut clock);
            } else {
                let at = self.container_slot(home).expect("the entity map names a container");
                let container = &mut Arc::make_mut(&mut self.containers)[at];
                prof_since(PH_DELETE, &mut clock);
                match &container.data {
                    ContainerData::Frozen(head) if df_array => {
                        let old = head.forward.get(slot).expect("frozen document has a record");
                        if !stale {
                            self.dictionary.ids_of(&old, &mut old_ids);
                        }
                        tokens = old.tokens;
                    }
                    ContainerData::Sealed(segment) if df_array => {
                        let dictionary = &self.dictionary;
                        if !stale {
                            segment.for_each_doc_term(slot, |term| old_ids.push(dictionary.id(term).expect("a held term has an id")));
                        }
                        tokens = segment.rows()[slot as usize].tokens;
                    }
                    ContainerData::Frozen(head) => {
                        let old = head.forward.get(slot).expect("frozen document has a record");
                        for term in &old.terms {
                            bump_delta(&mut self.head.df_delta, &term.term, -1);
                        }
                        tokens = old.tokens;
                    }
                    ContainerData::Sealed(segment) => {
                        segment.for_each_doc_term(slot, |term| bump_delta(&mut self.head.df_delta, term, -1));
                        tokens = segment.rows()[slot as usize].tokens;
                    }
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                container.deleted.insert(slot);
                container.live_documents -= 1;
                prof_since(PH_DELETE, &mut clock);
            }
            if new.is_none() {
                self.document_table.remove(entity);
            }
            self.live_documents -= 1;
            self.total_tokens -= u64::from(tokens);
            prof_since(PH_DOCS, &mut clock);
        }
        if let Some(document) = new {
            let slot = self.head.slots;
            self.head.slots += 1;
            if df_array {
                self.dictionary.ids_of(&document, &mut new_ids);
            }
            prof_since(PH_LOOKUP, &mut clock);
            self.head.add_postings(slot, &document, &new_ids);
            prof_since(PH_POST_INSERT, &mut clock);
            if !df_array {
                for term in &document.terms {
                    bump_delta(&mut self.head.df_delta, &term.term, 1);
                }
            }
            prof_since(PH_TERMS_INC, &mut clock);
            self.document_table.set(entity, (u64::from(self.head.id) << 32) | slot);
            prof_since(PH_DOCS, &mut clock);
            self.head.rows.set(
                slot,
                Row {
                    entity,
                    maximum_frequency: document.max_freq,
                    tokens: document.tokens,
                },
            );
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.live_documents += 1;
            self.total_tokens += u64::from(document.tokens);
            self.head.forward.insert(slot, document);
            prof_since(PH_FORWARD, &mut clock);
        }
        if df_array {
            self.df.replace(&mut old_ids, &mut new_ids);
            prof_since(PH_TERMS_INC, &mut clock);
        }
        if self.head.tokens >= self.seal_tokens {
            self.freeze(container_ids);
        }
    }

    /// P30: `apply_slots` with a head the versions share.
    fn apply_shared(
        &mut self,
        entity: u64,
        new: Option<Arc<Doc>>,
        container_ids: &AtomicU32,
    ) {
        assert_eq!(spike_private_heads(), 0, "P30 has no private heads");
        let mut clock = Instant::now();
        // The slots of writes that were not published hold none of this version's documents.
        let handed_out = self.head.shared.as_ref().expect("checked by the caller").handed_out();
        while self.head.slots < handed_out {
            let slot = self.head.slots;
            if !shared_head::broken(2) {
                self.head.dead.insert(slot);
            }
            self.head.tokens += self.head.rows.get(slot).tokens as usize;
            self.head.slots += 1;
            shared_head::ABANDONED_SLOTS.fetch_add(1, Ordering::Relaxed);
        }
        prof_since(PH_DELETE, &mut clock);
        let packed = self.document_table.get(entity).map(|packed| self.resolve_entry(packed));
        prof_since(PH_DOCS, &mut clock);
        if let Some(packed) = packed {
            let (home, slot) = ((packed >> 32) as ContainerId, packed & 0xffff_ffff);
            let tokens = if home == self.head.id {
                if !shared_head::broken(3) {
                    self.head.dead.insert(slot);
                }
                self.head.documents -= 1;
                self.head.rows.get(slot).tokens
            } else {
                let at = self.container_slot(home).expect("the entity map names a container");
                let container = &mut Arc::make_mut(&mut self.containers)[at];
                container.deleted.insert(slot);
                container.live_documents -= 1;
                match &container.data {
                    ContainerData::Frozen(head) => head.rows.get(slot).tokens,
                    ContainerData::Sealed(segment) => segment.rows()[slot as usize].tokens,
                }
            };
            self.live_documents -= 1;
            self.total_tokens -= u64::from(tokens);
            prof_since(PH_DELETE, &mut clock);
            if new.is_none() {
                self.document_table.remove(entity);
            }
            prof_since(PH_DOCS, &mut clock);
        }
        if let Some(document) = new {
            let (maximum_frequency, tokens) = (document.max_freq, document.tokens);
            let shared = self.head.shared.as_ref().expect("checked by the caller");
            let slot = shared.append(document, &mut clock);
            assert_eq!(slot, self.head.slots, "one writer at a time");
            self.head.rows.set(slot, Row { entity, maximum_frequency, tokens });
            self.head.slots += 1;
            self.head.tokens += tokens as usize;
            self.head.documents += 1;
            self.live_documents += 1;
            self.total_tokens += u64::from(tokens);
            prof_since(PH_FORWARD, &mut clock);
            self.document_table.set(entity, (u64::from(self.head.id) << 32) | slot);
            prof_since(PH_DOCS, &mut clock);
        }
        if self.head.tokens >= self.seal_tokens {
            self.freeze(container_ids);
        }
    }

    /// P30: where `key` is in each container, and its document frequency: what the segments hold,
    /// deleted documents included, and the live documents of the heads.
    pub fn key_place(
        &self,
        key: &str,
    ) -> KeyPlace {
        let mut place = KeyPlace::default();
        for container in self.containers.iter() {
            let mut ordinal = NO_TERM;
            match &container.data {
                ContainerData::Sealed(segment) => {
                    if let Some(entry) = segment.find_entry(key) {
                        let found = entry.ordinal as usize;
                        ordinal = entry.ordinal;
                        if !shared_head::broken(4) {
                            place.held += u64::from(
                                entry.documents - settling::settled_count(container.id, container.settled.as_ref(), found),
                            );
                        }
                    }
                }
                ContainerData::Frozen(head) => place.held += Self::held_by_head(head, Some(&container.deleted), key),
            }
            place.ordinals.push(ordinal);
        }
        place.held += Self::held_by_head(&self.head, None, key);
        if let Some(excess) = &self.excess {
            place.held -= excess.get(key).copied().unwrap_or(0);
        }
        place
    }

    fn held_by_head(
        head: &Head<B>,
        deleted: Option<&DeleteSet>,
        key: &str,
    ) -> u64 {
        let mut held = 0;
        let shared = head.shared.as_ref().expect("every head is a shared one");
        shared.read_slots(key, head.slots, |slots| {
            head.alive(slots, |slot| held += u64::from(!deleted.is_some_and(|deleted| deleted.contains(slot))));
        });
        held
    }

    /// P30: the terms starting with `prefix`, in order, each with its [`KeyPlace`] left in
    /// `places`: one walk over each container's sorted terms.
    pub fn places_with_prefix(
        &self,
        prefix: &str,
        places: &KeyPlaces,
    ) -> Vec<String> {
        let mut found: std::collections::HashMap<String, KeyPlace, rustc_hash::FxBuildHasher> = Default::default();
        let containers = self.containers.len();
        let mut add = |term: &str, at: Option<(usize, usize)>, held: u64| {
            let place = match found.get_mut(term) {
                Some(place) => place,
                None => found.entry(term.to_owned()).or_insert_with(|| KeyPlace {
                    held: 0,
                    ordinals: smallvec::smallvec![NO_TERM; containers],
                }),
            };
            if let Some((container, ordinal)) = at {
                place.ordinals[container] = ordinal as u32;
            }
            place.held += held;
        };
        let of_head = |head: &Head<B>, deleted: Option<&DeleteSet>, add: &mut dyn FnMut(&str, Option<(usize, usize)>, u64)| {
            let shared = head.shared.as_ref().expect("every head is a shared one");
            shared.for_each_with_prefix(prefix, head.slots, |term, slots| {
                let mut held = 0;
                head.alive(slots, |slot| held += u64::from(!deleted.is_some_and(|deleted| deleted.contains(slot))));
                add(term, None, held);
            });
        };
        for (at, container) in self.containers.iter().enumerate() {
            match &container.data {
                ContainerData::Sealed(segment) => {
                    segment.for_each_term_with_prefix(prefix, |ordinal, term, documents| {
                        let held = if shared_head::broken(4) {
                            0
                        } else {
                            u64::from(
                                documents - settling::settled_count(container.id, container.settled.as_ref(), ordinal),
                            )
                        };
                        add(term, Some((at, ordinal)), held);
                    });
                }
                ContainerData::Frozen(head) => of_head(head, Some(&container.deleted), &mut add),
            }
        }
        of_head(&self.head, None, &mut add);
        if let Some(excess) = &self.excess {
            for (term, place) in &mut found {
                place.held -= excess.get(term).copied().unwrap_or(0);
            }
        }
        let mut terms: Vec<String> = found.keys().cloned().collect();
        terms.sort_unstable();
        places.insert_all(found);
        terms
    }

    /// P29: take up to `most` of the counts merges left off the frequencies, oldest first.
    fn take_off_debt(
        &mut self,
        most: usize,
    ) {
        let mut left = most;
        while let Some(debt) = self.df_debt.first().cloned()
            && left > 0
        {
            let end = debt.len().min(self.df_debt_taken + left);
            left -= end - self.df_debt_taken;
            if !term_table::broken(5) {
                for &(id, count) in &debt[self.df_debt_taken..end] {
                    self.df.bump(id, -i64::from(count));
                }
            }
            self.df_debt_taken = end;
            if end == debt.len() {
                Arc::make_mut(&mut self.df_debt).remove(0);
                self.df_debt_taken = 0;
            }
        }
    }

    /// SPIKE P16: `apply_slots` into the commit's private head. The head's maps are not
    /// touched: only its counters (slots, tokens, documents) and its shared rows. The writer
    /// never freezes the head here; the folder does, once every private head is folded.
    fn apply_private(
        &mut self,
        entity: u64,
        new: Option<Arc<Doc>>,
    ) {
        let mut clock = Instant::now();
        let mut building = self.building.take().unwrap_or_else(|| PrivateHead {
            head: Head {
                rows: self.head.rows.clone(),
                light: term_table::writer_switch(LIGHT_PRIVATE_HEADS),
                ..Head::new(self.head.id)
            },
            dead: DeleteSet::default(),
            deferred: Vec::new(),
            deferred_terms: std::sync::OnceLock::new(),
        });
        // P24: what the old version's frequency changes become.
        let deferring = spike_deferred_deletes();
        let packed = self.document_table.get(entity).map(|packed| self.resolve_entry(packed));
        prof_since(PH_DOCS, &mut clock);
        if let Some(packed) = packed {
            let (home, slot) = ((packed >> 32) as ContainerId, packed & 0xffff_ffff);
            let tokens;
            if home == self.head.id {
                if let Some(old) = building.head.forward.get(slot) {
                    // Written earlier in this commit: undone in place.
                    if !building.head.light {
                        for term in &old.terms {
                            building.head.postings.remove(&term.term, slot);
                            bump_delta(&mut building.head.df_delta, &term.term, -1);
                        }
                    }
                    building.head.forward.remove(slot);
                    tokens = old.tokens;
                } else {
                    let old = self
                        .pending
                        .iter()
                        .rev()
                        .find_map(|private| private.head.forward.get(slot))
                        .or_else(|| self.head.forward.get(slot))
                        .expect("a slot of the head is in the head or a private head");
                    match deferring {
                        0 => {
                            for term in &old.terms {
                                bump_delta(&mut building.head.df_delta, &term.term, -1);
                            }
                        }
                        DEFERRED_EXACT => building.deferred.push(Deferred::Document(old.clone())),
                        // Taken off when the fold removes it from the head.
                        _ => {}
                    }
                    building.dead.insert(slot);
                    tokens = old.tokens;
                }
                self.head.tokens -= tokens as usize;
                self.head.documents -= 1;
                prof_since(PH_TERMS_DEC, &mut clock);
            } else {
                let at = self.container_slot(home).expect("the entity map names a container");
                let container = &mut Arc::make_mut(&mut self.containers)[at];
                prof_since(PH_DELETE, &mut clock);
                // P24, stale: taken off when a merge drops it.
                match &container.data {
                    ContainerData::Frozen(head) => {
                        let old = head.forward.get(slot).expect("frozen document has a record");
                        match deferring {
                            0 => {
                                for term in &old.terms {
                                    bump_delta(&mut building.head.df_delta, &term.term, -1);
                                }
                            }
                            DEFERRED_EXACT => building.deferred.push(Deferred::Document(old.clone())),
                            _ => {}
                        }
                        tokens = old.tokens;
                    }
                    ContainerData::Sealed(segment) => {
                        match deferring {
                            0 => segment.for_each_doc_term(slot, |term| bump_delta(&mut building.head.df_delta, term, -1)),
                            DEFERRED_EXACT => building.deferred.push(Deferred::Segment(segment.clone(), slot)),
                            _ => {}
                        }
                        tokens = segment.rows()[slot as usize].tokens;
                    }
                }
                prof_since(PH_TERMS_DEC, &mut clock);
                container.deleted.insert(slot);
                container.live_documents -= 1;
                prof_since(PH_DELETE, &mut clock);
            }
            if new.is_none() {
                self.document_table.remove(entity);
            }
            self.live_documents -= 1;
            self.total_tokens -= u64::from(tokens);
            prof_since(PH_DOCS, &mut clock);
        }
        if let Some(document) = new {
            let slot = self.head.slots;
            self.head.slots += 1;
            if !building.head.light {
                for term in &document.terms {
                    building.head.postings.insert(&term.term, slot);
                }
                prof_since(PH_POST_INSERT, &mut clock);
                for term in &document.terms {
                    bump_delta(&mut building.head.df_delta, &term.term, 1);
                }
            }
            prof_since(PH_TERMS_INC, &mut clock);
            self.document_table.set(entity, (u64::from(self.head.id) << 32) | slot);
            prof_since(PH_DOCS, &mut clock);
            self.head.rows.set(
                slot,
                Row {
                    entity,
                    maximum_frequency: document.max_freq,
                    tokens: document.tokens,
                },
            );
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.live_documents += 1;
            self.total_tokens += u64::from(document.tokens);
            building.head.forward.insert(slot, document);
            prof_since(PH_FORWARD, &mut clock);
        }
        self.building = Some(building);
    }

    /// P16: the slots of the head that a private head has killed (any of them: a slot is killed
    /// once, by a commit newer than the one that wrote it).
    pub fn pending_dead(&self) -> Vec<&DeleteSet> {
        self.pending.iter().map(|private| &private.dead).collect()
    }

    /// P8: the live documents' entities in document order: the containers in their order, each
    /// by slot, the active head last.
    pub fn entities_in_document_order(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.live_documents as usize);
        let of_head = |head: &Head<B>, deleted: Option<&DeleteSet>, out: &mut Vec<u64>| {
            for (slot, _) in head.documents_by_slot() {
                if !deleted.is_some_and(|deleted| deleted.contains(slot)) {
                    out.push(head.rows.get(slot).entity);
                }
            }
        };
        for container in self.containers.iter() {
            match &container.data {
                ContainerData::Frozen(head) => of_head(head, Some(&container.deleted), &mut out),
                ContainerData::Sealed(segment) => {
                    for (slot, row) in segment.rows().iter().enumerate() {
                        if row.entity != NO_ENTITY && !container.deleted.contains(slot as u64) {
                            out.push(row.entity);
                        }
                    }
                }
            }
        }
        // P16: the head, then the private heads, less the slots a private head killed.
        let dead = self.pending_dead();
        let killed = |slot: u64| dead.iter().any(|set| set.contains(slot));
        for head in std::iter::once(&self.head).chain(self.pending.iter().map(|private| &private.head)) {
            for (slot, _) in head.documents_by_slot() {
                if !killed(slot) {
                    out.push(self.head.rows.get(slot).entity);
                }
            }
        }
        out
    }

    /// P8: panics unless every live document is where the entity map says, exactly once.
    pub fn check_slots(&self) {
        let order = self.entities_in_document_order();
        assert_eq!(order.len() as u64, self.live_documents, "live documents against the tables");
        let mut seen = HashSet::with_capacity(order.len());
        for &entity in &order {
            assert!(seen.insert(entity), "entity {entity} is live in two slots");
            let packed = self.resolve_entry(self.document_table.get(entity).expect("live entity is in the map"));
            let (home, slot) = ((packed >> 32) as ContainerId, packed & 0xffff_ffff);
            let held = if home == self.head.id {
                self.head.rows.get(slot).entity
            } else {
                let container = &self.containers[self.container_slot(home).expect("mapped container")];
                assert!(!container.deleted.contains(slot), "the map names a dead slot");
                match &container.data {
                    ContainerData::Frozen(head) => head.rows.get(slot).entity,
                    ContainerData::Sealed(segment) => segment.rows()[slot as usize].entity,
                }
            };
            assert_eq!(held, entity, "the map's slot holds another entity");
        }
        for container in self.containers.iter() {
            let held = match &container.data {
                ContainerData::Frozen(head) => head.documents as u64,
                ContainerData::Sealed(segment) => {
                    segment.rows().iter().filter(|row| row.entity != NO_ENTITY).count() as u64
                }
            };
            assert_eq!(container.live_documents, held - container.deleted.len(), "live count of a container");
        }
    }

    /// As `apply`, handing the term table one batch of df changes and the head's postings one
    /// batch of removes and adds, per document.
    fn apply_batched(
        &mut self,
        id: u64,
        new: Option<Arc<Doc>>,
        container_ids: &AtomicU32,
    ) {
        let mut deltas: Vec<(super::Term, i64)> = Vec::new();
        let mut removes: Vec<(super::Term, u64)> = Vec::new();
        let mut adds: Vec<(super::Term, u64)> = Vec::new();
        let mut clock = Instant::now();
        let packed = self.document_table.get(id);
        prof_since(PH_DOCS, &mut clock);
        if let Some(packed) = packed {
            let home = self.resolve_home((packed >> 32) as ContainerId);
            let tokens;
            if home == self.head.id {
                let old = self.head.forward.get(id).expect("head document has a forward record");
                for term in &old.terms {
                    removes.push((term.term.clone(), id));
                    deltas.push((term.term.clone(), -1));
                }
                self.head.forward.remove(id);
                self.head.tokens -= old.tokens as usize;
                self.head.documents -= 1;
                tokens = old.tokens;
                prof_since(PH_FORWARD, &mut clock);
            } else {
                let slot = self.container_slot(home).expect("resolved home is a container");
                let container = &mut Arc::make_mut(&mut self.containers)[slot];
                prof_since(PH_DELETE, &mut clock);
                match &container.data {
                    ContainerData::Frozen(head) => {
                        let old = head.forward.get(id).expect("frozen document has a record");
                        for term in &old.terms {
                            deltas.push((term.term.clone(), -1));
                        }
                        tokens = old.tokens;
                    }
                    ContainerData::Sealed(segment) => {
                        segment.for_each_doc_term(id, |term| deltas.push((super::Term::from(term), -1)));
                        tokens = segment.document_statistics(id).expect("segment holds it").1;
                    }
                }
                // The walk of the old document's term list (the df change itself is in the batch).
                prof_since(PH_TERMS_DEC, &mut clock);
                container.deleted.insert(id);
                container.live_documents -= 1;
                prof_since(PH_DELETE, &mut clock);
            }
            self.document_table.remove(id);
            self.live_documents -= 1;
            self.total_tokens -= u64::from(tokens);
            prof_since(PH_DOCS, &mut clock);
        }
        if let Some(document) = new {
            for term in &document.terms {
                adds.push((term.term.clone(), id));
                deltas.push((term.term.clone(), 1));
            }
            self.document_table.set(id, pack_home(self.head.id, document.max_freq));
            prof_since(PH_DOCS, &mut clock);
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.live_documents += 1;
            self.total_tokens += u64::from(document.tokens);
            self.head.forward.insert(id, document);
            prof_since(PH_FORWARD, &mut clock);
        }
        self.terms.bump_all(deltas);
        prof_since(PH_TERMS_INC, &mut clock);
        self.head.postings.apply_all(removes, adds);
        prof_since(PH_POST_INSERT, &mut clock);
        if self.head.tokens >= self.seal_tokens {
            self.freeze(container_ids);
        }
    }

    /// Set the head aside as a frozen container and start an empty one. O(1) plus the insert
    /// into the container list: the head's documents already carry its id as their home.
    pub fn freeze(
        &mut self,
        container_ids: &AtomicU32,
    ) {
        if self.head.documents == 0 {
            if self.head.shared.is_some() && self.head.slots > 0 {
                // P30: every document it was given is dead, and nothing names it any more.
                self.head = Head::new(container_ids.fetch_add(1, Ordering::Relaxed));
            }
            return;
        }
        let next = Head::new(container_ids.fetch_add(1, Ordering::Relaxed));
        let frozen = std::mem::replace(&mut self.head, next);
        self.head.dictionary.clone_from(&frozen.dictionary);
        let container = Container {
            id: frozen.id,
            live_documents: frozen.documents as u64,
            data: ContainerData::Frozen(Arc::new(frozen)),
            deleted: DeleteSet::default(),
            settled: None,
        };
        let containers = Arc::make_mut(&mut self.containers);
        if spike_slots() {
            // The newest documents: last in document order.
            containers.push(container);
            return;
        }
        let at = containers.partition_point(|existing| existing.id < container.id);
        containers.insert(at, container);
    }

    /// Take a maintenance result. Changes where documents live and nothing a reader can see
    /// (D4): the term table, `live_documents` and `total_tokens` are not touched. Valid on the
    /// published version and on a writer's fork alike, which is what makes it the rebase.
    pub fn apply_maintenance(
        &mut self,
        result: &MaintenanceResult<B>,
    ) {
        match result {
            MaintenanceResult::Sealed { container, segment, folded, settling } => {
                let slot = self.container_slot(*container).expect("sealed container exists");
                let entry = &mut Arc::make_mut(&mut self.containers)[slot];
                let ContainerData::Frozen(head) = &entry.data else {
                    panic!("sealed twice");
                };
                // The head's frequency changes move into the table in the same step that stops
                // the head being counted as a frozen one.
                if spike_delta_terms() {
                    match folded {
                        Some((terms, onto)) if *onto == self.terms_sequence => self.terms = terms.clone(),
                        // Another seal folded first: fold here, under the commit lock.
                        _ => {
                            FOLDS_UNDER_LOCK.fetch_add(1, Ordering::Relaxed);
                            fold(&mut self.terms, &head.df_delta);
                        }
                    }
                    self.terms_sequence += 1;
                }
                // Same id, same delete set: documents deleted since the freeze stay deleted.
                entry.data = ContainerData::Sealed(segment.clone());
                if let Some(settling) = settling {
                    self.apply_settling(settling);
                }
            }
            MaintenanceResult::Settled(settling) => {
                self.apply_settling(settling);
            }
            MaintenanceResult::Merged {
                inputs,
                output,
                renumbering,
                moved,
                map,
                dropped_terms,
            } if spike_slots() => {
                // P24: the frequencies stop counting what the merge dropped at the next fold.
                if let Some(dropped) = dropped_terms {
                    Arc::make_mut(&mut self.df_debt).push(dropped.clone());
                }
                // The inputs are neighbours: the output takes their place in the order, and
                // what this version marked in them after the job's snapshot is marked in it.
                let containers = Arc::make_mut(&mut self.containers);
                let mut deleted_since = DeleteSet::default();
                let mut place = None;
                for (input, (id, snapshot)) in inputs.iter().enumerate() {
                    let at = containers
                        .iter()
                        .position(|container| container.id == *id)
                        .expect("merge input exists");
                    assert_eq!(*place.get_or_insert(at), at, "merge inputs are not neighbours in order");
                    let container = containers.remove(at);
                    assert!(
                        container.deleted.is_superset_of(snapshot),
                        "a delete the merge job saw is missing from this version"
                    );
                    for slot in container.deleted.added_since(snapshot) {
                        let new = renumbering[input][slot as usize];
                        assert_ne!(new, DROPPED, "a slot marked after the snapshot was dropped by the merge");
                        deleted_since.insert(u64::from(new));
                    }
                }
                if deleted_since.len() > 0 {
                    super::P24_LATE_DELETE_MERGES.fetch_add(1, Ordering::Relaxed);
                }
                if let Some((output_id, segment)) = output {
                    if let Some(map) = map {
                        // P10: built off the lock for the published version; O(1) here.
                        self.document_table = map.clone();
                    } else if spike_map_remap() {
                        // P10 B: O(inputs); entries naming an input are translated on lookup.
                        let remaps = Arc::make_mut(&mut self.remaps);
                        for (input, (id, _)) in inputs.iter().enumerate() {
                            remaps.insert(*id, (*output_id, renumbering[input].clone()));
                        }
                    } else {
                        let started = Instant::now();
                        let mut rewritten = 0u64;
                        for &(entity, slot) in moved {
                            if !deleted_since.contains(u64::from(slot)) {
                                self.document_table
                                    .set(entity, (u64::from(*output_id) << 32) | u64::from(slot));
                                rewritten += 1;
                            }
                        }
                        MAP_REWRITES.fetch_add(rewritten, Ordering::Relaxed);
                        MAP_REWRITE_NANOSECONDS
                            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    containers.insert(
                        place.expect("a merge has inputs"),
                        Container {
                            id: *output_id,
                            data: ContainerData::Sealed(segment.clone()),
                            live_documents: moved.len() as u64 - deleted_since.len(),
                            settled: settling::broken(2).then(|| {
                                Arc::new(Settled::without_counts(deleted_since.clone()))
                            }),
                            deleted: deleted_since,
                        },
                    );
                }
            }
            MaintenanceResult::Merged { inputs, output, .. } => {
                // What this version deleted from the inputs after the job's snapshot.
                let mut deleted_since = DeleteSet::default();
                let containers = Arc::make_mut(&mut self.containers);
                for (input, snapshot) in inputs {
                    let slot = containers
                        .binary_search_by_key(input, |container| container.id)
                        .expect("merge input exists");
                    let container = containers.remove(slot);
                    assert!(
                        container.deleted.is_superset_of(snapshot),
                        "a delete the merge job saw is missing from this version"
                    );
                    for id in container.deleted.added_since(snapshot) {
                        deleted_since.insert(id);
                    }
                }
                let input_ids: Vec<ContainerId> = inputs.iter().map(|(id, _)| *id).collect();
                if let Some((output_id, segment)) = output {
                    let live_documents = segment.document_ids().len() as u64 - deleted_since.len();
                    match self.home_update {
                        HomeUpdate::RewriteDocumentTable => {
                            for &id in segment.document_ids() {
                                if !deleted_since.contains(id) {
                                    let (maximum_frequency, _) =
                                        segment.document_statistics(id).expect("held");
                                    self.document_table
                                        .set(id, pack_home(*output_id, maximum_frequency));
                                }
                            }
                        }
                        HomeUpdate::Alias => {
                            let aliases = Arc::make_mut(&mut self.aliases);
                            for target in aliases.values_mut() {
                                if input_ids.contains(target) {
                                    *target = *output_id;
                                }
                            }
                            for &input in &input_ids {
                                aliases.insert(input, *output_id);
                            }
                        }
                    }
                    let container = Container {
                        id: *output_id,
                        data: ContainerData::Sealed(segment.clone()),
                        deleted: deleted_since,
                        live_documents,
                        settled: None,
                    };
                    let at = containers.partition_point(|existing| existing.id < container.id);
                    containers.insert(at, container);
                } else if self.home_update == HomeUpdate::Alias {
                    // Nothing survived, so no live document names the inputs or their aliases.
                    Arc::make_mut(&mut self.aliases)
                        .retain(|_, target| !input_ids.contains(target));
                }
            }
        }
        self.maintenance_sequence += 1;
    }

    /// P31: give each container its settled deletes. A container a merge took away is passed over:
    /// its deletes are the output's, unsettled.
    fn apply_settling(
        &mut self,
        settling: &Settling,
    ) {
        let containers = Arc::make_mut(&mut self.containers);
        for (id, settled) in &settling.corrections {
            if let Some(container) = containers.iter_mut().find(|container| container.id == *id) {
                debug_assert!(container.deleted.is_superset_of(&settled.through), "settled before it was deleted");
                container.settled = Some(settled.clone());
            }
        }
    }

    /// P31: deletes in sealed segments that the frequencies still count.
    pub fn unsettled(&self) -> u64 {
        self.containers
            .iter()
            .filter(|container| matches!(container.data, ContainerData::Sealed(_)))
            .map(|container| settling::unsettled(&container.deleted, container.settled.as_ref()))
            .sum()
    }

    /// Exact for this version: the table, plus what the head and the frozen heads changed.
    pub fn document_frequency(
        &self,
        term: &str,
    ) -> u64 {
        if self.head.shared.is_some() {
            return self.key_place(term).held;
        }
        if df_array_on() {
            // P19: the array, plus what the private heads not yet folded changed.
            let mut held = self.dictionary.id(term).map_or(0, |id| self.df.get(id)) as i64;
            for private in self.pending.iter() {
                held += private.head.df_delta.get(term).copied().unwrap_or(0) + private.head.light_holding(term);
                // P24, exact: the documents this private head deferred are not counted any more.
                held -= i64::from(private.deferred_holding(term));
            }
            return held.max(0) as u64;
        }
        let base = self.terms.df(term);
        if !spike_delta_terms() {
            return base;
        }
        let mut held = base as i64 + self.head.df_delta.get(term).copied().unwrap_or(0);
        for container in self.containers.iter() {
            if let ContainerData::Frozen(head) = &container.data {
                held += head.df_delta.get(term).copied().unwrap_or(0);
            }
        }
        for private in self.pending.iter() {
            held += private.head.df_delta.get(term).copied().unwrap_or(0) + private.head.light_holding(term);
        }
        held.max(0) as u64
    }

    /// The terms starting with `prefix` that only a head's changes know (a superset: a term
    /// whose changes sum to zero is listed too).
    pub fn delta_terms_with_prefix(
        &self,
        prefix: &str,
    ) -> Vec<String> {
        let mut terms = Vec::new();
        if !spike_delta_terms() {
            return terms;
        }
        if df_array_on() {
            // P19: every term the store has seen, and the private heads' new ones (below).
            terms.extend(self.dictionary.with_prefix(prefix));
        }
        let mut take = |delta: &imbl::OrdMap<Term, i64>| {
            terms.extend(
                delta
                    .range(Term::from(prefix)..)
                    .take_while(|(term, _)| term.starts_with(prefix))
                    .map(|(term, _)| term.to_string()),
            );
        };
        if !df_array_on() {
            take(&self.head.df_delta);
            for container in self.containers.iter() {
                if let ContainerData::Frozen(head) = &container.data {
                    take(&head.df_delta);
                }
            }
        }
        for private in self.pending.iter() {
            take(&private.head.df_delta);
        }
        for private in self.pending.iter().filter(|private| private.head.light) {
            private.head.forward.for_each(|_, document| {
                let from = document.terms.partition_point(|held| held.term.as_str() < prefix);
                let with_prefix = document.terms[from..].iter().take_while(|held| held.term.starts_with(prefix));
                terms.extend(with_prefix.map(|held| held.term.to_string()));
            });
        }
        terms
    }

    fn head_postings(
        head: &Head<B>,
        deleted: Option<&DeleteSet>,
        term: &str,
        out: &mut Vec<Posting>,
    ) {
        let mut ids = Vec::new();
        head.posting_ids(term, &mut ids);
        for id in ids {
            if deleted.is_some_and(|deleted| deleted.contains(id)) {
                continue;
            }
            let document = head.document(id).expect("head posting has a forward record");
            let at = document
                .terms
                .binary_search_by(|candidate| candidate.term.as_str().cmp(term))
                .expect("posting's term is in its document");
            out.push(Posting {
                document: id,
                frequency: document.terms[at].freq,
                maximum_frequency: document.max_freq,
                positions: document.terms[at].positions.to_vec(),
            });
        }
    }

    /// SPIKE P24, stale frequencies: per term of `terms`, how many deleted documents the
    /// containers still hold (a merge has not dropped them yet). With no private head and no
    /// debt left, the stale frequency is the exact one plus this.
    pub fn dead_held_holding(
        &self,
        terms: &[&str],
    ) -> Vec<u64> {
        let at: std::collections::HashMap<&str, usize> = terms.iter().enumerate().map(|(i, term)| (*term, i)).collect();
        let mut counts = vec![0u64; terms.len()];
        let mut count = |term: &str| {
            if let Some(&i) = at.get(term) {
                counts[i] += 1;
            }
        };
        let none = DeleteSet::default();
        for container in self.containers.iter() {
            // P31: the settled ones are not counted any more.
            let settled = container.settled.as_ref().map_or(&none, |settled| &settled.through);
            for slot in container.deleted.added_since(settled) {
                match &container.data {
                    // P30: the frequency leaves these out already.
                    ContainerData::Frozen(head) if head.shared.is_some() => {}
                    ContainerData::Frozen(head) => {
                        if let Some(document) = head.document(slot) {
                            document.terms.iter().for_each(|term| count(&term.term));
                        }
                    }
                    ContainerData::Sealed(segment) => segment.for_each_doc_term(slot, &mut count),
                }
            }
        }
        counts
    }

    /// SPIKE P24: deleted documents the containers still hold, and all the documents they hold.
    pub fn dead_held(&self) -> (u64, u64) {
        let mut dead = 0;
        let mut held = 0;
        for container in self.containers.iter() {
            dead += container.deleted.len();
            held += container.live_documents + container.deleted.len();
        }
        (dead, held)
    }

    /// Every live document holding `term`, ascending by id.
    pub fn postings(
        &self,
        term: &str,
    ) -> Vec<Posting> {
        let mut out = Vec::new();
        for container in self.containers.iter() {
            match &container.data {
                ContainerData::Frozen(head) => {
                    Self::head_postings(head, Some(&container.deleted), term, &mut out);
                }
                ContainerData::Sealed(segment) => {
                    segment.for_each_posting_with_positions(
                        term,
                        |id, frequency, maximum_frequency, positions| {
                            if !container.deleted.contains(id) {
                                out.push(Posting {
                                    document: id,
                                    frequency,
                                    maximum_frequency,
                                    positions: positions.to_vec(),
                                });
                            }
                        },
                    );
                }
            }
        }
        Self::head_postings(&self.head, None, term, &mut out);
        out.sort_unstable_by_key(|posting| posting.document);
        out
    }

    /// Count of live documents holding `term`, without decoding positions.
    pub fn count_postings(
        &self,
        term: &str,
    ) -> u64 {
        let mut count = 0u64;
        let mut ids = Vec::new();
        for container in self.containers.iter() {
            match &container.data {
                ContainerData::Frozen(head) => {
                    ids.clear();
                    head.posting_ids(term, &mut ids);
                    count += ids.iter().filter(|id| !container.deleted.contains(**id)).count() as u64;
                }
                ContainerData::Sealed(segment) => segment.for_each_posting(term, |id, _, _| {
                    if !container.deleted.contains(id) {
                        count += 1;
                    }
                }),
            }
        }
        ids.clear();
        self.head.posting_ids(term, &mut ids);
        count + ids.len() as u64
    }

    /// The live document ids of every place a document can be, the active head last.
    pub fn live_documents_by_container(&self) -> Vec<(ContainerId, Vec<u64>)> {
        let mut out = Vec::new();
        for container in self.containers.iter() {
            let ids: Vec<u64> = match &container.data {
                ContainerData::Frozen(head) => {
                    head.documents_by_slot().into_iter().map(|(id, _)| id).collect()
                }
                ContainerData::Sealed(segment) => segment.document_ids().to_vec(),
            };
            out.push((
                container.id,
                ids.into_iter().filter(|id| !container.deleted.contains(*id)).collect(),
            ));
        }
        out.push((
            self.head.id,
            self.head.documents_by_slot().into_iter().map(|(id, _)| id).collect(),
        ));
        out
    }

    pub fn segment_bytes(&self) -> usize {
        self.containers
            .iter()
            .map(|container| {
                container.deleted.heap_bytes()
                    + match &container.data {
                        ContainerData::Sealed(segment) => segment.heap_bytes(),
                        ContainerData::Frozen(_) => 0,
                    }
            })
            .sum()
    }
}

// ---- off-lock jobs ---------------------------------------------------------------------------

pub struct MergeInput {
    pub container: ContainerId,
    pub segment: Arc<Segment>,
    pub deleted: DeleteSet,
}

pub enum MaintenanceJob<B: Backend> {
    Seal {
        container: ContainerId,
        head: Arc<Head<B>>,
        /// P7: the term table when the job was taken, with its `terms_sequence`.
        terms: Option<(B::Terms, u64)>,
    },
    Merge {
        inputs: Vec<MergeInput>,
        output: ContainerId,
        /// P24, stale frequencies: the term ids, to count what the merge drops.
        dictionary: Option<Arc<TermDictionary>>,
    },
}

impl<B: Backend> MaintenanceJob<B> {
    /// The heavy work. Holds no lock and reads only immutable data.
    pub fn run(self) -> MaintenanceResult<B> {
        match self {
            Self::Seal { container, head, terms } => {
                // Every document of the head as it froze; later deletes stay in the delete set.
                let documents = head.documents_by_slot();
                let segment = if spike_slots() {
                    // Slots stay as the head handed them out, so the entity map needs no change;
                    // a slot whose document left the head keeps an empty row until a merge.
                    let mut rows = vec![
                        Row {
                            entity: NO_ENTITY,
                            maximum_frequency: 0,
                            tokens: 0,
                        };
                        head.slots as usize
                    ];
                    for (slot, _) in &documents {
                        rows[*slot as usize] = head.rows.get(*slot);
                    }
                    Segment::build_slots(rows, documents.iter().map(|(slot, document)| (*slot, &**document)))
                } else {
                    Segment::build(documents.iter().map(|(id, document)| (*id, &**document)))
                };
                let folded = terms.map(|(mut table, onto)| {
                    fold(&mut table, &head.df_delta);
                    (table, onto)
                });
                MaintenanceResult::Sealed {
                    container,
                    segment: Arc::new(segment),
                    folded,
                    settling: None,
                }
            }
            Self::Merge { inputs, output, dictionary } => {
                // P24: the deleted documents the merge drops, counted by term id.
                let dropped_terms = dictionary.map(|dictionary| {
                    let mut counts: std::collections::HashMap<u32, u32, rustc_hash::FxBuildHasher> = Default::default();
                    for input in &inputs {
                        for slot in input.deleted.added_since(&DeleteSet::default()) {
                            input.segment.for_each_doc_term(slot, |term| {
                                *counts.entry(dictionary.id(term).expect("a held term has an id")).or_insert(0) += 1;
                            });
                        }
                    }
                    let mut counts: Vec<(u32, u32)> = counts.into_iter().collect();
                    counts.sort_unstable();
                    Arc::new(counts)
                });
                let borrowed: Vec<(&Segment, &DeleteSet)> = inputs
                    .iter()
                    .map(|input| (&*input.segment, &input.deleted))
                    .collect();
                let (merged, renumbering) = Segment::merge_renumbering(&borrowed);
                let mut moved: Vec<(u64, u32)> = Vec::new();
                if spike_slots()
                    && let Some(segment) = &merged
                {
                    moved.extend(segment.rows().iter().enumerate().map(|(slot, row)| (row.entity, slot as u32)));
                    // By entity, so the commit walks the map forward.
                    moved.sort_unstable();
                }
                MaintenanceResult::Merged {
                    dropped_terms,
                    renumbering: renumbering.into_iter().map(Arc::new).collect(),
                    moved,
                    map: None,
                    output: merged.map(|segment| (output, Arc::new(segment))),
                    inputs: inputs
                        .into_iter()
                        .map(|input| (input.container, input.deleted))
                        .collect(),
                }
            }
        }
    }
}

/// A sealed container a merge may take.
#[derive(Clone, Copy, Debug)]
pub struct MergeCandidate {
    /// Where the container is in the version's list (P8: its place in document order).
    pub position: usize,
    pub container: ContainerId,
    pub documents: u64,
    pub live_documents: u64,
}

// ---- spike P4: a size-tiered merge policy ------------------------------------------------------

/// Segments are put in levels by their live document count: level 0 below
/// `floor_documents * k`, level `l` in `[floor * k^l, floor * k^(l+1))`. When a level holds `k`
/// idle segments, the `k` oldest are merged into one, which lands `k` times larger, so in the
/// next level. With `floor` set to a seal's documents over `sqrt(k)`, a fresh seal sits in the
/// (logarithmic) middle of level 0 and a merge of `k` level-`l` segments in the middle of
/// level `l + 1`.
///
/// Dead documents (not designed, only what this spike does): the level is by *live* documents,
/// so a segment that loses documents sinks to lower levels and is rewritten by their merges;
/// and a segment more than `dead_percent` dead is rewritten alone when no level is full.
#[derive(Clone, Copy, Debug)]
pub struct Tiered {
    pub k: usize,
    pub floor_documents: u64,
    pub dead_percent: u64,
}

/// Why `Tiered::select` chose what it chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeReason {
    Level(u32),
    Dead,
}

impl Tiered {
    pub fn level(
        &self,
        live_documents: u64,
    ) -> u32 {
        let mut level = 0;
        let mut bound = self.floor_documents.max(1) * self.k as u64;
        while live_documents >= bound {
            level += 1;
            bound = bound.saturating_mul(self.k as u64);
        }
        level
    }

    pub fn select(
        &self,
        candidates: &[MergeCandidate],
    ) -> Option<(MergeReason, Vec<ContainerId>)> {
        let mut by_level: BTreeMap<u32, Vec<ContainerId>> = BTreeMap::new();
        for candidate in candidates {
            by_level.entry(self.level(candidate.live_documents)).or_default().push(candidate.container);
        }
        // The lowest full level first: its merge is the cheapest and seals feed it fastest.
        for (level, mut members) in by_level {
            if members.len() >= self.k {
                members.sort_unstable();
                members.truncate(self.k);
                return Some((MergeReason::Level(level), members));
            }
        }
        self.select_dead(candidates)
    }

    fn select_dead(
        &self,
        candidates: &[MergeCandidate],
    ) -> Option<(MergeReason, Vec<ContainerId>)> {
        candidates
            .iter()
            .find(|candidate| {
                (candidate.documents - candidate.live_documents) * 100
                    > candidate.documents * self.dead_percent
            })
            .map(|candidate| (MergeReason::Dead, vec![candidate.container]))
    }

    /// P8: as [`Self::select`] when a merge may only take neighbours in document order. A level
    /// is full when `k` idle segments of it stand next to one another (`candidates` are in list
    /// order, and two are neighbours when their positions follow); the first `k` of the lowest
    /// such run are merged, and the output takes their place.
    pub fn select_neighbours(
        &self,
        candidates: &[MergeCandidate],
    ) -> Option<(MergeReason, Vec<ContainerId>)> {
        let mut best: Option<(u32, usize)> = None;
        let mut start = 0;
        while start < candidates.len() {
            let level = self.level(candidates[start].live_documents);
            let mut end = start + 1;
            while end < candidates.len()
                && candidates[end].position == candidates[end - 1].position + 1
                && self.level(candidates[end].live_documents) == level
            {
                end += 1;
            }
            if end - start >= self.k && best.is_none_or(|(lowest, _)| level < lowest) {
                best = Some((level, start));
            }
            start = end;
        }
        if let Some((level, start)) = best {
            let members = candidates[start..start + self.k].iter().map(|candidate| candidate.container).collect();
            return Some((MergeReason::Level(level), members));
        }
        self.select_dead(candidates)
    }
}

// ---- the store -------------------------------------------------------------------------------

type MaintenanceObserver<B> =
    Box<dyn Fn(&Version<B>, &Version<B>, &MaintenanceResult<B>) + Send + Sync>;

struct CommitState<B: Backend> {
    /// Maintenance results since the current writer forked, oldest first, by the
    /// `maintenance_sequence` they produced.
    log: Vec<(u64, Arc<MaintenanceResult<B>>)>,
    /// Containers some job holds.
    in_flight: HashSet<ContainerId>,
    observer: Option<MaintenanceObserver<B>>,
    /// P10: entities whose map entry a published commit changed while a rewrite was in progress,
    /// in commit order; `map_log[i]` is entry `map_log_base + i`. Emptied when no rewrite is.
    map_log: Vec<u64>,
    map_log_base: u64,
    /// P10: merges rewriting the map off the lock right now.
    rewriters: usize,
    /// P12: merges that closed the gate ([`CAP_GATE`]); writers' commits wait while any has.
    gates: usize,
}

#[derive(Default)]
pub struct Metrics {
    pub writer_commits: AtomicU64,
    pub rebased_commits: AtomicU64,
    pub rebased_results: AtomicU64,
    pub seal_commits: AtomicU64,
    pub merge_commits: AtomicU64,
    /// Longest the commit lock was held by a maintenance commit, nanoseconds.
    pub longest_maintenance_hold: AtomicU64,
    /// Longest a writer's commit spent rebasing, nanoseconds.
    pub longest_rebase: AtomicU64,
    /// P4: longest drop of a writer's fork during a replay rebase, nanoseconds, and how many
    /// took over 0.5 ms.
    pub longest_fork_drop: AtomicU64,
    pub slow_fork_drops: AtomicU64,
}

pub struct Store<B: Backend> {
    published: ArcSwap<Version<B>>,
    commit: Mutex<CommitState<B>>,
    /// The engine serialises writers; this stands in for that.
    writer: Mutex<()>,
    container_ids: AtomicU32,
    rebase: RebaseStrategy,
    pub metrics: Metrics,
    /// P12: signalled when a gate opens.
    gate_opened: std::sync::Condvar,
    /// P12: the last writer commit's timeline.
    pub timeline: Mutex<CommitTimeline>,
    /// P16: signalled under the commit lock when a fold took private heads away.
    folded: std::sync::Condvar,
    /// P16: one folder at a time.
    fold_lock: Mutex<()>,
    /// P31: held from reading the version to settle to publishing the counts.
    settle_lock: Mutex<()>,
    /// P31: when the newest complete settling read its version.
    last_settling: Mutex<Option<Instant>>,
    /// P31, measurement only.
    pub settle_publishes: Mutex<Vec<settling::Publish>>,
}

/// A writer's fork of the version that was published when it began.
pub struct Transaction<'store, B: Backend> {
    store: &'store Store<B>,
    pub version: Version<B>,
    /// The last write per document, for `RebaseStrategy::ReplayChanges`.
    changes: BTreeMap<u64, Option<Arc<Doc>>>,
    froze_explicitly: bool,
    _writer: MutexGuard<'store, ()>,
}

impl<B: Backend> Transaction<'_, B> {
    pub fn apply(
        &mut self,
        id: u64,
        new: Option<Arc<Doc>>,
    ) {
        if self.store.rebase == RebaseStrategy::ReplayChanges {
            let mut phase = Instant::now();
            self.changes.insert(id, new.clone());
            prof_since(PH_FORK, &mut phase);
        }
        self.version.apply(id, new, &self.store.container_ids);
    }

    pub fn freeze(&mut self) {
        self.froze_explicitly = true;
        self.version.freeze(&self.store.container_ids);
    }
}

impl<B: Backend> Store<B> {
    /// An index over `documents` (strictly ascending ids), built as one sealed segment.
    pub fn new(
        documents: &[(u64, Arc<Doc>)],
        seal_tokens: usize,
        home_update: HomeUpdate,
    ) -> Self {
        let container_ids = AtomicU32::new(0);
        let mut version = Version::<B> {
            commit_sequence: 0,
            maintenance_sequence: 0,
            live_documents: 0,
            total_tokens: 0,
            terms: Default::default(),
            terms_sequence: 0,
            document_table: Default::default(),
            head: Head::new(0),
            containers: Arc::default(),
            aliases: Arc::default(),
            seal_tokens,
            home_update,
            remaps: Arc::default(),
            pending: Arc::default(),
            building: None,
            df: DfArray::default(),
            dictionary: Arc::default(),
            df_debt: Arc::default(),
            df_debt_taken: 0,
            excess: None,
        };
        if df_array_on() {
            for (_, document) in documents {
                for term in &document.terms {
                    let id = version.dictionary.id_or_insert(&term.term);
                    version.df.bump(id, 1);
                }
            }
        }
        if !documents.is_empty() {
            let id = container_ids.fetch_add(1, Ordering::Relaxed);
            let segment = if spike_slots() {
                Segment::build_slots(
                    documents
                        .iter()
                        .map(|(entity, document)| Row {
                            entity: *entity,
                            maximum_frequency: document.max_freq,
                            tokens: document.tokens,
                        })
                        .collect(),
                    documents.iter().enumerate().map(|(slot, (_, document))| (slot as u64, &**document)),
                )
            } else {
                Segment::build(documents.iter().map(|(id, document)| (*id, &**document)))
            };
            version.terms.bulk_load(segment.terms_with_df().collect());
            version.document_table.bulk_load(
                documents
                    .iter()
                    .enumerate()
                    .map(|(slot, (document_id, document))| {
                        if spike_slots() {
                            (*document_id, (u64::from(id) << 32) | slot as u64)
                        } else {
                            (*document_id, pack_home(id, document.max_freq))
                        }
                    })
                    .collect(),
            );
            version.live_documents = documents.len() as u64;
            version.total_tokens =
                documents.iter().map(|(_, document)| u64::from(document.tokens)).sum();
            Arc::make_mut(&mut version.containers).push(Container {
                id,
                data: ContainerData::Sealed(Arc::new(segment)),
                deleted: DeleteSet::default(),
                live_documents: documents.len() as u64,
                settled: None,
            });
        }
        version.head = Head::new(container_ids.fetch_add(1, Ordering::Relaxed));
        if term_table::writer_switch(HEAD_BY_ID) {
            assert!(df_array_on(), "P29: the head's postings by term id need the array's dictionary");
            version.head.dictionary = Some(version.dictionary.clone());
        }
        Self {
            published: ArcSwap::from_pointee(version),
            commit: Mutex::new(CommitState {
                log: Vec::new(),
                in_flight: HashSet::new(),
                observer: None,
                map_log: Vec::new(),
                map_log_base: 0,
                rewriters: 0,
                gates: 0,
            }),
            writer: Mutex::new(()),
            container_ids,
            rebase: RebaseStrategy::ApplyResults,
            metrics: Metrics::default(),
            gate_opened: std::sync::Condvar::new(),
            timeline: Mutex::new(CommitTimeline::default()),
            folded: std::sync::Condvar::new(),
            fold_lock: Mutex::new(()),
            settle_lock: Mutex::new(()),
            last_settling: Mutex::new(None),
            settle_publishes: Mutex::default(),
        }
    }

    /// P4: a store that starts from an existing version (the benchmark builds the corpus once
    /// and runs every workload from a clone of it). `next_container` must be above every id the
    /// version uses.
    pub fn from_version(
        version: Version<B>,
        next_container: ContainerId,
    ) -> Self {
        Self {
            published: ArcSwap::from_pointee(version),
            commit: Mutex::new(CommitState {
                log: Vec::new(),
                in_flight: HashSet::new(),
                observer: None,
                map_log: Vec::new(),
                map_log_base: 0,
                rewriters: 0,
                gates: 0,
            }),
            writer: Mutex::new(()),
            container_ids: AtomicU32::new(next_container),
            rebase: RebaseStrategy::ApplyResults,
            metrics: Metrics::default(),
            gate_opened: std::sync::Condvar::new(),
            timeline: Mutex::new(CommitTimeline::default()),
            folded: std::sync::Condvar::new(),
            fold_lock: Mutex::new(()),
            settle_lock: Mutex::new(()),
            last_settling: Mutex::new(None),
            settle_publishes: Mutex::default(),
        }
    }

    pub fn next_container_id(&self) -> ContainerId {
        self.container_ids.load(Ordering::Relaxed)
    }

    /// P4: how many containers some job holds.
    pub fn in_flight(&self) -> usize {
        self.commit.lock().unwrap().in_flight.len()
    }

    pub fn with_rebase(
        mut self,
        rebase: RebaseStrategy,
    ) -> Self {
        self.rebase = rebase;
        self
    }

    /// Called under the commit lock at every maintenance commit with the version before, the
    /// version after and the result (the tests check D4 here).
    pub fn observe_maintenance(
        &self,
        observer: impl Fn(&Version<B>, &Version<B>, &MaintenanceResult<B>) + Send + Sync + 'static,
    ) {
        self.commit.lock().unwrap().observer = Some(Box::new(observer));
    }

    /// The published version. No lock; the reader keeps it as long as it likes.
    pub fn snapshot(&self) -> Arc<Version<B>> {
        self.published.load_full()
    }

    /// Fork the published version. Blocks while another writer is open.
    pub fn begin(&self) -> Transaction<'_, B> {
        let mut phase = Instant::now();
        let clock = Instant::now();
        let writer = self.writer.lock().unwrap();
        let writer_waited = clock.elapsed();
        let mut state = self.commit.lock().unwrap();
        let lock_waited = clock.elapsed();
        // No writer is open, so nobody needs the older maintenance results any more.
        state.log.clear();
        let version = (**self.published.load()).clone();
        drop(state);
        let cloned = clock.elapsed();
        *self.timeline.lock().unwrap() = CommitTimeline {
            begin_writer_wait: writer_waited.as_nanos() as u64,
            begin_lock_wait: (lock_waited - writer_waited).as_nanos() as u64,
            begin_clone: (cloned - lock_waited).as_nanos() as u64,
            ..CommitTimeline::default()
        };
        prof_since(PH_FORK, &mut phase);
        Transaction {
            store: self,
            version,
            changes: BTreeMap::new(),
            froze_explicitly: false,
            _writer: writer,
        }
    }

    /// Publish the writer's fork, on top of every maintenance commit published since it forked.
    pub fn commit(
        &self,
        transaction: Transaction<'_, B>,
    ) -> Arc<Version<B>> {
        let Transaction {
            mut version,
            changes,
            froze_explicitly,
            _writer,
            ..
        } = transaction;
        let waiting = Instant::now();
        let mut state = self.commit.lock().unwrap();
        // P12: a merge that reached its cap holds writers back until its map is caught up.
        let mut gate_wait = Duration::ZERO;
        if state.gates > 0 {
            let gated = Instant::now();
            while state.gates > 0 {
                state = self.gate_opened.wait(state).unwrap();
            }
            gate_wait = gated.elapsed();
            let counters = &MAP_CAP_COUNTERS;
            counters.gate_waits.fetch_add(1, Ordering::Relaxed);
            counters.longest_gate_wait.fetch_max(gate_wait.as_nanos() as u64, Ordering::Relaxed);
            counters.gate_wait_nanoseconds.fetch_add(gate_wait.as_nanos() as u64, Ordering::Relaxed);
        }
        // P16: too many private heads waiting for the folder: wait for a fold.
        let most = spike_private_heads() as usize;
        if most > 0 && self.published.load().pending.len() >= most {
            let waiting = Instant::now();
            while self.published.load().pending.len() >= most {
                state = self.folded.wait(state).unwrap();
            }
            let waited = waiting.elapsed().as_nanos() as u64;
            FOLD_COUNTERS.writer_waits.fetch_add(1, Ordering::Relaxed);
            FOLD_COUNTERS.writer_wait_nanoseconds.fetch_add(waited, Ordering::Relaxed);
            FOLD_COUNTERS.longest_writer_wait.fetch_max(waited, Ordering::Relaxed);
        }
        let lock_wait = waiting.elapsed();
        let started = Instant::now();
        let (mut fork_drop, mut replay) = (Duration::ZERO, Duration::ZERO);
        let mut rebased = 0u64;
        if state.rewriters > 0 {
            // P10: a merge is rewriting the map off the lock; tell it which entries moved.
            assert_eq!(self.rebase, RebaseStrategy::ReplayChanges, "the writer's changes are its log");
            state.map_log.extend(changes.keys().copied());
            MAP_OFF_LOCK_COUNTERS.logged_writer_commits.fetch_add(1, Ordering::Relaxed);
        }
        match self.rebase {
            RebaseStrategy::ApplyResults => {
                for (sequence, result) in &state.log {
                    if *sequence > version.maintenance_sequence {
                        assert_eq!(*sequence, version.maintenance_sequence + 1, "gap in the log");
                        assert!(
                            !matches!(&**result, MaintenanceResult::Merged { map: Some(_), .. }),
                            "P10: a map built off the lock replaces the fork's; rebase by replay"
                        );
                        version.apply_maintenance(result);
                        rebased += 1;
                    }
                }
            }
            RebaseStrategy::ReplayChanges => {
                let published = self.published.load();
                rebased = published.maintenance_sequence - version.maintenance_sequence;
                if rebased > 0 {
                    assert_eq!(published.commit_sequence, version.commit_sequence);
                    // P4: time what dropping the fork frees. The fork can hold the last
                    // reference to a frozen head a seal just replaced.
                    let fork = std::mem::replace(&mut version, (**published).clone());
                    let dropping = Instant::now();
                    // P13: with the reclaimer on, the fork is freed on its thread.
                    retire(fork);
                    fork_drop = dropping.elapsed();
                    let replaying = Instant::now();
                    let took = fork_drop.as_nanos() as u64;
                    self.metrics.longest_fork_drop.fetch_max(took, Ordering::Relaxed);
                    if took > 500_000 {
                        self.metrics.slow_fork_drops.fetch_add(1, Ordering::Relaxed);
                    }
                    for (id, new) in changes {
                        version.apply(id, new, &self.container_ids);
                    }
                    if froze_explicitly {
                        version.freeze(&self.container_ids);
                    }
                    replay = replaying.elapsed();
                }
            }
        }
        assert_eq!(
            version.maintenance_sequence,
            self.published.load().maintenance_sequence,
            "the fork missed a maintenance commit"
        );
        version.commit_sequence += 1;
        // P16: the commit's private head joins the version's.
        if let Some(private) = version.building.take() {
            Arc::make_mut(&mut version.pending).push(Arc::new(private));
            FOLD_COUNTERS.most_pending.fetch_max(version.pending.len() as u64, Ordering::Relaxed);
        }
        let mut phase = Instant::now();
        let publishing = Instant::now();
        let version = Arc::new(version);
        let replaced = self.published.swap(version.clone());
        drop(state);
        let published = publishing.elapsed();
        prof_since(PH_PUBLISH, &mut phase);
        let retiring = Instant::now();
        retire_if(replaced, rebased > 0);
        let retired = retiring.elapsed();
        prof_since(PH_RETIRE, &mut phase);
        {
            let mut timeline = self.timeline.lock().unwrap();
            timeline.commit_lock_wait = lock_wait.as_nanos() as u64;
            timeline.gate_wait = gate_wait.as_nanos() as u64;
            timeline.fork_drop = fork_drop.as_nanos() as u64;
            timeline.replay = replay.as_nanos() as u64;
            timeline.rebased = rebased;
            timeline.publish = published.as_nanos() as u64;
            timeline.retire = retired.as_nanos() as u64;
        }
        self.metrics.writer_commits.fetch_add(1, Ordering::Relaxed);
        if rebased > 0 {
            self.metrics.rebased_commits.fetch_add(1, Ordering::Relaxed);
            self.metrics.rebased_results.fetch_add(rebased, Ordering::Relaxed);
            self.metrics
                .longest_rebase
                .fetch_max(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        version
    }

    /// SPIKE P16: fold the published version's private heads into a fork of its head off the
    /// lock, then publish the head under the lock as a maintenance commit (writers that forked
    /// before it replay their changes). Private heads a writer added meanwhile are folded under
    /// the lock only when the head is due to freeze, since the head cannot be frozen while a
    /// private head still holds some of its slots. `None` when there was nothing to fold.
    pub fn fold(&self) -> Option<usize> {
        let _folder = self.fold_lock.lock().unwrap();
        let version = self.published.load_full();
        if version.pending.is_empty() && version.df_debt.is_empty() {
            return None;
        }
        let clock = Instant::now();
        let taken = version.pending.clone();
        let debts = version.df_debt.clone();
        let mut head = version.head.clone();
        let array = df_array_on();
        let mut df = version.df.clone();
        for private in taken.iter() {
            fold_private(&mut head, private, array.then_some((&mut df, &*version.dictionary)));
        }
        // P24, stale frequencies: what the merges since the last fold dropped.
        for debt in debts.iter() {
            for &(id, count) in debt.iter() {
                df.bump(id, -i64::from(count));
            }
        }
        drop(version);
        let pause = FOLD_PAUSE_MICROSECONDS.load(Ordering::Relaxed);
        if pause > 0 {
            std::thread::sleep(Duration::from_micros(pause));
        }
        let state = self.commit.lock().unwrap();
        let holding = Instant::now();
        let current = self.published.load_full();
        assert!(
            current.pending.len() >= taken.len() && taken.iter().zip(current.pending.iter()).all(|(a, b)| Arc::ptr_eq(a, b)),
            "writers only append private heads"
        );
        assert_eq!(current.head.id, head.id, "only the folder freezes the head");
        assert!(
            current.df_debt.len() >= debts.len() && debts.iter().zip(current.df_debt.iter()).all(|(a, b)| Arc::ptr_eq(a, b)),
            "merges only append debts"
        );
        if current.pending.len() > taken.len() {
            super::P24_FOLDS_OVERTAKEN[0].fetch_add(1, Ordering::Relaxed);
        }
        let mut next = (*current).clone();
        next.df_debt = Arc::new(current.df_debt[debts.len()..].to_vec());
        let mut left: Vec<Arc<PrivateHead<B>>> = current.pending[taken.len()..].to_vec();
        // The writers' counters are the current ones; the maps are the folded ones.
        next.head.forward = head.forward;
        next.head.postings = head.postings;
        next.head.by_id = head.by_id;
        next.head.df_delta = head.df_delta;
        if array {
            // Only the folder changes the array while private heads are on.
            next.df = df;
        }
        let freeze = next.head.tokens >= next.seal_tokens;
        if freeze && !left.is_empty() {
            FOLD_COUNTERS.folded_under_lock.fetch_add(left.len() as u64, Ordering::Relaxed);
            let dictionary = next.dictionary.clone();
            for private in left.drain(..) {
                let df = array.then_some((&mut next.df, &*dictionary));
                fold_private(&mut next.head, &private, df);
            }
        }
        next.pending = Arc::new(left);
        if freeze {
            next.freeze(&self.container_ids);
        }
        assert_eq!(self.rebase, RebaseStrategy::ReplayChanges, "P16: writers replay over a fold");
        next.maintenance_sequence += 1;
        let next = Arc::new(next);
        let before = self.published.swap(next.clone());
        let held = holding.elapsed().as_nanos() as u64;
        self.folded.notify_all();
        drop(state);
        drop((before, current, next));
        let took = clock.elapsed().as_nanos() as u64;
        let counters = &FOLD_COUNTERS;
        counters.folds.fetch_add(1, Ordering::Relaxed);
        counters.folded_heads.fetch_add(taken.len() as u64, Ordering::Relaxed);
        counters.most_folded_at_once.fetch_max(taken.len() as u64, Ordering::Relaxed);
        counters.fold_nanoseconds.fetch_add(took, Ordering::Relaxed);
        counters.longest_fold.fetch_max(took, Ordering::Relaxed);
        counters.longest_fold_hold.fetch_max(held, Ordering::Relaxed);
        Some(taken.len())
    }

    /// P29: take everything merges left off the frequencies, in a commit of its own (a writer does
    /// a part of it per document). Whether there was anything.
    pub fn settle_debt(&self) -> bool {
        if spike_private_heads() > 0 || self.snapshot().df_debt.is_empty() {
            return false;
        }
        let mut transaction = self.begin();
        transaction.version.take_off_debt(usize::MAX);
        self.commit(transaction);
        true
    }

    /// P31: the corrections the published version needs, with those of the head `sealing` is the
    /// segment of. The caller holds the settle lock until they are published.
    fn prepare_settling(
        &self,
        sealing: Option<(ContainerId, &Segment)>,
    ) -> Settling {
        let started = Instant::now();
        let version = self.snapshot();
        let corrections = version
            .containers
            .iter()
            .filter_map(|container| {
                let segment = match (&container.data, sealing) {
                    (ContainerData::Sealed(segment), _) => &**segment,
                    (ContainerData::Frozen(_), Some((id, segment))) if id == container.id => segment,
                    _ => return None,
                };
                let settled = settling::settle(container.id, segment, &container.deleted, container.settled.as_ref())?;
                Some((container.id, settled))
            })
            .collect();
        let took = started.elapsed().as_nanos() as u64;
        settling::COUNTERS.nanoseconds.fetch_add(took, Ordering::Relaxed);
        settling::COUNTERS.longest_nanoseconds.fetch_max(took, Ordering::Relaxed);
        Settling {
            corrections,
            commit_sequence: version.commit_sequence,
            started,
        }
    }

    /// P31: publish `result`, which settles deletes, and note what it settled. Whether every
    /// container it corrects was still there.
    fn commit_settling(
        &self,
        result: MaintenanceResult<B>,
    ) -> (Duration, bool) {
        let (MaintenanceResult::Sealed { settling: Some(settling), .. } | MaintenanceResult::Settled(settling)) = &result else {
            unreachable!("a result that settles")
        };
        let with_seal = matches!(result, MaintenanceResult::Sealed { .. });
        let (sequence, started) = (settling.commit_sequence, settling.started);
        let delay = settling::PUBLISH_DELAY_MICROSECONDS.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(Duration::from_micros(delay));
        }
        let state = self.commit.lock().unwrap();
        let locked = Instant::now();
        let published = self.published.load();
        let gone = settling.corrections.iter().filter(|(id, _)| published.container_slot(*id).is_none()).count();
        drop(published);
        let held = self.commit_maintenance_locked(state, locked, result);
        let complete = gone == 0;
        let counters = &settling::COUNTERS;
        counters.overtaken.fetch_add(gone as u64, Ordering::Relaxed);
        if with_seal { &counters.with_seals } else { &counters.alone }.fetch_add(1, Ordering::Relaxed);
        if complete {
            *self.last_settling.lock().unwrap() = Some(started);
        }
        self.settle_publishes.lock().unwrap().push(settling::Publish {
            at: Instant::now(),
            through: complete.then_some(sequence),
            with_seal,
        });
        (held, complete)
    }

    /// P31: settle every delete of the published version, without a seal. Whether there were any.
    pub fn settle_now(&self) -> bool {
        let _one = self.settle_lock.lock().unwrap();
        let mut any = false;
        loop {
            let settling = self.prepare_settling(None);
            if settling.corrections.is_empty() {
                return any;
            }
            any = true;
            if self.commit_settling(MaintenanceResult::Settled(settling)).1 {
                return true;
            }
        }
    }

    /// P31: publish a sealed head's segment with the counts of every delete so far. How long the
    /// commit lock was held, and how long working the counts out took.
    pub fn commit_seal(
        &self,
        mut result: MaintenanceResult<B>,
    ) -> (Duration, Duration) {
        if !spike_settle_counts() {
            return (self.commit_maintenance(result), Duration::ZERO);
        }
        let one = self.settle_lock.lock().unwrap();
        let clock = Instant::now();
        let MaintenanceResult::Sealed { container, segment, settling, .. } = &mut result else {
            unreachable!("a seal's result")
        };
        *settling = Some(self.prepare_settling(Some((*container, &**segment))));
        let took = clock.elapsed();
        let (held, complete) = self.commit_settling(result);
        drop(one);
        if !complete {
            self.settle_now();
        }
        (held, took)
    }

    /// P31: one look of the timer. Whether it published.
    pub fn settle_when_due(
        &self,
        waiting: &mut settling::Waiting,
    ) -> bool {
        let last = *self.last_settling.lock().unwrap();
        let due = waiting.due(self.snapshot().unsettled() > 0, last, settling::spike_settle_interval());
        due && !settling::broken(4) && self.settle_now()
    }

    /// A seal job for a frozen head no job holds yet.
    pub fn next_seal_job(&self) -> Option<MaintenanceJob<B>> {
        let mut state = self.commit.lock().unwrap();
        let published = self.published.load();
        for container in published.containers.iter() {
            if let ContainerData::Frozen(head) = &container.data
                && state.in_flight.insert(container.id)
            {
                return Some(MaintenanceJob::Seal {
                    container: container.id,
                    head: head.clone(),
                    terms: spike_delta_terms().then(|| (published.terms.clone(), published.terms_sequence)),
                });
            }
        }
        None
    }

    /// A merge job over the sealed, idle containers `select` picks from the candidates.
    pub fn next_merge_job(
        &self,
        select: impl FnOnce(&[MergeCandidate]) -> Vec<ContainerId>,
    ) -> Option<MaintenanceJob<B>> {
        let mut state = self.commit.lock().unwrap();
        let published = self.published.load();
        let candidates: Vec<MergeCandidate> = published
            .containers
            .iter()
            .enumerate()
            .filter_map(|(position, container)| match &container.data {
                ContainerData::Sealed(segment) if !state.in_flight.contains(&container.id) => {
                    Some(MergeCandidate {
                        position,
                        container: container.id,
                        documents: segment.doc_count() as u64,
                        live_documents: container.live_documents,
                    })
                }
                _ => None,
            })
            .collect();
        let chosen = select(&candidates);
        if chosen.is_empty() {
            return None;
        }
        let mut chosen = chosen;
        if spike_slots() {
            // A merge reads its inputs in document order.
            chosen.sort_unstable_by_key(|id| published.container_slot(*id));
        }
        let mut inputs = Vec::with_capacity(chosen.len());
        for id in chosen {
            assert!(candidates.iter().any(|candidate| candidate.container == id));
            assert!(state.in_flight.insert(id), "container chosen twice");
            let container = &published.containers[published.container_slot(id).unwrap()];
            let ContainerData::Sealed(segment) = &container.data else {
                unreachable!("candidates are sealed")
            };
            inputs.push(MergeInput {
                container: id,
                segment: segment.clone(),
                deleted: container.deleted.clone(),
            });
        }
        Some(MaintenanceJob::Merge {
            inputs,
            output: self.container_ids.fetch_add(1, Ordering::Relaxed),
            dictionary: (spike_deferred_deletes() == DEFERRED_STALE && df_array_on()).then(|| published.dictionary.clone()),
        })
    }

    /// Publish a job's result. Returns how long the commit lock was held.
    pub fn commit_maintenance(
        &self,
        result: MaintenanceResult<B>,
    ) -> Duration {
        let state = self.commit.lock().unwrap();
        let started = Instant::now();
        self.commit_maintenance_locked(state, started, result)
    }

    /// The publish of `commit_maintenance`, with the lock already held since `started`.
    fn commit_maintenance_locked(
        &self,
        mut state: MutexGuard<'_, CommitState<B>>,
        started: Instant,
        result: MaintenanceResult<B>,
    ) -> Duration {
        let before = self.published.load_full();
        let mut version = (*before).clone();
        version.apply_maintenance(&result);
        match &result {
            MaintenanceResult::Sealed { container, .. } => {
                state.in_flight.remove(container);
                self.metrics.seal_commits.fetch_add(1, Ordering::Relaxed);
            }
            MaintenanceResult::Settled(_) => {}
            MaintenanceResult::Merged { inputs, .. } => {
                for (input, _) in inputs {
                    state.in_flight.remove(input);
                }
                self.metrics.merge_commits.fetch_add(1, Ordering::Relaxed);
            }
        }
        let version = Arc::new(version);
        self.published.store(version.clone());
        let held = started.elapsed();
        if let Some(observer) = &state.observer {
            observer(&before, &version, &result);
        }
        state.log.push((version.maintenance_sequence, Arc::new(result)));
        drop(state);
        self.metrics
            .longest_maintenance_hold
            .fetch_max(held.as_nanos() as u64, Ordering::Relaxed);
        held
    }
}

impl<B: Backend> Store<B> {
    /// P10: publish a merge whose entity map is rewritten off the commit lock. Returns how long
    /// the lock was held by the final step (the looks that found too much left count in
    /// `longest_maintenance_hold` but not here).
    ///
    /// Assumes the writers rebase by replaying their changes (their change list is the log) and
    /// that entries move only by writers' commits and merges (a seal keeps slots). Any number of
    /// merges may rewrite at once: each logs its moved entities for the others.
    pub fn commit_merge_map_off_lock(
        &self,
        mut result: MaintenanceResult<B>,
    ) -> Duration {
        let MaintenanceResult::Merged {
            inputs,
            output: Some((output_id, _)),
            renumbering,
            moved,
            map,
            ..
        } = &mut result
        else {
            // Nothing survived: no entry names the output.
            return self.commit_maintenance(result);
        };
        let output_id = *output_id;
        let counters = &MAP_OFF_LOCK_COUNTERS;
        let pause = Duration::from_micros(MAP_REWRITE_PAUSE_MICROSECONDS.load(Ordering::Relaxed));
        let bound = spike_map_under_lock_max();
        // P12: the cap, what it does, and the test delay.
        let rounds_max = spike_map_rounds_max();
        let cap_action = spike_map_cap_action();
        let delay = MAP_CATCH_UP_DELAY_NANOSECONDS.load(Ordering::Relaxed);
        let mut rounds = 0u64;
        let mut gate_closed: Option<Instant> = None;
        let cap_counters = &MAP_CAP_COUNTERS;
        let input_of: BTreeMap<ContainerId, usize> =
            inputs.iter().enumerate().map(|(at, (id, _))| (*id, at)).collect();
        // An entry that names an input slot names the same document in the output.
        let translate = |packed: u64| -> u64 {
            let (home, slot) = ((packed >> 32) as ContainerId, packed & 0xffff_ffff);
            match input_of.get(&home) {
                Some(&input) => {
                    let new = renumbering[input][slot as usize];
                    assert_ne!(new, DROPPED, "a live entry names a slot the merge dropped");
                    (u64::from(output_id) << 32) | u64::from(new)
                }
                None => packed,
            }
        };
        let moved_entity = |entity: u64| moved.binary_search_by_key(&entity, |(moved, _)| *moved).is_ok();
        let catch_up = |map: &mut B::Docs, current: &Version<B>, entity: u64| {
            match current.document_table.get(entity) {
                Some(packed) => {
                    if moved_entity(entity) && !input_of.contains_key(&((packed >> 32) as ContainerId)) {
                        counters.moved_then_changed.fetch_add(1, Ordering::Relaxed);
                    }
                    map.set(entity, translate(packed));
                }
                None => {
                    if moved_entity(entity) {
                        counters.moved_then_changed.fetch_add(1, Ordering::Relaxed);
                    }
                    map.remove(entity);
                }
            }
        };

        // Register, and read the version the first pass starts from, in one step.
        let (mut cursor, start) = {
            let mut state = self.commit.lock().unwrap();
            state.rewriters += 1;
            (state.map_log_base + state.map_log.len() as u64, self.published.load_full())
        };
        let clock = Instant::now();
        let mut new_map = start.document_table.clone();
        let mut first = 0u64;
        for &(entity, _) in moved.iter() {
            match start.document_table.get(entity) {
                Some(packed) => {
                    let translated = translate(packed);
                    if translated == packed {
                        // Updated since the job's snapshot: the entry names the head now.
                        counters.changed_before_rewrite.fetch_add(1, Ordering::Relaxed);
                    } else {
                        new_map.set(entity, translated);
                        first += 1;
                    }
                }
                None => {
                    counters.changed_before_rewrite.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        drop(start);
        let mut off_lock = clock.elapsed();
        counters.first_pass_entries.fetch_add(first, Ordering::Relaxed);
        loop {
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }
            let mut state = self.commit.lock().unwrap();
            let looked = Instant::now();
            let end = state.map_log_base + state.map_log.len() as u64;
            let left = end - cursor;
            let capped = rounds_max > 0 && rounds >= rounds_max && left > bound && gate_closed.is_none();
            if capped {
                cap_counters.caps_reached.fetch_add(1, Ordering::Relaxed);
                cap_counters.most_left_at_cap.fetch_max(left, Ordering::Relaxed);
                cap_counters.left_at_cap.fetch_add(left, Ordering::Relaxed);
                if cap_action == CAP_GATE {
                    // Hold the writers back; what is left is caught up off the lock below.
                    state.gates += 1;
                    gate_closed = Some(Instant::now());
                }
            }
            if left <= bound || (capped && cap_action == CAP_LOCK) {
                let current = self.published.load_full();
                let from = (cursor - state.map_log_base) as usize;
                for at in from..state.map_log.len() {
                    catch_up(&mut new_map, &current, state.map_log[at]);
                }
                drop(current);
                let caught_up = looked.elapsed().as_nanos() as u64;
                counters.under_lock_nanoseconds.fetch_add(caught_up, Ordering::Relaxed);
                counters.longest_under_lock.fetch_max(caught_up, Ordering::Relaxed);
                counters.caught_up_under_lock.fetch_add(left, Ordering::Relaxed);
                counters.most_under_lock.fetch_max(left, Ordering::Relaxed);
                state.rewriters -= 1;
                if state.rewriters > 0 {
                    // The other rewriters started from versions where these entries named the
                    // inputs.
                    state.map_log.extend(moved.iter().map(|(entity, _)| *entity));
                    counters.logged_merge_commits.fetch_add(1, Ordering::Relaxed);
                } else {
                    state.map_log_base += state.map_log.len() as u64;
                    state.map_log.clear();
                }
                *map = Some(new_map);
                counters.merges.fetch_add(1, Ordering::Relaxed);
                counters.off_lock_nanoseconds.fetch_add(off_lock.as_nanos() as u64, Ordering::Relaxed);
                cap_counters.most_rounds.fetch_max(rounds, Ordering::Relaxed);
                if let Some(closed) = gate_closed {
                    // The gate opens with the publish: the writers then rebase onto this version.
                    state.gates -= 1;
                    let held = self.commit_maintenance_locked(state, looked, result);
                    cap_counters.longest_gate_closed.fetch_max(closed.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    self.gate_opened.notify_all();
                    return held;
                }
                return self.commit_maintenance_locked(state, looked, result);
            }
            let from = (cursor - state.map_log_base) as usize;
            let entities = state.map_log[from..].to_vec();
            let current = self.published.load_full();
            let took = looked.elapsed().as_nanos() as u64;
            drop(state);
            counters.lock_retries.fetch_add(1, Ordering::Relaxed);
            counters.longest_look.fetch_max(took, Ordering::Relaxed);
            self.metrics.longest_maintenance_hold.fetch_max(took, Ordering::Relaxed);
            let round = Instant::now();
            for entity in entities {
                catch_up(&mut new_map, &current, entity);
                // The slowdown stands for writers competing with the catch-up: none once the gate
                // holds them back, as none under the lock.
                if delay > 0 && gate_closed.is_none() {
                    let until = Instant::now() + Duration::from_nanos(delay);
                    while Instant::now() < until {
                        std::hint::spin_loop();
                    }
                }
            }
            off_lock += round.elapsed();
            rounds += 1;
            counters.rounds.fetch_add(1, Ordering::Relaxed);
            counters.caught_up_off_lock.fetch_add(left, Ordering::Relaxed);
            cursor = end;
        }
    }
}
