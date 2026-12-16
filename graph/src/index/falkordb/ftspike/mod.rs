//! SPIKE P5 (throwaway, never merged): the segment draft's store, taken from spike P4
//! (P1's head, freeze, off-lock seal and
//! maintenance commit, P4's size-tiered policy), with only the hybrid map configuration ("H"),
//! plus a minimal query path over head and segments (`query.rs`) and the harness that drives
//! this store and the tree-backed `TextIndex` side by side (`p5.rs`).

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::cargo,
    reason = "spike code, never merged"
)]

pub mod analysis;
pub mod backends;
pub mod maintenance;
pub mod buffered;
pub mod query;
pub mod reader;
pub mod segment;
pub mod settling;
pub mod lock_free_head;
pub mod shared_head;
pub mod term_table;
#[cfg(test)]
mod counting;
#[cfg(test)]
mod p5;

use std::collections::BTreeMap;
use std::sync::Arc;

use arcstr::ArcStr;
use roaring::RoaringBitmap;

pub use backends::{Backend, DocsOps, FwdOps, PostOps, TermsOps};

pub type Term = ArcStr;

/// One document after analysis: its distinct terms, sorted, each with its frequency and
/// positions.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Doc {
    pub terms: Vec<DocTerm>,
    pub max_freq: u32,
    pub tokens: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DocTerm {
    pub term: Term,
    pub freq: u32,
    /// P29: [`term_table::term_hash`] of the term.
    pub hash: u32,
    pub positions: Box<[u32]>,
}

impl DocTerm {
    pub fn new(
        term: Term,
        freq: u32,
        positions: Box<[u32]>,
    ) -> Self {
        Self { hash: term_table::term_hash(&term), term, freq, positions }
    }
}

/// SPIKE P19: per-term document frequency in an array indexed by a dense term id
/// ([`TermDictionary`], [`DfArray`]) instead of the per-head delta maps keyed by the term.
static DF_ARRAY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// SPIKE P19: an update changes the frequency of the terms only one of its two
/// versions has; the terms both share are not touched. Needs [`spike_df_array`].
static DF_NET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// SPIKE P19: the segment store's entity map as a persistent vector indexed by entity id.
static FLAT_ENTITY_MAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn spike_set_df_array(on: bool) {
    DF_ARRAY.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_df_array() -> bool {
    DF_ARRAY.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn spike_set_df_net(on: bool) {
    DF_NET.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_df_net() -> bool {
    DF_NET.load(std::sync::atomic::Ordering::Relaxed)
}

/// SPIKE P24: what a delete (and the delete half of an update) does to the document frequencies,
/// with private heads (P16) on. 0: as built, the writer reads the old version's terms and records
/// a change per term. [`DEFERRED_EXACT`]: the writer records only the document in its private head;
/// a query subtracts the documents of the private heads not folded yet, so every version's
/// frequencies stay exact, and the folder makes the change. [`DEFERRED_STALE`]: the writer records
/// nothing; a frequency counts a deleted document until the document leaves the index (a fold
/// takes it out of the head, a merge drops it from a segment), so frequencies may be high.
static DEFERRED_DELETES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub const DEFERRED_EXACT: u8 = 1;
pub const DEFERRED_STALE: u8 = 2;

/// SPIKE P24, checks only: a deliberate mistake the checks must catch. 1: the segments' folder
/// forgets the deferred documents of sealed segments; 2: a buffered query does not subtract a
/// deferred old version the tree holds.
pub static P24_BREAK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// SPIKE P24, measurement only: while set, the harness's folders do not fold, so private heads
/// (and their deferred deletes) stay in the published version.
pub static FOLDER_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SPIKE P24, checks: merges whose inputs took deletes while the job was out, and folds that found
/// private heads a writer added while they ran (segments, buffered tree).
pub static P24_LATE_DELETE_MERGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P24_FOLDS_OVERTAKEN: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub fn spike_set_deferred_deletes(mode: u8) {
    assert!(mode <= DEFERRED_STALE, "deferred deletes: 0, 1 (exact) or 2 (stale)");
    DEFERRED_DELETES.store(mode, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_deferred_deletes() -> u8 {
    DEFERRED_DELETES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn spike_set_flat_entity_map(on: bool) {
    FLAT_ENTITY_MAP.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_flat_entity_map() -> bool {
    FLAT_ENTITY_MAP.load(std::sync::atomic::Ordering::Relaxed)
}

/// SPIKE P19: every term the store has seen, with a dense id handed out in order of first sight.
/// Append-only and shared by every version: a term is never renumbered or forgotten, so an id is
/// valid in any version, and a version that predates a term reads past the end of its
/// [`DfArray`] (frequency 0). The sorted set answers prefix queries with a superset (terms no
/// live document holds any more are listed too, and weigh to nothing).
pub struct TermDictionary {
    /// P29: with [`term_table::CARRY_HASH`] or [`term_table::LOOK_UP_TOGETHER`], the ids are here
    /// and `ids` stays empty.
    hashed: Option<parking_lot::RwLock<term_table::HashedTerms>>,
    ids: parking_lot::RwLock<std::collections::HashMap<Term, u32, rustc_hash::FxBuildHasher>>,
    sorted: parking_lot::RwLock<std::collections::BTreeSet<Term>>,
}

impl Default for TermDictionary {
    fn default() -> Self {
        let hashed = term_table::writer_switch(term_table::CARRY_HASH | term_table::LOOK_UP_TOGETHER);
        Self { hashed: hashed.then(Default::default), ids: Default::default(), sorted: Default::default() }
    }
}

impl TermDictionary {
    /// P29: the id of each of `document`'s terms, in its order, appended to `ids`. A term not
    /// seen before gets the next id.
    pub fn ids_of(
        &self,
        document: &Doc,
        ids: &mut Vec<u32>,
    ) {
        let Some(hashed) = &self.hashed else {
            ids.extend(document.terms.iter().map(|term| self.id_or_insert(&term.term)));
            return;
        };
        let start = ids.len();
        let mut missing = false;
        {
            let table = hashed.read();
            if term_table::writer_switch(term_table::LOOK_UP_TOGETHER) {
                table.find_all(term_table::hashed_terms(document), ids);
            } else {
                ids.extend(term_table::hashed_terms(document).map(|(hash, term)| table.find(hash, term)));
            }
            missing |= ids[start..].contains(&term_table::NO_TERM);
        }
        if missing {
            let mut table = hashed.write();
            let mut sorted = self.sorted.write();
            for (id, (term, (hash, _))) in
                ids[start..].iter_mut().zip(document.terms.iter().zip(term_table::hashed_terms(document)))
            {
                // A document's terms are distinct, and only the writer (or the folder in its
                // place) adds terms; looked up again all the same.
                if *id == term_table::NO_TERM {
                    *id = table.find(hash, &term.term);
                    if *id == term_table::NO_TERM {
                        *id = table.insert(hash, term.term.clone());
                        sorted.insert(term.term.clone());
                    }
                }
            }
        }
    }

    pub fn id(
        &self,
        term: &str,
    ) -> Option<u32> {
        if let Some(hashed) = &self.hashed {
            let id = hashed.read().find(term_table::term_hash(term), term);
            return (id != term_table::NO_TERM).then_some(id);
        }
        self.ids.read().get(term).copied()
    }

    /// The id of `term`, handing out the next one if the dictionary has not seen it.
    pub fn id_or_insert(
        &self,
        term: &str,
    ) -> u32 {
        if let Some(id) = self.id(term) {
            return id;
        }
        if let Some(hashed) = &self.hashed {
            let hash = term_table::term_hash(term);
            let mut table = hashed.write();
            let mut id = table.find(hash, term);
            if id == term_table::NO_TERM {
                let term = Term::from(term);
                id = table.insert(hash, term.clone());
                self.sorted.write().insert(term);
            }
            return id;
        }
        let mut ids = self.ids.write();
        if let Some(&id) = ids.get(term) {
            return id;
        }
        let id = u32::try_from(ids.len()).expect("fewer than 2^32 terms");
        let term = Term::from(term);
        ids.insert(term.clone(), id);
        self.sorted.write().insert(term);
        id
    }

    pub fn with_prefix(
        &self,
        prefix: &str,
    ) -> Vec<String> {
        use std::ops::Bound;
        self.sorted
            .read()
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
            .take_while(|term| term.starts_with(prefix))
            .map(|term| term.to_string())
            .collect()
    }

    pub fn len(&self) -> usize {
        self.hashed.as_ref().map_or_else(|| self.ids.read().len(), |hashed| hashed.read().terms.len())
    }

    /// An estimate: the hash map's slots (16 B key, 4 B id, 1 B control) and the set's entries
    /// (16 B in a node, about 2/3 full); the terms' text is shared and counted once (24 B header
    /// and the bytes).
    pub fn heap_bytes(&self) -> usize {
        if let Some(hashed) = &self.hashed {
            let table = hashed.read();
            return table.heap_bytes() + table.terms.len() * 24;
        }
        let ids = self.ids.read();
        let text: usize = ids.keys().map(|term| term.len() + 24).sum();
        ids.capacity() * 21 + ids.len() * 24 + text
    }
}

/// SPIKE P19: the document frequency of every term of one version, by term id. A persistent
/// vector (64-entry leaves, as [`Lengths`]): a change copies the path to its leaf the first time a
/// commit touches that leaf, a clone is O(1), and a reader indexes it.
#[derive(Clone, Default)]
pub struct DfArray {
    pub counts: imbl::Vector<u32>,
    /// P29, [`term_table::SMALL_NODE_COUNTS`]: the counts are here and `counts` stays empty.
    pub small: term_table::IdTrie<u32, 32>,
}

impl DfArray {
    pub fn get(
        &self,
        id: u32,
    ) -> u64 {
        if term_table::writer_switch(term_table::SMALL_NODE_COUNTS) {
            return u64::from(*self.small.get(id as usize));
        }
        self.counts.get(id as usize).map_or(0, |&count| u64::from(count))
    }

    pub fn bump(
        &mut self,
        id: u32,
        by: i64,
    ) {
        let at = id as usize;
        if term_table::writer_switch(term_table::SMALL_NODE_COUNTS) {
            let count = self.small.get_mut(at);
            *count = u32::try_from(i64::from(*count) + by).expect("a document frequency stays at 0 or above");
            if term_table::broken(4) {
                *count = (*count).min(5);
            }
            return;
        }
        if at >= self.counts.len() {
            let missing = at + 1 - self.counts.len();
            self.counts.extend(std::iter::repeat_n(0, missing));
        }
        let count = self.counts.get_mut(at).expect("extended");
        let next = i64::from(*count) + by;
        assert!(next >= 0, "a document frequency below zero");
        *count = next as u32;
    }

    /// The frequency changes of one document replaced by another (either may be absent): `old`
    /// and `new` are their term ids. With [`spike_df_net`] the ids both hold are left alone.
    pub fn replace(
        &mut self,
        old: &mut Vec<u32>,
        new: &mut Vec<u32>,
    ) {
        if spike_df_net() && !old.is_empty() && !new.is_empty() {
            old.sort_unstable();
            new.sort_unstable();
            let (mut i, mut j) = (0, 0);
            while i < old.len() || j < new.len() {
                if j == new.len() || (i < old.len() && old[i] < new[j]) {
                    self.bump(old[i], -1);
                    i += 1;
                } else if i == old.len() || new[j] < old[i] {
                    self.bump(new[j], 1);
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
        } else {
            for &id in old.iter() {
                self.bump(id, -1);
            }
            for &id in new.iter() {
                self.bump(id, 1);
            }
        }
    }

    /// An estimate: the leaves (64 entries of 4 B) and one 8 B pointer per leaf above them.
    pub fn heap_bytes(&self) -> usize {
        self.counts.len() * 4 + self.counts.len().div_ceil(64) * 8 + self.small.heap_bytes()
    }
}

/// SPIKE P9: the trees' document lengths (BM25's `docLen`, RediSearch's forward-index
/// `totalFreq`: one per token at field weight 1) by entity id, and their exact total for this
/// version. A persistent vector of `u32`: setting one length copies the path to its 64-entry
/// leaf, and a clone is O(1). A posting has no spare bits for a length (`id << 16 | tf << 8 |
/// mf`), so a scored hit reads it here.
#[derive(Clone, Default)]
pub struct Lengths {
    pub by_entity: imbl::Vector<u32>,
    pub total: u64,
    /// P17, length in the posting: only the lengths a posting cannot carry (255 and over), by
    /// entity; `by_entity` then stays empty.
    pub overflow: imbl::OrdMap<u64, u32>,
}

impl Lengths {
    /// Give `entity` its new length (`None`: it has no document any more); returns the old one.
    pub fn set(
        &mut self,
        entity: u64,
        length: Option<u32>,
    ) -> u32 {
        let at = entity as usize;
        while self.by_entity.len() <= at {
            self.by_entity.push_back(0);
        }
        let old = self.by_entity.set(at, length.unwrap_or(0));
        self.total = self.total - u64::from(old) + u64::from(length.unwrap_or(0));
        old
    }

    pub fn get(
        &self,
        entity: u64,
    ) -> u32 {
        self.by_entity.get(entity as usize).copied().unwrap_or(0)
    }

    /// P17: `entity`'s length goes from `old` to `new` (`None`: no document); only a length the
    /// posting cannot carry is kept.
    pub fn set_overflow(
        &mut self,
        entity: u64,
        old: Option<u32>,
        new: Option<u32>,
    ) {
        self.total = self.total - u64::from(old.unwrap_or(0)) + u64::from(new.unwrap_or(0));
        match new {
            Some(length) if length >= 255 => {
                self.overflow.insert(entity, length);
            }
            _ => {
                if old.is_some_and(|length| length >= 255) {
                    self.overflow.remove(&entity);
                }
            }
        }
    }

    /// Leaves of 64 lengths (256 B and a 16 B header) and the branches above them (64
    /// pointers a node): an estimate from the vector's length, not a measurement.
    pub fn heap_bytes(&self) -> usize {
        let leaves = self.by_entity.len().div_ceil(64);
        // An ordered map's node holds up to 64 (key, value) pairs of 16 B: count 24 B a pair.
        leaves * (256 + 16) + leaves.div_ceil(64) * (64 * 8 + 16) * 2 + self.overflow.len() * 24
    }
}

/// SPIKE P8: a document is addressed as (container, slot); slots are handed out in the order
/// documents are indexed. Postings, delete sets and the per-container document tables are over
/// slots, and the entity id is a column of the document table. Set once, before a store exists.
static SLOTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn spike_set_slots(on: bool) {
    SLOTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_slots() -> bool {
    SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bits per chunk of a slot bitmap: a chunk is 4 KiB.
const CHUNK_BITS: u64 = 1 << 15;
type Chunk = [u64; (CHUNK_BITS / 64) as usize];

/// Delete set of one container. As built (P1): roaring, copy-on-write per 2^16 ids. With
/// [`spike_set_slots`] (P8): a plain bitmap over the container's slots in chunks of 2^15 bits;
/// a version shares every chunk it did not write with the version it forked from, so a published
/// set never changes and marking a slot copies the chunk list and one chunk at most once per
/// transaction.
#[derive(Clone, Default)]
pub struct DeleteSet {
    containers: Arc<BTreeMap<u64, Arc<RoaringBitmap>>>,
    chunks: Arc<Vec<Option<Arc<Chunk>>>>,
    len: u64,
}

impl DeleteSet {
    pub fn insert(
        &mut self,
        id: u64,
    ) {
        if spike_slots() {
            let chunks = Arc::make_mut(&mut self.chunks);
            let chunk = (id / CHUNK_BITS) as usize;
            if chunks.len() <= chunk {
                chunks.resize(chunk + 1, None);
            }
            let words = Arc::make_mut(chunks[chunk].get_or_insert_with(|| Arc::new([0; (CHUNK_BITS / 64) as usize])));
            let (word, bit) = (((id % CHUNK_BITS) / 64) as usize, 1u64 << (id % 64));
            if words[word] & bit == 0 {
                words[word] |= bit;
                self.len += 1;
            }
            return;
        }
        let map = Arc::make_mut(&mut self.containers);
        let c = map.entry(id >> 16).or_default();
        if Arc::make_mut(c).insert((id & 0xffff) as u32) {
            self.len += 1;
        }
    }

    #[inline]
    pub fn contains(
        &self,
        id: u64,
    ) -> bool {
        if spike_slots() {
            return self
                .chunks
                .get((id / CHUNK_BITS) as usize)
                .and_then(Option::as_ref)
                .is_some_and(|words| words[((id % CHUNK_BITS) / 64) as usize] & (1u64 << (id % 64)) != 0);
        }
        self.containers
            .get(&(id >> 16))
            .is_some_and(|c| c.contains((id & 0xffff) as u32))
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    /// The ids this set holds and `earlier` does not, where `earlier` is a past state of this
    /// same set (delete sets only grow). Containers still shared with `earlier` are skipped
    /// by pointer, so the cost follows what changed.
    pub fn added_since(
        &self,
        earlier: &Self,
    ) -> Vec<u64> {
        let mut added = Vec::new();
        if spike_slots() {
            if Arc::ptr_eq(&self.chunks, &earlier.chunks) {
                return added;
            }
            for (at, chunk) in self.chunks.iter().enumerate() {
                let Some(words) = chunk else { continue };
                let old = earlier.chunks.get(at).and_then(Option::as_ref);
                if old.is_some_and(|old| Arc::ptr_eq(old, words)) {
                    continue;
                }
                for (word, &bits) in words.iter().enumerate() {
                    let mut new = bits & !old.map_or(0, |old| old[word]);
                    while new != 0 {
                        added.push(at as u64 * CHUNK_BITS + word as u64 * 64 + u64::from(new.trailing_zeros()));
                        new &= new - 1;
                    }
                }
            }
            return added;
        }
        if Arc::ptr_eq(&self.containers, &earlier.containers) {
            return added;
        }
        for (&high, container) in self.containers.iter() {
            match earlier.containers.get(&high) {
                Some(old) if Arc::ptr_eq(old, container) => {}
                Some(old) => {
                    added.extend((&**container - &**old).iter().map(|low| (high << 16) | u64::from(low)));
                }
                None => added.extend(container.iter().map(|low| (high << 16) | u64::from(low))),
            }
        }
        added
    }

    /// Whether every id of `earlier` is in this set.
    pub fn is_superset_of(
        &self,
        earlier: &Self,
    ) -> bool {
        if spike_slots() {
            return earlier.chunks.iter().enumerate().all(|(at, old)| {
                let Some(old) = old else { return true };
                self.chunks.get(at).and_then(Option::as_ref).is_some_and(|words| {
                    Arc::ptr_eq(old, words) || old.iter().zip(words.iter()).all(|(old, new)| old & !new == 0)
                })
            });
        }
        earlier.containers.iter().all(|(high, old)| {
            self.containers
                .get(high)
                .is_some_and(|container| Arc::ptr_eq(old, container) || old.is_subset(container))
        })
    }

    pub fn heap_bytes(&self) -> usize {
        if spike_slots() {
            return self.chunks.len() * 8
                + self.chunks.iter().flatten().count() * (std::mem::size_of::<Chunk>() + 16);
        }
        self.containers
            .values()
            .map(|c| c.serialized_size() + 48)
            .sum::<usize>()
            + self.containers.len() * 32
    }
}


/// SPIKE P13: free replaced versions on a thread of their own. A writer that drops the last
/// reference to a version maintenance replaced frees what only that version held (a frozen head a
/// seal turned into a segment, the pages a buffered merge rewrote) inside its commit; with this
/// on, [`retire`] hands the value to the reclaimer thread instead. Set once, before a store exists.
/// 0: off; 1: every retired value; 2 (selective): only values that may free what maintenance
/// replaced (see [`retire_if`]); 3 (P19, batched): every retired value, collected in an outbox
/// and handed over [`RECLAIM_BATCH`] at a time, one channel message per batch; 4 (P19, diagnosis
/// only): every retired value is kept, unfreed, until [`reclaim_settle`] frees them all.
static RECLAIM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn spike_set_reclaim(mode: u8) {
    RECLAIM.store(mode, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_reclaim() -> bool {
    RECLAIM.load(std::sync::atomic::Ordering::Relaxed) != 0
}

pub fn spike_reclaim_mode() -> u8 {
    RECLAIM.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the reclaimer did: values handed over, still waiting, the longest single drop and all
/// drops, nanoseconds.
pub struct ReclaimCounters {
    pub handed: std::sync::atomic::AtomicU64,
    pub pending: std::sync::atomic::AtomicU64,
    pub longest_drop: std::sync::atomic::AtomicU64,
    pub drop_nanoseconds: std::sync::atomic::AtomicU64,
}

pub static RECLAIM_COUNTERS: ReclaimCounters = ReclaimCounters {
    handed: std::sync::atomic::AtomicU64::new(0),
    pending: std::sync::atomic::AtomicU64::new(0),
    longest_drop: std::sync::atomic::AtomicU64::new(0),
    drop_nanoseconds: std::sync::atomic::AtomicU64::new(0),
};

type Retired = Box<dyn Send>;

/// SPIKE P19: values per batch in mode 3 (`FTP_RECLAIM_BATCH`); a writer commit retires one to
/// three values.
pub static RECLAIM_BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8);

/// SPIKE P19, mode 3: the values retired since the last batch went.
static OUTBOX: std::sync::Mutex<Vec<Retired>> = std::sync::Mutex::new(Vec::new());

/// SPIKE P19, mode 4: every value retired since the last settle, not freed yet.
static HELD: std::sync::Mutex<Vec<Retired>> = std::sync::Mutex::new(Vec::new());

fn reclaimer() -> &'static std::sync::Mutex<std::sync::mpsc::Sender<Vec<Retired>>> {
    static SENDER: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Vec<Retired>>>> =
        std::sync::OnceLock::new();
    SENDER.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<Vec<Retired>>();
        std::thread::Builder::new()
            .name("ftspike-reclaim".into())
            .spawn(move || {
                let relaxed = std::sync::atomic::Ordering::Relaxed;
                for batch in receiver {
                    let values = batch.len() as u64;
                    for value in batch {
                        let started = std::time::Instant::now();
                        drop(value);
                        let took = started.elapsed().as_nanos() as u64;
                        RECLAIM_COUNTERS.longest_drop.fetch_max(took, relaxed);
                        RECLAIM_COUNTERS.drop_nanoseconds.fetch_add(took, relaxed);
                    }
                    RECLAIM_COUNTERS.pending.fetch_sub(values, std::sync::atomic::Ordering::SeqCst);
                }
            })
            .expect("the reclaimer thread starts");
        std::sync::Mutex::new(sender)
    })
}

/// SPIKE P19, mode 3: send what the outbox holds as one batch.
fn send_outbox() {
    let batch = std::mem::take(&mut *OUTBOX.lock().unwrap());
    if !batch.is_empty() {
        reclaimer().lock().unwrap().send(batch).expect("the reclaimer is running");
    }
}

/// Drop `value` here, or on the reclaimer thread when [`spike_reclaim`] is on.
pub fn retire<T: Send + 'static>(value: T) {
    retire_if(value, true);
}

/// [`retire`], except that the selective reclaimer (mode 2) drops `value` here unless
/// `after_maintenance`: the caller saw a maintenance commit replace something since it took the
/// value, so the value may hold the last reference to what that commit replaced.
pub fn retire_if<T: Send + 'static>(
    value: T,
    after_maintenance: bool,
) {
    let mode = spike_reclaim_mode();
    if mode == 0 || (mode == 2 && !after_maintenance) {
        drop(value);
        return;
    }
    RECLAIM_COUNTERS.handed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    RECLAIM_COUNTERS.pending.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if mode == 4 {
        HELD.lock().unwrap().push(Box::new(value));
        return;
    }
    if mode == 3 {
        let mut outbox = OUTBOX.lock().unwrap();
        outbox.push(Box::new(value));
        if outbox.len() >= RECLAIM_BATCH.load(std::sync::atomic::Ordering::Relaxed) {
            let batch = std::mem::take(&mut *outbox);
            drop(outbox);
            reclaimer().lock().unwrap().send(batch).expect("the reclaimer is running");
        }
        return;
    }
    reclaimer().lock().unwrap().send(vec![Box::new(value)]).expect("the reclaimer is running");
}

/// Wait until the reclaimer has freed everything handed to it.
pub fn reclaim_settle() {
    send_outbox();
    let held = std::mem::take(&mut *HELD.lock().unwrap());
    if !held.is_empty() {
        let values = held.len() as u64;
        let started = std::time::Instant::now();
        drop(held);
        let took = started.elapsed().as_nanos() as u64;
        RECLAIM_COUNTERS.longest_drop.fetch_max(took, std::sync::atomic::Ordering::Relaxed);
        RECLAIM_COUNTERS.drop_nanoseconds.fetch_add(took, std::sync::atomic::Ordering::Relaxed);
        RECLAIM_COUNTERS.pending.fetch_sub(values, std::sync::atomic::Ordering::SeqCst);
    }
    while RECLAIM_COUNTERS.pending.load(std::sync::atomic::Ordering::SeqCst) > 0 {
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}
