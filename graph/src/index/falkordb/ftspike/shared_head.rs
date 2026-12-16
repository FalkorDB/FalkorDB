//! SPIKE P30: a head that versions share and the writer appends to in place.
//!
//! The document numbers of a head, its slots, are handed out once, whatever becomes of the write
//! that took them. A version holds the number of slots there were when it was made
//! (`Head::slots`, its bound) and the set of slots that hold no document of its own
//! (`Head::dead`), and leaves every other posting out. So a published version never changes
//! although the lists it reads grow, and a commit copies no path of any map.
//!
//! - **Aborted writes.** Their documents and postings stay behind, past every published bound. The
//!   next write finds that more slots were handed out than its version knows of, and marks those
//!   dead before it raises the bound over them. The same happens to the first attempt of a commit
//!   that has to be applied again because maintenance published meanwhile.
//! - **Deletes** mark the slot dead in the version, a bitmap that is copied when it is written.
//! - **Document frequencies** are not kept: a term's is what each segment holds, plus the live
//!   documents among the head's postings. It counts a deleted document of a segment until a merge
//!   drops the document ([`KeyPlaces`]).
//! - **Locks.** One per head, held exclusively while one document's slots are added to its terms'
//!   lists, and shared while a reader copies one list out. The documents are read without it.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::{RwLock, RwLockReadGuard, RwLockUpgradableReadGuard};
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use super::lock_free_head::{Growth, Lists, LockFreeHead};
use super::backends::{PH_LOCK_WAIT, PH_LOOKUP, PH_POST_INSERT, PH_TERMS_INC, PH_WORDS_IN_ORDER, prof_since};
use super::term_table::{HashedTerms, NO_TERM, hashed_terms, term_hash};
use super::{Doc, Term};

static SHARED_HEAD: AtomicBool = AtomicBool::new(false);

pub fn spike_set_shared_head(on: bool) {
    SHARED_HEAD.store(on, Ordering::Relaxed);
}

pub fn spike_shared_head() -> bool {
    SHARED_HEAD.load(Ordering::Relaxed)
}

/// Checks only, a deliberate mistake each: 1, a reader takes the postings past its version's
/// bound; 2, the slots an aborted write took are not marked dead; 3, a deleted document of the
/// head is not marked dead; 4, a segment's documents are left out of the frequencies.
pub static P30_BREAK: AtomicU8 = AtomicU8::new(0);

pub fn broken(fault: u8) -> bool {
    P30_BREAK.load(Ordering::Relaxed) == fault
}

/// P32: how a head finds its words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum WordMaps {
    /// A hash table for single words and an ordered map for prefixes.
    Both,
    /// The ordered map for both.
    OrderedOnly,
    /// The hash table, and a prefix query looks at every word of the head.
    HashOnly,
    /// As [`Self::HashOnly`], but the query looks at an array of the words' first eight bytes, and
    /// at a word only when those match.
    HashAndStarts,
}

impl WordMaps {
    pub const ALL: [Self; 4] = [Self::Both, Self::OrderedOnly, Self::HashOnly, Self::HashAndStarts];

    fn hashed(self) -> bool {
        self != Self::OrderedOnly
    }

    fn ordered(self) -> bool {
        matches!(self, Self::Both | Self::OrderedOnly)
    }
}

static WORD_MAPS: AtomicU8 = AtomicU8::new(0);

/// The heads made from now on.
pub fn spike_set_word_maps(maps: WordMaps) {
    WORD_MAPS.store(maps as u8, Ordering::Relaxed);
}

/// Checks only, a deliberate mistake each: 1, a new word is left out of the ordered map; 2, a
/// prefix query does not look at the newest word; 3, a word is taken for a match on its first
/// eight bytes alone; 4, the ordered map gives a new word its predecessor's id.
pub static P32_BREAK: AtomicU8 = AtomicU8::new(0);

fn word_maps_broken(fault: u8) -> bool {
    P32_BREAK.load(Ordering::Relaxed) == fault
}

/// P34: 0, a lock, as in P30; 1 and 2, no lock, with [`Lists::Arrays`] or [`Lists::Chunks`].
static WITHOUT_LOCKS: AtomicU8 = AtomicU8::new(0);
/// P34: the places of a new head's word table, when there is no lock.
static TABLE_PLACES: AtomicUsize = AtomicUsize::new(64);
/// P34: writes that were not published are marked dead, as in P30, and not taken back.
static KEEP_ABANDONED: AtomicBool = AtomicBool::new(false);

/// The heads made from now on.
pub fn spike_set_without_locks(
    lists: Option<Lists>,
    table_places: usize,
    keep_abandoned: bool,
) {
    let mode = match lists {
        None => 0,
        Some(Lists::Arrays) => 1,
        Some(Lists::Chunks) => 2,
    };
    WITHOUT_LOCKS.store(mode, Ordering::Relaxed);
    TABLE_PLACES.store(table_places, Ordering::Relaxed);
    KEEP_ABANDONED.store(keep_abandoned, Ordering::Relaxed);
}

/// P34: slots of unpublished writes that were taken back.
pub static TAKEN_BACK_SLOTS: AtomicU64 = AtomicU64::new(0);

/// P32: durations counted in buckets an eighth of a power of two wide, by many threads at once.
pub struct Durations {
    buckets: [AtomicU64; 512],
    longest: AtomicU64,
}

impl Durations {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; 512],
            longest: AtomicU64::new(0),
        }
    }

    fn note(
        &self,
        since: Instant,
    ) {
        let nanoseconds = since.elapsed().as_nanos() as u64;
        let bucket = if nanoseconds < 8 {
            nanoseconds
        } else {
            let power = u64::from(nanoseconds.ilog2());
            (power - 2) * 8 + ((nanoseconds >> (power - 3)) & 7)
        };
        self.buckets[bucket as usize].fetch_add(1, Ordering::Relaxed);
        self.longest.fetch_max(nanoseconds, Ordering::Relaxed);
    }

    /// p50, p99, p99.9 (each the start of its bucket) and the longest, in microseconds, with the
    /// number of them; then start again.
    pub fn take(&self) -> String {
        let counts: Vec<u64> = self.buckets.iter().map(|bucket| bucket.swap(0, Ordering::Relaxed)).collect();
        let total: u64 = counts.iter().sum();
        let at = |share: f64| {
            let mut left = (total as f64 * share) as u64;
            let bucket = counts
                .iter()
                .position(|&count| {
                    let found = left < count;
                    left = left.saturating_sub(count);
                    found
                })
                .unwrap_or(0) as u64;
            let start = if bucket < 8 { bucket } else { (8 + bucket % 8) << (bucket / 8 - 1) };
            start as f64 / 1e3
        };
        format!(
            "p50 {:.2} p99 {:.2} p99.9 {:.2} max {:.2} n={total}",
            at(0.5),
            at(0.99),
            at(0.999),
            self.longest.swap(0, Ordering::Relaxed) as f64 / 1e3
        )
    }
}

/// P32: what the head's lock is held and waited for, when [`TIME_LOCKS`] is on.
pub struct LockTimes {
    pub writer_waits: Durations,
    pub writer_holds: Durations,
    pub reader_waits: Durations,
    pub word_holds: Durations,
    pub prefix_holds: Durations,
}

pub static LOCK_TIMES: LockTimes = LockTimes {
    writer_waits: Durations::new(),
    writer_holds: Durations::new(),
    reader_waits: Durations::new(),
    word_holds: Durations::new(),
    prefix_holds: Durations::new(),
};

pub static TIME_LOCKS: AtomicBool = AtomicBool::new(false);

/// Slots taken by writes that were not published, as later writes found them.
pub static ABANDONED_SLOTS: AtomicU64 = AtomicU64::new(0);

/// The documents by slot, each set once and never moved: chunks of 256, 512, 1,024, ...
struct Documents {
    chunks: [OnceLock<Box<[OnceLock<Arc<Doc>>]>>; 24],
}

impl Default for Documents {
    fn default() -> Self {
        Self {
            chunks: [const { OnceLock::new() }; 24],
        }
    }
}

impl Documents {
    const FIRST: u64 = 256;

    fn place(slot: u64) -> (usize, usize) {
        let chunk = (slot / Self::FIRST + 1).ilog2();
        (
            chunk as usize,
            (slot - Self::FIRST * ((1 << chunk) - 1)) as usize,
        )
    }

    fn set(
        &self,
        slot: u64,
        document: Arc<Doc>,
    ) {
        let (chunk, at) = Self::place(slot);
        let places = self.chunks[chunk]
            .get_or_init(|| (0..Self::FIRST << chunk).map(|_| OnceLock::new()).collect());
        places[at].set(document).expect("a slot is handed out once");
    }

    fn get(
        &self,
        slot: u64,
    ) -> Option<&Arc<Doc>> {
        let (chunk, at) = Self::place(slot);
        self.chunks[chunk].get()?[at].get()
    }
}

#[derive(Default)]
struct Index {
    terms: HashedTerms,
    /// By the id `terms` gives: the slots of the documents holding the term, ascending.
    slots: Vec<SmallVec<[u32; 4]>>,
    /// Every term with its id, in order, for the queries by prefix.
    sorted: BTreeMap<Term, u32>,
    /// P32, [`WordMaps::HashAndStarts`]: by id, the term's [`start_of`].
    starts: Vec<u64>,
}

/// The first eight bytes of `text` as a number, zeros after its end.
fn start_of(text: &str) -> u64 {
    let mut start = [0; 8];
    let length = text.len().min(8);
    start[..length].copy_from_slice(&text.as_bytes()[..length]);
    u64::from_be_bytes(start)
}

pub struct SharedHead {
    maps: WordMaps,
    documents: Documents,
    handed_out: AtomicU64,
    index: RwLock<Index>,
    /// P34: instead of all the others.
    without_locks: Option<LockFreeHead>,
}

impl Default for SharedHead {
    fn default() -> Self {
        let places = TABLE_PLACES.load(Ordering::Relaxed);
        match WITHOUT_LOCKS.load(Ordering::Relaxed) {
            0 => Self::with_maps(WordMaps::ALL[WORD_MAPS.load(Ordering::Relaxed) as usize]),
            1 => Self::without_locks(Lists::Arrays, places),
            _ => Self::without_locks(Lists::Chunks, places),
        }
    }
}

impl SharedHead {
    pub fn with_maps(maps: WordMaps) -> Self {
        Self {
            maps,
            documents: Documents::default(),
            handed_out: AtomicU64::new(0),
            index: RwLock::default(),
            without_locks: None,
        }
    }

    /// P34.
    pub fn without_locks(
        lists: Lists,
        table_places: usize,
    ) -> Self {
        Self {
            without_locks: Some(LockFreeHead::new(lists, table_places)),
            ..Self::with_maps(WordMaps::HashAndStarts)
        }
    }

    /// P34: what growing cost so far, when there is no lock.
    pub fn growth(&self) -> Option<Growth> {
        self.without_locks.as_ref().map(LockFreeHead::growth)
    }

    /// P34: take back the documents past `bound`, the newest published version's. False when they
    /// have to be marked dead instead.
    pub fn take_back(
        &self,
        bound: u64,
    ) -> bool {
        let Some(head) = self.without_locks.as_ref().filter(|_| !KEEP_ABANDONED.load(Ordering::Relaxed)) else {
            return false;
        };
        // SAFETY: `bound` is the newest published version's, and the writes past it were given up.
        let taken_back = unsafe { head.truncate(bound) };
        TAKEN_BACK_SLOTS.fetch_add(taken_back, Ordering::Relaxed);
        true
    }

    /// How many different words the head holds.
    pub fn word_count(&self) -> usize {
        if let Some(head) = &self.without_locks {
            return head.word_count();
        }
        self.index.read().slots.len()
    }

    /// How many slots were handed out, to any write.
    pub fn handed_out(&self) -> u64 {
        if let Some(head) = &self.without_locks {
            return head.handed_out();
        }
        self.handed_out.load(Ordering::Acquire)
    }

    pub fn document(
        &self,
        slot: u64,
    ) -> Option<Arc<Doc>> {
        if let Some(head) = &self.without_locks {
            return head.document(slot);
        }
        self.documents.get(slot).cloned()
    }

    /// Add `document` under the next slot. Only the one writer there is at a time calls this.
    pub fn append(
        &self,
        document: Arc<Doc>,
        clock: &mut Instant,
    ) -> u64 {
        if let Some(head) = &self.without_locks {
            return head.append(document, clock);
        }
        let slot = self.handed_out.fetch_add(1, Ordering::AcqRel);
        let narrow = u32::try_from(slot).expect("fewer than 2^32 documents in a head");
        let mut ids = Vec::with_capacity(document.terms.len());
        // Readers go on while the terms are looked up.
        let index = self.index.upgradable_read();
        if self.maps.hashed() {
            index.terms.find_all(hashed_terms(&document), &mut ids);
        } else {
            let find = |term: &super::DocTerm| index.sorted.get(term.term.as_str()).copied().unwrap_or(NO_TERM);
            ids.extend(document.terms.iter().map(find));
        }
        prof_since(PH_LOOKUP, clock);
        let time_locks = TIME_LOCKS.load(Ordering::Relaxed);
        let waiting = *clock;
        let mut index = RwLockUpgradableReadGuard::upgrade(index);
        if time_locks {
            LOCK_TIMES.writer_waits.note(waiting);
        }
        prof_since(PH_LOCK_WAIT, clock);
        let locked = *clock;
        let Index {
            terms,
            slots,
            sorted,
            starts,
        } = &mut *index;
        if ids.contains(&NO_TERM) {
            let mut added: SmallVec<[u32; 32]> = SmallVec::new();
            for (at, (hash, _)) in hashed_terms(&document).enumerate() {
                if ids[at] == NO_TERM {
                    added.push(at as u32);
                    ids[at] = slots.len() as u32;
                    slots.push(SmallVec::new());
                    if self.maps.hashed() {
                        let id = terms.insert(hash, document.terms[at].term.clone());
                        debug_assert_eq!(id, ids[at]);
                    }
                    if self.maps == WordMaps::HashAndStarts {
                        starts.push(start_of(&document.terms[at].term));
                    }
                }
            }
            prof_since(PH_TERMS_INC, clock);
            if self.maps.ordered() {
                for &at in &added {
                    if !word_maps_broken(1) {
                        let id = ids[at as usize] - u32::from(word_maps_broken(4) && ids[at as usize] > 0);
                        sorted.insert(document.terms[at as usize].term.clone(), id);
                    }
                }
                prof_since(PH_WORDS_IN_ORDER, clock);
            }
        }
        for &id in &ids {
            slots[id as usize].push(narrow);
        }
        drop(index);
        if time_locks {
            LOCK_TIMES.writer_holds.note(locked);
        }
        self.documents.set(slot, document);
        prof_since(PH_POST_INSERT, clock);
        slot
    }

    /// The part of a term's slots below `bound`.
    fn below(
        slots: &[u32],
        bound: u64,
    ) -> &[u32] {
        match slots.last() {
            // The newest version, and any version the term was not written after.
            Some(&last) if u64::from(last) >= bound && !broken(1) => {
                &slots[..slots.partition_point(|&slot| u64::from(slot) < bound)]
            }
            _ => slots,
        }
    }

    /// Call `read` with the slots below `bound` of the documents holding `term`, in runs, with the
    /// head locked for reading if it has a lock.
    pub fn read_slots<T>(
        &self,
        term: &str,
        bound: u64,
        read: impl FnOnce(&[&[u32]]) -> T,
    ) -> T {
        if let Some(head) = &self.without_locks {
            // SAFETY: every caller passes the bound of the version it reads.
            return unsafe { head.read_slots(term, bound, read) };
        }
        let (index, locked) = self.read_index();
        let id = if self.maps.hashed() {
            index.terms.find(term_hash(term), term)
        } else {
            index.sorted.get(term).copied().unwrap_or(NO_TERM)
        };
        let found = if id == NO_TERM { &[] } else { Self::below(&index.slots[id as usize], bound) };
        let result = read(&[found]);
        if let Some(locked) = locked {
            drop(index);
            LOCK_TIMES.word_holds.note(locked);
        }
        result
    }

    /// The index locked for reading, and since when if that is asked for.
    fn read_index(&self) -> (RwLockReadGuard<'_, Index>, Option<Instant>) {
        if !TIME_LOCKS.load(Ordering::Relaxed) {
            return (self.index.read(), None);
        }
        let waiting = Instant::now();
        let index = self.index.read();
        LOCK_TIMES.reader_waits.note(waiting);
        (index, Some(Instant::now()))
    }

    /// Call `visit` with each term starting with `prefix` that a document below `bound` holds,
    /// and its slots below `bound`, in runs, with the head locked for reading if it has a lock. Only the ordered map gives
    /// the terms in order.
    pub fn for_each_with_prefix(
        &self,
        prefix: &str,
        bound: u64,
        mut visit: impl FnMut(&str, &[&[u32]]),
    ) {
        if let Some(head) = &self.without_locks {
            // SAFETY: as in `read_slots`.
            unsafe { head.for_each_with_prefix(prefix, bound, visit) };
            return;
        }
        let (index, locked) = self.read_index();
        let mut visit_id = |term: &str, id: usize| {
            let slots = Self::below(&index.slots[id], bound);
            if !slots.is_empty() {
                visit(term, &[slots]);
            }
        };
        if self.maps.ordered() {
            for (term, &id) in index
                .sorted
                .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
            {
                if !term.starts_with(prefix) {
                    break;
                }
                visit_id(term, id as usize);
            }
        } else {
            let words = &index.terms.terms;
            let words = &words[..words.len() - usize::from(word_maps_broken(2) && !words.is_empty())];
            if self.maps == WordMaps::HashAndStarts {
                let compared = prefix.len().min(8) as u32;
                let mask = if compared == 0 { 0 } else { u64::MAX << (64 - 8 * compared) };
                let start = start_of(prefix);
                for (id, (word, held)) in words.iter().zip(&index.starts).enumerate() {
                    if held & mask == start && (word.starts_with(prefix) || word_maps_broken(3)) {
                        visit_id(word, id);
                    }
                }
            } else {
                for (id, word) in words.iter().enumerate() {
                    if word.starts_with(prefix) {
                        visit_id(word, id);
                    }
                }
            }
        }
        if let Some(locked) = locked {
            drop(index);
            LOCK_TIMES.prefix_holds.note(locked);
        }
    }
}

/// Where a query's keys are in one version: what the frequencies were added up from, kept so that
/// a cursor does not look its key up in the segment again.
#[derive(Default)]
pub struct KeyPlaces {
    by_key: RefCell<HashMap<String, KeyPlace, FxBuildHasher>>,
}

#[derive(Clone, Default)]
pub struct KeyPlace {
    /// The document frequency.
    pub held: u64,
    /// By container: the key's ordinal in a segment, [`NO_TERM`] where it is not or in a head.
    pub ordinals: SmallVec<[u32; 16]>,
}

impl KeyPlaces {
    pub fn frequency(
        &self,
        key: &str,
        find: impl FnOnce() -> KeyPlace,
    ) -> u64 {
        if let Some(place) = self.by_key.borrow().get(key) {
            return place.held;
        }
        let place = find();
        let held = place.held;
        self.by_key.borrow_mut().insert(key.to_owned(), place);
        held
    }

    pub fn insert_all(
        &self,
        places: impl IntoIterator<Item = (String, KeyPlace)>,
    ) {
        self.by_key.borrow_mut().extend(places);
    }

    /// `key`'s ordinal in the segment `container`; `None` when the key was not asked for.
    pub fn ordinal(
        &self,
        key: &str,
        container: usize,
    ) -> Option<u32> {
        self.by_key
            .borrow()
            .get(key)
            .map(|place| place.ordinals[container])
    }
}

#[cfg(test)]
mod tests {
    use super::super::DocTerm;
    use super::*;

    /// Every arrangement of the word maps against a model: each word, each prefix of up to ten
    /// letters and prefixes nothing starts with, at several bounds.
    #[test]
    fn ftp32_word_maps_agree() {
        let fault = std::env::var("FTP_P32_BREAK").ok().and_then(|fault| fault.parse().ok());
        P32_BREAK.store(fault.unwrap_or(0), Ordering::Relaxed);
        let mut state = 11u64;
        let mut random = |below: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 33) % below
        };
        // Short words over few letters, some with a long common start, some not ASCII.
        let mut word = || {
            let start = ["", "", "", "international", "internat", "\u{e9}t\u{e9}"][random(6) as usize];
            let letters = random(5) + u64::from(start.is_empty());
            (0..letters).fold(start.to_owned(), |word, _| word + ["a", "b", "c", "\u{f6}"][random(4) as usize])
        };
        // P34: the last two have no lock.
        let heads: Vec<(String, SharedHead)> = WordMaps::ALL
            .iter()
            .map(|&maps| (format!("{maps:?}"), SharedHead::with_maps(maps)))
            .chain([Lists::Arrays, Lists::Chunks].map(|lists| (format!("{lists:?}"), SharedHead::without_locks(lists, 8))))
            .collect();
        let mut model: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let (mut words_compared, mut prefixes_compared) = (0u64, 0u64);
        for slot in 0..600u32 {
            let mut words: Vec<String> = (0..12).map(|_| word()).collect();
            words.sort_unstable();
            words.dedup();
            for word in &words {
                model.entry(word.clone()).or_default().push(slot);
            }
            let term = |word: &String| DocTerm {
                term: Term::from(word.as_str()),
                freq: 1,
                hash: term_hash(word),
                positions: Box::default(),
            };
            let document = Arc::new(Doc {
                terms: words.iter().map(term).collect(),
                ..Doc::default()
            });
            for (_, head) in &heads {
                assert_eq!(head.append(document.clone(), &mut Instant::now()), u64::from(slot));
            }
            if ![0, 1, 7, 100, 599].contains(&slot) {
                continue;
            }
            let mut prefixes: Vec<String> = vec![String::new(), "zz".to_owned(), "internationalz".to_owned()];
            for word in model.keys() {
                prefixes.extend(word.char_indices().skip(1).map(|(end, _)| word[..end].to_owned()));
                prefixes.push(word.clone());
                prefixes.push(format!("{word}z"));
            }
            prefixes.sort_unstable();
            prefixes.dedup();
            for (maps, head) in &heads {
                assert_eq!(head.word_count(), model.len());
                for bound in [0, u64::from(slot) / 2, u64::from(slot) + 1] {
                    let below = |slots: &Vec<u32>| -> Vec<u32> {
                        slots.iter().copied().filter(|&slot| u64::from(slot) < bound).collect()
                    };
                    for word in &prefixes {
                        let expected = model.get(word).map(below).unwrap_or_default();
                        let found = head.read_slots(word, bound, |runs| runs.concat());
                        assert_eq!(found, expected, "{maps}: the word {word:?} below {bound}");
                        words_compared += 1;
                        let expected: Vec<(String, Vec<u32>)> = model
                            .range(word.clone()..)
                            .take_while(|(held, _)| held.starts_with(word.as_str()))
                            .map(|(held, slots)| (held.clone(), below(slots)))
                            .filter(|(_, slots)| !slots.is_empty())
                            .collect();
                        let mut found = Vec::new();
                        head.for_each_with_prefix(word, bound, |held, slots| found.push((held.to_owned(), slots.concat())));
                        found.sort_unstable();
                        assert!(found == expected, "{maps}: the prefix {word:?} below {bound}");
                        prefixes_compared += 1;
                    }
                }
            }
        }
        println!("P32AGREE {} words; {words_compared} word reads and {prefixes_compared} prefix reads equal the model", model.len());
    }
}
