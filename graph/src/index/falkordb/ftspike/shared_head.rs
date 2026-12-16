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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use super::backends::{PH_LOOKUP, PH_POST_INSERT, PH_TERMS_INC, prof_since};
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
}

#[derive(Default)]
pub struct SharedHead {
    documents: Documents,
    handed_out: AtomicU64,
    index: RwLock<Index>,
}

impl SharedHead {
    /// How many slots were handed out, to any write.
    pub fn handed_out(&self) -> u64 {
        self.handed_out.load(Ordering::Acquire)
    }

    pub fn document(
        &self,
        slot: u64,
    ) -> Option<&Arc<Doc>> {
        self.documents.get(slot)
    }

    /// Add `document` under the next slot. Only the one writer there is at a time calls this.
    pub fn append(
        &self,
        document: Arc<Doc>,
        clock: &mut Instant,
    ) -> u64 {
        let slot = self.handed_out.fetch_add(1, Ordering::AcqRel);
        let narrow = u32::try_from(slot).expect("fewer than 2^32 documents in a head");
        let mut ids = Vec::with_capacity(document.terms.len());
        // Readers go on while the terms are looked up.
        let index = self.index.upgradable_read();
        index.terms.find_all(hashed_terms(&document), &mut ids);
        prof_since(PH_LOOKUP, clock);
        let mut index = RwLockUpgradableReadGuard::upgrade(index);
        let Index {
            terms,
            slots,
            sorted,
        } = &mut *index;
        if ids.contains(&NO_TERM) {
            for (id, (term, (hash, _))) in ids
                .iter_mut()
                .zip(document.terms.iter().zip(hashed_terms(&document)))
            {
                if *id == NO_TERM {
                    *id = terms.insert(hash, term.term.clone());
                    slots.push(SmallVec::new());
                    sorted.insert(term.term.clone(), *id);
                }
            }
            prof_since(PH_TERMS_INC, clock);
        }
        for &id in &ids {
            slots[id as usize].push(narrow);
        }
        drop(index);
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

    /// Call `read` with the slots below `bound` of the documents holding `term`, with the head
    /// locked for reading.
    pub fn read_slots<T>(
        &self,
        term: &str,
        bound: u64,
        read: impl FnOnce(&[u32]) -> T,
    ) -> T {
        let index = self.index.read();
        let id = index.terms.find(term_hash(term), term);
        read(if id == NO_TERM {
            &[]
        } else {
            Self::below(&index.slots[id as usize], bound)
        })
    }

    /// Call `visit` with each term starting with `prefix` that a document below `bound` holds,
    /// and its slots below `bound`, in order, with the head locked for reading.
    pub fn for_each_with_prefix(
        &self,
        prefix: &str,
        bound: u64,
        mut visit: impl FnMut(&str, &[u32]),
    ) {
        let index = self.index.read();
        for (term, &id) in index
            .sorted
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
        {
            if !term.starts_with(prefix) {
                break;
            }
            let slots = Self::below(&index.slots[id as usize], bound);
            if !slots.is_empty() {
                visit(term, slots);
            }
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
