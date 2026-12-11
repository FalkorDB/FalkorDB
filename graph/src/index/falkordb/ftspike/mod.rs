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

pub mod backends;
pub mod maintenance;
pub mod buffered;
pub mod query;
pub mod reader;
pub mod segment;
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
    pub positions: Box<[u32]>,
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

    /// Leaves of 64 lengths (256 B and a 16 B header) and the branches above them (64
    /// pointers a node): an estimate from the vector's length, not a measurement.
    pub fn heap_bytes(&self) -> usize {
        let leaves = self.by_entity.len().div_ceil(64);
        leaves * (256 + 16) + leaves.div_ceil(64) * (64 * 8 + 16) * 2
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

