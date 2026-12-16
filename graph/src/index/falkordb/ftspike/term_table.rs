//! SPIKE P29: cheaper parts for the segment store's writer, each behind its own switch:
//! - [`HashedTerms`]: term text to dense id, by a hash the caller brings ([`CARRY_HASH`]: the one
//!   the analysis computed), one document's terms at a time ([`LOOK_UP_TOGETHER`]);
//! - [`IdTrie`]: a persistent array by term id with small nodes, for the document frequencies
//!   ([`SMALL_NODE_COUNTS`]) and for the head's postings ([`HEAD_BY_ID`]).

use std::hash::BuildHasher;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use rustc_hash::FxBuildHasher;

use super::{Doc, Term};

/// The dictionary uses the hash in [`super::DocTerm::hash`] instead of hashing the text again.
pub const CARRY_HASH: u8 = 1;
/// A document's terms are looked up in the dictionary together, one step of all of them at a
/// time, so that their cache misses overlap.
pub const LOOK_UP_TOGETHER: u8 = 2;
/// A head's postings are an [`IdTrie`] by term id instead of an ordered map by term text.
pub const HEAD_BY_ID: u8 = 4;
/// The document frequencies are an [`IdTrie`] instead of a vector with nodes of 64.
pub const SMALL_NODE_COUNTS: u8 = 8;
/// A commit's private head holds its documents only: no postings and no frequency changes for the
/// documents it adds. A reader searches the documents, whose terms are sorted.
pub const LIGHT_PRIVATE_HEADS: u8 = 16;

static SWITCHES: AtomicU8 = AtomicU8::new(0);

pub fn spike_set_writer_switches(switches: u8) {
    SWITCHES.store(switches, Ordering::Relaxed);
}

pub fn writer_switch(switch: u8) -> bool {
    SWITCHES.load(Ordering::Relaxed) & switch != 0
}

/// Checks only, a deliberate mistake each: 1, a term is taken for another of the same hash;
/// 2, a term's lookup gets its neighbour's answer; 3, a removal from the postings by id is lost;
/// 4, a frequency in the small-node array never passes 5; 5, the changes
/// a merge leaves for the writer are dropped; 6, a light private head's newest document is not
/// counted.
pub static P29_BREAK: AtomicU8 = AtomicU8::new(0);

pub fn broken(fault: u8) -> bool {
    P29_BREAK.load(Ordering::Relaxed) == fault
}

/// The hash a term is found by.
pub fn term_hash(term: &str) -> u32 {
    (FxBuildHasher.hash_one(term) >> 32) as u32
}

#[derive(Clone, Copy)]
struct Slot {
    hash: u32,
    /// [`NO_TERM`] when empty.
    id: u32,
}

pub const NO_TERM: u32 = u32::MAX;

/// Term text to dense id: open addressing over `(hash, id)`, the texts by id.
#[derive(Default)]
pub struct HashedTerms {
    slots: Vec<Slot>,
    pub terms: Vec<Term>,
}

impl HashedTerms {
    fn slot_matching(
        &self,
        mut at: usize,
        hash: u32,
    ) -> usize {
        let mask = self.slots.len() - 1;
        loop {
            let slot = self.slots[at & mask];
            if slot.id == NO_TERM || slot.hash == hash {
                return at & mask;
            }
            at += 1;
        }
    }

    /// The id of `term` from the first slot at or after `at` that holds it.
    fn find_from(
        &self,
        mut at: usize,
        hash: u32,
        term: &str,
    ) -> u32 {
        loop {
            at = self.slot_matching(at, hash);
            let id = self.slots[at].id;
            if id == NO_TERM || self.terms[id as usize].as_str() == term || broken(1) {
                return id;
            }
            at += 1;
        }
    }

    pub fn find(
        &self,
        hash: u32,
        term: &str,
    ) -> u32 {
        if self.slots.is_empty() {
            return NO_TERM;
        }
        self.find_from(hash as usize, hash, term)
    }

    /// [`Self::find`] for each of `terms`, appended to `ids`: first every slot, then every
    /// candidate's text pointer, then the texts.
    pub fn find_all<'t>(
        &self,
        terms: impl Iterator<Item = (u32, &'t str)> + Clone,
        ids: &mut Vec<u32>,
    ) {
        let start = ids.len();
        if self.slots.is_empty() {
            ids.extend(terms.map(|_| NO_TERM));
            return;
        }
        let mut slots: smallvec::SmallVec<[u32; 128]> = smallvec::SmallVec::new();
        slots.extend(
            terms
                .clone()
                .map(|(hash, _)| self.slot_matching(hash as usize, hash) as u32),
        );
        let mut texts: smallvec::SmallVec<[(u32, *const u8); 128]> = smallvec::SmallVec::new();
        texts.extend(slots.iter().map(|&slot| {
            let id = self.slots[slot as usize].id;
            (
                id,
                self.terms
                    .get(id as usize)
                    .map_or(std::ptr::null(), |term| term.as_ptr()),
            )
        }));
        for (((hash, term), &slot), &(id, text)) in terms.zip(&slots).zip(&texts) {
            // `text` is only there to have been loaded with the others.
            std::hint::black_box(text);
            ids.push(
                if id == NO_TERM || self.terms[id as usize].as_str() == term || broken(1) {
                    id
                } else {
                    self.find_from(slot as usize + 1, hash, term)
                },
            );
        }
        if broken(2) {
            ids[start..].rotate_left(1);
        }
    }

    /// Give `term`, which the table does not hold, the next id.
    pub fn insert(
        &mut self,
        hash: u32,
        term: Term,
    ) -> u32 {
        if (self.terms.len() + 1) * 4 > self.slots.len() * 3 {
            let size = (self.slots.len() * 2).max(64);
            let old = std::mem::replace(
                &mut self.slots,
                vec![
                    Slot {
                        hash: 0,
                        id: NO_TERM
                    };
                    size
                ],
            );
            for slot in old.into_iter().filter(|slot| slot.id != NO_TERM) {
                self.place(slot);
            }
        }
        let id = u32::try_from(self.terms.len()).expect("fewer than 2^32 terms");
        assert_ne!(id, NO_TERM, "fewer than 2^32 - 1 terms");
        self.terms.push(term);
        self.place(Slot { hash, id });
        id
    }

    fn place(
        &mut self,
        slot: Slot,
    ) {
        let mask = self.slots.len() - 1;
        let mut at = slot.hash as usize & mask;
        while self.slots[at].id != NO_TERM {
            at = (at + 1) & mask;
        }
        self.slots[at] = slot;
    }

    pub fn heap_bytes(&self) -> usize {
        let text: usize = self.terms.iter().map(|term| term.len() + 24).sum();
        self.slots.capacity() * 8 + self.terms.capacity() * 8 + text
    }
}

/// The hash of each of `document`'s terms with its text: carried, or computed here.
pub fn hashed_terms(document: &Doc) -> impl Iterator<Item = (u32, &str)> + Clone {
    let carried = writer_switch(CARRY_HASH);
    document.terms.iter().map(move |term| {
        (
            if carried {
                term.hash
            } else {
                term_hash(&term.term)
            },
            term.term.as_str(),
        )
    })
}

const BRANCH: usize = 16;

#[derive(Clone)]
enum Node<T, const LEAF: usize> {
    Branch([Option<Arc<Node<T, LEAF>>>; BRANCH]),
    Leaf([T; LEAF]),
}

/// A persistent array indexed from 0, whose entries start as the default: branches of 16 and
/// leaves of `LEAF` (a power of two). A clone is O(1); a change copies the nodes above the entry
/// that another version still holds. An absent node reads as defaults.
#[derive(Clone)]
pub struct IdTrie<T, const LEAF: usize> {
    root: Option<Arc<Node<T, LEAF>>>,
    /// Branch levels above the leaves.
    height: u32,
    default: T,
}

impl<T: Clone + Default, const LEAF: usize> Default for IdTrie<T, LEAF> {
    fn default() -> Self {
        Self {
            root: None,
            height: 0,
            default: T::default(),
        }
    }
}

impl<T: Clone + Default, const LEAF: usize> IdTrie<T, LEAF> {
    fn capacity(height: u32) -> usize {
        LEAF << (4 * height)
    }

    fn child_at(
        at: usize,
        level: u32,
    ) -> usize {
        (at / Self::capacity(level - 1)) % BRANCH
    }

    pub fn get(
        &self,
        at: usize,
    ) -> &T {
        if at >= Self::capacity(self.height) {
            return &self.default;
        }
        let (mut node, mut level) = (self.root.as_deref(), self.height);
        loop {
            match node {
                None => return &self.default,
                Some(Node::Leaf(entries)) => return &entries[at % LEAF],
                Some(Node::Branch(children)) => {
                    node = children[Self::child_at(at, level)].as_deref();
                    level -= 1;
                }
            }
        }
    }

    pub fn get_mut(
        &mut self,
        at: usize,
    ) -> &mut T {
        while at >= Self::capacity(self.height) {
            if let Some(root) = self.root.take() {
                let mut children = [const { None }; BRANCH];
                children[0] = Some(root);
                self.root = Some(Arc::new(Node::Branch(children)));
            }
            self.height += 1;
        }
        let (mut place, mut level) = (&mut self.root, self.height);
        loop {
            let node = place.get_or_insert_with(|| {
                Arc::new(if level == 0 {
                    Node::Leaf(std::array::from_fn(|_| T::default()))
                } else {
                    Node::Branch([const { None }; BRANCH])
                })
            });
            match Arc::make_mut(node) {
                Node::Leaf(entries) => return &mut entries[at % LEAF],
                Node::Branch(children) => {
                    place = &mut children[Self::child_at(at, level)];
                    level -= 1;
                }
            }
        }
    }

    /// Bytes of this version's nodes, each with its 16 B of counts.
    pub fn heap_bytes(&self) -> usize {
        fn nodes<T, const LEAF: usize>(node: &Node<T, LEAF>) -> usize {
            1 + match node {
                Node::Leaf(_) => 0,
                Node::Branch(children) => children
                    .iter()
                    .flatten()
                    .map(|child| nodes(child))
                    .sum::<usize>(),
            }
        }
        self.root.as_deref().map_or(0, nodes) * (std::mem::size_of::<Node<T, LEAF>>() + 16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Versions of the trie against versions of a map, every version read again at the end.
    #[test]
    fn ftp29_trie_versions() {
        let mut trie = IdTrie::<u32, 32>::default();
        let mut model = std::collections::BTreeMap::<usize, u32>::new();
        let mut versions = Vec::new();
        let mut state = 7u64;
        for step in 0..20_000u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let at = ((state >> 33) as usize) % [40, 600, 70_000, 3_000_000][step as usize % 4];
            *trie.get_mut(at) = step;
            model.insert(at, step);
            if step % 100 == 0 {
                versions.push((trie.clone(), model.clone()));
            }
        }
        for (trie, model) in &versions {
            for at in (0..700)
                .chain(model.keys().copied())
                .chain([3_000_001, 1 << 30])
            {
                assert_eq!(
                    *trie.get(at),
                    model.get(&at).copied().unwrap_or(0),
                    "entry {at}"
                );
            }
        }
    }

    /// Terms of one hash, and of one slot, are told apart, one by one and together.
    #[test]
    fn ftp29_hash_collisions() {
        let fault = std::env::var("FTP_P29_BREAK")
            .ok()
            .and_then(|fault| fault.parse().ok());
        P29_BREAK.store(fault.unwrap_or(0), Ordering::Relaxed);
        let mut table = HashedTerms::default();
        let names: Vec<String> = (0..5_000).map(|i| format!("term{i}")).collect();
        let hash =
            |i: usize| [0, 64, 128, u32::MAX][i % 4] + (i as u32 % 3) * u32::from(i % 4 != 3);
        for (i, name) in names.iter().enumerate() {
            assert_eq!(table.find(hash(i), name), NO_TERM);
            assert_eq!(table.insert(hash(i), Term::from(name.as_str())), i as u32);
        }
        let mut ids = Vec::new();
        table.find_all(
            names
                .iter()
                .enumerate()
                .map(|(i, name)| (hash(i), name.as_str())),
            &mut ids,
        );
        for (i, name) in names.iter().enumerate() {
            assert_eq!(table.find(hash(i), name), i as u32);
            assert_eq!(ids[i], i as u32);
        }
        ids.clear();
        table.find_all([(0, "absent"), (9, "absent too")].into_iter(), &mut ids);
        assert_eq!(ids, [NO_TERM, NO_TERM]);
    }
}
