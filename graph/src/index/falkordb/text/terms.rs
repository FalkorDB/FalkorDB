//! The term table: each indexed term's [`PostingList`], found by hash.
//!
//! A copy-on-write hash trie. A version is one [`Arc`] bump, a lookup reads one node per level, and
//! a change copies the leaf it lands in and the path to it. A term whose last doc leaves goes with
//! it, so the table holds only what the version it belongs to can find. It keeps no order: prefix
//! and fuzzy queries walk the column's sorted dictionary instead.

use std::sync::Arc;

use arcstr::ArcStr;
use xxhash_rust::xxh3::xxh3_64;

use super::postings::{ARC_COUNTS, PostingList};

/// Hash bits one level takes.
const BITS: u32 = 4;
const FANOUT: usize = 1 << BITS;
/// Most terms a leaf holds before it becomes a branch, while the hash has bits left.
const LEAF_MAX: usize = 12;
/// Below this many terms a branch becomes a leaf again.
const LEAF_MIN: usize = LEAF_MAX / 2;

#[derive(Clone)]
struct Entry {
    hash: u64,
    term: ArcStr,
    list: PostingList,
}

#[derive(Clone)]
enum Node {
    /// In no order.
    Leaf(Arc<[Entry]>),
    Branch(Arc<Branch>),
}

#[derive(Clone)]
struct Branch {
    len: usize,
    children: [Node; FANOUT],
}

/// Where cleaning the table has got to: a term's hash, and a doc in its list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    hash: u64,
    doc: u64,
}

/// What a change did to a term's place in the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The term was there before and still is, or neither.
    Kept,
    /// The term is new.
    Added,
    /// The term's last doc left, and it with it.
    Removed,
}

/// The terms of one column; see the module docs.
#[derive(Clone)]
pub struct Terms {
    root: Node,
}

impl Default for Terms {
    fn default() -> Self {
        Self {
            root: Node::Leaf(Arc::default()),
        }
    }
}

/// The hash `term` is in the table under.
#[must_use]
pub fn hash_of(term: &str) -> u64 {
    xxh3_64(term.as_bytes())
}

/// The child `hash` is under, `level` branches down. The high bits come first, so the table is in
/// order of hash.
const fn slot(
    hash: u64,
    level: u32,
) -> usize {
    (hash >> (u64::BITS - (level + 1) * BITS)) as usize % FANOUT
}

impl Terms {
    /// How many terms there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.root.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The docs holding `term`, if any does.
    #[must_use]
    pub fn get(
        &self,
        term: &str,
    ) -> Option<&PostingList> {
        let hash = hash_of(term);
        let mut node = &self.root;
        let mut level = 0;
        loop {
            match node {
                Node::Leaf(entries) => {
                    return entries
                        .iter()
                        .find(|e| e.hash == hash && e.term == term)
                        .map(|e| &e.list);
                }
                Node::Branch(b) => {
                    node = &b.children[slot(hash, level)];
                    level += 1;
                }
            }
        }
    }

    /// Change the docs holding `term`, whose [`hash_of`] is `hash`, with `change`.
    pub fn update(
        &mut self,
        hash: u64,
        term: &str,
        change: impl FnOnce(&mut PostingList),
    ) -> Outcome {
        debug_assert_eq!(hash, hash_of(term));
        self.root.update(hash, 0, term, change)
    }

    /// Drop the dead docs of the one leaf `at` points to, and move `at` to the next leaf of the
    /// table, or back to the start after the last. A term left without docs is taken out and
    /// returned.
    pub fn clean(
        &mut self,
        at: &mut Cursor,
        alive: &impl Fn(u64) -> bool,
    ) -> Option<ArcStr> {
        let Some(entry) = self.root.at_or_after(at.hash, 0) else {
            *at = Cursor::default();
            return None;
        };
        let (hash, term) = (entry.hash, entry.term.clone());
        let from = if hash == at.hash { at.doc } else { 0 };
        // On a clone, so a leaf of live docs copies no path to it.
        let mut list = entry.list.clone();
        let before = list.len();
        let next = list.clean(from, alive);
        // A 64-bit hash two terms share is as good as never, and then only one is cleaned.
        *at = next.map_or_else(
            || Cursor {
                hash: hash.wrapping_add(1),
                doc: 0,
            },
            |doc| Cursor { hash, doc },
        );
        if list.len() == before {
            return None;
        }
        let outcome = self.root.update(hash, 0, &term, |slot| *slot = list);
        (outcome == Outcome::Removed).then_some(term)
    }

    /// Heap bytes of the table and its lists, shared or not.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.root.heap_bytes()
    }
}

impl Node {
    fn len(&self) -> usize {
        match self {
            Self::Leaf(entries) => entries.len(),
            Self::Branch(b) => b.len,
        }
    }

    fn update(
        &mut self,
        hash: u64,
        level: u32,
        term: &str,
        change: impl FnOnce(&mut PostingList),
    ) -> Outcome {
        match self {
            Self::Leaf(entries) => {
                if let Some(i) = entries
                    .iter()
                    .position(|e| e.hash == hash && e.term == term)
                {
                    let slots = Arc::make_mut(entries);
                    change(&mut slots[i].list);
                    if slots[i].list.is_empty() {
                        let rest = slots[..i].iter().chain(&slots[i + 1..]).cloned();
                        *entries = rest.collect();
                        return Outcome::Removed;
                    }
                    return Outcome::Kept;
                }
                let mut list = PostingList::default();
                change(&mut list);
                if list.is_empty() {
                    return Outcome::Kept;
                }
                let entry = Entry {
                    hash,
                    term: ArcStr::from(term),
                    list,
                };
                let len = entries.len() + 1;
                let all = entries.iter().cloned().chain([entry]);
                if len <= LEAF_MAX || (level + 1) * BITS > u64::BITS {
                    // Copied at its size: most leaves hold few terms, and room to grow adds up.
                    *entries = all.collect::<Vec<_>>().into();
                } else {
                    let mut lists: [Vec<Entry>; FANOUT] = Default::default();
                    for e in all {
                        lists[slot(e.hash, level)].push(e);
                    }
                    *self = Self::Branch(Arc::new(Branch {
                        len,
                        children: lists.map(|l| Self::Leaf(l.into())),
                    }));
                }
                Outcome::Added
            }
            Self::Branch(b) => {
                let b = Arc::make_mut(b);
                let outcome = b.children[slot(hash, level)].update(hash, level + 1, term, change);
                match outcome {
                    Outcome::Kept => {}
                    Outcome::Added => b.len += 1,
                    Outcome::Removed => {
                        b.len -= 1;
                        if b.len < LEAF_MIN {
                            let mut entries = Vec::with_capacity(b.len);
                            for child in &b.children {
                                child.collect(&mut entries);
                            }
                            *self = Self::Leaf(entries.into());
                        }
                    }
                }
                outcome
            }
        }
    }

    /// The term of the least hash that is at least `hash`.
    fn at_or_after(
        &self,
        hash: u64,
        level: u32,
    ) -> Option<&Entry> {
        match self {
            Self::Leaf(entries) => entries
                .iter()
                .filter(|e| e.hash >= hash)
                .min_by_key(|e| e.hash),
            Self::Branch(b) => {
                let first = slot(hash, level);
                b.children[first].at_or_after(hash, level + 1).or_else(|| {
                    b.children[first + 1..]
                        .iter()
                        .find_map(|c| c.at_or_after(0, level + 1))
                })
            }
        }
    }

    fn collect(
        &self,
        out: &mut Vec<Entry>,
    ) {
        match self {
            Self::Leaf(entries) => out.extend(entries.iter().cloned()),
            Self::Branch(b) => b.children.iter().for_each(|c| c.collect(out)),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Leaf(entries) => {
                ARC_COUNTS
                    + size_of_val(&entries[..])
                    + entries
                        .iter()
                        .map(|e| ARC_COUNTS + e.term.len() + e.list.heap_bytes())
                        .sum::<usize>()
            }
            Self::Branch(b) => {
                ARC_COUNTS
                    + size_of::<Branch>()
                    + b.children.iter().map(Self::heap_bytes).sum::<usize>()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::super::postings::Posting;
    use super::*;

    type Model = BTreeMap<String, BTreeSet<u64>>;

    fn contents(
        terms: &Terms,
        names: &Model,
    ) -> Model {
        let mut out = Model::new();
        for term in names.keys() {
            if let Some(list) = terms.get(term) {
                let docs = out.entry(term.clone()).or_default();
                list.for_each_leaf(|leaf| leaf.for_each(|id, _| assert!(docs.insert(id))));
            }
        }
        out
    }

    #[test]
    fn matches_a_model_as_docs_come_and_die() {
        let mut terms = Terms::default();
        let mut model = Model::new();
        let mut live = BTreeSet::new();
        let mut held = Vec::new();
        let mut at = Cursor::default();
        let mut count = 0;
        let mut x = 0x2545_F491_4F6C_DD1D_u64;
        for doc in 1..30_000_u64 {
            for _ in 0..3 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // A few terms in most docs, most in few.
                let term = format!("t{}", (x % 9_000) >> (x >> 60));
                let docs = model.entry(term.clone()).or_default();
                if docs.insert(doc) {
                    let before = terms.get(&term).is_some();
                    let outcome = terms.update(hash_of(&term), &term, |list| {
                        list.push(
                            doc,
                            Posting {
                                freq: 1,
                                positions: &[],
                            },
                        );
                    });
                    assert_eq!(outcome == Outcome::Added, !before);
                    count += usize::from(!before);
                }
            }
            live.insert(doc);
            if doc % 3 != 0 {
                live.remove(&((x >> 20) % doc));
            }
            if terms.clean(&mut at, &|d| live.contains(&d)).is_some() {
                count -= 1;
            }
            assert_eq!(terms.len(), count);
            if doc % 5_000 == 0 {
                held.push((terms.clone(), contents(&terms, &model)));
            }
        }
        // One whole pass from the start leaves exactly the live docs.
        at = Cursor::default();
        loop {
            terms.clean(&mut at, &|d| live.contains(&d));
            if at == Cursor::default() {
                break;
            }
        }
        let names = model.clone();
        for docs in model.values_mut() {
            docs.retain(|d| live.contains(d));
        }
        model.retain(|_, docs| !docs.is_empty());
        assert_eq!(contents(&terms, &names), model);
        assert_eq!(terms.len(), model.len());
        for (terms, then) in &held {
            assert_eq!(&contents(terms, &names), then);
            assert_eq!(terms.len(), then.len());
        }
        loop {
            terms.clean(&mut at, &|_| false);
            if at == Cursor::default() {
                break;
            }
        }
        assert!(terms.is_empty());
        assert!(matches!(terms.root, Node::Leaf(_)), "shrunk to one leaf");
    }
}
