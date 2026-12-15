//! The term table: each indexed term's [`PostingList`], found by hash.
//!
//! A copy-on-write hash trie. A version is one [`Arc`] bump, and a lookup reads one node per level.
//! It keeps no order: prefix and fuzzy queries walk the column's sorted dictionary instead.
//!
//! # Shared lists
//!
//! The trie is copy-on-write, but the [`Term`]s in it are not: versions share them, and a new doc
//! goes into the lists its terms have already, in place ([`Term::push`]). So writing a doc copies a
//! path of the trie only for a term no doc had before.
//!
//! That is safe since a doc's number is never used for another doc, in any version. A list may then
//! hold docs a version knows nothing of: those written after it, or by a version that was given up.
//! Its doc table does not have them, so it reads them as dead.
//!
//! Dropping a doc is another matter. It may be dead in one version and alive in the one before, so
//! [`Terms::clean`] puts a new term, with a list of its own, in the version that cleans.

use std::sync::Arc;

use arcstr::ArcStr;
use parking_lot::Mutex;
use xxhash_rust::xxh3::xxh3_64;

use super::postings::{ARC_COUNTS, Posting, PostingList};

/// Hash bits one level takes.
const BITS: u32 = 4;
const FANOUT: usize = 1 << BITS;
/// Most terms a leaf holds before it becomes a branch, while the hash has bits left.
const LEAF_MAX: usize = 12;
/// Below this many terms a branch becomes a leaf again.
const LEAF_MIN: usize = LEAF_MAX / 2;

/// A term and the docs holding it, shared by the versions that have it.
pub struct Term {
    word: ArcStr,
    list: Mutex<PostingList>,
}

impl Term {
    /// A term whose first doc is `id`.
    #[must_use]
    pub fn new(
        word: &str,
        id: u64,
        posting: Posting<'_>,
    ) -> Self {
        let mut list = PostingList::default();
        list.push(id, posting);
        Self {
            word: ArcStr::from(word),
            list: Mutex::new(list),
        }
    }

    /// Add doc `id`, whose number is above every doc's any version has put in the list.
    pub fn push(
        &self,
        id: u64,
        posting: Posting<'_>,
    ) {
        self.list.lock().push(id, posting);
    }

    /// The list as it is now.
    #[must_use]
    pub fn list(&self) -> PostingList {
        self.list.lock().clone()
    }

    /// Read the list as it is now, with its [`PostingList::len_until`] `last`. A short list is read
    /// where it is, which holds off writers for as long as its one leaf takes; a longer one is
    /// copied first, as in [`Self::list`].
    pub fn read<T>(
        &self,
        last: u64,
        read: impl FnOnce(&PostingList, usize) -> T,
    ) -> T {
        let list = self.list.lock();
        let len = list.len_until(last);
        if list.is_short() {
            return read(&list, len);
        }
        let copy = list.clone();
        drop(list);
        read(&copy, len)
    }

    /// [`PostingList::len_until`] of the list as it is now.
    #[must_use]
    pub fn len_until(
        &self,
        last: u64,
    ) -> usize {
        self.list.lock().len_until(last)
    }
}

#[derive(Clone)]
struct Entry {
    hash: u64,
    term: Arc<Term>,
}

impl Entry {
    fn is(
        &self,
        hash: u64,
        word: &str,
    ) -> bool {
        self.hash == hash && self.term.word == word
    }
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

    /// The term `word`, if a doc holds it.
    #[must_use]
    pub fn get(
        &self,
        word: &str,
    ) -> Option<&Term> {
        let hash = hash_of(word);
        let mut node = &self.root;
        let mut level = 0;
        loop {
            match node {
                Node::Leaf(entries) => {
                    return entries.iter().find(|e| e.is(hash, word)).map(|e| &*e.term);
                }
                Node::Branch(b) => {
                    node = &b.children[slot(hash, level)];
                    level += 1;
                }
            }
        }
    }

    /// The term of each of `keys`, `(hash_of(word), word)`. They are looked for together, a level
    /// at a time, so that the reads of memory each has to wait for overlap.
    #[must_use]
    pub fn get_all(
        &self,
        keys: &[(u64, &str)],
    ) -> Vec<Option<&Term>> {
        let mut nodes = vec![&self.root; keys.len()];
        let mut level = 0;
        loop {
            let mut deeper = false;
            for (node, (hash, _)) in nodes.iter_mut().zip(keys) {
                if let Node::Branch(b) = *node {
                    *node = &b.children[slot(*hash, level)];
                    deeper = true;
                }
            }
            if !deeper {
                break;
            }
            level += 1;
        }
        nodes
            .into_iter()
            .zip(keys)
            .map(|(node, (hash, word))| match node {
                Node::Leaf(entries) => entries.iter().find(|e| e.is(*hash, word)).map(|e| &*e.term),
                Node::Branch(_) => unreachable!("walked down to the leaves"),
            })
            .collect()
    }

    /// Put `term` in, whose word is not there yet and has [`hash_of`] `hash`.
    pub fn insert(
        &mut self,
        hash: u64,
        term: Term,
    ) {
        debug_assert_eq!(hash, hash_of(&term.word));
        self.root.insert(
            Entry {
                hash,
                term: Arc::new(term),
            },
            0,
        );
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
        let (hash, word) = (entry.hash, entry.term.word.clone());
        let from = if hash == at.hash { at.doc } else { 0 };
        let mut list = entry.term.list();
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
        let gone = list.is_empty();
        let term = (!gone).then(|| {
            Arc::new(Term {
                word: word.clone(),
                list: Mutex::new(list),
            })
        });
        self.root.replace(hash, 0, &word, term);
        gone.then_some(word)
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

    /// Add `entry`, `level` branches down.
    fn insert(
        &mut self,
        entry: Entry,
        level: u32,
    ) {
        match self {
            Self::Leaf(entries) => {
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
            }
            Self::Branch(b) => {
                let b = Arc::make_mut(b);
                b.len += 1;
                b.children[slot(entry.hash, level)].insert(entry, level + 1);
            }
        }
    }

    /// Put `term` in the place of the term `word`, which is there, or nothing.
    fn replace(
        &mut self,
        hash: u64,
        level: u32,
        word: &str,
        term: Option<Arc<Term>>,
    ) {
        match self {
            Self::Leaf(entries) => {
                let i = entries
                    .iter()
                    .position(|e| e.is(hash, word))
                    .expect("the term is there");
                if let Some(term) = term {
                    Arc::make_mut(entries)[i].term = term;
                } else {
                    let rest = entries[..i].iter().chain(&entries[i + 1..]).cloned();
                    *entries = rest.collect();
                }
            }
            Self::Branch(b) => {
                let b = Arc::make_mut(b);
                b.len -= usize::from(term.is_none());
                b.children[slot(hash, level)].replace(hash, level + 1, word, term);
                if b.len < LEAF_MIN {
                    let mut entries = Vec::with_capacity(b.len);
                    for child in &b.children {
                        child.collect(&mut entries);
                    }
                    *self = Self::Leaf(entries.into());
                }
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
                        .map(|e| {
                            2 * ARC_COUNTS
                                + size_of::<Term>()
                                + e.term.word.len()
                                + e.term.list.lock().heap_bytes()
                        })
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
        last: u64,
    ) -> Model {
        let mut out = Model::new();
        for term in names.keys() {
            if let Some(list) = terms.get(term) {
                let docs = out.entry(term.clone()).or_default();
                let list = list.list();
                list.for_each_leaf(|leaf| {
                    leaf.for_each(|id, _| assert!(id > last || docs.insert(id)));
                });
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
                    let posting = Posting {
                        freq: 1,
                        positions: &[],
                    };
                    let hash = hash_of(&term);
                    if let [Some(there)] = terms.get_all(&[(hash, &term)])[..] {
                        there.push(doc, posting);
                    } else {
                        terms.insert(hash, Term::new(&term, doc, posting));
                        count += 1;
                    }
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
                held.push((terms.clone(), doc, contents(&terms, &model, doc)));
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
        assert_eq!(contents(&terms, &names, u64::MAX), model);
        assert_eq!(terms.len(), model.len());
        for (terms, last, then) in &held {
            assert_eq!(&contents(terms, &names, *last), then);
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
