//! The persistent maps the index keeps, by role, and one implementation per candidate (Q2).

use std::sync::Arc;

use super::{Doc, Term};

/// term -> df, live terms only (a term at 0 leaves).
pub trait TermsOps: Clone + Default + Send + Sync {
    fn df(
        &self,
        t: &str,
    ) -> u64;
    fn bump(
        &mut self,
        t: &Term,
        delta: i64,
    );
    /// As `bump`, for a term the caller holds only as `&str` (a segment's dictionary).
    fn bump_str(
        &mut self,
        t: &str,
        delta: i64,
    );
    fn bulk_load(
        &mut self,
        sorted: Vec<(Term, u64)>,
    );
    fn len(&self) -> usize;
    /// P4: identities of the leaf pages, when the map is a page tree (to count pages a commit
    /// rewrites), and `(tuples, bytes)` per page with the tree's height.
    fn page_ids(&self) -> Option<Vec<usize>> {
        None
    }
    fn page_shape(&self) -> Option<(Vec<(usize, usize)>, usize)> {
        None
    }
    /// One commit's df changes at once (batching backends override).
    fn bump_all(
        &mut self,
        deltas: Vec<(Term, i64)>,
    ) {
        for (t, d) in deltas {
            self.bump(&t, d);
        }
    }
}

/// entity id -> packed (home, maxFreq).
pub trait DocsOps: Clone + Default + Send + Sync {
    fn get(
        &self,
        id: u64,
    ) -> Option<u64>;
    fn set(
        &mut self,
        id: u64,
        v: u64,
    );
    fn remove(
        &mut self,
        id: u64,
    );
    fn bulk_load(
        &mut self,
        sorted: Vec<(u64, u64)>,
    );
}

/// The head's forward records: entity id -> its document.
pub trait FwdOps: Clone + Default + Send + Sync {
    fn get(
        &self,
        id: u64,
    ) -> Option<Arc<Doc>>;
    fn insert(
        &mut self,
        id: u64,
        d: Arc<Doc>,
    );
    fn remove(
        &mut self,
        id: u64,
    );
    fn sorted(&self) -> Vec<(u64, Arc<Doc>)>;
    fn for_each(
        &self,
        f: impl FnMut(u64, &Arc<Doc>),
    );
}

/// The head's postings: the set of `(term, id)`.
pub trait PostOps: Clone + Default + Send + Sync {
    fn insert(
        &mut self,
        t: &Term,
        id: u64,
    );
    fn remove(
        &mut self,
        t: &Term,
        id: u64,
    );
    fn ids(
        &self,
        t: &str,
        out: &mut Vec<u64>,
    );
    fn page_ids(&self) -> Option<Vec<usize>> {
        None
    }
    fn page_shape(&self) -> Option<(Vec<(usize, usize)>, usize)> {
        None
    }
    /// One commit's postings changes at once.
    fn apply_all(
        &mut self,
        removes: Vec<(Term, u64)>,
        adds: Vec<(Term, u64)>,
    ) {
        for (t, id) in removes {
            self.remove(&t, id);
        }
        for (t, id) in adds {
            self.insert(&t, id);
        }
    }
}

pub trait Backend: Clone + Send + Sync + 'static {
    const NAME: &'static str;
    /// Whether the index hands a commit's changes over in batches.
    const BATCH: bool = false;
    type Terms: TermsOps;
    type Docs: DocsOps;
    type Fwd: FwdOps;
    type Post: PostOps;
}

// ---- imbl (the maintained fork of `im`): B-trees ----------------------------------------------

#[derive(Clone)]
pub struct Imbl;

impl Backend for Imbl {
    const NAME: &'static str = "imbl";
    type Terms = imbl::OrdMap<Term, u64>;
    type Docs = imbl::OrdMap<u64, u64>;
    type Fwd = imbl::OrdMap<u64, Arc<Doc>>;
    type Post = imbl::OrdMap<Term, imbl::OrdSet<u64>>;
}

impl TermsOps for imbl::OrdMap<Term, u64> {
    fn df(
        &self,
        t: &str,
    ) -> u64 {
        self.get(t).copied().unwrap_or(0)
    }

    fn bump(
        &mut self,
        t: &Term,
        delta: i64,
    ) {
        match self.get_mut(t.as_str()) {
            Some(v) => {
                *v = v.checked_add_signed(delta).expect("df stays >= 0");
                if *v == 0 {
                    self.remove(t.as_str());
                }
            }
            None => {
                assert!(delta > 0);
                self.insert(t.clone(), delta as u64);
            }
        }
    }

    fn bump_str(
        &mut self,
        t: &str,
        delta: i64,
    ) {
        match self.get_mut(t) {
            Some(v) => {
                *v = v.checked_add_signed(delta).expect("df stays >= 0");
                if *v == 0 {
                    self.remove(t);
                }
            }
            None => {
                assert!(delta > 0);
                self.insert(Term::from(t), delta as u64);
            }
        }
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(Term, u64)>,
    ) {
        *self = sorted.into_iter().collect();
    }

    fn len(&self) -> usize {
        imbl::OrdMap::len(self)
    }
}

impl DocsOps for imbl::OrdMap<u64, u64> {
    fn get(
        &self,
        id: u64,
    ) -> Option<u64> {
        imbl::OrdMap::get(self, &id).copied()
    }

    fn set(
        &mut self,
        id: u64,
        v: u64,
    ) {
        self.insert(id, v);
    }

    fn remove(
        &mut self,
        id: u64,
    ) {
        imbl::OrdMap::remove(self, &id);
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(u64, u64)>,
    ) {
        *self = sorted.into_iter().collect();
    }
}

impl FwdOps for imbl::OrdMap<u64, Arc<Doc>> {
    fn get(
        &self,
        id: u64,
    ) -> Option<Arc<Doc>> {
        imbl::OrdMap::get(self, &id).cloned()
    }

    fn insert(
        &mut self,
        id: u64,
        d: Arc<Doc>,
    ) {
        imbl::OrdMap::insert(self, id, d);
    }

    fn remove(
        &mut self,
        id: u64,
    ) {
        imbl::OrdMap::remove(self, &id);
    }

    fn sorted(&self) -> Vec<(u64, Arc<Doc>)> {
        self.iter().map(|(k, v)| (*k, v.clone())).collect()
    }

    fn for_each(
        &self,
        mut f: impl FnMut(u64, &Arc<Doc>),
    ) {
        self.iter().for_each(|(k, v)| f(*k, v));
    }
}

impl PostOps for imbl::OrdMap<Term, imbl::OrdSet<u64>> {
    fn insert(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        match self.get_mut(t.as_str()) {
            Some(set) => {
                set.insert(id);
            }
            None => {
                imbl::OrdMap::insert(self, t.clone(), imbl::OrdSet::unit(id));
            }
        }
    }

    fn remove(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        let empty = {
            let set = self.get_mut(t.as_str()).expect("posting held");
            set.remove(&id);
            set.is_empty()
        };
        if empty {
            imbl::OrdMap::remove(self, t.as_str());
        }
    }

    fn ids(
        &self,
        t: &str,
        out: &mut Vec<u64>,
    ) {
        if let Some(set) = self.get(t) {
            out.extend(set.iter().copied());
        }
    }
}

// ---- the hybrid of S1/P1/P4 ("H"): imbl maps, the document table on the engine u64 tree ------

use crate::index::falkordb::data_structures::cow_btree::CowBTree;

#[derive(Clone)]
pub struct Hybrid;

impl Backend for Hybrid {
    const NAME: &'static str = "hybrid";
    type Terms = imbl::OrdMap<Term, u64>;
    type Docs = CowDocs;
    type Fwd = imbl::OrdMap<u64, Arc<Doc>>;
    type Post = imbl::OrdMap<Term, imbl::OrdSet<u64>>;
}

#[derive(Clone)]
pub struct CowDocs(CowBTree, Option<imbl::Vector<u64>>);

/// SPIKE P19: an entity with no entry in the flat map.
const NO_ENTRY: u64 = u64::MAX;

impl Default for CowDocs {
    fn default() -> Self {
        // P19: with the switch, a persistent vector indexed by entity id (the B-tree stays empty).
        Self(CowBTree::new(), super::spike_flat_entity_map().then(imbl::Vector::new))
    }
}

impl CowDocs {
    /// P8: bytes of the tree's nodes; P19: of the flat map's leaves (64 entries of 8 B) and one
    /// pointer per leaf above them.
    pub fn heap_bytes(&self) -> usize {
        match &self.1 {
            Some(flat) => flat.len() * 8 + flat.len().div_ceil(64) * 8,
            None => self.0.heap_bytes(),
        }
    }
}

impl DocsOps for CowDocs {
    fn get(
        &self,
        id: u64,
    ) -> Option<u64> {
        if let Some(flat) = &self.1 {
            return flat.get(id as usize).copied().filter(|&v| v != NO_ENTRY);
        }
        self.0.first_doc(id)
    }

    fn set(
        &mut self,
        id: u64,
        v: u64,
    ) {
        if let Some(flat) = &mut self.1 {
            assert_ne!(v, NO_ENTRY, "the flat map's empty marker");
            let at = id as usize;
            if at >= flat.len() {
                let missing = at + 1 - flat.len();
                flat.extend(std::iter::repeat_n(NO_ENTRY, missing));
            }
            if flat[at] != v {
                flat.set(at, v);
            }
            return;
        }
        if let Some(old) = self.0.first_doc(id) {
            if old == v {
                return;
            }
            let _ = self.0.remove(id, old);
        }
        let _ = self.0.insert(id, v);
    }

    fn remove(
        &mut self,
        id: u64,
    ) {
        if let Some(flat) = &mut self.1 {
            if (id as usize) < flat.len() && flat[id as usize] != NO_ENTRY {
                flat.set(id as usize, NO_ENTRY);
            }
            return;
        }
        if let Some(old) = self.0.first_doc(id) {
            let _ = self.0.remove(id, old);
        }
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(u64, u64)>,
    ) {
        if let Some(flat) = &mut self.1 {
            *flat = imbl::Vector::new();
            for (id, v) in sorted {
                self.set(id, v);
            }
            return;
        }
        self.0 = CowBTree::from_sorted(&sorted);
    }
}

/// Spike profiling: ns spent in [term lookups, term remove_batch, term insert_batch, postings
/// batch], then the P4 phases of `Version::apply` (see `PHASES`).
pub static PROF: [std::sync::atomic::AtomicU64; 19] = [const { std::sync::atomic::AtomicU64::new(0) }; 19];

/// P4 phases of one `Version::apply`, indices into `PROF`.
pub const PH_TERMS_DEC: usize = 4; // old document's terms: segment term-list walk + df - 1
pub const PH_TERMS_INC: usize = 5; // new document's terms: df + 1 (batched: the whole df batch)
pub const PH_POST_REMOVE: usize = 6; // head postings, old document (when it was in the head)
pub const PH_POST_INSERT: usize = 7; // head postings, new document (batched: the whole batch)
pub const PH_DOCS: usize = 8; // document table get / remove / set
pub const PH_FORWARD: usize = 9; // head forward records
pub const PH_DELETE: usize = 10; // delete set of the old document's container
/// P7: the buffered tree's staged tree tuples (adds and removals), and on every side the fork of
/// the published version, the publish, and the drop of what the commit replaced.
pub const PH_STAGED: usize = 11;
pub const PH_FORK: usize = 12;
pub const PH_PUBLISH: usize = 13;
pub const PH_RETIRE: usize = 14;
/// P9: the trees' document lengths (BM25), set by the writer.
pub const PH_LENGTHS: usize = 15;
/// P29: the dictionary, term text to id, for the new document (with the array's switch on).
pub const PH_LOOKUP: usize = 16;
/// P32, the shared head: making its lock exclusive, and the new words' inserts into its ordered
/// map. [`PH_TERMS_INC`] is then their inserts into the hash table, with a posting list each.
pub const PH_LOCK_WAIT: usize = 17;
pub const PH_WORDS_IN_ORDER: usize = 18;
pub const PHASES: [(&str, usize); 15] = [
    ("lock-wait", PH_LOCK_WAIT),
    ("words-in-order", PH_WORDS_IN_ORDER),
    ("lookup", PH_LOOKUP),
    ("staged-tuples", PH_STAGED),
    ("fork", PH_FORK),
    ("publish", PH_PUBLISH),
    ("retire", PH_RETIRE),
    ("terms-", PH_TERMS_DEC),
    ("terms+", PH_TERMS_INC),
    ("post-", PH_POST_REMOVE),
    ("post+", PH_POST_INSERT),
    ("doctable", PH_DOCS),
    ("forward", PH_FORWARD),
    ("deleteset", PH_DELETE),
    ("lengths", PH_LENGTHS),
];

pub fn prof_since(
    i: usize,
    since: &mut std::time::Instant,
) {
    let now = std::time::Instant::now();
    PROF[i].fetch_add((now - *since).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *since = now;
}

fn prof(
    i: usize,
    d: std::time::Duration,
) {
    PROF[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

