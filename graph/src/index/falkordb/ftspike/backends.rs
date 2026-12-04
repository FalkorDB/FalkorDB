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
    /// Every term starting with `prefix` and its `df`, in term order. Spike P2: only the
    /// `imbl` term table (backends `imbl` and `hybrid`) implements it.
    fn with_prefix(
        &self,
        _prefix: &str,
    ) -> Vec<(Term, u64)> {
        unimplemented!("prefix expansion on this backend")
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

    fn with_prefix(
        &self,
        prefix: &str,
    ) -> Vec<(Term, u64)> {
        self.range::<_, str>((std::ops::Bound::Included(prefix), std::ops::Bound::Unbounded))
            .take_while(|(term, _)| term.starts_with(prefix))
            .map(|(term, df)| (term.clone(), *df))
            .collect()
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

// ---- rpds: red-black trees -----------------------------------------------------------------

#[derive(Clone)]
pub struct Rpds;

type RbMap<K, V> = rpds::RedBlackTreeMapSync<K, V>;
type RbSet<K> = rpds::RedBlackTreeSetSync<K>;

#[derive(Clone)]
pub struct RpdsTerms(RbMap<Term, u64>);
#[derive(Clone)]
pub struct RpdsDocs(RbMap<u64, u64>);
#[derive(Clone)]
pub struct RpdsFwd(RbMap<u64, Arc<Doc>>);
#[derive(Clone)]
pub struct RpdsPost(RbSet<(Term, u64)>);

impl Default for RpdsTerms {
    fn default() -> Self {
        Self(RbMap::new_sync())
    }
}
impl Default for RpdsDocs {
    fn default() -> Self {
        Self(RbMap::new_sync())
    }
}
impl Default for RpdsFwd {
    fn default() -> Self {
        Self(RbMap::new_sync())
    }
}
impl Default for RpdsPost {
    fn default() -> Self {
        Self(RbSet::new_sync())
    }
}

impl Backend for Rpds {
    const NAME: &'static str = "rpds";
    type Terms = RpdsTerms;
    type Docs = RpdsDocs;
    type Fwd = RpdsFwd;
    type Post = RpdsPost;
}

impl TermsOps for RpdsTerms {
    fn df(
        &self,
        t: &str,
    ) -> u64 {
        self.0.get(t).copied().unwrap_or(0)
    }

    fn bump(
        &mut self,
        t: &Term,
        delta: i64,
    ) {
        let v = self.df(t).checked_add_signed(delta).expect("df >= 0");
        if v == 0 {
            self.0.remove_mut(t.as_str());
        } else {
            self.0.insert_mut(t.clone(), v);
        }
    }

    fn bump_str(
        &mut self,
        t: &str,
        delta: i64,
    ) {
        // rpds has no `get_mut`: find the stored key to avoid allocating one.
        let key = self
            .0
            .get_key_value(t)
            .map_or_else(|| Term::from(t), |(k, _)| k.clone());
        self.bump(&key, delta);
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(Term, u64)>,
    ) {
        for (t, v) in sorted {
            self.0.insert_mut(t, v);
        }
    }

    fn len(&self) -> usize {
        self.0.size()
    }
}

impl DocsOps for RpdsDocs {
    fn get(
        &self,
        id: u64,
    ) -> Option<u64> {
        self.0.get(&id).copied()
    }

    fn set(
        &mut self,
        id: u64,
        v: u64,
    ) {
        self.0.insert_mut(id, v);
    }

    fn remove(
        &mut self,
        id: u64,
    ) {
        self.0.remove_mut(&id);
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(u64, u64)>,
    ) {
        for (k, v) in sorted {
            self.0.insert_mut(k, v);
        }
    }
}

impl FwdOps for RpdsFwd {
    fn get(
        &self,
        id: u64,
    ) -> Option<Arc<Doc>> {
        self.0.get(&id).cloned()
    }

    fn insert(
        &mut self,
        id: u64,
        d: Arc<Doc>,
    ) {
        self.0.insert_mut(id, d);
    }

    fn remove(
        &mut self,
        id: u64,
    ) {
        self.0.remove_mut(&id);
    }

    fn sorted(&self) -> Vec<(u64, Arc<Doc>)> {
        self.0.iter().map(|(k, v)| (*k, v.clone())).collect()
    }
}

impl PostOps for RpdsPost {
    // Flat `(term, id)` set: rpds has no `get_mut`, so a nested set would be copied whole-path
    // twice per change (the clone out bumps its refcount).
    fn insert(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        self.0.insert_mut((t.clone(), id));
    }

    fn remove(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        self.0.remove_mut(&(t.clone(), id));
    }

    fn ids(
        &self,
        t: &str,
        out: &mut Vec<u64>,
    ) {
        let t = Term::from(t);
        out.extend(
            self.0
                .range((t.clone(), 0)..=(t, u64::MAX))
                .map(|(_, id)| *id),
        );
    }
}

// ---- the engine's CowBTree: tuple trees, values encoded as the tuple's doc ---------------------
//
// A CowBTree is a set of `(key, doc)` tuples with no value slot, so a map is the set of
// `(key, value)` tuples and an update is a remove plus an insert. The forward records hold heap
// documents, which no tuple can, so they stay on `imbl` here.

use crate::index::falkordb::data_structures::cow_btree::{CowBTree, StrRanges, StrTree};
use std::ops::Bound;

#[derive(Clone)]
pub struct Cow;

/// imbl for the term table and the head, the CowBTree `u64` tree for the DocTable.
#[derive(Clone)]
pub struct Hybrid;

impl Backend for Hybrid {
    const NAME: &'static str = "hybrid";
    type Terms = imbl::OrdMap<Term, u64>;
    type Docs = CowDocs;
    type Fwd = imbl::OrdMap<u64, Arc<Doc>>;
    type Post = imbl::OrdMap<Term, imbl::OrdSet<u64>>;
}

/// The same CowBTree structures, written once per commit with `remove_batch`/`insert_batch`.
#[derive(Clone)]
pub struct CowBatch;

impl Backend for CowBatch {
    const NAME: &'static str = "cowbatch";
    const BATCH: bool = true;
    type Terms = CowTerms;
    type Docs = CowDocs;
    type Fwd = imbl::OrdMap<u64, Arc<Doc>>;
    type Post = CowPost;
}

#[derive(Clone, Default)]
pub struct CowTerms {
    tree: StrTree,
    len: usize,
}
#[derive(Clone)]
pub struct CowDocs(CowBTree);
#[derive(Clone, Default)]
pub struct CowPost(StrTree);

impl Default for CowDocs {
    fn default() -> Self {
        Self(CowBTree::new())
    }
}

impl Backend for Cow {
    const NAME: &'static str = "cow";
    type Terms = CowTerms;
    type Docs = CowDocs;
    type Fwd = imbl::OrdMap<u64, Arc<Doc>>;
    type Post = CowPost;
}

fn str_point(
    tree: &StrTree,
    t: &Term,
) -> StrRanges {
    StrRanges::new(
        tree,
        vec![(Bound::Included(t.clone()), Bound::Included(t.clone()))],
    )
}

impl TermsOps for CowTerms {
    fn df(
        &self,
        t: &str,
    ) -> u64 {
        str_point(&self.tree, &Term::from(t)).next().unwrap_or(0)
    }

    fn bump(
        &mut self,
        t: &Term,
        delta: i64,
    ) {
        let old = str_point(&self.tree, t).next();
        let new = old
            .unwrap_or(0)
            .checked_add_signed(delta)
            .expect("df >= 0");
        if let Some(old) = old {
            let _ = self.tree.remove(t.clone(), old);
        } else {
            self.len += 1;
        }
        if new > 0 {
            let _ = self.tree.insert(t.clone(), new);
        } else {
            self.len -= 1;
        }
    }

    fn bump_str(
        &mut self,
        t: &str,
        delta: i64,
    ) {
        self.bump(&Term::from(t), delta);
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(Term, u64)>,
    ) {
        self.len = sorted.len();
        self.tree = StrTree::from_sorted(&sorted);
    }

    fn len(&self) -> usize {
        self.len
    }

    fn bump_all(
        &mut self,
        mut deltas: Vec<(Term, i64)>,
    ) {
        let t0 = std::time::Instant::now();
        deltas.sort_by(|a, b| a.0.cmp(&b.0));
        let mut removes = Vec::new();
        let mut adds = Vec::new();
        let mut i = 0;
        while i < deltas.len() {
            let t = deltas[i].0.clone();
            let mut d = 0;
            while i < deltas.len() && deltas[i].0 == t {
                d += deltas[i].1;
                i += 1;
            }
            if d == 0 {
                continue;
            }
            let old = str_point(&self.tree, &t).next();
            let new = old.unwrap_or(0).checked_add_signed(d).expect("df >= 0");
            match old {
                Some(o) => removes.push((t.clone(), o)),
                None => self.len += 1,
            }
            if new > 0 {
                adds.push((t, new));
            } else {
                self.len -= 1;
            }
        }
        let t1 = std::time::Instant::now();
        self.tree.remove_batch(&removes);
        let t2 = std::time::Instant::now();
        self.tree.insert_batch(&adds);
        let t3 = std::time::Instant::now();
        prof(0, t1 - t0);
        prof(1, t2 - t1);
        prof(2, t3 - t2);
    }
}

impl DocsOps for CowDocs {
    fn get(
        &self,
        id: u64,
    ) -> Option<u64> {
        self.0.first_doc(id)
    }

    fn set(
        &mut self,
        id: u64,
        v: u64,
    ) {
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
        if let Some(old) = self.0.first_doc(id) {
            let _ = self.0.remove(id, old);
        }
    }

    fn bulk_load(
        &mut self,
        sorted: Vec<(u64, u64)>,
    ) {
        self.0 = CowBTree::from_sorted(&sorted);
    }
}

impl PostOps for CowPost {
    fn insert(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        let _ = self.0.insert(t.clone(), id);
    }

    fn remove(
        &mut self,
        t: &Term,
        id: u64,
    ) {
        let _ = self.0.remove(t.clone(), id);
    }

    fn ids(
        &self,
        t: &str,
        out: &mut Vec<u64>,
    ) {
        out.extend(str_point(&self.0, &Term::from(t)));
    }

    fn apply_all(
        &mut self,
        mut removes: Vec<(Term, u64)>,
        mut adds: Vec<(Term, u64)>,
    ) {
        removes.sort();
        adds.sort();
        // A (term, id) both removed and added in one commit stays.
        let both: Vec<(Term, u64)> = removes
            .iter()
            .filter(|r| adds.binary_search(r).is_ok())
            .cloned()
            .collect();
        removes.retain(|r| both.binary_search(r).is_err());
        adds.retain(|a| both.binary_search(a).is_err());
        let t0 = std::time::Instant::now();
        self.0.remove_batch(&removes);
        self.0.insert_batch(&adds);
        prof(3, t0.elapsed());
    }
}

/// Spike profiling: ns spent in [term lookups, term remove_batch, term insert_batch, postings].
pub static PROF: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn prof(
    i: usize,
    d: std::time::Duration,
) {
    PROF[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}
