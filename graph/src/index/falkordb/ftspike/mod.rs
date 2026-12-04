//! SPIKE S1 (throwaway, never merged): the copy-on-write head of the segments-plus-head
//! full-text design, end to end, to measure what a commit costs.
//!
//! What is real: a head (per-document forward records and per-term postings in persistent
//! maps), a term table with exact `df`, a `DocTable` saying where each document lives, sealed
//! segments in a compact byte layout with positions, per-2^16-container copy-on-write delete
//! sets, exact `live`. What is cut: the analyser (whitespace + lowercase), the query language
//! (one term), merges, persistence, the build (synchronous, one segment), the seal (inline, in
//! the commit that crosses the threshold, timed apart).
//!
//! The persistent maps are behind [`Backend`] so the same index runs on `imbl`, `rpds` and the
//! engine's own `CowBTree`.

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::cargo,
    reason = "spike code, never merged"
)]

pub mod backends;
pub mod engine;
pub mod maintenance;
#[cfg(test)]
mod maintenance_tests;
pub mod segment;
#[cfg(test)]
mod bench;

use std::collections::BTreeMap;
use std::sync::Arc;

use arcstr::ArcStr;
use roaring::RoaringBitmap;

pub use backends::{Backend, DocsOps, FwdOps, PostOps, TermsOps};
use segment::Segment;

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

/// Whitespace + lowercase, no stemming, no stopwords. Positions continue across fields.
pub fn analyse<'a>(fields: impl IntoIterator<Item = &'a str>) -> Doc {
    let mut by_term: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut pos = 0u32;
    for text in fields {
        for word in text.split_whitespace() {
            by_term.entry(word.to_lowercase()).or_default().push(pos);
            pos += 1;
        }
    }
    let mut doc = Doc {
        terms: Vec::with_capacity(by_term.len()),
        max_freq: 0,
        tokens: pos,
    };
    for (term, positions) in by_term {
        let freq = positions.len() as u32;
        doc.max_freq = doc.max_freq.max(freq);
        doc.terms.push(DocTerm {
            term: ArcStr::from(term),
            freq,
            positions: positions.into_boxed_slice(),
        });
    }
    doc
}

/// Delete set of one segment: copy-on-write per 2^16-id container.
#[derive(Clone, Default)]
pub struct DeleteSet {
    containers: Arc<BTreeMap<u64, Arc<RoaringBitmap>>>,
    len: u64,
}

impl DeleteSet {
    pub fn insert(
        &mut self,
        id: u64,
    ) {
        let map = Arc::make_mut(&mut self.containers);
        let c = map.entry(id >> 16).or_default();
        if Arc::make_mut(c).insert((id & 0xffff) as u32) {
            self.len += 1;
        }
    }

    pub fn contains(
        &self,
        id: u64,
    ) -> bool {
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
        earlier.containers.iter().all(|(high, old)| {
            self.containers
                .get(high)
                .is_some_and(|container| Arc::ptr_eq(old, container) || old.is_subset(container))
        })
    }

    pub fn heap_bytes(&self) -> usize {
        self.containers
            .values()
            .map(|c| c.serialized_size() + 48)
            .sum::<usize>()
            + self.containers.len() * 32
    }
}

#[derive(Clone)]
pub struct SegRef {
    pub id: u32,
    pub segment: Arc<Segment>,
    pub deleted: DeleteSet,
}

/// Where a document lives, packed in the `DocTable` value: `home << 32 | max_freq`, `home` 0 for
/// the head and `segment id + 1` otherwise.
const HEAD: u64 = 0;

fn pack(
    home: u64,
    max_freq: u32,
) -> u64 {
    (home << 32) | u64::from(max_freq)
}

#[derive(Default, Clone, Copy, Debug)]
pub struct CommitStats {
    pub sealed: bool,
}

/// One label's full-text index in one graph version. Clone is O(1) in its size.
#[derive(Clone)]
pub struct FtIndex<B: Backend> {
    pub fields: Arc<[ArcStr]>,
    pub live: u64,
    pub terms: B::Terms,
    pub docs: B::Docs,
    pub head_fwd: B::Fwd,
    pub head_post: B::Post,
    pub head_tokens: usize,
    pub head_docs: usize,
    pub segments: Arc<Vec<SegRef>>,
    pub next_seg: u32,
    pub seal_tokens: usize,
}

impl<B: Backend> FtIndex<B> {
    pub fn new(
        fields: Arc<[ArcStr]>,
        seal_tokens: usize,
    ) -> Self {
        Self {
            fields,
            live: 0,
            terms: Default::default(),
            docs: Default::default(),
            head_fwd: Default::default(),
            head_post: Default::default(),
            head_tokens: 0,
            head_docs: 0,
            segments: Arc::default(),
            next_seg: 0,
            seal_tokens,
        }
    }

    pub fn df(
        &self,
        term: &str,
    ) -> u64 {
        self.terms.df(term)
    }

    /// The initial build: every document as one segment, ids strictly ascending.
    pub fn build(
        &mut self,
        docs: &[(u64, Arc<Doc>)],
    ) {
        assert_eq!(self.live, 0);
        let seg = Segment::build(docs.iter().map(|(id, d)| (*id, &**d)));
        let sid = self.next_seg;
        self.next_seg += 1;
        // df from the segment's dictionary, in bulk.
        let dfs: Vec<(Term, u64)> = seg.terms_with_df().collect();
        self.terms.bulk_load(dfs);
        self.docs.bulk_load(
            docs.iter()
                .map(|(id, d)| (*id, pack(u64::from(sid) + 1, d.max_freq)))
                .collect(),
        );
        self.live = docs.len() as u64;
        Arc::make_mut(&mut self.segments).push(SegRef {
            id: sid,
            segment: Arc::new(seg),
            deleted: DeleteSet::default(),
        });
    }

    fn segment_slot(
        &self,
        sid: u32,
    ) -> usize {
        self.segments
            .binary_search_by_key(&sid, |s| s.id)
            .expect("segment of a live document")
    }

    /// Retire what `DocTable` holds for `id`, then add `new`.
    pub fn apply(
        &mut self,
        id: u64,
        new: Option<Arc<Doc>>,
    ) -> CommitStats {
        if B::BATCH {
            return self.apply_batched(id, new);
        }
        if let Some(packed) = self.docs.get(id) {
            let home = packed >> 32;
            if home == HEAD {
                let old = self.head_fwd.get(id).expect("head doc has a forward record");
                for t in &old.terms {
                    self.head_post.remove(&t.term, id);
                    self.terms.bump(&t.term, -1);
                }
                self.head_fwd.remove(id);
                self.head_tokens -= old.tokens as usize;
                self.head_docs -= 1;
            } else {
                let slot = self.segment_slot((home - 1) as u32);
                let segs = Arc::make_mut(&mut self.segments);
                let seg = &mut segs[slot];
                let segment = seg.segment.clone();
                segment.for_each_doc_term(id, |t| self.terms.bump_str(t, -1));
                seg.deleted.insert(id);
            }
            self.docs.remove(id);
            self.live -= 1;
        }
        if let Some(doc) = new {
            for t in &doc.terms {
                self.head_post.insert(&t.term, id);
                self.terms.bump(&t.term, 1);
            }
            self.docs.set(id, pack(HEAD, doc.max_freq));
            self.head_tokens += doc.tokens as usize;
            self.head_docs += 1;
            self.head_fwd.insert(id, doc);
            self.live += 1;
        }
        self.maybe_seal()
    }

    /// As `apply`, handing the term table and the postings one batch each.
    fn apply_batched(
        &mut self,
        id: u64,
        new: Option<Arc<Doc>>,
    ) -> CommitStats {
        let mut deltas: Vec<(Term, i64)> = Vec::new();
        let mut removes: Vec<(Term, u64)> = Vec::new();
        let mut adds: Vec<(Term, u64)> = Vec::new();
        let old_packed = self.docs.get(id);
        if let Some(packed) = old_packed {
            let home = packed >> 32;
            if home == HEAD {
                let old = self.head_fwd.get(id).expect("head doc has a forward record");
                for t in &old.terms {
                    removes.push((t.term.clone(), id));
                    deltas.push((t.term.clone(), -1));
                }
                self.head_fwd.remove(id);
                self.head_tokens -= old.tokens as usize;
                self.head_docs -= 1;
            } else {
                let slot = self.segment_slot((home - 1) as u32);
                let segs = Arc::make_mut(&mut self.segments);
                let seg = &mut segs[slot];
                let segment = seg.segment.clone();
                segment.for_each_doc_term(id, |t| deltas.push((Term::from(t), -1)));
                seg.deleted.insert(id);
            }
            self.live -= 1;
        }
        match &new {
            Some(doc) => {
                for t in &doc.terms {
                    adds.push((t.term.clone(), id));
                    deltas.push((t.term.clone(), 1));
                }
                self.docs.set(id, pack(HEAD, doc.max_freq));
                self.head_tokens += doc.tokens as usize;
                self.head_docs += 1;
                self.head_fwd.insert(id, doc.clone());
                self.live += 1;
            }
            None if old_packed.is_some() => self.docs.remove(id),
            None => {}
        }
        self.terms.bump_all(deltas);
        self.head_post.apply_all(removes, adds);
        self.maybe_seal()
    }

    fn maybe_seal(&mut self) -> CommitStats {
        let mut stats = CommitStats::default();
        if self.head_tokens >= self.seal_tokens {
            self.seal();
            stats.sealed = true;
        }
        stats
    }

    /// The head as a segment (inline here; off the lock in the design).
    pub fn seal(&mut self) {
        let docs = self.head_fwd.sorted();
        if docs.is_empty() {
            return;
        }
        let seg = Segment::build(docs.iter().map(|(id, d)| (*id, &**d)));
        let sid = self.next_seg;
        self.next_seg += 1;
        for (id, d) in &docs {
            self.docs.set(*id, pack(u64::from(sid) + 1, d.max_freq));
        }
        Arc::make_mut(&mut self.segments).push(SegRef {
            id: sid,
            segment: Arc::new(seg),
            deleted: DeleteSet::default(),
        });
        self.head_fwd = Default::default();
        self.head_post = Default::default();
        self.head_tokens = 0;
        self.head_docs = 0;
    }

    /// Every live document holding `term`, with its TFIDF score, ascending by id.
    pub fn query_term(
        &self,
        term: &str,
    ) -> Vec<(u64, f64)> {
        let term = term.to_lowercase();
        let df = self.terms.df(&term);
        if df == 0 {
            return Vec::new();
        }
        let n = (self.live + 1) as f64;
        let idf = (1.0 + n / df as f64).log2().floor();
        let mut out = Vec::new();
        for seg in self.segments.iter() {
            seg.segment.for_each_posting(&term, |id, freq, max_freq| {
                if !seg.deleted.contains(id) {
                    out.push((id, f64::from(freq) * idf / f64::from(max_freq.max(1))));
                }
            });
        }
        let mut ids = Vec::new();
        self.head_post.ids(&term, &mut ids);
        for id in ids {
            let doc = self.head_fwd.get(id).expect("head posting has a forward record");
            let freq = doc
                .terms
                .binary_search_by(|t| t.term.as_str().cmp(term.as_str()))
                .map(|i| doc.terms[i].freq)
                .unwrap_or(0);
            out.push((id, f64::from(freq) * idf / f64::from(doc.max_freq.max(1))));
        }
        out.sort_unstable_by_key(|(id, _)| *id);
        out
    }

    /// Bytes of the sealed parts (segments and delete sets); the persistent maps are measured
    /// by the counting allocator in the bench, since the crates expose no size.
    pub fn segment_bytes(&self) -> usize {
        self.segments
            .iter()
            .map(|s| s.segment.heap_bytes() + s.deleted.heap_bytes())
            .sum()
    }
}
