//! SPIKE P6, question 2: a buffered tree in place of segments. An in-memory head (P1's [`Head`])
//! takes the writes; when it has taken `seal_tokens` tokens of work it is frozen, and a
//! background merge applies it, off the commit lock, to ONE copy-on-write string tree (the
//! `TextIndex` of `feat/native-fulltext`, with the P5 branch fixes) and publishes the new tree
//! in a maintenance commit.
//!
//! How a removed or replaced document leaves the tree (the choice built here): the writer, which
//! has the old value in hand as side A's writer does, stages the tree tuples of the version it
//! replaces. They ride in the head as a *removal*, and the document's id goes in the head's
//! `supersedes` set. Until the head is merged, a reader drops the hits older layers give for an
//! id a newer layer supersedes; the merge removes the staged tuples from the tree and adds the
//! head's documents, after which the set is gone with the head. The tree therefore holds no dead
//! posting past one merge, and its statistics are exact once corrected by the layers' deltas.
//!
//! A layer is the active head or a frozen one. A document's newest version is in exactly one
//! layer or in the tree.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;

use super::backends::{
    FwdOps, Hybrid, PH_DELETE, PH_FORK, PH_FORWARD, PH_POST_INSERT, PH_POST_REMOVE, PH_PUBLISH, PH_RETIRE,
    PH_STAGED, PH_TERMS_DEC, PH_TERMS_INC, PostOps, prof_since,
};
use super::maintenance::Head;
use super::query::Query;
use super::reader::{
    HeadPlace, Hits, TreePlace, Want, evaluate, finish, plan, tree_df, tree_terms_with_prefix,
};
use super::{DeleteSet, Doc, Term};
use crate::index::falkordb::data_structures::cow_btree::spike_rewrites;
use crate::index::falkordb::encode::{ColumnKey, KeyKind};
use crate::index::falkordb::text::TextIndex;
use crate::index::falkordb::tuples::EncodedTuples;

/// One document as the writer hands it over: what the head is queried by, and what the tree gets.
pub type Analysed = (Arc<Doc>, Arc<EncodedTuples>);

/// One change of a commit.
pub struct Prepared {
    pub id: u64,
    /// The version being replaced or removed, when it is not in the active head (it is in the
    /// tree or in a frozen head).
    pub old: Option<Analysed>,
    /// The version being replaced or removed is in the active head.
    pub in_head: bool,
    pub new: Option<Analysed>,
}

#[derive(Clone)]
pub struct Layer {
    pub sequence: u64,
    pub head: Head<Hybrid>,
    /// The tree tuples of each document in the head.
    pub staged: imbl::OrdMap<u64, Arc<EncodedTuples>>,
    /// The tree tuples of the older version (in the tree or an older layer) of each document
    /// this layer replaced or removed.
    pub removals: imbl::OrdMap<u64, Arc<EncodedTuples>>,
    /// The ids of `removals`.
    pub supersedes: DeleteSet,
    /// Per key, documents added by this layer less documents it took away. Entries stay at zero,
    /// so the keys are a superset of the head's terms.
    pub df_delta: imbl::OrdMap<Term, i64>,
    pub live_delta: i64,
    /// Tokens added and tokens superseded: what the freeze threshold counts.
    pub work_tokens: usize,
}

impl Layer {
    fn new(sequence: u64) -> Self {
        Self {
            sequence,
            head: Head::new(sequence as u32),
            staged: imbl::OrdMap::new(),
            removals: imbl::OrdMap::new(),
            supersedes: DeleteSet::default(),
            df_delta: imbl::OrdMap::new(),
            live_delta: 0,
            work_tokens: 0,
        }
    }

    fn bump(
        &mut self,
        document: &Doc,
        by: i64,
    ) {
        for term in &document.terms {
            match self.df_delta.get_mut(&term.term) {
                Some(delta) => *delta += by,
                None => {
                    self.df_delta.insert(term.term.clone(), by);
                }
            }
        }
        self.live_delta += by;
    }

    fn apply(
        &mut self,
        change: Prepared,
    ) {
        let id = change.id;
        let mut clock = Instant::now();
        if change.in_head {
            let old = FwdOps::get(&self.head.forward, id).expect("the writer saw it in the head");
            prof_since(PH_FORWARD, &mut clock);
            for term in &old.terms {
                PostOps::remove(&mut self.head.postings, &term.term, id);
            }
            prof_since(PH_POST_REMOVE, &mut clock);
            FwdOps::remove(&mut self.head.forward, id);
            self.head.tokens -= old.tokens as usize;
            self.head.documents -= 1;
            prof_since(PH_FORWARD, &mut clock);
            self.staged.remove(&id);
            prof_since(PH_STAGED, &mut clock);
            self.bump(&old, -1);
            prof_since(PH_TERMS_DEC, &mut clock);
        } else if let Some((old, tuples)) = change.old {
            self.removals.insert(id, tuples);
            prof_since(PH_STAGED, &mut clock);
            self.supersedes.insert(id);
            self.work_tokens += old.tokens as usize;
            prof_since(PH_DELETE, &mut clock);
            self.bump(&old, -1);
            prof_since(PH_TERMS_DEC, &mut clock);
        }
        if let Some((document, tuples)) = change.new {
            for term in &document.terms {
                PostOps::insert(&mut self.head.postings, &term.term, id);
            }
            prof_since(PH_POST_INSERT, &mut clock);
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.work_tokens += document.tokens as usize;
            self.bump(&document, 1);
            prof_since(PH_TERMS_INC, &mut clock);
            FwdOps::insert(&mut self.head.forward, id, document);
            prof_since(PH_FORWARD, &mut clock);
            self.staged.insert(id, tuples);
            prof_since(PH_STAGED, &mut clock);
        }
    }
}

/// One published version: the tree, the frozen heads waiting for their merge (oldest first) and
/// the active head. Clone is O(1) in the index size.
#[derive(Clone)]
pub struct BufVersion {
    pub tree: TextIndex,
    pub frozen: Arc<Vec<Arc<Layer>>>,
    pub head: Layer,
    /// The sequence of the last layer merged into `tree`.
    pub merged_through: u64,
}

impl BufVersion {
    pub fn live_documents(&self) -> u64 {
        let delta: i64 = self.frozen.iter().map(|layer| layer.live_delta).sum::<i64>() + self.head.live_delta;
        (self.tree.docs() as i64 + delta) as u64
    }

    /// Exact for this version: the tree's count from its page headers, corrected by what the
    /// layers added and took away.
    pub fn document_frequency(
        &self,
        key: &str,
    ) -> u64 {
        let mut held = tree_df(&self.tree, key) as i64;
        for layer in self.frozen.iter().map(|layer| &**layer).chain(std::iter::once(&self.head)) {
            if let Some(delta) = layer.df_delta.get(key) {
                held += *delta;
            }
        }
        held.max(0) as u64
    }

    fn terms_with_prefix(
        &self,
        prefix: &str,
    ) -> Vec<String> {
        let mut terms = tree_terms_with_prefix(&self.tree, prefix);
        for layer in self.frozen.iter().map(|layer| &**layer).chain(std::iter::once(&self.head)) {
            terms.extend(
                layer
                    .df_delta
                    .range(Term::from(prefix)..)
                    .take_while(|(term, _)| term.starts_with(prefix))
                    .map(|(term, _)| term.to_string()),
            );
        }
        terms.sort_unstable();
        terms.dedup();
        terms
    }

    /// The live documents matching `query`: tree, frozen heads, head; a hit of an older layer is
    /// dropped when a newer layer supersedes its document.
    pub fn search(
        &self,
        query: &Query,
        scored: bool,
        want: Want,
    ) -> Hits {
        let Some(plan) = plan(
            query,
            self.live_documents(),
            |key| self.document_frequency(key),
            |prefix| self.terms_with_prefix(prefix),
        ) else {
            return Hits::new();
        };
        let mut out = Hits::new();
        let newer_than = |from: usize| -> Vec<&DeleteSet> {
            self.frozen[from..]
                .iter()
                .map(|layer| &layer.supersedes)
                .chain(std::iter::once(&self.head.supersedes))
                .collect()
        };
        evaluate(
            &TreePlace {
                index: &self.tree,
                dead: newer_than(0),
            },
            &plan,
            scored,
            want,
            &mut out,
        );
        let mut ends = vec![out.len()];
        for (at, layer) in self.frozen.iter().enumerate() {
            evaluate(
                &HeadPlace {
                    head: &layer.head,
                    dead: newer_than(at + 1),
                },
                &plan,
                scored,
                want,
                &mut out,
            );
            ends.push(out.len());
        }
        evaluate(
            &HeadPlace {
                head: &self.head.head,
                dead: Vec::new(),
            },
            &plan,
            scored,
            want,
            &mut out,
        );
        ends.push(out.len());
        finish(out, &ends, want)
    }
}

/// What one merge of a frozen head into the tree did.
#[derive(Clone, Debug)]
pub struct MergeEvent {
    /// Frozen heads merged in this one batch.
    pub layers: u64,
    pub head_documents: u64,
    pub removed_documents: u64,
    pub work_tokens: u64,
    pub tuples_removed: u64,
    pub tuples_added: u64,
    pub off_lock: Duration,
    pub held: Duration,
    /// Leaf pages, leaf bytes, branch nodes, branch child slots the merge wrote.
    pub rewrote: [u64; 4],
}

pub struct BufStore {
    published: ArcSwap<BufVersion>,
    lock: Mutex<()>,
    seal_tokens: usize,
    pub writer_commits: AtomicU64,
    pub rebased_commits: AtomicU64,
    pub longest_rebase: AtomicU64,
    pub longest_maintenance_hold: AtomicU64,
    /// The most frozen heads a version ever held.
    pub most_frozen: AtomicU64,
    /// The writer retiring the versions it held after a commit: longest, and how many over 1 ms.
    pub longest_writer_drop: AtomicU64,
    pub slow_writer_drops: AtomicU64,
}

impl BufStore {
    pub fn new(
        tree: TextIndex,
        seal_tokens: usize,
    ) -> Self {
        Self {
            published: ArcSwap::from_pointee(BufVersion {
                tree,
                frozen: Arc::new(Vec::new()),
                head: Layer::new(1),
                merged_through: 0,
            }),
            lock: Mutex::new(()),
            seal_tokens,
            writer_commits: AtomicU64::new(0),
            rebased_commits: AtomicU64::new(0),
            longest_rebase: AtomicU64::new(0),
            longest_maintenance_hold: AtomicU64::new(0),
            most_frozen: AtomicU64::new(0),
            longest_writer_drop: AtomicU64::new(0),
            slow_writer_drops: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> Arc<BufVersion> {
        self.published.load_full()
    }

    /// One writer commit (one writer at a time). The changes are applied to a fork of the
    /// published version off the lock; under the lock, a maintenance commit that came in
    /// meanwhile is taken over by adopting its tree: the merge touches only the tree and the
    /// list of frozen heads, the writer only the active head, so nothing is replayed.
    pub fn commit(
        &self,
        changes: Vec<Prepared>,
    ) {
        self.commit_or_flush(changes, false);
    }

    /// Freeze the head whatever its size, so a merge empties it into the tree.
    pub fn flush(&self) {
        self.commit_or_flush(Vec::new(), true);
    }

    fn commit_or_flush(
        &self,
        changes: Vec<Prepared>,
        flush: bool,
    ) {
        let mut phase = Instant::now();
        let base = self.published.load_full();
        let mut next = (*base).clone();
        prof_since(PH_FORK, &mut phase);
        for change in changes {
            next.head.apply(change);
        }
        if next.head.work_tokens >= self.seal_tokens || (flush && next.head.work_tokens > 0) {
            let fresh = Layer::new(next.head.sequence + 1);
            let frozen = std::mem::replace(&mut next.head, fresh);
            Arc::make_mut(&mut next.frozen).push(Arc::new(frozen));
        }
        let mut phase = Instant::now();
        let guard = self.lock.lock().unwrap();
        let current = self.published.load_full();
        if !Arc::ptr_eq(&current, &base) {
            let clock = Instant::now();
            next.tree = current.tree.clone();
            next.merged_through = current.merged_through;
            let merged = next.merged_through;
            Arc::make_mut(&mut next.frozen).retain(|layer| layer.sequence > merged);
            self.rebased_commits.fetch_add(1, Ordering::Relaxed);
            self.longest_rebase.fetch_max(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.most_frozen.fetch_max(next.frozen.len() as u64, Ordering::Relaxed);
        let old = self.published.swap(Arc::new(next));
        drop(guard);
        prof_since(PH_PUBLISH, &mut phase);
        self.writer_commits.fetch_add(1, Ordering::Relaxed);
        // The writer may be the last holder of the version a merge replaced: it then frees the
        // pages the merge rewrote.
        let clock = Instant::now();
        drop((old, current, base));
        let took = clock.elapsed().as_nanos() as u64;
        prof_since(PH_RETIRE, &mut phase);
        self.longest_writer_drop.fetch_max(took, Ordering::Relaxed);
        if took > 1_000_000 {
            self.slow_writer_drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Merge every frozen head there is into the tree, as one batch: build the new tree off the
    /// lock, publish it under the lock. One caller at a time. A version a later head of the
    /// batch supersedes never reaches the tree: its add and the removal cancel.
    pub fn merge_one(&self) -> Option<MergeEvent> {
        let version = self.published.load_full();
        let last = version.frozen.last()?.sequence;
        let layers: Vec<Arc<Layer>> = version.frozen.iter().cloned().collect();
        let before = spike_rewrites();
        let clock = Instant::now();
        let mut pending: std::collections::BTreeMap<u64, &Arc<EncodedTuples>> = std::collections::BTreeMap::new();
        let (mut removes, mut adds) = (EncodedTuples::default(), EncodedTuples::default());
        for layer in &layers {
            for (id, tuples) in layer.removals.iter() {
                if pending.remove(id).is_none() {
                    for (key, id) in tuples.tags(KeyKind::Text) {
                        removes.push(KeyKind::Text, ColumnKey::Tag(key.clone()), *id);
                    }
                }
            }
            for (id, tuples) in layer.staged.iter() {
                pending.insert(*id, tuples);
            }
        }
        for tuples in pending.values() {
            for (key, id) in tuples.tags(KeyKind::Text) {
                adds.push(KeyKind::Text, ColumnKey::Tag(key.clone()), *id);
            }
        }
        drop(pending);
        let mut tree = version.tree.clone();
        if !removes.is_empty() {
            tree.remove_encoded(&removes);
        }
        if !adds.is_empty() {
            tree.add_encoded(&adds);
        }
        let (tuples_removed, tuples_added) = (removes.len() as u64, adds.len() as u64);
        drop((removes, adds));
        let off_lock = clock.elapsed();
        let after = spike_rewrites();
        drop(version);

        let guard = self.lock.lock().unwrap();
        let clock = Instant::now();
        let current = self.published.load_full();
        let mut next = (*current).clone();
        next.tree = tree;
        next.merged_through = last;
        Arc::make_mut(&mut next.frozen).retain(|held| held.sequence > last);
        let old = self.published.swap(Arc::new(next));
        let held = clock.elapsed();
        drop(guard);
        self.longest_maintenance_hold.fetch_max(held.as_nanos() as u64, Ordering::Relaxed);
        drop((old, current));
        Some(MergeEvent {
            layers: layers.len() as u64,
            head_documents: layers.iter().map(|layer| layer.head.documents as u64).sum(),
            removed_documents: layers.iter().map(|layer| layer.removals.len() as u64).sum(),
            work_tokens: layers.iter().map(|layer| layer.work_tokens as u64).sum(),
            tuples_removed,
            tuples_added,
            off_lock,
            held,
            rewrote: std::array::from_fn(|slot| after[slot] - before[slot]),
        })
    }
}
