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
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;

use super::backends::{
    CowDocs, DocsOps, FwdOps, Hybrid, PH_DELETE, PH_DOCS, PH_FORK, PH_FORWARD, PH_POST_INSERT, PH_POST_REMOVE, PH_PUBLISH, PH_RETIRE,
    PH_LENGTHS, PH_STAGED, PH_TERMS_DEC, PH_TERMS_INC, PostOps, prof_since,
};
use super::maintenance::{Head, HeadRows};
use super::segment::Row;
use super::query::Query;
use super::reader::{
    HeadPlace, Hits, PRICE_NO_ENTITY, TreePlace, Want, evaluate, finish, plan, pricing, spike_bm25, tree_df,
    tree_holds, tree_terms_with_prefix,
};
use super::{
    DEFERRED_EXACT, DeleteSet, DfArray, Doc, Lengths, Term, TermDictionary, retire_if, spike_deferred_deletes, spike_df_array,
};
use arcstr::ArcStr;
use super::maintenance::CommitTimeline;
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
    /// P8 ([`BufVersion::ids`]): the document ids of the old and the new version; `id` is then
    /// the entity, and the tuples of `old` and `new` carry these ids.
    pub old_document: u64,
    pub new_document: u64,
    /// P24, deferred deletes: the text of the version being replaced or removed, when it is in
    /// the tree and `old` is left for the folder to analyse.
    pub old_text: Option<ArcStr>,
}

/// P8: how the buffered tree names documents. [`IDS_ENTITY`] is P6's: by entity id.
/// [`IDS_DOCUMENT`]: every create and update takes the next document id, so a posting added to a
/// term's run goes at its end; an entity map (entity -> document id) and a flat document table
/// (document id -> entity) come with it. [`IDS_LAZY`]: as that, and the old version of an
/// updated or deleted document is only marked dead in a bitmap; its postings stay in the tree.
pub const IDS_ENTITY: u8 = 0;
pub const IDS_DOCUMENT: u8 = 1;
pub const IDS_LAZY: u8 = 2;

/// SPIKE P16: one change of a private head, as the folder replays it into the shared head. `old`
/// is the replaced or removed version wherever it lived when the writer committed.
#[derive(Clone)]
pub struct FoldChange {
    pub id: u64,
    pub old: Option<Analysed>,
    pub new: Option<Analysed>,
    /// P24: the old version's text, for the folder to analyse, when `old` was not analysed.
    pub old_text: Option<ArcStr>,
}

/// SPIKE P24, exact deferred deletes: one old version a private head deleted or replaced whose
/// frequency changes the folder makes. `document` is its record when a layer held it; `None`: it
/// is in the tree, where a query looks it up by key.
#[derive(Clone)]
pub struct DeferredOld {
    pub id: u64,
    pub document: Option<Arc<Doc>>,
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
    /// P16, a private head only: its changes in commit order, for the folder.
    pub changes: Vec<FoldChange>,
    /// P24, a private head only: the old versions whose frequency changes are the folder's.
    pub deferred: Vec<DeferredOld>,
    /// P24: while set, taking a document away changes the document count only.
    defer_old: bool,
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
            changes: Vec::new(),
            deferred: Vec::new(),
            defer_old: false,
        }
    }

    fn bump(
        &mut self,
        document: &Doc,
        by: i64,
        array: Option<()>,
    ) {
        self.live_delta += by;
        if array.is_some() || (by < 0 && self.defer_old) {
            return;
        }
        for term in &document.terms {
            match self.df_delta.get_mut(&term.term) {
                Some(delta) => *delta += by,
                None => {
                    self.df_delta.insert(term.term.clone(), by);
                }
            }
        }
    }

    fn apply(
        &mut self,
        change: Prepared,
        ids: u8,
        dead: &mut DeleteSet,
        df: Option<(&mut DfArray, &TermDictionary)>,
    ) {
        // P19: with the array, the frequencies change there, once, after both versions are known.
        let Some((df, dictionary)) = df else {
            return self.apply_counting(change, ids, dead, None);
        };
        assert_eq!(ids, IDS_ENTITY, "P19 is built for the buffered tree by entity ids");
        let mut ids_of = |document: &Doc, insert: bool| -> Vec<u32> {
            document
                .terms
                .iter()
                .map(|term| if insert { dictionary.id_or_insert(&term.term) } else { dictionary.id(&term.term).expect("a held term has an id") })
                .collect()
        };
        let mut clock = Instant::now();
        let old = if change.in_head {
            FwdOps::get(&self.head.forward, change.id)
        } else {
            change.old.as_ref().map(|(old, _)| old.clone())
        };
        let mut old_ids = old.map_or_else(Vec::new, |old| ids_of(&old, false));
        let mut new_ids = change.new.as_ref().map_or_else(Vec::new, |(new, _)| ids_of(new, true));
        prof_since(PH_TERMS_DEC, &mut clock);
        self.apply_counting(change, ids, dead, Some(()));
        let mut clock = Instant::now();
        df.replace(&mut old_ids, &mut new_ids);
        prof_since(PH_TERMS_INC, &mut clock);
    }

    /// [`Layer::apply`]; with `array`, the frequencies are left to the caller.
    fn apply_counting(
        &mut self,
        change: Prepared,
        ids: u8,
        dead: &mut DeleteSet,
        array: Option<()>,
    ) {
        let (id, new_id) = if ids == IDS_ENTITY {
            (change.id, change.id)
        } else {
            (change.old_document, change.new_document)
        };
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
            self.bump(&old, -1, array);
            prof_since(PH_TERMS_DEC, &mut clock);
        } else if let Some((old, _)) = change.old.as_ref().filter(|_| ids == IDS_LAZY) {
            // The old version stays where it is (the tree or a frozen head): one bit.
            dead.insert(id);
            prof_since(PH_DELETE, &mut clock);
            self.bump(old, -1, array);
            prof_since(PH_TERMS_DEC, &mut clock);
        } else if let Some((old, tuples)) = change.old {
            self.removals.insert(id, tuples);
            prof_since(PH_STAGED, &mut clock);
            self.supersedes.insert(id);
            self.work_tokens += old.tokens as usize;
            prof_since(PH_DELETE, &mut clock);
            self.bump(&old, -1, array);
            prof_since(PH_TERMS_DEC, &mut clock);
        }
        if let Some((document, tuples)) = change.new {
            let id = new_id;
            for term in &document.terms {
                PostOps::insert(&mut self.head.postings, &term.term, id);
            }
            prof_since(PH_POST_INSERT, &mut clock);
            self.head.tokens += document.tokens as usize;
            self.head.documents += 1;
            self.work_tokens += document.tokens as usize;
            self.bump(&document, 1, array);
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
    /// P8: [`IDS_ENTITY`], [`IDS_DOCUMENT`] or [`IDS_LAZY`].
    pub ids: u8,
    /// P8, with document ids: entity -> the document id of its live version.
    pub document_table: CowDocs,
    /// P8, with document ids: document id -> entity (and the statistics of the document), one row
    /// per id ever handed out, written once and shared by every version.
    pub rows: Arc<HeadRows>,
    /// P8, [`IDS_LAZY`]: the document ids whose postings are still in the tree or in a frozen head
    /// though the document is gone.
    pub dead: DeleteSet,
    /// P8, [`IDS_LAZY`]: per key, the live documents less the tree's count, as of the last merge
    /// (zero entries are dropped); and the same for the document count.
    pub correction: imbl::OrdMap<Term, i64>,
    pub live_correction: i64,
    /// P9, [`IDS_ENTITY`]: every live document's length by entity, and their total; kept by the
    /// writer (a merge does not change a length).
    pub lengths: Lengths,
    /// P16: private heads, one per writer commit, newer than `head`, oldest first. The folder
    /// replays them into `head`.
    pub pending: Arc<Vec<Arc<Layer>>>,
    /// P19 ([`spike_df_array`]): every term's document frequency in this version, by term id;
    /// the layers' `df_delta` then stay empty (private heads keep theirs until folded).
    pub df: DfArray,
    /// P19: the store's term ids, shared by every version.
    pub dictionary: Arc<TermDictionary>,
}

impl BufVersion {
    /// Every layer above the tree, oldest first: the frozen heads, the head, the private heads.
    pub fn layers(&self) -> impl Iterator<Item = &Layer> {
        self.frozen
            .iter()
            .map(|layer| &**layer)
            .chain(std::iter::once(&self.head))
            .chain(self.pending.iter().map(|layer| &**layer))
    }

    pub fn live_documents(&self) -> u64 {
        let delta: i64 = self.layers().map(|layer| layer.live_delta).sum();
        (self.tree.docs() as i64 + self.live_correction + delta) as u64
    }

    /// P16: the live version of `id` when a layer holds it (its document and its tree tuples):
    /// the newest layer that has it in its forward records.
    pub fn layered(
        &self,
        id: u64,
    ) -> Option<Analysed> {
        let layers: Vec<&Layer> = self.layers().collect();
        layers.iter().rev().find_map(|layer| {
            let document = FwdOps::get(&layer.head.forward, id)?;
            let tuples = layer.staged.get(&id).expect("a layer's document has its tuples").clone();
            Some((document, tuples))
        })
    }

    /// Exact for this version: the tree's count from its page headers, corrected by what the
    /// layers added and took away.
    pub fn document_frequency(
        &self,
        key: &str,
    ) -> u64 {
        if spike_df_array() {
            // P19: the array, plus what the private heads not yet folded changed.
            let mut held = self.dictionary.id(key).map_or(0, |id| self.df.get(id)) as i64;
            for layer in self.pending.iter() {
                held += layer.df_delta.get(key).copied().unwrap_or(0);
                // P24, exact: the old versions this private head deferred are not counted any more.
                for deferred in &layer.deferred {
                    let holds = match &deferred.document {
                        Some(document) => document.terms.binary_search_by(|term| term.term.as_str().cmp(key)).is_ok(),
                        None => super::P24_BREAK.load(Ordering::Relaxed) != 2 && tree_holds(&self.tree, key, deferred.id),
                    };
                    held -= i64::from(holds);
                }
            }
            return held.max(0) as u64;
        }
        let mut held = tree_df(&self.tree, key) as i64 + self.correction.get(key).copied().unwrap_or(0);
        for layer in self.layers() {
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
        let array = spike_df_array();
        // P19: every term the store has seen, and the private heads' new ones.
        let mut terms = if array { self.dictionary.with_prefix(prefix) } else { tree_terms_with_prefix(&self.tree, prefix) };
        let layers: Box<dyn Iterator<Item = &Layer>> = if array { Box::new(self.pending.iter().map(|layer| &**layer)) } else { Box::new(self.layers()) };
        for layer in layers {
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
            self.lengths.total,
            |key| self.document_frequency(key),
            |prefix| self.terms_with_prefix(prefix),
        ) else {
            return Hits::new();
        };
        let mut out = Hits::new();
        // P16: the private heads come after the head, each newer than the one before.
        let layers: Vec<&Layer> = self.layers().collect();
        let newer_than = |from: usize| -> Vec<&DeleteSet> {
            if self.ids == IDS_LAZY {
                return vec![&self.dead];
            }
            layers[from..].iter().map(|layer| &layer.supersedes).collect()
        };
        evaluate(
            &TreePlace::new(&self.tree, newer_than(0), Some(&self.lengths)),
            &plan,
            scored,
            want,
            &mut out,
        );
        let mut ends = vec![out.len()];
        for (at, layer) in layers.iter().enumerate() {
            evaluate(
                &HeadPlace {
                    head: &layer.head,
                    dead: if at + 1 == layers.len() { Vec::new() } else { newer_than(at + 1) },
                },
                &plan,
                scored,
                want,
                &mut out,
            );
            ends.push(out.len());
        }
        // With document ids the places follow one another in id order (the tree holds the oldest
        // ids, the head the newest), so `finish` only joins them; the hits are in document order.
        let mut hits = finish(out, &ends, want);
        if self.ids != IDS_ENTITY && !pricing(PRICE_NO_ENTITY) {
            for hit in &mut hits {
                hit.0 = self.rows.get(hit.0).entity;
            }
        }
        hits
    }
}

/// What one merge of a frozen head into the tree did.
#[derive(Clone, Debug)]
pub struct MergeEvent {
    /// Frozen heads merged in this one batch.
    pub layers: u64,
    pub head_documents: u64,
    pub removed_documents: u64,
    /// P8, [`IDS_LAZY`]: documents of the heads that were dead before the merge and never went in.
    pub skipped_documents: u64,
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
    /// P13: the last writer commit's timeline.
    pub timeline: Mutex<CommitTimeline>,
    /// P13: merges the bound cut short (frozen heads left for the next one), and the most heads
    /// left behind by one.
    pub bounded_merges: AtomicU64,
    pub most_heads_left: AtomicU64,
    /// P16: the folder, one at a time (its thread, or a flush).
    fold_lock: Mutex<()>,
    /// P16: signalled under `lock` when a fold took private heads away.
    folded: Condvar,
    pub fold_counters: FoldCounters,
    /// P24: how the folder analyses an old version the writer left as text (the tree it encodes
    /// for, the id, the text).
    pub analyse_old: std::sync::OnceLock<AnalyseOld>,
}

/// P24: see [`BufStore::analyse_old`].
pub type AnalyseOld = Box<dyn Fn(&TextIndex, u64, &str) -> Option<Analysed> + Send + Sync>;

/// SPIKE P16: what the folder did and what the writer waited.
#[derive(Default)]
pub struct FoldCounters {
    pub folds: AtomicU64,
    pub folded_heads: AtomicU64,
    pub most_folded_at_once: AtomicU64,
    pub fold_nanoseconds: AtomicU64,
    pub longest_fold: AtomicU64,
    pub longest_fold_hold: AtomicU64,
    /// The most private heads a published version held.
    pub most_pending: AtomicU64,
    /// Writer commits that found the most private heads already there and waited for a fold.
    pub writer_waits: AtomicU64,
    pub writer_wait_nanoseconds: AtomicU64,
    pub longest_writer_wait: AtomicU64,
}

/// SPIKE P16: each writer commit builds a private head and the folder replays it into the shared
/// head. The value is the most private heads a version may hold: a writer that finds that many
/// waits for a fold. 0: off (the writer applies to the shared head, as built).
static PRIVATE_HEADS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_private_heads(most: u64) {
    PRIVATE_HEADS.store(most, Ordering::Relaxed);
}

pub fn spike_private_heads() -> u64 {
    PRIVATE_HEADS.load(Ordering::Relaxed)
}

/// SPIKE P13: the most work (tokens) one merge takes from the frozen heads, oldest first; at
/// least one head. 0: every frozen head there is (as built).
static MERGE_MAX_TOKENS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_merge_max_tokens(tokens: u64) {
    MERGE_MAX_TOKENS.store(tokens, Ordering::Relaxed);
}

pub fn spike_merge_max_tokens() -> u64 {
    MERGE_MAX_TOKENS.load(Ordering::Relaxed)
}

impl BufStore {
    pub fn new(
        tree: TextIndex,
        seal_tokens: usize,
    ) -> Self {
        Self::with_ids(tree, seal_tokens, IDS_ENTITY)
    }

    pub fn with_ids(
        tree: TextIndex,
        seal_tokens: usize,
        ids: u8,
    ) -> Self {
        Self {
            published: ArcSwap::from_pointee(BufVersion {
                tree,
                frozen: Arc::new(Vec::new()),
                head: Layer::new(1),
                merged_through: 0,
                ids,
                document_table: CowDocs::default(),
                rows: Arc::default(),
                dead: DeleteSet::default(),
                correction: imbl::OrdMap::new(),
                live_correction: 0,
                lengths: Lengths::default(),
                pending: Arc::new(Vec::new()),
                df: DfArray::default(),
                dictionary: Arc::default(),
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
            timeline: Mutex::new(CommitTimeline::default()),
            bounded_merges: AtomicU64::new(0),
            most_heads_left: AtomicU64::new(0),
            fold_lock: Mutex::new(()),
            folded: Condvar::new(),
            fold_counters: FoldCounters::default(),
            analyse_old: std::sync::OnceLock::new(),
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
        if spike_private_heads() > 0 {
            return self.commit_private(changes);
        }
        self.commit_or_flush(changes, false);
    }

    /// Freeze the head whatever its size, so a merge empties it into the tree.
    pub fn flush(&self) {
        if spike_private_heads() > 0 {
            // P16: fold every private head, then freeze the head.
            while self.fold(true).is_some() && !self.published.load().pending.is_empty() {}
            return;
        }
        self.commit_or_flush(Vec::new(), true);
    }

    /// SPIKE P16: one writer commit as a private head. The changes go into a layer of their own,
    /// which nothing else shares, so no map is copied on the way; publishing appends it to the
    /// version's private heads. `old` of each change is the version it replaces wherever that
    /// lives (`in_head` is not used): the folder needs it.
    fn commit_private(
        &self,
        changes: Vec<Prepared>,
    ) {
        assert!(!spike_bm25(), "P16 is built without the BM25 lengths");
        let mut phase = Instant::now();
        let mut private = Layer::new(0);
        let mut dead = DeleteSet::default();
        let deferring = spike_deferred_deletes();
        for change in changes {
            assert!(!change.in_head, "a private commit names the old version itself");
            private.changes.push(FoldChange {
                id: change.id,
                old: change.old.clone(),
                new: change.new.clone(),
                old_text: change.old_text.clone(),
            });
            // The same entity twice in one commit: the second change replaces the first in place.
            let in_head = change.old.is_some() && private.head.forward.contains_key(&change.id);
            if !in_head && change.old_text.is_some() {
                // P24: an old version in the tree, not analysed: it stops being a hit here, and
                // the folder analyses it.
                assert!(deferring != 0 && change.old.is_none(), "only deferred deletes leave the old text");
                private.supersedes.insert(change.id);
                private.live_delta -= 1;
                if deferring == DEFERRED_EXACT {
                    private.deferred.push(DeferredOld { id: change.id, document: None });
                }
            } else if !in_head && deferring != 0 && let Some((old, _)) = &change.old {
                // P24: an old version a layer holds, at hand: its frequencies are the folder's.
                if deferring == DEFERRED_EXACT {
                    private.deferred.push(DeferredOld { id: change.id, document: Some(old.clone()) });
                }
            }
            private.defer_old = deferring != 0 && !in_head;
            private.apply(
                Prepared {
                    old: if in_head { None } else { change.old },
                    in_head,
                    old_text: None,
                    ..change
                },
                IDS_ENTITY,
                &mut dead,
                None,
            );
            private.defer_old = false;
        }
        let private = Arc::new(private);
        let built = phase.elapsed();
        prof_since(PH_POST_INSERT, &mut phase);
        let most = spike_private_heads() as usize;
        let mut guard = self.lock.lock().unwrap();
        if self.published.load().pending.len() >= most {
            let waiting = Instant::now();
            while self.published.load().pending.len() >= most {
                guard = self.folded.wait(guard).unwrap();
            }
            let waited = waiting.elapsed().as_nanos() as u64;
            let counters = &self.fold_counters;
            counters.writer_waits.fetch_add(1, Ordering::Relaxed);
            counters.writer_wait_nanoseconds.fetch_add(waited, Ordering::Relaxed);
            counters.longest_writer_wait.fetch_max(waited, Ordering::Relaxed);
        }
        let lock_wait = phase.elapsed();
        let current = self.published.load_full();
        let mut next = (*current).clone();
        Arc::make_mut(&mut next.pending).push(private);
        self.fold_counters.most_pending.fetch_max(next.pending.len() as u64, Ordering::Relaxed);
        let old = self.published.swap(Arc::new(next));
        drop(guard);
        drop(current);
        prof_since(PH_PUBLISH, &mut phase);
        retire_if(old, false);
        prof_since(PH_RETIRE, &mut phase);
        self.writer_commits.fetch_add(1, Ordering::Relaxed);
        *self.timeline.lock().unwrap() = CommitTimeline {
            changes: built.as_nanos() as u64,
            commit_lock_wait: lock_wait.as_nanos() as u64,
            ..CommitTimeline::default()
        };
    }

    /// SPIKE P16: replay every private head of the published version into a fork of the head,
    /// freezing it on the way as the writer would, and publish that. With `freeze`, the head is
    /// frozen at the end whatever its size. `None` when there was nothing to do.
    pub fn fold(
        &self,
        freeze: bool,
    ) -> Option<usize> {
        let _folder = self.fold_lock.lock().unwrap();
        let version = self.published.load_full();
        if version.pending.is_empty() && !(freeze && version.head.work_tokens > 0) {
            return None;
        }
        let clock = Instant::now();
        let taken = version.pending.clone();
        let mut head = version.head.clone();
        let mut frozen = Vec::new();
        let mut dead = DeleteSet::default();
        // P19: the private heads' frequencies go into the array here; only the folder changes it.
        let array = spike_df_array();
        let mut df = version.df.clone();
        let dictionary = version.dictionary.clone();
        let analyse = self.analyse_old.get();
        for private in taken.iter() {
            for change in &private.changes {
                // P24: an old version the writer left as text is analysed here; it was in the
                // tree, where it still is.
                let old = change.old.clone().or_else(|| {
                    let text = change.old_text.as_ref()?;
                    let analyse = analyse.expect("deferred deletes need the store's analyser");
                    Some(analyse(&version.tree, change.id, text).expect("an indexed text analyses to a document"))
                });
                let in_head = change.old.is_some() && head.head.forward.contains_key(&change.id);
                head.apply(
                    Prepared {
                        id: change.id,
                        old: if in_head { None } else { old },
                        in_head,
                        new: change.new.clone(),
                        old_document: 0,
                        new_document: 0,
                        old_text: None,
                    },
                    IDS_ENTITY,
                    &mut dead,
                    array.then_some((&mut df, &*dictionary)),
                );
            }
            if head.work_tokens >= self.seal_tokens {
                let fresh = Layer::new(head.sequence + 1);
                frozen.push(Arc::new(std::mem::replace(&mut head, fresh)));
            }
        }
        if freeze && head.work_tokens > 0 {
            let fresh = Layer::new(head.sequence + 1);
            frozen.push(Arc::new(std::mem::replace(&mut head, fresh)));
        }
        drop(version);
        // P24 checks: the same pause as the segments' folder, so writers commit meanwhile.
        let pause = super::maintenance::FOLD_PAUSE_MICROSECONDS.load(Ordering::Relaxed);
        if pause > 0 {
            std::thread::sleep(Duration::from_micros(pause));
        }
        let guard = self.lock.lock().unwrap();
        let holding = Instant::now();
        let current = self.published.load_full();
        assert_eq!(current.head.sequence, head.sequence - frozen.len() as u64, "only the folder changes the head");
        assert!(
            taken.iter().zip(current.pending.iter()).all(|(a, b)| Arc::ptr_eq(a, b)) && current.pending.len() >= taken.len(),
            "the writer only appends private heads"
        );
        if current.pending.len() > taken.len() {
            super::P24_FOLDS_OVERTAKEN[1].fetch_add(1, Ordering::Relaxed);
        }
        let mut next = (*current).clone();
        next.head = head;
        if array {
            next.df = df;
        }
        if !frozen.is_empty() {
            Arc::make_mut(&mut next.frozen).extend(frozen);
        }
        next.pending = Arc::new(current.pending[taken.len()..].to_vec());
        self.most_frozen.fetch_max(next.frozen.len() as u64, Ordering::Relaxed);
        let old = self.published.swap(Arc::new(next));
        let held = holding.elapsed().as_nanos() as u64;
        self.folded.notify_all();
        drop(guard);
        drop((old, current));
        let took = clock.elapsed().as_nanos() as u64;
        let counters = &self.fold_counters;
        counters.folds.fetch_add(1, Ordering::Relaxed);
        counters.folded_heads.fetch_add(taken.len() as u64, Ordering::Relaxed);
        counters.most_folded_at_once.fetch_max(taken.len() as u64, Ordering::Relaxed);
        counters.fold_nanoseconds.fetch_add(took, Ordering::Relaxed);
        counters.longest_fold.fetch_max(took, Ordering::Relaxed);
        counters.longest_fold_hold.fetch_max(held, Ordering::Relaxed);
        Some(taken.len())
    }

    fn commit_or_flush(
        &self,
        changes: Vec<Prepared>,
        flush: bool,
    ) {
        let mut phase = Instant::now();
        let clock = Instant::now();
        let base = self.published.load_full();
        let mut next = (*base).clone();
        let cloned = clock.elapsed();
        prof_since(PH_FORK, &mut phase);
        let ids = next.ids;
        let bm25 = spike_bm25();
        let array = spike_df_array();
        assert!(!bm25 || ids == IDS_ENTITY, "P9 scores BM25 on the buffered tree by entity ids only");
        for change in changes {
            if ids == IDS_ENTITY {
                if bm25 {
                    let mut clock = Instant::now();
                    let new = change.new.as_ref().map(|(new, _)| new.tokens);
                    if crate::index::falkordb::text::spike_length_in_posting() {
                        let old = if change.in_head {
                            next.head.head.forward.get(&change.id).map(|old| old.tokens)
                        } else {
                            change.old.as_ref().map(|(old, _)| old.tokens)
                        };
                        next.lengths.set_overflow(change.id, old, new);
                    } else {
                        next.lengths.set(change.id, new);
                    }
                    prof_since(PH_LENGTHS, &mut clock);
                }
                let df = array.then_some((&mut next.df, &*next.dictionary));
                next.head.apply(change, ids, &mut next.dead, df);
                continue;
            }
            let (entity, document) = (change.id, change.new_document);
            let had = change.in_head || change.old.is_some();
            let row = change.new.as_ref().map(|(new, _)| Row {
                entity,
                maximum_frequency: new.max_freq,
                tokens: new.tokens,
            });
            assert!(!array, "P19 is built for the buffered tree by entity ids");
            next.head.apply(change, ids, &mut next.dead, None);
            let mut clock = Instant::now();
            if let Some(row) = row {
                next.document_table.set(entity, document);
                next.rows.set(document, row);
            } else if had {
                next.document_table.remove(entity);
            }
            prof_since(PH_DOCS, &mut clock);
        }
        if next.head.work_tokens >= self.seal_tokens || (flush && next.head.work_tokens > 0) {
            let fresh = Layer::new(next.head.sequence + 1);
            let frozen = std::mem::replace(&mut next.head, fresh);
            Arc::make_mut(&mut next.frozen).push(Arc::new(frozen));
        }
        let changed = clock.elapsed() - cloned;
        let mut phase = Instant::now();
        let waiting = Instant::now();
        let guard = self.lock.lock().unwrap();
        let lock_wait = waiting.elapsed();
        let adopting = Instant::now();
        let current = self.published.load_full();
        let rebased = !Arc::ptr_eq(&current, &base);
        if rebased {
            let clock = Instant::now();
            next.tree = current.tree.clone();
            next.merged_through = current.merged_through;
            next.correction = current.correction.clone();
            next.live_correction = current.live_correction;
            let merged = next.merged_through;
            Arc::make_mut(&mut next.frozen).retain(|layer| layer.sequence > merged);
            self.rebased_commits.fetch_add(1, Ordering::Relaxed);
            self.longest_rebase.fetch_max(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.most_frozen.fetch_max(next.frozen.len() as u64, Ordering::Relaxed);
        let adopted = adopting.elapsed();
        let publishing = Instant::now();
        let old = self.published.swap(Arc::new(next));
        drop(guard);
        let published = publishing.elapsed();
        prof_since(PH_PUBLISH, &mut phase);
        self.writer_commits.fetch_add(1, Ordering::Relaxed);
        // The writer may be the last holder of the version a merge replaced: it then frees the
        // pages the merge rewrote.
        let clock = Instant::now();
        // P13: with the reclaimer on, the replaced versions are freed on its thread.
        retire_if((old, current, base), rebased);
        let took = clock.elapsed().as_nanos() as u64;
        prof_since(PH_RETIRE, &mut phase);
        *self.timeline.lock().unwrap() = CommitTimeline {
            begin_clone: cloned.as_nanos() as u64,
            changes: changed.as_nanos() as u64,
            commit_lock_wait: lock_wait.as_nanos() as u64,
            replay: adopted.as_nanos() as u64,
            rebased: u64::from(rebased),
            publish: published.as_nanos() as u64,
            retire: took,
            ..CommitTimeline::default()
        };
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
        version.frozen.last()?;
        // P13: a bounded merge takes the oldest heads up to the budget, at least one.
        let budget = MERGE_MAX_TOKENS.load(Ordering::Relaxed);
        let mut taken_tokens = 0u64;
        let layers: Vec<Arc<Layer>> = version
            .frozen
            .iter()
            .take_while(|layer| {
                let take = budget == 0 || taken_tokens == 0 || taken_tokens + layer.work_tokens as u64 <= budget;
                taken_tokens += layer.work_tokens as u64;
                take
            })
            .cloned()
            .collect();
        let last = layers.last().expect("at least one head").sequence;
        let left = (version.frozen.len() - layers.len()) as u64;
        if left > 0 {
            self.bounded_merges.fetch_add(1, Ordering::Relaxed);
            self.most_heads_left.fetch_max(left, Ordering::Relaxed);
        }
        let before = spike_rewrites();
        let clock = Instant::now();
        let mut pending: std::collections::BTreeMap<u64, &Arc<EncodedTuples>> = std::collections::BTreeMap::new();
        let (mut removes, mut adds) = (EncodedTuples::default(), EncodedTuples::default());
        let lazy = version.ids == IDS_LAZY;
        let mut skipped = 0u64;
        for layer in &layers {
            if lazy {
                // Nothing is taken out of the tree; a document already dead does not go in.
                for (id, tuples) in layer.staged.iter() {
                    if version.dead.contains(*id) {
                        skipped += 1;
                    } else {
                        pending.insert(*id, tuples);
                    }
                }
                continue;
            }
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
        // Lazy: the tree's counts move by what goes in only, so what the heads took away (and
        // what they added that did not go in) moves into the correction.
        let (mut correction, mut live_correction) = (version.correction.clone(), version.live_correction);
        if lazy {
            let mut change = |term: &Term, by: i64| {
                let held = correction.get(term).copied().unwrap_or(0) + by;
                if held == 0 {
                    correction.remove(term);
                } else {
                    correction.insert(term.clone(), held);
                }
            };
            for layer in &layers {
                for (term, by) in layer.df_delta.iter() {
                    if *by != 0 {
                        change(term, *by);
                    }
                }
                live_correction += layer.live_delta;
                for (id, document) in layer.head.forward.sorted() {
                    if pending.contains_key(&id) {
                        for term in &document.terms {
                            change(&term.term, -1);
                        }
                        live_correction -= 1;
                    }
                }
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
        next.correction = correction;
        next.live_correction = live_correction;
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
            skipped_documents: skipped,
            work_tokens: layers.iter().map(|layer| layer.work_tokens as u64).sum(),
            tuples_removed,
            tuples_added,
            off_lock,
            held,
            rewrote: std::array::from_fn(|slot| after[slot] - before[slot]),
        })
    }
}
