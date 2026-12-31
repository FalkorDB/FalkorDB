//! One vector index in one version of the graph: its options, the graphs a query searches, and the
//! KNN query over them.

use std::iter::once;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arcstr::ArcStr;
use roaring::RoaringTreemap;
use thiserror::Error;

use super::build::VectorBatch;
use super::error::{SearchError, WriteError};
use super::fold::SealInputs;
use super::folder::FoldSchedule;
use super::insert::GraphWriter;
use super::linker::WriteOptions;
use super::rounds::{VECTOR_READ_BATCH, main_l_build};
use super::search::{SearchOptions, search};
use super::search_graph::{Entry, VectorSearchGraph};
use crate::entity_type::EntityType;
use crate::graph::attribute_store::AttributeStore;
use crate::graph::graph::Graph;
use crate::index::falkordb::falkordb_index::{BuildCursor, FalkorDbIndex, IndexKey};
use crate::index::falkordb::jobs::{JobError, RunRequests};
use crate::index::falkordb::online_build::Workers;
use crate::index::falkordb::pending_writes::ChangedVectors;
use crate::index::falkordb::versioned::{BatchError, BuildState, IndexEntry, VersionedIndex};
use crate::index::vector_index_options::VectorIndexOptions;
#[cfg(feature = "vector-index")]
use crate::mvcc_stats::{self, Event};
use crate::vector_kernels::Metric;

const DEFAULT_M: usize = 16;
const DEFAULT_EF_CONSTRUCTION: usize = 200;
const DEFAULT_EF_RUNTIME: usize = 10;

/// The largest M that CREATE accepts: 2M links have to be countable in 16 bits.
const MAX_M: usize = 32_767;

/// A write's W is frozen at this many entries, and the write goes on in another.
const FULL_WRITE: u64 = 50_000;

impl VectorIndexOptions {
    /// Whether CREATE refuses these options: at a dimension above 0, an M of 1 or above [`MAX_M`],
    /// and a dimension whose vectors' size in bytes is a multiple of 2⁶⁴. At dimension 0 the index
    /// holds nothing, and any M goes. These are the limits of the RediSearch vector index.
    pub(crate) fn is_refused(&self) -> bool {
        let m = self.m.unwrap_or(DEFAULT_M);
        let vector_bytes = self.dimension.wrapping_mul(size_of::<f32>() as u64);
        self.dimension > 0 && (m == 1 || m > MAX_M || vector_bytes == 0)
    }
}

/// An index's options, each one given or its default. A 0 given for M, efConstruction or
/// efRuntime stays 0 here, and means the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedVectorOptions {
    pub dimension: u64,
    pub metric: Metric,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_runtime: usize,
}

impl ResolvedVectorOptions {
    fn new(given: &VectorIndexOptions) -> Self {
        let metric = match given.similarity_function.as_deref() {
            Some(name) if name.eq_ignore_ascii_case("ip") => Metric::Ip,
            Some(name) if name.eq_ignore_ascii_case("cosine") => Metric::Cosine,
            _ => Metric::Euclidean,
        };
        Self {
            dimension: given.dimension,
            metric,
            m: given.m.unwrap_or(DEFAULT_M),
            ef_construction: given.ef_construction.unwrap_or(DEFAULT_EF_CONSTRUCTION),
            ef_runtime: given.ef_runtime.unwrap_or(DEFAULT_EF_RUNTIME),
        }
    }
}

/// Why a KNN query gets no rows but an error. The text is what the client reads.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum VectorQueryError {
    #[error("The vector index on '{label}' is under construction")]
    UnderConstruction { label: ArcStr },
    #[error("Vector dimension mismatch, expected {expected} but got {got}")]
    DimensionMismatch { expected: u64, got: usize },
    /// An element of the query vector is a NaN or infinite.
    #[error("Query vector contains non-finite values")]
    NonFiniteQuery,
    #[error(transparent)]
    Search(#[from] SearchError),
}

/// A write's W: the graph the write's changes go into. Only the write's own queries search it.
#[derive(Clone)]
struct OpenWrite {
    /// Open from one change to the next: opening a writer reads every list, and a query can commit
    /// once a row.
    writer: GraphWriter,
    /// How many ids have an entry in it.
    entries: u64,
}

/// Which vector index: its entity kind, label or relationship type, and attribute.
pub type VectorName = (EntityType, IndexKey);

/// The schedule of each job of one vector index, which decides when it runs. Jobs of two kinds may run
/// at the same time, so each has its own.
#[derive(Default)]
pub struct VectorSchedules {
    pub fold: FoldSchedule,
    pub merge: RunRequests,
}

/// One vector index in one version. A clone shares every graph.
///
/// An id can have an entry in several graphs, and its newest entry says whether the index holds
/// it. From oldest to newest: `main`, `sealed`, `open`, `unfolded`, `open_write`.
#[derive(Clone)]
pub struct VectorIndexVersion {
    options: ResolvedVectorOptions,
    pub main: Arc<VectorSearchGraph>,
    /// Full graphs that wait for their merge into `main`, oldest first.
    sealed: Arc<[Arc<VectorSearchGraph>]>,
    /// P, the graph that `unfolded` is folded into.
    open: Option<Arc<VectorSearchGraph>>,
    /// When `open` last took a graph in. `None` if it took one during the build: it is sealed as soon
    /// as that ends.
    last_input: Option<Instant>,
    /// The graphs that commits added since the last fold, oldest first.
    unfolded: Arc<[Arc<VectorSearchGraph>]>,
    /// The open W of the write that this version belongs to, once it has an entry. A published
    /// version has none.
    open_write: Option<Box<OpenWrite>>,
    /// How many of `unfolded`'s last graphs that write froze. In a published version, 0.
    own_frozen: usize,
    /// When the index's jobs run. Every version has the same, until the index is dropped.
    pub schedules: Arc<VectorSchedules>,
}

/// How long P has been idle, if it last took a graph in at `last_input`. For ever if that was during
/// the build, as it is sealed as soon as that ends.
fn idle_since(last_input: Option<Instant>) -> Duration {
    last_input.map_or(Duration::MAX, |at| at.elapsed())
}

/// A fold that is not published yet, or a seal alone: P as it will be, and what it was made of.
pub struct Fold {
    /// The P it read, if there was one.
    read: Option<Arc<VectorSearchGraph>>,
    /// The graphs it folded, the oldest unfolded ones. None for a seal alone.
    folded: Vec<Arc<VectorSearchGraph>>,
    open: Arc<VectorSearchGraph>,
    last_input: Option<Instant>,
    /// Whether P is sealed as the fold is published.
    pub seal: bool,
}

impl Fold {
    /// Counts it, once it is published.
    #[cfg(feature = "vector-index")]
    pub fn count_in_stats(&self) {
        if !self.folded.is_empty() {
            mvcc_stats::record(Event::VectorFold);
        }
        if self.seal {
            mvcc_stats::record(Event::VectorSeal);
        }
    }
}

impl VectorIndexVersion {
    /// An index that holds nothing yet.
    pub fn new(options: &VectorIndexOptions) -> Self {
        let m = options.m.filter(|&m| m > 0).unwrap_or(DEFAULT_M);
        Self {
            options: ResolvedVectorOptions::new(options),
            main: Arc::new(VectorSearchGraph::new(m as u64)),
            sealed: Arc::default(),
            open: None,
            last_input: None,
            unfolded: Arc::default(),
            open_write: None,
            own_frozen: 0,
            schedules: Arc::default(),
        }
    }

    /// Where the vectors of index `name` are in `version`: its nodes' or relationships' attributes, and
    /// the id of the attribute that holds them. `None` if the graph does not know the attribute's name,
    /// as then no entity has a vector.
    pub fn vector_source<'version>(
        version: &'version Graph,
        (entity, (_, attribute)): &VectorName,
    ) -> Option<(&'version AttributeStore, u16)> {
        let attributes = match entity {
            EntityType::Node => version.node_attrs(),
            EntityType::Relationship => version.relationship_attrs(),
        };
        let attribute = version.get_global_attribute_id(attribute)?;
        Some((attributes, attribute as u16))
    }

    pub const fn options(&self) -> ResolvedVectorOptions {
        self.options
    }

    /// What writing main needs, `attribute` being the id of the attribute that holds the vectors.
    /// A 0 given for M or efConstruction means the default.
    pub fn main_write_options(
        &self,
        attribute: u16,
    ) -> WriteOptions {
        let options = self.options();
        let or_default = |given, default| if given == 0 { default } else { given };
        let m = or_default(options.m, DEFAULT_M);
        let ef_construction = or_default(options.ef_construction, DEFAULT_EF_CONSTRUCTION);
        WriteOptions {
            metric: options.metric,
            // No vector is as long as a dimension that does not fit.
            dimension: usize::try_from(options.dimension).unwrap_or(usize::MAX),
            attribute,
            m,
            l_build: main_l_build(m, ef_construction),
        }
    }

    /// What writing a W needs: [`Self::main_write_options`], but an insert's search keeps R = 2M
    /// candidates.
    pub fn write_options(
        &self,
        attribute: u16,
    ) -> WriteOptions {
        let options = self.main_write_options(attribute);
        WriteOptions {
            l_build: options.m.saturating_mul(2),
            ..options
        }
    }

    /// Takes a write's changes into its W, `attributes` being those of the write's own version, and
    /// `attribute` the id of the one that holds the vectors. An entity of `added` whose vector is
    /// valid becomes a record. Any other, and each of `removed`, becomes a tombstone, unless the index
    /// does not hold it. While the index `is_building` it always does: a batch may have read a vector
    /// for it.
    ///
    /// The tombstones go in first: an insert reads the vector of any record it meets in W, and a
    /// deleted one's is gone. Then the records, both by ascending id.
    ///
    /// # Errors
    /// If W cannot be written, which is a bug. It may be half written: the write is abandoned.
    pub fn apply_write(
        &mut self,
        ChangedVectors { added, removed }: ChangedVectors,
        attributes: &AttributeStore,
        attribute: u16,
        is_building: bool,
    ) -> Result<(), WriteError> {
        let options = self.write_options(attribute);
        let (mut ids, mut batch) = (added.iter(), Vec::with_capacity(VECTOR_READ_BATCH));
        let mut records = RoaringTreemap::new();
        loop {
            batch.clear();
            batch.extend(ids.by_ref().take(VECTOR_READ_BATCH));
            if batch.is_empty() {
                break;
            }
            options.retain_valid_vectors(attributes, &mut batch);
            records.extend(batch.iter().copied());
        }
        for id in &(removed | (added - &records)) {
            if is_building || self.holds(id) {
                self.write_entry(options, id, |writer| writer.insert_tombstone(id))?;
            }
        }
        for id in &records {
            self.write_entry(options, id, |writer| writer.insert(attributes, id))?;
        }
        Ok(())
    }

    /// Has `write` give `id` an entry in the open W, starting one if there is none. A full W is
    /// frozen.
    fn write_entry(
        &mut self,
        options: WriteOptions,
        id: u64,
        write: impl FnOnce(&mut GraphWriter) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        let open = if let Some(open) = &mut self.open_write {
            open
        } else {
            let graph = VectorSearchGraph::new(options.m as u64);
            let writer = GraphWriter::new(graph, options, &[])?;
            self.open_write
                .insert(Box::new(OpenWrite { writer, entries: 0 }))
        };
        open.entries += u64::from(open.writer.graph().entry(id).is_none());
        write(&mut open.writer)?;
        if open.entries == FULL_WRITE {
            self.freeze_write();
        }
        Ok(())
    }

    /// Whether the index holds `id`: its newest entry is a record.
    fn holds(
        &self,
        id: u64,
    ) -> bool {
        let mut graphs = self.graphs_but_main().chain(once(self.main.as_ref()));
        graphs.find_map(|graph| graph.entry(id)) == Some(Entry::Record)
    }

    /// The write's own graphs: those it froze, and its open W.
    fn own_graphs(&self) -> impl Iterator<Item = &VectorSearchGraph> {
        self.frozen_graphs()
            .map(Arc::as_ref)
            .chain(self.open_write.iter().map(|open| open.writer.graph()))
    }

    /// The graphs the write froze: the last `own_frozen` of `unfolded`.
    fn frozen_graphs(&self) -> impl Iterator<Item = &Arc<VectorSearchGraph>> {
        let published = self.unfolded.len().saturating_sub(self.own_frozen);
        self.unfolded.iter().skip(published)
    }

    /// Freezes the open W, if there is one, onto the end of `unfolded`.
    pub fn freeze_write(&mut self) {
        let Some(open) = self.open_write.take() else {
            return;
        };
        let mut graph = open.writer.into_graph();
        graph.shrink_to_fit();
        let unfolded = self.unfolded.iter().cloned();
        self.unfolded = unfolded.chain(once(Arc::new(graph))).collect();
        self.own_frozen += 1;
    }

    /// Readies this version to be published: the write's graphs, frozen, are now the version's.
    pub fn publish(&mut self) {
        self.freeze_write();
        self.own_frozen = 0;
    }

    /// Moves the write, whose W is frozen ([`Self::freeze_write`]), onto `head`: a later published
    /// version of this index, with the same data as the one the write began from. `head`'s graphs,
    /// and then the write's own.
    pub fn rebase_onto(
        &mut self,
        head: &Self,
    ) {
        let unfolded = head.unfolded.iter().chain(self.frozen_graphs());
        *self = Self {
            unfolded: unfolded.cloned().collect(),
            own_frozen: self.own_frozen,
            ..head.clone()
        };
    }

    /// How many entries the write's own graphs have, one per id per graph.
    #[cfg_attr(
        not(all(test, feature = "vector-index")),
        expect(dead_code, reason = "no caller until #4327")
    )]
    pub fn own_entries(&self) -> u64 {
        self.own_graphs().map(VectorSearchGraph::entry_count).sum()
    }

    /// Every graph but main and a write's open W, oldest first.
    pub fn graphs_not_in_main(&self) -> impl DoubleEndedIterator<Item = &Arc<VectorSearchGraph>> {
        self.sealed
            .iter()
            .chain(&self.open)
            .chain(self.unfolded.iter())
    }

    /// How many entries the graphs other than main have, one per id per graph.
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4327"))]
    pub fn entries_not_in_main(&self) -> u64 {
        let frozen = self.graphs_not_in_main().map(|graph| graph.entry_count());
        let open = self.open_write.iter().map(|open| open.entries);
        frozen.chain(open).sum()
    }

    /// Every graph but main, newest first: a write's open W, and then the others.
    fn graphs_but_main(&self) -> impl Iterator<Item = &VectorSearchGraph> {
        let open = self.open_write.iter().map(|open| open.writer.graph());
        open.chain(self.graphs_not_in_main().rev().map(Arc::as_ref))
    }

    /// The graphs a query searches, newest first: every other graph that has an entry, a write's
    /// open W first, and then main, even an empty one.
    pub fn searched_graphs(&self) -> impl Iterator<Item = &VectorSearchGraph> {
        self.graphs_but_main()
            .filter(|graph| graph.entry_count() > 0)
            .chain(once(self.main.as_ref()))
    }

    #[cfg(test)]
    pub fn graph_count(&self) -> usize {
        self.searched_graphs().count()
    }

    /// The rows of a KNN from `query`: at most `k` ids with their scores, in the order [`search`]
    /// gives them. A malformed `query` is refused first, whatever the index holds.
    ///
    /// The index is on `attribute`. `attributes` and `entity_count`, the number of nodes or
    /// relationships, are those of the version the index is in.
    pub fn query(
        &self,
        attributes: &AttributeStore,
        attribute: u16,
        entity_count: u64,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(u64, f64)>, VectorQueryError> {
        let (expected, got) = (self.options.dimension, query.len());
        if got as u64 != expected {
            return Err(VectorQueryError::DimensionMismatch { expected, got });
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(VectorQueryError::NonFiniteQuery);
        }
        let k = usize::try_from(entity_count).map_or(k, |most| k.min(most));
        let options = SearchOptions {
            metric: self.options.metric,
            dimension: got,
            attribute,
            ef_runtime: match self.options.ef_runtime {
                0 => DEFAULT_EF_RUNTIME,
                given => given,
            },
        };
        let graphs: Vec<_> = self.searched_graphs().collect();
        Ok(search(&graphs, attributes, options, query, k)?)
    }

    /// Whether commits added graphs that no fold has taken yet.
    pub fn has_unfolded(&self) -> bool {
        !self.unfolded.is_empty()
    }

    /// What the seal rule reads, for a P of `open` entries that took a graph in `idle` ago. The merger
    /// is free if no sealed P waits, as the one a merge reads stays in `sealed` until it is published.
    fn seal_inputs(
        &self,
        open: u64,
        is_building: bool,
        idle: Duration,
    ) -> SealInputs {
        SealInputs {
            open,
            main: self.main.entry_count(),
            merger_free: self.sealed.is_empty(),
            building: is_building,
            idle,
        }
    }

    /// What the folder does next: the fold of as many graphs as P has room for, the seal of P, or both.
    /// `None` if there is nothing to do.
    ///
    /// # Errors
    /// As [`Self::fold`].
    pub fn next_fold(
        &self,
        is_building: bool,
        attributes: &AttributeStore,
        attribute: u16,
    ) -> Result<Option<Fold>, WriteError> {
        let count = self.graphs_to_fold(is_building);
        let fold = self.fold(count, is_building, attributes, attribute)?;
        Ok(fold.filter(|fold| fold.seal || !fold.folded.is_empty()))
    }

    /// How many of the oldest unfolded graphs the next fold takes: up to and including the first that
    /// makes P large enough to seal, as if no two of the graphs had an entry for one id. None if P is so
    /// already, as a build can leave it. While the index `is_building`, all of them.
    fn graphs_to_fold(
        &self,
        is_building: bool,
    ) -> usize {
        let mut open = self.open.as_ref().map_or(0, |open| open.entry_count());
        let is_full = |open| {
            let inputs = self.seal_inputs(open, is_building, Duration::ZERO);
            inputs.seal().is_some()
        };
        if is_full(open) {
            return 0;
        }
        let last = self.unfolded.iter().position(|graph| {
            open += graph.entry_count();
            is_full(open)
        });
        last.map_or(self.unfolded.len(), |last| last + 1)
    }

    /// Folds the `count` oldest unfolded graphs into P, to be sealed if the seal rule then says so. With
    /// a `count` of 0 it is P as it is, and `None` if there is none. `attributes` are this version's, and
    /// `attribute` the id of the one that holds the vectors.
    ///
    /// A graph folded into no P is that P: a W is written as a fold writes P.
    ///
    /// # Errors
    /// As [`VectorSearchGraph::fold`].
    pub fn fold(
        &self,
        count: usize,
        is_building: bool,
        attributes: &AttributeStore,
        attribute: u16,
    ) -> Result<Option<Fold>, WriteError> {
        let (folded, newer) = self.unfolded.split_at(count.min(self.unfolded.len()));
        let options = self.write_options(attribute);
        let open = match (&self.open, folded) {
            (None, []) => return Ok(None),
            (Some(graph), []) | (None, [graph]) => Arc::clone(graph),
            (open, _) => {
                let open = open.as_deref().cloned();
                let open = open.unwrap_or_else(|| VectorSearchGraph::new(options.m as u64));
                let mut open = open.fold(folded, newer, attributes, options)?;
                open.shrink_to_fit();
                Arc::new(open)
            }
        };
        let of_the_build = is_building || (self.open.is_some() && self.last_input.is_none());
        let last_input = match folded {
            [] => self.last_input,
            _ if of_the_build => None,
            _ => Some(Instant::now()),
        };
        let inputs = self.seal_inputs(open.entry_count(), is_building, idle_since(last_input));
        Ok(Some(Fold {
            read: self.open.clone(),
            folded: folded.to_vec(),
            open,
            last_input,
            seal: inputs.seal().is_some(),
        }))
    }

    /// Whether the seal rule ([`SealInputs::seal`], which holds P's idle second) says to seal P as it is,
    /// in an index that is built. Not while a graph is unfolded: P takes it in first, and the commit that
    /// added it has requested that fold.
    #[cfg(feature = "vector-index")]
    pub fn is_seal_due(&self) -> bool {
        let open = self.open.as_ref().filter(|_| !self.has_unfolded());
        open.is_some_and(|open| {
            let inputs = self.seal_inputs(open.entry_count(), false, idle_since(self.last_input));
            inputs.seal().is_some()
        })
    }

    /// Puts `fold`, made of an earlier version, in the place of what it read, and seals P if it says so.
    ///
    /// # Errors
    /// [`JobError::Overtaken`] if this version's P is not the one it read, or its oldest unfolded graphs
    /// are not those it folded. Nothing is changed.
    pub fn take_fold(
        &mut self,
        fold: &Fold,
    ) -> Result<(), JobError> {
        let same = |a: &Arc<_>, b: &Arc<_>| Arc::ptr_eq(a, b);
        let same_open = match (&self.open, &fold.read) {
            (Some(open), Some(read)) => same(open, read),
            (open, read) => open.is_none() && read.is_none(),
        };
        let (Some((folded, newer)), true) =
            (self.unfolded.split_at_checked(fold.folded.len()), same_open)
        else {
            return Err(JobError::Overtaken);
        };
        if !folded.iter().zip(&fold.folded).all(|(a, b)| same(a, b)) {
            return Err(JobError::Overtaken);
        }
        self.unfolded = newer.into();
        let open = Arc::clone(&fold.open);
        if fold.seal {
            self.sealed = self.sealed.iter().cloned().chain(once(open)).collect();
            (self.open, self.last_input) = (None, None);
        } else {
            (self.open, self.last_input) = (Some(open), fold.last_input);
        }
        Ok(())
    }

    /// The sealed P that the next merge takes into main.
    pub fn oldest_sealed(&self) -> Option<&Arc<VectorSearchGraph>> {
        self.sealed.first()
    }

    /// Puts `main`, which a merge made of `read`'s main and oldest sealed P, in the place of both.
    ///
    /// # Errors
    /// [`JobError::Overtaken`] if this version's main or oldest sealed P is not `read`'s. Nothing is
    /// changed.
    pub fn take_merge(
        &mut self,
        read: &Self,
        main: Arc<VectorSearchGraph>,
    ) -> Result<(), JobError> {
        let same_sealed = match (self.oldest_sealed(), read.oldest_sealed()) {
            (Some(ours), Some(theirs)) => Arc::ptr_eq(ours, theirs),
            _ => false,
        };
        if !same_sealed || !Arc::ptr_eq(&self.main, &read.main) {
            return Err(JobError::Overtaken);
        }
        self.main = main;
        self.sealed = self.sealed.iter().skip(1).cloned().collect();
        Ok(())
    }

    #[cfg(all(test, feature = "vector-index"))]
    pub const fn last_input(&self) -> Option<Instant> {
        self.last_input
    }

    #[cfg(all(test, feature = "vector-index"))]
    pub fn sealed_count(&self) -> usize {
        self.sealed.len()
    }

    #[cfg(test)]
    pub fn main_mut(&mut self) -> &mut VectorSearchGraph {
        Arc::make_mut(&mut self.main)
    }

    /// Breaks the open W ([`GraphWriter::forget_linkers`]).
    #[cfg(all(test, feature = "vector-index"))]
    pub fn break_write(&mut self) {
        if let Some(open) = &mut self.open_write {
            open.writer.forget_linkers();
        }
    }

    /// The ids whose newest entry is a record.
    #[cfg(test)]
    pub fn held_ids(&self) -> RoaringTreemap {
        let mut held = RoaringTreemap::new();
        let mut decided = RoaringTreemap::new();
        for graph in self.searched_graphs() {
            held |= graph.record_set() - graph.tombstones() - &decided;
            decided |= graph.record_set() | graph.tombstones();
        }
        held
    }
}

/// A batch inserts its vectors into main ([`VectorIndexVersion::insert_batch`]), and no writer
/// changes main: a writer's vectors go into a newer graph, whose entry for an id decides over
/// main's. So a batch catches up on what writers did since it was read by taking their graphs.
impl VersionedIndex for VectorIndexVersion {
    type Cursor = BuildCursor;
    type Changes = ();
    /// `None` once it is in main, or if the graph does not know the attribute's name
    /// ([`VectorBatch::read`]).
    type Batch = Option<VectorBatch>;
    type Name = VectorName;
    type Scratch = ();

    fn describe((entity, (label, attribute)): &VectorName) -> String {
        format!("vector index on {entity:?} {label}.{attribute}")
    }

    fn entry<'a>(
        index: &'a FalkorDbIndex,
        name: &Self::Name,
    ) -> Option<&'a IndexEntry<Self>> {
        index.vector_indexes.get(name)
    }

    fn entry_mut<'a>(
        index: &'a mut FalkorDbIndex,
        name: &Self::Name,
    ) -> Option<&'a mut IndexEntry<Self>> {
        index.vector_indexes.get_mut(name)
    }

    /// Nothing: a write's changes come in through [`FalkorDbIndex::apply_vector_writes`], which has
    /// the attributes of the write's version.
    fn writer_record(
        &mut self,
        _state: &mut BuildState<BuildCursor>,
        _changes: (),
        _place: impl Fn(u64) -> Option<BuildCursor>,
        _scratch: &mut (),
    ) {
    }

    /// Puts the graphs of the write `fork` belongs to on top of this copy's.
    fn writer_rebase(
        &mut self,
        _state: &BuildState<BuildCursor>,
        name: &Self::Name,
        _written: &RoaringTreemap,
        _published: &Graph,
        fork: &Graph,
    ) {
        if let Some(ours) = Self::entry(&fork.falkordb_index, name) {
            let mut write = ours.index.clone();
            write.rebase_onto(self);
            *self = write;
        }
    }

    /// Keeps the batch's main, and takes everything else from the published copy.
    fn indexer_catch_up(
        &mut self,
        _state: &BuildState<BuildCursor>,
        name: &Self::Name,
        _written: &RoaringTreemap,
        _batch_version: &Graph,
        published: &Graph,
    ) {
        if let Some(published) = Self::entry(&published.falkordb_index, name) {
            *self = Self {
                main: Arc::clone(&self.main),
                ..published.index.clone()
            };
        }
    }

    fn indexer_read(
        &self,
        version: &Graph,
        name: &Self::Name,
        from: BuildCursor,
        budget: usize,
    ) -> (Self::Batch, Option<BuildCursor>) {
        VectorBatch::read(version, name, from, budget)
    }

    /// Inserts the batch into main, and lets go of what it read.
    fn indexer_add(
        &mut self,
        batch: &mut Self::Batch,
        workers: &Workers<'_>,
    ) -> Result<(), BatchError> {
        if let Some(batch) = batch.take() {
            self.main = Arc::new(self.insert_batch(batch, workers)?);
        }
        Ok(())
    }

    fn memory_usage(&self) -> usize {
        once(&self.main)
            .chain(self.graphs_not_in_main())
            .map(|graph| size_of::<VectorSearchGraph>() + graph.memory_usage())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::super::error::TestResult;
    use super::*;
    use crate::graph::shared_vector::{SharedVector, counting_allocator};
    use crate::runtime::value::Value;
    use crate::runtime::vec_distance;

    const ATTRIBUTE: u16 = 3;

    /// An index on [`ATTRIBUTE`] of dimension 2.
    fn index_of(
        metric: &str,
        ef_runtime: Option<usize>,
    ) -> VectorIndexVersion {
        VectorIndexVersion::new(&VectorIndexOptions {
            dimension: 2,
            similarity_function: Some(metric.to_owned()),
            ef_runtime,
            ..VectorIndexOptions::default()
        })
    }

    /// A store in which each id is the position of its vector.
    fn store(vectors: &[[f32; 2]]) -> AttributeStore {
        let value = |vector: &[f32; 2]| Value::VecF32(SharedVector::new(vector));
        let rows = (0..)
            .zip(vectors)
            .map(|(id, vector)| (id, vec![(ATTRIBUTE, value(vector))]))
            .collect();
        let mut store = AttributeStore::new();
        store.insert_attrs(&rows).unwrap();
        store
    }

    /// `ids` as records, each linked to the one before it and the one after it, entered by the first.
    fn chain(
        ids: &[u64],
        tombstones: &[u64],
    ) -> TestResult<Arc<VectorSearchGraph>> {
        let mut graph = VectorSearchGraph::new(4);
        for (at, &id) in ids.iter().enumerate() {
            let neighbours = [at.checked_sub(1), Some(at + 1)].into_iter().flatten();
            let links: Vec<u64> = neighbours.filter_map(|at| ids.get(at).copied()).collect();
            graph.insert_record(id, &links)?;
        }
        graph.set_entry_point(ids[0])?;
        for &id in tombstones {
            graph.insert_tombstone(id);
        }
        Ok(Arc::new(graph))
    }

    /// L2: the dimension is checked before the elements, and both before the entity count cuts `k`,
    /// here to 0. The texts are what a client reads.
    #[test]
    fn a_malformed_query_is_refused_by_its_dimension_then_its_elements() {
        let index = index_of("euclidean", None);
        let query = |query: &[f32]| {
            let rows = index.query(&AttributeStore::new(), ATTRIBUTE, 0, query, 5);
            rows.map_err(|error| error.to_string())
        };
        for malformed in [&[1.0; 3][..], &[f32::NAN; 3], &[f32::INFINITY]] {
            let got = malformed.len();
            let refused = format!("Vector dimension mismatch, expected 2 but got {got}");
            assert_eq!(query(malformed), Err(refused));
        }
        for element in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let refused = Err("Query vector contains non-finite values".to_owned());
            assert_eq!(query(&[1.0, element]), refused);
            assert_eq!(query(&[element, 1.0]), refused);
        }
        assert_eq!(query(&[1.0, f32::MAX]), Ok(vec![]));
    }

    /// L2: the rows are those of an exact search over the ids the index holds, whichever of its
    /// graphs holds them, and each score is `vec_distance`'s, bit for bit.
    #[test]
    fn a_query_searches_every_graph_and_scores_by_vec_distance() -> TestResult {
        let vectors: Vec<[f32; 2]> = (0..12u8)
            .map(|id| [f32::from(id % 4) + 0.1, f32::from(id / 4) - 0.7])
            .collect();
        let store = store(&vectors);
        // No two live ids are nearly as far from here by any metric, so the search's kernels and
        // `vec_distance` rank them alike on every CPU.
        let from = [1.35, 0.25];
        for metric in ["euclidean", "cosine", "ip"] {
            let mut index = index_of(metric, None);
            index.main = chain(&[0, 1, 2, 3, 4, 5], &[])?;
            // Newer graphs delete 1 and 7, and write 3 and 6 again. No two dead ids are neighbours
            // in main: a search crosses one.
            index.sealed = Arc::new([chain(&[6, 7], &[1])?, chain(&[3, 8], &[])?]);
            index.open = Some(chain(&[9, 6], &[7])?);
            index.unfolded = Arc::new([chain(&[10], &[])?, chain(&[11], &[])?]);
            let score = |vector| vec_distance::distance(Some(metric), &from, vector).unwrap();
            let mut exact: Vec<(u64, f64)> = [0, 2, 3, 4, 5, 6, 8, 9, 10, 11]
                .map(|id| (id as u64, score(&vectors[id])))
                .to_vec();
            exact.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            for k in [1, 4, 10, usize::MAX] {
                let rows = index.query(&store, ATTRIBUTE, 12, &from, k)?;
                assert_eq!(rows, exact[..k.min(10)], "{metric}, k {k}");
            }
            // No more rows than there are entities.
            let rows = index.query(&store, ATTRIBUTE, 3, &from, usize::MAX)?;
            assert_eq!(rows, exact[..3]);
        }
        Ok(())
    }

    /// An efRuntime of 0 is the default: a search that keeps one candidate stops at 0, as 1 is
    /// farther, and one that keeps 10 goes on to 2.
    #[test]
    fn an_ef_runtime_of_0_searches_as_the_default_does() -> TestResult {
        let store = store(&[[5.0, 0.0], [6.0, 0.0], [1.0, 0.0]]);
        for (ef_runtime, nearest) in [(Some(1), 0), (Some(0), 2), (None, 2)] {
            let mut index = index_of("euclidean", ef_runtime);
            index.main = chain(&[0, 1, 2], &[])?;
            let rows = index.query(&store, ATTRIBUTE, 3, &[0.0, 0.0], 1)?;
            assert_eq!(rows[0].0, nearest, "{ef_runtime:?}");
        }
        Ok(())
    }

    /// A graph with these records and tombstones.
    fn graph(
        records: &[u64],
        tombstones: &[u64],
    ) -> TestResult<Arc<VectorSearchGraph>> {
        let mut graph = VectorSearchGraph::new(4);
        for &id in records {
            graph.insert_record(id, &[])?;
        }
        for &id in tombstones {
            graph.insert_tombstone(id);
        }
        Ok(Arc::new(graph))
    }

    /// L7: an option left out is its default, and one given is reported as it is, a 0 included.
    #[test]
    fn options_are_the_given_ones_or_the_defaults() {
        let given = |name: Option<&str>, [m, ef_construction, ef_runtime]: [Option<usize>; 3]| {
            let index = VectorIndexVersion::new(&VectorIndexOptions {
                dimension: 3,
                similarity_function: name.map(str::to_owned),
                m,
                ef_construction,
                ef_runtime,
            });
            let options = index.options();
            let numbers = [options.m, options.ef_construction, options.ef_runtime];
            let main = index.main_write_options(7);
            assert_eq!((main.dimension, main.attribute), (3, 7));
            assert_eq!(main.metric, options.metric);
            let main = [index.main.max_links(), main.m, main.l_build];
            (options.dimension, options.metric, numbers, main)
        };
        // Main has 1.1 times 2M links, and is written with half of efConstruction.
        let left_out = given(None, [None; 3]);
        let defaults = ([16, 200, 10], [36, 16, 100]);
        assert_eq!(left_out, (3, Metric::Euclidean, defaults.0, defaults.1));
        for (name, metric) in [("ip", Metric::Ip), ("cosine", Metric::Cosine)] {
            let zeros = given(Some(name), [Some(0); 3]);
            assert_eq!(zeros, (3, metric, [0; 3], [36, 16, 100]));
        }
        let all = given(Some("euclidean"), [Some(5), Some(60), Some(usize::MAX)]);
        let numbers = [5, 60, usize::MAX];
        assert_eq!(all, (3, Metric::Euclidean, numbers, [11, 5, 30]));
    }

    /// What falkordb-server 6.4.0 and 6.4.1 refuse and accept.
    #[test]
    fn create_refuses_what_the_released_engine_does() {
        let refuses = |dimension, m| {
            let options = VectorIndexOptions {
                dimension,
                m,
                ..VectorIndexOptions::default()
            };
            options.is_refused()
        };
        let all = |dimension| {
            [None, Some(0), Some(1), Some(32_767), Some(32_768)].map(|m| refuses(dimension, m))
        };
        assert_eq!(all(4), [false, false, true, false, true]);
        assert_eq!(all(0), [false; 5]);
        assert_eq!(all(1 << 62), [true; 5]);
        let large = [65_536, (1 << 62) - 1, i64::MAX as u64];
        assert_eq!(large.map(|dimension| refuses(dimension, None)), [false; 3]);
    }

    /// An id's newest entry decides, whichever graph it is in, and an id counts once per graph.
    #[test]
    fn held_ids_and_the_counts_follow_the_newest_entry() -> TestResult {
        let state = |version: &VectorIndexVersion| {
            let held: Vec<u64> = version.held_ids().iter().collect();
            (held, version.graph_count(), version.entries_not_in_main())
        };
        let mut version = VectorIndexVersion::new(&VectorIndexOptions::default());
        assert_eq!(state(&version), (vec![], 1, 0));
        version.main = graph(&[1, 2, 3, 4, 5], &[])?;
        assert_eq!(state(&version), (vec![1, 2, 3, 4, 5], 1, 0));
        // 2 is deleted, then written again. 6's record is hidden by its own graph's tombstone, so
        // that graph has one entry for it.
        version.sealed = Arc::new([graph(&[3, 6], &[2, 6])?, graph(&[2], &[])?]);
        assert_eq!(state(&version), (vec![1, 2, 3, 4, 5], 3, 4));
        version.open = Some(graph(&[7], &[3])?);
        assert_eq!(state(&version), (vec![1, 2, 4, 5, 7], 4, 6));
        // An empty graph is not searched.
        version.unfolded = Arc::new([graph(&[], &[])?, graph(&[3], &[1])?]);
        assert_eq!(state(&version), (vec![2, 3, 4, 5, 7], 5, 8));
        Ok(())
    }

    /// #4325's cap: a job folds until P is large enough to seal, so a write of a million entries leaves
    /// no P above 50,000 and one graph's. While the index builds, it folds everything at once.
    #[test]
    fn a_fold_takes_no_more_graphs_than_p_has_room_for() -> TestResult {
        let deletes = |ids: Range<u64>| {
            let mut graph = VectorSearchGraph::new(4);
            graph.insert_tombstones(&ids.collect());
            Arc::new(graph)
        };
        let attributes = AttributeStore::new();
        for size in [50_000, 30_000, 700] {
            let mut version = VectorIndexVersion::new(&VectorIndexOptions::default());
            let graphs = 1_000_000 / size;
            version.unfolded = (0..graphs)
                .map(|at| deletes(at * size..(at + 1) * size))
                .collect();
            assert_eq!(version.graphs_to_fold(true) as u64, graphs);
            while version.has_unfolded() {
                let fold = version.next_fold(false, &attributes, ATTRIBUTE)?;
                version.take_fold(&fold.expect("graphs to fold"))?;
            }
            let entries: Vec<u64> = version.sealed.iter().map(|p| p.entry_count()).collect();
            // The merger is free for the first alone.
            assert_eq!(entries[0], 4_096u64.next_multiple_of(size), "{size}");
            let full = 50_000u64.next_multiple_of(size);
            assert!(
                entries[1..].iter().all(|&count| count == full),
                "{size}: {entries:?}"
            );
            assert_eq!(version.entries_not_in_main(), graphs * size);
        }
        // A P that a build left above the limit is sealed as it is.
        let mut version = VectorIndexVersion::new(&VectorIndexOptions::default());
        version.open = Some(deletes(0..60_000));
        version.unfolded = Arc::new([deletes(60_000..60_001)]);
        assert_eq!(
            [true, false].map(|building| version.graphs_to_fold(building)),
            [1, 0]
        );
        let fold = version.next_fold(false, &attributes, ATTRIBUTE)?;
        assert!(fold.is_some_and(|fold| fold.seal));
        Ok(())
    }

    /// A fold goes in only where what it read still is: the same P, and the same oldest graphs.
    #[test]
    fn a_fold_over_other_graphs_is_refused() -> TestResult {
        let (attributes, a, b) = (AttributeStore::new(), graph(&[], &[1])?, graph(&[], &[2])?);
        let mut read = VectorIndexVersion::new(&VectorIndexOptions::default());
        read.unfolded = Arc::new([Arc::clone(&a), Arc::clone(&b)]);
        let fold = read
            .fold(2, false, &attributes, ATTRIBUTE)?
            .expect("graphs");
        let refused = |change: &dyn Fn(&mut VectorIndexVersion)| {
            let mut version = read.clone();
            change(&mut version);
            version.take_fold(&fold).err()
        };
        assert_eq!(refused(&|_| {}), None);
        assert_eq!(refused(&|version| version.main = Arc::clone(&a)), None);
        let overtaken = Some(JobError::Overtaken);
        assert_eq!(
            refused(&|version| version.open = Some(Arc::clone(&a))),
            overtaken
        );
        assert_eq!(
            refused(&|version| version.unfolded = Arc::new([Arc::clone(&a)])),
            overtaken
        );
        let swapped = [Arc::clone(&b), Arc::clone(&a)];
        assert_eq!(
            refused(&|version| version.unfolded = Arc::new(swapped.clone())),
            overtaken
        );
        Ok(())
    }

    /// Constraint 20: the reported size is what the index's graphs hold, wherever they are.
    #[test]
    fn memory_usage_is_what_every_graph_allocated() -> TestResult {
        let filled = |size: u64| -> TestResult<_> {
            let count = counting_allocator::start();
            let mut graph = VectorSearchGraph::new(16);
            (0..size * 1_000).try_for_each(|id| graph.insert_record(id, &[id; 32]))?;
            graph.shrink_to_fit();
            let held = usize::try_from(count.live_bytes()).unwrap();
            Ok((Arc::new(graph), size_of::<VectorSearchGraph>() + held))
        };
        let graphs = [filled(1)?, filled(2)?, filled(3)?, filled(4)?];
        let expected: usize = graphs.iter().map(|(_, bytes)| bytes).sum();
        let [main, sealed, open, unfolded] = graphs.map(|(graph, _)| graph);
        let mut version = VectorIndexVersion::new(&VectorIndexOptions::default());
        (version.main, version.open) = (main, Some(open));
        (version.sealed, version.unfolded) = (Arc::new([sealed]), Arc::new([unfolded]));
        assert_eq!(version.memory_usage(), expected);
        Ok(())
    }
}
