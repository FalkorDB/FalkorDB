//! One vector index in one version of the graph: its options, the graphs a query searches, and the
//! KNN query over them.

use std::iter::once;
use std::sync::Arc;

use arcstr::ArcStr;
use roaring::RoaringTreemap;
use thiserror::Error;

use super::build::VectorBatch;
use super::error::{SearchError, WriteError};
use super::insert::GraphWriter;
use super::linker::WriteOptions;
use super::rounds::{VECTOR_READ_BATCH, is_valid, main_l_build};
use super::search::{SearchOptions, search};
use super::search_graph::VectorSearchGraph;
use crate::entity_type::EntityType;
use crate::graph::attribute_store::AttributeStore;
use crate::graph::graph::{Graph, LabelId, TypeId};
use crate::graph::shared_vector::SharedVector;
use crate::index::falkordb::falkordb_index::{BuildCursor, FalkorDbIndex, IndexKey};
use crate::index::falkordb::online_build::Workers;
use crate::index::falkordb::versioned::{BatchError, BuildState, IndexEntry, VersionedIndex};
use crate::index::vector_index_options::VectorIndexOptions;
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

/// The entities a vector index covers in one version of the graph, and their vectors.
pub struct Covered<'graph> {
    graph: &'graph Graph,
    attributes: &'graph AttributeStore,
    entity: EntityType,
    /// The id of the label or of the relationship type. `None` while the graph has never had an
    /// entity of it.
    label: Option<usize>,
    /// Entities known to have it, about which the graph is not asked.
    labelled: Option<&'graph RoaringTreemap>,
    options: WriteOptions,
}

impl<'graph> Covered<'graph> {
    /// What the index `name`, written with `options`, covers in `graph`, where `labelled` have its
    /// label or type.
    pub fn new(
        graph: &'graph Graph,
        (entity, (label, _)): &(EntityType, IndexKey),
        options: WriteOptions,
        labelled: Option<&'graph RoaringTreemap>,
    ) -> Self {
        let (attributes, label) = match entity {
            EntityType::Node => (graph.node_attrs(), graph.get_label_id(label).map(|id| id.0)),
            EntityType::Relationship => (
                graph.relationship_attrs(),
                graph.get_type_id(label).map(|id| id.0),
            ),
        };
        Self {
            graph,
            attributes,
            entity: *entity,
            label,
            labelled,
            options,
        }
    }

    /// Fills `vectors` with the vector the index must hold for each of `ids`: a valid one, of an
    /// entity with the index's label or relationship type. An entity keeps its vector when it loses
    /// the label, so both are asked for.
    fn vectors(
        &self,
        ids: &[u64],
        vectors: &mut Vec<Option<&'graph SharedVector>>,
    ) {
        let (attribute, dimension) = (self.options.attribute, self.options.dimension);
        let has_label = |id: u64| {
            let known = self.labelled.is_some_and(|ids| ids.contains(id));
            known
                || self.label.is_some_and(|label| match self.entity {
                    EntityType::Node => self.graph.node_has_label_id(id.into(), LabelId(label)),
                    EntityType::Relationship => {
                        self.graph.edge_has_type_id(id.into(), TypeId(label))
                    }
                })
        };
        vectors.clear();
        self.attributes.prefetch_vectors(ids, attribute, dimension);
        self.attributes
            .get_vector_attrs_by_idx_batch_into(ids, attribute, dimension, vectors);
        for (&id, vector) in ids.iter().zip(vectors) {
            *vector = vector.filter(|vector| is_valid(vector) && has_label(id));
        }
    }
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
    /// The graph that `unfolded` is folded into.
    open: Option<Arc<VectorSearchGraph>>,
    /// The graphs that commits added since the last fold, oldest first.
    unfolded: Arc<[Arc<VectorSearchGraph>]>,
    /// The open W of the write that this version belongs to, once it has an entry. A published
    /// version has none.
    open_write: Option<Box<OpenWrite>>,
    /// How many of `unfolded`'s last graphs that write froze. In a published version, 0.
    own_frozen: usize,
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
            unfolded: Arc::default(),
            open_write: None,
            own_frozen: 0,
        }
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

    /// Takes a write's changes into its W: the entities `ids`, which may have entered the index, left
    /// it, or got another vector. `now` is the write's own version. An entity `now` covers with a
    /// valid vector becomes a record, and any other a tombstone.
    ///
    /// `before` is the published version, if this index is in it and no other write was published
    /// since this one began. An entity the write has no entry for yet, and which must be in the index
    /// with the same vector as before, bit for bit, or out of it as before, gets no entry.
    ///
    /// The tombstones go in first, for the whole of `ids`: an insert reads the vector of any record
    /// it meets in W, and a deleted one's is gone. Then the records, both by ascending id.
    ///
    /// # Errors
    /// If W cannot be written, which is a bug. It may be half written: the write is abandoned.
    pub fn apply_write(
        &mut self,
        ids: &RoaringTreemap,
        now: &Covered,
        before: Option<&Covered>,
    ) -> Result<(), WriteError> {
        let (mut new, mut old, mut records) = (Vec::new(), Vec::new(), RoaringTreemap::new());
        let (mut ids, mut batch) = (ids.iter(), Vec::new());
        loop {
            batch.clear();
            batch.extend(ids.by_ref().take(VECTOR_READ_BATCH));
            if batch.is_empty() {
                break;
            }
            now.vectors(&batch, &mut new);
            if let Some(before) = before {
                before.vectors(&batch, &mut old);
            }
            for (at, &id) in batch.iter().enumerate() {
                let unchanged = before.is_some()
                    && match (old[at], new[at]) {
                        (Some(old), Some(new)) => old.same_bits(new),
                        (old, new) => old.is_none() && new.is_none(),
                    };
                if unchanged && !self.wrote(id) {
                    continue;
                }
                if new[at].is_some() {
                    records.insert(id);
                } else {
                    self.write_entry(now.options, id, |writer| writer.insert_tombstone(id))?;
                }
            }
        }
        for id in &records {
            self.write_entry(now.options, id, |writer| writer.insert(now.attributes, id))?;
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

    /// Whether the write has an entry for `id`, in its open W or in a graph it froze.
    fn wrote(
        &self,
        id: u64,
    ) -> bool {
        self.own_graphs().any(|graph| graph.entry(id).is_some())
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

    /// The graphs a query searches, newest first: every other graph that has an entry, a write's
    /// open W first, and then main, even an empty one.
    pub fn searched_graphs(&self) -> impl Iterator<Item = &VectorSearchGraph> {
        let open = self.open_write.iter().map(|open| open.writer.graph());
        open.chain(self.graphs_not_in_main().rev().map(Arc::as_ref))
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

    /// As the folder will publish it (#4325): the `count` oldest unfolded graphs go into the open P,
    /// and then P is sealed if `seal`. `attributes` are this version's.
    #[cfg(all(test, feature = "vector-index"))]
    pub fn fold_oldest(
        &mut self,
        attributes: &AttributeStore,
        attribute: u16,
        count: usize,
        seal: bool,
    ) -> Result<(), WriteError> {
        let options = self.main_write_options(attribute);
        let (folded, newer) = self.unfolded.split_at(count.min(self.unfolded.len()));
        let graph = self.open.take().map(Arc::unwrap_or_clone);
        let graph = graph.unwrap_or_else(|| VectorSearchGraph::new(options.m as u64));
        let open = Arc::new(graph.fold(folded, newer, attributes, options)?);
        self.unfolded = newer.into();
        if seal {
            self.sealed = self.sealed.iter().cloned().chain(once(open)).collect();
        } else {
            self.open = Some(open);
        }
        Ok(())
    }

    /// As the last merge will publish it (#4326): `main` holds everything.
    #[cfg(all(test, feature = "vector-index"))]
    pub fn merge_all(
        &mut self,
        main: Arc<VectorSearchGraph>,
    ) {
        self.main = main;
        self.sealed = Arc::default();
        self.open = None;
        self.unfolded = Arc::default();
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
    type Name = (EntityType, IndexKey);
    type Scratch = ();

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
    /// the version of the write and the published one.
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
