//! One vector index in one version of the graph: its options, and the graphs a query searches.

use std::iter::once;
use std::sync::Arc;

use roaring::RoaringTreemap;

use super::error::WriteError;
use super::linker::WriteOptions;
use super::rounds::main_l_build;
use super::search_graph::VectorSearchGraph;
use crate::entity_type::EntityType;
use crate::graph::graph::Graph;
use crate::index::falkordb::falkordb_index::{BuildCursor, FalkorDbIndex, IndexKey};
use crate::index::falkordb::graph_writes::scan_entities;
use crate::index::falkordb::online_build::Workers;
use crate::index::falkordb::versioned::{BuildState, IndexEntry, VersionedIndex};
use crate::index::vector_index_options::VectorIndexOptions;
use crate::vector_kernels::Metric;

const DEFAULT_M: usize = 16;
const DEFAULT_EF_CONSTRUCTION: usize = 200;
const DEFAULT_EF_RUNTIME: usize = 10;

/// The largest M that CREATE accepts: 2M links have to be countable in 16 bits.
const MAX_M: usize = 32_767;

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

/// One vector index in one version. A clone shares every graph.
///
/// An id can have an entry in several graphs, and its newest entry says whether the index holds
/// it. From oldest to newest: `main`, `sealed`, `open`, `unfolded`.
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

    /// Every graph but main, oldest first.
    pub fn graphs_not_in_main(&self) -> impl DoubleEndedIterator<Item = &Arc<VectorSearchGraph>> {
        self.sealed
            .iter()
            .chain(&self.open)
            .chain(self.unfolded.iter())
    }

    /// How many entries the graphs other than main have, one per id per graph.
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4327"))]
    pub fn entries_not_in_main(&self) -> u64 {
        self.graphs_not_in_main()
            .map(|graph| graph.entry_count())
            .sum()
    }

    /// How many graphs a query searches: main, even an empty one, and every other graph that has
    /// an entry.
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4322"))]
    pub fn graph_count(&self) -> usize {
        1 + self
            .graphs_not_in_main()
            .filter(|graph| graph.entry_count() > 0)
            .count()
    }

    #[cfg(test)]
    pub fn main_mut(&mut self) -> &mut VectorSearchGraph {
        Arc::make_mut(&mut self.main)
    }

    /// Adds `graph`, the newest, as a write's commit does (#4324).
    #[cfg(test)]
    pub fn push_unfolded(
        &mut self,
        graph: VectorSearchGraph,
    ) {
        let unfolded = self.unfolded.iter().cloned();
        self.unfolded = unfolded.chain([Arc::new(graph)]).collect();
    }

    /// The ids whose newest entry is a record.
    #[cfg(test)]
    pub fn held_ids(&self) -> RoaringTreemap {
        let mut held = RoaringTreemap::new();
        let mut decided = RoaringTreemap::new();
        let newest_first = self.graphs_not_in_main().rev();
        for graph in newest_first.chain(once(&self.main)) {
            held |= graph.record_set() - graph.tombstones() - &decided;
            decided |= graph.record_set() | graph.tombstones();
        }
        held
    }
}

/// A batch puts its vectors into main ([`VectorIndexVersion::insert_batch`]). A writer's go into a
/// newer graph, whose entry for an id decides over main's. So whatever writers did since a batch
/// was read, its main goes into the published copy as it is, and nothing else changes.
impl VersionedIndex for VectorIndexVersion {
    type Cursor = BuildCursor;
    type Changes = ();
    /// main'.
    type Batch = Arc<VectorSearchGraph>;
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

    /// Nothing: no write reaches a vector index until #4324, and then in a graph of its own.
    fn writer_record(
        &mut self,
        _state: &mut BuildState<BuildCursor>,
        _changes: (),
        _place: impl Fn(u64) -> Option<BuildCursor>,
        _scratch: &mut (),
    ) {
    }

    /// The fork has written nothing in the index, as no write reaches a vector index until #4324:
    /// the published copy is right as it is.
    fn writer_rebase(
        &mut self,
        _state: &BuildState<BuildCursor>,
        _name: &Self::Name,
        _written: &RoaringTreemap,
        _published: &Graph,
        _fork: &Graph,
    ) {
    }

    /// Never run: catching up costs nothing here, so a batch always inserts ([`Self::batch_len`]).
    /// It would give the same index.
    fn indexer_catch_up(
        &mut self,
        _state: &BuildState<BuildCursor>,
        name: &Self::Name,
        _written: &RoaringTreemap,
        _batch_version: &Graph,
        published: &Graph,
    ) {
        if let Some(published) = Self::entry(&published.falkordb_index, name) {
            let main = Arc::clone(&self.main);
            *self = published.index.clone();
            self.main = main;
        }
    }

    fn indexer_insert(
        &mut self,
        _name: &Self::Name,
        batch: &Self::Batch,
        _written: &RoaringTreemap,
        _from: BuildCursor,
        _next: Option<BuildCursor>,
        _published: &Graph,
    ) {
        self.main = Arc::clone(batch);
    }

    /// None: putting main in costs the same whatever it holds.
    fn batch_len(_batch: &Self::Batch) -> usize {
        0
    }

    fn indexer_read(
        &self,
        version: &Graph,
        name: &Self::Name,
        from: BuildCursor,
        budget: usize,
        workers: &Workers<'_>,
    ) -> Result<(Self::Batch, Option<BuildCursor>), WriteError> {
        let mut ids = Vec::new();
        let next = scan_entities(version, &name.1.0, from, budget, |id| ids.push(id));
        let main = self.insert_batch(version, name, ids, workers)?;
        Ok((Arc::new(main), next))
    }

    fn indexer_add(
        &mut self,
        batch: &mut Self::Batch,
    ) {
        self.main = Arc::clone(batch);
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
    use crate::graph::shared_vector::counting_allocator;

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
