//! The KNN search over a vector index's graphs (#4030, Design "A query"; Signatures §4).
//!
//! Each graph is searched on its own, greedily, from its entry point. The search keeps the
//! L = max(efRuntime, k) closest candidates it has met, and expands the closest one it has not
//! expanded yet: it meets that candidate's links and scores them. It ends once all L are expanded.
//! Then the graphs' candidates are merged by distance, and the k closest become the rows.
//!
//! **Which candidates count.** The graphs come newest first. An id's entry in a graph is a
//! tombstone if the graph's tombstone set holds it, else a record if its blocks do
//! ([`VectorSearchGraph::entry`]). A candidate met in graph g is dead there when g's entry for it
//! is a tombstone, or when a graph newer than g has any entry for it. A dead candidate is not
//! scored and never returned, and its links are followed one hop, no deeper: its live neighbours
//! are met as if they were links of the node being expanded. So an id is returned at most once,
//! from its newest graph with an entry, and only if that entry is a record.
//!
//! **Distances.** Candidates are ordered by the kernels' distance ([`Kernel::many`]), from vectors
//! read only through the attribute store's borrowing batch read, at the index's dimension. A
//! row's score is `vec_distance::distance`, recomputed: never the kernel's.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use rustc_hash::FxHashSet;

use super::search_graph::{Entry, Links, VectorSearchGraph};
use crate::graph::attribute_store::AttributeStore;
use crate::graph::shared_vector::SharedVector;
use crate::runtime::vec_distance;
use crate::vector_kernels::{Kernel, Metric};

/// What a search needs of its index's definition.
#[derive(Clone, Copy, Debug)]
pub struct SearchOptions {
    pub metric: Metric,
    /// The index's dimension: every vector is read at it, never at its header's length (§5).
    pub dimension: usize,
    /// The attribute that holds the vectors.
    pub attribute: u16,
    /// efRuntime, a 0 given already resolved to the default.
    pub ef_runtime: usize,
}

/// The rows of a KNN over `graphs`, newest first (a write's W, the frozen graphs, the open P, the
/// sealed Ps, main last), whose vectors are `attributes`' at the same version: at most `k` ids,
/// each with its score, `vec_distance::distance` from `query` to its vector. In Lean's `rowBefore`
/// order: by score, a NaN last, −0.0 equal to +0.0, and equal scores by ascending id.
///
/// # Panics
/// If `query` is not `options.dimension` floats long.
pub fn search(
    graphs: &[&VectorSearchGraph],
    attributes: &AttributeStore,
    options: SearchOptions,
    query: &[f32],
    k: usize,
) -> Vec<(u64, f64)> {
    assert_eq!(query.len(), options.dimension, "the query's dimension");
    if k == 0 {
        return Vec::new();
    }
    let kernel = Kernel::new(options.metric);
    let mut searcher = Searcher {
        attributes,
        options,
        kernel,
        query,
        query_norm: kernel.squared_norm(query),
        width: options.ef_runtime.max(k),
        batch: Vec::new(),
        vectors: Vec::new(),
        scored: Vec::new(),
        floats: Vec::new(),
        norms: Vec::new(),
        distances: Vec::new(),
    };
    let mut found = Vec::new();
    VISITED.with_borrow_mut(|visited| {
        for (newer, graph) in graphs.iter().enumerate() {
            found.extend(searcher.search_graph(graph, &graphs[..newer], visited));
        }
    });
    // Ids are distinct across graphs (one live entry each), so the order is total.
    found.sort_unstable_by(Candidate::order);
    found.truncate(k);
    let metric = Some(metric_name(options.metric));
    let mut rows: Vec<(u64, f64)> = found
        .iter()
        .map(|candidate| {
            let vector = &candidate.vector[..options.dimension];
            let score = vec_distance::distance(metric, query, vector).expect("as long");
            (candidate.id, score)
        })
        .collect();
    rows.sort_unstable_by(|a, b| row_order((a.1, a.0), (b.1, b.0)));
    rows
}

/// The metric's name, as `vec_distance::distance` takes it.
const fn metric_name(metric: Metric) -> &'static str {
    match metric {
        Metric::Euclidean => "euclidean",
        Metric::Cosine => "cosine",
        Metric::Ip => "ip",
    }
}

/// The order of candidates and rows (Lean's `rowBefore`), on (distance, id): by distance, a NaN
/// last; otherwise by `partial_cmp`, so −0.0 equals +0.0 (never `total_cmp`); equal distances by
/// ascending id.
fn row_order(
    a: (f64, u64),
    b: (f64, u64),
) -> Ordering {
    let by_distance = match (a.0.is_nan(), b.0.is_nan()) {
        (false, false) => a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal),
        // false before true: a NaN after every number, and two NaNs equal.
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    };
    by_distance.then(a.1.cmp(&b.1))
}

/// The kernel's distance as a key whose order is [`row_order`]'s on distances: a NaN after every
/// number, −0.0 equal to +0.0. Each key is one compare, where `row_order` checks for NaN.
fn distance_key(distance: f32) -> u32 {
    if distance.is_nan() {
        return u32::MAX;
    }
    // + 0.0 turns −0.0 into +0.0. Then a number's bits order as unsigned once the sign is flipped,
    // or every bit for a negative one.
    let bits = (distance + 0.0).to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | 1 << 31
    }
}

/// An id met in the graph being searched, live there, with its vector and the key of the kernel's
/// distance from the query.
#[derive(Clone, Copy)]
struct Candidate<'version> {
    key: u32,
    id: u64,
    vector: &'version SharedVector,
}

impl<'version> Candidate<'version> {
    fn new(
        distance: f32,
        id: u64,
        vector: &'version SharedVector,
    ) -> Self {
        let key = distance_key(distance);
        Self { key, id, vector }
    }

    /// `row_order` on (kernel distance, id).
    fn order(
        &self,
        other: &Self,
    ) -> Ordering {
        (self.key, self.id).cmp(&(other.key, other.id))
    }
}

/// A candidate ordered by [`Candidate::order`], for the heaps.
#[derive(Clone, Copy)]
struct Ordered<'version>(Candidate<'version>);

impl PartialEq for Ordered<'_> {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ordered<'_> {}

impl PartialOrd for Ordered<'_> {
    fn partial_cmp(
        &self,
        other: &Self,
    ) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ordered<'_> {
    fn cmp(
        &self,
        other: &Self,
    ) -> Ordering {
        self.0.order(&other.0)
    }
}

/// One graph's search list: the closest `width` candidates met, and those not expanded yet. A step
/// costs O(log width) on `kept`, O(log n) on `unexpanded`, n the candidates admitted, evicted too.
struct Beam<'version> {
    width: usize,
    /// The closest `width` candidates met, the farthest on top.
    kept: BinaryHeap<Ordered<'version>>,
    /// The candidates not expanded yet, the closest on top. One that has left `kept` stays here.
    unexpanded: BinaryHeap<Reverse<Ordered<'version>>>,
}

impl<'version> Beam<'version> {
    fn new(width: usize) -> Self {
        // efRuntime and k come from the query: the heaps grow with what is found, past a reserve.
        let reserve = width.min(1_024);
        Self {
            width,
            kept: BinaryHeap::with_capacity(reserve),
            unexpanded: BinaryHeap::with_capacity(reserve),
        }
    }

    /// Kept if fewer than `width` are, or if closer than the farthest kept, which then leaves.
    fn insert(
        &mut self,
        candidate: Candidate<'version>,
    ) {
        if self.kept.len() < self.width {
            self.kept.push(Ordered(candidate));
        } else if let Some(mut farthest) = self.kept.peek_mut()
            && candidate.order(&farthest.0) == Ordering::Less
        {
            *farthest = Ordered(candidate);
        } else {
            return;
        }
        self.unexpanded.push(Reverse(Ordered(candidate)));
    }

    /// The closest kept candidate not expanded yet. It is the closest unexpanded one, unless that
    /// one has left `kept`: then it is after every kept one, and so is every other unexpanded one.
    fn expand_next(&mut self) -> Option<u64> {
        let Reverse(Ordered(candidate)) = self.unexpanded.pop()?;
        let left = self.kept.len() == self.width
            && self
                .kept
                .peek()
                .is_some_and(|farthest| candidate.order(&farthest.0) == Ordering::Greater);
        if left {
            self.unexpanded.clear();
            return None;
        }
        Some(candidate.id)
    }
}

/// What an id is in the graph being searched.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Met {
    /// A record, and no newer graph has an entry for it: a candidate.
    Live,
    /// A tombstone here, or a newer graph has an entry for it: not scored, its links followed one
    /// hop.
    Dead,
    /// No entry here.
    Absent,
}

/// What `id` is in `graph`, whose newer graphs are `newer`: two lookups per newer graph.
fn met(
    graph: &VectorSearchGraph,
    newer: &[&VectorSearchGraph],
    id: u64,
) -> Met {
    match graph.entry(id) {
        None => Met::Absent,
        Some(Entry::Tombstone) => Met::Dead,
        Some(Entry::Record) if newer.iter().any(|g| g.entry(id).is_some()) => Met::Dead,
        Some(Entry::Record) => Met::Live,
    }
}

/// One query's search: its query, and buffers every graph's search reuses.
struct Searcher<'version, 'query> {
    attributes: &'version AttributeStore,
    options: SearchOptions,
    kernel: Kernel,
    query: &'query [f32],
    /// The query's squared norm, by the kernels' own function: cosine reads it.
    query_norm: f32,
    /// L = max(efRuntime, k).
    width: usize,
    /// The live ids met by one expansion, to score.
    batch: Vec<u64>,
    vectors: Vec<Option<&'version SharedVector>>,
    /// The batch's ids that have a vector, with it, its floats and its squared norm.
    scored: Vec<(u64, &'version SharedVector)>,
    floats: Vec<&'version [f32]>,
    norms: Vec<f32>,
    distances: Vec<f32>,
}

impl<'version> Searcher<'version, '_> {
    /// The closest live candidates of `graph` the greedy search finds, at most L.
    fn search_graph(
        &mut self,
        graph: &VectorSearchGraph,
        newer: &[&VectorSearchGraph],
        visited: &mut Visited,
    ) -> Vec<Candidate<'version>> {
        let Some(entry_point) = graph.entry_point() else {
            return Vec::new();
        };
        visited.begin();
        let mut beam = Beam::new(self.width);
        self.batch.clear();
        visited.insert(entry_point);
        self.meet(graph, newer, entry_point, visited);
        self.score_batch(&mut beam);
        while let Some(id) = beam.expand_next() {
            self.batch.clear();
            for link in graph.links(id).into_iter().flat_map(Links::iter) {
                if visited.insert(link) {
                    self.meet(graph, newer, link, visited);
                }
            }
            self.score_batch(&mut beam);
        }
        beam.kept.into_iter().map(|kept| kept.0).collect()
    }

    /// `id`, met for the first time: a live one goes in the batch; a dead one's live links not met
    /// yet do (one hop). A dead link of a dead id stays unmet, so another route may pass it.
    fn meet(
        &mut self,
        graph: &VectorSearchGraph,
        newer: &[&VectorSearchGraph],
        id: u64,
        visited: &mut Visited,
    ) {
        match met(graph, newer, id) {
            Met::Live => self.batch.push(id),
            Met::Dead => {
                for link in graph.links(id).into_iter().flat_map(Links::iter) {
                    if !visited.contains(link) && met(graph, newer, link) == Met::Live {
                        visited.insert(link);
                        self.batch.push(link);
                    }
                }
            }
            Met::Absent => {}
        }
    }

    /// Scores the batch and offers each id to `beam`. An id with no vector of the index's
    /// dimension at this version is skipped: the index holds none (#4030's L1).
    ///
    /// The batch's vectors are prefetched, then read. The guessed next expansion's are not
    /// prefetched early, while this batch scores: on an Apple M5 that made the median query 5–10%
    /// slower, at d128 and d768, ef 10 and 100.
    fn score_batch(
        &mut self,
        beam: &mut Beam<'version>,
    ) {
        if self.batch.is_empty() {
            return;
        }
        let SearchOptions {
            attribute,
            dimension,
            ..
        } = self.options;
        self.attributes
            .prefetch_vectors(&self.batch, attribute, dimension);
        self.vectors.clear();
        self.attributes.get_vector_attrs_by_idx_batch_into(
            &self.batch,
            attribute,
            dimension,
            &mut self.vectors,
        );
        self.scored.clear();
        self.floats.clear();
        self.norms.clear();
        for (&id, &vector) in self.batch.iter().zip(&self.vectors) {
            if let Some(vector) = vector {
                self.scored.push((id, vector));
                self.floats.push(&vector[..dimension]);
                self.norms.push(vector.squared_norm());
            }
        }
        self.distances.clear();
        self.distances.resize(self.scored.len(), 0.0);
        self.kernel.many(
            self.query,
            self.query_norm,
            &self.floats,
            &self.norms,
            &mut self.distances,
        );
        for (&(id, vector), &distance) in self.scored.iter().zip(&self.distances) {
            beam.insert(Candidate::new(distance, id, vector));
        }
    }
}

thread_local! {
    /// Each thread's visited stamps, kept between its searches.
    static VISITED: RefCell<Visited> = RefCell::new(Visited::default());
}

/// Ids a page of stamps covers.
const PAGE: usize = 4096;

/// The ids one graph's search has met: visited stamps (#4030, Design "Prefetch").
///
/// Each id below 2³² has a stamp, in pages of 4,096 made when an id of theirs is first met, and a
/// search marks the ids it meets with its own stamp: starting a search clears nothing. Ids from
/// 2³² on go in a set the search clears. Kept per thread, so a search allocates only for ids no
/// earlier search of its thread met. Read only for membership: no hasher's order reaches a row.
#[derive(Default)]
struct Visited {
    stamp: u16,
    pages: Vec<Option<Box<[u16; PAGE]>>>,
    far: FxHashSet<u64>,
}

impl Visited {
    /// Starts a search: no id is met.
    fn begin(&mut self) {
        self.far.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            // The stamps wrapped: an old stamp could equal a new search's.
            for page in self.pages.iter_mut().flatten() {
                page.fill(0);
            }
            self.stamp = 1;
        }
    }

    /// Where `id`'s stamp is: its page and its place there. `None` from 2³² on.
    fn slot(id: u64) -> Option<(usize, usize)> {
        let id = u32::try_from(id).ok()? as usize;
        Some((id / PAGE, id % PAGE))
    }

    fn contains(
        &self,
        id: u64,
    ) -> bool {
        let Some((page, at)) = Self::slot(id) else {
            return self.far.contains(&id);
        };
        self.pages
            .get(page)
            .and_then(Option::as_ref)
            .is_some_and(|page| page[at] == self.stamp)
    }

    /// Marks `id` met. Whether this search had not met it yet.
    fn insert(
        &mut self,
        id: u64,
    ) -> bool {
        let Some((page, at)) = Self::slot(id) else {
            return self.far.insert(id);
        };
        if page >= self.pages.len() {
            self.pages.resize_with(page + 1, || None);
        }
        let page = self.pages[page].get_or_insert_with(|| Box::new([0; PAGE]));
        let new = page[at] != self.stamp;
        page[at] = self.stamp;
        new
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::thread;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rustc_hash::FxHashMap;

    use super::*;
    use crate::runtime::value::Value;

    const ATTRIBUTE: u16 = 3;
    const PAST_U32: u64 = 1 << 32;

    /// A version: its graphs, newest first, and the vectors of its attribute store.
    struct Version {
        graphs: Vec<VectorSearchGraph>,
        vectors: BTreeMap<u64, Vec<f32>>,
        store: AttributeStore,
    }

    impl Version {
        fn new(
            graphs: Vec<VectorSearchGraph>,
            vectors: BTreeMap<u64, Vec<f32>>,
        ) -> Self {
            let attributes: FxHashMap<u64, Vec<(u16, Value)>> = vectors
                .iter()
                .map(|(&id, vector)| {
                    let value = Value::VecF32(SharedVector::new(vector));
                    (id, vec![(ATTRIBUTE, value)])
                })
                .collect();
            let mut store = AttributeStore::new();
            store.insert_attrs(&attributes).unwrap();
            Self {
                graphs,
                vectors,
                store,
            }
        }

        fn search(
            &self,
            metric: Metric,
            ef_runtime: usize,
            query: &[f32],
            k: usize,
        ) -> Vec<(u64, f64)> {
            let graphs: Vec<&VectorSearchGraph> = self.graphs.iter().collect();
            let options = SearchOptions {
                metric,
                dimension: query.len(),
                attribute: ATTRIBUTE,
                ef_runtime,
            };
            search(&graphs, &self.store, options, query, k)
        }

        /// Whether `id` is live in graph `g`: a record there, and no newer graph has an entry.
        fn live_in(
            &self,
            g: usize,
            id: u64,
        ) -> bool {
            self.graphs[g].entry(id) == Some(Entry::Record)
                && self.graphs[..g]
                    .iter()
                    .all(|newer| newer.entry(id).is_none())
        }

        /// The ids whose newest entry is a record (#4030's `held`).
        fn held(&self) -> BTreeSet<u64> {
            let ids = self
                .graphs
                .iter()
                .flat_map(|g| g.record_ids().chain(g.tombstone_ids()));
            ids.filter(|&id| {
                let newest = self.graphs.iter().find_map(|g| g.entry(id));
                newest == Some(Entry::Record)
            })
            .collect()
        }

        /// The held ids a search finds when nothing limits its list: in each graph, everything
        /// live reached from the entry point through live records, passing one dead record at a
        /// time (Constraint 15's first case is what this leaves out).
        fn reachable(&self) -> BTreeSet<u64> {
            let mut found = BTreeSet::new();
            for (g, graph) in self.graphs.iter().enumerate() {
                let links = |id: u64| -> Vec<u64> {
                    graph.links(id).map_or_default(|l| l.iter().collect())
                };
                // The live ids `id` gives, met as a link: itself, or a dead one's live links.
                let gives = |id: u64| -> Vec<u64> {
                    if self.live_in(g, id) {
                        vec![id]
                    } else {
                        links(id)
                            .into_iter()
                            .filter(|&z| self.live_in(g, z))
                            .collect()
                    }
                };
                let mut todo: Vec<u64> = graph.entry_point().map_or_default(gives);
                while let Some(id) = todo.pop() {
                    if found.insert(id) {
                        todo.extend(links(id).into_iter().flat_map(gives));
                    }
                }
            }
            found
        }

        /// The first `k` of `ids` by `vec_distance::distance`, in `rowBefore` order.
        fn exact(
            &self,
            ids: &BTreeSet<u64>,
            metric: Metric,
            query: &[f32],
            k: usize,
        ) -> Vec<(u64, f64)> {
            let mut rows: Vec<(u64, f64)> = ids
                .iter()
                .map(|&id| (id, self.score(metric, query, id)))
                .collect();
            rows.sort_by(|a, b| row_order((a.1, a.0), (b.1, b.0)));
            rows.truncate(k);
            rows
        }

        fn score(
            &self,
            metric: Metric,
            query: &[f32],
            id: u64,
        ) -> f64 {
            vec_distance::distance(Some(metric_name(metric)), query, &self.vectors[&id]).unwrap()
        }

        /// L2's checks of `rows`: at most `k`, each a held id once, its score `vec_distance`'s
        /// bit for bit, in `rowBefore` order.
        fn check_sound(
            &self,
            rows: &[(u64, f64)],
            metric: Metric,
            query: &[f32],
            k: usize,
        ) {
            let held = self.held();
            assert!(rows.len() <= k);
            let ids: BTreeSet<u64> = rows.iter().map(|row| row.0).collect();
            assert_eq!(ids.len(), rows.len(), "an id returned twice: {rows:?}");
            for &(id, score) in rows {
                assert!(held.contains(&id), "{id} is not held");
                assert_eq!(score.to_bits(), self.score(metric, query, id).to_bits());
            }
            for pair in rows.windows(2) {
                let order = row_order((pair[0].1, pair[0].0), (pair[1].1, pair[1].0));
                assert_eq!(order, Ordering::Less, "out of order: {rows:?}");
            }
        }
    }

    /// Small integers: every sum the kernels and `vec_distance` make of them is exact, so both
    /// order euclidean and ip candidates alike, and equal distances are common.
    fn integer_vector(
        rng: &mut StdRng,
        dimension: usize,
    ) -> Vec<f32> {
        (0..dimension)
            .map(|_| f32::from(rng.random_range(-6i16..=6)))
            .collect()
    }

    fn float_vector(
        rng: &mut StdRng,
        dimension: usize,
    ) -> Vec<f32> {
        (0..dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect()
    }

    /// A graph of M 16 over `ids`: each links to the ids before and after it, so every record is
    /// reachable from the first (the entry point), and to its `nearest` nearest.
    fn connected_graph(
        ids: &[u64],
        vectors: &BTreeMap<u64, Vec<f32>>,
        nearest: usize,
    ) -> VectorSearchGraph {
        let squared = |a: u64, b: u64| -> f32 {
            vectors[&a]
                .iter()
                .zip(&vectors[&b])
                .map(|(x, y)| (x - y) * (x - y))
                .sum()
        };
        let mut graph = VectorSearchGraph::new(16);
        for (i, &id) in ids.iter().enumerate() {
            let mut links: Vec<u64> = [i.wrapping_sub(1), i + 1]
                .iter()
                .filter_map(|&j| ids.get(j).copied())
                .collect();
            let mut others: Vec<u64> = ids
                .iter()
                .copied()
                .filter(|&o| o != id && !links.contains(&o))
                .collect();
            others.sort_by(|&a, &b| squared(id, a).total_cmp(&squared(id, b)).then(a.cmp(&b)));
            links.extend(others.into_iter().take(nearest));
            graph.insert_record(id, &links);
        }
        if let Some(&first) = ids.first() {
            graph.set_entry_point(first);
        }
        graph
    }

    /// Main over 400 ids, then three newer graphs, each rewriting held ids with new vectors,
    /// inserting new ids and deleting held ones, some of them its own records. The first newer
    /// graph also deletes every id that links to one of main's live ids and every id that links to
    /// those, so that id is behind two dead in a row (Constraint 15's first case). Every vector
    /// stays in the store, the deleted ones' too, so only the dead rule keeps them out.
    fn version_with_deletes(
        seed: u64,
        dimension: usize,
        vector: fn(&mut StdRng, usize) -> Vec<f32>,
    ) -> Version {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut vectors: BTreeMap<u64, Vec<f32>> = (0..400)
            .map(|id| (id, vector(&mut rng, dimension)))
            .collect();
        let main_ids: Vec<u64> = (0..400).collect();
        let main = connected_graph(&main_ids, &vectors, 2);
        // The ids of main that link to one of `targets`.
        let into = |targets: &BTreeSet<u64>| -> BTreeSet<u64> {
            let links_in = |id: &&u64| {
                main.links(**id)
                    .is_some_and(|l| l.iter().any(|t| targets.contains(&t)))
            };
            main_ids.iter().filter(links_in).copied().collect()
        };
        // Not the entry point, nor behind it: main's search starts live.
        let hidden = (1..400)
            .map(|id| BTreeSet::from([id]))
            .find(|t| !into(t).contains(&0) && !into(&into(t)).contains(&0))
            .unwrap();
        let mut graphs = vec![main.clone()];
        let mut next_id = 400;
        for _ in 0..3 {
            let older = Version::new(graphs.iter().rev().cloned().collect(), BTreeMap::new());
            let held: Vec<u64> = older.held().difference(&hidden).copied().collect();
            let mut ids: BTreeSet<u64> = (0..12)
                .map(|_| held[rng.random_range(0..held.len())])
                .collect();
            ids.extend(next_id..next_id + 40);
            next_id += 40;
            for &id in &ids {
                vectors.insert(id, vector(&mut rng, dimension));
            }
            let ids: Vec<u64> = ids.into_iter().collect();
            let mut graph = connected_graph(&ids, &vectors, 2);
            for _ in 0..12 {
                graph.insert_tombstone(held[rng.random_range(0..held.len())]);
            }
            for _ in 0..4 {
                graph.insert_tombstone(ids[rng.random_range(1..ids.len())]);
            }
            if graphs.len() == 1 {
                let first = into(&hidden);
                for &id in first.union(&into(&first)).filter(|id| !hidden.contains(id)) {
                    graph.insert_tombstone(id);
                }
            }
            graphs.push(graph);
        }
        graphs.reverse();
        Version::new(graphs, vectors)
    }

    /// Constraints 15 and 16 against exact search, with deletes and rewrites over four graphs:
    /// the rows are min(k, n′), n′ the held ids less those only two dead in a row lead to; and
    /// with a list that never drops a candidate, the rows are exact search's over those ids.
    #[test]
    fn rows_are_exact_search_but_for_constraint_15s_misses() {
        for (seed, metric) in [
            (1, Metric::Euclidean),
            (2, Metric::Ip),
            (3, Metric::Euclidean),
        ] {
            let version = version_with_deletes(seed, 8, integer_vector);
            let reachable = version.reachable();
            // The id hidden behind two dead in a row, at least: the comparison covers a miss.
            assert!(reachable.len() < version.held().len());
            let mut rng = StdRng::seed_from_u64(seed + 100);
            for _ in 0..30 {
                let query = integer_vector(&mut rng, 8);
                for k in [1, 10, 50, 1_000] {
                    for ef in [1, 10, 64, 1_000] {
                        let rows = version.search(metric, ef, &query, k);
                        version.check_sound(&rows, metric, &query, k);
                        assert_eq!(rows.len(), k.min(reachable.len()), "k {k}, ef {ef}");
                        if ef == 1_000 {
                            assert_eq!(rows, version.exact(&reachable, metric, &query, k));
                        }
                    }
                }
            }
        }
    }

    /// Constraint 16 over several graphs: with unique vectors and no deletes or rewrites, the rows
    /// are exactly min(k, n); and the greedy search finds the true nearest (recall@10 over 0.95).
    #[test]
    fn with_no_deletes_the_rows_are_min_k_n() {
        let mut rng = StdRng::seed_from_u64(7);
        let vectors: BTreeMap<u64, Vec<f32>> = (0..1_500)
            .map(|id| (id, float_vector(&mut rng, 16)))
            .collect();
        let parts: [&[u64]; 4] = [
            &[1_000, 1_001],
            &(1_002..1_100).collect::<Vec<_>>(),
            &(1_100..1_500).collect::<Vec<_>>(),
            &(0..1_000).collect::<Vec<_>>(),
        ];
        let graphs = parts
            .iter()
            .map(|ids| connected_graph(ids, &vectors, 20))
            .collect();
        let version = Version::new(graphs, vectors);
        let all = version.held();
        assert_eq!(all.len(), 1_500);
        for metric in [Metric::Euclidean, Metric::Cosine, Metric::Ip] {
            let (mut hits, mut total) = (0, 0);
            for _ in 0..40 {
                let query = float_vector(&mut rng, 16);
                for (k, ef) in [(1, 10), (10, 10), (10, 40), (1_500, 10), (2_000, 10)] {
                    let rows = version.search(metric, ef, &query, k);
                    version.check_sound(&rows, metric, &query, k);
                    assert_eq!(rows.len(), k.min(1_500));
                    if (k, ef) == (10, 40) {
                        let exact = version.exact(&all, metric, &query, k);
                        hits += rows
                            .iter()
                            .filter(|row| exact.iter().any(|e| e.0 == row.0))
                            .count();
                        total += k;
                    }
                }
            }
            assert!(
                hits * 100 > total * 95,
                "{metric:?}: recall {hits} of {total}"
            );
        }
    }

    /// Ids 0..n on a line at [id, 0], each linked to its neighbours: main, entry point 0.
    fn line_of(n: u64) -> (VectorSearchGraph, BTreeMap<u64, Vec<f32>>) {
        let vectors = (0..n).map(|id| (id, vec![id as f32, 0.0])).collect();
        let mut graph = VectorSearchGraph::new(16);
        for id in 0..n {
            let links: Vec<u64> = [id.wrapping_sub(1), id + 1]
                .into_iter()
                .filter(|&o| o < n)
                .collect();
            graph.insert_record(id, &links);
        }
        graph.set_entry_point(0);
        (graph, vectors)
    }

    fn ids_of(rows: &[(u64, f64)]) -> Vec<u64> {
        rows.iter().map(|row| row.0).collect()
    }

    /// The ids found from [3, 0] in `graphs`, newest first, k 10, ef 10.
    fn line_rows(
        graphs: Vec<VectorSearchGraph>,
        vectors: &BTreeMap<u64, Vec<f32>>,
    ) -> Vec<u64> {
        let version = Version::new(graphs, vectors.clone());
        let rows = version.search(Metric::Euclidean, 10, &[3.0, 0.0], 10);
        version.check_sound(&rows, Metric::Euclidean, &[3.0, 0.0], 10);
        ids_of(&rows)
    }

    /// A tombstone in the same graph: 3 is not returned, and 4 and 5, past it, are.
    #[test]
    fn a_tombstone_in_the_same_graph_is_passed_not_returned() {
        let (mut main, vectors) = line_of(6);
        main.insert_tombstone(3);
        assert_eq!(line_rows(vec![main], &vectors), [2, 4, 1, 5, 0]);
    }

    /// A newer record: 3 comes back once, from the newer graph, and main's 3 is passed to 4.
    #[test]
    fn a_newer_record_hides_an_older_one() {
        let (main, vectors) = line_of(6);
        let mut newer = VectorSearchGraph::new(16);
        newer.insert_record(3, &[]);
        newer.set_entry_point(3);
        assert_eq!(line_rows(vec![newer, main], &vectors), [3, 2, 4, 1, 5, 0]);
    }

    /// A newer tombstone, with no record there: 3 is not returned, and main's 3 is passed to 4.
    #[test]
    fn a_newer_tombstone_hides_an_older_record() {
        let (main, vectors) = line_of(6);
        let mut newer = VectorSearchGraph::new(16);
        newer.insert_tombstone(3);
        assert_eq!(line_rows(vec![newer, main], &vectors), [2, 4, 1, 5, 0]);
    }

    /// One hop, no deeper: past one dead record the search goes on, past two in a row it stops,
    /// whichever rule makes them dead; a dead entry point is passed like any other.
    #[test]
    fn a_dead_candidate_is_passed_one_hop_no_deeper() {
        let (main, vectors) = line_of(6);
        let mut two = main.clone();
        two.insert_tombstone(2);
        let mut newer = VectorSearchGraph::new(16);
        newer.insert_tombstone(3);
        assert_eq!(line_rows(vec![newer, two], &vectors), [1, 0]);
        let mut one = main.clone();
        one.insert_tombstone(2);
        assert_eq!(line_rows(vec![one], &vectors), [3, 4, 1, 5, 0]);
        let mut dead_entry = main;
        dead_entry.insert_tombstone(0);
        assert_eq!(
            line_rows(vec![dead_entry.clone()], &vectors),
            [3, 2, 4, 1, 5]
        );
        dead_entry.insert_tombstone(1);
        assert_eq!(line_rows(vec![dead_entry], &vectors), Vec::<u64>::new());
    }

    /// The heaps stand for a list in `row_order` on (kernel distance, id), cut to its width, that
    /// expands its closest candidate not expanded yet (Lean's `insertBeam` and `nextOf`). On
    /// distances with many ties, ±0, ±∞, subnormals and NaN, both expand the same ids in the same
    /// order and keep the same ones; a candidate that has left `kept` is never expanded.
    #[test]
    fn the_heaps_expand_as_a_sorted_list_does() {
        let distances = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let distances = [&distances[..], &[f32::from_bits(1), -f32::from_bits(1)]].concat();
        let vector = SharedVector::new(&[0.0]);
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..4_000 {
            let width = rng.random_range(1..8);
            let mut beam = Beam::new(width);
            // (distance, id, expanded), in row_order.
            let mut list: Vec<(f32, u64, bool)> = Vec::new();
            // 40 distinct ids, not in the order they come.
            let mut ids = (0..40).map(|i| i * 7 % 40);
            loop {
                for id in ids.by_ref().take(rng.random_range(0..6)) {
                    let distance = distances[rng.random_range(0..distances.len())];
                    beam.insert(Candidate::new(distance, id, &vector));
                    let at = list.partition_point(|c| {
                        row_order((f64::from(c.0), c.1), (f64::from(distance), id)).is_lt()
                    });
                    list.insert(at, (distance, id, false));
                    list.truncate(width);
                }
                let expanded = list.iter_mut().find(|c| !c.2).map(|c| {
                    c.2 = true;
                    c.1
                });
                assert_eq!(beam.expand_next(), expanded);
                if expanded.is_none() {
                    break;
                }
            }
            let mut kept: Vec<Candidate> = beam.kept.into_iter().map(|kept| kept.0).collect();
            kept.sort_by(Candidate::order);
            let kept: Vec<u64> = kept.iter().map(|c| c.id).collect();
            assert_eq!(kept, list.iter().map(|c| c.1).collect::<Vec<_>>());
        }
    }

    /// Constraint 18: the same graphs and query give the same rows, bit for bit, on any number of
    /// threads at once.
    #[test]
    fn the_rows_are_the_same_on_any_number_of_threads() {
        let version = version_with_deletes(11, 24, float_vector);
        let mut rng = StdRng::seed_from_u64(12);
        let queries: Vec<Vec<f32>> = (0..40).map(|_| float_vector(&mut rng, 24)).collect();
        let run = || -> Vec<Vec<(u64, u64)>> {
            [Metric::Euclidean, Metric::Cosine, Metric::Ip]
                .into_iter()
                .flat_map(|metric| queries.iter().map(move |query| (metric, query)))
                .map(|(metric, query)| {
                    let rows = version.search(metric, 10, query, 10);
                    rows.into_iter()
                        .map(|(id, score)| (id, score.to_bits()))
                        .collect()
                })
                .collect()
        };
        let expected = run();
        for threads in [1, 2, 4, 8] {
            thread::scope(|scope| {
                let runs: Vec<_> = (0..threads).map(|_| scope.spawn(run)).collect();
                for handle in runs {
                    assert_eq!(handle.join().unwrap(), expected, "{threads} threads");
                }
            });
        }
    }

    /// The rows' order, Lean's `rowBefore`: a NaN last, −0.0 equal to +0.0, then by id.
    #[test]
    fn rows_are_ordered_as_row_before() {
        let mut rows = [
            (f64::NAN, 1),
            (0.0, 3),
            (-0.0, 5),
            (1.0, 0),
            (f64::NAN, 0),
            (-1.0, 9),
        ];
        rows.sort_by(|&a, &b| row_order(a, b));
        let order: Vec<u64> = rows.iter().map(|row| row.1).collect();
        assert_eq!(order, [9, 3, 5, 0, 0, 1]);
    }

    /// A thread's stamps wrap after 65,535 searches. The first search after it meets every id:
    /// those that carry the stamp it reuses (0..6), and those never stamped (6..12).
    #[test]
    fn the_stamps_wrap_without_hiding_an_id() {
        thread::spawn(|| {
            let (short, _) = line_of(6);
            let (long, mut vectors) = line_of(12);
            let mut other = VectorSearchGraph::new(16);
            other.insert_record(100, &[]);
            other.set_entry_point(100);
            vectors.insert(100, vec![9.0, 9.0]);
            assert_eq!(line_rows(vec![short], &vectors).len(), 6);
            let long = Version::new(vec![long], vectors.clone());
            let other = Version::new(vec![other], vectors);
            for _ in 1..u16::MAX {
                other.search(Metric::Euclidean, 10, &[0.0, 0.0], 1);
            }
            let rows = long.search(Metric::Euclidean, 20, &[0.0, 0.0], 20);
            assert_eq!(rows.len(), 12);
        })
        .join()
        .unwrap();
    }

    /// Ids past 2³² (the graph's 8-byte links, the stamps' set) are met, scored and returned.
    #[test]
    fn ids_past_u32_are_searched() {
        let (_, line_vectors) = line_of(6);
        let vectors: BTreeMap<u64, Vec<f32>> = line_vectors
            .into_iter()
            .map(|(id, v)| (PAST_U32 + id, v))
            .collect();
        let ids: Vec<u64> = vectors.keys().copied().collect();
        let version = Version::new(vec![connected_graph(&ids, &vectors, 2)], vectors);
        let rows = version.search(Metric::Euclidean, 10, &[3.0, 0.0], 10);
        version.check_sound(&rows, Metric::Euclidean, &[3.0, 0.0], 10);
        assert_eq!(ids_of(&rows), [3, 2, 4, 1, 5, 0].map(|id| PAST_U32 + id));
    }

    /// The set of ids past 2³² starts empty in each graph: P + 1, met dead in the newer graph, is
    /// met again in main and passed to P + 3.
    #[test]
    fn ids_past_u32_are_met_afresh_in_each_graph() {
        let p = PAST_U32;
        let vectors = (0..4).map(|i| (p + i, vec![i as f32, 0.0])).collect();
        let mut newer = VectorSearchGraph::new(16);
        newer.insert_record(p, &[p + 1]);
        newer.insert_tombstone(p + 1);
        newer.set_entry_point(p);
        let mut main = VectorSearchGraph::new(16);
        main.insert_record(p + 2, &[p + 1]);
        main.insert_record(p + 1, &[p + 3]);
        main.insert_record(p + 3, &[]);
        main.set_entry_point(p + 2);
        let version = Version::new(vec![newer, main], vectors);
        let rows = version.search(Metric::Euclidean, 10, &[0.0, 0.0], 10);
        version.check_sound(&rows, Metric::Euclidean, &[0.0, 0.0], 10);
        assert_eq!(ids_of(&rows), [p, p + 2, p + 3]);
    }

    /// efRuntime and k come from the query: a huge one sizes no allocation, and k 0 finds nothing.
    #[test]
    fn any_ef_runtime_and_k_are_searched() {
        let (main, vectors) = line_of(6);
        let version = Version::new(vec![main], vectors);
        for (ef, k, n) in [(usize::MAX >> 1, 10, 6), (10, usize::MAX, 6), (10, 0, 0)] {
            assert_eq!(
                version.search(Metric::Euclidean, ef, &[3.0, 0.0], k).len(),
                n
            );
        }
    }

    /// A record with no vector of the index's dimension (L1 rules it out) is skipped: not scored,
    /// not expanded, and no panic. Here 3 has none and 4 has three floats, so 4 and 5 are cut off.
    #[test]
    fn a_record_without_a_vector_is_skipped() {
        let (main, mut vectors) = line_of(6);
        vectors.remove(&3);
        vectors.insert(4, vec![4.0, 0.0, 0.0]);
        assert_eq!(line_rows(vec![main], &vectors), [2, 1, 0]);
    }
}
