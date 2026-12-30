//! Insert rounds: the merge's insert step and the CREATE build (#4030, Design "The merge" step 2,
//! "The build pool"; #4317).
//!
//! Both put many records into main' at once, in rounds. A round's ids search main' as it stood when
//! the round started, on the build pool, [`TASK_ITEMS`] to a task ([`fan_out`]), and each task
//! returns its ids' links. The task that finishes last links them in, alone and in the insert order
//! ([`GraphWriter::insert_round`]), and starts the next round. So the lists depend on neither the
//! number of threads nor the order the tasks finish in (Constraint 18).
//!
//! [`TASK_ITEMS`]: super::super::online_build::TASK_ITEMS
//!
//! **A round** takes at most 2% of the records main' holds when it starts, and at least one id. Its
//! ids cannot find each other in the search, so it stays small beside the graph they search.
//!
//! **The insert order.** The ids go in sorted by a mix of their bits ([`order_key`]), which depends
//! on nothing but the set of ids. Ids that came in together are often alike, and a round of them
//! could not link them to each other: the order spreads them over the rounds. In a spike for #4030,
//! a build in id order lost .02 to .07 recall at efRuntime 10 on SIFT, whose ids come image by
//! image.
//!
//! **A merge** seeds each of P's records with its links in P: they join the candidates of its
//! prune, if they go in by the end of its round. So P's own neighbours, which a round's search
//! cannot see, can stay linked.

use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use roaring::RoaringTreemap;

use super::error::WriteError;
use super::insert::GraphWriter;
use super::linker::{Linker, List, WriteOptions};
use super::search_graph::{Links, VectorSearchGraph};
use crate::graph::attribute_store::AttributeStore;
use crate::index::falkordb::online_build::{Spawn, fan_out};

/// What runs once every id is in: main', and its writer, for the merge's next steps (#4318). Or, as
/// soon as the rounds cannot go on, why.
///
/// It runs on the thread of the task that ends the last round, or at once on the caller's when no
/// id goes in. A task that panics stops the rounds: `done` is dropped, never run.
pub type Done = Box<dyn FnOnce(Result<GraphWriter, WriteError>) + Send>;

/// A round takes at most this percent of the records of main'.
const ROUND_PERCENT: u64 = 2;

/// L_build for main, the merge and the CREATE build: max(efConstruction / 2, R).
pub const fn main_l_build(
    m: usize,
    ef_construction: usize,
) -> usize {
    let pruned = m.saturating_mul(2);
    if ef_construction / 2 > pruned {
        ef_construction / 2
    } else {
        pruned
    }
}

/// The CREATE build: main from `ids`, a snapshot's, whose vectors are `attributes`. An id with no
/// valid vector there is left out. `options.l_build` is [`main_l_build`]'s. `done` gets main.
pub fn build(
    options: WriteOptions,
    ids: &RoaringTreemap,
    attributes: AttributeStore,
    spawn: Spawn,
    done: Done,
) {
    let empty = VectorSearchGraph::new(options.m as u64);
    let main = match GraphWriter::over_main(empty, options, &[]) {
        Ok(main) => main,
        Err(error) => {
            done(Err(error));
            return;
        }
    };
    let mut with_vector: Vec<u64> = ids.iter().collect();
    options.retain_valid_vectors(&attributes, &mut with_vector);
    let insert_order = insert_order(with_vector);
    run_rounds(main, insert_order, None, attributes, spawn, done);
}

impl GraphWriter {
    /// The merge's insert step: P's live records go into this writer's graph, main' after the
    /// delete step, which holds none of P's ids, opened with the graphs newer than P. `attributes`
    /// are the vectors of the version the merge reads: each of P's live records that no newer graph
    /// decides has its vector there (L1). `done` gets main'.
    ///
    /// A record a newer graph decides may have no vector here, or another one: it goes in first, as
    /// it is, with its links in P to its live records ([`Self::insert_as_is`]), which all go in.
    pub fn insert_pending(
        mut self,
        pending: VectorSearchGraph,
        attributes: AttributeStore,
        spawn: Spawn,
        done: Done,
    ) {
        match self.insert_decided(&pending) {
            Ok(undecided) => {
                let insert_order = insert_order(undecided.iter().collect());
                run_rounds(self, insert_order, Some(pending), attributes, spawn, done);
            }
            Err(error) => done(Err(error)),
        }
    }

    /// The first part of [`Self::insert_pending`]: P's live records that a newer graph decides go
    /// in as they are. Gives P's other live records.
    fn insert_decided(
        &mut self,
        pending: &VectorSearchGraph,
    ) -> Result<RoaringTreemap, WriteError> {
        let mut live = pending.record_set();
        live -= pending.tombstones();
        let mut decided = RoaringTreemap::new();
        for graph in self.newer() {
            decided |= graph.record_set();
            decided |= graph.tombstones();
        }
        decided &= &live;
        for id in &decided {
            if self.graph().entry(id).is_some() {
                return Err(WriteError::AlreadyIn(id));
            }
            let links = pending.links(id).into_iter().flat_map(Links::iter);
            let links: Vec<u64> = links.filter(|&link| live.contains(link)).collect();
            self.insert_as_is(id, &links)?;
        }
        live -= &decided;
        Ok(live)
    }
}

/// How many vectors [`WriteOptions::retain_valid_vectors`] reads at once, into one buffer.
const VECTOR_READ_BATCH: usize = 256;

impl WriteOptions {
    /// Keeps the ids whose vector in `attributes` is valid: of the index's dimension, with every
    /// element finite (#4030's reference). An index of dimension 0 keeps none, an empty vector
    /// included.
    fn retain_valid_vectors(
        self,
        attributes: &AttributeStore,
        ids: &mut Vec<u64>,
    ) {
        let Self {
            attribute,
            dimension,
            ..
        } = self;
        if dimension == 0 {
            ids.clear();
            return;
        }
        let mut vectors = Vec::with_capacity(VECTOR_READ_BATCH);
        let mut kept = 0;
        for first in (0..ids.len()).step_by(VECTOR_READ_BATCH) {
            let batch = first..ids.len().min(first + VECTOR_READ_BATCH);
            attributes.prefetch_vectors(&ids[batch.clone()], attribute, dimension);
            vectors.clear();
            attributes.get_vector_attrs_by_idx_batch_into(
                &ids[batch.clone()],
                attribute,
                dimension,
                &mut vectors,
            );
            for (at, vector) in batch.zip(vectors.iter().copied()) {
                let elements = vector.and_then(|vector| vector.get(..dimension));
                if elements.is_some_and(|elements| elements.iter().all(|x| x.is_finite())) {
                    ids[kept] = ids[at];
                    kept += 1;
                }
            }
        }
        ids.truncate(kept);
    }
}

/// `ids`, a set's, in the order they go in: sorted by [`order_key`].
fn insert_order(mut ids: Vec<u64>) -> Vec<u64> {
    ids.sort_unstable_by_key(|&id| order_key(id));
    // The order lives through every round: no room past its ids.
    ids.shrink_to_fit();
    ids
}

/// The position of `id` in `insert_order`, [`insert_order`]'s, if it is there.
fn position_in_order(
    insert_order: &[u64],
    id: u64,
) -> Option<usize> {
    insert_order
        .binary_search_by_key(&order_key(id), |&id| order_key(id))
        .ok()
}

/// A bijection of the ids, which orders them.
const fn order_key(id: u64) -> u64 {
    // splitmix64's finalizer: an addition, xor-shifts and odd multipliers, each a bijection.
    let mut x = id.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The rounds' state. It moves from round to round: a round's tasks share it, and the task that
/// ends the round holds it alone, as [`fan_out`] frees the tasks' work before that task runs on.
struct Run {
    /// main'.
    main: GraphWriter,
    /// The ids, in the order they go in.
    insert_order: Vec<u64>,
    /// The merge's P: a link in P seeds an id's prune if it names an id that goes in by the end of
    /// its round.
    pending: Option<VectorSearchGraph>,
    attributes: AttributeStore,
    spawn: Spawn,
}

/// Runs the rounds over `insert_order`, [`insert_order`]'s.
fn run_rounds(
    main: GraphWriter,
    insert_order: Vec<u64>,
    pending: Option<VectorSearchGraph>,
    attributes: AttributeStore,
    spawn: Spawn,
    done: Done,
) {
    let mut ids = insert_order.iter().copied();
    if let Some(id) = ids.find(|&id| main.graph().entry(id).is_some()) {
        done(Err(WriteError::AlreadyIn(id)));
        return;
    }
    let run = Run {
        main,
        insert_order,
        pending,
        attributes,
        spawn,
    };
    run_round(run, 0, done);
}

/// Runs the round that starts at position `first` of the insert order, or `done` once there is
/// none.
fn run_round(
    run: Run,
    first: usize,
    done: Done,
) {
    let ids_left = run.insert_order.len() - first;
    if ids_left == 0 {
        let Run {
            main,
            insert_order,
            pending,
            ..
        } = run;
        // The order and P are freed before `done` runs.
        drop((insert_order, pending));
        done(Ok(main));
        return;
    }
    let most = (run.main.graph().record_count() * ROUND_PERCENT / 100).max(1);
    let size = usize::try_from(most).map_or(ids_left, |most| most.min(ids_left));
    let round = first..first + size;
    let spawn = Arc::clone(&run.spawn);
    let run = Arc::new(run);
    let (task_run, task_round) = (Arc::clone(&run), round.clone());
    // A task returns the links of its ids, in their order.
    let choose = move |range: Range<usize>| {
        let mut linker = Linker::new(&task_run.attributes, task_run.main.options());
        let first = task_round.start + range.start;
        let ids = task_run.insert_order.iter().skip(first).take(range.len());
        let links = |&id| task_run.choose_links(&mut linker, id, task_round.end);
        ids.map(links).collect()
    };
    fan_out(&spawn, size, choose, move |links_per_task| {
        let inserted = Run::insert_round(run, round.start, links_per_task);
        match inserted {
            Ok(run) => run_round(run, round.end, done),
            Err(error) => done(Err(error)),
        }
    });
}

impl Run {
    /// Inserts the round that starts at position `first` of the insert order. The tasks chose its
    /// links: each task's, in task order, hold each id's, in the insert order. `run` is held by no
    /// task any more: [`fan_out`] frees their work first.
    fn insert_round(
        run: Arc<Self>,
        first: usize,
        links_per_task: Vec<Result<Vec<Vec<u64>>, WriteError>>,
    ) -> Result<Self, WriteError> {
        let mut run = Arc::into_inner(run).ok_or(WriteError::RoundHeld)?;
        let ids = run.insert_order.iter().skip(first);
        let records = ids.zip(links_per_task.into_iter().flatten_ok());
        let records = records.map(|(&id, links)| Ok((id, links?)));
        let records: Vec<(u64, Vec<u64>)> = records.collect::<Result<_, _>>()?;
        run.main.insert_round(&run.attributes, &records)?;
        Ok(run)
    }

    /// The links of `id`, one of a round that ends at position `round_end` of the insert order:
    /// from what its search of main' expands, and its seeds, pruned. A newer graph decides none of
    /// the order's ids: the search meets those it decides in main' dead, as the writer does.
    fn choose_links(
        &self,
        linker: &mut Linker,
        id: u64,
        round_end: usize,
    ) -> Result<Vec<u64>, WriteError> {
        // The build keeps only ids with a vector, and L1 gives P's.
        let vector = linker.vector(id).ok_or(WriteError::NoVector(id))?;
        let mut candidates = linker.expanded(self.main.graph(), self.main.newer(), vector);
        if let Some(pending) = &self.pending {
            let goes_in_by_round_end =
                |seed| position_in_order(&self.insert_order, seed).is_some_and(|at| at < round_end);
            let links = pending.links(id).into_iter().flat_map(Links::iter);
            let seeds: List = links
                .filter(|&seed| seed != id && goes_in_by_round_end(seed))
                .filter(|&seed| !candidates.iter().any(|c| c.id == seed))
                .collect();
            linker.add_candidates(vector, &seeds, &mut candidates);
        }
        Ok(linker.prune(id, candidates).into_vec())
    }
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use parking_lot::Mutex;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rustc_hash::FxHashMap;

    use super::super::error::TestResult;
    use super::super::search::{SearchOptions, search};
    use super::super::search_graph::Entry;
    use super::*;
    use crate::graph::shared_vector::SharedVector;
    use crate::graph::shared_vector::counting_allocator;
    use crate::index::falkordb::online_build::{TASK_ITEMS, test_spawn};
    use crate::runtime::value::Value;
    use crate::vector_kernels::Metric::{self, Euclidean, Ip};

    const ATTRIBUTE: u16 = 3;

    fn options(
        metric: Metric,
        dimension: usize,
        m: usize,
        ef_construction: usize,
    ) -> WriteOptions {
        WriteOptions {
            metric,
            dimension,
            attribute: ATTRIBUTE,
            m,
            l_build: main_l_build(m, ef_construction),
        }
    }

    type Vectors = Vec<(u64, Vec<f32>)>;

    /// `count` vectors from id `first` on: points of a subspace of half the dimensions, the same
    /// for every call with this `dimension`, plus a little noise, all moved by `at`.
    fn subspace(
        rng: &mut StdRng,
        first: u64,
        count: u64,
        dimension: usize,
        at: f32,
    ) -> Vectors {
        let mut basis_rng = StdRng::seed_from_u64(dimension as u64);
        let basis: Vec<Vec<f32>> = (0..dimension / 2)
            .map(|_| {
                (0..dimension)
                    .map(|_| basis_rng.random_range(-1.0..1.0))
                    .collect()
            })
            .collect();
        (first..first + count)
            .map(|id| {
                let weights: Vec<f32> = basis.iter().map(|_| rng.random_range(-1.0..1.0)).collect();
                let element = |i: usize| -> f32 {
                    let point: f32 = basis.iter().zip(&weights).map(|(b, w)| b[i] * w).sum();
                    at + point + rng.random_range(-0.05..0.05)
                };
                (id, (0..dimension).map(element).collect())
            })
            .collect()
    }

    fn store(vectors: &[(u64, Vec<f32>)]) -> AttributeStore {
        let rows: FxHashMap<u64, Vec<(u16, Value)>> = vectors
            .iter()
            .map(|(id, v)| (*id, vec![(ATTRIBUTE, Value::VecF32(SharedVector::new(v)))]))
            .collect();
        let mut store = AttributeStore::new();
        store.insert_attrs(&rows).unwrap();
        store
    }

    /// Starts the rounds from a task on `spawn`'s pool, as the build job does, and waits for main':
    /// rounds that never end, as a step that waits for its tasks on a pool of one thread, fail here.
    fn finish(
        spawn: Spawn,
        rounds: impl FnOnce(Spawn, Done) + Send + 'static,
    ) -> TestResult<GraphWriter> {
        let (sender, receiver) = channel();
        let pool = Arc::clone(&spawn);
        pool(Box::new(move || {
            rounds(spawn, Box::new(move |main| _ = sender.send(main)));
        }));
        Ok(receiver.recv_timeout(Duration::from_secs(120))??)
    }

    fn build_on(
        spawn: Spawn,
        options: WriteOptions,
        ids: &[u64],
        attributes: &AttributeStore,
    ) -> TestResult<GraphWriter> {
        let (ids, attributes) = (ids.iter().copied().collect(), attributes.clone());
        finish(spawn, move |spawn, done| {
            build(options, &ids, attributes, spawn, done);
        })
    }

    fn merge_on(
        spawn: Spawn,
        main: GraphWriter,
        pending: &VectorSearchGraph,
        attributes: &AttributeStore,
    ) -> TestResult<GraphWriter> {
        let (pending, attributes) = (pending.clone(), attributes.clone());
        finish(spawn, move |spawn, done| {
            main.insert_pending(pending, attributes, spawn, done);
        })
    }

    /// A pending graph written as W and the fold write it: L_build = R, one insert at a time.
    fn pending(
        options: WriteOptions,
        ids: &[u64],
        attributes: &AttributeStore,
    ) -> TestResult<VectorSearchGraph> {
        let options = WriteOptions {
            l_build: 2 * options.m,
            ..options
        };
        let mut writer = GraphWriter::new(VectorSearchGraph::new(options.m as u64), options, &[])?;
        for &id in ids {
            writer.insert(attributes, id)?;
        }
        Ok(writer.into_graph())
    }

    /// Every record's links, in order, and the entry point.
    fn lists(main: &GraphWriter) -> (Vec<(u64, Vec<u64>)>, Option<u64>) {
        let graph = main.graph();
        let lists = graph
            .record_ids()
            .map(|id| (id, graph.links(id).unwrap().iter().collect()));
        (lists.collect(), graph.entry_point())
    }

    /// L_build for main is max(efConstruction / 2, R).
    #[test]
    fn main_l_build_is_half_ef_construction_or_r() {
        assert_eq!(main_l_build(16, 200), 100);
        assert_eq!(main_l_build(16, 40), 32);
        assert_eq!(main_l_build(usize::MAX, 0), usize::MAX);
    }

    /// Constraint 18: a build, then a merge into it with several rounds, give the same lists in the
    /// same order on 1, 2 and 4 threads. The last rounds have 60 ids or more: 4 tasks at once. On
    /// one thread too, they end: no task waits for another.
    #[test]
    fn the_lists_do_not_depend_on_the_threads() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(18), 0, 3_500, 8, 0.0);
        let attributes = store(&vectors);
        let options = options(Euclidean, 8, 4, 20);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let mut pending = pending(options, &ids[3_000..], &attributes)?;
        (3_000..3_500)
            .step_by(7)
            .for_each(|id| pending.insert_tombstone(id));
        let run = |threads: usize| -> TestResult<_> {
            let main = build_on(test_spawn(threads), options, &ids[..3_000], &attributes)?;
            let built = lists(&main);
            let merged = merge_on(test_spawn(threads), main, &pending, &attributes)?;
            assert_eq!(merged.graph().record_count(), 3_500 - 72);
            Ok((built, lists(&merged)))
        };
        let one = run(1)?;
        assert_eq!(run(2)?, one, "2 threads");
        assert_eq!(run(4)?, one, "4 threads");
        Ok(())
    }

    /// A round takes max(1, ⌊2% of main'⌋) ids, in tasks of 16, and every id goes in once.
    #[test]
    fn a_round_takes_at_most_2_percent_of_main() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(2), 0, 3_000, 4, 0.0);
        let attributes = store(&vectors);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let tasks = Arc::new(AtomicUsize::new(0));
        let (counted, pool) = (Arc::clone(&tasks), test_spawn(2));
        let spawn: Spawn = Arc::new(move |task| {
            counted.fetch_add(1, Ordering::Relaxed);
            pool(task);
        });
        let main = build_on(spawn, options(Euclidean, 4, 2, 8), &ids, &attributes)?;
        assert!(
            ids.iter()
                .all(|&id| main.graph().entry(id) == Some(Entry::Record))
        );
        assert_eq!(main.graph().record_count(), 3_000);
        // One task starts the build, then each round's tasks.
        let (mut count, mut expected) = (0_u64, 1);
        while count < 3_000 {
            let size = (count / 50).max(1).min(3_000 - count);
            expected += size.div_ceil(TASK_ITEMS as u64);
            count += size;
        }
        assert_eq!(tasks.load(Ordering::Relaxed) as u64, expected);
        Ok(())
    }

    /// `clusters` clusters of `size` points, ids given cluster by cluster: centers anywhere in
    /// [-1, 1]^dimension, each point its center moved by up to `spread` per element. Then 200
    /// queries drawn the same way, ids after the points.
    fn clustered(
        rng: &mut StdRng,
        clusters: u64,
        size: u64,
        dimension: usize,
        spread: f32,
    ) -> (Vectors, Vectors) {
        let centers: Vec<Vec<f32>> = (0..clusters)
            .map(|_| {
                (0..dimension)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect()
            })
            .collect();
        let point = |rng: &mut StdRng, center: &[f32]| -> Vec<f32> {
            let moved = |c: &f32| c + rng.random_range(-spread..spread);
            center.iter().map(moved).collect()
        };
        let points = (0..clusters * size).map(|id| {
            let center = &centers[usize::try_from(id / size).unwrap()];
            (id, point(rng, center))
        });
        let points: Vectors = points.collect();
        let queries = (clusters * size..clusters * size + 200).map(|id| {
            let center = &centers[rng.random_range(0..centers.len())];
            (id, point(rng, center))
        });
        let queries = queries.collect();
        (points, queries)
    }

    /// The insert order is unrelated to the ids: a set whose ids go cluster by cluster, as records
    /// that came in together often do, recalls as well as the same set with its ids dealt to the
    /// clusters in turn. In id order, a round would hold whole clusters, whose ids cannot find each
    /// other in the search.
    #[test]
    fn ids_given_cluster_by_cluster_recall_as_well_as_dealt_ids() -> TestResult {
        let (clusters, size) = (150, 20);
        let (by_cluster, queries) =
            clustered(&mut StdRng::seed_from_u64(3), clusters, size, 16, 0.1);
        let dealt: Vectors = by_cluster
            .iter()
            .map(|(id, v)| (id % size * clusters + id / size, v.clone()))
            .collect();
        let options = options(Euclidean, 16, 8, 64);
        let recalls = |vectors: &Vectors| -> TestResult<_> {
            let attributes = store(vectors);
            let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
            let main = build_on(test_spawn(2), options, &ids, &attributes)?;
            let recall = |ef| recall(&main, vectors, &queries, &attributes, ef);
            Ok([recall(10)?, recall(40)?])
        };
        let (by_cluster, dealt) = (recalls(&by_cluster)?, recalls(&dealt)?);
        for at in 0..2 {
            assert!(
                by_cluster[at] >= dealt[at] - 0.03,
                "{by_cluster:?} {dealt:?}"
            );
        }
        Ok(())
    }

    /// A pending graph of 30, far from main's 2,000, goes in as one round: its ids cannot find each
    /// other in the search, so only their links in P, the seeds, can link them to each other.
    #[test]
    fn a_merge_keeps_the_links_an_id_has_in_p() -> TestResult {
        let mut rng = StdRng::seed_from_u64(4);
        let mut vectors = subspace(&mut rng, 0, 2_000, 8, 0.0);
        vectors.extend(subspace(&mut rng, 2_000, 30, 8, 10.0));
        let attributes = store(&vectors);
        let options = options(Euclidean, 8, 4, 20);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let main = build_on(test_spawn(2), options, &ids[..2_000], &attributes)?;
        let pending = pending(options, &ids[2_000..], &attributes)?;
        let merged = merge_on(test_spawn(2), main, &pending, &attributes)?;
        for id in 2_000..2_030 {
            let links: Vec<u64> = merged.graph().links(id).unwrap().iter().collect();
            assert!(links.iter().any(|&link| link >= 2_000), "{id}: {links:?}");
        }
        Ok(())
    }

    /// A newer graph updated a fifth of P's records and a ninth of main's since: their vectors now
    /// sit on P's other records, where a search that scored them would link them. P's go in as they
    /// are, with their links in P to the records that go in; no other id's links name them, and
    /// main's keep their lists.
    #[test]
    fn a_merge_passes_over_the_ids_a_newer_graph_decides() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(8), 0, 1_300, 8, 0.0);
        let options = options(Euclidean, 8, 4, 20);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let before = store(&vectors);
        let main = build_on(test_spawn(2), options, &ids[..1_000], &before)?;
        let mut pending = pending(options, &ids[1_000..], &before)?;
        (1_000..1_300)
            .step_by(7)
            .for_each(|id| pending.insert_tombstone(id));
        let mut newer = VectorSearchGraph::new(4);
        let decided: Vec<u64> = (0..1_000)
            .step_by(9)
            .chain((1_000..1_300).step_by(5))
            .collect();
        for &id in &decided {
            newer.insert_record(id, &[])?;
        }
        let mut moved = vectors.clone();
        for (at, &id) in decided.iter().enumerate() {
            moved[usize::try_from(id).unwrap()].1 = vectors[1_001 + 3 * at % 299].1.clone();
        }
        let main_lists = lists(&main).0;
        let main = GraphWriter::over_main(main.into_graph(), options, &[Arc::new(newer)])?;
        let merged = merge_on(test_spawn(2), main, &pending, &store(&moved))?;
        let graph = merged.graph();
        assert_eq!(graph.record_count(), 1_300 - 43);
        for (id, links) in lists(&merged).0 {
            if decided.contains(&id) {
                let live = |link: &u64| pending.entry(*link) == Some(Entry::Record);
                let held: Vec<u64> = if id < 1_000 {
                    main_lists[usize::try_from(id).unwrap()].1.clone()
                } else {
                    pending.links(id).unwrap().iter().filter(live).collect()
                };
                assert_eq!(links, held, "{id}");
            } else if id >= 1_000 {
                assert!(
                    links.iter().all(|link| !decided.contains(link)),
                    "{id}: {links:?}"
                );
            }
        }
        Ok(())
    }

    /// [`GraphWriter::insert_pending`] with every task on this thread, whose allocations a count
    /// sees.
    fn merge_here(
        main: GraphWriter,
        pending: VectorSearchGraph,
        attributes: AttributeStore,
        done: Done,
    ) {
        let queue: Arc<Mutex<Vec<Box<dyn FnOnce() + Send>>>> = Arc::default();
        let queued = Arc::clone(&queue);
        let spawn: Spawn = Arc::new(move |task| queued.lock().push(task));
        main.insert_pending(pending, attributes, spawn, done);
        loop {
            let task = queue.lock().pop();
            let Some(task) = task else { break };
            task();
        }
    }

    /// A task's ids share its buffers: 1,000 ids make 5,443 allocations, for their links, their
    /// tasks and what main' keeps. The bound leaves no room for one more an id.
    #[test]
    fn a_rounds_ids_share_their_tasks_buffers() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(11), 0, 3_000, 8, 0.0);
        let attributes = store(&vectors);
        let options = options(Euclidean, 8, 8, 40);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let main = build_on(test_spawn(2), options, &ids[..2_000], &attributes)?;
        let pending = pending(options, &ids[2_000..], &attributes)?;
        let count = counting_allocator::start();
        merge_here(main, pending, attributes, Box::new(drop));
        let allocations = count.allocations();
        assert!(allocations < 5_650, "1,000 ids: {allocations} allocations");
        Ok(())
    }

    /// The order and P are freed before `done` runs: what follows the merge (#4318's walk) runs
    /// beside main' alone. P holds 3,000 records, all but 10 deleted, so main' gains little.
    #[test]
    fn a_merge_frees_the_order_and_p_before_done() -> TestResult {
        const PROBE: isize = 4 << 20;
        let vectors = subspace(&mut StdRng::seed_from_u64(10), 0, 4_000, 4, 0.0);
        let attributes = store(&vectors);
        let options = options(Euclidean, 4, 2, 8);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let main = build_on(test_spawn(2), options, &ids[..1_000], &attributes)?;
        let mut pending = pending(options, &ids[1_000..], &attributes)?;
        (1_010..4_000).for_each(|id| pending.insert_tombstone(id));
        let pending_bytes = isize::try_from(pending.memory_usage())?;
        let done: Done = Box::new(|main| {
            // What the rounds still hold is live beside this.
            black_box(vec![1_u8; PROBE.unsigned_abs()]);
            drop(main);
        });
        let count = counting_allocator::start();
        merge_here(main, pending, attributes, done);
        let held = count.peak_bytes() - PROBE;
        assert!(held < -pending_bytes / 2, "{held} held, P {pending_bytes}");
        Ok(())
    }

    /// Rounds that cannot go on give why, and no main': main' has an id of P already, one a newer
    /// graph decides included, an id of P has no vector, or a task still holds the round.
    #[test]
    fn rounds_that_cannot_go_on_say_why() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(12), 0, 200, 4, 0.0);
        let options = options(Euclidean, 4, 2, 8);
        let ids: Vec<u64> = (0..200).collect();
        let all = store(&vectors);
        let mut newer = VectorSearchGraph::new(2);
        newer.insert_tombstone(7);
        for (in_main, newer, with_vector, why) in [
            (101, None, 200, Some(WriteError::AlreadyIn(100))),
            (100, None, 199, Some(WriteError::NoVector(199))),
            (100, None, 200, None),
            (
                10,
                Some(Arc::new(newer)),
                200,
                Some(WriteError::AlreadyIn(7)),
            ),
        ] {
            let main = pending(options, &ids[..in_main], &all)?;
            let of_p = if newer.is_some() { 7..8 } else { 100..200 };
            let newer: Vec<_> = newer.into_iter().collect();
            let main = GraphWriter::over_main(main, options, &newer)?;
            let pending = pending(options, &ids[of_p], &all)?;
            let (sender, receiver) = channel();
            let done = move |main: Result<GraphWriter, _>| _ = sender.send(main.err());
            let attributes = store(&vectors[..with_vector]);
            merge_here(main, pending, attributes, Box::new(done));
            assert_eq!(receiver.try_iter().collect::<Vec<_>>(), [why]);
        }
        let run = Arc::new(Run {
            main: GraphWriter::over_main(VectorSearchGraph::new(2), options, &[])?,
            insert_order: vec![0],
            pending: None,
            attributes: all,
            spawn: test_spawn(1),
        });
        let mut linker = Linker::new(&run.attributes, options);
        let chosen = run.choose_links(&mut linker, 200, 1);
        assert_eq!(chosen, Err(WriteError::NoVector(200)));
        let held = Run::insert_round(Arc::clone(&run), 0, vec![Ok(vec![vec![]])]);
        assert_eq!(held.err(), Some(WriteError::RoundHeld));
        Ok(())
    }

    /// A NaN or infinite element, another dimension, no vector: the id is left out. An index of
    /// dimension 0 holds nothing, though an empty vector is of its dimension.
    #[test]
    fn an_id_with_no_valid_vector_is_left_out() -> TestResult {
        let mut vectors = subspace(&mut StdRng::seed_from_u64(5), 0, 100, 4, 0.0);
        vectors[3].1[1] = f32::NAN;
        vectors[4].1[2] = f32::INFINITY;
        vectors[5].1.push(0.5);
        let attributes = store(&vectors);
        let ids: Vec<u64> = (0..101).collect();
        let main = build_on(
            test_spawn(1),
            options(Euclidean, 4, 2, 8),
            &ids,
            &attributes,
        )?;
        let held: Vec<u64> = main.graph().record_ids().collect();
        let expected: Vec<u64> = (0..100).filter(|id| ![3, 4, 5].contains(id)).collect();
        assert_eq!(held, expected);
        let empty = store(&[(0, vec![])]);
        let main = build_on(test_spawn(1), options(Euclidean, 0, 2, 8), &[0], &empty)?;
        assert_eq!(main.graph().record_count(), 0);
        Ok(())
    }

    /// An ip index links as a euclidean one: its search uses the metric links are chosen by.
    #[test]
    fn ip_links_are_euclidean() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(6), 0, 1_000, 8, 0.0);
        let attributes = store(&vectors);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let built = |metric| -> TestResult<_> {
            let options = options(metric, 8, 4, 20);
            Ok(lists(&build_on(test_spawn(2), options, &ids, &attributes)?))
        };
        assert_eq!(built(Ip)?, built(Euclidean)?);
        Ok(())
    }

    /// A round of ids whose searches found nothing: the first is the entry point, and the others
    /// are linked again. A round's own links go in once.
    #[test]
    fn a_round_links_what_its_searches_missed_and_its_own_links_once() -> TestResult {
        let vectors = subspace(&mut StdRng::seed_from_u64(7), 1, 3, 4, 0.0);
        let attributes = store(&vectors);
        let options = options(Euclidean, 4, 2, 8);
        let mut writer = GraphWriter::over_main(VectorSearchGraph::new(2), options, &[])?;
        writer.insert_round(&attributes, &[(1, vec![]), (2, vec![])])?;
        assert_eq!(writer.graph().entry_point(), Some(1));
        assert_eq!(lists(&writer).0, [(1, vec![2]), (2, vec![])]);
        let mut writer = GraphWriter::over_main(VectorSearchGraph::new(2), options, &[])?;
        writer.insert_round(&attributes, &[(1, vec![2, 3]), (2, vec![1]), (3, vec![1])])?;
        assert_eq!(
            lists(&writer).0,
            [(1, vec![2, 3]), (2, vec![1]), (3, vec![1])]
        );
        Ok(())
    }

    /// Recall@10 at efRuntime 10, 40 and 100 against exact search: of one insert at a time, of a
    /// CREATE build, and of a merge of a P holding a fifth of the vectors, each over the same set.
    fn recalls(
        count: u64,
        dimension: usize,
        m: usize,
        ef_construction: usize,
        threads: usize,
    ) -> TestResult<[[f64; 3]; 3]> {
        let mut rng = StdRng::seed_from_u64(1);
        let vectors = subspace(&mut rng, 0, count, dimension, 0.0);
        let queries = subspace(&mut rng, count, 200, dimension, 0.0);
        let attributes = store(&vectors);
        let options = options(Euclidean, dimension, m, ef_construction);
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let mut one_at_a_time =
            GraphWriter::over_main(VectorSearchGraph::new(m as u64), options, &[])?;
        let mut order = ids.clone();
        order.sort_unstable_by_key(|&id| order_key(id));
        for &id in &order {
            one_at_a_time.insert(&attributes, id)?;
        }
        let built = build_on(test_spawn(threads), options, &ids, &attributes)?;
        let split = ids.len() * 4 / 5;
        let main = build_on(test_spawn(threads), options, &ids[..split], &attributes)?;
        let pending = pending(options, &ids[split..], &attributes)?;
        let merged = merge_on(test_spawn(threads), main, &pending, &attributes)?;
        let recalls = |main| -> TestResult<_> {
            let recall = |ef| recall(main, &vectors, &queries, &attributes, ef);
            Ok([recall(10)?, recall(40)?, recall(100)?])
        };
        Ok([
            recalls(&one_at_a_time)?,
            recalls(&built)?,
            recalls(&merged)?,
        ])
    }

    /// Recall@10 of `main`'s search at `ef_runtime` for `queries`, against exact search over
    /// `vectors`.
    fn recall(
        main: &GraphWriter,
        vectors: &[(u64, Vec<f32>)],
        queries: &[(u64, Vec<f32>)],
        attributes: &AttributeStore,
        ef_runtime: usize,
    ) -> TestResult<f64> {
        let search_options = SearchOptions {
            metric: Euclidean,
            dimension: main.options().dimension,
            attribute: ATTRIBUTE,
            ef_runtime,
        };
        let mut hits = 0;
        for (_, query) in queries {
            let distance =
                |v: &[f32]| -> f32 { v.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum() };
            let mut exact: Vec<(f32, u64)> =
                vectors.iter().map(|(id, v)| (distance(v), *id)).collect();
            exact.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let found = search(&[main.graph()], attributes, search_options, query, 10)?;
            hits += exact[..10]
                .iter()
                .filter(|e| found.iter().any(|f| f.0 == e.1))
                .count();
        }
        Ok(hits as f64 / (10 * queries.len()) as f64)
    }

    /// Target 1, on a small set: the CREATE build and the merge recall as one insert at a time does,
    /// within 0.03.
    #[test]
    fn a_build_and_a_merge_recall_as_one_insert_at_a_time() -> TestResult {
        let [one_at_a_time, built, merged] = recalls(3_000, 16, 8, 64, 2)?;
        for at in 0..3 {
            assert!(
                built[at] >= one_at_a_time[at] - 0.03,
                "{built:?} {one_at_a_time:?}"
            );
            assert!(
                merged[at] >= one_at_a_time[at] - 0.03,
                "{merged:?} {one_at_a_time:?}"
            );
        }
        Ok(())
    }

    /// Target 1's report (a measurement): `cargo test --release -p graph target_1_report -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn target_1_report() -> TestResult {
        let rows = recalls(20_000, 32, 16, 200, 4)?;
        for (name, row) in ["one insert at a time", "CREATE build", "merge of a fifth"]
            .iter()
            .zip(rows)
        {
            println!(
                "{name:>22}: recall@10 at ef 10 / 40 / 100 = {:.4} / {:.4} / {:.4}",
                row[0], row[1], row[2]
            );
        }
        Ok(())
    }
}
