//! The merge's reachability walk and entry point (#4030, Design "The merge" steps 3 and 4; #4318).
//!
//! [`connect`] takes main' once its inserts are done, and leaves every live record where a search
//! finds it. An insert's guard sees only that a record has no incoming link. A group of copies that
//! link only to each other passes it, and no search gets in.
//!
//! **The entry point comes first,** and the walk starts from it. It is main's: inserts link to it
//! more than to others, so a search gets far from it. If the merge deleted it, it is the live record
//! closest to the mean of the live vectors, whatever the links are, and not the link a writer moved
//! it to. If the merge kept it, an insert that takes main' to a doubling of its size still chooses
//! again, as in any graph, and that choice stays.
//!
//! **The walk** marks what a search with no bound on its list would meet: the live links of a live
//! record, and those of a dead one, one hop. Then each live record left unmarked gets a link from
//! one that is marked, and all it leads to is marked in turn, so a group that link to each other
//! costs one link. Those with no incoming link go first: each needs a link whatever happens, and may
//! lead to others.
//!
//! **Which record links to it.** Of those its search of main' meets, the closest with room, or else
//! the closest with a link to spare: one the walk marked nothing through, so giving it up cuts
//! nothing off. If none met can take the link, the last one marked can: it led to no other, so all
//! its links are to spare.
//!
//! So a marked record stays marked, each step marks one more at least, and the walk ends with every
//! live record marked. An id a newer graph decides is dead here: it is passed, never linked to, and
//! its list is never edited.
//!
//! **Memory.** The walk holds two sets, no list of ids: the records marked, a bit each, and the links
//! it went through, one for each record. Those lie far apart from M 8 on, and take some 2 bytes each.

use std::mem::take;

use roaring::RoaringTreemap;

use super::insert::GraphWriter;
use super::linker::Linker;
use super::search::{Candidate, SearchOptions, expanded};
use super::search_graph::{Links, VectorSearchGraph, for_each_id};
use crate::graph::attribute_store::AttributeStore;

/// Leaves main' an entry point, and links to every live record a search from it could not reach.
/// `attributes` are the vectors of the version the merge reads. No id's entry changes.
///
/// `entry_point_deleted`: the merge's P, or a graph newer than it, has an entry for main's entry
/// point. Only the merge knows: P may have written the id again, and a writer has moved the entry
/// point on.
pub fn connect(
    writer: &mut GraphWriter,
    attributes: &AttributeStore,
    entry_point_deleted: bool,
) {
    let linker = Linker::new(attributes, writer.options());
    let live = |writer: &GraphWriter| {
        let entry_point = writer.graph().entry_point();
        entry_point.filter(|&id| writer.is_live(id))
    };
    if entry_point_deleted || live(writer).is_none() {
        writer.choose_entry_point(&linker);
    }
    let Some(entry_point) = live(writer) else {
        return;
    };
    let mut walk = Walk::new(writer, entry_point);
    let unmarked: RoaringTreemap = writer
        .live_ids()
        .filter(|&id| !walk.marked.contains(id))
        .collect();
    for only_stranded in [true, false] {
        for id in &unmarked {
            if !walk.marked.contains(id) && (!only_stranded || writer.is_stranded(id)) {
                let met = near(writer, attributes, &linker, id);
                walk.link(writer, id, &met);
            }
        }
    }
}

/// The live records a search of main' for `id`'s vector expands, the closest first.
fn near(
    writer: &GraphWriter,
    attributes: &AttributeStore,
    linker: &Linker,
    id: u64,
) -> Vec<u64> {
    let options = SearchOptions {
        metric: linker.options.metric,
        dimension: linker.options.dimension,
        attribute: linker.options.attribute,
        ef_runtime: linker.options.l_build,
    };
    let newer: Vec<&VectorSearchGraph> = writer.newer().iter().map(AsRef::as_ref).collect();
    let vector = linker.vector(id).expect("a live record has a vector");
    let mut near = expanded(writer.graph(), &newer, attributes, options, vector);
    near.sort_unstable_by(Candidate::order);
    near.iter().map(|candidate| candidate.id).collect()
}

/// What the walk has marked so far.
struct Walk {
    /// The live records a search can reach.
    marked: RoaringTreemap,
    /// The links it marked a record through, straight or through a dead one: each a [`link_bit`].
    through: RoaringTreemap,
    /// The last one marked. It led to no other: what it leads to is marked after it.
    last: u64,
}

impl Walk {
    /// Marks what `entry_point`, a live record, leads to.
    fn new(
        writer: &GraphWriter,
        entry_point: u64,
    ) -> Self {
        let mut walk = Self {
            marked: RoaringTreemap::from_iter([entry_point]),
            through: RoaringTreemap::new(),
            last: entry_point,
        };
        walk.mark_from(writer, entry_point);
        walk
    }

    /// Marks all that `id`, just marked, leads to: what one link leads to, then two, and so on.
    fn mark_from(
        &mut self,
        writer: &GraphWriter,
        id: u64,
    ) {
        let mut open = RoaringTreemap::from_iter([id]);
        while !open.is_empty() {
            for_each_id(&take(&mut open), |host| {
                for (place, link) in links(writer, host).enumerate() {
                    if self.marked.contains(link) {
                        continue;
                    }
                    if writer.is_live(link) {
                        self.mark(link, link_bit(writer, host, place));
                        open.insert(link);
                        continue;
                    }
                    for behind in links(writer, link) {
                        if !self.marked.contains(behind) && writer.is_live(behind) {
                            self.mark(behind, link_bit(writer, host, place));
                            open.insert(behind);
                        }
                    }
                }
            });
        }
    }

    fn mark(
        &mut self,
        id: u64,
        link: u64,
    ) {
        self.marked.insert(id);
        self.through.insert(link);
        self.last = id;
    }

    /// Links to the unmarked live `id` from a marked record, of `near` if one can take it, and marks
    /// what `id` leads to.
    fn link(
        &mut self,
        writer: &mut GraphWriter,
        id: u64,
        near: &[u64],
    ) {
        let met = || near.iter().copied().filter(|&id| self.marked.contains(id));
        let max_links = writer.graph().max_links();
        let host = met()
            .find(|&host| links(writer, host).count() < max_links)
            .or_else(|| met().find(|&host| self.spare(writer, host).is_some()))
            .unwrap_or(self.last);
        let mut links = writer.links(host);
        let mut place = links.len();
        if !writer.link_if_room(host, id) {
            place = self
                .spare(writer, host)
                .expect("the last one marked led to no other");
            links[place] = id;
            writer.set_links(host, &links);
        }
        self.mark(id, link_bit(writer, host, place));
        self.mark_from(writer, id);
    }

    /// The place of `host`'s last link that the walk marked nothing through.
    fn spare(
        &self,
        writer: &GraphWriter,
        host: u64,
    ) -> Option<usize> {
        let places = 0..links(writer, host).count();
        places
            .rev()
            .find(|&place| !self.through.contains(link_bit(writer, host, place)))
    }
}

/// The bit of the link at `place` in `host`'s list. A link given up is replaced where it stood, so
/// the others keep their places.
///
/// It wraps for an M near 2^63. Only a full list's bits are read, and no list is full then.
const fn link_bit(
    writer: &GraphWriter,
    host: u64,
    place: usize,
) -> u64 {
    let max_links = writer.graph().max_links() as u64;
    host.wrapping_mul(max_links).wrapping_add(place as u64)
}

fn links(
    writer: &GraphWriter,
    id: u64,
) -> impl Iterator<Item = u64> {
    let links = writer.graph().links(id);
    links.into_iter().flat_map(Links::iter)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;
    use std::sync::mpsc::channel;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::delete_step::{CHUNK, DeleteStep};
    use super::super::linker::WriteOptions;
    use super::super::rounds::insert_pending;
    use super::super::search::search;
    use super::*;
    use crate::graph::shared_vector::{SharedVector, counting_allocator};
    use crate::index::falkordb::online_build::test_spawn;
    use crate::runtime::value::Value;
    use crate::vector_kernels::Metric::Euclidean;

    const ATTRIBUTE: u16 = 3;

    const fn options(
        dimension: usize,
        m: usize,
    ) -> WriteOptions {
        WriteOptions {
            metric: Euclidean,
            dimension,
            attribute: ATTRIBUTE,
            m,
            l_build: 2 * m,
        }
    }

    fn store(vectors: &BTreeMap<u64, Vec<f32>>) -> AttributeStore {
        let rows = vectors.iter().map(|(&id, vector)| {
            let value = Value::VecF32(SharedVector::new(vector));
            (id, vec![(ATTRIBUTE, value)])
        });
        let mut store = AttributeStore::new();
        store.insert_attrs(&rows.collect()).unwrap();
        store
    }

    type Lists = BTreeMap<u64, Vec<u64>>;

    fn lists(writer: &GraphWriter) -> Lists {
        let ids = writer.graph().record_ids();
        ids.map(|id| (id, writer.links(id))).collect()
    }

    /// How many links of `before` are gone from `after`: those evicted.
    fn evicted(
        before: &Lists,
        after: &Lists,
    ) -> usize {
        let pairs = before.iter().zip(after.values());
        let gone =
            pairs.map(|((_, old), new)| old.iter().filter(|link| !new.contains(link)).count());
        gone.sum()
    }

    /// The live ids no query finds, whatever its list's size.
    fn missed(
        writer: &GraphWriter,
        attributes: &AttributeStore,
    ) -> Vec<u64> {
        let newer = writer.newer().iter().map(AsRef::as_ref);
        let graphs: Vec<&VectorSearchGraph> = newer.chain([writer.graph()]).collect();
        let WriteOptions {
            metric, dimension, ..
        } = writer.options();
        let all = writer.live_ids().count();
        let options = SearchOptions {
            metric,
            dimension,
            attribute: ATTRIBUTE,
            ef_runtime: all,
        };
        let rows = search(&graphs, attributes, options, &vec![1.0; dimension], all);
        let found: BTreeSet<u64> = rows.into_iter().map(|row| row.0).collect();
        writer.live_ids().filter(|id| !found.contains(id)).collect()
    }

    /// A graph of ids on a line, `M` 1, so a list holds 3 links. A newer graph decides `dead`, which
    /// have no vector.
    fn line(
        lists: &[(u64, &[u64])],
        dead: &[u64],
        entry_point: Option<u64>,
    ) -> (GraphWriter, AttributeStore) {
        let mut graph = VectorSearchGraph::new(1);
        for &(id, links) in lists {
            graph.insert_record(id, links);
        }
        if let Some(entry_point) = entry_point {
            graph.set_entry_point(entry_point);
        }
        let mut newer = VectorSearchGraph::new(1);
        for &id in dead {
            newer.insert_tombstone(id);
        }
        let live = lists.iter().map(|list| list.0);
        let vectors = live
            .filter(|id| !dead.contains(id))
            .map(|id| (id, vec![id as f32]));
        let attributes = store(&vectors.collect());
        let writer = GraphWriter::over_main(graph, options(1, 1), &[Arc::new(newer)]);
        (writer, attributes)
    }

    /// The live record closest to the mean of the live vectors, the lowest id first.
    fn middle(
        writer: &GraphWriter,
        vectors: &BTreeMap<u64, Vec<f32>>,
    ) -> Option<u64> {
        let live: Vec<u64> = writer.live_ids().collect();
        let mean = |at: usize| {
            let sum: f64 = live.iter().map(|id| f64::from(vectors[id][at])).sum();
            (sum / live.len() as f64) as f32
        };
        let mean: Vec<f32> = (0..writer.options().dimension).map(mean).collect();
        let distance = |id: &u64| {
            let squares = vectors[id].iter().zip(&mean).map(|(x, y)| (x - y).powi(2));
            squares.sum::<f32>()
        };
        live.iter()
            .copied()
            .min_by(|a, b| distance(a).total_cmp(&distance(b)).then(a.cmp(b)))
    }

    /// L3 (Lean's `WalkConnects`) and Constraint 18, on any graph at all: random lists, with room or
    /// full, links to dead ids, groups that link only to each other.
    #[test]
    fn every_live_record_is_found_after_the_walk() {
        let (mut stranded, mut gave_up) = (0, 0);
        for seed in 0..600 {
            let mut rng = StdRng::seed_from_u64(seed);
            let first = [0, (1 << 32) - 40][seed as usize % 2];
            let (count, group) = (rng.random_range(1..120), [4, 6, 120][seed as usize % 3]);
            let full = seed % 4 < 2;
            let one_in = [0, 5][seed as usize % 5 / 3];
            let mut graph = VectorSearchGraph::new(1);
            let mut newer = VectorSearchGraph::new(1);
            let mut vectors = BTreeMap::new();
            for id in 0..count {
                let mut links: Vec<u64> = (0..count)
                    .filter(|&link| link != id && link / group == id / group)
                    .map(|link| first + link)
                    .collect();
                let kept = if full { 3 } else { rng.random_range(0..=3) };
                while links.len() > kept {
                    links.swap_remove(rng.random_range(0..links.len()));
                }
                let id = first + id;
                graph.insert_record(id, &links);
                if one_in > 0 && rng.random_range(0..one_in) == 0 {
                    newer.insert_tombstone(id);
                } else {
                    // Copies among them.
                    let at = |rng: &mut StdRng| rng.random_range(0..12) as f32;
                    vectors.insert(id, vec![at(&mut rng), at(&mut rng)]);
                }
            }
            if rng.random_range(0..4) > 0 {
                graph.set_entry_point(first + rng.random_range(0..count));
            }
            let (attributes, newer) = (store(&vectors), [Arc::new(newer)]);
            let open = || GraphWriter::over_main(graph.clone(), options(2, 1), &newer);
            let deleted = rng.random_range(0..2) > 0;
            let mut writer = open();
            stranded += missed(&writer, &attributes).len();
            connect(&mut writer, &attributes, deleted);
            assert_eq!(missed(&writer, &attributes), [], "seed {seed}");
            let live = |writer: &GraphWriter| {
                let entry_point = writer.graph().entry_point();
                entry_point.filter(|&id| writer.is_live(id))
            };
            let kept = live(&open()).filter(|_| !deleted);
            let expected = kept.or_else(|| middle(&writer, &vectors));
            assert_eq!(live(&writer), expected, "seed {seed}");

            let (before, after) = (lists(&open()), lists(&writer));
            assert!(before.keys().eq(after.keys()), "seed {seed}: entries");
            assert_eq!(writer.graph().tombstone_count(), 0);
            for (id, links) in &after {
                let distinct: BTreeSet<&u64> = links.iter().collect();
                assert_eq!(distinct.len(), links.len(), "{id} links twice to one");
                assert!(!links.contains(id), "{id} links to itself");
                let is_dead = |id: &u64| writer.newer_has(*id);
                assert!(!is_dead(id) || links == &before[id], "{id} is decided");
                let new = links.iter().filter(|link| !before[id].contains(link));
                assert!(!new.into_iter().any(is_dead), "{id} gained a decided link");
            }
            gave_up += evicted(&before, &after);
            let mut again = open();
            connect(&mut again, &attributes, deleted);
            assert_eq!(lists(&again), after, "seed {seed}: another run");
            // Nothing is left to do: a second walk changes nothing.
            connect(&mut writer, &attributes, deleted);
            assert_eq!(lists(&writer), after, "seed {seed}: a second walk");
        }
        assert!(stranded > 1_000 && gave_up > 1_000, "{stranded}, {gave_up}");
    }

    /// Constraint 15: what inserts leave unreachable, copies at M 8 and 16 and unique vectors at M 2
    /// to 4, the walk makes findable.
    #[test]
    fn what_inserts_leave_unreachable_is_found_after_the_walk() {
        let shapes = [
            (8, Some(40)),
            (16, Some(40)),
            (2, None),
            (3, None),
            (4, None),
        ];
        let mut stranded = Vec::new();
        for (m, distinct) in shapes {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut random =
                || -> Vec<f32> { (0..32).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let copied: Vec<Vec<f32>> = (0..distinct.unwrap_or(4_000)).map(|_| random()).collect();
            let vectors: BTreeMap<u64, Vec<f32>> =
                (0..4_000).zip(copied.iter().cycle().cloned()).collect();
            let attributes = store(&vectors);
            let graph = VectorSearchGraph::new(m as u64);
            let mut writer = GraphWriter::over_main(graph, options(32, m), &[]);
            for id in 0..4_000 {
                writer.insert(&attributes, id);
            }
            stranded.push(missed(&writer, &attributes).len());
            connect(&mut writer, &attributes, false);
            assert_eq!(missed(&writer, &attributes), [], "M {m}, {distinct:?}");
        }
        println!("unreachable before the walk, by shape: {stranded:?}");
        assert!(stranded.iter().all(|&count| count > 0), "{stranded:?}");
    }

    /// The merge's steps in order: the delete step takes 0, 5, 10 and on, and main's entry point, out
    /// of main; the insert rounds put P's records in; the walk ends it. A graph newer than P decides
    /// 2, 52, 102 and on, whose vectors are gone.
    #[test]
    fn the_walk_ends_a_merge_after_the_delete_step_and_the_rounds() {
        let mut stranded = 0;
        for (m, distinct) in [(8, 40), (3, 3_200)] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut random =
                || -> Vec<f32> { (0..32).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let copied: Vec<Vec<f32>> = (0..distinct).map(|_| random()).collect();
            let mut vectors: BTreeMap<u64, Vec<f32>> =
                (0..3_200).zip(copied.iter().cycle().cloned()).collect();
            let (all, options) = (store(&vectors), options(32, m));
            let write = |ids: &mut dyn Iterator<Item = u64>| {
                let graph = VectorSearchGraph::new(m as u64);
                let mut writer = GraphWriter::over_main(graph, options, &[]);
                ids.for_each(|id| writer.insert(&all, id));
                writer
            };
            let mut main = write(&mut (0..3_000));
            connect(&mut main, &all, false);
            let main = main.graph().clone();
            let entry_point = main.entry_point().unwrap();
            // P rewrote 1, 11, 21 and on, and wrote 3,000 and on.
            let pending = write(&mut (1..600).step_by(10).chain(3_000..3_200));
            let pending = pending.graph().clone();
            let mut deleted = RoaringTreemap::from_iter((0..3_000).step_by(5));
            deleted.insert(entry_point);
            let newer_ids = RoaringTreemap::from_iter((2..3_000).step_by(50));
            let mut newer = VectorSearchGraph::new(m as u64);
            newer.insert_tombstones(&newer_ids);
            // P's records have their vectors, main's entry point too if P rewrote it.
            let gone = (&deleted | &newer_ids) - pending.record_set();
            vectors.retain(|&id, _| !gone.contains(id));
            let attributes = store(&vectors);

            deleted |= pending.record_set();
            let (step, linkers) = DeleteStep::new(&main, options, deleted, newer_ids);
            let (sender, receiver) = channel();
            let (spawn, merge_attributes) = (test_spawn(4), attributes.clone());
            let rounds_spawn = Arc::clone(&spawn);
            let insert = move |next| {
                let main = GraphWriter::over_main(next, options, &[Arc::new(newer)]);
                let done = Box::new(move |main| sender.send(main).unwrap());
                insert_pending(main, pending, merge_attributes, rounds_spawn, done);
            };
            let main = Arc::new(main);
            step.run(linkers, &spawn, main, attributes.clone(), CHUNK, insert);
            let mut main = receiver.recv().unwrap();

            assert!(main.live_ids().eq(vectors.keys().copied()));
            stranded += missed(&main, &attributes).len();
            connect(&mut main, &attributes, true);
            assert_eq!(missed(&main, &attributes), [], "M {m}");
            assert_eq!(main.graph().entry_point(), middle(&main, &vectors));
        }
        println!("unreachable before the walk that ends a merge: {stranded}");
        assert!(stranded > 0);
    }

    /// 9 is linked from the closest marked record with room, and an unmarked one never takes it.
    #[test]
    fn a_link_goes_to_the_closest_marked_record_with_room() {
        let graph: [(u64, &[u64]); 7] = [
            (0, &[1, 2, 3]),
            (1, &[0, 2, 3]),
            (2, &[0]),
            (3, &[0]),
            (8, &[7]),
            (7, &[8]),
            (9, &[]),
        ];
        let (mut writer, _) = line(&graph, &[], Some(0));
        let mut walk = Walk::new(&writer, 0);
        walk.link(&mut writer, 9, &[8, 1, 2, 3]);
        assert_eq!(writer.links(8), [7]);
        assert_eq!(writer.links(1), [0, 2, 3]);
        assert_eq!(writer.links(2), [0, 9]);
    }

    /// Every list is full. 0 led to 1, 2 and 3, so it has nothing to spare, however close it is.
    #[test]
    fn a_record_that_led_to_all_its_links_gives_none_up() {
        let graph: [(u64, &[u64]); 5] = [
            (0, &[1, 2, 3]),
            (1, &[2, 3, 0]),
            (2, &[1, 3, 0]),
            (3, &[1, 2, 0]),
            (9, &[]),
        ];
        // The next host gives up its last link.
        let (mut writer, attributes) = line(&graph, &[], Some(0));
        let mut walk = Walk::new(&writer, 0);
        walk.link(&mut writer, 9, &[0, 2, 1]);
        assert_eq!(writer.links(0), [1, 2, 3]);
        assert_eq!(writer.links(2), [1, 3, 9]);
        assert_eq!(missed(&writer, &attributes), []);
        // The last one marked, 3, has room. The one met gives up a link all the same: it is closer.
        let mut roomy = graph;
        roomy[3].1 = &[0];
        let (mut writer, attributes) = line(&roomy, &[], Some(0));
        let mut walk = Walk::new(&writer, 0);
        assert_eq!(walk.last, 3);
        walk.link(&mut writer, 9, &[1]);
        assert_eq!([writer.links(1), writer.links(3)], [vec![2, 3, 9], vec![0]]);
        assert_eq!(missed(&writer, &attributes), []);
        // With no other host met, or none at all, it is the last one marked.
        for near in [&[0][..], &[]] {
            let (mut writer, attributes) = line(&graph, &[], Some(0));
            let mut walk = Walk::new(&writer, 0);
            walk.link(&mut writer, 9, near);
            assert_eq!(writer.links(0), [1, 2, 3]);
            assert_eq!(writer.links(3), [1, 2, 9]);
            assert_eq!(missed(&writer, &attributes), []);
        }
    }

    /// 0 leads to 4 through the dead 7 alone, so its link to 7 is not to spare. Its link to the dead
    /// 8, which leads to what is marked already, is.
    #[test]
    fn a_dead_link_the_walk_went_through_is_not_given_up() {
        let graph = |of_0: &'static [u64]| -> [(u64, &'static [u64]); 5] {
            [(0, of_0), (4, &[0]), (7, &[4]), (8, &[0]), (9, &[])]
        };
        // An id with no record, 20 or 21, leads nowhere: a list keeps no such link, but fills up.
        for (of_0, after) in [(&[20, 8, 7][..], [20, 9, 7]), (&[8, 7, 20], [8, 7, 9])] {
            let (mut writer, attributes) = line(&graph(of_0), &[7, 8], Some(0));
            assert_eq!(missed(&writer, &attributes), [9]);
            let mut walk = Walk::new(&writer, 0);
            walk.link(&mut writer, 9, &[0]);
            assert_eq!(writer.links(0), after);
            assert_eq!(missed(&writer, &attributes), []);
        }
    }

    /// The walk holds bits, never an id of each record (at M 1 here; `through` is larger from M 8
    /// on). Nor does the choice of the entry point: at 40,000 records a list of ids alone would
    /// take 320,000 bytes.
    #[test]
    fn the_walk_and_the_entry_point_keep_no_list_of_ids() {
        let ids = 0..40_000;
        let attributes = store(&ids.clone().map(|id| (id, vec![id as f32])).collect());
        let mut graph = VectorSearchGraph::new(1);
        for id in ids {
            graph.insert_record(id, &[(id + 1) % 40_000, id * 7 % 40_000]);
        }
        let mut writer = GraphWriter::over_main(graph, options(1, 1), &[]);
        let count = counting_allocator::start();
        let walk = Walk::new(&writer, 0);
        assert_eq!(walk.marked.len(), 40_000);
        assert!(count.peak_bytes() < 80_000, "{}", count.peak_bytes());
        drop((walk, count));
        let count = counting_allocator::start();
        writer.choose_entry_point(&Linker::new(&attributes, writer.options()));
        assert!(count.peak_bytes() < 160_000, "{}", count.peak_bytes());
        // The mean is 19,999.5: the lower of the two closest.
        assert_eq!(writer.graph().entry_point(), Some(19_999));
    }

    /// 5 leads to 4, 4 to 3: one link to 5, which nothing links to, is all they need.
    #[test]
    fn a_record_with_no_incoming_link_goes_first() {
        let graph: [(u64, &[u64]); 6] = [
            (2, &[1]),
            (1, &[2]),
            (3, &[]),
            (4, &[3]),
            (5, &[4]),
            (0, &[1]),
        ];
        let (mut writer, attributes) = line(&graph, &[], Some(2));
        let before: usize = lists(&writer).values().map(Vec::len).sum();
        connect(&mut writer, &attributes, false);
        assert_eq!(missed(&writer, &attributes), []);
        // One link to 5, and one to 0, each from the closest marked by then.
        assert_eq!(writer.graph().entry_point(), Some(2));
        assert_eq!([writer.links(2), writer.links(1)], [[1, 5], [2, 0]]);
        let after: usize = lists(&writer).values().map(Vec::len).sum();
        assert_eq!(after, before + 2);
    }

    /// The middle of 0 to 8 is 4. Main enters by 0.
    #[test]
    fn mains_entry_point_stays_unless_the_merge_deleted_it() {
        let links: Vec<Vec<u64>> = (0..9).map(|id| vec![(id + 1) % 9, (id + 8) % 9]).collect();
        let graph: Vec<(u64, &[u64])> = (0..).zip(links.iter().map(|links| &links[..])).collect();
        let (mut writer, attributes) = line(&graph, &[], Some(0));
        connect(&mut writer, &attributes, false);
        assert_eq!(writer.graph().entry_point(), Some(0));

        // Deleted: the writer moves it to 0's first link, and the merge to the middle of 1 to 8.
        let (mut writer, attributes) = line(&graph, &[], Some(0));
        writer.insert_tombstone(0);
        assert_eq!(writer.graph().entry_point(), Some(1));
        connect(&mut writer, &attributes, true);
        assert_eq!(writer.graph().entry_point(), Some(4));
        assert_eq!(missed(&writer, &attributes), []);

        // Deleted and written again: 0 is live, and still the merge chooses.
        let (mut writer, attributes) = line(&graph, &[], Some(0));
        writer.insert_tombstone(0);
        writer.insert(&attributes, 0);
        connect(&mut writer, &attributes, true);
        assert_eq!(writer.graph().entry_point(), Some(4));
        assert_eq!(missed(&writer, &attributes), []);

        // Main has none.
        let (mut writer, attributes) = line(&graph, &[], None);
        connect(&mut writer, &attributes, false);
        assert_eq!(writer.graph().entry_point(), Some(4));
    }

    /// The largest M a CREATE takes: no list is ever full, and the bits of the links wrap.
    #[test]
    fn the_walk_takes_the_largest_m() {
        let vectors: BTreeMap<u64, Vec<f32>> = (0..9).map(|id| (id, vec![id as f32])).collect();
        let attributes = store(&vectors);
        let mut graph = VectorSearchGraph::new(i64::MAX as u64);
        for id in 0..9 {
            graph.insert_record(id, &[(id + 3) % 9]);
        }
        graph.set_entry_point(4);
        let options = WriteOptions {
            m: i64::MAX as usize,
            ..options(1, 1)
        };
        let mut writer = GraphWriter::over_main(graph, options, &[]);
        assert_eq!(missed(&writer, &attributes), [0, 2, 3, 5, 6, 8]);
        connect(&mut writer, &attributes, false);
        assert_eq!(missed(&writer, &attributes), []);
    }

    /// With no live record there is nothing to enter by, and nothing changes.
    #[test]
    fn a_graph_with_no_live_record_stays_as_it_is() {
        for (graph, dead) in [(&[][..], &[][..]), (&[(1, &[2][..]), (2, &[])], &[1, 2])] {
            let (mut writer, attributes) = line(graph, dead, None);
            let before = lists(&writer);
            connect(&mut writer, &attributes, false);
            assert_eq!(lists(&writer), before);
            assert_eq!(writer.graph().entry_point(), None);
        }
    }
}
