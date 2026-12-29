//! The end of a merge: the entry point and the reachability walk (#4318; #4030, "The merge", steps
//! 3 and 4).
//!
//! A search starts at the entry point and follows links, so it can only find records that links
//! lead to. After a merge's inserts, some records may have no such path. For example, records with
//! identical vectors can end up linked only to each other: each has an incoming link, but no link
//! enters the group from outside. [`GraphWriter::connect`] settles the entry point, then adds the
//! missing links.
//!
//! Terms used in this file:
//! - **main'**: the new main the merge builds.
//! - **live**: a record of main' that no newer graph has an entry for.
//! - **dead**: any other id that a list links to. A search does not return it, but goes on to the
//!   live records it links to. It does not go through two dead ids in a row.
//! - **marked**: a live record the walk has found a path to from the entry point.
//! - **used link**: a link the walk marked a record through, either the record it links to or, if
//!   that is dead, one behind it. Removing it could cut that record off.
//! - **spare link**: any other link of a marked record. Removing it cuts no marked record off.
//!
//! **The entry point.** Main's stays if it can: inserts link to it more than to other records,
//! which makes it a good place to start a search. If the merge deleted it, the live record closest
//! to the mean of the live vectors takes its place. (Until then, some other live record stands in
//! for it.) If the merge kept it but the inserts doubled main', the insert that did so has chosen a
//! new one, as in any graph, and that choice stays.
//!
//! **The walk** first marks every record that has a path from the entry point. Then it takes the
//! live records still unmarked, one at a time. It links to each from a marked record, and marks it
//! and all it leads to. So a group that link to each other needs one new link, not one for each
//! member. The records that no live record links to go first: each needs a new link in any case,
//! and that link may give others a path too.
//!
//! **Which marked record gets the new link.** The walk searches main' for the unmarked record's
//! vector, and takes the first of these there is:
//! 1. the closest record the search met whose list has room;
//! 2. the closest one it met that has a spare link, which the new link replaces;
//! 3. the last record marked. Nothing was marked after it, so all its links are spare, and one is
//!    replaced if its list is full.
//!
//! The third always works, and no step removes a used link. So a marked record keeps its path, each
//! step marks at least one more, and the walk ends with every live record marked. It never links to
//! a dead id, and never edits a dead record's list.
//!
//! **Memory.** The walk keeps four bitmaps and no list of ids: the live records, the marked ones,
//! the dead ids it went through, and the used links, at most one for each marked record. A used
//! link takes about 2 bytes from M 8 on, where their bits are too far apart to share more.

use std::mem::take;

use roaring::RoaringTreemap;

use super::error::WriteError;
use super::insert::GraphWriter;
use super::linker::Linker;
use super::search::Candidate;
use super::search_graph::iter_ids;
use crate::graph::attribute_store::AttributeStore;

impl GraphWriter {
    /// Settles the entry point of main', then adds links until a search from it can reach every
    /// live record. It adds and removes no record. This writer holds main' once the merge's inserts
    /// are done, and `attributes` holds the vectors of the version the merge reads.
    ///
    /// `entry_point_deleted` says whether P, or a graph newer than P, has an entry for main's entry
    /// point. The caller must say, as main' does not show it: its entry point has moved on by now,
    /// and if P wrote the id again, it is live here.
    pub fn connect(
        &mut self,
        attributes: &AttributeStore,
        entry_point_deleted: bool,
    ) -> Result<(), WriteError> {
        let mut linker = Linker::new(attributes, self.options());
        let live = |writer: &Self| {
            let entry_point = writer.graph().entry_point();
            entry_point.filter(|&id| writer.is_live(id))
        };
        if entry_point_deleted || live(self).is_none() {
            self.choose_entry_point(&mut linker)?;
        }
        let Some(entry_point) = live(self) else {
            // No live record: nothing to enter by, nothing to link.
            return Ok(());
        };
        let mut walk = Walk::new(self, entry_point);
        let unmarked = &walk.live - &walk.marked;
        // First those no live record links to: each needs a link anyway, and may lead to others.
        // Then the closed groups.
        for only_stranded in [true, false] {
            for id in &unmarked {
                if !walk.marked.contains(id) && (!only_stranded || self.is_stranded(id)) {
                    let met = self.near(&mut linker, id)?;
                    walk.link(self, id, &met)?;
                }
            }
        }
        Ok(())
    }

    /// The live records a search of main' for `id`'s vector expands, the closest first.
    fn near(
        &self,
        linker: &mut Linker,
        id: u64,
    ) -> Result<Vec<u64>, WriteError> {
        let vector = linker.vector(id).ok_or(WriteError::NoVector(id))?;
        let mut near = linker.expanded(self.graph(), self.newer(), vector);
        near.sort_unstable_by(Candidate::order);
        Ok(near.iter().map(|candidate| candidate.id).collect())
    }

    /// The number that stands for the link at `place` in `host`'s list, as a bit of
    /// [`Walk::through`]. Each host has `max_links` numbers, one for each place. The walk only
    /// appends a link or replaces one where it stands, so a link keeps its number.
    ///
    /// For an M near 2^63 the product wraps, and two links may share a number. That does no harm:
    /// the walk looks a link up only in a full list, and no list is ever that long.
    const fn link_bit(
        &self,
        host: u64,
        place: usize,
    ) -> u64 {
        let max_links = self.graph().max_links() as u64;
        host.wrapping_mul(max_links).wrapping_add(place as u64)
    }
}

/// The walk's state. The file's comment defines marked, used and spare.
struct Walk {
    /// The live records. The walk edits links only, so none is added or removed.
    live: RoaringTreemap,
    /// The marked records.
    marked: RoaringTreemap,
    /// The dead ids it has gone through. All they lead to is marked, and their lists never change,
    /// so each is read once.
    passed: RoaringTreemap,
    /// The used links, each as its [`GraphWriter::link_bit`].
    through: RoaringTreemap,
    /// The last record marked. None of its links is used: a record marked through one would have
    /// been marked later.
    last: u64,
}

impl Walk {
    /// Marks `entry_point`, a live record, and every live record it has a path to.
    fn new(
        writer: &GraphWriter,
        entry_point: u64,
    ) -> Self {
        let mut live = writer.graph().record_set();
        live -= writer.graph().tombstones();
        for graph in writer.newer() {
            live -= graph.record_set();
            live -= graph.tombstones();
        }
        let mut walk = Self {
            live,
            marked: RoaringTreemap::from([entry_point]),
            passed: RoaringTreemap::new(),
            through: RoaringTreemap::new(),
            last: entry_point,
        };
        walk.mark_from(writer, entry_point);
        walk
    }

    /// Marks every unmarked live record that `id`, just marked, has a path to: first those one link
    /// away, then those two away, and so on.
    fn mark_from(
        &mut self,
        writer: &GraphWriter,
        id: u64,
    ) {
        let mut open = RoaringTreemap::from([id]);
        while !open.is_empty() {
            iter_ids(&take(&mut open)).for_each(|host| {
                for (place, link) in writer.iter_links(host).enumerate() {
                    if self.marked.contains(link) {
                        continue;
                    }
                    if self.live.contains(link) {
                        self.mark(link, writer.link_bit(host, place));
                        open.insert(link);
                        continue;
                    }
                    if !self.passed.insert(link) {
                        continue;
                    }
                    for behind in writer.iter_links(link) {
                        if !self.marked.contains(behind) && self.live.contains(behind) {
                            self.mark(behind, writer.link_bit(host, place));
                            open.insert(behind);
                        }
                    }
                }
            });
        }
    }

    /// Marks `id`, which the link whose bit is `link` leads to.
    fn mark(
        &mut self,
        id: u64,
        link: u64,
    ) {
        self.marked.insert(id);
        self.through.insert(link);
        self.last = id;
    }

    /// Links to `id`, an unmarked live record, from a marked one, then marks `id` and what it leads
    /// to. `near` holds the records a search for `id` met, closest first. The file's comment says
    /// which record gets the link.
    fn link(
        &mut self,
        writer: &mut GraphWriter,
        id: u64,
        near: &[u64],
    ) -> Result<(), WriteError> {
        let met = || near.iter().copied().filter(|&id| self.marked.contains(id));
        let max_links = writer.graph().max_links();
        let host = met()
            .find(|&host| writer.iter_links(host).count() < max_links)
            .or_else(|| met().find(|&host| self.spare(writer, host).is_some()))
            .unwrap_or(self.last);
        let mut links = writer.links(host);
        let mut place = links.len();
        if !writer.link_if_room(host, id)? {
            // The last one marked led to no other, so all its links are spare.
            let spare = self.spare(writer, host);
            let link = spare.and_then(|at| Some((at, links.get_mut(at)?)));
            let (at, link) = link.ok_or(WriteError::NoSpareLink(id))?;
            (place, *link) = (at, id);
            writer.set_links(host, &links)?;
        }
        self.mark(id, writer.link_bit(host, place));
        self.mark_from(writer, id);
        Ok(())
    }

    /// The place in `host`'s list of its last spare link, if it has one.
    fn spare(
        &self,
        writer: &GraphWriter,
        host: u64,
    ) -> Option<usize> {
        let places = 0..writer.iter_links(host).count();
        places
            .rev()
            .find(|&place| !self.through.contains(writer.link_bit(host, place)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;
    use std::sync::mpsc::channel;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::delete_step::{CHUNK, DeleteStep};
    use super::super::error::TestResult;
    use super::super::linker::WriteOptions;
    use super::super::search::{SearchOptions, search};
    use super::super::search_graph::VectorSearchGraph;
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

    /// How many links of `before` are gone from `after`.
    fn evicted(
        before: &Lists,
        after: &Lists,
    ) -> usize {
        let pairs = before.iter().zip(after.values());
        let gone =
            pairs.map(|((_, old), new)| old.iter().filter(|link| !new.contains(link)).count());
        gone.sum()
    }

    /// The live ids a query does not find, even when it asks for as many as there are.
    fn missed(
        writer: &GraphWriter,
        attributes: &AttributeStore,
    ) -> TestResult<Vec<u64>> {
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
        let rows = search(&graphs, attributes, options, &vec![1.0; dimension], all)?;
        let found: BTreeSet<u64> = rows.into_iter().map(|row| row.0).collect();
        Ok(writer.live_ids().filter(|id| !found.contains(id)).collect())
    }

    /// A graph where each id is its own vector, a point on a line. M is 1, so a list has room for 3
    /// links. The ids of `dead` have a tombstone in a newer graph, and no vector.
    fn line(
        lists: &[(u64, &[u64])],
        dead: &[u64],
        entry_point: Option<u64>,
    ) -> TestResult<(GraphWriter, AttributeStore)> {
        let mut graph = VectorSearchGraph::new(1);
        for &(id, links) in lists {
            graph.insert_record(id, links)?;
        }
        if let Some(entry_point) = entry_point {
            graph.set_entry_point(entry_point)?;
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
        let writer = GraphWriter::over_main(graph, options(1, 1), &[Arc::new(newer)])?;
        Ok((writer, attributes))
    }

    /// The live record closest to the mean of the live vectors, the lowest id of those as close.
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

    /// On 600 random graphs, `connect` leaves every live record findable (L3, Lean's
    /// `WalkConnects`), and a second run on the same graph gives the same lists (Constraint 18).
    /// The graphs have full lists and lists with room, links to dead ids, and groups that link only
    /// to each other.
    #[test]
    fn every_live_record_is_found_after_the_walk() -> TestResult {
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
                graph.insert_record(id, &links)?;
                if one_in > 0 && rng.random_range(0..one_in) == 0 {
                    // Deleted, or rewritten.
                    if id % 2 == 0 {
                        newer.insert_tombstone(id);
                    } else {
                        newer.insert_record(id, &[])?;
                    }
                } else {
                    // Copies among them.
                    let at = |rng: &mut StdRng| rng.random_range(0..12) as f32;
                    vectors.insert(id, vec![at(&mut rng), at(&mut rng)]);
                }
            }
            if rng.random_range(0..4) > 0 {
                graph.set_entry_point(first + rng.random_range(0..count))?;
            }
            let (attributes, newer) = (store(&vectors), [Arc::new(newer)]);
            let open = || GraphWriter::over_main(graph.clone(), options(2, 1), &newer);
            let deleted = rng.random_range(0..2) > 0;
            let mut writer = open()?;
            stranded += missed(&writer, &attributes)?.len();
            writer.connect(&attributes, deleted)?;
            assert_eq!(missed(&writer, &attributes)?, [], "seed {seed}");
            let live = |writer: &GraphWriter| {
                let entry_point = writer.graph().entry_point();
                entry_point.filter(|&id| writer.is_live(id))
            };
            let kept = live(&open()?).filter(|_| !deleted);
            let expected = kept.or_else(|| middle(&writer, &vectors));
            assert_eq!(live(&writer), expected, "seed {seed}");

            let (before, after) = (lists(&open()?), lists(&writer));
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
            let mut again = open()?;
            again.connect(&attributes, deleted)?;
            assert_eq!(lists(&again), after, "seed {seed}: another run");
            // Nothing is left to do: a second walk changes nothing.
            writer.connect(&attributes, deleted)?;
            assert_eq!(lists(&writer), after, "seed {seed}: a second walk");
        }
        assert!(stranded > 1_000 && gave_up > 1_000, "{stranded}, {gave_up}");
        Ok(())
    }

    /// Inserts alone leave some records unreachable: here with 100 copies of each vector at M 8 and
    /// 16, and with unique vectors at M 2 to 4. The walk makes them all findable (Constraint 15).
    #[test]
    fn what_inserts_leave_unreachable_is_found_after_the_walk() -> TestResult {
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
            let mut writer = GraphWriter::over_main(graph, options(32, m), &[])?;
            for id in 0..4_000 {
                writer.insert(&attributes, id)?;
            }
            stranded.push(missed(&writer, &attributes)?.len());
            writer.connect(&attributes, false)?;
            assert_eq!(missed(&writer, &attributes)?, [], "M {m}, {distinct:?}");
        }
        println!("unreachable before the walk, by shape: {stranded:?}");
        assert!(stranded.iter().all(|&count| count > 0), "{stranded:?}");
        Ok(())
    }

    /// A whole merge, step by step. The delete step takes out what P deleted (0, 5, 10 and so on,
    /// and main's entry point) or rewrote, the insert rounds put P's records in, and `connect` ends
    /// it. A graph newer than P has deleted 2, 52, 102 and so on, whose vectors are gone.
    #[test]
    fn the_walk_ends_a_merge_after_the_delete_step_and_the_rounds() -> TestResult {
        let mut stranded = 0;
        for (m, distinct) in [(8, 40), (3, 3_200)] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut random =
                || -> Vec<f32> { (0..32).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let copied: Vec<Vec<f32>> = (0..distinct).map(|_| random()).collect();
            let mut vectors: BTreeMap<u64, Vec<f32>> =
                (0..3_200).zip(copied.iter().cycle().cloned()).collect();
            let (all, options) = (store(&vectors), options(32, m));
            let write = |ids: &mut dyn Iterator<Item = u64>| -> TestResult<_> {
                let graph = VectorSearchGraph::new(m as u64);
                let mut writer = GraphWriter::over_main(graph, options, &[])?;
                for id in ids {
                    writer.insert(&all, id)?;
                }
                Ok(writer)
            };
            let mut main = write(&mut (0..3_000))?;
            main.connect(&all, false)?;
            let main = main.graph().clone();
            let entry_point = main.entry_point().unwrap();
            // P rewrote 1, 11, 21 and so on up to 591, and added 3,000 to 3,199.
            let pending = write(&mut (1..600).step_by(10).chain(3_000..3_200))?;
            let pending = pending.graph().clone();
            let mut deleted = RoaringTreemap::from_iter((0..3_000).step_by(5));
            deleted.insert(entry_point);
            let newer_ids = RoaringTreemap::from_iter((2..3_000).step_by(50));
            let mut newer = VectorSearchGraph::new(m as u64);
            newer.insert_tombstones(&newer_ids);
            // Every record of P keeps its vector, also main's entry point if P rewrote it.
            let gone = (&deleted | &newer_ids) - pending.record_set();
            vectors.retain(|&id, _| !gone.contains(id));
            let attributes = store(&vectors);

            deleted |= pending.record_set();
            let (step, linkers) = DeleteStep::new(&main, options, deleted, newer_ids)?;
            let (sender, receiver) = channel();
            let (spawn, merge_attributes) = (test_spawn(4), attributes.clone());
            let rounds_spawn = Arc::clone(&spawn);
            let insert = move |next: Result<_, _>| {
                let newer = [Arc::new(newer)];
                let done = move |main| _ = sender.send(main);
                match next.and_then(|next| GraphWriter::over_main(next, options, &newer)) {
                    Ok(main) => {
                        main.insert_pending(
                            pending,
                            merge_attributes,
                            rounds_spawn,
                            Box::new(done),
                        );
                    }
                    Err(error) => done(Err(error)),
                }
            };
            let main = Arc::new(main);
            step.run(linkers, &spawn, main, attributes.clone(), CHUNK, insert);
            let mut main = receiver.recv()??;

            assert!(main.live_ids().eq(vectors.keys().copied()));
            stranded += missed(&main, &attributes)?.len();
            main.connect(&attributes, true)?;
            assert_eq!(missed(&main, &attributes)?, [], "M {m}");
            assert_eq!(main.graph().entry_point(), middle(&main, &vectors));
        }
        println!("unreachable before the walk that ends a merge: {stranded}");
        assert!(stranded > 0);
        Ok(())
    }

    /// A walk that cannot go on says why: 9 has no vector to search for, or no link of the last
    /// record marked, whose list is full, is spare.
    #[test]
    fn a_walk_that_cannot_go_on_says_why() -> TestResult {
        let graph: [(u64, &[u64]); 5] = [
            (0, &[1, 2, 3]),
            (1, &[]),
            (2, &[]),
            (3, &[0, 1, 2]),
            (9, &[]),
        ];
        let (mut writer, mut attributes) = line(&graph, &[], Some(0))?;
        let mut walk = Walk::new(&writer, 0);
        walk.through.insert_range(0..100);
        let linked = walk.link(&mut writer, 9, &[]);
        assert_eq!(linked, Err(WriteError::NoSpareLink(9)));
        attributes.remove_all(&RoaringTreemap::from_iter([9]));
        let connected = writer.connect(&attributes, false);
        assert_eq!(connected, Err(WriteError::NoVector(9)));
        Ok(())
    }

    /// The search met 8, 1, 2 and 3, in that order. 8 is not marked and 1 is full, so 2 gets the
    /// link to 9.
    #[test]
    fn a_link_goes_to_the_closest_marked_record_with_room() -> TestResult {
        let graph: [(u64, &[u64]); 7] = [
            (0, &[1, 2, 3]),
            (1, &[0, 2, 3]),
            (2, &[0]),
            (3, &[0]),
            (8, &[7]),
            (7, &[8]),
            (9, &[]),
        ];
        let (mut writer, _) = line(&graph, &[], Some(0))?;
        let mut walk = Walk::new(&writer, 0);
        walk.link(&mut writer, 9, &[8, 1, 2, 3])?;
        assert_eq!(writer.links(8), [7]);
        assert_eq!(writer.links(1), [0, 2, 3]);
        assert_eq!(writer.links(2), [0, 9]);
        Ok(())
    }

    /// Every list is full but 9's. The walk marked 1, 2 and 3 through 0's links, so 0 has no spare
    /// link and never gets the link to 9, even when it is the closest.
    #[test]
    fn a_record_that_led_to_all_its_links_gives_none_up() -> TestResult {
        let graph: [(u64, &[u64]); 5] = [
            (0, &[1, 2, 3]),
            (1, &[2, 3, 0]),
            (2, &[1, 3, 0]),
            (3, &[1, 2, 0]),
            (9, &[]),
        ];
        // 2 is the next closest: its last link is replaced.
        let (mut writer, attributes) = line(&graph, &[], Some(0))?;
        let mut walk = Walk::new(&writer, 0);
        walk.link(&mut writer, 9, &[0, 2, 1])?;
        assert_eq!(writer.links(0), [1, 2, 3]);
        assert_eq!(writer.links(2), [1, 3, 9]);
        assert_eq!(missed(&writer, &attributes)?, []);
        // 3, the last record marked, now has room. The search met 1, so 1 still gets the link, in
        // place of a spare one.
        let mut roomy = graph;
        roomy[3].1 = &[0];
        let (mut writer, attributes) = line(&roomy, &[], Some(0))?;
        let mut walk = Walk::new(&writer, 0);
        assert_eq!(walk.last, 3);
        walk.link(&mut writer, 9, &[1])?;
        assert_eq!([writer.links(1), writer.links(3)], [vec![2, 3, 9], vec![0]]);
        assert_eq!(missed(&writer, &attributes)?, []);
        // If the search met only 0, or nothing, the last record marked gets the link.
        for near in [&[0][..], &[]] {
            let (mut writer, attributes) = line(&graph, &[], Some(0))?;
            let mut walk = Walk::new(&writer, 0);
            walk.link(&mut writer, 9, near)?;
            assert_eq!(writer.links(0), [1, 2, 3]);
            assert_eq!(writer.links(3), [1, 2, 9]);
            assert_eq!(missed(&writer, &attributes)?, []);
        }
        Ok(())
    }

    /// 7 and 8 are dead. The only path to 4 is through 7, so 0's link to 7 is used and must stay. 8
    /// leads only to 0, which is marked already, so 0's link to 8 is spare.
    #[test]
    fn a_dead_link_the_walk_went_through_is_not_given_up() -> TestResult {
        let graph = |of_0: &'static [u64]| -> [(u64, &'static [u64]); 5] {
            [(0, of_0), (4, &[0]), (7, &[4]), (8, &[0]), (9, &[])]
        };
        // 20 has no record. It only fills 0's list, and the link to it is spare.
        for (of_0, after) in [(&[20, 8, 7][..], [20, 9, 7]), (&[8, 7, 20], [8, 7, 9])] {
            let (mut writer, attributes) = line(&graph(of_0), &[7, 8], Some(0))?;
            assert_eq!(missed(&writer, &attributes)?, [9]);
            let mut walk = Walk::new(&writer, 0);
            walk.link(&mut writer, 9, &[0])?;
            assert_eq!(writer.links(0), after);
            assert_eq!(missed(&writer, &attributes)?, []);
        }
        Ok(())
    }

    /// Neither the walk nor the choice of the entry point lists every id: for the 40,000 records
    /// here, that list alone would take 320,000 bytes. (M is 1, where the used links take less than
    /// from M 8 on.)
    #[test]
    fn the_walk_and_the_entry_point_keep_no_list_of_ids() -> TestResult {
        let ids = 0..40_000;
        let attributes = store(&ids.clone().map(|id| (id, vec![id as f32])).collect());
        let mut graph = VectorSearchGraph::new(1);
        for id in ids {
            graph.insert_record(id, &[(id + 1) % 40_000, id * 7 % 40_000])?;
        }
        let mut writer = GraphWriter::over_main(graph, options(1, 1), &[])?;
        let count = counting_allocator::start();
        let walk = Walk::new(&writer, 0);
        assert_eq!(walk.marked.len(), 40_000);
        assert!(count.peak_bytes() < 80_000, "{}", count.peak_bytes());
        drop((walk, count));
        let count = counting_allocator::start();
        writer.choose_entry_point(&mut Linker::new(&attributes, writer.options()))?;
        assert!(count.peak_bytes() < 160_000, "{}", count.peak_bytes());
        // The mean is 19,999.5. 19,999 and 20,000 are as close, and the lower id is chosen.
        assert_eq!(writer.graph().entry_point(), Some(19_999));
        Ok(())
    }

    /// 5 links to 4, and 4 to 3, but nothing links to 5. If 5 goes first, one new link gives all
    /// three a path. If 3 went first, they would need three. Nothing links to 6 either, but it is
    /// deleted, and gets no link.
    #[test]
    fn a_record_with_no_incoming_link_goes_first() -> TestResult {
        let graph: [(u64, &[u64]); 7] = [
            (2, &[1]),
            (1, &[2]),
            (3, &[]),
            (4, &[3]),
            (5, &[4]),
            (0, &[1]),
            (6, &[]),
        ];
        let (mut writer, attributes) = line(&graph, &[], Some(2))?;
        writer.insert_tombstone(6)?;
        let before: usize = lists(&writer).values().map(Vec::len).sum();
        writer.connect(&attributes, false)?;
        assert_eq!(missed(&writer, &attributes)?, []);
        // Nothing links to 0 either. Each of the two gets one link, from the closest marked record.
        assert_eq!(writer.graph().entry_point(), Some(2));
        assert_eq!([writer.links(2), writer.links(1)], [[1, 5], [2, 0]]);
        let after: usize = lists(&writer).values().map(Vec::len).sum();
        assert_eq!(after, before + 2);
        Ok(())
    }

    /// Main's entry point is 0. The record closest to the mean is 4.
    #[test]
    fn mains_entry_point_stays_unless_the_merge_deleted_it() -> TestResult {
        let links: Vec<Vec<u64>> = (0..9).map(|id| vec![(id + 1) % 9, (id + 8) % 9]).collect();
        let graph: Vec<(u64, &[u64])> = (0..).zip(links.iter().map(|links| &links[..])).collect();
        let (mut writer, attributes) = line(&graph, &[], Some(0))?;
        writer.connect(&attributes, false)?;
        assert_eq!(writer.graph().entry_point(), Some(0));

        // Deleting 0 moves the entry point to 0's first link, 1. Then `connect` chooses 4, the
        // lower of the two closest to the mean of 1 to 8.
        let (mut writer, attributes) = line(&graph, &[], Some(0))?;
        writer.insert_tombstone(0)?;
        assert_eq!(writer.graph().entry_point(), Some(1));
        writer.connect(&attributes, true)?;
        assert_eq!(writer.graph().entry_point(), Some(4));
        assert_eq!(missed(&writer, &attributes)?, []);

        // Deleted, then written again: 0 is live, but `connect` still chooses.
        let (mut writer, attributes) = line(&graph, &[], Some(0))?;
        writer.insert_tombstone(0)?;
        writer.insert(&attributes, 0)?;
        writer.connect(&attributes, true)?;
        assert_eq!(writer.graph().entry_point(), Some(4));
        assert_eq!(missed(&writer, &attributes)?, []);

        // Main has no entry point: `connect` chooses one.
        let (mut writer, attributes) = line(&graph, &[], None)?;
        writer.connect(&attributes, false)?;
        assert_eq!(writer.graph().entry_point(), Some(4));
        Ok(())
    }

    /// At the largest M a CREATE takes, `link_bit` wraps. No list is ever full, so the walk still
    /// works.
    #[test]
    fn the_walk_takes_the_largest_m() -> TestResult {
        let vectors: BTreeMap<u64, Vec<f32>> = (0..9).map(|id| (id, vec![id as f32])).collect();
        let attributes = store(&vectors);
        let mut graph = VectorSearchGraph::new(i64::MAX as u64);
        for id in 0..9 {
            graph.insert_record(id, &[(id + 3) % 9])?;
        }
        graph.set_entry_point(4)?;
        let options = WriteOptions {
            m: i64::MAX as usize,
            ..options(1, 1)
        };
        let mut writer = GraphWriter::over_main(graph, options, &[])?;
        assert_eq!(missed(&writer, &attributes)?, [0, 2, 3, 5, 6, 8]);
        writer.connect(&attributes, false)?;
        assert_eq!(missed(&writer, &attributes)?, []);
        Ok(())
    }

    /// With no live record there is no entry point to choose, and `connect` changes nothing.
    #[test]
    fn a_graph_with_no_live_record_stays_as_it_is() -> TestResult {
        for (graph, dead) in [(&[][..], &[][..]), (&[(1, &[2][..]), (2, &[])], &[1, 2])] {
            let (mut writer, attributes) = line(graph, dead, None)?;
            let before = lists(&writer);
            writer.connect(&attributes, false)?;
            assert_eq!(lists(&writer), before);
            assert_eq!(writer.graph().entry_point(), None);
        }
        Ok(())
    }
}
