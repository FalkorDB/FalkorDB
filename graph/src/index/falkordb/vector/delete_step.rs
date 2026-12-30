//! The merge's delete step (#4316; #4030, "The merge", step 1).
//!
//! The merge combines main with the oldest sealed P into a new main, main'. This step starts main':
//! a copy of main without the records P deleted or rewrote, with every list that linked to them
//! repaired. (A rewritten record comes back later in the merge, from P.)
//!
//! Terms used in this file:
//! - **dead**: a record of main that P deleted or rewrote. Its vector is never read.
//! - **kept**: every other record of main.
//! - **affected**: a kept record whose list links to a dead one. Only these lists change.
//! - **newer**: an id that a graph newer than P has an entry for. Its vector at the merge's version
//!   may not be the one main linked it by, or may be gone, so no distance to it is measured.
//! - **scored**: kept and not newer: a record the step may measure distances to.
//!
//! **The repair** is [`Linker::repair_links`]' rule, applied to each dead record d, from two sides:
//! 1. each affected record that links to d gains the 3 of d's scored links closest to it;
//! 2. each of d's scored links joins the lists of the 3 scored records linking to d closest to it.
//!
//! An affected list keeps its kept links in order and drops its dead ones. Then, for each dead link
//! in turn, it appends side 1's links (closest first) and side 2's (in d's order), skipping any it
//! holds. It is pruned only if it then holds more than [`VectorSearchGraph::max_links`] (⌈1.1R⌉).
//! The prune weighs scored links only; the newer links follow, while there is room, lowest id
//! first. A newer record's own list only drops its dead links: it gains none.
//!
//! **In chunks.** The step makes two passes. The first reads main for each dead record: the records
//! that link to it ([`Linkers`]) and side 2's choices ([`Joins`]). The second computes the affected
//! lists, at most [`CHUNK`] at a time, and writes each chunk into main' before the next starts. A
//! list depends only on main and the first pass, never on main', so neither the chunk size nor the
//! number of threads changes main' (Constraint 18).

use std::mem::take;
use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use roaring::RoaringTreemap;

use super::error::WriteError;
use super::linker::{Linker, WriteOptions};
use super::search_graph::VectorSearchGraph;
use crate::graph::attribute_store::AttributeStore;
use crate::index::falkordb::online_build::{Workers, fan_out};

/// The most affected lists the second pass computes before writing them into main'.
pub const CHUNK: usize = 20_000;

/// The step: the dead and affected records, found from main's lists before any distance.
pub struct DeleteStep {
    options: WriteOptions,
    deleted: RoaringTreemap,
    newer: RoaringTreemap,
    /// The dead records, ascending. A dead record's index here indexes [`Linkers`] and the joins.
    dead: Vec<u64>,
    /// The affected records.
    affected: RoaringTreemap,
}

/// For each dead record d, the scored records that link to d: side 2's candidates. Only the first
/// pass reads them.
pub struct Linkers {
    /// The linkers of the dead record at position `i` are `ids[starts[i]..starts[i + 1]]`.
    starts: Vec<usize>,
    /// Every dead record's linkers, one record after the other, each record's ascending.
    ids: Vec<u64>,
}

impl Linkers {
    /// The linkers of the dead record at position `dead_index`; `None` past the last one.
    fn of(
        &self,
        dead_index: usize,
    ) -> Option<&[u64]> {
        let start = *self.starts.get(dead_index)?;
        let end = *self.starts.get(dead_index + 1)?;
        self.ids.get(start..end)
    }
}

/// Side 2's choices for one dead record d: for each of d's scored links, in d's order, the linkers
/// whose lists it joins, up to 3, closest first. `counts[k]` says how many the k-th link joins, and
/// `linkers` holds them all, link after link.
struct Joins {
    counts: Box<[u8]>,
    linkers: Box<[u64]>,
}

impl DeleteStep {
    /// The first pass's scan, from `main`'s lists alone (no vector is read): the dead and affected
    /// records, and each dead record's [`Linkers`]. `deleted` holds the ids P deleted or rewrote,
    /// `newer` the newer ids. `options.m` must be main's M, and each link in main must point at one
    /// of its records, as each merge leaves main.
    ///
    /// # Errors
    /// If `main` holds a tombstone: a merge leaves main with none.
    pub fn new(
        main: &VectorSearchGraph,
        options: WriteOptions,
        deleted: RoaringTreemap,
        newer: RoaringTreemap,
    ) -> Result<(Self, Linkers), WriteError> {
        if main.tombstone_count() > 0 {
            return Err(WriteError::MainHasTombstone);
        }
        let records = main.record_set();
        // A list: `list` finds a dead record's position by binary search, once per dead link.
        let dead: Vec<u64> = (&records & &deleted).iter().collect();
        let kept = records - &deleted;
        // (dead record, a scored record that links to it). A newer record is affected, but it is
        // no candidate for side 2, so its pairs are taken back.
        let mut pairs = Vec::new();
        let mut affected = RoaringTreemap::new();
        for id in &kept {
            let before = pairs.len();
            let dead_links = main.iter_links(id).filter(|&link| deleted.contains(link));
            pairs.extend(dead_links.map(|link| (link, id)));
            if pairs.len() > before {
                affected.insert(id);
                if newer.contains(id) {
                    pairs.truncate(before);
                }
            }
        }
        pairs.sort_unstable();
        let mut linkers = Linkers {
            starts: Vec::with_capacity(dead.len() + 1),
            ids: Vec::with_capacity(pairs.len()),
        };
        let mut pairs = pairs.into_iter().peekable();
        for &id in &dead {
            linkers.starts.push(linkers.ids.len());
            while let Some((_, linker)) = pairs.next_if(|pair| pair.0 == id) {
                linkers.ids.push(linker);
            }
        }
        linkers.starts.push(linkers.ids.len());
        let step = Self {
            options,
            deleted,
            newer,
            dead,
            affected,
        };
        Ok((step, linkers))
    }

    /// Whether the step may measure a distance to `id`: whether it is scored, kept and not newer.
    fn can_measure(
        &self,
        id: u64,
    ) -> bool {
        !self.deleted.contains(id) && !self.newer.contains(id)
    }

    /// The dead record `id`'s scored links, in its list's order.
    fn scored_links(
        &self,
        main: &VectorSearchGraph,
        id: u64,
    ) -> Vec<u64> {
        main.iter_links(id)
            .filter(|&link| self.can_measure(link))
            .collect()
    }

    /// The first pass's distances: side 2's choices ([`Joins`]) for the dead records at `range`, in
    /// order. Each scored link of a dead record chooses the 3 of the record's linkers closest to it.
    fn joins(
        &self,
        linkers: &Linkers,
        main: &VectorSearchGraph,
        attributes: &AttributeStore,
        range: Range<usize>,
    ) -> Result<Vec<Joins>, WriteError> {
        let mut linker = Linker::new(attributes, self.options);
        let choose = |(dead_index, &dead): (usize, &u64)| {
            let its_linkers = linkers.of(dead_index);
            let its_linkers = its_linkers.ok_or(WriteError::OtherLinkers(dead))?;
            let (mut counts, mut chosen) = (Vec::new(), Vec::new());
            for link in self.scored_links(main, dead) {
                let mut count = 0;
                for joined in linker.closest(link, its_linkers) {
                    chosen.push(joined);
                    count += 1;
                }
                counts.push(count);
            }
            Ok(Joins {
                counts: counts.into(),
                linkers: chosen.into(),
            })
        };
        let dead = self.dead.iter().enumerate().skip(range.start);
        dead.take(range.len()).map(choose).collect()
    }

    /// The second pass, for the affected records `owners`: their new lists, in order. `joins`
    /// holds every dead record's side 2 choices, by its index in `dead`.
    fn lists(
        &self,
        joins: &[Joins],
        main: &VectorSearchGraph,
        attributes: &AttributeStore,
        owners: &[u64],
    ) -> Result<Vec<Vec<u64>>, WriteError> {
        let mut linker = Linker::new(attributes, self.options);
        owners
            .iter()
            .map(|&id| self.list(&mut linker, joins, main, id))
            .collect()
    }

    /// The new list of the affected record `owner`, built as the module docs describe: its kept
    /// links, then what each dead link brings, pruned if it overflows.
    fn list(
        &self,
        linker: &mut Linker,
        joins: &[Joins],
        main: &VectorSearchGraph,
        owner: u64,
    ) -> Result<Vec<u64>, WriteError> {
        let (dead_links, mut list): (Vec<u64>, Vec<u64>) = main
            .iter_links(owner)
            .partition(|&id| self.deleted.contains(id));
        if self.newer.contains(owner) {
            return Ok(list);
        }
        // Appends `link` unless the list holds it; `closest` never offers `owner` itself.
        let mut add = |link: u64| {
            if !list.contains(&link) {
                list.push(link);
            }
        };
        for dead in dead_links {
            let dead_index = self.dead.binary_search(&dead).ok();
            let joins = dead_index.and_then(|index| joins.get(index));
            let Joins { counts, linkers } = joins.ok_or(WriteError::NoRecord(dead))?;
            let links = self.scored_links(main, dead);
            // Side 1: the dead record's scored links closest to `owner`.
            linker.closest(owner, &links).into_iter().for_each(&mut add);
            // Side 2: each of its scored links that chose `owner` among its 3 closest linkers.
            let mut rest = &linkers[..];
            for (&link, &count) in links.iter().zip(counts) {
                let (these, after) = rest.split_at(rest.len().min(count.into()));
                rest = after;
                if these.contains(&owner) {
                    add(link);
                }
            }
        }
        if list.len() <= main.max_links() {
            return Ok(list);
        }
        // The prune weighs scored links only. The list never holds `owner`, so neither do the
        // prune's candidates, as `Linker::prune` requires.
        let (mut unscored, scored): (Vec<u64>, Vec<u64>) =
            list.into_iter().partition(|&id| self.newer.contains(id));
        // The list overflowed, so it gained links, which only an owner with a vector does.
        let vector = linker.vector(owner).ok_or(WriteError::NoVector(owner))?;
        let candidates = linker.candidates(vector, &scored);
        let mut links = linker.prune(owner, candidates).into_vec();
        // The newer links follow, while there is room, lowest id first; the rest are dropped.
        unscored.sort_unstable();
        let room = main.max_links().saturating_sub(links.len());
        links.extend(unscored.into_iter().take(room));
        Ok(links)
    }

    /// Main' before any list is written: a copy of main, sharing its blocks until one is edited,
    /// without the dead records. If the entry point was dead, the old entry point's first scored
    /// link takes over, or else the first scored record, or else the first record.
    fn start(
        &self,
        main: &VectorSearchGraph,
    ) -> Result<VectorSearchGraph, WriteError> {
        let mut next = main.clone();
        for &id in &self.dead {
            next.remove_record(id)?;
        }
        if next.entry_point().is_none()
            && let Some(old) = main.entry_point()
        {
            let entry_point = main
                .iter_links(old)
                .find(|&id| self.can_measure(id))
                .or_else(|| next.record_ids().find(|&id| self.can_measure(id)))
                .or_else(|| next.record_ids().next());
            if let Some(entry_point) = entry_point {
                next.set_entry_point(entry_point)?;
            }
        }
        Ok(next)
    }

    /// Runs the step, on this thread and the build pool's: side 2's choices for every dead record,
    /// then the affected lists `chunk` at a time, each chunk written into main' before the next
    /// starts. Gives main'. `attributes` is the store at the merge's version (a clone shares it).
    ///
    /// # Errors
    /// [`WriteError::NotWanted`] once `workers` says so, before the next chunk. Any other is a bug.
    pub fn run(
        mut self,
        linkers: Linkers,
        workers: &Workers<'_>,
        main: Arc<VectorSearchGraph>,
        attributes: AttributeStore,
        chunk: usize,
    ) -> Result<VectorSearchGraph, WriteError> {
        let dead = self.dead.len();
        let affected = take(&mut self.affected);

        let pass = FirstPass {
            step: self,
            linkers,
            main,
            attributes,
        };
        let done = fan_out(&workers.spawn, pass, dead, |pass, range| {
            pass.step
                .joins(&pass.linkers, &pass.main, &pass.attributes, range)
        });
        let (pass, joins_per_task) = done.ok_or(WriteError::TaskLost)?;
        // The second pass does not read them.
        drop(pass.linkers);
        let mut joins = Vec::with_capacity(dead);
        for task in joins_per_task {
            joins.extend(task?);
        }

        let mut next = pass.step.start(&pass.main)?;
        let mut pass = SecondPass {
            step: pass.step,
            joins,
            main: pass.main,
            attributes: pass.attributes,
            owners: Vec::new(),
        };
        let mut affected = affected.into_iter();
        loop {
            pass.owners = affected.by_ref().take(chunk.max(1)).collect();
            let owners = pass.owners.len();
            if owners == 0 {
                return Ok(next);
            }
            if !(workers.is_wanted)() {
                return Err(WriteError::NotWanted);
            }
            let done = fan_out(&workers.spawn, pass, owners, |pass, range| {
                let owners = &pass.owners[range];
                pass.step
                    .lists(&pass.joins, &pass.main, &pass.attributes, owners)
            });
            let (after, lists_per_task) = done.ok_or(WriteError::TaskLost)?;
            pass = after;
            next.set_lists(&pass.owners, lists_per_task.into_iter().flatten_ok())?;
        }
    }
}

impl VectorSearchGraph {
    /// Writes into this graph, main', the lists [`DeleteStep::lists`] gave for `owners`, in order.
    fn set_lists(
        &mut self,
        owners: &[u64],
        lists: impl IntoIterator<Item = Result<Vec<u64>, WriteError>>,
    ) -> Result<(), WriteError> {
        for (&id, list) in owners.iter().zip(lists) {
            self.set_links(id, &list?)?;
        }
        Ok(())
    }
}

/// What the first pass's tasks read.
struct FirstPass {
    step: DeleteStep,
    linkers: Linkers,
    main: Arc<VectorSearchGraph>,
    attributes: AttributeStore,
}

/// What the second pass's tasks read.
struct SecondPass {
    step: DeleteStep,
    /// Every dead record's side 2 choices, by its index in [`DeleteStep::dead`].
    joins: Vec<Joins>,
    main: Arc<VectorSearchGraph>,
    attributes: AttributeStore,
    /// The chunk's affected records.
    owners: Vec<u64>,
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::time::Instant;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::error::TestResult;
    use super::super::insert::GraphWriter;
    use super::*;
    use crate::graph::shared_vector::SharedVector;
    use crate::graph::shared_vector::counting_allocator;
    use crate::index::falkordb::online_build::{Spawn, test_spawn};
    use crate::runtime::value::Value;
    use crate::vector_kernels::Metric::{self, Cosine, Euclidean};

    const ATTRIBUTE: u16 = 3;

    const fn options(
        metric: Metric,
        dimension: usize,
        m: usize,
    ) -> WriteOptions {
        WriteOptions {
            metric,
            dimension,
            attribute: ATTRIBUTE,
            m,
            l_build: 2 * m,
        }
    }

    /// Sets these vectors in `attributes`.
    fn set_vectors(
        attributes: &mut AttributeStore,
        vectors: &[(u64, Vec<f32>)],
    ) {
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        let values: Vec<Value> = vectors
            .iter()
            .map(|v| Value::VecF32(SharedVector::new(&v.1)))
            .collect();
        attributes
            .insert_attrs_rows(&ids, &[ATTRIBUTE], &values)
            .unwrap();
    }

    /// A main of these lists, entry point `entry_point`, whose ids are points on a line.
    fn line(
        m: u64,
        lists: &[(u64, f32, &[u64])],
        entry_point: u64,
    ) -> TestResult<(VectorSearchGraph, AttributeStore)> {
        let mut main = VectorSearchGraph::new(m);
        let mut attributes = AttributeStore::new();
        for &(id, at, links) in lists {
            main.insert_record(id, links)?;
            set_vectors(&mut attributes, &[(id, vec![at])]);
        }
        main.set_entry_point(entry_point)?;
        Ok((main, attributes))
    }

    fn ids(ids: &[u64]) -> RoaringTreemap {
        ids.iter().copied().collect()
    }

    fn list(
        graph: &VectorSearchGraph,
        id: u64,
    ) -> Vec<u64> {
        graph.iter_links(id).collect()
    }

    /// Every record's list, in order, and the entry point.
    fn shape(graph: &VectorSearchGraph) -> (Vec<(u64, Vec<u64>)>, Option<u64>) {
        let lists = graph.record_ids().map(|id| (id, list(graph, id))).collect();
        (lists, graph.entry_point())
    }

    /// The step on the pool `spawn`, in chunks of `chunk`.
    fn run(
        spawn: &Spawn,
        main: &VectorSearchGraph,
        attributes: &AttributeStore,
        options: WriteOptions,
        deleted: &RoaringTreemap,
        newer: &RoaringTreemap,
        chunk: usize,
    ) -> TestResult<VectorSearchGraph> {
        let (step, linkers) = DeleteStep::new(main, options, deleted.clone(), newer.clone())?;
        let (main, attributes) = (Arc::new(main.clone()), attributes.clone());
        let workers = Workers::on(Arc::clone(spawn));
        Ok(step.run(linkers, &workers, main, attributes, chunk)?)
    }

    /// The step as #4030 states it: `repair_links` per dead record, all lists at once.
    fn reference(
        main: &VectorSearchGraph,
        attributes: &AttributeStore,
        options: WriteOptions,
        deleted: &RoaringTreemap,
        newer: &RoaringTreemap,
    ) -> TestResult<VectorSearchGraph> {
        let mut linker = Linker::new(attributes, options);
        let scored = |id: u64| !deleted.contains(id) && !newer.contains(id);
        let (dead, kept): (Vec<u64>, Vec<u64>) =
            main.record_ids().partition(|&id| deleted.contains(id));
        let mut repairs = BTreeMap::new();
        for &id in &dead {
            let links_to = |&of: &u64| !newer.contains(of) && list(main, of).contains(&id);
            let linkers: Vec<u64> = kept.iter().copied().filter(links_to).collect();
            let links: Vec<u64> = main.iter_links(id).filter(|&link| scored(link)).collect();
            repairs.insert(id, linker.repair_links(&linkers, &links));
        }
        let mut next = main.clone();
        for &id in &dead {
            next.remove_record(id)?;
        }
        for &owner in &kept {
            let old = list(main, owner);
            if !old.iter().any(|&id| deleted.contains(id)) {
                continue;
            }
            let mut new: Vec<u64> = old
                .iter()
                .copied()
                .filter(|&id| !deleted.contains(id))
                .collect();
            if !newer.contains(owner) {
                for id in old.iter().filter(|&&id| deleted.contains(id)) {
                    for &(_, link) in repairs[id].iter().filter(|pair| pair.0 == owner) {
                        if link != owner && !new.contains(&link) {
                            new.push(link);
                        }
                    }
                }
            }
            if new.len() > main.max_links() {
                let vector = linker.vector(owner).unwrap();
                let candidates: Vec<u64> = new.iter().copied().filter(|&id| scored(id)).collect();
                let candidates = linker.candidates(vector, &candidates);
                let mut links = linker.prune(owner, candidates).into_vec();
                let mut unscored: Vec<u64> =
                    new.into_iter().filter(|&id| newer.contains(id)).collect();
                unscored.sort_unstable();
                unscored.truncate(main.max_links() - links.len());
                links.extend(unscored);
                new = links;
            }
            next.set_links(owner, &new)?;
        }
        if let Some(old) = main.entry_point().filter(|&id| deleted.contains(id)) {
            let near = main.iter_links(old).find(|&id| scored(id));
            let any = kept.iter().copied().find(|&id| scored(id));
            if let Some(id) = near.or(any).or_else(|| kept.first().copied()) {
                next.set_entry_point(id)?;
            }
        }
        Ok(next)
    }

    /// Checks main' `next` against `main`: #4316's `DeleteStep` claim, and the list invariants.
    fn check(
        main: &VectorSearchGraph,
        next: &VectorSearchGraph,
        deleted: &RoaringTreemap,
        newer: &RoaringTreemap,
    ) {
        assert_eq!(next.tombstone_count(), 0);
        let kept = main.record_ids().filter(|&id| !deleted.contains(id));
        assert!(kept.eq(next.record_ids()), "the kept records, and no other");
        for id in next.record_ids() {
            let (old, new) = (list(main, id), list(next, id));
            assert!(new.len() <= next.max_links(), "{id}");
            let mut distinct = new.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), new.len(), "{id} links twice to one");
            for &link in &new {
                assert_ne!(link, id, "{id} links to itself");
                assert!(next.links(link).is_some(), "{id} links to {link}, deleted");
                let gained = !old.contains(&link);
                assert!(
                    !(gained && newer.contains(link)),
                    "{id} gained {link}, newer"
                );
                assert!(
                    !(gained && newer.contains(id)),
                    "{id}, newer, gained {link}"
                );
            }
            if !old.iter().any(|&link| deleted.contains(link)) {
                assert_eq!(new, old, "{id} lost no link, so its list stays");
            }
        }
        if next.record_count() > 0 {
            assert!(next.links(next.entry_point().unwrap()).is_some());
        }
    }

    /// The dead 5 is linked from 0, 1, 10 and 13 and links to 6, 0, 7, 8 and 20, with vectors on a
    /// line. Each affected list keeps its kept links, then takes the 3 of 5's links closest to it
    /// (side 1), then each of 5's links that chose it among its 3 closest linkers (side 2).
    #[test]
    fn a_dead_record_gives_each_linker_its_closest_links_and_each_link_its_closest_linkers()
    -> TestResult {
        let lists: [(u64, f32, &[u64]); 10] = [
            (0, 0.0, &[5]),
            (1, 1.0, &[5, 0]),
            (5, 5.0, &[6, 0, 7, 8, 20]),
            (6, 6.2, &[]),
            (7, 7.1, &[]),
            (8, 8.3, &[]),
            (10, 10.0, &[5]),
            (13, 13.5, &[5, 10]),
            (20, 20.0, &[]),
            (30, 30.0, &[20]),
        ];
        let (main, mut attributes) = line(4, &lists, 5)?;
        attributes.remove_all(&ids(&[5]));
        let (deleted, newer) = (ids(&[5]), ids(&[]));
        let options = options(Euclidean, 1, 4);
        let next = run(
            &test_spawn(1),
            &main,
            &attributes,
            options,
            &deleted,
            &newer,
            2,
        )?;
        check(&main, &next, &deleted, &newer);
        let expected: [(u64, &[u64]); 9] = [
            // Side 2 brings 6 too, already there.
            (0, &[6, 7, 8]),
            // Side 2 alone brings 8 and 20.
            (1, &[0, 6, 7, 8, 20]),
            (6, &[]),
            (7, &[]),
            (8, &[]),
            (10, &[8, 7, 6, 0, 20]),
            // 6 did not choose 13: 13 is not among 6's 3 closest linkers.
            (13, &[10, 8, 7, 20, 0]),
            (20, &[]),
            (30, &[20]),
        ];
        let expected = expected.map(|(id, links)| (id, links.to_vec())).to_vec();
        assert_eq!(
            shape(&next),
            (expected, Some(6)),
            "5's first link takes over"
        );
        assert_eq!(
            shape(&reference(&main, &attributes, options, &deleted, &newer)?),
            shape(&next)
        );
        Ok(())
    }

    /// M 1, so R is 2 and a list holds at most 3. 40, 41 and 42 are newer: 40's vector is gone,
    /// 41's is rewritten next to 0, and 42 links to the dead 5.
    #[test]
    fn ids_a_newer_graph_decides_are_never_scored() -> TestResult {
        let lists: [(u64, f32, &[u64]); 7] = [
            (0, 0.0, &[5, 41, 40]),
            (1, 1.0, &[]),
            (2, -1.0, &[]),
            (5, 5.0, &[1, 2, 41]),
            (40, 40.0, &[]),
            (41, 0.1, &[]),
            (42, 0.5, &[5, 1]),
        ];
        let (main, mut attributes) = line(1, &lists, 0)?;
        attributes.remove_all(&ids(&[5, 40]));
        let (deleted, newer) = (ids(&[5]), ids(&[40, 41, 42]));
        let options = options(Euclidean, 1, 1);
        let next = run(
            &test_spawn(1),
            &main,
            &attributes,
            options,
            &deleted,
            &newer,
            1,
        )?;
        check(&main, &next, &deleted, &newer);
        // 0 keeps 41 and 40 and gains 1 and 2, one past its room. The prune keeps 1 and 2 (neither
        // covers the other), the lowest newer id, 40, takes the place left, and 41 is dropped.
        let mut zero = list(&next, 0);
        assert_eq!(zero.pop(), Some(40));
        zero.sort_unstable();
        assert_eq!(zero, [1, 2]);
        assert_eq!(list(&next, 42), [1], "it drops 5 and gains nothing");
        assert_eq!(
            shape(&reference(&main, &attributes, options, &deleted, &newer)?),
            shape(&next)
        );
        Ok(())
    }

    /// The dead entry point 5 links only to dead or newer records: the first scored record takes
    /// over, or else, if none is scored, the first record.
    #[test]
    fn the_entry_point_moves_to_a_kept_record() -> TestResult {
        let lists: [(u64, f32, &[u64]); 4] = [
            (5, 5.0, &[6, 7]),
            (6, 6.0, &[5]),
            (7, 7.0, &[8]),
            (8, 8.0, &[7]),
        ];
        let (main, attributes) = line(2, &lists, 5)?;
        let options = options(Euclidean, 1, 2);
        let spawn = test_spawn(1);
        for (newer, entry_point) in [(&[7][..], 8), (&[7, 8], 7)] {
            let (deleted, newer) = (ids(&[5, 6]), ids(newer));
            let next = run(&spawn, &main, &attributes, options, &deleted, &newer, CHUNK)?;
            assert_eq!(next.entry_point(), Some(entry_point));
            check(&main, &next, &deleted, &newer);
        }
        Ok(())
    }

    #[test]
    fn main_holds_no_tombstone() -> TestResult {
        let (mut main, _) = line(2, &[(1, 1.0, &[])], 1)?;
        main.insert_tombstone(1);
        let step = DeleteStep::new(&main, options(Euclidean, 1, 2), ids(&[1]), ids(&[]));
        assert_eq!(step.err(), Some(WriteError::MainHasTombstone));
        Ok(())
    }

    /// A step that cannot go on gives why, and no main': 1 links to 9, which has no record, or the
    /// linkers are those of another step.
    #[test]
    fn a_step_that_cannot_go_on_says_why() -> TestResult {
        let (main, attributes) = line(2, &[(1, 1.0, &[9]), (2, 2.0, &[1])], 1)?;
        let new = |deleted| {
            let options = options(Euclidean, 1, 2);
            DeleteStep::new(&main, options, ids(&[deleted]), ids(&[]))
        };
        let (no_record, linkers) = new(9)?;
        let (other, _) = new(1)?;
        let none = Linkers {
            starts: vec![0],
            ids: vec![],
        };
        for (step, linkers, why) in [
            (no_record, linkers, WriteError::NoRecord(9)),
            (other, none, WriteError::OtherLinkers(1)),
        ] {
            let main = Arc::new(main.clone());
            let next = step.run(linkers, &Workers::none(), main, attributes.clone(), CHUNK);
            assert_eq!(next.err(), Some(why));
        }
        Ok(())
    }

    /// Three lists link to the deleted 9, in chunks of one: the step asks before each chunk, and starts
    /// none once it is not wanted.
    #[test]
    fn a_step_nobody_wants_stops() -> TestResult {
        let lists: [(u64, f32, &[u64]); 4] = [
            (1, 1.0, &[9]),
            (2, 2.0, &[9]),
            (3, 3.0, &[9]),
            (9, 9.0, &[1]),
        ];
        let (main, attributes) = line(2, &lists, 1)?;
        for wanted in 0..=3 {
            let asked = Cell::new(0);
            let workers = Workers {
                is_wanted: &|| asked.replace(asked.get() + 1) < wanted,
                ..Workers::none()
            };
            let options = options(Euclidean, 1, 2);
            let (step, linkers) = DeleteStep::new(&main, options, ids(&[9]), ids(&[]))?;
            let main = Arc::new(main.clone());
            let next = step.run(linkers, &workers, main, attributes.clone(), 1);
            let why = (wanted < 3).then_some(WriteError::NotWanted);
            assert_eq!((next.err(), asked.get()), (why, 3.min(wanted + 1)));
        }
        Ok(())
    }

    /// 1 has no vector, yet a table no step makes gives it both links of the deleted 9: its list of
    /// 4 has room for 3, and cannot be pruned.
    #[test]
    fn a_full_list_with_no_vector_is_refused() -> TestResult {
        let lists: [(u64, f32, &[u64]); 6] = [
            (1, 1.0, &[2, 3, 9]),
            (2, 2.0, &[]),
            (3, 3.0, &[]),
            (4, 4.0, &[]),
            (5, 5.0, &[]),
            (9, 9.0, &[4, 5]),
        ];
        let (main, mut attributes) = line(1, &lists, 1)?;
        attributes.remove_all(&ids(&[1]));
        let options = options(Euclidean, 1, 1);
        let (step, _) = DeleteStep::new(&main, options, ids(&[9]), ids(&[]))?;
        let joins = Joins {
            counts: [1, 1].into(),
            linkers: [1, 1].into(),
        };
        let lists = step.lists(&[joins], &main, &attributes, &[1]);
        assert_eq!(lists, Err(WriteError::NoVector(1)));
        Ok(())
    }

    fn random_vector(
        rng: &mut StdRng,
        dimension: usize,
    ) -> Vec<f32> {
        (0..dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect()
    }

    /// Constraint 18: on 1, 2 and 4 threads, in chunks of 1, 7, 40 (three tasks each), 20,000 and all
    /// at once, the step makes the reference's main'. A fifth of a 3,000-record main is deleted and
    /// 3% of the rest is newer; in both, even ids get new vectors and odd ones lose theirs.
    #[test]
    fn chunks_and_threads_change_nothing() -> TestResult {
        // This thread works too: 1, 2 and 4 threads.
        let pools = [Workers::none().spawn, test_spawn(1), test_spawn(3)];
        for (m, metric) in [(4, Euclidean), (8, Cosine)] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let options = options(metric, 8, m);
            let vectors: Vec<(u64, Vec<f32>)> = (0..3_000)
                .map(|id| (id, random_vector(&mut rng, 8)))
                .collect();
            let mut attributes = AttributeStore::new();
            set_vectors(&mut attributes, &vectors);
            let mut writer =
                GraphWriter::over_main(VectorSearchGraph::new(m as u64), options, &[])?;
            for id in 0..3_000 {
                writer.insert(&attributes, id)?;
            }
            let main = writer.into_graph();
            // Ids past main's are P's new records.
            let deleted: RoaringTreemap = (0..3_050)
                .filter(|&id| id >= 3_000 || rng.random_range(0..5) == 0)
                .collect();
            let newer: RoaringTreemap = (0..3_000)
                .filter(|&id| !deleted.contains(id) && rng.random_range(0..33) == 0)
                .collect();
            // Even ids get new vectors, odd ones lose theirs.
            for changed in [&deleted, &newer] {
                let (rewrites, gone): (Vec<u64>, Vec<u64>) =
                    changed.iter().partition(|id| id % 2 == 0);
                let new: Vec<(u64, Vec<f32>)> = rewrites
                    .iter()
                    .map(|&id| (id, random_vector(&mut rng, 8)))
                    .collect();
                set_vectors(&mut attributes, &new);
                attributes.remove_all(&gone.into_iter().collect());
            }
            let expected = reference(&main, &attributes, options, &deleted, &newer)?;
            check(&main, &expected, &deleted, &newer);
            for spawn in &pools {
                for chunk in [1, 7, 40, CHUNK, usize::MAX] {
                    let next = run(spawn, &main, &attributes, options, &deleted, &newer, chunk)?;
                    assert_eq!(shape(&next), shape(&expected), "M {m}, chunk {chunk}");
                }
            }
        }
        Ok(())
    }

    /// Target 4: the step's peak live bytes over its start (the allocator's high-water mark), at 1M
    /// records with 5% deleted, in chunks and all at once, on this thread. Main is random lists of
    /// 32 links over 128-float vectors, M 16. Run with `--ignored --nocapture`, in release.
    #[test]
    #[ignore = "a measurement: about 2 GB and a minute"]
    fn peak_bytes_at_1m_with_5_percent_deleted() -> TestResult {
        const RECORDS: u64 = 1_000_000;
        const DIMENSION: usize = 128;
        let mut rng = StdRng::seed_from_u64(4);
        let options = options(Euclidean, DIMENSION, 16);
        let mut attributes = AttributeStore::new();
        for first in (0..RECORDS).step_by(10_000) {
            let vectors: Vec<(u64, Vec<f32>)> = (first..first + 10_000)
                .map(|id| (id, random_vector(&mut rng, DIMENSION)))
                .collect();
            set_vectors(&mut attributes, &vectors);
        }
        let mut main = VectorSearchGraph::new(16);
        for id in 0..RECORDS {
            let mut links: Vec<u64> = Vec::with_capacity(32);
            while links.len() < 32 {
                let link = rng.random_range(0..RECORDS);
                if link != id && !links.contains(&link) {
                    links.push(link);
                }
            }
            main.insert_record(id, &links)?;
        }
        main.set_entry_point(0)?;
        let deleted: RoaringTreemap = (0..RECORDS)
            .filter(|_| rng.random_range(0..20) == 0)
            .collect();
        attributes.remove_all(&deleted);
        let mut fingerprints = Vec::new();
        for chunk in [CHUNK, usize::MAX] {
            let started = Instant::now();
            let count = counting_allocator::start();
            let (step, linkers) =
                DeleteStep::new(&main, options, deleted.clone(), RoaringTreemap::new())?;
            let (after_scan, scan_peak) = (count.live_bytes(), count.peak_bytes());
            let joins = step.joins(&linkers, &main, &attributes, 0..step.dead.len());
            let joins = joins?;
            let table = count.live_bytes() - after_scan;
            drop(linkers);
            let mut next = step.start(&main)?;
            let (mut chunk_peak, affected) = (0, step.affected.len());
            for owners in &step.affected.iter().chunks(chunk) {
                let before = count.live_bytes();
                let owners: Vec<u64> = owners.collect();
                let lists = step.lists(&joins, &main, &attributes, &owners)?;
                chunk_peak = chunk_peak.max(count.live_bytes() - before);
                next.set_lists(&owners, lists.into_iter().map(Ok))?;
            }
            let (end, peak) = (count.live_bytes(), count.peak_bytes());
            drop((joins, step));
            let main_prime = count.live_bytes();
            let mib = |bytes: isize| bytes as f64 / f64::from(1 << 20);
            println!(
                "chunk {chunk}: {} dead, {affected} affected, {:.1} s; peak {:.1} MiB over the start; \
                 scan (dead, affected, linkers) {:.1}, its peak {:.1}, joins table {:.1}, largest \
                 chunk's lists {:.1}, main' at the end {:.1} (step data then {:.1})",
                deleted.len(),
                started.elapsed().as_secs_f64(),
                mib(peak),
                mib(after_scan),
                mib(scan_peak),
                mib(table),
                mib(chunk_peak),
                mib(main_prime),
                mib(end - main_prime),
            );
            fingerprints.push(shape(&next));
        }
        assert!(
            fingerprints[0] == fingerprints[1],
            "chunked and unchunked main' differ"
        );
        Ok(())
    }
}
