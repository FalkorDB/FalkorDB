//! [`VectorSearchGraph`]: one Vamana graph of a vector index, and none of its vectors.
//!
//! The index searches several of these at once (#4030): main, the pending graphs, and the graphs
//! writes published. Each holds records, which are an id and its links, and tombstones, which are
//! ids deleted from this graph and from every older one. The vectors stay in the attribute store.
//!
//! A published graph never changes. A writer clones it and edits the clone, which copies only the
//! blocks it touches ([`super::link_blocks`]).

use std::sync::Arc;

use roaring::RoaringTreemap;

use super::error::WriteError;
use super::link_blocks::{LinkBlocks, OffsetWidth};

/// What one graph says of an id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Record,
    Tombstone,
}

/// A record's links, in the order they were written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Links<'graph> {
    Narrow(&'graph [u32]),
    Wide(&'graph [u64]),
}

impl Links<'_> {
    pub fn iter(self) -> impl Iterator<Item = u64> {
        let (narrow, wide): (&[u32], &[u64]) = match self {
            Self::Narrow(links) => (links, &[]),
            Self::Wide(links) => (&[], links),
        };
        let narrow = narrow.iter().copied().map(u64::from);
        narrow.chain(wide.iter().copied())
    }
}

/// The links, in 4-byte ids until an id needs 8.
#[derive(Clone)]
enum Records {
    Narrow(LinkBlocks<u32>),
    Wide(LinkBlocks<u64>),
}

/// `$body` with `$blocks` bound to the [`LinkBlocks`] of whichever width.
macro_rules! either_width {
    ($records:expr, $blocks:ident => $body:expr) => {
        match $records {
            Records::Narrow($blocks) => $body,
            Records::Wide($blocks) => $body,
        }
    };
}

/// The bytes `ids` allocated, exact for a clone while ids are below 11 x 2³². `roaring` reports
/// neither these sizes nor the spare room edits leave in its lists of containers; the memory test
/// checks the sizes.
fn treemap_bytes(ids: &RoaringTreemap) -> usize {
    /// The treemap's one B-tree node, which holds up to 11 bitmaps of 2³² ids each.
    const TREE_NODE: usize = 320;
    /// A bitmap keeps a list of containers, one per 65,536 ids that hold any.
    const CONTAINER: usize = 40;
    /// A container of more than 4,096 ids is a bitmap of 65,536 bits.
    const BITMAP_CONTAINER: usize = 8192;

    let bitmaps = ids.bitmaps().map(|(_, bitmap)| {
        let statistics = bitmap.statistics();
        // `roaring` counts 4 bytes per value in an array container, which stores 2.
        statistics.n_containers as usize * CONTAINER
            + statistics.n_bytes_array_containers as usize / 2
            + statistics.n_bitset_containers as usize * BITMAP_CONTAINER
    });
    let node = if ids.is_empty() { 0 } else { TREE_NODE };
    node + bitmaps.sum::<usize>()
}

/// Each of `ids`, ascending. Where nothing stops the walk, use `for_each`, not a `for` loop: that
/// runs each bitmap's `fold`, which walks its containers directly. On roaring 0.11.5, release, over
/// 50,000 consecutive ids: 25 instructions an id by `for_each`, 57 by a `for` loop, and 75 by a loop
/// over the treemap's own iterator.
pub fn iter_ids(ids: &RoaringTreemap) -> impl Iterator<Item = u64> {
    ids.bitmaps().flat_map(|(high, bitmap)| {
        let high = u64::from(high) << 32;
        bitmap.iter().map(move |low| high | u64::from(low))
    })
}

/// One Vamana graph: records and their links, tombstones, and the entry point of a search. No
/// vectors.
///
/// Links are 4-byte ids until a record's id or a link is past `u32::MAX`, and 8-byte ids from then
/// on. A clone is a new graph that shares the blocks: no edit of one shows in the other.
#[derive(Clone)]
pub struct VectorSearchGraph {
    /// The longest list a record may have: ⌈1.1R⌉ links, where R = 2M is what a prune leaves.
    max_links: usize,
    records: Records,
    tombstones: RoaringTreemap,
    entry_point: Option<u64>,
    /// Records no tombstone hides.
    record_count: u64,
}

impl VectorSearchGraph {
    /// An empty graph for an index with this `M`.
    pub fn new(m: u64) -> Self {
        // ⌈1.1R⌉: R, and a tenth more. `R * 1.1` in floats is one too high for some M.
        let pruned = m.saturating_mul(2);
        let max_links = pruned.saturating_add(pruned.div_ceil(10));
        let max_links = usize::try_from(max_links).unwrap_or(usize::MAX);
        Self {
            max_links,
            records: Records::Narrow(LinkBlocks::new(OffsetWidth::for_max_links(max_links))),
            tombstones: RoaringTreemap::new(),
            entry_point: None,
            record_count: 0,
        }
    }

    /// The longest list a record may have: ⌈1.1R⌉ links.
    pub const fn max_links(&self) -> usize {
        self.max_links
    }

    /// What this graph says of `id`. A tombstone wins over a record: a deleted record keeps its
    /// links until the merge.
    pub fn entry(
        &self,
        id: u64,
    ) -> Option<Entry> {
        if self.tombstones.contains(id) {
            Some(Entry::Tombstone)
        } else if self.has_record(id) {
            Some(Entry::Record)
        } else {
            None
        }
    }

    fn has_record(
        &self,
        id: u64,
    ) -> bool {
        either_width!(&self.records, blocks => blocks.contains(id))
    }

    /// The links of `id`'s record, a deleted one's included. `None` if it has no record.
    pub fn links(
        &self,
        id: u64,
    ) -> Option<Links<'_>> {
        match &self.records {
            Records::Narrow(blocks) => blocks.links(id).map(Links::Narrow),
            Records::Wide(blocks) => blocks.links(id).map(Links::Wide),
        }
    }

    /// [`Self::links`]'s ids, in order; none if `id` has no record.
    pub fn iter_links(
        &self,
        id: u64,
    ) -> impl Iterator<Item = u64> {
        self.links(id).into_iter().flat_map(Links::iter)
    }

    /// Makes `id`'s entry a record with these links: any tombstone of it goes, and so do the
    /// links of a record it had.
    ///
    /// # Errors
    /// If there are more than [`Self::max_links`].
    pub fn insert_record(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<(), WriteError> {
        let is_new = self.write_links(id, links)?;
        let was_hidden = self.tombstones.remove(id);
        if is_new || was_hidden {
            self.record_count += 1;
        }
        Ok(())
    }

    /// Replaces the links of `id`'s record. A tombstone of `id` stays.
    ///
    /// # Errors
    /// If `id` has no record, or there are more than [`Self::max_links`].
    pub fn set_links(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<(), WriteError> {
        if !self.has_record(id) {
            return Err(WriteError::NoRecord(id));
        }
        self.write_links(id, links)?;
        Ok(())
    }

    /// Whether the record is new.
    fn write_links(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<bool, WriteError> {
        if links.len() > self.max_links {
            let links = links.len();
            return Err(WriteError::TooManyLinks { id, links });
        }
        if let Records::Narrow(blocks) = &self.records
            && links
                .iter()
                .chain([&id])
                .any(|&id| u32::try_from(id).is_err())
        {
            self.records = Records::Wide(blocks.widen()?);
        }
        either_width!(&mut self.records, blocks => blocks.set(id, links))
    }

    /// The broken edit of the Constraint 19 controls: [`Self::set_links`] without the copy, in a block
    /// other graphs may share.
    #[cfg(all(test, feature = "vector-index"))]
    pub fn set_links_in_place(
        &mut self,
        id: u64,
        links: &[u64],
    ) {
        either_width!(&mut self.records, blocks => blocks.set_in_place(id, links));
    }

    /// Drops `id`'s record and its links. Links to it, and a tombstone of it, stay. A graph whose
    /// entry point goes this way has none until the caller sets one. Whether `id` had a record.
    pub fn remove_record(
        &mut self,
        id: u64,
    ) -> Result<bool, WriteError> {
        let removed = either_width!(&mut self.records, blocks => blocks.remove(id))?;
        if removed {
            self.record_count -= u64::from(!self.tombstones.contains(id));
            if self.entry_point == Some(id) {
                self.entry_point = None;
            }
        }
        Ok(removed)
    }

    /// Makes `id`'s entry a tombstone. A record it has keeps its links.
    pub fn insert_tombstone(
        &mut self,
        id: u64,
    ) {
        if self.tombstones.insert(id) && self.has_record(id) {
            self.record_count -= 1;
        }
    }

    /// Makes each of `ids` a tombstone, as [`Self::insert_tombstone`] does one at a time.
    pub fn insert_tombstones(
        &mut self,
        ids: &RoaringTreemap,
    ) {
        let new = ids - &self.tombstones;
        let mut hidden = 0;
        iter_ids(&new).for_each(|id| hidden += u64::from(self.has_record(id)));
        self.record_count -= hidden;
        self.tombstones |= new;
    }

    /// The ids that `graphs` have an entry for, and one graph with an entry for each, if there are any.
    /// A writer asks its newer graphs about every id it meets, and there may be many of them: this one
    /// answers for them all in one look.
    pub fn newer_ids_as_one_graph<'graph>(
        graphs: impl IntoIterator<Item = &'graph Arc<Self>>,
        degree: u64,
    ) -> (RoaringTreemap, Option<Arc<Self>>) {
        let mut ids = RoaringTreemap::new();
        for graph in graphs {
            ids |= graph.record_set();
            ids |= graph.tombstones();
        }
        let one = (!ids.is_empty()).then(|| {
            let mut one = Self::new(degree);
            one.insert_tombstones(&ids);
            Arc::new(one)
        });
        (ids, one)
    }

    /// The ids with a record, ascending, those a tombstone hides included.
    pub fn record_ids(&self) -> impl Iterator<Item = u64> {
        let (narrow, wide) = match &self.records {
            Records::Narrow(blocks) => (Some(blocks.ids()), None),
            Records::Wide(blocks) => (None, Some(blocks.ids())),
        };
        narrow
            .into_iter()
            .flatten()
            .chain(wide.into_iter().flatten())
    }

    /// The ids with a record, a deleted one's included, as a set: the blocks' bits, read whole.
    pub fn record_set(&self) -> RoaringTreemap {
        either_width!(&self.records, blocks => blocks.id_set())
    }

    /// Ascending.
    #[cfg(test)]
    pub fn tombstone_ids(&self) -> impl Iterator<Item = u64> {
        self.tombstones.iter()
    }

    /// The ids with a tombstone, as one set.
    pub const fn tombstones(&self) -> &RoaringTreemap {
        &self.tombstones
    }

    /// How many ids have an entry here: a record or a tombstone, a deleted record as its tombstone.
    pub fn entry_count(&self) -> u64 {
        self.record_count() + self.tombstone_count()
    }

    /// How many ids' entry is a record. With [`Self::tombstone_count`], each id counts once.
    pub const fn record_count(&self) -> u64 {
        self.record_count
    }

    pub fn tombstone_count(&self) -> u64 {
        self.tombstones.len()
    }

    /// Where a search starts.
    pub const fn entry_point(&self) -> Option<u64> {
        self.entry_point
    }

    /// # Errors
    /// If `id` has no record.
    pub fn set_entry_point(
        &mut self,
        id: u64,
    ) -> Result<(), WriteError> {
        if !self.has_record(id) {
            return Err(WriteError::NoRecord(id));
        }
        self.entry_point = Some(id);
        Ok(())
    }

    /// Frees the spare room edits left, for a graph about to be published. Blocks shared with
    /// another graph stay as they are.
    pub fn shrink_to_fit(&mut self) {
        either_width!(&mut self.records, blocks => blocks.shrink_to_fit());
        // A clone has no spare room.
        self.tombstones = self.tombstones.clone();
    }

    /// The bytes the graph allocated, besides the struct itself. A block it shares with another
    /// graph counts whole in both. Exact once [`Self::shrink_to_fit`] ran, while ids are below
    /// 11 x 2³²; before that, some of the tombstones' spare room is missing. Walks every block.
    pub fn memory_usage(&self) -> usize {
        either_width!(&self.records, blocks => blocks.memory_usage())
            + treemap_bytes(&self.tombstones)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::error::TestResult;
    use super::*;
    use crate::graph::shared_vector::counting_allocator::{self, Count};

    const PAST_U32: u64 = 1 << 32;

    /// What a graph must read back as, kept in plain maps.
    #[derive(Clone, Debug, Default, PartialEq)]
    struct Reference {
        records: BTreeMap<u64, Vec<u64>>,
        tombstones: BTreeSet<u64>,
        entry_point: Option<u64>,
    }

    /// `count` random edits of `graph` and `reference` alike, over 5,000 ids from `first`.
    fn edit_both(
        graph: &mut VectorSearchGraph,
        reference: &mut Reference,
        rng: &mut StdRng,
        first: u64,
        count: usize,
    ) -> TestResult {
        for _ in 0..count {
            let id = first + rng.random_range(0..5_000);
            let links: Vec<u64> = (0..rng.random_range(0..=36))
                .map(|_| first + rng.random_range(0..5_000))
                .collect();
            let has_record = reference.records.contains_key(&id);
            match rng.random_range(0..10) {
                0..2 => {
                    assert_eq!(graph.remove_record(id)?, has_record);
                    reference.records.remove(&id);
                    reference.entry_point = reference.entry_point.filter(|&entry| entry != id);
                }
                2 if rng.random_bool(0.5) => {
                    graph.insert_tombstone(id);
                    reference.tombstones.insert(id);
                }
                2 => {
                    let ids = RoaringTreemap::from_iter(links.iter().copied().take(3).chain([id]));
                    graph.insert_tombstones(&ids);
                    reference.tombstones.extend(ids);
                }
                3 if has_record => {
                    graph.set_entry_point(id)?;
                    reference.entry_point = Some(id);
                }
                4..7 if has_record => {
                    graph.set_links(id, &links)?;
                    reference.records.insert(id, links);
                }
                _ => {
                    graph.insert_record(id, &links)?;
                    reference.tombstones.remove(&id);
                    reference.records.insert(id, links);
                }
            }
        }
        Ok(())
    }

    fn links_of(
        graph: &VectorSearchGraph,
        id: u64,
    ) -> Option<Vec<u64>> {
        graph.links(id).map(|links| links.iter().collect())
    }

    /// Everything a reader can get out of `graph`, its counts and entries checked on the way.
    fn read(graph: &VectorSearchGraph) -> Reference {
        let records: BTreeMap<u64, Vec<u64>> = graph
            .record_ids()
            .map(|id| (id, links_of(graph, id).expect("a listed record has links")))
            .collect();
        let tombstones: BTreeSet<u64> = graph.tombstone_ids().collect();
        assert!(graph.record_set().iter().eq(records.keys().copied()));
        let live = records.keys().filter(|id| !tombstones.contains(id));
        assert_eq!(graph.record_count(), live.count() as u64);
        assert_eq!(graph.tombstone_count(), tombstones.len() as u64);
        for &id in records.keys().chain(&tombstones) {
            let hidden = tombstones.contains(&id);
            let expected = if hidden {
                Entry::Tombstone
            } else {
                Entry::Record
            };
            assert_eq!(graph.entry(id), Some(expected), "{id}");
        }
        Reference {
            records,
            tombstones,
            entry_point: graph.entry_point(),
        }
    }

    const fn is_wide(graph: &VectorSearchGraph) -> bool {
        matches!(graph.records, Records::Wide(_))
    }

    /// Runs `test` at both offset widths, by the `M` that picks each, with ids on each link width
    /// and across the change from one to the other.
    fn at_every_width(
        test: impl Fn(&mut VectorSearchGraph, u64, &mut StdRng) -> TestResult
    ) -> TestResult {
        for m in [16, 1_024] {
            for first in [0, PAST_U32 - 2_500, PAST_U32 + 9_000] {
                let mut rng = StdRng::seed_from_u64(m ^ first);
                test(&mut VectorSearchGraph::new(m), first, &mut rng)?;
            }
        }
        Ok(())
    }

    #[test]
    fn a_graph_reads_back_what_its_edits_wrote() -> TestResult {
        at_every_width(|graph, first, rng| {
            let mut reference = Reference::default();
            for _ in 0..40 {
                edit_both(graph, &mut reference, rng, first, 250)?;
                assert_eq!(read(graph), reference, "ids from {first}");
            }
            assert_eq!(is_wide(graph), first > 0);
            for id in reference.records.into_keys() {
                assert!(graph.remove_record(id)?);
            }
            assert_eq!(graph.record_ids().count(), 0);
            assert_eq!(graph.entry_point(), None, "its record went");
            // The records took hundreds of KiB; what is left is the pages and the tombstones.
            assert!(graph.memory_usage() < 32 << 10, "emptied blocks go");
            Ok(())
        })?;
        Ok(())
    }

    /// Whether `old` reads the same before and after `edit` runs on a clone of it.
    fn survives(
        old: &VectorSearchGraph,
        edit: impl FnOnce(&mut VectorSearchGraph) -> TestResult,
    ) -> TestResult<bool> {
        let before = read(old);
        let mut new = old.clone();
        edit(&mut new)?;
        assert_ne!(read(&new), before, "the edit must change the new graph");
        Ok(read(old) == before)
    }

    /// Constraint 19.
    #[test]
    fn an_edit_of_a_clone_changes_nothing_the_older_graph_reaches() -> TestResult {
        at_every_width(|old, first, rng| {
            let mut reference = Reference::default();
            edit_both(old, &mut reference, rng, first, 5_000)?;
            let edit = |new: &mut _| edit_both(new, &mut reference, rng, first, 5_000);
            assert!(survives(old, edit)?);
            Ok(())
        })?;
        Ok(())
    }

    /// The control: an edit that skips copy-on-write writes into the block the older graph
    /// shares, and the check above sees it.
    #[test]
    fn an_edit_of_a_shared_block_in_place_is_caught() -> TestResult {
        let mut old = VectorSearchGraph::new(16);
        old.insert_record(7, &[1, 2, 3])?;
        old.insert_record(8, &[4])?;
        let edit = |new: &mut VectorSearchGraph| Ok(new.set_links(7, &[9, 9])?);
        assert!(survives(&old, edit)?);
        assert!(!survives(&old, |new| {
            let Records::Narrow(blocks) = &mut new.records else {
                panic!("small ids make a narrow graph");
            };
            Ok(blocks
                .set_in_place(7, &[9, 9])
                .ok_or(WriteError::NoRecord(7))?)
        })?);
        Ok(())
    }

    fn live_bytes(count: &Count) -> usize {
        usize::try_from(count.live_bytes()).unwrap()
    }

    /// A clone shares every page and block; an edit copies one of each.
    #[test]
    fn an_edit_of_a_clone_copies_only_its_own_block() -> TestResult {
        let mut old = VectorSearchGraph::new(32);
        for id in 0..10_000 {
            old.insert_record(id, &[id + 1; 32])?;
        }
        old.shrink_to_fit();
        let count = counting_allocator::start();
        let mut new = old.clone();
        let root = live_bytes(&count);
        new.set_links(5_000, &[1; 33])?;
        let copied = live_bytes(&count) - root;
        // A page is 64 pointers and 64 words of 4 bytes. A block's 32 rows of 32 links are 4 KiB,
        // plus its offsets, and the block grows by an eighth to take the new link.
        assert!((5_376..5_632).contains(&copied), "copied {copied} bytes");
        Ok(())
    }

    /// Constraint 20.
    #[test]
    fn memory_usage_equals_the_allocators_live_bytes() -> TestResult {
        at_every_width(|graph, first, rng| {
            let count = counting_allocator::start();
            let mut graph = graph.clone();
            assert_eq!(graph.memory_usage(), live_bytes(&count), "empty");

            let mut reference = Reference::default();
            edit_both(&mut graph, &mut reference, rng, first, 5_000)?;
            let mut next = graph.clone();
            edit_both(&mut next, &mut reference, rng, first, 1_000)?;
            drop((graph, reference));
            next.shrink_to_fit();
            assert_eq!(next.memory_usage(), live_bytes(&count), "edited as a clone");
            // A clone's tombstones have no spare room, so the shrink left none either.
            assert_eq!(next.memory_usage(), next.clone().memory_usage());

            // Past 4,096 tombstones in 65,536 ids, `roaring` changes how it stores them.
            (first..first + 9_000).for_each(|id| next.insert_tombstone(id));
            next.shrink_to_fit();
            assert_eq!(next.memory_usage(), live_bytes(&count), "many tombstones");
            Ok(())
        })?;
        Ok(())
    }

    /// Constraint 1, and #4030's Target 4: a graph's bytes are its links, 4 bytes each, and a
    /// fixed overhead: no vector. Full lists are the most a graph can hold.
    #[test]
    fn a_graph_holds_links_and_no_vector_payload() -> TestResult {
        const RECORDS: u64 = 100_000;
        // The overhead per vector: with every id taken, the offsets and the vector's share of a
        // block and a page; at 1 id in 100, a whole block and 100/32 of its pointers and words.
        for (stride, most_overhead) in [(1, 5.0), (100, 92.0)] {
            let count = counting_allocator::start();
            let mut graph = VectorSearchGraph::new(16);
            for index in 0..RECORDS {
                graph.insert_record(index * stride, &[index; 36])?;
            }
            // Exact with the spare room the inserts left, too.
            assert_eq!(graph.memory_usage(), live_bytes(&count));
            graph.shrink_to_fit();
            let bytes = live_bytes(&count) as f64 / RECORDS as f64;
            // A clone's root has no spare room, so the shrink left none either.
            assert_eq!(graph.memory_usage(), graph.clone().memory_usage());
            println!("M 16, 36 links, 1 id in {stride}: {bytes:.1} B per vector");
            assert!(bytes - 144.0 < most_overhead, "{bytes} B per vector");
        }
        Ok(())
    }

    /// 16-bit offsets reach the end of 32 full lists at M 930, and not at M 931.
    #[test]
    fn full_blocks_read_back_at_m_930_and_931() -> TestResult {
        for (m, full, offsets) in [
            (930, 2_046, OffsetWidth::BITS_16),
            (931, 2_049, OffsetWidth::BITS_32),
        ] {
            for first in [0, PAST_U32] {
                let mut graph = VectorSearchGraph::new(m);
                assert_eq!(
                    OffsetWidth::for_max_links(graph.max_links),
                    offsets,
                    "M {m}"
                );
                let row = |id: u64| -> Vec<u64> { (id..id + full).collect() };
                (first..first + 32).try_for_each(|id| graph.insert_record(id, &row(id)))?;
                for id in first..first + 32 {
                    assert_eq!(links_of(&graph, id), Some(row(id)), "M {m}, id {id}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_list_past_its_room_is_refused() -> TestResult {
        let mut graph = VectorSearchGraph::new(16);
        let refused = Err(WriteError::TooManyLinks { id: 1, links: 37 });
        assert_eq!(graph.insert_record(1, &[0; 37]), refused);
        assert_eq!((graph.entry(1), graph.record_count()), (None, 0));
        graph.insert_record(1, &[0; 36])?;
        assert_eq!(graph.set_links(1, &[2; 37]), refused);
        assert_eq!(links_of(&graph, 1), Some(vec![0; 36]));
        Ok(())
    }

    #[test]
    fn links_and_the_entry_point_are_set_only_on_a_record() {
        let mut graph = VectorSearchGraph::new(16);
        assert_eq!(graph.set_links(1, &[]), Err(WriteError::NoRecord(1)));
        assert_eq!(graph.set_entry_point(1), Err(WriteError::NoRecord(1)));
        assert_eq!((graph.entry(1), graph.entry_point()), (None, None));
    }

    #[test]
    fn the_highest_id_reads_back() -> TestResult {
        let mut graph = VectorSearchGraph::new(16);
        graph.insert_record(u64::MAX, &[0])?;
        assert!(graph.record_ids().eq([u64::MAX]));
        Ok(())
    }

    /// A record set is read a block's bits at a time: ids on either side of a block, a page, one of
    /// roaring's 65,536-id containers and 2³², a deleted record's included. A graph's root spans
    /// its lowest id to its highest, so each stretch is a graph of its own.
    #[test]
    fn a_record_set_holds_each_record_across_every_boundary() -> TestResult {
        for ids in [
            &[0, 31, 32, 2_047, 2_048, 65_535, 65_536, 5 << 16 | 7][..],
            &[
                PAST_U32 - 65_537,
                PAST_U32 - 1,
                PAST_U32,
                PAST_U32 + (3 << 16),
            ],
            &[u64::MAX - (2 << 16), u64::MAX - 31, u64::MAX],
        ] {
            let mut graph = VectorSearchGraph::new(16);
            for &id in ids {
                graph.insert_record(id, &[])?;
            }
            graph.insert_tombstone(ids[1]);
            assert!(graph.record_set().iter().eq(ids.iter().copied()));
        }
        Ok(())
    }

    /// The last 4-byte id is `u32::MAX`. The first past it, as a record or as a link, widens the
    /// graph, keeps every record, and leaves the graph it was cloned from narrow.
    #[test]
    fn a_graph_widens_at_its_first_id_past_u32() -> TestResult {
        let last = u64::from(u32::MAX);
        let mut narrow = VectorSearchGraph::new(16);
        for id in [3, 50, last] {
            narrow.insert_record(id, &[id, last])?;
        }
        narrow.set_entry_point(50)?;
        // A tombstone is not a link.
        narrow.insert_tombstone(last + 5);
        assert!(!is_wide(&narrow));
        let before = read(&narrow);

        for (id, links) in [(last + 1, vec![0]), (3, vec![last + 1])] {
            let mut wide = narrow.clone();
            wide.insert_record(id, &links)?;
            assert!(is_wide(&wide) && !is_wide(&narrow));
            let mut expected = before.clone();
            expected.records.insert(id, links);
            assert_eq!(read(&wide), expected);
            assert_eq!(read(&narrow), before);
        }
        Ok(())
    }

    #[test]
    fn a_tombstone_hides_a_record_and_keeps_its_links() -> TestResult {
        let mut graph = VectorSearchGraph::new(16);
        graph.insert_record(1, &[2, 3])?;
        graph.insert_tombstone(1);
        assert_eq!(graph.entry(1), Some(Entry::Tombstone));
        assert_eq!(links_of(&graph, 1), Some(vec![2, 3]));
        // The id counts once.
        assert_eq!((graph.record_count(), graph.tombstone_count()), (0, 1));

        // Repairing a deleted record's links does not bring it back; inserting it again does.
        graph.set_links(1, &[3])?;
        assert_eq!(graph.entry(1), Some(Entry::Tombstone));
        graph.insert_record(1, &[])?;
        assert_eq!(graph.entry(1), Some(Entry::Record));
        assert_eq!(links_of(&graph, 1), Some(vec![]));

        graph.insert_tombstone(9);
        assert_eq!(graph.entry(9), Some(Entry::Tombstone));
        assert_eq!(graph.links(9), None);
        assert_eq!(graph.entry(8), None);
        Ok(())
    }
}
