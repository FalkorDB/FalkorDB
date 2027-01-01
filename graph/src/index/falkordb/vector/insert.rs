//! Writing into one graph (#4030, Design "Algorithm", "Deletes and updates", "Identical vectors").
//!
//! [`GraphWriter`] edits one graph no reader searches yet: a write's W, or the pending graph a fold
//! builds. [`Linker`] chooses the links.
//!
//! **An insert** searches the graph for the new vector, prunes what the search expanded to at most
//! R = 2M links, and adds a reverse link to each. A list has room for ⌈1.1R⌉ links; one more prunes
//! it to R.
//!
//! **The guard.** An id that a prune leaves with no link from a live record is linked again
//! ([`GraphWriter::relink`]). Closed groups, whose only links come from each other, are left to the
//! merge's walk (#4318), and so is an id no host near takes and none of the last resort's.
//!
//! **A tombstone** repairs nothing: a search passes the dead record in one hop. **A rewrite**, an
//! insert of an id that has a record here, first removes that record and repairs the lists that
//! linked to it.
//!
//! **Ids a newer graph decides.** A fold or a merge writes a graph that newer graphs of the version
//! may hide entries of: an id one of them has an entry for is dead here, as a reader finds it, and
//! its vector may be gone. The writer never scores it, passes it in one hop, never relinks it and
//! never edits its list. [`GraphWriter::insert_as_is`] writes such an id's record.
//!
//! **A writer that returns an error is done.** Its graph may be half written: the caller drops the
//! writer and publishes nothing.

use std::mem;
use std::ops::Deref;
use std::sync::Arc;

use roaring::RoaringTreemap;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use super::error::WriteError;
use super::linker::{Linker, List, WriteOptions};
use super::search::{Buffers, Candidate};
use super::search_graph::{Entry, Links, VectorSearchGraph, iter_ids};
use crate::graph::attribute_store::AttributeStore;

/// The entry point is chosen again when the graph reaches this many records, then at each doubling.
const FIRST_MEDOID: u64 = 64;

/// How many records' distances a choice of the entry point holds at once.
const MEDOID_BATCH: usize = 1024;

/// How many live records the guard's last resort looks at. Without a cap it would read every
/// vector for one id; this many distances is about an insert's own search.
const LAST_RESORT: usize = 1024;

impl VectorSearchGraph {
    /// Whether this graph has a live record of `id`: a record, and no entry in a graph of `newer`.
    fn is_live(
        &self,
        newer: &[Arc<Self>],
        id: u64,
    ) -> bool {
        self.entry(id) == Some(Entry::Record)
            && !newer.iter().any(|graph| graph.entry(id).is_some())
    }

    /// The ids this graph has a live record of, ascending.
    fn live_ids<'a>(
        &'a self,
        newer: &'a [Arc<Self>],
    ) -> impl Iterator<Item = u64> + 'a {
        self.record_ids().filter(move |&id| self.is_live(newer, id))
    }
}

/// Whether the ids from one to `distance` past it are few enough for an array of counts: at most 4
/// for each of `records`, and for 65,536 more, as a small graph's may lie further apart.
const fn are_dense(
    distance: u64,
    records: u64,
) -> bool {
    distance < records.saturating_add(65_536).saturating_mul(4)
}

/// How many live records link to each id, where the ids lie close together: an array.
#[derive(Clone, Default)]
struct DenseCounts {
    /// The id of `counts[0]`.
    first: u64,
    counts: Vec<u32>,
}

impl DenseCounts {
    /// `id`'s place in `counts`: past the end if it has none, on either side.
    const fn index(
        &self,
        id: u64,
    ) -> usize {
        id.wrapping_sub(self.first) as usize
    }

    /// Grows to have a place for `id`, if the ids are dense still. Whether it has one now.
    fn reach(
        &mut self,
        id: u64,
        records: u64,
    ) -> bool {
        let len = self.counts.len();
        if len == 0 {
            self.first = id;
        }
        let first = self.first.min(id);
        let last = id.max(self.first + len.saturating_sub(1) as u64);
        if !are_dense(last - first, records) {
            return false;
        }
        let wanted = (last - first) as usize + 1;
        if wanted > self.counts.capacity() {
            // An eighth to spare: `Vec`'s own growth doubles.
            self.counts.reserve_exact((wanted - len).max(len / 8));
        }
        self.counts.resize(wanted, 0);
        if first < self.first {
            // The new places go in front.
            self.counts.rotate_right(wanted - len);
            self.first = first;
        }
        true
    }
}

/// How many live records link to each id.
#[derive(Clone)]
enum LinkCounts {
    Dense(DenseCounts),
    /// Ids too far apart for an array. Counts that came here stay.
    Sparse(FxHashMap<u64, u32>),
}

impl LinkCounts {
    /// An empty map with room for `records` ids.
    fn map_for(records: u64) -> FxHashMap<u64, u32> {
        FxHashMap::with_capacity_and_hasher(records as usize, FxBuildHasher)
    }

    fn get(
        &self,
        id: u64,
    ) -> u32 {
        let count = match self {
            Self::Dense(dense) => dense.counts.get(dense.index(id)),
            Self::Sparse(counts) => counts.get(&id),
        };
        count.copied().unwrap_or_default()
    }

    /// One more record links to `id`, in a graph of `records`.
    fn increment(
        &mut self,
        id: u64,
        records: u64,
    ) {
        if let Self::Dense(dense) = self
            && dense.index(id) >= dense.counts.len()
            && !dense.reach(id, records)
        {
            let mut counts = Self::map_for(records);
            let places = mem::take(&mut dense.counts).into_iter().enumerate();
            let linked = places.filter(|&(_, count)| count > 0);
            counts.extend(linked.map(|(at, count)| (dense.first + at as u64, count)));
            *self = Self::Sparse(counts);
        }
        match self {
            Self::Dense(dense) => {
                let at = dense.index(id);
                dense.counts[at] += 1;
            }
            Self::Sparse(counts) => *counts.entry(id).or_default() += 1,
        }
    }

    /// The count of `id`, if it has a place here.
    fn get_mut(
        &mut self,
        id: u64,
    ) -> Option<&mut u32> {
        match self {
            Self::Dense(dense) => {
                let at = dense.index(id);
                dense.counts.get_mut(at)
            }
            Self::Sparse(counts) => counts.get_mut(&id),
        }
    }
}

/// The live records that link to each id.
#[derive(Clone)]
enum InLinks {
    /// Which ones, in no order that matters.
    Lists(FxHashMap<u64, Vec<u64>>),
    /// How many, and for the ids that have a list, which ones.
    Counts(LinkCounts, FxHashMap<u64, Vec<u64>>),
}

impl InLinks {
    fn count(
        &self,
        id: u64,
    ) -> usize {
        match self {
            Self::Lists(lists) => lists.get(&id).map_or(0, Vec::len),
            Self::Counts(counts, _) => counts.get(id) as usize,
        }
    }

    /// The live `id` links to each of `links` from now on, in a graph of `records`.
    fn add(
        &mut self,
        id: u64,
        links: &[u64],
        records: u64,
    ) {
        for &link in links {
            let list = match self {
                Self::Lists(lists) => Some(lists.entry(link).or_default()),
                Self::Counts(counts, lists) => {
                    counts.increment(link, records);
                    lists.get_mut(&link)
                }
            };
            if let Some(list) = list {
                list.push(id);
            }
        }
    }

    /// The live `id` links to none of `links` any more.
    fn remove(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<(), WriteError> {
        for &link in links {
            let not_linked = WriteError::NotLinked { id, link };
            let list = match self {
                Self::Lists(lists) => Some(lists.get_mut(&link).ok_or(not_linked)?),
                Self::Counts(counts, lists) => {
                    let count = counts.get_mut(link).filter(|count| **count > 0);
                    *count.ok_or(not_linked)? -= 1;
                    lists.get_mut(&link)
                }
            };
            if let Some(list) = list {
                let at = list.iter().position(|&linker| linker == id);
                list.swap_remove(at.ok_or(not_linked)?);
            }
        }
        Ok(())
    }
}

/// One graph being written, and what the guard needs of it.
///
/// Its caller keeps one thing true: a live record's vector is in the attribute store each call is
/// given. So a write that takes the vectors of several ids writes their tombstones first.
#[derive(Clone)]
pub struct GraphWriter {
    graph: VectorSearchGraph,
    /// The version's graphs newer than this one, whose entries hide its own.
    newer: Vec<Arc<VectorSearchGraph>>,
    options: WriteOptions,
    in_links: InLinks,
    /// The record count at which the entry point is next chosen again.
    next_medoid: u64,
    /// The linker's, between two [`Self::insert`]s.
    buffers: Buffers<'static>,
}

impl GraphWriter {
    /// Goes on writing `graph`, a small one: a write's W. `options.m` is the graph's, and `newer`
    /// are the version's graphs newer than it, in any order. Reads every list, and keeps the
    /// linkers of each id. An entry point a newer graph decides moves to a live record.
    pub fn new(
        graph: VectorSearchGraph,
        options: WriteOptions,
        newer: &[Arc<VectorSearchGraph>],
    ) -> Result<Self, WriteError> {
        Self::with(graph, options, newer, InLinks::Lists(FxHashMap::default()))
    }

    /// Goes on writing main. It keeps only how many link to each id, so a rewrite reads every list
    /// to find them: a merge has none, as its delete step comes first. It writes the graph
    /// [`Self::new`] would.
    pub fn over_main(
        graph: VectorSearchGraph,
        options: WriteOptions,
        newer: &[Arc<VectorSearchGraph>],
    ) -> Result<Self, WriteError> {
        let counts = LinkCounts::Dense(DenseCounts {
            first: 0,
            counts: Vec::with_capacity(graph.record_count() as usize),
        });
        let in_links = InLinks::Counts(counts, FxHashMap::default());
        Self::with(graph, options, newer, in_links)
    }

    /// Goes on writing a large graph that first takes `tombstones`, and then replaces the records of
    /// `rewritten` alone: a fold's P. The tombstones go in at once, before any list is read, so a
    /// record they delete is never read; a deleted entry point hands over as one a newer graph
    /// decides does. It keeps how many link to each id, and which ones for `rewritten`, so a
    /// rewrite of one of them reads no other list. It writes the graph [`Self::new`] would over
    /// `graph` with `tombstones`.
    pub fn rewriting(
        mut graph: VectorSearchGraph,
        options: WriteOptions,
        newer: &[Arc<VectorSearchGraph>],
        tombstones: &RoaringTreemap,
        rewritten: &RoaringTreemap,
    ) -> Result<Self, WriteError> {
        graph.insert_tombstones(tombstones);
        let mut lists = FxHashMap::default();
        iter_ids(rewritten).for_each(|id| {
            lists.insert(id, Vec::new());
        });
        let counts = LinkCounts::Sparse(LinkCounts::map_for(graph.record_count()));
        Self::with(graph, options, newer, InLinks::Counts(counts, lists))
    }

    fn with(
        graph: VectorSearchGraph,
        options: WriteOptions,
        newer: &[Arc<VectorSearchGraph>],
        in_links: InLinks,
    ) -> Result<Self, WriteError> {
        let mut writer = Self {
            next_medoid: FIRST_MEDOID.max((graph.record_count() + 1).next_power_of_two()),
            graph,
            newer: newer.to_vec(),
            options,
            in_links,
            buffers: Buffers::default(),
        };
        // The records are read where they are: the in-links borrow apart from the graph.
        let Self {
            graph,
            newer,
            in_links,
            ..
        } = &mut writer;
        let mut links = Vec::new();
        for id in graph.live_ids(newer) {
            links.clear();
            links.extend(graph.links(id).into_iter().flat_map(Links::iter));
            in_links.add(id, &links, graph.record_count());
        }
        // A newer graph may decide the entry point. No list takes it, as a newer id is never
        // added: the new one links instead to what the old one led to, through one more dead
        // record as a search passes one. First to what no live record links to, in its room or
        // in place of a spare link, as a deleted entry point's hand-over does; then to the rest
        // while it has room, as a live linker may itself be reached only through the old one.
        // What is left is the merge's walk's.
        if let Some(old) = writer.graph.entry_point()
            && !writer.is_live(old)
        {
            let links = writer.led_to(old);
            if let Some(entry_point) = writer.move_entry_point(&links)? {
                let live: Vec<u64> = links
                    .into_iter()
                    .filter(|&id| id != entry_point && writer.is_live(id))
                    .collect();
                writer.hand_over(entry_point, live)?;
            }
        }
        Ok(writer)
    }

    /// Links from the new `entry_point` to `live`, what the old one led to, as [`Self::with`] says.
    fn hand_over(
        &mut self,
        entry_point: u64,
        live: Vec<u64>,
    ) -> Result<(), WriteError> {
        for &id in &live {
            if self.in_links.count(id) == 0 && !self.link_if_room(entry_point, id)? {
                self.replace_spare(entry_point, id)?;
            }
        }
        for id in live {
            if !self.links(entry_point).contains(&id) && !self.link_if_room(entry_point, id)? {
                break;
            }
        }
        Ok(())
    }

    /// The graph as written so far, for a query in the same write.
    pub const fn graph(&self) -> &VectorSearchGraph {
        &self.graph
    }

    pub(super) const fn options(&self) -> WriteOptions {
        self.options
    }

    pub fn into_graph(self) -> VectorSearchGraph {
        self.graph
    }

    /// Breaks the writer, as only a bug could: it takes every record for one nothing links to.
    #[cfg(all(test, feature = "vector-index"))]
    pub fn forget_linkers(&mut self) {
        self.in_links = InLinks::Lists(FxHashMap::default());
    }

    /// Makes `id`'s entry a tombstone. A record it has keeps its links. Nothing is repaired.
    pub fn insert_tombstone(
        &mut self,
        id: u64,
    ) -> Result<(), WriteError> {
        let links = self.links(id);
        if self.is_live(id) {
            self.in_links.remove(id, &links)?;
        }
        self.graph.insert_tombstone(id);
        if self.graph.entry_point() == Some(id)
            && let Some(entry_point) = self.move_entry_point(&links)?
            && !self.links(entry_point).contains(&id)
            && !self.link_if_room(entry_point, id)?
        {
            // What only the old entry point led to stays one hop away, through it.
            self.replace_spare(entry_point, id)?;
        }
        Ok(())
    }

    /// Makes `id`'s entry a record, linked by its vector in `attributes`. A tombstone of it goes. A
    /// record it had is removed first, and the lists that linked to it are repaired.
    ///
    /// # Errors
    /// If a newer graph has an entry for `id` ([`Self::insert_as_is`] writes it), or `attributes`
    /// holds no vector of the index's dimension for it.
    pub fn insert(
        &mut self,
        attributes: &AttributeStore,
        id: u64,
    ) -> Result<(), WriteError> {
        if self.newer_has(id) {
            return Err(WriteError::NewerDecides(id));
        }
        let buffers = mem::take(&mut self.buffers);
        let mut linker = Linker::with_buffers(attributes, self.options, buffers);
        let vector = linker.vector(id).ok_or(WriteError::NoVector(id))?;
        if self.graph.links(id).is_some() {
            self.remove(&mut linker, id)?;
        }
        let candidates = linker.expanded(&self.graph, &self.newer, vector);
        let links = linker.prune(id, candidates);
        self.link_round(&mut linker, &[(id, links)])?;
        self.buffers = linker.buffers.recycled();
        Ok(())
    }

    /// Inserts a round of records whose links were chosen against the graph before it (#4317):
    /// every record of the round with its links, then each one's reverse links in the round's
    /// order, then the guard. An id of the round left with no link to it, as one whose search found
    /// nothing, is linked again.
    ///
    /// The round's ids are distinct, and none has a record yet. Each list holds at most R links,
    /// not its own id, and each link names a live record of the graph or of the round.
    pub(super) fn insert_round(
        &mut self,
        attributes: &AttributeStore,
        round: &[(u64, Vec<u64>)],
    ) -> Result<(), WriteError> {
        self.link_round(&mut Linker::new(attributes, self.options), round)
    }

    /// [`Self::insert_round`], with a linker at hand.
    fn link_round(
        &mut self,
        linker: &mut Linker,
        round: &[(u64, impl Deref<Target = [u64]>)],
    ) -> Result<(), WriteError> {
        for (id, links) in round {
            self.graph.insert_record(*id, links)?;
            self.in_links.add(*id, links, self.graph.record_count());
        }
        if !self.graph.entry_point().is_some_and(|e| self.is_live(e))
            && let Some(&(id, _)) = round.first()
        {
            self.graph.set_entry_point(id)?;
        }
        let mut dropped = Vec::new();
        for (id, links) in round {
            for &host in &**links {
                // A host of the round may link to `id` already.
                let linked = self.graph.links(host).map(Links::iter);
                if linked.is_some_and(|mut linked| linked.any(|link| link == *id)) {
                    continue;
                }
                if !self.link_if_room(host, *id)? {
                    let mut list = self.list(host);
                    list.push(*id);
                    self.set_or_prune(linker, host, &list, &mut dropped)?;
                }
            }
        }
        self.guard(linker, dropped)?;
        for &(id, _) in round {
            if self.is_stranded(id) {
                self.relink(linker, id, &[])?;
            }
        }
        if self.graph.record_count() >= self.next_medoid {
            // A round can pass more than one doubling.
            self.next_medoid = (self.graph.record_count() + 1).next_power_of_two();
            self.choose_entry_point(linker)?;
        }
        Ok(())
    }

    /// Makes `id`'s entry a record with these links, as they are: no search, no reverse link, no
    /// repair. A newer graph decides `id`, so no search here scores it and nothing need link to it.
    /// A link may name an id with no record yet: until it has one, the writer passes it by.
    ///
    /// # Errors
    /// If no newer graph has an entry for `id`, or a list is past its room.
    pub fn insert_as_is(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<(), WriteError> {
        if !self.newer_has(id) {
            return Err(WriteError::NoNewerDecides(id));
        }
        self.graph.insert_record(id, links)
    }

    /// The version's graphs newer than this one, as the writer was opened with.
    pub fn newer(&self) -> &[Arc<VectorSearchGraph>] {
        &self.newer
    }

    /// Whether a newer graph has an entry for `id`: then its entry here is dead.
    pub fn newer_has(
        &self,
        id: u64,
    ) -> bool {
        self.newer.iter().any(|graph| graph.entry(id).is_some())
    }

    pub(super) fn is_live(
        &self,
        id: u64,
    ) -> bool {
        self.graph.is_live(&self.newer, id)
    }

    pub(super) fn live_ids(&self) -> impl Iterator<Item = u64> {
        self.graph.live_ids(&self.newer)
    }

    /// The links of `id`'s record, a deleted one's included, read in place. None if it has no record.
    pub(super) fn iter_links(
        &self,
        id: u64,
    ) -> impl Iterator<Item = u64> {
        self.graph.iter_links(id)
    }

    /// [`Self::iter_links`]'s links, copied into a list. Collecting that iterator instead costs an
    /// insert about 1% more instructions, and the open of a fold's writer 10%.
    pub(super) fn links(
        &self,
        id: u64,
    ) -> Vec<u64> {
        self.graph
            .links(id)
            .map_or_default(|links| links.iter().collect())
    }

    /// [`Self::links`], on the stack.
    fn list(
        &self,
        id: u64,
    ) -> List {
        self.graph
            .links(id)
            .map_or_default(|links| links.iter().collect())
    }

    /// The live records that link to `id`, ascending.
    fn linkers(
        &self,
        id: u64,
    ) -> Vec<u64> {
        let (InLinks::Lists(lists) | InLinks::Counts(_, lists)) = &self.in_links;
        if let Some(linkers) = lists.get(&id) {
            let mut linkers = linkers.clone();
            linkers.sort_unstable();
            return linkers;
        }
        // Unlisted: with lists for every id, it has no linker, and its count is 0.
        let ids = self.live_ids().filter(|&of| self.list(of).contains(&id));
        ids.take(self.in_links.count(id)).collect()
    }

    /// Replaces a live record's links.
    pub(super) fn set_links(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<(), WriteError> {
        let (mut gone, mut new) = (self.list(id), List::from_slice(links));
        new.retain(|link| !gone.contains(link));
        gone.retain(|link| !links.contains(link));
        self.in_links.remove(id, &gone)?;
        self.graph.set_links(id, links)?;
        self.in_links.add(id, &new, self.graph.record_count());
        Ok(())
    }

    /// Gives the live `host` the links `list`, pruned to R if they pass its room. The prune takes
    /// the live links of a deleted one in its place. It cannot score an id a newer graph decides:
    /// those follow the pruned links while there is room, the lowest ids first. What it leaves with
    /// no incoming link goes in `dropped`, with `host`.
    fn set_or_prune(
        &mut self,
        linker: &mut Linker,
        host: u64,
        list: &[u64],
        dropped: &mut Vec<(u64, u64)>,
    ) -> Result<(), WriteError> {
        if list.len() <= self.graph.max_links() {
            return self.set_links(host, list);
        }
        let (mut newer, list): (List, List) =
            list.iter().copied().partition(|&id| self.newer_has(id));
        let mut near = self.replace_dead(&list);
        near.retain(|id| *id != host);
        let vector = linker.vector(host).ok_or(WriteError::NoVector(host))?;
        let candidates = linker.candidates(vector, &near);
        let mut links = linker.prune(host, candidates);
        newer.sort_unstable();
        let room = self.graph.max_links().saturating_sub(links.len());
        let (kept, cut) = newer.split_at(room.min(newer.len()));
        links.extend_from_slice(kept);
        self.set_links(host, &links)?;
        // What a decided id cut led to loses that route: the guard asks after it too.
        near.extend(self.replace_dead(cut));
        near.sort_unstable();
        near.dedup();
        near.retain(|id| *id != host && self.in_links.count(*id) == 0);
        dropped.extend(near.into_iter().map(|id| (id, host)));
        Ok(())
    }

    /// Links again each (id, host) a prune of `host` dropped, if nothing has linked to it since.
    fn guard(
        &mut self,
        linker: &mut Linker,
        dropped: Vec<(u64, u64)>,
    ) -> Result<(), WriteError> {
        for (id, host) in dropped {
            if self.is_stranded(id) {
                let mut near = self.links(host);
                near.push(host);
                self.relink(linker, id, &near)?;
            }
        }
        Ok(())
    }

    /// The live ids the dead `id` links to, and in place of a dead one the live ids it links to,
    /// each once, in its list's order.
    fn led_to(
        &self,
        id: u64,
    ) -> Vec<u64> {
        let mut seen = FxHashSet::default();
        let mut led_to = Vec::new();
        for link in self.links(id) {
            let next = if self.is_live(link) {
                vec![link]
            } else {
                self.links(link)
            };
            led_to.extend(
                next.into_iter()
                    .filter(|&id| self.is_live(id) && seen.insert(id)),
            );
        }
        led_to
    }

    /// The live ids of `list`, and those its dead ids link to, each once.
    fn replace_dead(
        &self,
        list: &[u64],
    ) -> List {
        let mut near = List::new();
        for &link in list {
            if self.is_live(link) {
                near.push(link);
            } else {
                near.extend(self.list(link).into_iter().filter(|&id| self.is_live(id)));
            }
        }
        near.sort_unstable();
        near.dedup();
        near
    }

    /// Whether no search can reach the live `id` through a live record's link.
    pub(super) fn is_stranded(
        &self,
        id: u64,
    ) -> bool {
        self.in_links.count(id) == 0 && self.graph.entry_point() != Some(id) && self.is_live(id)
    }

    /// The live `host` links to `id` too, if its list, which must not hold `id`, has room.
    pub(super) fn link_if_room(
        &mut self,
        host: u64,
        id: u64,
    ) -> Result<bool, WriteError> {
        let mut links = self.list(host);
        let room = links.len() < self.graph.max_links();
        if room {
            links.push(id);
            self.graph.set_links(host, &links)?;
            self.in_links.add(host, &[id], self.graph.record_count());
        }
        Ok(room)
    }

    /// Links to the stranded `id` from one of `near`, or else from one of the first
    /// [`LAST_RESORT`] live records. If none can take it, it is left to the merge's walk (#4318).
    fn relink(
        &mut self,
        linker: &mut Linker,
        id: u64,
        near: &[u64],
    ) -> Result<(), WriteError> {
        if !self.link_from(linker, id, near)? {
            let hosts: Vec<u64> = self.live_ids().take(LAST_RESORT).collect();
            self.link_from(linker, id, &hosts)?;
        }
        Ok(())
    }

    /// Links to `id` from one of `hosts`: the closest with room, or else the closest with a link
    /// it can give up, to an id another live record links to. False if none has either.
    fn link_from(
        &mut self,
        linker: &mut Linker,
        id: u64,
        hosts: &[u64],
    ) -> Result<bool, WriteError> {
        let vector = linker.vector(id).ok_or(WriteError::NoVector(id))?;
        // Dead hosts go before the scoring: a newer graph's ids are never scored.
        let hosts: Vec<u64> = hosts
            .iter()
            .copied()
            .filter(|&host| host != id && self.is_live(host))
            .collect();
        let mut hosts = linker.candidates(vector, &hosts);
        hosts.sort_unstable_by(Candidate::order);
        let mut linked = false;
        for link in [Self::link_if_room, Self::replace_spare] {
            for host in &hosts {
                linked = linked || link(self, host.id, id)?;
            }
        }
        linker.buffers.keep_candidates(hosts);
        Ok(linked)
    }

    /// Links from `host` to `id` in place of its last link to an id another live record links to.
    /// False if it has none.
    fn replace_spare(
        &mut self,
        host: u64,
        id: u64,
    ) -> Result<bool, WriteError> {
        let mut links = self.links(host);
        let mut last_first = links.iter_mut().rev();
        let Some(spare) = last_first.find(|link| self.in_links.count(**link) > 1) else {
            return Ok(false);
        };
        *spare = id;
        self.set_links(host, &links)?;
        Ok(true)
    }

    /// Removes `id`'s record, and repairs the live lists that linked to it. A deleted record's link
    /// to it stays: `id` is about to have a record again.
    fn remove(
        &mut self,
        linker: &mut Linker,
        id: u64,
    ) -> Result<(), WriteError> {
        let old_links = self.list(id);
        let mut linkers = self.linkers(id);
        if self.is_live(id) {
            self.in_links.remove(id, &old_links)?;
        }
        self.graph.remove_record(id)?;
        // Those `id` led a search to: its live links, and those of its dead ones.
        let near = self.replace_dead(&old_links);
        if self.graph.entry_point().is_none()
            && let Some(entry_point) = self.move_entry_point(&near)?
            && !linkers.contains(&entry_point)
        {
            // It leads to them now, as if it had linked to `id`.
            linkers.push(entry_point);
        }
        let mut links = old_links;
        links.retain(|link| self.is_live(*link));
        let mut added = linker.repair_links(&linkers, &links);
        let mut dropped = Vec::new();
        for &host in &linkers {
            let mut list = self.list(host);
            list.retain(|link| *link != id);
            for (_, link) in added.extract_if(.., |(owner, _)| *owner == host) {
                if !list.contains(&link) {
                    list.push(link);
                }
            }
            self.set_or_prune(linker, host, &list, &mut dropped)?;
        }
        self.guard(linker, dropped)?;
        // Those only `id` led to, which no list took.
        for &link in &near {
            if self.is_stranded(link) {
                self.relink(linker, link, &[&linkers[..], &near].concat())?;
            }
        }
        Ok(())
    }

    /// The entry point is dead or gone: the first live one of `near` takes its place, or else the
    /// first live record. It is returned.
    fn move_entry_point(
        &mut self,
        near: &[u64],
    ) -> Result<Option<u64>, WriteError> {
        let near = near.iter().copied().find(|&id| self.is_live(id));
        let entry_point = near.or_else(|| self.live_ids().next());
        if let Some(id) = entry_point {
            self.graph.set_entry_point(id)?;
        }
        Ok(entry_point)
    }

    /// Makes the live record closest to the mean of the live vectors the entry point.
    pub(super) fn choose_entry_point(
        &mut self,
        linker: &mut Linker,
    ) -> Result<(), WriteError> {
        // As long as a vector read: the index's dimension alone may be past what can be allocated.
        let (mut sums, mut count) = (Vec::new(), 0u64);
        for id in self.live_ids() {
            count += 1;
            if let Some(vector) = linker.vector(id) {
                sums.resize(vector.len(), 0.0f64);
                for (sum, &x) in sums.iter_mut().zip(&**vector) {
                    *sum += f64::from(x);
                }
            }
        }
        let mean: Vec<f32> = sums.iter().map(|s| (s / count as f64) as f32).collect();
        let old = self.graph.entry_point();
        // A batch at a time: a candidate of each record at once would take 80 bytes a record.
        let (mut live, mut ids) = (self.live_ids(), Vec::with_capacity(MEDOID_BATCH));
        let mut closest = None;
        loop {
            ids.clear();
            ids.extend(live.by_ref().take(MEDOID_BATCH));
            if ids.is_empty() {
                break;
            }
            let batch = linker.candidates(&mean, &ids).into_iter();
            closest = batch.chain(closest).min_by(Candidate::order);
        }
        drop(live);
        if let Some(closest) = closest {
            self.graph.set_entry_point(closest.id)?;
        }
        // The old one may have had no incoming link: as the entry point it needed none.
        if let Some(old) = old
            && self.is_stranded(old)
        {
            self.relink(linker, old, &self.links(old))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::ops::Range;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::delete_step::DeleteStep;
    use super::super::error::TestResult;
    use super::super::search::{SearchOptions, search};
    use super::*;
    use crate::graph::shared_vector::{SharedVector, counting_allocator};
    use crate::index::falkordb::online_build::{Workers, test_spawn};
    use crate::runtime::value::Value;
    use crate::vector_kernels::Kernel;
    use crate::vector_kernels::Metric::{self, Cosine, Euclidean, Ip};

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

    type OpenWriter = fn(
        VectorSearchGraph,
        WriteOptions,
        &[Arc<VectorSearchGraph>],
    ) -> Result<GraphWriter, WriteError>;
    /// A graph under test, the vectors of its attribute store, and what its entries must be.
    struct Written {
        writer: GraphWriter,
        attributes: AttributeStore,
        vectors: BTreeMap<u64, Vec<f32>>,
        tombstones: BTreeSet<u64>,
        /// Records a newer graph decides.
        decided: BTreeSet<u64>,
    }

    impl Written {
        fn new(options: WriteOptions) -> TestResult<Self> {
            Ok(Self {
                writer: GraphWriter::new(VectorSearchGraph::new(options.m as u64), options, &[])?,
                attributes: AttributeStore::new(),
                vectors: BTreeMap::new(),
                tombstones: BTreeSet::new(),
                decided: BTreeSet::new(),
            })
        }

        fn set_vector(
            &mut self,
            id: u64,
            vector: Vec<f32>,
        ) {
            let value = Value::VecF32(SharedVector::new(&vector));
            let row = FxHashMap::from_iter([(id, vec![(ATTRIBUTE, value)])]);
            self.attributes.insert_attrs(&row).unwrap();
            self.vectors.insert(id, vector);
            self.tombstones.remove(&id);
        }

        fn insert(
            &mut self,
            id: u64,
            vector: Vec<f32>,
        ) -> TestResult {
            self.set_vector(id, vector);
            self.writer.insert(&self.attributes, id)?;
            Ok(())
        }

        fn delete(
            &mut self,
            id: u64,
        ) -> TestResult {
            self.attributes.remove_all(&RoaringTreemap::from_iter([id]));
            self.writer.insert_tombstone(id)?;
            self.vectors.remove(&id);
            self.tombstones.insert(id);
            Ok(())
        }

        fn search(
            &self,
            query: &[f32],
            ef_runtime: usize,
            k: usize,
        ) -> TestResult<Vec<u64>> {
            let written = self.writer.options;
            let options = SearchOptions {
                metric: written.metric,
                dimension: written.dimension,
                attribute: ATTRIBUTE,
                ef_runtime,
            };
            let newer = self.writer.newer().iter().map(AsRef::as_ref);
            let graphs: Vec<&VectorSearchGraph> = newer.chain([self.writer.graph()]).collect();
            let rows = search(&graphs, &self.attributes, options, query, k)?;
            Ok(rows.into_iter().map(|row| row.0).collect())
        }

        /// The live ids no search finds, whatever its list's size.
        fn missed(&self) -> TestResult<Vec<u64>> {
            let (query, all) = (vec![1.0; self.writer.options.dimension], self.vectors.len());
            let found: BTreeSet<u64> = self.search(&query, all, all)?.into_iter().collect();
            let missed = self.vectors.keys().filter(|id| !found.contains(id));
            Ok(missed.copied().collect())
        }

        /// The `k` live ids closest to `query` by exact search, in the rows' order.
        fn exact(
            &self,
            query: &[f32],
            k: usize,
        ) -> Vec<u64> {
            let kernel = Kernel::new(self.writer.options.metric);
            let norm = kernel.squared_norm(query);
            let score = |v: &[f32]| kernel.one(query, norm, v, kernel.squared_norm(v));
            let scored = self.vectors.iter().map(|(&id, v)| (score(v), id));
            let mut all: Vec<(f32, u64)> = scored.collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            all.into_iter().take(k).map(|row| row.1).collect()
        }

        /// L1's claim on one graph, and what the writer keeps true of its lists.
        fn check(&self) {
            let graph = self.writer.graph();
            let ids: BTreeSet<u64> = graph.record_ids().chain(graph.tombstone_ids()).collect();
            let mut linkers: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            for &id in &ids {
                let live = self.vectors.contains_key(&id);
                let dead = self.tombstones.contains(&id) || self.decided.contains(&id);
                assert_ne!(live, dead, "{id}");
                let record = !self.tombstones.contains(&id);
                let expected = [Entry::Tombstone, Entry::Record][usize::from(record)];
                assert_eq!(graph.entry(id), Some(expected), "{id}");
                let links = self.writer.links(id);
                let distinct: BTreeSet<u64> = links.iter().copied().collect();
                assert_eq!(distinct.len(), links.len(), "{id} links twice to one");
                assert!(!distinct.contains(&id), "{id} links to itself");
                for link in links {
                    assert!(graph.links(link).is_some(), "{link} has no record");
                    if live {
                        linkers.entry(link).or_default().push(id);
                    }
                }
            }
            let all = self.vectors.len() + self.tombstones.len() + self.decided.len();
            assert_eq!(ids.len(), all);
            for id in ids {
                let expected = linkers.remove(&id).unwrap_or_default();
                assert_eq!(self.writer.in_links.count(id), expected.len());
                assert_eq!(self.writer.linkers(id), expected);
            }
            if !self.vectors.is_empty() {
                assert!(self.writer.is_live(graph.entry_point().unwrap()));
            }
        }
    }

    fn random_vector(
        rng: &mut StdRng,
        dimension: usize,
    ) -> Vec<f32> {
        (0..dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect()
    }

    /// `written` after `steps` random writes over 300 ids from `first`: inserts and rewrites, of
    /// new vectors or of copies of `distinct` ones, and one delete in 4 if there are `deletes`.
    fn churn(
        written: &mut Written,
        rng: &mut StdRng,
        first: u64,
        steps: usize,
        distinct: Option<usize>,
        deletes: bool,
    ) -> TestResult {
        let dimension = written.writer.options.dimension;
        let copied: Vec<Vec<f32>> = (0..distinct.unwrap_or(0))
            .map(|_| random_vector(rng, dimension))
            .collect();
        for _ in 0..steps {
            let id = first + rng.random_range(0..300);
            if deletes && rng.random_range(0..4) == 0 {
                written.delete(id)?;
            } else if copied.is_empty() {
                written.insert(id, random_vector(rng, dimension))?;
            } else {
                written.insert(id, copied[rng.random_range(0..copied.len())].clone())?;
            }
        }
        Ok(())
    }

    /// L1 on one graph (Lean's `WriteEntries`), and the lists' own rules, against plain maps.
    #[test]
    fn an_id_is_what_its_last_write_made_it() -> TestResult {
        let (small, main): (OpenWriter, OpenWriter) = (GraphWriter::new, GraphWriter::over_main);
        let cases = [
            (1, Euclidean, small),
            (2, Cosine, main),
            (4, Ip, small),
            (16, Euclidean, main),
        ];
        for (m, metric, open) in cases {
            for (first, distinct) in [(0, None), ((1 << 32) - 150, Some(20))] {
                let mut rng = StdRng::seed_from_u64(m as u64);
                let options = options(metric, 8, m);
                let mut written = Written::new(options)?;
                written.writer = open(written.writer.into_graph(), options, &[])?;
                for _ in 0..100 {
                    churn(&mut written, &mut rng, first, 20, distinct, true)?;
                    written.check();
                }
            }
        }
        Ok(())
    }

    /// Every id's list, in order, and the entry point, as one number.
    fn fingerprint(graph: &VectorSearchGraph) -> u64 {
        let lists = graph.record_ids().flat_map(|id| {
            let links = graph.links(id).into_iter().flat_map(Links::iter);
            [u64::MAX, id].into_iter().chain(links)
        });
        lists
            .chain([u64::MAX, graph.entry_point().unwrap()])
            .fold(0, |hash: u64, x| {
                (hash.rotate_left(5) ^ x).wrapping_mul(0x517C_C1B7_2722_0A95)
            })
    }

    impl GraphWriter {
        const fn has_dense_counts(&self) -> bool {
            matches!(self.in_links, InLinks::Counts(LinkCounts::Dense(_), _))
        }

        /// Each record's count is the number of live records whose list has it.
        fn check_counts(&self) {
            let mut expected: BTreeMap<u64, usize> = BTreeMap::new();
            for link in self.live_ids().flat_map(|id| self.links(id)) {
                *expected.entry(link).or_default() += 1;
            }
            for id in self.graph.record_ids() {
                let expected = expected.get(&id).copied().unwrap_or_default();
                assert_eq!(self.in_links.count(id), expected, "{id}");
            }
        }
    }

    /// The fingerprints of [`the_lists_are_the_same_in_every_version`]: a row for each M and metric,
    /// layout by layout.
    const LISTS: [[u64; 3]; 12] = [
        [
            0xBFA3_D3A0_7104_1880,
            0xAF5A_37A3_73E5_EFB6,
            0xF923_5467_E4C5_CBA6,
        ],
        [
            0x09DB_EF98_9887_5A4A,
            0xEB68_8418_5245_8142,
            0xCD62_A731_F78E_D259,
        ],
        [
            0x8379_A515_38FF_81CA,
            0x7ED4_DBFF_DBE2_3973,
            0x5C57_B1F7_867A_B6C0,
        ],
        [
            0x4DEF_4C4A_8ECB_CA6D,
            0x9DEF_9DA3_DD48_EA65,
            0xDD8F_A694_64CF_AF44,
        ],
        [
            0x3FF0_EF06_12E0_9610,
            0x2587_C1EE_F97D_FAC7,
            0x56B4_F753_E10B_F344,
        ],
        [
            0xA83E_D32E_47B3_1BBE,
            0xF923_E842_F23E_96B6,
            0x6B14_E389_7992_054C,
        ],
        [
            0x216C_A6A4_9D65_F7E4,
            0xF8B5_8190_3C53_16A5,
            0x1563_4083_B8B8_B0FE,
        ],
        [
            0x12DA_CFAB_E6E3_4DFC,
            0x614F_CE07_89A9_BA8F,
            0x385E_BF9F_7465_BFCD,
        ],
        [
            0x3D85_CDB5_02D6_7AB0,
            0xC796_B7CD_A00F_6B07,
            0xEBE5_CA5C_024D_0FF6,
        ],
        [
            0xF770_9702_D532_BBE0,
            0xF7A9_2FB5_EB1D_BE02,
            0xFD16_7681_0F94_7541,
        ],
        [
            0xFD3C_CBED_CFFC_297D,
            0xC2AD_412A_F922_DADC,
            0x5470_2B82_7A0E_9A8C,
        ],
        [
            0x91E9_2B62_2302_52BC,
            0x4729_F12F_5D25_898D,
            0x9F3D_67C0_F058_A4C0,
        ],
    ];

    /// Constraint 18 across versions of this code: the same writes give these lists, in this order,
    /// and this entry point. Only a change of the rules that choose links moves the numbers.
    ///
    /// The coordinates are small whole numbers, so distances between vectors are exact on every CPU,
    /// and often tie. The mean's are not, but no choice of the entry point here is within 0.3%.
    ///
    /// 300 ids take 1,200 writes, 1 in 5 a delete. A writer opens over that graph with tombstones
    /// and a newer graph, and rewrites 60 ids. Then it merges into a main built from ids 200 to
    /// 1,200: the delete step, the rounds and the walk, on 1, 2 and 4 threads, this one included.
    ///
    /// The ids are as above, or 1,000 times as far apart, or those only the small graph has are past
    /// 2³². So the merge counts main's in-links in an array, in a map, or in an array that turns into
    /// a map on the way.
    #[test]
    fn the_lists_are_the_same_in_every_version() -> TestResult {
        // Whether the merge's counts are an array when it opens main, and at its end.
        let layouts: [(fn(u64) -> u64, [bool; 2]); 3] = [
            (|id| id, [true, true]),
            (|id| id * 1_000, [false, false]),
            (
                |id| if id < 200 { (1 << 32) + id } else { id },
                [true, false],
            ),
        ];
        let cases = [(1, Euclidean), (2, Cosine), (8, Ip), (16, Euclidean)];
        let fingerprints = layouts
            .into_iter()
            .flat_map(|layout| cases.map(|(m, metric)| (layout, m, metric)))
            .map(|((layout, dense), m, metric)| -> TestResult<_> {
                let mut state = m as u64;
                // splitmix64, as `rand`'s generators may change with its version.
                let mut random = |below: u64| {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let x = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    (x ^ (x >> 31)) % below
                };
                let vector = |random: &mut dyn FnMut(u64) -> u64| -> Vec<f32> {
                    (0..8).map(|_| random(9) as f32 - 4.0).collect()
                };
                let options = options(metric, 8, m);
                let mut written = Written::new(options)?;
                for _ in 0..1_200 {
                    let id = layout(random(300));
                    if random(5) == 0 {
                        written.delete(id)?;
                    } else {
                        written.insert(id, vector(&mut random))?;
                    }
                }
                let first = fingerprint(written.writer.graph());

                let decided: RoaringTreemap = (0..300).step_by(10).map(layout).collect();
                let mut newer = VectorSearchGraph::new(m as u64);
                newer.insert_tombstones(&decided);
                let newer = [Arc::new(newer)];
                let tombstones = (5..300).step_by(10).map(layout).collect();
                let rewritten: RoaringTreemap = (1..300).step_by(5).map(layout).collect();
                written.writer = GraphWriter::rewriting(
                    written.writer.into_graph(),
                    options,
                    &newer,
                    &tombstones,
                    &rewritten,
                )?;
                for id in &rewritten {
                    written.insert(id, vector(&mut random))?;
                }

                (300..1_200).for_each(|id| written.set_vector(layout(id), vector(&mut random)));
                let (pending, attributes) = (written.writer.into_graph(), &written.attributes);
                let deleted = pending.record_set() | pending.tombstones();
                let merge = |pool| -> TestResult<_> {
                    let workers = Workers::on(pool);
                    let empty = VectorSearchGraph::new(m as u64);
                    let main = GraphWriter::over_main(empty, options, &[])?;
                    let ids = (200..1_200).map(layout).collect();
                    let main = main.insert_new(ids, attributes, &workers)?;
                    let main = Arc::new(main.into_graph());
                    let (step, linkers) =
                        DeleteStep::new(&main, options, deleted.clone(), decided.clone())?;
                    let next = step.run(linkers, &workers, main, attributes.clone(), 100)?;
                    let main = GraphWriter::over_main(next, options, &newer)?;
                    let opened = main.has_dense_counts();
                    let mut main = main.insert_pending(pending.clone(), attributes, &workers)?;
                    main.connect(attributes, true)?;
                    assert_eq!([opened, main.has_dense_counts()], dense);
                    main.check_counts();
                    Ok(fingerprint(main.graph()))
                };
                let merged = [
                    merge(Workers::none().spawn)?,
                    merge(test_spawn(1))?,
                    merge(test_spawn(3))?,
                ];
                assert_eq!(merged, [merged[0]; 3], "1, 2 and 4 threads");
                Ok([first, fingerprint(&pending), merged[0]])
            })
            .collect::<TestResult<Vec<_>>>()?;
        assert_eq!(fingerprints, LISTS, "{fingerprints:#018X?}");
        Ok(())
    }

    /// An insert allocates for what the graph and the writer keep, not for what it only looks at.
    /// Each bound leaves no room for one more allocation an insert.
    ///
    /// New ids grow the link blocks and the lists of linkers. Writing the same records again ends up
    /// growing neither: two a rewrite are left, its list of linkers and its list of repairs.
    #[test]
    fn an_insert_allocates_only_for_what_is_kept() -> TestResult {
        let mut newer = VectorSearchGraph::new(8);
        newer.insert_tombstone(9_999);
        let newer = [Arc::new(newer)];
        let folding: OpenWriter = |graph, options, newer| {
            let rewritten = graph.record_ids().collect();
            GraphWriter::rewriting(graph, options, newer, &RoaringTreemap::new(), &rewritten)
        };
        let options = options(Euclidean, 8, 8);
        for (open, most) in [(GraphWriter::new as OpenWriter, 1_900), (folding, 680)] {
            let mut rng = StdRng::seed_from_u64(8);
            let mut written = Written::new(options)?;
            (0..1_500).for_each(|id| written.set_vector(id, random_vector(&mut rng, 8)));
            let insert = |writer: &mut GraphWriter, mut ids: Range<u64>| -> TestResult<usize> {
                let count = counting_allocator::start();
                ids.try_for_each(|id| writer.insert(&written.attributes, id))?;
                Ok(count.allocations())
            };
            let mut writer = written.writer;
            // The commonest write: its page's slot, page, block and links, and the vector's read.
            assert_eq!(insert(&mut writer, 0..1)?, 5, "one record");
            insert(&mut writer, 1..1_000)?;
            let mut writer = open(writer.into_graph(), options, &newer)?;
            insert(&mut writer, 0..500)?;
            // Their linkers' next prunes read the dead ones' lists.
            (500..750).try_for_each(|id| writer.insert_tombstone(id))?;
            let new = insert(&mut writer, 1_000..1_500)?;
            assert!(new < most, "500 new records: {new} allocations");
            (0..4).try_for_each(|_| insert(&mut writer, 0..500).map(drop))?;
            let again = insert(&mut writer, 0..500)?;
            assert!(again < 1_400, "500 rewrites: {again} allocations");
        }
        Ok(())
    }

    /// Constraint 15, copies: 500 vectors, two more copies of each, then 300 copies of one. With a
    /// list that drops nothing, a search returns exact search's rows.
    #[test]
    fn copies_of_a_vector_stay_findable() -> TestResult {
        for m in [16, 32] {
            let mut rng = StdRng::seed_from_u64(15);
            let distinct: Vec<Vec<f32>> = (0..500).map(|_| random_vector(&mut rng, 16)).collect();
            let mut written = Written::new(options(Euclidean, 16, m))?;
            let copies = distinct.iter().cycle().take(1_500);
            for (id, vector) in (0..).zip(copies.chain([&distinct[0]; 300])) {
                written.insert(id, vector.clone())?;
            }
            assert_eq!(written.missed()?, [], "M {m}");
            assert_eq!(
                written.search(&distinct[0], 1_800, 400)?,
                written.exact(&distinct[0], 400)
            );
        }
        Ok(())
    }

    /// Constraint 15, rewrites at M 4 to 16: every live id but the entry point has a live record
    /// linking to it, and a search finds them all. The accepted case: with 20 vectors among 300
    /// ids, M 4 and 8 can miss some, in a group of copies that link only to each other.
    #[test]
    fn rewrites_strand_no_id() -> TestResult {
        let copies = Some(20);
        for (m, distinct) in [
            (8, None),
            (16, None),
            (4, copies),
            (8, copies),
            (16, copies),
        ] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut written = Written::new(options(Euclidean, 16, m))?;
            for _ in 0..12 {
                churn(&mut written, &mut rng, 0, 250, distinct, false)?;
                let mut live = written.vectors.keys();
                assert!(!live.any(|&id| written.writer.is_stranded(id)), "M {m}");
                if distinct.is_none() || m == 16 {
                    assert_eq!(written.missed()?, [], "M {m}, {distinct:?}");
                }
            }
        }
        Ok(())
    }

    /// A graph of ids on a line with these lists, `dead` ids among them, and entry point 0.
    fn line(
        m: usize,
        lists: &[(u64, &[u64])],
        dead: &[u64],
    ) -> TestResult<Written> {
        let mut written = Written::new(options(Euclidean, 1, m))?;
        let mut graph = VectorSearchGraph::new(m as u64);
        for &(id, links) in lists {
            graph.insert_record(id, links)?;
            written.set_vector(id, vec![id as f32]);
        }
        for &id in dead {
            graph.insert_tombstone(id);
        }
        graph.set_entry_point(0)?;
        written.writer = GraphWriter::new(graph, written.writer.options, &[])?;
        Ok(written)
    }

    /// 3 is reached through the dead 2 alone, which only the rewritten 1 links to.
    #[test]
    fn a_rewrite_relinks_what_a_dead_link_led_to() -> TestResult {
        let mut written = line(1, &[(0, &[1]), (1, &[0, 2]), (2, &[1, 3]), (3, &[2])], &[])?;
        assert_eq!(written.missed()?, []);
        written.delete(2)?;
        assert_eq!(written.missed()?, []);
        written.insert(1, vec![0.25])?;
        assert_eq!(written.missed()?, []);
        written.check();
        Ok(())
    }

    /// Only the entry point joins the pairs 1 and 2, 3 and 4, 5 and 6. It is deleted, or rewritten.
    /// 1, the next one, has room for more links in the first graph and none in the second. There a
    /// rewrite prunes its list, which can leave a pair alone, as any prune can.
    #[test]
    fn a_deleted_or_rewritten_entry_point_cuts_nothing_off() -> TestResult {
        for first in [&[2][..], &[2, 7, 8]] {
            let hub: [(u64, &[u64]); 3] = [(0, &[1, 3, 5]), (1, first), (2, &[1, 7, 8])];
            let back = [
                (3, &[4][..]),
                (4, &[3]),
                (5, &[6]),
                (6, &[5]),
                (7, &[1]),
                (8, &[1]),
            ];
            let pairs = [&hub[..], &back].concat();
            let mut written = line(1, &pairs, &[])?;
            assert_eq!(written.missed()?, []);
            written.delete(0)?;
            assert_eq!(written.writer.graph().entry_point(), Some(1));
            assert_eq!(written.missed()?, []);
            written.check();
            let mut written = line(1, &pairs, &[])?;
            written.insert(0, vec![9.0])?;
            written.check();
            assert!(first.len() > 1 || written.missed()?.is_empty());
        }
        Ok(())
    }

    /// Unique vectors, a quarter of the writes deletes: a search passes the dead in one hop.
    #[test]
    fn deletes_cut_nothing_off() -> TestResult {
        for m in [8, 16] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut written = Written::new(options(Euclidean, 16, m))?;
            for _ in 0..12 {
                churn(&mut written, &mut rng, 0, 250, None, true)?;
                assert_eq!(written.missed()?, [], "M {m}");
            }
        }
        Ok(())
    }

    /// Constraint 18: the same writes give the same lists, in the same order, and so do a new
    /// writer's over the graph so far, of any kind (while its records only grow: a new
    /// writer takes the next doubling from their count).
    #[test]
    fn the_same_writes_give_the_same_lists() -> TestResult {
        let write =
            |metric: Metric, open: Option<OpenWriter>| -> TestResult<Vec<(u64, Vec<u64>)>> {
                let mut rng = StdRng::seed_from_u64(18);
                let options = options(metric, 16, 2);
                let mut written = Written::new(options)?;
                for _ in 0..20 {
                    churn(&mut written, &mut rng, 0, 200, Some(60), true)?;
                    written.check();
                    if let Some(open) = open {
                        written.writer = open(written.writer.into_graph(), options, &[])?;
                    }
                }
                let ids = written.writer.graph().record_ids();
                Ok(ids.map(|id| (id, written.writer.links(id))).collect())
            };
        let lists = write(Cosine, None)?;
        assert_eq!(write(Cosine, None)?, lists);
        assert_eq!(write(Cosine, Some(GraphWriter::new))?, lists);
        assert_eq!(write(Cosine, Some(GraphWriter::over_main))?, lists);
        let half: OpenWriter = |graph, options, newer| {
            let rewritten = RoaringTreemap::from_iter(graph.record_ids().step_by(2));
            GraphWriter::rewriting(graph, options, newer, &RoaringTreemap::new(), &rewritten)
        };
        assert_eq!(write(Cosine, Some(half))?, lists);
        assert_eq!(
            write(Ip, None)?,
            write(Euclidean, None)?,
            "ip links are euclidean"
        );
        Ok(())
    }

    /// Inserts with L_build = R find the true nearest, whatever the metric.
    #[test]
    fn a_written_graph_finds_the_nearest() -> TestResult {
        for metric in [Euclidean, Cosine, Ip] {
            let mut rng = StdRng::seed_from_u64(1);
            let mut written = Written::new(options(metric, 8, 16))?;
            for id in 0..2_000 {
                written.insert(id, random_vector(&mut rng, 8))?;
            }
            let mut hits = 0;
            for _ in 0..50 {
                let query = random_vector(&mut rng, 8);
                let found = written.search(&query, 100, 10)?;
                let exact = written.exact(&query, 10);
                hits += exact.iter().filter(|id| found.contains(id)).count();
            }
            assert!(hits >= 475, "{metric:?}: {hits} of 500");
        }
        Ok(())
    }

    /// A list takes reverse links up to ⌈1.1R⌉, and one more prunes it to R at most.
    #[test]
    fn a_reverse_link_uses_the_room_then_prunes() -> TestResult {
        let mut written = Written::new(options(Euclidean, 16, 5))?;
        // Id 0 is closest to every other: each of the unit vectors links to it.
        written.insert(0, vec![0.0; 16])?;
        for id in 1..=12 {
            let mut vector = vec![0.0; 16];
            vector[id as usize] = 1.0;
            written.insert(id, vector)?;
            if id <= 11 {
                assert_eq!(written.writer.links(0).len(), id as usize);
            }
        }
        let mut linker = Linker::new(&written.attributes, written.writer.options);
        let (writer, twelve) = (&mut written.writer, Vec::from_iter(1..=12));
        writer.set_or_prune(&mut linker, 0, &twelve, &mut Vec::new())?;
        assert_eq!(writer.links(0).len(), 10);
        Ok(())
    }

    /// Ids on a line, `M` 1: R is 2, and a list holds 3. Id 5 is dead, and links to 6 and 7.
    #[test]
    fn a_prune_replaces_a_dead_link_and_the_guard_asks_the_neighbours() -> TestResult {
        let alone = [2, 3, 6, 7].map(|id| (id, &[][..]));
        let lists = [&[(0, &[1, 2, 5][..]), (1, &[0]), (5, &[6, 7])], &alone[..]].concat();
        let written = line(1, &lists, &[5])?;
        let (mut writer, attributes) = (written.writer, written.attributes);
        let mut linker = Linker::new(&attributes, writer.options);
        let mut dropped = Vec::new();
        writer.set_or_prune(&mut linker, 0, &[1, 2, 3, 5], &mut dropped)?;
        assert_eq!(writer.links(0), [1], "1 covers the rest");
        assert_eq!(dropped, [2, 3, 6, 7].map(|id| (id, 0)));
        // 1 is closer to 2 and 3 than their host 0 is.
        writer.guard(&mut linker, dropped)?;
        assert_eq!(writer.links(1), [0, 2, 3]);
        // Then 0 is the closest to 6, and 6, on its list by now, to 7.
        assert_eq!(writer.links(0), [1, 6]);
        assert_eq!(writer.links(6), [7]);
        Ok(())
    }

    /// Lists of M 1 hold 3 links. Id 9 is closest to host 1, then to 2, then to 3.
    #[test]
    fn a_stranded_id_goes_to_the_closest_host_with_room_or_a_link_to_spare() -> TestResult {
        let relinked = |near: &[u64], lists: &[(u64, &[u64])]| -> TestResult<Vec<Vec<u64>>> {
            let all = [0, 1, 2, 3, 4, 5, 6, 9].map(|id| {
                let list = lists.iter().find(|l| l.0 == id);
                (id, list.map_or(&[][..], |l| l.1))
            });
            let written = line(1, &all, &[])?;
            let (mut writer, attributes) = (written.writer, written.attributes);
            let mut linker = Linker::new(&attributes, writer.options);
            writer.relink(&mut linker, 9, near)?;
            assert_ne!(linker.buffers.take_candidates().capacity(), 0, "given back");
            Ok([1, 2, 3, 6].map(|id| writer.links(id)).to_vec())
        };
        let near = &[1, 2, 3];
        let room = relinked(near, &[(1, &[4]), (2, &[5]), (3, &[4, 5, 6])])?;
        assert_eq!(room, [vec![4], vec![5, 9], vec![4, 5, 6], vec![]]);
        // 3 alone links to 4 and 5; 6 has another linker, 0.
        let full: [(u64, &[u64]); 4] =
            [(1, &[0, 2, 3]), (2, &[0, 1, 3]), (3, &[4, 6, 5]), (0, &[6])];
        let spare = relinked(near, &full)?;
        assert_eq!(spare, [vec![0, 2, 3], vec![0, 1, 3], vec![4, 9, 5], vec![]]);
        // No host near has any to spare: a record further off takes it.
        let far = relinked(&[1, 2], &[(1, &[0, 2, 3]), (2, &[1, 4, 5])])?;
        assert_eq!(far, [vec![0, 2, 3], vec![1, 4, 5], vec![], vec![9]]);
        // The closest host has none to spare: the next one gives up its last that has.
        let next = relinked(near, &full[..3])?;
        assert_eq!(next, [vec![0, 2, 3], vec![0, 1, 9], vec![4, 6, 5], vec![]]);
        Ok(())
    }

    /// Every list of the first 1,024 live records is full, of dead ids no other links to. Id 5,000
    /// has room: the last resort finds it once it is among the first 1,024.
    #[test]
    fn the_last_resort_looks_at_a_capped_number_of_records() -> TestResult {
        let dead: Vec<u64> = (10_000..10_000 + 3 * 1024).collect();
        let full = (0..).zip(dead.chunks(3));
        let empty = [5000, 6000].iter().chain(&dead).map(|&id| (id, &[][..]));
        let lists: Vec<(u64, &[u64])> = full.chain(empty).collect();
        let written = line(1, &lists, &dead)?;
        let (mut writer, attributes) = (written.writer, written.attributes);
        let mut linker = Linker::new(&attributes, writer.options);
        writer.relink(&mut linker, 6000, &[])?;
        assert!(writer.is_stranded(6000));
        writer.insert_tombstone(1)?;
        writer.relink(&mut linker, 6000, &[])?;
        assert_eq!(writer.links(5000), [6000]);
        Ok(())
    }

    /// The entry point is always live while a record is: a deleted one hands over, to a neighbour
    /// or, with none live, to any record.
    #[test]
    fn a_deleted_entry_point_is_replaced() -> TestResult {
        let mut written = Written::new(options(Euclidean, 4, 4))?;
        let mut rng = StdRng::seed_from_u64(3);
        for id in 0..200 {
            written.insert(id, random_vector(&mut rng, 4))?;
        }
        for _ in 0..200 {
            written.check();
            let entry = written.writer.graph().entry_point().unwrap();
            written.delete(entry)?;
        }
        written.insert(500, vec![0.0; 4])?;
        assert_eq!(written.missed()?, []);
        written.check();
        Ok(())
    }

    /// At 64 records the entry point moves to the middle. The old one had no link to it, and as
    /// the entry point needed none: it gets one.
    #[test]
    fn the_entry_point_moves_to_the_middle_and_the_old_one_stays_findable() -> TestResult {
        // Nothing links down to 0.
        let links = |id: u64| {
            if id < 2 {
                vec![id + 1]
            } else {
                vec![id - 1, id % 63 + 1]
            }
        };
        let up: Vec<Vec<u64>> = (0..64).map(links).collect();
        let lists: Vec<(u64, &[u64])> = (0..).zip(up.iter().map(|links| &links[..])).collect();
        let written = line(2, &lists, &[])?;
        let (mut writer, attributes) = (written.writer, written.attributes);
        assert_eq!(writer.in_links.count(0), 0);
        writer.choose_entry_point(&mut Linker::new(&attributes, writer.options))?;
        // The mean is 31.5: 31 and 32 are as close, and the lower id wins.
        assert_eq!(writer.graph().entry_point(), Some(31));
        assert_eq!(writer.links(1), [2, 0]);
        let mut written = Written::new(options(Euclidean, 1, 4))?;
        for id in 0..64 {
            assert_eq!(written.writer.graph().entry_point(), (id > 0).then_some(0));
            written.insert(id, vec![id as f32])?;
        }
        assert_eq!(written.writer.graph().entry_point(), Some(31));
        Ok(())
    }

    /// A writer opened with tombstones gives each id the entry tombstones one at a time give,
    /// whether the graph has a live record of it, hides one, or has none, and counts the linkers of
    /// what they leave live. The entry point among them hands over at the open.
    #[test]
    fn a_writer_opened_with_tombstones_gives_their_entries() -> TestResult {
        let mut rng = StdRng::seed_from_u64(7);
        let options = options(Euclidean, 8, 4);
        let mut written = Written::new(options)?;
        churn(&mut written, &mut rng, 0, 300, None, true)?;
        let graph = written.writer.graph().clone();
        let entry_point = graph.entry_point().unwrap();
        let ids = RoaringTreemap::from_iter((0..400).step_by(7).chain([entry_point]));
        let kind = |id| (graph.entry(id), graph.links(id).is_some());
        let kinds: Vec<(Option<Entry>, bool)> = ids.iter().map(kind).collect();
        let all = [
            (Some(Entry::Record), true),
            (Some(Entry::Tombstone), true),
            (None, false),
        ];
        assert!(all.iter().all(|kind| kinds.contains(kind)), "{kinds:?}");
        let mut one_at_a_time = GraphWriter::new(graph.clone(), options, &[])?;
        ids.iter()
            .try_for_each(|id| one_at_a_time.insert_tombstone(id))?;
        written.writer = GraphWriter::rewriting(graph, options, &[], &ids, &RoaringTreemap::new())?;
        written.attributes.remove_all(&ids);
        written.vectors.retain(|id, _| !ids.contains(*id));
        written.tombstones.extend(&ids);
        written.check();
        let entries = |graph: &VectorSearchGraph| {
            let ids = graph.record_ids().chain(graph.tombstone_ids());
            let entries: Vec<(u64, Option<Entry>)> = ids.map(|id| (id, graph.entry(id))).collect();
            (graph.record_count(), entries)
        };
        let graph = written.writer.graph();
        assert_eq!(entries(graph), entries(one_at_a_time.graph()));
        assert_ne!(graph.entry_point(), Some(entry_point));
        Ok(())
    }

    /// A newer graph decides a third of the live ids: deleted since, their vectors gone. Writes go
    /// on around them. None is scored, relinked or added to a list, their own lists stay as they
    /// were, and a search passes them in one hop.
    #[test]
    fn ids_a_newer_graph_decides_are_passed_and_never_read() -> TestResult {
        for m in [1, 2, 8] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let options = options(Euclidean, 8, m);
            let mut written = Written::new(options)?;
            churn(&mut written, &mut rng, 0, 600, None, false)?;
            let mut newer = VectorSearchGraph::new(m as u64);
            // The entry point among them: the writer moves it at open.
            let entry_point = written.writer.graph().entry_point();
            let decided: Vec<u64> = written
                .vectors
                .keys()
                .copied()
                .filter(|&id| id % 3 == 0 || Some(id) == entry_point)
                .collect();
            for (n, &id) in decided.iter().enumerate() {
                if n % 2 == 0 {
                    // Deleted since: no vector.
                    newer.insert_tombstone(id);
                    written
                        .attributes
                        .remove_all(&RoaringTreemap::from_iter([id]));
                } else {
                    // Rewritten since: it has a vector, so a writer that scored it could link to it.
                    newer.insert_record(id, &[])?;
                }
                written.vectors.remove(&id);
                written.decided.insert(id);
            }
            let links_to_decided = |written: &Written| -> BTreeSet<(u64, u64)> {
                let graph = written.writer.graph();
                let links = graph
                    .record_ids()
                    .flat_map(|of| written.writer.links(of).into_iter().map(move |to| (of, to)));
                links
                    .filter(|(_, to)| written.decided.contains(to))
                    .collect()
            };
            let (before, lists) = (
                links_to_decided(&written),
                decided
                    .iter()
                    .map(|&id| written.writer.links(id))
                    .collect::<Vec<_>>(),
            );
            written.writer =
                GraphWriter::new(written.writer.into_graph(), options, &[Arc::new(newer)])?;
            written.check();
            for _ in 0..600 {
                let id = rng.random_range(0..300);
                if written.decided.contains(&id) {
                    continue;
                }
                if rng.random_range(0..4) == 0 {
                    written.delete(id)?;
                } else {
                    written.insert(id, random_vector(&mut rng, 8))?;
                }
            }
            written.check();
            assert!(links_to_decided(&written).is_subset(&before), "M {m}");
            assert_eq!(
                decided
                    .iter()
                    .map(|&id| written.writer.links(id))
                    .collect::<Vec<_>>(),
                lists
            );
            if m >= 8 {
                assert_eq!(written.missed()?, [], "M {m}");
            }
            // Its record written as it is, links and all; an insert of it is refused.
            let id = decided[0];
            written.writer.insert_as_is(id, &[decided[1], 1_000])?;
            assert_eq!(written.writer.links(id), [decided[1], 1_000]);
            assert_eq!(written.writer.graph().entry(id), Some(Entry::Record));
        }
        Ok(())
    }

    /// Ids on a line, M 1: R is 2, and a list holds 3. A newer graph decides 5, 6 and 7, which have
    /// no vector. The prune of 0 scores 1 and 3, keeps 1, then takes the decided while there is
    /// room, the lowest first. 7 is cut, and 8, which only 7 led to, is linked again.
    #[test]
    fn a_prune_keeps_ids_a_newer_graph_decides_while_there_is_room() -> TestResult {
        let mut graph = VectorSearchGraph::new(1);
        let mut written = Written::new(options(Euclidean, 1, 1))?;
        for (id, links) in [
            (0, &[1, 5, 6][..]),
            (1, &[0]),
            (3, &[]),
            (5, &[]),
            (6, &[]),
            (7, &[8]),
            (8, &[]),
        ] {
            graph.insert_record(id, links)?;
            if !(5..=7).contains(&id) {
                written.set_vector(id, vec![id as f32]);
            }
        }
        graph.set_entry_point(0)?;
        let mut newer = VectorSearchGraph::new(1);
        for id in [5, 6, 7] {
            newer.insert_tombstone(id);
        }
        let mut writer = GraphWriter::new(graph, written.writer.options, &[Arc::new(newer)])?;
        let mut linker = Linker::new(&written.attributes, writer.options);
        let mut dropped = Vec::new();
        writer.set_or_prune(&mut linker, 0, &[7, 1, 6, 3, 5], &mut dropped)?;
        assert_eq!(writer.links(0), [1, 5, 6]);
        assert_eq!(dropped, [(3, 0), (8, 0)]);
        writer.guard(&mut linker, dropped)?;
        assert_eq!(writer.linkers(8), [1]);
        Ok(())
    }

    /// The counts are the same as a plain map's after random links and unlinks, in ids that start in
    /// the middle and grow both ways: 3,000 ids, which stay an array, and 400,000, which turn into a
    /// map on the way.
    #[test]
    fn link_counts_are_a_plain_maps() {
        // Where the array is, if there is one.
        let place = |in_links: &InLinks| match in_links {
            InLinks::Counts(LinkCounts::Dense(dense), _) => Some((dense.first, dense.counts.len())),
            _ => None,
        };
        for (ids, dense) in [(3_000, true), (400_000, false)] {
            let mut rng = StdRng::seed_from_u64(ids);
            let middle = (1 << 32) + ids / 2;
            let counts = LinkCounts::Dense(DenseCounts::default());
            let mut in_links = InLinks::Counts(counts, FxHashMap::default());
            let mut expected: BTreeMap<u64, usize> = BTreeMap::new();
            let (mut low, mut high, mut turned) = (0, 0, 0);
            for step in 1..=10_000 {
                // Further and further from the middle.
                let reach = (ids * step / 10_000).max(2);
                let id = middle - reach / 2 + rng.random_range(0..reach);
                let count = expected.entry(id).or_default();
                if rng.random_range(0..3) == 0 {
                    assert_eq!(in_links.remove(0, &[id]).is_ok(), *count > 0);
                    *count = count.saturating_sub(1);
                    continue;
                }
                let before = place(&in_links);
                in_links.add(0, &[id], 10);
                *count += 1;
                match (before, place(&in_links)) {
                    (Some((old_first, old_len)), Some((first, len))) if old_len > 0 => {
                        low += usize::from(first < old_first);
                        high += usize::from(first == old_first && len > old_len);
                    }
                    (Some(_), None) => turned += 1,
                    _ => {}
                }
            }
            assert!(low > 5 && high > 5, "grew {low} times down, {high} up");
            assert_eq!(turned, u32::from(!dense));
            for id in middle - ids..middle + ids {
                let expected = expected.get(&id).copied().unwrap_or_default();
                assert_eq!(in_links.count(id), expected, "{id}");
            }
            assert_eq!([0, u64::MAX].map(|id| in_links.count(id)), [0, 0]);
        }
    }

    /// An array holds at most 4 ids for each record and for 65,536 more, from one end to the other. Past
    /// that, either way, the counts turn into a map.
    #[test]
    fn link_counts_are_an_array_while_the_ids_are_dense() {
        let is_dense = |counts: &LinkCounts| matches!(counts, LinkCounts::Dense(_));
        let most = 4 * (10 + 65_536);
        let last = u64::MAX;
        for [from, to, past] in [
            [5, 4 + most, 5 + most],
            [last, last - most + 1, last - most],
        ] {
            let mut counts = LinkCounts::Dense(DenseCounts::default());
            counts.increment(from, 10);
            counts.increment(to, 10);
            assert!(is_dense(&counts));
            counts.increment(past, 10);
            counts.increment(from, 10);
            assert!(!is_dense(&counts));
            assert_eq!([from, to, past].map(|id| counts.get(id)), [2, 1, 1]);
        }
    }

    /// The counts of two ids 2³² apart are a map's, not an array from one to the other. A dense
    /// array's are 4 bytes an id, and an eighth to spare once it grows, up or down.
    #[test]
    fn link_counts_take_the_bytes_of_their_ids() {
        let bytes = counting_allocator::start();
        let mut counts = LinkCounts::Dense(DenseCounts::default());
        counts.increment(0, 2);
        counts.increment(1 << 32, 2);
        assert!(bytes.live_bytes() < 200, "{}", bytes.live_bytes());
        drop(counts);
        for outside in [0, 10_001] {
            let counts = Vec::with_capacity(10_000);
            let mut counts = LinkCounts::Dense(DenseCounts { first: 0, counts });
            (1..=10_000).for_each(|id| counts.increment(id, 10_000));
            assert_eq!(bytes.live_bytes(), 40_000);
            counts.increment(outside, 10_001);
            assert_eq!(bytes.live_bytes(), 45_000);
        }
    }

    /// The first links of an empty main go to high ids, and then one goes to a low one, as when a
    /// deleted node's id is taken again: the array grows down to it.
    #[test]
    fn an_empty_mains_array_grows_down() -> TestResult {
        let attributes = AttributeStore::new();
        let options = options(Euclidean, 1, 1);
        let mut main = GraphWriter::over_main(VectorSearchGraph::new(1), options, &[])?;
        let high = [(9_000, vec![9_001]), (9_001, vec![9_000])];
        main.insert_round(&attributes, &high)?;
        main.insert_round(&attributes, &[(5, vec![9_000])])?;
        let counts = [4, 5, 6, 8_999, 9_000, 9_001, 9_002].map(|id| main.in_links.count(id));
        assert_eq!(counts, [0, 1, 0, 0, 2, 1, 0]);
        let InLinks::Counts(LinkCounts::Dense(dense), _) = &main.in_links else {
            return Err(WriteError::NoRecord(5).into());
        };
        assert_eq!((dense.first, dense.counts.len()), (5, 8_997));
        Ok(())
    }

    /// Opening main tells its array how many records there are, and so does each of the three writes that
    /// can give an id its first link. Ids 0 to 300,000 stay an array because there are 300,000 records: in
    /// a graph of none they would turn into a map.
    #[test]
    fn a_large_mains_array_grows_with_its_records() -> TestResult {
        let mut graph = VectorSearchGraph::new(1);
        (0..300_000).try_for_each(|id| graph.insert_record(id, &[]))?;
        graph.set_links(1, &[0])?;
        graph.set_links(2, &[299_999])?;
        graph.set_entry_point(0)?;
        let writes: [fn(&mut GraphWriter) -> Result<(), WriteError>; 3] = [
            |main| {
                let round = [(300_000, vec![300_001]), (300_001, vec![0])];
                main.insert_round(&AttributeStore::new(), &round)
            },
            |main| main.insert_round(&AttributeStore::new(), &[(300_000, vec![0])]),
            |main| main.set_links(0, &[300_000]),
        ];
        for write in writes {
            let mut main = GraphWriter::over_main(graph.clone(), options(Euclidean, 1, 1), &[])?;
            write(&mut main)?;
            assert!(main.has_dense_counts());
            assert_eq!(main.in_links.count(300_000), 1);
        }
        Ok(())
    }

    /// A writer that keeps counts opens with as many allocations over 8,000 live records as over
    /// 1,000: it reads the records where they are, and lists none of them.
    #[test]
    fn a_counting_writer_opens_without_listing_the_live_ids() -> TestResult {
        let allocations = |records: u64| -> TestResult<_> {
            let mut graph = VectorSearchGraph::new(4);
            for id in 0..records {
                let links: Vec<u64> = (1..=4).map(|step| (id + step * 7) % records).collect();
                graph.insert_record(id, &links)?;
            }
            graph.set_entry_point(0)?;
            let count = counting_allocator::start();
            let writer = GraphWriter::over_main(graph, options(Euclidean, 8, 4), &[])?;
            let allocations = count.allocations();
            drop(writer);
            Ok(allocations)
        };
        assert_eq!(allocations(8_000)?, allocations(1_000)?);
        Ok(())
    }

    /// CodeRabbit's case: 0 leads to 1 and 2, 1 and 4 link to each other, and so do 2 and 3. A
    /// newer graph decides 0, the entry point. 1 takes over, and links to 2 as it has room: 3
    /// links to 2, but nothing else leads to either. Both writers alike.
    #[test]
    fn a_dead_entry_points_hand_over_keeps_a_closed_group_reachable() -> TestResult {
        for counts in [false, true] {
            let mut graph = VectorSearchGraph::new(8);
            for (id, links) in [(0, &[1, 2][..]), (1, &[4]), (4, &[1]), (2, &[3]), (3, &[2])] {
                graph.insert_record(id, links)?;
            }
            graph.set_entry_point(0)?;
            let mut newer = VectorSearchGraph::new(8);
            newer.insert_tombstone(0);
            let (options, newer) = (options(Euclidean, 1, 8), [Arc::new(newer)]);
            let writer = if counts {
                GraphWriter::over_main(graph, options, &newer)?
            } else {
                GraphWriter::new(graph, options, &newer)?
            };
            assert_eq!(writer.graph().entry_point(), Some(1));
            assert_eq!(writer.links(1), [4, 2], "counts {counts}");
            let mut reached = BTreeSet::from([1]);
            let mut todo = vec![1];
            while let Some(id) = todo.pop() {
                todo.extend(
                    writer
                        .links(id)
                        .into_iter()
                        .filter(|&link| reached.insert(link)),
                );
            }
            assert_eq!(reached, BTreeSet::from([1, 2, 3, 4]));
        }
        Ok(())
    }

    /// The entry point 0 and 1, a record it links to, are both dead: a newer graph decides them, or
    /// `rewriting`'s tombstones delete them. The new entry point links to what 1 led to too, as a
    /// search passes one dead record. All three writers alike.
    #[test]
    fn a_dead_entry_points_hand_over_passes_a_dead_link() -> TestResult {
        let graphs: [&[(u64, &[u64])]; 2] = [
            &[(0, &[1, 5]), (1, &[2]), (2, &[]), (5, &[])],
            &[(0, &[1]), (1, &[2, 3]), (2, &[]), (3, &[])],
        ];
        for (lists, opening) in graphs
            .into_iter()
            .flat_map(|lists| (0..3).map(move |o| (lists, o)))
        {
            let mut graph = VectorSearchGraph::new(8);
            for &(id, links) in lists {
                graph.insert_record(id, links)?;
            }
            graph.set_entry_point(0)?;
            let dead = RoaringTreemap::from_iter([0, 1]);
            let mut newer = VectorSearchGraph::new(8);
            newer.insert_tombstones(&dead);
            let (options, newer) = (options(Euclidean, 1, 8), [Arc::new(newer)]);
            let writer = match opening {
                0 => GraphWriter::new(graph, options, &newer)?,
                1 => GraphWriter::over_main(graph, options, &newer)?,
                _ => GraphWriter::rewriting(graph, options, &[], &dead, &RoaringTreemap::new())?,
            };
            let entry_point = writer.graph().entry_point().unwrap();
            let mut reached = BTreeSet::from([entry_point]);
            let mut todo = vec![entry_point];
            while let Some(id) = todo.pop() {
                todo.extend(
                    writer
                        .links(id)
                        .into_iter()
                        .filter(|&link| writer.is_live(link) && reached.insert(link)),
                );
            }
            let live = lists
                .iter()
                .map(|&(id, _)| id)
                .filter(|id| !dead.contains(*id));
            assert_eq!(reached, live.collect(), "{lists:?}, opening {opening}");
        }
        Ok(())
    }

    /// 0 leads to 6 only through 5, which a newer graph decides and which has no vector. An insert's
    /// search passes 5 in one hop, as a query's does.
    #[test]
    fn an_insert_searches_past_an_id_a_newer_graph_decides() -> TestResult {
        let mut graph = VectorSearchGraph::new(1);
        let mut written = Written::new(options(Euclidean, 1, 1))?;
        for (id, links) in [(0, &[5][..]), (5, &[6]), (6, &[5])] {
            graph.insert_record(id, links)?;
        }
        graph.set_entry_point(0)?;
        let mut newer = VectorSearchGraph::new(1);
        newer.insert_tombstone(5);
        written.writer = GraphWriter::new(graph, written.writer.options, &[Arc::new(newer)])?;
        written.set_vector(0, vec![0.0]);
        written.set_vector(6, vec![6.0]);
        written.insert(7, vec![7.0])?;
        assert_eq!(written.writer.links(7), [6]);
        Ok(())
    }

    /// 0 is the entry point, and a newer graph decides it. 2 only 0 links to, so 1, the next entry
    /// point, links to it: into its room at M 1, else in place of its last link to an id others
    /// link to (5). With neither, 2 is left to the merge's walk (#4318), as a deleted entry point's
    /// hand-over leaves it. Both writers alike.
    #[test]
    fn an_entry_point_a_newer_graph_decides_hands_over_while_it_can() -> TestResult {
        let cases: [(&[u64], &[u64], usize); 3] = [
            (&[3], &[3, 2], 1),
            (&[3, 4, 5], &[3, 4, 2], 1),
            (&[6, 7, 8], &[6, 7, 8], 0),
        ];
        for (first, links, linkers) in cases {
            for counts in [false, true] {
                let mut graph = VectorSearchGraph::new(1);
                for (id, links) in [
                    (0, &[1, 2][..]),
                    (1, first),
                    (2, &[]),
                    (3, &[1, 4, 5]),
                    (4, &[3, 5]),
                    (5, &[3, 4]),
                    (6, &[]),
                    (7, &[]),
                    (8, &[]),
                ] {
                    graph.insert_record(id, links)?;
                }
                graph.set_entry_point(0)?;
                let mut newer = VectorSearchGraph::new(1);
                newer.insert_tombstone(0);
                let (options, newer) = (options(Euclidean, 1, 1), [Arc::new(newer)]);
                let writer = if counts {
                    GraphWriter::over_main(graph, options, &newer)?
                } else {
                    GraphWriter::new(graph, options, &newer)?
                };
                assert_eq!(writer.graph().entry_point(), Some(1));
                assert_eq!(writer.links(1), links, "{first:?}");
                assert_eq!(writer.in_links.count(2), linkers);
                assert_eq!(
                    writer.in_links.count(5),
                    2 + usize::from(links.contains(&5))
                );
            }
        }
        Ok(())
    }

    /// A writer that finds something wrong says what: 1 links to 2, whose linkers lack it, 3 has no
    /// record, and no id but 0 has a vector.
    #[test]
    fn a_writer_that_cannot_go_on_says_why() -> TestResult {
        let counts = |counts: &[(u64, u32)], lists: &[u64]| {
            let lists = lists.iter().map(|&id| (id, Vec::new()));
            let counts = LinkCounts::Sparse(counts.iter().copied().collect());
            InLinks::Counts(counts, lists.collect())
        };
        let dense = |first, counts| {
            let counts = LinkCounts::Dense(DenseCounts { first, counts });
            InLinks::Counts(counts, FxHashMap::default())
        };
        for in_links in [
            InLinks::Lists(FxHashMap::default()),
            counts(&[], &[]),
            counts(&[(2, 1)], &[2]),
            // No place for 2, above and below, and a count of 0.
            dense(1, vec![1]),
            dense(3, vec![1]),
            dense(1, vec![1, 0, 1]),
        ] {
            let mut written = line(1, &[(0, &[]), (1, &[2]), (2, &[])], &[])?;
            let gone = RoaringTreemap::from_iter([1, 2]);
            written.attributes.remove_all(&gone);
            let (mut writer, attributes) = (written.writer, written.attributes);
            writer.in_links = in_links;
            let not_linked = Err(WriteError::NotLinked { id: 1, link: 2 });
            assert_eq!(writer.set_links(1, &[]), not_linked);
            assert_eq!(writer.insert_tombstone(1), not_linked);
            assert_eq!(writer.set_links(3, &[]), Err(WriteError::NoRecord(3)));
            assert_eq!(writer.link_if_room(3, 1), Err(WriteError::NoRecord(3)));
            let no_vector = |id| Err(WriteError::NoVector(id));
            assert_eq!(writer.insert(&attributes, 3), no_vector(3));
            let mut linker = Linker::new(&attributes, writer.options);
            assert_eq!(writer.relink(&mut linker, 2, &[]), no_vector(2));
            let full = writer.set_or_prune(&mut linker, 1, &[2, 3, 4, 5], &mut Vec::new());
            assert_eq!(full, no_vector(1));
        }
        Ok(())
    }

    /// A dimension that no vector has costs nothing, however large: main stays empty.
    #[test]
    fn a_main_with_no_record_gets_no_entry_point() -> TestResult {
        let mut options = options(Euclidean, 1, 2);
        options.dimension = usize::MAX;
        let mut main = GraphWriter::over_main(VectorSearchGraph::new(2), options, &[])?;
        main.connect(&AttributeStore::new(), false)?;
        assert_eq!(main.graph().entry_point(), None);
        Ok(())
    }

    #[test]
    fn an_id_no_newer_graph_decides_is_not_written_as_it_is() -> TestResult {
        let mut writer = GraphWriter::new(
            VectorSearchGraph::new(1),
            options(Euclidean, 1, 1),
            &[Arc::new(VectorSearchGraph::new(1))],
        )?;
        let written = writer.insert_as_is(5, &[]);
        assert_eq!(written, Err(WriteError::NoNewerDecides(5)));
        Ok(())
    }

    #[test]
    fn an_id_a_newer_graph_decides_is_not_inserted() -> TestResult {
        let mut written = Written::new(options(Euclidean, 1, 1))?;
        written.set_vector(5, vec![5.0]);
        let mut newer = VectorSearchGraph::new(1);
        newer.insert_tombstone(5);
        let mut writer = GraphWriter::new(
            VectorSearchGraph::new(1),
            written.writer.options,
            &[Arc::new(newer)],
        )?;
        let inserted = writer.insert(&written.attributes, 5);
        assert_eq!(inserted, Err(WriteError::NewerDecides(5)));
        Ok(())
    }
}
