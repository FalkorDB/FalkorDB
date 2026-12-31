//! The fold and the seal rule (#4030, Design "The folder", "Sealing P", "Deletes and updates").
//!
//! **The fold** takes the oldest frozen graphs, a prefix of the unfolded ones, into the open
//! pending graph P, with one writer. It reads them as one graph, each id's newest entry among them.
//! It first applies that graph's tombstones to P, then inserts its live records with W's insert
//! and settings (L_build = R). An insert removes P's older record of the id first. So every id's
//! newest entry stays what it was (#4319's `FoldKeeps`): the prefix's entry, or else P's.
//!
//! **Ids a newer graph decides.** The fold reads the vectors of a version whose graphs newer than
//! the prefix may have deleted an id since: one of the prefix's records, or of P's. Its vector is
//! gone. The writer, opened with one graph that has an entry for each such id, never reads it
//! ([`super::insert`]), and a record of the prefix's that a newer graph decides goes into P as it
//! is, with the links P had for it, if any; where P's entry for it is a record, that record stays. A
//! search at that version meets it dead in P, as the newer graph's entry wins, and passes it in one
//! hop.
//!
//! **The seal rule** says when P is sealed, from its inputs alone, the time included.

use std::sync::Arc;
use std::time::Duration;

use roaring::RoaringTreemap;

use super::error::WriteError;
use super::insert::GraphWriter;
use super::linker::WriteOptions;
use super::search_graph::{VectorSearchGraph, iter_ids};
use crate::graph::attribute_store::AttributeStore;

/// P is sealed at this many entries, whether the merger is free or not.
const FULL: u64 = 50_000;

/// The fewest entries the merger is given: max(2% of main, this many).
const LEAST_MERGE: u64 = 4_096;

/// How long P goes with no new input before a query has it sealed.
pub const IDLE: Duration = Duration::from_secs(1);

impl VectorSearchGraph {
    /// Folds `unfolded`, the oldest frozen graphs of a version, oldest first, into this graph, that
    /// version's open P, and returns the new P. Every id gets the entry folding them one by one,
    /// oldest first, gives; the lists may differ. `newer` are the version's graphs newer than all
    /// of `unfolded`, in any order, and `attributes` its attribute store. The fold's L_build is R,
    /// whatever `options.l_build` says.
    ///
    /// One writer takes the whole prefix, as opening one reads the list of every live record of P.
    /// It opens with the prefix's tombstones, so it reads no list they delete. It counts each id's
    /// linkers, and lists them only for the ids whose record in P an insert replaces: only such a
    /// rewrite asks who links to an id. Its newer graphs leave the prefix out: an id of the prefix
    /// is live in P until the fold writes it. Each id's newest entry among `unfolded` is the one
    /// folded: a record that a newer graph of the prefix deletes or rewrites is passed, never
    /// inserted.
    ///
    /// # Errors
    /// If the writer cannot go on: for one, when a record it inserts has no vector in `attributes`.
    /// In a version, L1 says it has one.
    pub fn fold(
        self,
        unfolded: &[Arc<Self>],
        newer: &[Arc<Self>],
        attributes: &AttributeStore,
        options: WriteOptions,
    ) -> Result<Self, WriteError> {
        let options = WriteOptions {
            l_build: options.m.saturating_mul(2),
            ..options
        };
        // Each id's newest entry among `unfolded`, newest graph first, as sets. A tombstone hides a
        // record of its own graph. One set of records a graph, the newest first, as the oldest
        // graph's records go in first.
        let mut met = RoaringTreemap::new();
        let mut tombstones = RoaringTreemap::new();
        let mut records: Vec<RoaringTreemap> = Vec::with_capacity(unfolded.len());
        for (index, next) in unfolded.iter().rev().enumerate() {
            tombstones |= next.tombstones() - &met;
            met |= next.tombstones();
            let mut fresh = next.record_set();
            fresh -= &met;
            // Only an older graph's records ask for these, and none is older than the oldest.
            if index + 1 < unfolded.len() {
                met |= &fresh;
            }
            records.push(fresh);
        }
        // The ids a newer graph decides go into P as they are, and only those P has no live record
        // of. Of the rest, only an insert over a record P has asks who links to the id.
        let mut decided = RoaringTreemap::new();
        for graph in newer {
            decided |= graph.record_set();
            decided |= graph.tombstones();
        }
        let in_p = self.record_set();
        let mut as_is = RoaringTreemap::new();
        let mut rewritten = RoaringTreemap::new();
        for fresh in &mut records {
            as_is |= &*fresh & &decided;
            *fresh -= &decided;
            rewritten |= &*fresh & &in_p;
        }
        // A record P has is the one P would be given: it stays, block and all.
        as_is -= in_p - self.tombstones();
        // The writer asks its newer graphs about every id it meets, and there are as many as the folder
        // is behind. One graph that decides the same ids answers for them all.
        let newer = (!decided.is_empty()).then(|| {
            let mut all = Self::new(options.m as u64);
            all.insert_tombstones(&decided);
            Arc::new(all)
        });
        let newer = newer.as_slice();
        let mut writer = GraphWriter::rewriting(self, options, newer, &tombstones, &rewritten)?;
        // No insert scores, links or edits these, and each keeps the links P has for it.
        for id in iter_ids(&as_is) {
            let links: Vec<u64> =
                (writer.graph().links(id)).map_or_default(|links| links.iter().collect());
            writer.insert_as_is(id, &links)?;
        }
        // The oldest graph's records first.
        for fresh in records.iter().rev() {
            for id in iter_ids(fresh) {
                writer.insert(attributes, id)?;
            }
        }
        Ok(writer.into_graph())
    }
}

/// Why the open P is sealed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seal {
    /// The merger is free (no merge running, no sealed P waiting), and P holds at least max(2% of
    /// main, 4,096) entries.
    MergerFree,
    /// P holds 50,000 entries.
    Full,
    /// The merger is free, and P took no new input for 1 s.
    Idle,
}

/// Everything the seal rule reads.
#[derive(Clone, Copy, Debug)]
pub struct SealInputs {
    /// P's entries ([`VectorSearchGraph::entry_count`]).
    pub open: u64,
    /// Main's entries.
    pub main: u64,
    /// No merge running, and no sealed P waiting.
    pub merger_free: bool,
    /// The index builds.
    pub building: bool,
    /// The time since P last took a graph in.
    pub idle: Duration,
}

impl SealInputs {
    /// Whether the open P is sealed now, and why: the first of [`Seal`]'s triggers that holds.
    /// While the index builds, P is never sealed, and an empty P never is. The P a build leaves is
    /// given as idle for ever, so it is sealed at once: no sealed P waits then.
    pub const fn seal(self) -> Option<Seal> {
        let Self {
            open,
            main,
            merger_free,
            building,
            idle,
        } = self;
        if building || open == 0 {
            None
        // At least 2% of main, exactly: open / main ≥ 1 / 50.
        } else if merger_free && open >= LEAST_MERGE && open.saturating_mul(50) >= main {
            Some(Seal::MergerFree)
        } else if open >= FULL {
            Some(Seal::Full)
        // While a sealed P waits, another would only be one more graph to search.
        } else if merger_free && idle.as_nanos() >= IDLE.as_nanos() {
            Some(Seal::Idle)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::ops::Range;
    use std::slice;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rustc_hash::FxHashMap;

    use super::super::error::TestResult;
    use super::super::search::{SearchOptions, search};
    use super::super::search_graph::{Entry, Links};
    use super::*;
    use crate::graph::shared_vector::{SharedVector, counting_allocator};
    use crate::runtime::value::Value;
    use crate::vector_kernels::{Kernel, Metric};

    const ATTRIBUTE: u16 = 3;

    const fn options(
        m: usize,
        dimension: usize,
    ) -> WriteOptions {
        WriteOptions {
            metric: Metric::Euclidean,
            dimension,
            attribute: ATTRIBUTE,
            m,
            l_build: 2 * m,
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

    /// One write: an insert or a rewrite of an id with a vector, or a delete.
    enum Write {
        Insert(u64, Vec<f32>),
        Delete(u64),
    }

    /// A version's vectors and graphs, newest first: the frozen graphs not folded yet, the open P,
    /// and the sealed Ps. No merge runs, so there is no main.
    struct Version {
        options: WriteOptions,
        attributes: AttributeStore,
        /// The live vectors: L1's `expected`.
        vectors: BTreeMap<u64, Vec<f32>>,
        /// Oldest first.
        unfolded: Vec<Arc<VectorSearchGraph>>,
        open: VectorSearchGraph,
        /// Oldest first.
        sealed: Vec<VectorSearchGraph>,
    }

    impl Version {
        fn new(options: WriteOptions) -> Self {
            Self {
                options,
                attributes: AttributeStore::new(),
                vectors: BTreeMap::new(),
                unfolded: Vec::new(),
                open: VectorSearchGraph::new(options.m as u64),
                sealed: Vec::new(),
            }
        }

        /// Writes into a W, freezing it every `freeze` writes and at the commit.
        fn commit(
            &mut self,
            writes: Vec<Write>,
            freeze: usize,
        ) -> TestResult {
            let empty = VectorSearchGraph::new(self.options.m as u64);
            let new_w = || GraphWriter::new(empty.clone(), self.options, &[]);
            let mut w = new_w()?;
            for (count, write) in (1..).zip(writes) {
                match write {
                    Write::Insert(id, vector) => {
                        let value = Value::VecF32(SharedVector::new(&vector));
                        let row = FxHashMap::from_iter([(id, vec![(ATTRIBUTE, value)])]);
                        self.attributes.insert_attrs(&row).unwrap();
                        self.vectors.insert(id, vector);
                        w.insert(&self.attributes, id)?;
                    }
                    Write::Delete(id) => {
                        self.attributes.remove_all(&RoaringTreemap::from_iter([id]));
                        self.vectors.remove(&id);
                        w.insert_tombstone(id)?;
                    }
                }
                if count % freeze == 0 {
                    let frozen = std::mem::replace(&mut w, new_w()?).into_graph();
                    self.unfolded.push(Arc::new(frozen));
                }
            }
            self.unfolded.push(Arc::new(w.into_graph()));
            Ok(())
        }

        /// Folds the oldest frozen graph into P, the rest being newer, and checks `FoldKeeps`.
        /// Folds `unfolded` into P, with no newer graph, and leaves the version as it was.
        fn fold_alone(
            &self,
            unfolded: &[Arc<VectorSearchGraph>],
        ) -> TestResult<VectorSearchGraph> {
            let open = self.open.clone();
            Ok(open.fold(unfolded, &[], &self.attributes, self.options)?)
        }

        fn fold_next(
            &mut self,
            ids: u64,
        ) -> TestResult {
            self.fold_prefix(1, ids)
        }

        /// Folds the `count` oldest frozen graphs into P at once, the rest being newer, and checks
        /// `FoldKeeps` for the ids below `ids`: the new P's entry is the prefix's newest, or else
        /// the old P's.
        fn fold_prefix(
            &mut self,
            count: usize,
            ids: u64,
        ) -> TestResult {
            let prefix: Vec<Arc<VectorSearchGraph>> = self.unfolded.drain(..count).collect();
            let open = self.open.clone();
            let folded = open.fold(&prefix, &self.unfolded, &self.attributes, self.options);
            let folded = folded?;
            let links = |graph: &VectorSearchGraph, id| -> Vec<u64> {
                graph
                    .links(id)
                    .map_or_default(|links| links.iter().collect())
            };
            for id in 0..ids {
                let in_prefix = prefix.iter().rev().find_map(|graph| graph.entry(id));
                let newest = in_prefix.or_else(|| self.open.entry(id));
                assert_eq!(folded.entry(id), newest, "FoldKeeps, {id}");
                // A record a newer graph decides goes in as it is, with P's links.
                let decided = self.unfolded.iter().any(|graph| graph.entry(id).is_some());
                if decided && in_prefix == Some(Entry::Record) {
                    assert_eq!(links(&folded, id), links(&self.open, id), "{id}");
                }
                for link in folded.links(id).into_iter().flat_map(Links::iter) {
                    assert!(
                        folded.links(link).is_some(),
                        "{id} links to {link}, no record"
                    );
                }
            }
            self.open = folded;
            Ok(())
        }

        fn stack(&self) -> Vec<&VectorSearchGraph> {
            let unfolded = self.unfolded.iter().rev().map(AsRef::as_ref);
            let sealed = self.sealed.iter().rev();
            unfolded.chain([&self.open]).chain(sealed).collect()
        }

        /// L1: an id is live, its newest entry a record, exactly if it has a vector.
        fn check_held(
            &self,
            ids: u64,
        ) {
            let stack = self.stack();
            for id in 0..ids {
                let newest = stack.iter().find_map(|graph| graph.entry(id));
                let live = newest == Some(Entry::Record);
                assert_eq!(live, self.vectors.contains_key(&id), "{id}");
            }
        }

        fn search(
            &self,
            query: &[f32],
            ef_runtime: usize,
            k: usize,
        ) -> TestResult<Vec<u64>> {
            let options = SearchOptions {
                metric: self.options.metric,
                dimension: self.options.dimension,
                attribute: ATTRIBUTE,
                ef_runtime,
            };
            let rows = search(&self.stack(), &self.attributes, options, query, k)?;
            Ok(rows.into_iter().map(|row| row.0).collect())
        }

        /// The live ids no search finds, whatever its list's size.
        fn missed(&self) -> TestResult<Vec<u64>> {
            let query = vec![0.0; self.options.dimension];
            let all = self.vectors.len();
            let found: BTreeSet<u64> = self.search(&query, all, all)?.into_iter().collect();
            let missed = self.vectors.keys().filter(|id| !found.contains(id));
            Ok(missed.copied().collect())
        }

        /// The `k` live ids closest to `query` by exact search.
        fn exact(
            &self,
            query: &[f32],
            k: usize,
        ) -> Vec<u64> {
            let kernel = Kernel::new(self.options.metric);
            let norm = kernel.squared_norm(query);
            let score = |v: &[f32]| kernel.one(query, norm, v, kernel.squared_norm(v));
            let mut all: Vec<(f32, u64)> =
                self.vectors.iter().map(|(&id, v)| (score(v), id)).collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            all.into_iter().take(k).map(|row| row.1).collect()
        }
    }

    /// `count` random writes over `ids` ids: inserts and rewrites of new vectors, and one delete in
    /// `delete_one_in`.
    fn random_writes(
        rng: &mut StdRng,
        dimension: usize,
        ids: u64,
        count: usize,
        delete_one_in: u32,
    ) -> Vec<Write> {
        let write = |rng: &mut StdRng| {
            let id = rng.random_range(0..ids);
            if rng.random_range(0..delete_one_in) == 0 {
                Write::Delete(id)
            } else {
                Write::Insert(id, random_vector(rng, dimension))
            }
        };
        (0..count).map(|_| write(rng)).collect()
    }

    /// L1 and `FoldKeeps`, against plain maps: commits, folds and seals in random order, the
    /// vectors those of the newest version, so later commits delete records of the graphs a fold
    /// takes and of P.
    #[test]
    fn a_fold_keeps_every_ids_newest_entry() -> TestResult {
        const IDS: u64 = 200;
        for m in [1, 2, 8] {
            let mut rng = StdRng::seed_from_u64(m as u64);
            let mut version = Version::new(options(m, 4));
            for _ in 0..400 {
                match rng.random_range(0..6) {
                    0..2 if !version.unfolded.is_empty() => {
                        let count = rng.random_range(1..=version.unfolded.len());
                        version.fold_prefix(count, IDS)?;
                    }
                    2 if version.open.entry_count() > 0 => {
                        let open =
                            std::mem::replace(&mut version.open, VectorSearchGraph::new(m as u64));
                        version.sealed.push(open);
                    }
                    _ => {
                        let count = rng.random_range(1..40);
                        let writes = random_writes(&mut rng, 4, IDS, count, 3);
                        version.commit(writes, rng.random_range(1..12))?;
                    }
                }
                version.check_held(IDS);
            }
            while !version.unfolded.is_empty() {
                version.fold_next(IDS)?;
                version.check_held(IDS);
            }
        }
        Ok(())
    }

    /// One commit rewrites 20 of P's records and writes 280 new ones, freezes them, then deletes or
    /// rewrites some of both, and others of P's. The first graph is folded while the second is
    /// newer: the deleted have no vector by then.
    #[test]
    fn a_fold_passes_over_what_a_newer_graph_of_the_same_commit_deleted() -> TestResult {
        let mut rng = StdRng::seed_from_u64(7);
        let mut version = Version::new(options(8, 4));
        let first: Vec<Write> = (0..100)
            .map(|id| Write::Insert(id, random_vector(&mut rng, 4)))
            .collect();
        version.commit(first, usize::MAX)?;
        version.fold_next(400)?;
        let mut writes: Vec<Write> = (0..100)
            .step_by(5)
            .chain(100..380)
            .map(|id| Write::Insert(id, random_vector(&mut rng, 4)))
            .collect();
        // Of the frozen graph's records and of P's: every third deleted, every seventh rewritten.
        for id in (0..400).step_by(3) {
            writes.push(Write::Delete(id));
        }
        for id in (1..400).step_by(7) {
            writes.push(Write::Insert(id, random_vector(&mut rng, 4)));
        }
        version.commit(writes, 300)?;
        assert_eq!(version.unfolded.len(), 2);
        version.fold_next(400)?;
        // The deleted are records still in P, out of every search: the newer graph has them dead.
        assert_eq!(version.open.entry(3), Some(Entry::Record));
        assert_eq!(version.open.entry(102), Some(Entry::Record));
        // 0 was P's, rewritten in the first graph and deleted in the second: P's links stay.
        assert_eq!(version.open.entry(0), Some(Entry::Record));
        version.check_held(400);
        assert_eq!(version.missed()?, []);
        version.fold_next(400)?;
        assert_eq!(version.open.entry(3), Some(Entry::Tombstone));
        version.check_held(400);
        assert_eq!(version.missed()?, []);
        Ok(())
    }

    /// Constraint 15: records stay findable as graphs fold into P, against exact search. Unique
    /// vectors, one write in 5 a delete, the rest inserts and rewrites; folds trail the commits,
    /// one graph at a time in even rounds, every graph due at once in odd ones.
    #[test]
    fn folded_records_stay_findable() -> TestResult {
        const IDS: u64 = 3_000;
        for m in [4, 8, 16, 32] {
            let mut rng = StdRng::seed_from_u64(15);
            let mut version = Version::new(options(m, 16));
            let (mut checks, mut missed) = (0, BTreeSet::new());
            for round in 0..60 {
                let writes = random_writes(&mut rng, 16, IDS, 200, 5);
                version.commit(writes, 64)?;
                while version.unfolded.len() > round % 4 {
                    let due = version.unfolded.len() - round % 4;
                    version.fold_prefix(if round % 2 == 0 { 1 } else { due }, 0)?;
                    let now = version.missed()?;
                    checks += 1;
                    missed.extend(now);
                }
            }
            let mut hits = 0;
            for _ in 0..100 {
                let query = random_vector(&mut rng, 16);
                let found = version.search(&query, 40, 10)?;
                hits += version
                    .exact(&query, 10)
                    .iter()
                    .filter(|id| found.contains(id))
                    .count();
            }
            println!(
                "M {m}: {} live, {checks} checks after a fold, {} ids missed at some check, recall@10 at ef 40 {:.3}",
                version.vectors.len(),
                missed.len(),
                hits as f64 / 1_000.0
            );
            if m >= 8 {
                assert_eq!(missed, BTreeSet::new(), "M {m}");
                assert!(hits >= 950, "M {m}: {hits} of 1,000");
            }
        }
        Ok(())
    }

    /// The fold takes the tombstones at once, then inserts with W's insert at L_build = R, in id
    /// order; and the same fold gives the same lists (Constraint 18).
    #[test]
    fn a_fold_is_ws_insert_at_l_build_r() -> TestResult {
        let mut rng = StdRng::seed_from_u64(18);
        let mut version = Version::new(options(4, 8));
        version.commit(random_writes(&mut rng, 8, 600, 600, 4), usize::MAX)?;
        version.fold_next(0)?;
        let open = version.open.clone();
        version.commit(random_writes(&mut rng, 8, 600, 600, 4), usize::MAX)?;
        let next = &version.unfolded[0];
        let folded = |l_build| {
            let options = WriteOptions {
                l_build,
                ..version.options
            };
            open.clone()
                .fold(slice::from_ref(next), &[], &version.attributes, options)
        };
        let mut deleted = open.clone();
        deleted.insert_tombstones(next.tombstones());
        let mut writer = GraphWriter::new(deleted.clone(), version.options, &[])?;
        let mut live = next
            .record_ids()
            .filter(|&id| next.entry(id) == Some(Entry::Record));
        live.try_for_each(|id| writer.insert(&version.attributes, id))?;
        let expected = lists(writer.graph());
        assert_eq!(lists(&folded(8)?), expected);
        assert_eq!(
            lists(&folded(64)?),
            expected,
            "L_build is R, whatever is given"
        );
        // The control: inserts at L_build 64 give other lists.
        let mut wide = GraphWriter::new(
            deleted,
            WriteOptions {
                l_build: 64,
                ..version.options
            },
            &[],
        )?;
        let mut live = next
            .record_ids()
            .filter(|&id| next.entry(id) == Some(Entry::Record));
        live.try_for_each(|id| wide.insert(&version.attributes, id))?;
        assert_ne!(lists(wide.graph()), expected);
        Ok(())
    }

    /// A record that a newer graph of the prefix rewrites is passed, never inserted: folding both
    /// graphs at once gives the lists folding the newer alone does. One at a time, the older
    /// graph's records go in first and the newer's rewrite them.
    #[test]
    fn a_record_a_newer_graph_of_the_prefix_rewrites_is_never_inserted() -> TestResult {
        let version = two_commits(11, 0..200, 0..300)?;
        let fold = |unfolded: &[Arc<VectorSearchGraph>]| version.fold_alone(unfolded);
        let [older, newer] = &version.unfolded[..] else {
            panic!("two graphs")
        };
        let alone = lists(&fold(slice::from_ref(newer))?);
        assert_eq!(lists(&fold(&version.unfolded)?), alone);
        let one_at_a_time = fold_one_at_a_time(&version, [older, newer])?;
        assert_ne!(lists(&one_at_a_time), alone);
        Ok(())
    }

    /// The oldest graph's records go in first: with no id in two graphs and no tombstone, folding
    /// a prefix at once gives the lists folding its graphs one at a time, oldest first, does.
    #[test]
    fn a_prefix_folds_its_oldest_graph_first() -> TestResult {
        let version = two_commits(12, 0..200, 200..400)?;
        let [older, newer] = &version.unfolded[..] else {
            panic!("two graphs")
        };
        let at_once = lists(&version.fold_alone(&version.unfolded)?);
        assert_eq!(
            at_once,
            lists(&fold_one_at_a_time(&version, [older, newer])?)
        );
        assert_ne!(
            at_once,
            lists(&fold_one_at_a_time(&version, [newer, older])?)
        );
        Ok(())
    }

    /// A version whose P holds 300 records, with two unfolded graphs of records only: `older`'s
    /// ids, then `newer`'s.
    fn two_commits(
        seed: u64,
        older: Range<u64>,
        newer: Range<u64>,
    ) -> TestResult<Version> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut version = Version::new(options(4, 8));
        let mut writes = |ids: Range<u64>| -> Vec<Write> {
            ids.map(|id| Write::Insert(id, random_vector(&mut rng, 8)))
                .collect()
        };
        version.commit(writes(1_000..1_300), usize::MAX)?;
        version.fold_next(0)?;
        version.commit(writes(older), usize::MAX)?;
        version.commit(writes(newer), usize::MAX)?;
        Ok(version)
    }

    /// A fold whose attribute store lacks a record's vector gives no graph, and says which record.
    #[test]
    fn a_fold_without_a_records_vector_says_so() -> TestResult {
        let mut version = two_commits(12, 0..20, 20..40)?;
        version
            .attributes
            .remove_all(&RoaringTreemap::from_iter([25]));
        let (open, unfolded) = (version.open.clone(), &version.unfolded);
        let folded = open.fold(unfolded, &[], &version.attributes, version.options);
        assert_eq!(folded.err(), Some(WriteError::NoVector(25)));
        Ok(())
    }

    /// Folds `graphs` into the version's P one at a time, in the order given, with no newer graph.
    fn fold_one_at_a_time(
        version: &Version,
        graphs: [&Arc<VectorSearchGraph>; 2],
    ) -> TestResult<VectorSearchGraph> {
        let mut open = version.open.clone();
        for graph in graphs {
            open = open.fold(
                slice::from_ref(graph),
                &[],
                &version.attributes,
                version.options,
            )?;
        }
        Ok(open)
    }

    /// Each record's id and list.
    fn lists(graph: &VectorSearchGraph) -> Vec<(u64, Vec<u64>)> {
        let ids = graph.record_ids();
        ids.map(|id| (id, graph.links(id).unwrap().iter().collect()))
            .collect()
    }

    /// A record of the prefix's that a newer graph decides goes into P with the links of the record
    /// P's tombstone hides; one whose entry in P is a record stays as it is, and no block of the
    /// published P, which readers still hold, is copied.
    #[test]
    fn a_decided_record_keeps_the_links_p_has_for_it() -> TestResult {
        let mut open = VectorSearchGraph::new(8);
        for (id, links) in [(1, &[2][..]), (2, &[1]), (100, &[2])] {
            open.insert_record(id, links)?;
        }
        open.insert_tombstone(1);
        open.set_entry_point(2)?;
        let one = |id, tombstone| -> TestResult<_> {
            let mut graph = VectorSearchGraph::new(8);
            if tombstone {
                graph.insert_tombstone(id);
            } else {
                graph.insert_record(id, &[])?;
            }
            Ok([Arc::new(graph)])
        };
        let (attributes, options, published) = (AttributeStore::new(), options(8, 4), open.clone());
        let folded = open
            .clone()
            .fold(&one(1, false)?, &one(1, true)?, &attributes, options)?;
        assert_eq!(folded.entry(1), Some(Entry::Record));
        assert_eq!(folded.links(1), Some(Links::Narrow(&[2])));
        let (prefix, newer) = (one(100, false)?, one(100, true)?);
        let count = counting_allocator::start();
        let folded = open.fold(&prefix, &newer, &attributes, options)?;
        assert_eq!(count.live_bytes(), 0, "P's record of 100 is written again");
        assert_eq!(folded.links(100), Some(Links::Narrow(&[2])));
        drop(published);
        Ok(())
    }

    /// A version whose P holds these lists, with entry point 0, and the vector `[id]` for each id.
    fn hand_built(
        m: usize,
        lists: &[(u64, &[u64])],
    ) -> TestResult<Version> {
        let mut version = Version::new(options(m, 1));
        for &(id, links) in lists {
            let vector = vec![id as f32];
            let value = Value::VecF32(SharedVector::new(&vector));
            let row = FxHashMap::from_iter([(id, vec![(ATTRIBUTE, value)])]);
            version.attributes.insert_attrs(&row).unwrap();
            version.vectors.insert(id, vector);
            version.open.insert_record(id, links)?;
        }
        version.open.set_entry_point(0)?;
        Ok(version)
    }

    /// P's entry point deleted in one fold, then the one it handed over to in the next: each new
    /// entry point links to what the old one led to, never to the deleted one, so a search, which
    /// passes one deleted record at a time, still finds every live record.
    #[test]
    fn entry_points_deleted_in_turn_leave_every_record_findable() -> TestResult {
        let mut version = hand_built(1, &[(0, &[1, 5]), (1, &[2]), (2, &[]), (5, &[])])?;
        for deleted in [0, 1] {
            version.commit(vec![Write::Delete(deleted)], usize::MAX)?;
            version.fold_next(6)?;
            let open = &version.open;
            let entry_point = open.entry_point().unwrap();
            assert!(
                !open
                    .links(entry_point)
                    .unwrap()
                    .iter()
                    .any(|id| id == deleted)
            );
        }
        assert_eq!(version.missed()?, Vec::<u64>::new());
        Ok(())
    }

    /// P's entry point and a record it links to deleted in one fold: a search, which passes one
    /// deleted record at a time, misses what only the second led to until the fold, whose new
    /// entry point links to what each led to.
    #[test]
    fn an_entry_point_and_its_link_deleted_together_leave_every_record_findable() -> TestResult {
        let graphs: [&[(u64, &[u64])]; 2] = [
            &[(0, &[1, 5]), (1, &[2]), (2, &[]), (5, &[])],
            &[(0, &[1]), (1, &[2, 3]), (2, &[]), (3, &[])],
        ];
        for (lists, m) in graphs
            .into_iter()
            .flat_map(|lists| [(lists, 1), (lists, 8)])
        {
            let mut version = hand_built(m, lists)?;
            version.commit(vec![Write::Delete(0), Write::Delete(1)], usize::MAX)?;
            assert_ne!(version.missed()?, Vec::<u64>::new(), "{lists:?} at M {m}");
            version.fold_next(6)?;
            assert_eq!(version.missed()?, Vec::<u64>::new(), "{lists:?} at M {m}");
        }
        Ok(())
    }

    /// The fold's writer counts P's linkers, and lists them for the ids it rewrites alone: neither
    /// its open nor a rewrite reads every list into an allocation of its own, and an id a newer
    /// graph decides gets no list.
    #[test]
    fn a_folds_allocations_do_not_grow_with_p() -> TestResult {
        let allocations = |records: u64, decided: u64| -> TestResult<_> {
            let mut rng = StdRng::seed_from_u64(1);
            let mut version = Version::new(options(2, 4));
            let writes = (0..records).map(|id| Write::Insert(id, random_vector(&mut rng, 4)));
            version.commit(writes.collect(), usize::MAX)?;
            version.open = Arc::unwrap_or_clone(version.unfolded.remove(0));
            // 7 is rewritten, and so are the even ids below `2 * decided`, which a newer graph
            // then deletes.
            let ids = (0..decided).map(|i| i * 2);
            let rewrites = ids.clone().chain([7]);
            let writes = rewrites.map(|id| Write::Insert(id, random_vector(&mut rng, 4)));
            version.commit(writes.collect(), usize::MAX)?;
            version.commit(ids.map(Write::Delete).collect(), usize::MAX)?;
            let newer = version.unfolded.split_off(1);
            let (open, attributes) = (version.open.clone(), &version.attributes);
            let count = counting_allocator::start();
            let folded = open.fold(&version.unfolded, &newer, attributes, version.options);
            drop(folded?);
            Ok(count.allocations())
        };
        let (small, large) = (allocations(1_000, 0)?, allocations(8_000, 0)?);
        assert!(
            large < small + 500,
            "{small} over 1,000 records, {large} over 8,000"
        );
        let decided = allocations(1_000, 400)?;
        assert!(
            decided < small + 200,
            "{small} with no id decided, {decided} with 400"
        );
        Ok(())
    }

    /// Constraint 12's seal triggers, each at its boundary.
    #[test]
    fn each_seal_trigger_fires_at_its_boundary() {
        let seal_at = |open, main, merger_free, idle: Duration| {
            let building = false;
            let inputs = SealInputs {
                open,
                main,
                merger_free,
                building,
                idle,
            };
            inputs.seal()
        };
        let none = Duration::ZERO;
        // The merger is free: at least max(2% of main, 4,096). 2% of 204,850 is 4,097, of 250,001 a
        // little over 5,000.
        for (main, least) in [
            (0, 4_096),
            (204_800, 4_096),
            (204_850, 4_097),
            (250_000, 5_000),
            (250_001, 5_001),
        ] {
            assert_eq!(seal_at(least - 1, main, true, none), None, "main {main}");
            assert_eq!(
                seal_at(least, main, true, none),
                Some(Seal::MergerFree),
                "main {main}"
            );
            assert_eq!(seal_at(least, main, false, none), None, "main {main}");
        }
        // P reaches 50,000, the merger asking or not, 2% of main past it or not.
        for (main, merger_free) in [(0, false), (3_000_000, true)] {
            assert_eq!(seal_at(49_999, main, merger_free, none), None);
            assert_eq!(seal_at(50_000, main, merger_free, none), Some(Seal::Full));
        }
        // The merger is free, and 1 s with no new input; never for an empty P.
        let just_under = Duration::from_nanos(999_999_999);
        let second = Duration::from_secs(1);
        assert_eq!(seal_at(1, 0, true, just_under), None);
        assert_eq!(seal_at(1, 0, true, second), Some(Seal::Idle));
        assert_eq!(seal_at(1, 0, false, Duration::MAX), None);
        assert_eq!(seal_at(0, 0, true, Duration::from_secs(60)), None);
        // Never while the index builds.
        for (open, merger_free, idle) in [
            (4_096, true, none),
            (50_000, false, none),
            (1, true, Duration::from_secs(60)),
        ] {
            let inputs = SealInputs {
                open,
                main: 0,
                merger_free,
                building: true,
                idle,
            };
            assert_eq!(inputs.seal(), None);
            let steady = SealInputs {
                building: false,
                ..inputs
            };
            assert!(steady.seal().is_some());
        }
    }

    /// An id counts once, a record or a tombstone, a deleted record as its tombstone.
    #[test]
    fn entries_count_each_id_once() -> TestResult {
        let mut graph = VectorSearchGraph::new(4);
        graph.insert_record(1, &[])?;
        graph.insert_record(2, &[1])?;
        graph.insert_tombstone(2);
        graph.insert_tombstone(3);
        assert_eq!(graph.entry_count(), 3);
        Ok(())
    }
}
