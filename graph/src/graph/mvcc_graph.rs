//! Multi-Version Concurrency Control (MVCC) for graph access.
//!
//! [`MvccGraph`] holds the published version of a graph. Readers share it; a
//! writer forks a private version, mutates it, and publishes it with
//! [`MvccGraph::commit`].
//!
//! - Readers never block: [`MvccGraph::read`] loads the `Arc` from an
//!   `ArcSwap`, which takes no lock.
//! - A writer builds into a fork ([`MvccGraph::fork`]): a `Graph` it owns,
//!   Copy-on-Write and invisible to readers until it is committed.
//! - [`MvccGraph::commit`] publishes a fork only if it still extends the
//!   published version, so a fork that another commit overtook is refused
//!   rather than published over it.
//!
//! ## Who serializes publishers
//!
//! The host's global lock does. `commit` and `commit_indexer_batch` take
//! `&self`, so they need no per-graph lock, and every host publishes while
//! holding the global lock. A commit also publishes by compare-and-swap
//! against the version it checked, so a second publisher that slipped past
//! the lock is refused ([`CommitError::Stale`]) rather than published over.
//! Forking takes nothing at all, which is why a fork has to be checked for
//! staleness instead.
//!
//! ```text
//!  MvccGraph
//!  ┌─────────────────────────────────────────────────────┐
//!  │  graph: ArcSwap<Graph>             (published v1)   │
//!  └─────────────────────────────────────────────────────┘
//!
//!  Reader 1 ──read()──▶ loads Arc ──▶ sees Graph v1
//!  Reader 2 ──read()──▶ loads Arc ──▶ sees Graph v1
//!
//!  Writer ──fork()──▶ Graph::new_version() ──▶ Graph v2 (owned, private)
//!    │                 (COW matrices, COW AttributeStore)
//!    │── mutations on v2 ──▶ ...
//!    │── commit(v2) ──▶ v2 still extends v1? valid? swap graph pointer
//!    │
//!    │  Readers now see v2; v1 is dropped when last Arc goes away
//!
//!  Abandoned writer ──▶ drops v2; there is nothing to release
//! ```
//!
//! ## Version Lifecycle
//!
//! ```text
//!  ┌──────┐   fork()     ┌──────────┐  commit()   ┌───────────┐
//!  │  v1  │ ────────────▶│ v2 (wip) │ ──────────▶ │ v2 (live) │
//!  │(live)│              │          │             │           │
//!  └──────┘              └──────────┘             └───────────┘
//!                              │
//!                   dropped, or refused by commit()
//!                              │
//!                              ▼
//!                         (discarded)
//! ```
//!
//! ## Thread Safety
//!
//! Readers never block -- they load the `Arc` to the current graph from the
//! `ArcSwap`, and a commit publishes by swapping it, through `&self`.
//!
//! A published version is an `Arc<Graph>`, so nothing can change it in place:
//! the types allow only shared access to it. A fork is a `Graph` its writer
//! owns and changes through `&mut`; [`MvccGraph::commit`] takes it by value
//! and hands back the `Arc` it published.

use std::sync::Arc;

use arc_swap::ArcSwap;
use thiserror::Error;

use crate::graph::graph::{Graph, NodeOpError};
use crate::index::falkordb::online_build;
use crate::index::falkordb::versioned::{IndexerCommit, PreparedBatch};

/// MVCC coordinator for concurrent graph access.
///
/// Provides snapshot isolation: readers see a consistent committed state
/// while a writer can make changes that become visible only on commit.
pub struct MvccGraph {
    /// Current committed graph version. Replaced only by a commit's compare-and-swap.
    graph: ArcSwap<Graph>,
}

/// Why [`MvccGraph::commit`] refused a version. Whichever it is, the version
/// was not published and the published graph is as it was.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum CommitError {
    /// Another version was published after this one was forked, so it no
    /// longer extends the published graph.
    #[error("the graph was written after this version was forked")]
    Stale,
    /// The version failed [`Graph::validate`].
    #[error(transparent)]
    Invalid(#[from] NodeOpError),
}

unsafe impl Send for MvccGraph {}
unsafe impl Sync for MvccGraph {}

impl MvccGraph {
    #[must_use]
    pub fn new(
        n: u64,
        e: u64,
        cache_size: usize,
        name: &str,
    ) -> Arc<Self> {
        Self::from_graph(Graph::new(n, e, cache_size, 0, name))
    }

    /// Create an `MvccGraph` from an already-constructed `Graph`.
    /// Used by the RDB load path.
    #[must_use]
    pub fn from_graph(graph: Graph) -> Arc<Self> {
        Arc::new(Self {
            graph: ArcSwap::from_pointee(graph),
        })
    }

    /// The published version. Takes no lock.
    ///
    /// Each call loads the pointer again, so two calls can return different
    /// versions if something committed in between.
    #[must_use]
    pub fn read(&self) -> Arc<Graph> {
        self.graph.load_full()
    }

    /// A private version of the published graph to build a write into.
    ///
    /// Readers do not see it until [`Self::commit`] publishes it, and
    /// dropping it discards the write: forking takes nothing that has to be
    /// given back. So a writer can fork while it is still matching as a
    /// reader, and an inline writer that commits meanwhile is never refused
    /// for it (#3093) — the fork goes stale instead ([`Self::is_stale`]).
    #[must_use]
    pub fn fork(&self) -> Graph {
        self.graph.load().new_version()
    }

    /// Whether a version was published after `fork` was made, so it no
    /// longer extends the published graph and [`Self::commit`] would refuse
    /// it.
    ///
    /// For a writer that forked before it held the write lock: it asks once
    /// it holds it, before it touches state that is not versioned — the index
    /// documents a `Commit` publishes, which dropping the fork cannot take
    /// back. Nothing else commits while the lock is held, so the answer stands
    /// until this writer's own commit.
    #[must_use]
    pub fn is_stale(
        &self,
        fork: &Graph,
    ) -> bool {
        self.graph.load().version + 1 != fork.version
    }

    /// Bring a writer's `fork`, which is not stale ([`Self::is_stale`]), onto the indexer batches
    /// published since it was made. A batch changes no data, so what the writer read still holds:
    /// each index the batches moved on becomes the published copy, with their progress, and what
    /// the fork wrote in it is re-applied (`Graph::rebase_onto_indexer_batches`).
    ///
    /// For a writer that forked before it held the write lock, as it escalates, right after
    /// [`Self::is_stale`]: what it publishes and reads from then on has the batches' progress, and
    /// nothing else publishes before its own commit.
    pub fn rebase_onto_indexer_batches(
        &self,
        fork: &mut Graph,
    ) {
        let published = self.graph.load_full();
        // Until a build runs in the background, no published column is `Building`, and nothing
        // is rebased.
        if fork.overtaken_by_indexer_batches(&published) {
            fork.rebase_onto_indexer_batches(&published);
        }
    }

    /// Publish `fork` as the current version, and return it.
    ///
    /// Checks before touching anything, so a refusal leaves the published
    /// version untouched. This is the only place a version becomes visible, so
    /// every writer gets these checks; a writer that publishes unversioned
    /// state before it commits also asks [`Self::is_stale`] first.
    ///
    /// A refusal needs no cleanup: nothing was taken, and the refused version
    /// is dropped.
    ///
    /// Takes a shared reference: publishing is a compare-and-swap of the published
    /// pointer. The caller holds the host's global lock, which keeps commits
    /// apart and the swap out of the way of the host forking (#452); it needs no
    /// per-graph lock. It takes the `Arc` the graph lives in so that it can hand each background
    /// index build it starts a weak handle to it ([`Arc::downgrade`]).
    ///
    /// # Errors
    ///
    /// [`CommitError::Stale`] if `fork` no longer extends the published
    /// graph, or if another version was published while this commit ran (only
    /// a host publishing without the global lock lets that happen),
    /// [`CommitError::Invalid`] if [`Graph::validate`] refuses it.
    pub fn commit(
        self: &Arc<Self>,
        mut fork: Graph,
    ) -> Result<Arc<Graph>, CommitError> {
        let published = self.graph.load_full();
        // SPIKE W4: a writer's version must never undo a published merge (its rebase's job);
        // counted, for the history check.
        if fork
            .falkordb_index
            .vectors_undo_merge(&published.falkordb_index)
        {
            crate::index::falkordb::vector::w4::add(crate::index::falkordb::vector::w4::UNDONE, 1);
        }
        {
            use crate::index::falkordb::vector::st;
            let _t = st::time(st::P_PREPARE);
            Self::prepare(&published, &mut fork, true)?;
        }
        // The indexes to build, asked of the version this one replaces before it is replaced.
        let to_build = fork.indexes_to_build_since(&published);
        // SPIKE ST: the publish, and the release of this thread's handle on the old version.
        let version = {
            use crate::index::falkordb::vector::st;
            let _t = st::time(st::P_PUBLISH);
            let v = self.publish(&published, Arc::new(fork))?;
            drop(published);
            v
        };
        // SPIKE W4: start a merge of each vector index that wants one and has none running.
        {
            use crate::index::falkordb::vector::st;
            let _t = st::time(st::P_MERGES);
            self.start_vector_merges(&version);
        }
        // Each `Building` index this version brings in, new or created again, starts its build: a
        // job per generation, started only by the commit that brings it in, so a commit made during
        // the build, an indexer batch's included, starts nothing.
        for (id, generation) in to_build {
            online_build::enqueue(Arc::downgrade(self), id, generation);
        }
        Ok(version)
    }

    /// Commit an indexer batch. `prepared` is a build version of a published one
    /// ([`Graph::new_build_version`]) with `batch` already applied
    /// ([`Graph::indexer_prepare`]), made with no lock held. How it goes in depends on what
    /// committed since ([`Graph::indexer_fit`]):
    /// - nothing: `prepared` is published as it is;
    /// - only other indexes' batches: `batch`'s index is put into a new build version of the
    ///   published one, which is published ([`Graph::with_batch_index`]);
    /// - writers, and no other batch on `batch`'s index: the index is caught up with what the
    ///   writers changed, whichever way is cheaper. Either the changed entities are refreshed in
    ///   `prepared`'s copy, or the batch, without them, is inserted into the published copy. The
    ///   result goes into a new build version of the published one, which is published
    ///   ([`Graph::caught_up_onto`]);
    /// - writers, and catching up would do more than `batch`'s limit allows
    ///   ([`PreparedBatch::limit_catch_up`]): nothing is published
    ///   ([`CatchUpTooLarge`](crate::index::falkordb::versioned::Discarded::CatchUpTooLarge)), and
    ///   the index's next batch starts from its published cursor;
    /// - `batch`'s index was dropped or created again, or another batch committed on the same
    ///   index: nothing is published, and the index's next batch starts from its published cursor.
    ///   Another batch on the index is a bug in the builder's one job per generation
    ///   ([`AnotherBatch`](crate::index::falkordb::versioned::Discarded::AnotherBatch)), which
    ///   leaves nothing wrong.
    ///
    /// The commit changes no graph data and keeps the data version, so it does not make a writer's
    /// fork stale ([`Self::is_stale`]).
    ///
    /// The caller holds the host's global lock, as a writer does to publish; it needs no
    /// per-graph lock. The fit is made against the published version this commit loads, and the
    /// version is published over that one: a batch that writers overtook is caught up, or, if that
    /// would do more than its limit allows, discarded; it is never refused as stale
    /// ([`CommitError::Stale`]) for being overtaken.
    ///
    /// # Errors
    ///
    /// [`CommitError::Invalid`] if [`Graph::validate`] refuses the version, [`CommitError::Stale`]
    /// if another version was published while this commit ran (only a host publishing without the
    /// global lock lets that happen). Nothing is published.
    pub(crate) fn commit_indexer_batch(
        &self,
        mut prepared: Graph,
        batch: &PreparedBatch,
    ) -> Result<IndexerCommit, CommitError> {
        let published = self.graph.load_full();
        let fit = prepared.indexer_fit(&published, batch);
        let version = match fit {
            IndexerCommit::Same => {
                Self::prepare(&published, &mut prepared, false)?;
                prepared
            }
            IndexerCommit::Swap => {
                let mut graph = prepared.with_batch_index(&published, batch);
                Self::prepare(&published, &mut graph, false)?;
                graph
            }
            IndexerCommit::CatchUp(how) => {
                let mut graph = prepared.caught_up_onto(&published, batch, how);
                Self::prepare(&published, &mut graph, false)?;
                graph
            }
            IndexerCommit::Discarded(_) => return Ok(fit),
        };
        self.publish(&published, Arc::new(version))?;
        Ok(fit)
    }

    /// SPIKE W4: start a merge, on the index builder's pool, of each vector index of `version`
    /// that wants one and has none running.
    pub(crate) fn start_vector_merges(
        self: &Arc<Self>,
        version: &Graph,
    ) {
        for (key, set) in version.falkordb_index.vector_sets() {
            // SPIKE C1: an index still building gets its build job (once: the flag a merge
            // claims is also the build's, and a building index never wants a merge).
            if set.building {
                if set.try_begin_merge()
                    && !online_build::enqueue_vector_build(Arc::downgrade(self), key.clone())
                {
                    set.merging_flag()
                        .store(false, std::sync::atomic::Ordering::SeqCst);
                }
                continue;
            }
            // SPIKE PL: the writer's fold tasks, then the merger (a one-graph run may have just
            // been marked ready), then a re-fold behind a running merge.
            // SPIKE PL2: the merger first (it pops the ready head run once it holds the
            // minimum, or after the quiet second), then one fold while more than N graphs wait.
            // SPIKE PL4: the next fold step (one at a time: it seals on the way), then the
            // merger (the sealed head alone), then the list's composition is noted.
            if crate::index::falkordb::vector::pl::v4() {
                use crate::index::falkordb::vector::{pl, VectorSet};
                online_build::pl_register(Arc::downgrade(self), key);
                if let Some(run) = set.pl4_claim_fold() {
                    online_build::pl_push(Arc::downgrade(self), key.clone(), run, false);
                }
                if set.wants_merge() && set.try_begin_merge() {
                    let run = set.pl_merge_run();
                    let claimed = !run.is_empty() && VectorSet::pl_claim_all(&run);
                    if claimed {
                        for g in &run {
                            g.pl.set_by_merger();
                        }
                    }
                    if !claimed
                        || !online_build::enqueue_vector_merge_pl(
                            Arc::downgrade(self),
                            key.clone(),
                            run.clone(),
                        )
                    {
                        if claimed {
                            for g in &run {
                                g.pl.release();
                            }
                        }
                        set.merging_flag()
                            .store(false, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                // SPIKE PL5: the free merger's wait: for the fold step that owns the open P (the
                // seal waits for it to publish), or for the minimum. A merge's start closes it.
                if pl::v5() {
                    match set.pl5_hold() {
                        Some(true) => {
                            pl::hold_close(&pl::HOLD_MIN_SINCE, "min");
                            pl::hold_open(&pl::HOLD_FOLD_SINCE);
                        }
                        Some(false) => {
                            pl::hold_close(&pl::HOLD_FOLD_SINCE, "fold");
                            pl::hold_open(&pl::HOLD_MIN_SINCE);
                        }
                        None => {}
                    }
                }
                pl::comp(set.pl4_comp());
                continue;
            }
            if crate::index::falkordb::vector::pl::v2() {
                use crate::index::falkordb::vector::{pl, VectorSet};
                online_build::pl_register(Arc::downgrade(self), key);
                if set.wants_merge() {
                    if set.try_begin_merge() {
                        let (_, below) = set.pl2_merge_ok();
                        let run = set.pl_merge_run();
                        let claimed = !run.is_empty() && VectorSet::pl_claim_all(&run);
                        if claimed {
                            for g in &run {
                                g.pl.set_by_merger();
                            }
                            if below {
                                pl::add(pl::IDLE_MERGES, 1);
                            }
                        }
                        if !claimed
                            || !online_build::enqueue_vector_merge_pl(
                                Arc::downgrade(self),
                                key.clone(),
                                run.clone(),
                            )
                        {
                            if claimed {
                                for g in &run {
                                    g.pl.release();
                                }
                            }
                            set.merging_flag()
                                .store(false, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                } else if !set.merge_running() {
                    // SPIKE PL3: a head below the minimum is folded with the filled slots behind
                    // it into one graph, which the merger then takes alone.
                    if let Some(run) = set.pl3_claim_head_fold() {
                        pl::add(pl::HEAD_FOLDS, 1);
                        pl::hold_close(&pl::HOLD_MIN_SINCE, "min");
                        pl::hold_open(&pl::HOLD_FOLD_SINCE);
                        online_build::pl_push(Arc::downgrade(self), key.clone(), run, false);
                    } else if pl::v3() && set.pl3_head_folding() {
                        pl::hold_close(&pl::HOLD_MIN_SINCE, "min");
                        pl::hold_open(&pl::HOLD_FOLD_SINCE);
                    } else if pl::v3() && set.pl2_merge_ok().1 {
                        pl::hold_open(&pl::HOLD_MIN_SINCE);
                    }
                    if set.pl_head_blocked() {
                        pl::blocked();
                    } else if set.pl2_merge_ok().1 {
                        pl::add(pl::BELOW_MIN, 1);
                    }
                }
                if let Some(run) = set.pl2_claim_fold() {
                    online_build::pl_push(Arc::downgrade(self), key.clone(), run, false);
                }
                continue;
            }
            if crate::index::falkordb::vector::pl::on() {
                online_build::pl_register(Arc::downgrade(self), key);
                for run in set.pl_claim_folds(false) {
                    online_build::pl_push(Arc::downgrade(self), key.clone(), run, false);
                }
                if set.wants_merge() {
                    // The merger owns its run from here: no re-fold can take it.
                    if set.try_begin_merge() {
                        let run = set.pl_merge_run();
                        let claimed = !run.is_empty()
                            && crate::index::falkordb::vector::VectorSet::pl_claim_all(&run);
                        if !claimed
                            || !online_build::enqueue_vector_merge_pl(
                                Arc::downgrade(self),
                                key.clone(),
                                run.clone(),
                            )
                        {
                            if claimed {
                                for g in &run {
                                    g.pl.release();
                                }
                            }
                            set.merging_flag()
                                .store(false, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                } else if !set.merge_running() && set.pl_head_blocked() {
                    crate::index::falkordb::vector::pl::blocked();
                }
                if set.merge_running() {
                    if let Some(run) = set.pl_claim_refold() {
                        online_build::pl_push(Arc::downgrade(self), key.clone(), run, true);
                    }
                }
                continue;
            }
            if set.wants_merge() && set.try_begin_merge() {
                if !online_build::enqueue_vector_merge(Arc::downgrade(self), key.clone()) {
                    set.merging_flag()
                        .store(false, std::sync::atomic::Ordering::SeqCst);
                }
            }
            // SPIKE MF: and a fold of the graphs waiting behind the running merge.
            if set.fold_input().is_some() && set.try_begin_fold() {
                if !online_build::enqueue_vector_fold(Arc::downgrade(self), key.clone()) {
                    set.folding_flag()
                        .store(false, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }

    /// SPIKE MF: (W's entries, graphs waiting unfolded) of the first vector index of the
    /// published version whose writes must wait ([`VectorSet::capped`]), if any.
    #[must_use]
    pub fn vector_capped(&self) -> Option<(u64, usize, u64)> {
        self.vector_capped_why().map(|(a, b, c, _, _)| (a, b, c))
    }

    /// SPIKE PL2: as [`Self::vector_capped`], plus main's live nodes and the reason
    /// ([`VectorSet::cap_reason`]; 0 outside PL2).
    #[must_use]
    pub fn vector_capped_why(&self) -> Option<(u64, usize, u64, u64, u8)> {
        let g = self.graph.load();
        g.falkordb_index
            .vector_sets()
            .find(|(_, s)| s.capped())
            .map(|(_, s)| {
                let why = if crate::index::falkordb::vector::pl::v2() { s.cap_reason() } else { 0 };
                (s.w_entries(), s.unfolded(), s.unfolded_vecs(), s.main.live(), why)
            })
    }

    /// SPIKE MF: as a writer escalates, holding no lock: wait while a vector index of the
    /// published version is capped, until a fold publishes. Logs and counts the wait.
    /// SPIKE PL9: returns the ns this write waited here (paced and hard cap together).
    pub fn wait_vector_cap(&self) -> u64 {
        use crate::index::falkordb::vector::{fc, pl6, pl9, w4, wc};
        if fc::cap() == 0 && !wc::on() {
            return 0;
        }
        // SPIKE PL6: the writer cap off.
        if pl6::nocap() {
            return 0;
        }
        // SPIKE PL9: with the pre-commit wait (C) the door goes: no pacer, no hard cap.
        if pl9::on() {
            return 0;
        }
        let mut waited = 0u64;
        // SPIKE PL6: the paced wait first; the hard cap below stays as the backstop.
        // SPIKE PL7: with `FALKORDB_VECTOR_PACE_MAXWAIT_MS` the hard cap only paces (see
        // `pl6::maxwait`), and every pacing decision is logged (ns 0 included).
        let maxwait = pl6::maxwait().is_some();
        let mut paced = false;
        if pl6::pace() {
            let graphs_over = maxwait && self.vector_capped_why().is_some_and(|c| c.4 & 1 != 0);
            let t_start = w4::unix_ns();
            if let Some(p) = pl6::pace_wait_ext(|| self.vector_backlog(), graphs_over) {
                paced = true;
                waited += p.ns;
                if p.ns > 0 || maxwait {
                    let reason = if p.cut { "paced_cut" } else { "paced" };
                    fc::LOG.lock().unwrap().push(format!(
                        "{{\"kind\":\"wait\",\"reason\":\"{reason}\",\"t_start\":{t_start},\"ns\":{},\"n\":{},\"backlog\":{},\"soft\":{},\"cap\":{},\"r\":{:.0},\"half\":{},\"early\":{},\"cut\":{},\"debt_ns\":{},\"over\":{},\"graphs_over\":{}}}",
                        p.ns, p.n, p.backlog, p.soft, p.cap, p.r, u8::from(p.half), u8::from(p.early),
                        u8::from(p.cut), p.debt_ns, u8::from(p.over), u8::from(graphs_over)
                    ));
                }
            }
        }
        let Some((w_entries, unfolded, unfolded_vecs, main_live, why)) = self.vector_capped_why() else {
            return waited;
        };
        // SPIKE PL7: the hard cap's wait is at most W_max, and none when the pacer ran.
        if let Some((ns, cut)) = pl6::cap_wait(|| self.vector_capped().is_some(), paced) {
            let reason = match (paced, why) {
                (true, _) => "over_cap_paced",
                (false, 1) => "capw_graphs",
                (false, 2) => "capw_vecs",
                (false, 3) => "capw_both",
                _ => "capw",
            };
            let t_start = w4::unix_ns();
            fc::LOG.lock().unwrap().push(format!(
                "{{\"kind\":\"wait\",\"reason\":\"{reason}\",\"t_start\":{t_start},\"ns\":{ns},\"cut\":{},\"unfolded\":{unfolded},\"backlog\":{unfolded_vecs},\"main_live\":{main_live},\"why\":{why}}}",
                u8::from(cut)
            ));
            return waited + ns;
        }
        let t_start = w4::unix_ns();
        let ns = fc::wait_while(|| self.vector_capped().is_some());
        fc::add(fc::WAITS, 1);
        fc::add(fc::NS_WAIT, ns);
        fc::max(fc::NS_WAIT_MAX, ns);
        let reason = match why {
            1 => "cap_graphs",
            2 => "cap_vecs",
            3 => "cap_both",
            _ => "cap",
        };
        let r = pl6::rate().unwrap_or(0.0);
        fc::LOG.lock().unwrap().push(format!(
            "{{\"kind\":\"wait\",\"reason\":\"{reason}\",\"t_start\":{t_start},\"ns\":{ns},\"w_entries\":{w_entries},\"unfolded\":{unfolded},\"unfolded_vecs\":{unfolded_vecs},\"backlog\":{unfolded_vecs},\"main_live\":{main_live},\"why\":{why},\"r\":{r:.0}}}"
        ));
        waited + ns
    }

    /// SPIKE PL9: (index, entries not in main, vector cap) of every native vector index of the
    /// head (the published version).
    #[must_use]
    pub fn vector_levels(&self) -> Vec<(String, u64, u64)> {
        let g = self.graph.load();
        g.falkordb_index
            .vector_sets()
            .map(|(k, s)| (format!("{}.{}", k.0, k.1), s.unfolded_vecs(), s.pl2_cap_vecs()))
            .collect()
    }

    /// SPIKE PL10: per native vector index of the head: (index, frozen graphs, W's live entries,
    /// main's live-id fingerprint: count, sum, sum of squares, mixed xor).
    #[must_use]
    pub fn vector_id_fingerprints(&self) -> Vec<(String, u64, u64, (u64, u64, u64, u64))> {
        let g = self.graph.load();
        g.falkordb_index
            .vector_sets()
            .map(|(k, s)| {
                (
                    format!("{}.{}", k.0, k.1),
                    s.frozen.len() as u64,
                    s.w.live(),
                    s.main.live_id_fingerprint(),
                )
            })
            .collect()
    }

    /// SPIKE VE1: per vector store of the published version's node attributes, [attribute, live
    /// vectors, uppers, directories, leaves, requested bytes, jemalloc-class bytes] (the vectors
    /// themselves not counted).
    #[must_use]
    pub fn vector_ve1_state(&self) -> Vec<[u64; 7]> {
        let g = self.graph.load();
        g.node_attrs()
            .ve1_bytes()
            .into_iter()
            .map(|(a, b)| {
                [
                    u64::from(a),
                    b.live as u64,
                    b.uppers as u64,
                    b.dirs as u64,
                    b.leaves as u64,
                    b.requested as u64,
                    b.class as u64,
                ]
            })
            .collect()
    }

    /// SPIKE BP: per native vector index of the published version: (key, [entries not in main,
    /// the vector cap, frozen graphs, main live, W live]).
    #[must_use]
    pub fn vector_bp_state(&self) -> Vec<(String, [u64; 5])> {
        let g = self.graph.load();
        g.falkordb_index
            .vector_sets()
            .map(|(k, s)| {
                (
                    format!("{}.{}", k.0, k.1),
                    [s.unfolded_vecs(), s.pl2_cap_vecs(), s.frozen.len() as u64, s.main.live(), s.w.live()],
                )
            })
            .collect()
    }

    /// SPIKE PL6: (entries not in main, the vector cap) of the first native vector index of the
    /// published version; (0, max) with none.
    #[must_use]
    pub fn vector_backlog(&self) -> (u64, u64) {
        let g = self.graph.load();
        g.falkordb_index
            .vector_sets()
            .next()
            .map_or((0, u64::MAX), |(_, s)| (s.unfolded_vecs(), s.pl2_cap_vecs()))
    }

    /// SPIKE MF: publish a fold of index `key`: under the host's global lock, like a merge,
    /// keeping the data version. The published index takes `p` in place of `base` and `next`
    /// only if they are still adjacent in its frozen list, behind the running merge (by
    /// identity); otherwise nothing is published.
    pub(crate) fn commit_vector_fold(
        &self,
        key: &crate::index::falkordb::falkordb_index::IndexKey,
        base: &Arc<crate::index::falkordb::vector::VectorIndex>,
        next: &[Arc<crate::index::falkordb::vector::VectorIndex>],
        p: Arc<crate::index::falkordb::vector::VectorIndex>,
    ) -> (Result<Option<bool>, CommitError>, Arc<Graph>) {
        let published = self.graph.load_full();
        let Some(set) = published.falkordb_index.vector_set(key) else {
            return (Ok(None), published);
        };
        let Some(set) = set.install_fold(base, next, p) else {
            return (Ok(Some(false)), published);
        };
        if crate::index::falkordb::vector::d4::on() {
            crate::index::falkordb::vector::d4::set_ver(published.version);
            set.d4_check(published.node_attrs(), "publish(fold)");
        }
        crate::index::falkordb::vector::mw::set_state(&set);
        let mut graph = published.new_build_version();
        graph.falkordb_index.set_vector_set(key, set);
        if let Err(e) = Self::prepare(&published, &mut graph, false) {
            return (Err(e), published);
        }
        let r = self.publish(&published, Arc::new(graph)).map(|_| Some(true));
        (r, published)
    }

    /// SPIKE PL: publish a fold task of index `key`: under the host's global lock, like a merge,
    /// keeping the data version. The published index takes `p` in place of exactly `run`
    /// ([`VectorSet::install_pl_fold`]); `Ok(Some(None))` when the run is no longer there.
    /// Returns (P's position, an older entry still unfolded, the list's length) when published.
    #[allow(clippy::type_complexity)]
    pub(crate) fn commit_vector_pl_fold(
        &self,
        key: &crate::index::falkordb::falkordb_index::IndexKey,
        run: &[Arc<crate::index::falkordb::vector::VectorIndex>],
        p: &Arc<crate::index::falkordb::vector::VectorIndex>,
    ) -> (Result<Option<Option<(usize, bool, usize)>>, CommitError>, Arc<Graph>) {
        let published = self.graph.load_full();
        let Some(set) = published.falkordb_index.vector_set(key) else {
            return (Ok(None), published);
        };
        let Some((set, at, ooo)) = set.install_pl_fold(run, p) else {
            return (Ok(Some(None)), published);
        };
        let len = set.frozen.len();
        crate::index::falkordb::vector::mw::set_state(&set);
        let mut graph = published.new_build_version();
        graph.falkordb_index.set_vector_set(key, set);
        if let Err(e) = Self::prepare(&published, &mut graph, false) {
            return (Err(e), published);
        }
        let r = self.publish(&published, Arc::new(graph)).map(|_| Some(Some((at, ooo, len))));
        (r, published)
    }

    /// SPIKE W4: publish a vector merge of index `key`: under the host's global lock, like an
    /// indexer batch, keeping the data version, so no writer's fork goes stale. The published
    /// version takes `main2` only if its main is the one the merge read and its frozen list still
    /// starts with the graphs the merge consumed (by identity); otherwise nothing is published.
    /// `Ok(None)` when the index is gone, `Ok(Some(false))` when the merge is discarded. Returns
    /// the replaced version too, for the caller to free with no lock held.
    pub(crate) fn commit_vector_merge(
        &self,
        key: &crate::index::falkordb::falkordb_index::IndexKey,
        input: &crate::index::falkordb::vector::MergeInput,
        main2: Arc<crate::index::falkordb::vector::VectorIndex>,
        bug: u8,
    ) -> (Result<Option<bool>, CommitError>, Arc<Graph>) {
        let published = self.graph.load_full();
        let Some(set) = published.falkordb_index.vector_set(key) else {
            return (Ok(None), published);
        };
        let Some(set) = set.install_merge(input, main2, bug) else {
            return (Ok(Some(false)), published);
        };
        if crate::index::falkordb::vector::d4::on() {
            crate::index::falkordb::vector::d4::set_ver(published.version);
            set.d4_check(published.node_attrs(), &format!("publish(m{})", input.d4_id));
        }
        let mut graph = published.new_build_version();
        graph.falkordb_index.set_vector_set(key, set);
        if let Err(e) = Self::prepare(&published, &mut graph, false) {
            return (Err(e), published);
        }
        let r = self.publish(&published, Arc::new(graph)).map(|_| Some(true));
        (r, published)
    }

    /// SPIKE C1: publish a vector index's build: under the host's global lock, like a merge,
    /// keeping the data version. The published index takes `main2` only if it is still building on
    /// the main the build read (by identity); otherwise nothing is published. `Ok(None)` when the
    /// index is gone, `Ok(Some(false))` when the build is discarded. Returns the replaced version
    /// too, for the caller to free with no lock held.
    pub(crate) fn commit_vector_build(
        &self,
        key: &crate::index::falkordb::falkordb_index::IndexKey,
        read_main: &Arc<crate::index::falkordb::vector::VectorIndex>,
        main2: Arc<crate::index::falkordb::vector::VectorIndex>,
    ) -> (Result<Option<bool>, CommitError>, Arc<Graph>) {
        let published = self.graph.load_full();
        let Some(set) = published.falkordb_index.vector_set(key) else {
            return (Ok(None), published);
        };
        let Some(set) = set.install_build(read_main, main2) else {
            return (Ok(Some(false)), published);
        };
        if crate::index::falkordb::vector::d4::on() {
            crate::index::falkordb::vector::d4::set_ver(published.version);
            set.d4_check(published.node_attrs(), "publish(build)");
        }
        let mut graph = published.new_build_version();
        graph.falkordb_index.set_vector_set(key, set);
        if let Err(e) = Self::prepare(&published, &mut graph, false) {
            return (Err(e), published);
        }
        let r = self.publish(&published, Arc::new(graph)).map(|_| Some(true));
        (r, published)
    }

    /// The checks and the last changes before `new_graph` is published over `published`, the
    /// published version as the caller loaded it: `writer` for a writer's version, `false` for an
    /// indexer batch's, which keeps the data version.
    fn prepare(
        published: &Graph,
        new_graph: &mut Graph,
        writer: bool,
    ) -> Result<(), CommitError> {
        // Before any of the work below, so a refusal changes nothing. A batch's version is fitted
        // onto the published one, at its data version ([`Graph::indexer_fit`]): only a writer's
        // can be stale.
        if writer && published.version + 1 != new_graph.version {
            return Err(CommitError::Stale);
        }
        debug_assert!(writer || published.version == new_graph.version);
        new_graph.validate()?;
        {
            new_graph
                .falkordb_index
                .set_batches_published(&published.falkordb_index, !writer);
            new_graph.falkordb_index.publish();
        }

        // If the schema changed (new labels, relationship types, or attributes), make sure
        // schema_version moved.
        let schema = |g: &Graph| {
            (
                g.get_labels().len(),
                g.get_types().len(),
                g.get_node_attribute_names().len(),
                g.get_relationship_attribute_names().len(),
            )
        };
        if schema(published) != schema(new_graph)
            && new_graph.schema_version == published.schema_version
        {
            new_graph.schema_version += 1;
        }

        new_graph.finish_version();

        // Fold away any delta that has grown comparable to its base, then
        // materialize every committed base before publishing. The transaction
        // is done mutating and the write lock is still held, so this is the
        // last point at which a delete-everything's tombstones can be applied
        // — otherwise both the base and a base-sized `dm` stay resident until
        // some later transaction happens to touch the same matrix.
        //
        // The bases must be materialized because readers reach them lock-free
        // (`m()`, raw `m.nvals()`), and any GrB call on a pending matrix
        // finishes that work internally (a mutation) — so two readers racing
        // on a shared pending base corrupt GrB state (GrB_INVALID_OBJECT, heap
        // corruption under stress). dp/dm stay lazy: every read of them goes
        // through the mutex-guarded Matrix::wait first. Per-matrix cost when
        // already synced is one atomic load; waiting the deltas here too was
        // measured at +35% instructions on `create 10k`.
        new_graph.fold_oversized_deltas();
        Ok(())
    }

    /// Publish `version` over `published`, and only over it. Every publisher holds the host's
    /// global lock, so nothing replaces it meanwhile; if a host broke that, the later commit is
    /// refused instead of overwriting the other's version.
    fn publish(
        &self,
        published: &Arc<Graph>,
        version: Arc<Graph>,
    ) -> Result<Arc<Graph>, CommitError> {
        let previous = self.graph.compare_and_swap(published, Arc::clone(&version));
        if !Arc::ptr_eq(&previous, published) {
            return Err(CommitError::Stale);
        }
        // After the swap, so a refused version is never handed to the indexers.
        version.set_indexer_graph(Arc::clone(&version));
        Ok(version)
    }
}

impl Drop for MvccGraph {
    fn drop(&mut self) {
        self.graph.load().cancel_indexing();
    }
}

#[cfg(test)]
mod tests {
    use super::{CommitError, MvccGraph};
    use crate::graph::graphblas::test_init::ensure_init;
    use roaring::RoaringTreemap;
    use std::sync::Arc;

    /// A refused version publishes nothing, and the graph takes the next one.
    #[test]
    fn a_refused_commit_publishes_nothing() {
        ensure_init();
        let mvcc = MvccGraph::new(64, 64, 0, "t");
        let published = mvcc.read();

        let mut invalid = mvcc.fork();
        // Ids 0 and 5 with nothing between: a batch that cannot have come from
        // an allocator, which is what `Graph::validate` refuses.
        let holed: RoaringTreemap = [0u64, 5].into_iter().collect();
        invalid
            .create_nodes(&holed)
            .expect("neither id is live, so the graph takes them");
        assert!(
            matches!(mvcc.commit(invalid), Err(CommitError::Invalid(_))),
            "a hole in the id space must refuse the version"
        );
        assert!(
            Arc::ptr_eq(&mvcc.read(), &published),
            "a refused version must not be published"
        );

        mvcc.commit(mvcc.fork())
            .expect("a refusal leaves nothing behind to block the next write");
    }

    /// A fork takes nothing, so a writer that forks while it is still
    /// matching never blocks one that commits meanwhile (#3093) — its own
    /// fork goes stale instead, and is refused rather than published over the
    /// other writer's version.
    #[test]
    fn a_fork_blocks_no_writer_and_goes_stale_when_one_commits() {
        ensure_init();
        let mvcc = MvccGraph::new(64, 64, 0, "t");

        let matching = mvcc.fork();
        assert!(!mvcc.is_stale(&matching));

        let inline = mvcc
            .commit(mvcc.fork())
            .expect("an open fork must not refuse another writer");

        assert!(
            mvcc.is_stale(&matching),
            "the fork predates the inline commit"
        );
        assert_eq!(mvcc.commit(matching).err(), Some(CommitError::Stale));
        assert!(
            Arc::ptr_eq(&mvcc.read(), &inline),
            "the refused fork must not replace the version it was overtaken by"
        );

        let fresh = mvcc.fork();
        assert!(!mvcc.is_stale(&fresh));
        mvcc.commit(fresh)
            .expect("a fork of the current version commits");
    }

    /// A reader keeps the published version it loaded across a commit, as a
    /// read runtime does for its whole query. The commit publishes by swapping
    /// the pointer, so the reader keeps the version it started on and the next
    /// `read()` returns the new one.
    #[test]
    fn a_commit_leaves_a_held_published_version_alone() {
        ensure_init();
        let mvcc = MvccGraph::new(64, 64, 0, "t");
        let reader = mvcc.read();
        let version = reader.version;

        let mut next = mvcc.fork();
        next.get_label_id_mut("L");
        let published = mvcc.commit(next).expect("a new label commits");

        assert_eq!(reader.version, version);
        assert!(
            reader.get_labels().is_empty(),
            "the reader's version is unchanged"
        );
        assert!(Arc::ptr_eq(&mvcc.read(), &published));
        assert_eq!(published.version, version + 1);
        assert_eq!(published.get_labels().len(), 1);
    }

    /// A commit publishes only over the version it was checked against. Every
    /// publisher holds the host's global lock, so nothing replaces that version
    /// meanwhile; if something did, the commit is refused instead of overwriting
    /// the other publisher's version.
    #[test]
    fn a_commit_checked_against_a_replaced_version_is_refused() {
        ensure_init();
        let mvcc = MvccGraph::new(64, 64, 0, "t");
        let checked = mvcc.read();
        let second = mvcc.fork();
        let first = mvcc.commit(mvcc.fork()).expect("the first version commits");

        assert_eq!(
            mvcc.publish(&checked, Arc::new(second)).err(),
            Some(CommitError::Stale),
            "checked against the replaced version, so not published"
        );
        assert!(
            Arc::ptr_eq(&mvcc.read(), &first),
            "the first version stays published"
        );
    }
}
