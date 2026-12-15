//! SPIKE P0 (#4030): the native vector index, as small as it can be. Spike code, never merged.
//!
//! One write graph W per index: a Vamana graph (DiskANN) that lives in the graph version, inside
//! [`FalkorDbIndex`](super::falkordb_index::FalkorDbIndex), behind an `Arc`. A writer's fork
//! changes its own copy (`Arc::make_mut`, then block-level copy-on-write below), readers keep the
//! one their version holds, and consecutive writers share it. W2 adds frozen graphs.
//!
//! The index keeps **no copy of the vectors**: it holds neighbour lists of node ids and a dead
//! set, and reads every vector from the version's [`AttributeStore`] by borrowing
//! ([`AttributeStore::vec_f32`]).
//!
//! SPIKE W3b: records are keyed by **node id**, not by slot, in attribute-store-like blocks (the
//! design's layout, prototype `spike2_idkeyed_code`): 32 ids per block, a presence bitmap, fixed
//! records packed by rank, a two-level directory (root -> 64 blocks -> block), copy-on-write per
//! block. A node's record in a graph is its neighbour list there. A deleted node's record keeps
//! its links (W3a's pass-through) until the same id is inserted again into the same graph, which
//! overwrites it (only W is writable). How deletes are stored is a switch, see [`VectorSet`].
//!
//! Settings are spike 8's: R = 2M (64 for M = 32) with 10% room in the list, prune to R,
//! `L_build` = efConstruction / 2, alpha 1.1 on squared distances, at most 750 prune candidates,
//! multi-round lazy prune, the reachability guard on. Squared Euclidean only.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::missing_panics_doc,
    reason = "spike code"
)]

use std::cell::RefCell;
use std::sync::Arc;

use roaring::RoaringBitmap;
use simsimd::SpatialSimilarity;

use crate::graph::attribute_store::{AttributeStore, prefetch};
use crate::index::falkordb::data_structures::cow_btree::CowBTree;

/// SPIKE W1 temporary timers: nanoseconds and counts, summed across inserts. Read with
/// `GRAPH.DEBUG VSTATS`.
/// SPIKE IC (#4030): this thread's insert distances by phase (search, prune, back edges) and
/// back-edge re-prunes, for `VectorIndex::insert` only (the merge counts its own).
pub mod ic {
    use std::cell::Cell;
    thread_local! {
        pub static D: [Cell<u64>; 4] = const { [Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)] };
    }
    pub const SEARCH: usize = 0;
    pub const PRUNE: usize = 1;
    pub const BACK: usize = 2;
    pub const BACK_PRUNES: usize = 3;
    pub fn add(i: usize, n: u64) { D.with(|d| d[i].set(d[i].get() + n)); }
    #[must_use]
    pub fn get(i: usize) -> u64 { D.with(|d| d[i].get()) }
}

pub mod w1 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;
    pub const NAMES: [&str; 38] = [
        "inserts", "ns_apply", "ns_search", "ns_prune", "ns_back_edges", "ns_back_prune",
        "ns_cow", "cow_copies", "cow_bytes", "ns_make_mut_w", "ns_medoid", "medoid_count",
        "ns_set_list", "ns_gil_hold", "ns_gil_wait", "publishes", "w_clone_bytes", "ns_dead_clone",
        "q_dist_evals", "q_count", "freezes", "q_graphs",
        // SPIKE W3b
        "removes", "ns_remove", "del_probes", "del_bm_writes", "dead_clone_bytes",
        "frozen_cow_bytes", "q_lookups", "q_dups", "reissues", "orphans_kept", "orphans_lost",
        "cow_blocks", "cow_block_bytes", "cow_dir_bytes", "ghosts", "q_ghost_probes",
    ];
    pub static C: [AtomicU64; 38] = [const { AtomicU64::new(0) }; 38];
    pub const INSERTS: usize = 0;
    pub const APPLY: usize = 1;
    pub const SEARCH: usize = 2;
    pub const PRUNE: usize = 3;
    pub const BACK: usize = 4;
    pub const BACK_PRUNE: usize = 5;
    pub const COW: usize = 6;
    pub const COW_N: usize = 7;
    pub const COW_B: usize = 8;
    pub const MAKE_MUT_W: usize = 9;
    pub const MEDOID: usize = 10;
    pub const MEDOID_N: usize = 11;
    pub const SET_LIST: usize = 12;
    pub const GIL_HOLD: usize = 13;
    pub const GIL_WAIT: usize = 14;
    pub const PUBLISHES: usize = 15;
    pub const W_CLONE_B: usize = 16;
    pub const DEAD_CLONE: usize = 17;
    pub const Q_DIST: usize = 18;
    pub const Q_COUNT: usize = 19;
    pub const FREEZES: usize = 20;
    pub const Q_GRAPHS: usize = 21;
    /// Node removals applied (deletes, label removals, the delete half of an update).
    pub const REMOVES: usize = 22;
    pub const NS_REMOVE: usize = 23;
    /// Graphs whose record directory a removal looked in.
    pub const DEL_PROBES: usize = 24;
    /// Dead-bitmap (or tombstone) inserts and removes.
    pub const DEL_BM_WRITES: usize = 25;
    /// Bytes of dead bitmaps cloned because a reader's version shared them.
    pub const DEAD_CLONE_B: usize = 26;
    /// (a) only: bytes copied to make a frozen graph's struct and the frozen list writable.
    pub const FROZEN_COW_B: usize = 27;
    /// Reader: probes into newer graphs' tombstones and records ((b) only).
    pub const Q_LOOKUPS: usize = 28;
    /// Reader: a node returned by two graphs (0 when the dead state is right).
    pub const Q_DUPS: usize = 29;
    /// Inserts that overwrote a record of the same id in W.
    pub const REISSUES: usize = 30;
    pub const ORPHANS_KEPT: usize = 31;
    pub const ORPHANS_LOST: usize = 32;
    pub const COW_BLOCKS: usize = 33;
    pub const COW_BLOCK_B: usize = 34;
    pub const COW_DIR_B: usize = 35;
    /// Ghost records written (an overwritten record of a reissued or updated id in W).
    pub const GHOSTS: usize = 36;
    /// Reader and writer: ghost records passed through.
    pub const Q_GHOST: usize = 37;
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    pub fn since(i: usize, t: Instant) { add(i, t.elapsed().as_nanos() as u64); }
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(C.iter()).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn reset() { for c in &C { c.store(0, Relaxed); } }
}

/// SPIKE W4: merge counters and settings. Read with `GRAPH.DEBUG VSTATS` (appended to W1's).
pub mod w4 {
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    pub const NAMES: [&str; 43] = [
        "m_started", "m_published", "m_discarded", "m_gone", "rebases", "ns_rebase",
        "ns_m_publish_gil", "m_no_room", "m_stranded", "m_rescued", "m_lost", "ns_m_delete",
        "ns_m_search", "ns_m_back", "ns_m_apply", "ns_m_entry", "ns_m_total", "m_deleted",
        "m_inserted", "m_repruned", "m_blocks_copied", "m_undone", "m_rebase_anomaly",
        "ns_m_delay", "ns_pub_rebase", "pub_rebase_n", "ns_pub_rebase_max", "ns_pub_plain",
        "pub_plain_n", "ns_pub_plain_max", "ns_m_publish_gil_max",
        // SPIKE D2: the writer guard, by path
        "g_room", "g_nearest", "g_evict", "g_failed",
        // SPIKE D5: the merge's reachability walk, and the search's re-passes of dead nodes
        "w_unmarked", "w_room", "w_evict", "w_failed", "w_dist", "w_visited", "ns_w_cpu", "repass",
    ];
    pub static C: [AtomicU64; 43] = [const { AtomicU64::new(0) }; 43];
    pub const W_UNMARKED: usize = 35;
    pub const W_ROOM: usize = 36;
    pub const W_EVICT: usize = 37;
    pub const W_FAILED: usize = 38;
    pub const W_DIST: usize = 39;
    pub const W_VISITED: usize = 40;
    pub const W_CPU: usize = 41;
    pub const REPASS: usize = 42;
    pub const G_ROOM: usize = 31;
    pub const G_NEAREST: usize = 32;
    pub const G_EVICT: usize = 33;
    pub const G_FAILED: usize = 34;
    /// A concurrent writer's publish (GIL hold) that rebased over a merge, and one that did not.
    pub const PUB_REB_NS: usize = 24;
    pub const PUB_REB_N: usize = 25;
    pub const PUB_REB_MAX: usize = 26;
    pub const PUB_NS: usize = 27;
    pub const PUB_N: usize = 28;
    pub const PUB_MAX: usize = 29;
    pub const NS_GIL_MAX: usize = 30;
    pub fn max(i: usize, v: u64) { C[i].fetch_max(v, Relaxed); }
    /// (start, end) of each merge (unix ns), and whether it published: `GRAPH.DEBUG VMERGELOG`.
    pub static LOG: std::sync::Mutex<Vec<(u64, u64, u64)>> = std::sync::Mutex::new(Vec::new());
    #[must_use]
    pub fn unix_ns() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    }
    pub const STARTED: usize = 0;
    pub const PUBLISHED: usize = 1;
    pub const DISCARDED: usize = 2;
    pub const GONE: usize = 3;
    pub const REBASES: usize = 4;
    pub const NS_REBASE: usize = 5;
    pub const NS_GIL: usize = 6;
    pub const NO_ROOM: usize = 7;
    pub const STRANDED: usize = 8;
    pub const RESCUED: usize = 9;
    pub const LOST: usize = 10;
    pub const NS_DELETE: usize = 11;
    pub const NS_SEARCH: usize = 12;
    pub const NS_BACK: usize = 13;
    pub const NS_APPLY: usize = 14;
    pub const NS_ENTRY: usize = 15;
    pub const NS_TOTAL: usize = 16;
    pub const DELETED: usize = 17;
    pub const INSERTED: usize = 18;
    pub const REPRUNED: usize = 19;
    pub const BLOCKS: usize = 20;
    /// A writer published a version whose vector index had fewer merges than the published one.
    pub const UNDONE: usize = 21;
    pub const ANOMALY: usize = 22;
    pub const NS_DELAY: usize = 23;
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(C.iter()).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn reset() {
        for c in &C { c.store(0, Relaxed); }
        LOG.lock().unwrap().clear();
    }

    fn env_u64(name: &str, default: u64) -> u64 {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }
    /// Planted bug (env `FALKORDB_VECTOR_BUG`, default 0 = none): 1 = the writer's rebase keeps
    /// the fork's main and frozen list; 2 = the merge publish drops frozen graphs appended while
    /// it ran; 3 = the delete step skips the neighbour repair and the guard; 4 = the merge ignores
    /// the first consumed graph's tombstones. `GRAPH.DEBUG VBUG n` sets it.
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    #[must_use]
    pub fn bug() -> u8 {
        let m = BUG.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = env_u64("FALKORDB_VECTOR_BUG", 0) as u8;
        BUG.store(m, Relaxed);
        m
    }
    /// SPIKE R1: run-time overrides of the merge's thread count, K and tombstone trigger
    /// (`GRAPH.DEBUG VMERGE THREADS|K|TOMB n`); `u64::MAX` = not set, the env var decides.
    pub static THREADS_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    pub static K_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    pub static TOMB_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    fn or_env(set: &std::sync::atomic::AtomicU64, name: &str, default: u64) -> u64 {
        let v = set.load(Relaxed);
        if v == u64::MAX { env_u64(name, default) } else { v }
    }
    /// Merges on (env `FALKORDB_VECTOR_MERGE`, default 1). Also makes CREATE INDEX build main.
    #[must_use]
    pub fn on() -> bool { env_u64("FALKORDB_VECTOR_MERGE", 1) == 1 }
    /// Threads a merge splits its searches and prunes across (`FALKORDB_VECTOR_MERGE_THREADS`).
    #[must_use]
    pub fn threads() -> usize { or_env(&THREADS_SET, "FALKORDB_VECTOR_MERGE_THREADS", 1).max(1) as usize }
    /// Trigger: frozen graphs (`FALKORDB_VECTOR_MERGE_K`, default 2).
    #[must_use]
    pub fn k() -> usize { or_env(&K_SET, "FALKORDB_VECTOR_MERGE_K", 2).max(1) as usize }
    /// Trigger: tombstones in frozen graphs over this per mille of main (default 50 = 5%).
    #[must_use]
    pub fn tomb_permille() -> u64 { or_env(&TOMB_SET, "FALKORDB_VECTOR_MERGE_TOMB_PERMILLE", 50) }
    /// A merge sleeps this long between its read and its publish (spike, for the history check).
    #[must_use]
    pub fn delay_ms() -> u64 { env_u64("FALKORDB_VECTOR_MERGE_DELAY_MS", 0) }
}

/// SPIKE C1: CREATE VECTOR INDEX on #4133's path. CREATE publishes the index with an empty main,
/// `building`; a job on the builder pool builds main from a published version's nodes and
/// publishes it as a merge does (identity check, the writer rebases). Switches and counters.
pub mod c1 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    fn env_u64(name: &str, default: u64) -> u64 {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }
    /// 1 = the old path: CREATE builds main inside its own write, under the write lock and the
    /// GIL (env `FALKORDB_VECTOR_SYNC_BUILD`, `GRAPH.DEBUG VBUILD SYNC n`). `u64::MAX` = unset.
    pub static SYNC_SET: AtomicU64 = AtomicU64::new(u64::MAX);
    /// 1 = the build uses the merge's batched rounds even on 1 thread (`GRAPH.DEBUG VBUILD BATCHED
    /// n`). Otherwise 1 thread inserts one node at a time, as the synchronous build does.
    pub static BATCHED_SET: AtomicU64 = AtomicU64::new(u64::MAX);
    /// Milliseconds the build sleeps before it publishes (`GRAPH.DEBUG VBUILD DELAY n`), so a test
    /// can write while it runs.
    pub static DELAY_SET: AtomicU64 = AtomicU64::new(0);
    #[must_use]
    pub fn sync() -> bool {
        let v = SYNC_SET.load(Relaxed);
        (if v == u64::MAX { env_u64("FALKORDB_VECTOR_SYNC_BUILD", 0) } else { v }) == 1
    }
    #[must_use]
    pub fn batched() -> bool {
        let v = BATCHED_SET.load(Relaxed);
        (if v == u64::MAX { env_u64("FALKORDB_VECTOR_BUILD_BATCHED", 0) } else { v }) == 1
    }
    pub const STARTED: usize = 0;
    pub const PUBLISHED: usize = 1;
    pub const DISCARDED: usize = 2;
    pub const GONE: usize = 3;
    pub const NODES: usize = 4;
    pub const NS_BUILD: usize = 5;
    pub const NS_LAST: usize = 6;
    pub const THREADS_LAST: usize = 7;
    pub const NS_GIL: usize = 8;
    pub const REBASES: usize = 9;
    pub const UNDER_CONSTRUCTION: usize = 10;
    pub const DEFERRED_DDL: usize = 11;
    pub const SYNC_BUILDS: usize = 12;
    pub const NS_SYNC: usize = 13;
    pub const CPU_LAST: usize = 14;
    const NAMES: [&str; 15] = [
        "b_started", "b_published", "b_discarded", "b_gone", "b_nodes", "ns_b_build", "ns_b_last",
        "b_threads_last", "ns_b_gil", "b_rebases", "b_under_construction", "b_deferred_ddl",
        "b_sync_builds", "ns_b_sync", "ns_b_cpu_last",
    ];
    pub static C: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    pub fn set(i: usize, v: u64) { C[i].store(v, Relaxed); }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
}

/// SPIKE U1: an insert that hits an id with a record in W (update or reused id).
/// `FALKORDB_VECTOR_WREWRITE` = `overwrite` (default, today: overwrite the record, keep orphans,
/// ghost per `GHOST`) | `eager`: delete x from W completely first (every W list that links to x
/// drops it and is repaired by C3f's rule for one deleted node; x's record goes), then a fresh
/// insert; no ghost, no orphan patch. `FALKORDB_VECTOR_U1_VERIFY=1` checks the in-link sources
/// found against a full scan of W (always on in tests). `FALKORDB_VECTOR_U1_BUG` = 1 skips the
/// repair (x is dropped from its in-linkers' lists, nothing added, no guard), 2 skips the full-scan
/// fallback (trusts x's own out-neighbours).
pub mod u1 {
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
    pub static MODE: AtomicU8 = AtomicU8::new(255);
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    pub static VERIFY: AtomicU8 = AtomicU8::new(255);
    #[must_use]
    pub fn eager() -> bool {
        let m = MODE.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(std::env::var("FALKORDB_VECTOR_WREWRITE").is_ok_and(|v| v == "eager"));
        MODE.store(m, Relaxed);
        m == 1
    }
    #[must_use]
    pub fn bug() -> u8 {
        let m = BUG.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var("FALKORDB_VECTOR_U1_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        BUG.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn verify() -> bool {
        let m = VERIFY.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(cfg!(test) || std::env::var("FALKORDB_VECTOR_U1_VERIFY").is_ok_and(|v| v == "1"));
        VERIFY.store(m, Relaxed);
        m == 1
    }
    const NAMES: [&str; 21] = [
        "u1_rewrites", "u1_ns_unlink", "u1_dist_unlink", "u1_ns_rw_insert", "u1_dist_rw_insert",
        "u1_plain_inserts", "u1_ns_plain_insert", "u1_dist_plain_insert", "u1_shortcut_ok",
        "u1_scans", "u1_ns_scan", "u1_scan_recs", "u1_inlinks", "u1_inlinks_dead",
        "u1_verify_mismatch", "u1_orphans_left", "u1_entry_moves", "u1_lists_pruned",
        "u1_guard_added", "u1_indeg_zero", "u1_orphans_left_nosrc",
    ];
    pub static C: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
    pub const REWRITES: usize = 0;
    pub const NS_UNLINK: usize = 1;
    pub const DIST_UNLINK: usize = 2;
    pub const NS_RW_INSERT: usize = 3;
    pub const DIST_RW_INSERT: usize = 4;
    pub const PLAIN: usize = 5;
    pub const NS_PLAIN: usize = 6;
    pub const DIST_PLAIN: usize = 7;
    pub const SHORTCUT_OK: usize = 8;
    pub const SCANS: usize = 9;
    pub const NS_SCAN: usize = 10;
    pub const SCAN_RECS: usize = 11;
    pub const INLINKS: usize = 12;
    pub const INLINKS_DEAD: usize = 13;
    pub const VERIFY_MISMATCH: usize = 14;
    pub const ORPHANS_LEFT: usize = 15;
    pub const ENTRY_MOVES: usize = 16;
    pub const LISTS_PRUNED: usize = 17;
    pub const GUARD_ADDED: usize = 18;
    /// Rewrites where x had no in-link in W at all.
    pub const INDEG_ZERO: usize = 19;
    /// Of `ORPHANS_LEFT`: those from rewrites where x had no in-link (no list to repair).
    pub const ORPHANS_LEFT_NOSRC: usize = 20;
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn reset() { for c in &C { c.store(0, Relaxed); } }
}

/// SPIKE W5: a smaller build list for W.
///
/// SPIKE MR: `FALKORDB_VECTOR_MERGE_ROUND_FRAC` caps each of the merge's insert rounds at that
/// share of main' as it grows (ParlayANN's prefix doubling, as [`build_main`] caps the build's);
/// unset or 0 = as built (rounds no larger than main'). The measurement test sets `OVERRIDE`
/// per arm (f64 bits; `u64::MAX` = none).
pub mod mr {
    use std::sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    };
    static ENV: OnceLock<f64> = OnceLock::new();
    pub static OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);
    #[must_use]
    pub fn frac() -> f64 {
        let o = OVERRIDE.load(Relaxed);
        if o != u64::MAX {
            return f64::from_bits(o);
        }
        *ENV.get_or_init(|| {
            std::env::var("FALKORDB_VECTOR_MERGE_ROUND_FRAC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
        })
    }
}

/// `FALKORDB_VECTOR_W_LBUILD` sets L_build for inserts into W (and so for the frozen graphs,
/// which are W frozen); unset or 0 = main's, max(efC/2, R). Main, the merge and the CREATE INDEX
/// build keep main's. `GRAPH.DEBUG VSTATS` shows the L_build last given to a new W, to main, and
/// used by the last merge.
pub mod w5 {
    use std::sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    };
    static ENV: OnceLock<usize> = OnceLock::new();
    pub const W_LBUILD: usize = 0;
    pub const MAIN_LBUILD: usize = 1;
    pub const M_LBUILD: usize = 2;
    const NAMES: [&str; 3] = ["w5_w_lbuild", "w5_main_lbuild", "w5_m_lbuild"];
    pub static C: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub fn set(i: usize, v: usize) { C[i].store(v as u64, Relaxed); }
    /// The env override, 0 = none.
    #[must_use]
    pub fn w_lbuild() -> usize {
        *ENV.get_or_init(|| {
            std::env::var("FALKORDB_VECTOR_W_LBUILD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
        })
    }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
}

/// SPIKE MW: merge every W. `FALKORDB_VECTOR_FREEZE_TOMBS=1`: W freezes at F entries counting
/// its tombstones (and dead records) too, so a W holding only deletes freezes and is merged.
/// Counters for the run: the latest state of the index's version (set at each writer apply, rebase
/// and merge publish), the writers' CPU (`GRAPH.QUERY` closures, thread CPU), and one JSON row per
/// merge (`GRAPH.DEBUG VMWLOG [CLEAR]`).
pub mod mw {
    use std::sync::{
        Mutex,
        atomic::{AtomicU64, AtomicU8, Ordering::Relaxed},
    };
    pub static TOMBS: AtomicU8 = AtomicU8::new(255);
    #[must_use]
    pub fn tombs() -> bool {
        let m = TOMBS.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(std::env::var("FALKORDB_VECTOR_FREEZE_TOMBS").is_ok_and(|v| v == "1"));
        TOMBS.store(m, Relaxed);
        m == 1
    }
    pub const W_LIVE: usize = 0;
    pub const W_DEAD: usize = 1;
    pub const FROZEN: usize = 2;
    pub const FROZEN_RECS: usize = 3;
    pub const FROZEN_TOMBS: usize = 4;
    pub const MAIN_LIVE: usize = 5;
    pub const WRITE_CPU: usize = 6;
    pub const WRITES: usize = 7;
    pub const STATE_SETS: usize = 8;
    /// SPIKE PL8: a write's apply in design B (per commit): thread CPU, entries it put in W
    /// (inserts, tombstones), the graphs its commit published, and F's fold (CPU, vectors).
    pub const APPLY_CPU: usize = 9;
    pub const APPLY_ENTRIES: usize = 10;
    pub const APPLY_GRAPHS: usize = 11;
    pub const F_FOLD_CPU: usize = 12;
    pub const F_FOLD_VECS: usize = 13;
    pub const APPLY_GRAPHS_MAX: usize = 14;
    const NAMES: [&str; 15] = [
        "mw_w_live", "mw_w_dead", "mw_frozen", "mw_frozen_recs", "mw_frozen_tombs", "mw_main_live",
        "mw_ns_write_cpu", "mw_writes", "mw_state_sets", "mw_ns_apply_cpu", "mw_apply_entries",
        "mw_apply_graphs", "mw_ns_f_fold_cpu", "mw_f_fold_vecs", "mw_apply_graphs_max",
    ];
    pub static C: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
    pub static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
    pub fn set_state(s: &super::VectorSet) {
        C[W_LIVE].store(s.w.live(), Relaxed);
        C[W_DEAD].store(s.w.dead_count(), Relaxed);
        C[FROZEN].store(s.frozen.len() as u64, Relaxed);
        C[FROZEN_RECS].store(s.frozen.iter().map(|g| g.slots() as u64).sum(), Relaxed);
        C[FROZEN_TOMBS].store(s.frozen.iter().map(|g| g.dead_count()).sum(), Relaxed);
        C[MAIN_LIVE].store(s.main.live(), Relaxed);
        C[STATE_SETS].fetch_add(1, Relaxed);
        if super::fc::on() {
            let (g, v) = (s.unfolded() as u64, s.unfolded_vecs());
            super::fc::set(super::fc::UNFOLDED, g);
            super::fc::set(super::fc::UNFOLDED_VECS, v);
            super::fc::max(super::fc::UNFOLDED_MAX, g);
            super::fc::max(super::fc::UNFOLDED_VECS_MAX, v);
        }
    }
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    /// This thread's CPU time, ns.
    #[must_use]
    pub fn thread_cpu_ns() -> u64 {
        super::thread_cpu_ns()
    }
    /// Adds the thread CPU of its scope to `WRITE_CPU` when dropped, if `on`.
    pub struct WriteCpu {
        on: bool,
        c0: u64,
    }
    impl WriteCpu {
        #[must_use]
        pub fn start(on: bool) -> Self {
            Self { on, c0: if on { thread_cpu_ns() } else { 0 } }
        }
    }
    impl Drop for WriteCpu {
        fn drop(&mut self) {
            if self.on {
                add(WRITE_CPU, thread_cpu_ns().saturating_sub(self.c0));
                add(WRITES, 1);
            }
        }
    }
}

/// SPIKE ST: the stall trace. With `FALKORDB_ST=1`:
/// - every drop of a native vector graph (`VectorIndex`: main, P, a sealed or frozen graph, W)
///   whose records are its own and large, or that took over 1 ms, logs a `stdrop` row: the thread
///   and its role, the time, the thread CPU, the size;
/// - each queued write logs its phases in its `wq` row (`write_row_extra`);
/// - a watchdog runs `/usr/bin/sample` on the server when a small write has run longer than
///   `FALKORDB_ST_SAMPLE_MS` outside its planned pre-commit wait (`FALKORDB_ST_DIR`, at most
///   `FALKORDB_ST_SAMPLE_MAX`).
///
/// The switch `FALKORDB_ST_ASYNC_DROP=1` hands every drop of a vector graph whose records are its
/// own and large to one background thread (`stdrop`).
pub mod st {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock, mpsc};

    static ON: AtomicU8 = AtomicU8::new(255);
    static ASYNC: AtomicU8 = AtomicU8::new(255);
    fn flag(
        cell: &AtomicU8,
        var: &str,
    ) -> bool {
        let m = cell.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(std::env::var(var).is_ok_and(|v| v == "1"));
        cell.store(m, Relaxed);
        m == 1
    }
    #[must_use]
    pub fn on() -> bool {
        flag(&ON, "FALKORDB_ST")
    }
    #[must_use]
    pub fn async_drop() -> bool {
        flag(&ASYNC, "FALKORDB_ST_ASYNC_DROP")
    }
    #[must_use]
    pub fn thread_cpu_ns() -> u64 {
        super::thread_cpu_ns()
    }
    #[must_use]
    pub fn unix_ns() -> u64 {
        super::w4::unix_ns()
    }

    pub const P_GIL: usize = 0;
    pub const P_HOLD: usize = 1;
    pub const P_REBASE: usize = 2;
    pub const P_PREPARE: usize = 3;
    pub const P_PUBLISH: usize = 4;
    pub const P_MERGES: usize = 5;
    pub const P_COMMIT: usize = 6;
    pub const P_REPL: usize = 7;
    pub const P_FIN_IN: usize = 8;
    pub const P_FIN_OUT: usize = 9;
    pub const P_DROP_NS: usize = 10;
    pub const P_DROP_N: usize = 11;
    pub const P_STALE: usize = 12;
    pub const P_BEGIN: usize = 13;
    pub const NPH: usize = 14;
    const PH_NAMES: [&str; NPH] = [
        "gil_ns", "hold_ns", "rebase_ns", "prepare_ns", "mvpub_ns", "mstart_ns", "commit_ns",
        "repl_ns", "fin_in", "fin_out", "drop_ns", "drop_n", "stale", "begin_ns",
    ];

    thread_local! {
        static ROLE: Cell<&'static str> = const { Cell::new("") };
        static PH: [Cell<u64>; NPH] = const { [const { Cell::new(0) }; NPH] };
        static ARMED: Cell<bool> = const { Cell::new(false) };
    }
    pub fn ph_reset() {
        PH.with(|p| {
            for c in p {
                c.set(0);
            }
        });
    }
    pub fn ph_add(
        i: usize,
        v: u64,
    ) {
        PH.with(|p| p[i].set(p[i].get() + v));
    }
    pub fn ph_set(
        i: usize,
        v: u64,
    ) {
        PH.with(|p| p[i].set(v));
    }
    #[must_use]
    pub fn ph(i: usize) -> u64 {
        PH.with(|p| p[i].get())
    }
    /// Time a scope into phase `i` of this thread's write.
    pub struct PhT(usize, std::time::Instant);
    #[must_use]
    pub fn time(i: usize) -> PhT {
        PhT(i, std::time::Instant::now())
    }
    impl Drop for PhT {
        #[allow(clippy::cast_possible_truncation, reason = "spike")]
        fn drop(&mut self) {
            ph_add(self.0, self.1.elapsed().as_nanos() as u64);
        }
    }

    /// The thread's role until the guard drops.
    pub struct Role(&'static str);
    #[must_use]
    pub fn role(r: &'static str) -> Role {
        qos();
        Role(ROLE.with(|c| c.replace(r)))
    }

    static QOS: AtomicU8 = AtomicU8::new(255);
    thread_local! {
        static QOS_SET: Cell<bool> = const { Cell::new(false) };
    }
    /// The switch `FALKORDB_ST_QOS=1`: the first time a thread takes a role (writer, reader,
    /// merger, folder), it asks macOS for the user-interactive QoS class (no root needed), so the
    /// scheduler runs it ahead of default, utility and background work.
    fn qos() {
        if !flag(&QOS, "FALKORDB_ST_QOS") || QOS_SET.with(Cell::get) {
            return;
        }
        QOS_SET.with(|c| c.set(true));
        #[cfg(target_os = "macos")]
        unsafe {
            unsafe extern "C" {
                fn pthread_set_qos_class_self_np(qos: u32, rel: libc::c_int) -> libc::c_int;
            }
            // QOS_CLASS_USER_INTERACTIVE
            pthread_set_qos_class_self_np(0x21, 0);
        }
    }
    impl Drop for Role {
        fn drop(&mut self) {
            ROLE.with(|c| c.set(self.0));
        }
    }
    #[must_use]
    pub fn tid() -> u64 {
        #[allow(unused_mut)]
        let mut t = 0u64;
        #[cfg(target_os = "macos")]
        unsafe {
            libc::pthread_threadid_np(libc::pthread_self(), &raw mut t);
        }
        t
    }
    fn who() -> String {
        let r = ROLE.with(Cell::get);
        let cur = std::thread::current();
        format!(
            "\"role\":\"{}\",\"thread\":\"{}\",\"tid\":{}",
            if r.is_empty() { "?" } else { r },
            cur.name().unwrap_or(""),
            tid()
        )
    }

    /// Process-wide (minor faults, major faults, voluntary, involuntary context switches).
    #[must_use]
    pub fn rusage() -> [i64; 4] {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut ru) };
        [ru.ru_minflt, ru.ru_majflt, ru.ru_nvcsw, ru.ru_nivcsw]
    }

    /// The extra fields of a write's `wq` row: its phases, its thread CPU, and the process's
    /// faults and context switches over it.
    #[must_use]
    pub fn write_row_extra(
        t_start: u64,
        cpu0: u64,
        ru0: [i64; 4],
    ) -> String {
        let cpu = thread_cpu_ns().saturating_sub(cpu0);
        let ru = rusage();
        let mut s = format!(
            ",\"t_start\":{t_start},\"tid\":{},\"cpu_ns\":{cpu},\"minflt\":{},\"majflt\":{},\"nvcsw\":{},\"nivcsw\":{}",
            tid(),
            ru[0] - ru0[0],
            ru[1] - ru0[1],
            ru[2] - ru0[2],
            ru[3] - ru0[3]
        );
        PH.with(|p| {
            for (n, c) in PH_NAMES.iter().zip(p) {
                s.push_str(&format!(",\"{n}\":{}", c.get()));
            }
        });
        s
    }

    /// One drop of a vector graph, timed by the caller.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation, reason = "spike")]
    pub fn log_drop(
        what: &str,
        t0: std::time::Instant,
        c0: u64,
        slots: usize,
        live: u64,
        span: u32,
        own: bool,
    ) {
        let ns = t0.elapsed().as_nanos() as u64;
        let cpu = thread_cpu_ns().saturating_sub(c0);
        ph_add(P_DROP_NS, ns);
        ph_add(P_DROP_N, 1);
        if ns < 1_000_000 && !(own && slots >= 10_000) {
            return;
        }
        super::fc::LOG.lock().unwrap().push(format!(
            "{{\"kind\":\"stdrop\",\"what\":\"{what}\",{},\"t_end\":{},\"ns\":{ns},\"cpu_ns\":{cpu},\"slots\":{slots},\"live\":{live},\"span\":{span},\"own\":{}}}",
            who(),
            unix_ns(),
            u8::from(own)
        ));
    }

    pub type Parts = Box<dyn std::any::Any + Send>;
    static TX: OnceLock<Mutex<mpsc::Sender<(Parts, usize, u64, u32)>>> = OnceLock::new();
    /// Hand a graph's parts to the background dropper.
    pub fn defer(
        parts: Parts,
        slots: usize,
        live: u64,
        span: u32,
    ) {
        let tx = TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<(Parts, usize, u64, u32)>();
            std::thread::Builder::new()
                .name("stdrop".into())
                .spawn(move || {
                    let _r = role("bgdrop");
                    while let Ok((p, slots, live, span)) = rx.recv() {
                        let t0 = std::time::Instant::now();
                        let c0 = thread_cpu_ns();
                        drop(p);
                        log_drop("vindex_bg", t0, c0, slots, live, span, true);
                    }
                })
                .expect("the st drop thread");
            Mutex::new(tx)
        });
        let _ = tx.lock().unwrap().send((parts, slots, live, span));
    }

    // ---- the watchdog sampler ----
    /// One slot per writer thread (a graph's writes run on one thread at a time, but two graphs'
    /// writers run at once), so one writer's disarm does not hide another's stall.
    const NSLOT: usize = 32;
    static RUN_SINCE: [AtomicU64; NSLOT] = [const { AtomicU64::new(0) }; NSLOT];
    static SAMPLED: [AtomicU64; NSLOT] = [const { AtomicU64::new(0) }; NSLOT];
    static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);
    static N_SAMPLES: AtomicU64 = AtomicU64::new(0);
    static WATCH: OnceLock<()> = OnceLock::new();
    thread_local! {
        static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
    }
    #[allow(clippy::cast_possible_truncation, reason = "spike")]
    fn slot() -> usize {
        SLOT.with(|s| {
            if s.get() == usize::MAX {
                s.set(NEXT_SLOT.fetch_add(1, Relaxed) as usize % NSLOT);
            }
            s.get()
        })
    }
    /// A small write starts its run (`since`, unix ns).
    pub fn arm(since: u64) {
        start_watchdog();
        ARMED.with(|a| a.set(true));
        RUN_SINCE[slot()].store(since, Relaxed);
    }
    pub fn disarm() {
        ARMED.with(|a| a.set(false));
        RUN_SINCE[slot()].store(0, Relaxed);
    }
    /// The planned wait starts: the watchdog does not count it.
    pub fn pause() {
        if ARMED.with(Cell::get) {
            RUN_SINCE[slot()].store(0, Relaxed);
        }
    }
    pub fn resume() {
        if ARMED.with(Cell::get) {
            RUN_SINCE[slot()].store(unix_ns(), Relaxed);
        }
    }
    /// Every thread of this process: (thread id, Mach run state, user + system CPU in µs). States:
    /// 1 running or runnable, 3 waiting (blocked), 4 uninterruptible (in the kernel), 2 stopped.
    #[cfg(target_os = "macos")]
    #[allow(deprecated, clippy::cast_sign_loss, clippy::cast_possible_truncation, reason = "spike")]
    fn thread_states() -> Vec<(u64, i32, u64)> {
        unsafe extern "C" {
            fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::c_int;
        }
        let mut out = Vec::new();
        unsafe {
            let task = libc::mach_task_self();
            let mut list: libc::thread_act_array_t = std::ptr::null_mut();
            let mut n: libc::mach_msg_type_number_t = 0;
            if libc::task_threads(task, &raw mut list, &raw mut n) != 0 {
                return out;
            }
            for i in 0..n as usize {
                let th = *list.add(i);
                let mut bi: libc::thread_basic_info = std::mem::zeroed();
                let mut c1 = libc::THREAD_BASIC_INFO_COUNT;
                let mut ii: libc::thread_identifier_info = std::mem::zeroed();
                let mut c2 = libc::THREAD_IDENTIFIER_INFO_COUNT;
                if libc::thread_info(th, libc::THREAD_BASIC_INFO as u32, (&raw mut bi).cast(), &raw mut c1) == 0
                    && libc::thread_info(th, libc::THREAD_IDENTIFIER_INFO as u32, (&raw mut ii).cast(), &raw mut c2) == 0
                {
                    let us = (bi.user_time.seconds + bi.system_time.seconds) as u64 * 1_000_000
                        + (bi.user_time.microseconds + bi.system_time.microseconds) as u64;
                    out.push((ii.thread_id, bi.run_state, us));
                }
                mach_port_deallocate(task, th);
            }
            libc::vm_deallocate(
                task,
                list as libc::vm_address_t,
                (n as usize * std::mem::size_of::<libc::thread_act_t>()) as libc::vm_size_t,
            );
        }
        out
    }
    #[cfg(not(target_os = "macos"))]
    fn thread_states() -> Vec<(u64, i32, u64)> {
        Vec::new()
    }

    fn start_watchdog() {
        WATCH.get_or_init(|| {
            let ms: u64 = std::env::var("FALKORDB_ST_SAMPLE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if ms == 0 {
                return;
            }
            let max: u64 = std::env::var("FALKORDB_ST_SAMPLE_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            let dir = std::env::var("FALKORDB_ST_DIR").unwrap_or_else(|_| "/tmp".into());
            // The thread-state probe: while a small write has run this long, every thread's Mach
            // run state and CPU every tick (`ststate` rows; 0 = off), at most `STATES_MAX` rows.
            let states_ms: u64 = std::env::var("FALKORDB_ST_STATES_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            std::thread::Builder::new()
                .name("stwatch".into())
                .spawn(move || {
                    let pid = std::process::id().to_string();
                    let me = tid();
                    let mut state_rows = 0u32;
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        let now = unix_ns();
                        if states_ms > 0 && state_rows < 6000 {
                            let long = (0..NSLOT).map(|i| RUN_SINCE[i].load(Relaxed)).filter(|&s| {
                                s != 0 && now.saturating_sub(s) >= states_ms * 1_000_000
                            }).min();
                            if let Some(s) = long {
                                let ts = thread_states();
                                let mut row = format!(
                                    "{{\"kind\":\"ststate\",\"t\":{},\"since\":{s},\"me\":{me},\"th\":[",
                                    unix_ns()
                                );
                                for (k, (t, st, us)) in ts.iter().enumerate() {
                                    if k > 0 {
                                        row.push(',');
                                    }
                                    row.push_str(&format!("[{t},{st},{us}]"));
                                }
                                row.push_str("]}");
                                super::fc::LOG.lock().unwrap().push(row);
                                state_rows += 1;
                            }
                        }
                        let Some((i, s)) = (0..NSLOT)
                            .map(|i| (i, RUN_SINCE[i].load(Relaxed)))
                            .find(|&(i, s)| {
                                s != 0
                                    && SAMPLED[i].load(Relaxed) != s
                                    && now.saturating_sub(s) >= ms * 1_000_000
                            })
                        else {
                            continue;
                        };
                        SAMPLED[i].store(s, Relaxed);
                        let n = N_SAMPLES.fetch_add(1, Relaxed);
                        super::fc::LOG.lock().unwrap().push(format!(
                            "{{\"kind\":\"stsample\",\"slot\":{i},\"since\":{s},\"t_trigger\":{now},\"n\":{n},\"sampled\":{}}}",
                            u8::from(n < max)
                        ));
                        if n >= max {
                            continue;
                        }
                        let file = format!("{dir}/stall_{s}.txt");
                        if let Ok(mut child) = std::process::Command::new("/usr/bin/sample")
                            .args([pid.as_str(), "1", "1", "-mayDie", "-file", file.as_str()])
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .spawn()
                        {
                            std::thread::spawn(move || child.wait());
                        }
                    }
                })
                .expect("the st watchdog");
        });
    }
}

/// SPIKE MF: folding in the server path. While a merge into main runs, the frozen graphs it did
/// not take are folded, one at a time on the builder's pool, into one pending graph P (FC1's
/// fold: a copy of the oldest, then the next graph's tombstones and live records through W's own
/// insert), and P is published after each graph folded. A frozen-list entry stands for `span`
/// frozen graphs (1, or P's count), so the merge and the writer's rebase count graphs by span.
/// The cap (`FALKORDB_VECTOR_FOLD_CAP` = N, 0 = none): when W is full and N graphs wait unfolded
/// behind the running merge, W does not freeze, and the next write waits, holding no lock, until
/// a fold publishes ([`VectorSet::capped`]; the wait is in the query session's escalation).
pub mod fc {
    use std::sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, AtomicU8, Ordering::Relaxed},
    };
    pub static ON: AtomicU8 = AtomicU8::new(255);
    pub static CAP: AtomicU64 = AtomicU64::new(u64::MAX);
    #[must_use]
    pub fn on() -> bool {
        let m = ON.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(std::env::var("FALKORDB_VECTOR_FOLD").is_ok_and(|v| v == "1"));
        ON.store(m, Relaxed);
        m == 1
    }
    /// The cap N (0: none). Only with folding on.
    #[must_use]
    pub fn cap() -> u64 {
        if !on() {
            return 0;
        }
        let m = CAP.load(Relaxed);
        if m != u64::MAX {
            return m;
        }
        let m = std::env::var("FALKORDB_VECTOR_FOLD_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        CAP.store(m, Relaxed);
        m
    }
    pub const STARTED: usize = 0;
    pub const PUBLISHED: usize = 1;
    pub const DISCARDED: usize = 2;
    pub const VECTORS: usize = 3;
    pub const NS_CPU: usize = 4;
    pub const NS_WALL: usize = 5;
    pub const CAP_SKIPS: usize = 6;
    pub const WAITS: usize = 7;
    pub const NS_WAIT: usize = 8;
    pub const NS_WAIT_MAX: usize = 9;
    pub const W_MAX: usize = 10;
    pub const P_MAX: usize = 11;
    pub const UNFOLDED: usize = 12;
    pub const P_LIVE: usize = 13;
    pub const DIST: usize = 14;
    pub const NS_PUB_GIL: usize = 15;
    pub const MERGE_REPICKS: usize = 16;
    pub const JOBS: usize = 17;
    /// SPIKE WC: entries (live + dead) in the graphs waiting to be folded (gauge), the maxima of
    /// both waiting counts, the most graphs one read searched, and the graphs a fold step took.
    pub const UNFOLDED_VECS: usize = 18;
    pub const UNFOLDED_MAX: usize = 19;
    pub const UNFOLDED_VECS_MAX: usize = 20;
    pub const Q_GRAPHS_MAX: usize = 21;
    pub const INPUTS: usize = 22;
    const NAMES: [&str; 23] = [
        "fc_started", "fc_published", "fc_discarded", "fc_vectors", "fc_ns_cpu", "fc_ns_wall",
        "fc_cap_skips", "fc_waits", "fc_ns_wait", "fc_ns_wait_max", "fc_w_max", "fc_p_max",
        "fc_unfolded", "fc_p_live", "fc_dist", "fc_ns_pub_gil", "fc_merge_repicks", "fc_jobs",
        "fc_unfolded_vecs", "fc_unfolded_max", "fc_unfolded_vecs_max", "fc_q_graphs_max",
        "fc_inputs",
    ];
    pub static C: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    pub fn max(i: usize, v: u64) { C[i].fetch_max(v, Relaxed); }
    pub fn set(i: usize, v: u64) { C[i].store(v, Relaxed); }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn reset() {
        for c in &C { c.store(0, Relaxed); }
        LOG.lock().unwrap().clear();
    }
    /// Planted bug (env `FALKORDB_VECTOR_FOLD_BUG`, default 0): 1 = the fold skips `next`'s
    /// tombstones; 2 = a fold's publish does not count itself (writers do not rebase over it);
    /// 3 = the fold keeps the oldest record of an id (no newest-wins).
    #[must_use]
    pub fn bug() -> u8 {
        std::env::var("FALKORDB_VECTOR_FOLD_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    }
    /// One-shot: the next write's apply freezes a non-empty W whatever its size, unless capped
    /// (then the flag stays for the write after). `GRAPH.DEBUG VFOLDLOG FREEZE`: the driver ends
    /// a phase with it, since with the cap the last freeze need not fall on the last batch.
    pub static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// One JSON row per fold step and per writer wait: `GRAPH.DEBUG VFOLDLOG [CLEAR]`.
    pub static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static GEN: Mutex<u64> = Mutex::new(0);
    static CV: Condvar = Condvar::new();
    /// A fold or a merge published: wake the waiting writers.
    pub fn notify() {
        *GEN.lock().unwrap() += 1;
        CV.notify_all();
    }
    /// Wait until `still` is false, re-checking at each publish (and every 5 ms). Returns the ns
    /// waited, 0 when it was already false.
    pub fn wait_while(mut still: impl FnMut() -> bool) -> u64 {
        if !still() {
            return 0;
        }
        let t = std::time::Instant::now();
        let mut g = GEN.lock().unwrap();
        while still() {
            g = CV.wait_timeout(g, std::time::Duration::from_millis(5)).unwrap().0;
        }
        drop(g);
        t.elapsed().as_nanos() as u64
    }
    /// SPIKE PL6: wait until `deadline`, or until `done` (re-checked at each publish and every
    /// 5 ms). Returns (ns waited, whether `done` ended it early).
    pub fn wait_until(
        deadline: std::time::Instant,
        mut done: impl FnMut() -> bool,
    ) -> (u64, bool) {
        let t = std::time::Instant::now();
        // SPIKE PL6 (added after the first five arms): `FALKORDB_VECTOR_PACE_SPIN=1` spins
        // instead of sleeping, to see whether a write that slept runs slower after it.
        if super::pl6::spin() {
            let mut early = false;
            let mut checked = t;
            loop {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                if now.duration_since(checked) >= std::time::Duration::from_micros(500) {
                    checked = now;
                    if done() {
                        early = true;
                        break;
                    }
                }
                std::hint::spin_loop();
            }
            return (t.elapsed().as_nanos() as u64, early);
        }
        let mut g = GEN.lock().unwrap();
        let mut early = false;
        loop {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            if done() {
                early = true;
                break;
            }
            let left = (deadline - now).min(std::time::Duration::from_millis(5));
            g = CV.wait_timeout(g, left).unwrap().0;
        }
        drop(g);
        (t.elapsed().as_nanos() as u64, early)
    }
}

/// SPIKE PL6 (#4030): the writer cap's switches, for mode 5.
/// - `FALKORDB_VECTOR_NOCAP=1`: no writer waits at all (no graph or vector cap, no pacing).
/// - `FALKORDB_VECTOR_PACE=1`: pace the writer. Above the soft limit S (half the vector cap:
///   max(5% of main, 32,768) entries not in main), a write waits until `t_next`, and the write
///   of n vectors moves `t_next` to max(release, `t_next`) + n / r, r being the merger's rate
///   (vectors merged per second of merge wall time, over the last `K` published merges; no pacing
///   before the first). Above 3/4 of the vector cap, r / 2. Below S no wait, and `t_next` resets.
///   A write's n is known only after it runs, so it is charged at the next write's wait (one
///   writer: the same schedule). The hard cap stays behind it as the backstop.
/// - Planted bug 20 (`FALKORDB_VECTOR_PACE_BUG=20`): a paced write waits until the backlog falls
///   to S (the hard stop again).
/// SPIKE PL8 (#4030): fewer graphs from a big write (design B, per commit). Both off by default.
/// - G, `FALKORDB_VECTOR_W_MAX=n`: a write's W keeps growing past F, up to min(n, `P_MAX`)
///   entries, before it freezes. A write of F entries or fewer is unchanged (it freezes at its
///   commit). A 100,000-vector write publishes 2 graphs of 50,000.
/// - F, `FALKORDB_VECTOR_W_FOLD=1`: W still freezes at F, but the writing thread folds each
///   frozen graph at once into one private graph of its own (the first frozen graph is its start,
///   as the folder's copy of its base; the next ones go in with W's insert, tombstones first, the
///   newest record per id winning, as [`super::fold_into`] does), capped at `P_MAX`: a graph that
///   would take it past `P_MAX` publishes it and starts the next. The commit publishes those
///   graphs. A published graph of more than one frozen graph keeps its in-degrees (like a
///   fold's P), so the folder can take it as a base.
///
/// Planted bugs (`FALKORDB_VECTOR_PL8_BUG`): 23 = F drops the last frozen graph (the commit's
/// remainder is neither folded nor published); 24 = F's fold carries the records but drops the
/// frozen graph's tombstones and dead records (an older record of a deleted id stays visible);
/// 25 = G ignores the cap (W grows to the whole write).
pub mod pl8 {
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    pub static W_MAX: AtomicU64 = AtomicU64::new(u64::MAX);
    pub static FOLD: AtomicU8 = AtomicU8::new(255);
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    /// G's W limit (0 = off).
    #[must_use]
    pub fn w_max() -> u64 {
        let m = W_MAX.load(Relaxed);
        if m != u64::MAX {
            return m;
        }
        let m = std::env::var("FALKORDB_VECTOR_W_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        W_MAX.store(m, Relaxed);
        m
    }
    fn flag(
        cell: &AtomicU8,
        name: &str,
    ) -> u8 {
        let m = cell.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        cell.store(m, Relaxed);
        m
    }
    /// F on.
    #[must_use]
    pub fn fold() -> bool { flag(&FOLD, "FALKORDB_VECTOR_W_FOLD") == 1 }
    #[must_use]
    pub fn bug() -> u8 { flag(&BUG, "FALKORDB_VECTOR_PL8_BUG") }
}

pub mod pl6 {
    use std::collections::VecDeque;
    use std::sync::{
        Mutex,
        atomic::{AtomicU64, AtomicU8, Ordering::Relaxed},
    };
    use std::time::{Duration, Instant};
    pub static NOCAP: AtomicU8 = AtomicU8::new(255);
    pub static PACE: AtomicU8 = AtomicU8::new(255);
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    fn flag(
        cell: &AtomicU8,
        name: &str,
    ) -> u8 {
        let m = cell.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        cell.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn nocap() -> bool { flag(&NOCAP, "FALKORDB_VECTOR_NOCAP") == 1 }
    #[must_use]
    pub fn pace() -> bool { flag(&PACE, "FALKORDB_VECTOR_PACE") == 1 }
    #[must_use]
    pub fn bug() -> u8 { flag(&BUG, "FALKORDB_VECTOR_PACE_BUG") }
    pub static SPIN: AtomicU8 = AtomicU8::new(255);
    #[must_use]
    pub fn spin() -> bool { flag(&SPIN, "FALKORDB_VECTOR_PACE_SPIN") == 1 }
    /// SPIKE PL7: `FALKORDB_VECTOR_PACE_MAXWAIT_MS` (unset or 0 = off), the most one write waits.
    /// With it set:
    /// - a paced wait is cut at W_max and its remainder stays in `t_next` (later writes pay it,
    ///   each at most W_max);
    /// - the first paced write after a reset is charged min(n, backlog - S) / r, not nothing, so
    ///   a big write that crosses S still leaves its debt;
    /// - more than the graph cap forces r / 2 like above 3/4 of the vector cap;
    /// - the hard cap no longer stops the writer: when the pacer ran for the write (it has a rate
    ///   and the backlog is above S) the write goes on, paced at r / 2; otherwise it waits while
    ///   capped for at most W_max ([`cap_wait`]).
    ///
    /// Planted bugs: 21 = a cut wait's remainder is dropped (`t_next` = the release); 22 = the
    /// cap is not applied to the hard cap's wait (the writer stops until a publish, as before).
    pub static MAXWAIT_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    #[must_use]
    pub fn maxwait() -> Option<Duration> {
        let mut m = MAXWAIT_MS.load(Relaxed);
        if m == u64::MAX {
            m = std::env::var("FALKORDB_VECTOR_PACE_MAXWAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            MAXWAIT_MS.store(m, Relaxed);
        }
        (m > 0).then(|| Duration::from_millis(m))
    }
    /// SPIKE PL7: the hard cap's wait with `FALKORDB_VECTOR_PACE_MAXWAIT_MS` set: `None` with it
    /// off (the caller stops the writer as before) and with planted bug 22. `paced`: the pacer
    /// ran for this write, so the writer goes on: (0, false). Otherwise wait while `capped`, for
    /// at most W_max: (ns waited, whether W_max cut it).
    pub fn cap_wait(
        mut capped: impl FnMut() -> bool,
        paced: bool,
    ) -> Option<(u64, bool)> {
        let w = maxwait()?;
        if bug() == 22 {
            return None;
        }
        if paced {
            return Some((0, false));
        }
        let (ns, early) = super::fc::wait_until(Instant::now() + w, || !capped());
        Some((ns, !early))
    }
    /// Entries frozen by writers, in all.
    pub static WRITTEN: AtomicU64 = AtomicU64::new(0);
    pub fn written(n: u64) { WRITTEN.fetch_add(n, Relaxed); }
    pub const K: usize = 4;
    struct State {
        merges: VecDeque<(u64, u64)>,
        t_next: Option<Instant>,
        seen: u64,
    }
    static ST: Mutex<State> = Mutex::new(State { merges: VecDeque::new(), t_next: None, seen: 0 });
    /// A merge of `vectors` published after `wall_ns` of merge wall time.
    pub fn note_merge(
        vectors: u64,
        wall_ns: u64,
    ) {
        let mut st = ST.lock().unwrap();
        st.merges.push_back((vectors, wall_ns.max(1)));
        while st.merges.len() > K {
            st.merges.pop_front();
        }
    }
    fn rate_of(st: &State) -> Option<f64> {
        let (v, ns) = st.merges.iter().fold((0u64, 0u64), |a, m| (a.0 + m.0, a.1 + m.1));
        (v > 0).then(|| v as f64 / (ns as f64 / 1e9))
    }
    #[must_use]
    pub fn rate() -> Option<f64> { rate_of(&ST.lock().unwrap()) }
    pub fn reset() {
        let mut st = ST.lock().unwrap();
        st.merges.clear();
        st.t_next = None;
        st.seen = WRITTEN.load(Relaxed);
    }
    /// One paced wait.
    #[derive(Debug, Clone, Copy)]
    pub struct Paced {
        pub ns: u64,
        /// The vectors charged (the previous write's).
        pub n: u64,
        pub backlog: u64,
        pub soft: u64,
        pub cap: u64,
        /// The rate used (already halved above 3/4 of the cap).
        pub r: f64,
        pub half: bool,
        /// The backlog fell to S during the wait, which ended it.
        pub early: bool,
        /// SPIKE PL7: W_max cut the wait short.
        pub cut: bool,
        /// SPIKE PL7: the wait carried to later writes (`t_next` less the release), ns.
        pub debt_ns: u64,
        /// SPIKE PL7: the backlog was above the vector cap, or the graphs above the graph cap.
        pub over: bool,
    }
    /// The pacing decision for one write. `level` reads (entries not in main, the vector cap)
    /// from the published version. `None`: no pacing (no merge yet, or at most S not in main).
    pub fn pace_wait(level: impl FnMut() -> (u64, u64)) -> Option<Paced> {
        pace_wait_ext(level, false)
    }
    /// SPIKE PL7: [`pace_wait`]; `graphs_over`: more graphs than the graph cap (with
    /// `FALKORDB_VECTOR_PACE_MAXWAIT_MS` set it forces r / 2).
    pub fn pace_wait_ext(
        mut level: impl FnMut() -> (u64, u64),
        graphs_over: bool,
    ) -> Option<Paced> {
        let (backlog, cap) = level();
        let soft = cap / 2;
        let mut st = ST.lock().unwrap();
        let total = WRITTEN.load(Relaxed);
        let n = total.saturating_sub(st.seen);
        st.seen = total;
        let r = rate_of(&st)?;
        if backlog <= soft {
            st.t_next = None;
            return None;
        }
        let maxwait = maxwait();
        let over = backlog > cap || graphs_over;
        let half = backlog > cap / 4 * 3 || (maxwait.is_some() && graphs_over);
        let r = if half { r / 2.0 } else { r };
        let now = Instant::now();
        let target = match st.t_next {
            // SPIKE PL7: charge the part of the last write above S.
            None if maxwait.is_some() => now + Duration::from_secs_f64(n.min(backlog - soft) as f64 / r),
            None => now,
            Some(t) => t + Duration::from_secs_f64(n as f64 / r),
        };
        drop(st);
        let mut below = || {
            let (b, c) = level();
            b <= c / 2
        };
        // SPIKE PL7: no single wait longer than W_max.
        let deadline = maxwait.map_or(target, |w| target.min(now + w));
        let (ns, early) = if bug() == 20 {
            (super::fc::wait_while(|| !below()), false)
        } else if deadline > now {
            super::fc::wait_until(deadline, below)
        } else {
            (0, false)
        };
        let cut = !early && deadline < target;
        let mut st = ST.lock().unwrap();
        let release = Instant::now();
        st.t_next = if early {
            None
        } else if bug() == 21 {
            Some(release)
        } else {
            Some(release.max(target))
        };
        let debt_ns = st.t_next.map_or(0, |t| t.saturating_duration_since(release).as_nanos() as u64);
        Some(Paced { ns, n, backlog, soft, cap, r, half, early, cut, debt_ns, over })
    }
}

/// SPIKE PL9 (#4030): arm C, "wait before commit" (`FALKORDB_VECTOR_PRECOMMIT=1`, off by default).
/// - Only a write that added entries to a native vector index waits; one that added none never
///   does (and the door's wait, [`crate::graph::mvcc_graph::MvccGraph::wait_vector_cap`], with its
///   pacer and hard cap, does not run at all).
/// - It waits after it has run and before its publish takes the GIL, holding no GIL and no
///   exclusive lock: a concurrent writer still holds its shared read lock and its turn in the
///   graph's write queue.
/// - Per index, level = the entries not in main in the head (the published version) plus the
///   entries this write publishes; S = half the vector cap ([`super::VectorSet::pl2_cap_vecs`]).
///   wait = 0 at or below S, else W_max x min(1, (level - S) / (cap - S)); W_max is
///   `FALKORDB_VECTOR_PACE_MAXWAIT_MS` (250 when unset). No rate, no debt, no process-wide state.
/// - A write to several indexes waits once, for the largest of their waits.
/// - The wait ends at its deadline, or earlier when every index it waits for is back at S or
///   below (the head's entries not in main plus this write's).
///
/// Planted bugs (`FALKORDB_VECTOR_PL9_BUG`): 26 = a write with no vector entries waits as a
/// vector write (with 0 entries, on every index of the head); 27 = the wait has no deadline (it
/// waits until the level falls to S); 28 = the GIL is taken before the wait.
pub mod pl9 {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    use std::time::{Duration, Instant};
    pub static ON: AtomicU8 = AtomicU8::new(255);
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    fn flag(
        cell: &AtomicU8,
        name: &str,
    ) -> u8 {
        let m = cell.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        cell.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn on() -> bool { flag(&ON, "FALKORDB_VECTOR_PRECOMMIT") == 1 }
    #[must_use]
    pub fn bug() -> u8 { flag(&BUG, "FALKORDB_VECTOR_PL9_BUG") }
    /// W_max: `FALKORDB_VECTOR_PACE_MAXWAIT_MS`, 250 ms when unset.
    #[must_use]
    pub fn w_max() -> Duration { super::pl6::maxwait().unwrap_or(Duration::from_millis(250)) }
    /// Decisions (writes with vector entries), writes that waited, ns waited, the longest wait,
    /// waits ended early, waits that ran with the GIL held (must stay 0), writes with no vector
    /// entries (no decision), SPIKE PL10: inline writes with vector entries (never a wait), and
    /// the replica's effects applies: count, ns on the main thread (lock wait, apply, commit),
    /// the longest, and the vector entries they applied.
    pub const DECISIONS: usize = 0;
    pub const WAITED: usize = 1;
    pub const NS: usize = 2;
    pub const NS_MAX: usize = 3;
    pub const EARLY: usize = 4;
    pub const GIL: usize = 5;
    pub const NONE: usize = 6;
    pub const INLINE: usize = 7;
    pub const EFFECTS: usize = 8;
    pub const EFFECT_NS: usize = 9;
    pub const EFFECT_NS_MAX: usize = 10;
    pub const EFFECT_ENTRIES: usize = 11;
    const NAMES: [&str; 12] = [
        "pc_decisions", "pc_waited", "pc_ns", "pc_ns_max", "pc_early", "pc_gil", "pc_none",
        "pc_inline", "fx_applies", "fx_ns", "fx_ns_max", "fx_entries",
    ];
    pub static C: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    thread_local! {
        /// The entries this thread's write put in each native vector index (its frozen graphs).
        static PENDING: RefCell<Vec<(String, u64)>> = const { RefCell::new(Vec::new()) };
        /// ns this thread's last write waited before its commit.
        static LAST: Cell<u64> = const { Cell::new(0) };
    }
    /// A write (one run of it) starts: nothing pending.
    pub fn begin_write() {
        PENDING.with(|p| p.borrow_mut().clear());
        LAST.set(0);
    }
    /// The write's apply put `n` entries in index `key`.
    pub fn note(
        key: String,
        n: u64,
    ) {
        if n == 0 {
            return;
        }
        PENDING.with(|p| {
            let mut p = p.borrow_mut();
            if let Some(e) = p.iter_mut().find(|e| e.0 == key) {
                e.1 += n;
            } else {
                p.push((key, n));
            }
        });
    }
    #[must_use]
    pub fn pending() -> Vec<(String, u64)> { PENDING.with(|p| p.borrow().clone()) }
    /// (ns waited before the commit, vector entries) of this thread's last write.
    #[must_use]
    pub fn last() -> (u64, u64) { (LAST.get(), PENDING.with(|p| p.borrow().iter().map(|e| e.1).sum())) }
    /// One index's wait: 0 at or below S = cap / 2, else W_max x min(1, (level - S) / (cap - S)).
    #[must_use]
    pub fn wait_of(
        level: u64,
        cap: u64,
        w_max: Duration,
    ) -> Duration {
        let s = cap / 2;
        if level <= s || cap <= s {
            return Duration::ZERO;
        }
        w_max.mul_f64(((level - s) as f64 / (cap - s) as f64).min(1.0))
    }
    /// One decision.
    #[derive(Debug, Clone)]
    pub struct Pre {
        /// ns waited.
        pub ns: u64,
        /// The wait decided (the largest index's), ns.
        pub target_ns: u64,
        /// The index that decided it, its level, its head entries not in main, this write's
        /// entries in it, its S and cap.
        pub key: String,
        pub level: u64,
        pub backlog: u64,
        pub entries: u64,
        pub soft: u64,
        pub cap: u64,
        /// Indexes this write put entries in; how many of them asked for a wait.
        pub indexes: usize,
        pub waits: usize,
        /// The level fell to S before the deadline.
        pub early: bool,
        /// The GIL was held during the wait (must never be).
        pub gil: bool,
    }
    /// The wait. `pending`: (index, entries this write publishes). `head`: (index, entries not in
    /// main, vector cap) of every native vector index of the head. `gil_held`: whether this thread
    /// holds the GIL. `None` for a write with no vector entries.
    #[allow(clippy::cast_possible_truncation, reason = "spike")]
    pub fn wait(
        pending: &[(String, u64)],
        head: impl Fn() -> Vec<(String, u64, u64)>,
        gil_held: impl Fn() -> bool,
    ) -> Option<Pre> {
        let mut pending: Vec<(String, u64)> = pending.iter().filter(|p| p.1 > 0).cloned().collect();
        if pending.is_empty() {
            if bug() != 26 {
                C[NONE].fetch_add(1, Relaxed);
                return None;
            }
            pending = head().into_iter().map(|(k, _, _)| (k, 0)).collect();
        }
        let gil = gil_held();
        if gil {
            C[GIL].fetch_add(1, Relaxed);
        }
        let w_max = w_max();
        let h = head();
        let mut best: Option<(Duration, String, u64, u64, u64, u64)> = None;
        let mut waiting: Vec<(String, u64, u64)> = vec![];
        for (k, n) in &pending {
            let Some((_, b, cap)) = h.iter().find(|x| &x.0 == k) else {
                continue;
            };
            let level = b + n;
            let w = wait_of(level, *cap, w_max);
            if !w.is_zero() {
                waiting.push((k.clone(), *n, cap / 2));
            }
            if best.as_ref().is_none_or(|x| w > x.0) {
                best = Some((w, k.clone(), level, *b, *n, *cap));
            }
        }
        let (w, key, level, backlog, entries, cap) = best?;
        C[DECISIONS].fetch_add(1, Relaxed);
        let done = || {
            let h = head();
            waiting
                .iter()
                .all(|(k, n, s)| h.iter().find(|x| &x.0 == k).is_none_or(|x| x.1 + n <= *s))
        };
        let (ns, early) = if w.is_zero() {
            (0, false)
        } else if bug() == 27 {
            (super::fc::wait_while(|| !done()), true)
        } else {
            super::fc::wait_until(Instant::now() + w, done)
        };
        if ns > 0 {
            C[WAITED].fetch_add(1, Relaxed);
            C[NS].fetch_add(ns, Relaxed);
            C[NS_MAX].fetch_max(ns, Relaxed);
        }
        if early {
            C[EARLY].fetch_add(1, Relaxed);
        }
        LAST.set(ns);
        let p = Pre {
            ns,
            target_ns: w.as_nanos() as u64,
            key,
            level,
            backlog,
            entries,
            soft: cap / 2,
            cap,
            indexes: pending.len(),
            waits: waiting.len(),
            early,
            gil,
        };
        let reason = if w.is_zero() {
            "precommit_none"
        } else if early {
            "precommit_early"
        } else {
            "precommit"
        };
        super::fc::LOG.lock().unwrap().push(format!(
            "{{\"kind\":\"wait\",\"reason\":\"{reason}\",\"t_start\":{},\"ns\":{},\"target_ns\":{},\"level\":{},\"backlog\":{},\"entries\":{},\"soft\":{},\"cap\":{},\"indexes\":{},\"waits\":{},\"early\":{},\"gil\":{}}}",
            super::w4::unix_ns().saturating_sub(ns), p.ns, p.target_ns, p.level, p.backlog, p.entries, p.soft,
            p.cap, p.indexes, p.waits, u8::from(p.early), u8::from(p.gil)
        ));
        Some(p)
    }
    /// A concurrent writer's tail with C on: the wait, then `take_gil` (which lets go of the
    /// shared read lock and takes the GIL), then `publish`. Planted bug 28 takes the GIL first.
    pub fn precommit_then<G, R>(
        pending: &[(String, u64)],
        head: impl Fn() -> Vec<(String, u64, u64)>,
        gil_held: impl Fn() -> bool,
        take_gil: impl FnOnce() -> G,
        publish: impl FnOnce(G) -> R,
    ) -> (Option<Pre>, R) {
        if bug() == 28 {
            let g = take_gil();
            let p = wait(pending, head, gil_held);
            return (p, publish(g));
        }
        let p = wait(pending, head, gil_held);
        let g = take_gil();
        (p, publish(g))
    }
    /// SPIKE PL10: the inline rule: a write that runs inline never waits.
    ///
    /// It runs on the main thread (a replica applying its master's effects, MULTI/EXEC, Lua, AOF
    /// load: everything `must_run_inline` covers), whatever the level: it holds the GIL, so a
    /// wait would stop the server. A write with vector entries gets a decision of 0 ns, logged as
    /// `inline_none` with
    /// the level it would have seen; one with none gets nothing. Then `publish`. Planted bug 29:
    /// the inline write waits as a concurrent writer would (holding the GIL).
    pub fn inline_then<R>(
        pending: &[(String, u64)],
        head: impl Fn() -> Vec<(String, u64, u64)>,
        gil_held: impl Fn() -> bool,
        publish: impl FnOnce() -> R,
    ) -> (Option<Pre>, R) {
        if bug() == 29 {
            let p = wait(pending, head, gil_held);
            return (p, publish());
        }
        (inline_none(pending, &head, &gil_held), publish())
    }
    #[allow(clippy::cast_possible_truncation, reason = "spike")]
    fn inline_none(
        pending: &[(String, u64)],
        head: impl Fn() -> Vec<(String, u64, u64)>,
        gil_held: impl Fn() -> bool,
    ) -> Option<Pre> {
        let pending: Vec<&(String, u64)> = pending.iter().filter(|p| p.1 > 0).collect();
        if pending.is_empty() {
            return None;
        }
        C[INLINE].fetch_add(1, Relaxed);
        LAST.set(0);
        let h = head();
        // The level and the wait the write would have had: the largest index's.
        let mut best: Option<(Duration, String, u64, u64, u64, u64)> = None;
        let mut waits = 0;
        for (k, n) in &pending {
            let Some((_, b, cap)) = h.iter().find(|x| &x.0 == k) else {
                continue;
            };
            let w = wait_of(b + n, *cap, w_max());
            waits += usize::from(!w.is_zero());
            if best.as_ref().is_none_or(|x| w > x.0) {
                best = Some((w, k.clone(), b + n, *b, *n, *cap));
            }
        }
        let (w, key, level, backlog, entries, cap) = best?;
        let p = Pre {
            ns: 0,
            target_ns: 0,
            key,
            level,
            backlog,
            entries,
            soft: cap / 2,
            cap,
            indexes: pending.len(),
            waits: 0,
            early: false,
            gil: gil_held(),
        };
        super::fc::LOG.lock().unwrap().push(format!(
            "{{\"kind\":\"wait\",\"reason\":\"inline_none\",\"t_start\":{},\"ns\":0,\"target_ns\":0,\"would_ns\":{},\"would_waits\":{waits},\"level\":{},\"backlog\":{},\"entries\":{},\"soft\":{},\"cap\":{},\"indexes\":{},\"waits\":0,\"early\":0,\"gil\":{}}}",
            super::w4::unix_ns(), w.as_nanos() as u64, p.level, p.backlog, p.entries, p.soft, p.cap,
            p.indexes, u8::from(p.gil)
        ));
        Some(p)
    }
    /// SPIKE PL10: one effects apply on a replica, on its main thread.
    ///
    /// The time from the handler's start to the commit's end, split into the graph's write lock
    /// wait, the apply and the commit; the payload's bytes and the vector entries it applied.
    #[allow(clippy::cast_possible_truncation, reason = "spike")]
    pub fn effect_row(
        key: &str,
        t_start_unix_ns: u64,
        lock_ns: u64,
        apply_ns: u64,
        commit_ns: u64,
        bytes: usize,
    ) {
        let entries: u64 = PENDING.with(|p| p.borrow().iter().map(|e| e.1).sum());
        let ns = lock_ns + apply_ns + commit_ns;
        C[EFFECTS].fetch_add(1, Relaxed);
        C[EFFECT_NS].fetch_add(ns, Relaxed);
        C[EFFECT_NS_MAX].fetch_max(ns, Relaxed);
        C[EFFECT_ENTRIES].fetch_add(entries, Relaxed);
        if super::fc::on() {
            super::fc::LOG.lock().unwrap().push(format!(
                "{{\"kind\":\"effect\",\"key\":\"{key}\",\"t_start\":{t_start_unix_ns},\"ns\":{ns},\"lock_ns\":{lock_ns},\"apply_ns\":{apply_ns},\"commit_ns\":{commit_ns},\"bytes\":{bytes},\"entries\":{entries}}}"
            ));
        }
    }
}

/// SPIKE PL11 (#4030, option (b)): a replica installs the graphs its master built for a write,
/// links included, instead of inserting each vector again. `FALKORDB_VECTOR_SHIP_GRAPHS=1` on
/// both servers; off by default, and then nothing here runs.
///
/// - **The master.** After a write's vector apply, every graph that apply published
///   (`frozen[n0..]`) is encoded into a self-contained section ([`super::VectorIndex::encode_section`]),
///   per index. The write's `GRAPH.EFFECT` carries them as a third argument, after the v3 payload,
///   which is unchanged ([`take_trailer`]). The vectors still travel as attribute values in the
///   payload: a section holds ids and links only.
/// - **The replica.** `GRAPH.EFFECT` decodes the third argument before the v3 apply
///   ([`decode_trailer`], [`set_in`]); the vector apply then installs the decoded graphs as frozen
///   graphs published by that apply ([`super::VectorSet::pl11_install`]) in place of the inserts,
///   after a cheap check: every entry's entity has its vector in the replica's version, and the
///   entries match the apply's changes. A failed check falls back to inserting, counted.
///
/// Planted bug 30 (`FALKORDB_VECTOR_PL11_BUG=30`): the decoder drops the last link of the
/// middle entry that has links.
pub mod pl11 {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    pub static ON: AtomicU8 = AtomicU8::new(255);
    pub static BUG: AtomicU8 = AtomicU8::new(255);
    fn flag(
        cell: &AtomicU8,
        name: &str,
    ) -> u8 {
        let m = cell.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        cell.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn on() -> bool { flag(&ON, "FALKORDB_VECTOR_SHIP_GRAPHS") == 1 }
    #[must_use]
    pub fn bug() -> u8 { flag(&BUG, "FALKORDB_VECTOR_PL11_BUG") }

    /// The section's magic, version 1.
    pub const MAGIC: [u8; 4] = *b"VGS1";
    /// Master: writes that shipped graphs, graphs, section bytes, encode ns (sum, max), writes
    /// whose graphs could not be shipped (ghost records). Replica: effects that carried graphs,
    /// decode ns, applies that installed, graphs installed, check + install ns (sum, max),
    /// fallbacks to inserting, installed graphs whose re-encoding differs from the bytes received.
    pub const ENC_WRITES: usize = 0;
    pub const ENC_GRAPHS: usize = 1;
    pub const ENC_BYTES: usize = 2;
    pub const ENC_NS: usize = 3;
    pub const ENC_NS_MAX: usize = 4;
    pub const UNSHIPPABLE: usize = 5;
    pub const DEC_EFFECTS: usize = 6;
    pub const DEC_NS: usize = 7;
    pub const INST_APPLIES: usize = 8;
    pub const INST_GRAPHS: usize = 9;
    pub const INST_NS: usize = 10;
    pub const INST_NS_MAX: usize = 11;
    pub const FALLBACKS: usize = 12;
    pub const MISMATCH: usize = 13;
    const NAMES: [&str; 14] = [
        "sh_enc_writes", "sh_enc_graphs", "sh_enc_bytes", "sh_enc_ns", "sh_enc_ns_max",
        "sh_unshippable", "sh_dec_effects", "sh_dec_ns", "sh_inst_applies", "sh_inst_graphs",
        "sh_inst_ns", "sh_inst_ns_max", "sh_fallbacks", "sh_mismatch",
    ];
    pub static C: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn add(
        i: usize,
        v: u64,
    ) {
        C[i].fetch_add(v, Relaxed);
    }
    pub fn max(
        i: usize,
        v: u64,
    ) {
        C[i].fetch_max(v, Relaxed);
    }

    /// Graphs decoded on the replica for one index: (graph, hash of the bytes received, bytes).
    pub type Shipped = Vec<(super::VectorIndex, u64, usize)>;
    thread_local! {
        /// Master: the sections this thread's write encoded, per index key, in publish order.
        static OUT: RefCell<Vec<(String, Vec<Vec<u8>>)>> = const { RefCell::new(Vec::new()) };
        /// Replica: the graphs the effect being applied carried, per index key.
        static IN: RefCell<Option<Vec<(String, Shipped)>>> = const { RefCell::new(None) };
        /// Set while this thread applies a received effect (no encoding then).
        static APPLYING: Cell<bool> = const { Cell::new(false) };
    }
    /// A write (one run of it) starts: nothing encoded yet.
    pub fn begin_write() { OUT.with(|o| o.borrow_mut().clear()); }
    #[must_use]
    pub fn applying() -> bool { APPLYING.get() }
    /// Master: the sections of one index's apply.
    pub fn push_out(
        key: String,
        sections: Vec<Vec<u8>>,
    ) {
        OUT.with(|o| o.borrow_mut().push((key, sections)));
    }

    /// FNV-1a, 64 bits: the hash the master and the replica log for each section.
    #[must_use]
    pub fn fnv64(b: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &x in b {
            h ^= u64::from(x);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Master: this write's sections as `GRAPH.EFFECT`'s third argument, empty when there are
    /// none: `u32` index count; per index a `u16` key length, the key (`label.attribute`), a `u32`
    /// section count, and per section a `u32` length and the section ([`super::VectorIndex::encode_section`]).
    #[must_use]
    pub fn take_trailer() -> Vec<u8> {
        let out = OUT.with(|o| std::mem::take(&mut *o.borrow_mut()));
        if out.is_empty() {
            return vec![];
        }
        let n: usize = out.iter().map(|(k, s)| 6 + k.len() + s.iter().map(|x| 4 + x.len()).sum::<usize>()).sum();
        let mut t = Vec::with_capacity(4 + n);
        t.extend_from_slice(&(out.len() as u32).to_le_bytes());
        for (k, secs) in &out {
            t.extend_from_slice(&(k.len() as u16).to_le_bytes());
            t.extend_from_slice(k.as_bytes());
            t.extend_from_slice(&(secs.len() as u32).to_le_bytes());
            for s in secs {
                t.extend_from_slice(&(s.len() as u32).to_le_bytes());
                t.extend_from_slice(s);
            }
        }
        t
    }

    fn rd<const N: usize>(
        b: &[u8],
        at: &mut usize,
    ) -> Result<[u8; N], String> {
        let s = b.get(*at..*at + N).ok_or_else(|| format!("short read at {}", *at))?;
        *at += N;
        Ok(s.try_into().unwrap())
    }

    /// Replica: decode `GRAPH.EFFECT`'s third argument (see [`take_trailer`]).
    ///
    /// # Errors
    /// A malformed trailer or section.
    pub fn decode_trailer(t: &[u8]) -> Result<Vec<(String, Shipped)>, String> {
        let mut at = 0;
        let n = u32::from_le_bytes(rd(t, &mut at)?);
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let kl = u16::from_le_bytes(rd(t, &mut at)?) as usize;
            let key = String::from_utf8_lossy(t.get(at..at + kl).ok_or("short key")?).into_owned();
            at += kl;
            let ns = u32::from_le_bytes(rd(t, &mut at)?);
            let mut gs = Vec::with_capacity(ns as usize);
            for _ in 0..ns {
                let l = u32::from_le_bytes(rd(t, &mut at)?) as usize;
                let s = t.get(at..at + l).ok_or("short section")?;
                at += l;
                gs.push((super::VectorIndex::decode_section(s, 0)?, fnv64(s), l));
            }
            out.push((key, gs));
        }
        Ok(out)
    }

    /// Replica: the graphs of the effect about to be applied (None: the effect carried none).
    pub fn set_in(v: Option<Vec<(String, Shipped)>>) {
        APPLYING.set(true);
        IN.with(|i| *i.borrow_mut() = v);
    }
    /// Replica: the effect's apply is over.
    pub fn clear_in() {
        APPLYING.set(false);
        IN.with(|i| *i.borrow_mut() = None);
    }
    /// Replica: the graphs received for index `key`, if any (taken).
    #[must_use]
    pub fn take_in(key: &str) -> Option<Shipped> {
        IN.with(|i| {
            let mut i = i.borrow_mut();
            let v = i.as_mut()?;
            let at = v.iter().position(|(k, _)| k == key)?;
            Some(v.swap_remove(at).1)
        })
    }

    /// A row in `VFOLDLOG` (when the fold log is on).
    pub fn row(s: String) {
        if super::fc::on() {
            super::fc::LOG.lock().unwrap().push(s);
        }
    }
}

/// SPIKE PL11: the section codec. One built graph, self-contained, little-endian:
/// - `VGS1` (4 bytes);
/// - the settings: dimension `u32`, metric `u8` (0: Euclidean, the only one the native index
///   computes), element type `u8` (0: f32), R `u32` (2M, the prune target), list width `u32`,
///   `L_build` `u32`, efRuntime `u32`, max candidates `u32`, alpha `f32`;
/// - span `u32` (how many frozen graphs this one stands for), the entry point `u32` (`u32::MAX`
///   for none), live entries `u64`, entry count `u32`;
/// - per entry, ascending by id: the entity id `u32`, flags `u8` (bit 0: tombstone, the id is
///   dead in this graph; bit 1: the id has a record), link count `u16`, the links (`u32` ids, as
///   the packed lists hold them).
///
/// No vector, ever: the replica reads each entity's vector from its own attribute store.
impl VectorIndex {
    /// Append this graph's section to `out`. `None` (nothing written) for a graph that holds
    /// ghost records, which the section does not carry.
    pub fn encode_section(
        &self,
        out: &mut Vec<u8>,
    ) -> Option<()> {
        if self.ghosts.count > 0 {
            return None;
        }
        let p = &self.params;
        let n_dead_only = self.dead.iter().filter(|&x| !self.recs.contains(x)).count();
        let n = self.recs.count + n_dead_only;
        out.reserve(64 + n * 7 + self.recs.count * p.width * 4);
        out.extend_from_slice(&pl11::MAGIC);
        out.extend_from_slice(&(p.dim as u32).to_le_bytes());
        out.push(0);
        out.push(0);
        for v in [p.r, p.width, p.l_build, p.ef_runtime, p.max_candidates] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&p.alpha.to_le_bytes());
        out.extend_from_slice(&self.span.to_le_bytes());
        out.extend_from_slice(&self.entry.to_le_bytes());
        out.extend_from_slice(&self.live.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        let mut put = |id: u32, links: &[u32], rec: bool| {
            out.extend_from_slice(&id.to_le_bytes());
            out.push(u8::from(self.dead.contains(id)) | (u8::from(rec) << 1));
            out.extend_from_slice(&(links.len() as u16).to_le_bytes());
            for &x in links {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        // Records and tombstones without a record, merged in id order.
        let mut dead_only = self.dead.iter().filter(|&x| !self.recs.contains(x)).peekable();
        for id in self.recs.ids() {
            while let Some(&d) = dead_only.peek() {
                if d >= id {
                    break;
                }
                put(d, &[], false);
                dead_only.next();
            }
            put(id, self.recs.get(id).unwrap_or(&[]), true);
        }
        for d in dead_only {
            put(d, &[], false);
        }
        Some(())
    }

    /// Decode a section ([`Self::encode_section`]) into a graph of attribute `attr`. In-degrees
    /// are recounted from the links for a graph of span > 1 (a fold keeps its own), and dropped
    /// otherwise, as a freeze does.
    ///
    /// # Errors
    /// A malformed section: bad magic, a short read, a list over the width, or a live count that
    /// does not match the entries.
    pub fn decode_section(
        b: &[u8],
        attr: u16,
    ) -> Result<Self, String> {
        let mut at = 0usize;
        let u32_at = |at: &mut usize| -> Result<u32, String> {
            let s = b.get(*at..*at + 4).ok_or_else(|| format!("short read at {}", *at))?;
            *at += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()))
        };
        if b.get(0..4) != Some(&pl11::MAGIC[..]) {
            return Err("bad magic".into());
        }
        at += 4;
        let dim = u32_at(&mut at)? as usize;
        let (metric, elem) = (*b.get(at).ok_or("short")?, *b.get(at + 1).ok_or("short")?);
        at += 2;
        if metric != 0 || elem != 0 {
            return Err(format!("metric {metric} / element {elem} not supported"));
        }
        let r = u32_at(&mut at)? as usize;
        let width = u32_at(&mut at)? as usize;
        let l_build = u32_at(&mut at)? as usize;
        let ef_runtime = u32_at(&mut at)? as usize;
        let max_candidates = u32_at(&mut at)? as usize;
        let alpha = f32::from_bits(u32_at(&mut at)?);
        let span = u32_at(&mut at)?;
        let entry = u32_at(&mut at)?;
        let live = u64::from(u32_at(&mut at)?) | (u64::from(u32_at(&mut at)?) << 32);
        let n = u32_at(&mut at)? as usize;
        let params = VectorParams { dim, r, width, l_build, ef_runtime, alpha, max_candidates };
        let mut g = Self::new(params, attr);
        g.span = span;
        g.entry = entry;
        let mut dead = RoaringBitmap::new();
        let mut links: Vec<u32> = Vec::with_capacity(width);
        let bug_at = if pl11::bug() == 30 { n / 2 } else { usize::MAX };
        let mut bug_done = false;
        let mut n_live = 0u64;
        for k in 0..n {
            let id = u32_at(&mut at)?;
            let flags = *b.get(at).ok_or("short flags")?;
            let nl = u16::from_le_bytes(b.get(at + 1..at + 3).ok_or("short count")?.try_into().unwrap()) as usize;
            at += 3;
            if nl > width {
                return Err(format!("entry {id}: {nl} links over the width {width}"));
            }
            let raw = b.get(at..at + nl * 4).ok_or("short links")?;
            at += nl * 4;
            links.clear();
            links.extend(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
            // Planted bug 30: the middle entry with links loses its last link.
            if k >= bug_at && !bug_done && !links.is_empty() {
                links.pop();
                bug_done = true;
            }
            if flags & 2 != 0 {
                g.recs.set(id, &links);
                if flags & 1 == 0 {
                    n_live += 1;
                }
            }
            if flags & 1 != 0 {
                dead.insert(id);
            }
        }
        if at != b.len() {
            return Err(format!("{} trailing bytes", b.len() - at));
        }
        if n_live != live {
            return Err(format!("live {live} in the header, {n_live} in the entries"));
        }
        g.dead = Arc::new(dead);
        g.live = live;
        if span > 1 {
            let ids: Vec<u32> = g.recs.ids().collect();
            for id in ids {
                for x in g.links(id).to_vec() {
                    let d = g.indeg.get(x as usize);
                    g.indeg.set(x as usize, d + 1);
                }
            }
        }
        Ok(g)
    }
}

impl VectorSet {
    /// SPIKE PL11: the master's end. Encode the graphs this apply published (`frozen[n0..]`) and
    /// queue them for the write's effect under `key`. Nothing when a graph cannot be shipped (the
    /// replica then inserts, as without the switch).
    pub fn pl11_encode_new(
        &self,
        key: String,
        n0: usize,
    ) {
        if self.frozen.len() <= n0 {
            return;
        }
        let t = std::time::Instant::now();
        let mut secs = Vec::with_capacity(self.frozen.len() - n0);
        for g in &self.frozen[n0..] {
            let mut s = Vec::new();
            if g.encode_section(&mut s).is_none() {
                pl11::add(pl11::UNSHIPPABLE, 1);
                return;
            }
            secs.push(s);
        }
        let enc_ns = t.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        let hashes: Vec<String> = secs.iter().map(|s| format!("\"{:016x}\"", pl11::fnv64(s))).collect();
        let hash_ns = t.elapsed().as_nanos() as u64;
        let bytes: usize = secs.iter().map(Vec::len).sum();
        let sizes: Vec<String> = self.frozen[n0..].iter().map(|g| Self::entries_of(g).to_string()).collect();
        pl11::add(pl11::ENC_WRITES, 1);
        pl11::add(pl11::ENC_GRAPHS, secs.len() as u64);
        pl11::add(pl11::ENC_BYTES, bytes as u64);
        pl11::add(pl11::ENC_NS, enc_ns);
        pl11::max(pl11::ENC_NS_MAX, enc_ns);
        pl11::row(format!(
            "{{\"kind\":\"ship_enc\",\"key\":\"{key}\",\"t\":{},\"graphs\":{},\"entries\":[{}],\"bytes\":{bytes},\"enc_ns\":{enc_ns},\"hash_ns\":{hash_ns},\"hashes\":[{}]}}",
            w4::unix_ns(),
            secs.len(),
            sizes.join(","),
            hashes.join(",")
        ));
        pl11::push_out(key, secs);
    }

    /// SPIKE PL11: the replica's end. Install the graphs the master built for this apply as
    /// frozen graphs published by it, in place of inserting `changes`. The check: per-commit W
    /// and tombstones (b) on, W empty, the settings equal to W's; the graphs' live entries are
    /// exactly the apply's adds, each with its vector in `store`; their tombstones number the
    /// apply's removals. On `Err` nothing changed: the caller inserts (`changes` untouched).
    ///
    /// # Errors
    /// Why the graphs were not installed.
    pub fn pl11_install(
        &mut self,
        changes: &mut Vec<(u64, bool)>,
        store: &AttributeStore,
        graphs: Shipped11,
    ) -> Result<(u64, u64, u64), String> {
        let t0 = std::time::Instant::now();
        if !wc::on() || !self.tomb || self.w_entries() != 0 {
            return Err("mode".into());
        }
        let wp = Self::w_params(&self.params);
        for (g, _, _) in &graphs {
            let p = &g.params;
            if p.dim != wp.dim || p.r != wp.r || p.width != wp.width {
                return Err(format!("settings dim {} r {} width {}", p.dim, p.r, p.width));
            }
        }
        let mut c2 = changes.clone();
        let mut removed: Vec<u64> = vec![];
        let adds = last_changes(&mut c2, |node| removed.push(node));
        let added: std::collections::HashSet<u64> = adds.iter().copied().collect();
        let n_removed = removed.iter().filter(|n| !added.contains(n)).count() as u64;
        let live: u64 = graphs.iter().map(|(g, _, _)| g.live).sum();
        let dead: u64 = graphs.iter().map(|(g, _, _)| g.dead_count()).sum();
        if live != adds.len() as u64 || dead != n_removed {
            return Err(format!("entries: live {live} for {} adds, dead {dead} for {n_removed} removals", adds.len()));
        }
        for &node in &adds {
            let Some(g) = graphs.iter().find(|(g, _, _)| g.contains(node)) else {
                return Err(format!("add {node} in no graph"));
            };
            if g.0.vec_of(store, node as u32).is_none() {
                return Err(format!("add {node}: no vector of dimension {}", wp.dim));
            }
        }
        let check_ns = t0.elapsed().as_nanos() as u64;
        let t1 = std::time::Instant::now();
        changes.clear();
        let n = graphs.len() as u64;
        let mut kept = Vec::with_capacity(graphs.len());
        for (mut g, h, l) in graphs {
            g.attr = self.attr;
            if g.span <= 1 {
                g.indeg = CowVec::new(0);
            }
            if pl::on() {
                g.pl.t_frozen.store(w4::unix_ns(), std::sync::atomic::Ordering::SeqCst);
            }
            pl6::written(Self::entries_of(&g));
            let g = Arc::new(g);
            Arc::make_mut(&mut self.frozen).push(Arc::clone(&g));
            w1::add(w1::FREEZES, 1);
            kept.push((g, h, l));
        }
        mw::add(mw::APPLY_ENTRIES, adds.len() as u64 + n_removed);
        mw::add(mw::APPLY_GRAPHS, n);
        mw::C[mw::APPLY_GRAPHS_MAX].fetch_max(n, std::sync::atomic::Ordering::Relaxed);
        mw::set_state(self);
        let inst_ns = t1.elapsed().as_nanos() as u64;
        // The check that the installed graphs are the master's: re-encode each and hash it
        // (timed apart; not part of the install).
        let t2 = std::time::Instant::now();
        let mut same = 0u64;
        let mut hashes = Vec::with_capacity(kept.len());
        for (g, h, _) in &kept {
            let mut s = Vec::new();
            let h2 = g.encode_section(&mut s).map(|()| pl11::fnv64(&s));
            if h2 == Some(*h) {
                same += 1;
            } else {
                pl11::add(pl11::MISMATCH, 1);
            }
            hashes.push(format!("\"{h:016x}\""));
        }
        let verify_ns = t2.elapsed().as_nanos() as u64;
        let bytes: usize = kept.iter().map(|x| x.2).sum();
        let sizes: Vec<String> = kept.iter().map(|x| Self::entries_of(&x.0).to_string()).collect();
        pl11::row(format!(
            "{{\"kind\":\"ship_inst\",\"t\":{},\"graphs\":{n},\"entries\":[{}],\"bytes\":{bytes},\"check_ns\":{check_ns},\"inst_ns\":{inst_ns},\"verify_ns\":{verify_ns},\"same\":{same},\"hashes\":[{}]}}",
            w4::unix_ns(),
            sizes.join(","),
            hashes.join(",")
        ));
        Ok((n, check_ns, inst_ns))
    }
}

/// SPIKE PL11: what the replica received for one index.
pub type Shipped11 = pl11::Shipped;

/// SPIKE WC (#4030, design B): W is private to a write. It freezes when it reaches F entries
/// (a write of more than F makes several graphs) and at the end of every write, so a published
/// version's W is always empty. Folding is always on (needs `FALKORDB_VECTOR_FOLD=1`): a fold
/// step takes every graph waiting behind the base and publishes P once. A merge starts when no
/// merge runs and the first graph (P) has F entries, and takes that graph alone. Writes wait
/// while more than `GRAPHS` graphs or more than `VECS` entries wait to be folded.
/// `FALKORDB_VECTOR_W_PER_COMMIT=1`; `FALKORDB_VECTOR_WC_CAP_GRAPHS` (64),
/// `FALKORDB_VECTOR_WC_CAP_VECS` (16384); 0 = no bound on that count.
pub mod wc {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
    pub static ON: AtomicU8 = AtomicU8::new(255);
    pub static GRAPHS: AtomicU64 = AtomicU64::new(u64::MAX);
    pub static VECS: AtomicU64 = AtomicU64::new(u64::MAX);
    /// `GRAPH.DEBUG VFOLDLOG DRAIN [OFF]`: merges take the first graph whatever its size (the
    /// driver's end-of-ingest, to reach one graph).
    pub static DRAIN: AtomicBool = AtomicBool::new(false);
    #[must_use]
    pub fn on() -> bool {
        let m = ON.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(
            super::fc::on()
                && std::env::var("FALKORDB_VECTOR_W_PER_COMMIT").is_ok_and(|v| v == "1"),
        );
        ON.store(m, Relaxed);
        m == 1
    }
    fn env(
        cell: &AtomicU64,
        name: &str,
        default: u64,
    ) -> u64 {
        let m = cell.load(Relaxed);
        if m != u64::MAX {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        cell.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn cap_graphs() -> u64 {
        env(&GRAPHS, "FALKORDB_VECTOR_WC_CAP_GRAPHS", 64)
    }
    #[must_use]
    pub fn cap_vecs() -> u64 {
        env(&VECS, "FALKORDB_VECTOR_WC_CAP_VECS", 16384)
    }
    #[must_use]
    pub fn drain() -> bool {
        DRAIN.load(Relaxed)
    }
    pub static PFREEZE: AtomicU8 = AtomicU8::new(255);
    /// `FALKORDB_VECTOR_WC_PFREEZE=1` (added after arm B1): P stops taking folds once it has F
    /// entries, whether or not a merge runs; the fold starts the next P behind it. Without it, a
    /// P behind a running merge keeps growing, and the next merge can take it while a fold step
    /// is folding into it (that step is then discarded).
    #[must_use]
    pub fn pfreeze() -> bool {
        let m = PFREEZE.load(Relaxed);
        if m != 255 {
            return m == 1;
        }
        let m = u8::from(std::env::var("FALKORDB_VECTOR_WC_PFREEZE").is_ok_and(|v| v == "1"));
        PFREEZE.store(m, Relaxed);
        m == 1
    }
}

/// SPIKE PL (#4030, the pipeline): Writer → Folder(s) → Merger over one ordered list per version
/// (main, then graphs oldest to newest). Needs design B (`FALKORDB_VECTOR_W_PER_COMMIT=1`).
/// - The writer, after each commit, claims each consecutive run of unclaimed, unready frozen
///   graphs once it holds `RUN_VECS` entries or `RUN_GRAPHS` graphs (or it can no longer grow: a
///   ready or claimed entry follows it; or the quiet second; or DRAIN) and pushes a fold task. A
///   frozen graph of F entries is ready as it is (no fold).
/// - Folders (`FALKORDB_VECTOR_PL_FOLDERS` threads) fold a run into P (a copy of its largest
///   graph, the others inserted oldest first, newest wins) and publish P in place of exactly that
///   run, so folds may finish in any order. P is ready.
/// - The merger, one at a time, takes the longest run of ready, unclaimed entries starting at the
///   head, in list order; when the head is not ready it waits for the next signal.
/// - Re-fold: while a merge runs, more than `REFOLD` ready unclaimed entries in a row behind it
///   are claimed and folded into one P.
/// - Each entry is owned by at most one task: a claim flag on the graph ([`PlMark`]).
/// - The cap: writes wait while the list holds more than `WC_CAP_GRAPHS` graphs or more than
///   `WC_CAP_VECS` entries wait unfolded (unready).
pub mod pl {
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    pub static ON: AtomicU8 = AtomicU8::new(255);
    pub static FOLDERS: AtomicU64 = AtomicU64::new(u64::MAX);
    #[must_use]
    pub fn on() -> bool {
        let m = ON.load(Relaxed);
        if m != 255 {
            return (1..=5).contains(&m);
        }
        let m = if super::wc::on() {
            match std::env::var("FALKORDB_VECTOR_PIPELINE").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("3") => 3,
                Ok("4") => 4,
                Ok("5") => 5,
                _ => 0,
            }
        } else {
            0
        };
        ON.store(m, Relaxed);
        m >= 1
    }
    /// SPIKE PL2: `FALKORDB_VECTOR_PIPELINE=2`: push with ordered merge slots. Every frozen graph
    /// is ready (a filled slot) when published; a fold runs only while more than `N` graphs a read
    /// searches (besides main and the merge's inputs) wait, over a run of ready graphs in a row of
    /// at most `P_MAX` entries; the merger pops the ready run at the head once it holds
    /// max(`MIN_FRAC` of main, `MIN_FLOOR`) entries, or after the quiet second; the cap counts
    /// every graph and every entry not yet in main.
    #[must_use]
    pub fn v2() -> bool {
        on() && matches!(ON.load(Relaxed), 2 | 3 | 4 | 5)
    }
    /// SPIKE PL3: `FALKORDB_VECTOR_PIPELINE=3`: PL2, with a merge that always takes exactly one
    /// graph (slot). A head below the minimum merge is folded with the filled slots behind it
    /// (up to the minimum, at most `P_MAX`) into one graph first; after the quiet second, a head
    /// run of one graph is merged as it is and a longer one is folded first.
    #[must_use]
    pub fn v3() -> bool {
        on() && ON.load(Relaxed) == 3
    }
    /// SPIKE PL4: `FALKORDB_VECTOR_PIPELINE=4`: PL3's slots and one-graph merge, with design B's
    /// continuous fold. One folder; each fold step takes every frozen graph waiting at its start
    /// into the open P (the oldest unsealed entry), published once per step. The open P is sealed
    /// (ready: a filled slot, never changed again) when it reaches max(`MIN_FRAC` of main,
    /// `MIN_FLOOR`) entries or `P_MAX`, or after the quiet second; the folder then opens a new P.
    /// The merger takes one sealed slot at a time, from the head, never the open P and never past
    /// an unsealed head. The cap is PL2's.
    #[must_use]
    pub fn v4() -> bool {
        on() && matches!(ON.load(Relaxed), 4 | 5)
    }
    /// SPIKE PL5: `FALKORDB_VECTOR_PIPELINE=5`: PL4, except when the open P is sealed. It is sealed
    /// at the minimum only when the merger is free and no sealed slot waits ahead of it (the
    /// merger's request): at a fold step's publish, or, when the merger goes idle, at once if no
    /// step owns it (a step in flight: when that step publishes). While the merger is busy the open
    /// P keeps growing, sealed early only at `P_MAX`. The quiet second seals it whatever its size.
    #[must_use]
    pub fn v5() -> bool {
        on() && ON.load(Relaxed) == 5
    }
    pub const N: usize = 4;
    pub const MIN_FRAC: f64 = 0.02;
    pub const CAP_FRAC: f64 = 0.10;
    /// `P_MAX` 50,000, `MIN_FLOOR` 4,096, `CAP_FLOOR` 65,536; the unit test scales them down.
    pub static P_MAX: AtomicU64 = AtomicU64::new(50_000);
    pub static MIN_FLOOR: AtomicU64 = AtomicU64::new(4096);
    pub static CAP_FLOOR: AtomicU64 = AtomicU64::new(65_536);
    #[must_use]
    pub fn p_max() -> u64 { P_MAX.load(Relaxed) }
    #[must_use]
    pub fn min_floor() -> u64 { MIN_FLOOR.load(Relaxed) }
    #[must_use]
    pub fn cap_floor() -> u64 { CAP_FLOOR.load(Relaxed) }
    fn env(
        cell: &AtomicU64,
        name: &str,
        default: u64,
    ) -> u64 {
        let m = cell.load(Relaxed);
        if m != u64::MAX {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        cell.store(m, Relaxed);
        m
    }
    #[must_use]
    pub fn folders() -> usize {
        env(&FOLDERS, "FALKORDB_VECTOR_PL_FOLDERS", 1).max(1) as usize
    }
    pub const RUN_VECS: u64 = 4096;
    pub const RUN_GRAPHS: usize = 8;
    pub const REFOLD: usize = 3;
    pub const QUIET_NS: u64 = 1_000_000_000;
    pub const TASKS: usize = 0;
    pub const REFOLDS: usize = 1;
    pub const QUIET_TASKS: usize = 2;
    pub const READY_FULL: usize = 3;
    pub const OUT_OF_ORDER: usize = 4;
    pub const HEAD_BLOCKED: usize = 5;
    pub const NS_HEAD_BLOCKED: usize = 6;
    pub const NS_CPU_REFOLD: usize = 7;
    pub const VEC_REFOLD: usize = 8;
    pub const CLAIM_FAILS: usize = 9;
    pub const DISCARDED: usize = 10;
    pub const LIST_MAX: usize = 11;
    pub const QUEUE_MAX: usize = 12;
    pub const NS_CPU_FOLD: usize = 13;
    pub const VEC_FOLD: usize = 14;
    /// SPIKE PL2: merges released by the quiet second below the minimum; times the merger was free
    /// with a ready head run below the minimum; fold runs cut by `P_MAX`.
    pub const IDLE_MERGES: usize = 15;
    pub const BELOW_MIN: usize = 16;
    pub const CUT_BY_PMAX: usize = 17;
    /// SPIKE PL3: head folds claimed; vectors a fold re-inserted from an input that was already a
    /// fold's P (second level); merger holds waiting for a head fold (count, ns, max ns); merger
    /// waits for the minimum (count, ns, max ns).
    pub const HEAD_FOLDS: usize = 18;
    pub const VEC_REINS: usize = 19;
    pub const HOLD_FOLD_N: usize = 20;
    pub const NS_HOLD_FOLD: usize = 21;
    pub const NS_HOLD_FOLD_MAX: usize = 22;
    pub const HOLD_MIN_N: usize = 23;
    pub const NS_HOLD_MIN: usize = 24;
    pub const NS_HOLD_MIN_MAX: usize = 25;
    /// SPIKE PL4: seals by reason (the minimum, `P_MAX`, the quiet second, and a lone unsealed
    /// graph already at the minimum, sealed with no fold); then the time-weighted composition of
    /// the list (graph·ns per kind, over `COMP_NS`): the merge's input, sealed slots waiting, the
    /// open P, the inputs a fold in flight claimed behind it, and frozen graphs waiting unclaimed.
    pub const SEAL_MIN: usize = 26;
    pub const SEAL_PMAX: usize = 27;
    pub const SEAL_IDLE: usize = 28;
    pub const SEAL_LONE: usize = 29;
    pub const COMP_NS: usize = 30;
    pub const G_MERGE: usize = 31;
    /// SPIKE PL5: seals on the merger's request with no step in flight (the merger went idle and
    /// the open P already held the minimum).
    pub const SEAL_ASK: usize = 36;
    const NAMES: [&str; 37] = [
        "pl_tasks", "pl_refolds", "pl_quiet_tasks", "pl_ready_full", "pl_out_of_order",
        "pl_head_blocked", "pl_ns_head_blocked", "pl_ns_cpu_refold", "pl_vec_refold",
        "pl_claim_fails", "pl_discarded", "pl_list_max", "pl_queue_max", "pl_ns_cpu_fold",
        "pl_vec_fold", "pl_idle_merges", "pl_below_min", "pl_cut_by_pmax", "pl_head_folds",
        "pl_vec_reins", "pl_hold_fold_n", "pl_ns_hold_fold", "pl_ns_hold_fold_max",
        "pl_hold_min_n", "pl_ns_hold_min", "pl_ns_hold_min_max",
        "pl_seal_min", "pl_seal_pmax", "pl_seal_idle", "pl_seal_lone", "pl_comp_ns",
        "pl_g_merge", "pl_g_sealed", "pl_g_open", "pl_g_fold", "pl_g_wait", "pl_seal_ask",
    ];
    pub static C: [AtomicU64; 37] = [const { AtomicU64::new(0) }; 37];
    /// SPIKE PL4: graphs searched per query, a histogram (the last bucket: 32 or more). Every
    /// mode, design B included.
    pub static QG: [AtomicU64; 33] = [const { AtomicU64::new(0) }; 33];
    pub fn qg(graphs: u64) {
        QG[(graphs as usize).min(32)].fetch_add(1, Relaxed);
    }
    /// SPIKE PL4: the composition last noted and when (unix ns).
    static COMP: std::sync::Mutex<(u64, [u64; 5])> = std::sync::Mutex::new((0, [0; 5]));
    /// SPIKE PL4: note the list's composition now ([merge input, sealed waiting, open P, fold
    /// inputs, waiting]); the previous one is weighted by the time since it was noted.
    pub fn comp(counts: [u64; 5]) {
        let now = super::w4::unix_ns();
        let mut g = COMP.lock().unwrap();
        if g.0 != 0 {
            let dt = now.saturating_sub(g.0);
            add(COMP_NS, dt);
            for (i, k) in g.1.iter().enumerate() {
                add(G_MERGE + i, dt * k);
            }
        }
        *g = (now, counts);
    }
    /// SPIKE PL3: since when (unix ns) the merger is free while a fold owns the head (0: not).
    pub static HOLD_FOLD_SINCE: AtomicU64 = AtomicU64::new(0);
    /// SPIKE PL3: since when the merger is free with a ready head below the minimum and not
    /// enough filled behind it to fold (0: not).
    pub static HOLD_MIN_SINCE: AtomicU64 = AtomicU64::new(0);
    pub fn hold_open(cell: &AtomicU64) {
        let _ = cell.compare_exchange(0, super::w4::unix_ns(), Relaxed, Relaxed);
    }
    /// Close a hold episode: count it, add its time, log one row (`what` = fold or min).
    pub fn hold_close(
        cell: &AtomicU64,
        what: &str,
    ) {
        let s = cell.swap(0, Relaxed);
        if s == 0 {
            return;
        }
        let now = super::w4::unix_ns();
        let ns = now.saturating_sub(s);
        let (n, t, m) = if what == "fold" {
            (HOLD_FOLD_N, NS_HOLD_FOLD, NS_HOLD_FOLD_MAX)
        } else {
            (HOLD_MIN_N, NS_HOLD_MIN, NS_HOLD_MIN_MAX)
        };
        add(n, 1);
        add(t, ns);
        max(m, ns);
        super::fc::LOG.lock().unwrap().push(format!(
            "{{\"kind\":\"plhold\",\"what\":\"{what}\",\"t_start\":{s},\"t_end\":{now},\"ns\":{ns}}}"
        ));
    }
    pub fn add(i: usize, v: u64) { C[i].fetch_add(v, Relaxed); }
    pub fn max(i: usize, v: u64) { C[i].fetch_max(v, Relaxed); }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        static QG_NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
        let qn = QG_NAMES.get_or_init(|| {
            (0..33).map(|i| &*Box::leak(format!("pl_qg_{i}").into_boxed_str())).collect()
        });
        NAMES
            .iter()
            .zip(&C)
            .map(|(n, c)| (*n, c.load(Relaxed)))
            .chain(qn.iter().zip(&QG).map(|(n, c)| (*n, c.load(Relaxed))))
            .collect()
    }
    /// Since when (unix ns) the merger is free, the head is not ready and a ready entry waits
    /// behind it; 0 when not.
    pub static BLOCKED_SINCE: AtomicU64 = AtomicU64::new(0);
    /// A merge starts: close a blocked episode.
    pub fn merge_starts() {
        hold_close(&HOLD_FOLD_SINCE, "fold");
        hold_close(&HOLD_MIN_SINCE, "min");
        let s = BLOCKED_SINCE.swap(0, Relaxed);
        if s > 0 {
            add(NS_HEAD_BLOCKED, super::w4::unix_ns().saturating_sub(s));
        }
    }
    /// The merger found the head not ready with ready work behind it.
    pub fn blocked() {
        if BLOCKED_SINCE.compare_exchange(0, super::w4::unix_ns(), Relaxed, Relaxed).is_ok() {
            add(HEAD_BLOCKED, 1);
        }
    }
}

/// SPIKE PL: a frozen graph's pipeline state, shared by every version holding it (the graph is
/// immutable; these flags are not part of it): whether a task owns it, whether the merger may take
/// it, and when it froze. A clone (a fold's copy) starts unclaimed, unready.
#[derive(Default)]
pub struct PlMark {
    pub claimed: std::sync::atomic::AtomicBool,
    pub ready: std::sync::atomic::AtomicBool,
    pub t_frozen: std::sync::atomic::AtomicU64,
    /// SPIKE PL2: the merger owns it (a merge's input), as opposed to a fold task.
    pub by_merger: std::sync::atomic::AtomicBool,
}

impl Clone for PlMark {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PlMark {
    #[must_use]
    pub fn claim(&self) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        self.claimed.compare_exchange(false, true, SeqCst, SeqCst).is_ok()
    }
    pub fn release(&self) {
        self.by_merger.store(false, std::sync::atomic::Ordering::SeqCst);
        self.claimed.store(false, std::sync::atomic::Ordering::SeqCst);
    }
    #[must_use]
    pub fn is_by_merger(&self) -> bool {
        self.by_merger.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub fn set_by_merger(&self) {
        self.by_merger.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    #[must_use]
    pub fn is_claimed(&self) -> bool {
        self.claimed.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.ready.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub fn set_ready(&self) {
        self.ready.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// SPIKE P1: early prefetch in the greedy search (`search_into`, so reads, W inserts and merge
/// inserts alike). Off by default; nothing the search decides changes, only when loads start.
///
/// Step 1, `FALKORDB_VECTOR_P1_EARLY` = depth (0 off): at each expansion, guess the next one
/// (the next unexpanded candidate), read its list, and walk its unvisited neighbours through the
/// first `depth` stages of the store chain alongside the current batch (see
/// `AttributeStore::vec_f32_staged_ahead`); the list of the guess after it is prefetched one
/// expansion earlier. Step 2, `FALKORDB_VECTOR_P1_STAMPS` = 1: prefetch the visited stamps (and
/// hops-left bytes) of a list's neighbours before checking them, and of the guess's list when
/// step 1 is on. `GRAPH.DEBUG VP1 [EARLY|STAMPS n]` sets them at run time; `VSTATS` shows how
/// often the guess was the next expansion.
pub mod p1 {
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    pub static EARLY: AtomicU8 = AtomicU8::new(255);
    pub static STAMPS: AtomicU8 = AtomicU8::new(255);
    pub const GUESSES: usize = 0;
    pub const HITS: usize = 1;
    pub const AHEAD_KEYS: usize = 2;
    pub const EXPANSIONS: usize = 3;
    const NAMES: [&str; 4] = ["p1_guesses", "p1_hits", "p1_ahead_keys", "p1_expansions"];
    pub static C: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn read(
        s: &AtomicU8,
        name: &str,
    ) -> u8 {
        let m = s.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0u8).min(254);
        s.store(m, Relaxed);
        m
    }

    #[must_use]
    pub fn early() -> u8 {
        read(&EARLY, "FALKORDB_VECTOR_P1_EARLY")
    }

    #[must_use]
    pub fn stamps() -> bool {
        read(&STAMPS, "FALKORDB_VECTOR_P1_STAMPS") != 0
    }

    pub fn add(
        i: usize,
        v: u64,
    ) {
        if v != 0 {
            C[i].fetch_add(v, Relaxed);
        }
    }

    pub fn reset() {
        for c in &C {
            c.store(0, Relaxed);
        }
    }

    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        let mut v: Vec<_> = NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect();
        v.push(("p1_early", u64::from(early())));
        v.push(("p1_stamps", u64::from(stamps())));
        v
    }
}

/// SPIKE G2: a DIAGNOSTIC FLAT COPY of the vectors. A CONTROL, NEVER OURS: the design keeps no
/// copy of the vectors ("we will not have contiguous arrays"); this exists only to break the
/// store chain on purpose and see what the reads cost without it.
///
/// `GRAPH.DEBUG VFLAT n` (or env `FALKORDB_G2_FLAT`): 0 off (ours, the store); 1 the query's
/// distances read the flat copy only, no store chain (control b); 2 the store chain is walked up
/// to the `Arc` as ours does, then the data is read from the flat copy (control b2). The copy is
/// built lazily on the first query with a mode on, from the store, for node ids
/// `0..FALKORDB_G2_FLAT_N` (default 1,000,000); one index per server (spike only). Only the
/// query path's `score_batch` uses it, and it ignores P1's guessed-expansion keys: run it with
/// `VP1 EARLY 0`.
pub mod g2 {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use crate::graph::attribute_store::AttributeStore;

    pub static MODE: AtomicU8 = AtomicU8::new(255);

    pub struct Flat {
        pub d: usize,
        pub data: Vec<f32>,
        pub present: Vec<bool>,
    }

    static FLAT: OnceLock<Flat> = OnceLock::new();
    static BUILD: Mutex<()> = Mutex::new(());

    #[must_use]
    pub fn mode() -> u8 {
        let m = MODE.load(Relaxed);
        if m != 255 {
            return m;
        }
        let m = std::env::var("FALKORDB_G2_FLAT").ok().and_then(|v| v.parse().ok()).unwrap_or(0u8).min(2);
        MODE.store(m, Relaxed);
        m
    }

    #[must_use]
    pub fn built() -> bool {
        FLAT.get().is_some()
    }

    pub fn flat(
        store: &AttributeStore,
        attr: u16,
        d: usize,
    ) -> &'static Flat {
        if let Some(f) = FLAT.get() {
            return f;
        }
        let _g = BUILD.lock().unwrap();
        FLAT.get_or_init(|| {
            let n: usize = std::env::var("FALKORDB_G2_FLAT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
            let mut data = vec![0f32; n * d];
            let mut present = vec![false; n];
            for k in 0..n {
                if let Some(v) = store.vec_f32(k as u64, attr)
                    && v.len() == d
                {
                    data[k * d..(k + 1) * d].copy_from_slice(v);
                    present[k] = true;
                }
            }
            eprintln!("G2 CONTROL: flat copy built, {} of {n} ids present, d {d}", present.iter().filter(|x| **x).count());
            Flat { d, data, present }
        })
    }

    impl Flat {
        #[inline]
        #[must_use]
        pub fn ptr(
            &self,
            key: u64,
        ) -> *const f32 {
            let k = key as usize;
            if k < self.present.len() && self.present[k] {
                self.data[k * self.d..].as_ptr()
            } else {
                std::ptr::null()
            }
        }
    }
}

/// SPIKE VS1 (#4030): a PROTOTYPE of a vector store separate from the attribute store (decision
/// 20's idea), to measure its reads and writes against the attribute store's (changes 1 and 2)
/// and the flat copy. Never ours as is.
///
/// Vectors of one attribute by entity id, in pages of `per` consecutive ids holding 4 KB of data
/// (`per` = 4096 / the vector's padded bytes, at least 1). Each vector is padded to whole 64-byte
/// lines and a page's data is 64-byte aligned, so a d128 vector is 8 lines, as with change 1. A
/// page is one std `Arc<[Line]>`: a lifetime per page, no count per vector. A directory holds
/// `DIR` page pointers and their presence bits; the root is an `Arc<Vec<..>>` of directories. A
/// snapshot is a clone (one `Arc` bump); a write copies the root, the directory and the page on
/// its path when a snapshot shares them, as the attribute store's blocks are copied.
///
/// `g2::MODE` 3 makes the query path's `score_batch` read from it: built lazily from the store
/// for ids `0..FALKORDB_G2_FLAT_N` (default 1,000,000), like the flat copy.
pub mod vs1 {
    use std::sync::{Arc, Mutex, OnceLock};

    use crate::graph::attribute_store::{AttributeStore, prefetch};

    /// Pages per directory.
    pub const DIR: usize = 256;
    /// Data bytes per page.
    pub const PAGE_DATA: usize = 4096;

    /// One cache line of floats.
    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct Line(pub [f32; 16]);

    #[derive(Clone)]
    pub struct Dir {
        pages: [Option<Arc<[Line]>>; DIR],
        pres: [u64; DIR],
    }

    impl Default for Dir {
        fn default() -> Self {
            Self {
                pages: std::array::from_fn(|_| None),
                pres: [0; DIR],
            }
        }
    }

    #[derive(Clone)]
    pub struct VecStore {
        pub d: usize,
        /// Lines per vector.
        pub lpv: usize,
        /// Vectors per page.
        pub per: usize,
        root: Arc<Vec<Option<Arc<Dir>>>>,
        pub len: usize,
    }

    impl VecStore {
        #[must_use]
        pub fn new(d: usize) -> Self {
            let lpv = d.div_ceil(16);
            let per = (PAGE_DATA / (lpv * 64)).clamp(1, 64);
            Self {
                d,
                lpv,
                per,
                root: Arc::new(Vec::new()),
                len: 0,
            }
        }

        #[inline]
        const fn at(
            &self,
            k: usize,
        ) -> (usize, usize, usize) {
            let pi = k / self.per;
            (pi / DIR, pi % DIR, k % self.per)
        }

        /// The data of `key`, if present.
        #[must_use]
        pub fn get(
            &self,
            key: u64,
        ) -> Option<&[f32]> {
            let (di, j, s) = self.at(key as usize);
            let dir = self.root.get(di)?.as_deref()?;
            if (dir.pres[j] >> s) & 1 == 0 {
                return None;
            }
            let p = dir.pages[j].as_deref()?;
            let lines = &p[s * self.lpv..(s + 1) * self.lpv];
            // SAFETY: a `Line` is 16 `f32`s and nothing else (64 bytes, align 64).
            let fl = unsafe { std::slice::from_raw_parts(lines.as_ptr().cast::<f32>(), self.lpv * 16) };
            Some(&fl[..self.d])
        }

        /// Data pointers of `keys` (null where absent), in two stages like the attribute store's
        /// staged fetch: each key's directory slot is prefetched; then its page pointer is read
        /// and the vector's lines prefetched.
        #[inline]
        pub fn staged(
            &self,
            keys: &[u64],
            out: &mut [*const f32; 32],
        ) {
            let n = keys.len();
            let mut dirs: [Option<&Dir>; 32] = [None; 32];
            let mut js = [0usize; 32];
            let mut ss = [0usize; 32];
            for i in 0..n {
                let (di, j, s) = self.at(keys[i] as usize);
                js[i] = j;
                ss[i] = s;
                dirs[i] = self.root.get(di).and_then(Option::as_deref);
                if let Some(dir) = dirs[i] {
                    prefetch(std::ptr::from_ref(&dir.pages[j]).cast());
                    prefetch(std::ptr::from_ref(&dir.pres[j]).cast());
                }
            }
            for i in 0..n {
                out[i] = std::ptr::null();
                let Some(dir) = dirs[i] else { continue };
                if (dir.pres[js[i]] >> ss[i]) & 1 == 0 {
                    continue;
                }
                if let Some(p) = dir.pages[js[i]].as_deref() {
                    let lines = &p[ss[i] * self.lpv..(ss[i] + 1) * self.lpv];
                    for l in lines {
                        prefetch(std::ptr::from_ref(l).cast());
                    }
                    out[i] = lines.as_ptr().cast();
                }
            }
        }

        /// Sets `key`'s vector, copying what a snapshot shares on its path (root, directory,
        /// page). Returns the bytes copied.
        pub fn set(
            &mut self,
            key: u64,
            v: &[f32],
        ) -> usize {
            assert_eq!(v.len(), self.d);
            let (di, j, s) = self.at(key as usize);
            let (lpv, n_lines) = (self.lpv, self.per * self.lpv);
            let mut copied = 0;
            if Arc::strong_count(&self.root) > 1 {
                copied += self.root.len() * 8;
            }
            let root = Arc::make_mut(&mut self.root);
            if root.len() <= di {
                root.resize(di + 1, None);
            }
            let slot = root[di].get_or_insert_with(|| Arc::new(Dir::default()));
            if Arc::strong_count(slot) > 1 {
                copied += std::mem::size_of::<Dir>();
            }
            let dir = Arc::make_mut(slot);
            let page = dir.pages[j].get_or_insert_with(|| Arc::from(vec![Line([0.0; 16]); n_lines]));
            if Arc::get_mut(page).is_none() {
                copied += n_lines * 64;
                let fresh: Arc<[Line]> = Arc::from(&page[..]);
                *page = fresh;
            }
            let lines = &mut Arc::get_mut(page).expect("unique after the copy")[s * lpv..(s + 1) * lpv];
            for (li, l) in lines.iter_mut().enumerate() {
                let a = li * 16;
                let b = (a + 16).min(v.len());
                l.0 = [0.0; 16];
                l.0[..b - a].copy_from_slice(&v[a..b]);
            }
            let added = (dir.pres[j] >> s) & 1 == 0;
            dir.pres[j] |= 1 << s;
            if added {
                self.len += 1;
            }
            copied
        }

        /// Heap bytes asked of the allocator: (root and directories, pages), each `Arc`'s counts
        /// included (a page's padded to its 64-byte alignment).
        #[must_use]
        pub fn heap_bytes(&self) -> (usize, usize, usize, usize) {
            let mut meta = 16 + self.root.capacity() * 8;
            let (mut pages, mut dirs, mut npages) = (0, 0, 0);
            for dir in self.root.iter().flatten() {
                dirs += 1;
                meta += 16 + std::mem::size_of::<Dir>();
                for p in dir.pages.iter().flatten() {
                    npages += 1;
                    pages += 64 + p.len() * 64;
                }
            }
            (meta, pages, dirs, npages)
        }
    }

    static STORE: OnceLock<VecStore> = OnceLock::new();
    static BUILD: Mutex<()> = Mutex::new(());

    /// The prototype store of `attr`'s vectors, built on first use (one per process, spike only).
    pub fn get(
        store: &AttributeStore,
        attr: u16,
        d: usize,
    ) -> &'static VecStore {
        if let Some(s) = STORE.get() {
            return s;
        }
        let _g = BUILD.lock().unwrap();
        STORE.get_or_init(|| {
            let n: usize = std::env::var("FALKORDB_G2_FLAT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
            let mut s = VecStore::new(d);
            for k in 0..n {
                if let Some(v) = store.vec_f32(k as u64, attr)
                    && v.len() == d
                {
                    s.set(k as u64, v);
                }
            }
            eprintln!("VS1 PROTOTYPE: store built, {} of {n} ids present, d {d}, {} per page", s.len, s.per);
            s
        })
    }
}

/// SPIKE VS2 (#4030): a vector store keyed by entity id, made of pointer leaves. Never ours as is.
///
/// root (`Arc<Vec>`, one slot per 2^21 ids) → upper directory (256) → directory (256) → leaf of
/// 32 pointers → change 1's per-vector allocation (`F32Vector`, the type the attribute store
/// holds: a leaf entry is one count of it, so a store can share the attribute store's vectors
/// with no data copy). A null pointer is "no vector"; a leaf, directory or upper exists only
/// while some id under it has one. A snapshot is a clone (one `Arc` bump); a write copies the
/// shared nodes on its path (root, upper, directory, leaf; copying a leaf takes one more count of
/// each of its vectors). A delete nulls the pointer; the vector is freed when the last version
/// holding it drops; a node left empty is dropped.
///
/// `g2::MODE` 4..=7 make `score_batch` read from one built from the attribute store's vectors
/// (ids `0..FALKORDB_G2_FLAT_N`), id k held at key k × s: 4 dense, 5 s = 4, 6 s = 100 (two
/// stages: directories resolved, leaf slot prefetched; then the pointer read and the vector's
/// lines prefetched), 7 s = 100 with the directory slot prefetched first (three stages).
pub mod vs2 {
    use std::ptr::{NonNull, null};
    use std::sync::{Arc, Mutex, OnceLock};

    use crate::graph::attribute_store::{AttributeStore, prefetch, prefetch_lines};
    use crate::runtime::f32_vector::F32Vector;
    use crate::runtime::value::Value;

    pub const FAN: usize = 256;
    pub const LEAF: usize = 32;
    /// Requested bytes of each node (`Arc` counts included).
    pub const LEAF_BYTES: usize = 16 + std::mem::size_of::<Leaf>();
    pub const DIR_BYTES: usize = 16 + std::mem::size_of::<Dir>();
    pub const UPPER_BYTES: usize = 16 + std::mem::size_of::<Upper>();

    /// jemalloc's size class of an `n`-byte request (8, 16, then multiples of 16 to 128, then
    /// four classes per doubling).
    #[must_use]
    pub const fn jclass(n: usize) -> usize {
        if n <= 8 {
            return 8;
        }
        if n <= 128 {
            return n.div_ceil(16) * 16;
        }
        let k = usize::BITS - (n - 1).leading_zeros();
        let spacing = 1usize << (k - 3);
        n.div_ceil(spacing) * spacing
    }

    pub struct Leaf {
        p: [Option<NonNull<f32>>; LEAF],
        d: u32,
        n: u32,
    }

    // SAFETY: each pointer is one count of an immutable `F32Vector`, as `F32Vector` itself.
    unsafe impl Send for Leaf {}
    unsafe impl Sync for Leaf {}

    impl Leaf {
        const fn new(d: usize) -> Self {
            Self { p: [None; LEAF], d: d as u32, n: 0 }
        }
    }

    impl Clone for Leaf {
        fn clone(&self) -> Self {
            for p in self.p.iter().flatten() {
                // SAFETY: `p` holds a count of a vector of `d` floats; one more is taken for the copy.
                let v = std::mem::ManuallyDrop::new(unsafe { F32Vector::from_raw(*p, self.d as usize) });
                let _ = (*v).clone().into_raw();
            }
            Self { p: self.p, d: self.d, n: self.n }
        }
    }

    impl Drop for Leaf {
        fn drop(&mut self) {
            for p in self.p.iter().flatten() {
                // SAFETY: this leaf's count of the vector is given back.
                drop(unsafe { F32Vector::from_raw(*p, self.d as usize) });
            }
        }
    }

    #[derive(Clone)]
    pub struct Dir {
        c: [Option<Arc<Leaf>>; FAN],
    }

    #[derive(Clone)]
    pub struct Upper {
        c: [Option<Arc<Dir>>; FAN],
    }

    impl Default for Dir {
        fn default() -> Self {
            Self { c: std::array::from_fn(|_| None) }
        }
    }

    impl Default for Upper {
        fn default() -> Self {
            Self { c: std::array::from_fn(|_| None) }
        }
    }

    #[inline]
    const fn split(key: u64) -> (usize, usize, usize, usize) {
        let k = key as usize;
        (k >> 21, (k >> 13) & 255, (k >> 5) & 255, k & 31)
    }

    /// What a store's structure holds and asks of the allocator.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct Bytes {
        pub uppers: usize,
        pub dirs: usize,
        pub leaves: usize,
        pub live: usize,
        pub root_len: usize,
        /// Requested: the root (its `Arc` and `Vec` header, and its buffer), the nodes.
        pub requested: usize,
        /// Each request rounded up to its jemalloc size class.
        pub class: usize,
    }

    #[derive(Clone)]
    pub struct VecStore2 {
        pub d: usize,
        root: Arc<Vec<Option<Arc<Upper>>>>,
        pub len: usize,
        /// The read hook's multiplier: the index's id k is key k × `spread`.
        pub spread: u64,
    }

    impl VecStore2 {
        #[must_use]
        pub fn new(d: usize) -> Self {
            Self { d, root: Arc::new(Vec::new()), len: 0, spread: 1 }
        }

        #[inline]
        fn leaf(
            &self,
            key: u64,
        ) -> Option<(&Leaf, usize)> {
            let (r, u, d, l) = split(key);
            let leaf = self.root.get(r)?.as_deref()?.c[u].as_deref()?.c[d].as_deref()?;
            Some((leaf, l))
        }

        #[must_use]
        pub fn get(
            &self,
            key: u64,
        ) -> Option<&[f32]> {
            let (leaf, l) = self.leaf(key)?;
            let p = leaf.p[l]?;
            // SAFETY: the leaf holds a count of a vector of `d` floats.
            Some(unsafe { std::slice::from_raw_parts(p.as_ptr(), self.d) })
        }

        /// Data pointers of the index's ids `nodes` (key = id × `spread`), null where absent, in two
        /// stages: the directories resolved (expected in cache) and each key's leaf slot prefetched;
        /// then the pointer read and the vector's lines prefetched.
        #[inline]
        pub fn staged(
            &self,
            nodes: &[u64],
            out: &mut [*const f32; 32],
        ) {
            let n = nodes.len();
            let mut lf: [*const Leaf; 32] = [null(); 32];
            let mut li = [0usize; 32];
            for i in 0..n {
                if let Some((leaf, l)) = self.leaf(nodes[i] * self.spread) {
                    lf[i] = leaf;
                    li[i] = l;
                    prefetch(std::ptr::from_ref(&leaf.p[l]).cast());
                }
            }
            for i in 0..n {
                out[i] = null();
                if lf[i].is_null() {
                    continue;
                }
                // SAFETY: a leaf of this store, alive while `&self` is.
                if let Some(p) = unsafe { (*lf[i]).p[li[i]] } {
                    out[i] = p.as_ptr();
                    prefetch_lines(p.as_ptr().cast(), self.d * 4);
                }
            }
        }

        /// SPIKE VE1: prefetch each key's leaf slot (the first stage of [`Self::staged`]), for
        /// keys read later.
        #[inline]
        pub fn prefetch_slots(
            &self,
            nodes: &[u64],
        ) {
            for &k in nodes {
                if let Some((leaf, l)) = self.leaf(k * self.spread) {
                    prefetch(std::ptr::from_ref(&leaf.p[l]).cast());
                }
            }
        }

        /// [`Self::staged`] with the directory slot prefetched first (three stages).
        #[inline]
        pub fn staged3(
            &self,
            nodes: &[u64],
            out: &mut [*const f32; 32],
        ) {
            let n = nodes.len();
            let mut dr: [*const Dir; 32] = [null(); 32];
            let mut di = [0usize; 32];
            let mut li = [0usize; 32];
            for i in 0..n {
                let (r, u, d, l) = split(nodes[i] * self.spread);
                if let Some(dir) = self.root.get(r).and_then(Option::as_deref).and_then(|up| up.c[u].as_deref()) {
                    dr[i] = dir;
                    di[i] = d;
                    li[i] = l;
                    prefetch(std::ptr::from_ref(&dir.c[d]).cast());
                }
            }
            let mut lf: [*const Leaf; 32] = [null(); 32];
            for i in 0..n {
                if dr[i].is_null() {
                    continue;
                }
                // SAFETY: a directory of this store, alive while `&self` is.
                if let Some(leaf) = unsafe { (*dr[i]).c[di[i]].as_deref() } {
                    lf[i] = leaf;
                    prefetch(std::ptr::from_ref(&leaf.p[li[i]]).cast());
                }
            }
            for i in 0..n {
                out[i] = null();
                if lf[i].is_null() {
                    continue;
                }
                // SAFETY: as above.
                if let Some(p) = unsafe { (*lf[i]).p[li[i]] } {
                    out[i] = p.as_ptr();
                    prefetch_lines(p.as_ptr().cast(), self.d * 4);
                }
            }
        }

        /// The leaf of `key`, writable: the root, upper, directory and leaf are copied when a
        /// snapshot shares them, created when missing. Adds the requested bytes copied.
        fn leaf_mut(
            &mut self,
            key: u64,
            copied: &mut usize,
        ) -> (&mut Leaf, usize) {
            let (r, u, d, l) = split(key);
            if Arc::strong_count(&self.root) > 1 {
                *copied += 16 + 24 + self.root.len() * 8;
            }
            let root = Arc::make_mut(&mut self.root);
            if root.len() <= r {
                root.resize(r + 1, None);
            }
            let up = root[r].get_or_insert_with(|| Arc::new(Upper::default()));
            if Arc::strong_count(up) > 1 {
                *copied += UPPER_BYTES;
            }
            let up = Arc::make_mut(up);
            let dir = up.c[u].get_or_insert_with(|| Arc::new(Dir::default()));
            if Arc::strong_count(dir) > 1 {
                *copied += DIR_BYTES;
            }
            let dir = Arc::make_mut(dir);
            let dd = self.d;
            let leaf = dir.c[d].get_or_insert_with(|| Arc::new(Leaf::new(dd)));
            if Arc::strong_count(leaf) > 1 {
                *copied += LEAF_BYTES;
            }
            (Arc::make_mut(leaf), l)
        }

        /// Sets `key`'s vector to `v` (this store takes the holder). Returns the bytes copied.
        pub fn set(
            &mut self,
            key: u64,
            v: F32Vector,
        ) -> usize {
            assert_eq!(v.len(), self.d);
            let d = self.d;
            let mut copied = 0;
            let added = {
                let (leaf, l) = self.leaf_mut(key, &mut copied);
                match leaf.p[l].replace(v.into_raw()) {
                    Some(old) => {
                        // SAFETY: the old pointer was this leaf's count, given back.
                        drop(unsafe { F32Vector::from_raw(old, d) });
                        false
                    }
                    None => {
                        leaf.n += 1;
                        true
                    }
                }
            };
            if added {
                self.len += 1;
            }
            copied
        }

        /// Deletes `key`'s vector: its pointer nulled in this version's copy of the path; a leaf,
        /// directory or upper left empty is dropped (a leaf about to empty is not copied first).
        /// Returns (whether it had one, the bytes copied).
        pub fn remove(
            &mut self,
            key: u64,
        ) -> (bool, usize) {
            let Some((leaf, l)) = self.leaf(key) else { return (false, 0) };
            if leaf.p[l].is_none() {
                return (false, 0);
            }
            let last = leaf.n == 1;
            let (r, u, d, _) = split(key);
            let mut copied = 0;
            if last {
                if Arc::strong_count(&self.root) > 1 {
                    copied += 16 + 24 + self.root.len() * 8;
                }
                let root = Arc::make_mut(&mut self.root);
                let upa = root[r].as_mut().expect("on the path");
                if Arc::strong_count(upa) > 1 {
                    copied += UPPER_BYTES;
                }
                let up = Arc::make_mut(upa);
                let dira = up.c[u].as_mut().expect("on the path");
                if Arc::strong_count(dira) > 1 {
                    copied += DIR_BYTES;
                }
                let dir = Arc::make_mut(dira);
                dir.c[d] = None;
                if dir.c.iter().all(Option::is_none) {
                    up.c[u] = None;
                    if up.c.iter().all(Option::is_none) {
                        root[r] = None;
                        while matches!(root.last(), Some(None)) {
                            root.pop();
                        }
                    }
                }
            } else {
                let dd = self.d;
                let (leaf, l) = self.leaf_mut(key, &mut copied);
                let old = leaf.p[l].take().expect("present");
                leaf.n -= 1;
                // SAFETY: this leaf's count, given back.
                drop(unsafe { F32Vector::from_raw(old, dd) });
            }
            self.len -= 1;
            (true, copied)
        }

        /// The structure's nodes and bytes (the vectors not included), and its invariants
        /// checked: every leaf's count matches its pointers and is not zero, no directory or upper
        /// is empty, the live count matches `len`.
        #[must_use]
        pub fn bytes(&self) -> Bytes {
            let rb = (16 + 24, self.root.capacity() * 8);
            let mut b = Bytes {
                root_len: self.root.len(),
                requested: rb.0 + rb.1,
                class: jclass(rb.0) + if rb.1 > 0 { jclass(rb.1) } else { 0 },
                ..Bytes::default()
            };
            for up in self.root.iter().flatten() {
                b.uppers += 1;
                let mut any_dir = false;
                for dir in up.c.iter().flatten() {
                    any_dir = true;
                    b.dirs += 1;
                    let mut any_leaf = false;
                    for leaf in dir.c.iter().flatten() {
                        any_leaf = true;
                        b.leaves += 1;
                        let n = leaf.p.iter().flatten().count();
                        assert!(n > 0 && n == leaf.n as usize, "leaf count {n} / {}", leaf.n);
                        b.live += n;
                    }
                    assert!(any_leaf, "an empty directory was kept");
                }
                assert!(any_dir, "an empty upper was kept");
            }
            assert_eq!(b.live, self.len, "live count");
            b.requested += b.uppers * UPPER_BYTES + b.dirs * DIR_BYTES + b.leaves * LEAF_BYTES;
            b.class += b.uppers * jclass(UPPER_BYTES) + b.dirs * jclass(DIR_BYTES) + b.leaves * jclass(LEAF_BYTES);
            b
        }

        /// Every (key, vector) held, in key order.
        #[must_use]
        pub fn entries(&self) -> Vec<(u64, F32Vector)> {
            let mut out = Vec::with_capacity(self.len);
            for (r, up) in self.root.iter().enumerate() {
                let Some(up) = up else { continue };
                for (u, dir) in up.c.iter().enumerate() {
                    let Some(dir) = dir else { continue };
                    for (d, leaf) in dir.c.iter().enumerate() {
                        let Some(leaf) = leaf else { continue };
                        for (l, p) in leaf.p.iter().enumerate() {
                            if let Some(p) = p {
                                // SAFETY: a count of a vector of `d` floats, cloned.
                                let v = std::mem::ManuallyDrop::new(unsafe { F32Vector::from_raw(*p, self.d) });
                                out.push((((r << 21) | (u << 13) | (d << 5) | l) as u64, (*v).clone()));
                            }
                        }
                    }
                }
            }
            out
        }
    }

    static STORES: [OnceLock<VecStore2>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    static BUILD: Mutex<()> = Mutex::new(());

    /// The store of `attr`'s vectors with id k at key k × `spread` (1, 4 or 100), built on first use
    /// from the attribute store's own vectors (clones: no data copied).
    pub fn get(
        store: &AttributeStore,
        attr: u16,
        d: usize,
        spread: u64,
    ) -> &'static VecStore2 {
        let i = match spread {
            1 => 0,
            4 => 1,
            100 => 2,
            _ => panic!("VS2 spread 1, 4 or 100"),
        };
        if let Some(s) = STORES[i].get() {
            return s;
        }
        let _g = BUILD.lock().unwrap();
        STORES[i].get_or_init(|| {
            let n: usize = std::env::var("FALKORDB_G2_FLAT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
            let mut s = VecStore2::new(d);
            s.spread = spread;
            for k in 0..n as u64 {
                if let Some(Value::VecF32(v)) = store.get_attr_by_idx(k, attr)
                    && v.len() == d
                {
                    s.set(k * spread, v);
                }
            }
            eprintln!("VS2: store built, spread {spread}, {} of {n} ids present, d {d}", s.len);
            s
        })
    }
}

/// SPIKE GB1 (#4030): the search's link reads from a GraphBLAS matrix, against the record blocks
/// (GraphBLAS matrices for the links were rejected 12-05; design review 1 asked to try them).
/// Never ours as is. Only the graph whose records root is `OWNER` reads from it, in
/// `search_into`, at each expansion, by `MODE`: 0 the record blocks (today); 1 the matrix through
/// `GxB_rowIterator_seekRow`, `getColIndex` and `nextCol`, through the FFI, one iterator attached
/// per search; 2 the matrix's own arrays (Ap, Aj), unloaded once from a copy into a container and
/// read directly (the ceiling without the per-row API); 3 a plain Rust CSR. A dead node's links
/// and P1's guessed expansion still read the records: run it with no deletes and
/// `FALKORDB_VECTOR_P1_EARLY=0`.
pub mod gb1 {
    use std::cell::Cell;
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

    use crate::graph::graphblas::{
        GrB_Info, GrB_Matrix, GxB_Iterator, GxB_Iterator_new, GxB_rowIterator_attach,
        GxB_rowIterator_getColIndex, GxB_rowIterator_nextCol, GxB_rowIterator_seekRow,
    };

    pub static MODE: AtomicU8 = AtomicU8::new(0);
    pub static OWNER: AtomicUsize = AtomicUsize::new(0);

    /// One of the matrix's index arrays, at the width GraphBLAS chose.
    #[derive(Clone, Copy)]
    pub enum Arr {
        U32(&'static [u32]),
        U64(&'static [u64]),
    }

    impl Arr {
        #[inline]
        #[must_use]
        pub fn at(
            self,
            k: usize,
        ) -> usize {
            match self {
                Self::U32(a) => a[k] as usize,
                Self::U64(a) => a[k] as usize,
            }
        }
    }

    pub struct Forms {
        /// The matrix (B): complete, no pending work, only read once set.
        pub a: GrB_Matrix,
        /// Its arrays, from a copy (C).
        pub ap: Arr,
        pub aj: Arr,
        /// The plain Rust CSR (A0).
        pub csr_p: Vec<u32>,
        pub csr_j: Vec<u32>,
    }

    // SAFETY: the matrix and the arrays are complete before `FORMS` is set and only read after.
    unsafe impl Send for Forms {}
    unsafe impl Sync for Forms {}

    pub static FORMS: OnceLock<Forms> = OnceLock::new();

    thread_local! {
        static IT: Cell<GxB_Iterator> = const { Cell::new(null_mut()) };
    }

    /// The forms and the mode for the graph whose records root is `root`: none unless it is the
    /// owner and a mode is set.
    #[inline]
    pub fn for_graph(root: usize) -> Option<(&'static Forms, u8)> {
        let m = MODE.load(Relaxed);
        if m != 0 && OWNER.load(Relaxed) == root { FORMS.get().map(|f| (f, m)) } else { None }
    }

    /// This thread's iterator, attached to the matrix (once per search).
    pub fn attach(f: &Forms) -> GxB_Iterator {
        IT.with(|c| {
            let mut it = c.get();
            unsafe {
                if it.is_null() {
                    assert_eq!(GxB_Iterator_new(&raw mut it), GrB_Info::GrB_SUCCESS);
                    c.set(it);
                }
                assert_eq!(GxB_rowIterator_attach(it, f.a, null_mut()), GrB_Info::GrB_SUCCESS, "row iterator attach");
            }
            it
        })
    }

    /// Row `id`'s links in form `mode`: a slice of the form's own array, or of `buf`.
    #[inline]
    pub fn row<'a>(
        f: &'static Forms,
        mode: u8,
        it: GxB_Iterator,
        id: u32,
        buf: &'a mut Vec<u32>,
    ) -> &'a [u32] {
        let i = id as usize;
        match mode {
            1 => {
                buf.clear();
                unsafe {
                    let mut info = GxB_rowIterator_seekRow(it, u64::from(id));
                    while info == GrB_Info::GrB_SUCCESS {
                        buf.push(GxB_rowIterator_getColIndex(it) as u32);
                        info = GxB_rowIterator_nextCol(it);
                    }
                }
                buf
            }
            2 => {
                let (s, e) = (f.ap.at(i), f.ap.at(i + 1));
                match f.aj {
                    Arr::U32(j) => &j[s..e],
                    Arr::U64(j) => {
                        buf.clear();
                        buf.extend(j[s..e].iter().map(|&x| x as u32));
                        buf
                    }
                }
            }
            _ => &f.csr_j[f.csr_p[i] as usize..f.csr_p[i + 1] as usize],
        }
    }
}

/// SPIKE VL1 (#4030): rows of their own length packed inside today's blocks (GB1 found the CSR
/// layout, not GraphBLAS, read faster and took 0.55-0.59x the memory). Never ours as is.
///
/// - `PRecords<B>`: today's directory (root `Arc<Vec<..>>` -> page of 64 blocks -> block of 32
///   ids, presence bitmap, copy-on-write per block), generic over what a block holds.
/// - `CBlock` (form A1): today's records (71 slots each, by rank) plus a link count per row in the
///   block's own struct, next to the presence bits: no scan for the first empty slot.
/// - `VBlock` (form V): the rows back to back: `k + 1` u16 offsets (k rows present), padded to
///   whole u32 words, then the links as u32. A read: directory, block, rank, two offsets, links.
/// - The edit log: `Records::set` and `remove` push each edit while this thread logs (the merge's
///   and W's real edits, replayed into each form by the tests).
///
/// `MODE` makes `search_into` read the graph whose records root is `OWNER` from a form: 0 the
/// records (A), 1 A1, 2 V, 3 a plain Rust CSR (A0).
pub mod vl1 {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, OnceLock};

    use super::{BLOCK, EMPTY, FANOUT};

    /// One edit the records saw: a row written (kind 0 new, 1 one link appended, 2 replaced), a
    /// row removed, or the end of one inserted vector's edits (W only).
    pub enum Edit {
        Set(u32, Vec<u32>, u8),
        Remove(u32),
        Mark,
    }

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static LOG: RefCell<Vec<Edit>> = const { RefCell::new(Vec::new()) };
    }

    #[inline]
    #[must_use]
    pub fn logging() -> bool {
        ON.with(Cell::get)
    }

    pub fn push(e: Edit) {
        LOG.with(|l| l.borrow_mut().push(e));
    }

    pub fn start() {
        LOG.with(|l| l.borrow_mut().clear());
        ON.with(|c| c.set(true));
    }

    #[must_use]
    pub fn stop() -> Vec<Edit> {
        ON.with(|c| c.set(false));
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    /// What a block of 32 ids holds, by rank of the presence bits.
    pub trait Blk: Clone + Default {
        fn pres(&self) -> u32;
        fn set_pres(
            &mut self,
            p: u32,
        );
        /// The row at rank `r`.
        fn row(
            &self,
            r: usize,
            w: usize,
        ) -> &[u32];
        /// Write the row at rank `r` of `k` rows; `new`: insert it there.
        fn put(
            &mut self,
            r: usize,
            k: usize,
            new: bool,
            list: &[u32],
            w: usize,
        );
        /// Drop the row at rank `r` of `k` rows.
        fn del(
            &mut self,
            r: usize,
            k: usize,
            w: usize,
        );
        /// The data's bytes, by length.
        fn data_bytes(&self) -> usize;
        fn shrink(&mut self);
    }

    #[derive(Clone)]
    pub struct CBlock {
        pres: u32,
        cnt: [u8; BLOCK],
        recs: Vec<u32>,
    }

    impl Default for CBlock {
        fn default() -> Self {
            Self { pres: 0, cnt: [0; BLOCK], recs: Vec::new() }
        }
    }

    impl Blk for CBlock {
        #[inline]
        fn pres(&self) -> u32 {
            self.pres
        }

        fn set_pres(
            &mut self,
            p: u32,
        ) {
            self.pres = p;
        }

        #[inline]
        fn row(
            &self,
            r: usize,
            w: usize,
        ) -> &[u32] {
            &self.recs[r * w..r * w + self.cnt[r] as usize]
        }

        fn put(
            &mut self,
            r: usize,
            k: usize,
            new: bool,
            list: &[u32],
            w: usize,
        ) {
            if new {
                self.recs.splice(r * w..r * w, std::iter::repeat_n(EMPTY, w));
                self.cnt.copy_within(r..k, r + 1);
            }
            let rec = &mut self.recs[r * w..(r + 1) * w];
            rec[..list.len()].copy_from_slice(list);
            rec[list.len()..].fill(EMPTY);
            self.cnt[r] = list.len() as u8;
        }

        fn del(
            &mut self,
            r: usize,
            k: usize,
            w: usize,
        ) {
            self.recs.drain(r * w..(r + 1) * w);
            self.cnt.copy_within(r + 1..k, r);
            self.cnt[k - 1] = 0;
        }

        fn data_bytes(&self) -> usize {
            self.recs.len() * 4
        }

        fn shrink(&mut self) {
            self.recs.shrink_to_fit();
        }
    }

    #[derive(Clone, Default)]
    pub struct VBlock {
        pres: u32,
        /// `k + 1` u16 offsets (two per word, low half first), then the links; empty when k = 0.
        data: Vec<u32>,
    }

    impl VBlock {
        #[inline]
        fn off(
            &self,
            i: usize,
        ) -> usize {
            let w = self.data[i / 2];
            (if i % 2 == 0 { w & 0xFFFF } else { w >> 16 }) as usize
        }

        /// The `k + 1` offsets, decoded.
        fn offs(
            &self,
            k: usize,
        ) -> [usize; BLOCK + 1] {
            let mut o = [0usize; BLOCK + 1];
            if k > 0 {
                for (i, x) in o.iter_mut().enumerate().take(k + 1) {
                    *x = self.off(i);
                }
            }
            o
        }

        /// Replace the header of `h_old` words with `no[..=k2]`, encoded.
        fn write_hdr(
            &mut self,
            h_old: usize,
            no: &[usize],
            k2: usize,
        ) {
            if k2 == 0 {
                self.data.clear();
                return;
            }
            let h_new = (k2 + 2) / 2;
            // Encoded straight into place: no allocation per edit.
            let enc = |j: usize| {
                let lo = no[2 * j] as u32;
                let hi = if 2 * j + 1 <= k2 { no[2 * j + 1] as u32 } else { 0 };
                debug_assert!(lo <= 0xFFFF && hi <= 0xFFFF);
                lo | (hi << 16)
            };
            if h_new == h_old {
                for j in 0..h_new {
                    self.data[j] = enc(j);
                }
            } else {
                self.data.splice(0..h_old, (0..h_new).map(enc));
            }
        }
    }

    impl Blk for VBlock {
        #[inline]
        fn pres(&self) -> u32 {
            self.pres
        }

        fn set_pres(
            &mut self,
            p: u32,
        ) {
            self.pres = p;
        }

        #[inline]
        fn row(
            &self,
            r: usize,
            _w: usize,
        ) -> &[u32] {
            let h = (self.pres.count_ones() as usize + 2) / 2;
            &self.data[h + self.off(r)..h + self.off(r + 1)]
        }

        fn put(
            &mut self,
            r: usize,
            k: usize,
            new: bool,
            list: &[u32],
            _w: usize,
        ) {
            let off = self.offs(k);
            let h_old = if k == 0 { 0 } else { (k + 2) / 2 };
            let (s, e) = if new { (off[r], off[r]) } else { (off[r], off[r + 1]) };
            self.data.splice(h_old + s..h_old + e, list.iter().copied());
            let len = list.len();
            let mut no = [0usize; BLOCK + 2];
            no[..=r].copy_from_slice(&off[..=r]);
            let k2 = if new {
                for i in r..=k {
                    no[i + 1] = off[i] + len;
                }
                k + 1
            } else {
                for i in r + 1..=k {
                    no[i] = off[i] + len - (e - s);
                }
                k
            };
            self.write_hdr(h_old, &no, k2);
        }

        fn del(
            &mut self,
            r: usize,
            k: usize,
            _w: usize,
        ) {
            let off = self.offs(k);
            let h_old = (k + 2) / 2;
            let (s, e) = (off[r], off[r + 1]);
            self.data.drain(h_old + s..h_old + e);
            let mut no = [0usize; BLOCK + 2];
            no[..=r].copy_from_slice(&off[..=r]);
            for i in r..k {
                no[i] = off[i + 1] - (e - s);
            }
            self.write_hdr(h_old, &no, k - 1);
        }

        fn data_bytes(&self) -> usize {
            self.data.len() * 4
        }

        fn shrink(&mut self) {
            self.data.shrink_to_fit();
        }
    }

    #[derive(Clone)]
    pub struct PDir<B> {
        blocks: [Option<Arc<B>>; FANOUT],
    }

    impl<B> Default for PDir<B> {
        fn default() -> Self {
            Self { blocks: std::array::from_fn(|_| None) }
        }
    }

    /// Today's directory over blocks of `B`, with what copy-on-write copied (blocks; bytes of
    /// block data plus 8, as `Records` counts them, and of directory pages and the root).
    #[derive(Clone)]
    pub struct PRecords<B> {
        pub w: usize,
        root: Arc<Vec<Option<Arc<PDir<B>>>>>,
        pub count: usize,
        pub copied_blocks: u64,
        pub copied_bytes: u64,
    }

    impl<B: Blk> PRecords<B> {
        #[must_use]
        pub fn new(w: usize) -> Self {
            Self { w, root: Arc::new(Vec::new()), count: 0, copied_blocks: 0, copied_bytes: 0 }
        }

        #[inline]
        fn block(
            &self,
            bi: usize,
        ) -> Option<&B> {
            self.root.get(bi / FANOUT)?.as_ref()?.blocks[bi % FANOUT].as_deref()
        }

        #[inline]
        #[must_use]
        pub fn get(
            &self,
            id: u32,
        ) -> Option<&[u32]> {
            let i = id as usize;
            let b = self.block(i / BLOCK)?;
            let s = i % BLOCK;
            let p = b.pres();
            if (p >> s) & 1 == 0 {
                return None;
            }
            let r = (p & ((1u32 << s) - 1)).count_ones() as usize;
            Some(b.row(r, self.w))
        }

        fn block_mut(
            &mut self,
            bi: usize,
        ) -> &mut B {
            let (ri, pi) = (bi / FANOUT, bi % FANOUT);
            if Arc::strong_count(&self.root) > 1 {
                self.copied_bytes += (self.root.len() * 8) as u64;
            }
            let root = Arc::make_mut(&mut self.root);
            if root.len() <= ri {
                root.resize(ri + 1, None);
            }
            let dp = root[ri].get_or_insert_with(|| Arc::new(PDir::default()));
            if Arc::strong_count(dp) > 1 {
                self.copied_bytes += (FANOUT * 8) as u64;
            }
            let dp = Arc::make_mut(dp);
            let b = dp.blocks[pi].get_or_insert_with(|| Arc::new(B::default()));
            if Arc::strong_count(b) > 1 {
                self.copied_blocks += 1;
                self.copied_bytes += (b.data_bytes() + 8) as u64;
            }
            Arc::make_mut(b)
        }

        pub fn set(
            &mut self,
            id: u32,
            list: &[u32],
        ) {
            let i = id as usize;
            let s = i % BLOCK;
            let w = self.w;
            let b = self.block_mut(i / BLOCK);
            let p = b.pres();
            let r = (p & ((1u32 << s) - 1)).count_ones() as usize;
            let new = (p >> s) & 1 == 0;
            b.put(r, p.count_ones() as usize, new, list, w);
            if new {
                b.set_pres(p | (1 << s));
                self.count += 1;
            }
        }

        pub fn remove(
            &mut self,
            id: u32,
        ) -> bool {
            if self.get(id).is_none() {
                return false;
            }
            let i = id as usize;
            let s = i % BLOCK;
            let w = self.w;
            let b = self.block_mut(i / BLOCK);
            let p = b.pres();
            let r = (p & ((1u32 << s) - 1)).count_ones() as usize;
            b.del(r, p.count_ones() as usize, w);
            b.set_pres(p & !(1 << s));
            self.count -= 1;
            true
        }

        /// Every block's data trimmed to its length (a fresh build, nothing shared).
        pub fn shrink(&mut self) {
            for p in Arc::make_mut(&mut self.root).iter_mut().flatten() {
                for b in Arc::make_mut(p).blocks.iter_mut().flatten() {
                    Arc::make_mut(b).shrink();
                }
            }
        }

        /// Bytes by length: the root's pointers, each directory page (its `Arc` counts and
        /// pointers), each block (its `Arc` counts, its struct and its data).
        #[must_use]
        pub fn bytes(&self) -> (usize, usize, usize) {
            let (mut dirs, mut blocks, mut data) = (self.root.len() * 8, 0, 0);
            for p in self.root.iter().flatten() {
                dirs += 16 + FANOUT * 8;
                for b in p.blocks.iter().flatten() {
                    blocks += 16 + std::mem::size_of::<B>();
                    data += b.data_bytes();
                }
            }
            (dirs, blocks, data)
        }
    }

    pub struct Forms {
        pub a1: PRecords<CBlock>,
        pub v: PRecords<VBlock>,
        pub csr_p: Vec<u32>,
        pub csr_j: Vec<u32>,
    }

    pub static FORMS: OnceLock<Forms> = OnceLock::new();
    pub static MODE: AtomicU8 = AtomicU8::new(0);
    pub static OWNER: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    pub fn for_graph(root: usize) -> Option<(&'static Forms, u8)> {
        let m = MODE.load(Relaxed);
        if m != 0 && OWNER.load(Relaxed) == root { FORMS.get().map(|f| (f, m)) } else { None }
    }

    #[inline]
    #[must_use]
    pub fn row(
        f: &'static Forms,
        mode: u8,
        id: u32,
    ) -> &'static [u32] {
        match mode {
            1 => f.a1.get(id).unwrap_or(&[]),
            2 => f.v.get(id).unwrap_or(&[]),
            _ => {
                let i = id as usize;
                &f.csr_j[f.csr_p[i] as usize..f.csr_p[i + 1] as usize]
            }
        }
    }
}

const EMPTY: u32 = u32::MAX;

/// SPIKE B1 switch: 0 = one vector at a time (today), 1 = batched insert with the batch's own
/// candidates, 2 = batched without them. 255 = not read yet (env `FALKORDB_VECTOR_BATCH`).
/// `GRAPH.DEBUG VBATCH n` sets it at run time.
pub static BATCH_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

#[must_use]
pub fn batch_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let m = BATCH_MODE.load(Relaxed);
    if m != 255 {
        return m;
    }
    let m = std::env::var("FALKORDB_VECTOR_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    BATCH_MODE.store(m, Relaxed);
    m
}
/// SPIKE D1 switch (env `FALKORDB_VECTOR_DUP`, default 0 = today): the most copies of one vector
/// (candidates at distance 0 from each other) a pruned list may hold. 0 keeps one per list and
/// breaks ties by id; n > 0 admits up to n and breaks ties among equal distances by a hash of
/// (id, node), so different nodes pick different copies. `GRAPH.DEBUG`-free: read once.
pub static DUP_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

#[must_use]
pub fn dup_cap() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let m = DUP_CAP.load(Relaxed);
    if m != usize::MAX {
        return m;
    }
    let m = std::env::var("FALKORDB_VECTOR_DUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    DUP_CAP.store(m, Relaxed);
    m
}

/// SPIKE D2 switch (env `FALKORDB_VECTOR_GUARD`, default 1 = today): 2 = the writer's guard always
/// finds a place for a node a prune left with no incoming link (nearest candidate with room, else
/// evict a link whose target keeps another incoming link).
pub static GUARD_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

#[must_use]
pub fn guard_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let m = GUARD_MODE.load(Relaxed);
    if m != 255 {
        return m;
    }
    let m = std::env::var("FALKORDB_VECTOR_GUARD").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    GUARD_MODE.store(m, Relaxed);
    m
}

/// SPIKE W3a switch: how a deleted node's links are followed. 0 = skip (P0: a dead neighbour is
/// ignored), 1 = one hop (a dead neighbour is passed through: its live neighbours are scored and
/// pooled, it never is), 2 = two hops (a dead neighbour of a dead one is passed through too).
/// SPIKE T3: 255 = no hop limit. 254 = not read yet (env `FALKORDB_VECTOR_DEAD`, default 1).
/// `GRAPH.DEBUG VDEAD n` sets it.
pub static DEAD_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(254);

/// SPIKE D5 switches, read once from the environment: `FALKORDB_VECTOR_WALK` (1 = the merge walks
/// main' from the entry and links every live node it did not reach; default 0) and
/// `FALKORDB_VECTOR_REPASS` (1 = a dead node reached again with more hops left is passed again).
pub static WALK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub static REPASS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

fn env_switch(
    s: &std::sync::atomic::AtomicU8,
    name: &str,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let m = s.load(Relaxed);
    if m != 255 {
        return m != 0;
    }
    let m = std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0u8);
    s.store(m, Relaxed);
    m != 0
}

#[must_use]
pub fn walk_on() -> bool {
    env_switch(&WALK, "FALKORDB_VECTOR_WALK")
}

#[must_use]
pub fn repass_on() -> bool {
    env_switch(&REPASS, "FALKORDB_VECTOR_REPASS")
}

#[must_use]
pub fn dead_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let m = DEAD_MODE.load(Relaxed);
    if m != 254 {
        return m;
    }
    let m = std::env::var("FALKORDB_VECTOR_DEAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    DEAD_MODE.store(m, Relaxed);
    m
}

/// SPIKE W3b switch, read when an index is created (env `FALKORDB_VECTOR_TOMB`, default 0):
/// false = (a) one dead bitmap per graph, true = (b) tombstones kept in W and frozen with it.
#[must_use]
pub fn tomb_mode_env() -> bool {
    std::env::var("FALKORDB_VECTOR_TOMB").is_ok_and(|v| v == "1")
}

/// SPIKE W3b switch (env `FALKORDB_VECTOR_GHOST`, default 1): when an insert overwrites the
/// record of the same id in W (reissue or update), 1 = keep the old record as a ghost under the
/// same id, passed through like a dead record (links that pointed at the old node still lead to
/// its old neighbours); 0 = drop it. Both keep the old targets left with no incoming link in the
/// new record (room permitting).
pub static GHOST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

#[must_use]
pub fn ghost_mode() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let m = GHOST_MODE.load(Relaxed);
    if m != 255 {
        return m == 1;
    }
    let m = std::env::var("FALKORDB_VECTOR_GHOST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    GHOST_MODE.store(m, Relaxed);
    m == 1
}

/// SPIKE T1 switch: the merge's delete step (env `FALKORDB_VECTOR_DELSTEP`, default `A` = today).
/// `A` full re-prune; `B` drop dead links only; `C<c>` IP-DiskANN's rule (c closest replacements
/// on both sides, prune only on overflow); `D<pct>` drop everywhere, full re-prune only where the
/// live degree fell below pct% of the degree at the node's last full prune. Encoded as
/// `arm << 16 | param`; 0 = not read yet.
pub static DELSTEP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// SPIKE T1: record each node's degree at its last full prune (needed by arm D). Off by default.
pub static PDEG_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SPIKE T1: parse `A`, `B`, `C3`, `D75` into `arm << 16 | param`.
#[must_use]
pub fn delstep_code(s: &str) -> u32 {
    let arm = s.as_bytes().first().copied().unwrap_or(b'A');
    if arm == b'C' {
        // SPIKE T1b: `C3` (batched, prune above the width), `C3/64` (prune above R), `C3u`
        // (T1's unbatched code). Low 8 bits c, 0x100 prune above R, 0x200 unbatched.
        let digits: String = s[1..].chars().take_while(char::is_ascii_digit).collect();
        let c: u32 = digits.parse().unwrap_or(0).min(255);
        let rest = &s[1 + digits.len()..];
        let mut f = 0;
        if rest.contains("/64") || rest.contains("/r") {
            f |= 0x100;
        }
        if rest.contains('u') {
            f |= 0x200;
        }
        if rest.contains('f') {
            f |= 0x400;
        }
        // SPIKE T1c: `C3p`, C3f's code, then every list C3 added a link to is RobustPruned (to R)
        // over its own live links plus its additions.
        if rest.contains('p') {
            f |= 0x400 | 0x800;
        }
        return (u32::from(arm) << 16) | f | c;
    }
    let p: u32 = s.get(1..).and_then(|x| x.parse().ok()).unwrap_or(0);
    match arm {
        b'B' | b'C' | b'D' => (u32::from(arm) << 16) | p,
        _ => u32::from(b'A') << 16,
    }
}

/// SPIKE T1: (arm byte, param).
#[must_use]
pub fn delstep() -> (u8, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let tl = DELSTEP_TL.with(std::cell::Cell::get);
    if tl != 0 {
        return ((tl >> 16) as u8, tl & 0xFFFF);
    }
    let mut m = DELSTEP.load(Relaxed);
    if m == 0 {
        m = delstep_code(&std::env::var("FALKORDB_VECTOR_DELSTEP").unwrap_or_default());
        if m >> 16 == u32::from(b'D') {
            PDEG_ON.store(true, Relaxed);
        }
        DELSTEP.store(m, Relaxed);
    }
    ((m >> 16) as u8, m & 0xFFFF)
}

thread_local! {
    /// SPIKE T1: distances computed by `pool_batch`, `robust_prune` and the delete step's arm C
    /// on this thread (`par_map` adds its workers' counts to the caller's).
    static MDIST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// SPIKE T1: this thread's arm, overriding `DELSTEP` (0 = none; tests running arms in parallel).
    pub static DELSTEP_TL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// SPIKE T3: dead nodes passed through (their links expanded) by searches on this thread.
    pub static T3_PASSED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn mdist_add(n: u64) {
    MDIST.with(|c| c.set(c.get() + n));
}

#[must_use]
pub fn mdist() -> u64 {
    MDIST.with(std::cell::Cell::get)
}

/// Entries per page of a [`CowVec`].
const COW_PAGE: usize = 1024;
/// Ids per record block.
const BLOCK: usize = 32;
/// Blocks per directory page.
const FANOUT: usize = 64;

/// The index's settings, from `CREATE VECTOR INDEX`'s options.
#[derive(Clone, Debug)]
pub struct VectorParams {
    pub dim: usize,
    /// Prune target: 2M.
    pub r: usize,
    /// Neighbour list capacity: R plus 10% room.
    pub width: usize,
    /// Beam width while inserting: efConstruction / 2.
    pub l_build: usize,
    pub ef_runtime: usize,
    pub alpha: f32,
    pub max_candidates: usize,
}

impl VectorParams {
    #[must_use]
    pub fn new(
        dim: usize,
        m: usize,
        ef_construction: usize,
        ef_runtime: usize,
    ) -> Self {
        let r = (2 * m).max(4);
        Self {
            dim,
            r,
            width: (r * 110).div_ceil(100),
            l_build: (ef_construction / 2).max(r),
            ef_runtime: ef_runtime.max(1),
            alpha: 1.1,
            max_candidates: 750,
        }
    }
}

/// A paged array whose pages are shared between versions until written.
#[derive(Clone)]
struct CowVec<T: Copy> {
    pages: Vec<Arc<Vec<T>>>,
    fill: T,
}

impl<T: Copy> CowVec<T> {
    const fn new(fill: T) -> Self {
        Self {
            pages: Vec::new(),
            fill,
        }
    }

    fn get(
        &self,
        i: usize,
    ) -> T {
        self.pages
            .get(i / COW_PAGE)
            .map_or(self.fill, |p| p[i % COW_PAGE])
    }

    fn set(
        &mut self,
        i: usize,
        v: T,
    ) {
        while self.pages.len() <= i / COW_PAGE {
            self.pages.push(Arc::new(vec![self.fill; COW_PAGE]));
        }
        let pg = &mut self.pages[i / COW_PAGE];
        if Arc::strong_count(pg) > 1 {
            let t = std::time::Instant::now();
            Arc::make_mut(pg);
            w1::since(w1::COW, t);
            w1::add(w1::COW_N, 1);
            w1::add(w1::COW_B, (COW_PAGE * std::mem::size_of::<T>()) as u64);
        }
        Arc::make_mut(pg)[i % COW_PAGE] = v;
    }
}

/// SPIKE W3b: one block of 32 consecutive ids: which have a record, and the records packed by
/// rank (popcount of the presence bits below the id), `width` u32 each, EMPTY-padded.
#[derive(Clone, Default)]
struct Block {
    pres: u32,
    recs: Vec<u32>,
}

#[derive(Clone)]
struct DirPage {
    blocks: [Option<Arc<Block>>; FANOUT],
}

impl Default for DirPage {
    fn default() -> Self {
        Self {
            blocks: std::array::from_fn(|_| None),
        }
    }
}

/// SPIKE W3b: neighbour records keyed by node id, the design's layout. Root `Arc<Vec<..>>` ->
/// directory page of 64 blocks -> block of 32 ids. A snapshot is a clone (one `Arc` bump); a
/// write copies the root, the directory page and the block on its path when they are shared.
#[derive(Clone)]
struct Records {
    width: usize,
    root: Arc<Vec<Option<Arc<DirPage>>>>,
    count: usize,
    /// One past the largest id with a record.
    end: usize,
}

impl Records {
    fn new(width: usize) -> Self {
        Self {
            width,
            root: Arc::new(Vec::new()),
            count: 0,
            end: 0,
        }
    }

    #[inline]
    fn block(
        &self,
        bi: usize,
    ) -> Option<&Block> {
        self.root.get(bi / FANOUT)?.as_ref()?.blocks[bi % FANOUT].as_deref()
    }

    #[inline]
    fn contains(
        &self,
        id: u32,
    ) -> bool {
        let i = id as usize;
        self.block(i / BLOCK)
            .is_some_and(|b| (b.pres >> (i % BLOCK)) & 1 == 1)
    }

    #[inline]
    fn get(
        &self,
        id: u32,
    ) -> Option<&[u32]> {
        let i = id as usize;
        let b = self.block(i / BLOCK)?;
        let s = i % BLOCK;
        if (b.pres >> s) & 1 == 0 {
            return None;
        }
        let r = (b.pres & ((1u32 << s) - 1)).count_ones() as usize;
        let rec = &b.recs[r * self.width..(r + 1) * self.width];
        let n = rec.iter().position(|&x| x == EMPTY).unwrap_or(rec.len());
        Some(&rec[..n])
    }

    /// The block `bi`, writable: the root, its directory page and the block are copied when a
    /// reader's version shares them, created when missing.
    fn block_mut(
        &mut self,
        bi: usize,
    ) -> &mut Block {
        let (ri, pi) = (bi / FANOUT, bi % FANOUT);
        if Arc::strong_count(&self.root) > 1 {
            w1::add(w1::COW_DIR_B, (self.root.len() * 8) as u64);
            w1::add(w1::COW_B, (self.root.len() * 8) as u64);
        }
        let root = Arc::make_mut(&mut self.root);
        if root.len() <= ri {
            root.resize(ri + 1, None);
        }
        let dp = root[ri].get_or_insert_with(|| Arc::new(DirPage::default()));
        if Arc::strong_count(dp) > 1 {
            w1::add(w1::COW_DIR_B, (FANOUT * 8) as u64);
            w1::add(w1::COW_B, (FANOUT * 8) as u64);
        }
        let dp = Arc::make_mut(dp);
        let b = dp.blocks[pi].get_or_insert_with(|| Arc::new(Block::default()));
        if Arc::strong_count(b) > 1 {
            let t = std::time::Instant::now();
            let bytes = (b.recs.len() * 4 + 8) as u64;
            Arc::make_mut(b);
            w1::since(w1::COW, t);
            w1::add(w1::COW_N, 1);
            w1::add(w1::COW_B, bytes);
            w1::add(w1::COW_BLOCKS, 1);
            w1::add(w1::COW_BLOCK_B, bytes);
        }
        Arc::make_mut(b)
    }

    /// Write `id`'s record (insert or overwrite). Whether it is new.
    fn set(
        &mut self,
        id: u32,
        list: &[u32],
    ) -> bool {
        // SPIKE VL1: the edit, when this thread logs them (new row, link appended, row replaced).
        if vl1::logging() {
            let kind = match self.get(id) {
                None => 0,
                Some(old) if list.len() == old.len() + 1 && list[..old.len()] == *old => 1,
                Some(_) => 2,
            };
            vl1::push(vl1::Edit::Set(id, list.to_vec(), kind));
        }
        let i = id as usize;
        let w = self.width;
        assert!(list.len() <= w);
        let s = i % BLOCK;
        let b = self.block_mut(i / BLOCK);
        let r = (b.pres & ((1u32 << s) - 1)).count_ones() as usize;
        let new = (b.pres >> s) & 1 == 0;
        if new {
            b.recs.splice(r * w..r * w, std::iter::repeat_n(EMPTY, w));
            b.pres |= 1 << s;
        }
        let rec = &mut b.recs[r * w..(r + 1) * w];
        rec[..list.len()].copy_from_slice(list);
        rec[list.len()..].fill(EMPTY);
        if new {
            self.count += 1;
            self.end = self.end.max(i + 1);
        }
        new
    }

    /// SPIKE W4: drop `id`'s record (the merge's delete step). Whether it had one.
    fn remove(
        &mut self,
        id: u32,
    ) -> bool {
        if !self.contains(id) {
            return false;
        }
        if vl1::logging() {
            vl1::push(vl1::Edit::Remove(id));
        }
        let i = id as usize;
        let w = self.width;
        let s = i % BLOCK;
        let b = self.block_mut(i / BLOCK);
        let r = (b.pres & ((1u32 << s) - 1)).count_ones() as usize;
        b.recs.drain(r * w..(r + 1) * w);
        b.pres &= !(1u32 << s);
        self.count -= 1;
        true
    }

    /// Every id with a record, ascending.
    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.root.iter().enumerate().flat_map(|(ri, p)| {
            p.iter().flat_map(move |p| {
                p.blocks.iter().enumerate().flat_map(move |(pi, b)| {
                    b.iter().flat_map(move |b| {
                        let base = (ri * FANOUT + pi) * BLOCK;
                        let pres = b.pres;
                        (0..BLOCK)
                            .filter(move |s| (pres >> s) & 1 == 1)
                            .map(move |s| (base + s) as u32)
                    })
                })
            })
        })
    }

    /// Every block's allocation, for the sharing test and the merge's copy count.
    fn block_ptrs(&self) -> Vec<*const Block> {
        self.root
            .iter()
            .flatten()
            .flat_map(|p| p.blocks.iter().flatten().map(Arc::as_ptr))
            .collect()
    }

    /// Bytes the records hold (directory, blocks, payload).
    fn bytes(&self) -> usize {
        let mut b = self.root.len() * 8;
        for p in self.root.iter().flatten() {
            b += FANOUT * 8;
            for bl in p.blocks.iter().flatten() {
                b += 16 + bl.recs.capacity() * 4;
            }
        }
        b
    }
}

/// Per-thread search state, reused across searches: visited stamps by node id.
#[derive(Default)]
struct Scratch {
    stamp: Vec<u32>,
    /// SPIKE D5: hops left when a node was stamped (valid where `stamp` is this epoch).
    left: Vec<u8>,
    epoch: u32,
    /// SPIKE W2: distance evaluations since last taken.
    evals: u64,
    /// SPIKE W3b: probes into newer graphs since last taken.
    lookups: u64,
    /// SPIKE W3b: ghost records passed through since last taken.
    ghost: u64,
    /// SPIKE J2 Q1: the dead check of `search_into`: 0 today (every newer graph's tombstones and
    /// records), 1 one read of `newest`, 2 none past the graph's own set (A0, no deletes only).
    j2: u8,
    /// SPIKE J2 Q1: the searched graph's index in [`VectorSet::j1_list`] (mode 1).
    j2_gi: u16,
    /// SPIKE J2 Q1: by node id, the index of the newest graph holding a record or tombstone of it.
    newest: Vec<u16>,
    /// SPIKE M1: the same map as a copy-on-write B-tree (mode 3): one tuple (id, u32::MAX - index)
    /// per record or tombstone of a graph newer than main, so the first doc is the newest; an id
    /// with no tuple is newest in main.
    tree: Option<CowBTree<256, 256, 4>>,
    /// SPIKE M1b: the same map as a copy-on-write paged array (`CowVec`, pages of 1,024 ids, the
    /// graph index per id, 0 = main), mode 4.
    cow: Option<CowVec<u16>>,
    /// SPIKE J3: by graph index in [`VectorSet::j1_list`] (as `j2_gi`), the sample entry points a
    /// search of that graph scores as its first batch instead of the entry alone; empty = off.
    j3: Vec<Vec<u32>>,
    /// SPIKE GB1: a row copied out of the matrix (iterator form, or 64-bit column indices).
    gbuf: Vec<u32>,
}

impl Scratch {
    /// SPIKE P1 step 2: prefetch the visited stamp and hops-left byte of each of `list`.
    #[inline]
    fn prefetch_stamps(
        &self,
        list: &[u32],
    ) {
        let (st, lf) = (self.stamp.as_ptr(), self.left.as_ptr());
        for &x in list {
            prefetch(st.wrapping_add(x as usize).cast());
            prefetch(lf.wrapping_add(x as usize));
        }
    }

    fn begin(
        &mut self,
        n: usize,
    ) -> u32 {
        if self.stamp.len() < n {
            self.stamp.resize(n + 1024, 0);
            self.left.resize(n + 1024, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
    /// SPIKE J1 arm D: a search stops expanding once its best unexpanded candidate is worse.
    static J1_CUT: std::cell::Cell<f32> = const { std::cell::Cell::new(f32::INFINITY) };
}

/// SPIKE J1: whether the record of `x` in graph `gi` of `list` is dead, by [`VectorSet::query`]'s
/// rule (its own set; in (b) also every newer graph's tombstones and records).
#[inline]
fn j1_dead(
    list: &[&VectorIndex],
    tomb: bool,
    gi: usize,
    x: u32,
    lk: &mut u64,
) -> bool {
    if list[gi].dead.contains(x) {
        return true;
    }
    if tomb {
        for g in &list[gi + 1..] {
            *lk += 1;
            if g.dead.contains(x) {
                return true;
            }
            *lk += 1;
            if g.recs.contains(x) {
                return true;
            }
        }
    }
    false
}

/// SPIKE J1: the unvisited live nodes of graph `gi` reached from `from` (dead ones passed through,
/// `hops` deep, as `search_into` does without re-pass or ghosts), stamped, appended to `out`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn j1_gather(
    list: &[&VectorIndex],
    tomb: bool,
    gi: usize,
    from: &[u32],
    hops: u8,
    sc: &mut Scratch,
    ep: u32,
    lk: &mut u64,
    stack: &mut Vec<(u32, u8)>,
    out: &mut Vec<(u32, u16)>,
) {
    let g = list[gi];
    let unlimited = hops == 255;
    for &nn in from {
        if sc.stamp[nn as usize] == ep {
            continue;
        }
        sc.stamp[nn as usize] = ep;
        stack.clear();
        stack.push((nn, hops));
        while let Some((x, left)) = stack.pop() {
            let x_dead = j1_dead(list, tomb, gi, x, lk);
            if !x_dead {
                out.push((x, gi as u16));
                continue;
            }
            if left > 0 {
                let nl = if unlimited { left } else { left - 1 };
                for &y in g.links(x) {
                    if sc.stamp[y as usize] == ep {
                        continue;
                    }
                    if nl == 0 && j1_dead(list, tomb, gi, y, lk) {
                        continue;
                    }
                    sc.stamp[y as usize] = ep;
                    stack.push((y, nl));
                }
            }
        }
    }
}

/// SPIKE J1: distances from `q` to `batch`, 32 at a time with `score_batch`'s staged fetch and
/// 4-way kernel; appended to `out` as (distance, node, graph).
#[inline]
fn j1_dist(
    store: &AttributeStore,
    attr: u16,
    d: usize,
    q: &[f32],
    batch: &[(u32, u16)],
    out: &mut Vec<(f32, u32, u16)>,
    evals: &mut u64,
) {
    for chunk in batch.chunks(32) {
        let mut nodes = [0u64; 32];
        for (i, &(x, _)) in chunk.iter().enumerate() {
            nodes[i] = u64::from(x);
        }
        let mut ptrs = [std::ptr::null::<f32>(); 32];
        store.vec_f32_staged(&nodes[..chunk.len()], attr, d, &mut ptrs);
        let mut vs: [&[f32]; 32] = [&[]; 32];
        let mut sl = [(0u32, 0u16); 32];
        let mut m = 0;
        for i in 0..chunk.len() {
            if !ptrs[i].is_null() {
                vs[m] = unsafe { std::slice::from_raw_parts(ptrs[i], d) };
                sl[m] = chunk[i];
                m += 1;
            }
        }
        let mut dist = [0f32; 32];
        sqeuclid_many(q, &vs[..m], &mut dist[..m]);
        *evals += m as u64;
        out.extend((0..m).map(|i| (dist[i], sl[i].0, sl[i].1)));
    }
}

/// SPIKE J1: insert `scored` into the joint list `cand` (closest first, at most `l`), as
/// `score_batch` does; `hint_min` gets the lowest insert position.
#[inline]
fn j1_insert(
    cand: &mut Vec<(f32, u32, u16, bool)>,
    l: usize,
    scored: &[(f32, u32, u16)],
    hint_min: &mut usize,
) {
    for &(dn, x, gi) in scored {
        if cand.len() >= l && dn >= cand[cand.len() - 1].0 {
            continue;
        }
        let at = cand.partition_point(|c| c.0 < dn);
        cand.insert(at, (dn, x, gi, false));
        if cand.len() > l {
            cand.pop();
        }
        if at < *hint_min {
            *hint_min = at;
        }
    }
}

/// SPIKE J2: what one query's per-graph beams share (arms F and E).
struct J2Ctx<'a> {
    store: &'a AttributeStore,
    q: &'a [f32],
    list: &'a [&'a VectorIndex],
    tomb: bool,
    hops: u8,
    stamps: bool,
    attr: u16,
    d: usize,
    ep: u32,
}

/// SPIKE J2: reusable buffers of one query.
#[derive(Default)]
struct J2Buf {
    stack: Vec<(u32, u8)>,
    batch: Vec<(u32, u16)>,
    scored: Vec<(f32, u32, u16)>,
    lk: u64,
}

impl J2Ctx<'_> {
    /// Score the unvisited live nodes of graph `gi` reached from `from` (dead ones passed through)
    /// into `buf.scored`, cleared first.
    fn score_from(
        &self,
        gi: usize,
        from: &[u32],
        sc: &mut Scratch,
        buf: &mut J2Buf,
    ) {
        if self.stamps {
            sc.prefetch_stamps(from);
        }
        buf.batch.clear();
        j1_gather(self.list, self.tomb, gi, from, self.hops, sc, self.ep, &mut buf.lk, &mut buf.stack, &mut buf.batch);
        buf.scored.clear();
        j1_dist(self.store, self.attr, self.d, self.q, &buf.batch, &mut buf.scored, &mut sc.evals);
    }
}

/// SPIKE J2: insert `(dn, x)` into one graph's list (closest first, at most `l`), as
/// `score_batch` does; the position, or `None` when it did not make the list.
#[inline]
fn j2_insert(
    cand: &mut Vec<(f32, u32, bool)>,
    l: usize,
    dn: f32,
    x: u32,
) -> Option<usize> {
    if cand.len() >= l && dn >= cand[cand.len() - 1].0 {
        return None;
    }
    let at = cand.partition_point(|c| c.0 < dn);
    cand.insert(at, (dn, x, false));
    if cand.len() > l {
        cand.pop();
    }
    Some(at)
}

/// SPIKE J2: the k best found so far across all graphs.
#[inline]
fn j2_topk(
    top: &mut Vec<(f32, u32)>,
    k: usize,
    dn: f32,
    x: u32,
) {
    if top.len() >= k && dn >= top[top.len() - 1].0 {
        return;
    }
    let at = top.partition_point(|c| c.0 < dn);
    top.insert(at, (dn, x));
    if top.len() > k {
        top.pop();
    }
}

/// SPIKE J2 E: continue graph `gi`'s beam search, its expansions limited to the first `width`
/// candidates of its list (the list keeps up to `l`, so a width-w probe expands exactly what a
/// beam of w would, and a later call with `width` = L continues from there). Expansions made.
#[allow(clippy::too_many_arguments)]
fn j2_expand(
    ctx: &J2Ctx,
    gi: usize,
    cand: &mut Vec<(f32, u32, bool)>,
    hint: &mut usize,
    width: usize,
    l: usize,
    sc: &mut Scratch,
    buf: &mut J2Buf,
    top: &mut Vec<(f32, u32)>,
    k: usize,
) -> u32 {
    let mut n = 0;
    loop {
        while *hint < cand.len() && cand[*hint].2 {
            *hint += 1;
        }
        if *hint >= cand.len().min(width) {
            break;
        }
        cand[*hint].2 = true;
        let p = cand[*hint].1;
        n += 1;
        ctx.score_from(gi, ctx.list[gi].links(p), sc, buf);
        let mut hmin = usize::MAX;
        for i in 0..buf.scored.len() {
            let (dn, x, _) = buf.scored[i];
            j2_topk(top, k, dn, x);
            if let Some(at) = j2_insert(cand, l, dn, x) {
                hmin = hmin.min(at);
            }
        }
        if hmin < *hint {
            *hint = hmin;
        }
    }
    n
}

#[inline]
fn sqeuclid(
    a: &[f32],
    b: &[f32],
) -> f32 {
    f32::sqeuclidean(a, b).map_or(f32::MAX, |d| d as f32)
}

/// SPIKE K1: one query against 4 candidates (the lab's `sqeuclid4`): the query chunk is loaded
/// once for all four. NEON on aarch64; four `simsimd` calls elsewhere. Falls back per call when
/// the dimension is not a multiple of 8 (scalar tail handled inline).
#[cfg(target_arch = "aarch64")]
#[inline]
fn sqeuclid4(
    q: &[f32],
    c: [&[f32]; 4],
) -> [f32; 4] {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vsubq_f32};
    let d = q.len();
    debug_assert!(c.iter().all(|x| x.len() == d));
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut s = [[z; 2]; 4];
        let qp = q.as_ptr();
        let cp = c.map(<[f32]>::as_ptr);
        let mut i = 0;
        while i + 8 <= d {
            let q0 = vld1q_f32(qp.add(i));
            let q1 = vld1q_f32(qp.add(i + 4));
            for k in 0..4 {
                let x0 = vsubq_f32(q0, vld1q_f32(cp[k].add(i)));
                let x1 = vsubq_f32(q1, vld1q_f32(cp[k].add(i + 4)));
                s[k][0] = vfmaq_f32(s[k][0], x0, x0);
                s[k][1] = vfmaq_f32(s[k][1], x1, x1);
            }
            i += 8;
        }
        let mut r = [0f32; 4];
        for k in 0..4 {
            r[k] = vaddvq_f32(vaddq_f32(s[k][0], s[k][1]));
            for j in i..d {
                let x = q[j] - c[k][j];
                r[k] += x * x;
            }
        }
        r
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sqeuclid4(
    q: &[f32],
    c: [&[f32]; 4],
) -> [f32; 4] {
    c.map(|x| sqeuclid(q, x))
}

/// SPIKE K1: squared distances from `q` to `vs`, four at a time, `simsimd` for the remainder.
#[inline]
fn sqeuclid_many(
    q: &[f32],
    vs: &[&[f32]],
    out: &mut [f32],
) {
    let mut k = 0;
    while k + 4 <= vs.len() {
        out[k..k + 4].copy_from_slice(&sqeuclid4(q, [vs[k], vs[k + 1], vs[k + 2], vs[k + 3]]));
        k += 4;
    }
    while k < vs.len() {
        out[k] = sqeuclid(q, vs[k]);
        k += 1;
    }
}

/// One Vamana graph of a native vector index (W, or a frozen graph), keyed by node id.
#[derive(Clone)]
pub struct VectorIndex {
    params: VectorParams,
    /// The indexed attribute's id in the node attribute store.
    attr: u16,
    recs: Records,
    /// SPIKE W3b: the last overwritten record of an id (dead, pass-through only; see
    /// [`ghost_mode`]). Its links do not count in `indeg`.
    ghosts: Records,
    /// In-degree by node id (W only; dropped at freeze).
    indeg: CowVec<u32>,
    /// (a): ids whose record in this graph is dead. (b): tombstones: ids dead in this graph and in
    /// every older one. A dead id's record keeps its links (pass-through) until overwritten.
    dead: Arc<RoaringBitmap>,
    live: u64,
    entry: u32,
    /// SPIKE T1: each node's degree at its last full prune (written only when `PDEG_ON`).
    pdeg: CowVec<u8>,
    /// SPIKE MF: how many frozen graphs this frozen-list entry stands for (P: those folded).
    pub span: u32,
    /// SPIKE PL: claim, ready and freeze time (not copied by a clone).
    pub pl: PlMark,
}

/// SPIKE ST: every drop of a vector graph is timed (`st::log_drop`); with the switch, a graph
/// whose records are its own and large goes to the background dropper instead.
impl Drop for VectorIndex {
    fn drop(&mut self) {
        if !st::on() {
            return;
        }
        let own = Arc::strong_count(&self.recs.root) == 1;
        let (slots, live, span) = (self.recs.count, self.live, self.span);
        let t0 = std::time::Instant::now();
        let c0 = st::thread_cpu_ns();
        let parts = (
            std::mem::replace(&mut self.recs, Records::new(0)),
            std::mem::replace(&mut self.ghosts, Records::new(0)),
            std::mem::replace(&mut self.indeg, CowVec::new(0)),
            std::mem::replace(&mut self.pdeg, CowVec::new(0)),
            std::mem::take(&mut self.dead),
        );
        if st::async_drop() && own && slots >= 10_000 {
            st::defer(Box::new(parts), slots, live, span);
            st::log_drop("vindex_handoff", t0, c0, slots, live, span, own);
            return;
        }
        drop(parts);
        st::log_drop("vindex", t0, c0, slots, live, span, own);
    }
}

impl VectorIndex {
    #[must_use]
    pub fn new(
        params: VectorParams,
        attr: u16,
    ) -> Self {
        Self {
            recs: Records::new(params.width),
            ghosts: Records::new(params.width),
            params,
            attr,
            pdeg: CowVec::new(0),
            indeg: CowVec::new(0),
            dead: Arc::new(RoaringBitmap::new()),
            live: 0,
            entry: EMPTY,
            span: 1,
            pl: PlMark::default(),
        }
    }

    #[must_use]
    /// Bytes `make_mut` of W clones besides the struct: the in-degree page table (the record
    /// root is an `Arc`, shared).
    pub fn page_table_bytes(&self) -> u64 {
        (self.indeg.pages.len() * 8) as u64
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.params.dim
    }

    #[must_use]
    pub const fn attr(&self) -> u16 {
        self.attr
    }

    /// Live nodes in the index.
    #[must_use]
    pub const fn live(&self) -> u64 {
        self.live
    }

    /// Records held, dead ones included.
    #[must_use]
    pub const fn slots(&self) -> usize {
        self.recs.count
    }

    /// Dead (or tombstoned) ids.
    #[must_use]
    pub fn dead_count(&self) -> u64 {
        self.dead.len()
    }

    /// Bytes of the record store.
    #[must_use]
    pub fn record_bytes(&self) -> usize {
        self.recs.bytes()
    }

    /// SPIKE PL10: (count, sum, sum of squares, a mixed xor) of the ids with a live record in this
    /// graph: a fingerprint of the id set, to compare a replica's index with its master's.
    #[must_use]
    pub fn live_id_fingerprint(&self) -> (u64, u64, u64, u64) {
        let mut out = (0u64, 0u64, 0u64, 0u64);
        for id in self.recs.ids().filter(|&id| !self.dead.contains(id)) {
            let x = u64::from(id);
            out.0 += 1;
            out.1 = out.1.wrapping_add(x);
            out.2 = out.2.wrapping_add(x.wrapping_mul(x));
            out.3 ^= (x ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(31);
        }
        out
    }

    /// Whether node `node` has a live record in this graph (by this graph's own dead set).
    #[must_use]
    pub fn contains(
        &self,
        node: u64,
    ) -> bool {
        self.recs.contains(node as u32) && !self.dead.contains(node as u32)
    }

    #[inline]
    fn is_dead(
        &self,
        id: u32,
    ) -> bool {
        self.dead.contains(id)
    }

    #[inline]
    fn links(
        &self,
        id: u32,
    ) -> &[u32] {
        self.recs.get(id).unwrap_or(&[])
    }

    /// SPIKE P1: prefetch the lines of `id`'s neighbour record (reads only the block header).
    #[inline]
    fn prefetch_links(
        &self,
        id: u32,
    ) {
        let idx = id as usize;
        if let Some(block) = self.recs.block(idx / BLOCK) {
            let bit = idx % BLOCK;
            if (block.pres >> bit) & 1 == 1 {
                let rank = (block.pres & ((1u32 << bit) - 1)).count_ones() as usize;
                let width = self.recs.width;
                let rec = block.recs.as_ptr().wrapping_add(rank * width).cast::<u8>();
                for off in (0..width * 4).step_by(64) {
                    prefetch(rec.wrapping_add(off));
                }
            }
        }
    }

    /// The vector of node `id`, borrowed from `store` (not from `self`, so W can change while
    /// it is held).
    #[inline]
    fn vec_of<'s>(
        &self,
        store: &'s AttributeStore,
        id: u32,
    ) -> Option<&'s [f32]> {
        store
            .vec_f32(u64::from(id), self.attr)
            .filter(|v| v.len() == self.params.dim)
    }

    fn mark_dead(
        &mut self,
        id: u32,
    ) {
        if Arc::strong_count(&self.dead) > 1 {
            let t = std::time::Instant::now();
            w1::add(w1::DEAD_CLONE_B, self.dead.serialized_size() as u64);
            Arc::make_mut(&mut self.dead);
            w1::since(w1::DEAD_CLONE, t);
        }
        Arc::make_mut(&mut self.dead).insert(id);
        w1::add(w1::DEL_BM_WRITES, 1);
    }

    fn clear_dead(
        &mut self,
        id: u32,
    ) {
        if !self.dead.contains(id) {
            return;
        }
        if Arc::strong_count(&self.dead) > 1 {
            let t = std::time::Instant::now();
            w1::add(w1::DEAD_CLONE_B, self.dead.serialized_size() as u64);
            Arc::make_mut(&mut self.dead);
            w1::since(w1::DEAD_CLONE, t);
        }
        Arc::make_mut(&mut self.dead).remove(id);
        w1::add(w1::DEL_BM_WRITES, 1);
    }

    /// Greedy beam search from the entry over live records. Returns the live candidates found,
    /// closest first, at most `l`; `visited` gets every expanded node and its distance.
    ///
    /// SPIKE W3b: `newer` are the graphs newer than this one whose tombstones and records also
    /// kill a record here ((b); empty for (a) and for W). A dead entry is passed through like any
    /// dead neighbour.
    fn search_into(
        &self,
        store: &AttributeStore,
        q: &[f32],
        l: usize,
        sc: &mut Scratch,
        mut visited: Option<&mut Vec<(f32, u32)>>,
        newer: &[&Self],
    ) -> Vec<(f32, u32)> {
        if self.entry == EMPTY {
            return vec![];
        }
        let ep = sc.begin(self.recs.end);
        // SPIKE J2 Q1: the dead-check mode, read once; the map is put back before returning.
        let (j2, j2_gi) = (sc.j2, sc.j2_gi);
        let newest = std::mem::take(&mut sc.newest);
        let tree = sc.tree.take();
        let cow = sc.cow.take();
        // SPIKE J3: this graph's sample entry points, when the caller set them (put back below).
        let j3e: Vec<u32> = sc.j3.get_mut(j2_gi as usize).map(std::mem::take).unwrap_or_default();
        // SPIKE GB1: where expansions read their links (None: the records); the buffer goes back.
        let gb = gb1::for_graph(Arc::as_ptr(&self.recs.root).cast::<u8>() as usize);
        // SPIKE VL1: the same, from the packed-row forms (only when GB1's switch is off).
        let vl = if gb.is_none() { vl1::for_graph(Arc::as_ptr(&self.recs.root).cast::<u8>() as usize) } else { None };
        let gbit = match gb {
            Some((f, 1)) => gb1::attach(f),
            _ => std::ptr::null_mut(),
        };
        let mut gbuf = std::mem::take(&mut sc.gbuf);
        let hops = dead_mode();
        // SPIKE T3: 255 = no hop limit (a dead node is passed whenever reached, once per query).
        let unlimited = hops == 255;
        let repass = repass_on();
        let mut repassed = 0u64;
        let mut passed = 0u64;
        // Pending dead nodes (id, hops left); a Vec so no limit never drops one.
        let mut stack: Vec<(u32, u8)> = Vec::with_capacity(256);
        let evals0 = sc.evals;
        let has_ghosts = self.ghosts.count > 0;
        let mut lk = 0u64;
        let dead = |x: u32, lk: &mut u64| -> bool {
            if self.dead.contains(x) {
                return true;
            }
            if j2 == 1 {
                *lk += 1;
                return newest[x as usize] != j2_gi;
            }
            if j2 == 3 {
                *lk += 1;
                let gi = tree
                    .as_ref()
                    .and_then(|t| t.first_doc(u64::from(x)))
                    .map_or(0, |d| u64::from(u32::MAX) - d);
                return gi != u64::from(j2_gi);
            }
            if j2 == 4 {
                *lk += 1;
                return cow.as_ref().map_or(0, |c| c.get(x as usize)) != j2_gi;
            }
            for g in newer {
                *lk += 1;
                if g.dead.contains(x) {
                    return true;
                }
                *lk += 1;
                if g.recs.contains(x) {
                    return true;
                }
            }
            false
        };
        let mut cand: Vec<(f32, u32, bool)> = Vec::with_capacity(l + 1);
        let mut hint = 0usize;
        let mut hint_min = usize::MAX;
        let mut start: Option<u32> = Some(self.entry);
        let mut fell_back = false;
        // SPIKE P1: switches, read once per search; the guess made at the last expansion; counts.
        let early = p1::early();
        let stamps = p1::stamps();
        let cut = J1_CUT.with(std::cell::Cell::get);
        let mut guess_prev = EMPTY;
        let (mut guesses, mut hits, mut ahead_keys, mut expansions) = (0u64, 0u64, 0u64, 0u64);
        loop {
            let start_buf: [u32; 1];
            let mut cur = EMPTY;
            let list: &[u32] = if let Some(s) = start.take() {
                if j3e.is_empty() {
                    start_buf = [s];
                    &start_buf
                } else {
                    &j3e
                }
            } else {
                while hint < cand.len() && cand[hint].2 {
                    hint += 1;
                }
                if hint >= cand.len() {
                    if cand.is_empty() && !fell_back {
                        // Nothing live around a dead entry: start from any live record (rare).
                        fell_back = true;
                        if let Some(x) = self
                            .recs
                            .ids()
                            .find(|&x| sc.stamp[x as usize] != ep && !dead(x, &mut lk))
                        {
                            start = Some(x);
                            continue;
                        }
                    }
                    break;
                }
                // SPIKE J1 arm D: the shared cutoff (infinite unless `query_cutoff` set it).
                if cand[hint].0 > cut {
                    break;
                }
                cand[hint].2 = true;
                let (dp, p, _) = cand[hint];
                if let Some(v) = visited.as_deref_mut() {
                    v.push((dp, p));
                }
                cur = p;
                match (gb, vl) {
                    (Some((f, mode)), _) => gb1::row(f, mode, gbit, p, &mut gbuf),
                    (None, Some((f, mode))) => vl1::row(f, mode, p),
                    (None, None) => self.links(p),
                }
            };
            // SPIKE P1 step 1: guess the next expansion (the first unexpanded candidate after this
            // one) and read its list now; prefetch the list of the guess after it.
            let mut next_list: &[u32] = &[];
            if early > 0 && cur != EMPTY {
                expansions += 1;
                if guess_prev != EMPTY {
                    guesses += 1;
                    hits += u64::from(guess_prev == cur);
                }
                guess_prev = EMPTY;
                let mut j = hint + 1;
                while j < cand.len() && cand[j].2 {
                    j += 1;
                }
                if j < cand.len() {
                    guess_prev = cand[j].1;
                    let mut k = j + 1;
                    while k < cand.len() && cand[k].2 {
                        k += 1;
                    }
                    if k < cand.len() {
                        self.prefetch_links(cand[k].1);
                    }
                    next_list = self.links(guess_prev);
                    if stamps {
                        sc.prefetch_stamps(next_list);
                    }
                }
            }
            // SPIKE P1 step 2: the stamps of this list, before checking them.
            if stamps {
                sc.prefetch_stamps(list);
            }
            let mut ids = [0u32; 32];
            let mut nodes = [0u64; 32];
            let mut m = 0usize;
            // SPIKE W3a: a dead neighbour is passed through (never scored, never a candidate).
            stack.clear();
            for &nn in list {
                if sc.stamp[nn as usize] == ep {
                    // SPIKE D5: a dead node stamped with fewer hops left is passed again.
                    if repass && hops > sc.left[nn as usize] && dead(nn, &mut lk) {
                        sc.left[nn as usize] = hops;
                        repassed += 1;
                    } else {
                        continue;
                    }
                }
                sc.stamp[nn as usize] = ep;
                sc.left[nn as usize] = hops;
                let mut cur: Option<(u32, u8)> = Some((nn, hops));
                // Depth-first over dead nodes only; `stack` holds pending dead ones (id, hops left).
                while let Some((x, left)) = cur.take().or_else(|| stack.pop()) {
                    let x_dead = dead(x, &mut lk);
                    if x_dead && left > 0 {
                        passed += 1;
                    }
                    if !x_dead {
                        if m == 32 {
                            self.score_batch(store, q, &ids[..m], &nodes[..m], &[], 0, l, &mut cand, &mut sc.evals, &mut hint_min);
                            m = 0;
                        }
                        ids[m] = x;
                        nodes[m] = u64::from(x);
                        m += 1;
                    }
                    if left > 0 {
                        let own: &[u32] = if x_dead { self.links(x) } else { &[] };
                        let ghost: &[u32] = if has_ghosts {
                            self.ghosts.get(x).unwrap_or(&[])
                        } else {
                            &[]
                        };
                        if !ghost.is_empty() {
                            sc.ghost += 1;
                        }
                        let nl = if unlimited { left } else { left - 1 };
                        for &y in own.iter().chain(ghost) {
                            if sc.stamp[y as usize] == ep {
                                // SPIKE D5: re-pass a dead node stamped with fewer hops left.
                                if repass && nl > sc.left[y as usize] && dead(y, &mut lk) {
                                    repassed += 1;
                                } else {
                                    continue;
                                }
                            }
                            if nl == 0 && dead(y, &mut lk) {
                                // Out of hops: left unstamped, a later path may still pass it.
                                continue;
                            }
                            sc.stamp[y as usize] = ep;
                            sc.left[y as usize] = nl;
                            stack.push((y, nl));
                        }
                    }
                }
            }
            if early > 0 {
                // SPIKE P1 step 1: the guess's neighbours not visited yet ride along with this batch.
                let mut ahead = [0u64; 64];
                let mut na = 0usize;
                for &y in next_list {
                    if na < 64 && sc.stamp.get(y as usize).is_some_and(|&s| s != ep) {
                        ahead[na] = u64::from(y);
                        na += 1;
                    }
                }
                ahead_keys += na as u64;
                self.score_batch(store, q, &ids[..m], &nodes[..m], &ahead[..na], early, l, &mut cand, &mut sc.evals, &mut hint_min);
            } else {
                self.score_batch(store, q, &ids[..m], &nodes[..m], &[], 0, l, &mut cand, &mut sc.evals, &mut hint_min);
            }
            if hint_min < hint {
                hint = hint_min;
            }
            hint_min = usize::MAX;
        }
        if early > 0 {
            p1::add(p1::GUESSES, guesses);
            p1::add(p1::HITS, hits);
            p1::add(p1::AHEAD_KEYS, ahead_keys);
            p1::add(p1::EXPANSIONS, expansions);
        }
        sc.lookups += lk;
        if repassed > 0 {
            w4::add(w4::REPASS, repassed);
        }
        T3_PASSED.with(|c| c.set(c.get() + passed));
        // SPIKE D5: search distances count in this thread's merge distances too.
        mdist_add(sc.evals - evals0);
        sc.newest = newest;
        sc.tree = tree;
        sc.cow = cow;
        sc.gbuf = gbuf;
        if let Some(v) = sc.j3.get_mut(j2_gi as usize) {
            *v = j3e;
        }
        cand.into_iter().map(|c| (c.0, c.1)).collect()
    }

    /// SPIKE K1: score `ids` (their nodes in `nodes`) against `q` with staged prefetch and the
    /// 4-way kernel, and insert the ones that make the candidate list.
    ///
    /// SPIKE P1: `ahead` (the guessed next expansion's unvisited neighbours) is walked through the
    /// first `depth` stages of the store chain alongside, prefetch only.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_batch(
        &self,
        store: &AttributeStore,
        q: &[f32],
        ids: &[u32],
        nodes: &[u64],
        ahead: &[u64],
        depth: u8,
        l: usize,
        cand: &mut Vec<(f32, u32, bool)>,
        evals: &mut u64,
        hint_min: &mut usize,
    ) {
        let d = self.params.dim;
        let mut ptrs = [std::ptr::null::<f32>(); 32];
        let g2m = g2::mode();
        if g2m == 3 {
            // SPIKE VS1 (prototype): distances from the separate vector store.
            if ids.is_empty() {
                return;
            }
            vs1::get(store, self.attr, d).staged(nodes, &mut ptrs);
        } else if g2m >= 4 {
            // SPIKE VS2: distances from the pointer-leaf store (id k at key k × spread).
            if ids.is_empty() {
                return;
            }
            let spread = match g2m {
                4 => 1,
                5 => 4,
                _ => 100,
            };
            let s = vs2::get(store, self.attr, d, spread);
            if g2m == 7 { s.staged3(nodes, &mut ptrs) } else { s.staged(nodes, &mut ptrs) }
        } else if g2m != 0 {
            // SPIKE G2 CONTROL (never ours): distances from the diagnostic flat copy.
            if ids.is_empty() {
                return;
            }
            let f = g2::flat(store, self.attr, d);
            if g2m == 2 {
                store.vec_f32_chain_only(nodes, self.attr, &mut ptrs);
            }
            for i in 0..ids.len() {
                if g2m == 1 || !ptrs[i].is_null() {
                    ptrs[i] = f.ptr(nodes[i]);
                }
                if !ptrs[i].is_null() {
                    let p = ptrs[i].cast::<u8>();
                    let mut o = 0;
                    while o < d * 4 {
                        prefetch(p.wrapping_add(o));
                        o += 64;
                    }
                }
            }
        } else if ahead.is_empty() {
            if ids.is_empty() {
                return;
            }
            store.vec_f32_staged(nodes, self.attr, d, &mut ptrs);
        } else {
            store.vec_f32_staged_ahead(nodes, ahead, depth, self.attr, d, &mut ptrs);
            if ids.is_empty() {
                return;
            }
        }
        let mut vs: [&[f32]; 32] = [&[]; 32];
        let mut sl = [0u32; 32];
        let mut m = 0;
        for i in 0..ids.len() {
            if !ptrs[i].is_null() {
                vs[m] = unsafe { std::slice::from_raw_parts(ptrs[i], d) };
                sl[m] = ids[i];
                m += 1;
            }
        }
        let mut dist = [0f32; 32];
        sqeuclid_many(q, &vs[..m], &mut dist[..m]);
        *evals += m as u64;
        for i in 0..m {
            let dn = dist[i];
            if cand.len() >= l && dn >= cand[cand.len() - 1].0 {
                continue;
            }
            let at = cand.partition_point(|x| x.0 < dn);
            cand.insert(at, (dn, sl[i], false));
            if cand.len() > l {
                cand.pop();
            }
            if at < *hint_min {
                *hint_min = at;
            }
        }
    }

    /// SPIKE K1: (distance to `q`, id) of each of `ids` that has a vector, appended to `pool`.
    fn pool_batch(
        &self,
        store: &AttributeStore,
        q: &[f32],
        ids: &[u32],
        pool: &mut Vec<(f32, u32)>,
    ) {
        for chunk in ids.chunks(32) {
            let d = self.params.dim;
            let mut nodes = [0u64; 32];
            for (k, &x) in chunk.iter().enumerate() {
                nodes[k] = u64::from(x);
            }
            let mut ptrs = [std::ptr::null::<f32>(); 32];
            store.vec_f32_staged(&nodes[..chunk.len()], self.attr, d, &mut ptrs);
            let mut vs: [&[f32]; 32] = [&[]; 32];
            let mut sl = [0u32; 32];
            let mut m = 0;
            for i in 0..chunk.len() {
                if !ptrs[i].is_null() {
                    vs[m] = unsafe { std::slice::from_raw_parts(ptrs[i], d) };
                    sl[m] = chunk[i];
                    m += 1;
                }
            }
            let mut dist = [0f32; 32];
            sqeuclid_many(q, &vs[..m], &mut dist[..m]);
            mdist_add(m as u64);
            pool.extend((0..m).map(|i| (dist[i], sl[i])));
        }
    }

    /// SPIKE T1: remember `id`'s degree after a full prune (arm D's target), when on.
    #[inline]
    fn note_prune(
        &mut self,
        id: u32,
        deg: usize,
    ) {
        if PDEG_ON.load(std::sync::atomic::Ordering::Relaxed) {
            self.pdeg.set(id as usize, deg.min(255) as u8);
        }
    }

    /// RobustPrune, the lab's lazy multi-round variant (spike B mode 2). `pool` = (squared
    /// distance to `p`, id). Returns at most `r` ids.
    fn robust_prune(
        &self,
        store: &AttributeStore,
        p: u32,
        pool: &mut Vec<(f32, u32)>,
        r: usize,
    ) -> Vec<u32> {
        let alpha = self.params.alpha;
        let dup = dup_cap();
        if dup == 0 {
            pool.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        } else {
            // SPIKE D1: equal distances (copies) ordered by a per-node hash, a bijection of the id.
            let salt = p.wrapping_mul(0x9E37_79B1) | 1;
            let key = |id: u32| (id ^ salt).wrapping_mul(0x85EB_CA6B);
            pool.sort_by(|a, b| a.0.total_cmp(&b.0).then(key(a.1).cmp(&key(b.1))));
        }
        pool.dedup_by_key(|x| x.1);
        pool.retain(|x| x.1 != p && !self.is_dead(x.1));
        pool.truncate(self.params.max_candidates);
        let n = pool.len();
        let vecs: Vec<Option<&[f32]>> = pool.iter().map(|x| self.vec_of(store, x.1)).collect();
        let mut occ = vec![0f32; n];
        let mut zeros = vec![0usize; n];
        let mut res: Vec<u32> = Vec::with_capacity(r);
        let mut round_sel: Vec<usize> = Vec::with_capacity(r);
        let mut cur = 1.0f32;
        while cur <= alpha * 1.0001 && res.len() < r {
            round_sel.clear();
            for i in 0..n {
                if res.len() >= r {
                    break;
                }
                if occ[i] > cur {
                    continue;
                }
                let Some(ci) = vecs[i] else {
                    continue;
                };
                // SPIKE K1: against the round's selected, four at a time (all selected have vectors).
                let mut k = 0;
                while k < round_sel.len() && occ[i] <= cur {
                    let e = (k + 4).min(round_sel.len());
                    let mut sv: [&[f32]; 4] = [ci; 4];
                    for (j, &si) in round_sel[k..e].iter().enumerate() {
                        sv[j] = vecs[si].unwrap_or(ci);
                    }
                    let ds = if e - k == 4 {
                        sqeuclid4(ci, sv)
                    } else {
                        [0, 1, 2, 3].map(|j| if j < e - k { sqeuclid(ci, sv[j]) } else { 0.0 })
                    };
                    mdist_add((e - k) as u64);
                    for &dsj in &ds[..e - k] {
                        let ratio = if dsj <= 0.0 {
                            zeros[i] += 1;
                            if dup == 0 || zeros[i] >= dup {
                                f32::MAX / 2.0
                            } else {
                                0.0
                            }
                        } else {
                            pool[i].0 / dsj
                        };
                        if ratio > occ[i] {
                            occ[i] = ratio;
                        }
                    }
                    k = e;
                }
                if occ[i] > cur {
                    continue;
                }
                occ[i] = f32::MAX;
                res.push(pool[i].1);
                round_sel.push(i);
            }
            if cur >= alpha * 0.9999 {
                break;
            }
            cur = (cur * 1.2).min(alpha);
        }
        res
    }

    /// Write `i`'s record, keeping in-degrees. Whether the record is new.
    fn set_list(
        &mut self,
        i: u32,
        list: &[u32],
    ) -> bool {
        let old: Vec<u32> = self.links(i).to_vec();
        for x in old {
            let d = self.indeg.get(x as usize);
            self.indeg.set(x as usize, d.saturating_sub(1));
        }
        for &x in list {
            let d = self.indeg.get(x as usize);
            self.indeg.set(x as usize, d + 1);
        }
        self.recs.set(i, list)
    }

    /// SPIKE W3a: the live ids of `xs`, and, per `dead_mode`, the live neighbours of each dead
    /// one (and of its dead neighbours, at two hops), except `me`. Appended to `out`, deduplicated.
    fn live_with_dead_neighbours(
        &self,
        xs: impl Iterator<Item = u32>,
        me: u32,
        out: &mut Vec<u32>,
    ) {
        let hops = dead_mode();
        let mut seen: Vec<u32> = Vec::new();
        let mut stack: Vec<(u32, u8)> = xs.map(|x| (x, hops)).collect();
        stack.reverse();
        while let Some((x, left)) = stack.pop() {
            if x == me || seen.contains(&x) {
                continue;
            }
            seen.push(x);
            let dead = self.is_dead(x);
            if !dead {
                out.push(x);
            }
            if left > 0 {
                // SPIKE W3b: a ghost (the id's overwritten record) is passed through like a dead one.
                let own: &[u32] = if dead { self.links(x) } else { &[] };
                let ghost: &[u32] = self.ghosts.get(x).unwrap_or(&[]);
                for &y in own.iter().chain(ghost) {
                    if !self.is_dead(y) || left > 1 {
                        stack.push((y, left - 1));
                    }
                }
            }
        }
    }

    /// Add `id -> m` back-edges for every `m` in `out`, re-pruning a full list, with the
    /// reachability guard: a node a re-prune leaves with no incoming link goes back in, room
    /// permitting.
    fn back_edges(
        &mut self,
        store: &AttributeStore,
        id: u32,
        out: &[u32],
    ) {
        for &m in out {
            let cur = self.links(m).to_vec();
            if cur.contains(&id) {
                continue;
            }
            if cur.len() < self.params.width {
                let mut v = cur;
                v.push(id);
                self.set_list(m, &v);
                continue;
            }
            let Some(mv) = self.vec_of(store, m) else {
                continue;
            };
            let mut pool: Vec<(f32, u32)> = Vec::with_capacity(cur.len() + 1);
            let mut all: Vec<u32> = Vec::with_capacity(cur.len() + 1);
            self.live_with_dead_neighbours(cur.iter().copied().chain(std::iter::once(id)), m, &mut all);
            self.pool_batch(store, mv, &all, &mut pool);
            let t_bp = std::time::Instant::now();
            let nl = self.robust_prune(store, m, &mut pool, self.params.r);
            w1::since(w1::BACK_PRUNE, t_bp);
            ic::add(ic::BACK_PRUNES, 1);
            self.set_list(m, &nl);
            self.note_prune(m, nl.len());
            for x in cur.iter().copied().chain(std::iter::once(id)) {
                if nl.contains(&x)
                    || x == self.entry
                    || self.is_dead(x)
                    || self.indeg.get(x as usize) > 0
                {
                    continue;
                }
                let now = self.links(m);
                if now.len() < self.params.width {
                    let mut v = now.to_vec();
                    v.push(x);
                    self.set_list(m, &v);
                    w4::add(w4::G_ROOM, 1);
                    continue;
                }
                if guard_mode() < 2 {
                    w4::add(w4::G_FAILED, 1);
                    continue;
                }
                // SPIKE D2: nearest candidate (from the prune's pool) with room links x.
                let mut placed = false;
                if let Some(xv) = self.vec_of(store, x) {
                    let mut best: Option<(f32, u32)> = None;
                    for &(_, c) in pool.iter() {
                        if c == x || self.is_dead(c) || self.links(c).len() >= self.params.width {
                            continue;
                        }
                        let Some(cv) = self.vec_of(store, c) else {
                            continue;
                        };
                        let d = sqeuclid(xv, cv);
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, c));
                        }
                    }
                    if let Some((_, c)) = best {
                        let mut v = self.links(c).to_vec();
                        v.push(x);
                        self.set_list(c, &v);
                        w4::add(w4::G_NEAREST, 1);
                        placed = true;
                    }
                }
                if placed {
                    continue;
                }
                // Evict from m's list a link whose target keeps another incoming link.
                let cur_now = self.links(m).to_vec();
                if let Some(pos) = cur_now.iter().rposition(|&y| self.indeg.get(y as usize) > 1) {
                    let mut v = cur_now;
                    v[pos] = x;
                    self.set_list(m, &v);
                    w4::add(w4::G_EVICT, 1);
                } else {
                    w4::add(w4::G_FAILED, 1);
                }
            }
        }
    }

    /// The live node nearest the centroid of the live nodes.
    fn medoid(
        &self,
        store: &AttributeStore,
    ) -> u32 {
        let mut c = vec![0f64; self.params.dim];
        let mut cnt = 0usize;
        for s in self.recs.ids() {
            if self.is_dead(s) {
                continue;
            }
            if let Some(v) = self.vec_of(store, s) {
                cnt += 1;
                for (a, &x) in c.iter_mut().zip(v) {
                    *a += x as f64;
                }
            }
        }
        let c: Vec<f32> = c.iter().map(|x| (x / cnt.max(1) as f64) as f32).collect();
        self.recs
            .ids()
            .filter(|&s| !self.is_dead(s))
            .filter_map(|s| self.vec_of(store, s).map(|v| (sqeuclid(&c, v), s)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(self.entry, |x| x.1)
    }

    /// Insert node `node`, whose vector `store` holds, under its own id. The caller has removed
    /// it first (so an old record of the id in W is dead and is passed through by the search).
    /// SPIKE W3b: an old record of the id in W is overwritten; the old record's targets that the
    /// overwrite leaves with no incoming link are kept in the new list (room permitting).
    fn insert(
        &mut self,
        store: &AttributeStore,
        node: u64,
    ) {
        assert!(node < u64::from(EMPTY), "spike: node ids must fit u32");
        let id = node as u32;
        let Some(q) = self.vec_of(store, id) else {
            // No vector of the index's dimension: no new record (an old one stays dead).
            return;
        };
        let mut old: Option<Vec<u32>> = self.recs.get(id).map(<[u32]>::to_vec);
        // SPIKE U1: time and distances of this insert (rewrite or plain).
        let t_u1 = std::time::Instant::now();
        let d_u1 = mdist();
        let rewrite = old.is_some();
        if rewrite && u1::eager() {
            self.unlink_completely(store, id);
            old = None;
        }
        let t_ins = std::time::Instant::now();
        let d_ins = mdist();
        self.insert_inner(store, id, q, old);
        if rewrite {
            u1::add(u1::REWRITES, 1);
            u1::add(u1::NS_UNLINK, (t_ins - t_u1).as_nanos() as u64);
            u1::add(u1::DIST_UNLINK, d_ins - d_u1);
            u1::add(u1::NS_RW_INSERT, t_ins.elapsed().as_nanos() as u64);
            u1::add(u1::DIST_RW_INSERT, mdist() - d_ins);
        } else {
            u1::add(u1::PLAIN, 1);
            u1::add(u1::NS_PLAIN, t_ins.elapsed().as_nanos() as u64);
            u1::add(u1::DIST_PLAIN, mdist() - d_ins);
        }
    }

    /// SPIKE U1: the body of [`Self::insert`] (unchanged), after the eager delete if any.
    fn insert_inner(
        &mut self,
        store: &AttributeStore,
        id: u32,
        q: &[f32],
        old: Option<Vec<u32>>,
    ) {
        if self.entry == EMPTY {
            self.set_list(id, &[]);
            self.clear_dead(id);
            self.live += 1;
            self.entry = id;
            return;
        }
        let mut pool = vec![];
        let ic_d0 = mdist();
        let t_s = std::time::Instant::now();
        SCRATCH.with(|sc| {
            self.search_into(
                store,
                q,
                self.params.l_build,
                &mut sc.borrow_mut(),
                Some(&mut pool),
                &[],
            );
        });
        w1::since(w1::SEARCH, t_s);
        let ic_d1 = mdist();
        ic::add(ic::SEARCH, ic_d1 - ic_d0);
        let t_p = std::time::Instant::now();
        let out = self.robust_prune(store, id, &mut pool, self.params.r);
        w1::since(w1::PRUNE, t_p);
        let ic_d2 = mdist();
        ic::add(ic::PRUNE, ic_d2 - ic_d1);
        self.set_list(id, &out);
        self.note_prune(id, out.len());
        self.clear_dead(id);
        self.live += 1;
        let t_b = std::time::Instant::now();
        self.back_edges(store, id, &out);
        w1::since(w1::BACK, t_b);
        ic::add(ic::BACK, mdist() - ic_d2);
        if let Some(old) = old {
            w1::add(w1::REISSUES, 1);
            self.keep_orphans(id, &old);
            if ghost_mode() {
                self.set_ghost(id, &old);
            }
        }
        w1::add(w1::INSERTS, 1);
        if self.live >= 64 && self.live.is_power_of_two() {
            let t_m = std::time::Instant::now();
            self.entry = self.medoid(store);
            w1::since(w1::MEDOID, t_m);
            w1::add(w1::MEDOID_N, 1);
        }
    }

    /// SPIKE W3b: keep `id`'s overwritten record `old` as its ghost, merged with an older ghost
    /// of the id (newest first, up to the record width). Ghost links do not count in `indeg`
    /// (the guard still rescues a target only a ghost points at).
    fn set_ghost(
        &mut self,
        id: u32,
        old: &[u32],
    ) {
        let prev: Vec<u32> = self.ghosts.get(id).map(<[u32]>::to_vec).unwrap_or_default();
        let mut list: Vec<u32> = Vec::with_capacity(self.params.width);
        for &y in old.iter().chain(&prev) {
            if list.len() >= self.params.width {
                break;
            }
            if y != id && !list.contains(&y) {
                list.push(y);
            }
        }
        self.ghosts.set(id, &list);
        w1::add(w1::GHOSTS, 1);
    }

    /// SPIKE U1 `eager`: delete `id` from W completely before it is inserted again. Every W record
    /// (live or dead) that links to `id` drops the link and is repaired by C3f's rule for one
    /// deleted node (the merge's `delstep_c_batched`, then the merge's guard over those lists);
    /// `id`'s own record goes. In-link sources: `id`'s own out-neighbours first, stopping once
    /// `indeg[id]` are found; otherwise a scan of W.
    fn unlink_completely(
        &mut self,
        store: &AttributeStore,
        id: u32,
    ) {
        let bug = u1::bug();
        let want = self.indeg.get(id as usize) as usize;
        let own: Vec<u32> = self.links(id).to_vec();
        let mut srcs: Vec<u32> = vec![];
        if want == 0 {
            u1::add(u1::INDEG_ZERO, 1);
        }
        for &y in &own {
            if srcs.len() >= want {
                break;
            }
            if y != id && self.links(y).contains(&id) {
                srcs.push(y);
            }
        }
        if srcs.len() >= want {
            u1::add(u1::SHORTCUT_OK, 1);
        } else if bug != 2 {
            let t = std::time::Instant::now();
            srcs.clear();
            let mut n = 0u64;
            for y in self.recs.ids() {
                n += 1;
                if y != id && self.links(y).contains(&id) {
                    srcs.push(y);
                }
            }
            u1::add(u1::SCANS, 1);
            u1::add(u1::SCAN_RECS, n);
            u1::add(u1::NS_SCAN, t.elapsed().as_nanos() as u64);
        }
        srcs.sort_unstable();
        if u1::verify() {
            let full: Vec<u32> = self.recs.ids().filter(|&y| y != id && self.links(y).contains(&id)).collect();
            if full != srcs {
                u1::add(u1::VERIFY_MISMATCH, 1);
                eprintln!("U1 VERIFY mismatch at {id}: found {srcs:?}, scan {full:?}, indeg {want}");
                assert!(!cfg!(test), "U1: in-link sources of {id} found {srcs:?}, full scan {full:?}");
            }
        }
        u1::add(u1::INLINKS, srcs.len() as u64);
        u1::add(u1::INLINKS_DEAD, srcs.iter().filter(|&&p| self.is_dead(p)).count() as u64);
        if bug == 1 {
            for &p in &srcs {
                let nl: Vec<u32> = self.links(p).iter().copied().filter(|&y| y != id).collect();
                self.set_list(p, &nl);
            }
        } else if !srcs.is_empty() {
            let mut del = RoaringBitmap::new();
            del.insert(id);
            // C3f: c 3, prune above the width, per dead node rows.
            let (lists, pruned) = delstep_c_batched(self, store, &del, &srcs, 3, self.params.width, true, false);
            u1::add(u1::LISTS_PRUNED, pruned.iter().filter(|&&x| x).count() as u64);
            for (i, (&p, (nl, _))) in srcs.iter().zip(&lists).enumerate() {
                self.set_list(p, nl);
                if pruned[i] {
                    self.note_prune(p, nl.len());
                }
            }
            // The merge's guard: a candidate left with no in-link goes into the list with room.
            for (&p, (nl, ids)) in srcs.iter().zip(&lists) {
                for &x in ids {
                    if x == id || nl.contains(&x) || x == self.entry || self.indeg.get(x as usize) > 0 {
                        continue;
                    }
                    let now = self.links(p);
                    if now.len() < self.params.width {
                        let mut v = now.to_vec();
                        v.push(x);
                        self.set_list(p, &v);
                        u1::add(u1::GUARD_ADDED, 1);
                    }
                }
            }
        }
        // x's own record goes.
        self.set_list(id, &[]);
        self.recs.remove(id);
        if !self.is_dead(id) {
            // Not removed by the caller first: keep `live` right (the insert adds it back).
            self.live -= 1;
            self.mark_dead(id);
        }
        if self.entry == id {
            u1::add(u1::ENTRY_MOVES, 1);
            self.entry = own
                .iter()
                .copied()
                .find(|&x| x != id && self.recs.contains(x) && !self.is_dead(x))
                .or_else(|| self.recs.ids().find(|&x| !self.is_dead(x)))
                .or_else(|| self.recs.ids().next())
                .unwrap_or(EMPTY);
        }
        let left = own
            .iter()
            .filter(|&&y| y != id && y != self.entry && !self.is_dead(y) && self.indeg.get(y as usize) == 0)
            .count();
        u1::add(u1::ORPHANS_LEFT, left as u64);
        if left > 0 && cfg!(test) {
            for &y in own.iter().filter(|&&y| {
                y != id && y != self.entry && !self.is_dead(y) && self.indeg.get(y as usize) == 0
            }) {
                println!(
                    "U1 ORPHAN {y} after unlinking {id}: in-linkers of {id} {srcs:?}, {y} among them {}, \
                     {id}'s old list {own:?}",
                    srcs.contains(&y)
                );
            }
        }
        if srcs.is_empty() {
            u1::add(u1::ORPHANS_LEFT_NOSRC, left as u64);
        }
    }

    /// SPIKE W3b: after `id`'s record was overwritten, each target of its old record that now
    /// has no incoming link (and is not the entry) goes into `id`'s new list, room permitting.
    fn keep_orphans(
        &mut self,
        id: u32,
        old: &[u32],
    ) {
        for &y in old {
            if y == id || y == self.entry || self.indeg.get(y as usize) > 0 {
                continue;
            }
            let now = self.links(id);
            if now.len() < self.params.width {
                let mut v = now.to_vec();
                v.push(y);
                self.set_list(id, &v);
                w1::add(w1::ORPHANS_KEPT, 1);
            } else {
                w1::add(w1::ORPHANS_LOST, 1);
            }
        }
    }

    /// SPIKE B1: insert `nodes` (all with vectors in `store`, none with a record in W) as one
    /// batch. Every new node searches W as it was before the batch (new records are linked to
    /// nothing yet, so the search cannot reach them), its prune pool also gets the other new
    /// nodes with exact distances (`own`), then the reverse links are grouped by target and each
    /// target is pruned once.
    fn insert_batch(
        &mut self,
        store: &AttributeStore,
        nodes: &[u64],
        own: bool,
        capped: bool,
    ) {
        let live_before = self.live;
        let mut ids: Vec<u32> = Vec::with_capacity(nodes.len());
        for &node in nodes {
            let id = node as u32;
            if self.vec_of(store, id).is_none() {
                continue;
            }
            self.set_list(id, &[]);
            self.clear_dead(id);
            self.live += 1;
            ids.push(id);
        }
        if ids.is_empty() {
            return;
        }
        let mut first = 0;
        if self.entry == EMPTY {
            self.entry = ids[0];
            first = 1;
        }
        let new: &[u32] = &ids[first..];
        // Phase 1 and 2: search and prune every new node against W-before; set its out-list.
        let mut outs: Vec<Vec<u32>> = Vec::with_capacity(new.len());
        for &id in new {
            let q = self.vec_of(store, id).expect("checked");
            let mut pool = vec![];
            let t_s = std::time::Instant::now();
            SCRATCH.with(|sc| {
                self.search_into(store, q, self.params.l_build, &mut sc.borrow_mut(), Some(&mut pool), &[]);
            });
            w1::since(w1::SEARCH, t_s);
            let t_p = std::time::Instant::now();
            if own {
                // Mode 3 caps the batch's own candidates at the nearest L_build of them.
                let others: Vec<u32> = new.iter().copied().filter(|&o| o != id).collect();
                let mut mine: Vec<(f32, u32)> = vec![];
                self.pool_batch(store, q, &others, &mut mine);
                if capped && mine.len() > self.params.l_build {
                    mine.sort_by(|a, b| a.0.total_cmp(&b.0));
                    mine.truncate(self.params.l_build);
                }
                pool.extend(mine);
            }
            let out = self.robust_prune(store, id, &mut pool, self.params.r);
            w1::since(w1::PRUNE, t_p);
            outs.push(out);
        }
        // Set all out-lists first, then group the reverse links by target.
        for (&id, out) in new.iter().zip(&outs) {
            self.set_list(id, out);
            self.note_prune(id, out.len());
        }
        let t_b = std::time::Instant::now();
        let mut rev: Vec<(u32, u32)> = Vec::new();
        for (&id, out) in new.iter().zip(&outs) {
            rev.extend(out.iter().map(|&m| (m, id)));
        }
        rev.sort_unstable();
        let mut i = 0;
        while i < rev.len() {
            let m = rev[i].0;
            let mut j = i;
            while j < rev.len() && rev[j].0 == m {
                j += 1;
            }
            let srcs: Vec<u32> = rev[i..j].iter().map(|x| x.1).collect();
            self.back_edges_grouped(store, m, &srcs);
            i = j;
        }
        w1::since(w1::BACK, t_b);
        w1::add(w1::INSERTS, new.len() as u64);
        let after = self.live;
        let p = (live_before + 1).next_power_of_two().max(64);
        if p <= after {
            let t_m = std::time::Instant::now();
            self.entry = self.medoid(store);
            w1::since(w1::MEDOID, t_m);
            w1::add(w1::MEDOID_N, 1);
        }
    }

    /// SPIKE B1: add `src -> m` for every `src` of `srcs` to target `m`'s list; one prune if
    /// the list would overflow, then the reachability guard as in `back_edges`.
    fn back_edges_grouped(
        &mut self,
        store: &AttributeStore,
        m: u32,
        srcs: &[u32],
    ) {
        let cur = self.links(m).to_vec();
        let add: Vec<u32> = srcs.iter().copied().filter(|s| !cur.contains(s)).collect();
        if add.is_empty() {
            return;
        }
        if cur.len() + add.len() <= self.params.width {
            let mut v = cur;
            v.extend_from_slice(&add);
            self.set_list(m, &v);
            return;
        }
        let Some(mv) = self.vec_of(store, m) else {
            return;
        };
        let mut pool: Vec<(f32, u32)> = Vec::with_capacity(cur.len() + add.len());
        let mut all: Vec<u32> = Vec::new();
        self.live_with_dead_neighbours(cur.iter().chain(add.iter()).copied(), m, &mut all);
        self.pool_batch(store, mv, &all, &mut pool);
        let t_bp = std::time::Instant::now();
        let nl = self.robust_prune(store, m, &mut pool, self.params.r);
        w1::since(w1::BACK_PRUNE, t_bp);
        self.set_list(m, &nl);
        self.note_prune(m, nl.len());
        for x in all {
            if nl.contains(&x) || x == self.entry || self.indeg.get(x as usize) > 0 {
                continue;
            }
            let now = self.links(m);
            if now.len() < self.params.width {
                let mut v = now.to_vec();
                v.push(x);
                self.set_list(m, &v);
            }
        }
    }

    /// Mark node `node`'s live record in this graph dead, if it has one; whether it had. The
    /// record keeps its links. The entry moves to a live neighbour, or to any live record.
    fn remove(
        &mut self,
        node: u64,
    ) -> bool {
        let id = node as u32;
        if !self.recs.contains(id) || self.is_dead(id) {
            return false;
        }
        self.mark_dead(id);
        self.live -= 1;
        if id == self.entry {
            self.entry = self
                .links(id)
                .iter()
                .copied()
                .find(|&x| !self.is_dead(x))
                .or_else(|| self.recs.ids().find(|&x| !self.is_dead(x)))
                .unwrap_or(EMPTY);
        }
        true
    }

    /// Insert `adds` (one at a time, or batched per `batch_mode`; a reissued id always goes one
    /// at a time, since it has an old record to overwrite).
    fn insert_adds(
        &mut self,
        store: &AttributeStore,
        adds: Vec<u64>,
    ) {
        let mode = batch_mode();
        if mode == 0 || adds.len() < 2 {
            for node in adds {
                self.insert(store, node);
            }
            return;
        }
        let (old, fresh): (Vec<u64>, Vec<u64>) =
            adds.into_iter().partition(|&n| self.recs.contains(n as u32));
        for node in old {
            self.insert(store, node);
        }
        if fresh.len() < 2 {
            for node in fresh {
                self.insert(store, node);
            }
        } else {
            self.insert_batch(store, &fresh, mode == 1 || mode == 3, mode == 3);
        }
    }

    /// Apply one unit of work's changes to this graph alone, `(node, add)` in the order they were
    /// staged: each node's last change counts. (Single-graph form, for the unit tests; the index
    /// applies through [`VectorSet::apply`].)
    pub fn apply(
        &mut self,
        changes: &mut Vec<(u64, bool)>,
        store: &AttributeStore,
    ) {
        let adds = last_changes(changes, |node| {
            self.remove(node);
        });
        self.insert_adds(store, adds);
    }

    /// Build: insert every `node` of `nodes` that has a vector of the index's dimension.
    pub fn build(
        &mut self,
        store: &AttributeStore,
        nodes: impl IntoIterator<Item = u64>,
    ) {
        // SPIKE R1: a progress line on stderr every 50k inserts (one thread; this is the build).
        let t0 = std::time::Instant::now();
        let mut n = 0u64;
        for node in nodes {
            if store
                .vec_f32(node, self.attr)
                .is_some_and(|v| v.len() == self.params.dim)
            {
                self.insert(store, node);
                n += 1;
                if n % 50_000 == 0 {
                    eprintln!("VBUILD {n} {:.1}s", t0.elapsed().as_secs_f64());
                }
            }
        }
        if n >= 50_000 {
            eprintln!("VBUILD done {n} {:.1}s", t0.elapsed().as_secs_f64());
        }
        if self.live > 0 {
            self.entry = self.medoid(store);
        }
    }

    /// The `k` nearest live nodes to `q`, searched at L = max(efRuntime, k): `(node, squared
    /// distance)`, closest first.
    #[must_use]
    pub fn query(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
    ) -> Vec<(u64, f32)> {
        let l = self.params.ef_runtime.max(k);
        let mut res =
            SCRATCH.with(|sc| self.search_into(store, q, l, &mut sc.borrow_mut(), None, &[]));
        res.truncate(k);
        res.into_iter().map(|(d, s)| (u64::from(s), d)).collect()
    }
}

/// Sort `changes` by node (stable), call `remove` for each node once, and return the nodes whose
/// last change is an add. Clears `changes`.
fn last_changes(
    changes: &mut Vec<(u64, bool)>,
    mut remove: impl FnMut(u64),
) -> Vec<u64> {
    changes.sort_by_key(|c| c.0);
    let mut adds: Vec<u64> = vec![];
    let mut i = 0;
    while i < changes.len() {
        let mut j = i;
        while j + 1 < changes.len() && changes[j + 1].0 == changes[i].0 {
            j += 1;
        }
        let (node, add) = changes[j];
        remove(node);
        if add {
            adds.push(node);
        }
        i = j + 1;
    }
    changes.clear();
    adds
}

/// SPIKE W2: what a version holds per native vector index: a list of frozen graphs (their links
/// never change again) and the write graph W. The list is an `Arc` of `Arc`s: a version's clone
/// shares it, a writer's freeze copies only the list of pointers, so a reader keeps its own.
///
/// SPIKE W3b: every graph is keyed by node id. New records always go to W. How deletes are
/// stored (`tomb`):
/// - (a) `false`, one dead bitmap per graph: a removal marks the id dead in every graph that
///   holds a live record of it (looking in each frozen graph's directory; a frozen graph's links
///   never change, its dead bitmap does). A reader checks only the candidate's own graph.
/// - (b) `true`, tombstones in W: a removal writes only W's dead set (a tombstone), which freezes
///   with W. A record of id x in graph i is dead iff graph i's set has x, or some newer graph has
///   a tombstone **or a record** of x (a newer record means x was updated or reissued since).
#[derive(Clone)]
pub struct VectorSet {
    params: VectorParams,
    attr: u16,
    /// A graph freezes when an apply leaves W with this many live nodes; 0 = never.
    f: usize,
    /// (b) when true, (a) when false.
    tomb: bool,
    /// SPIKE W4: the main graph, older than every frozen graph; built at CREATE INDEX (when
    /// `build_main`) and replaced only by a merge's publish. Empty until then.
    pub main: Arc<VectorIndex>,
    pub frozen: Arc<Vec<Arc<VectorIndex>>>,
    pub w: Arc<VectorIndex>,
    /// SPIKE W4: frozen graphs consumed by merges so far: `frozen[i]` is the (`merged` + i)-th
    /// graph frozen in this index. Never falls in a published version.
    pub merged: u64,
    /// SPIKE W4: merges published into this index.
    pub merges: u64,
    /// SPIKE W4: set while a merge of this index runs (one at a time). Shared by every version of
    /// one index instance, so it is also the instance's identity (a re-created index has another).
    merging: Arc<std::sync::atomic::AtomicBool>,
    /// SPIKE W4: whether `build` builds main (merges on) or W2's frozen chunks.
    build_main: bool,
    /// SPIKE C1: main is still being built on the builder pool: KNN answers "under construction",
    /// and no merge starts. Cleared only by the build's publish (or a writer's rebase onto it).
    pub building: bool,
    /// SPIKE MF: folds published into this index (a fold changes the frozen list, not `merged`).
    pub folds: u64,
    /// SPIKE MF: where the running merge's consumed prefix ends, in frozen-graph count (`merged`
    /// plus the spans it took); 0 when no merge runs. Shared by every version, like `merging`.
    merge_end: Arc<std::sync::atomic::AtomicU64>,
    /// SPIKE MF: set while this index's fold job runs (one at a time).
    folding: Arc<std::sync::atomic::AtomicBool>,
}

impl VectorSet {
    #[must_use]
    pub fn new(
        params: VectorParams,
        attr: u16,
    ) -> Self {
        let f = std::env::var("FALKORDB_VECTOR_F")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut s = Self::with(params, attr, f, tomb_mode_env());
        s.build_main = w4::on();
        s
    }

    #[must_use]
    pub fn with(
        params: VectorParams,
        attr: u16,
        f: usize,
        tomb: bool,
    ) -> Self {
        // SPIKE T1: read the delete-step switch now, so arm D records prune degrees from the start.
        let _ = delstep();
        w5::set(w5::MAIN_LBUILD, params.l_build);
        Self {
            w: Arc::new(VectorIndex::new(Self::w_params(&params), attr)),
            main: Arc::new(VectorIndex::new(params.clone(), attr)),
            params,
            attr,
            f,
            tomb,
            frozen: Arc::new(Vec::new()),
            merged: 0,
            merges: 0,
            merging: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            build_main: false,
            building: false,
            folds: 0,
            merge_end: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            folding: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// SPIKE MF: frozen graphs this version's list stands for, past `merged` (spans summed).
    #[must_use]
    pub fn frozen_span(&self) -> u64 {
        self.frozen.iter().map(|g| u64::from(g.span)).sum()
    }

    /// SPIKE MF: the index in the frozen list of the first entry the running merge did not take
    /// (0 when no merge runs), if its prefix ends on an entry boundary of this list.
    fn fold_tail(&self) -> Option<usize> {
        let end = self.merge_end.load(std::sync::atomic::Ordering::SeqCst);
        if end == 0 {
            return Some(0);
        }
        if end < self.merged {
            return None;
        }
        let mut at = self.merged;
        for (i, g) in self.frozen.iter().enumerate() {
            if at == end {
                return Some(i);
            }
            at += u64::from(g.span);
        }
        (at == end).then_some(self.frozen.len())
    }

    /// SPIKE MF: frozen graphs waiting behind the running merge to be folded: all the entries
    /// the merge did not take but the first, which is P (or the oldest graph, which the first
    /// fold step copies as P's start). A read searches P plus these.
    #[must_use]
    pub fn unfolded(&self) -> usize {
        if !fc::on() {
            return 0;
        }
        // SPIKE PL: the graphs a read searches beyond main.
        if pl::on() {
            return self.frozen.len();
        }
        if wc::on() {
            return self
                .wc_base()
                .map_or(0, |b| self.frozen.len().saturating_sub(b + 1));
        }
        self.fold_tail()
            .map_or(0, |i| self.frozen.len().saturating_sub(i + 1))
    }

    /// SPIKE WC: entries of a frozen-list entry, as the freeze counts them.
    fn entries_of(g: &VectorIndex) -> u64 {
        g.live() + if mw::tombs() { g.dead_count() } else { 0 }
    }

    /// SPIKE WC: whether the first graph is ready for a merge: no merge runs and it holds F
    /// entries (any size while draining).
    fn wc_ready(&self) -> bool {
        self.merge_end.load(std::sync::atomic::Ordering::SeqCst) == 0
            && self.frozen.first().is_some_and(|g| {
                wc::drain() || (self.f > 0 && Self::entries_of(g) >= self.f as u64)
            })
    }

    /// SPIKE WC: the fold's base, in the frozen list: the first entry behind the running merge,
    /// or the one after the first graph when that graph is ready for the next merge.
    fn wc_base(&self) -> Option<usize> {
        let i = self.fold_tail()?;
        if wc::pfreeze() {
            // Every full graph behind the merge waits for a merge as it is: the base is the first
            // one under F (B2's first build checked only the first, so a second full P kept
            // growing, and its steps were discarded when the merge took the first).
            let mut b = i;
            if i == 0
                && wc::drain()
                && self.merge_end.load(std::sync::atomic::Ordering::SeqCst) == 0
                && !self.frozen.is_empty()
            {
                b = 1;
            }
            while self
                .frozen
                .get(b)
                .is_some_and(|g| self.f > 0 && Self::entries_of(g) >= self.f as u64)
            {
                b += 1;
                // Planted bug 5: B2's first build, the first graph behind the merge checked alone.
                if fc::bug() == 5 {
                    break;
                }
            }
            return Some(b);
        }
        Some(if i == 0 && self.wc_ready() { 1 } else { i })
    }

    /// SPIKE WC: entries (live + dead) in the graphs waiting to be folded.
    #[must_use]
    pub fn unfolded_vecs(&self) -> u64 {
        if !wc::on() {
            return 0;
        }
        // SPIKE PL2: every entry not yet in main (every graph in the list, the merge's inputs
        // and folded graphs too). Planted bug 10: only graphs no fold made (PL's miss).
        if pl::v2() {
            return self
                .frozen
                .iter()
                .filter(|g| fc::bug() != 10 || g.span <= 1)
                .map(|g| Self::entries_of(g))
                .sum();
        }
        // SPIKE PL: entries not yet folded (unready graphs).
        if pl::on() {
            return self
                .frozen
                .iter()
                .filter(|g| !g.pl.is_ready())
                .map(|g| Self::entries_of(g))
                .sum();
        }
        self.wc_base().map_or(0, |b| {
            self.frozen
                .iter()
                .skip(b + 1)
                .map(|g| Self::entries_of(g))
                .sum()
        })
    }

    /// SPIKE MF: W's entries as the freeze counts them.
    #[must_use]
    pub fn w_entries(&self) -> u64 {
        self.w.live() + if mw::tombs() { self.w.dead_count() } else { 0 }
    }

    /// SPIKE MF: whether writes must wait: the cap is on, W is full, and N graphs wait unfolded.
    #[must_use]
    pub fn capped(&self) -> bool {
        if pl::v2() {
            return self.cap_reason() != 0;
        }
        if wc::on() {
            let (g, v) = (wc::cap_graphs(), wc::cap_vecs());
            return (g > 0 && self.unfolded() as u64 > g) || (v > 0 && self.unfolded_vecs() > v);
        }
        let cap = fc::cap();
        cap > 0 && self.f > 0 && self.w_entries() >= self.f as u64 && self.unfolded() as u64 >= cap
    }

    /// SPIKE PL2: the bound on entries not yet in main: max(`CAP_FRAC` of main, `CAP_FLOOR`).
    #[must_use]
    pub fn pl2_cap_vecs(&self) -> u64 {
        ((self.main.live as f64 * pl::CAP_FRAC) as u64).max(pl::cap_floor())
    }

    /// SPIKE PL2: why writes must wait: 1 = more than `WC_CAP_GRAPHS` graphs a read searches
    /// besides main, 2 = more entries not in main than [`Self::pl2_cap_vecs`], 3 = both, 0 = none.
    #[must_use]
    pub fn cap_reason(&self) -> u8 {
        let g = wc::cap_graphs();
        let graphs = g > 0 && self.frozen.len() as u64 > g;
        let vecs = self.unfolded_vecs() > self.pl2_cap_vecs();
        u8::from(graphs) | (u8::from(vecs) << 1)
    }

    /// SPIKE PL2: the smallest run the merger pops: max(`MIN_FRAC` of main, `MIN_FLOOR`).
    #[must_use]
    pub fn pl2_min_merge(&self) -> u64 {
        ((self.main.live as f64 * pl::MIN_FRAC) as u64).max(pl::min_floor())
    }

    /// SPIKE PL2: no commit for the quiet second: the newest graph in the list froze (or its
    /// inputs did, for a P) over `QUIET_NS` ago.
    #[must_use]
    pub fn pl2_idle(&self) -> bool {
        let newest = self
            .frozen
            .iter()
            .map(|g| g.pl.t_frozen.load(std::sync::atomic::Ordering::SeqCst))
            .max()
            .unwrap_or(0);
        w4::unix_ns().saturating_sub(newest) >= pl::QUIET_NS
    }

    /// SPIKE PL2: whether the merger may pop the ready run at the head now: it holds the minimum,
    /// or the quiet second passed (or DRAIN). Returns (may, below the minimum).
    /// Planted bug 9: any ready head run (no minimum).
    #[must_use]
    pub fn pl2_merge_ok(&self) -> (bool, bool) {
        let run = self.pl_merge_run();
        if run.is_empty() {
            return (false, false);
        }
        let n: u64 = run.iter().map(|g| Self::entries_of(g)).sum();
        let below = n < self.pl2_min_merge();
        // SPIKE PL3: below the minimum, the quiet second (or DRAIN) releases a head run of one
        // graph only; a longer one is folded into one graph first (`pl3_claim_head_fold`).
        // Planted bug 13 (the merger takes the whole head run) keeps PL2's release.
        let release = wc::drain() || self.pl2_idle();
        let release = if pl::v3() && fc::bug() != 13 {
            release && self.pl3_head_run_len() == 1
        } else {
            release
        };
        (!below || fc::bug() == 9 || release, below)
    }

    /// SPIKE PL3: how many ready, unclaimed graphs in a row start the list (the head run).
    #[must_use]
    pub fn pl3_head_run_len(&self) -> usize {
        self.frozen.iter().take_while(|g| g.pl.is_ready() && !g.pl.is_claimed()).count()
    }

    /// SPIKE PL3: a head fold to claim, if the merger is free and the head (ready, unclaimed) is
    /// below the minimum merge: the head run, oldest first, up to the graph that brings it to the
    /// minimum, cut where it would pass `P_MAX`; at least two graphs. Claimed only once it reaches
    /// the minimum, or after the quiet second (or DRAIN). Planted bug 14: it does not stop at the
    /// minimum (the whole head run up to `P_MAX`).
    #[must_use]
    pub fn pl3_claim_head_fold(&self) -> Option<Vec<Arc<VectorIndex>>> {
        if !pl::v3() || self.merge_running() {
            return None;
        }
        let head = self.frozen.first()?;
        if !head.pl.is_ready() || head.pl.is_claimed() {
            return None;
        }
        let min = self.pl2_min_merge();
        if Self::entries_of(head) >= min {
            return None;
        }
        let cap = pl::p_max();
        let mut total = 0u64;
        let mut j = 0;
        let n = self.pl3_head_run_len();
        while j < n {
            let e = Self::entries_of(&self.frozen[j]);
            if total + e > cap {
                pl::add(pl::CUT_BY_PMAX, 1);
                break;
            }
            total += e;
            j += 1;
            if total >= min && fc::bug() != 14 {
                break;
            }
        }
        if j < 2 || !(total >= min || wc::drain() || self.pl2_idle()) {
            return None;
        }
        let run = self.frozen[..j].to_vec();
        Self::pl_claim_all(&run).then_some(run)
    }

    /// SPIKE PL3: whether the merger is free and a fold owns the head (the merger waits for it).
    #[must_use]
    pub fn pl3_head_folding(&self) -> bool {
        !self.merge_running()
            && self.frozen.first().is_some_and(|h| h.pl.is_claimed() && !h.pl.is_by_merger())
    }

    /// SPIKE PL4: the open P: the oldest unsealed entry (everything before it is sealed: a filled
    /// slot). `None` when every entry is sealed.
    #[must_use]
    pub fn pl4_open(&self) -> Option<usize> {
        self.frozen.iter().position(|g| !g.pl.is_ready())
    }

    /// SPIKE PL4: seal `g` (a filled slot from now on) if it holds the minimum merge or `P_MAX`
    /// entries; whether it did. `lone`: a graph sealed with no fold (counted apart).
    pub fn pl4_seal_if_full(
        &self,
        g: &VectorIndex,
        lone: bool,
    ) -> bool {
        let e = Self::entries_of(g);
        let (min, cap) = (self.pl2_min_merge(), pl::p_max());
        // SPIKE PL5: at the minimum only on the merger's request (free, no sealed slot ahead);
        // otherwise only at `P_MAX`. Planted bug 19: PL4's rule (the minimum, merger busy or not).
        if pl::v5() && fc::bug() != 19 {
            let reason = if e >= cap {
                pl::SEAL_PMAX
            } else if e >= min && self.pl5_merger_asks(g) {
                if lone { pl::SEAL_ASK } else { pl::SEAL_MIN }
            } else {
                return false;
            };
            g.pl.set_ready();
            pl::add(reason, 1);
            return true;
        }
        if e < min && e < cap {
            return false;
        }
        g.pl.set_ready();
        pl::add(
            if lone {
                pl::SEAL_LONE
            } else if e >= min {
                pl::SEAL_MIN
            } else {
                pl::SEAL_PMAX
            },
            1,
        );
        true
    }

    /// SPIKE PL5: whether the merger asks for the open P `g`: it is free, and no sealed slot
    /// (other than `g`) waits for it.
    #[must_use]
    pub fn pl5_merger_asks(
        &self,
        g: &VectorIndex,
    ) -> bool {
        !self.merge_running()
            && !self
                .frozen
                .iter()
                .any(|h| h.pl.is_ready() && !h.pl.is_by_merger() && !std::ptr::eq(&**h, g))
    }

    /// SPIKE PL5: what the free merger waits for, if anything: `Some(true)` a fold step that owns
    /// the open P and will take it to the minimum (the seal waits for the step to publish),
    /// `Some(false)` the minimum; `None` when a merge runs, a sealed slot waits, or nothing waits.
    #[must_use]
    pub fn pl5_hold(&self) -> Option<bool> {
        if self.merge_running() || self.frozen.is_empty() || !self.pl_merge_run().is_empty() {
            return None;
        }
        let open = self.pl4_open()?;
        let base = &self.frozen[open];
        if !base.pl.is_claimed() || base.pl.is_by_merger() {
            return Some(false);
        }
        let total: u64 = self.frozen[open..]
            .iter()
            .take_while(|g| g.pl.is_claimed() && !g.pl.is_by_merger())
            .map(|g| Self::entries_of(g))
            .sum();
        Some(total >= self.pl2_min_merge())
    }

    /// SPIKE PL4: the next fold step, claimed: the open P and every frozen graph waiting behind
    /// it, oldest first, cut where P would pass `P_MAX`. None while a fold owns the open P (one
    /// step at a time), or when nothing waits behind it. On the way it seals: an open entry
    /// already at the minimum or `P_MAX` (a lone graph: no fold), an open P the next graph would
    /// take past `P_MAX`, and, after the quiet second, an open P with nothing behind it.
    /// Planted bug 16: the step starts at the first unclaimed entry, sealed or not (a sealed P
    /// keeps growing).
    #[must_use]
    pub fn pl4_claim_fold(&self) -> Option<Vec<Arc<VectorIndex>>> {
        let n = self.frozen.len();
        let mut i = if fc::bug() == 16 {
            self.frozen.iter().position(|g| !g.pl.is_claimed())?
        } else {
            self.pl4_open()?
        };
        loop {
            let base = &self.frozen[i];
            // SPIKE PL5: planted bug 18: the merger's request seals the open P while a fold step
            // owns it (a seal in the middle of a step).
            if pl::v5()
                && fc::bug() == 18
                && base.pl.is_claimed()
                && !base.pl.is_by_merger()
                && !base.pl.is_ready()
                && Self::entries_of(base) >= self.pl2_min_merge()
                && self.pl5_merger_asks(base)
            {
                base.pl.set_ready();
                pl::add(pl::SEAL_ASK, 1);
            }
            if base.pl.is_claimed() {
                return None;
            }
            if fc::bug() != 16 && self.pl4_seal_if_full(base, true) {
                i += 1;
                if i >= n {
                    return None;
                }
                continue;
            }
            if i + 1 >= n {
                if self.pl2_idle() && !base.pl.is_ready() {
                    base.pl.set_ready();
                    pl::add(pl::SEAL_IDLE, 1);
                }
                return None;
            }
            let cap = pl::p_max();
            let mut total = Self::entries_of(base);
            let mut j = i + 1;
            while j < n {
                let e = Self::entries_of(&self.frozen[j]);
                if total + e > cap {
                    pl::add(pl::CUT_BY_PMAX, 1);
                    break;
                }
                total += e;
                j += 1;
            }
            if j == i + 1 {
                // The next graph alone would take P past `P_MAX`: P is as full as it gets.
                base.pl.set_ready();
                pl::add(pl::SEAL_PMAX, 1);
                i += 1;
                continue;
            }
            let run = self.frozen[i..j].to_vec();
            return Self::pl_claim_all(&run).then_some(run);
        }
    }

    /// SPIKE PL4: the list's composition, as [`pl::comp`] takes it: the merge's input, sealed
    /// slots waiting, the open P, the inputs a fold in flight claimed behind it, and frozen graphs
    /// waiting unclaimed (main not counted; an empty graph counted too).
    #[must_use]
    pub fn pl4_comp(&self) -> [u64; 5] {
        let mut c = [0u64; 5];
        let open = self.pl4_open();
        for (i, g) in self.frozen.iter().enumerate() {
            let k = if g.pl.is_by_merger() {
                0
            } else if g.pl.is_ready() {
                1
            } else if Some(i) == open {
                2
            } else if g.pl.is_claimed() {
                3
            } else {
                4
            };
            c[k] += 1;
        }
        c
    }

    /// SPIKE PL2: graphs a read searches besides main and the merge's inputs, counting each run a
    /// fold task owns as the one graph it becomes.
    #[must_use]
    pub fn pl2_waiting(&self) -> usize {
        let mut n = 0;
        let mut in_fold = false;
        for g in self.frozen.iter() {
            if g.pl.is_by_merger() {
                in_fold = false;
                continue;
            }
            if g.pl.is_claimed() {
                if !in_fold {
                    n += 1;
                }
                in_fold = true;
            } else {
                n += 1;
                in_fold = false;
            }
        }
        n
    }

    /// SPIKE PL2: a fold to claim, if more than `N` graphs wait ([`Self::pl2_waiting`]): the first
    /// run, oldest first, of at least two ready, unclaimed graphs in a row, each under `P_MAX`
    /// entries, cut where it would pass `P_MAX`. Claimed. Planted bug 11: no `P_MAX`.
    #[must_use]
    pub fn pl2_claim_fold(&self) -> Option<Vec<Arc<VectorIndex>>> {
        if self.pl2_waiting() <= pl::N {
            return None;
        }
        let cap = if fc::bug() == 11 { u64::MAX } else { pl::p_max() };
        let ok = |g: &Arc<VectorIndex>| {
            g.pl.is_ready() && !g.pl.is_claimed() && Self::entries_of(g) < cap
        };
        let n = self.frozen.len();
        let mut i = 0;
        while i < n {
            if !ok(&self.frozen[i]) {
                i += 1;
                continue;
            }
            let mut total = 0u64;
            let mut j = i;
            while j < n && ok(&self.frozen[j]) {
                let e = Self::entries_of(&self.frozen[j]);
                if total + e > cap {
                    pl::add(pl::CUT_BY_PMAX, 1);
                    break;
                }
                total += e;
                j += 1;
            }
            if j - i >= 2 {
                let run = self.frozen[i..j].to_vec();
                if Self::pl_claim_all(&run) {
                    return Some(run);
                }
                return None;
            }
            i += 1;
        }
        None
    }

    /// SPIKE MF: what the fold folds next: the first entry behind the running merge (P, or the
    /// oldest graph) and the one after it. `None` when there is nothing to fold.
    /// SPIKE WC: the base and every graph after it (all that wait behind it).
    #[must_use]
    pub fn fold_input(&self) -> Option<(Arc<VectorIndex>, Vec<Arc<VectorIndex>>)> {
        if !fc::on() || pl::on() {
            return None;
        }
        if wc::on() {
            let b = self.wc_base()?;
            return (self.frozen.len() >= b + 2)
                .then(|| (Arc::clone(&self.frozen[b]), self.frozen[b + 1..].to_vec()));
        }
        let i = self.fold_tail()?;
        (self.frozen.len() >= i + 2)
            .then(|| (Arc::clone(&self.frozen[i]), vec![Arc::clone(&self.frozen[i + 1])]))
    }

    /// SPIKE MF: claim this index's fold job; whether this caller got it.
    #[must_use]
    pub fn try_begin_fold(&self) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        self.folding.compare_exchange(false, true, SeqCst, SeqCst).is_ok()
    }

    /// SPIKE MF: the flag `try_begin_fold` set, for the job to clear.
    #[must_use]
    pub fn folding_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.folding)
    }

    /// SPIKE MF: the running merge's prefix end (see `merge_end`), for the merge job to set and
    /// clear.
    #[must_use]
    pub fn merge_end_cell(&self) -> Arc<std::sync::atomic::AtomicU64> {
        Arc::clone(&self.merge_end)
    }

    /// SPIKE MF: this published version with `base` and `next` (adjacent, behind the running
    /// merge, by identity) replaced by `p`, if they still are. `None`: discard.
    #[must_use]
    pub fn install_fold(
        &self,
        base: &Arc<VectorIndex>,
        next: &[Arc<VectorIndex>],
        p: Arc<VectorIndex>,
    ) -> Option<Self> {
        let i = self.fold_tail()?;
        let n = next.len();
        let j = (i..self.frozen.len().saturating_sub(n)).find(|&j| {
            Arc::ptr_eq(&self.frozen[j], base)
                && self.frozen[j + 1..=j + n]
                    .iter()
                    .zip(next)
                    .all(|(a, b)| Arc::ptr_eq(a, b))
        })?;
        // SPIKE WC: never fold into the graph the next merge is about to take.
        if wc::on() && j == 0 && self.wc_ready() {
            return None;
        }
        let mut list: Vec<Arc<VectorIndex>> = self.frozen[..j].to_vec();
        list.push(p);
        list.extend(self.frozen[j + 1 + n..].iter().cloned());
        let mut s = self.clone();
        s.frozen = Arc::new(list);
        if fc::bug() != 2 {
            s.folds += 1;
        }
        Some(s)
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.params.dim
    }

    /// SPIKE PL: claim every graph of `run`, or none (a graph another task claimed first: the
    /// ones taken are released).
    #[must_use]
    pub fn pl_claim_all(run: &[Arc<VectorIndex>]) -> bool {
        for (i, g) in run.iter().enumerate() {
            if !g.pl.claim() {
                for h in &run[..i] {
                    h.pl.release();
                }
                pl::add(pl::CLAIM_FAILS, 1);
                return false;
            }
        }
        true
    }

    /// SPIKE PL: the longest run of ready, unclaimed entries starting at the head; empty when the
    /// head is not ready or a task owns it. Planted bug 7: the first such run anywhere.
    #[must_use]
    pub fn pl_merge_run(&self) -> Vec<Arc<VectorIndex>> {
        let ok = |g: &Arc<VectorIndex>| g.pl.is_ready() && !g.pl.is_claimed();
        // SPIKE PL4: the sealed head alone. Planted bug 15: the head whether sealed or not (the
        // merger takes the open P).
        if pl::v4() {
            return self
                .frozen
                .first()
                .filter(|g| !g.pl.is_claimed() && (g.pl.is_ready() || fc::bug() == 15))
                .cloned()
                .into_iter()
                .collect();
        }
        // SPIKE PL3: exactly one graph, the head. Planted bug 12: the first ready graph anywhere
        // (P2 while slot 1 is empty); bug 13: the whole head run (PL2's rule).
        if pl::v3() && fc::bug() != 13 {
            let from = if fc::bug() == 12 {
                self.frozen.iter().position(ok).unwrap_or(self.frozen.len())
            } else {
                0
            };
            return self.frozen.get(from).filter(|g| ok(g)).cloned().into_iter().collect();
        }
        let from = if fc::bug() == 7 {
            self.frozen.iter().position(ok).unwrap_or(self.frozen.len())
        } else {
            0
        };
        self.frozen[from..].iter().take_while(|g| ok(g)).cloned().collect()
    }

    /// SPIKE PL: whether the head is not ready (or owned) while a ready, unclaimed entry waits
    /// behind it: the merger is held by order.
    #[must_use]
    pub fn pl_head_blocked(&self) -> bool {
        self.frozen.first().is_some_and(|h| !h.pl.is_ready() || h.pl.is_claimed())
            && self.frozen.iter().any(|g| g.pl.is_ready() && !g.pl.is_claimed())
    }

    /// SPIKE PL: the writer's fold tasks: each maximal run of consecutive unclaimed, unready
    /// graphs, cut into runs of `RUN_VECS` entries or `RUN_GRAPHS` graphs; the rest of a run too
    /// when it can no longer grow (an entry follows it) or `all` (the quiet second; DRAIN). A rest
    /// of one graph is marked ready instead (nothing to fold). Each returned run is claimed.
    #[must_use]
    pub fn pl_claim_folds(
        &self,
        all: bool,
    ) -> Vec<Vec<Arc<VectorIndex>>> {
        let all = all || wc::drain();
        let free = |g: &Arc<VectorIndex>| !g.pl.is_ready() && !g.pl.is_claimed();
        let n = self.frozen.len();
        let mut runs = vec![];
        let mut i = 0;
        while i < n {
            if !free(&self.frozen[i]) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < n && free(&self.frozen[j]) {
                j += 1;
            }
            let mut s = i;
            let mut vecs = 0u64;
            for k in i..j {
                vecs += Self::entries_of(&self.frozen[k]);
                if vecs >= pl::RUN_VECS || k + 1 - s >= pl::RUN_GRAPHS {
                    runs.push(self.frozen[s..=k].to_vec());
                    s = k + 1;
                    vecs = 0;
                }
            }
            if s < j && (j < n || all) {
                runs.push(self.frozen[s..j].to_vec());
            }
            i = j;
        }
        runs.retain(|run| {
            if !Self::pl_claim_all(run) {
                return false;
            }
            if run.len() == 1 {
                run[0].pl.set_ready();
                run[0].pl.release();
                return false;
            }
            true
        });
        runs
    }

    /// SPIKE PL: re-fold: the first run of more than `REFOLD` ready, unclaimed entries in a row,
    /// claimed (the caller checks a merge runs). Planted bug 8: every ready, unclaimed entry,
    /// in a row or not.
    #[must_use]
    pub fn pl_claim_refold(&self) -> Option<Vec<Arc<VectorIndex>>> {
        let ok = |g: &Arc<VectorIndex>| g.pl.is_ready() && !g.pl.is_claimed();
        if fc::bug() == 8 {
            let run: Vec<_> = self.frozen.iter().filter(|g| ok(g)).cloned().collect();
            return (run.len() > pl::REFOLD && Self::pl_claim_all(&run)).then_some(run);
        }
        let n = self.frozen.len();
        let mut i = 0;
        while i < n {
            if !ok(&self.frozen[i]) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < n && ok(&self.frozen[j]) {
                j += 1;
            }
            if j - i > pl::REFOLD {
                let run = self.frozen[i..j].to_vec();
                if Self::pl_claim_all(&run) {
                    return Some(run);
                }
            }
            i = j;
        }
        None
    }

    /// SPIKE PL: this published version with `p` in place of exactly `run` (consecutive, by
    /// identity), if it still is there. Returns the version, P's position and whether an older
    /// entry is still unfolded (this fold finished before an older one). Planted bug 6: P goes
    /// to the end of the list; bug 8 (with its re-fold): a run not in a row goes where its first
    /// graph was.
    #[must_use]
    pub fn install_pl_fold(
        &self,
        run: &[Arc<VectorIndex>],
        p: &Arc<VectorIndex>,
    ) -> Option<(Self, usize, bool)> {
        let pos: Vec<usize> = run
            .iter()
            .map(|g| self.frozen.iter().position(|x| Arc::ptr_eq(x, g)))
            .collect::<Option<_>>()?;
        let bug = fc::bug();
        if !pos.windows(2).all(|w| w[1] == w[0] + 1) && bug != 8 {
            return None;
        }
        let at = pos[0];
        let mut list = Vec::with_capacity(self.frozen.len() + 1 - run.len());
        for (i, g) in self.frozen.iter().enumerate() {
            if i == at && bug != 6 {
                list.push(Arc::clone(p));
            }
            if !pos.contains(&i) {
                list.push(Arc::clone(g));
            }
        }
        if bug == 6 {
            list.push(Arc::clone(p));
        }
        // SPIKE PL2: an older slot a fold still owns (every graph is ready there).
        let out_of_order = if pl::v2() {
            self.frozen[..at].iter().any(|g| g.pl.is_claimed() && !g.pl.is_by_merger())
        } else {
            self.frozen[..at].iter().any(|g| !g.pl.is_ready())
        };
        let mut s = self.clone();
        s.frozen = Arc::new(list);
        s.folds += 1;
        Some((s, at, out_of_order))
    }

    /// SPIKE PL: whether this index's merge flag is set (a merge runs).
    #[must_use]
    pub fn merge_running(&self) -> bool {
        self.merging.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// SPIKE PL: when the newest unclaimed, unready graph froze (unix ns); 0 when none.
    #[must_use]
    pub fn pl_newest_free_frozen(&self) -> u64 {
        self.frozen
            .iter()
            .rev()
            .find(|g| !g.pl.is_ready() && !g.pl.is_claimed())
            .map_or(0, |g| g.pl.t_frozen.load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Graphs searched per query: main (once it has nodes), the frozen ones and W.
    #[must_use]
    pub fn graphs(&self) -> usize {
        self.frozen.len() + 1 + usize::from(self.main.entry != EMPTY)
    }

    /// SPIKE W5: W's settings: main's, with L_build from `FALKORDB_VECTOR_W_LBUILD` when set.
    fn w_params(params: &VectorParams) -> VectorParams {
        let mut p = params.clone();
        if w5::w_lbuild() > 0 {
            p.l_build = w5::w_lbuild();
        }
        w5::set(w5::W_LBUILD, p.l_build);
        p
    }

    fn freeze_w(&mut self) {
        let mut full = std::mem::replace(
            &mut self.w,
            Arc::new(VectorIndex::new(Self::w_params(&self.params), self.attr)),
        );
        // A frozen graph's links never change: its in-degrees are not needed.
        Arc::make_mut(&mut full).indeg = CowVec::new(0);
        if pl::on() {
            full.pl.t_frozen.store(w4::unix_ns(), std::sync::atomic::Ordering::SeqCst);
            // A graph of F entries goes to the merger as it is. SPIKE PL2: every graph does (a
            // filled slot); a fold is only a compaction of filled slots.
            // SPIKE PL4: a frozen graph waits for the fold (or a lone seal: `pl4_claim_fold`).
            if !pl::v4() && (pl::v2() || (self.f > 0 && Self::entries_of(&full) >= self.f as u64)) {
                full.pl.set_ready();
                pl::add(pl::READY_FULL, 1);
            }
        }
        pl6::written(Self::entries_of(&full));
        Arc::make_mut(&mut self.frozen).push(full);
        w1::add(w1::FREEZES, 1);
    }

    /// SPIKE W3b: remove `node` from the index, per the dead-state mode.
    fn remove_everywhere(
        &mut self,
        node: u64,
    ) {
        let t = std::time::Instant::now();
        let id = node as u32;
        w1::add(w1::REMOVES, 1);
        if self.tomb {
            // (b): W only. A tombstone even when W has no record of the id.
            w1::add(w1::DEL_PROBES, 1);
            let w = Arc::make_mut(&mut self.w);
            if !w.remove(node) && !w.dead.contains(id) {
                w.mark_dead(id);
            }
        } else {
            // (a): every graph with a live record of the id (main too; (a) never merges).
            if self.main.recs.contains(id) && !self.main.dead.contains(id) {
                let m = Arc::make_mut(&mut self.main);
                m.mark_dead(id);
                m.live -= 1;
            }
            for i in 0..self.frozen.len() {
                w1::add(w1::DEL_PROBES, 1);
                let g = &self.frozen[i];
                if !g.recs.contains(id) || g.dead.contains(id) {
                    continue;
                }
                if Arc::strong_count(&self.frozen) > 1 {
                    w1::add(w1::FROZEN_COW_B, (self.frozen.len() * 8) as u64);
                }
                let list = Arc::make_mut(&mut self.frozen);
                if Arc::strong_count(&list[i]) > 1 {
                    w1::add(
                        w1::FROZEN_COW_B,
                        (std::mem::size_of::<VectorIndex>() + list[i].indeg.pages.len() * 8) as u64,
                    );
                }
                let g = Arc::make_mut(&mut list[i]);
                g.mark_dead(id);
                g.live -= 1;
            }
            w1::add(w1::DEL_PROBES, 1);
            Arc::make_mut(&mut self.w).remove(node);
        }
        w1::since(w1::NS_REMOVE, t);
    }

    /// Apply staged changes (in this version's own copy): removals per the dead-state mode, then
    /// inserts into W; freeze W if it reached F.
    pub fn apply(
        &mut self,
        changes: &mut Vec<(u64, bool)>,
        store: &AttributeStore,
    ) {
        let t0 = std::time::Instant::now();
        let shared = Arc::strong_count(&self.w) > 1;
        let w = Arc::make_mut(&mut self.w);
        if shared {
            w1::since(w1::MAKE_MUT_W, t0);
            w1::add(w1::W_CLONE_B, w.page_table_bytes());
        }
        let t1 = std::time::Instant::now();
        let mut removed: Vec<u64> = vec![];
        let adds = last_changes(changes, |node| removed.push(node));
        let ev = if d4::on() { format!("apply(rm={removed:?},add={adds:?}") } else { String::new() };
        if wc::on() {
            self.apply_per_commit(removed, adds, store);
            w1::since(w1::APPLY, t1);
            mw::set_state(self);
            if d4::on() {
                self.d4_check(store, &format!("{ev},froze=commit)"));
            }
            return;
        }
        for node in removed {
            self.remove_everywhere(node);
        }
        Arc::make_mut(&mut self.w).insert_adds(store, adds);
        w1::since(w1::APPLY, t1);
        let mut froze = false;
        // SPIKE MW: with FREEZE_TOMBS, tombstones and dead records count as entries too.
        let entries = self.w.live() + if mw::tombs() { self.w.dead_count() } else { 0 };
        let force = entries > 0 && fc::FORCE.swap(false, std::sync::atomic::Ordering::SeqCst);
        if self.f > 0 && (entries >= self.f as u64 || force) {
            // SPIKE MF: with the cap, W does not freeze while N graphs wait unfolded.
            let cap = fc::cap();
            if cap > 0 && self.unfolded() as u64 >= cap {
                fc::add(fc::CAP_SKIPS, 1);
                fc::max(fc::W_MAX, entries);
                if force {
                    fc::FORCE.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            } else {
                self.freeze_w();
                froze = true;
            }
        }
        mw::set_state(self);
        if d4::on() {
            self.d4_check(store, &format!("{ev},froze={froze})"));
        }
    }

    /// SPIKE WC: one write's changes in design B: removals then inserts go into W, which freezes
    /// whenever it reaches F entries, and once more at the end if it holds any. The published
    /// version's W is then always empty.
    fn apply_per_commit(
        &mut self,
        removed: Vec<u64>,
        adds: Vec<u64>,
        store: &AttributeStore,
    ) {
        let c0 = thread_cpu_ns();
        let n_frozen0 = self.frozen.len();
        let f = if self.f > 0 { self.f as u64 } else { u64::MAX };
        // SPIKE PL8 G: W grows past F up to min(W_MAX, P_MAX) (planted bug 25: no limit).
        let g = pl8::w_max();
        let f = if self.f > 0 && g > 0 {
            if pl8::bug() == 25 { u64::MAX } else { g.min(pl::p_max()).max(f) }
        } else {
            f
        };
        // SPIKE PL8 F: the write's private fold graph (None while off or before the first freeze).
        let fold = self.f > 0 && pl8::fold();
        let mut acc: Option<VectorIndex> = None;
        let mut entries = 0u64;
        // Every changed node is removed first (`last_changes`); a node that is also added is
        // removed and inserted as one unit, so W never freezes between the two (a new id's
        // tombstone is cleared by its insert).
        let added: std::collections::HashSet<u64> = adds.iter().copied().collect();
        for node in removed.into_iter().filter(|n| !added.contains(n)) {
            self.remove_everywhere(node);
            entries += 1;
            if self.w_entries() >= f {
                self.pl8_freeze(fold, &mut acc, store, false);
            }
        }
        for node in adds {
            self.remove_everywhere(node);
            Arc::make_mut(&mut self.w).insert(store, node);
            entries += 1;
            if self.w_entries() >= f {
                self.pl8_freeze(fold, &mut acc, store, false);
            }
        }
        if self.w_entries() > 0 {
            self.pl8_freeze(fold, &mut acc, store, true);
        }
        if let Some(p) = acc.take() {
            self.pl8_publish(p);
        }
        let graphs = (self.frozen.len() - n_frozen0) as u64;
        mw::add(mw::APPLY_CPU, thread_cpu_ns().saturating_sub(c0));
        mw::add(mw::APPLY_ENTRIES, entries);
        mw::add(mw::APPLY_GRAPHS, graphs);
        mw::C[mw::APPLY_GRAPHS_MAX].fetch_max(graphs, std::sync::atomic::Ordering::Relaxed);
    }

    /// SPIKE PL8: freeze W: to the list (off), or, with F on, into the write's private fold
    /// graph `acc` (see [`pl8`]). `last`: the commit's remainder (planted bug 23 drops it).
    fn pl8_freeze(
        &mut self,
        fold: bool,
        acc: &mut Option<VectorIndex>,
        store: &AttributeStore,
        last: bool,
    ) {
        if !fold {
            self.freeze_w();
            return;
        }
        let w = std::mem::replace(
            &mut self.w,
            Arc::new(VectorIndex::new(Self::w_params(&self.params), self.attr)),
        );
        if last && pl8::bug() == 23 && acc.is_some() {
            return;
        }
        // W keeps its in-degrees here: it is the fold graph's start or goes into it.
        let w = Arc::try_unwrap(w).unwrap_or_else(|a| (*a).clone());
        let e = Self::entries_of(&w);
        match acc {
            Some(p) if Self::entries_of(p) + e <= pl::p_max() => {
                let c0 = thread_cpu_ns();
                let k = if pl8::bug() == 24 {
                    // Planted bug 24: the records only, no tombstones or dead records.
                    let mut n = 0u64;
                    let live: Vec<u32> = w.recs.ids().filter(|&x| !w.is_dead(x)).collect();
                    for x in live {
                        p.remove(u64::from(x));
                        p.insert(store, u64::from(x));
                        n += 1;
                    }
                    n
                } else {
                    fold_into(p, &w, store, |_| false)
                };
                p.span += w.span;
                mw::add(mw::F_FOLD_CPU, thread_cpu_ns().saturating_sub(c0));
                mw::add(mw::F_FOLD_VECS, k);
            }
            _ => {
                if let Some(p) = acc.take() {
                    self.pl8_publish(p);
                }
                *acc = Some(w);
            }
        }
    }

    /// SPIKE PL8 F: publish the write's fold graph to the list, as [`Self::freeze_w`] does a W.
    /// A single frozen graph drops its in-degrees as a freeze does; a fold of several keeps them
    /// (a P keeps its own: the folder's copy of a base of span > 1 does not recount them).
    fn pl8_publish(
        &mut self,
        mut g: VectorIndex,
    ) {
        if g.span <= 1 {
            g.indeg = CowVec::new(0);
        }
        if pl::on() {
            g.pl.t_frozen.store(w4::unix_ns(), std::sync::atomic::Ordering::SeqCst);
        }
        pl6::written(Self::entries_of(&g));
        Arc::make_mut(&mut self.frozen).push(Arc::new(g));
        w1::add(w1::FREEZES, 1);
    }

    /// SPIKE D4: check every graph of this version (see [`d4`]).
    pub fn d4_check(
        &self,
        store: &AttributeStore,
        event: &str,
    ) {
        let mut list: Vec<(String, &VectorIndex)> = vec![("main".to_string(), self.main.as_ref())];
        for (i, g) in self.frozen.iter().enumerate() {
            list.push((format!("f{}", self.merged + i as u64), g.as_ref()));
        }
        list.push(("W".to_string(), self.w.as_ref()));
        let mut lost = vec![];
        let mut live = std::collections::HashSet::new();
        for i in 0..list.len() {
            let newer: Vec<&VectorIndex> = if self.tomb {
                list[i + 1..].iter().map(|x| x.1).collect()
            } else {
                vec![]
            };
            let (lv, ls) = d4::graph_check(list[i].1, &newer, store);
            live.extend(lv);
            for (x, c, d) in ls {
                lost.push((x, list[i].0.clone(), c, d));
            }
        }
        d4::record(lost, &live, event);
    }

    /// Build: insert the nodes in chunks of F, freezing each full chunk (a short last chunk stays
    /// in W).
    pub fn build(
        &mut self,
        store: &AttributeStore,
        nodes: &[u64],
    ) {
        if self.build_main {
            // SPIKE W4: CREATE INDEX on existing nodes builds main directly.
            Arc::make_mut(&mut self.main).build(store, nodes.iter().copied());
            return;
        }
        if self.f == 0 {
            Arc::make_mut(&mut self.w).build(store, nodes.iter().copied());
            return;
        }
        for chunk in nodes.chunks(self.f) {
            Arc::make_mut(&mut self.w).build(store, chunk.iter().copied());
            if self.w.live() >= self.f as u64 {
                self.freeze_w();
            }
        }
    }

    /// Search every frozen graph and W, each at L = max(efRuntime, k); merge by exact distance,
    /// deduplicate by node, return the top k. In (b), a graph's search also checks every newer
    /// graph's tombstones and records.
    #[must_use]
    pub fn query(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
    ) -> Vec<(u64, f32)> {
        let l = self.params.ef_runtime.max(k);
        let mut all: Vec<(u64, f32)> = Vec::new();
        let mut graphs = 0u64;
        // SPIKE W4: main first, the oldest: its candidates are checked against every newer graph.
        let list: Vec<&VectorIndex> = std::iter::once(self.main.as_ref())
            .chain(self.frozen.iter().map(AsRef::as_ref))
            .chain(std::iter::once(self.w.as_ref()))
            .collect();
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            sc.ghost = 0;
            for (i, g) in list.iter().enumerate() {
                if g.entry == EMPTY {
                    continue;
                }
                graphs += 1;
                let newer: &[&VectorIndex] = if self.tomb { &list[i + 1..] } else { &[] };
                let mut r = g.search_into(store, q, l, &mut sc, None, newer);
                r.truncate(k);
                all.extend(r.into_iter().map(|(d, s)| (u64::from(s), d)));
            }
            w1::add(w1::Q_GHOST, sc.ghost);
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_GRAPHS, graphs);
        fc::max(fc::Q_GRAPHS_MAX, graphs);
        pl::qg(graphs as u64);
        w1::add(w1::Q_LOOKUPS, lookups);
        // Stable: equal distances keep each graph's search order (frozen graphs first).
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut seen = std::collections::HashSet::new();
        let before = all.len();
        all.retain(|x| seen.insert(x.0));
        w1::add(w1::Q_DUPS, (before - all.len()) as u64);
        all.truncate(k);
        all
    }

    /// SPIKE J1: main, the frozen graphs and W, oldest first.
    fn j1_list(&self) -> Vec<&VectorIndex> {
        std::iter::once(self.main.as_ref())
            .chain(self.frozen.iter().map(AsRef::as_ref))
            .chain(std::iter::once(self.w.as_ref()))
            .collect()
    }

    /// SPIKE J1 arm B (`descent` false) and C (`descent` true): one joint beam search over every
    /// graph instead of one search per graph. One candidate list of L = max(efRuntime, k) live
    /// (graph, node) pairs ranked by distance; every non-empty graph's entry is scored first (C:
    /// each graph first walks greedily from its entry, beam width 1, and seeds the list with
    /// everything the walk scored, the walk's nodes counted as expanded); then the closest
    /// unexpanded candidate of any graph is expanded with its own graph's links, until the list's
    /// L best are all expanded. Dead records as in [`Self::query`] (own graph's set, then every
    /// newer graph's tombstones and records), passed through `dead_mode()` hops.
    ///
    /// SHORTCUT, valid only while each id lives in one graph: one visited stamp per id across all
    /// graphs (the real design needs visited state per graph). No fallback for a dead entry with
    /// nothing live around it. Returns the top k, how many graphs had a node expanded in the
    /// joint phase, and whether main (the oldest graph) was one of them.
    #[must_use]
    pub fn query_joint(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
        descent: bool,
    ) -> (Vec<(u64, f32)>, u32, bool) {
        let l = self.params.ef_runtime.max(k);
        let list = self.j1_list();
        let tomb = self.tomb;
        let hops = dead_mode();
        let stamps = p1::stamps();
        let d = self.params.dim;
        let attr = self.attr;
        let end = list.iter().map(|g| g.recs.end).max().unwrap_or(0);
        let mut expanded = vec![false; list.len()];
        let mut cand: Vec<(f32, u32, u16, bool)> = Vec::with_capacity(l + 1);
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            let ep = sc.begin(end);
            let mut lk = 0u64;
            let mut batch: Vec<(u32, u16)> = Vec::with_capacity(256);
            let mut stack: Vec<(u32, u8)> = Vec::with_capacity(64);
            let mut scored: Vec<(f32, u32, u16)> = Vec::with_capacity(256);
            let mut hint_min = usize::MAX;
            if descent {
                for (gi, g) in list.iter().enumerate() {
                    if g.entry == EMPTY {
                        continue;
                    }
                    batch.clear();
                    j1_gather(&list, tomb, gi, &[g.entry], hops, &mut sc, ep, &mut lk, &mut stack, &mut batch);
                    scored.clear();
                    j1_dist(store, attr, d, q, &batch, &mut scored, &mut sc.evals);
                    j1_insert(&mut cand, l, &scored, &mut hint_min);
                    let Some(mut cur) = scored.iter().copied().min_by(|a, b| a.0.total_cmp(&b.0)) else {
                        continue;
                    };
                    loop {
                        if let Some(c) = cand.iter_mut().find(|c| c.1 == cur.1 && c.2 == cur.2) {
                            c.3 = true;
                        }
                        let links = g.links(cur.1);
                        if stamps {
                            sc.prefetch_stamps(links);
                        }
                        batch.clear();
                        j1_gather(&list, tomb, gi, links, hops, &mut sc, ep, &mut lk, &mut stack, &mut batch);
                        scored.clear();
                        j1_dist(store, attr, d, q, &batch, &mut scored, &mut sc.evals);
                        j1_insert(&mut cand, l, &scored, &mut hint_min);
                        match scored.iter().copied().min_by(|a, b| a.0.total_cmp(&b.0)) {
                            Some(b) if b.0 < cur.0 => cur = b,
                            _ => break,
                        }
                    }
                }
            } else {
                batch.clear();
                for (gi, g) in list.iter().enumerate() {
                    if g.entry != EMPTY {
                        j1_gather(&list, tomb, gi, &[g.entry], hops, &mut sc, ep, &mut lk, &mut stack, &mut batch);
                    }
                }
                j1_dist(store, attr, d, q, &batch, &mut scored, &mut sc.evals);
                j1_insert(&mut cand, l, &scored, &mut hint_min);
            }
            let mut hint = 0usize;
            loop {
                while hint < cand.len() && cand[hint].3 {
                    hint += 1;
                }
                if hint >= cand.len() {
                    break;
                }
                cand[hint].3 = true;
                let (_, p, gi, _) = cand[hint];
                let gi = gi as usize;
                expanded[gi] = true;
                let links = list[gi].links(p);
                if stamps {
                    sc.prefetch_stamps(links);
                }
                batch.clear();
                j1_gather(&list, tomb, gi, links, hops, &mut sc, ep, &mut lk, &mut stack, &mut batch);
                scored.clear();
                j1_dist(store, attr, d, q, &batch, &mut scored, &mut sc.evals);
                hint_min = usize::MAX;
                j1_insert(&mut cand, l, &scored, &mut hint_min);
                if hint_min < hint {
                    hint = hint_min;
                }
            }
            sc.lookups += lk;
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_LOOKUPS, lookups);
        let graphs = expanded.iter().filter(|&&x| x).count() as u32;
        cand.truncate(k);
        (cand.into_iter().map(|c| (u64::from(c.1), c.0)).collect(), graphs, expanded[0])
    }

    /// SPIKE J1 arm D: today's per-graph searches in today's order, each stopping its expansions
    /// once its best unexpanded candidate is worse than the L-th best found so far by the graphs
    /// already searched (their full candidate lists). Merge as [`Self::query`].
    #[must_use]
    pub fn query_cutoff(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
    ) -> Vec<(u64, f32)> {
        let l = self.params.ef_runtime.max(k);
        let list = self.j1_list();
        let mut all: Vec<(u64, f32)> = Vec::new();
        let mut best: Vec<f32> = Vec::with_capacity(2 * l);
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            for (i, g) in list.iter().enumerate() {
                if g.entry == EMPTY {
                    continue;
                }
                let cut = if best.len() >= l { best[l - 1] } else { f32::INFINITY };
                J1_CUT.with(|c| c.set(cut));
                let newer: &[&VectorIndex] = if self.tomb { &list[i + 1..] } else { &[] };
                let mut r = g.search_into(store, q, l, &mut sc, None, newer);
                J1_CUT.with(|c| c.set(f32::INFINITY));
                best.extend(r.iter().map(|x| x.0));
                best.sort_by(f32::total_cmp);
                best.truncate(l);
                r.truncate(k);
                all.extend(r.into_iter().map(|(d, s)| (u64::from(s), d)));
            }
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_LOOKUPS, lookups);
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut seen = std::collections::HashSet::new();
        all.retain(|x| seen.insert(x.0));
        all.truncate(k);
        all
    }

    /// SPIKE J2 Q1: [`Self::query`] with the dead check of `mode`: 0 today, 1 one read of the
    /// newest-graph map in this thread's scratch (set by the caller), 2 no newer-graph check,
    /// 3 (SPIKE M1) one lookup in the map's B-tree form in the scratch (set by the caller), 4
    /// (SPIKE M1b) one read of its paged copy-on-write array form (set by the caller).
    #[must_use]
    pub fn query_j2(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
        mode: u8,
    ) -> Vec<(u64, f32)> {
        let l = self.params.ef_runtime.max(k);
        let mut all: Vec<(u64, f32)> = Vec::new();
        let list = self.j1_list();
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            sc.j2 = mode;
            for (i, g) in list.iter().enumerate() {
                if g.entry == EMPTY {
                    continue;
                }
                sc.j2_gi = i as u16;
                let newer: &[&VectorIndex] = if self.tomb && mode == 0 { &list[i + 1..] } else { &[] };
                let mut r = g.search_into(store, q, l, &mut sc, None, newer);
                r.truncate(k);
                all.extend(r.into_iter().map(|(d, s)| (u64::from(s), d)));
            }
            sc.j2 = 0;
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_LOOKUPS, lookups);
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut seen = std::collections::HashSet::new();
        all.retain(|x| seen.insert(x.0));
        all.truncate(k);
        all
    }

    /// SPIKE J2 arm F: one global priority queue orders every expansion across graphs by distance
    /// (seeded with every graph's entry); each graph keeps its own list of L = max(efRuntime, k).
    /// A popped candidate c of graph g is skipped if it has left g's list, and pruned if both
    /// d(c) > g's m-th best so far and d(c) > (1 + eps) x the k-th best so far across all graphs
    /// (each infinite until that many are found; squared L2). Returns the top k and the graphs
    /// that expanded a node other than their entry. m = usize::MAX with eps = inf is A in another
    /// order. SHORTCUT: one visited stamp per id across graphs (J1's).
    #[must_use]
    pub fn query_f(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
        m: usize,
        eps: f32,
    ) -> (Vec<(u64, f32)>, u32) {
        use std::cmp::Reverse;
        let l = self.params.ef_runtime.max(k);
        let list = self.j1_list();
        let n = list.len();
        let end = list.iter().map(|g| g.recs.end).max().unwrap_or(0);
        let mut cands: Vec<Vec<(f32, u32, bool)>> = vec![Vec::with_capacity(l + 1); n];
        let mut beyond = vec![false; n];
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let mut heap: std::collections::BinaryHeap<Reverse<(u32, u16, u32)>> = std::collections::BinaryHeap::new();
        let scale = 1.0 + eps;
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            let ep = sc.begin(end);
            let ctx = J2Ctx {
                store,
                q,
                list: &list,
                tomb: self.tomb,
                hops: dead_mode(),
                stamps: p1::stamps(),
                attr: self.attr,
                d: self.params.dim,
                ep,
            };
            let mut buf = J2Buf::default();
            for gi in 0..n {
                if list[gi].entry == EMPTY {
                    continue;
                }
                ctx.score_from(gi, &[list[gi].entry], &mut sc, &mut buf);
                for &(dn, x, _) in &buf.scored {
                    j2_topk(&mut top, k, dn, x);
                    if j2_insert(&mut cands[gi], l, dn, x).is_some() {
                        heap.push(Reverse((dn.to_bits(), gi as u16, x)));
                    }
                }
            }
            while let Some(Reverse((bits, g16, p))) = heap.pop() {
                let dn = f32::from_bits(bits);
                let gi = g16 as usize;
                let c = &cands[gi];
                if c.len() >= l && dn > c[l - 1].0 {
                    continue;
                }
                let own = if c.len() >= m { c[m - 1].0 } else { f32::INFINITY };
                let glob = if top.len() >= k { top[k - 1].0 * scale } else { f32::INFINITY };
                if dn > own && dn > glob {
                    continue;
                }
                if p != list[gi].entry {
                    beyond[gi] = true;
                }
                ctx.score_from(gi, list[gi].links(p), &mut sc, &mut buf);
                for i in 0..buf.scored.len() {
                    let (dn, x, _) = buf.scored[i];
                    j2_topk(&mut top, k, dn, x);
                    if j2_insert(&mut cands[gi], l, dn, x).is_some() {
                        heap.push(Reverse((dn.to_bits(), g16, x)));
                    }
                }
            }
            sc.lookups += buf.lk;
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_LOOKUPS, lookups);
        let b = beyond.iter().filter(|&&x| x).count() as u32;
        (top.into_iter().map(|(d, x)| (u64::from(x), d)).collect(), b)
    }

    /// SPIKE J2 arm E: every graph gets a beam search of width `w` from its entry (its list keeps
    /// up to L); tau = the k-th best across all probes; each graph whose probe best is at most
    /// (1 + eps) x tau (squared L2) continues from its probe state to a full beam of L; the others
    /// stop. Returns the top k, the refined graphs as a bit mask (index in [`Self::j1_list`]), and
    /// how many of them expanded beyond their probe. SHORTCUT: one visited stamp per id (J1's).
    #[must_use]
    pub fn query_e(
        &self,
        store: &AttributeStore,
        q: &[f32],
        k: usize,
        w: usize,
        eps: f32,
    ) -> (Vec<(u64, f32)>, u64, u32) {
        let l = self.params.ef_runtime.max(k);
        let list = self.j1_list();
        let n = list.len();
        assert!(n <= 64, "E's mask holds 64 graphs");
        let end = list.iter().map(|g| g.recs.end).max().unwrap_or(0);
        let mut cands: Vec<Vec<(f32, u32, bool)>> = vec![Vec::with_capacity(l + 1); n];
        let mut hints = vec![0usize; n];
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let (mut mask, mut beyond) = (0u64, 0u32);
        let (evals, lookups) = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            sc.lookups = 0;
            let ep = sc.begin(end);
            let ctx = J2Ctx {
                store,
                q,
                list: &list,
                tomb: self.tomb,
                hops: dead_mode(),
                stamps: p1::stamps(),
                attr: self.attr,
                d: self.params.dim,
                ep,
            };
            let mut buf = J2Buf::default();
            for gi in 0..n {
                if list[gi].entry == EMPTY {
                    continue;
                }
                ctx.score_from(gi, &[list[gi].entry], &mut sc, &mut buf);
                for i in 0..buf.scored.len() {
                    let (dn, x, _) = buf.scored[i];
                    j2_topk(&mut top, k, dn, x);
                    j2_insert(&mut cands[gi], l, dn, x);
                }
                j2_expand(&ctx, gi, &mut cands[gi], &mut hints[gi], w, l, &mut sc, &mut buf, &mut top, k);
            }
            let tau = if top.len() >= k { top[k - 1].0 } else { f32::INFINITY };
            let bar = (1.0 + eps) * tau;
            for gi in 0..n {
                if cands[gi].is_empty() || cands[gi][0].0 > bar {
                    continue;
                }
                mask |= 1u64 << gi;
                if j2_expand(&ctx, gi, &mut cands[gi], &mut hints[gi], l, l, &mut sc, &mut buf, &mut top, k) > 0 {
                    beyond += 1;
                }
            }
            sc.lookups += buf.lk;
            (sc.evals, sc.lookups)
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_LOOKUPS, lookups);
        (top.into_iter().map(|(d, x)| (u64::from(x), d)).collect(), mask, beyond)
    }

    /// SPIKE W4: whether this version's index wants a merge: (b) only, merges on, and the frozen
    /// list holds K graphs, or its tombstones pass the per-mille of main's live nodes.
    #[must_use]
    pub fn wants_merge(&self) -> bool {
        if !self.tomb || !w4::on() || self.frozen.is_empty() || self.building {
            return false;
        }
        // SPIKE PL4: a sealed head (the seal already holds the minimum, or the quiet second).
        if pl::v4() {
            return !self.merging.load(std::sync::atomic::Ordering::SeqCst)
                && !self.pl_merge_run().is_empty();
        }
        if pl::v2() {
            return !self.merging.load(std::sync::atomic::Ordering::SeqCst) && self.pl2_merge_ok().0;
        }
        if pl::on() {
            return !self.merging.load(std::sync::atomic::Ordering::SeqCst)
                && !self.pl_merge_run().is_empty();
        }
        if wc::on() {
            return self.wc_ready();
        }
        if self.frozen.len() >= w4::k() {
            return true;
        }
        let tombs: u64 = self.frozen.iter().map(|g| g.dead.len()).sum();
        tombs * 1000 > w4::tomb_permille() * self.main.live.max(1)
    }

    /// SPIKE W4: claim this index's one merge; whether this caller got it.
    #[must_use]
    pub fn try_begin_merge(&self) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        self.merging
            .compare_exchange(false, true, SeqCst, SeqCst)
            .is_ok()
    }

    /// SPIKE W4: the flag `try_begin_merge` set, for the job to clear.
    #[must_use]
    pub fn merging_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.merging)
    }

    /// SPIKE W4: what a merge of this (published) version reads: main and every frozen graph.
    #[must_use]
    pub fn merge_input(&self) -> Option<MergeInput> {
        if self.frozen.is_empty() {
            return None;
        }
        // SPIKE WC: the merge takes the first graph (P) alone. SPIKE PL: the ready run at the head.
        let consumed = if pl::on() {
            let run = self.pl_merge_run();
            if run.is_empty() {
                return None;
            }
            run
        } else {
            let take = if wc::on() { 1 } else { self.frozen.len() };
            self.frozen[..take].to_vec()
        };
        Some(MergeInput {
            main: Arc::clone(&self.main),
            consumed,
            merged: self.merged,
            read_frozen: Arc::clone(&self.frozen),
            d4_id: d4::MERGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
        })
    }

    /// SPIKE W4: this published version with `main2` installed, if the merge still fits: the
    /// published main is the one it read and the published frozen list still starts with the
    /// graphs it consumed (by identity). The later frozen graphs and W are kept. `None`: discard.
    #[must_use]
    pub fn install_merge(
        &self,
        input: &MergeInput,
        main2: Arc<VectorIndex>,
        bug: u8,
    ) -> Option<Self> {
        let k = input.consumed.len();
        // SPIKE PL: planted bug 7 merges a ready run that is not at the head: it leaves the list
        // wherever it is.
        if pl::on() && (fc::bug() == 7 || (pl::v3() && fc::bug() == 12)) {
            if !Arc::ptr_eq(&self.main, &input.main)
                || !input.consumed.iter().all(|c| self.frozen.iter().any(|g| Arc::ptr_eq(g, c)))
            {
                return None;
            }
            let mut s = self.clone();
            s.main = main2;
            s.frozen = Arc::new(
                self.frozen
                    .iter()
                    .filter(|g| !input.consumed.iter().any(|c| Arc::ptr_eq(g, c)))
                    .cloned()
                    .collect(),
            );
            s.merged += input.consumed.iter().map(|g| u64::from(g.span)).sum::<u64>();
            s.merges += 1;
            return Some(s);
        }
        if !Arc::ptr_eq(&self.main, &input.main)
            || self.merged != input.merged
            || self.frozen.len() < k
            || !self
                .frozen
                .iter()
                .zip(&input.consumed)
                .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return None;
        }
        // Planted bug 2: keep the list the merge read, dropping graphs frozen while it ran.
        let rest = if bug == 2 {
            input.read_frozen[k..].to_vec()
        } else {
            self.frozen[k..].to_vec()
        };
        let mut s = self.clone();
        s.main = main2;
        s.frozen = Arc::new(rest);
        // SPIKE MF: a consumed P counts as the graphs folded into it.
        s.merged += input.consumed.iter().map(|g| u64::from(g.span)).sum::<u64>();
        s.merges += 1;
        Some(s)
    }

    /// SPIKE W4: whether `published` (the same index) has merges this fork lacks.
    #[must_use]
    pub fn overtaken_by_merge(
        &self,
        published: &Self,
    ) -> bool {
        Arc::ptr_eq(&self.merging, &published.merging)
            && (published.merged != self.merged
                || published.folds != self.folds
                || (self.building && !published.building))
    }

    /// SPIKE W4: whether this fork's version would undo a merge `published` has.
    #[must_use]
    pub fn undoes_merge(
        &self,
        published: &Self,
    ) -> bool {
        Arc::ptr_eq(&self.merging, &published.merging)
            && (self.merged < published.merged
                || self.folds < published.folds
                || (self.building && !published.building))
    }

    /// SPIKE W4, the writer's rebase: a fork made before a merge published takes the published
    /// main and frozen list, then appends the frozen graphs it made itself and keeps its own W.
    /// The published version has the fork's base data version (a merge keeps it; a fork a writer
    /// overtook is refused before this), so its frozen list ends where the fork's base list ended.
    /// Whether it rebased.
    pub fn rebase_onto(
        &mut self,
        published: &Self,
        bug: u8,
    ) -> bool {
        if !self.overtaken_by_merge(published) || bug == 1 {
            return false;
        }
        // SPIKE MF: graphs are counted by span (a P stands for the graphs folded into it).
        let pub_end = published.merged + published.frozen_span();
        let fork_end = self.merged + self.frozen_span();
        if published.merged < self.merged || pub_end > fork_end || pub_end < published.merged {
            w4::add(w4::ANOMALY, 1);
            return false;
        }
        // The fork's own graphs: its entries from the one that starts at `pub_end`.
        let mut at = self.merged;
        let mut own_from = None;
        for (i, g) in self.frozen.iter().enumerate() {
            if at == pub_end {
                own_from = Some(i);
                break;
            }
            at += u64::from(g.span);
        }
        let own_from = own_from.unwrap_or_else(|| {
            if at != pub_end {
                w4::add(w4::ANOMALY, 1);
            }
            self.frozen.len()
        });
        if !fc::on() {
            let overlap_from = (published.merged - self.merged) as usize;
            // The overlap must be the same graphs, or the fork is not on the published base.
            let overlap_ok = overlap_from <= own_from
                && self.frozen[overlap_from.min(own_from)..own_from]
                    .iter()
                    .zip(published.frozen.iter())
                    .all(|(a, b)| Arc::ptr_eq(a, b));
            if !overlap_ok {
                w4::add(w4::ANOMALY, 1);
            }
        }
        let mut list = published.frozen.as_ref().clone();
        list.extend(self.frozen[own_from..].iter().cloned());
        self.frozen = Arc::new(list);
        self.main = Arc::clone(&published.main);
        self.merged = published.merged;
        self.merges = published.merges;
        self.folds = published.folds;
        // SPIKE C1: a build published since the fork: take its main.
        if self.building && !published.building {
            c1::add(c1::REBASES, 1);
        }
        self.building = published.building;
        mw::set_state(self);
        true
    }

    /// SPIKE C1: this published version with the built `main2` installed, if the build still
    /// fits: the index is still building and its main is the (empty) one the build read, by
    /// identity. The frozen graphs and W, written since the build read, are kept. `None`: discard.
    #[must_use]
    pub fn install_build(
        &self,
        read_main: &Arc<VectorIndex>,
        main2: Arc<VectorIndex>,
    ) -> Option<Self> {
        if !self.building || !Arc::ptr_eq(&self.main, read_main) {
            return None;
        }
        let mut s = self.clone();
        s.main = main2;
        s.building = false;
        Some(s)
    }

    /// SPIKE C1: the parameters and attribute, for the build job.
    #[must_use]
    pub fn params_attr(&self) -> (VectorParams, u16) {
        (self.params.clone(), self.attr)
    }

    /// SPIKE W4: (merged, merges, frozen graphs, main live, main records), for checks.
    #[must_use]
    pub fn merge_state(&self) -> (u64, u64, usize, u64, usize) {
        (
            self.merged,
            self.merges,
            self.frozen.len(),
            self.main.live,
            self.main.recs.count,
        )
    }
}

/// SPIKE MF: one fold step: a copy of `base` (its in-degrees recounted when it is a frozen
/// graph, whose freeze dropped them; a P keeps its own), then `next`'s tombstones and dead records
/// mark the id dead in it (a tombstone when it has no live record of the id), and `next`'s live
/// records are inserted one at a time with W's own insert (an older record of the id removed
/// first, so the newest record per id wins). The result stands for both graphs' spans.
/// Returns P and (vectors inserted, thread CPU ns, distances).
#[must_use]
pub fn fold_step(
    base: &VectorIndex,
    next: &VectorIndex,
    store: &AttributeStore,
) -> (VectorIndex, u64, u64, u64) {
    let c0 = thread_cpu_ns();
    let d0 = mdist();
    let mut p = base.clone();
    if base.span == 1 {
        p.indeg = CowVec::new(0);
        let ids: Vec<u32> = p.recs.ids().collect();
        for id in ids {
            let links = p.links(id).to_vec();
            for x in links {
                let d = p.indeg.get(x as usize);
                p.indeg.set(x as usize, d + 1);
            }
        }
    }
    let bug = fc::bug();
    for x in next.dead.iter() {
        if bug == 1 {
            break;
        }
        if !p.remove(u64::from(x)) && !p.dead.contains(x) {
            p.mark_dead(x);
        }
    }
    let live: Vec<u32> = next
        .recs
        .ids()
        .filter(|&x| !next.is_dead(x) && !(bug == 3 && p.recs.contains(x)))
        .collect();
    let mut n = 0u64;
    for x in live {
        p.remove(u64::from(x));
        p.insert(store, u64::from(x));
        // No vector in the fold's store (deleted since `next` froze; a newer graph has its
        // tombstone): P still hides older records of the id, as `next` did.
        if !p.recs.contains(x) && !p.dead.contains(x) {
            p.mark_dead(x);
        }
        n += 1;
    }
    p.span = base.span + next.span;
    (p, n, thread_cpu_ns() - c0, mdist() - d0)
}

/// SPIKE MF: a frozen graph's copy that can take inserts: its in-degrees recounted (a freeze
/// dropped them). A P keeps its own.
fn insertable_copy(g: &VectorIndex) -> VectorIndex {
    let mut p = g.clone();
    if g.span == 1 {
        p.indeg = CowVec::new(0);
        let ids: Vec<u32> = p.recs.ids().collect();
        for id in ids {
            let links = p.links(id).to_vec();
            for x in links {
                let d = p.indeg.get(x as usize);
                p.indeg.set(x as usize, d + 1);
            }
        }
    }
    p
}

/// SPIKE MF/WC: `g`'s tombstones and dead records, then its live records, into `p`, as
/// [`fold_step`] does, skipping ids `skip` says a newer graph decides. Returns vectors inserted.
fn fold_into(
    p: &mut VectorIndex,
    g: &VectorIndex,
    store: &AttributeStore,
    skip: impl Fn(u32) -> bool,
) -> u64 {
    for x in g.dead.iter() {
        if skip(x) {
            continue;
        }
        // SPIKE PL4: planted bug 17: a tombstone whose id P holds no record of is dropped (a
        // delete of a record in an older, sealed slot is lost).
        if fc::bug() == 17 && !p.recs.contains(x) {
            continue;
        }
        if !p.remove(u64::from(x)) && !p.dead.contains(x) {
            p.mark_dead(x);
        }
    }
    let live: Vec<u32> = g.recs.ids().filter(|&x| !g.is_dead(x) && !skip(x)).collect();
    let mut n = 0u64;
    for x in live {
        p.remove(u64::from(x));
        p.insert(store, u64::from(x));
        if !p.recs.contains(x) && !p.dead.contains(x) {
            p.mark_dead(x);
        }
        n += 1;
    }
    n
}

/// SPIKE WC: one fold step over every waiting graph: `base` (P, or the oldest graph) and
/// `next`, oldest first, into one P published once. P starts as a copy of `base` when it is a P;
/// otherwise of the largest graph, and the graphs older than that one are folded in under it
/// (an id the start graph holds, a record or a tombstone, keeps the start graph's state). The
/// graphs after it go in oldest first, so the newest state of each id wins.
/// Returns P and (vectors inserted, thread CPU ns, distances).
#[must_use]
pub fn fold_many(
    base: &VectorIndex,
    next: &[Arc<VectorIndex>],
    store: &AttributeStore,
) -> (VectorIndex, u64, u64, u64) {
    let c0 = thread_cpu_ns();
    let d0 = mdist();
    let all: Vec<&VectorIndex> = std::iter::once(base).chain(next.iter().map(AsRef::as_ref)).collect();
    let start = if base.span > 1 && !pl::on() {
        0
    } else {
        // The largest by records; the oldest of equals.
        (0..all.len())
            .max_by_key(|&i| (all[i].slots(), std::cmp::Reverse(i)))
            .unwrap_or(0)
    };
    let mut p = insertable_copy(all[start]);
    let mut n = 0u64;
    {
        let s = all[start];
        // Planted bug 4: the graphs older than the start graph override it.
        let bug4 = fc::bug() == 4;
        for g in &all[..start] {
            let k = fold_into(&mut p, g, store, |x| !bug4 && (s.recs.contains(x) || s.dead.contains(x)));
            if g.span > 1 {
                pl::add(pl::VEC_REINS, k);
            }
            n += k;
        }
    }
    for g in &all[start + 1..] {
        let k = fold_into(&mut p, g, store, |_| false);
        // SPIKE PL3: an input that is already a fold's P (span > 1) is inserted a second time.
        if g.span > 1 {
            pl::add(pl::VEC_REINS, k);
        }
        n += k;
    }
    p.span = all.iter().map(|g| g.span).sum();
    (p, n, thread_cpu_ns() - c0, mdist() - d0)
}

/// SPIKE W4: what a merge reads from one published version: all immutable.
pub struct MergeInput {
    pub main: Arc<VectorIndex>,
    /// The frozen graphs it folds into main, oldest first: a prefix of the list it read.
    pub consumed: Vec<Arc<VectorIndex>>,
    /// The index's `merged` when read.
    pub merged: u64,
    /// The whole frozen list it read (planted bug 2 publishes its tail).
    pub read_frozen: Arc<Vec<Arc<VectorIndex>>>,
    /// SPIKE D4: this merge's number, for the check's lines.
    pub d4_id: u64,
}

impl MergeInput {
    /// SPIKE MF: where the consumed prefix ends, in frozen-graph count (spans summed).
    #[must_use]
    pub fn end(&self) -> u64 {
        self.merged + self.consumed.iter().map(|g| u64::from(g.span)).sum::<u64>()
    }
}

/// SPIKE W4: what one merge did and what it cost (ns; CPU summed over threads).
#[derive(Clone, Debug, Default)]
pub struct MergeStats {
    pub threads: usize,
    pub ns_delete: u64,
    pub cpu_delete: u64,
    pub ns_search: u64,
    pub cpu_search: u64,
    pub ns_back: u64,
    pub ns_apply: u64,
    pub ns_entry: u64,
    pub ns_total: u64,
    pub cpu_total: u64,
    pub deleted: u64,
    pub inserted: u64,
    pub repruned: u64,
    pub no_room: u64,
    pub stranded: u64,
    pub rescued: u64,
    pub lost: u64,
    pub rounds: u64,
    pub blocks_copied: u64,
    pub blocks_total: u64,
    /// SPIKE T1: live nodes whose list the delete step rewrote (every one with a dead link).
    pub rewritten: u64,
    /// SPIKE T1: the whole delete step's CPU (guard included) and its distance computations.
    pub cpu_delete_all: u64,
    pub dist_delete: u64,
    /// SPIKE D5: the reachability walk: live nodes it did not reach from the entry, rescues by
    /// path (room, evict), nodes left unreachable after it, its distances, nodes visited by its
    /// marking walks, its CPU; and the whole merge's distances (this thread's).
    pub walk_unmarked: u64,
    pub walk_room: u64,
    pub walk_evict: u64,
    pub walk_failed: u64,
    pub walk_dist: u64,
    pub walk_visited: u64,
    pub cpu_walk: u64,
    pub dist_total: u64,
    /// SPIKE MW: the walk's wall time, and the block comparison at the end.
    pub ns_walk: u64,
    pub ns_blocks: u64,
}

/// SPIKE T1 arms B and D for one live `p` with a dead out-neighbour: (new list, the candidate ids
/// the guard looks at, whether it was re-pruned). B keeps the live links. D re-prunes as arm A
/// when the live degree fell below `pct`% of the degree at `p`'s last full prune.
fn delstep_bd(
    main: &VectorIndex,
    store: &AttributeStore,
    del: &RoaringBitmap,
    p: u32,
    selective: bool,
    pct: u32,
) -> (Vec<u32>, Vec<u32>, bool) {
    let kept: Vec<u32> = main.links(p).iter().copied().filter(|y| !del.contains(*y)).collect();
    let mut ids: Vec<u32> = vec![];
    for &y in main.links(p) {
        if del.contains(y) {
            ids.extend(main.links(y).iter().copied().filter(|&z| z != p && !del.contains(z)));
        } else {
            ids.push(y);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    if selective {
        let target = u64::from(main.pdeg.get(p as usize).max(1));
        if (kept.len() as u64) * 100 < u64::from(pct) * target {
            if let Some(pv) = main.vec_of(store, p) {
                let mut pool = Vec::with_capacity(ids.len());
                main.pool_batch(store, pv, &ids, &mut pool);
                let nl = main.robust_prune(store, p, &mut pool, main.params.r);
                return (nl, ids, true);
            }
        }
    }
    (kept, ids, false)
}

/// SPIKE T1 arm C, IP-DiskANN's rule inside the merge, on one thread. For each dead d: its exact
/// live in-neighbours (from the scan) and its live out-neighbours; each in-neighbour p gets the
/// `c` out-neighbours closest to it, and each out-neighbour w joins the lists of the `c`
/// in-neighbours closest to it (one distance matrix serves both). A list is pruned (to R) only
/// if it then exceeds the list capacity. Returns per affected node (list, guard candidates) and
/// whether it was pruned.
fn delstep_c(
    main: &VectorIndex,
    store: &AttributeStore,
    del: &RoaringBitmap,
    affected: &[u32],
    c: usize,
) -> (Vec<(Vec<u32>, Vec<u32>)>, Vec<bool>) {
    use std::collections::HashMap;
    let mut ins: HashMap<u32, Vec<u32>> = HashMap::new();
    for &p in affected {
        for &y in main.links(p) {
            if del.contains(y) {
                ins.entry(y).or_default().push(p);
            }
        }
    }
    let mut adds: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ds: Vec<u32> = ins.keys().copied().collect();
    ds.sort_unstable();
    let mut row: Vec<(f32, u32)> = vec![];
    for d in ds {
        let inl = &ins[&d];
        let outs: Vec<u32> = main
            .links(d)
            .iter()
            .copied()
            .filter(|&w| !del.contains(w) && main.vec_of(store, w).is_some())
            .collect();
        if outs.is_empty() {
            continue;
        }
        // mat[i][j] = distance(inl[i], outs[j]); MAX where they are the same node.
        let mut mat: Vec<Vec<f32>> = Vec::with_capacity(inl.len());
        for &p in inl {
            let Some(pv) = main.vec_of(store, p) else {
                mat.push(vec![f32::MAX; outs.len()]);
                continue;
            };
            row.clear();
            main.pool_batch(store, pv, &outs, &mut row);
            mat.push(
                row.iter()
                    .map(|&(dist, w)| if w == p { f32::MAX } else { dist })
                    .collect(),
            );
        }
        // In side: p gets its c closest out-neighbours of d.
        for (i, &p) in inl.iter().enumerate() {
            let mut js: Vec<usize> = (0..outs.len()).filter(|&j| outs[j] != p).collect();
            js.sort_by(|&a, &b| mat[i][a].total_cmp(&mat[i][b]));
            adds.entry(p).or_default().extend(js.iter().take(c).map(|&j| outs[j]));
        }
        // Out side: w joins the lists of its c closest in-neighbours of d.
        for (j, &w) in outs.iter().enumerate() {
            let mut is: Vec<usize> = (0..inl.len()).filter(|&i| inl[i] != w).collect();
            is.sort_by(|&a, &b| mat[a][j].total_cmp(&mat[b][j]));
            for &i in is.iter().take(c) {
                adds.entry(inl[i]).or_default().push(w);
            }
        }
    }
    let mut out = Vec::with_capacity(affected.len());
    let mut pruned = Vec::with_capacity(affected.len());
    for &p in affected {
        let mut list: Vec<u32> = main.links(p).iter().copied().filter(|y| !del.contains(*y)).collect();
        if let Some(a) = adds.get(&p) {
            for &w in a {
                if w != p && !list.contains(&w) {
                    list.push(w);
                }
            }
        }
        let mut ids: Vec<u32> = vec![];
        for &y in main.links(p) {
            if del.contains(y) {
                ids.extend(main.links(y).iter().copied().filter(|&z| z != p && !del.contains(z)));
            } else {
                ids.push(y);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        if list.len() > main.params.width {
            if let Some(pv) = main.vec_of(store, p) {
                let mut pool = Vec::with_capacity(list.len());
                main.pool_batch(store, pv, &list, &mut pool);
                list = main.robust_prune(store, p, &mut pool, main.params.r);
                pruned.push(true);
                out.push((list, ids));
                continue;
            }
            // SPIKE D5 crash fix: a record with no vector at the read version (deleted since)
            // cannot be pruned; keep its first `width` links (its own live links come first).
            list.truncate(main.params.width);
        }
        pruned.push(false);
        out.push((list, ids));
    }
    (out, pruned)
}

/// SPIKE T1b: the `c` smallest of `(dist, index)` pairs, ties to the lower index (as a stable sort
/// would), into `top` (cleared first). Pairs arrive in index order.
#[inline]
fn top_c(
    c: usize,
    it: impl Iterator<Item = (f32, usize)>,
    top: &mut Vec<(f32, usize)>,
) {
    top.clear();
    for (dv, i) in it {
        if top.len() == c && !(dv < top[c - 1].0) {
            continue;
        }
        // Strict `<`: an equal distance goes after the earlier index.
        let at = top.iter().position(|x| dv < x.0).unwrap_or(top.len());
        top.insert(at, (dv, i));
        if top.len() > c {
            top.pop();
        }
    }
}

/// SPIKE T1b: arm C with its distances batched as arm A's re-prune: one `pool_batch` per affected
/// p over the live out-neighbours of all its dead neighbours (deduplicated), then each dead d's
/// in x out matrix is read from those rows. Same rule as `delstep_c`; no hash maps, top-c by a
/// linear pass instead of full sorts. A list is pruned (to R) when it exceeds `prune_at`.
fn delstep_c_batched(
    main: &VectorIndex,
    store: &AttributeStore,
    del: &RoaringBitmap,
    affected: &[u32],
    c: usize,
    prune_at: usize,
    per_d: bool,
    prune_changed: bool,
) -> (Vec<(Vec<u32>, Vec<u32>)>, Vec<bool>) {
    let n = affected.len();
    // Per affected p: the guard's candidate ids (as A), and its row: (id, distance) over the live
    // out-neighbours of its dead neighbours, sorted by id. (d, position of p) pairs.
    let mut guard_ids: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut rows: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n);
    let mut pairs: Vec<(u32, u32)> = vec![];
    let mut cand: Vec<u32> = vec![];
    let mut pool: Vec<(f32, u32)> = vec![];
    for (i, &p) in affected.iter().enumerate() {
        cand.clear();
        let mut ids: Vec<u32> = vec![];
        for &y in main.links(p) {
            if del.contains(y) {
                pairs.push((y, i as u32));
                for &z in main.links(y) {
                    if z != p && !del.contains(z) {
                        cand.push(z);
                        ids.push(z);
                    }
                }
            } else {
                ids.push(y);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        guard_ids.push(ids);
        cand.sort_unstable();
        cand.dedup();
        pool.clear();
        // SPIKE T1b `f`: no rows; each dead d's matrix is scored row by row below (as T1).
        if !per_d {
            if let Some(pv) = main.vec_of(store, p) {
                main.pool_batch(store, pv, &cand, &mut pool);
            }
        }
        rows.push(pool.iter().map(|&(dv, w)| (w, dv)).collect());
    }
    pairs.sort_unstable();
    let mut adds: Vec<Vec<u32>> = vec![vec![]; n];
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(c + 1);
    let mut outs: Vec<u32> = vec![];
    let mut mat: Vec<f32> = vec![];
    let mut g = 0;
    while g < pairs.len() {
        let d = pairs[g].0;
        let mut e = g;
        while e < pairs.len() && pairs[e].0 == d {
            e += 1;
        }
        let inl: Vec<usize> = pairs[g..e].iter().map(|x| x.1 as usize).collect();
        g = e;
        outs.clear();
        outs.extend(
            main.links(d)
                .iter()
                .copied()
                .filter(|&w| !del.contains(w) && main.vec_of(store, w).is_some()),
        );
        if outs.is_empty() {
            continue;
        }
        let no = outs.len();
        // mat[a * no + j] = distance(inl[a], outs[j]) from inl[a]'s row; MAX where the same node
        // or no distance (p has no vector).
        mat.clear();
        if per_d {
            for &i in &inl {
                let p = affected[i];
                let base = mat.len();
                mat.resize(base + no, f32::MAX);
                if let Some(pv) = main.vec_of(store, p) {
                    pool.clear();
                    main.pool_batch(store, pv, &outs, &mut pool);
                    // `outs` all have vectors, so the row is in `outs` order.
                    for (j, &(dv, w)) in pool.iter().enumerate() {
                        debug_assert_eq!(w, outs[j]);
                        if w != p {
                            mat[base + j] = dv;
                        }
                    }
                }
            }
        }
        for &i in if per_d { &[][..] } else { &inl[..] } {
            let p = affected[i];
            let row = &rows[i];
            for &w in &outs {
                let dv = if w == p {
                    f32::MAX
                } else {
                    row.binary_search_by_key(&w, |x| x.0).map_or(f32::MAX, |k| row[k].1)
                };
                mat.push(dv);
            }
        }
        // In side: p gets its c closest out-neighbours of d.
        for (a, &i) in inl.iter().enumerate() {
            let p = affected[i];
            top_c(c, (0..no).filter(|&j| outs[j] != p).map(|j| (mat[a * no + j], j)), &mut top);
            adds[i].extend(top.iter().map(|&(_, j)| outs[j]));
        }
        // Out side: w joins the lists of its c closest in-neighbours of d.
        for (j, &w) in outs.iter().enumerate() {
            top_c(
                c,
                (0..inl.len()).filter(|&a| affected[inl[a]] != w).map(|a| (mat[a * no + j], a)),
                &mut top,
            );
            for &(_, a) in &top {
                adds[inl[a]].push(w);
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut pruned = Vec::with_capacity(n);
    for (i, &p) in affected.iter().enumerate() {
        let mut list: Vec<u32> = main.links(p).iter().copied().filter(|y| !del.contains(*y)).collect();
        let kept = list.len();
        for &w in &adds[i] {
            if w != p && !list.contains(&w) {
                list.push(w);
            }
        }
        let ids = std::mem::take(&mut guard_ids[i]);
        // SPIKE T1c `p`: a list C3 added a link to is pruned whatever its length.
        if list.len() > prune_at || (prune_changed && list.len() > kept) {
            if let Some(pv) = main.vec_of(store, p) {
                // The prune's pool: distances the row already holds, the rest in one batch.
                let row = &rows[i];
                let mut pool = Vec::with_capacity(list.len());
                cand.clear();
                for &w in &list {
                    match row.binary_search_by_key(&w, |x| x.0) {
                        Ok(k) => pool.push((row[k].1, w)),
                        Err(_) => cand.push(w),
                    }
                }
                main.pool_batch(store, pv, &cand, &mut pool);
                list = main.robust_prune(store, p, &mut pool, main.params.r);
                pruned.push(true);
                out.push((list, ids));
                continue;
            }
            list.truncate(main.params.width);
        }
        pruned.push(false);
        out.push((list, ids));
    }
    (out, pruned)
}

/// This thread's CPU time, ns.
fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts);
    }
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// `f` over `items` on `threads` scoped threads (work handed out 16 at a time), results in
/// order, and the CPU time all of them used.
fn par_map<T: Sync, R: Send>(
    threads: usize,
    items: &[T],
    f: impl Fn(&T) -> R + Sync,
) -> (Vec<R>, u64, bool) {
    if threads <= 1 || items.len() < 32 {
        // Inline: this thread's CPU, which the caller's own count already has.
        let c0 = thread_cpu_ns();
        let r = items.iter().map(&f).collect();
        return (r, thread_cpu_ns() - c0, true);
    }
    // SPIKE BP: the server pool runs the chunks; this thread only waits.
    if bp::on() {
        let (r, cpu, dists) = bp::par_map(items, &f);
        mdist_add(dists);
        return (r, cpu, false);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let dists = std::sync::atomic::AtomicU64::new(0);
    let parts: Vec<(Vec<(usize, R)>, u64)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let _alive = bp::Alive::new();
                    let _busy = bp::Busy::new();
                    let c0 = thread_cpu_ns();
                    let d0 = mdist();
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(16, std::sync::atomic::Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        for j in i..(i + 16).min(items.len()) {
                            out.push((j, f(&items[j])));
                        }
                    }
                    dists.fetch_add(mdist() - d0, std::sync::atomic::Ordering::Relaxed);
                    (out, thread_cpu_ns() - c0)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("merge worker")).collect()
    });
    mdist_add(dists.load(std::sync::atomic::Ordering::Relaxed));
    let cpu = parts.iter().map(|p| p.1).sum();
    let mut all: Vec<(usize, R)> = parts.into_iter().flat_map(|p| p.0).collect();
    all.sort_unstable_by_key(|x| x.0);
    (all.into_iter().map(|x| x.1).collect(), cpu, false)
}

/// SPIKE BP (#4030): one server pool for every vector index's merge work and folds
/// (`FALKORDB_BP_POOL=<n>`; unset or 0 = off, and nothing below runs but the gauges: merges
/// spawn their own scoped threads and folds run on the folder threads, as before).
/// - The pool's `n` threads (`vbp0`..) run two kinds of task: a fold step (one task: the whole
///   [`fold_many`]) and a chunk of 16 items of a merge's parallel phase ([`par_map`]).
/// - Scheduling: folds first, oldest first; then merge chunks, round-robin over the parallel
///   phases in flight (one per running merge, so one per graph). A fold waits for at most one
///   running task per pool thread, never for another graph's whole merge; two graphs' merges
///   share the pool evenly. No cap per merge: a lone merge may use every pool thread.
/// - The folder thread and the merge's own thread only wait while their tasks run. The merge's
///   serial steps (entry, walk, apply, delete; about 3% of its wall time in ST's merges) still run
///   on the merge's own thread, outside the pool.
/// - Gauges in every mode (`bp_*` in VSTATS): build threads alive and busy now, the busiest
///   moment, their busy ns, and the folds' and chunks' queue waits.
pub mod bp {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::Instant;

    type Task = Box<dyn FnOnce() + Send + 'static>;
    static SIZE: OnceLock<usize> = OnceLock::new();
    #[must_use]
    pub fn size() -> usize {
        *SIZE.get_or_init(|| {
            std::env::var("FALKORDB_BP_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
        })
    }
    #[must_use]
    pub fn on() -> bool {
        size() > 0
    }

    struct Q {
        folds: VecDeque<Task>,
        merges: VecDeque<VecDeque<Task>>,
    }
    static QUEUE: Mutex<Q> = Mutex::new(Q { folds: VecDeque::new(), merges: VecDeque::new() });
    static CV: Condvar = Condvar::new();
    static STARTED: OnceLock<()> = OnceLock::new();

    pub const ALIVE: usize = 0;
    pub const ALIVE_MAX: usize = 1;
    pub const BUSY: usize = 2;
    pub const BUSY_MAX: usize = 3;
    pub const BUSY_NS: usize = 4;
    pub const FOLDS: usize = 5;
    pub const FOLD_QWAIT_NS: usize = 6;
    pub const FOLD_QWAIT_MAX: usize = 7;
    pub const CHUNKS: usize = 8;
    pub const CHUNK_QWAIT_NS: usize = 9;
    pub const CHUNK_QWAIT_MAX: usize = 10;
    pub const POOL: usize = 11;
    const NAMES: [&str; 12] = [
        "bp_alive", "bp_alive_max", "bp_busy", "bp_busy_max", "bp_busy_ns", "bp_folds",
        "bp_fold_qwait_ns", "bp_fold_qwait_max", "bp_chunks", "bp_chunk_qwait_ns",
        "bp_chunk_qwait_max", "bp_pool",
    ];
    pub static C: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    fn add(
        i: usize,
        v: u64,
    ) {
        C[i].fetch_add(v, Relaxed);
    }
    fn max(
        i: usize,
        v: u64,
    ) {
        C[i].fetch_max(v, Relaxed);
    }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }

    /// A build thread, alive while held.
    pub struct Alive;
    impl Alive {
        #[must_use]
        pub fn new() -> Self {
            let n = C[ALIVE].fetch_add(1, Relaxed) + 1;
            max(ALIVE_MAX, n);
            Self
        }
    }
    impl Drop for Alive {
        fn drop(&mut self) {
            C[ALIVE].fetch_sub(1, Relaxed);
        }
    }
    /// A build thread at work (a merge chunk or worker, a fold), while held.
    pub struct Busy(Instant);
    impl Busy {
        #[must_use]
        pub fn new() -> Self {
            let n = C[BUSY].fetch_add(1, Relaxed) + 1;
            max(BUSY_MAX, n);
            Self(Instant::now())
        }
    }
    impl Drop for Busy {
        fn drop(&mut self) {
            C[BUSY].fetch_sub(1, Relaxed);
            add(BUSY_NS, self.0.elapsed().as_nanos() as u64);
        }
    }

    fn start() {
        STARTED.get_or_init(|| {
            C[POOL].store(size() as u64, Relaxed);
            for i in 0..size() {
                std::thread::Builder::new()
                    .name(format!("vbp{i}"))
                    .spawn(worker)
                    .expect("a pool thread");
            }
        });
    }

    fn worker() {
        let _alive = Alive::new();
        let _r = super::st::role("pool");
        loop {
            let task = {
                let mut q = QUEUE.lock().unwrap();
                loop {
                    if let Some(t) = q.folds.pop_front() {
                        break t;
                    }
                    if let Some(mut ts) = q.merges.pop_front() {
                        let t = ts.pop_front().expect("a queued phase holds a task");
                        if !ts.is_empty() {
                            q.merges.push_back(ts);
                        }
                        break t;
                    }
                    q = CV.wait(q).unwrap();
                }
            };
            let _busy = Busy::new();
            task();
        }
    }

    struct Job<R> {
        out: Mutex<Vec<(usize, R)>>,
        left: Mutex<usize>,
        cv: Condvar,
        cpu: AtomicU64,
        dists: AtomicU64,
        panicked: AtomicBool,
    }

    /// [`super::par_map`] on the pool: chunks of 16 items, round-robin with other merges'
    /// chunks; the caller waits. Results in order, the CPU and distances of the chunks.
    pub fn par_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(
        items: &[T],
        f: &F,
    ) -> (Vec<R>, u64, u64) {
        const B: usize = 16;
        start();
        let chunks = items.len().div_ceil(B);
        let job = Arc::new(Job {
            out: Mutex::new(Vec::with_capacity(items.len())),
            left: Mutex::new(chunks),
            cv: Condvar::new(),
            cpu: AtomicU64::new(0),
            dists: AtomicU64::new(0),
            panicked: AtomicBool::new(false),
        });
        let t_push = Instant::now();
        let mut tasks: VecDeque<Task> = VecDeque::with_capacity(chunks);
        for c in 0..chunks {
            let (lo, hi) = (c * B, (c * B + B).min(items.len()));
            let job = Arc::clone(&job);
            let task: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
                let w = t_push.elapsed().as_nanos() as u64;
                add(CHUNKS, 1);
                add(CHUNK_QWAIT_NS, w);
                max(CHUNK_QWAIT_MAX, w);
                let c0 = super::thread_cpu_ns();
                let d0 = super::mdist();
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (lo..hi).map(|j| (j, f(&items[j]))).collect::<Vec<_>>()
                }));
                job.dists.fetch_add(super::mdist() - d0, Relaxed);
                job.cpu.fetch_add(super::thread_cpu_ns() - c0, Relaxed);
                match r {
                    Ok(v) => job.out.lock().unwrap().extend(v),
                    Err(_) => job.panicked.store(true, Relaxed),
                }
                let mut left = job.left.lock().unwrap();
                *left -= 1;
                if *left == 0 {
                    job.cv.notify_all();
                }
            });
            // SAFETY: the task borrows `items` and `f` only; this call waits below until every
            // task of the job has run, so neither is dropped while a task can still use it.
            tasks.push_back(unsafe {
                std::mem::transmute::<Box<dyn FnOnce() + Send + '_>, Task>(task)
            });
        }
        QUEUE.lock().unwrap().merges.push_back(tasks);
        CV.notify_all();
        let mut left = job.left.lock().unwrap();
        while *left > 0 {
            left = job.cv.wait(left).unwrap();
        }
        drop(left);
        assert!(!job.panicked.load(Relaxed), "a pool merge chunk panicked");
        let mut all = std::mem::take(&mut *job.out.lock().unwrap());
        all.sort_unstable_by_key(|x| x.0);
        (
            all.into_iter().map(|x| x.1).collect(),
            job.cpu.load(Relaxed),
            job.dists.load(Relaxed),
        )
    }

    /// `f` as a fold task on the pool, ahead of every merge chunk; the caller waits. Its result
    /// and the ns it waited in the queue.
    pub fn run_fold<R: Send>(f: impl FnOnce() -> R + Send) -> (R, u64) {
        start();
        type Slot<R> = Arc<(Mutex<Option<(std::thread::Result<R>, u64)>>, Condvar)>;
        let slot: Slot<R> = Arc::new((Mutex::new(None), Condvar::new()));
        let t_push = Instant::now();
        let s2 = Arc::clone(&slot);
        let task: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
            let w = t_push.elapsed().as_nanos() as u64;
            add(FOLDS, 1);
            add(FOLD_QWAIT_NS, w);
            max(FOLD_QWAIT_MAX, w);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            *s2.0.lock().unwrap() = Some((r, w));
            s2.1.notify_all();
        });
        // SAFETY: as in `par_map`: this call waits below until the task has run.
        let task = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + '_>, Task>(task) };
        QUEUE.lock().unwrap().folds.push_back(task);
        CV.notify_all();
        let mut g = slot.0.lock().unwrap();
        loop {
            if let Some((r, w)) = g.take() {
                drop(g);
                return match r {
                    Ok(v) => (v, w),
                    Err(e) => std::panic::resume_unwind(e),
                };
            }
            g = slot.1.wait(g).unwrap();
        }
    }
}

/// SPIKE W4: build main' from `input` (main and the consumed frozen graphs, all immutable), reading
/// vectors from `store` (the read version's node attributes). FreshDiskANN's merge:
/// - **delete**: the ids the consumed graphs' tombstones (and newer records) hide in main leave
///   main'; each live main node that linked to one is re-pruned with that node's live
///   out-neighbours added; then the guard puts a node left with no incoming link back into the
///   list that dropped it, room permitting;
/// - **insert**: the consumed graphs' live nodes (newest copy only), in rounds no larger than
///   main' (one round when main' is the larger), each node seeded with its frozen-graph links
///   (L1); searches and prunes split across `threads`, then lists set serially, one prune per
///   reverse-link target, with the guard;
/// - **entry**: the medoid, then any live node left with no incoming link is linked from its
///   nearest node with room.
///
/// main' shares every block it does not change with main.
#[allow(clippy::too_many_lines)]
pub fn merge(
    input: &MergeInput,
    store: &AttributeStore,
    threads: usize,
    bug: u8,
) -> (VectorIndex, MergeStats) {
    use std::time::Instant;
    let t_all = Instant::now();
    let c_all = thread_cpu_ns();
    let mut st = MergeStats {
        threads,
        ..MergeStats::default()
    };
    let d_all = mdist();
    let main = &input.main;
    let fs = &input.consumed;
    let empty = RoaringBitmap::new();
    // Newest copy of each id, newest graph first: a record in graph j is live unless j's dead set
    // has it or a newer consumed graph has a record or a tombstone of it.
    let mut seen = RoaringBitmap::new();
    let mut new_nodes: Vec<(u32, usize)> = vec![];
    for j in (0..fs.len()).rev() {
        let g = &fs[j];
        // Planted bug 4: the first consumed graph's tombstones are ignored.
        let dead: &RoaringBitmap = if bug == 4 && j == 0 { &empty } else { &g.dead };
        for x in g.recs.ids() {
            if !seen.contains(x) && !dead.contains(x) && g.vec_of(store, x).is_some() {
                new_nodes.push((x, j));
            }
        }
        for x in g.recs.ids() {
            seen.insert(x);
        }
        seen |= dead;
    }
    new_nodes.sort_unstable();
    let new_set: RoaringBitmap = new_nodes.iter().map(|x| x.0).collect();

    // ---- delete
    let t = Instant::now();
    let mut del = RoaringBitmap::new();
    for x in main.recs.ids() {
        if main.dead.contains(x) || seen.contains(x) {
            del.insert(x);
        }
    }
    st.deleted = del.len();
    let affected: Vec<u32> = main
        .recs
        .ids()
        .filter(|&p| !del.contains(p) && main.links(p).iter().any(|y| del.contains(*y)))
        .collect();
    st.repruned = affected.len() as u64;
    st.rewritten = affected.len() as u64;
    let r = main.params.r;
    // SPIKE T1: the delete step's own CPU (this thread; 1 thread) and distances.
    let c_del = thread_cpu_ns();
    let d_del = mdist();
    let (arm, param) = delstep();
    let (lists, cpu_d, inline_d, pruned): (Vec<(Vec<u32>, Vec<u32>)>, u64, bool, Vec<bool>) = match arm {
        b'B' | b'D' => {
            let (out, cpu, inl) = par_map(threads, &affected, |&p| {
                delstep_bd(main, store, &del, p, arm == b'D', param)
            });
            let pr: Vec<bool> = out.iter().map(|x| x.2).collect();
            (out.into_iter().map(|x| (x.0, x.1)).collect(), cpu, inl, pr)
        }
        b'C' => {
            let c0 = thread_cpu_ns();
            let c = (param & 0xFF).max(1) as usize;
            let prune_at = if param & 0x100 != 0 { main.params.r } else { main.params.width };
            let (out, pr) = if param & 0x200 != 0 {
                delstep_c(main, store, &del, &affected, c)
            } else {
                delstep_c_batched(
                    main,
                    store,
                    &del,
                    &affected,
                    c,
                    prune_at,
                    param & 0x400 != 0,
                    param & 0x800 != 0,
                )
            };
            (out, thread_cpu_ns() - c0, true, pr)
        }
        _ => {
            let (out, cpu, inl) = par_map(threads, &affected, |&p| {
                let kept: Vec<u32> = main.links(p).iter().copied().filter(|y| !del.contains(*y)).collect();
                if bug == 3 {
                    // Planted bug 3: drop the links, no repair, no guard.
                    return (kept, vec![]);
                }
                let mut ids: Vec<u32> = vec![];
                for &y in main.links(p) {
                    if del.contains(y) {
                        ids.extend(main.links(y).iter().copied().filter(|&z| z != p && !del.contains(z)));
                    } else {
                        ids.push(y);
                    }
                }
                ids.sort_unstable();
                ids.dedup();
                let Some(pv) = main.vec_of(store, p) else {
                    return (kept, vec![]);
                };
                let mut pool = Vec::with_capacity(ids.len());
                main.pool_batch(store, pv, &ids, &mut pool);
                let nl = main.robust_prune(store, p, &mut pool, r);
                (nl, ids)
            });
            let pr = vec![bug != 3; out.len()];
            (out, cpu, inl, pr)
        }
    };
    if arm != b'A' {
        st.repruned = pruned.iter().filter(|&&x| x).count() as u64;
    }
    let mut m2: VectorIndex = (**main).clone();
    m2.ghosts = Records::new(m2.params.width);
    m2.dead = Arc::new(RoaringBitmap::new());
    for x in &del {
        let old: Vec<u32> = m2.links(x).to_vec();
        for y in old {
            let d = m2.indeg.get(y as usize);
            m2.indeg.set(y as usize, d.saturating_sub(1));
        }
        m2.recs.remove(x);
    }
    for (i, (&p, (nl, _))) in affected.iter().zip(&lists).enumerate() {
        m2.set_list(p, nl);
        if pruned[i] {
            m2.note_prune(p, nl.len());
        }
    }
    if m2.entry == EMPTY || del.contains(m2.entry) {
        m2.entry = m2.recs.ids().next().unwrap_or(EMPTY);
    }
    let mut no_room: Vec<u32> = vec![];
    for (&p, (nl, ids)) in affected.iter().zip(&lists) {
        for &x in ids {
            if nl.contains(&x) || x == m2.entry || m2.indeg.get(x as usize) > 0 {
                continue;
            }
            let now = m2.links(p);
            if now.len() < m2.params.width {
                let mut v = now.to_vec();
                v.push(x);
                m2.set_list(p, &v);
            } else {
                no_room.push(x);
            }
        }
    }
    no_room.sort_unstable();
    no_room.dedup();
    st.no_room = no_room.iter().filter(|&&x| m2.indeg.get(x as usize) == 0).count() as u64;
    st.ns_delete = t.elapsed().as_nanos() as u64;
    st.cpu_delete_all = thread_cpu_ns() - c_del + if inline_d { 0 } else { cpu_d };
    st.dist_delete = mdist() - d_del;
    if d4::on() {
        d4::mstep(&m2, store, input.d4_id, "delete");
        d4::prev_links(&m2, main, &del, store, input.d4_id);
    }
    st.cpu_delete = cpu_d;
    let mut workers_cpu = if inline_d { 0 } else { cpu_d };

    // ---- insert, in rounds no larger than main'
    let l_build = m2.params.l_build;
    w5::set(w5::M_LBUILD, l_build);
    // A seeded link may name a new node a later round inserts: size the search stamps for it.
    if let Some(&(x, _)) = new_nodes.iter().max_by_key(|x| x.0) {
        m2.recs.end = m2.recs.end.max(x as usize + 1);
    }
    let mut rest: &[(u32, usize)] = &new_nodes;
    let round_frac = mr::frac();
    while !rest.is_empty() {
        st.rounds += 1;
        if m2.entry == EMPTY {
            let (x, _) = rest[0];
            m2.set_list(x, &[]);
            m2.entry = x;
            rest = &rest[1..];
            continue;
        }
        let mut take = rest.len().min(m2.recs.count.max(1));
        // SPIKE MR: with a round fraction, no larger than that share of main' as it grows.
        if round_frac > 0.0 {
            take = take.min(((m2.recs.count as f64 * round_frac) as usize).max(1));
        }
        let (round, later) = rest.split_at(take);
        let t = Instant::now();
        let m2r = &m2;
        let (outs, cpu_s, inline_s) = par_map(threads, round, |&(x, j)| {
            let q = m2r.vec_of(store, x).expect("new nodes have vectors");
            let mut pool = vec![];
            SCRATCH.with(|sc| {
                m2r.search_into(store, q, l_build, &mut sc.borrow_mut(), Some(&mut pool), &[]);
            });
            // L1's seed: the node's links in its frozen graph, to live new nodes.
            let mut have: Vec<u32> = pool.iter().map(|p| p.1).collect();
            have.sort_unstable();
            let seeds: Vec<u32> = fs[j]
                .links(x)
                .iter()
                .copied()
                .filter(|&y| y != x && new_set.contains(y) && have.binary_search(&y).is_err())
                .collect();
            m2r.pool_batch(store, q, &seeds, &mut pool);
            m2r.robust_prune(store, x, &mut pool, r)
        });
        st.ns_search += t.elapsed().as_nanos() as u64;
        st.cpu_search += cpu_s;
        if !inline_s {
            workers_cpu += cpu_s;
        }
        let t = Instant::now();
        for (&(x, _), out) in round.iter().zip(&outs) {
            m2.set_list(x, out);
            m2.note_prune(x, out.len());
        }
        st.ns_apply += t.elapsed().as_nanos() as u64;
        let t = Instant::now();
        let mut rev: Vec<(u32, u32)> = vec![];
        for (&(x, _), out) in round.iter().zip(&outs) {
            rev.extend(out.iter().map(|&m| (m, x)));
        }
        rev.sort_unstable();
        let mut i = 0;
        while i < rev.len() {
            let m = rev[i].0;
            let mut e = i;
            while e < rev.len() && rev[e].0 == m {
                e += 1;
            }
            let srcs: Vec<u32> = rev[i..e].iter().map(|x| x.1).collect();
            m2.back_edges_grouped(store, m, &srcs);
            i = e;
        }
        st.ns_back += t.elapsed().as_nanos() as u64;
        rest = later;
    }
    st.inserted = new_nodes.len() as u64;
    if d4::on() {
        d4::mstep(&m2, store, input.d4_id, "insert");
    }

    // ---- entry, then a link to any node left with none
    let t = Instant::now();
    m2.live = m2.recs.count as u64;
    if m2.live > 0 {
        m2.entry = m2.medoid(store);
    }
    // A record whose node a newer graph already hides (deleted since the read) may have no
    // vector at the read version: it is passed through by readers, and needs no in-link.
    let stranded: Vec<u32> = m2
        .recs
        .ids()
        .filter(|&x| {
            x != m2.entry && m2.indeg.get(x as usize) == 0 && m2.vec_of(store, x).is_some()
        })
        .collect();
    st.stranded = stranded.len() as u64;
    if bug != 3 {
        for x in stranded {
            let Some(q) = m2.vec_of(store, x) else {
                continue;
            };
            let near = SCRATCH.with(|sc| m2.search_into(store, q, l_build, &mut sc.borrow_mut(), None, &[]));
            let host = near
                .iter()
                .map(|c| c.1)
                .find(|&y| y != x && m2.links(y).len() < m2.params.width);
            if let Some(y) = host {
                let mut v = m2.links(y).to_vec();
                v.push(x);
                m2.set_list(y, &v);
                st.rescued += 1;
            } else {
                st.lost += 1;
            }
        }
    }
    st.ns_entry = t.elapsed().as_nanos() as u64;
    if d4::on() {
        d4::mstep(&m2, store, input.d4_id, "rescue");
    }
    let t_walk = Instant::now();
    if walk_on() && bug != 3 && m2.entry != EMPTY {
        walk(&mut m2, store, l_build, &mut st);
        if d4::on() {
            d4::mstep(&m2, store, input.d4_id, "walk");
        }
    }
    st.ns_walk = t_walk.elapsed().as_nanos() as u64;

    let t_blocks = Instant::now();
    let before: std::collections::HashSet<*const Block> = main.recs.block_ptrs().into_iter().collect();
    let after = m2.recs.block_ptrs();
    st.blocks_total = after.len() as u64;
    st.blocks_copied = after.iter().filter(|p| !before.contains(p)).count() as u64;
    st.ns_blocks = t_blocks.elapsed().as_nanos() as u64;
    st.ns_total = t_all.elapsed().as_nanos() as u64;
    // CPU: this thread's, plus the workers' in the parallel phases (this thread waits there).
    st.cpu_total = thread_cpu_ns() - c_all + workers_cpu;
    st.dist_total = mdist() - d_all;
    (m2, st)
}

/// SPIKE C1: build a main graph from `nodes` (those with a vector of the index's dimension in
/// `store`, a published version's node attributes). On 1 thread, unless `batched`, one node at a
/// time, as the synchronous build does ([`VectorIndex::build`]), so the graph is the same. Otherwise
/// the merge's insert: rounds no larger than the graph so far, searches and prunes split across
/// `threads`, then lists set serially with one prune per reverse-link target; then the medoid as
/// entry, a link to any node left with none, and the reachability walk when it is on. Returns the
/// graph and the CPU time of the parallel phases' workers (0 when inline).
pub fn build_main(
    params: VectorParams,
    attr: u16,
    store: &AttributeStore,
    nodes: &[u64],
    threads: usize,
    batched: bool,
) -> (VectorIndex, u64) {
    let mut m2 = VectorIndex::new(params, attr);
    if threads <= 1 && !batched {
        m2.build(store, nodes.iter().copied());
        return (m2, 0);
    }
    let mut new_nodes: Vec<u32> = nodes
        .iter()
        .map(|&n| n as u32)
        .filter(|&x| m2.vec_of(store, x).is_some())
        .collect();
    // In a random order (fixed seed), as ParlayANN builds: consecutive ids are often near each
    // other (SIFT's come image by image), and one round's nodes cannot see each other.
    if std::env::var("FALKORDB_VECTOR_BUILD_SHUFFLE").map_or(true, |v| v != "0") {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..new_nodes.len()).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            new_nodes.swap(i, (s % (i as u64 + 1)) as usize);
        }
    }
    if let Some(&x) = new_nodes.iter().max() {
        m2.recs.end = m2.recs.end.max(x as usize + 1);
    }
    let r = m2.params.r;
    let l_build = m2.params.l_build;
    let mut workers_cpu = 0u64;
    let t0 = std::time::Instant::now();
    let mut rest: &[u32] = &new_nodes;
    let mut done = 0usize;
    let mut next_report = 50_000usize;
    let permille = std::env::var("FALKORDB_VECTOR_BUILD_FRAC")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(20);
    let cap = (new_nodes.len() * permille / 1000).max(1);
    while !rest.is_empty() {
        if m2.entry == EMPTY {
            let x = rest[0];
            m2.set_list(x, &[]);
            m2.entry = x;
            rest = &rest[1..];
            done += 1;
            continue;
        }
        // Rounds double, up to a share of the build (ParlayANN's prefix doubling, max fraction
        // 0.02): a node searches only the graph built before its round.
        let take = rest.len().min(m2.recs.count.max(1)).min(cap);
        let (round, later) = rest.split_at(take);
        let m2r = &m2;
        let (outs, cpu_s, inline_s) = par_map(threads, round, |&x| {
            let q = m2r.vec_of(store, x).expect("build nodes have vectors");
            let mut pool = vec![];
            SCRATCH.with(|sc| {
                m2r.search_into(store, q, l_build, &mut sc.borrow_mut(), Some(&mut pool), &[]);
            });
            m2r.robust_prune(store, x, &mut pool, r)
        });
        if !inline_s {
            workers_cpu += cpu_s;
        }
        for (&x, out) in round.iter().zip(&outs) {
            m2.set_list(x, out);
            m2.note_prune(x, out.len());
        }
        let mut rev: Vec<(u32, u32)> = vec![];
        for (&x, out) in round.iter().zip(&outs) {
            rev.extend(out.iter().map(|&m| (m, x)));
        }
        rev.sort_unstable();
        let mut i = 0;
        while i < rev.len() {
            let m = rev[i].0;
            let mut e = i;
            while e < rev.len() && rev[e].0 == m {
                e += 1;
            }
            let srcs: Vec<u32> = rev[i..e].iter().map(|x| x.1).collect();
            m2.back_edges_grouped(store, m, &srcs);
            i = e;
        }
        done += take;
        // The entry moves to the medoid each time the graph doubles, as one-at-a-time inserts
        // move it (`insert`), so the later rounds' searches start from the middle.
        let before = (done - take) as u64;
        if done >= 64 && (done as u64).ilog2() != before.max(1).ilog2() {
            m2.live = m2.recs.count as u64;
            m2.entry = m2.medoid(store);
        }
        if done >= next_report {
            eprintln!("VBUILD {done} {:.1}s (batched, {threads} threads)", t0.elapsed().as_secs_f64());
            next_report = done + 50_000;
        }
        rest = later;
    }
    m2.live = m2.recs.count as u64;
    if m2.live > 0 {
        m2.entry = m2.medoid(store);
    }
    let stranded: Vec<u32> = m2
        .recs
        .ids()
        .filter(|&x| x != m2.entry && m2.indeg.get(x as usize) == 0)
        .collect();
    for x in stranded {
        let Some(q) = m2.vec_of(store, x) else {
            continue;
        };
        let near = SCRATCH.with(|sc| m2.search_into(store, q, l_build, &mut sc.borrow_mut(), None, &[]));
        if let Some(y) = near
            .iter()
            .map(|c| c.1)
            .find(|&y| y != x && m2.links(y).len() < m2.params.width)
        {
            let mut v = m2.links(y).to_vec();
            v.push(x);
            m2.set_list(y, &v);
        }
    }
    if walk_on() && m2.entry != EMPTY {
        let mut st = MergeStats::default();
        walk(&mut m2, store, l_build, &mut st);
        eprintln!(
            "VBUILD walk unmarked={} room={} evict={} failed={}",
            st.walk_unmarked, st.walk_room, st.walk_evict, st.walk_failed
        );
    }
    eprintln!("VBUILD done {done} {:.1}s (batched, {threads} threads)", t0.elapsed().as_secs_f64());
    (m2, workers_cpu)
}

/// SPIKE D5: mark every node reachable from `g`'s entry over its links, then link each live node
/// left unmarked (id order) from the nearest node a search for its vector finds with room in its
/// list; if none of the `l` results has room, evict from the nearest result the link whose
/// target has the most in-links. After each rescue, mark everything reachable from the rescued
/// node, so a closed group costs one rescue. Records with no vector at this version are skipped
/// (readers pass through them; they need no in-link).
fn walk(
    g: &mut VectorIndex,
    store: &AttributeStore,
    l: usize,
    st: &mut MergeStats,
) {
    let c0 = thread_cpu_ns();
    let d0 = mdist();
    let n = g.recs.end;
    let mut marked = vec![false; n];
    let mut visited = 0u64;
    let mark_from = |g: &VectorIndex, s: u32, marked: &mut Vec<bool>, visited: &mut u64| {
        if marked[s as usize] {
            return;
        }
        marked[s as usize] = true;
        let mut q = vec![s];
        while let Some(x) = q.pop() {
            *visited += 1;
            for &y in g.links(x) {
                if (y as usize) < marked.len() && !marked[y as usize] && g.recs.contains(y) {
                    marked[y as usize] = true;
                    q.push(y);
                }
            }
        }
    };
    mark_from(g, g.entry, &mut marked, &mut visited);
    let todo: Vec<u32> = g
        .recs
        .ids()
        .filter(|&x| !marked[x as usize] && g.vec_of(store, x).is_some())
        .collect();
    st.walk_unmarked = todo.len() as u64;
    for x in todo {
        if marked[x as usize] {
            continue;
        }
        let Some(q) = g.vec_of(store, x) else {
            continue;
        };
        let near = SCRATCH.with(|sc| g.search_into(store, q, l, &mut sc.borrow_mut(), None, &[]));
        let near: Vec<u32> = near.iter().map(|c| c.1).filter(|&y| y != x && marked[y as usize]).collect();
        if let Some(&y) = near.iter().find(|&&y| g.links(y).len() < g.params.width) {
            let mut v = g.links(y).to_vec();
            v.push(x);
            g.set_list(y, &v);
            st.walk_room += 1;
        } else if let Some(&y) = near.first() {
            let mut v = g.links(y).to_vec();
            let (i, _) = v
                .iter()
                .enumerate()
                .max_by_key(|e| g.indeg.get(*e.1 as usize))
                .expect("a full list is not empty");
            v[i] = x;
            g.set_list(y, &v);
            st.walk_evict += 1;
        } else {
            st.walk_failed += 1;
            continue;
        }
        mark_from(g, x, &mut marked, &mut visited);
    }
    // Check: live nodes with a vector still unreachable after the walk (an eviction can strand one).
    let mut again = vec![false; n];
    mark_from(g, g.entry, &mut again, &mut visited);
    st.walk_failed += g
        .recs
        .ids()
        .filter(|&x| !again[x as usize] && g.vec_of(store, x).is_some())
        .count() as u64;
    st.walk_visited = visited;
    st.walk_dist = mdist() - d0;
    st.cpu_walk = thread_cpu_ns() - c0;
}

impl MergeStats {
    /// Add this merge to the W4 counters.
    pub fn record(&self) {
        w4::add(w4::NO_ROOM, self.no_room);
        w4::add(w4::STRANDED, self.stranded);
        w4::add(w4::RESCUED, self.rescued);
        w4::add(w4::LOST, self.lost);
        w4::add(w4::NS_DELETE, self.ns_delete);
        w4::add(w4::NS_SEARCH, self.ns_search);
        w4::add(w4::NS_BACK, self.ns_back);
        w4::add(w4::NS_APPLY, self.ns_apply);
        w4::add(w4::NS_ENTRY, self.ns_entry);
        w4::add(w4::NS_TOTAL, self.ns_total);
        w4::add(w4::DELETED, self.deleted);
        w4::add(w4::INSERTED, self.inserted);
        w4::add(w4::REPRUNED, self.repruned);
        w4::add(w4::BLOCKS, self.blocks_copied);
        w4::add(w4::W_UNMARKED, self.walk_unmarked);
        w4::add(w4::W_ROOM, self.walk_room);
        w4::add(w4::W_EVICT, self.walk_evict);
        w4::add(w4::W_FAILED, self.walk_failed);
        w4::add(w4::W_DIST, self.walk_dist);
        w4::add(w4::W_VISITED, self.walk_visited);
        w4::add(w4::W_CPU, self.cpu_walk);
    }
}

/// SPIKE D4: a findability check after every new version of a vector index
/// (`FALKORDB_VECTOR_D4=1`). For each graph, the live records a reader must find there; each one
/// a search misses is classed (a) no in-link, (b) closed group, (c) only through more dead nodes
/// than the hop budget, (d) reachable within the budget but the search's visiting order misses it.
/// Lines go to stderr, prefixed `D4 `.
#[allow(clippy::all, clippy::pedantic, clippy::nursery, reason = "spike D4 diagnosis")]
pub mod d4 {
    use super::{dead_mode, AttributeStore, VectorIndex, EMPTY, SCRATCH};
    use std::cell::Cell;
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::Mutex;

    thread_local! {
        static VER: Cell<u64> = const { Cell::new(0) };
    }
    pub static MERGE_ID: AtomicU64 = AtomicU64::new(0);
    static CHECKS: AtomicU64 = AtomicU64::new(0);

    pub fn set_ver(v: u64) {
        VER.with(|c| c.set(v));
    }

    fn ver() -> u64 {
        VER.with(Cell::get)
    }

    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("FALKORDB_VECTOR_D4").is_ok_and(|v| v == "1"))
    }

    struct Lost {
        ver: u64,
        check: u64,
        event: String,
        graph: String,
        class: char,
    }

    static STATE: Mutex<Option<HashMap<u32, Lost>>> = Mutex::new(None);

    fn out_links<'a>(
        g: &'a VectorIndex,
        x: u32,
    ) -> impl Iterator<Item = u32> + 'a {
        g.links(x)
            .iter()
            .chain(g.ghosts.get(x).unwrap_or(&[]))
            .copied()
    }

    fn fmt_ids(v: &[u32]) -> String {
        let s: Vec<String> = v.iter().map(u32::to_string).collect();
        s.join(",")
    }

    /// The live ids of `g` (with `newer` hiding records) and the ones a search misses:
    /// `(node, class, detail)`.
    pub(super) fn graph_check(
        g: &VectorIndex,
        newer: &[&VectorIndex],
        store: &AttributeStore,
    ) -> (Vec<u32>, Vec<(u32, char, String)>) {
        let dead = |x: u32| {
            g.dead.contains(x) || newer.iter().any(|n| n.dead.contains(x) || n.recs.contains(x))
        };
        let ids: Vec<u32> = g.recs.ids().collect();
        let live: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&x| !dead(x) && g.vec_of(store, x).is_some())
            .collect();
        if live.is_empty() {
            return (live, vec![]);
        }
        if g.entry == EMPTY {
            let lost = live.iter().map(|&x| (x, 'e', String::from("no entry"))).collect();
            return (live, lost);
        }
        // Structural reachability from the entry over every link (ghost links too).
        let mut rs: HashSet<u32> = HashSet::new();
        let mut st = vec![g.entry];
        rs.insert(g.entry);
        while let Some(x) = st.pop() {
            for y in out_links(g, x) {
                if rs.insert(y) {
                    st.push(y);
                }
            }
        }
        // Reachability within the hop budget, as `search_into` passes dead nodes, without its
        // first-come stamping: the most hops left each node was reached with.
        let hops = i32::from(dead_mode());
        let mut best: HashMap<u32, i32> = HashMap::new();
        let mut q: VecDeque<(u32, i32)> = VecDeque::new();
        q.push_back((g.entry, hops));
        while let Some((x, left)) = q.pop_front() {
            if best.get(&x).is_some_and(|&b| b >= left) {
                continue;
            }
            best.insert(x, left);
            let xd = dead(x);
            if !xd {
                for &y in g.links(x) {
                    q.push_back((y, hops));
                }
            }
            if left > 0 {
                let own: &[u32] = if xd { g.links(x) } else { &[] };
                for &y in own.iter().chain(g.ghosts.get(x).unwrap_or(&[])) {
                    if left == 1 && dead(y) {
                        continue;
                    }
                    q.push_back((y, left - 1));
                }
            }
        }
        // The real search, four fixed queries (l = max(efRuntime, 400), as the readers ask).
        let dim = g.params.dim;
        let l = g.params.ef_runtime.max(400);
        let queries: [Vec<f32>; 4] = [
            vec![0.5; dim],
            vec![0.0; dim],
            vec![1.0; dim],
            (0..dim).map(|i| (i % 2) as f32).collect(),
        ];
        let found: Vec<HashSet<u32>> = queries
            .iter()
            .map(|qv| {
                SCRATCH.with(|sc| {
                    g.search_into(store, qv, l, &mut sc.borrow_mut(), None, newer)
                        .into_iter()
                        .map(|c| c.1)
                        .collect()
                })
            })
            .collect();
        let mut indeg: HashMap<u32, (u32, u32)> = HashMap::new();
        for &p in &ids {
            for &y in g.links(p) {
                indeg.entry(y).or_default().0 += 1;
            }
            for &y in g.ghosts.get(p).unwrap_or(&[]) {
                indeg.entry(y).or_default().1 += 1;
            }
        }
        let mut lost = vec![];
        for &x in &live {
            let missed: Vec<usize> = (0..found.len()).filter(|&i| !found[i].contains(&x)).collect();
            if missed.is_empty() {
                continue;
            }
            let (din, dgh) = indeg.get(&x).copied().unwrap_or((0, 0));
            let xv = g.vec_of(store, x).unwrap_or(&[]);
            let copies: Vec<u32> = live
                .iter()
                .copied()
                .filter(|&y| y != x && g.vec_of(store, y).is_some_and(|v| v == xv))
                .collect();
            let base = format!(
                "indeg={din} ghost_in={dgh} list=[{}] copies_live=[{}] missed_q={missed:?}",
                fmt_ids(g.links(x)),
                fmt_ids(&copies)
            );
            let (class, detail) = if !rs.contains(&x) {
                if din + dgh == 0 {
                    ('a', base)
                } else {
                    // The undirected component of x among records the entry cannot reach.
                    let mut comp: HashSet<u32> = HashSet::new();
                    let mut st = vec![x];
                    comp.insert(x);
                    while let Some(y) = st.pop() {
                        for &z in &ids {
                            if rs.contains(&z) || comp.contains(&z) {
                                continue;
                            }
                            if out_links(g, y).any(|w| w == z) || out_links(g, z).any(|w| w == y) {
                                comp.insert(z);
                                st.push(z);
                            }
                        }
                    }
                    let mut members: Vec<u32> = comp.into_iter().collect();
                    members.sort_unstable();
                    let same = members
                        .iter()
                        .all(|&y| g.vec_of(store, y).is_some_and(|v| v == xv));
                    let lists: Vec<String> = members
                        .iter()
                        .map(|&y| {
                            format!(
                                "{y}{}:[{}]",
                                if dead(y) { "(dead)" } else { "" },
                                fmt_ids(g.links(y))
                            )
                        })
                        .collect();
                    (
                        'b',
                        format!(
                            "{base} group_n={} group_same_vec={same} group={{{}}}",
                            members.len(),
                            lists.join(" ")
                        ),
                    )
                }
            } else if !best.contains_key(&x) {
                ('c', base)
            } else {
                ('d', base)
            };
            lost.push((x, class, detail));
        }
        (live, lost)
    }

    /// A check of a version on the published lineage (apply, rebase, merge publish): print a node
    /// the first time a search misses it, when its graph or class changes, and when it is found
    /// again or is no longer live.
    pub(super) fn record(
        lost: Vec<(u32, String, char, String)>,
        live: &HashSet<u32>,
        event: &str,
    ) {
        let v = ver();
        let n = CHECKS.fetch_add(1, Relaxed) + 1;
        let mut guard = STATE.lock().unwrap();
        let map = guard.get_or_insert_with(HashMap::new);
        let now: HashSet<u32> = lost.iter().map(|l| l.0).collect();
        for (x, graph, class, detail) in lost {
            match map.get_mut(&x) {
                None => {
                    eprintln!(
                        "D4 LOST node={x} ver={v} check={n} ev={event} graph={graph} class={class} {detail}"
                    );
                    map.insert(x, Lost { ver: v, check: n, event: event.to_string(), graph, class });
                }
                Some(l) if l.graph != graph || l.class != class => {
                    eprintln!(
                        "D4 CHANGE node={x} ver={v} check={n} ev={event} graph={}->{graph} class={}->{class} {detail}",
                        l.graph, l.class
                    );
                    l.graph = graph;
                    l.class = class;
                }
                Some(_) => {}
            }
        }
        let gone: Vec<u32> = map.keys().copied().filter(|x| !now.contains(x)).collect();
        for x in gone {
            let l = map.remove(&x).unwrap();
            let what = if live.contains(&x) { "FOUND" } else { "GONE" };
            eprintln!(
                "D4 {what} node={x} ver={v} check={n} ev={event} lost_ver={} lost_check={} lost_ev={} last_graph={} last_class={} versions={}",
                l.ver, l.check, l.event, l.graph, l.class, v.saturating_sub(l.ver)
            );
        }
    }

    /// For each node the delete step leaves unfindable in `m2`: which records of the main it read
    /// linked to it, and what became of each link (the linker deleted, or re-pruned away).
    pub(super) fn prev_links(
        m2: &VectorIndex,
        main: &VectorIndex,
        del: &roaring::RoaringBitmap,
        store: &AttributeStore,
        merge: u64,
    ) {
        let (_, lost) = graph_check(m2, &[], store);
        let main_ids: Vec<u32> = main.recs.ids().collect();
        let (_, before) = graph_check(main, &[], store);
        let lost_before: HashSet<u32> = before.iter().map(|l| l.0).collect();
        for (x, class, _) in lost {
            let mut parts = vec![];
            for &p in &main_ids {
                if !main.links(p).contains(&x) {
                    continue;
                }
                if del.contains(p) {
                    let ins: Vec<String> = main_ids
                        .iter()
                        .filter(|&&q| main.links(q).contains(&p) && !del.contains(q))
                        .map(|&q| format!("{q}{}", if m2.links(q).contains(&x) { "+x" } else { "" }))
                        .collect();
                    parts.push(format!("{p}(deleted;its_in=[{}])", ins.join(",")));
                } else if m2.links(p).contains(&x) {
                    parts.push(format!("{p}(kept)"));
                } else {
                    parts.push(format!(
                        "{p}(re-pruned_away;old=[{}];new=[{}])",
                        fmt_ids(main.links(p)),
                        fmt_ids(m2.links(p))
                    ));
                }
            }
            eprintln!(
                "D4 PREV merge={merge} node={x} class={class} lost_in_read_main={} in_links_in_read_main: {}",
                lost_before.contains(&x),
                parts.join(" ")
            );
        }
    }

    /// A check of a merge's new main between its steps (not published; no state kept).
    pub(super) fn mstep(
        m2: &VectorIndex,
        store: &AttributeStore,
        merge: u64,
        step: &str,
    ) {
        let (live, lost) = graph_check(m2, &[], store);
        for (x, class, detail) in lost {
            eprintln!(
                "D4 MSTEP merge={merge} step={step} node={x} live={} class={class} {detail}",
                live.len()
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names, reason = "spike test")]
mod tests {
    use super::*;
    use crate::runtime::value::{F32Vector, Value};
    use roaring::RoaringTreemap;

    /// A deterministic vector per id (xorshift), `d` dimensions.
    fn vector(
        id: u64,
        d: usize,
    ) -> Vec<f32> {
        let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..d)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 1000) as f32 / 1000.0
            })
            .collect()
    }

    fn put(
        store: &mut AttributeStore,
        ids: std::ops::Range<u64>,
        d: usize,
    ) {
        let ids: Vec<u64> = ids.collect();
        let rows: Vec<Value> = ids
            .iter()
            .map(|&i| Value::VecF32(F32Vector::from_iter(vector(i, d).into_iter())))
            .collect();
        store.insert_attrs_rows(&ids, &[0], &rows).unwrap();
    }

    fn put_vec(
        store: &mut AttributeStore,
        id: u64,
        v: &[f32],
    ) {
        let mut gone = RoaringTreemap::new();
        gone.insert(id);
        store.remove_all(&gone);
        let rows = [Value::VecF32(F32Vector::from_iter(v.iter().copied()))];
        store.insert_attrs_rows(&[id], &[0], &rows).unwrap();
    }

    fn brute(
        store: &AttributeStore,
        live: &[u64],
        q: &[f32],
        k: usize,
    ) -> Vec<u64> {
        let mut all: Vec<(f32, u64)> = live
            .iter()
            .map(|&i| (sqeuclid(q, store.vec_f32(i, 0).unwrap()), i))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        all.into_iter().take(k).map(|x| x.1).collect()
    }

    /// A writer's copy of W shares every block it does not write with the version it forked
    /// from, and that version (a reader's) does not see the writer's insert.
    #[test]
    fn writer_copy_shares_pages_and_readers_keep_theirs() {
        let d = 32;
        let mut store = AttributeStore::new();
        put(&mut store, 0..2000, d);
        let mut w = VectorIndex::new(VectorParams::new(d, 32, 200, 10), 0);
        w.build(&store, 0..2000);
        let published = Arc::new(w);

        // the writer's fork: a new node, then its insert into the fork's own W
        let mut fork_store = store.new_version();
        put(&mut fork_store, 2000..2001, d);
        let mut fork = Arc::clone(&published);
        Arc::make_mut(&mut fork).apply(&mut vec![(2000, true)], &fork_store);

        assert!(fork.contains(2000));
        assert!(
            !published.contains(2000),
            "the reader's W must not see the insert"
        );
        let q = vector(2000, d);
        assert_eq!(fork.query(&fork_store, &q, 1)[0], (2000, 0.0));
        assert_ne!(published.query(&store, &q, 1)[0].0, 2000);

        let a = published.recs.block_ptrs();
        let b = fork.recs.block_ptrs();
        let shared = b.iter().filter(|p| a.contains(p)).count();
        let total = b.len();
        println!("record blocks shared by the writer's W: {shared} of {total}");
        assert!(
            shared > 0 && total - shared <= 1 + 64,
            "one insert writes at most R + 1 records"
        );
    }

    /// Recall@10 against brute force, before and after deleting every 10th node, at L = 10, 20
    /// and 50. Uniform random vectors in 32 dimensions: a harder set than SIFT.
    fn recall_at(
        w: &mut VectorIndex,
        store: &AttributeStore,
        live: &[u64],
        l: usize,
    ) -> f64 {
        w.params.ef_runtime = l;
        let (mut hits, nq) = (0usize, 200u64);
        for qi in 0..nq {
            let q = vector(1_000_000 + qi, w.dim());
            let got: Vec<u64> = w.query(store, &q, 10).into_iter().map(|x| x.0).collect();
            assert!(
                got.iter().all(|g| live.binary_search(g).is_ok()),
                "a dead node returned"
            );
            let truth = brute(store, live, &q, 10);
            hits += got.iter().filter(|g| truth.contains(g)).count();
        }
        hits as f64 / (nq as f64 * 10.0)
    }

    #[test]
    fn recall_against_brute_force() {
        let d = 32;
        let n = 3000u64;
        let mut store = AttributeStore::new();
        put(&mut store, 0..n, d);
        let mut w = VectorIndex::new(VectorParams::new(d, 32, 200, 10), 0);
        // half built, half inserted one unit of work at a time
        w.build(&store, 0..n / 2);
        for i in n / 2..n {
            w.apply(&mut vec![(i, true)], &store);
        }
        let all: Vec<u64> = (0..n).collect();
        let before: Vec<f64> = [10, 20, 50]
            .iter()
            .map(|&l| recall_at(&mut w, &store, &all, l))
            .collect();
        // delete every 10th node; its vector goes from the store too, as a DELETE does
        let mut gone = RoaringTreemap::new();
        for i in (0..n).step_by(10) {
            w.apply(&mut vec![(i, false)], &store);
            gone.insert(i);
        }
        store.remove_all(&gone);
        let live: Vec<u64> = (0..n).filter(|i| i % 10 != 0).collect();
        let after: Vec<f64> = [10, 20, 50]
            .iter()
            .map(|&l| recall_at(&mut w, &store, &live, l))
            .collect();
        println!(
            "recall@10 at L = 10/20/50, {n} nodes: {before:.4?}; after 10% deleted: {after:.4?}"
        );
        assert!(before[2] >= 0.95 && after[2] >= 0.95);
    }

    /// SPIKE W3b: every live node is returned exactly once by KNN(k = all), and found by its own
    /// vector; no removed node is returned.
    fn check_set(
        s: &mut VectorSet,
        store: &AttributeStore,
        live: &std::collections::BTreeSet<u64>,
        d: usize,
    ) {
        s.params.ef_runtime = 400;
        for g in Arc::make_mut(&mut s.frozen).iter_mut() {
            Arc::make_mut(g).params.ef_runtime = 400;
        }
        Arc::make_mut(&mut s.w).params.ef_runtime = 400;
        let q = vec![0.5f32; d];
        let dups = w1::C[w1::Q_DUPS].load(std::sync::atomic::Ordering::Relaxed);
        let got = s.query(store, &q, live.len() + 50);
        assert_eq!(
            w1::C[w1::Q_DUPS].load(std::sync::atomic::Ordering::Relaxed),
            dups,
            "two graphs returned one node (a stale record counted as live)"
        );
        let ids: Vec<u64> = got.iter().map(|x| x.0).collect();
        let set: std::collections::BTreeSet<u64> = ids.iter().copied().collect();
        assert_eq!(ids.len(), set.len(), "a node returned twice");
        assert_eq!(&set, live, "KNN(k = all) != live set");
        for &n in live {
            let v = store.vec_f32(n, 0).unwrap().to_vec();
            let r = s.query(store, &v, 1);
            assert_eq!(r[0].1, 0.0, "node {n} not found by its own vector");
        }
    }

    /// SPIKE W3b: random churn (create with the lowest free id, update, delete) in one unit of
    /// work at a time; after every 500 operations every live node must be returned by KNN(k = all).
    #[test]
    fn churn_keeps_every_live_node_reachable() {
        let d = 16;
        let mut bad: Vec<String> = vec![];
        let dup: u64 = std::env::var("W3B_DUP").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
        // SPIKE U1: `eager` cells (ghosts off, no orphan patch); `U1_ONLY=eager|overwrite` runs one kind.
        let only = std::env::var("U1_ONLY").unwrap_or_default();
        for (f, tomb, ghost, eager) in [
            (0, false, 0u8, false), (100, false, 0, false), (100, true, 0, false),
            (0, false, 1, false), (100, false, 1, false), (100, true, 1, false),
            (0, false, 0, true), (100, false, 0, true), (100, true, 0, true),
        ] {
            if (only == "eager" && !eager) || (only == "overwrite" && eager) {
                continue;
            }
            GHOST_MODE.store(ghost, std::sync::atomic::Ordering::Relaxed);
            u1::MODE.store(u8::from(eager), std::sync::atomic::Ordering::Relaxed);
            let mut store = AttributeStore::new();
            put(&mut store, 0..300, d);
            let mut s = VectorSet::with(VectorParams::new(d, 8, 64, 10), 0, f, tomb);
            s.build(&store, &(0..300).collect::<Vec<_>>());
            let mut live: std::collections::BTreeSet<u64> = (0..300).collect();
            let mut rng = 0x2545_F491_4F6C_DD1Du64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut seq = 10_000_000u64;
            let mut zset: Vec<u64> = vec![];
            let hot: bool = std::env::var("W3B_HOT").is_ok();
            for step in 1..=3000 {
                let op = next() % if hot { 5 } else { 3 };
                if op == 3 {
                    // label removed: out of the index, vector stays in the store
                    let v: Vec<u64> = live.iter().copied().take(250).collect();
                    let id = v[(next() % v.len() as u64) as usize];
                    s.apply(&mut vec![(id, false)], &store);
                    live.remove(&id);
                    zset.push(id);
                    continue;
                }
                if op == 4 {
                    if let Some(id) = zset.pop() {
                        s.apply(&mut vec![(id, true)], &store);
                        live.insert(id);
                    }
                    continue;
                }
                if op == 0 || live.len() < 50 {
                    let id = (0..).find(|i| !live.contains(i) && !zset.contains(i)).unwrap();
                    seq += 1;
                    put_vec(&mut store, id, &vector(seq % dup, d));
                    s.apply(&mut vec![(id, true)], &store);
                    live.insert(id);
                } else {
                    let v: Vec<u64> = live.iter().copied().take(if hot { 250 } else { usize::MAX }).collect();
                    let id = v[(next() % v.len() as u64) as usize];
                    if op == 1 {
                        seq += 1;
                        put_vec(&mut store, id, &vector(seq % dup, d));
                        s.apply(&mut vec![(id, false), (id, true)], &store);
                    } else {
                        let mut gone = RoaringTreemap::new();
                        gone.insert(id);
                        s.apply(&mut vec![(id, false)], &store);
                        store.remove_all(&gone);
                        live.remove(&id);
                    }
                }
                if step % 500 == 0 {
                    s.params.ef_runtime = 400;
                    let got = s.query(&store, &[0.5f32; 16], live.len() + 50);
                    let set: std::collections::BTreeSet<u64> = got.iter().map(|x| x.0).collect();
                    let missing = live.difference(&set).count();
                    let extra = set.difference(&live).count();
                    println!("f={f} tomb={tomb} ghost={ghost} eager={eager} step {step}: live {} missing {missing} extra {extra} graphs {}", live.len(), s.graphs());
                    if s.graphs() == 1 {
                        let (a, b) = unreachable_split(&s.w);
                        println!("D2 unreachable from entry: no incoming {a}, some incoming {b}; {}", guard_counters());
                    }
                    // SPIKE U1: where each missing node's newest record is, and its in-links there.
                    for &x in live.difference(&set) {
                        let x32 = x as u32;
                        let mut gs: Vec<(String, &VectorIndex)> = s.frozen.iter().enumerate().map(|(i, g)| (format!("f{i}"), g.as_ref())).collect();
                        gs.push(("W".into(), s.w.as_ref()));
                        let Some((name, g)) = gs.iter().rev().find(|(_, g)| g.recs.contains(x32)) else {
                            println!("U1 MISSING {x}: no record");
                            continue;
                        };
                        let ins: Vec<u32> = g.recs.ids().filter(|&y| g.links(y).contains(&x32)).collect();
                        let dead_ins = ins.iter().filter(|&&y| g.is_dead(y)).count();
                        let dead_ins_of_ins = ins.iter().filter(|&&y| g.is_dead(y)).map(|&y| g.recs.ids().filter(|&z| g.links(z).contains(&y)).count()).collect::<Vec<_>>();
                        println!("U1 MISSING {x}: newest record in {name} (of {}), in-links {} of which dead {dead_ins} (their in-links {dead_ins_of_ins:?}), entry {}", gs.len(), ins.len(), g.entry);
                    }
                    assert_eq!(extra, 0);
                    // Ghosts off is the comparison: printed, not asserted (it loses nodes at F 100).
                    if dup == u64::MAX && missing > 0 && (ghost == 1 || eager) {
                        bad.push(format!("f={f} tomb={tomb} ghost={ghost} eager={eager} step {step}: {missing} missing"));
                    }
                }
            }
        }
        GHOST_MODE.store(255, std::sync::atomic::Ordering::Relaxed);
        u1::MODE.store(255, std::sync::atomic::Ordering::Relaxed);
        println!("U1 counters: {:?}", u1::snapshot());
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// SPIKE MW: with FREEZE_TOMBS a W holding only tombstones freezes at F of them, and the
    /// merge input takes every frozen graph; without it, it never freezes.
    #[test]
    fn delete_only_w_freezes_with_freeze_tombs() {
        let d = 16;
        let mut store = AttributeStore::new();
        put(&mut store, 0..400, d);
        for on in [0u8, 1] {
            mw::TOMBS.store(on, std::sync::atomic::Ordering::Relaxed);
            let mut s = VectorSet::with(VectorParams::new(d, 8, 64, 10), 0, 100, true);
            s.build(&store, &(0..400).collect::<Vec<_>>());
            assert_eq!(s.frozen.len(), 4);
            for i in 0..250 {
                s.apply(&mut vec![(i, false)], &store);
            }
            let tombs: u64 = s.frozen.iter().map(|g| g.dead_count()).sum::<u64>() + s.w.dead_count();
            assert_eq!(tombs, 250);
            if on == 1 {
                assert_eq!(s.frozen.len(), 6, "two delete-only graphs of 100");
                assert_eq!(s.frozen[5].slots(), 0);
                assert_eq!(s.w.dead_count(), 50);
                assert_eq!(s.merge_input().unwrap().consumed.len(), 6);
            } else {
                assert_eq!(s.frozen.len(), 4);
                assert_eq!(s.w.dead_count(), 250);
            }
        }
        mw::TOMBS.store(255, std::sync::atomic::Ordering::Relaxed);
    }

    /// SPIKE W3b: delete then reissue of the same id while its old record is in a frozen graph,
    /// and while it is still in W; an update of a vector whose old record is in a frozen graph,
    /// and in W. Both dead-state modes, 2 frozen graphs of 200 plus W.
    #[test]
    fn reissue_and_update_across_graphs() {
        for tomb in [false, true] {
            let d = 16;
            let mut store = AttributeStore::new();
            put(&mut store, 0..550, d);
            let mut s = VectorSet::with(VectorParams::new(d, 8, 64, 10), 0, 200, tomb);
            s.build(&store, &(0..400).collect::<Vec<_>>());
            for i in 400..550 {
                s.apply(&mut vec![(i, true)], &store);
            }
            assert_eq!(s.frozen.len(), 2);
            assert_eq!(s.w.live(), 150);
            let mut live: std::collections::BTreeSet<u64> = (0..550).collect();
            check_set(&mut s, &store, &live, d);
            let far = |i: u64| -> Vec<f32> { vector(7_000_000 + i, d).iter().map(|x| x + 3.0).collect() };

            // 1. delete then reissue, old record in frozen graph 0 (id 10) and in W (id 450).
            for id in [10u64, 450] {
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                s.apply(&mut vec![(id, false)], &store);
                store.remove_all(&gone);
                live.remove(&id);
                check_set(&mut s, &store, &live, d);
                put_vec(&mut store, id, &far(id));
                s.apply(&mut vec![(id, true)], &store);
                live.insert(id);
                check_set(&mut s, &store, &live, d);
                let r = s.query(&store, &far(id), 1);
                assert_eq!(r[0], (id, 0.0), "tomb={tomb}: reissued {id} not at its new place");
            }
            // 1b. delete, then the id comes back as a node outside the index that has a vector
            // in the indexed attribute (as a node without the label would): never returned.
            {
                let id = 30u64;
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                s.apply(&mut vec![(id, false)], &store);
                store.remove_all(&gone);
                live.remove(&id);
                put_vec(&mut store, id, &vector(id, d));
                check_set(&mut s, &store, &live, d);
            }
            // 2. update (delete + insert in one unit of work), old record in frozen graph 1 (id
            // 250) and in W (id 460).
            for id in [250u64, 460] {
                put_vec(&mut store, id, &far(id));
                s.apply(&mut vec![(id, false), (id, true)], &store);
                check_set(&mut s, &store, &live, d);
                let r = s.query(&store, &far(id), 1);
                assert_eq!(r[0], (id, 0.0), "tomb={tomb}: updated {id} not at its new place");
            }
            // 3. the old records are dead where they are: in (a) by their own graph's bitmap, in
            // (b) by the newer record in W.
            if tomb {
                assert!(s.frozen[0].recs.contains(10) && !s.frozen[0].dead.contains(10));
            } else {
                assert!(s.frozen[0].dead.contains(10) && s.frozen[1].dead.contains(250));
            }
            // 4. freeze W (now holding the reissued ids) and churn more: delete the reissued
            // 10 again, reissue it once more, delete a frozen id without reissue.
            put(&mut store, 550..610, d);
            for i in 550..610 {
                s.apply(&mut vec![(i, true)], &store);
                live.insert(i);
            }
            assert_eq!(s.frozen.len(), 3);
            for id in [10u64, 20] {
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                s.apply(&mut vec![(id, false)], &store);
                store.remove_all(&gone);
                live.remove(&id);
            }
            check_set(&mut s, &store, &live, d);
            put_vec(&mut store, 10, &vector(10, d));
            s.apply(&mut vec![(10, true)], &store);
            live.insert(10);
            check_set(&mut s, &store, &live, d);
            println!("tomb={tomb}: graphs {}, W live {}", s.graphs(), s.w.live());
        }
    }

    // ---------------------------------------------------------------- SPIKE PL

    /// SPIKE PL: ids whose state the list gets wrong by position: the newest graph holding the id
    /// (a record or a tombstone; main is the oldest) must hold a live record exactly when the id
    /// is live, and every live id needs a holder.
    fn pl_state_wrong(
        s: &VectorSet,
        live: &std::collections::BTreeSet<u64>,
    ) -> Vec<u64> {
        let list: Vec<&VectorIndex> =
            std::iter::once(s.main.as_ref()).chain(s.frozen.iter().map(AsRef::as_ref)).collect();
        let mut ids: std::collections::BTreeSet<u64> = live.clone();
        for g in &list {
            ids.extend(g.recs.ids().map(u64::from));
            ids.extend(g.dead.iter().map(u64::from));
        }
        ids.into_iter()
            .filter(|&x| {
                let holder = list
                    .iter()
                    .rev()
                    .find(|g| g.recs.contains(x as u32) || g.dead.contains(x as u32));
                holder.is_some_and(|g| g.contains(x)) != live.contains(&x)
            })
            .collect()
    }

    /// SPIKE PL: one write of `n` new vectors plus deletes, label removals, updates and
    /// re-inserts of the given ids (one graph in design B). Returns the new ids.
    #[allow(clippy::too_many_arguments)]
    fn pl_write(
        wl: &mut Wl,
        n: usize,
        deletes: &[u64],
        label_off: &[u64],
        updates: &[u64],
        reinserts: &[u64],
    ) -> Vec<u64> {
        let mut ch = vec![];
        let mut ids = vec![];
        for _ in 0..n {
            let id = wl.next_id;
            wl.next_id += 1;
            let v = wl.vector();
            put_vec(&mut wl.store, id, &v);
            ch.push((id, true));
            ids.push(id);
        }
        for &id in updates.iter().chain(reinserts) {
            let v = wl.vector();
            put_vec(&mut wl.store, id, &v);
            ch.push((id, false));
            ch.push((id, true));
        }
        for &id in deletes.iter().chain(label_off) {
            ch.push((id, false));
        }
        wl.s.apply(&mut ch, &wl.store);
        let mut gone = RoaringTreemap::new();
        for &id in deletes {
            gone.insert(id);
            wl.live.remove(&id);
        }
        wl.store.remove_all(&gone);
        for &id in label_off {
            wl.live.remove(&id);
            wl.out.push(id);
        }
        wl.live.extend(ids.iter().copied().chain(reinserts.iter().copied()));
        ids
    }

    /// SPIKE PL: the pipeline's order with deletes and rewrites. Main (3,000 SIFT), then 12
    /// writes as two fold tasks, A (graphs 0-5) and B (6-11); B deletes, updates and re-labels ids
    /// A inserted, and re-inserts ids A deleted. B's fold publishes first (out of order), a
    /// writer's fork rebases over it, then A's. The merger takes only the ready run at the head
    /// (none while A is folding). While the merge runs, folds of 8 single-entry writes make Ps
    /// behind it with a fold task still in flight between them; the re-fold takes only ready
    /// entries in a row, never the merger's. Then merges until one graph. At every version: the
    /// newest holder of each id decides (no resurrection, the newest state kept), KNN (k = all)
    /// is the live set, and no id comes from two graphs. Planted bugs (`FALKORDB_VECTOR_FOLD_BUG`):
    /// 6 = P goes to the end of the list; 7 = the merger takes a ready run that is not at the
    /// head; 8 = the re-fold takes ready entries that are not in a row. Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline_order_with_out_of_order_folds() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(1, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let bug = fc::bug();
        let main_n = 3000u64;
        let mut wl = workload(main_n as usize, 4096, 20000);
        let check = |s: &VectorSet, wl: &Wl, what: &str| {
            let wrong = pl_state_wrong(s, &wl.live);
            assert!(
                wrong.is_empty(),
                "{what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            knn_all_is(s, &wl.store, &wl.live, what);
        };
        let fold = |run: &[Arc<VectorIndex>], wl: &Wl| -> Arc<VectorIndex> {
            let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
            p.pl.set_ready();
            Arc::new(p)
        };

        // 1. Run A: six writes over main and themselves.
        let mut a_ids: Vec<u64> = vec![];
        let mut a_deleted: Vec<u64> = vec![];
        for i in 0..6u64 {
            let older: Vec<u64> = a_ids.iter().copied().filter(|x| wl.live.contains(x)).collect();
            let dels: Vec<u64> = vec![10 * i + 1, 10 * i + 2];
            let ups: Vec<u64> = older.iter().copied().step_by(17).take(3).collect();
            let offs: Vec<u64> = vec![10 * i + 5];
            a_deleted.extend(&dels);
            let ids = pl_write(&mut wl, 60, &dels, &offs, &ups, &[]);
            a_ids.extend(ids);
            check(&wl.s, &wl, &format!("run A write {i}"));
        }
        assert_eq!(wl.s.frozen.len(), 6);
        assert!(wl.s.frozen.iter().all(|g| !g.pl.is_ready()), "graphs under F are not ready");
        assert!(wl.s.pl_claim_folds(false).is_empty(), "an open run of 6 small graphs waits");
        let runs = wl.s.pl_claim_folds(true);
        assert_eq!(runs.len(), 1);
        let run_a = runs[0].clone();
        assert_eq!(run_a.len(), 6);
        assert!(run_a.iter().all(|g| g.pl.is_claimed()));

        // 2. Run B: six writes that delete, update and re-label A's ids and re-insert A's deletes.
        let a_live: Vec<u64> = a_ids.iter().copied().filter(|x| wl.live.contains(x)).collect();
        for i in 0..6usize {
            let dels: Vec<u64> = a_live.iter().copied().skip(i * 7).take(3).collect();
            let ups: Vec<u64> = a_live.iter().copied().skip(i * 7 + 3).take(2).collect();
            let offs: Vec<u64> = a_live.iter().copied().skip(i * 7 + 5).take(1).collect();
            let re: Vec<u64> = a_deleted.iter().copied().skip(i * 2).take(1).collect();
            pl_write(&mut wl, 40, &dels, &offs, &ups, &re);
            check(&wl.s, &wl, &format!("run B write {i}"));
        }
        assert_eq!(wl.s.frozen.len(), 12);
        let runs = wl.s.pl_claim_folds(true);
        assert_eq!(runs.len(), 1, "A is claimed: B is a run of its own");
        let run_b = runs[0].clone();
        assert!(Arc::ptr_eq(&run_b[0], &wl.s.frozen[6]) && run_b.len() == 6);

        // 3. B's fold publishes first. A writer forked before it rebases over it.
        let p_b = fold(&run_b, &wl);
        let fork = wl.s.clone();
        let (published, at, ooo) = wl.s.install_pl_fold(&run_b, &p_b).expect("B's run is in the list");
        assert_eq!((at, ooo), (6, true), "B's P is in B's place, ahead of A's");
        assert_eq!(published.frozen.len(), 7);
        check(&published, &wl, "B folded before A");
        assert!(
            published.pl_merge_run().is_empty(),
            "the merger must not take B while A (the head) is folding (bug {bug})"
        );
        assert!(published.pl_head_blocked());
        wl.s = fork;
        let late = pl_write(&mut wl, 5, &[a_live[60]], &[], &[a_live[61]], &[]);
        assert!(wl.s.overtaken_by_merge(&published));
        assert!(wl.s.rebase_onto(&published, 0));
        assert_eq!(wl.s.frozen.len(), 8);
        assert!(Arc::ptr_eq(&wl.s.frozen[6], &p_b));
        assert!(wl.s.frozen[7].recs.contains(late[0] as u32));
        check(&wl.s, &wl, "a fork rebased over B's fold");

        // 4. A's fold publishes; the merger takes A and B, in order.
        let p_a = fold(&run_a, &wl);
        let (published, at, ooo) = wl.s.install_pl_fold(&run_a, &p_a).expect("A's run is in the list");
        assert_eq!((at, ooo), (0, false));
        wl.s = published;
        check(&wl.s, &wl, "A folded after B");
        let head = wl.s.pl_merge_run();
        assert_eq!(head.len(), 2, "the ready run at the head is A, B");
        assert!(Arc::ptr_eq(&head[0], &p_a) && Arc::ptr_eq(&head[1], &p_b));
        assert!(wl.s.try_begin_merge());
        assert!(VectorSet::pl_claim_all(&head));
        let input = MergeInput {
            main: Arc::clone(&wl.s.main),
            consumed: head.clone(),
            merged: wl.s.merged,
            read_frozen: Arc::clone(&wl.s.frozen),
            d4_id: 0,
        };
        let store_v = wl.store.new_version();

        // 5. While the merge runs: Ps behind it, with a fold task in flight between them.
        let mut p_count = 0;
        let mut inflight: Option<Vec<Arc<VectorIndex>>> = None;
        let mut r_ids: Vec<u64> = vec![];
        for round in 0..7 {
            let mut runs = vec![];
            for _ in 0..8 {
                let id = wl.insert();
                if round == 2 {
                    r_ids.push(id);
                }
                runs = wl.s.pl_claim_folds(false);
                if !runs.is_empty() {
                    break;
                }
            }
            assert_eq!(runs.len(), 1, "8 graphs make a fold task");
            if round == 2 {
                inflight = Some(runs[0].clone());
                continue;
            }
            if round >= 3 {
                // These writes delete and update ids the in-flight run inserted.
                let d = r_ids[round - 3];
                wl.delete(d);
                let (new_runs, ok) = (wl.s.pl_claim_folds(false), true);
                assert!(ok && new_runs.is_empty());
            }
            let p = fold(&runs[0], &wl);
            let (published, _, _) = wl.s.install_pl_fold(&runs[0], &p).expect("the run is there");
            wl.s = published;
            p_count += 1;
            check(&wl.s, &wl, &format!("P {p_count} behind the merge"));
            assert!(head.iter().all(|g| g.pl.is_claimed()), "the merger's run stays its own");
        }
        // The rest of the open run (the deletes' graphs) as one more task.
        for run in wl.s.pl_claim_folds(true) {
            let p = fold(&run, &wl);
            wl.s = wl.s.install_pl_fold(&run, &p).expect("the run is there").0;
            check(&wl.s, &wl, "the rest folded");
        }
        // The list: A, B (the merger's), P1, P2, [in flight], P3..; only the Ps after the gap
        // are a run of more than 3.
        let refold = wl.s.pl_claim_refold().expect("more than 3 ready Ps in a row");
        let inflight = inflight.unwrap();
        let first = wl.s.frozen.iter().position(|g| Arc::ptr_eq(g, &refold[0])).unwrap();
        let gap = wl.s.frozen.iter().position(|g| Arc::ptr_eq(g, &inflight[0])).unwrap();
        assert!(first > gap, "the re-fold takes only entries in a row behind the in-flight run (bug {bug})");
        assert!(refold.iter().all(|g| !head.iter().any(|h| Arc::ptr_eq(g, h))));
        let p_r = fold(&refold, &wl);
        wl.s = wl.s.install_pl_fold(&refold, &p_r).expect("the re-fold run is in a row").0;
        check(&wl.s, &wl, "after the re-fold");
        let p_i = fold(&inflight, &wl);
        wl.s = wl.s.install_pl_fold(&inflight, &p_i).expect("the in-flight run").0;
        check(&wl.s, &wl, "the in-flight run folded last");

        // 6. The merge publishes; then merges of the ready head run until one graph.
        let (main2, _) = merge(&input, &store_v, 2, 0);
        wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
        wl.s.merging_flag().store(false, SeqCst);
        check(&wl.s, &wl, "after merging A and B");
        let mut merges = 1;
        while !wl.s.frozen.is_empty() {
            for run in wl.s.pl_claim_folds(true) {
                let p = fold(&run, &wl);
                wl.s = wl.s.install_pl_fold(&run, &p).unwrap().0;
            }
            let run = wl.s.pl_merge_run();
            assert!(!run.is_empty(), "the head is ready");
            assert!(VectorSet::pl_claim_all(&run));
            let input = MergeInput {
                main: Arc::clone(&wl.s.main),
                consumed: run,
                merged: wl.s.merged,
                read_frozen: Arc::clone(&wl.s.frozen),
                d4_id: 0,
            };
            let (main2, _) = merge(&input, &wl.store, 2, 0);
            wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
            merges += 1;
            check(&wl.s, &wl, &format!("merge {merges}"));
        }

        // 7. The cap: more than 16 graphs in the list hold writes; a fold frees them.
        for _ in 0..17 {
            assert!(!wl.s.capped());
            wl.insert();
        }
        assert!(wl.s.capped(), "17 graphs in the list");
        for run in wl.s.pl_claim_folds(true) {
            let p = fold(&run, &wl);
            wl.s = wl.s.install_pl_fold(&run, &p).unwrap().0;
        }
        assert!(!wl.s.capped());
        check(&wl.s, &wl, "after the cap");
        println!("pipeline test: {merges} merges, {p_count} Ps behind the first merge, bug {bug}");
    }

    /// SPIKE PL2: push with ordered merge slots (`FALKORDB_VECTOR_PIPELINE=2`), limits scaled down
    /// (P_MAX 300, minimum merge 500, cap floor 1,500 entries; main 3,000 SIFT). Every frozen
    /// graph is a filled slot. A fold runs only while more than 4 graphs wait, over ready graphs
    /// in a row up to P_MAX entries; three folds (A, B, C) are claimed over runs whose later writes
    /// delete, update, re-label and re-insert the earlier runs' ids; C publishes first, then B,
    /// then A. The merger is blocked while A (the head) is folding, pops the head run once it
    /// holds the minimum, never below it until the quiet second, and a fold never takes its
    /// inputs. The cap holds on graphs (17) and on entries not in main, folded or not, and
    /// releases on a fold (graphs) or a merge (entries). At every version: the newest holder of
    /// each id decides, and KNN (k = all) is the live set. Planted bugs: 6 (P at the end), 7 (the
    /// merger takes a ready run not at the head), 9 (no minimum merge), 10 (the entry cap misses
    /// folded graphs), 11 (no P_MAX). Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline2_slots_min_merge_and_cap() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(2, SeqCst);
        pl::P_MAX.store(300, SeqCst);
        pl::MIN_FLOOR.store(500, SeqCst);
        pl::CAP_FLOOR.store(1500, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let bug = fc::bug();
        let mut wl = workload(3000, 4096, 20000);
        let check = |s: &VectorSet, wl: &Wl, what: &str| {
            let wrong = pl_state_wrong(s, &wl.live);
            assert!(
                wrong.is_empty(),
                "{what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            knn_all_is(s, &wl.store, &wl.live, what);
        };
        let fold = |run: &[Arc<VectorIndex>], wl: &Wl| -> Arc<VectorIndex> {
            let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
            p.pl.set_ready();
            let t = run.iter().map(|g| g.pl.t_frozen.load(SeqCst)).max().unwrap_or(0);
            p.pl.t_frozen.store(t, SeqCst);
            Arc::new(p)
        };
        let not_in_main = |s: &VectorSet| -> u64 { s.frozen.iter().map(|g| VectorSet::entries_of(g)).sum() };
        let entries = |run: &[Arc<VectorIndex>]| -> u64 { run.iter().map(|g| VectorSet::entries_of(g)).sum() };
        let merge_run = |wl: &mut Wl, run: Vec<Arc<VectorIndex>>| {
            assert!(VectorSet::pl_claim_all(&run));
            for g in &run {
                g.pl.set_by_merger();
            }
            let input = MergeInput {
                main: Arc::clone(&wl.s.main),
                consumed: run,
                merged: wl.s.merged,
                read_frozen: Arc::clone(&wl.s.frozen),
                d4_id: 0,
            };
            let (main2, _) = merge(&input, &wl.store, 2, 0);
            wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
        };

        // 1. Six writes (run A's ids): every graph is a filled slot; more than 4 wait, so a fold
        // is claimed from the head, cut at P_MAX.
        let mut a_ids: Vec<u64> = vec![];
        let mut a_deleted: Vec<u64> = vec![];
        for i in 0..6u64 {
            let older: Vec<u64> = a_ids.iter().copied().filter(|x| wl.live.contains(x)).collect();
            let dels: Vec<u64> = vec![10 * i + 1, 10 * i + 2];
            let ups: Vec<u64> = older.iter().copied().step_by(17).take(3).collect();
            a_deleted.extend(&dels);
            let ids = pl_write(&mut wl, 60, &dels, &[10 * i + 5], &ups, &[]);
            a_ids.extend(ids);
            check(&wl.s, &wl, &format!("write A{i}"));
        }
        assert_eq!(wl.s.frozen.len(), 6);
        assert!(wl.s.frozen.iter().all(|g| g.pl.is_ready()), "every frozen graph is a filled slot");
        let run_a = wl.s.pl2_claim_fold().expect("6 graphs wait: more than 4");
        assert!(Arc::ptr_eq(&run_a[0], &wl.s.frozen[0]), "the fold starts at the oldest ready graph");
        assert!(
            run_a.len() < 6 && entries(&run_a) <= 300,
            "the fold stops at P_MAX: {} graphs, {} entries (bug {bug})",
            run_a.len(),
            entries(&run_a)
        );
        assert!(wl.s.pl2_claim_fold().is_none(), "with A in flight, {} wait", wl.s.pl2_waiting());

        // 2. Six more writes (B's) on A's ids: delete, update, re-label, re-insert A's deletes.
        let a_live: Vec<u64> = a_ids.iter().copied().filter(|x| wl.live.contains(x)).collect();
        let mut b_new: Vec<u64> = vec![];
        for i in 0..6usize {
            let dels: Vec<u64> = a_live.iter().copied().skip(i * 7).take(3).collect();
            let ups: Vec<u64> = a_live.iter().copied().skip(i * 7 + 3).take(2).collect();
            let offs: Vec<u64> = a_live.iter().copied().skip(i * 7 + 5).take(1).collect();
            let re: Vec<u64> = a_deleted.iter().copied().skip(i * 2).take(1).collect();
            b_new.extend(pl_write(&mut wl, 40, &dels, &offs, &ups, &re));
            check(&wl.s, &wl, &format!("write B{i}"));
        }
        let run_b = wl.s.pl2_claim_fold().expect("more than 4 wait again");
        // C's writes delete B's new ids and re-insert the rest of A's deletes, until a third fold
        // is claimed.
        let mut run_c = None;
        for i in 0..12usize {
            let dels: Vec<u64> = b_new.iter().copied().skip(i * 5).take(2).filter(|x| wl.live.contains(x)).collect();
            let re: Vec<u64> = a_deleted.iter().copied().skip(2 * i + 1).take(1).filter(|x| !wl.live.contains(x)).collect();
            pl_write(&mut wl, 30, &dels, &[], &[], &re);
            check(&wl.s, &wl, &format!("write C{i}"));
            run_c = wl.s.pl2_claim_fold();
            if run_c.is_some() {
                break;
            }
        }
        let run_c = run_c.expect("a third fold");
        let pos = |s: &VectorSet, g: &Arc<VectorIndex>| s.frozen.iter().position(|x| Arc::ptr_eq(x, g)).unwrap();
        assert!(pos(&wl.s, &run_a[0]) < pos(&wl.s, &run_b[0]) && pos(&wl.s, &run_b[0]) < pos(&wl.s, &run_c[0]));

        // 3. C publishes first, then B: slots filled out of order. The head (A) is a reserved,
        // empty slot: the merger pops nothing.
        let p_c = fold(&run_c, &wl);
        let (s1, _, ooo) = wl.s.install_pl_fold(&run_c, &p_c).expect("C's run is there");
        assert!(ooo);
        wl.s = s1;
        check(&wl.s, &wl, "C folded first");
        assert!(wl.s.pl_merge_run().is_empty() && !wl.s.wants_merge(), "A's slot is empty: the merger waits (bug {bug})");
        assert!(wl.s.pl_head_blocked());
        let p_b = fold(&run_b, &wl);
        wl.s = wl.s.install_pl_fold(&run_b, &p_b).expect("B's run is there").0;
        check(&wl.s, &wl, "B folded second");
        assert!(wl.s.pl_merge_run().is_empty(), "still blocked by A (bug {bug})");
        let p_a = fold(&run_a, &wl);
        wl.s = wl.s.install_pl_fold(&run_a, &p_a).expect("A's run is there").0;
        check(&wl.s, &wl, "A folded last");
        assert!(Arc::ptr_eq(&wl.s.frozen[0], &p_a));

        // 4. The merger pops the head run (it holds the minimum); a fold never takes its inputs.
        let head = wl.s.pl_merge_run();
        assert!(entries(&head) >= wl.s.pl2_min_merge(), "{} >= {}", entries(&head), wl.s.pl2_min_merge());
        assert!(wl.s.wants_merge());
        assert!(wl.s.try_begin_merge());
        assert!(VectorSet::pl_claim_all(&head));
        for g in &head {
            g.pl.set_by_merger();
        }
        let input = MergeInput {
            main: Arc::clone(&wl.s.main),
            consumed: head.clone(),
            merged: wl.s.merged,
            read_frozen: Arc::clone(&wl.s.frozen),
            d4_id: 0,
        };
        let store_v = wl.store.new_version();
        for _ in 0..4 {
            wl.insert();
        }
        assert_eq!(wl.s.pl2_waiting(), 4, "the merge's inputs do not count");
        assert!(wl.s.pl2_claim_fold().is_none(), "4 wait: no fold");
        wl.insert();
        let run = wl.s.pl2_claim_fold().expect("5 wait behind the merge");
        assert!(run.iter().all(|g| !head.iter().any(|h| Arc::ptr_eq(g, h))), "never the merger's inputs");
        let p = fold(&run, &wl);
        wl.s = wl.s.install_pl_fold(&run, &p).expect("the run").0;
        check(&wl.s, &wl, "a fold behind the merge");
        let (main2, _) = merge(&input, &store_v, 2, 0);
        wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
        wl.s.merging_flag().store(false, SeqCst);
        check(&wl.s, &wl, "after the first merge");

        // 5. The minimum: the rest (one P of 5) is below it, so the merger waits, until the quiet
        // second.
        assert_eq!(wl.s.frozen.len(), 1);
        let (ok, below) = wl.s.pl2_merge_ok();
        assert!(below && !ok && !wl.s.wants_merge(), "a run of 5 is below the minimum (bug {bug})");
        let old = w4::unix_ns() - 2 * pl::QUIET_NS;
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        assert!(wl.s.pl2_idle() && wl.s.wants_merge(), "the quiet second releases it");
        let run = wl.s.pl_merge_run();
        merge_run(&mut wl, run);
        assert!(wl.s.frozen.is_empty());
        check(&wl.s, &wl, "after the quiet merge");

        // 6. The cap on graphs: 17 hold writes; a fold frees them.
        for _ in 0..17 {
            assert_eq!(wl.s.cap_reason(), 0);
            wl.insert();
        }
        assert_eq!(wl.s.cap_reason(), 1, "17 graphs");
        while let Some(run) = wl.s.pl2_claim_fold() {
            let p = fold(&run, &wl);
            wl.s = wl.s.install_pl_fold(&run, &p).expect("the run").0;
            if !wl.s.capped() {
                break;
            }
        }
        assert!(!wl.s.capped(), "a fold frees the graph bound");
        check(&wl.s, &wl, "after the graph cap");

        // 7. The cap on entries not in main: folded graphs count until a merge takes them.
        let cap = wl.s.pl2_cap_vecs();
        while not_in_main(&wl.s) <= cap {
            pl_write(&mut wl, 150, &[], &[], &[], &[]);
            while let Some(run) = wl.s.pl2_claim_fold() {
                let p = fold(&run, &wl);
                wl.s = wl.s.install_pl_fold(&run, &p).expect("the run").0;
            }
        }
        assert!(wl.s.frozen.len() <= 16);
        assert!(
            wl.s.cap_reason() & 2 != 0,
            "{} entries not in main, folded included, pass {cap} (bug {bug})",
            not_in_main(&wl.s)
        );
        check(&wl.s, &wl, "at the entry cap");
        while !wl.s.frozen.is_empty() {
            let run = wl.s.pl_merge_run();
            assert!(!run.is_empty());
            merge_run(&mut wl, run);
        }
        assert!(!wl.s.capped(), "a merge frees the entry bound");
        check(&wl.s, &wl, "after the entry cap");
        println!("pipeline2 test: main {} live, bug {bug}", wl.s.main.live());
        pl::P_MAX.store(50_000, SeqCst);
        pl::MIN_FLOOR.store(4096, SeqCst);
        pl::CAP_FLOOR.store(65_536, SeqCst);
    }

    /// SPIKE PL3: a merge always takes exactly one graph (`FALKORDB_VECTOR_PIPELINE=3`), limits
    /// scaled down (main 3,000 SIFT). Part 1 (minimum 200, P_MAX 300), Dvir's case: main | F1 F2
    /// F3 F4; folder 1 takes F1 F2, folder 2 takes F3 F4, whose writes delete, rewrite, re-label
    /// and re-insert ids of F1, F2 and main; folder 2 publishes P2 first: no merge starts while
    /// slot 1 is empty; then P1 is merged, alone, then P2, each exactly once. Part 2 (minimum 500,
    /// P_MAX 800): a head below the minimum is folded with the filled slots behind it, stopping
    /// at the graph that reaches the minimum, and merged as one graph. Part 3: the quiet second
    /// folds a head run of two first, then merges the one graph; a head of one graph is merged as
    /// it is. At every version: the newest holder of each id decides, KNN (k = all) is the live
    /// set, and no node comes from two graphs. Planted bugs: 12 (the merger takes the first ready
    /// graph anywhere: P2 while slot 1 is empty), 13 (the merger takes the whole head run, PL2's
    /// rule), 14 (the head fold does not stop at the minimum). Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline3_one_graph_merge() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(3, SeqCst);
        pl::P_MAX.store(300, SeqCst);
        pl::MIN_FLOOR.store(200, SeqCst);
        pl::CAP_FLOOR.store(1500, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let bug = fc::bug();
        let mut wl = workload(3000, 4096, 20000);
        let check = |s: &VectorSet, wl: &Wl, what: &str| {
            let wrong = pl_state_wrong(s, &wl.live);
            assert!(
                wrong.is_empty(),
                "{what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            knn_all_is(s, &wl.store, &wl.live, what);
        };
        let fold = |run: &[Arc<VectorIndex>], wl: &Wl| -> Arc<VectorIndex> {
            let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
            p.pl.set_ready();
            let t = run.iter().map(|g| g.pl.t_frozen.load(SeqCst)).max().unwrap_or(0);
            p.pl.t_frozen.store(t, SeqCst);
            Arc::new(p)
        };
        let entries = |run: &[Arc<VectorIndex>]| -> u64 { run.iter().map(|g| VectorSet::entries_of(g)).sum() };
        let merge_run = |wl: &mut Wl, run: Vec<Arc<VectorIndex>>| {
            assert!(VectorSet::pl_claim_all(&run));
            for g in &run {
                g.pl.set_by_merger();
            }
            let input = MergeInput {
                main: Arc::clone(&wl.s.main),
                consumed: run,
                merged: wl.s.merged,
                read_frozen: Arc::clone(&wl.s.frozen),
                d4_id: 0,
            };
            let (main2, _) = merge(&input, &wl.store, 2, 0);
            wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
        };
        let live_in = |wl: &Wl, ids: &[u64]| -> Vec<u64> { ids.iter().copied().filter(|x| wl.live.contains(x)).collect() };
        let main_ids: Vec<u64> = wl.live.iter().copied().take(200).collect();

        // Part 1. Four writes, each deleting, rewriting, re-labelling and re-inserting ids of the
        // ones before it (and of main).
        let f1_dels = vec![main_ids[0], main_ids[1]];
        let f1 = pl_write(&mut wl, 100, &f1_dels, &[], &main_ids[2..5], &[]);
        check(&wl.s, &wl, "write F1");
        let f1_live = live_in(&wl, &f1);
        let f2_dels: Vec<u64> = f1_live[0..3].to_vec();
        let f2 = pl_write(&mut wl, 100, &f2_dels, &f1_live[3..4], &f1_live[4..6], &f1_dels[..1]);
        check(&wl.s, &wl, "write F2");
        let f2_live = live_in(&wl, &f2);
        let f3_dels = vec![f2_live[0], f2_live[1], f1_live[10]];
        let f3_ups = vec![f1_live[4], f1_live[5], f2_live[2], f2_live[3]];
        let f3 = pl_write(&mut wl, 100, &f3_dels, &[], &f3_ups, &f2_dels[..1]);
        check(&wl.s, &wl, "write F3");
        let f3_live = live_in(&wl, &f3);
        let f4_dels = vec![f3_live[0], f3_live[1], main_ids[6]];
        let f4_ups = vec![f2_live[2], f3_live[2], f3_live[3], f1_live[4]];
        pl_write(&mut wl, 100, &f4_dels, &[], &f4_ups, &f3_dels[..1]);
        check(&wl.s, &wl, "write F4");
        assert_eq!(wl.s.frozen.len(), 4);
        // Two folders: folder 1 takes F1 F2, folder 2 takes F3 F4.
        let run1 = wl.s.frozen[0..2].to_vec();
        let run2 = wl.s.frozen[2..4].to_vec();
        assert!(VectorSet::pl_claim_all(&run1) && VectorSet::pl_claim_all(&run2));
        assert!(entries(&run1) >= wl.s.pl2_min_merge() && entries(&run1) <= 300, "P1 will hold the minimum: {}", entries(&run1));
        assert!(wl.s.pl_merge_run().is_empty() && !wl.s.wants_merge(), "both slots are folds': no merge");
        assert!(wl.s.pl3_claim_head_fold().is_none());
        // Folder 2 publishes first.
        let p2 = fold(&run2, &wl);
        let (s1, at, ooo) = wl.s.install_pl_fold(&run2, &p2).expect("run 2 is there");
        assert!(ooo && at == 2, "P2 is out of order, in run 2's place: at {at}, ooo {ooo}");
        wl.s = s1;
        check(&wl.s, &wl, "P2 published first");
        assert!(
            wl.s.pl_merge_run().is_empty() && !wl.s.wants_merge() && wl.s.merge_input().is_none(),
            "slot 1 is empty: no merge starts, P2 waits in its slot (bug {bug})"
        );
        assert!(wl.s.pl3_head_folding() && wl.s.pl3_claim_head_fold().is_none());
        let p1 = fold(&run1, &wl);
        let (s1, at, ooo) = wl.s.install_pl_fold(&run1, &p1).expect("run 1 is there");
        assert!(!ooo && at == 0);
        wl.s = s1;
        check(&wl.s, &wl, "P1 published");
        assert!(Arc::ptr_eq(&wl.s.frozen[0], &p1) && Arc::ptr_eq(&wl.s.frozen[1], &p2));
        // The merger: one graph per merge, in order, each exactly once.
        let mut merged: Vec<Arc<VectorIndex>> = vec![];
        while !wl.s.frozen.is_empty() {
            assert!(wl.s.wants_merge(), "a head at the minimum is merged");
            let run = wl.s.pl_merge_run();
            assert_eq!(run.len(), 1, "the merge takes exactly one graph (bug {bug})");
            assert!(Arc::ptr_eq(&run[0], &wl.s.frozen[0]), "the head");
            assert!(!merged.iter().any(|m| Arc::ptr_eq(m, &run[0])), "merged once");
            merged.push(Arc::clone(&run[0]));
            merge_run(&mut wl, run);
            check(&wl.s, &wl, &format!("after merge {}", merged.len()));
        }
        assert!(merged.len() == 2 && Arc::ptr_eq(&merged[0], &p1) && Arc::ptr_eq(&merged[1], &p2), "P1, then P2");

        // Part 2. A head below the minimum is folded with the filled slots behind it, up to the
        // graph that reaches the minimum, then merged as one graph.
        pl::MIN_FLOOR.store(500, SeqCst);
        pl::P_MAX.store(800, SeqCst);
        let in_main: Vec<u64> = live_in(&wl, &f3).into_iter().chain(live_in(&wl, &f2)).collect();
        let mut k = 0;
        for i in 0..6usize {
            let dels = vec![in_main[k]];
            let ups = vec![in_main[k + 1]];
            k += 2;
            pl_write(&mut wl, 100, &dels, &[], &ups, &[]);
            check(&wl.s, &wl, &format!("write F{}", 5 + i));
            assert!(!wl.s.wants_merge(), "a head of {} is below the minimum", VectorSet::entries_of(&wl.s.frozen[0]));
        }
        let run = wl.s.pl3_claim_head_fold().expect("the head run reaches the minimum");
        assert!(Arc::ptr_eq(&run[0], &wl.s.frozen[0]), "the fold starts at the head");
        let min = wl.s.pl2_min_merge();
        assert!(
            entries(&run) >= min && entries(&run[..run.len() - 1]) < min && run.len() < 6,
            "the head fold stops at the minimum: {} graphs, {} entries (bug {bug})",
            run.len(),
            entries(&run)
        );
        assert!(wl.s.pl3_head_folding() && !wl.s.wants_merge(), "the merger waits for the head fold");
        let p = fold(&run, &wl);
        let (s1, at, _) = wl.s.install_pl_fold(&run, &p).expect("the head run is there");
        assert_eq!(at, 0);
        wl.s = s1;
        check(&wl.s, &wl, "head fold published");
        assert!(wl.s.wants_merge());
        let run = wl.s.pl_merge_run();
        assert!(run.len() == 1 && Arc::ptr_eq(&run[0], &p), "the merge takes the head fold's P alone (bug {bug})");
        merge_run(&mut wl, run);
        check(&wl.s, &wl, "head P merged");
        assert_eq!(wl.s.frozen.len(), 1);
        assert!(!wl.s.wants_merge(), "the rest is below the minimum");

        // Part 3. The quiet second: a head run of two is folded first, then the one graph merged;
        // a head of one graph is merged as it is.
        pl_write(&mut wl, 100, &[in_main[k]], &[], &[], &[]);
        check(&wl.s, &wl, "write F11");
        assert!(!wl.s.wants_merge() && wl.s.pl3_claim_head_fold().is_none(), "below the minimum, not quiet");
        let old = w4::unix_ns() - 2 * pl::QUIET_NS;
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        assert!(wl.s.pl2_idle());
        assert!(!wl.s.wants_merge(), "a quiet head run of 2 is folded first, not merged (bug {bug})");
        let run = wl.s.pl3_claim_head_fold().expect("the quiet second folds the head run");
        assert_eq!(run.len(), 2);
        let p = fold(&run, &wl);
        wl.s = wl.s.install_pl_fold(&run, &p).expect("the head run").0;
        check(&wl.s, &wl, "quiet head fold");
        assert!(wl.s.wants_merge(), "the quiet second releases a head of one graph");
        let run = wl.s.pl_merge_run();
        assert_eq!(run.len(), 1);
        merge_run(&mut wl, run);
        assert!(wl.s.frozen.is_empty());
        check(&wl.s, &wl, "quiet merge");
        pl_write(&mut wl, 50, &[], &[], &[], &[]);
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        assert!(wl.s.pl3_claim_head_fold().is_none() && wl.s.wants_merge(), "one quiet graph is merged as it is");
        let run = wl.s.pl_merge_run();
        merge_run(&mut wl, run);
        assert!(wl.s.frozen.is_empty());
        check(&wl.s, &wl, "one graph");
        println!("pipeline3 test: main {} live, bug {bug}", wl.s.main.live());
        pl::P_MAX.store(50_000, SeqCst);
        pl::MIN_FLOOR.store(4096, SeqCst);
        pl::CAP_FLOOR.store(65_536, SeqCst);
    }

    /// SPIKE PL4: the continuous fold into an open P, sealed for the merger
    /// (`FALKORDB_VECTOR_PIPELINE=4`), limits scaled down (main 3,000 SIFT; minimum 200, P_MAX
    /// 300). Part 1: writes of 60 that delete, rewrite and re-insert ids of the write before and
    /// of main; each fold step takes the open P and every graph behind it, one step at a time (a
    /// write while a step is in flight starts none); the open P grows across steps and is sealed
    /// at the first step that reaches the minimum; the merger never takes the open P. Part 2:
    /// deletes and rewrites of records in a sealed P, while it waits and while it is merged,
    /// folded into the next P; then everything sealed (the quiet second) and merged. Part 3
    /// (minimum above P_MAX): seals at P_MAX, no sealed P past it. Part 4: the quiet second seals a
    /// lone open P. At every version: the newest holder of each id decides, KNN (k = all) is the
    /// live set, and no node comes from two graphs. Planted bugs: 15 (the merger takes the open
    /// P), 16 (a fold step starts at a sealed slot), 17 (a fold drops a tombstone whose record is
    /// in an older graph). Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline4_continuous_fold_and_seal() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(4, SeqCst);
        pl::P_MAX.store(300, SeqCst);
        pl::MIN_FLOOR.store(200, SeqCst);
        pl::CAP_FLOOR.store(1500, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let bug = fc::bug();
        let seals = |i: usize| pl::C[i].load(SeqCst);
        let (s_min0, s_pmax0, s_idle0) = (seals(pl::SEAL_MIN), seals(pl::SEAL_PMAX), seals(pl::SEAL_IDLE));
        let mut wl = workload(3000, 4096, 20000);
        let check = |s: &VectorSet, wl: &Wl, what: &str| {
            let wrong = pl_state_wrong(s, &wl.live);
            assert!(
                wrong.is_empty(),
                "{what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            knn_all_is(s, &wl.store, &wl.live, what);
            assert!(
                s.pl_merge_run().iter().all(|g| g.pl.is_ready()),
                "{what}: the merger never takes the open P (bug {bug})"
            );
        };
        // A fold step as the folder runs it: P from the run, sealed if full, in the run's place.
        let step = |wl: &mut Wl, run: &[Arc<VectorIndex>]| -> Arc<VectorIndex> {
            assert!(
                run.iter().all(|g| !g.pl.is_ready()),
                "a sealed P never changes again: a fold step took a sealed slot (bug {bug})"
            );
            let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
            wl.s.pl4_seal_if_full(&p, false);
            let t = run.iter().map(|g| g.pl.t_frozen.load(SeqCst)).max().unwrap_or(0);
            p.pl.t_frozen.store(t, SeqCst);
            let p = Arc::new(p);
            wl.s = wl.s.install_pl_fold(run, &p).expect("the run is there").0;
            p
        };
        let begin_merge = |wl: &Wl| -> MergeInput {
            assert!(wl.s.wants_merge(), "a sealed head is merged");
            let run = wl.s.pl_merge_run();
            assert!(run.len() == 1 && Arc::ptr_eq(&run[0], &wl.s.frozen[0]) && run[0].pl.is_ready());
            assert!(VectorSet::pl_claim_all(&run));
            run[0].pl.set_by_merger();
            MergeInput {
                main: Arc::clone(&wl.s.main),
                consumed: run,
                merged: wl.s.merged,
                read_frozen: Arc::clone(&wl.s.frozen),
                d4_id: 0,
            }
        };
        let finish_merge = |wl: &mut Wl, input: &MergeInput| {
            let (main2, _) = merge(input, &wl.store, 2, 0);
            wl.s = wl.s.install_merge(input, Arc::new(main2), 0).expect("the merge fits");
        };
        let main_ids: Vec<u64> = wl.live.iter().copied().take(400).collect();
        let mut k = 0usize;
        let mut deleted: Vec<u64> = vec![];
        // A write of `n` that deletes and rewrites an id of `prev` and of main, and re-inserts an
        // id deleted two writes ago.
        let mut churn = |wl: &mut Wl, prev: &[u64], n: usize| -> Vec<u64> {
            let lp: Vec<u64> = prev.iter().copied().filter(|x| wl.live.contains(x)).collect();
            let dels: Vec<u64> = lp.iter().take(1).copied().chain([main_ids[k]]).collect();
            let ups: Vec<u64> = lp.iter().skip(1).take(1).copied().chain([main_ids[k + 1]]).collect();
            k += 2;
            let re: Vec<u64> = if deleted.len() >= 4 { vec![deleted[deleted.len() - 4]] } else { vec![] };
            deleted.retain(|x| !re.contains(x));
            deleted.extend(dels.iter().copied());
            pl_write(wl, n, &dels, &[], &ups, &re)
        };

        // Part 1. The open P grows across steps and is sealed at the minimum.
        let mut prev = churn(&mut wl, &[], 60);
        check(&wl.s, &wl, "write 1");
        assert!(wl.s.pl4_claim_fold().is_none(), "one graph, below the minimum, not quiet: no step");
        assert!(!wl.s.wants_merge(), "the merger never takes the open P (bug {bug})");
        let mut steps = 0;
        let mut sealed = None;
        for w in 2..14 {
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("write {w}"));
            let open = wl.s.pl4_open().expect("an open P");
            let run = wl.s.pl4_claim_fold().expect("the open P and the graph behind it");
            assert!(Arc::ptr_eq(&run[0], &wl.s.frozen[open]), "the step starts at the open P");
            // A write while the step is in flight starts no second step.
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("write {w}b, a step in flight"));
            assert!(wl.s.pl4_claim_fold().is_none(), "one fold step at a time");
            let p = step(&mut wl, &run);
            steps += 1;
            check(&wl.s, &wl, &format!("step {steps}"));
            if p.pl.is_ready() {
                sealed = Some(p);
                break;
            }
            assert!(!wl.s.wants_merge(), "the merger never takes the open P (bug {bug})");
        }
        let ps = sealed.expect("the open P was sealed");
        let e = VectorSet::entries_of(&ps);
        assert!(steps >= 2, "the open P grew across steps before its seal: {steps}");
        assert!((200..=300).contains(&e), "sealed at the minimum: {e} entries");
        assert!(Arc::ptr_eq(&wl.s.frozen[0], &ps) && wl.s.pl4_open() == Some(1), "the sealed P is the head slot; the write behind it is the open P");
        assert!(seals(pl::SEAL_MIN) > s_min0);

        // Part 2. Deletes and rewrites of records in the sealed P: while it waits, and while it
        // is merged.
        let in_ps = |wl: &Wl| -> Vec<u64> {
            ps.recs.ids().map(u64::from).filter(|&x| wl.live.contains(&x) && ps.contains(x) && !wl.s.frozen[1..].iter().any(|g| g.recs.contains(x as u32) || g.dead.contains(x as u32))).collect()
        };
        let ids = in_ps(&wl);
        assert!(ids.len() >= 8, "records of the sealed P to delete and rewrite");
        pl_write(&mut wl, 60, &ids[0..2], &ids[2..3], &ids[3..5], &[]);
        check(&wl.s, &wl, "deletes and rewrites of the waiting sealed P");
        let run = wl.s.pl4_claim_fold().expect("a step behind the sealed P");
        step(&mut wl, &run);
        check(&wl.s, &wl, "folded behind the waiting sealed P");
        assert!(Arc::ptr_eq(&wl.s.frozen[0], &ps), "the sealed P is unchanged");
        let input = begin_merge(&wl);
        let ids = in_ps(&wl);
        assert!(ids.len() >= 4);
        pl_write(&mut wl, 60, &ids[0..2], &[], &ids[2..4], &[]);
        check(&wl.s, &wl, "deletes and rewrites of the sealed P being merged");
        if let Some(run) = wl.s.pl4_claim_fold() {
            step(&mut wl, &run);
            check(&wl.s, &wl, "folded behind the merge");
        }
        finish_merge(&mut wl, &input);
        check(&wl.s, &wl, "the sealed P merged");
        // Everything sealed by the quiet second and merged, one slot at a time.
        let old = w4::unix_ns() - 2 * pl::QUIET_NS;
        let mut rounds = 0;
        while !wl.s.frozen.is_empty() {
            rounds += 1;
            assert!(rounds < 20);
            for g in wl.s.frozen.iter() {
                g.pl.t_frozen.store(old, SeqCst);
            }
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, "a last step");
                continue;
            }
            if wl.s.wants_merge() {
                let input = begin_merge(&wl);
                finish_merge(&mut wl, &input);
                check(&wl.s, &wl, "a last merge");
            }
        }
        assert!(seals(pl::SEAL_IDLE) > s_idle0, "the quiet second sealed the last P");

        // Part 3. The minimum above P_MAX: P is sealed at P_MAX, never past it.
        pl::MIN_FLOOR.store(10_000, SeqCst);
        let mut prev = churn(&mut wl, &[], 100);
        for w in 0..8 {
            prev = churn(&mut wl, &prev, 100);
            check(&wl.s, &wl, &format!("P_MAX write {w}"));
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, &format!("P_MAX step {w}"));
            }
            for g in wl.s.frozen.iter().filter(|g| g.pl.is_ready()) {
                assert!(VectorSet::entries_of(g) <= 300, "no sealed P past P_MAX: {}", VectorSet::entries_of(g));
            }
        }
        assert!(seals(pl::SEAL_PMAX) > s_pmax0, "sealed at P_MAX");
        pl::MIN_FLOOR.store(200, SeqCst);
        while !wl.s.frozen.is_empty() {
            for g in wl.s.frozen.iter() {
                g.pl.t_frozen.store(old, SeqCst);
            }
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, "P_MAX: a last step");
            } else if wl.s.wants_merge() {
                let input = begin_merge(&wl);
                finish_merge(&mut wl, &input);
                check(&wl.s, &wl, "P_MAX: a last merge");
            }
        }

        // Part 4. The quiet second seals a lone open P.
        pl_write(&mut wl, 50, &[], &[], &[], &[]);
        assert!(wl.s.pl4_claim_fold().is_none() && !wl.s.wants_merge(), "a lone open P, not quiet");
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        let idle0 = seals(pl::SEAL_IDLE);
        assert!(wl.s.pl4_claim_fold().is_none() && wl.s.frozen[0].pl.is_ready() && seals(pl::SEAL_IDLE) == idle0 + 1, "the quiet second seals it");
        // Two writes behind the small sealed P: the step takes them, never the sealed P.
        let small = Arc::clone(&wl.s.frozen[0]);
        let prev = churn(&mut wl, &[], 40);
        churn(&mut wl, &prev, 40);
        check(&wl.s, &wl, "two writes behind a small sealed P");
        let run = wl.s.pl4_claim_fold().expect("a step of the two writes");
        step(&mut wl, &run);
        check(&wl.s, &wl, "the step behind the small sealed P");
        assert!(Arc::ptr_eq(&wl.s.frozen[0], &small), "the small sealed P is unchanged");
        let input = begin_merge(&wl);
        finish_merge(&mut wl, &input);
        check(&wl.s, &wl, "the small sealed P merged");
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        assert!(wl.s.pl4_claim_fold().is_none() && wl.s.wants_merge(), "the quiet second seals the last P");
        let input = begin_merge(&wl);
        finish_merge(&mut wl, &input);
        assert!(wl.s.frozen.is_empty());
        check(&wl.s, &wl, "one graph");
        println!("pipeline4 test: main {} live, {steps} steps to the first seal, bug {bug}", wl.s.main.live());
        pl::P_MAX.store(50_000, SeqCst);
        pl::MIN_FLOOR.store(4096, SeqCst);
        pl::CAP_FLOOR.store(65_536, SeqCst);
    }

    /// SPIKE PL5: the open P sealed on the merger's request (`FALKORDB_VECTOR_PIPELINE=5`), limits
    /// scaled down (main 3,000 SIFT; minimum 200, P_MAX 600). Part 1: the merger free, the first
    /// step to reach the minimum seals at its publish. Part 2: the merger busy, P grows past the
    /// minimum and stays open; records of the P being merged are deleted and rewritten; then a
    /// step claims the open P, the merge finishes, and the merger's request seals nothing while
    /// the step is in flight; the step's publish seals it. Part 3: the merger busy again, the open
    /// P past the minimum with no step in flight and a write of deletes and rewrites of its records
    /// behind it; the merge finishes and the request seals it at once (`SEAL_ASK`). Part 4: the
    /// merger busy, P sealed only at the `P_MAX` backstop; when the merge finishes the merger takes
    /// that P, and the open P behind it stays open (one sealed P per request). Part 5: the quiet
    /// second seals the rest; everything merged. At every version: the newest holder of each id
    /// decides, KNN (k = all) is the live set, each entity once, and the merger takes only sealed
    /// graphs. Planted bugs: 18 (the request seals the open P while a step owns it), 19 (PL4's
    /// rule: the minimum seals while the merger is busy); 15 and 17 as in PL4. Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline5_seal_on_merger_request() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(5, SeqCst);
        pl::P_MAX.store(600, SeqCst);
        pl::MIN_FLOOR.store(200, SeqCst);
        pl::CAP_FLOOR.store(3000, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let bug = fc::bug();
        let seals = |i: usize| pl::C[i].load(SeqCst);
        let (s_min0, s_pmax0, s_idle0, s_ask0) =
            (seals(pl::SEAL_MIN), seals(pl::SEAL_PMAX), seals(pl::SEAL_IDLE), seals(pl::SEAL_ASK));
        let mut wl = workload(3000, 4096, 20000);
        let check = |s: &VectorSet, wl: &Wl, what: &str| {
            let wrong = pl_state_wrong(s, &wl.live);
            assert!(
                wrong.is_empty(),
                "{what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            knn_all_is(s, &wl.store, &wl.live, what);
            assert!(
                s.pl_merge_run().iter().all(|g| g.pl.is_ready()),
                "{what}: the merger never takes the open P (bug {bug})"
            );
        };
        let step = |wl: &mut Wl, run: &[Arc<VectorIndex>]| -> Arc<VectorIndex> {
            assert!(
                run.iter().all(|g| !g.pl.is_ready()),
                "a sealed P never changes again: a fold step took a sealed slot (bug {bug})"
            );
            let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
            wl.s.pl4_seal_if_full(&p, false);
            let t = run.iter().map(|g| g.pl.t_frozen.load(SeqCst)).max().unwrap_or(0);
            p.pl.t_frozen.store(t, SeqCst);
            let p = Arc::new(p);
            wl.s = wl.s.install_pl_fold(run, &p).expect("the run is there").0;
            p
        };
        // The merger: takes the sealed head alone and sets the merge flag; the finish clears it.
        let begin_merge = |wl: &Wl| -> MergeInput {
            assert!(wl.s.wants_merge(), "a sealed head is merged");
            let run = wl.s.pl_merge_run();
            assert!(run.len() == 1 && Arc::ptr_eq(&run[0], &wl.s.frozen[0]) && run[0].pl.is_ready());
            assert!(VectorSet::pl_claim_all(&run));
            run[0].pl.set_by_merger();
            assert!(wl.s.try_begin_merge());
            MergeInput {
                main: Arc::clone(&wl.s.main),
                consumed: run,
                merged: wl.s.merged,
                read_frozen: Arc::clone(&wl.s.frozen),
                d4_id: 0,
            }
        };
        let finish_merge = |wl: &mut Wl, input: &MergeInput| {
            let (main2, _) = merge(input, &wl.store, 2, 0);
            wl.s = wl.s.install_merge(input, Arc::new(main2), 0).expect("the merge fits");
            wl.s.merging_flag().store(false, SeqCst);
        };
        let open_entries = |wl: &Wl| wl.s.pl4_open().map_or(0, |i| VectorSet::entries_of(&wl.s.frozen[i]));
        // While the merger is busy, no sealed slot below the backstop appears.
        let busy_ok = |wl: &Wl, what: &str| {
            for g in wl.s.frozen.iter().filter(|g| g.pl.is_ready() && !g.pl.is_by_merger()) {
                let e = VectorSet::entries_of(g);
                assert!(
                    e > 600 - 130,
                    "{what}: while the merger is busy the open P keeps growing past the minimum; a P was sealed at {e} entries (bug {bug})"
                );
            }
        };
        let main_ids: Vec<u64> = wl.live.iter().copied().take(400).collect();
        let mut k = 0usize;
        let mut deleted: Vec<u64> = vec![];
        let mut churn = |wl: &mut Wl, prev: &[u64], n: usize| -> Vec<u64> {
            let lp: Vec<u64> = prev.iter().copied().filter(|x| wl.live.contains(x)).collect();
            let dels: Vec<u64> = lp.iter().take(1).copied().chain([main_ids[k]]).collect();
            let ups: Vec<u64> = lp.iter().skip(1).take(1).copied().chain([main_ids[k + 1]]).collect();
            k += 2;
            let re: Vec<u64> = if deleted.len() >= 4 { vec![deleted[deleted.len() - 4]] } else { vec![] };
            deleted.retain(|x| !re.contains(x));
            deleted.extend(dels.iter().copied());
            pl_write(wl, n, &dels, &[], &ups, &re)
        };
        // Records of `g` that no newer graph holds or deletes, still live.
        let only_in = |wl: &Wl, g: &Arc<VectorIndex>| -> Vec<u64> {
            let at = wl.s.frozen.iter().position(|h| Arc::ptr_eq(h, g)).expect("g is listed");
            g.recs
                .ids()
                .map(u64::from)
                .filter(|&x| {
                    wl.live.contains(&x)
                        && g.contains(x)
                        && !wl.s.frozen[at + 1..].iter().any(|h| h.recs.contains(x as u32) || h.dead.contains(x as u32))
                })
                .collect()
        };

        // Part 1. The merger free: the first step to reach the minimum seals at its publish.
        let mut prev = churn(&mut wl, &[], 60);
        check(&wl.s, &wl, "write 1");
        let mut ps = None;
        for w in 2..14 {
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("write {w}"));
            let Some(run) = wl.s.pl4_claim_fold() else { continue };
            let p = step(&mut wl, &run);
            check(&wl.s, &wl, &format!("part 1 step at write {w}"));
            if p.pl.is_ready() {
                ps = Some(p);
                break;
            }
            assert!(!wl.s.wants_merge(), "the merger never takes the open P (bug {bug})");
        }
        let ps = ps.expect("the merger free: the open P sealed at the minimum");
        assert!((200..600).contains(&VectorSet::entries_of(&ps)), "sealed at the minimum");
        assert!(seals(pl::SEAL_MIN) > s_min0);

        // Part 2. The merger busy: P grows past the minimum and stays open; then the request
        // while a step owns the open P.
        let input = begin_merge(&wl);
        let ids = only_in(&wl, &ps);
        assert!(ids.len() >= 6, "records of the P being merged to delete and rewrite");
        prev = pl_write(&mut wl, 60, &ids[0..2], &ids[2..3], &ids[3..5], &[]);
        check(&wl.s, &wl, "deletes and rewrites of the P being merged");
        let mut grew = false;
        for w in 0..12 {
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, &format!("part 2 step {w}"));
                busy_ok(&wl, &format!("part 2 step {w}"));
            }
            if open_entries(&wl) >= 260 {
                grew = true;
                break;
            }
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("part 2 write {w}"));
        }
        assert!(grew, "the merger busy: the open P grew past the minimum, still open (bug {bug})");
        prev = churn(&mut wl, &prev, 60);
        let run = wl.s.pl4_claim_fold().expect("a step on the open P");
        let open_p = Arc::clone(&run[0]);
        assert!(VectorSet::entries_of(&open_p) >= 200 && !open_p.pl.is_ready());
        finish_merge(&mut wl, &input);
        check(&wl.s, &wl, "part 2: the merge finished, a step in flight");
        // The merger's request (the merge starter: the claim, then the merger).
        assert!(wl.s.pl4_claim_fold().is_none(), "one fold step at a time");
        assert!(
            !open_p.pl.is_ready(),
            "the merger's request never seals the open P while a fold step owns it (bug {bug})"
        );
        assert_eq!(wl.s.pl5_hold(), Some(true), "the free merger waits for the step");
        assert!(!wl.s.wants_merge(), "nothing sealed yet");
        let p = step(&mut wl, &run);
        check(&wl.s, &wl, "part 2: the step published");
        assert!(p.pl.is_ready(), "the step's publish seals it for the free merger");

        // Part 3. The request seals at once when no step is in flight; deletes and rewrites of the
        // open P's records behind it.
        let input = begin_merge(&wl);
        assert!(Arc::ptr_eq(&input.consumed[0], &p));
        for w in 0..12 {
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("part 3 write {w}"));
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, &format!("part 3 step {w}"));
                busy_ok(&wl, &format!("part 3 step {w}"));
            }
            if open_entries(&wl) >= 200 && wl.s.frozen.len() == 2 {
                break;
            }
        }
        let oi = wl.s.pl4_open().expect("an open P");
        let open_p = Arc::clone(&wl.s.frozen[oi]);
        assert!(VectorSet::entries_of(&open_p) >= 200 && oi + 1 == wl.s.frozen.len(), "the open P past the minimum, nothing behind it");
        let ids = only_in(&wl, &open_p);
        assert!(ids.len() >= 6);
        prev = pl_write(&mut wl, 30, &ids[0..2], &ids[2..3], &ids[3..5], &[]);
        check(&wl.s, &wl, "deletes and rewrites of the open P's records behind it");
        finish_merge(&mut wl, &input);
        let ask0 = seals(pl::SEAL_ASK);
        let run = wl.s.pl4_claim_fold();
        assert!(open_p.pl.is_ready() && seals(pl::SEAL_ASK) == ask0 + 1, "the request seals the open P at once");
        assert!(run.is_none(), "the write behind it alone: no step");
        check(&wl.s, &wl, "part 3: sealed on request");
        let input = begin_merge(&wl);
        assert!(Arc::ptr_eq(&input.consumed[0], &open_p));
        check(&wl.s, &wl, "part 3: merging the requested P, the deletes behind it");

        // Part 4. The merger busy: the backstop at P_MAX; one sealed P per request.
        let mut pmax = None;
        for w in 0..30 {
            prev = churn(&mut wl, &prev, 60);
            check(&wl.s, &wl, &format!("part 4 write {w}"));
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, &format!("part 4 step {w}"));
            }
            busy_ok(&wl, &format!("part 4 write {w}"));
            if let Some(g) = wl.s.frozen.iter().find(|g| g.pl.is_ready() && !g.pl.is_by_merger()) {
                pmax = Some(Arc::clone(g));
                break;
            }
        }
        let pmax = pmax.expect("sealed at the backstop while the merger is busy");
        assert!(VectorSet::entries_of(&pmax) <= 600 && seals(pl::SEAL_PMAX) > s_pmax0);
        for _ in 0..4 {
            prev = churn(&mut wl, &prev, 60);
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
            }
        }
        check(&wl.s, &wl, "part 4: the open P behind the backstop P");
        assert!(open_entries(&wl) >= 200, "the open P behind it holds the minimum");
        finish_merge(&mut wl, &input);
        if let Some(run) = wl.s.pl4_claim_fold() {
            step(&mut wl, &run);
        }
        let input = begin_merge(&wl);
        assert!(Arc::ptr_eq(&input.consumed[0], &pmax), "the merger takes the backstop P first");
        assert!(
            wl.s.frozen.iter().all(|g| g.pl.is_by_merger() || !g.pl.is_ready()),
            "one sealed P per request: the open P behind the backstop P stays open"
        );
        check(&wl.s, &wl, "part 4: the backstop P merging");
        finish_merge(&mut wl, &input);

        // Part 5. The quiet second seals the rest; everything merged, one slot at a time.
        let old = w4::unix_ns() - 2 * pl::QUIET_NS;
        let mut rounds = 0;
        while !wl.s.frozen.is_empty() {
            rounds += 1;
            assert!(rounds < 40);
            for g in wl.s.frozen.iter() {
                g.pl.t_frozen.store(old, SeqCst);
            }
            if let Some(run) = wl.s.pl4_claim_fold() {
                step(&mut wl, &run);
                check(&wl.s, &wl, "a last step");
                continue;
            }
            if wl.s.wants_merge() {
                let input = begin_merge(&wl);
                finish_merge(&mut wl, &input);
                check(&wl.s, &wl, "a last merge");
            }
        }
        check(&wl.s, &wl, "one graph");
        // Part 6. The quiet second seals a lone open P below the minimum, the merger free.
        prev = churn(&mut wl, &prev, 50);
        check(&wl.s, &wl, "a lone small write");
        assert!(wl.s.pl4_claim_fold().is_none() && !wl.s.wants_merge(), "below the minimum, not quiet: open");
        assert_eq!(wl.s.pl5_hold(), Some(false), "the free merger waits for the minimum");
        for g in wl.s.frozen.iter() {
            g.pl.t_frozen.store(old, SeqCst);
        }
        let idle0 = seals(pl::SEAL_IDLE);
        assert!(wl.s.pl4_claim_fold().is_none() && wl.s.frozen[0].pl.is_ready() && seals(pl::SEAL_IDLE) == idle0 + 1, "the quiet second seals it");
        let input = begin_merge(&wl);
        finish_merge(&mut wl, &input);
        assert!(wl.s.frozen.is_empty());
        check(&wl.s, &wl, "one graph, after the quiet seal");
        let _ = prev;
        let idle = seals(pl::SEAL_IDLE) - s_idle0;
        println!(
            "pipeline5 test: main {} live; seals min {} ask {} pmax {} idle {idle}; bug {bug}",
            wl.s.main.live(),
            seals(pl::SEAL_MIN) - s_min0,
            seals(pl::SEAL_ASK) - s_ask0,
            seals(pl::SEAL_PMAX) - s_pmax0
        );
        pl::P_MAX.store(50_000, SeqCst);
        pl::MIN_FLOOR.store(4096, SeqCst);
        pl::CAP_FLOOR.store(65_536, SeqCst);
    }

    /// SPIKE PL6: the paced writer (`FALKORDB_VECTOR_PACE=1`) against a slow merger. The vector
    /// cap is 1,000 (S 500, 3/4 at 750); writes of 200 vectors, each instant; the backlog is a
    /// level the test sets. The merger's rate is 2,000 vectors/s (one merge noted, 2,000 in 1 s),
    /// and its next merge publishes only at 3 s, bringing the backlog under S.
    /// - Before the first merge: no pacing.
    /// - Above S: the first write passes, each next waits about n / r (100 ms) and never more than
    ///   n / r + 40 ms: the wait is spread over the writes, not held until the backlog falls.
    /// - Above 3/4 of the cap: about 2 n / r (r / 2).
    /// - The merger publishes: the wait in progress ends; below S no wait, and `t_next` resets (the
    ///   first write back above S passes).
    ///
    /// Planted bug 20 (`FALKORDB_VECTOR_PACE_BUG=20`: the paced write waits until the backlog
    /// falls to S, the hard stop): the first paced wait lasts until the publish at 3 s and fails
    /// the n / r bound. Run by name.
    #[test]
    #[ignore = "sets the process-wide pacing state"]
    #[allow(clippy::too_many_lines)]
    fn pipeline6_paced_writer() {
        use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        let bug = std::env::var("FALKORDB_VECTOR_PACE_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u8);
        pl6::PACE.store(1, SeqCst);
        pl6::BUG.store(bug, SeqCst);
        pl6::reset();
        let (cap, n, r) = (1000u64, 200u64, 2000.0f64);
        let n_over_r_ms = n as f64 / r * 1e3;
        let backlog = AtomicU64::new(600);
        let level = || (backlog.load(SeqCst), cap);
        // 0. No merge published yet: no pacing.
        for _ in 0..3 {
            assert!(pl6::pace_wait(level).is_none(), "no pacing before the first merge publishes");
            pl6::written(n);
        }
        pl6::note_merge(2000, 1_000_000_000);
        assert!((pl6::rate().unwrap() - r).abs() < 1.0);
        let t0 = Instant::now();
        std::thread::scope(|sc| {
            // The slow merger: its next merge publishes at 3 s.
            sc.spawn(|| {
                std::thread::sleep(Duration::from_millis(3000));
                backlog.store(300, SeqCst);
                fc::notify();
            });
            // 1. Above S, below 3/4.
            let bound = n_over_r_ms + 40.0;
            let mut waits = vec![];
            for i in 0..6 {
                let p = pl6::pace_wait(level).expect("paced above S");
                pl6::written(n);
                let ms = p.ns as f64 / 1e6;
                assert!(
                    ms <= bound,
                    "write {i}: a paced wait of {ms:.0} ms, over n / r + 40 = {bound:.0} ms: the writer was held until the backlog fell (bug 20)"
                );
                assert!(!p.half && (p.r - r).abs() < 1.0);
                waits.push(ms);
            }
            assert!(waits[0] < 1.0, "the first write above S passes: {:.1} ms", waits[0]);
            let paced: f64 = waits[1..].iter().sum();
            assert!(paced >= 5.0 * (n_over_r_ms - 20.0), "the writes were not paced: {paced:.0} ms over 5 writes, {waits:?}");
            // 2. Above 3/4 of the cap: r / 2.
            backlog.store(800, SeqCst);
            for i in 0..3 {
                let p = pl6::pace_wait(level).unwrap();
                pl6::written(n);
                let ms = p.ns as f64 / 1e6;
                assert!(p.half && (p.r - r / 2.0).abs() < 1.0, "above 3/4 the rate is halved");
                assert!(
                    (2.0 * n_over_r_ms - 50.0..=2.0 * n_over_r_ms + 40.0).contains(&ms),
                    "write {i} above 3/4: {ms:.0} ms, want about 2 n / r = {:.0}",
                    2.0 * n_over_r_ms
                );
            }
            // 3. Paced until the merger publishes: the wait in progress ends early (or, if the
            // publish fell between two writes, the next write is not paced).
            let mut paced_n = 0;
            loop {
                match pl6::pace_wait(level) {
                    Some(p) if p.early => break,
                    Some(p) => {
                        let ms = p.ns as f64 / 1e6;
                        assert!(ms <= 2.0 * n_over_r_ms + 40.0, "a paced wait of {ms:.0} ms above 3/4");
                        paced_n += 1;
                    }
                    None => break,
                }
                pl6::written(n);
            }
            assert!(t0.elapsed() >= Duration::from_millis(2990), "paced until the publish");
            assert!(paced_n >= 5, "{paced_n} paced writes before the publish");
            assert!(pl6::pace_wait(level).is_none(), "below S: no wait");
            pl6::written(n);
            backlog.store(600, SeqCst);
            let p = pl6::pace_wait(level).unwrap();
            assert!(p.ns < 1_000_000, "t_next reset below S: the first write back above S passes ({} ns)", p.ns);
        });
        println!("pipeline6 test: bug {bug}, paced until {:.2} s", t0.elapsed().as_secs_f64());
        pl6::PACE.store(0, SeqCst);
        pl6::BUG.store(0, SeqCst);
        pl6::reset();
    }

    /// SPIKE PL7: the per-wait cap (`FALKORDB_VECTOR_PACE_MAXWAIT_MS`, here 50 ms) after a big
    /// write. The vector cap is 1,000 (S 500, 3/4 at 750), the merger's rate 2,000 vectors/s, the
    /// backlog a level the test sets (600: paced at r). A write of 2,000 vectors (1 s at r) is
    /// followed by writes of 20 (10 ms each), each instant.
    /// - No single wait is longer than W_max + 15 ms; the write after the big one is cut.
    /// - The debt is paid: the waits until the debt is gone add up to about (2,000 + the small
    ///   writes' n) / r, within 10%.
    /// - The hard cap's wait is at most W_max (and none when the pacer ran); over the vector cap
    ///   or the graph cap the pacer runs at r / 2.
    /// - Below S no wait; the first write back above S is charged min(n, backlog - S) / r.
    ///
    /// Planted bugs: 21 (`FALKORDB_VECTOR_PACE_BUG=21`, a cut wait's remainder dropped) fails the
    /// debt check; 22 (the cap not applied to the hard cap's wait) fails the hard-cap check. Run
    /// by name.
    #[test]
    #[ignore = "sets the process-wide pacing state"]
    #[allow(clippy::too_many_lines)]
    fn pipeline7_maxwait_debt() {
        use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
        use std::time::Instant;
        let bug = std::env::var("FALKORDB_VECTOR_PACE_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u8);
        pl6::PACE.store(1, SeqCst);
        pl6::BUG.store(bug, SeqCst);
        pl6::MAXWAIT_MS.store(50, SeqCst);
        pl6::reset();
        let (cap, r, w_max_ms, slack_ms) = (1000u64, 2000.0f64, 50.0f64, 15.0f64);
        let backlog = AtomicU64::new(600);
        let level = || (backlog.load(SeqCst), cap);
        pl6::note_merge(2000, 1_000_000_000);
        // 0. The first write above S is charged the part of the last write above S: min(200, 100).
        pl6::written(200);
        let p = pl6::pace_wait(level).expect("paced above S");
        let ms = p.ns as f64 / 1e6;
        assert!((40.0..=50.0 + slack_ms).contains(&ms), "first write above S: {ms:.0} ms, want 100 / r = 50 ms");
        // 1. The big write, then writes of 20 until the debt is gone.
        pl6::written(2000);
        let t0 = Instant::now();
        let (mut total_ms, mut small_n, mut writes, mut max_ms) = (0.0f64, 0u64, 0, 0.0f64);
        let mut first_debt_ns = 0u64;
        loop {
            let p = pl6::pace_wait(level).expect("paced above S");
            let ms = p.ns as f64 / 1e6;
            assert!(
                ms <= w_max_ms + slack_ms,
                "write {writes} after the big write: a wait of {ms:.0} ms, over W_max + {slack_ms} = {:.0} ms",
                w_max_ms + slack_ms
            );
            if writes == 0 {
                assert!(p.cut, "the write after the big one is cut at W_max");
                first_debt_ns = p.debt_ns;
            }
            total_ms += ms;
            max_ms = max_ms.max(ms);
            writes += 1;
            if !p.cut || writes > 200 {
                break;
            }
            pl6::written(20);
            small_n += 20;
        }
        let want_ms = (2000 + small_n) as f64 / r * 1e3;
        println!(
            "pipeline7 test: bug {bug}: {writes} writes paid the debt in {:.2} s, waits {total_ms:.0} ms (want {want_ms:.0}), max {max_ms:.1} ms",
            t0.elapsed().as_secs_f64()
        );
        assert!(
            (0.9 * want_ms..=1.1 * want_ms).contains(&total_ms),
            "the debt was not paid: waits of {total_ms:.0} ms over {writes} writes, want about (2000 + {small_n}) / r = {want_ms:.0} ms (bug 21 drops the remainder)"
        );
        assert!(first_debt_ns > 800_000_000, "the remainder is carried: {} ms", first_debt_ns / 1_000_000);
        // 2. The hard cap's wait: none when the pacer ran, at most W_max otherwise.
        let hard = pl6::cap_wait(|| true, false);
        let Some((ns, cut)) = hard else {
            panic!("the hard cap's wait is not capped: the writer stops until a publish (bug 22)");
        };
        let ms = ns as f64 / 1e6;
        assert!(cut && (w_max_ms - 5.0..=w_max_ms + slack_ms).contains(&ms), "the hard cap's wait: {ms:.0} ms, cut {cut}");
        assert_eq!(pl6::cap_wait(|| true, true), Some((0, false)), "no hard-cap wait when the pacer ran");
        // 3. Over the vector cap, or the graph cap: r / 2, still at most W_max.
        backlog.store(1500, SeqCst);
        pl6::written(20);
        let p = pl6::pace_wait(level).unwrap();
        assert!(p.over && p.half && (p.r - r / 2.0).abs() < 1.0, "over the vector cap: r / 2");
        assert!(p.ns as f64 / 1e6 <= w_max_ms + slack_ms);
        backlog.store(600, SeqCst);
        pl6::written(20);
        let p = pl6::pace_wait_ext(level, true).unwrap();
        assert!(p.over && p.half, "over the graph cap: r / 2");
        // 4. Below S: no wait, `t_next` resets; back above S, charged min(n, backlog - S) / r.
        backlog.store(300, SeqCst);
        pl6::written(20);
        assert!(pl6::pace_wait(level).is_none(), "below S: no wait");
        backlog.store(510, SeqCst);
        pl6::written(20);
        let p = pl6::pace_wait(level).unwrap();
        let ms = p.ns as f64 / 1e6;
        assert!((2.0..=5.0 + slack_ms).contains(&ms), "back above S: {ms:.1} ms, want min(20, 10) / r = 5 ms");
        pl6::PACE.store(0, SeqCst);
        pl6::BUG.store(0, SeqCst);
        pl6::MAXWAIT_MS.store(0, SeqCst);
        pl6::reset();
    }

    /// SPIKE PL8: a big write publishes few graphs. The freeze size F is 50, `P_MAX` 200, main
    /// 3,000 SIFT, mode 5. Three writes of 30, then one big write of 10 x F new vectors, plus 70
    /// deletes (60 of main's ids, 10 of the third small write's: more than F, so tombstones land
    /// past the first frozen graph), and a delete then a rewrite of the same id for 15 ids (10 of
    /// main's, 5 of the third small write's): 585 entries. (Deleting ids of the first small
    /// write, which the first fold step copies as its start, fails arm B, both switches off: the
    /// fold moves P's entry off a deleted record to one from which 33 of 115 records cannot be
    /// reached. That is the folder's own path, not PL8's; PL8's report notes it.) Arms:
    /// - B (both switches off): one graph per F, 12 (the default path unchanged);
    /// - G (`W_MAX` = `P_MAX`) and F (the writer's own fold): at most ceil(585 / 200) + 1 = 4
    ///   graphs, none over `P_MAX`.
    ///
    /// In every arm a write of 30 publishes one graph; after the big write the newest holder of
    /// each id decides (the deleted ids dead, each rewritten id held by one of the big write's
    /// graphs) and KNN (k = all) is the live set. Then the folder and merger run to one graph: a
    /// full graph (`P_MAX` entries) is sealed as it is, never an input of a fold step; the state
    /// is checked at every step. Planted bugs (`FALKORDB_VECTOR_PL8_BUG`): 23 (F drops the last
    /// frozen graph) and 24 (F's fold drops tombstones) fail F; 25 (G ignores the cap) fails G.
    /// Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline8_big_write_graphs() {
        use std::sync::atomic::Ordering::SeqCst;
        let bug = pl8::bug();
        let (f, p_max) = (50usize, 200u64);
        for arm in ["B", "G", "F"] {
            fc::ON.store(1, SeqCst);
            fc::CAP.store(0, SeqCst);
            wc::ON.store(1, SeqCst);
            wc::GRAPHS.store(16, SeqCst);
            wc::VECS.store(16384, SeqCst);
            wc::DRAIN.store(false, SeqCst);
            wc::PFREEZE.store(0, SeqCst);
            pl::ON.store(5, SeqCst);
            pl::P_MAX.store(p_max, SeqCst);
            pl::MIN_FLOOR.store(100, SeqCst);
            pl::CAP_FLOOR.store(3000, SeqCst);
            mw::TOMBS.store(1, SeqCst);
            pl8::W_MAX.store(if arm == "G" { p_max } else { 0 }, SeqCst);
            pl8::FOLD.store(u8::from(arm == "F"), SeqCst);
            let mut wl = workload(3000, f, 20000);
            let check = |s: &VectorSet, wl: &Wl, what: &str| {
                let wrong = pl_state_wrong(s, &wl.live);
                assert!(
                    wrong.is_empty(),
                    "{arm} {what}: {} ids in the wrong state by position (bug {bug}): {:?}",
                    wrong.len(),
                    &wrong[..wrong.len().min(10)]
                );
                knn_all_is(s, &wl.store, &wl.live, &format!("{arm} {what} (bug {bug})"));
            };
            let mut small = vec![];
            for i in 0..3 {
                let n0 = wl.s.frozen.len();
                small.extend(pl_write(&mut wl, 30, &[], &[], &[], &[]));
                assert_eq!(wl.s.frozen.len(), n0 + 1, "{arm}: a write of 30 publishes one graph");
                check(&wl.s, &wl, &format!("small write {i}"));
            }
            // The big write.
            let dels: Vec<u64> = (0..60u64).chain(small[60..70].iter().copied()).collect();
            let rewrites: Vec<u64> = (100..110u64).chain(small[70..75].iter().copied()).collect();
            let n0 = wl.s.frozen.len();
            let new_ids = pl_write(&mut wl, 10 * f, &dels, &[], &rewrites, &[]);
            assert_eq!(new_ids.len(), 10 * f);
            let entries = (10 * f + dels.len() + rewrites.len()) as u64;
            let sizes: Vec<u64> = wl.s.frozen[n0..].iter().map(|g| VectorSet::entries_of(g)).collect();
            eprintln!("PL8 {arm}: the big write published {} graphs {sizes:?}", sizes.len());
            check(&wl.s, &wl, "the big write");
            let total: u64 = sizes.iter().sum();
            assert_eq!(total, entries, "{arm}: the big write's graphs hold its {entries} entries: {sizes:?} (bug {bug})");
            if arm == "B" {
                assert_eq!(sizes.len(), entries.div_ceil(f as u64) as usize, "B: one graph per F: {sizes:?}");
            } else {
                let most = entries.div_ceil(p_max) as usize + 1;
                assert!(
                    sizes.len() <= most,
                    "{arm}: the big write published {} graphs, want at most ceil({entries} / {p_max}) + 1 = {most}: {sizes:?} (bug {bug})",
                    sizes.len()
                );
                assert!(
                    sizes.iter().all(|&e| e <= p_max),
                    "{arm}: a published graph over P_MAX: {sizes:?} (bug {bug})"
                );
            }
            // Each rewritten id is held (newest holder) by one of the big write's graphs, live;
            // each deleted id's newest holder is one of them too, dead.
            let decided: Vec<(u64, bool)> =
                rewrites.iter().map(|&x| (x, true)).chain(dels.iter().map(|&x| (x, false))).collect();
            for (x, live) in decided {
                let at = wl.s.frozen.iter().rposition(|g| g.recs.contains(x as u32) || g.dead.contains(x as u32));
                assert!(
                    at.is_some_and(|i| i >= n0 && wl.s.frozen[i].contains(x) == live),
                    "{arm}: id {x} ({}) is not decided by the big write: newest holder {at:?}, big write from {n0} (bug {bug})",
                    if live { "rewritten" } else { "deleted" }
                );
            }
            // The folder and the merger, to one graph.
            let mut steps = 0;
            while !wl.s.frozen.is_empty() {
                steps += 1;
                assert!(steps < 100, "{arm}: no progress to one graph");
                if let Some(run) = wl.s.pl4_claim_fold() {
                    assert!(
                        run.iter().all(|g| VectorSet::entries_of(g) < p_max),
                        "{arm}: a full graph (P_MAX entries) was folded again: {:?}",
                        run.iter().map(|g| VectorSet::entries_of(g)).collect::<Vec<_>>()
                    );
                    let (p, _, _, _) = fold_many(&run[0], &run[1..], &wl.store);
                    wl.s.pl4_seal_if_full(&p, false);
                    let t = run.iter().map(|g| g.pl.t_frozen.load(SeqCst)).max().unwrap_or(0);
                    p.pl.t_frozen.store(t, SeqCst);
                    wl.s = wl.s.install_pl_fold(&run, &Arc::new(p)).expect("the run is there").0;
                    check(&wl.s, &wl, &format!("fold step {steps}"));
                    continue;
                }
                if wl.s.wants_merge() {
                    let run = wl.s.pl_merge_run();
                    assert!(run.len() == 1 && run[0].pl.is_ready());
                    assert!(VectorSet::pl_claim_all(&run));
                    run[0].pl.set_by_merger();
                    assert!(wl.s.try_begin_merge());
                    let input = MergeInput {
                        main: Arc::clone(&wl.s.main),
                        consumed: run,
                        merged: wl.s.merged,
                        read_frozen: Arc::clone(&wl.s.frozen),
                        d4_id: 0,
                    };
                    let (main2, _) = merge(&input, &wl.store, 2, 0);
                    wl.s = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
                    wl.s.merging_flag().store(false, SeqCst);
                    check(&wl.s, &wl, &format!("merge at step {steps}"));
                    continue;
                }
                // Nothing to do: let the quiet second pass.
                let old = w4::unix_ns() - 2 * pl::QUIET_NS;
                for g in wl.s.frozen.iter() {
                    g.pl.t_frozen.store(old, SeqCst);
                }
            }
            assert_eq!(wl.s.main.live() as usize, wl.live.len(), "{arm}: main holds the live set");
            eprintln!("PL8 {arm}: one graph after {steps} steps");
        }
        pl8::W_MAX.store(0, SeqCst);
        pl8::FOLD.store(0, SeqCst);
    }

    /// SPIKE PL9: arm C, the wait before commit (`FALKORDB_VECTOR_PRECOMMIT=1`), against a head
    /// the test sets: two indexes, `V.a` and `V.b`, each with a vector cap of 1,000 (S 500);
    /// W_max 100 ms; no merger, so nothing publishes unless the test does. Each write goes through
    /// [`pl9::precommit_then`] with a stand-in GIL: taking it sets a flag, the publish clears it.
    /// - (a) a write with no vector entries never waits, even with the backlog over the cap;
    /// - (c) with no publish at all, a wait ends by W_max;
    /// - (b) a vector write waits only when level > S: none at S; W_max x (level - S) / (cap - S)
    ///   above it; W_max at or over the cap; a publish that brings the level to S ends it early;
    /// - (d) a write to both indexes waits once, for the larger of the two waits;
    /// - in every write the GIL is not held during the wait, and the publish comes after it.
    ///
    /// Planted bugs (`FALKORDB_VECTOR_PL9_BUG`): 26 (a write with no vector entries waits as a
    /// vector write) fails (a); 27 (no deadline: the wait lasts until the level falls to S) fails
    /// (c), whose wait a late publish at 1.5 s ends so that the test ends; 28 (the GIL taken
    /// before the wait) fails the GIL check. Run by name.
    #[test]
    #[ignore = "sets the process-wide PL9 switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline9_precommit_wait() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        static GIL: AtomicBool = AtomicBool::new(false);
        let bug = std::env::var("FALKORDB_VECTOR_PL9_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u8);
        pl9::ON.store(1, SeqCst);
        pl9::BUG.store(bug, SeqCst);
        pl6::MAXWAIT_MS.store(100, SeqCst);
        let (cap, w_max_ms, slack_ms) = (1000u64, 100.0f64, 20.0f64);
        let a = AtomicU64::new(0);
        let b = AtomicU64::new(0);
        let head = || vec![("V.a".to_string(), a.load(SeqCst), cap), ("V.b".to_string(), b.load(SeqCst), cap)];
        let gil_held = || GIL.load(SeqCst);
        // One write: its wait, then the GIL, then its publish.
        let write = |pending: &[(String, u64)]| -> Option<pl9::Pre> {
            let t = Instant::now();
            let (p, publish_ms) = pl9::precommit_then(
                pending,
                &head,
                &gil_held,
                || GIL.store(true, SeqCst),
                |()| {
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    GIL.store(false, SeqCst);
                    ms
                },
            );
            if let Some(p) = &p {
                assert!(!p.gil, "the GIL was held during the wait (bug 28): {p:?}");
                assert!(publish_ms + 0.5 >= p.ns as f64 / 1e6, "the publish came before the wait ended");
            }
            p
        };
        // A write, with the test's publish (at ms, the level both indexes fall to), and a late
        // publish at 1.5 s that ends any wait still running (bug 27's, so the test ends).
        let timed = |pending: &[(String, u64)], publish: Option<(u64, u64)>| -> Option<pl9::Pre> {
            let finished = AtomicBool::new(false);
            std::thread::scope(|sc| {
                sc.spawn(|| {
                    let t = Instant::now();
                    let mut published = false;
                    while !finished.load(SeqCst) {
                        let ms = t.elapsed().as_millis() as u64;
                        if let Some((at, level)) = publish {
                            if !published && ms >= at {
                                a.store(level, SeqCst);
                                b.store(level, SeqCst);
                                fc::notify();
                                published = true;
                            }
                        }
                        if ms >= 1500 {
                            a.store(0, SeqCst);
                            b.store(0, SeqCst);
                            fc::notify();
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                });
                let p = write(pending);
                finished.store(true, SeqCst);
                p
            })
        };
        let ms = |p: &pl9::Pre| p.ns as f64 / 1e6;
        let one = |k: &str, n: u64| vec![(k.to_string(), n)];
        // (a) No vector entries: no wait, with both indexes over the cap.
        for pending in [vec![], one("V.a", 0)] {
            a.store(5000, SeqCst);
            b.store(5000, SeqCst);
            if let Some(p) = timed(&pending, None) {
                panic!("(a) a write with no vector entries waited {:.1} ms as a vector write (bug 26): {p:?}", ms(&p));
            }
        }
        // (c) Over the cap, no publish: the wait ends at W_max.
        a.store(5000, SeqCst);
        b.store(0, SeqCst);
        let p = timed(&one("V.a", 10), None).expect("a vector write decides");
        assert!(
            ms(&p) <= w_max_ms + slack_ms,
            "(c) with no publish the wait outlived W_max: {:.0} ms (bug 27): {p:?}",
            ms(&p)
        );
        assert!(ms(&p) >= w_max_ms - 5.0 && !p.early, "(c) the wait ran to W_max: {p:?}");
        // (b) At S: no wait. Above S: W_max x (level - S) / (cap - S). At or over the cap: W_max.
        a.store(450, SeqCst);
        let p = timed(&one("V.a", 50), None).unwrap();
        assert!(p.ns == 0 && p.target_ns == 0 && p.level == 500, "(b) level = S waited: {p:?}");
        a.store(450, SeqCst);
        let p = timed(&one("V.a", 51), None).unwrap();
        assert!(p.level == 501 && p.target_ns > 0 && p.target_ns < 1_000_000, "(b) level S + 1: {p:?}");
        for (backlog, want_ms) in [(700u64, 50.0f64), (950, 100.0), (3000, 100.0)] {
            a.store(backlog, SeqCst);
            let p = timed(&one("V.a", 50), None).unwrap();
            let got = ms(&p);
            assert!(
                (want_ms - 5.0..=want_ms + slack_ms).contains(&got) && !p.early,
                "(b) level {}: waited {got:.1} ms, want W_max x (level - S) / (cap - S) = {want_ms:.0}: {p:?}",
                p.level
            );
        }
        // A publish at 30 ms brings the level to S or below: the wait ends early.
        a.store(2000, SeqCst);
        let p = timed(&one("V.a", 50), Some((30, 100))).unwrap();
        assert!(p.early && (25.0..=30.0 + slack_ms).contains(&ms(&p)), "(b) a publish to S ended the wait early: {p:?}");
        // (d) Two indexes: V.a asks 25 ms, V.b 75 ms; the write waits once, 75 ms.
        a.store(600, SeqCst);
        b.store(850, SeqCst);
        let p = timed(&[("V.a".to_string(), 25), ("V.b".to_string(), 25)], None).unwrap();
        assert!(p.indexes == 2 && p.waits == 2 && p.key == "V.b", "(d) the larger index decides: {p:?}");
        assert!(
            (70.0..=75.0 + slack_ms).contains(&ms(&p)),
            "(d) two indexes: waited {:.1} ms, want the larger wait, 75 ms, once: {p:?}",
            ms(&p)
        );
        println!("pipeline9 test: bug {bug}: ok; counters {:?}", pl9::snapshot());
        pl9::ON.store(0, SeqCst);
        pl9::BUG.store(0, SeqCst);
        pl6::MAXWAIT_MS.store(0, SeqCst);
    }

    /// SPIKE PL10: the inline rule. A write that runs inline (on the main thread, holding the
    /// GIL: a replica's effects apply, MULTI/EXEC, Lua) never waits before its commit, even with
    /// its index over the cap. Against a head the test sets (`V.a`, cap 1,000, S 500; W_max
    /// 100 ms; no merger), each write goes through [`pl9::inline_then`], the function the server
    /// calls for an inline write, with the GIL held throughout, as on the main thread:
    /// - (control) a concurrent write at the same level, through [`pl9::precommit_then`], waits
    ///   W_max, so the level is one that asks for a wait;
    /// - (e) an inline write with vector entries, the level at and over the cap, gets a decision
    ///   of 0 ns, logged as `inline_none`, and publishes at once (under 5 ms);
    /// - (f) an inline write with no vector entries gets no decision.
    ///
    /// Planted bug 29 (`FALKORDB_VECTOR_PL9_BUG=29`: the inline write waits as a concurrent writer
    /// would) fails (e). Run by name.
    #[test]
    #[ignore = "sets the process-wide PL9 switches"]
    fn pipeline10_inline_never_waits() {
        use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
        use std::time::Instant;
        let bug = std::env::var("FALKORDB_VECTOR_PL9_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0u8);
        pl9::ON.store(1, SeqCst);
        pl9::BUG.store(bug, SeqCst);
        pl6::MAXWAIT_MS.store(100, SeqCst);
        let (cap, w_max_ms) = (1000u64, 100.0f64);
        let a = AtomicU64::new(0);
        let head = || vec![("V.a".to_string(), a.load(SeqCst), cap)];
        let ms = |p: &pl9::Pre| p.ns as f64 / 1e6;
        let one = |n: u64| vec![("V.a".to_string(), n)];
        // (control) A concurrent write over the cap waits W_max (no GIL held during it).
        a.store(5000, SeqCst);
        let (p, ()) = pl9::precommit_then(&one(10), head, || false, || (), |()| ());
        let p = p.expect("a concurrent vector write decides");
        assert!(ms(&p) >= w_max_ms - 5.0 && !p.gil, "(control) the concurrent write waited W_max: {p:?}");
        // (e) Inline, with the GIL held: no wait at the cap, over it, and far over it.
        for backlog in [990u64, 2000, 50_000] {
            a.store(backlog, SeqCst);
            let inline0 = pl9::C[pl9::INLINE].load(SeqCst);
            let t = Instant::now();
            let (p, publish_ms) = pl9::inline_then(&one(10), head, || true, || t.elapsed().as_secs_f64() * 1e3);
            let p = p.expect("an inline vector write gets a decision");
            assert!(
                p.ns == 0 && publish_ms < 5.0,
                "(e) an inline write waited {:.1} ms before its publish ({publish_ms:.1} ms) at level {} (bug 29): {p:?}",
                ms(&p),
                p.level
            );
            assert!(p.level == backlog + 10 && p.level > p.cap / 2, "(e) the level is over S: {p:?}");
            assert_eq!(pl9::C[pl9::INLINE].load(SeqCst), inline0 + 1, "(e) counted as inline");
            let row = fc::LOG.lock().unwrap().last().cloned().unwrap_or_default();
            assert!(row.contains("\"reason\":\"inline_none\""), "(e) logged as inline_none: {row}");
        }
        // (f) Inline with no vector entries: no decision.
        a.store(5000, SeqCst);
        for pending in [vec![], one(0)] {
            let (p, ()) = pl9::inline_then(&pending, head, || true, || ());
            assert!(p.is_none(), "(f) an inline write with no vector entries decided: {p:?}");
        }
        println!("pipeline10 test: bug {bug}: ok; counters {:?}", pl9::snapshot());
        pl9::ON.store(0, SeqCst);
        pl9::BUG.store(0, SeqCst);
        pl6::MAXWAIT_MS.store(0, SeqCst);
    }

    /// SPIKE PL11: option (b), a built graph shipped as a section.
    /// - (a) Round trip: a W built by 1,500 inserts, with two tombstones (no record) and one dead
    ///   record, is encoded and decoded. The decoded graph has the same records (ids), the same
    ///   list per id, the same tombstones, entry point, live count and span, and encodes to the
    ///   same bytes.
    /// - (b) The replica's end: a master's `VectorSet` and a replica's (a clone before the writes)
    ///   take the same writes: three small ones, then a big one with deletes and rewrites, with
    ///   W growing past F and the write's fold graph on (PL8's G and F together, as the server
    ///   runs). The master's new graphs are encoded; the replica installs them with
    ///   `pl11_install` in place of inserting. Every installed graph encodes to the master's
    ///   bytes, and KNN at k 40 over 100 queries answers exactly as the master's (ids and
    ///   distances), at the same version (one store).
    /// - (c) A failed check (an added entity with no vector in the replica's version) refuses the
    ///   install and leaves `changes` and the frozen list as they were (the caller then inserts).
    ///
    /// Planted bug 30 (`FALKORDB_VECTOR_PL11_BUG=30`: the decoder drops the last link of the
    /// middle entry with links) fails (a). Run by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn pipeline11_ship_graphs() {
        use std::sync::atomic::Ordering::SeqCst;
        let bug = pl11::bug();
        let (f, p_max) = (50usize, 200u64);
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(16, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        pl::ON.store(5, SeqCst);
        pl::P_MAX.store(p_max, SeqCst);
        pl::MIN_FLOOR.store(100, SeqCst);
        pl::CAP_FLOOR.store(3000, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        // W grows to 60 (past F); the write's fold graph takes Ws up to P_MAX, so a big write
        // publishes graphs of span 3.
        pl8::W_MAX.store(60, SeqCst);
        pl8::FOLD.store(1, SeqCst);
        let mut wl = workload(3000, f, 20000);

        // (a) the round trip of a built W.
        let mut w = VectorIndex::new(VectorSet::w_params(&wl.s.params), 0);
        for id in 0..1500u64 {
            w.insert(&wl.store, id);
        }
        w.mark_dead(1600);
        w.mark_dead(1601);
        w.mark_dead(10);
        w.live -= 1;
        let mut bytes = vec![];
        w.encode_section(&mut bytes).expect("no ghosts");
        let d = VectorIndex::decode_section(&bytes, 0).expect("(a) decodes");
        assert_eq!(d.entry, w.entry, "(a) the entry point (bug {bug})");
        assert_eq!((d.live, d.span), (w.live, w.span), "(a) live, span (bug {bug})");
        let ids_w: Vec<u32> = w.recs.ids().collect();
        let ids_d: Vec<u32> = d.recs.ids().collect();
        assert_eq!(ids_d, ids_w, "(a) the records' ids (bug {bug})");
        for &id in &ids_w {
            assert_eq!(d.links(id), w.links(id), "(a) entry {id}'s list (bug {bug})");
        }
        assert_eq!(*d.dead, *w.dead, "(a) the tombstones (bug {bug})");
        let mut again = vec![];
        d.encode_section(&mut again).expect("no ghosts");
        assert!(again == bytes, "(a) the decoded graph encodes to other bytes (bug {bug})");
        eprintln!(
            "PL11 (a): {} records, {} dead, entry {}, {} bytes ({:.1} per record)",
            ids_w.len(),
            w.dead.len(),
            w.entry,
            bytes.len(),
            bytes.len() as f64 / ids_w.len() as f64
        );

        // (b) master and replica take the same writes; the replica installs the master's graphs.
        let mut rep = wl.s.clone();
        let qs = read_f32("sift128_200000_base.bin", 150_000, 100);
        let mut small: Vec<u64> = vec![];
        let writes: Vec<(usize, Vec<u64>, Vec<u64>)> = vec![
            (30, vec![], vec![]),
            (30, vec![], vec![]),
            (30, vec![], vec![]),
            (10 * f, (0..60u64).collect(), (100..110u64).collect()),
        ];
        for (i, (n, mut dels, mut rewrites)) in writes.into_iter().enumerate() {
            if i == 3 {
                dels.extend(small[60..70].iter().copied());
                rewrites.extend(small[70..75].iter().copied());
            }
            let mut ch = vec![];
            for _ in 0..n {
                let id = wl.next_id;
                wl.next_id += 1;
                let v = wl.vector();
                put_vec(&mut wl.store, id, &v);
                ch.push((id, true));
                small.push(id);
            }
            for &id in &rewrites {
                let v = wl.vector();
                put_vec(&mut wl.store, id, &v);
                ch.push((id, false));
                ch.push((id, true));
            }
            for &id in &dels {
                ch.push((id, false));
            }
            let mut ch2 = ch.clone();
            let n0 = wl.s.frozen.len();
            wl.s.apply(&mut ch, &wl.store);
            let secs: Vec<Vec<u8>> = wl.s.frozen[n0..]
                .iter()
                .map(|g| {
                    let mut b = vec![];
                    g.encode_section(&mut b).expect("no ghosts");
                    b
                })
                .collect();
            let shipped: Shipped11 = secs
                .iter()
                .map(|s| (VectorIndex::decode_section(s, 0).expect("(b) decodes"), pl11::fnv64(s), s.len()))
                .collect();
            let r0 = rep.frozen.len();
            let got = rep.pl11_install(&mut ch2, &wl.store, shipped);
            assert!(got.is_ok(), "(b) write {i}: not installed: {got:?}");
            assert!(ch2.is_empty(), "(b) write {i}: the changes were not taken");
            assert_eq!(rep.frozen.len() - r0, secs.len(), "(b) write {i}: graphs installed");
            for (k, g) in rep.frozen[r0..].iter().enumerate() {
                let mut b = vec![];
                g.encode_section(&mut b).expect("no ghosts");
                assert!(b == secs[k], "(b) write {i}: installed graph {k} encodes to other bytes (bug {bug})");
            }
            let mut gone = RoaringTreemap::new();
            for &id in &dels {
                gone.insert(id);
            }
            wl.store.remove_all(&gone);
            let spans: Vec<u32> = rep.frozen[r0..].iter().map(|g| g.span).collect();
            for (qi, q) in qs.iter().enumerate() {
                let a = wl.s.query(&wl.store, q, 40);
                let b = rep.query(&wl.store, q, 40);
                assert_eq!(a, b, "(b) write {i}, query {qi}: KNN differs (bug {bug})");
            }
            eprintln!(
                "PL11 (b): write {i} of {} changes: {} graphs (spans {spans:?}), {} bytes; KNN equal on {} queries",
                n + 2 * rewrites.len() + dels.len(),
                secs.len(),
                secs.iter().map(Vec::len).sum::<usize>(),
                qs.len()
            );
        }

        // (c) a failed check falls back: an added entity without its vector.
        let mut ch = vec![];
        for _ in 0..5 {
            let id = wl.next_id;
            wl.next_id += 1;
            let v = wl.vector();
            put_vec(&mut wl.store, id, &v);
            ch.push((id, true));
        }
        let mut ch2 = ch.clone();
        let n0 = wl.s.frozen.len();
        wl.s.apply(&mut ch, &wl.store);
        let shipped: Shipped11 = wl.s.frozen[n0..]
            .iter()
            .map(|g| {
                let mut b = vec![];
                g.encode_section(&mut b).expect("no ghosts");
                (VectorIndex::decode_section(&b, 0).expect("(c) decodes"), pl11::fnv64(&b), b.len())
            })
            .collect();
        let mut gone = RoaringTreemap::new();
        gone.insert(ch2[0].0);
        wl.store.remove_all(&gone);
        let r0 = rep.frozen.len();
        let got = rep.pl11_install(&mut ch2, &wl.store, shipped);
        assert!(got.is_err(), "(c) installed although an add has no vector");
        assert_eq!((ch2.len(), rep.frozen.len()), (5, r0), "(c) the refusal changed something");
        eprintln!("PL11 (c): refused: {got:?}");
        println!("pipeline11 test: bug {bug}: ok; counters {:?}", pl11::snapshot());
        pl8::W_MAX.store(0, SeqCst);
        pl8::FOLD.store(0, SeqCst);
    }

    // ---------------------------------------------------------------- SPIKE W4

    fn read_f32(
        name: &str,
        skip: usize,
        n: usize,
    ) -> Vec<Vec<f32>> {
        use std::io::{Read, Seek, SeekFrom};
        let path = format!("{}/../.handover/data/{name}", env!("CARGO_MANIFEST_DIR"));
        let mut f = std::fs::File::open(&path).expect("SIFT data in .handover/data");
        f.seek(SeekFrom::Start((skip * 128 * 4) as u64)).unwrap();
        let mut buf = vec![0u8; n * 128 * 4];
        f.read_exact(&mut buf).unwrap();
        buf.chunks_exact(128 * 4)
            .map(|c| {
                c.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            })
            .collect()
    }

    fn put_rows(
        store: &mut AttributeStore,
        ids: &[u64],
        vecs: &[Vec<f32>],
    ) {
        let rows: Vec<Value> = vecs
            .iter()
            .map(|v| Value::VecF32(F32Vector::from_iter(v.iter().copied())))
            .collect();
        store.insert_attrs_rows(ids, &[0], &rows).unwrap();
    }

    /// A workload on one index: SIFT vectors, ids handed out in order, the live set kept.
    struct Wl {
        s: VectorSet,
        store: AttributeStore,
        live: std::collections::BTreeSet<u64>,
        /// Ids out of the index whose vector stays in the store (label removed).
        out: Vec<u64>,
        pool: Vec<Vec<f32>>,
        fresh: usize,
        next_id: u64,
        rng: u64,
    }

    impl Wl {
        fn rand(&mut self) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            self.rng
        }
        fn vector(&mut self) -> Vec<f32> {
            self.fresh += 1;
            self.pool[self.fresh - 1].clone()
        }
        fn insert(&mut self) -> u64 {
            let id = self.next_id;
            self.next_id += 1;
            let v = self.vector();
            put_vec(&mut self.store, id, &v);
            self.s.apply(&mut vec![(id, true)], &self.store);
            self.live.insert(id);
            id
        }
        /// A live id below `hi`, at or above `lo`.
        fn pick(&mut self, lo: u64, hi: u64) -> u64 {
            loop {
                let id = lo + self.rand() % (hi - lo);
                if self.live.contains(&id) {
                    return id;
                }
            }
        }
        fn delete(&mut self, id: u64) {
            let mut gone = RoaringTreemap::new();
            gone.insert(id);
            self.s.apply(&mut vec![(id, false)], &self.store);
            self.store.remove_all(&gone);
            self.live.remove(&id);
        }
        fn remove_label(&mut self, id: u64) {
            self.s.apply(&mut vec![(id, false)], &self.store);
            self.live.remove(&id);
            self.out.push(id);
        }
        fn add_label(&mut self) {
            if let Some(id) = self.out.pop() {
                self.s.apply(&mut vec![(id, true)], &self.store);
                self.live.insert(id);
            }
        }
        fn update(&mut self, id: u64) {
            let v = self.vector();
            put_vec(&mut self.store, id, &v);
            self.s.apply(&mut vec![(id, false), (id, true)], &self.store);
        }
        fn reissue(&mut self, id: u64) {
            self.delete(id);
            let v = self.vector();
            put_vec(&mut self.store, id, &v);
            self.s.apply(&mut vec![(id, true)], &self.store);
            self.live.insert(id);
        }
        /// While W is the current graph: inserts, and deletes, label removals, updates and a
        /// reissue of ids in main (`< main_end`), in older graphs and in W itself; then inserts
        /// until W freezes (`freeze`) or `extra` more.
        fn phase(&mut self, main_end: u64, churn: usize, freeze: bool, extra: usize) {
            let w_start = self.next_id;
            for _ in 0..churn * 2 {
                self.insert();
            }
            let hi = self.next_id;
            for i in 0..churn {
                // main, older graphs, this W, in turn
                let (lo, hi2) = match i % 3 {
                    0 => (0, main_end),
                    1 => (main_end, w_start.max(main_end + 1)),
                    _ => (w_start, hi),
                };
                if lo + 1 >= hi2 || self.live.range(lo..hi2).next().is_none() {
                    continue;
                }
                let id = self.pick(lo, hi2);
                match i % 4 {
                    0 => self.delete(id),
                    1 => self.remove_label(id),
                    2 => self.update(id),
                    _ => {
                        self.reissue(id);
                        self.add_label();
                    }
                }
            }
            if freeze {
                let k = self.s.frozen.len();
                while self.s.frozen.len() == k {
                    self.insert();
                }
            } else {
                for _ in 0..extra {
                    self.insert();
                }
            }
        }
    }

    /// Ids of `g` (no dead records) not reachable from its entry.
    fn unreachable(g: &VectorIndex) -> Vec<u32> {
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![g.entry];
        seen.insert(g.entry);
        while let Some(x) = stack.pop() {
            for &y in g.links(x) {
                if g.recs.contains(y) && seen.insert(y) {
                    stack.push(y);
                }
            }
        }
        g.recs.ids().filter(|x| !seen.contains(x)).collect()
    }

    /// SPIKE D2: live nodes unreachable from the entry, split into those no record links to
    /// and those some record links to (a closed group).
    fn unreachable_split(g: &VectorIndex) -> (usize, usize) {
        let lost: Vec<u32> = unreachable(g).into_iter().filter(|&x| !g.is_dead(x)).collect();
        let mut linked = std::collections::HashSet::new();
        for y in g.recs.ids() {
            for &z in g.links(y) {
                linked.insert(z);
            }
        }
        let none = lost.iter().filter(|x| !linked.contains(x)).count();
        (none, lost.len() - none)
    }

    fn guard_counters() -> String {
        use std::sync::atomic::Ordering::Relaxed;
        format!(
            "guard room {} nearest {} evict {} failed {}",
            w4::C[w4::G_ROOM].load(Relaxed),
            w4::C[w4::G_NEAREST].load(Relaxed),
            w4::C[w4::G_EVICT].load(Relaxed),
            w4::C[w4::G_FAILED].load(Relaxed)
        )
    }

    /// KNN(k = all) of `s` equals `live`, with no node returned by two graphs.
    fn knn_all_is(
        s: &VectorSet,
        store: &AttributeStore,
        live: &std::collections::BTreeSet<u64>,
        what: &str,
    ) {
        let mut s = s.clone();
        s.params.ef_runtime = live.len() + 64;
        let dups = w1::C[w1::Q_DUPS].load(std::sync::atomic::Ordering::Relaxed);
        let got = s.query(store, &vec![30.0f32; 128], live.len() + 64);
        let set: std::collections::BTreeSet<u64> = got.iter().map(|x| x.0).collect();
        let missing: Vec<u64> = live.difference(&set).copied().take(10).collect();
        let extra: Vec<u64> = set.difference(live).copied().take(10).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "{what}: KNN(k = all) != live set: missing {missing:?}, extra {extra:?}"
        );
        assert_eq!(
            w1::C[w1::Q_DUPS].load(std::sync::atomic::Ordering::Relaxed),
            dups,
            "{what}: a node came from two graphs"
        );
    }

    /// Recall@10 of `s` at efRuntime `ef` over `qs`, truth by brute force over `live`.
    fn recall10(
        s: &VectorSet,
        store: &AttributeStore,
        live: &[u64],
        qs: &[Vec<f32>],
        ef: usize,
    ) -> f64 {
        let mut s = s.clone();
        s.params.ef_runtime = ef;
        let (truth, _, _) = par_map(8, qs, |q| brute(store, live, q, 10));
        let hits: usize = qs
            .iter()
            .zip(&truth)
            .map(|(q, t)| {
                s.query(store, q, 10)
                    .iter()
                    .filter(|x| t.contains(&x.0))
                    .count()
            })
            .sum();
        hits as f64 / (qs.len() * 10) as f64
    }

    fn workload(
        main_n: usize,
        f: usize,
        extra_vectors: usize,
    ) -> Wl {
        workload_m(main_n, f, extra_vectors, 32)
    }

    fn workload_m(
        main_n: usize,
        f: usize,
        extra_vectors: usize,
        m: usize,
    ) -> Wl {
        let base = read_f32("sift128_200000_base.bin", 0, main_n);
        let pool = read_f32("sift128_200000_base.bin", main_n, extra_vectors);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..main_n as u64).collect();
        for (c, vs) in ids.chunks(4096).zip(base.chunks(4096)) {
            put_rows(&mut store, c, vs);
        }
        let mut s = VectorSet::with(VectorParams::new(128, m, 200, 10), 0, f, true);
        s.build_main = true;
        s.build(&store, &ids);
        Wl {
            s,
            store,
            live: ids.into_iter().collect(),
            out: vec![],
            pool,
            fresh: 0,
            next_id: main_n as u64,
            rng: 0x2545_F491_4F6C_DD1D,
        }
    }

    /// SPIKE W4: main (8,000 SIFT) plus 2 frozen graphs plus W, with inserts, deletes, label
    /// removals, updates and reissued ids in each. A merge reads that version; meanwhile a writer
    /// publishes another frozen graph, and a second writer forks, freezes one more, and publishes
    /// after the merge (so it rebases). Checks: main' holds exactly the live ids of main and the
    /// consumed graphs; every node of main' is reachable from its entry; KNN(k = all) is the live
    /// set at every step; recall@10 after the merge is no lower than before. `W4_BUG=n` plants
    /// bug n; `W4_THREADS` (default 4) splits the merge.
    #[test]
    fn merge_keeps_live_set_reachability_and_recall() {
        let bug: u8 = std::env::var("W4_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let threads: usize = std::env::var("W4_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let main_n = 8000u64;
        let mut wl = workload(main_n as usize, 1000, 6000);
        wl.phase(main_n, 90, true, 0);
        wl.phase(main_n, 90, true, 0);
        wl.phase(main_n, 90, false, 300);
        assert_eq!(wl.s.frozen.len(), 2);
        let s_v = wl.s.clone();
        let live_v = wl.live.clone();
        knn_all_is(&s_v, &wl.store, &live_v, "before the merge");

        // The merge reads this version.
        let input = s_v.merge_input().unwrap();
        let store_v = wl.store.new_version();
        // Meanwhile a writer publishes another frozen graph (p), and a second writer forks from p.
        wl.phase(main_n, 30, true, 0);
        let s_p = wl.s.clone();
        let live_p = wl.live.clone();
        let store_p = wl.store.new_version();
        wl.phase(main_n, 30, true, 0);
        assert_eq!(wl.s.frozen.len(), 4);

        let (main2, st) = merge(&input, &store_v, threads, bug);
        println!("merge: {st:?}");
        // main' holds exactly the live ids of main and the consumed graphs, at the read version.
        let in_main_or_consumed = |x: &u64| {
            *x < main_n || input.consumed.iter().any(|g| g.recs.contains(*x as u32))
        };
        let want: std::collections::BTreeSet<u64> =
            live_v.iter().copied().filter(in_main_or_consumed).filter(|x| {
                // a newer record in W (not consumed) hides it in readers; main' may hold it or not
                !s_v.w.recs.contains(*x as u32) || input.consumed.iter().any(|g| g.recs.contains(*x as u32))
                    || *x < main_n
            }).collect();
        let have: std::collections::BTreeSet<u64> = main2.recs.ids().map(u64::from).collect();
        // Every id main' holds is live at the read version unless W holds a newer record of it.
        let stale: Vec<u64> = have
            .iter()
            .copied()
            .filter(|x| !live_v.contains(x) && !s_v.w.recs.contains(*x as u32) && !s_v.w.dead.contains(*x as u32))
            .take(10)
            .collect();
        assert!(stale.is_empty(), "main' holds ids dead at the read version: {stale:?}");
        let lost: Vec<u64> = want
            .iter()
            .copied()
            .filter(|x| !have.contains(x) && !s_v.w.recs.contains(*x as u32) && !s_v.w.dead.contains(*x as u32))
            .take(10)
            .collect();
        assert!(lost.is_empty(), "main' lost live ids: {lost:?}");
        let unr = unreachable(&main2);
        assert!(unr.is_empty(), "{} of main' unreachable from its entry: {:?}", unr.len(), &unr[..unr.len().min(10)]);

        // Recall on the read version, before and after.
        let merged_v = s_v.install_merge(&input, Arc::new(main2.clone()), 0).unwrap();
        knn_all_is(&merged_v, &store_v, &live_v, "the read version, merged");
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let lv: Vec<u64> = live_v.iter().copied().collect();
        // Fewer graphs search fewer candidates at one efRuntime (W2: each graph gets its own L), so
        // the bar is also one graph built over the same live set, by sequential insert.
        let mut one = VectorSet::with(VectorParams::new(128, 32, 200, 10), 0, 0, true);
        one.build_main = true;
        one.build(&store_v, &lv);
        for ef in [10, 40, 100] {
            let before = recall10(&s_v, &store_v, &lv, &qs, ef);
            let after = recall10(&merged_v, &store_v, &lv, &qs, ef);
            let rebuilt = recall10(&one, &store_v, &lv, &qs, ef);
            println!(
                "recall@10 ef {ef}: before {before:.4} ({} graphs), after {after:.4} ({} graphs), one rebuilt graph {rebuilt:.4}",
                s_v.graphs(),
                merged_v.graphs()
            );
            assert!(after >= rebuilt - 0.005, "main' is worse than a rebuilt graph: {after} < {rebuilt}");
            if ef >= 40 {
                assert!(after >= before - 0.005, "recall fell: {before} -> {after}");
            }
        }

        // The publish over p (one frozen graph newer than the merge's read).
        let published = s_p
            .install_merge(&input, Arc::new(main2), bug)
            .expect("the merge fits p");
        knn_all_is(&published, &store_p, &live_p, "p, merged");
        // The second writer rebases, then publishes.
        let mut fork = wl.s.clone();
        assert!(fork.overtaken_by_merge(&published));
        fork.rebase_onto(&published, bug);
        assert!(
            Arc::ptr_eq(&fork.main, &published.main) && !fork.undoes_merge(&published),
            "the writer's version would undo the merge"
        );
        knn_all_is(&fork, &wl.store, &wl.live, "the rebased writer");
        assert_eq!(fork.frozen.len(), 2, "p's newer frozen graph and the writer's own");
        // A second merge on top finds the same live set.
        let input2 = fork.merge_input().unwrap();
        let (main3, _) = merge(&input2, &wl.store, threads, bug);
        assert!(unreachable(&main3).is_empty());
        let merged2 = fork.install_merge(&input2, Arc::new(main3), bug).unwrap();
        knn_all_is(&merged2, &wl.store, &wl.live, "after a second merge");
        assert!(merged2.frozen.is_empty() && merged2.merges == 2);
    }

    /// SPIKE MF: what an id's state in a fold's result must be: `next`'s if it has the id (a
    /// record or a tombstone), else `base`'s; live only if `store` (the fold's) still has its
    /// vector (one deleted since has a tombstone in a newer graph). Returns ids P gets wrong.
    fn fold_state_wrong(
        base: &VectorIndex,
        next: &VectorIndex,
        p: &VectorIndex,
        store: &AttributeStore,
    ) -> Vec<u32> {
        let mut ids: std::collections::BTreeSet<u32> = base.recs.ids().collect();
        ids.extend(base.dead.iter());
        ids.extend(next.recs.ids());
        ids.extend(next.dead.iter());
        ids.into_iter()
            .filter(|&x| {
                let in_next = next.recs.contains(x) || next.dead.contains(x);
                // A record taken from `next` needs its vector in the fold's store (one deleted since
                // is dead in P, and a newer graph has its tombstone); `base`'s are copied as they are.
                let want_live = if in_next {
                    next.contains(u64::from(x)) && store.vec_f32(u64::from(x), 0).is_some_and(|v| v.len() == 128)
                } else {
                    base.contains(u64::from(x))
                };
                // A dead id must still hide older graphs' records: a record or a tombstone in P.
                let hides = p.recs.contains(x) || p.dead.contains(x);
                // Newest wins: a live record taken from `next` over one `base` had is a new
                // insert (with the id's current vector), not `base`'s record kept.
                let stale = in_next && want_live && base.recs.contains(x) && p.links(x) == base.links(x);
                p.contains(u64::from(x)) != want_live || !hides || stale
            })
            .collect()
    }

    /// SPIKE MF: folding with deletes and rewrites, and the cap. Main (4,000 SIFT) plus frozen
    /// graphs of 300 with inserts, deletes, label removals, updates and reissues in each (main's
    /// ids, older graphs', W's own). A merge takes the first two graphs; the graphs frozen behind
    /// it are folded one at a time into P, with writes between the steps, a writer's fork rebased
    /// over a fold, then the merge published and a second merge taking P. At every step: KNN
    /// (k = all) is exactly the live set with no id from two graphs, each P holds the newest
    /// state of every id it covers, and each updated id's current vector finds it at distance 0.
    /// Then the cap (N = 2): W stays unfrozen, a waiting writer is held until a fold publishes.
    /// Sets the process-wide fold switches, so it is ignored by default: run it by name.
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn fold_with_deletes_rewrites_and_the_cap() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        let main_n = 4000u64;
        let mut wl = workload(main_n as usize, 300, 9000);
        wl.phase(main_n, 60, true, 0);
        wl.phase(main_n, 60, true, 0);
        assert_eq!(wl.s.frozen.len(), 2);
        // The merge takes these two.
        let input = wl.s.merge_input().unwrap();
        let store_v = wl.store.new_version();
        wl.s.merge_end_cell().store(input.end(), SeqCst);
        assert_eq!(wl.s.unfolded(), 0);
        for _ in 0..4 {
            wl.phase(main_n, 60, true, 0);
        }
        assert_eq!(wl.s.frozen.len(), 6);
        // The oldest of the four is the fold's base: three wait to be folded into it.
        assert_eq!(wl.s.unfolded(), 3);
        knn_all_is(&wl.s, &wl.store, &wl.live, "4 graphs behind the merge, unfolded");
        let mut steps = 0;
        let mut fork_checked = false;
        while let Some((base, nexts)) = wl.s.fold_input() {
            let next = Arc::clone(&nexts[0]);
            let (p, n, _, _) = fold_step(&base, &next, &wl.store);
            let wrong = fold_state_wrong(&base, &next, &p, &wl.store);
            if !wrong.is_empty() {
                for &x in wrong.iter().take(6) {
                    eprintln!(
                        "id {x}: base rec {} dead {} | next rec {} dead {} | p rec {} dead {} | store {} | base span {}",
                        base.recs.contains(x), base.dead.contains(x), next.recs.contains(x), next.dead.contains(x),
                        p.recs.contains(x), p.dead.contains(x), wl.store.vec_f32(u64::from(x), 0).is_some(), base.span
                    );
                }
            }
            assert!(wrong.is_empty(), "P's state is wrong for {} ids: {:?}", wrong.len(), &wrong[..wrong.len().min(10)]);
            assert_eq!(p.span, base.span + next.span);
            assert!(n > 0);
            let before = wl.s.clone();
            // A writer forks before the fold publishes, and freezes a graph of its own.
            let mut fork = if fork_checked { None } else { Some(wl.s.clone()) };
            let published = wl.s.install_fold(&base, std::slice::from_ref(&next), Arc::new(p)).expect("the fold fits");
            assert_eq!(published.folds, before.folds + 1);
            assert_eq!(published.frozen_span(), before.frozen_span());
            knn_all_is(&published, &wl.store, &wl.live, "after a fold step");
            if let Some(f) = fork.as_mut() {
                // The fork writes and freezes on the old list, then rebases onto the fold.
                std::mem::swap(&mut wl.s, f);
                wl.phase(main_n, 30, true, 0);
                std::mem::swap(&mut wl.s, f);
                let own = f.frozen.last().cloned().unwrap();
                assert!(f.overtaken_by_merge(&published));
                assert!(f.rebase_onto(&published, 0));
                assert!(!f.undoes_merge(&published));
                assert!(Arc::ptr_eq(f.frozen.last().unwrap(), &own), "the fork keeps its own graph");
                assert_eq!(f.frozen.len(), published.frozen.len() + 1);
                assert_eq!(f.frozen_span(), published.frozen_span() + 1);
                knn_all_is(f, &wl.store, &wl.live, "a fork rebased over a fold");
                wl.s = f.clone();
                fork_checked = true;
            } else {
                wl.s = published;
            }
            // More writes between the steps.
            wl.phase(main_n, 20, false, 50);
            knn_all_is(&wl.s, &wl.store, &wl.live, "writes after a fold step");
            steps += 1;
        }
        assert!(steps >= 4, "steps {steps}");
        assert!(fork_checked);
        let tail: Vec<u32> = wl.s.frozen.iter().map(|g| g.span).collect();
        println!("after {steps} fold steps: spans {tail:?}, W {}", wl.s.w.live());
        // Each updated id's current vector finds it at distance 0, and nothing else at that id.
        let mut s1 = wl.s.clone();
        s1.params.ef_runtime = 200;
        let mut checked = 0;
        for &id in wl.live.iter().filter(|&&x| x >= main_n).step_by(37).take(60) {
            let v = wl.store.vec_f32(id, 0).unwrap().to_vec();
            let got = s1.query(&wl.store, &v, 5);
            assert!(got.iter().any(|&(x, d)| x == id && d == 0.0), "id {id}: {got:?}");
            checked += 1;
        }
        assert!(checked > 20);
        // The merge publishes (it took the first two graphs); then a second merge takes P.
        let (main2, _) = merge(&input, &store_v, 4, 0);
        assert!(unreachable(&main2).is_empty());
        wl.s.merge_end_cell().store(0, SeqCst);
        let merged = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits the folded list");
        assert_eq!(merged.merged, 2);
        knn_all_is(&merged, &wl.store, &wl.live, "the first merge published over the folds");
        let input2 = merged.merge_input().unwrap();
        assert!(input2.consumed[0].span >= 2, "the second merge takes P");
        let span_all = merged.frozen_span();
        let (main3, _) = merge(&input2, &wl.store, 4, 0);
        assert!(unreachable(&main3).is_empty());
        let merged2 = merged.install_merge(&input2, Arc::new(main3), 0).unwrap();
        assert_eq!(merged2.merged, 2 + span_all);
        assert!(merged2.frozen.is_empty());
        knn_all_is(&merged2, &wl.store, &wl.live, "the second merge, which took P");
        wl.s = merged2;

        // The cap, N = 2: a merge runs (taking nothing new), a base and two graphs wait.
        fc::CAP.store(2, SeqCst);
        wl.phase(main_n, 0, true, 0);
        let input3 = wl.s.merge_input().unwrap();
        wl.s.merge_end_cell().store(input3.end(), SeqCst);
        wl.phase(main_n, 0, true, 0);
        wl.phase(main_n, 0, true, 0);
        assert_eq!(wl.s.unfolded(), 1);
        assert!(!wl.s.capped());
        wl.phase(main_n, 0, true, 0);
        assert_eq!(wl.s.unfolded(), 2);
        let frozen_n = wl.s.frozen.len();
        let skips0 = fc::C[fc::CAP_SKIPS].load(SeqCst);
        while wl.s.w_entries() < 300 + 10 {
            wl.insert();
        }
        assert_eq!(wl.s.frozen.len(), frozen_n, "W froze past the cap");
        assert!(fc::C[fc::CAP_SKIPS].load(SeqCst) > skips0);
        assert!(wl.s.capped());
        let published = std::sync::Mutex::new(wl.s.clone());
        let (base, nexts) = wl.s.fold_input().unwrap();
        let next = Arc::clone(&nexts[0]);
        let released = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                let ns = fc::wait_while(|| published.lock().unwrap().capped());
                released.store(true, SeqCst);
                ns
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(!released.load(SeqCst), "the writer was not held");
            let (p, _, _, _) = fold_step(&base, &next, &wl.store);
            let s2 = published.lock().unwrap().install_fold(&base, std::slice::from_ref(&next), Arc::new(p)).unwrap();
            assert!(!s2.capped());
            *published.lock().unwrap() = s2;
            fc::notify();
            let ns = h.join().unwrap();
            assert!(ns >= 100_000_000, "held {ns} ns");
            assert!(released.load(SeqCst));
        });
        wl.s = published.into_inner().unwrap();
        knn_all_is(&wl.s, &wl.store, &wl.live, "after the capped fold");
        // The next write freezes the over-full W.
        let n = wl.s.frozen.len();
        wl.insert();
        assert_eq!(wl.s.frozen.len(), n + 1, "W did not freeze once released");
        knn_all_is(&wl.s, &wl.store, &wl.live, "after the release");
        fc::CAP.store(0, SeqCst);
        fc::ON.store(0, SeqCst);
    }

    /// SPIKE WC: P's state per id after a many-graph fold: the newest graph holding the id (a
    /// record or a tombstone) decides; a live record needs its vector in the store; a dead id
    /// still hides older graphs' records.
    fn fold_many_wrong(
        all: &[&VectorIndex],
        p: &VectorIndex,
        store: &AttributeStore,
    ) -> Vec<u32> {
        let mut ids: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for g in all {
            ids.extend(g.recs.ids());
            ids.extend(g.dead.iter());
        }
        ids.into_iter()
            .filter(|&x| {
                let g = all.iter().rev().find(|g| g.recs.contains(x) || g.dead.contains(x)).unwrap();
                let want_live = g.contains(u64::from(x))
                    && store.vec_f32(u64::from(x), 0).is_some_and(|v| v.len() == 128);
                let hides = p.recs.contains(x) || p.dead.contains(x);
                p.contains(u64::from(x)) != want_live || !hides
            })
            .collect()
    }

    /// SPIKE WC (design B): W freezes at F entries and at the end of every write. A write of
    /// 7,000 makes two graphs (4,096 and 2,904); a write of one, one graph of one; W is empty
    /// after every write. The next merge takes only the first graph once it has F entries, and
    /// the fold folds the graphs behind it. Single-entry writes (inserts, deletes, label removals,
    /// updates, reissues) pile up behind the merge until the cap (more than 64 graphs) holds
    /// writes; one fold step takes them all, P holds each id's newest state, KNN(k = all) is the
    /// live set before and after, and a writer's fork rebases over it. Then P starts from the
    /// largest graph when the base is a lone graph, with older graphs folded in under it (planted
    /// bug 4 lets them override it); the merge takes P alone once P reaches F; the vector bound
    /// holds a writer until a fold publishes. Run by name (process-wide switches).
    #[test]
    #[ignore = "sets the process-wide fold switches"]
    #[allow(clippy::too_many_lines)]
    fn per_commit_freezes_folds_many_and_caps() {
        use std::sync::atomic::Ordering::SeqCst;
        fc::ON.store(1, SeqCst);
        fc::CAP.store(0, SeqCst);
        wc::ON.store(1, SeqCst);
        wc::GRAPHS.store(64, SeqCst);
        wc::VECS.store(16384, SeqCst);
        wc::DRAIN.store(false, SeqCst);
        mw::TOMBS.store(1, SeqCst);
        let main_n = 4000u64;
        let mut wl = workload(main_n as usize, 4096, 16000);
        let batch = |wl: &mut Wl, n: usize, label_off: &[u64], updates: &[u64]| -> Vec<u64> {
            let mut ch = vec![];
            let mut ids = vec![];
            for _ in 0..n {
                let id = wl.next_id;
                wl.next_id += 1;
                let v = wl.vector();
                put_vec(&mut wl.store, id, &v);
                ch.push((id, true));
                ids.push(id);
            }
            for &id in updates {
                let v = wl.vector();
                put_vec(&mut wl.store, id, &v);
                ch.push((id, false));
                ch.push((id, true));
            }
            for &id in label_off {
                ch.push((id, false));
                wl.live.remove(&id);
                wl.out.push(id);
            }
            wl.s.apply(&mut ch, &wl.store);
            wl.live.extend(&ids);
            ids
        };

        // 1. A write of 7,000: two graphs, 4,096 and 2,904. W is empty.
        let big = batch(&mut wl, 7000, &[], &[]);
        let sizes: Vec<(u64, u64, u32)> = wl.s.frozen.iter().map(|g| (g.live(), g.dead_count(), g.span)).collect();
        assert_eq!(wl.s.frozen.len(), 2, "graphs (live, dead, span): {sizes:?}");
        assert_eq!((wl.s.frozen[0].live(), wl.s.frozen[1].live()), (4096, 2904));
        assert_eq!(wl.s.w_entries(), 0);
        knn_all_is(&wl.s, &wl.store, &wl.live, "a 7,000 write");
        // The first graph has F entries: the next merge takes it alone; nothing to fold yet.
        assert!(wl.s.wants_merge());
        let input = wl.s.merge_input().unwrap();
        assert_eq!(input.consumed.len(), 1);
        assert!(Arc::ptr_eq(&input.consumed[0], &wl.s.frozen[0]));
        assert!(wl.s.fold_input().is_none());
        assert_eq!(wl.s.unfolded(), 0);
        let store_v = wl.store.new_version();
        wl.s.merge_end_cell().store(input.end(), SeqCst);
        assert!(!wl.s.wants_merge(), "a merge runs");

        // 2. A one-vector write: one graph of one.
        let n0 = wl.s.frozen.len();
        wl.insert();
        assert_eq!(wl.s.frozen.len(), n0 + 1);
        assert_eq!(wl.s.frozen.last().unwrap().live(), 1);
        assert_eq!(wl.s.w_entries(), 0);
        // Single-entry writes of every kind, over main, the big write and themselves.
        let mut k = 0;
        while wl.s.unfolded() <= 64 {
            let before = wl.s.frozen.len();
            match k % 6 {
                0 | 1 => {
                    wl.insert();
                }
                2 => {
                    let id = wl.pick(0, main_n);
                    wl.delete(id);
                }
                3 => {
                    let id = wl.pick(big[0], big[6999] + 1);
                    wl.remove_label(id);
                }
                4 => {
                    let id = wl.pick(big[0], wl.next_id);
                    wl.update(id);
                }
                _ => {
                    let id = wl.pick(0, wl.next_id);
                    wl.reissue(id);
                    wl.add_label();
                }
            }
            assert!(wl.s.frozen.len() > before, "write {k} froze nothing");
            assert_eq!(wl.s.w_entries(), 0, "write {k} left W non-empty");
            assert!(wl.s.capped() == (wl.s.unfolded() > 64), "cap at {} graphs", wl.s.unfolded());
            k += 1;
        }
        assert!(wl.s.capped());
        knn_all_is(&wl.s, &wl.store, &wl.live, "65 graphs waiting to be folded");

        // 3. One fold step takes them all; P is published once.
        let (base, nexts) = wl.s.fold_input().unwrap();
        assert!(Arc::ptr_eq(&base, &wl.s.frozen[1]), "the base is the graph behind the merge");
        assert_eq!(nexts.len(), wl.s.unfolded());
        let (p, _, _, _) = fold_many(&base, &nexts, &wl.store);
        let all: Vec<&VectorIndex> = std::iter::once(base.as_ref()).chain(nexts.iter().map(AsRef::as_ref)).collect();
        let wrong = fold_many_wrong(&all, &p, &wl.store);
        assert!(wrong.is_empty(), "P is wrong for {} ids: {:?}", wrong.len(), &wrong[..wrong.len().min(10)]);
        assert_eq!(p.span as usize, 1 + nexts.len());
        let mut fork = wl.s.clone();
        let published = wl.s.install_fold(&base, &nexts, Arc::new(p)).expect("the fold fits");
        assert_eq!(published.frozen.len(), 2);
        assert_eq!(published.frozen_span(), wl.s.frozen_span());
        assert!(!published.capped());
        knn_all_is(&published, &wl.store, &wl.live, "after one fold of 65 graphs");
        // A writer forked before the fold writes one graph, then rebases over the fold.
        std::mem::swap(&mut wl.s, &mut fork);
        wl.insert();
        std::mem::swap(&mut wl.s, &mut fork);
        let own = fork.frozen.last().cloned().unwrap();
        assert!(fork.rebase_onto(&published, 0));
        assert!(Arc::ptr_eq(fork.frozen.last().unwrap(), &own), "the fork keeps its own graph");
        assert_eq!(fork.frozen.len(), 3);
        knn_all_is(&fork, &wl.store, &wl.live, "a fork rebased over the fold");
        wl.s = fork;

        // 4. The merge publishes: it took the first graph only, P stays.
        let (main2, _) = merge(&input, &store_v, 4, 0);
        wl.s.merge_end_cell().store(0, SeqCst);
        let merged = wl.s.install_merge(&input, Arc::new(main2), 0).expect("the merge fits");
        assert_eq!(merged.merged, 1);
        assert!(merged.frozen[0].span > 1, "P is first");
        knn_all_is(&merged, &wl.store, &wl.live, "the merge of the first graph");
        wl.s = merged;
        // Fold the graph behind P, then P is under F: no merge.
        while let Some((b, n)) = wl.s.fold_input() {
            let (p, _, _, _) = fold_many(&b, &n, &wl.store);
            wl.s = wl.s.install_fold(&b, &n, Arc::new(p)).unwrap();
        }
        assert_eq!(wl.s.frozen.len(), 1);
        assert!(VectorSet::entries_of(&wl.s.frozen[0]) < 4096);
        assert!(!wl.s.wants_merge());

        // 5. P from the largest graph: a merge takes P; behind it a lone graph, a write of 600
        // with label removals and updates of the lone graphs' ids, then lone writes on top.
        let input2 = wl.s.merge_input().unwrap();
        let store_v2 = wl.store.new_version();
        wl.s.merge_end_cell().store(input2.end(), SeqCst);
        let lone: Vec<u64> = (0..6).map(|_| wl.insert()).collect();
        assert_eq!(wl.s.unfolded(), 5);
        let _ = batch(&mut wl, 600, &lone[..3], &lone[3..]);
        for _ in 0..4 {
            let id = wl.pick(lone[0], wl.next_id);
            wl.update(id);
        }
        let (base, nexts) = wl.s.fold_input().unwrap();
        assert_eq!(base.span, 1);
        let (p, _, _, _) = fold_many(&base, &nexts, &wl.store);
        let all: Vec<&VectorIndex> = std::iter::once(base.as_ref()).chain(nexts.iter().map(AsRef::as_ref)).collect();
        let wrong = fold_many_wrong(&all, &p, &wl.store);
        assert!(wrong.is_empty(), "P from the largest is wrong for {} ids: {:?}", wrong.len(), &wrong[..wrong.len().min(10)]);
        wl.s = wl.s.install_fold(&base, &nexts, Arc::new(p)).unwrap();
        knn_all_is(&wl.s, &wl.store, &wl.live, "P started from the largest graph");
        let (main3, _) = merge(&input2, &store_v2, 4, 0);
        wl.s.merge_end_cell().store(0, SeqCst);
        wl.s = wl.s.install_merge(&input2, Arc::new(main3), 0).unwrap();
        knn_all_is(&wl.s, &wl.store, &wl.live, "the merge of P");

        // 6. P grows to F behind no merge: then the merge takes P alone, and a write behind it
        // starts the next P.
        while !wl.s.wants_merge() {
            let _ = batch(&mut wl, 900, &[], &[]);
            while let Some((b, n)) = wl.s.fold_input() {
                let (p, _, _, _) = fold_many(&b, &n, &wl.store);
                wl.s = wl.s.install_fold(&b, &n, Arc::new(p)).unwrap();
            }
        }
        assert!(VectorSet::entries_of(&wl.s.frozen[0]) >= 4096);
        let _ = batch(&mut wl, 10, &[], &[]);
        let _ = batch(&mut wl, 10, &[], &[]);
        let (b, n) = wl.s.fold_input().unwrap();
        assert!(Arc::ptr_eq(&b, &wl.s.frozen[1]), "the fold leaves the ready P to the merge");
        assert_eq!(n.len(), 1);
        assert_eq!(wl.s.merge_input().unwrap().consumed.len(), 1);

        // 7. The vector bound: more than 1,000 entries waiting holds a writer until a fold.
        wc::VECS.store(1000, SeqCst);
        let input4 = wl.s.merge_input().unwrap();
        wl.s.merge_end_cell().store(input4.end(), SeqCst);
        let _ = batch(&mut wl, 600, &[], &[]);
        assert!(!wl.s.capped());
        let _ = batch(&mut wl, 600, &[], &[]);
        assert!(wl.s.unfolded() <= 3 && wl.s.unfolded_vecs() > 1000);
        assert!(wl.s.capped());
        let published = std::sync::Mutex::new(wl.s.clone());
        let (base, nexts) = wl.s.fold_input().unwrap();
        let released = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                let ns = fc::wait_while(|| published.lock().unwrap().capped());
                released.store(true, SeqCst);
                ns
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(!released.load(SeqCst), "the writer was not held");
            let (p, _, _, _) = fold_many(&base, &nexts, &wl.store);
            let s2 = published.lock().unwrap().install_fold(&base, &nexts, Arc::new(p)).unwrap();
            assert!(!s2.capped());
            *published.lock().unwrap() = s2;
            fc::notify();
            let ns = h.join().unwrap();
            assert!(ns >= 100_000_000, "held {ns} ns");
        });
        wl.s = published.into_inner().unwrap();
        knn_all_is(&wl.s, &wl.store, &wl.live, "after the capped fold");
        wl.s.merge_end_cell().store(0, SeqCst);
        wc::VECS.store(16384, SeqCst);

        // 8. PFREEZE: every full graph behind the running merge waits as it is; the fold's base
        // is the first one under F, and a step on it publishes after the next merge takes the
        // next full graph. (B2's first build checked only the first graph behind the merge: its
        // base here was the second full graph.)
        wc::PFREEZE.store(1, SeqCst);
        let mut wl = workload(2000, 4096, 13000);
        let _ = batch(&mut wl, 4096, &[], &[]);
        assert!(wl.s.wants_merge());
        let input5 = wl.s.merge_input().unwrap();
        wl.s.merge_end_cell().store(input5.end(), SeqCst);
        let store5 = wl.store.new_version();
        for _ in 0..2 {
            let _ = batch(&mut wl, 4096, &[], &[]);
        }
        let _ = batch(&mut wl, 10, &[], &[]);
        let _ = batch(&mut wl, 10, &[], &[]);
        let full: Vec<bool> = wl.s.frozen.iter().map(|g| VectorSet::entries_of(g) >= 4096).collect();
        assert_eq!(full, vec![true, true, true, false, false]);
        let (b, n) = wl.s.fold_input().unwrap();
        assert!(Arc::ptr_eq(&b, &wl.s.frozen[3]), "the base is the first graph under F");
        assert_eq!(n.len(), 1);
        let (p, _, _, _) = fold_many(&b, &n, &wl.store);
        // Meanwhile the merge publishes and the next merge takes the next full graph.
        let (main5, _) = merge(&input5, &store5, 4, 0);
        wl.s.merge_end_cell().store(0, SeqCst);
        wl.s = wl.s.install_merge(&input5, Arc::new(main5), 0).unwrap();
        let input6 = wl.s.merge_input().unwrap();
        assert_eq!(input6.consumed.len(), 1);
        assert!(VectorSet::entries_of(&input6.consumed[0]) >= 4096);
        wl.s.merge_end_cell().store(input6.end(), SeqCst);
        wl.s = wl.s.install_fold(&b, &n, Arc::new(p)).expect("the step still fits");
        assert_eq!(wl.s.frozen.len(), 3);
        knn_all_is(&wl.s, &wl.store, &wl.live, "PFREEZE: a step published over the next merge");
        wl.s.merge_end_cell().store(0, SeqCst);
        wc::PFREEZE.store(0, SeqCst);
        wc::ON.store(0, SeqCst);
        fc::ON.store(0, SeqCst);
    }

    /// SPIKE W4: a delete-heavy merge on a sparse graph (M 4, so R 8): 40% of main's 3,000 SIFT
    /// nodes tombstoned in one frozen graph (deleted or label removed), plus 200 inserts. Every
    /// node of main' must be reachable from its entry, KNN(k = all) must be the live set, and
    /// recall@10 no worse than one graph rebuilt over the live set. `W4_BUG` as above.
    #[test]
    fn merge_after_heavy_deletes_on_a_sparse_graph() {
        let bug: u8 = std::env::var("W4_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let threads: usize = std::env::var("W4_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let main_n = 3000u64;
        let mut wl = workload_m(main_n as usize, 200, 1000, 4);
        for i in 0..1200 {
            let id = wl.pick(0, main_n);
            if i % 2 == 0 { wl.delete(id) } else { wl.remove_label(id) }
        }
        while wl.s.frozen.is_empty() {
            wl.insert();
        }
        let input = wl.s.merge_input().unwrap();
        let (main2, st) = merge(&input, &wl.store, threads, bug);
        println!("merge: {st:?}");
        let unr = unreachable(&main2);
        let merged = wl.s.install_merge(&input, Arc::new(main2), bug).unwrap();
        let lv: Vec<u64> = wl.live.iter().copied().collect();
        let mut one = VectorSet::with(VectorParams::new(128, 4, 200, 10), 0, 0, true);
        one.build_main = true;
        one.build(&wl.store, &lv);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let mut fell = vec![];
        for ef in [10, 40] {
            let before = recall10(&wl.s, &wl.store, &lv, &qs, ef);
            let after = recall10(&merged, &wl.store, &lv, &qs, ef);
            let rebuilt = recall10(&one, &wl.store, &lv, &qs, ef);
            println!("recall@10 ef {ef}: before {before:.4}, after {after:.4}, one rebuilt graph {rebuilt:.4}");
            if after < rebuilt - 0.02 {
                fell.push((ef, after, rebuilt));
            }
        }
        assert!(unr.is_empty(), "{} of main' unreachable from its entry", unr.len());
        knn_all_is(&merged, &wl.store, &wl.live, "merged");
        assert!(fell.is_empty(), "main' worse than a rebuilt graph: {fell:?}");
    }

    /// SPIKE W4: random churn (create with the lowest free id, update, delete, label removal and
    /// re-addition) on 16-d random vectors, F 12, a merge read whenever two graphs are frozen and
    /// published `W4_LAG` (default 5) operations later over whatever was published meanwhile.
    /// After every operation KNN(k = all) must be the live set. Prints where a missing node's
    /// newest record is.
    #[test]
    fn churn_with_merges_keeps_every_live_node() {
        let d = 16;
        let lag: usize = std::env::var("W4_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let m: usize = std::env::var("W4_M").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        let mut store = AttributeStore::new();
        put(&mut store, 0..150, d);
        let mut s = VectorSet::with(VectorParams::new(d, m, 32, 400), 0, 12, true);
        s.build_main = true;
        s.build(&store, &(0..150).collect::<Vec<_>>());
        let mut live: std::collections::BTreeSet<u64> = (0..150).collect();
        let mut out: Vec<u64> = vec![];
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut seq = 20_000_000u64;
        let mut pending: Option<(usize, MergeInput, AttributeStore)> = None;
        let mut merges = 0;
        let rebase = std::env::var("W4_REBASE").is_ok_and(|v| v == "1");
        let mut rebases = 0;
        for step in 0..6000usize {
            // The version this step's writer forked from.
            let prev = s.clone();
            let op = next() % 6;
            let n_all = live.len() + out.len();
            if op == 0 && n_all < 250 || live.len() < 20 {
                let id = (0..).find(|i| !live.contains(i) && !out.contains(i)).unwrap();
                seq += 1;
                put_vec(&mut store, id, &vector(seq, d));
                s.apply(&mut vec![(id, true)], &store);
                live.insert(id);
            } else if op <= 2 {
                let v: Vec<u64> = live.iter().copied().collect();
                let id = v[(next() % v.len() as u64) as usize];
                seq += 1;
                put_vec(&mut store, id, &vector(seq, d));
                s.apply(&mut vec![(id, false), (id, true)], &store);
            } else if op == 3 {
                let v: Vec<u64> = live.iter().copied().collect();
                let id = v[(next() % v.len() as u64) as usize];
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                s.apply(&mut vec![(id, false)], &store);
                store.remove_all(&gone);
                live.remove(&id);
            } else if op == 4 {
                let v: Vec<u64> = live.iter().copied().collect();
                let id = v[(next() % v.len() as u64) as usize];
                s.apply(&mut vec![(id, false)], &store);
                live.remove(&id);
                out.push(id);
            } else if let Some(id) = out.pop() {
                s.apply(&mut vec![(id, true)], &store);
                live.insert(id);
            }
            if pending.is_none() && s.frozen.len() >= 2 {
                pending = Some((step, s.merge_input().unwrap(), store.new_version()));
            }
            if pending.as_ref().is_some_and(|p| step >= p.0 + lag) {
                let (_, input, st_r) = pending.take().unwrap();
                let (main2, _) = merge(&input, &st_r, 2, 0);
                if rebase && input.consumed.iter().zip(prev.frozen.iter()).all(|(a, b)| Arc::ptr_eq(a, b)) {
                    // The merge publishes over the writer's base; the writer rebases onto it.
                    let published = prev.install_merge(&input, Arc::new(main2), 0).expect("fits");
                    assert!(s.rebase_onto(&published, 0));
                    rebases += 1;
                } else {
                    s = s.install_merge(&input, Arc::new(main2), 0).expect("fits");
                }
                merges += 1;
            }
            let mut q = s.clone();
            q.params.ef_runtime = 400;
            let got: std::collections::BTreeSet<u64> =
                q.query(&store, &[0.5f32; 16], 400).iter().map(|x| x.0).collect();
            if got != live {
                let missing: Vec<u64> = live.difference(&got).copied().collect();
                let extra: Vec<u64> = got.difference(&live).copied().collect();
                for &x in &missing {
                    let x32 = x as u32;
                    let gs: Vec<String> = std::iter::once(("main", &s.main))
                        .chain(s.frozen.iter().map(|g| ("frozen", g)))
                        .chain(std::iter::once(("W", &s.w)))
                        .enumerate()
                        .map(|(i, (n, g))| format!("{i}:{n} rec={} dead={} ghost={} entry={} live={} recs={}", g.recs.contains(x32), g.dead.contains(x32), g.ghosts.contains(x32), g.entry, g.live, g.recs.count))
                        .collect();
                    println!("step {step}: missing {x}: {gs:?}");
                }
                panic!("step {step} (merges {merges}): missing {missing:?} extra {extra:?}");
            }
        }
        println!("merges {merges}, rebases {rebases}");
    }

    /// SPIKE W4: the merge's cost. Main of 64k SIFT, 2 frozen graphs of 4,000 new vectors, 0% and
    /// 5% of main tombstoned (half in each frozen graph); merge at 1 and 4 threads. One JSON line
    /// per cell. `cargo test --release ... merge_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement"]
    fn merge_cost() {
        let main_n = 64_000usize;
        let base = workload(main_n, 4000, 12_000);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        for tomb in [0usize, 5] {
            let mut wl = Wl {
                s: base.s.clone(),
                store: base.store.new_version(),
                live: base.live.clone(),
                out: vec![],
                pool: base.pool.clone(),
                fresh: 0,
                next_id: main_n as u64,
                rng: 0x9E37_79B9_7F4A_7C15,
            };
            let dels = main_n * tomb / 100 / 2;
            for _ in 0..2 {
                let k = wl.s.frozen.len();
                for _ in 0..dels {
                    let id = wl.pick(0, main_n as u64);
                    wl.delete(id);
                }
                while wl.s.frozen.len() == k {
                    wl.insert();
                }
            }
            let lv: Vec<u64> = wl.live.iter().copied().collect();
            let input = wl.s.merge_input().unwrap();
            let evals = || w1::C[w1::Q_DIST].load(std::sync::atomic::Ordering::Relaxed);
            let e0 = evals();
            let r_before = recall10(&wl.s, &wl.store, &lv, &qs, 10);
            let ev_before = (evals() - e0) / qs.len() as u64;
            let r_before40 = recall10(&wl.s, &wl.store, &lv, &qs, 40);
            // The bar: one graph built over the same live set by sequential insert.
            let mut one = VectorSet::with(VectorParams::new(128, 32, 200, 10), 0, 0, true);
            one.build_main = true;
            one.build(&wl.store, &lv);
            let e0 = evals();
            let r_one = recall10(&one, &wl.store, &lv, &qs, 10);
            let ev_one = (evals() - e0) / qs.len() as u64;
            let r_one40 = recall10(&one, &wl.store, &lv, &qs, 40);
            for threads in [1usize, 4] {
                let (main2, st) = merge(&input, &wl.store, threads, 0);
                let unr = unreachable(&main2).len();
                let merged = wl.s.install_merge(&input, Arc::new(main2), 0).unwrap();
                let e0 = evals();
                let r_after = recall10(&merged, &wl.store, &lv, &qs, 10);
                let ev_after = (evals() - e0) / qs.len() as u64;
                let r_after40 = recall10(&merged, &wl.store, &lv, &qs, 40);
                println!(
                    "{{\"tomb_pct\":{tomb},\"threads\":{threads},\"main\":{main_n},\"frozen\":[{},{}],\"live\":{},\"wall_ms\":{:.1},\"cpu_ms\":{:.1},\"delete_ms\":{:.1},\"delete_cpu_ms\":{:.1},\"search_ms\":{:.1},\"search_cpu_ms\":{:.1},\"back_ms\":{:.1},\"apply_ms\":{:.1},\"entry_ms\":{:.1},\"deleted\":{},\"inserted\":{},\"repruned\":{},\"no_room\":{},\"stranded\":{},\"rescued\":{},\"lost\":{},\"rounds\":{},\"blocks_copied\":{},\"blocks_total\":{},\"unreachable\":{unr},\"recall10_ef10_before_after_rebuilt\":[{r_before:.4},{r_after:.4},{r_one:.4}],\"recall10_ef40_before_after_rebuilt\":[{r_before40:.4},{r_after40:.4},{r_one40:.4}],\"dist_evals_per_q_ef10_before_after_rebuilt\":[{ev_before},{ev_after},{ev_one}]}}",
                    input.consumed[0].live(), input.consumed[1].live(), lv.len(),
                    st.ns_total as f64 / 1e6, st.cpu_total as f64 / 1e6,
                    st.ns_delete as f64 / 1e6, st.cpu_delete as f64 / 1e6,
                    st.ns_search as f64 / 1e6, st.cpu_search as f64 / 1e6,
                    st.ns_back as f64 / 1e6, st.ns_apply as f64 / 1e6, st.ns_entry as f64 / 1e6,
                    st.deleted, st.inserted, st.repruned, st.no_room, st.stranded, st.rescued, st.lost,
                    st.rounds, st.blocks_copied, st.blocks_total,
                );
            }
        }
    }

    /// SPIKE MR: the merge's insert rounds, as built and capped (`mr::OVERRIDE`). Main of `MR_MAIN`
    /// (default 100,000) of SIFT1M's first vectors (`MR_BASE`, raw f32), built by the CREATE INDEX
    /// path (`build_main`, 4 threads, batched); then the next `MR_NEW` (default 100,000) inserted one
    /// at a time into W, F `MR_F` (5,000), frozen as W freezes them (run with
    /// `FALKORDB_VECTOR_W_LBUILD=64` for L_build = R). Per thread count (`MR_THREADS`) and arm
    /// (`MR_ARMS`, round fractions, 0 = as built): one merge of every frozen graph into main.
    /// Recall@10 at ef 10 / 40 / 100 over the 1,000 queries against exact truth over the live set,
    /// for main' and for a fresh build of the same live set by the same CREATE INDEX path.
    /// One JSON line per cell.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn merge_rounds() {
        use std::io::{Read, Seek, SeekFrom};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("MR_MAIN", "100000").parse().unwrap();
        let new_n: usize = env("MR_NEW", "100000").parse().unwrap();
        let f: usize = env("MR_F", "5000").parse().unwrap();
        let arms: Vec<f64> = env("MR_ARMS", "0,0.02").split(',').map(|x| x.parse().unwrap()).collect();
        let threads: Vec<usize> = env("MR_THREADS", "4").split(',').map(|x| x.parse().unwrap()).collect();
        let base = env(
            "MR_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let n = main_n + new_n;
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        fh.seek(SeekFrom::Start(0)).unwrap();
        let mut buf = vec![0u8; n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let all: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..n as u64).collect();
        for (c, vs) in ids.chunks(4096).zip(all.chunks(4096)) {
            put_rows(&mut store, c, vs);
        }
        drop(all);
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let mut s = VectorSet::with(params.clone(), 0, f, true);
        s.build_main = true;
        let (m, _) = build_main(params.clone(), 0, &store, &ids[..main_n], 4, true);
        s.main = Arc::new(m);
        eprintln!("MR main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        for &id in &ids[main_n..] {
            s.apply(&mut vec![(id, true)], &store);
        }
        eprintln!(
            "MR {new_n} into W {:.1}s: frozen {}, W live {}, W l_build {}",
            t.elapsed().as_secs_f64(),
            s.frozen.len(),
            s.w.live(),
            s.w.params.l_build
        );
        // The live set the merge leaves in main': main and the frozen graphs (W, if any, stays).
        let live: Vec<u64> = ids[..main_n + s.frozen.len() * f].to_vec();
        let mut merged_only = VectorSet::with(params.clone(), 0, 0, true);
        merged_only.build_main = true;
        let truth = truth10(&store, &live, &qs, 8);
        let input = s.merge_input().unwrap();
        let t = std::time::Instant::now();
        let (fresh, _) = build_main(params.clone(), 0, &store, &live, 4, true);
        eprintln!("MR fresh build {} {:.1}s", live.len(), t.elapsed().as_secs_f64());
        merged_only.main = Arc::new(fresh);
        let efs = [10usize, 40, 100];
        let fr: Vec<(f64, u64)> = efs.iter().map(|&ef| recall_ev(&merged_only, &store, &qs, &truth, ef)).collect();
        let mut before = s.clone();
        before.w = Arc::new(VectorIndex::new(params.clone(), 0));
        let bf: (f64, u64) = recall_ev(&before, &store, &qs, &truth, 10);
        for &th in &threads {
            for &a in &arms {
                mr::OVERRIDE.store(a.to_bits(), std::sync::atomic::Ordering::Relaxed);
                let (main2, st) = merge(&input, &store, th, 0);
                let unr = unreachable(&main2).len();
                let merged = s.install_merge(&input, Arc::new(main2), 0).unwrap();
                let mut merged = merged;
                merged.w = Arc::new(VectorIndex::new(params.clone(), 0));
                let rs: Vec<(f64, u64)> = efs.iter().map(|&ef| recall_ev(&merged, &store, &qs, &truth, ef)).collect();
                println!(
                    "{{\"main\":{main_n},\"new\":{},\"frozen\":{},\"threads\":{th},\"frac\":{a},\"rounds\":{},\"inserted\":{},\"merge_dist\":{},\"merge_cpu_ms\":{:.0},\"merge_wall_ms\":{:.0},\"search_cpu_ms\":{:.0},\"back_ms\":{:.0},\"walk_ms\":{:.0},\"stranded\":{},\"rescued\":{},\"lost\":{},\"unreachable\":{unr},\"recall_ef10_40_100\":[{:.4},{:.4},{:.4}],\"dist_per_q_ef10_40_100\":[{},{},{}],\"fresh_recall_ef10_40_100\":[{:.4},{:.4},{:.4}],\"fresh_dist_per_q_ef10_40_100\":[{},{},{}],\"before_recall_ef10\":{:.4},\"before_dist_per_q_ef10\":{}}}",
                    live.len() - main_n, input.consumed.len(),
                    st.rounds, st.inserted, st.dist_total,
                    st.cpu_total as f64 / 1e6, st.ns_total as f64 / 1e6, st.cpu_search as f64 / 1e6,
                    st.ns_back as f64 / 1e6, st.ns_walk as f64 / 1e6,
                    st.stranded, st.rescued, st.lost,
                    rs[0].0, rs[1].0, rs[2].0, rs[0].1, rs[1].1, rs[2].1,
                    fr[0].0, fr[1].0, fr[2].0, fr[0].1, fr[1].1, fr[2].1,
                    bf.0, bf.1,
                );
            }
        }
        mr::OVERRIDE.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }

    /// SPIKE J1: one cell per ef and arm over `s` (the backlog state): recall@10, distances and
    /// dead-state lookups per query, wall and thread CPU µs per query (one thread, the queries in
    /// order), and graphs with a node expanded per query (A: every non-empty graph; D: not
    /// measured, -1). One JSON line per cell.
    #[allow(clippy::too_many_arguments)]
    fn j1_cells(
        work: &str,
        frozen: usize,
        s: &VectorSet,
        store: &AttributeStore,
        qs: &[Vec<f32>],
        truth: &[Vec<u64>],
        efs: &[usize],
        arms: &str,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        let nonempty = s.j1_list().iter().filter(|g| g.entry != EMPTY).count();
        for &ef in efs {
            for arm in arms.chars() {
                let mut s = s.clone();
                s.params.ef_runtime = ef;
                let e0 = w1::C[w1::Q_DIST].load(Relaxed);
                let l0 = w1::C[w1::Q_LOOKUPS].load(Relaxed);
                let mut res: Vec<Vec<(u64, f32)>> = Vec::with_capacity(qs.len());
                let (mut gsum, mut msum) = (0u64, 0u64);
                let c0 = thread_cpu_ns();
                let t0 = std::time::Instant::now();
                for q in qs {
                    match arm {
                        'A' | 'R' => res.push(s.query(store, q, 10)),
                        'B' | 'C' => {
                            let (r, g, mx) = s.query_joint(store, q, 10, arm == 'C');
                            gsum += u64::from(g);
                            msum += u64::from(mx);
                            res.push(r);
                        }
                        'D' => res.push(s.query_cutoff(store, q, 10)),
                        _ => unreachable!(),
                    }
                }
                let wall = t0.elapsed().as_nanos() as f64 / 1e3 / qs.len() as f64;
                let cpu = (thread_cpu_ns() - c0) as f64 / 1e3 / qs.len() as f64;
                let ev = (w1::C[w1::Q_DIST].load(Relaxed) - e0) as f64 / qs.len() as f64;
                let lk = (w1::C[w1::Q_LOOKUPS].load(Relaxed) - l0) as f64 / qs.len() as f64;
                let hits: usize = res
                    .iter()
                    .zip(truth)
                    .map(|(r, t)| r.iter().filter(|x| t.contains(&x.0)).count())
                    .sum();
                let recall = hits as f64 / (qs.len() * 10) as f64;
                // B, C: share of queries whose joint phase expanded a node of main; else -1.
                let main_x = if matches!(arm, 'B' | 'C') { msum as f64 / qs.len() as f64 } else { -1.0 };
                let graphs = match arm {
                    'A' | 'R' => nonempty as f64,
                    'B' | 'C' => gsum as f64 / qs.len() as f64,
                    _ => -1.0,
                };
                println!(
                    "{{\"work\":\"{work}\",\"frozen\":{frozen},\"arm\":\"{arm}\",\"ef\":{ef},\"recall10\":{recall:.4},\"dist_per_q\":{ev:.1},\"lookups_per_q\":{lk:.1},\"us_per_q\":{wall:.1},\"cpu_us_per_q\":{cpu:.1},\"graphs_searched\":{nonempty},\"graphs_expanded\":{graphs:.2},\"main_expanded\":{main_x:.4}}}"
                );
            }
        }
    }

    /// SPIKE J1: today's per-graph KNN (A) against one joint search over every graph (B), the
    /// joint search after a greedy descent per graph (C) and per-graph searches with a shared
    /// cutoff (D), on the backlog state: main (SIFT1M's first `J1_MAIN`, default 200,000, by
    /// `build_main`, 4 threads) plus `J1_SIZES` (16, 48) frozen graphs of F `J1_F` (4,000) each,
    /// inserted one at a time into W, W empty when queried. Workloads (`J1_WORK`): `random`, the
    /// next vectors after main, the 1,000 SIFT queries; `topics`, 8 seeded topic centres from the
    /// pool beyond main, each topic its centre's nearest pool vectors (each vector in one topic,
    /// assigned round-robin), 125 held out per topic as queries (from the core the smallest size
    /// uses), the rest shuffled and inserted interleaved round-robin. Truth: exact top 10 over main
    /// and the frozen graphs. Reference `R` (`J1_REF=1`): a fresh `build_main` of the same live set,
    /// queried as A. One JSON line per cell.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn joint_search() {
        use std::io::Read;
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("J1_MAIN", "200000").parse().unwrap();
        let f: usize = env("J1_F", "4000").parse().unwrap();
        let sizes: Vec<usize> = env("J1_SIZES", "16,48").split(',').map(|x| x.parse().unwrap()).collect();
        let works: Vec<String> = env("J1_WORK", "random,topics").split(',').map(String::from).collect();
        let arms = env("J1_ARMS", "ABCD");
        let efs: Vec<usize> = env("J1_EFS", "10,20,40,100").split(',').map(|x| x.parse().unwrap()).collect();
        let do_ref = env("J1_REF", "1") == "1";
        let pool_n: usize = env("J1_POOL", "1000000").parse().unwrap();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..pool_n as u64).collect();
        for c in ids.chunks(4096) {
            let mut buf = vec![0u8; c.len() * 128 * 4];
            fh.read_exact(&mut buf).unwrap();
            let vs: Vec<Vec<f32>> = buf
                .chunks_exact(128 * 4)
                .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
                .collect();
            put_rows(&mut store, c, &vs);
        }
        eprintln!("J1 store {pool_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids[..main_n], 4, true);
        let main = Arc::new(m);
        eprintln!("J1 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let backlog = |ins: &[u64]| -> VectorSet {
            let t = std::time::Instant::now();
            let mut s = VectorSet::with(params.clone(), 0, f, true);
            s.build_main = true;
            s.main = main.clone();
            for &id in ins {
                s.apply(&mut vec![(id, true)], &store);
            }
            assert_eq!(s.w.live(), 0, "W empty when queried");
            s.w = Arc::new(VectorIndex::new(params.clone(), 0));
            eprintln!("J1 {} into W {:.1}s: frozen {}", ins.len(), t.elapsed().as_secs_f64(), s.frozen.len());
            s
        };
        let mut rng = 0x4A31_5EED_u64;
        let mut next = move || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let shuffle = |v: &mut Vec<u64>, next: &mut dyn FnMut() -> u64| {
            for i in (1..v.len()).rev() {
                let j = (next() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
        };
        let run_state = |work: &str, frozen: usize, s: &VectorSet, qs: &[Vec<f32>]| {
            let live: Vec<u64> = std::iter::once(s.main.as_ref())
                .chain(s.frozen.iter().map(AsRef::as_ref))
                .flat_map(|g| g.recs.ids().map(u64::from).collect::<Vec<_>>())
                .collect();
            let t = std::time::Instant::now();
            let truth = truth10(&store, &live, qs, 8);
            // Where the truth sits: share in main; distinct frozen graphs holding a query's truth.
            let in_main = truth.iter().flatten().filter(|&&x| s.main.recs.contains(x as u32)).count();
            let spread: usize = truth
                .iter()
                .map(|t| {
                    s.frozen
                        .iter()
                        .filter(|g| t.iter().any(|&x| g.recs.contains(x as u32)))
                        .count()
                })
                .sum();
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{frozen},\"state\":1,\"live\":{},\"truth_in_main\":{:.4},\"frozen_graphs_holding_truth_per_q\":{:.2},\"truth_s\":{:.1}}}",
                live.len(),
                in_main as f64 / (truth.len() * 10) as f64,
                spread as f64 / truth.len() as f64,
                t.elapsed().as_secs_f64()
            );
            // Warm-up, unmeasured: arm A at the first ef.
            for q in qs {
                let _ = s.query(&store, q, 10);
            }
            j1_cells(work, frozen, s, &store, qs, &truth, &efs, &arms);
            if do_ref {
                let t = std::time::Instant::now();
                let (fresh, _) = build_main(params.clone(), 0, &store, &live, 4, true);
                let mut one = VectorSet::with(params.clone(), 0, 0, true);
                one.build_main = true;
                one.main = Arc::new(fresh);
                eprintln!("J1 fresh build {} {:.1}s", live.len(), t.elapsed().as_secs_f64());
                for q in qs {
                    let _ = one.query(&store, q, 10);
                }
                j1_cells(work, frozen, &one, &store, qs, &truth, &efs, "R");
            }
        };
        for work in &works {
            match work.as_str() {
                "random" => {
                    let qs = read_f32("sift128_200000_query.bin", 0, 1000);
                    for &sz in &sizes {
                        let ins: Vec<u64> = ids[main_n..main_n + sz * f].to_vec();
                        let s = backlog(&ins);
                        run_state("random", sz, &s, &qs);
                    }
                }
                "topics" => {
                    let t = std::time::Instant::now();
                    let topics = 8usize;
                    let held = 125usize;
                    let pool: Vec<u64> = ids[main_n..].to_vec();
                    let mut centres: Vec<u64> = vec![];
                    while centres.len() < topics {
                        let c = pool[(next() % pool.len() as u64) as usize];
                        if !centres.contains(&c) {
                            centres.push(c);
                        }
                    }
                    let (sorted, _, _) = par_map(topics, &centres, |&c| {
                        let cv = store.vec_f32(c, 0).unwrap().to_vec();
                        let mut v: Vec<(f32, u64)> =
                            pool.iter().map(|&x| (sqeuclid(&cv, store.vec_f32(x, 0).unwrap()), x)).collect();
                        v.sort_by(|a, b| a.0.total_cmp(&b.0));
                        v.into_iter().map(|x| x.1).collect::<Vec<u64>>()
                    });
                    let max_per = sizes.iter().max().unwrap() * f / topics + held;
                    let core = sizes.iter().min().unwrap() * f / topics + held;
                    let mut taken = vec![false; pool_n];
                    let mut ptr = vec![0usize; topics];
                    let mut members: Vec<Vec<u64>> = vec![vec![]; topics];
                    for _ in 0..max_per {
                        for tp in 0..topics {
                            while taken[sorted[tp][ptr[tp]] as usize] {
                                ptr[tp] += 1;
                            }
                            let x = sorted[tp][ptr[tp]];
                            taken[x as usize] = true;
                            members[tp].push(x);
                        }
                    }
                    // Held out: 125 per topic from the core (the smallest size's members).
                    let mut held_ids: Vec<Vec<u64>> = vec![];
                    for m in &members {
                        let mut c = m[..core].to_vec();
                        shuffle(&mut c, &mut next);
                        c.truncate(held);
                        held_ids.push(c);
                    }
                    let qs: Vec<Vec<f32>> = (0..topics * held)
                        .map(|i| store.vec_f32(held_ids[i % topics][i / topics], 0).unwrap().to_vec())
                        .collect();
                    eprintln!(
                        "J1 topics {topics} x {max_per} assigned {:.1}s; centres {centres:?}; max rank used {:?}",
                        t.elapsed().as_secs_f64(),
                        ptr
                    );
                    for &sz in &sizes {
                        let per = sz * f / topics;
                        let mut lists: Vec<Vec<u64>> = members
                            .iter()
                            .zip(&held_ids)
                            .map(|(m, h)| m[..per + held].iter().copied().filter(|x| !h.contains(x)).collect())
                            .collect();
                        for l in &mut lists {
                            assert_eq!(l.len(), per);
                            shuffle(l, &mut next);
                        }
                        let ins: Vec<u64> = (0..per * topics).map(|i| lists[i % topics][i / topics]).collect();
                        let s = backlog(&ins);
                        run_state("topics", sz, &s, &qs);
                    }
                }
                _ => panic!("J1_WORK: random, topics"),
            }
        }
    }

    /// SPIKE VS1: the prototype vector store's reads (`g2` mode 3) against the attribute store's
    /// (changes 1 and 2, mode 0) and the flat copy (mode 1, the ceiling, never ours), on one graph
    /// built by the CREATE INDEX path over the first `VS1_MAIN` SIFT vectors (each holds the same
    /// vectors); ef in `VS1_EFS`, `VS1_ROUNDS` interleaved rounds (order rotated per round),
    /// results checked identical to the attribute store's. Then `VS1_SETS` SETs of random ids of
    /// the graph into each store, each with a snapshot held as a published version holds it,
    /// timed, with the prototype's bytes copied; and the prototype's memory with every id holding
    /// a vector and with one id in 4.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn vector_store_reads() {
        use std::io::Read;
        use std::sync::atomic::Ordering::Relaxed;

        use super::vs1::{self, VecStore};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("VS1_MAIN", "200000").parse().unwrap();
        let rounds: usize = env("VS1_ROUNDS", "5").parse().unwrap();
        let efs: Vec<usize> = env("VS1_EFS", "10,40,100").split(',').map(|x| x.parse().unwrap()).collect();
        let sets: usize = env("VS1_SETS", "20000").parse().unwrap();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let pool_n = (main_n + sets).min(1_000_000);
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; pool_n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let pool: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..main_n as u64).collect();
        for c in ids.chunks(4096) {
            let vs: Vec<Vec<f32>> = c.iter().map(|&i| pool[i as usize].clone()).collect();
            put_rows(&mut store, c, &vs);
        }
        // A SET's value: the vectors beyond the graph, or, when the graph takes the whole pool,
        // another of its vectors (never the id's own: 7,919 is prime to the pool size).
        let val = |i: usize| -> &[f32] {
            if main_n + i < pool.len() { &pool[main_n + i] } else { &pool[(i * 7919 + 1) % pool.len()] }
        };
        eprintln!("VS1 store {main_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids, 4, true);
        eprintln!("VS1 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let mut s = VectorSet::with(params.clone(), 0, 4000, true);
        s.build_main = true;
        s.main = Arc::new(m);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let truth = truth10(&store, &ids, &qs, 8);
        let _ = g2::flat(&store, 0, 128);
        let vs = vs1::get(&store, 0, 128);
        let (meta, pages, dirs, npages) = vs.heap_bytes();
        println!(
            "{{\"state\":\"vs1\",\"main\":{main_n},\"len\":{},\"per\":{},\"lpv\":{},\"dirs\":{dirs},\"pages\":{npages},\"meta_bytes\":{meta},\"page_bytes\":{pages},\"bytes_per_vector\":{:.1}}}",
            vs.len,
            vs.per,
            vs.lpv,
            (meta + pages) as f64 / vs.len as f64
        );
        // Every vector reads the same from each.
        let f = g2::flat(&store, 0, 128);
        for &k in &ids {
            let a = store.vec_f32(k, 0).unwrap();
            assert_eq!(vs.get(k).unwrap(), a, "store and prototype agree on {k}");
            let fp = f.ptr(k);
            assert_eq!(unsafe { std::slice::from_raw_parts(fp, 128) }, a, "flat copy agrees on {k}");
        }
        let arms = [("attr_store", 0u8), ("vs1", 3), ("flat", 1)];
        for (_, mode) in arms {
            g2::MODE.store(mode, Relaxed);
            for q in &qs {
                let _ = s.query(&store, q, 10);
            }
        }
        for &ef in &efs {
            let mut ss = s.clone();
            ss.params.ef_runtime = ef;
            // The attribute store's results, the reference every arm is checked against.
            g2::MODE.store(0, Relaxed);
            let (base_res, _) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
            for round in 0..rounds {
                for a in 0..arms.len() {
                    let (arm, mode) = arms[(a + round) % arms.len()];
                    g2::MODE.store(mode, Relaxed);
                    let (res, st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
                    let diff = j2_diff(&res, &base_res);
                    println!(
                        "{{\"arm\":\"{arm}\",\"main\":{main_n},\"ef\":{ef},\"round\":{round},\"pos\":{a},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"ns_per_dist\":{:.1},\"differs_from_attr_store\":{diff}}}",
                        j2_recall(&res, &truth),
                        st.dist,
                        st.wall,
                        st.cpu,
                        st.cpu * 1e3 / st.dist
                    );
                }
            }
        }
        g2::MODE.store(0, Relaxed);
        // SETs: random ids of the graph, values from beyond it, a snapshot held across each.
        let mut rng = 0x5653_315E_ED00_u64;
        let mut next = move || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let set_ids: Vec<u64> = (0..sets).map(|_| next() % main_n as u64).collect();
        let stats = |mut ns: Vec<u64>| -> String {
            let n = ns.len();
            let mean = ns.iter().sum::<u64>() as f64 / n as f64;
            ns.sort_unstable();
            format!("\"ns_mean\":{mean:.0},\"ns_p50\":{},\"ns_p99\":{},\"ns_max\":{}", ns[n / 2], ns[n * 99 / 100], ns[n - 1])
        };
        for round in 0..2 {
            let mut st = store.new_version();
            let mut ns = Vec::with_capacity(sets);
            for (i, &id) in set_ids.iter().enumerate() {
                let snap = st.new_version();
                let t = std::time::Instant::now();
                st.insert_attrs_rows(&[id], &[0], &[Value::VecF32(F32Vector::from_slice(val(i)))]).unwrap();
                ns.push(t.elapsed().as_nanos() as u64);
                drop(snap);
            }
            println!("{{\"set\":\"attr_store\",\"round\":{round},\"sets\":{sets},{}}}", stats(ns));
            let mut ws = vs.clone();
            let mut ns = Vec::with_capacity(sets);
            let mut copied = 0usize;
            for (i, &id) in set_ids.iter().enumerate() {
                let snap = ws.clone();
                let t = std::time::Instant::now();
                copied += ws.set(id, val(i));
                ns.push(t.elapsed().as_nanos() as u64);
                drop(snap);
            }
            assert_eq!(ws.get(set_ids[sets - 1]).unwrap(), val(sets - 1));
            println!(
                "{{\"set\":\"vs1\",\"round\":{round},\"sets\":{sets},{},\"bytes_copied_per_set\":{:.0}}}",
                stats(ns),
                copied as f64 / sets as f64
            );
        }
        // Memory with one id in 4 holding a vector.
        let mut sp = VecStore::new(128);
        for k in 0..main_n / 4 {
            sp.set((k * 4) as u64, &pool[k]);
        }
        let (meta, pages, dirs, npages) = sp.heap_bytes();
        println!(
            "{{\"state\":\"vs1_sparse_1_in_4\",\"len\":{},\"dirs\":{dirs},\"pages\":{npages},\"meta_bytes\":{meta},\"page_bytes\":{pages},\"bytes_per_vector\":{:.1}}}",
            sp.len,
            (meta + pages) as f64 / sp.len as f64
        );
    }

    /// SPIKE VS2: the allocator's bytes in use (glibc: `mallinfo2`, every arena, in-use chunks plus
    /// mapped ones; macOS: every malloc zone's `size_in_use`).
    #[cfg(target_os = "linux")]
    fn vs2_alloc_in_use() -> usize {
        {
            #[repr(C)]
            struct Mi2 {
                arena: usize,
                ordblks: usize,
                smblks: usize,
                hblks: usize,
                hblkhd: usize,
                usmblks: usize,
                fsmblks: usize,
                uordblks: usize,
                fordblks: usize,
                keepcost: usize,
            }
            unsafe extern "C" {
                fn mallinfo2() -> Mi2;
            }
            let m = unsafe { mallinfo2() };
            m.uordblks + m.hblkhd
        }
    }

    #[cfg(target_os = "macos")]
    fn vs2_alloc_in_use() -> usize {
        {
            #[repr(C)]
            #[derive(Default)]
            struct Ms {
                blocks_in_use: u32,
                size_in_use: usize,
                max_size_in_use: usize,
                size_allocated: usize,
            }
            unsafe extern "C" {
                fn malloc_zone_statistics(
                    zone: *mut std::ffi::c_void,
                    stats: *mut Ms,
                );
            }
            let mut s = Ms::default();
            unsafe { malloc_zone_statistics(std::ptr::null_mut(), &raw mut s) };
            s.size_in_use
        }
    }

    /// SPIKE VS2: the allocator's size of the block at `p` (glibc `malloc_usable_size`, macOS
    /// `malloc_size`).
    #[cfg(target_os = "linux")]
    fn vs2_block_size(p: *const u8) -> usize {
        unsafe extern "C" {
            fn malloc_usable_size(ptr: *mut std::ffi::c_void) -> usize;
        }
        unsafe { malloc_usable_size(p.cast_mut().cast()) }
    }

    #[cfg(target_os = "macos")]
    fn vs2_block_size(p: *const u8) -> usize {
        unsafe extern "C" {
            fn malloc_size(ptr: *const std::ffi::c_void) -> usize;
        }
        unsafe { malloc_size(p.cast()) }
    }

    /// SPIKE VS2: a splitmix64 stream.
    fn vs2_rng(seed: u64) -> impl FnMut() -> u64 {
        let mut rng = seed;
        move || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn vs2_stats(mut ns: Vec<u64>) -> String {
        let n = ns.len();
        let mean = ns.iter().sum::<u64>() as f64 / n as f64;
        ns.sort_unstable();
        format!("\"ns_mean\":{mean:.0},\"ns_p50\":{},\"ns_p99\":{},\"ns_max\":{}", ns[n / 2], ns[n * 99 / 100], ns[n - 1])
    }

    fn vs2_bytes_json(b: &super::vs2::Bytes) -> String {
        format!(
            "{{\"uppers\":{},\"dirs\":{},\"leaves\":{},\"live\":{},\"root_len\":{},\"requested\":{},\"class\":{},\"requested_per_vector\":{:.2},\"class_per_vector\":{:.2}}}",
            b.uppers,
            b.dirs,
            b.leaves,
            b.live,
            b.root_len,
            b.requested,
            b.class,
            b.requested as f64 / b.live.max(1) as f64,
            b.class as f64 / b.live.max(1) as f64
        )
    }

    /// SPIKE VS2 (#4030), reads and SETs: the pointer-leaf store (`g2` modes 4-7) against the
    /// attribute store (changes 1 and 2, mode 0), VS1's prototype (3) and the flat copy (1, the
    /// ceiling, never ours), on one graph by the CREATE INDEX path over the first `VS2_MAIN` SIFT
    /// vectors. VS2 holds the attribute store's own vectors (clones, no data copied), dense and
    /// with id k at key 4k and 100k (the read maps id to key with one multiply): only the store's
    /// sparsity changes. Every id checked to read the same allocation in every VS2 store, the same
    /// floats in VS1 and the flat copy. ef in `VS2_EFS`, `VS2_ROUNDS` interleaved rounds, order
    /// rotated, results checked against the attribute store's. Then `VS2_SETS` SETs of random ids
    /// into each, a snapshot held across each (2 rounds): the attribute store's vector SET and a
    /// small non-vector SET (the marker), VS1, VS2 dense and at 1 in 100; then the allocator's
    /// bytes per SET over 1,000 of them.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn vector_store2_reads() {
        use std::io::Read;
        use std::sync::atomic::Ordering::Relaxed;

        use super::{vs1, vs2};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("VS2_MAIN", "200000").parse().unwrap();
        let rounds: usize = env("VS2_ROUNDS", "5").parse().unwrap();
        let efs: Vec<usize> = env("VS2_EFS", "10,40,100").split(',').map(|x| x.parse().unwrap()).collect();
        let sets: usize = env("VS2_SETS", "20000").parse().unwrap();
        assert_eq!(p1::early(), 0, "VS2 needs FALKORDB_VECTOR_P1_EARLY=0");
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let pool_n = (main_n + sets).min(1_000_000);
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; pool_n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let pool: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..main_n as u64).collect();
        for c in ids.chunks(4096) {
            let vs: Vec<Vec<f32>> = c.iter().map(|&i| pool[i as usize].clone()).collect();
            put_rows(&mut store, c, &vs);
        }
        let val = |i: usize| -> &[f32] {
            if main_n + i < pool.len() { &pool[main_n + i] } else { &pool[(i * 7919 + 1) % pool.len()] }
        };
        eprintln!("VS2 store {main_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids, 4, true);
        eprintln!("VS2 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let mut s = VectorSet::with(params.clone(), 0, 4000, true);
        s.build_main = true;
        s.main = Arc::new(m);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let truth = truth10(&store, &ids, &qs, 8);
        let f = g2::flat(&store, 0, 128);
        let v1 = vs1::get(&store, 0, 128);
        let st2 = [1u64, 4, 100].map(|sp| vs2::get(&store, 0, 128, sp));
        for (sp, st) in [1u64, 4, 100].iter().zip(&st2) {
            println!("{{\"state\":\"vs2_read_store\",\"main\":{main_n},\"spread\":{sp},\"structure\":{}}}", vs2_bytes_json(&st.bytes()));
        }
        // Every id: the same allocation in every VS2 store as in the attribute store; the same
        // floats in VS1 and the flat copy.
        for &k in &ids {
            let a = store.vec_f32(k, 0).unwrap();
            for st in &st2 {
                let v = st.get(k * st.spread).unwrap();
                assert_eq!(v.as_ptr(), a.as_ptr(), "VS2 (spread {}) holds the attribute store's vector of {k}", st.spread);
            }
            assert_eq!(v1.get(k).unwrap(), a, "VS1 agrees on {k}");
            assert_eq!(unsafe { std::slice::from_raw_parts(f.ptr(k), 128) }, a, "flat copy agrees on {k}");
        }
        let arms = [
            ("attr_store", 0u8),
            ("vs2", 4),
            ("vs1", 3),
            ("flat", 1),
            ("vs2_s4", 5),
            ("vs2_s100", 6),
            ("vs2_s100_dirpf", 7),
        ];
        for (_, mode) in arms {
            g2::MODE.store(mode, Relaxed);
            for q in &qs {
                let _ = s.query(&store, q, 10);
            }
        }
        for &ef in &efs {
            let mut ss = s.clone();
            ss.params.ef_runtime = ef;
            g2::MODE.store(0, Relaxed);
            let (base_res, base_st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
            for round in 0..rounds {
                for a in 0..arms.len() {
                    let (arm, mode) = arms[(a + round) % arms.len()];
                    g2::MODE.store(mode, Relaxed);
                    let (res, st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
                    println!(
                        "{{\"arm\":\"{arm}\",\"main\":{main_n},\"ef\":{ef},\"round\":{round},\"pos\":{a},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"ns_per_dist\":{:.1},\"differs_from_attr_store\":{},\"dist_equal\":{}}}",
                        j2_recall(&res, &truth),
                        st.dist,
                        st.wall,
                        st.cpu,
                        st.cpu * 1e3 / st.dist,
                        j2_diff(&res, &base_res),
                        st.dist.to_bits() == base_st.dist.to_bits()
                    );
                }
            }
        }
        g2::MODE.store(0, Relaxed);
        // SETs: random ids of the graph, values from beyond it, a snapshot held across each.
        let mut next = vs2_rng(0x5653_325E_ED00);
        let set_ids: Vec<u64> = (0..sets).map(|_| next() % main_n as u64).collect();
        for round in 0..2 {
            let mut st = store.new_version();
            let mut ns = Vec::with_capacity(sets);
            for (i, &id) in set_ids.iter().enumerate() {
                let snap = st.new_version();
                let t = std::time::Instant::now();
                st.insert_attrs_rows(&[id], &[0], &[Value::VecF32(F32Vector::from_slice(val(i)))]).unwrap();
                ns.push(t.elapsed().as_nanos() as u64);
                drop(snap);
            }
            println!("{{\"set\":\"attr_store_vector\",\"main\":{main_n},\"round\":{round},\"sets\":{sets},{}}}", vs2_stats(ns));
            let mut st = store.new_version();
            let mut ns = Vec::with_capacity(sets);
            for (i, &id) in set_ids.iter().enumerate() {
                let snap = st.new_version();
                let t = std::time::Instant::now();
                st.insert_attrs_rows(&[id], &[1], &[Value::Int(i as i64)]).unwrap();
                ns.push(t.elapsed().as_nanos() as u64);
                drop(snap);
            }
            println!("{{\"set\":\"attr_store_marker\",\"main\":{main_n},\"round\":{round},\"sets\":{sets},{}}}", vs2_stats(ns));
            let mut ws = v1.clone();
            let mut ns = Vec::with_capacity(sets);
            let mut copied = 0usize;
            for (i, &id) in set_ids.iter().enumerate() {
                let snap = ws.clone();
                let t = std::time::Instant::now();
                copied += ws.set(id, val(i));
                ns.push(t.elapsed().as_nanos() as u64);
                drop(snap);
            }
            println!(
                "{{\"set\":\"vs1\",\"main\":{main_n},\"round\":{round},\"sets\":{sets},{},\"bytes_copied_per_set\":{:.0}}}",
                vs2_stats(ns),
                copied as f64 / sets as f64
            );
            for (name, st) in [("vs2", st2[0]), ("vs2_s100", st2[2])] {
                let mut ws = st.clone();
                let mut ns = Vec::with_capacity(sets);
                let mut copied = 0usize;
                for (i, &id) in set_ids.iter().enumerate() {
                    let snap = ws.clone();
                    let t = std::time::Instant::now();
                    copied += ws.set(id * ws.spread, F32Vector::from_slice(val(i)));
                    ns.push(t.elapsed().as_nanos() as u64);
                    drop(snap);
                }
                assert_eq!(ws.get(set_ids[sets - 1] * ws.spread).unwrap(), val(sets - 1));
                println!(
                    "{{\"set\":\"{name}\",\"main\":{main_n},\"round\":{round},\"sets\":{sets},{},\"bytes_copied_per_set\":{:.0}}}",
                    vs2_stats(ns),
                    copied as f64 / sets as f64
                );
            }
        }
        // The allocator's bytes per SET, a snapshot held (what the SET allocated: copies and the
        // new vector), over the first 1,000 SET ids, untimed.
        let k = 1000.min(sets);
        let per = |total: isize| total as f64 / k as f64;
        let mut st = store.new_version();
        let mut tot = 0isize;
        for (i, &id) in set_ids[..k].iter().enumerate() {
            let snap = st.new_version();
            let u0 = vs2_alloc_in_use();
            st.insert_attrs_rows(&[id], &[0], &[Value::VecF32(F32Vector::from_slice(val(i)))]).unwrap();
            tot += vs2_alloc_in_use() as isize - u0 as isize;
            drop(snap);
        }
        let a_vec = per(tot);
        let mut st = store.new_version();
        let mut tot = 0isize;
        for (i, &id) in set_ids[..k].iter().enumerate() {
            let snap = st.new_version();
            let u0 = vs2_alloc_in_use();
            st.insert_attrs_rows(&[id], &[1], &[Value::Int(i as i64)]).unwrap();
            tot += vs2_alloc_in_use() as isize - u0 as isize;
            drop(snap);
        }
        let a_marker = per(tot);
        let mut ws = v1.clone();
        let mut tot = 0isize;
        for (i, &id) in set_ids[..k].iter().enumerate() {
            let snap = ws.clone();
            let u0 = vs2_alloc_in_use();
            ws.set(id, val(i));
            tot += vs2_alloc_in_use() as isize - u0 as isize;
            drop(snap);
        }
        let b_vs1 = per(tot);
        let mut out = vec![];
        for st in [st2[0], st2[2]] {
            let mut ws = st.clone();
            let mut tot = 0isize;
            for (i, &id) in set_ids[..k].iter().enumerate() {
                let snap = ws.clone();
                let u0 = vs2_alloc_in_use();
                ws.set(id * ws.spread, F32Vector::from_slice(val(i)));
                tot += vs2_alloc_in_use() as isize - u0 as isize;
                drop(snap);
            }
            out.push(per(tot));
        }
        println!(
            "{{\"alloc_bytes_per_set\":{k},\"main\":{main_n},\"attr_store_vector\":{a_vec:.0},\"attr_store_marker\":{a_marker:.0},\"vs1\":{b_vs1:.0},\"vs2\":{:.0},\"vs2_s100\":{:.0},\"vector_alloc_request\":{},\"value_size\":{}}}",
            out[0],
            out[1],
            F32Vector::alloc_size(128),
            std::mem::size_of::<Value>()
        );
    }

    /// SPIKE VS2 (#4030), memory, deletes and id reuse: no graph. `VS2_MEM_N` SIFT vectors.
    /// 1. The structure's bytes per vector (requested, and each node in its jemalloc class) with
    ///    keys dense and 1 in 4, 100 and 1,000 (the same vectors, cloned), and after deleting 50%
    ///    and 90% of a dense store at random.
    /// 2. A dense store of fresh vectors; a snapshot `pre`; 50% of ids deleted at random, one
    ///    version per delete with the previous held (timed, bytes copied), a snapshot `mid` after
    ///    the first 25%; new vectors written into half of the freed ids (one version each). Checked:
    ///    `pre` reads every original vector bit for bit, `mid` its own state, the newest absent for
    ///    deleted ids and the new vector for reused ones. Then the allocator's bytes in use: with
    ///    `pre` and `mid` held (the control: the retained vectors must show) and after dropping
    ///    them, against a store built fresh from the same live content (its structure must be the
    ///    same, node for node).
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn vector_store2_memory() {
        use std::collections::HashSet;
        use std::io::Read;

        use super::vs2::{self, VecStore2};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let n: usize = env("VS2_MEM_N", "200000").parse().unwrap();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let pool: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let newv = |k: usize| -> Vec<f32> {
            let mut v = pool[k].clone();
            v[0] += 1.0;
            v
        };
        println!(
            "{{\"nodes\":\"vs2\",\"leaf_requested\":{},\"leaf_class\":{},\"dir_requested\":{},\"dir_class\":{},\"upper_requested\":{},\"upper_class\":{},\"vector_requested_d128\":{},\"vector_class_d128\":{},\"vector_requested_d768\":{},\"vector_class_d768\":{},\"value_size\":{}}}",
            vs2::LEAF_BYTES,
            vs2::jclass(vs2::LEAF_BYTES),
            vs2::DIR_BYTES,
            vs2::jclass(vs2::DIR_BYTES),
            vs2::UPPER_BYTES,
            vs2::jclass(vs2::UPPER_BYTES),
            F32Vector::alloc_size(128),
            vs2::jclass(F32Vector::alloc_size(128)),
            F32Vector::alloc_size(768),
            vs2::jclass(F32Vector::alloc_size(768)),
            std::mem::size_of::<Value>()
        );
        // The allocator's bytes per vector, from 10,000 of them.
        let u0 = vs2_alloc_in_use();
        let probe: Vec<F32Vector> = (0..10_000).map(|i| F32Vector::from_slice(&pool[i % n])).collect();
        let vb = (vs2_alloc_in_use() - u0) as f64 / 10_000.0;
        drop(probe);
        println!("{{\"alloc_bytes_per_vector\":{vb:.1}}}");
        // 1. Memory by spread.
        let vecs: Vec<F32Vector> = pool.iter().map(|v| F32Vector::from_slice(v)).collect();
        for sp in [1u64, 4, 100, 1000] {
            let mut st = VecStore2::new(128);
            for (k, v) in vecs.iter().enumerate() {
                st.set(k as u64 * sp, v.clone());
            }
            println!("{{\"memory\":\"spread_1_in_{sp}\",\"n\":{n},\"structure\":{}}}", vs2_bytes_json(&st.bytes()));
        }
        for pct in [50usize, 90] {
            let mut st = VecStore2::new(128);
            for (k, v) in vecs.iter().enumerate() {
                st.set(k as u64, v.clone());
            }
            let mut next = vs2_rng(0x5653_32DE_1E7E + pct as u64);
            let mut order: Vec<u64> = (0..n as u64).collect();
            for i in (1..n).rev() {
                order.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            for &k in &order[..n * pct / 100] {
                assert!(st.remove(k).0);
            }
            println!("{{\"memory\":\"dense_after_deleting_{pct}pct\",\"n\":{n},\"structure\":{}}}", vs2_bytes_json(&st.bytes()));
        }
        drop(vecs);
        // 2. Deletes and reuse under MVCC, fresh vectors. The bookkeeping first, so that the
        // allocator's readings from `u_start` on see only the stores.
        let mut next = vs2_rng(0x5653_32DE_1E7E);
        let mut order: Vec<u64> = (0..n as u64).collect();
        for i in (1..n).rev() {
            order.swap(i, (next() % (i as u64 + 1)) as usize);
        }
        let dels = order[..n / 2].to_vec();
        let reuse = order[..n / 4].to_vec();
        drop(order);
        let dset: HashSet<u64> = dels.iter().copied().collect();
        let dmid: HashSet<u64> = dels[..n / 4].iter().copied().collect();
        let rset: HashSet<u64> = reuse.iter().copied().collect();
        let mut ns = Vec::with_capacity(dels.len());
        let mut ns_reuse = Vec::with_capacity(reuse.len());
        let u_start = vs2_alloc_in_use();
        let mut cur = VecStore2::new(128);
        for (k, v) in pool.iter().enumerate() {
            cur.set(k as u64, F32Vector::from_slice(v));
        }
        let b_built = cur.bytes();
        let u_built = vs2_alloc_in_use();
        let pre = cur.clone();
        let mut mid = None;
        let mut copied = 0usize;
        for (i, &k) in dels.iter().enumerate() {
            if i == n / 4 {
                mid = Some(cur.clone());
            }
            let held = cur.clone();
            let t = std::time::Instant::now();
            let (had, c) = cur.remove(k);
            ns.push(t.elapsed().as_nanos() as u64);
            assert!(had);
            copied += c;
            drop(held);
        }
        let mid = mid.unwrap();
        println!(
            "{{\"delete\":{},\"n\":{n},{},\"bytes_copied_per_delete\":{:.0},\"structure_after\":{}}}",
            dels.len(),
            vs2_stats(ns.clone()),
            copied as f64 / dels.len() as f64,
            vs2_bytes_json(&cur.bytes())
        );
        let mut copied = 0usize;
        for &k in &reuse {
            let held = cur.clone();
            let nv = newv(k as usize);
            let t = std::time::Instant::now();
            copied += cur.set(k, F32Vector::from_slice(&nv));
            ns_reuse.push(t.elapsed().as_nanos() as u64);
            drop(held);
        }
        println!(
            "{{\"reuse\":{},\"n\":{n},{},\"bytes_copied_per_set\":{:.0},\"structure_after\":{}}}",
            reuse.len(),
            vs2_stats(ns_reuse.clone()),
            copied as f64 / reuse.len() as f64,
            vs2_bytes_json(&cur.bytes())
        );
        // Correctness, every id in every version.
        let (mut pre_ok, mut mid_ok, mut cur_ok) = (0usize, 0usize, 0usize);
        for k in 0..n as u64 {
            let orig = bits(&pool[k as usize]);
            assert_eq!(bits(pre.get(k).expect("pre holds every original")), orig, "pre, id {k}");
            pre_ok += 1;
            if dmid.contains(&k) {
                assert!(mid.get(k).is_none(), "mid: {k} deleted before it");
            } else {
                assert_eq!(bits(mid.get(k).expect("mid holds it")), orig, "mid, id {k}");
            }
            mid_ok += 1;
            if rset.contains(&k) {
                assert_eq!(bits(cur.get(k).expect("reused")), bits(&newv(k as usize)), "newest, reused {k}");
            } else if dset.contains(&k) {
                assert!(cur.get(k).is_none(), "newest: {k} deleted");
            } else {
                assert_eq!(bits(cur.get(k).expect("kept")), orig, "newest, kept {k}");
            }
            cur_ok += 1;
        }
        println!(
            "{{\"correct\":true,\"pre_ids_checked\":{pre_ok},\"mid_ids_checked\":{mid_ok},\"newest_ids_checked\":{cur_ok},\"pre_len\":{},\"mid_len\":{},\"newest_len\":{}}}",
            pre.len,
            mid.len,
            cur.len
        );
        // Memory returns. A store built fresh from the newest version's live content: its
        // allocator cost is what the newest version alone should cost.
        let entries = cur.entries();
        let u_f0 = vs2_alloc_in_use();
        let mut fresh = VecStore2::new(128);
        for (k, v) in &entries {
            fresh.set(*k, F32Vector::from_slice(v));
        }
        let fresh_cost = vs2_alloc_in_use() as isize - u_f0 as isize;
        let (bc, bf) = (cur.bytes(), fresh.bytes());
        assert_eq!(
            (bc.uppers, bc.dirs, bc.leaves, bc.live),
            (bf.uppers, bf.dirs, bf.leaves, bf.live),
            "the structure matches its live content, node for node"
        );
        // The allocator's own noise: a second fresh store of the same content, built while the
        // first is alive.
        let u_g0 = vs2_alloc_in_use();
        let mut fresh2 = VecStore2::new(128);
        for (k, v) in &entries {
            fresh2.set(*k, F32Vector::from_slice(v));
        }
        let fresh2_cost = vs2_alloc_in_use() as isize - u_g0 as isize;
        // The vectors' blocks as the allocator sized them (each allocation starts 64 B before
        // the data), in the newest version and in the first fresh store.
        let blocks = |st: &VecStore2| -> usize {
            st.entries().iter().map(|(_, v)| vs2_block_size(v.as_ptr().cast::<u8>().wrapping_sub(64))).sum()
        };
        let (vec_blocks_newest, vec_blocks_fresh) = (blocks(&cur), blocks(&fresh));
        drop(fresh2);
        drop(fresh);
        drop(entries);
        let held_cost = vs2_alloc_in_use() as isize - u_start as isize;
        let held_excess = held_cost - fresh_cost;
        drop(mid);
        drop(pre);
        let kept_cost = vs2_alloc_in_use() as isize - u_start as isize;
        let kept_excess = kept_cost - fresh_cost;
        // Pass: the newest version alone costs what a fresh store of its content costs, within
        // 1% of the deleted vectors' bytes.
        let tol = (dels.len() as f64 * vb * 0.01) as isize;
        let pass_dropped = kept_excess.abs() <= tol;
        let pass_held = held_excess.abs() <= tol;
        println!(
            "{{\"memory_returns\":true,\"n\":{n},\"alloc_built\":{},\"alloc_after_drop\":{kept_cost},\"fresh_store_of_live_content\":{fresh_cost},\"excess_after_drop\":{kept_excess},\"check_after_drop_passes\":{pass_dropped},\"alloc_with_pre_and_mid_held\":{held_cost},\"excess_with_snapshots_held\":{held_excess},\"check_with_snapshots_held_passes\":{pass_held},\"tolerance\":{tol},\"second_fresh_store\":{fresh2_cost},\"vector_blocks_newest\":{vec_blocks_newest},\"vector_blocks_fresh\":{vec_blocks_fresh},\"fresh_vs_fresh\":{},\"deleted_vectors_bytes\":{:.0},\"structure_built\":{},\"structure_now\":{},\"structure_fresh\":{}}}",
            u_built - u_start,
            fresh2_cost - fresh_cost,
            dels.len() as f64 * vb,
            vs2_bytes_json(&b_built),
            vs2_bytes_json(&bc),
            vs2_bytes_json(&bf)
        );
        assert!(pass_dropped, "after the snapshots drop, the newest version costs what its content costs");
        assert!(!pass_held, "the control: with the pre-delete snapshot held, the check sees the retained vectors");
    }

    /// SPIKE GB1 (#4030), Q1: the search's link reads from a GraphBLAS matrix against the record
    /// blocks, the same links. One graph by the CREATE INDEX path over the first `GB1_MAIN` SIFT
    /// vectors (M 32); each record's links sorted once, in place, so every form visits neighbours
    /// in the same order. Forms: A the record blocks; B a `GrB_BOOL` iso matrix (32-bit indices
    /// asked for), read per expansion through a row iterator attached per search; C the same
    /// matrix's arrays, unloaded once from a copy, read directly; A0 a plain Rust CSR. Every row
    /// checked equal in every form; 1,000 queries at ef `GB1_EFS`, `GB1_ROUNDS` interleaved rounds,
    /// order rotated, results and distance counts checked against A's.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn graphblas_link_reads() {
        use std::io::Read;
        use std::os::raw::c_void;
        use std::ptr::null_mut;
        use std::sync::atomic::Ordering::Relaxed;

        use super::gb1::{self, Arr, Forms};
        use crate::graph::graphblas::{
            GrB_BOOL, GrB_Info, GrB_Matrix, GrB_Matrix_dup, GrB_Matrix_get_INT32, GrB_Matrix_new,
            GrB_Matrix_set_INT32, GrB_Matrix_wait, GrB_Scalar, GrB_Scalar_free, GrB_Scalar_new,
            GrB_Scalar_setElement_BOOL, GrB_Type, GrB_INT32, GrB_INT64, GrB_UINT32, GrB_UINT64, GrB_WaitMode,
            GxB_Container, GxB_Container_new, GxB_Matrix_build_Scalar, GxB_Matrix_memoryUsage,
            GxB_Option_Field, GxB_SPARSE, GxB_Vector_unload, GxB_unload_Matrix_into_Container,
            test_init::ensure_init,
        };
        let ok = |i: GrB_Info, what: &str| assert_eq!(i, GrB_Info::GrB_SUCCESS, "{what}");
        ensure_init();
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("GB1_MAIN", "200000").parse().unwrap();
        let rounds: usize = env("GB1_ROUNDS", "5").parse().unwrap();
        let efs: Vec<usize> = env("GB1_EFS", "10,40,100").split(',').map(|x| x.parse().unwrap()).collect();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        assert_eq!(p1::early(), 0, "GB1 needs FALKORDB_VECTOR_P1_EARLY=0");
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; main_n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let pool: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..main_n as u64).collect();
        for c in ids.chunks(4096) {
            let vs: Vec<Vec<f32>> = c.iter().map(|&i| pool[i as usize].clone()).collect();
            put_rows(&mut store, c, &vs);
        }
        drop(pool);
        eprintln!("GB1 store {main_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (mut m, _) = build_main(params.clone(), 0, &store, &ids, 4, true);
        eprintln!("GB1 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        // Each record's links sorted once, in place: every form then visits neighbours in the same
        // (ascending id) order, the order a matrix row has.
        let rec_ids: Vec<u32> = m.recs.ids().collect();
        let mut nnz = 0usize;
        for &x in &rec_ids {
            let mut l = m.recs.get(x).unwrap().to_vec();
            l.sort_unstable();
            nnz += l.len();
            m.recs.set(x, &l);
        }
        let n = m.recs.end;
        // A0: the plain Rust CSR.
        let mut csr_p = vec![0u32; n + 1];
        let mut csr_j: Vec<u32> = Vec::with_capacity(nnz);
        for x in 0..n {
            if let Some(l) = m.recs.get(x as u32) {
                csr_j.extend_from_slice(l);
            }
            csr_p[x + 1] = csr_j.len() as u32;
        }
        // B: the matrix, built from (row, column) tuples in row order, iso true.
        let mut ri: Vec<u64> = Vec::with_capacity(nnz);
        for x in 0..n {
            ri.extend(std::iter::repeat_n(x as u64, (csr_p[x + 1] - csr_p[x]) as usize));
        }
        let cj: Vec<u64> = csr_j.iter().map(|&c| u64::from(c)).collect();
        let t = std::time::Instant::now();
        let a: GrB_Matrix = unsafe {
            let mut a: GrB_Matrix = null_mut();
            ok(GrB_Matrix_new(&raw mut a, GrB_BOOL, n as u64, n as u64), "new");
            ok(GrB_Matrix_set_INT32(a, GxB_SPARSE as i32, GxB_Option_Field::GxB_SPARSITY_CONTROL as i32), "sparse");
            for h in [
                GxB_Option_Field::GxB_ROWINDEX_INTEGER_HINT,
                GxB_Option_Field::GxB_COLINDEX_INTEGER_HINT,
                GxB_Option_Field::GxB_OFFSET_INTEGER_HINT,
            ] {
                ok(GrB_Matrix_set_INT32(a, 32, h as i32), "32-bit hint");
            }
            let mut s: GrB_Scalar = null_mut();
            ok(GrB_Scalar_new(&raw mut s, GrB_BOOL), "scalar");
            ok(GrB_Scalar_setElement_BOOL(s, true), "scalar true");
            ok(GxB_Matrix_build_Scalar(a, ri.as_ptr(), cj.as_ptr(), s, nnz as u64), "build");
            ok(GrB_Matrix_wait(a, GrB_WaitMode::GrB_MATERIALIZE as i32), "wait");
            GrB_Scalar_free(&raw mut s);
            a
        };
        let build_ms = t.elapsed().as_secs_f64() * 1e3;
        drop((ri, cj));
        let get = |f: GxB_Option_Field| -> i32 {
            let mut v = 0i32;
            ok(unsafe { GrB_Matrix_get_INT32(a, &raw mut v, f as i32) }, "get");
            v
        };
        let (rbits, cbits, obits, iso) = (
            get(GxB_Option_Field::GxB_ROWINDEX_INTEGER_BITS),
            get(GxB_Option_Field::GxB_COLINDEX_INTEGER_BITS),
            get(GxB_Option_Field::GxB_OFFSET_INTEGER_BITS),
            get(GxB_Option_Field::GxB_ISO),
        );
        let mut mat_bytes = 0usize;
        ok(unsafe { GxB_Matrix_memoryUsage(&raw mut mat_bytes, a) }, "memory");
        // C: a copy's arrays, unloaded into a container once (the copy and the container are kept
        // for the process's life).
        let (ap, aj, ap_bytes, aj_bytes) = unsafe {
            let mut dup: GrB_Matrix = null_mut();
            ok(GrB_Matrix_dup(&raw mut dup, a), "dup");
            let mut c: GxB_Container = null_mut();
            ok(GxB_Container_new(&raw mut c), "container");
            ok(GxB_unload_Matrix_into_Container(dup, c, null_mut()), "unload");
            // Offsets may come unsigned and indices signed (GraphBLAS flags zombies by negating
            // them); every index here is non-negative, so both read as unsigned.
            let types: [(GrB_Type, &str, bool); 4] =
                [(GrB_UINT32, "uint32", true), (GrB_INT32, "int32", true), (GrB_UINT64, "uint64", false), (GrB_INT64, "int64", false)];
            let unload = |v| -> (Arr, u64, &str) {
                let (mut x, mut ty, mut nn, mut sz, mut h): (*mut c_void, GrB_Type, u64, u64, i32) =
                    (null_mut(), null_mut(), 0, 0, 0);
                ok(GxB_Vector_unload(v, &raw mut x, &raw mut ty, &raw mut nn, &raw mut sz, &raw mut h, null_mut()), "vector unload");
                let &(_, name, narrow) = types.iter().find(|t| t.0 == ty).expect("index type");
                if narrow {
                    (Arr::U32(std::slice::from_raw_parts(x as *const u32, nn as usize)), sz, name)
                } else {
                    (Arr::U64(std::slice::from_raw_parts(x as *const u64, nn as usize)), sz, name)
                }
            };
            let (ap, apb, apt) = unload((*c).p);
            let (aj, ajb, ajt) = unload((*c).i);
            eprintln!("GB1 container: p {apt} ({apb} B), i {ajt} ({ajb} B)");
            (ap, aj, apb, ajb)
        };
        let csr_bytes = (csr_p.len() + csr_j.len()) * 4;
        let rec_bytes = m.recs.bytes();
        assert!(gb1::FORMS.set(Forms { a, ap, aj, csr_p, csr_j }).is_ok(), "GB1 forms set once");
        let mut s = VectorSet::with(params.clone(), 0, 4000, true);
        s.build_main = true;
        s.main = Arc::new(m);
        gb1::OWNER.store(Arc::as_ptr(&s.main.recs.root).cast::<u8>() as usize, Relaxed);
        // Every row reads the same in every form.
        {
            let f = gb1::FORMS.get().unwrap();
            let it = gb1::attach(f);
            let mut b = Vec::new();
            for x in 0..n as u32 {
                let want = s.main.recs.get(x).unwrap_or(&[]).to_vec();
                for mode in 1..=3u8 {
                    assert_eq!(gb1::row(f, mode, it, x, &mut b), &want[..], "row {x}, form {mode}");
                }
            }
        }
        println!(
            "{{\"state\":\"gb1\",\"main\":{main_n},\"rows\":{n},\"links\":{nnz},\"links_per_vector\":{:.2},\"width\":{},\"record_bytes\":{rec_bytes},\"record_bytes_per_vector\":{:.1},\"matrix_bytes\":{mat_bytes},\"matrix_bytes_per_vector\":{:.1},\"ap_bytes\":{ap_bytes},\"aj_bytes\":{aj_bytes},\"arrays_bytes_per_vector\":{:.1},\"csr_bytes_per_vector\":{:.1},\"row_bits\":{rbits},\"col_bits\":{cbits},\"offset_bits\":{obits},\"iso\":{iso},\"build_ms\":{build_ms:.1}}}",
            nnz as f64 / main_n as f64,
            params.width,
            rec_bytes as f64 / main_n as f64,
            mat_bytes as f64 / main_n as f64,
            (ap_bytes + aj_bytes) as f64 / main_n as f64,
            csr_bytes as f64 / main_n as f64,
        );
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let truth = truth10(&store, &ids, &qs, 8);
        let arms = [("A_records", 0u8), ("B_iterator", 1), ("C_arrays", 2), ("A0_csr", 3)];
        for (_, mode) in arms {
            gb1::MODE.store(mode, Relaxed);
            for q in &qs {
                let _ = s.query(&store, q, 10);
            }
        }
        for &ef in &efs {
            let mut ss = s.clone();
            ss.params.ef_runtime = ef;
            // A's results and distance count, the reference every form is checked against.
            gb1::MODE.store(0, Relaxed);
            let (base_res, base_st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
            for round in 0..rounds {
                for a in 0..arms.len() {
                    let (arm, mode) = arms[(a + round) % arms.len()];
                    gb1::MODE.store(mode, Relaxed);
                    let (res, st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
                    println!(
                        "{{\"arm\":\"{arm}\",\"main\":{main_n},\"ef\":{ef},\"round\":{round},\"pos\":{a},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"differs_from_a\":{},\"dist_equal_a\":{}}}",
                        j2_recall(&res, &truth),
                        st.dist,
                        st.wall,
                        st.cpu,
                        j2_diff(&res, &base_res),
                        st.dist.to_bits() == base_st.dist.to_bits()
                    );
                }
            }
        }
        gb1::MODE.store(0, Relaxed);
    }

    /// SPIKE VL1: SIFT's first `n` vectors in a fresh store, and the graph by the CREATE INDEX
    /// path (M 32) over the first `main_n` of them.
    fn vl1_setup(
        n: usize,
        main_n: usize,
    ) -> (AttributeStore, Vec<u64>, VectorParams, VectorIndex) {
        use std::io::Read;
        let base = std::env::var("J1_BASE")
            .unwrap_or_else(|_| "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin".into());
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; n * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let pool: Vec<Vec<f32>> = buf
            .chunks_exact(128 * 4)
            .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            .collect();
        drop(buf);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..n as u64).collect();
        for c in ids.chunks(4096) {
            let vs: Vec<Vec<f32>> = c.iter().map(|&i| pool[i as usize].clone()).collect();
            put_rows(&mut store, c, &vs);
        }
        drop(pool);
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids[..main_n], 4, true);
        eprintln!("VL1 main {main_n} of {n} built {:.1}s", t.elapsed().as_secs_f64());
        (store, ids, params, m)
    }

    /// SPIKE VL1: a records store's bytes by length, as `vl1::PRecords::bytes` counts them.
    fn vl1_records_bytes(r: &Records) -> (usize, usize, usize) {
        let (mut dirs, mut blocks, mut data) = (r.root.len() * 8, 0, 0);
        for p in r.root.iter().flatten() {
            dirs += 16 + FANOUT * 8;
            for b in p.blocks.iter().flatten() {
                blocks += 16 + std::mem::size_of::<Block>();
                data += b.recs.len() * 4;
            }
        }
        (dirs, blocks, data)
    }

    /// SPIKE VL1 (#4030), reads and memory: rows of their own length packed inside today's blocks.
    /// GB1's graph and checks: one graph by the CREATE INDEX path over the first `VL1_MAIN` SIFT
    /// vectors (M 32), each record's links sorted once, in place. Forms: A the records as today
    /// (71 slots, EMPTY-padded, a scan for the first empty slot); A1 the records with a link count
    /// per row in the block's struct (no scan); V packed blocks (u16 offsets, links back to back);
    /// A0 a plain Rust CSR. Every row checked equal in every form; 1,000 queries at `VL1_EFS`,
    /// `VL1_ROUNDS` interleaved rounds, order rotated, results and distance counts checked against
    /// A's. Then bytes per vector of every form with dense ids, and of A and V with ids spread 1 in
    /// 4 and 1 in 100 (id i relabelled to 4i or 100i, its links too).
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn packed_rows_reads() {
        use std::sync::atomic::Ordering::Relaxed;

        use super::vl1::{self, CBlock, Forms, PRecords, VBlock};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("VL1_MAIN", "200000").parse().unwrap();
        let rounds: usize = env("VL1_ROUNDS", "5").parse().unwrap();
        let efs: Vec<usize> = env("VL1_EFS", "10,40,100").split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(p1::early(), 0, "VL1 needs FALKORDB_VECTOR_P1_EARLY=0");
        let (store, ids, params, mut m) = vl1_setup(main_n, main_n);
        let rec_ids: Vec<u32> = m.recs.ids().collect();
        let mut nnz = 0usize;
        for &x in &rec_ids {
            let mut l = m.recs.get(x).unwrap().to_vec();
            l.sort_unstable();
            nnz += l.len();
            m.recs.set(x, &l);
        }
        let n = m.recs.end;
        let mut a1 = PRecords::<CBlock>::new(params.width);
        let mut v = PRecords::<VBlock>::new(params.width);
        let mut csr_p = vec![0u32; n + 1];
        let mut csr_j: Vec<u32> = Vec::with_capacity(nnz);
        for x in 0..n {
            if let Some(l) = m.recs.get(x as u32) {
                a1.set(x as u32, l);
                v.set(x as u32, l);
                csr_j.extend_from_slice(l);
            }
            csr_p[x + 1] = csr_j.len() as u32;
        }
        a1.shrink();
        v.shrink();
        // Memory, dense: bytes by length (directory, block structs, data) per vector.
        let per = |(d, b, x): (usize, usize, usize), k: usize| -> String {
            format!(
                "{{\"dirs\":{d},\"blocks\":{b},\"data\":{x},\"per_vector\":{:.1},\"data_per_vector\":{:.1}}}",
                (d + b + x) as f64 / k as f64,
                x as f64 / k as f64
            )
        };
        let csr_bytes = (csr_p.len() + csr_j.len()) * 4;
        println!(
            "{{\"memory\":\"dense\",\"main\":{main_n},\"links_per_vector\":{:.2},\"A\":{},\"A_records_bytes_as_counted_today\":{},\"A1\":{},\"V\":{},\"A0_csr_per_vector\":{:.1}}}",
            nnz as f64 / main_n as f64,
            per(vl1_records_bytes(&m.recs), main_n),
            m.recs.bytes(),
            per(a1.bytes(), main_n),
            per(v.bytes(), main_n),
            csr_bytes as f64 / main_n as f64
        );
        // Memory, spread ids: id i relabelled to f * i, its links too; A and V; every row checked.
        for f in [4u32, 100] {
            let mut ra = Records::new(params.width);
            let mut rv = PRecords::<VBlock>::new(params.width);
            for x in 0..n as u32 {
                if let Some(l) = m.recs.get(x) {
                    let lr: Vec<u32> = l.iter().map(|&y| y * f).collect();
                    ra.set(x * f, &lr);
                    rv.set(x * f, &lr);
                }
            }
            rv.shrink();
            for x in 0..n as u32 {
                if let Some(l) = m.recs.get(x) {
                    let lr: Vec<u32> = l.iter().map(|&y| y * f).collect();
                    assert_eq!(ra.get(x * f).unwrap(), &lr[..], "spread A row {x}");
                    assert_eq!(rv.get(x * f).unwrap(), &lr[..], "spread V row {x}");
                }
            }
            println!(
                "{{\"memory\":\"spread_1_in_{f}\",\"main\":{main_n},\"A\":{},\"V\":{},\"A0_csr_offsets_over_the_id_range_per_vector\":{:.1}}}",
                per(vl1_records_bytes(&ra), main_n),
                per(rv.bytes(), main_n),
                ((n * f as usize + 1) * 4 + nnz * 4) as f64 / main_n as f64
            );
        }
        assert!(vl1::FORMS.set(Forms { a1, v, csr_p, csr_j }).is_ok(), "VL1 forms set once");
        let mut s = VectorSet::with(params.clone(), 0, 4000, true);
        s.build_main = true;
        s.main = Arc::new(m);
        vl1::OWNER.store(Arc::as_ptr(&s.main.recs.root).cast::<u8>() as usize, Relaxed);
        {
            let f = vl1::FORMS.get().unwrap();
            for x in 0..n as u32 {
                let want = s.main.recs.get(x).unwrap_or(&[]);
                for mode in 1..=3u8 {
                    assert_eq!(vl1::row(f, mode, x), want, "row {x}, form {mode}");
                }
            }
        }
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let truth = truth10(&store, &ids, &qs, 8);
        let arms = [("A_records", 0u8), ("A1_count", 1), ("V_packed", 2), ("A0_csr", 3)];
        for (_, mode) in arms {
            vl1::MODE.store(mode, Relaxed);
            for q in &qs {
                let _ = s.query(&store, q, 10);
            }
        }
        for &ef in &efs {
            let mut ss = s.clone();
            ss.params.ef_runtime = ef;
            vl1::MODE.store(0, Relaxed);
            let (base_res, base_st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
            for round in 0..rounds {
                for a in 0..arms.len() {
                    let (arm, mode) = arms[(a + round) % arms.len()];
                    vl1::MODE.store(mode, Relaxed);
                    let (res, st) = j2_time(&qs, |q| (ss.query(&store, q, 10), 0, 0));
                    println!(
                        "{{\"arm\":\"{arm}\",\"main\":{main_n},\"ef\":{ef},\"round\":{round},\"pos\":{a},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"differs_from_a\":{},\"dist_equal_a\":{}}}",
                        j2_recall(&res, &truth),
                        st.dist,
                        st.wall,
                        st.cpu,
                        j2_diff(&res, &base_res),
                        st.dist.to_bits() == base_st.dist.to_bits()
                    );
                }
            }
        }
        vl1::MODE.store(0, Relaxed);
    }

    /// SPIKE VL1 writes: a form the logged edits replay into.
    trait Vl1Rows: Clone {
        fn put(
            &mut self,
            id: u32,
            l: &[u32],
        );
        fn rm(
            &mut self,
            id: u32,
        );
        fn row(
            &self,
            id: u32,
        ) -> Option<&[u32]>;
        fn rows(&self) -> usize;
        /// Blocks and bytes copy-on-write has copied so far (cumulative).
        fn copied(&self) -> (u64, u64);
    }

    impl Vl1Rows for Records {
        fn put(
            &mut self,
            id: u32,
            l: &[u32],
        ) {
            self.set(id, l);
        }

        fn rm(
            &mut self,
            id: u32,
        ) {
            self.remove(id);
        }

        fn row(
            &self,
            id: u32,
        ) -> Option<&[u32]> {
            self.get(id)
        }

        fn rows(&self) -> usize {
            self.count
        }

        fn copied(&self) -> (u64, u64) {
            use std::sync::atomic::Ordering::Relaxed;
            (
                w1::C[w1::COW_BLOCKS].load(Relaxed),
                w1::C[w1::COW_BLOCK_B].load(Relaxed) + w1::C[w1::COW_DIR_B].load(Relaxed),
            )
        }
    }

    impl Vl1Rows for super::vl1::PRecords<super::vl1::VBlock> {
        fn put(
            &mut self,
            id: u32,
            l: &[u32],
        ) {
            self.set(id, l);
        }

        fn rm(
            &mut self,
            id: u32,
        ) {
            self.remove(id);
        }

        fn row(
            &self,
            id: u32,
        ) -> Option<&[u32]> {
            self.get(id)
        }

        fn rows(&self) -> usize {
            self.count
        }

        fn copied(&self) -> (u64, u64) {
            (self.copied_blocks, self.copied_bytes)
        }
    }

    /// SPIKE VL1: replay `log` into a clone of `base` with a version held, as a writer holds the
    /// published one: from the start (`per_mark` false: the merge, against the published main), or
    /// renewed at each mark (`per_mark` true: one version per inserted vector). The result, ns per
    /// edit, wall ns, blocks and bytes copied.
    fn vl1_replay<R: Vl1Rows>(
        base: &R,
        log: &[super::vl1::Edit],
        per_mark: bool,
    ) -> (R, Vec<u64>, u64, u64, u64) {
        use super::vl1::Edit;
        let mut r = base.clone();
        let mut held = r.clone();
        let (b0, y0) = r.copied();
        let mut ns = Vec::with_capacity(log.len());
        let t0 = std::time::Instant::now();
        for e in log {
            match e {
                Edit::Set(id, l, _) => {
                    let t = std::time::Instant::now();
                    r.put(*id, l);
                    ns.push(t.elapsed().as_nanos() as u64);
                }
                Edit::Remove(id) => {
                    let t = std::time::Instant::now();
                    r.rm(*id);
                    ns.push(t.elapsed().as_nanos() as u64);
                }
                Edit::Mark => {
                    if per_mark {
                        held = r.clone();
                    }
                }
            }
        }
        let wall = t0.elapsed().as_nanos() as u64;
        drop(held);
        let (b1, y1) = r.copied();
        (r, ns, wall, b1 - b0, y1 - y0)
    }

    /// SPIKE VL1 (#4030), writes: the real edits the records see, replayed into A (records) and V
    /// (packed blocks). Main of `VL1_MAIN` - 4,096 SIFT vectors by the CREATE INDEX path; the next
    /// 4,096 inserted one at a time into W (F 4,096: W freezes once, the frozen graph), W's edits
    /// logged with a mark after each vector (W2); then the merge of that graph into main (4
    /// threads), its edits logged (W1). W1 replays from the pre-merge main with a copy of it held
    /// (the published main); W2 from an empty graph, a copy held across each vector's edits (one
    /// version per vector). `VL1_WROUNDS` rounds, the forms' order alternating; ns per edit
    /// (`Instant` around each), wall, blocks and bytes copied; replayed rows checked equal across
    /// forms and to the real result (main', the frozen graph).
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn packed_rows_writes() {
        use super::vl1::{self, Edit, PRecords, VBlock};
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let n: usize = env("VL1_MAIN", "200000").parse().unwrap();
        let rounds: usize = env("VL1_WROUNDS", "5").parse().unwrap();
        let f = 4096usize;
        let (store, ids, params, m) = vl1_setup(n, n - f);
        let mut s = VectorSet::with(params.clone(), 0, f, true);
        s.build_main = true;
        s.main = Arc::new(m);
        vl1::start();
        let t = std::time::Instant::now();
        for &id in &ids[n - f..] {
            s.apply(&mut vec![(id, true)], &store);
            vl1::push(Edit::Mark);
        }
        let wlog = vl1::stop();
        eprintln!(
            "VL1 {f} into W {:.1}s: frozen {}, W live {}",
            t.elapsed().as_secs_f64(),
            s.frozen.len(),
            s.w.live()
        );
        assert_eq!(s.frozen.len(), 1, "W froze once");
        let input = s.merge_input().unwrap();
        vl1::start();
        let (m2, st) = merge(&input, &store, 4, 0);
        let mlog = vl1::stop();
        println!(
            "{{\"merge\":{n},\"inserted\":{},\"rounds\":{},\"wall_ms\":{:.1},\"blocks_copied\":{},\"blocks_total\":{},\"rows_after\":{}}}",
            st.inserted,
            st.rounds,
            st.ns_total as f64 / 1e6,
            st.blocks_copied,
            st.blocks_total,
            m2.recs.count
        );
        let kinds = |log: &[Edit]| -> String {
            let mut k = [0u64; 5];
            let mut links = 0usize;
            for e in log {
                match e {
                    Edit::Set(_, l, kind) => {
                        k[*kind as usize] += 1;
                        links += l.len();
                    }
                    Edit::Remove(_) => k[3] += 1,
                    Edit::Mark => k[4] += 1,
                }
            }
            format!(
                "\"edits\":{},\"new_rows\":{},\"link_appended\":{},\"replaced\":{},\"removed\":{},\"marks\":{},\"links_written\":{links}",
                k[0] + k[1] + k[2] + k[3],
                k[0],
                k[1],
                k[2],
                k[3],
                k[4]
            )
        };
        let pct = |v: &[u64], p: usize| -> u64 {
            let mut s = v.to_vec();
            s.sort_unstable();
            s[(s.len() * p / 100).min(s.len() - 1)]
        };
        for (name, log, per_mark) in [("W1_merge", &mlog, false), ("W2_w_inserts", &wlog, true)] {
            println!("{{\"log\":\"{name}\",\"n\":{n},{}}}", kinds(log));
            // The starting state and the real result each replay must reach.
            let (base_a, want): (Records, &Records) = if per_mark {
                (Records::new(params.width), &input.consumed[0].recs)
            } else {
                (input.main.recs.clone(), &m2.recs)
            };
            let mut base_v = PRecords::<VBlock>::new(params.width);
            for x in base_a.ids() {
                base_v.set(x, base_a.get(x).unwrap());
            }
            base_v.shrink();
            for round in 0..rounds {
                for a in 0..2 {
                    let (form, (rows, ns, wall, blocks, bytes)) = if (a + round) % 2 == 0 {
                        let (r, ns, wall, b, y) = vl1_replay(&base_a, log, per_mark);
                        let ok = r.rows() == want.count && want.ids().all(|x| r.row(x) == want.get(x));
                        ("A_records", (ok, ns, wall, b, y))
                    } else {
                        let (r, ns, wall, b, y) = vl1_replay(&base_v, log, per_mark);
                        let ok = r.rows() == want.count && want.ids().all(|x| r.row(x) == want.get(x));
                        ("V_packed", (ok, ns, wall, b, y))
                    };
                    println!(
                        "{{\"replay\":\"{name}\",\"form\":\"{form}\",\"n\":{n},\"round\":{round},\"pos\":{a},\"edits\":{},\"wall_ms\":{:.2},\"ns_p50\":{},\"ns_p99\":{},\"ns_mean\":{:.0},\"blocks_copied\":{blocks},\"bytes_copied\":{bytes},\"rows_equal_real\":{rows}}}",
                        ns.len(),
                        wall as f64 / 1e6,
                        pct(&ns, 50),
                        pct(&ns, 99),
                        ns.iter().sum::<u64>() as f64 / ns.len() as f64
                    );
                }
            }
        }
    }

    /// SPIKE J2: one arm's pass over `qs` in order on this thread: results, and per query wall and
    /// CPU µs, distances, lookups, `f`'s third value summed (in `extra`), its second kept (`masks`).
    struct J2Stat {
        wall: f64,
        cpu: f64,
        dist: f64,
        lk: f64,
        extra: u64,
        masks: Vec<u64>,
    }

    fn j2_time(
        qs: &[Vec<f32>],
        mut f: impl FnMut(&[f32]) -> (Vec<(u64, f32)>, u64, u32),
    ) -> (Vec<Vec<(u64, f32)>>, J2Stat) {
        use std::sync::atomic::Ordering::Relaxed;
        let e0 = w1::C[w1::Q_DIST].load(Relaxed);
        let l0 = w1::C[w1::Q_LOOKUPS].load(Relaxed);
        let mut res = Vec::with_capacity(qs.len());
        let mut masks = Vec::with_capacity(qs.len());
        let mut extra = 0u64;
        let c0 = thread_cpu_ns();
        let t0 = std::time::Instant::now();
        for q in qs {
            let (r, mk, b) = f(q);
            res.push(r);
            masks.push(mk);
            extra += u64::from(b);
        }
        let n = qs.len() as f64;
        let st = J2Stat {
            wall: t0.elapsed().as_nanos() as f64 / 1e3 / n,
            cpu: (thread_cpu_ns() - c0) as f64 / 1e3 / n,
            dist: (w1::C[w1::Q_DIST].load(Relaxed) - e0) as f64 / n,
            lk: (w1::C[w1::Q_LOOKUPS].load(Relaxed) - l0) as f64 / n,
            extra,
            masks,
        };
        (res, st)
    }

    fn j2_recall(
        res: &[Vec<(u64, f32)>],
        truth: &[Vec<u64>],
    ) -> f64 {
        let hits: usize = res.iter().zip(truth).map(|(r, t)| r.iter().filter(|x| t.contains(&x.0)).count()).sum();
        hits as f64 / (res.len() * 10) as f64
    }

    /// SPIKE J2: queries whose results differ from `base` (ids and distance bits, in order).
    fn j2_diff(
        res: &[Vec<(u64, f32)>],
        base: &[Vec<(u64, f32)>],
    ) -> i64 {
        res.iter()
            .zip(base)
            .filter(|(a, b)| {
                a.len() != b.len() || a.iter().zip(b.iter()).any(|(x, y)| x.0 != y.0 || x.1.to_bits() != y.1.to_bits())
            })
            .count() as i64
    }

    /// SPIKE J2: queries whose result id sets differ from `base`.
    fn j2_diff_sets(
        res: &[Vec<(u64, f32)>],
        base: &[Vec<(u64, f32)>],
    ) -> i64 {
        res.iter()
            .zip(base)
            .filter(|(a, b)| {
                let mut x: Vec<u64> = a.iter().map(|v| v.0).collect();
                let mut y: Vec<u64> = b.iter().map(|v| v.0).collect();
                x.sort_unstable();
                y.sort_unstable();
                x != y
            })
            .count() as i64
    }

    /// SPIKE J2: J1's backlog states (same seeds, same workloads). Q1 (`J2_Q` has 1): today's
    /// dead check (A) against one read of a newest-graph map per check (A1) and none (A0), ef 10
    /// and 40, `J2_R1` (5) interleaved rounds, results checked identical. Q2 (`J2_Q` has 2): F
    /// (global queue, a beam per graph, m in {1, 3}, eps in {0, .25, 1}) and E (probe of width w in
    /// {2, 4}, refine graphs within (1 + eps) x tau, eps in {0, .25}) over `J2_EFS`, A at `J2_A_EFS`,
    /// `J2_R2` (3) rounds; round 0 also runs F with m = eps = inf, checked against A. One JSON line
    /// per cell and round.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn dead_checks_and_beams() {
        use std::io::Read;
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("J1_MAIN", "200000").parse().unwrap();
        let f: usize = env("J1_F", "4000").parse().unwrap();
        let sizes: Vec<usize> = env("J1_SIZES", "16,48").split(',').map(|x| x.parse().unwrap()).collect();
        let works: Vec<String> = env("J1_WORK", "random,topics").split(',').map(String::from).collect();
        let parts = env("J2_Q", "1,2");
        let rounds1: usize = env("J2_R1", "5").parse().unwrap();
        let rounds2: usize = env("J2_R2", "3").parse().unwrap();
        let efs2: Vec<usize> = env("J2_EFS", "10,20,40,100,200").split(',').map(|x| x.parse().unwrap()).collect();
        let a_efs: Vec<usize> = env("J2_A_EFS", "10,20").split(',').map(|x| x.parse().unwrap()).collect();
        let pool_n: usize = env("J1_POOL", "1000000").parse().unwrap();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..pool_n as u64).collect();
        for c in ids.chunks(4096) {
            let mut buf = vec![0u8; c.len() * 128 * 4];
            fh.read_exact(&mut buf).unwrap();
            let vs: Vec<Vec<f32>> = buf
                .chunks_exact(128 * 4)
                .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
                .collect();
            put_rows(&mut store, c, &vs);
        }
        eprintln!("J2 store {pool_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids[..main_n], 4, true);
        let main = Arc::new(m);
        eprintln!("J2 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let backlog = |ins: &[u64]| -> VectorSet {
            let t = std::time::Instant::now();
            let mut s = VectorSet::with(params.clone(), 0, f, true);
            s.build_main = true;
            s.main = main.clone();
            for &id in ins {
                s.apply(&mut vec![(id, true)], &store);
            }
            assert_eq!(s.w.live(), 0, "W empty when queried");
            s.w = Arc::new(VectorIndex::new(params.clone(), 0));
            eprintln!("J2 {} into W {:.1}s: frozen {}", ins.len(), t.elapsed().as_secs_f64(), s.frozen.len());
            s
        };
        let mut rng = 0x4A31_5EED_u64;
        let mut next = move || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let shuffle = |v: &mut Vec<u64>, next: &mut dyn FnMut() -> u64| {
            for i in (1..v.len()).rev() {
                let j = (next() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
        };
        let run_state = |work: &str, frozen: usize, s: &VectorSet, qs: &[Vec<f32>]| {
            let live: Vec<u64> = std::iter::once(s.main.as_ref())
                .chain(s.frozen.iter().map(AsRef::as_ref))
                .flat_map(|g| g.recs.ids().map(u64::from).collect::<Vec<_>>())
                .collect();
            let truth = truth10(&store, &live, qs, 8);
            // Q1's map, also the owner of each id for E's probe misses (each id in one graph here).
            let t = std::time::Instant::now();
            let list = s.j1_list();
            let end = list.iter().map(|g| g.recs.end).max().unwrap_or(0);
            let mut newest = vec![u16::MAX; end];
            for (gi, g) in list.iter().enumerate() {
                for x in g.recs.ids() {
                    newest[x as usize] = gi as u16;
                }
                for x in g.dead.iter() {
                    if (x as usize) < end {
                        newest[x as usize] = gi as u16;
                    }
                }
            }
            SCRATCH.with(|sc| sc.borrow_mut().newest = newest.clone());
            // SPIKE M1: the map as a copy-on-write B-tree, kept as production would: one
            // `insert_batch` per freeze, oldest graph first, while a reader holds the previous
            // version. Per freeze: the batch's time and the bytes of leaf pages the new version does
            // not share with the previous one. Then a merge's cleanup: the oldest half of the frozen
            // graphs' tuples removed in one `remove_batch`, on a snapshot.
            let mut tree: CowBTree<256, 256, 4> = CowBTree::new();
            let (mut freeze_us, mut fresh_bytes) = (vec![], vec![]);
            let mut prev_leaves: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut batches: Vec<Vec<(u64, u64)>> = vec![];
            for (gi, g) in list.iter().enumerate().skip(1) {
                let doc = u64::from(u32::MAX - gi as u32);
                let mut batch: Vec<(u64, u64)> = g.recs.ids().map(|x| (u64::from(x), doc)).collect();
                batch.extend(g.dead.iter().map(|x| (u64::from(x), doc)));
                batch.sort_unstable();
                batch.dedup();
                let reader = tree.clone();
                let t = std::time::Instant::now();
                tree.insert_batch(&batch);
                freeze_us.push(t.elapsed().as_secs_f64() * 1e6);
                let leaves = tree.leaves();
                fresh_bytes.push(
                    leaves.iter().filter(|(_, a)| !prev_leaves.contains(&(a.as_ptr() as usize))).map(|(_, a)| a.len()).sum::<usize>(),
                );
                prev_leaves = leaves.iter().map(|(_, a)| a.as_ptr() as usize).collect();
                drop(reader);
                batches.push(batch);
            }
            let leaves = tree.leaves();
            let compact = leaves.iter().filter(|(f, _)| matches!(f, crate::index::falkordb::data_structures::cow_btree::LeafFormat::Compact)).count();
            let entries = tree.len();
            let mut consumed: Vec<(u64, u64)> = batches[..batches.len() / 2].concat();
            consumed.sort_unstable();
            let mut after = tree.clone();
            let tr = std::time::Instant::now();
            after.remove_batch(&consumed);
            let remove_us = tr.elapsed().as_secs_f64() * 1e6;
            assert_eq!(after.len(), entries - consumed.len(), "cleanup removed exactly the consumed tuples");
            drop(after);
            // Every id's newest graph from the tree matches the array map.
            for (x, &gi) in newest.iter().enumerate() {
                if gi == u16::MAX {
                    continue;
                }
                let t = tree.first_doc(x as u64).map_or(0, |d| u64::from(u32::MAX) - d);
                assert_eq!(t, u64::from(gi), "tree and array agree on id {x}");
            }
            let mut fu = freeze_us.clone();
            fu.sort_by(f64::total_cmp);
            let mut fb = fresh_bytes.clone();
            fb.sort_unstable();
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{frozen},\"state\":\"m1_tree\",\"entries\":{entries},\"leaves\":{},\"compact_leaves\":{compact},\"heap_bytes\":{},\"array_bytes\":{},\"freeze_batch_us_median\":{:.1},\"freeze_batch_us_max\":{:.1},\"freeze_fresh_leaf_bytes_median\":{},\"freeze_fresh_leaf_bytes_max\":{},\"freeze_us\":{:?},\"freeze_fresh_bytes\":{:?},\"cleanup_tuples\":{},\"cleanup_remove_us\":{remove_us:.1}}}",
                leaves.len(),
                tree.heap_bytes(),
                newest.len() * 2,
                fu[fu.len() / 2],
                fu[fu.len() - 1],
                fb[fb.len() / 2],
                fb[fb.len() - 1],
                freeze_us.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>(),
                fresh_bytes,
                consumed.len(),
            );
            SCRATCH.with(|sc| sc.borrow_mut().tree = Some(tree.clone()));
            // SPIKE M1b: the map as a paged copy-on-write array (`CowVec<u16>`, 0 = main), kept
            // like the tree: per freeze, the graph's ids set while a reader holds the previous
            // version; the batch's time and the pages the new version does not share.
            let mut cow: CowVec<u16> = CowVec::new(0);
            let (mut cfreeze_us, mut cfresh) = (vec![], vec![]);
            for (gi, batch) in batches.iter().enumerate() {
                let reader = cow.clone();
                let t = std::time::Instant::now();
                for &(x, _) in batch {
                    cow.set(x as usize, (gi + 1) as u16);
                }
                cfreeze_us.push(t.elapsed().as_secs_f64() * 1e6);
                cfresh.push(
                    cow.pages.iter().enumerate().filter(|(i, p)| reader.pages.get(*i).is_none_or(|r| !Arc::ptr_eq(r, p))).count()
                        * COW_PAGE
                        * 2,
                );
                drop(reader);
            }
            for (x, &gi) in newest.iter().enumerate() {
                if gi != u16::MAX {
                    assert_eq!(cow.get(x), gi, "paged array and array agree on id {x}");
                }
            }
            cfreeze_us.sort_by(f64::total_cmp);
            let mut cf = cfresh.clone();
            cf.sort_unstable();
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{frozen},\"state\":\"m1b_cow\",\"pages\":{},\"page_bytes\":{},\"freeze_us_median\":{:.1},\"freeze_us_max\":{:.1},\"freeze_fresh_bytes_median\":{},\"freeze_fresh_bytes_max\":{},\"freeze_fresh_bytes\":{:?}}}",
                cow.pages.len(),
                cow.pages.len() * COW_PAGE * 2,
                cfreeze_us[cfreeze_us.len() / 2],
                cfreeze_us[cfreeze_us.len() - 1],
                cf[cf.len() / 2],
                cf[cf.len() - 1],
                cfresh,
            );
            SCRATCH.with(|sc| sc.borrow_mut().cow = Some(cow.clone()));
            let holders: Vec<Vec<u16>> = truth
                .iter()
                .map(|t| {
                    let mut h: Vec<u16> = t.iter().map(|&x| newest[x as usize]).collect();
                    h.sort_unstable();
                    h.dedup();
                    h
                })
                .collect();
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{frozen},\"state\":1,\"live\":{},\"graphs\":{},\"map_ids\":{end},\"map_build_ms\":{:.1},\"graphs_holding_truth_per_q\":{:.2}}}",
                live.len(),
                list.len(),
                t.elapsed().as_secs_f64() * 1e3,
                holders.iter().map(Vec::len).sum::<usize>() as f64 / qs.len() as f64
            );
            for q in qs {
                let _ = s.query(&store, q, 10);
            }
            let pre = |arm: &str, ef: usize, round: usize, m: i64, w: i64, eps: f64| {
                format!("\"work\":\"{work}\",\"frozen\":{frozen},\"arm\":\"{arm}\",\"ef\":{ef},\"round\":{round},\"m\":{m},\"w\":{w},\"eps\":{eps}")
            };
            if parts.contains('1') {
                for ef in [10usize, 40] {
                    let mut ss = s.clone();
                    ss.params.ef_runtime = ef;
                    let mut base: Vec<Vec<(u64, f32)>> = vec![];
                    for round in 0..rounds1 {
                        for arm in ["A", "A1", "A1t", "A1c", "A0"] {
                            let (res, st) = j2_time(qs, |q| {
                                let r = match arm {
                                    "A" => ss.query(&store, q, 10),
                                    "A1" => ss.query_j2(&store, q, 10, 1),
                                    "A1t" => ss.query_j2(&store, q, 10, 3),
                                    "A1c" => ss.query_j2(&store, q, 10, 4),
                                    _ => ss.query_j2(&store, q, 10, 2),
                                };
                                (r, 0, 0)
                            });
                            if round == 0 && arm == "A" {
                                base = res.clone();
                            }
                            let diff = if round == 0 { j2_diff(&res, &base) } else { -1 };
                            println!(
                                "{{\"q\":1,{},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"lookups_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"differs_from_A\":{diff}}}",
                                pre(arm, ef, round, -1, -1, -1.0),
                                j2_recall(&res, &truth), st.dist, st.lk, st.wall, st.cpu
                            );
                        }
                    }
                }
            }
            if parts.contains('3') {
                // SPIKE J3: every graph's search seeded with P sample entry points (its entry and
                // every (n / P)-th live id in id order, n its live records) as its first batch,
                // against the entry alone (P = 0); all with the map's dead check (A1), so the gain
                // is the search's. ef over `J3_EFS`, `J3_R` rounds, order rotated per round.
                let ps: Vec<usize> = env("J3_P", "0,8,32,128").split(',').map(|x| x.parse().unwrap()).collect();
                let efs3: Vec<usize> = env("J3_EFS", "10,20,40,100").split(',').map(|x| x.parse().unwrap()).collect();
                let rounds3: usize = env("J3_R", "3").parse().unwrap();
                let seeds: Vec<Vec<Vec<u32>>> = ps
                    .iter()
                    .map(|&p| {
                        list.iter()
                            .map(|g| {
                                if p == 0 || g.entry == EMPTY {
                                    return vec![];
                                }
                                let ids: Vec<u32> = g.recs.ids().filter(|&x| !g.dead.contains(x)).collect();
                                let step = (ids.len() / p).max(1);
                                let mut e = vec![g.entry];
                                e.extend(ids.iter().step_by(step).take(p).copied().filter(|&x| x != g.entry));
                                e
                            })
                            .collect()
                    })
                    .collect();
                for &ef in &efs3 {
                    let mut ss = s.clone();
                    ss.params.ef_runtime = ef;
                    for round in 0..rounds3 {
                        for a in 0..ps.len() {
                            let pi = (a + round) % ps.len();
                            SCRATCH.with(|sc| sc.borrow_mut().j3.clone_from(&seeds[pi]));
                            let (res, st) = j2_time(qs, |q| (ss.query_j2(&store, q, 10, 1), 0, 0));
                            SCRATCH.with(|sc| sc.borrow_mut().j3.clear());
                            println!(
                                "{{\"q\":3,{},\"p\":{},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1}}}",
                                pre(&format!("S{}", ps[pi]), ef, round, -1, -1, -1.0),
                                ps[pi],
                                j2_recall(&res, &truth),
                                st.dist,
                                st.wall,
                                st.cpu
                            );
                        }
                    }
                }
            }
            if parts.contains('2') {
                let fset: Vec<(usize, f32)> =
                    [1usize, 3].iter().flat_map(|&m| [0.0f32, 0.25, 1.0].map(|e| (m, e))).collect();
                let eset: Vec<(usize, f32)> =
                    [2usize, 4].iter().flat_map(|&w| [0.0f32, 0.25].map(|e| (w, e))).collect();
                for round in 0..rounds2 {
                    for &ef in &efs2 {
                        let mut ss = s.clone();
                        ss.params.ef_runtime = ef;
                        let line = |arm: &str, m: i64, w: i64, eps: f64, res: &[Vec<(u64, f32)>], st: &J2Stat, diff: i64| {
                            let refined = st.masks.iter().map(|x| x.count_ones() as u64).sum::<u64>() as f64 / qs.len() as f64;
                            let (mut held, mut missed) = (0usize, 0usize);
                            if arm == "E" {
                                for (h, &mk) in holders.iter().zip(&st.masks) {
                                    held += h.len();
                                    missed += h.iter().filter(|&&g| mk >> g & 1 == 0).count();
                                }
                            }
                            println!(
                                "{{\"q\":2,{},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"lookups_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"graphs_beyond\":{:.2},\"refined\":{refined:.2},\"probe_miss\":{:.4},\"differs_from_A\":{diff}}}",
                                pre(arm, ef, round, m, w, eps),
                                j2_recall(res, &truth), st.dist, st.lk, st.wall, st.cpu,
                                st.extra as f64 / qs.len() as f64,
                                if held > 0 { missed as f64 / held as f64 } else { -1.0 },
                            );
                        };
                        let mut base: Vec<Vec<(u64, f32)>> = vec![];
                        if a_efs.contains(&ef) {
                            let (res, st) = j2_time(qs, |q| (ss.query(&store, q, 10), 0, 0));
                            line("A", -1, -1, -1.0, &res, &st, -1);
                            base = res;
                        }
                        if round == 0 && !base.is_empty() {
                            // Check: F with m = inf and eps = inf is A in another order.
                            let (res, st) = j2_time(qs, |q| {
                                let (r, b) = ss.query_f(&store, q, 10, usize::MAX, f32::INFINITY);
                                (r, 0, b)
                            });
                            line("Finf", -1, -1, -1.0, &res, &st, j2_diff_sets(&res, &base));
                        }
                        for &(m, e) in &fset {
                            let (res, st) = j2_time(qs, |q| {
                                let (r, b) = ss.query_f(&store, q, 10, m, e);
                                (r, 0, b)
                            });
                            line("F", m as i64, -1, f64::from(e), &res, &st, -1);
                        }
                        for &(w, e) in &eset {
                            let (res, st) = j2_time(qs, |q| ss.query_e(&store, q, 10, w, e));
                            line("E", -1, w as i64, f64::from(e), &res, &st, -1);
                        }
                    }
                }
            }
        };
        for work in &works {
            match work.as_str() {
                "random" => {
                    let qs = read_f32("sift128_200000_query.bin", 0, 1000);
                    for &sz in &sizes {
                        let ins: Vec<u64> = ids[main_n..main_n + sz * f].to_vec();
                        let s = backlog(&ins);
                        run_state("random", sz, &s, &qs);
                    }
                }
                "topics" => {
                    let t = std::time::Instant::now();
                    let topics = 8usize;
                    let held = 125usize;
                    let pool: Vec<u64> = ids[main_n..].to_vec();
                    let mut centres: Vec<u64> = vec![];
                    while centres.len() < topics {
                        let c = pool[(next() % pool.len() as u64) as usize];
                        if !centres.contains(&c) {
                            centres.push(c);
                        }
                    }
                    let (sorted, _, _) = par_map(topics, &centres, |&c| {
                        let cv = store.vec_f32(c, 0).unwrap().to_vec();
                        let mut v: Vec<(f32, u64)> =
                            pool.iter().map(|&x| (sqeuclid(&cv, store.vec_f32(x, 0).unwrap()), x)).collect();
                        v.sort_by(|a, b| a.0.total_cmp(&b.0));
                        v.into_iter().map(|x| x.1).collect::<Vec<u64>>()
                    });
                    let max_per = sizes.iter().max().unwrap() * f / topics + held;
                    let core = sizes.iter().min().unwrap() * f / topics + held;
                    let mut taken = vec![false; pool_n];
                    let mut ptr = vec![0usize; topics];
                    let mut members: Vec<Vec<u64>> = vec![vec![]; topics];
                    for _ in 0..max_per {
                        for tp in 0..topics {
                            while taken[sorted[tp][ptr[tp]] as usize] {
                                ptr[tp] += 1;
                            }
                            let x = sorted[tp][ptr[tp]];
                            taken[x as usize] = true;
                            members[tp].push(x);
                        }
                    }
                    // Held out: 125 per topic from the core (the smallest size's members).
                    let mut held_ids: Vec<Vec<u64>> = vec![];
                    for m in &members {
                        let mut c = m[..core].to_vec();
                        shuffle(&mut c, &mut next);
                        c.truncate(held);
                        held_ids.push(c);
                    }
                    let qs: Vec<Vec<f32>> = (0..topics * held)
                        .map(|i| store.vec_f32(held_ids[i % topics][i / topics], 0).unwrap().to_vec())
                        .collect();
                    eprintln!(
                        "J2 topics {topics} x {max_per} assigned {:.1}s; centres {centres:?}; max rank used {:?}",
                        t.elapsed().as_secs_f64(),
                        ptr
                    );
                    for &sz in &sizes {
                        let per = sz * f / topics;
                        let mut lists: Vec<Vec<u64>> = members
                            .iter()
                            .zip(&held_ids)
                            .map(|(m, h)| m[..per + held].iter().copied().filter(|x| !h.contains(x)).collect())
                            .collect();
                        for l in &mut lists {
                            assert_eq!(l.len(), per);
                            shuffle(l, &mut next);
                        }
                        let ins: Vec<u64> = (0..per * topics).map(|i| lists[i % topics][i / topics]).collect();
                        let s = backlog(&ins);
                        run_state("topics", sz, &s, &qs);
                    }
                }
                _ => panic!("J1_WORK: random, topics"),
            }
        }
    }

    /// SPIKE FC1: fold `graphs` (oldest first) into a copy of `base`: P. With `recount`, P's
    /// in-degrees are recounted first (a freeze drops a frozen graph's; W's insert needs them).
    /// Then, per graph, its tombstones and dead records mark the id dead in P (as a tombstone
    /// when P has no live record of it), and its live records are inserted one at a time with
    /// W's own insert and settings (P keeps the frozen graphs' params: W's, L_build from
    /// `FALKORDB_VECTOR_W_LBUILD`), an older record of the id in P removed first, so the newest
    /// record per id wins. Single-threaded. Returns P and per step (vectors inserted, thread CPU
    /// ns, wall ns, distances), the recount first when done.
    fn fc1_fold(
        base: &VectorIndex,
        graphs: &[Arc<VectorIndex>],
        store: &AttributeStore,
        recount: bool,
    ) -> (VectorIndex, Vec<(u64, u64, u64, u64)>) {
        let mut p = base.clone();
        let mut per = vec![];
        if recount {
            let c0 = thread_cpu_ns();
            let t0 = std::time::Instant::now();
            p.indeg = CowVec::new(0);
            let ids: Vec<u32> = p.recs.ids().collect();
            for id in ids {
                let links = p.links(id).to_vec();
                for x in links {
                    let d = p.indeg.get(x as usize);
                    p.indeg.set(x as usize, d + 1);
                }
            }
            per.push((0, thread_cpu_ns() - c0, t0.elapsed().as_nanos() as u64, 0));
        }
        for g in graphs {
            let c0 = thread_cpu_ns();
            let t0 = std::time::Instant::now();
            let d0 = mdist();
            let mut n = 0u64;
            for x in g.dead.iter() {
                if !p.remove(u64::from(x)) && !p.dead.contains(x) {
                    p.mark_dead(x);
                }
            }
            let live: Vec<u32> = g.recs.ids().filter(|&x| !g.is_dead(x)).collect();
            for x in live {
                p.remove(u64::from(x));
                p.insert(store, u64::from(x));
                n += 1;
            }
            per.push((n, thread_cpu_ns() - c0, t0.elapsed().as_nanos() as u64, mdist() - d0));
        }
        (p, per)
    }

    /// SPIKE IC (#4030): the fold/merge insert gap, split. Targets: prefixes of SIFT1M
    /// (`IC_SIZES`, default 4,000 / 50,000 / 300,000 / 995,000), each built once by the CREATE
    /// INDEX path (`build_main`, main's settings, `IC_BUILD_T` threads). The same `IC_N` (5,000)
    /// vectors, SIFT1M's last, are inserted one at a time on this thread by `VectorIndex::insert`
    /// (W's and the fold's insert) into a clone of the target, its pages shared until written as
    /// a fold's copy is, with L_build 64 (and `IC_WIDE`, 100, on the largest); then merged into the
    /// largest by `merge` with `IC_MERGE_T` (1, 4) threads. `IC_R` (3) runs per cell. One JSON line
    /// per build and per run.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn insert_cost() {
        use std::io::Read;
        use std::sync::atomic::Ordering::Relaxed;
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let list = |k: &str, d: &str| -> Vec<usize> {
            env(k, d).split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
        };
        let sizes = list("IC_SIZES", "4000,50000,300000,995000");
        let n_ins: usize = env("IC_N", "5000").parse().unwrap();
        let reps: usize = env("IC_R", "3").parse().unwrap();
        let build_t: usize = env("IC_BUILD_T", "8").parse().unwrap();
        let wide = list("IC_WIDE", "100");
        let merge_t = list("IC_MERGE_T", "1,4");
        let total = 1_000_000usize;
        let base = env(
            "IC_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let load = || {
            std::process::Command::new("sysctl")
                .args(["-n", "vm.loadavg"])
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().replace(['{', '}'], "").trim().to_string())
                .unwrap_or_default()
        };
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut buf = vec![0u8; total * 128 * 4];
        fh.read_exact(&mut buf).unwrap();
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..total as u64).collect();
        for (k, c) in ids.chunks(4096).enumerate() {
            let vs: Vec<Vec<f32>> = buf[k * 4096 * 512..(k * 4096 + c.len()) * 512]
                .chunks_exact(512)
                .map(|r| r.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
                .collect();
            put_rows(&mut store, c, &vs);
        }
        drop(buf);
        eprintln!("IC store {total} {:.1}s", t.elapsed().as_secs_f64());
        let ins: Vec<u64> = ids[total - n_ins..].to_vec();
        let params = VectorParams::new(128, 32, 200, 10);
        let largest = *sizes.iter().max().unwrap();
        assert!(largest <= total - n_ins);
        let w1_idx = [w1::SEARCH, w1::PRUNE, w1::BACK, w1::BACK_PRUNE, w1::COW, w1::COW_N, w1::COW_B];
        for &size in &sizes {
            let l0 = load();
            let t = std::time::Instant::now();
            let c = thread_cpu_ns();
            let (mut target, wcpu) = build_main(params.clone(), 0, &store, &ids[..size], build_t, true);
            println!(
                "{{\"kind\":\"build\",\"size\":{size},\"threads\":{build_t},\"wall_s\":{:.1},\"cpu_s\":{:.1},\"load\":\"{l0}\"}}",
                t.elapsed().as_secs_f64(),
                (thread_cpu_ns() - c + wcpu) as f64 / 1e9
            );
            // In-degrees for W's insert (its reachability guard), as `fc1_fold` recounts them.
            target.indeg = CowVec::new(0);
            let tids: Vec<u32> = target.recs.ids().collect();
            for id in tids {
                let links = target.links(id).to_vec();
                for x in links {
                    let d = target.indeg.get(x as usize);
                    target.indeg.set(x as usize, d + 1);
                }
            }
            let mut widths = vec![64usize];
            if size == largest {
                widths.extend(&wide);
            }
            for &w in &widths {
                for rep in 0..reps {
                    let l0 = load();
                    let mut p = target.clone();
                    p.params.l_build = w;
                    let a0: Vec<u64> = w1_idx.iter().map(|&i| w1::C[i].load(Relaxed)).collect();
                    let i0: Vec<u64> = (0..4).map(ic::get).collect();
                    let d0 = mdist();
                    let c0 = thread_cpu_ns();
                    let t0 = std::time::Instant::now();
                    for &x in &ins {
                        p.insert(&store, x);
                    }
                    let cpu = (thread_cpu_ns() - c0) as f64 / 1e3 / n_ins as f64;
                    let wall = t0.elapsed().as_nanos() as f64 / 1e3 / n_ins as f64;
                    let dist = (mdist() - d0) as f64 / n_ins as f64;
                    let a: Vec<f64> = w1_idx
                        .iter()
                        .zip(&a0)
                        .map(|(&i, &v)| (w1::C[i].load(Relaxed) - v) as f64 / n_ins as f64)
                        .collect();
                    let iv: Vec<f64> = (0..4).map(|i| (ic::get(i) - i0[i]) as f64 / n_ins as f64).collect();
                    println!(
                        "{{\"kind\":\"insert\",\"size\":{size},\"l_build\":{w},\"rep\":{rep},\"cpu_us\":{cpu:.1},\"wall_us\":{wall:.1},\"dist\":{dist:.0},\"dist_search\":{:.0},\"dist_prune\":{:.0},\"dist_back\":{:.0},\"back_prunes\":{:.2},\"ns_per_dist\":{:.1},\"us_search\":{:.1},\"us_prune\":{:.1},\"us_back\":{:.1},\"us_back_prune\":{:.1},\"us_cow\":{:.1},\"cow_pages\":{:.2},\"cow_kb\":{:.1},\"load\":\"{l0}\"}}",
                        iv[0], iv[1], iv[2], iv[3],
                        cpu * 1e3 / dist,
                        a[0] / 1e3, a[1] / 1e3, a[2] / 1e3, a[3] / 1e3, a[4] / 1e3, a[5], a[6] / 1e3,
                    );
                }
            }
            if size == largest && !merge_t.is_empty() {
                let mut s = VectorSet::with(params.clone(), 0, n_ins, true);
                s.build_main = true;
                s.main = Arc::new(target);
                for &id in &ins {
                    s.apply(&mut vec![(id, true)], &store);
                }
                assert_eq!(s.frozen.len(), 1, "the {n_ins} inserts freeze as one graph");
                let input = s.merge_input().unwrap();
                for &th in &merge_t {
                    for rep in 0..reps {
                        let l0 = load();
                        let (m2, st) = merge(&input, &store, th, 0);
                        let n = st.inserted.max(1) as f64;
                        println!(
                            "{{\"kind\":\"merge\",\"size\":{size},\"threads\":{th},\"rep\":{rep},\"inserted\":{},\"rounds\":{},\"cpu_us_per_vec\":{:.1},\"wall_us_per_vec\":{:.1},\"dist_per_vec\":{:.0},\"ns_per_dist\":{:.1},\"cpu_search_ms\":{:.1},\"ns_search_ms\":{:.1},\"ns_back_ms\":{:.1},\"ns_apply_ms\":{:.1},\"ns_entry_ms\":{:.1},\"cpu_walk_ms\":{:.1},\"ns_walk_ms\":{:.1},\"walk_dist\":{},\"ns_blocks_ms\":{:.1},\"ns_delete_ms\":{:.1},\"cpu_total_ms\":{:.1},\"ns_total_ms\":{:.1},\"repruned\":{},\"blocks_copied\":{},\"blocks_total\":{},\"load\":\"{l0}\"}}",
                            st.inserted, st.rounds,
                            st.cpu_total as f64 / 1e3 / n,
                            st.ns_total as f64 / 1e3 / n,
                            st.dist_total as f64 / n,
                            st.cpu_total as f64 / st.dist_total.max(1) as f64,
                            st.cpu_search as f64 / 1e6, st.ns_search as f64 / 1e6,
                            st.ns_back as f64 / 1e6, st.ns_apply as f64 / 1e6, st.ns_entry as f64 / 1e6,
                            st.cpu_walk as f64 / 1e6, st.ns_walk as f64 / 1e6, st.walk_dist,
                            st.ns_blocks as f64 / 1e6, st.ns_delete as f64 / 1e6,
                            st.cpu_total as f64 / 1e6, st.ns_total as f64 / 1e6,
                            st.repruned, st.blocks_copied, st.blocks_total,
                        );
                        drop(m2);
                    }
                }
            }
        }
    }

    /// SPIKE FC1: on J2's backlog states (same setup, seeds and order, so A matches J2's), the
    /// waiting frozen graphs folded into one pending graph P by [`fc1_fold`], in three passes:
    /// the oldest n - 3 (P4's P), then 2 more (P2's P), then the newest (P1's P). Arms, per state:
    /// A (today's search over main + every frozen graph, today's dead check), A1 (the same, the
    /// newest-graph map), P1 (main + P of all n), P2 (main + P of n - 1 + the newest graph), P4
    /// (main + P of n - 3 + the newest 3), P1m / P4m (with the map), M (one CREATE INDEX build of
    /// main and every frozen graph's records: the merged floor). ef over `FC1_EFS` (10, 40), `FC1_R` (3)
    /// interleaved rounds, A first; every arm warmed once. One JSON line per arm and round, and
    /// one per fold and per W backlog (its thread CPU).
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn fold_backlog() {
        use std::io::Read;
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("J1_MAIN", "200000").parse().unwrap();
        let f: usize = env("J1_F", "4000").parse().unwrap();
        let sizes: Vec<usize> = env("J1_SIZES", "16,48").split(',').map(|x| x.parse().unwrap()).collect();
        let works: Vec<String> = env("J1_WORK", "random,topics").split(',').map(String::from).collect();
        let rounds: usize = env("FC1_R", "3").parse().unwrap();
        let do_m = env("FC1_M", "1") == "1";
        let efs: Vec<usize> = env("FC1_EFS", "10,40").split(',').map(|x| x.parse().unwrap()).collect();
        // A and A1 run only at these efs (all of `FC1_EFS` when unset).
        let a_efs: Vec<usize> = std::env::var("FC1_A_EFS")
            .map_or_else(|_| efs.clone(), |v| v.split(',').map(|x| x.parse().unwrap()).collect());
        let pool_n: usize = env("J1_POOL", "1000000").parse().unwrap();
        let base = env(
            "J1_BASE",
            "/private/tmp/claude-501/s/569783219485/scratchpad/sift1m/sift1m_base.bin",
        );
        let t = std::time::Instant::now();
        let mut fh = std::fs::File::open(&base).expect("SIFT1M raw f32");
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..pool_n as u64).collect();
        for c in ids.chunks(4096) {
            let mut buf = vec![0u8; c.len() * 128 * 4];
            fh.read_exact(&mut buf).unwrap();
            let vs: Vec<Vec<f32>> = buf
                .chunks_exact(128 * 4)
                .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
                .collect();
            put_rows(&mut store, c, &vs);
        }
        eprintln!("FC1 store {pool_n} {:.1}s", t.elapsed().as_secs_f64());
        let params = VectorParams::new(128, 32, 200, 10);
        let t = std::time::Instant::now();
        let (m, _) = build_main(params.clone(), 0, &store, &ids[..main_n], 4, true);
        let main = Arc::new(m);
        eprintln!("FC1 main {main_n} built {:.1}s", t.elapsed().as_secs_f64());
        let backlog = |work: &str, ins: &[u64]| -> VectorSet {
            let t = std::time::Instant::now();
            let c0 = thread_cpu_ns();
            let d0 = mdist();
            let mut s = VectorSet::with(params.clone(), 0, f, true);
            s.build_main = true;
            s.main = main.clone();
            for &id in ins {
                s.apply(&mut vec![(id, true)], &store);
            }
            assert_eq!(s.w.live(), 0, "W empty when queried");
            s.w = Arc::new(VectorIndex::new(params.clone(), 0));
            let wall = t.elapsed().as_secs_f64();
            let cpu = (thread_cpu_ns() - c0) as f64;
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{},\"state\":\"w_backlog\",\"inserts\":{},\"w_cpu_us_per_vec\":{:.2},\"w_wall_us_per_vec\":{:.2},\"w_dist_per_vec\":{:.1}}}",
                s.frozen.len(),
                ins.len(),
                cpu / 1e3 / ins.len() as f64,
                wall * 1e6 / ins.len() as f64,
                (mdist() - d0) as f64 / ins.len() as f64
            );
            eprintln!("FC1 {} into W {wall:.1}s: frozen {}", ins.len(), s.frozen.len());
            s
        };
        let mut rng = 0x4A31_5EED_u64;
        let mut next = move || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let shuffle = |v: &mut Vec<u64>, next: &mut dyn FnMut() -> u64| {
            for i in (1..v.len()).rev() {
                let j = (next() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
        };
        let set_map = |x: &VectorSet| {
            let list = x.j1_list();
            let end = list.iter().map(|g| g.recs.end).max().unwrap_or(0);
            let mut newest = vec![u16::MAX; end];
            for (gi, g) in list.iter().enumerate() {
                for id in g.recs.ids() {
                    newest[id as usize] = gi as u16;
                }
                for id in g.dead.iter() {
                    if (id as usize) < end {
                        newest[id as usize] = gi as u16;
                    }
                }
            }
            SCRATCH.with(|sc| sc.borrow_mut().newest = newest);
        };
        let run_state = |work: &str, frozen: usize, s: &VectorSet, qs: &[Vec<f32>]| {
            let live: Vec<u64> = std::iter::once(s.main.as_ref())
                .chain(s.frozen.iter().map(AsRef::as_ref))
                .flat_map(|g| g.recs.ids().map(u64::from).collect::<Vec<_>>())
                .collect();
            let truth = truth10(&store, &live, qs, 8);
            let n = s.frozen.len();
            assert_eq!(n, frozen);
            let fz: Vec<Arc<VectorIndex>> = s.frozen.iter().cloned().collect();
            let (p4, per4) = fc1_fold(&fz[0], &fz[1..n - 3], &store, true);
            let (p2, per2) = fc1_fold(&p4, &fz[n - 3..n - 1], &store, false);
            let (p1, per1) = fc1_fold(&p2, &fz[n - 1..n], &store, false);
            let steps: Vec<(u64, u64, u64, u64)> = per4.iter().chain(&per2).chain(&per1).copied().collect();
            let ins: u64 = steps.iter().map(|x| x.0).sum();
            let cpu: u64 = steps.iter().map(|x| x.1).sum();
            let wall: u64 = steps.iter().map(|x| x.2).sum();
            let dist: u64 = steps.iter().map(|x| x.3).sum();
            println!(
                "{{\"work\":\"{work}\",\"frozen\":{frozen},\"state\":\"fold\",\"inserted\":{ins},\"cpu_us_per_vec\":{:.2},\"wall_us_per_vec\":{:.2},\"dist_per_vec\":{:.1},\"vec_per_s_cpu\":{:.0},\"recount_us\":{:.1},\"p4_live\":{},\"p2_live\":{},\"p1_live\":{},\"steps\":{:?}}}",
                cpu as f64 / 1e3 / ins as f64,
                wall as f64 / 1e3 / ins as f64,
                dist as f64 / ins as f64,
                ins as f64 / (cpu as f64 / 1e9),
                per4[0].1 as f64 / 1e3,
                p4.live,
                p2.live,
                p1.live,
                steps,
            );
            let mk = |list: Vec<Arc<VectorIndex>>| {
                let mut x = s.clone();
                x.frozen = Arc::new(list);
                x
            };
            let s_p1 = mk(vec![Arc::new(p1)]);
            let s_p2 = mk(vec![Arc::new(p2), fz[n - 1].clone()]);
            let s_p4 = mk(vec![Arc::new(p4), fz[n - 3].clone(), fz[n - 2].clone(), fz[n - 1].clone()]);
            let mut arms: Vec<(&str, VectorSet, u8)> = vec![
                ("A", s.clone(), 0),
                ("A1", s.clone(), 1),
                ("P1", s_p1.clone(), 0),
                ("P1m", s_p1, 1),
                ("P2", s_p2, 0),
                ("P4", s_p4.clone(), 0),
                ("P4m", s_p4, 1),
            ];
            if do_m {
                let t = std::time::Instant::now();
                let (mg, _) = build_main(params.clone(), 0, &store, &live, 4, true);
                eprintln!("FC1 {work} {frozen} M {} built {:.1}s", live.len(), t.elapsed().as_secs_f64());
                let mut s_m = s.clone();
                s_m.main = Arc::new(mg);
                s_m.frozen = Arc::new(vec![]);
                arms.push(("M", s_m, 0));
            }
            let pass = |x: &VectorSet, mode: u8, q: &[f32]| {
                if mode == 0 {
                    x.query(&store, q, 10)
                } else {
                    x.query_j2(&store, q, 10, 1)
                }
            };
            for (_, x, mode) in &arms {
                if *mode == 1 {
                    set_map(x);
                }
                for q in qs {
                    let _ = pass(x, *mode, q);
                }
            }
            for &ef in &efs {
                let at: Vec<(&str, VectorSet, u8)> = arms
                    .iter()
                    .map(|(a, x, m)| {
                        let mut y = x.clone();
                        y.params.ef_runtime = ef;
                        (*a, y, *m)
                    })
                    .collect();
                let mut base: Vec<Vec<(u64, f32)>> = vec![];
                for round in 0..rounds {
                    for (arm, x, mode) in &at {
                        if (*arm == "A" || *arm == "A1") && !a_efs.contains(&ef) {
                            continue;
                        }
                        if *mode == 1 {
                            set_map(x);
                        }
                        let (res, st) = j2_time(qs, |q| (pass(x, *mode, q), 0, 0));
                        if round == 0 && *arm == "A" {
                            base = res.clone();
                        }
                        let diff = if round == 0 && !base.is_empty() { j2_diff(&res, &base) } else { -1 };
                        println!(
                            "{{\"work\":\"{work}\",\"frozen\":{frozen},\"arm\":\"{arm}\",\"ef\":{ef},\"round\":{round},\"graphs\":{},\"recall10\":{:.4},\"dist_per_q\":{:.1},\"lookups_per_q\":{:.1},\"us_per_q\":{:.1},\"cpu_us_per_q\":{:.1},\"differs_from_A\":{diff}}}",
                            x.j1_list().iter().filter(|g| g.entry != EMPTY).count(),
                            j2_recall(&res, &truth),
                            st.dist,
                            st.lk,
                            st.wall,
                            st.cpu
                        );
                    }
                }
            }
        };
        for work in &works {
            match work.as_str() {
                "random" => {
                    let qs = read_f32("sift128_200000_query.bin", 0, 1000);
                    for &sz in &sizes {
                        let ins: Vec<u64> = ids[main_n..main_n + sz * f].to_vec();
                        let s = backlog("random", &ins);
                        run_state("random", sz, &s, &qs);
                    }
                }
                "topics" => {
                    let t = std::time::Instant::now();
                    let topics = 8usize;
                    let held = 125usize;
                    let pool: Vec<u64> = ids[main_n..].to_vec();
                    let mut centres: Vec<u64> = vec![];
                    while centres.len() < topics {
                        let c = pool[(next() % pool.len() as u64) as usize];
                        if !centres.contains(&c) {
                            centres.push(c);
                        }
                    }
                    let (sorted, _, _) = par_map(topics, &centres, |&c| {
                        let cv = store.vec_f32(c, 0).unwrap().to_vec();
                        let mut v: Vec<(f32, u64)> =
                            pool.iter().map(|&x| (sqeuclid(&cv, store.vec_f32(x, 0).unwrap()), x)).collect();
                        v.sort_by(|a, b| a.0.total_cmp(&b.0));
                        v.into_iter().map(|x| x.1).collect::<Vec<u64>>()
                    });
                    let max_per = sizes.iter().max().unwrap() * f / topics + held;
                    let core = sizes.iter().min().unwrap() * f / topics + held;
                    let mut taken = vec![false; pool_n];
                    let mut ptr = vec![0usize; topics];
                    let mut members: Vec<Vec<u64>> = vec![vec![]; topics];
                    for _ in 0..max_per {
                        for tp in 0..topics {
                            while taken[sorted[tp][ptr[tp]] as usize] {
                                ptr[tp] += 1;
                            }
                            let x = sorted[tp][ptr[tp]];
                            taken[x as usize] = true;
                            members[tp].push(x);
                        }
                    }
                    let mut held_ids: Vec<Vec<u64>> = vec![];
                    for m in &members {
                        let mut c = m[..core].to_vec();
                        shuffle(&mut c, &mut next);
                        c.truncate(held);
                        held_ids.push(c);
                    }
                    let qs: Vec<Vec<f32>> = (0..topics * held)
                        .map(|i| store.vec_f32(held_ids[i % topics][i / topics], 0).unwrap().to_vec())
                        .collect();
                    eprintln!(
                        "FC1 topics {topics} x {max_per} assigned {:.1}s; centres {centres:?}; max rank used {:?}",
                        t.elapsed().as_secs_f64(),
                        ptr
                    );
                    for &sz in &sizes {
                        let per = sz * f / topics;
                        let mut lists: Vec<Vec<u64>> = members
                            .iter()
                            .zip(&held_ids)
                            .map(|(m, h)| m[..per + held].iter().copied().filter(|x| !h.contains(x)).collect())
                            .collect();
                        for l in &mut lists {
                            assert_eq!(l.len(), per);
                            shuffle(l, &mut next);
                        }
                        let ins: Vec<u64> = (0..per * topics).map(|i| lists[i % topics][i / topics]).collect();
                        let s = backlog("topics", &ins);
                        run_state("topics", sz, &s, &qs);
                    }
                }
                _ => panic!("J1_WORK: random, topics"),
            }
        }
    }

    /// SPIKE T1: (mean out-degree, 1st-percentile out-degree, nodes no record links to (entry
    /// excepted), nodes unreachable from the entry).
    fn graph_stats(g: &VectorIndex) -> (f64, usize, usize, usize) {
        let ids: Vec<u32> = g.recs.ids().collect();
        let mut degs: Vec<usize> = ids.iter().map(|&x| g.links(x).len()).collect();
        degs.sort_unstable();
        let mean = degs.iter().sum::<usize>() as f64 / degs.len().max(1) as f64;
        let p1 = degs.get(degs.len() / 100).copied().unwrap_or(0);
        let mut has_in = RoaringBitmap::new();
        for &x in &ids {
            for &y in g.links(x) {
                has_in.insert(y);
            }
        }
        let no_in = ids.iter().filter(|&&x| x != g.entry && !has_in.contains(x)).count();
        (mean, p1, no_in, unreachable(g).len())
    }

    /// SPIKE T1b: share of lists holding at least R links, and exactly the width.
    fn limit_share(g: &VectorIndex) -> (f64, f64) {
        let (mut at_r, mut at_w, mut n) = (0usize, 0usize, 0usize);
        for x in g.recs.ids() {
            let l = g.links(x).len();
            n += 1;
            at_r += usize::from(l >= g.params.r);
            at_w += usize::from(l >= g.params.width);
        }
        (at_r as f64 / n.max(1) as f64, at_w as f64 / n.max(1) as f64)
    }

    /// SPIKE T1: exact top 10 over `live` for each query.
    fn truth10(
        store: &AttributeStore,
        live: &[u64],
        qs: &[Vec<f32>],
        threads: usize,
    ) -> Vec<Vec<u64>> {
        par_map(threads, qs, |q| {
            let mut all: Vec<(f32, u64)> = live
                .iter()
                .map(|&i| (sqeuclid(q, store.vec_f32(i, 0).unwrap()), i))
                .collect();
            all.select_nth_unstable_by(10, |a, b| a.0.total_cmp(&b.0));
            all.truncate(10);
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            all.into_iter().map(|x| x.1).collect()
        })
        .0
    }

    /// SPIKE T1: recall@10 at efRuntime `ef` against `truth`, and distance evaluations per query
    /// (the global query counter: meaningful only when nothing else queries meanwhile).
    fn recall_ev(
        s: &VectorSet,
        store: &AttributeStore,
        qs: &[Vec<f32>],
        truth: &[Vec<u64>],
        ef: usize,
    ) -> (f64, u64) {
        let mut s = s.clone();
        s.params.ef_runtime = ef;
        let e0 = w1::C[w1::Q_DIST].load(std::sync::atomic::Ordering::Relaxed);
        let hits: usize = qs
            .iter()
            .zip(truth)
            .map(|(q, t)| s.query(store, q, 10).iter().filter(|x| t.contains(&x.0)).count())
            .sum();
        let ev = (w1::C[w1::Q_DIST].load(std::sync::atomic::Ordering::Relaxed) - e0) / qs.len() as u64;
        (hits as f64 / (qs.len() * 10) as f64, ev)
    }

    /// SPIKE T1: the merge's delete step, arm by arm (`FALKORDB_VECTOR_DELSTEP` codes). Main of
    /// `T1_N` (default 200,000) SIFT, M 32, efC 200, alpha 1.1, built once.
    /// `T1_PHASE=one`: for 1% and 5% deleted (seeded, same set per arm), each arm's merge on one
    /// thread (the deletes as tombstones in one frozen graph), then one graph built over the same
    /// live set (the bar). `T1_PHASE=cycles`: `T1_ARMS` (comma-separated) run 10 cycles each of
    /// delete a random 5% of live, re-insert the same vectors as new ids, merge; the arms run in
    /// parallel threads, one per arm, each merge on one thread. One JSON line per cell.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn delete_step_arms() {
        use std::sync::atomic::Ordering::Relaxed;
        let phase = std::env::var("T1_PHASE").unwrap_or_else(|_| "one".into());
        let n: usize = std::env::var("T1_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
        PDEG_ON.store(true, Relaxed);
        let t0 = std::time::Instant::now();
        let base = read_f32("sift128_200000_base.bin", 0, n);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..n as u64).collect();
        for (c, vs) in ids.chunks(4096).zip(base.chunks(4096)) {
            put_rows(&mut store, c, vs);
        }
        drop(base);
        let params = VectorParams::new(128, 32, 200, 10);
        let mut s = VectorSet::with(params.clone(), 0, 0, true);
        s.build_main = true;
        s.build(&store, &ids);
        let (mean, p1, noin, unr) = graph_stats(&s.main);
        println!(
            "{{\"what\":\"build\",\"n\":{n},\"build_s\":{:.1},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"no_in\":{noin},\"unreachable\":{unr}}}",
            t0.elapsed().as_secs_f64()
        );
        if phase == "bar0" {
            // The as-built main over all n: the cycles' live vectors are these n, under new ids.
            let truth = truth10(&store, &ids, &qs, 8);
            if let Ok(efs) = std::env::var("T1_BAR_EFS") {
                // SPIKE T1b: the as-built main's curve at more points (equal-cost comparison).
                let row: Vec<String> = efs
                    .split(',')
                    .filter_map(|x| x.parse::<usize>().ok())
                    .map(|ef| {
                        let (r, e) = recall_ev(&s, &store, &qs, &truth, ef);
                        format!("[{ef},{r:.4},{e}]")
                    })
                    .collect();
                println!("{{\"what\":\"bar0_curve\",\"live\":{n},\"curve\":[{}]}}", row.join(","));
                return;
            }
            let (r10, e10) = recall_ev(&s, &store, &qs, &truth, 10);
            let (r50, e50) = recall_ev(&s, &store, &qs, &truth, 50);
            let (r100, e100) = recall_ev(&s, &store, &qs, &truth, 100);
            println!(
                "{{\"what\":\"bar0\",\"live\":{n},\"recall\":[{r10:.4},{r50:.4},{r100:.4}],\"evals\":[{e10},{e50},{e100}]}}"
            );
            return;
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        if phase == "one" {
            for pct in [1usize, 5] {
                let mut dels = std::collections::BTreeSet::new();
                while dels.len() < n * pct / 100 {
                    dels.insert(rand() % n as u64);
                }
                let mut st_f = store.new_version();
                let gone: RoaringTreemap = dels.iter().copied().collect();
                st_f.remove_all(&gone);
                let lv: Vec<u64> = ids.iter().copied().filter(|x| !dels.contains(x)).collect();
                let truth = truth10(&st_f, &lv, &qs, 8);
                let arms_env = std::env::var("T1_ONE_ARMS").unwrap_or_else(|_| "A,B,C1,C3,C5,D75,D90".into());
                if std::env::var("T1_PCTS").is_ok_and(|v| !v.split(',').any(|x| x == pct.to_string())) {
                    continue;
                }
                for arm in arms_env.split(',') {
                    let mut s2 = s.clone();
                    for &d in &dels {
                        s2.apply(&mut vec![(d, false)], &st_f);
                    }
                    s2.freeze_w();
                    let input = s2.merge_input().unwrap();
                    DELSTEP_TL.with(|c| c.set(delstep_code(arm)));
                    let (m2, st) = merge(&input, &st_f, 1, 0);
                    DELSTEP_TL.with(|c| c.set(0));
                    let (mean, p1, noin, unr) = graph_stats(&m2);
                    let merged = s2.install_merge(&input, Arc::new(m2), 0).unwrap();
                    let (r10, e10) = recall_ev(&merged, &st_f, &qs, &truth, 10);
                    let (r50, e50) = recall_ev(&merged, &st_f, &qs, &truth, 50);
                    let (r100, e100) = recall_ev(&merged, &st_f, &qs, &truth, 100);
                    println!(
                        "{{\"what\":\"one\",\"arm\":\"{arm}\",\"pct\":{pct},\"live\":{},\"deleted\":{},\"rewritten\":{},\"pruned\":{},\"dist_delete\":{},\"cpu_delete_ms\":{:.1},\"wall_delete_ms\":{:.1},\"no_room\":{},\"stranded\":{},\"rescued\":{},\"lost\":{},\"ns_entry_ms\":{:.1},\"blocks_copied\":{},\"blocks_total\":{},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"no_in\":{noin},\"unreachable\":{unr},\"recall\":[{r10:.4},{r50:.4},{r100:.4}],\"evals\":[{e10},{e50},{e100}],\"walk\":{{\"on\":{},\"unmarked\":{},\"room\":{},\"evict\":{},\"failed\":{},\"dist\":{},\"visited\":{},\"cpu_ms\":{:.1}}},\"merge_dist\":{},\"merge_cpu_ms\":{:.1},\"merge_wall_ms\":{:.1}}}",
                        lv.len(), st.deleted, st.rewritten, st.repruned, st.dist_delete,
                        st.cpu_delete_all as f64 / 1e6, st.ns_delete as f64 / 1e6,
                        st.no_room, st.stranded, st.rescued, st.lost, st.ns_entry as f64 / 1e6,
                        st.blocks_copied, st.blocks_total,
                        walk_on(), st.walk_unmarked, st.walk_room, st.walk_evict, st.walk_failed, st.walk_dist,
                        st.walk_visited, st.cpu_walk as f64 / 1e6, st.dist_total, st.cpu_total as f64 / 1e6,
                        st.ns_total as f64 / 1e6,
                    );
                }
                if std::env::var("T1_NOBAR").is_ok() {
                    continue;
                }
                let t = std::time::Instant::now();
                let mut one = VectorSet::with(params.clone(), 0, 0, true);
                one.build_main = true;
                one.build(&st_f, &lv);
                let (mean, p1, noin, unr) = graph_stats(&one.main);
                let (r10, e10) = recall_ev(&one, &st_f, &qs, &truth, 10);
                let (r50, e50) = recall_ev(&one, &st_f, &qs, &truth, 50);
                let (r100, e100) = recall_ev(&one, &st_f, &qs, &truth, 100);
                println!(
                    "{{\"what\":\"bar\",\"pct\":{pct},\"live\":{},\"build_s\":{:.1},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"no_in\":{noin},\"unreachable\":{unr},\"recall\":[{r10:.4},{r50:.4},{r100:.4}],\"evals\":[{e10},{e50},{e100}]}}",
                    lv.len(), t.elapsed().as_secs_f64()
                );
            }
            return;
        }
        // ---- cycles
        let names: Vec<String> = std::env::var("T1_ARMS")
            .unwrap_or_else(|_| "A,B,C3,D75".into())
            .split(',')
            .map(str::to_string)
            .collect();
        // SPIKE T1b: the live vectors are always the n base vectors (each delete re-inserts the same
        // vector under a new id), so the truth is computed once by base index and mapped to the
        // current ids; `base_of[id]` is an id's base index, `cur[b]` base b's current id.
        let n_cycles: usize = std::env::var("T1_CYCLES").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        let checks: Vec<usize> = std::env::var("T1_CHECK")
            .unwrap_or_else(|_| "10,20,40".into())
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect();
        let truth_base = truth10(&store, &ids, &qs, 8);
        if std::env::var("T1_BAR0").is_ok() {
            let mut row = vec![];
            for ef in [10usize, 20, 50, 100] {
                let (r, e) = recall_ev(&s, &store, &qs, &truth_base, ef);
                row.push(format!("[{ef},{r:.4},{e}]"));
            }
            let (lim_r, lim_w) = limit_share(&s.main);
            println!(
                "{{\"what\":\"bar0\",\"live\":{n},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"at_r\":{lim_r:.4},\"at_width\":{lim_w:.4},\"curve\":[{}]}}",
                row.join(",")
            );
        }
        let mut base_of: Vec<u32> = (0..n as u32).collect();
        let mut cur: Vec<u64> = ids.clone();
        let mut arms: Vec<(String, VectorSet)> = names.iter().map(|a| (a.clone(), s.clone())).collect();
        drop(s);
        let seq = std::env::var("T1_SEQ").is_ok_and(|v| v == "1");
        let mut live: Vec<u64> = ids.clone();
        let mut next_id = n as u64;
        for cycle in 1..=n_cycles {
            let k = live.len() * 5 / 100;
            let mut pick = std::collections::BTreeSet::new();
            while pick.len() < k {
                pick.insert((rand() % live.len() as u64) as usize);
            }
            let dels: Vec<u64> = pick.iter().map(|&i| live[i]).collect();
            let vecs: Vec<Vec<f32>> = dels.iter().map(|&d| store.vec_f32(d, 0).unwrap().to_vec()).collect();
            let news: Vec<u64> = (next_id..next_id + k as u64).collect();
            next_id += k as u64;
            let gone: RoaringTreemap = dels.iter().copied().collect();
            store.remove_all(&gone);
            put_rows(&mut store, &news, &vecs);
            let dset: std::collections::HashSet<u64> = dels.iter().copied().collect();
            live.retain(|x| !dset.contains(x));
            live.extend_from_slice(&news);
            for (&d, &x) in dels.iter().zip(&news) {
                let b = base_of[d as usize];
                debug_assert_eq!(x as usize, base_of.len());
                base_of.push(b);
                cur[b as usize] = x;
            }
            let truth: Vec<Vec<u64>> =
                truth_base.iter().map(|t| t.iter().map(|&b| cur[b as usize]).collect()).collect();
            let is_check = checks.contains(&cycle);
            let store_r = &store;
            let (dels_r, news_r, qs_r, truth_r) = (&dels, &news, &qs, &truth);
            let lines: Vec<String> = std::thread::scope(|sc| {
                let mut hs: Vec<std::thread::ScopedJoinHandle<'_, String>> = vec![];
                let mut done: Vec<String> = vec![];
                for (name, s2) in &mut arms {
                        let h = sc.spawn(move || {
                            for &d in dels_r {
                                s2.apply(&mut vec![(d, false)], store_r);
                            }
                            let tw = std::time::Instant::now();
                            for &x in news_r {
                                s2.apply(&mut vec![(x, true)], store_r);
                            }
                            let w_ms = tw.elapsed().as_secs_f64() * 1e3;
                            s2.freeze_w();
                            let input = s2.merge_input().unwrap();
                            DELSTEP_TL.with(|c| c.set(delstep_code(name)));
                            let (m2, st) = merge(&input, store_r, 1, 0);
                            let (mean, p1, noin, unr) = graph_stats(&m2);
                            let (lim_r, lim_w) = limit_share(&m2);
                            let wall_merge_ms = st.ns_total as f64 / 1e6;
                            *s2 = s2.install_merge(&input, Arc::new(m2), 0).unwrap();
                            let efs: &[usize] = if is_check { &[10, 20, 50, 100] } else { &[10] };
                            let curve: Vec<String> = efs
                                .iter()
                                .map(|&ef| {
                                    let (r, e) = recall_ev(s2, store_r, qs_r, truth_r, ef);
                                    format!("[{ef},{r:.4},{e}]")
                                })
                                .collect();
                            format!(
                                "{{\"what\":\"cycle\",\"arm\":\"{name}\",\"cycle\":{cycle},\"live\":{},\"deleted\":{},\"inserted\":{},\"rewritten\":{},\"pruned\":{},\"dist_delete\":{},\"cpu_delete_ms\":{:.1},\"cpu_merge_ms\":{:.1},\"wall_merge_ms\":{wall_merge_ms:.1},\"w_insert_ms\":{w_ms:.1},\"stranded\":{},\"rescued\":{},\"lost\":{},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"at_r\":{lim_r:.4},\"at_width\":{lim_w:.4},\"no_in\":{noin},\"unreachable\":{unr},\"check\":{is_check},\"curve\":[{}]}}",
                                s2.main.live(), st.deleted, st.inserted, st.rewritten, st.repruned, st.dist_delete,
                                st.cpu_delete_all as f64 / 1e6, st.cpu_total as f64 / 1e6,
                                st.stranded, st.rescued, st.lost, curve.join(","),
                            )
                        });
                        // T1_SEQ=1: one arm at a time (clean times and per-query evals).
                        if seq {
                            done.push(h.join().unwrap());
                        } else {
                            hs.push(h);
                        }
                }
                done.extend(hs.into_iter().map(|h| h.join().unwrap()));
                done
            });
            for l in lines {
                println!("{l}");
            }
        }
        if std::env::var("T1_BAR_END").is_ok() {
            // SPIKE T1b: one graph built over the last cycle's live ids, in their order.
            let truth: Vec<Vec<u64>> =
                truth_base.iter().map(|t| t.iter().map(|&b| cur[b as usize]).collect()).collect();
            let t = std::time::Instant::now();
            let mut one = VectorSet::with(params.clone(), 0, 0, true);
            one.build_main = true;
            one.build(&store, &live);
            let build_s = t.elapsed().as_secs_f64();
            let (mean, p1, noin, unr) = graph_stats(&one.main);
            let (lim_r, lim_w) = limit_share(&one.main);
            let mut row = vec![];
            for ef in [10usize, 20, 50, 100] {
                let (r, e) = recall_ev(&one, &store, &qs, &truth, ef);
                row.push(format!("[{ef},{r:.4},{e}]"));
            }
            println!(
                "{{\"what\":\"bar_end\",\"cycle\":{n_cycles},\"live\":{},\"build_s\":{build_s:.1},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"at_r\":{lim_r:.4},\"at_width\":{lim_w:.4},\"no_in\":{noin},\"unreachable\":{unr},\"curve\":[{}]}}",
                live.len(),
                row.join(",")
            );
        }
    }

    /// SPIKE T3: live nodes of `s.main` unreachable from its entry when a dead node (dead in main
    /// or tombstoned or replaced in W) may be passed with `hops` hops (255 = no limit), as
    /// `search_into` passes them. Also: dead nodes, and their mean number of dead out-neighbours.
    fn t3_unreachable(
        s: &VectorSet,
        hops: u8,
    ) -> (usize, usize, f64) {
        let g = s.main.as_ref();
        let w = s.w.as_ref();
        let is_dead = |x: u32| g.dead.contains(x) || w.dead.contains(x) || w.recs.contains(x);
        let unlimited = hops == 255;
        let n = g.recs.end;
        let mut seen = vec![false; n];
        let mut best = vec![-1i16; n];
        let mut st: Vec<(u32, u8)> = vec![(g.entry, hops)];
        while let Some((y, left)) = st.pop() {
            if is_dead(y) {
                if left == 0 || best[y as usize] >= i16::from(left) {
                    continue;
                }
                best[y as usize] = i16::from(left);
                let nl = if unlimited { left } else { left - 1 };
                st.extend(g.links(y).iter().map(|&z| (z, nl)));
            } else {
                if seen[y as usize] {
                    continue;
                }
                seen[y as usize] = true;
                st.extend(g.links(y).iter().map(|&z| (z, hops)));
            }
        }
        let (mut unr, mut dead_n, mut dd) = (0usize, 0usize, 0usize);
        for x in g.recs.ids() {
            if is_dead(x) {
                dead_n += 1;
                dd += g.links(x).iter().filter(|&&z| is_dead(z)).count();
            } else if !seen[x as usize] {
                unr += 1;
            }
        }
        (unr, dead_n, dd as f64 / dead_n.max(1) as f64)
    }

    /// SPIKE T3: recall@10 at efRuntime `ef`; mean distances per query; dead nodes passed per
    /// query, mean and p99.
    fn t3_eval(
        s: &VectorSet,
        store: &AttributeStore,
        qs: &[Vec<f32>],
        truth: &[Vec<u64>],
        ef: usize,
    ) -> (f64, f64, f64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut s = s.clone();
        s.params.ef_runtime = ef;
        let (mut hits, mut ev) = (0usize, 0u64);
        let mut ps: Vec<u64> = Vec::with_capacity(qs.len());
        for (q, t) in qs.iter().zip(truth) {
            let e0 = w1::C[w1::Q_DIST].load(Relaxed);
            let p0 = T3_PASSED.with(std::cell::Cell::get);
            hits += s.query(store, q, 10).iter().filter(|x| t.contains(&x.0)).count();
            ev += w1::C[w1::Q_DIST].load(Relaxed) - e0;
            ps.push(T3_PASSED.with(std::cell::Cell::get) - p0);
        }
        let nq = qs.len();
        let mean_p = ps.iter().sum::<u64>() as f64 / nq as f64;
        ps.sort_unstable();
        let p99 = ps[(nq * 99).div_ceil(100) - 1];
        (hits as f64 / (nq * 10) as f64, ev as f64 / nq as f64, mean_p, p99)
    }

    /// SPIKE T3: reads with deletes waiting for the merge. Main of `T3_N` (default 200,000) SIFT,
    /// M 32, efC 200, alpha 1.1, built once. Per cell the deletes are applied to a clone as a write
    /// does (tombstones in W, vectors gone from the store), with no merge; then per pass mode
    /// (`T3_MODES`, default one hop, two hops with re-pass, no limit): recall@10, distances and dead
    /// nodes passed per query at `T3_EFS`, live nodes unreachable under the mode's pass rule and,
    /// for clustered cells, self-queries of the live nodes left inside deleted regions.
    #[test]
    #[ignore = "measurement"]
    #[allow(clippy::too_many_lines)]
    fn reads_with_pending_deletes() {
        use std::sync::atomic::Ordering::Relaxed;
        let env_list = |k: &str, d: &str| -> Vec<String> {
            std::env::var(k).unwrap_or_else(|_| d.into()).split(',').map(str::to_string).collect()
        };
        let n: usize = std::env::var("T3_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
        let modes: Vec<u8> = env_list("T3_MODES", "1,2,255").iter().filter_map(|x| x.parse::<u8>().ok()).collect();
        let efs: Vec<usize> = env_list("T3_EFS", "10,40,100").iter().filter_map(|x| x.parse::<usize>().ok()).collect();
        // cells: r<permille> random, c<permille> clustered
        let cells = env_list("T3_CELLS", "r5,r10,r20,r50,c10,c50");
        let t0 = std::time::Instant::now();
        let base = read_f32("sift128_200000_base.bin", 0, n);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let mut store = AttributeStore::new();
        let ids: Vec<u64> = (0..n as u64).collect();
        for (c, vs) in ids.chunks(4096).zip(base.chunks(4096)) {
            put_rows(&mut store, c, vs);
        }
        // SPIKE D7: M as a parameter (`T3_M`, default 32 = T3's build).
        let m: usize = std::env::var("T3_M").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        let params = VectorParams::new(128, m, 200, 10);
        let mut s = VectorSet::with(params, 0, 0, true);
        s.build_main = true;
        s.build(&store, &ids);
        let (mean, p1, noin, unr) = graph_stats(&s.main);
        println!(
            "{{\"what\":\"build\",\"n\":{n},\"m\":{m},\"build_s\":{:.1},\"mean_deg\":{mean:.2},\"p1_deg\":{p1},\"no_in\":{noin},\"unreachable\":{unr},\"ghosts\":{}}}",
            t0.elapsed().as_secs_f64(),
            s.main.ghosts.count
        );
        REPASS.store(1, Relaxed);
        // The 0% graph's curve, fine (equal-cost comparisons interpolate on it).
        let truth0 = truth10(&store, &ids, &qs, 8);
        DEAD_MODE.store(1, Relaxed);
        let fine: Vec<String> = env_list("T3_FINE", "10,12,14,16,20,30,40,50,60,80,100,120,150")
            .iter()
            .filter_map(|x| x.parse::<usize>().ok())
            .map(|ef| {
                let (r, e, _, _) = t3_eval(&s, &store, &qs, &truth0, ef);
                format!("[{ef},{r:.4},{e:.1}]")
            })
            .collect();
        println!("{{\"what\":\"curve0\",\"curve\":[{}]}}", fine.join(","));
        let mut rng = 0x7A3C_0B5E_1D4F_9E21u64;
        let mut rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for cell in &cells {
            let tc = std::time::Instant::now();
            let clustered = cell.starts_with('c');
            let permille: usize = cell[1..].parse().unwrap();
            let target = n * permille / 1000;
            let mut dels = std::collections::BTreeSet::new();
            let mut region: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
            let mut groups = 0usize;
            if cell.starts_with('p') {
                // Control: `p<level>` deletes every in-neighbour of `T3_PLANT_K` (default 20)
                // random nodes, and at level 2 their in-neighbours too (never a planted node or
                // the entry). A planted node is then unreachable under skip, and at level 2 under
                // one hop, unless another path exists. `inside` = the planted nodes.
                let k: usize = std::env::var("T3_PLANT_K").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
                let entry = u64::from(s.main.entry);
                let mut ins: Vec<Vec<u32>> = vec![vec![]; n];
                for x in s.main.recs.ids() {
                    for &y in s.main.links(x) {
                        ins[y as usize].push(x);
                    }
                }
                while region.len() < k {
                    let x = rand() % n as u64;
                    if x != entry {
                        region.insert(x);
                    }
                }
                let mut frontier: Vec<u64> = region.iter().copied().collect();
                for _ in 0..permille {
                    let mut next = vec![];
                    for &x in &frontier {
                        for &y in &ins[x as usize] {
                            let y = u64::from(y);
                            if !region.contains(&y) && y != entry && dels.insert(y) {
                                next.push(y);
                            }
                        }
                    }
                    frontier = next;
                }
            } else if clustered {
                while dels.len() < target {
                    let c = (rand() % n as u64) as usize;
                    let mut all: Vec<(f32, u64)> =
                        ids.iter().map(|&i| (sqeuclid(&base[c], &base[i as usize]), i)).collect();
                    all.select_nth_unstable_by(200, |a, b| a.0.total_cmp(&b.0));
                    let mut grp: Vec<u64> = all[..200].iter().map(|x| x.1).collect();
                    // Fisher-Yates, then the first 180 (90%) are deleted, until the fraction is reached.
                    for i in (1..grp.len()).rev() {
                        let j = (rand() % (i as u64 + 1)) as usize;
                        grp.swap(i, j);
                    }
                    for &x in &grp[..180] {
                        if dels.len() >= target {
                            break;
                        }
                        dels.insert(x);
                    }
                    region.extend(grp.iter().copied());
                    groups += 1;
                }
            } else {
                while dels.len() < target {
                    dels.insert(rand() % n as u64);
                }
            }
            let inside: Vec<u64> = region.iter().copied().filter(|x| !dels.contains(x)).collect();
            let mut st_f = store.new_version();
            let gone: RoaringTreemap = dels.iter().copied().collect();
            st_f.remove_all(&gone);
            let lv: Vec<u64> = ids.iter().copied().filter(|x| !dels.contains(x)).collect();
            let truth = truth10(&st_f, &lv, &qs, 8);
            let mut s2 = s.clone();
            for &d in &dels {
                s2.apply(&mut vec![(d, false)], &st_f);
            }
            for &mode in &modes {
                DEAD_MODE.store(mode, Relaxed);
                let (unr, dead_n, dd) = t3_unreachable(&s2, mode);
                let row: Vec<String> = efs
                    .iter()
                    .map(|&ef| {
                        let (r, e, pm, p99) = t3_eval(&s2, &st_f, &qs, &truth, ef);
                        format!("[{ef},{r:.4},{e:.1},{pm:.1},{p99}]")
                    })
                    .collect();
                let mut selfq = vec![];
                if clustered {
                    for ef in [10usize, 40] {
                        let mut s3 = s2.clone();
                        s3.params.ef_runtime = ef;
                        let missing = inside
                            .iter()
                            .filter(|&&x| {
                                let v = st_f.vec_f32(x, 0).unwrap().to_vec();
                                !s3.query(&st_f, &v, 10).iter().any(|r| r.0 == x)
                            })
                            .count();
                        selfq.push(format!("[{ef},{missing}]"));
                    }
                }
                println!(
                    "{{\"what\":\"cell\",\"cell\":\"{cell}\",\"clustered\":{clustered},\"p\":{},\"mode\":{mode},\"live\":{},\"dead\":{dead_n},\"dead_dead_links\":{dd:.3},\"groups\":{groups},\"inside_live\":{},\"unreachable\":{unr},\"curve\":[{}],\"selfq\":[{}],\"cell_s\":{:.1}}}",
                    permille as f64 / 1000.0,
                    lv.len(),
                    inside.len(),
                    row.join(","),
                    selfq.join(","),
                    tc.elapsed().as_secs_f64()
                );
            }
        }
        DEAD_MODE.store(254, Relaxed);
        println!("{{\"what\":\"done\",\"total_s\":{:.1}}}", t0.elapsed().as_secs_f64());
    }

    /// SPIKE D1: V0's check7 (500 unique SIFT vectors, then duplicates written in batches of 100,
    /// then 300 copies of one vector), no deletes, in W. Prints which nodes are unreachable from
    /// the entry and why (in-degree, in-neighbours, whether those are reachable). Asserts none.
    #[test]
    fn duplicates_stay_reachable() {
        let base = read_f32("sift128_200000_base.bin", 0, 1000);
        let mut store = AttributeStore::new();
        let mut s = VectorSet::with(VectorParams::new(128, 32, 200, 10), 0, 0, false);
        let mut next = 0u64;
        let mut add = |s: &mut VectorSet, store: &mut AttributeStore, vs: Vec<&Vec<f32>>, gap: u64| {
            for chunk in vs.chunks(100) {
                let ids: Vec<u64> = (0..chunk.len() as u64).map(|i| next + gap + i).collect();
                let rows: Vec<Value> = chunk
                    .iter()
                    .map(|v| Value::VecF32(F32Vector::from_iter(v.iter().copied())))
                    .collect();
                store.insert_attrs_rows(&ids, &[0], &rows).unwrap();
                for &id in &ids {
                    s.apply(&mut vec![(id, true)], store);
                }
                next = ids[ids.len() - 1] + 1;
            }
        };
        add(&mut s, &mut store, base[..500].iter().collect(), 0);
        add(&mut s, &mut store, base[..500].iter().collect(), 500);
        add(&mut s, &mut store, base[..500].iter().collect(), 500);
        let ones: Vec<&Vec<f32>> = (0..300).map(|_| &base[0]).collect();
        add(&mut s, &mut store, ones, 500);
        let g: &VectorIndex = &s.w;
        let lost = unreachable(g);
        let live = g.recs.ids().filter(|&x| !g.is_dead(x)).count();
        let (no_in, closed) = unreachable_split(g);
        println!("D1 live {live} unreachable {} (no incoming link {no_in}, some incoming {closed}); {}", lost.len(), guard_counters());
        let lostset: std::collections::HashSet<u32> = lost.iter().copied().collect();
        for &x in &lost {
            let v = g.vec_of(&store, x).unwrap();
            let twin = base.iter().position(|b| b.as_slice() == v).unwrap();
            let copies: Vec<u32> = g.recs.ids().filter(|&y| g.vec_of(&store, y).is_some_and(|w| w == v)).collect();
            let ins: Vec<u32> = g.recs.ids().filter(|&y| g.links(y).contains(&x)).collect();
            let ins_reach = ins.iter().filter(|y| !lostset.contains(y)).count();
            let own_dups = g.links(x).iter().filter(|&&y| copies.contains(&y)).count();
            println!(
                "  node {x} (vector #{twin}, {} copies): indeg {} (counted {}), in-links {} of which from reachable {}, own links {} of which to copies {}",
                copies.len(), ins.len(), g.indeg.get(x as usize), ins.len(), ins_reach, g.links(x).len(), own_dups
            );
        }
        // How many copies of vector #0 does each copy's list hold?
        let c0: Vec<u32> = g.recs.ids().filter(|&y| g.vec_of(&store, y).is_some_and(|w| w == base[0].as_slice())).collect();
        let mut hist = std::collections::BTreeMap::new();
        for &y in &c0 {
            *hist.entry(g.links(y).iter().filter(|z| c0.contains(z)).count()).or_insert(0) += 1;
        }
        println!("D1 copies of vector 0: {}; copies-in-own-list histogram {hist:?}", c0.len());
        assert!(lost.is_empty(), "{} live nodes unreachable", lost.len());
    }

    // ---------------------------------------------------------------- SPIKE VE1

    /// SPIKE VE1: ids whose vector differs between the store's vector store and its attribute
    /// spans (by allocation: the vector store must hold the span's own vector), over `0..hi`.
    fn ve1_mirror(
        st: &AttributeStore,
        hi: u64,
    ) -> usize {
        let vs = st.ve1_store(0);
        if let Some(vs) = vs {
            let _ = vs.bytes(); // its invariants (leaf counts, no empty node, live count)
        }
        (0..hi)
            .filter(|&k| {
                let a = st.vec_f32_data(k, 0).filter(|v| v.len() == 128).map(<[f32]>::as_ptr);
                let b = vs.and_then(|s| s.get(k)).map(<[f32]>::as_ptr);
                a != b
            })
            .count()
    }

    /// SPIKE VE1: records that differ between two graphs (entry, live count, ids, every list).
    fn ve1_graph_diff(
        a: &VectorIndex,
        b: &VectorIndex,
    ) -> usize {
        let mut d = usize::from(a.entry != b.entry) + usize::from(a.live != b.live);
        let ia: Vec<u32> = a.recs.ids().collect();
        let ib: Vec<u32> = b.recs.ids().collect();
        d += ia.len().abs_diff(ib.len());
        for &x in &ia {
            if !b.recs.contains(x) || a.links(x) != b.links(x) || a.dead.contains(x) != b.dead.contains(x) {
                d += 1;
            }
        }
        d
    }

    /// SPIKE VE1: one pass of the A/S comparison with planted bug `bug` (0 none). Returns (rows
    /// that differ, graph records that differ, mirror mismatches).
    #[allow(clippy::too_many_lines)]
    fn ve1_pass(
        bug: u8,
        main_n: usize,
        steps: usize,
    ) -> (i64, usize, usize) {
        use crate::graph::attribute_store::VE1_BUG;
        use std::sync::atomic::Ordering::Relaxed;
        VE1_BUG.store(bug, Relaxed);
        let total = 200_000usize;
        let base = read_f32("sift128_200000_base.bin", 0, total);
        let qs = read_f32("sift128_200000_query.bin", 0, 1000);
        let mut a = AttributeStore::new();
        let mut s = AttributeStore::ve1_new();
        assert!(a.ve1_store(0).is_none(), "A must not keep a vector store (run without FALKORDB_VE1_STORE)");
        let ids: Vec<u64> = (0..main_n as u64).collect();
        let t = std::time::Instant::now();
        for (c, vs) in ids.chunks(4096).zip(base.chunks(4096)) {
            put_rows(&mut a, c, vs);
            put_rows(&mut s, c, vs);
        }
        let mut mirror = ve1_mirror(&s, main_n as u64);
        println!("{{\"ve1\":\"load\",\"bug\":{bug},\"main\":{main_n},\"mirror_mismatch\":{mirror},\"store\":{}}}", vs2_bytes_json(&s.ve1_store(0).unwrap().bytes()));
        // The CREATE INDEX path (4 threads, batched), once per arm.
        let params = VectorParams::new(128, 32, 200, 10);
        let (ma, _) = build_main(params.clone(), 0, &a, &ids, 4, true);
        let (ms, _) = build_main(params.clone(), 0, &s, &ids, 4, true);
        let mut gdiff = ve1_graph_diff(&ma, &ms);
        let (ma2, _) = build_main(params.clone(), 0, &a, &ids, 4, true);
        println!(
            "{{\"ve1\":\"build\",\"bug\":{bug},\"graph_diff_a_s\":{gdiff},\"graph_diff_a_a\":{},\"secs\":{:.1}}}",
            ve1_graph_diff(&ma, &ma2),
            t.elapsed().as_secs_f64()
        );
        let mut sa = VectorSet::with(params.clone(), 0, 4000, true);
        sa.build_main = true;
        sa.main = Arc::new(ma);
        let mut ss = VectorSet::with(params.clone(), 0, 4000, true);
        ss.build_main = true;
        ss.main = Arc::new(ms);
        let rows = |sa: &VectorSet, a: &AttributeStore, ss: &VectorSet, s: &AttributeStore, tag: &str| -> i64 {
            let mut d = 0;
            for ef in [10usize, 40, 100] {
                let (mut qa, mut qs2) = (sa.clone(), ss.clone());
                qa.params.ef_runtime = ef;
                qs2.params.ef_runtime = ef;
                let ra: Vec<Vec<(u64, f32)>> = qs.iter().map(|q| qa.query(a, q, 10)).collect();
                let rs: Vec<Vec<(u64, f32)>> = qs.iter().map(|q| qs2.query(s, q, 10)).collect();
                let n = j2_diff(&rs, &ra);
                println!("{{\"ve1\":\"rows\",\"bug\":{bug},\"at\":\"{tag}\",\"ef\":{ef},\"queries\":{},\"rows\":{},\"differ\":{n}}}", qs.len(), ra.iter().map(Vec::len).sum::<usize>());
                d += n;
            }
            d
        };
        let mut rdiff = rows(&sa, &a, &ss, &s, "built");
        // The write path, the same on both: CREATE (new ids), SET of a vector over a vector, SET
        // of another attribute, delete, delete and re-create of an id; W freezes at 4,000 and
        // merges of two frozen graphs at a time (2 threads) are installed on both. A version of
        // S is held from before the writes and three more along the way (copy-on-write).
        let s_pre = s.new_version();
        let mut held: Vec<AttributeStore> = Vec::new();
        let mut live: Vec<u64> = ids.clone();
        let mut fresh = main_n;
        let mut next_id = main_n as u64;
        let mut rng = 0x5645_315E_ED00_u64 | 1;
        let mut rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut merges = 0;
        let mut counts = [0usize; 5];
        for step in 0..steps {
            let mut v = || {
                let x = base[fresh % total].clone();
                fresh += 1;
                x
            };
            let op = rand() % 100;
            if op < 45 || live.is_empty() {
                let id = next_id;
                next_id += 1;
                let x = v();
                put_rows(&mut a, &[id], std::slice::from_ref(&x));
                put_rows(&mut s, &[id], std::slice::from_ref(&x));
                sa.apply(&mut vec![(id, true)], &a);
                ss.apply(&mut vec![(id, true)], &s);
                live.push(id);
                counts[0] += 1;
            } else if op < 70 {
                let id = live[(rand() % live.len() as u64) as usize];
                let x = v();
                put_rows(&mut a, &[id], std::slice::from_ref(&x));
                put_rows(&mut s, &[id], std::slice::from_ref(&x));
                sa.apply(&mut vec![(id, false), (id, true)], &a);
                ss.apply(&mut vec![(id, false), (id, true)], &s);
                counts[1] += 1;
            } else if op < 78 {
                let id = live[(rand() % live.len() as u64) as usize];
                let val = [Value::Int(step as i64)];
                a.insert_attrs_rows(&[id], &[1], &val).unwrap();
                s.insert_attrs_rows(&[id], &[1], &val).unwrap();
                counts[2] += 1;
            } else if op < 92 {
                let at = (rand() % live.len() as u64) as usize;
                let id = live.swap_remove(at);
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                sa.apply(&mut vec![(id, false)], &a);
                ss.apply(&mut vec![(id, false)], &s);
                a.remove_all(&gone);
                s.remove_all(&gone);
                counts[3] += 1;
            } else {
                let id = live[(rand() % live.len() as u64) as usize];
                let mut gone = RoaringTreemap::new();
                gone.insert(id);
                sa.apply(&mut vec![(id, false)], &a);
                ss.apply(&mut vec![(id, false)], &s);
                a.remove_all(&gone);
                s.remove_all(&gone);
                let x = v();
                put_rows(&mut a, &[id], std::slice::from_ref(&x));
                put_rows(&mut s, &[id], std::slice::from_ref(&x));
                sa.apply(&mut vec![(id, true)], &a);
                ss.apply(&mut vec![(id, true)], &s);
                counts[4] += 1;
            }
            if step % 1000 == 999 {
                held.push(s.new_version());
                if held.len() > 3 {
                    held.remove(0);
                }
            }
            if sa.frozen.len() >= 2 {
                assert_eq!(ss.frozen.len(), sa.frozen.len(), "freezes differ");
                let ia = sa.merge_input().unwrap();
                let is = ss.merge_input().unwrap();
                let (m2a, _) = merge(&ia, &a, 2, 0);
                let (m2s, _) = merge(&is, &s, 2, 0);
                gdiff += ve1_graph_diff(&m2a, &m2s);
                sa = sa.install_merge(&ia, Arc::new(m2a), 0).expect("fits");
                ss = ss.install_merge(&is, Arc::new(m2s), 0).expect("fits");
                merges += 1;
            }
        }
        gdiff += ve1_graph_diff(&sa.main, &ss.main) + ve1_graph_diff(&sa.w, &ss.w);
        for (ga, gs) in sa.frozen.iter().zip(ss.frozen.iter()) {
            gdiff += ve1_graph_diff(ga, gs);
        }
        rdiff += rows(&sa, &a, &ss, &s, "after_writes");
        let m_new = ve1_mirror(&s, next_id);
        let m_pre = ve1_mirror(&s_pre, next_id);
        let m_held: usize = held.iter().map(|h| ve1_mirror(h, next_id)).sum();
        // The version held from before the writes still reads its own vectors: every id below
        // main_n holds the vector it was loaded with.
        let pre_changed = (0..main_n as u64)
            .filter(|&k| s_pre.ve1_store(0).and_then(|v| v.get(k)) != Some(base[k as usize].as_slice()))
            .count();
        mirror += m_new + m_pre + m_held + pre_changed;
        println!(
            "{{\"ve1\":\"writes\",\"bug\":{bug},\"steps\":{steps},\"creates\":{},\"sets\":{},\"other_attr_sets\":{},\"deletes\":{},\"recreates\":{},\"merges\":{merges},\"frozen_left\":{},\"live\":{},\"mirror_mismatch_newest\":{m_new},\"mirror_mismatch_pre\":{m_pre},\"mirror_mismatch_held\":{m_held},\"pre_vectors_changed\":{pre_changed},\"store_newest\":{},\"graph_diff_total\":{gdiff},\"row_diff_total\":{rdiff}}}",
            counts[0], counts[1], counts[2], counts[3], counts[4], sa.frozen.len(), live.len(),
            vs2_bytes_json(&s.ve1_store(0).unwrap().bytes())
        );
        VE1_BUG.store(0, Relaxed);
        (rdiff, gdiff, mirror)
    }

    /// SPIKE VE1: the index reading through the vector store (S, `AttributeStore::ve1_new`) gives
    /// the same rows as reading the attribute spans (A): CREATE INDEX build, 1,000 queries at ef
    /// 10 / 40 / 100 (ids and distance bits of every row), then writes (creates, SETs, deletes,
    /// re-created ids, another attribute's SETs) with W inserts, freezes and merges on both, and
    /// the rows again; the store must mirror the spans in the newest version and in versions held
    /// from before and during the writes. Then planted bug `VE1_PLANT` (default 1: a SET over a
    /// vector leaves the old one in the store, which must make rows differ; 2: a delete leaves
    /// it, which must make the graphs or the mirror differ).
    /// `VE1_MAIN` (default 150,000) of the 200k SIFT base, `VE1_STEPS` (default 20,000).
    #[test]
    #[ignore = "VE1: SIFT data in .handover/data; run by hand"]
    fn ve1_store_rows_identical() {
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
        let main_n: usize = env("VE1_MAIN", "150000").parse().unwrap();
        let steps: usize = env("VE1_STEPS", "20000").parse().unwrap();
        let plant: u8 = env("VE1_PLANT", "1").parse().unwrap();
        let (r, g, m) = ve1_pass(0, main_n, steps);
        assert_eq!((r, g, m), (0, 0, 0), "S differs from A with no bug planted");
        let (r, g, m) = ve1_pass(plant, main_n, steps);
        println!("{{\"ve1\":\"planted\",\"bug\":{plant},\"row_diff\":{r},\"graph_diff\":{g},\"mirror_mismatch\":{m}}}");
        // Bug 1 (a stale vector after a SET) changes rows. Bug 2 (a deleted node's vector left in
        // the store) is read only for tombstoned nodes, so it shows in the graphs and the mirror.
        if plant == 1 {
            assert!(r > 0, "planted bug 1 left every row equal: the row check does not see it");
        } else {
            assert!(g + m > 0, "planted bug {plant} left every graph and the mirror equal");
        }
    }
}
