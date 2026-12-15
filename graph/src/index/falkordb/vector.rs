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

use crate::graph::attribute_store::AttributeStore;

/// SPIKE W1 temporary timers: nanoseconds and counts, summed across inserts. Read with
/// `GRAPH.DEBUG VSTATS`.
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

/// SPIKE W5: a smaller build list for W.
///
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

/// SPIKE M1 (#4030): the merge's memory. Counters hold the bytes the latest merge's own
/// structures held, computed from lengths and capacities (allocator rounding not included).
/// `LOG` gets one row per phase boundary (`GRAPH.DEBUG VM1LOG`). `FALKORDB_VECTOR_M1_PAUSE_MS`
/// sleeps at each boundary, so RSS and `used_memory` can be read from outside while nothing
/// changes.
#[allow(clippy::all, clippy::pedantic, clippy::nursery, reason = "spike M1 counters")]
pub mod m1 {
    use std::sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    };
    pub const NAMES: [&str; 22] = [
        "m1_main_rec_b",
        "m1_main_indeg_b",
        "m1_frozen_rec_b",
        "m1_frozen_aux_b",
        "m1_input_sets_b",
        "m1_del_sets_b",
        "m1_lists_new_b",
        "m1_lists_ids_b",
        "m1_lists_ids_len_b",
        "m1_lists_hdr_b",
        "m1_delstep_peak_b",
        "m1_ins_round_max_b",
        "m1_scratch_b",
        "m1_walk_b",
        "m1_lists_n",
        "m1_rounds",
        "ds1_chunk",
        "ds1_ns_delete_net",
        "ds1_cpu_delete",
        "ds1_ns_guard",
        "ds1_fp_delete",
        "ds1_fp_end",
    ];
    /// main's records (directory, blocks, payload), and its in-degree pages.
    pub const MAIN_REC: usize = 0;
    pub const MAIN_INDEG: usize = 1;
    /// The consumed frozen graphs' records (and ghosts), and their in-degree pages and dead sets.
    pub const FROZEN_REC: usize = 2;
    pub const FROZEN_AUX: usize = 3;
    /// `seen`, `new_set`, `new_nodes`; then `del`, `affected`, `pruned`.
    pub const INPUT_SETS: usize = 4;
    pub const DEL_SETS: usize = 5;
    /// The delete step's output per affected node: its new list, its guard candidate ids (by
    /// capacity, and by length), and the Vec headers.
    pub const LISTS_NEW: usize = 6;
    pub const LISTS_IDS: usize = 7;
    pub const LISTS_IDS_LEN: usize = 8;
    pub const LISTS_HDR: usize = 9;
    /// Arm C's working set at its fullest: guard ids, rows, adds and pairs.
    pub const DELSTEP_PEAK: usize = 10;
    /// The largest insert round's outputs and reverse-link pairs.
    pub const INS_ROUND_MAX: usize = 11;
    pub const SCRATCH: usize = 12;
    pub const WALK: usize = 13;
    pub const LISTS_N: usize = 14;
    pub const ROUNDS: usize = 15;
    /// SPIKE DS1: the delete step's chunk size (0 = as built); its wall time without the M1
    /// pause inside it; its CPU (this thread, plus the workers' when they ran); the guard pass's
    /// wall time.
    pub const DS1_CHUNK: usize = 16;
    pub const DS1_NS_DELETE_NET: usize = 17;
    pub const DS1_CPU_DELETE: usize = 18;
    pub const DS1_NS_GUARD: usize = 19;
    /// SPIKE DS1: FNV-1a of main''s lists (ids in order, each id, length and links) after the
    /// delete step, and at the end of the merge (taken outside the timed parts).
    pub const DS1_FP_DELETE: usize = 20;
    pub const DS1_FP_END: usize = 21;
    pub static C: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
    /// Per phase boundary: phase, unix ns, main' blocks shared with main / copied / new, bytes
    /// copied (blocks, directory pages, root) / new, in-degree pages not shared and their bytes,
    /// main' records bytes in all.
    pub static LOG: Mutex<Vec<[u64; 10]>> = Mutex::new(Vec::new());
    static PAUSE: OnceLock<u64> = OnceLock::new();
    pub fn set(i: usize, v: usize) { C[i].store(v as u64, Relaxed); }
    pub fn max(i: usize, v: usize) { C[i].fetch_max(v as u64, Relaxed); }
    #[must_use]
    pub fn pause_ms() -> u64 {
        *PAUSE.get_or_init(|| {
            std::env::var("FALKORDB_VECTOR_M1_PAUSE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
        })
    }
    pub fn pause() {
        let ms = pause_ms();
        if ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
    /// A boundary outside the merge function (no main' to inspect).
    pub fn mark(phase: u64) {
        LOG.lock().unwrap().push([phase, super::w4::unix_ns(), 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64)> {
        NAMES.iter().zip(&C).map(|(n, c)| (*n, c.load(Relaxed))).collect()
    }
    pub fn reset() {
        for c in &C {
            c.store(0, Relaxed);
        }
        LOG.lock().unwrap().clear();
    }
}

/// SPIKE M1: log a boundary of the merge with what main' shares with main, then pause.
fn m1_mark(
    phase: u64,
    main: &VectorIndex,
    m2: Option<&VectorIndex>,
) {
    let mut row = [phase, w4::unix_ns(), 0, 0, 0, 0, 0, 0, 0, 0];
    if let Some(m2) = m2 {
        let (mut shared, mut copied, mut new, mut b_copied, mut b_new) = (0u64, 0u64, 0u64, 0u64, 0u64);
        if !Arc::ptr_eq(&m2.recs.root, &main.recs.root) {
            b_copied += (m2.recs.root.capacity() * 8 + 40) as u64;
        }
        for (ri, p) in m2.recs.root.iter().enumerate() {
            let Some(p) = p else { continue };
            let mp = main.recs.root.get(ri).and_then(|x| x.as_ref());
            match mp {
                Some(q) if Arc::ptr_eq(p, q) => {}
                Some(_) => b_copied += (16 + FANOUT * 8) as u64,
                None => b_new += (16 + FANOUT * 8) as u64,
            }
            for (pi, b) in p.blocks.iter().enumerate() {
                let Some(b) = b else { continue };
                let bytes = (48 + b.recs.capacity() * 4) as u64;
                match mp.and_then(|q| q.blocks[pi].as_ref()) {
                    Some(q) if Arc::ptr_eq(b, q) => shared += 1,
                    Some(_) => {
                        copied += 1;
                        b_copied += bytes;
                    }
                    None => {
                        new += 1;
                        b_new += bytes;
                    }
                }
            }
        }
        let (mut ip, mut ib) = (0u64, 0u64);
        for (i, pg) in m2.indeg.pages.iter().enumerate() {
            if main.indeg.pages.get(i).is_none_or(|q| !Arc::ptr_eq(pg, q)) {
                ip += 1;
                ib += (40 + pg.capacity() * 4) as u64;
            }
        }
        row[2..].copy_from_slice(&[shared, copied, new, b_copied, b_new, ip, ib, m2.recs.bytes() as u64]);
    }
    m1::LOG.lock().unwrap().push(row);
    m1::pause();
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

/// SPIKE DS1 switch: the delete step (arm `A`) in chunks (env `FALKORDB_VECTOR_DELETE_CHUNK`,
/// unset or 0 = as built, every affected node's repair held at once). With n > 0, main' is made
/// and the deletes applied first; then at most n affected nodes are repaired at a time (reading
/// the old main, which is immutable), their new lists set in main' and dropped before the next
/// chunk; the guard pass runs after every list is set, as built, recomputing each node's guard
/// candidates from the old main chunk by chunk instead of holding them. `u64::MAX` = not read.
pub static DELETE_CHUNK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// SPIKE DS1: the delete step's chunk size (0 = as built).
#[must_use]
pub fn delete_chunk() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let tl = DELETE_CHUNK_TL.with(std::cell::Cell::get);
    if tl != u64::MAX {
        return tl as usize;
    }
    let mut m = DELETE_CHUNK.load(Relaxed);
    if m == u64::MAX {
        m = std::env::var("FALKORDB_VECTOR_DELETE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        DELETE_CHUNK.store(m, Relaxed);
    }
    m as usize
}

/// SPIKE DS1: arm A's guard candidates of affected node `p`: its kept links and every live link
/// of its deleted neighbours, sorted and deduplicated; none when `p` has no vector (arm A then
/// keeps its live links and runs no guard for it).
fn delete_guard_ids(
    main: &VectorIndex,
    store: &AttributeStore,
    del: &RoaringBitmap,
    p: u32,
) -> Vec<u32> {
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
    if main.vec_of(store, p).is_none() {
        return vec![];
    }
    ids
}

thread_local! {
    /// SPIKE DS1: this thread's chunk size, overriding `DELETE_CHUNK` (`u64::MAX` = none; tests).
    pub static DELETE_CHUNK_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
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
}

impl Scratch {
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
        loop {
            let start_buf: [u32; 1];
            let list: &[u32] = if let Some(s) = start.take() {
                start_buf = [s];
                &start_buf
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
                cand[hint].2 = true;
                let (dp, p, _) = cand[hint];
                if let Some(v) = visited.as_deref_mut() {
                    v.push((dp, p));
                }
                self.links(p)
            };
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
                            self.score_batch(store, q, &ids[..m], &nodes[..m], l, hint, &mut cand, &mut sc.evals, &mut hint_min);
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
            self.score_batch(store, q, &ids[..m], &nodes[..m], l, hint, &mut cand, &mut sc.evals, &mut hint_min);
            if hint_min < hint {
                hint = hint_min;
            }
            hint_min = usize::MAX;
        }
        sc.lookups += lk;
        if repassed > 0 {
            w4::add(w4::REPASS, repassed);
        }
        T3_PASSED.with(|c| c.set(c.get() + passed));
        // SPIKE D5: search distances count in this thread's merge distances too.
        mdist_add(sc.evals - evals0);
        cand.into_iter().map(|c| (c.0, c.1)).collect()
    }

    /// SPIKE K1: score `ids` (their nodes in `nodes`) against `q` with staged prefetch and the
    /// 4-way kernel, and insert the ones that make the candidate list.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_batch(
        &self,
        store: &AttributeStore,
        q: &[f32],
        ids: &[u32],
        nodes: &[u64],
        l: usize,
        _hint: usize,
        cand: &mut Vec<(f32, u32, bool)>,
        evals: &mut u64,
        hint_min: &mut usize,
    ) {
        if ids.is_empty() {
            return;
        }
        let d = self.params.dim;
        let mut ptrs = [std::ptr::null::<f32>(); 32];
        store.vec_f32_staged(nodes, self.attr, d, &mut ptrs);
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
        let old: Option<Vec<u32>> = self.recs.get(id).map(<[u32]>::to_vec);
        if self.entry == EMPTY {
            self.set_list(id, &[]);
            self.clear_dead(id);
            self.live += 1;
            self.entry = id;
            return;
        }
        let mut pool = vec![];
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
        let t_p = std::time::Instant::now();
        let out = self.robust_prune(store, id, &mut pool, self.params.r);
        w1::since(w1::PRUNE, t_p);
        self.set_list(id, &out);
        self.note_prune(id, out.len());
        self.clear_dead(id);
        self.live += 1;
        let t_b = std::time::Instant::now();
        self.back_edges(store, id, &out);
        w1::since(w1::BACK, t_b);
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
        }
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.params.dim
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
        for node in removed {
            self.remove_everywhere(node);
        }
        Arc::make_mut(&mut self.w).insert_adds(store, adds);
        w1::since(w1::APPLY, t1);
        let mut froze = false;
        if self.f > 0 && self.w.live() >= self.f as u64 {
            self.freeze_w();
            froze = true;
        }
        if d4::on() {
            self.d4_check(store, &format!("{ev},froze={froze})"));
        }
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

    /// SPIKE W4: whether this version's index wants a merge: (b) only, merges on, and the frozen
    /// list holds K graphs, or its tombstones pass the per-mille of main's live nodes.
    #[must_use]
    pub fn wants_merge(&self) -> bool {
        if !self.tomb || !w4::on() || self.frozen.is_empty() || self.building {
            return false;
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
        Some(MergeInput {
            main: Arc::clone(&self.main),
            consumed: self.frozen.as_ref().clone(),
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
        s.merged += k as u64;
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
            && (published.merged != self.merged || (self.building && !published.building))
    }

    /// SPIKE W4: whether this fork's version would undo a merge `published` has.
    #[must_use]
    pub fn undoes_merge(
        &self,
        published: &Self,
    ) -> bool {
        Arc::ptr_eq(&self.merging, &published.merging)
            && (self.merged < published.merged || (self.building && !published.building))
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
        let pub_end = published.merged + published.frozen.len() as u64;
        let fork_end = self.merged + self.frozen.len() as u64;
        if published.merged < self.merged || pub_end > fork_end || pub_end < published.merged {
            w4::add(w4::ANOMALY, 1);
            return false;
        }
        let own_from = (pub_end - self.merged) as usize;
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
        let mut list = published.frozen.as_ref().clone();
        list.extend(self.frozen[own_from..].iter().cloned());
        self.frozen = Arc::new(list);
        self.main = Arc::clone(&published.main);
        self.merged = published.merged;
        self.merges = published.merges;
        // SPIKE C1: a build published since the fork: take its main.
        if self.building && !published.building {
            c1::add(c1::REBASES, 1);
        }
        self.building = published.building;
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
    // SPIKE M1: the working set before the pairs loop (adds' lists grow by about 2c each below).
    let gi: usize = guard_ids.iter().map(|v| v.capacity() * 4).sum();
    let rw: usize = rows.iter().map(|v| v.capacity() * 8).sum();
    m1::set(
        m1::DELSTEP_PEAK,
        gi + rw + (guard_ids.capacity() + rows.capacity() + adds.capacity()) * 24 + pairs.capacity() * 8,
    );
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
    let next = std::sync::atomic::AtomicUsize::new(0);
    let dists = std::sync::atomic::AtomicU64::new(0);
    let parts: Vec<(Vec<(usize, R)>, u64)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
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

/// SPIKE DS1: FNV-1a over a graph's lists: each id with a record, in order, its length and links;
/// the top 62 bits.
fn ds1_fingerprint(g: &VectorIndex) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u32| {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for x in g.recs.ids() {
        let l = g.links(x);
        eat(x);
        eat(l.len() as u32);
        for &y in l {
            eat(y);
        }
    }
    eat(g.entry);
    // 62 bits: VSTATS replies are i64 and clamp anything above i64::MAX.
    h >> 2
}

/// SPIKE DS1: arm A's delete step in chunks of `chunk` affected nodes. main' is made and the
/// deletes applied first (as built does it after the repairs; the repairs read only the old main,
/// so the order does not change them). Each chunk's repairs (as arm A's) are set in main' in
/// `affected` order and dropped. Then the guard, after every list is set as in arm A, a chunk at a
/// time: each node's candidates recomputed from the old main and filtered (not in its list, not
/// the entry) in parallel, then checked against main''s in-degrees serially, in `affected` order.
/// Returns main', the step's CPU (all parallel phases), the workers' share of it (0 when inline)
/// and the guard's no-room ids. Planted bug 30: the guard runs after each chunk's lists are set,
/// before later chunks', as a step freeing its candidates with its chunk would.
#[allow(clippy::too_many_arguments, reason = "spike DS1")]
fn delete_step_chunked(
    main: &VectorIndex,
    store: &AttributeStore,
    del: &RoaringBitmap,
    affected: &[u32],
    threads: usize,
    chunk: usize,
    bug: u8,
    pause_ns: &mut u64,
    ns_guard: &mut u64,
) -> (VectorIndex, u64, u64, Vec<u32>) {
    use std::time::Instant;
    let r = main.params.r;
    let mut m2: VectorIndex = main.clone();
    m2.ghosts = Records::new(m2.params.width);
    m2.dead = Arc::new(RoaringBitmap::new());
    for x in del {
        let old: Vec<u32> = m2.links(x).to_vec();
        for y in old {
            let d = m2.indeg.get(y as usize);
            m2.indeg.set(y as usize, d.saturating_sub(1));
        }
        m2.recs.remove(x);
    }
    // Only the set of records decides it, and the lists set below change no record's presence.
    if m2.entry == EMPTY || del.contains(m2.entry) {
        m2.entry = m2.recs.ids().next().unwrap_or(EMPTY);
    }
    let (mut cpu, mut workers) = (0u64, 0u64);
    let (mut b_new, mut b_hdr, mut b_ids, mut b_ids_len) = (0usize, 0usize, 0usize, 0usize);
    let mut no_room: Vec<u32> = vec![];
    let guard = |m2: &mut VectorIndex, part: &[u32], cpu: &mut u64, workers: &mut u64, no_room: &mut Vec<u32>| -> (usize, usize, usize) {
        let entry = m2.entry;
        let m2r = &*m2;
        let (cands, c, inl) = par_map(threads, part, |&p| {
            if bug == 3 {
                return vec![];
            }
            let now = m2r.links(p);
            let mut ids = delete_guard_ids(main, store, del, p);
            ids.retain(|x| *x != entry && !now.contains(x));
            ids
        });
        *cpu += c;
        if !inl {
            *workers += c;
        }
        for (&p, ids) in part.iter().zip(&cands) {
            for &x in ids {
                if m2.indeg.get(x as usize) > 0 {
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
        (
            cands.iter().map(|v| v.capacity() * 4).sum(),
            cands.iter().map(|v| v.len() * 4).sum(),
            cands.capacity() * 24,
        )
    };
    for part in affected.chunks(chunk) {
        let (out, c, inl) = par_map(threads, part, |&p| {
            let kept: Vec<u32> = main.links(p).iter().copied().filter(|y| !del.contains(*y)).collect();
            if bug == 3 {
                return kept;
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
                return kept;
            };
            let mut pool = Vec::with_capacity(ids.len());
            main.pool_batch(store, pv, &ids, &mut pool);
            main.robust_prune(store, p, &mut pool, r)
        });
        cpu += c;
        if !inl {
            workers += c;
        }
        b_new = b_new.max(out.iter().map(|x| x.capacity() * 4).sum());
        b_hdr = b_hdr.max(out.capacity() * 24);
        for (&p, nl) in part.iter().zip(&out) {
            m2.set_list(p, nl);
            if bug != 3 {
                m2.note_prune(p, nl.len());
            }
        }
        drop(out);
        if bug == 30 {
            let (a, b, h) = guard(&mut m2, part, &mut cpu, &mut workers, &mut no_room);
            b_ids = b_ids.max(a);
            b_ids_len = b_ids_len.max(b);
            b_hdr = b_hdr.max(h);
        }
    }
    let tp = Instant::now();
    m1_mark(2, main, Some(&m2));
    *pause_ns += tp.elapsed().as_nanos() as u64;
    let tg = Instant::now();
    if bug != 30 {
        for part in affected.chunks(chunk) {
            let (a, b, h) = guard(&mut m2, part, &mut cpu, &mut workers, &mut no_room);
            b_ids = b_ids.max(a);
            b_ids_len = b_ids_len.max(b);
            b_hdr = b_hdr.max(h);
        }
    }
    *ns_guard = tg.elapsed().as_nanos() as u64;
    // SPIKE M1 counters, per chunk at its fullest (nothing of a chunk outlives it).
    m1::set(m1::DEL_SETS, del.serialized_size() + affected.len() * 4);
    m1::set(m1::LISTS_NEW, b_new);
    m1::set(m1::LISTS_IDS, b_ids);
    m1::set(m1::LISTS_IDS_LEN, b_ids_len);
    m1::set(m1::LISTS_HDR, b_hdr);
    m1::set(m1::LISTS_N, affected.len());
    (m2, cpu, workers, no_room)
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
    // SPIKE M1: what the merge reads, and its first sets.
    m1::set(m1::MAIN_REC, main.recs.bytes());
    m1::set(m1::MAIN_INDEG, main.indeg.pages.len() * (40 + COW_PAGE * 4));
    m1::set(
        m1::FROZEN_REC,
        fs.iter().map(|g| g.recs.bytes() + g.ghosts.bytes()).sum(),
    );
    m1::set(
        m1::FROZEN_AUX,
        fs.iter()
            .map(|g| g.indeg.pages.len() * (40 + COW_PAGE * 4) + g.dead.serialized_size())
            .sum(),
    );
    m1::set(
        m1::INPUT_SETS,
        seen.serialized_size() + new_set.serialized_size() + new_nodes.capacity() * 16,
    );
    m1_mark(1, main, None);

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
    // SPIKE DS1: arm A in chunks when FALKORDB_VECTOR_DELETE_CHUNK > 0 (see `delete_chunk`).
    let chunk = if arm == b'A' { delete_chunk() } else { 0 };
    m1::set(m1::DS1_CHUNK, chunk);
    let mut pause_ns = 0u64;
    let mut ns_guard = 0u64;
    let (mut m2, cpu_d, del_workers_cpu, mut no_room) = if chunk > 0 {
        delete_step_chunked(main, store, &del, &affected, threads, chunk, bug, &mut pause_ns, &mut ns_guard)
    } else {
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
    // SPIKE M1: the delete step's output, held until the merge returns.
    m1::set(
        m1::DEL_SETS,
        del.serialized_size() + affected.capacity() * 4 + pruned.capacity(),
    );
    m1::set(m1::LISTS_NEW, lists.iter().map(|x| x.0.capacity() * 4).sum());
    m1::set(m1::LISTS_IDS, lists.iter().map(|x| x.1.capacity() * 4).sum());
    m1::set(m1::LISTS_IDS_LEN, lists.iter().map(|x| x.1.len() * 4).sum());
    m1::set(m1::LISTS_HDR, lists.capacity() * 48);
    m1::set(m1::LISTS_N, lists.len());
    let tp = Instant::now();
    m1_mark(2, main, None);
    pause_ns += tp.elapsed().as_nanos() as u64;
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
    let tg = Instant::now();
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
    ns_guard = tg.elapsed().as_nanos() as u64;
    (m2, cpu_d, if inline_d { 0 } else { cpu_d }, no_room)
    };
    no_room.sort_unstable();
    no_room.dedup();
    st.no_room = no_room.iter().filter(|&&x| m2.indeg.get(x as usize) == 0).count() as u64;
    st.ns_delete = t.elapsed().as_nanos() as u64;
    st.cpu_delete_all = thread_cpu_ns() - c_del + del_workers_cpu;
    m1::set(m1::DS1_NS_DELETE_NET, st.ns_delete.saturating_sub(pause_ns) as usize);
    m1::set(m1::DS1_CPU_DELETE, st.cpu_delete_all as usize);
    m1::set(m1::DS1_NS_GUARD, ns_guard as usize);
    m1::set(m1::DS1_FP_DELETE, ds1_fingerprint(&m2) as usize);
    st.dist_delete = mdist() - d_del;
    if d4::on() {
        d4::mstep(&m2, store, input.d4_id, "delete");
        d4::prev_links(&m2, main, &del, store, input.d4_id);
    }
    st.cpu_delete = cpu_d;
    let mut workers_cpu = del_workers_cpu;
    m1_mark(3, main, Some(&m2));

    // ---- insert, in rounds no larger than main'
    let l_build = m2.params.l_build;
    w5::set(w5::M_LBUILD, l_build);
    // A seeded link may name a new node a later round inserts: size the search stamps for it.
    if let Some(&(x, _)) = new_nodes.iter().max_by_key(|x| x.0) {
        m2.recs.end = m2.recs.end.max(x as usize + 1);
    }
    let mut rest: &[(u32, usize)] = &new_nodes;
    while !rest.is_empty() {
        st.rounds += 1;
        if m2.entry == EMPTY {
            let (x, _) = rest[0];
            m2.set_list(x, &[]);
            m2.entry = x;
            rest = &rest[1..];
            continue;
        }
        let take = rest.len().min(m2.recs.count.max(1));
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
        m1::max(
            m1::INS_ROUND_MAX,
            outs.iter().map(|o| o.capacity() * 4 + 24).sum::<usize>() + rev.capacity() * 8,
        );
        m1::set(m1::ROUNDS, st.rounds as usize);
        m1::set(m1::SCRATCH, (m2.recs.end + 1024) * 5 * threads);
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
    m1_mark(4, main, Some(&m2));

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
    if walk_on() && bug != 3 && m2.entry != EMPTY {
        walk(&mut m2, store, l_build, &mut st);
        if d4::on() {
            d4::mstep(&m2, store, input.d4_id, "walk");
        }
    }

    let before: std::collections::HashSet<*const Block> = main.recs.block_ptrs().into_iter().collect();
    let after = m2.recs.block_ptrs();
    st.blocks_total = after.len() as u64;
    st.blocks_copied = after.iter().filter(|p| !before.contains(p)).count() as u64;
    st.ns_total = t_all.elapsed().as_nanos() as u64;
    // CPU: this thread's, plus the workers' in the parallel phases (this thread waits there).
    st.cpu_total = thread_cpu_ns() - c_all + workers_cpu;
    st.dist_total = mdist() - d_all;
    m1::set(m1::WALK, if walk_on() { 2 * m2.recs.end } else { 0 });
    m1::set(m1::DS1_FP_END, ds1_fingerprint(&m2) as usize);
    m1_mark(5, main, Some(&m2));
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
    use crate::runtime::value::Value;
    use roaring::RoaringTreemap;
    use thin_vec::ThinVec;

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
            .map(|&i| Value::VecF32(Arc::new(vector(i, d).into_iter().collect::<ThinVec<f32>>())))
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
        let rows = [Value::VecF32(Arc::new(v.iter().copied().collect::<ThinVec<f32>>()))];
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
        for (f, tomb, ghost) in [(0, false, 0u8), (100, false, 0), (100, true, 0), (0, false, 1), (100, false, 1), (100, true, 1)] {
            GHOST_MODE.store(ghost, std::sync::atomic::Ordering::Relaxed);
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
                    println!("f={f} tomb={tomb} ghost={ghost} step {step}: live {} missing {missing} extra {extra} graphs {}", live.len(), s.graphs());
                    if s.graphs() == 1 {
                        let (a, b) = unreachable_split(&s.w);
                        println!("D2 unreachable from entry: no incoming {a}, some incoming {b}; {}", guard_counters());
                    }
                    assert_eq!(extra, 0);
                    // Ghosts off is the comparison: printed, not asserted (it loses nodes at F 100).
                    if dup == u64::MAX && missing > 0 && ghost == 1 {
                        bad.push(format!("f={f} tomb={tomb} ghost={ghost} step {step}: {missing} missing"));
                    }
                }
            }
        }
        GHOST_MODE.store(255, std::sync::atomic::Ordering::Relaxed);
        assert!(bad.is_empty(), "{bad:?}");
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
            .map(|v| Value::VecF32(Arc::new(v.iter().copied().collect::<ThinVec<f32>>())))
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
                    .map(|v| Value::VecF32(Arc::new(v.iter().copied().collect::<ThinVec<f32>>())))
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

    /// SPIKE DS1: the delete step in chunks gives the same main' as built: every list, every
    /// in-degree, the entry and the counts, for chunks of 1, 7, 64 and 500 affected nodes, on 1 and
    /// 4 threads. Main of 6,000 16-d random vectors (M 4, so R 8: a low degree, so the guard has
    /// work), 25% deleted and 300 inserted, all in one frozen graph. `DS1_BUG=30` plants bug 30 in the chunked runs (the guard after each chunk,
    /// before later chunks' lists are set): the test must then fail.
    #[test]
    fn ds1_delete_step_chunks_same_main() {
        let d = 16;
        let n = 6000u64;
        let bug: u8 = std::env::var("DS1_BUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut store = AttributeStore::new();
        put(&mut store, 0..n, d);
        let mut s = VectorSet::with(VectorParams::new(d, 4, 64, 10), 0, 0, true);
        s.build_main = true;
        s.build(&store, &(0..n).collect::<Vec<_>>());
        let mut st_f = store.new_version();
        let mut gone = RoaringTreemap::new();
        for i in (0..n).step_by(4) {
            gone.insert(i);
        }
        st_f.remove_all(&gone);
        put(&mut st_f, n..n + 300, d);
        for i in &gone {
            s.apply(&mut vec![(i, false)], &st_f);
        }
        for i in n..n + 300 {
            s.apply(&mut vec![(i, true)], &st_f);
        }
        s.freeze_w();
        let input = s.merge_input().unwrap();
        let run = |chunk: u64, threads: usize, bug: u8| {
            DELETE_CHUNK_TL.with(|c| c.set(chunk));
            let out = merge(&input, &st_f, threads, bug);
            DELETE_CHUNK_TL.with(|c| c.set(u64::MAX));
            out
        };
        let (a, sa) = run(0, 1, 0);
        assert!(sa.deleted == 1500 && sa.repruned > 1000, "deleted {} affected {}", sa.deleted, sa.repruned);
        for threads in [1usize, 4] {
            for chunk in [1u64, 7, 64, 500] {
                let (b, sb) = run(chunk, threads, bug);
                let end = a.recs.end.max(b.recs.end) as u32;
                let lists = (0..end).filter(|&x| a.recs.contains(x) != b.recs.contains(x) || a.links(x) != b.links(x)).count();
                let indeg = (0..end).filter(|&x| a.indeg.get(x as usize) != b.indeg.get(x as usize)).count();
                println!(
                    "chunk {chunk} threads {threads}: {lists} lists and {indeg} in-degrees differ of {end}; entry {} / {}; no_room {} / {}",
                    a.entry, b.entry, sa.no_room, sb.no_room
                );
                assert_eq!(lists, 0, "chunk {chunk} threads {threads}: {lists} lists differ");
                assert_eq!(indeg, 0, "chunk {chunk} threads {threads}: {indeg} in-degrees differ");
                assert_eq!((a.entry, a.recs.count, a.live), (b.entry, b.recs.count, b.live));
                assert_eq!((sa.no_room, sa.stranded, sa.rescued, sa.lost), (sb.no_room, sb.stranded, sb.rescued, sb.lost));
            }
        }
    }
}
