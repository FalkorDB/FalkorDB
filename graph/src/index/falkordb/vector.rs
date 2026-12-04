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
/// SPIKE W3a switch: how a deleted node's links are followed. 0 = skip (P0: a dead neighbour is
/// ignored), 1 = one hop (a dead neighbour is passed through: its live neighbours are scored and
/// pooled, it never is), 2 = two hops (a dead neighbour of a dead one is passed through too).
/// 255 = not read yet (env `FALKORDB_VECTOR_DEAD`, default 1). `GRAPH.DEBUG VDEAD n` sets it.
pub static DEAD_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

#[must_use]
pub fn dead_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let m = DEAD_MODE.load(Relaxed);
    if m != 255 {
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

    /// Every block's allocation, for the sharing test.
    #[cfg(test)]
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
            let mut stack: [(u32, u8); 256] = [(0, 0); 256];
            let mut sp = 0usize;
            for &nn in list {
                if sc.stamp[nn as usize] == ep {
                    continue;
                }
                sc.stamp[nn as usize] = ep;
                let mut cur: Option<(u32, u8)> = Some((nn, hops));
                // Depth-first over dead nodes only; `stack` holds pending dead ones (id, hops left).
                while let Some((x, left)) = cur.take().or_else(|| {
                    if sp > 0 {
                        sp -= 1;
                        Some(stack[sp])
                    } else {
                        None
                    }
                }) {
                    let x_dead = dead(x, &mut lk);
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
                        for &y in own.iter().chain(ghost) {
                            if sc.stamp[y as usize] == ep {
                                continue;
                            }
                            if left == 1 && dead(y, &mut lk) {
                                // Out of hops: left unstamped, a later path may still pass it.
                                continue;
                            }
                            sc.stamp[y as usize] = ep;
                            if sp < stack.len() {
                                stack[sp] = (y, left - 1);
                                sp += 1;
                            }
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
            pool.extend((0..m).map(|i| (dist[i], sl[i])));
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
        pool.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pool.dedup_by_key(|x| x.1);
        pool.retain(|x| x.1 != p && !self.is_dead(x.1));
        pool.truncate(self.params.max_candidates);
        let n = pool.len();
        let vecs: Vec<Option<&[f32]>> = pool.iter().map(|x| self.vec_of(store, x.1)).collect();
        let mut occ = vec![0f32; n];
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
                    for &dsj in &ds[..e - k] {
                        let ratio = if dsj <= 0.0 {
                            f32::MAX / 2.0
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
        for node in nodes {
            if store
                .vec_f32(node, self.attr)
                .is_some_and(|v| v.len() == self.params.dim)
            {
                self.insert(store, node);
            }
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
    pub frozen: Arc<Vec<Arc<VectorIndex>>>,
    pub w: Arc<VectorIndex>,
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
        Self::with(params, attr, f, tomb_mode_env())
    }

    #[must_use]
    pub fn with(
        params: VectorParams,
        attr: u16,
        f: usize,
        tomb: bool,
    ) -> Self {
        Self {
            w: Arc::new(VectorIndex::new(params.clone(), attr)),
            params,
            attr,
            f,
            tomb,
            frozen: Arc::new(Vec::new()),
        }
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.params.dim
    }

    /// Graphs searched per query: the frozen ones and W.
    #[must_use]
    pub fn graphs(&self) -> usize {
        self.frozen.len() + 1
    }

    fn freeze_w(&mut self) {
        let mut full = std::mem::replace(
            &mut self.w,
            Arc::new(VectorIndex::new(self.params.clone(), self.attr)),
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
            // (a): every graph with a live record of the id.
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
        for node in removed {
            self.remove_everywhere(node);
        }
        Arc::make_mut(&mut self.w).insert_adds(store, adds);
        w1::since(w1::APPLY, t1);
        if self.f > 0 && self.w.live() >= self.f as u64 {
            self.freeze_w();
        }
    }

    /// Build: insert the nodes in chunks of F, freezing each full chunk (a short last chunk stays
    /// in W).
    pub fn build(
        &mut self,
        store: &AttributeStore,
        nodes: &[u64],
    ) {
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
        let list: Vec<&VectorIndex> = self
            .frozen
            .iter()
            .map(AsRef::as_ref)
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
}
