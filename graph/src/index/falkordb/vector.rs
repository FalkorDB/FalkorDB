//! SPIKE P0 (#4030): the native vector index, as small as it can be. Spike code, never merged.
//!
//! One write graph W per index: a Vamana graph (DiskANN) that lives in the graph version, inside
//! [`FalkorDbIndex`](super::falkordb_index::FalkorDbIndex), behind an `Arc`. A writer's fork
//! changes its own copy (`Arc::make_mut`, then page-level copy-on-write below), readers keep the
//! one their version holds, and consecutive writers share it. No freeze, no frozen graphs, no
//! main graph, no merge, no background build.
//!
//! The index keeps **no copy of the vectors**: it holds neighbour lists of slot ids, a slot to
//! node id map and a dead set, and reads every vector from the version's [`AttributeStore`] by
//! borrowing ([`AttributeStore::vec_f32`]).
//!
//! A slot is a place in W, not a node id. A node's vector going in takes a new slot; the node's
//! vector changing or going away marks its old slot dead. Dead slots are never returned, and
//! (unlike the lab) never traversed either: their node may be gone from the store, its id reused
//! by another node, or its vector replaced, so W cannot read the vector the slot was built with.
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
    pub const NAMES: [&str; 22] = [
        "inserts", "ns_apply", "ns_search", "ns_prune", "ns_back_edges", "ns_back_prune",
        "ns_cow", "cow_copies", "cow_bytes", "ns_make_mut_w", "ns_medoid", "medoid_count",
        "ns_set_list", "ns_gil_hold", "ns_gil_wait", "publishes", "w_clone_bytes", "ns_dead_clone",
        "q_dist_evals", "q_count", "freezes", "q_graphs",
    ];
    pub static C: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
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

/// One neighbour page: 4080 bytes of `u32`, as the lab's `PagedStore`.
const PAGE_U32: usize = 1020;
/// Entries per page of a [`CowVec`].
const COW_PAGE: usize = 1024;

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

/// Neighbour lists: fixed records of `width` slot ids, EMPTY-padded, in copy-on-write pages
/// (the lab's `PagedStore`).
#[derive(Clone)]
struct Links {
    width: usize,
    per_page: usize,
    len: usize,
    pages: Vec<Arc<[u32; PAGE_U32]>>,
}

impl Links {
    fn new(width: usize) -> Self {
        assert!(width > 0 && width <= PAGE_U32);
        Self {
            width,
            per_page: PAGE_U32 / width,
            len: 0,
            pages: Vec::new(),
        }
    }

    fn push(&mut self) -> u32 {
        if self.len.is_multiple_of(self.per_page) {
            self.pages.push(Arc::new([EMPTY; PAGE_U32]));
        }
        self.len += 1;
        (self.len - 1) as u32
    }

    fn get(
        &self,
        i: u32,
    ) -> &[u32] {
        let i = i as usize;
        let at = (i % self.per_page) * self.width;
        let rec = &self.pages[i / self.per_page][at..at + self.width];
        let n = rec.iter().position(|&x| x == EMPTY).unwrap_or(rec.len());
        &rec[..n]
    }

    fn set(
        &mut self,
        i: u32,
        list: &[u32],
    ) {
        let i = i as usize;
        let at = (i % self.per_page) * self.width;
        let pg = &mut self.pages[i / self.per_page];
        if Arc::strong_count(pg) > 1 {
            let t = std::time::Instant::now();
            Arc::make_mut(pg);
            w1::since(w1::COW, t);
            w1::add(w1::COW_N, 1);
            w1::add(w1::COW_B, (PAGE_U32 * 4) as u64);
        }
        let page = Arc::make_mut(pg);
        let rec = &mut page[at..at + self.width];
        rec[..list.len()].copy_from_slice(list);
        rec[list.len()..].fill(EMPTY);
    }
}

/// Per-thread search state, reused across searches: visited stamps by slot.
#[derive(Default)]
struct Scratch {
    stamp: Vec<u32>,
    epoch: u32,
    /// SPIKE W2: distance evaluations since last taken.
    evals: u64,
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

/// The write graph W of one native vector index.
#[derive(Clone)]
pub struct VectorIndex {
    params: VectorParams,
    /// The indexed attribute's id in the node attribute store.
    attr: u16,
    links: Links,
    slot_node: CowVec<u64>,
    /// Node id to its live slot, EMPTY for none.
    node_slot: CowVec<u32>,
    indeg: CowVec<u32>,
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
            links: Links::new(params.width),
            params,
            attr,
            slot_node: CowVec::new(u64::MAX),
            node_slot: CowVec::new(EMPTY),
            indeg: CowVec::new(0),
            dead: Arc::new(RoaringBitmap::new()),
            live: 0,
            entry: EMPTY,
        }
    }

    #[must_use]
    /// Bytes of the page tables (pointer vectors) that `make_mut` of W clones.
    pub fn page_table_bytes(&self) -> u64 {
        ((self.links.pages.len() + self.slot_node.pages.len() + self.node_slot.pages.len()
            + self.indeg.pages.len())
            * 8) as u64
    }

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

    /// Slots ever taken, dead ones included.
    #[must_use]
    pub const fn slots(&self) -> usize {
        self.links.len
    }

    /// Dead slots.
    #[must_use]
    pub fn dead_count(&self) -> u64 {
        self.dead.len()
    }

    /// Whether node `node` has a live slot.
    #[must_use]
    pub fn contains(
        &self,
        node: u64,
    ) -> bool {
        self.node_slot.get(node as usize) != EMPTY
    }

    #[inline]
    fn is_dead(
        &self,
        slot: u32,
    ) -> bool {
        self.dead.contains(slot)
    }

    /// The vector of `slot`'s node, borrowed from `store` (not from `self`, so W can change while
    /// it is held).
    #[inline]
    fn vec_of<'s>(
        &self,
        store: &'s AttributeStore,
        slot: u32,
    ) -> Option<&'s [f32]> {
        let node = self.slot_node.get(slot as usize);
        store
            .vec_f32(node, self.attr)
            .filter(|v| v.len() == self.params.dim)
    }

    /// Greedy beam search from the entry over live slots. Returns the live candidates found,
    /// closest first, at most `l`; `visited` gets every expanded slot and its distance.
    fn search_into(
        &self,
        store: &AttributeStore,
        q: &[f32],
        l: usize,
        sc: &mut Scratch,
        mut visited: Option<&mut Vec<(f32, u32)>>,
    ) -> Vec<(f32, u32)> {
        if self.entry == EMPTY {
            return vec![];
        }
        let Some(ev) = self.vec_of(store, self.entry) else {
            return vec![];
        };
        let ep = sc.begin(self.links.len);
        let mut cand: Vec<(f32, u32, bool)> = Vec::with_capacity(l + 1);
        sc.evals += 1;
        cand.push((sqeuclid(q, ev), self.entry, false));
        sc.stamp[self.entry as usize] = ep;
        let mut hint = 0usize;
        let mut hint_min = usize::MAX;
        loop {
            while hint < cand.len() && cand[hint].2 {
                hint += 1;
            }
            if hint >= cand.len() {
                break;
            }
            cand[hint].2 = true;
            let (dp, p, _) = cand[hint];
            if let Some(v) = visited.as_deref_mut() {
                v.push((dp, p));
            }
            let mut ids = [0u32; 32];
            let mut nodes = [0u64; 32];
            let mut m = 0usize;
            // SPIKE W3a: a dead neighbour is passed through (never scored, never a candidate).
            let hops = dead_mode();
            let mut stack: [(u32, u8); 256] = [(0, 0); 256];
            let mut sp = 0usize;
            for &nn in self.links.get(p) {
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
                    if !self.is_dead(x) {
                        if m == 32 {
                            self.score_batch(store, q, &ids[..m], &nodes[..m], l, hint, &mut cand, &mut sc.evals, &mut hint_min);
                            m = 0;
                        }
                        ids[m] = x;
                        nodes[m] = self.slot_node.get(x as usize);
                        m += 1;
                    } else if left > 0 {
                        for &y in self.links.get(x) {
                            if sc.stamp[y as usize] == ep {
                                continue;
                            }
                            if self.is_dead(y) && left == 1 {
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

    /// SPIKE K1: (distance to `q`, slot) of each of `ids` that has a vector, appended to `pool`.
    fn pool_batch(
        &self,
        store: &AttributeStore,
        q: &[f32],
        ids: &[u32],
        nodes: &[u64],
        pool: &mut Vec<(f32, u32)>,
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
        pool.extend((0..m).map(|i| (dist[i], sl[i])));
    }

    /// RobustPrune, the lab's lazy multi-round variant (spike B mode 2). `pool` = (squared
    /// distance to `p`, slot). Returns at most `r` slots.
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

    fn set_list(
        &mut self,
        i: u32,
        list: &[u32],
    ) {
        let old: Vec<u32> = self.links.get(i).to_vec();
        for x in old {
            let d = self.indeg.get(x as usize);
            self.indeg.set(x as usize, d.saturating_sub(1));
        }
        for &x in list {
            let d = self.indeg.get(x as usize);
            self.indeg.set(x as usize, d + 1);
        }
        self.links.set(i, list);
    }

    /// SPIKE W3a: the live slots of `xs`, and, per `dead_mode`, the live neighbours of each dead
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
            if !self.is_dead(x) {
                seen.push(x);
                out.push(x);
            } else if left > 0 {
                seen.push(x);
                for &y in self.links.get(x) {
                    if !self.is_dead(y) || left > 1 {
                        stack.push((y, left - 1));
                    }
                }
            }
        }
    }

    /// Add `id -> m` back-edges for every `m` in `out`, re-pruning a full list, with the
    /// reachability guard: a slot a re-prune leaves with no incoming link goes back in, room
    /// permitting.
    fn back_edges(
        &mut self,
        store: &AttributeStore,
        id: u32,
        out: &[u32],
    ) {
        for &m in out {
            let cur = self.links.get(m).to_vec();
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
            {
                let mut nodes = [0u64; 32];
                let mut sl = [0u32; 32];
                let mut cnt = 0;
                let mut all: Vec<u32> = Vec::with_capacity(cur.len() + 1);
                self.live_with_dead_neighbours(cur.iter().copied().chain(std::iter::once(id)), m, &mut all);
                for &x in &all {
                    if cnt == 32 {
                        self.pool_batch(store, mv, &sl[..cnt], &nodes[..cnt], &mut pool);
                        cnt = 0;
                    }
                    sl[cnt] = x;
                    nodes[cnt] = self.slot_node.get(x as usize);
                    cnt += 1;
                }
                self.pool_batch(store, mv, &sl[..cnt], &nodes[..cnt], &mut pool);
            }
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
                let now = self.links.get(m);
                if now.len() < self.params.width {
                    let mut v = now.to_vec();
                    v.push(x);
                    self.set_list(m, &v);
                }
            }
        }
    }

    /// The live slot nearest the centroid of the live slots.
    fn medoid(
        &self,
        store: &AttributeStore,
    ) -> u32 {
        let mut c = vec![0f64; self.params.dim];
        let mut cnt = 0usize;
        for s in 0..self.links.len as u32 {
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
        (0..self.links.len as u32)
            .filter(|&s| !self.is_dead(s))
            .filter_map(|s| self.vec_of(store, s).map(|v| (sqeuclid(&c, v), s)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(self.entry, |x| x.1)
    }

    /// Insert node `node`, whose vector `store` holds, under a new slot. The caller has marked
    /// any older slot of the node dead.
    fn insert(
        &mut self,
        store: &AttributeStore,
        node: u64,
    ) {
        let slot = self.links.push();
        self.slot_node.set(slot as usize, node);
        let Some(q) = self.vec_of(store, slot) else {
            // No vector of the index's dimension: the slot stays, dead and unlinked.
            Arc::make_mut(&mut self.dead).insert(slot);
            return;
        };
        self.node_slot.set(node as usize, slot);
        self.indeg.set(slot as usize, 0);
        self.live += 1;
        if self.entry == EMPTY {
            self.entry = slot;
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
            );
        });
        w1::since(w1::SEARCH, t_s);
        let t_p = std::time::Instant::now();
        let out = self.robust_prune(store, slot, &mut pool, self.params.r);
        w1::since(w1::PRUNE, t_p);
        self.set_list(slot, &out);
        let t_b = std::time::Instant::now();
        self.back_edges(store, slot, &out);
        w1::since(w1::BACK, t_b);
        w1::add(w1::INSERTS, 1);
        if self.live >= 64 && self.live.is_power_of_two() {
            let t_m = std::time::Instant::now();
            self.entry = self.medoid(store);
            w1::since(w1::MEDOID, t_m);
            w1::add(w1::MEDOID_N, 1);
        }
    }


    /// SPIKE B1: insert `nodes` (all with vectors in `store`) as one batch. Every new node
    /// searches W as it was before the batch (new slots are linked to nothing yet, so the search
    /// cannot reach them), its prune pool also gets the other new nodes with exact distances
    /// (`own`), then the reverse links are grouped by target and each target is pruned once.
    fn insert_batch(
        &mut self,
        store: &AttributeStore,
        nodes: &[u64],
        own: bool,
        capped: bool,
    ) {
        let live_before = self.live;
        let mut slots: Vec<u32> = Vec::with_capacity(nodes.len());
        for &node in nodes {
            let slot = self.links.push();
            self.slot_node.set(slot as usize, node);
            if self.vec_of(store, slot).is_none() {
                Arc::make_mut(&mut self.dead).insert(slot);
                continue;
            }
            self.node_slot.set(node as usize, slot);
            self.indeg.set(slot as usize, 0);
            self.live += 1;
            slots.push(slot);
        }
        if slots.is_empty() {
            return;
        }
        let mut first = 0;
        if self.entry == EMPTY {
            self.entry = slots[0];
            first = 1;
        }
        let new: &[u32] = &slots[first..];
        // Phase 1 and 2: search and prune every new node against W-before; set its out-list.
        let mut outs: Vec<Vec<u32>> = Vec::with_capacity(new.len());
        for &slot in new {
            let q = self.vec_of(store, slot).expect("checked");
            let mut pool = vec![];
            let t_s = std::time::Instant::now();
            SCRATCH.with(|sc| {
                self.search_into(store, q, self.params.l_build, &mut sc.borrow_mut(), Some(&mut pool));
            });
            w1::since(w1::SEARCH, t_s);
            let t_p = std::time::Instant::now();
            if own {
                // Mode 3 caps the batch's own candidates at the nearest L_build of them.
                let mut mine: Vec<(f32, u32)> = vec![];
                let outp = &mut pool;
                let pool = &mut mine;
                let mut ids = [0u32; 32];
                let mut nds = [0u64; 32];
                let mut cnt = 0;
                for &o in new {
                    if o == slot {
                        continue;
                    }
                    if cnt == 32 {
                        self.pool_batch(store, q, &ids[..cnt], &nds[..cnt], pool);
                        cnt = 0;
                    }
                    ids[cnt] = o;
                    nds[cnt] = self.slot_node.get(o as usize);
                    cnt += 1;
                }
                self.pool_batch(store, q, &ids[..cnt], &nds[..cnt], pool);
                if capped && pool.len() > self.params.l_build {
                    pool.sort_by(|a, b| a.0.total_cmp(&b.0));
                    pool.truncate(self.params.l_build);
                }
                outp.extend(mine);
            }
            let out = self.robust_prune(store, slot, &mut pool, self.params.r);
            w1::since(w1::PRUNE, t_p);
            outs.push(out);
        }
        // Set all out-lists first, then group the reverse links by target.
        for (&slot, out) in new.iter().zip(&outs) {
            self.set_list(slot, out);
        }
        let t_b = std::time::Instant::now();
        let mut rev: Vec<(u32, u32)> = Vec::new();
        for (&slot, out) in new.iter().zip(&outs) {
            rev.extend(out.iter().map(|&m| (m, slot)));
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
        let cur = self.links.get(m).to_vec();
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
        for chunk in all.chunks(32) {
            let mut nds = [0u64; 32];
            for (k, &x) in chunk.iter().enumerate() {
                nds[k] = self.slot_node.get(x as usize);
            }
            self.pool_batch(store, mv, chunk, &nds[..chunk.len()], &mut pool);
        }
        let t_bp = std::time::Instant::now();
        let nl = self.robust_prune(store, m, &mut pool, self.params.r);
        w1::since(w1::BACK_PRUNE, t_bp);
        self.set_list(m, &nl);
        for x in all {
            if nl.contains(&x) || x == self.entry || self.indeg.get(x as usize) > 0 {
                continue;
            }
            let now = self.links.get(m);
            if now.len() < self.params.width {
                let mut v = now.to_vec();
                v.push(x);
                self.set_list(m, &v);
            }
        }
    }

    /// Mark node `node`'s live slot dead, if it has one. The entry moves to a live neighbour, or
    /// to any live slot.
    fn remove(
        &mut self,
        node: u64,
    ) {
        let slot = self.node_slot.get(node as usize);
        if slot == EMPTY {
            return;
        }
        self.node_slot.set(node as usize, EMPTY);
        Arc::make_mut(&mut self.dead).insert(slot);
        self.live -= 1;
        if slot == self.entry {
            self.entry = self
                .links
                .get(slot)
                .iter()
                .copied()
                .find(|&x| !self.is_dead(x))
                .or_else(|| (0..self.links.len as u32).find(|&x| !self.is_dead(x)))
                .unwrap_or(EMPTY);
        }
    }

    /// Apply one unit of work's changes, `(node, add)` in the order they were staged: each node's
    /// last change counts. An add puts the node's current vector in under a new slot (an update
    /// marks the old slot dead first); a remove marks its slot dead.
    pub fn apply(
        &mut self,
        changes: &mut Vec<(u64, bool)>,
        store: &AttributeStore,
    ) {
        // Stable sort by node, so the last change of each node is the last of its run.
        changes.sort_by_key(|c| c.0);
        let mode = batch_mode();
        let mut adds: Vec<u64> = vec![];
        let mut i = 0;
        while i < changes.len() {
            let mut j = i;
            while j + 1 < changes.len() && changes[j + 1].0 == changes[i].0 {
                j += 1;
            }
            let (node, add) = changes[j];
            self.remove(node);
            if add {
                adds.push(node);
            }
            i = j + 1;
        }
        if mode == 0 || adds.len() < 2 {
            for node in adds {
                self.insert(store, node);
            }
        } else {
            self.insert_batch(store, &adds, mode == 1 || mode == 3, mode == 3);
        }
        changes.clear();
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
        let mut res = SCRATCH.with(|sc| self.search_into(store, q, l, &mut sc.borrow_mut(), None));
        res.truncate(k);
        res.into_iter()
            .map(|(d, s)| (self.slot_node.get(s as usize), d))
            .collect()
    }
}

/// SPIKE W2: what a version holds per native vector index: a list of frozen graphs (their links
/// never change again) and the write graph W. The list is an `Arc` of `Arc`s: a version's clone
/// shares it, a writer's freeze copies only the list of pointers, so a reader keeps its own.
#[derive(Clone)]
pub struct VectorSet {
    params: VectorParams,
    attr: u16,
    /// A graph freezes when an apply leaves W with this many live nodes; 0 = never.
    f: usize,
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
        Self {
            w: Arc::new(VectorIndex::new(params.clone(), attr)),
            params,
            attr,
            f,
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
        let full = std::mem::replace(
            &mut self.w,
            Arc::new(VectorIndex::new(self.params.clone(), self.attr)),
        );
        Arc::make_mut(&mut self.frozen).push(full);
        w1::add(w1::FREEZES, 1);
    }

    /// Apply staged changes to W (in this version's own copy) and freeze it if it reached F.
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
        w.apply(changes, store);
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
    /// deduplicate by node, return the top k.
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
        let evals = SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            sc.evals = 0;
            for g in self.frozen.iter().map(AsRef::as_ref).chain(std::iter::once(self.w.as_ref())) {
                if g.entry == EMPTY {
                    continue;
                }
                graphs += 1;
                let mut r = g.search_into(store, q, l, &mut sc, None);
                r.truncate(k);
                all.extend(r.into_iter().map(|(d, s)| (g.slot_node.get(s as usize), d)));
            }
            sc.evals
        });
        w1::add(w1::Q_DIST, evals);
        w1::add(w1::Q_COUNT, 1);
        w1::add(w1::Q_GRAPHS, graphs);
        // Stable: equal distances keep each graph's search order (frozen graphs first).
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut seen = std::collections::HashSet::new();
        all.retain(|x| seen.insert(x.0));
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

    /// A writer's copy of W shares every page it does not write with the version it forked from,
    /// and that version (a reader's) does not see the writer's insert.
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

        let shared = published
            .links
            .pages
            .iter()
            .zip(&fork.links.pages)
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count();
        let total = fork.links.pages.len();
        println!("link pages shared by the writer's W: {shared} of {total}");
        assert!(
            shared > 0 && total - shared <= 1 + 64,
            "one insert writes at most R + 1 lists"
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
}
