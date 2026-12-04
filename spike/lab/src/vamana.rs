//! Vamana (DiskANN) graph over a `NeighborStore`; vectors come in through `VectorSource`.
use crate::dist::sqeuclid;
use crate::source::VectorSource;
use crate::store::NeighborStore;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Spike 7b instrumentation: distance evaluations by build phase [search, new-node prune, back-edges + re-prunes].
pub static EV: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Prune target. 0 = params.r. DiskANN slack: store width params.r = 1.3R, prune target R.
pub static PRUNE_R: AtomicUsize = AtomicUsize::new(0);
/// Spike B: prune mode. 0 = eager (DiskANN occlude_list, today), 1 = eager but no scan after the
/// list is full, 2 = lazy (check a candidate only against links kept earlier in this round,
/// stop at the first that rules it out). All three keep the same links.
pub static PRUNE_MODE: AtomicUsize = AtomicUsize::new(0);
/// Links a new node keeps (0 = the prune target). HNSW keeps M of a 2M capacity.
pub static NEW_R: AtomicUsize = AtomicUsize::new(0);
/// Spike B counters: [prunes, sum pool size, pool > 200, pool > 750, kept links, kept from rank >= 64, kept from rank >= 200]
pub static PS: [AtomicU64; 7] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
pub static RANKSTATS: AtomicUsize = AtomicUsize::new(0);
/// `sorted` is the pool after the prune sorted and cut it; `kept` the links it kept.
pub fn pool_stats(pool_n: usize, sorted: &[(f32, u32)], kept: &[u32]) {
    PS[0].fetch_add(1, Ordering::Relaxed);
    PS[1].fetch_add(pool_n as u64, Ordering::Relaxed);
    PS[2].fetch_add((pool_n > 200) as u64, Ordering::Relaxed);
    PS[3].fetch_add((pool_n > 750) as u64, Ordering::Relaxed);
    if RANKSTATS.load(Ordering::Relaxed) == 0 {
        return;
    }
    PS[4].fetch_add(kept.len() as u64, Ordering::Relaxed);
    for &k in kept {
        let rank = sorted.iter().position(|x| x.1 == k).unwrap_or(usize::MAX);
        PS[5].fetch_add((rank >= 64) as u64, Ordering::Relaxed);
        PS[6].fetch_add((rank >= 200) as u64, Ordering::Relaxed);
    }
}
pub fn ev_add(k: usize, n: u64) {
    EV[k].fetch_add(n, Ordering::Relaxed);
}

#[derive(Clone, Debug)]
pub struct Params {
    pub r: usize,
    /// Beam width used while building.
    pub l: usize,
    pub alpha: f32,
    /// DiskANN-style cap on the prune pool (closest `maxc` candidates). None = uncapped.
    pub maxc: Option<usize>,
    /// If a fresh node ends up with in-degree 0, force an edge to it from a neighbour.
    pub force_in_edge: bool,
    /// DiskANN prune: rounds with cur_alpha = 1.0, 1.2, ... <= alpha (fills the list).
    /// false = one pass at alpha only (what the first toy did).
    pub multi_round_prune: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self { r: 32, l: 100, alpha: 1.2, maxc: Some(750), force_in_edge: false, multi_round_prune: true }
    }
}

/// Global dead-slot bitset. Dead nodes are still traversed (connectivity) but never returned.
#[derive(Clone, Default)]
pub struct DeadSet {
    bits: Vec<u64>,
    pub count: usize,
}

impl DeadSet {
    pub fn is_dead(&self, i: u32) -> bool {
        self.bits.get(i as usize / 64).is_some_and(|w| w >> (i % 64) & 1 == 1)
    }
    pub fn mark(&mut self, i: u32) {
        let w = i as usize / 64;
        if self.bits.len() <= w {
            self.bits.resize(w + 1, 0);
        }
        if self.bits[w] >> (i % 64) & 1 == 0 {
            self.bits[w] |= 1 << (i % 64);
            self.count += 1;
        }
    }
}

/// Reusable search state plus the distance-evaluation counter.
#[derive(Clone, Default)]
pub struct Scratch {
    stamp: Vec<u32>,
    epoch: u32,
    pub dist_evals: u64,
    todo: Vec<u32>,
    dbuf: Vec<f32>,
}

/// Extension point for delete repair (consolidation). Another experiment implements this;
/// `Vamana::mark_dead` only sets the bit, it repairs nothing.
pub trait DeleteRepair<S: NeighborStore> {
    fn repair<V: VectorSource>(&mut self, g: &mut Vamana<S>, vs: &V, deleted: u32);
}
pub struct NoRepair;
impl<S: NeighborStore> DeleteRepair<S> for NoRepair {
    fn repair<V: VectorSource>(&mut self, _: &mut Vamana<S>, _: &V, _: u32) {}
}

#[derive(Clone)]
pub struct Vamana<S: NeighborStore> {
    pub params: Params,
    pub store: S,
    pub entry: u32,
    pub dead: DeadSet,
    /// In-degree per node (live edges in the store).
    pub indeg: Vec<u32>,
    pub scratch: Scratch,
}

/// Node nearest to the centroid of `0..n` (skipping dead).
pub fn medoid<V: VectorSource>(vs: &V, n: usize, dead: &DeadSet) -> u32 {
    let d = vs.dim();
    let mut c = vec![0f64; d];
    let mut cnt = 0usize;
    for i in 0..n as u32 {
        if dead.is_dead(i) {
            continue;
        }
        cnt += 1;
        for (a, &x) in c.iter_mut().zip(vs.get(i)) {
            *a += x as f64;
        }
    }
    let c: Vec<f32> = c.iter().map(|x| (x / cnt.max(1) as f64) as f32).collect();
    (0..n as u32)
        .filter(|&i| !dead.is_dead(i))
        .map(|i| (sqeuclid(&c, vs.get(i)), i))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0, |x| x.1)
}

impl<S: NeighborStore> Vamana<S> {
    pub fn new(store: S, params: Params) -> Self {
        assert_eq!(store.r(), params.r);
        Self { params, store, entry: 0, dead: DeadSet::default(), indeg: vec![], scratch: Scratch::default() }
    }
    pub fn len(&self) -> usize {
        self.store.len()
    }
    pub fn is_empty(&self) -> bool {
        self.store.len() == 0
    }
    pub fn neighbors(&self, i: u32) -> &[u32] {
        self.store.get(i)
    }
    pub fn mark_dead(&mut self, i: u32) {
        self.dead.mark(i);
    }

    /// Greedy beam search from the entry. Returns the top results (live only, sorted) and
    /// fills `visited` with every expanded live node and its distance (the prune pool).
    pub fn search_into<V: VectorSource>(
        &self,
        vs: &V,
        q: &[f32],
        l: usize,
        sc: &mut Scratch,
        visited: &mut Vec<(f32, u32)>,
    ) -> Vec<(f32, u32)> {
        visited.clear();
        if self.is_empty() {
            return vec![];
        }
        let n = self.store.len();
        if sc.stamp.len() < n {
            sc.stamp.resize(n + 1024, 0);
        }
        sc.epoch += 1;
        let ep = sc.epoch;
        let mut cand: Vec<(f32, u32, bool)> = Vec::with_capacity(l + 1);
        sc.dist_evals += 1;
        cand.push((sqeuclid(q, vs.get(self.entry)), self.entry, false));
        sc.stamp[self.entry as usize] = ep;
        let mut hint = 0usize;
        loop {
            while hint < cand.len() && cand[hint].2 {
                hint += 1;
            }
            if hint >= cand.len() {
                break;
            }
            cand[hint].2 = true;
            let (dp, p, _) = cand[hint];
            if !self.dead.is_dead(p) {
                visited.push((dp, p));
            }
            let mut todo = std::mem::take(&mut sc.todo);
            let mut dbuf = std::mem::take(&mut sc.dbuf);
            todo.clear();
            for &nn in self.store.get(p) {
                if sc.stamp[nn as usize] == ep {
                    continue;
                }
                sc.stamp[nn as usize] = ep;
                todo.push(nn);
            }
            sc.dist_evals += todo.len() as u64;
            crate::dist::dist_many(vs, q, &todo, &mut dbuf);
            for (&nn, &dn) in todo.iter().zip(dbuf.iter()) {
                if cand.len() >= l && dn >= cand[cand.len() - 1].0 {
                    continue;
                }
                let at = cand.partition_point(|x| x.0 < dn);
                cand.insert(at, (dn, nn, false));
                if cand.len() > l {
                    cand.pop();
                }
                if at < hint {
                    hint = at;
                }
            }
            sc.todo = todo;
            sc.dbuf = dbuf;
        }
        cand.iter().filter(|c| !self.dead.is_dead(c.1)).map(|c| (c.0, c.1)).collect()
    }

    /// Top-k live ids by approximate distance. Beam width `l >= k`.
    pub fn search<V: VectorSource>(&self, vs: &V, q: &[f32], k: usize, l: usize, sc: &mut Scratch) -> Vec<(f32, u32)> {
        let mut vis = vec![];
        let mut r = self.search_into(vs, q, l.max(k), sc, &mut vis);
        r.truncate(k);
        r
    }

    /// RobustPrune. `pool` = (dist to p, id). Returns at most r ids.
    pub fn robust_prune<V: VectorSource>(
        &self,
        vs: &V,
        sc: &mut Scratch,
        p: u32,
        pool: &mut Vec<(f32, u32)>,
        alpha: f32,
    ) -> Vec<u32> {
        let r = match PRUNE_R.load(Ordering::Relaxed) {
            0 => self.params.r,
            x => x,
        };
        self.robust_prune_to(vs, sc, p, pool, alpha, r)
    }

    /// RobustPrune to an explicit target size.
    pub fn robust_prune_to<V: VectorSource>(
        &self,
        vs: &V,
        sc: &mut Scratch,
        p: u32,
        pool: &mut Vec<(f32, u32)>,
        alpha: f32,
        r: usize,
    ) -> Vec<u32> {
        pool.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        pool.dedup_by_key(|x| x.1);
        pool.retain(|x| x.1 != p && !self.dead.is_dead(x.1));
        if let Some(m) = self.params.maxc {
            pool.truncate(m);
        }
        let n = pool.len();
        let mut occ = vec![0f32; n]; // largest d(p,j)/d(s,j) seen; MAX = selected
        let mut res: Vec<u32> = Vec::with_capacity(r);
        let mut cur = if self.params.multi_round_prune { 1.0f32 } else { alpha };
        let mode = PRUNE_MODE.load(Ordering::Relaxed);
        if mode == 2 {
            let mut round_sel: Vec<usize> = Vec::with_capacity(r);
            while cur <= alpha * 1.0001 && res.len() < r {
                round_sel.clear();
                for i in 0..n {
                    if res.len() >= r {
                        break;
                    }
                    if occ[i] > cur {
                        continue;
                    }
                    let ci = vs.get(pool[i].1);
                    let mut k = 0;
                    while k < round_sel.len() && occ[i] <= cur {
                        sc.dist_evals += 1;
                        let dsj = sqeuclid(vs.get(pool[round_sel[k]].1), ci);
                        let ratio = if dsj <= 0.0 { f32::MAX / 2.0 } else { pool[i].0 / dsj };
                        if ratio > occ[i] {
                            occ[i] = ratio;
                        }
                        k += 1;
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
            return res;
        }
        while cur <= alpha * 1.0001 && res.len() < r {
            for i in 0..n {
                if res.len() >= r {
                    break;
                }
                if occ[i] > cur {
                    continue;
                }
                occ[i] = f32::MAX;
                let s = pool[i].1;
                res.push(s);
                if mode == 1 && res.len() >= r {
                    break;
                }
                let sv = vs.get(s);
                for j in i + 1..n {
                    if occ[j] > cur {
                        continue;
                    }
                    sc.dist_evals += 1;
                    let dsj = sqeuclid(sv, vs.get(pool[j].1));
                    let ratio = if dsj <= 0.0 { f32::MAX / 2.0 } else { pool[j].0 / dsj };
                    if ratio > occ[j] {
                        occ[j] = ratio;
                    }
                }
            }
            if cur >= alpha * 0.9999 {
                break;
            }
            cur = (cur * 1.2).min(alpha);
        }
        res
    }

    fn set_list(&mut self, i: u32, list: &[u32]) {
        for &x in self.store.get(i) {
            self.indeg[x as usize] -= 1;
        }
        for &x in list {
            self.indeg[x as usize] += 1;
        }
        self.store.set(i, list);
    }

    /// Add id -> m back-edges for every m in `out`, re-pruning on overflow.
    fn back_edges<V: VectorSource>(&mut self, vs: &V, sc: &mut Scratch, id: u32, out: &[u32], alpha: f32) {
        let r = self.params.r;
        for &m in out {
            let cur = self.store.get(m).to_vec();
            if cur.contains(&id) {
                continue;
            }
            if cur.len() < r {
                let mut v = cur;
                v.push(id);
                self.set_list(m, &v);
            } else {
                let mv = vs.get(m);
                let mut pool: Vec<(f32, u32)> = Vec::with_capacity(r + 1);
                for &x in cur.iter().chain(std::iter::once(&id)) {
                    sc.dist_evals += 1;
                    pool.push((sqeuclid(mv, vs.get(x)), x));
                }
                let nl = self.robust_prune(vs, sc, m, &mut pool, alpha);
                self.set_list(m, &nl);
            }
        }
    }

    fn force_in_edge<V: VectorSource>(&mut self, vs: &V, sc: &mut Scratch, id: u32, out: &[u32]) {
        if self.indeg[id as usize] != 0 {
            return;
        }
        for &m in out {
            let cur = self.store.get(m).to_vec();
            let mv = vs.get(m);
            let mut best: Option<(f32, usize)> = None;
            for (k, &t) in cur.iter().enumerate() {
                if self.indeg[t as usize] >= 2 {
                    sc.dist_evals += 1;
                    let dd = sqeuclid(mv, vs.get(t));
                    if best.is_none_or(|b| dd > b.0) {
                        best = Some((dd, k));
                    }
                }
            }
            if let Some((_, k)) = best {
                let mut v = cur;
                v[k] = id;
                self.set_list(m, &v);
                return;
            }
        }
    }

    /// Append node `id == len()` (its vector must already be in `vs`).
    pub fn insert<V: VectorSource>(&mut self, vs: &V, id: u32) {
        let alpha = self.params.alpha;
        self.insert_alpha(vs, id, alpha);
    }

    pub fn insert_alpha<V: VectorSource>(&mut self, vs: &V, id: u32, alpha: f32) {
        assert_eq!(id as usize, self.store.len(), "insert appends");
        self.store.push_node();
        self.indeg.push(0);
        if id == 0 {
            self.entry = 0;
            return;
        }
        let mut sc = std::mem::take(&mut self.scratch);
        let q = vs.get(id);
        let mut vis = vec![];
        let e0 = sc.dist_evals;
        self.search_into(vs, q, self.params.l, &mut sc, &mut vis);
        let e1 = sc.dist_evals;
        let out = self.robust_prune(vs, &mut sc, id, &mut vis, alpha);
        let e2 = sc.dist_evals;
        self.set_list(id, &out);
        self.back_edges(vs, &mut sc, id, &out, alpha);
        if self.params.force_in_edge {
            self.force_in_edge(vs, &mut sc, id, &out);
        }
        ev_add(0, e1 - e0);
        ev_add(1, e2 - e1);
        ev_add(2, sc.dist_evals - e2);
        self.scratch = sc;
    }

    /// Second-pass refinement of an existing node (DiskANN pass 2).
    pub fn refine<V: VectorSource>(&mut self, vs: &V, id: u32, alpha: f32) {
        let mut sc = std::mem::take(&mut self.scratch);
        let q = vs.get(id);
        let mut pool = vec![];
        self.search_into(vs, q, self.params.l, &mut sc, &mut pool);
        for &x in self.store.get(id) {
            sc.dist_evals += 1;
            pool.push((sqeuclid(q, vs.get(x)), x));
        }
        let out = self.robust_prune(vs, &mut sc, id, &mut pool, alpha);
        self.set_list(id, &out);
        self.back_edges(vs, &mut sc, id, &out, alpha);
        if self.params.force_in_edge {
            self.force_in_edge(vs, &mut sc, id, &out);
        }
        self.scratch = sc;
    }

    /// Insert 0..n in order. `refresh_medoid`: recompute the entry at n = 64, 128, 256, ...
    /// (cheap, O(n*d)); false keeps node 0 as entry (what the first toy did).
    pub fn build_incremental<V: VectorSource>(&mut self, vs: &V, n: usize, refresh_medoid: bool) {
        let alpha = self.params.alpha;
        self.build_pass(vs, n, refresh_medoid, alpha);
    }

    fn build_pass<V: VectorSource>(&mut self, vs: &V, n: usize, refresh_medoid: bool, alpha: f32) {
        for i in 0..n as u32 {
            self.insert_alpha(vs, i, alpha);
            let c = i as usize + 1;
            if refresh_medoid && c >= 64 && c.is_power_of_two() {
                self.entry = medoid(vs, c, &self.dead);
            }
        }
        if refresh_medoid {
            self.entry = medoid(vs, n, &self.dead);
        }
    }

    /// DiskANN-style build of 0..n: pass 1 inserts incrementally at alpha 1.0 (medoid entry
    /// refreshed at powers of two), then pass 2 re-prunes every node at `params.alpha` in a
    /// seeded random order from the final global medoid.
    pub fn build_two_pass<V: VectorSource>(&mut self, vs: &V, n: usize, order_seed: u64) {
        use rand::seq::SliceRandom;
        use rand::SeedableRng;
        self.build_pass(vs, n, true, 1.0);
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(order_seed));
        let alpha = self.params.alpha;
        for id in order {
            self.refine(vs, id, alpha);
        }
    }
}
