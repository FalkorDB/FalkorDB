//! Parallel build / merge experiments (frozen-snapshot batches, grouped backward edges).
use crate::dist::sqeuclid;
use crate::source::VectorSource;
use crate::store::{NeighborStore, PagedStore};
use crate::vamana::{medoid, Scratch, Vamana};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Reachability guard (#3886 spike): 1 = when a re-prune drops a node's last incoming link, put it back (room permitting).
pub static GUARD: AtomicUsize = AtomicUsize::new(0);
/// [re-added links, re-adds refused because the list was at capacity]
pub static GUARD_STATS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub fn thread_cpu_us() -> f64 {
    #[repr(C)]
    struct Ts {
        s: i64,
        ns: i64,
    }
    extern "C" {
        fn clock_gettime(id: i32, ts: *mut Ts) -> i32;
    }
    let mut t = Ts { s: 0, ns: 0 };
    #[cfg(target_os = "macos")]
    const ID: i32 = 16;
    #[cfg(not(target_os = "macos"))]
    const ID: i32 = 3;
    unsafe { clock_gettime(ID, &mut t) };
    t.s as f64 * 1e6 + t.ns as f64 / 1e3
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub wall_ms: f64,
    /// main thread CPU + all worker thread CPU
    pub cpu_ms: f64,
    pub t_search_ms: f64,
    pub t_group_ms: f64,
    pub t_back_ms: f64,
    pub t_apply_ms: f64,
    pub evals: u64,
    /// sum over publish units (batches) of distinct pages written
    pub pages_touched: u64,
    pub record_writes: u64,
    pub pages_cloned: u64,
    pub batches: u64,
    pub vec_bytes_read: f64,
    /// worker-thread CPU (ms) inside the parallel phases (0 when th == 1: runs inline)
    pub worker_cpu_ms: f64,
}

pub struct Acc {
    cpu_us: AtomicU64,
    evals: AtomicU64,
}

/// Run `f(i, scratch)` for i in 0..n on `th` threads (inline when th == 1).
fn par_map<T: Send, F: Fn(usize, &mut Scratch) -> T + Sync>(n: usize, th: usize, grain: usize, acc: &Acc, f: F) -> Vec<T> {
    if th <= 1 || n < 2 {
        let mut sc = Scratch::default();
        let r: Vec<T> = (0..n).map(|i| f(i, &mut sc)).collect();
        acc.evals.fetch_add(sc.dist_evals, Ordering::Relaxed);
        return r;
    }
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..th)
            .map(|_| {
                s.spawn(|| {
                    let c0 = thread_cpu_us();
                    let mut sc = Scratch::default();
                    let mut out = vec![];
                    loop {
                        let st = next.fetch_add(grain, Ordering::Relaxed);
                        if st >= n {
                            break;
                        }
                        for i in st..(st + grain).min(n) {
                            out.push((i, f(i, &mut sc)));
                        }
                    }
                    acc.evals.fetch_add(sc.dist_evals, Ordering::Relaxed);
                    acc.cpu_us.fetch_add((thread_cpu_us() - c0) as u64, Ordering::Relaxed);
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut r: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for p in parts {
        for (i, v) in p {
            r[i] = Some(v);
        }
    }
    r.into_iter().map(|x| x.unwrap()).collect()
}

fn set_list(g: &mut Vamana<PagedStore>, i: u32, list: &[u32]) {
    for &x in g.store.get(i) {
        g.indeg[x as usize] -= 1;
    }
    for &x in list {
        g.indeg[x as usize] += 1;
    }
    g.store.set(i, list);
}

/// New neighbour list of `m` after adding `adds` (None = unchanged). Read-only.
fn compute_add<V: VectorSource>(g: &Vamana<PagedStore>, vs: &V, sc: &mut Scratch, m: u32, adds: &[u32]) -> Option<Vec<u32>> {
    let r = g.params.r;
    let cur = g.store.get(m);
    let mut all = cur.to_vec();
    for &a in adds {
        if a != m && !all.contains(&a) {
            all.push(a);
        }
    }
    if all.len() == cur.len() {
        return None;
    }
    if all.len() <= r {
        return Some(all);
    }
    let mv = vs.get(m);
    sc.dist_evals += all.len() as u64;
    let mut ds = Vec::with_capacity(all.len());
    crate::dist::dist_many(vs, mv, &all, &mut ds);
    let mut pool: Vec<(f32, u32)> = ds.into_iter().zip(all.iter().copied()).collect();
    Some(g.robust_prune(vs, sc, m, &mut pool, g.params.alpha))
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn distinct(mut v: Vec<u32>) -> u64 {
    v.sort_unstable();
    v.dedup();
    v.len() as u64
}

/// One frozen-snapshot batch: ids `a..b` (vectors in `vs`, `a == g.len()`), `th` threads.
/// Returns the targets (old node ids) that received backward edges.
pub fn batch_step<V: VectorSource + Sync>(g: &mut Vamana<PagedStore>, vs: &V, a: u32, b: u32, th: usize, acc: &Acc, st: &mut Stats) -> Vec<u32> {
    batch_step_seeded(g, vs, a, b, th, acc, st, None)
}

/// L1 lab: `seed` = the new nodes' own frozen graph (local id x <-> global id a + x). When given, each new node's
/// prune pool also gets its frozen out-edges (exact distances), de-duplicated against the search's visited set.
pub fn batch_step_seeded<V: VectorSource + Sync>(g: &mut Vamana<PagedStore>, vs: &V, a: u32, b: u32, th: usize, acc: &Acc, st: &mut Stats, seed: Option<&Vamana<PagedStore>>) -> Vec<u32> {
    assert_eq!(a as usize, g.len());
    let alpha = g.params.alpha;
    let l = g.params.l;
    // phase 1: search + prune against the frozen graph, in parallel
    let t = Instant::now();
    let outs: Vec<Vec<u32>> = {
        let gr: &Vamana<PagedStore> = g;
        par_map((b - a) as usize, th, 8, acc, |k, sc| {
            let id = a + k as u32;
            let mut vis = vec![];
            let e0 = sc.dist_evals;
            gr.search_into(vs, vs.get(id), l, sc, &mut vis);
            let e1 = sc.dist_evals;
            if let Some(w) = seed {
                let q = vs.get(id);
                for &x in w.neighbors(k as u32) {
                    let gx = a + x;
                    if !vis.iter().any(|v| v.1 == gx) {
                        sc.dist_evals += 1;
                        vis.push((sqeuclid(q, vs.get(gx)), gx));
                    }
                }
                vis.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            }
            let pool_n = vis.len();
            let o = match crate::vamana::NEW_R.load(std::sync::atomic::Ordering::Relaxed) {
                0 => gr.robust_prune(vs, sc, id, &mut vis, alpha),
                k => gr.robust_prune_to(vs, sc, id, &mut vis, alpha, k),
            };
            crate::vamana::pool_stats(pool_n, &vis, &o);
            crate::vamana::ev_add(0, e1 - e0);
            crate::vamana::ev_add(1, sc.dist_evals - e1);
            o
        })
    };
    st.t_search_ms += ms(t);
    // phase 2 (serial, cheap): publish new nodes' lists, collect (target, new id) pairs
    let t = Instant::now();
    g.store.take_touched();
    for _ in a..b {
        g.store.push_node();
        g.indeg.push(0);
    }
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(outs.len() * g.params.r);
    for (k, out) in outs.iter().enumerate() {
        let id = a + k as u32;
        set_list(g, id, out);
        for &m in out {
            pairs.push((m, id));
        }
    }
    pairs.sort_unstable();
    let mut bounds = vec![0usize];
    for i in 1..pairs.len() {
        if pairs[i].0 != pairs[i - 1].0 {
            bounds.push(i);
        }
    }
    bounds.push(pairs.len());
    let ng = bounds.len() - 1;
    st.t_group_ms += ms(t);
    // phase 3: per-target new lists in parallel (each target owned by exactly one task)
    let t = Instant::now();
    let patches: Vec<(u32, Vec<u32>, Option<Vec<u32>>)> = {
        let gr: &Vamana<PagedStore> = g;
        par_map(ng, th, 16, acc, |k, sc| {
            let m = pairs[bounds[k]].0;
            let adds: Vec<u32> = pairs[bounds[k]..bounds[k + 1]].iter().map(|p| p.1).collect();
            let e0 = sc.dist_evals;
            let r = compute_add(gr, vs, sc, m, &adds);
            crate::vamana::ev_add(2, sc.dist_evals - e0);
            (m, adds, r)
        })
    };
    st.t_back_ms += ms(t);
    // phase 4: apply (serial memcpy of 128-byte records; each page cloned at most once)
    let t = Instant::now();
    let mut targets = Vec::with_capacity(ng);
    let guard = GUARD.load(Ordering::Relaxed) == 1;
    let mut dropped: Vec<(u32, u32)> = vec![];
    for (m, adds, nl) in patches {
        targets.push(m);
        if let Some(nl) = nl {
            if guard {
                let cur = g.store.get(m);
                for &x in cur {
                    if !nl.contains(&x) {
                        dropped.push((m, x));
                    }
                }
                for &x in &adds {
                    if x != m && !nl.contains(&x) && !cur.contains(&x) {
                        dropped.push((m, x));
                    }
                }
            }
            set_list(g, m, &nl);
        }
    }
    // After the whole batch is applied: a dropped node left with no incoming link goes back into
    // the list that dropped it (the slack above the prune target holds it).
    if guard {
        let cap = g.params.r;
        for (m, x) in dropped {
            if x == g.entry || g.indeg[x as usize] > 0 {
                continue;
            }
            let cur = g.store.get(m);
            if cur.len() < cap {
                let mut nl = cur.to_vec();
                nl.push(x);
                set_list(g, m, &nl);
                GUARD_STATS[0].fetch_add(1, Ordering::Relaxed);
            } else {
                GUARD_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    st.t_apply_ms += ms(t);
    let rpp = crate::store::records_per_page(g.params.r) as u32;
    let _ = rpp;
    st.pages_touched += distinct(g.store.take_touched());
    st.batches += 1;
    targets
}

pub fn new_acc() -> Acc {
    Acc { cpu_us: AtomicU64::new(0), evals: AtomicU64::new(0) }
}

fn finish(st: &mut Stats, acc: &Acc, wall: Instant, main_cpu0: f64, g: &Vamana<PagedStore>, c0: crate::store::StoreCounters, d: usize) {
    st.wall_ms = ms(wall);
    st.cpu_ms = (thread_cpu_us() - main_cpu0 + acc.cpu_us.load(Ordering::Relaxed) as f64) / 1e3;
    st.worker_cpu_ms = acc.cpu_us.load(Ordering::Relaxed) as f64 / 1e3;
    st.evals += acc.evals.load(Ordering::Relaxed);
    let c1 = g.store.counters();
    st.record_writes = c1.record_writes - c0.record_writes;
    st.pages_cloned = c1.pages_cloned - c0.pages_cloned;
    st.vec_bytes_read = st.evals as f64 * d as f64 * 4.0;
}

/// Sequential reference build (PagedStore), medoid refreshed at powers of two.
pub fn build_seq<V: VectorSource>(vs: &V, n: usize, p: crate::vamana::Params) -> (Vamana<PagedStore>, Stats) {
    let mut g = Vamana::new(PagedStore::new(p.r), p);
    let mut st = Stats::default();
    let (w, c) = (Instant::now(), thread_cpu_us());
    let mut pages = 0u64;
    for i in 0..n {
        g.insert(vs, i as u32);
        pages += distinct(g.store.take_touched());
        let cn = i + 1;
        if cn >= 64 && cn.is_power_of_two() {
            g.entry = medoid(vs, cn, &g.dead);
        }
    }
    g.entry = medoid(vs, n, &g.dead);
    st.pages_touched = pages;
    st.batches = n as u64;
    let acc = new_acc();
    acc.evals.store(g.scratch.dist_evals, Ordering::Relaxed);
    finish(&mut st, &acc, w, c, &g, Default::default(), vs.dim());
    (g, st)
}

/// Batch-parallel build: first `n0` sequential, then batches of clamp(frac*cur, 16, cap).
pub fn build_batch<V: VectorSource + Sync>(vs: &V, n: usize, p: crate::vamana::Params, frac: f64, cap: usize, th: usize) -> (Vamana<PagedStore>, Stats) {
    let n0 = 2048.min(n);
    let mut g = Vamana::new(PagedStore::new(p.r), p);
    let mut st = Stats::default();
    let acc = new_acc();
    let (w, c) = (Instant::now(), thread_cpu_us());
    for i in 0..n0 {
        g.insert(vs, i as u32);
        let cn = i + 1;
        if cn >= 64 && cn.is_power_of_two() {
            g.entry = medoid(vs, cn, &g.dead);
        }
    }
    st.pages_touched += distinct(g.store.take_touched());
    g.entry = medoid(vs, n0, &g.dead);
    acc.evals.fetch_add(g.scratch.dist_evals, Ordering::Relaxed);
    let mut cur = n0;
    while cur < n {
        let bsz = ((cur as f64 * frac) as usize).clamp(16, cap).min(n - cur);
        batch_step(&mut g, vs, cur as u32, (cur + bsz) as u32, th, &acc, &mut st);
        let nx = cur + bsz;
        if cur.ilog2() != nx.ilog2() {
            g.entry = medoid(vs, nx, &g.dead);
        }
        cur = nx;
    }
    g.entry = medoid(vs, n, &g.dead);
    finish(&mut st, &acc, w, c, &g, Default::default(), vs.dim());
    (g, st)
}

/// Merge ids `a..b` into `g` (which should be a snapshot clone: COW is counted) in one grouped pass.
pub fn merge_par<V: VectorSource + Sync>(g: &mut Vamana<PagedStore>, vs: &V, a: u32, b: u32, th: usize) -> (Stats, Vec<u32>) {
    merge_par_seeded(g, vs, a, b, th, None)
}

pub fn merge_par_seeded<V: VectorSource + Sync>(g: &mut Vamana<PagedStore>, vs: &V, a: u32, b: u32, th: usize, seed: Option<&Vamana<PagedStore>>) -> (Stats, Vec<u32>) {
    let mut st = Stats::default();
    let acc = new_acc();
    let c0 = g.store.counters();
    let (w, c) = (Instant::now(), thread_cpu_us());
    let targets = batch_step_seeded(g, vs, a, b, th, &acc, &mut st, seed);
    finish(&mut st, &acc, w, c, g, c0, vs.dim());
    (st, targets)
}

/// Sequential merge reference: same stream strategy on 1 thread inline (identical code path).
pub fn quality<V: VectorSource, Q: VectorSource>(g: &mut Vamana<PagedStore>, vs: &V, qs: &Q) -> (f64, f64, usize, usize) {
    use crate::harness::{mean_recall, reachability};
    g.entry = medoid(vs, g.len(), &g.dead);
    let r100 = mean_recall(g, vs, qs, 10, 100);
    let r20 = mean_recall(g, vs, qs, 10, 20);
    let r = reachability(g, g.entry);
    (r100, r20, r.unreachable, r.indeg0)
}

/// BFS from `s` over nodes not yet seen; marks them.
fn mark_from(g: &Vamana<PagedStore>, seen: &mut [bool], s: u32) {
    if seen[s as usize] {
        return;
    }
    seen[s as usize] = true;
    let mut st = vec![s];
    while let Some(p) = st.pop() {
        for &x in g.neighbors(p) {
            if !seen[x as usize] {
                seen[x as usize] = true;
                st.push(x);
            }
        }
    }
}

/// Reachability repair (#3886 spike, NSG-style): every node not reachable from the entry is searched for
/// with its own vector from the entry, and linked from the nearest reachable node that has room.
/// Returns (unreachable before, linked, failed).
pub fn relink<V: VectorSource>(g: &mut Vamana<PagedStore>, vs: &V, l: usize) -> (usize, usize, usize) {
    let n = g.len();
    let mut seen = vec![false; n];
    let e = g.entry;
    mark_from(g, &mut seen, e);
    let before = seen.iter().filter(|x| !**x).count();
    let (mut linked, mut failed) = (0, 0);
    let mut sc = Scratch::default();
    let mut vis = vec![];
    let cap = g.params.r;
    for u in 0..n as u32 {
        if seen[u as usize] {
            continue;
        }
        let res = g.search_into(vs, vs.get(u), l, &mut sc, &mut vis);
        let mut done = false;
        for &(_, p) in &res {
            if p == u || !seen[p as usize] {
                continue;
            }
            let cur = g.store.get(p);
            if cur.len() < cap {
                let mut nl = cur.to_vec();
                nl.push(u);
                set_list(g, p, &nl);
                done = true;
                break;
            }
        }
        if done {
            linked += 1;
            mark_from(g, &mut seen, u);
        } else {
            failed += 1;
        }
    }
    (before, linked, failed)
}
