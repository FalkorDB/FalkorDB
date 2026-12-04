//! Multi-graph read path: search main + pending frozen graphs, global dead bitmap, exact merge.
use crate::dist::sqeuclid;
use crate::source::{ContigVectors, VectorSource};
use crate::store::{NeighborStore, PagedStore};
use crate::vamana::Vamana;
use roaring::RoaringBitmap;

pub struct Seg {
    pub g: Vamana<PagedStore>,
    pub vs: ContigVectors,
    /// global entity id of local slot 0
    pub gid0: u32,
}

#[derive(Default)]
pub struct QS {
    stamp: Vec<u32>,
    epoch: u32,
    pub evals: u64,
}

/// How the per-neighbour dead check is done.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeadMode {
    /// no check at all (lower bound on cost)
    Off,
    /// roaring `contains` on the global bitmap for every neighbour the beam visits
    Roaring,
    /// flat bitset (Vec<u64>) lookup for every neighbour
    Flat,
}

pub struct Dead {
    pub rb: RoaringBitmap,
    pub flat: Vec<u64>,
}

impl Dead {
    pub fn from_ids(ids: &[u32], n: usize) -> Self {
        let mut rb = RoaringBitmap::new();
        let mut flat = vec![0u64; n / 64 + 2];
        for &i in ids {
            rb.insert(i);
            flat[i as usize / 64] |= 1 << (i % 64);
        }
        Self { rb, flat }
    }
}

/// Beam search of one segment. Dead nodes keep routing (stay in the beam) but are not returned.
pub fn search_seg(seg: &Seg, q: &[f32], l: usize, dead: &Dead, mode: DeadMode, sc: &mut QS, out: &mut Vec<(f32, u32)>) {
    let n = seg.vs.len();
    if n == 0 {
        return;
    }
    if sc.stamp.len() < n {
        sc.stamp.resize(n + 1024, 0);
    }
    sc.epoch += 1;
    let ep = sc.epoch;
    let isdead = |local: u32| -> bool {
        let gid = seg.gid0 + local;
        match mode {
            DeadMode::Off => false,
            DeadMode::Roaring => dead.rb.contains(gid),
            DeadMode::Flat => dead.flat[gid as usize / 64] >> (gid % 64) & 1 == 1,
        }
    };
    // (dist, local id, expanded, dead)
    let mut cand: Vec<(f32, u32, bool, bool)> = Vec::with_capacity(l + 1);
    sc.evals += 1;
    let e = seg.g.entry;
    cand.push((sqeuclid(q, seg.vs.get(e)), e, false, isdead(e)));
    sc.stamp[e as usize] = ep;
    let mut hint = 0usize;
    loop {
        while hint < cand.len() && cand[hint].2 {
            hint += 1;
        }
        if hint >= cand.len() {
            break;
        }
        cand[hint].2 = true;
        let p = cand[hint].1;
        for &nn in seg.g.store.get(p) {
            if sc.stamp[nn as usize] == ep {
                continue;
            }
            sc.stamp[nn as usize] = ep;
            sc.evals += 1;
            let dn = sqeuclid(q, seg.vs.get(nn));
            if cand.len() >= l && dn >= cand[cand.len() - 1].0 {
                continue;
            }
            let dd = isdead(nn);
            let at = cand.partition_point(|x| x.0 < dn);
            cand.insert(at, (dn, nn, false, dd));
            if cand.len() > l {
                cand.pop();
            }
            if at < hint {
                hint = at;
            }
        }
    }
    out.extend(cand.iter().filter(|c| !c.3).map(|c| (c.0, seg.gid0 + c.1)));
}

/// Top-k over a list of segments: per-segment beam `l`, per-seg top-k kept, merged by exact distance.
pub fn search_all(segs: &[&Seg], q: &[f32], k: usize, l: usize, dead: &Dead, mode: DeadMode, sc: &mut QS) -> Vec<(f32, u32)> {
    search_all2(segs, q, k, l, l, dead, mode, sc)
}

/// Same, with a separate beam width `l0` for segs[0] (main).
#[allow(clippy::too_many_arguments)]
pub fn search_all2(segs: &[&Seg], q: &[f32], k: usize, l0: usize, l: usize, dead: &Dead, mode: DeadMode, sc: &mut QS) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> = Vec::with_capacity(segs.len() * k);
    let mut tmp = Vec::with_capacity(l + 1);
    for (i, s) in segs.iter().enumerate() {
        tmp.clear();
        search_seg(s, q, if i == 0 { l0 } else { l }, dead, mode, sc, &mut tmp);
        tmp.truncate(k);
        all.extend_from_slice(&tmp);
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all
}

/// Exact top-k of block `[lo, hi)` of `all` (global ids), skipping dead.
pub fn brute_block(all: &ContigVectors, lo: u32, hi: u32, dead: &Dead, q: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut v: Vec<(f32, u32)> = (lo..hi).filter(|&i| dead.flat[i as usize / 64] >> (i % 64) & 1 == 0).map(|i| (sqeuclid(q, all.get(i)), i)).collect();
    if v.len() > k {
        v.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v.truncate(k);
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v
}

pub fn recall10(truth: &[(f32, u32)], got: &[(f32, u32)]) -> f64 {
    let t: std::collections::HashSet<u32> = truth.iter().map(|x| x.1).collect();
    got.iter().filter(|x| t.contains(&x.1)).count() as f64 / t.len().max(1) as f64
}

/// Run `f(i)` for i in 0..n on `th` threads, results in order.
pub fn par_for<T: Send, F: Fn(usize) -> T + Sync>(n: usize, th: usize, f: F) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..th.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut o = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        o.push((i, f(i)));
                    }
                    o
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
