//! THROWAWAY quick-loop spike (issue #4030, 4 Dec 2026): spike 8's settings (Vamana, M=32 so R=64,
//! room 10%, L_build 100, alpha 1.1, lazy prune, batched NEON kernel, guard on), with every vector read
//! from the engine's real `AttributeStore` by borrowing plus staged prefetch (spike 7c's variant c),
//! against the contiguous copy spike 8 used, in the same binary. Never committed.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::cargo,
    missing_docs,
    unused,
    unsafe_op_in_unsafe_fn
)]
use super::*;
use lab::{NeighborStore, VectorSource};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use thin_vec::ThinVec;

impl AttributeStore {
    /// Borrowing accessor: the vector of `attr_idx` on entity `key`, tied to the store borrow.
    #[inline]
    fn spike_vec_f32(
        &self,
        key: u64,
        attr_idx: u16,
    ) -> Option<&[f32]> {
        let span = self.data.get(key)?;
        let entries = span.entries();
        let pos = entries.binary_search_by_key(&attr_idx, |a| a.id).ok()?;
        let a = &entries[pos];
        if a.tag != Tag::Heap {
            return None;
        }
        match &span.block.heap[a.heap_index()] {
            Value::VecF32(v) => Some(&v[..]),
            _ => None,
        }
    }

    /// Staged prefetch (spike 7c's variant c): block -> slot -> arena -> heap -> Arc -> ThinVec data, one
    /// stage over the whole batch at a time. Fills `out[i]` with the data pointer of `ids[i]`.
    #[inline]
    fn spike_staged(
        &self,
        ids: &[u32],
        attr_idx: u16,
        d: usize,
        out: &mut [*const f32; 32],
    ) {
        let n = ids.len();
        let mut blk = [std::ptr::null::<Block>(); 32];
        let mut si = [0usize; 32];
        for i in 0..n {
            let (bi, s) = DataBlock::locate(ids[i] as u64);
            si[i] = s;
            blk[i] = self
                .data
                .block(bi)
                .map_or(std::ptr::null(), |b| b as *const Block);
            pf(blk[i] as *const u8);
        }
        for i in 0..n {
            if blk[i].is_null() {
                continue;
            }
            let b = unsafe { &*blk[i] };
            pf(b.slots.as_ptr().wrapping_add(si[i]) as *const u8);
        }
        let mut off = [0usize; 32];
        let mut len = [0usize; 32];
        for i in 0..n {
            if blk[i].is_null() {
                continue;
            }
            let b = unsafe { &*blk[i] };
            match b.slots.get(si[i]) {
                Some(s) if s.cap != 0 => {
                    off[i] = s.offset as usize;
                    len[i] = s.len as usize;
                    pf(b.arena.as_ptr().wrapping_add(off[i]) as *const u8);
                }
                _ => blk[i] = std::ptr::null(),
            }
        }
        let mut hv = [std::ptr::null::<Value>(); 32];
        for i in 0..n {
            if blk[i].is_null() {
                continue;
            }
            let b = unsafe { &*blk[i] };
            let entries = &b.arena[off[i]..off[i] + len[i]];
            if let Ok(pos) = entries.binary_search_by_key(&attr_idx, |a| a.id) {
                if entries[pos].tag == Tag::Heap {
                    hv[i] = &b.heap[entries[pos].heap_index()] as *const Value;
                    pf(hv[i] as *const u8);
                }
            }
        }
        let mut tv = [std::ptr::null::<ThinVec<f32>>(); 32];
        for i in 0..n {
            if hv[i].is_null() {
                continue;
            }
            if let Value::VecF32(a) = unsafe { &*hv[i] } {
                tv[i] = Arc::as_ptr(a);
                pf(tv[i] as *const u8);
            }
        }
        for i in 0..n {
            assert!(!tv[i].is_null(), "no vector for id {}", ids[i]);
            let t = unsafe { &*tv[i] };
            let p = t.as_ptr();
            out[i] = p;
            pf_range((p as *const u8).wrapping_sub(16), d * 4 + 16);
        }
    }
}

#[inline(always)]
fn pf(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{x}]", x = in(reg) p, options(nostack, preserves_flags));
    }
}
#[inline(always)]
fn pf_range(
    p: *const u8,
    bytes: usize,
) {
    let mut o = 0;
    while o < bytes {
        pf(p.wrapping_add(o));
        o += 64;
    }
}

/// Vectors read from the real store: borrow for single reads, staged prefetch for batches.
struct StoreSrc<'s> {
    st: &'s AttributeStore,
    d: usize,
    n: usize,
}
unsafe impl Sync for StoreSrc<'_> {}
impl VectorSource for StoreSrc<'_> {
    #[inline]
    fn get(
        &self,
        slot: u32,
    ) -> &[f32] {
        self.st.spike_vec_f32(slot as u64, 0).expect("vector")
    }
    fn len(&self) -> usize {
        self.n
    }
    fn dim(&self) -> usize {
        self.d
    }
    #[inline]
    fn dist_batch(
        &self,
        q: &[f32],
        ids: &[u32],
        out: &mut Vec<f32>,
    ) -> bool {
        let mut ptrs = [std::ptr::null::<f32>(); 32];
        for chunk in ids.chunks(32) {
            self.st.spike_staged(chunk, 0, self.d, &mut ptrs);
            let d = self.d;
            let v = |k: usize| unsafe { std::slice::from_raw_parts(ptrs[k], d) };
            let mut k = 0;
            while k + 4 <= chunk.len() {
                out.extend_from_slice(&lab::dist::sqeuclid4(q, [v(k), v(k + 1), v(k + 2), v(k + 3)]));
                k += 4;
            }
            while k < chunk.len() {
                out.push(lab::dist::sqeuclid(q, v(k)));
                k += 1;
            }
        }
        true
    }
}

fn rd_f32(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).unwrap();
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn rd_u32(p: &str) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn env(
    k: &str,
    d: usize,
) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

#[test]
#[ignore]
fn spike8_store() {
    let ds = std::env::var("DS").unwrap_or_else(|_| "c128_200000".into());
    let var = std::env::var("VAR").unwrap_or_else(|_| "store".into());
    let pre = format!("/private/tmp/claude-501/s/569783219485/scratchpad/lab-hnsw/data/{ds}_");
    let meta = std::fs::read_to_string(format!("{pre}meta.txt")).unwrap();
    let m: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (n, d, nq) = (m[0], m[1], m[2]);
    let mut base = rd_f32(&format!("{pre}base.bin"));
    let qs = rd_f32(&format!("{pre}query.bin"));
    let tr = rd_u32(&format!("{pre}truth.bin"));

    // spike 8's settings (pool.rs with MODE=2 BATCH=1 ROOM=10 L=100 R=64 ALPHA=1.1), guard on
    lab::dist::BATCH.store(1, Relaxed);
    lab::vamana::PRUNE_MODE.store(env("MODE", 2), Relaxed);
    lab::par::GUARD.store(env("GUARD", 1), Relaxed);
    lab::vamana::NEW_R.store(0, Relaxed);
    let r = env("R", 64);
    let lb = env("L", 100);
    let alpha = std::env::var("ALPHA")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.1);
    let room = env("ROOM", 10);
    let th = env("TH", 1);
    let mut p = lab::Params {
        r,
        l: lb,
        alpha,
        maxc: Some(750),
        force_in_edge: false,
        multi_round_prune: true,
    };
    p.r = (r * (100 + room)).div_ceil(100);
    lab::vamana::PRUNE_R.store(r, Relaxed);

    let head = format!("ds={ds} var={var} alpha={alpha} R={r} L_build={lb} room={room} th={th}");
    if var == "contig" {
        let vs = lab::ContigVectors::from_flat(d, base);
        run(&vs, n, d, nq, &qs, &tr, p, th, &head);
        return;
    }
    // ids 0..n dense, one VecF32 attribute (id 0) per entity, inserted 1,000 at a time, then trimmed
    let t = Instant::now();
    let mut store = AttributeStore::new();
    let mut start = 0;
    while start < n {
        let end = (start + 1000).min(n);
        let ids: Vec<u64> = (start as u64..end as u64).collect();
        let rows: Vec<Value> = (start..end)
            .map(|i| {
                Value::VecF32(Arc::new(
                    base[i * d..(i + 1) * d]
                        .iter()
                        .copied()
                        .collect::<ThinVec<f32>>(),
                ))
            })
            .collect();
        store.insert_attrs_rows(&ids, &[0], &rows).unwrap();
        start = end;
    }
    store.trim();
    for i in [0usize, n / 2, n - 1] {
        assert_eq!(store.spike_vec_f32(i as u64, 0).unwrap(), &base[i * d..(i + 1) * d]);
    }
    println!("store_load_s={:.2}", t.elapsed().as_secs_f64());
    // from here on the store is the only copy of the vectors
    base = Vec::new();
    let vs = StoreSrc { st: &store, d, n };
    run(&vs, n, d, nq, &qs, &tr, p, th, &head);
}

fn run<V: VectorSource + Sync>(
    vs: &V,
    n: usize,
    d: usize,
    nq: usize,
    qs: &[f32],
    tr: &[u32],
    p: lab::Params,
    th: usize,
    head: &str,
) {
    let (g, st) = lab::par::build_batch(vs, n, p, 0.02, 10_000, th);
    let mut sum = 0u64;
    let mut cs: u64 = 0;
    for i in 0..n as u32 {
        let l = g.store.get(i);
        sum += l.len() as u64;
        for &x in l {
            cs = cs.wrapping_mul(1_000_003).wrapping_add(x as u64);
        }
    }
    let rch = lab::harness::reachability(&g, g.entry);
    println!(
        "build {head} wall_s={:.1} cpu_s={:.1} mean_links={:.2} unreachable={} checksum={cs:016x}",
        st.wall_ms / 1e3,
        st.cpu_ms / 1e3,
        sum as f64 / n as f64,
        rch.unreachable
    );
    let mut sc = lab::vamana::Scratch::default();
    for l in [10usize, 20, 30, 40, 60, 80, 100, 150, 200] {
        let (mut rec, mut lat) = (0.0f64, vec![]);
        let e0 = sc.dist_evals;
        for q in 0..nq {
            let qv = &qs[q * d..(q + 1) * d];
            let t = Instant::now();
            let r = g.search(vs, qv, 10, l, &mut sc);
            lat.push(t.elapsed().as_secs_f64() * 1e6);
            let truth = &tr[q * 10..q * 10 + 10];
            rec += r.iter().filter(|x| truth.contains(&x.1)).count() as f64 / 10.0;
        }
        lat.sort_by(|a, b| a.total_cmp(b));
        println!(
            "query {head} L={l} recall={:.4} evals_per_q={:.0} p50_us={:.1} p99_us={:.1}",
            rec / nq as f64,
            (sc.dist_evals - e0) as f64 / nq as f64,
            lat[nq / 2],
            lat[nq * 99 / 100]
        );
    }
}
