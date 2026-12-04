//! Distance. Everything is squared Euclidean; cosine = normalise the vectors first.
use simsimd::SpatialSimilarity;

#[cfg(not(feature = "vskernel"))]
#[inline]
pub fn sqeuclid(a: &[f32], b: &[f32]) -> f32 {
    f32::sqeuclidean(a, b).unwrap() as f32
}

/// Port of VecSim's FP32_L2SqrSIMD16_NEON (spaces/L2/L2_NEON_FP32.h): four float32x4 accumulators,
/// vsub + vmla per 4 floats, 16 floats per iteration, horizontal add at the end. d % 16 == 0 path plus a scalar tail.
#[cfg(feature = "vskernel")]
#[inline]
pub fn sqeuclid(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let d = a.len().min(b.len());
    unsafe {
        let (mut p1, mut p2) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for _ in 0..d / 16 {
            let x = vsubq_f32(vld1q_f32(p1), vld1q_f32(p2));
            s0 = vfmaq_f32(s0, x, x);
            let x = vsubq_f32(vld1q_f32(p1.add(4)), vld1q_f32(p2.add(4)));
            s1 = vfmaq_f32(s1, x, x);
            let x = vsubq_f32(vld1q_f32(p1.add(8)), vld1q_f32(p2.add(8)));
            s2 = vfmaq_f32(s2, x, x);
            let x = vsubq_f32(vld1q_f32(p1.add(12)), vld1q_f32(p2.add(12)));
            s3 = vfmaq_f32(s3, x, x);
            p1 = p1.add(16);
            p2 = p2.add(16);
        }
        let mut r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for i in (d / 16) * 16..d {
            let x = a[i] - b[i];
            r += x * x;
        }
        r
    }
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v {
            *x /= n;
        }
    }
}

/// Batching switch for the spike (0 = one distance at a time, 1 = query x 4 candidates).
pub static BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One query against 4 candidates; the query chunk is loaded once for all four. d % 8 == 0 path plus scalar tail.
#[cfg(feature = "vskernel")]
#[inline]
pub fn sqeuclid4(q: &[f32], c: [&[f32]; 4]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let d = q.len();
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut s = [[z; 2]; 4];
        let qp = q.as_ptr();
        let cp = c.map(|x| x.as_ptr());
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

#[cfg(not(feature = "vskernel"))]
pub fn sqeuclid4(q: &[f32], c: [&[f32]; 4]) -> [f32; 4] {
    c.map(|x| sqeuclid(q, x))
}

/// Distances from `q` to every id in `ids`, into `out`, 4 at a time when BATCH is on.
#[inline]
pub fn dist_many<V: crate::source::VectorSource>(vs: &V, q: &[f32], ids: &[u32], out: &mut Vec<f32>) {
    out.clear();
    if vs.dist_batch(q, ids, out) {
        return;
    }
    if BATCH.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        out.extend(ids.iter().map(|&x| sqeuclid(q, vs.get(x))));
        return;
    }
    let mut ch = ids.chunks_exact(4);
    for g in &mut ch {
        out.extend_from_slice(&sqeuclid4(q, [vs.get(g[0]), vs.get(g[1]), vs.get(g[2]), vs.get(g[3])]));
    }
    out.extend(ch.remainder().iter().map(|&x| sqeuclid(q, vs.get(x))));
}
