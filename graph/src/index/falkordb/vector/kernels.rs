//! The search's distance kernels (#4030, Design: "Distance kernels, on ARM and x86"). They order
//! the search's candidates, and nothing else: a KNN's score is always `vec_distance::distance`.
//!
//! Two kernels give the same search distance: [`simsimd_distance`], one candidate per call, with
//! `simsimd`'s run-time choice of NEON, SVE, AVX2 or AVX-512; and ours, [`Kernel`], which scores
//! one query against 4 candidates, loading each part of the query once for all four. Ours is
//! built for NEON, AVX2 with FMA and AVX-512F, with a portable fallback, and the level is chosen
//! once per process at run time ([`Kernel::new`]). The search distance, smaller is closer:
//! - euclidean: the squared L2 distance, with no square root;
//! - cosine: 1 − q·c / (|q| |c|), clipped at 0. It is 0 when both vectors are zero, and otherwise
//!   1 when q·c is 0, as `simsimd`'s cosine, or when one vector's norm underflows to 0;
//! - ip: the negated dot product.
//!
//! Sums that overflow f32 give inf or NaN for euclidean and ip, which the search orders; cosine
//! then gives 0, as `simsimd`'s does.
//!
//! **Constraint 18.** A [`Kernel`]'s value for (q, c) is the same on every call and every thread,
//! and the same in each lane of a 4-candidate call ([`Kernel::many`]) as from [`Kernel::one`]: a
//! lane is its own computation, the same operations in the same order whatever the other lanes
//! hold. `simsimd` adds in another order, so the two agree within the tests' tolerance, not bit
//! for bit: one search uses one of them, never both.

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;
#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;
use std::sync::OnceLock;

use simsimd::SpatialSimilarity;

/// What a kernel measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Euclidean,
    Cosine,
    Ip,
}

/// The CPU features the levels need. [`CpuFeatures::detect`] reports only the running
/// architecture's own, so a level of another architecture never runs.
#[derive(Clone, Copy, Debug, Default)]
#[allow(clippy::struct_excessive_bools, reason = "one flag per CPU feature")]
pub struct CpuFeatures {
    pub neon: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
}

impl CpuFeatures {
    /// This CPU's features, detected once.
    #[must_use]
    pub fn detect() -> Self {
        static FEATURES: OnceLock<CpuFeatures> = OnceLock::new();
        *FEATURES.get_or_init(|| Self {
            #[cfg(target_arch = "aarch64")]
            neon: is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "x86_64")]
            avx2: is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            fma: is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            avx512f: is_x86_feature_detected!("avx512f"),
            ..Self::default()
        })
    }
}

/// The instructions a [`Kernel`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Portable code, for any CPU.
    Scalar,
    /// Arm's Advanced SIMD: 4 floats a register.
    Neon,
    /// x86's AVX2 with FMA: 8 floats a register.
    Avx2,
    /// x86's AVX-512F: 16 floats a register.
    Avx512,
}

impl Level {
    /// Every level, fastest first.
    pub const ALL: [Self; 4] = [Self::Avx512, Self::Avx2, Self::Neon, Self::Scalar];

    /// Whether a CPU with `features` runs this level.
    #[must_use]
    pub const fn runs_on(
        self,
        features: CpuFeatures,
    ) -> bool {
        match self {
            Self::Scalar => true,
            Self::Neon => features.neon,
            Self::Avx2 => features.avx2 && features.fma,
            Self::Avx512 => features.avx512f,
        }
    }

    /// The fastest level a CPU with `features` runs: AVX-512F, else AVX2 with FMA, else NEON,
    /// else the scalar fallback.
    #[must_use]
    pub const fn best(features: CpuFeatures) -> Self {
        let mut i = 0;
        while !Self::ALL[i].runs_on(features) {
            i += 1;
        }
        Self::ALL[i]
    }
}

/// Our kernel: one [`Metric`] at one [`Level`].
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    metric: Metric,
    level: Level,
}

impl Kernel {
    /// The kernel for `metric` at this CPU's fastest level: the same level in every thread.
    #[must_use]
    pub fn new(metric: Metric) -> Self {
        Self {
            metric,
            level: Level::best(CpuFeatures::detect()),
        }
    }

    /// The kernel for `metric` at `level`, or `None` when this CPU does not run `level`. Tests
    /// only: everything else runs the one level `new` picks.
    #[cfg(test)]
    #[must_use]
    pub fn at(
        metric: Metric,
        level: Level,
    ) -> Option<Self> {
        level
            .runs_on(CpuFeatures::detect())
            .then_some(Self { metric, level })
    }

    #[must_use]
    pub const fn level(self) -> Level {
        self.level
    }

    /// The search distance from `q` to `c`.
    ///
    /// # Panics
    /// If `c` is not as long as `q`.
    #[must_use]
    pub fn one(
        self,
        q: &[f32],
        c: &[f32],
    ) -> f32 {
        let [distance] = self.score(q, [c]);
        distance
    }

    /// The search distance from `q` to each candidate, into `out`: 4 at a time, then the last
    /// up to 3 one at a time. `out[i]` is `one(q, candidates[i])`, bit for bit.
    ///
    /// # Panics
    /// If `out` is not as long as `candidates`, or a candidate is not as long as `q`.
    pub fn many(
        self,
        q: &[f32],
        candidates: &[&[f32]],
        out: &mut [f32],
    ) {
        assert_eq!(candidates.len(), out.len(), "one output per candidate");
        let (groups, rest) = candidates.as_chunks::<4>();
        let (group_outs, rest_outs) = out.as_chunks_mut::<4>();
        for (o, group) in group_outs.iter_mut().zip(groups) {
            *o = self.score(q, *group);
        }
        for (o, c) in rest_outs.iter_mut().zip(rest) {
            *o = self.one(q, c);
        }
    }

    /// The search distances from `q` to N candidates: lane k is `one(q, c[k])`, bit for bit.
    fn score<const N: usize>(
        self,
        q: &[f32],
        c: [&[f32]; N],
    ) -> [f32; N] {
        for x in c {
            assert_eq!(x.len(), q.len(), "a candidate's length is not the query's");
        }
        // SAFETY, each SIMD arm: a `Kernel` holds only a level this CPU runs (`new`, and `at` in
        // tests), and
        // every candidate is as long as `q` (asserted above).
        match self.level {
            Level::Scalar => scalar::distances(self.metric, q, c),
            #[cfg(target_arch = "aarch64")]
            Level::Neon => unsafe { neon::distances(self.metric, q, c) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { avx2::distances(self.metric, q, c) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { avx512::distances(self.metric, q, c) },
            #[cfg(not(target_arch = "aarch64"))]
            Level::Neon => unreachable!("only an aarch64 CPU reports NEON"),
            #[cfg(not(target_arch = "x86_64"))]
            Level::Avx2 | Level::Avx512 => unreachable!("only an x86_64 CPU reports AVX"),
        }
    }
}

/// `simsimd`'s search distance from `q` to `c`, one candidate per call.
///
/// # Panics
/// If `c` is not as long as `q`.
#[must_use]
pub fn simsimd_distance(
    metric: Metric,
    q: &[f32],
    c: &[f32],
) -> f32 {
    let distance = match metric {
        Metric::Euclidean => f32::sqeuclidean(q, c),
        Metric::Cosine => f32::cosine(q, c),
        Metric::Ip => f32::dot(q, c).map(|dot| -dot),
    };
    distance.expect("a candidate's length is not the query's") as f32
}

/// The cosine search distance from the sums q·c, q·q and c·c, with `simsimd`'s conventions, and
/// a norm that underflows to 0 taken as a zero vector.
fn cosine(
    qc: f32,
    qq: f32,
    cc: f32,
) -> f32 {
    if qq == 0.0 && cc == 0.0 {
        return 0.0;
    }
    if qc == 0.0 || qq == 0.0 || cc == 0.0 {
        return 1.0;
    }
    let distance = 1.0 - f64::from(qc) / (f64::from(qq) * f64::from(cc)).sqrt();
    if distance > 0.0 { distance as f32 } else { 0.0 }
}

/// The fallback: each candidate on its own, in 8 running sums.
mod scalar {
    use super::{Metric, cosine};

    const LANES: usize = 8;

    pub(super) fn distances<const N: usize>(
        metric: Metric,
        q: &[f32],
        c: [&[f32]; N],
    ) -> [f32; N] {
        c.map(|c| match metric {
            Metric::Euclidean => sum(q, c, |a, b| (a - b) * (a - b)),
            Metric::Ip => -sum(q, c, |a, b| a * b),
            Metric::Cosine => cosine(
                sum(q, c, |a, b| a * b),
                sum(q, q, |a, _| a * a),
                sum(c, c, |b, _| b * b),
            ),
        })
    }

    /// Σ term(q[i], c[i]): `LANES` running sums, added in order, then the remainder.
    fn sum(
        q: &[f32],
        c: &[f32],
        term: impl Fn(f32, f32) -> f32,
    ) -> f32 {
        let mut sums = [0.0f32; LANES];
        let (q_chunks, q_rest) = q.as_chunks::<LANES>();
        let (c_chunks, c_rest) = c.as_chunks::<LANES>();
        for (qs, cs) in q_chunks.iter().zip(c_chunks) {
            for ((s, &a), &b) in sums.iter_mut().zip(qs).zip(cs) {
                *s += term(a, b);
            }
        }
        let mut total = sums.iter().sum::<f32>();
        for (&a, &b) in q_rest.iter().zip(c_rest) {
            total += term(a, b);
        }
        total
    }
}

/// The SIMD levels' one body, over the names each level's module gives its intrinsics: `load`,
/// `add`, `sub`, `fma(a, b, acc)` = a·b + acc, and `sum` of a register's floats. `$w` is a
/// register's floats. Each candidate has its own running sums, so a lane's arithmetic depends
/// neither on the other lanes nor on N.
macro_rules! simd_level {
    ($feature:literal, $w:literal, $zero:expr) => {
        /// The search distances from `q` to each candidate.
        ///
        /// # Safety
        /// The CPU runs this level, and every candidate is as long as `q`.
        #[target_feature(enable = $feature)]
        pub(super) unsafe fn distances<const N: usize>(
            metric: Metric,
            q: &[f32],
            c: [&[f32]; N],
        ) -> [f32; N] {
            // SAFETY: the caller's.
            unsafe {
                match metric {
                    Metric::Euclidean => pair::<N, true>(q, c),
                    Metric::Ip => pair::<N, false>(q, c).map(|dot| -dot),
                    Metric::Cosine => cos::<N>(q, c),
                }
            }
        }

        /// Σ (q − c)² when `L2`, else Σ q·c, for each candidate: two registers of running sums
        /// a candidate, then the last floats one by one.
        ///
        /// # Safety
        /// As [`distances`].
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn pair<const N: usize, const L2: bool>(
            q: &[f32],
            c: [&[f32]; N],
        ) -> [f32; N] {
            let (qp, cp) = (q.as_ptr(), c.map(<[f32]>::as_ptr));
            let mut sums = [[$zero; 2]; N];
            let mut i = 0;
            // SAFETY: each load reads `$w` floats from `i`, where `i + $w <= q.len()`, of `q` or
            // of a candidate, each as long as `q`.
            unsafe {
                while i + 2 * $w <= q.len() {
                    let (q0, q1) = (load(qp.add(i)), load(qp.add(i + $w)));
                    for (s, p) in sums.iter_mut().zip(cp) {
                        let (c0, c1) = (load(p.add(i)), load(p.add(i + $w)));
                        if L2 {
                            let (x0, x1) = (sub(q0, c0), sub(q1, c1));
                            s[0] = fma(x0, x0, s[0]);
                            s[1] = fma(x1, x1, s[1]);
                        } else {
                            s[0] = fma(q0, c0, s[0]);
                            s[1] = fma(q1, c1, s[1]);
                        }
                    }
                    i += 2 * $w;
                }
            }
            let mut out = [0.0; N];
            for ((o, s), c) in out.iter_mut().zip(sums).zip(c) {
                *o = sum(add(s[0], s[1]));
                for (&a, &b) in q[i..].iter().zip(&c[i..]) {
                    *o = if L2 {
                        (a - b).mul_add(a - b, *o)
                    } else {
                        a.mul_add(b, *o)
                    };
                }
            }
            out
        }

        /// The cosine search distance to each candidate: one register each of q·c and c·c a
        /// candidate, and of q·q, then the last floats one by one.
        ///
        /// # Safety
        /// As [`distances`].
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn cos<const N: usize>(
            q: &[f32],
            c: [&[f32]; N],
        ) -> [f32; N] {
            let (qp, cp) = (q.as_ptr(), c.map(<[f32]>::as_ptr));
            let (mut qq, mut qc, mut cc) = ($zero, [$zero; N], [$zero; N]);
            let mut i = 0;
            // SAFETY: as in `pair`.
            unsafe {
                while i + $w <= q.len() {
                    let q0 = load(qp.add(i));
                    qq = fma(q0, q0, qq);
                    for ((dot, norm), p) in qc.iter_mut().zip(&mut cc).zip(cp) {
                        let c0 = load(p.add(i));
                        *dot = fma(q0, c0, *dot);
                        *norm = fma(c0, c0, *norm);
                    }
                    i += $w;
                }
            }
            let q_norm = q[i..].iter().fold(sum(qq), |n, &a| a.mul_add(a, n));
            let mut out = [0.0; N];
            for (((o, dot), norm), c) in out.iter_mut().zip(qc).zip(cc).zip(c) {
                let (mut dot, mut norm) = (sum(dot), sum(norm));
                for (&a, &b) in q[i..].iter().zip(&c[i..]) {
                    dot = a.mul_add(b, dot);
                    norm = b.mul_add(b, norm);
                }
                *o = cosine(dot, q_norm, norm);
            }
            out
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        float32x4_t, vaddq_f32 as add, vaddvq_f32 as sum, vdupq_n_f32, vfmaq_f32,
        vld1q_f32 as load, vsubq_f32 as sub,
    };

    use super::{Metric, cosine};

    /// a·b + acc, in x86's argument order.
    #[target_feature(enable = "neon")]
    #[inline]
    fn fma(
        a: float32x4_t,
        b: float32x4_t,
        acc: float32x4_t,
    ) -> float32x4_t {
        vfmaq_f32(acc, a, b)
    }

    simd_level!("neon", 4, vdupq_n_f32(0.0));
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps,
        _mm256_add_ps as add, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_fmadd_ps as fma, _mm256_loadu_ps as load, _mm256_setzero_ps, _mm256_sub_ps as sub,
    };

    use super::{Metric, cosine};

    /// The sum of a register's 8 floats, in a fixed order.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn sum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }

    simd_level!("avx2,fma", 8, _mm256_setzero_ps());
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::{
        _mm512_add_ps as add, _mm512_fmadd_ps as fma, _mm512_loadu_ps as load,
        _mm512_reduce_add_ps as sum, _mm512_setzero_ps, _mm512_sub_ps as sub,
    };

    use super::{Metric, cosine};

    simd_level!("avx512f", 16, _mm512_setzero_ps());
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;
    use std::hint::black_box;
    use std::time::{Duration, Instant};
    use std::{array, thread};

    use rand::rngs::SmallRng;
    use rand::seq::SliceRandom;
    use rand::{RngExt, SeedableRng};
    use simsimd::capabilities;

    use super::*;
    use crate::index::falkordb::vector::prefetch;

    const METRICS: [Metric; 3] = [Metric::Euclidean, Metric::Cosine, Metric::Ip];

    /// Every step of every level: around each register width (4, 8, 16) and its double, and the
    /// two dimensions the targets name.
    const DIMS: [usize; 20] = [
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 128, 129, 157, 768,
    ];

    /// `d` floats, uniform in [−scale, scale).
    fn vector(
        rng: &mut SmallRng,
        d: usize,
        scale: f32,
    ) -> Vec<f32> {
        (0..d).map(|_| rng.random_range(-scale..scale)).collect()
    }

    /// Every kernel this CPU runs: the scalar fallback always, and each SIMD level it has.
    fn kernels(metric: Metric) -> Vec<Kernel> {
        Level::ALL
            .into_iter()
            .filter_map(|level| Kernel::at(metric, level))
            .collect()
    }

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    /// The search distance in f64 from the exact f32 inputs, and the most an f32 kernel may
    /// differ from it.
    ///
    /// With u = 2⁻²⁴, a sum of d terms in f32, in any order, is within (d − 1)·u·Σ|term| of the
    /// exact sum (to first order), and each term adds at most 3u of its own: u from the
    /// subtraction, doubled by squaring, and u from an unfused product. That is (d + 2)·u·Σ|term|
    /// for euclidean and ip; the bound allows (d + 4), the 2u more for second-order terms and for
    /// `simsimd`'s rounding of its result from f64 to f32. For cosine, Σ|q·c| ≤ |q||c|, so q·c,
    /// q·q and c·c are each off by at most (d + 4)·u relative to |q||c|, |q|² and |c|², which
    /// moves the cosine by at most 2(d + 4)·u; rounding the result to f32 adds 2u: (2d + 10)·u,
    /// absolute.
    fn reference(
        metric: Metric,
        q: &[f32],
        c: &[f32],
    ) -> (f64, f64) {
        let u = f64::from(f32::EPSILON) / 2.0;
        let d = q.len() as f64;
        let pairs = || q.iter().zip(c).map(|(&a, &b)| (f64::from(a), f64::from(b)));
        match metric {
            Metric::Euclidean => {
                let sum: f64 = pairs().map(|(a, b)| (a - b) * (a - b)).sum();
                (sum, (d + 4.0) * u * sum)
            }
            Metric::Ip => {
                let dot: f64 = pairs().map(|(a, b)| a * b).sum();
                let magnitude: f64 = pairs().map(|(a, b)| (a * b).abs()).sum();
                (-dot, (d + 4.0) * u * magnitude)
            }
            Metric::Cosine => {
                let (qc, qq, cc) = pairs().fold((0.0, 0.0, 0.0), |(qc, qq, cc), (a, b)| {
                    (a.mul_add(b, qc), a.mul_add(a, qq), b.mul_add(b, cc))
                });
                let distance = if qq == 0.0 && cc == 0.0 {
                    0.0
                } else if qc == 0.0 {
                    1.0
                } else {
                    (1.0 - qc / (qq * cc).sqrt()).max(0.0)
                };
                (distance, (d + 5.0) * 2.0 * u)
            }
        }
    }

    /// What `simsimd`'s cosine may add to the reference's tolerance, since it approximates its
    /// square roots. On AVX2, a 12-bit estimate refined once in f64 is within 1.5·(1.5·2⁻¹²)² < 4u
    /// per factor, so 8u for two, which also covers NEON's and AVX-512's tighter estimates. On an
    /// x86 CPU with neither AVX2 nor AVX-512 it is a bit trick refined once, within about 6.5e-4
    /// per factor, so 2e-3 (#4333). Ours computes its square root exactly.
    fn simsimd_slack(metric: Metric) -> f64 {
        let serial = cfg!(target_arch = "x86_64")
            && !capabilities::uses_haswell()
            && !capabilities::uses_skylake();
        match metric {
            Metric::Cosine if serial => 2e-3,
            Metric::Cosine => 8.0 * f64::from(f32::EPSILON) / 2.0,
            Metric::Euclidean | Metric::Ip => 0.0,
        }
    }

    /// Each kernel, ours at every level this CPU runs and `simsimd`'s, is within the reference's
    /// tolerance, for every metric, at dimensions that reach every step and at three scales.
    #[test]
    fn every_kernel_matches_the_reference() {
        let mut rng = SmallRng::seed_from_u64(1);
        for metric in METRICS {
            for d in DIMS {
                for scale in [1e-3, 1.0, 1e3] {
                    let q = vector(&mut rng, d, scale);
                    let pool: Vec<Vec<f32>> = (0..4).map(|_| vector(&mut rng, d, scale)).collect();
                    let four = [&pool[0][..], &pool[1][..], &pool[2][..], &pool[3][..]];
                    for (lane, c) in four.iter().enumerate() {
                        let (want, tolerance) = reference(metric, &q, c);
                        let check = |name: &str, got: f32, slack: f64| {
                            let tolerance = tolerance + slack;
                            assert!(
                                (f64::from(got) - want).abs() <= tolerance,
                                "{name} {metric:?} d {d} scale {scale}: {got} vs {want}±{tolerance}"
                            );
                        };
                        let simsimd = simsimd_distance(metric, &q, c);
                        check("simsimd", simsimd, simsimd_slack(metric));
                        for kernel in kernels(metric) {
                            check(&format!("{:?} one", kernel.level()), kernel.one(&q, c), 0.0);
                            let got = kernel.score(&q, four)[lane];
                            check(&format!("{:?} four", kernel.level()), got, 0.0);
                        }
                    }
                }
            }
        }
    }

    /// Cosine's edge cases follow `simsimd`'s: 0 for two zero vectors, and 1 for one zero vector
    /// or orthogonal vectors, so a zero vector ranks as orthogonal to every query, also beside
    /// other lanes. In ours a vector against itself is exactly 0, where `simsimd`'s approximate
    /// square root leaves a residue within its tolerance, and a norm that underflows to 0 counts
    /// as a zero vector.
    #[test]
    fn cosine_edge_cases_follow_simsimd() {
        let zero = [0.0f32; 21];
        let v: Vec<f32> = (1..=21).map(|x| x as f32).collect();
        let w: Vec<f32> = (1..=21).map(|x| if x == 1 { 1.0 } else { 0.0 }).collect();
        let w_orthogonal: Vec<f32> = (1..=21).map(|x| if x == 2 { 1.0 } else { 0.0 }).collect();
        let tiny = [1e-23f32; 21];
        let cases: [(&[f32], &[f32], f32); 4] = [
            (&zero, &zero, 0.0),
            (&zero, &v, 1.0),
            (&v, &zero, 1.0),
            (&w, &w_orthogonal, 1.0),
        ];
        for (q, c, want) in cases {
            assert_eq!(simsimd_distance(Metric::Cosine, q, c), want);
            for kernel in kernels(Metric::Cosine) {
                assert_eq!(kernel.score(q, [c, &v, c, &w])[2], want, "{kernel:?}");
            }
        }
        for kernel in kernels(Metric::Cosine) {
            // A vector against itself, and one whose norm underflows (1e-46 is below f32's least).
            assert_eq!(kernel.one(&v, &v), 0.0, "{kernel:?}");
            assert_eq!(kernel.one(&tiny, &v), 1.0, "{kernel:?}");
        }
        let (_, tolerance) = reference(Metric::Cosine, &v, &v);
        let simsimd = f64::from(simsimd_distance(Metric::Cosine, &v, &v));
        assert!(simsimd <= tolerance + simsimd_slack(Metric::Cosine));
    }

    /// Constraint 18: each lane of a 4-candidate call and each entry of `many` is `one`'s value,
    /// bit for bit, whatever the other candidates are and wherever the candidate sits.
    #[test]
    fn a_candidate_scores_the_same_in_any_lane_and_batch() {
        let mut rng = SmallRng::seed_from_u64(18);
        for metric in METRICS {
            for d in DIMS {
                let q = vector(&mut rng, d, 1.0);
                let pool: Vec<Vec<f32>> = (0..9).map(|_| vector(&mut rng, d, 1.0)).collect();
                for kernel in kernels(metric) {
                    let level = kernel.level();
                    let alone: Vec<u32> =
                        pool.iter().map(|c| kernel.one(&q, c).to_bits()).collect();
                    for (x, c) in pool.iter().enumerate() {
                        for lane in 0..4 {
                            let mut four: [&[f32]; 4] =
                                array::from_fn(|k| pool[(x + 1 + k) % pool.len()].as_slice());
                            four[lane] = c;
                            let got = kernel.score(&q, four)[lane].to_bits();
                            assert_eq!(got, alone[x], "{level:?} {metric:?} d {d} lane {lane}");
                        }
                    }
                    for n in 0..=pool.len() {
                        let candidates: Vec<&[f32]> = pool[..n].iter().map(Vec::as_slice).collect();
                        let mut out = vec![f32::NAN; n];
                        kernel.many(&q, &candidates, &mut out);
                        assert_eq!(bits(&out), alone[..n], "{level:?} {metric:?} d {d} n {n}");
                    }
                }
            }
        }
    }

    /// Constraint 18: the same inputs give the same distances on every call and every thread, and
    /// every thread gets the same level.
    #[test]
    fn the_same_inputs_score_the_same_on_every_call_and_thread() {
        let mut rng = SmallRng::seed_from_u64(7);
        let q = vector(&mut rng, 157, 1.0);
        let pool: Vec<Vec<f32>> = (0..64).map(|_| vector(&mut rng, 157, 1.0)).collect();
        let candidates: Vec<&[f32]> = pool.iter().map(Vec::as_slice).collect();
        for metric in METRICS {
            let level = Kernel::new(metric).level();
            for kernel in kernels(metric) {
                let mut want = vec![0.0; candidates.len()];
                kernel.many(&q, &candidates, &mut want);
                let want = bits(&want);
                thread::scope(|s| {
                    for _ in 0..8 {
                        s.spawn(|| {
                            assert_eq!(Kernel::new(metric).level(), level);
                            let mut out = vec![0.0; candidates.len()];
                            for _ in 0..50 {
                                kernel.many(&q, &candidates, &mut out);
                                assert_eq!(bits(&out), want, "{kernel:?}");
                            }
                        });
                    }
                });
            }
        }
    }

    /// A CPU without AVX-512 takes AVX2, one without AVX2 and FMA takes the scalar fallback, this
    /// CPU takes its fastest, and detection reports only this architecture's features.
    #[test]
    fn a_cpu_without_a_level_falls_back() {
        // (neon, avx2, fma, avx512f), and the level it gets.
        let cases = [
            ((false, true, true, true), Level::Avx512),
            ((false, true, true, false), Level::Avx2),
            ((false, true, false, false), Level::Scalar),
            ((true, false, false, false), Level::Neon),
            ((false, false, false, false), Level::Scalar),
        ];
        for ((neon, avx2, fma, avx512f), level) in cases {
            let features = CpuFeatures {
                neon,
                avx2,
                fma,
                avx512f,
            };
            assert_eq!(Level::best(features), level, "{features:?}");
        }

        let here = CpuFeatures::detect();
        assert_eq!(Kernel::new(Metric::Ip).level(), Level::best(here));
        #[cfg(target_arch = "aarch64")]
        assert!(here.neon && !(here.avx2 || here.fma || here.avx512f));
        #[cfg(target_arch = "x86_64")]
        assert!(!here.neon);
    }

    #[test]
    #[should_panic(expected = "a candidate's length is not the query's")]
    fn a_candidate_of_another_dimension_panics() {
        let _ = Kernel::new(Metric::Euclidean).one(&[1.0; 8], &[1.0; 7]);
    }

    #[test]
    #[should_panic(expected = "one output per candidate")]
    fn many_needs_one_output_per_candidate() {
        let c = [1.0f32; 8];
        Kernel::new(Metric::Euclidean).many(&c, &[&c, &c], &mut [0.0]);
    }

    /// Start loading the 4 candidates of `order` from `i`, as the search will before scoring them.
    fn hint(
        order: &[&[f32]],
        i: usize,
    ) {
        for c in order.iter().skip(i).take(4) {
            prefetch::range(c.as_ptr().cast(), size_of_val(*c));
        }
    }

    /// A call that scores every candidate into a buffer.
    type Score<'a> = Box<dyn FnMut(&mut [f32]) + 'a>;

    /// A scorer in the microbenchmark, and its name.
    type Run<'a> = (String, Score<'a>);

    /// Millions of distances per second for each run, which scores `n` candidates a call, over 7
    /// rounds: the median, the slowest round and the fastest. A round times every run once, in
    /// turn, so that a change in the machine's load reaches all runs alike, and each over enough
    /// calls to take 50 ms.
    fn rates(
        n: usize,
        runs: &mut [Run],
    ) -> Vec<[f64; 3]> {
        let mut out = vec![0.0; n];
        let mut time = |run: &mut Score, calls: u32| {
            let start = Instant::now();
            for _ in 0..calls {
                run(&mut out);
                black_box(&out);
            }
            start.elapsed()
        };
        let calls: Vec<u32> = runs
            .iter_mut()
            .map(|(_, run)| {
                let mut calls = 1;
                while time(run, calls) < Duration::from_millis(50) {
                    calls *= 2;
                }
                calls
            })
            .collect();
        let mut rates = vec![Vec::new(); runs.len()];
        for _ in 0..7 {
            for (((_, run), calls), rates) in runs.iter_mut().zip(&calls).zip(&mut rates) {
                let seconds = time(run, *calls).as_secs_f64();
                rates.push(f64::from(*calls) * n as f64 / seconds / 1e6);
            }
        }
        rates
            .into_iter()
            .map(|mut rates| {
                rates.sort_by(f64::total_cmp);
                [rates[3], rates[0], rates[6]]
            })
            .collect()
    }

    /// Targets 2 and 3's microbenchmark: millions of distances per second at d128 and d768, for
    /// `simsimd` one candidate at a time and for our kernel at each level, one at a time and 4 at
    /// a time; each as the median of 7 rounds, with the slowest and fastest round. "hot"
    /// candidates fit in L2 (256 KiB); "cold" ones (128 MiB) are read in a shuffled order, from
    /// memory. `four/simsimd` includes `simsimd`'s per-call cost; `four/one` is what scoring 4 at
    /// once adds at the same level; "hinted" runs prefetch the next 4 candidates first. Run it in
    /// release:
    ///
    /// `cargo test -p graph --release -- --ignored kernel_throughput --nocapture`
    #[test]
    #[ignore = "a microbenchmark: run it in release, with --ignored --nocapture"]
    fn kernel_throughput() {
        println!(
            "{:?}; best level {:?}",
            CpuFeatures::detect(),
            Kernel::new(Metric::Euclidean).level()
        );
        let mut rng = SmallRng::seed_from_u64(42);
        for d in [128, 768] {
            for (set, bytes) in [("hot", 256 << 10), ("cold", 128 << 20)] {
                let n = bytes / (4 * d) / 4 * 4;
                let data = vector(&mut rng, n * d, 1.0);
                let mut order: Vec<&[f32]> = data.chunks_exact(d).collect();
                if set == "cold" {
                    order.shuffle(&mut rng);
                }
                let q = vector(&mut rng, d, 1.0);
                let (q, order) = (&q, &order);
                for metric in METRICS {
                    let mut runs: Vec<Run> = vec![(
                        "simsimd one".to_string(),
                        Box::new(move |out| {
                            for (o, c) in out.iter_mut().zip(order) {
                                *o = simsimd_distance(metric, q, c);
                            }
                        }),
                    )];
                    for kernel in kernels(metric) {
                        let level = kernel.level();
                        let one = move |out: &mut [f32]| {
                            for (o, c) in out.iter_mut().zip(order) {
                                *o = kernel.one(q, c);
                            }
                        };
                        runs.push((format!("{level:?} one"), Box::new(one)));
                        let four = move |out: &mut [f32]| kernel.many(q, order, out);
                        runs.push((format!("{level:?} four"), Box::new(four)));
                    }
                    let one = move |out: &mut [f32]| {
                        for (i, (o, c)) in out.iter_mut().zip(order).enumerate() {
                            if i % 4 == 0 {
                                hint(order, i + 4);
                            }
                            *o = simsimd_distance(metric, q, c);
                        }
                    };
                    runs.push(("simsimd one hinted".to_string(), Box::new(one)));
                    let best = Kernel::new(metric);
                    let four = move |out: &mut [f32]| {
                        for (i, (o, c)) in out.chunks_mut(4).zip(order.chunks(4)).enumerate() {
                            hint(order, 4 * i + 4);
                            best.many(q, c, o);
                        }
                    };
                    runs.push((format!("{:?} four hinted", best.level()), Box::new(four)));
                    let rates = rates(n, &mut runs);
                    let mut row = format!("d{d} {set:4} {metric:9?}");
                    for ((name, _), [median, slowest, fastest]) in runs.iter().zip(&rates) {
                        write!(row, " | {name} {median:.1} ({slowest:.1}-{fastest:.1})").unwrap();
                    }
                    // Runs 1 and 2 are the fastest level's: `kernels` lists it first.
                    let ratio = |a: usize, b: usize| rates[a][0] / rates[b][0];
                    let hinted = rates.len() - 1;
                    let ratios = (ratio(2, 0), ratio(2, 1), ratio(hinted, hinted - 1));
                    let (simsimd, one, hinted) = ratios;
                    write!(row, " | four/simsimd {simsimd:.2}x four/one {one:.2}x").unwrap();
                    write!(row, " hinted four/simsimd {hinted:.2}x").unwrap();
                    println!("{row}");
                }
            }
        }
    }
}
