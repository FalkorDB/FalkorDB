//! The vector index's distance kernels (#4030, Design: "Distance kernels, on ARM and x86").
//!
//! They order the search's candidates, and give each `SharedVector` its squared norm
//! ([`squared_norm`]); a KNN's score is always `vec_distance::distance`.
//!
//! [`Kernel`] scores one query against 4 candidates, loading each part of the query once for all
//! four. It is built for NEON, AVX2 with FMA and AVX-512F, with a portable fallback, and the level
//! is chosen once per process at run time ([`Kernel::new`]). The search scores with it alone;
//! `simsimd`, one candidate per call, is only what the tests and the microbenchmark compare it
//! with. The search distance, smaller is closer:
//! - euclidean: the squared L2 distance, with no square root;
//! - cosine: 1 − q·c / (|q| |c|), clipped at 0, from q·c and the two squared norms, the query's
//!   taken once and each vector's kept in its `SharedVector`, so it costs what ip costs. It is 0 when
//!   both vectors are zero, and otherwise 1 when q·c is 0, as `simsimd`'s cosine, or when one
//!   vector's norm underflows to 0;
//! - ip: the negated dot product.
//!
//! Sums that overflow f32 (components above about 1e19) give inf or NaN for euclidean and ip,
//! which the search orders. Cosine then takes its three sums again in f64, for the true value, as
//! today's index does (it normalizes in f64); `simsimd`'s, and so a KNN's score, gives 0 or inf
//! by level (#4333). It does the same when a norm is subnormal (components below about 1e-19),
//! where f32 keeps too few bits to rank by.
//!
//! **Constraint 18.** A [`Kernel`]'s value for (q, c) is the same on every call and every thread,
//! and the same in each lane of a 4-candidate call ([`Kernel::many`]) as from [`Kernel::one`]: a
//! lane is its own computation, the same operations in the same order whatever the other lanes
//! hold. A squared norm is [`Kernel::squared_norm`], the loop that computes q·c, so a vector
//! against itself scores exactly 0. `simsimd` adds in another order, so it agrees with ours within
//! the tests' tolerance, not bit for bit: a search that mixed the two could score one candidate two
//! ways.

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;
#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;
use std::array;
use std::sync::OnceLock;

/// What a kernel measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    Euclidean,
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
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
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    pub const fn level(self) -> Level {
        self.level
    }

    /// v·v, the squared norm each `SharedVector` keeps in its header and the search takes once a
    /// query: the loop that computes q·c, at this kernel's level.
    #[must_use]
    pub fn squared_norm(
        self,
        v: &[f32],
    ) -> f32 {
        let [norm] = self.sums(false, v, [v]);
        norm
    }

    /// The search distance from `q` to `c`, given `qq` = `squared_norm(q)` and `cc` =
    /// `squared_norm(c)`, which only cosine reads.
    ///
    /// # Panics
    /// If `c` is not as long as `q`.
    #[must_use]
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    pub fn one(
        self,
        q: &[f32],
        qq: f32,
        c: &[f32],
        cc: f32,
    ) -> f32 {
        let [distance] = self.score(q, qq, [c], [cc]);
        distance
    }

    /// The search distance from `q` to each candidate, `norms[i]` being `candidates[i]`'s squared
    /// norm, into `out`: 4 at a time, then the last up to 3 one at a time. `out[i]` is
    /// `one(q, qq, candidates[i], norms[i])`, bit for bit.
    ///
    /// # Panics
    /// If `norms` or `out` is not as long as `candidates`, or a candidate is not as long as `q`.
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    pub fn many(
        self,
        q: &[f32],
        qq: f32,
        candidates: &[&[f32]],
        norms: &[f32],
        out: &mut [f32],
    ) {
        assert_eq!(candidates.len(), out.len(), "one output per candidate");
        assert_eq!(candidates.len(), norms.len(), "one norm per candidate");
        let (groups, rest) = candidates.as_chunks::<4>();
        let (norm_groups, norm_rest) = norms.as_chunks::<4>();
        let (group_outs, rest_outs) = out.as_chunks_mut::<4>();
        for ((o, group), cc) in group_outs.iter_mut().zip(groups).zip(norm_groups) {
            *o = self.score(q, qq, *group, *cc);
        }
        for ((o, c), &cc) in rest_outs.iter_mut().zip(rest).zip(norm_rest) {
            *o = self.one(q, qq, c, cc);
        }
    }

    /// The search distances from `q` to N candidates: lane k is `one(q, qq, c[k], cc[k])`, bit
    /// for bit.
    fn score<const N: usize>(
        self,
        q: &[f32],
        qq: f32,
        c: [&[f32]; N],
        cc: [f32; N],
    ) -> [f32; N] {
        let sums = self.sums(self.metric == Metric::Euclidean, q, c);
        match self.metric {
            Metric::Euclidean => sums,
            Metric::Ip => sums.map(|dot| -dot),
            Metric::Cosine => array::from_fn(|k| cosine(q, c[k], sums[k], qq, cc[k])),
        }
    }

    /// Σ (q − c)² when `l2`, else Σ q·c, for each of N candidates, at this kernel's level.
    fn sums<const N: usize>(
        self,
        l2: bool,
        q: &[f32],
        c: [&[f32]; N],
    ) -> [f32; N] {
        for x in c {
            assert_eq!(x.len(), q.len(), "a candidate's length is not the query's");
        }
        // SAFETY, each SIMD arm: a `Kernel` holds only a level this CPU runs (`new`, and `at` in
        // tests), and every candidate is as long as `q` (asserted above).
        match self.level {
            Level::Scalar => scalar::sums(l2, q, c),
            #[cfg(target_arch = "aarch64")]
            Level::Neon => unsafe { neon::sums(l2, q, c) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { avx2::sums(l2, q, c) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { avx512::sums(l2, q, c) },
            #[cfg(not(target_arch = "aarch64"))]
            Level::Neon => unreachable!("only an aarch64 CPU reports NEON"),
            #[cfg(not(target_arch = "x86_64"))]
            Level::Avx2 | Level::Avx512 => unreachable!("only an x86_64 CPU reports AVX"),
        }
    }
}

/// v·v at this CPU's level: the squared norm each `SharedVector` keeps in its header, by the
/// function the search's kernels use ([`Kernel::squared_norm`]).
#[must_use]
pub fn squared_norm(v: &[f32]) -> f32 {
    Kernel::new(Metric::Ip).squared_norm(v)
}

/// The cosine search distance from the sums q·c, q·q and c·c, with `simsimd`'s conventions, and
/// a norm that underflows to 0 taken as a zero vector. When a sum is not finite or a norm is
/// subnormal, the three are taken again in f64 from `q` and `c`, for the true value; a NaN left
/// clips to 0.
fn cosine(
    q: &[f32],
    c: &[f32],
    qc: f32,
    qq: f32,
    cc: f32,
) -> f32 {
    if qq == 0.0 && cc == 0.0 {
        return 0.0;
    }
    if qq == 0.0 || cc == 0.0 {
        return 1.0;
    }
    // Both norms are nonzero here, so `is_normal` refuses only a subnormal, inf or NaN.
    let (qc, qq, cc) = if qc.is_finite() && qq.is_normal() && cc.is_normal() {
        (f64::from(qc), f64::from(qq), f64::from(cc))
    } else {
        q.iter()
            .zip(c)
            .fold((0.0, 0.0, 0.0), |(qc, qq, cc), (&a, &b)| {
                let (a, b) = (f64::from(a), f64::from(b));
                (a.mul_add(b, qc), a.mul_add(a, qq), b.mul_add(b, cc))
            })
    };
    if qc == 0.0 {
        return 1.0;
    }
    let distance = 1.0 - qc / (qq * cc).sqrt();
    if distance > 0.0 { distance as f32 } else { 0.0 }
}

/// The fallback: each candidate on its own, in 8 running sums.
mod scalar {
    const LANES: usize = 8;

    /// Σ (q − c)² when `l2`, else Σ q·c, for each candidate.
    pub(super) fn sums<const N: usize>(
        l2: bool,
        q: &[f32],
        c: [&[f32]; N],
    ) -> [f32; N] {
        c.map(|c| {
            if l2 {
                sum(q, c, |a, b| (a - b) * (a - b))
            } else {
                sum(q, c, |a, b| a * b)
            }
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
        /// Σ (q − c)² when `l2`, else Σ q·c, for each candidate.
        ///
        /// # Safety
        /// The CPU runs this level, and every candidate is as long as `q`.
        #[target_feature(enable = $feature)]
        pub(super) unsafe fn sums<const N: usize>(
            l2: bool,
            q: &[f32],
            c: [&[f32]; N],
        ) -> [f32; N] {
            // SAFETY: the caller's.
            unsafe {
                if l2 {
                    pair::<N, true>(q, c)
                } else {
                    pair::<N, false>(q, c)
                }
            }
        }

        /// Σ (q − c)² when `L2`, else Σ q·c, for each candidate: two registers of running sums
        /// a candidate, then the last floats one by one.
        ///
        /// # Safety
        /// As [`sums`].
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
    };
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        float32x4_t, vaddq_f32 as add, vaddvq_f32 as sum, vdupq_n_f32, vfmaq_f32,
        vld1q_f32 as load, vsubq_f32 as sub,
    };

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

    simd_level!("avx512f", 16, _mm512_setzero_ps());
}

#[cfg(test)]
mod tests {
    use std::{array, thread};

    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    use simsimd::{SpatialSimilarity, capabilities};

    use super::*;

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

    /// `kernel.one` with both squared norms from `kernel`, as the search has them.
    fn one(
        kernel: Kernel,
        q: &[f32],
        c: &[f32],
    ) -> f32 {
        kernel.one(q, kernel.squared_norm(q), c, kernel.squared_norm(c))
    }

    /// 4 candidates in one call, with the norms as in [`one`].
    fn lanes(
        kernel: Kernel,
        q: &[f32],
        c: [&[f32]; 4],
    ) -> [f32; 4] {
        kernel.score(
            q,
            kernel.squared_norm(q),
            c,
            c.map(|c| kernel.squared_norm(c)),
        )
    }

    /// `kernel.many`, with the norms as in [`one`].
    fn many(
        kernel: Kernel,
        q: &[f32],
        candidates: &[&[f32]],
        out: &mut [f32],
    ) {
        let norms: Vec<f32> = candidates.iter().map(|c| kernel.squared_norm(c)).collect();
        kernel.many(q, kernel.squared_norm(q), candidates, &norms, out);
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

    /// `simsimd`'s search distance from `q` to `c`, one candidate per call: what ours is compared
    /// with.
    ///
    /// # Panics
    /// If `c` is not as long as `q`.
    fn simsimd_distance(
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
    /// tolerance, for every metric, at dimensions that reach every step and at three scales; so is
    /// each squared norm, as the reference's v·v.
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
                        let (minus_norm, norm_tolerance) = reference(Metric::Ip, c, c);
                        for kernel in kernels(metric) {
                            check(
                                &format!("{:?} one", kernel.level()),
                                one(kernel, &q, c),
                                0.0,
                            );
                            let got = lanes(kernel, &q, four)[lane];
                            check(&format!("{:?} four", kernel.level()), got, 0.0);
                            let norm = f64::from(kernel.squared_norm(c));
                            assert!(
                                (norm + minus_norm).abs() <= norm_tolerance,
                                "{kernel:?} d {d}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Cosine's edge cases follow `simsimd`'s: 0 for two zero vectors, and 1 for one zero vector
    /// or orthogonal vectors, so a zero vector ranks as orthogonal to every query, also beside
    /// other lanes. In ours a vector against itself is exactly 0, where `simsimd`'s approximate
    /// square root leaves a residue within its tolerance, and a norm that underflows to 0 counts as
    /// a zero vector. Any vector against itself is exactly 0. Overflowing sums give the true value,
    /// taken again in f64: parallel vectors 0, opposite ones 2.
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
                assert_eq!(lanes(kernel, q, [c, &v, c, &w])[2], want, "{kernel:?}");
            }
        }
        // Overflowing sums: q·q alone (1e40, parallel to w), and q·c too (opposite).
        let (huge, mut lone) = ([2e19f32; 21], [0.0f32; 21]);
        lone[0] = 1e20;
        let opposite = huge.map(|x| -x);
        for kernel in kernels(Metric::Cosine) {
            // A vector against itself, and one whose norm underflows (1e-46 is below f32's least).
            assert_eq!(one(kernel, &v, &v), 0.0, "{kernel:?}");
            assert_eq!(one(kernel, &tiny, &v), 1.0, "{kernel:?}");
            assert_eq!(one(kernel, &lone, &w), 0.0, "{kernel:?}");
            assert_eq!(one(kernel, &huge, &opposite), 2.0, "{kernel:?}");
            // Subnormal norms, taken again in f64: parallel 0, opposite 2, and a parallel
            // candidate ahead of one at 45° (f32 alone scores them 0.42 and 0.29).
            assert_eq!(one(kernel, &[1e-22], &[2e-22]), 0.0, "{kernel:?}");
            assert_eq!(one(kernel, &[3.1e-23], &[-6.8e-23]), 2.0, "{kernel:?}");
            let (small, parallel, diagonal) = ([3e-23, 0.0], [6e-23, 0.0], [3e-23, 3e-23]);
            assert_eq!(one(kernel, &small, &parallel), 0.0, "{kernel:?}");
            assert!(one(kernel, &small, &diagonal) > 0.29, "{kernel:?}");
        }
        // Any vector against itself, since its norm is the loop that computes q·c.
        let mut rng = SmallRng::seed_from_u64(3);
        for d in DIMS {
            let r = vector(&mut rng, d, 1.0);
            for kernel in kernels(Metric::Cosine) {
                assert_eq!(one(kernel, &r, &r), 0.0, "{kernel:?} d {d}");
            }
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
                        pool.iter().map(|c| one(kernel, &q, c).to_bits()).collect();
                    for (x, c) in pool.iter().enumerate() {
                        for lane in 0..4 {
                            let mut four: [&[f32]; 4] =
                                array::from_fn(|k| pool[(x + 1 + k) % pool.len()].as_slice());
                            four[lane] = c;
                            let got = lanes(kernel, &q, four)[lane].to_bits();
                            assert_eq!(got, alone[x], "{level:?} {metric:?} d {d} lane {lane}");
                        }
                    }
                    for n in 0..=pool.len() {
                        let candidates: Vec<&[f32]> = pool[..n].iter().map(Vec::as_slice).collect();
                        let mut out = vec![f32::NAN; n];
                        many(kernel, &q, &candidates, &mut out);
                        assert_eq!(bits(&out), alone[..n], "{level:?} {metric:?} d {d} n {n}");
                    }
                }
            }
        }
    }

    /// Constraint 18: the same inputs give the same distances on every call and every thread, and
    /// every thread gets the same level, so a norm a `SharedVector` took on one thread is the norm the
    /// search's kernel would take on another.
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
                many(kernel, &q, &candidates, &mut want);
                let want = bits(&want);
                thread::scope(|s| {
                    for _ in 0..8 {
                        s.spawn(|| {
                            assert_eq!(Kernel::new(metric).level(), level);
                            let kept = squared_norm(&q).to_bits();
                            assert_eq!(kept, Kernel::new(metric).squared_norm(&q).to_bits());
                            let mut out = vec![0.0; candidates.len()];
                            for _ in 0..50 {
                                many(kernel, &q, &candidates, &mut out);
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
        let _ = Kernel::new(Metric::Euclidean).one(&[1.0; 8], 8.0, &[1.0; 7], 7.0);
    }

    #[test]
    #[should_panic(expected = "one output per candidate")]
    fn many_needs_one_output_per_candidate() {
        let c = [1.0f32; 8];
        Kernel::new(Metric::Euclidean).many(&c, 8.0, &[&c, &c], &[8.0; 2], &mut [0.0]);
    }

    #[test]
    #[should_panic(expected = "one norm per candidate")]
    fn many_needs_one_norm_per_candidate() {
        let c = [1.0f32; 8];
        Kernel::new(Metric::Cosine).many(&c, 8.0, &[&c, &c], &[8.0], &mut [0.0; 2]);
    }
}
