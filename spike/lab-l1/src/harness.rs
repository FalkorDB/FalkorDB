//! Datasets, exact kNN oracle, recall, reachability, timing, tables, seeds, results files.
use crate::dist::{normalize, sqeuclid};
use crate::source::{ContigVectors, VectorSource};
use crate::store::NeighborStore;
use crate::vamana::{DeadSet, Vamana};
use rand::prelude::*;
use rand_distr::StandardNormal;
use std::time::Instant;

/// Seed convention: every experiment derives its seeds from `run` (0,1,2...) with these,
/// so two experiments on "run 0" see the same data.
pub mod seeds {
    pub const BASE: u64 = 0x0FA1_C0DB;
    pub fn data(run: u64) -> u64 {
        BASE + run
    }
    pub fn queries(run: u64) -> u64 {
        BASE + 1000 + run
    }
    pub fn order(run: u64) -> u64 {
        BASE + 2000 + run
    }
}

fn gauss(rng: &mut StdRng, d: usize) -> Vec<f32> {
    (0..d).map(|_| rng.sample::<f32, _>(StandardNormal)).collect()
}

pub fn gaussian(n: usize, d: usize, seed: u64, unit: bool) -> ContigVectors {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cv = ContigVectors::new(d);
    for _ in 0..n {
        let mut v = gauss(&mut rng, d);
        if unit {
            normalize(&mut v);
        }
        cv.push(&v);
    }
    cv
}

/// Planted unit Gaussian centres; each point = centre + N(0, noise_sd) per coord, optionally
/// unit-normalised. `noise_sd = 1/sqrt(d)` is the "noise has norm ~1" setting.
pub fn clustered(n: usize, d: usize, centres: usize, noise_sd: f32, unit: bool, seed: u64) -> ContigVectors {
    let mut rng = StdRng::seed_from_u64(seed);
    let cs: Vec<Vec<f32>> = (0..centres)
        .map(|_| {
            let mut c = gauss(&mut rng, d);
            normalize(&mut c);
            c
        })
        .collect();
    let mut cv = ContigVectors::new(d);
    for _ in 0..n {
        let c = &cs[rng.gen_range(0..centres)];
        let mut v: Vec<f32> = c.iter().map(|x| x + rng.sample::<f32, _>(StandardNormal) * noise_sd).collect();
        if unit {
            normalize(&mut v);
        }
        cv.push(&v);
    }
    cv
}

/// Split the last `nq` vectors off as queries (so queries share the centres).
pub fn split_queries(all: &ContigVectors, nq: usize) -> (ContigVectors, ContigVectors) {
    let n = all.len() - nq;
    let d = all.dim();
    (
        ContigVectors::from_flat(d, all.flat()[..n * d].to_vec()),
        ContigVectors::from_flat(d, all.flat()[n * d..].to_vec()),
    )
}

/// Exact top-k over live slots `0..n`, sorted by distance.
pub fn brute_knn<V: VectorSource>(vs: &V, n: usize, dead: &DeadSet, q: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> =
        (0..n as u32).filter(|&i| !dead.is_dead(i)).map(|i| (sqeuclid(q, vs.get(i)), i)).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all
}

pub fn recall_at_k(truth: &[(f32, u32)], got: &[(f32, u32)], k: usize) -> f64 {
    let t: std::collections::HashSet<u32> = truth.iter().take(k).map(|x| x.1).collect();
    got.iter().take(k).filter(|x| t.contains(&x.1)).count() as f64 / t.len().max(1) as f64
}

/// Mean recall@k of graph search (beam l) vs brute force over the live set.
pub fn mean_recall<S: NeighborStore, V: VectorSource, Q: VectorSource>(
    g: &Vamana<S>,
    vs: &V,
    queries: &Q,
    k: usize,
    l: usize,
) -> f64 {
    let mut sc = Default::default();
    let mut tot = 0.0;
    for qi in 0..queries.len() as u32 {
        let q = queries.get(qi);
        let truth = brute_knn(vs, g.len(), &g.dead, q, k);
        let got = g.search(vs, q, k, l, &mut sc);
        tot += recall_at_k(&truth, &got, k);
    }
    tot / queries.len() as f64
}

#[derive(Debug, Clone, Copy)]
pub struct Reach {
    pub n: usize,
    pub unreachable: usize,
    pub indeg0: usize,
}

/// BFS from `from` over live nodes; counts unreachable and in-degree-0 live nodes.
pub fn reachability<S: NeighborStore>(g: &Vamana<S>, from: u32) -> Reach {
    let n = g.len();
    let mut seen = vec![false; n];
    let mut st = vec![from];
    seen[from as usize] = true;
    let mut cnt = 1;
    while let Some(p) = st.pop() {
        for &x in g.neighbors(p) {
            if !seen[x as usize] && !g.dead.is_dead(x) {
                seen[x as usize] = true;
                cnt += 1;
                st.push(x);
            }
        }
    }
    let live = n - g.dead.count;
    let mut indeg = vec![0u32; n];
    for i in 0..n as u32 {
        for &x in g.neighbors(i) {
            indeg[x as usize] += 1;
        }
    }
    let indeg0 = (0..n).filter(|&i| indeg[i] == 0 && !g.dead.is_dead(i as u32)).count();
    Reach { n: live, unreachable: live - cnt, indeg0 }
}

/// (min, mean, max) out-degree over live nodes.
pub fn degree_stats<S: NeighborStore>(g: &Vamana<S>) -> (usize, f64, usize) {
    let (mut mn, mut mx, mut sum, mut c) = (usize::MAX, 0, 0usize, 0usize);
    for i in 0..g.len() as u32 {
        if g.dead.is_dead(i) {
            continue;
        }
        let d = g.neighbors(i).len();
        mn = mn.min(d);
        mx = mx.max(d);
        sum += d;
        c += 1;
    }
    (mn, sum as f64 / c.max(1) as f64, mx)
}

// ---- timing ----

pub fn time_us<F: FnOnce()>(f: F) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1e6
}
pub fn median(v: &[f64]) -> f64 {
    percentile(v, 50.0)
}
pub fn p99(v: &[f64]) -> f64 {
    percentile(v, 99.0)
}
pub fn percentile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() {
        return 0.0;
    }
    s[(((s.len() - 1) as f64) * p / 100.0).round() as usize]
}
pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

// ---- tables and results ----

pub struct Table {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    pub fn new(headers: &[&str]) -> Self {
        Self { headers: headers.iter().map(|s| s.to_string()).collect(), rows: vec![] }
    }
    pub fn row(&mut self, cells: Vec<String>) {
        assert_eq!(cells.len(), self.headers.len());
        self.rows.push(cells);
    }
    pub fn to_markdown(&self) -> String {
        let mut s = format!("| {} |\n|{}|\n", self.headers.join(" | "), vec!["---"; self.headers.len()].join("|"));
        for r in &self.rows {
            s += &format!("| {} |\n", r.join(" | "));
        }
        s
    }
    pub fn print(&self) {
        let w: Vec<usize> = (0..self.headers.len())
            .map(|c| self.rows.iter().map(|r| r[c].len()).chain([self.headers[c].len()]).max().unwrap())
            .collect();
        let line = |cells: &[String]| {
            cells.iter().zip(&w).map(|(c, w)| format!("{c:>w$}")).collect::<Vec<_>>().join("  ")
        };
        println!("{}", line(&self.headers));
        for r in &self.rows {
            println!("{}", line(r));
        }
    }
}

fn sh(cmd: &str, args: &[&str]) -> String {
    std::process::Command::new(cmd)
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// "MEASURED on <cpu>, load average <x y z>, <date>" label for result files.
pub fn machine_label() -> String {
    let cpu = sh("sysctl", &["-n", "machdep.cpu.brand_string"]);
    let load = sh("sysctl", &["-n", "vm.loadavg"]);
    let date = sh("date", &["+%Y-%m-%d %H:%M"]);
    format!("MEASURED on {cpu}, load average {load}, {date}")
}

/// Write `results/<name>.md` (relative to the crate) with the machine label on top.
pub fn write_results(name: &str, body: &str) {
    let dir = format!("{}/results", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{dir}/{name}.md");
    std::fs::write(&path, format!("# {name}\n\n{}\n\n{body}", machine_label())).unwrap();
    println!("wrote {path}");
}
