//! Microbench of the head's commit cost, run as an ignored test:
//!
//! FTB_BACKEND=imbl FTB_DOCS=1000000 FTB_SEAL=65536 FTB_WRITES=20000 \
//!   cargo test --release -p graph ftspike_bench -- --ignored --nocapture
//!
//! Each commit forks the published index (clone), applies one single-entity write while the
//! published copy is still alive (so every touched node is path-copied, as with a reader holding
//! the old version), then publishes the fork and drops the old one. Times apply and drop apart.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Instant;

use super::backends::{Backend, Imbl, Rpds, TermsOps};
use super::{Doc, FtIndex, analyse};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(
        &self,
        l: Layout,
    ) -> *mut u8 {
        LIVE.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(
        &self,
        p: *mut u8,
        l: Layout,
    ) {
        LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(
        &self,
        p: *mut u8,
        l: Layout,
        n: usize,
    ) -> *mut u8 {
        LIVE.fetch_add(n as isize - l.size() as isize, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

pub fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Deterministic Zipf(1.0) words over a fixed vocabulary.
pub struct Corpus {
    words: Vec<String>,
    cdf: Vec<f64>,
    state: u64,
}

impl Corpus {
    pub fn new(
        vocab: usize,
        seed: u64,
    ) -> Self {
        let mut words = Vec::with_capacity(vocab);
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..vocab {
            h ^= i as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 33;
            let len = 3 + (h % 8) as usize;
            let mut w = String::with_capacity(len + 6);
            let mut x = h;
            for _ in 0..len {
                w.push((b'a' + (x % 26) as u8) as char);
                x /= 26;
            }
            // Unique: the rank in base 26.
            let mut r = i;
            loop {
                w.push((b'a' + (r % 26) as u8) as char);
                r /= 26;
                if r == 0 {
                    break;
                }
            }
            words.push(w);
        }
        let mut cdf = Vec::with_capacity(vocab);
        let mut acc = 0.0;
        for r in 1..=vocab {
            acc += 1.0 / r as f64;
            cdf.push(acc);
        }
        for c in &mut cdf {
            *c /= acc;
        }
        Self {
            words,
            cdf,
            state: seed | 1,
        }
    }

    fn next_f64(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn next_u64(&mut self) -> u64 {
        self.next_f64();
        self.state
    }

    pub fn text(
        &mut self,
        words: usize,
    ) -> String {
        let mut s = String::new();
        for i in 0..words {
            let u = self.next_f64();
            let r = self.cdf.partition_point(|&c| c < u).min(self.words.len() - 1);
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&self.words[r]);
        }
        s
    }
}

fn doc_probe_guard() {}

fn env(
    name: &str,
    default: usize,
) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn pct(
    sorted: &[u64],
    p: f64,
) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[i] as f64 / 1000.0
}

fn run<B: Backend>() {
    let docs_n = env("FTB_DOCS", 1_000_000);
    let seal = env("FTB_SEAL", 65_536);
    let writes = env("FTB_WRITES", 20_000);
    let words = env("FTB_WORDS", 50);
    let vocab = env("FTB_VOCAB", 200_000);
    let warm = env("FTB_WARM", 1); // fill the head to the seal point before measuring

    let mut corpus = Corpus::new(vocab, 42);
    let base = live();
    let t = Instant::now();
    let docs: Vec<(u64, Arc<Doc>)> = (0..docs_n as u64)
        .map(|id| (id, Arc::new(analyse([corpus.text(words).as_str()]))))
        .collect();
    let analyse_s = t.elapsed().as_secs_f64();
    let with_docs = live();

    let t = Instant::now();
    let mut idx = FtIndex::<B>::new(Arc::from([arcstr::literal!("text")]), seal);
    idx.build(&docs);
    let build_s = t.elapsed().as_secs_f64();
    drop(docs);
    let idx_bytes = live() - base;
    let seg_bytes = idx.segment_bytes();
    eprintln!(
        "[{}] docs={docs_n} words={words} vocab={vocab} terms={} analyse={analyse_s:.1}s build={build_s:.1}s (docs alive {:.0} MB)",
        B::NAME,
        idx.terms.len(),
        (with_docs - base) as f64 / 1e6,
    );
    eprintln!(
        "[{}] index after build: {:.1} MB = {:.1} B/doc (segments {:.1} B/doc, maps {:.1} B/doc)",
        B::NAME,
        idx_bytes as f64 / 1e6,
        idx_bytes as f64 / docs_n as f64,
        seg_bytes as f64 / docs_n as f64,
        (idx_bytes as f64 - seg_bytes as f64) / docs_n as f64,
    );

    // Writes: updates of uniformly random existing entities, each a new 50-word document,
    // generated and analysed inside the loop but outside the timed part, so no pre-generated
    // document is counted as index memory.
    // Warm: fill the head to just under the seal point, unmeasured, so the measured window
    // sweeps the head through [0, seal) evenly once it seals.
    let mut published = idx;
    if warm == 1 {
        let mut i = 0;
        let mut c2 = Corpus::new(vocab, 7);
        while published.head_tokens + words < seal {
            let d = Arc::new(analyse([c2.text(words).as_str()]));
            let id = c2.next_u64() % docs_n as u64;
            published.apply(id, Some(d));
            i += 1;
        }
        eprintln!(
            "[{}] warm: {i} writes, head {} tokens / {} docs",
            B::NAME,
            published.head_tokens,
            published.head_docs
        );
    }

    let mut apply_ns = Vec::with_capacity(writes);
    let mut drop_ns = Vec::with_capacity(writes);
    let mut seal_ns = Vec::new();
    let mut head_peak_bytes = 0isize;
    let seg_before = published.segment_bytes() as isize;
    let mut head_seg_bytes = 0isize;
    for _ in 0..writes {
        let doc = Arc::new(analyse([corpus.text(words).as_str()]));
        let id = corpus.next_u64() % docs_n as u64;
        let mut fork = published.clone();
        let t0 = Instant::now();
        let st = fork.apply(id, Some(doc));
        let a = t0.elapsed().as_nanos() as u64;
        let t1 = Instant::now();
        drop(std::mem::replace(&mut published, fork));
        let d = t1.elapsed().as_nanos() as u64;
        if st.sealed {
            seal_ns.push(a);
        } else {
            apply_ns.push(a);
            drop_ns.push(d);
        }
        if published.head_tokens + words >= seal && head_peak_bytes == 0 {
            // Head memory at its largest: the whole index's live bytes minus the build's.
            drop(doc_probe_guard());
            head_peak_bytes = live() - base - idx_bytes;
            head_seg_bytes = published.segment_bytes() as isize - seg_before;
        }
    }
    apply_ns.sort_unstable();
    drop_ns.sort_unstable();
    seal_ns.sort_unstable();
    let total_us: f64 = apply_ns.iter().sum::<u64>() as f64 / 1000.0;
    eprintln!(
        "[{}] seal={seal} writes={} apply us: p50 {:.1} p90 {:.1} p99 {:.1} p99.9 {:.1} max {:.1} mean {:.1} | drop us: p50 {:.1} p99 {:.1} | seals {} p50 {:.0} us max {:.0} us",
        B::NAME,
        apply_ns.len(),
        pct(&apply_ns, 0.5),
        pct(&apply_ns, 0.9),
        pct(&apply_ns, 0.99),
        pct(&apply_ns, 0.999),
        pct(&apply_ns, 1.0),
        total_us / apply_ns.len() as f64,
        pct(&drop_ns, 0.5),
        pct(&drop_ns, 0.99),
        seal_ns.len(),
        pct(&seal_ns, 0.5),
        pct(&seal_ns, 1.0),
    );
    eprintln!(
        "[{}] head near seal point: {:.2} MB above the built index, of which {:.2} MB new segments and delete sets; the rest {:.0} B/head doc; segments now {}; live {}",
        B::NAME,
        head_peak_bytes as f64 / 1e6,
        head_seg_bytes as f64 / 1e6,
        (head_peak_bytes - head_seg_bytes) as f64 / (seal / words).max(1) as f64,
        published.segments.len(),
        published.live,
    );
    let n = apply_ns.len().max(1) as f64;
    let p: Vec<f64> = super::backends::PROF
        .iter()
        .map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / n / 1000.0)
        .collect();
    eprintln!(
        "[{}] per commit us: term lookups {:.1}, term remove_batch {:.1}, term insert_batch {:.1}, postings batch {:.1}",
        B::NAME, p[0], p[1], p[2], p[3]
    );
    // Sanity: query a common and a rare term.
    let q = published.query_term(&Corpus::new(vocab, 42).words[0]);
    eprintln!("[{}] query(rank-1 term): {} hits", B::NAME, q.len());
}

#[test]
#[ignore = "spike benchmark"]
fn ftspike_bench() {
    match std::env::var("FTB_BACKEND").as_deref().unwrap_or("imbl") {
        "imbl" => run::<Imbl>(),
        "rpds" => run::<Rpds>(),
        "cow" => run::<super::backends::Cow>(),
        "cowbatch" => run::<super::backends::CowBatch>(),
        "hybrid" => run::<super::backends::Hybrid>(),
        other => panic!("unknown backend {other}"),
    }
}

#[test]
fn ftspike_matches_reference() {
    // Exact df/live and query answers against a brute-force model, across seals.
    fn check<B: Backend>() {
        let mut corpus = Corpus::new(500, 3);
        let mut idx = FtIndex::<B>::new(Arc::from([arcstr::literal!("text")]), 300);
        let init: Vec<(u64, Arc<Doc>)> = (0..200u64)
            .map(|id| (id, Arc::new(analyse([corpus.text(20).as_str()]))))
            .collect();
        idx.build(&init);
        let mut model: std::collections::BTreeMap<u64, Arc<Doc>> = init.into_iter().collect();
        for step in 0..2000u64 {
            let id = corpus.next_u64() % 260;
            let new = if step % 7 == 0 {
                None
            } else {
                Some(Arc::new(analyse([corpus.text(20).as_str()])))
            };
            let keep = idx.clone(); // an older version stays alive
            idx.apply(id, new.clone());
            match new {
                Some(d) => model.insert(id, d),
                None => model.remove(&id),
            };
            drop(keep);
            if step % 97 == 0 {
                assert_eq!(idx.live, model.len() as u64);
                for w in corpus.words.iter().take(40) {
                    let want: Vec<u64> = model
                        .iter()
                        .filter(|(_, d)| d.terms.iter().any(|t| t.term.as_str() == w))
                        .map(|(id, _)| *id)
                        .collect();
                    assert_eq!(idx.df(w), want.len() as u64, "df({w})");
                    let got: Vec<u64> = idx.query_term(w).into_iter().map(|(i, _)| i).collect();
                    assert_eq!(got, want, "query({w})");
                }
            }
        }
    }
    check::<Imbl>();
    check::<Rpds>();
    check::<super::backends::Cow>();
    check::<super::backends::CowBatch>();
    check::<super::backends::Hybrid>();
}
