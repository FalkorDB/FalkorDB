//! SPIKE P5 (throwaway, never merged): one harness over both full-text storage designs, outside
//! the query layer. Side A is the tree-backed [`TextIndex`] (as built, or with the
//! write-profile's branch-layer fixes, see `cow_btree::spike_set_fixed`); side B is the segment
//! store of P1/P4 ([`Store`]) with P4's size-tiered merging on background threads.
//!
//! Both sides index the same analysis of the same text: the engine's analyzer (RediSearch
//! tokenizer, lowercase, English Snowball stems of tokens of four bytes or more, no stop words,
//! no phonetic codes), exact terms with positions from 1 and stems under `\x02stem`.
//!
//! ```text
//! FTB_CORPUS=<docs.txt> cargo test --release -p graph --lib ftp5_ -- --ignored --nocapture --test-threads=1
//! ```
//! `ftp5_tree_fixed_matches_as_built`, `ftp5_agree` (correctness, run first), `ftp5_measure`
//! (`FTP_SIDE=tree-asbuilt|tree-fixed|seg`, `FTP_K`, `FTB_DOCS`, `FTP_OPS`, `FTP_BATCHES`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use arcstr::ArcStr;

use super::backends::Hybrid;
use super::counting::live;
use super::maintenance::{
    ContainerData, HomeUpdate, MaintenanceJob, MaintenanceResult, MergeCandidate, MergeReason,
    RebaseStrategy, Store, Tiered, Version,
};
use super::query::{Query, imbl_terms_with_prefix, search as segment_search};
use super::{Doc, DocTerm};
use crate::index::falkordb::data_structures::cow_btree::{spike_fixed, spike_set_fixed};
use crate::index::falkordb::text::analyzer::Analyzer;
use crate::index::falkordb::text::query::{Column, search as tree_search, spike_search_no_slop};
use crate::index::falkordb::text::{STEM, TEXT_FANOUT, TextConfig, TextIndex};
use crate::index::falkordb::tuples::EncodedTuples;
use crate::runtime::value::Value;

const SEAL_TOKENS: usize = 65_536;

fn env_u64(
    name: &str,
    default: u64,
) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(
        &mut self,
        n: u64,
    ) -> u64 {
        self.next() % n.max(1)
    }
}

fn load_lines(n: usize) -> Vec<String> {
    let path = std::env::var("FTB_CORPUS").expect("FTB_CORPUS=<docs.txt>");
    BufReader::new(std::fs::File::open(path).expect("corpus"))
        .lines()
        .take(n)
        .map(|line| line.expect("utf-8"))
        .collect()
}

fn config() -> Arc<TextConfig> {
    Arc::new(TextConfig::new(None, None, None, None, false))
}

/// Side B's document: the same terms side A stages. Exact terms with their positions (from 1),
/// and each stem under `\x02stem` at the positions of the tokens it is the stem of (the segment
/// format stores as many positions as the frequency; side A keeps no positions for a stem).
fn doc_of(
    analyzer: &Analyzer,
    text: &str,
) -> Option<Arc<Doc>> {
    let tokens = analyzer.tokens(text);
    if tokens.is_empty() {
        return None;
    }
    let mut by_term: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (i, token) in tokens.iter().enumerate() {
        let position = i as u32 + 1;
        if let Some(stem) = analyzer.indexed_stem(token) {
            by_term.entry(format!("{STEM}{stem}")).or_default().push(position);
        }
        by_term.entry(token.clone()).or_default().push(position);
    }
    let mut doc = Doc {
        terms: Vec::with_capacity(by_term.len()),
        max_freq: 0,
        tokens: tokens.len() as u32,
    };
    for (term, positions) in by_term {
        let freq = positions.len() as u32;
        doc.max_freq = doc.max_freq.max(freq);
        doc.terms.push(DocTerm {
            term: ArcStr::from(term),
            freq,
            positions: positions.into_boxed_slice(),
        });
    }
    Some(Arc::new(doc))
}

/// The keys a query term reads, as the tree side's evaluator expands it with stemming on and no
/// phonetic field: itself, `\x02stem`, and the stem when it differs.
fn expansion(
    analyzer: &Analyzer,
    token: &str,
) -> Vec<String> {
    let mut keys = vec![token.to_owned()];
    if let Some(stem) = analyzer.stem_raw(token) {
        keys.push(format!("{STEM}{stem}"));
        if stem != token {
            keys.push(stem);
        }
    }
    keys
}

// ---- queries ---------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Shape {
    Term(String),
    And(Vec<String>),
    Or(Vec<String>),
    Phrase(Vec<String>),
    Prefix(String),
}

#[derive(Clone)]
struct QuerySpec {
    shape: &'static str,
    model: Shape,
    /// RediSearch syntax, for the tree side.
    text: String,
    segment: Query,
}

fn spec(
    analyzer: &Analyzer,
    shape: &'static str,
    model: Shape,
) -> QuerySpec {
    let expand = |tokens: &[String]| -> Vec<Vec<String>> {
        tokens.iter().map(|t| expansion(analyzer, t)).collect()
    };
    let (text, segment) = match &model {
        Shape::Term(t) => (t.clone(), Query::Term(expansion(analyzer, t))),
        Shape::And(ts) => (ts.join(" "), Query::And(expand(ts))),
        Shape::Or(ts) => (ts.join("|"), Query::Or(expand(ts))),
        Shape::Phrase(ts) => (format!("\"{}\"", ts.join(" ")), Query::Phrase(ts.clone())),
        Shape::Prefix(p) => (format!("{p}*"), Query::Prefix(p.clone())),
    };
    QuerySpec {
        shape,
        model,
        text,
        segment,
    }
}

const SHAPES: [&str; 7] = ["term-common", "term-rare", "and2", "and3", "or3", "phrase2", "prefix"];

/// A fixed query set drawn from `lines`: `per_shape` queries of each shape.
fn query_set(
    analyzer: &Analyzer,
    lines: &[String],
    per_shape: usize,
    seed: u64,
) -> Vec<QuerySpec> {
    let mut rng = Rng(seed);
    let plain = |t: &String| t.len() >= 2 && t.len() <= 20 && t.bytes().all(|b| b.is_ascii_lowercase());
    let mut out = Vec::new();
    for shape in SHAPES {
        let mut made = 0;
        while made < per_shape {
            let tokens = analyzer.tokens(&lines[rng.below(lines.len() as u64) as usize]);
            if tokens.len() < 6 {
                continue;
            }
            let pick = |rng: &mut Rng| tokens[rng.below(tokens.len() as u64) as usize].clone();
            // The longest token of a document: a stand-in for a rare word.
            let longest = tokens.iter().filter(|t| plain(t)).max_by_key(|t| t.len()).cloned();
            let model = match shape {
                "term-common" => Shape::Term(pick(&mut rng)),
                "term-rare" => match longest {
                    Some(t) => Shape::Term(t),
                    None => continue,
                },
                "and2" | "and3" => {
                    let want = if shape == "and2" { 2 } else { 3 };
                    let mut set: Vec<String> = Vec::new();
                    for _ in 0..20 {
                        let t = pick(&mut rng);
                        if !set.contains(&t) {
                            set.push(t);
                        }
                        if set.len() == want {
                            break;
                        }
                    }
                    Shape::And(set)
                }
                "or3" => {
                    let mut set = vec![pick(&mut rng)];
                    while set.len() < 3 {
                        let other = analyzer.tokens(&lines[rng.below(lines.len() as u64) as usize]);
                        if let Some(t) = other.iter().filter(|t| plain(t)).max_by_key(|t| t.len()) {
                            if !set.contains(t) {
                                set.push(t.clone());
                            }
                        }
                    }
                    Shape::Or(set)
                }
                "phrase2" => {
                    let at = rng.below(tokens.len() as u64 - 1) as usize;
                    Shape::Phrase(vec![tokens[at].clone(), tokens[at + 1].clone()])
                }
                _ => match longest.filter(|t| t.len() >= 6) {
                    Some(t) => Shape::Prefix(t[..4].to_owned()),
                    None => continue,
                },
            };
            let ok = match &model {
                Shape::Term(t) | Shape::Prefix(t) => plain(t),
                Shape::And(ts) | Shape::Or(ts) | Shape::Phrase(ts) => {
                    ts.iter().all(plain) && ts.len() >= 2 && (shape != "and3" || ts.len() == 3)
                }
            };
            if ok {
                out.push(spec(analyzer, shape, model));
                made += 1;
            }
        }
    }
    out
}

// ---- the naive scan --------------------------------------------------------------------------

struct ModelDoc {
    tokens: Vec<String>,
    exact: HashSet<String>,
    stems: HashSet<String>,
}

fn model_doc(
    analyzer: &Analyzer,
    text: &str,
) -> ModelDoc {
    let tokens = analyzer.tokens(text);
    ModelDoc {
        exact: tokens.iter().cloned().collect(),
        stems: tokens.iter().filter_map(|t| analyzer.indexed_stem(t)).collect(),
        tokens,
    }
}

fn model_matches(
    analyzer: &Analyzer,
    doc: &ModelDoc,
    shape: &Shape,
) -> bool {
    let term = |t: &String| {
        let stem = analyzer.stem_raw(t).expect("the analyzer stems");
        doc.exact.contains(t) || doc.exact.contains(&stem) || doc.stems.contains(&stem)
    };
    match shape {
        Shape::Term(t) => term(t),
        Shape::And(ts) => ts.iter().all(term),
        Shape::Or(ts) => ts.iter().any(term),
        Shape::Phrase(ts) => doc.tokens.windows(ts.len()).any(|w| w == ts.as_slice()),
        Shape::Prefix(p) => doc.exact.iter().any(|t| t.starts_with(p.as_str())),
    }
}

// ---- the two sides ---------------------------------------------------------------------------

/// One document of a commit: its id, the text it had and the text it gets.
#[derive(Clone, Copy)]
struct Change<'t> {
    id: u64,
    old: Option<&'t str>,
    new: Option<&'t str>,
}

/// What one commit cost: analysis (tokenize, stem, stage) and everything after it (fork, apply,
/// publish, retire the old version).
#[derive(Clone, Copy, Default)]
struct Cost {
    analysis: Duration,
    apply: Duration,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Side A as built: scores with the slop divisor. Side B: hit set only.
    Plain,
    /// Side A without the slop pass; side B with tf-idf over maximum frequency.
    Alternate,
}

trait Side: Send + Sync {
    fn name(&self) -> String;
    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost;
    fn search(
        &self,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64>;
    fn documents(&self) -> u64;
    /// Wait until background work has nothing to do.
    fn rest(&self) {}
    fn state(&self) -> String;
}

struct TreeSide {
    published: ArcSwap<TextIndex>,
    attribute: ArcStr,
}

impl TreeSide {
    fn new() -> Self {
        Self {
            published: ArcSwap::from_pointee(TextIndex::new(config())),
            attribute: ArcStr::from("text"),
        }
    }

    /// Every tuple of the tree, hashed in order, and how many.
    fn content_digest(&self) -> (u64, u64) {
        let index = self.published.load_full();
        let mut cursor = index.cursor_from(&ArcStr::from(""));
        let (mut hash, mut count) = (0xcbf2_9ce4_8422_2325u64, 0u64);
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        while let Some(doc) = cursor.next() {
            mix(cursor.current_key());
            mix(&[0xff]);
            mix(&doc.to_le_bytes());
            count += 1;
        }
        (count, hash)
    }

    fn tuples(&self) -> Vec<(Vec<u8>, u64)> {
        let index = self.published.load_full();
        let mut cursor = index.cursor_from(&ArcStr::from(""));
        let mut out = Vec::new();
        while let Some(doc) = cursor.next() {
            out.push((cursor.current_key().to_vec(), doc));
        }
        out
    }
}

impl Side for TreeSide {
    fn name(&self) -> String {
        format!(
            "tree-{}-fanout{TEXT_FANOUT}",
            if spike_fixed() { "fixed" } else { "asbuilt" }
        )
    }

    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost {
        let started = Instant::now();
        let current = self.published.load_full();
        let (mut removes, mut adds) = (EncodedTuples::default(), EncodedTuples::default());
        for change in changes {
            if let Some(old) = change.old {
                current.push_encoded(&Value::String(ArcStr::from(old)), change.id, &mut removes);
            }
            if let Some(new) = change.new {
                current.push_encoded(&Value::String(ArcStr::from(new)), change.id, &mut adds);
            }
        }
        let analysis = started.elapsed();
        let started = Instant::now();
        let mut fork = (*current).clone();
        if !removes.is_empty() {
            fork.remove_encoded(&removes);
        }
        if !adds.is_empty() {
            fork.add_encoded(&adds);
        }
        drop((removes, adds));
        let old = self.published.swap(Arc::new(fork));
        drop(current);
        drop(old);
        Cost {
            analysis,
            apply: started.elapsed(),
        }
    }

    fn search(
        &self,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64> {
        let index = self.published.load_full();
        let columns = [Column {
            attr: &self.attribute,
            index: &index,
        }];
        let hits = match mode {
            Mode::Plain => tree_search(&columns, &query.text),
            Mode::Alternate => spike_search_no_slop(&columns, &query.text),
        }
        .expect("the query parses");
        hits.into_iter().map(|(doc, _)| doc).collect()
    }

    fn documents(&self) -> u64 {
        self.published.load().docs()
    }

    fn state(&self) -> String {
        let index = self.published.load_full();
        let (leaves, bytes, levels) = index.spike_shape();
        format!(
            "{leaves} leaves, {:.0} bytes per leaf, branch levels from the root (nodes, children): {levels:?}",
            bytes as f64 / leaves.max(1) as f64
        )
    }
}

#[derive(Clone, Debug)]
struct Event {
    /// `None` for a seal.
    reason: Option<MergeReason>,
    output_documents: u64,
    off_lock: u64,
    held: u64,
}

struct SegmentSide {
    store: Arc<Store<Hybrid>>,
    analyzer: Arc<TextConfig>,
    policy: Tiered,
    stop: Arc<AtomicBool>,
    events: Arc<Mutex<Vec<Event>>>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

fn candidates_of(version: &Version<Hybrid>) -> Vec<MergeCandidate> {
    version
        .containers
        .iter()
        .filter_map(|container| match &container.data {
            ContainerData::Sealed(segment) => Some(MergeCandidate {
                container: container.id,
                documents: segment.document_ids().len() as u64,
                live_documents: container.live_documents,
            }),
            ContainerData::Frozen(_) => None,
        })
        .collect()
}

fn frozen_of(version: &Version<Hybrid>) -> usize {
    version
        .containers
        .iter()
        .filter(|container| matches!(container.data, ContainerData::Frozen(_)))
        .count()
}

impl SegmentSide {
    /// A store over `initial` (one sealed segment, or empty) with one sealer and `mergers`
    /// merger threads running the size-tiered policy, as P4's step 3.
    fn new(
        initial: &[(u64, Arc<Doc>)],
        seal_tokens: usize,
        seal_documents: f64,
        k: usize,
        mergers: usize,
    ) -> Self {
        let policy = Tiered {
            k,
            floor_documents: ((seal_documents / (k as f64).sqrt()).round() as u64).max(1),
            dead_percent: 50,
        };
        let store = Arc::new(
            Store::<Hybrid>::new(initial, seal_tokens, HomeUpdate::Alias)
                .with_rebase(RebaseStrategy::ReplayChanges),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let events: Arc<Mutex<Vec<Event>>> = Arc::default();
        let mut threads = Vec::new();
        {
            let (store, stop, events) = (store.clone(), stop.clone(), events.clone());
            threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Some(job) = store.next_seal_job() else {
                        std::thread::sleep(Duration::from_micros(500));
                        continue;
                    };
                    let started = Instant::now();
                    let result = job.run();
                    let off_lock = started.elapsed().as_nanos() as u64;
                    let MaintenanceResult::Sealed { segment, .. } = &result else {
                        unreachable!()
                    };
                    let output_documents = segment.document_ids().len() as u64;
                    let held = store.commit_maintenance(result);
                    events.lock().unwrap().push(Event {
                        reason: None,
                        output_documents,
                        off_lock,
                        held: held.as_nanos() as u64,
                    });
                }
            }));
        }
        for _ in 0..mergers {
            let (store, stop, events) = (store.clone(), stop.clone(), events.clone());
            threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let mut chosen = None;
                    let job = store.next_merge_job(|candidates| match policy.select(candidates) {
                        Some((reason, containers)) => {
                            chosen = Some(reason);
                            containers
                        }
                        None => Vec::new(),
                    });
                    let Some(job) = job else {
                        std::thread::sleep(Duration::from_millis(1));
                        continue;
                    };
                    debug_assert!(matches!(job, MaintenanceJob::Merge { .. }));
                    let started = Instant::now();
                    let result = job.run();
                    let off_lock = started.elapsed().as_nanos() as u64;
                    let MaintenanceResult::Merged { output, .. } = &result else {
                        unreachable!()
                    };
                    let output_documents =
                        output.as_ref().map_or(0, |(_, s)| s.document_ids().len() as u64);
                    let held = store.commit_maintenance(result);
                    events.lock().unwrap().push(Event {
                        reason: chosen,
                        output_documents,
                        off_lock,
                        held: held.as_nanos() as u64,
                    });
                }
            }));
        }
        Self {
            store,
            analyzer: config(),
            policy,
            stop,
            events,
            threads: Mutex::new(threads),
        }
    }

    fn sealed(&self) -> usize {
        candidates_of(&self.store.snapshot()).len()
    }
}

impl Drop for SegmentSide {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for thread in self.threads.lock().unwrap().drain(..) {
            let _ = thread.join();
        }
    }
}

impl Side for SegmentSide {
    fn name(&self) -> String {
        format!("segments-k{}", self.policy.k)
    }

    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost {
        let started = Instant::now();
        let analyzer = &self.analyzer.analyzer;
        let documents: Vec<(u64, Option<Arc<Doc>>)> = changes
            .iter()
            .map(|change| (change.id, change.new.and_then(|text| doc_of(analyzer, text))))
            .collect();
        let analysis = started.elapsed();
        let started = Instant::now();
        let mut transaction = self.store.begin();
        for (id, document) in documents {
            transaction.apply(id, document);
        }
        self.store.commit(transaction);
        Cost {
            analysis,
            apply: started.elapsed(),
        }
    }

    fn search(
        &self,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64> {
        let version = self.store.snapshot();
        segment_search(
            &version,
            &query.segment,
            mode == Mode::Alternate,
            imbl_terms_with_prefix,
        )
        .into_iter()
        .map(|(doc, _)| doc)
        .collect()
    }

    fn documents(&self) -> u64 {
        self.store.snapshot().live_documents
    }

    fn rest(&self) {
        loop {
            let version = self.store.snapshot();
            if frozen_of(&version) == 0
                && self.store.in_flight() == 0
                && self.policy.select(&candidates_of(&self.store.snapshot())).is_none()
                && self.store.in_flight() == 0
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn state(&self) -> String {
        let version = self.store.snapshot();
        let candidates = candidates_of(&version);
        let mut levels: BTreeMap<u32, usize> = BTreeMap::new();
        for candidate in &candidates {
            *levels.entry(self.policy.level(candidate.live_documents)).or_default() += 1;
        }
        let held: u64 = candidates.iter().map(|c| c.documents).sum();
        let alive: u64 = candidates.iter().map(|c| c.live_documents).sum();
        format!(
            "{} sealed segments (by level {levels:?}), {} frozen heads, {} documents in the head, {} dead in segments ({:.1}%), {} aliases",
            candidates.len(),
            frozen_of(&version),
            version.head.documents,
            held - alive,
            (held - alive) as f64 * 100.0 / held.max(1) as f64,
            version.aliases.len(),
        )
    }
}

// ---- the shared workload -----------------------------------------------------------------------

/// The live documents and the text each holds, and a deterministic stream of changes over them.
/// The stream depends only on the seed, never on the side it is applied to.
struct Workload<'t> {
    lines: &'t [String],
    /// Line of each document id, `u32::MAX` when it holds none.
    line_of: Vec<u32>,
    live: Vec<u64>,
    slot_of: Vec<u32>,
    next_id: u64,
    next_line: usize,
    rng: Rng,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Create,
    Update,
    Delete,
}

impl<'t> Workload<'t> {
    fn new(
        lines: &'t [String],
        capacity: usize,
        seed: u64,
    ) -> Self {
        Self {
            lines,
            line_of: vec![u32::MAX; capacity],
            live: Vec::with_capacity(capacity),
            slot_of: vec![u32::MAX; capacity],
            next_id: 0,
            next_line: 0,
            rng: Rng(seed),
        }
    }

    fn fresh_line(&mut self) -> u32 {
        let line = self.next_line % self.lines.len();
        self.next_line += 1;
        line as u32
    }

    /// `count` changes of `kind` on distinct documents, applied to the bookkeeping.
    fn changes(
        &mut self,
        kind: Kind,
        count: usize,
    ) -> Vec<Change<'t>> {
        let lines = self.lines;
        let mut out = Vec::with_capacity(count);
        let mut taken: HashSet<u64> = HashSet::new();
        for _ in 0..count {
            match kind {
                Kind::Create => {
                    let id = self.next_id;
                    self.next_id += 1;
                    let line = self.fresh_line();
                    self.line_of[id as usize] = line;
                    self.slot_of[id as usize] = self.live.len() as u32;
                    self.live.push(id);
                    out.push(Change {
                        id,
                        old: None,
                        new: Some(lines[line as usize].as_str()),
                    });
                }
                Kind::Update | Kind::Delete => {
                    let id = loop {
                        let id = self.live[self.rng.below(self.live.len() as u64) as usize];
                        if taken.insert(id) {
                            break id;
                        }
                    };
                    let old = self.line_of[id as usize];
                    let new = if kind == Kind::Update {
                        let line = self.fresh_line();
                        self.line_of[id as usize] = line;
                        Some(lines[line as usize].as_str())
                    } else {
                        self.line_of[id as usize] = u32::MAX;
                        let slot = self.slot_of[id as usize] as usize;
                        let last = self.live.pop().expect("live");
                        if last != id {
                            self.live[slot] = last;
                            self.slot_of[last as usize] = slot as u32;
                        }
                        self.slot_of[id as usize] = u32::MAX;
                        None
                    };
                    out.push(Change {
                        id,
                        old: Some(lines[old as usize].as_str()),
                        new,
                    });
                }
            }
        }
        out
    }

    /// The hit set of `query` by scanning every live document.
    fn scan(
        &self,
        analyzer: &Analyzer,
        models: &HashMap<u32, ModelDoc>,
        query: &QuerySpec,
    ) -> Vec<u64> {
        let mut hits: Vec<u64> = self
            .live
            .iter()
            .copied()
            .filter(|&id| model_matches(analyzer, &models[&self.line_of[id as usize]], &query.model))
            .collect();
        hits.sort_unstable();
        hits
    }
}

fn percentile(
    sorted: &[u64],
    p: f64,
) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// `p50 / p99 / max` in microseconds.
fn summary(nanoseconds: &mut Vec<u64>) -> String {
    nanoseconds.sort_unstable();
    format!(
        "p50 {:.1} p99 {:.1} max {:.1} mean {:.1}",
        percentile(nanoseconds, 0.5) as f64 / 1e3,
        percentile(nanoseconds, 0.99) as f64 / 1e3,
        nanoseconds.last().copied().unwrap_or(0) as f64 / 1e3,
        nanoseconds.iter().sum::<u64>() as f64 / nanoseconds.len().max(1) as f64 / 1e3,
    )
}

fn hash_ids(ids: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for id in ids {
        for b in id.to_le_bytes() {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash
}

// ---- correctness, before any timing ------------------------------------------------------------

/// The fixed tree against the tree as built: the same changes to both, and the same tuples in
/// both after every stage, down to an empty tree.
#[test]
#[ignore = "spike: needs FTB_CORPUS"]
fn ftp5_tree_fixed_matches_as_built() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let lines = load_lines(documents * 3);
    let (as_built, fixed) = (TreeSide::new(), TreeSide::new());
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let stage = |workload: &mut Workload<'_>, name: &str, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            spike_set_fixed(false);
            as_built.commit(&changes);
            spike_set_fixed(true);
            fixed.commit(&changes);
        }
        let (left, right) = (as_built.tuples(), fixed.tuples());
        assert_eq!(left.len(), right.len(), "{name}: tuple count");
        assert!(left == right, "{name}: tuples differ");
        assert_eq!(as_built.documents(), fixed.documents(), "{name}: document count");
        assert_eq!(as_built.documents(), workload.live.len() as u64, "{name}: live documents");
        println!(
            "P5FIX {name}: {} documents, {} tuples identical\n   as built: {}\n   fixed:    {}",
            fixed.documents(),
            left.len(),
            as_built.state(),
            fixed.state()
        );
    };
    stage(&mut workload, "bulk 5000 per commit", Kind::Create, documents / 5000, 5000);
    stage(&mut workload, "create x1", Kind::Create, 3000, 1);
    stage(&mut workload, "create x100", Kind::Create, 30, 100);
    stage(&mut workload, "update x1", Kind::Update, 3000, 1);
    stage(&mut workload, "update x100", Kind::Update, 30, 100);
    stage(&mut workload, "delete x1", Kind::Delete, 3000, 1);
    stage(&mut workload, "delete x100", Kind::Delete, 30, 100);
    let rest = workload.live.len();
    stage(&mut workload, "delete half, 1000 per commit", Kind::Delete, rest / 2000, 1000);
    let rest = workload.live.len();
    stage(&mut workload, "delete the rest x7", Kind::Delete, rest / 7, 7);
    let rest = workload.live.len();
    stage(&mut workload, "delete the remainder", Kind::Delete, 1, rest);
    assert!(fixed.published.load().is_empty() && as_built.published.load().is_empty());
    spike_set_fixed(false);
}

/// Side A (fixed), side B and a scan of the documents give the same hit set for every query of
/// a fixed set, after creates, after updates and after deletes; side B is checked with its
/// maintenance mid-flight and again at rest. A phrase hit set is its phrase matches.
#[test]
#[ignore = "spike: needs FTB_CORPUS"]
fn ftp5_agree() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    spike_set_fixed(true);
    let tree = TreeSide::new();
    // Small heads, so the index goes through many seals and several levels of merges.
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 4096) as usize;
    let k = env_u64("FTP_K", 4) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, k, 2);
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let mut compared = 0u64;
    let mut check = |name: &str, workload: &Workload<'_>, at_rest: bool| {
        if at_rest {
            segments.rest();
        }
        assert_eq!(tree.documents(), workload.live.len() as u64, "{name}: tree documents");
        assert_eq!(segments.documents(), workload.live.len() as u64, "{name}: segment documents");
        let mut by_shape: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for query in &queries {
            let expected = workload.scan(analyzer, &models, query);
            for mode in [Mode::Plain, Mode::Alternate] {
                let from_tree = tree.search(query, mode);
                assert!(
                    from_tree == expected,
                    "{name}: tree {mode:?} differs from the scan on {:?}: {} against {}",
                    query.model,
                    from_tree.len(),
                    expected.len()
                );
                let from_segments = segments.search(query, mode);
                assert!(
                    from_segments == expected,
                    "{name}: segments {mode:?} differ from the scan on {:?}: {} against {}",
                    query.model,
                    from_segments.len(),
                    expected.len()
                );
            }
            compared += expected.len() as u64;
            let entry = by_shape.entry(query.shape).or_default();
            entry.0 += 1;
            entry.1 += expected.len();
        }
        println!(
            "P5AGREE {name} ({}): {} live documents, {} queries, hit sets identical (tree with and without slop, segments with and without scores, scan); queries and hits by shape {by_shape:?}\n   segments: {}",
            if at_rest { "at rest" } else { "maintenance running" },
            workload.live.len(),
            queries.len(),
            segments.state()
        );
    };
    let run = |workload: &mut Workload<'_>, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            tree.commit(&changes);
            segments.commit(&changes);
        }
    };
    run(&mut workload, Kind::Create, documents / 2, 1);
    run(&mut workload, Kind::Create, documents / 200, 100);
    check("after creates", &workload, false);
    check("after creates", &workload, true);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 400, 100);
    check("after updates", &workload, false);
    check("after updates", &workload, true);
    run(&mut workload, Kind::Delete, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 400, 100);
    check("after deletes", &workload, false);
    check("after deletes", &workload, true);
    // And again after more of everything, so merged segments carry deletes of every kind.
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload, false);
    check("after a second round", &workload, true);
    let events = segments.events.lock().unwrap();
    println!(
        "P5AGREE {} hits compared in all; segment side ran {} seals and {} merges",
        compared,
        events.iter().filter(|e| e.reason.is_none()).count(),
        events.iter().filter(|e| e.reason.is_some()).count()
    );
    drop(events);
    spike_set_fixed(false);
}

// ---- measurement ---------------------------------------------------------------------------------

/// The highest `live()` seen since the last reset, sampled every 250 microseconds.
struct Peak {
    highest: Arc<AtomicIsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Peak {
    fn start() -> Self {
        let highest = Arc::new(AtomicIsize::new(live()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (highest, stop) = (highest.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    highest.fetch_max(live(), Ordering::Relaxed);
                    std::thread::sleep(Duration::from_micros(250));
                }
            })
        };
        Self {
            highest,
            stop,
            thread: Some(thread),
        }
    }

    fn reset(&self) {
        self.highest.store(live(), Ordering::Relaxed);
    }

    fn get(&self) -> isize {
        self.highest.fetch_max(live(), Ordering::Relaxed).max(live())
    }
}

impl Drop for Peak {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Run<'a> {
    side: &'a dyn Side,
    baseline: isize,
    peak: &'a Peak,
}

impl Run<'_> {
    fn memory_line(
        &self,
        before: isize,
    ) -> String {
        let documents = self.side.documents().max(1) as f64;
        let peak = self.peak.get();
        self.side.rest();
        let now = live();
        format!(
            "memory: at rest {:.0} B/doc ({:.1} MB), peak in phase {:.0} B/doc ({:.1} MB; {:.1} MB above the phase's start)",
            (now - self.baseline) as f64 / documents,
            (now - self.baseline) as f64 / 1e6,
            (peak - self.baseline) as f64 / documents,
            (peak - self.baseline) as f64 / 1e6,
            (peak - before) as f64 / 1e6,
        )
    }

    /// `commits` commits of `per_commit` changes of `kind`, timed one by one.
    fn write_phase(
        &self,
        workload: &mut Workload<'_>,
        label: &str,
        kind: Kind,
        commits: usize,
        per_commit: usize,
    ) {
        let name = self.side.name();
        self.side.rest();
        self.peak.reset();
        let before = live();
        let (mut apply, mut total, mut analysis) =
            (Vec::with_capacity(commits), Vec::with_capacity(commits), Duration::ZERO);
        let started = Instant::now();
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            let cost = self.side.commit(&changes);
            apply.push(cost.apply.as_nanos() as u64);
            total.push((cost.apply + cost.analysis).as_nanos() as u64);
            analysis += cost.analysis;
        }
        let wall = started.elapsed();
        let in_flight = self.side.state();
        let applied: u64 = apply.iter().sum();
        let documents = (commits * per_commit) as f64;
        println!(
            "P5W side={name} phase={label} commits={commits} docs_per_commit={per_commit}\n   apply per commit, us: {}\n   apply + analysis per commit, us: {}\n   per document: apply {:.1} us, analysis {:.1} us; wall {:.2} s, {:.0} documents/s\n   {}\n   state when the writer stopped: {in_flight}\n   state at rest: {}",
            summary(&mut apply),
            summary(&mut total),
            applied as f64 / 1e3 / documents,
            analysis.as_nanos() as f64 / 1e3 / documents,
            wall.as_secs_f64(),
            documents / wall.as_secs_f64(),
            self.memory_line(before),
            self.side.state(),
        );
    }

    /// Every query `rounds` times on each of `threads` threads, per shape and mode. With
    /// `until`, the threads keep going round until it is set (and do at least one round).
    fn query_phase(
        &self,
        queries: &[QuerySpec],
        label: &str,
        rounds: usize,
        threads: usize,
        until: Option<&AtomicBool>,
    ) {
        let name = self.side.name();
        let side = self.side;
        let started = Instant::now();
        // (shape, mode) -> latencies; shape -> hits of each query
        type Samples = BTreeMap<(usize, usize), Vec<u64>>;
        let results: Vec<(Samples, BTreeMap<usize, Vec<u64>>, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(move || {
                        let mut samples = Samples::new();
                        let mut hits: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
                        let mut round = 0;
                        loop {
                            for (m, mode) in [Mode::Plain, Mode::Alternate].into_iter().enumerate() {
                                for query in queries {
                                    let shape = SHAPES.iter().position(|s| *s == query.shape).unwrap();
                                    let clock = Instant::now();
                                    let found = side.search(query, mode);
                                    samples
                                        .entry((shape, m))
                                        .or_default()
                                        .push(clock.elapsed().as_nanos() as u64);
                                    if round == 0 && m == 0 {
                                        hits.entry(shape).or_default().push(found.len() as u64);
                                    }
                                }
                            }
                            round += 1;
                            let done = match until {
                                Some(flag) => flag.load(Ordering::Relaxed),
                                None => round >= rounds,
                            };
                            if done {
                                break;
                            }
                        }
                        (samples, hits, round)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall = started.elapsed();
        let rounds_done: usize = results.iter().map(|r| r.2).sum();
        println!(
            "P5Q side={name} stage={label} reader_threads={threads} rounds={rounds_done} wall={:.2}s state: {}",
            wall.as_secs_f64(),
            self.side.state()
        );
        let modes = if name.starts_with("tree") {
            ["scored with slop (as built)", "scored, no slop pass"]
        } else {
            ["hit set only", "scored tf-idf, no slop"]
        };
        for (shape, shape_name) in SHAPES.iter().enumerate() {
            let mut hits: Vec<u64> = results[0].1.get(&shape).cloned().unwrap_or_default();
            hits.sort_unstable();
            for (m, mode_name) in modes.iter().enumerate() {
                let mut pooled: Vec<u64> = results
                    .iter()
                    .flat_map(|r| r.0.get(&(shape, m)).cloned().unwrap_or_default())
                    .collect();
                let samples = pooled.len();
                println!(
                    "P5Q   side={name} stage={label} threads={threads} shape={shape_name} mode=\"{mode_name}\" us: {} samples={samples} hits_p50={} hits_max={}",
                    summary(&mut pooled),
                    percentile(&hits, 0.5),
                    hits.last().copied().unwrap_or(0),
                );
            }
        }
    }

    /// One writer doing single-document updates while `readers` threads run the query set.
    fn concurrent_phase(
        &self,
        workload: &mut Workload<'_>,
        queries: &[QuerySpec],
        commits: usize,
        readers: usize,
    ) {
        let name = self.side.name();
        self.side.rest();
        self.peak.reset();
        let before = live();
        let done = AtomicBool::new(false);
        let label = format!("while-writing-{readers}r");
        let mut apply = Vec::with_capacity(commits);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| self.query_phase(queries, &label, 1, readers, Some(&done)));
            // Let the readers get going before the writer starts.
            std::thread::sleep(Duration::from_millis(200));
            let started = Instant::now();
            for _ in 0..commits {
                let changes = workload.changes(Kind::Update, 1);
                apply.push(self.side.commit(&changes).apply.as_nanos() as u64);
            }
            let wall = started.elapsed();
            done.store(true, Ordering::Relaxed);
            reader.join().unwrap();
            println!(
                "P5C side={name} writer with {readers} reader threads: {commits} single-document updates in {:.2} s; apply per commit, us: {}\n   {}",
                wall.as_secs_f64(),
                summary(&mut apply),
                self.memory_line(before),
            );
        });
    }

    fn digests(
        &self,
        queries: &[QuerySpec],
        label: &str,
    ) {
        let name = self.side.name();
        self.side.rest();
        let mut all = 0xcbf2_9ce4_8422_2325u64;
        let mut hits = 0u64;
        for (i, query) in queries.iter().enumerate() {
            let found = self.side.search(query, Mode::Plain);
            let hash = hash_ids(&found);
            all = (all ^ hash).wrapping_mul(0x0000_0100_0000_01B3);
            hits += found.len() as u64;
            // Side-independent lines: `diff` them between runs.
            println!("P5DIGEST {label} {} {i} {} {hash:016x}", query.shape, found.len());
        }
        println!(
            "P5SUM side={name} stage={label} documents={} queries={} hits={hits} digest={all:016x}",
            self.side.documents(),
            queries.len()
        );
    }
}

fn event_report(
    side: &SegmentSide,
    label: &str,
    from: usize,
) -> usize {
    let events = side.events.lock().unwrap();
    let mut by_kind: BTreeMap<String, Vec<&Event>> = BTreeMap::new();
    for event in &events[from..] {
        let kind = match event.reason {
            None => "seal".to_owned(),
            Some(MergeReason::Level(level)) => format!("merge L{level}"),
            Some(MergeReason::Dead) => "rewrite (dead)".to_owned(),
        };
        by_kind.entry(kind).or_default().push(event);
    }
    for (kind, list) in by_kind {
        let mut documents: Vec<u64> = list.iter().map(|e| e.output_documents).collect();
        let mut off_lock: Vec<u64> = list.iter().map(|e| e.off_lock).collect();
        let mut held: Vec<u64> = list.iter().map(|e| e.held).collect();
        documents.sort_unstable();
        off_lock.sort_unstable();
        held.sort_unstable();
        println!(
            "P5M side={} {label} {kind}: {} jobs, documents out p50 {} max {}, off the lock ms p50 {:.1} max {:.1}, commit lock held us p50 {:.1} p99 {:.1} max {:.1}",
            side.name(),
            list.len(),
            percentile(&documents, 0.5),
            documents.last().unwrap(),
            percentile(&off_lock, 0.5) as f64 / 1e6,
            *off_lock.last().unwrap() as f64 / 1e6,
            percentile(&held, 0.5) as f64 / 1e3,
            percentile(&held, 0.99) as f64 / 1e3,
            *held.last().unwrap() as f64 / 1e3,
        );
    }
    events.len()
}

/// `FTP_SIDE=tree-asbuilt|tree-fixed|seg`; the same documents, the same changes and the same
/// queries whatever the side (`FTP_SEED`).
#[test]
#[ignore = "spike: needs FTB_CORPUS"]
fn ftp5_measure() {
    let documents = env_u64("FTB_DOCS", 1_000_000) as usize;
    let ops = env_u64("FTP_OPS", 20_000) as usize;
    let batches = env_u64("FTP_BATCHES", 300) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let rounds = env_u64("FTP_ROUNDS", 3) as usize;
    let concurrent = env_u64("FTP_CONCURRENT", 5_000) as usize;
    let seed = env_u64("FTP_SEED", 7);
    let side_name = std::env::var("FTP_SIDE").expect("FTP_SIDE=tree-asbuilt|tree-fixed|seg");
    let k = env_u64("FTP_K", 4) as usize;
    let lines = load_lines(documents + 400_000);
    assert!(lines.len() > documents, "the corpus holds a pool after the base documents");
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    // The base documents, then every create and update takes the next line of the pool.
    let needed = 2 * (ops + batches * 100) + 3 * concurrent + 16;
    assert!(lines.len() - documents >= needed, "pool too small");
    let mut workload = Workload::new(&lines, documents + needed, seed);
    let sample: usize =
        lines[..2000.min(documents)].iter().map(|line| analyzer.tokens(line).len()).sum();
    let seal_documents = SEAL_TOKENS as f64 / (sample as f64 / 2000.0);
    println!(
        "P5 side={side_name} documents={documents} ops={ops} batches={batches}x100 queries={}x{rounds} seed={seed} tree fan-out {TEXT_FANOUT}; about {seal_documents:.0} documents per seal",
        queries.len()
    );

    let peak = Peak::start();
    let baseline = live();
    let mut tree: Option<TreeSide> = None;
    let mut segments: Option<SegmentSide> = None;
    match side_name.as_str() {
        "tree-asbuilt" | "tree-fixed" => {
            spike_set_fixed(side_name == "tree-fixed");
            tree = Some(TreeSide::new());
        }
        "seg" => {
            // Item 2, the bulk build, on a store of its own: one sealed segment.
            let clock = Instant::now();
            let analysed: Vec<(u64, Arc<Doc>)> = lines[..documents]
                .iter()
                .enumerate()
                .filter_map(|(id, line)| Some((id as u64, doc_of(analyzer, line)?)))
                .collect();
            let analysis = clock.elapsed();
            let clock = Instant::now();
            let bulk = Store::<Hybrid>::new(&analysed, SEAL_TOKENS, HomeUpdate::Alias);
            let build = clock.elapsed();
            let with_documents = peak.get();
            drop(analysed);
            println!(
                "P5B side=segments bulk build of {documents} documents as one segment: analysis {:.2} s, build {:.2} s; at rest {:.0} B/doc ({:.1} MB), peak with the analysed documents alive {:.1} MB",
                analysis.as_secs_f64(),
                build.as_secs_f64(),
                (live() - baseline) as f64 / documents as f64,
                (live() - baseline) as f64 / 1e6,
                (with_documents - baseline) as f64 / 1e6,
            );
            drop(bulk);
            segments = Some(SegmentSide::new(&[], SEAL_TOKENS, seal_documents, k, 2));
        }
        other => panic!("FTP_SIDE={other}"),
    }
    let (tree, segments) = (tree, segments);
    let side: &dyn Side = match (&tree, &segments) {
        (Some(tree), _) => tree,
        (_, Some(segments)) => segments,
        _ => unreachable!(),
    };
    let run = Run {
        side,
        baseline,
        peak: &peak,
    };
    // Reach the base documents: the tree in 5000-document commits (the engine's online build),
    // the segment store one document per commit with maintenance running (P4's ingest).
    if side_name == "seg" {
        run.write_phase(&mut workload, "ingest-x1", Kind::Create, documents, 1);
    } else {
        run.write_phase(&mut workload, "bulk-build-x5000", Kind::Create, documents / 5000, 5000);
    }
    let mut seen = 0;
    if let Some(segments) = &segments {
        seen = event_report(segments, "ingest", seen);
    }
    run.digests(&queries, "base");
    run.query_phase(&queries, "at-rest-base", rounds, 1, None);
    run.query_phase(&queries, "at-rest-base", rounds, 4, None);
    run.write_phase(&mut workload, "create-x1", Kind::Create, ops, 1);
    run.write_phase(&mut workload, "update-x1", Kind::Update, ops, 1);
    run.write_phase(&mut workload, "delete-x1", Kind::Delete, ops, 1);
    run.write_phase(&mut workload, "create-x100", Kind::Create, batches, 100);
    run.write_phase(&mut workload, "update-x100", Kind::Update, batches, 100);
    run.write_phase(&mut workload, "delete-x100", Kind::Delete, batches, 100);
    run.query_phase(&queries, "at-rest-after-writes", rounds, 1, None);
    run.concurrent_phase(&mut workload, &queries, concurrent, 1);
    run.concurrent_phase(&mut workload, &queries, concurrent, 4);
    run.digests(&queries, "final");
    if let Some(segments) = &segments {
        event_report(segments, "after ingest", seen);
        let metrics = &segments.store.metrics;
        println!(
            "P5M side={} writer commits {}, rebased {}, longest rebase {:.1} us, longest commit-lock hold by maintenance {:.1} us, slow fork drops {}",
            segments.name(),
            metrics.writer_commits.load(Ordering::Relaxed),
            metrics.rebased_commits.load(Ordering::Relaxed),
            metrics.longest_rebase.load(Ordering::Relaxed) as f64 / 1e3,
            metrics.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
            metrics.slow_fork_drops.load(Ordering::Relaxed),
        );
    }
    if let Some(tree) = &tree {
        let (count, hash) = tree.content_digest();
        println!("P5CONTENT tuples={count} digest={hash:016x}");
    }
    println!("P5 side={} done: {}", side.name(), side.state());
    spike_set_fixed(false);
}
