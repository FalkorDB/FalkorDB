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
use std::sync::atomic::{AtomicU64, AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use arcstr::ArcStr;

use super::analysis::{FastAnalysis, Fault, WordCache};
use super::dictionary;
use super::segment::{Row, Segment};
use super::backends::{Hybrid, PH_LENGTHS, PHASES, PROF, prof_since};
use super::counting::{live, uncounted};
use super::maintenance::{
    ContainerData, HomeUpdate, REMAP_LOOKUPS, REMAP_STEPS, spike_map_remap, spike_set_map_remap, MAP_OFF_LOCK_COUNTERS, spike_map_off_lock, spike_set_map_off_lock, spike_set_map_under_lock_max, spike_set_map_rewrite_pause, MAP_REWRITES, MAP_REWRITE_NANOSECONDS, MaintenanceJob, spike_delta_terms, spike_set_delta_terms, MaintenanceResult, MergeCandidate, MergeReason,
    RebaseStrategy, Store, Tiered, Version, CAP_GATE, CAP_LOCK, CommitTimeline, MAP_CAP_COUNTERS,
    spike_set_map_cap_action, spike_set_map_catch_up_delay, spike_set_map_rounds_max,
};
use super::buffered::{BufStore, IDS_ENTITY, IDS_LAZY, MergeEvent, Prepared};
use super::backends::DocsOps;
use super::query::{Query, imbl_terms_with_prefix, search as segment_search};
use super::reader::{
    PRICE_NO_ENTITY, PRICE_NO_LENGTH, PRICE_NO_NORM, bm25_idf, bm25_term, spike_bm25, spike_set_bm25, spike_set_pricing, Want, search_segments, search_tree, search_tree_with, spike_set_merge_runs, top_by_score, tree_df,
};
use super::segment::{spike_blocked, spike_set_blocked};
use super::{DeleteSet, Doc, DocTerm, Lengths, spike_set_slots, spike_slots};
use crate::index::falkordb::data_structures::cow_btree::{spike_fixed, spike_set_fixed};
use crate::index::falkordb::text::analyzer::{Analyzer, IndexedTerms};
use crate::index::falkordb::text::query::{Column, search as tree_search, spike_search_no_slop};
use crate::index::falkordb::text::{
    SPIKE_STAGED, STEM, TEXT_FANOUT, TextConfig, TextIndex, decode_key, spike_positions,
    spike_set_positions,
};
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
    if spike_positions() == 2 {
        return doc_without_positions(analyzer, text);
    }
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
        doc.terms.push(DocTerm::new(ArcStr::from(term), freq, positions.into_boxed_slice()));
    }
    Some(Arc::new(doc))
}

/// P26: the segment side's analysis, when `FTP_FAST_ANALYSIS=1`; P11's mode without positions
/// keeps its own. `FTP_P26_BREAK=1|2` puts a [`Fault`] in it, which the checks must catch.
fn fast_analysis_from_environment() -> Option<Mutex<FastAnalysis>> {
    (env_u64("FTP_FAST_ANALYSIS", 0) == 1 && spike_positions() != 2)
        .then(|| Mutex::new(FastAnalysis::new(WordCache::SLOTS, fault_from_environment())))
}

fn fault_from_environment() -> Fault {
    match env_u64("FTP_P26_BREAK", 0) {
        0 => Fault::None,
        1 => Fault::DropLastOccurrence,
        2 => Fault::IgnoreWordInSlot,
        other => panic!("FTP_P26_BREAK={other}: 0, 1 or 2"),
    }
}

/// SPIKE P25c: `FTP_ONE_ANALYSIS=1` analyses a text once for both the document the buffered
/// side's head is queried by and the tree's tuples, instead of once for each.
static ONE_ANALYSIS: AtomicBool = AtomicBool::new(false);
/// P25c checks: `FTP_P25C_VERIFY=1` also runs the two analyses and asserts that the one pass
/// gives the same document and the same tuples; `FTP_P25C_BREAK=1` drops the last position
/// tuple of every text in the one pass, which the checks must catch.
static ONE_ANALYSIS_VERIFY: AtomicBool = AtomicBool::new(false);
static ONE_ANALYSIS_BREAK: AtomicBool = AtomicBool::new(false);
pub static ONE_ANALYSIS_VERIFIED: AtomicU64 = AtomicU64::new(0);
pub static KEPT_VERIFIED: AtomicU64 = AtomicU64::new(0);

/// A text column's tuples, sorted: the tuples carry no order of their own (the analysis
/// emits them from hash maps), and the tree sorts them on the way in.
fn text_tuples(tuples: &EncodedTuples) -> Vec<(ArcStr, u64)> {
    use crate::index::falkordb::encode::KeyKind;
    assert!(
        tuples.tags(KeyKind::Tag).is_empty() && tuples.tags(KeyKind::TagArray).is_empty(),
        "a text column emits only text tuples"
    );
    let mut sorted = tuples.tags(KeyKind::Text).clone();
    sorted.sort_unstable();
    sorted
}

/// The document and the tree's tuples of `text` under `id`, from one tokenization and one
/// stemming of each distinct token. Positions must be on (P11's mode 2 keeps its own path).
fn analyse_once(
    configuration: &TextConfig,
    tree: &TextIndex,
    text: &str,
    id: u64,
) -> Option<(Arc<Doc>, Arc<EncodedTuples>)> {
    assert!(!configuration.phonetic, "the one-pass analysis builds no phonetic codes");
    let analyzer = &configuration.analyzer;
    let tokens = analyzer.tokens(text);
    if tokens.is_empty() {
        return None;
    }
    let mut stem_of: HashMap<&str, Option<String>> = HashMap::new();
    let mut by_term: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut terms = IndexedTerms::default();
    for (i, token) in tokens.iter().enumerate() {
        let position = i as u32 + 1;
        let stem = stem_of.entry(token.as_str()).or_insert_with(|| analyzer.indexed_stem(token));
        if let Some(stem) = stem {
            by_term.entry(format!("{STEM}{stem}")).or_default().push(position);
            if configuration.stem {
                *terms.stems.entry(stem.clone()).or_default() += 1;
            }
        }
        by_term.entry(token.clone()).or_default().push(position);
        *terms.exact.entry(token.clone()).or_default() += 1;
    }
    terms.max_freq = terms.exact.values().copied().max().unwrap_or(0);
    let mut doc = Doc {
        terms: Vec::with_capacity(by_term.len()),
        max_freq: 0,
        tokens: tokens.len() as u32,
    };
    for (term, positions) in by_term {
        let freq = positions.len() as u32;
        doc.max_freq = doc.max_freq.max(freq);
        doc.terms.push(DocTerm::new(ArcStr::from(term), freq, positions.into_boxed_slice()));
    }
    if ONE_ANALYSIS_BREAK.load(Ordering::Relaxed) {
        terms.tokens = tokens[..tokens.len() - 1].to_vec();
    } else {
        terms.tokens = tokens;
    }
    let mut tuples = EncodedTuples::default();
    tree.push_encoded_terms(&terms, id, &mut tuples);
    let doc = Arc::new(doc);
    if ONE_ANALYSIS_VERIFY.load(Ordering::Relaxed) {
        let twice = doc_of(analyzer, text).expect("the two analyses find the same tokens");
        assert_eq!(*twice, *doc, "the one-pass document differs from the analysis for the head");
        let mut expected = EncodedTuples::default();
        tree.push_encoded(&Value::String(ArcStr::from(text)), id, &mut expected);
        assert_eq!(text_tuples(&tuples), text_tuples(&expected), "the one-pass tuples differ from the tree's own analysis");
        ONE_ANALYSIS_VERIFIED.fetch_add(1, Ordering::Relaxed);
    }
    Some((doc, Arc::new(tuples)))
}

/// SPIKE P11: [`doc_of`] when no positions are stored. The same terms and frequencies, counted
/// per distinct token instead of collected per occurrence: no token list, no position vectors,
/// and each distinct token is stemmed once (its stem counts as often as the token).
fn doc_without_positions(
    analyzer: &Analyzer,
    text: &str,
) -> Option<Arc<Doc>> {
    let counts = analyzer.token_counts(text);
    if counts.is_empty() {
        return None;
    }
    let mut tokens = 0u32;
    let mut by_term: BTreeMap<String, u32> = BTreeMap::new();
    for (token, count) in counts {
        tokens += count;
        if let Some(stem) = analyzer.indexed_stem(&token) {
            *by_term.entry(format!("{STEM}{stem}")).or_default() += count;
        }
        *by_term.entry(token).or_default() += count;
    }
    let mut doc = Doc {
        terms: Vec::with_capacity(by_term.len()),
        max_freq: 0,
        tokens,
    };
    let empty: Box<[u32]> = Box::new([]);
    for (term, freq) in by_term {
        doc.max_freq = doc.max_freq.max(freq);
        doc.terms.push(DocTerm::new(ArcStr::from(term), freq, empty.clone()));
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
    /// P6. Side A read through the shared cursors: hit set only.
    CursorHits,
    /// P6. Side A read through the shared cursors, scored as the other sides score.
    CursorScored,
    /// P6. Side A as built (slop), then the best [`LIMIT`] by its own score.
    EngineTop,
    /// P6. Scored with the shared formula, the best [`LIMIT`] by score (ties by id). Every match
    /// is still visited.
    TopScore,
    /// P6. The first [`LIMIT`] matches by id, not scored: evaluation stops early.
    First,
}

const LIMIT: usize = 10;

fn ids(hits: Vec<(u64, f64)>) -> Vec<u64> {
    hits.into_iter().map(|(doc, _)| doc).collect()
}

/// SPIKE P24: what the folder has done so far (private heads folded, nanoseconds folding, writer
/// waits and their nanoseconds, the longest wait).
#[derive(Clone, Copy, Default)]
struct FolderTally {
    heads: u64,
    nanoseconds: u64,
    waits: u64,
    wait_nanoseconds: u64,
    longest_wait: u64,
}

macro_rules! folder_tally {
    ($counters:expr) => {
        FolderTally {
            heads: $counters.folded_heads.load(Ordering::Relaxed),
            nanoseconds: $counters.fold_nanoseconds.load(Ordering::Relaxed),
            waits: $counters.writer_waits.load(Ordering::Relaxed),
            wait_nanoseconds: $counters.writer_wait_nanoseconds.load(Ordering::Relaxed),
            longest_wait: $counters.longest_writer_wait.load(Ordering::Relaxed),
        }
    };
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
    /// The modes this side is timed in, with their names in the output.
    fn modes(&self) -> Vec<(Mode, &'static str)>;
    /// [`Side::search`] with the scores, for comparing ranks.
    fn search_scored(
        &self,
        _query: &QuerySpec,
    ) -> Vec<(u64, f64)> {
        Vec::new()
    }
    /// P8: hits come out in document order (the order documents were last indexed), not by id.
    fn in_document_order(&self) -> bool {
        false
    }
    /// P24: the folder's counters, when private heads are on.
    fn folder_tally(&self) -> Option<FolderTally> {
        None
    }
    /// P24: start the longest writer wait again, for one phase.
    fn folder_reset_longest_wait(&self) {}
    /// P14: take the published version and drop it, as a reader does around a query:
    /// nanoseconds for each.
    fn version_probe(&self) -> (u64, u64) {
        (0, 0)
    }
}

/// Time taking a version with `take`, then dropping it.
fn probe<T>(take: impl FnOnce() -> T) -> (u64, u64) {
    let clock = Instant::now();
    let version = take();
    let taken = clock.elapsed().as_nanos() as u64;
    let clock = Instant::now();
    drop(version);
    (taken, clock.elapsed().as_nanos() as u64)
}

/// P9: one published version of the tree side: the tree and, for BM25, its lengths.
#[derive(Clone)]
struct TreeVersion {
    index: TextIndex,
    lengths: Lengths,
}

impl std::ops::Deref for TreeVersion {
    type Target = TextIndex;

    fn deref(&self) -> &TextIndex {
        &self.index
    }
}

impl std::ops::DerefMut for TreeVersion {
    fn deref_mut(&mut self) -> &mut TextIndex {
        &mut self.index
    }
}

struct TreeSide {
    published: ArcSwap<TreeVersion>,
    attribute: ArcStr,
    /// P7: where this tree keeps positions (`spike_set_positions`): 0 as built, 1 inline, 2 none.
    positions: u8,
    /// P7, positions inline only: documents per exact term. A stand-in, kept outside the
    /// timings and the memory count, for the count a page header would give if a posting were
    /// one variable-length value; with one tuple per position the run's count is no use.
    frequencies: RwLock<HashMap<Box<str>, u32>>,
}

impl TreeSide {
    fn new() -> Self {
        Self::with_positions(0)
    }

    fn with_positions(positions: u8) -> Self {
        Self::over(TextIndex::new(config()), positions)
    }

    fn over(
        index: TextIndex,
        positions: u8,
    ) -> Self {
        Self {
            published: ArcSwap::from_pointee(TreeVersion {
                index,
                lengths: Lengths::default(),
            }),
            attribute: ArcStr::from("text"),
            positions,
            frequencies: RwLock::default(),
        }
    }

    /// Positions inline: move the stand-in frequencies by the staged exact-term keys.
    fn count(
        &self,
        tuples: &EncodedTuples,
        by: i64,
    ) {
        uncounted(|| {
            let mut frequencies = self.frequencies.write().unwrap();
            for (key, _) in tuples.tags(crate::index::falkordb::encode::KeyKind::Text) {
                let bytes = key.as_bytes();
                if bytes[0] <= 6 {
                    continue;
                }
                let (term, _, _) = decode_key(bytes).expect("a staged term key");
                let term = std::str::from_utf8(term).expect("a key is UTF-8");
                match frequencies.get_mut(term) {
                    Some(held) => *held = (i64::from(*held) + by) as u32,
                    None => {
                        frequencies.insert(Box::from(term), by as u32);
                    }
                }
            }
        });
    }

    fn frequency(
        &self,
        index: &TextIndex,
        key: &str,
    ) -> u64 {
        if self.positions == 1 && key.as_bytes().first().is_some_and(|&b| b > 6) {
            self.frequencies.read().unwrap().get(key).map_or(0, |&held| u64::from(held))
        } else {
            tree_df(index, key)
        }
    }

    fn by_cursors(
        &self,
        version: &TreeVersion,
        query: &QuerySpec,
        scored: bool,
        want: Want,
    ) -> Vec<(u64, f64)> {
        let index = &version.index;
        search_tree_with(index, &query.segment, scored, want, &|key| self.frequency(index, key), Some(&version.lengths))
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
            "tree-{}-fanout{TEXT_FANOUT}{}{}",
            if spike_fixed() { "fixed" } else { "asbuilt" },
            ["", "-positions-inline", "-no-positions"][self.positions as usize],
            if spike_bm25() { "-bm25" } else { "" }
        )
    }

    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost {
        spike_set_positions(self.positions);
        let started = Instant::now();
        let current = self.published.load_full();
        let (mut removes, mut adds) = (EncodedTuples::default(), EncodedTuples::default());
        let bm25 = spike_bm25();
        let mut lengths = Vec::new();
        for change in changes {
            if let Some(old) = change.old {
                current.push_encoded(&Value::String(ArcStr::from(old)), change.id, &mut removes);
            }
            if let Some(new) = change.new {
                current.push_encoded(&Value::String(ArcStr::from(new)), change.id, &mut adds);
            }
            if bm25 {
                // The engine would count tokens in the analysis pass; the harness tokenizes again.
                let length = change.new.map(|new| current.config().analyzer.tokens(new).len() as u32);
                lengths.push((change.id, length));
            }
        }
        let analysis = started.elapsed();
        if self.positions == 1 {
            self.count(&removes, -1);
            self.count(&adds, 1);
        }
        let started = Instant::now();
        let mut fork = (*current).clone();
        if !removes.is_empty() {
            fork.remove_encoded(&removes);
        }
        if !adds.is_empty() {
            fork.add_encoded(&adds);
        }
        let mut clock = Instant::now();
        for (id, length) in lengths {
            fork.lengths.set(id, length);
        }
        prof_since(PH_LENGTHS, &mut clock);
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
        spike_set_positions(self.positions);
        let index = self.published.load_full();
        let columns = [Column {
            attr: &self.attribute,
            index: &index,
        }];
        // Positions inline: the engine's evaluator does not read that layout, so every mode goes
        // through the cursors.
        let mode = match mode {
            Mode::Plain if self.positions == 1 => Mode::CursorHits,
            Mode::Alternate if self.positions == 1 => Mode::CursorScored,
            Mode::EngineTop if self.positions == 1 => Mode::TopScore,
            mode => mode,
        };
        match mode {
            Mode::Plain => ids(tree_search(&columns, &query.text).expect("the query parses")),
            Mode::Alternate => ids(spike_search_no_slop(&columns, &query.text).expect("the query parses")),
            Mode::EngineTop => {
                ids(top_by_score(tree_search(&columns, &query.text).expect("the query parses"), LIMIT))
            }
            Mode::CursorHits => ids(self.by_cursors(&index, query, false, Want::All)),
            Mode::CursorScored => ids(self.by_cursors(&index, query, true, Want::All)),
            Mode::TopScore => ids(top_by_score(self.by_cursors(&index, query, true, Want::All), LIMIT)),
            Mode::First => ids(self.by_cursors(&index, query, false, Want::First(LIMIT))),
        }
    }

    fn search_scored(
        &self,
        query: &QuerySpec,
    ) -> Vec<(u64, f64)> {
        spike_set_positions(self.positions);
        let index = self.published.load_full();
        self.by_cursors(&index, query, true, Want::All)
    }

    fn modes(&self) -> Vec<(Mode, &'static str)> {
        if self.positions == 1 {
            return vec![
                (Mode::CursorHits, "cursors: hit set only"),
                (Mode::CursorScored, "cursors: scored tf-idf, no slop"),
                (Mode::TopScore, "limit 10 by score"),
                (Mode::First, "limit 10 by id, early stop"),
            ];
        }
        vec![
            (Mode::Plain, "scored with slop (as built)"),
            (Mode::Alternate, "scored, no slop pass"),
            (Mode::CursorHits, "cursors: hit set only"),
            (Mode::CursorScored, "cursors: scored tf-idf, no slop"),
            (Mode::EngineTop, "limit 10 by the engine's score (slop)"),
            (Mode::TopScore, "limit 10 by score"),
            (Mode::First, "limit 10 by id, early stop"),
        ]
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
    /// P10: the merge commit's time before it took the lock for good (the map rewrite and its
    /// catch-up rounds, off the lock), nanoseconds; 0 when the map is rewritten under the lock.
    rewrite: u64,
    /// P11: the bytes of the segment the job wrote (its in-memory image, `heap_bytes`).
    output_bytes: u64,
}

struct SegmentSide {
    store: Arc<Store<Hybrid>>,
    analyzer: Arc<TextConfig>,
    /// P26: the writer's analysis, when `FTP_FAST_ANALYSIS=1` (positions on).
    fast_analysis: Option<Mutex<FastAnalysis>>,
    policy: Tiered,
    stop: Arc<AtomicBool>,
    events: Arc<Mutex<Vec<Event>>>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

fn candidates_of(version: &Version<Hybrid>) -> Vec<MergeCandidate> {
    version
        .containers
        .iter()
        .enumerate()
        .filter_map(|(position, container)| match &container.data {
            ContainerData::Sealed(segment) => Some(MergeCandidate {
                position,
                container: container.id,
                documents: segment.doc_count() as u64,
                live_documents: container.live_documents,
            }),
            ContainerData::Frozen(_) => None,
        })
        .collect()
}

/// The policy's choice: with slots a merge takes neighbours in document order only.
fn select(
    policy: &Tiered,
    candidates: &[MergeCandidate],
) -> Option<(MergeReason, Vec<u32>)> {
    if spike_slots() { policy.select_neighbours(candidates) } else { policy.select(candidates) }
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
                    let output_documents = segment.doc_count() as u64;
                    let output_bytes = segment.heap_bytes() as u64;
                    let (held, settling) = store.commit_seal(result);
                    events.lock().unwrap().push(Event {
                        reason: None,
                        output_documents,
                        output_bytes,
                        off_lock,
                        // P31: the deletes settled with the seal, also off the lock.
                        rewrite: settling.as_nanos() as u64,
                        held: held.as_nanos() as u64,
                    });
                }
            }));
        }
        if super::maintenance::spike_private_heads() > 0 {
            // P16: the folder replays the private heads into the head as soon as there are any.
            assert!(spike_slots(), "P16 on the segments is built for documents addressed by slot");
            let (store, stop) = (store.clone(), stop.clone());
            // Checks only: the folder waits this long before each fold, so private heads pile up.
            let delay = Duration::from_micros(env_u64("FTP_FOLD_DELAY_MICROSECONDS", 0));
            threads.push(
                std::thread::Builder::new()
                    .name("ftspike-folder".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            if !delay.is_zero() && !store.snapshot().pending.is_empty() {
                                std::thread::sleep(delay);
                            }
                            if super::FOLDER_HELD.load(Ordering::SeqCst) || store.fold().is_none() {
                                std::thread::sleep(Duration::from_micros(50));
                            }
                        }
                    })
                    .expect("spawn the folder"),
            );
        }
        if super::settling::spike_settle_counts() {
            // P31: publishes the counts of deletes no seal has settled for the interval.
            let (store, stop) = (store.clone(), stop.clone());
            let look = (super::settling::spike_settle_interval() / 50)
                .clamp(Duration::from_micros(500), Duration::from_millis(20));
            threads.push(
                std::thread::Builder::new()
                    .name("ftspike-settle-timer".into())
                    .spawn(move || {
                        let mut waiting = super::settling::Waiting::default();
                        while !stop.load(Ordering::Relaxed) {
                            store.settle_when_due(&mut waiting);
                            std::thread::sleep(look);
                        }
                    })
                    .expect("spawn the timer"),
            );
        }
        let merge_commit_delay = Duration::from_micros(env_u64("FTP_MERGE_COMMIT_DELAY_MICROSECONDS", 0));
        for _ in 0..mergers {
            let (store, stop, events) = (store.clone(), stop.clone(), events.clone());
            threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let mut chosen = None;
                    let job = store.next_merge_job(|candidates| match select(&policy, candidates) {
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
                    // P24 checks: the job stays out this long, so writers delete in its inputs.
                    if !merge_commit_delay.is_zero() {
                        std::thread::sleep(merge_commit_delay);
                    }
                    let MaintenanceResult::Merged { output, .. } = &result else {
                        unreachable!()
                    };
                    let output_documents =
                        output.as_ref().map_or(0, |(_, s)| s.doc_count() as u64);
                    let output_bytes = output.as_ref().map_or(0, |(_, s)| s.heap_bytes() as u64);
                    let committing = Instant::now();
                    let held = if spike_map_off_lock() {
                        store.commit_merge_map_off_lock(result)
                    } else {
                        store.commit_maintenance(result)
                    };
                    let rewrite = if spike_map_off_lock() {
                        committing.elapsed().saturating_sub(held).as_nanos() as u64
                    } else {
                        0
                    };
                    events.lock().unwrap().push(Event {
                        reason: chosen,
                        output_documents,
                        output_bytes,
                        off_lock,
                        rewrite,
                        held: held.as_nanos() as u64,
                    });
                }
            }));
        }
        Self {
            store,
            analyzer: config(),
            fast_analysis: fast_analysis_from_environment(),
            policy,
            stop,
            events,
            threads: Mutex::new(threads),
        }
    }

    fn sealed(&self) -> usize {
        candidates_of(&self.store.snapshot()).len()
    }

    /// P30, checks: write `changes`, each text with its words the other way round and one more,
    /// and drop the transaction instead of committing it.
    fn abort(
        &self,
        changes: &[Change<'_>],
    ) {
        let mut transaction = self.store.begin();
        for change in changes {
            let text = change.new.map(|text| text.split(' ').rev().chain(["the"]).collect::<Vec<_>>().join(" "));
            let document = text.and_then(|text| doc_of(&self.analyzer.analyzer, &text));
            transaction.apply(change.id, document);
        }
        drop(transaction);
        ABORTED.fetch_add(1, Ordering::Relaxed);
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

impl SegmentSide {
    /// [`Side::search`] in `version`, for checks that take several answers from one version.
    fn search_version(
        &self,
        version: &Version<Hybrid>,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64> {
        let scored = matches!(mode, Mode::Alternate | Mode::TopScore);
        if !spike_blocked() {
            // The P5 stub: no skipping and no early stop; a limit cuts the full result.
            let hits = segment_search(version, &query.segment, scored, imbl_terms_with_prefix);
            return match mode {
                Mode::TopScore => ids(top_by_score(hits, LIMIT)),
                Mode::First => ids(hits).into_iter().take(LIMIT).collect(),
                _ => ids(hits),
            };
        }
        let want = if mode == Mode::First { Want::First(LIMIT) } else { Want::All };
        let hits = search_segments(version, &query.segment, scored, want, imbl_terms_with_prefix);
        if mode == Mode::TopScore { ids(top_by_score(hits, LIMIT)) } else { ids(hits) }
    }
}

impl Side for SegmentSide {
    fn folder_tally(&self) -> Option<FolderTally> {
        (super::maintenance::spike_private_heads() > 0).then(|| folder_tally!(super::maintenance::FOLD_COUNTERS))
    }

    fn folder_reset_longest_wait(&self) {
        super::maintenance::FOLD_COUNTERS.longest_writer_wait.store(0, Ordering::Relaxed);
    }

    fn version_probe(&self) -> (u64, u64) {
        probe(|| self.store.snapshot())
    }

    fn name(&self) -> String {
        format!(
            "segments-{}{}{}{}k{}{}",
            if spike_blocked() { "skip-" } else { "" },
            if spike_delta_terms() { "delta-" } else { "" },
            if spike_slots() { "slots-" } else { "" },
            if spike_map_off_lock() { "maplater-" } else if spike_map_remap() { "remap-" } else { "" },
            self.policy.k,
            if spike_bm25() { "-bm25" } else { "" }
        ) + if spike_positions() == 2 { "-no-positions" } else { "" }
            + ["", "-reclaim", "-reclaim-selective", "-reclaim-batched", "-reclaim-held"][super::spike_reclaim_mode() as usize]
            + &p19_suffix()
            + &match super::maintenance::spike_private_heads() {
                0 => String::new(),
                most => format!("-private{most}"),
            }
            + if self.fast_analysis.is_some() { "-fast-analysis" } else { "" }
    }

    fn modes(&self) -> Vec<(Mode, &'static str)> {
        vec![
            (Mode::Plain, "hit set only"),
            (Mode::Alternate, "scored tf-idf, no slop"),
            (Mode::TopScore, "limit 10 by score"),
            // With slots this is the first 10 in document order: another question, same column.
            (Mode::First, "limit 10 by id, early stop"),
        ]
    }

    fn in_document_order(&self) -> bool {
        spike_slots()
    }

    fn search_scored(
        &self,
        query: &QuerySpec,
    ) -> Vec<(u64, f64)> {
        let version = self.store.snapshot();
        if spike_blocked() {
            search_segments(&version, &query.segment, true, Want::All, imbl_terms_with_prefix)
        } else {
            segment_search(&version, &query.segment, true, imbl_terms_with_prefix)
        }
    }

    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost {
        let abort_every = ABORT_EVERY.load(Ordering::Relaxed);
        if abort_every > 0 && COMMITS_SEEN.fetch_add(1, Ordering::Relaxed) % abort_every == 0 {
            self.abort(changes);
        }
        let started = Instant::now();
        let analyzer = &self.analyzer.analyzer;
        let mut fast_analysis = self.fast_analysis.as_ref().map(|fast| fast.lock().unwrap());
        let documents: Vec<(u64, Option<Arc<Doc>>)> = changes
            .iter()
            .map(|change| {
                let document = change.new.and_then(|text| match &mut fast_analysis {
                    Some(fast) => fast.document(analyzer, text),
                    None => doc_of(analyzer, text),
                });
                (change.id, document)
            })
            .collect();
        drop(fast_analysis);
        let analysis = started.elapsed();
        let started = Instant::now();
        let mut transaction = self.store.begin();
        let begun = started.elapsed();
        for (id, document) in documents {
            transaction.apply(id, document);
        }
        let applied = started.elapsed();
        let published = self.store.commit(transaction);
        // The returned version: the last reference when maintenance has replaced it already.
        let dropping = Instant::now();
        // Replaced already: perhaps by maintenance, and this is its last reference.
        let replaced = !Arc::ptr_eq(&published, &self.store.snapshot());
        super::retire_if(published, replaced);
        let returned_drop = dropping.elapsed().as_nanos() as u64;
        let apply = started.elapsed();
        // P12: keep the slowest commits with what they waited on.
        let timeline = *self.store.timeline.lock().unwrap();
        note_slow_commit(SlowCommit {
            total: apply.as_nanos() as u64,
            begin: begun.as_nanos() as u64,
            apply: (applied - begun).as_nanos() as u64,
            commit: (apply - applied).as_nanos() as u64,
            documents: changes.len(),
            phase: CURRENT_PHASE.lock().unwrap().clone(),
            timeline,
            returned_drop,
        });
        Cost { analysis, apply }
    }

    fn search(
        &self,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64> {
        self.search_version(&self.store.snapshot(), query, mode)
    }

    fn documents(&self) -> u64 {
        self.store.snapshot().live_documents
    }

    fn rest(&self) {
        loop {
            self.store.settle_debt();
            let settling = super::settling::spike_settle_counts();
            if settling && self.store.in_flight() == 0 {
                // At rest the counts are exact without waiting for the timer.
                self.store.settle_now();
            }
            // The version is read once no job is out: a merge that commits after the version was
            // read would leave its counts for another fold unseen.
            let idle = self.store.in_flight() == 0;
            let version = self.store.snapshot();
            if idle
                && frozen_of(&version) == 0
                && version.pending.is_empty()
                && version.df_debt.is_empty()
                && (!settling || version.unsettled() == 0 || super::settling::broken(1))
                && select(&self.policy, &candidates_of(&version)).is_none()
                && self.store.in_flight() == 0
                && Arc::ptr_eq(&version, &self.store.snapshot())
            {
                super::reclaim_settle();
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
            "{} sealed segments (by level {levels:?}), {} frozen heads, {} documents in the head, {} dead in segments ({:.1}%), {} aliases, {} private heads",
            candidates.len(),
            frozen_of(&version),
            version.head.documents,
            held - alive,
            (held - alive) as f64 * 100.0 / held.max(1) as f64,
            version.aliases.len(),
            version.pending.len(),
        )
    }
}

// ---- P6: the buffered tree ------------------------------------------------------------------------

struct BufferedSide {
    store: Arc<BufStore>,
    configuration: Arc<TextConfig>,
    head_tokens: usize,
    /// P8: how documents are named ([`super::buffered::IDS_DOCUMENT`] and the like), and the next
    /// document id.
    ids: u8,
    next_document: AtomicU64,
    stop: Arc<AtomicBool>,
    /// The merger is in a merge, or still retiring what it replaced.
    busy: Arc<AtomicBool>,
    events: Arc<Mutex<Vec<MergeEvent>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// P16: the folder of private heads, when they are on.
    folder: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// P25c: each document's terms, kept by the writer, when `FTP_KEEP_TERMS=1`.
    kept: Mutex<KeptTerms>,
}

/// SPIKE P25c: `FTP_KEEP_TERMS=1` keeps each document's terms and positions on the writer, so
/// an update or a delete rebuilds the old version's document and tree tuples from them instead
/// of analysing the old text again. Needs positions and the one analysis (`FTP_ONE_ANALYSIS=1`).
static KEEP_TERMS: AtomicBool = AtomicBool::new(false);

/// The writer's kept terms: one compact list per entity, over a dictionary of the distinct
/// tokens shared by all of them.
#[derive(Default)]
struct KeptTerms {
    /// Entity -> its list: per distinct token, in token id order, the varints of the id's delta
    /// from the previous one, the frequency, and each position's delta from the previous one.
    lists: HashMap<u64, Box<[u8]>>,
    /// Token -> its id.
    ids: HashMap<ArcStr, u32>,
    /// Per token id: the token, and the index of its stem in `stems` (`u32::MAX`: none).
    tokens: Vec<(ArcStr, u32)>,
    /// Per stem: the stem as the head's document names it (prefixed) and as the tree does.
    stems: Vec<(ArcStr, String)>,
    stem_ids: HashMap<String, u32>,
    /// Bytes of the lists, for the report.
    list_bytes: usize,
}

impl KeptTerms {
    /// The id of `token`, interned with its stem on first sight.
    fn id(
        &mut self,
        token: &str,
        analyzer: &Analyzer,
    ) -> u32 {
        if let Some(&id) = self.ids.get(token) {
            return id;
        }
        let stem = match analyzer.indexed_stem(token) {
            Some(stem) => match self.stem_ids.get(&stem) {
                Some(&index) => index,
                None => {
                    let index = self.stems.len() as u32;
                    self.stems.push((ArcStr::from(format!("{STEM}{stem}")), stem.clone()));
                    self.stem_ids.insert(stem, index);
                    index
                }
            },
            None => u32::MAX,
        };
        let id = self.tokens.len() as u32;
        let token = ArcStr::from(token);
        self.tokens.push((token.clone(), stem));
        self.ids.insert(token, id);
        id
    }

    /// Keep `document`'s exact terms for `entity` (its stems follow from its tokens).
    fn keep(
        &mut self,
        entity: u64,
        document: &Doc,
        analyzer: &Analyzer,
    ) {
        let mut exact: Vec<(u32, &[u32])> = document
            .terms
            .iter()
            .filter(|term| !term.term.starts_with(STEM))
            .map(|term| (self.id(&term.term, analyzer), &*term.positions))
            .collect();
        exact.sort_unstable_by_key(|(id, _)| *id);
        let mut list = Vec::new();
        let mut previous = 0u32;
        for (id, positions) in exact {
            super::segment::put_varint(&mut list, u64::from(id - previous));
            previous = id;
            super::segment::put_varint(&mut list, positions.len() as u64);
            let mut at = 0u32;
            for &position in positions {
                super::segment::put_varint(&mut list, u64::from(position - at));
                at = position;
            }
        }
        self.list_bytes += list.len();
        if let Some(old) = self.lists.insert(entity, list.into_boxed_slice()) {
            self.list_bytes -= old.len();
        }
    }

    fn forget(
        &mut self,
        entity: u64,
    ) {
        if let Some(old) = self.lists.remove(&entity) {
            self.list_bytes -= old.len();
        }
    }

    /// The document and the tree's tuples of `entity`'s kept version, as the analysis of its text
    /// gave them; `None` when nothing is kept for it.
    fn rebuild(
        &self,
        entity: u64,
        configuration: &TextConfig,
        tree: &TextIndex,
    ) -> Option<(Arc<Doc>, Arc<EncodedTuples>)> {
        let list = self.lists.get(&entity)?;
        let mut at = 0;
        let mut id = 0u32;
        let mut by_term: BTreeMap<ArcStr, Vec<u32>> = BTreeMap::new();
        let mut placed: Vec<(u32, u32)> = Vec::new();
        let mut terms = IndexedTerms::default();
        while at < list.len() {
            id += super::segment::get_varint(list, &mut at) as u32;
            let (token, stem) = &self.tokens[id as usize];
            let frequency = super::segment::get_varint(list, &mut at) as u32;
            let mut positions = Vec::with_capacity(frequency as usize);
            let mut position = 0u32;
            for _ in 0..frequency {
                position += super::segment::get_varint(list, &mut at) as u32;
                positions.push(position);
                placed.push((position, id));
            }
            terms.exact.insert(token.to_string(), frequency);
            if *stem != u32::MAX {
                let (prefixed, bare) = &self.stems[*stem as usize];
                by_term.entry(prefixed.clone()).or_default().extend_from_slice(&positions);
                if configuration.stem {
                    *terms.stems.entry(bare.clone()).or_default() += frequency;
                }
            }
            by_term.insert(token.clone(), positions);
        }
        placed.sort_unstable();
        terms.tokens = placed.iter().map(|&(_, id)| self.tokens[id as usize].0.to_string()).collect();
        terms.max_freq = terms.exact.values().copied().max().unwrap_or(0);
        let mut doc = Doc {
            terms: Vec::with_capacity(by_term.len()),
            max_freq: 0,
            tokens: placed.len() as u32,
        };
        for (term, mut positions) in by_term {
            positions.sort_unstable();
            let freq = positions.len() as u32;
            doc.max_freq = doc.max_freq.max(freq);
            doc.terms.push(DocTerm::new(term, freq, positions.into_boxed_slice()));
        }
        let mut tuples = EncodedTuples::default();
        tree.push_encoded_terms(&terms, entity, &mut tuples);
        Some((Arc::new(doc), Arc::new(tuples)))
    }

    /// Bytes the kept terms hold: the lists, the map from entity to list, and the dictionary.
    fn bytes(&self) -> (usize, usize, usize) {
        let map = self.lists.capacity() * (8 + 16 + 1);
        let dictionary = self.ids.capacity() * (16 + 4 + 1)
            + self.tokens.iter().map(|(token, _)| 16 + 4 + token.len()).sum::<usize>()
            + self.stems.iter().map(|(prefixed, bare)| 16 + 24 + prefixed.len() + bare.len()).sum::<usize>()
            + self.stem_ids.capacity() * (24 + 4 + 1);
        (self.list_bytes, map, dictionary)
    }
}

impl BufferedSide {
    /// An empty tree (the fixed paths must be on) behind a head of `head_tokens`, with one
    /// background thread merging frozen heads into it.
    fn new(head_tokens: usize) -> Self {
        Self::with_ids(head_tokens, IDS_ENTITY)
    }

    fn with_ids(
        head_tokens: usize,
        ids: u8,
    ) -> Self {
        assert!(spike_fixed(), "the buffered tree uses the fixed batch paths");
        let configuration = config();
        let store = Arc::new(BufStore::with_ids(TextIndex::new(configuration.clone()), head_tokens, ids));
        // P24: the folder analyses the old versions the writer left as text, as the writer would.
        let analyser = configuration.clone();
        let _ = store.analyse_old.set(Box::new(move |tree: &TextIndex, id: u64, text: &str| {
            let document = doc_of(&analyser.analyzer, text)?;
            let mut tuples = EncodedTuples::default();
            tree.push_encoded(&Value::String(ArcStr::from(text)), id, &mut tuples);
            Some((document, Arc::new(tuples)))
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let events: Arc<Mutex<Vec<MergeEvent>>> = Arc::default();
        let busy = Arc::new(AtomicBool::new(false));
        // P13 checks: the merger waits this long before each merge, so frozen heads pile up.
        let merge_delay = Duration::from_micros(env_u64("FTP_BUF_MERGE_DELAY_MICROSECONDS", 0));
        let thread = {
            let (store, stop, events, busy) = (store.clone(), stop.clone(), events.clone(), busy.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if !merge_delay.is_zero() && !store.snapshot().frozen.is_empty() {
                        std::thread::sleep(merge_delay);
                    }
                    busy.store(true, Ordering::SeqCst);
                    let merged = store.merge_one();
                    busy.store(false, Ordering::SeqCst);
                    match merged {
                        Some(event) => events.lock().unwrap().push(event),
                        None => std::thread::sleep(Duration::from_micros(500)),
                    }
                }
            })
        };
        // P16: the folder replays the private heads into the head as soon as there are any.
        let folder = (super::buffered::spike_private_heads() > 0).then(|| {
            assert_eq!(ids, IDS_ENTITY, "P16 is built for entity ids");
            let (store, stop) = (store.clone(), stop.clone());
            // Checks only: the folder waits this long before each fold, so private heads pile up.
            let delay = Duration::from_micros(env_u64("FTP_FOLD_DELAY_MICROSECONDS", 0));
            std::thread::Builder::new()
                .name("ftspike-folder".into())
                .spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        if !delay.is_zero() && !store.snapshot().pending.is_empty() {
                            std::thread::sleep(delay);
                        }
                        if super::FOLDER_HELD.load(Ordering::SeqCst) || store.fold(false).is_none() {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                    }
                })
                .expect("spawn the folder")
        });
        Self {
            store,
            configuration,
            head_tokens,
            ids,
            next_document: AtomicU64::new(0),
            stop,
            busy,
            events,
            thread: Mutex::new(Some(thread)),
            folder: Mutex::new(folder),
            kept: Mutex::default(),
        }
    }
}

impl Drop for BufferedSide {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.lock().unwrap().take() {
            let _ = thread.join();
        }
        if let Some(thread) = self.folder.lock().unwrap().take() {
            let _ = thread.join();
        }
    }
}

impl Side for BufferedSide {
    fn folder_tally(&self) -> Option<FolderTally> {
        (super::buffered::spike_private_heads() > 0).then(|| folder_tally!(self.store.fold_counters))
    }

    fn folder_reset_longest_wait(&self) {
        self.store.fold_counters.longest_writer_wait.store(0, Ordering::Relaxed);
    }

    fn version_probe(&self) -> (u64, u64) {
        probe(|| self.store.snapshot())
    }

    fn name(&self) -> String {
        format!(
            "buffered-tree-{}head{}-fanout{TEXT_FANOUT}{}",
            ["", "ids-", "ids-lazy-"][self.ids as usize],
            self.head_tokens,
            if spike_bm25() { "-bm25" } else { "" }
        ) + if spike_positions() == 2 { "-no-positions" } else { "" }
            + ["", "-reclaim", "-reclaim-selective", "-reclaim-batched", "-reclaim-held"][super::spike_reclaim_mode() as usize]
            + &p19_suffix()
            + &match super::buffered::spike_merge_max_tokens() {
                0 => String::new(),
                tokens => format!("-merge-max{tokens}"),
            }
            + &match super::buffered::spike_private_heads() {
                0 => String::new(),
                most => format!("-private{most}"),
            }
            + if ONE_ANALYSIS.load(Ordering::Relaxed) { "-one-analysis" } else { "" }
            + if KEEP_TERMS.load(Ordering::Relaxed) { "-kept-terms" } else { "" }
    }

    fn in_document_order(&self) -> bool {
        self.ids != IDS_ENTITY
    }

    fn commit(
        &self,
        changes: &[Change<'_>],
    ) -> Cost {
        let started = Instant::now();
        let analyzer = &self.configuration.analyzer;
        let version = self.store.snapshot();
        // What the head is queried by (the segment side's document) and what the tree gets (side
        // A's staged tuples): two analyses of the same text, a cost of this harness only.
        let one_analysis = ONE_ANALYSIS.load(Ordering::Relaxed) && spike_positions() != 2;
        let analyse = |id: u64, text: &str| {
            if one_analysis {
                return analyse_once(&self.configuration, &version.tree, text, id);
            }
            let document = doc_of(analyzer, text)?;
            let mut tuples = EncodedTuples::default();
            version.tree.push_encoded(&Value::String(ArcStr::from(text)), id, &mut tuples);
            Some((document, Arc::new(tuples)))
        };
        // P8, lazy: the old version's terms are still needed (the statistics), its tuples are not.
        let terms_only = |text: &str| Some((doc_of(analyzer, text)?, Arc::new(EncodedTuples::default())));
        // A batch can change an entity twice: the second change sees the first one's document id.
        let mut in_batch: HashMap<u64, Option<u64>> = HashMap::new();
        let private = super::buffered::spike_private_heads() > 0;
        // P25c: the old version from the kept terms instead of a second analysis of its text,
        // and the new version's terms kept in its place.
        let keeping = KEEP_TERMS.load(Ordering::Relaxed);
        let mut kept = self.kept.lock().unwrap();
        let mut old_of = |id: u64, old: &str, kept: &KeptTerms| {
            if !keeping {
                return analyse(id, old);
            }
            let rebuilt = kept.rebuild(id, &self.configuration, &version.tree);
            if ONE_ANALYSIS_VERIFY.load(Ordering::Relaxed) {
                let analysed = analyse(id, old);
                match (&rebuilt, &analysed) {
                    (Some((doc, tuples)), Some((expected_doc, expected_tuples))) => {
                        assert_eq!(doc, expected_doc, "the kept terms rebuild another document");
                        assert_eq!(text_tuples(tuples), text_tuples(expected_tuples), "the kept terms rebuild other tuples");
                    }
                    (None, None) => {}
                    _ => panic!("kept terms for {id}: {} against an analysis that found {}", rebuilt.is_some(), analysed.is_some()),
                }
                KEPT_VERIFIED.fetch_add(1, Ordering::Relaxed);
            }
            rebuilt
        };
        let mut keep_new = |id: u64, new: &Option<(Arc<Doc>, Arc<EncodedTuples>)>, kept: &mut KeptTerms| {
            if keeping {
                match new {
                    Some((doc, _)) => kept.keep(id, doc, analyzer),
                    None => kept.forget(id),
                }
            }
        };
        let prepared: Vec<Prepared> = changes
            .iter()
            .map(|change| {
                if private {
                    // P16: the old version wherever it lives: a layer has it at hand, the tree's
                    // is analysed again. A second change of the same entity in this commit finds
                    // the first one's in the private head.
                    // P24, deferred deletes: the tree's is left as text, for the folder.
                    let layered = change.old.and_then(|_| version.layered(change.id));
                    let deferring = super::spike_deferred_deletes() != 0;
                    let (old, old_text) = match change.old {
                        Some(_) if layered.is_some() => (layered, None),
                        Some(old) if deferring => (None, Some(ArcStr::from(old))),
                        Some(old) => (old_of(change.id, old, &kept), None),
                        None => (None, None),
                    };
                    let new = change.new.and_then(|new| analyse(change.id, new));
                    keep_new(change.id, &new, &mut kept);
                    return Prepared {
                        id: change.id,
                        old,
                        in_head: false,
                        new,
                        old_document: 0,
                        new_document: 0,
                        old_text,
                    };
                }
                if self.ids == IDS_ENTITY {
                    // One writer: the head it will commit to is the one of this snapshot.
                    let in_head = change.old.is_some() && version.head.head.forward.contains_key(&change.id);
                    let old = match change.old {
                        Some(old) if !in_head => old_of(change.id, old, &kept),
                        _ => None,
                    };
                    let new = change.new.and_then(|new| analyse(change.id, new));
                    keep_new(change.id, &new, &mut kept);
                    return Prepared {
                        id: change.id,
                        old,
                        in_head,
                        new,
                        old_document: 0,
                        new_document: 0,
                        old_text: None,
                    };
                }
                let held = match in_batch.get(&change.id) {
                    Some(held) => *held,
                    None => version.document_table.get(change.id),
                };
                let old_document = held.filter(|_| change.old.is_some());
                let in_head = old_document.is_some_and(|document| {
                    version.head.head.forward.contains_key(&document) || in_batch.contains_key(&change.id)
                });
                let new_document = self.next_document.fetch_add(1, Ordering::Relaxed);
                let new = change.new.and_then(|new| analyse(new_document, new));
                in_batch.insert(change.id, new.is_some().then_some(new_document));
                Prepared {
                    id: change.id,
                    old: match (change.old, old_document) {
                        (Some(old), Some(document)) if !in_head => {
                            if self.ids == IDS_LAZY { terms_only(old) } else { analyse(document, old) }
                        }
                        _ => None,
                    },
                    in_head,
                    new,
                    old_document: old_document.unwrap_or(0),
                    new_document,
                    old_text: None,
                }
            })
            .collect();
        drop(kept);
        // The version the analysis read: the last reference when a merge replaced it meanwhile.
        let dropping = Instant::now();
        let replaced = !Arc::ptr_eq(&version, &self.store.snapshot());
        super::retire_if(version, replaced);
        let read_drop = dropping.elapsed().as_nanos() as u64;
        let analysis = started.elapsed();
        let started = Instant::now();
        let documents = prepared.len();
        self.store.commit(prepared);
        let apply = started.elapsed();
        // P13: keep the slowest commits with their timeline.
        let timeline = *self.store.timeline.lock().unwrap();
        note_slow_commit(SlowCommit {
            total: apply.as_nanos() as u64,
            begin: timeline.begin_clone,
            apply: timeline.changes,
            commit: (apply.as_nanos() as u64).saturating_sub(timeline.begin_clone + timeline.changes),
            documents,
            phase: CURRENT_PHASE.lock().unwrap().clone(),
            timeline,
            returned_drop: read_drop,
        });
        Cost { analysis, apply }
    }

    fn search(
        &self,
        query: &QuerySpec,
        mode: Mode,
    ) -> Vec<u64> {
        let version = self.store.snapshot();
        let scored = matches!(mode, Mode::Alternate | Mode::TopScore);
        let want = if mode == Mode::First { Want::First(LIMIT) } else { Want::All };
        let hits = version.search(&query.segment, scored, want);
        if mode == Mode::TopScore { ids(top_by_score(hits, LIMIT)) } else { ids(hits) }
    }

    fn search_scored(
        &self,
        query: &QuerySpec,
    ) -> Vec<(u64, f64)> {
        self.store.snapshot().search(&query.segment, true, Want::All)
    }

    fn modes(&self) -> Vec<(Mode, &'static str)> {
        vec![
            (Mode::Plain, "hit set only"),
            (Mode::Alternate, "scored tf-idf, no slop"),
            (Mode::TopScore, "limit 10 by score"),
            (Mode::First, "limit 10 by id, early stop"),
        ]
    }

    fn documents(&self) -> u64 {
        self.store.snapshot().live_documents()
    }

    fn rest(&self) {
        // Nothing frozen and the merger idle, seen twice in a row: its last merge has also let
        // go of the tree it replaced.
        super::reclaim_settle();
        let mut quiet = 0;
        while quiet < 3 {
            let version = self.store.snapshot();
            if version.frozen.is_empty() && version.pending.is_empty() && !self.busy.load(Ordering::SeqCst) {
                quiet += 1;
            } else {
                quiet = 0;
            }
            std::thread::sleep(Duration::from_micros(700));
        }
    }

    fn state(&self) -> String {
        let version = self.store.snapshot();
        let (leaves, bytes, levels) = version.tree.spike_shape();
        format!(
            "tree of {} documents ({} of them dead), {leaves} leaves, {:.0} bytes per leaf, branch levels (nodes, children): {levels:?}; {} frozen heads; head: {} documents, {} superseded, {} work tokens; {} private heads",
            version.tree.docs(),
            -version.live_correction,
            bytes as f64 / leaves.max(1) as f64,
            version.frozen.len(),
            version.head.head.documents,
            version.head.removals.len(),
            version.head.work_tokens,
            version.pending.len(),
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

/// P6: the same check with the blocked segments read through their skip data, the buffered tree,
/// and side A read through the shared cursors; then the first ten by id on every side against
/// the scan, the top ten by the shared score between the sides, and the buffered tree's
/// per-version statistics against the segment store's term table.
#[test]
#[ignore = "spike: needs FTB_CORPUS"]
fn ftp6_agree() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    p13_switches();
    spike_set_fixed(true);
    spike_set_blocked(true);
    spike_set_delta_terms(env_u64("FTP_DELTA_TERMS", 0) == 1);
    spike_set_merge_runs(env_u64("FTP_MERGE", 0) == 1);
    let tree = TreeSide::new();
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 4096) as usize;
    let k = env_u64("FTP_K", 4) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, k, 2);
    let buffered = BufferedSide::new(env_u64("FTP_HEAD_TOKENS", 4096) as usize);
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let mut compared = 0u64;
    // [same ids, same scores but other ids (ties), scores differ]
    let mut tops = [[0u64; 3]; 2];
    let mut check = |name: &str, workload: &Workload<'_>, at_rest: bool| {
        if at_rest {
            segments.rest();
            buffered.rest();
        }
        let live = workload.live.len() as u64;
        assert_eq!(tree.documents(), live, "{name}: tree documents");
        assert_eq!(segments.documents(), live, "{name}: segment documents");
        assert_eq!(buffered.documents(), live, "{name}: buffered documents");
        let sides: [(&dyn Side, &[Mode]); 3] = [
            (&tree, &[Mode::Plain, Mode::CursorHits, Mode::CursorScored]),
            (&segments, &[Mode::Plain, Mode::Alternate]),
            (&buffered, &[Mode::Plain, Mode::Alternate]),
        ];
        let (segment_version, buffered_version) = (segments.store.snapshot(), buffered.store.snapshot());
        let mut keys = 0u64;
        for query in &queries {
            let expected = workload.scan(analyzer, &models, query);
            let first: Vec<u64> = expected.iter().copied().take(LIMIT).collect();
            let mut ranked: Vec<Vec<(u64, f64)>> = Vec::new();
            for (side, modes) in sides {
                for &mode in modes {
                    let found = side.search(query, mode);
                    assert!(
                        found == expected,
                        "{name}: {} {mode:?} differs from the scan on {:?}: {} against {}",
                        side.name(),
                        query.model,
                        found.len(),
                        expected.len()
                    );
                }
                assert!(
                    side.search(query, Mode::First) == first,
                    "{name}: {} first {LIMIT} differ from the scan on {:?}",
                    side.name(),
                    query.model
                );
                let top = top_by_score(side.search_scored(query), LIMIT);
                let limited = side.search(query, Mode::TopScore);
                if limited != top.iter().map(|hit| hit.0).collect::<Vec<_>>() {
                    // P13: say whether a second look, one right after the other, agrees.
                    let scored = side.search_scored(query);
                    let again_top = top_by_score(scored.clone(), LIMIT);
                    let again_limited = side.search(query, Mode::TopScore);
                    let score_of = |id: u64| scored.iter().find(|hit| hit.0 == id).map(|hit| hit.1);
                    let agrees = again_limited == again_top.iter().map(|hit| hit.0).collect::<Vec<_>>();
                    // With maintenance running the two calls may read two versions, and a merge
                    // commit can move a document and so the tie order at the cut. At rest, never.
                    if agrees && !at_rest {
                        TOP_RACES.fetch_add(1, Ordering::Relaxed);
                        ranked.push(again_top);
                        continue;
                    }
                    panic!(
                        "{name}: {} limit by score is not the best of its scored hits on {:?}\n  first look: limit {limited:?}\n  top of scored {top:?}\n  second look agrees: {}; scores now of the limit's ids {:?}",
                        side.name(),
                        query.model,
                        agrees,
                        limited.iter().map(|id| (*id, score_of(*id))).collect::<Vec<_>>(),
                    );
                }
                ranked.push(top);
            }
            // The segments and the buffered tree against side A through the cursors.
            for (slot, other) in [1usize, 2].into_iter().enumerate() {
                let (left, right) = (&ranked[0], &ranked[other]);
                let same_ids = left.iter().map(|hit| hit.0).eq(right.iter().map(|hit| hit.0));
                let same_scores = left.len() == right.len()
                    && left.iter().zip(right).all(|(a, b)| (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0));
                tops[slot][if same_ids { 0 } else if same_scores { 1 } else { 2 }] += 1;
            }
            // Statistics of this version: the buffered tree's corrected counts against the
            // segment store's term table.
            let key_lists: Vec<&String> = match &query.segment {
                Query::Term(keys) => keys.iter().collect(),
                Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                Query::Phrase(tokens) => tokens.iter().collect(),
                Query::Prefix(_) => Vec::new(),
            };
            for key in key_lists {
                assert_eq!(
                    buffered_version.document_frequency(key),
                    segment_version.document_frequency(key),
                    "{name}: document frequency of {key:?}"
                );
                keys += 1;
            }
            compared += expected.len() as u64;
        }
        println!(
            "P6AGREE {name} ({}): {live} live documents, {} queries: hit sets identical to the scan (tree as built, tree by cursors plain and scored, blocked segments plain and scored, buffered tree plain and scored); first {LIMIT} by id identical on the three sides; {keys} document frequencies identical between buffered tree and segments\n   segments: {}\n   buffered: {}",
            if at_rest { "at rest" } else { "maintenance running" },
            queries.len(),
            segments.state(),
            buffered.state()
        );
    };
    let run = |workload: &mut Workload<'_>, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            tree.commit(&changes);
            segments.commit(&changes);
            buffered.commit(&changes);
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
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload, false);
    check("after a second round", &workload, true);
    // Flushed and at rest the buffered tree is the plain tree: the same tuples as side A.
    buffered.store.flush();
    buffered.rest();
    let buffered_tree = TreeSide::over(buffered.store.snapshot().tree.clone(), 0);
    let (left, right) = (tree.tuples(), buffered_tree.tuples());
    let head_empty = buffered.store.snapshot().head.head.documents == 0
        && buffered.store.snapshot().head.removals.is_empty();
    println!(
        "P6AGREE buffered tree at rest against side A's tree: {} and {} tuples{}",
        right.len(),
        left.len(),
        if head_empty {
            assert!(left == right, "the merged tree differs from side A's");
            ", identical"
        } else {
            " (the head still holds documents, so the trees are not compared)"
        }
    );
    for (slot, name) in ["blocked segments", "buffered tree"].into_iter().enumerate() {
        println!(
            "P6AGREE top {LIMIT} by the shared score, {name} against side A by cursors: {} queries with the same ids, {} with the same scores and other ids (ties at the cut), {} with scores that differ",
            tops[slot][0], tops[slot][1], tops[slot][2]
        );
    }
    println!(
        "P6AGREE {compared} hits compared in all; {} seals and merges of segments, {} merges into the buffered tree",
        segments.events.lock().unwrap().len(),
        buffered.events.lock().unwrap().len()
    );
    println!("P13AGREE buffered: {}", bounded_merge_summary(&buffered.store));
    println!(
        "P13AGREE limit by score read against the scored hits on another version (a merge commit in between, the second look agreeing): {} times",
        TOP_RACES.load(Ordering::Relaxed)
    );
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_positions(0);
    spike_set_slots(false);
    spike_set_pricing(0);
    p13_switches_off();
}

/// P30: `version` with exact frequencies for every key of `queries`, prefixes' terms included.
fn with_exact_frequencies(
    version: &Version<Hybrid>,
    queries: &[QuerySpec],
) -> Version<Hybrid> {
    let mut keys: Vec<String> = Vec::new();
    for query in queries {
        match &query.segment {
            Query::Term(list) => keys.extend(list.iter().cloned()),
            Query::And(children) | Query::Or(children) => keys.extend(children.iter().flatten().cloned()),
            Query::Phrase(tokens) => keys.extend(tokens.iter().cloned()),
            Query::Prefix(prefix) => keys.extend(version.places_with_prefix(prefix, &Default::default())),
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let excess = version.dead_held_holding(&keys.iter().map(String::as_str).collect::<Vec<_>>());
    let mut exact = version.clone();
    exact.excess = Some(Arc::new(keys.into_iter().zip(excess).collect()));
    exact
}

/// P8, part A: the segment store with documents addressed by slot against a naive scan and
/// against the tree read through the same cursors. Hits come out in document order, so sets and
/// scores are compared, not sequences; the sequence is checked to be the document order.
#[test]
#[ignore = "spike P8: needs FTB_CORPUS"]
fn ftp8_agree() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let mut queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    // P11: `FTP_POSITIONS=none` stores no positions on either side (no phrase queries then).
    let positions = no_positions_switch(&mut queries);
    p13_switches();
    spike_set_fixed(true);
    spike_set_blocked(true);
    spike_set_delta_terms(true);
    spike_set_merge_runs(true);
    spike_set_slots(true);
    // P10: the merge's map rewrite off the commit lock, a bound on what is left for the lock, and
    // a pause in the rewrite so that writers commit during it.
    let off_lock = env_u64("FTP_MAP_OFF_LOCK", 0) == 1;
    spike_set_map_off_lock(off_lock);
    let remap = env_u64("FTP_MAP_REMAP", 0) == 1;
    spike_set_map_remap(remap);
    spike_set_map_under_lock_max(env_u64("FTP_MAP_UNDER_LOCK_MAX", 256));
    spike_set_map_rewrite_pause(env_u64("FTP_MAP_PAUSE_MICROSECONDS", 0));
    map_cap_from_environment();
    let tree = TreeSide::with_positions(positions);
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 4096) as usize;
    let k = env_u64("FTP_K", 4) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, k, 2);
    // P10: at every maintenance commit, the version before (which readers may still hold) and
    // the version after both have every live document where their map says, once.
    let every_commit = env_u64("FTP_CHECK_EVERY_COMMIT", 0) == 1;
    let checked_commits = Arc::new(AtomicU64::new(0));
    if every_commit {
        let checked = checked_commits.clone();
        segments.store.observe_maintenance(move |before, after, _| {
            before.check_slots();
            after.check_slots();
            assert_eq!(before.live_documents, after.live_documents, "maintenance changed the live documents");
            assert_eq!(
                before.entities_in_document_order(),
                after.entities_in_document_order(),
                "maintenance changed the document order"
            );
            checked.fetch_add(1, Ordering::Relaxed);
        });
    }
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let mut compared = 0u64;
    // [same ids, same scores but other ids (ties), scores differ]
    let mut tops = [0u64; 3];
    // P12: a version taken at one check (maintenance running) and its expected answers, read
    // again at the next one, after the writes and merge commits in between.
    struct Held {
        version: Arc<Version<Hybrid>>,
        name: String,
        expected: Vec<Vec<u64>>,
        scores: Vec<Vec<(u64, f64)>>,
        merge_commits: u64,
    }
    let mut held: Option<Held> = None;
    let mut held_checks = (0u64, 0u64, 0u64, 0u64);
    let mut check = |name: &str, workload: &Workload<'_>, at_rest: bool| {
        if !at_rest && let Some(old) = held.take() {
            let current = segments.store.snapshot();
            let gone = old
                .version
                .containers
                .iter()
                .filter(|container| current.container_slot(container.id).is_none())
                .count();
            let merges = segments.store.metrics.merge_commits.load(Ordering::Relaxed) - old.merge_commits;
            let mut hits = 0u64;
            for (at, query) in queries.iter().enumerate() {
                let mut found: Vec<u64> = search_segments(&old.version, &query.segment, false, Want::All, imbl_terms_with_prefix)
                    .into_iter()
                    .map(|hit| hit.0)
                    .collect();
                found.sort_unstable();
                assert!(found == old.expected[at], "held version of {}: hits differ on {:?}", old.name, query.model);
                let mut scored = search_segments(&old.version, &query.segment, true, Want::All, imbl_terms_with_prefix);
                scored.sort_unstable_by_key(|hit| hit.0);
                assert_eq!(scored.len(), old.scores[at].len());
                for (a, b) in scored.iter().zip(&old.scores[at]) {
                    assert!(a.0 == b.0 && (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0), "held version of {}: score differs", old.name);
                }
                hits += found.len() as u64;
            }
            old.version.check_slots();
            println!(
                "P12HELD version held since {} ({} containers), read at {name}: {} merge commits since, {gone} of its containers no longer published; {} queries, {hits} hits and their scores identical to what they were when it was taken",
                old.name,
                old.version.containers.len(),
                merges,
                queries.len(),
            );
            held_checks.0 += 1;
            held_checks.1 += merges;
            held_checks.2 += gone as u64;
            held_checks.3 += hits;
        }
        if at_rest {
            segments.rest();
        }
        let live = workload.live.len() as u64;
        assert_eq!(tree.documents(), live, "{name}: tree documents");
        assert_eq!(segments.documents(), live, "{name}: segment documents");
        // Writers are stopped, and maintenance keeps the order of the live documents.
        let version = segments.store.snapshot();
        version.check_slots();
        let order = version.entities_in_document_order();
        let place: HashMap<u64, usize> = order.iter().enumerate().map(|(at, entity)| (*entity, at)).collect();
        let tree_index = tree.published.load_full();
        // P30's frequencies count a segment's deleted documents; the tree's do not.
        // P31: settled, they are exact as stored, and the stored ones are compared.
        let settled = super::settling::spike_settle_counts() && at_rest;
        let exact = (version.head.shared.is_some() && !settled).then(|| with_exact_frequencies(&version, &queries));
        let (mut keys, mut scores) = (0u64, 0u64);
        let (mut held_expected, mut held_scores) = (Vec::new(), Vec::new());
        for query in &queries {
            let expected = workload.scan(analyzer, &models, query);
            for mode in [Mode::CursorHits, Mode::CursorScored] {
                assert!(tree.search(query, mode) == expected, "{name}: tree {mode:?} differs from the scan");
            }
            for mode in [Mode::Plain, Mode::Alternate] {
                let found = segments.search_version(&version, query, mode);
                assert!(
                    found.windows(2).all(|pair| place[&pair[0]] < place[&pair[1]]),
                    "{name}: {mode:?} hits are not in document order on {:?}",
                    query.model
                );
                let mut by_id = found;
                by_id.sort_unstable();
                assert!(
                    by_id == expected,
                    "{name}: {mode:?} differs from the scan on {:?}: {} against {}",
                    query.model,
                    by_id.len(),
                    expected.len()
                );
            }
            // The first in document order, from the scan's hits put in that order.
            let mut ordered = expected.clone();
            ordered.sort_unstable_by_key(|entity| place[entity]);
            ordered.truncate(LIMIT);
            assert!(
                segments.search_version(&version, query, Mode::First) == ordered,
                "{name}: first {LIMIT} in document order differ from the scan on {:?}",
                query.model
            );
            // Every score against the tree's, by entity.
            // From the version itself: a settling may publish other frequencies at any time.
            let mut ours = search_segments(&version, &query.segment, true, Want::All, imbl_terms_with_prefix);
            ours.sort_unstable_by_key(|hit| hit.0);
            let theirs = tree.search_scored(query);
            if !at_rest {
                held_expected.push(expected.clone());
                held_scores.push(ours.clone());
            }
            let published_top = top_by_score(ours.clone(), LIMIT);
            if let Some(exact) = &exact {
                ours = search_segments(exact, &query.segment, true, Want::All, imbl_terms_with_prefix);
                ours.sort_unstable_by_key(|hit| hit.0);
            }
            assert_eq!(ours.len(), theirs.len());
            for (a, b) in ours.iter().zip(&theirs) {
                assert_eq!(a.0, b.0);
                assert!(
                    (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0),
                    "{name}: score of {} differs on {:?}: {} against {}",
                    a.0,
                    query.model,
                    a.1,
                    b.1
                );
                scores += 1;
            }
            let top = top_by_score(ours, LIMIT);
            assert!(
                segments.search_version(&version, query, Mode::TopScore) == published_top.iter().map(|hit| hit.0).collect::<Vec<_>>(),
                "{name}: limit by score is not the best of the scored hits"
            );
            let best = top_by_score(theirs, LIMIT);
            let same_ids = best.iter().map(|hit| hit.0).eq(top.iter().map(|hit| hit.0));
            let same_scores = best.len() == top.len()
                && best.iter().zip(&top).all(|(a, b)| (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0));
            tops[if same_ids { 0 } else if same_scores { 1 } else { 2 }] += 1;
            let key_lists: Vec<&String> = match &query.segment {
                Query::Term(keys) => keys.iter().collect(),
                Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                Query::Phrase(tokens) => tokens.iter().collect(),
                Query::Prefix(_) => Vec::new(),
            };
            for key in key_lists {
                assert_eq!(
                    exact.as_ref().unwrap_or(&*version).document_frequency(key),
                    tree_df(&tree_index, key),
                    "{name}: document frequency of {key:?}"
                );
                keys += 1;
            }
            compared += expected.len() as u64;
        }
        if !at_rest {
            held = Some(Held {
                version: version.clone(),
                name: name.to_string(),
                expected: held_expected,
                scores: held_scores,
                merge_commits: segments.store.metrics.merge_commits.load(Ordering::Relaxed),
            });
        }
        println!(
            "P8AGREE {name} ({}): {live} live documents, {} queries: every live document is where the entity map says; hit sets (plain and scored) identical to the scan and in document order; first {LIMIT} in document order identical to the scan's; {scores} scores identical to the tree's by cursors; {keys} document frequencies identical to the tree's\n   segments: {}",
            if at_rest { "at rest" } else { "maintenance running" },
            queries.len(),
            segments.state(),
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
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload, false);
    check("after a second round", &workload, true);
    println!(
        "P8AGREE top {LIMIT} by the shared score against the tree by cursors: {} queries with the same ids, {} with the same scores and other ids (ties at the cut), {} with scores that differ",
        tops[0], tops[1], tops[2]
    );
    let events = segments.events.lock().unwrap();
    println!(
        "P8AGREE {compared} hits compared in all; {} seals, {} merges; {} entity-map entries rewritten by merge commits",
        events.iter().filter(|e| e.reason.is_none()).count(),
        events.iter().filter(|e| e.reason.is_some()).count(),
        MAP_REWRITES.load(Ordering::Relaxed),
    );
    drop(events);
    if every_commit {
        println!(
            "P10AGREE {} maintenance commits checked: before and after, every live document where the map says, once; same live documents, same document order",
            checked_commits.load(Ordering::Relaxed)
        );
    }
    if off_lock {
        println!("P10AGREE {}", map_off_lock_summary(&segments.store));
        println!("P12AGREE {}", map_cap_summary());
    }
    println!(
        "P12AGREE held versions: {} read again after later writes, {} merge commits in between, {} of their containers no longer published when read, {} hits identical",
        held_checks.0, held_checks.1, held_checks.2, held_checks.3
    );
    if remap {
        println!("P10AGREE {}", remap_summary(&segments.store));
    }
    spike_set_map_off_lock(false);
    spike_set_map_remap(false);
    spike_set_map_rewrite_pause(0);
    spike_set_map_rounds_max(0);
    spike_set_map_catch_up_delay(0);
    spike_set_positions(0);
    p13_switches_off();
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_slots(false);
}

/// P8, part B: the buffered tree keyed by increasing document ids, removing old versions from
/// the tree at the merge (eager) or only marking them dead (lazy), against a naive scan and the
/// plain tree. The statistics of both are compared with the plain tree's on every round.
#[test]
#[ignore = "spike P8: needs FTB_CORPUS"]
fn ftp8_agree_buffered() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let mut queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    let positions = no_positions_switch(&mut queries);
    p13_switches();
    spike_set_fixed(true);
    spike_set_merge_runs(true);
    let tree = TreeSide::with_positions(positions);
    let head_tokens = env_u64("FTP_HEAD_TOKENS", 4096) as usize;
    let sides = [
        BufferedSide::with_ids(head_tokens, super::buffered::IDS_DOCUMENT),
        BufferedSide::with_ids(head_tokens, IDS_LAZY),
    ];
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let mut compared = 0u64;
    let mut tops = [[0u64; 3]; 2];
    let mut check = |name: &str, workload: &Workload<'_>, at_rest: bool| {
        let live = workload.live.len() as u64;
        assert_eq!(tree.documents(), live, "{name}: tree documents");
        let tree_index = tree.published.load_full();
        for (slot, side) in sides.iter().enumerate() {
            if at_rest {
                side.rest();
            }
            assert_eq!(side.documents(), live, "{name}: {} documents", side.name());
            let version = side.store.snapshot();
            // Document order is ascending document id.
            let place = |entity: &u64| version.document_table.get(*entity).expect("a hit is a live entity");
            let (mut keys, mut scores) = (0u64, 0u64);
            for query in &queries {
                let expected = workload.scan(analyzer, &models, query);
                for mode in [Mode::Plain, Mode::Alternate] {
                    let found = side.search(query, mode);
                    assert!(
                        found.windows(2).all(|pair| place(&pair[0]) < place(&pair[1])),
                        "{name}: {} {mode:?} hits are not in document order on {:?}",
                        side.name(),
                        query.model
                    );
                    let mut by_id = found;
                    by_id.sort_unstable();
                    assert!(
                        by_id == expected,
                        "{name}: {} {mode:?} differs from the scan on {:?}: {} against {}",
                        side.name(),
                        query.model,
                        by_id.len(),
                        expected.len()
                    );
                }
                let mut ordered = expected.clone();
                ordered.sort_unstable_by_key(place);
                ordered.truncate(LIMIT);
                assert!(
                    side.search(query, Mode::First) == ordered,
                    "{name}: {} first {LIMIT} in document order differ from the scan on {:?}",
                    side.name(),
                    query.model
                );
                let mut ours = side.search_scored(query);
                ours.sort_unstable_by_key(|hit| hit.0);
                let theirs = tree.search_scored(query);
                assert_eq!(ours.len(), theirs.len());
                for (a, b) in ours.iter().zip(&theirs) {
                    assert_eq!(a.0, b.0);
                    assert!(
                        (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0),
                        "{name}: {} score of {} differs on {:?}: {} against {}",
                        side.name(),
                        a.0,
                        query.model,
                        a.1,
                        b.1
                    );
                    scores += 1;
                }
                let top = top_by_score(ours, LIMIT);
                assert!(
                    side.search(query, Mode::TopScore) == top.iter().map(|hit| hit.0).collect::<Vec<_>>(),
                    "{name}: {} limit by score is not the best of the scored hits",
                    side.name()
                );
                let best = top_by_score(theirs, LIMIT);
                let same_ids = best.iter().map(|hit| hit.0).eq(top.iter().map(|hit| hit.0));
                let same_scores = best.len() == top.len()
                    && best.iter().zip(&top).all(|(a, b)| (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0));
                tops[slot][if same_ids { 0 } else if same_scores { 1 } else { 2 }] += 1;
                let key_lists: Vec<&String> = match &query.segment {
                    Query::Term(keys) => keys.iter().collect(),
                    Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                    Query::Phrase(tokens) => tokens.iter().collect(),
                    Query::Prefix(_) => Vec::new(),
                };
                for key in key_lists {
                    assert_eq!(
                        version.document_frequency(key),
                        tree_df(&tree_index, key),
                        "{name}: {} document frequency of {key:?}",
                        side.name()
                    );
                    keys += 1;
                }
                compared += expected.len() as u64;
            }
            println!(
                "P8AGREE {name} ({}), {}: {live} live documents, {} queries: hit sets (plain and scored) identical to the scan and in document order; first {LIMIT} in document order identical to the scan's; {scores} scores identical to the plain tree's; {keys} document frequencies identical to the plain tree's\n   {}",
                if at_rest { "at rest" } else { "merges running" },
                side.name(),
                queries.len(),
                side.state(),
            );
        }
    };
    let run = |workload: &mut Workload<'_>, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            tree.commit(&changes);
            for side in &sides {
                side.commit(&changes);
            }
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
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload, false);
    check("after a second round", &workload, true);
    let plain = tree.tuples().len();
    for (slot, side) in sides.iter().enumerate() {
        side.store.flush();
        side.rest();
        let version = side.store.snapshot();
        let held = TreeSide::over(version.tree.clone(), positions).tuples().len();
        println!(
            "P8AGREE {} flushed: {held} tuples against the plain tree's {plain} ({:.1}% of its tuples are of dead documents); {} tree documents of which {} dead; correction entries {}; top {LIMIT} by the shared score against the plain tree: {} queries with the same ids, {} ties at the cut, {} with scores that differ",
            side.name(),
            (held as f64 - plain as f64) * 100.0 / held as f64,
            version.tree.docs(),
            -version.live_correction,
            version.correction.len(),
            tops[slot][0],
            tops[slot][1],
            tops[slot][2]
        );
        if side.ids != IDS_LAZY {
            assert_eq!(held, plain, "the eager tree holds a tuple the plain tree does not");
        }
    }
    println!("P8AGREE {compared} hits compared in all");
    for side in &sides {
        println!("P13AGREE {}: {}", side.name(), bounded_merge_summary(&side.store));
    }
    p13_switches_off();
    spike_set_positions(0);
    spike_set_fixed(false);
    spike_set_merge_runs(false);
}

/// P16: private heads (`FTP_PRIVATE_HEADS`, default 8 here) on the segment store (documents by
/// slot) and on the buffered tree (entity ids), checked after every writer commit while the
/// folders, seals, merges and the tree's merges run: the hit sets against a scan of the live
/// documents, the scored hits and every query key's document frequency against the plain tree,
/// and the segment store's slot table (every live document where its map says, once).
#[test]
#[ignore = "spike P16: needs FTB_CORPUS"]
fn ftp16_agree() {
    let documents = env_u64("FTB_DOCS", 2_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 6) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let mut queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    let positions = no_positions_switch(&mut queries);
    p13_switches();
    let most = env_u64("FTP_PRIVATE_HEADS", 8);
    super::buffered::spike_set_private_heads(most);
    super::maintenance::spike_set_private_heads(most);
    spike_set_fixed(true);
    spike_set_blocked(true);
    spike_set_delta_terms(true);
    spike_set_merge_runs(true);
    spike_set_slots(true);
    spike_set_map_off_lock(env_u64("FTP_MAP_OFF_LOCK", 0) == 1);
    spike_set_map_under_lock_max(env_u64("FTP_MAP_UNDER_LOCK_MAX", 256));
    let tree = TreeSide::with_positions(positions);
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 4096) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, env_u64("FTP_K", 4) as usize, 2);
    let buffered = BufferedSide::new(env_u64("FTP_HEAD_TOKENS", 4096) as usize);
    // P30's shared head does without the frequency array the buffered tree needs with deferred
    // deletes: the segments are checked alone then.
    let shared = super::shared_head::spike_shared_head();
    let with_buffered = !shared;
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let (mut commits, mut hits_compared, mut keys_compared, mut scores_compared) = (0u64, 0u64, 0u64, 0u64);
    let (mut most_pending_seen, mut most_buffered_pending_seen) = (0usize, 0usize);
    let mut drift = Drift::default();
    let mut check = |workload: &Workload<'_>, at_rest: bool, commit: u64| {
        if at_rest {
            segments.rest();
            buffered.rest();
        }
        let live = workload.live.len() as u64;
        let segment_version = segments.store.snapshot();
        let buffered_version = buffered.store.snapshot();
        most_pending_seen = most_pending_seen.max(segment_version.pending.len());
        most_buffered_pending_seen = most_buffered_pending_seen.max(buffered_version.pending.len());
        segment_version.check_slots();
        assert_eq!(segment_version.live_documents, live, "segments: live documents");
        assert!(!with_buffered || buffered_version.live_documents() == live, "buffered: live documents");
        let tree_index = tree.published.load_full();
        // P24, stale frequencies: hits stay exact; the frequencies and scores are measured.
        let stale = super::spike_deferred_deletes() == super::DEFERRED_STALE;
        if stale {
            let (dead, held) = segment_version.dead_held();
            drift.dead_share_most = drift.dead_share_most.max(dead as f64 / held.max(1) as f64);
        }
        if at_rest && super::settling::spike_settle_counts() && !super::settling::broken(1) {
            assert_eq!(segment_version.unsettled(), 0, "at rest every delete is settled");
        }
        for query in &queries {
            let expected = workload.scan(analyzer, &models, query);
            let theirs = tree.search_scored(query);
            for (side_index, (name, side)) in [("segments", &segments as &dyn Side), ("buffered", &buffered as &dyn Side)].into_iter().take(1 + usize::from(with_buffered)).enumerate() {
                let mut found = side.search(query, Mode::Plain);
                found.sort_unstable();
                assert!(found == expected, "commit {commit}: {name} differs from the scan on {:?}: {} against {}", query.model, found.len(), expected.len());
                let mut ours = side.search_scored(query);
                ours.sort_unstable_by_key(|hit| hit.0);
                assert_eq!(ours.len(), theirs.len(), "commit {commit}: {name} scored hits");
                if stale {
                    drift.compare_scores(side_index, &ours, &theirs);
                    scores_compared += ours.len() as u64;
                    continue;
                }
                for (a, b) in ours.iter().zip(&theirs) {
                    assert!(
                        a.0 == b.0 && (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0),
                        "commit {commit}: {name} score of {} on {:?}: {} against {}",
                        a.0,
                        query.model,
                        a.1,
                        b.1
                    );
                }
                scores_compared += ours.len() as u64;
            }
            hits_compared += expected.len() as u64;
            let key_lists: Vec<&String> = match &query.segment {
                Query::Term(keys) => keys.iter().collect(),
                Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                Query::Phrase(tokens) => tokens.iter().collect(),
                Query::Prefix(_) => Vec::new(),
            };
            // P30's frequency is known for every version, not only for one at rest.
            let dead_held = (stale && (at_rest || shared))
                .then(|| segment_version.dead_held_holding(&key_lists.iter().map(|key| key.as_str()).collect::<Vec<_>>()));
            for (at, key) in key_lists.into_iter().enumerate() {
                let want = tree_df(&tree_index, key);
                let segment_df = segment_version.document_frequency(key);
                let buffered_df = if with_buffered { buffered_version.document_frequency(key) } else { want };
                keys_compared += 1 + u64::from(with_buffered);
                if stale {
                    // Never below the exact count, and at rest exactly the exact count plus the
                    // deleted documents a container still holds (none on the buffered tree).
                    assert!(segment_df >= want && buffered_df >= want, "commit {commit}: a stale frequency of {key:?} below the exact one");
                    if let Some(dead_held) = &dead_held {
                        assert_eq!(segment_df, want + dead_held[at], "commit {commit}: segments stale frequency of {key:?} against the documents held");
                        assert_eq!(buffered_df, want, "commit {commit}: buffered frequency of {key:?} at rest");
                    }
                    drift.compare_frequency(0, segment_df, want);
                    drift.compare_frequency(1, buffered_df, want);
                    continue;
                }
                assert_eq!(segment_df, want, "commit {commit}: segments document frequency of {key:?}");
                assert_eq!(buffered_df, want, "commit {commit}: buffered document frequency of {key:?}");
            }
        }
    };
    let mut run = |workload: &mut Workload<'_>, kind: Kind, count: usize, per_commit: usize| {
        for _ in 0..count {
            let changes = workload.changes(kind, per_commit);
            tree.commit(&changes);
            segments.commit(&changes);
            if with_buffered {
                buffered.commit(&changes);
            }
            commits += 1;
            check(workload, false, commits);
        }
        check(workload, true, commits);
    };
    run(&mut workload, Kind::Create, documents / 2, 1);
    run(&mut workload, Kind::Create, documents / 200, 100);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 400, 100);
    run(&mut workload, Kind::Delete, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 400, 100);
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    drop(run);
    drop(check);
    println!(
        "P16AGREE {commits} writer commits, each followed by a check (and one at rest after each phase): {} queries per check; {hits_compared} hits identical to the scan; {scores_compared} scores identical to the plain tree's; {keys_compared} document frequencies identical to the plain tree's; the segment store's slot table consistent at every check; most private heads seen at a check: segments {most_pending_seen}, buffered {most_buffered_pending_seen}",
        queries.len()
    );
    if super::spike_deferred_deletes() == super::DEFERRED_STALE {
        println!("P24DRIFT {}", drift.report());
    }
    println!(
        "P24AGREE deferred deletes mode {}; merges whose inputs took deletes while the job was out {}; folds that found private heads added while they ran: segments {}, buffered {}",
        super::spike_deferred_deletes(),
        super::P24_LATE_DELETE_MERGES.load(Ordering::Relaxed),
        super::P24_FOLDS_OVERTAKEN[0].load(Ordering::Relaxed),
        super::P24_FOLDS_OVERTAKEN[1].load(Ordering::Relaxed),
    );
    println!("P16AGREE {}: {}", segments.name(), segment_fold_summary());
    println!("P16AGREE {}: {}", buffered.name(), fold_summary(&buffered.store));
    println!("P16AGREE {} {}; {} {}", segments.name(), segments.state(), buffered.name(), buffered.state());
    if with_buffered {
        // Flushed and at rest the buffered tree is the plain tree.
        buffered.store.flush();
        buffered.rest();
        let merged = TreeSide::over(buffered.store.snapshot().tree.clone(), positions);
        assert!(merged.tuples() == tree.tuples(), "the flushed buffered tree differs from the plain tree");
        println!("P16AGREE flushed buffered tree identical to the plain tree: {} tuples", merged.tuples().len());
    }
    // Stop the maintenance threads before the switches they read go off.
    drop(segments);
    drop(buffered);
    p13_switches_off();
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_slots(false);
    spike_set_map_off_lock(false);
    spike_set_positions(0);
}

/// The keys of `queries`, each once; a prefix's terms are not among them.
fn keys_of(queries: &[QuerySpec]) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for query in queries {
        match &query.segment {
            Query::Term(list) => keys.extend(list.iter().cloned()),
            Query::And(children) | Query::Or(children) => keys.extend(children.iter().flatten().cloned()),
            Query::Phrase(tokens) => keys.extend(tokens.iter().cloned()),
            Query::Prefix(_) => {}
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// P31: deletes after which nothing is written and no head seals: the timer alone makes the
/// stored frequencies exact, once the deletes have waited for the interval.
#[test]
#[ignore = "spike P31: needs FTB_CORPUS"]
fn ftp31_quiet_settling() {
    let documents = env_u64("FTB_DOCS", 2_000) as usize;
    let lines = load_lines(documents * 2);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let queries = query_set(analyzer, &lines[..documents], 6, 11);
    p13_switches();
    assert!(super::settling::spike_settle_counts(), "this test is about FTP_SETTLE_COUNTS=1");
    let interval = super::settling::spike_settle_interval();
    for set in [spike_set_fixed, spike_set_blocked, spike_set_delta_terms, spike_set_merge_runs, spike_set_slots] {
        set(true);
    }
    let tree = TreeSide::with_positions(0);
    let segments = SegmentSide::new(&[], 20_000, 20_000.0 / 55.0, 4, 2);
    let mut workload = Workload::new(&lines, documents * 2, 7);
    for _ in 0..documents / 100 {
        let changes = workload.changes(Kind::Create, 100);
        tree.commit(&changes);
        segments.commit(&changes);
    }
    segments.rest();
    let keys = keys_of(&queries);
    let exact = |version: &Version<Hybrid>| {
        let index = tree.published.load_full();
        keys.iter().all(|key| version.document_frequency(key) == tree_df(&index, key))
    };
    assert!(exact(&segments.store.snapshot()), "exact before the deletes");
    let seals = segments.store.metrics.seal_commits.load(Ordering::Relaxed);
    let mut longest = Duration::ZERO;
    for round in 0..3 {
        let changes = workload.changes(Kind::Delete, 30);
        tree.commit(&changes);
        segments.commit(&changes);
        let deleted = Instant::now();
        if !interval.is_zero() {
            assert!(!exact(&segments.store.snapshot()), "round {round}: counts exact before the interval");
        }
        while !exact(&segments.store.snapshot()) {
            assert!(deleted.elapsed() < interval + Duration::from_secs(2), "round {round}: the counts did not settle");
            std::thread::sleep(Duration::from_micros(200));
        }
        longest = longest.max(deleted.elapsed());
        assert!(deleted.elapsed() >= interval.mul_f64(0.9), "round {round}: settled before the interval");
    }
    assert_eq!(segments.store.metrics.seal_commits.load(Ordering::Relaxed), seals, "nothing sealed");
    println!("P31QUIET interval {interval:?}: the counts of 3 x 30 deletes were exact at most {longest:?} after the delete, with no seal");
    drop(segments);
    p13_switches_off();
    for set in [spike_set_fixed, spike_set_blocked, spike_set_delta_terms, spike_set_merge_runs, spike_set_slots] {
        set(false);
    }
}

/// P31: how stale the frequencies get, and for how long, under one load after another. Each ends
/// with a quiet wait for the timer.
fn p31_load(
    segments: &SegmentSide,
    workload: &mut Workload<'_>,
    queries: &[QuerySpec],
) {
    let name = segments.name();
    let store = &segments.store;
    let keys = keys_of(queries);
    let names: Vec<&str> = keys.iter().map(String::as_str).collect();
    let settles = super::settling::spike_settle_counts();
    // (label, kind, commits, commits a second: 0 for as fast as it goes)
    let loads = [
        ("1000 deletes, then quiet", Kind::Delete, 1_000usize, 0u64),
        ("updates, 1,000 a second", Kind::Update, 12_000, 1_000),
        ("updates, as fast as it goes", Kind::Update, 400_000, 0),
        ("deletes, 100,000 a second", Kind::Delete, 300_000, 100_000),
        ("deletes, as fast as it goes", Kind::Delete, 300_000, 0),
    ];
    for (label, kind, commits, rate) in loads {
        segments.rest();
        super::settling::COUNTERS.take();
        store.settle_publishes.lock().unwrap().clear();
        let seals = store.metrics.seal_commits.load(Ordering::Relaxed);
        let done = AtomicBool::new(false);
        let mut log: Vec<(u64, Instant)> = Vec::with_capacity(commits);
        let mut latencies: Vec<u64> = Vec::with_capacity(commits);
        let writing = Instant::now();
        let mut wall = Duration::ZERO;
        let (most_unsettled, worst, looks) = std::thread::scope(|scope| {
            let (done, names) = (&done, &names);
            let sampler = scope.spawn(move || {
                let mut most_unsettled = 0u64;
                let mut worst = (0u64, 0u64, "", 0f64);
                let mut looks = 0;
                let mut last = Instant::now();
                while !done.load(Ordering::Relaxed) {
                    let version = store.snapshot();
                    most_unsettled = most_unsettled.max(version.unsettled());
                    if last.elapsed() > Duration::from_millis(100) {
                        looks += 1;
                        for (key, excess) in names.iter().zip(version.dead_held_holding(names)) {
                            let exact = version.document_frequency(key) - excess;
                            if excess > worst.0 {
                                (worst.0, worst.1, worst.2) = (excess, exact, *key);
                            }
                            worst.3 = worst.3.max(excess as f64 / exact.max(1) as f64);
                        }
                        last = Instant::now();
                    }
                    drop(version);
                    std::thread::sleep(Duration::from_millis(2));
                }
                (most_unsettled, worst, looks)
            });
            for at in 0..commits {
                if rate > 0 {
                    let due = Duration::from_secs_f64(at as f64 / rate as f64);
                    while writing.elapsed() < due {
                        std::hint::spin_loop();
                    }
                }
                let changes = workload.changes(kind, 1);
                latencies.push(segments.commit(&changes).apply.as_nanos() as u64);
                log.push((store.snapshot().commit_sequence, Instant::now()));
            }
            wall = writing.elapsed();
            let quiet = Instant::now();
            while settles && store.snapshot().unsettled() > 0 {
                assert!(quiet.elapsed() < Duration::from_secs(60), "the counts did not settle");
                std::thread::sleep(Duration::from_millis(1));
            }
            // The publish is noted just after its version can be read.
            std::thread::sleep(Duration::from_millis(5));
            done.store(true, Ordering::Relaxed);
            sampler.join().unwrap()
        });
        latencies.sort_unstable();
        // From each commit to the first publish that covers it.
        let publishes = store.settle_publishes.lock().unwrap().clone();
        let mut lags: Vec<u64> = Vec::with_capacity(log.len());
        let mut covering = publishes.iter().filter_map(|publish| Some((publish.through?, publish.at))).peekable();
        for &(sequence, committed) in &log {
            while covering.next_if(|(through, _)| *through < sequence).is_some() {}
            if let Some((_, at)) = covering.peek() {
                lags.push(at.saturating_duration_since(committed).as_nanos() as u64);
            }
        }
        let uncovered = log.len() - lags.len();
        lags.sort_unstable();
        let milliseconds = |at: f64| if lags.is_empty() { f64::NAN } else { percentile(&lags, at) as f64 / 1e6 };
        println!(
            "P31LOAD side={name} load=\"{label}\": {commits} commits in {:.2} s, apply us p50 {:.1} p99 {:.1} max {:.1}; from a commit to exact counts ms p50 {:.1} p99 {:.1} longest {:.1} ({uncovered} never covered by a publish); most deletes unsettled {most_unsettled}; largest excess seen in {looks} looks {} over an exact {} ({:?}), largest relative {:.2}%; {} seals; {} publishes of counts alone",
            wall.as_secs_f64(),
            percentile(&latencies, 0.5) as f64 / 1e3,
            percentile(&latencies, 0.99) as f64 / 1e3,
            *latencies.last().unwrap() as f64 / 1e3,
            milliseconds(0.5),
            milliseconds(0.99),
            milliseconds(1.0),
            worst.0,
            worst.1,
            worst.2,
            worst.3 * 100.0,
            store.metrics.seal_commits.load(Ordering::Relaxed) - seals,
            publishes.iter().filter(|publish| !publish.with_seal).count(),
        );
        println!("P31LOAD side={name} load=\"{label}\": {}", super::settling::COUNTERS.take());
        println!("P31LOAD side={name} load=\"{label}\" at its end: {}", segments.state());
        memory_report(segments, label);
    }
}

/// P31: the term queries of P14 with the same segments and the same writes on every side, with
/// and without room made for the hits at once. The layout is the same because every seal and
/// merge is waited for while ingesting, and the writer commits a fixed number of updates.
fn p31_tail(
    run: &Run<'_>,
    workload: &mut Workload<'_>,
    queries: &[QuerySpec],
) {
    let name = run.side.name();
    let reserved = super::settling::spike_reserve_results();
    let terms: Vec<(usize, &QuerySpec)> = queries
        .iter()
        .filter(|query| P14_SHAPES[0].1.contains(&query.shape))
        .map(|query| (0, query))
        .collect();
    println!("P31TAIL side={name} {}", run.side.state());
    for (readers, rate) in [(1, None), (4, None), (4, Some(1_000u64))] {
        for round in 0..3 {
            for reserve in [false, true] {
                super::settling::spike_set_reserve_results(reserve);
                if rate.is_some() {
                    run.side.rest();
                }
                let interval = run.p14_interval(workload, &terms, readers, rate, 4.0);
                let mut samples = interval.queries[0].clone();
                println!(
                    "P31TAIL side={name} readers={readers} writes={} round={round} reserve={reserve}: term us {} samples={}",
                    rate.unwrap_or(0),
                    summary(&mut samples),
                    samples.len(),
                );
            }
        }
        println!("P31TAIL side={name} {}", run.side.state());
    }
    super::settling::spike_set_reserve_results(reserved);
}

/// P33: the dictionaries of the sealed segments: their size, how many leaves queries read, and the
/// time of single lookups with everything in memory.
fn p33_dictionary(
    segments: &SegmentSide,
    queries: &[QuerySpec],
    lines: &[String],
) {
    segments.rest();
    let version = segments.store.snapshot();
    let sealed: Vec<Arc<Segment>> = version
        .containers
        .iter()
        .filter_map(|container| match &container.data {
            ContainerData::Sealed(segment) => Some(segment.clone()),
            ContainerData::Frozen(_) => None,
        })
        .collect();
    let live = version.live_documents.max(1) as f64;
    drop(version);
    let sizes: Vec<dictionary::Size> = sealed.iter().map(|segment| segment.dictionary_size()).collect();
    let terms: usize = sealed.iter().map(|segment| segment.term_count()).sum();
    let sum = |of: fn(&dictionary::Size) -> usize| sizes.iter().map(of).sum::<usize>() as f64;
    println!(
        "P33SIZE {} segments, {terms} terms, {:.3} a document; dictionary {:.1} B/doc in {} leaves, {:.1} used, {:.1} B a term; inner nodes {:.3} B/doc, {} of them, at most {} levels; by segment (terms, leaves, inner bytes): {:?}",
        sealed.len(),
        terms as f64 / live,
        sum(|size| size.leaf_bytes) / live,
        sum(|size| size.leaves),
        sum(|size| size.used_bytes) / live,
        sum(|size| size.leaf_bytes) / terms as f64,
        sum(|size| size.inner_bytes) / live,
        sum(|size| size.inner_nodes),
        sizes.iter().map(|size| size.levels).max().unwrap_or(0),
        sealed.iter().zip(&sizes).map(|(segment, size)| (segment.term_count(), size.leaves, size.inner_bytes)).collect::<Vec<_>>(),
    );
    if dictionary::spike_dictionary_leaf() > 0 {
        dictionary::count_leaves(true);
        dictionary::take_leaves_read();
        for (mode, name) in [(Mode::Plain, "all hits"), (Mode::TopScore, "limit 10 by score"), (Mode::First, "first 10")] {
            for shape in SHAPES {
                let mut read: Vec<u64> = queries
                    .iter()
                    .filter(|query| query.shape == shape)
                    .map(|query| {
                        segments.search(query, mode);
                        dictionary::take_leaves_read()
                    })
                    .collect();
                read.sort_unstable();
                println!(
                    "P33LEAVES shape={shape} mode=\"{name}\" over {} segments: p50 {} max {} mean {:.1}",
                    sealed.len(),
                    percentile(&read, 0.5),
                    read.last().unwrap_or(&0),
                    read.iter().sum::<u64>() as f64 / read.len().max(1) as f64
                );
            }
        }
    }
    // Words of random texts, as often as texts hold them; the same with a letter changed, which
    // mostly no segment holds; the rarest kind, each word of the dictionary as likely.
    let analyzer = &config().analyzer;
    let mut rng = Rng(23);
    let mut common: Vec<String> = Vec::new();
    while common.len() < 4_000 {
        let tokens = analyzer.tokens(&lines[rng.below(1_000_000.min(lines.len() as u64)) as usize]);
        if !tokens.is_empty() {
            common.push(tokens[rng.below(tokens.len() as u64) as usize].clone());
        }
    }
    let absent: Vec<String> = common.iter().map(|word| format!("{}q{}", &word[..word.floor_char_boundary(word.len() / 2)], &word[word.floor_char_boundary(word.len() / 2)..])).collect();
    let largest = sealed.iter().max_by_key(|segment| segment.term_count()).expect("a sealed segment");
    let mut any: Vec<String> = Vec::new();
    let mut text = Vec::new();
    for _ in 0..4_000 {
        let ordinal = rng.below(largest.term_count() as u64) as usize;
        largest.term_text(ordinal, &mut text);
        any.push(String::from_utf8(text.clone()).expect("terms are text"));
    }
    for round in 0..3 {
        for (name, words) in [("words of texts", &common), ("absent words", &absent), ("any term", &any)] {
            let mut each = Vec::with_capacity(words.len());
            let mut found = 0u64;
            let clock = Instant::now();
            for word in words {
                found += u64::from(std::hint::black_box(largest.find_entry(word)).is_some());
            }
            let together = clock.elapsed().as_nanos() as f64 / words.len() as f64;
            for word in words.iter().rev() {
                let clock = Instant::now();
                std::hint::black_box(largest.find_entry(word));
                each.push(clock.elapsed().as_nanos() as u64);
            }
            each.sort_unstable();
            println!(
                "P33FIND round={round} {name}, {found} of {} found, in the largest segment ({} terms): {together:.0} ns each timed together; one by one p50 {} p99 {} ns",
                words.len(),
                largest.term_count(),
                percentile(&each, 0.5),
                percentile(&each, 0.99),
            );
        }
        let mut by_ordinal: Vec<usize> = (0..4_000).map(|_| rng.below(largest.term_count() as u64) as usize).collect();
        let clock = Instant::now();
        for &ordinal in &by_ordinal {
            std::hint::black_box(largest.entry(ordinal));
        }
        println!("P33FIND round={round} an entry by its ordinal: {:.0} ns each timed together", clock.elapsed().as_nanos() as f64 / by_ordinal.len() as f64);
        by_ordinal.clear();
        for letters in [2usize, 4] {
            let mut times = Vec::new();
            let (mut seen, mut leaves) = (0u64, 0u64);
            let prefixes: Vec<&str> = common.iter().filter(|word| word.len() > letters && word.is_ascii()).map(|word| &word[..letters]).take(200).collect();
            for prefix in &prefixes {
                dictionary::count_leaves(false);
                let clock = Instant::now();
                largest.for_each_term_with_prefix(prefix, |_, _, documents| seen += u64::from(std::hint::black_box(documents) > 0));
                times.push(clock.elapsed().as_nanos() as u64);
                dictionary::count_leaves(true);
                largest.for_each_term_with_prefix(prefix, |_, _, _| {});
                leaves += dictionary::take_leaves_read();
            }
            println!(
                "P33PREFIX round={round} {letters} letters, {:.0} terms and {:.2} leaves each, largest segment, us: {}",
                seen as f64 / prefixes.len() as f64,
                leaves as f64 / prefixes.len() as f64,
                summary(&mut times)
            );
        }
        for distance in [1u8, 2] {
            let mut times = Vec::new();
            let (mut seen, mut leaves) = (0u64, 0u64);
            let words: Vec<&String> = common.iter().filter(|word| word.len() >= 5 && word.is_ascii()).take(60).collect();
            for word in &words {
                dictionary::count_leaves(false);
                let clock = Instant::now();
                largest.for_each_term_within(word, distance, |_, entry| seen += u64::from(std::hint::black_box(entry.documents) > 0));
                times.push(clock.elapsed().as_nanos() as u64);
                dictionary::count_leaves(true);
                largest.for_each_term_within(word, distance, |_, _| {});
                leaves += dictionary::take_leaves_read();
            }
            println!(
                "P33FUZZY round={round} distance {distance}, {:.1} terms and {:.1} leaves each, largest segment, us: {}",
                seen as f64 / words.len() as f64,
                leaves as f64 / words.len() as f64,
                summary(&mut times)
            );
        }
        dictionary::count_leaves(false);
    }
}

/// P33: the forms a dictionary is written in: leaf size (0 for the arrays), terms from one whole
/// term to the next, and whether a merge of arrays walks them side by side.
const P33_FORMS: [(usize, usize, bool); 8] = [
    (0, 16, false),
    (0, 16, true),
    (4_096, 16, false),
    (16_384, 16, false),
    (65_536, 16, false),
    (4_096, 1, false),
    (16_384, 1, false),
    (65_536, 1, false),
];

fn p33_set((leaf, restart, cursors): (usize, usize, bool)) {
    dictionary::spike_set_dictionary(leaf, restart);
    dictionary::spike_set_merge_by_cursors(cursors);
}

/// The analysed texts `range` of `lines` as a segment of slots, in the form set.
fn p33_seal(documents: &[Arc<Doc>]) -> Segment {
    let rows = documents
        .iter()
        .enumerate()
        .map(|(slot, document)| Row {
            entity: slot as u64,
            maximum_frequency: document.max_freq,
            tokens: document.tokens,
        })
        .collect();
    Segment::build_slots(rows, documents.iter().enumerate().map(|(slot, document)| (slot as u64, &**document)))
}

/// Edits from `left` to `right`, the slow way.
fn p33_distance(
    left: &str,
    right: &str,
) -> usize {
    let right: Vec<char> = right.chars().collect();
    let mut row: Vec<usize> = (0..=right.len()).collect();
    for (i, left) in left.chars().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, right) in right.iter().enumerate() {
            let best = (diagonal + usize::from(left != *right)).min(row[j] + 1).min(row[j + 1] + 1);
            diagonal = std::mem::replace(&mut row[j + 1], best);
        }
    }
    row[right.len()]
}

/// P33: the dictionary in every form against a model made from the documents: exact, absent and
/// prefix lookups, fuzzy ones at distances 1 and 2, every ordinal and every posting, in segments
/// as sealed and after merges with deletes.
#[test]
#[ignore = "spike P33: needs FTB_CORPUS"]
fn ftp33_dictionaries_agree() {
    let each = env_u64("FTB_DOCS", 1_500) as usize;
    let lines = load_lines(each * 6);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let mut documents: Vec<Arc<Doc>> = lines.iter().filter_map(|line| doc_of(analyzer, line)).collect();
    // A term longer than the smallest leaf, and terms around it.
    let long = "z".repeat(9_000);
    let terms = [long[..4_000].to_owned(), long.clone(), format!("{long}a"), "\u{e9}t\u{e9}".to_owned()];
    for (at, term) in terms.iter().enumerate() {
        let mut document = (*documents[at]).clone();
        document.terms.push(DocTerm::new(ArcStr::from(term.as_str()), 1, Box::new([1])));
        document.terms.sort_unstable_by(|a, b| a.term.cmp(&b.term));
        documents[at] = Arc::new(document);
    }
    p13_switches();
    spike_set_blocked(true);
    spike_set_slots(true);
    let parts: Vec<&[Arc<Doc>]> = documents.chunks(each).filter(|part| !part.is_empty()).collect();
    let deleted: Vec<DeleteSet> = parts
        .iter()
        .enumerate()
        .map(|(part, documents)| {
            let mut set = DeleteSet::default();
            (0..documents.len() as u64).filter(|slot| (slot * 7 + part as u64) % 5 == 0).for_each(|slot| set.insert(slot));
            set
        })
        .collect();
    type Model = BTreeMap<String, Vec<(u64, u32)>>;
    let model_of = |documents: &[Arc<Doc>]| -> Model {
        let mut model = Model::new();
        for (slot, document) in documents.iter().enumerate() {
            for term in &document.terms {
                model.entry(term.term.to_string()).or_default().push((slot as u64, term.freq));
            }
        }
        model
    };
    let survivors = |parts: std::ops::Range<usize>| -> Vec<Arc<Doc>> {
        parts
            .flat_map(|part| {
                let deleted = &deleted[part];
                parts_of(&documents, each, part).iter().enumerate().filter(|(slot, _)| !deleted.contains(*slot as u64)).map(|(_, document)| document.clone())
            })
            .collect()
    };
    let half = parts.len() / 2;
    let merged_models = [model_of(&survivors(0..half)), model_of(&survivors(half..parts.len())), model_of(&survivors(0..parts.len()))];
    let sealed_model = model_of(parts[0]);
    let (mut lookups, mut prefixes, mut fuzzy, mut postings) = (0u64, 0u64, 0u64, 0u64);
    let mut compare = |segment: &Segment, model: &Model, name: &str| {
        assert_eq!(segment.term_count(), model.len(), "{name}: terms");
        let held: Vec<&String> = model.keys().collect();
        let mut text = Vec::new();
        for (ordinal, (term, expected)) in model.iter().enumerate() {
            let entry = segment.find_entry(term).unwrap_or_else(|| panic!("{name}: {term:.20?} is not found"));
            assert_eq!((entry.ordinal as usize, entry.documents as usize), (ordinal, expected.len()), "{name}: the entry of {term:.20?}");
            assert_eq!(segment.entry(ordinal), entry, "{name}: the entry of ordinal {ordinal}");
            segment.term_text(ordinal, &mut text);
            assert!(text == term.as_bytes(), "{name}: the text of ordinal {ordinal}");
            let mut cursor = segment.cursor_of(entry);
            for &(slot, frequency) in expected {
                assert_eq!((cursor.doc(), cursor.frequency()), (slot, frequency), "{name}: a posting of {term:.20?}");
                cursor.next();
                postings += 1;
            }
            assert_eq!(cursor.doc(), u64::MAX, "{name}: {term:.20?} has more postings");
            for absent in [format!("{term}!"), term[..term.floor_char_boundary(term.len() - 1)].to_owned(), format!("{}~", &term[..term.floor_char_boundary(term.len() / 2)])] {
                assert_eq!(segment.find_entry(&absent).is_some(), model.contains_key(&absent), "{name}: {absent:.20?}");
                lookups += 1;
            }
            lookups += 1;
        }
        assert!(segment.terms_with_df().map(|(term, held)| (term.to_string(), held as usize)).eq(model.iter().map(|(term, held)| (term.clone(), held.len()))), "{name}: the walk over all terms");
        let mut starts: Vec<String> = vec![String::new(), "~".to_owned(), "zzzz".to_owned(), "\u{10ffff}".to_owned()];
        for term in held.iter().step_by(7) {
            starts.extend([1, 2, 3, 5].map(|letters| term.chars().take(letters).collect()));
        }
        starts.sort_unstable();
        starts.dedup();
        for prefix in &starts {
            let expected = model.range(prefix.clone()..).take_while(|(term, _)| term.starts_with(prefix.as_str())).map(|(term, held)| (term.clone(), held.len() as u32));
            let mut found = Vec::new();
            segment.for_each_term_with_prefix(prefix, |_, term, documents| found.push((term.to_owned(), documents)));
            assert!(expected.eq(found.iter().cloned()), "{name}: the prefix {prefix:.20?}");
            prefixes += 1;
        }
        for (at, target) in held.iter().filter(|term| (3..30).contains(&term.len())).step_by(model.len() / 25).enumerate() {
            // Words as they are, and with a letter changed.
            let target = if at % 2 == 0 { (*target).clone() } else { target.chars().skip(1).chain(['e']).collect() };
            for distance in [1u8, 2] {
                let expected = model.iter().filter(|(term, _)| p33_distance(&target, term) <= usize::from(distance)).map(|(term, held)| (term.clone(), held.len() as u32));
                let mut found = Vec::new();
                segment.for_each_term_within(&target, distance, |term, entry| found.push((String::from_utf8(term.to_vec()).unwrap(), entry.documents)));
                assert!(expected.eq(found.iter().cloned()), "{name}: within {distance} of {target:?}");
                fuzzy += 1;
            }
        }
    };
    for form in P33_FORMS {
        p33_set(form);
        let name = format!("leaves of {} B, whole every {}, arrays by cursors {}", form.0, form.1, form.2);
        let sealed: Vec<Segment> = parts.iter().map(|part| p33_seal(part)).collect();
        compare(&sealed[0], &sealed_model, &format!("{name}, sealed"));
        let inputs: Vec<(&Segment, &DeleteSet)> = sealed.iter().zip(&deleted).collect();
        let first = Segment::merge(&inputs[..half]).expect("documents survive");
        let second = Segment::merge(&inputs[half..]).expect("documents survive");
        compare(&first, &merged_models[0], &format!("{name}, merged"));
        compare(&second, &merged_models[1], &format!("{name}, merged"));
        let none = DeleteSet::default();
        let all = Segment::merge(&[(&first, &none), (&second, &none)]).expect("documents survive");
        compare(&all, &merged_models[2], &format!("{name}, merged twice"));
        let size = all.dictionary_size();
        println!("P33AGREE {name}: {} terms, {size:?}", all.term_count());
    }
    println!("P33AGREE {lookups} lookups, {prefixes} prefixes, {fuzzy} fuzzy lookups and {postings} postings equal the model");
    spike_set_blocked(false);
    spike_set_slots(false);
    p13_switches_off();
}

fn parts_of(
    documents: &[Arc<Doc>],
    each: usize,
    part: usize,
) -> &[Arc<Doc>] {
    &documents[part * each..((part + 1) * each).min(documents.len())]
}

/// P33: what a seal and a merge take in each form, on the same documents: 16 heads sealed, the
/// four merges of four of them, the merge of those four, and one of four large segments.
#[test]
#[ignore = "spike P33: needs FTB_CORPUS"]
fn ftp33_build_times() {
    let rounds = env_u64("FTP_ROUNDS", 5) as usize;
    let large = env_u64("FTP_LARGE", 60_000) as usize;
    const HEAD: usize = 1_200;
    let lines = load_lines(large * 4);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let documents: Vec<Arc<Doc>> = lines.iter().filter_map(|line| doc_of(analyzer, line)).collect();
    p13_switches();
    spike_set_blocked(true);
    spike_set_slots(true);
    let none = DeleteSet::default();
    let merge = |inputs: &[Segment]| Segment::merge(&inputs.iter().map(|segment| (segment, &none)).collect::<Vec<_>>()).expect("documents");
    let mut times: BTreeMap<(usize, usize), Vec<u64>> = BTreeMap::new();
    for round in 0..rounds {
        for step in 0..P33_FORMS.len() {
            let form = (step + round) % P33_FORMS.len();
            p33_set(P33_FORMS[form]);
            let mut note = |what: usize, clock: Instant| times.entry((what, form)).or_default().push(clock.elapsed().as_nanos() as u64);
            let sealed: Vec<Segment> = (0..16)
                .map(|head| {
                    let clock = Instant::now();
                    let segment = p33_seal(parts_of(&documents, HEAD, head));
                    note(0, clock);
                    segment
                })
                .collect();
            let merged: Vec<Segment> = sealed
                .chunks(4)
                .map(|inputs| {
                    let clock = Instant::now();
                    let segment = merge(inputs);
                    note(1, clock);
                    segment
                })
                .collect();
            let clock = Instant::now();
            drop(merge(&merged));
            note(2, clock);
            let inputs: Vec<Segment> = (0..4).map(|part| p33_seal(parts_of(&documents, large.min(documents.len() / 4), part))).collect();
            let clock = Instant::now();
            drop(merge(&inputs));
            note(3, clock);
        }
    }
    for (what, name) in ["seal of 1,200 documents", "merge into 4,800", "merge into 19,200", "merge into 240,000"].into_iter().enumerate() {
        for (form, (leaf, restart, cursors)) in P33_FORMS.into_iter().enumerate() {
            let mut samples = times.remove(&(what, form)).unwrap();
            println!("P33BUILD {name}; leaves of {leaf} B, whole every {restart}, arrays by cursors {cursors}: us {} samples={}", summary(&mut samples), samples.len());
        }
    }
    spike_set_blocked(false);
    spike_set_slots(false);
    p13_switches_off();
}

/// P31: the time one query takes to add up its keys' frequencies, by shape.
fn p31_key_times(
    version: &Version<Hybrid>,
    queries: &[QuerySpec],
) {
    for shape in SHAPES {
        let mut times: Vec<u64> = Vec::new();
        for query in queries.iter().filter(|query| query.shape == shape) {
            if matches!(query.segment, Query::Prefix(_)) {
                continue;
            }
            let keys = keys_of(std::slice::from_ref(query));
            for _ in 0..20 {
                let clock = Instant::now();
                for key in &keys {
                    std::hint::black_box(version.document_frequency(key));
                }
                times.push(clock.elapsed().as_nanos() as u64);
            }
        }
        if !times.is_empty() {
            println!("P31KEYS shape={shape} adding up the keys' frequencies, us: {} samples={}", summary(&mut times), times.len());
        }
    }
}

/// P30: readers hold versions while the writer goes on appending to the head those versions read:
/// every version's hits, and their scores to the last bit, stay what they were when it was
/// published, and the hits are those of a scan of the texts it was made of. The writer mixes
/// single documents and batches, aborts some writes, and seals and merges run.
#[test]
#[ignore = "spike P30: needs FTB_CORPUS"]
fn ftp30_held_versions() {
    let documents = env_u64("FTB_DOCS", 3_000) as usize;
    let commits = env_u64("FTP_COMMITS", 6_000) as usize;
    let readers = env_u64("FTP_READERS", 6) as usize;
    const VERSIONS_EACH: usize = 12;
    let lines = load_lines(documents * 4);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let queries = query_set(analyzer, &lines[..documents], env_u64("FTP_QUERIES", 3) as usize, 11);
    p13_switches();
    spike_set_fixed(true);
    spike_set_blocked(true);
    spike_set_delta_terms(true);
    spike_set_merge_runs(true);
    spike_set_slots(true);
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 20_000) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, 4, 2);
    let mut workload = Workload::new(&lines, documents + commits * 20, 7);
    for _ in 0..documents / 100 {
        segments.commit(&workload.changes(Kind::Create, 100));
    }
    struct Held {
        version: Arc<Version<Hybrid>>,
        answers: Vec<Vec<(u64, u64)>>,
        frequencies: Vec<u64>,
    }
    // P31: the scores take the logarithm's floor, so the frequencies are compared themselves.
    let keys = keys_of(&queries);
    let frequencies = |version: &Arc<Version<Hybrid>>| -> Vec<u64> {
        keys.iter().map(|key| version.document_frequency(key)).collect()
    };
    let answers = |version: &Arc<Version<Hybrid>>| -> Vec<Vec<(u64, u64)>> {
        queries
            .iter()
            .map(|query| {
                let mut hits: Vec<(u64, u64)> = search_segments(version, &query.segment, true, Want::All, imbl_terms_with_prefix)
                    .into_iter()
                    .map(|(entity, score)| (entity, score.to_bits()))
                    .collect();
                hits.sort_unstable();
                hits
            })
            .collect()
    };
    let (versions_read, reads, reads_overtaken) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut senders = Vec::new();
        for _ in 0..readers {
            let (sender, receiver) = std::sync::mpsc::channel::<Held>();
            senders.push(sender);
            let frequencies = &frequencies;
            let (answers, versions_read, reads, reads_overtaken, done) = (&answers, &versions_read, &reads, &reads_overtaken, &done);
            scope.spawn(move || {
                let mut held: std::collections::VecDeque<Held> = std::collections::VecDeque::new();
                loop {
                    let last = done.load(Ordering::SeqCst);
                    while let Ok(one) = receiver.try_recv() {
                        versions_read.fetch_add(1, Ordering::Relaxed);
                        held.push_back(one);
                        if held.len() > VERSIONS_EACH {
                            held.pop_front();
                        }
                    }
                    for one in &held {
                        let head = &one.version.head;
                        let overtaken = head.shared.as_ref().is_some_and(|shared| shared.handed_out() > head.slots);
                        assert!(
                            answers(&one.version) == one.answers,
                            "version {} answers differently after later writes",
                            one.version.commit_sequence
                        );
                        assert!(
                            frequencies(&one.version) == one.frequencies,
                            "version {} has other frequencies after later writes",
                            one.version.commit_sequence
                        );
                        reads.fetch_add(1, Ordering::Relaxed);
                        reads_overtaken.fetch_add(u64::from(overtaken), Ordering::Relaxed);
                    }
                    if last {
                        return;
                    }
                    std::thread::yield_now();
                }
            });
        }
        // The readers stop whatever happens here.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _stop = Stop(&done);
        for commit in 0..commits {
            let kind = [Kind::Create, Kind::Update, Kind::Update, Kind::Delete][commit % 4];
            let count = if commit % 10 == 0 { 20 } else { 1 };
            segments.commit(&workload.changes(kind, count));
            if commit % 5 == 0 {
                let version = segments.store.snapshot();
                let found = answers(&version);
                for (query, found) in queries.iter().zip(&found) {
                    let expected = workload.scan(analyzer, &models, query);
                    assert!(found.iter().map(|hit| hit.0).eq(expected.iter().copied()), "commit {commit}: hits differ from the scan on {:?}", query.model);
                }
                let _ = senders[commit / 5 % readers].send(Held { frequencies: frequencies(&version), version, answers: found });
            }
        }
    });
    let (reads, overtaken) = (reads.into_inner(), reads_overtaken.into_inner());
    println!(
        "P30HELD {commits} writer commits; {} versions held by {readers} readers and read again {reads} times, {overtaken} of them with later documents in the version's own head; hits and scores identical each time; {}",
        versions_read.into_inner(),
        segments.state()
    );
    if super::shared_head::spike_shared_head() {
        assert!(overtaken > 0, "no version was read after its head had grown");
    }
    drop(segments);
    p13_switches_off();
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_slots(false);
}

/// SPIKE P24: how far stale frequencies and the scores they give are from the exact ones, per
/// side (segments, buffered tree).
#[derive(Default)]
struct Drift {
    frequencies: [u64; 2],
    frequencies_off: [u64; 2],
    largest_excess: [u64; 2],
    largest_relative_excess: [f64; 2],
    excess_sum: [u64; 2],
    exact_sum: [u64; 2],
    scores: [u64; 2],
    scores_off: [u64; 2],
    largest_score_error: [f64; 2],
    score_error_sum: [f64; 2],
    rankings: [u64; 2],
    top_order_changed: [u64; 2],
    top_set_changed: [u64; 2],
    dead_share_most: f64,
}

impl Drift {
    fn compare_frequency(
        &mut self,
        side: usize,
        stale: u64,
        exact: u64,
    ) {
        let excess = stale - exact;
        self.frequencies[side] += 1;
        self.frequencies_off[side] += u64::from(excess > 0);
        self.largest_excess[side] = self.largest_excess[side].max(excess);
        if exact > 0 {
            self.largest_relative_excess[side] = self.largest_relative_excess[side].max(excess as f64 / exact as f64);
        }
        self.excess_sum[side] += excess;
        self.exact_sum[side] += exact;
    }

    /// `ours` and `theirs` by id: the same hits, by assertion.
    fn compare_scores(
        &mut self,
        side: usize,
        ours: &[(u64, f64)],
        theirs: &[(u64, f64)],
    ) {
        for (a, b) in ours.iter().zip(theirs) {
            assert_eq!(a.0, b.0, "stale frequencies change scores, never hits");
            let error = (a.1 - b.1).abs() / b.1.abs().max(1e-12);
            self.scores[side] += 1;
            self.scores_off[side] += u64::from(error > 1e-9);
            self.largest_score_error[side] = self.largest_score_error[side].max(error);
            self.score_error_sum[side] += error;
        }
        let top = |hits: &[(u64, f64)]| -> Vec<u64> {
            let mut ranked = hits.to_vec();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.into_iter().take(10).map(|hit| hit.0).collect()
        };
        let (mine, exact) = (top(ours), top(theirs));
        self.rankings[side] += 1;
        self.top_order_changed[side] += u64::from(mine != exact);
        let (mut mine_set, mut exact_set) = (mine.clone(), exact.clone());
        mine_set.sort_unstable();
        exact_set.sort_unstable();
        self.top_set_changed[side] += u64::from(mine_set != exact_set);
    }

    fn report(&self) -> String {
        let mut out = format!("largest share of deleted documents still held by the segments at a check {:.1}%", self.dead_share_most * 100.0);
        for (side, name) in ["segments", "buffered"].into_iter().enumerate() {
            out.push_str(&format!(
                "; {name}: frequencies above the exact one {} of {} (largest excess {}, largest relative {:.1}%, total excess {:.2}% of the exact total), scores off {} of {} (largest relative error {:.2}%, mean {:.4}%), top 10 by score changed in order {} and in membership {} of {} scored queries",
                self.frequencies_off[side],
                self.frequencies[side],
                self.largest_excess[side],
                self.largest_relative_excess[side] * 100.0,
                self.excess_sum[side] as f64 * 100.0 / self.exact_sum[side].max(1) as f64,
                self.scores_off[side],
                self.scores[side],
                self.largest_score_error[side] * 100.0,
                self.score_error_sum[side] * 100.0 / self.scores[side].max(1) as f64,
                self.top_order_changed[side],
                self.top_set_changed[side],
                self.rankings[side],
            ));
        }
        out
    }
}

/// P11: `FTP_POSITIONS=none` (mode 2, no positions stored anywhere) or as built (mode 0). With
/// none, the phrase queries are dropped: nothing can answer them.
fn no_positions_switch(queries: &mut Vec<QuerySpec>) -> u8 {
    let positions = if std::env::var("FTP_POSITIONS").as_deref() == Ok("none") { 2 } else { 0 };
    spike_set_positions(positions);
    if positions == 2 {
        let before = queries.len();
        queries.retain(|query| !matches!(query.model, Shape::Phrase(_)));
        println!("P11 no positions stored: {} of {before} queries kept (phrases dropped)", queries.len());
    }
    positions
}

/// P9: the BM25STD score a query gives one document, from the documents alone (no index): the
/// statistics are counted over the live documents, the keys are the query's as the sides expand
/// them, and the formula is the one the sides call ([`bm25_term`], [`bm25_idf`]).
struct Bm25Model {
    documents: u64,
    total_length: u64,
    holding: HashMap<String, u64>,
}

impl Bm25Model {
    fn new<'d>(live: impl Iterator<Item = &'d Doc>) -> Self {
        let (mut documents, mut total_length, mut holding) = (0u64, 0u64, HashMap::<String, u64>::new());
        for doc in live {
            documents += 1;
            total_length += u64::from(doc.tokens);
            for term in &doc.terms {
                *holding.entry(term.term.to_string()).or_default() += 1;
            }
        }
        Self {
            documents,
            total_length,
            holding,
        }
    }

    fn score(
        &self,
        query: &Query,
        doc: &Doc,
    ) -> f64 {
        let average = self.total_length as f64 / self.documents as f64;
        let part = |key: &str| -> f64 {
            match doc.terms.binary_search_by(|term| term.term.as_str().cmp(key)) {
                Ok(at) => bm25_term(
                    bm25_idf(self.documents, self.holding[key]),
                    f64::from(doc.terms[at].freq),
                    doc.tokens,
                    average,
                ),
                Err(_) => 0.0,
            }
        };
        match query {
            Query::Term(keys) => keys.iter().map(|key| part(key)).sum(),
            Query::And(children) | Query::Or(children) => children.iter().flatten().map(|key| part(key)).sum(),
            Query::Phrase(tokens) => tokens.iter().map(|key| part(key)).sum(),
            Query::Prefix(prefix) => {
                let mut terms: Vec<&String> = self
                    .holding
                    .keys()
                    .filter(|term| term.starts_with(prefix.as_str()) && term.as_bytes()[0] > 6)
                    .collect();
                terms.sort_unstable();
                terms.into_iter().map(|key| part(key)).sum()
            }
        }
    }
}

/// P9: BM25STD on the three sides (the plain tree by cursors, segments by slot as in P8, the
/// buffered tree by entity as in P7): hit sets against the scan, every score against the
/// document-only model and against the tree's, and the statistics (documents, total length,
/// each query key's document count) against the model, through the usual write rounds.
#[test]
#[ignore = "spike P9: needs FTB_CORPUS"]
fn ftp9_agree() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let analysed: Vec<Option<Arc<Doc>>> = lines.iter().map(|line| doc_of(analyzer, line)).collect();
    let queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    spike_set_bm25(true);
    crate::index::falkordb::text::spike_set_length_in_posting(env_u64("FTP_BM25_LENGTH_IN_POSTING", 0) == 1);
    spike_set_fixed(true);
    spike_set_blocked(true);
    spike_set_delta_terms(true);
    spike_set_merge_runs(true);
    spike_set_slots(true);
    let tree = TreeSide::new();
    let seal_tokens = env_u64("FTP_SEAL_TOKENS", 4096) as usize;
    let k = env_u64("FTP_K", 4) as usize;
    let segments = SegmentSide::new(&[], seal_tokens, seal_tokens as f64 / 55.0, k, 2);
    let buffered = BufferedSide::with_ids(env_u64("FTP_HEAD_TOKENS", 4096) as usize, IDS_ENTITY);
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let (mut compared, mut worst) = (0u64, 0f64);
    let mut tops = [[0u64; 3]; 2];
    let mut check = |name: &str, workload: &Workload<'_>, at_rest: bool| {
        if at_rest {
            segments.rest();
            buffered.rest();
        }
        let model = Bm25Model::new(
            workload.live.iter().map(|&id| &**analysed[workload.line_of[id as usize] as usize].as_ref().expect("a live document has tokens")),
        );
        let live = workload.live.len() as u64;
        assert_eq!(model.documents, live);
        let (tree_version, segment_version, buffered_version) =
            (tree.published.load_full(), segments.store.snapshot(), buffered.store.snapshot());
        // The statistics BM25 reads, on each side, against the documents.
        assert_eq!(tree_version.docs(), live, "{name}: tree documents");
        assert_eq!(tree_version.lengths.total, model.total_length, "{name}: tree total length");
        assert_eq!(segment_version.live_documents, live, "{name}: segment documents");
        assert_eq!(segment_version.total_tokens, model.total_length, "{name}: segment total length");
        assert_eq!(buffered_version.live_documents(), live, "{name}: buffered documents");
        assert_eq!(buffered_version.lengths.total, model.total_length, "{name}: buffered total length");
        let (mut keys, mut scores) = (0u64, 0u64);
        for query in &queries {
            let expected = workload.scan(analyzer, &models, query);
            let theirs = tree.search_scored(query);
            assert!(ids(theirs.clone()) == expected, "{name}: tree hits differ from the scan on {:?}", query.model);
            for (entity, score) in &theirs {
                let doc = analysed[workload.line_of[*entity as usize] as usize].as_ref().expect("live");
                let want = model.score(&query.segment, doc);
                let off = (score - want).abs() / want.abs().max(1.0);
                worst = worst.max(off);
                assert!(off <= 1e-12, "{name}: tree score of {entity} on {:?}: {score} against the model's {want}", query.model);
            }
            for (slot, side) in [&segments as &dyn Side, &buffered as &dyn Side].into_iter().enumerate() {
                let mut ours = side.search_scored(query);
                ours.sort_unstable_by_key(|hit| hit.0);
                assert!(ids(ours.clone()) == expected, "{name}: {} hits differ from the scan on {:?}", side.name(), query.model);
                for (a, b) in ours.iter().zip(&theirs) {
                    let off = (a.1 - b.1).abs() / a.1.abs().max(1.0);
                    worst = worst.max(off);
                    assert!(
                        off <= 1e-12,
                        "{name}: {} score of {} on {:?}: {} against the tree's {}",
                        side.name(),
                        a.0,
                        query.model,
                        a.1,
                        b.1
                    );
                    scores += 1;
                }
                let top = top_by_score(ours, LIMIT);
                assert!(
                    side.search(query, Mode::TopScore) == top.iter().map(|hit| hit.0).collect::<Vec<_>>(),
                    "{name}: {} limit by score is not the best of the scored hits",
                    side.name()
                );
                let best = top_by_score(theirs.clone(), LIMIT);
                let same_ids = best.iter().map(|hit| hit.0).eq(top.iter().map(|hit| hit.0));
                let same_scores = best.len() == top.len()
                    && best.iter().zip(&top).all(|(a, b)| (a.1 - b.1).abs() <= 1e-12 * a.1.abs().max(1.0));
                tops[slot][if same_ids { 0 } else if same_scores { 1 } else { 2 }] += 1;
            }
            let key_lists: Vec<&String> = match &query.segment {
                Query::Term(keys) => keys.iter().collect(),
                Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                Query::Phrase(tokens) => tokens.iter().collect(),
                Query::Prefix(_) => Vec::new(),
            };
            for key in key_lists {
                let want = model.holding.get(key.as_str()).copied().unwrap_or(0);
                assert_eq!(tree_df(&tree_version, key), want, "{name}: tree document count of {key:?}");
                assert_eq!(segment_version.document_frequency(key), want, "{name}: segment document count of {key:?}");
                assert_eq!(buffered_version.document_frequency(key), want, "{name}: buffered document count of {key:?}");
                keys += 1;
            }
            compared += expected.len() as u64;
        }
        println!(
            "P9AGREE {name} ({}): {live} live documents, total length {}, {} queries: documents, total length and {keys} key document counts equal to the documents' on the three sides; hit sets identical to the scan; tree scores equal to the document-only model, {scores} segment and buffered scores equal to the tree's (relative difference at most 1e-12)\n   segments: {}\n   buffered: {}",
            if at_rest { "at rest" } else { "maintenance running" },
            model.total_length,
            queries.len(),
            segments.state(),
            buffered.state(),
        );
    };
    let run = |workload: &mut Workload<'_>, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            tree.commit(&changes);
            segments.commit(&changes);
            buffered.commit(&changes);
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
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload, false);
    check("after a second round", &workload, true);
    println!(
        "P9AGREE top {LIMIT} by BM25 against the tree's: segments {} same ids, {} ties at the cut, {} differ; buffered {} same ids, {} ties at the cut, {} differ",
        tops[0][0], tops[0][1], tops[0][2], tops[1][0], tops[1][1], tops[1][2]
    );
    println!("P9AGREE {compared} hits compared in all; largest relative score difference {worst:e}");
    spike_set_bm25(false);
    crate::index::falkordb::text::spike_set_length_in_posting(false);
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_slots(false);
}

/// P9, the differential check: the plain tree's BM25 scores for the first `FTB_DOCS` corpus
/// lines, fresh (creates only, entity id = line), written as `shape <TAB> query <TAB> entity
/// <TAB> score` with the query in RediSearch syntax, for comparison with the engine's
/// scores. The queries are the measurement's for the same count.
#[test]
#[ignore = "spike P9: needs FTB_CORPUS and FTP_DUMP"]
fn ftp9_dump() {
    use std::io::Write;
    let documents = env_u64("FTB_DOCS", 100_000) as usize;
    let lines = load_lines(documents);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let mut queries = query_set(analyzer, &lines, env_u64("FTP_QUERIES", 40) as usize, 11);
    // `FTP_EXTRA`: more queries, `;`-separated, each a term or space-separated terms (AND).
    if let Ok(extra) = std::env::var("FTP_EXTRA") {
        queries = extra
            .split(';')
            .map(|text| {
                let tokens: Vec<String> = text.split(' ').map(str::to_owned).collect();
                if tokens.len() == 1 {
                    spec(analyzer, "extra", Shape::Term(tokens[0].clone()))
                } else {
                    spec(analyzer, "extra", Shape::And(tokens))
                }
            })
            .collect();
    }
    spike_set_bm25(true);
    spike_set_fixed(true);
    let tree = TreeSide::new();
    let mut workload = Workload::new(&lines, documents, 7);
    for _ in 0..documents / 1000 {
        tree.commit(&workload.changes(Kind::Create, 1000));
    }
    let path = std::env::var("FTP_DUMP").expect("FTP_DUMP names the output file");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).expect("create the dump"));
    let version = tree.published.load_full();
    writeln!(out, "#\tdocuments {}\ttotal length {}", version.docs(), version.lengths.total).unwrap();
    // Every hit of a query with at most `FTP_DUMP_ALL` hits, every 20th entity of a larger one.
    let all = env_u64("FTP_DUMP_ALL", 50_000) as usize;
    for query in &queries {
        let hits = tree.search_scored(query);
        let every = if hits.len() <= all { 1 } else { 20 };
        writeln!(out, "#\t{}\t{}\thits {}\tevery {every}", query.shape, query.text, hits.len()).unwrap();
        for (entity, score) in hits {
            if entity % every == 0 {
                writeln!(out, "{}\t{}\t{entity}\t{score:.17e}", query.shape, query.text).unwrap();
                // A prefix hit: each matching term's own contribution, in term order.
                if let Query::Prefix(prefix) = &query.segment {
                    let doc = doc_of(analyzer, &lines[entity as usize]).expect("a hit has tokens");
                    let average = version.lengths.total as f64 / version.docs() as f64;
                    let parts: Vec<String> = doc
                        .terms
                        .iter()
                        .filter(|term| term.term.starts_with(prefix.as_str()))
                        .map(|term| {
                            let idf = bm25_idf(version.docs(), tree_df(&version, &term.term));
                            format!("{}:{:.17e}", term.term, bm25_term(idf, f64::from(term.freq), doc.tokens, average))
                        })
                        .collect();
                    writeln!(out, "P\t{}\t{entity}\t{}", query.text, parts.join(",")).unwrap();
                }
            }
        }
    }
    spike_set_bm25(false);
    spike_set_fixed(false);
}

/// P7, question A: the tree with positions inline (mode 1) and with no positions (mode 2)
/// against a naive scan and against the tree as built read through the same cursors.
#[test]
#[ignore = "spike P7: needs FTB_CORPUS"]
fn ftp7_agree() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let models: HashMap<u32, ModelDoc> =
        lines.iter().enumerate().map(|(i, line)| (i as u32, model_doc(analyzer, line))).collect();
    let queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    spike_set_fixed(true);
    spike_set_merge_runs(env_u64("FTP_MERGE", 1) == 1);
    let plain = TreeSide::with_positions(0);
    let inline = TreeSide::with_positions(1);
    let none = TreeSide::with_positions(2);
    let mut workload = Workload::new(&lines, documents * 3, 7);
    let (mut compared, mut frequencies) = (0u64, 0u64);
    // [same ids, same scores but other ids (ties), scores differ], inline then none
    let mut tops = [[0u64; 3]; 2];
    let mut check = |name: &str, workload: &Workload<'_>| {
        let live = workload.live.len() as u64;
        for side in [&plain, &inline, &none] {
            assert_eq!(side.documents(), live, "{name}: {} documents", side.name());
        }
        for query in &queries {
            let phrase = matches!(query.model, Shape::Phrase(_));
            let expected = workload.scan(analyzer, &models, query);
            let first: Vec<u64> = expected.iter().copied().take(LIMIT).collect();
            let reference = top_by_score(plain.search_scored(query), LIMIT);
            let sides: [(&TreeSide, &[Mode]); 2] = [
                (&inline, &[Mode::CursorHits, Mode::CursorScored]),
                (&none, &[Mode::Plain, Mode::Alternate, Mode::CursorHits, Mode::CursorScored]),
            ];
            for (slot, (side, modes)) in sides.into_iter().enumerate() {
                if phrase && side.positions == 2 {
                    assert!(side.search(query, Mode::CursorHits).is_empty(), "no positions, yet a phrase matched");
                    continue;
                }
                for &mode in modes {
                    let found = side.search(query, mode);
                    assert!(
                        found == expected,
                        "{name}: {} {mode:?} differs from the scan on {:?}: {} against {}",
                        side.name(),
                        query.model,
                        found.len(),
                        expected.len()
                    );
                }
                assert!(side.search(query, Mode::First) == first, "{name}: {} first {LIMIT}", side.name());
                let top = top_by_score(side.search_scored(query), LIMIT);
                let same_ids = reference.iter().map(|hit| hit.0).eq(top.iter().map(|hit| hit.0));
                let same_scores = reference.len() == top.len()
                    && reference.iter().zip(&top).all(|(a, b)| (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0));
                tops[slot][if same_ids { 0 } else if same_scores { 1 } else { 2 }] += 1;
            }
            // The stand-in frequencies of the inline tree against the plain tree's run counts.
            let keys: Vec<&String> = match &query.segment {
                Query::Term(keys) => keys.iter().collect(),
                Query::And(children) | Query::Or(children) => children.iter().flatten().collect(),
                Query::Phrase(tokens) => tokens.iter().collect(),
                Query::Prefix(_) => Vec::new(),
            };
            let (plain_index, inline_index) = (plain.published.load_full(), inline.published.load_full());
            for key in keys {
                assert_eq!(
                    inline.frequency(&inline_index, key),
                    tree_df(&plain_index, key),
                    "{name}: document frequency of {key:?}"
                );
                frequencies += 1;
            }
            compared += expected.len() as u64;
        }
        println!("P7AGREE {name}: {live} live documents, {} queries: inline and no-positions hit sets identical to the scan (no phrases for the latter), first {LIMIT} by id identical", queries.len());
    };
    let run = |workload: &mut Workload<'_>, kind: Kind, commits: usize, per_commit: usize| {
        for _ in 0..commits {
            let changes = workload.changes(kind, per_commit);
            plain.commit(&changes);
            inline.commit(&changes);
            none.commit(&changes);
        }
    };
    run(&mut workload, Kind::Create, documents / 2, 1);
    run(&mut workload, Kind::Create, documents / 200, 100);
    check("after creates", &workload);
    run(&mut workload, Kind::Update, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 400, 100);
    check("after updates", &workload);
    run(&mut workload, Kind::Delete, documents / 4, 1);
    run(&mut workload, Kind::Delete, documents / 400, 100);
    check("after deletes", &workload);
    run(&mut workload, Kind::Create, documents / 4, 1);
    run(&mut workload, Kind::Update, documents / 4, 10);
    run(&mut workload, Kind::Delete, documents / 8, 1);
    check("after a second round", &workload);
    // Content: no positions is the plain tree less its `\x05` runs; inline holds as many tuples
    // as the plain tree, under fewer keys.
    let (plain_tuples, inline_tuples, none_tuples) = (plain.tuples(), inline.tuples(), none.tuples());
    let without: Vec<(Vec<u8>, u64)> =
        plain_tuples.iter().filter(|(key, _)| key.first() != Some(&5)).cloned().collect();
    assert!(without == none_tuples, "the tree with no positions is not the plain tree less its position runs");
    assert_eq!(plain_tuples.len(), inline_tuples.len(), "inline holds another number of tuples");
    let distinct = |tuples: &[(Vec<u8>, u64)]| {
        tuples.iter().enumerate().filter(|&(at, (key, _))| at == 0 || tuples[at - 1].0 != *key).count()
    };
    println!(
        "P7AGREE content: plain {} tuples under {} keys; inline {} tuples under {} keys; no positions {} tuples under {} keys (the plain tree less its position runs, identical)",
        plain_tuples.len(),
        distinct(&plain_tuples),
        inline_tuples.len(),
        distinct(&inline_tuples),
        none_tuples.len(),
        distinct(&none_tuples)
    );
    for (slot, name) in ["positions inline", "no positions"].into_iter().enumerate() {
        println!(
            "P7AGREE top {LIMIT} by the shared score, {name} against the plain tree by cursors: {} queries with the same ids, {} with the same scores and other ids, {} with scores that differ",
            tops[slot][0], tops[slot][1], tops[slot][2]
        );
    }
    println!("P7AGREE {compared} hits compared; {frequencies} document frequencies of the inline stand-in equal to the plain tree's run counts");
    spike_set_fixed(false);
    spike_set_merge_runs(false);
    spike_set_positions(0);
    spike_set_slots(false);
    spike_set_pricing(0);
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
        *CURRENT_PHASE.lock().unwrap() = label.to_string();
        let name = self.side.name();
        self.side.rest();
        self.peak.reset();
        let before = live();
        let (mut apply, mut total, mut analysis) =
            (Vec::with_capacity(commits), Vec::with_capacity(commits), Duration::ZERO);
        let phases_before: Vec<u64> = PROF.iter().map(|slot| slot.load(Ordering::Relaxed)).collect();
        let staged_before: Vec<u64> = SPIKE_STAGED.iter().map(|slot| slot.load(Ordering::Relaxed)).collect();
        self.side.folder_reset_longest_wait();
        let folder_before = self.side.folder_tally();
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
        if let (Some(before), Some(after)) = (folder_before, self.side.folder_tally()) {
            // P24: what the folder did while the writer ran (its last folds may come after).
            let heads = after.heads - before.heads;
            let busy = after.nanoseconds - before.nanoseconds;
            println!(
                "P24FOLD side={name} phase={label}: private heads folded {heads}, folder busy {:.1} ms, {:.1} us per folded head; writer waits for the folder {} ({:.1} ms in all, longest {:.1} us)",
                busy as f64 / 1e6,
                busy as f64 / 1e3 / heads.max(1) as f64,
                after.waits - before.waits,
                (after.wait_nanoseconds - before.wait_nanoseconds) as f64 / 1e6,
                after.longest_wait as f64 / 1e3,
            );
        }
        let applied: u64 = apply.iter().sum();
        let documents = (commits * per_commit) as f64;
        // P7: where the apply time went, per document, from the phase timers of the two stores
        // with a head (the tree alone has none); "untimed" is the apply time no timer covers.
        let mut timed = 0u64;
        let mut phases = String::new();
        for (phase, slot) in PHASES {
            let spent = PROF[slot].load(Ordering::Relaxed) - phases_before[slot];
            timed += spent;
            phases.push_str(&format!(" {phase} {:.2}", spent as f64 / 1e3 / documents));
        }
        if name.starts_with("tree") {
            let staged: Vec<u64> = SPIKE_STAGED
                .iter()
                .zip(&staged_before)
                .map(|(slot, before)| slot.load(Ordering::Relaxed) - before)
                .collect();
            println!(
                "P7KEYS side={name} phase={label}: {:.1} tuples and {:.1} distinct keys staged per add or remove batch ({} batches), {:.1} tuples per document",
                staged[1] as f64 / staged[0].max(1) as f64,
                staged[2] as f64 / staged[0].max(1) as f64,
                staged[0],
                staged[1] as f64 / documents / if kind == Kind::Update { 2.0 } else { 1.0 },
            );
        }
        if timed > 0 {
            println!(
                "P7PHASE side={name} phase={label} us per document:{phases} untimed {:.2} total {:.2}",
                (applied as f64 - timed as f64) / 1e3 / documents,
                applied as f64 / 1e3 / documents
            );
        }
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
                            for (m, (mode, _)) in side.modes().into_iter().enumerate() {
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
        let modes: Vec<&'static str> = side.modes().into_iter().map(|(_, name)| name).collect();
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
        *CURRENT_PHASE.lock().unwrap() = label.clone();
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
            let mut found = self.side.search(query, Mode::Plain);
            if self.side.in_document_order() {
                // The digest is of the hit set: put it in the order the other sides give it.
                found.sort_unstable();
            }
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
        // P6: the first ten by id, which every side must agree on to the document.
        let mut first = 0xcbf2_9ce4_8422_2325u64;
        for query in queries {
            let found = self.side.search(query, Mode::First);
            first = (first ^ hash_ids(&found)).wrapping_mul(0x0000_0100_0000_01B3);
        }
        println!(
            "P6FIRST side={name} stage={label} limit={LIMIT} digest={first:016x}{}",
            if self.side.in_document_order() { " (first in document order: not comparable with the first by id)" } else { "" }
        );
    }
}

// ---- P14: queries while writes run ----------------------------------------------------------

/// The query shapes P14 mixes, with the mode each is asked in.
const P14_SHAPES: [(&str, &[&str], Mode); 6] = [
    ("term", &["term-common", "term-rare"], Mode::Plain),
    ("and", &["and2", "and3"], Mode::Plain),
    ("union-unscored", &["or3"], Mode::Plain),
    ("union-scored-top10", &["or3"], Mode::TopScore),
    ("prefix", &["prefix"], Mode::Plain),
    ("phrase", &["phrase2"], Mode::Plain),
];

/// What one P14 interval measured.
#[derive(Default)]
struct P14Interval {
    /// Per shape of [`P14_SHAPES`]: query latencies, nanoseconds.
    queries: Vec<Vec<u64>>,
    /// Taking a version, and dropping it, nanoseconds (the probe before every query).
    version_take: Vec<u64>,
    version_drop: Vec<u64>,
    /// Writer commits (apply), nanoseconds; how late the writer started a commit against its
    /// schedule, nanoseconds.
    commits: Vec<u64>,
    lateness: Vec<u64>,
    wall: Duration,
}

impl Run<'_> {
    /// P14: `readers` threads run the shape mix in a closed loop (each starts its next query when
    /// the last returns, no think time; thread `t` starts at job `t` of the mix and goes round
    /// it) for `seconds`, while one writer commits single-document updates at `rate` commits a
    /// second (open loop: commit `n` is due at `n / rate` seconds from the start; a late writer
    /// commits at once and its lateness is recorded; `rate` 0 is as fast as it can, `None` is no
    /// writer). Maintenance runs on its own threads throughout.
    fn p14_interval(
        &self,
        workload: &mut Workload<'_>,
        jobs: &[(usize, &QuerySpec)],
        readers: usize,
        rate: Option<u64>,
        seconds: f64,
    ) -> P14Interval {
        let side = self.side;
        let done = AtomicBool::new(false);
        let duration = Duration::from_secs_f64(seconds);
        let mut interval = P14Interval::default();
        let started = Instant::now();
        let reader_results: Vec<(Vec<Vec<u64>>, Vec<u64>, Vec<u64>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..readers)
                .map(|thread| {
                    let done = &done;
                    scope.spawn(move || {
                        let mut latencies = vec![Vec::new(); P14_SHAPES.len()];
                        let (mut takes, mut drops) = (Vec::new(), Vec::new());
                        let mut at = thread % jobs.len();
                        while !done.load(Ordering::Relaxed) {
                            let (shape, query) = jobs[at];
                            at = (at + 1) % jobs.len();
                            let (take, dropped) = side.version_probe();
                            takes.push(take);
                            drops.push(dropped);
                            let clock = Instant::now();
                            std::hint::black_box(side.search(query, P14_SHAPES[shape].2));
                            latencies[shape].push(clock.elapsed().as_nanos() as u64);
                        }
                        (latencies, takes, drops)
                    })
                })
                .collect();
            match rate {
                None => std::thread::sleep(duration),
                Some(rate) => {
                    let mut n = 0u64;
                    while started.elapsed() < duration {
                        if rate > 0 {
                            let due = Duration::from_secs_f64(n as f64 / rate as f64);
                            let now = started.elapsed();
                            if now < due {
                                std::thread::sleep(due - now);
                            }
                            interval.lateness.push(started.elapsed().saturating_sub(due).as_nanos() as u64);
                        }
                        let changes = workload.changes(Kind::Update, 1);
                        interval.commits.push(side.commit(&changes).apply.as_nanos() as u64);
                        n += 1;
                    }
                }
            }
            done.store(true, Ordering::Relaxed);
            handles.into_iter().map(|handle| handle.join().unwrap()).collect()
        });
        interval.wall = started.elapsed();
        interval.queries = vec![Vec::new(); P14_SHAPES.len()];
        for (latencies, takes, drops) in reader_results {
            for (shape, samples) in latencies.into_iter().enumerate() {
                interval.queries[shape].extend(samples);
            }
            interval.version_take.extend(takes);
            interval.version_drop.extend(drops);
        }
        interval
    }

    fn p14(
        &self,
        workload: &mut Workload<'_>,
        queries: &[QuerySpec],
    ) {
        let name = self.side.name();
        let readers = env_u64("FTP_P14_READERS", 4) as usize;
        let seconds = env_u64("FTP_P14_SECONDS", 20) as f64;
        let rates: Vec<u64> = std::env::var("FTP_P14_RATES")
            .unwrap_or_else(|_| "1000,4000,0".to_owned())
            .split(',')
            .map(|rate| rate.trim().parse().expect("FTP_P14_RATES: commits a second, 0 for unpaced"))
            .collect();
        // The mix: every query of each shape, shapes interleaved.
        let mut per_shape: Vec<Vec<(usize, &QuerySpec)>> = P14_SHAPES
            .iter()
            .enumerate()
            .map(|(shape, (_, from, _))| {
                queries.iter().filter(|query| from.contains(&query.shape)).map(|query| (shape, query)).collect()
            })
            .collect();
        per_shape.retain(|list| !list.is_empty());
        let longest = per_shape.iter().map(Vec::len).max().unwrap_or(0);
        let mut jobs = Vec::new();
        for index in 0..longest {
            for list in &per_shape {
                jobs.push(list[index % list.len()]);
            }
        }
        println!(
            "P14 side={name} {readers} reader threads, closed loop over a mix of {} queries ({} shapes interleaved, each thread starting at its own place); one writer of single-document updates, open loop at {rates:?} commits a second (0: unpaced); {seconds} s an interval; maintenance on its own threads",
            jobs.len(),
            per_shape.len()
        );
        *CURRENT_PHASE.lock().unwrap() = "p14-quiet".to_owned();
        self.side.rest();
        let quiet_reads = self.p14_interval(workload, &jobs, readers, None, seconds);
        self.p14_print(&name, "quiet-reads", &quiet_reads, None);
        self.side.rest();
        let quiet_writes = self.p14_interval(workload, &jobs, 0, Some(0), seconds.min(5.0));
        self.p14_print(&name, "quiet-writes-unpaced", &quiet_writes, None);
        for rate in rates {
            self.side.rest();
            let label = if rate == 0 { "unpaced".to_owned() } else { format!("{rate}-per-second") };
            *CURRENT_PHASE.lock().unwrap() = format!("p14-{label}");
            self.peak.reset();
            let before = live();
            let interval = self.p14_interval(workload, &jobs, readers, Some(rate), seconds);
            // The state as the interval ends, before any rest: what maintenance left behind.
            let state = self.side.state();
            self.p14_print(&name, &label, &interval, Some((&quiet_reads, &quiet_writes)));
            println!("   {}", self.memory_line(before));
            println!("P14S side={name} interval={label} at its end: {state}");
        }
    }

    fn p14_print(
        &self,
        name: &str,
        label: &str,
        interval: &P14Interval,
        quiet: Option<(&P14Interval, &P14Interval)>,
    ) {
        let us = |nanoseconds: u64| nanoseconds as f64 / 1e3;
        let stats = |samples: &[u64]| -> (u64, u64, u64) {
            let mut sorted = samples.to_vec();
            sorted.sort_unstable();
            (percentile(&sorted, 0.5), percentile(&sorted, 0.99), sorted.last().copied().unwrap_or(0))
        };
        let ratio = |now: u64, then: u64| if then == 0 { f64::NAN } else { now as f64 / then as f64 };
        let wall = interval.wall.as_secs_f64();
        let commits = interval.commits.len();
        println!(
            "P14 side={name} interval={label}: {:.1} s, {} queries ({:.0} a second), {commits} writer commits ({:.0} a second)",
            wall,
            interval.queries.iter().map(Vec::len).sum::<usize>(),
            interval.queries.iter().map(Vec::len).sum::<usize>() as f64 / wall,
            commits as f64 / wall,
        );
        for (shape, (shape_name, _, _)) in P14_SHAPES.iter().enumerate() {
            let samples = &interval.queries[shape];
            if samples.is_empty() {
                continue;
            }
            let (p50, p99, max) = stats(samples);
            let against = quiet
                .map(|(reads, _)| {
                    let (q50, q99, qmax) = stats(&reads.queries[shape]);
                    format!(
                        "; quiet p50 {:.1} p99 {:.1} max {:.1}; ratio p50 {:.2} p99 {:.2} max {:.2}",
                        us(q50),
                        us(q99),
                        us(qmax),
                        ratio(p50, q50),
                        ratio(p99, q99),
                        ratio(max, qmax)
                    )
                })
                .unwrap_or_default();
            println!(
                "P14Q side={name} interval={label} shape={shape_name} samples={} us: p50 {:.1} p99 {:.1} max {:.1}{against}",
                samples.len(),
                us(p50),
                us(p99),
                us(max)
            );
        }
        if commits > 0 {
            let (p50, p99, max) = stats(&interval.commits);
            let against = quiet
                .map(|(_, writes)| {
                    let (q50, q99, qmax) = stats(&writes.commits);
                    format!(
                        "; quiet p50 {:.1} p99 {:.1} max {:.1}; ratio p50 {:.2} p99 {:.2} max {:.2}",
                        us(q50),
                        us(q99),
                        us(qmax),
                        ratio(p50, q50),
                        ratio(p99, q99),
                        ratio(max, qmax)
                    )
                })
                .unwrap_or_default();
            println!("P14W side={name} interval={label} commits={commits} apply us: p50 {:.1} p99 {:.1} max {:.1}{against}", us(p50), us(p99), us(max));
            if !interval.lateness.is_empty() {
                let (l50, l99, lmax) = stats(&interval.lateness);
                println!(
                    "P14W side={name} interval={label} writer behind its schedule, us: p50 {:.1} p99 {:.1} max {:.1}",
                    us(l50),
                    us(l99),
                    us(lmax)
                );
            }
        }
        if !interval.version_take.is_empty() {
            let (t50, t99, tmax) = stats(&interval.version_take);
            let (d50, d99, dmax) = stats(&interval.version_drop);
            println!(
                "P14V side={name} interval={label} a reader taking a version, us: p50 {:.2} p99 {:.2} max {:.1}; dropping it: p50 {:.2} p99 {:.2} max {:.1}",
                us(t50),
                us(t99),
                us(tmax),
                us(d50),
                us(d99),
                us(dmax)
            );
        }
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
        let mut rewrite: Vec<u64> = list.iter().map(|e| e.rewrite).collect();
        documents.sort_unstable();
        off_lock.sort_unstable();
        held.sort_unstable();
        rewrite.sort_unstable();
        if *rewrite.last().unwrap() > 0 {
            println!(
                "P10M side={} {label} {kind}: {} jobs, {} off the lock (from the job's end to taking the lock for the commit) ms p50 {:.1} max {:.1}",
                side.name(),
                list.len(),
                if kind == "seal" { "deletes settled" } else { "map rewrite" },
                percentile(&rewrite, 0.5) as f64 / 1e6,
                *rewrite.last().unwrap() as f64 / 1e6,
            );
        }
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

/// P6: what the skip data and the separate position stream take in the sealed segments.
fn skip_report(side: &SegmentSide) -> String {
    let version = side.store.snapshot();
    let (mut skip, mut all, mut documents, mut entries) = (0usize, 0usize, 0usize, 0usize);
    for container in version.containers.iter() {
        if let ContainerData::Sealed(segment) = &container.data {
            skip += if segment.is_blocked() { segment.skip_bytes() } else { 0 };
            entries += if segment.is_blocked() { segment.skip_entry_bytes() } else { 0 };
            all += segment.heap_bytes();
            documents += segment.doc_count();
        }
    }
    // P7: do the segments' id ranges overlap? Sorted by first id, a segment overlaps when it
    // starts at or before the highest id seen so far.
    let mut ranges: Vec<(u64, u64, usize)> = version
        .containers
        .iter()
        .filter_map(|container| match &container.data {
            ContainerData::Sealed(segment) => {
                let ids = segment.document_ids();
                Some((*ids.first()?, *ids.last()?, ids.len()))
            }
            _ => None,
        })
        .collect();
    ranges.sort_unstable();
    let (mut overlapping, mut highest) = (0, None);
    for &(first, last, _) in &ranges {
        if highest.is_some_and(|highest| first <= highest) {
            overlapping += 1;
        }
        highest = Some(highest.map_or(last, |highest: u64| highest.max(last)));
    }
    println!(
        "P7R side={} id ranges of the {} sealed segments (first id, last id, documents), {overlapping} starting inside an earlier one's range: {ranges:?}",
        side.name(),
        ranges.len()
    );
    format!(
        "sealed segments hold {documents} documents in {:.1} MB ({:.0} B/doc held); skip data and the offsets it needs {:.1} MB ({:.1} B/doc held, {:.2}% of the segments), of which the skip entries {:.1} MB and the per-term offsets (positions 8 B, skip 4 B a term) the rest",
        all as f64 / 1e6,
        all as f64 / documents.max(1) as f64,
        skip as f64 / 1e6,
        skip as f64 / documents.max(1) as f64,
        skip as f64 * 100.0 / all.max(1) as f64,
        entries as f64 / 1e6,
    )
}

/// P8: where the segment store's bytes are, array by array, per live document.
fn memory_report(
    side: &SegmentSide,
    label: &str,
) {
    let version = side.store.snapshot();
    let live = version.live_documents.max(1) as f64;
    let mut parts: Vec<(String, usize)> = Vec::new();
    let mut add = |name: &str, bytes: usize| match parts.iter_mut().find(|(held, _)| held == name) {
        Some(part) => part.1 += bytes,
        None => parts.push((name.to_owned(), bytes)),
    };
    let (mut held, mut deletes, mut document_terms) = (0usize, 0usize, 0usize);
    for container in version.containers.iter() {
        deletes += container.deleted.heap_bytes();
        if let ContainerData::Sealed(segment) = &container.data {
            held += segment.doc_count();
            for (name, bytes) in segment.term_section() {
                add(&format!("per term: {name}"), bytes);
            }
            for (name, bytes) in segment.document_section() {
                add(&format!("per document: {name}"), bytes);
            }
        }
    }
    add("delete sets", deletes);
    let sealed = version.containers.iter().filter_map(|container| match &container.data {
        ContainerData::Sealed(segment) => Some((segment, container)),
        ContainerData::Frozen(_) => None,
    });
    for (segment, container) in sealed {
        add("settled deletes", container.settled.as_ref().map_or(0, |settled| settled.heap_bytes()));
        document_terms += segment.document_terms_bytes();
    }
    add("entity map (document table)", version.document_table.heap_bytes());
    add("head's document table", version.head.rows.heap_bytes());
    let total: usize = parts.iter().map(|(_, bytes)| bytes).sum();
    let listed: Vec<String> = parts
        .iter()
        .filter(|(_, bytes)| *bytes > 0)
        .map(|(name, bytes)| format!("{name} {:.1}", *bytes as f64 / live))
        .collect();
    println!(
        "P8MEM side={} {label}: {} live documents, {held} documents or slots held in sealed segments; B per live document, {:.1} in all (the head's maps and the term table are not in this list; the terms by document, which settling reads, take {:.1}): {}",
        side.name(),
        version.live_documents,
        total as f64 / live,
        document_terms as f64 / live,
        listed.join("; ")
    );
}

/// P6: the merges of frozen heads into the buffered tree since event `from`.
/// P25c: what the writer's kept terms hold, per live document.
fn kept_report(
    side: &BufferedSide,
    label: &str,
) {
    if !KEEP_TERMS.load(Ordering::Relaxed) {
        return;
    }
    let kept = side.kept.lock().unwrap();
    let documents = kept.lists.len().max(1) as f64;
    let (lists, map, dictionary) = kept.bytes();
    println!(
        "P25CKEPT side={} after {label}: {} documents kept; lists {:.1} B/doc, map from entity to list {:.1} B/doc (estimated from its capacity), dictionary of {} tokens and {} stems {:.1} B/doc (estimated)",
        side.name(),
        kept.lists.len(),
        lists as f64 / documents,
        map as f64 / documents,
        kept.tokens.len(),
        kept.stems.len(),
        dictionary as f64 / documents,
    );
}

fn buffered_report(
    side: &BufferedSide,
    label: &str,
    from: usize,
    bytes_per_token: f64,
) -> usize {
    let events = side.events.lock().unwrap();
    let list = &events[from..];
    if list.is_empty() {
        return events.len();
    }
    let column = |f: &dyn Fn(&MergeEvent) -> u64| -> (u64, u64, u64) {
        let mut values: Vec<u64> = list.iter().map(f).collect();
        values.sort_unstable();
        (percentile(&values, 0.5), percentile(&values, 0.99), *values.last().unwrap())
    };
    let layers = column(&|e| e.layers);
    let documents = column(&|e| e.head_documents);
    let removed = column(&|e| e.removed_documents);
    let off = column(&|e| e.off_lock.as_nanos() as u64);
    let held = column(&|e| e.held.as_nanos() as u64);
    let leaves = column(&|e| e.rewrote[0]);
    let leaf_bytes = column(&|e| e.rewrote[1]);
    let branches = column(&|e| e.rewrote[2]);
    let slots = column(&|e| e.rewrote[3]);
    let written: u64 = list.iter().map(|e| e.rewrote[1]).sum();
    let branch_written: u64 = list.iter().map(|e| e.rewrote[3] * 16).sum();
    let tokens: u64 = list.iter().map(|e| e.work_tokens).sum();
    println!(
        "P6M side={} {label}: {} merges; frozen heads in one merge p50 {} max {}; head documents p50 {} max {}; documents superseded p50 {} max {}; off the lock ms p50 {:.1} p99 {:.1} max {:.1}; commit lock held us p50 {:.1} p99 {:.1} max {:.1}\n   one merge writes: leaf pages p50 {} max {}; leaf bytes p50 {} max {}; branch nodes p50 {} max {}; branch child slots p50 {} max {}\n   write amplification: {:.1} MB of leaf pages (and about {:.1} MB of branch nodes at 16 B a slot) written for {} tokens of work, which take {:.1} MB in the tree at rest ({:.2} B a token): {:.2} bytes written per byte at rest",
        side.name(),
        list.len(),
        layers.0,
        layers.2,
        documents.0,
        documents.2,
        removed.0,
        removed.2,
        off.0 as f64 / 1e6,
        off.1 as f64 / 1e6,
        off.2 as f64 / 1e6,
        held.0 as f64 / 1e3,
        held.1 as f64 / 1e3,
        held.2 as f64 / 1e3,
        leaves.0,
        leaves.2,
        leaf_bytes.0,
        leaf_bytes.2,
        branches.0,
        branches.2,
        slots.0,
        slots.2,
        written as f64 / 1e6,
        branch_written as f64 / 1e6,
        tokens,
        tokens as f64 * bytes_per_token / 1e6,
        bytes_per_token,
        (written + branch_written) as f64 / (tokens as f64 * bytes_per_token).max(1.0),
    );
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
    let mut queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    // P7: where the tree keeps positions. With none it cannot answer a phrase: those queries
    // are left out (the per-query digests of the other shapes still compare across runs).
    let positions = match std::env::var("FTP_POSITIONS").as_deref() {
        Ok("inline") => 1u8,
        Ok("none") => 2,
        _ => 0,
    };
    if positions == 2 {
        queries.retain(|query| !matches!(query.model, Shape::Phrase(_)));
    }
    // The base documents, then every create and update takes the next line of the pool.
    let needed = 2 * (2 * ops + batches * 100) + 3 * concurrent + 16;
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
    let mut buffered: Option<BufferedSide> = None;
    let head_tokens = env_u64("FTP_HEAD_TOKENS", SEAL_TOKENS as u64) as usize;
    let segment_side = side_name == "seg" || side_name == "seg-skip";
    spike_set_blocked(side_name == "seg-skip");
    spike_set_delta_terms(segment_side && env_u64("FTP_DELTA_TERMS", 0) == 1);
    spike_set_merge_runs(env_u64("FTP_MERGE", 0) == 1);
    spike_set_slots(segment_side && env_u64("FTP_SLOTS", 0) == 1);
    spike_set_map_off_lock(segment_side && env_u64("FTP_MAP_OFF_LOCK", 0) == 1);
    spike_set_map_remap(segment_side && env_u64("FTP_MAP_REMAP", 0) == 1);
    spike_set_map_under_lock_max(env_u64("FTP_MAP_UNDER_LOCK_MAX", 256));
    map_cap_from_environment();
    p13_switches();
    spike_set_bm25(env_u64("FTP_BM25", 0) == 1);
    // P17: under BM25 the tree's postings carry the document's length.
    let length_in_posting = env_u64("FTP_BM25_LENGTH_IN_POSTING", 0) == 1;
    assert!(!length_in_posting || env_u64("FTP_BM25", 0) == 1, "FTP_BM25_LENGTH_IN_POSTING needs FTP_BM25=1");
    crate::index::falkordb::text::spike_set_length_in_posting(length_in_posting);
    // P11: no positions on every side, not only the plain tree (P7). The segments need the
    // blocked format (positions in a stream of their own).
    spike_set_positions(positions);
    assert!(positions != 2 || !segment_side || side_name == "seg-skip", "FTP_POSITIONS=none needs FTP_SIDE=seg-skip");
    spike_set_pricing(
        if std::env::var_os("FTP_NO_NORM").is_some() { PRICE_NO_NORM } else { 0 }
            | if std::env::var_os("FTP_NO_ENTITY").is_some() { PRICE_NO_ENTITY } else { 0 }
            | if std::env::var_os("FTP_NO_LENGTH").is_some() { PRICE_NO_LENGTH } else { 0 },
    );
    match side_name.as_str() {
        "buf" => {
            spike_set_fixed(true);
            buffered = Some(BufferedSide::with_ids(head_tokens, env_u64("FTP_BUF_IDS", 0) as u8));
        }
        "tree-asbuilt" | "tree-fixed" => {
            spike_set_fixed(side_name == "tree-fixed");
            tree = Some(TreeSide::with_positions(positions));
        }
        "seg" | "seg-skip" => {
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
    let (tree, segments, buffered) = (tree, segments, buffered);
    let side: &dyn Side = match (&tree, &segments, &buffered) {
        (Some(tree), _, _) => tree,
        (_, Some(segments), _) => segments,
        (_, _, Some(buffered)) => buffered,
        _ => unreachable!(),
    };
    let run = Run {
        side,
        baseline,
        peak: &peak,
    };
    // Reach the base documents: the tree in 5000-document commits (the engine's online build),
    // the segment store one document per commit with maintenance running (P4's ingest).
    if env_u64("FTP_P31_TAIL", 0) == 1 {
        for at in 0..documents {
            side.commit(&workload.changes(Kind::Create, 1));
            if at % 250 == 249 {
                side.rest();
            }
        }
        side.rest();
        p31_tail(&run, &mut workload, &queries);
        run.digests(&queries, "tail");
        p13_switches_off();
        return;
    }
    if segment_side || buffered.is_some() {
        run.write_phase(&mut workload, "ingest-x1", Kind::Create, documents, 1);
    } else {
        run.write_phase(&mut workload, "bulk-build-x5000", Kind::Create, documents / 5000, 5000);
    }
    let mut seen = 0;
    if let Some(segments) = &segments {
        seen = event_report(segments, "ingest", seen);
        println!("P6S side={} after ingest: {}", segments.name(), skip_report(segments));
        memory_report(segments, "after ingest");
    }
    // Bytes a token of ingested text takes in the tree at rest, for the write amplification.
    let mut bytes_per_token = 0.0;
    if let Some(buffered) = &buffered {
        buffered.store.flush();
        buffered.rest();
        let ingested: u64 = buffered.events.lock().unwrap().iter().map(|e| e.work_tokens).sum();
        let (_, leaf_bytes, _) = buffered.store.snapshot().tree.spike_shape();
        bytes_per_token = leaf_bytes as f64 / ingested.max(1) as f64;
        seen = buffered_report(buffered, "ingest", seen, bytes_per_token);
        kept_report(buffered, "ingest");
    }
    p19_sides(segments.as_ref(), buffered.as_ref());
    run.digests(&queries, "base");
    if env_u64("FTP_P33", 0) == 1 {
        p33_dictionary(segments.as_ref().expect("P33 is about the segments"), &queries, &lines);
        run.query_phase(&queries, "p33", rounds, 1, None);
    }
    if env_u64("FTP_P15", 0) == 1 {
        // P15: the single-document write phases only, each on a thread named after it so an
        // outside sampler can tell them apart; then the digests, which every side must share.
        // P19: `FTP_P15_RECLAIM` sets the reclaimer's mode for these phases only (the ingest
        // keeps `FTP_RECLAIM`); mode 4 keeps what they retire until the digests' rest.
        if let Ok(mode) = std::env::var("FTP_P15_RECLAIM") {
            super::reclaim_settle();
            super::spike_set_reclaim(mode.parse().expect("FTP_P15_RECLAIM is a mode number"));
            println!("P19R reclaimer mode {mode} for the write phases");
        }
        for (label, kind) in [("create-x1", Kind::Create), ("update-x1", Kind::Update), ("delete-x1", Kind::Delete)] {
            let (run, workload) = (&run, &mut workload);
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .name(format!("p15-{label}"))
                    .spawn_scoped(scope, move || run.write_phase(workload, label, kind, ops, 1))
                    .expect("spawn the phase's thread")
                    .join()
                    .expect("the phase ran");
            });
            if let Some(buffered) = buffered.as_ref() {
                kept_report(buffered, label);
            }
        }
        run.digests(&queries, "p15");
        if env_u64("FTP_P24_READS", 0) == 1 {
            p24_reads(&run, &mut workload, &queries, rounds, segments.as_ref());
        }
        p19_sides(segments.as_ref(), buffered.as_ref());
        p16_report(&side.name(), segments.is_some(), buffered.as_ref());
        slow_commit_report(&side.name());
        println!("P5 side={} done: {}", side.name(), side.state());
        p13_switches_off();
        return;
    }
    if env_u64("FTP_P31", 0) == 1 {
        p31_load(segments.as_ref().expect("P31 is about the segments"), &mut workload, &queries);
        event_report(segments.as_ref().unwrap(), "p31", seen);
        run.digests(&queries, "p31");
        p13_switches_off();
        return;
    }
    if env_u64("FTP_P14", 0) == 1 {
        // P14 only: queries while writes run, on the base documents, then the end.
        run.p14(&mut workload, &queries);
        if let Some(segments) = &segments {
            let metrics = &segments.store.metrics;
            println!(
                "P14M side={} writer commits {}, rebased {}, longest commit-lock hold by maintenance {:.1} us",
                segments.name(),
                metrics.writer_commits.load(Ordering::Relaxed),
                metrics.rebased_commits.load(Ordering::Relaxed),
                metrics.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
            );
            if spike_map_off_lock() {
                println!("P14M side={} {}", segments.name(), map_off_lock_summary(&segments.store));
            }
            event_report(segments, "p14", seen);
        }
        if let Some(buffered) = &buffered {
            let store = &buffered.store;
            println!(
                "P14M side={} writer commits {}, rebased {}, longest commit-lock hold by a merge {:.1} us, most frozen heads waiting {}, longest retiring of old versions by the writer {:.1} us",
                buffered.name(),
                store.writer_commits.load(Ordering::Relaxed),
                store.rebased_commits.load(Ordering::Relaxed),
                store.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
                store.most_frozen.load(Ordering::Relaxed),
                store.longest_writer_drop.load(Ordering::Relaxed) as f64 / 1e3,
            );
            buffered_report(buffered, "p14", seen, bytes_per_token);
        }
        p16_report(&side.name(), segments.is_some(), buffered.as_ref());
        slow_commit_report(&side.name());
        println!("P5 side={} done: {}", side.name(), side.state());
        p13_switches_off();
        return;
    }
    if let Ok(profile) = std::env::var("FTP_PROFILE") {
        // `shape:mode index:seconds`: loop one shape in one mode for an outside sampler.
        let parts: Vec<&str> = profile.split(':').collect();
        let (mode, name) = side.modes()[parts[1].parse::<usize>().unwrap()];
        let seconds: u64 = parts[2].parse().unwrap();
        let chosen: Vec<&QuerySpec> = queries.iter().filter(|q| q.shape == parts[0]).collect();
        println!("P6PROFILE pid={} side={} shape={} mode=\"{name}\" for {seconds} s: {}", std::process::id(), side.name(), parts[0], side.state());
        std::thread::sleep(Duration::from_secs(3));
        let until = Instant::now() + Duration::from_secs(seconds);
        let mut rounds = 0u64;
        while Instant::now() < until {
            for query in &chosen {
                std::hint::black_box(side.search(query, mode));
            }
            rounds += 1;
        }
        println!("P6PROFILE done, {rounds} rounds");
        return;
    }
    run.query_phase(&queries, "at-rest-base", rounds, 1, None);
    run.query_phase(&queries, "at-rest-base", rounds, 4, None);
    run.write_phase(&mut workload, "create-x1", Kind::Create, ops, 1);
    run.write_phase(&mut workload, "update-x1", Kind::Update, ops, 1);
    run.write_phase(&mut workload, "delete-x1", Kind::Delete, ops, 1);
    // P7: small batches, the same number of documents as the single-document phases.
    run.write_phase(&mut workload, "create-x10", Kind::Create, ops / 10, 10);
    run.write_phase(&mut workload, "update-x10", Kind::Update, ops / 10, 10);
    run.write_phase(&mut workload, "delete-x10", Kind::Delete, ops / 10, 10);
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
    if let Some(segments) = &segments {
        println!(
            "P7F side={} seals that folded their head's frequency changes under the commit lock: {}",
            segments.name(),
            super::maintenance::FOLDS_UNDER_LOCK.load(Ordering::Relaxed)
        );
        println!("P6S side={} at the end: {}", segments.name(), skip_report(segments));
        memory_report(segments, "at the end");
        let events = segments.events.lock().unwrap();
        let sealed: u64 = events.iter().filter(|e| e.reason.is_none()).map(|e| e.output_documents).sum();
        let merged: u64 = events.iter().filter(|e| e.reason.is_some()).map(|e| e.output_documents).sum();
        println!(
            "P8W side={} documents written by seals {sealed}, by merges {merged}: each sealed document was rewritten {:.2} times by merges; {} merge jobs",
            segments.name(),
            merged as f64 / sealed.max(1) as f64,
            events.iter().filter(|e| e.reason.is_some()).count(),
        );
        let sealed_bytes: u64 = events.iter().filter(|e| e.reason.is_none()).map(|e| e.output_bytes).sum();
        let merged_bytes: u64 = events.iter().filter(|e| e.reason.is_some()).map(|e| e.output_bytes).sum();
        let largest_merge = events.iter().filter(|e| e.reason.is_some()).map(|e| e.output_bytes).max().unwrap_or(0);
        let seal_off_lock = percentiles(events.iter().filter(|e| e.reason.is_none()).map(|e| e.off_lock).collect());
        let merge_off_lock = percentiles(events.iter().filter(|e| e.reason.is_some()).map(|e| e.off_lock).collect());
        println!(
            "P11W side={} segment bytes written (in-memory image) over the whole run: by seals {:.1} MB, by merges {:.1} MB, largest merge output {:.1} MB; seal job ms p50 {:.2} p99 {:.2} max {:.2}; merge job ms p50 {:.2} p99 {:.2} max {:.2}",
            segments.name(),
            sealed_bytes as f64 / 1e6,
            merged_bytes as f64 / 1e6,
            largest_merge as f64 / 1e6,
            seal_off_lock.0 / 1e6, seal_off_lock.1 / 1e6, seal_off_lock.2 / 1e6,
            merge_off_lock.0 / 1e6, merge_off_lock.1 / 1e6, merge_off_lock.2 / 1e6,
        );
        slow_commit_report(&segments.name());
        println!(
            "P8MAP side={} entity-map entries rewritten by merge commits {}, in {:.1} ms under the commit lock in all",
            segments.name(),
            MAP_REWRITES.load(Ordering::Relaxed),
            MAP_REWRITE_NANOSECONDS.load(Ordering::Relaxed) as f64 / 1e6,
        );
        if spike_map_off_lock() {
            println!("P10MAP side={} {}", segments.name(), map_off_lock_summary(&segments.store));
            println!("P12CAP side={} {}", segments.name(), map_cap_summary());
        }
        if spike_map_remap() {
            println!("P10MAP side={} {}", segments.name(), remap_summary(&segments.store));
        }
    }
    if let Some(buffered) = &buffered {
        buffered_report(buffered, "after ingest", seen, bytes_per_token);
        let store = &buffered.store;
        println!(
            "P6M side={} writer commits {}, rebased {}, longest rebase {:.1} us, longest commit-lock hold by a merge {:.1} us, most frozen heads waiting {}, longest retiring of old versions by the writer {:.1} us ({} over 1 ms)",
            buffered.name(),
            store.writer_commits.load(Ordering::Relaxed),
            store.rebased_commits.load(Ordering::Relaxed),
            store.longest_rebase.load(Ordering::Relaxed) as f64 / 1e3,
            store.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
            store.most_frozen.load(Ordering::Relaxed),
            store.longest_writer_drop.load(Ordering::Relaxed) as f64 / 1e3,
            store.slow_writer_drops.load(Ordering::Relaxed),
        );
        println!("P13M side={} {}", buffered.name(), bounded_merge_summary(store));
        slow_commit_report(&buffered.name());
        store.flush();
        buffered.rest();
        let version = store.snapshot();
        let live = version.live_documents().max(1) as f64;
        println!(
            "P8BUF side={} at the end, flushed: {} live documents; tree documents {} of which dead {} ({:.1}%); skipped at a merge because already dead {}; B per live document: entity map {:.1}, document table (16 B a document id ever handed out, {} ids) {:.1}, dead bitmap {:.1}; statistics correction {} terms",
            buffered.name(),
            version.live_documents(),
            version.tree.docs(),
            -version.live_correction,
            -version.live_correction as f64 * 100.0 / version.tree.docs().max(1) as f64,
            buffered.events.lock().unwrap().iter().map(|e| e.skipped_documents).sum::<u64>(),
            version.document_table.heap_bytes() as f64 / live,
            buffered.next_document.load(Ordering::Relaxed),
            version.rows.heap_bytes() as f64 / live,
            version.dead.heap_bytes() as f64 / live,
            version.correction.len(),
        );
        drop(version);
        let merged = TreeSide::over(store.snapshot().tree.clone(), 0);
        let (count, hash) = merged.content_digest();
        println!("P5CONTENT tuples={count} digest={hash:016x}");
    }
    if let Some(tree) = &tree {
        let (count, hash) = tree.content_digest();
        println!("P5CONTENT tuples={count} digest={hash:016x}");
    }
    if spike_bm25() {
        let lengths = if let Some(tree) = &tree {
            Some((tree.published.load_full().lengths.clone(), tree.documents()))
        } else {
            buffered.as_ref().map(|buffered| {
                let version = buffered.store.snapshot();
                (version.lengths.clone(), version.live_documents())
            })
        };
        if let Some((lengths, live)) = lengths {
            println!(
                "P9LEN side={} lengths by entity: {} entries, {} overflow entries (P17), about {:.1} B per live document (an estimate from the vector's shape and the overflow map's size), total length {} over {live} documents",
                side.name(),
                lengths.by_entity.len(),
                lengths.overflow.len(),
                lengths.heap_bytes() as f64 / live.max(1) as f64,
                lengths.total,
            );
        }
    }
    println!("P5 side={} done: {}", side.name(), side.state());
    spike_set_fixed(false);
    spike_set_blocked(false);
    spike_set_delta_terms(false);
    spike_set_merge_runs(false);
    spike_set_positions(0);
    spike_set_slots(false);
    spike_set_pricing(0);
}

/// P9: one corpus line as the harness analyses it (`FTP_LINE`, from 0): its length and the
/// frequency of each key named in `FTP_KEYS` (comma-separated; a leading `+` is the stem key).
#[test]
#[ignore = "spike P9: needs FTB_CORPUS, FTP_LINE and FTP_KEYS"]
fn ftp9_explain() {
    let line = env_u64("FTP_LINE", 0) as usize;
    let lines = load_lines(line + 1);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let doc = doc_of(analyzer, &lines[line]).expect("tokens");
    println!("P9EXPLAIN line {line}: length {}", doc.tokens);
    for key in std::env::var("FTP_KEYS").unwrap_or_default().split(',') {
        let key = key.strip_prefix('+').map_or(key.to_owned(), |stem| format!("{STEM}{stem}"));
        let found = doc.terms.iter().find(|term| term.term.as_str() == key);
        println!("P9EXPLAIN {key:?}: frequency {:?}, positions {:?}", found.map(|term| term.freq), found.map(|term| &term.positions));
    }
    let tokens = analyzer.tokens(&lines[line]);
    for (i, token) in tokens.iter().enumerate() {
        if ["to", "saint", "and"].contains(&token.as_str()) || analyzer.indexed_stem(token).as_deref() == Some("saint") {
            println!("P9EXPLAIN position {}: {token:?}", i + 1);
        }
    }
}

/// P10: the off-lock map rewrite's counters, one line.
fn map_off_lock_summary(store: &Store<Hybrid>) -> String {
    let c = &MAP_OFF_LOCK_COUNTERS;
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    format!(
        "map off the lock: {} merges; first pass {} entries; off the lock {:.1} ms in all; {} catch-up rounds off the lock over {} entries; {} entries caught up under the lock (most in one commit {}) in {:.1} ms in all, longest {:.1} us; {} writer commits and {} merge commits logged during a rewrite; {} moved documents updated or deleted during the rewrite, {} between the job's snapshot and the rewrite; {} looks that found too much left (longest {:.1} us); longest maintenance hold {:.1} us",
        load(&c.merges),
        load(&c.first_pass_entries),
        load(&c.off_lock_nanoseconds) as f64 / 1e6,
        load(&c.rounds),
        load(&c.caught_up_off_lock),
        load(&c.caught_up_under_lock),
        load(&c.most_under_lock),
        load(&c.under_lock_nanoseconds) as f64 / 1e6,
        load(&c.longest_under_lock) as f64 / 1e3,
        load(&c.logged_writer_commits),
        load(&c.logged_merge_commits),
        load(&c.moved_then_changed),
        load(&c.changed_before_rewrite),
        load(&c.lock_retries),
        load(&c.longest_look) as f64 / 1e3,
        store.metrics.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
    )
}

/// P10 B: the remaps' size and use, one line.
fn remap_summary(store: &Store<Hybrid>) -> String {
    let version = store.snapshot();
    format!(
        "remaps: {} retired inputs held, {:.1} MB ({:.1} B per live document); writers' lookups that followed a remap {}, steps followed {}; longest maintenance hold {:.1} us",
        version.remaps.len(),
        version.remap_bytes() as f64 / 1e6,
        version.remap_bytes() as f64 / version.live_documents.max(1) as f64,
        REMAP_LOOKUPS.load(Ordering::Relaxed),
        REMAP_STEPS.load(Ordering::Relaxed),
        store.metrics.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1e3,
    )
}

/// P11: what storing no positions changes before any timing. (1) The analysis: for every line,
/// the document and the tree's indexed terms counted per distinct token (no token list, no
/// positions) equal the ones collected per occurrence, less their positions. (2) What the
/// positions did for the score: the engine's TF-IDF divides an intersection's score by its
/// *slop*, read from the positions; with none it cannot. The plain tree with positions scores
/// every non-phrase query with and without that division, and this counts the change.
#[test]
#[ignore = "spike P11: needs FTB_CORPUS"]
fn ftp11_positions_off() {
    let documents = env_u64("FTB_DOCS", 30_000) as usize;
    let per_shape = env_u64("FTP_QUERIES", 40) as usize;
    let lines = load_lines(documents * 3);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    // (1) The analysis.
    let mut terms = 0u64;
    for line in &lines {
        spike_set_positions(0);
        let with = doc_of(analyzer, line);
        // No phonetic codes: rphonetic 4.0.2 panics on some non-ASCII tokens (it slices by byte).
        let indexed_with = analyzer.index_terms(line, true, false);
        spike_set_positions(2);
        let without = doc_of(analyzer, line);
        let indexed_without = analyzer.index_terms(line, true, false);
        let stripped = with.map(|doc| {
            let mut doc = (*doc).clone();
            for term in &mut doc.terms {
                assert_eq!(term.positions.len() as u32, term.freq, "a position per occurrence");
                term.positions = Box::new([]);
            }
            Arc::new(doc)
        });
        assert_eq!(stripped, without, "the document without positions differs on {line:?}");
        assert_eq!(indexed_with.exact, indexed_without.exact);
        assert_eq!(indexed_with.stems, indexed_without.stems);
        assert_eq!(indexed_with.phonetic, indexed_without.phonetic);
        assert_eq!(indexed_with.max_freq, indexed_without.max_freq);
        assert!(indexed_without.tokens.is_empty(), "no token list without positions");
        terms += without.map_or(0, |doc| doc.terms.len() as u64);
    }
    spike_set_positions(0);
    println!(
        "P11AGREE analysis: {} lines, {terms} document terms: documents and the tree's indexed terms (exact, stems, maximum frequency; phonetic codes not compared) identical with and without positions, less the positions",
        lines.len()
    );
    // (2) The slop: the plain tree with positions, the base documents in batches of 5000.
    spike_set_fixed(true);
    spike_set_merge_runs(true);
    let mut queries = query_set(analyzer, &lines[..documents], per_shape, 11);
    queries.retain(|query| !matches!(query.model, Shape::Phrase(_)));
    let tree = TreeSide::with_positions(0);
    let mut workload = Workload::new(&lines, documents * 3, 7);
    for _ in 0..documents / 5000 {
        tree.commit(&workload.changes(Kind::Create, 5000));
    }
    let index = tree.published.load_full();
    let columns = [Column {
        attr: &tree.attribute,
        index: &index,
    }];
    // shape -> [queries, hits, hits whose score changed, queries whose top 10 ids changed,
    //           queries whose top 10 order or membership changed], and the slops seen.
    let mut by_shape: BTreeMap<&str, [u64; 5]> = BTreeMap::new();
    let mut slops: BTreeMap<u64, u64> = BTreeMap::new();
    for query in &queries {
        let with = tree_search(&columns, &query.text).expect("the query parses");
        let without = spike_search_no_slop(&columns, &query.text).expect("the query parses");
        let mut a = with.clone();
        let mut b = without.clone();
        a.sort_unstable_by_key(|hit| hit.0);
        b.sort_unstable_by_key(|hit| hit.0);
        assert!(a.iter().map(|hit| hit.0).eq(b.iter().map(|hit| hit.0)), "the slop changed the hit set");
        let row = by_shape.entry(query.shape).or_default();
        row[0] += 1;
        row[1] += a.len() as u64;
        for (x, y) in a.iter().zip(&b) {
            if (x.1 - y.1).abs() > 1e-9 * y.1.abs().max(1.0) {
                row[2] += 1;
                *slops.entry((y.1 / x.1).round() as u64).or_default() += 1;
            }
        }
        let top_with: Vec<u64> = top_by_score(with, LIMIT).iter().map(|hit| hit.0).collect();
        let top_without: Vec<u64> = top_by_score(without, LIMIT).iter().map(|hit| hit.0).collect();
        let mut set_with = top_with.clone();
        let mut set_without = top_without.clone();
        set_with.sort_unstable();
        set_without.sort_unstable();
        row[3] += u64::from(set_with != set_without);
        row[4] += u64::from(top_with != top_without);
    }
    for (shape, row) in &by_shape {
        println!(
            "P11SLOP {shape}: {} queries, {} hits, {} hits whose TF-IDF score the slop divides ({:.1}%); top {LIMIT}: {} queries with other ids, {} with another order or other ids",
            row[0],
            row[1],
            row[2],
            row[2] as f64 * 100.0 / row[1].max(1) as f64,
            row[3],
            row[4]
        );
    }
    println!("P11SLOP divisors seen (slop: hits): {slops:?}");
    spike_set_fixed(false);
    spike_set_merge_runs(false);
}

/// P11: p50, p99 and max of `values`, as f64 (zeros when empty).
fn percentiles(mut values: Vec<u64>) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    values.sort_unstable();
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize] as f64;
    (at(0.5), at(0.99), *values.last().unwrap() as f64)
}

/// P12: the write phase running (for the slowest commits' report).
static CURRENT_PHASE: Mutex<String> = Mutex::new(String::new());

/// P12: one of the slowest writer commits of the segments side, with its timeline.
#[derive(Clone, Debug)]
struct SlowCommit {
    /// The whole apply (begin, the changes, commit), nanoseconds.
    total: u64,
    begin: u64,
    apply: u64,
    commit: u64,
    documents: usize,
    phase: String,
    timeline: CommitTimeline,
    /// Segments: dropping the version `commit` returned. Buffered tree: dropping the version the
    /// analysis read (counted in the analysis, not in the total). Nanoseconds.
    returned_drop: u64,
}

static SLOW_COMMITS: Mutex<Vec<SlowCommit>> = Mutex::new(Vec::new());
/// The slowest commits kept per write phase.
const SLOW_KEPT: usize = 3;

fn note_slow_commit(commit: SlowCommit) {
    let mut slow = SLOW_COMMITS.lock().unwrap();
    let in_phase: Vec<u64> = slow.iter().filter(|kept| kept.phase == commit.phase).map(|kept| kept.total).collect();
    if in_phase.len() < SLOW_KEPT {
        slow.push(commit);
    } else if let Some(&least) = in_phase.iter().min()
        && commit.total > least
    {
        let at = slow.iter().position(|kept| kept.phase == commit.phase && kept.total == least).unwrap();
        slow[at] = commit;
    }
}

/// P12: the slowest commits, each as a timeline in microseconds.
/// P13: free replaced versions on a thread of their own (`FTP_RECLAIM=1`); bound one buffered
/// merge (`FTP_BUF_MERGE_MAX_TOKENS`).
/// P19: what the side name says of the P19 switches.
fn p19_suffix() -> String {
    let mut suffix = String::new();
    if super::spike_df_array() {
        suffix += if super::spike_df_net() { "-df-array-net" } else { "-df-array" };
    }
    if super::spike_flat_entity_map() {
        suffix += "-flat-entity-map";
    }
    if super::shared_head::spike_shared_head() {
        suffix += "-shared-head";
    }
    if dictionary::spike_dictionary_leaf() > 0 {
        suffix += &format!("-dictionary-leaves-{}-whole-every-{}", dictionary::spike_dictionary_leaf(), dictionary::spike_dictionary_restart());
    }
    if super::settling::spike_settle_counts() {
        suffix += &format!("-settling-{}ms", super::settling::spike_settle_interval().as_millis());
    }
    if super::settling::spike_frequencies_when_needed() {
        suffix += "-frequencies-when-needed";
    }
    if super::settling::spike_reserve_results() {
        suffix += "-reserve-results";
    }
    for (name, switch) in P29_SWITCHES {
        if super::term_table::writer_switch(switch) {
            suffix += &name.trim_start_matches("FTP").to_lowercase().replace('_', "-");
        }
    }
    suffix
}

/// P19: [`p19_report`] for the side that ran.
fn p19_sides(
    segments: Option<&SegmentSide>,
    buffered: Option<&BufferedSide>,
) {
    if let Some(segments) = segments {
        let version = segments.store.snapshot();
        p19_report(&segments.name(), version.live_documents, &version.df, &version.dictionary);
    }
    if let Some(buffered) = buffered {
        let version = buffered.store.snapshot();
        p19_report(&buffered.name(), version.live_documents(), &version.df, &version.dictionary);
    }
}

/// P19: the dictionary and the array of the version `df` and `dictionary` belong to.
fn p19_report(
    side: &str,
    live: u64,
    df: &super::DfArray,
    dictionary: &super::TermDictionary,
) {
    if super::spike_df_array() {
        println!(
            "P19DF side={side} term dictionary: {} terms, about {:.1} MB ({:.1} B per live document); document-frequency array: {} entries, about {:.1} MB ({:.1} B per live document)",
            dictionary.len(),
            dictionary.heap_bytes() as f64 / 1e6,
            dictionary.heap_bytes() as f64 / live.max(1) as f64,
            df.counts.len(),
            df.heap_bytes() as f64 / 1e6,
            df.heap_bytes() as f64 / live.max(1) as f64,
        );
    }
}

/// P30, checks: before every so many commits of the segments side, its changes are applied with
/// other texts and the transaction is dropped (0: never).
static ABORT_EVERY: AtomicU64 = AtomicU64::new(0);
static COMMITS_SEEN: AtomicU64 = AtomicU64::new(0);
static ABORTED: AtomicU64 = AtomicU64::new(0);

/// P29: each switch with its variable.
const P29_SWITCHES: [(&str, u8); 5] = [
    ("FTP_CARRY_HASH", super::term_table::CARRY_HASH),
    ("FTP_LOOK_UP_TOGETHER", super::term_table::LOOK_UP_TOGETHER),
    ("FTP_HEAD_BY_ID", super::term_table::HEAD_BY_ID),
    ("FTP_SMALL_NODE_COUNTS", super::term_table::SMALL_NODE_COUNTS),
    ("FTP_LIGHT_PRIVATE_HEADS", super::term_table::LIGHT_PRIVATE_HEADS),
];

fn p13_switches() {
    super::spike_set_reclaim(env_u64("FTP_RECLAIM", 0) as u8);
    super::RECLAIM_BATCH.store(env_u64("FTP_RECLAIM_BATCH", 8) as usize, Ordering::Relaxed);
    // P19: document frequency by term id, the net change on update, the flat entity map.
    super::spike_set_df_array(env_u64("FTP_DF_ARRAY", 0) == 1);
    super::spike_set_df_net(env_u64("FTP_DF_NET", 0) == 1);
    assert!(!super::spike_df_net() || super::spike_df_array(), "FTP_DF_NET needs FTP_DF_ARRAY=1");
    super::spike_set_flat_entity_map(env_u64("FTP_FLAT_ENTITY_MAP", 0) == 1);
    super::buffered::spike_set_merge_max_tokens(env_u64("FTP_BUF_MERGE_MAX_TOKENS", 0));
    // P16: a private head per writer commit, at most this many waiting for the folder.
    super::buffered::spike_set_private_heads(env_u64("FTP_PRIVATE_HEADS", 0));
    super::maintenance::spike_set_private_heads(env_u64("FTP_PRIVATE_HEADS", 0));
    super::maintenance::FOLD_PAUSE_MICROSECONDS.store(env_u64("FTP_FOLD_PAUSE_MICROSECONDS", 0), Ordering::Relaxed);
    // P25c: one analysis on the buffered side, with its checks.
    ONE_ANALYSIS.store(env_u64("FTP_ONE_ANALYSIS", 0) == 1, Ordering::Relaxed);
    ONE_ANALYSIS_VERIFY.store(env_u64("FTP_P25C_VERIFY", 0) == 1, Ordering::Relaxed);
    ONE_ANALYSIS_BREAK.store(env_u64("FTP_P25C_BREAK", 0) == 1, Ordering::Relaxed);
    KEEP_TERMS.store(env_u64("FTP_KEEP_TERMS", 0) == 1, Ordering::Relaxed);
    assert!(
        !KEEP_TERMS.load(Ordering::Relaxed) || (ONE_ANALYSIS.load(Ordering::Relaxed) && spike_positions() != 2),
        "FTP_KEEP_TERMS needs FTP_ONE_ANALYSIS=1 and positions"
    );
    // P24: deferred deletes, 1 exact or 2 stale; built on private heads and the array.
    let deferred = env_u64("FTP_DEFERRED_DELETES", 0) as u8;
    assert!(
        deferred == 0
            || ((env_u64("FTP_PRIVATE_HEADS", 0) > 0 || deferred == super::DEFERRED_STALE) && super::spike_df_array())
            || (env_u64("FTP_SHARED_HEAD", 0) == 1 && deferred == super::DEFERRED_STALE),
        "FTP_DEFERRED_DELETES needs FTP_DF_ARRAY=1, and FTP_PRIVATE_HEADS for the exact mode"
    );
    // P29: the writer's cheaper parts.
    let mut switches = 0;
    for (name, switch) in P29_SWITCHES {
        if env_u64(name, 0) == 1 {
            switches |= switch;
        }
    }
    // P30: a head the versions share, whose frequencies are added up by the reader.
    let shared = env_u64("FTP_SHARED_HEAD", 0) == 1;
    assert!(
        !shared
            || (!super::spike_df_array()
                && env_u64("FTP_PRIVATE_HEADS", 0) == 0
                && deferred == super::DEFERRED_STALE
                && switches & !super::term_table::CARRY_HASH == 0),
        "FTP_SHARED_HEAD goes with FTP_DEFERRED_DELETES=2, and without FTP_DF_ARRAY, FTP_PRIVATE_HEADS and the P29 switches other than FTP_CARRY_HASH"
    );
    super::shared_head::spike_set_shared_head(shared);
    let settle = env_u64("FTP_SETTLE_COUNTS", 0) == 1;
    assert!(!settle || shared, "FTP_SETTLE_COUNTS=1 goes with FTP_SHARED_HEAD=1");
    super::settling::spike_set_settle_counts(settle);
    super::settling::spike_set_settle_interval(Duration::from_millis(env_u64("FTP_SETTLE_INTERVAL_MILLISECONDS", 5_000)));
    super::settling::spike_set_frequencies_when_needed(shared && env_u64("FTP_FREQUENCIES_WHEN_NEEDED", 0) == 1);
    super::settling::spike_set_reserve_results(env_u64("FTP_RESERVE_RESULTS", 0) == 1);
    super::settling::PUBLISH_DELAY_MICROSECONDS.store(env_u64("FTP_SETTLE_PUBLISH_DELAY_MICROSECONDS", 0), Ordering::Relaxed);
    super::settling::P31_BREAK.store(env_u64("FTP_P31_BREAK", 0) as u8, Ordering::Relaxed);
    super::settling::forget_newest();
    super::shared_head::P30_BREAK.store(env_u64("FTP_P30_BREAK", 0) as u8, Ordering::Relaxed);
    // P33: the segments' dictionaries as B-trees with leaves of this many bytes.
    dictionary::spike_set_dictionary(env_u64("FTP_DICTIONARY_LEAF", 0) as usize, env_u64("FTP_DICTIONARY_RESTART", 16) as usize);
    dictionary::spike_set_merge_by_cursors(env_u64("FTP_MERGE_BY_CURSORS", 0) == 1);
    dictionary::P33_BREAK.store(env_u64("FTP_P33_BREAK", 0) as u8, Ordering::Relaxed);
    ABORT_EVERY.store(env_u64("FTP_ABORT_EVERY", 0), Ordering::Relaxed);
    assert!(switches == 0 || shared || super::spike_df_array(), "the P29 switches need FTP_DF_ARRAY=1");
    super::term_table::spike_set_writer_switches(switches);
    super::term_table::P29_BREAK.store(env_u64("FTP_P29_BREAK", 0) as u8, Ordering::Relaxed);
    super::spike_set_deferred_deletes(deferred);
    super::P24_BREAK.store(env_u64("FTP_P24_BREAK", 0) as u8, Ordering::Relaxed);
}

/// SPIKE P24, after the write phases: the stale frequencies' drift at rest (segments), then the
/// query set at rest and with the most private heads a version may hold, each one delete, the
/// folder held meanwhile.
fn p24_reads(
    run: &Run<'_>,
    workload: &mut Workload<'_>,
    queries: &[QuerySpec],
    rounds: usize,
    segments: Option<&SegmentSide>,
) {
    let side = run.side;
    side.rest();
    if let Some(segments) = segments {
        p31_key_times(&segments.store.snapshot(), queries);
    }
    if let Some(segments) = segments.filter(|_| super::spike_deferred_deletes() == super::DEFERRED_STALE) {
        // The exact frequency of a key is the stale one less the deleted documents still held.
        let version = segments.store.snapshot();
        let (dead, held) = version.dead_held();
        let mut keys: Vec<&str> = Vec::new();
        for query in queries {
            match &query.segment {
                Query::Term(list) => keys.extend(list.iter().map(String::as_str)),
                Query::And(children) | Query::Or(children) => keys.extend(children.iter().flatten().map(String::as_str)),
                Query::Phrase(tokens) => keys.extend(tokens.iter().map(String::as_str)),
                Query::Prefix(_) => {}
            }
        }
        keys.sort_unstable();
        keys.dedup();
        let excess = version.dead_held_holding(&keys);
        let mut exact = (*version).clone();
        let shared = version.head.shared.is_some();
        if shared {
            exact.excess = Some(Arc::new(keys.iter().map(|key| (*key).to_owned()).zip(excess.iter().copied()).collect()));
        }
        let mut drift = Drift::default();
        for (key, excess) in keys.iter().zip(&excess) {
            let stale = version.document_frequency(key);
            drift.compare_frequency(0, stale, stale - excess);
            if *excess > 0 && !shared {
                let id = exact.dictionary.id(key).expect("a held key has an id");
                exact.df.bump(id, -(*excess as i64));
            }
        }
        // Prefix queries expand to terms outside `keys`: their scores use stale frequencies on
        // both sides, so the comparison covers the listed keys only. TF-IDF (RediSearch's, with
        // its floor), then BM25 on the same versions (the segments keep every length).
        let bm25_before = super::reader::spike_bm25();
        let mut bm25_drift = Drift::default();
        for (bm25, drift) in [(false, &mut drift), (true, &mut bm25_drift)] {
            spike_set_bm25(bm25);
            for query in queries {
                let by_id = |version: &Version<Hybrid>| {
                    let mut hits = search_segments(version, &query.segment, true, Want::All, imbl_terms_with_prefix);
                    hits.sort_unstable_by_key(|hit| hit.0);
                    hits
                };
                drift.compare_scores(0, &by_id(&version), &by_id(&exact));
            }
        }
        spike_set_bm25(bm25_before);
        drift.dead_share_most = dead as f64 / held.max(1) as f64;
        println!("P24DRIFT1M side={} tf-idf: {} deleted of {} held at rest; {}", side.name(), dead, held, drift.report());
        println!("P24DRIFT1M side={} bm25 scores only: {}", side.name(), bm25_drift.report());
    }
    run.query_phase(queries, "p24-no-pending", rounds, 1, None);
    super::FOLDER_HELD.store(true, Ordering::SeqCst);
    // Let a fold already running finish, so every delete below waits in a private head.
    std::thread::sleep(Duration::from_millis(50));
    let most = super::maintenance::spike_private_heads().max(super::buffered::spike_private_heads()) as usize;
    for _ in 0..most {
        let changes = workload.changes(Kind::Delete, 1);
        side.commit(&changes);
    }
    println!("P24READS side={} {most} single-delete commits waiting for the folder: {}", side.name(), side.state());
    run.query_phase(queries, "p24-pending-deletes", rounds, 1, None);
    super::FOLDER_HELD.store(false, Ordering::SeqCst);
    side.rest();
}

fn bounded_merge_summary(store: &super::buffered::BufStore) -> String {
    format!(
        "{} merges cut short by the bound (FTP_BUF_MERGE_MAX_TOKENS={}), most frozen heads left behind by one {}",
        store.bounded_merges.load(Ordering::Relaxed),
        super::buffered::spike_merge_max_tokens(),
        store.most_heads_left.load(Ordering::Relaxed)
    )
}

/// P13: times `ftp6_agree` compared a limit by score with scored hits read from another version.
static TOP_RACES: AtomicU64 = AtomicU64::new(0);

fn p13_switches_off() {
    super::reclaim_settle();
    super::spike_set_reclaim(0);
    super::spike_set_df_array(false);
    super::spike_set_df_net(false);
    super::spike_set_flat_entity_map(false);
    super::buffered::spike_set_merge_max_tokens(0);
    super::buffered::spike_set_private_heads(0);
    super::maintenance::spike_set_private_heads(0);
    super::maintenance::FOLD_PAUSE_MICROSECONDS.store(0, Ordering::Relaxed);
    if ONE_ANALYSIS.swap(false, Ordering::Relaxed) {
        println!(
            "P25C one analysis on the buffered side; {} texts checked against the two analyses",
            ONE_ANALYSIS_VERIFIED.swap(0, Ordering::Relaxed)
        );
    }
    if KEEP_TERMS.swap(false, Ordering::Relaxed) {
        println!(
            "P25C kept terms on the buffered side; {} old versions checked against the analysis of their text",
            KEPT_VERIFIED.swap(0, Ordering::Relaxed)
        );
    }
    ONE_ANALYSIS_VERIFY.store(false, Ordering::Relaxed);
    ONE_ANALYSIS_BREAK.store(false, Ordering::Relaxed);
    super::spike_set_deferred_deletes(0);
    super::term_table::spike_set_writer_switches(0);
    super::term_table::P29_BREAK.store(0, Ordering::Relaxed);
    if super::shared_head::spike_shared_head() {
        println!(
            "P30 shared head: {} slots of unpublished writes marked dead; {} writes aborted on purpose",
            super::shared_head::ABANDONED_SLOTS.swap(0, Ordering::Relaxed),
            ABORTED.swap(0, Ordering::Relaxed)
        );
    }
    if super::settling::spike_settle_counts() {
        println!("P31 settling: {}", super::settling::COUNTERS.take());
    }
    super::settling::spike_set_settle_counts(false);
    super::settling::spike_set_frequencies_when_needed(false);
    super::settling::spike_set_reserve_results(false);
    super::settling::PUBLISH_DELAY_MICROSECONDS.store(0, Ordering::Relaxed);
    super::settling::P31_BREAK.store(0, Ordering::Relaxed);
    super::shared_head::spike_set_shared_head(false);
    super::shared_head::P30_BREAK.store(0, Ordering::Relaxed);
    dictionary::spike_set_dictionary(0, 16);
    dictionary::spike_set_merge_by_cursors(false);
    dictionary::P33_BREAK.store(0, Ordering::Relaxed);
    ABORT_EVERY.store(0, Ordering::Relaxed);
    super::P24_BREAK.store(0, Ordering::Relaxed);
}

/// P16: the folder's line for the side that ran, when private heads are on.
fn p16_report(
    name: &str,
    segments: bool,
    buffered: Option<&BufferedSide>,
) {
    if segments && super::maintenance::spike_private_heads() > 0 {
        println!("P16F side={name} {}", segment_fold_summary());
    }
    if let Some(buffered) = buffered.filter(|_| super::buffered::spike_private_heads() > 0) {
        println!("P16F side={name} {}", fold_summary(&buffered.store));
    }
}

/// P16: what the segment store's folder did.
fn segment_fold_summary() -> String {
    let counters = &super::maintenance::FOLD_COUNTERS;
    let folds = counters.folds.load(Ordering::Relaxed);
    format!(
        "folds {folds}, folder busy {:.2} s in all, private heads folded {} (most at once {}, {} folded under the lock before a freeze), fold mean {:.1} us, longest {:.1} us, longest commit-lock hold by a fold {:.1} us; most private heads in a version {}; writer waits for the folder {} ({:.1} ms in all, longest {:.1} us)",
        counters.fold_nanoseconds.load(Ordering::Relaxed) as f64 / 1e9,
        counters.folded_heads.load(Ordering::Relaxed),
        counters.most_folded_at_once.load(Ordering::Relaxed),
        counters.folded_under_lock.load(Ordering::Relaxed),
        counters.fold_nanoseconds.load(Ordering::Relaxed) as f64 / 1e3 / folds.max(1) as f64,
        counters.longest_fold.load(Ordering::Relaxed) as f64 / 1e3,
        counters.longest_fold_hold.load(Ordering::Relaxed) as f64 / 1e3,
        counters.most_pending.load(Ordering::Relaxed),
        counters.writer_waits.load(Ordering::Relaxed),
        counters.writer_wait_nanoseconds.load(Ordering::Relaxed) as f64 / 1e6,
        counters.longest_writer_wait.load(Ordering::Relaxed) as f64 / 1e3,
    )
}

/// P16: what the buffered tree's folder did.
fn fold_summary(store: &super::buffered::BufStore) -> String {
    let counters = &store.fold_counters;
    let folds = counters.folds.load(Ordering::Relaxed);
    format!(
        "folds {folds}, folder busy {:.2} s in all, private heads folded {} (most at once {}), fold mean {:.1} us, longest {:.1} us, longest commit-lock hold by a fold {:.1} us; most private heads in a version {}; writer waits for the folder {} ({:.1} ms in all, longest {:.1} us)",
        counters.fold_nanoseconds.load(Ordering::Relaxed) as f64 / 1e9,
        counters.folded_heads.load(Ordering::Relaxed),
        counters.most_folded_at_once.load(Ordering::Relaxed),
        counters.fold_nanoseconds.load(Ordering::Relaxed) as f64 / 1e3 / folds.max(1) as f64,
        counters.longest_fold.load(Ordering::Relaxed) as f64 / 1e3,
        counters.longest_fold_hold.load(Ordering::Relaxed) as f64 / 1e3,
        counters.most_pending.load(Ordering::Relaxed),
        counters.writer_waits.load(Ordering::Relaxed),
        counters.writer_wait_nanoseconds.load(Ordering::Relaxed) as f64 / 1e6,
        counters.longest_writer_wait.load(Ordering::Relaxed) as f64 / 1e3,
    )
}

fn slow_commit_report(side: &str) {
    if super::spike_reclaim() {
        let counters = &super::RECLAIM_COUNTERS;
        println!(
            "P13R side={side} reclaimer: {} values handed over, longest single drop {:.1} us, {:.1} ms of drops in all",
            counters.handed.load(Ordering::Relaxed),
            counters.longest_drop.load(Ordering::Relaxed) as f64 / 1e3,
            counters.drop_nanoseconds.load(Ordering::Relaxed) as f64 / 1e6,
        );
    }
    let mut slow = SLOW_COMMITS.lock().unwrap().clone();
    slow.sort_by(|a, b| a.phase.cmp(&b.phase).then(b.total.cmp(&a.total)));
    let us = |nanoseconds: u64| nanoseconds as f64 / 1e3;
    for (rank, commit) in slow.iter().enumerate() {
        let t = &commit.timeline;
        let accounted = t.begin_writer_wait + t.begin_lock_wait + t.begin_clone;
        let committed = t.commit_lock_wait + t.fork_drop + t.replay + t.publish + t.retire
            + if t.changes == 0 { commit.returned_drop } else { 0 };
        println!(
            "P12T side={side} slow commit {}: {:.1} us in phase {} ({} documents) = begin {:.1} (writer mutex {:.1}, commit lock {:.1}, clone {:.1}, other {:.1}) + apply the changes {:.1} + commit {:.1} (commit lock {:.1} of which at a gate {:.1}, fork drop {:.1}, replay {:.1} after {} maintenance commits, publish {:.1}, retire the old versions {:.1}, drop of a version the writer held {:.1} [buffered: the one its analysis read, not in the total], other {:.1})",
            rank + 1,
            us(commit.total),
            commit.phase,
            commit.documents,
            us(commit.begin),
            us(t.begin_writer_wait),
            us(t.begin_lock_wait),
            us(t.begin_clone),
            us(commit.begin.saturating_sub(accounted)),
            us(commit.apply),
            us(commit.commit),
            us(t.commit_lock_wait),
            us(t.gate_wait),
            us(t.fork_drop),
            us(t.replay),
            t.rebased,
            us(t.publish),
            us(t.retire),
            us(commit.returned_drop),
            us(commit.commit.saturating_sub(committed)),
        );
    }
}

/// P12: the cap's counters.
fn map_cap_summary() -> String {
    let c = &MAP_CAP_COUNTERS;
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    format!(
        "cap: reached by {} merges, entries left then {} in all (most {}); most rounds in one merge {}; {} writer commits waited at a gate, {:.1} ms in all, longest {:.1} us; longest a gate stayed closed {:.1} us",
        load(&c.caps_reached),
        load(&c.left_at_cap),
        load(&c.most_left_at_cap),
        load(&c.most_rounds),
        load(&c.gate_waits),
        load(&c.gate_wait_nanoseconds) as f64 / 1e6,
        load(&c.longest_gate_wait) as f64 / 1e3,
        load(&c.longest_gate_closed) as f64 / 1e3,
    )
}

/// P12: the cap's switches from the environment.
fn map_cap_from_environment() {
    spike_set_map_rounds_max(env_u64("FTP_MAP_ROUNDS_MAX", 0));
    spike_set_map_cap_action(match std::env::var("FTP_MAP_CAP_ACTION").as_deref() {
        Ok("gate") => CAP_GATE,
        Ok("lock") | Err(_) => CAP_LOCK,
        Ok(other) => panic!("FTP_MAP_CAP_ACTION={other}: lock or gate"),
    });
    spike_set_map_catch_up_delay(env_u64("FTP_MAP_CATCH_UP_DELAY_NANOSECONDS", 0));
}

/// P26: the fast analysis gives the same document as [`doc_of`], term for term, for every line
/// of the corpus and for texts made to be awkward, with the cache kept across texts.
#[test]
#[ignore = "spike P26: needs FTB_CORPUS"]
fn ftp26_same_documents() {
    let lines = load_lines(env_u64("FTB_DOCS", 200_000) as usize);
    let fault = fault_from_environment();
    let default = config();
    let compare = |fast: &mut FastAnalysis, analyzer: &Analyzer, text: &str| -> (u64, u64) {
        let expected = doc_of(analyzer, text);
        let found = fast.document(analyzer, text);
        assert_eq!(found, expected, "the fast analysis differs on {text:?}");
        expected.map_or((0, 0), |doc| (doc.terms.len() as u64, u64::from(doc.tokens)))
    };
    // 64 slots: nearly every word meets another one in its slot. None: no cache.
    for slots in [WordCache::SLOTS, 64, 0] {
        let mut fast = FastAnalysis::new(slots, fault);
        let (mut terms, mut tokens) = (0u64, 0u64);
        for line in &lines {
            let counted = compare(&mut fast, &default.analyzer, line);
            terms += counted.0;
            tokens += counted.1;
        }
        println!(
            "P26SAME {slots} cache slots: {} corpus lines, {tokens} tokens, {terms} document terms identical; cache hits {}, misses {}",
            lines.len(),
            fast.words.hits,
            fast.words.misses
        );
    }
    // Random texts over pieces the corpus hardly has: escapes, control characters, characters
    // whose lowercase is another length, words that differ past their eighth byte.
    let pieces = [
        " ", " ", "\t", "\\", "\\\\", "\\ ", "\\-", "-", ",", "\n", "\u{0}", "\u{1}", "\u{2}", "\u{7f}", "_", "\u{a0}",
        "\u{130}", "\u{df}", "\u{1e9e}", "\u{3a3}", "\u{c9}t\u{c9}", "\u{4e2d}\u{6587}", "\u{1f600}", "a", "The", "fox",
        "running", "Runs", "ran", "nationality", "nationalities", "national", "nationals", "organization", "organizations", "\u{43a}\u{43d}\u{438}\u{433}\u{438}",
    ];
    let stopwords = [ArcStr::from("The"), ArcStr::from("running"), ArcStr::from("\u{c9}t\u{c9}")];
    let long_word = "Running".repeat(40_000);
    let long_text = "Many words running over organizations ".repeat(20_000);
    for (language, stopwords) in [(None, None), (None, Some(&stopwords[..])), (Some("russian"), None), (Some("french"), None), (Some("chinese"), None)] {
        let analyzer = Analyzer::new(language, stopwords);
        for slots in [WordCache::SLOTS, 7, 0] {
            let mut fast = FastAnalysis::new(slots, fault);
            let mut random = Rng(26);
            let mut terms = 0u64;
            for _ in 0..20_000 {
                let text: String = (0..random.below(40)).map(|_| pieces[random.below(pieces.len() as u64) as usize]).collect();
                terms += compare(&mut fast, &analyzer, &text).0;
            }
            for text in ["", " ", "\\", long_word.as_str(), long_text.as_str(), "after the long ones"] {
                terms += compare(&mut fast, &analyzer, text).0;
            }
            println!("P26SAME {language:?}, {} stop words, {slots} cache slots: 20,006 made texts, {terms} document terms identical", stopwords.map_or(0, <[_]>::len));
        }
    }
}

/// P26: a word's terms from the cache are those of no cache: for every token of the corpus, when
/// words share a slot, and when they share a whole hash.
#[test]
#[ignore = "spike P26: needs FTB_CORPUS"]
fn ftp26_cache_collisions() {
    let lines = load_lines(env_u64("FTB_DOCS", 200_000) as usize);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let mut fast = [FastAnalysis::new(WordCache::SLOTS, fault_from_environment()), FastAnalysis::new(WordCache::SLOTS, fault_from_environment())];
    let distinct: HashSet<String> = lines.iter().flat_map(|line| analyzer.tokens(line)).collect();
    let mut distinct: Vec<String> = distinct.into_iter().collect();
    distinct.sort_unstable();
    let mut stems = 0u64;
    let mut same = |cache: &mut WordCache, word: &str, hash: u64| {
        let terms = cache.terms_hashed(analyzer, word, hash);
        assert_eq!(terms.word, word, "the cache gives another word");
        let stem = analyzer.indexed_stem(word).map(|stem| format!("{STEM}{stem}"));
        assert_eq!(terms.stem.as_deref(), stem.as_deref(), "the cache gives another stem for {word:?}");
        stems += u64::from(stem.is_some());
    };
    let [one_hash, few_hashes] = &mut fast;
    // Every word under one hash, each followed by the word before it and by itself again: the
    // word that was replaced, then a hit.
    for pair in distinct.windows(2) {
        for word in [&pair[1], &pair[0], &pair[0]] {
            same(&mut one_hash.words, word, 26);
        }
    }
    // Different hashes, one slot.
    for (at, word) in distinct.iter().enumerate() {
        same(&mut few_hashes.words, word, at as u64 * WordCache::SLOTS as u64);
        same(&mut few_hashes.words, word, at as u64 * WordCache::SLOTS as u64);
    }
    println!(
        "P26CACHE {} distinct words: the same stems as without a cache; one hash for all: {} hits, {} misses; one slot for all: {} hits, {} misses; {stems} stems compared",
        distinct.len(),
        one_hash.words.hits,
        one_hash.words.misses,
        few_hashes.words.hits,
        few_hashes.words.misses
    );
}

/// P26: the analysis alone, per document, second pass over the corpus lines.
#[test]
#[ignore = "timing, spike P26: needs FTB_CORPUS"]
fn ftp26_analysis_timing() {
    let lines = load_lines(env_u64("FTB_DOCS", 200_000) as usize);
    let configuration = config();
    let analyzer = &configuration.analyzer;
    let mut token = String::new();
    let mut kept = FastAnalysis::new(WordCache::SLOTS, Fault::None);
    let mut uncached = FastAnalysis::new(0, Fault::None);
    let time = |name: &str, analyse: &mut dyn FnMut(&str) -> u64| {
        for pass in 1..=2 {
            let mut sum = 0u64;
            let mut times: Vec<u64> = lines
                .iter()
                .map(|line| {
                    let started = Instant::now();
                    let count = analyse(line);
                    let time = started.elapsed().as_nanos() as u64;
                    sum += count;
                    time
                })
                .collect();
            let mean = times.iter().sum::<u64>() as f64 / times.len() as f64 / 1e3;
            times.sort_unstable();
            println!(
                "P26TIME {name}: pass {pass}: mean {mean:.2} us, p50 {:.2}, p99 {:.2} ({} documents, sum {sum})",
                times[times.len() / 2] as f64 / 1e3,
                times[times.len() * 99 / 100] as f64 / 1e3,
                times.len()
            );
        }
    };
    let terms = |document: Option<Arc<Doc>>| document.map_or(0, |doc| doc.terms.len() as u64);
    time("tokens, a String each", &mut |line| analyzer.tokens(line).len() as u64);
    time("tokens, one buffer", &mut |line| {
        let mut count = 0;
        analyzer.for_each_token(line, &mut token, |_| count += 1);
        count
    });
    time("document, switch off", &mut |line| terms(doc_of(analyzer, line)));
    time("document, fast without the cache", &mut |line| terms(uncached.document(analyzer, line)));
    time("document, fast", &mut |line| terms(kept.document(analyzer, line)));
    println!("P26TIME cache over both passes: {} hits, {} misses", kept.words.hits, kept.words.misses);
}
