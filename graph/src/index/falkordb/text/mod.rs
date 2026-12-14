//! The text kind: the native fulltext index, the replacement for RediSearch's TEXT fields.
//!
//! # An inverted index in the string tree
//!
//! A text column is one [`StrTree`] of `(key, doc)` tuples. The tree keeps each distinct key once
//! with its docs as sorted varint deltas, so a key *is* a posting list. A key is
//!
//! ```text
//! exact term      term
//! stem           \x02 stem
//! phonetic code  \x03 code
//! every doc      \x01          (id << 16 | mf)
//! dictionary     \x04 term     (doc 0)
//! positions      \x05 term
//! variants       \x06 key \0 term   (doc 0)
//! ```
//!
//! and a term's posting is not the entity id alone but `id << 16 | tf << 8 | mf` ([`posting`]):
//! `tf` the term's frequency in the doc's value and `mf` the highest any term has (RediSearch's
//! `maxTermFreq`, the TFIDF norm). The low bits do not change the order of entities, so a term's
//! postings are one run sorted by entity, and scoring reads its frequencies where it reads the
//! doc. `tf` is RediSearch's *weighted* frequency: an occurrence counts `max(1, ⌊weight⌋)`, and a
//! stem's `max(1, ⌊weight · 0.2⌋)` (`forward_index.c`), so a field's weight is baked in.
//!
//! A term's `\x05` run holds `id << 16 | pos` ([`position`]) for each position `pos` (from 1, stop
//! words taking none, as RediSearch numbers them) it is at in each doc: sorted by entity and then
//! position, so a phrase is checked by walking its terms' runs together, and an intersection's
//! terms' nearest positions give RediSearch's proximity divisor.
//!
//! Writers stage `term \0 tf mf` keys against the entity id
//! ([`for_each_stored_key`](TextIndex::for_each_stored_key)), as every column stages entity ids:
//! the column turns them into postings as it applies them ([`TextIndex::add_encoded`]).
//!
//! Each exact term is one key, so the keys from a prefix on are the terms with that prefix: a prefix
//! query walks them and reads their postings as it goes. A fuzzy query visits few of the terms it
//! passes, so it walks the `\x04` dictionary instead, which holds each exact term once with no
//! postings between them, seeking past the terms its automaton rules out as RediSearch prunes its
//! term trie. The column keeps the dictionary in step with the postings as it applies changes: a
//! term goes in when its first posting does and out with its last ([`TextIndex::add_encoded`],
//! [`TextIndex::remove_encoded`]); writers never stage it.
//! Tokens hold no control character (the tokenizer drops them, as RediSearch does), so the
//! namespaces sort before every term and `\0` ends a term unambiguously.
//!
//! A stem or code has no positions of its own: it is at the positions of the terms indexed under
//! it, which the `\x06` variants list (`\x06\x02stem \0 term`, one key per pair), kept with
//! the dictionary. A query reads them for RediSearch's proximity divisor, which takes a stem's
//! occurrences where its terms occur.
//!
//! The `\x01` run lists every doc the column holds a value for: it answers `*`, and counting it
//! as it changes ([`TextIndex::docs`]) gives TFIDF its document count without a scan.
//!
//! # Versions
//!
//! The tree is copy-on-write like every native column, so a text column forks, publishes, builds
//! online and rolls back with the rest of the index: writers stage tuples
//! ([`for_each_stored_key`](TextIndex::for_each_stored_key)), and nothing here knows about
//! versions.

pub mod analyzer;
pub mod query;
pub mod redisearch_syntax;

use std::fmt;
use std::sync::Arc;

use arcstr::ArcStr;

use super::data_structures::cow_btree::{StrRange, StrTree, spike_fixed};
use super::docs::DocIter;
use super::encode::{ColumnKey, KeyKind};
use super::tuples::EncodedTuples;
use crate::runtime::value::Value;
use analyzer::Analyzer;

/// The key of the run listing every doc.
pub const ALL_DOCS: &str = "\u{1}";
/// The namespace of stems.
pub const STEM: char = '\u{2}';
/// The namespace of phonetic codes.
pub const PHONETIC: char = '\u{3}';
/// The namespace of the term dictionary.
pub const DICT: char = '\u{4}';
/// The namespace of term positions.
pub const POSITIONS: char = '\u{5}';
/// The namespace of the terms a stem or a phonetic code is indexed from.
pub const VARIANTS: char = '\u{6}';
/// SPIKE P18: namespace of adjacent-word-pair keys, `\x07first second`.
pub const PAIR: char = '\u{7}';
/// Ends a term in a staged key, before its frequencies.
pub const TERM_END: char = '\0';

/// Starts a text column's attribute in its column key, so it never meets the Range column of the
/// same attribute: attribute names hold no NUL.
const COLUMN_NS: char = '\0';

/// The column-key attribute of `attr`'s text column.
#[must_use]
pub fn column_attr(attr: &str) -> ArcStr {
    let mut key = String::with_capacity(attr.len() + 1);
    key.push(COLUMN_NS);
    key.push_str(attr);
    ArcStr::from(key)
}

/// The graph attribute a column key's attribute names: itself for a Range column, without the
/// namespace for a text column.
#[must_use]
pub fn attribute_of(key_attr: &ArcStr) -> ArcStr {
    key_attr
        .strip_prefix(COLUMN_NS)
        .map_or_else(|| key_attr.clone(), ArcStr::from)
}

/// Whether a column-key attribute is a text column's.
#[must_use]
pub fn is_text_attr(key_attr: &str) -> bool {
    key_attr.starts_with(COLUMN_NS)
}

/// A frequency as one key `char`: `1..=0xD7FF`, the scalar values below the surrogates, so the
/// key stays valid UTF-8 and frequencies sort by value.
#[must_use]
pub fn freq_char(freq: u32) -> char {
    char::from_u32(freq.clamp(1, 0xD7FF)).expect("below the surrogates")
}

/// The term (with its namespace) and `(tf, mf)` of a posting key, or `None` for the
/// [`ALL_DOCS`] key or a malformed one.
#[must_use]
pub fn decode_key(key: &[u8]) -> Option<(&[u8], u32, u32)> {
    let end = key.iter().rposition(|&b| b == 0)?;
    let freqs = std::str::from_utf8(&key[end + 1..]).ok()?;
    let mut chars = freqs.chars();
    let tf = chars.next()? as u32;
    let mf = chars.next()? as u32;
    Some((&key[..end], tf, mf))
}

/// Bits of a posting below the entity id: `tf` then `mf`, 8 bits each.
const FREQ_BITS: u32 = 16;

/// The posting of entity `id` with frequencies `tf` and `mf`. A frequency over 255 scales both
/// down to fit, so `tf / mf` keeps its value.
#[must_use]
pub fn posting(
    id: u64,
    tf: u32,
    mf: u32,
) -> u64 {
    debug_assert!(
        id < 1 << (64 - FREQ_BITS),
        "an entity id fits above the frequencies"
    );
    let top = tf.max(mf);
    let fit = |f: u32| {
        if top > 255 {
            ((u64::from(f) * 255 + u64::from(top) / 2) / u64::from(top)) as u32
        } else {
            f
        }
        .clamp(1, 255)
    };
    (id << FREQ_BITS) | (u64::from(fit(tf)) << 8) | u64::from(fit(mf))
}

/// The posting of `term` at position `pos` of entity `id`'s value, in the `\x05` run. A position
/// past 65535 is kept as 65535.
#[must_use]
pub fn position(
    id: u64,
    pos: u32,
) -> u64 {
    debug_assert!(
        id < 1 << (64 - FREQ_BITS),
        "an entity id fits above the position"
    );
    (id << FREQ_BITS) | u64::from(pos.min(0xFFFF))
}

/// The entity and position of a [`position`] posting.
#[must_use]
pub const fn position_parts(posting: u64) -> (u64, u32) {
    (posting >> FREQ_BITS, (posting & 0xFFFF) as u32)
}

/// The entity, `tf` and `mf` of a [`posting`].
#[must_use]
pub const fn posting_parts(posting: u64) -> (u64, u32, u32) {
    (
        posting >> FREQ_BITS,
        ((posting >> 8) & 0xff) as u32,
        (posting & 0xff) as u32,
    )
}

/// The term (with its namespace) and positions of a staged positions key.
fn decode_positions_key(key: &[u8]) -> Option<(&[u8], impl Iterator<Item = u32> + '_)> {
    let end = key.iter().rposition(|&b| b == 0)?;
    let positions = std::str::from_utf8(&key[end + 1..]).ok()?;
    Some((&key[..end], positions.chars().map(|c| c as u32)))
}

/// RediSearch's `STEM_TOKEN_FACTOR`: a stem occurrence weighs this much of a token's.
const STEM_TOKEN_FACTOR: f64 = 0.2;

/// What one occurrence adds to a term's frequency in a field of `weight` (`forward_index.c`:
/// `MAX(1, (uint32_t)score)`).
fn occurrence_weight(weight: f64) -> u32 {
    (weight as u32).max(1)
}

/// The per-field settings of a text column, and its index's analyzer.
pub struct TextConfig {
    pub analyzer: Analyzer,
    /// The field's weight: a scoring multiplier, as RediSearch's `WEIGHT`.
    pub weight: f64,
    /// Whether stems are indexed (RediSearch's `NOSTEM` is `false`).
    pub stem: bool,
    /// Whether phonetic codes are indexed.
    pub phonetic: bool,
}

impl fmt::Debug for TextConfig {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("TextConfig")
            .field("weight", &self.weight)
            .field("stem", &self.stem)
            .field("phonetic", &self.phonetic)
            .finish_non_exhaustive()
    }
}

impl TextConfig {
    /// A field with RediSearch's defaults (weight 1, stemmed, not phonetic), in `language` with
    /// `stopwords`.
    #[must_use]
    pub fn new(
        language: Option<&str>,
        stopwords: Option<&[ArcStr]>,
        weight: Option<f64>,
        nostem: Option<bool>,
        phonetic: bool,
    ) -> Self {
        Self {
            analyzer: Analyzer::new(language, stopwords),
            weight: weight.unwrap_or(1.0),
            stem: !nostem.unwrap_or(false),
            phonetic,
        }
    }
}

/// SPIKE P5: the fan-out of a text column's tree, by build feature (256 as built).
#[cfg(feature = "ft-fanout-64")]
pub const TEXT_FANOUT: usize = 64;
#[cfg(feature = "ft-fanout-16")]
pub const TEXT_FANOUT: usize = 16;
#[cfg(not(any(feature = "ft-fanout-64", feature = "ft-fanout-16")))]
pub const TEXT_FANOUT: usize = 256;

/// One text column: the postings of one attribute of one label or type.
#[derive(Clone)]
pub struct TextIndex {
    tree: StrTree<TEXT_FANOUT>,
    /// How many docs the [`ALL_DOCS`] run lists.
    docs: u64,
    config: Arc<TextConfig>,
}

impl TextIndex {
    #[must_use]
    pub fn new(config: Arc<TextConfig>) -> Self {
        Self {
            tree: StrTree::default(),
            docs: 0,
            config,
        }
    }

    #[must_use]
    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// How many entities this column holds a value for.
    #[must_use]
    pub const fn docs(&self) -> u64 {
        self.docs
    }

    /// Call `emit` with each key `value` is stored under: none unless it is a string with some
    /// token. Every key is of [`KeyKind::Text`].
    pub fn for_each_stored_key(
        &self,
        value: &Value,
        mut emit: impl FnMut(KeyKind, ColumnKey),
    ) {
        let Value::String(text) = value else {
            return;
        };
        let cfg = &*self.config;
        let terms = cfg.analyzer.index_terms(text, cfg.stem, cfg.phonetic);
        if terms.max_freq == 0 {
            return;
        }
        let token_w = occurrence_weight(cfg.weight);
        let stem_w = occurrence_weight(cfg.weight * STEM_TOKEN_FACTOR);
        // RediSearch divides by the document's maximum frequency over all its fields. A column
        // holds one field, so it divides by that field's maximum at unit weight instead: the
        // same for a weight-1 field, and a heavier field still scores higher (a weighted
        // maximum would cancel the weight out of `tf / mf`).
        let max_of =
            |m: &std::collections::HashMap<String, u32>| m.values().copied().max().unwrap_or(0);
        let mf = if spike_length_in_posting() {
            freq_char(length_code(terms.exact.values().sum()))
        } else {
            freq_char(
                max_of(&terms.exact)
                    .max(max_of(&terms.stems))
                    .max(max_of(&terms.phonetic)),
            )
        };
        let mut key = String::new();
        let mut push = |ns: Option<char>, term: &str, tf: u32| {
            key.clear();
            if let Some(ns) = ns {
                key.push(ns);
            }
            key.push_str(term);
            key.push(TERM_END);
            key.push(freq_char(tf));
            key.push(mf);
            emit(KeyKind::Text, ColumnKey::Tag(ArcStr::from(key.as_str())));
        };
        for (term, &tf) in &terms.exact {
            push(None, term, tf * token_w);
        }
        for (term, &tf) in &terms.stems {
            push(Some(STEM), term, tf * stem_w);
        }
        for (code, &tf) in &terms.phonetic {
            push(Some(PHONETIC), code, tf * token_w);
        }
        // SPIKE P18: adjacent pairs; they count in neither the length nor the maximum.
        for (pair, &tf) in &terms.pairs {
            push(None, pair, tf * token_w);
        }
        // One staged key per term holds all its positions; the column applies each as a tuple.
        // A change removes before it adds, so a position the old and new values share stays.
        // SPIKE P11: with no positions (mode 2) the analyser kept no token list and no position
        // key is built; P7's mode 2 built them here and dropped them in `postings_of`.
        let mut positions: std::collections::HashMap<&str, String> =
            std::collections::HashMap::with_capacity(terms.exact.len());
        for (i, token) in terms.tokens.iter().enumerate() {
            positions
                .entry(token.as_str())
                .or_insert_with(|| {
                    let mut k = String::with_capacity(token.len() + 8);
                    k.push(POSITIONS);
                    k.push_str(token);
                    k.push(TERM_END);
                    k
                })
                .push(freq_char(u32::try_from(i + 1).unwrap_or(u32::MAX)));
        }
        for key in positions.into_values() {
            emit(KeyKind::Text, ColumnKey::Tag(ArcStr::from(key)));
        }
        // The doc's norm rides along: `*` scores a doc `1 / mf`, as RediSearch scores its
        // wildcard's virtual results.
        let mut all = String::from(ALL_DOCS);
        all.push(mf);
        emit(KeyKind::Text, ColumnKey::Tag(ArcStr::from(all)));
    }

    /// Append the tuples `(value, id)` takes to `out`.
    pub fn push_encoded(
        &self,
        value: &Value,
        id: u64,
        out: &mut EncodedTuples,
    ) {
        self.for_each_stored_key(value, |kind, key| out.push(kind, key, id));
    }

    /// Add encoded tuples, as postings. The [`ALL_DOCS`] tuples go in one at a time, so the doc
    /// count moves only by those that were not there.
    pub fn add_encoded(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        if spike_fixed() {
            return self.add_encoded_fixed(tuples);
        }
        let (all, postings) = postings_of(tuples.tags(KeyKind::Text));
        self.tree.insert_batch(&postings);
        // A term already in the dictionary is left alone: re-adding it would rebuild its page.
        let new: Vec<ArcStr> = dictionary_entries(&postings)
            .filter(|entry| !self.has_key(entry))
            .collect();
        let variants: Vec<ArcStr> = self.variant_entries(&new).collect();
        let mut new: Vec<(ArcStr, u64)> = variants
            .into_iter()
            .chain(new)
            .map(|entry| (entry, 0))
            .collect();
        new.sort_unstable();
        self.tree.insert_batch(&new);
        let marker = ArcStr::from(ALL_DOCS);
        for doc in all {
            if self.tree.insert(marker.clone(), doc) {
                self.docs += 1;
            }
        }
    }

    /// Remove encoded tuples. A tuple the column does not hold changes nothing.
    pub fn remove_encoded(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        if spike_fixed() {
            return self.remove_encoded_fixed(tuples);
        }
        let (all, postings) = postings_of(tuples.tags(KeyKind::Text));
        self.tree.remove_batch(&postings);
        // A term no doc holds any more leaves the dictionary.
        let gone: Vec<ArcStr> = dictionary_entries(&postings)
            .filter(|entry| !self.has_key(&ArcStr::from(posting_key(&entry[DICT.len_utf8()..]))))
            .collect();
        let variants: Vec<ArcStr> = self.variant_entries(&gone).collect();
        let mut gone: Vec<(ArcStr, u64)> = variants
            .into_iter()
            .chain(gone)
            .map(|entry| (entry, 0))
            .collect();
        gone.sort_unstable();
        self.tree.remove_batch(&gone);
        let marker = ArcStr::from(ALL_DOCS);
        for doc in all {
            if self.tree.remove(marker.clone(), doc) {
                self.docs -= 1;
            }
        }
    }

    /// SPIKE P5: [`Self::add_encoded`] with the write-profile's fixes. The insert says which
    /// keys it brought to the tree, so the dictionary is asked only about a key that landed at
    /// the end of a page (it may go on in the next one); the [`ALL_DOCS`] tuples go in as one
    /// batch, which counts those that were not there.
    fn add_encoded_fixed(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        let (all, postings) = postings_of(tuples.tags(KeyKind::Text));
        let mut gained = Vec::new();
        self.tree
            .insert_batch_reporting(&postings, Some(&mut gained));
        let mut new: Vec<ArcStr> = gained
            .iter()
            .filter_map(|(key, settled)| {
                let entry = dictionary_entry(key)?;
                (*settled || !self.has_key(&entry)).then_some(entry)
            })
            .collect();
        new.sort_unstable();
        let variants: Vec<ArcStr> = self.variant_entries(&new).collect();
        let mut new: Vec<(ArcStr, u64)> = variants
            .into_iter()
            .chain(new)
            .map(|entry| (entry, 0))
            .collect();
        new.sort_unstable();
        self.tree.insert_batch(&new);
        let marker = ArcStr::from(ALL_DOCS);
        let all: Vec<(ArcStr, u64)> = all.into_iter().map(|doc| (marker.clone(), doc)).collect();
        self.docs += self.tree.insert_batch_reporting(&all, None) as u64;
    }

    /// SPIKE P5: [`Self::remove_encoded`] with the same fixes.
    fn remove_encoded_fixed(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        let (all, postings) = postings_of(tuples.tags(KeyKind::Text));
        let mut lost = Vec::new();
        self.tree
            .remove_batch_reporting(&postings, Some(&mut lost));
        let mut gone: Vec<ArcStr> = lost
            .iter()
            .filter_map(|(key, settled)| {
                let entry = dictionary_entry(key)?;
                (*settled || !self.has_key(key)).then_some(entry)
            })
            .collect();
        gone.sort_unstable();
        let variants: Vec<ArcStr> = self.variant_entries(&gone).collect();
        let mut gone: Vec<(ArcStr, u64)> = variants
            .into_iter()
            .chain(gone)
            .map(|entry| (entry, 0))
            .collect();
        gone.sort_unstable();
        self.tree.remove_batch(&gone);
        let marker = ArcStr::from(ALL_DOCS);
        let all: Vec<(ArcStr, u64)> = all.into_iter().map(|doc| (marker.clone(), doc)).collect();
        self.docs -= self.tree.remove_batch_reporting(&all, None) as u64;
    }

    /// SPIKE P5: the tree's shape, see [`StrTree::spike_shape`].
    #[must_use]
    pub fn spike_shape(&self) -> (usize, usize, Vec<(usize, usize)>) {
        self.tree.spike_shape()
    }

    /// The `\x06` variant entries of the exact terms among dictionary entries `entries`: one per
    /// stem and code the column indexes the term under.
    fn variant_entries<'a>(
        &'a self,
        entries: &'a [ArcStr],
    ) -> impl Iterator<Item = ArcStr> + 'a {
        entries
            .iter()
            .map(|entry| &entry[DICT.len_utf8()..])
            .filter(|word| !word.starts_with(['+', '<']))
            .flat_map(|word| {
                derived_keys(&self.config, word)
                    .map(move |key| ArcStr::from(variant_entry(&key, word)))
            })
    }

    /// The terms indexed under stem or code key `key` (`\x02stem`, `\x03code`): those its
    /// positions are the positions of.
    #[must_use]
    pub fn variants(
        &self,
        key: &str,
    ) -> Vec<String> {
        let lo = variant_entry(key, "");
        let mut cur = self.cursor_from(&ArcStr::from(lo.as_str()));
        let mut out = Vec::new();
        while cur.next().is_some() {
            let Some(word) = cur.current_key().strip_prefix(lo.as_bytes()) else {
                break;
            };
            out.push(String::from_utf8(word.to_vec()).expect("a key is UTF-8"));
        }
        out
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Whether some doc is stored under `key`.
    fn has_key(
        &self,
        key: &ArcStr,
    ) -> bool {
        let mut cur = self.cursor_from(key);
        cur.next().is_some() && cur.current_key() == key.as_bytes()
    }

    /// The docs stored under `key` exactly.
    #[must_use]
    pub fn rows_at(
        &self,
        key: &ArcStr,
    ) -> DocIter {
        // Spike: `DocIter::Strings` is fixed at the default fan-out, so another fan-out
        // materialises the stream. The harness does not go through here.
        let ranges = super::data_structures::cow_btree::StrRanges::new(
            &self.tree,
            vec![(
                std::ops::Bound::Included(key.clone()),
                std::ops::Bound::Included(key.clone()),
            )],
        );
        #[cfg(not(any(feature = "ft-fanout-64", feature = "ft-fanout-16")))]
        {
            DocIter::Strings(Box::new(ranges))
        }
        #[cfg(any(feature = "ft-fanout-64", feature = "ft-fanout-16"))]
        {
            DocIter::Set(
                ranges
                    .collect::<std::collections::HashSet<u64>>()
                    .into_iter(),
            )
        }
    }

    /// A cursor over the tuples from `lo` on, for the query evaluator: it stops when it likes.
    #[must_use]
    pub fn cursor_from(
        &self,
        lo: &ArcStr,
    ) -> StrRange<TEXT_FANOUT> {
        self.tree.range(
            &std::ops::Bound::Included(lo.clone()),
            std::ops::Bound::Unbounded,
        )
    }

    /// Heap bytes of the tree.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.tree.heap_bytes()
    }
}

/// SPIKE P7: where a term's positions go. 0: one tuple per position under `\x05term` (as
/// built). 1: one tuple per position under the term's own key, right after the document's
/// posting ([`INLINE_POSITION`]). 2: nowhere, so no phrase can be answered.
static SPIKE_POSITIONS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn spike_set_positions(mode: u8) {
    SPIKE_POSITIONS.store(mode, std::sync::atomic::Ordering::Relaxed);
}

#[must_use]
pub fn spike_positions() -> u8 {
    SPIKE_POSITIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SPIKE P17: under BM25 a posting's low byte (the document's maximum frequency, which only
/// tf-idf reads) carries the document's length in raw tokens, 255 standing for "255 or more:
/// look it up". tf-idf scores are wrong with this on.
static SPIKE_LENGTH_IN_POSTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn spike_set_length_in_posting(on: bool) {
    SPIKE_LENGTH_IN_POSTING.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_length_in_posting() -> bool {
    SPIKE_LENGTH_IN_POSTING.load(std::sync::atomic::Ordering::Relaxed)
}

/// SPIKE P18: how phrases are answered when no positions are stored. 0: not at all (P11);
/// 1 `verify`: as an AND of their words, each candidate checked against its text at the version
/// read; 2 `pairs`: through a key per adjacent word pair, indexed besides the words (exact for
/// two words, a superset for more); 3 `pairs-verify`: pairs, and phrases of three words or more
/// checked against the text.
static SPIKE_PHRASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn spike_set_phrase(mode: u8) {
    SPIKE_PHRASE.store(mode, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_phrase() -> u8 {
    SPIKE_PHRASE.load(std::sync::atomic::Ordering::Relaxed)
}

/// SPIKE P18: whether adjacent word pairs are indexed.
pub fn spike_phrase_pairs() -> bool {
    spike_phrase() >= 2
}

/// SPIKE P18: the key of the adjacent pair `first second`.
#[must_use]
pub fn pair_key(
    first: &str,
    second: &str,
) -> String {
    let mut key = String::with_capacity(first.len() + second.len() + 2);
    key.push(PAIR);
    key.push_str(first);
    key.push(' ');
    key.push_str(second);
    key
}

/// SPIKE P17: the code a posting carries for a document of `length` raw tokens.
#[must_use]
pub const fn length_code(length: u32) -> u32 {
    if length < 255 { length } else { 255 }
}

/// SPIKE P7, positions mode 1. Under an exact term's key a document has one header tuple,
/// `id << 16 | tf << 8 | mf` with `tf` capped at 127 so bit 15 is clear, then one tuple per
/// position, `id << 16 | 0x8000 | position` (position capped at 0x7fff). The header sorts
/// first, and the whole group is contiguous, so it lands in one leaf page.
pub const INLINE_POSITION: u64 = 0x8000;

/// SPIKE P7: calls of [`postings_of`] (one per add or remove batch), tuples and distinct keys
/// they staged.
pub static SPIKE_STAGED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The docs of the staged [`ALL_DOCS`] tuples, and the others as postings: `(term, posting)`,
/// sorted and distinct.
fn postings_of(tuples: &[(ArcStr, u64)]) -> (Vec<u64>, Vec<(ArcStr, u64)>) {
    let mode = spike_positions();
    let mut all = Vec::new();
    let mut postings = Vec::with_capacity(tuples.len());
    let term_of = |term: &[u8]| ArcStr::from(std::str::from_utf8(term).expect("a key is UTF-8"));
    for (key, id) in tuples {
        let bytes = key.as_bytes();
        if let Some(mf) = key.strip_prefix(ALL_DOCS) {
            let mf = mf
                .chars()
                .next()
                .expect("a staged all-docs key carries the norm") as u32;
            all.push(position(*id, mf));
        } else if bytes.first() == Some(&(POSITIONS as u8)) {
            let (term, positions) = decode_positions_key(bytes).expect("a staged positions key");
            match mode {
                0 => {
                    let term = term_of(term);
                    postings.extend(positions.map(|pos| (term.clone(), position(*id, pos))));
                }
                1 => {
                    let term = term_of(&term[1..]);
                    postings.extend(positions.map(|pos| {
                        (term.clone(), (*id << FREQ_BITS) | INLINE_POSITION | u64::from(pos.min(0x7fff)))
                    }));
                }
                _ => {}
            }
        } else {
            let (term, tf, mf) = decode_key(bytes).expect("a staged term key");
            let mut value = posting(*id, tf, mf);
            // An exact term (no namespace byte) holds its positions inline: keep bit 15 clear.
            if mode == 1 && term.first().is_some_and(|&b| b > 6) {
                let (_, tf, mf) = posting_parts(value);
                value = (*id << FREQ_BITS) | (u64::from(tf.min(127)) << 8) | u64::from(mf);
            }
            postings.push((term_of(term), value));
        }
    }
    all.sort_unstable();
    all.dedup();
    postings.sort_unstable();
    postings.dedup();
    let keys = postings
        .iter()
        .enumerate()
        .filter(|&(at, (key, _))| at == 0 || postings[at - 1].0 != *key)
        .count()
        + usize::from(!all.is_empty());
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    SPIKE_STAGED[0].fetch_add(1, relaxed);
    SPIKE_STAGED[1].fetch_add((postings.len() + all.len()) as u64, relaxed);
    SPIKE_STAGED[2].fetch_add(keys as u64, relaxed);
    (all, postings)
}

/// The dictionary entries (`\x04term`) of the exact terms of `postings`, which are sorted, so a
/// term's postings are adjacent; each term once.
fn dictionary_entries(postings: &[(ArcStr, u64)]) -> impl Iterator<Item = ArcStr> {
    let mut entries: Vec<ArcStr> = postings
        .iter()
        .enumerate()
        .filter(|&(i, (key, _))| i == 0 || postings[i - 1].0 != *key)
        .filter_map(|(_, (key, _))| {
            let word = dictionary_word(key)?;
            let mut entry = String::with_capacity(word.len() + 1);
            entry.push(DICT);
            entry.push_str(&word);
            Some(ArcStr::from(entry))
        })
        .collect();
    // Posting keys sort stems and codes first; their words (`+`, `<`) sort among the terms.
    entries.sort_unstable();
    entries.into_iter()
}

/// SPIKE P5: the dictionary entry (`\x04word`) of posting key `key`, if it has one.
fn dictionary_entry(key: &str) -> Option<ArcStr> {
    let word = dictionary_word(key)?;
    let mut entry = String::with_capacity(word.len() + 1);
    entry.push(DICT);
    entry.push_str(&word);
    Some(ArcStr::from(entry))
}

/// The dictionary word of posting key `key`, as RediSearch's term trie spells it.
///
/// A term is itself, a stem `+stem` and a phonetic code `<code` (a fuzzy query walks them all,
/// and counts the mark as a character); `None` for the other namespaces. No token holds `+` or
/// `<`, both separators, so the spellings cannot collide.
#[must_use]
pub fn dictionary_word(key: &str) -> Option<String> {
    let mut chars = key.chars();
    match chars.next()? {
        STEM => Some(format!("+{}", chars.as_str())),
        PHONETIC => Some(format!("<{}", chars.as_str())),
        c if u32::from(c) >= 0x20 => Some(key.to_owned()),
        _ => None,
    }
}

/// The stem and code posting keys (`\x02stem`, `\x03code`) `config`'s column indexes `word`
/// under besides itself.
fn derived_keys(
    config: &TextConfig,
    word: &str,
) -> impl Iterator<Item = String> {
    let stem = config
        .stem
        .then(|| config.analyzer.indexed_stem(word))
        .flatten()
        .map(|s| format!("{STEM}{s}"));
    let codes = if config.phonetic {
        config.analyzer.indexed_codes(word)
    } else {
        Vec::new()
    };
    stem.into_iter()
        .chain(codes.into_iter().map(|c| format!("{PHONETIC}{c}")))
}

/// The `\x06` entry saying `word` is indexed under stem or code key `key`.
fn variant_entry(
    key: &str,
    word: &str,
) -> String {
    let mut entry = String::with_capacity(key.len() + word.len() + 2);
    entry.push(VARIANTS);
    entry.push_str(key);
    entry.push(TERM_END);
    entry.push_str(word);
    entry
}

/// The posting key of dictionary word `word`: the inverse of [`dictionary_word`].
#[must_use]
pub fn posting_key(word: &str) -> String {
    match word.as_bytes().first() {
        Some(b'+') => format!("{STEM}{}", &word[1..]),
        Some(b'<') => format!("{PHONETIC}{}", &word[1..]),
        _ => word.to_owned(),
    }
}

/// Index `text` for `id` in `col`: a test's one-line add.
#[cfg(test)]
pub(crate) fn add_text(
    col: &mut TextIndex,
    text: &str,
    id: u64,
) {
    let mut t = EncodedTuples::default();
    col.push_encoded(&Value::String(ArcStr::from(text)), id, &mut t);
    col.add_encoded(&t);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column() -> TextIndex {
        let stop = [ArcStr::from("the"), ArcStr::from("of")];
        TextIndex::new(Arc::new(TextConfig::new(
            None,
            Some(&stop),
            None,
            None,
            false,
        )))
    }

    fn add(
        col: &mut TextIndex,
        text: &str,
        id: u64,
    ) {
        let mut t = EncodedTuples::default();
        col.push_encoded(&Value::String(ArcStr::from(text)), id, &mut t);
        col.add_encoded(&t);
    }

    fn remove(
        col: &mut TextIndex,
        text: &str,
        id: u64,
    ) {
        let mut t = EncodedTuples::default();
        col.push_encoded(&Value::String(ArcStr::from(text)), id, &mut t);
        col.remove_encoded(&t);
    }

    #[test]
    fn counts_docs_exactly() {
        let mut c = column();
        add(&mut c, "hello world", 1);
        add(&mut c, "hello hello", 2);
        add(&mut c, "hello world", 1); // already there
        assert_eq!(c.docs(), 2);
        remove(&mut c, "hello hello", 2);
        remove(&mut c, "hello hello", 2); // already gone
        assert_eq!(c.docs(), 1);
        add(&mut c, "the of", 3); // only stop words: no tuples at all
        assert_eq!(c.docs(), 1);
    }

    /// Every key of the column and its postings' entities, in order.
    fn keys(col: &TextIndex) -> Vec<(String, Vec<u64>)> {
        let mut cur = col.cursor_from(&ArcStr::from(""));
        let mut out: Vec<(String, Vec<u64>)> = Vec::new();
        while let Some(doc) = cur.next() {
            let key = String::from_utf8(cur.current_key().to_vec()).unwrap();
            if key.starts_with(DICT) {
                continue;
            }
            let id = posting_parts(doc).0;
            match out.last_mut() {
                Some((k, ids)) if *k == key => ids.push(id),
                _ => out.push((key, vec![id])),
            }
        }
        out
    }

    /// A term is one run of postings, whatever its frequencies, and goes when its last doc does.
    #[test]
    fn a_term_is_one_run() {
        let mut c = column();
        add(&mut c, "hello world", 1);
        add(&mut c, "hello hello", 2);
        let k = keys(&c);
        assert!(k.contains(&("hello".into(), vec![1, 2])));
        assert!(k.contains(&("world".into(), vec![1])));
        remove(&mut c, "hello world", 1);
        assert!(!keys(&c).iter().any(|(k, _)| k == "world"));
        remove(&mut c, "hello hello", 2);
        assert!(c.is_empty());
    }

    fn dictionary(col: &TextIndex) -> Vec<String> {
        let mut cur = col.cursor_from(&ArcStr::from("\u{4}"));
        let mut out = Vec::new();
        while cur.next().is_some() {
            let key = cur.current_key();
            if key.first() != Some(&4) {
                break;
            }
            out.push(String::from_utf8(key[1..].to_vec()).unwrap());
        }
        out
    }

    /// Stems and codes join the dictionary as `+stem` and `<code`, sorted among the terms (a
    /// term may start below `<`, with a digit), and leave it with their last posting.
    #[test]
    fn dictionary_spells_stems_and_codes() {
        let mut c = TextIndex::new(Arc::new(TextConfig::new(None, None, None, None, true)));
        add(&mut c, "9lives running 0x", 1);
        let words = dictionary(&c);
        assert!(words.contains(&"+run".to_owned()), "{words:?}");
        assert!(words.iter().any(|w| w.starts_with('<')), "{words:?}");
        assert!(words.windows(2).all(|w| w[0] < w[1]), "{words:?}");
        remove(&mut c, "9lives running 0x", 1);
        assert_eq!(dictionary(&c), Vec::<String>::new());
    }

    #[test]
    fn dictionary_follows_postings() {
        let mut c = column();
        add(&mut c, "hello world", 1);
        add(&mut c, "hello hello", 2);
        assert_eq!(dictionary(&c), ["hello", "world"]);
        remove(&mut c, "hello world", 1);
        assert_eq!(dictionary(&c), ["hello"]);
        remove(&mut c, "hello hello", 2);
        assert_eq!(dictionary(&c), Vec::<String>::new());
        assert!(c.is_empty());
    }

    /// A term's positions are one run, by entity and then position, from 1.
    #[test]
    fn positions_run_by_doc_then_position() {
        let mut c = column();
        add(&mut c, "b a the b", 2);
        add(&mut c, "a", 1);
        let mut cur = c.cursor_from(&ArcStr::from("\u{5}b"));
        let mut got = Vec::new();
        while let Some(p) = cur.next() {
            if cur.current_key() != b"\x05b" {
                break;
            }
            got.push(position_parts(p));
        }
        // `the` is a stop word of this column: it takes no position.
        assert_eq!(got, [(2, 1), (2, 3)]);
    }

    #[test]
    fn postings_keep_order_and_ratio() {
        assert_eq!(posting_parts(posting(7, 2, 3)), (7, 2, 3));
        assert!(posting(7, 255, 255) < posting(8, 1, 1));
        let (_, tf, mf) = posting_parts(posting(1, 300, 600));
        assert_eq!((tf, mf), (128, 255));
    }

    #[test]
    fn key_round_trip() {
        let key = format!("{STEM}word{TERM_END}{}{}", freq_char(2), freq_char(300));
        let (term, tf, mf) = decode_key(key.as_bytes()).unwrap();
        assert_eq!(term, b"\x02word");
        assert_eq!((tf, mf), (2, 300));
        assert!(decode_key(ALL_DOCS.as_bytes()).is_none());
    }
}
