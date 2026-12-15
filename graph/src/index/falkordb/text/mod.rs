//! The text kind: the native fulltext index, the replacement for RediSearch's TEXT fields.
//!
//! # An inverted index
//!
//! A text column is an inverted index of one attribute ([`TextIndex`]):
//!
//! - the **terms** ([`terms`]): each term's posting list ([`postings`]), the docs holding it with
//!   how often and where, found by hash;
//! - the **dictionary** ([`dictionary_entry`]): the terms in order, for the queries that walk them, prefix and fuzzy;
//! - the **docs** ([`docs`]): which text each entity has, under which number, and how long it is.
//!
//! Besides its tokens a text is indexed under their stems ([`STEM`]) and, on a phonetic field,
//! their codes ([`PHONETIC`]), as RediSearch indexes them. Only a token has positions: that is all
//! a phrase reads. Frequencies are kept as they are counted; a field's weight multiplies them at
//! query time, which is when RediSearch's BM25 needs them ([`query`]).
//!
//! # Versions
//!
//! A text column forks, publishes, builds online and rolls back with the rest of the index. The docs,
//! the dictionary and the table of terms are copy-on-write down to small nodes. The posting lists
//! are shared between versions and written in place ([`terms`]): a doc's number is its own in every
//! version ([`Numbers`]), and each version's docs say which of a list's postings are its.
//!
//! A version that is given up leaves its postings behind. The next write sees from the numbers how
//! many docs there were, and it and those after it clean for them as for dead docs.
//!
//! Writers stage a whole text as one key ([`TextIndex::for_each_stored_key`]), sharing the
//! attribute's string, and the column analyzes it as it applies it. A text an entity no longer has
//! is never analyzed: its doc dies, and its postings are cleaned away later.
//!
//! # Cleaning
//!
//! Each write that kills a doc also cleans a share of the index ([`TextIndex::clean_after`]): as
//! much of it as the doc was of all the text, twice over. So by the time docs amounting to half of
//! the live text have died, every list has been through, and dead postings stay a bounded part of
//! the index, with no background pass and no write that pays for many. RediSearch leaves this to
//! its garbage collector, and like it a term's document count includes the dead not yet cleaned.

pub mod analyzer;
pub mod docs;
pub mod paged;
pub mod postings;
pub mod query;
pub mod redisearch_syntax;
pub mod terms;

use std::cell::RefCell;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use arcstr::ArcStr;
use parking_lot::Mutex;
use rust_stemmers::Algorithm;
use xxhash_rust::xxh3::xxh3_64;

use super::data_structures::cow_btree::StrTree;
use super::encode::{ColumnKey, KeyKind};
use super::tuples::EncodedTuples;
use crate::runtime::value::Value;
use analyzer::Analyzer;
use docs::{Doc, Docs};
use postings::{FREQ_MAX, Posting, PostingList, Snapshot};
use terms::{Cursor, Term, Terms, hash_of};

/// Most fulltext fields one label or type may have, as RediSearch's limit was.
pub const MAX_TEXT_FIELDS: usize = 128;

/// The namespace of stems.
pub const STEM: char = '\u{2}';
/// The namespace of phonetic codes.
pub const PHONETIC: char = '\u{3}';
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

/// RediSearch's `STEM_TOKEN_FACTOR`: a stem occurrence weighs this much of a token's.
const STEM_TOKEN_FACTOR: f64 = 0.2;

/// What one occurrence in a field of `weight` counts for (`forward_index.c`:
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

impl TextConfig {
    /// What each occurrence of term `key` (with its namespace) counts for.
    #[must_use]
    pub fn weight_of(
        &self,
        key: &str,
    ) -> u32 {
        if key.starts_with(STEM) {
            occurrence_weight(self.weight * STEM_TOKEN_FACTOR)
        } else {
            occurrence_weight(self.weight)
        }
    }
}

/// The last doc number taken, by any version of a column. Who takes a number holds the lock until the
/// doc is in all of its terms' lists, so every list gets its docs in order.
type Numbers = Arc<Mutex<u64>>;

/// One text column: the inverted index of one attribute of one label or type.
#[derive(Clone)]
pub struct TextIndex {
    terms: Terms,
    /// Each term's [`dictionary_entry`].
    dictionary: StrTree,
    /// The same with each word [`reversed`]: the terms in order of how they end.
    endings: StrTree,
    docs: Docs,
    numbers: Numbers,
    /// Text of docs other versions wrote, by length, that is still to be cleaned for.
    foreign: u64,
    /// Where cleaning goes on from.
    cleaned: Cursor,
    config: Arc<TextConfig>,
}

impl TextIndex {
    #[must_use]
    pub fn new(config: Arc<TextConfig>) -> Self {
        Self {
            terms: Terms::default(),
            dictionary: StrTree::default(),
            endings: StrTree::default(),
            docs: Docs::default(),
            numbers: Numbers::default(),
            foreign: 0,
            cleaned: Cursor::default(),
            config,
        }
    }

    #[must_use]
    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// The docs of the entities this column holds a text for.
    #[must_use]
    pub const fn docs(&self) -> &Docs {
        &self.docs
    }

    /// The docs under term `key` (with its namespace), dead ones among them.
    #[must_use]
    pub fn postings(
        &self,
        key: &str,
    ) -> Option<Snapshot> {
        let list = self.terms.get(key)?.list();
        Some(Snapshot::new(list, self.docs.last())).filter(|list| !list.is_empty())
    }

    /// Read the list of term `key` and its [`Snapshot::len`], if there is one. `read` is called with
    /// the list locked ([`Term::read`]), and must not look at another.
    pub fn read_postings<T>(
        &self,
        key: &str,
        read: impl FnOnce(&PostingList, usize) -> T,
    ) -> Option<T> {
        Some(self.terms.get(key)?.read(self.docs.last(), read))
    }

    /// [`Self::read_postings`] for each of `keys` there is a list of, in order. Faster than one at a
    /// time ([`Terms::get_all`]).
    pub fn read_each<'k>(
        &self,
        keys: &'k [String],
        mut read: impl FnMut(&'k str, &PostingList, usize),
    ) {
        let hashed: Vec<(u64, &str)> = keys.iter().map(|k| (hash_of(k), k.as_str())).collect();
        for (key, term) in keys.iter().zip(self.terms.get_all(&hashed)) {
            if let Some(term) = term {
                term.read(self.docs.last(), |list, len| read(key, list, len));
            }
        }
    }

    /// [`Snapshot::len`] of [`Self::postings`], 0 for none.
    #[must_use]
    pub fn postings_len(
        &self,
        key: &str,
    ) -> usize {
        self.terms
            .get(key)
            .map_or(0, |term| term.len_until(self.docs.last()))
    }

    /// The [`dictionary_entry`] of each term, in order. A term all of whose docs are dead may still
    /// be there.
    #[must_use]
    pub const fn dictionary(&self) -> &StrTree {
        &self.dictionary
    }

    /// [`Self::dictionary`] with each word [`reversed`].
    #[must_use]
    pub const fn endings(&self) -> &StrTree {
        &self.endings
    }

    /// Call `emit` with the key `value` is staged under: the text itself, of [`KeyKind::Text`], if
    /// it is a string.
    pub fn for_each_stored_key(
        &self,
        value: &Value,
        mut emit: impl FnMut(KeyKind, ColumnKey),
    ) {
        if let Value::String(text) = value {
            emit(KeyKind::Text, ColumnKey::Tag(text.clone()));
        }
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

    /// Add staged texts. An entity has one text, so one it had before goes.
    pub fn add_encoded(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        let mut texts: Vec<&(ArcStr, u64)> = tuples.tags(KeyKind::Text).iter().collect();
        // Entities in order get docs in order: their lists are then as dense as they can be.
        texts.sort_by_key(|(_, entity)| *entity);
        FORWARD.with_borrow_mut(|forward| {
            forward.new_words.clear();
            for (text, entity) in texts {
                self.add(text, *entity, forward);
            }
            self.add_words(&mut forward.new_words);
        });
    }

    /// Remove staged texts. A text its entity does not have in this column changes nothing.
    pub fn remove_encoded(
        &mut self,
        tuples: &EncodedTuples,
    ) {
        for (text, entity) in tuples.tags(KeyKind::Text) {
            if self
                .docs
                .of(*entity)
                .is_some_and(|(_, doc)| doc.text == text_hash(text))
            {
                self.kill(*entity);
            }
        }
    }

    fn add(
        &mut self,
        text: &str,
        entity: u64,
        forward: &mut Forward,
    ) {
        let hash = text_hash(text);
        if let Some((_, doc)) = self.docs.of(entity) {
            if doc.text == hash {
                return;
            }
            // Cleaning may take out any term.
            self.add_words(&mut forward.new_words);
            self.kill(entity);
        }
        let config = &*self.config;
        forward.read(config, text);
        if forward.tokens.is_empty() {
            return;
        }
        let len = u32::try_from(forward.tokens.len()).unwrap_or(u32::MAX);
        let len = len.saturating_mul(occurrence_weight(config.weight));
        let Forward {
            text: lower,
            tokens,
            derived,
            positions,
            new_words,
            ..
        } = forward;
        // Each term once, with its frequency and where its positions are.
        let mut keys: Vec<(u64, &str)> = Vec::with_capacity(tokens.len() + derived.len());
        let mut found: Vec<(u32, Range<usize>)> = Vec::with_capacity(keys.capacity());
        let word = |t: &Token| &lower[t.start as usize..][..t.len as usize];
        positions.clear();
        for run in tokens.chunk_by(|a, b| a.hash == b.hash && word(a) == word(b)) {
            let run = &run[..run.len().min(FREQ_MAX as usize)];
            let from = positions.len();
            positions.extend(run.iter().map(|t| t.position));
            keys.push((run[0].hash, word(&run[0])));
            found.push((run.len() as u32, from..positions.len()));
        }
        for run in derived.chunk_by(|a, b| a == b) {
            let freq = u32::try_from(run.len()).map_or(FREQ_MAX, |n| n.min(FREQ_MAX));
            keys.push((run[0].0, &run[0].1));
            found.push((freq, 0..0));
        }
        let posting = |i: usize| Posting {
            freq: found[i].0,
            positions: &positions[found[i].1.clone()],
        };

        let numbers = Arc::clone(&self.numbers);
        let mut last = numbers.lock();
        let others = *last - self.docs.last();
        *last += 1;
        let id = *last;
        let doc = Doc {
            entity,
            len,
            text: hash,
        };
        self.docs.add(id, doc);
        let mut new = Vec::new();
        for (i, term) in self.terms.get_all(&keys).into_iter().enumerate() {
            match term {
                Some(term) => term.push(id, posting(i)),
                None => new.push(i),
            }
        }
        for i in new {
            let (hash, key) = keys[i];
            self.terms.insert(hash, Term::new(key, id, posting(i)));
            new_words.push(dictionary_entry(key));
        }
        drop(last);
        self.clean_for_others(others, len, new_words);
    }

    /// Note that other versions took `docs` numbers since this one's last, and clean for what they
    /// wrote, not for all of it at once but in proportion to this write's `len`.
    fn clean_for_others(
        &mut self,
        docs: u64,
        len: u32,
        new_words: &mut Vec<(ArcStr, u64)>,
    ) {
        // What it repays, of the length it writes.
        const SHARE: u32 = 4;
        if docs > 0 {
            let average = self.docs.total_len() / self.docs.live();
            self.foreign += docs.saturating_mul(average.max(1));
        }
        if self.foreign > 0 {
            let now = len
                .saturating_mul(SHARE)
                .min(u32::try_from(self.foreign).unwrap_or(u32::MAX));
            self.foreign -= u64::from(now);
            self.add_words(new_words);
            self.clean_after(now, self.docs.total_len());
        }
    }

    /// Put `words`, which it leaves empty, in the dictionary both ways round. A batch of many texts
    /// has a page's words together, and copies and writes the page once for all of them.
    fn add_words(
        &mut self,
        words: &mut Vec<(ArcStr, u64)>,
    ) {
        words.sort_unstable();
        self.dictionary.insert_batch(words);
        for (word, _) in &mut *words {
            *word = reversed(word);
        }
        words.sort_unstable();
        self.endings.insert_batch(words);
        words.clear();
    }

    /// Let `entity`'s doc die.
    fn kill(
        &mut self,
        entity: u64,
    ) {
        let total = self.docs.total_len();
        let Some(doc) = self.docs.remove(entity) else {
            return;
        };
        if self.docs.live() == 0 {
            // Nothing is left to find.
            self.terms = Terms::default();
            self.dictionary = StrTree::default();
            self.endings = StrTree::default();
            self.cleaned = Cursor::default();
            self.foreign = 0;
        } else {
            self.clean_after(doc.len, total);
        }
    }

    /// Clean the share of the index that a dead doc of length `len` was of the text, `total`
    /// long, twice over.
    fn clean_after(
        &mut self,
        len: u32,
        total: u64,
    ) {
        // A step cleans one leaf. A full leaf holds twice this many, but a part of them are the
        // only leaf of their term, counted with the terms, and stems are not in the length.
        const LEN_OF_LEAF: u64 = 64;
        let leaves = self.terms.len() as u64 + total / LEN_OF_LEAF;
        let steps = 1 + u128::from(2 * leaves) * u128::from(len) / u128::from(total.max(1));
        let Self {
            terms,
            dictionary,
            endings,
            docs,
            cleaned,
            ..
        } = self;
        for _ in 0..steps {
            if let Some(gone) = terms.clean(cleaned, &|id| docs.get(id).len != 0) {
                let (word, kind) = dictionary_entry(&gone);
                let held = endings.remove(reversed(&word), kind);
                debug_assert!(held, "every term is among the endings");
                let held = dictionary.remove(word, kind);
                debug_assert!(held, "every term is in the dictionary");
            }
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.docs.live() == 0
    }

    /// Heap bytes of the index.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.terms.heap_bytes()
            + self.dictionary.heap_bytes()
            + self.endings.heap_bytes()
            + self.docs.heap_bytes()
    }
}

/// What tells an entity's text from another it had.
fn text_hash(text: &str) -> u32 {
    (xxh3_64(text.as_bytes()) >> 32) as u32
}

thread_local! {
    /// The writing thread's: a write's texts are analyzed one after another.
    static FORWARD: RefCell<Forward> = RefCell::default();
}

/// One text taken apart: its tokens by term. Its buffers are reused from text to text.
#[derive(Default)]
struct Forward {
    /// The tokens, one after another.
    text: String,
    /// Sorted by term, then position.
    tokens: Vec<Token>,
    /// The stems and codes with their hashes, sorted: one for each token that has one.
    derived: Vec<(u64, ArcStr)>,
    /// The positions of the tokens, term by term.
    positions: Vec<u32>,
    /// The dictionary entries of the terms these texts are the first to hold.
    new_words: Vec<(ArcStr, u64)>,
    stems: Stems,
}

#[derive(Clone, Copy)]
struct Token {
    hash: u64,
    start: u32,
    len: u32,
    /// From 1, a stop word taking none, as RediSearch numbers them.
    position: u32,
}

impl Forward {
    /// Take `text` apart as `config` has it.
    fn read(
        &mut self,
        config: &TextConfig,
        text: &str,
    ) {
        // A long text's buffers are not kept for the short ones after it.
        const KEEP: usize = 1 << 20;
        if self.text.capacity() > KEEP {
            *self = Self::default();
        }
        let Self {
            text: lower,
            tokens,
            derived,
            stems,
            ..
        } = self;
        lower.clear();
        tokens.clear();
        derived.clear();
        config.analyzer.for_each_token(text, |token| {
            // A string is at most 512 MB in Redis, so this always fits.
            let (Ok(start), Ok(len)) = (u32::try_from(lower.len()), u32::try_from(token.len()))
            else {
                return;
            };
            lower.push_str(token);
            tokens.push(Token {
                hash: hash_of(token),
                start,
                len,
                position: tokens.len() as u32 + 1,
            });
            if config.stem
                && token.len() >= analyzer::MIN_STEM_LENGTH
                && let Some(stem) = stems.of(&config.analyzer, token, tokens[tokens.len() - 1].hash)
            {
                derived.push(stem);
            }
            if config.phonetic {
                for code in config.analyzer.indexed_codes(token) {
                    let key = ArcStr::from(format!("{PHONETIC}{code}"));
                    derived.push((hash_of(&key), key));
                }
            }
        });
        let word = |t: &Token| &lower[t.start as usize..][..t.len as usize];
        tokens.sort_unstable_by(|a, b| {
            a.hash
                .cmp(&b.hash)
                .then_with(|| word(a).cmp(word(b)))
                .then(a.position.cmp(&b.position))
        });
        derived.sort_unstable();
    }
}

/// The stems of words seen lately: stemming a word costs more than writing its posting, and a text
/// is mostly words like those before it.
#[derive(Default)]
struct Stems {
    /// By word's hash: the language, the hash whole, and the stem's key with its hash, `None` where
    /// the stem is the word.
    slots: Vec<Option<(Algorithm, u64, Option<(u64, ArcStr)>)>>,
}

impl Stems {
    const SLOTS: usize = 16_384;

    /// The hash and key of the stem `word`, of hash `hash`, is indexed under, if it is.
    fn of(
        &mut self,
        analyzer: &Analyzer,
        word: &str,
        hash: u64,
    ) -> Option<(u64, ArcStr)> {
        let language = analyzer.language()?;
        self.slots.resize(Self::SLOTS, None);
        let slot = &mut self.slots[hash as usize % Self::SLOTS];
        if let Some((l, h, stem)) = slot
            && *l == language
            && *h == hash
        {
            return stem.clone();
        }
        let stem = analyzer.indexed_stem(word).map(|stem| {
            let key = ArcStr::from(format!("{STEM}{stem}"));
            (hash_of(&key), key)
        });
        *slot = Some((language, hash, stem.clone()));
        stem
    }
}

/// The word term `key` has in the dictionary, spelled as RediSearch's term trie spells it, and
/// which kind of term it is, for [`key_of`].
///
/// A token is itself, a stem `+stem` and a phonetic code `<code`: a fuzzy query walks them all, and
/// counts the mark as a character. A token can be spelled like a stem (`\\+run`), so the kind is
/// kept too.
#[must_use]
pub fn dictionary_entry(key: &str) -> (ArcStr, u64) {
    match key.chars().next() {
        Some(STEM) => (ArcStr::from(format!("+{}", &key[1..])), 1),
        Some(PHONETIC) => (ArcStr::from(format!("<{}", &key[1..])), 2),
        _ => (ArcStr::from(key), 0),
    }
}

/// `word` from its last character to its first.
#[must_use]
pub fn reversed(word: &str) -> ArcStr {
    ArcStr::from(word.chars().rev().collect::<String>())
}

/// The term of dictionary entry `(word, kind)`: the inverse of [`dictionary_entry`].
#[must_use]
pub fn key_of(
    word: &str,
    kind: u64,
) -> String {
    match kind {
        0 => word.to_owned(),
        1 => format!("{STEM}{}", &word[1..]),
        _ => format!("{PHONETIC}{}", &word[1..]),
    }
}

/// Stage `text` for `id` as a writer does.
#[cfg(test)]
pub(crate) fn staged(
    text: &str,
    id: u64,
) -> EncodedTuples {
    let mut t = EncodedTuples::default();
    t.push(KeyKind::Text, ColumnKey::Tag(ArcStr::from(text)), id);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(phonetic: bool) -> TextIndex {
        let stop = [ArcStr::from("the"), ArcStr::from("of")];
        TextIndex::new(Arc::new(TextConfig::new(
            None,
            Some(&stop),
            None,
            None,
            phonetic,
        )))
    }

    fn dictionary(col: &TextIndex) -> Vec<String> {
        let mut cur = col
            .dictionary()
            .range(&std::ops::Bound::Unbounded, std::ops::Bound::Unbounded);
        let mut out = Vec::new();
        while cur.next().is_some() {
            out.push(String::from_utf8(cur.current_key().to_vec()).unwrap());
        }
        out
    }

    /// `(entity, frequency, positions)` of the live docs under `key`.
    fn docs_under(
        col: &TextIndex,
        key: &str,
    ) -> Vec<(u64, u32, Vec<u32>)> {
        let mut out = Vec::new();
        if let Some(list) = col.postings(key) {
            list.for_each_leaf(|leaf| {
                for i in 0..leaf.len() {
                    let doc = col.docs().get(leaf.id(i));
                    if doc.len != 0 {
                        let mut positions = Vec::new();
                        leaf.positions(i, &mut positions);
                        out.push((doc.entity, leaf.freq(i), positions));
                    }
                }
            });
        }
        out
    }

    #[test]
    fn keeps_one_text_an_entity() {
        let mut c = column(false);
        c.add_encoded(&staged("hello world", 1));
        c.add_encoded(&staged("hello hello", 2));
        c.add_encoded(&staged("hello world", 1)); // already there
        assert_eq!((c.docs().live(), c.docs().total_len()), (2, 4));
        // A new text takes the old one's place, whether or not its removal was staged first.
        c.add_encoded(&staged("red green blue", 1));
        assert_eq!((c.docs().live(), c.docs().total_len()), (2, 5));
        c.remove_encoded(&staged("hello world", 1)); // not its text any more
        assert_eq!(docs_under(&c, "green"), [(1, 1, vec![2])]);
        c.remove_encoded(&staged("red green blue", 1));
        c.remove_encoded(&staged("red green blue", 1)); // already gone
        assert_eq!(c.docs().live(), 1);
        c.add_encoded(&staged("the of", 3)); // only stop words: nothing to find it by
        assert_eq!(c.docs().live(), 1);
        c.remove_encoded(&staged("hello hello", 2));
        assert!(c.is_empty());
        assert_eq!(dictionary(&c), Vec::<String>::new());
        assert!(c.terms.is_empty());
    }

    /// Positions count from 1, and a stop word takes none.
    #[test]
    fn terms_keep_frequency_and_positions() {
        let mut c = column(false);
        c.add_encoded(&staged("B a the b running runs", 2));
        assert_eq!(docs_under(&c, "b"), [(2, 2, vec![1, 3])]);
        assert_eq!(docs_under(&c, "\u{2}run"), [(2, 2, vec![])]);
        assert_eq!(docs_under(&c, "\u{2}running"), []);
        assert_eq!(c.docs().total_len(), 5, "a stem adds nothing to the length");
    }

    /// Stems and codes join the dictionary as `+stem` and `<code`, sorted among the terms, and a
    /// token spelled like one is kept apart from it.
    #[test]
    fn dictionary_spells_stems_and_codes() {
        let mut c = column(true);
        c.add_encoded(&staged("9lives running 0x \\+run", 1));
        c.add_encoded(&staged("other", 2));
        let words = dictionary(&c);
        assert_eq!(words.iter().filter(|w| *w == "+run").count(), 2);
        assert!(words.iter().any(|w| w.starts_with('<')), "{words:?}");
        assert!(words.is_sorted(), "{words:?}");
        for key in ["\u{2}run", "\u{3}RN", "+run", "run"] {
            let (word, kind) = dictionary_entry(key);
            assert_eq!(key_of(&word, kind), key);
        }
    }

    /// However often texts are rewritten, what is dead stays a part of what is alive, and terms
    /// nothing holds any more go.
    #[test]
    fn rewriting_does_not_grow_the_index() {
        for entities in [1, 10, 2_000] {
            let mut c = column(false);
            let write = |c: &mut TextIndex, entity: u64, round: u64| {
                let text: String = (0..20)
                    .map(|i| match i % 4 {
                        0 => "common ".to_owned(),
                        1 => format!("w{} ", (entity * 31 + i + round * 7) % 500),
                        _ => format!("r{round}e{entity}i{i} "),
                    })
                    .collect();
                c.add_encoded(&staged(&text, entity));
            };
            for entity in 0..entities {
                write(&mut c, entity, 0);
            }
            let (terms, bytes) = (c.terms.len(), c.memory_usage());
            for round in 1..=(20_000 / entities).min(200) {
                for entity in 0..entities {
                    write(&mut c, entity, round);
                }
            }
            assert_eq!(c.docs().live(), entities);
            assert!(
                c.terms.len() <= terms * 2 + 20 && c.memory_usage() <= bytes * 2 + 8_192,
                "{entities}: {terms} terms in {bytes} bytes became {} in {}",
                c.terms.len(),
                c.memory_usage()
            );
            assert_eq!(dictionary(&c).len(), c.terms.len());
            let common = c.postings("common").unwrap().len() as u64;
            assert!(common <= entities * 2 + 20, "{entities}: {common}");
        }
    }

    /// What `col` holds of each of `words`: the docs, and how many the list counts.
    type View = Vec<(Vec<(u64, u32, Vec<u32>)>, usize)>;

    fn view(
        col: &TextIndex,
        words: &[String],
    ) -> View {
        words
            .iter()
            .map(|w| (docs_under(col, w), col.postings_len(w)))
            .collect()
    }

    /// Versions share their lists, yet each keeps finding and counting what it did, whatever is
    /// written after it, whether that is published or given up. Two versions forked from one can
    /// both be written.
    #[test]
    fn versions_that_share_lists_keep_apart() {
        let words: Vec<String> = (0..40).map(|w| format!("w{w}")).collect();
        let mut x = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 8) % n
        };
        let mut published = column(false);
        let mut texts: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
        let mut held = Vec::new();
        for round in 0..3_000 {
            let (mut fork, mut fork_texts) = (published.clone(), texts.clone());
            let mut other = (round % 7 == 0).then(|| published.clone());
            for _ in 0..=random(4) {
                let entity = random(400);
                let text: Vec<String> = (0..=random(6))
                    .map(|_| format!("w{}", random(40).min(random(40))))
                    .collect();
                let text = text.join(" ");
                if random(5) == 0 {
                    if let Some(old) = fork_texts.remove(&entity) {
                        fork.remove_encoded(&staged(&old, entity));
                    }
                } else {
                    fork.add_encoded(&staged(&text, entity));
                    if let Some(other) = &mut other {
                        other.add_encoded(&staged(&text, entity + 1));
                    }
                    fork_texts.insert(entity, text);
                }
            }
            if random(3) > 0 {
                (published, texts) = (fork, fork_texts);
            }
            if round % 150 == 0 {
                held.push((published.clone(), view(&published, &words)));
                held.extend(other.map(|other| {
                    let then = view(&other, &words);
                    (other, then)
                }));
            }
            if round % 50 == 0 {
                for (w, (docs, len)) in words.iter().zip(view(&published, &words)) {
                    let mut found: Vec<(u64, u32)> = docs.iter().map(|d| (d.0, d.1)).collect();
                    found.sort_unstable();
                    let expected: Vec<(u64, u32)> = texts
                        .iter()
                        .map(|(&e, t)| (e, t.split(' ').filter(|t| t == w).count() as u32))
                        .filter(|&(_, n)| n > 0)
                        .collect();
                    assert_eq!(found, expected, "{w} in round {round}");
                    assert!(len >= found.len());
                }
            }
        }
        for (version, then) in &held {
            assert_eq!(&view(version, &words), then);
        }
        // Cleaning keeps up with what was given up, too.
        let (kept, live): (usize, usize) = view(&published, &words)
            .iter()
            .fold((0, 0), |(kept, live), (docs, len)| {
                (kept + len, live + docs.len())
            });
        assert!(kept <= live * 3 + 400, "{kept} postings for {live} alive");
    }

    /// A reader of a version sees that version, while the next ones are written into the same lists.
    #[test]
    fn reads_beside_a_writer() {
        let mut column = column(false);
        for entity in 0..500 {
            column.add_encoded(&staged(&format!("all w{}", entity % 7), entity));
        }
        let words = ["all", "w3"].map(str::to_owned);
        let (reader, then) = (column.clone(), view(&column, &words));
        std::thread::scope(|s| {
            let readers: Vec<_> = (0..3)
                .map(|_| s.spawn(|| (0..300).all(|_| view(&reader, &words) == then)))
                .collect();
            for entity in 500..6_000 {
                let next = column.clone();
                column.add_encoded(&staged(&format!("all w{}", entity % 7), entity));
                drop(next);
            }
            assert!(readers.into_iter().all(|r| r.join().unwrap()));
        });
        assert_eq!(docs_under(&column, "all").len(), 6_000);
    }
}
