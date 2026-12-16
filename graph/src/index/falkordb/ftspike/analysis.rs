//! SPIKE P26: the segment side's document from one pass over the text, with the buffers and the
//! stems kept from one text to the next.
//!
//! [`FastAnalysis::document`] gives the same [`Doc`] as tokenizing into a `Vec<String>`, stemming
//! every token and collecting positions in a `BTreeMap`, but:
//! - the tokenizer hands out slices of one buffer (`Analyzer::for_each_token`);
//! - [`WordCache`] keeps the term and the stem's term of the words seen lately, so that a word
//!   met again is neither stemmed nor allocated again;
//! - the occurrences are sorted in place by term and position in a buffer kept across texts, and
//!   each run of one term becomes a [`DocTerm`].

use std::cmp::Ordering;
use std::hash::BuildHasher;
use std::sync::Arc;

use arcstr::ArcStr;
use rustc_hash::FxBuildHasher;

use super::term_table::term_hash;
use super::{Doc, DocTerm, Term};
use crate::index::falkordb::text::STEM;
use crate::index::falkordb::text::analyzer::Analyzer;

/// Deliberate faults, for the checks to catch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fault {
    #[default]
    None,
    /// The last occurrence of each text's greatest term is lost.
    DropLastOccurrence,
    /// A cache slot is used for any word that falls on it.
    IgnoreWordInSlot,
}

/// The terms a word is indexed under: itself, and its stem's key where it has one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordTerms {
    pub word: Term,
    pub stem: Option<Term>,
    /// P29: the [`term_hash`] of each.
    pub word_hash: u32,
    pub stem_hash: u32,
}

impl WordTerms {
    fn of(
        analyzer: &Analyzer,
        word: &str,
    ) -> Self {
        let stem: Option<Term> = analyzer.indexed_stem(word).map(|stem| {
            let mut key = String::with_capacity(STEM.len_utf8() + stem.len());
            key.push(STEM);
            key.push_str(&stem);
            ArcStr::from(key)
        });
        Self {
            word: ArcStr::from(word),
            word_hash: term_hash(word),
            stem_hash: stem.as_deref().map_or(0, term_hash),
            stem,
        }
    }
}

/// The terms of the words seen lately, one word per slot: a word replaces the one in its slot.
///
/// A slot holds the word itself and is used only for that word, so two words of one slot, or
/// even of one hash, never get each other's stem. The stems are those of one analyzer: a cache
/// belongs to one index.
#[derive(Default)]
pub struct WordCache {
    /// None at all: every word is analysed.
    slots: Box<[Option<WordTerms>]>,
    pub hits: u64,
    pub misses: u64,
    fault: Fault,
}

impl WordCache {
    pub const SLOTS: usize = 16_384;
    /// A longer word is not kept: a text can be one word of megabytes.
    const LONGEST_KEPT: usize = 64;

    #[must_use]
    pub fn with_slots(slots: usize) -> Self {
        Self { slots: vec![None; slots].into_boxed_slice(), ..Self::default() }
    }

    fn terms(
        &mut self,
        analyzer: &Analyzer,
        word: &str,
    ) -> WordTerms {
        self.terms_hashed(analyzer, word, FxBuildHasher.hash_one(word))
    }

    /// [`Self::terms`] of `word`, whose hash is `hash`.
    pub fn terms_hashed(
        &mut self,
        analyzer: &Analyzer,
        word: &str,
        hash: u64,
    ) -> WordTerms {
        if self.slots.is_empty() || word.len() > Self::LONGEST_KEPT {
            self.misses += 1;
            return WordTerms::of(analyzer, word);
        }
        let slot = &mut self.slots[(hash % self.slots.len() as u64) as usize];
        if let Some(terms) = slot
            && (terms.word == word || self.fault == Fault::IgnoreWordInSlot)
        {
            self.hits += 1;
            return terms.clone();
        }
        self.misses += 1;
        slot.insert(WordTerms::of(analyzer, word)).clone()
    }
}

/// One occurrence of a term in the text.
struct Occurrence {
    /// The term's first eight bytes, big endian: in byte order, it settles most comparisons.
    prefix: u64,
    term: Term,
    /// From 1.
    position: u32,
    hash: u32,
}

impl Occurrence {
    fn new(
        term: Term,
        hash: u32,
        position: u32,
    ) -> Self {
        let mut first = [0u8; 8];
        let length = term.len().min(8);
        first[..length].copy_from_slice(&term.as_bytes()[..length]);
        Self { prefix: u64::from_be_bytes(first), term, position, hash }
    }

    fn compare_term(
        &self,
        other: &Self,
    ) -> Ordering {
        self.prefix.cmp(&other.prefix).then_with(|| {
            if ArcStr::ptr_eq(&self.term, &other.term) {
                Ordering::Equal
            } else {
                self.term.as_bytes().cmp(other.term.as_bytes())
            }
        })
    }
}

/// The analysis of one writer, with what it keeps between texts.
#[derive(Default)]
pub struct FastAnalysis {
    pub words: WordCache,
    token: String,
    occurrences: Vec<Occurrence>,
    /// Where each term's run of occurrences ends.
    ends: Vec<usize>,
    fault: Fault,
}

impl FastAnalysis {
    /// The buffers of a longer text than this are not kept for the ones after it.
    const OCCURRENCES_KEPT: usize = 1 << 16;
    const TOKEN_BYTES_KEPT: usize = 1 << 16;

    #[must_use]
    pub fn new(
        cache_slots: usize,
        fault: Fault,
    ) -> Self {
        let mut words = WordCache::with_slots(cache_slots);
        words.fault = fault;
        Self { words, fault, ..Self::default() }
    }

    /// The document of `text`, or `None` when it has no token.
    pub fn document(
        &mut self,
        analyzer: &Analyzer,
        text: &str,
    ) -> Option<Arc<Doc>> {
        let Self { words, token, occurrences, ends, fault } = self;
        let mut tokens = 0u32;
        analyzer.for_each_token(text, token, |word| {
            tokens += 1;
            let terms = words.terms(analyzer, word);
            occurrences.push(Occurrence::new(terms.word, terms.word_hash, tokens));
            if let Some(stem) = terms.stem {
                occurrences.push(Occurrence::new(stem, terms.stem_hash, tokens));
            }
        });
        if tokens == 0 {
            return None;
        }
        occurrences.sort_unstable_by(|a, b| a.compare_term(b).then(a.position.cmp(&b.position)));
        if *fault == Fault::DropLastOccurrence {
            occurrences.pop();
        }
        ends.clear();
        for at in 1..occurrences.len() {
            if occurrences[at - 1].compare_term(&occurrences[at]).is_ne() {
                ends.push(at);
            }
        }
        ends.push(occurrences.len());
        let mut document = Doc { terms: Vec::with_capacity(ends.len()), max_freq: 0, tokens };
        let mut start = 0;
        for &end in ends.iter() {
            let run = &occurrences[start..end];
            start = end;
            let Some(first) = run.first() else { continue };
            let frequency = run.len() as u32;
            document.max_freq = document.max_freq.max(frequency);
            document.terms.push(DocTerm {
                term: first.term.clone(),
                freq: frequency,
                hash: first.hash,
                positions: run.iter().map(|occurrence| occurrence.position).collect(),
            });
        }
        occurrences.clear();
        occurrences.shrink_to(Self::OCCURRENCES_KEPT);
        ends.shrink_to(Self::OCCURRENCES_KEPT);
        token.clear();
        token.shrink_to(Self::TOKEN_BYTES_KEPT);
        Some(Arc::new(document))
    }
}
