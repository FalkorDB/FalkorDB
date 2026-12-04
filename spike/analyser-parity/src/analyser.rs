//! Part 3: from (text, language, stem on/off, phonetic on/off) to the terms RediSearch
//! 8.6 indexes for one full-text field value, with their positions.
//!
//! Written from RediSearch's observed behaviour and checked term by term against its
//! tokenizer run as a black box (`analyser_comparison.rs`). The rules, in order:
//!
//! 1. The text ends at its first NUL.
//! 2. A token ends at one of 32 ASCII separators, unless a backslash escapes it. A
//!    line feed is not a separator.
//! 3. Inside a token, control characters and unescaped backslashes are dropped (so
//!    `foo\nbar` on two lines is the one token `foobar`).
//! 4. The token is lowercased one character at a time (Unicode 9.0 mappings).
//! 5. An empty token, or a stop word, is skipped and takes no position.
//! 6. The token is a term at the next position (positions start at 1).
//! 7. With stemming, a token of at least `minimum_stem_length` bytes whose stem differs
//!    from it gives a second term, `+` and the stem, at the same position.
//! 8. With phonetics, a token of at least `minimum_phonetic_length` bytes gives a third
//!    term, `<` and its primary Double Metaphone code, at the same position.
//!
//! Two things RediSearch does that look like accidents are reproduced, each behind a
//! named function so that the decision to keep or drop it is one line:
//! [`phonetic_input`] and [`Analyser::carried_phonetic_code`].
//!
//! One is not reproduced: RediSearch's lowercasing writes some four-byte characters
//! back with two bits misplaced (`reference_bytes_of_term` in the comparison has the
//! rule), which makes the stored term invalid UTF-8. The mapping is one-to-one, so a
//! term here and the corrupt term there identify the same documents; this analyser
//! keeps the text valid.
use crate::double_metaphone::double_metaphone;
use crate::lowercase::push_lowercase;
use snowball_generated::{stem_word, stemmer_for_language, StemFunction};
use std::collections::HashSet;

/// RediSearch's defaults (`search-min-stem-len`, `search-min-phonetic-term-len`).
pub const DEFAULT_MINIMUM_STEM_LENGTH: usize = 4;
pub const DEFAULT_MINIMUM_PHONETIC_LENGTH: usize = 3;

/// RediSearch's default stop words. The engine as linked passes an empty list instead
/// unless the index names its own (see the findings note).
pub const DEFAULT_STOPWORDS: &[&str] = &[
    "a", "is", "the", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "it", "no", "not", "of", "on", "or", "such", "that", "their", "then", "there",
    "these", "they", "this", "to", "was", "will", "with",
];

const STEM_PREFIX: char = '+';
const PHONETIC_PREFIX: char = '<';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermKind {
    Word,
    Stem,
    Phonetic,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    pub kind: TermKind,
    /// The term as stored: the word, `+stem` or `<CODE`.
    pub text: String,
    /// 1-based position of the token in the field value; stop words do not count.
    pub position: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyserError {
    /// Not one of the 28 language names RediSearch stems.
    UnknownLanguage,
}

pub struct AnalyserOptions<'options> {
    /// A RediSearch language name (lowercase, full name), or `None` for no stemmer.
    pub language: Option<&'options str>,
    pub stem: bool,
    pub phonetic: bool,
    /// Lowercased stop words.
    pub stopwords: &'options HashSet<String>,
    pub minimum_stem_length: usize,
    pub minimum_phonetic_length: usize,
}

pub struct Analyser<'options> {
    stem_function: Option<StemFunction>,
    phonetic: bool,
    stopwords: &'options HashSet<String>,
    minimum_stem_length: usize,
    minimum_phonetic_length: usize,
}

/// The bytes that end a token: space, tab and 30 punctuation characters.
const fn is_separator(byte: u8) -> bool {
    matches!(
        byte,
        b' ' | b'\t' | b',' | b'.' | b'/' | b'(' | b')' | b'{' | b'}' | b'[' | b']' | b':'
            | b';' | b'~' | b'!' | b'@' | b'#' | b'$' | b'%' | b'^' | b'&' | b'*' | b'-'
            | b'=' | b'+' | b'|' | b'\'' | b'`' | b'"' | b'<' | b'>' | b'?'
    )
}

/// One raw token: where it sits in the text, and where the next one starts.
struct RawToken {
    start: usize,
    end: usize,
    next_start: Option<usize>,
}

/// Finds the token starting at `start`: it runs to the first separator that no
/// backslash escapes, or to the end of the text.
fn raw_token(text: &[u8], start: usize) -> RawToken {
    let mut escaped = false;
    for (index, &byte) in text.iter().enumerate().skip(start) {
        if is_separator(byte) && !escaped {
            let next_start = (index + 1 < text.len()).then_some(index + 1);
            return RawToken { start, end: index, next_start };
        }
        escaped = !escaped && byte == b'\\';
    }
    RawToken { start, end: text.len(), next_start: None }
}

/// Drops control characters, unescaped blanks and the backslashes that escape.
fn without_escapes_and_controls(token: &[u8]) -> Vec<u8> {
    let mut kept = Vec::with_capacity(token.len());
    let mut escaped = false;
    for &byte in token {
        let is_blank = byte == b' ' || byte == b'\t';
        let is_control = byte < 0x20 || byte == 0x7F;
        if (is_blank && !escaped) || is_control {
            // dropped
        } else if byte == b'\\' && !escaped {
            escaped = true;
            continue;
        } else {
            kept.push(byte);
        }
        escaped = false;
    }
    kept
}

/// The bytes RediSearch hands to Double Metaphone for a token.
///
/// It passes the start of the token in the document buffer with the length of the
/// *lowercased* token. Lowercasing happens in place when the result is no longer than
/// the token, so normally these are the lowercased token's bytes. When lowercasing
/// makes the token longer (`İ` U+0130 becomes `i̇`, two characters and one byte more),
/// the buffer still holds the token as written, and the extra length reaches past it
/// into the separator and the text that follows.
///
/// To drop this accident, return `lowercased` here.
fn phonetic_input<'buffer>(
    buffer_from_token_start: &'buffer [u8],
    lowercased: &'buffer str,
    lowercased_in_place: bool,
) -> &'buffer [u8] {
    if lowercased_in_place {
        lowercased.as_bytes()
    } else {
        let length = lowercased.len().min(buffer_from_token_start.len());
        &buffer_from_token_start[..length]
    }
}

impl<'options> Analyser<'options> {
    pub fn new(options: &AnalyserOptions<'options>) -> Result<Self, AnalyserError> {
        let stem_function = match options.language {
            Some(language) if options.stem => {
                Some(stemmer_for_language(language).ok_or(AnalyserError::UnknownLanguage)?)
            }
            Some(language) => {
                stemmer_for_language(language).ok_or(AnalyserError::UnknownLanguage)?;
                None
            }
            None => None,
        };
        Ok(Self {
            stem_function,
            phonetic: options.phonetic,
            stopwords: options.stopwords,
            minimum_stem_length: options.minimum_stem_length,
            minimum_phonetic_length: options.minimum_phonetic_length,
        })
    }

    /// The phonetic term for a token too short to get a code of its own: RediSearch
    /// keeps the previous token's code around and indexes it again at this position.
    ///
    /// To drop this accident, return `None` here.
    fn carried_phonetic_code(previous_code: Option<&String>) -> Option<String> {
        previous_code.cloned()
    }

    /// The terms of one field value, in the order RediSearch adds them.
    #[must_use]
    pub fn analyse(&self, text: &str) -> Vec<Term> {
        let bytes = text.as_bytes();
        let text_end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
        // RediSearch rewrites the document buffer token by token; the phonetic input
        // can read past a token, so the buffer is modelled rather than the tokens alone.
        let mut buffer = bytes[..text_end].to_vec();
        let mut terms = Vec::new();
        let mut position = 0u32;
        let mut previous_phonetic_code: Option<String> = None;
        let mut next_start = Some(0);

        while let Some(start) = next_start {
            let token = raw_token(&buffer, start);
            next_start = token.next_start;

            let kept = without_escapes_and_controls(&buffer[token.start..token.end]);
            buffer[token.start..token.start + kept.len()].copy_from_slice(&kept);
            // Separators and dropped bytes are ASCII, so a token of valid UTF-8 text is
            // valid UTF-8; the lossy conversion never replaces anything.
            let kept_text = String::from_utf8_lossy(&kept);
            let mut lowercased = String::with_capacity(kept_text.len());
            for character in kept_text.chars() {
                push_lowercase(character, &mut lowercased);
            }
            let lowercased_in_place = lowercased.len() <= kept.len();
            if lowercased_in_place {
                buffer[token.start..token.start + lowercased.len()]
                    .copy_from_slice(lowercased.as_bytes());
            }

            if lowercased.is_empty() || self.stopwords.contains(&lowercased) {
                continue;
            }
            position += 1;

            let stem_term = self
                .stem_function
                .filter(|_| lowercased.len() >= self.minimum_stem_length)
                .map(|stem_function| stem_word(stem_function, &lowercased))
                .filter(|stem| {
                    !(stem.len() == lowercased.len() && stem.eq_ignore_ascii_case(&lowercased))
                })
                .map(|stem| format!("{STEM_PREFIX}{stem}"));

            let phonetic_term = if !self.phonetic {
                None
            } else if lowercased.len() >= self.minimum_phonetic_length {
                let input =
                    phonetic_input(&buffer[token.start..], &lowercased, lowercased_in_place);
                // A token with no code (no letter the rules know) gets no phonetic term,
                // and there is then nothing to carry to the next short token.
                let primary = double_metaphone(input).primary;
                previous_phonetic_code =
                    (!primary.is_empty()).then(|| format!("{PHONETIC_PREFIX}{primary}"));
                previous_phonetic_code.clone()
            } else {
                Self::carried_phonetic_code(previous_phonetic_code.as_ref())
            };

            terms.push(Term { kind: TermKind::Word, text: lowercased, position });
            if let Some(text) = stem_term {
                terms.push(Term { kind: TermKind::Stem, text, position });
            }
            if let Some(text) = phonetic_term {
                terms.push(Term { kind: TermKind::Phonetic, text, position });
            }
        }
        terms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::RandomGenerator;
    use snowball_generated::STEMMERS;

    fn terms(text: &str, language: &str, stem: bool, phonetic: bool) -> Vec<(String, u32)> {
        let stopwords = HashSet::new();
        let analyser = Analyser::new(&AnalyserOptions {
            language: Some(language),
            stem,
            phonetic,
            stopwords: &stopwords,
            minimum_stem_length: DEFAULT_MINIMUM_STEM_LENGTH,
            minimum_phonetic_length: DEFAULT_MINIMUM_PHONETIC_LENGTH,
        })
        .unwrap();
        analyser.analyse(text).into_iter().map(|term| (term.text, term.position)).collect()
    }

    fn owned(terms: &[(&str, u32)]) -> Vec<(String, u32)> {
        terms.iter().map(|(text, position)| ((*text).to_string(), *position)).collect()
    }

    #[test]
    fn the_rules_on_small_cases() {
        assert_eq!(
            terms("The Running-dogs, ab", "english", true, true),
            owned(&[
                ("the", 1), ("<0", 1), ("running", 2), ("+run", 2), ("<RNNK", 2), ("dogs", 3),
                ("+dog", 3), ("<TKS", 3), ("ab", 4), ("<TKS", 4),
            ])
        );
        // A line feed is dropped inside a token, not a separator.
        assert_eq!(terms("foo\nbar", "english", false, false), owned(&[("foobar", 1)]));
        // An escaped separator stays in the token.
        assert_eq!(terms("foo\\-bar", "english", false, false), owned(&[("foo-bar", 1)]));
        // No code, no phonetic term.
        assert_eq!(terms("123", "english", false, true), owned(&[("123", 1)]));
        assert_eq!(terms("", "english", true, true), owned(&[]));
        assert_eq!(terms("... --", "english", true, true), owned(&[]));
    }

    #[test]
    fn an_unknown_language_is_refused() {
        let stopwords = HashSet::new();
        for language in ["chinese", "klingon", "English", "en"] {
            let result = Analyser::new(&AnalyserOptions {
                language: Some(language),
                stem: true,
                phonetic: false,
                stopwords: &stopwords,
                minimum_stem_length: 4,
                minimum_phonetic_length: 3,
            });
            assert!(matches!(result, Err(AnalyserError::UnknownLanguage)), "{language}");
        }
    }

    /// No text makes the analyser panic, whatever the language and options, and
    /// positions never go backwards.
    #[test]
    fn never_panics_on_any_text() {
        let mut generator = RandomGenerator::new(0x5EED_5EED_5EED_5EED);
        let marks: Vec<char> =
            " \t,.-'\\\n\r\u{0}\u{1}\u{7f}İIıΣßǅKaeiouyschwzgntrlmdbpk0189_😀\u{10400}\u{10FFFF}\u{a0}\u{301}"
                .chars()
                .collect();
        for round in 0..300_000 {
            let length = generator.below(40);
            let text: String = (0..length)
                .map(|_| {
                    if generator.below(5) == 0 {
                        char::from_u32(generator.below(0x11_0000) as u32).unwrap_or('x')
                    } else {
                        marks[generator.below(marks.len())]
                    }
                })
                .collect();
            let language = STEMMERS[generator.below(STEMMERS.len())].0;
            let result = terms(&text, language, round % 2 == 0, round % 3 == 0);
            assert!(result.windows(2).all(|pair| pair[0].1 <= pair[1].1), "{text:?}");
        }
    }
}
