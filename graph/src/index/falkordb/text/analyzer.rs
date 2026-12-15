//! Text analysis for the native fulltext kind: tantivy's analysis chain, set up to cut text the
//! way RediSearch does.
//!
//! A value is cut into tokens at RediSearch's separators ([`RediSearchTokenizer`]), lowercased
//! ([`LowerCaser`]), and stripped of the index's stop words ([`StopWordFilter`]). Each token is
//! indexed as itself; on a field that stems, also as its stem when the stem differs
//! ([`Stemmer`]); on a phonetic field, also as its Double Metaphone codes. That is what RediSearch
//! indexes (`+stem` entries, `<code` entries), so a query expands the same way it does there.

use std::collections::HashMap;

use arcstr::ArcStr;
use rphonetic::DoubleMetaphone;
use rust_stemmers::{Algorithm, Stemmer};
use rustc_hash::FxHashSet;
use tantivy::tokenizer::{LowerCaser, StopWordFilter, TextAnalyzer, Token, TokenStream, Tokenizer};

/// The shortest token, in bytes, RediSearch stems when indexing (`DEFAULT_MIN_STEM_LENGTH`).
pub const MIN_STEM_LENGTH: usize = 4;

/// The shortest token, in bytes, RediSearch indexes a phonetic code for
/// (`DEFAULT_MIN_PHONETIC_TERM_LEN`).
pub const MIN_PHONETIC_LENGTH: usize = 3;

/// The languages RediSearch accepts for an index (`RSLanguage_Find`), lowercase. An index in one
/// tantivy has no stemmer for ([`stem_language`]) indexes no stems.
pub const LANGUAGES: &[&str] = &[
    "arabic",
    "armenian",
    "basque",
    "catalan",
    "chinese",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "greek",
    "hindi",
    "hungarian",
    "indonesian",
    "irish",
    "italian",
    "lithuanian",
    "nepali",
    "norwegian",
    "portuguese",
    "romanian",
    "russian",
    "serbian",
    "spanish",
    "swedish",
    "tamil",
    "turkish",
    "yiddish",
];

/// Whether RediSearch accepts `name` as an index language (case-insensitively, as it does).
#[must_use]
pub fn is_supported_language(name: &str) -> bool {
    LANGUAGES.iter().any(|l| l.eq_ignore_ascii_case(name))
}

/// Whether byte `b` ends a token, as RediSearch's `ToksepMap_g` has it.
///
/// Space, tab and its separator punctuation do. Nothing else does: not a newline (dropped
/// inside a token instead, see [`RediSearchTokenStream`]), not `\\` (an escape), not a non-ASCII
/// space such as U+00A0, and not `_`, so `snake_case` stays one token, as there.
#[must_use]
pub const fn is_token_separator(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b','
            | b'.'
            | b'/'
            | b'('
            | b')'
            | b'{'
            | b'}'
            | b'['
            | b']'
            | b':'
            | b';'
            | b'~'
            | b'!'
            | b'@'
            | b'#'
            | b'$'
            | b'%'
            | b'^'
            | b'&'
            | b'*'
            | b'-'
            | b'='
            | b'+'
            | b'|'
            | b'\''
            | b'`'
            | b'"'
            | b'<'
            | b'>'
            | b'?'
    )
}

/// A tantivy [`Tokenizer`] that cuts at RediSearch's separators ([`is_token_separator`]).
#[derive(Clone, Default)]
pub struct RediSearchTokenizer {
    token: Token,
}

/// The tokens of one text, cut by [`RediSearchTokenizer`].
pub struct RediSearchTokenStream<'a> {
    text: &'a str,
    pos: usize,
    token: &'a mut Token,
}

impl Tokenizer for RediSearchTokenizer {
    type TokenStream<'a> = RediSearchTokenStream<'a>;

    fn token_stream<'a>(
        &'a mut self,
        text: &'a str,
    ) -> RediSearchTokenStream<'a> {
        self.token.reset();
        RediSearchTokenStream {
            text,
            pos: 0,
            token: &mut self.token,
        }
    }
}

impl TokenStream for RediSearchTokenStream<'_> {
    /// The next token as RediSearch's simple tokenizer cuts and normalizes it (`toksep`,
    /// `DefaultNormalize`): cut at an unescaped separator, then drop the escaping `\\`s, the
    /// control characters and any unescaped blank; a token left empty is skipped and takes no
    /// position. A cut falls only on an ASCII byte, so every slice is whole UTF-8.
    fn advance(&mut self) -> bool {
        let bytes = self.text.as_bytes();
        while self.pos < bytes.len() {
            let start = self.pos;
            let mut end = start;
            let mut escaped = false;
            while end < bytes.len() && (escaped || !is_token_separator(bytes[end])) {
                escaped = !escaped && bytes[end] == b'\\';
                end += 1;
            }
            self.pos = end + 1;
            self.token.text.clear();
            let mut escaped = false;
            for c in self.text[start..end].chars() {
                if (matches!(c, ' ' | '\t') && !escaped) || c.is_ascii_control() {
                    escaped = false;
                } else if c == '\\' && !escaped {
                    escaped = true;
                } else {
                    self.token.text.push(c);
                    escaped = false;
                }
            }
            if self.token.text.is_empty() {
                continue;
            }
            self.token.offset_from = start;
            self.token.offset_to = end;
            self.token.position = self.token.position.wrapping_add(1);
            return true;
        }
        self.pos = bytes.len();
        false
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

/// The Snowball stemmer for a RediSearch language name, or `None` for a language Snowball has
/// no stemmer for here (RediSearch then indexes no stems either for most of them).
#[must_use]
pub fn stem_language(name: &str) -> Option<Algorithm> {
    Some(match name.to_ascii_lowercase().as_str() {
        "arabic" => Algorithm::Arabic,
        "danish" => Algorithm::Danish,
        "dutch" => Algorithm::Dutch,
        "english" => Algorithm::English,
        "finnish" => Algorithm::Finnish,
        "french" => Algorithm::French,
        "german" => Algorithm::German,
        "greek" => Algorithm::Greek,
        "hungarian" => Algorithm::Hungarian,
        "italian" => Algorithm::Italian,
        "norwegian" => Algorithm::Norwegian,
        "portuguese" => Algorithm::Portuguese,
        "romanian" => Algorithm::Romanian,
        "russian" => Algorithm::Russian,
        "spanish" => Algorithm::Spanish,
        "swedish" => Algorithm::Swedish,
        "tamil" => Algorithm::Tamil,
        "turkish" => Algorithm::Turkish,
        _ => return None,
    })
}

/// How one index analyzes text: its language and stop words (index-wide in RediSearch).
pub struct Analyzer {
    /// Tokenize, lowercase, drop stop words.
    base: TextAnalyzer,
    /// SPIKE P26: the stop words again, lowercase, for [`Self::for_each_token`].
    stopwords: FxHashSet<String>,
    /// The index language's Snowball stemmer, applied to one token at a time.
    stemmer: Option<Stemmer>,
    phonetic: DoubleMetaphone,
}

impl Analyzer {
    /// The analyzer of an index in `language` (`None`: English) with `stopwords` (`None`: none).
    ///
    /// No stop words by default, not RediSearch's list: FalkorDB has always created its
    /// RediSearch index with an empty list when the index names none, so `a` is searchable.
    #[must_use]
    pub fn new(
        language: Option<&str>,
        stopwords: Option<&[ArcStr]>,
    ) -> Self {
        let words: Vec<String> = stopwords.map_or_else(Vec::new, |words| {
            words.iter().map(|w| w.to_lowercase()).collect()
        });
        let stopwords = words.iter().cloned().collect();
        let base = TextAnalyzer::builder(RediSearchTokenizer::default())
            .filter(LowerCaser)
            .filter(StopWordFilter::remove(words))
            .build();
        Self {
            base,
            stopwords,
            stemmer: stem_language(language.unwrap_or("english")).map(Stemmer::create),
            phonetic: DoubleMetaphone::default(),
        }
    }

    /// The tokens of `text`, lowercased and without stop words, in order.
    #[must_use]
    pub fn tokens(
        &self,
        text: &str,
    ) -> Vec<String> {
        let mut base = self.base.clone();
        let mut stream = base.token_stream(text);
        let mut out = Vec::new();
        while let Some(token) = stream.next() {
            out.push(token.text.clone());
        }
        out
    }

    /// SPIKE P26: call `visit` with each token of `text`, the same as [`Self::tokens`] in the same
    /// order, with no allocation per token: each is built in `token`, a buffer the caller keeps.
    ///
    /// A token of printable ASCII with no escape, nearly every one, is copied and lowercased
    /// whole; any other goes through [`normalize`] character by character.
    pub fn for_each_token(
        &self,
        text: &str,
        token: &mut String,
        mut visit: impl FnMut(&str),
    ) {
        let bytes = text.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            let start = at;
            let (mut escaped, mut plain) = (false, true);
            while at < bytes.len() && (escaped || !is_token_separator(bytes[at])) {
                escaped = !escaped && bytes[at] == b'\\';
                plain &= bytes[at].is_ascii_graphic() && bytes[at] != b'\\';
                at += 1;
            }
            let cut = &text[start..at];
            at += 1;
            token.clear();
            if plain {
                token.push_str(cut);
                token.make_ascii_lowercase();
            } else {
                normalize(cut, token);
            }
            if !token.is_empty() && !self.stopwords.contains(token.as_str()) {
                visit(token);
            }
        }
    }

    /// SPIKE P11: each distinct token of `text` and how often it occurs, with no token list.
    #[must_use]
    pub fn token_counts(
        &self,
        text: &str,
    ) -> HashMap<String, u32> {
        let mut base = self.base.clone();
        let mut stream = base.token_stream(text);
        let mut out: HashMap<String, u32> = HashMap::new();
        while let Some(token) = stream.next() {
            match out.get_mut(token.text.as_str()) {
                Some(count) => *count += 1,
                None => {
                    out.insert(token.text.clone(), 1);
                }
            }
        }
        out
    }

    /// The stem of `token` (already lowercased), when this index stems and it differs.
    #[must_use]
    pub fn stem(
        &self,
        token: &str,
    ) -> Option<String> {
        self.stem_raw(token).filter(|stem| stem != token)
    }

    /// The stem of `token` (already lowercased), equal or not, when this index stems.
    #[must_use]
    pub fn stem_raw(
        &self,
        token: &str,
    ) -> Option<String> {
        Some(self.stemmer.as_ref()?.stem(token).into_owned())
    }

    /// The Double Metaphone code of `token`, if any: the primary only, as RediSearch indexes and
    /// expands (`PhoneticManager_ExpandPhonetics` with no secondary).
    #[must_use]
    pub fn phonetic_codes(
        &self,
        token: &str,
    ) -> Vec<String> {
        let primary = self.phonetic.double_metaphone(token).primary();
        if primary.is_empty() {
            Vec::new()
        } else {
            vec![primary]
        }
    }

    /// The stem token `token` is indexed under besides itself: RediSearch stems only a token of
    /// [`MIN_STEM_LENGTH`] bytes or more when indexing (a query expands any term), and indexes a
    /// stem only where it differs.
    #[must_use]
    pub fn indexed_stem(
        &self,
        token: &str,
    ) -> Option<String> {
        (token.len() >= MIN_STEM_LENGTH)
            .then(|| self.stem(token))
            .flatten()
    }

    /// The phonetic codes token `token` is indexed under: none below [`MIN_PHONETIC_LENGTH`]
    /// bytes.
    #[must_use]
    pub fn indexed_codes(
        &self,
        token: &str,
    ) -> Vec<String> {
        if token.len() >= MIN_PHONETIC_LENGTH {
            self.phonetic_codes(token)
        } else {
            Vec::new()
        }
    }

    /// The terms `text` is indexed under, with how often each occurs: its tokens, then (when
    /// `stem`) the stems that differ from their token, then (when `phonetic`) the tokens' codes.
    /// Also returns the most often any token occurs, the document's norm (RediSearch's
    /// `maxFreq`).
    #[must_use]
    pub fn index_terms(
        &self,
        text: &str,
        stem: bool,
        phonetic: bool,
    ) -> IndexedTerms {
        let mut terms = IndexedTerms::default();
        let mut base = self.base.clone();
        let mut stream = base.token_stream(text);
        let mut tokens = Vec::new();
        // SPIKE P11: with no positions stored, the token list is not kept; stems and codes are
        // taken once per distinct token, counted as often as it occurs.
        if super::spike_positions() == 2 {
            while let Some(token) = stream.next() {
                match terms.exact.get_mut(token.text.as_str()) {
                    Some(count) => *count += 1,
                    None => {
                        terms.exact.insert(token.text.clone(), 1);
                    }
                }
            }
            if stem && self.stemmer.is_some() {
                for (token, &count) in &terms.exact {
                    if let Some(stemmed) = self.indexed_stem(token) {
                        *terms.stems.entry(stemmed).or_default() += count;
                    }
                }
            }
            if phonetic {
                for (token, &count) in &terms.exact {
                    for code in self.indexed_codes(token) {
                        *terms.phonetic.entry(code).or_default() += count;
                    }
                }
            }
            terms.max_freq = terms.exact.values().copied().max().unwrap_or(0);
            return terms;
        }
        while let Some(token) = stream.next() {
            *terms.exact.entry(token.text.clone()).or_default() += 1;
            tokens.push(token.text.clone());
        }
        if stem && self.stemmer.is_some() {
            for token in &tokens {
                if let Some(stemmed) = self.indexed_stem(token) {
                    *terms.stems.entry(stemmed).or_default() += 1;
                }
            }
        }
        if phonetic {
            for token in &tokens {
                for code in self.indexed_codes(token) {
                    *terms.phonetic.entry(code).or_default() += 1;
                }
            }
        }
        terms.max_freq = terms.exact.values().copied().max().unwrap_or(0);
        terms.tokens = tokens;
        terms
    }
}

/// What [`Analyzer::index_terms`] gives for one value.
#[derive(Default, Debug)]
pub struct IndexedTerms {
    pub exact: HashMap<String, u32>,
    pub stems: HashMap<String, u32>,
    pub phonetic: HashMap<String, u32>,
    pub max_freq: u32,
    /// The tokens in order: token `i` is at position `i + 1`, as RediSearch numbers them (a stop
    /// word takes no position).
    pub tokens: Vec<String>,
}

/// Append the token `cut` to `out`, normalized as [`RediSearchTokenStream`] does, and lowercased.
fn normalize(
    cut: &str,
    out: &mut String,
) {
    let mut escaped = false;
    for c in cut.chars() {
        if (matches!(c, ' ' | '\t') && !escaped) || c.is_ascii_control() {
            escaped = false;
        } else if c == '\\' && !escaped {
            escaped = true;
        } else {
            out.extend(c.to_lowercase());
            escaped = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_like_redisearch() {
        let a = Analyzer::new(None, None);
        assert_eq!(
            a.tokens("Hello, World! snake_case foo-bar the x.y"),
            [
                "hello",
                "world",
                "snake_case",
                "foo",
                "bar",
                "the",
                "x",
                "y"
            ]
        );
    }

    /// Only RediSearch's ASCII separators cut: a no-break space does not, an escaped separator
    /// does not (its `\\` goes), a control character inside a token is dropped, and a token left
    /// empty takes no position.
    #[test]
    fn cuts_only_where_redisearch_does() {
        let a = Analyzer::new(None, None);
        assert_eq!(a.tokens("has\u{a0}percolated"), ["has\u{a0}percolated"]);
        assert_eq!(a.tokens("foo\nbar baz"), ["foobar", "baz"]);
        assert_eq!(a.tokens("a\\-b c"), ["a-b", "c"]);
        assert_eq!(a.tokens("x \u{1} y"), ["x", "y"]);
        assert_eq!(a.index_terms("x \u{1} y", false, false).tokens, ["x", "y"]);
    }

    /// Indexing stems a token of four bytes or more, and codes one of three or more, with the
    /// primary code only.
    #[test]
    fn indexing_minimums_and_primary_code() {
        let a = Analyzer::new(Some("english"), None);
        let t = a.index_terms("has runs", true, true);
        assert!(t.stems.contains_key("run"));
        assert!(!t.stems.contains_key("ha"), "{t:?}");
        assert_eq!(a.phonetic_codes("smith").len(), 1);
        let t = a.index_terms("ab abc", false, true);
        assert_eq!(t.phonetic.len(), 1, "{t:?}");
    }

    /// Stems as RediSearch's Snowball 2.1 does (checked against its C stemmer over the 866k
    /// words of the benchmark's Wikipedia corpus: no difference), not as newer Snowball does,
    /// and stems a token whole, though it holds an escaped separator.
    #[test]
    fn stems_like_redisearch_snowball() {
        let a = Analyzer::new(Some("english"), None);
        assert_eq!(a.stem("added").as_deref(), Some("ad"));
        assert_eq!(a.stem("paste").as_deref(), Some("past"));
        assert_eq!(a.stem("biologists").as_deref(), Some("biologist"));
        assert_eq!(a.stem_raw("a-b").as_deref(), Some("a-b"));
    }

    #[test]
    fn stems_only_when_different() {
        let a = Analyzer::new(Some("english"), None);
        assert_eq!(a.stem("words").as_deref(), Some("word"));
        assert_eq!(a.stem("word"), None);
        let t = a.index_terms("words word running", true, false);
        assert_eq!(t.exact.len(), 3);
        assert_eq!(t.stems.get("word"), Some(&1));
        assert_eq!(t.stems.get("run"), Some(&1));
        assert_eq!(t.max_freq, 1);
    }

    #[test]
    fn phonetic_codes_match_sound_alikes() {
        let a = Analyzer::new(None, None);
        assert_eq!(a.phonetic_codes("felix"), a.phonetic_codes("phelix"));
    }

    #[test]
    fn custom_stopwords_replace_defaults() {
        let a = Analyzer::new(None, Some(&[ArcStr::from("Fox")]));
        assert_eq!(a.tokens("the quick fox"), ["the", "quick"]);
    }
}
