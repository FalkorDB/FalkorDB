//! Text analysis for the native fulltext kind: what RediSearch makes of a text.
//!
//! A value is cut into tokens at RediSearch's separators, lowercased, and stripped of the index's
//! stop words ([`Analyzer::for_each_token`]). Each token is indexed as itself; on a field that
//! stems, also as its stem when the stem differs ([`Stemmer`]); on a phonetic field, also as its
//! Double Metaphone code. That is what RediSearch indexes (`+stem` entries, `<code` entries), so a
//! query expands the same way it does there.

use arcstr::ArcStr;
use rphonetic::DoubleMetaphone;
use rust_stemmers::{Algorithm, Stemmer};
use rustc_hash::FxHashSet;

/// The shortest token, in bytes, RediSearch stems when indexing (`DEFAULT_MIN_STEM_LENGTH`).
pub const MIN_STEM_LENGTH: usize = 4;

/// The shortest token, in bytes, RediSearch indexes a phonetic code for
/// (`DEFAULT_MIN_PHONETIC_TERM_LEN`).
pub const MIN_PHONETIC_LENGTH: usize = 3;

/// The languages RediSearch accepts for an index (`RSLanguage_Find`), lowercase. An index in one
/// Snowball has no stemmer for here ([`stem_language`]) indexes no stems.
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
/// inside a token instead, see [`Analyzer::for_each_token`]), not `\\` (an escape), not a non-ASCII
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
    /// Lowercase.
    stopwords: FxHashSet<String>,
    /// The index language's Snowball stemmer, applied to one token at a time.
    stemmer: Option<(Algorithm, Stemmer)>,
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
        let stopwords = stopwords
            .unwrap_or_default()
            .iter()
            .map(|w| w.to_lowercase())
            .collect();
        Self {
            stopwords,
            stemmer: stem_language(language.unwrap_or("english")).map(|l| (l, Stemmer::create(l))),
            phonetic: DoubleMetaphone::default(),
        }
    }

    /// The language the index stems in, if it has a stemmer.
    #[must_use]
    pub fn language(&self) -> Option<Algorithm> {
        self.stemmer.as_ref().map(|&(language, _)| language)
    }

    /// The tokens of `text`, lowercased and without stop words, in order.
    #[must_use]
    pub fn tokens(
        &self,
        text: &str,
    ) -> Vec<String> {
        let mut out = Vec::new();
        self.for_each_token(text, |token| out.push(token.to_owned()));
        out
    }

    /// Call `visit` with each token of `text`, lowercased and without stop words, in order.
    ///
    /// Tokens are cut and normalized as RediSearch's simple tokenizer does (`toksep`,
    /// `DefaultNormalize`): cut at an unescaped separator, then drop the escaping `\\`s, the
    /// control characters and any unescaped blank; a token left empty is skipped and takes no
    /// position. A cut falls only on an ASCII byte, so every slice is whole UTF-8.
    pub fn for_each_token(
        &self,
        text: &str,
        mut visit: impl FnMut(&str),
    ) {
        let bytes = text.as_bytes();
        let mut token = String::new();
        let mut pos = 0;
        while pos < bytes.len() {
            let start = pos;
            let (mut escaped, mut plain) = (false, true);
            while pos < bytes.len() && (escaped || !is_token_separator(bytes[pos])) {
                escaped = !escaped && bytes[pos] == b'\\';
                plain &= bytes[pos].is_ascii_graphic() && bytes[pos] != b'\\';
                pos += 1;
            }
            let cut = &text[start..pos];
            pos += 1;
            token.clear();
            if plain {
                token.push_str(cut);
                token.make_ascii_lowercase();
            } else {
                normalize(cut, &mut token);
            }
            if !token.is_empty() && !self.stopwords.contains(token.as_str()) {
                visit(&token);
            }
        }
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
        Some(self.stemmer.as_ref()?.1.stem(token).into_owned())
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
}

/// Append the token `cut` as RediSearch normalizes it, lowercased, to `out`.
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
        assert_eq!(a.tokens("a\\ b ÀB\\-C"), ["a b", "àb-c"]);
    }

    /// Indexing stems a token of four bytes or more, and codes one of three or more, with the
    /// primary code only.
    #[test]
    fn indexing_minimums_and_primary_code() {
        let a = Analyzer::new(Some("english"), None);
        assert_eq!(a.indexed_stem("runs").as_deref(), Some("run"));
        assert_eq!(a.indexed_stem("has"), None);
        assert_eq!(a.phonetic_codes("smith").len(), 1);
        assert_eq!(a.indexed_codes("abc").len(), 1);
        assert_eq!(a.indexed_codes("ab"), Vec::<String>::new());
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
