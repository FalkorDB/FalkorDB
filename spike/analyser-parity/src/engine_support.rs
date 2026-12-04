//! What the engine comparison script needs from the analyser: the terms of each line
//! of a file, and the stem and phonetic code of each query word.
use crate::analyser::{
    Analyser, AnalyserOptions, TermKind, DEFAULT_MINIMUM_PHONETIC_LENGTH,
    DEFAULT_MINIMUM_STEM_LENGTH, DEFAULT_STOPWORDS,
};
use crate::double_metaphone::double_metaphone;
use snowball_generated::{stem_word, stemmer_for_language};
use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, Write};

/// Prints `document index, kind, position, term` for every term of every line.
pub fn print_index(path: &str, language: &str, stem: bool, phonetic: bool, stopwords: &str) {
    let stopwords: HashSet<String> = match stopwords {
        "default" => DEFAULT_STOPWORDS.iter().map(|word| (*word).to_string()).collect(),
        _ => HashSet::new(),
    };
    let analyser = Analyser::new(&AnalyserOptions {
        language: Some(language),
        stem,
        phonetic,
        stopwords: &stopwords,
        minimum_stem_length: DEFAULT_MINIMUM_STEM_LENGTH,
        minimum_phonetic_length: DEFAULT_MINIMUM_PHONETIC_LENGTH,
    })
    .expect("a known language");
    let text = fs::read_to_string(path).expect("a readable file");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (document, line) in text.lines().enumerate() {
        for term in analyser.analyse(line) {
            let kind = match term.kind {
                TermKind::Word => "word",
                TermKind::Stem => "stem",
                TermKind::Phonetic => "phonetic",
            };
            writeln!(out, "{document}\t{kind}\t{}\t{}", term.position, term.text).unwrap();
        }
    }
}

/// Reads words from standard input; prints `word, stem, primary code` for each.
pub fn print_expansions(language: &str) {
    let stem_function = stemmer_for_language(language).expect("a known language");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for word in io::stdin().lock().lines() {
        let word = word.expect("UTF-8 input");
        let stem = stem_word(stem_function, &word);
        let code = double_metaphone(word.as_bytes()).primary;
        writeln!(out, "{word}\t{stem}\t{code}").unwrap();
    }
}
