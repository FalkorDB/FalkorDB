//! One sanity number per part, nothing more: single thread, wall clock, release build.
use crate::analyser::{Analyser, AnalyserOptions};
use crate::double_metaphone::double_metaphone;
use crate::reference::{
    reference_double_metaphone, reference_terms, ReferenceStemmer, ReferenceTokenizerOptions,
};
use snowball_generated::{stem_word, stemmer_for_language};
use std::collections::HashSet;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

fn per_second(count: usize, start: Instant) -> String {
    format!("{:.1}M/s", count as f64 / start.elapsed().as_secs_f64() / 1e6)
}

pub fn run(snowball_data_directory: &str, text_directory: &str) {
    let words: Vec<String> =
        fs::read_to_string(format!("{snowball_data_directory}/english/voc.txt"))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
    const ROUNDS: usize = 20;

    let stem_function = stemmer_for_language("english").unwrap();
    let start = Instant::now();
    for _ in 0..ROUNDS {
        for word in &words {
            black_box(stem_word(stem_function, word));
        }
    }
    let ours = per_second(words.len() * ROUNDS, start);
    let reference = ReferenceStemmer::new("english").unwrap();
    let start = Instant::now();
    for _ in 0..ROUNDS {
        for word in &words {
            black_box(reference.stem(word.as_bytes()));
        }
    }
    println!(
        "english stemmer, {} words: generated Rust {ours}, RediSearch C {}",
        words.len(),
        per_second(words.len() * ROUNDS, start)
    );

    let start = Instant::now();
    for _ in 0..ROUNDS {
        for word in &words {
            black_box(double_metaphone(word.as_bytes()));
        }
    }
    let ours = per_second(words.len() * ROUNDS, start);
    let start = Instant::now();
    for _ in 0..ROUNDS {
        for word in &words {
            black_box(reference_double_metaphone(word.as_bytes()));
        }
    }
    println!(
        "double metaphone, same words: ours {ours}, RediSearch C {}",
        per_second(words.len() * ROUNDS, start)
    );

    let mut lines: Vec<String> = Vec::new();
    for entry in fs::read_dir(text_directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "txt") {
            lines.extend(fs::read_to_string(path).unwrap().lines().map(str::to_string));
        }
    }
    let stopwords = HashSet::new();
    let analyser = Analyser::new(&AnalyserOptions {
        language: Some("english"),
        stem: true,
        phonetic: true,
        stopwords: &stopwords,
        minimum_stem_length: 4,
        minimum_phonetic_length: 3,
    })
    .unwrap();
    let start = Instant::now();
    let mut terms = 0;
    for line in &lines {
        terms += analyser.analyse(line).len();
    }
    let ours = per_second(terms, start);
    let options = ReferenceTokenizerOptions {
        language: Some("english"),
        stem: true,
        phonetic: true,
        stopwords: &[],
        minimum_stem_length: 4,
        minimum_phonetic_length: 3,
    };
    let start = Instant::now();
    let mut reference_count = 0;
    for line in &lines {
        reference_count += reference_terms(line.as_bytes(), &options).len();
    }
    println!(
        "analyser, stem and phonetic on, {} lines, {terms} terms: ours {ours}, RediSearch tokenizer through the spike driver {} (it creates a stemmer per line, so it is not a fair figure)",
        lines.len(),
        per_second(reference_count, start)
    );
}
