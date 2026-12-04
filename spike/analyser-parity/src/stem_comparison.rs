//! Part 1: the Rust the Snowball 2.1.0 compiler generates against RediSearch's bundled
//! C stemmers, word for word.
use crate::random::RandomGenerator;
use crate::reference::ReferenceStemmer;
use snowball_generated::{stem_word, STEMMERS};
use std::collections::BTreeSet;
use std::fs;
use std::panic::catch_unwind;
use std::sync::Arc;
use std::thread;

/// Arabic's vocabulary has 9.2M words; other languages' stemmers see one word in this many.
const ARABIC_CROSS_LANGUAGE_STEP: usize = 30;
const RANDOM_TOKEN_COUNT: usize = 500_000;
const EXAMPLE_LIMIT: usize = 12;

#[derive(Default)]
struct Tally {
    words: usize,
    changed_by_reference: usize,
    mismatches: usize,
    panics: usize,
    examples: Vec<String>,
}

impl Tally {
    fn compare(
        &mut self,
        reference: &ReferenceStemmer,
        stem_function: snowball_generated::StemFunction,
        word: &str,
    ) {
        self.words += 1;
        let expected = reference.stem(word.as_bytes());
        if expected != word.as_bytes() {
            self.changed_by_reference += 1;
        }
        let actual = catch_unwind(|| stem_word(stem_function, word));
        let matches = match &actual {
            Ok(stem) => stem.as_bytes() == expected.as_slice(),
            Err(_) => {
                self.panics += 1;
                false
            }
        };
        if !matches {
            self.mismatches += 1;
            if self.examples.len() < EXAMPLE_LIMIT {
                self.examples.push(format!(
                    "{word:?} C={:?} rust={}",
                    String::from_utf8_lossy(&expected),
                    actual.map_or_else(|_| "<PANIC>".to_string(), |stem| format!("{stem:?}"))
                ));
            }
        }
    }
}

fn read_words(path: &str) -> Vec<String> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    String::from_utf8_lossy(&bytes)
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_string)
        .collect()
}

pub fn run(snowball_data_directory: &str, extra_word_files: &[String]) {
    let vocabularies: Vec<(String, Vec<String>)> = STEMMERS
        .iter()
        .map(|(language, _)| {
            let path = format!("{snowball_data_directory}/{language}/voc.txt");
            ((*language).to_string(), read_words(&path))
        })
        .collect();

    // Every character any vocabulary uses, plus digits and marks a token can keep.
    let mut characters: BTreeSet<char> = "0123456789_\u{2019}\u{00b7}ßİIıΣς".chars().collect();
    for (_, words) in &vocabularies {
        for word in words.iter().step_by(7) {
            characters.extend(word.chars());
        }
    }
    let alphabet: Vec<char> = characters.into_iter().collect();
    let mut generator = RandomGenerator::new(0x9E37_79B9_7F4A_7C15);
    let mut other_words: Vec<String> =
        (0..RANDOM_TOKEN_COUNT).map(|_| generator.token(&alphabet, 12)).collect();
    // Tokens of one script each, so that the rules get further than the first letter.
    for (_, words) in &vocabularies {
        let letters: Vec<char> =
            words.iter().step_by(11).flat_map(|word| word.chars()).take(4000).collect();
        other_words.extend((0..20_000).map(|_| generator.token(&letters, 14)));
    }
    for file in extra_word_files {
        other_words.extend(read_words(file).into_iter().map(|word| word.to_lowercase()));
    }
    let random_and_extra_count = other_words.len();

    let vocabularies = Arc::new(vocabularies);
    let other_words = Arc::new(other_words);
    let handles: Vec<_> = STEMMERS
        .iter()
        .enumerate()
        .map(|(index, (language, stem_function))| {
            let vocabularies = Arc::clone(&vocabularies);
            let other_words = Arc::clone(&other_words);
            thread::spawn(move || {
                let reference = ReferenceStemmer::new(language).expect("a C stemmer");
                let (mut own, mut foreign, mut other) =
                    (Tally::default(), Tally::default(), Tally::default());
                for (vocabulary_index, (vocabulary_language, words)) in
                    vocabularies.iter().enumerate()
                {
                    if vocabulary_index == index {
                        for word in words {
                            own.compare(&reference, *stem_function, word);
                        }
                    } else {
                        let step =
                            if vocabulary_language == "arabic" { ARABIC_CROSS_LANGUAGE_STEP } else { 1 };
                        for word in words.iter().step_by(step) {
                            foreign.compare(&reference, *stem_function, word);
                        }
                    }
                }
                for word in other_words.iter() {
                    other.compare(&reference, *stem_function, word);
                }
                (*language, own, foreign, other)
            })
        })
        .collect();

    println!("random and extra tokens per language: {random_and_extra_count}");
    println!(
        "language\town words\tchanged by C\tmismatches\tother languages' words\tmismatches\trandom and extra tokens\tmismatches\tpanics"
    );
    let mut totals = [0usize; 5];
    let mut examples = Vec::new();
    for handle in handles {
        let (language, own, foreign, other) = handle.join().expect("comparison thread");
        let panics = own.panics + foreign.panics + other.panics;
        println!(
            "{language}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{panics}",
            own.words,
            own.changed_by_reference,
            own.mismatches,
            foreign.words,
            foreign.mismatches,
            other.words,
            other.mismatches
        );
        totals[0] += own.words;
        totals[1] += own.mismatches;
        totals[2] += foreign.words + other.words;
        totals[3] += foreign.mismatches + other.mismatches;
        totals[4] += panics;
        for (kind, tally) in [("own", own), ("other languages", foreign), ("random", other)] {
            for example in tally.examples {
                examples.push(format!("{language}\t{kind}\t{example}"));
            }
        }
    }
    println!(
        "\ntotal: own-vocabulary words {} mismatches {}; other words {} mismatches {}; panics {}",
        totals[0], totals[1], totals[2], totals[3], totals[4]
    );
    println!("\n# examples");
    for example in examples {
        println!("{example}");
    }
}
