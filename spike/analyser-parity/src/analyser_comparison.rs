//! Part 3: the analyser against RediSearch's tokenizer run as a black box, term by
//! term with positions, over text files (one document per line) and random text.
use crate::analyser::{
    Analyser, AnalyserOptions, Term, TermKind, DEFAULT_MINIMUM_PHONETIC_LENGTH,
    DEFAULT_MINIMUM_STEM_LENGTH, DEFAULT_STOPWORDS,
};
use crate::random::RandomGenerator;
use crate::reference::{reference_terms, ReferenceTerm, ReferenceTokenizerOptions};
use snowball_generated::STEMMERS;
use std::collections::HashSet;
use std::ffi::CString;
use std::fs;

const EXAMPLE_LIMIT: usize = 6;

#[derive(Clone, Copy)]
struct Configuration {
    stem: bool,
    phonetic: bool,
    default_stopwords: bool,
    minimum_stem_length: usize,
    minimum_phonetic_length: usize,
}

impl Configuration {
    const fn new(stem: bool, phonetic: bool, default_stopwords: bool) -> Self {
        Self {
            stem,
            phonetic,
            default_stopwords,
            minimum_stem_length: DEFAULT_MINIMUM_STEM_LENGTH,
            minimum_phonetic_length: DEFAULT_MINIMUM_PHONETIC_LENGTH,
        }
    }
}

const CONFIGURATIONS: [Configuration; 4] = [
    Configuration::new(false, false, true),
    Configuration::new(true, false, false),
    Configuration::new(false, true, false),
    Configuration::new(true, true, true),
];

#[derive(Default)]
struct Tally {
    documents: usize,
    tokens: usize,
    stems: usize,
    phonetic_codes: usize,
    differing_documents: usize,
    differing_terms: usize,
    examples: Vec<String>,
    documents_differing_only_in_stems_of_corrupted_tokens: usize,
    corrupted_examples: Vec<String>,
}

impl Tally {
    fn add(&mut self, other: Self) {
        self.documents += other.documents;
        self.tokens += other.tokens;
        self.stems += other.stems;
        self.phonetic_codes += other.phonetic_codes;
        self.differing_documents += other.differing_documents;
        self.differing_terms += other.differing_terms;
        self.documents_differing_only_in_stems_of_corrupted_tokens +=
            other.documents_differing_only_in_stems_of_corrupted_tokens;
    }

    fn row(&self, name: &str) {
        println!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.documents,
            self.tokens,
            self.stems,
            self.phonetic_codes,
            self.differing_documents,
            self.differing_terms,
            self.documents_differing_only_in_stems_of_corrupted_tokens
        );
        for example in &self.examples {
            println!("    {example}");
        }
        for example in &self.corrupted_examples {
            println!("    (stem of a token RediSearch corrupts) {example}");
        }
    }
}

struct Stopwords {
    set: HashSet<String>,
    c_strings: Vec<CString>,
}

impl Stopwords {
    fn new(words: &[&str]) -> Self {
        Self {
            set: words.iter().map(|word| (*word).to_string()).collect(),
            c_strings: words.iter().map(|word| CString::new(*word).unwrap()).collect(),
        }
    }
}

fn kind_number(kind: TermKind) -> u8 {
    match kind {
        TermKind::Word => 0,
        TermKind::Stem => 1,
        TermKind::Phonetic => 2,
    }
}

/// The bytes RediSearch stores for a term of ours.
///
/// RediSearch lowercases through libnu, whose UTF-8 writer misplaces one bit of a
/// four-byte character: bit 12 of the code point lands in bit 6 of the third byte
/// instead of bit 0 of the second. A character with that bit clear is written
/// correctly; one with it set (`😀` U+1F600: `F0 9F 98 80` becomes `F0 9E D8 80`) is not
/// valid UTF-8 afterwards. Found by comparing bytes, not by reading libnu.
fn reference_bytes_of_term(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len());
    for character in text.chars() {
        let scalar = character as u32;
        if scalar >= 0x1_0000 {
            bytes.push(0xF0 | (scalar >> 18) as u8);
            bytes.push(0x80 | ((scalar >> 12) & 0x3E) as u8);
            bytes.push(0x80 | ((scalar >> 6) & 0x7F) as u8);
            bytes.push(0x80 | (scalar & 0x3F) as u8);
        } else {
            let mut buffer = [0u8; 4];
            bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
        }
    }
    bytes
}

/// Whether RediSearch stores this token with corrupt bytes (see above).
fn is_corrupted_by_reference(text: &str) -> bool {
    text.chars().any(|character| (character as u32) >= 0x1_0000 && (character as u32) & 0x1000 != 0)
}

/// The one difference left on purpose: RediSearch stems the corrupt bytes, in which
/// the Snowball code counts one character as two, so the stem of such a token can
/// differ from the stem of the real text. True when the two term lists agree once the
/// stems of those tokens are set aside.
fn differs_only_in_stems_of_corrupted_tokens(ours: &[Term], reference: &[ReferenceTerm]) -> bool {
    let corrupted_positions: HashSet<u32> = ours
        .iter()
        .filter(|term| term.kind == TermKind::Word && is_corrupted_by_reference(&term.text))
        .map(|term| term.position)
        .collect();
    if corrupted_positions.is_empty() {
        return false;
    }
    let ours: Vec<(u8, Vec<u8>, u32)> = ours
        .iter()
        .filter(|term| !(term.kind == TermKind::Stem && corrupted_positions.contains(&term.position)))
        .map(|term| (kind_number(term.kind), reference_bytes_of_term(&term.text), term.position))
        .collect();
    let reference: Vec<(u8, Vec<u8>, u32)> = reference
        .iter()
        .filter(|term| !(term.kind == 1 && corrupted_positions.contains(&term.position)))
        .map(|term| (term.kind, term.bytes.clone(), term.position))
        .collect();
    ours == reference
}

fn same(ours: &Term, reference: &ReferenceTerm) -> bool {
    kind_number(ours.kind) == reference.kind
        && reference_bytes_of_term(&ours.text) == reference.bytes
        && ours.position == reference.position
}

fn describe_reference(term: Option<&ReferenceTerm>) -> String {
    term.map_or_else(
        || "(none)".to_string(),
        |term| format!("{:?}@{}", String::from_utf8_lossy(&term.bytes), term.position),
    )
}

fn describe_ours(term: Option<&Term>) -> String {
    term.map_or_else(|| "(none)".to_string(), |term| format!("{:?}@{}", term.text, term.position))
}

fn compare_document(
    tally: &mut Tally,
    text: &str,
    language: &str,
    configuration: Configuration,
    default_stopwords: &Stopwords,
    no_stopwords: &Stopwords,
) {
    let stopwords = if configuration.default_stopwords { default_stopwords } else { no_stopwords };
    let reference = reference_terms(
        text.as_bytes(),
        &ReferenceTokenizerOptions {
            language: Some(language),
            stem: configuration.stem,
            phonetic: configuration.phonetic,
            stopwords: &stopwords.c_strings,
            minimum_stem_length: configuration.minimum_stem_length as u32,
            minimum_phonetic_length: configuration.minimum_phonetic_length,
        },
    );
    let analyser = Analyser::new(&AnalyserOptions {
        language: Some(language),
        stem: configuration.stem,
        phonetic: configuration.phonetic,
        stopwords: &stopwords.set,
        minimum_stem_length: configuration.minimum_stem_length,
        minimum_phonetic_length: configuration.minimum_phonetic_length,
    })
    .expect("a known language");
    let ours = analyser.analyse(text);

    tally.documents += 1;
    for term in &reference {
        match term.kind {
            0 => tally.tokens += 1,
            1 => tally.stems += 1,
            _ => tally.phonetic_codes += 1,
        }
    }
    let differing = (0..reference.len().max(ours.len()))
        .filter(|&index| match (ours.get(index), reference.get(index)) {
            (Some(ours), Some(reference)) => !same(ours, reference),
            _ => true,
        })
        .collect::<Vec<_>>();
    if !differing.is_empty() && differs_only_in_stems_of_corrupted_tokens(&ours, &reference) {
        tally.documents_differing_only_in_stems_of_corrupted_tokens += 1;
        if tally.corrupted_examples.len() < EXAMPLE_LIMIT {
            let first = differing[0];
            tally.corrupted_examples.push(format!(
                "{language}: C={} rust={}",
                describe_reference(reference.get(first)),
                describe_ours(ours.get(first)),
            ));
        }
    } else if let Some(&first) = differing.first() {
        tally.differing_documents += 1;
        tally.differing_terms += differing.len();
        if tally.examples.len() < EXAMPLE_LIMIT {
            let word_before = ours[..first.min(ours.len())]
                .iter()
                .rev()
                .find(|term| term.kind == TermKind::Word)
                .map_or("", |term| term.text.as_str());
            tally.examples.push(format!(
                "{language} stem={} phonetic={}: term {first} after word {word_before:?}: C={} rust={}",
                configuration.stem,
                configuration.phonetic,
                describe_reference(reference.get(first)),
                describe_ours(ours.get(first)),
            ));
        }
    }
}

fn stemmer_language(file_stem: &str) -> &str {
    if STEMMERS.iter().any(|(language, _)| *language == file_stem) {
        file_stem
    } else {
        "english"
    }
}

/// Random text over characters that exercise the rules: separators, escapes, control
/// characters, letters that change length when lowercased, capitals, digits.
fn random_text(generator: &mut RandomGenerator, alphabet: &[char]) -> String {
    let length = generator.below(60);
    (0..length).map(|_| alphabet[generator.below(alphabet.len())]).collect()
}

pub fn run(directory: &str) {
    let default_stopwords = Stopwords::new(DEFAULT_STOPWORDS);
    let no_stopwords = Stopwords::new(&[]);
    println!(
        "corpus\tdocuments x configurations\ttokens\tstems\tphonetic codes\tdiffering documents\tdiffering terms\tdocuments differing only in the stem of a token RediSearch corrupts"
    );
    let mut total = Tally::default();

    let mut files: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "txt"))
        .collect();
    files.sort();
    let mut all_text = String::new();
    for path in &files {
        let file_stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let language = stemmer_language(&file_stem);
        let text = fs::read_to_string(path).unwrap();
        let mut tally = Tally::default();
        for line in text.lines() {
            for configuration in CONFIGURATIONS {
                compare_document(&mut tally, line, language, configuration, &default_stopwords, &no_stopwords);
            }
            // The text as typed in capitals: lowercasing does all the work.
            let capitals = line.to_uppercase();
            compare_document(&mut tally, &capitals, language, CONFIGURATIONS[3], &default_stopwords, &no_stopwords);
        }
        // The whole file as one document: line feeds are inside tokens.
        for configuration in CONFIGURATIONS {
            compare_document(&mut tally, &text, language, configuration, &default_stopwords, &no_stopwords);
        }
        tally.row(&format!("wikipedia {file_stem} (stemmer {language})"));
        all_text.push_str(&text);
        total.add(tally);
    }

    // Every language's stemmer and both thresholds moved, over a sample of all the text.
    let mut tally = Tally::default();
    let sample: Vec<&str> = all_text.lines().step_by(23).collect();
    for (language, _) in STEMMERS {
        for line in &sample {
            let mut configuration = CONFIGURATIONS[3];
            configuration.minimum_stem_length = 2;
            configuration.minimum_phonetic_length = 1;
            compare_document(&mut tally, line, language, configuration, &default_stopwords, &no_stopwords);
        }
    }
    tally.row("wikipedia sample, all 28 stemmers, thresholds 2 and 1");
    total.add(tally);

    // Random text.
    let mut generator = RandomGenerator::new(0x0123_4567_89AB_CDEF);
    let letters: Vec<char> = all_text.chars().step_by(97).filter(|c| c.is_alphanumeric()).take(3000).collect();
    let mut rule_characters: Vec<char> =
        " \t,./(){}[]:;~!@#$%^&*-=+|'`\"<>?\\\\\\\n\r\u{1}\u{7f}_0123456789İİIıΣςẞßǅKÅſ\u{a0}\u{2019}\u{3000}😀"
            .chars()
            .collect();
    rule_characters.extend("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZthethethe".chars());
    let mut mixed = rule_characters.clone();
    mixed.extend(letters.iter().copied());
    for (name, alphabet, count) in [
        ("random text: separators, escapes, controls, case", &rule_characters, 400_000),
        ("random text: the same with letters of every script", &mixed, 400_000),
    ] {
        let mut tally = Tally::default();
        for round in 0..count {
            let text = random_text(&mut generator, alphabet);
            let language = STEMMERS[generator.below(STEMMERS.len())].0;
            let mut configuration = CONFIGURATIONS[round % CONFIGURATIONS.len()];
            if round % 7 == 0 {
                configuration.minimum_stem_length = 2 + generator.below(4);
                configuration.minimum_phonetic_length = 1 + generator.below(5);
            }
            compare_document(&mut tally, &text, language, configuration, &default_stopwords, &no_stopwords);
        }
        tally.row(name);
        total.add(tally);
    }

    total.row("TOTAL");
}
