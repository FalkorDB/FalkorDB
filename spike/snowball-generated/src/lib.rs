//! Snowball 2.1.0 stemmers as Rust, for the 28 languages RediSearch 8.6 stems.
//!
//! Everything under `snowball/` is unmodified output of the Snowball 2.1.0 compiler
//! (`snowball <language>.sbl -rust`) plus its Rust runtime (`among.rs`,
//! `snowball_env.rs`, `mod.rs`), BSD-3-Clause, see `COPYING`. Only this file and
//! `snowball/algorithms/mod.rs` (a module list) are ours.

pub mod snowball;

use snowball::algorithms;
use snowball::SnowballEnv;

/// One stemming algorithm: the entry point the Snowball compiler generates.
pub type StemFunction = fn(&mut SnowballEnv) -> bool;

/// The stemmers by RediSearch language name, in RediSearch's order of names.
pub const STEMMERS: &[(&str, StemFunction)] = &[
    ("arabic", algorithms::arabic_stemmer::stem),
    ("armenian", algorithms::armenian_stemmer::stem),
    ("basque", algorithms::basque_stemmer::stem),
    ("catalan", algorithms::catalan_stemmer::stem),
    ("danish", algorithms::danish_stemmer::stem),
    ("dutch", algorithms::dutch_stemmer::stem),
    ("english", algorithms::english_stemmer::stem),
    ("finnish", algorithms::finnish_stemmer::stem),
    ("french", algorithms::french_stemmer::stem),
    ("german", algorithms::german_stemmer::stem),
    ("greek", algorithms::greek_stemmer::stem),
    ("hindi", algorithms::hindi_stemmer::stem),
    ("hungarian", algorithms::hungarian_stemmer::stem),
    ("indonesian", algorithms::indonesian_stemmer::stem),
    ("irish", algorithms::irish_stemmer::stem),
    ("italian", algorithms::italian_stemmer::stem),
    ("lithuanian", algorithms::lithuanian_stemmer::stem),
    ("nepali", algorithms::nepali_stemmer::stem),
    ("norwegian", algorithms::norwegian_stemmer::stem),
    ("portuguese", algorithms::portuguese_stemmer::stem),
    ("romanian", algorithms::romanian_stemmer::stem),
    ("russian", algorithms::russian_stemmer::stem),
    ("serbian", algorithms::serbian_stemmer::stem),
    ("spanish", algorithms::spanish_stemmer::stem),
    ("swedish", algorithms::swedish_stemmer::stem),
    ("tamil", algorithms::tamil_stemmer::stem),
    ("turkish", algorithms::turkish_stemmer::stem),
    ("yiddish", algorithms::yiddish_stemmer::stem),
];

/// The stemmer for a language name, matched exactly (lowercase full name).
pub fn stemmer_for_language(language_name: &str) -> Option<StemFunction> {
    STEMMERS
        .iter()
        .find(|(name, _)| *name == language_name)
        .map(|(_, stem_function)| *stem_function)
}

/// Stems one word with the given algorithm.
pub fn stem_word(stem_function: StemFunction, word: &str) -> String {
    let mut environment = SnowballEnv::create(word);
    stem_function(&mut environment);
    environment.get_current().into_owned()
}
