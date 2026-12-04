//! Spike P3 (throwaway): an analyser that produces RediSearch 8.6's terms, compared with
//! RediSearch's own C run as a black box.
//!
//! cargo run --release -- stem <snowball-data directory> [word file ...]
//! cargo run --release -- phon [name=path[,path...] ...]
//! cargo run --release -- lowercase
//! cargo run --release -- analyse <directory of <language>.txt files>
//! cargo run --release -- index <file> <language> <stem 0|1> <phonetic 0|1> <none|default>
//! cargo run --release -- expand <language> < words
//! cargo run --release -- terms <text ...>
mod analyser;
mod analyser_comparison;
mod double_metaphone;
mod engine_support;
mod lowercase;
mod lowercase_comparison;
mod phonetic_comparison;
mod random;
mod speed;
mod reference;
mod stem_comparison;

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("stem") => stem_comparison::run(&arguments[1], &arguments[2..]),
        Some("analyse") => analyser_comparison::run(&arguments[1]),
        Some("terms") => {
            // Reference terms of each argument, as hex: for looking at single cases.
            for text in &arguments[1..] {
                let terms = reference::reference_terms(
                    text.as_bytes(),
                    &reference::ReferenceTokenizerOptions {
                        language: Some("english"),
                        stem: true,
                        phonetic: true,
                        stopwords: &[],
                        minimum_stem_length: 4,
                        minimum_phonetic_length: 3,
                    },
                );
                for term in terms {
                    let hex: Vec<String> = term.bytes.iter().map(|b| format!("{b:02x}")).collect();
                    println!("{text:?}\t{}\t{}\t{}\t{:?}", term.kind, term.position, hex.join(" "), String::from_utf8_lossy(&term.bytes));
                }
            }
        }
        Some("index") => engine_support::print_index(
            &arguments[1],
            &arguments[2],
            arguments[3] == "1",
            arguments[4] == "1",
            &arguments[5],
        ),
        Some("expand") => engine_support::print_expansions(&arguments[1]),
        Some("speed") => speed::run(&arguments[1], &arguments[2]),
        Some("lowercase") => lowercase_comparison::run(),
        Some("phon") => phonetic_comparison::run(&arguments[1..]),
        _ => eprintln!("usage: stem <snowball-data directory> [word file ...] | phon [name=paths ...] | lowercase | analyse <directory>"),
    }
}
