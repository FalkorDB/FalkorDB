//! Spike P3 (throwaway): an analyser that produces RediSearch 8.6's terms, compared with
//! RediSearch's own C run as a black box.
//!
//! cargo run --release -- stem <snowball-data directory> [word file ...]
//! cargo run --release -- phon [name=path[,path...] ...]
mod double_metaphone;
mod phonetic_comparison;
mod random;
mod reference;
mod stem_comparison;

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("stem") => stem_comparison::run(&arguments[1], &arguments[2..]),
        Some("phon") => phonetic_comparison::run(&arguments[1..]),
        _ => eprintln!("usage: stem <snowball-data directory> [word file ...]"),
    }
}
