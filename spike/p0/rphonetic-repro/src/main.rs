//! Spike P0, question 3: does rphonetic 4.0.2's Double Metaphone panic on accented input?
//!
//! Calls it exactly as `Analyzer::phonetic_codes` does on feat/native-fulltext
//! (`graph/src/index/falkordb/text/analyzer.rs:285`): on the lowercased token, primary code.
//! Words come from the arguments, or a built-in list.

use rphonetic::DoubleMetaphone;
use std::panic;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default = [
        "gomez", "gómez", "señor", "zoë", "façade", "garcía", "müller", "françois", "café",
        "josé", "ñandú", "çelik", "élan", "naïve", "résumé", "über", "ángel", "peña", "日本語",
        "москва", "straße", "łódź", "smith",
    ];
    let words: Vec<&str> = if args.is_empty() {
        default.to_vec()
    } else {
        args.iter().map(String::as_str).collect()
    };
    let dm = DoubleMetaphone::default();
    panic::set_hook(Box::new(|_| {}));
    let mut panics = 0;
    for w in &words {
        match panic::catch_unwind(|| dm.double_metaphone(w).primary()) {
            Ok(code) => println!("{w:<10} ok     {code:?}"),
            Err(e) => {
                panics += 1;
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default();
                println!("{w:<10} PANIC  {msg}");
            }
        }
    }
    println!("{panics} of {} words panic", words.len());
}
