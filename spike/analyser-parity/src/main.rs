//! Spike S2 (throwaway): term-for-term parity of Rust stemmers and Double Metaphone
//! crates against the libstemmer and double_metaphone.c that RediSearch 8.6 links.
//!
//! cargo run --release -- stem <snowball-data dir> [lang ...]
//! cargo run --release -- phon <word file> ...
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;

// ---------------------------------------------------------------- C side

#[repr(C)]
struct SbStemmer {
    _p: [u8; 0],
}
extern "C" {
    fn sb_stemmer_new(algorithm: *const c_char, charenc: *const c_char) -> *mut SbStemmer;
    fn sb_stemmer_stem(s: *mut SbStemmer, word: *const u8, size: c_int) -> *const u8;
    fn sb_stemmer_length(s: *mut SbStemmer) -> c_int;
    fn DoubleMetaphone(s: *const c_char, primary: *mut *mut c_char, secondary: *mut *mut c_char);
    fn free(p: *mut c_void);
}

struct CStemmer(*mut SbStemmer);
impl CStemmer {
    /// As RediSearch's `__newSnowballStemmer`: the language name, default (UTF-8) encoding.
    fn new(lang: &str) -> Option<Self> {
        let n = CString::new(lang).unwrap();
        let p = unsafe { sb_stemmer_new(n.as_ptr(), std::ptr::null()) };
        (!p.is_null()).then_some(Self(p))
    }
    fn stem(&self, w: &str) -> String {
        unsafe {
            let r = sb_stemmer_stem(self.0, w.as_ptr(), w.len() as c_int);
            if r.is_null() {
                return "<NULL>".into();
            }
            let n = sb_stemmer_length(self.0) as usize;
            String::from_utf8_lossy(std::slice::from_raw_parts(r, n)).into_owned()
        }
    }
}

/// RediSearch's `PhoneticManager_ExpandPhonetics` minus the `<` prefix: (primary, secondary).
fn c_dm(w: &str) -> (String, String) {
    let s = CString::new(w).unwrap();
    let (mut p, mut q) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        DoubleMetaphone(s.as_ptr(), &mut p, &mut q);
        let take = |x: *mut c_char| {
            if x.is_null() {
                String::new()
            } else {
                let v = CStr::from_ptr(x).to_string_lossy().into_owned();
                free(x.cast());
                v
            }
        };
        (take(p), take(q))
    }
}

// ---------------------------------------------------------------- Rust side

type StemFn = Box<dyn Fn(&str) -> String>;

macro_rules! by_name {
    ($krate:ident, $create:expr, $lang:expr, [$($name:literal => $v:ident),* $(,)?]) => {{
        let a = match $lang { $($name => Some($krate::Algorithm::$v),)* _ => None };
        a.map(|a| { let s = $create(a); Box::new(move |w: &str| s.stem(w).into_owned()) as StemFn })
    }};
}

fn rust_stemmers(lang: &str) -> Option<StemFn> {
    by_name!(rust_stemmers, rust_stemmers::Stemmer::create, lang, [
        "arabic" => Arabic, "danish" => Danish, "dutch" => Dutch, "english" => English,
        "finnish" => Finnish, "french" => French, "german" => German, "greek" => Greek,
        "hungarian" => Hungarian, "italian" => Italian, "norwegian" => Norwegian,
        "portuguese" => Portuguese, "romanian" => Romanian, "russian" => Russian,
        "spanish" => Spanish, "swedish" => Swedish, "tamil" => Tamil, "turkish" => Turkish,
    ])
}

fn structured(lang: &str) -> Option<StemFn> {
    by_name!(structured_stemmers, structured_stemmers::Stemmer::create, lang, [
        "arabic" => Arabic, "armenian" => Armenian, "danish" => Danish, "dutch" => Dutch,
        "english" => English, "finnish" => Finnish, "french" => French, "german" => German,
        "greek" => Greek, "hungarian" => Hungarian, "italian" => Italian,
        "norwegian" => Norwegian, "portuguese" => Portuguese, "romanian" => Romanian,
        "russian" => Russian, "spanish" => Spanish, "swedish" => Swedish, "tamil" => Tamil,
        "turkish" => Turkish,
    ])
}

fn seekstorm(lang: &str) -> Option<StemFn> {
    by_name!(snowball_stemmers_rs, snowball_stemmers_rs::Stemmer::create, lang, [
        "arabic" => Arabic, "armenian" => Armenian, "basque" => Basque, "catalan" => Catalan,
        "danish" => Danish, "dutch" => Dutch, "english" => English, "finnish" => Finnish,
        "french" => French, "german" => German, "greek" => Greek, "hindi" => Hindi,
        "hungarian" => Hungarian, "indonesian" => Indonesian, "irish" => Irish,
        "italian" => Italian, "lithuanian" => Lithuanian, "nepali" => Nepali,
        "norwegian" => Norwegian, "portuguese" => Portuguese, "romanian" => Romanian,
        "russian" => Russian, "serbian" => Serbian, "spanish" => Spanish,
        "swedish" => Swedish, "tamil" => Tamil, "turkish" => Turkish, "yiddish" => Yiddish,
    ])
}

fn waken(lang: &str) -> Option<StemFn> {
    let a = waken_snowball::Algorithm::from_str(lang)?;
    let s = waken_snowball::Stemmer::new(a);
    Some(Box::new(move |w: &str| s.stem(w).into_owned()))
}

fn frostem(lang: &str) -> Option<StemFn> {
    let a = frostem::Algorithm::from_name(lang).ok()?;
    let s = frostem::Stemmer::new(a);
    Some(Box::new(move |w: &str| s.stem(w).into_owned()))
}

const CRATES: &[(&str, fn(&str) -> Option<StemFn>)] = &[
    ("rust-stemmers", rust_stemmers),
    ("structured-stemmers", structured),
    ("snowball_stemmers_rs", seekstorm),
    ("waken_snowball", waken),
    ("frostem", frostem),
];

const LANGS: &[&str] = &[
    "arabic", "armenian", "basque", "catalan", "danish", "dutch", "english", "finnish",
    "french", "german", "greek", "hindi", "hungarian", "indonesian", "irish", "italian",
    "lithuanian", "nepali", "norwegian", "portuguese", "romanian", "russian", "serbian",
    "spanish", "swedish", "tamil", "turkish", "yiddish",
];

const MAX_WORDS: usize = 300_000;

fn read_pairs(dir: &str, lang: &str) -> Vec<(String, String)> {
    let voc = fs::read_to_string(format!("{dir}/{lang}/voc.txt")).unwrap();
    let out = fs::read_to_string(format!("{dir}/{lang}/output.txt")).unwrap_or_default();
    let v: Vec<_> = voc.lines().collect();
    let o: Vec<_> = out.lines().collect();
    let step = v.len().div_ceil(MAX_WORDS).max(1);
    (0..v.len())
        .step_by(step)
        .map(|i| (v[i].to_string(), o.get(i).copied().unwrap_or("").to_string()))
        .collect()
}

fn stem(dir: &str, langs: &[String]) {
    println!("lang\twords\tC_changes\tdata_vs_C\t{}", CRATES.iter().map(|c| c.0).collect::<Vec<_>>().join("\t"));
    let mut examples: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for lang in langs {
        let Some(c) = CStemmer::new(lang) else {
            println!("{lang}\tNO C STEMMER");
            continue;
        };
        let pairs = read_pairs(dir, lang);
        let cs: Vec<String> = pairs.iter().map(|(w, _)| c.stem(w)).collect();
        let changes = pairs.iter().zip(&cs).filter(|((w, _), s)| w != *s).count();
        // snowball-data's output.txt is from Snowball main (3.x): how far upstream has moved.
        let data = pairs.iter().zip(&cs).filter(|((_, o), s)| o != *s).count();
        let mut row = format!("{lang}\t{}\t{changes}\t{data}", pairs.len());
        for (name, mk) in CRATES {
            let Some(f) = mk(lang) else {
                row.push_str("\t-");
                continue;
            };
            let (mut bad, mut newer) = (0, 0);
            let ex = examples.entry(format!("{lang}\t{name}")).or_default();
            for ((w, o), s) in pairs.iter().zip(&cs) {
                let r = f(w);
                if &r != s {
                    bad += 1;
                    if &r == o {
                        newer += 1;
                    }
                    if ex.len() < 8 {
                        ex.push(format!("{w} C={s} rust={r}{}", if &r == o { " (=snowball main)" } else { "" }));
                    }
                }
            }
            row.push_str(&format!("\t{bad} ({newer} main)"));
        }
        println!("{row}");
    }
    println!("\n# examples");
    for (k, v) in examples {
        if !v.is_empty() {
            println!("{k}\t{}", v.join(" | "));
        }
    }
}

// ---------------------------------------------------------------- phonetics

fn phon(files: &[String]) {
    let mut words: Vec<String> = Vec::new();
    for f in files {
        for l in fs::read_to_string(f).unwrap().lines() {
            // census files: "SMITH   1.006 ..."; others: one word per line.
            if let Some(w) = l.split_whitespace().next() {
                // RediSearch indexes the lowercased token.
                words.push(w.to_lowercase());
            }
        }
    }
    words.sort();
    words.dedup();
    let rph = rphonetic::DoubleMetaphone::default();
    let vb = verbora_phonetics::DoubleMetaphone::new();
    type Enc<'a> = (&'a str, Box<dyn Fn(&str) -> (String, String) + 'a>);
    let encs: Vec<Enc> = vec![
        ("rphonetic", Box::new(|w| {
            // rphonetic panics on some non-ASCII input; count that as a mismatch.
            std::panic::catch_unwind(|| {
                let r = rph.double_metaphone(w);
                (r.primary(), r.alternate())
            })
            .unwrap_or_else(|_| ("<PANIC>".into(), "<PANIC>".into()))
        })),
        ("verbora-phonetics", Box::new(|w| {
            let r = vb.process(w);
            (r.primary().to_string(), r.alternate().unwrap_or(r.primary()).to_string())
        })),
    ];
    let ascii = words.iter().filter(|w| w.is_ascii()).count();
    println!("words {} (ascii {ascii})", words.len());
    for (name, f) in &encs {
        let (mut p_bad, mut p_bad_ascii, mut s_bad, mut panics) = (0, 0, 0, 0);
        let mut ex: Vec<String> = Vec::new();
        let mut ex_na: Vec<String> = Vec::new();
        let mut ex_s: Vec<String> = Vec::new();
        for w in &words {
            let (cp, cs) = c_dm(w);
            let (rp, rs) = f(w);
            if rp == "<PANIC>" {
                panics += 1;
            }
            if cp != rp {
                p_bad += 1;
                if w.is_ascii() {
                    p_bad_ascii += 1;
                    if ex.len() < 25 {
                        ex.push(format!("{w}: C={cp}/{cs} rust={rp}/{rs}"));
                    }
                } else if ex_na.len() < 10 {
                    ex_na.push(format!("{w}: C={cp}/{cs} rust={rp}/{rs}"));
                }
            }
            if cs != rs {
                if w.is_ascii() && ex_s.len() < 10 && cp == rp {
                    ex_s.push(format!("{w}: C={cp}/{cs} rust={rp}/{rs} [secondary]"));
                }
                s_bad += 1;
            }
        }
        println!("\n{name}: primary mismatches {p_bad} (ascii {p_bad_ascii}), secondary mismatches {s_bad}, panics {panics}");
        for e in ex.iter().chain(&ex_na).chain(&ex_s) {
            println!("  {e}");
        }
    }
}

/// Random tokens over an alphabet (deterministic xorshift), written one per line for `phon`.
fn fuzz(n: usize, alphabet: &str) {
    let al: Vec<char> = alphabet.chars().collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut out = String::new();
    for _ in 0..n {
        let len = 1 + (next() % 10) as usize;
        for _ in 0..len {
            out.push(al[(next() % al.len() as u64) as usize]);
        }
        out.push('\n');
    }
    print!("{out}");
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("stem") => {
            let langs: Vec<String> =
                if a.len() > 2 { a[2..].to_vec() } else { LANGS.iter().map(|s| s.to_string()).collect() };
            stem(&a[1], &langs);
        }
        Some("phon") => phon(&a[1..]),
        Some("fuzz") => fuzz(a[1].parse().unwrap(), &a[2]),
        Some("dm") => {
            for w in &a[1..] {
                println!("{w}\t{:?}", c_dm(w));
            }
        }
        _ => eprintln!("usage: stem <snowball-data> [lang..] | phon <files..> | dm <words..>"),
    }
}
