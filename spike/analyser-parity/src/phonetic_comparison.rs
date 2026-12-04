//! Part 2: our Double Metaphone against RediSearch's encoder run as a black box.
use crate::double_metaphone::double_metaphone;
use crate::random::RandomGenerator;
use crate::reference::reference_double_metaphone;
use std::collections::BTreeSet;
use std::fs;

const EXAMPLE_LIMIT: usize = 15;

#[derive(Default)]
struct Tally {
    tokens: usize,
    not_ascii: usize,
    primary_mismatches: usize,
    secondary_mismatches: usize,
    examples: Vec<String>,
}

impl Tally {
    fn compare(&mut self, token: &[u8]) {
        self.tokens += 1;
        if !token.is_ascii() {
            self.not_ascii += 1;
        }
        let (reference_primary, reference_secondary) = reference_double_metaphone(token);
        let ours = double_metaphone(token);
        let primary_differs = ours.primary.as_bytes() != reference_primary.as_slice();
        let secondary_differs = ours.secondary.as_bytes() != reference_secondary.as_slice();
        self.primary_mismatches += usize::from(primary_differs);
        self.secondary_mismatches += usize::from(secondary_differs);
        if (primary_differs || secondary_differs) && self.examples.len() < EXAMPLE_LIMIT {
            self.examples.push(format!(
                "{:?}: C={}/{} rust={}/{}",
                String::from_utf8_lossy(token),
                String::from_utf8_lossy(&reference_primary),
                String::from_utf8_lossy(&reference_secondary),
                ours.primary,
                ours.secondary
            ));
        }
    }

    fn report(&self, name: &str) {
        println!(
            "{name}\t{}\t{}\t{}\t{}",
            self.tokens, self.not_ascii, self.primary_mismatches, self.secondary_mismatches
        );
        for example in &self.examples {
            println!("    {example}");
        }
    }
}

fn words_of(path: &str) -> Vec<String> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    String::from_utf8_lossy(&bytes)
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_string)
        .collect()
}

/// Every string of exactly `length` bytes over `alphabet`.
fn every_string(alphabet: &[u8], length: usize, tally: &mut Tally) {
    let mut indexes = vec![0usize; length];
    let mut token = vec![alphabet[0]; length];
    loop {
        tally.compare(&token);
        let mut place = 0;
        loop {
            if place == length {
                return;
            }
            indexes[place] += 1;
            if indexes[place] < alphabet.len() {
                token[place] = alphabet[indexes[place]];
                break;
            }
            indexes[place] = 0;
            token[place] = alphabet[0];
            place += 1;
        }
    }
}

/// `named_files`: `name=path[,path...]`, one corpus each.
pub fn run(named_files: &[String]) {
    println!("corpus\ttokens\tnot ASCII\tprimary mismatches\tsecondary mismatches");
    let mut total = Tally::default();
    let mut finish = |name: &str, tally: Tally| {
        tally.report(name);
        total.tokens += tally.tokens;
        total.not_ascii += tally.not_ascii;
        total.primary_mismatches += tally.primary_mismatches;
        total.secondary_mismatches += tally.secondary_mismatches;
    };

    for named in named_files {
        let (name, paths) = named.split_once('=').expect("name=path[,path...]");
        let mut words = BTreeSet::new();
        for path in paths.split(',') {
            for word in words_of(path) {
                // As indexed (lowercased), as written, and uppercased: the encoder
                // uppercases ASCII itself, and a token can reach it without lowercasing.
                words.insert(word.to_lowercase());
                words.insert(word.to_uppercase());
                words.insert(word);
            }
        }
        let mut tally = Tally::default();
        for word in &words {
            if !word.contains('\0') {
                tally.compare(word.as_bytes());
            }
        }
        finish(name, tally);
    }

    // Exhaustive short strings: letters with a space, a digit and an apostrophe.
    let mut tally = Tally::default();
    let letters_and_marks: Vec<u8> = (b'a'..=b'z').chain(*b" 7'").collect();
    for length in 0..=4 {
        every_string(&letters_and_marks, length, &mut tally);
    }
    finish("every string of 0 to 4 over a-z, space, 7, '", tally);
    let mut tally = Tally::default();
    let letters: Vec<u8> = (b'a'..=b'z').collect();
    every_string(&letters, 5, &mut tally);
    finish("every string of 5 over a-z", tally);
    let mut tally = Tally::default();
    let every_byte: Vec<u8> = (1..=255).collect();
    for length in 1..=2 {
        every_string(&every_byte, length, &mut tally);
    }
    finish("every string of 1 or 2 bytes, 0x01 to 0xFF", tally);

    let mut generator = RandomGenerator::new(0x2545_F491_4F6C_DD1D);
    let alphabets: [(&str, String, usize, usize); 9] = [
        ("random a-z", ('a'..='z').collect(), 12, 3_000_000),
        ("random a-z, longer", ('a'..='z').collect(), 40, 500_000),
        (
            "random letters the rules name",
            "acdeghijklmnorstuwxyzbp".chars().collect(),
            14,
            3_000_000,
        ),
        ("random a-z, A-Z", ('a'..='z').chain('A'..='Z').collect(), 12, 1_000_000),
        (
            "random a-z, digits, _ and space",
            ('a'..='z').chain('0'..='9').chain("_ ".chars()).collect(),
            12,
            2_000_000,
        ),
        (
            "random a-z and accented Latin",
            ('a'..='z').chain("éèêëàâäáãåçñóòôöõúùûüíìîïýÿßøæœşğıİčšžřůłńśźż".chars()).collect(),
            12,
            2_000_000,
        ),
        (
            "random a-z and other scripts",
            ('a'..='z')
                .chain("αβγδεζηθλμπρσςωабвгдежзийклмнопрстуфхцчшщъыьэюяאבגדהוזחטיכלמנסעפצקרשתابتثجحخدذرزسشصضطظعغفقكلمنهويकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह中文日本語한국어😀🙂".chars())
                .collect(),
            12,
            2_000_000,
        ),
        (
            "random a-z with punctuation a token can keep",
            ('a'..='z').chain("_\u{2019}\u{00b7}\u{00a0}\u{00ad}".chars()).collect(),
            12,
            1_000_000,
        ),
        ("random a-z with escaped separators kept", ('a'..='z').chain(" -.'&/".chars()).collect(), 14, 1_000_000),
    ];
    for (name, alphabet, maximum_length, count) in alphabets {
        let alphabet: Vec<char> = alphabet.chars().collect();
        let mut tally = Tally::default();
        for _ in 0..count {
            tally.compare(generator.token(&alphabet, maximum_length).as_bytes());
        }
        finish(name, tally);
    }

    // Arbitrary bytes, not UTF-8: the encoder takes bytes. NUL ends a C string, so it
    // is left out here; the no-panic test covers it.
    let mut tally = Tally::default();
    for _ in 0..2_000_000 {
        let length = 1 + generator.below(16);
        let token: Vec<u8> = (0..length)
            .map(|_| {
                if generator.below(3) == 0 {
                    1 + generator.below(255) as u8
                } else {
                    b'a' + generator.below(26) as u8
                }
            })
            .collect();
        tally.compare(&token);
    }
    finish("random bytes 0x01 to 0xFF mixed with a-z", tally);

    total.report("TOTAL");
}

#[cfg(test)]
mod tests {
    use crate::double_metaphone::double_metaphone;
    use crate::random::RandomGenerator;

    /// No byte sequence makes the encoder panic, and no code is longer than four bytes.
    #[test]
    fn never_panics_on_any_bytes() {
        let check = |token: &[u8]| {
            let codes = double_metaphone(token);
            assert!(codes.primary.len() <= 4 && codes.secondary.len() <= 4, "{token:?}");
            assert!(codes.primary.is_ascii() && codes.secondary.is_ascii());
        };
        check(b"");
        for first in 0..=255u8 {
            check(&[first]);
            for second in 0..=255u8 {
                check(&[first, second]);
            }
        }
        let mut generator = RandomGenerator::new(0xDEAD_BEEF_CAFE_F00D);
        let rule_letters = b"ACDEGHIJKLMNORSTUWXYZBPacghsz '\0\x80\xc3\xa9\xff7";
        for round in 0..3_000_000 {
            let length = generator.below(if round % 100 == 0 { 300 } else { 20 });
            let token: Vec<u8> = (0..length)
                .map(|_| match generator.below(4) {
                    0 => generator.below(256) as u8,
                    _ => rule_letters[generator.below(rule_letters.len())],
                })
                .collect();
            check(&token);
        }
    }

    /// Every valid UTF-8 string is bytes, so this is implied; it is here to name the
    /// inputs that crash `rphonetic`.
    #[test]
    fn never_panics_on_accented_words() {
        for word in ["gómez", "señor", "zoë", "garcía", "café", "résumé", "GÓMEZ", "İstanbul", "日本語", "😀"] {
            let _ = double_metaphone(word.as_bytes());
        }
        let mut generator = RandomGenerator::new(7);
        for _ in 0..500_000 {
            let length = generator.below(12);
            let word: String = (0..length)
                .filter_map(|_| char::from_u32(generator.below(0x11_0000) as u32))
                .collect();
            let _ = double_metaphone(word.as_bytes());
        }
    }
}
