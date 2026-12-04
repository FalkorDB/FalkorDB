//! Double Metaphone over the bytes of a token, producing the code RediSearch stores.
//!
//! Derived from the Double Metaphone encoder of `verbora-phonetics` 0.2.0
//! (<https://github.com/addlayerio/verbora>), MIT, Copyright (c) 2026 Verbora
//! contributors; the licence text is in `licences/verbora-phonetics-MIT.txt`.
//!
//! What changed from that encoder: it reads only `A`-`Z` and drops everything else
//! before encoding. RediSearch encodes the token's bytes as they are: every byte takes
//! up a position, ASCII letters are uppercased, and a byte that is not a letter (a
//! digit, `_`, each byte of a non-ASCII character) matches no rule. A word therefore
//! does not "start" with its first letter when a digit comes first, and `é` separates
//! its neighbours by two positions. This encoder keeps every byte for that reason.
//!
//! The behaviour was fixed by differential testing against RediSearch's encoder run as
//! a black box (see `phonetic_comparison.rs`); that C source was not read or translated in this spike.

/// Both codes stop growing at this length.
const MAXIMUM_CODE_LENGTH: usize = 4;

/// The rules look at most this far past the end of the token and see spaces there.
const PADDING_LENGTH: usize = 4;

/// The two codes of one token. RediSearch indexes and queries only `primary`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DoubleMetaphoneCodes {
    pub primary: String,
    pub secondary: String,
}

/// Encodes `token`. Total: any byte sequence gives a result, and nothing is sliced by
/// character, so no input can panic.
#[must_use]
pub fn double_metaphone(token: &[u8]) -> DoubleMetaphoneCodes {
    let uppercased: Vec<u8> = token.iter().map(u8::to_ascii_uppercase).collect();
    Encoder::new(&uppercased).run()
}

/// The single left-to-right pass.
struct Encoder<'token> {
    /// The token's bytes, ASCII letters uppercased.
    word: &'token [u8],
    primary: String,
    secondary: String,
    /// True when the token contains `W`, `K` or `CZ`.
    slavo_germanic: bool,
    position: usize,
}

impl<'token> Encoder<'token> {
    fn new(word: &'token [u8]) -> Self {
        let slavo_germanic = word.iter().any(|&byte| byte == b'W' || byte == b'K')
            || word.windows(2).any(|pair| pair == b"CZ");
        Self {
            word,
            primary: String::with_capacity(MAXIMUM_CODE_LENGTH + 2),
            secondary: String::with_capacity(MAXIMUM_CODE_LENGTH + 2),
            slavo_germanic,
            position: 0,
        }
    }

    // -- reading the token ---------------------------------------------------

    /// The byte at `index`: a space in the padding after the end, nothing before the
    /// start or past the padding.
    fn byte_at(&self, index: isize) -> Option<u8> {
        let index = usize::try_from(index).ok()?;
        if index < self.word.len() {
            Some(self.word[index])
        } else if index < self.word.len() + PADDING_LENGTH {
            Some(b' ')
        } else {
            None
        }
    }

    /// Whether the `length` bytes starting at `index` equal one of `candidates`.
    fn matches_at(&self, index: isize, length: usize, candidates: &[&[u8]]) -> bool {
        if index < 0 {
            return false;
        }
        candidates.iter().any(|candidate| {
            candidate.len() == length
                && candidate
                    .iter()
                    .enumerate()
                    .all(|(offset, &byte)| self.byte_at(index + offset as isize) == Some(byte))
        })
    }

    /// Whether the byte at `index` is any of `bytes`.
    fn is_one_of(&self, index: isize, bytes: &[u8]) -> bool {
        self.byte_at(index).is_some_and(|byte| bytes.contains(&byte))
    }

    fn is_byte(&self, index: isize, byte: u8) -> bool {
        self.byte_at(index) == Some(byte)
    }

    /// `A E I O U Y`.
    fn is_vowel(&self, index: isize) -> bool {
        self.is_one_of(index, b"AEIOUY")
    }

    fn current(&self) -> isize {
        self.position as isize
    }

    fn last_index(&self) -> isize {
        self.word.len() as isize - 1
    }

    fn is_at_last_byte(&self) -> bool {
        self.current() == self.last_index()
    }

    // -- writing the codes ---------------------------------------------------

    fn add(&mut self, both: &str) {
        self.primary.push_str(both);
        self.secondary.push_str(both);
    }

    fn add_split(&mut self, primary: &str, secondary: &str) {
        self.primary.push_str(primary);
        self.secondary.push_str(secondary);
    }

    fn run(mut self) -> DoubleMetaphoneCodes {
        // Silent first letter.
        if self.matches_at(0, 2, &[b"GN", b"KN", b"PN", b"WR", b"PS"]) {
            self.position = 1;
        }
        // Initial X is pronounced Z, which maps to S ("Xavier").
        if self.is_byte(0, b'X') {
            self.add("S");
            self.position = 1;
        }

        while self.position < self.word.len()
            && (self.primary.len() < MAXIMUM_CODE_LENGTH
                || self.secondary.len() < MAXIMUM_CODE_LENGTH)
        {
            self.step();
        }

        self.primary.truncate(MAXIMUM_CODE_LENGTH);
        self.secondary.truncate(MAXIMUM_CODE_LENGTH);
        DoubleMetaphoneCodes { primary: self.primary, secondary: self.secondary }
    }

    fn skip_one_or_two_if_doubled(&mut self, doubled: u8) {
        self.position += if self.is_byte(self.current() + 1, doubled) { 2 } else { 1 };
    }

    fn step(&mut self) {
        match self.word[self.position] {
            b'A' | b'E' | b'I' | b'O' | b'U' | b'Y' => {
                // A vowel at the very first position is `A`; every other vowel is silent.
                if self.position == 0 {
                    self.add("A");
                }
                self.position += 1;
            }
            b'B' => {
                self.add("P");
                self.skip_one_or_two_if_doubled(b'B');
            }
            b'C' => self.letter_c(),
            b'D' => self.letter_d(),
            b'F' => {
                self.add("F");
                self.skip_one_or_two_if_doubled(b'F');
            }
            b'G' => self.letter_g(),
            b'H' => {
                // Kept only at the start before a vowel, or between vowels.
                if (self.position == 0 || self.is_vowel(self.current() - 1))
                    && self.is_vowel(self.current() + 1)
                {
                    self.add("H");
                    self.position += 2;
                } else {
                    self.position += 1;
                }
            }
            b'J' => self.letter_j(),
            b'K' => {
                self.add("K");
                self.skip_one_or_two_if_doubled(b'K');
            }
            b'L' => self.letter_l(),
            b'M' => self.letter_m(),
            b'N' => {
                self.add("N");
                self.skip_one_or_two_if_doubled(b'N');
            }
            b'P' => {
                if self.is_byte(self.current() + 1, b'H') {
                    self.add("F");
                    self.position += 2;
                } else {
                    self.add("P");
                    // "campbell", "raspberry".
                    self.position +=
                        if self.is_one_of(self.current() + 1, b"PB") { 2 } else { 1 };
                }
            }
            b'Q' => {
                self.add("K");
                self.skip_one_or_two_if_doubled(b'Q');
            }
            b'R' => self.letter_r(),
            b'S' => self.letter_s(),
            b'T' => self.letter_t(),
            b'V' => {
                self.add("F");
                self.skip_one_or_two_if_doubled(b'V');
            }
            b'W' => self.letter_w(),
            b'X' => self.letter_x(),
            b'Z' => self.letter_z(),
            // A space, a digit, punctuation, a byte of a non-ASCII character: it holds
            // its position and produces nothing.
            _ => self.position += 1,
        }
    }

    fn letter_c(&mut self) {
        let here = self.current();

        // Germanic "-ACH-", as in "Bach", but not "Bacher", "Macher".
        if self.position > 1
            && !self.is_vowel(here - 2)
            && self.matches_at(here - 1, 3, &[b"ACH"])
            && !self.is_byte(here + 2, b'I')
            && (!self.is_byte(here + 2, b'E')
                || self.matches_at(here - 2, 6, &[b"BACHER", b"MACHER"]))
        {
            self.add("K");
            self.position += 2;
            return;
        }
        // "Caesar".
        if self.position == 0 && self.matches_at(here, 6, &[b"CAESAR"]) {
            self.add("S");
            self.position += 2;
            return;
        }
        // Italian "chianti".
        if self.matches_at(here, 4, &[b"CHIA"]) {
            self.add("K");
            self.position += 2;
            return;
        }
        if self.matches_at(here, 2, &[b"CH"]) {
            // "Michael".
            if self.position > 0 && self.matches_at(here, 4, &[b"CHAE"]) {
                self.add_split("K", "X");
                self.position += 2;
                return;
            }
            // Greek roots: "chemistry", "chorus", but not "chore".
            if self.position == 0
                && (self.matches_at(here + 1, 5, &[b"HARAC", b"HARIS"])
                    || self.matches_at(here + 1, 3, &[b"HOR", b"HYM", b"HIA", b"HEM"]))
                && !self.matches_at(0, 5, &[b"CHORE"])
            {
                self.add("K");
                self.position += 2;
                return;
            }
            // Germanic or Greek "ch" read as "kh".
            if self.matches_at(0, 4, &[b"VAN ", b"VON "])
                || self.matches_at(0, 3, &[b"SCH"])
                || self.matches_at(here - 2, 6, &[b"ORCHES", b"ARCHIT", b"ORCHID"])
                || self.is_one_of(here + 2, b"TS")
                || ((self.is_one_of(here - 1, b"AOUE") || self.position == 0)
                    && self.is_one_of(here + 2, b"LRNMBHFVW "))
            {
                self.add("K");
            } else if self.position > 0 {
                if self.matches_at(0, 2, &[b"MC"]) {
                    // "McHugh".
                    self.add("K");
                } else {
                    self.add_split("X", "K");
                }
            } else {
                self.add("X");
            }
            self.position += 2;
            return;
        }
        // "Czerny", but not the Polish "-wicz" ending.
        if self.matches_at(here, 2, &[b"CZ"]) && !self.matches_at(here - 2, 4, &[b"WICZ"]) {
            self.add_split("S", "X");
            self.position += 2;
            return;
        }
        // "focaccia".
        if self.matches_at(here + 1, 3, &[b"CIA"]) {
            self.add("X");
            self.position += 3;
            return;
        }
        // Double C, except in "McClellan".
        if self.matches_at(here, 2, &[b"CC"]) && !(self.position == 1 && self.is_byte(0, b'M')) {
            // "bellocchio", but not "bacchus".
            if self.is_one_of(here + 2, b"IEH") && !self.matches_at(here + 2, 2, &[b"HU"]) {
                if (self.position == 1 && self.is_byte(here - 1, b'A'))
                    || self.matches_at(here - 1, 5, &[b"UCCEE", b"UCCES"])
                {
                    // "accident", "accede", "succeed".
                    self.add("KS");
                } else {
                    // "bacci", "bertucci", other Italian.
                    self.add("X");
                }
                self.position += 3;
            } else {
                self.add("K");
                self.position += 2;
            }
            return;
        }
        if self.matches_at(here, 2, &[b"CK", b"CG", b"CQ"]) {
            self.add("K");
            self.position += 2;
            return;
        }
        if self.matches_at(here, 2, &[b"CI", b"CE", b"CY"]) {
            // Italian or English.
            if self.matches_at(here, 3, &[b"CIO", b"CIE", b"CIA"]) {
                self.add_split("S", "X");
            } else {
                self.add("S");
            }
            self.position += 2;
            return;
        }

        self.add("K");
        if self.matches_at(here + 1, 2, &[b" C", b" Q", b" G"]) {
            // "Mac Caffrey", "Mac Gregor".
            self.position += 3;
        } else if self.is_one_of(here + 1, b"CKQ")
            && !self.matches_at(here + 1, 2, &[b"CE", b"CI"])
        {
            self.position += 2;
        } else {
            self.position += 1;
        }
    }

    fn letter_d(&mut self) {
        let here = self.current();
        if self.matches_at(here, 2, &[b"DG"]) {
            if self.is_one_of(here + 2, b"IEY") {
                // "edge".
                self.add("J");
                self.position += 3;
            } else {
                // "Edgar".
                self.add("TK");
                self.position += 2;
            }
            return;
        }
        self.add("T");
        self.position += if self.matches_at(here, 2, &[b"DT", b"DD"]) { 2 } else { 1 };
    }

    fn letter_g(&mut self) {
        let here = self.current();
        if self.is_byte(here + 1, b'H') {
            if self.position > 0 && !self.is_vowel(here - 1) {
                self.add("K");
                self.position += 2;
                return;
            }
            if self.position == 0 {
                // "Ghislane", "Ghiradelli".
                if self.is_byte(here + 2, b'I') {
                    self.add("J");
                } else {
                    self.add("K");
                }
                self.position += 2;
                return;
            }
            // Parker's rule: "hugh", "bough".
            if (self.position > 1 && self.is_one_of(here - 2, b"BHD"))
                || (self.position > 2 && self.is_one_of(here - 3, b"BHD"))
                || (self.position > 3 && self.is_one_of(here - 4, b"BH"))
            {
                self.position += 2;
                return;
            }
            // "laugh", "McLaughlin", "cough", "gough", "rough", "tough".
            if self.position > 2
                && self.is_byte(here - 1, b'U')
                && self.is_one_of(here - 3, b"CGLRT")
            {
                self.add("F");
            } else if self.position > 0 && !self.is_byte(here - 1, b'I') {
                self.add("K");
            }
            self.position += 2;
            return;
        }
        if self.is_byte(here + 1, b'N') {
            if self.position == 1 && self.is_vowel(0) && !self.slavo_germanic {
                self.add_split("KN", "N");
            } else if !self.matches_at(here + 2, 2, &[b"EY"])
                && !self.is_byte(here + 1, b'Y')
                && !self.slavo_germanic
            {
                // Not "Cagney".
                self.add_split("N", "KN");
            } else {
                self.add("KN");
            }
            self.position += 2;
            return;
        }
        // "Tagliaro".
        if self.matches_at(here + 1, 2, &[b"LI"]) && !self.slavo_germanic {
            self.add_split("KL", "L");
            self.position += 2;
            return;
        }
        // "ges-", "gep-", "gel-", "gie-" at the start.
        if self.position == 0
            && (self.is_byte(here + 1, b'Y')
                || self.matches_at(
                    here + 1,
                    2,
                    &[
                        b"ES", b"EP", b"EB", b"EL", b"EY", b"IB", b"IL", b"IN", b"IE", b"EI",
                        b"ER",
                    ],
                ))
        {
            self.add_split("K", "J");
            self.position += 2;
            return;
        }
        // "-ger-", "-gy-".
        if (self.matches_at(here + 1, 2, &[b"ER"]) || self.is_byte(here + 1, b'Y'))
            && !self.matches_at(0, 6, &[b"DANGER", b"RANGER", b"MANGER"])
            && !self.is_one_of(here - 1, b"EI")
            && !self.matches_at(here - 1, 3, &[b"RGY", b"OGY"])
        {
            self.add_split("K", "J");
            self.position += 2;
            return;
        }
        // Italian "biaggi".
        if self.is_one_of(here + 1, b"EIY") || self.matches_at(here - 1, 4, &[b"AGGI", b"OGGI"])
        {
            if self.matches_at(0, 4, &[b"VAN ", b"VON "])
                || self.matches_at(0, 3, &[b"SCH"])
                || self.matches_at(here + 1, 2, &[b"ET"])
            {
                // Germanic.
                self.add("K");
            } else if self.matches_at(here + 1, 4, &[b"IER "]) {
                // Always soft with a French ending.
                self.add("J");
            } else {
                self.add_split("J", "K");
            }
            self.position += 2;
            return;
        }
        self.add("K");
        self.skip_one_or_two_if_doubled(b'G');
    }

    fn letter_j(&mut self) {
        let here = self.current();
        // Spanish "Jose", "San Jacinto".
        if self.matches_at(here, 4, &[b"JOSE"]) || self.matches_at(0, 4, &[b"SAN "]) {
            if (self.position == 0 && self.is_byte(here + 4, b' '))
                || self.matches_at(0, 4, &[b"SAN "])
            {
                self.add("H");
            } else {
                self.add_split("J", "H");
            }
            self.position += 1;
            return;
        }
        if self.position == 0 {
            self.add_split("J", "A");
        } else if self.is_vowel(here - 1)
            && !self.slavo_germanic
            && self.is_one_of(here + 1, b"AO")
        {
            // Spanish pronunciation of "bajador".
            self.add_split("J", "H");
        } else if self.is_at_last_byte() {
            self.add_split("J", "");
        } else if !self.is_one_of(here + 1, b"LTKSNMBZ") && !self.is_one_of(here - 1, b"SKL") {
            self.add("J");
        }
        self.skip_one_or_two_if_doubled(b'J');
    }

    fn letter_l(&mut self) {
        let here = self.current();
        if self.is_byte(here + 1, b'L') {
            let last = self.last_index();
            // Spanish "cabrillo", "gallegos".
            let spanish = (here == last - 2
                && self.matches_at(here - 1, 4, &[b"ILLO", b"ILLA", b"ALLE"]))
                || ((self.matches_at(last - 1, 2, &[b"AS", b"OS"])
                    || self.is_one_of(last, b"AO"))
                    && self.matches_at(here - 1, 4, &[b"ALLE"]));
            if spanish {
                self.add_split("L", "");
                self.position += 2;
                return;
            }
            self.position += 2;
        } else {
            self.position += 1;
        }
        self.add("L");
    }

    fn letter_m(&mut self) {
        let here = self.current();
        // "-umb" as in "dumb", "thumb", and "-umber".
        let silent_b = self.matches_at(here - 1, 3, &[b"UMB"])
            && (here + 1 == self.last_index() || self.matches_at(here + 2, 2, &[b"ER"]));
        self.add("M");
        self.position += if silent_b || self.is_byte(here + 1, b'M') { 2 } else { 1 };
    }

    fn letter_r(&mut self) {
        let here = self.current();
        // French "Rogier", but not "Hochmeier".
        if self.is_at_last_byte()
            && !self.slavo_germanic
            && self.matches_at(here - 2, 2, &[b"IE"])
            && !self.matches_at(here - 4, 2, &[b"ME", b"MA"])
        {
            self.add_split("", "R");
        } else {
            self.add("R");
        }
        self.skip_one_or_two_if_doubled(b'R');
    }

    fn letter_s(&mut self) {
        let here = self.current();
        // "island", "isle", "Carlisle", "Carlysle".
        if self.matches_at(here - 1, 3, &[b"ISL", b"YSL"]) {
            self.position += 1;
            return;
        }
        if self.position == 0 && self.matches_at(here, 5, &[b"SUGAR"]) {
            self.add_split("X", "S");
            self.position += 1;
            return;
        }
        if self.matches_at(here, 2, &[b"SH"]) {
            if self.matches_at(here + 1, 4, &[b"HEIM", b"HOEK", b"HOLM", b"HOLZ"]) {
                // Germanic.
                self.add("S");
            } else {
                self.add("X");
            }
            self.position += 2;
            return;
        }
        // Italian and Armenian.
        if self.matches_at(here, 3, &[b"SIO", b"SIA"]) || self.matches_at(here, 4, &[b"SIAN"]) {
            if self.slavo_germanic {
                self.add("S");
            } else {
                self.add_split("S", "X");
            }
            self.position += 3;
            return;
        }
        // German anglicisations ("Smith"/"Schmidt", "Snider"/"Schneider") and "-sz-".
        if (self.position == 0 && self.is_one_of(here + 1, b"MNLW"))
            || self.is_byte(here + 1, b'Z')
        {
            self.add_split("S", "X");
            self.skip_one_or_two_if_doubled(b'Z');
            return;
        }
        if self.matches_at(here, 2, &[b"SC"]) {
            // Schlesinger's rule.
            if self.is_byte(here + 2, b'H') {
                if self.matches_at(here + 3, 2, &[b"OO", b"ER", b"EN", b"UY", b"ED", b"EM"]) {
                    // Dutch: "school", "schooner", "Schermerhorn", "Schenker".
                    if self.matches_at(here + 3, 2, &[b"ER", b"EN"]) {
                        self.add_split("X", "SK");
                    } else {
                        self.add("SK");
                    }
                } else if self.position == 0 && !self.is_vowel(3) && !self.is_byte(3, b'W') {
                    self.add_split("X", "S");
                } else {
                    self.add("X");
                }
                self.position += 3;
                return;
            }
            if self.is_one_of(here + 2, b"IEY") {
                self.add("S");
            } else {
                self.add("SK");
            }
            self.position += 3;
            return;
        }
        // French "Resnais", "Artois".
        if self.is_at_last_byte() && self.matches_at(here - 2, 2, &[b"AI", b"OI"]) {
            self.add_split("", "S");
        } else {
            self.add("S");
        }
        self.position += if self.is_one_of(here + 1, b"SZ") { 2 } else { 1 };
    }

    fn letter_t(&mut self) {
        let here = self.current();
        if self.matches_at(here, 4, &[b"TION"]) || self.matches_at(here, 3, &[b"TIA", b"TCH"]) {
            self.add("X");
            self.position += 3;
            return;
        }
        if self.matches_at(here, 2, &[b"TH"]) || self.matches_at(here, 3, &[b"TTH"]) {
            // "Thomas", "Thames", or Germanic.
            if self.matches_at(here + 2, 2, &[b"OM", b"AM"])
                || self.matches_at(0, 4, &[b"VAN ", b"VON "])
                || self.matches_at(0, 3, &[b"SCH"])
            {
                self.add("T");
            } else {
                self.add_split("0", "T");
            }
            self.position += 2;
            return;
        }
        self.add("T");
        self.position += if self.is_one_of(here + 1, b"TD") { 2 } else { 1 };
    }

    fn letter_w(&mut self) {
        let here = self.current();
        if self.matches_at(here, 2, &[b"WR"]) {
            self.add("R");
            self.position += 2;
            return;
        }
        if self.position == 0 && (self.is_vowel(here + 1) || self.matches_at(here, 2, &[b"WH"])) {
            if self.is_vowel(here + 1) {
                // "Wasserman" should match "Vasserman".
                self.add_split("A", "F");
            } else {
                // "Uomo" should match "Womo".
                self.add("A");
            }
        }
        // "Arnow" should match "Arnoff".
        if (self.is_at_last_byte() && self.is_vowel(here - 1))
            || self.matches_at(here - 1, 5, &[b"EWSKI", b"EWSKY", b"OWSKI", b"OWSKY"])
            || self.matches_at(0, 3, &[b"SCH"])
        {
            self.add_split("", "F");
            self.position += 1;
            return;
        }
        // Polish "Filipowicz".
        if self.matches_at(here, 4, &[b"WICZ", b"WITZ"]) {
            self.add_split("TS", "FX");
            self.position += 4;
            return;
        }
        self.position += 1;
    }

    fn letter_x(&mut self) {
        let here = self.current();
        // French "Breaux": a final X is silent after these endings.
        let silent = self.is_at_last_byte()
            && (self.matches_at(here - 3, 3, &[b"IAU", b"EAU"])
                || self.matches_at(here - 2, 2, &[b"AU", b"OU"]));
        if !silent {
            self.add("KS");
        }
        self.position += if self.is_one_of(here + 1, b"CX") { 2 } else { 1 };
    }

    fn letter_z(&mut self) {
        let here = self.current();
        // Chinese pinyin "Zhao".
        if self.is_byte(here + 1, b'H') {
            self.add("J");
            self.position += 2;
            return;
        }
        if self.matches_at(here + 1, 2, &[b"ZO", b"ZI", b"ZA"])
            || (self.slavo_germanic && self.position > 0 && !self.is_byte(here - 1, b'T'))
        {
            self.add_split("S", "TS");
        } else {
            self.add("S");
        }
        self.skip_one_or_two_if_doubled(b'Z');
    }
}
