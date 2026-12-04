//! Lowercasing as RediSearch does it: one character at a time, with libnu's tables,
//! which are Unicode 9.0.
//!
//! Rust's `char::to_lowercase` gives the same mapping for every scalar value except the
//! capital letters Unicode added after 9.0, which libnu leaves unchanged. The list
//! below is the difference, found by running both over all of Unicode
//! (`analyser-parity lowercase`, rustc 1.98.1 at the time); it is not copied from libnu.
//! It depends on the Unicode version of the Rust standard library: a newer compiler can
//! add mappings, so production code needs its own Unicode 9.0 table or this check in CI.
//!
//! The mapping is per character, with no context: a final capital sigma becomes `σ`,
//! not `ς` (which `str::to_lowercase` would give).

/// Inclusive ranges of characters Rust lowercases and RediSearch does not.
const NOT_LOWERCASED_BY_REDISEARCH: &[(u32, u32)] = &[
    (0x1C89, 0x1C89),
    (0x1C90, 0x1CBA),
    (0x1CBD, 0x1CBF),
    (0x2C2F, 0x2C2F),
    (0xA7B8, 0xA7B8),
    (0xA7BA, 0xA7BA),
    (0xA7BC, 0xA7BC),
    (0xA7BE, 0xA7BE),
    (0xA7C0, 0xA7C0),
    (0xA7C2, 0xA7C2),
    (0xA7C4, 0xA7C7),
    (0xA7C9, 0xA7C9),
    (0xA7CB, 0xA7CC),
    (0xA7CE, 0xA7CE),
    (0xA7D0, 0xA7D0),
    (0xA7D2, 0xA7D2),
    (0xA7D4, 0xA7D4),
    (0xA7D6, 0xA7D6),
    (0xA7D8, 0xA7D8),
    (0xA7DA, 0xA7DA),
    (0xA7DC, 0xA7DC),
    (0xA7F5, 0xA7F5),
    (0x10570, 0x1057A),
    (0x1057C, 0x1058A),
    (0x1058C, 0x10592),
    (0x10594, 0x10595),
    (0x10D50, 0x10D65),
    (0x16E40, 0x16E5F),
    (0x16EA0, 0x16EB8),
];

fn is_left_unchanged(character: char) -> bool {
    let scalar = character as u32;
    scalar >= NOT_LOWERCASED_BY_REDISEARCH[0].0
        && NOT_LOWERCASED_BY_REDISEARCH
            .iter()
            .any(|&(first, last)| (first..=last).contains(&scalar))
}

/// Appends the lowercase form of `character` to `out`.
pub fn push_lowercase(character: char, out: &mut String) {
    if character.is_ascii() {
        out.push(character.to_ascii_lowercase());
    } else if is_left_unchanged(character) {
        out.push(character);
    } else {
        out.extend(character.to_lowercase());
    }
}
