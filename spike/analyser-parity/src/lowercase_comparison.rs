//! How RediSearch's lowercasing (libnu, Unicode 9.0 tables) differs from Rust's
//! `char::to_lowercase`, over every Unicode scalar value.
use crate::reference::reference_lowercase;

pub fn run() {
    let mut differences = 0;
    for character in (0..=0x10_FFFFu32).filter_map(char::from_u32) {
        let reference = reference_lowercase(character);
        let reference: Vec<u32> =
            if reference.is_empty() { vec![character as u32] } else { reference };
        let rust: Vec<u32> = character.to_lowercase().map(|lower| lower as u32).collect();
        if reference != rust {
            differences += 1;
            println!(
                "U+{:04X} {character:?} libnu={:04X?} rust={:04X?}",
                character as u32, reference, rust
            );
        }
    }
    println!("differences: {differences}");
}
