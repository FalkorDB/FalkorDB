//! A small deterministic generator, so every run sees the same random tokens.

pub struct RandomGenerator(u64);

impl RandomGenerator {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// A token of 1 to `maximum_length` characters drawn from `alphabet`.
    pub fn token(&mut self, alphabet: &[char], maximum_length: usize) -> String {
        let length = 1 + self.below(maximum_length);
        (0..length).map(|_| alphabet[self.below(alphabet.len())]).collect()
    }
}
