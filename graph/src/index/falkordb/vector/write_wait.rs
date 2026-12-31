//! The writer's wait (#4030, Design "The writer's wait"): how long a write that adds entries to a vector
//! index sleeps once it has added them, so that writes do not run far ahead of the merges.
//!
//! **The level** of an index is what the merges have left to take in once the write is published: the
//! entries of the write's version that are not in main, its own among them. Up to S no write waits
//! ([`threshold`]), and above it the wait grows with the level ([`wait_duration`]).

use std::time::Duration;

use crate::index::falkordb::falkordb_index::FalkorDbIndex;

/// The least S. Above the 4,096 entries from which P is sealed once no merge runs, so that a published
/// backlog above S has a merge coming.
const MIN_THRESHOLD: u64 = 32_768;

/// The least level at which a write waits the longest.
const MIN_CAP: u64 = 65_536;

/// The longest a write waits, for a level at the cap or above it.
const LONGEST_WAIT_NANOS: u64 = 250_000_000;

/// S for a main of `main_entries`: the highest level at which no write waits.
fn threshold(main_entries: u64) -> u64 {
    (main_entries / 20).max(MIN_THRESHOLD)
}

/// How long a write waits that brings an index to `level`, over a main of `main_entries`: nothing up to S
/// ([`threshold`]), and from there in proportion, to the longest at 10% of main or [`MIN_CAP`].
fn wait_duration(
    level: u64,
    main_entries: u64,
) -> Duration {
    let threshold = threshold(main_entries);
    let range = (main_entries / 10).max(MIN_CAP) - threshold;
    let over = level.saturating_sub(threshold).min(range);
    Duration::from_nanos(LONGEST_WAIT_NANOS * over / range)
}

impl FalkorDbIndex {
    /// How long the write whose version this is must wait now, as it has just added entries: as the
    /// built vector index with the longest [`wait_duration`] of those it added to asks for. A write waits
    /// once: nothing if it was told to before. What it adds after that, the next write waits for.
    pub fn take_write_wait(&mut self) -> Duration {
        if self.write_waited {
            return Duration::ZERO;
        }
        let built = (self.vector_indexes.values()).filter(|entry| !entry.is_building());
        let written = built.filter(|entry| entry.index.own_entries() > 0);
        let waits = written.map(|entry| {
            let index = &entry.index;
            wait_duration(index.entries_not_in_main(), index.main.entry_count())
        });
        let longest = waits.max().unwrap_or_default();
        self.write_waited = !longest.is_zero();
        longest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constraint 4: no wait up to S, then in proportion, and the longest from the cap on. S is 32,768
    /// and the cap 65,536 up to a main of 655,360, and 5% and 10% of main above that.
    #[test]
    fn a_wait_grows_from_s_to_the_cap() {
        const LONGEST: Duration = Duration::from_millis(250);
        for (main_entries, s, cap) in [
            (0, 32_768, 65_536),
            (655_360, 32_768, 65_536),
            (655_379, 32_768, 65_537),
            (655_380, 32_769, 65_538),
            (1_000_000, 50_000, 100_000),
        ] {
            let of = |level| wait_duration(level, main_entries);
            for level in [0, s - 1, s] {
                assert_eq!(of(level), Duration::ZERO, "main {main_entries}, {level}");
            }
            for level in [cap, cap + 1, u64::MAX] {
                assert_eq!(of(level), LONGEST, "main {main_entries}, {level}");
            }
            for over in [1, 2, (cap - s) / 2, cap - s - 1] {
                let share = Duration::from_nanos(over * 250_000_000 / (cap - s));
                assert_eq!(of(s + over), share, "main {main_entries}, S + {over}");
                assert!(!share.is_zero() && share < LONGEST);
            }
        }
        assert_eq!(wait_duration(49_152, 0), LONGEST / 2);
    }
}
