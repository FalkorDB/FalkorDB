//! What a column's read yields: the matching entity ids, lazily, from whichever of its kinds' trees
//! the predicate selects ([`DocIter`]), and the union of several such streams ([`DistinctIter`]).

use rustc_hash::FxHashSet;

use super::data_structures::cow_btree::StrRanges;
use super::numeric::{TreeIter, UnionIter, WindowIter};

/// Lazy iterator of matching entity ids.
///
/// `One` is a single cursor over a contiguous key range. `Many` chains several — the shape an
/// `IN [...]` union takes, one cursor per distinct member. An enum rather than a boxed trait
/// object because the scan op already boxes the result once; a second layer of dynamic dispatch
/// per id would be pure overhead.
///
/// The chain is *not* merged into id order. Order is deliberately unspecified here: Cypher
/// guarantees none without `ORDER BY`, and a merge would cost a comparison per id and force every
/// branch to stay live. Nothing downstream may assume sortedness.
pub enum DocIter {
    One(TreeIter),
    Many(UnionIter),
    /// A cursor per key window, chained: a geo cell cover.
    Windows(WindowIter),
    /// An already-materialised doc set — an intersection, which cannot be produced lazily from
    /// value-ordered streams. Distinct by construction.
    Set(std::collections::hash_set::IntoIter<u64>),
    /// Several streams chained: a union across columns, where a doc may satisfy several members
    /// and is yielded once (a set of the docs yielded so far is kept), or the kinds of one
    /// column, whose streams share no doc and keep nothing ([`DistinctIter::disjoint`]).
    Distinct(DistinctIter),
    /// A tag tree's key ranges, one cursor after another ([`StrRanges`]). Boxed: inline it is the
    /// largest variant, and the size it adds to every `DocIter` measurably slows numeric scans.
    Strings(Box<StrRanges>),
}

impl Iterator for DocIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        match self {
            Self::One(it) => it.next(),
            Self::Many(it) => it.next(),
            Self::Windows(it) => it.next(),
            Self::Set(it) => it.next(),
            Self::Distinct(it) => it.next(),
            Self::Strings(it) => it.next(),
        }
    }
}

/// Doc streams read one after another, each doc yielded once.
///
/// **Lazy**: a stream is read only once the ones before it are exhausted, so a `LIMIT` stops the
/// union early. Unless the streams are known to be disjoint ([`DistinctIter::disjoint`]), a set
/// holds the docs yielded so far, which is what deduplication needs — a doc matching several
/// members is one row in Cypher — and nothing it has not yielded.
pub struct DistinctIter {
    streams: std::vec::IntoIter<DocIter>,
    current: Option<Box<DocIter>>,
    seen: FxHashSet<u64>,
    /// Whether a doc is remembered and skipped when a later stream repeats it.
    dedupe: bool,
}

impl DistinctIter {
    /// A union of `streams`, read in order.
    #[must_use]
    pub(super) fn new(streams: Vec<DocIter>) -> Self {
        Self {
            streams: streams.into_iter(),
            current: None,
            seen: FxHashSet::default(),
            dedupe: true,
        }
    }

    /// `streams` read in order and known to hold no doc in common: chained, with nothing retained.
    #[must_use]
    pub(super) fn disjoint(streams: Vec<DocIter>) -> Self {
        Self {
            dedupe: false,
            ..Self::new(streams)
        }
    }
}

impl Iterator for DistinctIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        loop {
            if let Some(current) = self.current.as_mut() {
                for doc in current.by_ref() {
                    if !self.dedupe || self.seen.insert(doc) {
                        return Some(doc);
                    }
                }
            }
            // Current stream exhausted (or not started): move to the next one.
            self.current = Some(Box::new(self.streams.next()?));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A union across columns reads its streams one after another and yields each doc once,
    /// holding only what it has yielded: `LIMIT 1` reads one row of the first stream.
    #[test]
    fn a_distinct_union_is_lazy_and_dedups() {
        let set = |ids: &[u64]| {
            DocIter::Set(
                ids.iter()
                    .copied()
                    .collect::<std::collections::HashSet<_>>()
                    .into_iter(),
            )
        };
        let mut u = DistinctIter::new(vec![set(&[1]), set(&[1, 2]), set(&[3])]);
        assert_eq!(u.next(), Some(1));
        assert_eq!(u.streams.len(), 2, "the later streams are untouched");
        let mut rest: Vec<u64> = u.collect();
        rest.sort_unstable();
        assert_eq!(rest, vec![2, 3], "1 is not yielded twice");
    }
}
