// Many tests drive `insert`/`remove` (now `#[must_use]` for their exact-count
// bool) purely for their side effect and assert on the tree afterwards.
#![allow(unused_must_use)]

use super::*;
use arcstr::ArcStr;
use std::collections::BTreeSet;

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sorted doc ids the tree yields for `[lo, hi]`.
fn tree_range<const LEAF_MAX: usize, const BRANCH_MAX: usize, const DOC_BYTES: usize>(
    t: &CowBTree<LEAF_MAX, BRANCH_MAX, DOC_BYTES>,
    lo: u64,
    hi: u64,
) -> Vec<u64> {
    let mut v: Vec<u64> = t.range(lo, hi).collect();
    v.sort_unstable();
    v
}
/// The same, computed from a reference set of `(key, doc)`.
fn ref_range(
    s: &BTreeSet<(u64, u64)>,
    lo: u64,
    hi: u64,
) -> Vec<u64> {
    let mut v: Vec<u64> = s.range((lo, 0)..=(hi, u64::MAX)).map(|&(_, d)| d).collect();
    v.sort_unstable();
    v
}

/// The full `(key, doc)` multiset the tree stores, decoded straight from the leaf bytes (so it verifies
/// the *value* column, not just docs — a full-range cursor scan skips key reads on interior leaves).
/// Generic over `LEAF_MAX` so the const-generic parity test can drive a non-default leaf size through it.
fn tree_pairs<const LEAF_MAX: usize, const BRANCH_MAX: usize, const DOC_BYTES: usize>(
    t: &CowBTree<LEAF_MAX, BRANCH_MAX, DOC_BYTES>
) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = t
        .leaves()
        .into_iter()
        .flat_map(|(fmt, bytes)| Leaf::<LEAF_MAX, DOC_BYTES>::from_parts(fmt, bytes).to_pairs())
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn empty_and_single() {
    let mut t = CowBTree::<256, 256>::new();
    assert!(t.is_empty());
    assert_eq!(t.point(5).count(), 0);
    t.insert(5, 50);
    assert_eq!(t.len(), 1);
    assert_eq!(t.point(5).collect::<Vec<_>>(), vec![50]);
    assert_eq!(t.point(6).count(), 0);
}

/// `first_doc(k)` must equal the smallest doc for `k` in the `BTreeSet` oracle
/// (independent of the cursor, so a shared bug can't hide both), and also agree
/// with the range cursor — for every present key plus its absent neighbours and
/// the `u64::MAX` sentinel. Shared across the format-specific tests so the cheap
/// representative-edge lookup is exercised on AoS, Compact, and CompactIndexed
/// leaves at both doc widths.
fn assert_first_doc_matches<const L: usize, const B: usize, const D: usize>(
    t: &CowBTree<L, B, D>,
    r: &BTreeSet<(u64, u64)>,
) {
    let ref_first = |k: u64| r.range((k, 0)..=(k, u64::MAX)).next().map(|&(_, d)| d);
    let keys: BTreeSet<u64> = r.iter().map(|&(k, _)| k).collect();
    for &k in &keys {
        assert_eq!(t.first_doc(k), ref_first(k), "first_doc({k}) vs oracle");
        assert_eq!(
            t.first_doc(k),
            t.point(k).next(),
            "first_doc({k}) vs cursor"
        );
        // Both neighbours wrap: `k + 1` panics in debug builds the moment a caller
        // puts `u64::MAX` in the oracle, which `first_doc_handles_max_key` does.
        for kk in [k.wrapping_sub(1), k.wrapping_add(1)] {
            if !keys.contains(&kk) {
                assert_eq!(
                    t.first_doc(kk),
                    ref_first(kk),
                    "first_doc({kk}) absent vs oracle"
                );
            }
        }
    }
    assert_eq!(
        t.first_doc(u64::MAX),
        ref_first(u64::MAX),
        "first_doc(u64::MAX)"
    );
}

/// `u64::MAX` as a **present** key, not just the absent sentinel every other caller probes. The
/// maximum key has no upper neighbour, so deriving one has to wrap — this is the case that would
/// have tripped `assert_first_doc_matches`'s neighbour probe. Covers it both as a lone entry and
/// sharing its key with a second doc, so the "smallest doc under this key" path runs at the very
/// top of the tree.
#[test]
fn first_doc_handles_max_key() {
    let mut t = CowBTree::<4, 4, 8>::new();
    let mut r = BTreeSet::new();
    for (k, d) in [
        (0u64, 0u64),
        (1, 1),
        (2, 2),
        (7, 7),
        (u64::MAX - 1, 5),
        (u64::MAX, 9),
        (u64::MAX, 3),
    ] {
        assert!(t.insert(k, d), "fresh tuple ({k}, {d}) should be new");
        r.insert((k, d));
    }
    assert!(
        t.leaves().len() > 1,
        "test needs a branch root to exercise the descent, not a single leaf"
    );
    check_invariants(&t, true);
    assert_first_doc_matches(&t, &r);
    assert_eq!(
        t.first_doc(u64::MAX),
        Some(3),
        "smallest doc under the max key"
    );
}

/// A branch separator is a *routing* boundary, not a live `min(right child)`. Remove a child's
/// minimum without underflowing it and the separator keeps naming the removed tuple — so a lookup
/// that reads a doc straight out of the separator returns an entry that is no longer in the tree.
///
/// Two full leaves, separator `(1, 1)`. Removing `(1, 1)` leaves the right leaf with three entries,
/// which is above `min_fill`, so nothing rebalances and nothing rewrites the separator.
#[test]
fn first_doc_does_not_return_a_removed_separator() {
    let mut t = CowBTree::<4, 4, 8>::from_sorted(&[
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
    ]);
    assert_eq!(t.first_doc(1), Some(1));

    t.remove(1, 1);
    assert_eq!(
        t.first_doc(1),
        Some(2),
        "first_doc must not hand back the doc named by a stale separator"
    );
    assert_eq!(t.first_doc(1), t.point(1).next(), "vs the cursor");
    assert!(t.contains_key(1));

    // And the same key going empty must report absent, not the last separator standing.
    for doc in [2, 3, 4] {
        t.remove(1, doc);
    }
    assert_eq!(t.first_doc(1), None);
    assert!(!t.contains_key(1));
}

#[test]
fn first_doc_matches_reference_across_configs() {
    // Empty + single-entry edge cases.
    assert_first_doc_matches(&CowBTree::<4, 4, 8>::new(), &BTreeSet::new());
    let mut one = CowBTree::<4, 4, 4>::new();
    one.insert(7, 42);
    assert_first_doc_matches(&one, &std::iter::once((7u64, 42u64)).collect());

    // Small fan-out => deep trees with many leaf/branch boundaries; heavy key
    // collisions => multi-doc keys; docs strictly > 0 to exercise the case where
    // a key's first entry is the min of a child (the boundary path a naive
    // stackless descent gets wrong). Both doc widths (incl. the store's u32).
    for seed in 0..10u64 {
        let mut z = seed.wrapping_add(1);
        let mut pairs = Vec::new();
        for _ in 0..600 {
            z = splitmix(z);
            let k = z % 80;
            z = splitmix(z);
            let d = (z % 400) + 1;
            pairs.push((k, d));
        }
        let mut r: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut t8 = CowBTree::<4, 4, 8>::new();
        let mut t4 = CowBTree::<4, 4, 4>::new();
        for &(k, d) in &pairs {
            t8.insert(k, d);
            t4.insert(k, d);
            r.insert((k, d));
        }
        assert_first_doc_matches(&t8, &r);
        assert_first_doc_matches(&t4, &r);
    }
}

#[test]
fn insert_split_parity() {
    // enough inserts to force several levels of splits
    let n = 5_000u64;
    let mut t = CowBTree::<256, 256>::new();
    let mut reference = BTreeSet::new();
    for q in 0..n {
        let k = splitmix(q) % 1000; // duplicate keys (multiple docs per key)
        t.insert(k, q);
        reference.insert((k, q));
    }
    assert_eq!(t.len(), reference.len());
    for k in 0..1000u64 {
        assert_eq!(
            tree_range(&t, k, k),
            ref_range(&reference, k, k),
            "point {k}"
        );
    }
    for q in 0..200u64 {
        let lo = splitmix(q ^ 1) % 1000;
        let hi = (lo + 50).min(999);
        assert_eq!(
            tree_range(&t, lo, hi),
            ref_range(&reference, lo, hi),
            "range [{lo},{hi}]"
        );
    }
}

#[test]
fn bulk_build_matches_incremental() {
    let pairs: Vec<(u64, u64)> = (0..3_000u64).map(|i| (i, i)).collect();
    let bulk = CowBTree::<256, 256>::from_sorted(&pairs);
    let mut inc = CowBTree::<256, 256>::new();
    for &(k, d) in &pairs {
        inc.insert(k, d);
    }
    assert_eq!(bulk.len(), inc.len());
    for k in (0..3_000u64).step_by(7) {
        assert_eq!(tree_range(&bulk, k, k), tree_range(&inc, k, k));
    }
    assert_eq!(tree_range(&bulk, 100, 2_900), tree_range(&inc, 100, 2_900));
}

#[test]
fn remove_merge_parity() {
    let n = 4_000u64;
    let mut t = CowBTree::<256, 256>::from_sorted(&(0..n).map(|i| (i, i)).collect::<Vec<_>>());
    let mut reference: BTreeSet<(u64, u64)> = (0..n).map(|i| (i, i)).collect();
    // remove ~75% in scattered order, forcing many merges
    for q in 0..n {
        if !splitmix(q).is_multiple_of(4) {
            let id = splitmix(q ^ 9) % n;
            t.remove(id, id);
            reference.remove(&(id, id));
        }
    }
    assert_eq!(t.len(), reference.len());
    assert_eq!(tree_range(&t, 0, n - 1), ref_range(&reference, 0, n - 1));
}

#[test]
fn churn_stays_compact() {
    // build, then ~100% delete+reinsert turnover; assert no memory bloat (bytes/entry stays tight).
    let w = 20_000u64;
    let mut t = CowBTree::<256, 256>::from_sorted(&(0..w).map(|i| (i, i)).collect::<Vec<_>>());
    let bytes_per = |t: &CowBTree| -> f64 {
        let b: usize = t.leaves().iter().map(|(_, l)| l.len()).sum();
        b as f64 / t.len().max(1) as f64
    };
    let build_bpc = bytes_per(&t);

    let mut live: Vec<u64> = (0..w).collect();
    let mut next = w;
    let rounds = 10u64;
    let per = w / rounds;
    for r in 0..rounds {
        for k in 0..per {
            let idx = (splitmix(r * 1009 + k) % live.len() as u64) as usize;
            let id = live.swap_remove(idx);
            t.remove(id, id);
        }
        let adds: Vec<(u64, u64)> = (0..per)
            .map(|_| {
                let id = next;
                next += 1;
                live.push(id);
                (id, id)
            })
            .collect();
        t.insert_batch(&adds);
    }
    let churn_bpc = bytes_per(&t);
    assert_eq!(t.len(), live.len());
    // tight build ≈ 16 B + header; no-bloat ⇒ stays well under 1.5× after full turnover
    assert!(
        churn_bpc < build_bpc * 1.5,
        "bloat under churn: {build_bpc:.1} → {churn_bpc:.1} B/entry"
    );
    // and reads are still correct
    let reference: BTreeSet<(u64, u64)> = live.iter().map(|&id| (id, id)).collect();
    assert_eq!(
        tree_range(&t, 0, u64::MAX),
        ref_range(&reference, 0, u64::MAX)
    );
}

#[test]
fn clone_is_an_isolated_snapshot() {
    // a clone (snapshot) is unaffected by later mutations of the original — the MVCC property.
    let mut t =
        CowBTree::<256, 256>::from_sorted(&(0..1_000u64).map(|i| (i, i)).collect::<Vec<_>>());
    let snapshot = t.clone();
    for i in 0..1_000u64 {
        t.remove(i, i);
        t.insert(10_000 + i, 10_000 + i);
    }
    // snapshot still sees the original contents; the live tree sees the new ones
    assert_eq!(snapshot.len(), 1_000);
    assert_eq!(snapshot.point(500).collect::<Vec<_>>(), vec![500]);
    assert_eq!(t.point(500).count(), 0);
    assert_eq!(t.point(10_500).collect::<Vec<_>>(), vec![10_500]);
}

#[test]
fn snapshot_is_isolated_from_a_concurrent_writer() {
    // The MVCC property under real concurrency: a reader iterating a snapshot on one thread must keep
    // seeing the snapshot's contents while a writer churns the *shared* tree on another. Every page the
    // two share has `Arc` strong-count >= 2, so the writer clones it into a private copy rather than
    // mutating in place — the reader can never observe a write it shouldn't, and the writer only ever
    // *reads* a shared page (to clone it), so there is no write-while-read race. A bug that mutated a
    // shared page in place would surface here as a changed/garbled read.
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let n = 4_000u64;
    let base = CowBTree::<256, 256>::from_sorted(&(0..n).map(|i| (i, i)).collect::<Vec<_>>());
    let snapshot = base.clone(); // shares every page with `base`
    let expected: Vec<u64> = (0..n).collect();

    let done = Arc::new(AtomicBool::new(false));
    let done_reader = Arc::clone(&done);
    // Set once the reader has read the snapshot whole. The writer waits for it: on a loaded machine
    // the reader thread could otherwise first run after the writer had finished, and test nothing.
    let reading = Arc::new(AtomicBool::new(false));
    let reading_reader = Arc::clone(&reading);
    let reader = thread::spawn(move || {
        // Re-read the whole snapshot for as long as the writer is mutating; it must never change.
        let mut reads = 0u64;
        while reads == 0 || !done_reader.load(Ordering::Relaxed) {
            assert_eq!(
                snapshot.range(0, u64::MAX).collect::<Vec<_>>(),
                expected,
                "snapshot observed a concurrent writer's mutation"
            );
            reads += 1;
            reading_reader.store(true, Ordering::Release);
        }
        assert_eq!(snapshot.range(0, u64::MAX).collect::<Vec<_>>(), expected);
        reads
    });

    // Churn the shared tree hard while the reader runs: delete every original entry, then insert a
    // disjoint range. Each step path-copies through pages the snapshot still holds — exercising
    // copy-on-write path-copying against a live reader.
    let mut writer = base;
    while !reading.load(Ordering::Acquire) {
        std::hint::spin_loop();
    }
    for i in 0..n {
        writer.remove(i, i);
    }
    for i in n..2 * n {
        writer.insert(i, i);
    }
    done.store(true, Ordering::Relaxed);

    let reads = reader.join().unwrap();
    assert!(reads > 0, "reader thread never completed a read");
    assert_eq!(
        writer.range(0, u64::MAX).collect::<Vec<_>>(),
        (n..2 * n).collect::<Vec<_>>(),
        "the writer's own tree should reflect all the churn"
    );
}

#[test]
fn leaf_bytes_round_trip_through_a_byte_store() {
    // a leaf blob round-trips through a byte store verbatim: the in-memory form is the serialized form.
    let t = CowBTree::<256, 256>::from_sorted(&(0..2_000u64).map(|i| (i, i)).collect::<Vec<_>>());
    // store the format tag + raw bytes
    let store: Vec<(LeafFormat, Vec<u8>)> =
        t.leaves().iter().map(|(f, b)| (*f, b.to_vec())).collect();
    // re-read the docs for a key directly from a stored leaf — proving the bytes are usable as-is.
    // find the leaf containing key 1234 by its min key, then scan it.
    let want = 1234u64;
    let mut found = None;
    for (fmt, blob) in &store {
        let leaf = Leaf::<256, 8>::from_parts(*fmt, Arc::from(blob.as_slice())); // re-wrap — proving they're usable as-is
        if leaf.count() > 0 && leaf.key(0) <= want && leaf.key(leaf.count() - 1) >= want {
            let i = leaf.lower_bound(want);
            if i < leaf.count() && leaf.key(i) == want {
                found = Some(leaf.doc(i));
            }
        }
    }
    assert_eq!(found, Some(1234));
}

#[test]
fn leaf_format_roundtrip() {
    // For each data shape: build a leaf, assert it decodes back to the exact input, reads each entry
    // consistently, round-trips through bytes()/from_parts, and selected the expected in-RAM type.
    // Covers AoS, compact-without-dedup, and compact-with-dedup (the three encode paths) — now three
    // distinct in-RAM types, though only two serialized formats (index presence lives in the buffer).

    /// The expected in-RAM leaf type for a data shape (`None` ⇒ don't check, e.g. the empty leaf).
    enum Want {
        Aos,
        Compact,
        CompactIndexed,
    }

    fn check(
        pairs: &[(u64, u64)],
        want: Option<&Want>,
    ) {
        let leaf = Leaf::<256, 8>::from_pairs(pairs);
        assert_eq!(leaf.count(), pairs.len(), "count for {pairs:?}");
        assert_eq!(leaf.to_pairs(), pairs, "to_pairs for {pairs:?}");
        for (i, &(k, d)) in pairs.iter().enumerate() {
            assert_eq!(leaf.key(i), k, "key[{i}] of {pairs:?}");
            assert_eq!(leaf.doc(i), d, "doc[{i}] of {pairs:?}");
        }
        let blob = leaf.bytes();
        assert_eq!(
            Leaf::<256, 8>::from_parts(leaf.format(), blob).to_pairs(),
            pairs,
            "bytes round-trip for {pairs:?}"
        );
        match want {
            Some(Want::Aos) => {
                assert!(matches!(leaf, Leaf::Aos(_)), "expected AoS for {pairs:?}");
            }
            Some(Want::Compact) => assert!(
                matches!(leaf, Leaf::Compact(_)),
                "expected compact (no index) for {pairs:?}"
            ),
            Some(Want::CompactIndexed) => assert!(
                matches!(leaf, Leaf::CompactIndexed(_)),
                "expected compact-indexed for {pairs:?}"
            ),
            None => {}
        }
    }
    check(&[], None); // empty ⇒ AoS
    check(&[(5, 50)], Some(&Want::Aos)); // single entry ⇒ AoS (header doesn't amortise)
    // wide, all-distinct values AND docs (both need 8-byte width) ⇒ no compression ⇒ AoS
    check(
        &(0..200u64).map(|i| (i << 40, i << 40)).collect::<Vec<_>>(),
        Some(&Want::Aos),
    );
    // narrow consecutive values + small ids, all distinct ⇒ compact WITHOUT dedup
    check(
        &(0..256u64).map(|i| (i, i)).collect::<Vec<_>>(),
        Some(&Want::Compact),
    );
    // low cardinality (4 distinct wide values × 64 docs) ⇒ compact WITH dedup
    let mut low_card: Vec<(u64, u64)> = Vec::new();
    for v in 0..4u64 {
        for d in 0..64u64 {
            low_card.push((v * 1_000_000, v * 64 + d));
        }
    }
    low_card.sort_unstable();
    check(&low_card, Some(&Want::CompactIndexed));
    // single value, many docs ⇒ compact (dedup, n_distinct == 1)
    check(
        &(0..200u64).map(|d| (42, d)).collect::<Vec<_>>(),
        Some(&Want::CompactIndexed),
    );
}

#[test]
fn low_cardinality_parity() {
    // Low-cardinality data forces compact (dedup) leaves; point + range reads must still match a
    // reference, and at least one leaf must actually have chosen the compact format.
    let (n_values, docs_per) = (60u64, 70u64);
    let mut t = CowBTree::<256, 256>::new();
    let mut reference: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut doc = 0u64;
    for v in 0..n_values {
        let key = v * 1_000;
        for _ in 0..docs_per {
            t.insert(key, doc);
            reference.insert((key, doc));
            doc += 1;
        }
    }
    assert_eq!(t.len(), reference.len());
    assert!(
        t.leaves().iter().any(|(f, _)| *f == LeafFormat::Compact),
        "expected a compact leaf"
    );
    for v in 0..n_values {
        let k = v * 1_000;
        assert_eq!(
            tree_range(&t, k, k),
            ref_range(&reference, k, k),
            "point {k}"
        );
    }
    assert_eq!(
        tree_range(&t, 0, u64::MAX),
        ref_range(&reference, 0, u64::MAX),
        "full range"
    );
    assert_eq!(
        tree_range(&t, 5_000, 25_000),
        ref_range(&reference, 5_000, 25_000),
        "sub range"
    );
}

#[test]
fn format_migration() {
    // A leaf starts AoS (wide, all-distinct) and migrates to compact as low-cardinality data arrives;
    // reads stay correct across the mix. Exercises the cursor on a tree holding both formats.
    let mut t = CowBTree::<256, 256>::new();
    let mut reference: BTreeSet<(u64, u64)> = BTreeSet::new();
    for i in 0..120u64 {
        let (k, d) = (i << 40, i << 40); // wide value + wide doc, all distinct ⇒ AoS
        t.insert(k, d);
        reference.insert((k, d));
    }
    assert!(
        t.leaves().iter().any(|(f, _)| *f == LeafFormat::Aos),
        "expected AoS leaves initially"
    );
    for j in 0..500u64 {
        let k = (j % 3) << 40; // pile many docs onto 3 existing keys ⇒ low cardinality
        let d = 10_000 + j; // narrow docs so the now-low-card leaves clear the compaction margin
        t.insert(k, d);
        reference.insert((k, d));
    }
    assert!(
        t.leaves().iter().any(|(f, _)| *f == LeafFormat::Compact),
        "expected compact leaves after low-card inserts"
    );
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        tree_range(&t, 0, u64::MAX),
        ref_range(&reference, 0, u64::MAX),
        "parity across mixed formats"
    );
}

#[test]
fn bulk_built_thin_tail_deletes_without_panicking() {
    // Regression: a bulk build whose leaf count is `BRANCH_MAX + 1` (= 257) once packed a trailing
    // single-child branch; deleting from its lone child then panicked in `rebalance` (no sibling, so
    // `child_idx - 1` underflowed). Build exactly that shape, delete the tail, and check it stays sane.
    let n = (256 * 256 + 1) as u64; // 257 leaves: 256 full + 1 one-entry leaf
    let pairs: Vec<(u64, u64)> = (0..n).map(|i| (i, i)).collect();
    let mut t = CowBTree::<256, 256>::from_sorted(&pairs);
    let mut reference: BTreeSet<(u64, u64)> = pairs.iter().copied().collect();
    assert_eq!(t.len(), reference.len());
    // Delete the tail — the first removal underflows the formerly-singleton branch's child.
    for k in (n - 400..n).rev() {
        t.remove(k, k);
        reference.remove(&(k, k));
    }
    assert_eq!(t.len(), reference.len());
    let got: Vec<u64> = t.range(0, u64::MAX).collect();
    let expected: Vec<u64> = reference.iter().map(|&(_, d)| d).collect();
    assert_eq!(got, expected);
}

#[test]
fn aos_splice_insert_remove_edges() {
    // The AoS byte-splice path: insert/remove at the front, back, and middle of a leaf, plus the
    // already-present / absent no-ops. Wide, all-distinct data keeps the leaf in `LeafFormat::Aos`.
    let mut t = CowBTree::<256, 256>::new();
    let mut reference: BTreeSet<(u64, u64)> = BTreeSet::new();
    for i in 1..100u64 {
        let (k, d) = (i << 40, i << 40);
        t.insert(k, d);
        reference.insert((k, d));
    }
    assert!(
        t.leaves().iter().all(|(f, _)| *f == LeafFormat::Aos),
        "wide data should encode as AoS"
    );
    // insert below all, above all, and into the middle
    for (k, d) in [
        (0u64, 0u64),
        (1_000u64 << 40, 1_000 << 40),
        ((50 << 40) + 1, 7),
    ] {
        t.insert(k, d);
        reference.insert((k, d));
    }
    // a duplicate (key, doc) insert is a no-op
    let before = t.len();
    t.insert(0, 0);
    assert_eq!(t.len(), before, "duplicate insert must not grow the leaf");
    // remove front / back / middle, then an absent tuple (no-op)
    for (k, d) in [
        (0u64, 0u64),
        (1_000u64 << 40, 1_000 << 40),
        ((50 << 40) + 1, 7),
    ] {
        t.remove(k, d);
        reference.remove(&(k, d));
    }
    t.remove(99_999 << 40, 1); // absent
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        t.range(0, u64::MAX).collect::<Vec<_>>(),
        reference.iter().map(|&(_, d)| d).collect::<Vec<_>>(),
    );
}

#[test]
fn insert_batch_merge_parity() {
    // `insert_batch` must match a `BTreeSet` reference across the merge paths: small batches (AoS
    // byte-merge), large batches that overflow into several pages (fallback), tuples already present
    // (dedup), and compact source leaves (fallback).
    fn check(
        initial: &[(u64, u64)],
        batch: &[(u64, u64)],
    ) {
        let mut t = CowBTree::<256, 256>::from_sorted(initial);
        let mut reference: BTreeSet<(u64, u64)> = initial.iter().copied().collect();
        let mut sorted = batch.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        t.insert_batch(&sorted);
        reference.extend(sorted.iter().copied());
        assert_eq!(t.len(), reference.len(), "len after batch");
        assert_eq!(
            t.range(0, u64::MAX).collect::<Vec<_>>(),
            reference.iter().map(|&(_, d)| d).collect::<Vec<_>>(),
        );
    }
    // wide, all-distinct ⇒ AoS leaves
    let aos: Vec<(u64, u64)> = (0..500u64).map(|i| (i << 40, i << 40)).collect();
    // small batch (byte-merge fast path), including a tuple already present (must de-dup)
    check(
        &aos,
        &[
            (7 << 40, 7 << 40),
            ((3 << 40) + 1, 99),
            ((250 << 40) + 5, 7),
        ],
    );
    // large batch ⇒ overflows leaves into several pages (fallback path)
    let big: Vec<(u64, u64)> = (0..2_000u64).map(|i| ((i << 40) + 1, i)).collect();
    check(&aos, &big);
    // low cardinality ⇒ compact source leaves (fallback path)
    let mut low_card: Vec<(u64, u64)> = (0..2_000u64).map(|i| ((i % 8) * 1_000, i)).collect();
    low_card.sort_unstable();
    low_card.dedup();
    let add: Vec<(u64, u64)> = (0..60u64)
        .map(|i| ((i % 8) * 1_000, 1_000_000 + i))
        .collect();
    check(&low_card, &add);
}

#[test]
fn is_empty_tracks_emptiness() {
    // `is_empty` is O(1) (root-only) and must agree with `len() == 0` through inserts, single
    // removes, and a bulk-built tree drained to nothing (leaves merge back to one empty root).
    let mut t = CowBTree::<256, 256>::new();
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
    t.insert(5, 50);
    assert!(!t.is_empty());
    assert_eq!(t.len(), 1);
    t.remove(5, 50);
    assert!(t.is_empty(), "removing the last entry empties the tree");

    let pairs: Vec<(u64, u64)> = (0..1_000u64).map(|i| (i, i)).collect();
    let mut big = CowBTree::<256, 256>::from_sorted(&pairs);
    assert!(!big.is_empty());
    for &(k, d) in &pairs {
        big.remove(k, d);
    }
    assert!(big.is_empty(), "draining every entry empties the tree");
    assert_eq!(big.len(), 0);
}

#[test]
fn a_reader_reads_the_committed_version_lock_free_during_a_write() {
    // The MVCC question, modeled the way the graph does it — NO mutex. The committed version is an
    // immutable `Arc<CowBTree>` (cf. `MvccGraph.graph`); a writer takes a copy-on-write clone (cf.
    // `new_version()`), mutates *that*, and would publish by swapping the pointer (cf. `commit`). Readers
    // never lock — they just clone the committed `Arc` (cf. `read()`).
    //
    // We freeze the writer mid-mutation (after it has cloned a shared branch and updated the private
    // copy's children/seps); ONLY THEN does the reader take its view and read the committed version
    // concurrently. It must see V1 intact — because the writer mutates a *private* clone of every node it
    // touches, so the committed nodes a reader reaches are never disturbed. That's why MVCC needs no lock
    // between a reader's clone and a writer's mutation.
    use super::node::cow_gate;
    use std::sync::Arc;
    use std::sync::atomic::Ordering::SeqCst;
    use std::thread;

    // 1024 entries = 4 full leaves ⇒ depth-2. Inserting the sentinel (the max key) splits the full
    // rightmost leaf and propagates a `Split` to the root branch, where the park fires — after the
    // private copy's children/seps are mutated, so the reader observes a genuinely in-flight write.
    let pairs: Vec<(u64, u64)> = (0..1024u64).map(|i| (i, i)).collect();
    let committed = Arc::new(CowBTree::<256, 256>::from_sorted(&pairs)); // the committed version (V1)

    cow_gate::PARKED.store(false, SeqCst);
    cow_gate::RELEASE.store(false, SeqCst);

    let writer = thread::spawn({
        let base = Arc::clone(&committed);
        move || {
            let mut working = (*base).clone(); // new_version(): a CoW clone sharing V1's nodes
            working.insert(cow_gate::KEY, 1); // clones the shared root, splits the full leaf, mutates the copy — then parks
            working // the new version that `commit` would publish
        }
    });

    while !cow_gate::PARKED.load(SeqCst) {
        std::hint::spin_loop(); // wait until the writer is frozen mid-mutation
    }

    // The writer is frozen mid-mutation. Only now does the reader arrive: it clones the committed version
    // (lock-free) and reads it — and must see V1 intact: 1024 entries, no sentinel leaked in.
    let snapshot = (*committed).clone();
    let docs: Vec<u64> = snapshot.range(0, u64::MAX).collect();
    assert_eq!(
        docs.len(),
        1024,
        "reader observed a writer's in-flight mutation"
    );
    assert!(
        snapshot.point(cow_gate::KEY).next().is_none(),
        "the writer's uncommitted insert leaked into the committed snapshot",
    );

    cow_gate::RELEASE.store(true, SeqCst); // let the writer finish
    let published = writer.join().unwrap();

    assert_eq!(
        published.len(),
        1025,
        "the new version must hold the insert"
    );
    assert_eq!(
        committed.len(),
        1024,
        "the committed version must be untouched"
    );
}

#[test]
fn cow_writer_shares_committed_nodes_then_privatizes_on_write() {
    // The invariant behind copy-on-write: a writer's new version is a clone of committed, so it SHARES
    // committed's nodes (refcount >= 2). Every node the writer touches must therefore be cloned into a
    // private copy before mutation, or it would corrupt the committed version a reader may hold. (This is
    // also why we always clone rather than reuse `Arc::make_mut`'s in-place path: the first touch of any
    // node is always shared, so make_mut would copy anyway — see `node::make_private`.)
    use super::node::Node;
    use std::sync::Arc;
    fn root_rc<const L: usize, const B: usize, const DOC_BYTES: usize>(
        t: &CowBTree<L, B, DOC_BYTES>
    ) -> usize {
        match &t.root {
            Node::Branch(b) => Arc::strong_count(b),
            Node::Leaf(_) => panic!("test needs a multi-level tree"),
        }
    }
    // 44 entries, LEAF_MAX=8 ⇒ 6 leaves under one branch root (depth 2).
    let committed = CowBTree::<8, 8>::from_sorted(&(0..44u64).map(|i| (i, i)).collect::<Vec<_>>());
    assert!(
        matches!(committed.root, Node::Branch(_)),
        "need a branch root"
    );

    // A writer's new version shares committed's root ⇒ refcount 2. Touching it MUST copy (never mutate
    // the shared node in place), or the committed version would be corrupted.
    let mut working = committed.clone();
    assert_eq!(
        root_rc(&working),
        2,
        "the new version shares committed's root (refcount 2)"
    );

    // After a (non-splitting) insert the writer's root is a private copy (refcount 1) and committed's is
    // unshared again — the write went to the copy, committed is untouched.
    working.insert(100, 1);
    assert_eq!(
        root_rc(&working),
        1,
        "the writer's root is now a private copy"
    );
    assert_eq!(
        root_rc(&committed),
        1,
        "committed's root is untouched / unshared again"
    );
}

#[test]
fn compact_splice_arms_parity() {
    // Exercise every packed-mutation arm explicitly on a compact leaf and check parity vs a reference,
    // including that the leaf *stays* compact (proving the in-place splice fired, not a rebuild to AoS).
    // Build a low-cardinality indexed leaf directly (5 distinct values, narrow docs ⇒ small widths).
    // `from_sorted` builds it via `from_pairs`, which selects the compact format; incremental inserts
    // would instead stay AoS until a split, so we seed the compact page up front.
    let mut doc = 0u64;
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    for v in 0..5u64 {
        for _ in 0..30 {
            pairs.push((v * 100, doc));
            doc += 1;
        }
    }
    let mut t = CowBTree::<256, 256>::from_sorted(&pairs);
    let mut reference: BTreeSet<(u64, u64)> = pairs.iter().copied().collect();
    let is_compact = |t: &CowBTree| t.leaves().iter().any(|(f, _)| *f == LeafFormat::Compact);
    assert!(is_compact(&t), "setup should be compact");
    let check = |t: &CowBTree, r: &BTreeSet<(u64, u64)>| {
        assert_eq!(t.len(), r.len());
        // doc parity via the cursor, *and* full (key, doc) parity decoded from the leaf bytes
        assert_eq!(tree_range(t, 0, u64::MAX), ref_range(r, 0, u64::MAX));
        assert_eq!(tree_pairs(t), r.iter().copied().collect::<Vec<_>>());
        assert_first_doc_matches(t, r); // first_doc on Compact leaves
    };

    // insert: existing distinct value (no distinct-table change), new doc within width.
    t.insert(200, doc);
    reference.insert((200, doc));
    doc += 1;
    assert!(
        is_compact(&t),
        "existing-distinct insert must stay compact (spliced)"
    );
    check(&t, &reference);

    // insert: new distinct value within the current widths (distinct-table grow + index remap).
    t.insert(250, doc);
    reference.insert((250, doc));
    doc += 1;
    assert!(
        is_compact(&t),
        "new-distinct insert must stay compact (spliced)"
    );
    check(&t, &reference);

    // insert: a present tuple ((0, 0) was inserted in setup) is a no-op; a genuinely-new one grows by one.
    let before = t.len();
    t.insert(0, 0);
    assert_eq!(t.len(), before, "present insert must be a no-op");
    t.insert(300, doc); // new doc on an existing distinct value
    reference.insert((300, doc));
    check(&t, &reference);

    // remove: an existing entry (index byte + doc cell cut; orphan distinct slot left behind).
    t.remove(100, 30); // (v=1 first doc)
    reference.remove(&(100, 30));
    check(&t, &reference);

    // merge_batch through the packed indexed merge: existing + brand-new distinct values, plus a present
    // tuple (dedup). Docs stay < 256 so the doc width does not widen ⇒ the packed path fires (not rebuild).
    let mut batch: Vec<(u64, u64)> = vec![
        (200, 200), // existing distinct value, fresh doc
        (250, 201), // existing distinct value (added above)
        (175, 202), // new distinct value, between existing
        (425, 203), // new distinct value, above all
        (0, 0),     // already present ⇒ must dedup
    ];
    batch.sort_unstable();
    t.insert_batch(&batch);
    for &p in &batch {
        reference.insert(p);
    }
    check(&t, &reference);

    // param-grow fallback: a key below the current min forces a rebuild (re-picks min/widths). Result
    // must still be correct (the format may change here — we only assert contents).
    t.insert(7, 12_345_678);
    reference.insert((7, 12_345_678));
    check(&t, &reference);
}

#[test]
fn no_index_compact_splice_arms() {
    // The no-index compact page (distinct == count): narrow, all-distinct data selects it via
    // `from_sorted`. Exercise splice insert (new value + value collision), remove, and merge, asserting
    // full (key, doc) parity decoded from the bytes. (The indexed arms are covered separately.)
    let pairs: Vec<(u64, u64)> = (0..200u64).map(|i| (i, i)).collect(); // narrow, all-distinct
    let mut t = CowBTree::<256, 256>::from_sorted(&pairs);
    let mut reference: BTreeSet<(u64, u64)> = pairs.iter().copied().collect();
    let no_index = |t: &CowBTree| {
        t.leaves()
            .into_iter()
            .all(|(f, b)| matches!(Leaf::<256, 8>::from_parts(f, b), Leaf::Compact(_)))
    };
    assert!(
        no_index(&t),
        "narrow all-distinct data should be no-index compact"
    );
    let check = |t: &CowBTree, r: &BTreeSet<(u64, u64)>| {
        assert_eq!(t.len(), r.len());
        assert_eq!(tree_pairs(t), r.iter().copied().collect::<Vec<_>>());
        assert_first_doc_matches(t, r); // first_doc on CompactIndexed leaves
    };
    // new value (fits widths) ⇒ stays no-index.
    t.insert(250, 250);
    reference.insert((250, 250));
    assert!(
        no_index(&t),
        "new narrow value must stay no-index (spliced)"
    );
    check(&t, &reference);
    // value collision (key 50 already present, fresh narrow doc) ⇒ stored per-entry, still no-index.
    t.insert(50, 251);
    reference.insert((50, 251));
    assert!(
        no_index(&t),
        "value collision must stay no-index (stored per-entry)"
    );
    check(&t, &reference);
    // remove front / middle / back.
    for kd in [(0u64, 0u64), (100, 100), (250, 250)] {
        t.remove(kd.0, kd.1);
        reference.remove(&kd);
        check(&t, &reference);
    }
    // merge a narrow batch: new value, value collision, and a present tuple (dedup). All fit widths ⇒
    // packed no-index merge fires.
    let mut batch = vec![(10, 252), (50, 50), (190, 253), (175, 254)];
    batch.sort_unstable();
    t.insert_batch(&batch);
    for &p in &batch {
        reference.insert(p);
    }
    check(&t, &reference);
    // a widening doc forces the rebuild fallback (contents still correct; format may change).
    t.insert(5, 9_000_000);
    reference.insert((5, 9_000_000));
    check(&t, &reference);
}

#[test]
fn block_copy_merge_parity() {
    // Batches whose keys are all existing distinct values, into a large indexed leaf, take the block-copy
    // merge path (gallop + memcpy, any size). Must match a reference, with a within-batch dup and a
    // leaf-present tuple both dropped.
    let mut seed: Vec<(u64, u64)> = Vec::new();
    for v in 0..4u64 {
        for d in 0..50u64 {
            seed.push((v * 1_000, d)); // 200 entries, 4 distinct, narrow docs
        }
    }
    let mut t = CowBTree::<256, 256>::from_sorted(&seed);
    let mut reference: BTreeSet<(u64, u64)> = seed.iter().copied().collect();
    assert!(
        t.leaves()
            .into_iter()
            .all(|(f, b)| matches!(Leaf::<256, 8>::from_parts(f, b), Leaf::CompactIndexed(_))),
        "setup should be a single indexed leaf"
    );
    // B = 8 (< 200/4), keys all existing distinct (0/1000/2000/3000), docs fit. (2000,102) is a
    // within-batch dup; (1000,0) and (0,0) are already in the leaf — all three must be dropped.
    let mut batch = vec![
        (0, 100),
        (1_000, 101),
        (2_000, 102),
        (2_000, 102),
        (3_000, 103),
        (1_000, 0),
        (0, 0),
        (3_000, 104),
    ];
    batch.sort_unstable();
    t.insert_batch(&batch);
    for &p in &batch {
        reference.insert(p);
    }
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        tree_pairs(&t),
        reference.iter().copied().collect::<Vec<_>>()
    );
    assert!(
        t.leaves()
            .into_iter()
            .all(|(f, b)| matches!(Leaf::<256, 8>::from_parts(f, b), Leaf::CompactIndexed(_))),
        "block-copy merge must keep the leaf indexed"
    );
    // A *large* all-existing-distinct batch (no size guard now — galloping keeps block-copy ≥ the walk).
    // 40 entries into the ~205-entry leaf stays under LEAF_MAX and on the block-copy path.
    let mut big: Vec<(u64, u64)> = (0..40u64).map(|i| ((i % 4) * 1_000, 500 + i)).collect();
    big.sort_unstable();
    t.insert_batch(&big);
    for &p in &big {
        reference.insert(p);
    }
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        tree_pairs(&t),
        reference.iter().copied().collect::<Vec<_>>()
    );
}

#[test]
fn packed_compact_mutation_fuzz() {
    // Randomized insert / remove / insert_batch over mostly-low-cardinality data so the packed splice +
    // merge fast paths fire, with occasional wide keys (AoS) and widening docs (rebuild fallback). The
    // tree must equal a BTreeSet reference throughout — the ground-truth check for every packed arm and
    // their interaction with splits, merges, and format transitions.
    // Seed with a low-cardinality dataset built via `from_sorted` so leaves start *compact* (incremental
    // inserts would stay AoS until a split, leaving the packed splice arms barely exercised). The random
    // ops below then hit `splice_insert` / `merge` / `splice_remove` on compact pages from step 0.
    let mut seed: Vec<(u64, u64)> = Vec::new();
    for v in 0..40u64 {
        for d in 0..120u64 {
            seed.push((v * 1_000, d));
        }
    }
    let mut t = CowBTree::<256, 256>::from_sorted(&seed);
    let mut reference: BTreeSet<(u64, u64)> = seed.iter().copied().collect();
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        s = splitmix(s);
        s
    };
    for step in 0..40_000u64 {
        // Low-card key most of the time (⇒ compact leaves); an occasional wide key (⇒ AoS). The 500
        // step interleaves with the 1000-step seed, so new distinct values land in the *middle* of a
        // leaf's distinct table (exercising the index remap), not only at the end.
        let gen_key = |n: u64| {
            if n.is_multiple_of(16) {
                n >> 8
            } else {
                (n % 100) * 500
            }
        };
        let gen_doc = |n: u64| {
            if n.is_multiple_of(8) {
                n >> 20
            } else {
                n % 800
            }
        }; // narrow + widening docs
        match next() % 10 {
            0..=5 => {
                let (k, d) = (gen_key(next()), gen_doc(next()));
                t.insert(k, d);
                reference.insert((k, d));
            }
            6..=7 => {
                let (k, d) = (gen_key(next()), gen_doc(next()));
                t.remove(k, d);
                reference.remove(&(k, d));
            }
            _ => {
                let bn = (next() % 12) as usize;
                let mut batch: Vec<(u64, u64)> = Vec::with_capacity(bn);
                for _ in 0..bn {
                    batch.push((gen_key(next()), gen_doc(next())));
                }
                batch.sort_unstable();
                batch.dedup();
                t.insert_batch(&batch);
                reference.extend(batch.iter().copied());
            }
        }
        if step % 53 == 0 {
            assert_eq!(t.len(), reference.len(), "len mismatch at step {step}");
            // doc parity via the cursor, *and* full (key, doc) parity decoded straight from the leaf
            // bytes — the latter verifies the value column the packed splice/merge code maintains (a
            // full-range cursor scan sets `whole` and skips key reads on interior leaves).
            assert_eq!(
                t.range(0, u64::MAX).collect::<Vec<_>>(),
                reference.iter().map(|&(_, d)| d).collect::<Vec<_>>(),
                "doc contents mismatch at step {step}"
            );
            assert_eq!(
                tree_pairs(&t),
                reference.iter().copied().collect::<Vec<_>>(),
                "(key, doc) contents mismatch at step {step}"
            );
        }
    }
    assert_eq!(
        tree_pairs(&t),
        reference.iter().copied().collect::<Vec<_>>(),
        "final (key, doc) contents"
    );
}

#[test]
fn const_generic_leaf_size_parity() {
    // The const generic must instantiate and stay correct at a *non-default* leaf size. Drive a few
    // hundred mixed low-cardinality inserts/removes into a `CowBTree<64>` (a 64-entry leaf splits/merges
    // far more often than the default 256, exercising the generic on the split/merge paths) and assert it
    // matches a BTreeSet reference decoded straight from the leaf bytes.
    let mut t = CowBTree::<64, 256>::new();
    let mut reference: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut s = 0xDEAD_BEEF_CAFE_F00Du64;
    let mut next = || {
        s = splitmix(s);
        s
    };
    for _ in 0..600u64 {
        let key = (next() % 20) * 1_000; // low cardinality ⇒ compact leaves
        let doc = next() % 500; // narrow docs
        if next() % 3 == 0 {
            t.remove(key, doc);
            reference.remove(&(key, doc));
        } else {
            t.insert(key, doc);
            reference.insert((key, doc));
        }
    }
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        tree_pairs(&t),
        reference.iter().copied().collect::<Vec<_>>(),
        "CowBTree<64> contents must match the reference"
    );
}

#[test]
fn const_generic_branch_size_parity() {
    // The `BRANCH_MAX` const generic must instantiate and stay correct at a *non-default* fan-out. A
    // small branch fanout (16) makes branches split and merge far more often than the default 256 —
    // forcing many more node packs, rebalances, and root grow/shrinks — so it exercises the generic on
    // the branch paths. Drive a few hundred mixed inserts/removes via `splitmix` and assert the tree
    // matches a `BTreeSet` reference decoded straight from the leaf bytes.
    let mut t = CowBTree::<256, 16>::new();
    let mut reference: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut s = 0xC0FF_EE00_1234_5678u64;
    let mut next = || {
        s = splitmix(s);
        s
    };
    for _ in 0..600u64 {
        let key = next() % 2_000; // spread keys so the tree grows several branch levels at fanout 16
        let doc = next() % 1_000;
        if next() % 3 == 0 {
            t.remove(key, doc);
            reference.remove(&(key, doc));
        } else {
            t.insert(key, doc);
            reference.insert((key, doc));
        }
    }
    assert_eq!(t.len(), reference.len());
    assert_eq!(
        tree_pairs(&t),
        reference.iter().copied().collect::<Vec<_>>(),
        "CowBTree<256, 16> contents must match the reference"
    );
}

/// Walk the whole tree and assert every structural invariant. `min_fill` gates the occupancy check: pass
/// `true` for trees grown by `insert`/`remove` from empty (splits + rebalance keep non-root pages at least
/// half full), `false` for a fresh `from_sorted` bulk build (whose last leaf may be short by construction).
#[test]
fn remove_batch_matches_single_removes_and_stays_valid() {
    // Small fan-out forces a multi-level tree; a whole multiple of LEAF_MAX means the built tree is
    // fully min-filled, so the batch removal must keep it that way (`min_fill = true`).
    let all: Vec<(u64, u64)> = (0..512u64).map(|i| (i, i)).collect();
    let build = || CowBTree::<8, 4>::from_sorted(&all);

    // (1) Scattered removal (every 3rd key) — must equal looping single removes, tuple for tuple.
    let removes: Vec<(u64, u64)> = all.iter().copied().filter(|&(k, _)| k % 3 == 0).collect();
    let mut batched = build();
    batched.remove_batch(&removes);
    let mut singly = build();
    for &(k, d) in &removes {
        singly.remove(k, d);
    }
    let expected: Vec<(u64, u64)> = all.iter().copied().filter(|&(k, _)| k % 3 != 0).collect();
    assert_eq!(tree_pairs(&batched), expected);
    assert_eq!(tree_pairs(&batched), tree_pairs(&singly));
    check_invariants(&batched, true);

    // (2) Empty batch is a no-op.
    let mut tr = build();
    tr.remove_batch(&[]);
    assert_eq!(tree_pairs(&tr), all);

    // (3) Removing absent tuples leaves the tree unchanged.
    let mut tr = build();
    let absent: Vec<(u64, u64)> = (1000..1010u64).map(|i| (i, i)).collect();
    tr.remove_batch(&absent);
    assert_eq!(tree_pairs(&tr), all);
    check_invariants(&tr, true);

    // (4) Removing everything drains to an empty tree.
    let mut tr = build();
    tr.remove_batch(&all);
    assert!(tr.is_empty());
    assert_eq!(tree_pairs(&tr), Vec::<(u64, u64)>::new());

    // (5) A contiguous middle range.
    let mut tr = build();
    let mid: Vec<(u64, u64)> = all
        .iter()
        .copied()
        .filter(|&(k, _)| (100..400).contains(&k))
        .collect();
    tr.remove_batch(&mid);
    let expected: Vec<(u64, u64)> = all
        .iter()
        .copied()
        .filter(|&(k, _)| !(100..400).contains(&k))
        .collect();
    assert_eq!(tree_pairs(&tr), expected);
    check_invariants(&tr, true);
}

/// Emptying a **middle** child outright — the one shape `strip_empty` handles that no other path
/// reaches. Single-key removal never produces it (an emptied leaf is just maximally under-full, and
/// `rebalance` merges it into a sibling), and the random differential harness is not guaranteed to
/// drain one whole child while leaving its neighbours intact.
///
/// The question this pins down is which separator survives. Dropping `children[i]` leaves
/// `seps[i - 1]` — which named the *removed* child's minimum — as the boundary between
/// `children[i - 1]` and the old `children[i + 1]`. That is deliberately still valid: separators are
/// **routing boundaries**, `max(left) < sep <= min(right)`, not live minima. `seps[i - 1]` sits above
/// everything in `children[i - 1]` (unchanged) and strictly below `min(children[i + 1])`, because the
/// dropped `seps[i]` bracketed them. Rewriting separators to the surviving children's minima would be
/// extra `min()` walks to restore a property the tree does not maintain anywhere else — a borrow or
/// merge leaves separators below the right child's current min too (see `check_invariants`).
#[test]
fn strip_empty_middle_child_keeps_a_valid_separator() {
    // 16 keys at LEAF_MAX = 4 pack as [0..3][4..7][8..11][12..15] under one branch root.
    //
    // Four children, not three: with only three, *every* single separator left behind happens to be
    // a valid boundary, so the test could not tell a correct choice from a wrong one. At four, the
    // surviving separators have to stay aligned with the surviving pairs — keeping the far separator
    // would leave one that sits below its own left child's max.
    let all: Vec<(u64, u64)> = (0..16u64).map(|k| (k, k)).collect();
    let mut t = CowBTree::<4, 4, 8>::from_sorted(&all);
    assert!(
        t.root_is_branch(),
        "test needs a branch root, not a lone leaf"
    );
    assert_eq!(
        t.leaves().len(),
        4,
        "test needs four children for the separator choice to be constrained"
    );

    // Drain the middle child exactly, leaving its neighbours full.
    let middle: Vec<(u64, u64)> = (4..8u64).map(|k| (k, k)).collect();
    t.remove_batch(&middle);

    // The separator left behind must still route correctly, and min fill must be restored.
    check_invariants(&t, true);

    let expected: Vec<(u64, u64)> = (0..4u64).chain(8..16).map(|k| (k, k)).collect();
    assert_eq!(
        tree_pairs(&t),
        expected,
        "content after draining the middle"
    );

    // Read across the seam the removed child used to occupy: the keys that bracket the hole, the
    // hole itself, and a range spanning it.
    assert_eq!(t.point(3).collect::<Vec<_>>(), vec![3], "left of the hole");
    assert_eq!(t.point(8).collect::<Vec<_>>(), vec![8], "right of the hole");
    for k in 4..8u64 {
        assert_eq!(t.point(k).count(), 0, "removed key {k} still reachable");
        assert!(!t.contains_key(k), "contains_key({k}) after removal");
    }
    assert_eq!(
        t.range(2, 9).collect::<Vec<_>>(),
        vec![2, 3, 8, 9],
        "range spanning the drained child"
    );
    // Every surviving key stays reachable through the rewritten branch, including the last child —
    // the one a mis-aligned separator would strand.
    for k in (0..4u64).chain(8..16) {
        assert_eq!(t.point(k).collect::<Vec<_>>(), vec![k], "survivor {k}");
    }
}

fn check_invariants<const L: usize, const B: usize, const DOC_BYTES: usize>(
    t: &CowBTree<L, B, DOC_BYTES>,
    min_fill: bool,
) {
    use super::node::Node;
    // Returns (subtree min (key,doc), subtree max (key,doc), depth, entry count).
    fn walk<const L: usize, const B: usize, const DOC_BYTES: usize>(
        node: &Node<Leaf<L, DOC_BYTES>, B>,
        is_root: bool,
        min_fill: bool,
    ) -> ((u64, u64), (u64, u64), usize, usize) {
        match node {
            Node::Leaf(leaf) => {
                let n = leaf.count();
                assert!(n <= L, "leaf over LEAF_MAX ({n} > {L})");
                if !is_root && min_fill {
                    assert!(n >= L / 2, "leaf under LEAF_MIN ({n} < {})", L / 2);
                }
                for i in 1..n {
                    let prev = (leaf.key(i - 1), leaf.doc(i - 1));
                    let cur = (leaf.key(i), leaf.doc(i));
                    assert!(
                        prev < cur,
                        "leaf entries out of order at {i}: {prev:?} !< {cur:?}"
                    );
                }
                // Page-encoding invariants: the two decode paths agree, and the leaf's contents re-encode
                // faithfully — `from_pairs` (how canonical leaves are built) must round-trip them, on AoS
                // and compact pages alike.
                let pairs: Vec<(u64, u64)> = leaf.to_pairs();
                assert_eq!(pairs.len(), n, "to_pairs count != header entry count");
                let via_accessors: Vec<(u64, u64)> =
                    (0..n).map(|i| (leaf.key(i), leaf.doc(i))).collect();
                assert_eq!(
                    pairs, via_accessors,
                    "to_pairs disagrees with key/doc accessors"
                );
                assert_eq!(
                    Leaf::<L, DOC_BYTES>::from_pairs(&pairs).to_pairs(),
                    pairs,
                    "leaf encoder round-trip mismatch"
                );
                if n == 0 {
                    ((0, 0), (0, 0), 1, 0) // only ever the root of an empty tree; bounds unused
                } else {
                    let lo = (leaf.key(0), leaf.doc(0));
                    let hi = (leaf.key(n - 1), leaf.doc(n - 1));
                    (lo, hi, 1, n)
                }
            }
            Node::Branch(b) => {
                let nc = b.children.len();
                assert_eq!(
                    b.seps.len() + 1,
                    nc,
                    "branch has {} seps for {nc} children",
                    b.seps.len()
                );
                assert!(nc <= B, "branch over BRANCH_MAX ({nc} > {B})");
                assert!(
                    nc >= 2,
                    "branch must have >= 2 children (a 1-child root should collapse): {nc}"
                );
                if !is_root && min_fill {
                    assert!(nc >= B / 2, "branch under BRANCH_MIN ({nc} < {})", B / 2);
                }
                let mut depth: Option<usize> = None;
                let mut total = 0;
                let mut prev_max: Option<(u64, u64)> = None;
                let (mut sub_min, mut sub_max) = ((0, 0), (0, 0));
                for (i, child) in b.children.iter().enumerate() {
                    let (cmin, cmax, cdepth, cn) = walk(child, false, min_fill);
                    match depth {
                        None => depth = Some(cdepth),
                        Some(d) => {
                            assert_eq!(d, cdepth, "leaves at differing depths ({d} vs {cdepth})");
                        }
                    }
                    if i == 0 {
                        sub_min = cmin;
                    } else {
                        // The separator must be a valid routing boundary: max(left subtree) < sep <=
                        // min(right subtree). It equals min(right) right after a split, but a later
                        // borrow/merge can leave it a valid boundary strictly below the right child's
                        // current min — routing (`child_index`) and range scans still work.
                        let sep = b.seps[i - 1];
                        assert!(
                            prev_max.unwrap() < sep && sep <= cmin,
                            "separator {} not a valid boundary: max(left)={:?} < sep={sep:?} <= min(right)={cmin:?}",
                            i - 1,
                            prev_max.unwrap(),
                        );
                    }
                    prev_max = Some(cmax);
                    sub_max = cmax;
                    total += cn;
                }
                (sub_min, sub_max, depth.unwrap() + 1, total)
            }
        }
    }
    let (_, _, _, count) = walk(&t.root, true, min_fill);
    assert_eq!(count, t.len(), "walked entry count != len()");
}

/// Drive random mixed insert/remove against a `BTreeSet<(key, doc)>` oracle, asserting content parity,
/// read-path (`range`/`point`) parity, AND every structural invariant after each op — the core integrity
/// harness, run below at several sizes.
fn differential<const L: usize, const B: usize, const DOC_BYTES: usize>(
    seed: u64,
    ops: usize,
    key_space: u64,
) {
    let mut tree: CowBTree<L, B, DOC_BYTES> = CowBTree::new();
    let mut oracle: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut rng = seed;
    for _ in 0..ops {
        rng = splitmix(rng);
        let key = rng % key_space;
        rng = splitmix(rng);
        let doc = rng % key_space;
        rng = splitmix(rng);
        if rng.is_multiple_of(7) && oracle.len() > 4 {
            // Batch removal of a scattered subset of *live* tuples. The write path's mass-delete
            // and mass-update columns go through `remove_batch`, not the single `remove`, and the
            // two take completely different routes through the tree: one rebuilds each touched
            // page once, the other descends per tuple. Only exercising the single path left the
            // batch one covered by a single fixed dataset with no duplicate keys and one doc
            // width — the two things an index actually produces.
            let live: Vec<(u64, u64)> = oracle.iter().copied().collect();
            let mut picks: Vec<(u64, u64)> = Vec::new();
            for _ in 0..(1 + (rng as usize % 8)).min(live.len()) {
                rng = splitmix(rng);
                picks.push(live[rng as usize % live.len()]);
            }
            picks.sort_unstable();
            picks.dedup(); // `remove_batch` requires sorted input; duplicates are meaningless
            tree.remove_batch(&picks);
            for p in &picks {
                oracle.remove(p);
            }
        } else if rng.is_multiple_of(3) && oracle.contains(&(key, doc)) {
            tree.remove(key, doc);
            oracle.remove(&(key, doc));
        } else {
            tree.insert(key, doc);
            oracle.insert((key, doc));
        }
        assert_eq!(tree.len(), oracle.len(), "len diverged");
        assert_eq!(
            tree_pairs(&tree),
            oracle.iter().copied().collect::<Vec<_>>(),
            "contents diverged"
        );
        check_invariants(&tree, true);

        // Read-path parity: `range()` and `point()` — the production read path — must agree with the
        // oracle, not just the stored contents (which `tree_pairs` decodes straight from leaf bytes).
        // A random window [lo, hi] exercises the cursor's start-descent + iteration; a point query hits
        // the `range(k, k)` fast path.
        rng = splitmix(rng);
        let a = rng % key_space;
        rng = splitmix(rng);
        let b = rng % key_space;
        let (lo, hi) = (a.min(b), a.max(b));
        assert_eq!(
            tree_range(&tree, lo, hi),
            ref_range(&oracle, lo, hi),
            "range [{lo}, {hi}] diverged"
        );
        rng = splitmix(rng);
        let k = rng % key_space;
        let mut pt: Vec<u64> = tree.point(k).collect();
        pt.sort_unstable();
        assert_eq!(pt, ref_range(&oracle, k, k), "point {k} diverged");
        // `first_doc` takes a *different* path to the same answer — a stackless reference descent
        // rather than the cursor — so it needs its own parity check under removal. Reusing the
        // point query's key and oracle makes it free.
        assert_eq!(
            tree.first_doc(k),
            pt.first().copied(),
            "first_doc {k} diverged"
        );
    }
    assert_eq!(
        tree_range(&tree, 0, u64::MAX),
        ref_range(&oracle, 0, u64::MAX),
        "range scan diverged"
    );
    // Every key, its absent neighbours, and the sentinel — after a run of interleaved
    // inserts and removes, which is the state the per-op sampling may not have landed on.
    assert_first_doc_matches(&tree, &oracle);
}

#[test]
fn integrity_differential_across_sizes() {
    // Tiny capacities make split/merge/borrow/collapse fire on almost every op (at 256 the FIRST split
    // needs 257 inserts, so structural code is otherwise unexercised); the default confirms production width.
    differential::<4, 4, 8>(0x1111_1111, 3000, 30);
    differential::<5, 5, 8>(0x2222_2222, 3000, 30);
    differential::<8, 8, 8>(0x3333_3333, 3000, 50);
    differential::<8, 32, 8>(0x4444_4444, 3000, 50); // wide branch, narrow leaf
    differential::<32, 8, 8>(0x5555_5555, 3000, 80); // narrow branch, wide leaf
    differential::<256, 256, 8>(0x6666_6666, 4000, 800);

    // Same sweep at the narrow (u32) doc width — a 12 B/entry AoS layout instead of 16.
    // No production instantiation narrows today; this keeps the const generic honest so a
    // future one cannot discover the width is only ever exercised at 8. Docs are
    // `rng % key_space` (well under u32), so
    // this stresses split/merge/borrow/collapse + leaf round-trip at DOC_BYTES=4.
    differential::<4, 4, 4>(0x1111_2222, 3000, 30);
    differential::<5, 5, 4>(0x2222_3333, 3000, 30);
    differential::<8, 8, 4>(0x3333_4444, 3000, 50);
    differential::<8, 32, 4>(0x4444_5555, 3000, 50);
    differential::<32, 8, 4>(0x5555_6666, 3000, 80);
    differential::<256, 256, 4>(0x6666_7777, 4000, 800);
}

#[test]
fn integrity_from_sorted_well_formed_across_sizes() {
    // Bulk build must produce a valid tree at every size + boundary count. `min_fill` off: the last leaf
    // may be short by construction (`chunks(LEAF_MAX)`).
    fn build<const L: usize, const B: usize, const DOC_BYTES: usize>(n: u64) {
        let t =
            CowBTree::<L, B, DOC_BYTES>::from_sorted(&(0..n).map(|i| (i, i)).collect::<Vec<_>>());
        assert_eq!(t.len() as u64, n, "len != n for n={n}");
        check_invariants(&t, false);
        // from_sorted builds every leaf via from_pairs, so each page must be byte-identical to
        // re-encoding its own contents — proving the encoding is deterministic AND the smaller (AoS vs
        // compact) format was chosen.
        for (fmt, bytes) in t.leaves() {
            let pairs = Leaf::<L, DOC_BYTES>::from_parts(fmt, bytes.clone()).to_pairs();
            assert_eq!(
                Leaf::<L, DOC_BYTES>::from_pairs(&pairs).bytes(),
                bytes,
                "from_sorted leaf not byte-identical to its from_pairs re-encode (n={n})"
            );
        }
    }
    for &n in &[
        0u64, 1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 256, 257, 1000,
    ] {
        build::<4, 4, 8>(n);
        build::<8, 8, 8>(n);
        build::<16, 4, 8>(n);
        build::<256, 256, 8>(n);
        // The narrow doc width goes through the same bulk build. Keys here are `0..n`, so the docs
        // (also `0..n`) stay inside 4 bytes for every `n` in the sweep.
        build::<4, 4, 4>(n);
        build::<16, 4, 4>(n);
        build::<256, 256, 4>(n);
    }
}

#[test]
fn integrity_adversarial_ascending_then_cascade_delete() {
    // Ascending inserts (right-edge-split worst case) build a deep tree at tiny capacity; then delete
    // every key in a coprime-stride permutation, forcing cascading borrow/merge + root collapse to empty.
    let mut t: CowBTree<4, 4> = CowBTree::new();
    let mut oracle: BTreeSet<(u64, u64)> = BTreeSet::new();
    for i in 0..300u64 {
        t.insert(i, i);
        oracle.insert((i, i));
        check_invariants(&t, true);
    }
    for i in 0..300u64 {
        let k = (i * 7) % 300; // gcd(7, 300) == 1 ⇒ a permutation of 0..300
        t.remove(k, k);
        oracle.remove(&(k, k));
        assert_eq!(tree_pairs(&t), oracle.iter().copied().collect::<Vec<_>>());
        check_invariants(&t, true);
    }
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
}

/// `remove_batch` must handle the maximal tuple `(u64::MAX, u64::MAX)`.
///
/// The batch is routed to children by `batch[cursor] < child_upper`, where the last child has no
/// separator and takes the sentinel `(u64::MAX, u64::MAX)` as its upper bound. A strict `<`
/// against that sentinel never routes an entry *equal* to it, so the maximal tuple is silently
/// skipped.
///
/// The tree must be deep enough to have a **branch** root — that routing loop only runs on a
/// branch. A first version of this test used three entries with `LEAF_MAX = 4`, which fits in one
/// leaf, so it passed without ever reaching the code under test.
#[test]
fn remove_batch_handles_the_maximal_tuple() {
    // 8 filler entries at LEAF_MAX=4 force splits, so the root is a Branch and the maximal tuple
    // lands in the last child.
    let mut all: Vec<(u64, u64)> = (0..8u64).map(|i| (i, i)).collect();
    all.push((u64::MAX, u64::MAX));
    let build = || CowBTree::<4, 4, 8>::from_sorted(&all);

    let t = build();
    assert!(
        t.root_is_branch(),
        "the test needs a branch root or it does not exercise the routing loop"
    );

    let mut t = build();
    t.remove_batch(&[(u64::MAX, u64::MAX)]);
    assert_eq!(
        tree_pairs(&t),
        all[..8].to_vec(),
        "the maximal tuple must be removable by batch, like any other"
    );
    check_invariants(&t, false);

    // And as part of a wider batch, where it is the last entry.
    let mut t = build();
    t.remove_batch(&[(3, 3), (u64::MAX, u64::MAX)]);
    let expected: Vec<(u64, u64)> = all[..8].iter().copied().filter(|&(k, _)| k != 3).collect();
    assert_eq!(tree_pairs(&t), expected);

    // Parity with the single-remove path, which does not use the sentinel routing.
    let mut singly = build();
    singly.remove(u64::MAX, u64::MAX);
    let mut batched = build();
    batched.remove_batch(&[(u64::MAX, u64::MAX)]);
    assert_eq!(tree_pairs(&batched), tree_pairs(&singly));
}

/// The insert side has the identical sentinel routing, so it needs the identical check: the
/// maximal tuple must be insertable into a tree whose root is a branch.
#[test]
fn insert_batch_handles_the_maximal_tuple() {
    let base: Vec<(u64, u64)> = (0..8u64).map(|i| (i, i)).collect();
    let mut t = CowBTree::<4, 4, 8>::from_sorted(&base);
    assert!(
        t.root_is_branch(),
        "need a branch root to exercise the routing"
    );

    t.insert_batch(&[(u64::MAX, u64::MAX)]);
    let mut expected = base;
    expected.push((u64::MAX, u64::MAX));
    assert_eq!(
        tree_pairs(&t),
        expected,
        "the maximal tuple must be insertable by batch, like any other"
    );
    check_invariants(&t, false);
}

/// A batch removal that drains all but one leaf of a subtree must not leave a one-child branch below
/// the root. Root -> 3 subtrees of 32 at `(LEAF_MAX, BRANCH_MAX) = (2, 4)`; removing 33..64 leaves the
/// middle subtree with a single leaf under a chain of single-child branches, which the parent's
/// `merge_underfull` cannot repair (it only runs with >= 2 children) and `combine` then splices into
/// its neighbour verbatim. One later `remove` drained that lone leaf into an empty non-root page, and
/// the next `insert_batch` panicked in `Node::min`.
#[test]
fn remove_batch_never_leaves_a_single_child_branch() {
    let pairs: Vec<(u64, u64)> = (0..96u64).map(|d| (d, 0)).collect();
    let mut t = CowBTree::<2, 4>::from_sorted(&pairs);
    t.remove_batch(&(33..64u64).map(|d| (d, 0)).collect::<Vec<_>>());
    check_invariants(&t, true);
    assert!(t.remove(32, 0));
    check_invariants(&t, true);
    t.insert_batch(&[(0, 1), (95, 1)]);
    check_invariants(&t, false);
    let mut expected: Vec<(u64, u64)> = (0..32u64).chain(64..96).map(|d| (d, 0)).collect();
    expected.extend([(0, 1), (95, 1)]);
    expected.sort_unstable();
    assert_eq!(tree_pairs(&t), expected);
}

/// The same shape across fan-outs and every contiguous drain window (all `lo..hi` pairs): after `remove_batch` the tree is
/// well-formed, a snapshot taken before it is unchanged, and a follow-up `remove` + `insert_batch` keeps
/// the tree well-formed with the right contents.
#[test]
fn remove_batch_keeps_the_tree_well_formed_for_any_window() {
    fn sweep<const L: usize, const B: usize>(n: u64) {
        let all: Vec<(u64, u64)> = (0..n).map(|d| (d, 0)).collect();
        for lo in 0..n {
            for hi in lo + 1..=n {
                let mut t = CowBTree::<L, B>::from_sorted(&all);
                // A snapshot sharing every page: the repair must only touch pages this write
                // made, never one the snapshot can still see.
                let snapshot = t.clone();
                t.remove_batch(&all[lo as usize..hi as usize]);
                check_invariants(&t, true);
                assert_eq!(
                    tree_pairs(&snapshot),
                    all,
                    "remove_batch changed a shared page"
                );
                check_invariants(&snapshot, true);
                let mut expected: Vec<(u64, u64)> = all
                    .iter()
                    .copied()
                    .filter(|&(d, _)| d < lo || d >= hi)
                    .collect();
                if let Some(&(k, d)) = expected.get(expected.len() / 2) {
                    assert!(t.remove(k, d));
                    expected.retain(|&p| p != (k, d));
                    check_invariants(&t, true);
                }
                t.insert_batch(&[(0, 1), (n, 1)]);
                check_invariants(&t, false);
                expected.extend([(0, 1), (n, 1)]);
                expected.sort_unstable();
                assert_eq!(tree_pairs(&t), expected, "<{L},{B}> n={n} drain {lo}..{hi}");
            }
        }
    }
    sweep::<2, 4>(96);
    sweep::<2, 5>(120);
    sweep::<2, 8>(200);
    sweep::<4, 4>(160);
}

/// `DOC_BYTES` is gated by `is_read_width`, so it must accept exactly the widths `read_width` can load —
/// and reject 3/5/6/7, which used to pass a `1..=8` assert and made `CowBTree::<256, 256, 3>` panic on
/// its second insert (`read_width` fell through to its 8-byte arm). Every accepted width round-trips.
#[test]
fn doc_bytes_accepts_exactly_the_readable_widths() {
    let accepted: Vec<usize> = (0..=16).filter(|&w| is_read_width(w)).collect();
    assert_eq!(accepted, vec![1, 2, 4, 8]);
    let bytes = 0x0807_0605_0403_0201u64.to_le_bytes();
    for w in accepted {
        let mask = if w == 8 {
            u64::MAX
        } else {
            (1u64 << (8 * w)) - 1
        };
        assert_eq!(
            read_width(&bytes, 0, w),
            0x0807_0605_0403_0201 & mask,
            "width {w}"
        );
    }
}

/// The 55 strings of a page the writer fills to 4050 bytes, as `(kept, [(byte, run length)…])`.
/// Dropping the 13 unkept ones shifts every later string's restart boundary (each
/// `RESTART_EVERY`-th string is stored whole), so two of the ~2284-byte keys that share all but
/// their last two bytes land on restarts: the 42 that stay re-encode to 5897 bytes, and no cut of
/// them fits two pages of `LEAF_BYTES`.
const NO_SPLIT_PAGE: &[(bool, &[(u8, usize)])] = &[
    (false, &[(b'b', 1), (b'a', 1), (b's', 1)]),
    (true, &[(b'b', 2), (b'a', 1)]),
    (false, &[(b'b', 2), (b'x', 1)]),
    (false, &[(b'b', 1), (b'c', 1), (b'h', 1)]),
    (false, &[(b'b', 1), (b'd', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'd', 2)]),
    (true, &[(b'b', 1), (b'f', 1), (b'q', 1)]),
    (false, &[(b'b', 1), (b'g', 1), (b'q', 1)]),
    (true, &[(b'b', 1), (b'j', 1), (b'z', 1)]),
    (false, &[(b'b', 1), (b'l', 1), (b'd', 1)]),
    (true, &[(b'b', 1), (b'n', 1), (b'd', 1)]),
    (false, &[(b'b', 1), (b'q', 1), (b'l', 1)]),
    (true, &[(b'b', 1), (b's', 1), (b'j', 1)]),
    (true, &[(b'b', 1), (b't', 1), (b'n', 1)]),
    (true, &[(b'b', 1), (b'x', 1), (b'i', 1)]),
    (true, &[(b'b', 1), (b'y', 1), (b'b', 1)]),
    (true, &[(b'b', 1), (b'z', 1)]),
    (true, &[(b'b', 1), (b'z', 1), (b'b', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 1), (b'c', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 1), (b'd', 1), (b'a', 1)]),
    (false, &[(b'b', 1), (b'z', 1), (b'e', 1), (b'a', 1)]),
    (false, &[(b'b', 1), (b'z', 1), (b'f', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 1), (b'g', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 1), (b'h', 1), (b'a', 1)]),
    (false, &[(b'b', 1), (b'z', 1), (b'i', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 1700), (b'j', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'k', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'l', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'm', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'n', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'o', 1), (b'a', 1)]),
    (true, &[(b'b', 1), (b'z', 2281), (b'p', 1), (b'a', 1)]),
    (false, &[(b'c', 1), (b'z', 1), (b'b', 1), (b'a', 1)]),
    (false, &[(b'c', 1), (b'z', 1), (b'd', 1), (b'a', 1)]),
    (false, &[(b'c', 1), (b'z', 1), (b'e', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 169)]),
    (true, &[(b'c', 1), (b'z', 173), (b'c', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 173), (b'f', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 189), (b'g', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 195), (b'h', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 201), (b'i', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 207), (b'j', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 213), (b'k', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 219), (b'l', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 227), (b'm', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 227), (b'n', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 227), (b'o', 1), (b'a', 1)]),
    (true, &[(b'c', 1), (b'z', 228), (b'p', 1), (b'a', 1)]),
    (true, &[(b'd', 1), (b'z', 125), (b'b', 1), (b'a', 1)]),
    (true, &[(b'd', 1), (b'z', 127), (b'c', 1), (b'a', 1)]),
    (true, &[(b'd', 1), (b'z', 164), (b'd', 1), (b'a', 1)]),
    (true, &[(b'd', 1), (b'z', 649), (b'e', 1), (b'a', 1)]),
    (true, &[(b'e', 1), (b'k', 1), (b'z', 1)]),
    (true, &[(b'e', 1), (b'z', 127)]),
    (true, &[(b'e', 1), (b'z', 518), (b'b', 1), (b'a', 1)]),
];

fn leaf_counts<P: Page, const B: usize>(
    n: &Node<P, B>,
    out: &mut Vec<usize>,
) {
    match n {
        Node::Leaf(l) => out.push(l.count()),
        Node::Branch(b) => b.children.iter().for_each(|c| leaf_counts(c, out)),
    }
}

/// A leaf emptied by `remove` next to a page that cannot be split in two must merge into it: the
/// pair once came back unchanged, leaving an empty non-root leaf (emptied leaf first) or panicking
/// on the empty page's `min` (emptied leaf last).
#[test]
fn str_remove_empties_a_leaf_beside_a_page_with_no_split() {
    let run_key = |runs: &[(u8, usize)]| -> ArcStr {
        let bytes: Vec<u8> = runs
            .iter()
            .flat_map(|&(b, n)| std::iter::repeat_n(b, n))
            .collect();
        ArcStr::from(String::from_utf8(bytes).unwrap())
    };
    for blocker in [
        format!("a{}", "y".repeat(4080)),
        format!("z{}", "y".repeat(1100)),
    ] {
        let blocker = ArcStr::from(blocker);
        let mut pairs: Vec<(ArcStr, u64)> = NO_SPLIT_PAGE
            .iter()
            .map(|(_, runs)| (run_key(runs), 1))
            .collect();
        pairs.push((blocker.clone(), 1));
        pairs.sort();
        let mut t: StrTree<4> = StrTree::from_sorted(&pairs);
        let mut leaves = vec![];
        leaf_counts(&t.root, &mut leaves);
        assert_eq!(
            leaves.len(),
            2,
            "the blocker sits in its own leaf: {leaves:?}"
        );
        for (kept, runs) in NO_SPLIT_PAGE {
            if !kept {
                assert!(t.remove(run_key(runs), 1));
            }
        }
        assert!(t.remove(blocker, 1));
        let mut leaves = vec![];
        leaf_counts(&t.root, &mut leaves);
        assert_eq!(leaves, vec![42], "one leaf holds the 42 kept strings");
        assert_eq!(t.len(), 42);
        let kept: Vec<ArcStr> = NO_SPLIT_PAGE
            .iter()
            .filter(|(k, _)| *k)
            .map(|(_, runs)| run_key(runs))
            .collect();
        for k in &kept {
            assert!(t.remove(k.clone(), 1));
        }
        assert!(t.is_empty());
    }
}
