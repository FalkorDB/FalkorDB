//! The lazy cursor over a string-keyed tree: the docs of the tuples whose string lies in a range.
//!
//! It owns a snapshot (a root clone), descends the branches by their separators as the `u64`
//! cursor does, and inside a page binary-searches the restart points before decoding forward, so a
//! seek decodes at most [`RESTART_EVERY`](super::str_leaf::RESTART_EVERY) strings of its page.

use std::ops::Bound;
use std::sync::Arc;

use arcstr::ArcStr;

use super::node::{Branch, Node};
use super::str_leaf::{Header, RESTART_EVERY, StrLeaf, get_varint, read_group_head, restart_key};
use super::{PageTree, StrTree};

/// A key range's ends.
pub type StrBounds = (Bound<ArcStr>, Bound<ArcStr>);

/// Where a cursor is inside one page.
#[derive(Default)]
struct PagePos {
    pos: usize,
    groups_left: usize,
    /// The current group's docs not yet read.
    docs_left: usize,
    /// The last doc read; a group's first doc is a delta from 0.
    prev_doc: u64,
    /// The current group's string.
    key: Vec<u8>,
}

/// The docs of the tuples whose string lies between two bounds, lazily, over the snapshot the
/// cursor was made on.
pub struct StrRange<const BRANCH_MAX: usize = 256> {
    /// The branches from the root to the current page, with the child taken in each.
    path: Vec<(Arc<Branch<StrLeaf, BRANCH_MAX>>, usize)>,
    page: Option<StrLeaf>,
    at: PagePos,
    hi: Bound<ArcStr>,
    done: bool,
}

/// How many bytes `a` and `b` start with alike.
fn common_prefix(
    a: &[u8],
    b: &[u8],
) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Append `bytes` to `key`.
fn push_bytes(
    key: &mut Vec<u8>,
    bytes: &[u8],
) {
    if bytes.len() <= 16 {
        // A short suffix (most are) copies faster byte by byte than through a `memcpy` call.
        for &b in bytes {
            key.push(b);
        }
    } else {
        key.extend_from_slice(bytes);
    }
}

impl<const BRANCH_MAX: usize> StrRange<BRANCH_MAX> {
    fn new(
        root: &Node<StrLeaf, BRANCH_MAX>,
        lo: &Bound<ArcStr>,
        hi: Bound<ArcStr>,
    ) -> Self {
        let mut it = Self {
            path: Vec::new(),
            page: None,
            at: PagePos::default(),
            hi,
            done: false,
        };
        // Descend to the page holding the first tuple at or after `lo`.
        let mut node = root.clone();
        loop {
            match node {
                Node::Leaf(page) => {
                    it.enter(page);
                    break;
                }
                Node::Branch(branch) => {
                    let c = match lo {
                        Bound::Included(k) => branch.child_index(k, 0),
                        Bound::Excluded(k) => branch.child_index(k, u64::MAX),
                        Bound::Unbounded => 0,
                    };
                    let child = branch.children[c].clone();
                    it.path.push((branch, c));
                    node = child;
                }
            }
        }
        let before_lo = |key: &[u8]| match lo {
            Bound::Included(k) => key < k.as_bytes(),
            Bound::Excluded(k) => key <= k.as_bytes(),
            Bound::Unbounded => false,
        };
        if !matches!(lo, Bound::Unbounded) {
            it.seek_restart(before_lo);
        }
        if !it.load_group() {
            it.done = true;
            return it;
        }
        while before_lo(&it.at.key) {
            if !it.skip_group() {
                it.done = true;
                return it;
            }
        }
        if it.past_hi() {
            it.done = true;
        }
        it
    }

    fn enter(
        &mut self,
        page: StrLeaf,
    ) {
        let h = Header::read(&page.blob);
        // Keep the string buffer: a seeking reader enters many pages.
        let mut key = std::mem::take(&mut self.at.key);
        key.clear();
        self.at = PagePos {
            pos: h.data(),
            groups_left: h.groups,
            key,
            ..PagePos::default()
        };
        self.page = Some(page);
    }

    /// Move the cursor to the last restart of its page whose string comes before `lo`, when that
    /// restart is ahead of it: the strings from there to the first one at or after `lo` are fewer
    /// than a restart interval. A cursor already past that restart stays, nearer still.
    fn seek_restart(
        &mut self,
        before_lo: impl Fn(&[u8]) -> bool,
    ) {
        let blob = &self.page.as_ref().expect("a cursor in a page").blob;
        let h = Header::read(blob);
        // A target before the restart after the cursor is nearer by decoding on: one comparison
        // rather than the search. (The restart of the group the cursor is in may lie behind it.)
        let next = (h.groups - self.at.groups_left) / RESTART_EVERY + 1;
        if self.at.pos > h.data() && next < h.restarts() && !before_lo(restart_key(blob, h, next)) {
            return;
        }
        // The restarts whose string comes before `lo` are a prefix of them.
        let (mut lo, mut hi) = (0, h.restarts());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if before_lo(restart_key(blob, h, mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 1 {
            let r = lo - 1;
            let pos = h.data() + Header::restart_offset(blob, r);
            if pos > self.at.pos {
                self.at.pos = pos;
                self.at.groups_left = h.groups - r * RESTART_EVERY;
                self.at.docs_left = 0;
                self.at.key.clear();
            }
        }
    }

    /// Move to the next page, if any.
    fn next_page(&mut self) -> bool {
        while let Some((branch, c)) = self.path.pop() {
            if c + 1 < branch.children.len() {
                let mut node = branch.children[c + 1].clone();
                self.path.push((branch, c + 1));
                loop {
                    match node {
                        Node::Leaf(page) => {
                            self.enter(page);
                            return true;
                        }
                        Node::Branch(b) => {
                            let first = b.children[0].clone();
                            self.path.push((b, 0));
                            node = first;
                        }
                    }
                }
            }
        }
        false
    }

    /// Read the next group's string and doc count, moving to the next page if this one is spent.
    fn load_group(&mut self) -> bool {
        while self.at.groups_left == 0 {
            if !self.next_page() {
                return false;
            }
        }
        let blob = &self.page.as_ref().expect("a cursor in a page").blob;
        let at = &mut self.at;
        let head = read_group_head(blob, &mut at.pos);
        at.key.truncate(head.shared);
        push_bytes(&mut at.key, &blob[head.suffix]);
        at.docs_left = head.docs;
        at.prev_doc = 0;
        at.groups_left -= 1;
        true
    }

    /// Skip the rest of the current group and load the next one.
    fn skip_group(&mut self) -> bool {
        let blob = &self.page.as_ref().expect("a cursor in a page").blob;
        for _ in 0..self.at.docs_left {
            get_varint(blob, &mut self.at.pos);
        }
        self.at.docs_left = 0;
        self.load_group()
    }

    /// The string of the tuple [`next`](Iterator::next) last yielded: what a reader walking the
    /// strings themselves (the text kind's dictionary) is after.
    #[must_use]
    pub fn current_key(&self) -> &[u8] {
        &self.at.key
    }

    /// Move forward to the first tuple whose string is at or after `lo`, as a new cursor from `lo`
    /// would start, but reusing this one: only the levels below where `lo` leaves the current path
    /// are descended again, and a `lo` in the current page does not leave it. `lo` must come after
    /// the current string. Bytes, not a string: a bound need not be valid UTF-8.
    pub fn seek(
        &mut self,
        lo: &[u8],
    ) {
        // Targets are mostly near (a walk of neighbouring strings), and reading on costs less than
        // finding out whether to jump.
        const NEAR: usize = 3;
        let key = &self.at.key[..];
        if self.done || self.at.docs_left > 0 && key >= lo {
            return;
        }
        let mut shared = common_prefix(key, lo);
        if self.read_to(lo, &mut shared, NEAR) {
            return;
        }
        let before = |(k, d): &(ArcStr, u64)| (k.as_bytes(), *d) <= (lo, 0);
        // The target comes after the current tuple, so a node of the path holds it if it comes
        // before the node's right separator: one comparison a level, from the page up, until one
        // does. The topmost node left is where the way down changes. (A last child has no right
        // separator of its own: it ends where its parent does.)
        let mut leaves = None;
        for (level, (branch, c)) in self.path.iter().enumerate().rev() {
            match branch.seps.get(*c) {
                Some(sep) if before(sep) => leaves = Some(level),
                Some(_) => break,
                None => {}
            }
        }
        if let Some(level) = leaves {
            self.path.truncate(level + 1);
            let (branch, c) = self.path.last_mut().expect("a level");
            *c += branch.seps[*c..].partition_point(before);
            let mut node = branch.children[*c].clone();
            loop {
                match node {
                    Node::Leaf(page) => {
                        self.enter(page);
                        break;
                    }
                    Node::Branch(branch) => {
                        let c = branch.seps.partition_point(before);
                        let child = branch.children[c].clone();
                        self.path.push((branch, c));
                        node = child;
                    }
                }
            }
        }
        self.seek_restart(|key| key < lo);
        // Both a new page and a restart start from an empty string.
        if self.at.key.is_empty() {
            shared = 0;
        }
        self.read_to(lo, &mut shared, usize::MAX);
    }

    /// Read past up to `limit` groups to the first whose string is at or after `lo`, leaving its
    /// docs unread. Whether it got there, or to the cursor's end; if not, every group read is
    /// before `lo`.
    ///
    /// `shared` is how many bytes the current string, which is before `lo`, shares with it. Strings
    /// are stored by what they share with the one before, so one that shares more than that with
    /// the current string differs from `lo` at the same byte and is before it too: it is passed
    /// without being compared or put together. The string kept is then only right in its first
    /// `shared` bytes, which is all the next one to be put together takes from it.
    fn read_to(
        &mut self,
        lo: &[u8],
        shared: &mut usize,
        limit: usize,
    ) -> bool {
        for _ in 0..limit {
            while self.at.groups_left == 0 {
                if !self.next_page() {
                    self.done = true;
                    return true;
                }
            }
            let blob = &self.page.as_ref().expect("a cursor in a page").blob;
            let at = &mut self.at;
            for _ in 0..at.docs_left {
                get_varint(blob, &mut at.pos);
            }
            let head = read_group_head(blob, &mut at.pos);
            at.docs_left = head.docs;
            at.prev_doc = 0;
            at.groups_left -= 1;
            if head.shared > *shared {
                continue;
            }
            // A restart's string is stored whole, whatever it shares with the one before.
            let kept = head.shared;
            at.key.truncate(kept);
            push_bytes(&mut at.key, &blob[head.suffix]);
            if kept == *shared || kept == 0 {
                *shared = kept + common_prefix(&at.key[kept..], &lo[kept..]);
                if at.key[*shared..] < lo[*shared..] {
                    continue;
                }
            }
            // Otherwise it parts from the current string before `lo` does, and upwards.
            self.done = self.past_hi();
            return true;
        }
        false
    }

    fn past_hi(&self) -> bool {
        let key = &self.at.key[..];
        match &self.hi {
            Bound::Included(k) => key > k.as_bytes(),
            Bound::Excluded(k) => key >= k.as_bytes(),
            Bound::Unbounded => false,
        }
    }
}

impl<const BRANCH_MAX: usize> Iterator for StrRange<BRANCH_MAX> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        while !self.done {
            if self.at.docs_left > 0 {
                let page = self.page.as_ref().expect("a cursor in a page");
                self.at.prev_doc += get_varint(&page.blob, &mut self.at.pos);
                self.at.docs_left -= 1;
                return Some(self.at.prev_doc);
            }
            self.done = !self.load_group() || self.past_hi();
        }
        None
    }
}

/// The docs of several disjoint key ranges, one cursor after another, each opened only once the
/// one before it is spent, all over one snapshot taken when this was made.
pub struct StrRanges<const BRANCH_MAX: usize = 256> {
    tree: StrTree<BRANCH_MAX>,
    ranges: std::vec::IntoIter<StrBounds>,
    current: Option<StrRange<BRANCH_MAX>>,
}

impl<const BRANCH_MAX: usize> StrRanges<BRANCH_MAX> {
    /// The docs of `ranges`, which must not overlap, so no doc is yielded twice.
    #[must_use]
    pub fn new(
        tree: &StrTree<BRANCH_MAX>,
        ranges: Vec<StrBounds>,
    ) -> Self {
        Self {
            tree: tree.clone(),
            ranges: ranges.into_iter(),
            current: None,
        }
    }
}

impl<const BRANCH_MAX: usize> Iterator for StrRanges<BRANCH_MAX> {
    type Item = u64;

    // Kept out of line: inlined, the string cursor bloats `DocIter::next` enough that the numeric
    // cursor's `next` stops being inlined into it, and every numeric row pays for it (measured:
    // +3.8% instructions on a 10k-row numeric range scan).
    #[inline(never)]
    fn next(&mut self) -> Option<u64> {
        loop {
            if let Some(d) = self.current.as_mut().and_then(Iterator::next) {
                return Some(d);
            }
            let (lo, hi) = self.ranges.next()?;
            self.current = Some(self.tree.range(&lo, hi));
        }
    }
}

/// The string tree's reads: a cursor over a range of strings, and the tuples for tests.
impl<const BRANCH_MAX: usize> PageTree<StrLeaf, BRANCH_MAX> {
    /// The docs under every string from `lo` to `hi`, in string then doc order, over a snapshot.
    #[must_use]
    pub fn range(
        &self,
        lo: &Bound<ArcStr>,
        hi: Bound<ArcStr>,
    ) -> StrRange<BRANCH_MAX> {
        StrRange::new(&self.root, lo, hi)
    }

    /// The docs under `key`, in doc order.
    #[must_use]
    pub fn point(
        &self,
        key: &ArcStr,
    ) -> StrRange<BRANCH_MAX> {
        self.range(&Bound::Included(key.clone()), Bound::Included(key.clone()))
    }
}

/// The string tree's test helpers: every tuple, and the pages' shape.
#[cfg(test)]
impl<const BRANCH_MAX: usize> PageTree<StrLeaf, BRANCH_MAX> {
    /// Every tuple, in order.
    #[must_use]
    pub fn tuples(&self) -> Vec<(Vec<u8>, u64)> {
        fn walk<const B: usize>(
            n: &Node<StrLeaf, B>,
            out: &mut Vec<(Vec<u8>, u64)>,
        ) {
            match n {
                Node::Leaf(page) => out.extend(page.tuples()),
                Node::Branch(b) => b.children.iter().for_each(|c| walk(c, out)),
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }

    /// Every page's size in tuples and bytes, and the tree's height. Asserts every page sits at
    /// one depth.
    #[must_use]
    pub fn shape(&self) -> (Vec<(usize, usize)>, usize) {
        fn walk<const B: usize>(
            n: &Node<StrLeaf, B>,
            depth: usize,
            out: &mut Vec<(usize, usize)>,
            depths: &mut Vec<usize>,
        ) {
            match n {
                Node::Leaf(page) => {
                    out.push(page.shape());
                    depths.push(depth);
                }
                Node::Branch(b) => b
                    .children
                    .iter()
                    .for_each(|c| walk(c, depth + 1, out, depths)),
            }
        }
        let (mut pages, mut depths) = (Vec::new(), Vec::new());
        walk(&self.root, 0, &mut pages, &mut depths);
        depths.dedup();
        assert!(depths.len() <= 1, "every page is at one depth");
        (pages, depths.first().copied().unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::super::str_leaf::{LEAF_BYTES, LEAF_MAX};
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::collections::BTreeSet;

    fn key(i: u32) -> String {
        // Shared prefixes, lengths 0..40, an occasional NUL: what prefix compression must survive.
        let mut k = format!("{:x}", i % 997);
        if i.is_multiple_of(7) {
            k.push('\0');
        }
        if i.is_multiple_of(11) {
            k.extend(std::iter::repeat_n('z', (i % 40) as usize));
        }
        k
    }

    fn as_tuples(v: &[(String, u64)]) -> Vec<(ArcStr, u64)> {
        v.iter()
            .map(|(k, d)| (ArcStr::from(k.as_str()), *d))
            .collect()
    }

    fn bytes(set: &BTreeSet<(String, u64)>) -> Vec<(Vec<u8>, u64)> {
        set.iter()
            .map(|(k, d)| (k.as_bytes().to_vec(), *d))
            .collect()
    }

    fn model_range(
        set: &BTreeSet<(String, u64)>,
        lo: &Bound<ArcStr>,
        hi: &Bound<ArcStr>,
    ) -> Vec<u64> {
        set.iter()
            .filter(|(k, _)| match lo {
                Bound::Included(l) => k.as_str() >= l.as_str(),
                Bound::Excluded(l) => k.as_str() > l.as_str(),
                Bound::Unbounded => true,
            })
            .filter(|(k, _)| match hi {
                Bound::Included(h) => k.as_str() <= h.as_str(),
                Bound::Excluded(h) => k.as_str() < h.as_str(),
                Bound::Unbounded => true,
            })
            .map(|(_, d)| *d)
            .collect()
    }

    fn bound(
        rng: &mut StdRng,
        k: String,
    ) -> Bound<ArcStr> {
        match rng.random_range(0..3) {
            0 => Bound::Included(ArcStr::from(k)),
            1 => Bound::Excluded(ArcStr::from(k)),
            _ => Bound::Unbounded,
        }
    }

    /// Random batches and single inserts and removes against a sorted set: the tuples, every kind
    /// of range bound, point lookups, the shape (one depth, no page over its limits), and that a
    /// snapshot taken before a write still reads as it did.
    #[test]
    fn matches_a_sorted_set_under_random_writes() {
        let mut rng = StdRng::seed_from_u64(0x5eed);
        let mut tree = StrTree::<8>::default();
        let mut model: BTreeSet<(String, u64)> = BTreeSet::new();
        for round in 0..300 {
            let snapshot = (tree.clone(), bytes(&model));
            let add = rng.random_range(0..3) != 0;
            let n = rng.random_range(1..400);
            let mut batch: BTreeSet<(String, u64)> = BTreeSet::new();
            for _ in 0..n {
                let t = if !add && !model.is_empty() && rng.random_range(0..4) != 0 {
                    let i = rng.random_range(0..model.len());
                    model.iter().nth(i).cloned().expect("in range")
                } else {
                    // Hot strings get many docs, so a string spans pages.
                    let k = if rng.random_range(0..5) == 0 {
                        key(3)
                    } else {
                        key(rng.random_range(0..5000))
                    };
                    (k, rng.random_range(0..50_000))
                };
                batch.insert(t);
            }
            let batch: Vec<_> = batch.into_iter().collect();
            if round % 10 == 9 {
                // Every tenth round goes one tuple at a time, through the single-tuple paths.
                for (k, d) in &batch {
                    if add {
                        assert_eq!(
                            tree.insert(ArcStr::from(k.as_str()), *d),
                            model.insert((k.clone(), *d))
                        );
                    } else {
                        assert_eq!(
                            tree.remove(ArcStr::from(k.as_str()), *d),
                            model.remove(&(k.clone(), *d))
                        );
                    }
                }
            } else if add {
                tree.insert_batch(&as_tuples(&batch));
                model.extend(batch.iter().cloned());
            } else {
                tree.remove_batch(&as_tuples(&batch));
                for t in &batch {
                    model.remove(t);
                }
            }
            assert_eq!(tree.tuples(), bytes(&model), "round {round}");
            assert_eq!(
                snapshot.0.tuples(),
                snapshot.1,
                "a snapshot is not disturbed"
            );
            let (pages, _) = tree.shape();
            for (t, b) in &pages {
                assert!(*t <= LEAF_MAX, "a page of {t} tuples");
                assert!(*b <= LEAF_BYTES + 64, "a page of {b} bytes");
            }
            for _ in 0..20 {
                let k = key(rng.random_range(0..5000));
                let lo = bound(&mut rng, k);
                let k = key(rng.random_range(0..5000));
                let hi = bound(&mut rng, k);
                let got: Vec<u64> = tree.range(&lo, hi.clone()).collect();
                assert_eq!(got, model_range(&model, &lo, &hi), "round {round}");
            }
            // A cursor seeking forward reads as a fresh one from the same bound.
            let mut cur = tree.range(&Bound::Unbounded, Bound::Unbounded);
            for _ in 0..10 {
                for _ in 0..rng.random_range(0..5) {
                    cur.next();
                }
                let k = key(rng.random_range(0..5000));
                if k.as_bytes() <= cur.current_key() {
                    continue;
                }
                cur.seek(k.as_bytes());
                let want: Vec<u64> = model
                    .range((k.clone(), 0)..)
                    .take(30)
                    .map(|(_, d)| *d)
                    .collect();
                let got: Vec<u64> = cur.by_ref().take(30).collect();
                assert_eq!(got, want, "round {round} seek {k}");
            }
            let k = key(rng.random_range(0..5000));
            let want: Vec<u64> = model
                .iter()
                .filter(|(mk, _)| *mk == k)
                .map(|(_, d)| *d)
                .collect();
            assert_eq!(tree.point(&ArcStr::from(k)).collect::<Vec<_>>(), want);
        }
        let all = as_tuples(&model.iter().cloned().collect::<Vec<_>>());
        tree.remove_batch(&all);
        assert!(
            tree.is_empty(),
            "the tree is empty, not a tree of empty pages"
        );
    }

    /// One string held by many entities spans pages, and is still read whole by a point lookup.
    #[test]
    fn a_string_held_by_many_entities_spans_pages() {
        let k = ArcStr::from("status:pending");
        let tuples: Vec<(ArcStr, u64)> = (0..10_000u64).map(|d| (k.clone(), d * 3)).collect();
        let tree = StrTree::<256>::from_sorted(&tuples);
        let (pages, height) = tree.shape();
        assert!(pages.len() > 1 && height >= 1);
        assert_eq!(
            tree.point(&k).collect::<Vec<_>>(),
            (0..10_000u64).map(|d| d * 3).collect::<Vec<_>>()
        );
        assert_eq!(tree.point(&ArcStr::from("status:pendin")).count(), 0);
        assert_eq!(tree.point(&ArcStr::from("status:pending!")).count(), 0);
    }

    /// A string longer than a page's byte budget gets a page of its own, through a bulk build and
    /// through a single insert, and is found.
    #[test]
    fn a_string_longer_than_a_page() {
        let long = ArcStr::from("q".repeat(3 * LEAF_BYTES));
        let tuples = vec![
            (ArcStr::from("a"), 1),
            (long.clone(), 2),
            (ArcStr::from("r"), 3),
        ];
        let tree = StrTree::<256>::from_sorted(&tuples);
        assert_eq!(tree.point(&long).collect::<Vec<_>>(), vec![2]);
        let mut grown = StrTree::<256>::default();
        for (k, d) in &tuples {
            assert!(grown.insert(k.clone(), *d));
        }
        assert_eq!(grown.tuples(), tree.tuples());
        assert_eq!(grown.point(&long).collect::<Vec<_>>(), vec![2]);
    }

    /// Removing from a short-key page that neighbours an oversized-string page must finish: the pair
    /// cannot be merged, so the rebalance has to leave it as it is rather than retry it.
    #[test]
    fn removing_beside_an_oversized_page_terminates() {
        let long = ArcStr::from("z".repeat(5000));
        let tuples = vec![
            (ArcStr::from("a"), 0),
            (ArcStr::from("b"), 1),
            (long.clone(), 2),
        ];
        let mut tree = StrTree::<8>::from_sorted(&tuples);
        tree.remove_batch(&[(ArcStr::from("a"), 0)]);
        assert_eq!(tree.tuples().len(), 2);
        assert_eq!(tree.point(&long).collect::<Vec<_>>(), vec![2]);
        // The single-tuple path too.
        let mut tree = StrTree::<8>::from_sorted(&tuples);
        assert!(tree.remove(ArcStr::from("a"), 0));
        assert_eq!(tree.tuples().len(), 2);
        // And with the oversized page emptied last.
        assert!(tree.remove(ArcStr::from("b"), 1));
        assert_eq!(tree.point(&long).collect::<Vec<_>>(), vec![2]);
    }

    /// The mirror of the above: the oversized page is the left neighbour of the underfull last
    /// child, which must not be re-paired with it forever.
    #[test]
    fn removing_before_an_oversized_page_terminates() {
        let long = ArcStr::from("a".repeat(5000));
        let tuples = vec![
            (long.clone(), 0),
            (ArcStr::from("y"), 1),
            (ArcStr::from("z"), 2),
        ];
        let mut tree = StrTree::<8>::from_sorted(&tuples);
        tree.remove_batch(&[(ArcStr::from("y"), 1)]);
        assert_eq!(tree.tuples().len(), 2);
        assert_eq!(tree.point(&long).collect::<Vec<_>>(), vec![0]);
        assert_eq!(tree.point(&ArcStr::from("z")).collect::<Vec<_>>(), vec![2]);
    }

    /// A batch that repeats a tuple stores it once: a point lookup yields each doc once.
    #[test]
    fn a_repeated_tuple_in_a_batch_is_stored_once() {
        let k = ArcStr::from("dup");
        let mut tree = StrTree::<8>::default();
        tree.insert_batch(&[(k.clone(), 1), (k.clone(), 1), (k.clone(), 2)]);
        assert_eq!(tree.point(&k).collect::<Vec<_>>(), vec![1, 2]);
        let page = StrTree::<8>::from_sorted(&[(ArcStr::from("a"), 5)]);
        let mut tree = page;
        let other = ArcStr::from("b");
        tree.insert_batch(&[(other.clone(), 7), (other.clone(), 7)]);
        assert_eq!(tree.point(&other).collect::<Vec<_>>(), vec![7]);
    }

    /// Pages are filled to a limit measured on their bytes as written, not to an estimate: a
    /// build of ~45-byte URLs leaves no page under the merge threshold, every page holds
    /// [`LEAF_MAX`] tuples or close to [`LEAF_BYTES`], and alternating removes and re-inserts
    /// of every 7th tuple neither multiplies nor merges pages.
    #[test]
    fn built_pages_fill_to_their_limits_and_stay_put_under_churn() {
        let n = 50_000u64;
        let mut urls: Vec<(ArcStr, u64)> = (0..n)
            .map(|i| {
                let url = format!("https://example.com/articles/{:08}/{i:x}", i * 7919 % n);
                (ArcStr::from(url), i)
            })
            .collect();
        urls.sort();
        let mut tree = StrTree::<256>::from_sorted(&urls);
        let (pages, _) = tree.shape();
        let (all_but_last, _) = pages.split_at(pages.len() - 1);
        for &(t, b) in all_but_last {
            assert!(
                t == LEAF_MAX || b + 64 > LEAF_BYTES,
                "a built page of {t} tuples and {b} bytes"
            );
        }
        let some: Vec<_> = urls.iter().step_by(7).cloned().collect();
        for _ in 0..5 {
            tree.remove_batch(&some);
            tree.insert_batch(&some);
        }
        let (after, _) = tree.shape();
        assert!(
            after.len() <= pages.len() * 11 / 10,
            "{} pages after churn, {} built",
            after.len(),
            pages.len()
        );
        assert_eq!(tree.tuples().len(), urls.len());
    }

    /// Each string is stored once per page, so a repeated string costs about a doc per entity.
    #[test]
    fn a_repeated_string_costs_about_a_doc_per_entity() {
        let k = ArcStr::from("a-fairly-long-repeated-tag-value");
        let tuples: Vec<(ArcStr, u64)> = (0..100_000u64).map(|d| (k.clone(), d)).collect();
        let tree = StrTree::<256>::from_sorted(&tuples);
        let per = tree.heap_bytes() as f64 / 100_000.0;
        assert!(per < 2.0, "{per} bytes per tuple");
    }
}
