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
use crate::index::falkordb::ftspike::paged::{PAGE, Part, touch};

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
/// SPIKE P22: count a branch the cursor passes through as one page touched.
#[inline]
fn spike_touch_branch<const BRANCH_MAX: usize>(branch: &Arc<Branch<StrLeaf, BRANCH_MAX>>) {
    touch(Part::TreeBranches, Arc::as_ptr(branch) as usize, PAGE);
}

pub struct StrRange<const BRANCH_MAX: usize = 256> {
    /// The branches from the root to the current page, with the child taken in each.
    path: Vec<(Arc<Branch<StrLeaf, BRANCH_MAX>>, usize)>,
    page: Option<StrLeaf>,
    at: PagePos,
    hi: Bound<ArcStr>,
    done: bool,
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
                    spike_touch_branch(&branch);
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
        // SPIKE P22: count the leaf as pages touched (its bytes, rounded up to 4 KiB pages).
        touch(Part::TreeLeaves, page.blob.as_ptr() as usize, page.blob.len());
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
                spike_touch_branch(&branch);
                self.path.push((branch, c + 1));
                loop {
                    match node {
                        Node::Leaf(page) => {
                            self.enter(page);
                            return true;
                        }
                        Node::Branch(b) => {
                            let first = b.children[0].clone();
                            spike_touch_branch(&b);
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
        let suffix = &blob[head.suffix];
        if suffix.len() <= 16 {
            // A short suffix (most are) copies faster byte by byte than through a `memcpy` call.
            for &b in suffix {
                at.key.push(b);
            }
        } else {
            at.key.extend_from_slice(suffix);
        }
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

    /// The string of the tuple [`next`](Iterator::next) last yielded: a doc's own key, for a
    /// reader that keeps data in the key (the text kind keeps a term's frequencies there).
    #[must_use]
    pub fn current_key(&self) -> &[u8] {
        &self.at.key
    }

    /// Skip the docs left under the current string: the next [`next`](Iterator::next) yields the
    /// first doc of the string after it. Lets a reader walk the distinct strings of a range (the
    /// text kind's fuzzy match tests each term once) without decoding every doc.
    pub fn skip_current_group(&mut self) {
        if let Some(page) = self.page.as_ref() {
            for _ in 0..self.at.docs_left {
                get_varint(&page.blob, &mut self.at.pos);
            }
        }
        self.at.docs_left = 0;
    }

    /// Move forward to the first tuple whose string is at or after `lo`, as a new cursor from `lo`
    /// would start, but reusing this one: only the levels below where `lo` leaves the current path
    /// are descended again, and a `lo` in the current page does not leave it. `lo` must come after
    /// the current string. Bytes, not a string: a bound need not be valid UTF-8.
    pub fn seek(
        &mut self,
        lo: &[u8],
    ) {
        self.seek_tuple(lo, 0);
    }

    /// [`seek`](Self::seek) to the first tuple at or after `(lo, doc)`: within string `lo`, past
    /// its docs below `doc`. `(lo, doc)` must come after the current tuple.
    pub fn seek_tuple(
        &mut self,
        lo: &[u8],
        doc: u64,
    ) {
        if self.done {
            return;
        }
        let child_for = |branch: &Branch<StrLeaf, BRANCH_MAX>| {
            branch
                .seps
                .partition_point(|(k, d)| (k.as_bytes(), *d) <= (lo, doc))
        };
        // The target comes after the current tuple, so it is in the current page when it comes
        // before the page's right separator: no level needs checking.
        let in_page = self.path.last().is_none_or(|(branch, c)| {
            branch
                .seps
                .get(*c)
                .is_some_and(|(k, d)| (lo, doc) < (k.as_bytes(), *d))
        });
        if in_page && doc > 0 && self.at.docs_left > 0 && self.at.key == lo {
            // Already in `lo`'s group and the target is ahead in it or past it: skip forward
            // from here rather than decode the group again from its start.
            self.skip_docs_below(doc);
            return;
        }
        let leaves = if in_page {
            None
        } else {
            self.path
                .iter()
                .position(|(branch, c)| child_for(branch) != *c)
        };
        match leaves {
            // In the page: decode on from where the cursor is, or from a restart ahead of it.
            None => {}
            Some(level) => {
                self.path.truncate(level + 1);
                let (branch, c) = self.path.last_mut().expect("a level");
                *c = child_for(branch);
                let mut node = branch.children[*c].clone();
                loop {
                    match node {
                        Node::Leaf(page) => {
                            self.enter(page);
                            break;
                        }
                        Node::Branch(branch) => {
                            let c = child_for(&branch);
                            let child = branch.children[c].clone();
                            spike_touch_branch(&branch);
                            self.path.push((branch, c));
                            node = child;
                        }
                    }
                }
            }
        }
        let before_lo = |key: &[u8]| key < lo;
        self.seek_restart(before_lo);
        // A group at or after `lo` with docs left is where the target is (or is past it);
        // otherwise the rest of the current group, if any, is before it.
        if self.at.docs_left == 0 || before_lo(&self.at.key) {
            if !self.skip_group() {
                self.done = true;
                return;
            }
            while before_lo(&self.at.key) {
                if !self.skip_group() {
                    self.done = true;
                    return;
                }
            }
        }
        if doc > 0 && self.at.key == lo {
            self.skip_docs_below(doc);
        } else if self.past_hi() {
            self.done = true;
        }
    }

    /// Past the current group's docs below `doc`, leaving the first one at or above it unread.
    /// The page holds every doc of the group's string below the next page's separator, so if
    /// none here is at or above `doc`, the next group (or page) starts after the target.
    fn skip_docs_below(
        &mut self,
        doc: u64,
    ) {
        let blob = &self.page.as_ref().expect("a cursor in a page").blob;
        while self.at.docs_left > 0 {
            let mut pos = self.at.pos;
            let d = self.at.prev_doc + get_varint(blob, &mut pos);
            if d >= doc {
                break;
            }
            (self.at.pos, self.at.prev_doc) = (pos, d);
            self.at.docs_left -= 1;
        }
        if self.at.docs_left == 0 && !self.load_group() {
            self.done = true;
            return;
        }
        if self.past_hi() {
            self.done = true;
        }
    }

    /// Whether the next tuple's string is `key`: the cursor is in `key`'s run with docs of it
    /// left to read.
    #[must_use]
    pub fn at_key(
        &self,
        key: &[u8],
    ) -> bool {
        !self.done && self.at.docs_left > 0 && self.at.key == key
    }

    /// The docs of the current string not yet read, through `f`, in order: the rest of its run,
    /// across pages. Strings are compared only where a page's group of it ends, not per doc. Leaves
    /// the cursor at the next string's first tuple, unread.
    pub fn drain_run(
        &mut self,
        mut f: impl FnMut(u64),
    ) {
        if self.done {
            return;
        }
        let run = self.at.key.clone();
        loop {
            let blob = &self.page.as_ref().expect("a cursor in a page").blob;
            while self.at.docs_left > 0 {
                self.at.prev_doc += get_varint(blob, &mut self.at.pos);
                self.at.docs_left -= 1;
                f(self.at.prev_doc);
            }
            if !self.load_group() {
                self.done = true;
                return;
            }
            if self.at.key != run {
                self.done = self.past_hi();
                return;
            }
        }
    }

    /// How many docs of the current string are not yet read, the rest of its run, counted from
    /// the page headers its run spans: no doc is decoded. Spends the cursor.
    #[must_use]
    pub fn count_run(mut self) -> usize {
        if self.done {
            return 0;
        }
        let mut n = self.at.docs_left;
        let run = std::mem::take(&mut self.at.key);
        // A run that is not its page's last group ends in that page; one that is may go on as the
        // next page's first group.
        while self.at.groups_left == 0 && self.next_page() {
            let blob = &self.page.as_ref().expect("a cursor in a page").blob;
            let head = read_group_head(blob, &mut self.at.pos);
            // A page's first group is a restart: its string is stored whole.
            if blob[head.suffix] != run[..] {
                break;
            }
            n += head.docs;
            self.at.groups_left -= 1;
            self.at.pos = blob.len(); // nothing more of this page is read
        }
        n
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
                let doc = rng.random_range(0..50_000);
                cur.seek_tuple(k.as_bytes(), doc);
                let want: Vec<u64> = model
                    .range((k.clone(), doc)..)
                    .take(30)
                    .map(|(_, d)| *d)
                    .collect();
                let got: Vec<u64> = cur.by_ref().take(30).collect();
                assert_eq!(got, want, "round {round} seek ({k}, {doc})");
            }
            // A string's run, drained and counted, is its docs.
            for k in [key(3), key(rng.random_range(0..5000))] {
                let want: Vec<u64> = model
                    .iter()
                    .filter(|(mk, _)| *mk == k)
                    .map(|(_, d)| *d)
                    .collect();
                let lo = Bound::Included(ArcStr::from(k.as_str()));
                let mut cur = tree.range(&lo, Bound::Unbounded);
                let mut got = Vec::new();
                if cur.at_key(k.as_bytes()) {
                    cur.drain_run(|d| got.push(d));
                }
                assert_eq!(got, want, "round {round} drain {k}");
                let cur = tree.range(&lo, Bound::Unbounded);
                let n = if cur.at_key(k.as_bytes()) {
                    cur.count_run()
                } else {
                    0
                };
                assert_eq!(n, want.len(), "round {round} count {k}");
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
