//! Internal tree nodes: branches and the leaf/branch [`Node`] enum, with the single + batched
//! insert/remove/combine machinery and the bottom-up builders.

use std::sync::Arc;

use super::page::{Combined, Page, PageInsert, Tuple};

/// A tree node: either a leaf (a byte blob of sorted tuples) or an internal branch.
///
/// Both variants are `Arc`-wrapped, so cloning a node — and therefore a whole tree version — is an
/// `O(1)` reference-count bump that shares all underlying pages.
#[derive(Clone)]
pub(super) enum Node<P: Page, const BRANCH_MAX: usize> {
    /// A leaf page of sorted `(key, doc)` tuples — see [`Page`].
    Leaf(P),
    Branch(Arc<Branch<P, BRANCH_MAX>>),
}

/// An internal node: separator keys plus child pointers. `seps[i]` is the minimum `(key, doc)` of
/// `children[i + 1]`, so `seps.len() == children.len() - 1`.
#[derive(Clone)]
pub(super) struct Branch<P: Page, const BRANCH_MAX: usize> {
    pub(super) seps: Vec<Tuple<P::Key>>,
    pub(super) children: Vec<Node<P, BRANCH_MAX>>,
}

// ---- node-operation results ------------------------------------------------------------------

/// A node that split under an insert: the new right siblings, each with the separator promoted to
/// the parent before it. A branch splits into two; a page whose keys vary in width can split into
/// more (a key longer than a page's byte budget gets a page of its own).
pub(super) struct Split<P: Page, const BRANCH_MAX: usize> {
    pub(super) rights: Vec<(Tuple<P::Key>, Node<P, BRANCH_MAX>)>,
}

// ---- bottom-up builders (used by bulk build and batched insert) ------------------------------

/// Group `children` into branch pages of at most `BRANCH_MAX`, one separator per adjacent pair
/// (the separator is the minimum `(key, doc)` of the right child).
///
/// Every emitted branch gets **at least two children**: a lone single-child branch has no sibling, so a
/// later delete that underflowed its only child could not rebalance it (see [`Branch::rebalance`]). The
/// only way `chunks(BRANCH_MAX)` would leave a singleton is a trailing remainder of exactly 1, i.e. an
/// input length of `BRANCH_MAX + 1`; that case is split as `BRANCH_MAX - 1` + `2` instead.
fn pack_branches<P: Page, const BRANCH_MAX: usize>(
    children: &[Node<P, BRANCH_MAX>]
) -> Vec<Node<P, BRANCH_MAX>> {
    pack_branches_with(children, &[])
}

/// [`pack_branches`], with `known[i]` (where it is `Some`) a separator already known to bound
/// `children[i]` from below: `max(children[i - 1]) < known[i] <= min(children[i])`. Only the other
/// children's minima are computed — a string page's minimum is decoded and allocated, so repacking
/// a wide branch for one touched child would otherwise pay that for every child.
fn pack_branches_with<P: Page, const BRANCH_MAX: usize>(
    children: &[Node<P, BRANCH_MAX>],
    known: &[Option<Tuple<P::Key>>],
) -> Vec<Node<P, BRANCH_MAX>> {
    let sep_of = |i: usize| match known.get(i) {
        Some(Some(sep)) => sep.clone(),
        _ => children[i].min(),
    };
    let mut first = 0usize;
    // One branch per chunk of up to `BRANCH_MAX` children, so the count is known up front.
    let mut packed = Vec::with_capacity(children.len().div_ceil(BRANCH_MAX));
    let mut rest = children;
    while !rest.is_empty() {
        let take = if rest.len() == BRANCH_MAX + 1 {
            BRANCH_MAX - 1
        } else {
            rest.len().min(BRANCH_MAX)
        };
        // Never emit a single-child branch: a lone child can't rebalance against a sibling and would panic on
        // a later underflow. `build_root` only calls this with >= 2 children, and the BRANCH_MAX+1 special
        // case keeps the remainder from ever being exactly 1, so `take` is always >= 2.
        debug_assert!(
            take >= 2,
            "pack_branches must not emit a single-child branch"
        );
        let (chunk, remaining) = rest.split_at(take);
        // Each separator is a lower bound of the right child — a single B+-tree boundary point, NOT
        // a `(min, max)` range: everything in `children[i]` is `< seps[i] <= min(children[i + 1])`.
        let seps: Vec<Tuple<P::Key>> = (first + 1..first + take).map(sep_of).collect();
        first += take;
        packed.push(Node::Branch(Arc::new(Branch {
            seps,
            children: chunk.to_vec(),
        })));
        rest = remaining;
    }
    packed
}

/// Stitch a flat list of node fragments into a single root, packing branch levels bottom-up until
/// one node remains. An empty list becomes an empty leaf.
pub(super) fn build_root<P: Page, const BRANCH_MAX: usize>(
    mut fragments: Vec<Node<P, BRANCH_MAX>>
) -> Node<P, BRANCH_MAX> {
    while fragments.len() > 1 {
        fragments = pack_branches(&fragments);
    }
    fragments.pop().unwrap_or_else(|| Node::Leaf(P::empty()))
}

/// Repair one under-full child by combining it with an adjacent sibling, returning the index to
/// examine next. The single shared step behind both removal paths: [`Branch::rebalance`] applies it
/// once to a known child, [`merge_underfull`] loops it until every child is min-full.
///
/// The caller must guarantee `children.len() >= 2` — with no sibling there is nothing to combine, and
/// the under-flow has to propagate to the parent instead.
///
/// [`Node::combine`] re-splits the pair in sorted order, so the merged / new-left node keeps the
/// pair's minimum (`min(new left) == min(old left)`). That is why only the **inter-pair** separator
/// `seps[left]` is ever touched: the separators bracketing the pair from outside
/// (`seps[left - 1] == min(left)`, and `seps[right]`) still point at unchanged minima, so they stay
/// valid without being rewritten.
fn combine_with_sibling<P: Page, const BRANCH_MAX: usize>(
    children: &mut Vec<Node<P, BRANCH_MAX>>,
    seps: &mut Vec<Tuple<P::Key>>,
    child_idx: usize,
) -> usize {
    debug_assert!(children.len() >= 2, "combine needs a sibling to pair with");
    // Pair the under-full child with its right neighbour, or its left when it is the last.
    let (left, right) = if child_idx + 1 < children.len() {
        (child_idx, child_idx + 1)
    } else {
        (child_idx - 1, child_idx)
    };
    match children[left].combine(seps[left].clone(), &children[right]) {
        Combined::One(merged) => {
            // Merge: the inter-pair separator vanishes along with the absorbed right child.
            children[left] = merged;
            children.remove(right);
            seps.remove(left);
            left // the merged node may still be under-full — re-check it
        }
        Combined::Two(new_left, sep, new_right) => {
            // Borrow: only the inter-pair separator moves — to the rebalanced right node's new min.
            children[left] = new_left;
            children[right] = new_right;
            seps[left] = sep;
            right // `new_left` is now min-full
        }
    }
}

/// Merge under-full adjacent children left-to-right (re-checking a merged node) so the child list
/// regains minimum fill after a batch removal — the batch analog of [`Branch::rebalance`], over the
/// same [`combine_with_sibling`] step. A merge that itself stays under-full (a nearly-empty subtree
/// draining) shrinks the list further and, if the whole branch drops below minimum, propagates up as
/// this branch's own underflow — resolved by the parent's merge or the root-level level-collapse.
///
/// Unlike the single-key path, a batch can leave an under-full node *below* an under-full child: a
/// child that ends with one child of its own cannot repair that lone grandchild (it has no sibling),
/// so it reports its own underflow and leaves the repair to this level. Combining two branches
/// concatenates their child lists, carrying that grandchild into the combined node, so each node the
/// combine produces is repaired the same way ([`Node::merge_underfull_below`]) and then re-checked
/// here — its repair may have shrunk it under-full again.
fn merge_underfull<P: Page, const BRANCH_MAX: usize>(
    children: &mut Vec<Node<P, BRANCH_MAX>>,
    seps: &mut Vec<Tuple<P::Key>>,
) {
    let mut i = 0;
    while children.len() > 1 && i < children.len() {
        if children[i].is_underfull() {
            let len = children.len();
            let left = if (i + 1) < len { i } else { i - 1 };
            let before = (children[left].fill(), children[left + 1].fill());
            let _ = combine_with_sibling(children, seps, i);
            // A merge leaves one node at `left`; a borrow leaves two, at `left` and `left + 1`.
            let produced = if children.len() < len { 1 } else { 2 };
            for child in &mut children[left..left + produced] {
                child.merge_underfull_below();
            }
            // A borrow that leaves both nodes as they were (a neighbour that is a single oversized
            // page cannot give or take) would be retried forever: move past the pair, whichever
            // of the two was the underfull one.
            let unchanged =
                produced == 2 && before == (children[left].fill(), children[left + 1].fill());
            i = match (unchanged, i == left) {
                (false, _) => left,
                (true, true) => left + 1,
                (true, false) => left + 2,
            };
        } else {
            i += 1;
        }
    }
}

/// Drop children that hold nothing (all their tuples were removed) along with the matching separator.
/// Dropping child `i` fuses its two boundaries into one: keep the far side, drop the near separator
/// (`seps[i]` for a non-last child, else the trailing separator).
fn strip_empty<P: Page, const BRANCH_MAX: usize>(
    children: &mut Vec<Node<P, BRANCH_MAX>>,
    seps: &mut Vec<Tuple<P::Key>>,
) {
    let mut i = 0;
    while i < children.len() {
        if children[i].is_empty_node() {
            if !seps.is_empty() {
                seps.remove(i.min(seps.len() - 1));
            }
            children.remove(i);
        } else {
            i += 1;
        }
    }
}

impl<P: Page, const BRANCH_MAX: usize> Branch<P, BRANCH_MAX> {
    /// Index of the child that an entry `(key, doc)` routes into — the number of separators `<=` it.
    pub(super) fn child_index(
        &self,
        key: &P::Key,
        doc: u64,
    ) -> usize {
        self.seps
            .partition_point(|sep| (&sep.0, sep.1) <= (key, doc))
    }

    /// Whether this branch dropped below its minimum fan-out, so a parent must merge it. The one
    /// definition of the branch threshold — [`Node::is_underfull`] and [`Node::remove_one`] both
    /// report through here rather than restating `BRANCH_MAX / 2`.
    const fn is_underfull(&self) -> bool {
        self.children.len() < BRANCH_MAX / 2
    }

    /// Repair this branch **in place** after its child `child_idx` underflowed, by combining that
    /// child with an adjacent sibling — either merging the pair into one node (dropping a separator)
    /// or re-balancing them into two (updating the separator).
    fn rebalance(
        &mut self,
        child_idx: usize,
    ) {
        // A branch always has ≥ 2 children — [`pack_branches`] never emits a single-child branch and
        // splits/merges preserve this — so the underflowed child always has a sibling to pair with.
        // Guard anyway: with no sibling there is nothing to combine, so let the underflow propagate to
        // the parent (which will merge this branch) rather than indexing `child_idx - 1` out of bounds.
        if self.children.len() < 2 {
            return;
        }
        // One repair, then stop: the single-key path removes one tuple, so at most one child can have
        // underflowed. The batch path loops the same step (see [`merge_underfull`]) because a batch can
        // underflow several children at once, and fusing a pair can leave the result under-full again.
        let _ = combine_with_sibling(&mut self.children, &mut self.seps, child_idx);
    }
}

impl<P: Page, const BRANCH_MAX: usize> Node<P, BRANCH_MAX> {
    /// The minimum `(key, doc)` in this subtree — walk the left spine down to its first leaf.
    ///
    /// Panics on an empty subtree. That is the tree's invariant, not an assumption: `strip_empty`
    /// drops emptied children along with their separator, so only a whole-tree root leaf is ever
    /// empty, and a root leaf is never reached through a branch.
    pub(super) fn min(&self) -> Tuple<P::Key> {
        let mut node = self;
        loop {
            match node {
                Self::Leaf(leaf) => return leaf.min(),
                Self::Branch(branch) => node = &branch.children[0],
            }
        }
    }

    /// Apply a sorted `batch` (every entry of which routes into this subtree) by **copying only the
    /// nodes the batch touches**, returning the replacement node(s). A node that receives more
    /// entries than fit in one page splits, so this returns a *list* of fragments; the caller
    /// (the parent branch, or [`build_root`] at the top) stitches them back together.
    pub(super) fn apply_batch(
        &self,
        batch: &[Tuple<P::Key>],
    ) -> Vec<Self> {
        match self {
            // Leaf: merge the batch into this page (the leaf owns the encoding-specific work — an AoS page
            // that still fits is byte-merged, no decode; see [`Page::merge_batch`]). It may split into several.
            Self::Leaf(leaf) => leaf
                .merge_batch(batch)
                .into_iter()
                .map(Node::Leaf)
                .collect(),
            // Branch: hand each child the slice of `batch` that routes into it, recursing only into
            // children that actually receive entries — every other child is shared by `Arc` clone,
            // never copied. Re-pack the resulting child list (which may have grown, since a touched
            // child can split into several) back into branch pages.
            Self::Branch(branch) => {
                // At least one replacement child per existing child (a touched one may split into more).
                let mut new_children = Vec::with_capacity(branch.children.len());
                // The separator each new child already has: the old one before an untouched child,
                // and before a touched child's first fragment, still bounds it — the batch entries
                // routed to the child are at or above it, and those routed left of it below it.
                let mut known = Vec::with_capacity(branch.children.len());
                let old_sep = |i: usize| (i > 0).then(|| branch.seps[i - 1].clone());
                // Split the sorted `batch` across the children with a single linear sweep — a merge of the
                // sorted batch against the sorted separators. `cursor` only ever advances, so a child that
                // receives nothing costs one comparison, not a binary search over the whole remaining batch:
                // routing a localized batch over a wide branch is O(children + batch), not
                // O(children * log batch). (A merge-pass, not galloping — every child must be emitted
                // (touched ones recurse, untouched share by Arc), so the O(children) walk is unavoidable.)
                let mut cursor = 0usize;
                for (child_idx, child) in branch.children.iter().enumerate() {
                    // Each child owns keys strictly below its right separator; the last child (no
                    // separator) owns everything remaining.
                    //
                    // The last child is handled by taking the rest of the batch outright, NOT by
                    // comparing against a `(u64::MAX, u64::MAX)` sentinel: `<` against that
                    // sentinel excludes an entry exactly equal to it, so the maximal tuple would
                    // route nowhere and be silently dropped.
                    let start = cursor;
                    if child_idx + 1 == branch.children.len() {
                        cursor = batch.len();
                    } else {
                        let child_upper = &branch.seps[child_idx];
                        while cursor < batch.len() && batch[cursor] < *child_upper {
                            cursor += 1;
                        }
                    }
                    let for_child = &batch[start..cursor];
                    if for_child.is_empty() {
                        new_children.push(child.clone()); // nothing routes here ⇒ share the page
                        known.push(old_sep(child_idx));
                    } else {
                        for (k, fragment) in child.apply_batch(for_child).into_iter().enumerate() {
                            new_children.push(fragment);
                            known.push(if k == 0 { old_sep(child_idx) } else { None });
                        }
                    }
                }
                pack_branches_with(&new_children, &known)
            }
        }
    }

    /// Insert a single `(key, doc)`, copy-on-write down the touched path: each branch on the path is
    /// cloned into a private copy before it is mutated (see [`make_private`]), so the committed version a
    /// reader may hold is never disturbed. Returns `Some(Split)` when the node split (the parent must take
    /// in the new right sibling), else `None`. Idempotent: inserting an already-present tuple is a no-op.
    ///
    /// Returns `(inserted, split)`: `inserted` is `false` when the tuple was already present (a no-op
    /// on content), so callers can maintain an exact live count; `split` is `Some` when the node split.
    pub(super) fn insert_one(
        &mut self,
        key: &P::Key,
        doc: u64,
    ) -> (bool, Option<Split<P, BRANCH_MAX>>) {
        match self {
            // The page owns the encoding-specific work (an AoS leaf splices its bytes; see [`Page::insert`]).
            Self::Leaf(leaf) => match leaf.insert(key, doc) {
                None => (false, None), // already present
                Some(PageInsert::Fit(new)) => {
                    *leaf = new;
                    (true, None)
                }
                Some(PageInsert::Split { left, rights }) => {
                    *leaf = left;
                    (
                        true,
                        Some(Split {
                            rights: rights
                                .into_iter()
                                .map(|(sep, right)| (sep, Self::Leaf(right)))
                                .collect(),
                        }),
                    )
                }
            },
            Self::Branch(branch_arc) => {
                let branch = make_private(branch_arc); // CoW: clone the shared branch, mutate the copy
                let child_idx = branch.child_index(key, doc);
                let (inserted, child_split) = branch.children[child_idx].insert_one(key, doc);
                let Some(Split { rights }) = child_split else {
                    return (inserted, None); // absorbed below — nothing to insert here
                };
                // The child split — take in each promoted separator and new right sibling beside it.
                for (i, (sep, right)) in rights.into_iter().enumerate() {
                    branch.seps.insert(child_idx + i, sep);
                    branch.children.insert(child_idx + 1 + i, right);
                }
                #[cfg(test)]
                cow_gate::park_if(key); // test-only: parks AFTER the working copy is mutated
                if branch.children.len() <= BRANCH_MAX {
                    (inserted, None)
                } else {
                    // This branch overflowed in turn: keep the left half, promote the middle
                    // separator (it moves up, into neither side), hand the right half up.
                    let mid = branch.children.len() / 2;
                    let right_children = branch.children.split_off(mid);
                    let right_seps = branch.seps.split_off(mid);
                    let promoted = branch.seps.pop().unwrap(); // the separator between the two halves
                    (
                        inserted,
                        Some(Split {
                            rights: vec![(
                                promoted,
                                Self::Branch(Arc::new(Branch {
                                    seps: right_seps,
                                    children: right_children,
                                })),
                            )],
                        }),
                    )
                }
            }
        }
    }

    /// Combine this node with its right sibling `right` (joined in the parent by separator `sep`),
    /// then re-split: into one node when they fit together (a merge), or two balanced nodes when they
    /// overflow (a borrow). Used to repair an underflow. Both nodes are always the same kind.
    fn combine(
        &self,
        sep: Tuple<P::Key>,
        right: &Self,
    ) -> Combined<Self, P::Key> {
        match (self, right) {
            // The page owns the join (two AoS leaves are a byte concat; see [`Page::combine`]).
            (Self::Leaf(left_leaf), Self::Leaf(right_leaf)) => {
                left_leaf.combine(right_leaf).map(Self::Leaf)
            }
            (Self::Branch(left_branch), Self::Branch(right_branch)) => {
                let mut children = left_branch.children.clone();
                children.extend(right_branch.children.iter().cloned());
                let mut seps = left_branch.seps.clone();
                seps.push(sep); // the parent separator becomes an internal one in the joined branch
                seps.extend(right_branch.seps.iter().cloned());
                if children.len() <= BRANCH_MAX {
                    Combined::One(Self::Branch(Arc::new(Branch { seps, children })))
                } else {
                    // Reuse the joined `children`/`seps` allocations for the left node — `split_off` hands
                    // back the right halves — instead of three more `to_vec` copies. After the splits, `seps`
                    // still holds the boundary separator at its end; pop it as the promoted one.
                    let mid = children.len() / 2;
                    let right_children = children.split_off(mid);
                    let right_seps = seps.split_off(mid);
                    let promoted = seps
                        .pop()
                        .expect("a split branch always has an internal separator to promote");
                    Combined::Two(
                        Self::Branch(Arc::new(Branch { seps, children })),
                        promoted,
                        Self::Branch(Arc::new(Branch {
                            seps: right_seps,
                            children: right_children,
                        })),
                    )
                }
            }
            _ => unreachable!("siblings are always the same node type"),
        }
    }

    /// Remove a single `(key, doc)`, copy-on-write down the touched path (each branch cloned before
    /// mutation, see [`Node::insert_one`]). Returns `None` if the tuple is absent; otherwise `Some`
    /// carrying `true` when the touched page dropped below its minimum fill, so the parent re-balances it.
    pub(super) fn remove_one(
        &mut self,
        key: &P::Key,
        doc: u64,
    ) -> Option<bool> {
        match self {
            Self::Leaf(leaf) => {
                let (new, underflow) = leaf.remove(key, doc)?; // `None` ⇒ not present
                *leaf = new;
                Some(underflow)
            }
            Self::Branch(branch_arc) => {
                let branch = make_private(branch_arc); // CoW: clone the shared branch, mutate the copy
                let child_idx = branch.child_index(key, doc);
                if branch.children[child_idx].remove_one(key, doc)? {
                    branch.rebalance(child_idx);
                }
                Some(branch.is_underfull())
            }
        }
    }

    /// Remove a sorted `batch` (every entry routing into this subtree) by **copying only the nodes the
    /// batch touches** — every untouched subtree is shared by `Arc` clone, never materialized, so peak
    /// memory is proportional to the *touched* pages, not the tree. Removal only shrinks, so this
    /// returns a single replacement node (no split fragments); under-filled children left behind are
    /// merged by [`merge_underfull`] so the tree stays compact.
    pub(super) fn remove_batch(
        &self,
        batch: &[Tuple<P::Key>],
    ) -> Self {
        match self {
            // Subtract the sorted `batch` from this page and rebuild just this one page.
            Self::Leaf(leaf) => Self::Leaf(leaf.remove_batch(batch)),
            Self::Branch(branch) => {
                // Hand each child the slice of `batch` that routes into it (one linear sweep against the
                // separators, as in `apply_batch`), recursing only into touched children — others share
                // by `Arc`. Separators need no rewrite: removal only raises a child's min and lowers its
                // max, so every boundary `max(left) < sep <= min(right)` still holds.
                let mut children = Vec::with_capacity(branch.children.len());
                let mut seps = branch.seps.clone();
                let mut cursor = 0usize;
                for (child_idx, child) in branch.children.iter().enumerate() {
                    // Last child takes the remainder outright — see the note in `apply_batch`: a
                    // `<` against a `(u64::MAX, u64::MAX)` sentinel silently skips the maximal
                    // tuple.
                    let start = cursor;
                    if child_idx + 1 == branch.children.len() {
                        cursor = batch.len();
                    } else {
                        let child_upper = &branch.seps[child_idx];
                        while cursor < batch.len() && batch[cursor] < *child_upper {
                            cursor += 1;
                        }
                    }
                    let for_child = &batch[start..cursor];
                    if for_child.is_empty() {
                        children.push(child.clone()); // nothing routes here ⇒ share the page
                    } else {
                        children.push(child.remove_batch(for_child));
                    }
                }
                // A child that emptied entirely has nothing to merge into a sibling — drop it (with
                // its separator). If every child emptied, the whole subtree collapses to one leaf.
                strip_empty(&mut children, &mut seps);
                if children.is_empty() {
                    return Self::Leaf(P::empty());
                }
                // Merge any child that merely under-filled back to minimum.
                merge_underfull(&mut children, &mut seps);
                Self::Branch(Arc::new(Branch { seps, children }))
            }
        }
    }

    /// Repair under-full children of a node a batch-path [`Node::combine`] just produced (see
    /// [`merge_underfull`]). A no-op for a leaf, and for a branch whose children are all min-full,
    /// so a repair only recurses down the seam where an under-full node was carried in.
    fn merge_underfull_below(&mut self) {
        if let Self::Branch(branch_arc) = self
            && branch_arc.children.iter().any(Self::is_underfull)
        {
            // Every node passed here is one `combine` just built (`Arc::new`), so it is not shared
            // and `make_mut` mutates in place; unlike `make_private` it still clones if that ever
            // stops holding, so the committed version stays immutable either way.
            let branch = Arc::make_mut(branch_arc);
            merge_underfull(&mut branch.children, &mut branch.seps);
        }
    }

    /// Whether this node dropped below its minimum fill (so a parent must merge it).
    fn is_underfull(&self) -> bool {
        match self {
            Self::Leaf(leaf) => leaf.is_underfull(),
            Self::Branch(branch) => branch.is_underfull(),
        }
    }

    /// How full this node is: a leaf's tuples, a branch's children.
    fn fill(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.count(),
            Self::Branch(branch) => branch.children.len(),
        }
    }

    /// Whether this node holds nothing. After a batch removal only ever an all-emptied leaf — an
    /// emptied branch is returned as an empty leaf, never a childless branch.
    fn is_empty_node(&self) -> bool {
        matches!(self, Self::Leaf(leaf) if leaf.count() == 0)
    }
}

// ---- SPIKE P5: the batch paths with the write-profile's branch-layer fixes ----------------------

/// What a fixed batch did: the tuples it added or removed, and (when `want_keys`) the keys the
/// tree gained or lost, each with whether that is settled (see [`Page::merge_batch_reporting`]).
pub(super) struct BatchReport<K> {
    pub(super) want_keys: bool,
    pub(super) keys: Vec<(K, bool)>,
    pub(super) tuples: usize,
    scratch: Vec<(usize, bool)>,
}

impl<K> BatchReport<K> {
    pub(super) const fn new(want_keys: bool) -> Self {
        Self {
            want_keys,
            keys: Vec::new(),
            tuples: 0,
            scratch: Vec::new(),
        }
    }
}

/// `children` (with `seps` between them) as one branch, or, over `BRANCH_MAX`, as the fewest
/// branches that hold them, of equal size: never one full branch and a remainder of two. Returns
/// the branches and the separators between them.
fn branches_of<P: Page, const BRANCH_MAX: usize>(
    mut children: Vec<Node<P, BRANCH_MAX>>,
    mut seps: Vec<Tuple<P::Key>>,
) -> (Vec<Node<P, BRANCH_MAX>>, Vec<Tuple<P::Key>>) {
    debug_assert_eq!(seps.len() + 1, children.len());
    spike_count(2, children.len().div_ceil(BRANCH_MAX));
    spike_count(3, children.len());
    if children.len() <= BRANCH_MAX {
        return (
            vec![Node::Branch(Arc::new(Branch { seps, children }))],
            Vec::new(),
        );
    }
    let parts = children.len().div_ceil(BRANCH_MAX);
    let (base, extra) = (children.len() / parts, children.len() % parts);
    let mut nodes = Vec::with_capacity(parts);
    let mut between = Vec::with_capacity(parts - 1);
    // Cut from the back, so each cut moves only the part cut off.
    for part in (1..parts).rev() {
        let size = base + usize::from(part < extra);
        let at = children.len() - size;
        let part_children = children.split_off(at);
        let part_seps = seps.split_off(at);
        between.push(seps.pop().expect("a separator before the part"));
        nodes.push(Node::Branch(Arc::new(Branch {
            seps: part_seps,
            children: part_children,
        })));
    }
    nodes.push(Node::Branch(Arc::new(Branch { seps, children })));
    nodes.reverse();
    between.reverse();
    (nodes, between)
}

/// [`build_root`] for fragments that come with their separators.
pub(super) fn build_root_fixed<P: Page, const BRANCH_MAX: usize>(
    (mut fragments, mut seps): (Vec<Node<P, BRANCH_MAX>>, Vec<Tuple<P::Key>>)
) -> Node<P, BRANCH_MAX> {
    while fragments.len() > 1 {
        (fragments, seps) = branches_of(fragments, seps);
    }
    fragments.pop().unwrap_or_else(|| Node::Leaf(P::empty()))
}

/// SPIKE P6: what the fixed batch paths have written since the process started: leaf pages, their
/// bytes, branch nodes, and the child slots of those branches. (A repair pass after a removal
/// rewrites pages this does not count.)
pub static SPIKE_REWRITES: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn spike_count(
    slot: usize,
    by: usize,
) {
    SPIKE_REWRITES[slot].fetch_add(by as u64, std::sync::atomic::Ordering::Relaxed);
}

impl<P: Page, const BRANCH_MAX: usize> Node<P, BRANCH_MAX> {
    /// [`Self::apply_batch`] with the fixes: a batch tuple finds its child by binary search over
    /// the separators, the new branch's children and separators are cloned once, straight into
    /// their place, and a branch that overflows is cut into equal parts. Returns the replacement
    /// nodes and the separators between them.
    pub(super) fn apply_batch_fixed(
        &self,
        batch: &[Tuple<P::Key>],
        report: &mut BatchReport<P::Key>,
    ) -> (Vec<Self>, Vec<Tuple<P::Key>>) {
        match self {
            Self::Leaf(leaf) => {
                let before = leaf.count();
                let pages = if report.want_keys {
                    let mut scratch = std::mem::take(&mut report.scratch);
                    scratch.clear();
                    let pages = leaf.merge_batch_reporting(batch, &mut scratch);
                    report
                        .keys
                        .extend(scratch.iter().map(|&(at, settled)| (batch[at].0.clone(), settled)));
                    report.scratch = scratch;
                    pages
                } else {
                    leaf.merge_batch(batch)
                };
                report.tuples += pages.iter().map(Page::count).sum::<usize>() - before;
                spike_count(0, pages.len());
                spike_count(1, pages.iter().map(Page::heap_bytes).sum());
                let seps = pages.iter().skip(1).map(Page::min).collect();
                (pages.into_iter().map(Node::Leaf).collect(), seps)
            }
            Self::Branch(branch) => {
                let old = branch.children.len();
                let mut children: Vec<Self> = Vec::with_capacity(old + 2);
                let mut seps: Vec<Tuple<P::Key>> = Vec::with_capacity(old + 1);
                // Old children before `shared` are in `children` already.
                let mut shared = 0usize;
                let mut cursor = 0usize;
                while cursor < batch.len() {
                    let (key, doc) = &batch[cursor];
                    let at = shared
                        + branch.seps[shared..].partition_point(|sep| (&sep.0, sep.1) <= (key, *doc));
                    let end = if at + 1 == old {
                        batch.len()
                    } else {
                        let upper = &branch.seps[at];
                        cursor + batch[cursor..].partition_point(|tuple| tuple < upper)
                    };
                    // The children between, untouched, with the separators before them.
                    children.extend_from_slice(&branch.children[shared..at]);
                    seps.extend_from_slice(
                        &branch.seps[shared.saturating_sub(1)..at.saturating_sub(1)],
                    );
                    let (fragments, between) =
                        branch.children[at].apply_batch_fixed(&batch[cursor..end], report);
                    if at > 0 {
                        seps.push(branch.seps[at - 1].clone());
                    }
                    let mut between = between.into_iter();
                    for (k, fragment) in fragments.into_iter().enumerate() {
                        if k > 0 {
                            seps.push(between.next().expect("a separator per later fragment"));
                        }
                        children.push(fragment);
                    }
                    shared = at + 1;
                    cursor = end;
                }
                children.extend_from_slice(&branch.children[shared..]);
                seps.extend_from_slice(&branch.seps[shared.saturating_sub(1)..]);
                branches_of(children, seps)
            }
        }
    }

    /// [`Self::remove_batch`] with the fixes: binary-search routing, and the repair passes
    /// ([`strip_empty`], [`merge_underfull`]) only when a child the batch touched needs one;
    /// they read every child's page.
    pub(super) fn remove_batch_fixed(
        &self,
        batch: &[Tuple<P::Key>],
        report: &mut BatchReport<P::Key>,
    ) -> Self {
        match self {
            Self::Leaf(leaf) => {
                let before = leaf.count();
                let page = if report.want_keys {
                    let mut scratch = std::mem::take(&mut report.scratch);
                    scratch.clear();
                    let page = leaf.remove_batch_reporting(batch, &mut scratch);
                    report
                        .keys
                        .extend(scratch.iter().map(|&(at, settled)| (batch[at].0.clone(), settled)));
                    report.scratch = scratch;
                    page
                } else {
                    leaf.remove_batch(batch)
                };
                report.tuples += before - page.count();
                spike_count(0, 1);
                spike_count(1, page.heap_bytes());
                Self::Leaf(page)
            }
            Self::Branch(branch) => {
                let old = branch.children.len();
                let mut children = branch.children.clone();
                let mut seps = branch.seps.clone();
                let mut repair = false;
                let mut shared = 0usize;
                let mut cursor = 0usize;
                while cursor < batch.len() {
                    let (key, doc) = &batch[cursor];
                    let at = shared
                        + branch.seps[shared..].partition_point(|sep| (&sep.0, sep.1) <= (key, *doc));
                    let end = if at + 1 == old {
                        batch.len()
                    } else {
                        let upper = &branch.seps[at];
                        cursor + batch[cursor..].partition_point(|tuple| tuple < upper)
                    };
                    let child = branch.children[at].remove_batch_fixed(&batch[cursor..end], report);
                    repair |= child.is_empty_node() || child.is_underfull();
                    children[at] = child;
                    shared = at + 1;
                    cursor = end;
                }
                if repair {
                    strip_empty(&mut children, &mut seps);
                    if children.is_empty() {
                        return Self::Leaf(P::empty());
                    }
                    merge_underfull(&mut children, &mut seps);
                }
                spike_count(2, 1);
                spike_count(3, children.len());
                Self::Branch(Arc::new(Branch { seps, children }))
            }
        }
    }
}

/// Copy-on-write: replace `arc` with a private clone and hand back a mutable reference into it. Unlike
/// `Arc::make_mut` this ALWAYS clones — the writer's working tree shares the committed version's nodes, so
/// every branch it touches must be copied to keep the committed version immutable for any concurrent
/// reader. (We deliberately drop `make_mut`'s in-place path: it only ever fires on a re-touch of a node
/// already privatized within one transaction, and the batch digest path never re-touches.)
fn make_private<T: Clone>(arc: &mut Arc<T>) -> &mut T {
    *arc = Arc::new((**arc).clone());
    Arc::get_mut(arc).expect("uniquely owned right after the clone")
}

/// Test-only synchronization seam (compiled out of release builds). It lets the concurrency test
/// [`tests::a_reader_reads_the_committed_version_lock_free_during_a_write`] freeze a writer in the middle
/// of a copy-on-write mutation — while it still holds the `&mut Branch` of a private copy — so the test
/// can show a reader still sees the committed version intact. The hook fires only for one sentinel key no
/// other test inserts, so it stays inert even though the test binary runs tests in parallel.
#[cfg(test)]
pub(super) mod cow_gate {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    /// A key no other test inserts — the park hook keys off it so only the concurrency test triggers it.
    pub const KEY: u64 = 0xFFFF_FFFF_FFFF_FF00;
    /// Writer → test: "I am parked mid-mutation, holding the `&mut Branch` after updating it."
    pub static PARKED: AtomicBool = AtomicBool::new(false);
    /// Test → writer: "you may proceed."
    pub static RELEASE: AtomicBool = AtomicBool::new(false);

    /// Called in `insert_one` *after* the working copy's branch has been mutated (its children/seps
    /// updated from a child split). For the sentinel key only, announce that we've parked mid-mutation
    /// (still holding the `&mut Branch`) and spin until released — so the test observes a genuinely
    /// in-flight write, not a freshly-cloned-but-unmodified copy.
    pub(super) fn park_if<K: std::any::Any>(key: &K) {
        if (key as &dyn std::any::Any).downcast_ref::<u64>() == Some(&KEY) {
            PARKED.store(true, SeqCst);
            while !RELEASE.load(SeqCst) {
                std::hint::spin_loop();
            }
        }
    }
}
