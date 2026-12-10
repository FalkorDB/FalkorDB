//! A copy-on-write B⁺-tree of compact `(key, doc)` tuple pages.
//!
//! This is the in-RAM core structure for the index.
//! It is a persistent, copy-on-write B⁺-tree (in the immutable-snapshot sense), specialised for the index's
//! needs:
//!
//! - **Compact tuples.** Each entry is a `(key: u64, doc: u64)` pair — a sortable encoding of the
//!   indexed value plus the entity (node or edge) id. Entries are kept sorted by `(key, doc)`.
//! - **Page-level copy-on-write MVCC.** A *snapshot* is [`CowBTree::clone`] — an `O(1)` `Arc` bump
//!   on the root that shares every page. A write **path-copies** only the nodes from the root to the
//!   touched leaf (sharing all untouched pages), so a reader holding an older root is never disturbed.
//!   This gives cheap snapshots with **one `Arc` per page** (not per node), which is both lean in
//!   memory (≤ 16 B/entry — compact pages are smaller) and a constant-time clone.
//! - **Leaf pages are plain byte blobs.** A leaf is a *tagged* little-endian byte blob in an `Arc<[u8]>`
//!   — either contiguous `(key, doc)` tuples (16 B/entry) or a compact form (per-leaf value deltas +
//!   de-duplication + minimal doc width), chosen per leaf by its data (see [`Leaf`]). The bytes are read
//!   in place and copy to / from a byte buffer verbatim, so the in-memory form *is* the serialized form —
//!   there is no separate serialize/deserialize step.
//! - **No bloat under churn.** Deletes are applied in place within a copied leaf; an underflowing leaf
//!   is merged with a neighbour (combine-and-re-split, with hysteresis). There is no tombstone backlog
//!   and no flush threshold, so a delete+reinsert workload stays compact without a background thread.
//!
//! Reads return a **lazy cursor [`RangeIter`]** that owns a clone of the root (a self-contained
//! snapshot) and yields matching **doc ids** one at a time — droppable mid-scan, matching the
//! pull-based query runtime.
//!
//! Bulk loads use [`CowBTree::from_sorted`] / [`CowBTree::insert_batch`] (pack pages bottom-up, one
//! page copy per touched node); single [`CowBTree::insert`] / [`CowBTree::remove`] are the
//! steady-state path.

use std::sync::Arc;

mod cursor;
mod leaf;
mod node;
mod page;
mod str_cursor;
mod str_leaf;
#[cfg(test)]
mod tests;

pub use cursor::{DocExtract, Extract, RangeIter, TupleExtract};
pub use leaf::Leaf;
pub use leaf::LeafFormat;
use node::{BatchReport, Branch, Node, Split, build_root, build_root_fixed};
use std::sync::atomic::{AtomicBool, Ordering};

/// SPIKE P5: whether the batch paths run with the write-profile's branch-layer fixes
/// ([`Node::apply_batch_fixed`]) or as built. One switch for the process, so one binary measures
/// both.
static SPIKE_FIXED: AtomicBool = AtomicBool::new(false);

/// SPIKE P5: choose the batch paths, see [`SPIKE_FIXED`].
/// SPIKE P6: `[leaf pages, leaf bytes, branch nodes, branch child slots]` written by the fixed
/// batch paths so far.
pub fn spike_rewrites() -> [u64; 4] {
    std::array::from_fn(|slot| node::SPIKE_REWRITES[slot].load(std::sync::atomic::Ordering::Relaxed))
}

pub fn spike_set_fixed(fixed: bool) {
    SPIKE_FIXED.store(fixed, Ordering::Relaxed);
}

/// SPIKE P5: which batch paths run.
#[must_use]
pub fn spike_fixed() -> bool {
    SPIKE_FIXED.load(Ordering::Relaxed)
}
pub use page::{Page, Tuple};
pub use str_cursor::{StrBounds, StrRange, StrRanges};
pub use str_leaf::StrLeaf;

// Max **entries** (`(key, doc)` tuples) per leaf page is the `LEAF_MAX` const generic on [`CowBTree`]
// (default 256); split on overflow, merge below `LEAF_MAX / 2`. Leaf balance is by entry *count*, not byte
// size — the same bound for both leaf encodings (see [`Leaf`]), so a page holds ≤ `LEAF_MAX` entries whether
// they encode to ≈ 4 KiB ([`AosLeaf`], 16 B/tuple) or less ([`CompactLeaf`]).
//
// The 256 ceiling is load-bearing for the compact format: its dedup index stores one slot per entry as a
// `u8`, which only fits because `count ≤ LEAF_MAX ≤ 256` (see [`CompactLeaf::build`]). **Raising `LEAF_MAX`
// past 256 would overflow that index** — the compact `as u8` cast would have to widen first — which is why
// [`CowBTree::new`] / [`CowBTree::from_sorted`] / `Default` assert `LEAF_MAX <= 256`.
// Max children per branch page (fan-out) is the `BRANCH_MAX` const generic on [`CowBTree`] (default 256):
// a branch splits on overflow and merges below `BRANCH_MAX / 2`.

/// Byte width of the `u64` key field.
const FIELD: usize = std::mem::size_of::<u64>();

/// Little-endian `DOC_BYTES` bytes of `doc` for the [`AosLeaf`] layout. The AoS
/// entry is `key:8 + doc:DOC_BYTES`, so a tree built with `DOC_BYTES = 4` stores
/// 12 B/entry (docs — node/edge ids — are u32-ranged) while `DOC_BYTES = 8`
/// keeps the full-width 16 B/entry. Panics if `doc` does not fit the configured
/// width: ids are width-bounded by construction, so a loud failure beats
/// silently truncating an id.
fn doc_le_bytes<const DOC_BYTES: usize>(doc: u64) -> [u8; DOC_BYTES] {
    let le = doc.to_le_bytes();
    assert!(
        le[DOC_BYTES..].iter().all(|&b| b == 0),
        "cow_btree doc exceeds the configured doc width (DOC_BYTES)"
    );
    let mut out = [0u8; DOC_BYTES];
    out.copy_from_slice(&le[..DOC_BYTES]);
    out
}

/// Read the little-endian `u64` at byte offset `off`. The `unwrap` is infallible: `b[off..off + FIELD]`
/// is always exactly `FIELD` bytes; an out-of-bounds `off` means a malformed page — a build bug, since the
/// build path always produces well-formed pages, so a panic is correct.
fn read_u64(
    b: &[u8],
    off: usize,
) -> u64 {
    u64::from_le_bytes(b[off..off + FIELD].try_into().unwrap())
}

/// Whether [`read_width`] can load a field of `width` bytes. The const asserts on [`CowBTree`] gate
/// `DOC_BYTES` with it, so a tree can only be built with a doc width it can read back.
const fn is_read_width(width: usize) -> bool {
    matches!(width, 1 | 2 | 4 | 8)
}

/// Read a little-endian unsigned integer of `width` ∈ {1, 2, 4, 8} bytes at `off`, zero-extended to a
/// `u64`. Widths are powers of two so every read is a single fixed-size load, never a variable-length copy.
fn read_width(
    b: &[u8],
    off: usize,
    width: usize,
) -> u64 {
    match width {
        1 => b[off] as u64,
        2 => u16::from_le_bytes(b[off..off + 2].try_into().unwrap()) as u64,
        4 => u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) as u64,
        _ => {
            debug_assert_eq!(width, 8);
            u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
        }
    }
}

// ---- the tree --------------------------------------------------------------------------------

/// A copy-on-write B⁺-tree mapping sorted `(key, doc)` tuples; see the module docs.
///
/// The `LEAF_MAX` const generic is the maximum number of `(key, doc)` entries per leaf page (a leaf splits
/// on overflow and merges below `LEAF_MAX / 2`). It must be in `2..=256`: at least 2 so a split yields two
/// non-empty halves, and at most 256 because the compact leaf's dedup index stores one slot per entry as a
/// `u8` (see [`CompactLeaf::build`]).
///
/// The `BRANCH_MAX` const generic is the maximum number of children per branch page / fan-out (a branch
/// splits on overflow and merges below `BRANCH_MAX / 2`). It must be `>= 4`: the [`pack_branches`]
/// `BRANCH_MAX + 1` special case (which rewrites a trailing single-child remainder into a
/// `BRANCH_MAX - 1` plus `2` split, so no branch is ever born with a single child) needs
/// `BRANCH_MAX - 1 >= 2`, and `remove` must see a branch merged down to one child as underflowed, i.e.
/// `1 < BRANCH_MAX / 2`. At `3` a single-child branch is never repaired and its lone child drains into an
/// empty non-root leaf.
///
/// The `DOC_BYTES` const generic is the byte width of the doc field in an AoS leaf entry (default 8). It
/// must be 1, 2, 4 or 8 — the widths [`read_width`] loads (see [`is_read_width`]).
///
/// Both default to 256, which keeps behaviour identical to the original fixed bounds; the assert in
/// [`CowBTree::new`] / [`CowBTree::from_sorted`] / `Default` trips any out-of-range monomorphization that
/// builds a tree:
///
/// ```compile_fail
/// use graph::index::falkordb::data_structures::cow_btree::CowBTree;
/// let _ = CowBTree::<2, 3>::new();
/// ```
#[derive(Clone)]
pub struct PageTree<P: Page, const BRANCH_MAX: usize = 256> {
    root: Node<P, BRANCH_MAX>,
}

/// The `u64`-keyed tree the numeric and geo kinds use: [`Leaf`] pages of at most `LEAF_MAX`
/// `(key, doc)` tuples, docs `DOC_BYTES` wide in the array-of-structs form.
pub type CowBTree<
    const LEAF_MAX: usize = { page::LEAF_MAX },
    const BRANCH_MAX: usize = 256,
    const DOC_BYTES: usize = 8,
> = PageTree<Leaf<LEAF_MAX, DOC_BYTES>, BRANCH_MAX>;

/// The string-keyed tree the tag kind uses: [`StrLeaf`] pages, each string once per page.
pub type StrTree<const BRANCH_MAX: usize = 256> = PageTree<StrLeaf, BRANCH_MAX>;

impl<P: Page, const BRANCH_MAX: usize> Default for PageTree<P, BRANCH_MAX> {
    fn default() -> Self {
        const {
            assert!(
                BRANCH_MAX >= 4,
                "BRANCH_MAX >= 4 (the BRANCH_MAX / 2 underflow threshold must flag a single-child branch)"
            );
        }
        Self {
            root: Node::Leaf(P::empty()),
        }
    }
}

impl<const LEAF_MAX: usize, const BRANCH_MAX: usize, const DOC_BYTES: usize>
    CowBTree<LEAF_MAX, BRANCH_MAX, DOC_BYTES>
{
    /// An empty tree.
    #[must_use]
    pub fn new() -> Self {
        const {
            assert!(
                LEAF_MAX >= 2 && LEAF_MAX <= 256 && BRANCH_MAX >= 4,
                "LEAF_MAX must be 2..=256 (compact index is u8); BRANCH_MAX >= 4 (the BRANCH_MAX / 2 underflow threshold must flag a single-child branch)"
            );
            assert!(
                is_read_width(DOC_BYTES),
                "DOC_BYTES must be 1, 2, 4 or 8: it is the AoS doc field width, read back with read_width, which loads only those widths"
            );
        }
        Self::default()
    }
}

impl<P: Page, const BRANCH_MAX: usize> PageTree<P, BRANCH_MAX> {
    /// Bulk-build from `pairs` **sorted ascending and unique** by `(key, doc)`. Packs full leaf pages
    /// directly from the slice and builds the branch levels bottom-up — no per-item sort, dedup, or
    /// insert traversal, so it is far cheaper than inserting one at a time.
    #[must_use]
    pub fn from_sorted(pairs: &[Tuple<P::Key>]) -> Self {
        // Enforced in all builds (not just `debug`): a violation silently corrupts the tree — the
        // bottom-up build derives separators assuming this order — and the O(n) scan is dwarfed by the
        // O(n) page encoding the build does anyway.
        assert!(
            pairs.windows(2).all(|w| w[0] < w[1]),
            "from_sorted input must be sorted and unique"
        );
        if pairs.is_empty() {
            return Self::default();
        }
        let leaves: Vec<Node<P, BRANCH_MAX>> =
            P::build(pairs).into_iter().map(Node::Leaf).collect();
        Self {
            root: build_root(leaves),
        }
    }

    /// Insert a single `(key, doc)`. Idempotent: inserting an existing tuple is a no-op. Returns
    /// `true` iff the tuple was newly inserted (so callers can maintain an exact live count).
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the key type is generic; by value keeps the call shape of the numeric tree's `u64` keys"
    )]
    pub fn insert(
        &mut self,
        key: P::Key,
        doc: u64,
    ) -> bool {
        let (inserted, split) = self.root.insert_one(&key, doc);
        if let Some(Split { rights }) = split {
            // The root split — grow a fresh level above the halves.
            let left = std::mem::replace(&mut self.root, Node::Leaf(P::empty()));
            let (seps, mut children): (Vec<_>, Vec<_>) = rights.into_iter().unzip();
            children.insert(0, left);
            self.root = if children.len() <= BRANCH_MAX {
                Node::Branch(Arc::new(Branch { seps, children }))
            } else {
                build_root(children)
            };
        }
        inserted
    }

    /// Apply a batch of `(key, doc)` adds **sorted ascending**, copying each touched page once.
    pub fn insert_batch(
        &mut self,
        sorted_adds: &[Tuple<P::Key>],
    ) {
        if sorted_adds.is_empty() {
            return;
        }
        // Enforced in all builds: out-of-order input mis-routes tuples (the branch path binary-searches
        // the remaining slice), permanently breaking ordering. The O(n) check is cheap next to the batch.
        assert!(
            sorted_adds.windows(2).all(|w| w[0] <= w[1]),
            "insert_batch input must be sorted"
        );
        if spike_fixed() {
            let mut report = BatchReport::new(false);
            self.root = build_root_fixed(self.root.apply_batch_fixed(sorted_adds, &mut report));
            return;
        }
        self.root = build_root(self.root.apply_batch(sorted_adds));
    }

    /// SPIKE P5: [`Self::insert_batch`] on the fixed path, returning how many tuples were not
    /// there before and pushing to `gained` (when given) each key the batch brought to a page
    /// that did not hold it, with whether the tree is known not to have held it either.
    pub fn insert_batch_reporting(
        &mut self,
        sorted_adds: &[Tuple<P::Key>],
        gained: Option<&mut Vec<(P::Key, bool)>>,
    ) -> usize {
        if sorted_adds.is_empty() {
            return 0;
        }
        assert!(
            sorted_adds.windows(2).all(|w| w[0] <= w[1]),
            "insert_batch input must be sorted"
        );
        let mut report = BatchReport::new(gained.is_some());
        self.root = build_root_fixed(self.root.apply_batch_fixed(sorted_adds, &mut report));
        if let Some(gained) = gained {
            gained.append(&mut report.keys);
        }
        report.tuples
    }

    /// SPIKE P5: [`Self::remove_batch`] on the fixed path, returning how many tuples were removed
    /// and pushing to `lost` (when given) each key a page lost its last tuple of, with whether the
    /// tree is known to hold it no more.
    pub fn remove_batch_reporting(
        &mut self,
        sorted_removes: &[Tuple<P::Key>],
        lost: Option<&mut Vec<(P::Key, bool)>>,
    ) -> usize {
        if sorted_removes.is_empty() {
            return 0;
        }
        assert!(
            sorted_removes.windows(2).all(|w| w[0] <= w[1]),
            "remove_batch input must be sorted"
        );
        let mut report = BatchReport::new(lost.is_some());
        self.root = self.root.remove_batch_fixed(sorted_removes, &mut report);
        self.collapse_root();
        if let Some(lost) = lost {
            lost.append(&mut report.keys);
        }
        report.tuples
    }

    fn collapse_root(&mut self) {
        while let Node::Branch(branch) = &self.root {
            if branch.children.len() == 1 {
                let only_child = branch.children[0].clone();
                self.root = only_child;
            } else {
                break;
            }
        }
    }

    /// SPIKE P5: leaves, leaf bytes, and per branch level from the root `(nodes, children)`.
    #[must_use]
    pub fn spike_shape(&self) -> (usize, usize, Vec<(usize, usize)>) {
        fn walk<P: Page, const BRANCH_MAX: usize>(
            node: &Node<P, BRANCH_MAX>,
            depth: usize,
            out: &mut (usize, usize, Vec<(usize, usize)>),
        ) {
            match node {
                Node::Leaf(leaf) => {
                    out.0 += 1;
                    out.1 += leaf.heap_bytes();
                }
                Node::Branch(branch) => {
                    if out.2.len() <= depth {
                        out.2.resize(depth + 1, (0, 0));
                    }
                    out.2[depth].0 += 1;
                    out.2[depth].1 += branch.children.len();
                    branch.children.iter().for_each(|c| walk(c, depth + 1, out));
                }
            }
        }
        let mut out = (0, 0, Vec::new());
        walk(&self.root, 0, &mut out);
        out
    }

    /// Remove a single `(key, doc)`; merges underflowing pages so the tree stays compact. A missing
    /// tuple is a no-op. Returns `true` iff a tuple was actually removed (for exact-count callers).
    #[must_use]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "the key type is generic; by value keeps the call shape of the numeric tree's `u64` keys"
    )]
    pub fn remove(
        &mut self,
        key: P::Key,
        doc: u64,
    ) -> bool {
        if self.root.remove_one(&key, doc).is_some() {
            // A branch root that shrank to a single child loses a level.
            while let Node::Branch(branch) = &self.root {
                if branch.children.len() == 1 {
                    let only_child = branch.children[0].clone();
                    self.root = only_child;
                } else {
                    break;
                }
            }
            true
        } else {
            false
        }
    }

    /// Remove a batch of `(key, doc)` tuples, given **sorted ascending**, copying only the pages the
    /// batch touches — every untouched subtree is shared by `Arc`, so peak memory is proportional to
    /// the touched pages, not the tree. Under-filled pages are merged back to minimum fill, so the tree
    /// stays as compact as repeated [`remove`](Self::remove) would leave it. The natural consumer of
    /// the runtime's columnar mass-delete / mass-update column.
    pub fn remove_batch(
        &mut self,
        sorted_removes: &[Tuple<P::Key>],
    ) {
        if sorted_removes.is_empty() {
            return;
        }
        // Enforced in all builds: out-of-order input would mis-subtract and silently keep or drop the
        // wrong tuples. The O(n) check is dwarfed by the O(n) rebuild.
        assert!(
            sorted_removes.windows(2).all(|w| w[0] <= w[1]),
            "remove_batch input must be sorted"
        );
        if spike_fixed() {
            let mut report = BatchReport::new(false);
            self.root = self.root.remove_batch_fixed(sorted_removes, &mut report);
            self.collapse_root();
            return;
        }
        self.root = self.root.remove_batch(sorted_removes);
        // A branch root that merged down to a single child loses a level.
        while let Node::Branch(branch) = &self.root {
            if branch.children.len() == 1 {
                let only_child = branch.children[0].clone();
                self.root = only_child;
            } else {
                break;
            }
        }
    }

    /// Approximate resident heap bytes: the sum of every leaf's byte blob plus branch child/separator
    /// vectors. Walks all pages (`O(pages)`), so call it off hot paths (memory reporting).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        fn walk<P: Page, const BRANCH_MAX: usize>(
            node: &Node<P, BRANCH_MAX>,
            acc: &mut usize,
        ) {
            match node {
                Node::Leaf(leaf) => *acc += leaf.heap_bytes(),
                Node::Branch(branch) => {
                    // `capacity`, not `len`: what is resident is what was allocated, and unlike the
                    // leaves these are `Vec`s — a branch that has split or absorbed inserts keeps
                    // spare slots. Each separator is a full `(key, doc)` pair, not a bare key.
                    *acc += branch.seps.capacity() * std::mem::size_of::<Tuple<P::Key>>()
                        + branch.children.capacity() * std::mem::size_of::<Node<P, BRANCH_MAX>>();
                    *acc += branch
                        .seps
                        .iter()
                        .map(|(key, _)| P::key_heap_bytes(key))
                        .sum::<usize>();
                    branch.children.iter().for_each(|c| walk(c, acc));
                }
            }
        }
        let mut acc = 0;
        walk(&self.root, &mut acc);
        acc
    }

    /// Total number of live tuples. Test-only (`O(n)` page walk) — prefer [`is_empty`] in non-test code.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        fn count<P: Page, const BRANCH_MAX: usize>(node: &Node<P, BRANCH_MAX>) -> usize {
            match node {
                Node::Leaf(leaf) => leaf.count(),
                Node::Branch(branch) => branch.children.iter().map(count).sum(),
            }
        }
        count(&self.root)
    }

    /// Whether the tree holds no tuples. `O(1)`: the tree is empty iff its root is an empty leaf — a
    /// non-empty tree's root is a branch or a leaf with entries, and underflowing leaves are merged, so an
    /// empty leaf only ever exists as the root of an empty tree. (Avoids walking every page like [`len`].)
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(&self.root, Node::Leaf(leaf) if leaf.count() == 0)
    }
}

/// The `u64` tree's own operations: the range cursor, which reads the fixed-width leaf layouts
/// directly, and the byte-store export of its leaf formats.
impl<const LEAF_MAX: usize, const BRANCH_MAX: usize, const DOC_BYTES: usize>
    CowBTree<LEAF_MAX, BRANCH_MAX, DOC_BYTES>
{
    /// Lazily iterate the doc ids whose key lies in `[lo, hi]`, in `(key, doc)` order. The returned
    /// iterator owns a snapshot of the tree (an `O(1)` root clone) and can be dropped mid-scan.
    #[must_use]
    pub fn range(
        &self,
        lo: u64,
        hi: u64,
    ) -> RangeIter<LEAF_MAX, BRANCH_MAX, DOC_BYTES> {
        RangeIter::new(&self.root, (lo, 0), hi)
    }

    /// Lazily iterate the doc ids whose key equals `key` (a degenerate range).
    #[must_use]
    pub fn point(
        &self,
        key: u64,
    ) -> RangeIter<LEAF_MAX, BRANCH_MAX, DOC_BYTES> {
        self.range(key, key)
    }

    /// Whether the root is a branch rather than a single leaf — tests that need to exercise the
    /// branch-routing paths assert on this, so they cannot silently pass on a tree too small to
    /// have any.
    #[cfg(test)]
    #[must_use]
    pub const fn root_is_branch(&self) -> bool {
        matches!(self.root, Node::Branch(_))
    }

    /// Whether any doc is stored under `key`. Descends to the first matching entry
    /// and stops — no full point scan.
    #[must_use]
    pub fn contains_key(
        &self,
        key: u64,
    ) -> bool {
        self.first_doc(key).is_some()
    }

    /// The smallest doc stored under `key`, or `None`. A direct reference-descent
    /// to the leaf — unlike [`point`](Self::point) it clones no page `Arc`s and
    /// allocates no cursor stack, so it is the cheap way to ask "is there one, and
    /// which" without building a cursor.
    ///
    /// Reached in production only through [`contains_key`](Self::contains_key).
    #[must_use]
    pub fn first_doc(
        &self,
        key: u64,
    ) -> Option<u64> {
        let mut node = &self.root;
        // The subtree immediately to the right of the descent path. When a key's
        // entries begin exactly at a child boundary (the key is the min of
        // `children[ci + 1]`), `child_index(key, 0)` steers into the *previous*
        // child, whose leaf then has no matching entry — the answer is that
        // subtree's minimum. (The cursor instead advances leaves via its stack.)
        //
        // It has to be the subtree, not the separator standing in for it. A
        // separator is only guaranteed to be a valid *routing* boundary, not a
        // live `min(children[ci + 1])`: removing a child's minimum without
        // triggering a rebalance leaves the separator naming a tuple that is no
        // longer in the tree, and reading a doc straight out of it hands back a
        // deleted entry. Re-deriving the minimum is one extra walk down a left
        // spine, and only on the miss path.
        let mut right_subtree: Option<&Node<Leaf<LEAF_MAX, DOC_BYTES>, BRANCH_MAX>> = None;
        loop {
            match node {
                Node::Leaf(leaf) => {
                    let pos = leaf.lower_bound(key);
                    if pos < leaf.count() && leaf.key(pos) == key {
                        return Some(leaf.doc(pos));
                    }
                    // Overshot this leaf: the next entry in key order is that minimum.
                    return right_subtree
                        .map(Node::min)
                        .filter(|&(k, _)| k == key)
                        .map(|(_, doc)| doc);
                }
                Node::Branch(branch) => {
                    let ci = branch.child_index(&key, 0);
                    if ci + 1 < branch.children.len() {
                        // Deeper levels overwrite shallower ones, which is what we want:
                        // the nearest right neighbour is the deepest one on the path.
                        right_subtree = Some(&branch.children[ci + 1]);
                    }
                    node = &branch.children[ci];
                }
            }
        }
    }

    /// Lazily iterate the full `(key, doc)` tuples whose key lies in `[lo, hi]`, in `(key, doc)` order.
    /// Like [`range`](Self::range) but yields the key too, for a consumer that must recover the
    /// indexed value and not just the entity. Owns a snapshot.
    ///
    /// No caller today — the numeric index reads docs only.
    #[must_use]
    pub fn range_tuples(
        &self,
        lo: u64,
        hi: u64,
    ) -> RangeIter<LEAF_MAX, BRANCH_MAX, DOC_BYTES, TupleExtract> {
        RangeIter::new(&self.root, (lo, 0), hi)
    }

    /// All leaf pages in key order, each paired with its [`LeafFormat`]. The bytes are the (tag-free)
    /// serialized form and the format is carried alongside, so writing the tree out to a byte store needs
    /// no further encoding — re-adopt a page with [`Leaf::from_parts`]. Test-only for now (the byte-store
    /// round-trip + format assertions); the durable-write path will re-expose it when disk lands.
    #[cfg(test)]
    #[must_use]
    pub fn leaves(&self) -> Vec<(LeafFormat, Arc<[u8]>)> {
        fn walk<const LEAF_MAX: usize, const BRANCH_MAX: usize, const DOC_BYTES: usize>(
            node: &Node<Leaf<LEAF_MAX, DOC_BYTES>, BRANCH_MAX>,
            out: &mut Vec<(LeafFormat, Arc<[u8]>)>,
        ) {
            match node {
                Node::Leaf(leaf) => out.push((leaf.format(), leaf.bytes())),
                Node::Branch(branch) => branch.children.iter().for_each(|child| walk(child, out)),
            }
        }
        let mut v = Vec::new();
        walk(&self.root, &mut v);
        v
    }
}
