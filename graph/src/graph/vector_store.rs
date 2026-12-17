//! The vector store (#4030): every vector of one attribute of one entity kind,
//! keyed by entity id, shared by the versions that hold it.
//!
//! The native vector index stores entity ids and links, never vectors
//! (Constraint 1). A search at version V reads each candidate's vector from V's
//! store: [`VectorStore::fetch`] hands back slices that borrow from the
//! version, never copies.
//!
//! ## One allocation per vector
//!
//! A [`SharedVector`] is one allocation: a 64-byte header (the holder count and
//! the length), then the floats. The allocation asks for 64-byte alignment, so
//! the floats start on a cache line and a d128 vector is exactly 8 lines. The
//! header needs only its fields' alignment, so an allocator that returns less
//! (a libc-malloc server, until #3612) costs the line alignment, never
//! soundness. Nothing writes the floats after construction.
//! A read takes the length from the header.
//! Versions share the allocation by count: every leaf that holds the vector,
//! in any version, holds one count, and the last holder to go frees it.
//!
//! ## The tree
//!
//! The entity id is the address. Its low 5 bits pick a slot in a leaf of 32,
//! and each 8 bits above pick a child in an inner node of 256. The bottom inner
//! level is the directory: it points at leaves.
//!
//! ```text
//!  id  … │ 20 … 13 │ 12 … 5 │ 4 … 0
//!        │  upper  │  dir   │ leaf slot
//!
//!  root ─► inner node (256 children) ─► … ─► directory ─► leaf
//!                                                         └ vectors: [Option<SharedVector>; 32]
//! ```
//!
//! The height grows with the largest id set, and does not shrink when that id
//! is removed (an empty store frees its root): a store whose ids are all below
//! 32 is one leaf, below 8,192 a directory over leaves, below 2^21 one inner
//! node over directories, and so on up to 8 inner levels, which cover every
//! `u64`. The root is always one node, so it never grows past 256 pointers,
//! and a read goes through one node per level of the height (#4030,
//! Signatures §13.4: the spike's root was a vector that grew 8 bytes per 2^21
//! ids, under a fixed upper level and directory).
//!
//! ## Copy-on-write
//!
//! A version is a clone of the store: one count on the root. A write walks the
//! id's path with [`Arc::make_mut`], which copies each node that another
//! version still holds and takes the rest in place. So a write copies at most
//! one node per level, and no other version ever sees it. Copying a leaf takes
//! one more count on each of its vectors; it copies no floats.
//!
//! A delete clears the slot in this version's copy of the path. A node it
//! leaves empty is dropped from this version rather than copied first. A
//! version from the delete on holds no count of the vector; older versions keep
//! theirs until they are released.
//!
//! ## Memory
//!
//! Every allocation goes through the global allocator, which in the module is
//! Redis's (Constraint 20). Each version keeps the bytes it reaches: its nodes,
//! with their `Arc` counts, and its vectors' allocations, all as requested from
//! the allocator. [`VectorStore::memory_usage`] returns that count, so it costs
//! nothing to ask. A vector counts once per id that holds it: a vector shared
//! between versions counts in each, and one allocation set under two ids of a
//! version counts twice. The count is exact when each id has its own vector.

#![cfg_attr(not(test), expect(dead_code, reason = "no caller until #4309"))]

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::any::Any;
use std::array::from_fn;
use std::mem::{size_of, take};
use std::ops::Deref;
use std::process::abort;
use std::ptr::{NonNull, copy_nonoverlapping};
use std::slice::from_raw_parts;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

/// Bytes of a cache line, and the alignment of a vector's floats.
const CACHE_LINE: usize = 64;

/// Bytes before a vector's floats: its [`VectorHeader`], padded to a line.
const VECTOR_HEADER_BYTES: usize = CACHE_LINE;
const _: () = assert!(size_of::<VectorHeader>() <= VECTOR_HEADER_BYTES);

/// An `Arc` allocation's strong and weak counts, ahead of the value.
const ARC_COUNTS_BYTES: usize = 2 * size_of::<usize>();

/// Id bits a leaf resolves, and its slots.
const LEAF_BITS: u32 = 5;
const LEAF_SLOTS: usize = 1 << LEAF_BITS;

/// Id bits an inner node resolves, and its children.
const INNER_BITS: u32 = 8;
const INNER_SLOTS: usize = 1 << INNER_BITS;

/// The header at the start of a vector's allocation; the floats start
/// [`VECTOR_HEADER_BYTES`] in.
#[repr(C)]
struct VectorHeader {
    /// Holders of the allocation: each `SharedVector`, so each leaf slot in
    /// every version that holds it.
    holders: AtomicUsize,
    /// The number of floats.
    len: usize,
}

/// One immutable `f32` vector in one allocation, shared by count.
///
/// The allocation is a 64-byte header, then the floats. A
/// clone takes one more count on the same allocation; the last one dropped
/// frees it. Nothing changes the floats after [`SharedVector::new`].
pub struct SharedVector {
    /// The allocation's start: its header. The floats start
    /// [`VECTOR_HEADER_BYTES`] in.
    header: NonNull<VectorHeader>,
}

// SAFETY: the floats are never written after construction, and the holder
// count is atomic: `Arc<[f32]>`'s contract.
unsafe impl Send for SharedVector {}
// SAFETY: as for `Send`; a shared reference only reads.
unsafe impl Sync for SharedVector {}

impl SharedVector {
    /// A new allocation holding a copy of `values`.
    #[must_use]
    pub fn new(values: &[f32]) -> Self {
        let layout = Self::layout(values.len());
        // SAFETY: the layout's size is at least the header's, so not zero.
        let Some(block) = NonNull::new(unsafe { alloc(layout) }) else {
            handle_alloc_error(layout)
        };
        let header = block.cast::<VectorHeader>();
        // SAFETY: `block` starts a fresh allocation of `layout`, aligned at
        // least as malloc's minimum, which the header's fields need: the
        // header, then `values.len()` floats from `VECTOR_HEADER_BYTES` in,
        // which do not overlap `values`.
        unsafe {
            header.write(VectorHeader {
                holders: AtomicUsize::new(1),
                len: values.len(),
            });
            let floats = block.add(VECTOR_HEADER_BYTES).cast::<f32>();
            copy_nonoverlapping(values.as_ptr(), floats.as_ptr(), values.len());
        }
        Self { header }
    }

    /// The layout of a vector of `len` floats: the header, then the floats,
    /// asking for a cache line's alignment.
    fn layout(len: usize) -> Layout {
        len.checked_mul(size_of::<f32>())
            .and_then(|floats| floats.checked_add(VECTOR_HEADER_BYTES))
            .and_then(|size| Layout::from_size_align(size, CACHE_LINE).ok())
            .expect("a vector's allocation size overflows")
    }

    /// Bytes requested from the allocator for a vector of `len` floats.
    #[must_use]
    pub const fn allocation_bytes_for(len: usize) -> usize {
        VECTOR_HEADER_BYTES + len * size_of::<f32>()
    }

    /// Bytes this vector's allocation requested from the allocator.
    #[must_use]
    pub const fn allocation_bytes(&self) -> usize {
        Self::allocation_bytes_for(self.len())
    }

    const fn header(&self) -> &VectorHeader {
        // SAFETY: `new` wrote the header, and the allocation lives while
        // `self` holds a count.
        unsafe { self.header.as_ref() }
    }

    /// The number of floats.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.header().len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The first float's address, `VECTOR_HEADER_BYTES` into the allocation:
    /// 64-byte aligned when the allocator honours the layout.
    #[must_use]
    pub const fn as_ptr(&self) -> *const f32 {
        // SAFETY: the floats start `VECTOR_HEADER_BYTES` into the allocation,
        // which lives while `self` holds a count.
        unsafe {
            self.header
                .cast::<u8>()
                .add(VECTOR_HEADER_BYTES)
                .cast::<f32>()
                .as_ptr()
        }
    }

    #[must_use]
    pub const fn as_slice(&self) -> &[f32] {
        // SAFETY: `new` wrote `len` floats right after the header and nothing
        // changes them; the allocation lives while `self` holds a count.
        unsafe { from_raw_parts(self.as_ptr(), self.len()) }
    }

    /// Whether `a` and `b` are the same allocation.
    #[must_use]
    pub fn ptr_eq(
        a: &Self,
        b: &Self,
    ) -> bool {
        a.header == b.header
    }

    /// The number of holders of this allocation.
    #[cfg(test)]
    fn holders(&self) -> usize {
        self.header().holders.load(Ordering::Acquire)
    }
}

impl Clone for SharedVector {
    fn clone(&self) -> Self {
        // A new holder is made from an existing one, so the count cannot reach
        // zero meanwhile, and nothing it guards is read here: `Relaxed`, as in
        // `Arc::clone`.
        let before = self.header().holders.fetch_add(1, Ordering::Relaxed);
        if before > isize::MAX as usize {
            abort();
        }
        Self {
            header: self.header,
        }
    }
}

impl Drop for SharedVector {
    fn drop(&mut self) {
        if self.header().holders.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        // Every other holder's last use happens before the free, as in `Arc`'s drop.
        fence(Ordering::Acquire);
        let layout = Self::layout(self.len());
        // SAFETY: this was the last holder, and the allocation, which starts at
        // the header, was made with `layout`.
        unsafe { dealloc(self.header.as_ptr().cast::<u8>(), layout) };
    }
}

impl Deref for SharedVector {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

/// The slot of `id` in its leaf.
#[inline]
const fn leaf_slot(id: u64) -> usize {
    (id & (LEAF_SLOTS as u64 - 1)) as usize
}

/// 32 slots of consecutive ids.
#[derive(Clone)]
struct Leaf {
    vectors: [Option<SharedVector>; LEAF_SLOTS],
    /// How many slots hold a vector; a leaf with none is dropped.
    live: u32,
}

impl Leaf {
    /// Puts `vector` in `slot`; returns the vector it replaces.
    const fn put(
        &mut self,
        slot: usize,
        vector: SharedVector,
    ) -> Option<SharedVector> {
        let replaced = self.vectors[slot].replace(vector);
        if replaced.is_none() {
            self.live += 1;
        }
        replaced
    }
}

/// 256 children, each spanning the same number of consecutive ids.
#[derive(Clone)]
struct Inner<Child> {
    children: [Option<Arc<Child>>; INNER_SLOTS],
    /// How many children are present; a node with none is dropped.
    live: u16,
}

/// The bottom inner level, whose children are leaves.
type Directory = Inner<Leaf>;

/// One level of the tree: a leaf or an inner node.
trait Node: Clone + 'static {
    /// Id bits this node resolves, counting from bit 0: it spans
    /// `2^SPAN_BITS` consecutive ids.
    const SPAN_BITS: u32;

    /// Bytes this node requests from the allocator, its `Arc` counts included.
    const BYTES: usize = ARC_COUNTS_BYTES + size_of::<Self>();

    /// Bytes of a chain of this node and one node per level below it.
    const CHAIN_BYTES: usize;

    fn empty() -> Self;

    /// The leaf of `id`, if this node holds one.
    fn leaf(
        &self,
        id: u64,
    ) -> Option<&Leaf>;

    /// The directory of `id` under this node, if there is one.
    fn directory(
        &self,
        id: u64,
    ) -> Option<&Directory>;

    /// The leaf of `id`, writable in this version: each missing node below
    /// this one is created and its bytes added to `bytes`, and each node
    /// another version holds is copied.
    fn leaf_mut(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> &mut Leaf;

    /// Whether this node holds exactly one vector, `id`'s.
    fn holds_only(
        &self,
        id: u64,
    ) -> bool;

    /// Removes `id`'s vector, which this node holds along with others. Each
    /// node left holding nothing is dropped from this version, not copied, and
    /// the bytes no longer reached are taken from `bytes`.
    fn remove(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> Option<SharedVector>;

    /// Calls `visit` with each node's bytes and each held vector, from
    /// `first_id` on, checking that no node is empty and that each live count
    /// is right.
    #[cfg(test)]
    fn walk(
        &self,
        first_id: u64,
        visit: &mut dyn FnMut(usize, Option<(u64, &SharedVector)>),
    );
}

impl Node for Leaf {
    const SPAN_BITS: u32 = LEAF_BITS;
    const CHAIN_BYTES: usize = Self::BYTES;

    fn empty() -> Self {
        Self {
            vectors: from_fn(|_| None),
            live: 0,
        }
    }

    #[inline]
    fn leaf(
        &self,
        _id: u64,
    ) -> Option<&Leaf> {
        Some(self)
    }

    fn directory(
        &self,
        _id: u64,
    ) -> Option<&Directory> {
        None
    }

    fn leaf_mut(
        &mut self,
        _id: u64,
        _bytes: &mut usize,
    ) -> &mut Leaf {
        self
    }

    fn holds_only(
        &self,
        id: u64,
    ) -> bool {
        self.live == 1 && self.vectors[leaf_slot(id)].is_some()
    }

    fn remove(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> Option<SharedVector> {
        let removed = self.vectors[leaf_slot(id)].take()?;
        self.live -= 1;
        *bytes -= removed.allocation_bytes();
        Some(removed)
    }

    #[cfg(test)]
    fn walk(
        &self,
        first_id: u64,
        visit: &mut dyn FnMut(usize, Option<(u64, &SharedVector)>),
    ) {
        let held = self.vectors.iter().flatten().count();
        assert!(held > 0, "an empty leaf was kept");
        assert_eq!(self.live as usize, held, "a leaf's live count");
        visit(Self::BYTES, None);
        for (slot, vector) in self.vectors.iter().enumerate() {
            if let Some(vector) = vector {
                visit(0, Some((first_id + slot as u64, vector)));
            }
        }
    }
}

impl<Child: Node> Inner<Child> {
    /// The child slot of `id`.
    #[inline]
    const fn index(id: u64) -> usize {
        ((id >> Child::SPAN_BITS) & (INNER_SLOTS as u64 - 1)) as usize
    }

    /// A node whose first child is `first`: the root one level up.
    fn above(first: Arc<Child>) -> Self {
        let mut node = Self::empty();
        node.children[0] = Some(first);
        node.live = 1;
        node
    }
}

impl<Child: Node> Node for Inner<Child> {
    const SPAN_BITS: u32 = Child::SPAN_BITS + INNER_BITS;
    const CHAIN_BYTES: usize = Self::BYTES + Child::CHAIN_BYTES;

    fn empty() -> Self {
        Self {
            children: from_fn(|_| None),
            live: 0,
        }
    }

    #[inline]
    fn leaf(
        &self,
        id: u64,
    ) -> Option<&Leaf> {
        self.children[Self::index(id)].as_deref()?.leaf(id)
    }

    #[inline]
    fn directory(
        &self,
        id: u64,
    ) -> Option<&Directory> {
        // A type test the compiler settles per `Child`: this node is the
        // directory when its children are leaves.
        if let Some(directory) = (self as &dyn Any).downcast_ref::<Directory>() {
            return Some(directory);
        }
        self.children[Self::index(id)].as_deref()?.directory(id)
    }

    fn leaf_mut(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> &mut Leaf {
        let slot = &mut self.children[Self::index(id)];
        if slot.is_none() {
            *slot = Some(Arc::new(Child::empty()));
            self.live += 1;
            *bytes += Child::BYTES;
        }
        let child = slot.as_mut().expect("filled above");
        // Copies the child if another version holds it; takes it in place if
        // this version alone does.
        Arc::make_mut(child).leaf_mut(id, bytes)
    }

    fn holds_only(
        &self,
        id: u64,
    ) -> bool {
        self.live == 1
            && self.children[Self::index(id)]
                .as_deref()
                .is_some_and(|child| child.holds_only(id))
    }

    fn remove(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> Option<SharedVector> {
        let index = Self::index(id);
        let child = self.children[index].as_ref()?;
        if child.holds_only(id) {
            // Dropped from this version without a copy: another version may
            // still hold it, and then keeps it whole.
            let child = self.children[index].take()?;
            self.live -= 1;
            let removed = child.leaf(id)?.vectors[leaf_slot(id)].clone()?;
            *bytes -= Child::CHAIN_BYTES + removed.allocation_bytes();
            return Some(removed);
        }
        Arc::make_mut(self.children[index].as_mut()?).remove(id, bytes)
    }

    #[cfg(test)]
    fn walk(
        &self,
        first_id: u64,
        visit: &mut dyn FnMut(usize, Option<(u64, &SharedVector)>),
    ) {
        let held = self.children.iter().flatten().count();
        assert!(held > 0, "an empty inner node was kept");
        assert_eq!(self.live as usize, held, "an inner node's live count");
        visit(Self::BYTES, None);
        for (index, child) in self.children.iter().enumerate() {
            if let Some(child) = child {
                child.walk(first_id + ((index as u64) << Child::SPAN_BITS), visit);
            }
        }
    }
}

type Level2 = Inner<Directory>;
type Level3 = Inner<Level2>;
type Level4 = Inner<Level3>;
type Level5 = Inner<Level4>;
type Level6 = Inner<Level5>;
type Level7 = Inner<Level6>;
type Level8 = Inner<Level7>;

/// The tree's root, by height: the number of inner levels above the leaves.
/// Height 8 resolves 69 bits, so every `u64`.
#[derive(Clone, Default)]
enum Root {
    #[default]
    Empty,
    Height0(Arc<Leaf>),
    Height1(Arc<Directory>),
    Height2(Arc<Level2>),
    Height3(Arc<Level3>),
    Height4(Arc<Level4>),
    Height5(Arc<Level5>),
    Height6(Arc<Level6>),
    Height7(Arc<Level7>),
    Height8(Arc<Level8>),
}

/// Runs `$body` with `$node` bound to the root's `Arc`, whatever its height:
/// one copy of `$body` per height, each over its own node types.
macro_rules! with_root {
    ($root:expr, $node:ident => $body:expr, empty => $empty:expr $(,)?) => {
        match $root {
            Root::Empty => $empty,
            Root::Height0($node) => $body,
            Root::Height1($node) => $body,
            Root::Height2($node) => $body,
            Root::Height3($node) => $body,
            Root::Height4($node) => $body,
            Root::Height5($node) => $body,
            Root::Height6($node) => $body,
            Root::Height7($node) => $body,
            Root::Height8($node) => $body,
        }
    };
}

/// The height whose root spans `id`.
const fn height_for(id: u64) -> u32 {
    // The id's significant bits: 0 for 0.
    let bits = match id.checked_ilog2() {
        Some(log) => log + 1,
        None => 0,
    };
    if bits <= LEAF_BITS {
        0
    } else {
        (bits - LEAF_BITS).div_ceil(INNER_BITS)
    }
}

impl Root {
    /// The number of inner levels above the leaves; `None` when empty.
    fn height(&self) -> Option<u32> {
        const fn of<N: Node>(_root: &N) -> u32 {
            (N::SPAN_BITS - LEAF_BITS) / INNER_BITS
        }
        with_root!(self, node => Some(of(&**node)), empty => None)
    }

    /// A root of `height` holding nothing, and its bytes.
    fn empty_of_height(height: u32) -> (Self, usize) {
        fn make<N: Node>(wrap: fn(Arc<N>) -> Root) -> (Root, usize) {
            (wrap(Arc::new(N::empty())), N::BYTES)
        }
        match height {
            0 => make(Self::Height0),
            1 => make(Self::Height1),
            2 => make(Self::Height2),
            3 => make(Self::Height3),
            4 => make(Self::Height4),
            5 => make(Self::Height5),
            6 => make(Self::Height6),
            7 => make(Self::Height7),
            _ => make(Self::Height8),
        }
    }

    /// This root as the first child of a new root one level up, and the new
    /// root's bytes.
    fn above(self) -> (Self, usize) {
        fn make<N: Node>(
            first: Arc<N>,
            wrap: fn(Arc<Inner<N>>) -> Root,
        ) -> (Root, usize) {
            (wrap(Arc::new(Inner::above(first))), Inner::<N>::BYTES)
        }
        match self {
            Self::Height0(node) => make(node, Self::Height1),
            Self::Height1(node) => make(node, Self::Height2),
            Self::Height2(node) => make(node, Self::Height3),
            Self::Height3(node) => make(node, Self::Height4),
            Self::Height4(node) => make(node, Self::Height5),
            Self::Height5(node) => make(node, Self::Height6),
            Self::Height6(node) => make(node, Self::Height7),
            Self::Height7(node) => make(node, Self::Height8),
            Self::Empty | Self::Height8(_) => {
                unreachable!("nothing above an empty root or height 8")
            }
        }
    }
}

/// Whether a root of type `N` spans `id`.
#[inline]
fn spans<N: Node>(id: u64) -> bool {
    id.checked_shr(N::SPAN_BITS).is_none_or(|high| high == 0)
}

/// The leaf of `id` under `root`, if the root spans `id` and holds the leaf.
#[inline]
fn leaf_under<N: Node>(
    root: &N,
    id: u64,
) -> Option<&Leaf> {
    if spans::<N>(id) { root.leaf(id) } else { None }
}

/// Bytes of a chain from a root of type `N` down to one leaf.
const fn chain_bytes<N: Node>(_root: &N) -> usize {
    N::CHAIN_BYTES
}

fn fetch_under<'version, N: Node>(
    root: &'version N,
    ids: &[u64],
    out: &mut Vec<Option<&'version [f32]>>,
) {
    out.extend(
        ids.iter().map(|&id| {
            leaf_under(root, id).and_then(|leaf| leaf.vectors[leaf_slot(id)].as_deref())
        }),
    );
}

/// One vector attribute of one entity kind, keyed by entity id: a radix tree
/// of leaves of 32 vectors under inner nodes of 256, copied on write per path
/// (see the module docs).
///
/// A clone is a new version: it shares every node, and a write to either
/// copies only the nodes on its path that the other still holds.
#[derive(Clone, Default)]
pub struct VectorStore {
    root: Root,
    /// Vectors this version holds.
    len: u64,
    /// Bytes this version reaches: its nodes, `Arc` counts included, and its
    /// vectors' allocations, as requested from the allocator.
    bytes: usize,
}

impl VectorStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of vectors this version holds.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn leaf(
        &self,
        id: u64,
    ) -> Option<&Leaf> {
        with_root!(&self.root, node => leaf_under(&**node, id), empty => None)
    }

    /// `id`'s vector at this version.
    #[must_use]
    pub fn get(
        &self,
        id: u64,
    ) -> Option<&SharedVector> {
        self.leaf(id)?.vectors[leaf_slot(id)].as_ref()
    }

    /// Grows the root until it spans ids of `height`.
    fn grow_to(
        &mut self,
        height: u32,
    ) {
        let Some(mut current) = self.root.height() else {
            let (root, bytes) = Root::empty_of_height(height);
            self.root = root;
            self.bytes += bytes;
            return;
        };
        while current < height {
            let (root, bytes) = take(&mut self.root).above();
            self.root = root;
            self.bytes += bytes;
            current += 1;
        }
    }

    /// Sets `id`'s vector in this version, taking the holder `vector`.
    /// Returns the vector it replaces. Other versions are unchanged.
    pub fn set(
        &mut self,
        id: u64,
        vector: SharedVector,
    ) -> Option<SharedVector> {
        self.grow_to(height_for(id));
        let added = vector.allocation_bytes();
        let bytes = &mut self.bytes;
        let leaf = with_root!(
            &mut self.root,
            node => Arc::make_mut(node).leaf_mut(id, bytes),
            empty => unreachable!("grown above"),
        );
        let replaced = leaf.put(leaf_slot(id), vector);
        self.bytes += added;
        match &replaced {
            Some(old) => self.bytes -= old.allocation_bytes(),
            None => self.len += 1,
        }
        replaced
    }

    /// Removes `id`'s vector from this version. Returns it, if there was one.
    /// Other versions are unchanged, and keep the vector while they hold it.
    pub fn remove(
        &mut self,
        id: u64,
    ) -> Option<SharedVector> {
        // Nothing to remove: copy no path.
        self.get(id)?;
        let removed = if with_root!(&self.root, node => node.holds_only(id), empty => false) {
            let chain = with_root!(&self.root, node => chain_bytes(&**node), empty => 0);
            let removed = self.get(id).cloned()?;
            self.root = Root::Empty;
            self.bytes -= chain + removed.allocation_bytes();
            Some(removed)
        } else {
            let bytes = &mut self.bytes;
            with_root!(
                &mut self.root,
                node => Arc::make_mut(node).remove(id, bytes),
                empty => None,
            )
        };
        if removed.is_some() {
            self.len -= 1;
        }
        removed
    }

    /// Replaces `out`'s contents with each id's vector at this version, in
    /// order: `None` where there is none. Each slice borrows the version's own
    /// allocation, never a copy (Constraint 1).
    pub fn fetch<'version>(
        &'version self,
        ids: &[u64],
        out: &mut Vec<Option<&'version [f32]>>,
    ) {
        out.clear();
        with_root!(
            &self.root,
            node => fetch_under(&**node, ids, out),
            empty => out.resize(ids.len(), None),
        );
    }

    /// Bytes this version reaches, as requested from the allocator: its nodes
    /// and its vectors' allocations (Constraint 20). A node or vector another
    /// version shares counts in each, and a vector counts once per id that
    /// holds it. The store's own struct is not included: it lives inside its
    /// owner.
    #[must_use]
    pub const fn memory_usage(&self) -> usize {
        self.bytes
    }
}

/// Every vector attribute of one entity kind: one [`VectorStore`] per
/// attribute id. A clone is a new version, sharing every store.
#[derive(Clone, Default)]
pub struct VectorStores {
    /// By ascending attribute id. `None` until the first store: a kind with
    /// no vector attribute allocates nothing.
    stores: Option<Arc<Vec<(u16, VectorStore)>>>,
}

impl VectorStores {
    /// `attribute`'s store at this version, if it has one.
    #[must_use]
    pub fn attribute(
        &self,
        attribute: u16,
    ) -> Option<&VectorStore> {
        let stores = self.stores.as_deref()?;
        let index = stores
            .binary_search_by_key(&attribute, |(id, _)| *id)
            .ok()?;
        Some(&stores[index].1)
    }

    /// `attribute`'s store, writable in this version; an empty one is added if
    /// it has none.
    pub fn attribute_mut(
        &mut self,
        attribute: u16,
    ) -> &mut VectorStore {
        let stores = Arc::make_mut(self.stores.get_or_insert_with(Arc::default));
        let index = match stores.binary_search_by_key(&attribute, |(id, _)| *id) {
            Ok(index) => index,
            Err(index) => {
                stores.insert(index, (attribute, VectorStore::new()));
                index
            }
        };
        &mut stores[index].1
    }

    /// Bytes this version reaches: the list of stores and each store's
    /// [`VectorStore::memory_usage`].
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.stores.as_deref().map_or(0, |stores| {
            ARC_COUNTS_BYTES
                + size_of::<Vec<(u16, VectorStore)>>()
                + stores.capacity() * size_of::<(u16, VectorStore)>()
                + stores
                    .iter()
                    .map(|(_, store)| store.memory_usage())
                    .sum::<usize>()
        })
    }
}

/// A test-only global allocator: the system's, plus a per-thread count of the
/// bytes live, off unless a test turns it on for its own thread with
/// [`counting_allocator::start`]. It is the allocator of the graph crate's
/// unit-test binary, so every allocation of the code under test is counted,
/// as each reaches Redis's allocator in the module (Constraint 20).
#[cfg(test)]
pub mod counting_allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::marker::PhantomData;

    struct CountingAllocator;

    thread_local! {
        /// This thread's live bytes while counting, `None` while not.
        static LIVE_BYTES: Cell<Option<isize>> = const { Cell::new(None) };
    }

    fn note(delta: isize) {
        // `try_with`: an allocation during the thread's teardown is not counted.
        let _ = LIVE_BYTES.try_with(|live| live.set(live.get().map(|bytes| bytes + delta)));
    }

    // SAFETY: every call goes to `System`, unchanged; the count is bookkeeping.
    // `alloc_zeroed` and `realloc` keep their defaults, which call these two.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(
            &self,
            layout: Layout,
        ) -> *mut u8 {
            // SAFETY: the caller's contract, passed on.
            let block = unsafe { System.alloc(layout) };
            if !block.is_null() {
                note(layout.size() as isize);
            }
            block
        }

        unsafe fn dealloc(
            &self,
            block: *mut u8,
            layout: Layout,
        ) {
            // SAFETY: the caller's contract, passed on.
            unsafe { System.dealloc(block, layout) };
            note(-(layout.size() as isize));
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    /// Counts this thread's allocations from [`start`] until dropped. Not
    /// `Send`: the count belongs to the thread that started it.
    pub struct Count(PhantomData<*const ()>);

    /// Starts counting this thread's live bytes from zero.
    #[must_use]
    pub fn start() -> Count {
        LIVE_BYTES.with(|live| live.set(Some(0)));
        Count(PhantomData)
    }

    impl Count {
        /// Bytes this thread allocated since [`start`] and has not freed.
        #[must_use]
        pub fn live_bytes(&self) -> isize {
            LIVE_BYTES.with(Cell::get).unwrap_or_default()
        }
    }

    impl Drop for Count {
        fn drop(&mut self) {
            LIVE_BYTES.with(|live| live.set(None));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::ptr::null;

    use super::*;

    /// A vector of `len` floats, distinct for each `seed`.
    fn vector(
        seed: u64,
        len: usize,
    ) -> SharedVector {
        let values: Vec<f32> = (0..len)
            .map(|i| (seed as f32).mul_add(0.25, i as f32))
            .collect();
        SharedVector::new(&values)
    }

    /// splitmix64: a fixed sequence for a fixed seed.
    struct Rng(u64);

    impl Rng {
        const fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        const fn below(
            &mut self,
            bound: u64,
        ) -> u64 {
            self.next() % bound
        }
    }

    /// Ids at each height's edges, up to `u64::MAX`.
    fn edge_ids() -> Vec<u64> {
        let mut ids = vec![0, 31, 32, 8_191, 8_192, (1 << 21) - 1, 1 << 21];
        for bits in [29, 37, 45, 53, 61] {
            ids.extend([(1u64 << bits) - 1, 1 << bits]);
        }
        ids.extend([u64::MAX - 1, u64::MAX]);
        ids
    }

    impl VectorStore {
        /// Walks the tree, checking each node's live count, that no node is
        /// empty, and the store's length and bytes; returns the vectors by id.
        fn walked(&self) -> BTreeMap<u64, SharedVector> {
            let mut bytes = 0;
            let mut vectors = BTreeMap::new();
            with_root!(
                &self.root,
                node => node.walk(0, &mut |node_bytes, vector| {
                    bytes += node_bytes;
                    if let Some((id, vector)) = vector {
                        bytes += vector.allocation_bytes();
                        vectors.insert(id, vector.clone());
                    }
                }),
                empty => (),
            );
            assert_eq!(self.len, vectors.len() as u64, "len against the walk");
            assert_eq!(self.bytes, bytes, "bytes against the walk");
            assert_eq!(
                self.len == 0,
                matches!(self.root, Root::Empty),
                "an empty store has no root"
            );
            vectors
        }

        /// The root node's address, to tell a shared root from a copied one.
        fn root_address(&self) -> *const () {
            with_root!(&self.root, node => Arc::as_ptr(node).cast(), empty => null())
        }
    }

    #[test]
    fn a_shared_vector_is_one_cache_line_aligned_allocation() {
        for len in [0, 1, 3, 16, 128, 769] {
            let values: Vec<f32> = (0..len).map(|i| i as f32 - 2.5).collect();
            let a = SharedVector::new(&values);
            assert_eq!(
                a.as_ptr() as usize % CACHE_LINE,
                0,
                "the floats start on a line"
            );
            assert_eq!((a.len(), a.is_empty()), (len, len == 0));
            assert_eq!(&*a, values.as_slice());
            assert_eq!(a.allocation_bytes(), 64 + 4 * len);
            let b = a.clone();
            assert!(
                SharedVector::ptr_eq(&a, &b),
                "a clone is the same allocation"
            );
            assert_eq!(a.holders(), 2);
            drop(a);
            assert_eq!(b.holders(), 1);
            assert!(!SharedVector::ptr_eq(&b, &SharedVector::new(&values)));
        }
    }

    /// Each height spans exactly its ids: an id past the root's span reads as
    /// absent, not as another id's slot, and removing every id returns every
    /// node.
    #[test]
    fn every_height_reads_its_own_ids_and_no_others() {
        let empty = VectorStore::new();
        let mut out = vec![Some(&[1.0f32][..])];
        empty.fetch(&[0, u64::MAX], &mut out);
        assert_eq!(out, [None, None], "an empty store holds nothing");
        for &top in &edge_ids() {
            let mut store = VectorStore::new();
            let ids = [0, top / 3, top / 2, top];
            for &id in &ids {
                store.set(id, vector(id, 4));
            }
            assert_eq!(
                store.root.height(),
                Some(height_for(top)),
                "height for {top}"
            );
            let above = top.checked_mul(2).map_or(top, |doubled| doubled + 1);
            let asked = [top, above, 0, top / 2, top];
            let mut out = vec![None; 9];
            store.fetch(&asked, &mut out);
            assert_eq!(out.len(), asked.len(), "fetch replaces what `out` held");
            for (&id, got) in asked.iter().zip(&out) {
                let held = ids.contains(&id).then(|| vector(id, 4));
                assert_eq!(*got, held.as_deref(), "id {id} under {top}");
                assert_eq!(store.get(id).map(|v| v.to_vec()), held.map(|v| v.to_vec()));
            }
            assert!(
                store
                    .walked()
                    .keys()
                    .eq(ids.iter().collect::<BTreeSet<_>>())
            );
            for &id in &ids {
                store.remove(id);
                store.walked();
            }
            assert!(store.is_empty());
            assert_eq!(
                store.memory_usage(),
                0,
                "every node and vector of {top} returned"
            );
        }
    }

    /// Constraint 1: two versions sharing a vector return the same allocation,
    /// the one set, never a copy; after a delete the new version holds nothing
    /// for the id, while an older version still returns it.
    #[test]
    fn fetch_borrows_the_versions_allocation_and_a_delete_leaves_older_versions_whole() {
        let handles: Vec<SharedVector> = (0..200).map(|id| vector(id, 128)).collect();
        let ids: Vec<u64> = (0..200).collect();
        let mut first = VectorStore::new();
        for (&id, handle) in ids.iter().zip(&handles) {
            first.set(id, handle.clone());
        }
        let mut second = first.clone();
        let (mut from_first, mut from_second) = (Vec::new(), Vec::new());
        first.fetch(&ids, &mut from_first);
        second.fetch(&ids, &mut from_second);
        for ((handle, a), b) in handles.iter().zip(&from_first).zip(&from_second) {
            assert_eq!(
                a.unwrap().as_ptr(),
                handle.as_ptr(),
                "the version's own allocation"
            );
            assert_eq!(
                a.unwrap().as_ptr(),
                b.unwrap().as_ptr(),
                "both versions share it"
            );
        }
        drop((from_first, from_second));

        // A write through the second version copies its leaf, not the floats.
        second.set(7, vector(10_007, 128));
        assert_eq!(first.get(7).unwrap().as_ptr(), handles[7].as_ptr());
        assert_eq!(
            second.get(5).unwrap().as_ptr(),
            handles[5].as_ptr(),
            "the copy shares the rest"
        );

        // The delete: a third version from the second.
        let mut third = second.clone();
        assert!(SharedVector::ptr_eq(&third.remove(5).unwrap(), &handles[5]));
        let mut out = Vec::new();
        third.fetch(&[5], &mut out);
        assert_eq!(
            out,
            [None],
            "the version from the delete on has no vector for 5"
        );
        second.fetch(&[5], &mut out);
        assert_eq!(
            out[0].unwrap().as_ptr(),
            handles[5].as_ptr(),
            "an older version still returns it"
        );
        drop(out);
        // Vector 5's holders: the test's handle, the first version's leaf and
        // the second's copy. The third version holds none of it.
        assert_eq!(handles[5].holders(), 3);
        drop((first, second));
        assert_eq!(handles[5].holders(), 1, "only the test's handle is left");
        assert_eq!(handles[6].holders(), 2, "the third version still holds 6");
        drop(third);
        assert!(handles.iter().all(|handle| handle.holders() == 1));
    }

    /// What a version fetches, by id: each vector's address and bits.
    fn fetched(
        store: &VectorStore,
        ids: &[u64],
    ) -> Vec<Option<(usize, Vec<u32>)>> {
        let mut out = Vec::new();
        store.fetch(ids, &mut out);
        out.iter()
            .map(|got| got.map(|v| (v.as_ptr() as usize, v.iter().map(|x| x.to_bits()).collect())))
            .collect()
    }

    /// Builds a store, keeps an older version, writes through a newer one with
    /// `write` (and deletes), and compares what the older version fetches, its
    /// length and its bytes with what they were before. The first difference
    /// is the error.
    fn older_version_unchanged(
        write: fn(&mut VectorStore, u64, SharedVector)
    ) -> Result<(), String> {
        // A new leaf under a shared directory and a new directory under a
        // shared inner node, first, while their parents are still shared; then
        // replaces in shared leaves, a new id in a shared leaf, and a taller root.
        const WRITES: [u64; 13] = [
            8_200,
            (2 << 22) + (5 << 13),
            0,
            1,
            31,
            500,
            997 * 5,
            1 << 22,
            2_000,
            2_001,
            1 << 30,
            1 << 40,
            u64::MAX,
        ];
        let base: Vec<u64> = (0..2_000)
            .chain((1..100).map(|k| k * 997))
            .chain((1..20).map(|k| k << 22))
            .collect();
        let mut older = VectorStore::new();
        for &id in &base {
            older.set(id, vector(id, 32));
        }
        let asked: Vec<u64> = base.iter().copied().chain(WRITES).collect();
        let before = (fetched(&older, &asked), older.len(), older.memory_usage());

        let mut newer = older.clone();
        for (seed, &id) in WRITES.iter().enumerate() {
            write(&mut newer, id, vector(50_000 + seed as u64, 32));
        }
        for id in [2, 997 * 7, 3 << 22, 999] {
            newer.remove(id);
        }
        let after = (fetched(&older, &asked), older.len(), older.memory_usage());
        if let Some(((id, was), now)) = asked
            .iter()
            .zip(&before.0)
            .zip(&after.0)
            .find(|((_, was), now)| was != now)
        {
            return Err(format!(
                "the older version's id {id} changed: {was:?} -> {now:?}"
            ));
        }
        if (before.1, before.2) != (after.1, after.2) {
            return Err("the older version's length or bytes changed".into());
        }
        // Not vacuous: the newer version did take the writes.
        let newer_now = fetched(&newer, &asked);
        if newer_now[0] == before.0[0] || newer_now[base.len()] == before.0[base.len()] {
            return Err("the newer version did not take the writes".into());
        }
        older.walked();
        Ok(())
    }

    /// Writes into the leaf `id`'s version shares with any other, without
    /// copying it: deliberately broken, the control for the check above.
    fn write_into_the_shared_leaf(
        store: &mut VectorStore,
        id: u64,
        vector: SharedVector,
    ) {
        let leaf: Option<&Arc<Leaf>> = match &store.root {
            Root::Height0(leaf) => Some(leaf),
            root => with_root!(
                root,
                node => leaf_under(&**node, id).and_then(|_| node.directory(id))
                    .and_then(|directory| directory.children[Directory::index(id)].as_ref()),
                empty => None,
            ),
        };
        let Some(leaf) = leaf else {
            store.set(id, vector);
            return;
        };
        let leaf = Arc::as_ptr(leaf).cast_mut();
        // SAFETY: test-only, and wrong on purpose: the leaf is written through
        // the `Arc`'s own pointer while no reference into it is alive. Every
        // version sharing it sees the write, which is what the check must catch.
        drop(unsafe { (*leaf).put(leaf_slot(id), vector) });
    }

    /// Copy-on-write: a write through a new version changes nothing an older
    /// version fetches.
    #[test]
    fn a_write_changes_nothing_an_older_version_fetches() {
        older_version_unchanged(|store, id, vector| drop(store.set(id, vector))).unwrap();
    }

    /// The control: the same check, with a write into a leaf the older version
    /// shares, must fail.
    #[test]
    fn the_older_version_check_fails_on_a_write_into_a_shared_leaf() {
        let error =
            older_version_unchanged(write_into_the_shared_leaf).expect_err("the control must fail");
        assert!(error.contains("older version's id"), "{error}");
    }

    /// A delete of an absent id copies no path.
    #[test]
    fn a_remove_of_an_absent_id_copies_nothing() {
        let mut older = VectorStore::new();
        for id in 0..1_000 {
            older.set(id, vector(id, 8));
        }
        let mut newer = older.clone();
        assert!(newer.remove(1_000).is_none() && newer.remove(1 << 50).is_none());
        assert_eq!(newer.root_address(), older.root_address(), "still shared");
        assert!(newer.remove(999).is_some());
        assert_ne!(
            newer.root_address(),
            older.root_address(),
            "a real remove copies the path"
        );
    }

    /// Versions against a model: random sets, replaces, deletes, new versions
    /// and released ones. Each version must hold exactly its model's vectors,
    /// the same allocations, with its bytes those of its own tree.
    #[test]
    fn versions_match_a_model_under_random_writes() {
        let mut rng = Rng(0x4030_0001);
        let edges = edge_ids();
        let mut versions: Vec<(VectorStore, BTreeMap<u64, SharedVector>)> =
            vec![Default::default()];
        let address = |vector: Option<SharedVector>| vector.map(|v| v.as_ptr());
        for step in 0..6_000 {
            let which = rng.below(versions.len() as u64) as usize;
            match rng.below(100) {
                0..=4 if versions.len() < 6 => versions.push(versions[which].clone()),
                5..=7 if versions.len() > 1 => drop(versions.swap_remove(which)),
                8..=59 => {
                    let id = match rng.below(10) {
                        0..=5 => rng.below(3_000),
                        6..=7 => rng.below(200) * 997,
                        8 => edges[rng.below(edges.len() as u64) as usize],
                        _ => rng.next(),
                    };
                    let v = vector(step, 1 + rng.below(9) as usize);
                    let (store, model) = &mut versions[which];
                    assert_eq!(
                        address(store.set(id, v.clone())),
                        address(model.insert(id, v)),
                        "step {step}"
                    );
                }
                _ => {
                    let (store, model) = &mut versions[which];
                    let id = match model.len() as u64 {
                        0 => rng.below(3_000),
                        n if rng.below(4) == 0 => rng.below(3_000) + n,
                        n => *model.keys().nth(rng.below(n) as usize).unwrap(),
                    };
                    assert_eq!(
                        address(store.remove(id)),
                        address(model.remove(&id)),
                        "step {step}"
                    );
                }
            }
            for (store, model) in &versions {
                let walked = store.walked();
                assert!(
                    walked
                        .iter()
                        .map(|(id, vector)| (*id, vector.as_ptr()))
                        .eq(model.iter().map(|(id, vector)| (*id, vector.as_ptr()))),
                    "step {step}"
                );
                let ids: Vec<u64> = model.keys().copied().chain([3_001, 1 << 33]).collect();
                let mut out = Vec::new();
                store.fetch(&ids, &mut out);
                assert!(
                    out.iter()
                        .map(|got| got.map(<[f32]>::as_ptr))
                        .eq(ids.iter().map(|id| model.get(id).map(SharedVector::as_ptr))),
                    "step {step}"
                );
            }
        }
    }

    /// Constraint 20: everything the store allocates goes through the global
    /// allocator, and `memory_usage` is exactly what is live.
    #[test]
    fn memory_usage_is_what_the_allocator_holds() {
        let dense: Vec<u64> = (0..3_000).collect();
        let sparse: Vec<u64> = (1..300).map(|k| k * 100).chain(edge_ids()).collect();
        let count = counting_allocator::start();
        let mut store = VectorStore::new();
        for &id in dense.iter().chain(&sparse) {
            store.set(id, vector(id, 1 + (id % 200) as usize));
        }
        for &id in dense.iter().step_by(3) {
            store.set(id, vector(id + 1, 128));
        }
        for &id in dense[1_000..1_500].iter().chain(sparse.iter().step_by(2)) {
            store.remove(id);
        }
        let live = count.live_bytes();
        assert!(live > 1_000_000, "the allocator counted: {live}");
        assert_eq!(live, store.memory_usage() as isize, "one version");

        // A newer version: its writes copy paths, which the older one keeps.
        let mut newer = store.clone();
        for &id in dense.iter().step_by(7) {
            newer.set(id, vector(id + 2, 64));
        }
        for &id in sparse.iter().skip(1).step_by(2) {
            newer.remove(id);
        }
        assert!(
            count.live_bytes() > newer.memory_usage() as isize,
            "the older version holds more"
        );
        drop(store);
        assert_eq!(
            count.live_bytes(),
            newer.memory_usage() as isize,
            "the older version released"
        );
        drop(newer);
        assert_eq!(count.live_bytes(), 0, "everything returned");

        // One allocation under two ids counts once per id.
        let mut twice = VectorStore::new();
        let shared = vector(1, 16);
        twice.set(0, shared.clone());
        twice.set(1, shared);
        assert_eq!(
            twice.memory_usage(),
            Leaf::BYTES + 2 * SharedVector::allocation_bytes_for(16),
            "per id"
        );
        drop(twice);

        let mut stores = VectorStores::default();
        assert_eq!(stores.memory_usage(), 0);
        for attribute in [9, 1, 5, 3, 7] {
            for id in 0..100 {
                stores
                    .attribute_mut(attribute)
                    .set(id * u64::from(attribute), vector(id, 16));
            }
        }
        assert_eq!(
            count.live_bytes(),
            stores.memory_usage() as isize,
            "every attribute's store"
        );
        drop(stores);
        assert_eq!(count.live_bytes(), 0);
    }

    #[test]
    fn vector_stores_find_each_attribute_and_copy_on_write() {
        let mut older = VectorStores::default();
        assert!(older.attribute(1).is_none());
        for attribute in [5, 1, 9] {
            older
                .attribute_mut(attribute)
                .set(u64::from(attribute), vector(1, 4));
        }
        let mut newer = older.clone();
        newer.attribute_mut(5).set(6, vector(6, 4));
        newer.attribute_mut(2).set(2, vector(2, 4));
        for attribute in [1, 5, 9] {
            assert!(
                older
                    .attribute(attribute)
                    .unwrap()
                    .get(u64::from(attribute))
                    .is_some()
            );
            assert_eq!(
                older.attribute(attribute).unwrap().len(),
                1,
                "the older version's store"
            );
        }
        assert!(
            older.attribute(2).is_none(),
            "added in the newer version only"
        );
        assert_eq!(
            (
                newer.attribute(5).unwrap().len(),
                newer.attribute(2).unwrap().len()
            ),
            (2, 1)
        );
        assert!(newer.attribute(3).is_none());
    }
}
