//! The vector store (#4030): every vector of one attribute of one entity kind,
//! keyed by entity id, shared by the versions that hold it.
//!
//! The native vector index stores entity ids and links, never vectors
//! (Constraint 1). A search at version V reads each candidate's vector from V's
//! store: [`VectorStore::prefetch`] starts the loads, and [`VectorStore::fetch`]
//! hands back slices that borrow from the version, never copies.
//!
//! ## One allocation per vector
//!
//! A [`SharedVector`] is one allocation: a 64-byte header (the holder count and
//! the length), then the floats. The allocation asks for 64-byte alignment, so
//! the floats start on a cache line and a d128 vector is exactly 8 lines. The
//! header needs only its fields' alignment, so an allocator that returns less
//! (a libc-malloc server, until #3612) costs the line alignment, never
//! soundness. Nothing writes the floats after construction.
//! A read takes the length from the header, so the prefetch loads the header
//! line before the floats.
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
//! The height is a number the root keeps beside it, not a type: a walk counts
//! it down one level per node, and an inner node's children are leaves at the
//! directory and inner nodes above it. So one inner-node type serves every
//! height.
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

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::arch::asm;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::x86_64::{_MM_HINT_T0, _MM_HINT_T1, _mm_prefetch};
use std::array::from_fn;
use std::fmt::{self, Debug, Formatter};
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

/// Ids handled per batch by [`VectorStore::prefetch`]'s stages.
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
const PREFETCH_BATCH: usize = 32;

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
        let (vector, floats) = Self::allocate(values.len());
        // SAFETY: `allocate` left room for `values.len()` floats at `floats`,
        // in a fresh allocation that does not overlap `values`.
        unsafe { copy_nonoverlapping(values.as_ptr(), floats.as_ptr(), values.len()) };
        vector
    }

    /// A new allocation of `len` floats, float `i` being `next(i)`, each
    /// written straight into the allocation: a decoder needs no buffer of its
    /// own to copy from.
    ///
    /// # Errors
    /// The first error `next` returns. The allocation is freed first.
    pub fn try_from_fn<E>(
        len: usize,
        mut next: impl FnMut(usize) -> Result<f32, E>,
    ) -> Result<Self, E> {
        let (vector, floats) = Self::allocate(len);
        for i in 0..len {
            // On an error `vector` drops and frees the allocation.
            let value = next(i)?;
            // SAFETY: `allocate` left room for `len` floats at `floats`.
            unsafe { floats.add(i).write(value) };
        }
        Ok(vector)
    }

    /// A new allocation for `len` floats: the header written, holding one
    /// count, and the address of the first float, which is not written.
    ///
    /// The caller writes all `len` floats before anything reads them. Until
    /// then the vector may only be dropped: its drop reads the header alone.
    fn allocate(len: usize) -> (Self, NonNull<f32>) {
        let layout = Self::layout(len);
        // SAFETY: the layout's size is at least the header's, so not zero.
        let Some(block) = NonNull::new(unsafe { alloc(layout) }) else {
            handle_alloc_error(layout)
        };
        let header = block.cast::<VectorHeader>();
        // SAFETY: `block` starts a fresh allocation of `layout`, aligned at
        // least as malloc's minimum, which the header's fields need: the
        // header, then `len` floats from `VECTOR_HEADER_BYTES` in.
        let floats = unsafe {
            header.write(VectorHeader {
                holders: AtomicUsize::new(1),
                len,
            });
            block.add(VECTOR_HEADER_BYTES).cast::<f32>()
        };
        (Self { header }, floats)
    }

    /// The layout of a vector of `len` floats: the header, then the floats,
    /// asking for a cache line's alignment.
    fn layout(len: usize) -> Layout {
        len.checked_mul(size_of::<f32>())
            .and_then(|floats| floats.checked_add(VECTOR_HEADER_BYTES))
            .and_then(|size| Layout::from_size_align(size, CACHE_LINE).ok())
            .expect("a vector's allocation size overflows")
    }

    /// Bytes this vector's allocation requested from the allocator: its
    /// layout's size, so what the store counts is what `new` allocated.
    pub(crate) fn allocation_bytes(&self) -> usize {
        Self::layout(self.len()).size()
    }

    const fn header(&self) -> &VectorHeader {
        // SAFETY: `new` wrote the header, and the allocation lives while
        // `self` holds a count.
        unsafe { self.header.as_ref() }
    }

    /// The number of floats. Callers outside this module read it from the
    /// slice, through `Deref`.
    const fn len(&self) -> usize {
        self.header().len
    }

    /// The first float's address, `VECTOR_HEADER_BYTES` into the allocation:
    /// 64-byte aligned when the allocator honours the layout.
    const fn as_ptr(&self) -> *const f32 {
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

    const fn as_slice(&self) -> &[f32] {
        // SAFETY: `new` wrote `len` floats right after the header and nothing
        // changes them; the allocation lives while `self` holds a count.
        unsafe { from_raw_parts(self.as_ptr(), self.len()) }
    }

    /// Whether `a` and `b` are the same allocation.
    #[cfg(test)]
    fn ptr_eq(
        a: &Self,
        b: &Self,
    ) -> bool {
        a.header == b.header
    }

    /// The number of holders of this allocation.
    pub(crate) fn holders(&self) -> usize {
        self.header().holders.load(Ordering::Acquire)
    }
}

impl Debug for SharedVector {
    /// The floats, as a slice prints them.
    fn fmt(
        &self,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        Debug::fmt(self.as_slice(), f)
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

/// The cache a prefetch loads a line into, for [`prefetch_line`] and
/// [`prefetch_lines`], the crate's one prefetch helper (the vector store's, and
/// the vector search's from #4314).
///
/// | level | aarch64 | x86_64 |
/// |---|---|---|
/// | [`CacheLevel::L1`] | `prfm pldl1keep` | `prefetcht0` |
/// | [`CacheLevel::L2`] | `prfm pldl2keep` | `prefetcht1` |
///
/// Other targets, and Miri, emit nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub enum CacheLevel {
    /// The first level: for the few lines a read needs first, such as the
    /// path to a vector and its header.
    L1,
    /// The second: for a batch's vectors. Measured for #4339 on an Apple M5, a
    /// fetch of 32 random vectors from memory, each then read in full, took
    /// 0.47-0.52x the time without a prefetch with the floats sent here,
    /// against 0.61-0.82x with them sent to the first level, at d128 and
    /// d768. A d128 batch fits the first level and still gained, so the
    /// limit is more likely the misses the first level keeps in flight; that
    /// was not measured, nor was x86_64.
    L2,
}

/// Starts loading the cache line holding `address` into `level` (see
/// [`CacheLevel`] for the instruction). A hint only: it never faults,
/// whatever the address, and changes nothing a program can observe but
/// timing.
#[inline]
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub fn prefetch_line(
    address: *const u8,
    level: CacheLevel,
) {
    #[cfg(test)]
    tests::note_prefetch(address, level);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: a prefetch never faults, whatever the address; SSE is part of
    // the x86_64 baseline.
    unsafe {
        match level {
            CacheLevel::L1 => _mm_prefetch::<_MM_HINT_T0>(address.cast()),
            CacheLevel::L2 => _mm_prefetch::<_MM_HINT_T1>(address.cast()),
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm` never faults, whatever the address, and writes no
    // register or memory.
    unsafe {
        match level {
            CacheLevel::L1 => asm!(
                "prfm pldl1keep, [{address}]",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly),
            ),
            CacheLevel::L2 => asm!(
                "prfm pldl2keep, [{address}]",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly),
            ),
        }
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
    let _ = (address, level);
}

/// Starts loading into `level` each cache line that holds any of the `bytes`
/// bytes from `start`: the line holding `start` through the line holding the
/// last byte, whether or not `start` is on a line. Nothing for 0 bytes.
#[inline]
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
pub fn prefetch_lines(
    start: *const u8,
    bytes: usize,
    level: CacheLevel,
) {
    if bytes == 0 {
        return;
    }
    let end = start.wrapping_add(bytes);
    let mut line = start.wrapping_sub(start.addr() % CACHE_LINE);
    while line < end {
        prefetch_line(line, level);
        line = line.wrapping_add(CACHE_LINE);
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
    /// Bytes a leaf requests from the allocator, its `Arc` counts included.
    const BYTES: usize = ARC_COUNTS_BYTES + size_of::<Self>();

    fn empty() -> Self {
        Self {
            vectors: from_fn(|_| None),
            live: 0,
        }
    }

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

    /// Whether this leaf holds exactly one vector, `id`'s.
    const fn holds_only(
        &self,
        id: u64,
    ) -> bool {
        self.live == 1 && self.vectors[leaf_slot(id)].is_some()
    }

    /// Removes `id`'s vector, which this leaf holds along with others, and
    /// takes its bytes from `bytes`.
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

    /// Calls `visit` with this leaf's bytes and each vector it holds, from
    /// `first_id` on, checking that it is not empty and that its live count
    /// is right.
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

/// A directory's slots: one leaf of 32 ids each.
type Leaves = [Option<Arc<Leaf>>; INNER_SLOTS];

/// 256 children, each spanning the same number of consecutive ids.
///
/// An inner node's level counts the inner levels from the leaves up: the
/// directory is level 1 and its children are leaves; a node at level `n` above
/// it has children at level `n - 1`. The level is not stored: a walk counts it
/// down from the root's height.
#[derive(Clone)]
struct Inner {
    children: Children,
    /// How many children are present; a node with none is dropped.
    live: u16,
}

/// An inner node's children: leaves for the directory, inner nodes above it.
#[derive(Clone)]
enum Children {
    Leaves(Leaves),
    Inners([Option<Arc<Inner>>; INNER_SLOTS]),
}

/// Id bits a node `height` levels above the leaves resolves: it spans
/// `2^span_bits(height)` consecutive ids.
const fn span_bits(height: u32) -> u32 {
    LEAF_BITS + INNER_BITS * height
}

/// The child slot of `id` in an inner node at `level`, 1 for the directory.
#[inline]
const fn index(
    id: u64,
    level: u32,
) -> usize {
    ((id >> span_bits(level - 1)) & (INNER_SLOTS as u64 - 1)) as usize
}

/// Whether a root `height` levels above the leaves spans `id`.
#[inline]
fn spans(
    height: u32,
    id: u64,
) -> bool {
    id.checked_shr(span_bits(height))
        .is_none_or(|high| high == 0)
}

/// Bytes of a chain of one node per level, from `height` down to one leaf.
const fn chain_bytes(height: u32) -> usize {
    height as usize * Inner::BYTES + Leaf::BYTES
}

/// The child in `slot`, writable in this version: a new one made by `empty`,
/// its bytes added to `bytes`, if the slot is empty; a copy, if another
/// version holds it.
fn child_mut<'node, Child: Clone>(
    slot: &'node mut Option<Arc<Child>>,
    live: &mut u16,
    bytes: &mut usize,
    child_bytes: usize,
    empty: impl FnOnce() -> Child,
) -> &'node mut Child {
    let child = slot.get_or_insert_with(|| {
        *live += 1;
        *bytes += child_bytes;
        Arc::new(empty())
    });
    // Copies the child if another version holds it; takes it in place if
    // this version alone does.
    Arc::make_mut(child)
}

impl Inner {
    /// Bytes an inner node requests from the allocator, its `Arc` counts
    /// included.
    const BYTES: usize = ARC_COUNTS_BYTES + size_of::<Self>();

    /// An empty node at `level`.
    fn empty(level: u32) -> Self {
        let children = if level == 1 {
            Children::Leaves(from_fn(|_| None))
        } else {
            Children::Inners(from_fn(|_| None))
        };
        Self { children, live: 0 }
    }

    /// The slots of `id`'s directory under this node at `level`, if there is
    /// one.
    #[inline]
    fn directory(
        &self,
        id: u64,
        level: u32,
    ) -> Option<&Leaves> {
        let (mut node, mut level) = (self, level);
        loop {
            match &node.children {
                Children::Leaves(leaves) => return Some(leaves),
                Children::Inners(children) => {
                    node = children[index(id, level)].as_deref()?;
                    level -= 1;
                }
            }
        }
    }

    /// The leaf of `id` under this node at `level`, if there is one.
    #[inline]
    fn leaf(
        &self,
        id: u64,
        level: u32,
    ) -> Option<&Leaf> {
        self.directory(id, level)?[index(id, 1)].as_deref()
    }

    /// The leaf of `id` under this node at `level`, writable in this version:
    /// each missing node below this one is created and its bytes added to
    /// `bytes`, and each node another version holds is copied.
    fn leaf_mut(
        &mut self,
        id: u64,
        level: u32,
        bytes: &mut usize,
    ) -> &mut Leaf {
        let slot = index(id, level);
        match &mut self.children {
            Children::Leaves(leaves) => child_mut(
                &mut leaves[slot],
                &mut self.live,
                bytes,
                Leaf::BYTES,
                Leaf::empty,
            ),
            Children::Inners(children) => child_mut(
                &mut children[slot],
                &mut self.live,
                bytes,
                Self::BYTES,
                || Self::empty(level - 1),
            )
            .leaf_mut(id, level - 1, bytes),
        }
    }

    /// Whether this node at `level` holds exactly one vector, `id`'s.
    fn holds_only(
        &self,
        id: u64,
        level: u32,
    ) -> bool {
        let slot = index(id, level);
        self.live == 1
            && match &self.children {
                Children::Leaves(leaves) => leaves[slot]
                    .as_deref()
                    .is_some_and(|leaf| leaf.holds_only(id)),
                Children::Inners(children) => children[slot]
                    .as_deref()
                    .is_some_and(|child| child.holds_only(id, level - 1)),
            }
    }

    /// Removes `id`'s vector, which this node at `level` holds along with
    /// others. A child left holding nothing is dropped from this version, not
    /// copied, and the bytes no longer reached are taken from `bytes`.
    fn remove(
        &mut self,
        id: u64,
        level: u32,
        bytes: &mut usize,
    ) -> Option<SharedVector> {
        let slot = index(id, level);
        match &mut self.children {
            Children::Leaves(leaves) => {
                if leaves[slot].as_deref()?.holds_only(id) {
                    // Dropped from this version without a copy: another
                    // version may still hold it, and then keeps it whole.
                    let leaf = leaves[slot].take()?;
                    self.live -= 1;
                    let removed = leaf.vectors[leaf_slot(id)].clone()?;
                    *bytes -= Leaf::BYTES + removed.allocation_bytes();
                    return Some(removed);
                }
                Arc::make_mut(leaves[slot].as_mut()?).remove(id, bytes)
            }
            Children::Inners(children) => {
                if children[slot].as_deref()?.holds_only(id, level - 1) {
                    let child = children[slot].take()?;
                    self.live -= 1;
                    let removed = child.leaf(id, level - 1)?.vectors[leaf_slot(id)].clone()?;
                    *bytes -= chain_bytes(level - 1) + removed.allocation_bytes();
                    return Some(removed);
                }
                Arc::make_mut(children[slot].as_mut()?).remove(id, level - 1, bytes)
            }
        }
    }

    /// Calls `visit` with each node's bytes and each held vector under this
    /// node at `level`, from `first_id` on, checking that no node is empty,
    /// that each live count is right, and that leaves sit at level 1 only.
    #[cfg(test)]
    fn walk(
        &self,
        level: u32,
        first_id: u64,
        visit: &mut dyn FnMut(usize, Option<(u64, &SharedVector)>),
    ) {
        let child_first_id = |slot: usize| first_id + ((slot as u64) << span_bits(level - 1));
        visit(Self::BYTES, None);
        let held = match &self.children {
            Children::Leaves(leaves) => {
                assert_eq!(level, 1, "leaves under a node above the directory");
                for (slot, leaf) in leaves.iter().enumerate() {
                    if let Some(leaf) = leaf {
                        leaf.walk(child_first_id(slot), visit);
                    }
                }
                leaves.iter().flatten().count()
            }
            Children::Inners(children) => {
                assert!(level > 1, "inner nodes under the directory");
                for (slot, child) in children.iter().enumerate() {
                    if let Some(child) = child {
                        child.walk(level - 1, child_first_id(slot), visit);
                    }
                }
                children.iter().flatten().count()
            }
        };
        assert!(held > 0, "an empty inner node was kept");
        assert_eq!(self.live as usize, held, "an inner node's live count");
    }
}

/// The tree's root. Its height is the number of inner levels above the
/// leaves; height 8 resolves 69 bits, so every `u64`.
#[derive(Clone, Default)]
enum Root {
    #[default]
    Empty,
    /// Height 0: one leaf, while every id held is below 32.
    Leaf(Arc<Leaf>),
    /// An inner node `height` levels above the leaves, 1 to 8.
    Inner { node: Arc<Inner>, height: u32 },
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
    const fn height(&self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::Leaf(_) => Some(0),
            Self::Inner { height, .. } => Some(*height),
        }
    }

    /// A root of `height` holding nothing, and its bytes.
    fn empty_of_height(height: u32) -> (Self, usize) {
        if height == 0 {
            (Self::Leaf(Arc::new(Leaf::empty())), Leaf::BYTES)
        } else {
            let node = Arc::new(Inner::empty(height));
            (Self::Inner { node, height }, Inner::BYTES)
        }
    }

    /// This root as the first child of a new root one level up, and the new
    /// root's bytes.
    fn above(self) -> (Self, usize) {
        let (children, height) = match self {
            Self::Leaf(leaf) => {
                let mut leaves: Leaves = from_fn(|_| None);
                leaves[0] = Some(leaf);
                (Children::Leaves(leaves), 1)
            }
            Self::Inner { node, height } => {
                let mut children: [Option<Arc<Inner>>; INNER_SLOTS] = from_fn(|_| None);
                children[0] = Some(node);
                (Children::Inners(children), height + 1)
            }
            Self::Empty => unreachable!("nothing above an empty root"),
        };
        let node = Arc::new(Inner { children, live: 1 });
        (Self::Inner { node, height }, Inner::BYTES)
    }

    /// The leaf of `id`, if this root spans `id` and holds the leaf.
    #[inline]
    fn leaf(
        &self,
        id: u64,
    ) -> Option<&Leaf> {
        match self {
            Self::Empty => None,
            Self::Leaf(leaf) => spans(0, id).then_some(&**leaf),
            Self::Inner { node, height } => {
                if spans(*height, id) {
                    node.leaf(id, *height)
                } else {
                    None
                }
            }
        }
    }

    /// Whether this root holds exactly one vector, `id`'s.
    fn holds_only(
        &self,
        id: u64,
    ) -> bool {
        match self {
            Self::Empty => false,
            Self::Leaf(leaf) => leaf.holds_only(id),
            Self::Inner { node, height } => node.holds_only(id, *height),
        }
    }
}

/// [`VectorStore::prefetch`] under `root`, in batches, in four stages per
/// batch so that each stage's loads overlap across the batch:
/// 1. walk to each id's directory, through nodes expected in cache, and
///    prefetch the slot that points at its leaf;
/// 2. read the leaf pointer, and prefetch the leaf's slot;
/// 3. read the vector pointer, and prefetch the vector's header line;
/// 4. read the length from the header, and prefetch every line of the floats
///    into the second level (see [`CacheLevel::L2`]).
///
/// The first three stages load into the first level.
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
fn prefetch_in_stages(
    root: &Root,
    ids: &[u64],
) {
    for batch in ids.chunks(PREFETCH_BATCH) {
        let mut leaves: [Option<&Leaf>; PREFETCH_BATCH] = [None; PREFETCH_BATCH];
        match root {
            Root::Empty => return,
            // One leaf: no directory to walk.
            Root::Leaf(_) => {
                for (leaf, &id) in leaves.iter_mut().zip(batch) {
                    *leaf = root.leaf(id);
                }
            }
            Root::Inner { node, height } => {
                let mut directories: [Option<&Leaves>; PREFETCH_BATCH] = [None; PREFETCH_BATCH];
                for (directory, &id) in directories.iter_mut().zip(batch) {
                    *directory = if spans(*height, id) {
                        node.directory(id, *height)
                    } else {
                        None
                    };
                    if let Some(directory) = directory {
                        prefetch_line((&raw const directory[index(id, 1)]).cast(), CacheLevel::L1);
                    }
                }
                for ((leaf, directory), &id) in leaves.iter_mut().zip(directories).zip(batch) {
                    *leaf = directory.and_then(|directory| directory[index(id, 1)].as_deref());
                }
            }
        }
        for (leaf, &id) in leaves.iter().zip(batch) {
            if let Some(leaf) = leaf {
                prefetch_line(
                    (&raw const leaf.vectors[leaf_slot(id)]).cast(),
                    CacheLevel::L1,
                );
            }
        }
        let mut vectors: [Option<&SharedVector>; PREFETCH_BATCH] = [None; PREFETCH_BATCH];
        for ((vector, leaf), &id) in vectors.iter_mut().zip(leaves).zip(batch) {
            *vector = leaf.and_then(|leaf| leaf.vectors[leaf_slot(id)].as_ref());
            if let Some(vector) = vector {
                prefetch_line(vector.header.as_ptr().cast(), CacheLevel::L1);
            }
        }
        for vector in vectors.iter().flatten() {
            prefetch_lines(
                vector.as_ptr().cast(),
                vector.len() * size_of::<f32>(),
                CacheLevel::L2,
            );
        }
    }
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
    /// The part of `bytes` that is its vectors' allocations.
    vector_bytes: usize,
}

impl VectorStore {
    fn new() -> Self {
        Self::default()
    }

    /// The number of vectors this version holds.
    #[cfg_attr(not(test), expect(dead_code, reason = "only tests call it yet"))]
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `id`'s vector at this version.
    #[must_use]
    pub fn get(
        &self,
        id: u64,
    ) -> Option<&SharedVector> {
        self.root.leaf(id)?.vectors[leaf_slot(id)].as_ref()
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
        let leaf = match &mut self.root {
            Root::Empty => unreachable!("grown above"),
            Root::Leaf(leaf) => Arc::make_mut(leaf),
            Root::Inner { node, height } => Arc::make_mut(node).leaf_mut(id, *height, bytes),
        };
        let replaced = leaf.put(leaf_slot(id), vector);
        self.bytes += added;
        self.vector_bytes += added;
        match &replaced {
            Some(old) => {
                self.bytes -= old.allocation_bytes();
                self.vector_bytes -= old.allocation_bytes();
            }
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
        let removed = if self.root.holds_only(id) {
            let removed = self.get(id).cloned()?;
            let chain = chain_bytes(self.root.height()?);
            self.root = Root::Empty;
            self.bytes -= chain + removed.allocation_bytes();
            Some(removed)
        } else {
            let bytes = &mut self.bytes;
            match &mut self.root {
                Root::Empty => None,
                Root::Leaf(leaf) => Arc::make_mut(leaf).remove(id, bytes),
                Root::Inner { node, height } => Arc::make_mut(node).remove(id, *height, bytes),
            }
        };
        if let Some(removed) = &removed {
            self.len -= 1;
            self.vector_bytes -= removed.allocation_bytes();
        }
        removed
    }

    /// Starts loading each id's path and then its vector, so that a
    /// [`Self::fetch`] of the same ids soon after finds them in cache: the
    /// directory's slot, the leaf's and the vector's header into the first
    /// level, then every line of the floats into the second. Changes nothing.
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    pub fn prefetch(
        &self,
        ids: &[u64],
    ) {
        prefetch_in_stages(&self.root, ids);
    }

    /// Replaces `out`'s contents with each id's vector at this version, in
    /// order: `None` where there is none. Each slice borrows the version's own
    /// allocation, never a copy (Constraint 1).
    #[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
    pub fn fetch<'version>(
        &'version self,
        ids: &[u64],
        out: &mut Vec<Option<&'version [f32]>>,
    ) {
        out.clear();
        out.extend(ids.iter().map(|&id| {
            self.root
                .leaf(id)
                .and_then(|leaf| leaf.vectors[leaf_slot(id)].as_deref())
        }));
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

    /// The part of [`Self::memory_usage`] that is this version's vectors'
    /// allocations rather than its nodes.
    #[must_use]
    pub const fn vector_bytes(&self) -> usize {
        self.vector_bytes
    }
}

/// Every vector attribute of one entity kind: one [`VectorStore`] per
/// attribute id. A clone is a new version, sharing every store.
#[derive(Clone, Default)]
pub struct VectorStores {
    /// By ascending attribute id, each store holding at least one vector.
    /// `None` while no vector is held: a kind with no vector allocates
    /// nothing.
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

    /// Whether this version holds no vector, in any attribute.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.stores.is_none()
    }

    /// Removes `id`'s vector from `attribute`'s store, and the store once it
    /// holds none, and the table with its last store. Returns the vector, if
    /// there was one; when there was none, nothing is copied.
    pub fn remove(
        &mut self,
        attribute: u16,
        id: u64,
    ) -> Option<SharedVector> {
        let stores = self.stores.as_mut()?;
        let index = stores
            .binary_search_by_key(&attribute, |(id, _)| *id)
            .ok()?;
        stores[index].1.get(id)?;
        let stores = Arc::make_mut(stores);
        let removed = stores[index].1.remove(id);
        if stores[index].1.is_empty() {
            stores.remove(index);
            if stores.is_empty() {
                self.stores = None;
            }
        }
        removed
    }

    /// The part of [`Self::memory_usage`] that is this version's vectors'
    /// allocations, each counted once per id that holds it.
    #[must_use]
    pub fn vector_bytes(&self) -> usize {
        self.stores.as_deref().map_or(0, |stores| {
            stores
                .iter()
                .map(|(_, store)| store.vector_bytes())
                .sum::<usize>()
        })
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
/// bytes live and of the allocations made, off unless a test turns it on for
/// its own thread with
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
        /// This thread's allocations while counting, freed or not.
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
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
                if matches!(LIVE_BYTES.try_with(|live| live.get().is_some()), Ok(true)) {
                    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
                }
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

    /// Starts counting this thread's live bytes and allocations from zero.
    #[must_use]
    pub fn start() -> Count {
        LIVE_BYTES.with(|live| live.set(Some(0)));
        ALLOCATIONS.with(|count| count.set(0));
        Count(PhantomData)
    }

    impl Count {
        /// Bytes this thread allocated since [`start`] and has not freed.
        #[must_use]
        pub fn live_bytes(&self) -> isize {
            LIVE_BYTES.with(Cell::get).unwrap_or_default()
        }

        /// Allocations this thread made since [`start`], freed or not: an
        /// allocation freed before the check shows here, not in
        /// [`Count::live_bytes`].
        #[must_use]
        pub fn allocations(&self) -> usize {
            ALLOCATIONS.with(Cell::get)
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
    use std::cell::RefCell;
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
        /// empty, and the store's length, bytes and vector bytes; returns the
        /// vectors by id.
        fn walked(&self) -> BTreeMap<u64, SharedVector> {
            let (mut bytes, mut vector_bytes) = (0, 0);
            let mut vectors = BTreeMap::new();
            let mut visit = |node_bytes: usize, vector: Option<(u64, &SharedVector)>| {
                bytes += node_bytes;
                if let Some((id, vector)) = vector {
                    bytes += vector.allocation_bytes();
                    vector_bytes += vector.allocation_bytes();
                    vectors.insert(id, vector.clone());
                }
            };
            match &self.root {
                Root::Empty => {}
                Root::Leaf(leaf) => leaf.walk(0, &mut visit),
                Root::Inner { node, height } => node.walk(*height, 0, &mut visit),
            }
            assert_eq!(self.len, vectors.len() as u64, "len against the walk");
            assert_eq!(self.bytes, bytes, "bytes against the walk");
            assert_eq!(
                self.vector_bytes, vector_bytes,
                "vector bytes against the walk"
            );
            assert_eq!(
                self.len == 0,
                matches!(self.root, Root::Empty),
                "an empty store has no root"
            );
            vectors
        }

        /// The root node's address, to tell a shared root from a copied one.
        fn root_address(&self) -> *const () {
            match &self.root {
                Root::Empty => null(),
                Root::Leaf(leaf) => Arc::as_ptr(leaf).cast(),
                Root::Inner { node, .. } => Arc::as_ptr(node).cast(),
            }
        }
    }

    #[test]
    fn a_vector_built_in_place_allocates_once_and_an_error_frees_it() {
        let floats = [1.5, -2.5, f32::NAN, -0.0];
        let count = counting_allocator::start();
        let built = SharedVector::try_from_fn(floats.len(), |i| Ok::<_, ()>(floats[i])).unwrap();
        assert_eq!(count.allocations(), 1, "no buffer besides the vector's own");
        assert_eq!(
            built.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            floats.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
        drop(built);

        let failed =
            SharedVector::try_from_fn(
                floats.len(),
                |i| if i == 2 { Err(i) } else { Ok(floats[i]) },
            );
        assert_eq!(failed.err(), Some(2));
        assert_eq!(count.live_bytes(), 0, "an error frees the allocation");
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
            store.prefetch(&asked);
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
            Root::Empty => None,
            Root::Leaf(leaf) => Some(leaf),
            Root::Inner { node, height } => spans(*height, id)
                .then(|| node.directory(id, *height))
                .flatten()
                .and_then(|leaves| leaves[index(id, 1)].as_ref()),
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

    /// Everything a version shows at `ids`: each vector's address, bits and
    /// holder count, then the version's length, bytes, root, and the root's
    /// holder count.
    type Shown = (
        Vec<Option<(usize, Vec<u32>, usize)>>,
        u64,
        usize,
        *const (),
        usize,
    );

    fn shown(
        store: &VectorStore,
        ids: &[u64],
    ) -> Shown {
        let vectors = fetched(store, ids)
            .into_iter()
            .zip(ids)
            .map(|(got, &id)| {
                got.map(|(address, bits)| (address, bits, store.get(id).unwrap().holders()))
            })
            .collect();
        (
            vectors,
            store.len(),
            store.memory_usage(),
            store.root_address(),
            match &store.root {
                Root::Empty => 0,
                Root::Leaf(leaf) => Arc::strong_count(leaf),
                Root::Inner { node, .. } => Arc::strong_count(node),
            },
        )
    }

    /// Builds versions of every root height, some sharing paths and parted by
    /// writes and deletes, and records what each shows. Then runs `prefetch` on every
    /// version, over every id at once and over batches of each size around
    /// [`PREFETCH_BATCH`], and compares. The first difference is the error.
    fn prefetch_changes_nothing(
        mut prefetch: impl FnMut(&VectorStore, &[u64])
    ) -> Result<(), String> {
        // Lengths from no float to 769, so a vector's floats end inside a line
        // as well as on one.
        let length = |id: u64| [0, 1, 16, 128, 769][(id % 5) as usize];
        let build = |ids: &mut dyn Iterator<Item = u64>| {
            let mut store = VectorStore::new();
            for id in ids {
                store.set(id, vector(id, length(id)));
            }
            store
        };
        let base = build(
            &mut (0..2_000)
                .chain((1..100).map(|k| k * 997))
                .chain((1..20).map(|k| k << 22)),
        );
        let mut newer = base.clone();
        for id in [5, 500, 2_100, 997 * 3, 1 << 40, u64::MAX] {
            newer.set(id, vector(id ^ 1, 128));
        }
        let mut newest = newer.clone();
        for id in (32..64).chain([0, 997 * 4, 2 << 22, 1 << 40]) {
            newest.remove(id);
        }
        // Versions sharing paths, parted by writes and deletes, then one store
        // of each root height.
        let mut versions = vec![VectorStore::new(), base, newer, newest];
        for &top in &edge_ids() {
            versions.push(build(&mut [top / 3, top / 2, top].into_iter()));
        }
        let heights: BTreeSet<Option<u32>> = versions.iter().map(|v| v.root.height()).collect();
        assert_eq!(heights.len(), 10, "empty and every height: {heights:?}");
        // Every id any version holds, ids absent from present leaves, ids past
        // a short root's span, and repeats.
        let held: BTreeSet<u64> = versions
            .iter()
            .flat_map(|v| v.walked().into_keys())
            .collect();
        let asked: Vec<u64> = held
            .iter()
            .rev()
            .copied()
            .chain([2_001, 2_031, 1 << 21, 1 << 50, u64::MAX - 1, 7, 7, 0])
            .collect();
        let before: Vec<Shown> = versions.iter().map(|v| shown(v, &asked)).collect();

        let count = counting_allocator::start();
        for version in &versions {
            for len in [0, 1, PREFETCH_BATCH - 1, PREFETCH_BATCH, PREFETCH_BATCH + 1] {
                prefetch(version, &asked[..len]);
            }
            prefetch(version, &asked);
        }
        let allocated = count.live_bytes();
        drop(count);

        for (index, (version, was)) in versions.iter().zip(&before).enumerate() {
            let now = shown(version, &asked);
            if let Some(((id, was), now)) = asked
                .iter()
                .zip(&was.0)
                .zip(&now.0)
                .find(|((_, was), now)| was != now)
            {
                return Err(format!(
                    "version {index}: id {id} changed: {was:?} -> {now:?}"
                ));
            }
            if (was.1, was.2, was.3, was.4) != (now.1, now.2, now.3, now.4) {
                return Err(format!(
                    "version {index}: its length, bytes, root or root's holders changed"
                ));
            }
            version.walked();
        }
        if allocated != 0 {
            return Err(format!("the prefetch kept {allocated} bytes"));
        }
        // Not vacuous: each version but the empty one holds some asked id, and
        // the versions differ.
        assert!(
            before
                .iter()
                .skip(1)
                .all(|shown| shown.0.iter().any(Option::is_some))
        );
        assert!(before.windows(2).all(|pair| pair[0].0 != pair[1].0));
        Ok(())
    }

    /// After `prefetch`, every version fetches exactly what it fetched before,
    /// the same allocations and bits, and holds the same counts, length, bytes
    /// and root; the prefetch keeps no memory.
    #[test]
    fn a_prefetch_changes_nothing_any_version_shows() {
        prefetch_changes_nothing(VectorStore::prefetch).unwrap();
    }

    /// The control: the same check, with a prefetch that takes one more count
    /// on a vector it loads, must fail.
    #[test]
    fn the_prefetch_check_fails_on_a_prefetch_that_takes_a_count() {
        let mut taken = Vec::new();
        let error = prefetch_changes_nothing(|store, ids| {
            store.prefetch(ids);
            taken.extend(ids.iter().find_map(|&id| store.get(id)).cloned());
        })
        .expect_err("the control must fail");
        assert!(error.contains("changed"), "{error}");
        assert!(!taken.is_empty(), "the control took counts");
    }

    thread_local! {
        /// The lines `prefetch_line` was asked for on this thread, while
        /// [`prefetched`] records them.
        static PREFETCHED: RefCell<Option<Vec<(usize, CacheLevel)>>> = const { RefCell::new(None) };
    }

    /// Called by every [`prefetch_line`] in a test build.
    pub(super) fn note_prefetch(
        address: *const u8,
        level: CacheLevel,
    ) {
        PREFETCHED.with_borrow_mut(|lines| {
            if let Some(lines) = lines {
                lines.push((address.addr(), level));
            }
        });
    }

    /// The lines `run` asked to prefetch, in order.
    fn prefetched(run: impl FnOnce()) -> Vec<(usize, CacheLevel)> {
        PREFETCHED.set(Some(Vec::new()));
        run();
        PREFETCHED.take().expect("recording")
    }

    /// `prefetch_lines` asks for every line its range touches, once each and
    /// at the level given, starting from the line that holds the first byte:
    /// a range that starts inside a line still reaches its last line, and an
    /// empty range asks for nothing, wherever it starts.
    #[test]
    fn prefetch_lines_asks_for_every_line_its_range_touches() {
        #[repr(align(64))]
        struct Lines([u8; 10 * CACHE_LINE]);
        let buffer = Lines([0; 10 * CACHE_LINE]);
        let base = buffer.0.as_ptr();
        // (offset of the first byte, bytes, lines touched)
        let ranges = [
            (0, 0, 0..0),
            (16, 0, 0..0),
            (0, 1, 0..1),
            (0, 64, 0..1),
            (0, 65, 0..2),
            (63, 1, 0..1),
            (63, 2, 0..2),
            (16, 64, 0..2),
            (64, 64, 1..2),
            (16, 512, 0..9),
            (0, 512, 0..8),
        ];
        for level in [CacheLevel::L1, CacheLevel::L2] {
            for (offset, bytes, touched) in ranges.clone() {
                let expected: Vec<_> = touched
                    .map(|line| (base.addr() + line * CACHE_LINE, level))
                    .collect();
                assert_eq!(
                    prefetched(|| prefetch_lines(base.wrapping_add(offset), bytes, level)),
                    expected,
                    "{bytes} bytes from offset {offset}"
                );
            }
        }
    }

    /// The prefetch asks for the lines a fetch reads, one stage at a time
    /// across the batch: each id's directory slot, then each leaf slot, then
    /// each vector's header, into the first level; then every line of each
    /// vector's floats into the second. An absent id stops where its path
    /// does (a fetch still reads an empty slot of a present leaf), and an id
    /// past the root's span asks for nothing.
    #[test]
    fn a_prefetch_loads_the_lines_a_fetch_reads() {
        use CacheLevel::{L1, L2};

        fn lines(
            store: &VectorStore,
            ids: &[u64],
            directory_slot: impl Fn(u64) -> Option<usize>,
        ) -> Vec<(usize, CacheLevel)> {
            let held = || ids.iter().filter_map(|&id| store.get(id).map(|v| (id, v)));
            let slots = ids.iter().filter_map(|&id| directory_slot(id));
            let leaf_slots = ids.iter().filter_map(|&id| {
                store
                    .root
                    .leaf(id)
                    .map(|leaf| (&raw const leaf.vectors[leaf_slot(id)]).addr())
            });
            let headers = held().map(|(_, v)| v.header.as_ptr().addr());
            let floats = held().flat_map(|(_, v)| {
                let start = v.as_ptr().addr();
                (start - start % CACHE_LINE..start + v.len() * size_of::<f32>()).step_by(CACHE_LINE)
            });
            slots
                .chain(leaf_slots)
                .chain(headers)
                .map(|line| (line, L1))
                .chain(floats.map(|line| (line, L2)))
                .collect()
        }

        // One leaf: no directory stage; 5 is in the leaf but holds nothing,
        // and 40 is past its span.
        let mut leaf = VectorStore::new();
        for id in [1, 2] {
            leaf.set(id, vector(id, 100));
        }
        let asked = [2, 40, 1, 5];
        let expected = lines(&leaf, &asked, |_| None);
        assert_eq!(prefetched(|| leaf.prefetch(&asked)), expected);
        // 100 floats from a line's start are 7 lines.
        assert_eq!(
            expected.iter().filter(|(_, level)| *level == L2).count(),
            14
        );

        // A directory over leaves: 77 is under it but in no leaf, and 1 << 40
        // is past its span.
        let mut store = VectorStore::new();
        for id in [3, 40, 5_000] {
            store.set(id, vector(id, 100));
        }
        let Root::Inner { node, height: 1 } = &store.root else {
            panic!("a directory root")
        };
        let asked = [5_000, 77, 3, 1 << 40];
        let expected = lines(&store, &asked, |id| {
            let directory = node.directory(id, 1).filter(|_| spans(1, id))?;
            Some((&raw const directory[index(id, 1)]).addr())
        });
        assert_eq!(expected.len(), 3 + 2 + 2 + 14);
        assert_eq!(prefetched(|| store.prefetch(&asked)), expected);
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
                store.prefetch(&ids);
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
        let bytes = shared.allocation_bytes();
        twice.set(0, shared.clone());
        twice.set(1, shared);
        assert_eq!(twice.memory_usage(), Leaf::BYTES + 2 * bytes, "per id");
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

        // A removal drops a store once it is empty, and the table with its
        // last store; the older version keeps its own.
        assert!(newer.remove(2, 3).is_none(), "no vector at that id");
        assert!(newer.remove(2, 2).is_some());
        assert!(newer.attribute(2).is_none(), "an emptied store is dropped");
        for (attribute, id) in [(1, 1), (5, 5), (5, 6), (9, 9)] {
            assert!(!newer.is_empty());
            assert!(newer.remove(attribute, id).is_some());
        }
        assert!(newer.is_empty());
        assert_eq!(newer.memory_usage(), 0, "no vector, no table");
        assert_eq!(older.attribute(5).unwrap().len(), 1);
        assert!(!older.is_empty());
    }

    /// jemalloc's size class of an `n`-byte request: 8, then multiples of 16 to
    /// 128, then four classes per doubling.
    const fn jemalloc_class(n: usize) -> usize {
        if n <= 8 {
            return 8;
        }
        if n <= 128 {
            return n.div_ceil(16) * 16;
        }
        let spacing = 1usize << ((n - 1).ilog2() + 1 - 3);
        n.div_ceil(spacing) * spacing
    }

    /// Target 4, reported: the store's own bytes per vector, its nodes only,
    /// at dense ids and at one vector per 100 ids, requested and in jemalloc's
    /// classes. The vectors' own allocations are what they are without the
    /// store: 64 bytes of header plus the floats.
    #[test]
    fn the_stores_own_cost_per_vector() {
        fn structure(ids: impl Iterator<Item = u64>) -> (u64, f64, f64) {
            let shared = vector(0, 1);
            let mut store = VectorStore::default();
            for id in ids {
                store.set(id, shared.clone());
            }
            let (mut leaves, mut inner, mut class) = (0, 0, 0);
            let mut visit = |bytes, vector: Option<(u64, &SharedVector)>| {
                if vector.is_none() {
                    if bytes == Leaf::BYTES {
                        leaves += 1;
                    } else {
                        inner += 1;
                    }
                    class += jemalloc_class(bytes);
                }
            };
            match &store.root {
                Root::Empty => {}
                Root::Leaf(leaf) => leaf.walk(0, &mut visit),
                Root::Inner { node, height } => node.walk(*height, 0, &mut visit),
            }
            let nodes = store.memory_usage() - store.len() as usize * shared.allocation_bytes();
            assert_eq!(nodes, leaves * Leaf::BYTES + inner * Inner::BYTES);
            let per_vector = |bytes: usize| bytes as f64 / store.len() as f64;
            (store.len(), per_vector(nodes), per_vector(class))
        }
        let (dense, dense_requested, dense_class) = structure(0..1_000_000);
        let (sparse, sparse_requested, sparse_class) = structure((0..100_000).map(|k| k * 100));
        println!(
            "vector store, its own bytes per vector (requested / jemalloc class): \
             dense {dense} vectors {dense_requested:.1} / {dense_class:.1}; \
             1 per 100 ids, {sparse} vectors {sparse_requested:.1} / {sparse_class:.1}; \
             leaf {} B, inner node {} B",
            Leaf::BYTES,
            Inner::BYTES,
        );
        assert!(dense_requested < 10.0, "dense: {dense_requested}");
        assert!(sparse_requested < 320.0, "1 per 100: {sparse_requested}");
    }
}
