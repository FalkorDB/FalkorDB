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
//! the next 8 a leaf in a directory of 256, the 8 above those a directory in
//! an upper node of 256, and the bits from 21 up a slot in the root, an array
//! of upper nodes.
//!
//! ```text
//!  id  │ 63 … 21 │ 20 … 13 │ 12 … 5 │ 4 … 0
//!      │  root   │  upper  │  dir   │ leaf slot
//!
//!  root: [Option<upper>] ─► upper (256) ─► directory (256) ─► leaf
//!                                                             └ vectors: [Option<SharedVector>; 32]
//! ```
//!
//! Every id has the same three nodes below the root, and each level's type
//! says what its children are, so a read does the same work whatever the
//! store's size. The root grows one slot, 8 bytes, per 2^21 ids, up to the
//! largest id set, and does not shrink when that id is removed; an empty store
//! frees it. Like the attribute store's root, it is sized by the largest id:
//! graph ids stay below the most entities the graph has held at once, so ids
//! up to 100M take 48 slots (#4030, Signatures §5).
//!
//! ## Copy-on-write
//!
//! A version is a clone of the store: one count on the root array. A write
//! copies the array if another version still holds it, then walks the id's
//! path with [`Arc::make_mut`], which copies each node that another version
//! still holds and takes the rest in place. So a write copies at most the
//! array and one node per level, and no other version ever sees it. Copying a
//! leaf takes one more count on each of its vectors; it copies no floats.
//!
//! A delete clears the slot in this version's copy of the path. A node it
//! leaves empty is dropped from this version rather than copied first. A
//! version from the delete on holds no count of the vector; older versions keep
//! theirs until they are released.
//!
//! ## Memory
//!
//! Every allocation goes through the global allocator, which in the module is
//! Redis's (Constraint 20). Each version keeps the bytes it reaches: its root
//! array, its nodes, with their `Arc` counts, and its vectors' allocations, all
//! as requested from the allocator. The store keeps the count below the array
//! beside it, and [`VectorStore::memory_usage`] adds the array's, so it costs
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
use std::mem::size_of;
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

/// The inner level above the leaves.
type Directory = Inner<Leaf>;

/// The inner level above the directories: one per root slot.
type Upper = Inner<Directory>;

/// One level of the tree: a leaf, a directory or an upper node. Each level's
/// type says what its children are, so a walk never asks.
trait Node: Clone {
    /// Id bits this node resolves, counting from bit 0: it spans
    /// `2^SPAN_BITS` consecutive ids.
    const SPAN_BITS: u32;

    /// Bytes this node requests from the allocator, its `Arc` counts included.
    const BYTES: usize = ARC_COUNTS_BYTES + size_of::<Self>();

    /// Bytes of a chain of this node and one node per level below it.
    const CHAIN_BYTES: usize;

    fn empty() -> Self;

    /// The leaf of `id` under this node, if there is one.
    fn leaf(
        &self,
        id: u64,
    ) -> Option<&Leaf>;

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

    /// Removes `id`'s vector, which this node holds along with others. A
    /// child left holding nothing is dropped from this version, not copied,
    /// and the bytes no longer reached are taken from `bytes`.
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
    /// The child slot of `id`: the 8 id bits above those its children
    /// resolve.
    #[inline]
    const fn index(id: u64) -> usize {
        ((id >> Child::SPAN_BITS) & (INNER_SLOTS as u64 - 1)) as usize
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

    fn leaf_mut(
        &mut self,
        id: u64,
        bytes: &mut usize,
    ) -> &mut Leaf {
        let child = self.children[Self::index(id)].get_or_insert_with(|| {
            self.live += 1;
            *bytes += Child::BYTES;
            Arc::new(Child::empty())
        });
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
        let slot = &mut self.children[Self::index(id)];
        if slot.as_deref()?.holds_only(id) {
            // Dropped from this version without a copy: another version may
            // still hold it, and then keeps it whole.
            let child = slot.take()?;
            self.live -= 1;
            let removed = child.leaf(id)?.vectors[leaf_slot(id)].clone()?;
            *bytes -= Child::CHAIN_BYTES + removed.allocation_bytes();
            return Some(removed);
        }
        Arc::make_mut(slot.as_mut()?).remove(id, bytes)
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
        for (slot, child) in self.children.iter().enumerate() {
            if let Some(child) = child {
                child.walk(first_id + ((slot as u64) << Child::SPAN_BITS), visit);
            }
        }
    }
}

/// The root: one upper node per `2^21` ids, up to the largest id set.
type Root = Vec<Option<Arc<Upper>>>;

/// The root slot of `id`: its bits from 21 up.
#[inline]
const fn root_slot(id: u64) -> usize {
    (id >> Upper::SPAN_BITS) as usize
}

/// [`VectorStore::prefetch`] of `store`, in batches, in four stages per batch
/// so that each stage's loads overlap across the batch:
/// 1. walk to each id's directory, through the root array and the upper node,
///    expected in cache, and prefetch the slot that points at its leaf;
/// 2. read the leaf pointer, and prefetch the leaf's slot;
/// 3. read the vector pointer, and prefetch the vector's header line;
/// 4. read the length from the header, and prefetch every line of the floats
///    into the second level (see [`CacheLevel::L2`]).
///
/// The first three stages load into the first level.
#[cfg_attr(not(test), expect(dead_code, reason = "no caller until #4314"))]
fn prefetch_in_stages(
    store: &VectorStore,
    ids: &[u64],
) {
    for batch in ids.chunks(PREFETCH_BATCH) {
        let mut directories: [Option<&Directory>; PREFETCH_BATCH] = [None; PREFETCH_BATCH];
        for (directory, &id) in directories.iter_mut().zip(batch) {
            *directory = store
                .upper(id)
                .and_then(|upper| upper.children[Upper::index(id)].as_deref());
            if let Some(directory) = directory {
                prefetch_line(
                    (&raw const directory.children[Directory::index(id)]).cast(),
                    CacheLevel::L1,
                );
            }
        }
        let mut leaves: [Option<&Leaf>; PREFETCH_BATCH] = [None; PREFETCH_BATCH];
        for ((leaf, directory), &id) in leaves.iter_mut().zip(directories).zip(batch) {
            *leaf =
                directory.and_then(|directory| directory.children[Directory::index(id)].as_deref());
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

/// One vector attribute of one entity kind, keyed by entity id: a root array
/// over upper nodes, directories and leaves of 32 vectors, copied on write
/// per path (see the module docs).
///
/// A clone is a new version: it shares the root array and every node, and a
/// write to either copies only the array and the nodes on its path that the
/// other still holds.
#[derive(Clone, Default)]
pub struct VectorStore {
    /// `None` while the store holds nothing.
    root: Option<Arc<Root>>,
    /// Vectors this version holds.
    len: u64,
    /// Bytes this version reaches below the root array: its nodes, `Arc`
    /// counts included, and its vectors' allocations, as requested from the
    /// allocator.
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

    /// The upper node of `id`, if this version has one.
    #[inline]
    fn upper(
        &self,
        id: u64,
    ) -> Option<&Upper> {
        self.root.as_deref()?.get(root_slot(id))?.as_deref()
    }

    /// `id`'s vector at this version.
    #[must_use]
    pub fn get(
        &self,
        id: u64,
    ) -> Option<&SharedVector> {
        self.upper(id)?.leaf(id)?.vectors[leaf_slot(id)].as_ref()
    }

    /// Sets `id`'s vector in this version, taking the holder `vector`.
    /// Returns the vector it replaces. Other versions are unchanged.
    pub fn set(
        &mut self,
        id: u64,
        vector: SharedVector,
    ) -> Option<SharedVector> {
        let added = vector.allocation_bytes();
        let slot = root_slot(id);
        let bytes = &mut self.bytes;
        // Copies the root array if another version holds it.
        let root = Arc::make_mut(self.root.get_or_insert_with(Arc::default));
        if root.len() <= slot {
            root.reserve_exact(slot + 1 - root.len());
            root.resize(slot + 1, None);
        }
        let upper = root[slot].get_or_insert_with(|| {
            *bytes += Upper::BYTES;
            Arc::new(Upper::empty())
        });
        let leaf = Arc::make_mut(upper).leaf_mut(id, bytes);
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
        // Nothing to remove: copy neither the array nor a path.
        self.get(id)?;
        let bytes = &mut self.bytes;
        let root = Arc::make_mut(self.root.as_mut()?);
        let slot = &mut root[root_slot(id)];
        let removed = if slot.as_deref()?.holds_only(id) {
            // Dropped from this version without a copy, as `Node::remove`
            // drops an emptied child.
            let upper = slot.take()?;
            let removed = upper.leaf(id)?.vectors[leaf_slot(id)].clone()?;
            *bytes -= Upper::CHAIN_BYTES + removed.allocation_bytes();
            removed
        } else {
            Arc::make_mut(slot.as_mut()?).remove(id, bytes)?
        };
        self.len -= 1;
        self.vector_bytes -= removed.allocation_bytes();
        if self.len == 0 {
            // Every slot is empty: the array goes too.
            self.root = None;
        }
        Some(removed)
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
        prefetch_in_stages(self, ids);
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
        out.extend(
            ids.iter()
                .map(|&id| self.get(id).map(SharedVector::as_slice)),
        );
    }

    /// Bytes this version reaches, as requested from the allocator: its root
    /// array, its nodes and its vectors' allocations (Constraint 20). A node
    /// or vector another version shares counts in each, and a vector counts
    /// once per id that holds it. The store's own struct is not included: it
    /// lives inside its owner.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        let root = self.root.as_deref().map_or(0, |root| {
            ARC_COUNTS_BYTES + size_of::<Root>() + root.capacity() * size_of::<Option<Arc<Upper>>>()
        });
        root + self.bytes
    }

    /// The part of [`Self::memory_usage`] that is this version's vectors'
    /// allocations rather than its root array and nodes.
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

    /// Ids at the edges of each level's span and of root slots, up to 2^32.
    fn edge_ids() -> Vec<u64> {
        let mut ids = vec![0, 31, 32, 8_191, 8_192];
        for bits in [21, 22, 29, 32] {
            ids.extend([(1u64 << bits) - 1, 1 << bits]);
        }
        ids
    }

    /// Bytes of a root array of `slots` slots, its `Arc` counts included.
    const fn root_bytes(slots: usize) -> usize {
        ARC_COUNTS_BYTES + size_of::<Root>() + slots * size_of::<Option<Arc<Upper>>>()
    }

    impl VectorStore {
        /// Walks the root array and the tree under each slot, checking each
        /// node's live count, that no node is empty, and the store's length,
        /// bytes (the array's included) and vector bytes; returns the vectors
        /// by id.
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
            for (slot, upper) in self.root.iter().flat_map(|root| root.iter().enumerate()) {
                if let Some(upper) = upper {
                    upper.walk((slot as u64) << Upper::SPAN_BITS, &mut visit);
                }
            }
            if let Some(root) = &self.root {
                bytes += root_bytes(root.capacity());
            }
            assert_eq!(self.len, vectors.len() as u64, "len against the walk");
            assert_eq!(self.memory_usage(), bytes, "bytes against the walk");
            assert_eq!(
                self.vector_bytes, vector_bytes,
                "vector bytes against the walk"
            );
            assert_eq!(
                self.len == 0,
                self.root.is_none(),
                "an empty store has no root"
            );
            vectors
        }

        /// The root array's address, to tell a shared root from a copied one.
        fn root_address(&self) -> *const () {
            self.root
                .as_ref()
                .map_or(null(), |root| Arc::as_ptr(root).cast())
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

    /// Each root slot and node spans exactly its ids: an id past the root
    /// array reads as absent, not as another id's slot, and removing every id
    /// returns every node and the array.
    #[test]
    fn every_id_reads_its_own_vector_and_no_other() {
        let empty = VectorStore::new();
        let mut out = vec![Some(&[1.0f32][..])];
        empty.fetch(&[0, u64::MAX], &mut out);
        assert_eq!(out, [None, None], "an empty store holds nothing");
        for &top in edge_ids().iter().chain(&[1 << 40]) {
            let mut store = VectorStore::new();
            let ids = [0, top / 3, top / 2, top];
            for &id in &ids {
                store.set(id, vector(id, 4));
            }
            assert_eq!(
                store.root.as_ref().map(|root| root.len()),
                Some(root_slot(top) + 1),
                "root slots for {top}"
            );
            let asked = [top, top * 2 + 1, 0, top / 2, u64::MAX, top];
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
        // shared upper node, first, while their parents are still shared; then
        // replaces in shared leaves, a new id in a shared leaf, a new upper node
        // in the shared root array, and a longer root array.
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
            3 << 21,
            1 << 30,
            1 << 32,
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
        let leaf: Option<&Arc<Leaf>> = store
            .upper(id)
            .and_then(|upper| upper.children[Upper::index(id)].as_deref())
            .and_then(|directory| directory.children[Directory::index(id)].as_ref());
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
    /// holder count, then the version's length, bytes, root array, and the
    /// array's holder count.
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
            store.root.as_ref().map_or(0, Arc::strong_count),
        )
    }

    /// Builds versions with root arrays of many lengths, some sharing paths and
    /// parted by writes and deletes, and records what each shows. Then runs
    /// `prefetch` on every version, over every id at once and over batches of
    /// each size around [`PREFETCH_BATCH`], and compares. The first difference
    /// is the error.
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
        for id in [5, 500, 2_100, 997 * 3, 40 << 21, 1 << 33] {
            newer.set(id, vector(id ^ 1, 128));
        }
        let mut newest = newer.clone();
        // Removing 1 << 33 empties the array's last slot; the array keeps it.
        for id in (32..64).chain([0, 997 * 4, 2 << 22, 1 << 33]) {
            newest.remove(id);
        }
        // Versions sharing paths, parted by writes and deletes, then one store
        // up to each edge id.
        let mut versions = vec![VectorStore::new(), base, newer, newest];
        for &top in &edge_ids() {
            versions.push(build(&mut [top / 3, top / 2, top].into_iter()));
        }
        let lengths: BTreeSet<Option<usize>> = versions
            .iter()
            .map(|v| v.root.as_ref().map(|root| root.len()))
            .collect();
        assert_eq!(
            lengths,
            BTreeSet::from([
                None,
                Some(1),
                Some(2),
                Some(3),
                Some(39),
                Some(256),
                Some(257),
                Some(2_048),
                Some(2_049),
                Some(4_097),
            ]),
            "no array, and arrays of many lengths"
        );
        // Every id any version holds, ids absent from present leaves, ids in
        // an empty root slot or past the array, and repeats.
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
    /// does (a fetch still reads an empty slot of a present leaf), and an id in
    /// an empty root slot or past the root array asks for nothing.
    #[test]
    fn a_prefetch_loads_the_lines_a_fetch_reads() {
        use CacheLevel::{L1, L2};

        /// The lines a fetch of `ids` reads from `store`, stage by stage.
        fn lines(
            store: &VectorStore,
            ids: &[u64],
        ) -> Vec<(usize, CacheLevel)> {
            let held = || ids.iter().filter_map(|&id| store.get(id).map(|v| (id, v)));
            let directory_slots = ids.iter().filter_map(|&id| {
                let directory = store.upper(id)?.children[Upper::index(id)].as_deref()?;
                Some((&raw const directory.children[Directory::index(id)]).addr())
            });
            let leaf_slots = ids.iter().filter_map(|&id| {
                let leaf = store.upper(id)?.leaf(id)?;
                Some((&raw const leaf.vectors[leaf_slot(id)]).addr())
            });
            let headers = held().map(|(_, v)| v.header.as_ptr().addr());
            let floats = held().flat_map(|(_, v)| {
                let start = v.as_ptr().addr();
                (start - start % CACHE_LINE..start + v.len() * size_of::<f32>()).step_by(CACHE_LINE)
            });
            directory_slots
                .chain(leaf_slots)
                .chain(headers)
                .map(|line| (line, L1))
                .chain(floats.map(|line| (line, L2)))
                .collect()
        }

        // One upper node: 5 is in a present leaf but holds nothing, and 40 is
        // under the directory but in no leaf.
        let mut small = VectorStore::new();
        for id in [1, 2] {
            small.set(id, vector(id, 100));
        }
        let asked = [2, 40, 1, 5];
        let expected = lines(&small, &asked);
        // 4 directory slots, 3 leaf slots, 2 headers, and 7 lines each for 100
        // floats from a line's start.
        assert_eq!(expected.len(), 4 + 3 + 2 + 14);
        assert_eq!(prefetched(|| small.prefetch(&asked)), expected);

        // Root slots 0, 1 and 3: 77 is under a directory but in no leaf, 9_000
        // under an upper node but in no directory, 2 << 21 in the empty root
        // slot and 1 << 40 past the array.
        let mut store = VectorStore::new();
        for id in [3, 40, 5_000, (1 << 21) + 7, (3 << 21) + 1] {
            store.set(id, vector(id, 100));
        }
        let asked = [5_000, 77, (1 << 21) + 7, 9_000, 3, 2 << 21, 1 << 40];
        let expected = lines(&store, &asked);
        assert_eq!(expected.len(), 4 + 3 + 3 + 21);
        assert_eq!(prefetched(|| store.prefetch(&asked)), expected);
    }

    /// A delete of an absent id copies neither the root array nor a path.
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
            "a real remove copies the array and the path"
        );
    }

    /// Versions against a model: random sets, replaces, deletes, new versions
    /// and released ones. Each version must hold exactly its model's vectors,
    /// the same allocations, with its bytes those of its own root array and
    /// tree.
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
                        _ => rng.below(1 << 32),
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
                let ids: Vec<u64> = model
                    .keys()
                    .copied()
                    .chain([3_001, 1 << 33, u64::MAX])
                    .collect();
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

        // A newer version: its writes copy the root array and paths, which the
        // older one keeps.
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

        // One vector: the root array, an upper node, a directory and a leaf,
        // all counted, as the allocator holds them.
        let mut one = VectorStore::new();
        let alone = vector(7, 16);
        let alone_bytes = alone.allocation_bytes();
        one.set(7, alone);
        assert_eq!(
            count.live_bytes(),
            one.memory_usage() as isize,
            "one vector"
        );
        assert_eq!(
            one.memory_usage() - alone_bytes,
            root_bytes(1) + Upper::CHAIN_BYTES,
            "a one-vector store's nodes"
        );
        assert_eq!(
            one.memory_usage() - alone_bytes,
            4_472,
            "on a 64-bit target"
        );
        drop(one);
        assert_eq!(count.live_bytes(), 0);

        // One allocation under two ids counts once per id.
        let mut twice = VectorStore::new();
        let shared = vector(1, 16);
        let bytes = shared.allocation_bytes();
        twice.set(0, shared.clone());
        twice.set(1, shared);
        assert_eq!(
            twice.memory_usage(),
            root_bytes(1) + Upper::CHAIN_BYTES + 2 * bytes,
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

    /// Target 4, reported: the store's own bytes per vector, its root array
    /// and nodes only, at dense ids and at one vector per 100 ids, requested
    /// and in jemalloc's classes. The vectors' own allocations are what they
    /// are without the store: 64 bytes of header plus the floats.
    #[test]
    fn the_stores_own_cost_per_vector() {
        fn structure(ids: impl Iterator<Item = u64>) -> (u64, f64, f64) {
            let shared = vector(0, 1);
            let mut store = VectorStore::new();
            for id in ids {
                store.set(id, shared.clone());
            }
            let root = store.root.as_deref().expect("a root array");
            // The array is two allocations: the `Arc` holding the `Vec`, and
            // the `Vec`'s slots.
            let slot_bytes = root.capacity() * size_of::<Option<Arc<Upper>>>();
            let (mut leaves, mut inner) = (0, 0);
            let mut class =
                jemalloc_class(ARC_COUNTS_BYTES + size_of::<Root>()) + jemalloc_class(slot_bytes);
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
            for (slot, upper) in root.iter().enumerate() {
                if let Some(upper) = upper {
                    upper.walk((slot as u64) << Upper::SPAN_BITS, &mut visit);
                }
            }
            let own = store.memory_usage() - store.len() as usize * shared.allocation_bytes();
            assert_eq!(
                own,
                root_bytes(root.capacity()) + leaves * Leaf::BYTES + inner * Directory::BYTES
            );
            let per_vector = |bytes: usize| bytes as f64 / store.len() as f64;
            (store.len(), per_vector(own), per_vector(class))
        }
        assert_eq!(Upper::BYTES, Directory::BYTES, "one inner node size");
        let (dense, dense_requested, dense_class) = structure(0..1_000_000);
        let (sparse, sparse_requested, sparse_class) = structure((0..100_000).map(|k| k * 100));
        println!(
            "vector store, its own bytes per vector (requested / jemalloc class): \
             dense {dense} vectors {dense_requested:.1} / {dense_class:.1}; \
             1 per 100 ids, {sparse} vectors {sparse_requested:.1} / {sparse_class:.1}; \
             leaf {} B, inner node {} B",
            Leaf::BYTES,
            Directory::BYTES,
        );
        assert!(dense_requested < 10.0, "dense: {dense_requested}");
        assert!(sparse_requested < 320.0, "1 per 100: {sparse_requested}");
    }
}
