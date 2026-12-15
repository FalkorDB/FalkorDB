//! Attribute storage for graph entities (nodes and relationships).
//!
//! This module provides [`AttributeStore`], an in-memory key-value store for
//! entity properties modeled on the C engine's DataBlock: entity ids index
//! into fixed-capacity blocks, and each block stores all of its entities'
//! attributes in one contiguous arena of packed 12-byte
//! `(attr_id, tag, payload)` entries sorted by attribute id. A slot is an
//! 8-byte `(offset, len, cap)` span descriptor into the arena, so entities
//! cost no individual allocations at all. Heap values (strings, lists,
//! vectors) are stored once in a block-level side array and referenced by
//! index from the packed payload.
//!
//! Blocks are reached through a **two-level radix directory** rather than one
//! flat vector, so a write copies only the root→page→block path it touches
//! (see *Copy-on-write* below) and the block can stay small enough to double as
//! a future RAM↔disk residency unit.
//!
//! ## Addressing
//!
//! The dense entity id *is* the address: it splits into radix digits that index
//! each level directly — no key comparisons anywhere in the descent. Shown for
//! the constants (`BLOCK_CAP` slots/block, `DIR_FANOUT`
//! blocks/page ⇒ one directory page spans 4096 ids):
//!
//! ```text
//!  entity_id   bits 63 ............ 12 │ 11 ...... 6 │ 5 ...... 0
//!                   └──── dir_idx ────┘ └ page_slot ┘ └ slot_idx ┘
//!                    id / (cap*FANOUT)   (id/cap)%64     id % cap
//! ```
//!
//! ## Memory layout
//!
//! ```text
//! DataBlock
//! ┌────────────────────────────────────────────────────────────────────┐
//! │ root: Arc<Vec<Option<Arc<DirPage>>>>   8 B/slot, grows with max id │
//! │   [ DirPage 0 ][ None ][ DirPage 2 ] ...                           │
//! └───────────┬────────────────────────────────────────────────────────┘
//!             │ dir_idx           (shared across MVCC snapshots)
//!             ▼
//! DirPage — 512 B, the directory's COW unit
//! ┌────────────────────────────────────────────────────────────────────┐
//! │ blocks: [Option<Arc<Block>>; DIR_FANOUT]                           │
//! │   [ Arc<Block> ][ Arc<Block> ][ None ] ...                         │
//! └───────────┬────────────────────────────────────────────────────────┘
//!             │ page_slot         (untouched pages stay Arc-shared)
//!             ▼
//! Block — `BLOCK_CAP` entities (~4 KB), the data COW unit
//! ┌────────────────────────────────────────────────────────────────────┐
//! │ slots: Vec<Slot>          one 8-byte span descriptor per entity    │
//! │   idx = slot_idx                                                   │
//! │   ┌─────0─────┬─────1─────┬─────2─────┬─────3─────┐                │
//! │   │ off:0     │ off:3     │ cap:0     │ off:5     │ ...            │
//! │   │ len:3 cap:3 len:2 cap:2 (no attrs)│ len:1 cap:4                │
//! │   └────┬──────┴────┬──────┴───────────┴────┬──────┘                │
//! │        │           │                       │                       │
//! │ arena: Vec<PackedAttr>   12 B each: (attr_id u16, tag u8, [u8;8])  │
//! │        ▼           ▼                       ▼                       │
//! │   ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬───────────────┐   │
//! │   │ e0 │ e0 │ e0 │ e1 │ e1 │ e3 │ ~~ │ ~~ │ ~~ │ ← bump alloc  │   │
//! │   └────┴────┴────┴────┴─┬──┴────┴────┴────┴────┴───────────────┘   │
//! │     sorted by attr_id   │  ~~ = slack (cap > len) / dead spans,    │
//! │     within each span    │  reclaimed by compact() when >50% dead   │
//! │                         │                                          │
//! │                         │ payload of Tag::Heap = u32 index         │
//! │ heap: Vec<Value>        ▼  out-of-line String/List/VecF32/...      │
//! │   ┌──────────┬──────────┬──────────┐                               │
//! │   │ "alice"  │ Null(hole)│ [1,2,3] │   heap_free: [1]              │
//! │   └──────────┴──────────┴──────────┘   (holes recycled)            │
//! └────────────────────────────────────────────────────────────────────┘
//!
//! Per-entity cost: 8 B slot + 12 B x attrs in the shared arena —
//! no per-entity allocation. Scalars (Int/Float/Bool/...) live entirely
//! in the 8-byte packed payload; only heap values touch `heap`.
//! A read is two dependent loads (root → page → block), then a binary
//! search over the entity's tiny sorted span.
//! ```
//!
//! ## Copy-on-write: what one write copies
//!
//! ```text
//!  ✎ SET one attribute of one entity
//!
//!    root ──────────── path-copied      root_len x 8 B
//!      └─ DirPage[i] ── path-copied      512 B
//!           └─ Block ── path-copied      slots + arena (~4 KB default)
//!
//!    every OTHER DirPage and Block stays SHARED with the reader's
//!    snapshot — one Arc refcount bump each, no data copied
//! ```
//!
//! A flat `Vec<Arc<Block>>` directory would instead clone **every** block
//! pointer per write, which is why the block could not be made small: the
//! pointer vector grows as the block shrinks. The radix split decouples the
//! two, so blocks stay ~4 KB *and* the copied directory stays tiny.
//!
//! ## Concurrency / MVCC
//!
//! The store contains no locks and no unsafe code. Isolation comes from the
//! MVCC design: a write transaction operates on a *private* clone of the
//! graph (`Graph::new_version`), which is published atomically on commit or
//! simply discarded on rollback. Cloning the store is cheap — it bumps the
//! root `Arc`, sharing every directory page and block. The first write to a
//! block then `Arc::make_mut`s just its root→page→block path, so older
//! snapshots keep reading their own pages untouched. In-place arena writes are
//! safe because they only ever happen after `make_mut`.
//!
//! Note that this is why the directory is *not* built from interior-mutable
//! cells (e.g. `arc_swap::ArcSwapOption`): `Arc::make_mut` is what structurally
//! guarantees a writer cannot disturb a snapshot a reader still holds. Such a
//! cell is the right primitive for a future RAM↔disk *residency* swizzle
//! (`Resident ⇄ Cold` is cache state over identical bytes, and must be mutable
//! from outside the versioned tree) — not for versioned state.

use arcstr::ArcStr;
use std::cmp::Ordering;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;

use super::graphblas::serialization::{Decode, Encode, Reader, Writer};
use super::schema::NameMap;
use crate::index::falkordb::vector::vs2::VecStore2;
use crate::runtime::f32_vector::F32Vector;
use crate::runtime::value::Value;

/// SPIKE VE1 (#4030): `FALKORDB_VE1_STORE=1` (off by default) gives every attribute store one VS2
/// vector store per vecf32 attribute, keyed by entity id and kept by every write path, so the
/// index reads its vectors through it ([`AttributeStore::vec_f32`],
/// [`AttributeStore::vec_f32_staged`], [`AttributeStore::vec_f32_staged_ahead`]).
#[must_use]
pub fn ve1_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FALKORDB_VE1_STORE").is_ok_and(|v| v == "1"))
}

/// SPIKE VE1 planted bugs, tests only: 1 a SET over an id that already has a vector leaves the
/// old vector in the store; 2 a delete leaves the vector in the store.
pub static VE1_BUG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The `vecf32` of `attr_idx` on entity `key` in `data`, as held (no clone).
#[inline]
fn vec_value_in(
    data: &DataBlock,
    key: u64,
    attr_idx: u16,
) -> Option<&F32Vector> {
    let span = data.get(key)?;
    let entries = span.entries();
    let pos = entries.binary_search_by_key(&attr_idx, |a| a.id).ok()?;
    let attr = &entries[pos];
    if attr.tag != Tag::Heap {
        return None;
    }
    match &span.block.heap()[attr.heap_index()] {
        Value::VecF32(v) => Some(v),
        _ => None,
    }
}

/// Highest `u16`, reserved as "no attribute".
///
/// C's `ATTRIBUTE_ID_NONE` (`USHRT_MAX`, `src/graph/entities/attribute_set.h`).
/// Never a valid id, so an id this large in an RDB is malformed rather than
/// merely out of our range.
pub const ATTRIBUTE_ID_NONE: u16 = u16::MAX;

/// How many distinct attribute names a graph can hold, given that
/// [`ATTRIBUTE_ID_NONE`] is reserved: ids run `0..MAX_ATTRIBUTES`.
pub const MAX_ATTRIBUTES: usize = ATTRIBUTE_ID_NONE as usize;

/// The property-key names, one list for the whole graph (see
/// [`Schema::property_keys`](super::schema::Schema::property_keys)): a
/// [`NameMap::PropertyKeys`], whose ids fit a `u16`.
pub type AttrNameMap = NameMap;

impl AttrNameMap {
    #[must_use]
    pub fn get_index_of(
        &self,
        name: &ArcStr,
    ) -> Option<usize> {
        self.id_of(name)
    }

    /// Intern `name`, doing nothing if the dictionary is already full.
    ///
    /// See [`Self::get_or_create`] for why the cap exists. This variant has no way
    /// to report the refusal; callers that need to know should mint through
    /// `get_or_create` and compare against [`ATTRIBUTE_ID_NONE`].
    pub fn insert(
        &mut self,
        name: &ArcStr,
    ) {
        self.get_or_insert(name);
    }

    /// Resolve `name` to its id, interning it if this graph has not seen it.
    ///
    /// There is exactly one of these tables per graph — shared by the node and
    /// relationship stores — so an id means the same attribute wherever it appears: in
    /// a span, in the RDB, in a `GRAPH.EFFECT`, or in a compact reply. Per-store tables
    /// would number the same name differently for nodes and relationships, and a bare
    /// id on the wire would then land on the wrong attribute on a replica (#2457).
    ///
    /// Matches C, whose `GraphContext_FindOrAddAttribute` likewise takes no entity
    /// type and mints from one array.
    ///
    /// Returns [`ATTRIBUTE_ID_NONE`] once [`MAX_ATTRIBUTES`] names are interned,
    /// as C's `GraphContext_FindOrAddAttribute` does when its table is full. The
    /// id space is `u16`, so without the cap the 65,537th distinct name would take
    /// `len as u16` == 0 and **alias attribute 0** — reads of an unrelated,
    /// long-established property would start returning the new one's values. Refusing
    /// to mint keeps the failure confined to the name that could not be added:
    /// `ATTRIBUTE_ID_NONE` resolves to no entry, so the property reads as absent, and
    /// `decode_with_count` already rejects it on the wire. The cap is the property-key
    /// list's capacity, which [`NameMap::get_or_insert`] enforces.
    pub fn get_or_create(
        &mut self,
        name: &ArcStr,
    ) -> u16 {
        self.get_or_insert(name)
            .and_then(|id| u16::try_from(id).ok())
            .unwrap_or(ATTRIBUTE_ID_NONE)
    }
}

/// Packed value type tag. Scalars inline their payload; [`Tag::Heap`] values
/// live in the block-level side array (`Block::heap`) and the payload is a
/// `u32` index.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u8)]
enum Tag {
    #[default]
    Null = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    Point = 4,
    Datetime = 5,
    Date = 6,
    Time = 7,
    Duration = 8,
    Heap = 9,
}

/// One packed attribute: 12 bytes, matching the C engine's per-attribute
/// footprint (`AttributeID` + packed `AttrValue_t`).
#[derive(Clone, Copy, Default)]
struct PackedAttr {
    id: u16,
    tag: Tag,
    payload: [u8; 8],
}

impl PackedAttr {
    #[inline]
    fn heap_index(&self) -> usize {
        debug_assert_eq!(self.tag, Tag::Heap);
        u32::from_le_bytes(self.payload[..4].try_into().unwrap()) as usize
    }
}

// ============================================================================
// Block / DataBlock: arena-based slot storage (C engine's DataBlock, COW)
// ============================================================================

/// Block capacity (slots per block) — ~4 KB blocks at a few attributes/entity,
/// matching the native index's leaf-page size. The grain is the copy-on-write
/// (and future residency) unit: a smaller grain bounds the bytes a single write
/// copies via `Arc::make_mut`, while the radix directory keeps the *directory*
/// copy small at the same time (see the module docs). Deliberately decoupled
/// from `NODE_CREATION_BUFFER`, which sizes the C-style allocation block.
const BLOCK_CAP: usize = 64;

/// `entity_id` → block / slot split, folded at compile time.
const BLOCK_SHIFT: u32 = BLOCK_CAP.trailing_zeros();
const BLOCK_MASK: usize = BLOCK_CAP - 1;

const _: () = assert!(
    BLOCK_CAP.is_power_of_two(),
    "BLOCK_CAP must be a power of two: the id split is a shift + mask"
);

/// Arena floor below which a block is never compacted: the relative rule
/// (`waste * 2 > len`) already bounds steady-state waste at ~2x the live
/// payload, and this only stops us re-compacting a trivially small arena.
///
/// It must stay *below* a block's live arena (`BLOCK_CAP` x attrs/entity) or it
/// becomes the binding constraint and waste is bounded by
/// `floor / live` instead of 2x — at the 64-slot grain a 1024-entry floor let a
/// 2-attribute block bloat 5x (measured) before compaction could fire.
const COMPACT_MIN_ARENA: usize = 256;

/// Arena span descriptor for one entity. `cap == 0` means the entity has no
/// attribute span (the equivalent of C's NULL AttributeSet); live spans have
/// `1 <= len <= cap`.
#[derive(Clone, Copy, Default)]
struct Slot {
    /// Start index into `Block::arena`, in entries.
    offset: u32,
    /// Live entries.
    len: u16,
    /// Reserved entries (in-place overwrite allowed while `len <= cap`).
    cap: u16,
}

/// SPIKE VA change 2 (#4030): the block's header, at the start of its one allocation.
///
/// Before: `Arc<Block>` with three `Vec`s (slots, arena entries, heap `Value`s), four
/// allocations. Change 2: one refcounted allocation laid out as
/// `[header (64 B) | slots (BLOCK_CAP x 8 B) | entries (arena_cap x 12 B) | Values (heap_cap x 16 B)]`,
/// so a slot's and an entry's address are computed from the block's address alone; the
/// `Value`s start after the entries, at an offset that depends on `arena_cap` (in the header).
/// A region that outgrows its space reallocates and copies the whole block (the writer owns it
/// after `make_mut`). `heap_free` stays a `Vec` (empty, so unallocated, in steady state).
#[repr(C)]
struct BlockHeader {
    count: AtomicUsize,
    slots_len: u32,
    arena_len: u32,
    arena_cap: u32,
    heap_len: u32,
    heap_cap: u32,
    /// Arena entries no longer referenced by any slot.
    dead: u32,
    /// Arena entries reserved but unused inside live spans (`cap - len`).
    slack: u32,
    /// Holes in the heap region (`Value::Null`), recycled.
    heap_free: Vec<u32>,
}

const BLOCK_HDR: usize = 64;
const BLOCK_ALIGN: usize = 64;
const BLOCK_SLOTS_OFF: usize = BLOCK_HDR;
const BLOCK_ENTRIES_OFF: usize = BLOCK_HDR + BLOCK_CAP * size_of::<Slot>();
const _: () = assert!(size_of::<BlockHeader>() <= BLOCK_HDR);
const _: () = assert!(size_of::<PackedAttr>() == 12 && align_of::<PackedAttr>() <= 4);
const _: () = assert!(size_of::<Slot>() == 8 && align_of::<Slot>() <= 8);

#[inline]
const fn block_heap_off(arena_cap: usize) -> usize {
    (BLOCK_ENTRIES_OFF + arena_cap * size_of::<PackedAttr>() + 15) & !15
}

#[inline]
const fn block_size(
    arena_cap: usize,
    heap_cap: usize,
) -> usize {
    block_heap_off(arena_cap) + heap_cap * size_of::<Value>()
}

fn block_layout(
    arena_cap: usize,
    heap_cap: usize,
) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(block_size(arena_cap, heap_cap), BLOCK_ALIGN).expect("block layout")
}

/// One block of entity slots, their packed attributes and out-of-line values, in one
/// refcounted allocation (SPIKE VA change 2). `Clone` shares it (a count bump, as
/// `Arc::clone` did); [`Block::make_mut`] copies it when shared.
struct Block {
    p: NonNull<u8>,
}

// SAFETY: as `Arc<Block>` before: shared blocks are only read; a block is written only
// through `&mut` after `make_mut` / `get_mut` found it unshared.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Block {
    fn with_caps(
        arena_cap: usize,
        heap_cap: usize,
    ) -> Self {
        let layout = block_layout(arena_cap, heap_cap);
        // SAFETY: non-zero size (the header and the slots).
        let p = unsafe { std::alloc::alloc(layout) };
        let Some(p) = NonNull::new(p) else {
            std::alloc::handle_alloc_error(layout);
        };
        // SAFETY: fresh allocation, aligned for the header.
        unsafe {
            p.as_ptr().cast::<BlockHeader>().write(BlockHeader {
                count: AtomicUsize::new(1),
                slots_len: 0,
                arena_len: 0,
                arena_cap: arena_cap as u32,
                heap_len: 0,
                heap_cap: heap_cap as u32,
                dead: 0,
                slack: 0,
                heap_free: Vec::new(),
            });
        }
        Self { p }
    }

    #[inline]
    const fn raw(&self) -> *const u8 {
        self.p.as_ptr()
    }

    #[inline]
    const fn hdr(&self) -> &BlockHeader {
        // SAFETY: the header is initialised for the allocation's whole life.
        unsafe { &*self.p.as_ptr().cast::<BlockHeader>() }
    }

    #[inline]
    const fn hdr_mut(&mut self) -> &mut BlockHeader {
        // SAFETY: `&mut self` is only reachable for an unshared block (see the type docs).
        unsafe { &mut *self.p.as_ptr().cast::<BlockHeader>() }
    }

    #[inline]
    fn dead(&self) -> u32 {
        self.hdr().dead
    }

    #[inline]
    fn slack(&self) -> u32 {
        self.hdr().slack
    }

    #[inline]
    fn heap_free(&self) -> &[u32] {
        &self.hdr().heap_free
    }

    #[inline]
    fn slots(&self) -> &[Slot] {
        // SAFETY: `slots_len` slots are initialised at the fixed offset.
        unsafe {
            std::slice::from_raw_parts(self.raw().add(BLOCK_SLOTS_OFF).cast::<Slot>(), self.hdr().slots_len as usize)
        }
    }

    #[inline]
    fn slots_mut(&mut self) -> &mut [Slot] {
        let n = self.hdr().slots_len as usize;
        // SAFETY: as `slots`, unshared.
        unsafe { std::slice::from_raw_parts_mut(self.p.as_ptr().add(BLOCK_SLOTS_OFF).cast::<Slot>(), n) }
    }

    #[inline]
    fn arena(&self) -> &[PackedAttr] {
        // SAFETY: `arena_len` entries are initialised at the fixed offset.
        unsafe {
            std::slice::from_raw_parts(
                self.raw().add(BLOCK_ENTRIES_OFF).cast::<PackedAttr>(),
                self.hdr().arena_len as usize,
            )
        }
    }

    #[inline]
    fn arena_mut(&mut self) -> &mut [PackedAttr] {
        let n = self.hdr().arena_len as usize;
        // SAFETY: as `arena`, unshared.
        unsafe { std::slice::from_raw_parts_mut(self.p.as_ptr().add(BLOCK_ENTRIES_OFF).cast::<PackedAttr>(), n) }
    }

    #[inline]
    fn heap_ptr(&self) -> *const Value {
        // SAFETY: inside the allocation.
        unsafe { self.raw().add(block_heap_off(self.hdr().arena_cap as usize)).cast::<Value>() }
    }

    #[inline]
    fn heap(&self) -> &[Value] {
        // SAFETY: `heap_len` values are initialised after the entries region.
        unsafe { std::slice::from_raw_parts(self.heap_ptr(), self.hdr().heap_len as usize) }
    }

    #[inline]
    fn heap_mut(&mut self) -> &mut [Value] {
        let n = self.hdr().heap_len as usize;
        // SAFETY: as `heap`, unshared.
        unsafe { std::slice::from_raw_parts_mut(self.heap_ptr().cast_mut(), n) }
    }

    /// Move this (unshared) block into a new allocation with the given capacities.
    fn relayout(
        &mut self,
        arena_cap: usize,
        heap_cap: usize,
    ) {
        let (sl, al, hl) = {
            let h = self.hdr();
            (h.slots_len as usize, h.arena_len as usize, h.heap_len as usize)
        };
        debug_assert!(arena_cap >= al && heap_cap >= hl);
        let old_layout = block_layout(self.hdr().arena_cap as usize, self.hdr().heap_cap as usize);
        let new = Self::with_caps(arena_cap, heap_cap);
        // SAFETY: both allocations are valid for these regions; the values are moved bitwise
        // (the old allocation is freed without dropping them), the header's `heap_free` too.
        unsafe {
            let src = self.p.as_ptr();
            let dst = new.p.as_ptr();
            std::ptr::copy_nonoverlapping(src.add(BLOCK_SLOTS_OFF), dst.add(BLOCK_SLOTS_OFF), sl * size_of::<Slot>());
            std::ptr::copy_nonoverlapping(
                src.add(BLOCK_ENTRIES_OFF),
                dst.add(BLOCK_ENTRIES_OFF),
                al * size_of::<PackedAttr>(),
            );
            std::ptr::copy_nonoverlapping(self.heap_ptr(), new.heap_ptr().cast_mut(), hl);
            let old_h = &mut *src.cast::<BlockHeader>();
            let new_h = &mut *dst.cast::<BlockHeader>();
            new_h.slots_len = sl as u32;
            new_h.arena_len = al as u32;
            new_h.heap_len = hl as u32;
            new_h.dead = old_h.dead;
            new_h.slack = old_h.slack;
            new_h.heap_free = std::mem::take(&mut old_h.heap_free);
            std::alloc::dealloc(src, old_layout);
        }
        let new = std::mem::ManuallyDrop::new(new);
        self.p = new.p;
    }

    /// Room for `arena_extra` more entries and `heap_extra` more values (doubling growth).
    fn reserve(
        &mut self,
        arena_extra: usize,
        heap_extra: usize,
    ) {
        let h = self.hdr();
        let (al, ac, hl, hc) = (h.arena_len as usize, h.arena_cap as usize, h.heap_len as usize, h.heap_cap as usize);
        if al + arena_extra <= ac && hl + heap_extra <= hc {
            return;
        }
        let nac = if al + arena_extra > ac { (al + arena_extra).max(ac * 2).max(4) } else { ac };
        let nhc = if hl + heap_extra > hc { (hl + heap_extra).max(hc * 2).max(4) } else { hc };
        self.relayout(nac, nhc);
    }

    fn arena_push(
        &mut self,
        entry: PackedAttr,
    ) {
        self.reserve(1, 0);
        let n = self.hdr().arena_len as usize;
        // SAFETY: reserved above.
        unsafe { self.p.as_ptr().add(BLOCK_ENTRIES_OFF).cast::<PackedAttr>().add(n).write(entry) };
        self.hdr_mut().arena_len += 1;
    }

    fn arena_extend_default(
        &mut self,
        n: usize,
    ) {
        self.reserve(n, 0);
        let len = self.hdr().arena_len as usize;
        for k in 0..n {
            // SAFETY: reserved above.
            unsafe {
                self.p.as_ptr().add(BLOCK_ENTRIES_OFF).cast::<PackedAttr>().add(len + k).write(PackedAttr::default());
            }
        }
        self.hdr_mut().arena_len += n as u32;
    }

    fn heap_push(
        &mut self,
        value: Value,
    ) {
        self.reserve(0, 1);
        let n = self.hdr().heap_len as usize;
        // SAFETY: reserved above.
        unsafe { self.heap_ptr().cast_mut().add(n).write(value) };
        self.hdr_mut().heap_len += 1;
    }

    /// A copy of this block in its own allocation, capacities = lengths (as `Vec::clone`).
    fn deep_clone(&self) -> Self {
        let h = self.hdr();
        let (sl, al, hl) = (h.slots_len as usize, h.arena_len as usize, h.heap_len as usize);
        let mut new = Self::with_caps(al, hl);
        // SAFETY: both allocations hold these regions; `Value`s are cloned, the rest is `Copy`.
        unsafe {
            let src = self.raw();
            let dst = new.p.as_ptr();
            std::ptr::copy_nonoverlapping(src.add(BLOCK_SLOTS_OFF), dst.add(BLOCK_SLOTS_OFF), sl * size_of::<Slot>());
            std::ptr::copy_nonoverlapping(
                src.add(BLOCK_ENTRIES_OFF),
                dst.add(BLOCK_ENTRIES_OFF),
                al * size_of::<PackedAttr>(),
            );
            let hp = new.heap_ptr().cast_mut();
            for (k, v) in self.heap().iter().enumerate() {
                hp.add(k).write(v.clone());
            }
        }
        let nh = new.hdr_mut();
        nh.slots_len = sl as u32;
        nh.arena_len = al as u32;
        nh.heap_len = hl as u32;
        nh.dead = h.dead;
        nh.slack = h.slack;
        nh.heap_free = h.heap_free.clone();
        new
    }

    /// `Arc::make_mut`: copy the block if another version shares it.
    fn make_mut(this: &mut Self) -> &mut Self {
        if this.hdr().count.load(AtomicOrdering::Acquire) != 1 {
            *this = this.deep_clone();
        }
        this
    }

    /// `Arc::get_mut`: the block if no other version shares it.
    fn get_mut(this: &mut Self) -> Option<&mut Self> {
        (this.hdr().count.load(AtomicOrdering::Acquire) == 1).then_some(this)
    }

    #[cfg(test)]
    fn ptr_eq(
        a: &Self,
        b: &Self,
    ) -> bool {
        a.p == b.p
    }

    /// Bytes of the block's allocation.
    fn alloc_bytes(&self) -> usize {
        block_size(self.hdr().arena_cap as usize, self.hdr().heap_cap as usize)
    }
}

impl Default for Block {
    fn default() -> Self {
        Self::with_caps(0, 0)
    }
}

impl Clone for Block {
    fn clone(&self) -> Self {
        let old = self.hdr().count.fetch_add(1, AtomicOrdering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self { p: self.p }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.hdr().count.fetch_sub(1, AtomicOrdering::Release) != 1 {
            return;
        }
        std::sync::atomic::fence(AtomicOrdering::Acquire);
        let layout = block_layout(self.hdr().arena_cap as usize, self.hdr().heap_cap as usize);
        // SAFETY: last holder: drop the values and the header's `Vec`, then free.
        unsafe {
            std::ptr::drop_in_place(self.heap_mut());
            std::ptr::drop_in_place(&raw mut self.hdr_mut().heap_free);
            std::alloc::dealloc(self.p.as_ptr(), layout);
        }
    }
}

/// One entity's attribute updates for [`Block::merge_span`], ascending by id.
///
/// A trait rather than a slice because the two callers hold the same
/// information in different shapes and neither should have to build the
/// other's. `insert_attrs` already owns `(id, value)` pairs. `insert_attrs_rows`
/// has the record's shared `attr_ids` beside one row of a row-major value
/// block, and materializing pairs from those meant cloning every `Value` in the
/// record — `count x width` clones to pass values that were already laid out
/// exactly as the merge reads them, one row at a time.
///
/// Indexed rather than iterated because the merge walks it with a cursor
/// against the existing span, and re-reads the entry at `ni` several times per
/// step.
trait AttrUpdates {
    fn len(&self) -> usize;
    fn id(
        &self,
        i: usize,
    ) -> u16;
    fn value(
        &self,
        i: usize,
    ) -> &Value;
}

impl AttrUpdates for &[(u16, Value)] {
    fn len(&self) -> usize {
        <[(u16, Value)]>::len(self)
    }

    fn id(
        &self,
        i: usize,
    ) -> u16 {
        self[i].0
    }

    fn value(
        &self,
        i: usize,
    ) -> &Value {
        &self[i].1
    }
}

/// One row of a row-major value block, against the record's shared ids.
///
/// The two slices are parallel and the same length; nothing is copied to put
/// them together.
struct RowUpdates<'a> {
    ids: &'a [u16],
    values: &'a [Value],
}

impl AttrUpdates for RowUpdates<'_> {
    fn len(&self) -> usize {
        self.ids.len()
    }

    fn id(
        &self,
        i: usize,
    ) -> u16 {
        self.ids[i]
    }

    fn value(
        &self,
        i: usize,
    ) -> &Value {
        &self.values[i]
    }
}

impl Block {
    /// Pack a value into a tag + 8-byte payload. Out-of-line values are
    /// pushed into `self.heap` (recycling `heap_free` holes) and the payload
    /// is their heap index. Packing therefore has a side effect that must be
    /// paired with an arena write — only [`Block::store_packed_value`] may
    /// call this.
    fn pack_value(
        &mut self,
        value: Value,
    ) -> (Tag, [u8; 8]) {
        match value {
            Value::Null => (Tag::Null, [0; 8]),
            Value::Bool(b) => {
                let mut p = [0; 8];
                p[0] = u8::from(b);
                (Tag::Bool, p)
            }
            Value::Int(i) => (Tag::Int, i.to_le_bytes()),
            Value::Float(f) => (Tag::Float, f.to_le_bytes()),
            Value::Point(point) => {
                let mut p = [0; 8];
                p[..4].copy_from_slice(&point.latitude.to_le_bytes());
                p[4..].copy_from_slice(&point.longitude.to_le_bytes());
                (Tag::Point, p)
            }
            Value::Datetime(t) => (Tag::Datetime, t.to_le_bytes()),
            Value::Date(t) => (Tag::Date, t.to_le_bytes()),
            Value::Time(t) => (Tag::Time, t.to_le_bytes()),
            Value::Duration(t) => (Tag::Duration, t.to_le_bytes()),
            other => {
                let idx = if let Some(i) = self.hdr_mut().heap_free.pop() {
                    self.heap_mut()[i as usize] = other;
                    i
                } else {
                    self.heap_push(other);
                    self.hdr().heap_len - 1
                };
                let mut p = [0; 8];
                p[..4].copy_from_slice(&idx.to_le_bytes());
                (Tag::Heap, p)
            }
        }
    }

    /// Pack `value` and write the entry to the arena at `index` (appending
    /// when `index == self.arena.len()`) in one step, so the heap side effect
    /// of packing can never be separated from the arena write.
    fn store_packed_value(
        &mut self,
        index: usize,
        id: u16,
        value: Value,
    ) {
        let (tag, payload) = self.pack_value(value);
        let entry = PackedAttr { id, tag, payload };
        if index == self.arena().len() {
            self.arena_push(entry);
        } else {
            self.arena_mut()[index] = entry;
        }
    }

    fn unpack(
        &self,
        attr: &PackedAttr,
    ) -> Value {
        match attr.tag {
            Tag::Null => Value::Null,
            Tag::Bool => Value::Bool(attr.payload[0] != 0),
            Tag::Int => Value::Int(i64::from_le_bytes(attr.payload)),
            Tag::Float => Value::Float(f64::from_le_bytes(attr.payload)),
            Tag::Point => Value::Point(crate::runtime::value::Point {
                latitude: f32::from_le_bytes(attr.payload[..4].try_into().unwrap()),
                longitude: f32::from_le_bytes(attr.payload[4..].try_into().unwrap()),
            }),
            Tag::Datetime => Value::Datetime(i64::from_le_bytes(attr.payload)),
            Tag::Date => Value::Date(i64::from_le_bytes(attr.payload)),
            Tag::Time => Value::Time(i64::from_le_bytes(attr.payload)),
            Tag::Duration => Value::Duration(i64::from_le_bytes(attr.payload)),
            Tag::Heap => self.heap()[attr.heap_index()].clone(),
        }
    }

    /// Release one entry's heap value (no-op for inline scalars). The hole
    /// keeps `Value::Null` and its index is recycled via `heap_free`.
    #[inline]
    fn release_heap_value(
        &mut self,
        entry: PackedAttr,
    ) {
        if entry.tag == Tag::Heap {
            let heap_index = entry.heap_index();
            self.heap_mut()[heap_index] = Value::Null;
            self.hdr_mut().heap_free.push(heap_index as u32);
        }
    }

    /// Release the heap values referenced by a span's live entries.
    fn release_span_values(
        &mut self,
        slot: Slot,
    ) {
        let start = slot.offset as usize;
        for i in start..start + slot.len as usize {
            self.release_heap_value(self.arena()[i]);
        }
    }

    /// Mark a span abandoned: its whole `cap` becomes dead arena space and
    /// stops counting as slack.
    #[inline]
    fn retire_span(
        &mut self,
        slot: Slot,
    ) {
        let h = self.hdr_mut();
        h.dead += u32::from(slot.cap);
        h.slack -= u32::from(slot.cap - slot.len);
    }

    /// Adjust `slack` after resizing a span in place within its `cap`.
    /// `slack` already contains `cap - old_len` for this span, so
    /// `slack + old_len >= cap >= new_len` and the subtraction cannot
    /// underflow.
    #[inline]
    fn resize_span_slack(
        &mut self,
        old_len: u16,
        new_len: usize,
    ) {
        let h = self.hdr_mut();
        h.slack = h.slack + u32::from(old_len) - new_len as u32;
    }

    /// Grow `slots` to cover `slot_idx`, capped at the block's capacity `cap`.
    /// Plain `Vec::resize` doubling would overshoot the block's fixed maximum,
    /// and since COW clones reset capacity to `len`, a clone-then-grow cycle
    /// otherwise leaves up to 2x slack per block.
    fn grow_slots(
        &mut self,
        slot_idx: usize,
    ) {
        // SPIKE VA change 2: the slots region always holds BLOCK_CAP slots; only the
        // initialised count grows.
        let n = self.hdr().slots_len as usize;
        if n <= slot_idx {
            assert!(slot_idx < BLOCK_CAP);
            for k in n..=slot_idx {
                // SAFETY: inside the fixed slots region.
                unsafe { self.p.as_ptr().add(BLOCK_SLOTS_OFF).cast::<Slot>().add(k).write(Slot::default()) };
            }
            self.hdr_mut().slots_len = (slot_idx + 1) as u32;
        }
    }

    /// Write an entity's full attribute set, replacing any previous span.
    /// `pairs` must be sorted by attribute id; it is drained.
    fn set_span(
        &mut self,
        slot_idx: usize,
        pairs: &mut Vec<(u16, Value)>,
    ) {
        self.grow_slots(slot_idx);
        // Setting an empty attribute set clears the entity's span entirely
        // (the entity keeps no attributes).
        if pairs.is_empty() {
            self.free_span(slot_idx);
            return;
        }
        let old = self.slots()[slot_idx];
        if old.cap != 0 {
            self.release_span_values(old);
        }

        let n = pairs.len();
        if n <= old.cap as usize {
            for (k, (id, value)) in pairs.drain(..).enumerate() {
                self.store_packed_value(old.offset as usize + k, id, value);
            }
            self.resize_span_slack(old.len, n);
            self.slots_mut()[slot_idx] = Slot {
                offset: old.offset,
                len: n as u16,
                cap: old.cap,
            };
        } else {
            self.retire_span(old);
            let offset = self.arena().len() as u32;
            for (id, value) in pairs.drain(..) {
                self.store_packed_value(self.arena().len(), id, value);
            }
            self.slots_mut()[slot_idx] = Slot {
                offset,
                len: n as u16,
                cap: n as u16,
            };
        }
    }

    /// Free an entity's span (entity keeps no attributes).
    fn free_span(
        &mut self,
        slot_idx: usize,
    ) {
        let slot = self.slots()[slot_idx];
        if slot.cap == 0 {
            return;
        }
        self.release_span_values(slot);
        self.retire_span(slot);
        self.slots_mut()[slot_idx] = Slot::default();
    }

    /// Merge `pairs` (sorted by attribute id; `Null` value = removal) into
    /// the entity's span at the packed level: untouched attributes are
    /// copied as raw entries — no unpack/re-pack, and their heap values keep
    /// their index. Returns `(nremoved, nset)` with [`AttributeStore::insert_attrs`]
    /// semantics; the counts feed the query's `properties set` / `properties
    /// removed` statistics. `scratch` is a reusable snapshot buffer of the
    /// old span.
    fn merge_span(
        &mut self,
        slot_idx: usize,
        pairs: &impl AttrUpdates,
        scratch: &mut Vec<PackedAttr>,
    ) -> (usize, usize) {
        self.grow_slots(slot_idx);
        let old = self.slots()[slot_idx];

        // Fast path: every pair replaces an existing attribute (non-null,
        // id already present). Patch entries in place — the dominant shape
        // for `SET n.x = ...` on existing attributes — without snapshotting
        // or rewriting the untouched rest of the span.
        if old.cap != 0 {
            let s = old.offset as usize;
            let span = &self.arena()[s..s + old.len as usize];
            if (0..pairs.len()).all(|i| {
                !matches!(pairs.value(i), Value::Null)
                    && span.binary_search_by_key(&pairs.id(i), |e| e.id).is_ok()
            }) {
                for i in 0..pairs.len() {
                    let id = pairs.id(i);
                    let span = &self.arena()[s..s + old.len as usize];
                    let pos = span.binary_search_by_key(&id, |e| e.id).unwrap();
                    self.release_heap_value(self.arena()[s + pos]);
                    self.store_packed_value(s + pos, id, pairs.value(i).clone());
                }
                return (pairs.len(), pairs.len());
            }

            // Fast path: pure removal (every pair null). Shift surviving
            // entries left within the span, releasing removed heap values.
            if (0..pairs.len()).all(|i| matches!(pairs.value(i), Value::Null)) {
                let mut w = s;
                let mut ni = 0;
                let mut nremoved = 0;
                for r in s..s + old.len as usize {
                    let e = self.arena()[r];
                    while ni < pairs.len() && pairs.id(ni) < e.id {
                        ni += 1;
                    }
                    if ni < pairs.len() && pairs.id(ni) == e.id {
                        nremoved += 1;
                        self.release_heap_value(e);
                        continue;
                    }
                    self.arena_mut()[w] = e;
                    w += 1;
                }
                let new_len = w - s;
                if new_len == 0 {
                    self.retire_span(old);
                    self.slots_mut()[slot_idx] = Slot::default();
                } else {
                    self.resize_span_slack(old.len, new_len);
                    self.slots_mut()[slot_idx].len = new_len as u16;
                }
                return (nremoved, 0);
            }
        }

        scratch.clear();
        if old.cap != 0 {
            let s = old.offset as usize;
            scratch.extend_from_slice(&self.arena()[s..s + old.len as usize]);
        }

        // First pass: merged length, to pick in-place vs relocation.
        let mut new_len = 0usize;
        {
            let (mut ci, mut ni) = (0usize, 0usize);
            while ci < scratch.len() && ni < pairs.len() {
                match scratch[ci].id.cmp(&pairs.id(ni)) {
                    Ordering::Less => {
                        new_len += 1;
                        ci += 1;
                    }
                    Ordering::Equal => {
                        new_len += usize::from(!matches!(pairs.value(ni), Value::Null));
                        ci += 1;
                        ni += 1;
                    }
                    Ordering::Greater => {
                        new_len += usize::from(!matches!(pairs.value(ni), Value::Null));
                        ni += 1;
                    }
                }
            }
            new_len += scratch.len() - ci;
            new_len += (ni..pairs.len())
                .filter(|&i| !matches!(pairs.value(i), Value::Null))
                .count();
        }

        let in_place = new_len != 0 && new_len <= old.cap as usize;
        let dst = if new_len == 0 {
            0 // no entry is ever written
        } else if in_place {
            old.offset as usize
        } else {
            if old.cap != 0 {
                self.retire_span(old);
            }
            let d = self.arena().len();
            self.arena_extend_default(new_len);
            d
        };

        // Second pass: emit merged entries, releasing replaced/removed heap
        // values. Untouched heap entries move with their raw copy.
        let mut nremoved = 0usize;
        let mut nset = 0usize;
        let mut w = dst;
        let (mut ci, mut ni) = (0usize, 0usize);
        while ci < scratch.len() || ni < pairs.len() {
            let take_old =
                ni >= pairs.len() || (ci < scratch.len() && scratch[ci].id < pairs.id(ni));
            if take_old {
                self.arena_mut()[w] = scratch[ci];
                w += 1;
                ci += 1;
                continue;
            }
            if ci < scratch.len() && scratch[ci].id == pairs.id(ni) {
                nremoved += 1;
                self.release_heap_value(scratch[ci]);
                ci += 1;
            }
            let v = pairs.value(ni);
            if !matches!(v, Value::Null) {
                nset += 1;
                self.store_packed_value(w, pairs.id(ni), v.clone());
                w += 1;
            }
            ni += 1;
        }
        debug_assert!(new_len == 0 || w - dst == new_len);

        if new_len == 0 {
            if old.cap != 0 {
                self.retire_span(old);
            }
            self.slots_mut()[slot_idx] = Slot::default();
        } else if in_place {
            self.resize_span_slack(old.len, new_len);
            self.slots_mut()[slot_idx] = Slot {
                offset: old.offset,
                len: new_len as u16,
                cap: old.cap,
            };
        } else {
            self.slots_mut()[slot_idx] = Slot {
                offset: dst as u32,
                len: new_len as u16,
                cap: new_len as u16,
            };
        }
        (nremoved, nset)
    }

    /// Rebuild the arena and heap from live spans, dropping dead spans,
    /// `cap > len` slack, and heap holes (heap indices are remapped).
    fn compact(&mut self) {
        // SPIKE VA change 2: rebuilt into a new allocation of exact capacities.
        let live = self.arena().len() - self.dead() as usize - self.slack() as usize;
        let live_heap = self.heap().len() - self.heap_free().len();
        let mut new = Self::with_caps(live, live_heap);
        let nslots = self.slots().len();
        if nslots > 0 {
            new.grow_slots(nslots - 1);
        }
        let mut na = 0usize;
        let mut nh = 0u32;
        for si in 0..nslots {
            let slot = self.slots()[si];
            if slot.cap == 0 {
                new.slots_mut()[si] = slot;
                continue;
            }
            let start = slot.offset as usize;
            for k in 0..slot.len as usize {
                let mut entry = self.arena()[start + k];
                if entry.tag == Tag::Heap {
                    let value = std::mem::replace(&mut self.heap_mut()[entry.heap_index()], Value::Null);
                    entry.payload[..4].copy_from_slice(&nh.to_le_bytes());
                    new.heap_push(value);
                    nh += 1;
                }
                new.arena_push(entry);
            }
            new.slots_mut()[si] = Slot {
                offset: na as u32,
                len: slot.len,
                cap: slot.len,
            };
            na += slot.len as usize;
        }
        debug_assert_eq!(na, live);
        *self = new;
    }

    /// Compact when abandoned entries dominate the arena.
    fn maybe_compact(&mut self) {
        let waste = self.dead() as usize + self.slack() as usize;
        if waste * 2 > self.arena().len() && self.arena().len() > COMPACT_MIN_ARENA {
            self.compact();
        }
    }
}

/// Borrowed view of one entity's attribute span.
#[derive(Clone, Copy)]
struct SpanRef<'a> {
    block: &'a Block,
    slot: Slot,
}

impl<'a> SpanRef<'a> {
    #[inline]
    fn entries(self) -> &'a [PackedAttr] {
        let start = self.slot.offset as usize;
        &self.block.arena()[start..start + self.slot.len as usize]
    }

    #[inline]
    const fn len(self) -> usize {
        self.slot.len as usize
    }

    #[inline]
    fn get(
        self,
        attr_idx: u16,
    ) -> Option<Value> {
        let entries = self.entries();
        entries
            .binary_search_by_key(&attr_idx, |attr| attr.id)
            .ok()
            .map(|pos| self.block.unpack(&entries[pos]))
    }

    fn iter(self) -> impl Iterator<Item = (u16, Value)> + 'a {
        let block = self.block;
        self.entries()
            .iter()
            .map(move |attr| (attr.id, block.unpack(attr)))
    }

    /// Bytes attributable to this entity: its live arena entries, plus the
    /// block-level heap slot and amortized payload of each out-of-line value it
    /// references.
    ///
    /// This is the *live* half of the store's memory. Everything else the store
    /// has allocated - slot tables, reserved-but-unused arena and heap capacity,
    /// abandoned spans - is reported by
    /// [`AttributeStore::structural_memory_usage`], so the two together account
    /// for the whole store exactly once.
    fn heap_bytes(self) -> usize {
        let mut bytes = self.len() * std::mem::size_of::<PackedAttr>();
        for attr in self.entries() {
            if attr.tag == Tag::Heap {
                let value = &self.block.heap()[attr.heap_index()];
                bytes += std::mem::size_of::<Value>() + value.amortized_heap_size();
            }
        }
        bytes
    }
}

/// Block-allocated attribute storage indexed by entity id.
///
/// Blocks are shared across MVCC versions via `Arc` and copied on first
/// write per version (`Arc::make_mut`), so snapshots never observe writes.
/// Blocks per directory page — the middle radix level's fanout (power of two).
/// A single-entity write path-copies the root vector plus one `DirPage` (this
/// many block pointers), not the whole flat directory — turning the per-write
/// directory copy from `O(num_blocks)` into `O(root_len + DIR_FANOUT)`, so
/// untouched dir pages stay shared across MVCC versions.
const DIR_FANOUT: usize = 64;

/// One middle radix level: `DIR_FANOUT` block pointers. The copy-on-write unit
/// for the directory's leaf level.
#[derive(Clone)]
struct DirPage {
    blocks: [Option<Block>; DIR_FANOUT],
}

impl Default for DirPage {
    fn default() -> Self {
        Self {
            blocks: std::array::from_fn(|_| None),
        }
    }
}

#[derive(Clone, Default)]
struct DataBlock {
    /// Two-level radix directory over `block_idx = entity_id / BLOCK_CAP`:
    /// `root[block_idx / DIR_FANOUT]` → `DirPage.blocks[block_idx % DIR_FANOUT]`
    /// → `Block`. `root` is `Arc`-wrapped so `new_version` is one `Arc` bump; a
    /// write path-copies only the root vector, the touched `DirPage`, and the
    /// touched `Block`, sharing every other dir page across MVCC versions.
    root: Arc<Vec<Option<Arc<DirPage>>>>,
}

impl DataBlock {
    #[inline]
    const fn locate(entity_id: u64) -> (usize, usize) {
        let id = entity_id as usize;
        (id >> BLOCK_SHIFT, id & BLOCK_MASK)
    }

    /// The block for `block_idx`, if present — two dependent loads
    /// (`root` → `DirPage` → `Block`), zero comparisons.
    #[inline]
    fn block(
        &self,
        block_idx: usize,
    ) -> Option<&Block> {
        self.root.get(block_idx / DIR_FANOUT)?.as_ref()?.blocks[block_idx % DIR_FANOUT].as_ref()
    }

    /// The `Arc<Block>` for `block_idx` (for tests that assert sharing identity).
    #[cfg(test)]
    fn block_arc(
        &self,
        block_idx: usize,
    ) -> Option<&Block> {
        self.root.get(block_idx / DIR_FANOUT)?.as_ref()?.blocks[block_idx % DIR_FANOUT].as_ref()
    }

    /// Copy-on-write path-copy to the block for `block_idx`, creating the
    /// directory levels as needed. Clones only the root vector, the touched
    /// `DirPage`, and the touched `Block` when they are shared with another
    /// version.
    #[inline]
    fn block_mut(
        &mut self,
        block_idx: usize,
    ) -> &mut Block {
        let (dir_idx, page_slot) = (block_idx / DIR_FANOUT, block_idx % DIR_FANOUT);
        let root = Arc::make_mut(&mut self.root);
        if root.len() <= dir_idx {
            root.resize(dir_idx + 1, None);
        }
        let page = Arc::make_mut(root[dir_idx].get_or_insert_with(|| Arc::new(DirPage::default())));
        Block::make_mut(page.blocks[page_slot].get_or_insert_with(Block::default))
    }

    #[inline]
    fn get(
        &self,
        entity_id: u64,
    ) -> Option<SpanRef<'_>> {
        let (block_idx, slot_idx) = Self::locate(entity_id);
        let block = self.block(block_idx)?;
        let slot = *block.slots().get(slot_idx)?;
        if slot.cap == 0 {
            return None;
        }
        Some(SpanRef { block, slot })
    }

    /// Replace an entity's attribute set with `pairs` (sorted by attribute
    /// id, drained). An empty `pairs` frees the span.
    fn set_span(
        &mut self,
        entity_id: u64,
        pairs: &mut Vec<(u16, Value)>,
    ) {
        if pairs.is_empty() {
            self.remove(entity_id);
            return;
        }
        let (block_idx, slot_idx) = Self::locate(entity_id);
        let block = self.block_mut(block_idx);
        block.set_span(slot_idx, pairs);
        block.maybe_compact();
    }

    /// Merge `pairs` (sorted by attribute id; `Null` = removal) into an
    /// entity's span. Returns `(nremoved, nset)`.
    fn merge_span(
        &mut self,
        entity_id: u64,
        pairs: &impl AttrUpdates,
        scratch: &mut Vec<PackedAttr>,
    ) -> (usize, usize) {
        let (block_idx, slot_idx) = Self::locate(entity_id);
        // Avoid COW (and empty-slot creation) when there is nothing to do:
        // no existing span and only removals.
        let has_span = self
            .block(block_idx)
            .is_some_and(|block| block.slots().get(slot_idx).is_some_and(|slot| slot.cap != 0));
        if !has_span && (0..pairs.len()).all(|i| matches!(pairs.value(i), Value::Null)) {
            return (0, 0);
        }
        let block = self.block_mut(block_idx);
        let counts = block.merge_span(slot_idx, pairs, scratch);
        block.maybe_compact();
        counts
    }

    /// Trim arena growth slop on blocks this version owns exclusively
    /// (i.e. the blocks touched since the last snapshot). Called at commit
    /// time: mid-fill shrinking would break `Vec`'s doubling sequence and
    /// leave up to 2x over-allocation, so slop is reclaimed here instead.
    ///
    /// Only fully-populated blocks are shrunk: reallocating a still-growing
    /// tail block on every commit churns the allocator (RSS fragmentation)
    /// for slop that the next batch reclaims anyway. Residual slop is
    /// bounded by one partially-filled tail block per store.
    fn trim(&mut self) {
        // Only exclusively-owned levels are shrunk: a shared root / dir page /
        // block belongs to another version and must not be mutated. `get_mut`
        // returns `None` for shared, so the walk skips it.
        let Some(root) = Arc::get_mut(&mut self.root) else {
            return;
        };
        for page in root.iter_mut().flatten() {
            let Some(page) = Arc::get_mut(page) else {
                continue;
            };
            for blk in page.blocks.iter_mut().flatten() {
                let Some(block) = Block::get_mut(blk) else {
                    continue;
                };
                // Commit-time compaction: reclaim update churn (dead spans +
                // in-span slack) once it reaches half the arena. Steady-state
                // waste stays bounded at 2x live payload — still below the C
                // engine's realloc churn — without recopying every block on
                // each commit.
                let waste = block.dead() as usize + block.slack() as usize;
                if waste * 2 >= block.arena().len() && block.arena().len() > COMPACT_MIN_ARENA {
                    block.compact();
                }
                // SPIKE VA change 2: a full block is shrunk to exact capacities (one
                // reallocation; the slots region is fixed).
                if block.slots().len() == BLOCK_CAP {
                    let h = block.hdr();
                    let (al, hl) = (h.arena_len as usize, h.heap_len as usize);
                    if al != h.arena_cap as usize || hl != h.heap_cap as usize {
                        block.relayout(al, hl);
                    }
                }
                block.hdr_mut().heap_free.shrink_to_fit();
            }
        }
    }

    fn remove(
        &mut self,
        entity_id: u64,
    ) {
        let (block_idx, slot_idx) = Self::locate(entity_id);
        // Check occupancy before make_mut so clearing an already-empty slot
        // doesn't deep-copy a shared block.
        if self
            .block(block_idx)
            .is_some_and(|block| block.slots().get(slot_idx).is_some_and(|slot| slot.cap != 0))
        {
            let block = self.block_mut(block_idx);
            block.free_span(slot_idx);
            block.maybe_compact();
        }
    }

    /// Bytes the store has allocated that are *not* attributable to a live
    /// entity: the directory, the slot tables, and the reserved-but-unused parts
    /// of each block's arena and heap.
    ///
    /// Complements [`SpanRef::heap_bytes`], which covers the live payload. Every
    /// allocated byte falls in exactly one of the two, so a caller that adds the
    /// sampled per-entity estimate to this figure accounts for the whole store
    /// without double counting.
    ///
    /// Each directory level is counted exactly once: the root vector's own
    /// storage holds the page pointers, and a `DirPage`'s size already includes
    /// its block pointers — so only the *pointed-to* allocation (plus its `Arc`
    /// header) is added per level, never the pointer again.
    fn structural_memory_usage(&self) -> usize {
        // An `Arc` allocation carries strong + weak refcounts ahead of its value.
        const ARC_HDR: usize = 2 * std::mem::size_of::<usize>();
        let mut total = self.root.capacity() * std::mem::size_of::<Option<Arc<DirPage>>>();
        for page in self.root.iter().flatten() {
            total += ARC_HDR + std::mem::size_of::<DirPage>();
            for block in page.blocks.iter().flatten() {
                // `dead` (abandoned spans) and `slack` (reserved tail of a live
                // span) are allocated but referenced by no live entry, so they
                // belong here rather than in the per-entity payload; the same
                // holds for recycled heap holes and spare capacity.
                // SPIKE VA change 2: the block is one allocation (header, slots, entries, values).
                let live_arena = block.arena().len() - block.dead() as usize - block.slack() as usize;
                let live_heap = block.heap().len() - block.heap_free().len();
                total += block.alloc_bytes()
                    - live_arena * std::mem::size_of::<PackedAttr>()
                    - live_heap * std::mem::size_of::<Value>()
                    + block.hdr().heap_free.capacity() * std::mem::size_of::<u32>();
            }
        }
        total
    }
}

// ============================================================================
// AttributeStore
// ============================================================================

/// Attribute storage for graph entities, keyed by entity id.
///
/// A copy-on-write [`DataBlock`] of per-entity spans; a slot miss means the entity
/// has no attributes.
///
/// **Deliberately does not own an attribute-name table.** The name → id dictionary
/// lives once on [`crate::graph::graph::Graph`] and is passed to the methods that
/// need it, so the node and relationship stores share one id space — the same shape
/// as C, where `GraphContext` holds one `attributes` array for two `DataBlock`s.
/// A table per store numbered the same name differently for nodes and relationships,
/// and since a bare id travels on the wire in `GRAPH.EFFECT`, an RDB-seeded replica
/// resolved it against different numbering and wrote to the wrong attribute (#2457).
#[derive(Clone)]
pub struct AttributeStore {
    /// Block-allocated per-entity attribute spans (COW across MVCC versions).
    data: DataBlock,
    /// SPIKE VE1: (attribute, its vector store), one per vecf32 attribute seen while `ve1_live`.
    /// Cloned with the store, so a new version shares every node until a write copies its path.
    ve1: Vec<(u16, VecStore2)>,
    /// SPIKE VE1: whether this store keeps vector stores ([`ve1_on`] at creation).
    ve1_live: bool,
}

impl Default for AttributeStore {
    fn default() -> Self {
        Self {
            data: DataBlock::default(),
            ve1: Vec::new(),
            ve1_live: ve1_on(),
        }
    }
}

impl AttributeStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// SPIKE VE1: a store that keeps vector stores whatever the switch says (tests).
    #[must_use]
    pub fn ve1_new() -> Self {
        Self {
            ve1_live: true,
            ..Self::default()
        }
    }

    /// SPIKE VE1: the vector store of `attr`, when this store keeps one.
    #[inline]
    #[must_use]
    pub fn ve1_store(
        &self,
        attr: u16,
    ) -> Option<&VecStore2> {
        if self.ve1.is_empty() {
            return None;
        }
        self.ve1.iter().find(|(a, _)| *a == attr).map(|(_, s)| s)
    }

    /// SPIKE VE1: every vector store's attribute and structure (the vectors not included).
    #[must_use]
    pub fn ve1_bytes(&self) -> Vec<(u16, crate::index::falkordb::vector::vs2::Bytes)> {
        self.ve1.iter().map(|(a, s)| (*a, s.bytes())).collect()
    }

    /// SPIKE VE1: a vector store for `attr` once it is given a vecf32, while `ve1_live`.
    #[inline]
    fn ve1_note(
        &mut self,
        attr: u16,
        v: &Value,
    ) {
        if let Value::VecF32(x) = v
            && self.ve1_live
            && !self.ve1.iter().any(|(a, _)| *a == attr)
        {
            self.ve1.push((attr, VecStore2::new(x.len())));
        }
    }

    /// SPIKE VE1: make every vector store agree with the attribute spans on `key`: the span's
    /// vector (same allocation, one more count) when it has one of the store's dimension,
    /// absent otherwise.
    #[inline]
    fn ve1_sync(
        &mut self,
        key: u64,
    ) {
        if self.ve1.is_empty() {
            return;
        }
        let bug = VE1_BUG.load(AtomicOrdering::Relaxed);
        let data = &self.data;
        for (attr, s) in &mut self.ve1 {
            let held = s.get(key).map(<[f32]>::as_ptr);
            match vec_value_in(data, key, *attr) {
                Some(v) if v.len() == s.d => {
                    if held != Some(v.as_ptr()) && !(bug == 1 && held.is_some()) {
                        s.set(key, v.clone());
                    }
                }
                _ => {
                    if held.is_some() && bug != 2 {
                        s.remove(key);
                    }
                }
            }
        }
    }

    /// Cheap snapshot clone for a new MVCC version: one root `Arc` bump, which
    /// shares every directory page and block until a write path-copies one.
    #[must_use]
    pub fn new_version(&self) -> Self {
        self.clone()
    }

    /// Reclaim arena growth slop on exclusively-owned blocks. Call at commit.
    pub fn trim(&mut self) {
        self.data.trim();
    }

    // ---- read path --------------------------------------------------------

    #[must_use]
    pub fn get_attr_by_idx(
        &self,
        key: u64,
        attr_idx: u16,
    ) -> Option<Value> {
        self.data.get(key)?.get(attr_idx)
    }

    /// SPIKE P0 (#4030): the `vecf32` value of `attr_idx` on entity `key`, borrowed from the
    /// store (no `Value` clone, no `Arc` bump): the native vector index keeps no copy of its
    /// vectors and reads them through this.
    #[inline]
    #[must_use]
    pub fn vec_f32(
        &self,
        key: u64,
        attr_idx: u16,
    ) -> Option<&[f32]> {
        // SPIKE VE1: through the vector store when this store keeps one for `attr_idx`.
        if let Some(s) = self.ve1_store(attr_idx) {
            return s.get(key);
        }
        self.vec_f32_data(key, attr_idx)
    }

    /// SPIKE VE1: [`Self::vec_f32`] from the attribute spans, never the vector store.
    #[inline]
    #[must_use]
    pub fn vec_f32_data(
        &self,
        key: u64,
        attr_idx: u16,
    ) -> Option<&[f32]> {
        let span = self.data.get(key)?;
        let entries = span.entries();
        let pos = entries.binary_search_by_key(&attr_idx, |a| a.id).ok()?;
        let attr = &entries[pos];
        if attr.tag != Tag::Heap {
            return None;
        }
        match &span.block.heap()[attr.heap_index()] {
            Value::VecF32(v) => Some(&v[..]),
            _ => None,
        }
    }

    /// SPIKE VA change 2: the store chain to each key's `Value` by computed addresses (block
    /// pointer from the directory; slot at a fixed offset, prefetched with the header line;
    /// entries at a fixed offset; the `Value` after the entries, at an offset from the header's
    /// `arena_cap`). `lim(stage)` is how many of `keys` go through stage 1 (block, slot and
    /// header prefetch), 2 (slot read, entries prefetch) and 3 (entry search, `Value` prefetch);
    /// `hv[i]` is the `Value` of `keys[i]` under `attr_idx` (stage 3 only), or null.
    #[inline(always)]
    fn chain_to_values<const MAX: usize>(
        &self,
        keys: &[u64],
        lim: impl Fn(u8) -> usize,
        attr_idx: u16,
        hv: &mut [*const Value; MAX],
    ) {
        let mut blk = [std::ptr::null::<u8>(); MAX];
        let mut si = [0usize; MAX];
        for i in 0..lim(1) {
            let (bi, slot) = DataBlock::locate(keys[i]);
            si[i] = slot;
            blk[i] = self.data.block(bi).map_or(std::ptr::null(), Block::raw);
            if !blk[i].is_null() {
                prefetch(blk[i]);
                prefetch(blk[i].wrapping_add(BLOCK_SLOTS_OFF + slot * size_of::<Slot>()));
            }
        }
        let mut off = [0usize; MAX];
        let mut len = [0usize; MAX];
        for i in 0..lim(2) {
            if blk[i].is_null() {
                continue;
            }
            // SAFETY: a live block's header; slots below `slots_len` are initialised.
            let h = unsafe { &*blk[i].cast::<BlockHeader>() };
            if si[i] >= h.slots_len as usize {
                blk[i] = std::ptr::null();
                continue;
            }
            let slot = unsafe { *blk[i].add(BLOCK_SLOTS_OFF).cast::<Slot>().add(si[i]) };
            if slot.cap == 0 {
                blk[i] = std::ptr::null();
                continue;
            }
            off[i] = slot.offset as usize;
            len[i] = slot.len as usize;
            prefetch(blk[i].wrapping_add(BLOCK_ENTRIES_OFF + off[i] * size_of::<PackedAttr>()));
        }
        for i in 0..lim(3) {
            hv[i] = std::ptr::null();
            if blk[i].is_null() {
                continue;
            }
            // SAFETY: a live span's entries, inside the entries region.
            let entries = unsafe {
                std::slice::from_raw_parts(blk[i].add(BLOCK_ENTRIES_OFF).cast::<PackedAttr>().add(off[i]), len[i])
            };
            if let Ok(pos) = entries.binary_search_by_key(&attr_idx, |a| a.id)
                && entries[pos].tag == Tag::Heap
            {
                let h = unsafe { &*blk[i].cast::<BlockHeader>() };
                hv[i] = blk[i]
                    .wrapping_add(block_heap_off(h.arena_cap as usize))
                    .cast::<Value>()
                    .wrapping_add(entries[pos].heap_index());
                prefetch(hv[i].cast());
            }
        }
    }

    /// SPIKE K1 (#4030): staged prefetch of the `vecf32` data of up to 32 keys (block, slot, arena,
    /// heap, `Arc`, data, one stage over the whole batch at a time). `out[i]` is the data pointer
    /// of `keys[i]`, or null when the key has no vector of length `d` under `attr_idx`. The
    /// pointers live as long as the `&self` borrow.
    #[inline]
    pub fn vec_f32_staged(
        &self,
        keys: &[u64],
        attr_idx: u16,
        d: usize,
        out: &mut [*const f32; 32],
    ) {
        let n = keys.len();
        debug_assert!(n <= 32);
        // SPIKE VE1: VS2's two-stage read (directories, leaf slot prefetched; pointer, data lines
        // prefetched) when this store keeps a vector store for `attr_idx`.
        if let Some(s) = self.ve1_store(attr_idx) {
            if s.d == d {
                s.staged(keys, out);
            } else {
                out[..n].fill(std::ptr::null());
            }
            return;
        }
        let mut hv = [std::ptr::null::<Value>(); 32];
        self.chain_to_values(keys, |_| n, attr_idx, &mut hv);
        // SPIKE VA change 1: the `Value` holds the data pointer and the length, so there is no
        // `Arc` stage and no header read: prefetch the data lines straight from it.
        for i in 0..n {
            out[i] = std::ptr::null();
            if !hv[i].is_null()
                && let Value::VecF32(v) = unsafe { &*hv[i] }
                && v.len() == d
            {
                let p = v.as_ptr();
                out[i] = p;
                prefetch_lines(p.cast(), d * 4);
            }
        }
    }

    /// SPIKE G2 (#4030), CONTROL ONLY: the store chain of [`Self::vec_f32_staged`] (block, slot,
    /// attribute list, heap `Value`, `Arc`), stopping before the vector's header and data lines:
    /// `out[i]` is non-null (a dummy) when `keys[i]` has a `vecf32` under `attr_idx`. Used by
    /// G2's b2 control to walk the chain while the data comes from a flat copy.
    #[inline]
    pub fn vec_f32_chain_only(
        &self,
        keys: &[u64],
        attr_idx: u16,
        out: &mut [*const f32; 32],
    ) {
        let n = keys.len();
        let mut hv = [std::ptr::null::<Value>(); 32];
        self.chain_to_values(keys, |_| n, attr_idx, &mut hv);
        // SPIKE VA change 1: no `Arc` stage; the chain's last load is the `Value` (its data
        // pointer), read here, not its target.
        for i in 0..n {
            out[i] = std::ptr::null();
            if !hv[i].is_null()
                && let Value::VecF32(v) = unsafe { &*hv[i] }
                && !std::hint::black_box(v.as_ptr()).is_null()
            {
                out[i] = std::ptr::NonNull::<f32>::dangling().as_ptr();
            }
        }
    }

    /// SPIKE P1 (#4030): [`Self::vec_f32_staged`] for `keys` (up to 32), with `ahead` (up to 64
    /// keys of the next expansion's neighbours) walked alongside through the first `depth` stages:
    /// 1 block, 2 slot, 3 attribute list, 4 heap `Value`, 5 `Arc`, 6 the data's first line, 7 all
    /// of the data. Each stage prefetches both sets before the next stage reads, so the `ahead`
    /// misses overlap the current batch's. Only `keys` get an output pointer.
    #[inline]
    pub fn vec_f32_staged_ahead(
        &self,
        keys: &[u64],
        ahead: &[u64],
        depth: u8,
        attr_idx: u16,
        dim: usize,
        out: &mut [*const f32; 32],
    ) {
        const MAX: usize = 96;
        let cur = keys.len();
        debug_assert!(cur <= 32);
        // SPIKE VE1: through the vector store: `ahead`'s leaf slots prefetched (depth 2 and up),
        // then `keys` by the two-stage read.
        if let Some(s) = self.ve1_store(attr_idx) {
            if depth >= 2 {
                s.prefetch_slots(&ahead[..ahead.len().min(MAX - cur)]);
            }
            if s.d == dim {
                s.staged(keys, out);
            } else {
                out[..cur].fill(std::ptr::null());
            }
            return;
        }
        let total = cur + ahead.len().min(MAX - cur);
        let mut all = [0u64; MAX];
        all[..cur].copy_from_slice(keys);
        all[cur..total].copy_from_slice(&ahead[..total - cur]);
        let lim = |stage: u8| if depth >= stage { total } else { cur };
        // SPIKE VA change 2: stages 1-2 (block, slot) are one computed step; 3 the attribute
        // list; 4 the `Value`.
        let mut hv = [std::ptr::null::<Value>(); MAX];
        self.chain_to_values(&all[..total], |stage| match stage {
            1 => lim(2),
            2 => lim(3),
            _ => lim(4),
        }, attr_idx, &mut hv);
        // SPIKE VA change 1: no `Arc` stage (stage 5 is gone; depth 5 now acts as depth 4): the
        // `Value` holds the data pointer and the length.
        out[..cur].fill(std::ptr::null());
        for i in 0..lim(6) {
            if hv[i].is_null() {
                continue;
            }
            let Value::VecF32(v) = (unsafe { &*hv[i] }) else {
                continue;
            };
            if v.len() != dim {
                continue;
            }
            let ptr = v.as_ptr();
            if i < cur {
                out[i] = ptr;
            }
            // The current batch and depth 7: every line of the data; depth 6: the first line.
            let bytes = if i < cur || depth >= 7 { dim * 4 } else { 1 };
            prefetch_lines(ptr.cast(), bytes);
        }
    }

    /// Batch variant of `get_attr_by_idx` for a list of keys with the same
    /// `attr_idx`. Pushes one `Value` per key into `out`, substituting
    /// `default` for missing entries.
    pub fn get_attrs_by_idx_batch_into(
        &self,
        keys: &[u64],
        attr_idx: u16,
        default: &Value,
        out: &mut Vec<Value>,
    ) {
        out.reserve(keys.len());
        for &key in keys {
            let value = self.data.get(key).and_then(|span| span.get(attr_idx));
            out.push(value.unwrap_or_else(|| default.clone()));
        }
    }

    #[must_use]
    pub fn has_attributes(
        &self,
        key: u64,
    ) -> bool {
        self.data.get(key).is_some()
    }

    /// Number of attributes stored for an entity (0 if none).
    #[must_use]
    pub fn attr_count(
        &self,
        key: u64,
    ) -> usize {
        self.data.get(key).map_or(0, SpanRef::len)
    }

    /// Estimated heap bytes of one entity's attribute set (0 if none).
    #[must_use]
    pub fn entity_memory_usage(
        &self,
        key: u64,
    ) -> usize {
        self.data.get(key).map_or(0, SpanRef::heap_bytes)
    }

    /// The attribute ids an entity carries.
    ///
    /// Reads only the span's ids, so it stays cheaper than [`Self::get_all_attrs_by_id`]
    /// when the values are not wanted.
    pub fn get_attr_ids(
        &self,
        key: u64,
    ) -> impl Iterator<Item = u16> + '_ {
        self.data
            .get(key)
            .into_iter()
            .flat_map(|span| span.entries().iter().map(|attr| attr.id))
    }

    pub fn get_all_attrs_by_id(
        &self,
        key: u64,
    ) -> impl Iterator<Item = (u16, Value)> + '_ {
        self.data.get(key).into_iter().flat_map(SpanRef::iter)
    }

    // ---- write path --------------------------------------------------------

    /// Remove all attributes for the given entities (applied immediately).
    pub fn remove_all(
        &mut self,
        keys: &RoaringTreemap,
    ) {
        for key in keys {
            self.data.remove(key);
            self.ve1_sync(key);
        }
    }

    /// Insert attributes laid out row-major, as the wire carries them.
    ///
    /// [`Self::insert_attrs`] takes a map only to flatten it back into a
    /// `Vec` and sort that by id — work the effects path has already done,
    /// because a record's ids arrive ascending by contract. Building the map
    /// first costs one heap allocation per entity for a `Vec` of two or three
    /// pairs, plus the hash inserts and the sort, to say what `ids`,
    /// `attr_ids` and a flat row-major slice already say.
    ///
    /// `attr_ids` must be ascending: it is a record's attribute set, which is
    /// built from an already-sorted vector.
    pub fn insert_attrs_rows(
        &mut self,
        ids: &[u64],
        attr_ids: &[u16],
        rows: &[Value],
    ) -> Result<(usize, usize), String> {
        debug_assert!(
            attr_ids.windows(2).all(|w| w[0] < w[1]),
            "the attribute set must be ascending"
        );
        let width = attr_ids.len();
        debug_assert_eq!(rows.len(), ids.len() * width, "rows must be count x width");

        let mut nremoved = 0;
        let mut nset = 0;
        let mut scratch: Vec<PackedAttr> = Vec::new();

        for (row, &id) in ids.iter().enumerate() {
            // The row is handed over where it lies. `attr_ids` is the record's
            // and shared by every row; the values are the row's slice of the
            // block. Building `(id, value)` pairs from them cloned every
            // `Value` in the record — `count x width` clones to say what the
            // two slices already said, since `merge_span` clones again at the
            // point it stores.
            //
            // Nulls are passed through, not filtered. FalkorDB never *stores* a
            // null, so a null in a row means "remove this attribute" — and
            // `merge_span` is what performs the removal, including a fast path
            // for a span where every value is null. Stripping them here would
            // turn `SET n.x = NULL` into a no-op.
            let updates = RowUpdates {
                ids: attr_ids,
                values: &rows[row * width..(row + 1) * width],
            };
            let (r, s) = self.data.merge_span(id, &updates, &mut scratch);
            nremoved += r;
            nset += s;
            // SPIKE VE1
            if self.ve1_live {
                for (j, &a) in attr_ids.iter().enumerate() {
                    self.ve1_note(a, &rows[row * width + j]);
                }
                self.ve1_sync(id);
            }
        }
        Ok((nremoved, nset))
    }

    /// Batch insert/update multiple attributes for entities.
    ///
    /// Returns `(nremoved, nset)`: the number of attributes *replaced* and
    /// the number of non-null attributes *set*.
    ///
    /// Takes a map because that is what accumulates one `SET` at a time on the
    /// write path. A caller that already has its entities in id order, with the
    /// attribute set stated once, wants [`Self::insert_attrs_rows`] instead.
    pub fn insert_attrs(
        &mut self,
        attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    ) -> Result<(usize, usize), String> {
        let mut nremoved = 0;
        let mut nset = 0;

        // Reusable span snapshot buffer to avoid per-entity allocation.
        let mut scratch: Vec<PackedAttr> = Vec::new();

        // Apply in entity-id order: spans are laid out in id order, so this
        // turns the hash map's random arena access into a sequential sweep.
        // Empty pending maps are skipped: no entries to write, no nulls to
        // remove (matches C's NULL AttributeSet behaviour).
        let mut items: Vec<(u64, &Vec<(u16, Value)>)> = attrs
            .iter()
            .filter(|(_, entity_attrs)| !entity_attrs.is_empty())
            .map(|(key, entity_attrs)| (*key, entity_attrs))
            .collect();
        items.sort_unstable_by_key(|&(key, _)| key);

        for (key, entity_attrs) in items {
            let (r, s) = self
                .data
                .merge_span(key, &entity_attrs.as_slice(), &mut scratch);
            nremoved += r;
            nset += s;
            // SPIKE VE1
            if self.ve1_live {
                for (a, v) in entity_attrs {
                    self.ve1_note(*a, v);
                }
                self.ve1_sync(key);
            }
        }

        Ok((nremoved, nset))
    }

    /// Bulk import attributes for entities known to be new (no prior state).
    ///
    /// Input values are attribute-id-resolved and sorted by id; null values
    /// are skipped. Returns the number of non-null attributes imported.
    pub fn import_attrs(
        &mut self,
        attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    ) -> usize {
        let mut nset = 0;
        // Reusable scratch, drained into the arena per entity.
        let mut scratch: Vec<(u16, Value)> = Vec::new();
        for (key, entity_attrs) in attrs {
            scratch.clear();
            scratch.extend(
                entity_attrs
                    .iter()
                    .filter(|(_, value)| !matches!(value, Value::Null))
                    .cloned(),
            );
            // Skip empty entities to avoid per-entity slot overhead (matches
            // C's NULL AttributeSet behaviour for prop-less entities).
            if scratch.is_empty() {
                continue;
            }
            nset += scratch.len();
            // SPIKE VE1
            if self.ve1_live {
                for (a, v) in &scratch {
                    self.ve1_note(*a, v);
                }
            }
            self.data.set_span(*key, &mut scratch);
            self.ve1_sync(*key);
        }
        nset
    }

    /// Import pre-resolved attribute data directly.
    /// Skips name resolution and OrderMap construction; used by bulk insert.
    ///
    /// The ids come straight from a client-supplied header, so they are brought to
    /// the span invariant here — unique and real — as the RDB decoder does with its
    /// `attr_limit` check: a column the dictionary refused to mint
    /// ([`ATTRIBUTE_ID_NONE`]) is dropped, and of a repeated id the first column is
    /// kept (the sort is stable). Otherwise a header naming more attributes than the
    /// id space holds builds a span longer than `Slot::len` (a `u16`) can count:
    /// 65,536 entries stored `len = 0` and the entity silently lost every property
    /// (#2539).
    pub fn import_attrs_resolved(
        &mut self,
        data: &mut Vec<(u64, Vec<(u16, Value)>)>,
    ) -> usize {
        let mut nset = 0;
        for (entity_id, mut entries) in data.drain(..) {
            entries.sort_by_key(|(idx, _)| *idx);
            entries.dedup_by_key(|(idx, _)| *idx);
            if entries
                .last()
                .is_some_and(|(idx, _)| *idx == ATTRIBUTE_ID_NONE)
            {
                entries.pop();
            }
            if entries.is_empty() {
                continue;
            }
            nset += entries.len();
            // SPIKE VE1
            if self.ve1_live {
                for (a, v) in &entries {
                    self.ve1_note(*a, v);
                }
            }
            self.data.set_span(entity_id, &mut entries);
            self.ve1_sync(entity_id);
        }
        nset
    }

    /// Allocated bytes not attributable to any live entity — see
    /// [`DataBlock::structural_memory_usage`].
    #[must_use]
    pub fn structural_memory_usage(&self) -> usize {
        self.data.structural_memory_usage()
    }

    // ---- serialization -----------------------------------------------------

    /// Encode a range of entities.
    ///
    /// Ids are written as they are stored: the graph has one attribute dictionary, so a
    /// span's id is already the id the RDB means. This used to build a local → global
    /// remap per call, which only existed because each store numbered names itself.
    pub fn encode_with_range(
        &self,
        w: &mut dyn Writer,
        deleted: &RoaringTreemap,
        max_id: u64,
        count: u64,
        offset: u64,
    ) {
        if count == 0 {
            return;
        }
        // Seek straight to the `offset`-th live id. Walking from id 0 and skipping
        // `offset` live ids one by one made a multi-key save quadratic: each of the
        // ~N / VKEY_MAX_ENTITY_COUNT virtual keys re-walked every id before its
        // slice, which for a 117M-edge graph was ~90% of a 90 s SAVE.
        let Some(start) = nth_live_id(deleted, max_id, offset) else {
            return;
        };

        // Deleted ids are visited in order alongside the id walk, rather than
        // probed with `contains` for every id.
        let mut deleted_iter = deleted.iter();
        deleted_iter.advance_to(start);
        let mut next_deleted = deleted_iter.next();

        let mut encoded = 0u64;
        for id in start..=max_id {
            if next_deleted == Some(id) {
                next_deleted = deleted_iter.next();
                continue;
            }

            w.write_unsigned(id);

            let span = self.data.get(id);
            w.write_unsigned(span.map_or(0, |s| s.len() as u64));

            if let Some(span) = span {
                for (attr_id, value) in span.iter() {
                    w.write_unsigned(u64::from(attr_id));
                    value.encode(w);
                }
            }

            encoded += 1;
            if encoded >= count {
                break;
            }
        }
    }
}

/// The `n`-th (0-based) id in `0..=max_id` that is not in `deleted`, or `None`
/// when there are not that many.
///
/// The number of live ids in `0..=x` is `x + 1 - deleted.rank(x)`, which is
/// monotone in `x`, so the answer is the smallest `x` where it exceeds `n` —
/// found by binary search in `O(log max_id)` rank queries.
fn nth_live_id(
    deleted: &RoaringTreemap,
    max_id: u64,
    n: u64,
) -> Option<u64> {
    // `rank(x) <= x + 1`, so this neither underflows nor overflows in u128.
    let live_through = |x: u64| u128::from(x) + 1 - u128::from(deleted.rank(x));
    let n128 = u128::from(n);
    if live_through(max_id) <= n128 {
        return None;
    }
    let (mut lo, mut hi) = (n, max_id);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if live_through(mid) > n128 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

impl Decode<19> for AttributeStore {
    fn decode(_r: &mut dyn Reader) -> Result<Self, String> {
        unimplemented!("use decode_with_count for AttributeStore")
    }

    /// Decode `count` entity spans, dropping any attribute whose id is not in the
    /// graph's dictionary.
    ///
    /// `attr_limit` is that dictionary's length. Ids at or above it name nothing,
    /// and storing one reads back as a silently absent attribute rather than an
    /// error, so they are dropped here.
    fn decode_with_count(
        &mut self,
        r: &mut dyn Reader,
        count: u64,
        attr_limit: usize,
    ) -> Result<(), String> {
        for _ in 0..count {
            let entity_id = r.read_unsigned()?;
            let attr_count = r.read_unsigned()?;

            let mut entries: Vec<(u16, Value)> = Vec::with_capacity(attr_count as usize);
            for _ in 0..attr_count {
                // Narrow with `try_from`, not `as`: the id is a u64 on the wire, and
                // truncating first would turn an encoded 65_536 into 0, which then
                // passes any nonempty `attr_limit` and lands on attribute 0.
                let attr_id = u16::try_from(r.read_unsigned()?).ok();
                // Read the value even when the id is unusable — the reader has to
                // advance past it either way, or the rest of the stream desyncs.
                let value = Value::decode(r)?;

                // `attr_limit` is capped at `MAX_ATTRIBUTES`, so this also rejects
                // `ATTRIBUTE_ID_NONE` without testing for it separately.
                if let Some(attr_id) = attr_id
                    && (attr_id as usize) < attr_limit
                    && !matches!(value, Value::Null)
                {
                    entries.push((attr_id, value));
                }
            }

            if !entries.is_empty() {
                entries.sort_by_key(|(idx, _)| *idx);
                // SPIKE VE1
                if self.ve1_live {
                    for (a, v) in &entries {
                        self.ve1_note(*a, v);
                    }
                }
                self.data.set_span(entity_id, &mut entries);
                self.ve1_sync(entity_id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::schema::NameList;
    use crate::runtime::value::F32Vector;

    fn name(s: &str) -> ArcStr {
        ArcStr::from(s)
    }

    /// A store paired with the attribute dictionary that now lives on `Graph`.
    ///
    /// These tests exercise span storage — copy-on-write, compaction, snapshot isolation
    /// across versions — not where the dictionary lives, so pairing the two here keeps
    /// them in their original shape. `Deref` forwards everything that does not need the
    /// dictionary; the handful of methods that do are shadowed below.
    #[derive(Clone)]
    struct TestStore {
        names: AttrNameMap,
        store: AttributeStore,
    }

    impl TestStore {
        fn new() -> Self {
            Self {
                names: AttrNameMap::PropertyKeys(NameList::default()),
                store: AttributeStore::new(),
            }
        }

        /// Clones the dictionary alongside the store, which is what `Graph::new_version`
        /// does — so snapshot-isolation tests still see a version's own name table.
        fn new_version(&self) -> Self {
            Self {
                names: self.names.clone(),
                store: self.store.new_version(),
            }
        }

        fn get_or_create_attr_id(
            &mut self,
            attr: &ArcStr,
        ) -> u16 {
            self.names.get_or_create(attr)
        }

        fn get_attr_id(
            &self,
            attr: &ArcStr,
        ) -> Option<usize> {
            self.names.get_index_of(attr)
        }

        fn get_attr(
            &self,
            key: u64,
            attr: &ArcStr,
        ) -> Option<Value> {
            let idx = self.names.get_index_of(attr)? as u16;
            self.store.get_attr_by_idx(key, idx)
        }

        fn get_all_attrs(
            &self,
            key: u64,
        ) -> impl Iterator<Item = (ArcStr, Value)> + '_ {
            self.store
                .get_all_attrs_by_id(key)
                .filter_map(|(id, value)| self.names.get(id as usize).map(|n| (n.clone(), value)))
                .collect::<Vec<_>>()
                .into_iter()
        }
    }

    impl std::ops::Deref for TestStore {
        type Target = AttributeStore;

        fn deref(&self) -> &AttributeStore {
            &self.store
        }
    }

    impl std::ops::DerefMut for TestStore {
        fn deref_mut(&mut self) -> &mut AttributeStore {
            &mut self.store
        }
    }

    fn store_with(entries: &[(u64, &[(&str, Value)])]) -> TestStore {
        let mut store = TestStore::new();
        let mut attrs: FxHashMap<u64, Vec<(u16, Value)>> = FxHashMap::default();
        for (id, pairs) in entries {
            let mut vec: Vec<(u16, Value)> = pairs
                .iter()
                .map(|(attr, value)| (store.get_or_create_attr_id(&name(attr)), value.clone()))
                .collect();
            vec.sort_unstable_by_key(|(k, _)| *k);
            attrs.insert(*id, vec);
        }
        store.insert_attrs(&attrs).unwrap();
        store
    }

    #[test]
    fn layout_matches_c() {
        assert_eq!(std::mem::size_of::<Slot>(), 8);
        assert_eq!(std::mem::size_of::<PackedAttr>(), 12);
    }

    #[test]
    fn packed_round_trip_all_storable_variants() {
        use crate::runtime::value::Point;
        let values = vec![
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(i64::MIN),
            Value::Int(-1),
            Value::Int(i64::MAX),
            Value::Float(-0.0),
            Value::Float(f64::NAN),
            Value::Float(f64::MAX),
            Value::Point(Point {
                latitude: 32.07,
                longitude: 34.78,
            }),
            Value::Datetime(-62_135_596_800),
            Value::Date(19_723),
            Value::Time(-1),
            Value::Duration(i64::MAX),
            Value::String(ArcStr::from("hello")),
            Value::List(Arc::new(
                [Value::Int(1), Value::String(ArcStr::from("x"))]
                    .into_iter()
                    .collect(),
            )),
            Value::VecF32(F32Vector::from_iter([1.0f32, -2.5].into_iter())),
        ];
        let mut store = TestStore::new();
        let pairs: Vec<(u16, Value)> = values
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, v)| {
                store.get_or_create_attr_id(&name(&format!("a{i:02}")));
                (i as u16, v)
            })
            .collect();
        let mut attrs = FxHashMap::default();
        attrs.insert(7u64, pairs.clone());
        store.insert_attrs(&attrs).unwrap();

        for (i, expected) in values.iter().enumerate() {
            let got = store.get_attr_by_idx(7, i as u16).unwrap();
            match (expected, &got) {
                // NaN != NaN under PartialEq; compare bit patterns.
                (Value::Float(a), Value::Float(b)) => assert_eq!(a.to_bits(), b.to_bits()),
                _ => assert_eq!(*expected, got),
            }
        }
        assert_eq!(store.get_attr_by_idx(7, values.len() as u16), None);

        let round_tripped: Vec<_> = store.get_all_attrs_by_id(7).collect();
        assert_eq!(round_tripped.len(), pairs.len());
        for ((ei, ev), (gi, gv)) in pairs.iter().zip(round_tripped.iter()) {
            assert_eq!(ei, gi);
            if let (Value::Float(a), Value::Float(b)) = (ev, gv) {
                assert_eq!(a.to_bits(), b.to_bits());
            } else {
                assert_eq!(ev, gv);
            }
        }
    }

    #[test]
    fn scalar_entity_memory_matches_c_layout() {
        // All-scalar entity: exactly 12 bytes per attribute, nothing else.
        let pairs: Vec<(&str, Value)> = vec![
            ("a", Value::Int(1)),
            ("b", Value::Int(2)),
            ("c", Value::Int(3)),
            ("d", Value::Int(4)),
        ];
        let store = store_with(&[(1, &pairs)]);
        assert_eq!(store.entity_memory_usage(1), 4 * 12);
        assert_eq!(store.entity_memory_usage(2), 0);
        assert_eq!(store.data.block(0).unwrap().heap().len(), 0);
    }

    #[test]
    fn mixed_scalar_and_heap_interleaved() {
        let s1 = Value::String(ArcStr::from("first"));
        let s2 = Value::String(ArcStr::from("second"));
        let store = store_with(&[(
            1,
            &[
                ("a", Value::Int(7)),
                ("b", s1.clone()),
                ("c", Value::Float(1.5)),
                ("d", s2.clone()),
            ],
        )]);
        assert_eq!(store.get_attr(1, &name("a")), Some(Value::Int(7)));
        assert_eq!(store.get_attr(1, &name("b")), Some(s1));
        assert_eq!(store.get_attr(1, &name("c")), Some(Value::Float(1.5)));
        assert_eq!(store.get_attr(1, &name("d")), Some(s2));
        assert_eq!(store.data.block(0).unwrap().heap().len(), 2);
    }

    #[test]
    fn heap_free_list_reuse_on_overwrite() {
        let mut store = store_with(&[(1, &[("s", Value::String(ArcStr::from("old")))])]);
        let s = store.get_or_create_attr_id(&name("s"));
        let mut attrs = FxHashMap::default();
        attrs.insert(1u64, vec![(s, Value::String(ArcStr::from("new")))]);
        store.insert_attrs(&attrs).unwrap();

        assert_eq!(
            store.get_attr(1, &name("s")),
            Some(Value::String(ArcStr::from("new")))
        );
        // The old string's heap slot must be recycled, not leaked.
        let block = store.data.block(0).unwrap();
        assert_eq!(block.heap().len(), 1);
        assert_eq!(block.heap_free(), [] as [u32; 0]);
    }

    #[test]
    fn compaction_reclaims_abandoned_spans() {
        let mut store = TestStore::new();
        for i in 0..200u16 {
            store.get_or_create_attr_id(&name(&format!("a{i:03}")));
        }
        // Grow one entity's attr set one attribute at a time: every write
        // relocates the span, abandoning the previous one.
        for k in 1..=100u16 {
            let pairs: Vec<(u16, Value)> = (0..k).map(|i| (i, Value::Int(i64::from(i)))).collect();
            let mut attrs = FxHashMap::default();
            attrs.insert(1u64, pairs);
            store.insert_attrs(&attrs).unwrap();
        }
        let block = store.data.block(0).unwrap();
        // Compaction must have run: dead entries bounded by live ones.
        assert!(
            block.dead() as usize * 2 <= block.arena().len() || block.arena().len() <= COMPACT_MIN_ARENA
        );
        // Values intact after compaction.
        for i in 0..100u16 {
            assert_eq!(
                store.get_attr_by_idx(1, i),
                Some(Value::Int(i64::from(i))),
                "attr {i}"
            );
        }
        assert_eq!(store.get_all_attrs_by_id(1).count(), 100);
    }

    #[test]
    fn insert_and_get() {
        let store = store_with(&[(3, &[("a", Value::Int(1)), ("b", Value::Int(2))])]);
        assert_eq!(store.get_attr(3, &name("a")), Some(Value::Int(1)));
        assert_eq!(store.get_attr(3, &name("b")), Some(Value::Int(2)));
        assert_eq!(store.get_attr(3, &name("c")), None);
        assert_eq!(store.get_attr(4, &name("a")), None);
        assert!(store.has_attributes(3));
        assert!(!store.has_attributes(4));
    }

    #[test]
    fn insert_counts_and_null_removal() {
        let mut store = store_with(&[(1, &[("a", Value::Int(1)), ("b", Value::Int(2))])]);

        // Overwrite `a`, remove `b` via null, add `c`.
        let a = store.get_or_create_attr_id(&name("a"));
        let b = store.get_or_create_attr_id(&name("b"));
        let c = store.get_or_create_attr_id(&name("c"));
        let mut vec = vec![(a, Value::Int(10)), (b, Value::Null), (c, Value::Int(3))];
        vec.sort_unstable_by_key(|(k, _)| *k);
        let mut attrs = FxHashMap::default();
        attrs.insert(1u64, vec);
        let (nremoved, nset) = store.insert_attrs(&attrs).unwrap();

        assert_eq!(nremoved, 2); // `a` replaced + `b` removed
        assert_eq!(nset, 2); // `a` and `c` set
        assert_eq!(store.get_attr(1, &name("a")), Some(Value::Int(10)));
        assert_eq!(store.get_attr(1, &name("b")), None);
        assert_eq!(store.get_attr(1, &name("c")), Some(Value::Int(3)));
    }

    #[test]
    fn snapshot_isolation_on_new_version() {
        let v1 = store_with(&[(1, &[("a", Value::Int(1))])]);
        let mut v2 = v1.new_version();

        // Mutate v2: overwrite entity 1 (in-place candidate!), add entity 2,
        // then delete entity 1's attrs. v1 must never observe any of it.
        let a = v2.get_or_create_attr_id(&name("a"));
        let vec = vec![(a, Value::Int(99))];
        let mut attrs = FxHashMap::default();
        attrs.insert(1u64, vec.clone());
        attrs.insert(2u64, vec);
        v2.insert_attrs(&attrs).unwrap();

        assert_eq!(v2.get_attr(1, &name("a")), Some(Value::Int(99)));
        assert_eq!(v2.get_attr(2, &name("a")), Some(Value::Int(99)));
        // v1 unchanged.
        assert_eq!(v1.get_attr(1, &name("a")), Some(Value::Int(1)));
        assert_eq!(v1.get_attr(2, &name("a")), None);

        let mut deleted = RoaringTreemap::new();
        deleted.insert(1);
        v2.remove_all(&deleted);
        assert!(!v2.has_attributes(1));
        assert_eq!(v1.get_attr(1, &name("a")), Some(Value::Int(1)));
    }

    #[test]
    fn snapshot_isolation_heap_values() {
        let v1 = store_with(&[(1, &[("s", Value::String(ArcStr::from("v1")))])]);
        let mut v2 = v1.new_version();

        let s = v2.get_or_create_attr_id(&name("s"));
        let mut attrs = FxHashMap::default();
        attrs.insert(1u64, vec![(s, Value::String(ArcStr::from("v2")))]);
        v2.insert_attrs(&attrs).unwrap();

        assert_eq!(
            v1.get_attr(1, &name("s")),
            Some(Value::String(ArcStr::from("v1")))
        );
        assert_eq!(
            v2.get_attr(1, &name("s")),
            Some(Value::String(ArcStr::from("v2")))
        );
    }

    #[test]
    fn remove_all_is_immediate() {
        let mut store = store_with(&[(5, &[("a", Value::Int(1))])]);
        let mut keys = RoaringTreemap::new();
        keys.insert(5);
        store.remove_all(&keys);
        assert_eq!(store.get_attr(5, &name("a")), None);
        assert!(!store.has_attributes(5));
        assert!(store.get_all_attrs(5).next().is_none());
    }

    #[test]
    fn remove_absent_slot_does_not_copy_block() {
        let mut store = store_with(&[(1, &[("a", Value::Int(1))])]);
        let block_before = store.data.block_arc(0).unwrap().clone();

        // Entity 2 shares block 0 but has no attributes; removing it must not
        // trigger a COW copy of the block.
        let mut keys = RoaringTreemap::new();
        keys.insert(2);
        // Also an id in a block that doesn't exist at all.
        keys.insert(BLOCK_CAP as u64 * 10);
        store.remove_all(&keys);

        assert!(Block::ptr_eq(&block_before, store.data.block_arc(0).unwrap()));
    }

    #[test]
    fn batch_get_with_default() {
        let store = store_with(&[(1, &[("a", Value::Int(1))]), (2, &[("b", Value::Int(2))])]);
        let idx = store.get_attr_id(&name("a")).unwrap() as u16;
        let mut out = Vec::new();
        store.get_attrs_by_idx_batch_into(&[1, 2, 3], idx, &Value::Null, &mut out);
        assert_eq!(out, vec![Value::Int(1), Value::Null, Value::Null]);
    }

    /// First id of block `block_idx` under the default grain.
    fn id_in_block(block_idx: u64) -> u64 {
        block_idx * BLOCK_CAP as u64
    }

    #[test]
    fn spans_directory_page_boundary() {
        // One directory page covers DIR_FANOUT blocks, so block DIR_FANOUT is the
        // first block of root[1] — the level the flat directory never had.
        let last_of_page0 = id_in_block(DIR_FANOUT as u64 - 1);
        let first_of_page1 = id_in_block(DIR_FANOUT as u64);
        let far_page = id_in_block(DIR_FANOUT as u64 * 5 + 2);

        let store = store_with(&[
            (last_of_page0, &[("a", Value::Int(1))]),
            (first_of_page1, &[("a", Value::Int(2))]),
            (far_page, &[("a", Value::Int(3))]),
        ]);

        // The ids really do land in distinct directory pages.
        assert!(store.data.root.len() > 5, "spans several directory pages");
        assert!(store.data.root[0].is_some() && store.data.root[1].is_some());

        assert_eq!(
            store.get_attr(last_of_page0, &name("a")),
            Some(Value::Int(1))
        );
        assert_eq!(
            store.get_attr(first_of_page1, &name("a")),
            Some(Value::Int(2))
        );
        assert_eq!(store.get_attr(far_page, &name("a")), Some(Value::Int(3)));
        // Neighbours across the boundary are independent.
        assert_eq!(store.get_attr(last_of_page0 + 1, &name("a")), None);
        assert_eq!(store.get_attr(first_of_page1 + 1, &name("a")), None);
        // A never-populated directory page reads as absent, not as a panic.
        assert_eq!(
            store.get_attr(id_in_block(DIR_FANOUT as u64 * 3), &name("a")),
            None
        );
    }

    #[test]
    fn write_shares_untouched_directory_pages() {
        let in_page0 = 1u64;
        let in_page1 = id_in_block(DIR_FANOUT as u64);
        let v1 = store_with(&[
            (in_page0, &[("a", Value::Int(1))]),
            (in_page1, &[("a", Value::Int(2))]),
        ]);
        let page1_before = Arc::clone(v1.data.root[1].as_ref().expect("page 1 present"));

        // Write only into directory page 0.
        let mut v2 = v1.new_version();
        let a = v2.get_or_create_attr_id(&name("a"));
        let mut attrs = FxHashMap::default();
        attrs.insert(in_page0, vec![(a, Value::Int(99))]);
        v2.insert_attrs(&attrs).unwrap();

        // Page 1 was not on the copied path: still the very same allocation.
        assert!(
            Arc::ptr_eq(
                &page1_before,
                v2.data.root[1].as_ref().expect("page 1 present")
            ),
            "untouched directory page must stay shared, not be copied"
        );
        // And the write is invisible to the older snapshot.
        assert_eq!(v2.get_attr(in_page0, &name("a")), Some(Value::Int(99)));
        assert_eq!(v1.get_attr(in_page0, &name("a")), Some(Value::Int(1)));
        assert_eq!(v2.get_attr(in_page1, &name("a")), Some(Value::Int(2)));
    }

    #[test]
    fn cross_block_ids() {
        let far_id = BLOCK_CAP as u64 * 3 + 7;
        let store = store_with(&[(far_id, &[("a", Value::Int(42))])]);
        assert_eq!(store.get_attr(far_id, &name("a")), Some(Value::Int(42)));
        assert_eq!(store.get_attr(far_id - 1, &name("a")), None);
    }

    // ── RDB id bounds ──
    //
    // The store no longer owns the attribute dictionary, so the id bound rides on
    // `Decode::decode_with_count` as a parameter. That seam is easy to leave open:
    // an earlier revision satisfied the trait by delegating with `usize::MAX`, which
    // silently disabled the check on the multi-key load path — every graph large
    // enough to be split across virtual keys. These pin both halves of it.

    /// Records the calls a [`Writer`] receives, so a stream can be replayed into a
    /// [`Reader`] without this test knowing how `Value` encodes itself.
    #[derive(Default)]
    struct Recorder {
        ops: Vec<Op>,
    }

    #[derive(Clone, Debug, PartialEq)]
    enum Op {
        Unsigned(u64),
        Signed(i64),
        Double(f64),
        Buffer(Vec<u8>),
    }

    impl Writer for Recorder {
        fn write_unsigned(
            &mut self,
            val: u64,
        ) {
            self.ops.push(Op::Unsigned(val));
        }
        fn write_signed(
            &mut self,
            val: i64,
        ) {
            self.ops.push(Op::Signed(val));
        }
        fn write_double(
            &mut self,
            val: f64,
        ) {
            self.ops.push(Op::Double(val));
        }
        fn write_buffer(
            &mut self,
            data: &[u8],
        ) {
            self.ops.push(Op::Buffer(data.to_vec()));
        }
    }

    struct Replay {
        ops: std::collections::VecDeque<Op>,
    }

    impl Replay {
        fn next(&mut self) -> Result<Op, String> {
            self.ops
                .pop_front()
                .ok_or_else(|| "replay: end".to_string())
        }
    }

    impl Reader for Replay {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            match self.next()? {
                Op::Unsigned(v) => Ok(v),
                _ => Err("replay: expected unsigned".to_string()),
            }
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            match self.next()? {
                Op::Signed(v) => Ok(v),
                _ => Err("replay: expected signed".to_string()),
            }
        }
        fn read_double(&mut self) -> Result<f64, String> {
            match self.next()? {
                Op::Double(v) => Ok(v),
                _ => Err("replay: expected double".to_string()),
            }
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            match self.next()? {
                Op::Buffer(v) => Ok(v),
                _ => Err("replay: expected buffer".to_string()),
            }
        }
    }

    /// One entity span carrying `(attr_id, value)` pairs, in the layout
    /// `decode_with_count` expects.
    fn span_stream(
        entity_id: u64,
        attrs: &[(u16, Value)],
    ) -> Replay {
        let widened: Vec<(u64, Value)> = attrs
            .iter()
            .map(|(id, v)| (u64::from(*id), v.clone()))
            .collect();
        raw_span_stream(entity_id, &widened)
    }

    /// As [`span_stream`], but ids are `u64` so a test can encode one that no
    /// `u16` can hold — which is exactly the malformed-RDB case the decoder has to
    /// reject rather than truncate.
    fn raw_span_stream(
        entity_id: u64,
        attrs: &[(u64, Value)],
    ) -> Replay {
        let mut rec = Recorder::default();
        rec.write_unsigned(entity_id);
        rec.write_unsigned(attrs.len() as u64);
        for (attr_id, value) in attrs {
            rec.write_unsigned(*attr_id);
            value.encode(&mut rec);
        }
        Replay {
            ops: rec.ops.into(),
        }
    }

    #[test]
    fn decode_with_count_rejects_ids_too_large_for_u16() {
        let mut store = AttributeStore::default();
        // 65_536 is 0 once truncated to u16, so a decoder that narrows before
        // bounds-checking stores this value on attribute 0 — clobbering an
        // unrelated, long-established property with whatever a malformed or
        // foreign RDB happened to carry.
        let mut r = raw_span_stream(
            7,
            &[
                (0, Value::Int(10)),
                (u64::from(u16::MAX) + 1, Value::Int(999)),
            ],
        );

        let mut dict = AttrNameMap::PropertyKeys(NameList::default());
        dict.insert(&ArcStr::from("a"));
        store.decode_with_count(&mut r, 1, dict.len()).unwrap();

        assert_eq!(
            store.get_attr_by_idx(7, 0),
            Some(Value::Int(10)),
            "attribute 0 must keep its own value"
        );
        // The truncated id would land on 0, so checking 0 alone cannot tell the two
        // apart if the decoder also happens to drop the good entry. Assert the
        // clobbering value appears nowhere in the span.
        assert_eq!(
            store.get_attr_by_idx(7, 0),
            Some(Value::Int(10)),
            "an id wider than u16 must be dropped, not narrowed onto attribute 0"
        );
    }

    #[test]
    fn resolved_import_never_overflows_the_slot_length() {
        // A bulk header with more names than the id space: every id is minted,
        // then the dictionary refuses the rest (ATTRIBUTE_ID_NONE), which used to
        // make 65,536 entries and store `len = 0` — every property lost.
        for extra in [1usize, 2, 70] {
            let mut entries: Vec<(u16, Value)> = (0..MAX_ATTRIBUTES)
                .map(|i| (i as u16, Value::Int(i as i64)))
                .collect();
            entries.extend((0..extra).map(|i| (ATTRIBUTE_ID_NONE, Value::Int(-(i as i64)))));
            let mut store = AttributeStore::default();
            let nset = store.import_attrs_resolved(&mut vec![(3, entries)]);
            assert_eq!(nset, MAX_ATTRIBUTES, "extra = {extra}");
            assert_eq!(store.get_all_attrs_by_id(3).count(), MAX_ATTRIBUTES);
            assert_eq!(store.get_attr_by_idx(3, 0), Some(Value::Int(0)));
            assert_eq!(
                store.get_attr_by_idx(3, (MAX_ATTRIBUTES - 1) as u16),
                Some(Value::Int((MAX_ATTRIBUTES - 1) as i64))
            );
        }

        // a repeated id keeps its first value and is stored once
        let mut store = AttributeStore::default();
        let entries = vec![(0, Value::Int(1)), (1, Value::Int(2)), (0, Value::Int(3))];
        assert_eq!(store.import_attrs_resolved(&mut vec![(0, entries)]), 2);
        assert_eq!(
            store.get_all_attrs_by_id(0).collect::<Vec<_>>(),
            vec![(0, Value::Int(1)), (1, Value::Int(2))]
        );
    }

    #[test]
    fn minting_stops_at_the_id_space_rather_than_wrapping() {
        // Fill the dictionary to capacity, then ask for one more name.
        let mut dict = AttrNameMap::PropertyKeys(NameList::default());
        for i in 0..MAX_ATTRIBUTES {
            dict.insert(&ArcStr::from(format!("a{i}")));
        }
        assert_eq!(dict.len(), MAX_ATTRIBUTES);

        let first = dict.get(0).cloned().expect("attribute 0 exists");
        let overflow = ArcStr::from("one_too_many");

        assert_eq!(
            dict.get_or_create(&overflow),
            ATTRIBUTE_ID_NONE,
            "a full dictionary must refuse to mint, as C's \
             GraphContext_FindOrAddAttribute does"
        );
        // What the cap prevents, in the order it would go wrong without it:
        // `len as u16` is ATTRIBUTE_ID_NONE at 65_535 entries — a real
        // name minted onto the reserved sentinel, which `decode_with_count` then
        // rejects on the wire — and 0 at 65_536, aliasing attribute 0 so that reads
        // of a long-established property return the new one's values. The guard
        // fires at the first of those; ablating it fails this test on the sentinel.
        assert_eq!(
            dict.get(0).cloned(),
            Some(first),
            "minting past capacity must not disturb an existing attribute"
        );
        assert_eq!(
            dict.get_index_of(&overflow),
            None,
            "the refused name must not be resolvable to any id"
        );

        dict.insert(&overflow);
        assert_eq!(
            dict.len(),
            MAX_ATTRIBUTES,
            "insert must also refuse rather than grow past the id space"
        );
    }

    #[test]
    fn decode_with_count_drops_ids_beyond_the_dictionary() {
        let mut store = AttributeStore::default();
        let mut r = span_stream(7, &[(0, Value::Int(10)), (5, Value::Int(20))]);

        // A dictionary holding a single name: id 0 is real, id 5 resolves to nothing.
        let mut dict = AttrNameMap::PropertyKeys(NameList::default());
        dict.insert(&ArcStr::from("a"));
        store.decode_with_count(&mut r, 1, dict.len()).unwrap();

        assert_eq!(
            store.get_attr_by_idx(7, 0),
            Some(Value::Int(10)),
            "an id inside the dictionary must be kept"
        );
        assert_eq!(
            dict.get(0).cloned(),
            Some(ArcStr::from("a")),
            "and that id must be the one the dictionary resolves to a name"
        );
        assert_eq!(
            store.get_attr_by_idx(7, 5),
            None,
            "an id past the end of the dictionary must be dropped, not stored: it \
             resolves to no name and would read back as a silently absent attribute"
        );
        assert_eq!(
            store.get_all_attrs_by_id(7).count(),
            1,
            "only the in-range attribute should have been stored"
        );
    }

    /// A store split across virtual keys is encoded one `(count, offset)` slice
    /// at a time. However the live ids are sliced — deleted ids at the start, in
    /// runs, at the end, slices wider than what is left — the slices must
    /// concatenate to exactly the walk over every live id in order.
    #[test]
    fn encode_slices_concatenate_to_the_full_walk() {
        let max_id = 60u64;
        let deleted: RoaringTreemap = [0u64, 1, 7, 8, 9, 23, 40, 59, 60].into_iter().collect();
        let mut store = AttributeStore::default();
        // Every third id has an attribute, so spans and empty entities interleave.
        let mut data: Vec<(u64, Vec<(u16, Value)>)> = (0..=max_id)
            .filter(|id| id % 3 == 0 && !deleted.contains(*id))
            .map(|id| (id, vec![(0, Value::Int(id as i64))]))
            .collect();
        store.import_attrs_resolved(&mut data);

        let mut expected = Recorder::default();
        let live: Vec<u64> = (0..=max_id).filter(|id| !deleted.contains(*id)).collect();
        for &id in &live {
            expected.write_unsigned(id);
            if id % 3 == 0 {
                expected.write_unsigned(1);
                expected.write_unsigned(0);
                Value::Int(id as i64).encode(&mut expected);
            } else {
                expected.write_unsigned(0);
            }
        }

        let total = live.len() as u64;
        for slice in [1u64, 2, 5, 13, total, total + 7] {
            let mut got = Recorder::default();
            let mut offset = 0;
            while offset < total {
                let count = slice.min(total - offset);
                store.encode_with_range(&mut got, &deleted, max_id, count, offset);
                offset += count;
            }
            assert_eq!(got.ops, expected.ops, "slices of {slice} disagree");
        }

        // An offset past the last live id writes nothing.
        let mut past = Recorder::default();
        store.encode_with_range(&mut past, &deleted, max_id, 5, total);
        assert_eq!(past.ops, [] as [Op; 0]);
    }

    #[test]
    fn nth_live_id_skips_deleted_ids() {
        let deleted: RoaringTreemap = [0u64, 1, 4, 9, 10].into_iter().collect();
        let live: Vec<u64> = (0..=10).filter(|id| !deleted.contains(*id)).collect();
        for (n, &id) in live.iter().enumerate() {
            assert_eq!(nth_live_id(&deleted, 10, n as u64), Some(id));
        }
        assert_eq!(nth_live_id(&deleted, 10, live.len() as u64), None);
        assert_eq!(nth_live_id(&RoaringTreemap::new(), 0, 0), Some(0));
        let all: RoaringTreemap = (0u64..=5).collect();
        assert_eq!(nth_live_id(&all, 5, 0), None);
    }
}

/// SPIKE K1: L1 prefetch hint (no-op off aarch64). SPIKE P1: also used by the vector search.
#[inline(always)]
pub(crate) fn prefetch_lines(
    p: *const u8,
    bytes: usize,
) {
    // SPIKE VA: every 64-byte line of `[p, p + bytes)`: 8 lines for 512 aligned bytes, one more
    // when the data is not line-aligned (an allocator that does not honour the layout).
    let first = (p as usize) & !63;
    let end = p as usize + bytes;
    let mut a = first;
    while a < end {
        prefetch(p.wrapping_add(a.wrapping_sub(p as usize)));
        a += 64;
    }
}

#[inline(always)]
pub(crate) fn prefetch(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{x}]", x = in(reg) p, options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = p;
}
