//! Attribute storage for graph entities (nodes and relationships).
//!
//! This module provides [`AttributeStore`], an in-memory key-value store for
//! entity properties modeled on the C engine's DataBlock: entity ids index
//! into fixed-capacity blocks, and each block stores all of its entities'
//! attributes in one contiguous arena of packed 12-byte
//! `(attr_id, tag, payload)` entries sorted by attribute id. A slot is an
//! 8-byte `(offset, len, cap)` span descriptor into the arena, so entities
//! cost no individual allocations at all. Heap values (strings, lists) are
//! stored once in a block-level side array and referenced by index from the
//! packed payload. A vecf32 value lives in the attribute's vector store (see
//! *Vectors* below), and its packed entry is only a marker.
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
//! │ heap: Vec<Value>        ▼  out-of-line String/List/...             │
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
//!
//! ## Vectors
//!
//! A vecf32 value is stored once, in a [`VectorStore`] (#4030, Constraint 1):
//! the store keeps one per attribute, keyed by entity id, so the native vector
//! index reads its candidates' vectors there without a copy. The entity's span
//! keeps a [`Tag::Vector`] entry for it, a marker with no heap slot, and every
//! read of the attribute resolves the marker through the store and shares the
//! stored [`SharedVector`].
//!
//! Each write puts a vector of its own in the store: the value's allocation
//! when nothing else holds it, as a vector a query just built, and a copy
//! when something does, as a vector read from another entity. So an entity
//! never shares a stored vector with another or with a value that outlives
//! the write, and the store's memory count stays exact. A vecf32 inside a
//! list is part of the list's value and stays in the heap, as before; a list
//! is stored as it is, without a scan for vectors.
//!
//! ```text
//!  span of entity 7:  [ a0: Int 3 ][ a2: Vector (marker) ][ a5: Heap 0 ]
//!                                        │
//!  vectors: a2 ─► VectorStore ── id 7 ──►└► SharedVector [0.1, 0.7, ...]
//! ```
//!
//! The stores are part of the version: `new_version` shares them, and a write
//! copies only its path through the attribute's store. An entity with no
//! vector costs nothing more than before, and a store with no vector
//! attribute holds no store at all.

use arcstr::ArcStr;
use std::cmp::Ordering;
use std::sync::Arc;

use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;

use super::graphblas::serialization::{
    Decode, Encode, Reader, Writer, check_count_fits, vec_for_entries,
};
use super::schema::NameMap;
use super::vector_store::{SharedVector, VectorStores};
use crate::runtime::value::Value;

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
/// `u32` index; a [`Tag::Vector`] value lives in the attribute's vector store.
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
    /// A vecf32 value, kept in the attribute's [`VectorStore`] under the
    /// entity's id; the payload is unused (see the module's *Vectors*).
    Vector = 10,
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

/// One block of entity slots plus the arena holding their packed attributes.
/// Slots grow lazily up to [`BLOCK_CAP`].
#[derive(Clone, Default)]
struct Block {
    slots: Vec<Slot>,
    /// All attribute spans, bump-allocated; abandoned spans are tracked in
    /// `dead` and reclaimed by [`Block::compact`].
    arena: Vec<PackedAttr>,
    /// Out-of-line values (String/List) referenced by index from packed
    /// payloads. Holes hold `Value::Null` and are recycled.
    heap: Vec<Value>,
    heap_free: Vec<u32>,
    /// Arena entries no longer referenced by any slot.
    dead: u32,
    /// Arena entries reserved but unused inside live spans (`cap - len`).
    slack: u32,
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
    /// call this. A vecf32 packs to a [`Tag::Vector`] marker: the
    /// [`AttributeStore`] puts the vector itself in its store.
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
            Value::VecF32(_) => (Tag::Vector, [0; 8]),
            other => {
                let idx = if let Some(i) = self.heap_free.pop() {
                    self.heap[i as usize] = other;
                    i
                } else {
                    self.heap.push(other);
                    (self.heap.len() - 1) as u32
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
        if index == self.arena.len() {
            self.arena.push(entry);
        } else {
            self.arena[index] = entry;
        }
    }

    /// The value of `attr`, an entry of the entity whose markers `vectors`
    /// reads: a vector marker reads its vector from the store, shared.
    fn unpack(
        &self,
        attr: &PackedAttr,
        vectors: EntityVectors<'_>,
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
            Tag::Heap => self.heap[attr.heap_index()].clone(),
            Tag::Vector => Value::VecF32(vectors.get(attr.id).clone()),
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
            self.heap[heap_index] = Value::Null;
            self.heap_free.push(heap_index as u32);
        }
    }

    /// Release the heap values referenced by a span's live entries.
    fn release_span_values(
        &mut self,
        slot: Slot,
    ) {
        let start = slot.offset as usize;
        for i in start..start + slot.len as usize {
            self.release_heap_value(self.arena[i]);
        }
    }

    /// Mark a span abandoned: its whole `cap` becomes dead arena space and
    /// stops counting as slack.
    #[inline]
    fn retire_span(
        &mut self,
        slot: Slot,
    ) {
        self.dead += u32::from(slot.cap);
        self.slack -= u32::from(slot.cap - slot.len);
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
        self.slack = self.slack + u32::from(old_len) - new_len as u32;
    }

    /// Grow `slots` to cover `slot_idx`, capped at the block's capacity `cap`.
    /// Plain `Vec::resize` doubling would overshoot the block's fixed maximum,
    /// and since COW clones reset capacity to `len`, a clone-then-grow cycle
    /// otherwise leaves up to 2x slack per block.
    fn grow_slots(
        &mut self,
        slot_idx: usize,
    ) {
        if self.slots.len() <= slot_idx {
            let target = (self.slots.len() * 2).clamp(slot_idx + 1, BLOCK_CAP.max(slot_idx + 1));
            self.slots.reserve_exact(target - self.slots.len());
            self.slots.resize(slot_idx + 1, Slot::default());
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
        let old = self.slots[slot_idx];
        if old.cap != 0 {
            self.release_span_values(old);
        }

        let n = pairs.len();
        if n <= old.cap as usize {
            for (k, (id, value)) in pairs.drain(..).enumerate() {
                self.store_packed_value(old.offset as usize + k, id, value);
            }
            self.resize_span_slack(old.len, n);
            self.slots[slot_idx] = Slot {
                offset: old.offset,
                len: n as u16,
                cap: old.cap,
            };
        } else {
            self.retire_span(old);
            let offset = self.arena.len() as u32;
            for (id, value) in pairs.drain(..) {
                self.store_packed_value(self.arena.len(), id, value);
            }
            self.slots[slot_idx] = Slot {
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
        let slot = self.slots[slot_idx];
        if slot.cap == 0 {
            return;
        }
        self.release_span_values(slot);
        self.retire_span(slot);
        self.slots[slot_idx] = Slot::default();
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
        let old = self.slots[slot_idx];

        // Fast path: every pair replaces an existing attribute (non-null,
        // id already present). Patch entries in place — the dominant shape
        // for `SET n.x = ...` on existing attributes — without snapshotting
        // or rewriting the untouched rest of the span.
        if old.cap != 0 {
            let s = old.offset as usize;
            let span = &self.arena[s..s + old.len as usize];
            if (0..pairs.len()).all(|i| {
                !matches!(pairs.value(i), Value::Null)
                    && span.binary_search_by_key(&pairs.id(i), |e| e.id).is_ok()
            }) {
                for i in 0..pairs.len() {
                    let id = pairs.id(i);
                    let span = &self.arena[s..s + old.len as usize];
                    let pos = span.binary_search_by_key(&id, |e| e.id).unwrap();
                    self.release_heap_value(self.arena[s + pos]);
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
                    let e = self.arena[r];
                    while ni < pairs.len() && pairs.id(ni) < e.id {
                        ni += 1;
                    }
                    if ni < pairs.len() && pairs.id(ni) == e.id {
                        nremoved += 1;
                        self.release_heap_value(e);
                        continue;
                    }
                    self.arena[w] = e;
                    w += 1;
                }
                let new_len = w - s;
                if new_len == 0 {
                    self.retire_span(old);
                    self.slots[slot_idx] = Slot::default();
                } else {
                    self.resize_span_slack(old.len, new_len);
                    self.slots[slot_idx].len = new_len as u16;
                }
                return (nremoved, 0);
            }
        }

        scratch.clear();
        if old.cap != 0 {
            let s = old.offset as usize;
            scratch.extend_from_slice(&self.arena[s..s + old.len as usize]);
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
            let d = self.arena.len();
            self.arena.resize(d + new_len, PackedAttr::default());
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
                self.arena[w] = scratch[ci];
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
            self.slots[slot_idx] = Slot::default();
        } else if in_place {
            self.resize_span_slack(old.len, new_len);
            self.slots[slot_idx] = Slot {
                offset: old.offset,
                len: new_len as u16,
                cap: old.cap,
            };
        } else {
            self.slots[slot_idx] = Slot {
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
        let live = self.arena.len() - self.dead as usize - self.slack as usize;
        let mut new_arena = Vec::with_capacity(live);
        let mut new_heap = Vec::with_capacity(self.heap.len() - self.heap_free.len());
        for slot in &mut self.slots {
            if slot.cap == 0 {
                continue;
            }
            let start = slot.offset as usize;
            slot.offset = new_arena.len() as u32;
            for entry in &self.arena[start..start + slot.len as usize] {
                let mut entry = *entry;
                if entry.tag == Tag::Heap {
                    let value = std::mem::replace(&mut self.heap[entry.heap_index()], Value::Null);
                    entry.payload[..4].copy_from_slice(&(new_heap.len() as u32).to_le_bytes());
                    new_heap.push(value);
                }
                new_arena.push(entry);
            }
            slot.cap = slot.len;
        }
        debug_assert_eq!(new_arena.len(), live);
        self.arena = new_arena;
        self.heap = new_heap;
        self.heap_free = Vec::new();
        self.dead = 0;
        self.slack = 0;
    }

    /// Compact when abandoned entries dominate the arena.
    fn maybe_compact(&mut self) {
        let waste = self.dead as usize + self.slack as usize;
        if waste * 2 > self.arena.len() && self.arena.len() > COMPACT_MIN_ARENA {
            self.compact();
        }
    }
}

/// Where one entity's [`Tag::Vector`] markers are read: its id, and its
/// kind's vector stores (`None` when the store holds no vector).
#[derive(Clone, Copy)]
struct EntityVectors<'a> {
    id: u64,
    stores: Option<&'a VectorStores>,
}

impl<'a> EntityVectors<'a> {
    /// The vector the entity's marker for `attr` stands for.
    fn get(
        self,
        attr: u16,
    ) -> &'a SharedVector {
        self.stores
            .and_then(|stores| stores.attribute(attr))
            .and_then(|store| store.get(self.id))
            .expect("a vector marker's vector is in its attribute's store")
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
        &self.block.arena[start..start + self.slot.len as usize]
    }

    #[inline]
    const fn len(self) -> usize {
        self.slot.len as usize
    }

    #[inline]
    fn get(
        self,
        attr_idx: u16,
        vectors: EntityVectors<'a>,
    ) -> Option<Value> {
        let entries = self.entries();
        entries
            .binary_search_by_key(&attr_idx, |attr| attr.id)
            .ok()
            .map(|pos| self.block.unpack(&entries[pos], vectors))
    }

    fn iter(
        self,
        vectors: EntityVectors<'a>,
    ) -> impl Iterator<Item = (u16, Value)> + 'a {
        let block = self.block;
        self.entries()
            .iter()
            .map(move |attr| (attr.id, block.unpack(attr, vectors)))
    }

    /// Bytes attributable to this entity: its live arena entries, plus the
    /// block-level heap slot and amortized payload of each out-of-line value it
    /// references, and the allocation of each vector it marks.
    ///
    /// This is the *live* half of the store's memory. Everything else the store
    /// has allocated - slot tables, reserved-but-unused arena and heap capacity,
    /// abandoned spans, the vector stores' nodes - is reported by
    /// [`AttributeStore::structural_memory_usage`], so the two together account
    /// for the whole store exactly once.
    fn heap_bytes(
        self,
        vectors: EntityVectors<'a>,
    ) -> usize {
        let mut bytes = self.len() * std::mem::size_of::<PackedAttr>();
        for attr in self.entries() {
            if attr.tag == Tag::Heap {
                let value = &self.block.heap[attr.heap_index()];
                bytes += std::mem::size_of::<Value>() + value.amortized_heap_size();
            } else if attr.tag == Tag::Vector {
                bytes += vectors.get(attr.id).allocation_bytes();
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
    blocks: [Option<Arc<Block>>; DIR_FANOUT],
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
        self.root.get(block_idx / DIR_FANOUT)?.as_ref()?.blocks[block_idx % DIR_FANOUT].as_deref()
    }

    /// The `Arc<Block>` for `block_idx` (for tests that assert sharing identity).
    #[cfg(test)]
    fn block_arc(
        &self,
        block_idx: usize,
    ) -> Option<&Arc<Block>> {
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
        Arc::make_mut(page.blocks[page_slot].get_or_insert_with(|| Arc::new(Block::default())))
    }

    #[inline]
    fn get(
        &self,
        entity_id: u64,
    ) -> Option<SpanRef<'_>> {
        let (block_idx, slot_idx) = Self::locate(entity_id);
        let block = self.block(block_idx)?;
        let slot = *block.slots.get(slot_idx)?;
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
            .is_some_and(|block| block.slots.get(slot_idx).is_some_and(|slot| slot.cap != 0));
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
            for arc in page.blocks.iter_mut().flatten() {
                let Some(block) = Arc::get_mut(arc) else {
                    continue;
                };
                // Commit-time compaction: reclaim update churn (dead spans +
                // in-span slack) once it reaches half the arena. Steady-state
                // waste stays bounded at 2x live payload — still below the C
                // engine's realloc churn — without recopying every block on
                // each commit.
                let waste = block.dead as usize + block.slack as usize;
                if waste * 2 >= block.arena.len() && block.arena.len() > COMPACT_MIN_ARENA {
                    block.compact();
                }
                if block.slots.len() == BLOCK_CAP {
                    block.arena.shrink_to_fit();
                    block.heap.shrink_to_fit();
                    block.slots.shrink_to_fit();
                }
                block.heap_free.shrink_to_fit();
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
            .is_some_and(|block| block.slots.get(slot_idx).is_some_and(|slot| slot.cap != 0))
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
                // holds for recycled heap holes and spare vector capacity.
                let live_arena = block.arena.len() - block.dead as usize - block.slack as usize;
                let live_heap = block.heap.len() - block.heap_free.len();

                total += ARC_HDR
                    + std::mem::size_of::<Block>()
                    + block.slots.capacity() * std::mem::size_of::<Slot>()
                    + (block.arena.capacity() - live_arena) * std::mem::size_of::<PackedAttr>()
                    + (block.heap.capacity() - live_heap) * std::mem::size_of::<Value>()
                    + block.heap_free.capacity() * std::mem::size_of::<u32>();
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
/// has no attributes. Vecf32 values live in [`VectorStores`], one store per
/// attribute, and a span marks them (see the module's *Vectors*).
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
    /// Every vecf32 value; `None` until the store first holds one. Behind
    /// one pointer, so the store keeps its 24 bytes: a `Graph` holds two, and
    /// its layout shifts with their size (#4343).
    vectors: Option<Arc<Vectors>>,
    /// One past the highest entity id a decode may store, `u64::MAX` when
    /// unbounded. A restore payload names the entity of every span it
    /// carries, and the directory grows to reach it, so an id the header's
    /// counts cannot account for is refused before it sizes anything.
    id_bound: u64,
}

/// An attribute store's vecf32 values, shared by its versions like its spans.
#[derive(Clone, Default)]
struct Vectors {
    /// One store per attribute, keyed by entity id. A span holds a
    /// [`Tag::Vector`] marker exactly where its store holds the entity's
    /// vector.
    stores: VectorStores,
    /// Bytes of the vectors' allocations in `stores`: the part of their
    /// memory that is attribute values rather than structure. Zero exactly
    /// when no vector is held.
    bytes: usize,
}

impl Default for AttributeStore {
    fn default() -> Self {
        Self {
            data: DataBlock::default(),
            vectors: None,
            id_bound: u64::MAX,
        }
    }
}

impl AttributeStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty store for decoding a payload whose entity ids are all below
    /// `id_bound` (see [`AttributeStore::id_bound`]).
    #[must_use]
    pub fn with_id_bound(id_bound: u64) -> Self {
        Self {
            id_bound,
            ..Self::default()
        }
    }

    /// Cheap snapshot clone for a new MVCC version: one root `Arc` bump, which
    /// shares every directory page and block until a write path-copies one,
    /// and one for the vectors.
    #[must_use]
    pub fn new_version(&self) -> Self {
        self.clone()
    }

    /// This version's vector stores, `None` when it holds no vector.
    #[inline]
    fn vector_stores(&self) -> Option<&VectorStores> {
        self.vectors.as_deref().map(|vectors| &vectors.stores)
    }

    /// Where `key`'s vector markers are read in this version.
    #[inline]
    fn vectors_of(
        &self,
        key: u64,
    ) -> EntityVectors<'_> {
        EntityVectors {
            id: key,
            stores: self.vector_stores(),
        }
    }

    /// Whether this version holds any vector.
    fn holds_vectors(&self) -> bool {
        self.vectors
            .as_deref()
            .is_some_and(|vectors| vectors.bytes != 0)
    }

    /// Puts `vector` in `attr`'s store as `key`'s vector, replacing any
    /// vector it had: `vector`'s own allocation when the write's value is its
    /// only other holder, a copy when anything else holds it (see the
    /// module's *Vectors*).
    fn set_vector(
        &mut self,
        key: u64,
        attr: u16,
        vector: &SharedVector,
    ) {
        let vector = if vector.holders() == 1 {
            vector.clone()
        } else {
            SharedVector::new(vector)
        };
        let vectors = Arc::make_mut(self.vectors.get_or_insert_with(Arc::default));
        vectors.bytes += vector.allocation_bytes();
        if let Some(old) = vectors.stores.attribute_mut(attr).set(key, vector) {
            vectors.bytes -= old.allocation_bytes();
        }
    }

    /// Removes `key`'s vector from `attr`'s store, if it holds one; a store
    /// that does not is left untouched, so no path is copied.
    fn remove_vector(
        &mut self,
        key: u64,
        attr: u16,
    ) {
        let Some(vectors) = &mut self.vectors else {
            return;
        };
        if vectors
            .stores
            .attribute(attr)
            .is_some_and(|store| store.get(key).is_some())
        {
            let vectors = Arc::make_mut(vectors);
            if let Some(old) = vectors.stores.attribute_mut(attr).remove(key) {
                vectors.bytes -= old.allocation_bytes();
            }
        }
    }

    /// Brings the stores in line with `updates`, which `key`'s span is about
    /// to take: a vecf32 goes in its attribute's store, and any other value,
    /// null included, takes the attribute's vector out.
    ///
    /// `updates` names each attribute once, in ascending order, as every
    /// span write requires: an attribute named twice would get one vector or
    /// none here, but two entries in the span.
    fn update_vectors(
        &mut self,
        key: u64,
        updates: &impl AttrUpdates,
    ) {
        debug_assert!(
            (1..updates.len()).all(|i| updates.id(i - 1) < updates.id(i)),
            "an update names each attribute once, in ascending order"
        );
        for i in 0..updates.len() {
            match updates.value(i) {
                Value::VecF32(values) => self.set_vector(key, updates.id(i), values),
                _ if self.holds_vectors() => self.remove_vector(key, updates.id(i)),
                _ => {}
            }
        }
    }

    /// Removes every vector `key`'s span marks.
    fn remove_vectors(
        &mut self,
        key: u64,
    ) {
        if !self.holds_vectors() {
            return;
        }
        let marked: Vec<u16> = self.data.get(key).map_or_else(Vec::new, |span| {
            span.entries()
                .iter()
                .filter(|attr| attr.tag == Tag::Vector)
                .map(|attr| attr.id)
                .collect()
        });
        for attr in marked {
            self.remove_vector(key, attr);
        }
    }

    /// Replaces `key`'s whole attribute set with `pairs` (sorted by id,
    /// drained), its vectors' stores with it. An empty `pairs` frees the span.
    fn set_span(
        &mut self,
        key: u64,
        pairs: &mut Vec<(u16, Value)>,
    ) {
        self.remove_vectors(key);
        self.update_vectors(key, &pairs.as_slice());
        self.data.set_span(key, pairs);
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
        self.data.get(key)?.get(attr_idx, self.vectors_of(key))
    }

    /// Integer-lane variant of [`Self::get_attrs_by_idx_batch_into`]: pushes
    /// one `i64` per key into `out`, calling `on_null(i)` (and pushing a `0`
    /// placeholder) where key `i` has no value or a null one. Reads the packed
    /// payload directly, so no `Value` is built, classified or dropped per key.
    ///
    /// Returns `false` at the first value that is neither an integer nor null;
    /// `out` then holds a partial result the caller discards.
    pub fn get_int_attrs_by_idx_batch_into(
        &self,
        keys: &[u64],
        attr_idx: u16,
        out: &mut Vec<i64>,
        mut on_null: impl FnMut(usize),
    ) -> bool {
        out.reserve(keys.len());
        for (i, &key) in keys.iter().enumerate() {
            let entry = self.data.get(key).and_then(|span| {
                let entries = span.entries();
                entries
                    .binary_search_by_key(&attr_idx, |attr| attr.id)
                    .ok()
                    .map(|pos| entries[pos])
            });
            match entry {
                Some(PackedAttr {
                    tag: Tag::Int,
                    payload,
                    ..
                }) => out.push(i64::from_le_bytes(payload)),
                None | Some(PackedAttr { tag: Tag::Null, .. }) => {
                    on_null(i);
                    out.push(0);
                }
                Some(_) => return false,
            }
        }
        true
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
        let stores = self.vector_stores();
        for &key in keys {
            let vectors = EntityVectors { id: key, stores };
            let value = self
                .data
                .get(key)
                .and_then(|span| span.get(attr_idx, vectors));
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
        self.data
            .get(key)
            .map_or(0, |span| span.heap_bytes(self.vectors_of(key)))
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
        let vectors = self.vectors_of(key);
        self.data
            .get(key)
            .into_iter()
            .flat_map(move |span| span.iter(vectors))
    }

    // ---- write path --------------------------------------------------------

    /// Remove all attributes for the given entities (applied immediately).
    pub fn remove_all(
        &mut self,
        keys: &RoaringTreemap,
    ) {
        for key in keys {
            self.remove_vectors(key);
            self.data.remove(key);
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
            self.update_vectors(id, &updates);
            let (r, s) = self.data.merge_span(id, &updates, &mut scratch);
            nremoved += r;
            nset += s;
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
            self.update_vectors(key, &entity_attrs.as_slice());
            let (r, s) = self
                .data
                .merge_span(key, &entity_attrs.as_slice(), &mut scratch);
            nremoved += r;
            nset += s;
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
            let (mut values, mut vectors) = (false, false);
            for (_, value) in entity_attrs {
                values |= !matches!(value, Value::Null);
                vectors |= matches!(value, Value::VecF32(_));
            }
            // Skip empty entities to avoid per-entity slot overhead (matches
            // C's NULL AttributeSet behaviour for prop-less entities).
            if !values {
                continue;
            }
            // The stores take the write's own values before `scratch` clones
            // them, so a vector nothing else holds is stored as it is.
            if vectors || self.holds_vectors() {
                self.remove_vectors(*key);
                self.update_vectors(*key, &entity_attrs.as_slice());
            }
            scratch.clear();
            scratch.extend(
                entity_attrs
                    .iter()
                    .filter(|(_, value)| !matches!(value, Value::Null))
                    .cloned(),
            );
            nset += scratch.len();
            self.data.set_span(*key, &mut scratch);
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
            self.set_span(entity_id, &mut entries);
        }
        nset
    }

    /// Allocated bytes not attributable to any live entity — see
    /// [`DataBlock::structural_memory_usage`] — plus the vectors' own
    /// structure: their box and their stores' nodes. Each vector's allocation
    /// is its entity's, in [`Self::entity_memory_usage`].
    #[must_use]
    pub fn structural_memory_usage(&self) -> usize {
        // An `Arc` allocation carries strong + weak refcounts ahead of its value.
        const ARC_HDR: usize = 2 * size_of::<usize>();
        self.data.structural_memory_usage()
            + self.vectors.as_deref().map_or(0, |vectors| {
                ARC_HDR + size_of::<Vectors>() + vectors.stores.memory_usage() - vectors.bytes
            })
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
        let stores = self.vector_stores();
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
                for (attr_id, value) in span.iter(EntityVectors { id, stores }) {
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
        // An entity is an id and an attribute count: 16 bytes in C's layout (8 a word), 18 in
        // the tagged one. A C payload ending in entities without attributes holds exactly 16
        // bytes for each, so 16 is the bound.
        check_count_fits(r, "entity", count, 16)?;
        for _ in 0..count {
            let entity_id = r.read_unsigned()?;
            if entity_id >= self.id_bound {
                return Err(format!(
                    "entity id {entity_id} is out of range: the graph has {} ids",
                    self.id_bound
                ));
            }
            let attr_count = r.read_unsigned()?;
            // A span's length is a u16 (`set_span`): past MAX_ATTRIBUTES entries it
            // would be truncated to zero and the restore would silently lose the
            // entity's attributes. This is checked before the ids are read, so a
            // huge count is refused without decoding its entries; a repeated id is
            // refused below.
            if attr_count > MAX_ATTRIBUTES as u64 {
                return Err(format!(
                    "entity {entity_id} declares {attr_count} attributes, more than the {MAX_ATTRIBUTES} allowed"
                ));
            }

            // Reserved for the attributes the entity says it has, so a load does not regrow this
            // once per entity; refused first when the payload cannot hold that many.
            let mut entries: Vec<(u16, Value)> = vec_for_entries(r, "attribute", attr_count, 16)?;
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
                // The encoder writes each id once. A repeated one would be stored
                // twice, so lookups are ambiguous, and a later SET merging into the
                // span can push it past u16::MAX entries and wrap its length to 0.
                if let Some(w) = entries.windows(2).find(|w| w[0].0 == w[1].0) {
                    return Err(format!("entity {entity_id} repeats attribute {}", w[0].0));
                }
                self.set_span(entity_id, &mut entries);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::schema::NameList;
    use crate::graph::vector_store::{VectorStore, counting_allocator};
    use std::iter::once;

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
        // The vectors sit behind one pointer so the store keeps its size: a
        // `Graph` holds two, and a 16-byte change to them doubled a label
        // scan on macOS (#4343).
        assert_eq!(size_of::<AttributeStore>(), 24);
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
            Value::VecF32(SharedVector::new(&[1.0, -2.5])),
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
        assert_eq!(store.data.block(0).unwrap().heap, [] as [Value; 0]);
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
        assert_eq!(store.data.block(0).unwrap().heap.len(), 2);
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
        assert_eq!(block.heap.len(), 1);
        assert_eq!(block.heap_free, [] as [u32; 0]);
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
            block.dead as usize * 2 <= block.arena.len() || block.arena.len() <= COMPACT_MIN_ARENA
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

        assert!(Arc::ptr_eq(&block_before, store.data.block_arc(0).unwrap()));
    }

    #[test]
    fn batch_get_with_default() {
        let store = store_with(&[(1, &[("a", Value::Int(1))]), (2, &[("b", Value::Int(2))])]);
        let idx = store.get_attr_id(&name("a")).unwrap() as u16;
        let mut out = Vec::new();
        store.get_attrs_by_idx_batch_into(&[1, 2, 3], idx, &Value::Null, &mut out);
        assert_eq!(out, vec![Value::Int(1), Value::Null, Value::Null]);
    }

    #[test]
    fn batch_get_ints_reports_nulls_and_stops_at_a_non_int() {
        let store = store_with(&[
            (1, &[("a", Value::Int(7))]),
            (2, &[("a", Value::Null)]),
            (3, &[("b", Value::Int(2))]),
            (4, &[("a", Value::Int(-9))]),
            (5, &[("a", Value::Float(1.5))]),
        ]);
        let idx = store.get_attr_id(&name("a")).unwrap() as u16;

        // An integer run, a null value, a missing attribute and an absent key:
        // each of the last three calls `on_null` and leaves a 0 placeholder.
        let (mut out, mut nulls) = (Vec::new(), Vec::new());
        assert!(
            store.get_int_attrs_by_idx_batch_into(&[1, 2, 3, 4, 99], idx, &mut out, |i| nulls
                .push(i))
        );
        assert_eq!(out, vec![7, 0, 0, -9, 0]);
        assert_eq!(nulls, vec![1, 2, 4]);

        // A value that is neither an integer nor null ends the batch.
        let mut out = Vec::new();
        assert!(!store.get_int_attrs_by_idx_batch_into(&[1, 5, 4], idx, &mut out, |_| {}));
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

    /// A list-valued property's length is read before its elements: from a reader that cannot
    /// say what is left (an RDB's), it reserves no more than the cap, and the missing element is
    /// the error. Reserved as it stands, a length of `u64::MAX` would panic in
    /// `ThinVec::with_capacity`.
    #[test]
    fn decode_with_count_refuses_a_list_length_the_stream_cannot_back() {
        let mut store = AttributeStore::default();
        let mut rec = Recorder::default();
        rec.write_unsigned(3); // entity id
        rec.write_unsigned(1); // one attribute
        rec.write_unsigned(0); // attribute id
        rec.write_unsigned(crate::graph::graphblas::serialization::si_type::T_ARRAY);
        rec.write_unsigned(u64::MAX); // elements, and none follow
        let mut r = Replay {
            ops: rec.ops.into(),
        };
        let mut dict = AttrNameMap::PropertyKeys(NameList::default());
        dict.insert(&ArcStr::from("a"));
        assert_eq!(
            store.decode_with_count(&mut r, 1, dict.len()).unwrap_err(),
            "replay: end"
        );
    }

    /// A vector property carries its dimension in the first four bytes of its buffer, read before
    /// the elements: one that the buffer cannot back has to be refused, not reserved for.
    #[test]
    fn decode_with_count_refuses_a_vector_dimension_the_buffer_cannot_back() {
        let mut store = AttributeStore::default();
        let mut rec = Recorder::default();
        rec.write_unsigned(3); // entity id
        rec.write_unsigned(1); // one attribute
        rec.write_unsigned(0); // attribute id
        rec.write_unsigned(crate::graph::graphblas::serialization::si_type::T_VECTOR_F32);
        rec.write_buffer(&u32::MAX.to_le_bytes()); // dimension, and no element follows
        let mut r = Replay {
            ops: rec.ops.into(),
        };
        let mut dict = AttrNameMap::PropertyKeys(NameList::default());
        dict.insert(&ArcStr::from("a"));
        assert_eq!(
            store.decode_with_count(&mut r, 1, dict.len()).unwrap_err(),
            "vector dim 4294967295 exceeds its buffer"
        );
    }

    #[test]
    fn decode_with_count_rejects_more_attributes_than_ids_exist() {
        let mut store = AttributeStore::default();
        // 65_536 entries for one valid id: the span length is a u16, so storing
        // them would wrap it to zero and silently drop the entity's attributes.
        let attrs: Vec<(u64, Value)> = (0..=MAX_ATTRIBUTES as u64)
            .map(|_| (0, Value::Int(1)))
            .collect();
        let mut r = raw_span_stream(3, &attrs);
        let err = store
            .decode_with_count(&mut r, 1, MAX_ATTRIBUTES)
            .expect_err("an entity with more attributes than ids was accepted");
        assert!(err.contains("attributes"), "{err}");
    }

    #[test]
    fn decode_with_count_rejects_a_repeated_attribute_id() {
        // 65_535 copies of attribute 0 pass the count cap. Stored as they are, a
        // later SET of attribute 1 merges them into a 65_536-entry span, whose
        // u16 length wraps to zero and loses every property of the entity.
        let attrs: Vec<(u64, Value)> = (0..MAX_ATTRIBUTES as u64)
            .map(|_| (0, Value::Int(1)))
            .collect();
        let mut store = AttributeStore::default();
        let mut r = raw_span_stream(3, &attrs);
        let err = store
            .decode_with_count(&mut r, 1, MAX_ATTRIBUTES)
            .expect_err("a span repeating one attribute id was accepted");
        assert!(err.contains("repeats attribute"), "{err}");

        // Two copies are refused too: a well-formed encoder writes each id once.
        let mut store = AttributeStore::default();
        let mut r = raw_span_stream(3, &[(0, Value::Int(1)), (0, Value::Int(2))]);
        assert!(store.decode_with_count(&mut r, 1, 2).is_err());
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

    /// The entity id names a directory slot, and the directory grows to reach
    /// it: 2^64 - 1 asked for an allocation of 2^55 bytes and aborted the
    /// server. A store told how many ids the graph has refuses one outside.
    #[test]
    fn decode_with_count_refuses_an_entity_id_past_the_bound() {
        let attrs = [(0, Value::Int(1))];
        for id in [8, 1 << 40, u64::MAX] {
            let mut store = AttributeStore::with_id_bound(8);
            let err = store
                .decode_with_count(&mut span_stream(id, &attrs), 1, 1)
                .expect_err("an id past the bound was stored");
            assert!(err.contains("out of range"), "unexpected error: {err}");
        }
        let mut store = AttributeStore::with_id_bound(8);
        store
            .decode_with_count(&mut span_stream(7, &attrs), 1, 1)
            .unwrap();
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

    // ---- vectors -----------------------------------------------------------

    fn vecf32(values: &[f32]) -> Value {
        Value::VecF32(SharedVector::new(values))
    }

    /// The tag `key`'s span holds for `attr`, if it holds the attribute.
    fn tag_of(
        store: &AttributeStore,
        key: u64,
        attr: u16,
    ) -> Option<Tag> {
        let entries = store.data.get(key)?.entries();
        let pos = entries.binary_search_by_key(&attr, |e| e.id).ok()?;
        Some(entries[pos].tag)
    }

    /// `key`'s vector in `attr`'s store, as floats.
    fn stored_vector(
        store: &AttributeStore,
        key: u64,
        attr: u16,
    ) -> Option<Vec<f32>> {
        let vector = store.vector_stores()?.attribute(attr)?.get(key)?;
        Some(vector.to_vec())
    }

    /// Each marker has its vector and each vector its marker, for every id
    /// below `ids` and attribute below `attrs`, and the store's vector bytes
    /// are those vectors' allocations.
    fn assert_in_step(
        store: &AttributeStore,
        ids: u64,
        attrs: u16,
    ) {
        let mut markers = 0;
        let mut bytes = 0;
        for key in 0..ids {
            for attr in 0..attrs {
                let marked = tag_of(store, key, attr) == Some(Tag::Vector);
                let held = store
                    .vector_stores()
                    .and_then(|stores| stores.attribute(attr))
                    .and_then(|vectors| vectors.get(key));
                assert_eq!(marked, held.is_some(), "id {key} attribute {attr}");
                if let Some(held) = held {
                    markers += 1;
                    bytes += held.allocation_bytes();
                }
            }
        }
        let held: u64 = (0..attrs)
            .filter_map(|attr| store.vector_stores()?.attribute(attr))
            .map(VectorStore::len)
            .sum();
        assert_eq!(held, markers, "a vector without a marker");
        assert_eq!(
            store.vectors.as_deref().map_or(0, |vectors| vectors.bytes),
            bytes
        );
    }

    fn set(
        store: &mut AttributeStore,
        key: u64,
        pairs: &[(u16, Value)],
    ) {
        let mut attrs = FxHashMap::default();
        attrs.insert(key, pairs.to_vec());
        store.insert_attrs(&attrs).unwrap();
    }

    /// Constraint 1: a vecf32 value is kept once, in its attribute's store;
    /// the span holds a 12-byte marker, and no block heap holds a copy.
    #[test]
    fn a_vector_is_kept_once_in_its_attributes_store() {
        let v = vecf32(&[1.0, -2.5, 3.25]);
        let mut store = AttributeStore::new();
        set(
            &mut store,
            7,
            &[
                (0, Value::Int(1)),
                (1, v.clone()),
                (2, Value::String(ArcStr::from("s"))),
            ],
        );

        assert_eq!(tag_of(&store, 7, 1), Some(Tag::Vector));
        assert_eq!(stored_vector(&store, 7, 1), Some(vec![1.0, -2.5, 3.25]));
        let block = store.data.block(0).unwrap();
        assert!(
            block
                .heap
                .iter()
                .all(|value| !matches!(value, Value::VecF32(_))),
            "a block heap holds a vector"
        );
        assert_eq!(block.heap.len(), 1, "only the string is out of line");

        // Every read path returns the value that was written.
        assert_eq!(store.get_attr_by_idx(7, 1), Some(v.clone()));
        let all: Vec<_> = store.get_all_attrs_by_id(7).collect();
        assert_eq!(all[1], (1, v.clone()));
        let mut batch = Vec::new();
        store.get_attrs_by_idx_batch_into(&[7, 8], 1, &Value::Null, &mut batch);
        assert_eq!(batch, [v, Value::Null]);
        let mut ints = Vec::new();
        assert!(!store.get_int_attrs_by_idx_batch_into(&[7], 1, &mut ints, |_| {}));
        assert_eq!(store.attr_count(7), 3);
        assert_eq!(store.get_attr_ids(7).collect::<Vec<_>>(), [0, 1, 2]);
    }

    /// Target 4: a store that never held a vector allocates nothing for
    /// vectors, and its entities cost what they cost before.
    #[test]
    fn an_entity_without_a_vector_costs_nothing_more() {
        let mut store = AttributeStore::new();
        set(&mut store, 1, &[(0, Value::Int(1)), (1, Value::Float(2.0))]);
        assert!(store.vectors.is_none());
        assert_eq!(store.entity_memory_usage(1), 2 * size_of::<PackedAttr>());
        assert_eq!(
            store.structural_memory_usage(),
            store.data.structural_memory_usage()
        );

        // An entity with a vector costs its marker and its allocation.
        set(&mut store, 2, &[(1, vecf32(&[1.0; 16]))]);
        assert_eq!(
            store.entity_memory_usage(2),
            size_of::<PackedAttr>() + SharedVector::new(&[1.0; 16]).allocation_bytes()
        );
        assert_eq!(store.entity_memory_usage(1), 2 * size_of::<PackedAttr>());
    }

    /// Every write path keeps the markers and the stores in step: SET in
    /// place and through a merge, a vector replaced by another value and
    /// back, REMOVE (null), the row path, and DELETE.
    #[test]
    fn writes_keep_each_marker_and_its_vector_together() {
        let mut store = AttributeStore::new();
        set(
            &mut store,
            1,
            &[(0, Value::Int(1)), (1, vecf32(&[1.0, 2.0]))],
        );
        set(&mut store, 2, &[(1, vecf32(&[3.0]))]);
        assert_in_step(&store, 8, 3);

        // In place: a vector for a vector, then an int for a vector.
        set(&mut store, 1, &[(1, vecf32(&[5.0, 6.0, 7.0]))]);
        set(&mut store, 2, &[(1, Value::Int(4))]);
        assert_in_step(&store, 8, 3);
        assert_eq!(stored_vector(&store, 1, 1), Some(vec![5.0, 6.0, 7.0]));
        assert_eq!(store.get_attr_by_idx(2, 1), Some(Value::Int(4)));

        // In place: a vector for an int.
        set(&mut store, 2, &[(1, vecf32(&[8.0]))]);
        assert_in_step(&store, 8, 3);
        assert_eq!(store.get_attr_by_idx(2, 1), Some(vecf32(&[8.0])));

        // REMOVE, on its own and beside a new attribute (a merge).
        set(&mut store, 1, &[(1, Value::Null)]);
        set(&mut store, 2, &[(1, Value::Null), (2, vecf32(&[9.0]))]);
        assert_in_step(&store, 8, 3);
        assert_eq!(store.get_attr_by_idx(1, 1), None);
        assert_eq!(store.get_attr_by_idx(2, 2), Some(vecf32(&[9.0])));

        // The row path: a vector, a null and a string in one record.
        let rows = [
            vecf32(&[1.5]),
            Value::Null,
            Value::Null,
            vecf32(&[2.5]),
            Value::String(ArcStr::from("x")),
            Value::Null,
        ];
        store.insert_attrs_rows(&[3, 4], &[0, 1, 2], &rows).unwrap();
        store
            .insert_attrs_rows(&[2], &[2], &[Value::String(ArcStr::from("y"))])
            .unwrap();
        assert_in_step(&store, 8, 3);
        assert_eq!(store.get_attr_by_idx(3, 0), Some(vecf32(&[1.5])));
        assert_eq!(store.get_attr_by_idx(4, 0), Some(vecf32(&[2.5])));
        assert_eq!(
            store.get_attr_by_idx(4, 1),
            Some(Value::String(ArcStr::from("x")))
        );

        // DELETE.
        let deleted: RoaringTreemap = [2u64, 3, 4].into_iter().collect();
        store.remove_all(&deleted);
        assert_in_step(&store, 8, 3);
        assert!(!store.holds_vectors());
    }

    /// Compaction and `trim` move span entries, markers included, without
    /// touching the stores: every marker still reads its vector.
    #[test]
    fn compaction_and_trim_keep_each_marker_with_its_vector() {
        let mut store = AttributeStore::new();
        for key in 0..4u64 {
            set(&mut store, key, &[(0, vecf32(&[key as f32]))]);
        }
        // Grow entity 1's set one attribute at a time: each write relocates
        // its span, abandoning the old one, until the block compacts.
        for k in 1..=100u16 {
            let mut pairs = vec![(0, vecf32(&[1.0, f32::from(k)]))];
            pairs.extend((1..k).map(|i| (i, Value::Int(i64::from(i)))));
            set(&mut store, 1, &pairs);
        }
        let block = store.data.block(0).unwrap();
        // Entity 1 alone wrote 5,050 entries; a smaller arena was compacted.
        assert!(block.arena.len() < 5_050, "the block compacted");
        store.trim();
        assert_in_step(&store, 4, 100);
        assert_eq!(store.get_attr_by_idx(1, 0), Some(vecf32(&[1.0, 100.0])));
        for key in [0, 2, 3] {
            assert_eq!(store.get_attr_by_idx(key, 0), Some(vecf32(&[key as f32])));
        }
    }

    /// A version's vectors are its own: writes to a newer version, replacing,
    /// adding and deleting vectors, leave the older one reading what it read.
    #[test]
    fn a_new_version_keeps_its_own_vectors() {
        let mut v1 = AttributeStore::new();
        set(&mut v1, 1, &[(0, vecf32(&[1.0]))]);
        let mut v2 = v1.new_version();
        set(&mut v2, 1, &[(0, vecf32(&[2.0]))]);
        set(&mut v2, 2, &[(0, vecf32(&[3.0]))]);
        assert_eq!(v1.get_attr_by_idx(1, 0), Some(vecf32(&[1.0])));
        assert_eq!(v1.get_attr_by_idx(2, 0), None);
        assert_eq!(v2.get_attr_by_idx(1, 0), Some(vecf32(&[2.0])));

        let mut v3 = v2.new_version();
        v3.remove_all(&[1u64, 2].into_iter().collect());
        assert!(!v3.holds_vectors());
        assert_eq!(v2.get_attr_by_idx(2, 0), Some(vecf32(&[3.0])));
        for version in [&v1, &v2, &v3] {
            assert_in_step(version, 4, 1);
        }
    }

    /// Replacing an entity's whole attribute set, as the importers and the
    /// decoder do, replaces its vectors too: a vector the new set lacks goes.
    #[test]
    fn replacing_a_whole_span_replaces_its_vectors() {
        let mut store = AttributeStore::new();
        set(&mut store, 1, &[(0, vecf32(&[1.0])), (1, vecf32(&[2.0]))]);
        store.import_attrs_resolved(&mut vec![(1, vec![(1, vecf32(&[3.0]))])]);
        assert_in_step(&store, 2, 2);
        assert_eq!(store.get_attr_by_idx(1, 0), None);
        assert_eq!(store.get_attr_by_idx(1, 1), Some(vecf32(&[3.0])));

        let mut attrs = FxHashMap::default();
        attrs.insert(1u64, vec![(0, Value::Int(4)), (1, Value::Null)]);
        store.import_attrs(&attrs);
        assert_in_step(&store, 2, 2);
        assert!(!store.holds_vectors());
        assert_eq!(store.get_attr_by_idx(1, 0), Some(Value::Int(4)));
    }

    /// Constraint 21: the encoding of an entity with a vector is the value's
    /// own encoding, as when the value sat in the heap, at dense and sparse
    /// ids, and decoding it puts the vector back in its store.
    #[test]
    fn vectors_encode_as_values_and_decode_into_their_store() {
        for step in [1u64, 100] {
            let max_id = 4 * step;
            let mut store = AttributeStore::new();
            let data: Vec<(u64, Vec<(u16, Value)>)> = (0..=max_id)
                .step_by(step as usize)
                .map(|id| {
                    (
                        id,
                        vec![(0, Value::Int(id as i64)), (1, vecf32(&[id as f32, 0.5]))],
                    )
                })
                .collect();
            store.import_attrs_resolved(&mut data.clone());

            let deleted = RoaringTreemap::new();
            let mut expected = Recorder::default();
            for id in 0..=max_id {
                expected.write_unsigned(id);
                if id % step == 0 {
                    expected.write_unsigned(2);
                    expected.write_unsigned(0);
                    Value::Int(id as i64).encode(&mut expected);
                    expected.write_unsigned(1);
                    vecf32(&[id as f32, 0.5]).encode(&mut expected);
                } else {
                    expected.write_unsigned(0);
                }
            }
            let mut got = Recorder::default();
            store.encode_with_range(&mut got, &deleted, max_id, max_id + 1, 0);
            assert_eq!(got.ops, expected.ops, "every {step}th id");

            let mut decoded = AttributeStore::new();
            let mut r = Replay {
                ops: got.ops.into(),
            };
            decoded.decode_with_count(&mut r, max_id + 1, 2).unwrap();
            assert_in_step(&decoded, max_id + 1, 2);
            for (id, pairs) in data {
                assert_eq!(decoded.get_all_attrs_by_id(id).collect::<Vec<_>>(), pairs);
            }
        }
    }

    /// A write's vector that nothing else holds, as a vector a query just
    /// built, is stored as it is, not copied, by SET (`insert_attrs`) and by
    /// CREATE (`import_attrs`): the store becomes its only holder once the
    /// write's value is dropped.
    #[test]
    fn a_vector_nothing_else_holds_is_stored_not_copied() {
        let writes: [fn(&mut AttributeStore, &FxHashMap<u64, Vec<(u16, Value)>>); 2] = [
            |store, attrs| {
                store.insert_attrs(attrs).unwrap();
            },
            |store, attrs| {
                store.import_attrs(attrs);
            },
        ];
        for write in writes {
            let mut store = AttributeStore::new();
            let built = SharedVector::new(&[1.0; 32]);
            let floats = (*built).as_ptr();
            let mut attrs = FxHashMap::default();
            attrs.insert(1, vec![(0, Value::VecF32(built)), (1, Value::Int(2))]);
            write(&mut store, &attrs);
            drop(attrs);
            let stored = store.vector_stores().unwrap().attribute(0).unwrap();
            let stored = stored.get(1).unwrap();
            assert_eq!((**stored).as_ptr(), floats);
            assert_eq!(stored.holders(), 1);
            assert_eq!(store.get_attr_by_idx(1, 1), Some(Value::Int(2)));
        }
    }

    /// Constraint 20 for `SET b.v = a.v`: the value read from `a` shares
    /// `a`'s stored vector, and storing it in `b` copies it into an allocation
    /// of `b`'s own, so the memory the stores report, which counts a vector
    /// once per id, is exactly what they free.
    #[test]
    fn a_vector_set_from_another_entitys_is_its_own_allocation() {
        let mut store = AttributeStore::new();
        set(&mut store, 1, &[(0, vecf32(&[1.0; 32]))]);
        let read = store.get_attr_by_idx(1, 0).unwrap();
        let stores = store.vector_stores().unwrap().attribute(0).unwrap();
        let Value::VecF32(shared) = &read else {
            panic!("a vector reads as a vecf32")
        };
        assert_eq!(
            (**shared).as_ptr(),
            (**stores.get(1).unwrap()).as_ptr(),
            "a read shares the stored vector"
        );
        set(&mut store, 2, &[(0, read)]);
        let stores = store.vector_stores().unwrap().attribute(0).unwrap();
        assert_ne!(
            (**stores.get(1).unwrap()).as_ptr(),
            (**stores.get(2).unwrap()).as_ptr(),
            "b's vector is its own allocation"
        );

        let reported = store.structural_memory_usage() - store.data.structural_memory_usage()
            + store.entity_memory_usage(1)
            + store.entity_memory_usage(2)
            - 2 * size_of::<PackedAttr>();
        let vectors = store.vectors.take();
        let count = counting_allocator::start();
        drop(vectors);
        assert_eq!(count.live_bytes(), -(reported as isize));
    }

    /// A list stored with a vector read from an entity keeps that vector's
    /// values after the entity's vector changes: the store replaces its own
    /// handle, and the list's handle keeps the old allocation.
    #[test]
    fn a_list_keeps_its_vector_after_the_attribute_changes() {
        let mut store = AttributeStore::new();
        set(&mut store, 1, &[(0, vecf32(&[1.0, 2.0]))]);
        let read = store.get_attr_by_idx(1, 0).unwrap();
        let list = Value::List(Arc::new(
            [read.clone(), Value::List(Arc::new(once(read).collect()))]
                .into_iter()
                .collect(),
        ));
        set(&mut store, 1, &[(1, list.clone())]);
        set(&mut store, 1, &[(0, vecf32(&[9.0]))]);
        assert_eq!(store.get_attr_by_idx(1, 1), Some(list));
        assert_eq!(store.get_attr_by_idx(1, 0), Some(vecf32(&[9.0])));
    }

    /// Note 3 of the vector stores: the memory report counts a stored vector
    /// once, its whole allocation under its entity, whoever else holds it. A
    /// reader's handle does not move it, as it would an amortized share.
    #[test]
    fn a_readers_handle_does_not_move_the_memory_report() {
        let mut store = AttributeStore::new();
        set(&mut store, 1, &[(0, vecf32(&[1.0; 64]))]);
        let report = |store: &AttributeStore| {
            (
                store.structural_memory_usage(),
                store.entity_memory_usage(1),
            )
        };
        let before = report(&store);
        let read = store.get_attr_by_idx(1, 0).unwrap();
        let older = store.new_version();
        assert_eq!(report(&store), before);
        assert_eq!(
            before.1,
            size_of::<PackedAttr>() + SharedVector::new(&[1.0; 64]).allocation_bytes()
        );
        drop((read, older));
    }
}
