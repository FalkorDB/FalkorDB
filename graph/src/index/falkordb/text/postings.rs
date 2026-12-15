//! A posting list: the docs holding one term, each with how often and where.
//!
//! Docs are numbered in the order they are written ([`super::docs`]), so a list only ever grows at
//! its end. It is copy-on-write: a clone is [`Arc`] bumps only, and a write leaves clones as they are.
//! The index's versions do not each have a clone, though: they share one list, and a reader takes a
//! clone of that for as long as it reads ([`super::terms`]). The last docs sit in a tail, apart from
//! the tree of full leaves before it, so a write touches the tail and nothing else; once every
//! [`LEAF_MAX`] writes the tail joins the tree. Most terms are rare, and a list of one leaf is just
//! that leaf.
//!
//! A doc that dies stays in its lists until [`PostingList::clean`] gets to them, a leaf at a time.
//!
//! # Leaf format
//!
//! A leaf is one little-endian byte blob of at most [`LEAF_MAX`] postings, sorted by doc:
//!
//! ```text
//! base: u64 | n: u16 | width: u8 | flags: u8 | docs: n × width | freqs: n × (1 or 2) | positions
//! ```
//!
//! A doc is its offset from `base` in the least width (1, 2, 4 or 8 bytes) that fits them all, so
//! a leaf is searched in place, and adding a doc splices bytes. Positions are there for exact terms
//! only ([`HAS_POSITIONS`]): a posting's are as many varints as its frequency, each the distance
//! from the one before.
//!
//! The last leaf of a list may have room for more postings ([`HAS_ROOM`]), which are then written in
//! place unless a reader has the leaf. Each part then has its own free space after it.

use std::ops::Deref;
use std::sync::Arc;

use smallvec::SmallVec;

/// Most postings a leaf holds.
pub const LEAF_MAX: usize = 128;
/// A leaf that cleaning leaves with fewer postings than this is merged with a neighbour that has
/// room.
const LEAF_MIN: usize = LEAF_MAX / 4;
/// Most bytes of positions a leaf of more than one posting holds: a doc that repeats a term
/// thousands of times should not make its neighbours' writes copy them all.
const LEAF_POSITION_BYTES: usize = 2048;
/// Most children a branch holds.
const BRANCH_MAX: usize = 32;
/// A branch with fewer children than this is merged with a neighbour that has room.
const BRANCH_MIN: usize = BRANCH_MAX / 4;

/// What an [`Arc`] allocates beside its value.
pub const ARC_COUNTS: usize = 2 * size_of::<usize>();

const HEADER: usize = 12;
/// Leaf flag: frequencies are `u16`, since some is past 255.
const WIDE_FREQS: u8 = 1;
/// Leaf flag: each posting has its positions.
const HAS_POSITIONS: u8 = 2;

/// Leaf flag: there is room for more postings, as [`Room`] says.
const HAS_ROOM: u8 = 4;
/// The fewest postings a leaf gets room for more with: copying fewer costs little, and most terms
/// have no more.
const ROOM_FROM: usize = 8;

/// The highest frequency kept, and so the most positions.
pub const FREQ_MAX: u32 = u16::MAX as u32;

/// One term in one doc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Posting<'a> {
    /// How often the term occurs, `1..=FREQ_MAX`.
    pub freq: u32,
    /// Where, ascending: `freq` of them, or none at all in a list without positions.
    pub positions: &'a [u32],
}

/// The docs holding one term; see the module docs.
#[derive(Clone, Default)]
pub struct PostingList(Root);

#[derive(Clone, Default)]
enum Root {
    #[default]
    Empty,
    /// Few enough docs for one leaf.
    Leaf(Arc<[u8]>),
    Long(Arc<Long>),
}

#[derive(Clone)]
struct Long {
    /// Every doc before the tail's.
    tree: Node,
    /// The last docs; `None` once cleaning has dropped them all.
    tail: Option<Arc<[u8]>>,
}

impl Long {
    /// Move the full tail `leaf` into the tree.
    fn seal(
        &mut self,
        leaf: Arc<[u8]>,
    ) {
        let leaf = Child {
            min: Leaf::new(&leaf).id(0),
            len: blob_len(&leaf),
            node: Node::Leaf(leaf),
        };
        if let Some(right) = self.tree.push(leaf) {
            // The root split: it and what split off go under a new one.
            let left = Child {
                min: 0,
                len: self.tree.len(),
                node: self.tree.clone(),
            };
            self.tree = Node::Branch(Arc::new(Branch {
                len: left.len + right.len,
                children: vec![left, right],
            }));
        }
    }
}

#[derive(Clone)]
enum Node {
    Leaf(Arc<[u8]>),
    Branch(Arc<Branch>),
}

#[derive(Clone)]
struct Branch {
    /// Postings below this branch.
    len: u64,
    children: Vec<Child>,
}

#[derive(Clone)]
struct Child {
    /// The least doc below `node` when it was added; cleaning may have dropped it since.
    min: u64,
    /// Postings below `node`.
    len: u64,
    node: Node,
}

// ---- leaves ----------------------------------------------------------------------------------

/// A leaf's bytes, taken apart.
#[derive(Clone, Copy)]
pub struct Leaf<'a> {
    base: u64,
    width: usize,
    flags: u8,
    ids: &'a [u8],
    freqs: &'a [u8],
    positions: &'a [u8],
}

impl<'a> Leaf<'a> {
    fn new(blob: &'a [u8]) -> Self {
        let n = usize::from(u16::from_le_bytes([blob[8], blob[9]]));
        let width = usize::from(blob[10]);
        let flags = blob[11];
        let freq_width = Self::freq_width(flags);
        // Each part, and then the space left for it, if any.
        let room = Room::of(blob);
        let (start, slots) = room.map_or((HEADER, n), |r| (HEADER + Room::BYTES, r.postings));
        let (ids, rest) = blob[start..].split_at(slots * width);
        let (freqs, rest) = rest.split_at(slots * freq_width);
        let position_bytes = room.map_or(rest.len(), |r| r.position_bytes);
        let (ids, freqs) = (&ids[..n * width], &freqs[..n * freq_width]);
        let positions = &rest[..position_bytes];
        Self {
            base: u64::from_le_bytes(blob[..8].try_into().expect("eight bytes")),
            width,
            flags,
            ids,
            freqs,
            positions,
        }
    }

    const fn freq_width(flags: u8) -> usize {
        if flags & WIDE_FREQS == 0 { 1 } else { 2 }
    }

    /// How many postings the leaf holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.ids.len() / self.width
    }

    /// Whether the leaf holds nothing: never in a list.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The id of posting `i`.
    #[must_use]
    pub fn id(
        &self,
        i: usize,
    ) -> u64 {
        let b = &self.ids[i * self.width..];
        self.base
            + match self.width {
                1 => u64::from(b[0]),
                2 => u64::from(u16::from_le_bytes([b[0], b[1]])),
                4 => u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                _ => u64::from_le_bytes(b[..8].try_into().expect("eight bytes")),
            }
    }

    /// The frequency of posting `i`.
    #[must_use]
    pub fn freq(
        &self,
        i: usize,
    ) -> u32 {
        if self.flags & WIDE_FREQS == 0 {
            u32::from(self.freqs[i])
        } else {
            u32::from(u16::from_le_bytes([
                self.freqs[2 * i],
                self.freqs[2 * i + 1],
            ]))
        }
    }

    /// Call `visit` with each posting's id and frequency, in order.
    pub fn for_each(
        &self,
        mut visit: impl FnMut(u64, u32),
    ) {
        // One loop per shape, so each reads fixed widths.
        macro_rules! run {
            ($w:literal, $read:expr) => {
                if self.flags & WIDE_FREQS == 0 {
                    for (b, &f) in self.ids.chunks_exact($w).zip(self.freqs) {
                        visit(self.base + $read(b), u32::from(f));
                    }
                } else {
                    for (b, f) in self.ids.chunks_exact($w).zip(self.freqs.chunks_exact(2)) {
                        visit(
                            self.base + $read(b),
                            u32::from(u16::from_le_bytes([f[0], f[1]])),
                        );
                    }
                }
            };
        }
        match self.width {
            1 => run!(1, |b: &[u8]| u64::from(b[0])),
            2 => run!(2, |b: &[u8]| u64::from(u16::from_le_bytes([b[0], b[1]]))),
            4 => run!(4, |b: &[u8]| u64::from(u32::from_le_bytes([
                b[0], b[1], b[2], b[3]
            ]))),
            _ => run!(8, |b: &[u8]| u64::from_le_bytes(
                b.try_into().expect("eight bytes")
            )),
        }
    }

    /// The first posting from `from` on whose id is at least `id`; `len()` if none.
    fn lower_bound(
        &self,
        from: usize,
        id: u64,
    ) -> usize {
        // At the width of the leaf, so each step is one load and one comparison.
        let offset = id.saturating_sub(self.base);
        let ids = self.ids;
        match self.width {
            1 => first_from(ids, from, u8::try_from(offset).ok(), u8::from_le_bytes),
            2 => first_from(ids, from, u16::try_from(offset).ok(), u16::from_le_bytes),
            4 => first_from(ids, from, u32::try_from(offset).ok(), u32::from_le_bytes),
            _ => first_from(ids, from, Some(offset), u64::from_le_bytes),
        }
    }

    /// The bytes of posting `i`'s positions.
    fn position_bytes(
        &self,
        i: usize,
    ) -> &'a [u8] {
        if self.flags & HAS_POSITIONS == 0 {
            return &[];
        }
        let before: usize = (0..i).map(|k| self.freq(k) as usize).sum();
        let start = varints_len(self.positions, before);
        let rest = &self.positions[start..];
        &rest[..varints_len(rest, self.freq(i) as usize)]
    }

    /// Posting `i`'s positions, ascending, into `out`, emptied first.
    pub fn positions(
        &self,
        i: usize,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let mut bytes = self.position_bytes(i);
        let mut at = 0;
        while !bytes.is_empty() {
            at += read_varint(&mut bytes);
            out.push(at);
        }
    }
}

/// What a leaf with [`HAS_ROOM`] has after its header.
#[derive(Clone, Copy)]
struct Room {
    /// How many docs and frequencies it has space for.
    postings: usize,
    /// How many bytes its positions take, the rest of the leaf being free.
    position_bytes: usize,
}

impl Room {
    const BYTES: usize = 4;

    fn of(blob: &[u8]) -> Option<Self> {
        (blob[11] & HAS_ROOM != 0).then(|| Self {
            postings: usize::from(u16::from_le_bytes([blob[HEADER], blob[HEADER + 1]])),
            position_bytes: usize::from(u16::from_le_bytes([blob[HEADER + 2], blob[HEADER + 3]])),
        })
    }

    fn encode(
        self,
        out: &mut [u8; Self::BYTES],
    ) {
        out[..2].copy_from_slice(&(self.postings as u16).to_le_bytes());
        out[2..].copy_from_slice(&(self.position_bytes as u16).to_le_bytes());
    }

    fn write(
        self,
        blob: &mut [u8],
    ) {
        let out = blob[HEADER..]
            .first_chunk_mut()
            .expect("a leaf with room says how much");
        self.encode(out);
    }
}

/// The first of the ascending `W`-byte numbers of `ids`, from number `from` on, that is at least
/// `offset`; how many there are if none, or if `offset` is `None`: more than `W` bytes hold.
#[inline]
fn first_from<const W: usize, T: Ord>(
    ids: &[u8],
    from: usize,
    offset: Option<T>,
    read: impl Fn([u8; W]) -> T,
) -> usize {
    let (ids, _) = ids.as_chunks::<W>();
    let Some(offset) = offset else {
        return ids.len();
    };
    let before = |b: &[u8; W]| read(*b) < offset;
    // A walk over many docs mostly lands a few numbers on.
    let near = (from + 4).min(ids.len());
    (from..near)
        .find(|&i| !before(&ids[i]))
        .unwrap_or_else(|| near + ids[near..].partition_point(before))
}

/// Reads the positions of a list's postings one posting after another.
///
/// They are stored one after another too, each as long as its frequency says, so it goes on from
/// where the last one ended rather than from the start of the leaf.
#[derive(Clone, Copy, Default)]
pub struct Positions {
    /// The leaf's first doc, which no other leaf of the list has.
    leaf: Option<u64>,
    /// The posting whose positions start at byte `start`.
    slot: usize,
    start: usize,
}

impl Positions {
    /// Posting `i` of `leaf`'s positions, ascending, into `out`, emptied first.
    pub fn read(
        &mut self,
        leaf: &Leaf<'_>,
        i: usize,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if leaf.flags & HAS_POSITIONS == 0 {
            return;
        }
        if self.leaf != Some(leaf.base) || i < self.slot {
            *self = Self {
                leaf: Some(leaf.base),
                ..Self::default()
            };
        }
        let between: usize = (self.slot..i).map(|k| leaf.freq(k) as usize).sum();
        self.start += varints_len(&leaf.positions[self.start..], between);
        self.slot = i;
        let mut bytes = &leaf.positions[self.start..];
        let mut at = 0;
        for _ in 0..leaf.freq(i) {
            at += read_varint(&mut bytes);
            out.push(at);
        }
    }
}

/// How many postings the leaf `blob` holds.
fn blob_len(blob: &[u8]) -> u64 {
    u64::from(u16::from_le_bytes([blob[8], blob[9]]))
}

/// How many bytes the first `n` varints of `bytes` take.
fn varints_len(
    bytes: &[u8],
    n: usize,
) -> usize {
    let (mut left, mut at) = (n, 0);
    // A varint ends at a byte below 0x80: count those a word at a time.
    while left >= 8 && at + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
        left -= (!word & 0x8080_8080_8080_8080).count_ones() as usize;
        at += 8;
    }
    while left > 0 {
        left -= usize::from(bytes[at] < 0x80);
        at += 1;
    }
    at
}

fn read_varint(bytes: &mut &[u8]) -> u32 {
    let (mut v, mut shift) = (0, 0);
    loop {
        let b = bytes[0];
        *bytes = &bytes[1..];
        v |= u32::from(b & 0x7f) << shift;
        if b < 0x80 {
            return v;
        }
        shift += 7;
    }
}

fn push_varint(
    out: &mut impl Extend<u8>,
    mut v: u32,
) {
    while v >= 0x80 {
        out.extend([v as u8 | 0x80]);
        v >>= 7;
    }
    out.extend([v as u8]);
}

fn push_positions(
    out: &mut impl Extend<u8>,
    positions: &[u32],
) {
    let mut last = 0;
    for &p in positions {
        push_varint(out, p - last);
        last = p;
    }
}

/// The least width an id `offset` from its leaf's base fits.
const fn width_of(offset: u64) -> usize {
    match offset {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xffff_ffff => 4,
        _ => 8,
    }
}

/// `parts` one after another in one shared blob, written once.
fn blob(parts: &[&[u8]]) -> Arc<[u8]> {
    let len = parts.iter().map(|p| p.len()).sum();
    let mut out = Arc::<[u8]>::new_uninit_slice(len);
    let slots = Arc::get_mut(&mut out).expect("just made");
    let mut at = 0;
    for part in parts {
        slots[at..at + part.len()].write_copy_of_slice(part);
        at += part.len();
    }
    // SAFETY: the parts' lengths sum to `len`, so every byte was written above.
    unsafe { out.assume_init() }
}

fn header(
    base: u64,
    n: usize,
    width: usize,
    flags: u8,
) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(&base.to_le_bytes());
    h[8..10].copy_from_slice(&u16::try_from(n).expect("at most LEAF_MAX").to_le_bytes());
    h[10] = width as u8;
    h[11] = flags;
    h
}

/// Postings being laid out as leaves.
#[derive(Default)]
struct Postings {
    ids: Vec<u64>,
    freqs: Vec<u32>,
    positions: Vec<u8>,
    /// Where each posting's positions end.
    ends: Vec<usize>,
    has_positions: bool,
}

impl Postings {
    fn push(
        &mut self,
        id: u64,
        freq: u32,
        positions: &[u8],
    ) {
        self.ids.push(id);
        self.freqs.push(freq);
        self.positions.extend_from_slice(positions);
        self.ends.push(self.positions.len());
    }

    /// Take `leaf`'s postings whose doc is to `keep`.
    fn extend(
        &mut self,
        leaf: &Leaf<'_>,
        keep: impl Fn(u64) -> bool,
    ) {
        let mut positions = leaf.positions;
        leaf.for_each(|id, freq| {
            let n = if leaf.flags & HAS_POSITIONS == 0 {
                0
            } else {
                varints_len(positions, freq as usize)
            };
            let (mine, rest) = positions.split_at(n);
            if keep(id) {
                self.push(id, freq, mine);
            }
            positions = rest;
        });
    }

    /// The postings `range` as one leaf.
    fn leaf(
        &self,
        range: std::ops::Range<usize>,
    ) -> Arc<[u8]> {
        let ids = &self.ids[range.clone()];
        let freqs = &self.freqs[range.clone()];
        let base = ids[0];
        let width = width_of(ids[ids.len() - 1] - base);
        let wide = freqs.iter().any(|&f| f > 255);
        let flags =
            if wide { WIDE_FREQS } else { 0 } | if self.has_positions { HAS_POSITIONS } else { 0 };
        let mut id_bytes = [0u8; LEAF_MAX * 8];
        for (slot, id) in id_bytes.chunks_exact_mut(width).zip(ids) {
            slot.copy_from_slice(&(id - base).to_le_bytes()[..width]);
        }
        let freq_width = Leaf::freq_width(flags);
        let mut freq_bytes = [0u8; LEAF_MAX * 2];
        for (slot, f) in freq_bytes.chunks_exact_mut(freq_width).zip(freqs) {
            slot.copy_from_slice(&f.to_le_bytes()[..freq_width]);
        }
        let from = range.start.checked_sub(1).map_or(0, |i| self.ends[i]);
        blob(&[
            &header(base, ids.len(), width, flags),
            &id_bytes[..ids.len() * width],
            &freq_bytes[..ids.len() * freq_width],
            &self.positions[from..self.ends[range.end - 1]],
        ])
    }
}

/// A leaf of one posting.
fn single(
    id: u64,
    posting: Posting<'_>,
) -> Arc<[u8]> {
    let mut out = Postings {
        has_positions: !posting.positions.is_empty(),
        ..Postings::default()
    };
    let mut encoded = Vec::with_capacity(posting.positions.len() * 2);
    push_positions(&mut encoded, posting.positions);
    out.push(id, posting.freq, &encoded);
    out.leaf(0..1)
}

/// Add a posting for doc `id`, past all of its docs, to the leaf `blob`; `false` if it is full. It
/// is written in place if there is room and no reader has the leaf.
fn append(
    blob: &mut Arc<[u8]>,
    id: u64,
    posting: Posting<'_>,
) -> bool {
    let mut encoded: SmallVec<[u8; 64]> = SmallVec::new();
    push_positions(&mut encoded, posting.positions);
    let leaf = Leaf::new(blob);
    let n = leaf.len();
    if n == LEAF_MAX || leaf.positions.len() + encoded.len() > LEAF_POSITION_BYTES {
        return false;
    }
    let offset = id - leaf.base;
    let flags = leaf.flags | if posting.freq > 255 { WIDE_FREQS } else { 0 };
    let width = leaf.width.max(width_of(offset));
    if (width, flags) != (leaf.width, leaf.flags) {
        // The layout widens.
        let mut out = Postings {
            has_positions: leaf.flags & HAS_POSITIONS != 0,
            ..Postings::default()
        };
        out.extend(&leaf, |_| true);
        out.push(id, posting.freq, &encoded);
        *blob = out.leaf(0..n + 1);
        return true;
    }
    let sizes = [width, Leaf::freq_width(flags)];
    let values = [offset.to_le_bytes(), u64::from(posting.freq).to_le_bytes()];
    let used = leaf.positions.len();
    if let Some(room) = Room::of(blob)
        && n < room.postings
        && let Some(bytes) = Arc::get_mut(blob)
        && let mut at = HEADER + Room::BYTES
        && at + room.postings * (sizes[0] + sizes[1]) + used + encoded.len() <= bytes.len()
    {
        for (size, value) in sizes.into_iter().zip(values) {
            bytes[at + n * size..][..size].copy_from_slice(&value[..size]);
            at += room.postings * size;
        }
        bytes[at + used..][..encoded.len()].copy_from_slice(&encoded);
        bytes[8..10].copy_from_slice(&(n as u16 + 1).to_le_bytes());
        Room {
            postings: room.postings,
            position_bytes: used + encoded.len(),
        }
        .write(bytes);
        return true;
    }
    let leaf = Leaf::new(blob);
    let base = leaf.base;
    let new = if n + 1 < ROOM_FROM {
        self::blob(&[
            &header(base, n + 1, width, flags & !HAS_ROOM),
            leaf.ids,
            &values[0][..width],
            leaf.freqs,
            &values[1][..sizes[1]],
            leaf.positions,
            &encoded,
        ])
    } else {
        // Half as much again: what stays empty is a part of one leaf for each term.
        let room = Room {
            postings: ((n + 1) * 3 / 2).min(LEAF_MAX),
            position_bytes: used + encoded.len(),
        };
        let empty = [0; LEAF_MAX * 8];
        let left = room.postings - n - 1;
        let mut about = [0; Room::BYTES];
        room.encode(&mut about);
        self::blob(&[
            &header(base, n + 1, width, flags | HAS_ROOM),
            &about,
            leaf.ids,
            &values[0][..width],
            &empty[..left * width],
            leaf.freqs,
            &values[1][..sizes[1]],
            &empty[..left * sizes[1]],
            leaf.positions,
            &encoded,
            &empty[..(room.position_bytes / 2).min(empty.len())],
        ])
    };
    *blob = new;
    true
}

/// `blob` without the room for more.
fn packed(blob: Arc<[u8]>) -> Arc<[u8]> {
    let leaf = Leaf::new(&blob);
    if leaf.flags & HAS_ROOM == 0 {
        return blob;
    }
    self::blob(&[
        &header(leaf.base, leaf.len(), leaf.width, leaf.flags & !HAS_ROOM),
        leaf.ids,
        leaf.freqs,
        leaf.positions,
    ])
}

/// What cleaning one leaf came to.
enum Cleaned {
    /// All of its docs are alive.
    Same,
    /// The leaf without its dead docs.
    Less(Arc<[u8]>),
    /// None is alive.
    Empty,
}

fn cleaned(
    blob: &[u8],
    alive: &impl Fn(u64) -> bool,
) -> Cleaned {
    let leaf = Leaf::new(blob);
    let mut dead = 0;
    leaf.for_each(|id, _| dead += usize::from(!alive(id)));
    if dead == 0 {
        return Cleaned::Same;
    }
    if dead == leaf.len() {
        return Cleaned::Empty;
    }
    let mut out = Postings {
        has_positions: leaf.flags & HAS_POSITIONS != 0,
        ..Postings::default()
    };
    out.extend(&leaf, alive);
    Cleaned::Less(out.leaf(0..out.ids.len()))
}

// ---- the tree ----------------------------------------------------------------------------------

impl Node {
    fn len(&self) -> u64 {
        match self {
            Self::Leaf(blob) => blob_len(blob),
            Self::Branch(b) => b.len,
        }
    }

    /// Add `leaf`, whose docs come after all of this node's. A node that had to split off to the
    /// right is returned.
    fn push(
        &mut self,
        leaf: Child,
    ) -> Option<Child> {
        match self {
            Self::Leaf(_) => Some(leaf),
            Self::Branch(b) => {
                let b = Arc::make_mut(b);
                b.len += leaf.len;
                let last = b.children.last_mut().expect("a branch has children");
                let added = leaf.len;
                let mut split = last.node.push(leaf);
                last.len += added - split.as_ref().map_or(0, |s| s.len);
                if b.children.len() == BRANCH_MAX
                    && let Some(child) = split.take()
                {
                    b.len -= child.len;
                    return Some(Child {
                        min: child.min,
                        len: child.len,
                        node: Self::Branch(Arc::new(Branch {
                            len: child.len,
                            children: vec![child],
                        })),
                    });
                }
                b.children.extend(split);
                None
            }
        }
    }

    /// The leaf for doc `from`, and where the leaf after it starts, if this node has one.
    fn leaf_at(
        &self,
        from: u64,
    ) -> (&Arc<[u8]>, Option<u64>) {
        let (mut node, mut next) = (self, None);
        loop {
            match node {
                Self::Leaf(blob) => return (blob, next),
                Self::Branch(b) => {
                    let i = b.child_at(from);
                    next = b.children.get(i + 1).map(|c| c.min).or(next);
                    node = &b.children[i].node;
                }
            }
        }
    }

    /// Put `new` in place of the leaf for doc `from`; `false` if nothing is left of this node.
    fn replace(
        &mut self,
        from: u64,
        new: Option<Arc<[u8]>>,
    ) -> bool {
        match self {
            Self::Leaf(blob) => new.is_some_and(|new| {
                *blob = new;
                true
            }),
            Self::Branch(b) => {
                let b = Arc::make_mut(b);
                let i = b.child_at(from);
                let child = &mut b.children[i];
                if child.node.replace(from, new) {
                    child.len = child.node.len();
                    if child.node.is_underfull() {
                        b.merge_at(i);
                    }
                } else {
                    b.children.remove(i);
                }
                b.len = b.children.iter().map(|c| c.len).sum();
                !b.children.is_empty()
            }
        }
    }

    /// This node and `next`, its neighbour to the right, as one, if they fit in one.
    fn merged(
        &self,
        next: &Self,
    ) -> Option<Self> {
        match (self, next) {
            (Self::Leaf(a), Self::Leaf(b)) => {
                let (a, b) = (Leaf::new(a), Leaf::new(b));
                if a.len() + b.len() > LEAF_MAX
                    || a.positions.len() + b.positions.len() > LEAF_POSITION_BYTES
                {
                    return None;
                }
                let mut out = Postings {
                    has_positions: a.flags & HAS_POSITIONS != 0,
                    ..Postings::default()
                };
                out.extend(&a, |_| true);
                out.extend(&b, |_| true);
                Some(Self::Leaf(out.leaf(0..out.ids.len())))
            }
            (Self::Branch(a), Self::Branch(b))
                if a.children.len() + b.children.len() <= BRANCH_MAX =>
            {
                Some(Self::Branch(Arc::new(Branch {
                    len: a.len + b.len,
                    children: a.children.iter().chain(&b.children).cloned().collect(),
                })))
            }
            _ => None,
        }
    }

    fn is_underfull(&self) -> bool {
        match self {
            Self::Leaf(blob) => Leaf::new(blob).len() < LEAF_MIN,
            Self::Branch(b) => b.children.len() < BRANCH_MIN,
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Leaf(blob) => ARC_COUNTS + blob.len(),
            Self::Branch(b) => {
                ARC_COUNTS
                    + size_of::<Branch>()
                    + b.children.capacity() * size_of::<Child>()
                    + b.children
                        .iter()
                        .map(|c| c.node.heap_bytes())
                        .sum::<usize>()
            }
        }
    }
}

impl Branch {
    /// The child doc `id` belongs to.
    fn child_at(
        &self,
        id: u64,
    ) -> usize {
        self.children
            .partition_point(|c| c.min <= id)
            .saturating_sub(1)
    }

    /// Merge the underfull child `i` with the neighbour that has room, if one has.
    fn merge_at(
        &mut self,
        i: usize,
    ) {
        for left in [Some(i), i.checked_sub(1)].into_iter().flatten() {
            if let Some(next) = self.children.get(left + 1)
                && let Some(node) = self.children[left].node.merged(&next.node)
            {
                self.children[left].len = node.len();
                self.children[left].node = node;
                self.children.remove(left + 1);
                return;
            }
        }
    }
}

/// A list as one version of the index sees it: a copy of the shared list, which later versions may
/// have gone on writing in ([`super::terms::Term`]).
///
/// It may hold docs that came after the version. They read as dead there, since its doc table does
/// not have them, and [`Self::len`] leaves them out.
pub struct Snapshot {
    list: PostingList,
    len: usize,
}

impl Snapshot {
    /// `list` for a version whose last doc is `last`.
    #[must_use]
    pub fn new(
        list: PostingList,
        last: u64,
    ) -> Self {
        let len = list.len_until(last);
        Self { list, len }
    }

    /// How many docs of the version, or before it, hold the term, the dead not yet cleaned away
    /// among them. It stays what it is however the shared list grows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether [`Self::len`] is 0.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for Snapshot {
    type Target = PostingList;

    fn deref(&self) -> &PostingList {
        &self.list
    }
}

impl PostingList {
    /// How many of the docs are numbered `last` or below.
    #[must_use]
    pub fn len_until(
        &self,
        last: u64,
    ) -> usize {
        let in_leaf = |blob: &[u8]| {
            let leaf = Leaf::new(blob);
            // Not `lower_bound`, which is only inlined in the seek it is for while nothing else calls
            // it. And mostly the last doc is the version's.
            let mut len = leaf.len();
            while len > 0 && leaf.id(len - 1) > last {
                len -= 1;
            }
            len
        };
        let long = match &self.0 {
            Root::Empty => return 0,
            Root::Leaf(blob) => return in_leaf(blob),
            Root::Long(long) => long,
        };
        if let Some(tail) = &long.tail
            && Leaf::new(tail).id(0) <= last
        {
            return long.tree.len() as usize + in_leaf(tail);
        }
        let (mut node, mut before) = (&long.tree, 0);
        loop {
            match node {
                Node::Leaf(blob) => return before + in_leaf(blob),
                Node::Branch(b) => {
                    let i = b.child_at(last);
                    before += b.children[..i]
                        .iter()
                        .map(|c| c.len as usize)
                        .sum::<usize>();
                    node = &b.children[i].node;
                }
            }
        }
    }

    /// How many docs hold the term, the dead not yet cleaned away among them.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            Root::Empty => 0,
            Root::Leaf(blob) => blob_len(blob) as usize,
            Root::Long(long) => {
                (long.tree.len() + long.tail.as_deref().map_or(0, blob_len)) as usize
            }
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        matches!(self.0, Root::Empty)
    }

    /// The highest doc number in the list, unless it ends in a leaf cleaning left without a tail.
    fn last(&self) -> Option<u64> {
        let blob = match &self.0 {
            Root::Empty => return None,
            Root::Leaf(blob) => blob,
            Root::Long(long) => long.tail.as_ref()?,
        };
        let leaf = Leaf::new(blob);
        Some(leaf.id(leaf.len() - 1))
    }

    /// Add doc `id`, whose number is above every doc's the list has held.
    pub fn push(
        &mut self,
        id: u64,
        posting: Posting<'_>,
    ) {
        debug_assert!(
            (1..=FREQ_MAX).contains(&posting.freq)
                && (posting.positions.is_empty()
                    || posting.positions.len() == posting.freq as usize),
            "a position for each occurrence, or none"
        );
        debug_assert!(
            self.last().is_none_or(|last| last < id),
            "docs come in the order of their numbers"
        );
        match &mut self.0 {
            Root::Empty => self.0 = Root::Leaf(single(id, posting)),
            Root::Leaf(blob) => {
                if !append(blob, id, posting) {
                    self.0 = Root::Long(Arc::new(Long {
                        tree: Node::Leaf(packed(blob.clone())),
                        tail: Some(single(id, posting)),
                    }));
                }
            }
            Root::Long(long) => {
                let long = Arc::make_mut(long);
                let added = long
                    .tail
                    .as_mut()
                    .is_some_and(|tail| append(tail, id, posting));
                if !added && let Some(full) = long.tail.replace(single(id, posting)) {
                    long.seal(packed(full));
                }
            }
        }
    }

    /// Whether the list is one leaf at most.
    #[must_use]
    pub const fn is_short(&self) -> bool {
        !matches!(self.0, Root::Long(_))
    }

    /// Drop the dead docs of the leaf for doc `from`, and say where the next leaf starts, if there
    /// is one. Starting at 0 and going on from there visits the whole list, a leaf at a time.
    pub fn clean(
        &mut self,
        from: u64,
        alive: &impl Fn(u64) -> bool,
    ) -> Option<u64> {
        match &mut self.0 {
            Root::Empty => None,
            Root::Leaf(blob) => {
                match cleaned(blob, alive) {
                    Cleaned::Same => {}
                    Cleaned::Less(new) => *blob = new,
                    Cleaned::Empty => self.0 = Root::Empty,
                }
                None
            }
            Root::Long(long) => {
                let tail_min = long.tail.as_deref().map(|tail| Leaf::new(tail).id(0));
                if let Some(tail) = &long.tail
                    && tail_min.is_some_and(|min| from >= min)
                {
                    let new = match cleaned(tail, alive) {
                        Cleaned::Same => return None,
                        Cleaned::Less(new) => Some(new),
                        Cleaned::Empty => None,
                    };
                    Arc::make_mut(long).tail = new;
                    return None;
                }
                let (leaf, next) = long.tree.leaf_at(from);
                let next = next.or(tail_min);
                let new = match cleaned(leaf, alive) {
                    Cleaned::Same => return next,
                    Cleaned::Less(new) => Some(new),
                    Cleaned::Empty => None,
                };
                let long = Arc::make_mut(long);
                if long.tree.replace(from, new) {
                    // A root with one child is that child.
                    while let Node::Branch(b) = &long.tree
                        && let [only] = &b.children[..]
                    {
                        long.tree = only.node.clone();
                    }
                } else {
                    self.0 = long.tail.take().map_or(Root::Empty, Root::Leaf);
                }
                next
            }
        }
    }

    /// Call `visit` with each leaf, in order.
    pub fn for_each_leaf<'a>(
        &'a self,
        mut visit: impl FnMut(Leaf<'a>),
    ) {
        fn walk<'a>(
            node: &'a Node,
            visit: &mut impl FnMut(Leaf<'a>),
        ) {
            match node {
                Node::Leaf(blob) => visit(Leaf::new(blob)),
                Node::Branch(b) => {
                    for c in &b.children {
                        walk(&c.node, visit);
                    }
                }
            }
        }
        match &self.0 {
            Root::Empty => {}
            Root::Leaf(blob) => visit(Leaf::new(blob)),
            Root::Long(long) => {
                walk(&long.tree, &mut visit);
                if let Some(tail) = &long.tail {
                    visit(Leaf::new(tail));
                }
            }
        }
    }

    /// A reader that looks up docs one after another, in ascending order.
    #[must_use]
    pub const fn seeker(&self) -> Seeker<'_> {
        Seeker {
            list: self,
            leaf: None,
            end: 0,
            at: 0,
        }
    }

    /// Heap bytes of the list: every node it reaches, shared or not.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match &self.0 {
            Root::Empty => 0,
            Root::Leaf(blob) => ARC_COUNTS + blob.len(),
            Root::Long(long) => {
                ARC_COUNTS
                    + size_of::<Long>()
                    + long.tree.heap_bytes()
                    + long.tail.as_ref().map_or(0, |t| ARC_COUNTS + t.len())
            }
        }
    }
}

/// Looks docs up in a [`PostingList`] in ascending order, staying in the leaf it is in while it
/// can.
pub struct Seeker<'a> {
    list: &'a PostingList,
    leaf: Option<Leaf<'a>>,
    /// Ids below this belong to `leaf`.
    end: u64,
    at: usize,
}

impl<'a> Seeker<'a> {
    /// The leaf and slot of doc `id`'s posting, if it has one. Ids must not go back.
    pub fn seek(
        &mut self,
        id: u64,
    ) -> Option<(Leaf<'a>, usize)> {
        let leaf = match self.leaf {
            Some(leaf) if id < self.end => leaf,
            _ => self.descend(id)?,
        };
        self.at = leaf.lower_bound(self.at, id);
        (self.at < leaf.len() && leaf.id(self.at) == id).then_some((leaf, self.at))
    }

    /// Go to the leaf `blob`, which holds the ids below `end`.
    fn enter(
        &mut self,
        blob: &'a [u8],
        end: u64,
    ) -> Leaf<'a> {
        let leaf = Leaf::new(blob);
        self.leaf = Some(leaf);
        self.end = end;
        self.at = 0;
        leaf
    }

    fn descend(
        &mut self,
        id: u64,
    ) -> Option<Leaf<'a>> {
        let mut node = match &self.list.0 {
            Root::Empty => return None,
            Root::Leaf(blob) => return Some(self.enter(blob, u64::MAX)),
            Root::Long(long) => {
                if let Some(tail) = &long.tail {
                    let leaf = Leaf::new(tail);
                    if id >= leaf.id(0) {
                        return Some(self.enter(tail, u64::MAX));
                    }
                    self.end = leaf.id(0);
                } else {
                    self.end = u64::MAX;
                }
                &long.tree
            }
        };
        loop {
            match node {
                Node::Leaf(blob) => return Some(self.enter(blob, self.end)),
                Node::Branch(b) => {
                    let i = b.child_at(id);
                    if let Some(next) = b.children.get(i + 1) {
                        self.end = next.min;
                    }
                    node = &b.children[i].node;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    type Model = BTreeMap<u64, (u32, Vec<u32>)>;

    struct Rng(u64);

    impl Rng {
        fn next(
            &mut self,
            below: u64,
        ) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % below
        }
    }

    fn contents(list: &PostingList) -> Model {
        let mut out = Model::new();
        list.for_each_leaf(|leaf| {
            assert!(!leaf.is_empty() && leaf.len() <= LEAF_MAX);
            let mut i = 0;
            leaf.for_each(|id, freq| {
                assert_eq!((id, freq), (leaf.id(i), leaf.freq(i)));
                let mut positions = Vec::new();
                leaf.positions(i, &mut positions);
                assert!(out.insert(id, (freq, positions)).is_none());
                i += 1;
            });
        });
        assert!(out.keys().is_sorted());
        out
    }

    /// Every branch's counts and separators are right, and its leaves are equally deep.
    fn check_shape(list: &PostingList) {
        fn walk(
            node: &Node,
            lo: u64,
            hi: u64,
        ) -> usize {
            match node {
                Node::Leaf(blob) => {
                    let leaf = Leaf::new(blob);
                    assert!(leaf.id(0) >= lo && leaf.id(leaf.len() - 1) < hi);
                    1
                }
                Node::Branch(b) => {
                    assert!((1..=BRANCH_MAX).contains(&b.children.len()));
                    assert_eq!(b.len, b.children.iter().map(|c| c.len).sum::<u64>());
                    let depths: Vec<usize> = b
                        .children
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            assert_eq!(c.len, c.node.len());
                            let lo = if i == 0 { lo } else { c.min };
                            let hi = b.children.get(i + 1).map_or(hi, |n| n.min);
                            walk(&c.node, lo, hi)
                        })
                        .collect();
                    assert!(depths.windows(2).all(|w| w[0] == w[1]), "even depth");
                    depths[0] + 1
                }
            }
        }
        if let Root::Long(long) = &list.0 {
            let hi = long.tail.as_ref().map_or(u64::MAX, |t| Leaf::new(t).id(0));
            walk(&long.tree, 0, hi);
        }
    }

    /// Docs come, die and are cleaned away at random. A list holds every live doc as written and
    /// nothing never written, a full pass of cleaning leaves exactly the live ones, and versions
    /// held through it all still read as they did.
    fn run_model(
        seed: u64,
        step: u64,
        positions: bool,
        die_of_100: u64,
    ) {
        let mut rng = Rng(seed);
        let mut list = PostingList::default();
        let mut written = Model::new();
        let mut dead = BTreeSet::new();
        let mut held: Vec<(PostingList, Model)> = Vec::new();
        let (mut id, mut cursor) = (1, 0);
        for round in 0..20_000 {
            id += 1 + rng.next(step);
            let freq = match rng.next(40) {
                0 => 256 + rng.next(300) as u32,
                n => 1 + n as u32 % 4,
            };
            let mut at = 0;
            let places: Vec<u32> = (0..if positions { freq } else { 0 })
                .map(|_| {
                    at += 1 + rng.next(300) as u32;
                    at
                })
                .collect();
            list.push(
                id,
                Posting {
                    freq,
                    positions: &places,
                },
            );
            written.insert(id, (freq, places));
            if rng.next(100) < die_of_100
                && let Some((&old, _)) = written.range(rng.next(id)..).next()
            {
                dead.insert(old);
                let alive = |id| !dead.contains(&id);
                cursor = list.clean(cursor, &alive).unwrap_or(0);
            }
            if round % 1_000 == 0 {
                check_shape(&list);
                let now = contents(&list);
                assert_eq!(now.len(), list.len());
                for (id, p) in &now {
                    assert_eq!(written.get(id), Some(p));
                }
                assert!(
                    written
                        .keys()
                        .all(|id| now.contains_key(id) || dead.contains(id))
                );
                held.push((list.clone(), now));
            }
        }
        let alive = |id| !dead.contains(&id);
        let mut from = Some(0);
        while let Some(at) = from {
            from = list.clean(at, &alive);
        }
        check_shape(&list);
        written.retain(|id, _| !dead.contains(id));
        assert_eq!(contents(&list), written);
        assert_eq!(list.len(), written.len());
        for (list, then) in &held {
            assert_eq!(&contents(list), then);
        }
        let mut from = Some(0);
        while let Some(at) = from {
            from = list.clean(at, &|_| false);
        }
        assert!(list.is_empty());
    }

    #[test]
    fn matches_a_model_as_docs_come_and_die() {
        for (seed, step) in [(1, 1), (2, 300), (3, 100_000), (4, 1 << 34)] {
            run_model(seed, step, true, 60);
            run_model(seed + 10, step, false, 95);
            run_model(seed + 20, step, true, 100);
        }
    }

    /// Docs written one after another fill their leaves.
    #[test]
    fn writes_fill_leaves() {
        let mut list = PostingList::default();
        for id in 0..10_000 {
            list.push(
                id,
                Posting {
                    freq: 1,
                    positions: &[1],
                },
            );
        }
        let mut leaves = 0;
        list.for_each_leaf(|_| leaves += 1);
        assert_eq!(leaves, 10_000_usize.div_ceil(LEAF_MAX));
        check_shape(&list);
    }

    #[test]
    fn seeks_find_exactly_what_is_there() {
        let mut list = PostingList::default();
        let mut rng = Rng(9);
        let mut model = BTreeMap::new();
        let mut id = 0;
        for _ in 0..4_000 {
            id += 1 + rng.next(9);
            let freq = 1 + rng.next(5) as u32;
            list.push(
                id,
                Posting {
                    freq,
                    positions: &[],
                },
            );
            model.insert(id, freq);
        }
        for step in [1, 7, 300, 9_000] {
            let mut seeker = list.seeker();
            for id in (0..22_000).step_by(step) {
                assert_eq!(
                    seeker.seek(id).map(|(leaf, i)| leaf.freq(i)),
                    model.get(&id).copied(),
                    "{id}"
                );
            }
        }
        assert!(PostingList::default().seeker().seek(3).is_none());
    }
}
