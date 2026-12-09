//! The string-keyed page: `(string, doc)` tuples, each string stored once.
//!
//! ```text
//! leaf    := header offset:u32le{⌈groups / RESTART_EVERY⌉} group*
//! header  := tuples:u16le groups:u16le
//! group   := shared:varint suffix_len:varint suffix:[u8] docs:varint delta:varint{docs}
//! ```
//!
//! A *group* is one distinct string and the docs that hold it, in order. A string is stored as the
//! bytes it does not share with the string before it, so a run of similar strings costs little;
//! its docs are varint deltas, the first from 0. Every [`RESTART_EVERY`]th string is stored whole
//! and its offset kept after the header, so a seek binary-searches those and decodes at most that
//! many strings.
//!
//! Strings sort by their bytes, which for UTF-8 is codepoint order, the order Cypher compares
//! strings in. A page closes at [`LEAF_MAX`] tuples or [`LEAF_BYTES`] encoded bytes, whichever comes
//! first, counted exactly as they are written ([`PageWriter`]); one string longer than that gets a
//! page of its own. A string held by more entities than a page takes is split across pages at a
//! doc boundary.

use std::iter::Peekable;
use std::ops::Range;
use std::slice;
use std::sync::Arc;

use arcstr::ArcStr;

pub use super::page::LEAF_MAX;
use super::page::{Combined, Page, PageInsert, Tuple};

/// Bytes a page stays under, unless one string alone is longer.
pub const LEAF_BYTES: usize = 4096;
/// A page under both of these is merged with a neighbour.
const LEAF_MIN: usize = LEAF_MAX / 4;
const LEAF_MIN_BYTES: usize = LEAF_BYTES / 4;
/// Every this many strings, a page stores one whole and records where.
pub(super) const RESTART_EVERY: usize = 16;

/// A page of `(string, doc)` tuples: its bytes, header included. `Clone` is an `Arc` bump.
#[derive(Clone)]
pub struct StrLeaf {
    pub(super) blob: Arc<[u8]>,
}

/// One string and its docs, sorted and distinct: a page's group, decoded. Only the rare paths
/// (combining two pages, rebalancing the last page of a build) work on groups; the write paths
/// stream tuples through a [`PageWriter`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    key: Vec<u8>,
    docs: Vec<u64>,
}

// ---- varints ------------------------------------------------------------------------------------

fn put_varint(
    out: &mut Vec<u8>,
    mut v: u64,
) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Bytes [`put_varint`] writes for `v`.
const fn varint_len(v: u64) -> usize {
    (64 - (v | 1).leading_zeros() as usize).div_ceil(7)
}

pub(super) fn get_varint(
    blob: &[u8],
    pos: &mut usize,
) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = blob[*pos];
        *pos += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return v;
        }
        shift += 7;
    }
}

/// How many leading bytes `a` and `b` share. Bytes, not characters: the tree orders strings by
/// their UTF-8 bytes, and a suffix may start inside a character.
fn common_prefix(
    a: &[u8],
    b: &[u8],
) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

// ---- the byte format ----------------------------------------------------------------------------

/// A page's header: how many tuples and groups it holds. Fixed width, so [`Page::count`] is a read
/// of two bytes; the restart offsets follow it, one per [`RESTART_EVERY`] groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Header {
    pub(super) tuples: usize,
    pub(super) groups: usize,
}

impl Header {
    /// Bytes the header takes.
    const SIZE: usize = 4;

    pub(super) fn read(blob: &[u8]) -> Self {
        // An empty page is an empty blob: nothing to store, not even a header.
        if blob.is_empty() {
            return Self::default();
        }
        let u16_at = |at: usize| usize::from(u16::from_le_bytes([blob[at], blob[at + 1]]));
        Self {
            tuples: u16_at(0),
            groups: u16_at(2),
        }
    }

    fn write(
        self,
        out: &mut Vec<u8>,
    ) {
        let u16_of = |n: usize| u16::try_from(n).expect("a page holds at most LEAF_MAX tuples");
        out.extend_from_slice(&u16_of(self.tuples).to_le_bytes());
        out.extend_from_slice(&u16_of(self.groups).to_le_bytes());
    }

    /// How many groups are stored whole, with their offset recorded.
    pub(super) const fn restarts(self) -> usize {
        self.groups.div_ceil(RESTART_EVERY)
    }

    /// Where the first group starts.
    pub(super) const fn data(self) -> usize {
        Self::SIZE + 4 * self.restarts()
    }

    /// The offset of restart `r`, from the page's first group.
    pub(super) fn restart_offset(
        blob: &[u8],
        r: usize,
    ) -> usize {
        let at = Self::SIZE + 4 * r;
        u32::from_le_bytes(blob[at..at + 4].try_into().expect("four bytes")) as usize
    }
}

/// What precedes a group's docs: how much of the previous string it shares, where the rest of its
/// string is in the page, and how many docs follow.
pub(super) struct GroupHead {
    pub(super) shared: usize,
    pub(super) suffix: Range<usize>,
    pub(super) docs: usize,
}

/// Read the head of the group at `pos`, leaving `pos` at its first doc.
pub(super) fn read_group_head(
    blob: &[u8],
    pos: &mut usize,
) -> GroupHead {
    let shared = get_varint(blob, pos) as usize;
    let len = get_varint(blob, pos) as usize;
    let suffix = *pos..*pos + len;
    *pos += len;
    let docs = get_varint(blob, pos) as usize;
    GroupHead {
        shared,
        suffix,
        docs,
    }
}

/// The whole string stored at restart `r`.
pub(super) fn restart_key(
    blob: &[u8],
    h: Header,
    r: usize,
) -> &[u8] {
    let mut pos = h.data() + Header::restart_offset(blob, r);
    &blob[read_group_head(blob, &mut pos).suffix]
}

/// Where the tuples of a merge go: one page ([`PageWriter`]) or as many as they fill ([`Packer`]).
/// A group the merge did not touch comes as its encoded docs, which are copied, not decoded.
trait Sink {
    /// Append `(key, doc)`, which comes after every tuple already appended.
    fn tuple(
        &mut self,
        key: &[u8],
        doc: u64,
    );

    /// Append a whole group: `key`, held by `docs` docs whose deltas are `deltas`, as a page
    /// stores them. Its key comes after every key already appended.
    fn group(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
    );

    /// Start a group as [`group`](Self::group) does, with its first `docs` docs, the last of them
    /// `last`, and leave it open: the tuples that follow for `key` continue it.
    fn open(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    );

    /// Continue the open group for `key` with `docs` more docs stored as `deltas`, the first a
    /// delta from the group's last doc, the last of them `last`.
    fn extend(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    );
}

/// Builds one page from tuples given in order, and knows its encoded size exactly, so a caller can
/// close a page at the byte budget rather than at an estimate of it.
#[derive(Default)]
struct PageWriter {
    /// The closed groups, and the open group's head.
    data: Vec<u8>,
    restarts: Vec<u32>,
    groups: usize,
    tuples: usize,
    /// The open group's string; the previous string, for the next group's shared prefix.
    key: Vec<u8>,
    /// The open group's doc deltas, written after its doc count when it closes.
    docs: Vec<u8>,
    open_docs: usize,
    last_doc: u64,
}

impl PageWriter {
    /// The page's size if it were finished now.
    const fn size(&self) -> usize {
        let open = if self.open_docs > 0 {
            varint_len(self.open_docs as u64) + self.docs.len()
        } else {
            0
        };
        Header::SIZE + 4 * self.restarts.len() + self.data.len() + open
    }

    /// Whether `key` continues the open group.
    fn continues(
        &self,
        key: &[u8],
    ) -> bool {
        self.open_docs > 0 && key == self.key
    }

    /// The bytes a new group's head takes for `key`: a restart offset if it is one, its shared
    /// prefix and suffix lengths, and the suffix. The shared prefix, `None` at a restart.
    fn head_cost(
        &self,
        key: &[u8],
    ) -> usize {
        let (restart, shared) = if self.groups.is_multiple_of(RESTART_EVERY) {
            (4, 0)
        } else {
            (0, common_prefix(&self.key, key))
        };
        let suffix = key.len() - shared;
        restart + varint_len(shared as u64) + varint_len(suffix as u64) + suffix
    }

    /// How many bytes [`tuple`](Sink::tuple)ing `(key, doc)` would add.
    fn cost(
        &self,
        key: &[u8],
        doc: u64,
    ) -> usize {
        if self.continues(key) {
            let count_grows =
                varint_len(self.open_docs as u64 + 1) - varint_len(self.open_docs as u64);
            return varint_len(doc - self.last_doc) + count_grows;
        }
        self.head_cost(key) + 1 + varint_len(doc)
    }

    /// Close the open group and write the head of a new one for `key`.
    fn open_group(
        &mut self,
        key: &[u8],
    ) {
        self.close_group();
        let shared = if self.groups.is_multiple_of(RESTART_EVERY) {
            self.restarts
                .push(u32::try_from(self.data.len()).expect("a page under 4 GiB"));
            0
        } else {
            common_prefix(&self.key, key)
        };
        put_varint(&mut self.data, shared as u64);
        put_varint(&mut self.data, (key.len() - shared) as u64);
        self.data.extend_from_slice(&key[shared..]);
        self.key.truncate(shared);
        self.key.extend_from_slice(&key[shared..]);
        self.groups += 1;
    }

    fn close_group(&mut self) {
        if self.open_docs > 0 {
            put_varint(&mut self.data, self.open_docs as u64);
            self.data.append(&mut self.docs);
            self.open_docs = 0;
        }
    }

    fn finish(mut self) -> StrLeaf {
        if self.tuples == 0 {
            return StrLeaf {
                blob: Arc::from([]),
            };
        }
        self.close_group();
        let mut out = Vec::with_capacity(self.size());
        Header {
            tuples: self.tuples,
            groups: self.groups,
        }
        .write(&mut out);
        for r in &self.restarts {
            out.extend_from_slice(&r.to_le_bytes());
        }
        out.extend_from_slice(&self.data);
        StrLeaf {
            blob: Arc::from(out),
        }
    }
}

impl Sink for PageWriter {
    fn tuple(
        &mut self,
        key: &[u8],
        doc: u64,
    ) {
        if self.continues(key) {
            debug_assert!(doc > self.last_doc, "tuples come sorted and distinct");
            put_varint(&mut self.docs, doc - self.last_doc);
        } else {
            debug_assert!(
                self.groups == 0 || key > &self.key[..],
                "tuples come sorted"
            );
            self.open_group(key);
            put_varint(&mut self.docs, doc);
        }
        self.open_docs += 1;
        self.last_doc = doc;
        self.tuples += 1;
    }

    fn group(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
    ) {
        debug_assert!(
            self.groups == 0 || key > &self.key[..],
            "groups come sorted"
        );
        self.open_group(key);
        put_varint(&mut self.data, docs as u64);
        self.data.extend_from_slice(deltas);
        self.tuples += docs;
    }

    fn open(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    ) {
        debug_assert!(
            self.groups == 0 || key > &self.key[..],
            "groups come sorted"
        );
        self.open_group(key);
        self.docs.extend_from_slice(deltas);
        self.open_docs = docs;
        self.last_doc = last;
        self.tuples += docs;
    }

    fn extend(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    ) {
        debug_assert!(self.continues(key), "extends the open group");
        self.docs.extend_from_slice(deltas);
        self.open_docs += docs;
        self.last_doc = last;
        self.tuples += docs;
    }
}

/// Builds pages from tuples given in order, closing each at [`LEAF_MAX`] tuples or [`LEAF_BYTES`]
/// bytes. A last page under the merge threshold shares the tuples of the one before it.
#[derive(Default)]
struct Packer {
    pages: Vec<StrLeaf>,
    page: PageWriter,
}

impl Packer {
    fn finish(mut self) -> Vec<StrLeaf> {
        if self.page.tuples > 0 {
            self.pages.push(self.page.finish());
        }
        let pages = &mut self.pages;
        if pages.len() >= 2 && pages.last().is_some_and(StrLeaf::is_underfull) {
            let b = pages.pop().expect("two pages");
            let a = pages.pop().expect("two pages");
            // Share the tuples evenly if both halves stay within the page budget; otherwise keep
            // the pages as they were.
            match balanced_split(&concat_groups(decode(&a.blob), decode(&b.blob))) {
                Some((l, r)) => pages.extend([encode(&l), encode(&r)]),
                None => pages.extend([a, b]),
            }
        }
        self.pages
    }
}

impl Sink for Packer {
    fn tuple(
        &mut self,
        key: &[u8],
        doc: u64,
    ) {
        let page = &self.page;
        if page.tuples > 0
            && (page.tuples == LEAF_MAX || page.size() + page.cost(key, doc) > LEAF_BYTES)
        {
            self.pages.push(std::mem::take(&mut self.page).finish());
        }
        self.page.tuple(key, doc);
    }

    fn group(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
    ) {
        if self.fits_whole(key, docs, deltas) {
            self.page.group(key, docs, deltas);
        } else {
            self.tuples_of(key, docs, deltas);
        }
    }

    fn open(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    ) {
        if self.fits_whole(key, docs, deltas) {
            self.page.open(key, docs, deltas, last);
        } else {
            self.tuples_of(key, docs, deltas);
        }
    }

    fn extend(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    ) {
        self.extend_or_split(key, docs, deltas, last);
    }
}

impl Packer {
    fn extend_or_split(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
        last: u64,
    ) {
        let page = &self.page;
        let open = page.open_docs as u64;
        let cost = deltas.len() + varint_len(open + docs as u64) - varint_len(open);
        if page.continues(key) && page.tuples + docs <= LEAF_MAX && page.size() + cost <= LEAF_BYTES
        {
            self.page.extend(key, docs, deltas, last);
        } else {
            let (mut pos, mut doc) = (0, page.last_doc);
            for _ in 0..docs {
                doc += get_varint(deltas, &mut pos);
                self.tuple(key, doc);
            }
        }
    }

    /// Whether a group of `docs` docs stored as `deltas` fits in the current page as it is.
    fn fits_whole(
        &self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
    ) -> bool {
        let page = &self.page;
        let cost = page.head_cost(key) + varint_len(docs as u64) + deltas.len();
        page.tuples + docs <= LEAF_MAX && page.size() + cost <= LEAF_BYTES
    }

    /// A group that does not fit whole, one tuple at a time: it fills this page with its first
    /// docs, and goes on in the next.
    fn tuples_of(
        &mut self,
        key: &[u8],
        docs: usize,
        deltas: &[u8],
    ) {
        let (mut pos, mut doc) = (0, 0);
        for _ in 0..docs {
            doc += get_varint(deltas, &mut pos);
            self.tuple(key, doc);
        }
    }
}

/// A page's tuples in order, read lazily: the string of the current one is [`key`](Self::key).
struct PageTuples<'b> {
    blob: &'b [u8],
    pos: usize,
    groups_left: usize,
    docs_left: usize,
    doc: u64,
    key: Vec<u8>,
}

impl<'b> PageTuples<'b> {
    fn new(blob: &'b [u8]) -> Self {
        let h = Header::read(blob);
        Self {
            blob,
            pos: h.data(),
            groups_left: h.groups,
            docs_left: 0,
            doc: 0,
            key: Vec::new(),
        }
    }

    fn key(&self) -> &[u8] {
        &self.key
    }

    /// Move to the next group, its string then in [`key`](Self::key) and its docs next to read;
    /// how many docs it has, or `None` past the last group. Only at a group's start.
    fn next_group(&mut self) -> Option<usize> {
        debug_assert_eq!(self.docs_left, 0, "at a group's start");
        if self.groups_left == 0 {
            return None;
        }
        let head = read_group_head(self.blob, &mut self.pos);
        self.key.truncate(head.shared);
        self.key.extend_from_slice(&self.blob[head.suffix]);
        self.docs_left = head.docs;
        self.doc = 0;
        self.groups_left -= 1;
        Some(head.docs)
    }

    /// The rest of the current group's docs as the page stores them, skipped over.
    fn skip_docs(&mut self) -> &'b [u8] {
        let start = self.pos;
        for _ in 0..self.docs_left {
            while self.blob[self.pos] >= 0x80 {
                self.pos += 1;
            }
            self.pos += 1;
        }
        self.docs_left = 0;
        &self.blob[start..self.pos]
    }

    /// The current group's docs below `bound` (all of them for `None`) as the page stores them,
    /// read past: how many, their bytes, and the last of them.
    fn docs_below(
        &mut self,
        bound: Option<u64>,
    ) -> (usize, &'b [u8], u64) {
        let start = self.pos;
        let mut n = 0;
        while self.docs_left > 0 {
            let mut pos = self.pos;
            let doc = self.doc + get_varint(self.blob, &mut pos);
            if bound.is_some_and(|b| doc >= b) {
                break;
            }
            (self.pos, self.doc) = (pos, doc);
            self.docs_left -= 1;
            n += 1;
        }
        (n, &self.blob[start..self.pos], self.doc)
    }

    /// The current group's next doc, not read past.
    fn peek_doc(&self) -> Option<u64> {
        (self.docs_left > 0).then(|| self.doc + get_varint(self.blob, &mut self.pos.clone()))
    }

    /// Write the current group's docs below `bound` (all of them for `None`) to `out`, copying
    /// their stored bytes where `state` allows, and say where that leaves the merge.
    fn carry_below(
        &mut self,
        bound: Option<u64>,
        state: Carry,
        out: &mut impl Sink,
    ) -> Carry {
        let state = match state {
            Carry::Shifted => match self.peek_doc().filter(|&d| bound.is_none_or(|b| d < b)) {
                Some(d) => {
                    self.group_doc();
                    out.tuple(&self.key, d);
                    Carry::InStep
                }
                None => return Carry::Shifted,
            },
            state => state,
        };
        let (n, deltas, last) = self.docs_below(bound);
        if n == 0 {
            return state;
        }
        match state {
            Carry::Fresh => out.open(&self.key, n, deltas, last),
            _ => out.extend(&self.key, n, deltas, last),
        }
        Carry::InStep
    }

    /// The current group's next doc, or `None` when it has no more.
    fn group_doc(&mut self) -> Option<u64> {
        if self.docs_left == 0 {
            return None;
        }
        self.doc += get_varint(self.blob, &mut self.pos);
        self.docs_left -= 1;
        Some(self.doc)
    }

    /// The next tuple's doc, its string then in [`key`](Self::key).
    fn next_doc(&mut self) -> Option<u64> {
        if self.docs_left == 0 {
            self.next_group()?;
        }
        self.group_doc()
    }
}

/// Where a merge stands in a touched group, for copying the group's next docs as stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Carry {
    /// Nothing of the group is written yet: its next docs start it, deltas from 0 as stored.
    Fresh,
    /// The last doc written is the page's previous doc: the next docs' stored deltas hold.
    InStep,
    /// The last doc written is not the page's previous doc: the next doc's delta is re-encoded.
    Shifted,
}

/// The page's tuples with `batch` (sorted) added (`add`) or removed, in order, into `out`. Whether
/// the batch changed anything: a tuple added that was not there, or removed that was. A tuple
/// repeated in `batch` counts once.
///
/// A group no tuple of the batch falls in is passed on whole, its docs as stored: only the groups
/// the batch touches are decoded.
fn merge(
    blob: &[u8],
    batch: &[Tuple<ArcStr>],
    add: bool,
    out: &mut impl Sink,
) -> bool {
    merge_reporting(blob, batch, add, out, None)
}

/// SPIKE P5: [`merge`], also saying which strings of `batch` the page gained (`add`) or lost: for
/// each, the index in `batch` of its first tuple and whether that settles it for the whole tree.
/// It does when the string sorts between two groups the page held before: every tuple of it
/// would lie between them. A string at either end of the page may go on in a neighbour.
fn merge_reporting(
    blob: &[u8],
    batch: &[Tuple<ArcStr>],
    add: bool,
    out: &mut impl Sink,
    mut report: Option<&mut Vec<(usize, bool)>>,
) -> bool {
    let mut page = PageTuples::new(blob);
    let mut ops = batch.iter().peekable();
    let mut changed = false;
    let mut first_group = true;
    while let Some(docs) = page.next_group() {
        // Batch tuples whose string sorts before this group's.
        let mut last_new: Option<&[u8]> = None;
        while ops.peek().is_some_and(|(k, _)| k.as_bytes() < page.key()) {
            let at = batch.len() - ops.len();
            let (k, d) = next_op(&mut ops).expect("peeked");
            if add {
                out.tuple(k, d);
                changed = true;
                if let Some(report) = report.as_deref_mut()
                    && last_new != Some(k)
                {
                    report.push((at, !first_group));
                    last_new = Some(k);
                }
            }
        }
        let was_first = std::mem::replace(&mut first_group, false);
        if ops.peek().is_none_or(|(k, _)| k.as_bytes() != page.key()) {
            let deltas = page.skip_docs();
            out.group(page.key(), docs, deltas);
            continue;
        }
        let group_at = batch.len() - ops.len();
        let mut taken = 0usize;
        // The batch touches this group. Between its tuples, the group's own docs are copied as
        // stored; only a doc whose predecessor changed is re-encoded.
        let mut state = Carry::Fresh;
        loop {
            let bound = ops
                .peek()
                .filter(|(k, _)| k.as_bytes() == page.key())
                .map(|(_, d)| *d);
            state = page.carry_below(bound, state, out);
            let Some(doc) = bound else { break };
            next_op(&mut ops);
            let present = page.peek_doc() == Some(doc);
            if present {
                page.group_doc();
            }
            if add {
                out.tuple(page.key(), doc);
                changed |= !present;
                // A doc already there leaves what follows it as it was stored.
                state = if present {
                    Carry::InStep
                } else {
                    Carry::Shifted
                };
            } else if present {
                changed = true;
                taken += 1;
                state = Carry::Shifted;
            }
        }
        if !add
            && taken == docs
            && let Some(report) = report.as_deref_mut()
        {
            report.push((group_at, !was_first && page.groups_left > 0));
        }
    }
    let mut last_new: Option<&[u8]> = None;
    loop {
        let at = batch.len() - ops.len();
        let Some((k, d)) = next_op(&mut ops) else {
            break;
        };
        if add {
            out.tuple(k, d);
            changed = true;
            if let Some(report) = report.as_deref_mut()
                && last_new != Some(k)
            {
                report.push((at, false));
                last_new = Some(k);
            }
        }
    }
    changed
}

/// The next batch tuple, past any repeats of it.
fn next_op<'a>(ops: &mut Peekable<slice::Iter<'a, Tuple<ArcStr>>>) -> Option<(&'a [u8], u64)> {
    let op = ops.next()?;
    while ops.next_if(|o| *o == op).is_some() {}
    Some((op.0.as_bytes(), op.1))
}

fn encode(groups: &[Group]) -> StrLeaf {
    let mut page = PageWriter::default();
    for g in groups {
        for &d in &g.docs {
            page.tuple(&g.key, d);
        }
    }
    page.finish()
}

fn decode(blob: &[u8]) -> Vec<Group> {
    let mut tuples = PageTuples::new(blob);
    let mut groups: Vec<Group> = Vec::with_capacity(tuples.groups_left);
    while let Some(d) = tuples.next_doc() {
        match groups.last_mut() {
            Some(g) if g.key == tuples.key() => g.docs.push(d),
            _ => groups.push(Group {
                key: tuples.key().to_vec(),
                docs: vec![d],
            }),
        }
    }
    groups
}

/// `a` then `b`, joining a string that ends `a` and starts `b`.
fn concat_groups(
    mut a: Vec<Group>,
    b: Vec<Group>,
) -> Vec<Group> {
    for g in b {
        match a.last_mut() {
            Some(last) if last.key == g.key => last.docs.extend(g.docs),
            _ => a.push(g),
        }
    }
    a
}

/// `groups` split into two non-empty pages that both fit the budget, as near the middle (by
/// tuples) as possible; `None` if no split does. Splitting at half the tuples is not enough: one
/// long string can make that half exceed [`LEAF_BYTES`] although every string fits on its own.
fn balanced_split(groups: &[Group]) -> Option<(Vec<Group>, Vec<Group>)> {
    // A string that alone overruns the budget fails every split: skip the search, which would
    // re-encode each candidate page, long string included.
    let alone = |g: &Group| {
        let page = PageWriter::default();
        page.cost(&g.key, g.docs[0]) + page.size()
    };
    if groups.iter().any(|g| alone(g) > LEAF_BYTES) {
        return None;
    }
    let total: usize = groups.iter().map(|g| g.docs.len()).sum();
    let half = total / 2;
    for distance in 0..total {
        for at in [half.checked_sub(distance), Some(half + distance)]
            .into_iter()
            .flatten()
            .filter(|&at| 0 < at && at < total)
        {
            let (l, r) = split_groups(groups.to_vec(), at);
            if encode(&l).fits() && encode(&r).fits() {
                return Some((l, r));
            }
        }
    }
    None
}

/// `groups` split after `at` tuples.
fn split_groups(
    groups: Vec<Group>,
    at: usize,
) -> (Vec<Group>, Vec<Group>) {
    let (mut l, mut r) = (Vec::new(), Vec::new());
    let mut seen = 0;
    for mut g in groups {
        if seen >= at {
            r.push(g);
        } else if seen + g.docs.len() <= at {
            seen += g.docs.len();
            l.push(g);
        } else {
            let tail = g.docs.split_off(at - seen);
            seen = at;
            r.push(Group {
                key: g.key.clone(),
                docs: tail,
            });
            l.push(g);
        }
    }
    (l, r)
}

fn as_key(bytes: &[u8]) -> ArcStr {
    ArcStr::from(std::str::from_utf8(bytes).expect("a page holds UTF-8 strings"))
}

impl StrLeaf {
    fn header(&self) -> Header {
        Header::read(&self.blob)
    }

    /// Whether the page is within both limits.
    fn fits(&self) -> bool {
        self.count() <= LEAF_MAX && self.blob.len() <= LEAF_BYTES
    }

    /// The page with `batch` (sorted) added, as one page or several, or `None` if every tuple is
    /// already there.
    fn added(
        &self,
        batch: &[Tuple<ArcStr>],
    ) -> Option<Vec<Self>> {
        let mut pages = Packer::default();
        merge(&self.blob, batch, true, &mut pages).then(|| pages.finish())
    }

    /// The page without `batch` (sorted), or `None` if no tuple of it is there.
    fn removed(
        &self,
        batch: &[Tuple<ArcStr>],
    ) -> Option<Self> {
        let mut page = PageWriter::default();
        merge(&self.blob, batch, false, &mut page).then(|| page.finish())
    }

    /// SPIKE P5: [`Page::merge_batch`] with [`merge_reporting`]'s report.
    pub(super) fn added_reporting(
        &self,
        batch: &[Tuple<ArcStr>],
        report: &mut Vec<(usize, bool)>,
    ) -> Vec<Self> {
        let mut pages = Packer::default();
        if merge_reporting(&self.blob, batch, true, &mut pages, Some(report)) {
            pages.finish()
        } else {
            vec![self.clone()]
        }
    }

    /// SPIKE P5: [`Page::remove_batch`] with [`merge_reporting`]'s report.
    pub(super) fn removed_reporting(
        &self,
        batch: &[Tuple<ArcStr>],
        report: &mut Vec<(usize, bool)>,
    ) -> Self {
        let mut page = PageWriter::default();
        if merge_reporting(&self.blob, batch, false, &mut page, Some(report)) {
            page.finish()
        } else {
            self.clone()
        }
    }

    /// Every tuple, in order. For tests.
    #[cfg(test)]
    pub(super) fn tuples(&self) -> Vec<(Vec<u8>, u64)> {
        let mut tuples = PageTuples::new(&self.blob);
        let mut out = Vec::new();
        while let Some(d) = tuples.next_doc() {
            out.push((tuples.key().to_vec(), d));
        }
        out
    }

    /// The page's size in tuples and bytes. For tests.
    #[cfg(test)]
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.count(), self.blob.len())
    }
}

impl Page for StrLeaf {
    type Key = ArcStr;

    fn empty() -> Self {
        PageWriter::default().finish()
    }

    fn build(tuples: &[Tuple<ArcStr>]) -> Vec<Self> {
        let mut pages = Packer::default();
        let mut last: Option<&Tuple<ArcStr>> = None;
        for t in tuples {
            // The input is sorted: a repeat is the tuple just written. Keep a tuple once.
            if last != Some(t) {
                pages.tuple(t.0.as_bytes(), t.1);
            }
            last = Some(t);
        }
        pages.finish()
    }

    fn count(&self) -> usize {
        self.header().tuples
    }

    fn min(&self) -> Tuple<ArcStr> {
        let mut tuples = PageTuples::new(&self.blob);
        let doc = tuples
            .next_doc()
            .expect("only an empty tree's root is an empty page");
        (as_key(tuples.key()), doc)
    }

    fn is_underfull(&self) -> bool {
        self.count() < LEAF_MIN && self.blob.len() < LEAF_MIN_BYTES
    }

    fn insert(
        &self,
        key: &ArcStr,
        doc: u64,
    ) -> Option<PageInsert<Self>> {
        let mut pages = self.added(&[(key.clone(), doc)])?.into_iter();
        let left = pages.next().expect("a page holding a tuple");
        let rights: Vec<_> = pages.map(|p| (p.min(), p)).collect();
        Some(if rights.is_empty() {
            PageInsert::Fit(left)
        } else {
            PageInsert::Split { left, rights }
        })
    }

    fn remove(
        &self,
        key: &ArcStr,
        doc: u64,
    ) -> Option<(Self, bool)> {
        let page = self.removed(&[(key.clone(), doc)])?;
        let underfull = page.is_underfull();
        Some((page, underfull))
    }

    fn merge_batch(
        &self,
        batch: &[Tuple<ArcStr>],
    ) -> Vec<Self> {
        self.added(batch).unwrap_or_else(|| vec![self.clone()])
    }

    fn remove_batch(
        &self,
        batch: &[Tuple<ArcStr>],
    ) -> Self {
        self.removed(batch).unwrap_or_else(|| self.clone())
    }

    fn merge_batch_reporting(
        &self,
        batch: &[Tuple<ArcStr>],
        report: &mut Vec<(usize, bool)>,
    ) -> Vec<Self> {
        self.added_reporting(batch, report)
    }

    fn remove_batch_reporting(
        &self,
        batch: &[Tuple<ArcStr>],
        report: &mut Vec<(usize, bool)>,
    ) -> Self {
        self.removed_reporting(batch, report)
    }

    /// The two pages' groups joined, as one page if they fit, or split in two at half the tuples.
    fn combine(
        &self,
        right: &Self,
    ) -> Combined<Self, Self::Key> {
        let both = concat_groups(decode(&self.blob), decode(&right.blob));
        let one = encode(&both);
        // A lone page that is over budget (one oversized string) cannot be split: keep it whole.
        if one.fits() || one.count() < 2 {
            return Combined::One(one);
        }
        match balanced_split(&both) {
            Some((l, r)) => {
                let right = encode(&r);
                Combined::Two(encode(&l), right.min(), right)
            }
            // No split fits both pages in the byte budget: keep the two as they were.
            None => Combined::Two(self.clone(), right.min(), right.clone()),
        }
    }

    fn heap_bytes(&self) -> usize {
        self.blob.len()
    }

    fn key_heap_bytes(key: &ArcStr) -> usize {
        // The `ArcStr` allocation: its header (length and count) and the bytes inline.
        2 * std::mem::size_of::<usize>() + key.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page near the byte budget plus a few short keys: sharing their tuples evenly would push the
    /// page holding the long key over [`LEAF_BYTES`], so a redistribution must be byte-aware.
    fn long_key_then_short_keys() -> Vec<Tuple<ArcStr>> {
        let mut tuples = vec![(ArcStr::from("a".repeat(3950)), 1)];
        tuples
            .extend((0..14).map(|i| (ArcStr::from(format!("b{i:02}{}", "x".repeat(27))), 100 + i)));
        tuples
    }

    fn all_tuples(pages: &[StrLeaf]) -> Vec<(Vec<u8>, u64)> {
        pages.iter().flat_map(StrLeaf::tuples).collect()
    }

    fn groups_of(tuples: &[Tuple<ArcStr>]) -> Vec<Group> {
        let mut page = PageWriter::default();
        for (k, d) in tuples {
            page.tuple(k.as_bytes(), *d);
        }
        decode(&page.finish().blob)
    }

    #[test]
    fn varint_len_matches_put_varint() {
        for v in [
            0,
            1,
            127,
            128,
            16_383,
            16_384,
            u64::from(u32::MAX),
            u64::MAX,
        ] {
            let mut out = Vec::new();
            put_varint(&mut out, v);
            assert_eq!(varint_len(v), out.len(), "{v}");
        }
    }

    /// The writer's size and cost are exact: what it says a page takes is what the page takes.
    #[test]
    fn the_writer_counts_bytes_exactly() {
        let tuples: Vec<(String, u64)> = (0..600u64)
            .map(|i| {
                (
                    format!("key-{:05}{}", i / 3, "x".repeat((i % 50) as usize)),
                    i * 1000,
                )
            })
            .collect();
        let mut sorted = tuples;
        sorted.sort();
        let mut page = PageWriter::default();
        for (k, d) in &sorted {
            let before = page.size();
            let cost = page.cost(k.as_bytes(), *d);
            page.tuple(k.as_bytes(), *d);
            assert_eq!(page.size(), before + cost);
        }
        let size = page.size();
        assert_eq!(page.finish().blob.len(), size);
    }

    /// A merge into one page, against a sorted set: batches that land at a group's start, middle
    /// and end, repeat a tuple, add what is there and remove what is not, through both a single
    /// page and a packer. What the merge copies as stored must read back as what a model holds.
    #[test]
    fn the_largest_doc_survives_a_merge_into_its_group() {
        let page = encode(&[
            Group {
                key: b"x".to_vec(),
                docs: vec![1, u64::MAX],
            },
            Group {
                key: b"y".to_vec(),
                docs: vec![3],
            },
        ]);
        let tuples = |p: &StrLeaf| -> Vec<(Vec<u8>, Vec<u64>)> {
            decode(&p.blob)
                .into_iter()
                .map(|g| (g.key, g.docs))
                .collect()
        };
        let added = page.added(&[(ArcStr::from("x"), 2)]).expect("a new tuple");
        assert_eq!(added.len(), 1);
        assert_eq!(
            tuples(&added[0]),
            [
                (b"x".to_vec(), vec![1, 2, u64::MAX]),
                (b"y".to_vec(), vec![3])
            ]
        );
        let removed = page
            .removed(&[(ArcStr::from("x"), 1)])
            .expect("a tuple that was there");
        assert_eq!(
            tuples(&removed),
            [(b"x".to_vec(), vec![u64::MAX]), (b"y".to_vec(), vec![3])]
        );
    }

    #[test]
    fn a_merge_matches_a_sorted_set() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};
        use std::collections::BTreeSet;
        let mut rng = StdRng::seed_from_u64(7);
        let keys = ["a", "ab", "abc", "b", "bb", "c"];
        // Now and then the largest doc there is, the edge of every doc bound.
        let doc = |rng: &mut StdRng| {
            if rng.random_range(0..20) == 0 {
                u64::MAX
            } else {
                rng.random_range(0..400)
            }
        };
        for _ in 0..2000 {
            let mut model: BTreeSet<(Vec<u8>, u64)> = BTreeSet::new();
            for _ in 0..rng.random_range(0..200) {
                let k = keys[rng.random_range(0..keys.len())];
                model.insert((k.as_bytes().to_vec(), doc(&mut rng)));
            }
            let page = {
                let mut w = PageWriter::default();
                for (k, d) in &model {
                    w.tuple(k, *d);
                }
                w.finish()
            };
            let mut batch: Vec<Tuple<ArcStr>> = (0..rng.random_range(0..40))
                .map(|_| {
                    let k = keys[rng.random_range(0..keys.len())];
                    (ArcStr::from(k), doc(&mut rng))
                })
                .collect();
            batch.sort();
            let add = rng.random_range(0..2) == 0;
            let mut want = model.clone();
            for (k, d) in &batch {
                let t = (k.as_bytes().to_vec(), *d);
                if add {
                    want.insert(t);
                } else {
                    want.remove(&t);
                }
            }
            let want: Vec<_> = want.into_iter().collect();
            let changed = want.len() != model.len();
            if add {
                let pages = page.added(&batch);
                assert_eq!(pages.is_some(), changed);
                let pages = pages.unwrap_or_else(|| vec![page.clone()]);
                assert_eq!(all_tuples(&pages), want);
                assert!(pages.iter().all(StrLeaf::fits));
            } else {
                let after = page.removed(&batch);
                assert_eq!(after.is_some(), changed);
                assert_eq!(after.unwrap_or_else(|| page.clone()).tuples(), want);
            }
        }
    }

    #[test]
    fn an_oversized_string_declines_a_split() {
        let mut groups = groups_of(&long_key_then_short_keys());
        groups[0].key = vec![b'a'; 2 * LEAF_BYTES];
        assert!(balanced_split(&groups).is_none());
    }

    #[test]
    fn build_keeps_every_page_within_the_byte_budget() {
        let tuples = long_key_then_short_keys();
        let pages = StrLeaf::build(&tuples);
        assert!(
            pages.iter().all(StrLeaf::fits),
            "{:?}",
            pages.iter().map(StrLeaf::shape).collect::<Vec<_>>()
        );
        assert_eq!(all_tuples(&pages).len(), tuples.len());
    }

    #[test]
    fn combine_keeps_every_page_within_the_byte_budget() {
        let tuples = long_key_then_short_keys();
        let (long, short) = tuples.split_at(1);
        let (left, right) = (
            StrLeaf::build(long).remove(0),
            StrLeaf::build(short).remove(0),
        );
        let pages = match left.combine(&right) {
            Combined::One(page) => vec![page],
            Combined::Two(l, _, r) => vec![l, r],
        };
        assert!(
            pages.iter().all(StrLeaf::fits),
            "{:?}",
            pages.iter().map(StrLeaf::shape).collect::<Vec<_>>()
        );
        assert_eq!(all_tuples(&pages).len(), tuples.len());
    }
}
