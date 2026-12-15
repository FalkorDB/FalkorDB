//! A sealed segment, compact enough that its memory per document is a fair stand-in for the
//! design's byte image: a sorted term blob, postings as varints (id delta, freq, position
//! deltas), and per document its maxFreq and its term ordinals (delta varints).

use std::collections::HashMap;

use arcstr::ArcStr;

use super::paged::{FlatTerm, NO_SKIPS, Paged, Part, record_written, spike_paged, touch_range};
use super::{DeleteSet, Doc, Term};
use crate::index::falkordb::text::spike_positions;

/// SPIKE P11: no positions at all (`spike_set_positions(2)`): a blocked segment then has no
/// position stream and no per-term position offsets. The skip entries keep their
/// `positions_end` word (it sits in what would be padding of the 16-byte entry).
fn positions_kept() -> bool {
    spike_positions() != 2
}

pub struct Segment {
    term_bytes: Box<[u8]>,
    term_off: Box<[u32]>, // len = terms + 1
    df: Box<[u32]>,
    post_off: Box<[u64]>, // len = terms + 1
    postings: Box<[u8]>,
    /// P6, blocked format only: the positions of every posting, apart from the document stream;
    /// per term its start (len = terms + 1).
    pos_off: Box<[u64]>,
    positions: Box<[u8]>,
    /// P6, blocked format only: one entry per block of [`BLOCK`] postings, for the terms that
    /// have more than one block (len of the offsets = terms + 1).
    skip_off: Box<[u32]>,
    skip: Box<[Skip]>,
    blocked: bool,
    doc_ids: Box<[u64]>,
    doc_max: Box<[u32]>,
    doc_tokens: Box<[u32]>,
    doc_off: Box<[u64]>, // len = docs + 1
    doc_terms: Box<[u8]>,
    /// P8 ([`super::spike_set_slots`]): the document table, one row per slot; postings then
    /// carry slots, and `doc_ids`, `doc_max` and `doc_tokens` are empty.
    rows: Box<[Row]>,
    slots: bool,
    /// P22 ([`spike_paged`]): the same segment cut into pages; queries and writers read it.
    paged: Option<Box<Paged>>,
}

/// P8: one document of a container, at its slot.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Row {
    /// [`NO_ENTITY`] for a slot whose document left the head before it was sealed.
    pub entity: u64,
    pub maximum_frequency: u32,
    /// The document's length in tokens (BM25 would read it).
    pub tokens: u32,
}

pub const NO_ENTITY: u64 = u64::MAX;

/// In a merge's renumbering: the slot's document did not survive.
pub const DROPPED: u32 = u32::MAX;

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

fn get_varint(
    b: &[u8],
    at: &mut usize,
) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let byte = b[*at];
        *at += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return v;
        }
        shift += 7;
    }
}

/// Postings per block in the blocked format (P2's).
pub const BLOCK: usize = 128;

static BLOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SPIKE P6: segments built or merged from now on keep postings in blocks with skip data and the
/// positions in a stream of their own. Set once, before any segment exists.
pub fn spike_set_blocked(on: bool) {
    BLOCKED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_blocked() -> bool {
    BLOCKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where a block ends: its last document, and the ends of its bytes in the term's document
/// stream and position stream.
#[derive(Clone, Copy, Debug)]
pub struct Skip {
    last: u64,
    end: u32,
    positions_end: u32,
}

/// One term's postings being written, in either format.
#[derive(Default)]
struct Building {
    bytes: Vec<u8>,
    positions: Vec<u8>,
    skips: Vec<Skip>,
    last: u64,
    df: u32,
}

impl Building {
    fn clear(&mut self) {
        self.bytes.clear();
        self.positions.clear();
        self.skips.clear();
        self.last = 0;
        self.df = 0;
    }

    /// Append a posting; `position_bytes` are its `frequency` position deltas, encoded.
    fn push(
        &mut self,
        blocked: bool,
        id: u64,
        frequency: u32,
        position_bytes: &[u8],
    ) {
        put_varint(&mut self.bytes, id - self.last);
        self.last = id;
        self.df += 1;
        put_varint(&mut self.bytes, u64::from(frequency));
        if blocked {
            self.positions.extend_from_slice(position_bytes);
            if self.df as usize % BLOCK == 0 {
                self.skips.push(Skip {
                    last: id,
                    end: self.bytes.len() as u32,
                    positions_end: self.positions.len() as u32,
                });
            }
        } else {
            self.bytes.extend_from_slice(position_bytes);
        }
    }

    /// Close the term into the segment's arrays.
    fn finish(
        &mut self,
        out: &mut Arrays,
    ) {
        if self.df as usize <= BLOCK {
            self.skips.clear();
        } else if self.df as usize % BLOCK != 0 {
            self.skips.push(Skip {
                last: self.last,
                end: self.bytes.len() as u32,
                positions_end: self.positions.len() as u32,
            });
        }
        out.df.push(self.df);
        out.postings.extend_from_slice(&self.bytes);
        out.post_off.push(out.postings.len() as u64);
        if positions_kept() {
            out.positions.extend_from_slice(&self.positions);
            out.pos_off.push(out.positions.len() as u64);
        } else {
            assert!(self.positions.is_empty(), "P11: a posting brought positions");
        }
        out.skip.extend_from_slice(&self.skips);
        out.skip_off.push(out.skip.len() as u32);
    }
}

/// The per-term arrays of a segment being written.
struct Arrays {
    df: Vec<u32>,
    post_off: Vec<u64>,
    postings: Vec<u8>,
    pos_off: Vec<u64>,
    positions: Vec<u8>,
    skip_off: Vec<u32>,
    skip: Vec<Skip>,
}

impl Arrays {
    fn new() -> Self {
        Self {
            df: Vec::new(),
            post_off: vec![0],
            postings: Vec::new(),
            pos_off: if positions_kept() { vec![0] } else { Vec::new() },
            positions: Vec::new(),
            skip_off: vec![0],
            skip: Vec::new(),
        }
    }
}

impl Segment {
    /// Documents in strictly ascending id order.
    pub fn build<'a>(docs: impl Iterator<Item = (u64, &'a Doc)>) -> Self {
        Self::build_with(docs, None)
    }

    /// P8: `rows` is the container's document table; `docs` are the documents still held, by
    /// ascending slot.
    pub fn build_slots<'a>(
        rows: Vec<Row>,
        docs: impl Iterator<Item = (u64, &'a Doc)>,
    ) -> Self {
        Self::build_with(docs, Some(rows))
    }

    fn build_with<'a>(
        docs: impl Iterator<Item = (u64, &'a Doc)>,
        rows: Option<Vec<Row>>,
    ) -> Self {
        let blocked = spike_blocked();
        let mut per_term: HashMap<Term, Building, ahash::RandomState> = HashMap::default();
        let mut ids = Vec::new();
        let mut maxes = Vec::new();
        let mut token_counts = Vec::new();
        let mut doc_term_lists: Vec<Vec<Term>> = Vec::new();
        let mut position_bytes = Vec::new();
        for (id, doc) in docs {
            if rows.is_some() {
                // Slots with no document keep an empty term list.
                doc_term_lists.resize_with(id as usize, Vec::new);
            } else {
                ids.push(id);
                maxes.push(doc.max_freq);
                token_counts.push(doc.tokens);
            }
            let mut list = Vec::with_capacity(doc.terms.len());
            for t in &doc.terms {
                let b = per_term.entry(t.term.clone()).or_default();
                position_bytes.clear();
                let mut prev = 0;
                for &p in t.positions.iter() {
                    put_varint(&mut position_bytes, u64::from(p - prev));
                    prev = p;
                }
                b.push(blocked, id, t.freq, &position_bytes);
                list.push(t.term.clone());
            }
            doc_term_lists.push(list);
        }
        if let Some(rows) = &rows {
            doc_term_lists.resize_with(rows.len(), Vec::new);
        }
        let mut terms: Vec<(Term, Building)> = per_term.into_iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut ordinal: HashMap<Term, u32, ahash::RandomState> = HashMap::default();
        ordinal.reserve(terms.len());
        let mut term_bytes = Vec::new();
        let mut term_off = vec![0u32];
        let mut arrays = Arrays::new();
        for (i, (t, mut b)) in terms.into_iter().enumerate() {
            term_bytes.extend_from_slice(t.as_bytes());
            term_off.push(term_bytes.len() as u32);
            b.finish(&mut arrays);
            ordinal.insert(t, i as u32);
        }
        let mut doc_off = vec![0u64];
        let mut doc_terms = Vec::new();
        for list in doc_term_lists {
            let mut prev = 0u32;
            for t in list {
                let o = ordinal[&t];
                put_varint(&mut doc_terms, u64::from(o - prev));
                prev = o;
            }
            doc_off.push(doc_terms.len() as u64);
        }
        Self {
            term_bytes: term_bytes.into(),
            term_off: term_off.into(),
            df: arrays.df.into(),
            post_off: arrays.post_off.into(),
            postings: arrays.postings.into(),
            pos_off: arrays.pos_off.into(),
            positions: arrays.positions.into(),
            skip_off: arrays.skip_off.into(),
            skip: arrays.skip.into(),
            blocked,
            doc_ids: ids.into(),
            doc_max: maxes.into(),
            doc_tokens: token_counts.into(),
            doc_off: doc_off.into(),
            doc_terms: doc_terms.into(),
            slots: rows.is_some(),
            rows: rows.unwrap_or_default().into(),
            paged: None,
        }
        .with_pages(false)
    }

    /// P22: add the paged image, when paging is on, and count what was written.
    fn with_pages(
        mut self,
        merge: bool,
    ) -> Self {
        if !spike_paged() {
            return self;
        }
        assert!(self.blocked && self.slots, "P22 pages the blocked format with slots");
        let paged = Paged::build(
            (0..self.term_count()).map(|ordinal| self.flat_term(ordinal)),
            &self.rows,
            (0..self.rows.len()).map(|slot| {
                let bytes = &self.doc_terms[self.doc_off[slot] as usize..self.doc_off[slot + 1] as usize];
                (bytes.iter().filter(|&&byte| byte < 0x80).count() as u32, bytes)
            }),
        );
        record_written(merge, paged.page_count(), self.heap_bytes() as u64);
        self.paged = Some(Box::new(paged));
        self
    }

    /// P22: one term as the paged image's builder reads it, block by block.
    fn flat_term(
        &self,
        ordinal: usize,
    ) -> FlatTerm<'_> {
        let documents = &self.postings[self.post_off[ordinal] as usize..self.post_off[ordinal + 1] as usize];
        let positions: &[u8] = if self.pos_off.is_empty() {
            &[]
        } else {
            &self.positions[self.pos_off[ordinal] as usize..self.pos_off[ordinal + 1] as usize]
        };
        let skips = &self.skip[self.skip_off[ordinal] as usize..self.skip_off[ordinal + 1] as usize];
        let blocks = if skips.is_empty() {
            // The last document of a single block is not needed: it has no skip record.
            vec![(documents, positions, 0)]
        } else {
            let (mut start, mut position_start) = (0usize, 0usize);
            skips
                .iter()
                .map(|skip| {
                    let block = (
                        &documents[start..skip.end as usize],
                        if positions.is_empty() { positions } else { &positions[position_start..skip.positions_end as usize] },
                        skip.last,
                    );
                    start = skip.end as usize;
                    position_start = skip.positions_end as usize;
                    block
                })
                .collect()
        };
        FlatTerm { term: self.term(ordinal), documents: self.df[ordinal], blocks }
    }

    /// P22: the paged image reads as the flat arrays do: every term's postings, frequencies and
    /// positions in order, cursors advanced to targets taken from the postings, every slot's
    /// row and term list. Panics on a difference; the number of postings compared.
    pub fn check_paged(&self) -> u64 {
        let Some(paged) = &self.paged else {
            return 0;
        };
        let mut compared = 0u64;
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        for ordinal in 0..self.term_count() {
            let term = self.term(ordinal);
            let entry = paged.find(term).expect("the pages hold every term");
            assert_eq!((entry.ordinal as usize, entry.documents), (ordinal, self.df[ordinal]), "entry of {term:?}");
            assert_eq!(paged.term(entry.ordinal), term);
            let mut flat = self.cursor_on(term, false).expect("held");
            let mut paged_cursor = self.cursor_on(term, true).expect("held");
            let mut documents = Vec::new();
            loop {
                assert_eq!(paged_cursor.doc(), flat.doc(), "{term:?}: document");
                if flat.doc() == u64::MAX {
                    break;
                }
                documents.push(flat.doc());
                assert_eq!(paged_cursor.frequency(), flat.frequency(), "{term:?}: frequency");
                if !self.pos_off.is_empty() {
                    flat.positions(&mut theirs);
                    paged_cursor.positions(&mut ours);
                    assert_eq!(ours, theirs, "{term:?}: positions");
                }
                compared += 1;
                flat.next();
                paged_cursor.next();
            }
            // Advance by strides: each target a document, or one past it.
            for stride in [3usize, 61, 300] {
                let mut flat = self.cursor_on(term, false).expect("held");
                let mut paged_cursor = self.cursor_on(term, true).expect("held");
                for (step, &document) in documents.iter().enumerate().skip(1).step_by(stride) {
                    let target = document + (step % 2) as u64;
                    if target <= flat.doc() {
                        continue;
                    }
                    assert_eq!(paged_cursor.advance(target), flat.advance(target), "{term:?}: advance to {target}");
                    if flat.doc() == u64::MAX {
                        break;
                    }
                    if !self.pos_off.is_empty() {
                        flat.positions(&mut theirs);
                        paged_cursor.positions(&mut ours);
                        assert_eq!(ours, theirs, "{term:?}: positions after an advance");
                    }
                }
            }
        }
        for slot in 0..self.rows.len() {
            let (row, paged_row) = (self.rows[slot], paged.row(slot));
            assert_eq!((row.entity, row.maximum_frequency, row.tokens), (paged_row.entity, paged_row.maximum_frequency, paged_row.tokens), "row {slot}");
            let (mut flat_terms, mut paged_terms) = (Vec::new(), Vec::new());
            let (mut at, end) = (self.doc_off[slot] as usize, self.doc_off[slot + 1] as usize);
            let mut ordinal = 0u64;
            while at < end {
                ordinal += get_varint(&self.doc_terms, &mut at);
                flat_terms.push(self.term(ordinal as usize).to_owned());
            }
            paged.for_each_doc_term(slot, |term| paged_terms.push(term.to_owned()));
            assert_eq!(paged_terms, flat_terms, "term list of slot {slot}");
        }
        compared
    }

    /// The paged image, when the segment has one.
    pub fn paged(&self) -> Option<&Paged> {
        self.paged.as_deref()
    }

    /// P22: the row of `slot`, through the pages when there are some.
    #[inline]
    pub fn row(
        &self,
        slot: usize,
    ) -> &Row {
        if let Some(paged) = &self.paged {
            return paged.row(slot);
        }
        let row = &self.rows[slot];
        let address = row as *const Row as usize;
        touch_range(Part::FlatRows, 0, address..address + std::mem::size_of::<Row>());
        row
    }

    /// Where document `id` sits in the per-document arrays: the id itself when ids are slots.
    #[inline]
    fn slot_of(
        &self,
        id: u64,
    ) -> Option<usize> {
        if self.slots {
            ((id as usize) < self.rows.len()).then_some(id as usize)
        } else {
            self.doc_ids.binary_search(&id).ok()
        }
    }

    #[inline]
    fn maximum_at(
        &self,
        slot: usize,
    ) -> u32 {
        if self.slots { self.row(slot).maximum_frequency } else { self.doc_max[slot] }
    }

    /// P8: the document table.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// `(id, frequency, encoded position deltas)` of every posting of term `ordinal`, ascending,
    /// in either format.
    fn for_each_raw<'s>(
        &'s self,
        ordinal: usize,
        mut visit: impl FnMut(u64, u32, &'s [u8]),
    ) {
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut position_at = if self.blocked { self.pos_off.get(ordinal).copied().unwrap_or(0) as usize } else { 0 };
        let mut id = 0u64;
        // P11: no positions at all, so no position bytes to step over.
        let without = self.blocked && self.pos_off.is_empty();
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            if without {
                visit(id, frequency, &[]);
                continue;
            }
            let (bytes, cursor) = if self.blocked {
                (&self.positions, &mut position_at)
            } else {
                (&self.postings, &mut at)
            };
            let start = *cursor;
            for _ in 0..frequency {
                while bytes[*cursor] >= 0x80 {
                    *cursor += 1;
                }
                *cursor += 1;
            }
            visit(id, frequency, &bytes[start..*cursor]);
        }
    }

    pub fn term_count(&self) -> usize {
        self.df.len()
    }

    /// Documents held, or with slots the slots (a slot may hold no document).
    pub fn doc_count(&self) -> usize {
        if self.slots { self.rows.len() } else { self.doc_ids.len() }
    }

    fn term(
        &self,
        i: usize,
    ) -> &str {
        let b = &self.term_bytes[self.term_off[i] as usize..self.term_off[i + 1] as usize];
        // Built from `str`s only.
        unsafe { std::str::from_utf8_unchecked(b) }
    }

    fn find_term(
        &self,
        term: &str,
    ) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.term_count());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if super::paged::counting() {
                let offsets = self.term_off.as_ptr() as usize + mid * 4;
                touch_range(Part::FlatDictionary, 0, offsets..offsets + 8);
                let bytes = self.term_bytes.as_ptr() as usize + self.term_off[mid] as usize;
                touch_range(Part::FlatDictionary, 0, bytes..bytes + self.term(mid).len().max(1));
            }
            match self.term(mid).cmp(term) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn terms_with_df(&self) -> impl Iterator<Item = (Term, u64)> + '_ {
        (0..self.term_count()).map(|i| (ArcStr::from(self.term(i)), u64::from(self.df[i])))
    }

    /// The terms of document `id`, if this segment holds it.
    pub fn for_each_doc_term(
        &self,
        id: u64,
        mut f: impl FnMut(&str),
    ) {
        let Some(d) = self.slot_of(id) else {
            return;
        };
        if let Some(paged) = &self.paged {
            return paged.for_each_doc_term(d, f);
        }
        let (mut at, end) = (self.doc_off[d] as usize, self.doc_off[d + 1] as usize);
        let mut o = 0u64;
        while at < end {
            o += get_varint(&self.doc_terms, &mut at);
            f(self.term(o as usize));
        }
    }

    /// `(id, freq, maxFreq)` for every document holding `term`, ascending.
    pub fn for_each_posting(
        &self,
        term: &str,
        mut f: impl FnMut(u64, u32, u32),
    ) {
        let Some(i) = self.find_term(term) else {
            return;
        };
        if self.blocked {
            return self.for_each_raw(i, |id, freq, _| {
                let d = self.slot_of(id).expect("posting of a held doc");
                f(id, freq, self.maximum_at(d));
            });
        }
        let (mut at, end) = (self.post_off[i] as usize, self.post_off[i + 1] as usize);
        let mut id = 0u64;
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let freq = get_varint(&self.postings, &mut at) as u32;
            for _ in 0..freq {
                get_varint(&self.postings, &mut at);
            }
            let d = self.slot_of(id).expect("posting of a held doc");
            f(id, freq, self.maximum_at(d));
        }
    }

    // ---- spike P1 additions ------------------------------------------------------------------

    /// P4: tokens of every document this segment holds (deleted or not).
    pub fn total_tokens(&self) -> u64 {
        if self.slots {
            return self.rows.iter().map(|row| u64::from(row.tokens)).sum();
        }
        self.doc_tokens.iter().map(|&t| u64::from(t)).sum()
    }

    /// Every document id this segment holds (deleted or not), ascending.
    pub fn document_ids(&self) -> &[u64] {
        &self.doc_ids
    }

    /// `(maximum term frequency, token count)` of document `id`, if this segment holds it.
    pub fn document_statistics(
        &self,
        id: u64,
    ) -> Option<(u32, u32)> {
        let slot = self.slot_of(id)?;
        if self.slots {
            let row = self.row(slot);
            return Some((row.maximum_frequency, row.tokens));
        }
        Some((self.doc_max[slot], self.doc_tokens[slot]))
    }

    /// `(id, frequency, maximum frequency, positions)` for every document holding `term`,
    /// ascending by id.
    pub fn for_each_posting_with_positions(
        &self,
        term: &str,
        mut visit: impl FnMut(u64, u32, u32, &[u32]),
    ) {
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        if self.blocked {
            let mut positions = Vec::new();
            return self.for_each_raw(ordinal, |id, frequency, bytes| {
                positions.clear();
                let (mut at, mut position) = (0, 0u32);
                while at < bytes.len() {
                    position += get_varint(bytes, &mut at) as u32;
                    positions.push(position);
                }
                let slot = self.slot_of(id).expect("posting of a held doc");
                visit(id, frequency, self.maximum_at(slot), &positions);
            });
        }
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        let mut positions = Vec::new();
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            positions.clear();
            let mut position = 0u32;
            for _ in 0..frequency {
                position += get_varint(&self.postings, &mut at) as u32;
                positions.push(position);
            }
            let slot = self.slot_of(id).expect("posting of a held doc");
            visit(id, frequency, self.maximum_at(slot), &positions);
        }
    }

    /// Merge `inputs`, keeping only the documents their delete sets do not hold. Works on the
    /// encoded postings (position bytes are copied, never decoded). `None` when no document
    /// survives. The caller guarantees a document id is live in at most one input (D1).
    pub fn merge(inputs: &[(&Segment, &DeleteSet)]) -> Option<Self> {
        Self::merge_renumbering(inputs).0
    }

    /// [`Self::merge`]. P8, with slots: the inputs are neighbours in document order and are
    /// given in that order; the survivors are numbered densely in it, and the second value is,
    /// per input, each slot's slot in the output ([`DROPPED`] when its document did not
    /// survive). No run is sorted: the inputs' runs follow one another.
    pub fn merge_renumbering(inputs: &[(&Segment, &DeleteSet)]) -> (Option<Self>, Vec<Vec<u32>>) {
        let slots = super::spike_slots();
        // (id, input, slot in the input), ascending by id.
        let mut documents: Vec<(u64, usize, usize)> = Vec::new();
        let mut renumbering: Vec<Vec<u32>> = Vec::new();
        for (input, (segment, deleted)) in inputs.iter().enumerate() {
            if slots {
                let mut new = vec![DROPPED; segment.rows.len()];
                for (slot, row) in segment.rows.iter().enumerate() {
                    if row.entity != NO_ENTITY && !deleted.contains(slot as u64) {
                        new[slot] = documents.len() as u32;
                        documents.push((documents.len() as u64, input, slot));
                    }
                }
                renumbering.push(new);
                continue;
            }
            for (slot, &id) in segment.doc_ids.iter().enumerate() {
                if !deleted.contains(id) {
                    documents.push((id, input, slot));
                }
            }
        }
        if documents.is_empty() {
            return (None, renumbering);
        }
        if !slots {
            documents.sort_unstable();
            for pair in documents.windows(2) {
                assert_ne!(pair[0].0, pair[1].0, "document live in two merge inputs (D1)");
            }
        }

        // The union of the dictionaries, in term order.
        let mut union: std::collections::BTreeMap<&str, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for (input, (segment, _)) in inputs.iter().enumerate() {
            for ordinal in 0..segment.term_count() {
                union.entry(segment.term(ordinal)).or_default().push((input, ordinal));
            }
        }
        let mut new_ordinal: Vec<Vec<u32>> = inputs
            .iter()
            .map(|(segment, _)| vec![DROPPED; segment.term_count()])
            .collect();

        let blocked = spike_blocked();
        let mut term_bytes = Vec::new();
        let mut term_off = vec![0u32];
        let mut arrays = Arrays::new();
        let mut building = Building::default();
        // (id, frequency, encoded position deltas)
        let mut entries: Vec<(u64, u32, &[u8])> = Vec::new();
        for (term, sources) in &union {
            entries.clear();
            for &(input, ordinal) in sources {
                let (segment, deleted) = inputs[input];
                if slots {
                    let new = &renumbering[input];
                    segment.for_each_raw(ordinal, |id, frequency, position_bytes| {
                        if new[id as usize] != DROPPED {
                            entries.push((u64::from(new[id as usize]), frequency, position_bytes));
                        }
                    });
                    continue;
                }
                segment.for_each_raw(ordinal, |id, frequency, position_bytes| {
                    if !deleted.contains(id) {
                        entries.push((id, frequency, position_bytes));
                    }
                });
            }
            if entries.is_empty() {
                continue;
            }
            if !slots {
                entries.sort_unstable_by_key(|entry| entry.0);
            }
            let ordinal = arrays.df.len() as u32;
            for &(input, old) in sources {
                new_ordinal[input][old] = ordinal;
            }
            building.clear();
            for &(id, frequency, position_bytes) in &entries {
                building.push(blocked, id, frequency, position_bytes);
            }
            building.finish(&mut arrays);
            term_bytes.extend_from_slice(term.as_bytes());
            term_off.push(term_bytes.len() as u32);
        }

        let mut doc_ids = Vec::with_capacity(documents.len());
        let mut doc_max = Vec::with_capacity(documents.len());
        let mut doc_tokens = Vec::with_capacity(documents.len());
        let mut doc_off = vec![0u64];
        let mut doc_terms = Vec::new();
        let mut rows = Vec::with_capacity(if slots { documents.len() } else { 0 });
        for &(id, input, slot) in &documents {
            let segment = inputs[input].0;
            if slots {
                rows.push(segment.rows[slot]);
            } else {
                doc_ids.push(id);
                doc_max.push(segment.doc_max[slot]);
                doc_tokens.push(segment.doc_tokens[slot]);
            }
            let (mut at, end) = (
                segment.doc_off[slot] as usize,
                segment.doc_off[slot + 1] as usize,
            );
            let mut old = 0u64;
            let mut previous = 0u32;
            while at < end {
                old += get_varint(&segment.doc_terms, &mut at);
                let ordinal = new_ordinal[input][old as usize];
                assert_ne!(ordinal, DROPPED, "term of a live document dropped by the merge");
                put_varint(&mut doc_terms, u64::from(ordinal - previous));
                previous = ordinal;
            }
            doc_off.push(doc_terms.len() as u64);
        }
        let merged = Self {
            term_bytes: term_bytes.into(),
            term_off: term_off.into(),
            df: arrays.df.into(),
            post_off: arrays.post_off.into(),
            postings: arrays.postings.into(),
            pos_off: arrays.pos_off.into(),
            positions: arrays.positions.into(),
            skip_off: arrays.skip_off.into(),
            skip: arrays.skip.into(),
            blocked,
            doc_ids: doc_ids.into(),
            doc_max: doc_max.into(),
            doc_tokens: doc_tokens.into(),
            doc_off: doc_off.into(),
            doc_terms: doc_terms.into(),
            rows: rows.into(),
            slots,
            paged: None,
        }
        .with_pages(true);
        (Some(merged), renumbering)
    }

    // ---- spike P5 additions: what the minimal query path reads --------------------------------

    /// `(id, frequency)` for every document holding `term`, ascending; positions are stepped
    /// over, and nothing is looked up per document.
    pub fn for_each_posting_frequency(
        &self,
        term: &str,
        mut visit: impl FnMut(u64, u32),
    ) {
        assert!(!self.blocked, "the P5 stub reads the inline format");
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            for _ in 0..frequency {
                while self.postings[at] >= 0x80 {
                    at += 1;
                }
                at += 1;
            }
            visit(id, frequency);
        }
    }

    /// The positions of `term` in each document of `wanted` (ascending) that holds it: `visit`
    /// gets the index in `wanted` and the positions. Positions of other documents are stepped
    /// over undecoded.
    pub fn positions_in(
        &self,
        term: &str,
        wanted: &[u64],
        mut visit: impl FnMut(usize, &[u32]),
    ) {
        assert!(!self.blocked, "the P5 stub reads the inline format");
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        let mut next = 0usize;
        let mut positions = Vec::new();
        while at < end && next < wanted.len() {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            while next < wanted.len() && wanted[next] < id {
                next += 1;
            }
            if next < wanted.len() && wanted[next] == id {
                positions.clear();
                let mut position = 0u32;
                for _ in 0..frequency {
                    position += get_varint(&self.postings, &mut at) as u32;
                    positions.push(position);
                }
                visit(next, &positions);
            } else {
                for _ in 0..frequency {
                    while self.postings[at] >= 0x80 {
                        at += 1;
                    }
                    at += 1;
                }
            }
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.term_bytes.len()
            + self.term_off.len() * 4
            + self.df.len() * 4
            + self.post_off.len() * 8
            + self.postings.len()
            + self.pos_off.len() * 8
            + self.positions.len()
            + self.skip_off.len() * 4
            + self.skip.len() * std::mem::size_of::<Skip>()
            + self.document_section().iter().map(|(_, bytes)| bytes).sum::<usize>()
    }

    /// P8: the per-document arrays and their bytes.
    pub fn document_section(&self) -> [(&'static str, usize); 6] {
        [
            ("ids (8 B)", self.doc_ids.len() * 8),
            ("maximum frequency (4 B)", self.doc_max.len() * 4),
            ("tokens (4 B)", self.doc_tokens.len() * 4),
            ("rows: entity, maximum frequency, tokens (16 B)", self.rows.len() * std::mem::size_of::<Row>()),
            ("term-list offsets (8 B)", self.doc_off.len() * 8),
            ("term lists", self.doc_terms.len()),
        ]
    }

    /// P8: the per-term arrays and their bytes.
    pub fn term_section(&self) -> [(&'static str, usize); 4] {
        [
            ("dictionary", self.term_bytes.len() + self.term_off.len() * 4 + self.df.len() * 4 + self.post_off.len() * 8),
            ("postings (documents, frequencies)", self.postings.len()),
            ("positions", self.positions.len() + self.pos_off.len() * 8),
            ("skip data", self.skip_off.len() * 4 + self.skip.len() * std::mem::size_of::<Skip>()),
        ]
    }
}

// ---- spike P6: a cursor over one term's blocks, skipping by the skip data ---------------------

/// One term's postings in a blocked segment, read forward. [`Self::advance`] passes whole blocks
/// by their last document without decoding them; positions are only touched when asked for.
pub struct SegmentCursor<'s> {
    source: Source<'s>,
    /// The bytes the current block's positions are in, and where its first posting's start.
    block_positions: &'s [u8],
    /// P22: the positions page of the current block, counted when positions are read.
    positions_page: u32,
    /// The block decoded into `ids` and `frequencies`.
    block: usize,
    ids: [u64; BLOCK],
    frequencies: [u32; BLOCK],
    len: usize,
    at: usize,
    /// Where the positions of posting `position_index` of this block start.
    position_at: usize,
    position_index: usize,
    exhausted: bool,
}

/// Where a cursor's blocks are: today's arrays, or P22's pages.
enum Source<'s> {
    Flat {
        documents: &'s [u8],
        positions: &'s [u8],
        skips: &'s [Skip],
    },
    Paged {
        paged: &'s Paged,
        documents: u32,
        postings: (u32, u16),
        positions: (u32, u16),
        skips: u32,
    },
}

impl Segment {
    /// How many bytes the skip data and the offsets it needs take.
    pub fn skip_bytes(&self) -> usize {
        self.skip_off.len() * 4 + self.skip.len() * std::mem::size_of::<Skip>() + self.pos_off.len() * 8
    }

    /// The skip entries alone.
    pub fn skip_entry_bytes(&self) -> usize {
        self.skip.len() * std::mem::size_of::<Skip>()
    }

    pub fn is_blocked(&self) -> bool {
        self.blocked
    }

    /// A cursor on the first posting of `term`, if the segment holds it. Blocked format only.
    pub fn cursor(
        &self,
        term: &str,
    ) -> Option<SegmentCursor<'_>> {
        self.cursor_on(term, true)
    }

    /// [`Self::cursor`], on the pages when `pages` and there are some, else on the flat arrays.
    fn cursor_on(
        &self,
        term: &str,
        pages: bool,
    ) -> Option<SegmentCursor<'_>> {
        assert!(self.blocked, "a cursor reads the blocked format");
        let source = if let Some(paged) = self.paged.as_deref().filter(|_| pages) {
            let entry = paged.find(term)?;
            Source::Paged {
                paged,
                documents: entry.documents,
                postings: entry.postings,
                positions: entry.positions,
                skips: entry.skips,
            }
        } else {
            let ordinal = self.find_term(term)?;
            Source::Flat {
                documents: &self.postings[self.post_off[ordinal] as usize..self.post_off[ordinal + 1] as usize],
                positions: if self.pos_off.is_empty() {
                    &[]
                } else {
                    &self.positions[self.pos_off[ordinal] as usize..self.pos_off[ordinal + 1] as usize]
                },
                skips: &self.skip[self.skip_off[ordinal] as usize..self.skip_off[ordinal + 1] as usize],
            }
        };
        let mut cursor = SegmentCursor {
            source,
            block_positions: &[],
            positions_page: 0,
            block: 0,
            ids: [0; BLOCK],
            frequencies: [0; BLOCK],
            len: 0,
            at: 0,
            position_at: 0,
            position_index: 0,
            exhausted: false,
        };
        cursor.load(0);
        Some(cursor)
    }

    /// P7: divide each of `hits` (documents of this segment, ascending) by its document's maximum
    /// term frequency, walking the document list forward instead of searching it per hit.
    pub fn divide_by_maximum_frequency(
        &self,
        hits: &mut [(u64, f64)],
    ) {
        if self.slots {
            for hit in hits {
                hit.1 /= f64::from(self.row(hit.0 as usize).maximum_frequency.max(1));
            }
            return;
        }
        let mut at = 0;
        for hit in hits {
            let ids = &self.doc_ids[at..];
            let (mut low, mut step) = (0, 1);
            while low + step < ids.len() && ids[low + step] <= hit.0 {
                low += step;
                step *= 2;
            }
            let high = (low + step + 1).min(ids.len());
            at += low + ids[low..high].partition_point(|&id| id < hit.0);
            debug_assert_eq!(self.doc_ids[at], hit.0);
            hit.1 /= f64::from(self.doc_max[at].max(1));
        }
    }

    /// The maximum term frequency of document `id`, which this segment holds.
    pub fn maximum_frequency(
        &self,
        id: u64,
    ) -> u32 {
        self.maximum_at(self.slot_of(id).expect("held"))
    }
}

impl SegmentCursor<'_> {
    /// Blocks with a skip entry: 0 for a term of one block.
    fn skip_count(&self) -> usize {
        match &self.source {
            Source::Flat { skips, .. } => skips.len(),
            Source::Paged { documents, skips, .. } => {
                if *skips == NO_SKIPS {
                    0
                } else {
                    (*documents as usize).div_ceil(BLOCK)
                }
            }
        }
    }

    /// The last document of block `block`, which has a skip entry.
    fn block_last(
        &self,
        block: usize,
    ) -> u64 {
        match &self.source {
            Source::Flat { skips, .. } => {
                let address = &skips[block] as *const Skip as usize;
                touch_range(Part::FlatSkips, 0, address..address + std::mem::size_of::<Skip>());
                skips[block].last
            }
            Source::Paged { paged, skips, .. } => u64::from(paged.skip(skips + block as u32).last),
        }
    }

    fn load(
        &mut self,
        block: usize,
    ) {
        let len = match self.source {
            Source::Flat { documents, positions, skips } => {
                let (mut at, mut id, position_start) = if block == 0 {
                    (0, 0, 0)
                } else {
                    let before = skips[block - 1];
                    (before.end as usize, before.last, before.positions_end as usize)
                };
                let end = if skips.is_empty() { documents.len() } else { skips[block].end as usize };
                let base = documents.as_ptr() as usize;
                touch_range(Part::FlatPostings, 0, base + at..base + end);
                let mut len = 0;
                while at < end {
                    id += get_varint(documents, &mut at);
                    self.ids[len] = id;
                    self.frequencies[len] = get_varint(documents, &mut at) as u32;
                    len += 1;
                }
                self.block_positions = positions;
                self.position_at = position_start;
                len
            }
            Source::Paged { paged, documents, postings, positions, skips } => {
                let (page, offset, position_page, position_offset, mut id) = if block == 0 {
                    (postings.0, postings.1, positions.0, positions.1, 0)
                } else {
                    let here = paged.skip(skips + block as u32);
                    let before = paged.skip(skips + block as u32 - 1);
                    (here.postings_page, here.postings_offset, here.positions_page, here.positions_offset, u64::from(before.last))
                };
                let bytes = paged.postings_page(page);
                let len = (documents as usize - block * BLOCK).min(BLOCK);
                let mut at = usize::from(offset);
                for slot in 0..len {
                    id += get_varint(bytes, &mut at);
                    self.ids[slot] = id;
                    self.frequencies[slot] = get_varint(bytes, &mut at) as u32;
                }
                self.positions_page = position_page;
                self.block_positions = &[];
                self.position_at = usize::from(position_offset);
                len
            }
        };
        self.block = block;
        self.len = len;
        self.at = 0;
        self.position_index = 0;
    }

    /// The current document, `u64::MAX` past the end.
    pub fn doc(&self) -> u64 {
        if self.exhausted { u64::MAX } else { self.ids[self.at] }
    }

    pub fn frequency(&self) -> u32 {
        self.frequencies[self.at]
    }

    /// Move to the first posting at or after `target`.
    pub fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        if self.exhausted {
            return u64::MAX;
        }
        if self.ids[self.len - 1] < target {
            // Past this block: the first later block whose last document reaches the target.
            let later = self.block + 1;
            let count = self.skip_count();
            if later >= count {
                self.exhausted = true;
                return u64::MAX;
            }
            let (mut low, mut high) = (later, count);
            while low < high {
                let middle = (low + high) / 2;
                if self.block_last(middle) < target {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            let found = low;
            if found >= count {
                self.exhausted = true;
                return u64::MAX;
            }
            self.load(found);
        }
        while self.ids[self.at] < target {
            self.at += 1;
        }
        self.ids[self.at]
    }

    pub fn next(&mut self) -> u64 {
        if self.exhausted {
            return u64::MAX;
        }
        if self.at + 1 < self.len {
            self.at += 1;
            return self.ids[self.at];
        }
        if self.block + 1 < self.skip_count() {
            self.load(self.block + 1);
            return self.ids[0];
        }
        self.exhausted = true;
        u64::MAX
    }

    /// The positions of the current posting, into `out`.
    pub fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if let Source::Paged { paged, .. } = self.source {
            if self.block_positions.is_empty() {
                self.block_positions = paged.positions_page(self.positions_page);
            }
        }
        let positions = self.block_positions;
        while self.position_index < self.at {
            for _ in 0..self.frequencies[self.position_index] {
                while positions[self.position_at] >= 0x80 {
                    self.position_at += 1;
                }
                self.position_at += 1;
            }
            self.position_index += 1;
        }
        let mut at = self.position_at;
        if let Source::Flat { .. } = self.source {
            let base = positions.as_ptr() as usize;
            touch_range(Part::FlatPositions, 0, base + self.position_at..base + self.position_at + 1);
        }
        let mut position = 0u32;
        for _ in 0..self.frequencies[self.at] {
            position += get_varint(positions, &mut at) as u32;
            out.push(position);
        }
    }
}
