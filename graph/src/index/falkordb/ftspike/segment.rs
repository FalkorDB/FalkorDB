//! A sealed segment and its reader.
//!
//! Layout (spike P2; S1 wrote one unbroken varint run per term, with nothing to skip by):
//!
//! - a sorted term dictionary: one byte blob plus an offset per term;
//! - per term, its postings cut into blocks of [`BLOCK_DOCUMENTS`] documents. A posting is
//!   `varint(document id delta) varint(weighted frequency) varint(position count)` followed by
//!   the positions as delta varints. Document deltas run on across blocks;
//! - per block, the id of its last document and the byte offset where it ends, so a reader can
//!   step over a whole block without decoding it;
//! - per document: its id, its largest weighted term frequency (the TFIDF normaliser) and its
//!   term ordinals (delta varints), which is what lets a delete subtract exact `df`.
//!
//! The weighted frequency is not the position count: an occurrence in a field of weight `w`
//! counts `max(1, floor(w))` (RediSearch, `forward_index.c`).

use std::collections::HashMap;

use arcstr::ArcStr;

use super::{Doc, Term};

/// Documents per posting block.
pub const BLOCK_DOCUMENTS: usize = 128;

pub struct Segment {
    term_bytes: Box<[u8]>,
    /// `term_offsets[i]..term_offsets[i + 1]` is term `i` in `term_bytes`.
    term_offsets: Box<[u32]>,
    document_frequency: Box<[u32]>,
    /// `posting_offsets[i]..posting_offsets[i + 1]` is term `i` in `postings`.
    posting_offsets: Box<[u64]>,
    postings: Box<[u8]>,
    /// `block_starts[i]..block_starts[i + 1]` are term `i`'s blocks in the two arrays below.
    block_starts: Box<[u32]>,
    block_last_document: Box<[u64]>,
    /// Absolute offset in `postings` one past the block's last byte.
    block_end: Box<[u64]>,
    document_ids: Box<[u64]>,
    document_max_frequency: Box<[u32]>,
    document_term_offsets: Box<[u64]>,
    document_terms: Box<[u8]>,
}

pub(crate) fn put_varint(
    out: &mut Vec<u8>,
    mut value: u64,
) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub(crate) fn get_varint(
    bytes: &[u8],
    at: &mut usize,
) -> u64 {
    let mut value = 0u64;
    let mut shift = 0;
    loop {
        let byte = bytes[*at];
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return value;
        }
        shift += 7;
    }
}

#[derive(Default)]
struct TermUnderConstruction {
    bytes: Vec<u8>,
    last_document: u64,
    document_frequency: u32,
    /// `(last document, end offset within `bytes`)` of every finished block.
    blocks: Vec<(u64, u64)>,
}

impl Segment {
    /// Documents in strictly ascending id order.
    pub fn build<'a>(documents: impl Iterator<Item = (u64, &'a Doc)>) -> Self {
        let mut per_term: HashMap<Term, TermUnderConstruction, ahash::RandomState> =
            HashMap::default();
        let mut document_ids = Vec::new();
        let mut document_max_frequency = Vec::new();
        let mut document_term_lists: Vec<Vec<Term>> = Vec::new();
        for (id, document) in documents {
            debug_assert!(document_ids.last().is_none_or(|last| *last < id));
            document_ids.push(id);
            document_max_frequency.push(document.max_freq);
            let mut list = Vec::with_capacity(document.terms.len());
            for entry in &document.terms {
                let term = per_term.entry(entry.term.clone()).or_default();
                put_varint(&mut term.bytes, id - term.last_document);
                term.last_document = id;
                term.document_frequency += 1;
                put_varint(&mut term.bytes, u64::from(entry.freq));
                put_varint(&mut term.bytes, entry.positions.len() as u64);
                let mut previous = 0;
                for &position in entry.positions.iter() {
                    put_varint(&mut term.bytes, u64::from(position - previous));
                    previous = position;
                }
                if term.document_frequency as usize % BLOCK_DOCUMENTS == 0 {
                    term.blocks.push((id, term.bytes.len() as u64));
                }
                list.push(entry.term.clone());
            }
            document_term_lists.push(list);
        }
        let mut terms: Vec<(Term, TermUnderConstruction)> = per_term.into_iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut ordinal: HashMap<Term, u32, ahash::RandomState> = HashMap::default();
        ordinal.reserve(terms.len());
        let mut term_bytes = Vec::new();
        let mut term_offsets = vec![0u32];
        let mut document_frequency = Vec::with_capacity(terms.len());
        let mut posting_offsets = vec![0u64];
        let mut postings = Vec::new();
        let mut block_starts = vec![0u32];
        let mut block_last_document = Vec::new();
        let mut block_end = Vec::new();
        for (index, (term, mut built)) in terms.into_iter().enumerate() {
            // The tail block, when the document count is not a multiple of the block size.
            if built
                .blocks
                .last()
                .is_none_or(|last| last.1 != built.bytes.len() as u64)
            {
                built
                    .blocks
                    .push((built.last_document, built.bytes.len() as u64));
            }
            let base = postings.len() as u64;
            for (last_document, end) in built.blocks {
                block_last_document.push(last_document);
                block_end.push(base + end);
            }
            block_starts.push(block_last_document.len() as u32);
            term_bytes.extend_from_slice(term.as_bytes());
            term_offsets.push(term_bytes.len() as u32);
            document_frequency.push(built.document_frequency);
            postings.extend_from_slice(&built.bytes);
            posting_offsets.push(postings.len() as u64);
            ordinal.insert(term, index as u32);
        }
        let mut document_term_offsets = vec![0u64];
        let mut document_terms = Vec::new();
        for list in document_term_lists {
            let mut previous = 0u32;
            for term in list {
                let term_ordinal = ordinal[&term];
                put_varint(&mut document_terms, u64::from(term_ordinal - previous));
                previous = term_ordinal;
            }
            document_term_offsets.push(document_terms.len() as u64);
        }
        Self {
            term_bytes: term_bytes.into(),
            term_offsets: term_offsets.into(),
            document_frequency: document_frequency.into(),
            posting_offsets: posting_offsets.into(),
            postings: postings.into(),
            block_starts: block_starts.into(),
            block_last_document: block_last_document.into(),
            block_end: block_end.into(),
            document_ids: document_ids.into(),
            document_max_frequency: document_max_frequency.into(),
            document_term_offsets: document_term_offsets.into(),
            document_terms: document_terms.into(),
        }
    }

    pub fn term_count(&self) -> usize {
        self.document_frequency.len()
    }

    pub fn doc_count(&self) -> usize {
        self.document_ids.len()
    }

    /// Every document the segment was built from, ascending. Deleted ones included: the delete
    /// set lives beside the segment, not in it.
    pub fn document_ids(&self) -> &[u64] {
        &self.document_ids
    }

    fn term(
        &self,
        ordinal: usize,
    ) -> &str {
        let bytes = &self.term_bytes
            [self.term_offsets[ordinal] as usize..self.term_offsets[ordinal + 1] as usize];
        // Built from `str`s only.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    /// The ordinal of `term` in the dictionary.
    pub fn find_term(
        &self,
        term: &str,
    ) -> Option<usize> {
        let (mut low, mut high) = (0, self.term_count());
        while low < high {
            let middle = (low + high) / 2;
            match self.term(middle).cmp(term) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(middle),
            }
        }
        None
    }

    pub fn terms_with_df(&self) -> impl Iterator<Item = (Term, u64)> + '_ {
        (0..self.term_count()).map(|i| {
            (
                ArcStr::from(self.term(i)),
                u64::from(self.document_frequency[i]),
            )
        })
    }

    /// The terms of document `id`, if this segment holds it.
    pub fn for_each_doc_term(
        &self,
        id: u64,
        mut f: impl FnMut(&str),
    ) {
        let Ok(slot) = self.document_ids.binary_search(&id) else {
            return;
        };
        let (mut at, end) = (
            self.document_term_offsets[slot] as usize,
            self.document_term_offsets[slot + 1] as usize,
        );
        let mut ordinal = 0u64;
        while at < end {
            ordinal += get_varint(&self.document_terms, &mut at);
            f(self.term(ordinal as usize));
        }
    }

    /// The largest weighted term frequency of document `id`.
    pub fn max_frequency(
        &self,
        id: u64,
    ) -> Option<u32> {
        let slot = self.document_ids.binary_search(&id).ok()?;
        Some(self.document_max_frequency[slot])
    }

    /// A cursor over the postings of `term`, before its first document.
    pub fn postings(
        &self,
        term: &str,
    ) -> Option<SegmentPostings<'_>> {
        let ordinal = self.find_term(term)?;
        let first_block = self.block_starts[ordinal] as usize;
        Some(SegmentPostings {
            segment: self,
            block: first_block,
            end_block: self.block_starts[ordinal + 1] as usize,
            at: self.posting_offsets[ordinal] as usize,
            end: self.posting_offsets[ordinal + 1] as usize,
            document: 0,
            started: false,
            exhausted: false,
            frequency: 0,
            position_count: 0,
            positions_unread: 0,
            blocks_skipped: 0,
        })
    }

    /// `(id, freq, maxFreq)` for every document holding `term`, ascending.
    pub fn for_each_posting(
        &self,
        term: &str,
        mut f: impl FnMut(u64, u32, u32),
    ) {
        let Some(mut postings) = self.postings(term) else {
            return;
        };
        while let Some(id) = postings.advance() {
            let max_frequency = self.max_frequency(id).expect("posting of a held doc");
            f(id, postings.frequency(), max_frequency);
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.term_bytes.len()
            + self.term_offsets.len() * 4
            + self.document_frequency.len() * 4
            + self.posting_offsets.len() * 8
            + self.postings.len()
            + self.block_starts.len() * 4
            + self.block_last_document.len() * 8
            + self.block_end.len() * 8
            + self.document_ids.len() * 8
            + self.document_max_frequency.len() * 4
            + self.document_term_offsets.len() * 8
            + self.document_terms.len()
    }
}

/// A forward-only cursor over one term's postings in one segment.
pub struct SegmentPostings<'a> {
    segment: &'a Segment,
    /// The block of the current posting (of the first one before any `advance`).
    block: usize,
    end_block: usize,
    /// Offset of the next undecoded byte: the current posting's positions while
    /// `positions_unread > 0`, else the next posting.
    at: usize,
    end: usize,
    document: u64,
    started: bool,
    exhausted: bool,
    frequency: u32,
    position_count: u32,
    positions_unread: u32,
    /// How many whole blocks `seek` stepped over without decoding (for the tests and the note).
    pub blocks_skipped: usize,
}

impl SegmentPostings<'_> {
    /// The current document, once `advance` or `seek` has returned one.
    pub fn document(&self) -> Option<u64> {
        (self.started && !self.exhausted).then_some(self.document)
    }

    /// The weighted frequency of the term in the current document.
    pub fn frequency(&self) -> u32 {
        self.frequency
    }

    fn skip_unread_positions(&mut self) {
        let bytes = &self.segment.postings;
        while self.positions_unread > 0 {
            // A varint ends at the first byte without the continuation bit.
            while bytes[self.at] >= 0x80 {
                self.at += 1;
            }
            self.at += 1;
            self.positions_unread -= 1;
        }
    }

    /// Step to the next document.
    pub fn advance(&mut self) -> Option<u64> {
        if self.exhausted {
            return None;
        }
        self.skip_unread_positions();
        if self.at >= self.end {
            self.exhausted = true;
            return None;
        }
        if self.at as u64 >= self.segment.block_end[self.block] {
            self.block += 1;
        }
        let bytes = &self.segment.postings;
        self.document += get_varint(bytes, &mut self.at);
        self.frequency = get_varint(bytes, &mut self.at) as u32;
        self.position_count = get_varint(bytes, &mut self.at) as u32;
        self.positions_unread = self.position_count;
        self.started = true;
        Some(self.document)
    }

    /// Step to the first document `>= target`. Whole blocks that end before `target` are
    /// stepped over by the skip table.
    pub fn seek(
        &mut self,
        target: u64,
    ) -> Option<u64> {
        if self.exhausted {
            return None;
        }
        if self.started && self.document >= target {
            return Some(self.document);
        }
        let segment = self.segment;
        // The first block, from the current one on, whose last document reaches the target.
        let remaining = &segment.block_last_document[self.block..self.end_block];
        let wanted = self.block + remaining.partition_point(|last| *last < target);
        if wanted >= self.end_block {
            self.exhausted = true;
            return None;
        }
        if wanted > self.block {
            // Jump to the start of block `wanted`: the previous block's end, with its last
            // document as the base of the deltas.
            self.blocks_skipped += wanted - self.block - usize::from(self.started);
            self.at = segment.block_end[wanted - 1] as usize;
            self.document = segment.block_last_document[wanted - 1];
            self.positions_unread = 0;
            self.block = wanted;
        }
        while let Some(document) = self.advance() {
            if document >= target {
                return Some(document);
            }
        }
        None
    }

    /// The positions of the term in the current document, ascending, appended to `out`.
    pub fn positions(
        &self,
        out: &mut Vec<u32>,
    ) {
        debug_assert_eq!(self.positions_unread, self.position_count);
        let bytes = &self.segment.postings;
        let mut at = self.at;
        let mut position = 0u32;
        for _ in 0..self.position_count {
            position += get_varint(bytes, &mut at) as u32;
            out.push(position);
        }
    }
}
