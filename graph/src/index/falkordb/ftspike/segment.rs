//! A sealed segment, compact enough that its memory per document is a fair stand-in for the
//! design's byte image: a sorted term blob, postings as varints (id delta, freq, position
//! deltas), and per document its maxFreq and its term ordinals (delta varints).

use std::collections::HashMap;

use arcstr::ArcStr;

use super::dictionary::{
    Entry, LeafTree, Size, TreeCursor, TreeWriter, automaton, for_each_accepted, spike_dictionary_leaf, spike_dictionary_restart,
    spike_merge_by_cursors,
};
use super::{DeleteSet, Doc, Term};
use crate::index::falkordb::text::spike_positions;

/// SPIKE P11: no positions at all (`spike_set_positions(2)`): a blocked segment then has no
/// position stream and no per-term position offsets. The skip entries keep their
/// `positions_end` word (it sits in what would be padding of the 16-byte entry).
fn positions_kept() -> bool {
    spike_positions() != 2
}

pub struct Segment {
    /// P33: the dictionary as a B-tree; the arrays by term are then empty.
    tree: Option<LeafTree>,
    /// Whether the blocked format has positions.
    with_positions: bool,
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

pub(super) fn put_varint(
    out: &mut Vec<u8>,
    mut v: u64,
) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(super) fn get_varint(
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

    /// Close `term` into the segment's arrays.
    fn finish(
        &mut self,
        term: &str,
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
        out.terms += 1;
        if let Some(tree) = &mut out.tree {
            tree.push(term.as_bytes(), self.df, self.bytes.len() as u32, self.positions.len() as u32);
            out.postings.extend_from_slice(&self.bytes);
            out.positions.extend_from_slice(&self.positions);
            out.skip.extend_from_slice(&self.skips);
            return;
        }
        out.term_bytes.extend_from_slice(term.as_bytes());
        out.term_off.push(out.term_bytes.len() as u32);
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
    terms: u32,
    tree: Option<TreeWriter>,
    term_bytes: Vec<u8>,
    term_off: Vec<u32>,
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
        let leaf_bytes = spike_dictionary_leaf();
        if leaf_bytes > 0 {
            assert!(spike_blocked(), "the tree's entries are those of the blocked format");
            return Self {
                terms: 0,
                tree: Some(TreeWriter::new(leaf_bytes, spike_dictionary_restart())),
                term_bytes: Vec::new(),
                term_off: Vec::new(),
                df: Vec::new(),
                post_off: Vec::new(),
                postings: Vec::new(),
                pos_off: Vec::new(),
                positions: Vec::new(),
                skip_off: Vec::new(),
                skip: Vec::new(),
            };
        }
        Self {
            terms: 0,
            tree: None,
            term_bytes: Vec::new(),
            term_off: vec![0],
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
        let mut arrays = Arrays::new();
        for (i, (t, mut b)) in terms.into_iter().enumerate() {
            b.finish(&t, &mut arrays);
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
            tree: arrays.tree.map(TreeWriter::finish),
            with_positions: positions_kept(),
            term_bytes: arrays.term_bytes.into(),
            term_off: arrays.term_off.into(),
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
        }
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
        if self.slots { self.rows[slot].maximum_frequency } else { self.doc_max[slot] }
    }

    /// P8: the document table.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// `(id, frequency, encoded position deltas)` of every posting of the term of `entry`, ascending,
    /// in either format.
    fn for_each_raw<'s>(
        &'s self,
        entry: Entry,
        mut visit: impl FnMut(u64, u32, &'s [u8]),
    ) {
        let mut at = entry.postings as usize;
        let end = at + entry.postings_length as usize;
        let mut position_at = entry.positions as usize;
        let mut id = 0u64;
        // P11: no positions at all, so no position bytes to step over.
        let without = self.blocked && !self.with_positions;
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
        self.tree.as_ref().map_or(self.df.len(), LeafTree::term_count)
    }

    /// P33: the dictionary's entry of term `ordinal`.
    pub fn entry(
        &self,
        ordinal: usize,
    ) -> Entry {
        if let Some(tree) = &self.tree {
            return tree.entry(ordinal);
        }
        let (postings, skips) = (self.post_off[ordinal], self.skip_off[ordinal]);
        let (positions, positions_end) =
            if self.pos_off.is_empty() { (0, 0) } else { (self.pos_off[ordinal], self.pos_off[ordinal + 1]) };
        Entry {
            ordinal: ordinal as u32,
            documents: self.df[ordinal],
            postings,
            postings_length: (self.post_off[ordinal + 1] - postings) as u32,
            positions,
            positions_length: (positions_end - positions) as u32,
            skips,
        }
    }

    /// P33: the text of term `ordinal`, into `text`.
    pub fn term_text(
        &self,
        ordinal: usize,
        text: &mut Vec<u8>,
    ) {
        if let Some(tree) = &self.tree {
            return tree.term(ordinal, text);
        }
        text.clear();
        text.extend_from_slice(self.term(ordinal).as_bytes());
    }

    /// P33: the dictionary's entry of `term`.
    pub fn find_entry(
        &self,
        term: &str,
    ) -> Option<Entry> {
        match &self.tree {
            Some(tree) => tree.find(term),
            None => self.find_term(term).map(|ordinal| self.entry(ordinal)),
        }
    }

    /// P33: the terms in order, from the first one not before `from`.
    pub fn terms_from(
        &self,
        from: &str,
    ) -> TermCursor<'_> {
        let mut cursor = match &self.tree {
            Some(tree) => TermCursor::Tree(tree.cursor()),
            None => TermCursor::Arrays { segment: self, ordinal: 0 },
        };
        if !from.is_empty() {
            cursor.seek(from.as_bytes());
        }
        cursor
    }

    /// P33: call `visit` with the text and entry of each term within `distance` (1 or 2) edits of
    /// `target`, in order.
    pub fn for_each_term_within(
        &self,
        target: &str,
        distance: u8,
        visit: impl FnMut(&[u8], Entry),
    ) {
        for_each_accepted(&automaton(target, distance), &mut self.terms_from(""), visit);
    }

    /// P33: what the dictionary takes: the arrays by term count as leaves.
    pub fn dictionary_size(&self) -> Size {
        self.tree.as_ref().map(LeafTree::size).unwrap_or_else(|| {
            let bytes = self.term_bytes.len()
                + (self.term_off.len() + self.df.len() + self.skip_off.len()) * 4
                + (self.post_off.len() + self.pos_off.len()) * 8;
            Size { leaf_bytes: bytes, used_bytes: bytes, ..Size::default() }
        })
    }

    /// Documents held, or with slots the slots (a slot may hold no document).
    pub fn doc_count(&self) -> usize {
        if self.slots { self.rows.len() } else { self.doc_ids.len() }
    }

    fn term(
        &self,
        i: usize,
    ) -> &str {
        assert!(self.tree.is_none(), "the tree's terms are not stored whole");
        let b = &self.term_bytes[self.term_off[i] as usize..self.term_off[i + 1] as usize];
        // Built from `str`s only.
        unsafe { std::str::from_utf8_unchecked(b) }
    }

    /// P30: the document frequency of term `ordinal`, deleted documents included.
    pub fn held_by(
        &self,
        ordinal: usize,
    ) -> u32 {
        self.tree.as_ref().map_or_else(|| self.df[ordinal], |tree| tree.entry(ordinal).documents)
    }

    /// P30: call `visit` with the ordinal, the text and the document frequency of each term
    /// starting with `prefix`, in order.
    pub fn for_each_term_with_prefix(
        &self,
        prefix: &str,
        mut visit: impl FnMut(usize, &str, u32),
    ) {
        if self.tree.is_some() {
            let mut cursor = self.terms_from(prefix);
            while let Some(term) = cursor.term().filter(|term| term.starts_with(prefix.as_bytes())) {
                let entry = cursor.entry();
                // Built from `str`s only.
                visit(entry.ordinal as usize, unsafe { std::str::from_utf8_unchecked(term) }, entry.documents);
                cursor.next();
            }
            return;
        }
        let (mut low, mut high) = (0, self.term_count());
        while low < high {
            let middle = (low + high) / 2;
            if self.term(middle) < prefix { low = middle + 1 } else { high = middle }
        }
        while low < self.term_count() && self.term(low).starts_with(prefix) {
            visit(low, self.term(low), self.df[low]);
            low += 1;
        }
    }

    pub fn find_term(
        &self,
        term: &str,
    ) -> Option<usize> {
        if let Some(tree) = &self.tree {
            return tree.find(term).map(|entry| entry.ordinal as usize);
        }
        let (mut lo, mut hi) = (0, self.term_count());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.term(mid).cmp(term) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn terms_with_df(&self) -> impl Iterator<Item = (Term, u64)> + '_ {
        let mut cursor = self.terms_from("");
        std::iter::from_fn(move || {
            let term = cursor.term()?;
            // Built from `str`s only.
            let term = ArcStr::from(unsafe { std::str::from_utf8_unchecked(term) });
            let held = u64::from(cursor.entry().documents);
            cursor.next();
            Some((term, held))
        })
    }

    /// The terms of document `id`, if this segment holds it.
    pub fn for_each_doc_term(
        &self,
        id: u64,
        mut f: impl FnMut(&str),
    ) {
        if let Some(tree) = &self.tree {
            let mut text = Vec::new();
            return self.for_each_document_ordinal(id, |ordinal| {
                tree.term(ordinal, &mut text);
                // Built from `str`s only.
                f(unsafe { std::str::from_utf8_unchecked(&text) });
            });
        }
        self.for_each_document_ordinal(id, |ordinal| f(self.term(ordinal)));
    }

    /// The ordinals of the terms of document `id`, if this segment holds it: stored by document,
    /// each as its distance from the one before.
    pub fn for_each_document_ordinal(
        &self,
        id: u64,
        mut visit: impl FnMut(usize),
    ) {
        let Some(d) = self.slot_of(id) else {
            return;
        };
        let (mut at, end) = (self.doc_off[d] as usize, self.doc_off[d + 1] as usize);
        let mut o = 0u64;
        while at < end {
            o += get_varint(&self.doc_terms, &mut at);
            visit(o as usize);
        }
    }

    /// `(id, freq, maxFreq)` for every document holding `term`, ascending.
    pub fn for_each_posting(
        &self,
        term: &str,
        mut f: impl FnMut(u64, u32, u32),
    ) {
        let Some(entry) = self.find_entry(term) else {
            return;
        };
        let i = entry.ordinal as usize;
        if self.blocked {
            return self.for_each_raw(entry, |id, freq, _| {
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
            return Some((self.rows[slot].maximum_frequency, self.rows[slot].tokens));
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
        let Some(entry) = self.find_entry(term) else {
            return;
        };
        let ordinal = entry.ordinal as usize;
        if self.blocked {
            let mut positions = Vec::new();
            return self.for_each_raw(entry, |id, frequency, bytes| {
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

        let mut new_ordinal: Vec<Vec<u32>> = inputs
            .iter()
            .map(|(segment, _)| vec![DROPPED; segment.term_count()])
            .collect();

        let blocked = spike_blocked();
        let mut arrays = Arrays::new();
        let mut building = Building::default();
        // (id, frequency, encoded position deltas)
        let mut entries: Vec<(u64, u32, &[u8])> = Vec::new();
        let mut merge_term = |term: &str, sources: &[(usize, Entry)]| {
            entries.clear();
            for &(input, entry) in sources {
                let (segment, deleted) = inputs[input];
                if slots {
                    let new = &renumbering[input];
                    segment.for_each_raw(entry, |id, frequency, position_bytes| {
                        if new[id as usize] != DROPPED {
                            entries.push((u64::from(new[id as usize]), frequency, position_bytes));
                        }
                    });
                    continue;
                }
                segment.for_each_raw(entry, |id, frequency, position_bytes| {
                    if !deleted.contains(id) {
                        entries.push((id, frequency, position_bytes));
                    }
                });
            }
            if entries.is_empty() {
                return;
            }
            if !slots {
                entries.sort_unstable_by_key(|entry| entry.0);
            }
            for &(input, old) in sources {
                new_ordinal[input][old.ordinal as usize] = arrays.terms;
            }
            building.clear();
            for &(id, frequency, position_bytes) in &entries {
                building.push(blocked, id, frequency, position_bytes);
            }
            building.finish(term, &mut arrays);
        };
        if spike_merge_by_cursors() || inputs.iter().any(|(segment, _)| segment.tree.is_some()) {
            // P33: the dictionaries side by side, the least term of all next.
            let mut cursors: Vec<TermCursor<'_>> = inputs.iter().map(|(segment, _)| segment.terms_from("")).collect();
            let mut term: Vec<u8> = Vec::new();
            let mut sources: Vec<(usize, Entry)> = Vec::new();
            while let Some(least) = cursors.iter().filter_map(TermCursor::term).min() {
                term.clear();
                term.extend_from_slice(least);
                sources.clear();
                for (input, cursor) in cursors.iter_mut().enumerate() {
                    if cursor.term() == Some(&term[..]) {
                        sources.push((input, cursor.entry()));
                        cursor.next();
                    }
                }
                // Built from `str`s only.
                merge_term(unsafe { std::str::from_utf8_unchecked(&term) }, &sources);
            }
        } else {
            // The union of the dictionaries, in term order.
            let mut union: std::collections::BTreeMap<&str, Vec<(usize, usize)>> = std::collections::BTreeMap::new();
            for (input, (segment, _)) in inputs.iter().enumerate() {
                for ordinal in 0..segment.term_count() {
                    union.entry(segment.term(ordinal)).or_default().push((input, ordinal));
                }
            }
            let mut sources: Vec<(usize, Entry)> = Vec::new();
            for (term, places) in &union {
                sources.clear();
                sources.extend(places.iter().map(|&(input, ordinal)| (input, inputs[input].0.entry(ordinal))));
                merge_term(term, &sources);
            }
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
            tree: arrays.tree.map(TreeWriter::finish),
            with_positions: positions_kept(),
            term_bytes: arrays.term_bytes.into(),
            term_off: arrays.term_off.into(),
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
        };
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
        let tree = self.tree.as_ref().map_or(0, |tree| tree.size().leaf_bytes + tree.size().inner_bytes);
        tree + self.term_bytes.len()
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
            ("dictionary", self.tree.as_ref().map_or(0, |tree| tree.size().leaf_bytes + tree.size().inner_bytes) + self.term_bytes.len() + self.term_off.len() * 4 + self.df.len() * 4 + self.post_off.len() * 8),
            ("postings (documents, frequencies)", self.postings.len()),
            ("positions", self.positions.len() + self.pos_off.len() * 8),
            ("skip data", self.skip_off.len() * 4 + self.skip.len() * std::mem::size_of::<Skip>()),
        ]
    }
}

/// P33: a segment's terms in order, whichever form its dictionary has.
pub enum TermCursor<'s> {
    Arrays { segment: &'s Segment, ordinal: usize },
    Tree(TreeCursor<'s>),
}

impl TermCursor<'_> {
    /// The current term, `None` past the last.
    pub fn term(&self) -> Option<&[u8]> {
        match self {
            Self::Arrays { segment, ordinal } => (*ordinal < segment.term_count()).then(|| segment.term(*ordinal).as_bytes()),
            Self::Tree(cursor) => cursor.term(),
        }
    }

    pub fn entry(&self) -> Entry {
        match self {
            Self::Arrays { segment, ordinal } => segment.entry(*ordinal),
            Self::Tree(cursor) => cursor.entry(),
        }
    }

    pub fn next(&mut self) {
        match self {
            Self::Arrays { ordinal, .. } => *ordinal += 1,
            Self::Tree(cursor) => cursor.next(),
        }
    }

    /// Move to the first term not before `term`.
    pub fn seek(
        &mut self,
        term: &[u8],
    ) {
        match self {
            Self::Arrays { segment, ordinal } => {
                let (mut low, mut high) = (0, segment.term_count());
                while low < high {
                    let middle = (low + high) / 2;
                    if segment.term(middle).as_bytes() < term { low = middle + 1 } else { high = middle }
                }
                *ordinal = low;
            }
            Self::Tree(cursor) => cursor.seek(term),
        }
    }
}

// ---- spike P6: a cursor over one term's blocks, skipping by the skip data ---------------------

/// One term's postings in a blocked segment, read forward. [`Self::advance`] passes whole blocks
/// by their last document without decoding them; positions are only touched when asked for.
pub struct SegmentCursor<'s> {
    documents: &'s [u8],
    positions: &'s [u8],
    skips: &'s [Skip],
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

impl SegmentCursor<'_> {
    /// P31: how many bytes of postings the term has here, to put a query's keys in order.
    pub fn posting_bytes(&self) -> u64 {
        self.documents.len() as u64
    }
}

impl Segment {
    /// P31: what storing each document's terms takes.
    pub fn document_terms_bytes(&self) -> usize {
        self.doc_terms.len() + self.doc_off.len() * 8
    }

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
        Some(self.cursor_of(self.find_entry(term)?))
    }

    /// The cursor of term `ordinal`.
    pub fn cursor_at(
        &self,
        ordinal: usize,
    ) -> SegmentCursor<'_> {
        self.cursor_of(self.entry(ordinal))
    }

    /// P33: the cursor of the term of `entry`.
    pub fn cursor_of(
        &self,
        entry: Entry,
    ) -> SegmentCursor<'_> {
        assert!(self.blocked, "a cursor reads the blocked format");
        let (postings, positions, skips) = (entry.postings as usize, entry.positions as usize, entry.skips as usize);
        let mut cursor = SegmentCursor {
            documents: &self.postings[postings..postings + entry.postings_length as usize],
            positions: &self.positions[positions..positions + entry.positions_length as usize],
            skips: &self.skip[skips..skips + entry.skip_count() as usize],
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
        cursor
    }

    /// P7: divide each of `hits` (documents of this segment, ascending) by its document's maximum
    /// term frequency, walking the document list forward instead of searching it per hit.
    pub fn divide_by_maximum_frequency(
        &self,
        hits: &mut [(u64, f64)],
    ) {
        if self.slots {
            for hit in hits {
                hit.1 /= f64::from(self.rows[hit.0 as usize].maximum_frequency.max(1));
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
    fn load(
        &mut self,
        block: usize,
    ) {
        let (mut at, mut id, position_start) = if block == 0 {
            (0, 0, 0)
        } else {
            let before = self.skips[block - 1];
            (before.end as usize, before.last, before.positions_end as usize)
        };
        let end = if self.skips.is_empty() {
            self.documents.len()
        } else {
            self.skips[block].end as usize
        };
        let mut len = 0;
        while at < end {
            id += get_varint(self.documents, &mut at);
            self.ids[len] = id;
            self.frequencies[len] = get_varint(self.documents, &mut at) as u32;
            len += 1;
        }
        self.block = block;
        self.len = len;
        self.at = 0;
        self.position_at = position_start;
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
            if later >= self.skips.len() {
                self.exhausted = true;
                return u64::MAX;
            }
            let found = later + self.skips[later..].partition_point(|skip| skip.last < target);
            if found >= self.skips.len() {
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
        if self.block + 1 < self.skips.len() {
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
        while self.position_index < self.at {
            for _ in 0..self.frequencies[self.position_index] {
                while self.positions[self.position_at] >= 0x80 {
                    self.position_at += 1;
                }
                self.position_at += 1;
            }
            self.position_index += 1;
        }
        let mut at = self.position_at;
        let mut position = 0u32;
        for _ in 0..self.frequencies[self.at] {
            position += get_varint(self.positions, &mut at) as u32;
            out.push(position);
        }
    }
}
