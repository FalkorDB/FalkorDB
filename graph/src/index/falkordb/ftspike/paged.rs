//! SPIKE P22: a page-friendly image of a sealed segment, kept in memory.
//!
//! Every part a query reads is cut into fixed pages of [`PAGE`] bytes, each its own allocation
//! reached through a page table, the way a buffer manager would hand pages out:
//! - the term dictionary: slotted pages of sorted entries (term, document count, where its
//!   postings, positions and skip records start), with the first term of each page kept
//!   resident;
//! - postings: whole blocks of up to 128 entries, never split across pages; a term of one block
//!   shares its page with its neighbours;
//! - positions: each block's positions whole in one page, or in an extent of consecutive pages
//!   when they do not fit in one;
//! - skip records: 16 bytes per block of a term of more than one block, 256 to a page, a term's
//!   records one after the other;
//! - document rows: 256 to a page, found by arithmetic;
//! - per-document term lists: pages of lists, with a fixed-width offset per slot.
//!
//! Nothing is evicted and nothing goes to disk: this measures the layout's space and the cost of
//! reading through pages, and counts the pages a query touches.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::segment::{NO_ENTITY, Row};

pub const PAGE: usize = 4096;
pub const ROWS_PER_PAGE: usize = PAGE / std::mem::size_of::<Row>();
const SKIPS_PER_PAGE: usize = PAGE / std::mem::size_of::<SkipRecord>();
/// A dictionary entry's fixed tail: document count, postings page and offset, positions page and
/// offset, first skip record.
const ENTRY_TAIL: usize = 4 + 4 + 2 + 4 + 2 + 4;
/// In an entry: the term has a single block, so no skip records.
pub const NO_SKIPS: u32 = u32::MAX;

static PAGED: AtomicBool = AtomicBool::new(false);

/// SPIKE P22: segments sealed or merged from now on also carry their paged image, and queries
/// and writers read it instead of the flat arrays. Set once, before any segment exists.
pub fn spike_set_paged(on: bool) {
    PAGED.store(on, Ordering::Relaxed);
}

pub fn spike_paged() -> bool {
    PAGED.load(Ordering::Relaxed)
}

// ---- pages written ------------------------------------------------------------------------------

/// `[seals, pages, flat bytes, merges, pages, flat bytes]` since the process started: what
/// sealing and merging produced, as pages of the paged image and as bytes of today's format.
static WRITTEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub fn record_written(
    merge: bool,
    pages: u64,
    flat_bytes: u64,
) {
    let at = if merge { 3 } else { 0 };
    WRITTEN[at].fetch_add(1, Ordering::Relaxed);
    WRITTEN[at + 1].fetch_add(pages, Ordering::Relaxed);
    WRITTEN[at + 2].fetch_add(flat_bytes, Ordering::Relaxed);
}

pub fn written() -> [u64; 6] {
    std::array::from_fn(|at| WRITTEN[at].load(Ordering::Relaxed))
}

// ---- pages touched --------------------------------------------------------------------------------

/// What a counted page belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    Dictionary,
    Postings,
    Positions,
    Skips,
    Rows,
    TermLists,
    /// Flat segments: the 4 KiB stretches of today's arrays a query reads.
    FlatDictionary,
    FlatPostings,
    FlatPositions,
    FlatSkips,
    FlatRows,
    /// The buffered tree: a leaf (its bytes, rounded up to pages) and a branch (one page).
    TreeLeaves,
    TreeBranches,
}

pub const PARTS: [Part; 13] = [
    Part::Dictionary,
    Part::Postings,
    Part::Positions,
    Part::Skips,
    Part::Rows,
    Part::TermLists,
    Part::FlatDictionary,
    Part::FlatPostings,
    Part::FlatPositions,
    Part::FlatSkips,
    Part::FlatRows,
    Part::TreeLeaves,
    Part::TreeBranches,
];

static COUNTING: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// (part, address of the page) -> its bytes.
    static TOUCHED: RefCell<HashMap<(Part, usize), usize>> = RefCell::new(HashMap::new());
}

/// Count the pages this thread touches from now on (one thread at a time).
pub fn count_start() {
    TOUCHED.with(|touched| touched.borrow_mut().clear());
    COUNTING.store(true, Ordering::Relaxed);
}

/// Per part, the distinct pages touched since [`count_start`] and their bytes; counting stops.
pub fn count_take() -> HashMap<Part, (u64, u64)> {
    COUNTING.store(false, Ordering::Relaxed);
    TOUCHED.with(|touched| {
        let mut out: HashMap<Part, (u64, u64)> = HashMap::new();
        for (&(part, _), &bytes) in touched.borrow().iter() {
            let entry = out.entry(part).or_default();
            entry.0 += bytes.div_ceil(PAGE) as u64;
            entry.1 += bytes as u64;
        }
        touched.borrow_mut().clear();
        out
    })
}

#[inline]
pub fn counting() -> bool {
    COUNTING.load(Ordering::Relaxed)
}

/// Record a touch of the page at `address`, of `bytes` (an extent counts as its pages).
#[inline]
pub fn touch(
    part: Part,
    address: usize,
    bytes: usize,
) {
    if counting() {
        TOUCHED.with(|touched| {
            touched.borrow_mut().insert((part, address), bytes);
        });
    }
}

/// Record the 4 KiB stretches of `range` in an array starting at `base`.
#[inline]
pub fn touch_range(
    part: Part,
    base: usize,
    range: std::ops::Range<usize>,
) {
    if counting() && !range.is_empty() {
        for page in range.start / PAGE..=(range.end - 1) / PAGE {
            touch(part, base + page * PAGE, PAGE);
        }
    }
}

// ---- the image ----------------------------------------------------------------------------------

/// Where a block of a term of more than one block starts, and its last document.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct SkipRecord {
    pub last: u32,
    pub postings_page: u32,
    pub postings_offset: u16,
    pub positions_offset: u16,
    pub positions_page: u32,
}

/// A term as the dictionary gives it.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub ordinal: u32,
    pub documents: u32,
    pub postings: (u32, u16),
    pub positions: (u32, u16),
    /// The first of its skip records, or [`NO_SKIPS`].
    pub skips: u32,
}

pub struct Paged {
    dictionary: Box<[Box<[u8]>]>,
    /// Resident: the first term and first ordinal of each dictionary page.
    first_terms: Box<[Box<str>]>,
    first_ordinals: Box<[u32]>,
    postings: Box<[Box<[u8]>]>,
    positions: Box<[Box<[u8]>]>,
    skips: Box<[Box<[SkipRecord]>]>,
    rows: Box<[Box<[Row]>]>,
    /// Per slot, where its term list starts: page << 12 | offset. Fixed width, so pageable by
    /// arithmetic.
    term_list_starts: Box<[u32]>,
    term_lists: Box<[Box<[u8]>]>,
    /// Bytes of the pages actually used, per page-cut part (the rest is padding).
    used: [usize; 5],
}

/// Pages being filled with byte strings that must not cross a page.
#[derive(Default)]
struct PageWriter {
    pages: Vec<Box<[u8]>>,
    current: Vec<u8>,
    used: usize,
}

impl PageWriter {
    /// Place `bytes` whole; where they start. More than a page gets an extent of its own.
    fn place(
        &mut self,
        bytes: &[u8],
    ) -> (u32, u16) {
        self.used += bytes.len();
        if bytes.len() > PAGE - self.current.len() {
            self.flush();
        }
        if bytes.len() > PAGE {
            let mut extent = bytes.to_vec();
            extent.resize(bytes.len().div_ceil(PAGE) * PAGE, 0);
            self.pages.push(extent.into_boxed_slice());
            return ((self.pages.len() - 1) as u32, 0);
        }
        let offset = self.current.len();
        self.current.extend_from_slice(bytes);
        (self.pages.len() as u32, offset as u16)
    }

    fn flush(&mut self) {
        if !self.current.is_empty() {
            let mut page = std::mem::take(&mut self.current);
            page.resize(PAGE, 0);
            self.pages.push(page.into_boxed_slice());
            self.current = Vec::with_capacity(PAGE);
        }
    }

    fn finish(mut self) -> (Box<[Box<[u8]>]>, usize) {
        self.flush();
        (self.pages.into(), self.used)
    }
}

/// A dictionary page being filled: a count, an offset per entry, then the entries.
#[derive(Default)]
struct DictionaryWriter {
    pages: Vec<Box<[u8]>>,
    first_terms: Vec<Box<str>>,
    first_ordinals: Vec<u32>,
    entries: Vec<u8>,
    offsets: Vec<u16>,
    used: usize,
}

impl DictionaryWriter {
    fn push(
        &mut self,
        ordinal: u32,
        term: &str,
        tail: &[u8; ENTRY_TAIL],
    ) {
        let size = 2 + term.len() + ENTRY_TAIL;
        assert!(size + 4 <= PAGE, "a term longer than a dictionary page");
        if 2 + 2 * (self.offsets.len() + 1) + self.entries.len() + size > PAGE {
            self.flush();
        }
        if self.offsets.is_empty() {
            self.first_terms.push(term.into());
            self.first_ordinals.push(ordinal);
        }
        self.offsets.push(self.entries.len() as u16);
        self.entries
            .extend_from_slice(&(term.len() as u16).to_le_bytes());
        self.entries.extend_from_slice(term.as_bytes());
        self.entries.extend_from_slice(tail);
        self.used += size + 2;
    }

    fn flush(&mut self) {
        if self.offsets.is_empty() {
            return;
        }
        let header = 2 + 2 * self.offsets.len();
        let mut page = Vec::with_capacity(PAGE);
        page.extend_from_slice(&(self.offsets.len() as u16).to_le_bytes());
        for &offset in &self.offsets {
            page.extend_from_slice(&(header as u16 + offset).to_le_bytes());
        }
        page.extend_from_slice(&self.entries);
        page.resize(PAGE, 0);
        self.pages.push(page.into_boxed_slice());
        self.used += 2;
        self.offsets.clear();
        self.entries.clear();
    }
}

fn u16_at(
    bytes: &[u8],
    at: usize,
) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(
    bytes: &[u8],
    at: usize,
) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// One term of a flat segment, as the builder reads it.
pub struct FlatTerm<'s> {
    pub term: &'s str,
    pub documents: u32,
    /// Each block: its document bytes, its position bytes, its last document.
    pub blocks: Vec<(&'s [u8], &'s [u8], u64)>,
}

impl Paged {
    /// Build from a flat segment's terms in order, its rows, and its term lists by slot (each
    /// the delta-coded ordinals and their count).
    pub fn build<'s>(
        terms: impl Iterator<Item = FlatTerm<'s>>,
        rows: &[Row],
        term_lists: impl Iterator<Item = (u32, &'s [u8])>,
    ) -> Self {
        let mut dictionary = DictionaryWriter::default();
        let mut postings = PageWriter::default();
        let mut positions = PageWriter::default();
        let mut skips: Vec<SkipRecord> = Vec::new();
        for (ordinal, term) in terms.enumerate() {
            let mut first = None;
            let first_skip = if term.blocks.len() > 1 {
                skips.len() as u32
            } else {
                NO_SKIPS
            };
            for &(documents, block_positions, last) in &term.blocks {
                let at = postings.place(documents);
                let position_at = positions.place(block_positions);
                first.get_or_insert((at, position_at));
                if term.blocks.len() > 1 {
                    skips.push(SkipRecord {
                        last: u32::try_from(last).expect("P22 needs slots below 2^32"),
                        postings_page: at.0,
                        postings_offset: at.1,
                        positions_offset: position_at.1,
                        positions_page: position_at.0,
                    });
                }
            }
            let ((page, offset), (position_page, position_offset)) =
                first.expect("a term has a block");
            let mut tail = [0u8; ENTRY_TAIL];
            tail[0..4].copy_from_slice(&term.documents.to_le_bytes());
            tail[4..8].copy_from_slice(&page.to_le_bytes());
            tail[8..10].copy_from_slice(&offset.to_le_bytes());
            tail[10..14].copy_from_slice(&position_page.to_le_bytes());
            tail[14..16].copy_from_slice(&position_offset.to_le_bytes());
            tail[16..20].copy_from_slice(&first_skip.to_le_bytes());
            dictionary.push(ordinal as u32, term.term, &tail);
        }
        dictionary.flush();
        let skip_used = skips.len() * std::mem::size_of::<SkipRecord>();
        let skips: Box<[Box<[SkipRecord]>]> = skips
            .chunks(SKIPS_PER_PAGE)
            .map(|chunk| {
                let mut page = chunk.to_vec();
                page.resize(SKIPS_PER_PAGE, SkipRecord::default());
                page.into_boxed_slice()
            })
            .collect();
        let row_pages: Box<[Box<[Row]>]> = rows
            .chunks(ROWS_PER_PAGE)
            .map(|chunk| {
                let mut page = chunk.to_vec();
                page.resize(
                    ROWS_PER_PAGE,
                    Row {
                        entity: NO_ENTITY,
                        maximum_frequency: 0,
                        tokens: 0,
                    },
                );
                page.into_boxed_slice()
            })
            .collect();
        let mut lists = PageWriter::default();
        let mut starts = Vec::with_capacity(rows.len());
        let mut list = Vec::new();
        for (count, bytes) in term_lists {
            list.clear();
            put_varint(&mut list, u64::from(count));
            list.extend_from_slice(bytes);
            let (page, offset) = lists.place(&list);
            assert!(page < 1 << 20, "P22: term-list pages past 2^20");
            starts.push(page << 12 | u32::from(offset));
        }
        let (postings, postings_used) = postings.finish();
        let (positions, positions_used) = positions.finish();
        let (term_lists, lists_used) = lists.finish();
        Self {
            dictionary: dictionary.pages.into(),
            first_terms: dictionary.first_terms.into(),
            first_ordinals: dictionary.first_ordinals.into(),
            postings,
            positions,
            skips,
            rows: row_pages,
            term_list_starts: starts.into(),
            term_lists,
            used: [
                dictionary.used,
                postings_used,
                positions_used,
                skip_used,
                lists_used,
            ],
        }
    }

    /// Pages in the image (an extent counts as its pages).
    pub fn page_count(&self) -> u64 {
        let pages = |table: &[Box<[u8]>]| {
            table
                .iter()
                .map(|page| page.len().div_ceil(PAGE) as u64)
                .sum::<u64>()
        };
        pages(&self.dictionary)
            + pages(&self.postings)
            + pages(&self.positions)
            + self.skips.len() as u64
            + self.rows.len() as u64
            + pages(&self.term_lists)
            + (self.term_list_starts.len() * 4).div_ceil(PAGE) as u64
    }

    /// Per part: (name, bytes in pages, bytes used in them).
    pub fn parts(&self) -> [(&'static str, usize, usize); 7] {
        let bytes = |table: &[Box<[u8]>]| table.iter().map(|page| page.len()).sum::<usize>();
        let rows_used = self
            .rows
            .iter()
            .flat_map(|page| page.iter())
            .filter(|row| row.entity != NO_ENTITY || row.tokens != 0)
            .count()
            * std::mem::size_of::<Row>();
        [
            ("dictionary pages", bytes(&self.dictionary), self.used[0]),
            ("postings pages", bytes(&self.postings), self.used[1]),
            ("positions pages", bytes(&self.positions), self.used[2]),
            ("skip pages", self.skips.len() * PAGE, self.used[3]),
            ("row pages", self.rows.len() * PAGE, rows_used),
            ("term-list pages", bytes(&self.term_lists), self.used[4]),
            (
                "term-list offsets (4 B a slot)",
                self.term_list_starts.len() * 4,
                self.term_list_starts.len() * 4,
            ),
        ]
    }

    /// What stays resident: the dictionary's index and the page tables (8 B a page).
    pub fn resident_bytes(&self) -> usize {
        self.first_terms
            .iter()
            .map(|term| term.len() + 16)
            .sum::<usize>()
            + self.first_ordinals.len() * 4
            + 8 * (self.dictionary.len()
                + self.postings.len()
                + self.positions.len()
                + self.skips.len()
                + self.rows.len()
                + self.term_lists.len())
    }

    fn dictionary_page(
        &self,
        page: usize,
    ) -> &[u8] {
        let bytes = &self.dictionary[page];
        touch(Part::Dictionary, bytes.as_ptr() as usize, PAGE);
        bytes
    }

    fn entry_term(
        page: &[u8],
        index: usize,
    ) -> (&str, usize) {
        let at = usize::from(u16_at(page, 2 + 2 * index));
        let length = usize::from(u16_at(page, at));
        // Built from `str`s only.
        let term = unsafe { std::str::from_utf8_unchecked(&page[at + 2..at + 2 + length]) };
        (term, at + 2 + length)
    }

    fn entry_at(
        &self,
        page_number: usize,
        page: &[u8],
        index: usize,
    ) -> Entry {
        let (_, tail) = Self::entry_term(page, index);
        Entry {
            ordinal: self.first_ordinals[page_number] + index as u32,
            documents: u32_at(page, tail),
            postings: (u32_at(page, tail + 4), u16_at(page, tail + 8)),
            positions: (u32_at(page, tail + 10), u16_at(page, tail + 14)),
            skips: u32_at(page, tail + 16),
        }
    }

    /// The term's entry: a search of the resident index, then of one page.
    pub fn find(
        &self,
        term: &str,
    ) -> Option<Entry> {
        let page_number = self
            .first_terms
            .partition_point(|first| &**first <= term)
            .checked_sub(1)?;
        let page = self.dictionary_page(page_number);
        let (mut low, mut high) = (0, usize::from(u16_at(page, 0)));
        while low < high {
            let middle = (low + high) / 2;
            match Self::entry_term(page, middle).0.cmp(term) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(self.entry_at(page_number, page, middle)),
            }
        }
        None
    }

    /// The term of `ordinal`.
    pub fn term(
        &self,
        ordinal: u32,
    ) -> &str {
        let page_number = self
            .first_ordinals
            .partition_point(|&first| first <= ordinal)
            - 1;
        let page = self.dictionary_page(page_number);
        Self::entry_term(page, (ordinal - self.first_ordinals[page_number]) as usize).0
    }

    pub fn postings_page(
        &self,
        page: u32,
    ) -> &[u8] {
        let bytes = &self.postings[page as usize];
        touch(Part::Postings, bytes.as_ptr() as usize, bytes.len());
        bytes
    }

    pub fn positions_page(
        &self,
        page: u32,
    ) -> &[u8] {
        let Some(bytes) = self.positions.get(page as usize) else {
            return &[];
        };
        touch(Part::Positions, bytes.as_ptr() as usize, bytes.len());
        bytes
    }

    pub fn skip(
        &self,
        index: u32,
    ) -> SkipRecord {
        let page = &self.skips[index as usize / SKIPS_PER_PAGE];
        touch(Part::Skips, page.as_ptr() as usize, PAGE);
        page[index as usize % SKIPS_PER_PAGE]
    }

    #[inline]
    pub fn row(
        &self,
        slot: usize,
    ) -> &Row {
        let page = &self.rows[slot / ROWS_PER_PAGE];
        touch(Part::Rows, page.as_ptr() as usize, PAGE);
        &page[slot % ROWS_PER_PAGE]
    }

    /// The terms of the document at `slot`, in ordinal order: one walk of the dictionary pages.
    pub fn for_each_doc_term(
        &self,
        slot: usize,
        mut visit: impl FnMut(&str),
    ) {
        let start = self.term_list_starts[slot];
        let page = &self.term_lists[(start >> 12) as usize];
        touch(Part::TermLists, page.as_ptr() as usize, page.len());
        let mut at = (start & 0xfff) as usize;
        let count = get_varint(page, &mut at);
        let mut ordinal = 0u32;
        let mut page_number = usize::MAX;
        let mut dictionary_page: &[u8] = &[];
        for _ in 0..count {
            ordinal += get_varint(page, &mut at) as u32;
            if page_number == usize::MAX
                || self
                    .first_ordinals
                    .get(page_number + 1)
                    .is_some_and(|&next| next <= ordinal)
            {
                page_number = self
                    .first_ordinals
                    .partition_point(|&first| first <= ordinal)
                    - 1;
                dictionary_page = self.dictionary_page(page_number);
            }
            visit(
                Self::entry_term(
                    dictionary_page,
                    (ordinal - self.first_ordinals[page_number]) as usize,
                )
                .0,
            );
        }
    }
}

pub fn put_varint(
    out: &mut Vec<u8>,
    mut value: u64,
) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub fn get_varint(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_writer_never_splits_a_string() {
        let mut writer = PageWriter::default();
        let first = writer.place(&[1; 3000]);
        let second = writer.place(&[2; 3000]);
        let big = writer.place(&[3; 9000]);
        let after = writer.place(&[4; 10]);
        let (pages, used) = writer.finish();
        assert_eq!(first, (0, 0));
        assert_eq!(second, (1, 0));
        assert_eq!(big, (2, 0));
        assert_eq!(pages[2].len(), 3 * PAGE);
        assert_eq!(after, (3, 0));
        assert_eq!(used, 3000 + 3000 + 9000 + 10);
        assert!(pages.iter().all(|page| page.len() % PAGE == 0));
    }

    #[test]
    fn the_dictionary_finds_every_term_and_no_other() {
        let words: Vec<String> = (0..5000).map(|i| format!("term{i:06}")).collect();
        let lists: Vec<Vec<u8>> = Vec::new();
        let bytes = [7u8; 2];
        let positions = [1u8; 2];
        let paged = Paged::build(
            words.iter().map(|word| FlatTerm {
                term: word,
                documents: 1,
                blocks: vec![(&bytes[..], &positions[..], 0)],
            }),
            &[],
            lists.iter().map(|list| (0, &list[..])),
        );
        assert!(paged.dictionary.len() > 1);
        for (ordinal, word) in words.iter().enumerate() {
            let entry = paged.find(word).expect("held");
            assert_eq!(entry.ordinal, ordinal as u32);
            assert_eq!(paged.term(ordinal as u32), word);
        }
        assert!(paged.find("term").is_none());
        assert!(paged.find("term0000005").is_none());
        assert!(paged.find("zzz").is_none());
        assert!(paged.find("a").is_none());
    }
}
