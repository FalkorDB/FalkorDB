//! SPIKE P33: a sealed segment's term dictionary as a B-tree with large leaves, written once in
//! term order and never changed.
//!
//! - **A leaf** is one page of [`spike_dictionary_leaf`] bytes holding whole terms, each with what
//!   leads to its postings: how many documents hold it and the lengths of its postings and
//!   positions. The leaf's header holds what those are counted from, so a leaf is decoded without
//!   any other. Terms share their beginnings with the term before, except one in every
//!   [`spike_dictionary_restart`], which is whole and where a search inside the leaf starts; with
//!   an interval of 1 every term is whole.
//! - **The inner nodes** hold, per leaf, the shortest text that tells its first term from the
//!   last of the leaf before, and the leaf's first ordinal. They stay in memory.
//! - **Outside the leaf**: the postings, positions and skip entries it leads to; the rows and the
//!   deleted documents of the container; and the corrections of the counts after deletes.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use levenshtein_automata::{DFA, Distance, LevenshteinAutomatonBuilder, SINK_STATE};

use super::segment::{BLOCK, get_varint, put_varint};

static LEAF_BYTES: AtomicUsize = AtomicUsize::new(0);
static RESTART: AtomicUsize = AtomicUsize::new(16);
static MERGE_BY_CURSORS: AtomicBool = AtomicBool::new(false);

/// Segments written from now on: the size of a leaf, 0 for the sorted arrays, and how many terms
/// there are from one whole term to the next.
pub fn spike_set_dictionary(
    leaf_bytes: usize,
    restart: usize,
) {
    assert!(leaf_bytes == 0 || (1024..=65_536).contains(&leaf_bytes), "a leaf is 1 to 64 KiB");
    assert!((1..=128).contains(&restart));
    LEAF_BYTES.store(leaf_bytes, Ordering::Relaxed);
    RESTART.store(restart, Ordering::Relaxed);
}

pub fn spike_dictionary_leaf() -> usize {
    LEAF_BYTES.load(Ordering::Relaxed)
}

pub fn spike_dictionary_restart() -> usize {
    RESTART.load(Ordering::Relaxed)
}

/// Merges walk their inputs' sorted arrays side by side, as they always do with trees, instead of
/// gathering all terms in a map: tells the cost of the tree from that of the walk.
pub fn spike_set_merge_by_cursors(on: bool) {
    MERGE_BY_CURSORS.store(on, Ordering::Relaxed);
}

pub fn spike_merge_by_cursors() -> bool {
    MERGE_BY_CURSORS.load(Ordering::Relaxed)
}

/// Checks only, a deliberate mistake each: 1, a leaf's separator is its predecessor's; 2, a leaf's
/// postings are counted from one byte too far; 3, a walk ends at the end of a leaf; 4, a fuzzy
/// walk seeks past the next term it could accept; 5, a leaf's first ordinal is one too high.
pub static P33_BREAK: AtomicU8 = AtomicU8::new(0);

pub fn broken(fault: u8) -> bool {
    P33_BREAK.load(Ordering::Relaxed) == fault
}

// ---- the leaves a query reads ------------------------------------------------------------------

static COUNT_LEAVES: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LEAVES_READ: RefCell<HashSet<usize>> = RefCell::default();
}

/// Note the distinct leaves every thread reads from now on.
pub fn count_leaves(on: bool) {
    COUNT_LEAVES.store(on, Ordering::Relaxed);
}

/// How many distinct leaves this thread read since the last call.
pub fn take_leaves_read() -> u64 {
    LEAVES_READ.with(|read| read.borrow_mut().drain().count() as u64)
}

// ---- entries -----------------------------------------------------------------------------------

/// Where a term's postings are, and how many documents hold it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub ordinal: u32,
    pub documents: u32,
    pub postings: u64,
    pub postings_length: u32,
    pub positions: u64,
    pub positions_length: u32,
    pub skips: u32,
}

impl Entry {
    /// A term of one block has no skip entries, any other has one per block.
    pub fn skip_count(&self) -> u32 {
        if self.documents as usize <= BLOCK { 0 } else { self.documents.div_ceil(BLOCK as u32) }
    }

    /// The entry after this one, whose own numbers are still to be read.
    fn step(&mut self) {
        self.ordinal += 1;
        self.postings += u64::from(self.postings_length);
        self.positions += u64::from(self.positions_length);
        self.skips += self.skip_count();
    }

    fn read_numbers(
        &mut self,
        page: &[u8],
        at: &mut usize,
    ) {
        self.documents = get_varint(page, at) as u32;
        self.postings_length = get_varint(page, at) as u32;
        self.positions_length = get_varint(page, at) as u32;
    }
}

// ---- leaves -----------------------------------------------------------------------------------

/// Terms, first ordinal, where the restart offsets start, the first skip entry (4 bytes each);
/// postings and positions are counted from (8 bytes each); the restart interval.
const HEADER: usize = 40;

fn u32_at(
    page: &[u8],
    at: usize,
) -> u32 {
    u32::from_le_bytes(page[at..at + 4].try_into().unwrap())
}

fn u64_at(
    page: &[u8],
    at: usize,
) -> u64 {
    u64::from_le_bytes(page[at..at + 8].try_into().unwrap())
}

/// A leaf, read through its own bytes alone.
#[derive(Clone, Copy)]
struct Leaf<'p> {
    page: &'p [u8],
    terms: usize,
    restarts_at: usize,
    interval: usize,
}

impl<'p> Leaf<'p> {
    fn new(page: &'p [u8]) -> Self {
        Self {
            page,
            terms: u32_at(page, 0) as usize,
            restarts_at: u32_at(page, 8) as usize,
            interval: page[32] as usize,
        }
    }

    fn restart_count(&self) -> usize {
        self.terms.div_ceil(self.interval)
    }

    /// The whole term at restart `index`, and where its numbers start.
    fn restart_term(
        &self,
        index: usize,
    ) -> (&'p [u8], usize) {
        let place = self.restarts_at + 2 * index;
        let mut at = usize::from(u16::from_le_bytes([self.page[place], self.page[place + 1]]));
        let length = get_varint(self.page, &mut at) as usize;
        (&self.page[at..at + length], at + length)
    }

    /// The entry at restart `index`, whose numbers start at `at`; `at` is then after it.
    fn restart_entry(
        &self,
        index: usize,
        at: &mut usize,
    ) -> Entry {
        let mut entry = Entry {
            ordinal: u32_at(self.page, 4) + (index * self.interval) as u32,
            postings: u64_at(self.page, 16) + get_varint(self.page, at),
            positions: u64_at(self.page, 24) + get_varint(self.page, at),
            skips: u32_at(self.page, 12) + get_varint(self.page, at) as u32,
            ..Entry::default()
        };
        entry.read_numbers(self.page, at);
        entry
    }

    /// The last restart whose term is not after `term`; 0 when there is none.
    fn restart_before(
        &self,
        term: &[u8],
    ) -> usize {
        let (mut low, mut high) = (1, self.restart_count());
        while low < high {
            let middle = (low + high) / 2;
            if self.restart_term(middle).0 <= term { low = middle + 1 } else { high = middle }
        }
        low - 1
    }

    fn find(
        &self,
        term: &[u8],
    ) -> Option<Entry> {
        let restart = self.restart_before(term);
        let (first, mut at) = self.restart_term(restart);
        let mut entry = self.restart_entry(restart, &mut at);
        // How many bytes of `term` the term last passed, which is before it, begins with.
        let mut matched = common(first, term);
        if matched == first.len() && matched == term.len() {
            return Some(entry);
        }
        if matched < first.len() && (matched == term.len() || first[matched] > term[matched]) {
            return None;
        }
        let end = ((restart + 1) * self.interval).min(self.terms);
        for _ in restart * self.interval + 1..end {
            let shared = get_varint(self.page, &mut at) as usize;
            let length = get_varint(self.page, &mut at) as usize;
            let rest = &self.page[at..at + length];
            at += length;
            entry.step();
            entry.read_numbers(self.page, &mut at);
            if shared > matched {
                continue; // It differs from `term` where the one before did.
            }
            if shared < matched {
                return None;
            }
            let more = common(rest, &term[matched..]);
            matched += more;
            if more == rest.len() {
                if matched == term.len() {
                    return Some(entry);
                }
            } else if matched == term.len() || rest[more] > term[matched] {
                return None;
            }
        }
        None
    }

    /// The entry at `index` in the leaf; its text goes to `text` when that is asked for.
    fn entry(
        &self,
        index: usize,
        mut text: Option<&mut Vec<u8>>,
    ) -> Entry {
        let restart = index / self.interval;
        let (first, mut at) = self.restart_term(restart);
        let mut entry = self.restart_entry(restart, &mut at);
        if let Some(text) = &mut text {
            text.clear();
            text.extend_from_slice(first);
        }
        for _ in 0..index % self.interval {
            let shared = get_varint(self.page, &mut at) as usize;
            let length = get_varint(self.page, &mut at) as usize;
            if let Some(text) = &mut text {
                text.truncate(shared);
                text.extend_from_slice(&self.page[at..at + length]);
            }
            at += length;
            entry.step();
            entry.read_numbers(self.page, &mut at);
        }
        entry
    }
}

fn common(
    left: &[u8],
    right: &[u8],
) -> usize {
    left.iter().zip(right).take_while(|(left, right)| left == right).count()
}

// ---- inner nodes -----------------------------------------------------------------------------

/// Children of an inner node.
const FAN_OUT: usize = 64;

/// One level of inner nodes, [`FAN_OUT`] separators each, one after the other.
struct Level {
    text: Box<[u8]>,
    ends: Box<[u32]>,
}

impl Level {
    fn key(
        &self,
        index: usize,
    ) -> &[u8] {
        let start = if index == 0 { 0 } else { self.ends[index - 1] as usize };
        &self.text[start..self.ends[index] as usize]
    }
}

pub struct LeafTree {
    leaves: Box<[Box<[u8]>]>,
    /// From the one whose separators are the leaves' up to the root.
    levels: Box<[Level]>,
    first_ordinals: Box<[u32]>,
    terms: usize,
    used: usize,
}

/// What a dictionary takes, in bytes.
#[derive(Clone, Copy, Default, Debug)]
pub struct Size {
    pub leaves: usize,
    pub leaf_bytes: usize,
    pub used_bytes: usize,
    /// Separators with their offsets, first ordinals, and 8 bytes a leaf to find it by.
    pub inner_bytes: usize,
    pub inner_nodes: usize,
    pub levels: usize,
}

impl LeafTree {
    pub fn term_count(&self) -> usize {
        self.terms
    }

    pub fn size(&self) -> Size {
        Size {
            leaves: self.leaves.len(),
            leaf_bytes: self.leaves.iter().map(|leaf| leaf.len()).sum(),
            used_bytes: self.used,
            inner_bytes: self.levels.iter().map(|level| level.text.len() + level.ends.len() * 4).sum::<usize>()
                + self.first_ordinals.len() * 4
                + self.leaves.len() * 8,
            inner_nodes: self.levels.iter().map(|level| level.ends.len().div_ceil(FAN_OUT)).sum(),
            levels: self.levels.len(),
        }
    }

    fn leaf(
        &self,
        number: usize,
    ) -> Leaf<'_> {
        let page = &self.leaves[number];
        if COUNT_LEAVES.load(Ordering::Relaxed) {
            LEAVES_READ.with(|read| read.borrow_mut().insert(page.as_ptr() as usize));
        }
        Leaf::new(page)
    }

    /// The leaf `term` is in if the dictionary holds it: down the inner nodes.
    fn leaf_for(
        &self,
        term: &[u8],
    ) -> usize {
        let mut child = 0;
        for level in self.levels.iter().rev() {
            let (mut low, mut high) = (child * FAN_OUT + 1, ((child + 1) * FAN_OUT).min(level.ends.len()));
            while low < high {
                let middle = (low + high) / 2;
                if level.key(middle) <= term { low = middle + 1 } else { high = middle }
            }
            child = low - 1;
        }
        child
    }

    pub fn find(
        &self,
        term: &str,
    ) -> Option<Entry> {
        if self.terms == 0 {
            return None;
        }
        self.leaf(self.leaf_for(term.as_bytes())).find(term.as_bytes())
    }

    fn leaf_of_ordinal(
        &self,
        ordinal: usize,
    ) -> (Leaf<'_>, usize) {
        let number = self.first_ordinals.partition_point(|&first| first as usize <= ordinal) - 1;
        (self.leaf(number), ordinal - self.first_ordinals[number] as usize)
    }

    pub fn entry(
        &self,
        ordinal: usize,
    ) -> Entry {
        let (leaf, index) = self.leaf_of_ordinal(ordinal);
        leaf.entry(index, None)
    }

    pub fn term(
        &self,
        ordinal: usize,
        text: &mut Vec<u8>,
    ) {
        let (leaf, index) = self.leaf_of_ordinal(ordinal);
        leaf.entry(index, Some(text));
    }

    /// A cursor on the first term.
    pub fn cursor(&self) -> TreeCursor<'_> {
        let mut cursor = TreeCursor {
            tree: self,
            number: 0,
            leaf: Leaf { page: &[], terms: 0, restarts_at: 0, interval: 1 },
            index: 0,
            at: 0,
            entry: Entry::default(),
            text: Vec::new(),
        };
        cursor.enter(0);
        cursor
    }
}

/// The terms in order, from any of them on.
pub struct TreeCursor<'t> {
    tree: &'t LeafTree,
    number: usize,
    leaf: Leaf<'t>,
    index: usize,
    at: usize,
    entry: Entry,
    text: Vec<u8>,
}

impl TreeCursor<'_> {
    pub fn term(&self) -> Option<&[u8]> {
        (self.number < self.tree.leaves.len()).then_some(&self.text[..])
    }

    pub fn entry(&self) -> Entry {
        self.entry
    }

    fn enter(
        &mut self,
        number: usize,
    ) {
        self.number = number;
        if number < self.tree.leaves.len() {
            self.leaf = self.tree.leaf(number);
            self.restart(0);
        }
    }

    fn restart(
        &mut self,
        restart: usize,
    ) {
        let (first, mut at) = self.leaf.restart_term(restart);
        self.text.clear();
        self.text.extend_from_slice(first);
        self.entry = self.leaf.restart_entry(restart, &mut at);
        self.index = restart * self.leaf.interval;
        self.at = at;
    }

    pub fn next(&mut self) {
        self.index += 1;
        if self.index >= self.leaf.terms {
            let next = if broken(3) { self.tree.leaves.len() } else { self.number + 1 };
            self.enter(next);
        } else if self.index % self.leaf.interval == 0 {
            self.restart(self.index / self.leaf.interval);
        } else {
            let (page, at) = (self.leaf.page, &mut self.at);
            let shared = get_varint(page, at) as usize;
            let length = get_varint(page, at) as usize;
            self.text.truncate(shared);
            self.text.extend_from_slice(&page[*at..*at + length]);
            *at += length;
            self.entry.step();
            self.entry.read_numbers(page, at);
        }
    }

    /// Move to the first term not before `term`, from anywhere.
    pub fn seek(
        &mut self,
        term: &[u8],
    ) {
        if self.tree.terms == 0 {
            return;
        }
        let number = self.tree.leaf_for(term);
        if number != self.number {
            self.number = number;
            self.leaf = self.tree.leaf(number);
        }
        self.restart(self.leaf.restart_before(term));
        while self.term().is_some_and(|held| held < term) {
            self.next();
        }
    }
}

// ---- writing ----------------------------------------------------------------------------------

/// Takes the terms in order and closes a leaf when the next term does not fit.
pub struct TreeWriter {
    leaf_bytes: usize,
    interval: usize,
    leaves: Vec<Box<[u8]>>,
    separators: Vec<Vec<u8>>,
    first_ordinals: Vec<u32>,
    used: usize,
    /// The leaf being filled, its header left empty, with its restarts.
    page: Vec<u8>,
    restarts: Vec<u16>,
    /// The leaf's first entry, and the last one written.
    first: Entry,
    last: Entry,
    last_term: Vec<u8>,
    terms: usize,
    scratch: Vec<u8>,
}

impl TreeWriter {
    pub fn new(
        leaf_bytes: usize,
        interval: usize,
    ) -> Self {
        Self {
            leaf_bytes,
            interval,
            leaves: Vec::new(),
            separators: Vec::new(),
            first_ordinals: Vec::new(),
            used: 0,
            page: Vec::with_capacity(leaf_bytes),
            restarts: Vec::new(),
            first: Entry::default(),
            last: Entry::default(),
            last_term: Vec::new(),
            terms: 0,
            scratch: Vec::new(),
        }
    }

    pub fn push(
        &mut self,
        term: &[u8],
        documents: u32,
        postings_length: u32,
        positions_length: u32,
    ) {
        let mut entry = self.last;
        if self.terms > 0 {
            debug_assert!(self.last_term.as_slice() < term, "terms come in order");
            entry.step();
        }
        (entry.documents, entry.postings_length, entry.positions_length) = (documents, postings_length, positions_length);
        let held = self.terms - self.first.ordinal as usize;
        if self.page.is_empty() || !self.fits(term, &entry, held) {
            if !self.page.is_empty() {
                self.close();
            }
            let shared = if self.terms == 0 { 0 } else { common(&self.last_term, term) + 1 };
            let separator = if broken(1) && self.separators.len() > 1 {
                self.separators.last().cloned().unwrap()
            } else {
                term[..shared].to_vec()
            };
            self.separators.push(separator);
            self.first_ordinals.push(entry.ordinal);
            self.first = entry;
            self.page.resize(HEADER, 0);
            self.encode(term, &entry, 0);
        }
        if self.encoded_whole() {
            self.restarts.push(self.page.len() as u16);
        }
        self.page.extend_from_slice(&self.scratch[1..]);
        self.last = entry;
        self.last_term.clear();
        self.last_term.extend_from_slice(term);
        self.terms += 1;
    }

    /// Encode the entry that would be number `held` of the leaf, and see whether it fits.
    fn fits(
        &mut self,
        term: &[u8],
        entry: &Entry,
        held: usize,
    ) -> bool {
        self.encode(term, entry, held);
        let restarts = self.restarts.len() + usize::from(self.encoded_whole());
        self.page.len() + self.scratch.len() - 1 + 2 * restarts <= self.leaf_bytes
    }

    fn encoded_whole(&self) -> bool {
        self.scratch[0] == 1
    }

    /// The entry's bytes into `scratch`, after one that says whether the term is whole.
    fn encode(
        &mut self,
        term: &[u8],
        entry: &Entry,
        held: usize,
    ) {
        let whole = held % self.interval == 0;
        let out = &mut self.scratch;
        out.clear();
        out.push(u8::from(whole));
        if whole {
            put_varint(out, term.len() as u64);
            out.extend_from_slice(term);
            put_varint(out, entry.postings - self.first.postings);
            put_varint(out, entry.positions - self.first.positions);
            put_varint(out, u64::from(entry.skips - self.first.skips));
        } else {
            let shared = common(&self.last_term, term);
            put_varint(out, shared as u64);
            put_varint(out, (term.len() - shared) as u64);
            out.extend_from_slice(&term[shared..]);
        }
        put_varint(out, u64::from(entry.documents));
        put_varint(out, u64::from(entry.postings_length));
        put_varint(out, u64::from(entry.positions_length));
    }

    fn close(&mut self) {
        let restarts_at = self.page.len();
        for restart in self.restarts.drain(..) {
            self.page.extend_from_slice(&restart.to_le_bytes());
        }
        let terms = self.terms as u32 - self.first.ordinal;
        self.page[0..4].copy_from_slice(&terms.to_le_bytes());
        self.page[4..8].copy_from_slice(&(self.first.ordinal + u32::from(broken(5) && !self.leaves.is_empty())).to_le_bytes());
        self.page[8..12].copy_from_slice(&(restarts_at as u32).to_le_bytes());
        self.page[12..16].copy_from_slice(&self.first.skips.to_le_bytes());
        self.page[16..24].copy_from_slice(&(self.first.postings + u64::from(broken(2) && !self.leaves.is_empty())).to_le_bytes());
        self.page[24..32].copy_from_slice(&self.first.positions.to_le_bytes());
        self.page[32] = self.interval as u8;
        self.used += self.page.len();
        // A term longer than a leaf gets as many 4 KiB pages as it needs, alone.
        let size = if self.page.len() <= self.leaf_bytes { self.leaf_bytes } else { self.page.len().next_multiple_of(4096) };
        let mut leaf = Vec::with_capacity(size);
        leaf.extend_from_slice(&self.page);
        leaf.resize(size, 0);
        self.leaves.push(leaf.into_boxed_slice());
        self.page.clear();
    }

    pub fn finish(mut self) -> LeafTree {
        if !self.page.is_empty() {
            self.close();
        }
        let mut levels = Vec::new();
        let mut keys: Vec<&[u8]> = self.separators.iter().map(Vec::as_slice).collect();
        loop {
            let mut text = Vec::new();
            let mut ends = Vec::with_capacity(keys.len());
            for key in &keys {
                text.extend_from_slice(key);
                ends.push(text.len() as u32);
            }
            levels.push(Level { text: text.into(), ends: ends.into() });
            if keys.len() <= FAN_OUT {
                break;
            }
            keys = keys.into_iter().step_by(FAN_OUT).collect();
        }
        LeafTree {
            leaves: self.leaves.into(),
            levels: levels.into(),
            first_ordinals: self.first_ordinals.into(),
            terms: self.terms,
            used: self.used,
        }
    }
}

// ---- fuzzy ------------------------------------------------------------------------------------

/// The automaton of the texts within `distance` (1 or 2) edits of `target`.
pub fn automaton(
    target: &str,
    distance: u8,
) -> DFA {
    static BUILDERS: [OnceLock<LevenshteinAutomatonBuilder>; 2] = [OnceLock::new(), OnceLock::new()];
    BUILDERS[usize::from(distance) - 1]
        .get_or_init(|| LevenshteinAutomatonBuilder::new(distance, false))
        .build_dfa(target)
}

pub static FUZZY_SEEKS: AtomicU64 = AtomicU64::new(0);

/// Call `visit` with each term `automaton` accepts, in order. Where it rejects a term part of the
/// way, the walk seeks the least text after it that it could still accept.
pub fn for_each_accepted(
    automaton: &DFA,
    cursor: &mut super::segment::TermCursor<'_>,
    mut visit: impl FnMut(&[u8], Entry),
) {
    // `states[i]`: the automaton's state after the first `i` bytes of the last term.
    let mut states = vec![automaton.initial_state()];
    let mut last: Vec<u8> = Vec::new();
    let mut target = Vec::new();
    while let Some(term) = cursor.term() {
        states.truncate((common(&last, term) + 1).min(states.len()));
        let mut state = *states.last().expect("the initial state");
        if state != SINK_STATE {
            for &byte in &term[states.len() - 1..] {
                state = automaton.transition(state, byte);
                states.push(state);
                if state == SINK_STATE {
                    break;
                }
            }
        }
        last.clear();
        last.extend_from_slice(term);
        if state != SINK_STATE {
            if matches!(automaton.distance(state), Distance::Exact(_)) {
                visit(term, cursor.entry());
            }
            cursor.next();
            continue;
        }
        target.clear();
        let alive = &states[..states.len() - 1];
        let found = (0..alive.len()).rev().find_map(|at| {
            let from = last[at].checked_add(1)?;
            let byte = (from..=u8::MAX).find(|&byte| automaton.transition(alive[at], byte) != SINK_STATE)?;
            Some((at, byte))
        });
        let Some((at, byte)) = found else {
            return;
        };
        target.extend_from_slice(&last[..at]);
        target.push(byte + u8::from(broken(4)));
        // The next term is often the one wanted.
        cursor.next();
        if cursor.term().is_some_and(|term| term < &target[..]) {
            FUZZY_SEEKS.fetch_add(1, Ordering::Relaxed);
            cursor.seek(&target);
        }
    }
}
