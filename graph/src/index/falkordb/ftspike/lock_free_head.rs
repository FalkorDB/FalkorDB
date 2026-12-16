//! SPIKE P34: the words and postings of a head that versions share, with no lock: one writer, and
//! any number of readers that never wait for it.
//!
//! - **What a reader may use** is decided by its version's bound, a number of slots: the version
//!   was published after everything below its bound was written, and whoever has the version has
//!   seen that publication. Whatever the writer adds later is a slot at or past the bound.
//! - **Postings** are atomic words that start as [`UNSET`], which is past every bound. A reader
//!   takes the entries below its bound and needs no length, so there is none to keep in step with
//!   the entries. Entries below a published bound are never written again.
//! - **When a list is full**, either the writer copies it into an array of twice the size and
//!   moves one pointer ([`Lists::Arrays`]), or it adds a chunk of twice the size and copies
//!   nothing ([`Lists::Chunks`]). What a pointer led to before is kept until the head is dropped,
//!   because a reader may still be in it; so nothing is freed while a reader can reach it, and no
//!   reader has to be counted.
//! - **Words** have records in chunks that never move, since the writer changes them in place. A
//!   word is written whole before the table or the count leads to it.
//! - **The word table** is only added to. A full one is copied into one of twice the size, and the
//!   old one is kept, as above.
//! - **Writes that were not published** are taken back ([`LockFreeHead::truncate`]): their entries
//!   become [`UNSET`] again. No published version has them below its bound.
//! - **One writer at a time** is the caller's to ensure. [`LockFreeHead::append`] panics, and does
//!   not wait, when it finds another one at work.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use smallvec::SmallVec;

use super::backends::{PH_LOOKUP, PH_POST_INSERT, PH_TERMS_INC, prof_since};
use super::term_table::{NO_TERM, hashed_terms, term_hash};
use super::{Doc, Term};

/// Checks only, a deliberate mistake each: 1, a larger array is published before the entries are
/// copied into it; 2, the array it replaces is freed at once; 3, a prefix query looks at every
/// entry there is room for, not at those published; 4, a pointer is published without ordering
/// what was written before it; 5, entries taken back are left as they were; 6, a word is put in
/// the table before its record is written.
pub static P34_BREAK: AtomicU8 = AtomicU8::new(0);

fn broken(fault: u8) -> bool {
    P34_BREAK.load(Ordering::Relaxed) == fault
}

/// How an access that publishes memory is ordered.
fn publishing() -> Ordering {
    if broken(4) { Ordering::Relaxed } else { Ordering::Release }
}

/// How a full posting list, or the array of the words' first bytes, grows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lists {
    /// Copied into an array of twice the size.
    Arrays,
    /// A chunk of twice the size is added.
    Chunks,
}

/// Entries that never move: chunk `i` holds `first << i` of them, is allocated when the first is
/// asked for, and starts as zeros. Entries are not dropped with it.
pub struct SteadyChunks<T> {
    chunks: [AtomicPtr<T>; 24],
    first: usize,
}

// SAFETY: it only hands out pointers; what is done with the entries is up to its user.
unsafe impl<T: Send + Sync> Send for SteadyChunks<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for SteadyChunks<T> {}

impl<T> SteadyChunks<T> {
    pub const fn new(first: usize) -> Self {
        assert!(first.is_power_of_two() && size_of::<T>() > 0);
        Self { chunks: [const { AtomicPtr::new(ptr::null_mut()) }; 24], first }
    }

    fn place(
        &self,
        index: usize,
    ) -> (usize, usize) {
        let chunk = (index / self.first + 1).ilog2() as usize;
        (chunk, index - self.first * ((1 << chunk) - 1))
    }

    fn layout(
        &self,
        chunk: usize,
    ) -> Layout {
        Layout::array::<T>(self.first << chunk).expect("a chunk fits the address space")
    }

    /// The entry at `index`, if its chunk is there.
    #[inline]
    pub fn get(
        &self,
        index: usize,
    ) -> Option<NonNull<T>> {
        let (chunk, at) = self.place(index);
        let entries = NonNull::new(self.chunks[chunk].load(Ordering::Acquire))?;
        // SAFETY: `at` is below the chunk's length by `place`.
        Some(unsafe { entries.add(at) })
    }

    /// The entry at `index`, for the one writer.
    #[inline]
    pub fn get_or_allocate(
        &self,
        index: usize,
    ) -> NonNull<T> {
        if let Some(entry) = self.get(index) {
            return entry;
        }
        let (chunk, at) = self.place(index);
        let layout = self.layout(chunk);
        // SAFETY: the layout is not empty: `first` and the entry's size are above 0.
        let allocated = unsafe { alloc_zeroed(layout) }.cast::<T>();
        let Some(entries) = NonNull::new(allocated) else { handle_alloc_error(layout) };
        // A second writer, which there must not be, would lose its chunk here and nothing else.
        match self.chunks[chunk].compare_exchange(ptr::null_mut(), allocated, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: as in `get`.
            Ok(_) => unsafe { entries.add(at) },
            Err(_) => {
                // SAFETY: allocated above with this layout and seen by no one.
                unsafe { dealloc(allocated.cast(), layout) };
                self.get(index).expect("the chunk is there")
            }
        }
    }

    /// The chunks there are, each with its length.
    pub fn allocated(&self) -> impl Iterator<Item = (NonNull<T>, usize)> {
        self.chunks
            .iter()
            .enumerate()
            .filter_map(|(chunk, entries)| Some((NonNull::new(entries.load(Ordering::Acquire))?, self.first << chunk)))
    }

    pub fn heap_bytes(&self) -> usize {
        self.allocated().map(|(_, length)| length * size_of::<T>()).sum()
    }
}

impl<T> Drop for SteadyChunks<T> {
    fn drop(&mut self) {
        for chunk in 0..self.chunks.len() {
            let entries = *self.chunks[chunk].get_mut();
            if !entries.is_null() {
                // SAFETY: allocated by `get_or_allocate` with this layout.
                unsafe { dealloc(entries.cast(), self.layout(chunk)) };
            }
        }
    }
}

/// The start of an allocation that `capacity` entries follow. Only the entries change after it is
/// published.
#[repr(C, align(8))]
struct Block {
    /// What its pointer led to before: kept for its readers ([`Lists::Arrays`]), or the part of
    /// the list before this one ([`Lists::Chunks`]).
    previous: *mut Self,
    capacity: u32,
    /// The index in the list of the first entry here.
    start: u32,
}

impl Block {
    fn layout<T>(capacity: u32) -> Layout {
        assert!(align_of::<T>() <= align_of::<Self>());
        let entries = Layout::array::<T>(capacity as usize).expect("a block fits the address space");
        Layout::from_size_align(size_of::<Self>() + entries.size(), align_of::<Self>()).expect("a block fits the address space")
    }

    /// A block whose entries are not written yet.
    fn allocate<T>(
        previous: *mut Self,
        capacity: u32,
        start: u32,
    ) -> *mut Self {
        let layout = Self::layout::<T>(capacity);
        // SAFETY: the layout holds the header, so it is not empty.
        let block = unsafe { alloc(layout) }.cast::<Self>();
        if block.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: just allocated, aligned and large enough.
        unsafe { block.write(Self { previous, capacity, start }) };
        block
    }

    /// Where the entries start.
    ///
    /// # Safety
    /// `block` came from [`Self::allocate`] and is not freed.
    #[inline]
    unsafe fn entries<T>(block: *mut Self) -> *mut T {
        // SAFETY: the entries follow the header in the same allocation.
        unsafe { block.add(1).cast() }
    }

    /// # Safety
    /// `block` came from [`Self::allocate`] with this `T` and no one uses it any more.
    unsafe fn free<T>(block: *mut Self) {
        // SAFETY: by the caller.
        unsafe {
            let layout = Self::layout::<T>((*block).capacity);
            dealloc(block.cast(), layout);
        }
    }

    /// Free `block` and every block before it.
    ///
    /// # Safety
    /// As [`Self::free`], for each of them.
    unsafe fn free_all<T>(mut block: *mut Self) {
        while !block.is_null() {
            // SAFETY: by the caller.
            unsafe {
                let previous = (*block).previous;
                Self::free::<T>(block);
                block = previous;
            }
        }
    }
}

/// An entry of a posting list that holds no slot: past every bound.
const UNSET: u32 = u32::MAX;
/// How many postings a word's record holds itself.
const IN_RECORD: usize = 3;
/// The entries of a list's first block.
const FIRST_BLOCK: u32 = 8;

/// A word of the head with its postings: the slots of the documents holding it, ascending.
struct Word {
    /// Written once, before anything leads to the record.
    text: Term,
    first: [AtomicU32; IN_RECORD],
    /// The writer's own: how many postings there are.
    length: AtomicU32,
    /// With [`Lists::Arrays`], once the record is full, all postings; with [`Lists::Chunks`], the
    /// newest of the blocks that hold those after the first.
    block: AtomicPtr<Block>,
}

impl Word {
    /// Those of `entries` that are below `bound`.
    ///
    /// # Safety
    /// `entries` leads to `capacity` postings of a list that live as long as `'head`, and `bound`
    /// is the bound of a version the caller has.
    #[inline]
    unsafe fn below<'head>(
        entries: *const AtomicU32,
        capacity: usize,
        bound: u64,
    ) -> &'head [u32] {
        // SAFETY: by the caller; the entries are only ever written as atomics once they are
        // published.
        let held = unsafe { std::slice::from_raw_parts(entries, capacity) };
        // An unset entry is past every bound, whatever the bound is.
        let bound = bound.min(u64::from(UNSET)) as u32;
        let count = if capacity <= FIRST_BLOCK as usize {
            held.iter().take_while(|entry| entry.load(Ordering::Relaxed) < bound).count()
        } else {
            held.partition_point(|entry| entry.load(Ordering::Relaxed) < bound)
        };
        // SAFETY: entries below the bound of a version are not written while it is held, and were
        // written before it was made.
        unsafe { std::slice::from_raw_parts(entries.cast(), count) }
    }

    /// The postings below `bound`, in runs.
    #[inline]
    fn postings(
        &self,
        lists: Lists,
        bound: u64,
    ) -> SmallVec<[&[u32]; 4]> {
        let mut runs: SmallVec<[&[u32]; 4]> = SmallVec::new();
        let mut add = |run: &'_ [u32]| {
            // SAFETY: the run lives as long as the record: blocks are freed with the head.
            runs.push(unsafe { std::slice::from_raw_parts(run.as_ptr(), run.len()) });
        };
        let block = self.block.load(Ordering::Acquire);
        // SAFETY: the record's own entries, and blocks, which are freed with the head only.
        unsafe {
            if block.is_null() {
                add(Self::below(self.first.as_ptr(), IN_RECORD, bound));
            } else if lists == Lists::Arrays {
                add(Self::below(Block::entries(block), (*block).capacity as usize, bound));
            } else {
                let mut blocks: SmallVec<[*mut Block; 16]> = SmallVec::new();
                let mut at = block;
                while !at.is_null() {
                    blocks.push(at);
                    at = (*at).previous;
                }
                add(Self::below(self.first.as_ptr(), IN_RECORD, bound));
                for block in blocks.into_iter().rev() {
                    let run = Self::below(Block::entries(block), (*block).capacity as usize, bound);
                    if run.is_empty() {
                        break;
                    }
                    add(run);
                }
            }
        }
        if runs[0].is_empty() {
            runs.clear();
        }
        runs
    }

    /// The writer's: store `value` as the posting at `index`, for which there is room.
    fn set(
        &self,
        lists: Lists,
        index: u32,
        value: u32,
    ) {
        if (index as usize) < IN_RECORD {
            self.first[index as usize].store(value, Ordering::Relaxed);
            if lists == Lists::Chunks {
                return;
            }
        }
        let mut block = self.block.load(Ordering::Relaxed);
        // SAFETY: blocks are freed with the head only; `index` is below the end of the newest
        // block by the caller, and at or past the start of the one the loop stops at.
        unsafe {
            while !block.is_null() && index < (*block).start {
                block = (*block).previous;
            }
            if !block.is_null() {
                let entries = Block::entries::<AtomicU32>(block);
                (*entries.add((index - (*block).start) as usize)).store(value, Ordering::Relaxed);
            }
        }
    }

    /// The writer's: add `slot`. Returns the bytes of the block this replaced.
    fn push(
        &self,
        lists: Lists,
        slot: u32,
    ) -> usize {
        let length = self.length.load(Ordering::Relaxed);
        let block = self.block.load(Ordering::Relaxed);
        let (room, next) = if block.is_null() {
            (IN_RECORD as u32, FIRST_BLOCK)
        } else {
            // SAFETY: blocks are freed with the head only.
            unsafe { ((*block).start + (*block).capacity, (*block).capacity * 2) }
        };
        let mut replaced = 0;
        if length == room {
            let copied = if lists == Lists::Arrays { length as usize } else { 0 };
            let larger = Block::allocate::<u32>(block, next, if lists == Lists::Arrays { 0 } else { length });
            if broken(1) {
                self.block.store(larger, Ordering::Release);
            }
            // SAFETY: `larger` is this thread's until it is published, and has room for twice what
            // is copied; the source is not written meanwhile, as only the writer writes.
            unsafe {
                let entries = Block::entries::<u32>(larger);
                let source = if block.is_null() { self.first.as_ptr().cast::<u32>() } else { Block::entries::<u32>(block) };
                ptr::copy_nonoverlapping(source, entries, copied);
                for at in copied..next as usize {
                    entries.add(at).write(UNSET);
                }
            }
            self.block.store(larger, publishing());
            if lists == Lists::Arrays && !block.is_null() {
                // SAFETY: as above.
                replaced = unsafe { Block::layout::<u32>((*block).capacity) }.size();
                if broken(2) {
                    // SAFETY: none: a reader may be in it. This is the mistake.
                    unsafe {
                        (*larger).previous = (*block).previous;
                        Block::free::<u32>(block);
                    }
                }
            }
        }
        self.set(lists, length, slot);
        self.length.store(length + 1, Ordering::Relaxed);
        replaced
    }

    /// The writer's: take back the newest posting, `slot`.
    fn pop(
        &self,
        lists: Lists,
        slot: u32,
    ) {
        let length = self.length.load(Ordering::Relaxed);
        assert!(length > 0, "a posting of slot {slot} to take back");
        if !broken(5) {
            self.set(lists, length - 1, UNSET);
        }
        self.length.store(length - 1, Ordering::Relaxed);
    }
}

/// Word to id, by open addressing: each place holds the word's hash above its id plus one, and 0
/// when it is empty.
struct Table {
    places: Box<[AtomicU64]>,
    /// The table this one replaced, kept for its readers.
    previous: *mut Self,
}

impl Table {
    fn allocate(
        places: usize,
        previous: *mut Self,
    ) -> *mut Self {
        assert!(places.is_power_of_two());
        let places = (0..places).map(|_| AtomicU64::new(0)).collect();
        Box::into_raw(Box::new(Self { places, previous }))
    }

    /// The first place at or after `at` that is empty or holds `hash`, and the id there.
    #[inline]
    fn matching(
        &self,
        mut at: usize,
        hash: u32,
    ) -> (usize, u32) {
        let mask = self.places.len() - 1;
        loop {
            let held = self.places[at & mask].load(Ordering::Acquire);
            if held == 0 {
                return (at & mask, NO_TERM);
            }
            if (held >> 32) as u32 == hash {
                return (at & mask, held as u32 - 1);
            }
            at += 1;
        }
    }

    fn insert(
        &self,
        hash: u32,
        id: u32,
    ) {
        let mask = self.places.len() - 1;
        let mut at = hash as usize & mask;
        while self.places[at].load(Ordering::Relaxed) != 0 {
            at = (at + 1) & mask;
        }
        self.places[at].store((u64::from(hash) << 32) | u64::from(id + 1), publishing());
    }
}

/// What a head spent on growing, for the measurements.
#[derive(Default, Clone, Copy, Debug)]
pub struct Growth {
    pub tables_replaced: u64,
    pub table_bytes_kept: u64,
    pub lists_replaced: u64,
    pub list_bytes_kept: u64,
    pub starts_replaced: u64,
    pub start_bytes_kept: u64,
    pub documents_taken_back: u64,
}

/// What only the writer uses.
#[derive(Default)]
struct WriterOnly {
    growth: Growth,
    /// Documents taken back: a reader may be taking a reference to one.
    taken_back: Vec<Arc<Doc>>,
}

pub struct LockFreeHead {
    lists: Lists,
    /// By slot, from [`Arc::into_raw`]; null where there is none yet.
    documents: SteadyChunks<AtomicPtr<Doc>>,
    handed_out: AtomicU64,
    table: AtomicPtr<Table>,
    words: SteadyChunks<MaybeUninit<Word>>,
    /// How many words there are. Their records and first bytes were written before it counts them.
    word_count: AtomicUsize,
    /// By word, its [`start_of`]: with [`Lists::Arrays`] one block, with [`Lists::Chunks`] chunks.
    starts: AtomicPtr<Block>,
    start_chunks: SteadyChunks<u64>,
    /// Set while the writer is at work, to find a second one; never waited for.
    writing: AtomicBool,
    writer_only: UnsafeCell<WriterOnly>,
}

// SAFETY: what readers and the writer share is atomic, or is written before an atomic leads to it
// and not changed after; `writer_only` is used by whoever set `writing` and by `drop`.
unsafe impl Send for LockFreeHead {}
// SAFETY: as above.
unsafe impl Sync for LockFreeHead {}

/// The first eight bytes of `text` as a number, zeros after its end.
fn start_of(text: &str) -> u64 {
    let mut start = [0; 8];
    let length = text.len().min(8);
    start[..length].copy_from_slice(&text.as_bytes()[..length]);
    u64::from_be_bytes(start)
}

/// The one writer at work.
struct Writing<'head>(&'head LockFreeHead);

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        self.0.writing.store(false, Ordering::Release);
    }
}

impl LockFreeHead {
    /// An empty head whose word table has `places` places, a power of two, of which three in four
    /// are used before it grows.
    pub fn new(
        lists: Lists,
        places: usize,
    ) -> Self {
        let starts = if lists == Lists::Arrays {
            Block::allocate::<u64>(ptr::null_mut(), u32::try_from(places / 2).expect("fewer than 2^32 places"), 0)
        } else {
            ptr::null_mut()
        };
        Self {
            lists,
            documents: SteadyChunks::new(256),
            handed_out: AtomicU64::new(0),
            table: AtomicPtr::new(Table::allocate(places, ptr::null_mut())),
            words: SteadyChunks::new(256),
            word_count: AtomicUsize::new(0),
            starts: AtomicPtr::new(starts),
            start_chunks: SteadyChunks::new(1024),
            writing: AtomicBool::new(false),
            writer_only: UnsafeCell::default(),
        }
    }

    fn begin_writing(&self) -> Writing<'_> {
        assert!(!self.writing.swap(true, Ordering::Acquire), "one writer at a time");
        Writing(self)
    }

    /// How many different words the head holds, those of writes taken back included.
    pub fn word_count(&self) -> usize {
        self.word_count.load(Ordering::Acquire)
    }

    /// How many slots hold a document, published or not.
    pub fn handed_out(&self) -> u64 {
        self.handed_out.load(Ordering::Acquire)
    }

    pub fn document(
        &self,
        slot: u64,
    ) -> Option<Arc<Doc>> {
        let place = self.documents.get(slot as usize)?;
        // SAFETY: chunks live as long as the head and start as null pointers. A document is not
        // freed before the head, whether its slot is taken back or not.
        unsafe {
            let document = place.as_ref().load(Ordering::Acquire);
            if document.is_null() {
                return None;
            }
            Arc::increment_strong_count(document);
            Some(Arc::from_raw(document))
        }
    }

    /// The record of the word `id`.
    ///
    /// # Safety
    /// The table or the count led to `id`.
    #[inline]
    unsafe fn word(
        &self,
        id: u32,
    ) -> &Word {
        // SAFETY: the record was written before what led to it, by the caller, and never moves.
        unsafe { self.words.get(id as usize).expect("a word's record is there").as_ref().assume_init_ref() }
    }

    #[inline]
    fn table(&self) -> &Table {
        // SAFETY: a table is written before it is published, and freed with the head only.
        unsafe { &*self.table.load(Ordering::Acquire) }
    }

    /// The id of `term` in `table`, from the place `at` on.
    fn find_from(
        &self,
        table: &Table,
        mut at: usize,
        hash: u32,
        term: &str,
    ) -> u32 {
        loop {
            let (place, id) = table.matching(at, hash);
            // SAFETY: the table led to `id`.
            if id == NO_TERM || unsafe { self.word(id) }.text.as_str() == term {
                return id;
            }
            at = place + 1;
        }
    }

    /// The ids of a document's terms, [`NO_TERM`] for a new one: one step of all of them at a
    /// time, so that their cache misses overlap.
    fn find_all(
        &self,
        document: &Doc,
    ) -> Vec<u32> {
        let table = self.table();
        let places: SmallVec<[(usize, u32); 128]> =
            hashed_terms(document).map(|(hash, _)| table.matching(hash as usize, hash)).collect();
        let texts: SmallVec<[*const u8; 128]> = places
            .iter()
            .map(|&(_, id)| {
                if id == NO_TERM {
                    ptr::null()
                } else {
                    // SAFETY: the table led to `id`.
                    unsafe { self.word(id) }.text.as_ptr()
                }
            })
            .collect();
        hashed_terms(document)
            .zip(&places)
            .zip(&texts)
            .map(|(((hash, term), &(place, id)), &text)| {
                // `text` is only there to have been loaded with the others.
                std::hint::black_box(text);
                // SAFETY: the table led to `id`.
                if id == NO_TERM || unsafe { self.word(id) }.text.as_str() == term {
                    id
                } else {
                    self.find_from(table, place + 1, hash, term)
                }
            })
            .collect()
    }

    /// The writer's: give `term`, which the head does not hold, the next id.
    fn add_word(
        &self,
        hash: u32,
        term: Term,
        growth: &mut Growth,
    ) -> u32 {
        let count = self.word_count.load(Ordering::Relaxed);
        let id = u32::try_from(count).expect("fewer than 2^32 words");
        assert!(id < NO_TERM - 1, "fewer than 2^32 - 2 words");
        let mut table = self.table();
        if (count + 1) * 4 > table.places.len() * 3 {
            let old = self.table.load(Ordering::Relaxed);
            let larger = Table::allocate(table.places.len() * 2, old);
            // SAFETY: just allocated; freed with the head only.
            let filled = unsafe { &*larger };
            for place in &table.places {
                let held = place.load(Ordering::Relaxed);
                if held != 0 {
                    filled.insert((held >> 32) as u32, held as u32 - 1);
                }
            }
            self.table.store(larger, publishing());
            growth.tables_replaced += 1;
            growth.table_bytes_kept += table.places.len() as u64 * 8;
            table = filled;
        }
        if broken(6) {
            table.insert(hash, id);
        }
        let start = start_of(&term);
        let record = Word {
            text: term,
            first: [const { AtomicU32::new(UNSET) }; IN_RECORD],
            length: AtomicU32::new(0),
            block: AtomicPtr::new(ptr::null_mut()),
        };
        // SAFETY: nothing leads to the record yet, and the writer is alone.
        unsafe { self.words.get_or_allocate(count).write(MaybeUninit::new(record)) };
        self.add_start(count, start, growth);
        self.word_count.store(count + 1, publishing());
        if !broken(6) {
            table.insert(hash, id);
        }
        id
    }

    /// The writer's: store the first bytes of the word `at`, which nothing leads to yet.
    fn add_start(
        &self,
        at: usize,
        start: u64,
        growth: &mut Growth,
    ) {
        if self.lists == Lists::Chunks {
            // SAFETY: no reader looks at entries past the count.
            unsafe { self.start_chunks.get_or_allocate(at).write(start) };
            return;
        }
        let mut block = self.starts.load(Ordering::Relaxed);
        // SAFETY: blocks are freed with the head only; entries past the count are the writer's.
        unsafe {
            let capacity = (*block).capacity;
            if at == capacity as usize {
                let larger = Block::allocate::<u64>(block, capacity * 2, 0);
                ptr::copy_nonoverlapping(Block::entries::<u64>(block), Block::entries::<u64>(larger), at);
                self.starts.store(larger, publishing());
                growth.starts_replaced += 1;
                growth.start_bytes_kept += Block::layout::<u64>(capacity).size() as u64;
                block = larger;
            }
            Block::entries::<u64>(block).add(at).write(start);
        }
    }

    /// Add `document` under the next slot. Panics when another writer is at work.
    pub fn append(
        &self,
        document: Arc<Doc>,
        clock: &mut Instant,
    ) -> u64 {
        let writing = self.begin_writing();
        // SAFETY: `writing` makes this the only one at work.
        let writer_only = unsafe { &mut *self.writer_only.get() };
        let slot = self.handed_out.load(Ordering::Relaxed);
        let narrow = u32::try_from(slot).expect("fewer than 2^32 documents in a head");
        assert_ne!(narrow, UNSET, "fewer than 2^32 - 1 documents in a head");
        let mut ids = self.find_all(&document);
        prof_since(PH_LOOKUP, clock);
        if ids.contains(&NO_TERM) {
            for (at, (hash, _)) in hashed_terms(&document).enumerate() {
                if ids[at] == NO_TERM {
                    ids[at] = self.add_word(hash, document.terms[at].term.clone(), &mut writer_only.growth);
                }
            }
            prof_since(PH_TERMS_INC, clock);
        }
        for &id in &ids {
            // SAFETY: the table led to `id`, or it was added above.
            let replaced = unsafe { self.word(id) }.push(self.lists, narrow);
            writer_only.growth.lists_replaced += u64::from(replaced > 0);
            writer_only.growth.list_bytes_kept += replaced as u64;
        }
        // SAFETY: chunks live as long as the head and start as null pointers.
        unsafe { self.documents.get_or_allocate(slot as usize).as_ref() }
            .store(Arc::into_raw(document).cast_mut(), Ordering::Release);
        self.handed_out.store(slot + 1, Ordering::Release);
        prof_since(PH_POST_INSERT, clock);
        drop(writing);
        slot
    }

    /// Take back the documents at and past `bound`, newest first, and return how many. No version
    /// with a higher bound may be read any more: the caller has the newest published one, and the
    /// writes past it were given up. Their words stay, without postings.
    ///
    /// # Safety
    /// No one reads with a higher bound, now or later, until as many slots were handed out again.
    pub unsafe fn truncate(
        &self,
        bound: u64,
    ) -> u64 {
        let handed_out = self.handed_out();
        if handed_out <= bound {
            return 0;
        }
        let writing = self.begin_writing();
        // SAFETY: `writing` makes this the only one at work.
        let writer_only = unsafe { &mut *self.writer_only.get() };
        for slot in (bound..handed_out).rev() {
            let place = self.documents.get(slot as usize).expect("a slot that was handed out");
            // SAFETY: the head's own reference, put there by `append`.
            let document = unsafe { Arc::from_raw(place.as_ref().swap(ptr::null_mut(), Ordering::AcqRel)) };
            for id in self.find_all(&document) {
                assert_ne!(id, NO_TERM, "a document's words are in the head");
                // SAFETY: the table led to `id`.
                unsafe { self.word(id) }.pop(self.lists, slot as u32);
            }
            writer_only.taken_back.push(document);
        }
        writer_only.growth.documents_taken_back += handed_out - bound;
        self.handed_out.store(bound, Ordering::Release);
        drop(writing);
        handed_out - bound
    }

    /// What growing cost so far. Panics when the writer is at work.
    pub fn growth(&self) -> Growth {
        let _writing = self.begin_writing();
        // SAFETY: `_writing` makes this the only one at work.
        unsafe { (*self.writer_only.get()).growth }
    }

    /// Call `read` with the slots below `bound` of the documents holding `term`, in runs.
    ///
    /// # Safety
    /// `bound` is at most that of a version the caller holds, or of the write it is making.
    pub unsafe fn read_slots<T>(
        &self,
        term: &str,
        bound: u64,
        read: impl FnOnce(&[&[u32]]) -> T,
    ) -> T {
        let hash = term_hash(term);
        let id = self.find_from(self.table(), hash as usize, hash, term);
        if id == NO_TERM {
            return read(&[]);
        }
        // SAFETY: the table led to `id`.
        read(&unsafe { self.word(id) }.postings(self.lists, bound))
    }

    /// Call `visit` with each term starting with `prefix` that a document below `bound` holds,
    /// and its slots below `bound`, in runs. The terms come in no order.
    ///
    /// # Safety
    /// `bound` is at most that of a version the caller holds, or of the write it is making.
    pub unsafe fn for_each_with_prefix(
        &self,
        prefix: &str,
        bound: u64,
        mut visit: impl FnMut(&str, &[&[u32]]),
    ) {
        let compared = prefix.len().min(8) as u32;
        let mask = if compared == 0 { 0 } else { u64::MAX << (64 - 8 * compared) };
        let start = start_of(prefix);
        let mut look_at = |first: usize, starts: &[u64]| {
            for (at, held) in starts.iter().enumerate() {
                if held & mask == start {
                    // SAFETY: the count led to the id.
                    let word = unsafe { self.word((first + at) as u32) };
                    if word.text.starts_with(prefix) {
                        let runs = word.postings(self.lists, bound);
                        if !runs.is_empty() {
                            visit(&word.text, &runs);
                        }
                    }
                }
            }
        };
        // The count before the entries: they are at least as new.
        let count = self.word_count.load(Ordering::Acquire);
        if self.lists == Lists::Arrays {
            let block = self.starts.load(Ordering::Acquire);
            // SAFETY: freed with the head only; the entries below the count were written before it
            // and do not change.
            unsafe {
                let count = if broken(3) { (*block).capacity as usize } else { count };
                look_at(0, std::slice::from_raw_parts(Block::entries(block), count));
            }
            return;
        }
        let mut first = 0;
        for (entries, length) in self.start_chunks.allocated() {
            if first >= count {
                break;
            }
            let length = if broken(3) { length } else { length.min(count - first) };
            // SAFETY: as above.
            look_at(first, unsafe { std::slice::from_raw_parts(entries.as_ptr(), length) });
            first += length;
        }
    }
}

impl Drop for LockFreeHead {
    fn drop(&mut self) {
        // SAFETY: no one else has the head any more; every pointer below is the head's own.
        unsafe {
            for slot in 0..*self.handed_out.get_mut() {
                if let Some(mut place) = self.documents.get(slot as usize) {
                    let document = *place.as_mut().get_mut();
                    if !document.is_null() {
                        drop(Arc::from_raw(document));
                    }
                }
            }
            for id in 0..*self.word_count.get_mut() {
                let word = self.words.get(id).expect("a word's record is there").as_mut().assume_init_mut();
                Block::free_all::<u32>(*word.block.get_mut());
                ptr::drop_in_place(word);
            }
            Block::free_all::<u64>(*self.starts.get_mut());
            let mut table = *self.table.get_mut();
            while !table.is_null() {
                table = Box::from_raw(table).previous;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DocTerm;
    use super::*;

    fn setting(
        name: &str,
        default: u64,
    ) -> u64 {
        std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
    }

    /// A number that depends on both and on nothing else.
    fn mixed(
        a: u64,
        b: u64,
    ) -> u64 {
        let mut mixed = (a << 32 | b).wrapping_add(0x9e37_79b9_7f4a_7c15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    fn name(word: u64) -> String {
        format!("{}word{word}", ["a", "b", "international"][word as usize % 3])
    }

    /// Whether the document at `slot` holds `word`: word 0 always, later words ever more rarely,
    /// and each not before its first possible slot, so that new words keep coming.
    fn holds(
        slot: u64,
        word: u64,
    ) -> bool {
        word == 0 || (slot * 2 >= word && mixed(slot, word) % (word / 2 + 1).min(12) == 0)
    }

    fn document(
        words: impl Iterator<Item = u64>,
        tokens: u64,
    ) -> Arc<Doc> {
        let mut terms: Vec<DocTerm> = words
            .map(|word| {
                let text = name(word);
                DocTerm { term: Term::from(text.as_str()), freq: 1, hash: term_hash(&text), positions: Box::default() }
            })
            .collect();
        terms.sort_unstable_by(|a, b| a.term.cmp(&b.term));
        Arc::new(Doc { terms, tokens: tokens as u32, ..Doc::default() })
    }

    /// One writer appends as fast as it can, now and then appends documents it takes back, and
    /// publishes bounds; readers check every answer against what the bound they took, and bounds
    /// they took long ago, must give.
    #[test]
    fn ftp34_readers_and_a_writer() {
        P34_BREAK.store(setting("FTP_P34_BREAK", 0) as u8, Ordering::Relaxed);
        let documents = setting("FTP_P34_DOCUMENTS", if cfg!(miri) { 40 } else { 2_000 });
        let words = documents * 2;
        let rounds = setting("FTP_P34_ROUNDS", if cfg!(miri) { 1 } else { 20 });
        let readers = setting("FTP_P34_READERS", if cfg!(miri) { 2 } else { 6 });
        for round in 0..rounds {
            for lists in [Lists::Arrays, Lists::Chunks] {
                let head = LockFreeHead::new(lists, 8);
                let published = AtomicU64::new(0);
                let checks = AtomicU64::new(0);
                std::thread::scope(|scope| {
                    for reader in 0..readers {
                        let (head, published, checks) = (&head, &published, &checks);
                        scope.spawn(move || {
                            let mut old = 0;
                            let mut step = reader;
                            loop {
                                let newest = published.load(Ordering::Acquire);
                                if mixed(step, round) % 8 == 0 {
                                    old = newest;
                                }
                                let bound = if step % 2 == 0 { newest } else { old };
                                let expected = |word: u64| (0..bound).filter(|&slot| holds(slot, word)).map(|slot| slot as u32).collect::<Vec<_>>();
                                let word = if step % 3 == 0 { 0 } else { mixed(step, 7) % words };
                                // SAFETY: the bound was published.
                                let found = unsafe { head.read_slots(&name(word), bound, |runs| runs.concat()) };
                                assert_eq!(found, expected(word), "{lists:?}: word {word} below {bound}");
                                if step % 4 == 0 {
                                    let letter = ["a", "b", "internationalw"][step as usize / 4 % 3];
                                    let mut found = 0;
                                    // SAFETY: the bound was published.
                                    unsafe {
                                        head.for_each_with_prefix(letter, bound, |text, runs| {
                                            let word = text.split_once("word").expect("a word of the test").1.parse().expect("its number");
                                            assert_eq!(runs.concat(), expected(word), "{lists:?}: prefix, word {word} below {bound}");
                                            found += 1;
                                        })
                                    };
                                    let there = (0..words).filter(|&word| name(word).starts_with(letter) && (0..bound).any(|slot| holds(slot, word))).count();
                                    assert_eq!(found, there, "{lists:?}: words with the prefix {letter} below {bound}");
                                }
                                if bound > 0 {
                                    let slot = mixed(step, 3) % bound;
                                    assert_eq!(head.document(slot).map(|document| u64::from(document.tokens)), Some(slot));
                                }
                                // Past the bound: whatever it is, it is whole.
                                if let Some(document) = head.document(bound) {
                                    assert!(!document.terms.is_empty());
                                }
                                checks.fetch_add(1, Ordering::Relaxed);
                                step += readers;
                                if newest == documents {
                                    return;
                                }
                            }
                        });
                    }
                    for slot in 0..documents {
                        if slot % 5 == 3 {
                            for extra in 0..1 + slot % 7 {
                                head.append(document((0..words).filter(|&word| mixed(word, slot + extra) % 5 == 0).take(60), 0), &mut Instant::now());
                            }
                            // SAFETY: no higher bound was published.
                            assert_eq!(unsafe { head.truncate(slot) }, 1 + slot % 7);
                        }
                        let added = head.append(document((0..words).filter(|&word| holds(slot, word)), slot), &mut Instant::now());
                        assert_eq!(added, slot);
                        published.store(slot + 1, Ordering::Release);
                    }
                });
                if round == 0 {
                    println!("P34RACE {lists:?}: {documents} documents, {} words, {} checks by {readers} readers; {:?}", head.word_count(), checks.into_inner(), head.growth());
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "one writer at a time")]
    fn ftp34_a_second_writer_panics() {
        let head = LockFreeHead::new(Lists::Arrays, 8);
        let _writing = head.begin_writing();
        head.append(document(0..1, 0), &mut Instant::now());
    }
}
