//! A search graph's links: each record's list of neighbour ids, packed in copy-on-write blocks.
//!
//! ```text
//! LinkBlocks.root --> Page (64 blocks) --> Block (32 consecutive ids)
//!                     present, of each       present: which of the 32 ids have a record
//!                     of its blocks          data:    row offsets | row 0 | row 1 | ...
//! ```
//!
//! A page repeats its blocks' `present`, so whether an id has a record is read from the page alone.
//! A search asks that of every id it meets, and each block is an allocation of its own: on ARM,
//! over 1M records, that read took 142 ns an id from the block (#4633).
//!
//! A block holds one row per record, in id order, so a record's row is the number of present ids
//! below it. `data` starts with one offset per row plus one, packed into link-sized words; then
//! every row's links follow, back to back. An edit of a record's links moves only the links after
//! them, inside the block; one that adds or drops a record may move the whole block, by a word of
//! offsets.
//!
//! Pages and blocks are shared between clones, and an edit copies the page and the block it
//! changes when another clone shares them. The root is one pointer per 2,048 ids, and a clone
//! copies it.

use std::array::from_fn;
use std::mem::size_of;
use std::sync::Arc;

use roaring::{RoaringBitmap, RoaringTreemap};

use super::error::WriteError;

/// Consecutive ids in a block.
const BLOCK_IDS: u64 = 32;
/// Blocks in a page.
const PAGE_BLOCKS: u64 = 64;
/// Consecutive ids in a page.
const PAGE_IDS: u64 = BLOCK_IDS * PAGE_BLOCKS;
/// A full block's offsets: one per row, plus one.
const MAX_OFFSETS: usize = BLOCK_IDS as usize + 1;
/// The two reference counts in front of an `Arc`'s value.
const ARC_HEADER_BYTES: usize = 2 * size_of::<usize>();

/// The integer a graph stores its ids in: `u32` while every id fits, else `u64`.
pub trait LinkWidth: Copy + Into<u64> {
    const LOG2_BITS: u32 = size_of::<Self>().ilog2() + 3;

    /// `value` in a link-sized word. It fits: a graph is widened before it is given an id that would
    /// not, and a word of offsets is as wide as a link.
    fn pack(value: u64) -> Self;
}

impl LinkWidth for u32 {
    fn pack(value: u64) -> Self {
        value as Self
    }
}

impl LinkWidth for u64 {
    fn pack(value: u64) -> Self {
        value
    }
}

/// The bits of a block's row offsets, the same for every block of a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffsetWidth {
    log2_bits: u32,
}

impl OffsetWidth {
    pub const BITS_16: Self = Self { log2_bits: 4 };
    pub const BITS_32: Self = Self { log2_bits: 5 };

    /// The narrowest offsets that reach the end of a block of full rows.
    pub const fn for_max_links(max_links: usize) -> Self {
        if max_links.saturating_mul(BLOCK_IDS as usize) <= u16::MAX as usize {
            Self::BITS_16
        } else {
            Self::BITS_32
        }
    }

    const fn max_offset(self) -> u64 {
        (1 << (1 << self.log2_bits)) - 1
    }

    /// log2 of how many offsets one word of `L` packs.
    const fn log2_per_word<L: LinkWidth>(self) -> u32 {
        L::LOG2_BITS - self.log2_bits
    }

    /// The words of `L` that `rows + 1` offsets take; none for a block with no rows.
    const fn header_words<L: LinkWidth>(
        self,
        rows: usize,
    ) -> usize {
        if rows == 0 {
            0
        } else {
            (rows >> self.log2_per_word::<L>()) + 1
        }
    }

    /// Offset `index` of the block whose data is `data`; `None` if it is past the data's end.
    fn read<L: LinkWidth>(
        self,
        data: &[L],
        index: usize,
    ) -> Option<usize> {
        let log2_per_word = self.log2_per_word::<L>();
        let position = index & ((1 << log2_per_word) - 1);
        let word: u64 = (*data.get(index >> log2_per_word)?).into();
        Some(((word >> (position << self.log2_bits)) & self.max_offset()) as usize)
    }

    /// Header word `word` of a block whose offsets are `offsets`.
    fn header_word<L: LinkWidth>(
        self,
        offsets: &[usize],
        word: usize,
    ) -> L {
        let per_word = 1 << self.log2_per_word::<L>();
        let packed = offsets
            .iter()
            .skip(word * per_word)
            .take(per_word)
            .enumerate()
            .fold(0, |packed, (position, &offset)| {
                packed | ((offset as u64) << (position << self.log2_bits))
            });
        L::pack(packed)
    }
}

/// The links of up to 32 consecutive ids: a small CSR matrix without values, with a row only for
/// an id that has a record.
#[derive(Clone)]
struct Block<L> {
    /// Bit `i`: the block's `i`-th id has a record.
    present: u32,
    /// The row offsets, then the rows. An offset counts links from the end of the offsets.
    data: Vec<L>,
}

impl<L: LinkWidth> Block<L> {
    const EMPTY: Self = Self {
        present: 0,
        data: Vec::new(),
    };

    const fn rows(&self) -> usize {
        self.present.count_ones() as usize
    }

    const fn contains(
        &self,
        slot: u32,
    ) -> bool {
        (self.present >> slot) & 1 == 1
    }

    /// The row of `slot`: how many present ids are below it.
    const fn row_of(
        &self,
        slot: u32,
    ) -> usize {
        (self.present & ((1 << slot) - 1)).count_ones() as usize
    }

    /// The links of `slot`, if it has a record. `None` too if the offsets do not lie in `data`,
    /// which no edit leaves behind.
    fn links(
        &self,
        offset_width: OffsetWidth,
        slot: u32,
    ) -> Option<&[L]> {
        if !self.contains(slot) {
            return None;
        }
        let row = self.row_of(slot);
        let header = offset_width.header_words::<L>(self.rows());
        let start = header + offset_width.read(&self.data, row)?;
        let end = header + offset_width.read(&self.data, row + 1)?;
        self.data.get(start..end)
    }

    /// The `rows + 1` offsets, unpacked: ascending, the last at the end of `data`. `None` if they
    /// are not, which no edit leaves behind.
    fn offsets(
        &self,
        offset_width: OffsetWidth,
    ) -> Option<[usize; MAX_OFFSETS]> {
        let rows = self.rows();
        let mut offsets = [0; MAX_OFFSETS];
        if rows > 0 {
            for (index, offset) in offsets.iter_mut().enumerate().take(rows + 1) {
                *offset = offset_width.read(&self.data, index)?;
            }
        }
        let end = offset_width.header_words::<L>(rows) + offsets[rows];
        (offsets[..=rows].is_sorted() && end == self.data.len()).then_some(offsets)
    }

    /// Gives `slot` the row `links`, or no row, and rewrites the offsets. `None`, and nothing
    /// changes, if the block's offsets are wrong or do not reach the new end.
    fn replace_row(
        &mut self,
        offset_width: OffsetWidth,
        slot: u32,
        links: Option<&[u64]>,
    ) -> Option<()> {
        // At most 32 rows, before and after, so no index below is past the last offset.
        let old = self.offsets(offset_width)?;
        let old_rows = self.rows();
        let row = self.row_of(slot);
        let rows_out = usize::from(self.contains(slot));
        let rows_in = usize::from(links.is_some());
        let links = links.unwrap_or_default();
        let (start, end) = (old[row], old[row + rows_out]);
        let rows = old_rows - rows_out + rows_in;

        // Up to the row, the offsets stay; past it, they move by the change in its length.
        let new: [usize; MAX_OFFSETS] = from_fn(|index| {
            if index <= row {
                old[index]
            } else if index <= rows {
                old[index + rows_out - rows_in] - end + start + links.len()
            } else {
                0
            }
        });
        if new[rows] as u64 > offset_width.max_offset() {
            return None;
        }

        let old_header = offset_width.header_words::<L>(old_rows);
        let new_header = offset_width.header_words::<L>(rows);
        self.reserve((new_header + links.len()).saturating_sub(old_header + end - start));
        self.data.splice(
            old_header + start..old_header + end,
            links.iter().map(|&link| L::pack(link)),
        );
        self.data.splice(
            ..old_header,
            (0..new_header).map(|word| offset_width.header_word(&new[..=rows], word)),
        );
        self.present = self.present & !(1 << slot) | ((rows_in as u32) << slot);
        Some(())
    }

    /// Room for `additional` more words, with an eighth of the block to spare when it must grow.
    /// `Vec`'s own growth doubles, so one edit of a copied block would double its bytes.
    fn reserve(
        &mut self,
        additional: usize,
    ) {
        if self.data.capacity() - self.data.len() < additional {
            self.data.reserve_exact(additional.max(self.data.len() / 8));
        }
    }
}

/// 64 consecutive blocks.
#[derive(Clone)]
struct Page<L> {
    /// Each block's `present`: 0 for a block with no record.
    present: [u32; PAGE_BLOCKS as usize],
    /// `None` for a block with no record.
    blocks: [Option<Arc<Block<L>>>; PAGE_BLOCKS as usize],
}

impl<L: LinkWidth> Page<L> {
    fn empty() -> Self {
        Self {
            present: [0; PAGE_BLOCKS as usize],
            blocks: from_fn(|_| None),
        }
    }

    const fn contains(
        &self,
        block: usize,
        slot: u32,
    ) -> bool {
        (self.present[block] >> slot) & 1 == 1
    }

    /// [`Block::replace_row`] in block `block`, and the only edit of `present`. A block left with no
    /// row goes.
    fn replace_row(
        &mut self,
        offset_width: OffsetWidth,
        block: usize,
        slot: u32,
        links: Option<&[u64]>,
    ) -> Option<()> {
        let present = &mut self.present[block];
        let block = &mut self.blocks[block];
        if links.is_none() && *present & !(1 << slot) == 0 {
            *present = 0;
            *block = None;
            return Some(());
        }
        let block = Arc::make_mut(block.get_or_insert_with(|| Arc::new(Block::EMPTY)));
        block.replace_row(offset_width, slot, links)?;
        *present = block.present;
        Some(())
    }
}

/// Adds to `bitmaps`, a set's bitmaps of 2³² ids each so far, ascending, the ids from `start` on
/// that `bits` holds, one bit each, least significant first, all in one 65,536-id container.
fn push_stretch(
    bitmaps: &mut Vec<(u32, RoaringBitmap)>,
    start: u64,
    bits: &[u8],
) {
    let high = u32::try_from(start >> 32).unwrap_or_default();
    let low = u32::try_from(start & u64::from(u32::MAX)).unwrap_or_default();
    let stretch = RoaringBitmap::from_lsb0_bytes(low, bits);
    match bitmaps.last_mut() {
        Some((last, bitmap)) if *last == high => *bitmap |= stretch,
        _ => bitmaps.push((high, stretch)),
    }
}

/// Every record's links, by id.
#[derive(Clone)]
pub struct LinkBlocks<L> {
    offset_width: OffsetWidth,
    /// The page of `root[0]`. The root spans only the pages between the lowest and the highest
    /// record, so a small graph of high ids stays small. The engine's ids are dense, so a big
    /// graph's span is about its count.
    first_page: u64,
    root: Vec<Option<Arc<Page<L>>>>,
}

/// Where `id`'s links are: its page, its block in the page, its slot in the block.
const fn locate(id: u64) -> (u64, usize, u32) {
    (
        id / PAGE_IDS,
        (id / BLOCK_IDS % PAGE_BLOCKS) as usize,
        (id % BLOCK_IDS) as u32,
    )
}

impl<L: LinkWidth> LinkBlocks<L> {
    pub const fn new(offset_width: OffsetWidth) -> Self {
        Self {
            offset_width,
            first_page: 0,
            root: Vec::new(),
        }
    }

    /// `page`'s index in the root. Past the root's end when the root does not reach it, on
    /// either side.
    const fn root_index(
        &self,
        page: u64,
    ) -> usize {
        page.wrapping_sub(self.first_page) as usize
    }

    fn page(
        &self,
        page: u64,
    ) -> Option<&Page<L>> {
        self.root.get(self.root_index(page))?.as_deref()
    }

    pub fn contains(
        &self,
        id: u64,
    ) -> bool {
        let (page, block, slot) = locate(id);
        self.page(page)
            .is_some_and(|page| page.contains(block, slot))
    }

    /// `id`'s links, if it has a record.
    pub fn links(
        &self,
        id: u64,
    ) -> Option<&[L]> {
        let (page, block, slot) = locate(id);
        let block = self.page(page)?.blocks[block].as_deref()?;
        block.links(self.offset_width, slot)
    }

    /// Writes `id`'s record: `links` replace the ones it had. Whether the record is new.
    pub fn set(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Result<bool, WriteError> {
        let (page, block, slot) = locate(id);
        let offset_width = self.offset_width;
        let page = self
            .reach_page(page)
            .get_or_insert_with(|| Arc::new(Page::empty()));
        let page = Arc::make_mut(page);
        let is_new = !page.contains(block, slot);
        let replaced = page.replace_row(offset_width, block, slot, Some(links));
        replaced.ok_or(WriteError::BrokenBlock(id))?;
        Ok(is_new)
    }

    /// Drops `id`'s record, and its block once that holds none. Whether it had one.
    pub fn remove(
        &mut self,
        id: u64,
    ) -> Result<bool, WriteError> {
        // Nothing is copied for an id with no record.
        if !self.contains(id) {
            return Ok(false);
        }
        let (page, block, slot) = locate(id);
        let index = self.root_index(page);
        let Some(Some(page)) = self.root.get_mut(index) else {
            return Ok(false);
        };
        let replaced = Arc::make_mut(page).replace_row(self.offset_width, block, slot, None);
        replaced.ok_or(WriteError::BrokenBlock(id))?;
        Ok(true)
    }

    /// Extends the root, on either side, to span `page`, and gives its place there.
    fn reach_page(
        &mut self,
        page: u64,
    ) -> &mut Option<Arc<Page<L>>> {
        if self.root.is_empty() {
            self.first_page = page;
        }
        if page < self.first_page {
            let missing = (self.first_page - page) as usize;
            self.root.splice(..0, (0..missing).map(|_| None));
            self.first_page = page;
        }
        let index = self.root_index(page);
        if index >= self.root.len() {
            self.root.resize(index + 1, None);
        }
        &mut self.root[index]
    }

    /// Every block, with its first id, ascending.
    fn blocks(&self) -> impl Iterator<Item = (u64, &Block<L>)> {
        (self.first_page..)
            .zip(&self.root)
            .filter_map(|(page, entry)| Some((page, entry.as_ref()?)))
            .flat_map(|(page, entry)| {
                let first_ids =
                    (0..PAGE_BLOCKS).map(move |block| page * PAGE_IDS + block * BLOCK_IDS);
                first_ids.zip(entry.blocks.iter())
            })
            .filter_map(|(first_id, block)| Some((first_id, block.as_deref()?)))
    }

    /// Every id with a record, ascending.
    pub fn ids(&self) -> impl Iterator<Item = u64> {
        self.blocks().flat_map(|(first_id, block)| {
            (0..BLOCK_IDS as u32)
                .filter(|&slot| block.contains(slot))
                .map(move |slot| first_id + u64::from(slot))
        })
    }

    /// Every id with a record, as a set. A block's `present` is its ids' bits already: they go into
    /// the set 4 bytes a block, one stretch of a 65,536-id container at a time, with no step an id.
    pub fn id_set(&self) -> RoaringTreemap {
        let mut bitmaps = Vec::new();
        // The bits of the ids from `start` on, all in one container.
        let mut bits: Vec<u8> = Vec::new();
        let mut start = 0;
        for (first_id, block) in self.blocks() {
            if !bits.is_empty() && first_id >> 16 != start >> 16 {
                push_stretch(&mut bitmaps, start, &bits);
                bits.clear();
            }
            if bits.is_empty() {
                start = first_id;
            }
            // A block with no record between is zeros.
            bits.resize(
                usize::try_from((first_id - start) / 8).unwrap_or_default(),
                0,
            );
            bits.extend_from_slice(&block.present.to_le_bytes());
        }
        if !bits.is_empty() {
            push_stretch(&mut bitmaps, start, &bits);
        }
        RoaringTreemap::from_bitmaps(bitmaps)
    }

    /// The same records with 8-byte links. Shares nothing with `self`. A graph does this at most
    /// once, so it writes one record at a time.
    pub fn widen(&self) -> Result<LinkBlocks<u64>, WriteError> {
        let mut wide = LinkBlocks::new(self.offset_width);
        for id in self.ids() {
            let links = self.links(id).ok_or(WriteError::BrokenBlock(id))?.iter();
            wide.set(id, &links.map(|&link| link.into()).collect::<Vec<_>>())?;
        }
        Ok(wide)
    }

    /// Frees the spare room edits left, in the root and in the blocks no other clone shares.
    pub fn shrink_to_fit(&mut self) {
        self.root.shrink_to_fit();
        self.root
            .iter_mut()
            .flatten()
            .filter_map(Arc::get_mut)
            .flat_map(|page| page.blocks.iter_mut().flatten())
            .filter_map(Arc::get_mut)
            .for_each(|block| block.data.shrink_to_fit());
    }

    /// The bytes allocated, a page or a block that another clone shares counted whole. Walks
    /// every block.
    pub fn memory_usage(&self) -> usize {
        let pages = self.root.iter().flatten().count();
        self.root.capacity() * size_of::<Option<Arc<Page<L>>>>()
            + pages * (ARC_HEADER_BYTES + size_of::<Page<L>>())
            + self
                .blocks()
                .map(|(_, block)| {
                    ARC_HEADER_BYTES
                        + size_of::<Block<L>>()
                        + block.data.capacity() * size_of::<L>()
                })
                .sum::<usize>()
    }

    /// The broken edit of the Constraint 19 control: [`Self::set`] on an existing block, without
    /// the copy.
    #[cfg(test)]
    pub fn set_in_place(
        &mut self,
        id: u64,
        links: &[u64],
    ) -> Option<()> {
        let (page, block, slot) = locate(id);
        let page = self.root[self.root_index(page)].as_ref()?;
        let block = Arc::as_ptr(page.blocks[block].as_ref()?).cast_mut();
        // SAFETY: the test runs on one thread and holds no reference into the block.
        unsafe { (*block).replace_row(self.offset_width, slot, Some(links)) }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::super::error::TestResult;
    use super::*;

    /// Whether `contains` and the blocks both say that `blocks` holds `ids` and no other id, in the
    /// pages from 4 to 8 and past either end.
    fn holds<L: LinkWidth>(
        blocks: &LinkBlocks<L>,
        ids: &BTreeSet<u64>,
    ) -> bool {
        let in_block = |id| {
            let (page, block, slot) = locate(id);
            let block = blocks.page(page)?.blocks[block].as_deref()?;
            Some(block.contains(slot))
        };
        let mut all = [0, u64::MAX].into_iter().chain(4 * PAGE_IDS..9 * PAGE_IDS);
        all.all(|id| {
            let held = ids.contains(&id);
            blocks.contains(id) == held && in_block(id).unwrap_or_default() == held
        })
    }

    /// A page says of every id what its block says, in each of 30 clones: after new records, rewrites,
    /// refused lists and removes, that of a block's last record included. Each clone's edits are all
    /// in one page, so it copies that page and shares the others.
    #[test]
    fn a_page_says_which_ids_its_blocks_hold() -> TestResult {
        let mut rng = StdRng::seed_from_u64(1);
        let mut blocks = LinkBlocks::<u32>::new(OffsetWidth::BITS_16);
        let mut ids = BTreeSet::new();
        let mut versions = Vec::new();
        let (mut emptied, mut refused) = (0, 0);
        for round in 0..30 {
            versions.push((blocks.clone(), ids.clone()));
            let page = [6, 5, 7][round % 3];
            for _ in 0..200 {
                // Three ids to a block, so that many a remove takes a block's last.
                let block = page * PAGE_BLOCKS + rng.random_range(0..PAGE_BLOCKS);
                let id = block * BLOCK_IDS + [0, 9, 31][rng.random_range(0..3)];
                match rng.random_range(0..9) {
                    0..4 => assert_eq!(blocks.set(id, &[id, 1]), Ok(ids.insert(id))),
                    4 => {
                        let too_long = blocks.set(id, &vec![0; 1 << 16]);
                        assert_eq!(too_long, Err(WriteError::BrokenBlock(id)));
                        refused += 1;
                    }
                    _ => {
                        let removed = ids.remove(&id);
                        assert_eq!(blocks.remove(id), Ok(removed));
                        let mut rest = ids.range(block * BLOCK_IDS..(block + 1) * BLOCK_IDS);
                        emptied += usize::from(removed && rest.next().is_none());
                    }
                }
            }
            if round >= 3 {
                let (old, _) = &versions[round];
                for other in 5..8 {
                    let pages = [old, &blocks].map(|blocks| &blocks.root[other - 5]);
                    let [Some(before), Some(after)] = pages else {
                        return Err(WriteError::NoRecord(0).into());
                    };
                    assert_eq!(Arc::ptr_eq(before, after), other as u64 != page);
                }
            }
        }
        assert!(emptied > 100 && refused > 100, "{emptied}, {refused}");
        assert!(versions.iter().all(|(blocks, ids)| holds(blocks, ids)));
        assert!(holds(&blocks, &ids) && holds(&blocks.widen()?, &ids));

        // The page alone is asked: a block that lost its bits changes no answer.
        for page in blocks.root.iter_mut().flatten() {
            for block in Arc::make_mut(page).blocks.iter_mut().flatten() {
                Arc::make_mut(block).present = 0;
            }
        }
        assert!(!ids.is_empty() && ids.iter().all(|&id| blocks.contains(id)));
        Ok(())
    }

    /// A block whose offsets do not lie in its links, as no edit leaves one: a list they do not
    /// give reads as no links, and each edit is refused. So is a row that ends past what the
    /// offsets reach.
    #[test]
    fn a_broken_block_is_refused() -> TestResult {
        type Break = fn(&mut Vec<u32>);
        // What breaks the data, and the first id whose list cannot be read.
        let breaks: [(Break, Option<u64>); 4] = [
            (|data| _ = data.pop(), Some(2)),
            (|data| data.push(0), None),
            (Vec::clear, Some(1)),
            // The offsets 0, 2, 4, two to a word, become 2, 0, 4.
            (|data| data[0] = 2, Some(1)),
        ];
        for (break_block, unread) in breaks {
            let mut blocks = LinkBlocks::<u32>::new(OffsetWidth::BITS_16);
            for id in [1, 2] {
                assert_eq!(blocks.set(id, &[3, 4]), Ok(true));
            }
            let no_block = WriteError::NoRecord(1);
            let page = blocks.reach_page(0).as_mut().ok_or(no_block)?;
            let block = Arc::make_mut(page).blocks[0].as_mut().ok_or(no_block)?;
            break_block(&mut Arc::make_mut(block).data);
            let widened = blocks.widen().err();
            assert_eq!(widened, unread.map(WriteError::BrokenBlock));
            assert_eq!(blocks.set(2, &[5]), Err(WriteError::BrokenBlock(2)));
            assert_eq!(blocks.remove(2), Err(WriteError::BrokenBlock(2)));
        }
        let mut blocks = LinkBlocks::<u32>::new(OffsetWidth::BITS_16);
        let too_long = blocks.set(1, &vec![0; 1 << 16]);
        assert_eq!(too_long, Err(WriteError::BrokenBlock(1)));
        assert_eq!(blocks.links(1), None);
        Ok(())
    }
}
