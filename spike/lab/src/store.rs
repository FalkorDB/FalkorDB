//! Neighbour-list storage: fixed records of R u32 (EMPTY-padded), ids only.
use std::sync::Arc;

pub const EMPTY: u32 = u32::MAX;
pub const PAGE_BYTES: usize = 4080;
const PAGE_U32: usize = PAGE_BYTES / 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct StoreCounters {
    /// Pages copied because a snapshot still shared them (copy-on-write).
    pub pages_cloned: u64,
    pub bytes_cloned: u64,
    /// Every record write.
    pub record_writes: u64,
}

pub trait NeighborStore {
    fn r(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Append an empty record; returns its id.
    fn push_node(&mut self) -> u32;
    /// Live prefix of the record (up to the first EMPTY).
    fn get(&self, i: u32) -> &[u32];
    fn set(&mut self, i: u32, list: &[u32]);
    fn counters(&self) -> StoreCounters;
    /// Page index of every record written since the last call (with repeats).
    /// Both stores use the same virtual page math so counts are comparable.
    fn take_touched(&mut self) -> Vec<u32>;
}

fn live(s: &[u32]) -> &[u32] {
    let n = s.iter().position(|&x| x == EMPTY).unwrap_or(s.len());
    &s[..n]
}

fn fill(dst: &mut [u32], list: &[u32]) {
    dst[..list.len()].copy_from_slice(list);
    dst[list.len()..].fill(EMPTY);
}

pub fn records_per_page(r: usize) -> usize {
    assert!(r > 0 && r <= PAGE_U32);
    PAGE_U32 / r
}

/// Plain flat `Vec<u32>`.
#[derive(Clone)]
pub struct PlainStore {
    r: usize,
    data: Vec<u32>,
    touched: Vec<u32>,
    writes: u64,
}

impl PlainStore {
    pub fn new(r: usize) -> Self {
        Self { r, data: vec![], touched: vec![], writes: 0 }
    }
}

impl NeighborStore for PlainStore {
    fn r(&self) -> usize {
        self.r
    }
    fn len(&self) -> usize {
        self.data.len() / self.r
    }
    fn push_node(&mut self) -> u32 {
        let id = self.len() as u32;
        self.data.resize(self.data.len() + self.r, EMPTY);
        id
    }
    fn get(&self, i: u32) -> &[u32] {
        let o = i as usize * self.r;
        live(&self.data[o..o + self.r])
    }
    fn set(&mut self, i: u32, list: &[u32]) {
        let o = i as usize * self.r;
        fill(&mut self.data[o..o + self.r], list);
        self.writes += 1;
        self.touched.push((i as usize / records_per_page(self.r)) as u32);
    }
    fn counters(&self) -> StoreCounters {
        StoreCounters { record_writes: self.writes, ..Default::default() }
    }
    fn take_touched(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.touched)
    }
}

#[derive(Clone)]
struct Page([u32; PAGE_U32]);

/// 4080-byte pages, `floor(1020/R)` records each (31 for R=32), copy-on-write.
/// `Clone` copies the page table only (Arc bumps): that is a reader snapshot.
#[derive(Clone)]
pub struct PagedStore {
    r: usize,
    rpp: usize,
    n: usize,
    pages: Vec<Arc<Page>>,
    touched: Vec<u32>,
    c: StoreCounters,
}

impl PagedStore {
    pub fn new(r: usize) -> Self {
        Self { r, rpp: records_per_page(r), n: 0, pages: vec![], touched: vec![], c: Default::default() }
    }
    pub fn from_store<S: NeighborStore>(s: &S) -> Self {
        let mut p = Self::new(s.r());
        for i in 0..s.len() as u32 {
            p.push_node();
            p.set(i, s.get(i));
        }
        p.touched.clear();
        p.c = Default::default();
        p
    }
    /// Cheap reader snapshot: clones the page table, shares every page.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }
    pub fn reset_counters(&mut self) {
        self.c = Default::default();
    }
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
}

impl NeighborStore for PagedStore {
    fn r(&self) -> usize {
        self.r
    }
    fn len(&self) -> usize {
        self.n
    }
    fn push_node(&mut self) -> u32 {
        if self.n % self.rpp == 0 {
            self.pages.push(Arc::new(Page([EMPTY; PAGE_U32])));
        }
        self.n += 1;
        (self.n - 1) as u32
    }
    fn get(&self, i: u32) -> &[u32] {
        let i = i as usize;
        let o = (i % self.rpp) * self.r;
        live(&self.pages[i / self.rpp].0[o..o + self.r])
    }
    fn set(&mut self, i: u32, list: &[u32]) {
        let i = i as usize;
        let slot = &mut self.pages[i / self.rpp];
        if Arc::strong_count(slot) > 1 {
            self.c.pages_cloned += 1;
            self.c.bytes_cloned += PAGE_BYTES as u64;
        }
        let page = Arc::make_mut(slot);
        let o = (i % self.rpp) * self.r;
        fill(&mut page.0[o..o + self.r], list);
        self.c.record_writes += 1;
        self.touched.push((i / self.rpp) as u32);
    }
    fn counters(&self) -> StoreCounters {
        self.c
    }
    fn take_touched(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.touched)
    }
}
