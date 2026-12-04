//! Vector storage, kept apart from the graph (neighbour lists hold ids only).

pub trait VectorSource {
    fn get(&self, slot: u32) -> &[f32];
    fn len(&self) -> usize;
    fn dim(&self) -> usize;
    /// Distances from `q` to every id in `ids`, appended to `out`; `false` if this source has no batch path.
    fn dist_batch(&self, _q: &[f32], _ids: &[u32], _out: &mut Vec<f32>) -> bool {
        false
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One contiguous `Vec<f32>`, slot i at `[i*d, (i+1)*d)`.
#[derive(Clone, Default)]
pub struct ContigVectors {
    d: usize,
    data: Vec<f32>,
}

impl ContigVectors {
    pub fn new(d: usize) -> Self {
        Self { d, data: vec![] }
    }
    pub fn from_flat(d: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len() % d, 0);
        Self { d, data }
    }
    pub fn push(&mut self, v: &[f32]) -> u32 {
        assert_eq!(v.len(), self.d);
        self.data.extend_from_slice(v);
        (self.data.len() / self.d - 1) as u32
    }
    pub fn flat(&self) -> &[f32] {
        &self.data
    }
}

impl VectorSource for ContigVectors {
    #[inline]
    fn get(&self, slot: u32) -> &[f32] {
        let s = slot as usize * self.d;
        &self.data[s..s + self.d]
    }
    fn len(&self) -> usize {
        self.data.len() / self.d
    }
    fn dim(&self) -> usize {
        self.d
    }
}
