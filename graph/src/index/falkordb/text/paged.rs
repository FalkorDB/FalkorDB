//! A copy-on-write array of small values, indexed by a number that may be anything.
//!
//! A radix tree over the index, in pages of [`PAGE`] values. A value equal to its type's default
//! is not there, and a page without any goes, so numbers long out of use cost nothing.

use std::sync::Arc;

use super::postings::ARC_COUNTS;

/// Values a page holds.
pub const PAGE: usize = 64;
const FANOUT: usize = 32;

#[derive(Clone)]
enum Node<T> {
    Empty,
    Page(Arc<[T; PAGE]>),
    Branch(Arc<[Self; FANOUT]>),
}

/// The array; see the module docs.
#[derive(Clone)]
pub struct Paged<T> {
    root: Node<T>,
    /// Branches above the pages.
    height: u32,
}

impl<T> Default for Paged<T> {
    fn default() -> Self {
        Self {
            root: Node::Empty,
            height: 0,
        }
    }
}

/// The pages a node `height` branches up spans.
const fn span(height: u32) -> u64 {
    (FANOUT as u64).saturating_pow(height)
}

impl<T> Node<T> {
    const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

impl<T: Copy + Default + PartialEq> Paged<T> {
    /// The page holding value `i`, at `i % PAGE`; `None` if it holds none.
    #[must_use]
    pub fn page(
        &self,
        i: u64,
    ) -> Option<&[T; PAGE]> {
        let mut at = i / PAGE as u64;
        if at >= span(self.height) {
            return None;
        }
        let mut node = &self.root;
        let mut height = self.height;
        loop {
            match node {
                Node::Empty => return None,
                Node::Page(page) => return Some(page),
                Node::Branch(children) => {
                    height -= 1;
                    node = &children[(at / span(height)) as usize];
                    at %= span(height);
                }
            }
        }
    }

    #[must_use]
    pub fn get(
        &self,
        i: u64,
    ) -> T {
        self.page(i)
            .map_or_else(T::default, |page| page[i as usize % PAGE])
    }

    /// Set value `i` and return the one before.
    pub fn set(
        &mut self,
        i: u64,
        value: T,
    ) -> T {
        let before = self.get(i);
        if before == value {
            return before;
        }
        while i / PAGE as u64 >= span(self.height) {
            if !self.root.is_empty() {
                let mut children = [const { Node::Empty }; FANOUT];
                children[0] = std::mem::replace(&mut self.root, Node::Empty);
                self.root = Node::Branch(Arc::new(children));
            }
            self.height += 1;
        }
        self.root.set(i, i / PAGE as u64, self.height, value);
        before
    }

    /// Call `visit` with each value there is and its index, in order.
    pub fn for_each(
        &self,
        mut visit: impl FnMut(u64, T),
    ) {
        self.root.for_each(0, self.height, &mut visit);
    }

    /// Heap bytes of the array, shared or not.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.root.heap_bytes()
    }
}

impl<T: Copy + Default + PartialEq> Node<T> {
    /// Set value `i`, on page `at` of those this node spans.
    fn set(
        &mut self,
        i: u64,
        at: u64,
        height: u32,
        value: T,
    ) {
        if self.is_empty() {
            *self = if height == 0 {
                Self::Page(Arc::new([T::default(); PAGE]))
            } else {
                Self::Branch(Arc::new([const { Self::Empty }; FANOUT]))
            };
        }
        let gone = value == T::default();
        let empty = match self {
            Self::Empty => unreachable!("filled above"),
            Self::Page(page) => {
                let page = Arc::make_mut(page);
                page[i as usize % PAGE] = value;
                gone && page.iter().all(|v| *v == T::default())
            }
            Self::Branch(children) => {
                let children = Arc::make_mut(children);
                let below = span(height - 1);
                let child = &mut children[(at / below) as usize];
                child.set(i, at % below, height - 1, value);
                gone && child.is_empty() && children.iter().all(Self::is_empty)
            }
        };
        if empty {
            *self = Self::Empty;
        }
    }

    fn for_each(
        &self,
        first_page: u64,
        height: u32,
        visit: &mut impl FnMut(u64, T),
    ) {
        match self {
            Self::Empty => {}
            Self::Page(page) => {
                for (i, &value) in page.iter().enumerate() {
                    if value != T::default() {
                        visit(first_page * PAGE as u64 + i as u64, value);
                    }
                }
            }
            Self::Branch(children) => {
                for (i, child) in children.iter().enumerate() {
                    child.for_each(first_page + i as u64 * span(height - 1), height - 1, visit);
                }
            }
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Page(_) => ARC_COUNTS + size_of::<[T; PAGE]>(),
            Self::Branch(children) => {
                ARC_COUNTS
                    + size_of::<[Self; FANOUT]>()
                    + children.iter().map(Self::heap_bytes).sum::<usize>()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn matches_a_model() {
        for range in [100, 10_000, 3_000_000, 1 << 45, u64::MAX] {
            let mut array = Paged::<u32>::default();
            let mut model = BTreeMap::new();
            let mut held = Vec::new();
            let mut x = 0x9E37_79B9_7F4A_7C15_u64;
            for round in 0..5_000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let (i, value) = (x.rotate_left(20) % range, (x % 5) as u32);
                let had = if value == 0 {
                    model.remove(&i)
                } else {
                    model.insert(i, value)
                };
                assert_eq!(array.set(i, value), had.unwrap_or(0));
                assert_eq!(array.get(i), value);
                if round % 1_000 == 0 {
                    held.push((array.clone(), model.clone()));
                }
            }
            for &i in model.keys() {
                array.set(i, 0);
            }
            assert!(array.root.is_empty(), "nothing left of an empty array");
            for (array, model) in &held {
                let mut all = Vec::new();
                array.for_each(|i, value| all.push((i, value)));
                assert_eq!(all, model.iter().map(|(&i, &v)| (i, v)).collect::<Vec<_>>());
            }
        }
    }
}
