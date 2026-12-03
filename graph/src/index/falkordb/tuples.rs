//! The `(key, doc)` tuples a column's writes carry, kept apart by the kind of tree each goes back
//! into ([`EncodedTuples`]).

use arcstr::ArcStr;
use std::ops::{Index, IndexMut};

use super::encode::{ColumnKey, KeyKind};

/// Encoded `(key, doc)` tuples for one column, kept apart by [`KeyKind`]: what everything that
/// moves a column's tuples in encoded form carries (a unit of work's collapsed adds and removes,
/// an indexer batch).
///
/// Indexed by the kind (`tuples[KeyKind::Array]`), so a tuple always goes back into the tree it
/// came from. A flat list would lose which tree each tuple belongs in, and a kind stored on every
/// tuple would cost 8 more bytes per tuple for what the position already says.
///
/// The tag kinds' tuples are carried by their **string** ([`tags`](Self::tags)), the key a tag tree
/// stores. Their `u64` shares stay empty.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct EncodedTuples {
    by_kind: [Vec<(u64, u64)>; KeyKind::ALL.len()],
    /// `(string, doc)` tuples of [`KeyKind::Tag`], [`KeyKind::TagArray`] and [`KeyKind::Text`], in
    /// that order.
    tags: [Vec<(ArcStr, u64)>; 3],
}

impl Index<KeyKind> for EncodedTuples {
    type Output = Vec<(u64, u64)>;

    fn index(
        &self,
        kind: KeyKind,
    ) -> &Self::Output {
        &self.by_kind[kind as usize]
    }
}

impl IndexMut<KeyKind> for EncodedTuples {
    fn index_mut(
        &mut self,
        kind: KeyKind,
    ) -> &mut Self::Output {
        &mut self.by_kind[kind as usize]
    }
}

impl EncodedTuples {
    /// Tuples of scalar values only: the shape a column holding no list values produces.
    #[must_use]
    pub fn scalars(scalar: Vec<(u64, u64)>) -> Self {
        let mut tuples = Self::default();
        tuples[KeyKind::Scalar] = scalar;
        tuples
    }

    /// The `(string, doc)` tuples of tag kind `kind`.
    #[must_use]
    pub fn tags(
        &self,
        kind: KeyKind,
    ) -> &Vec<(ArcStr, u64)> {
        &self.tags[Self::tag_slot(kind)]
    }

    /// Add the tuple `(key, doc)` to the tuples of `kind`.
    pub fn push(
        &mut self,
        kind: KeyKind,
        key: ColumnKey,
        doc: u64,
    ) {
        match (kind, key) {
            (KeyKind::Scalar | KeyKind::Array | KeyKind::Geo, ColumnKey::Encoded(key)) => {
                self[kind].push((key, doc));
            }
            (KeyKind::Tag | KeyKind::TagArray | KeyKind::Text, ColumnKey::Tag(s)) => {
                self.tags[Self::tag_slot(kind)].push((s, doc));
            }
            _ => unreachable!("a key of the kind's own type"),
        }
    }

    fn tag_slot(kind: KeyKind) -> usize {
        match kind {
            KeyKind::Tag => 0,
            KeyKind::TagArray => 1,
            KeyKind::Text => 2,
            _ => unreachable!("only the tag kinds are carried by string"),
        }
    }

    /// Whether there are no tuples of any kind.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_kind.iter().all(Vec::is_empty) && self.tags.iter().all(Vec::is_empty)
    }

    /// How many tuples there are, of every kind.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_kind.iter().map(Vec::len).sum::<usize>()
            + self.tags.iter().map(Vec::len).sum::<usize>()
    }

    /// Empty the tuples, keeping their capacity for reuse.
    pub fn clear(&mut self) {
        self.by_kind.iter_mut().for_each(Vec::clear);
        self.tags.iter_mut().for_each(Vec::clear);
    }

    /// Keep only the tuples of the docs `keep` accepts, of every kind.
    pub fn retain_docs(
        &mut self,
        mut keep: impl FnMut(u64) -> bool,
    ) {
        for tuples in &mut self.by_kind {
            tuples.retain(|&(_, doc)| keep(doc));
        }
        for tuples in &mut self.tags {
            tuples.retain(|&(_, doc)| keep(doc));
        }
    }

    /// Sort each kind's `u64` tuples ascending and drop duplicates: the **sorted and unique** shape
    /// a tree's bulk build requires. The tag tuples are left alone: the tag kind sorts them as its
    /// keys.
    pub fn sort_dedup(&mut self) {
        for tuples in &mut self.by_kind {
            tuples.sort_unstable();
            tuples.dedup();
        }
    }
}
