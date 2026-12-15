//! The docs of a fulltext column: which text each entity has now, under which number.
//!
//! Each write of an entity's text is a new doc, numbered above the last, and the entity's doc before
//! it dies. A number is never used again, not even by another version of the column, so a posting
//! whose doc is dead is told from a live one for good, and can be cleaned away whenever it suits
//! ([`super::postings`]).

use super::paged::{PAGE, Paged};

/// One live doc; all zeros where there is none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Doc {
    /// The entity whose text it is.
    pub entity: u64,
    /// Its length, BM25's: at least 1.
    pub len: u32,
    /// A hash of the text, to tell whether the entity has it still.
    pub text: u32,
}

/// The docs of one column; see the module docs.
#[derive(Clone, Default)]
pub struct Docs {
    /// Live docs by number.
    by_number: Paged<Doc>,
    /// Each entity's doc number; 0 for none, which is no doc's.
    of_entity: Paged<u64>,
    /// The highest number used in this version or one before it.
    last: u64,
    live: u64,
    total_len: u64,
}

impl Docs {
    /// How many docs are alive.
    #[must_use]
    pub const fn live(&self) -> u64 {
        self.live
    }

    /// The live docs' lengths, summed.
    #[must_use]
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    /// The number of the last doc there was.
    #[must_use]
    pub const fn last(&self) -> u64 {
        self.last
    }

    /// The doc numbered `id`, all zeros if it is dead.
    #[must_use]
    pub fn get(
        &self,
        id: u64,
    ) -> Doc {
        self.by_number.get(id)
    }

    /// The docs numbered as `id` is but for the last bits: `id`'s is at `id % PAGE`.
    #[must_use]
    pub fn page(
        &self,
        id: u64,
    ) -> Option<&[Doc; PAGE]> {
        self.by_number.page(id)
    }

    /// The number of the live doc of `entity`.
    #[must_use]
    pub fn number_of(
        &self,
        entity: u64,
    ) -> Option<u64> {
        Some(self.of_entity.get(entity)).filter(|&id| id != 0)
    }

    /// The live doc of `entity`, and its number.
    #[must_use]
    pub fn of(
        &self,
        entity: u64,
    ) -> Option<(u64, Doc)> {
        self.number_of(entity).map(|id| (id, self.get(id)))
    }

    /// Make `doc`, numbered `id`, the one of its entity, which must have none.
    pub fn add(
        &mut self,
        id: u64,
        doc: Doc,
    ) {
        debug_assert!(doc.len > 0 && id > self.last);
        self.last = id;
        self.by_number.set(self.last, doc);
        let before = self.of_entity.set(doc.entity, self.last);
        debug_assert_eq!(before, 0, "the entity's doc before was removed");
        self.live += 1;
        self.total_len += u64::from(doc.len);
    }

    /// Let `entity`'s doc die, and return it.
    pub fn remove(
        &mut self,
        entity: u64,
    ) -> Option<Doc> {
        let id = self.of_entity.set(entity, 0);
        if id == 0 {
            return None;
        }
        let doc = self.by_number.set(id, Doc::default());
        self.live -= 1;
        self.total_len -= u64::from(doc.len);
        Some(doc)
    }

    /// Call `visit` with each live doc and its number, oldest first.
    pub fn for_each(
        &self,
        visit: impl FnMut(u64, Doc),
    ) {
        self.by_number.for_each(visit);
    }

    /// Heap bytes of the tables, shared or not.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.by_number.heap_bytes() + self.of_entity.heap_bytes()
    }
}
