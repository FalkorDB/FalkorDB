//! SPIKE P20: per-field postings, statistics and positions, as Lucene keeps them, on both
//! designs, and what the combined (RediSearch) view costs on top.
//!
//! A document has up to [`MOST_FIELDS`] text attributes. With fields on, every key a document
//! gives carries its field: `@1word` for the token `word` of field 1, `\x02@1stem` for its stem.
//! The stores do not know about fields: a fielded key is one more term, with its own postings,
//! document frequency and positions. Positions count across the whole document (field 2 goes
//! on where field 1 ended), so a phrase within one field and a phrase across fields both read
//! the same postings. The fields' lengths are kept beside the store, by entity, as Lucene keeps
//! its norms ([`FieldLengths`]).
//!
//! A query names its keys bare; the [`Scope`] it runs in decides which postings answer:
//! - [`Scope::Plain`]: the bare keys as they are (today's index, or the bare keys a store with
//!   both kinds keeps);
//! - [`Scope::Field`]: one field's keys, scored with that field's length, average and document
//!   count;
//! - [`Scope::Combined`]: the document as one text, from the fielded keys only: a bare key's
//!   cursor merges its fields' cursors (frequencies summed, positions merged), and its document
//!   frequency is counted at query time (a union of the fields' postings: it is not their sum).

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};

use super::reader::{Cursor, Place};

/// Fields a document may have.
pub const MOST_FIELDS: usize = 4;

/// The mark that starts a fielded key: a separator, so no token holds it.
const FIELD_MARK: char = '@';

/// The stem namespace (as `text::STEM`).
const STEM: char = '\u{2}';

/// Key `key` (a token, or a `\x02` stem) of field `field` (from 1).
#[must_use]
pub fn field_key(
    field: u8,
    key: &str,
) -> String {
    let mut out = String::with_capacity(key.len() + 3);
    let digit = char::from(b'0' + field);
    match key.strip_prefix(STEM) {
        Some(stem) => {
            out.push(STEM);
            out.push(FIELD_MARK);
            out.push(digit);
            out.push_str(stem);
        }
        None => {
            out.push(FIELD_MARK);
            out.push(digit);
            out.push_str(key);
        }
    }
    out
}

/// The terms of field `field` that start with `prefix`, given the store's prefix lookup: the
/// lookup is asked for the fielded prefix, and the field's mark comes off the answers.
pub fn field_terms_with_prefix(
    field: u8,
    prefix: &str,
    lookup: &mut dyn FnMut(&str) -> Vec<String>,
) -> Vec<String> {
    let fielded = field_key(field, prefix);
    lookup(&fielded)
        .into_iter()
        .map(|term| term[2..].to_owned())
        .collect()
}

/// A corpus line (`title . abstract`) as 2 to 4 attributes, chosen by a hash of the line: the
/// title and the abstract; or the title, the abstract's first sentence and the rest; or the
/// rest cut again in two at a space near its middle. Each cut is at a separator that no
/// backslash escapes, so the attributes' tokens one after the other are the line's tokens. An
/// attribute may be empty.
#[must_use]
pub fn fields_of(line: &str) -> Vec<&str> {
    let (title, body) = match unescaped(line, " . ", 0) {
        Some(at) => (&line[..at], &line[at + 3..]),
        None => (line, ""),
    };
    let count = 2 + (fnv(line.as_bytes()) % 3) as usize;
    if count == 2 {
        return vec![title, body];
    }
    // The space after the full stop: `at` is the stop's.
    let (first, rest) = match unescaped(body, ". ", 0) {
        Some(at) => (&body[..=at], &body[at + 2..]),
        None => (body, ""),
    };
    if count == 3 {
        return vec![title, first, rest];
    }
    let mut middle = rest.len() / 2;
    while !rest.is_char_boundary(middle) {
        middle -= 1;
    }
    match unescaped(rest, " ", middle) {
        Some(at) => vec![title, first, &rest[..at], &rest[at + 1..]],
        None => vec![title, first, rest, ""],
    }
}

/// The first `pattern` in `text` at or after byte `from` whose first character no backslash
/// escapes (a `\` before a separator makes it part of a token).
fn unescaped(
    text: &str,
    pattern: &str,
    from: usize,
) -> Option<usize> {
    let mut at = from;
    while let Some(found) = text[at..].find(pattern) {
        let start = at + found;
        if !text[..start].ends_with('\\') {
            return Some(start);
        }
        at = start + 1;
    }
    None
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// The fields' lengths by entity (0: the entity has no such field), with each field's total
/// and how many documents have it. One clone is O(1); a set copies one leaf per field.
#[derive(Clone, Default)]
pub struct FieldLengths {
    pub by_entity: [imbl::Vector<u16>; MOST_FIELDS],
    pub total: [u64; MOST_FIELDS],
    pub documents: [u64; MOST_FIELDS],
}

impl FieldLengths {
    /// Give `entity` its new fields' lengths (`None`: it has no document any more).
    pub fn set(
        &mut self,
        entity: u64,
        new: Option<[u16; MOST_FIELDS]>,
    ) {
        let at = entity as usize;
        let new = new.unwrap_or_default();
        for field in 0..MOST_FIELDS {
            let lengths = &mut self.by_entity[field];
            if lengths.len() <= at {
                if new[field] == 0 {
                    continue;
                }
                while lengths.len() <= at {
                    lengths.push_back(0);
                }
            }
            let old = lengths.set(at, new[field]);
            self.total[field] = self.total[field] - u64::from(old) + u64::from(new[field]);
            self.documents[field] =
                self.documents[field] - u64::from(old > 0) + u64::from(new[field] > 0);
        }
    }

    /// Leaves of 64 lengths (128 B and a 16 B header) and the branches above them: an
    /// estimate from the vectors' lengths, as [`super::Lengths::heap_bytes`].
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.by_entity
            .iter()
            .map(|lengths| {
                let leaves = lengths.len().div_ceil(64);
                leaves * (128 + 16) + leaves.div_ceil(64) * (64 * 8 + 16) * 2
            })
            .sum()
    }
}

/// Which postings answer a query (see the module's comment).
#[derive(Clone, Copy)]
pub enum Scope<'s> {
    Plain,
    Field(u8, &'s FieldLengths),
    Combined,
    /// The combined view, with each bare key's document frequency (and the prefix lookup)
    /// from a stored table instead of counted at query time. The harness reads that table from
    /// a store with bare keys too (C2): the cursors still merge the fields'.
    CombinedStoredDf,
}

/// How the harness runs a query: a [`Scope`], or every field on its own and their scores summed
/// (Lucene's query over all fields).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scoping {
    Plain,
    Field(u8),
    Combined,
    AllFields,
    CombinedStoredDf,
}

static SCOPING: AtomicU8 = AtomicU8::new(0);

/// The scoping the sides' searches use, for the timed phases (the checks name theirs).
pub fn spike_set_scoping(scoping: Scoping) {
    let code = match scoping {
        Scoping::Plain => 0,
        Scoping::Field(field) => field,
        Scoping::Combined => 10,
        Scoping::AllFields => 11,
        Scoping::CombinedStoredDf => 12,
    };
    SCOPING.store(code, Ordering::Relaxed);
}

pub fn spike_scoping() -> Scoping {
    match SCOPING.load(Ordering::Relaxed) {
        0 => Scoping::Plain,
        10 => Scoping::Combined,
        11 => Scoping::AllFields,
        12 => Scoping::CombinedStoredDf,
        field => Scoping::Field(field),
    }
}

impl Scoping {
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::Plain => "plain".to_owned(),
            Self::Field(field) => format!("field{field}"),
            Self::Combined => "combined".to_owned(),
            Self::AllFields => "all-fields".to_owned(),
            Self::CombinedStoredDf => "combined-stored-df".to_owned(),
        }
    }
}

/// Every field's hits of one query (each from [`Scope::Field`]) as one result: by entity, the
/// scores of one entity summed. With a limit, the first `k` entities of the union.
#[must_use]
pub fn all_fields(
    mut run: impl FnMut(u8) -> Vec<(u64, f64)>,
    limit: Option<usize>,
) -> Vec<(u64, f64)> {
    let mut hits = Vec::new();
    for field in 1..=MOST_FIELDS as u8 {
        hits.extend(run(field));
    }
    hits.sort_unstable_by_key(|hit| hit.0);
    let mut kept = 0;
    for at in 0..hits.len() {
        if kept > 0 && hits[kept - 1].0 == hits[at].0 {
            hits[kept - 1].1 += hits[at].1;
        } else {
            hits[kept] = hits[at];
            kept += 1;
        }
    }
    hits.truncate(limit.map_or(kept, |limit| kept.min(limit)));
    hits
}

// ---- a place seen through a scope -----------------------------------------------------------------

/// `place` with its keys and lengths as `scope` says.
pub struct Scoped<'p, 's, P: Place> {
    pub place: &'p P,
    pub scope: Scope<'s>,
    focus: Option<RefCell<imbl::vector::Focus<'s, u16, imbl::shared_ptr::DefaultSharedPtr>>>,
}

impl<'p, 's, P: Place> Scoped<'p, 's, P> {
    pub fn new(
        place: &'p P,
        scope: Scope<'s>,
    ) -> Self {
        let focus = match scope {
            Scope::Field(field, lengths) => {
                Some(RefCell::new(lengths.by_entity[field as usize - 1].focus()))
            }
            _ => None,
        };
        Self {
            place,
            scope,
            focus,
        }
    }

    /// The live documents of this place that hold any field's `key`.
    pub fn count_live(
        &self,
        key: &str,
    ) -> u64 {
        let Some(mut cursor) = self.cursor(key) else {
            return 0;
        };
        let mut count = 0;
        let mut doc = cursor.doc();
        while doc != u64::MAX {
            count += u64::from(!self.place.dead(doc));
            doc = cursor.next();
        }
        count
    }
}

pub enum ScopedCursor<C> {
    One(C),
    Merged(Merged<C>),
}

impl<C: Cursor> Cursor for ScopedCursor<C> {
    fn doc(&self) -> u64 {
        match self {
            Self::One(cursor) => cursor.doc(),
            Self::Merged(cursor) => cursor.doc,
        }
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        match self {
            Self::One(cursor) => cursor.advance(target),
            Self::Merged(cursor) => cursor.advance(target),
        }
    }

    fn next(&mut self) -> u64 {
        match self {
            Self::One(cursor) => cursor.next(),
            Self::Merged(cursor) => cursor.next(),
        }
    }

    fn weight(&mut self) -> f64 {
        match self {
            Self::One(cursor) => cursor.weight(),
            Self::Merged(cursor) => {
                let doc = cursor.doc;
                cursor
                    .cursors
                    .iter_mut()
                    .filter(|inner| inner.doc() == doc)
                    .map(|inner| inner.weight())
                    .sum()
            }
        }
    }

    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        match self {
            Self::One(cursor) => cursor.positions(out),
            Self::Merged(cursor) => {
                out.clear();
                let doc = cursor.doc;
                for inner in cursor.cursors.iter_mut().filter(|inner| inner.doc() == doc) {
                    inner.positions(&mut cursor.scratch);
                    out.extend_from_slice(&cursor.scratch);
                }
                out.sort_unstable();
            }
        }
    }

    fn length_here(&self) -> Option<u32> {
        match self {
            Self::One(cursor) => cursor.length_here(),
            Self::Merged(_) => None,
        }
    }
}

/// The fields' cursors of one bare key, as one cursor over the documents any of them holds.
pub struct Merged<C> {
    cursors: Vec<C>,
    doc: u64,
    scratch: Vec<u32>,
}

impl<C: Cursor> Merged<C> {
    fn new(cursors: Vec<C>) -> Self {
        let doc = cursors.iter().map(Cursor::doc).min().unwrap_or(u64::MAX);
        Self {
            cursors,
            doc,
            scratch: Vec::new(),
        }
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        let mut doc = u64::MAX;
        for cursor in &mut self.cursors {
            let at = if cursor.doc() < target {
                cursor.advance(target)
            } else {
                cursor.doc()
            };
            doc = doc.min(at);
        }
        self.doc = doc;
        doc
    }

    fn next(&mut self) -> u64 {
        let current = self.doc;
        let mut doc = u64::MAX;
        for cursor in &mut self.cursors {
            let at = if cursor.doc() == current {
                cursor.next()
            } else {
                cursor.doc()
            };
            doc = doc.min(at);
        }
        self.doc = doc;
        doc
    }
}

impl<P: Place> Place for Scoped<'_, '_, P> {
    type C<'a>
        = ScopedCursor<P::C<'a>>
    where
        Self: 'a;

    fn cursor(
        &self,
        key: &str,
    ) -> Option<Self::C<'_>> {
        match self.scope {
            Scope::Plain => self.place.cursor(key).map(ScopedCursor::One),
            Scope::Field(field, _) => self
                .place
                .cursor(&field_key(field, key))
                .map(ScopedCursor::One),
            Scope::Combined | Scope::CombinedStoredDf => {
                let cursors: Vec<P::C<'_>> = (1..=MOST_FIELDS as u8)
                    .filter_map(|field| self.place.cursor(&field_key(field, key)))
                    .collect();
                match cursors.len() {
                    0 => None,
                    1 => cursors.into_iter().next().map(ScopedCursor::One),
                    _ => Some(ScopedCursor::Merged(Merged::new(cursors))),
                }
            }
        }
    }

    fn dead(
        &self,
        id: u64,
    ) -> bool {
        self.place.dead(id)
    }

    fn norm(
        &self,
        id: u64,
    ) -> f64 {
        self.place.norm(id)
    }

    fn divide_by_norms(
        &self,
        hits: &mut [(u64, f64)],
    ) {
        self.place.divide_by_norms(hits);
    }

    fn none_dead(&self) -> bool {
        self.place.none_dead()
    }

    fn length(
        &self,
        id: u64,
    ) -> u32 {
        match &self.focus {
            Some(focus) => {
                let entity = self.place.entity(id);
                focus
                    .borrow_mut()
                    .get(entity as usize)
                    .copied()
                    .map_or(0, u32::from)
            }
            None => self.place.length(id),
        }
    }

    fn entity(
        &self,
        id: u64,
    ) -> u64 {
        self.place.entity(id)
    }

    fn close(
        &self,
        hits: &mut [(u64, f64)],
        scored: bool,
    ) -> bool {
        self.place.close(hits, scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_keys() {
        assert_eq!(field_key(1, "word"), "@1word");
        assert_eq!(field_key(3, "\u{2}stem"), "\u{2}@3stem");
    }

    #[test]
    fn a_line_cut_into_fields_keeps_its_text() {
        let line = "Acid . An acid is a chemical substance. Aqueous solutions of acids have a pH of less than 7. More words follow here.";
        let fields = fields_of(line);
        assert!((2..=4).contains(&fields.len()));
        assert_eq!(fields[0], "Acid");
        let joined: String = fields.join(" ");
        let words = |text: &str| {
            text.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        assert_eq!(words(&joined), words(line));
    }

    #[test]
    fn a_cut_never_follows_a_backslash() {
        let line = "Paul . A \\ center. Then 10\\ more words here and 5\\ there";
        for field in fields_of(line) {
            assert!(!field.ends_with('\\'), "{field:?}");
        }
        assert_eq!(unescaped("a\\ b c", " ", 0), Some(4));
        assert_eq!(unescaped("a\\. b. c", ". ", 0), Some(5));
    }

    #[test]
    fn field_lengths_count_documents_and_totals() {
        let mut lengths = FieldLengths::default();
        lengths.set(5, Some([3, 7, 0, 0]));
        lengths.set(9, Some([2, 0, 4, 0]));
        assert_eq!(lengths.documents, [2, 1, 1, 0]);
        assert_eq!(lengths.total, [5, 7, 4, 0]);
        lengths.set(5, Some([1, 0, 0, 0]));
        lengths.set(9, None);
        assert_eq!(lengths.documents, [1, 0, 0, 0]);
        assert_eq!(lengths.total, [1, 0, 0, 0]);
    }
}
