//! SPIKE P6: a query path over cursors, shared by the three stores. A place (a blocked sealed
//! segment, a head, a tree-backed `TextIndex`) hands out one cursor per key; the evaluation is
//! the same whatever the place:
//!
//! - a union (term, OR, prefix) reads every key's run and merges;
//! - AND and a phrase leapfrog: the rarest child leads and the others are advanced to its
//!   document, which a blocked segment answers from its skip data and the tree by a seek;
//! - a phrase reads positions only for the documents every token holds;
//! - with [`Want::First`], evaluation stops in each place at the first `k` live matches in id
//!   order, which is exact for "the first `k` by id" since the places are merged by id.
//!
//! Scoring is the same formula in every place: the sum over the matched keys of
//! `frequency * idf / maximum frequency of the document`. There is no score bound per block, so a
//! limit by score ([`top_by_score`]) still visits every match and only keeps `k`.

use arcstr::ArcStr;

use super::{DeleteSet, spike_slots};
use super::backends::{Backend, FwdOps, PostOps, TermsOps};
use super::maintenance::{ContainerData, Head, Version};
use super::query::Query;
use super::segment::{Segment, SegmentCursor};
use crate::index::falkordb::data_structures::cow_btree::StrRange;
use crate::index::falkordb::text::{
    INLINE_POSITION, POSITIONS, TEXT_FANOUT, TextIndex, position, position_parts, posting_parts,
    spike_positions,
};

pub type Hits = Vec<(u64, f64)>;

/// P7: put per-run and per-place results in id order by merging the runs, which are each
/// ascending, instead of sorting their concatenation (P6). Off = P6's behaviour.
static MERGE_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn spike_set_merge_runs(on: bool) {
    MERGE_RUNS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn spike_merge_runs() -> bool {
    MERGE_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pricing only (the results are then wrong): bit 0 leaves the segments' norm out of the score
/// (P7), bit 1 leaves a hit's slot in place of its entity id (P8).
static PRICING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub const PRICE_NO_NORM: u8 = 1;
pub const PRICE_NO_ENTITY: u8 = 2;

pub fn spike_set_pricing(bits: u8) {
    PRICING.store(bits, std::sync::atomic::Ordering::Relaxed);
}

pub fn pricing(bit: u8) -> bool {
    PRICING.load(std::sync::atomic::Ordering::Relaxed) & bit != 0
}

/// Two ascending runs into `out`, ascending; a document both hold gets the sum of its two
/// scores. Runs whose id ranges do not overlap are copied one after the other.
fn merge_two(
    left: &[(u64, f64)],
    right: &[(u64, f64)],
    out: &mut Hits,
) {
    let (Some(left_last), Some(right_last)) = (left.last(), right.last()) else {
        out.extend_from_slice(left);
        out.extend_from_slice(right);
        return;
    };
    if left_last.0 < right[0].0 {
        out.extend_from_slice(left);
        out.extend_from_slice(right);
        return;
    }
    if right_last.0 < left[0].0 {
        out.extend_from_slice(right);
        out.extend_from_slice(left);
        return;
    }
    let (mut at_left, mut at_right) = (0, 0);
    while at_left < left.len() && at_right < right.len() {
        let (a, b) = (left[at_left], right[at_right]);
        if a.0 < b.0 {
            out.push(a);
            at_left += 1;
        } else if b.0 < a.0 {
            out.push(b);
            at_right += 1;
        } else {
            out.push((a.0, a.1 + b.1));
            at_left += 1;
            at_right += 1;
        }
    }
    out.extend_from_slice(&left[at_left..]);
    out.extend_from_slice(&right[at_right..]);
}

/// `hits[start..]` is a row of ascending runs, run `i` ending at `ends[i]` (an index into
/// `hits`). Merge them pairwise into one ascending run, summing the scores of a document several
/// runs hold.
pub fn merge_runs(
    hits: &mut Hits,
    start: usize,
    ends: &[usize],
) {
    if ends.len() < 2 {
        return;
    }
    // Many short runs (a prefix's hundreds of terms): sorting is cheaper than log(runs) passes.
    if ends.len() > 16 || (hits.len() - start) / ends.len() < 64 {
        hits[start..].sort_unstable_by_key(|hit| hit.0);
        let mut kept = start;
        for at in start..hits.len() {
            if kept > start && hits[kept - 1].0 == hits[at].0 {
                hits[kept - 1].1 += hits[at].1;
            } else {
                hits[kept] = hits[at];
                kept += 1;
            }
        }
        hits.truncate(kept);
        return;
    }
    let mut source = hits.split_off(start);
    let mut ends: Vec<usize> = ends.iter().map(|end| end - start).collect();
    let mut target: Hits = Vec::with_capacity(source.len());
    while ends.len() > 1 {
        target.clear();
        let mut merged_ends = Vec::with_capacity(ends.len() / 2 + 1);
        let mut from = 0;
        for pair in ends.chunks(2) {
            match *pair {
                [middle, end] => merge_two(&source[from..middle], &source[middle..end], &mut target),
                [end] => target.extend_from_slice(&source[from..end]),
                _ => unreachable!(),
            }
            from = pair[pair.len() - 1];
            merged_ends.push(target.len());
        }
        std::mem::swap(&mut source, &mut target);
        ends = merged_ends;
    }
    hits.append(&mut source);
}

pub trait Cursor {
    /// The current document, `u64::MAX` past the end.
    fn doc(&self) -> u64;
    /// To the first posting at or after `target`, which is after the current document.
    fn advance(
        &mut self,
        target: u64,
    ) -> u64;
    fn next(&mut self) -> u64;
    /// The current posting's frequency, over the document's maximum frequency where the place
    /// keeps that in the posting.
    fn weight(&mut self) -> f64;
    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    );
    /// Every posting from the current one on.
    fn drain(
        &mut self,
        scored: bool,
        visit: &mut dyn FnMut(u64, f64),
    ) {
        let mut doc = self.doc();
        while doc != u64::MAX {
            let weight = if scored { self.weight() } else { 0.0 };
            visit(doc, weight);
            doc = self.next();
        }
    }
}

pub trait Place {
    type C<'a>: Cursor
    where
        Self: 'a;
    fn cursor(
        &self,
        key: &str,
    ) -> Option<Self::C<'_>>;
    fn dead(
        &self,
        id: u64,
    ) -> bool;
    /// What a hit's summed weight is divided by: 1 when the cursor's weight already holds it.
    fn norm(
        &self,
        id: u64,
    ) -> f64;
    /// P7: divide each of `hits`, ascending by id, by its norm.
    fn divide_by_norms(
        &self,
        hits: &mut [(u64, f64)],
    ) {
        for hit in hits {
            hit.1 /= self.norm(hit.0);
        }
    }
    /// P7: whether no document of this place is dead (no filter is then needed).
    fn none_dead(&self) -> bool {
        false
    }
    /// The last step over a union's live hits, ascending: the norms when scored. P8: a place
    /// that addresses documents by slot also puts the entity id in place of the slot here, from
    /// the row the norm is in. Returns whether it did.
    fn close(
        &self,
        hits: &mut [(u64, f64)],
        scored: bool,
    ) -> bool {
        if scored {
            self.divide_by_norms(hits);
        }
        false
    }
}

// ---- a blocked sealed segment -------------------------------------------------------------------

pub struct SegmentPlace<'v> {
    pub segment: &'v Segment,
    pub deleted: &'v DeleteSet,
}

impl Cursor for SegmentCursor<'_> {
    fn doc(&self) -> u64 {
        SegmentCursor::doc(self)
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        SegmentCursor::advance(self, target)
    }

    fn next(&mut self) -> u64 {
        SegmentCursor::next(self)
    }

    fn weight(&mut self) -> f64 {
        f64::from(self.frequency())
    }

    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        SegmentCursor::positions(self, out);
    }
}

impl Place for SegmentPlace<'_> {
    type C<'a>
        = SegmentCursor<'a>
    where
        Self: 'a;

    fn cursor(
        &self,
        key: &str,
    ) -> Option<SegmentCursor<'_>> {
        self.segment.cursor(key)
    }

    fn dead(
        &self,
        id: u64,
    ) -> bool {
        self.deleted.contains(id)
    }

    fn norm(
        &self,
        id: u64,
    ) -> f64 {
        f64::from(self.segment.maximum_frequency(id).max(1))
    }

    fn divide_by_norms(
        &self,
        hits: &mut [(u64, f64)],
    ) {
        if pricing(PRICE_NO_NORM) {
            return;
        }
        if spike_merge_runs() {
            self.segment.divide_by_maximum_frequency(hits);
        } else {
            for hit in hits {
                hit.1 /= self.norm(hit.0);
            }
        }
    }

    fn none_dead(&self) -> bool {
        spike_merge_runs() && self.deleted.len() == 0
    }

    fn close(
        &self,
        hits: &mut [(u64, f64)],
        scored: bool,
    ) -> bool {
        if !spike_slots() {
            if scored {
                self.divide_by_norms(hits);
            }
            return false;
        }
        // One read of the document's row gives both the norm and the entity.
        let rows = self.segment.rows();
        let (norm, entity) = (scored && !pricing(PRICE_NO_NORM), !pricing(PRICE_NO_ENTITY));
        for hit in hits {
            let row = &rows[hit.0 as usize];
            if norm {
                hit.1 /= f64::from(row.maximum_frequency.max(1));
            }
            if entity {
                hit.0 = row.entity;
            }
        }
        true
    }
}

// ---- a head (active or frozen) ------------------------------------------------------------------

pub struct HeadPlace<'v, B: Backend> {
    pub head: &'v Head<B>,
    /// A document in any of these is dead in this head.
    pub dead: Vec<&'v DeleteSet>,
}

pub struct HeadCursor<'v, B: Backend> {
    head: &'v Head<B>,
    key: String,
    ids: Vec<u64>,
    at: usize,
}

impl<B: Backend> Cursor for HeadCursor<'_, B> {
    fn doc(&self) -> u64 {
        self.ids.get(self.at).copied().unwrap_or(u64::MAX)
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        self.at += self.ids[self.at..].partition_point(|&id| id < target);
        self.doc()
    }

    fn next(&mut self) -> u64 {
        if self.at < self.ids.len() {
            self.at += 1;
        }
        self.doc()
    }

    fn weight(&mut self) -> f64 {
        let document = self.head.forward.get(self.ids[self.at]).expect("head posting has a record");
        document
            .terms
            .binary_search_by(|candidate| candidate.term.as_str().cmp(self.key.as_str()))
            .map_or(0.0, |at| f64::from(document.terms[at].freq))
    }

    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let document = self.head.forward.get(self.ids[self.at]).expect("head posting has a record");
        if let Ok(found) = document
            .terms
            .binary_search_by(|candidate| candidate.term.as_str().cmp(self.key.as_str()))
        {
            out.extend_from_slice(&document.terms[found].positions);
        }
    }
}

impl<B: Backend> Place for HeadPlace<'_, B> {
    type C<'a>
        = HeadCursor<'a, B>
    where
        Self: 'a;

    fn cursor(
        &self,
        key: &str,
    ) -> Option<HeadCursor<'_, B>> {
        let mut ids = Vec::new();
        self.head.postings.ids(key, &mut ids);
        (!ids.is_empty()).then(|| HeadCursor {
            head: self.head,
            key: key.to_owned(),
            ids,
            at: 0,
        })
    }

    fn dead(
        &self,
        id: u64,
    ) -> bool {
        self.dead.iter().any(|set| set.contains(id))
    }

    fn none_dead(&self) -> bool {
        spike_merge_runs() && self.dead.iter().all(|set| set.len() == 0)
    }

    fn norm(
        &self,
        id: u64,
    ) -> f64 {
        f64::from(self.head.forward.get(id).expect("held").max_freq.max(1))
    }
}

// ---- the tree-backed index ----------------------------------------------------------------------

pub struct TreePlace<'v> {
    pub index: &'v TextIndex,
    pub dead: Vec<&'v DeleteSet>,
}

/// One key's run in the tree, as the engine's evaluator reads it: step, and seek when the target
/// is far.
struct TreeRun {
    cursor: StrRange<{ TEXT_FANOUT }>,
    key: Vec<u8>,
    /// The tuple under the cursor.
    current: Option<u64>,
}

impl TreeRun {
    fn new(
        index: &TextIndex,
        key: &str,
    ) -> Self {
        let mut run = Self {
            cursor: index.cursor_from(&ArcStr::from(key)),
            key: key.as_bytes().to_vec(),
            current: None,
        };
        run.step();
        run
    }

    fn step(&mut self) {
        self.current = self.cursor.next().filter(|_| self.cursor.current_key() == self.key);
    }

    /// Pass the tuples of documents below `id`.
    fn skip_to(
        &mut self,
        id: u64,
    ) {
        const STEPS_BEFORE_SEEK: usize = 8;
        let mut steps = 0;
        while let Some(tuple) = self.current {
            if tuple >> 16 >= id {
                return;
            }
            if steps == STEPS_BEFORE_SEEK {
                self.cursor.seek_tuple(&self.key, position(id, 0));
                steps = 0;
            } else {
                steps += 1;
            }
            self.step();
        }
    }
}

pub struct TreeCursor<'v> {
    index: &'v TextIndex,
    run: TreeRun,
    positions: Option<TreeRun>,
    /// P7, positions mode 1: this key's run holds each document's positions after its posting.
    inline: bool,
    /// Inline only: the document the cursor is on and its header tuple.
    here: u64,
    header: u64,
}

fn inline_weight(header: u64) -> f64 {
    ((header >> 8) & 0x7f) as f64 / ((header & 0xff).max(1)) as f64
}

impl TreeCursor<'_> {
    /// Inline: the run is on a document's header tuple, or past the end.
    fn arrive(&mut self) -> u64 {
        self.header = self.run.current.unwrap_or(0);
        self.here = self.run.current.map_or(u64::MAX, |tuple| tuple >> 16);
        self.here
    }
}

impl Cursor for TreeCursor<'_> {
    fn doc(&self) -> u64 {
        if self.inline {
            return self.here;
        }
        self.run.current.map_or(u64::MAX, |posting| posting >> 16)
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        self.run.skip_to(target);
        if self.inline {
            return self.arrive();
        }
        self.doc()
    }

    fn next(&mut self) -> u64 {
        if self.inline {
            // Pass what is left of this document's group: its header and its positions.
            while self.run.current.is_some_and(|tuple| tuple >> 16 == self.here) {
                self.run.step();
            }
            return self.arrive();
        }
        self.run.step();
        self.doc()
    }

    fn weight(&mut self) -> f64 {
        if self.inline {
            return inline_weight(self.header);
        }
        let (_, frequency, maximum) = posting_parts(self.run.current.expect("on a posting"));
        f64::from(frequency) / f64::from(maximum.max(1))
    }

    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if self.inline {
            if self.run.current == Some(self.header) {
                self.run.step();
            }
            while let Some(tuple) = self.run.current {
                if tuple >> 16 != self.here || tuple & INLINE_POSITION == 0 {
                    break;
                }
                out.push((tuple & 0x7fff) as u32);
                self.run.step();
            }
            return;
        }
        let doc = self.doc();
        let index = self.index;
        let key = &self.run.key;
        let run = self.positions.get_or_insert_with(|| {
            let key = std::str::from_utf8(key).expect("a key is UTF-8");
            TreeRun::new(index, &format!("{POSITIONS}{key}"))
        });
        run.skip_to(doc);
        while let Some((id, at)) = run.current.map(position_parts) {
            if id != doc {
                break;
            }
            out.push(at);
            run.step();
        }
    }

    fn drain(
        &mut self,
        scored: bool,
        visit: &mut dyn FnMut(u64, f64),
    ) {
        let Some(posting) = self.run.current.take() else {
            return;
        };
        if self.inline {
            self.here = u64::MAX;
            let mut emit = |tuple: u64| {
                if tuple & INLINE_POSITION == 0 {
                    visit(tuple >> 16, if scored { inline_weight(tuple) } else { 0.0 });
                }
            };
            emit(posting);
            self.run.cursor.drain_run(emit);
            return;
        }
        let mut emit = |posting: u64| {
            let (id, frequency, maximum) = posting_parts(posting);
            visit(id, if scored { f64::from(frequency) / f64::from(maximum.max(1)) } else { 0.0 });
        };
        emit(posting);
        // The cursor is in this key's run: the rest of it, across pages.
        self.run.cursor.drain_run(emit);
    }
}

impl Place for TreePlace<'_> {
    type C<'a>
        = TreeCursor<'a>
    where
        Self: 'a;

    fn cursor(
        &self,
        key: &str,
    ) -> Option<TreeCursor<'_>> {
        let run = TreeRun::new(self.index, key);
        run.current.is_some().then(|| {
            let mut cursor = TreeCursor {
                index: self.index,
                run,
                positions: None,
                inline: spike_positions() == 1 && key.as_bytes().first().is_some_and(|&b| b > 6),
                here: u64::MAX,
                header: 0,
            };
            cursor.arrive();
            cursor
        })
    }

    fn dead(
        &self,
        id: u64,
    ) -> bool {
        self.dead.iter().any(|set| set.contains(id))
    }

    fn norm(
        &self,
        _id: u64,
    ) -> f64 {
        1.0
    }
}

/// How many documents hold `key` in the tree, from page headers.
pub fn tree_df(
    index: &TextIndex,
    key: &str,
) -> u64 {
    let cursor = index.cursor_from(&ArcStr::from(key));
    if cursor.at_key(key.as_bytes()) { cursor.count_run() as u64 } else { 0 }
}

/// The exact terms of the tree starting with `prefix`, in order.
pub fn tree_terms_with_prefix(
    index: &TextIndex,
    prefix: &str,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cursor = index.cursor_from(&ArcStr::from(prefix));
    while cursor.next().is_some() {
        let key = cursor.current_key();
        if !key.starts_with(prefix.as_bytes()) {
            break;
        }
        // A key's run may go on in the next page, where it shows up again.
        if out.last().is_none_or(|last| last.as_bytes() != key) {
            out.push(String::from_utf8(key.to_vec()).expect("a key is UTF-8"));
        }
        cursor.skip_current_group();
    }
    out
}

// ---- the plan and its evaluation ------------------------------------------------------------------

/// Keys with their idf.
pub type Weighted = Vec<(String, f64)>;

pub enum Plan {
    /// Any of these keys (a term's expansions, the children of an OR, a prefix's terms).
    Union(Weighted),
    /// Every child, each a union; rarest first.
    And(Vec<Weighted>),
    /// These tokens adjacent and in order; `order` is rarest first.
    Phrase {
        tokens: Weighted,
        order: Vec<usize>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    All,
    /// Stop each place at its first `k` live matches in id order.
    First(usize),
}

fn idf(
    live: u64,
    df: u64,
) -> f64 {
    (1.0 + (live + 1) as f64 / df as f64).log2().floor()
}

/// The plan of `query` for a version with these statistics; `None` when nothing can match.
pub fn plan(
    query: &Query,
    live: u64,
    df: impl Fn(&str) -> u64,
    terms_with_prefix: impl Fn(&str) -> Vec<String>,
) -> Option<Plan> {
    let weigh = |keys: &[String]| -> Weighted {
        keys.iter()
            .filter_map(|key| {
                let held = df(key);
                (held > 0).then(|| (key.clone(), idf(live, held)))
            })
            .collect()
    };
    match query {
        Query::Term(keys) => Some(Plan::Union(weigh(keys))),
        // A key two children share counts once per child, as their union would.
        Query::Or(children) => Some(Plan::Union(children.iter().flat_map(|keys| weigh(keys)).collect())),
        Query::Prefix(prefix) => Some(Plan::Union(weigh(&terms_with_prefix(prefix)))),
        Query::And(children) => {
            let mut weighed: Vec<(u64, Weighted)> = children
                .iter()
                .map(|keys| (keys.iter().map(|key| df(key)).sum(), weigh(keys)))
                .collect();
            if weighed.iter().any(|(_, keys)| keys.is_empty()) {
                return None;
            }
            weighed.sort_by_key(|(size, _)| *size);
            Some(Plan::And(weighed.into_iter().map(|(_, keys)| keys).collect()))
        }
        Query::Phrase(tokens) => {
            let sizes: Vec<u64> = tokens.iter().map(|token| df(token)).collect();
            if sizes.contains(&0) {
                return None;
            }
            let mut order: Vec<usize> = (0..tokens.len()).collect();
            order.sort_by_key(|&slot| sizes[slot]);
            Some(Plan::Phrase {
                tokens: tokens.iter().zip(&sizes).map(|(token, &size)| (token.clone(), idf(live, size))).collect(),
                order,
            })
        }
    }
}

struct UnionNode<C> {
    cursors: Vec<(C, f64)>,
    doc: u64,
}

impl<C: Cursor> UnionNode<C> {
    fn new(cursors: Vec<(C, f64)>) -> Self {
        let doc = cursors.iter().map(|(cursor, _)| cursor.doc()).min().unwrap_or(u64::MAX);
        Self {
            cursors,
            doc,
        }
    }

    fn advance(
        &mut self,
        target: u64,
    ) -> u64 {
        let mut least = u64::MAX;
        for (cursor, _) in &mut self.cursors {
            let doc = if cursor.doc() < target { cursor.advance(target) } else { cursor.doc() };
            least = least.min(doc);
        }
        self.doc = least;
        least
    }

    fn score(&mut self) -> f64 {
        let doc = self.doc;
        self.cursors
            .iter_mut()
            .filter(|(cursor, _)| cursor.doc() == doc)
            .map(|(cursor, idf)| cursor.weight() * *idf)
            .sum()
    }
}

/// The live matches of `plan` in `place`, appended to `out` ascending by id.
pub fn evaluate<P: Place>(
    place: &P,
    plan: &Plan,
    scored: bool,
    want: Want,
    out: &mut Hits,
) {
    let limit = match want {
        Want::All => usize::MAX,
        Want::First(k) => k,
    };
    let start = out.len();
    match plan {
        Plan::Union(keys) => {
            let mut cursors: Vec<(P::C<'_>, f64)> =
                keys.iter().filter_map(|(key, idf)| Some((place.cursor(key)?, *idf))).collect();
            if want == Want::All {
                let runs = cursors.len();
                let merge = spike_merge_runs();
                let mut ends = Vec::with_capacity(runs);
                for (cursor, idf) in &mut cursors {
                    cursor.drain(scored, &mut |doc, weight| out.push((doc, weight * *idf)));
                    ends.push(out.len());
                }
                if merge {
                    merge_runs(out, start, &ends);
                } else if runs > 1 {
                    out[start..].sort_unstable_by_key(|hit| hit.0);
                    let mut kept = start;
                    for at in start..out.len() {
                        if kept > start && out[kept - 1].0 == out[at].0 {
                            out[kept - 1].1 += out[at].1;
                        } else {
                            out[kept] = out[at];
                            kept += 1;
                        }
                    }
                    out.truncate(kept);
                }
                if !place.none_dead() {
                    let mut kept = start;
                    for at in start..out.len() {
                        if !place.dead(out[at].0) {
                            out[kept] = out[at];
                            kept += 1;
                        }
                    }
                    out.truncate(kept);
                }
                place.close(&mut out[start..], scored);
            } else {
                let mut node = UnionNode::new(cursors);
                while node.doc != u64::MAX && out.len() - start < limit {
                    let doc = node.doc;
                    if !place.dead(doc) {
                        let score = if scored { node.score() / place.norm(doc) } else { 0.0 };
                        out.push((doc, score));
                    }
                    node.advance(doc + 1);
                }
            }
        }
        Plan::And(children) => {
            let mut nodes = Vec::with_capacity(children.len());
            for child in children {
                let cursors: Vec<(P::C<'_>, f64)> =
                    child.iter().filter_map(|(key, idf)| Some((place.cursor(key)?, *idf))).collect();
                if cursors.is_empty() {
                    return;
                }
                nodes.push(UnionNode::new(cursors));
            }
            let mut doc = nodes[0].doc;
            'candidates: while doc != u64::MAX && out.len() - start < limit {
                for other in 1..nodes.len() {
                    let reached = nodes[other].advance(doc);
                    if reached > doc {
                        doc = nodes[0].advance(reached);
                        continue 'candidates;
                    }
                }
                if !place.dead(doc) {
                    let score = if scored {
                        nodes.iter_mut().map(UnionNode::score).sum::<f64>() / place.norm(doc)
                    } else {
                        0.0
                    };
                    out.push((doc, score));
                }
                doc = nodes[0].advance(doc + 1);
            }
        }
        Plan::Phrase {
            tokens,
            order,
        } => {
            let mut cursors = Vec::with_capacity(tokens.len());
            for (token, idf) in tokens {
                let Some(cursor) = place.cursor(token) else {
                    return;
                };
                cursors.push((cursor, *idf));
            }
            let mut positions: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
            let lead = order[0];
            let mut doc = cursors[lead].0.doc();
            'candidates: while doc != u64::MAX && out.len() - start < limit {
                for &slot in &order[1..] {
                    let cursor = &mut cursors[slot].0;
                    let reached = if cursor.doc() < doc { cursor.advance(doc) } else { cursor.doc() };
                    if reached > doc {
                        doc = cursors[lead].0.advance(reached);
                        continue 'candidates;
                    }
                }
                if !place.dead(doc) {
                    for (slot, (cursor, _)) in cursors.iter_mut().enumerate() {
                        cursor.positions(&mut positions[slot]);
                    }
                    let adjacent = positions[0].iter().any(|&first| {
                        positions
                            .iter()
                            .zip(first..)
                            .skip(1)
                            .all(|(next, want)| next.binary_search(&want).is_ok())
                    });
                    if adjacent {
                        let score = if scored {
                            cursors.iter_mut().map(|(cursor, idf)| cursor.weight() * *idf).sum::<f64>()
                                / place.norm(doc)
                        } else {
                            0.0
                        };
                        out.push((doc, score));
                    }
                }
                doc = cursors[lead].0.next();
            }
        }
    }
}

/// Close a search over several places (place `i`'s hits end at `ends[i]`): by id, and cut to
/// the limit. A live document is in one place only, so no two places give the same id.
pub fn finish(
    mut hits: Hits,
    ends: &[usize],
    want: Want,
) -> Hits {
    if spike_merge_runs() {
        merge_runs(&mut hits, 0, ends);
    } else if ends.len() > 1 {
        hits.sort_unstable_by_key(|hit| hit.0);
    }
    if let Want::First(k) = want {
        hits.truncate(k);
    }
    hits
}

/// The `k` best of `hits` by score, ties by id, best first.
pub fn top_by_score(
    mut hits: Hits,
    k: usize,
) -> Hits {
    let order = |a: &(u64, f64), b: &(u64, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if hits.len() > k {
        hits.select_nth_unstable_by(k, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
    hits
}

/// [`super::query::search`] for a store of blocked segments, through the cursors.
pub fn search_segments<B: Backend>(
    version: &Version<B>,
    query: &Query,
    scored: bool,
    want: Want,
    terms_with_prefix: impl Fn(&B::Terms, &str) -> Vec<String>,
) -> Hits {
    let Some(plan) = plan(
        query,
        version.live_documents,
        |key| version.document_frequency(key),
        |prefix| {
            let mut terms = terms_with_prefix(&version.terms, prefix);
            let more = version.delta_terms_with_prefix(prefix);
            if !more.is_empty() {
                terms.extend(more);
                terms.sort_unstable();
                terms.dedup();
            }
            terms
        },
    ) else {
        return Hits::new();
    };
    if spike_slots() {
        return search_slots(version, &plan, scored, want);
    }
    let mut out = Hits::new();
    let mut ends = Vec::with_capacity(version.containers.len() + 1);
    for (slot, container) in version.containers.iter().enumerate() {
        if slot > 0 {
            ends.push(out.len());
        }
        match &container.data {
            ContainerData::Frozen(head) => evaluate(
                &HeadPlace {
                    head: &**head,
                    dead: vec![&container.deleted],
                },
                &plan,
                scored,
                want,
                &mut out,
            ),
            ContainerData::Sealed(segment) => evaluate(
                &SegmentPlace {
                    segment,
                    deleted: &container.deleted,
                },
                &plan,
                scored,
                want,
                &mut out,
            ),
        }
    }
    if !version.containers.is_empty() {
        ends.push(out.len());
    }
    evaluate(
        &HeadPlace {
            head: &version.head,
            dead: Vec::new(),
        },
        &plan,
        scored,
        want,
        &mut out,
    );
    ends.push(out.len());
    finish(out, &ends, want)
}

/// P8: the search when documents are addressed by slot. The places are read in document order
/// (the containers in the version's order, the active head last) and each gives its hits by
/// ascending slot, so the result is the places' results one after the other: nothing is merged
/// or sorted across places, and a limit stops at the place that fills it. Each hit's slot is
/// replaced by the entity id from the place's document table. The hits come out in document
/// order (the order the documents were last indexed), not by entity id.
fn search_slots<B: Backend>(
    version: &Version<B>,
    plan: &Plan,
    scored: bool,
    want: Want,
) -> Hits {
    let limit = match want {
        Want::All => usize::MAX,
        Want::First(k) => k,
    };
    let still = |out: &Hits| match want {
        Want::All => Want::All,
        Want::First(k) => Want::First(k - out.len()),
    };
    // A union read to its end closes its own hits (norm and entity from one row).
    let closed = matches!(plan, Plan::Union(_)) && want == Want::All;
    let entity = !pricing(PRICE_NO_ENTITY);
    let mut out = Hits::new();
    for container in version.containers.iter() {
        if out.len() >= limit {
            return out;
        }
        let start = out.len();
        match &container.data {
            ContainerData::Frozen(head) => {
                evaluate(
                    &HeadPlace {
                        head: &**head,
                        dead: vec![&container.deleted],
                    },
                    plan,
                    scored,
                    still(&out),
                    &mut out,
                );
                if entity {
                    for hit in &mut out[start..] {
                        hit.0 = head.rows.get(hit.0).entity;
                    }
                }
            }
            ContainerData::Sealed(segment) => {
                evaluate(
                    &SegmentPlace {
                        segment,
                        deleted: &container.deleted,
                    },
                    plan,
                    scored,
                    still(&out),
                    &mut out,
                );
                if entity && !closed {
                    let rows = segment.rows();
                    for hit in &mut out[start..] {
                        hit.0 = rows[hit.0 as usize].entity;
                    }
                }
            }
        }
    }
    if out.len() >= limit {
        return out;
    }
    let start = out.len();
    evaluate(
        &HeadPlace {
            head: &version.head,
            dead: Vec::new(),
        },
        plan,
        scored,
        still(&out),
        &mut out,
    );
    if entity {
        for hit in &mut out[start..] {
            hit.0 = version.head.rows.get(hit.0).entity;
        }
    }
    out
}

/// The same search over one tree-backed index (side A read through the cursors).
pub fn search_tree(
    index: &TextIndex,
    query: &Query,
    scored: bool,
    want: Want,
) -> Hits {
    search_tree_with(index, query, scored, want, &|key| tree_df(index, key))
}

/// [`search_tree`] with the document frequencies from `df` (P7: with positions inline a run's
/// tuple count is no longer the number of documents).
pub fn search_tree_with(
    index: &TextIndex,
    query: &Query,
    scored: bool,
    want: Want,
    df: &dyn Fn(&str) -> u64,
) -> Hits {
    let Some(plan) = plan(
        query,
        index.docs(),
        |key| df(key),
        |prefix| tree_terms_with_prefix(index, prefix),
    ) else {
        return Hits::new();
    };
    let mut out = Hits::new();
    evaluate(
        &TreePlace {
            index,
            dead: Vec::new(),
        },
        &plan,
        scored,
        want,
        &mut out,
    );
    out
}
