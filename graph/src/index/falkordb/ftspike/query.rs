//! Spike P2: the query path over one index version (head plus segments with delete sets).
//!
//! A query is a Rust value ([`Query`]); there is no text grammar here. It is planned once
//! against the version (terms resolved in the term table, prefixes expanded, exact `df` and
//! `idf` read), then run place by place: each segment and the head get their own tree of
//! cursors, because a live document lives in exactly one place. Deleted documents are dropped
//! at the top of each segment. Hits from all places meet in one top-k heap.
//!
//! Scoring is RediSearch's TFIDF as linked by Rust `main` (`deps/RediSearch/src/ext/default.c`,
//! `tfIdfInternal`), reproduced exactly:
//!
//! ```text
//! score(document) = value(result) / max_frequency(document) / slop(result)
//!
//! value(term)      = weighted frequency * idf,  idf = floor(log2(1 + (live + 1) / df))
//! value(aggregate) = sum of value(child)        (AND, OR, phrase; children that matched)
//! value(virtual)   = 0                          (a NOT, an optional that did not match)
//!
//! slop(result) = 1 unless the *top* result is an aggregate with two or more children; then,
//!   over the children that have positions, taken in order as consecutive pairs,
//!   d = sum of (smallest distance between a position of one and a position of the next)^2,
//!   slop = floor(sqrt(d)) if d > 0, else (number of children - 1).
//! ```
//!
//! The order of an aggregate's children matters to `slop` from three children on. An AND's
//! children are sorted by estimated result count (`intersection_iterator.c`, `cmpIter`); an
//! exact phrase's and an OR's stay in query order.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::backends::{Backend, FwdOps, PostOps, TermsOps};
use super::segment::SegmentPostings;
use super::{Doc, FtIndex, Term};

/// RediSearch ignores a prefix shorter than this (`minTermPrefix`, `Query_EvalPrefixNode`).
pub const MINIMUM_PREFIX_LENGTH: usize = 2;

#[derive(Debug, Clone, PartialEq)]
pub enum Query {
    Term(String),
    /// Every term starting with the text. No cap on how many (P0, fact 1).
    Prefix(String),
    /// The words next to one another, in this order.
    Phrase(Vec<String>),
    And(Vec<Query>),
    Or(Vec<Query>),
    /// Every live document the child does not match. Scores nothing.
    Not(Box<Query>),
    /// Every live document; the child scores where it matches.
    Optional(Box<Query>),
}

/// What a document that holds several expansions of one prefix scores for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixScoring {
    /// One expansion only: the first, in term order, that the document holds. RediSearch
    /// evaluates a prefix as a "quick exit" union (`Query_EvalPrefixNode` passes
    /// `quickExit = true`), whose result carries a single child.
    FirstExpansion,
    /// Every expansion the document holds, as an OR of them would.
    AllExpansions,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub document: u64,
    pub score: f64,
}

/// Best first: higher score, then lower document id. This is how the spike breaks ties.
pub fn best_first(
    a: &Hit,
    b: &Hit,
) -> Ordering {
    b.score
        .partial_cmp(&a.score)
        .expect("scores are finite")
        .then(a.document.cmp(&b.document))
}

// ---- planning: the query against the version, before any place is opened ---------------------

#[derive(Debug, Clone)]
enum Plan {
    /// Matches nothing.
    Empty,
    /// Matches every live document and scores nothing (RediSearch's wildcard iterator).
    All,
    Term {
        term: Term,
        idf: f64,
        document_frequency: u64,
    },
    /// Two or more terms, in term order.
    Prefix(Vec<Plan>),
    /// Two or more terms, in query order.
    Phrase(Vec<Plan>),
    /// Two or more children, sorted as RediSearch sorts an intersection's.
    And(Vec<Plan>),
    /// Two or more children, in query order.
    Or(Vec<Plan>),
    Not(Box<Plan>),
    Optional(Box<Plan>),
}

impl Plan {
    /// RediSearch's `NumEstimated` for the iterator this plan stands for.
    fn estimate(
        &self,
        live: f64,
    ) -> f64 {
        match self {
            Self::Empty => 0.0,
            Self::Term {
                document_frequency, ..
            } => *document_frequency as f64,
            Self::Prefix(children) | Self::Or(children) => {
                children.iter().map(|child| child.estimate(live)).sum()
            }
            Self::Phrase(children) | Self::And(children) => children
                .iter()
                .map(|child| child.estimate(live))
                .fold(f64::INFINITY, f64::min),
            Self::All | Self::Not(_) | Self::Optional(_) => live,
        }
    }

    /// What an intersection sorts this child by (`iteratorFactor`, `cmpIter`).
    fn sort_weight(
        &self,
        live: f64,
    ) -> f64 {
        let factor = match self {
            Self::Phrase(children) | Self::And(children) => 1.0 / children.len() as f64,
            _ => 1.0,
        };
        self.estimate(live) * factor
    }
}

impl<B: Backend> FtIndex<B> {
    fn plan_term(
        &self,
        word: &str,
    ) -> Plan {
        let term = word.to_lowercase();
        let document_frequency = self.terms.df(&term);
        if document_frequency == 0 {
            return Plan::Empty;
        }
        Plan::Term {
            idf: self.idf(document_frequency),
            term: Term::from(term),
            document_frequency,
        }
    }

    /// `floor(log2(1 + N / df))` with `N = live + 1`: RediSearch's `CalculateIDF`
    /// (`inverted_index_iterator.c`) is `logb(1 + docs.size / df)`, and `docs.size` starts at 1.
    pub fn idf(
        &self,
        document_frequency: u64,
    ) -> f64 {
        let total = (self.live + 1) as f64;
        (1.0 + total / document_frequency as f64).log2().floor()
    }

    fn plan(
        &self,
        query: &Query,
    ) -> Plan {
        match query {
            Query::Term(word) => self.plan_term(word),
            Query::Prefix(text) => {
                let prefix = text.to_lowercase();
                if prefix.len() < MINIMUM_PREFIX_LENGTH {
                    return Plan::Empty;
                }
                let mut terms: Vec<Plan> = self
                    .terms
                    .with_prefix(&prefix)
                    .into_iter()
                    .map(|(term, document_frequency)| Plan::Term {
                        idf: self.idf(document_frequency),
                        term,
                        document_frequency,
                    })
                    .collect();
                match terms.len() {
                    0 => Plan::Empty,
                    1 => terms.pop().expect("one term"),
                    _ => Plan::Prefix(terms),
                }
            }
            Query::Phrase(words) => {
                let mut terms: Vec<Plan> = words.iter().map(|word| self.plan_term(word)).collect();
                if terms.is_empty() || terms.iter().any(|term| matches!(term, Plan::Empty)) {
                    return Plan::Empty;
                }
                if terms.len() == 1 {
                    return terms.pop().expect("one term");
                }
                Plan::Phrase(terms)
            }
            Query::And(children) => {
                // `IntersectionIteratorReducer`: wildcards go, an empty child empties the
                // whole, a single child stands for itself.
                let given = children.len();
                let mut planned: Vec<Plan> = children
                    .iter()
                    .map(|child| self.plan(child))
                    .filter(|child| !matches!(child, Plan::All))
                    .collect();
                if given == 0 || planned.iter().any(|child| matches!(child, Plan::Empty)) {
                    return Plan::Empty;
                }
                match planned.len() {
                    0 => Plan::All,
                    1 => planned.pop().expect("one child"),
                    _ => {
                        let live = self.live as f64;
                        // Apple's `qsort` is an insertion sort below seven elements; so is this.
                        // The comparator truncates the difference to an integer, as `cmpIter`.
                        for moving in 1..planned.len() {
                            let mut slot = moving;
                            while slot > 0
                                && (planned[slot - 1].sort_weight(live)
                                    - planned[slot].sort_weight(live))
                                    as i32
                                    > 0
                            {
                                planned.swap(slot - 1, slot);
                                slot -= 1;
                            }
                        }
                        Plan::And(planned)
                    }
                }
            }
            Query::Or(children) => {
                // `UnionIteratorReducer`: empty children go, a single child stands for itself.
                let mut planned: Vec<Plan> = children
                    .iter()
                    .map(|child| self.plan(child))
                    .filter(|child| !matches!(child, Plan::Empty))
                    .collect();
                match planned.len() {
                    0 => Plan::Empty,
                    1 => planned.pop().expect("one child"),
                    _ => Plan::Or(planned),
                }
            }
            // `NotIteratorReducer`.
            Query::Not(child) => match self.plan(child) {
                Plan::Empty => Plan::All,
                Plan::All => Plan::Empty,
                other => Plan::Not(Box::new(other)),
            },
            // `OptionalIteratorReducer`.
            Query::Optional(child) => match self.plan(child) {
                Plan::Empty | Plan::All => Plan::All,
                other => Plan::Optional(Box::new(other)),
            },
        }
    }
}

// ---- cursors over one place ------------------------------------------------------------------

/// One term's postings in one place.
enum Postings<'a, B: Backend> {
    Segment(SegmentPostings<'a>),
    Head {
        ids: Vec<u64>,
        at: usize,
        term: &'a str,
        forward: &'a B::Fwd,
        /// The forward record of `ids[at]`, fetched when its frequency or positions are asked.
        fetched: Option<(u64, Arc<Doc>, usize)>,
    },
}

impl<B: Backend> Postings<'_, B> {
    fn seek(
        &mut self,
        target: u64,
    ) -> Option<u64> {
        match self {
            Self::Segment(postings) => postings.seek(target),
            Self::Head { ids, at, .. } => {
                *at += ids[*at..].partition_point(|id| *id < target);
                ids.get(*at).copied()
            }
        }
    }

    fn head_entry(&mut self) -> (&Doc, usize) {
        let Self::Head {
            ids,
            at,
            term,
            forward,
            fetched,
        } = self
        else {
            unreachable!("head postings only")
        };
        let id = ids[*at];
        if fetched.as_ref().is_none_or(|(held, _, _)| *held != id) {
            let document = forward.get(id).expect("head posting has a forward record");
            let slot = document
                .terms
                .binary_search_by(|entry| entry.term.as_str().cmp(term))
                .expect("head posting's document holds the term");
            *fetched = Some((id, document, slot));
        }
        let (_, document, slot) = fetched.as_ref().expect("just fetched");
        (document, *slot)
    }

    fn frequency(&mut self) -> u32 {
        match self {
            Self::Segment(postings) => postings.frequency(),
            Self::Head { .. } => {
                let (document, slot) = self.head_entry();
                document.terms[slot].freq
            }
        }
    }

    fn positions(
        &mut self,
        out: &mut Vec<u32>,
    ) {
        match self {
            Self::Segment(postings) => postings.positions(out),
            Self::Head { .. } => {
                let (document, slot) = self.head_entry();
                out.extend_from_slice(&document.terms[slot].positions);
            }
        }
    }
}

/// Every document of a place, ascending (a segment's includes its deleted ones).
struct Universe<'a> {
    ids: &'a [u64],
    at: usize,
}

impl Universe<'_> {
    fn seek(
        &mut self,
        target: u64,
    ) -> Option<u64> {
        self.at += self.ids[self.at..].partition_point(|id| *id < target);
        self.ids.get(self.at).copied()
    }
}

/// What a query node says about one document: RediSearch's `RSIndexResult`, cut down to what
/// the scorer reads.
#[derive(Debug)]
enum Outcome {
    /// Matched without a term: a NOT, an optional whose child is absent, a wildcard.
    Virtual,
    Term {
        value: f64,
        positions: Vec<u32>,
    },
    Aggregate(Vec<Outcome>),
}

impl Outcome {
    fn value(&self) -> f64 {
        match self {
            Self::Virtual => 0.0,
            Self::Term { value, .. } => *value,
            Self::Aggregate(children) => children.iter().map(Self::value).sum(),
        }
    }

    /// Ascending positions; an aggregate's are its children's merged.
    fn positions(&self) -> Vec<u32> {
        match self {
            Self::Virtual => Vec::new(),
            Self::Term { positions, .. } => positions.clone(),
            Self::Aggregate(children) => {
                let mut merged: Vec<u32> = children.iter().flat_map(Self::positions).collect();
                merged.sort_unstable();
                merged
            }
        }
    }

    /// `IndexResult_MinOffsetDelta` (`index_result.c`), which the scorer divides by.
    fn slop(&self) -> u32 {
        let Self::Aggregate(children) = self else {
            return 1;
        };
        if children.len() <= 1 {
            return 1;
        }
        let with_positions: Vec<Vec<u32>> = children
            .iter()
            .map(Self::positions)
            .filter(|positions| !positions.is_empty())
            .collect();
        let mut distance_squares = 0u64;
        for pair in with_positions.windows(2) {
            let closest = u64::from(smallest_distance(&pair[0], &pair[1]));
            distance_squares += closest * closest;
        }
        if distance_squares == 0 {
            return children.len() as u32 - 1;
        }
        (distance_squares as f64).sqrt() as u32
    }
}

/// The smallest distance between a member of `first` and a member of `second`, by the same
/// walk as `IndexResult_MinOffsetDelta`. Both ascending and not empty.
fn smallest_distance(
    first: &[u32],
    second: &[u32],
) -> u32 {
    let (mut in_first, mut in_second) = (0, 0);
    let mut closest = first[0].abs_diff(second[0]);
    while closest > 1 && in_first < first.len() && in_second < second.len() {
        closest = closest.min(first[in_first].abs_diff(second[in_second]));
        if second[in_second] > first[in_first] {
            in_first += 1;
        } else {
            in_second += 1;
        }
    }
    closest
}

/// A query node over one place.
enum Matcher<'a, B: Backend> {
    /// A term this place does not hold.
    Nothing,
    All(Universe<'a>),
    Term {
        postings: Postings<'a, B>,
        idf: f64,
    },
    Prefix(Vec<Matcher<'a, B>>),
    Phrase(Vec<Matcher<'a, B>>),
    And(Vec<Matcher<'a, B>>),
    Or(Vec<Matcher<'a, B>>),
    Not(Box<Matcher<'a, B>>, Universe<'a>),
    Optional(Box<Matcher<'a, B>>, Universe<'a>),
}

/// One place of a version: where to open postings and what its documents are.
struct Place<'a, B: Backend> {
    segment: Option<&'a super::Segment>,
    index: &'a FtIndex<B>,
    /// Every document id of the place, ascending.
    documents: &'a [u64],
}

impl<'a, B: Backend> Place<'a, B> {
    fn universe(&self) -> Universe<'a> {
        Universe {
            ids: self.documents,
            at: 0,
        }
    }

    fn open(
        &self,
        plan: &'a Plan,
    ) -> Matcher<'a, B> {
        match plan {
            Plan::Empty => Matcher::Nothing,
            Plan::All => Matcher::All(self.universe()),
            Plan::Term { term, idf, .. } => {
                let postings = match self.segment {
                    Some(segment) => segment.postings(term).map(Postings::Segment),
                    None => {
                        let mut ids = Vec::new();
                        self.index.head_post.ids(term, &mut ids);
                        (!ids.is_empty()).then(|| Postings::Head {
                            ids,
                            at: 0,
                            term: term.as_str(),
                            forward: &self.index.head_fwd,
                            fetched: None,
                        })
                    }
                };
                match postings {
                    Some(postings) => Matcher::Term {
                        postings,
                        idf: *idf,
                    },
                    None => Matcher::Nothing,
                }
            }
            Plan::Prefix(children) => {
                Matcher::Prefix(children.iter().map(|child| self.open(child)).collect())
            }
            Plan::Phrase(children) => {
                Matcher::Phrase(children.iter().map(|child| self.open(child)).collect())
            }
            Plan::And(children) => {
                Matcher::And(children.iter().map(|child| self.open(child)).collect())
            }
            Plan::Or(children) => {
                Matcher::Or(children.iter().map(|child| self.open(child)).collect())
            }
            Plan::Not(child) => Matcher::Not(Box::new(self.open(child)), self.universe()),
            Plan::Optional(child) => {
                Matcher::Optional(Box::new(self.open(child)), self.universe())
            }
        }
    }
}

impl<B: Backend> Matcher<'_, B> {
    /// The first document `>= target` this node matches. Never moves backwards: asking again
    /// for a target at or below the last answer returns that answer.
    fn seek(
        &mut self,
        target: u64,
    ) -> Option<u64> {
        match self {
            Self::Nothing => None,
            Self::All(universe) | Self::Optional(_, universe) => universe.seek(target),
            Self::Term { postings, .. } => postings.seek(target),
            Self::Prefix(children) | Self::Or(children) => children
                .iter_mut()
                .filter_map(|child| child.seek(target))
                .min(),
            Self::And(children) => seek_all(children, target),
            Self::Phrase(children) => {
                let mut candidate = target;
                loop {
                    candidate = seek_all(children, candidate)?;
                    if phrase_holds(children) {
                        return Some(candidate);
                    }
                    candidate += 1;
                }
            }
            Self::Not(child, universe) => {
                let mut candidate = target;
                loop {
                    let document = universe.seek(candidate)?;
                    if child.seek(document) != Some(document) {
                        return Some(document);
                    }
                    candidate = document + 1;
                }
            }
        }
    }

    /// What this node says about `document`, which `seek` just returned for it.
    fn outcome(
        &mut self,
        document: u64,
        with_positions: bool,
        prefix_scoring: PrefixScoring,
    ) -> Outcome {
        match self {
            Self::Nothing => unreachable!("nothing matches"),
            Self::All(_) | Self::Not(..) => Outcome::Virtual,
            Self::Term { postings, idf } => {
                let mut positions = Vec::new();
                if with_positions {
                    postings.positions(&mut positions);
                }
                Outcome::Term {
                    value: f64::from(postings.frequency()) * *idf,
                    positions,
                }
            }
            Self::Prefix(children) => {
                let mut holding = children
                    .iter_mut()
                    .filter_map(|child| (child.seek(document) == Some(document)).then_some(child));
                match prefix_scoring {
                    PrefixScoring::FirstExpansion => holding
                        .next()
                        .expect("a prefix match holds an expansion")
                        .outcome(document, with_positions, prefix_scoring),
                    PrefixScoring::AllExpansions => Outcome::Aggregate(
                        holding
                            .map(|child| child.outcome(document, with_positions, prefix_scoring))
                            .collect(),
                    ),
                }
            }
            Self::Phrase(children) | Self::And(children) => Outcome::Aggregate(
                children
                    .iter_mut()
                    .map(|child| {
                        let found = child.seek(document);
                        debug_assert_eq!(found, Some(document));
                        child.outcome(document, with_positions, prefix_scoring)
                    })
                    .collect(),
            ),
            Self::Or(children) => Outcome::Aggregate(
                children
                    .iter_mut()
                    .filter_map(|child| (child.seek(document) == Some(document)).then_some(child))
                    .map(|child| child.outcome(document, with_positions, prefix_scoring))
                    .collect(),
            ),
            Self::Optional(child, _) => {
                if child.seek(document) == Some(document) {
                    child.outcome(document, with_positions, prefix_scoring)
                } else {
                    Outcome::Virtual
                }
            }
        }
    }
}

/// The first document `>= target` that every child matches.
fn seek_all<B: Backend>(
    children: &mut [Matcher<'_, B>],
    target: u64,
) -> Option<u64> {
    let mut candidate = target;
    'agree: loop {
        for child in children.iter_mut() {
            let found = child.seek(candidate)?;
            if found > candidate {
                candidate = found;
                continue 'agree;
            }
        }
        return Some(candidate);
    }
}

/// Whether the terms, all on one document, stand next to one another in order there.
fn phrase_holds<B: Backend>(children: &mut [Matcher<'_, B>]) -> bool {
    let mut positions: Vec<Vec<u32>> = Vec::with_capacity(children.len());
    for child in children.iter_mut() {
        let Matcher::Term { postings, .. } = child else {
            unreachable!("a phrase holds terms")
        };
        let mut of_term = Vec::new();
        postings.positions(&mut of_term);
        positions.push(of_term);
    }
    positions[0].iter().any(|start| {
        positions[1..]
            .iter()
            .enumerate()
            .all(|(offset, of_term)| of_term.binary_search(&(start + offset as u32 + 1)).is_ok())
    })
}

// ---- search ----------------------------------------------------------------------------------

/// A hit ordered so that a max-heap's top is the *worst* of the kept ones.
struct Kept(Hit);

impl PartialEq for Kept {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        best_first(&self.0, &other.0) == Ordering::Equal
    }
}
impl Eq for Kept {}
impl PartialOrd for Kept {
    fn partial_cmp(
        &self,
        other: &Self,
    ) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Kept {
    fn cmp(
        &self,
        other: &Self,
    ) -> Ordering {
        best_first(&self.0, &other.0)
    }
}

impl<B: Backend> FtIndex<B> {
    /// The hits of `query` on this version, best first; the best `limit` of them when given.
    pub fn search(
        &self,
        query: &Query,
        limit: Option<usize>,
        prefix_scoring: PrefixScoring,
    ) -> Vec<Hit> {
        let plan = self.plan(query);
        if matches!(plan, Plan::Empty) || limit == Some(0) {
            return Vec::new();
        }
        let mut all: Vec<Hit> = Vec::new();
        let mut kept: BinaryHeap<Kept> = BinaryHeap::new();
        let mut keep = |hit: Hit| match limit {
            None => all.push(hit),
            Some(limit) => {
                if kept.len() < limit {
                    kept.push(Kept(hit));
                } else if best_first(&hit, &kept.peek().expect("limit > 0").0) == Ordering::Less {
                    kept.pop();
                    kept.push(Kept(hit));
                }
            }
        };
        // Positions are read only where the slop can differ from 1: not for a lone term.
        let with_positions = match plan {
            Plan::Term { .. } => false,
            Plan::Prefix(_) => prefix_scoring == PrefixScoring::AllExpansions,
            _ => true,
        };
        let score = |outcome: &Outcome, max_frequency: u32| {
            if max_frequency == 0 {
                // `tfIdfInternal`: "Document max frequency is 0".
                return 0.0;
            }
            outcome.value() / f64::from(max_frequency) / f64::from(outcome.slop())
        };

        for held in self.segments.iter() {
            let segment = &*held.segment;
            let place = Place {
                segment: Some(segment),
                index: self,
                documents: segment.document_ids(),
            };
            let mut matcher = place.open(&plan);
            let mut target = 0;
            while let Some(document) = matcher.seek(target) {
                target = document + 1;
                if held.deleted.contains(document) {
                    continue;
                }
                let outcome = matcher.outcome(document, with_positions, prefix_scoring);
                let max_frequency = segment.max_frequency(document).expect("a held document");
                keep(Hit {
                    document,
                    score: score(&outcome, max_frequency),
                });
            }
        }

        // The head. Its document list is only needed by NOT, optional and wildcard nodes, but
        // the spike builds it every time.
        let head_documents: Vec<(u64, Arc<Doc>)> = self.head_fwd.sorted();
        let head_ids: Vec<u64> = head_documents.iter().map(|(id, _)| *id).collect();
        let place = Place {
            segment: None,
            index: self,
            documents: &head_ids,
        };
        let mut matcher = place.open(&plan);
        let mut target = 0;
        while let Some(document) = matcher.seek(target) {
            target = document + 1;
            let outcome = matcher.outcome(document, with_positions, prefix_scoring);
            let slot = head_ids.binary_search(&document).expect("a head document");
            keep(Hit {
                document,
                score: score(&outcome, head_documents[slot].1.max_freq),
            });
        }

        let mut hits = match limit {
            None => all,
            Some(_) => kept.into_iter().map(|kept| kept.0).collect(),
        };
        hits.sort_unstable_by(best_first);
        hits
    }
}
