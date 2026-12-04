//! Spike P2, test (a): a brute-force evaluator over the raw documents, with no index, against
//! the indexed query path.
//!
//! The model tokenises the raw field texts itself, counts `df` by looking at every document,
//! and answers a query by asking each document in turn. It shares no code with `query.rs`
//! beyond the `Query` value, the `Hit` and the tie rule. It is a port of the Python model in
//! `spike/p2/probe.py`, which was fitted to RediSearch first.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arcstr::ArcStr;

use super::backends::Imbl;
use super::query::{Hit, MINIMUM_PREFIX_LENGTH, PrefixScoring, Query, best_first};
use super::{Doc, FtIndex, analyse_weighted};

// ---- a small deterministic generator (the tests must not depend on the `rand` API) ------------

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    pub fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..bound`.
    pub fn below(
        &mut self,
        bound: u64,
    ) -> u64 {
        self.next() % bound
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Word number `index`: lowercase ASCII letters only, the most significant digit first so that
/// words share prefixes, and a closing `k`. Nothing a stop list holds.
pub fn word(index: usize) -> String {
    const LETTERS: &[u8] = b"bcdfghjklm";
    let mut text = Vec::new();
    let mut rest = index;
    for _ in 0..3 {
        text.push(LETTERS[rest % 10]);
        rest /= 10;
    }
    while rest > 0 {
        text.push(LETTERS[rest % 10]);
        rest /= 10;
    }
    text.reverse();
    text.push(b'k');
    String::from_utf8(text).expect("ascii")
}

/// A word rank in `0..vocabulary`, low ranks far more often (log-uniform, close to Zipf).
pub fn random_rank(
    random: &mut Random,
    vocabulary: usize,
) -> usize {
    ((vocabulary as f64 + 1.0).powf(random.unit()) as usize - 1).min(vocabulary - 1)
}

pub fn random_text(
    random: &mut Random,
    vocabulary: usize,
    shortest: u64,
    longest: u64,
) -> String {
    let length = shortest + random.below(longest - shortest + 1);
    (0..length)
        .map(|_| word(random_rank(random, vocabulary)))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---- the model ---------------------------------------------------------------------------------

struct ModelDocument {
    id: u64,
    frequency: HashMap<String, u32>,
    positions: HashMap<String, Vec<u32>>,
    max_frequency: u32,
}

pub struct Model {
    documents: Vec<ModelDocument>,
    document_frequency: BTreeMap<String, u64>,
}

/// The query after the reductions RediSearch applies while building its iterators.
#[derive(Debug, Clone)]
enum Shape {
    Nothing,
    Everything,
    Word(String),
    /// The expansions of a prefix, sorted.
    AnyWord(Vec<String>),
    Sequence(Vec<String>),
    Every(Vec<Shape>),
    Any(Vec<Shape>),
    Without(Box<Shape>),
    Maybe(Box<Shape>),
}

/// What one document answers.
#[derive(Debug, Clone)]
enum Found {
    Silent,
    Leaf(f64, Vec<u32>),
    Group(Vec<Found>),
}

impl Found {
    fn value(&self) -> f64 {
        match self {
            Self::Silent => 0.0,
            Self::Leaf(value, _) => *value,
            Self::Group(members) => members.iter().map(Self::value).sum(),
        }
    }

    fn positions(&self) -> Vec<u32> {
        match self {
            Self::Silent => Vec::new(),
            Self::Leaf(_, positions) => positions.clone(),
            Self::Group(members) => {
                let all: std::collections::BTreeSet<u32> =
                    members.iter().flat_map(Self::positions).collect();
                all.into_iter().collect()
            }
        }
    }

    fn slop(&self) -> f64 {
        let Self::Group(members) = self else {
            return 1.0;
        };
        if members.len() <= 1 {
            return 1.0;
        }
        let placed: Vec<Vec<u32>> = members
            .iter()
            .map(Self::positions)
            .filter(|positions| !positions.is_empty())
            .collect();
        let mut total = 0u64;
        for pair in placed.windows(2) {
            let closest = walk_distance(&pair[0], &pair[1], u32::MAX);
            total += u64::from(closest) * u64::from(closest);
        }
        if total == 0 {
            (members.len() - 1) as f64
        } else {
            (total as f64).sqrt().floor()
        }
    }
}

/// RediSearch's distance between two ascending position lists. It is the smallest distance
/// between a member of each, with one catch: the lists are walked together from their starts,
/// always stepping the one that is behind, and the walk stops at the first pair at distance 1
/// or less. So two lists that share a position (distance 0) can still come out at 1, when a
/// pair at distance 1 is met first. `closest` is the best seen so far.
fn walk_distance(
    first: &[u32],
    second: &[u32],
    closest: u32,
) -> u32 {
    let (Some(a), Some(b)) = (first.first(), second.first()) else {
        return closest;
    };
    let closest = closest.min(a.abs_diff(*b));
    if closest <= 1 {
        closest
    } else if b > a {
        walk_distance(&first[1..], second, closest)
    } else {
        walk_distance(first, &second[1..], closest)
    }
}

impl Model {
    /// `documents`: `(id, field texts as declared)`; `weights`: one per declared field;
    /// `order`: the declared fields in the order they take in the one position space.
    pub fn new(
        documents: &[(u64, Vec<String>)],
        weights: &[f64],
        order: &[usize],
    ) -> Self {
        let mut document_frequency: BTreeMap<String, u64> = BTreeMap::new();
        let mut modelled = Vec::new();
        for (id, fields) in documents {
            let mut frequency: HashMap<String, u32> = HashMap::new();
            let mut positions: HashMap<String, Vec<u32>> = HashMap::new();
            let mut position = 0u32;
            for declared in order {
                let (text, weight) = (&fields[*declared], weights[*declared]);
                let counts = if weight < 1.0 {
                    1
                } else {
                    weight.floor() as u32
                };
                if text.is_empty() {
                    // An empty field still takes one position in the reference.
                    position += 1;
                }
                for token in text.split_whitespace() {
                    let token = token.to_lowercase();
                    *frequency.entry(token.clone()).or_default() += counts;
                    positions.entry(token).or_default().push(position);
                    position += 1;
                }
            }
            for token in frequency.keys() {
                *document_frequency.entry(token.clone()).or_default() += 1;
            }
            modelled.push(ModelDocument {
                id: *id,
                max_frequency: frequency.values().copied().max().unwrap_or(0),
                frequency,
                positions,
            });
        }
        Self {
            documents: modelled,
            document_frequency,
        }
    }

    pub fn document_frequencies(&self) -> &BTreeMap<String, u64> {
        &self.document_frequency
    }

    fn idf(
        &self,
        word: &str,
    ) -> f64 {
        let total = self.documents.len() as f64 + 1.0;
        (1.0 + total / self.document_frequency[word] as f64)
            .log2()
            .floor()
    }

    fn reduce(
        &self,
        query: &Query,
    ) -> Shape {
        match query {
            Query::Term(text) => {
                let word = text.to_lowercase();
                if self.document_frequency.contains_key(&word) {
                    Shape::Word(word)
                } else {
                    Shape::Nothing
                }
            }
            Query::Prefix(text) => {
                let prefix = text.to_lowercase();
                if prefix.len() < MINIMUM_PREFIX_LENGTH {
                    return Shape::Nothing;
                }
                let mut words: Vec<String> = self
                    .document_frequency
                    .keys()
                    .filter(|word| word.starts_with(&prefix))
                    .cloned()
                    .collect();
                match words.len() {
                    0 => Shape::Nothing,
                    1 => Shape::Word(words.remove(0)),
                    _ => Shape::AnyWord(words),
                }
            }
            Query::Phrase(texts) => {
                let mut words: Vec<String> = texts.iter().map(|text| text.to_lowercase()).collect();
                if words.is_empty()
                    || words
                        .iter()
                        .any(|word| !self.document_frequency.contains_key(word))
                {
                    return Shape::Nothing;
                }
                if words.len() == 1 {
                    return Shape::Word(words.remove(0));
                }
                Shape::Sequence(words)
            }
            Query::And(children) => {
                let mut members: Vec<Shape> = children
                    .iter()
                    .map(|child| self.reduce(child))
                    .filter(|member| !matches!(member, Shape::Everything))
                    .collect();
                if children.is_empty()
                    || members
                        .iter()
                        .any(|member| matches!(member, Shape::Nothing))
                {
                    return Shape::Nothing;
                }
                match members.len() {
                    0 => Shape::Everything,
                    1 => members.remove(0),
                    _ => {
                        // Stable insertion sort by estimated size, differences truncated.
                        let mut sorted: Vec<Shape> = Vec::new();
                        for member in members {
                            let mut slot = sorted.len();
                            while slot > 0
                                && ((self.sort_weight(&sorted[slot - 1])
                                    - self.sort_weight(&member))
                                    as i32)
                                    > 0
                            {
                                slot -= 1;
                            }
                            sorted.insert(slot, member);
                        }
                        Shape::Every(sorted)
                    }
                }
            }
            Query::Or(children) => {
                let mut members: Vec<Shape> = children
                    .iter()
                    .map(|child| self.reduce(child))
                    .filter(|member| !matches!(member, Shape::Nothing))
                    .collect();
                match members.len() {
                    0 => Shape::Nothing,
                    1 => members.remove(0),
                    _ => Shape::Any(members),
                }
            }
            Query::Not(child) => match self.reduce(child) {
                Shape::Nothing => Shape::Everything,
                Shape::Everything => Shape::Nothing,
                other => Shape::Without(Box::new(other)),
            },
            Query::Optional(child) => match self.reduce(child) {
                Shape::Nothing | Shape::Everything => Shape::Everything,
                other => Shape::Maybe(Box::new(other)),
            },
        }
    }

    fn estimate(
        &self,
        shape: &Shape,
    ) -> f64 {
        match shape {
            Shape::Nothing => 0.0,
            Shape::Word(word) => self.document_frequency[word] as f64,
            Shape::AnyWord(words) => words
                .iter()
                .map(|word| self.document_frequency[word] as f64)
                .sum(),
            Shape::Sequence(words) => words
                .iter()
                .map(|word| self.document_frequency[word] as f64)
                .fold(f64::INFINITY, f64::min),
            Shape::Every(members) => members
                .iter()
                .map(|member| self.estimate(member))
                .fold(f64::INFINITY, f64::min),
            Shape::Any(members) => members.iter().map(|member| self.estimate(member)).sum(),
            Shape::Everything | Shape::Without(_) | Shape::Maybe(_) => self.documents.len() as f64,
        }
    }

    fn sort_weight(
        &self,
        shape: &Shape,
    ) -> f64 {
        let share = match shape {
            Shape::Sequence(words) => 1.0 / words.len() as f64,
            Shape::Every(members) => 1.0 / members.len() as f64,
            _ => 1.0,
        };
        self.estimate(shape) * share
    }

    fn leaf(
        &self,
        document: &ModelDocument,
        word: &str,
    ) -> Option<Found> {
        let frequency = *document.frequency.get(word)?;
        Some(Found::Leaf(
            f64::from(frequency) * self.idf(word),
            document.positions[word].clone(),
        ))
    }

    fn ask(
        &self,
        shape: &Shape,
        document: &ModelDocument,
        prefix_scoring: PrefixScoring,
    ) -> Option<Found> {
        match shape {
            Shape::Nothing => None,
            Shape::Everything => Some(Found::Silent),
            Shape::Word(word) => self.leaf(document, word),
            Shape::AnyWord(words) => {
                let mut held: Vec<Found> = words
                    .iter()
                    .filter_map(|word| self.leaf(document, word))
                    .collect();
                if held.is_empty() {
                    return None;
                }
                Some(match prefix_scoring {
                    PrefixScoring::FirstExpansion => held.remove(0),
                    PrefixScoring::AllExpansions => Found::Group(held),
                })
            }
            Shape::Sequence(words) => {
                let leaves: Vec<Found> = words
                    .iter()
                    .map(|word| self.leaf(document, word))
                    .collect::<Option<_>>()?;
                let starts = &document.positions[&words[0]];
                let adjacent = starts.iter().any(|start| {
                    words.iter().enumerate().all(|(offset, word)| {
                        document.positions[word].contains(&(start + offset as u32))
                    })
                });
                adjacent.then_some(Found::Group(leaves))
            }
            Shape::Every(members) => Some(Found::Group(
                members
                    .iter()
                    .map(|member| self.ask(member, document, prefix_scoring))
                    .collect::<Option<_>>()?,
            )),
            Shape::Any(members) => {
                let held: Vec<Found> = members
                    .iter()
                    .filter_map(|member| self.ask(member, document, prefix_scoring))
                    .collect();
                (!held.is_empty()).then_some(Found::Group(held))
            }
            Shape::Without(inner) => match self.ask(inner, document, prefix_scoring) {
                Some(_) => None,
                None => Some(Found::Silent),
            },
            Shape::Maybe(inner) => Some(
                self.ask(inner, document, prefix_scoring)
                    .unwrap_or(Found::Silent),
            ),
        }
    }

    /// Every hit, best first.
    pub fn search(
        &self,
        query: &Query,
        prefix_scoring: PrefixScoring,
    ) -> Vec<Hit> {
        let shape = self.reduce(query);
        let mut hits: Vec<Hit> = self
            .documents
            .iter()
            .filter_map(|document| {
                let found = self.ask(&shape, document, prefix_scoring)?;
                let score = if document.max_frequency == 0 {
                    0.0
                } else {
                    found.value() / f64::from(document.max_frequency) / found.slop()
                };
                Some(Hit {
                    document: document.id,
                    score,
                })
            })
            .collect();
        hits.sort_unstable_by(best_first);
        hits
    }
}

// ---- corpora and indexes for the tests ---------------------------------------------------------

/// An index built with churn, and the raw documents that are live in it at the end.
pub struct Built {
    pub index: FtIndex<Imbl>,
    /// `(id, field texts as declared)`, ascending by id.
    pub live: Vec<(u64, Vec<String>)>,
    /// Per declared field.
    pub weights: Vec<f64>,
    /// The declared fields in position order.
    pub order: Vec<usize>,
    pub vocabulary: usize,
    pub updates: usize,
    pub deletes: usize,
}

pub struct Corpus {
    pub documents: usize,
    pub vocabulary: usize,
    /// Per declared field.
    pub weights: Vec<f64>,
    /// The declared fields in the order they take in the one position space. The documents
    /// drawn do not depend on it.
    pub order: Vec<usize>,
    /// Tokens per field, at most.
    pub longest_field: u64,
    /// Whether a document may come out with no token at all.
    pub allow_empty_documents: bool,
    pub seal_tokens: usize,
}

fn random_fields(
    random: &mut Random,
    corpus: &Corpus,
) -> Vec<String> {
    loop {
        let fields: Vec<String> = corpus
            .weights
            .iter()
            .map(|_| random_text(random, corpus.vocabulary, 0, corpus.longest_field))
            .collect();
        if corpus.allow_empty_documents || fields.iter().any(|text| !text.is_empty()) {
            return fields;
        }
    }
}

pub fn analysed(
    fields: &[String],
    corpus: &Corpus,
) -> Arc<Doc> {
    Arc::new(analyse_weighted(corpus.order.iter().map(|declared| {
        (fields[*declared].as_str(), corpus.weights[*declared])
    })))
}

/// About `corpus.documents` live documents, spread over an initial segment, later segments
/// sealed from the head, and the head, with updates and deletes along the way. Ids start at 1.
pub fn build_with_churn(
    random: &mut Random,
    corpus: &Corpus,
) -> Built {
    let names: Vec<ArcStr> = (0..corpus.weights.len())
        .map(|field| ArcStr::from(format!("f{field}")))
        .collect();
    let mut index: FtIndex<Imbl> = FtIndex::new(names.into(), corpus.seal_tokens);
    let mut live: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut next_id = 1u64;

    let initial: Vec<(u64, Vec<String>)> = (0..corpus.documents / 2)
        .map(|_| {
            let id = next_id;
            next_id += 1 + random.below(3);
            (id, random_fields(random, corpus))
        })
        .collect();
    let initial_analysed: Vec<(u64, Arc<Doc>)> = initial
        .iter()
        .map(|(id, fields)| (*id, analysed(fields, corpus)))
        .collect();
    if !initial_analysed.is_empty() {
        index.build(&initial_analysed);
    }
    live.extend(initial);

    let (mut updates, mut deletes) = (0, 0);
    while live.len() < corpus.documents {
        let choice = random.below(100);
        if choice < 60 || live.is_empty() {
            let id = next_id;
            next_id += 1 + random.below(3);
            let fields = random_fields(random, corpus);
            index.apply(id, Some(analysed(&fields, corpus)));
            live.insert(id, fields);
        } else {
            // A live document, picked by a random id at or after which one exists.
            let from = random.below(next_id);
            let id = *live
                .range(from..)
                .next()
                .or_else(|| live.iter().next())
                .expect("not empty")
                .0;
            if choice < 82 {
                let fields = random_fields(random, corpus);
                index.apply(id, Some(analysed(&fields, corpus)));
                live.insert(id, fields);
                updates += 1;
            } else {
                index.apply(id, None);
                live.remove(&id);
                deletes += 1;
            }
        }
    }
    Built {
        index,
        live: live.into_iter().collect(),
        weights: corpus.weights.clone(),
        order: corpus.order.clone(),
        vocabulary: corpus.vocabulary,
        updates,
        deletes,
    }
}

// ---- queries -----------------------------------------------------------------------------------

/// The query shapes the differential test and the measurement name.
pub const SHAPES: &[&str] = &[
    "term",
    "and2",
    "and3",
    "or2",
    "or3",
    "or5",
    "phrase2",
    "phrase3",
    "and-not",
    "and-not-not",
    "and-optional",
    "not",
    "prefix",
    "and-prefix",
    "and-of-or",
    "or-of-and",
    "or-shared",
    "and-of-or-shared",
    "phrase-repeat",
];

fn random_word(
    random: &mut Random,
    vocabulary: usize,
) -> String {
    word(random_rank(random, vocabulary))
}

/// `length` consecutive tokens of some live document (its fields read as one text, in position
/// order, so a phrase can straddle two fields), all different when `distinct`. `None` when
/// twenty tries found none.
fn phrase_from_corpus(
    random: &mut Random,
    built: &Built,
    length: usize,
    distinct: bool,
) -> Option<Vec<String>> {
    let live = &built.live;
    for _ in 0..20 {
        let (_, fields) = &live[random.below(live.len() as u64) as usize];
        let tokens: Vec<&str> = built
            .order
            .iter()
            .flat_map(|declared| fields[*declared].split_whitespace())
            .collect();
        if tokens.len() < length {
            continue;
        }
        let start = random.below((tokens.len() - length + 1) as u64) as usize;
        let window: Vec<String> = tokens[start..start + length]
            .iter()
            .map(|t| t.to_string())
            .collect();
        let mut unique = window.clone();
        unique.sort();
        unique.dedup();
        if !distinct || unique.len() == length {
            return Some(window);
        }
    }
    None
}

pub fn shaped_query(
    random: &mut Random,
    built: &Built,
    shape: &str,
) -> Query {
    let vocabulary = built.vocabulary;
    let mut term = |random: &mut Random| Query::Term(random_word(random, vocabulary));
    let mut prefix = |random: &mut Random| {
        let text = random_word(random, vocabulary);
        let keep = if random.below(3) == 0 { 3 } else { 2 };
        Query::Prefix(text[..keep].to_string())
    };
    let mut phrase = |random: &mut Random, length: usize| {
        Query::Phrase(
            phrase_from_corpus(random, built, length, true)
                .unwrap_or_else(|| (0..length).map(|offset| word(offset)).collect()),
        )
    };
    match shape {
        "term" => term(random),
        "and2" => Query::And(vec![term(random), term(random)]),
        "and3" => Query::And(vec![term(random), term(random), term(random)]),
        "or2" => Query::Or(vec![term(random), term(random)]),
        "or3" => Query::Or(vec![term(random), term(random), term(random)]),
        "or5" => Query::Or((0..5).map(|_| term(random)).collect()),
        "phrase2" => phrase(random, 2),
        "phrase3" => phrase(random, 3),
        "and-not" => Query::And(vec![term(random), Query::Not(Box::new(term(random)))]),
        "and-not-not" => Query::And(vec![
            term(random),
            Query::Not(Box::new(term(random))),
            Query::Not(Box::new(term(random))),
        ]),
        "and-optional" => Query::And(vec![term(random), Query::Optional(Box::new(term(random)))]),
        "not" => Query::Not(Box::new(term(random))),
        "prefix" => prefix(random),
        "and-prefix" => Query::And(vec![term(random), prefix(random)]),
        "and-of-or" => Query::And(vec![
            Query::Or(vec![term(random), term(random)]),
            Query::Or(vec![term(random), term(random)]),
        ]),
        "or-of-and" => Query::Or(vec![
            Query::And(vec![term(random), term(random)]),
            Query::And(vec![term(random), term(random)]),
        ]),
        // Two branches holding the same term: their position lists overlap, which is where
        // RediSearch's distance walk can answer 1 for a true 0.
        "or-shared" => {
            let shared = term(random);
            Query::Or(vec![
                Query::And(vec![shared.clone(), term(random)]),
                Query::And(vec![term(random), shared]),
            ])
        }
        "and-of-or-shared" => {
            let shared = term(random);
            Query::And(vec![
                Query::Or(vec![shared.clone(), term(random)]),
                Query::Or(vec![term(random), shared]),
            ])
        }
        "phrase-repeat" => {
            let first = random_word(random, vocabulary);
            let mut second = random_word(random, vocabulary);
            while second == first {
                second = random_word(random, vocabulary);
            }
            Query::Phrase(vec![first.clone(), first, second])
        }
        other => panic!("unknown shape {other}"),
    }
}

/// Any query, nested up to `depth`, sometimes with a word no document holds.
pub fn random_query(
    random: &mut Random,
    built: &Built,
    depth: u32,
) -> Query {
    let vocabulary = built.vocabulary;
    let mut any_word = |random: &mut Random| {
        if random.below(12) == 0 {
            "zzabsentk".to_string()
        } else if random.below(10) == 0 {
            random_word(random, vocabulary).to_uppercase()
        } else {
            random_word(random, vocabulary)
        }
    };
    let choice = if depth == 0 {
        random.below(5)
    } else {
        random.below(11)
    };
    match choice {
        0 | 1 => Query::Term(any_word(random)),
        2 => {
            let text = any_word(random);
            Query::Prefix(text[..1 + random.below(3) as usize].to_string())
        }
        3 => {
            let length = 1 + random.below(4) as usize;
            let distinct = random.below(4) != 0;
            Query::Phrase(
                phrase_from_corpus(random, built, length, distinct)
                    .unwrap_or_else(|| (0..length).map(|_| any_word(random)).collect()),
            )
        }
        4 => Query::Phrase((0..1 + random.below(3)).map(|_| any_word(random)).collect()),
        5 | 6 => Query::And(
            (0..1 + random.below(4))
                .map(|_| random_query(random, built, depth - 1))
                .collect(),
        ),
        7 | 8 => Query::Or(
            (0..1 + random.below(5))
                .map(|_| random_query(random, built, depth - 1))
                .collect(),
        ),
        9 => Query::Not(Box::new(random_query(random, built, depth - 1))),
        _ => Query::Optional(Box::new(random_query(random, built, depth - 1))),
    }
}

/// The query as a RediSearch dialect 1 string. Only the differential test uses this.
pub fn to_redisearch(query: &Query) -> String {
    match query {
        Query::Term(word) => word.clone(),
        Query::Prefix(text) => format!("{text}*"),
        Query::Phrase(words) => format!("\"{}\"", words.join(" ")),
        Query::And(children) => format!(
            "({})",
            children
                .iter()
                .map(to_redisearch)
                .collect::<Vec<_>>()
                .join(" ")
        ),
        Query::Or(children) => format!(
            "({})",
            children
                .iter()
                .map(to_redisearch)
                .collect::<Vec<_>>()
                .join("|")
        ),
        Query::Not(child) => format!("-{}", to_redisearch(child)),
        Query::Optional(child) => format!("~{}", to_redisearch(child)),
    }
}

// ---- the model test ----------------------------------------------------------------------------

fn assert_same_hits(
    indexed: &[Hit],
    modelled: &[Hit],
    context: &str,
) {
    if same_hits(indexed, modelled) {
        return;
    }
    let by_document = |hits: &[Hit]| -> BTreeMap<u64, f64> {
        hits.iter().map(|hit| (hit.document, hit.score)).collect()
    };
    let (indexed_scores, modelled_scores) = (by_document(indexed), by_document(modelled));
    let mut differences = Vec::new();
    for document in indexed_scores.keys().chain(modelled_scores.keys()) {
        let pair = (indexed_scores.get(document), modelled_scores.get(document));
        if pair.0.map(|score| score.to_bits()) != pair.1.map(|score| score.to_bits()) {
            differences.push(format!(
                "document {document}: indexed {:?}, modelled {:?}",
                pair.0, pair.1
            ));
        }
    }
    differences.dedup();
    differences.truncate(5);
    panic!(
        "{context}: {} indexed hits, {} modelled; {differences:#?}",
        indexed.len(),
        modelled.len()
    );
}

fn same_hits(
    indexed: &[Hit],
    modelled: &[Hit],
) -> bool {
    indexed.len() == modelled.len()
        && indexed
            .iter()
            .zip(modelled)
            .all(|(a, b)| a.document == b.document && a.score.to_bits() == b.score.to_bits())
}

/// The smallest part of a disagreeing query that still disagrees, to read a failure by.
fn smallest_disagreement(
    built: &Built,
    model: &Model,
    query: &Query,
    prefix_scoring: PrefixScoring,
) -> Query {
    let mut candidates: Vec<Query> = match query {
        Query::And(children) | Query::Or(children) => children.clone(),
        Query::Not(child) | Query::Optional(child) => vec![(**child).clone()],
        _ => Vec::new(),
    };
    // Also the same node with one child fewer.
    if let Query::And(children) | Query::Or(children) = query {
        for dropped in 0..children.len() {
            let mut fewer = children.clone();
            fewer.remove(dropped);
            candidates.push(match query {
                Query::And(_) => Query::And(fewer),
                _ => Query::Or(fewer),
            });
        }
    }
    for candidate in candidates {
        let indexed = built.index.search(&candidate, None, prefix_scoring);
        if !same_hits(&indexed, &model.search(&candidate, prefix_scoring)) {
            return smallest_disagreement(built, model, &candidate, prefix_scoring);
        }
    }
    query.clone()
}

/// FTM_SEEDS and FTM_QUERIES override the defaults.
#[test]
fn indexed_search_matches_the_model() {
    let seeds: u64 = std::env::var("FTM_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let queries: u64 = std::env::var("FTM_QUERIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let weight_choices = [1.0, 1.0, 2.0, 3.0, 0.5, 2.5];
    let (mut compared, mut hits_compared, mut empty_results) = (0u64, 0u64, 0u64);
    let (mut segments, mut head_documents, mut deleted_in_segments, mut live_documents) =
        (0, 0, 0, 0);
    let (mut updates, mut deletes) = (0, 0);
    for seed in 0..seeds {
        let mut random = Random::new(seed);
        let fields = 1 + random.below(3) as usize;
        let corpus = Corpus {
            documents: [0, 1, 40, 300, 700][seed as usize % 5],
            vocabulary: [6, 40, 200][random.below(3) as usize],
            weights: (0..fields)
                .map(|_| weight_choices[random.below(weight_choices.len() as u64) as usize])
                .collect(),
            order: {
                let mut order: Vec<usize> = (0..fields).collect();
                for slot in (1..fields).rev() {
                    order.swap(slot, random.below(slot as u64 + 1) as usize);
                }
                order
            },
            longest_field: 2 + random.below(8),
            allow_empty_documents: true,
            seal_tokens: [150, 600, 4000][random.below(3) as usize],
        };
        let built = build_with_churn(&mut random, &corpus);
        let model = Model::new(&built.live, &built.weights, &built.order);

        // The version's statistics are exact.
        assert_eq!(built.index.live, built.live.len() as u64);
        assert_eq!(built.index.terms.len(), model.document_frequencies().len());
        for (term, df) in model.document_frequencies() {
            assert_eq!(built.index.df(term), *df, "seed {seed}: df of {term}");
        }
        segments += built.index.segments.len();
        head_documents += built.index.head_docs;
        live_documents += built.live.len();
        updates += built.updates;
        deletes += built.deletes;
        deleted_in_segments += built
            .index
            .segments
            .iter()
            .map(|held| held.segment.doc_count())
            .sum::<usize>()
            + built.index.head_docs
            - built.live.len();

        for number in 0..queries {
            let query = if built.live.is_empty() || number % 3 != 0 {
                if built.live.is_empty() {
                    Query::Term(word(number as usize))
                } else {
                    random_query(&mut random, &built, 3)
                }
            } else {
                let shape = SHAPES[random.below(SHAPES.len() as u64) as usize];
                shaped_query(&mut random, &built, shape)
            };
            for prefix_scoring in [PrefixScoring::FirstExpansion, PrefixScoring::AllExpansions] {
                let context = format!("seed {seed} query {number} {query:?} {prefix_scoring:?}");
                let modelled = model.search(&query, prefix_scoring);
                let indexed = built.index.search(&query, None, prefix_scoring);
                if !same_hits(&indexed, &modelled) {
                    let small = smallest_disagreement(&built, &model, &query, prefix_scoring);
                    let context = format!("seed {seed} {prefix_scoring:?} smallest {small:?}");
                    for (id, fields) in &built.live {
                        eprintln!("live {id}: {fields:?}");
                    }
                    eprintln!("weights {:?}", built.weights);
                    assert_same_hits(
                        &built.index.search(&small, None, prefix_scoring),
                        &model.search(&small, prefix_scoring),
                        &context,
                    );
                }
                for limit in [1, 10] {
                    let top = built.index.search(&query, Some(limit), prefix_scoring);
                    assert_same_hits(&top, &modelled[..limit.min(modelled.len())], &context);
                }
                compared += 1;
                hits_compared += modelled.len() as u64;
                empty_results += u64::from(modelled.is_empty());
            }
        }
    }
    eprintln!(
        "indexed_search_matches_the_model: {seeds} seeds, {compared} query runs \
         ({empty_results} with no hit), {hits_compared} hits compared; over all seeds \
         {live_documents} live documents, {segments} segments, {head_documents} documents in \
         heads, {deleted_in_segments} dead documents left in segments, {updates} updates, \
         {deletes} deletes"
    );
}
