//! Evaluating a fulltext query against a label's text columns.
//!
//! The query arrives in RediSearch syntax and is converted to a Lucene query tree, the
//! [`UserInputAst`] of tantivy's grammar ([`redisearch_syntax`](super::redisearch_syntax)). This module evaluates that tree over the columns' posting lists. Every
//! sub-query yields [`Hits`], `(doc, score)` sorted by doc; clauses combine them by merging.
//!
//! # Docs
//!
//! Each column numbers its own docs ([`super::docs`]). A label with one text column is searched by
//! that column's numbers, which become entities at the end. With more columns the numbers do not
//! compare, so postings are turned into entities as they are read ([`Eval::entity_hits`]).
//!
//! # Scoring
//!
//! RediSearch's `BM25STD` (`ext/default.c`): a term a doc matches contributes
//!
//! ```text
//! idf · f · (k1 + 1) / (f + k1 · (1 - b + b · len / avg))    k1 = 1.2, b = 0.75
//! idf = ln(1 + (N - df + 0.5) / (df + 0.5))
//! ```
//!
//! `f` is how often the term occurs in the doc, each occurrence counting the field's weight, a
//! stem's a fifth of it, and 1 at least. `len` is the doc's length, its tokens counted the same way,
//! without stems and codes; `avg` the mean over the docs. `N` is how many docs there are and `df`
//! how many hold the term. All of them are over every text field of the entity, whichever the query
//! names. `*` scores as a term of `f = 1` and `idf = 1`, and a negation 0.
//!
//! A clause sums its children. A prefix or fuzzy query is the union of the terms it expands to, and
//! scores a doc as the first of them holding it, as RediSearch's quick union does.
//!
//! # Expansion
//!
//! A term matches as itself, as its stem (`\x02stem`, and the stem itself when it differs), and
//! on a phonetic field as its codes: RediSearch's query expansion. An exact phrase (`"a b"`)
//! does not expand: it matches its words as written, in order and adjacent, as their positions
//! show.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Bound;
use std::rc::Rc;
use std::sync::OnceLock;

use arcstr::ArcStr;
use levenshtein_automata::{DFA, Distance, LevenshteinAutomatonBuilder, SINK_STATE};
use tantivy_query_grammar::{Delimiter, Occur, UserInputAst, UserInputLeaf, UserInputLiteral};

use super::super::data_structures::cow_btree::{StrRange, StrTree};
use super::docs::{Doc, Docs};
use super::paged::PAGE;
use super::postings::{Positions, PostingList};
use super::{PHONETIC, STEM, TextIndex, key_of, redisearch_syntax};

/// `(doc, score)`, sorted by doc, each doc once.
pub type Hits = Vec<(u64, f64)>;

/// One column of the label being searched, with the attribute it indexes.
pub struct Column<'a> {
    pub attr: &'a ArcStr,
    pub index: &'a TextIndex,
}

/// Columns of the label, a bit each: it has at most [`super::MAX_TEXT_FIELDS`].
type Fields = u128;

/// Entries of a dictionary: a word and its kind ([`super::dictionary_entry`]).
type Terms = Vec<(String, u64)>;

/// Run RediSearch query `query` over `columns`: the entities it matches and their scores, in no
/// particular order.
///
/// # Errors
/// A query that does not parse, or uses what this index does not support.
pub fn search(
    columns: &[Column<'_>],
    query: &str,
) -> Result<Hits, String> {
    redisearch_syntax::to_ast(query)?.map_or_else(|| Ok(Vec::new()), |ast| evaluate(columns, &ast))
}

/// Run Lucene query `lucene` over `columns`.
///
/// # Errors
/// A query that does not parse, or uses what this index does not support.
pub fn search_lucene(
    columns: &[Column<'_>],
    lucene: &str,
) -> Result<Hits, String> {
    let ast = tantivy_query_grammar::parse_query(lucene)
        .map_err(|_| format!("Syntax error: cannot parse '{lucene}'"))?;
    evaluate(columns, &ast)
}

fn evaluate(
    columns: &[Column<'_>],
    ast: &UserInputAst,
) -> Result<Hits, String> {
    if columns.is_empty() {
        return Ok(Vec::new());
    }
    let eval = Eval::new(columns);
    let mut hits = eval.ast(ast)?.unwrap_or_default();
    if let [only] = columns {
        let mut docs = DocReader::new(only.index.docs());
        for (doc, _) in &mut hits {
            *doc = docs.get(*doc).entity;
        }
    }
    Ok(hits)
}

/// BM25's constants, `float`s in RediSearch, so that scores come out the same.
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// The score a term gives a doc, by the term's frequency there and the doc's length.
#[derive(Clone, Copy)]
struct Score {
    idf: f64,
    avg_len: f64,
}

#[allow(
    clippy::suboptimal_flops,
    clippy::imprecise_flops,
    reason = "computed as RediSearch computes it, so that scores are the same"
)]
impl Score {
    /// The score of a term `df` of `docs` docs hold.
    fn new(
        docs: f64,
        df: f64,
        avg_len: f64,
    ) -> Self {
        Self {
            idf: (1.0 + (docs - df + 0.5) / (df + 0.5)).ln(),
            avg_len,
        }
    }

    fn of(
        self,
        freq: u32,
        len: u32,
    ) -> f64 {
        let freq = f64::from(freq);
        let norm = f64::from(1.0 - B) + f64::from(B * len as f32) / self.avg_len;
        self.idf * freq * f64::from(K1 + 1.0) / (freq + f64::from(K1) * norm)
    }
}

/// Reads docs of one column in order, from page to page.
struct DocReader<'a> {
    docs: &'a Docs,
    number: u64,
    page: Option<&'a [Doc; PAGE]>,
}

impl<'a> DocReader<'a> {
    fn new(docs: &'a Docs) -> Self {
        Self {
            docs,
            number: 0,
            page: docs.page(0),
        }
    }

    /// Doc `id`, all zeros if it is dead.
    fn get(
        &mut self,
        id: u64,
    ) -> Doc {
        let number = id / PAGE as u64;
        if number != self.number {
            self.number = number;
            self.page = self.docs.page(id);
        }
        self.page
            .map_or_else(Doc::default, |page| page[id as usize % PAGE])
    }
}

/// A term with this many times more postings than there are docs to look at is sought at those docs
/// rather than read whole.
const PROBE_RATIO: usize = 8;

/// [`PROBE_RATIO`] over several fields, where reading a posting costs more: its entity has to be
/// put in order, and the lengths of its other fields looked up.
const PROBE_RATIO_OF_FIELDS: usize = 4;

/// A term's hits by entity, with the fields each was found in.
type EntityHits = Rc<Vec<(u64, f64, Fields)>>;

struct Eval<'q, 'c> {
    columns: &'q [Column<'c>],
    /// The docs there are.
    docs: u64,
    avg_len: f64,
    /// [`Self::entity_hits`] by term: a query may name one several times.
    entity_hits: RefCell<HashMap<String, EntityHits>>,
    /// [`Self::entities_with`] by term.
    entities_with: RefCell<HashMap<String, usize>>,
}

impl<'q, 'c> Eval<'q, 'c> {
    fn new(columns: &'q [Column<'c>]) -> Self {
        // An entity counts once however many of the fields it has. Which have only some is not
        // known without reading them all, so this takes the field most have.
        let docs = columns.iter().map(|c| c.index.docs().live()).max();
        let docs = docs.unwrap_or(0);
        let total: u64 = columns.iter().map(|c| c.index.docs().total_len()).sum();
        Self {
            columns,
            docs,
            avg_len: total as f64 / docs.max(1) as f64,
            entity_hits: RefCell::default(),
            entities_with: RefCell::default(),
        }
    }

    /// The column, when it is the only one: hits are then by its doc numbers.
    const fn only(&self) -> Option<&'c TextIndex> {
        match self.columns {
            [only] => Some(only.index),
            _ => None,
        }
    }

    /// The score of a term `df` docs hold. `df` counts dead docs not yet cleaned away, so it can
    /// be past the docs there are, which RediSearch caps the same way.
    fn score(
        &self,
        df: usize,
    ) -> Score {
        let df = df as f64;
        Score::new((self.docs as f64).max(df), df, self.avg_len)
    }

    /// `None` when the sub-query constrains nothing (it was only stop words), so its clause
    /// drops it, as RediSearch drops stop words from a query.
    fn ast(
        &self,
        ast: &UserInputAst,
    ) -> Result<Option<Hits>, String> {
        match ast {
            UserInputAst::Clause(clauses) => self.clause(clauses),
            UserInputAst::Boost(inner, boost) => Ok(self.ast(inner)?.map(|mut hits| {
                for (_, s) in &mut hits {
                    *s *= boost.0;
                }
                hits
            })),
            UserInputAst::Leaf(leaf) => match &**leaf {
                UserInputLeaf::Literal(lit) => Ok(self.literal(lit)),
                UserInputLeaf::All => Ok(Some(self.all())),
                _ => Err("Syntax error: only text queries are supported".into()),
            },
        }
    }

    fn clause(
        &self,
        clauses: &[(Option<Occur>, UserInputAst)],
    ) -> Result<Option<Hits>, String> {
        let (mut must, mut should, mut not) = (Vec::new(), Vec::new(), Vec::new());
        // One-term children, read last: a frequent term is then probed at the docs the rest left,
        // not read whole.
        let (mut must_terms, mut should_terms, mut not_terms) =
            (Vec::new(), Vec::new(), Vec::new());
        for (occur, sub) in clauses {
            let occur = occur.unwrap_or(Occur::Should);
            if let Some(t) = self.term_child(sub) {
                match occur {
                    Occur::Must => must_terms.push(t),
                    Occur::Should => should_terms.push(t),
                    Occur::MustNot => not_terms.push(t),
                }
                continue;
            }
            let Some(hits) = self.ast(sub)? else {
                continue;
            };
            match occur {
                Occur::Must => must.push(hits),
                Occur::Should => should.push(hits),
                Occur::MustNot => not.push(hits),
            }
        }
        let no_must = must.is_empty() && must_terms.is_empty();
        let no_should = should.is_empty() && should_terms.is_empty();
        if no_must && no_should && not.is_empty() && not_terms.is_empty() {
            return Ok(None);
        }
        let mut base = if no_must && no_should {
            // Only negations, which score nothing.
            let mut all = self.all();
            for (_, score) in &mut all {
                *score = 0.0;
            }
            all
        } else if no_must {
            should.extend(should_terms.iter().map(|t| self.term_hits(t)));
            union_all(should)
        } else {
            must.sort_by_key(Vec::len);
            must_terms.sort_by_key(|t| t.size);
            let terms_hold = must.is_empty().then(|| self.in_all(&must_terms)).flatten();
            let mut terms = must_terms.into_iter().peekable();
            // Start from the smallest: a materialized child, or a term that holds fewer.
            let mut base = match (must.first(), terms.peek()) {
                (Some(m), Some(t)) if t.size >= m.len() => None,
                (_, Some(_)) => terms.next().map(|t| {
                    terms_hold
                        .as_ref()
                        .map_or_else(|| self.term_hits(&t), |held| self.term_among(&t, held))
                }),
                _ => None,
            };
            for m in must {
                base = Some(match base {
                    None => m,
                    Some(b) => intersect(&b, &m),
                });
            }
            let mut base = base.expect("a must child");
            for t in terms {
                let h = self.term_at(&t, &base);
                base = intersect(&base, &h);
            }
            for s in &should {
                add_scores(&mut base, s);
            }
            for t in &should_terms {
                let h = self.term_at(t, &base);
                add_scores(&mut base, &h);
            }
            base
        };
        for n in &not {
            base = difference(&base, n);
        }
        for t in &not_terms {
            base = difference(&base, &self.term_at(t, &base));
        }
        Ok(Some(base))
    }

    /// The entities all of `terms` hold, unscored, so that only they are: scoring an entity takes
    /// its lengths in every field and the term's entities over all of them. `None` over one field,
    /// where a score is cheap, or for one term.
    fn in_all(
        &self,
        terms: &[TermChild],
    ) -> Option<Hits> {
        let [first, others @ ..] = terms else {
            return None;
        };
        if self.only().is_some() || others.is_empty() {
            return None;
        }
        let mut held = self.term_entities(first);
        for t in others {
            if held.is_empty() {
                break;
            }
            if t.size > held.len() * PROBE_RATIO_OF_FIELDS {
                let mut found: Vec<(u64, u32)> = held.iter().map(|&e| (e, 0)).collect();
                for key in &t.keys {
                    for c in self.columns_of(t.fields) {
                        seek_entities(c.index, key, &mut found, |(_, n), _| *n = 1);
                    }
                }
                held = found.iter().filter(|e| e.1 > 0).map(|e| e.0).collect();
            } else {
                let found = self.term_entities(t);
                held.retain(|e| found.binary_search(e).is_ok());
            }
        }
        Some(held.into_iter().map(|e| (e, 0.0)).collect())
    }

    /// The entities holding term child `t`, in order.
    fn term_entities(
        &self,
        t: &TermChild,
    ) -> Vec<u64> {
        let mut out = Vec::with_capacity(t.size);
        for key in &t.keys {
            for c in self.columns_of(t.fields) {
                live_entities(c.index, key, &mut out);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Term child `t`'s hits among `held`'s docs.
    fn term_among(
        &self,
        t: &TermChild,
        held: &Hits,
    ) -> Hits {
        let mut hits = self.term_at(t, held);
        let mut held = held.iter().map(|&(doc, _)| doc).peekable();
        hits.retain(|&(doc, _)| {
            while held.next_if(|&h| h < doc).is_some() {}
            held.peek() == Some(&doc)
        });
        hits
    }

    /// `ast` as a one-term child: a literal of one token, neither a prefix nor fuzzy, with the keys
    /// it reads (its expansion, or only itself when quoted) and how many postings they hold.
    fn term_child(
        &self,
        ast: &UserInputAst,
    ) -> Option<TermChild> {
        let UserInputAst::Leaf(leaf) = ast else {
            return None;
        };
        let UserInputLeaf::Literal(lit) = &**leaf else {
            return None;
        };
        if prefix_of(lit).is_some() || fuzzy_of(lit).is_some() {
            return None;
        }
        let fields = self.fields(lit.field_name.as_ref());
        if fields == 0 {
            return None;
        }
        let mut tokens = self.columns[0].index.config().analyzer.tokens(&lit.phrase);
        if tokens.len() != 1 {
            return None;
        }
        let token = tokens.pop().expect("one token");
        let keys = if lit.delimiter == Delimiter::DoubleQuotes {
            vec![token]
        } else {
            self.expansion(fields, &token)
        };
        let size = keys.iter().map(|k| self.size(fields, k)).sum();
        Some(TermChild { fields, keys, size })
    }

    /// Every hit of term child `t`.
    fn term_hits(
        &self,
        t: &TermChild,
    ) -> Hits {
        self.keys(t.fields, &t.keys)
    }

    /// Term child `t`'s hits among `base`'s docs, or beyond them ([`Self::key_at`]).
    fn term_at(
        &self,
        t: &TermChild,
        base: &Hits,
    ) -> Hits {
        if base.is_empty() {
            return Vec::new();
        }
        union_all(
            t.keys
                .iter()
                .map(|key| self.key_at(t.fields, key, base))
                .collect(),
        )
    }

    /// The docs of `base` holding term `key` in `fields`, or beyond them: when the term has many
    /// more postings than `base` has docs (a frequent term beside a rare one), they are sought at
    /// `base`'s docs, as RediSearch's intersection skips through the longer list, and read whole
    /// otherwise.
    fn key_at(
        &self,
        fields: Fields,
        key: &str,
        base: &Hits,
    ) -> Hits {
        let size = self.size(fields, key);
        match self.only() {
            Some(index) if size > base.len() * PROBE_RATIO => self.doc_hits_at(index, key, base),
            None if size > base.len() * PROBE_RATIO_OF_FIELDS => {
                self.entity_hits_at(fields, key, base.iter().map(|&(entity, _)| entity))
            }
            _ => self.key(fields, key),
        }
    }

    /// The columns `field` names: all of them for `None`.
    fn fields(
        &self,
        field: Option<&String>,
    ) -> Fields {
        self.columns
            .iter()
            .enumerate()
            .filter(|(_, c)| field.is_none_or(|f| c.attr.as_str() == f))
            .fold(0, |fields, (i, _)| fields | 1 << i)
    }

    fn columns_of(
        &self,
        fields: Fields,
    ) -> impl Iterator<Item = &Column<'c>> {
        self.columns
            .iter()
            .enumerate()
            .filter(move |(i, _)| fields & 1 << i != 0)
            .map(|(_, c)| c)
    }

    fn literal(
        &self,
        lit: &UserInputLiteral,
    ) -> Option<Hits> {
        let fields = self.fields(lit.field_name.as_ref());
        if fields == 0 {
            return Some(Vec::new());
        }
        if let Some(prefix) = prefix_of(lit) {
            let prefix = prefix.to_lowercase();
            if prefix.is_empty() {
                return Some(self.all());
            }
            let mut terms = Vec::new();
            for c in self.columns_of(fields) {
                prefix_terms(c.index, &prefix, &mut terms);
            }
            return Some(self.first_of(fields, terms));
        }
        if let Some((term, distance)) = fuzzy_of(lit) {
            let mut terms = Vec::new();
            for c in self.columns_of(fields) {
                fuzzy_terms(c.index, &term.to_lowercase(), distance, &mut terms);
            }
            return Some(self.first_of(fields, terms));
        }
        let tokens = self.columns[0].index.config().analyzer.tokens(&lit.phrase);
        if tokens.is_empty() {
            return None;
        }
        if lit.delimiter == Delimiter::DoubleQuotes {
            if tokens.len() == 1 {
                return Some(self.keys(fields, &tokens));
            }
            return Some(self.phrase(fields, &tokens));
        }
        tokens
            .iter()
            .map(|token| self.keys(fields, &self.expansion(fields, token)))
            .reduce(|a, b| intersect(&a, &b))
    }

    /// The keys a query term expands to, in the order RediSearch's default expander adds them
    /// (`DefaultExpander`): itself, on a phonetic column its codes, then `+stem` always and the
    /// stem when it differs.
    fn expansion(
        &self,
        fields: Fields,
        token: &str,
    ) -> Vec<String> {
        let analyzer = &self.columns[0].index.config().analyzer;
        let mut keys = vec![token.to_owned()];
        if self.columns_of(fields).any(|c| c.index.config().phonetic) {
            for code in analyzer.phonetic_codes(token) {
                keys.push(format!("{PHONETIC}{code}"));
            }
        }
        if let Some(stem) = analyzer.stem_raw(token) {
            keys.push(format!("{STEM}{stem}"));
            if stem != token {
                keys.push(stem);
            }
        }
        keys
    }

    /// How many postings term `key` has in `fields`.
    fn size(
        &self,
        fields: Fields,
        key: &str,
    ) -> usize {
        self.columns_of(fields)
            .map(|c| c.index.postings_len(key))
            .sum()
    }

    /// The docs holding any of `keys` in `fields`, the scores of those they hold summed.
    fn keys(
        &self,
        fields: Fields,
        keys: &[String],
    ) -> Hits {
        union_all(keys.iter().map(|key| self.key(fields, key)).collect())
    }

    /// The docs holding any of the dictionary's `terms` in `fields`, each scored as the first, in
    /// the dictionary's order, that it holds ([`union_first`]). Each field's terms are in order.
    fn first_of(
        &self,
        fields: Fields,
        mut terms: Terms,
    ) -> Hits {
        if fields.count_ones() > 1 {
            terms.sort_unstable();
            terms.dedup();
        }
        let keys = terms.iter().map(|(word, kind)| key_of(word, *kind));
        let Some(index) = self.only() else {
            return union_first(keys.map(|key| self.key(fields, &key)).collect());
        };
        let keys: Vec<String> = keys.collect();
        let mut lists = Vec::with_capacity(keys.len());
        index.read_each(&keys, |key, list, len| {
            lists.push(self.hits_in(index, key, list, len));
        });
        union_first(lists)
    }

    /// The docs holding term `key` in `fields`.
    fn key(
        &self,
        fields: Fields,
        key: &str,
    ) -> Hits {
        if let Some(index) = self.only() {
            return self.doc_hits(index, key);
        }
        // A title's few postings, say, beside the many of the text: read those and look the rest
        // up by entity.
        let few = self.size(fields, key);
        if few * PROBE_RATIO_OF_FIELDS < self.size(Fields::MAX, key) {
            let mut entities = Vec::with_capacity(few);
            for c in self.columns_of(fields) {
                live_entities(c.index, key, &mut entities);
            }
            entities.sort_unstable();
            entities.dedup();
            return self.entity_hits_at(fields, key, entities.into_iter());
        }
        self.entity_hits(key)
            .iter()
            .filter(|(.., found)| found & fields != 0)
            .map(|&(entity, score, _)| (entity, score))
            .collect()
    }

    /// The docs of the only column holding term `key`.
    fn doc_hits(
        &self,
        index: &TextIndex,
        key: &str,
    ) -> Hits {
        index
            .read_postings(key, |list, len| self.hits_in(index, key, list, len))
            .unwrap_or_default()
    }

    /// [`Self::doc_hits`] from the term's `list`, of length `len`.
    fn hits_in(
        &self,
        index: &TextIndex,
        key: &str,
        list: &PostingList,
        len: usize,
    ) -> Hits {
        let (score, weight) = (self.score(len), index.config().weight_of(key));
        let mut docs = DocReader::new(index.docs());
        let mut out = Vec::with_capacity(len);
        list.for_each_leaf(|leaf| {
            leaf.for_each(|id, freq| {
                let len = docs.get(id).len;
                if len != 0 {
                    out.push((id, score.of(freq.saturating_mul(weight), len)));
                }
            });
        });
        out
    }

    /// [`Self::doc_hits`] among the docs of `base` only, which are sought in the list.
    fn doc_hits_at(
        &self,
        index: &TextIndex,
        key: &str,
        base: &Hits,
    ) -> Hits {
        let Some(list) = index.postings(key) else {
            return Vec::new();
        };
        let (score, weight) = (self.score(list.len()), index.config().weight_of(key));
        let mut docs = DocReader::new(index.docs());
        let mut seeker = list.seeker();
        base.iter()
            .filter_map(|&(id, _)| {
                let (leaf, at) = seeker.seek(id)?;
                // A doc of `base` is alive.
                let freq = leaf.freq(at).saturating_mul(weight);
                Some((id, score.of(freq, docs.get(id).len)))
            })
            .collect()
    }

    /// The entities holding term `key` in any column, and in which.
    fn entity_hits(
        &self,
        key: &str,
    ) -> EntityHits {
        if let Some(hits) = self.entity_hits.borrow().get(key) {
            return Rc::clone(hits);
        }
        let longest = self.longest(key);
        let mut dead = 0;
        // `(entity, frequency, length in this field, fields)`
        let mut found: Vec<(u64, u32, u32, Fields)> =
            Vec::with_capacity(self.size(Fields::MAX, key));
        for (i, c) in self.columns.iter().enumerate() {
            let weight = c.index.config().weight_of(key);
            let mut docs = DocReader::new(c.index.docs());
            let mut alive = 0;
            let len = c.index.read_postings(key, |list, len| {
                list.for_each_leaf(|leaf| {
                    leaf.for_each(|id, freq| {
                        let doc = docs.get(id);
                        if doc.len != 0 {
                            found.push((doc.entity, freq.saturating_mul(weight), doc.len, 1 << i));
                            alive += 1;
                        }
                    });
                });
                len
            });
            if longest == Some(i) {
                dead = len.map_or(0, |len| len - alive);
            }
        }
        // Entities are mostly written in order: runs this merges.
        found.sort_by_key(|&(entity, ..)| entity);
        found.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 = a.1.saturating_add(b.1);
                a.2 = a.2.saturating_add(b.2);
                a.3 |= b.3;
            }
            same
        });
        // As `entities_with` counts them, so that a term scores the same however it is read.
        let score = self.score(found.len() + dead);
        let hits: EntityHits = Rc::new(
            found
                .into_iter()
                .map(|(entity, freq, len, fields)| {
                    let len = len.saturating_add(self.entity_len(entity, !fields));
                    (entity, score.of(freq, len), fields)
                })
                .collect(),
        );
        self.entity_hits
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&hits));
        hits
    }

    /// The column with the most postings of term `key`.
    fn longest(
        &self,
        key: &str,
    ) -> Option<usize> {
        (0..self.columns.len())
            .map(|i| (self.columns[i].index.postings_len(key), i))
            .filter(|&(len, _)| len > 0)
            .max()
            .map(|(_, i)| i)
    }

    /// How many entities hold term `key` in any column, without reading its longest list: that
    /// one's length, dead docs and all as for a single column, and the entities of the others that
    /// are not in it.
    fn entities_with(
        &self,
        key: &str,
    ) -> usize {
        if let Some(&n) = self.entities_with.borrow().get(key) {
            return n;
        }
        let n = self.longest(key).map_or(0, |longest| {
            let mut others = Vec::new();
            let mut lists = 0;
            for (_, c) in (0..).zip(self.columns).filter(|&(i, _)| i != longest) {
                let before = others.len();
                live_entities(c.index, key, &mut others);
                lists += usize::from(others.len() > before);
            }
            // One field names an entity once.
            if lists > 1 {
                others.sort_unstable();
                others.dedup();
            }
            if others.is_empty() {
                return self.size(1 << longest, key);
            }
            let others_len = others.len();
            let mut others: Vec<(u64, u32)> = others.into_iter().map(|e| (e, 0)).collect();
            let mut in_both = 0;
            seek_entities(self.columns[longest].index, key, &mut others, |_, _| {
                in_both += 1;
            });
            self.size(1 << longest, key) + others_len - in_both
        });
        self.entities_with.borrow_mut().insert(key.to_owned(), n);
        n
    }

    /// [`Self::key`] among `entities` only, which ascend: they are sought in the term's lists. The
    /// fields asked for come first, and the others are looked at only for what was found there.
    fn entity_hits_at(
        &self,
        fields: Fields,
        key: &str,
        entities: impl Iterator<Item = u64>,
    ) -> Hits {
        let mut found: Vec<(u64, u32)> = entities.map(|entity| (entity, 0)).collect();
        for fields in [fields, !fields] {
            for c in self.columns_of(fields) {
                let weight = c.index.config().weight_of(key);
                seek_entities(c.index, key, &mut found, |(_, sum), freq| {
                    *sum = sum.saturating_add(freq.saturating_mul(weight));
                });
            }
            found.retain(|&(_, freq)| freq > 0);
            if found.is_empty() {
                return Vec::new();
            }
        }
        let score = self.score(self.entities_with(key));
        found
            .into_iter()
            .map(|(entity, freq)| {
                let len = self.entity_len(entity, Fields::MAX);
                (entity, score.of(freq, len))
            })
            .collect()
    }

    /// The length of `entity`'s texts in `fields`.
    fn entity_len(
        &self,
        entity: u64,
        fields: Fields,
    ) -> u32 {
        self.columns_of(fields)
            .filter_map(|c| c.index.docs().of(entity))
            .fold(0, |len, (_, doc)| len.saturating_add(doc.len))
    }

    /// Docs holding `tokens` adjacent and in order in one of `fields`.
    fn phrase(
        &self,
        fields: Fields,
        tokens: &[String],
    ) -> Hits {
        if let Some(index) = self.only() {
            let scores: Vec<Score> = tokens
                .iter()
                .map(|t| self.score(self.size(fields, t)))
                .collect();
            let weight = index.config().weight_of("");
            let mut hits = Vec::new();
            phrase_docs(index, tokens, |id, doc, freqs| {
                let of = |(s, f): (&Score, &u32)| s.of(f.saturating_mul(weight), doc.len);
                hits.push((id, scores.iter().zip(freqs).map(of).sum()));
            });
            return hits;
        }
        let mut hits = Vec::new();
        for c in self.columns_of(fields) {
            phrase_docs(c.index, tokens, |_, doc, _| hits.push((doc.entity, 0.0)));
        }
        hits.sort_unstable_by_key(|&(entity, _)| entity);
        hits.dedup_by_key(|&mut (entity, _)| entity);
        if !hits.is_empty() {
            for t in tokens {
                let h = self.key_at(fields, t, &hits);
                add_scores(&mut hits, &h);
            }
        }
        hits
    }

    /// Every doc, scored as `*` is.
    fn all(&self) -> Hits {
        let score = Score {
            idf: 1.0,
            avg_len: self.avg_len,
        };
        let mut hits = Vec::with_capacity(self.docs as usize);
        if let Some(index) = self.only() {
            index
                .docs()
                .for_each(|id, doc| hits.push((id, score.of(1, doc.len))));
            return hits;
        }
        let mut docs: Vec<(u64, u32)> = Vec::with_capacity(self.docs as usize);
        for c in self.columns {
            c.index
                .docs()
                .for_each(|_, doc| docs.push((doc.entity, doc.len)));
        }
        docs.sort_by_key(|&(entity, _)| entity);
        docs.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 = a.1.saturating_add(b.1);
            }
            same
        });
        hits.extend(docs.into_iter().map(|(e, len)| (e, score.of(1, len))));
        hits
    }
}

/// A one-term child of a clause: the keys it reads, in which columns, and how many postings they
/// hold.
struct TermChild {
    fields: Fields,
    keys: Vec<String>,
    size: usize,
}

/// Add to `out` the entities whose live docs in `index` hold term `key`.
fn live_entities(
    index: &TextIndex,
    key: &str,
    out: &mut Vec<u64>,
) {
    let mut docs = DocReader::new(index.docs());
    index.read_postings(key, |list, len| {
        out.reserve(len);
        list.for_each_leaf(|leaf| {
            leaf.for_each(|id, _| {
                let doc = docs.get(id);
                if doc.len != 0 {
                    out.push(doc.entity);
                }
            });
        });
    });
}

/// Call `visit` with each of `entities` that holds term `key` in `index`, and the term's frequency
/// there.
fn seek_entities(
    index: &TextIndex,
    key: &str,
    entities: &mut [(u64, u32)],
    mut visit: impl FnMut(&mut (u64, u32), u32),
) {
    let Some(list) = index.postings(key) else {
        return;
    };
    // By doc number, which a list is ordered by: mostly the entities' order too.
    let mut docs: Vec<(u64, usize)> = entities
        .iter()
        .enumerate()
        .filter_map(|(at, &(entity, _))| Some((index.docs().number_of(entity)?, at)))
        .collect();
    docs.sort_by_key(|&(id, _)| id);
    let mut seeker = list.seeker();
    for (id, at) in docs {
        if let Some((leaf, slot)) = seeker.seek(id) {
            visit(&mut entities[at], leaf.freq(slot));
        }
    }
}

/// Call `visit` with each live doc of `index` holding `tokens` adjacent and in order, and how often
/// it holds each: the rarest token's docs, kept where the other tokens have them and then where
/// their positions follow one another.
fn phrase_docs(
    index: &TextIndex,
    tokens: &[String],
    mut visit: impl FnMut(u64, Doc, &[u32]),
) {
    let Some(lists) = tokens
        .iter()
        .map(|t| index.postings(t))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    // Rarest first.
    let mut order: Vec<usize> = (0..tokens.len()).collect();
    order.sort_by_key(|&i| lists[i].len());
    let (rarest, others) = order.split_first().expect("a phrase has tokens");
    let mut seekers: Vec<_> = lists.iter().map(|l| l.seeker()).collect();
    let mut docs = DocReader::new(index.docs());
    let mut freqs = vec![0; tokens.len()];
    let mut at: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
    let mut slots = Vec::with_capacity(tokens.len());
    let mut readers = vec![Positions::default(); tokens.len()];
    lists[*rarest].for_each_leaf(|leaf| {
        'docs: for i in 0..leaf.len() {
            let id = leaf.id(i);
            slots.clear();
            slots.push((*rarest, leaf, i));
            for &t in others {
                let Some((leaf, i)) = seekers[t].seek(id) else {
                    continue 'docs;
                };
                slots.push((t, leaf, i));
            }
            let doc = docs.get(id);
            if doc.len == 0 {
                continue;
            }
            for &(t, leaf, i) in &slots {
                freqs[t] = leaf.freq(i);
                readers[t].read(&leaf, i, &mut at[t]);
            }
            let adjacent = at[0].iter().any(|&p| {
                at.iter()
                    .zip(p..)
                    .skip(1)
                    .all(|(next, want)| next.binary_search(&want).is_ok())
            });
            if adjacent {
                visit(id, doc, &freqs);
            }
        }
    });
}

/// Add the dictionary's entries of tokens starting with `prefix` to `out`.
fn prefix_terms(
    index: &TextIndex,
    prefix: &str,
    out: &mut Terms,
) {
    let mut cur = dictionary_from(index, prefix);
    while let Some(kind) = cur.next() {
        let word = cur.current_key();
        if !word.starts_with(prefix.as_bytes()) {
            break;
        }
        if kind == 0
            && let Ok(word) = std::str::from_utf8(word)
        {
            out.push((word.to_owned(), kind));
        }
    }
}

/// `index`'s dictionary from `word` on.
fn dictionary_from(
    index: &TextIndex,
    word: &str,
) -> StrRange {
    index
        .dictionary()
        .range(&Bound::Included(ArcStr::from(word)), Bound::Unbounded)
}

/// The prefix of a prefix literal: `"ab"*` is the grammar's prefix, and a bare `ab*`, which it
/// reads as a wildcard term, is a prefix too when its one `*` ends it.
fn prefix_of(lit: &UserInputLiteral) -> Option<&str> {
    if lit.prefix {
        return Some(&lit.phrase);
    }
    (lit.delimiter == Delimiter::None
        && lit.phrase.ends_with('*')
        && lit.phrase.matches('*').count() == 1)
        .then(|| lit.phrase.trim_end_matches('*'))
}

/// The term and distance of a fuzzy literal. Tantivy's grammar parses slop only after a quoted
/// literal, so the converter writes `%ab%` as `"ab"~1`: one quoted word with a slop is fuzzy (a
/// phrase of several words with a slop stays a phrase). A bare `ab~1` the grammar keeps as one
/// word, `~1` and all; that reads as fuzzy too.
fn fuzzy_of(lit: &UserInputLiteral) -> Option<(&str, u32)> {
    match lit.delimiter {
        Delimiter::DoubleQuotes | Delimiter::SingleQuotes
            if lit.slop > 0 && !lit.phrase.trim().contains(char::is_whitespace) =>
        {
            Some((lit.phrase.trim(), lit.slop))
        }
        Delimiter::None => {
            let (term, distance) = lit.phrase.rsplit_once('~')?;
            let distance = distance.parse().ok()?;
            (!term.is_empty() && distance > 0).then_some((term, distance))
        }
        _ => None,
    }
}

/// Docs in both, scores summed.
fn intersect(
    a: &Hits,
    b: &Hits,
) -> Hits {
    let (mut i, mut j, mut out) = (0, 0, Vec::with_capacity(a.len().min(b.len())));
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push((a[i].0, a[i].1 + b[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// Docs in either, scores summed.
fn union(
    a: &Hits,
    b: &Hits,
) -> Hits {
    let (mut i, mut j, mut out) = (0, 0, Vec::with_capacity(a.len() + b.len()));
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push((a[i].0, a[i].1 + b[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Docs in any list, scores summed. Lists merge in pairs, round by round, so a doc is copied
/// once per round: `log2(lists)` times, not once per list.
fn union_all(lists: Vec<Hits>) -> Hits {
    let mut lists: Vec<Hits> = lists.into_iter().filter(|l| !l.is_empty()).collect();
    while lists.len() > 1 {
        let mut it = lists.into_iter();
        let mut next = Vec::with_capacity(it.len().div_ceil(2));
        while let Some(a) = it.next() {
            next.push(match it.next() {
                Some(b) => union(&a, &b),
                None => a,
            });
        }
        lists = next;
    }
    lists.pop().unwrap_or_default()
}

/// Docs in any list, each scored as the first list holding it: RediSearch's quick union (a
/// prefix's or a fuzzy term's, `quickExit`), whose result for a doc is the first of its terms, in
/// the order it expanded them, that holds the doc. Lists merge in adjacent pairs, the earlier on
/// the left, so the first stays first.
fn union_first(lists: Vec<Hits>) -> Hits {
    let mut lists: Vec<Hits> = lists.into_iter().filter(|l| !l.is_empty()).collect();
    if lists.len() > 2
        && let Some(hits) = union_first_by_bits(&lists)
    {
        return hits;
    }
    while lists.len() > 1 {
        let mut it = lists.into_iter();
        let mut next = Vec::with_capacity(it.len().div_ceil(2));
        while let Some(a) = it.next() {
            next.push(match it.next() {
                Some(b) => merge_first(&a, &b),
                None => a,
            });
        }
        lists = next;
    }
    lists.pop().unwrap_or_default()
}

/// [`union_first`] over a bitset of the docs, as Lucene unites the terms of a prefix: each doc is
/// handled twice however many lists there are, where merging handles it once a round. `None` where
/// the docs are too few for how far apart they are, and the bitset would cost more than the merge.
fn union_first_by_bits(lists: &[Hits]) -> Option<Hits> {
    /// Most words of the bitset for one hit.
    const WORDS_PER_HIT: u64 = 4;
    let hits: usize = lists.iter().map(Vec::len).sum();
    let first = lists.iter().map(|l| l[0].0).min()? / 64;
    let last = lists.iter().map(|l| l[l.len() - 1].0).max()? / 64;
    let words = last - first + 1;
    if words > WORDS_PER_HIT * hits as u64 {
        return None;
    }
    let at = |doc: u64| ((doc / 64 - first) as usize, 1u64 << (doc % 64));
    // Each word with how many docs come before it.
    let mut bits = vec![(0u64, 0usize); words as usize];
    for &(doc, _) in lists.iter().flatten() {
        let (word, bit) = at(doc);
        bits[word].0 |= bit;
    }
    let mut before = 0;
    for (word, rank) in &mut bits {
        *rank = before;
        before += word.count_ones() as usize;
    }
    // Last list first, so the first one's score stays.
    let mut out = vec![(0, 0.0); before];
    for &(doc, score) in lists.iter().rev().flatten() {
        let (word, bit) = at(doc);
        let (word, rank) = bits[word];
        out[rank + (word & (bit - 1)).count_ones() as usize] = (doc, score);
    }
    Some(out)
}

/// Docs in either, a doc in both keeping `a`'s score.
fn merge_first(
    a: &Hits,
    b: &Hits,
) -> Hits {
    let (mut i, mut j, mut out) = (0, 0, Vec::with_capacity(a.len() + b.len()));
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// `a`'s docs not in `b`.
fn difference(
    a: &Hits,
    b: &Hits,
) -> Hits {
    let mut j = 0;
    a.iter()
        .filter(|&&(d, _)| {
            while j < b.len() && b[j].0 < d {
                j += 1;
            }
            !(j < b.len() && b[j].0 == d)
        })
        .copied()
        .collect()
}

/// Add `b`'s scores to the docs of `a` it holds (an optional clause).
fn add_scores(
    a: &mut Hits,
    b: &Hits,
) {
    let mut j = 0;
    for (d, s) in a.iter_mut() {
        while j < b.len() && b[j].0 < *d {
            j += 1;
        }
        if j < b.len() && b[j].0 == *d {
            *s += b[j].1;
        }
    }
}

/// Add the dictionary terms of `index` within Levenshtein distance `max` of `target` to `out`.
fn fuzzy_terms(
    index: &TextIndex,
    target: &str,
    max: u32,
    out: &mut Terms,
) {
    if let Some(builder) = u8::try_from(max).ok().and_then(automaton_builder) {
        let from = out.len();
        let dfa = builder.build_dfa(target);
        let whole = Pattern {
            dfa: &dfa,
            start: "",
            gate: None,
        };
        let split = Split::of(target, max);
        let Some(split) = split else {
            return whole.walk(index.dictionary(), |term, kind, matched| {
                if matched {
                    out.push((term.to_owned(), kind));
                }
            });
        };
        split.walk(index, builder, &dfa, out);
        out[from..].sort_unstable();
        // Found from both ends.
        let mut kept = from;
        for i in from..out.len() {
            if i == from || out[i] != out[kept - 1] {
                out.swap(kept, i);
                kept += 1;
            }
        }
        out.truncate(kept);
    } else {
        let target: Vec<char> = target.chars().collect();
        let mut dead: Option<String> = None;
        for_each_dictionary_entry(index, |term, kind| {
            if dead.as_deref().is_some_and(|d| term.starts_with(d)) {
                return;
            }
            let within = distance_within(&target, term, max as usize);
            if redisearch_reports(&target, term, max as usize, &within) {
                out.push((term.to_owned(), kind));
            }
            dead = within
                .err()
                .flatten()
                .map(|k| term.chars().take(k).collect());
        });
    }
}

/// The Levenshtein automaton builder for distance `max` (no transpositions, as RediSearch counts),
/// built once: the larger distances take long to build. `None` past 2, where the DFA grows too
/// large to be worth it.
fn automaton_builder(max: u8) -> Option<&'static LevenshteinAutomatonBuilder> {
    static BUILDERS: [OnceLock<LevenshteinAutomatonBuilder>; 2] =
        [OnceLock::new(), OnceLock::new()];
    let slot = BUILDERS.get(usize::from(max).checked_sub(1)?)?;
    Some(slot.get_or_init(|| LevenshteinAutomatonBuilder::new(max, false)))
}

/// A fuzzy term cut in two: of at most `max` edits to the whole, few fall in one of the halves.
///
/// Within one edit of a term, a word has the term's first half or its second half as it is. So the
/// words are found in two short stretches: the dictionary's that start as the term does, and that
/// of the reversed words that end as it does (Mihov and Schulz, "Fast Approximate Search in Large
/// Dictionaries", 2004). Without it a walk has to try every character there is in the term's first
/// place. Within two edits, a word has at most one in the first half, or none in the second.
struct Split<'t> {
    start: &'t str,
    /// The second half, and the same without its last character, backwards.
    end: String,
    end_cut: String,
    /// The whole term, and the same without its last character, backwards.
    term: String,
    term_cut: String,
    max: u32,
}

impl<'t> Split<'t> {
    /// `None` for a term too short for its halves to narrow the search.
    fn of(
        target: &'t str,
        max: u32,
    ) -> Option<Self> {
        let chars: Vec<(usize, char)> = target.char_indices().collect();
        let n = chars.len();
        // Measured: a longer second half leaves the first too short to narrow anything.
        let second = if max == 1 { n / 2 } else { (2 * n).div_ceil(5) };
        if second < 2 {
            return None;
        }
        let (start, end) = target.split_at(chars[n - second].0);
        let cut = |s: &str| s.chars().rev().skip(1).collect();
        Some(Self {
            start,
            end: end.chars().rev().collect(),
            end_cut: cut(end),
            term: target.chars().rev().collect(),
            term_cut: cut(target),
            max,
        })
    }

    /// Add the entries of `index`'s dictionary that `dfa`, the whole term's automaton, reports to
    /// `out`, in no order, some twice.
    fn walk(
        &self,
        index: &TextIndex,
        builder: &LevenshteinAutomatonBuilder,
        dfa: &DFA,
        out: &mut Terms,
    ) {
        let one_edit = (self.max == 2)
            .then(|| automaton_builder(1))
            .flatten()
            .map(|one| one.build_dfa(self.start));
        let forward = Pattern {
            dfa,
            start: if one_edit.is_some() { "" } else { self.start },
            gate: one_edit.as_ref(),
        };
        forward.walk(index.dictionary(), |term, kind, matched| {
            if matched {
                out.push((term.to_owned(), kind));
            }
        });
        // A word reported for what it was before its last character is within `max` edits of the
        // target without its last: the second pattern's. (Within two edits RediSearch reports a
        // few more, three edits away, such as `rno` for `born`. Those are left out.)
        for (target, start) in [(&self.term, &self.end), (&self.term_cut, &self.end_cut)] {
            let backward = Pattern {
                dfa: &builder.build_dfa(target),
                start,
                gate: None,
            };
            backward.walk(index.endings(), |term, kind, matched| {
                if matched {
                    let term: String = term.chars().rev().collect();
                    if reports(dfa, &term) {
                        out.push((term, kind));
                    }
                }
            });
        }
    }
}

/// Whether `dfa` matches in `state`.
fn exact(
    dfa: &DFA,
    state: u32,
) -> bool {
    matches!(dfa.distance(state), Distance::Exact(_))
}

/// Whether a walk of the dictionary with `dfa` reports `term` ([`Pattern::walk`]).
fn reports(
    dfa: &DFA,
    term: &str,
) -> bool {
    let mut state = dfa.initial_state();
    let mut before_last = state;
    for (at, &b) in term.as_bytes().iter().enumerate() {
        if term.is_char_boundary(at) {
            before_last = state;
        }
        state = dfa.transition(state, b);
        if state == SINK_STATE {
            return false;
        }
    }
    exact(dfa, state) || exact(dfa, before_last)
}

/// What a walk of a dictionary looks for: words `dfa` reports, that start with `start`, and some
/// beginning of which `gate` matches.
struct Pattern<'a> {
    dfa: &'a DFA,
    start: &'a str,
    gate: Option<&'a DFA>,
}

/// The states of a [`Pattern`]'s `dfa` and `gate`.
type States = (u32, u32);

/// The gate's state once it has matched, or if there is none.
const OPEN: u32 = u32::MAX;

impl Pattern<'_> {
    fn initial(&self) -> States {
        let gate = self.gate.map_or(OPEN, |gate| {
            let state = gate.initial_state();
            if exact(gate, state) { OPEN } else { state }
        });
        (self.dfa.initial_state(), gate)
    }

    /// The states after byte `b`; [`SINK_STATE`] for the first if either automaton is there.
    fn step(
        &self,
        (state, open): States,
        b: u8,
    ) -> States {
        let state = self.dfa.transition(state, b);
        let Some(gate) = self.gate.filter(|_| open != OPEN) else {
            return (state, open);
        };
        match gate.transition(open, b) {
            SINK_STATE => (SINK_STATE, SINK_STATE),
            next if exact(gate, next) => (state, OPEN),
            next => (state, next),
        }
    }

    /// Call `visit` with each entry of `dictionary` the automaton is alive after, and whether it
    /// reports it. The dictionary is walked in order; at a term the automaton rejects partway, the
    /// walk seeks to the least string after it the automaton could still accept ([`Viable`]), so
    /// whole runs of terms it cannot accept are passed without being read: Lucene's automaton term
    /// walk.
    fn walk(
        &self,
        dictionary: &StrTree,
        mut visit: impl FnMut(&str, u64, bool),
    ) {
        let start = Bound::Included(ArcStr::from(self.start));
        let mut cur = dictionary.range(&start, Bound::Unbounded);
        let mut viable = Viable::default();
        // `after[i]`: the states after the last term's first `i` bytes, as far as they ran; a term
        // sharing a prefix with the last one resumes from there.
        let mut after = vec![self.initial()];
        let mut last: Vec<u8> = Vec::new();
        let mut bound = Vec::new();
        let mut entry = cur.next();
        while let Some(kind) = entry {
            let term = cur.current_key();
            if !term.starts_with(self.start.as_bytes()) {
                break;
            }
            let shared = last.iter().zip(term).take_while(|(a, b)| a == b).count();
            after.truncate((shared + 1).min(after.len()));
            let mut states = *after.last().expect("the initial states");
            if states.0 != SINK_STATE {
                for &b in &term[after.len() - 1..] {
                    states = self.step(states, b);
                    after.push(states);
                    if states.0 == SINK_STATE {
                        break;
                    }
                }
            }
            // Byte by byte: a term differs from the last in a few bytes, fewer than a copy call is
            // worth.
            last.truncate(shared);
            last.extend(term[shared..].iter().copied());
            // RediSearch's trie walk also reports a term the automaton matched just before its last
            // character, provided it is still alive after it (`FilterFunc` takes `matched` from the
            // state it steps from, and stops without reporting where the step dies).
            if states.0 != SINK_STATE {
                let last_char = term.iter().rposition(|&b| b & 0xC0 != 0x80).unwrap_or(0);
                if let Ok(term) = std::str::from_utf8(term) {
                    let matched = exact(self.dfa, states.0) || exact(self.dfa, after[last_char].0);
                    visit(term, kind, matched);
                }
                // A term the automaton is still alive after may be a prefix of terms it accepts.
                entry = cur.next();
                continue;
            }
            bound.clear();
            // The states before each byte read, up to the one that led to the sink.
            if !viable.next(self, term, &after[..after.len() - 1], &mut bound) {
                break;
            }
            cur.seek(&bound);
            entry = cur.next();
        }
    }
}

/// The bytes that keep an automaton alive, by state: a bit each, read off the automaton the first
/// time the walk asks about the state. It asks about few states, and about each many times.
#[derive(Default)]
struct Viable {
    dfa: Vec<Option<[u64; 4]>>,
    gate: Vec<Option<[u64; 4]>>,
}

/// The bytes that do not lead `state` of `dfa` to the sink, kept in `known`.
fn alive_bytes(
    known: &mut Vec<Option<[u64; 4]>>,
    dfa: &DFA,
    state: u32,
) -> [u64; 4] {
    let at = state as usize;
    if at >= known.len() {
        known.resize(at + 1, None);
    }
    *known[at].get_or_insert_with(|| {
        let mut bytes = [0; 4];
        for b in 0..=u8::MAX {
            let alive = dfa.transition(state, b) != SINK_STATE;
            bytes[usize::from(b / 64)] |= u64::from(alive) << (b % 64);
        }
        bytes
    })
}

impl Viable {
    /// The least byte from `from` on that does not lead `states` to the sink.
    fn byte_from(
        &mut self,
        pattern: &Pattern<'_>,
        (state, open): States,
        from: u8,
    ) -> Option<u8> {
        let mut bytes = alive_bytes(&mut self.dfa, pattern.dfa, state);
        if let Some(gate) = pattern.gate.filter(|_| open != OPEN) {
            let through = alive_bytes(&mut self.gate, gate, open);
            for (word, through) in bytes.iter_mut().zip(through) {
                *word &= through;
            }
        }
        let first = usize::from(from / 64);
        let mut seen = u64::MAX << (from % 64);
        for (i, word) in bytes.iter().enumerate().skip(first) {
            let word = word & seen;
            if word != 0 {
                return Some(i as u8 * 64 + word.trailing_zeros() as u8);
            }
            seen = u64::MAX;
        }
        None
    }

    /// Append to `out` the least byte string after every string starting with
    /// `term[..states.len()]`, which the automaton rejects, that the automaton has not ruled out;
    /// `false` if every string after `term` is ruled out. `states[i]` is the automaton's state
    /// after `term[..i]`.
    ///
    /// Byte `i = states.len() - 1` led to the sink; the next viable string takes a larger byte at
    /// `i` that does not, or failing that, at `i - 1`, and so on: a byte equal to the term's at a
    /// position leads to a subtree already exhausted. The automaton reads UTF-8, so it sinks on any
    /// byte no valid string continues with.
    fn next(
        &mut self,
        pattern: &Pattern<'_>,
        term: &[u8],
        states: &[States],
        out: &mut Vec<u8>,
    ) -> bool {
        for pos in (0..states.len()).rev() {
            let Some(from) = term[pos].checked_add(1) else {
                continue;
            };
            if let Some(b) = self.byte_from(pattern, states[pos], from) {
                out.extend(term[..pos].iter().copied());
                out.push(b);
                return true;
            }
        }
        false
    }
}

/// Call `visit` with each entry of `index`'s dictionary, in order.
fn for_each_dictionary_entry(
    index: &TextIndex,
    mut visit: impl FnMut(&str, u64),
) {
    let mut cur = dictionary_from(index, "");
    while let Some(kind) = cur.next() {
        if let Ok(word) = std::str::from_utf8(cur.current_key()) {
            visit(word, kind);
        }
    }
}

/// Whether RediSearch's trie walk reports `term` for fuzzy `target` within `max`, given
/// `within`, [`distance_within`] of the two: when it is within, or when some prefix of `target`
/// still is (the automaton is alive after `term`) and `term` without its last character is
/// within (the walk takes the match from the state it steps from).
fn redisearch_reports(
    target: &[char],
    term: &str,
    max: usize,
    within: &Result<(), Option<usize>>,
) -> bool {
    match within {
        Ok(()) => true,
        Err(Some(_)) => false,
        Err(None) => {
            let mut but_last = term.chars();
            but_last.next_back();
            distance_within(target, but_last.as_str(), max).is_ok()
        }
    }
}

/// Whether the Levenshtein distance from `candidate` to `target` is at most `max`. When it is
/// not, `Err(Some(k))` says the first `k` chars of `candidate` already rule out any string that
/// starts with them, and `Err(None)` that no prefix does on its own.
fn distance_within(
    target: &[char],
    candidate: &str,
    max: usize,
) -> Result<(), Option<usize>> {
    let mut prev: Vec<usize> = (0..=target.len()).collect();
    let mut cur = vec![0; target.len() + 1];
    for (i, c) in candidate.chars().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, &t) in target.iter().enumerate() {
            let cost = usize::from(c != t);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            row_min = row_min.min(cur[j + 1]);
        }
        std::mem::swap(&mut prev, &mut cur);
        if row_min > max {
            return Err(Some(i + 1));
        }
    }
    if prev[target.len()] <= max {
        Ok(())
    } else {
        Err(None)
    }
}

#[cfg(test)]
#[allow(
    clippy::suboptimal_flops,
    clippy::imprecise_flops,
    clippy::many_single_char_names,
    clippy::option_if_let_else,
    reason = "formulas and queries written as they read"
)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::super::{TextConfig, staged};
    use super::*;

    struct Fixture {
        attr: ArcStr,
        index: TextIndex,
    }

    impl Fixture {
        fn new(
            docs: &[(u64, &str)],
            phonetic: bool,
            nostem: bool,
        ) -> Self {
            let stop = [ArcStr::from("the"), ArcStr::from("of")];
            let mut index = TextIndex::new(Arc::new(TextConfig::new(
                None,
                Some(&stop),
                None,
                Some(nostem),
                phonetic,
            )));
            for &(id, t) in docs {
                index.add_encoded(&staged(t, id));
            }
            Self {
                attr: ArcStr::from("text"),
                index,
            }
        }

        fn ids(
            &self,
            q: &str,
        ) -> Vec<u64> {
            let cols = [Column {
                attr: &self.attr,
                index: &self.index,
            }];
            let mut ids: Vec<u64> = search(&cols, q)
                .unwrap()
                .into_iter()
                .map(|(d, _)| d)
                .collect();
            ids.sort_unstable();
            ids
        }

        fn scores(
            &self,
            q: &str,
        ) -> Hits {
            let cols = [Column {
                attr: &self.attr,
                index: &self.index,
            }];
            search(&cols, q).unwrap()
        }
    }

    fn corpus() -> Fixture {
        Fixture::new(
            &[
                (1, "hello world"),
                (2, "hello redis"),
                (3, "the world of graphs"),
                (4, "running runner runs"),
                (5, "world hello"),
            ],
            false,
            false,
        )
    }

    #[test]
    fn boolean_operators() {
        let f = corpus();
        assert_eq!(f.ids("hello"), [1, 2, 5]);
        assert_eq!(f.ids("hello world"), [1, 5]);
        assert_eq!(f.ids("hello|graphs"), [1, 2, 3, 5]);
        assert_eq!(f.ids("hello -redis"), [1, 5]);
        assert_eq!(f.ids("-hello"), [3, 4]);
        assert_eq!(f.ids("world ~redis"), [1, 3, 5]);
        assert_eq!(f.ids("*"), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn phrase_prefix_fuzzy_stem() {
        let f = corpus();
        assert_eq!(f.ids("\"hello world\""), [1]);
        assert_eq!(f.ids("hel*"), [1, 2, 5]);
        assert_eq!(f.ids("%helo%"), [1, 2, 5]);
        assert_eq!(f.ids("%wrd%"), Vec::<u64>::new());
        assert_eq!(f.ids("%%wrd%%"), [1, 3, 5]);
        assert_eq!(f.ids("run"), [4]);
        assert_eq!(f.ids("graph"), [3]);
        // only stop words: nothing
        assert_eq!(f.ids("the"), Vec::<u64>::new());
    }

    #[test]
    fn nostem_and_phonetic() {
        let f = Fixture::new(&[(1, "words")], false, true);
        assert_eq!(f.ids("words"), [1]);
        assert_eq!(f.ids("word"), Vec::<u64>::new());
        let f = Fixture::new(&[(1, "felix")], true, false);
        assert_eq!(f.ids("phelix"), [1]);
    }

    /// A term's score as the module docs define it.
    fn bm25(
        docs: f64,
        df: f64,
        freq: f64,
        len: f64,
        avg: f64,
    ) -> f64 {
        let idf = (1.0 + (docs - df + 0.5) / (df + 0.5)).ln();
        idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * len / avg))
    }

    fn assert_scores(
        got: &Hits,
        want: &[(u64, f64)],
        what: &str,
    ) {
        let mut got = got.clone();
        got.sort_by_key(|&(id, _)| id);
        assert_eq!(got.len(), want.len(), "{what}: {got:?} for {want:?}");
        for (g, w) in got.iter().zip(want) {
            // RediSearch's constants are floats, and ours with them.
            assert!(
                g.0 == w.0 && (g.1 - w.1).abs() < 1e-6,
                "{what}: {got:?} for {want:?}"
            );
        }
    }

    /// A term sums what it expands to, a stem weighs an occurrence as 1 at least and adds nothing
    /// to the length, a prefix scores a doc as its first term there, `*` by the length alone, a
    /// negation nothing, and distance does not matter.
    #[test]
    fn scores_like_bm25std() {
        let f = Fixture::new(
            &[
                (1, "rape x y z w raped"),
                (2, "rape"),
                (3, "raped"),
                (4, "rapid x rapture"),
                (5, "dog cat"),
                (6, "dog x x cat"),
            ],
            false,
            false,
        );
        let s = |df: u32, freq: u32, len: u32| {
            bm25(
                6.0,
                f64::from(df),
                f64::from(freq),
                f64::from(len),
                17.0 / 6.0,
            )
        };
        // `rape` and `+rape`, under which 1 and 3 are.
        let want = [(1, 2.0 * s(2, 1, 6)), (2, s(2, 1, 1)), (3, s(2, 1, 1))];
        assert_scores(&f.scores("rape"), &want, "rape");
        assert_scores(
            &f.scores("\"rape\""),
            &want[..2]
                .iter()
                .map(|&(i, _)| (i, s(2, 1, if i == 1 { 6 } else { 1 })))
                .collect::<Vec<_>>(),
            "quoted",
        );
        let want = [
            (1, s(2, 1, 6)),
            (2, s(2, 1, 1)),
            (3, s(2, 1, 1)),
            (4, s(1, 1, 3)),
        ];
        assert_scores(&f.scores("rap*"), &want, "rap*");
        let want = [(5, 2.0 * s(2, 1, 2)), (6, 2.0 * s(2, 1, 4))];
        assert_scores(&f.scores("dog cat"), &want, "dog cat");
        assert_scores(&f.scores("\"dog cat\""), &want[..1], "a phrase");
        assert_scores(&f.scores("-x"), &[(2, 0.0), (3, 0.0), (5, 0.0)], "-x");
        let len = |l: f64| 2.2 / (1.0 + 1.2 * (0.25 + 0.75 * l / (17.0 / 6.0)));
        let want: Vec<_> = [(1, 6.0), (2, 1.0), (3, 1.0), (4, 3.0), (5, 2.0), (6, 4.0)]
            .map(|(i, l)| (i, len(l)))
            .to_vec();
        assert_scores(&f.scores("*"), &want, "*");
    }

    /// Over two fields an entity is one doc: its frequencies and lengths add up, each field's
    /// weighted, and it counts once, whichever field the query names.
    #[test]
    fn fields_make_one_doc() {
        let column = |weight, docs: &[(u64, &str)]| {
            let mut index = TextIndex::new(Arc::new(TextConfig::new(
                None,
                None,
                Some(weight),
                None,
                false,
            )));
            // The other way round, so that doc numbers do not follow entities.
            for &(id, t) in docs.iter().rev() {
                index.add_encoded(&staged(t, id));
            }
            index
        };
        let title = column(3.0, &[(1, "apple"), (2, "pear"), (3, "plum")]);
        let body = column(
            1.0,
            &[(1, "apple pie"), (2, "apple tart tatin"), (3, "jam")],
        );
        let (t, b) = (ArcStr::from("title"), ArcStr::from("body"));
        let cols = [
            Column {
                attr: &t,
                index: &title,
            },
            Column {
                attr: &b,
                index: &body,
            },
        ];
        let s = |df, freq, len| bm25(3.0, df, freq, len, 15.0 / 3.0);
        let both = [(1, s(2.0, 4.0, 5.0)), (2, s(2.0, 1.0, 6.0))];
        assert_scores(&search(&cols, "\"apple\"").unwrap(), &both, "apple");
        assert_scores(
            &search(&cols, "@title:\"apple\"").unwrap(),
            &both[..1],
            "in the title",
        );
        assert_scores(
            &search(&cols, "@body:\"apple pie\"").unwrap(),
            &[(1, both[0].1 + s(1.0, 1.0, 5.0))],
            "a phrase",
        );
        let all: Vec<u64> = search(&cols, "*").unwrap().iter().map(|h| h.0).collect();
        assert_eq!(all, [1, 2, 3]);
    }

    /// The tree built straight from a query finds and scores what the tree tantivy's grammar reads
    /// from its Lucene text does, as long as no clause repeats another.
    #[test]
    fn the_tree_is_the_lucene_texts() {
        let column = |texts: &[&str]| {
            let mut index =
                TextIndex::new(Arc::new(TextConfig::new(None, None, None, None, false)));
            for (id, t) in (1..).zip(texts) {
                index.add_encoded(&staged(t, id));
            }
            index
        };
        let title = column(&["apple pie", "pear", "running plum", "apple", "kiwi tart"]);
        let body = column(&[
            "pear tart",
            "apple pie",
            "jam",
            "plum pear pie",
            "apples run",
        ]);
        let (t, b) = (ArcStr::from("title"), ArcStr::from("body"));
        let cols = [
            Column {
                attr: &t,
                index: &title,
            },
            Column {
                attr: &b,
                index: &body,
            },
        ];
        // No two units share a term.
        let units = [
            "apple",
            "\"pear tart\"",
            "pl*",
            "%jom%",
            "@title:running",
            "@body:(pie|kiwi)",
            "@title|body:kiwi",
            "@title:(@body:nowhere)",
            "un\\-known",
        ];
        let shapes: [fn(&str, &str, &str) -> String; 9] = [
            |x, _, _| x.to_owned(),
            |x, y, _| format!("{x} {y}"),
            |x, y, _| format!("{x}|{y}"),
            |x, y, _| format!("{x} -{y}"),
            |x, y, _| format!("{x} ~{y}"),
            |x, y, z| format!("{x} ({y}|{z})"),
            |x, y, z| format!("({x} {y})|{z}"),
            |x, y, z| format!("-({x}|{y}) {z}"),
            |x, y, z| format!("@body:({x} ({y} ~{z}))"),
        ];
        let sorted = |hits: Result<Hits, String>| {
            hits.map(|mut hits| {
                hits.sort_unstable_by_key(|&(entity, _)| entity);
                hits
            })
        };
        let (mut tried, mut found) = (0, 0);
        for (i, x) in units.iter().enumerate() {
            for (j, y) in units.iter().enumerate().filter(|&(j, _)| j != i) {
                for (_, z) in units.iter().enumerate().filter(|&(k, _)| k != i && k != j) {
                    for shape in shapes {
                        let query = shape(x, y, z);
                        let ours = sorted(search(&cols, &query));
                        let text = redisearch_syntax::to_lucene(&query).unwrap();
                        let theirs = sorted(
                            text.as_deref()
                                .map_or_else(|| Ok(Vec::new()), |text| search_lucene(&cols, text)),
                        );
                        assert_eq!(ours.is_ok(), theirs.is_ok(), "{query} as {text:?}");
                        if let (Ok(ours), Ok(theirs)) = (ours, theirs) {
                            assert_scores(&ours, &theirs, &query);
                            found += usize::from(!ours.is_empty());
                        }
                        tried += 1;
                    }
                }
            }
        }
        assert!(
            found * 4 > tried,
            "{found} of {tried} queries found something"
        );
    }

    /// A term scores the same, to the bit, sought at some docs as read whole, whichever fields are
    /// asked for.
    fn probes_as_it_reads(columns: &[Column<'_>]) {
        if columns.len() < 2 {
            return;
        }
        let eval = Eval::new(columns);
        for key in (0..128).map(|w| format!("w{w}")) {
            let hits = eval.entity_hits(&key);
            for fields in 1..1 << columns.len() {
                let whole: Hits = hits
                    .iter()
                    .filter(|h| h.2 & fields != 0)
                    .map(|h| (h.0, h.1))
                    .collect();
                assert_eq!(eval.key(fields, &key), whole, "{key} in {fields:b}");
                for every in [1, 3, 50] {
                    let sought = eval.entity_hits_at(fields, &key, (0..700).step_by(every));
                    let mut want = whole.clone();
                    want.retain(|h| h.0.is_multiple_of(every as u64));
                    assert_eq!(sought, want, "{key} in {fields:b} at every {every}");
                }
            }
        }
    }

    /// What a query finds, computed the slow way from the texts.
    fn naive(
        texts: &[BTreeMap<u64, String>],
        entity: u64,
        q: &str,
    ) -> bool {
        let (field, q) = q.strip_prefix('@').map_or((None, q), |rest| {
            let (f, rest) = rest.split_once(':').unwrap();
            (Some(usize::from(f == "b")), rest)
        });
        texts.iter().enumerate().any(|(i, texts)| {
            field.is_none_or(|f| f == i)
                && texts.get(&entity).is_some_and(|t| {
                    let words: Vec<&str> = t.split(' ').collect();
                    if let Some(phrase) = q.strip_prefix('"') {
                        let want: Vec<&str> = phrase.trim_end_matches('"').split(' ').collect();
                        words.windows(want.len()).any(|w| w == want)
                    } else if let Some(prefix) = q.strip_suffix('*') {
                        words.iter().any(|w| w.starts_with(prefix))
                    } else {
                        words.contains(&q)
                    }
                })
        })
    }

    /// Whatever is written, rewritten and deleted, every version finds what its texts hold, one
    /// column or two.
    #[test]
    fn finds_what_the_texts_hold() {
        let names = [ArcStr::from("a"), ArcStr::from("b")];
        for width in [1, 2] {
            let mut x = 0x9E37_79B9_7F4A_7C15_u64;
            let mut next = move |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) % n
            };
            let config = || Arc::new(TextConfig::new(None, None, None, Some(true), false));
            let mut cols: Vec<TextIndex> = (0..width).map(|_| TextIndex::new(config())).collect();
            let mut texts: Vec<BTreeMap<u64, String>> = vec![BTreeMap::new(); width];
            let mut held = Vec::new();
            for step in 0..6_000 {
                let (entity, c) = (next(700), next(width as u64) as usize);
                let old = texts[c].remove(&entity);
                if let Some(old) = old {
                    cols[c].remove_encoded(&staged(&old, entity));
                }
                // Grow, then shrink.
                if next(10) < if step < 4_000 { 9 } else { 3 } {
                    let text: Vec<String> = (0..=next(12))
                        .map(|_| {
                            let common = next(8);
                            format!("w{}", next(1 << common))
                        })
                        .collect();
                    let text = text.join(" ");
                    cols[c].add_encoded(&staged(&text, entity));
                    texts[c].insert(entity, text);
                }
                if step % 1_000 == 999 {
                    held.push((cols.clone(), texts.clone()));
                }
            }
            for (cols, texts) in &held {
                let columns: Vec<Column<'_>> = names
                    .iter()
                    .zip(cols)
                    .map(|(attr, index)| Column { attr, index })
                    .collect();
                let has = |e, q: &str| naive(texts, e, q);
                let any = |e: u64| texts.iter().any(|t| t.contains_key(&e));
                let check = |q: &str, want: &dyn Fn(u64) -> bool| {
                    let mut got: Vec<u64> = search(&columns, q)
                        .unwrap()
                        .into_iter()
                        .map(|h| h.0)
                        .collect();
                    got.sort_unstable();
                    let want: Vec<u64> = (0..700).filter(|&e| any(e) && want(e)).collect();
                    assert_eq!(got, want, "{q} over {width}");
                };
                probes_as_it_reads(&columns);
                for _ in 0..40 {
                    let mut w = || {
                        let common = next(8);
                        format!("w{}", next(1 << common))
                    };
                    let (a, b, c) = (w(), w(), w());
                    check(&a, &|e| has(e, &a));
                    check(&format!("{a} {b}"), &|e| has(e, &a) && has(e, &b));
                    check(&format!("{a}|{b}"), &|e| has(e, &a) || has(e, &b));
                    check(&format!("{a} -{b}"), &|e| has(e, &a) && !has(e, &b));
                    check(&format!("-{a}"), &|e| !has(e, &a));
                    check(&format!("({a}|{b}) {c}"), &|e| {
                        (has(e, &a) || has(e, &b)) && has(e, &c)
                    });
                    check(&format!("{a} ~{b}"), &|e| has(e, &a));
                    let phrase = format!("\"{a} {b}\"");
                    check(&phrase, &|e| has(e, &phrase));
                    let phrase = format!("\"{a} {a} {b}\"");
                    check(&phrase, &|e| has(e, &phrase));
                    let prefix = format!("{}*", &a[..2]);
                    check(&prefix, &|e| has(e, &prefix));
                    let field = format!("@a:{a}");
                    check(&field, &|e| has(e, &field));
                    check("*", &|_| true);
                }
            }
        }
    }

    /// The automaton walk finds exactly the dictionary terms within the distance, non-ASCII ones
    /// included.
    #[test]
    fn automaton_walk_matches_brute_force() {
        let mut col = TextIndex::new(Arc::new(TextConfig::new(
            None,
            None,
            None,
            Some(true),
            false,
        )));
        let alphabet: Vec<char> = "abcdzé中".chars().collect();
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let mut words = Vec::new();
        for _ in 0..3000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let len = 1 + (x % 6) as usize;
            words.push(
                (0..len)
                    .map(|i| alphabet[((x >> (8 * i)) % alphabet.len() as u64) as usize])
                    .collect::<String>(),
            );
        }
        col.add_encoded(&staged(&words.join(" "), 1));
        let mut dictionary = Vec::new();
        for_each_dictionary_entry(&col, |t, kind| dictionary.push((t.to_owned(), kind)));
        assert!(dictionary.len() > 1000);
        for target in ["abc", "zzzz", "é", "dabé", "中a", "a", "bbbbbb"] {
            let chars: Vec<char> = target.chars().collect();
            for max in 1..=3 {
                let mut got = Vec::new();
                fuzzy_terms(&col, target, max, &mut got);
                let want: Terms = dictionary
                    .iter()
                    .filter(|(t, _)| {
                        let max = max as usize;
                        let within = distance_within(&chars, t, max);
                        let cut = &chars[..chars.len() - 1];
                        redisearch_reports(&chars, t, max, &within)
                            // What a search from both ends leaves out ([`Split::walk`]).
                            && (max != 2
                                || Split::of(target, 2).is_none()
                                || within.is_ok()
                                || distance_within(cut, t, max).is_ok()
                                || got.contains(&((*t).clone(), 0)))
                    })
                    .cloned()
                    .collect();
                assert_eq!(got, want, "{target} within {max}");
            }
        }
    }

    /// A fuzzy term reaches stems as RediSearch's trie spells them, `+` counted as a character:
    /// `reports` is two edits from `+report`, the stem of `reporting`, which is three from it.
    #[test]
    fn fuzzy_reaches_stems() {
        let f = Fixture::new(&[(1, "reporting"), (2, "unrelated")], false, false);
        assert_eq!(f.ids("%%reports%%"), [1]);
        assert_eq!(f.ids("%reports%"), Vec::<u64>::new());
    }

    /// A term matches when it is within the distance, or the automaton is alive after it and it
    /// is within the distance without its last character, as RediSearch reports it (each case
    /// checked against it: `%%reports%%` finds `repose` by `repos`, `%%rnu%%` finds `running` by
    /// `+ru`, its stem `+run` cut short, and `%rnn%` and `%%wrd%%` find nothing).
    #[test]
    fn fuzzy_counts_a_term_cut_short_like_redisearch() {
        let f = Fixture::new(
            &[(1, "repose"), (2, "running"), (3, "abcdefgh")],
            false,
            false,
        );
        assert_eq!(f.ids("%%reports%%"), [1]);
        assert_eq!(f.ids("%%rnu%%"), [2]);
        assert_eq!(f.ids("%rnn%"), Vec::<u64>::new());
        assert_eq!(f.ids("%%runxyz%%"), Vec::<u64>::new());
        assert_eq!(f.ids("%reposes%"), [1]);
        // `+ru` is within 2 of `wrd`, but the automaton dies on `+run`'s `n`: not reported.
        assert_eq!(f.ids("%%wrd%%"), Vec::<u64>::new());
    }

    /// A frequent term beside a rare one is sought at the rare one's docs: the same hits and
    /// scores as reading both, for a clause, an optional child and a phrase.
    #[test]
    fn probing_a_frequent_term_matches_reading_it() {
        let docs: Vec<(u64, String)> = (0..2000)
            .map(|i| {
                let text = if i % 97 == 0 {
                    "common rare"
                } else {
                    "common filler"
                };
                (i, text.to_owned())
            })
            .collect();
        let refs: Vec<(u64, &str)> = docs.iter().map(|(i, t)| (*i, t.as_str())).collect();
        let f = Fixture::new(&refs, false, true);
        let cols = [Column {
            attr: &f.attr,
            index: &f.index,
        }];
        let score = |q: &str| -> std::collections::HashMap<u64, f64> {
            search(&cols, q).unwrap().into_iter().collect()
        };
        let (rare, common) = (score("rare"), score("common"));
        let want: Vec<(u64, f64)> = (0..2000)
            .filter(|i| i % 97 == 0)
            .map(|i| (i, rare[&i] + common[&i]))
            .collect();
        for q in ["rare common", "common rare"] {
            assert_eq!(search(&cols, q).unwrap(), want, "{q}");
        }
        let optional: Vec<(u64, f64)> = (0..2000)
            .filter(|i| i % 97 == 0)
            .map(|i| (i, rare[&i] + common[&i]))
            .collect();
        assert_eq!(search(&cols, "rare ~common").unwrap(), optional);
        let phrase: Vec<u64> = search(&cols, "\"common rare\"")
            .unwrap()
            .into_iter()
            .map(|(d, _)| d)
            .collect();
        assert_eq!(phrase, want.iter().map(|&(d, _)| d).collect::<Vec<_>>());
        assert_eq!(search(&cols, "\"rare common\"").unwrap(), []);
    }

    #[test]
    fn levenshtein() {
        let a: Vec<char> = "kitten".chars().collect();
        assert_eq!(distance_within(&a, "sitten", 1), Ok(()));
        assert!(distance_within(&a, "sitting", 2).is_err());
        assert_eq!(distance_within(&a, "sitting", 3), Ok(()));
        // `xy` is two edits from `kitten`'s start already, whatever follows.
        assert_eq!(distance_within(&a, "xyz", 1), Err(Some(2)));
    }
}
