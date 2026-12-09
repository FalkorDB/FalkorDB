//! Evaluating a fulltext query against a label's text columns.
//!
//! The query arrives in RediSearch syntax, is converted to Lucene syntax
//! ([`redisearch_syntax`](super::redisearch_syntax)), and parsed by tantivy's grammar into a
//! [`UserInputAst`]. This module evaluates that tree over the columns' postings. Every
//! sub-query yields [`Hits`], `(doc, score)` sorted by doc; clauses combine them by merging.
//!
//! # Scoring
//!
//! RediSearch's TFIDF, which FalkorDB sets as its default scorer (`ext/default.c`): a term
//! contributes `freq / maxTermFreq · idf` per doc, summed over the terms a doc matches, with
//! `freq` the weighted frequency and `maxTermFreq` the norm the postings hold
//! ([`super`]) and `idf = logb(1 + N / df)`: C's `logb`, the binary exponent, so `⌊log2⌋`
//! (`inverted_index_iterator.c`). `N` is one more than the docs indexed (RediSearch's doc table
//! size, which starts at 1), `df` the docs holding that term. A
//! prefix or fuzzy query is the union of the terms it expands to, each with its own idf, and
//! scores a doc as the first of them holding it, as RediSearch's quick union does.
//!
//! # Expansion
//!
//! A term matches as itself, as its stem (`\x02stem`, and the stem itself when it differs), and
//! on a phonetic field as its codes: RediSearch's query expansion. An exact phrase (`"a b"`)
//! does not expand: it matches its words as written, in order and adjacent, which their position
//! runs show ([`super::POSITIONS`]).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

use arcstr::ArcStr;
use levenshtein_automata::{DFA, Distance, LevenshteinAutomatonBuilder, SINK_STATE};
use tantivy_query_grammar::{Delimiter, Occur, UserInputAst, UserInputLeaf, UserInputLiteral};

use super::super::data_structures::cow_btree::StrRange;
use super::{
    ALL_DOCS, DICT, PHONETIC, POSITIONS, STEM, TextIndex, position, position_parts, posting_key,
    posting_parts, redisearch_syntax,
};

/// `(doc, score)`, sorted by doc, each doc once.
pub type Hits = Vec<(u64, f64)>;

/// One column of the label being searched, with the attribute it indexes.
pub struct Column<'a> {
    pub attr: &'a ArcStr,
    pub index: &'a TextIndex,
}

/// Run RediSearch query `query` over `columns`.
///
/// # Errors
/// A query that does not parse, or uses what this index does not support.
pub fn search(
    columns: &[Column<'_>],
    query: &str,
) -> Result<Hits, String> {
    redisearch_syntax::to_lucene(query)?
        .map_or_else(|| Ok(Vec::new()), |lucene| search_lucene(columns, &lucene))
}

/// Run Lucene query `lucene` over `columns`.
///
/// # Errors
/// A query that does not parse, or uses what this index does not support.
pub fn search_lucene(
    columns: &[Column<'_>],
    lucene: &str,
) -> Result<Hits, String> {
    if columns.is_empty() {
        return Ok(Vec::new());
    }
    let ast = tantivy_query_grammar::parse_query(lucene)
        .map_err(|_| format!("Syntax error: cannot parse '{lucene}'"))?;
    let eval = Eval {
        columns,
        docs: columns.iter().map(|c| c.index.docs()).max().unwrap_or(0),
        dfs: RefCell::default(),
        variants: RefCell::default(),
    };
    let mut hits = eval.ast(&ast)?.unwrap_or_default();
    eval.divide_by_slop(&ast, &mut hits);
    Ok(hits)
}

/// SPIKE P5: [`search`] without the slop divisor (the pass that reads positions to score), so
/// the harness can time matching and tf-idf apart from it.
///
/// # Errors
/// As [`search`].
pub fn spike_search_no_slop(
    columns: &[Column<'_>],
    query: &str,
) -> Result<Hits, String> {
    let Some(lucene) = redisearch_syntax::to_lucene(query)? else {
        return Ok(Vec::new());
    };
    let ast = tantivy_query_grammar::parse_query(&lucene)
        .map_err(|_| format!("Syntax error: cannot parse '{lucene}'"))?;
    let eval = Eval {
        columns,
        docs: columns.iter().map(|c| c.index.docs()).max().unwrap_or(0),
        dfs: RefCell::default(),
        variants: RefCell::default(),
    };
    Ok(eval.ast(&ast)?.unwrap_or_default())
}

struct Eval<'q, 'c> {
    columns: &'q [Column<'c>],
    /// `N` of the idf: the docs indexed.
    docs: u64,
    /// [`col_df`] by column and key, as scoring, slop and estimates each ask for it.
    dfs: RefCell<HashMap<(usize, String), usize>>,
    /// [`TextIndex::variants`] by column and key.
    variants: RefCell<HashMap<(usize, String), Vec<String>>>,
}

impl Eval<'_, '_> {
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
        let (mut must_terms, mut should_terms) = (Vec::new(), Vec::new());
        for (occur, sub) in clauses {
            let occur = occur.unwrap_or(Occur::Should);
            if occur != Occur::MustNot
                && let Some(t) = self.term_child(sub)
            {
                if occur == Occur::Must {
                    must_terms.push(t);
                } else {
                    should_terms.push(t);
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
        if must.is_empty()
            && must_terms.is_empty()
            && should.is_empty()
            && should_terms.is_empty()
            && not.is_empty()
        {
            return Ok(None);
        }
        let mut base = if must.is_empty() && must_terms.is_empty() {
            should.extend(
                should_terms
                    .iter()
                    .map(|t| self.term_keys(&t.cols, &t.keys)),
            );
            if should.is_empty() {
                self.all()
            } else {
                union_all(should)
            }
        } else {
            must.sort_by_key(Vec::len);
            must_terms.sort_by_key(|t| t.size);
            let mut terms = must_terms.into_iter().peekable();
            // Start from the smallest: a materialized child, or a term that holds fewer.
            let mut base = match (must.first(), terms.peek()) {
                (Some(m), Some(t)) if t.size >= m.len() => None,
                (_, Some(_)) => {
                    let t = terms.next().expect("peeked");
                    Some(self.term_keys(&t.cols, &t.keys))
                }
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
        Ok(Some(base))
    }

    /// `ast` as a one-term child: a literal of one token, neither a prefix nor fuzzy, with the keys
    /// it reads (its expansion, or only itself when quoted) and how many postings they hold.
    fn term_child(
        &self,
        ast: &UserInputAst,
    ) -> Option<TermChild<'_>> {
        let UserInputAst::Leaf(leaf) = ast else {
            return None;
        };
        let UserInputLeaf::Literal(lit) = &**leaf else {
            return None;
        };
        if prefix_of(lit).is_some() || fuzzy_of(lit).is_some() {
            return None;
        }
        let cols = self.columns_for(lit.field_name.as_ref());
        let first = cols.first()?;
        let mut tokens = first.index.config().analyzer.tokens(&lit.phrase);
        if tokens.len() != 1 {
            return None;
        }
        let token = tokens.pop().expect("one token");
        let keys = if lit.delimiter == Delimiter::DoubleQuotes {
            vec![token]
        } else {
            self.expansion(&cols, &token)
        };
        let size = keys.iter().map(|k| self.df(&cols, k)).sum();
        Some(TermChild { cols, keys, size })
    }

    /// Term child `t`'s hits among `base`'s docs, or beyond them: when `t` holds many more
    /// postings than `base` has docs (a frequent term beside a rare one), they are sought at
    /// `base`'s docs, as RediSearch's intersection skips through the longer list, and read whole
    /// otherwise.
    fn term_at(
        &self,
        t: &TermChild<'_>,
        base: &Hits,
    ) -> Hits {
        const PROBE_RATIO: usize = 8;
        if base.is_empty() {
            return Vec::new();
        }
        if t.size > base.len() * PROBE_RATIO {
            let within: Vec<u64> = base.iter().map(|&(d, _)| d).collect();
            self.term_keys_within(&t.cols, &t.keys, &within)
        } else {
            self.term_keys(&t.cols, &t.keys)
        }
    }

    /// Divide each hit's score by RediSearch's *slop* (`IndexResult_MinOffsetDelta`, applied by
    /// its TFIDF scorer): how far apart, in the doc, the nearest positions of the root result's
    /// consecutive children lie. The root has children when it is a clause, or one term that
    /// expands (a union of the term, its codes, `+stem` and stem, in that order, each its own
    /// child). A child's positions are those of the keys it reads ([`Self::offset_sources`]),
    /// a stem's or code's being those of the terms indexed under it.
    fn divide_by_slop(
        &self,
        ast: &UserInputAst,
        hits: &mut Hits,
    ) {
        let mut ast = ast;
        while let UserInputAst::Boost(inner, _) = ast {
            ast = inner;
        }
        let (children, intersection): (Vec<Option<Vec<Source<'_>>>>, bool) = match ast {
            UserInputAst::Clause(clauses) => {
                // The children the clause kept, as `clause` keeps them.
                let mut kept: Vec<(Occur, Vec<Source<'_>>, &UserInputAst)> = clauses
                    .iter()
                    .filter_map(|(occur, sub)| {
                        Some((
                            occur.unwrap_or(Occur::Should),
                            self.offset_sources(sub)?,
                            sub,
                        ))
                    })
                    .collect();
                // An intersection's result holds all its children (a missing optional one or a
                // negated one as a virtual result without offsets); a union's only those holding
                // the doc.
                let intersection = kept.iter().any(|(o, ..)| *o == Occur::Must);
                // An intersection orders its children by their estimates, fewest docs first
                // (`NewIntersectionIterator`), and the slop pairs them in that order. Two
                // children are one pair either way.
                if intersection && kept.len() > 2 {
                    let mut est: Vec<(f64, (Occur, Vec<Source<'_>>, &UserInputAst))> = kept
                        .into_iter()
                        .map(|child| {
                            let e = if child.0 == Occur::Must {
                                self.estimate(child.2)
                            } else {
                                self.docs as f64
                            };
                            (e, child)
                        })
                        .collect();
                    est.sort_by(|a, b| a.0.total_cmp(&b.0));
                    kept = est.into_iter().map(|(_, child)| child).collect();
                }
                let children = kept
                    .into_iter()
                    .map(|(o, sources, _)| (o != Occur::MustNot).then_some(sources))
                    .collect();
                (children, intersection)
            }
            UserInputAst::Leaf(leaf) => {
                let Some(keys) = self.expanded_term(leaf) else {
                    return;
                };
                let (cols, keys) = keys;
                let keys: Vec<String> =
                    keys.into_iter().filter(|k| self.df(&cols, k) > 0).collect();
                if keys.len() < 2 {
                    return;
                }
                // Two keys standing for the same terms (`became` and its `+becam`, indexed from
                // it alone) are at the same positions in every doc: a slop of 1.
                let words = |k: &str| -> BTreeSet<(usize, String)> {
                    self.words_in(&cols, k)
                        .into_iter()
                        .map(|(i, w)| (std::ptr::from_ref(i) as usize, w))
                        .collect()
                };
                if keys.len() == 2 && words(&keys[0]) == words(&keys[1]) {
                    return;
                }
                let children = keys
                    .into_iter()
                    .map(|k| {
                        Some(vec![Source {
                            cols: cols.clone(),
                            keys: vec![k],
                            first_only: false,
                        }])
                    })
                    .collect();
                (children, false)
            }
            UserInputAst::Boost(..) => unreachable!("boosts are unwrapped above"),
        };
        if children.len() < 2 {
            return;
        }
        // Opened at the first doc that needs positions.
        let mut runs: Option<Vec<ChildRuns>> = None;
        let presence = if intersection {
            None
        } else {
            self.presence(&children, hits)
        };
        let mut offsets: Vec<Vec<u32>> = vec![Vec::new(); children.len()];
        let mut scratch = Vec::new();
        for (i, (doc, score)) in hits.iter_mut().enumerate() {
            if let Some((child_terms, doc_terms)) = &presence {
                let held = doc_terms[i];
                let holders = child_terms.iter().filter(|&&c| c & held != 0).count();
                if holders < 2 {
                    continue;
                }
                // One term at the root of all its children: the same positions, 0 apart.
                if held.is_power_of_two() {
                    *score /= f64::from(u32::try_from(holders - 1).unwrap_or(u32::MAX).max(1));
                    continue;
                }
            }
            let runs = runs.get_or_insert_with(|| {
                children
                    .iter()
                    .map(|sources| ChildRuns::new(self, sources.as_deref().unwrap_or_default()))
                    .collect()
            });
            for (child, out) in runs.iter_mut().zip(&mut offsets) {
                child.offsets(*doc, out, &mut scratch);
            }
            let with: Vec<&[u32]> = offsets
                .iter()
                .filter(|o| !o.is_empty())
                .map(Vec::as_slice)
                .collect();
            let num = if intersection {
                children.len()
            } else {
                with.len()
            };
            let slop = min_offset_delta(&with, num);
            if slop > 1 {
                *score /= f64::from(slop);
            }
        }
    }

    /// For a union's children, which terms (whose positions their keys' are, [`Self::words_in`]) each
    /// child stands for and each of `hits` holds, as bit sets, read from the terms' postings: a
    /// doc one child holds needs no slop, nor positions to find it, and a doc holding one term
    /// has all its children at the same positions. `None` where that would cost more than
    /// reading positions: a child that is a prefix or fuzzy term, or more than 64 terms.
    fn presence(
        &self,
        children: &[Option<Vec<Source<'_>>>],
        hits: &Hits,
    ) -> Option<(Vec<u64>, Vec<u64>)> {
        const MAX_TERMS: usize = 64;
        let mut terms: Vec<(&TextIndex, String)> = Vec::new();
        let mut ids: HashMap<(usize, String), u32> = HashMap::new();
        let mut child_terms = Vec::with_capacity(children.len());
        for sources in children {
            let mut mask = 0u64;
            for source in sources.as_deref()? {
                if source.first_only {
                    return None;
                }
                for key in &source.keys {
                    for (index, word) in self.words_in(&source.cols, key) {
                        let at = (std::ptr::from_ref(index) as usize, word);
                        let id = if let Some(&id) = ids.get(&at) {
                            id
                        } else {
                            if terms.len() == MAX_TERMS {
                                return None;
                            }
                            let id = u32::try_from(terms.len()).expect("at most 64");
                            terms.push((index, at.1.clone()));
                            ids.insert(at, id);
                            id
                        };
                        mask |= 1 << id;
                    }
                }
            }
            child_terms.push(mask);
        }
        let mut doc_terms = vec![0u64; hits.len()];
        let disjoint = child_terms
            .iter()
            .enumerate()
            .all(|(i, a)| child_terms[i + 1..].iter().all(|b| a & b == 0));
        if disjoint && children.len() <= MAX_TERMS {
            // No term is two children's: a doc two children hold holds two terms, so which
            // children hold it is all there is to know, and their own keys' postings say.
            for (bit, sources) in children.iter().enumerate() {
                for source in sources.as_deref().unwrap_or_default() {
                    for key in &source.keys {
                        for c in &source.cols {
                            if self.col_df(c.index, key) > 0 {
                                mark(c.index, key, hits, &mut doc_terms, bit);
                            }
                        }
                    }
                }
            }
            let child_terms = (0..children.len()).map(|bit| 1 << bit).collect();
            return Some((child_terms, doc_terms));
        }
        for (bit, (index, word)) in terms.iter().enumerate() {
            mark(index, word, hits, &mut doc_terms, bit);
        }
        Some((child_terms, doc_terms))
    }

    /// RediSearch's estimate of the docs `ast`'s iterator yields (`NumEstimated`, scaled by
    /// `iteratorFactor`), by which an intersection orders its children: a term's docs, a union's
    /// (an expansion's, a prefix's, a fuzzy term's) sum, an intersection's (a phrase's) least over
    /// its children divided by how many there are, and a negated or optional child's every doc.
    fn estimate(
        &self,
        ast: &UserInputAst,
    ) -> f64 {
        let all = self.docs as f64;
        let intersection = |ests: Vec<f64>| {
            let n = ests.len().max(1) as f64;
            ests.into_iter().fold(f64::INFINITY, f64::min) / n
        };
        match ast {
            UserInputAst::Boost(inner, _) => self.estimate(inner),
            UserInputAst::Clause(clauses) => {
                let must = clauses.iter().any(|(o, _)| *o == Some(Occur::Must));
                let ests = clauses.iter().map(|(o, sub)| match o {
                    Some(Occur::MustNot) => all,
                    Some(Occur::Should) | None if must => all,
                    _ => self.estimate(sub),
                });
                if must {
                    intersection(ests.collect())
                } else {
                    ests.sum()
                }
            }
            UserInputAst::Leaf(leaf) => {
                let UserInputLeaf::Literal(lit) = &**leaf else {
                    return all;
                };
                let cols = self.columns_for(lit.field_name.as_ref());
                if cols.is_empty() {
                    return 0.0;
                }
                let sum =
                    |keys: &[String]| keys.iter().map(|k| self.df(&cols, k) as f64).sum::<f64>();
                if let Some(prefix) = prefix_of(lit) {
                    return sum(&prefix_terms(&cols, &prefix.to_lowercase()));
                }
                if let Some((term, distance)) = fuzzy_of(lit) {
                    return sum(&self.fuzzy_keys(&cols, &term.to_lowercase(), distance));
                }
                let tokens = cols[0].index.config().analyzer.tokens(&lit.phrase);
                let ests: Vec<f64> = if lit.delimiter == Delimiter::DoubleQuotes {
                    tokens.iter().map(|t| self.df(&cols, t) as f64).collect()
                } else {
                    tokens
                        .iter()
                        .map(|t| sum(&self.expansion(&cols, t)))
                        .collect()
                };
                if ests.len() == 1 {
                    ests[0]
                } else {
                    intersection(ests)
                }
            }
        }
    }

    /// The columns and keys of a root that is one unquoted term expanding to more than itself:
    /// RediSearch's union of the expansion.
    fn expanded_term(
        &self,
        leaf: &UserInputLeaf,
    ) -> Option<(Vec<&Column<'_>>, Vec<String>)> {
        let UserInputLeaf::Literal(lit) = leaf else {
            return None;
        };
        if lit.delimiter == Delimiter::DoubleQuotes
            || prefix_of(lit).is_some()
            || fuzzy_of(lit).is_some()
        {
            return None;
        }
        let cols = self.columns_for(lit.field_name.as_ref());
        let mut tokens = cols.first()?.index.config().analyzer.tokens(&lit.phrase);
        if tokens.len() != 1 {
            return None;
        }
        let keys = self.expansion(&cols, &tokens.pop().expect("one token"));
        (keys.len() > 1).then_some((cols, keys))
    }

    /// Where `ast`'s result finds its positions in a doc, as RediSearch's offset iterator over
    /// that result reads them: a term's expansion (its stems' and codes' positions being their
    /// terms'), a phrase's words, the terms a prefix or fuzzy term expands to (of which
    /// RediSearch's quick union keeps the first holding the doc), a clause's children's but its
    /// negated ones'. Empty for `*`; `None` where [`Self::ast`] gives `None`.
    fn offset_sources(
        &self,
        ast: &UserInputAst,
    ) -> Option<Vec<Source<'_>>> {
        match ast {
            UserInputAst::Boost(inner, _) => self.offset_sources(inner),
            UserInputAst::Clause(clauses) => {
                let mut kept = false;
                let mut sources = Vec::new();
                for (occur, sub) in clauses {
                    let Some(s) = self.offset_sources(sub) else {
                        continue;
                    };
                    kept = true;
                    if *occur != Some(Occur::MustNot) {
                        sources.extend(s);
                    }
                }
                kept.then_some(sources)
            }
            UserInputAst::Leaf(leaf) => {
                let UserInputLeaf::Literal(lit) = &**leaf else {
                    return Some(Vec::new());
                };
                let cols = self.columns_for(lit.field_name.as_ref());
                if cols.is_empty() {
                    return Some(Vec::new());
                }
                if let Some(prefix) = prefix_of(lit) {
                    let prefix = prefix.to_lowercase();
                    if prefix.is_empty() {
                        return Some(Vec::new());
                    }
                    let keys = prefix_terms(&cols, &prefix);
                    return Some(vec![Source {
                        cols,
                        keys,
                        first_only: true,
                    }]);
                }
                if let Some((term, distance)) = fuzzy_of(lit) {
                    let keys = self.fuzzy_keys(&cols, &term.to_lowercase(), distance);
                    return Some(vec![Source {
                        cols,
                        keys,
                        first_only: true,
                    }]);
                }
                let tokens = cols[0].index.config().analyzer.tokens(&lit.phrase);
                if tokens.is_empty() {
                    return None;
                }
                let keys = if lit.delimiter == Delimiter::DoubleQuotes {
                    tokens
                } else {
                    tokens
                        .iter()
                        .flat_map(|t| self.expansion(&cols, t))
                        .collect()
                };
                Some(vec![Source {
                    cols,
                    keys,
                    first_only: false,
                }])
            }
        }
    }

    fn columns_for(
        &self,
        field: Option<&String>,
    ) -> Vec<&Column<'_>> {
        self.columns
            .iter()
            .filter(|c| field.is_none_or(|f| c.attr.as_str() == f))
            .collect()
    }

    fn literal(
        &self,
        lit: &UserInputLiteral,
    ) -> Option<Hits> {
        let cols = self.columns_for(lit.field_name.as_ref());
        if cols.is_empty() {
            return Some(Vec::new());
        }
        let analyzer = &cols[0].index.config().analyzer;
        if let Some(prefix) = prefix_of(lit) {
            let prefix = prefix.to_lowercase();
            if prefix.is_empty() {
                return Some(self.all());
            }
            return Some(self.prefix(&cols, &prefix));
        }
        if let Some((term, distance)) = fuzzy_of(lit) {
            return Some(self.fuzzy(&cols, &term.to_lowercase(), distance));
        }
        let tokens = analyzer.tokens(&lit.phrase);
        if tokens.is_empty() {
            return None;
        }
        if lit.delimiter == Delimiter::DoubleQuotes {
            if tokens.len() == 1 {
                return Some(self.term_keys(&cols, &[tokens[0].clone()]));
            }
            return Some(self.phrase(&cols, &tokens));
        }
        let mut hits: Option<Hits> = None;
        for token in &tokens {
            let h = self.term_keys(&cols, &self.expansion(&cols, token));
            hits = Some(match hits {
                None => h,
                Some(prev) => intersect(&prev, &h),
            });
        }
        hits
    }

    /// The keys a query term expands to, in the order RediSearch's default expander adds them
    /// (`DefaultExpander`): itself, on a phonetic column its codes, then `+stem` always and the
    /// stem when it differs.
    fn expansion(
        &self,
        cols: &[&Column<'_>],
        token: &str,
    ) -> Vec<String> {
        let analyzer = &cols[0].index.config().analyzer;
        let mut keys = vec![token.to_owned()];
        if cols.iter().any(|c| c.index.config().phonetic) {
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

    /// The union of the postings of `keys` (namespaced terms), each scored with its own idf.
    fn term_keys(
        &self,
        cols: &[&Column<'_>],
        keys: &[String],
    ) -> Hits {
        union_all(self.term_lists(cols, keys))
    }

    /// The postings of each of `keys`, scored with its own idf.
    fn term_lists(
        &self,
        cols: &[&Column<'_>],
        keys: &[String],
    ) -> Vec<Hits> {
        keys.iter()
            .map(|key| {
                let per_col = cols
                    .iter()
                    .map(|c| {
                        let hits = postings(c.index, &ArcStr::from(key.as_str()));
                        // The postings counted: slop and estimates ask again.
                        let id = (std::ptr::from_ref(c.index) as usize, key.clone());
                        self.dfs.borrow_mut().insert(id, hits.len());
                        hits
                    })
                    .collect();
                self.scored(union_all(per_col))
            })
            .collect()
    }

    /// [`Self::term_keys`] at the docs of `within` (sorted) only: each key's postings are sought
    /// there, and its idf counts the postings it holds without reading them ([`df`]).
    fn term_keys_within(
        &self,
        cols: &[&Column<'_>],
        keys: &[String],
        within: &[u64],
    ) -> Hits {
        let lists: Vec<Hits> = keys
            .iter()
            .filter_map(|key| {
                let n = self.df(cols, key);
                if n == 0 {
                    return None;
                }
                let idf = self.idf(n);
                let per_col = cols
                    .iter()
                    .map(|c| {
                        let mut run = Run::new(c.index, key.clone());
                        let mut out = Vec::new();
                        for &d in within {
                            run.skip_to(d);
                            if let Some(p) = run.next.filter(|&p| posting_parts(p).0 == d) {
                                out.push(contribution(p));
                            }
                        }
                        out
                    })
                    .collect();
                let mut hits = union_all(per_col);
                for (_, s) in &mut hits {
                    *s *= idf;
                }
                Some(hits)
            })
            .collect();
        union_all(lists)
    }

    /// How many postings `key` holds over `cols`: the docs holding it, for a column; a doc in two
    /// columns counts twice.
    fn df(
        &self,
        cols: &[&Column<'_>],
        key: &str,
    ) -> usize {
        cols.iter().map(|c| self.col_df(c.index, key)).sum()
    }

    /// The `(column, term)` pairs whose positions are `key`'s, in the columns of `cols` holding
    /// it: the term itself, or a stem's or code's variants ([`TextIndex::variants`]).
    fn words_in<'i>(
        &self,
        cols: &[&'i Column<'_>],
        key: &str,
    ) -> Vec<(&'i TextIndex, String)> {
        let derived = key.starts_with([STEM, PHONETIC]);
        let mut out = Vec::new();
        for c in cols {
            if self.col_df(c.index, key) == 0 {
                continue;
            }
            if derived {
                let id = (std::ptr::from_ref(c.index) as usize, key.to_owned());
                let cached = self.variants.borrow().get(&id).cloned();
                let words = cached.unwrap_or_else(|| {
                    let words = c.index.variants(key);
                    self.variants.borrow_mut().insert(id, words.clone());
                    words
                });
                out.extend(words.into_iter().map(|w| (c.index, w)));
            } else {
                out.push((c.index, key.to_owned()));
            }
        }
        out
    }

    /// [`col_df`], counted once per query.
    fn col_df(
        &self,
        index: &TextIndex,
        key: &str,
    ) -> usize {
        let id = std::ptr::from_ref(index) as usize;
        if let Some(&n) = self.dfs.borrow().get(&(id, key.to_owned())) {
            return n;
        }
        let n = col_df(index, key);
        self.dfs.borrow_mut().insert((id, key.to_owned()), n);
        n
    }

    /// RediSearch's idf of a term `df` docs hold: `logb(1 + N / df)`, with `N` its doc table's
    /// size, which counts one more than the docs it holds (it starts at 1).
    fn idf(
        &self,
        df: usize,
    ) -> f64 {
        ((1.0 + (self.docs + 1) as f64 / df as f64).log2()).floor()
    }

    /// Multiply contributions by the idf of the term they are postings of.
    fn scored(
        &self,
        mut hits: Hits,
    ) -> Hits {
        if hits.is_empty() {
            return hits;
        }
        let idf = self.idf(hits.len());
        for (_, s) in &mut hits {
            *s *= idf;
        }
        hits
    }

    /// The terms of `cols` that `visit` takes, walking each column's terms from `from` on; each
    /// term scored as itself, with its own idf, and a doc as the first term holding it
    /// ([`union_first`]).
    fn walk(
        &self,
        cols: &[&Column<'_>],
        from: &str,
        mut visit: impl FnMut(&str) -> Visit,
    ) -> Hits {
        let mut terms: std::collections::BTreeMap<String, Vec<Hits>> =
            std::collections::BTreeMap::new();
        for col in cols {
            walk_terms(col.index, from, &mut visit, |term, hits| {
                terms.entry(term.to_owned()).or_default().push(hits);
            });
        }
        union_first(
            terms
                .into_values()
                .map(|lists| self.scored(union_all(lists)))
                .collect(),
        )
    }

    /// The terms starting with `prefix`.
    fn prefix(
        &self,
        cols: &[&Column<'_>],
        prefix: &str,
    ) -> Hits {
        self.walk(cols, prefix, |term| {
            if term.starts_with(prefix) {
                Visit::Take
            } else {
                Visit::Stop
            }
        })
    }

    /// The terms within Levenshtein distance `max` of `term`, each scored as itself, and a doc as
    /// the first term holding it ([`union_first`]).
    fn fuzzy(
        &self,
        cols: &[&Column<'_>],
        term: &str,
        max: u32,
    ) -> Hits {
        union_first(self.term_lists(cols, &self.fuzzy_keys(cols, term, max)))
    }

    /// The posting keys of the dictionary words within Levenshtein distance `max` of `term`
    /// (stems and phonetic codes among them), in the dictionary's order.
    fn fuzzy_keys(
        &self,
        cols: &[&Column<'_>],
        term: &str,
        max: u32,
    ) -> Vec<String> {
        let mut terms = BTreeSet::new();
        for col in cols {
            fuzzy_terms(col.index, term, max, &mut terms);
        }
        terms.iter().map(|w| posting_key(w)).collect()
    }

    /// Docs holding `tokens` adjacent and in order, column by column: the rarest token's docs,
    /// kept where the tokens' position runs place them one after another, and only then scored
    /// for the other tokens, whose postings are sought at the docs left.
    fn phrase(
        &self,
        cols: &[&Column<'_>],
        tokens: &[String],
    ) -> Hits {
        let mut per_col = Vec::new();
        for col in cols {
            let one = vec![*col];
            let rarest = tokens
                .iter()
                .min_by_key(|t| self.df(&one, t))
                .expect("a phrase has tokens");
            let mut hits = self.term_keys(&one, std::slice::from_ref(rarest));
            if hits.is_empty() {
                continue;
            }
            let mut runs: Vec<Run> = tokens
                .iter()
                .map(|t| Run::new(col.index, format!("{POSITIONS}{t}")))
                .collect();
            let mut at: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
            hits.retain(|&(doc, _)| {
                for (run, at) in runs.iter_mut().zip(&mut at) {
                    run.positions_of(doc, at);
                }
                at[0].iter().any(|&p| {
                    at.iter()
                        .zip(p..)
                        .skip(1)
                        .all(|(next, want)| next.binary_search(&want).is_ok())
                })
            });
            if hits.is_empty() {
                continue;
            }
            let within: Vec<u64> = hits.iter().map(|&(d, _)| d).collect();
            let mut scored_rarest = false;
            for t in tokens {
                // The rarest token is scored already, once, whatever times it repeats.
                if t == rarest && !scored_rarest {
                    scored_rarest = true;
                    continue;
                }
                let h = self.term_keys_within(&one, std::slice::from_ref(t), &within);
                add_scores(&mut hits, &h);
            }
            per_col.push(hits);
        }
        union_all(per_col)
    }

    /// Every doc of every column, scored `1 / mf` (the highest, so the least, over its columns), as
    /// RediSearch scores its wildcard.
    fn all(&self) -> Hits {
        let lo = ArcStr::from(ALL_DOCS);
        let mut hits: Hits = Vec::new();
        for col in self.columns {
            let mut cur = col.index.cursor_from(&lo);
            while let Some(p) = cur.next() {
                if cur.current_key() != ALL_DOCS.as_bytes() {
                    break;
                }
                let (id, mf) = position_parts(p);
                hits.push((id, 1.0 / f64::from(mf.max(1))));
            }
        }
        if self.columns.len() > 1 {
            hits.sort_unstable_by_key(|&(id, _)| id);
            hits.dedup_by(|b, a| {
                let same = a.0 == b.0;
                if same {
                    a.1 = a.1.min(b.1);
                }
                same
            });
        }
        hits
    }
}

/// The exact terms of `cols` starting with `prefix`, in order, as their dictionary lists them.
fn prefix_terms(
    cols: &[&Column<'_>],
    prefix: &str,
) -> Vec<String> {
    let mut lo = String::with_capacity(prefix.len() + 1);
    lo.push(DICT);
    lo.push_str(prefix);
    let mut terms = BTreeSet::new();
    for col in cols {
        let mut cur = col.index.cursor_from(&ArcStr::from(lo.as_str()));
        while cur.next().is_some() {
            let Some(term) = cur
                .current_key()
                .strip_prefix(DICT.to_string().as_bytes())
                .filter(|t| t.starts_with(prefix.as_bytes()))
            else {
                break;
            };
            terms.insert(String::from_utf8(term.to_vec()).expect("a key is UTF-8"));
        }
    }
    terms.into_iter().collect()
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

/// RediSearch's `IndexResult_MinOffsetDelta`, the slop its TFIDF divides a score by, over the
/// sorted positions of the children of a result that have any, in order, of `num` children in
/// all. Each consecutive pair contributes the square of the least distance found between their
/// positions — walking both in step and stopping at a distance of 1, as C does — and the slop is
/// the root of the sum, truncated; `num - 1` when that is 0, and 1 for one child.
fn min_offset_delta(
    offsets: &[&[u32]],
    num: usize,
) -> u32 {
    if num <= 1 {
        return 1;
    }
    let mut dist = 0u64;
    for pair in offsets.windows(2) {
        let (v1, v2) = (pair[0], pair[1]);
        let (mut i, mut j) = (0, 0);
        let mut cd = v1[0].abs_diff(v2[0]);
        while cd > 1 && i < v1.len() && j < v2.len() {
            cd = cd.min(v1[i].abs_diff(v2[j]));
            if v2[j] > v1[i] {
                i += 1;
            } else {
                j += 1;
            }
        }
        dist += u64::from(cd) * u64::from(cd);
    }
    if dist > 0 {
        (dist as f64).sqrt() as u32
    } else {
        u32::try_from(num - 1).unwrap_or(u32::MAX)
    }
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

/// What a term walk does with the term it is at.
enum Visit {
    /// Read its postings.
    Take,
    /// End the walk.
    Stop,
}

/// One key's run of postings (or positions), read forward entity by entity: an entity far ahead
/// is sought, not stepped to, since a frequent term's run is long.
struct Run {
    cur: StrRange<{ super::TEXT_FANOUT }>,
    key: Vec<u8>,
    /// The next posting not yet passed.
    next: Option<u64>,
}

impl Run {
    fn new(
        index: &TextIndex,
        key: String,
    ) -> Self {
        let mut run = Self {
            cur: index.cursor_from(&ArcStr::from(key.as_str())),
            key: key.into_bytes(),
            next: None,
        };
        run.advance();
        run
    }

    fn advance(&mut self) {
        self.next = self
            .cur
            .next()
            .filter(|_| self.cur.current_key() == self.key);
    }

    /// Pass the postings of entities below `id`. Entities must be asked for in order.
    fn skip_to(
        &mut self,
        id: u64,
    ) {
        const STEPS_BEFORE_SEEK: usize = 8;
        let mut steps = 0;
        while let Some(p) = self.next {
            if posting_parts(p).0 >= id {
                return;
            }
            if steps == STEPS_BEFORE_SEEK {
                self.cur.seek_tuple(&self.key, position(id, 0));
                steps = 0;
            } else {
                steps += 1;
            }
            self.advance();
        }
    }

    /// The positions in `doc`, of a position run, into `out`, sorted.
    fn positions_of(
        &mut self,
        doc: u64,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        self.skip_to(doc);
        while let Some((id, pos)) = self.next.map(position_parts) {
            if id != doc {
                break;
            }
            out.push(pos);
            self.advance();
        }
    }
}

/// A one-term child of a clause: the keys it reads, in which columns, and how many postings they
/// hold.
struct TermChild<'c> {
    cols: Vec<&'c Column<'c>>,
    keys: Vec<String>,
    size: usize,
}

/// Keys a child of a result reads its positions from, in which columns.
struct Source<'c> {
    cols: Vec<&'c Column<'c>>,
    keys: Vec<String>,
    /// A quick union's (a prefix's or a fuzzy term's): only the first key holding the doc counts.
    first_only: bool,
}

/// The position runs one key is read from, over its columns: its own, or for a stem or a code
/// those of the terms indexed under it ([`TextIndex::variants`]).
struct KeyRuns(Vec<Run>);

impl KeyRuns {
    /// The runs of `words`, `(column, term)` pairs.
    fn new(words: &[(&TextIndex, String)]) -> Self {
        Self(
            words
                .iter()
                .map(|(index, word)| Run::new(index, format!("{POSITIONS}{word}")))
                .collect(),
        )
    }

    /// Append the positions in `doc` to `out`; whether there were any.
    fn append(
        &mut self,
        doc: u64,
        out: &mut Vec<u32>,
        scratch: &mut Vec<u32>,
    ) -> bool {
        let before = out.len();
        for run in &mut self.0 {
            run.positions_of(doc, scratch);
            out.extend_from_slice(scratch);
        }
        out.len() > before
    }
}

/// The position runs of one child of a result: one run per term its keys stand for, each term
/// once (a term's positions twice over are no nearer anything), and for each quick union
/// ([`Source::first_only`]) its keys' runs in order.
struct ChildRuns {
    merged: KeyRuns,
    firsts: Vec<Vec<KeyRuns>>,
}

impl ChildRuns {
    fn new(
        eval: &Eval<'_, '_>,
        sources: &[Source<'_>],
    ) -> Self {
        let mut merged: Vec<(&TextIndex, String)> = Vec::new();
        let mut seen: BTreeSet<(usize, String)> = BTreeSet::new();
        let mut firsts = Vec::new();
        for s in sources {
            if s.first_only {
                firsts.push(
                    s.keys
                        .iter()
                        .map(|k| KeyRuns::new(&eval.words_in(&s.cols, k)))
                        .collect(),
                );
                continue;
            }
            for k in &s.keys {
                for (index, word) in eval.words_in(&s.cols, k) {
                    if seen.insert((std::ptr::from_ref(index) as usize, word.clone())) {
                        merged.push((index, word));
                    }
                }
            }
        }
        Self {
            merged: KeyRuns::new(&merged),
            firsts,
        }
    }

    /// The child's positions in `doc`, sorted, into `out`.
    fn offsets(
        &mut self,
        doc: u64,
        out: &mut Vec<u32>,
        scratch: &mut Vec<u32>,
    ) {
        out.clear();
        self.merged.append(doc, out, scratch);
        for keys in &mut self.firsts {
            for key in keys {
                if key.append(doc, out, scratch) {
                    break;
                }
            }
        }
        out.sort_unstable();
    }
}

/// Set bit `bit` of `marks[i]` for each of `hits[i]` that `key`'s postings in `index` hold.
fn mark(
    index: &TextIndex,
    key: &str,
    hits: &Hits,
    marks: &mut [u64],
    bit: usize,
) {
    let key = ArcStr::from(key);
    let mut cur = index.cursor_from(&key);
    if !cur.at_key(key.as_bytes()) {
        return;
    }
    let mut i = 0;
    cur.drain_run(|p| {
        let doc = posting_parts(p).0;
        while i < hits.len() && hits[i].0 < doc {
            i += 1;
        }
        if i < hits.len() && hits[i].0 == doc {
            marks[i] |= 1 << bit;
        }
    });
}

/// How many postings `key` holds in `index`, counted from page headers ([`StrRange::count_run`]):
/// the docs holding it.
fn col_df(
    index: &TextIndex,
    key: &str,
) -> usize {
    let key = ArcStr::from(key);
    let cur = index.cursor_from(&key);
    if cur.at_key(key.as_bytes()) {
        cur.count_run()
    } else {
        0
    }
}

/// `(entity, tf / mf)` of the postings of `key` in `index`, sorted by entity.
fn postings(
    index: &TextIndex,
    key: &ArcStr,
) -> Hits {
    let mut out = Vec::new();
    let mut cur = index.cursor_from(key);
    if cur.at_key(key.as_bytes()) {
        cur.drain_run(|p| out.push(contribution(p)));
    }
    out
}

/// A posting's entity and its `tf / mf`.
fn contribution(posting: u64) -> (u64, f64) {
    let (id, tf, mf) = posting_parts(posting);
    (id, f64::from(tf) / f64::from(mf.max(1)))
}

/// Walk the exact terms of `index` from `from` on, in order: `visit` decides for each, and `take`
/// gets the postings of each one it takes.
fn walk_terms(
    index: &TextIndex,
    from: &str,
    visit: &mut impl FnMut(&str) -> Visit,
    mut take: impl FnMut(&str, Hits),
) {
    let mut cur = index.cursor_from(&ArcStr::from(from));
    let mut next = cur.next();
    let mut term = Vec::new();
    while let Some(p) = next {
        term.clear();
        term.extend_from_slice(cur.current_key());
        let Ok(text) = std::str::from_utf8(&term) else {
            break;
        };
        match visit(text) {
            Visit::Stop => return,
            Visit::Take => {
                let mut hits = vec![contribution(p)];
                next = cur.next();
                while let Some(p) = next.filter(|_| cur.current_key() == term) {
                    hits.push(contribution(p));
                    next = cur.next();
                }
                take(text, hits);
            }
        }
    }
}

/// Add the dictionary terms of `index` within Levenshtein distance `max` of `target` to `out`.
fn fuzzy_terms(
    index: &TextIndex,
    target: &str,
    max: u32,
    out: &mut BTreeSet<String>,
) {
    if let Some(builder) = u8::try_from(max).ok().and_then(automaton_builder) {
        automaton_walk(index, &builder.build_dfa(target), out);
    } else {
        let target: Vec<char> = target.chars().collect();
        let mut dead: Option<String> = None;
        for_each_dictionary_term(index, |term| {
            if dead.as_deref().is_some_and(|d| term.starts_with(d)) {
                return;
            }
            let within = distance_within(&target, term, max as usize);
            if redisearch_reports(&target, term, max as usize, &within) {
                out.insert(term.to_owned());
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

/// Add the dictionary terms of `index` that `dfa` accepts to `out`. The dictionary is walked in
/// order; at a term the automaton rejects partway, the walk seeks to the least string after it the
/// automaton could still accept ([`next_viable`]), so whole runs of terms it cannot accept are
/// passed without being read: Lucene's automaton term walk.
fn automaton_walk(
    index: &TextIndex,
    dfa: &DFA,
    out: &mut BTreeSet<String>,
) {
    // The next viable term is often the very next entry of the dense dictionary: one step first
    // saves the seek's checks. A seek within the page decodes on from the cursor anyway, so more
    // steps only add comparisons (measured: 8 steps cost ~10% over 1).
    const STEPS_BEFORE_SEEK: usize = 1;
    let mut cur = index.cursor_from(&dictionary_key(""));
    // `after[i]`: the automaton's state after the last term's first `i` bytes, as far as it ran;
    // a term sharing a prefix with the last one resumes from there.
    let mut after = vec![dfa.initial_state()];
    let mut last: Vec<u8> = Vec::new();
    let mut bound = Vec::new();
    let mut have = cur.next().is_some();
    while have {
        let key = cur.current_key();
        if key.first() != Some(&(DICT as u8)) {
            break;
        }
        let term = &key[DICT.len_utf8()..];
        let shared = last.iter().zip(term).take_while(|(a, b)| a == b).count();
        after.truncate((shared + 1).min(after.len()));
        let mut state = *after.last().expect("the initial state");
        if state != SINK_STATE {
            for &b in &term[after.len() - 1..] {
                state = dfa.transition(state, b);
                after.push(state);
                if state == SINK_STATE {
                    break;
                }
            }
        }
        last.clear();
        last.extend_from_slice(term);
        // The states before each byte read, up to the one that led to the sink.
        let states = &after[..after.len() - 1];
        // RediSearch's trie walk also reports a term the automaton matched just before its last
        // character, provided it is still alive after it (`FilterFunc` takes `matched` from the
        // state it steps from, and stops without reporting where the step dies).
        if state != SINK_STATE {
            let last_char = term.iter().rposition(|&b| b & 0xC0 != 0x80).unwrap_or(0);
            let exact = |s: u32| matches!(dfa.distance(s), Distance::Exact(_));
            if (exact(state) || exact(after[last_char]))
                && let Ok(term) = std::str::from_utf8(term)
            {
                out.insert(term.to_owned());
            }
            // A term the automaton is still alive after may be a prefix of terms it accepts.
            have = cur.next().is_some();
            continue;
        }
        bound.clear();
        bound.push(DICT as u8);
        if !next_viable(dfa, term, states, &mut bound) {
            break;
        }
        // Each dictionary entry is one tuple, so each step is the next term.
        let mut reached = false;
        for _ in 0..STEPS_BEFORE_SEEK {
            have = cur.next().is_some();
            if !have || cur.current_key() >= &bound[..] {
                reached = true;
                break;
            }
        }
        if !reached {
            cur.seek(&bound);
            have = cur.next().is_some();
        }
    }
}

/// Append to `out` the least byte string after every string starting with `term[..states.len()]`,
/// which the automaton rejects, that the automaton has not ruled out; `false` if every string after
/// `term` is ruled out. `states[i]` is the automaton's state after `term[..i]`.
///
/// Byte `i = states.len() - 1` led to the sink; the next viable string takes a larger byte at `i`
/// that does not, or failing that, at `i - 1`, and so on: a byte equal to the term's at a position
/// leads to a subtree already exhausted. The automaton reads UTF-8, so it sinks on any byte no
/// valid string continues with.
fn next_viable(
    dfa: &DFA,
    term: &[u8],
    states: &[u32],
    out: &mut Vec<u8>,
) -> bool {
    for pos in (0..states.len()).rev() {
        let Some(from) = term[pos].checked_add(1) else {
            continue;
        };
        if let Some(b) = (from..=u8::MAX).find(|&b| dfa.transition(states[pos], b) != SINK_STATE) {
            out.extend_from_slice(&term[..pos]);
            out.push(b);
            return true;
        }
    }
    false
}

/// `\x04term`, the dictionary key of `term`.
fn dictionary_key(term: &str) -> ArcStr {
    let mut key = String::with_capacity(term.len() + 1);
    key.push(DICT);
    key.push_str(term);
    ArcStr::from(key)
}

/// Call `visit` with each term of `index`'s dictionary, in order.
fn for_each_dictionary_term(
    index: &TextIndex,
    mut visit: impl FnMut(&str),
) {
    let mut cur = index.cursor_from(&dictionary_key(""));
    while cur.next().is_some() {
        let key = cur.current_key();
        if key.first() != Some(&(DICT as u8)) {
            break;
        }
        if let Ok(term) = std::str::from_utf8(&key[DICT.len_utf8()..]) {
            visit(term);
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
mod tests {
    use std::sync::Arc;

    use super::super::TextConfig;
    use super::super::add_text as add;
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
                add(&mut index, t, id);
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
            search(&cols, q)
                .unwrap()
                .into_iter()
                .map(|(d, _)| d)
                .collect()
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

    /// The scores C gives (and RediSearch on main) for the same seven docs: a term that expands
    /// is the union of its expansion, divided by how far apart its children lie in a doc (`rape`
    /// at 1, `raped` stemming to `+rape` at 6: 4 / 5); a prefix scores a doc as the first of its
    /// terms, in order, that holds it, not as their sum.
    #[test]
    fn expansions_score_like_redisearch() {
        let f = Fixture::new(
            &[
                (1, "rape x y z w raped"),
                (2, "rape"),
                (3, "raped"),
                (4, "rapid x rapture"),
                (5, "rapid rapids"),
                (6, "dog cat"),
                (7, "dog x x cat"),
            ],
            false,
            false,
        );
        assert_eq!(f.scores("rape"), [(1, 0.8), (2, 2.0), (3, 2.0)]);
        assert_eq!(f.scores("raped"), [(1, 1.2), (2, 2.0), (3, 4.0)]);
        assert_eq!(
            f.scores("rap*"),
            [(1, 2.0), (2, 2.0), (3, 2.0), (4, 2.0), (5, 2.0)]
        );
        assert_eq!(f.scores("rapi*"), [(4, 2.0), (5, 2.0)]);
        assert_eq!(f.scores("rapid|rapture"), [(4, 4.0), (5, 5.0)]);
        assert_eq!(f.scores("rape|raped"), [(1, 10.0), (2, 4.0), (3, 6.0)]);
        assert_eq!(f.scores("dog cat"), [(6, 4.0), (7, 2.0 / 3.0)]);
    }

    /// C's scores on these six docs: `N` is one more than the docs (`cc`: `logb(1 + 7 / 1)` is
    /// 3), and an intersection pairs its children for the slop fewest docs first, whatever order
    /// the query names them in (`cc` 8, `bb` 3, `aa` 1: `√(5² + 2²)`, so 5), an optional child
    /// last.
    #[test]
    fn idf_and_slop_order_like_redisearch() {
        let f = Fixture::new(
            &[
                (1, "aa qq bb qq qq qq qq cc"),
                (2, "aa bb"),
                (3, "aa"),
                (4, "zz"),
                (5, "zz"),
                (6, "zz"),
            ],
            false,
            false,
        );
        let one = |q: &str| {
            let hits = f.scores(q);
            assert_eq!(hits.len(), 1, "{q}");
            hits[0].1
        };
        assert!((one("cc") - 0.6).abs() < 1e-9);
        assert!((one("qq") - 3.0).abs() < 1e-9);
        for q in ["cc aa bb", "aa bb cc", "bb cc aa", "cc aa bb -zz"] {
            assert!((one(q) - 0.24).abs() < 1e-9, "{q}: {}", one(q));
        }
        assert!((one("cc aa ~bb") - 1.2 / 7.0).abs() < 1e-9);
    }

    /// A stem's variants (the terms indexed under it) come and go with those terms.
    #[test]
    fn variants_follow_their_terms() {
        let mut f = Fixture::new(&[(1, "running runs"), (2, "runs")], false, false);
        let stem = format!("{STEM}run");
        assert_eq!(f.index.variants(&stem), ["running", "runs"]);
        let mut t = super::super::super::tuples::EncodedTuples::default();
        f.index.push_encoded(
            &crate::runtime::value::Value::String(ArcStr::from("running runs")),
            1,
            &mut t,
        );
        f.index.remove_encoded(&t);
        assert_eq!(f.index.variants(&stem), ["runs"]);
    }

    #[test]
    fn tfidf_orders_by_frequency_and_norm() {
        let f = Fixture::new(
            &[(1, "redis graph"), (2, "redis redis"), (3, "redis a b c")],
            false,
            false,
        );
        let cols = [Column {
            attr: &f.attr,
            index: &f.index,
        }];
        let hits = search(&cols, "redis").unwrap();
        // tf/maxFreq is 1 for each: equal scores.
        assert!(hits.windows(2).all(|w| (w[0].1 - w[1].1).abs() < 1e-9));
        let hits = search(&cols, "graph").unwrap();
        assert_eq!(hits.len(), 1);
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
        add(&mut col, &words.join(" "), 1);
        let mut dictionary = Vec::new();
        for_each_dictionary_term(&col, |t| dictionary.push(t.to_owned()));
        assert!(dictionary.len() > 1000);
        for target in ["abc", "zzzz", "é", "dabé", "中a", "a", "bbbbbb"] {
            let chars: Vec<char> = target.chars().collect();
            for max in 1..=3 {
                let mut got = BTreeSet::new();
                fuzzy_terms(&col, target, max, &mut got);
                let want: BTreeSet<String> = dictionary
                    .iter()
                    .filter(|t| {
                        let within = distance_within(&chars, t, max as usize);
                        redisearch_reports(&chars, t, max as usize, &within)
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

    /// The slop as RediSearch computes it: `{2,4,8}` and `{0,5,12}` are 1 apart (4 and 5).
    #[test]
    fn slop_like_redisearch() {
        assert_eq!(min_offset_delta(&[&[2, 4, 8], &[0, 5, 12]], 2), 1);
        assert_eq!(min_offset_delta(&[&[1], &[10]], 2), 9);
        // Two pairs: sqrt(3² + 4²).
        assert_eq!(min_offset_delta(&[&[1], &[4], &[8]], 3), 5);
        // One child with offsets of three: num - 1.
        assert_eq!(min_offset_delta(&[&[1]], 3), 2);
        assert_eq!(min_offset_delta(&[&[3], &[3]], 2), 1);
    }

    /// Near words score above far ones for the same terms and frequencies.
    #[test]
    fn intersections_divide_by_distance() {
        let f = Fixture::new(
            &[(1, "alpha beta x x x x"), (2, "alpha x x x x beta")],
            false,
            true,
        );
        let cols = [Column {
            attr: &f.attr,
            index: &f.index,
        }];
        let hits = search(&cols, "alpha beta").unwrap();
        assert_eq!(hits.len(), 2);
        assert!((hits[0].1 / hits[1].1 - 5.0).abs() < 1e-9, "{hits:?}");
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
