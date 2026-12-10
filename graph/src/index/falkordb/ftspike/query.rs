//! SPIKE P5: the minimum query path over one [`Version`]: a term (as the union of the keys it
//! expands to), AND and OR of terms, an exact phrase, a prefix. P2's query path is not attached:
//! it reads P2's block segment format on S1's `FtIndex`, and this store is P1's (frozen heads,
//! aliases, P1's segment format, which P1's merge works on).
//!
//! A query is run place by place (each sealed segment, each frozen head, the active head): a
//! live document is in exactly one place, so the places' hits are concatenated and sorted by id.
//! Deleted documents are dropped from each place's result. There is no skipping: a segment's
//! postings of a term are one varint run with the positions inline.
//!
//! Scoring, when asked for, is `sum over matched keys of frequency * idf / maximum frequency`
//! with RediSearch's `idf = floor(log2(1 + (live + 1) / df))`. No slop divisor, and a prefix sums
//! its expansions: scores are there so the query does the per-hit work a scorer needs, not to
//! match the tree side's.

use super::DeleteSet;
use super::backends::{Backend, FwdOps, PostOps, TermsOps};
use super::maintenance::{ContainerData, Head, Version};
use super::segment::Segment;

/// A query, its terms already expanded to index keys by the caller.
#[derive(Clone, Debug)]
pub enum Query {
    /// The union of these keys.
    Term(Vec<String>),
    /// Every child (a key union each).
    And(Vec<Vec<String>>),
    /// Any child.
    Or(Vec<Vec<String>>),
    /// These exact terms, adjacent and in order.
    Phrase(Vec<String>),
    /// Every term starting with this.
    Prefix(String),
}

pub type Hits = Vec<(u64, f64)>;

enum Place<'v, B: Backend> {
    Segment(&'v Segment, &'v DeleteSet),
    Head(&'v Head<B>, Option<&'v DeleteSet>),
}

impl<B: Backend> Place<'_, B> {
    /// `(id, frequency * idf)` of `key`, ascending by id. Frequency is 1 when not `scored` (the
    /// head keeps it in the forward record).
    fn key_hits(
        &self,
        key: &str,
        idf: f64,
        scored: bool,
        out: &mut Hits,
    ) {
        match self {
            Self::Segment(segment, _) => segment.for_each_posting_frequency(key, |id, frequency| {
                out.push((id, f64::from(frequency) * idf));
            }),
            Self::Head(head, _) => {
                let mut ids = Vec::new();
                head.postings.ids(key, &mut ids);
                for id in ids {
                    let frequency = if scored {
                        let document = head.forward.get(id).expect("head posting has a record");
                        document
                            .terms
                            .binary_search_by(|candidate| candidate.term.as_str().cmp(key))
                            .map_or(0, |at| document.terms[at].freq)
                    } else {
                        1
                    };
                    out.push((id, f64::from(frequency) * idf));
                }
            }
        }
    }

    /// The union of `keys`' hits, ascending by id, scores added.
    fn union_hits(
        &self,
        keys: &[(String, f64)],
        scored: bool,
    ) -> Hits {
        let mut all = Hits::new();
        let mut runs = 0;
        for (key, idf) in keys {
            let before = all.len();
            self.key_hits(key, *idf, scored, &mut all);
            runs += usize::from(all.len() > before);
        }
        if runs > 1 {
            all.sort_unstable_by_key(|hit| hit.0);
            all.dedup_by(|later, earlier| {
                let same = later.0 == earlier.0;
                if same {
                    earlier.1 += later.1;
                }
                same
            });
        }
        all
    }

    fn deleted(
        &self,
        id: u64,
    ) -> bool {
        match self {
            Self::Segment(_, deleted) => deleted.contains(id),
            Self::Head(_, deleted) => deleted.is_some_and(|deleted| deleted.contains(id)),
        }
    }

    fn maximum_frequency(
        &self,
        id: u64,
    ) -> u32 {
        match self {
            Self::Segment(segment, _) => segment.document_statistics(id).expect("held").0,
            Self::Head(head, _) => head.forward.get(id).expect("held").max_freq,
        }
    }

    /// For each of `tokens`, its positions in each document of `wanted` (ascending).
    fn positions(
        &self,
        tokens: &[String],
        wanted: &[u64],
    ) -> Vec<Vec<Vec<u32>>> {
        let mut out = vec![vec![Vec::new(); wanted.len()]; tokens.len()];
        for (slot, token) in tokens.iter().enumerate() {
            match self {
                Self::Segment(segment, _) => segment.positions_in(token, wanted, |at, positions| {
                    out[slot][at] = positions.to_vec();
                }),
                Self::Head(head, _) => {
                    for (at, id) in wanted.iter().enumerate() {
                        let document = head.forward.get(*id).expect("held");
                        if let Ok(found) = document
                            .terms
                            .binary_search_by(|candidate| candidate.term.as_str().cmp(token))
                        {
                            out[slot][at] = document.terms[found].positions.to_vec();
                        }
                    }
                }
            }
        }
        out
    }
}

fn intersect(
    left: &Hits,
    right: &Hits,
) -> Hits {
    let mut out = Hits::with_capacity(left.len().min(right.len()));
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push((left[i].0, left[i].1 + right[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn idf(
    live: u64,
    df: u64,
) -> f64 {
    (1.0 + (live + 1) as f64 / df as f64).log2().floor()
}

/// The live documents matching `query`, ascending by id. `terms_with_prefix` lists the version's
/// terms starting with a prefix (the term table's own range scan; [`TermsOps`] has none).
pub fn search<B: Backend>(
    version: &Version<B>,
    query: &Query,
    scored: bool,
    terms_with_prefix: impl Fn(&B::Terms, &str) -> Vec<String>,
) -> Hits {
    // Plan: every key with its idf; a key no live document holds is dropped.
    let weigh = |keys: &[String]| -> Vec<(String, f64)> {
        keys.iter()
            .filter_map(|key| {
                let df = version.document_frequency(key);
                (df > 0).then(|| (key.clone(), idf(version.live_documents, df)))
            })
            .collect()
    };
    let children: Vec<Vec<(String, f64)>> = match query {
        Query::Term(keys) => vec![weigh(keys)],
        Query::And(children) | Query::Or(children) => {
            let mut weighed: Vec<Vec<(String, f64)>> = children.iter().map(|keys| weigh(keys)).collect();
            if matches!(query, Query::And(_)) {
                if weighed.iter().any(Vec::is_empty) {
                    return Hits::new();
                }
                // Rarest child first.
                weighed.sort_by_key(|keys| keys.iter().map(|(key, _)| version.document_frequency(key)).sum::<u64>());
            }
            weighed
        }
        Query::Phrase(tokens) => {
            let weighed: Vec<Vec<(String, f64)>> =
                tokens.iter().map(|token| weigh(std::slice::from_ref(token))).collect();
            if weighed.iter().any(Vec::is_empty) {
                return Hits::new();
            }
            weighed
        }
        Query::Prefix(prefix) => {
            let mut terms = terms_with_prefix(&version.terms, prefix);
            terms.extend(version.delta_terms_with_prefix(prefix));
            terms.sort_unstable();
            terms.dedup();
            vec![weigh(&terms)]
        }
    };
    let mut places: Vec<Place<'_, B>> = version
        .containers
        .iter()
        .map(|container| match &container.data {
            ContainerData::Frozen(head) => Place::Head(head, Some(&container.deleted)),
            ContainerData::Sealed(segment) => Place::Segment(segment, &container.deleted),
        })
        .collect();
    places.push(Place::Head(&version.head, None));

    let mut out = Hits::new();
    for place in &places {
        let mut hits = match query {
            Query::Term(_) | Query::Prefix(_) => place.union_hits(&children[0], scored),
            Query::Or(_) => {
                let all: Vec<(String, f64)> = children.iter().flatten().cloned().collect();
                // A key two children share counts once per child, as their union would.
                place.union_hits(&all, scored)
            }
            Query::And(_) => {
                let mut hits = place.union_hits(&children[0], scored);
                for child in &children[1..] {
                    if hits.is_empty() {
                        break;
                    }
                    hits = intersect(&hits, &place.union_hits(child, scored));
                }
                hits
            }
            Query::Phrase(tokens) => {
                // Rarest token first for the candidate set.
                let mut order: Vec<usize> = (0..tokens.len()).collect();
                order.sort_by_key(|&slot| version.document_frequency(&tokens[slot]));
                let mut hits = place.union_hits(&children[order[0]], scored);
                for &slot in &order[1..] {
                    if hits.is_empty() {
                        break;
                    }
                    hits = intersect(&hits, &place.union_hits(&children[slot], scored));
                }
                if !hits.is_empty() {
                    let wanted: Vec<u64> = hits.iter().map(|hit| hit.0).collect();
                    let positions = place.positions(tokens, &wanted);
                    let mut at = 0;
                    hits.retain(|_| {
                        let here = at;
                        at += 1;
                        positions[0][here].iter().any(|&first| {
                            positions
                                .iter()
                                .zip(first..)
                                .skip(1)
                                .all(|(next, want)| next[here].binary_search(&want).is_ok())
                        })
                    });
                }
                hits
            }
        };
        hits.retain(|hit| !place.deleted(hit.0));
        if scored {
            for hit in &mut hits {
                hit.1 /= f64::from(place.maximum_frequency(hit.0).max(1));
            }
        }
        out.append(&mut hits);
    }
    out.sort_unstable_by_key(|hit| hit.0);
    out
}

/// [`search`]'s `terms_with_prefix` for the `imbl` term table.
pub fn imbl_terms_with_prefix(
    terms: &imbl::OrdMap<super::Term, u64>,
    prefix: &str,
) -> Vec<String> {
    terms
        .range(super::Term::from(prefix)..)
        .take_while(|(term, _)| term.starts_with(prefix))
        .map(|(term, _)| term.to_string())
        .collect()
}
