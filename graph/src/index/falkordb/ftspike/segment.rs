//! A sealed segment, compact enough that its memory per document is a fair stand-in for the
//! design's byte image: a sorted term blob, postings as varints (id delta, freq, position
//! deltas), and per document its maxFreq and its term ordinals (delta varints).

use std::collections::HashMap;

use arcstr::ArcStr;

use super::{DeleteSet, Doc, Term};

pub struct Segment {
    term_bytes: Box<[u8]>,
    term_off: Box<[u32]>, // len = terms + 1
    df: Box<[u32]>,
    post_off: Box<[u64]>, // len = terms + 1
    postings: Box<[u8]>,
    doc_ids: Box<[u64]>,
    doc_max: Box<[u32]>,
    doc_tokens: Box<[u32]>,
    doc_off: Box<[u64]>, // len = docs + 1
    doc_terms: Box<[u8]>,
}

fn put_varint(
    out: &mut Vec<u8>,
    mut v: u64,
) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(
    b: &[u8],
    at: &mut usize,
) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let byte = b[*at];
        *at += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return v;
        }
        shift += 7;
    }
}

struct Building {
    bytes: Vec<u8>,
    last: u64,
    df: u32,
}

impl Segment {
    /// Documents in strictly ascending id order.
    pub fn build<'a>(docs: impl Iterator<Item = (u64, &'a Doc)>) -> Self {
        let mut per_term: HashMap<Term, Building, ahash::RandomState> = HashMap::default();
        let mut ids = Vec::new();
        let mut maxes = Vec::new();
        let mut token_counts = Vec::new();
        let mut doc_term_lists: Vec<Vec<Term>> = Vec::new();
        for (id, doc) in docs {
            ids.push(id);
            maxes.push(doc.max_freq);
            token_counts.push(doc.tokens);
            let mut list = Vec::with_capacity(doc.terms.len());
            for t in &doc.terms {
                let b = per_term.entry(t.term.clone()).or_insert_with(|| Building {
                    bytes: Vec::new(),
                    last: 0,
                    df: 0,
                });
                put_varint(&mut b.bytes, id - b.last);
                b.last = id;
                b.df += 1;
                put_varint(&mut b.bytes, u64::from(t.freq));
                let mut prev = 0;
                for &p in t.positions.iter() {
                    put_varint(&mut b.bytes, u64::from(p - prev));
                    prev = p;
                }
                list.push(t.term.clone());
            }
            doc_term_lists.push(list);
        }
        let mut terms: Vec<(Term, Building)> = per_term.into_iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut ordinal: HashMap<Term, u32, ahash::RandomState> = HashMap::default();
        ordinal.reserve(terms.len());
        let mut term_bytes = Vec::new();
        let mut term_off = vec![0u32];
        let mut df = Vec::with_capacity(terms.len());
        let mut post_off = vec![0u64];
        let mut postings = Vec::new();
        for (i, (t, b)) in terms.into_iter().enumerate() {
            term_bytes.extend_from_slice(t.as_bytes());
            term_off.push(term_bytes.len() as u32);
            df.push(b.df);
            postings.extend_from_slice(&b.bytes);
            post_off.push(postings.len() as u64);
            ordinal.insert(t, i as u32);
        }
        let mut doc_off = vec![0u64];
        let mut doc_terms = Vec::new();
        for list in doc_term_lists {
            let mut prev = 0u32;
            for t in list {
                let o = ordinal[&t];
                put_varint(&mut doc_terms, u64::from(o - prev));
                prev = o;
            }
            doc_off.push(doc_terms.len() as u64);
        }
        Self {
            term_bytes: term_bytes.into(),
            term_off: term_off.into(),
            df: df.into(),
            post_off: post_off.into(),
            postings: postings.into(),
            doc_ids: ids.into(),
            doc_max: maxes.into(),
            doc_tokens: token_counts.into(),
            doc_off: doc_off.into(),
            doc_terms: doc_terms.into(),
        }
    }

    pub fn term_count(&self) -> usize {
        self.df.len()
    }

    pub fn doc_count(&self) -> usize {
        self.doc_ids.len()
    }

    fn term(
        &self,
        i: usize,
    ) -> &str {
        let b = &self.term_bytes[self.term_off[i] as usize..self.term_off[i + 1] as usize];
        // Built from `str`s only.
        unsafe { std::str::from_utf8_unchecked(b) }
    }

    fn find_term(
        &self,
        term: &str,
    ) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.term_count());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.term(mid).cmp(term) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn terms_with_df(&self) -> impl Iterator<Item = (Term, u64)> + '_ {
        (0..self.term_count()).map(|i| (ArcStr::from(self.term(i)), u64::from(self.df[i])))
    }

    /// The terms of document `id`, if this segment holds it.
    pub fn for_each_doc_term(
        &self,
        id: u64,
        mut f: impl FnMut(&str),
    ) {
        let Ok(d) = self.doc_ids.binary_search(&id) else {
            return;
        };
        let (mut at, end) = (self.doc_off[d] as usize, self.doc_off[d + 1] as usize);
        let mut o = 0u64;
        while at < end {
            o += get_varint(&self.doc_terms, &mut at);
            f(self.term(o as usize));
        }
    }

    /// `(id, freq, maxFreq)` for every document holding `term`, ascending.
    pub fn for_each_posting(
        &self,
        term: &str,
        mut f: impl FnMut(u64, u32, u32),
    ) {
        let Some(i) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (self.post_off[i] as usize, self.post_off[i + 1] as usize);
        let mut id = 0u64;
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let freq = get_varint(&self.postings, &mut at) as u32;
            for _ in 0..freq {
                get_varint(&self.postings, &mut at);
            }
            let d = self.doc_ids.binary_search(&id).expect("posting of a held doc");
            f(id, freq, self.doc_max[d]);
        }
    }

    // ---- spike P1 additions ------------------------------------------------------------------

    /// P4: tokens of every document this segment holds (deleted or not).
    pub fn total_tokens(&self) -> u64 {
        self.doc_tokens.iter().map(|&t| u64::from(t)).sum()
    }

    /// Every document id this segment holds (deleted or not), ascending.
    pub fn document_ids(&self) -> &[u64] {
        &self.doc_ids
    }

    /// `(maximum term frequency, token count)` of document `id`, if this segment holds it.
    pub fn document_statistics(
        &self,
        id: u64,
    ) -> Option<(u32, u32)> {
        let slot = self.doc_ids.binary_search(&id).ok()?;
        Some((self.doc_max[slot], self.doc_tokens[slot]))
    }

    /// `(id, frequency, maximum frequency, positions)` for every document holding `term`,
    /// ascending by id.
    pub fn for_each_posting_with_positions(
        &self,
        term: &str,
        mut visit: impl FnMut(u64, u32, u32, &[u32]),
    ) {
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        let mut positions = Vec::new();
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            positions.clear();
            let mut position = 0u32;
            for _ in 0..frequency {
                position += get_varint(&self.postings, &mut at) as u32;
                positions.push(position);
            }
            let slot = self.doc_ids.binary_search(&id).expect("posting of a held doc");
            visit(id, frequency, self.doc_max[slot], &positions);
        }
    }

    /// Merge `inputs`, keeping only the documents their delete sets do not hold. Works on the
    /// encoded postings (position bytes are copied, never decoded). `None` when no document
    /// survives. The caller guarantees a document id is live in at most one input (D1).
    pub fn merge(inputs: &[(&Segment, &DeleteSet)]) -> Option<Self> {
        // (id, input, slot in the input), ascending by id.
        let mut documents: Vec<(u64, usize, usize)> = Vec::new();
        for (input, (segment, deleted)) in inputs.iter().enumerate() {
            for (slot, &id) in segment.doc_ids.iter().enumerate() {
                if !deleted.contains(id) {
                    documents.push((id, input, slot));
                }
            }
        }
        if documents.is_empty() {
            return None;
        }
        documents.sort_unstable();
        for pair in documents.windows(2) {
            assert_ne!(pair[0].0, pair[1].0, "document live in two merge inputs (D1)");
        }

        // The union of the dictionaries, in term order.
        let mut union: std::collections::BTreeMap<&str, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for (input, (segment, _)) in inputs.iter().enumerate() {
            for ordinal in 0..segment.term_count() {
                union.entry(segment.term(ordinal)).or_default().push((input, ordinal));
            }
        }
        const DROPPED: u32 = u32::MAX;
        let mut new_ordinal: Vec<Vec<u32>> = inputs
            .iter()
            .map(|(segment, _)| vec![DROPPED; segment.term_count()])
            .collect();

        let mut term_bytes = Vec::new();
        let mut term_off = vec![0u32];
        let mut df = Vec::new();
        let mut post_off = vec![0u64];
        let mut postings = Vec::new();
        // (id, frequency, encoded position deltas)
        let mut entries: Vec<(u64, u32, &[u8])> = Vec::new();
        for (term, sources) in &union {
            entries.clear();
            for &(input, ordinal) in sources {
                let (segment, deleted) = inputs[input];
                let (mut at, end) = (
                    segment.post_off[ordinal] as usize,
                    segment.post_off[ordinal + 1] as usize,
                );
                let mut id = 0u64;
                while at < end {
                    id += get_varint(&segment.postings, &mut at);
                    let frequency = get_varint(&segment.postings, &mut at) as u32;
                    let positions_start = at;
                    for _ in 0..frequency {
                        get_varint(&segment.postings, &mut at);
                    }
                    if !deleted.contains(id) {
                        entries.push((id, frequency, &segment.postings[positions_start..at]));
                    }
                }
            }
            if entries.is_empty() {
                continue;
            }
            entries.sort_unstable_by_key(|entry| entry.0);
            let ordinal = df.len() as u32;
            for &(input, old) in sources {
                new_ordinal[input][old] = ordinal;
            }
            let mut last = 0u64;
            for &(id, frequency, position_bytes) in &entries {
                put_varint(&mut postings, id - last);
                last = id;
                put_varint(&mut postings, u64::from(frequency));
                postings.extend_from_slice(position_bytes);
            }
            term_bytes.extend_from_slice(term.as_bytes());
            term_off.push(term_bytes.len() as u32);
            df.push(entries.len() as u32);
            post_off.push(postings.len() as u64);
        }

        let mut doc_ids = Vec::with_capacity(documents.len());
        let mut doc_max = Vec::with_capacity(documents.len());
        let mut doc_tokens = Vec::with_capacity(documents.len());
        let mut doc_off = vec![0u64];
        let mut doc_terms = Vec::new();
        for &(id, input, slot) in &documents {
            let segment = inputs[input].0;
            doc_ids.push(id);
            doc_max.push(segment.doc_max[slot]);
            doc_tokens.push(segment.doc_tokens[slot]);
            let (mut at, end) = (
                segment.doc_off[slot] as usize,
                segment.doc_off[slot + 1] as usize,
            );
            let mut old = 0u64;
            let mut previous = 0u32;
            while at < end {
                old += get_varint(&segment.doc_terms, &mut at);
                let ordinal = new_ordinal[input][old as usize];
                assert_ne!(ordinal, DROPPED, "term of a live document dropped by the merge");
                put_varint(&mut doc_terms, u64::from(ordinal - previous));
                previous = ordinal;
            }
            doc_off.push(doc_terms.len() as u64);
        }
        Some(Self {
            term_bytes: term_bytes.into(),
            term_off: term_off.into(),
            df: df.into(),
            post_off: post_off.into(),
            postings: postings.into(),
            doc_ids: doc_ids.into(),
            doc_max: doc_max.into(),
            doc_tokens: doc_tokens.into(),
            doc_off: doc_off.into(),
            doc_terms: doc_terms.into(),
        })
    }

    // ---- spike P5 additions: what the minimal query path reads --------------------------------

    /// `(id, frequency)` for every document holding `term`, ascending; positions are stepped
    /// over, and nothing is looked up per document.
    pub fn for_each_posting_frequency(
        &self,
        term: &str,
        mut visit: impl FnMut(u64, u32),
    ) {
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        while at < end {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            for _ in 0..frequency {
                while self.postings[at] >= 0x80 {
                    at += 1;
                }
                at += 1;
            }
            visit(id, frequency);
        }
    }

    /// The positions of `term` in each document of `wanted` (ascending) that holds it: `visit`
    /// gets the index in `wanted` and the positions. Positions of other documents are stepped
    /// over undecoded.
    pub fn positions_in(
        &self,
        term: &str,
        wanted: &[u64],
        mut visit: impl FnMut(usize, &[u32]),
    ) {
        let Some(ordinal) = self.find_term(term) else {
            return;
        };
        let (mut at, end) = (
            self.post_off[ordinal] as usize,
            self.post_off[ordinal + 1] as usize,
        );
        let mut id = 0u64;
        let mut next = 0usize;
        let mut positions = Vec::new();
        while at < end && next < wanted.len() {
            id += get_varint(&self.postings, &mut at);
            let frequency = get_varint(&self.postings, &mut at) as u32;
            while next < wanted.len() && wanted[next] < id {
                next += 1;
            }
            if next < wanted.len() && wanted[next] == id {
                positions.clear();
                let mut position = 0u32;
                for _ in 0..frequency {
                    position += get_varint(&self.postings, &mut at) as u32;
                    positions.push(position);
                }
                visit(next, &positions);
            } else {
                for _ in 0..frequency {
                    while self.postings[at] >= 0x80 {
                        at += 1;
                    }
                    at += 1;
                }
            }
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.term_bytes.len()
            + self.term_off.len() * 4
            + self.df.len() * 4
            + self.post_off.len() * 8
            + self.postings.len()
            + self.doc_ids.len() * 8
            + self.doc_max.len() * 4
            + self.doc_tokens.len() * 4
            + self.doc_off.len() * 8
            + self.doc_terms.len()
    }
}
