//! Spike P2: the segment reader against the segment writer.

use std::sync::Arc;

use super::query_model::{Random, random_text};
use super::segment::{BLOCK_DOCUMENTS, Segment};
use super::{Doc, analyse_weighted};

fn random_documents(
    random: &mut Random,
    count: usize,
    vocabulary: usize,
) -> Vec<(u64, Arc<Doc>)> {
    let mut id = 0u64;
    (0..count)
        .map(|_| {
            // Sparse, strictly ascending ids, some far apart.
            let widest_gap = if random.below(20) == 0 { 100_000 } else { 4 };
            id += 1 + random.below(widest_gap);
            let first = random_text(random, vocabulary, 0, 12);
            let second = random_text(random, vocabulary, 0, 6);
            let document = analyse_weighted([(first.as_str(), 1.0), (second.as_str(), 3.0)]);
            (id, Arc::new(document))
        })
        .collect()
}

/// `(document, frequency, positions)` of `term`, straight from the analysed documents.
fn expected_postings(
    documents: &[(u64, Arc<Doc>)],
    term: &str,
) -> Vec<(u64, u32, Vec<u32>)> {
    documents
        .iter()
        .filter_map(|(id, document)| {
            let slot = document
                .terms
                .binary_search_by(|entry| entry.term.as_str().cmp(term))
                .ok()?;
            let entry = &document.terms[slot];
            Some((*id, entry.freq, entry.positions.to_vec()))
        })
        .collect()
}

#[test]
fn segment_round_trip() {
    let mut terms_checked = 0;
    let mut postings_checked = 0;
    let mut seeks_checked = 0;
    let mut blocks_skipped = 0;
    for seed in 0..40 {
        let mut random = Random::new(seed);
        let count = [0, 1, 5, 127, 128, 129, 600, 3000][seed as usize % 8];
        let vocabulary = [3, 30, 400][seed as usize % 3];
        let documents = random_documents(&mut random, count, vocabulary);
        let segment = Segment::build(documents.iter().map(|(id, document)| (*id, &**document)));
        assert_eq!(segment.doc_count(), documents.len());

        // The dictionary: every term once, sorted, with its exact df.
        let mut expected_terms: Vec<String> = documents
            .iter()
            .flat_map(|(_, document)| document.terms.iter().map(|entry| entry.term.to_string()))
            .collect();
        expected_terms.sort();
        expected_terms.dedup();
        let dictionary: Vec<(String, u64)> = segment
            .terms_with_df()
            .map(|(term, df)| (term.to_string(), df))
            .collect();
        assert_eq!(
            dictionary
                .iter()
                .map(|(term, _)| term.clone())
                .collect::<Vec<_>>(),
            expected_terms
        );
        assert!(segment.postings("no-such-term").is_none());

        for (term, df) in &dictionary {
            let expected = expected_postings(&documents, term);
            assert_eq!(*df as usize, expected.len());
            terms_checked += 1;

            // Full iteration, with positions.
            let mut postings = segment.postings(term).expect("a dictionary term");
            assert_eq!(postings.document(), None);
            for (document, frequency, positions) in &expected {
                assert_eq!(postings.advance(), Some(*document));
                assert_eq!(postings.document(), Some(*document));
                assert_eq!(postings.frequency(), *frequency);
                let mut read = Vec::new();
                postings.positions(&mut read);
                assert_eq!(&read, positions);
                postings_checked += 1;
            }
            assert_eq!(postings.advance(), None);
            assert_eq!(postings.advance(), None);

            // Iteration without reading positions (they must be stepped over).
            let mut postings = segment.postings(term).expect("a dictionary term");
            for (document, _, _) in &expected {
                assert_eq!(postings.advance(), Some(*document));
            }
            assert_eq!(postings.advance(), None);

            // Seeks: ascending random targets, mixed with single steps.
            let last = expected.last().expect("df >= 1").0;
            let mut postings = segment.postings(term).expect("a dictionary term");
            let mut target = 0u64;
            let mut floor = 0usize; // expected[floor..] is what the cursor can still return
            loop {
                let divisor = 1 + random.below(40);
                target += random.below(1 + last / divisor);
                let slot = floor + expected[floor..].partition_point(|entry| entry.0 < target);
                let found = postings.seek(target);
                seeks_checked += 1;
                let Some((document, frequency, positions)) = expected.get(slot) else {
                    assert_eq!(found, None);
                    assert_eq!(postings.seek(target), None);
                    assert_eq!(postings.advance(), None);
                    break;
                };
                assert_eq!(
                    found,
                    Some(*document),
                    "seed {seed} term {term} target {target}"
                );
                assert_eq!(postings.frequency(), *frequency);
                let mut read = Vec::new();
                postings.positions(&mut read);
                assert_eq!(&read, positions);
                // Seeking at or below the current document stays put.
                assert_eq!(postings.seek(target), Some(*document));
                assert_eq!(postings.seek(0), Some(*document));
                floor = slot;
                if random.below(3) == 0 {
                    let next = postings.advance();
                    floor += 1;
                    assert_eq!(next, expected.get(floor).map(|entry| entry.0));
                    if next.is_none() {
                        break;
                    }
                }
                target = expected[floor].0 + 1;
            }
            blocks_skipped += postings.blocks_skipped;

            // One long jump from the start skips every block before the target's.
            if expected.len() > 3 * BLOCK_DOCUMENTS {
                let mut postings = segment.postings(term).expect("a dictionary term");
                let slot = expected.len() - 2;
                assert_eq!(postings.seek(expected[slot].0), Some(expected[slot].0));
                assert_eq!(postings.blocks_skipped, slot / BLOCK_DOCUMENTS);
            }
        }

        // Per document: its terms and its normaliser.
        for (id, document) in &documents {
            let mut terms = Vec::new();
            segment.for_each_doc_term(*id, |term| terms.push(term.to_string()));
            let expected: Vec<String> = document
                .terms
                .iter()
                .map(|entry| entry.term.to_string())
                .collect();
            assert_eq!(terms, expected);
            assert_eq!(segment.max_frequency(*id), Some(document.max_freq));
        }
        assert_eq!(segment.max_frequency(u64::MAX), None);
    }
    eprintln!(
        "segment_round_trip: 40 segments, {terms_checked} terms, {postings_checked} postings, \
         {seeks_checked} seeks, {blocks_skipped} blocks skipped"
    );
    assert!(blocks_skipped > 0);
}
