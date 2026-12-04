//! Spike P2, test (b), native side: build an index with churn, run named query shapes on it and
//! write the corpus, the queries as RediSearch strings and the native hits to a JSON file.
//! `spike/p2/differential.py` loads the same live documents into Rust `main`, runs the strings
//! through `db.idx.fulltext.queryNodes` and compares.
//!
//! ```text
//! FTD_OUT=/tmp/case.json FTD_SEED=1 FTD_DOCUMENTS=2000 FTD_VOCABULARY=300 \
//! FTD_WEIGHTS=1,3 FTD_ORDER=1,0 FTD_QUERIES=25 FTD_SEAL=4000 \
//!   cargo test --release -p graph ftspike_differential_emit -- --ignored --nocapture
//! ```
//!
//! `FTD_WEIGHTS` is per field as declared; `FTD_ORDER` lists the declared fields in the order
//! the reference lays them out in its position space (which it picks at random for every write
//! query, see the findings note). The documents written out do not depend on `FTD_ORDER`, so
//! the driver runs this twice: once for the corpus, and again once it has read the order back
//! from document 0, a sentinel holding one unique word per field.

use std::fmt::Write as _;
use std::time::Instant;

use super::query::{Hit, PrefixScoring, Query};
use super::query_model::{
    Corpus, Random, SHAPES, analysed, build_with_churn, shaped_query, to_redisearch,
};

fn variable<T: std::str::FromStr>(
    name: &str,
    default: T,
) -> T {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn list(
    name: &str,
    default: &str,
) -> Vec<f64> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .map(|part| part.trim().parse().expect("a number"))
        .collect()
}

pub fn sentinel_word(declared_field: usize) -> String {
    format!("zzsentinel{}k", b"bcdfghjklm"[declared_field] as char)
}

fn uses_prefix(query: &Query) -> bool {
    match query {
        Query::Prefix(_) => true,
        Query::Term(_) | Query::Phrase(_) => false,
        Query::And(children) | Query::Or(children) => children.iter().any(uses_prefix),
        Query::Not(child) | Query::Optional(child) => uses_prefix(child),
    }
}

fn write_hits(
    out: &mut String,
    hits: &[Hit],
) {
    out.push('[');
    for (number, hit) in hits.iter().enumerate() {
        if number > 0 {
            out.push(',');
        }
        write!(out, "[{},{:?}]", hit.document, hit.score).expect("write to a string");
    }
    out.push(']');
}

#[test]
#[ignore = "driven by spike/p2/differential.py"]
fn ftspike_differential_emit() {
    let out_path = std::env::var("FTD_OUT").expect("FTD_OUT");
    let seed: u64 = variable("FTD_SEED", 1);
    let declared_weights = list("FTD_WEIGHTS", "1");
    let order: Vec<usize> = list("FTD_ORDER", "0")
        .into_iter()
        .map(|field| field as usize)
        .collect();
    assert_eq!(order.len(), declared_weights.len());
    let queries_per_shape: usize = variable("FTD_QUERIES", 25);
    let limit: usize = variable("FTD_LIMIT", 10);
    // How many hits of each query to write out (all are counted).
    let emit: usize = variable("FTD_EMIT", usize::MAX);

    let corpus = Corpus {
        documents: variable("FTD_DOCUMENTS", 2000),
        vocabulary: variable("FTD_VOCABULARY", 300),
        weights: declared_weights.clone(),
        order: order.clone(),
        longest_field: variable("FTD_LONGEST_FIELD", 8),
        allow_empty_documents: false,
        seal_tokens: variable("FTD_SEAL", 4000),
    };
    let mut random = Random::new(seed);
    let build_started = Instant::now();
    let mut built = build_with_churn(&mut random, &corpus);
    let sentinel: Vec<String> = (0..order.len()).map(sentinel_word).collect();
    built.index.apply(0, Some(analysed(&sentinel, &corpus)));
    built.live.insert(0, (0, sentinel));
    let build_seconds = build_started.elapsed().as_secs_f64();

    let index = &built.index;
    let segment_documents: usize = index
        .segments
        .iter()
        .map(|held| held.segment.doc_count())
        .sum();
    let mut out = String::new();
    write!(
        out,
        "{{\"seed\":{seed},\"weights\":{declared_weights:?},\"order\":{order:?},\
         \"live\":{},\"segments\":{},\"head_documents\":{},\"dead_in_segments\":{},\
         \"updates\":{},\"deletes\":{},\"terms\":{},\"segment_bytes\":{},\"build_seconds\":{build_seconds:.3},\n\"documents\":[",
        built.live.len(),
        index.segments.len(),
        index.head_docs,
        segment_documents + index.head_docs - built.live.len(),
        built.updates,
        built.deletes,
        super::backends::TermsOps::len(&index.terms),
        index.segment_bytes(),
    )
    .expect("write to a string");
    for (number, (id, fields)) in built.live.iter().enumerate() {
        if number > 0 {
            out.push(',');
        }
        write!(out, "\n[{id},{fields:?}]").expect("write to a string");
    }
    out.push_str("],\n\"queries\":[");
    let mut first = true;
    for shape in SHAPES {
        for _ in 0..queries_per_shape {
            let query = shaped_query(&mut random, &built, shape);
            // Timed once each, cold: the full hit list, then the best `limit`.
            let started = Instant::now();
            let hits = index.search(&query, None, PrefixScoring::FirstExpansion);
            let all_nanoseconds = started.elapsed().as_nanos();
            let started = Instant::now();
            let top = index.search(&query, Some(limit), PrefixScoring::FirstExpansion);
            let top_nanoseconds = started.elapsed().as_nanos();
            assert_eq!(top.as_slice(), &hits[..limit.min(hits.len())]);
            if !first {
                out.push(',');
            }
            first = false;
            write!(
                out,
                "\n{{\"shape\":{shape:?},\"query\":{:?},\"all_nanoseconds\":{all_nanoseconds},\
                 \"top_nanoseconds\":{top_nanoseconds},\"count\":{},\"hits\":",
                to_redisearch(&query),
                hits.len()
            )
            .expect("write to a string");
            write_hits(&mut out, &hits[..emit.min(hits.len())]);
            if uses_prefix(&query) {
                out.push_str(",\"hits_all_expansions\":");
                let hits = index.search(&query, None, PrefixScoring::AllExpansions);
                write_hits(&mut out, &hits[..emit.min(hits.len())]);
            }
            out.push('}');
        }
    }
    out.push_str("]}\n");
    std::fs::write(&out_path, out).expect("write FTD_OUT");
    eprintln!(
        "ftspike_differential_emit: seed {seed}, {} live documents in {} segments and a head of \
         {}, {} dead documents left in segments, built in {build_seconds:.2}s -> {out_path}",
        built.live.len(),
        index.segments.len(),
        index.head_docs,
        segment_documents + index.head_docs - built.live.len(),
    );
}
