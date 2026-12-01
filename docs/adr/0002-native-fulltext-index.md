# ADR 0002: Replace RediSearch's full-text index with a native index versioned with the graph

- Status: Proposed
- Date: 2026-11-30
- Feature: none yet. The Feature issue and its Design Task are drafted, not posted.
- Claims: [proofs/fulltext/CLAIMS.md](../../proofs/fulltext/CLAIMS.md)

The detailed design, with the RediSearch behaviour it reproduces and the build plan, is
[docs/fulltext-index-design.md](../fulltext-index-design.md).

## Context

- **The full-text index is the last index outside MVCC that is not a vector index.** Every graph
  version clones the same `Indexer`, whose `Arc`s point at one RediSearch spec per label
  (`graph.rs`, `Graph::new_version`). A write publishes its full-text documents before the MVCC
  commit, under the write lock (`CommitOp`, `commit_deferred_indexes`), and a failed query undoes
  them by re-deriving documents from the committed version
  (`Pending::resync_published_indexes`). A reader sees the latest contents, not its version. The
  native Range index already lives inside the version and is copy-on-write
  (`index/falkordb/versioned.rs`), and #3751 makes it the default, leaving RediSearch with
  full-text and vector indexes only.
- **RediSearch's structures are made for one mutable index.** Postings are appended to the last
  block of each term in place; an update gives a document a new internal id and leaves the old one
  in every postings list until the fork garbage collector runs (every 30 s, after 100 deletes;
  `fork_gc.c` in RediSearch 2.6.23 at FalkorDB `deps/RediSearch` 311f9012). Its statistics count
  those uncollected documents, so the same data scores differently before and after a collection.
- **What callers rely on is narrow.** The Rust engine forces the TFIDF scorer
  (`src/module_init.rs`), queries through `RediSearch_IterateQuery`, which uses dialect 1, and
  declares text fields only. FalkorDB sets no stopwords by default, never builds a suffix trie, and
  persists only index definitions: every full-text index is rebuilt on load. The flow tests pin
  exact TFIDF scores (`test_index_scans.py`, test15: 1.5 and 2), stemming, phonetic matching,
  weights, custom stopwords, prefix queries and syntax errors.
- **Decisions already taken** (the designer's answers of 2026-11-30, and the team's whiteboard
  notes of 2026-11-23): port only the full-text part, behind today's API; rankings must match RediSearch,
  scores need not; a version should always give identical scores; keep phrase queries, so
  positions are always stored; the structure must serialize well and allow a later split between
  disk and memory; writes index inline, as for the Range index, and only index creation goes
  through the indexer path; persist the index in the RDB (tentative). BM25 and a Lucene-style
  query API come later.

## Decision

Build a full-text index in Rust, as a new kind of the native versioned index, and route
`CREATE FULLTEXT INDEX` and `db.idx.fulltext.*` to it. Vector indexes stay on RediSearch.

1. **Segments plus a head.** An index version is an immutable list of sealed segments, each a
   self-contained byte image (term table, postings with frequencies, field masks and positions,
   per-document lengths) with a per-segment delete set, plus a small copy-on-write head that holds
   the recent commits. Forking clones `Arc`s. Within a segment, postings are keyed by entity id.
2. **Inline writes, exact statistics.** A commit analyses the old value of each changed entity
   from the version it forked from, marks the old document deleted where it lives, and adds the
   new one to the head, in the writer's private fork. The version carries exact statistics: the
   live document count, and per term the live documents holding it. Scores come from those alone,
   so segment layout never changes a score (FT-2).
3. **Background seal and merge** run through the indexer-batch path (`commit_indexer_batch`), as
   the Range index's build does. They change no answer.
4. **RediSearch-compatible analysis, query syntax and TFIDF.** The analyser, the dialect-1 text
   grammar and the TFIDF scorer reproduce the RediSearch 8.6 library the Rust engine links today,
   where it differs from the C engine's 2.6.23 (query-side stemming in the index's language,
   Unicode lowercasing). Scores equal RediSearch's to within 1e-9 relative wherever RediSearch's
   statistics are exact,
   except that vector fields, which stay in RediSearch, no longer add to a document's `maxFreq`.
   Answers come in ascending entity id order, streamed; ranking is the query's
   `ORDER BY score`.
5. **Builds and rebuilds** use the online build of the native index. A first build refuses
   queries; a rebuild for an added or dropped field answers from the previous field list until
   it is done, as the C engine does.
6. **Persistence.** The RDB stores the segments of ready indexes (the head sealed into one) with a
   format version, an analyser fingerprint and a checksum; on any mismatch the index is rebuilt on
   load, before the graph serves queries, as today. Replicas keep deriving index changes from
   entity effects, so nothing changes on the replication wire.

## Alternatives

- **Keep RediSearch, version it from the outside.** A spec per version is a full copy; sharing
  one spec makes the answer depend on the newest commit, which is today's behaviour. RediSearch's
  fork GC also forks the whole server process. Rejected; no spike, the cost is structural.
- **Copy-on-write postings per term, RediSearch's layout made persistent.** Closest to the
  current scores, but one document touches every distinct term it holds, and each needs its tail
  block copied per commit; the in-memory block graph has no natural on-disk form. Unmeasured.
  Kept as the fallback if the head's write cost (spike S1 in the design document) is too high.
- **Version stamps on postings (Postgres style).** Breaks the rule that a published version is
  never changed in place (#3534), and readers filter dead entries until a vacuum. Rejected.
- **Adopt Tantivy.** A mature segment engine, but its writer, commit and merge threads own its
  index: one Tantivy commit per graph commit, a fork per graph fork, and refused forks do not fit
  its model, and RediSearch's analyser, grammar and TFIDF would be custom code on top anyway. Not
  spiked. It stays a candidate for the later Lucene-style API.
- **Statistics as RediSearch keeps them** (deleted documents counted until a collection).
  Rejected: scores would depend on history, and a version could not give identical scores.

## Consequences

- **Easier**: full-text queries see their own snapshot, like every other read; the publish-before-
  commit and resync paths for full-text documents go away; a refused or abandoned fork leaves no
  full-text change behind; replicas, reloads and the primary give identical answers for a version.
- **Harder**: the engine owns a tokenizer, Snowball stemming, Double Metaphone, a query parser and
  a scorer that must track RediSearch's behaviour (FT-5 to FT-7). Each commit on an indexed label
  re-analyses old values. Seal and merge add background work and a format to keep compatible.
- **Commits us to**: the claims in `proofs/fulltext/CLAIMS.md`; a differential test harness
  against RediSearch while the RediSearch path still exists; an RDB format version for segments.
- **Decided here, open to review**: RediSearch 8.6, not the C engine's 2.6.23, is the oracle
  where they differ; the idf is the binary exponent of `1 + N/df` (`floor(log2(...))`), as both
  compute it today; terms outside the
  Basic Multilingual Plane sort by code point; a custom stopword in a query still matches nothing.
- **Still open**, settled before the Build PRs that depend on them (design document, section 10):
  the persistent maps for the term table, document table and delete sets (before B4, with spike
  S1); whether persisting segments in the RDB is kept once measured (before B7, spike S3); the
  full-text field limit (B5).
