# Native full-text index claims

- Module: `graph/src/index/fulltext/` (new; the native full-text index, its analyser and its query parser)
- ADR: [docs/adr/0002-native-fulltext-index.md](../../docs/adr/0002-native-fulltext-index.md)
- Lean: `proofs/fulltext/FalkorFulltext/Claims.lean`

Terms used below:

- **The documents of a version**: for each node of the index's label (or edge of its type) in
  that graph version that holds a string in at least one indexed attribute, the analysis of those
  strings, field after field in the index's field order, under the index's settings and the field
  list of the generation that answers. A string with no token (empty, separators or stopwords
  only) still makes a document, with no token; it matches `*`, `-x` and `~x`, scores 0, and counts
  in N. Other values (numbers, booleans, lists, lists of strings) are not indexed.
- **RediSearch** is the library the Rust engine links today: the `falkordb/llapi-extensions-8.6`
  fork at ea1a6f40 (`deps/native-deps.lock`), queried as the engine does
  (`RediSearch_IterateQuery`, dialect 1, the TFIDF scorer, no default stopwords). **Fresh
  RediSearch** is a RediSearch index built from scratch from the same documents: it holds no
  deleted document, so its statistics are exact.
- **Index size**: the number of live documents.

## Claims

### FT-1

A full-text index answers queries exactly when it is ready; a complete build makes it ready,
and it stays ready. An answer holds exactly the entities whose document in the reader's version
matches the query, each once, as the reference in `Claims.lean` defines matching: commits the
version does not contain, maintenance planned on an older index, and batches read from an older
version never change which entities match.

Needs: proved on a design model

Checked by: not yet

### FT-2

An answer depends only on the documents of the reader's version and on the query: two histories
that leave the same documents, when both answer, give the same entities, in the same order, with
bit-identical scores. So a version always answers a query the same way, and so does a replica.

Needs: proved on a design model

Checked by: not yet

### FT-3

An answer lists its entities in strictly ascending entity id order. Ranking by score is the
query's `ORDER BY score DESC`, so rows with equal scores come in id order (RediSearch gives them
in its insertion order).

Needs: proved on a design model

Checked by: not yet

### FT-4

A result's score is RediSearch's TFIDF: `raw(root) / maxFreq(doc) / slop(root)`, where `raw` is
`weight · freq · idf` for a term and `weight · Σ raw(children)` for an intersection or union, and
`idf(t) = floor(log2(1 + N / df(t)))`, computed from the reader's version: `N` is its number of
live documents plus one, `df(t)` the number of its live documents holding `t`. `freq`, `maxFreq`
and `slop(root)` are as RediSearch computes them (design document, sections 2.2 and 2.3), except
that vector fields add nothing to `maxFreq`. Every score is finite and not negative.

Needs: tested

Checked by: not yet

### FT-5

For every language RediSearch supports with a Snowball stemmer, the analyser produces the same
terms, stems, phonetic codes, positions, term frequencies, field masks and `maxFreq` as
RediSearch, for the same strings and the same settings (language, stopwords, `nostem`,
`phonetic`, `weight`), with one difference: a token longer than 128 bytes after lowercasing is cut
at the last character boundary at or before 128 bytes, so every term is valid UTF-8 (RediSearch
cuts at byte 128). `CREATE FULLTEXT INDEX` with a language that has no Snowball stemmer (for
example `chinese`) is refused with an error.

Needs: tested

Checked by: not yet

### FT-6

Every query string that fresh RediSearch accepts and that uses only text clauses (terms, `|`,
implicit AND, `-`, `~`, quotes, `*` prefix, suffix and infix, `%` fuzzy of distance 1 to 3,
`@field:` and `@f1|f2:`, the attributes `$weight`, `$slop`, `$inorder` and `$phonetic`, a lone
`*`) parses to a query that matches the same entities as fresh RediSearch, with three
exceptions, each refused with an error: a `$weight` that is not a finite number of at least 0; a
`$slop` or `$inorder` on an intersection that holds a negation or an optional clause anywhere
below it; a field the index does not have. A string fresh RediSearch rejects is refused,
and so is a tag, numeric or geo clause, with an error that says which kind of clause it is. Where a
flow test pins an error text, the text is kept.

Needs: tested

Checked by: not yet

### FT-7

On every full-text query in `tests/flow`, and on random corpora and queries against fresh
RediSearch on labels with no vector index, every score equals RediSearch's to within 1e-9
relative. Ordering by score therefore gives RediSearch's order, except among results whose scores
are within 1e-9 of each other, which come in ascending id order here (FT-3) and in insertion order
there. Flow tests that pin exact scores pass unchanged. Where RediSearch still counts deleted documents it has not collected,
its scores may differ and FT-4 is what holds.

Needs: tested

Checked by: not yet

### FT-8

While an index's first build runs, its queries are refused with the error "The fulltext index on
'<label>' is under construction". While a rebuild that adds or drops a field runs, queries are
answered from the previous field list, kept up to date by every commit; a second field change
during a rebuild replaces the rebuild, and the previous field list keeps answering. Builds never
block writes. A query on a label with no full-text index is refused with an error. FT-1 holds for
every answer, including those from the previous field list during a rebuild.

Needs: tested

Checked by: not yet

### FT-9

Saving a graph and loading it back gives full-text indexes that answer every query as before the
save (FT-2). The loading engine adopts a saved index only if its format version and analyser
fingerprint are equal to its own and its checksum holds; otherwise, and for an index saved while
it was building and an RDB that holds no saved index, it rebuilds the index from the graph before
the graph serves queries, as the engine does today.

Needs: tested

Checked by: not yet

### FT-10

Forking a graph version costs a constant amount of work per full-text index, whatever the index
size. A commit costs work in proportion to the tokens of the old and new strings of the entities
it changes, times the logarithm of the index size, and never in proportion to the index size. The
benchmark covers index sizes from 10^4 to 10^7.

Needs: benchmarked

Checked by: not yet

### FT-11

On the full-text corpus that `bench/` gains with this feature, for a ready index with no rebuild
running, the index's memory is at most that of the C engine's RediSearch index for the same data,
and full-text query p99 latency and single-entity write p99 latency are at most the C engine's.

Needs: benchmarked

Checked by: not yet

### FT-12

`db.indexes()` reports a full-text index's label, fields, field options, language, stopwords,
entity type and status in today's format, and `GRAPH.MEMORY` counts its memory, each shared part
once per graph.

Needs: tested

Checked by: not yet

## Assumptions

- The analyser's Snowball stemmers and Double Metaphone produce the same output as the libstemmer
  and the Double Metaphone code that RediSearch links, for the languages FT-5 covers. FT-5's tests
  check it on corpora; it is not proved here.
- `Arc` sharing and the `MvccGraph` commit protocol behave as `proofs/search_concurrency` and
  `proofs/versioned_matrix` prove them to: a published version is never changed in place, and a
  commit refused as stale publishes nothing. This is what keeps a refused or abandoned fork out of
  every answer; FT-1's statement takes it as given.
- Rust's `f64` arithmetic is IEEE 754 binary64 with no contraction into fused multiply-adds on
  every build the engine ships, so the same operands in the same order give the same bits on a
  primary and its replicas (FT-2).

## Non-goals

- Numeric, tag, geo and vector clauses in full-text queries; vector indexes stay on RediSearch.
- RediSearch's query dialects 2 to 4, `w'...'` wildcard patterns, synonyms, highlighting and
  summaries, the Chinese tokenizer, and a BM25 scorer. BM25 and a Lucene-style query API are
  later work with their own ADR.
- Scores equal to RediSearch's while RediSearch counts deleted documents it has not collected.
- Sorting results by score inside the index: answers stream in id order (FT-3), and the query's
  `ORDER BY` sorts.
- Promising that a build finishes under any write load: builds are retried when overtaken, and
  FT-8's tests show they finish under the tested loads only.
- Changes to the replication wire: replicas keep deriving index changes from entity effects.
- A full-text index stored partly on disk. The segment format is designed to allow it (ADR 0002).
