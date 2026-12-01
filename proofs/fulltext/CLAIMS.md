# Native full-text index claims

- Module: `graph/src/index/fulltext/` (new; the native full-text index, its analyser and its query parser)
- ADR: [docs/adr/0002-native-fulltext-index.md](../../docs/adr/0002-native-fulltext-index.md)
- Lean: `proofs/fulltext/FalkorFulltext/Claims.lean`

The design is in [docs/fulltext-index-design.md](../../docs/fulltext-index-design.md). "The
documents of a version" are, for each node of the index's label (or edge of its type) in that
graph version, the string values of the indexed attributes, analysed with the index's settings and
the field list of the index generation that answers. An entity with no string in any indexed
attribute has no document.

## Claims

### FT-1

Whenever a full-text query is answered, the answer holds exactly the entities whose document in
the reader's graph version matches the query, each once. A commit the version does not contain, a
fork that was never published, a background maintenance step, or an indexer batch read from an
older version never changes which entities match. Matching is defined over analysed documents and
parsed queries by the reference in `Claims.lean`: prefix, infix and fuzzy clauses expand over the
terms of the version's live documents (stem and phonetic terms included, as in RediSearch), in
code-point order, up to `MAXEXPANSIONS` (200).

Needs: proved on a design model

Checked by: not yet

### FT-2

An answer depends only on the documents of the reader's version and on the query. Two histories
that leave the same documents give the same list: the same entities, in the same order, with
bit-identical scores. So a version always answers a query the same way, and a replica or a
reloaded copy of that version answers it as the original does.

Needs: proved on a design model

Checked by: not yet

### FT-3

An answer lists its entities in ascending entity id order, and no score is NaN. Ranking by score is
left to the query (`ORDER BY score DESC`), as it is with RediSearch, which returns its own
insertion order.

Needs: proved on a design model

Checked by: not yet

### FT-4

A result's score is RediSearch's TFIDF, as the design document's "Scoring" section states it,
computed from the exact statistics of the reader's version: the number of live documents plus one,
and for each term the number of live documents that hold it. Deleted and replaced documents count
nowhere.

Needs: tested

Checked by: not yet

### FT-5

For every language RediSearch supports with a Snowball stemmer, the analyser produces the same
words, stems, phonetic codes and positions as the RediSearch 8.6 library the engine links today,
for the same text and the same index settings (language, stopwords, `nostem`, `phonetic`). Text
RediSearch would truncate or drop (tokens over 128 bytes, control characters) is truncated or
dropped the same way.

Needs: tested

Checked by: not yet

### FT-6

Every query string RediSearch's dialect 1 accepts and that uses only text clauses (terms, `|`,
implicit AND, `-`, `~`, quotes, `*` prefix, suffix and infix, `%` fuzzy of distance 1 to 3,
`@field:` and `@f1|f2:`, the attributes `$weight`, `$slop`, `$inorder` and `$phonetic`, and a lone
`*`) parses to a query that matches the same entities as RediSearch on the same documents, once
RediSearch's garbage collector has removed every deleted document (before that, its dictionary
still holds their terms and its expansions can differ). A string
RediSearch rejects is rejected. A tag, numeric or geo clause is rejected with an error that names
it, never answered.

Needs: tested

Checked by: not yet

### FT-7

On every full-text query in `tests/flow`, and on random corpora and queries where every deleted
document has been collected by RediSearch's garbage collector, ordering the answer by score gives
the same ranking as RediSearch: the same entities, and any two results ordered the same way. Scores
need not be equal. Where RediSearch still counts uncollected deletes, rankings may differ, and FT-4
holds.

Needs: tested

Checked by: not yet

### FT-8

While an index's first build runs, its queries are refused with an error that says the index is
under construction. While a rebuild that adds or drops a field runs, queries are answered from the
previous field list, kept up to date with every commit, until the rebuild is done. A build or
rebuild finishes while writes continue, and its first answer satisfies FT-1.

Needs: tested

Checked by: not yet

### FT-9

Saving a graph and loading it back gives full-text indexes that answer every query as before the
save (FT-2). A saved index whose format or analyser settings the loading engine does not accept is
rebuilt from the graph, under FT-8, and never answers from the saved data.

Needs: tested

Checked by: not yet

### FT-10

Forking a graph version costs a constant amount of work per full-text index, whatever its size. A
commit costs work in proportion to the tokens of the old and new values of the entities it changes,
times the logarithm of the index size, and never in proportion to the index size.

Needs: benchmarked

Checked by: not yet

### FT-11

On the `bench/` full-text corpus, the index's memory is at most that of the C engine's RediSearch
index for the same data, and full-text query p99 latency and single-entity write p99 latency are at
most the C engine's.

Needs: benchmarked

Checked by: not yet

## Assumptions

- The analyser's Snowball stemmers produce the same stems as the libstemmer that RediSearch 8.6
  links, for the languages FT-5 covers. FT-5's tests check it on corpora; the stemmers are not
  proved here.
- `Arc` sharing and the existing `MvccGraph` commit protocol behave as `proofs/search_concurrency`
  and `proofs/versioned_matrix` prove them to: a published version is never changed in place, and
  a commit refused as stale publishes nothing.
- Float arithmetic is deterministic on one build for one input: FT-2's identical scores rely on
  computing each score from the same operands in the same order, never on summation order across
  index parts.

## Non-goals

- Numeric, tag, geo and vector clauses in full-text queries. Vector indexes stay on RediSearch.
- Scores equal to RediSearch's. Only rankings are compared (FT-7); RediSearch counts uncollected
  deletes in its statistics and this index does not.
- RediSearch's query dialects 2 to 4, `w'...'` wildcard patterns, synonyms, highlighting and
  summaries, and a BM25 scorer. BM25 and a Lucene-style query API are later work with their own
  ADR.
- Sorting results by score inside the index, or stopping early at a `LIMIT`: the query's own
  `ORDER BY` and `LIMIT` do that.
- A full-text index stored partly on disk. The segment format is designed to allow it (ADR
  0002); no claim covers it yet.
