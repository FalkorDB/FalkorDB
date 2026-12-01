# Native full-text index: design

Status: draft for the design PR of [ADR 0002](adr/0002-native-fulltext-index.md). Claims:
[proofs/fulltext/CLAIMS.md](../proofs/fulltext/CLAIMS.md), stated in Lean in
[proofs/fulltext/FalkorFulltext/Claims.lean](../proofs/fulltext/FalkorFulltext/Claims.lean).

The ADR records why; the claims record what callers can rely on. This document is the rest: what
RediSearch does today that the port must reproduce, the data structures, how writes, reads,
builds, maintenance and persistence work, and the build plan. Where it states a fact about
RediSearch it names the file. Two RediSearch versions are in play:

- **[RS2]** RediSearch 2.6.23, the C engine's (`deps/RediSearch` at FalkorDB fork commit
  311f9012, `src/version.h`).
- **[RS8]** the Rust engine's, the `falkordb/llapi-extensions-8.6` fork at ea1a6f40
  (`deps/native-deps.lock`, recipe `native-deps/src/recipes/redisearch.rs`).

**[FDB]** marks the C engine's own sources (`src/` on the C `master`).

Paths under `graph/src` and `src` are the Rust engine at `e77513616d`.

## 1. Scope

In scope:

- Node and relationship full-text indexes: `CREATE FULLTEXT INDEX FOR (n:L) ON (n.a, ...)
  [OPTIONS {...}]`, `CREATE FULLTEXT INDEX FOR ()-[e:T]-() ON (...)`, `DROP FULLTEXT INDEX`,
  `db.idx.fulltext.drop`, `db.idx.fulltext.queryNodes` and `db.idx.fulltext.queryRelationships`,
  with the options `language`, `stopwords` (index-wide) and `weight`, `nostem`, `phonetic`
  (per field), as `map_to_index_options` accepts them (`graph/src/runtime/runtime.rs`).
- `db.indexes()` reporting, memory accounting (`GRAPH.MEMORY`, `indices_sz_mb`), RDB save and
  load, replication.
- The text subset of RediSearch's query dialect 1 (section 4).

Out of scope (ADR 0002, claims "Non-goals"):

- Vector indexes: they stay on RediSearch, and a label with a vector index keeps a RediSearch
  spec for it.
- Numeric, tag and geo clauses inside a full-text query: rejected with an error.
- `db.idx.fulltext.createNodeIndex`, which is a stub in the Rust engine today (it creates nothing
  and yields no rows; `procedures.rs`, pinned by `test_effects_shapes.py` test07). Making it real
  is separate work.
- BM25, a Lucene-style query procedure, Tantivy: later, with their own ADR.
- Storing part of an index on disk: the segment format allows it (section 5.2), nothing uses it
  yet.

## 2. What RediSearch does today

### 2.1 The API path

Both engines create one RediSearch index per label (or relationship type), holding all of its
full-text fields, and query it through the low-level API:

- Create: `RediSearch_CreateIndexOptions`, the language, fork GC, and the stopword list:
  `IndexOptionsSetStopwords(NULL, 0)` unless the user gave one, which makes the default list
  **empty** ([RS2] `redisearch_api.c:818-835`, `stopwords.c:74-77`; Rust:
  `graph/src/index/mod.rs`, `create_rs_index`). Fields: `RSFLDTYPE_FULLTEXT`, with `NOSTEM`,
  `PHONETIC` (any value but `"no"`; the code itself is ignored) and a weight. No suffix trie, no
  sortable fields.
- Add: one document per entity, keyed by the node id (8 bytes) or the edge's `(src, dst, id)`;
  only string values are added; an entity with no string in any indexed field is deleted from the
  index instead (`index_node.c`; Rust `Document::set`). `REDISEARCH_ADD_REPLACE`.
- Query: `RediSearch_IterateQuery`, which fixes **dialect 1** ([RS2] `redisearch_api.c:731-734`,
  [RS8] `:987-990`), zeroed search options (no `VERBATIM`, no `INORDER`, no query-side
  stopwords), and the default scorer, which the Rust engine forces to **TFIDF**
  (`src/module_init.rs`, `RediSearch_SetDefaultScorer(c"TFIDF")`; [RS8]'s own default is
  `BM25STD`).
- Results come in ascending internal document id order, which is insertion order: an updated
  entity moves to the end. There is no sorting and no top-k; `LIMIT` and `ORDER BY` are the query
  pipeline's.

### 2.2 Analysis

| Step | Behaviour | Source |
|---|---|---|
| Separators | space, tab and `, . / ( ) { } [ ] : ; ~ ! @ # $ % ^ & * - = + \| ' `` ` `` " < > ?`. Newline, carriage return and `_` are not separators. A backslash escapes the next character. | [RS2] `toksep.h:12-38`, unchanged in [RS8] |
| Normalization | Lowercase ([RS2] ASCII `tolower`; [RS8] `unicode_tolower`). Control characters are dropped, so `a\nb` is one token `ab`. Backslashes are removed. | [RS2] `tokenize.c:45-75`, [RS8] `tokenize.c:47-72` |
| Length | A token is cut at 128 bytes. | [RS2] `tokenize.c:36,87-90` |
| Numbers | Not special: `3.14` is `3` and `14`; `-5` is `5`. | separators |
| Stopwords | Dropped before the position is incremented, so they leave no gap. Default list empty (2.1); a custom list is lowercased (ASCII) and capped at 1024 words. | [RS2] `tokenize.c:106-115`, `stopwords.c:15,78-98` |
| Positions | `++lastOffset` per kept word, continuing across all the document's text fields. | [RS2] `tokenize.c:148-160` |
| Stemming | Snowball (libstemmer) in the index language, for tokens of 4 or more bytes, unless the field is `nostem`. The stem is an extra term `+stem` at the word's position, skipped when equal to the word. | [RS2] `tokenize.c:33,119-127`, `stemmer.h:17`, `forward_index.c:249-256`; [RS8] `minStemLength` default 4 |
| Phonetic | Double Metaphone, primary code only, for tokens of 3 or more bytes in a `phonetic` field: an extra term `<CODE` at the word's position. | [RS2] `phonetic_manager.c:15-50`, `config.h:197`, `forward_index.c:270-274` |
| Term frequency | Per (term, document): `freq += max(1, trunc(fieldWeight × f))` per occurrence, `f = 0.2` for a stem and 1 otherwise; so weight 2.1 counts 2, 0.5 counts 1, and a stem counts 1 unless the weight is 5 or more. The field mask is the union of the fields it occurs in. | [RS2] `forward_index.c:214-226`, `tokenize.h:60`; [RS8] `forward_index.c:218` |
| maxFreq | The largest `freq` of any term of the document, stems and phonetic codes included. Each vector field of the same document adds 1 to it ([RS2] `document.c:610`). | [RS2] `indexer.c:323` |

Because `+` and `<` are separators, no word term starts with either, and the three kinds of term
share one dictionary without colliding.

Query-side expansion of an unquoted word `w` ([RS2] `ext/default.c:368-512`): synonyms (none in
FalkorDB), then the phonetic term if a targeted field is phonetic, then the stemmer: `w` becomes
`UNION(w, +stem(w), stem(w))`. [RS2] stems queries in English whatever the index language
(search options are zeroed, `language.h:15`); [RS8] uses the index language
(`redisearch_api.c:916-918`). A quoted word or phrase is verbatim: no expansion.

### 2.3 Scoring: TFIDF

[RS2] `ext/default.c:52-123`, identical in [RS8]:

```text
raw(r) = r.weight * r.freq * idf(term)            for a term result
       = r.weight * Σ raw(child)                  for an intersection or union
       = r.weight * r.freq                        for a virtual result (NOT, OPTIONAL, wildcard)
score  = raw(root) / maxFreq(doc) / slop(root)    (0 if maxFreq is 0)
idf(t) = floor(log2(1 + N / df(t)))               C's logb: the binary exponent, not a logarithm
N      = live documents + 1                       (docs.size starts at 1, doc_table.c:22)
df(t)  = postings entries of t, deleted documents included until a GC run
```

`slop(root)` (`IndexResult_MinOffsetDelta`, [RS2] `index_result.c:276-326`) is 1 unless the root is
an aggregate of two or more children; then, over consecutive pairs of children that carry
positions, it sums the square of the smallest position distance and returns its square root, or
`children − 1` if that sum is 0. A query term's weight is 1 unless `$weight` sets it. Field
weights enter only through `freq`. Prefix, infix and fuzzy expansions are unions that stop at the
first matching child (`quickExit`), so only one expansion counts toward a document's score
([RS2] `query.c:494,565,733`).

Check against `test_index_scans.py` test15: documents `hello world hello` and
`hello world hello world`, query `hello world`. N = 3, df = 2 for both terms, idf =
floor(log2(2.5)) = 1. The first has freq 2 and 1, maxFreq 2, and the nearest `hello`/`world` pair is
1 apart: (2 + 1) / 2 / 1 = 1.5. The second: (2 + 2) / 2 / 1 = 2. Both match the test.

[RS8]'s definition of `CalculateIDF` was not found in its tree (it is called from
`iterators/inverted_index_iterator.c:463`); test15 passing on the Rust engine shows the idf is
still the binary exponent of `1 + N/df`. FT-4 pins `floor(log2(...))`; B4's first task is to read
`CalculateIDF` in [RS8] (it is generated or linked from outside `src/`), and a difference goes to a
claims PR before the scorer is built.

The port differs on purpose in one place: vector fields add nothing to `maxFreq` (FT-4). In
RediSearch they do, because vector fields share the document; in the port they live in another
index. On a label with both kinds the scores therefore differ from today's, and FT-7 compares only
labels with no vector index.

### 2.4 The query language on this path

Dialect 1, the v1 lexer and grammar ([RS2] `query_parser/v1/lexer.rl`, `parser.y`):

| Syntax | Meaning |
|---|---|
| `a b` | AND (an intersection with no slop check) |
| `a\|b` | OR; binds tighter than AND: `a b\|c` is `a (b\|c)` |
| `-a` | NOT: every document of the index that does not match |
| `~a` | OPTIONAL: matches everything, adds to the score when `a` matches |
| `"a b"` | exact phrase: verbatim words, slop 0, in order |
| `"a"` | a verbatim word: no stemming, no phonetic |
| `ab*` | prefix; at least 2 characters (`minTermPrefix`), at most 100 runes |
| `*ab`, `*ab*` | suffix and infix; FalkorDB has no suffix trie, so both walk the whole dictionary |
| `%ab%`, `%%ab%%`, `%%%ab%%%` | fuzzy, Levenshtein distance 1, 2, 3 (no transpositions) |
| `@f:expr`, `@f1\|f2:expr` | restrict to fields |
| `expr => {$weight: w; $slop: n; $inorder: true; $phonetic: true}` | clause attributes |
| `*` alone | every document |
| `3.14`, `-5` | a number is a term: it never matches the indexed `3`/`14`, and `-5` is not a negation |
| `@f:{a\|b}`, `@f:[1 2]`, `@f:[lon lat r km]` | tag, numeric, geo: rejected by the port |

Expansions (prefix, suffix, infix, fuzzy) take at most `MAXEXPANSIONS = 200` dictionary terms
([RS2] `config.h:212`), in the dictionary's order: a radix trie over 16-bit runes, sorted
lexicographically. Query words are lowercased; prefixes and infixes are case-folded later
(`query.c:525-528`). Query-side stopwords are never dropped: with a custom stopword list, a
stopword in a query is a term no document holds, so an AND containing it is empty.

Phrase and slop checks ([RS2] `index_result.c:361-468`) use the term's positions in the document,
from every field, once the term occurs in a field the clause admits: unordered, the span
`max − min − (n − 1)` must be at most the slop; in order, positions must not decrease and the same
span bound holds.

### 2.5 Maintenance and statistics

- An update or delete marks the old internal id deleted in the document table and, for an update,
  indexes the document again under a new id ([RS2] `indexer.c:262-298`, `doc_table.c:310-349`).
  Term readers do not filter deleted ids; the result iterator skips them at the end
  (`redisearch_api.c:757-760`).
- Fork GC runs every 30 s once 100 documents were deleted ([RS2] `config.h:198,217-219`,
  `fork_gc.c:1176-1183`): it forks the server, rewrites blocks without deleted ids, and lowers
  `df`.
- So `N` is exact but `df` counts deleted documents until a collection: the same data scores
  differently before and after one. The port counts exact `df` (FT-4), which is why rankings, not
  scores, are compared (FT-7).

### 2.6 Builds, rebuilds and load

- C: the first build of an index leaves no active index, and a query errors. Adding a field
  clones the active index into a pending one; writes go to both; queries use the active one until
  the pending one is ready ([FDB] `schema.c:20-54,207-411`).
- Rust today: queries answer from whatever is populated (partial results while building); #3992
  proposes refusing them, as #3581 did for vector queries.
- Both engines save definitions only and rebuild every full-text index on load (C:
  `decode_graph.c:388-440`; Rust: `rebuild_indexes`, `populate_indexes_sync`).
- Rust replicas receive DDL as `CreateIndex`/`DropIndex` effect records carrying the options and
  re-derive index changes from entity records (`effects/v3/apply.rs`).

### 2.7 [RS2] and [RS8] differences that matter

| | [RS2], C engine | [RS8], Rust engine | The port |
|---|---|---|---|
| Lowercasing | ASCII | Unicode | Unicode, as [RS8] (Q1, decided) |
| Query-side stemming language | always English | the index's | the index's (Q1, decided) |
| Token cut | byte 128 | byte 128 | last character boundary at or before byte 128 (FT-5) |
| Default scorer | TFIDF | BM25STD, forced to TFIDF | TFIDF |
| Stopwords default | empty | empty | empty |

## 3. Data model

### 3.1 Where the index lives

A new variant of the native index's closed set of kinds (`IndexColumn` in
`graph/src/index/falkordb/falkordb_index.rs`, `Prepared` in `versioned.rs`), so it inherits the
version plumbing: `FalkorDbIndex` is cloned by `Graph::new_version`, published by
`MvccGraph::commit`, built by `online_build`. Keyed by `(label or type, IndexType::Fulltext)`: one
full-text index per label, holding all its fields, as today.

```text
FulltextIndex                                   (one per label or relationship type, per version)
├── generation: Arc<Generation>                 the field list and analyser settings, immutable
├── previous: Option<Arc<FulltextIndex>>        the generation still answering during a rebuild
├── state: BuildState<Cursor>                   Building { next, read, written } | Ready
├── stats: Stats                                N, df per term, total frequency per field
├── docs: DocTable                              entity id -> where its document lives, maxFreq
├── head: Head                                  the recent commits, copy-on-write
└── segments: Arc<[SegmentRef]>                 sealed segments, oldest first
     └── SegmentRef { segment: Arc<Segment>, deleted: Arc<RoaringTreemap> }
```

Forking clones a handful of `Arc`s and the roots of the head's and table's persistent maps:
constant work per index (FT-10).

### 3.2 Terms

A term is a byte string: a word, `+stem`, or `<CODE` (2.2). The version's **term table** maps each
term to `(term id, df)`: an ordered, persistent map, so that

- prefix and range expansions are range scans in code-point order;
- fuzzy expansion is a Levenshtein automaton over the ordered keys, or a scan with a bounded
  edit-distance check; suffix and infix are scans, as in RediSearch without a suffix trie;
- `df = 0` entries are removed at once, so expansions see only live terms (FT-1).

Term ids are dense and never reused within an index's life; segments and the head refer to terms
by id. The map type is open (Q2): `im::OrdMap`/`rpds::RedBlackTreeMap` with an `Arc<str>` key, or
a two-level map of sealed sorted blocks plus a small head (the same shape as the postings).

Expansion order must equal RediSearch's for `MAXEXPANSIONS` to pick the same 200 terms: its trie
sorts by 16-bit rune, which is code-point order for the Basic Multilingual Plane. Terms with
characters outside it are ordered by code point; where that orders them differently from
RediSearch's runes, an expansion that hits the 200-term cap may keep different terms (decided:
accepted, and excluded from FT-6's random corpora).

### 3.3 Documents

`DocTable`: entity id → `{ home: Head | Segment(k), max_freq: u32 }`. One entry per live
document; an entity is live in exactly one place (invariant D1). Built on the existing
`CowBTree` by packing the value into its 8-byte doc slot, or on the same persistent map as the
term table.

### 3.4 Statistics

`Stats { live: u64, df: in the term table, field_freq: [u64; fields] }`. `N = live + 1` for the
TFIDF idf (2.3). The per-field totals are kept for a later BM25 and for `db.indexes()`; TFIDF does
not use them.

### 3.5 The head

The commits since the last seal, small by construction (sealed at a threshold, 5.3). For each live
head document, its forward record: `(term id, field, position)` tokens and `freq` per term. Its
postings are the set of `(term id, entity id)` pairs, held in a `CowBTree` (keys and docs are
both `u64`), so a term's head postings are one range scan in entity order. Positions and
frequencies come from the forward record. A commit path-copies only the pages it touches, once per
fork.

### 3.6 Segments

An immutable byte image, built once (seal or merge), never changed. Layout, all little-endian,
offsets relative to the image start, so that an image can later be a file or an `mmap` region
(the whiteboard's "disk friendly" requirement) without changing readers:

```text
Header      magic "FFTS", format version, analyser fingerprint, counts, section offsets
Terms       sorted term ids present in the segment, each with: doc count, postings offset
Postings    per term, blocks of up to 128 entries:
              block header: first entity id, last entity id, byte length
              entries: delta entity id (varint), freq (varint), field mask (varint),
                       position count (varint), position deltas (varint)
Docs        sorted entity ids, each with maxFreq; used by merge and by NOT/wildcard
Footer      checksum (xxh3) of the sections
```

A segment never changes; its deleted entities are its `SegmentRef`'s delete set. The delete set
must be copy-on-write per 2^16-id container, not as a whole (FT-10): a commit that deletes from a
large segment copies one container, not the whole set. `roaring`'s `RoaringTreemap` clones whole;
the delete set is a persistent map from the high bits to `Arc<RoaringBitmap>` (or the same idea on
`CowBTree`). Readers skip whole blocks by their header before decoding (`skip_to`).

Tentatively, at most 128 full-text fields per index (field masks are `u128`), a 129th refused at
`CREATE`; Q8 settles it.

### 3.7 Invariants

- **D1** Each entity id has at most one live document in the index: in the head or in exactly one
  segment, where it is not marked deleted, and `DocTable` says which.
- **D2** `df(t)` is the number of live documents holding `t`; `live` is the number of live
  documents; the term table holds exactly the terms with `df > 0`.
- **D3** Every live document equals the analysis of the entity's current values under the
  answering generation's settings (FT-1).
- **D4** No score depends on which part holds a document (FT-2): a document's score is computed
  from its own postings and `Stats` only.

## 4. Queries

1. **Parse** (FT-6) the query string with a hand-written dialect-1 parser into an AST, expand
   words with the analyser (the stem in the index language, the phonetic term if a targeted field
   is phonetic), and resolve field names to field ids. Refused with an error (FT-6): a syntax
   RediSearch rejects; a tag, numeric or geo clause (the error names the kind); an unknown field;
   a `$weight` that is not a finite number of at least 0; a `$slop` or `$inorder` on an
   intersection that holds a negation or optional clause anywhere below it. For the slop and
   order check, a prefix, infix or fuzzy clause contributes the positions of its first matching
   expansion only (RediSearch's `quickExit` unions), a union or intersection those of all its
   children. The error text follows
   RediSearch's where a test pins it (`test_procedures.py` test08, `'Orange || Apple'`).
   Query-side stopwords are not dropped, as in RediSearch (2.4): a custom stopword in a query
   matches nothing (decided, for parity).
2. **Expand** prefix, infix and fuzzy clauses over the term table: the first `MAXEXPANSIONS`
   matching terms in order.
3. **Iterate.** Build an iterator tree (term, union, intersection with slop and order, not,
   optional, wildcard) per part: the head and each segment, each skipping its deleted ids. Merge
   the parts by entity id; D1 makes the merge a plain k-way merge with no duplicate.
4. **Score** each match with TFIDF (2.3) from its postings, its `maxFreq` and `Stats`, in a fixed
   order over the query tree (FT-2). Emit `(entity id, score)` in ascending id order (FT-3),
   lazily, so `LIMIT` stops the work.

The reader holds its `Arc<Graph>`; nothing locks. A query on an index whose first build has not
finished returns the error "The fulltext index on 'L' is under construction" (#3992's wording),
and one during a rebuild runs against `previous` (FT-8).

## 5. Writes and maintenance

### 5.1 Commit (inline)

The writer's path already calls `graph_writes` before mutating, so old values are readable
(`graph/src/index/falkordb/graph_writes.rs`, its module invariant). For each entity whose label,
existence or indexed string attribute changes in the unit of work:

1. If `DocTable` has it: analyse the old values (from the version the fork started from), take
   its terms out of `Stats` (`df`, `live`), and mark it deleted where it lives: a bit in its
   segment's delete set, or its head entries removed.
2. If it now has a string in an indexed field: analyse, insert into the head, add to `Stats`, set
   its `DocTable` entry.

Only the last change per entity in a unit of work counts (the Range index's `last_write_wins`).
All of it happens in the private fork, so a refused or abandoned fork leaves nothing behind, and
the publish-before-commit path (`commit_deferred_indexes`) and its undo
(`resync_published_indexes`) are no longer needed for full-text fields.

While the index is `Building`, the native index's protocol applies (`versioned.rs`,
`BuildState`): additions below the cursor are applied, additions at or above it are left for the
batch, every removal is applied, and the ids writers changed are recorded (`Written`). A batch
read before such a write would otherwise miss it, so when the batch is published it is caught up:
for every recorded id in its range it takes the entity's document from the published version, not
the one it read (`indexer_catch_up`), or it is refused and re-read when the catch-up is too large.
The Lean interface hands `build` the documents as read, and for the written ids in its range
their documents now, for exactly this reason (FT-1); it hands `commit` the documents before the
commit, which step 1 re-analyses.

Re-analysing old values costs as much as analysing the new ones. The alternative, a forward record
for every document, costs memory proportional to the postings; it is kept for the head only.

### 5.2 Seal

When the head holds more than `SEAL_TOKENS` tokens (initially 64 Ki, to be tuned by spike S1), a
background job reads the head of the published version and builds a segment from it. It publishes
through `commit_indexer_batch`, which keeps the data version. A commit that landed meanwhile is
carried over: the head entries it added stay in the new head, and the deletes it made to entities
now in the new segment become bits in the new segment's delete set. Answers do not change (FT-1,
FT-2: the documents are the same).

### 5.3 Merge

A tiered policy (as Lucene's): when more than `MERGE_FACTOR` (10) segments of a size class exist,
merge them into one, dropping deleted documents. The merged segment's delete set is
`⋃ᵢ (deletedᵢ at publish ∖ deletedᵢ at read)`: deletes that landed while the merge ran carry over,
and an entity whose id was reused (deleted in an old segment, then created again in the head) stays
deleted in the merged segment and live in the head (D1). Published through `commit_indexer_batch`;
refused and retried if the indexer protocol says the batch was overtaken.

### 5.4 Index creation, rebuilds and drop

- `CREATE FULLTEXT INDEX` on a label with no full-text index creates a `Building` index with an
  empty head; `online_build` reads batches of entities in id order (`indexer_read`), analyses them,
  and adds them as segments (one per batch, merged later). Queries are refused until `Ready`.
- Adding or dropping a field, or creating the index on a label that has one, creates a new
  generation `Building`, with `previous` pointing at the old one. Commits update both until the
  new one is `Ready`, then `previous` is dropped. Queries answer from `previous` meanwhile (FT-8,
  C's behaviour).
- Dropping the last field drops the index: an `Arc` release; memory is freed by the last version
  that holds it, off the commit thread (the pattern of #3680).
- Language and stopwords cannot be changed once a label has full-text fields (today's rule,
  `Indexer::create_index`).

### 5.5 What changes elsewhere

- `Graph::fulltext_query_nodes` / `fulltext_query_edges` go to the native index.
- RediSearch keeps only vector fields; a label with no vector field creates no RediSearch spec.
- `db.indexes()` reports the native index's fields, options and progress, in today's format.
- The planner's `NodeByFulltextScan`/`EdgeByFulltextScan` and their ops are unchanged above
  `Graph`.

## 6. Persistence and replication

- **RDB** (tentative, ADR 0002): after today's schema block, per full-text index, its generation's
  settings, then its segments as byte images, with the head sealed into one and deleted documents
  dropped (a save is a merge). The image carries a format version and an analyser fingerprint
  (language, stopwords, per-field `nostem`/`phonetic`, the analyser's own version). On load, a
  matching image (equal format version, equal analyser fingerprint, checksum holds) is adopted as
  is, `Ready`. Otherwise the index is rebuilt from the graph synchronously, before the graph
  serves queries, as every index is today (`populate_indexes_sync`) (FT-9). The same holds for an
  RDB written by an engine that saved no images, and for an index that was still building when
  saved: only `Ready` generations are saved as images; a building one is saved as its definition.
- Whether persisting is worth its RDB size is measured in spike S3 before the persistence Build PR
  (Q3).
- **Replication**: unchanged on the wire. A replica applies DDL records and entity records and
  derives its own index changes; FT-2 makes its answers equal to the primary's for the same
  version.

## 7. Claims and how they will be checked

| Claim | Needs | How it is checked |
|---|---|---|
| FT-1 results = reference | proved on a design model | Lean, over `FulltextImpl`; a property test running the Rust and a Rust copy of the reference on random histories |
| FT-2 history independence | proved on a design model | Lean; the same property test comparing a rebuilt index with an incrementally maintained one |
| FT-3 id order | proved on a design model | Lean; property test |
| FT-4 TFIDF on exact stats, finite scores | tested | unit tests against a direct implementation of 2.3 |
| FT-5 analysis parity | tested | differential tests against [RS8] through the existing FFI, per language |
| FT-6 query parity | tested | differential tests: random query strings over random corpora, results compared with [RS8] |
| FT-7 score and ranking parity | tested | flow tests, plus the differential corpora against a RediSearch index built fresh from the same documents |
| FT-8 builds | tested | flow tests: `test_index_create.py` test09, test13, #3992's test07 |
| FT-9 persistence | tested | `test_persistency.py`, plus a corrupted-image test |
| FT-10 fork and commit cost | benchmarked | `bench/` rows: fork cost and commit cost against index size |
| FT-11 memory and latency vs C | benchmarked | `bench/` rows against the C engine |
| FT-12 reporting | tested | `test_index_create.py` test17 (catalog), `test_memory_usage.py` |

The differential tests need the RediSearch path alive; they are written before section 5.5 removes
it, and keep running against a pinned RediSearch build afterwards.

## 8. Spikes before the Build PRs that depend on them

- **S1, head write cost**: single-node writes of 50-word strings into a 1M-document index, head as
  `CowBTree` pairs plus forward records; commit p99 against the C engine. Decides `SEAL_TOKENS`,
  and whether the per-term copy-on-write fallback (ADR 0002, Alternatives) is needed.
- **S2, analyser parity**: `rust-stemmers` against libstemmer on word lists per language; a Double
  Metaphone crate (or a port of RediSearch's `double_metaphone.c`) against RediSearch's primary
  codes.
- **S3, persistence**: RDB size and load time, images against rebuild, on the `bench/` corpus.

## 9. Build plan

Eight Build PRs, so a coordinator runs the build (ADR 0001, "Handover to a coordinator"). Each
names the claims it leaves checked.

| # | PR | Area | Claims |
|---|---|---|---|
| B1 | Analyser: tokenizer, normalization, stopwords, Snowball, Double Metaphone, term frequencies | new `graph/src/index/fulltext/analysis` | FT-5 |
| B2 | Query parser and AST, expansion | `index/fulltext/query` | FT-6 (with B4) |
| B3 | Segment format, writer, reader, block skipping | `index/fulltext/segment` | none alone (unit tests; FT-9 with B7) |
| B4 | Head, term table, `DocTable`, `Stats`; iterators and TFIDF; the reference evaluator and the property tests | `index/fulltext` | FT-1, FT-2, FT-3, FT-4 tested |
| B5 | Versioned-index integration: the `IndexColumn` variant, `graph_writes` hooks, build and rebuild generations, DDL, `Graph::fulltext_query_*`, `db.indexes()` | `index/falkordb`, `graph`, `runtime` | FT-8, FT-10, FT-12 |
| B6 | Seal and merge jobs | `index/falkordb/online_build`, `index/fulltext` | FT-1/FT-2 property tests extended |
| B7 | RDB save and load of images | `src/serializers`, `graph/graphblas/serialization.rs` | FT-9 |
| B8 | Remove the RediSearch full-text path; benchmarks | `index/mod.rs`, `indexer.rs`, `bench/` | FT-7, FT-11 |

B1, B2 and B3 are independent. B4 needs B1 and B3; B5 needs B4; B6 and B7 need B5; B8 comes last.
A Prove PR models B4 to B6 in Lean and proves FT-1 to FT-3.

## 10. Open questions

Decided in this design (each can still be overturned in the design PR's review):

- **Q1, the oracle**: RediSearch 8.6 as the Rust engine links it, not the C engine's 2.6.23,
  where they differ (2.7): its differences fix 2.6 bugs (English-only query stemming), and the
  Rust flow tests pass on it.
- **Q4, the idf**: `floor(log2(1 + N/df))`, pinned by FT-4 and test15; B4 confirms it in the
  [RS8] source.
- **Q5, terms outside the Basic Multilingual Plane**: code-point order; differences at the
  expansion cap accepted (3.2).
- **Q6, query-side stopwords**: kept as RediSearch has them (4).

Still open:

- **Q2** The persistent ordered map for the term table, `DocTable` and the delete sets: a crate
  (`im`, `rpds`) or structures on `CowBTree`. Decided before B4, with spike S1's numbers.
- **Q3** Keep RDB persistence of segments once S3 has measured it? Decided before B7.
- **Q7** Once BM25 lands (later ADR), is the scorer chosen per index or per query? It decides
  whether `Stats` must keep the per-field totals from the start (this design keeps them).
- **Q8** The field limit: 128 here. RediSearch's low-level API path encodes 32-bit field masks
  ([RS2] `redisearch_api.c`, no wide schema), so today's engines may refuse fewer; to be checked
  in B5 against [RS8] and pinned in a claims PR if callers can observe it.
