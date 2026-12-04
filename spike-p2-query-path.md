# Spike P2: the query path, and whether its results are right

Throwaway spike (4 December 2026), branch `claude/fulltext-spike-p2-13fd64`, on top of S1
(`claude/fulltext-head-c8606c`). Never merged, no PR.

## Verdict

- A reader for the segment format, a query path over head plus segments with delete sets, and
  RediSearch's TFIDF scoring are built in `graph/src/index/falkordb/ftspike/`.
- **Against a brute-force model:** identical hit lists and bit-identical scores on 400 seeds,
  160,000 query runs, 12.2 million hits.
- **Against RediSearch through Rust `main`:** on 15 fresh reference graphs with one, two and
  three weighted fields, hit sets, scores and order are identical for 15 of 19 query shapes
  (450 queries each). The other four are three RediSearch artefacts, each explained below: an
  OR of four or more terms, a prefix, and a phrase that repeats a word.
- **Multi-field ranking matches exactly, but only on a reference loaded in a single write
  query.** Rust `main` concatenates a document's fields in a new random order for every write
  query. On a reference loaded 100 documents per query, a two-term AND agrees on the top 10 in
  71 of 180 queries. This is a defect of the reference, not something a native index can match.
- Native latency, untuned and measured once, is about 1.5 to 2.5 times RediSearch's at the
  median, with a very bad prefix worst case (614 ms against 15 ms).

## What was built

All in `graph/src/index/falkordb/ftspike/`:

| File | What |
|---|---|
| `segment.rs` | Segment writer (changed, see "Segment format") and reader: term lookup, a forward cursor per term with `advance`, `seek`, frequency and positions, block skipping. |
| `query.rs` | `Query` as a Rust value (term, prefix, phrase, AND, OR, NOT, optional); planning against one version; cursors over a segment or the head; scoring; top-k. `FtIndex::search(query, limit, prefix_scoring)`. |
| `segment_tests.rs` | Reader against writer. |
| `query_model.rs` | The brute-force model, corpus and query generators, the model test. |
| `query_differential.rs` | Native side of the differential test (an ignored test that writes a JSON case). |
| `mod.rs`, `backends.rs` | `analyse_weighted` (field weights, one position space), prefix lookup on the `imbl` term table. |

`spike/p2/`: `probe.py` (a Python model fitted to RediSearch first), `differential.py` and
`ref.py` (the reference side), `results/` (raw output of every run quoted here).

A query runs on one `FtIndex` value and takes no lock. It is planned once (terms resolved in
the version's term table, prefixes expanded with no cap, exact `df` read), then run place by
place: each segment and the head get their own cursor tree, deleted documents are dropped at
the top of each segment, and all places feed one top-k heap.

## The scoring formula

Confirmed by reading `deps/RediSearch` at `994282d30` and by experiment (`spike/p2/probe.py`:
14 shapes, 3 field layouts, scores equal to 1e-9 on every document).

```text
score(document) = value(result) / max_frequency(document) / slop(result)
```

| Part | Rule | Source |
|---|---|---|
| Scorer | TFIDF, set by FalkorDB at load (8.6's default is BM25STD). Document score is 1. | `src/module_init.rs:262`; `ext/default.c` `tfIdfInternal` |
| Frequency of a term in a document | One number for the whole document, not per field: each occurrence in a field of weight `w` adds `max(1, floor(w))`. Weight 0.5 counts 1, weight 2.5 counts 2. | `forward_index.c` `ForwardIndex_HandleToken` |
| `max_frequency` | The largest such frequency in the document. | `forward_index.c:215`, `indexer.c:230` |
| `idf` | `floor(log2(1 + N / df))`, `N = live documents + 1`. | `iterators/inverted_index_iterator.c` `CalculateIDF` (`logb`); `doc_table.c:24` (`size = 1`) |
| `value` of a term | `frequency * idf` | `ext/default.c` `tfidfRecursive` |
| `value` of AND, OR, phrase | Sum over the children that matched. | same |
| `value` of NOT, of an optional that did not match | 0 | `not_iterator.c`, `optional_iterator.c` (virtual results) |
| `slop` | 1 unless the **top** result is an aggregate with two or more children. Then, over the children that have positions, taken as consecutive pairs in order: `d = sum(distance(pair)^2)`; `slop = floor(sqrt(d))`, or `children - 1` when `d = 0`. | `index_result.c` `IndexResult_MinOffsetDelta` |
| `distance` of two position lists | The smallest distance between a member of each, with a catch: the walk stops at the first pair at distance 1 or less, so two lists that share a position can give 1 instead of 0. | same |
| Positions | One space for the whole document: fields are concatenated, with no gap. An empty string field takes one position. | `document.c:409-460`, `tokenize.c:136` |
| Child order of an AND | Sorted by estimated size (`df` for a term), differences truncated to an integer. | `intersection_iterator.c` `cmpIter` |
| Child order of an OR, of a phrase | Query order. | `union_iterator.c`, `query.c` `Query_EvalPhraseNode` |
| Prefix | A "quick exit" union: the result carries **one** expanded term, the first child that holds the document. Prefixes shorter than 2 bytes match nothing. | `query.c` `Query_EvalPrefixNode` (`quickExit = true`), `union_iterator.c` `UI_Skip_Quick_Flat` |

So multi-term scores add up, and multi-field needs no combination rule at all: RediSearch
keeps one frequency and one position list per term and document. A scorer that works per
field cannot reproduce it. Two things follow that are easy to miss:

- **Distance divides the score.** `a b` with the words 5 apart scores a fifth of the same
  document with them adjacent. This applies to OR as well as AND.
- **A phrase of n words is divided by `floor(sqrt(n - 1))`**: a 5-word phrase scores half.

The native path reproduces all of this, including the distance walk and the AND child order.

## Test (a): the brute-force model

`indexed_search_matches_the_model` in `query_model.rs`. The model tokenises raw field texts,
counts `df` by looking at every document and asks each document in turn. It shares only the
`Query` value and the tie rule with the indexed path.

```bash
FTM_SEEDS=400 FTM_QUERIES=200 cargo test --release -p graph ftspike:: -- --nocapture
```

- 400 seeds, 160,000 query runs (each query in both prefix modes), 12,210,286 hits compared.
- Per seed: 0 to 700 live documents, 1 to 3 fields with weights from {0.5, 1, 2, 2.5, 3} in a
  random field order, built as an initial segment, then inserts, updates and deletes with the
  head sealing along the way. Over all seeds: 1,290 segments, 23,724 documents in heads, 30,359
  dead documents left in segments.
- Checked per query: the full hit list in order with scores equal bit for bit, and the top 1
  and top 10. Also that `live` and every `df` are exact.
- Queries: two thirds random trees up to depth 3 (including absent words, upper case, empty
  and one-word phrases, prefixes of one letter, nested NOT and optional), one third the 19
  named shapes.
- Result: pass. It failed once on the way, and the model was wrong: it used the true smallest
  distance where RediSearch's walk stops early. The differential test then confirmed the walk
  (`or-shared`, `and-of-or-shared`: 450 of 450 each).

`segment_round_trip`: 40 segments, 106,894 postings read back with positions, 13,607 seeks.

## Test (b): against RediSearch through Rust `main`

```bash
python3 spike/p2/differential.py --module <rust main>/libfalkordb.dylib
```

Reference: P0's release build of `main` at `add693e1a` (macOS arm64, Redis 8.6.3), fields
created with `nostem: true`. I did not rebuild it. Each case builds a native index with churn
(3 to 7 segments, a head, 1,150 to 2,450 dead documents), then loads the same live documents
into a fresh graph that is never updated. One field: data first, index second. Several
fields: index first on the empty graph, then all documents in **one** write query (see
"Disagreements", 1).

**Ties.** Two scores are the same when they differ by less than 1e-9 relative (the
reference's scores arrive as decimal text). Both sides are ordered by score descending, then
node id ascending. "Order" means the two id sequences are equal.

5 corpora (1, 1, 2, 3, 3 fields) by 3 seeds, 30 queries per shape per graph: 450 per shape.

| Shape | Hit set | Scores | Order | Top 10 |
|---|---|---|---|---|
| term, AND of 2, AND of 3, OR of 2, OR of 3 | 450 | 450 | 450 | 450 |
| phrase of 2, phrase of 3 (words differ) | 450 | 450 | 450 | 450 |
| `a -b`, `a -b -c`, `a ~b`, `-a` | 450 | 450 | 450 | 450 |
| `(a\|b) (c\|d)`, `(a b)\|(c d)`, and both with a shared term | 450 | 450 | 450 | 450 |
| OR of 5 | 450 | 323 | 323 | 449 |
| prefix, first expansion | 450 | 358 | 358 | 446 |
| `a pre*`, first expansion | 450 | 427 | 427 | 446 |
| prefix, all expansions | 450 | 143 | 143 | 155 |
| phrase `a a b` | 130 | 130 | 130 | 130 |

Single-field and multi-field rows are the same: the five corpora each show full agreement on
the first four lines (`results/differential.txt`).

## Disagreements with RediSearch

**1. Multi-field: Rust `main` lays the fields out in a random order per write query.**
`redisearch_fields` (`graph/src/graph/graph.rs:127`) builds a new `HashMap` on every commit
and every population batch, and the document's fields are added in its iteration order. Six
single-document writes to one three-field index gave the orders 210, 021, 201, 120, 120, 201.
The order decides distances between words in different fields and which phrases straddle a
field boundary. So on `main` today, the same data ranks differently depending on how it was
batched, and again after a restart.

With the reference loaded in one write query and the native index given the order read back
from a sentinel document, multi-field agreement is exact (table above). With the reference
loaded 100 documents per query and the native index in declared order (3 corpora, 2 seeds,
180 queries per shape; `results/differential-natural.txt`):

| Shape | Hit set | Order | Top 10 |
|---|---|---|---|
| term | 180 | 180 | 180 |
| AND of 2 | 180 | 48 | 71 |
| OR of 2 | 180 | 38 | 112 |
| OR of 5 | 180 | 0 | 64 |
| phrase of 2 | 77 | 77 | 77 |
| phrase of 3 | 134 | 134 | 134 |

These documents have short fields (at most 8 words), which exaggerates the effect. It is the
same range as the 0.2 to 0.7 top-10 overlap Avi reports for multi-field. His per-field scoring
is a second cause, but the reference would not agree with itself either. The promise "order
matches RediSearch" cannot hold for multi-term queries on several fields until `main` uses a
fixed order. Draft issue below.

**2. OR of four or more terms.** A union keeps its children in an array and, when one runs
out of documents, moves the last child into its slot. Child order feeds `slop`, so documents
after that point can score differently. All 479 differing documents (of 277,244 hits in the
127 affected queries) have an id above the last document of the query's first exhausted term.
The native path keeps query order. Top 10 differed in 1 of 450.

**3. Prefix.** The reference scores one expansion per document. Before any expansion's
postings run out it is the first in term order, which `PrefixScoring::FirstExpansion`
reproduces; after that the array order changes as in 2 (85 of 85 differing documents are past
that point). Above 20 expansions the union uses a heap and picks differently anywhere (142
documents in 17 queries). `PrefixScoring::AllExpansions` (sum, as an OR would) is the natural
rule and agrees far less (143 of 450). The reference's rule depends on internal document ids,
so exact parity is not reachable; which rule to ship is a product decision.

**4. A phrase that repeats a word.** `"a a b"` matches 130 of 450 hit sets. RediSearch's
in-order check accepts the same position for two phrase slots
(`__indexResult_withinRangeInOrder`, `pos < lastPos`), so `"a a"` matches every document
holding `a` once. The native path requires real adjacency. I count this as a reference bug.

**5. Not reproduced because not reached.** An AND of seven or more children (Apple's `qsort`
is an insertion sort only below seven), and tied estimates on Linux (glibc's `qsort`).

## Segment format: what got in the way

- **Nothing to skip by.** S1 wrote one varint run per term. I changed the writer: postings in
  blocks of 128 documents, and per block its last document id and end offset (16 bytes a
  block, uncompressed).
- **Frequency is not the position count** once fields have weights. S1 wrote `freq` and then
  `freq` positions; the format now stores both.
- **Positions sit between document ids.** Stepping over a posting means walking its position
  varints, so a seek inside a block reads positions it does not want. Per block, the document
  deltas, the frequencies and the positions should be separate runs.
- **Postings hold global entity ids.** Every scored hit needs a binary search of the
  segment's id array for `max_frequency`, and every hit a delete-set lookup by global id.
  Segment-local ordinals in the postings would make both an array index.
- **No field in a posting.** Enough for this scoring. A field-restricted query (`@f:term`)
  needs a field mask per posting, as RediSearch stores. Not built.
- **The head** keeps only ids per term: frequency and positions cost a forward-record lookup
  and a binary search per hit, and NOT/optional need the sorted list of head documents, which
  the spike rebuilds per query.
- **Id ranges of segments overlap**, so hits cannot be merged in id order across places
  without a k-way merge. Top-k by score does not need it.
- S1's segment has no checksum. None was added.

## Latency: one run, no tuning

`python3 spike/p2/differential.py --module ... --measure --queries 20`. One field, 200,001
live documents of up to 40 words over a 20,000-word vocabulary. Native: 8 segments, 7,622
documents in the head, 86,661 dead documents left in segments (30%); each query run once,
single-threaded, in process. Reference: a fresh index with no dead documents; the engine's
"internal execution time" of `CALL db.idx.fulltext.queryNodes(...) YIELD node, score RETURN
node.id, score ORDER BY score DESC, node.id LIMIT 10`, once per query. Milliseconds, median
and worst of 20 queries. The two sides are not measured at the same boundary.

| Shape | Hits (median) | Reference p50 / max | Native top 10 p50 / max |
|---|---|---|---|
| term | 5,886 | 0.81 / 7.3 | 0.58 / 14.3 |
| AND of 2 | 218 | 0.19 / 4.8 | 0.37 / 12.7 |
| AND of 3 | 1 | 0.03 / 1.0 | 0.12 / 2.4 |
| OR of 2 | 36,716 | 3.3 / 10.5 | 5.5 / 28.9 |
| OR of 5 | 75,938 | 5.9 / 13.0 | 12.3 / 25.6 |
| phrase of 2 | 2 | 0.03 / 1.7 | 0.09 / 3.5 |
| phrase of 3 | 1 | 0.05 / 2.3 | 0.14 / 5.4 |
| `a -b` | 574 | 0.69 / 10.4 | 1.26 / 24.9 |
| `a ~b` | 4,134 | 0.73 / 10.4 | 1.04 / 24.9 |
| `-a` | 199,176 | 8.8 / 9.3 | 12.7 / 13.6 |
| prefix | 54,506 | 5.6 / 15.5 | 18.9 / 614 |
| `a pre*` | 408 | 0.76 / 9.5 | 1.37 / 615 |

The top 10 matched the reference in 20 of 20 queries for every shape except prefix (16),
`a pre*` (16) and `a a b` (10). Known costs, none addressed: a result tree is allocated per
hit; an OR or prefix finds its next document by scanning all children (the 614 ms); every hit
is scored, with no early termination; positions are decoded through the interleaved format.

## Not built, not verified

- A text grammar; fuzzy, infix, suffix and wildcard queries; `@field:` restriction; query
  attributes (`$slop`, `$inorder`, `$weight`); synonyms; edge indexes.
- Stemming, phonetics, stop words (P3). Tokens here are lowercase whitespace-split ASCII.
- Scoring of an OR that directly holds a NOT or an optional, and of a top-level optional: the
  hit sets are model-tested, the scores were not compared with RediSearch.
- A whitespace-only field, a missing property, a non-string value, array values (RediSearch
  inserts a position gap between array elements).
- The reference after updates or deletes (P0: its `df` is wrong then). Every comparison here
  is on a fresh index.
- Linux, and the C engine. All reference runs are macOS arm64 against Rust `main`.
- Concurrent readers against a writer. `search` reads one immutable `FtIndex`; nothing ran in
  parallel.
- Prefix expansion on the `rpds` and `CowBTree` backends (only the `imbl` term table has it).
- That P0's module is exactly `add693e1a`: I took P0's note at its word.

## Draft issue (not posted)

**Title:** fulltext: a multi-field index concatenates fields in a different order on every
write, so ranking and cross-field phrase matches depend on write batching

On `main` at `add693e1a`. `redisearch_fields` (`graph/src/graph/graph.rs:127`) returns a new
`HashMap` each time it is called, and each commit and each population batch adds a document's
fields to RediSearch in that map's iteration order. RediSearch numbers token positions across
fields in the order they are added. With three fields, six one-document writes produced the
orders 210, 021, 201, 120, 120, 201. Effects: a phrase query matches or not across a field
boundary depending on the batch a document was written in, and TFIDF scores of multi-term
queries (which are divided by the distance between the terms) differ between two loads of the
same data. Reproduce: `spike/p2/differential.py --natural 100` on this branch, or create three
fulltext fields, write `{f0: 'x', f1: 'y', f2: 'z'}` several times in separate queries and
query `"x y"`. Possible direction, not tried: iterate the fields in declaration order
(`Index::field_order` already records it).
