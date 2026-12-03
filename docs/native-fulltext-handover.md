# Native fulltext index: handover

Branch `feat/native-fulltext`, based on `main` at `add693e1a4`. This is an **experiment for
review, not ready to merge**. It replaces RediSearch as the engine behind fulltext indexes with
an inverted index stored in the native copy-on-write (MVCC) index, the one the Range index moved
to in #3751. RediSearch now holds only Vector fields.

## Summary

| | Status |
|---|---|
| Fulltext flow tests (11 suites, 274 tests) | pass |
| Hit counts vs Rust main | identical on all 144 benchmark queries |
| Top-10 scores vs Rust main, real text | identical on 41 of 43 queries (see [Scoring](#scoring)) |
| Index memory | 0.55–0.70× of C, 0.57–0.74× of Rust main |
| Query p99 vs C | below C in most categories; above C in some intersection, fuzzy, phrase and group categories ([Benchmarks](#benchmarks)) |
| Concurrent read throughput | 21–28× C, 1.2–1.9× Rust main |
| **Write throughput** | **creates and text updates 5–18× slower than C** (deletes faster than C, slower than Rust main): the main blocker ([Open issues](#open-issues)) |
| Index build | 2.8–3.9× slower than C |
| Strict clippy | clean |

## Design

### Storage

Each fulltext field of a label (or relationship type) is one **text column**: one `StrTree` of
`(key, doc)` tuples in the native index. The tree stores each distinct key once, with its docs
as varint deltas, so a key *is* a posting list. Text columns are copy-on-write like every
native column, so they fork, publish, build online and roll back with the rest of the index.
There is no fulltext-specific MVCC code.

| Key | Docs | Meaning |
|---|---|---|
| `term` | `id<<16 \| tf<<8 \| mf` | an exact term; `tf` is the term's frequency, `mf` the doc's highest |
| `\x02stem` | same | a stem (RediSearch's `+stem`) |
| `\x03code` | same | a Double Metaphone code (phonetic fields only) |
| `\x01` | `id<<16 \| mf` | every doc (answers `*`, counts N for idf) |
| `\x04word` | doc 0 | the dictionary that fuzzy queries walk; stems spelled `+stem`, codes `<code` |
| `\x05term` | `id<<16 \| pos` | the term's positions (phrases, proximity) |
| `\x06key\0term` | doc 0 | the terms a stem or code is indexed from (proximity for stems) |

Writers stage `term \0 tf mf` keys like any other column. The column turns them into postings
and keeps the dictionary and variant entries in step: an entry goes in with its term's first
posting and out with its last. The full description is the module doc of
`graph/src/index/falkordb/text/mod.rs`.

### What tantivy does, and what it doesn't

- **Tokenizer chain** (`text/analyzer.rs`): a tantivy `TokenStream` that reproduces RediSearch's
  tokenizer, plus tantivy's lowercaser and stop-word filter.
- **Query grammar**: `tantivy-query-grammar` parses Lucene syntax into a `UserInputAst`.
- **Not used:** tantivy's index, segments, scoring and stemmer. Postings live in the native
  tree.
- **Stemmer:** `rust-stemmers` 1.2, because it is the same Snowball 2.1 that RediSearch bundles.
  It gave no differences over the 866k words of the real corpus. Tantivy's stemmer (a newer
  Snowball) differed on 410 words (`added` → `add`, where RediSearch gives `ad`).

### Query path

1. `text/redisearch_syntax.rs` converts RediSearch query syntax to Lucene: `-x`, `~x`, `a|b`,
   `@field:`, `%x%`/`%%x%%`, `x*`, phrases, groups.
2. Tantivy's grammar parses the Lucene string.
3. `text/query.rs` evaluates the tree over the label's text columns. Every sub-query yields
   `(doc, score)` sorted by doc; clauses merge them. A frequent term beside a rare one is probed
   at the rare one's docs, not read whole.

### Scoring

The aim is RediSearch's TFIDF exactly as FalkorDB configures it, not a better ranking. Each rule
below was checked against the RediSearch source (`deps/RediSearch`) and against live C and Rust
main servers:

- **Score:** `tf / maxFreq · idf` per term, summed. `idf = logb(1 + N / df)` (`logb` is the
  binary exponent, so `⌊log2⌋`), with `N` = docs + 1 (RediSearch's doc table starts at size 1).
- **Expansion:** a term expands to itself, its phonetic code, `+stem` and the stem, in
  RediSearch's order. A stem's frequency is weighted 0.2.
- **Indexing minimums:** stems are indexed only for tokens of 4 bytes or more, phonetic codes
  only for 3 bytes or more, and only the primary Double Metaphone code.
- **Slop:** the root result's score is divided by RediSearch's `IndexResult_MinOffsetDelta`.
  This is computed over the root's children: a clause's children, or a single term's
  expansion. Intersection children are sorted by estimated size first, as
  `NewIntersectionIterator` sorts them. A stem's positions are those of the terms indexed under
  it, which the `\x06` variant entries list.
- **Prefix and fuzzy:** these are quick unions. A doc scores as the first expanded term that
  holds it, not as their sum.
- **Fuzzy matching** reproduces RediSearch's trie quirk: a term one character longer than the
  distance allows still matches when the automaton is alive after it.

**Known differences**

- **Prefix/fuzzy unions of more than 20 terms** (`fla*`, `%%reports%%`): RediSearch switches to
  a heap whose order decides which term a doc gets. Rust main and C disagree with each other
  here too.
- **Against C:** native matches C on 31 of 43 real queries, while Rust main matches C on 32.
  The gaps are C's older RediSearch:
  - its 200-term prefix expansion cap (`fla*`, `bol*`);
  - its count on `were -effect`;
  - different scoring of optional and some union queries.
- **Multi-field indexes** score each field as its own column. RediSearch keeps one inverted
  index across fields, with the doc's maximum frequency taken over all fields. Overlap@10 on the
  `mf_*` queries is 0.2–0.7.

## Change map

| File | What |
|---|---|
| `graph/src/index/falkordb/text/mod.rs` | text column: key layout, staging, postings, dictionary and variants |
| `graph/src/index/falkordb/text/analyzer.rs` | RediSearch-compatible tokenizer, stemmer, phonetic codes |
| `graph/src/index/falkordb/text/redisearch_syntax.rs` | RediSearch query syntax to Lucene |
| `graph/src/index/falkordb/text/query.rs` | evaluation and scoring |
| `graph/src/index/falkordb/falkordb_index.rs`, `graph_writes.rs`, `pending_writes.rs`, `encode.rs`, `tuples.rs` | text columns as a native column kind: create, build online, drop, stage writes, search |
| `graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs`, `node.rs` | cursor: run counting from page headers, in-group seek fast path, restart pre-check |
| `graph/src/index/mod.rs`, `indexer.rs`, `graph/src/graph/graph.rs` | fulltext fields leave RediSearch (Vector only); fulltext procedures read the native index |
| `graph/Cargo.toml` | `tantivy` (no default features), `tantivy-query-grammar`, `rust-stemmers`, `rphonetic`, `levenshtein_automata` |
| `bench/fulltext/` | the benchmark harness and the final results (`results/round6/`) |

Two test assertions outside this code changed from `assert_eq!(x, [])` to
`assert!(x.is_empty(), ..)`, because tantivy's trait impls make the empty-array comparison
ambiguous (`effects/v3/emit.rs`, `cch/mod.rs`).

## Verification

- `cargo test -p graph --lib -- index::falkordb`: 254 pass. Of these, 37 are text unit tests.
  Several pin scores to numbers taken from C (`expansions_score_like_redisearch`,
  `idf_and_slop_order_like_redisearch`).
- Flow suites: `test_fulltext_query`, `test_index_create`, `test_index_updates`,
  `test_query_validation`, `test_index_delete`, `test_procedures`, `test_replication`,
  `test_effects_shapes`, `test_memory_usage`, `test_edge_index_scans`, `test_index_scans`. All
  274 tests pass.
- Strict clippy (the CLAUDE.md flag set) is clean.
- Compatibility probes: 900 random fuzzy and prefix queries on real text gave the same hit counts
  as Rust main.

## Benchmarks

Harness: `bench/fulltext/README.md`. Corpora:

- Zipf-synthetic, 100k and 1M docs;
- Simple English Wikipedia, 458k paragraphs.

Each corpus has 43–58 queries across 15–20 categories, plus 16-thread concurrency and a write
phase.

Engines:

- **C:** `master`, macOS build.
- **Rust main:** `main` at `add693e1a4`.
- **Native:** this branch.

All three run one after another on the same machine (Apple Silicon, macOS), on Redis 8.6.

**Caveat:** the machine was shared with desktop apps, at load average 5–9 during these runs, so
differences under about 20% are within noise. Server-reported times.

### Real text (458k docs)

| | C | Native | Rust main |
|---|---|---|---|
| Index memory (used_memory delta) | 378.6 MB | **212.0 MB** | 365.6 MB |
| Index build | 8.8 s | 33.9 s | 10.6 s |
| Concurrent qps (16 threads) | 207 | **4467** | 2362 |
| create ×1 ops/s | 10113 | **967** | 7154 |
| SET text ops/s | 8642 | **484** | 7423 |
| DELETE ops/s | 875 | 949 | 3742 |

| Category | C p99 ms | Native p99 ms | Native / C | Rust main / C |
|---|---|---|---|---|
| single_freq | 4.811 | 1.078 | 0.26× | 0.78× |
| single_med | 0.132 | 0.068 | 0.50× | 0.66× |
| single_rare | 0.022 | 0.012 | 0.50× | 0.31× |
| and2 | 0.199 | 0.192 | 1.04× | 0.80× |
| and3 | 0.258 | 0.356 | 1.26× | 1.18× |
| or | 0.177 | 0.070 | 0.40× | 0.81× |
| not | 8.527 | 3.676 | 0.40× | 0.62× |
| prefix | 0.144 | 0.225 | 0.87× | 1.49× |
| fuzzy1 | 0.551 | 0.876 | 1.43× | 1.11× |
| fuzzy2 | 8.662 | 4.657 | 0.71× | 1.60× |
| phrase | 0.131 | 0.146 | 0.69× | 0.71× |
| group | 0.787 | 0.703 | 0.97× | 0.80× |
| optional | 8.900 | 3.344 | 0.37× | 0.80× |
| field | 0.181 | 0.088 | 0.40× | 0.56× |
| matchall | 34.228 | 12.911 | 0.38× | 0.55× |

The ratio columns are geomeans of per-query ratios, so they can differ from the quotient of the
category medians shown.

### Synthetic, 100k docs

| | C | Native | Rust main |
|---|---|---|---|
| Index memory | 51.5 MB | **28.3 MB** | 49.7 MB |
| Index build | 1.2 s | 3.5 s | 1.4 s |
| Concurrent qps | 498 | **12053** | 10282 |
| create ×1 ops/s | 11982 | 2213 | 9432 |
| SET text ops/s | 9457 | 1130 | 9453 |

p99 vs C: above 1.0 for and3 1.16×, fuzzy1 1.28×, fuzzy2 1.09×, phrase 1.31× and group 1.79×.
Everything else is 0.27–0.93×.

### Synthetic, 1M docs

| | C | Native | Rust main |
|---|---|---|---|
| Index memory | 384.6 MB | **270.0 MB** | 364.4 MB |
| Index build | 12.5 s | 38.9 s | 14.3 s |
| Concurrent qps | 68 | **1916** | 1131 |
| create ×1 ops/s | 11304 | 1542 | 8694 |
| SET text ops/s | 8920 | 756 | 8544 |

p99 vs C: every category is at or below 1.0. fuzzy2 is 0.98× and group 0.70×; the rest are
0.08–0.73×. C's run here happened at load average 13 against native's 6, so the C side is
inflated: read this corpus as "no category clearly above C", not as the margins shown.

Full reports, including client-side times, overlap@10 and the two-field run, are in
`bench/fulltext/results/round6/compare-*.txt`.

## Open issues

These need decisions from reviewers.

1. **Write throughput (blocker).** On real text, a single-doc create runs at about 1k ops/s
   against C's 10k, and SET text at about 0.5k against 8.6k. Each write rewrites about 120
   copy-on-write pages: one per distinct key, and a doc of ~60 words touches ~60 term keys,
   ~60 position keys plus stems.

   Options:
   - **Write buffer:** batch postings per transaction or per publish, then merge, like an LSM
     memtable. This is the most general fix.
   - **Co-locate positions with postings:** store each term's positions in its posting key
     rather than in a separate `\x05` key. This halves the pages touched.
   - **Larger leaves for text columns.**

2. **Index build is about 3–4× C.** It shares the cost above, since the build is batched
   writes.

3. **p99 above C in some categories**, all fixed per-query costs:
   - and3, group and phrase on small corpora;
   - fuzzy1, from the dictionary walk at about 25 ns per group load.

   The scoring rules add about one tree-cursor creation (~1 µs) per expanded word. Making
   `StrRange::new` cheaper would help every native index.

4. **Multi-field scoring:** per field (current) or one shared index per label (RediSearch-
   exact)? The latter changes the storage design.

5. **Prefix expansion cap:** C stops expanding a prefix at 200 terms
   (`maxPrefixExpansions`); Rust main and this branch don't. Which behaviour do we want?

6. **Rust main quirk, found on the way.** When the fulltext index exists before the data, Rust
   main counts every doc twice in a term's df: the doc is indexed on create and again on
   property set, and RediSearch's df is not decremented until its GC runs. Its idf then
   differs from C's. This is separate from this branch.

## Reproducing

```sh
cd bench/fulltext
python3 -m venv --system-site-packages .venv && .venv/bin/pip install redis numpy pyarrow
.venv/bin/python prep_corpus.py synthetic-100k        # also synthetic-1m, real (see README)
REDIS_SERVER=/path/to/redis-8/redis-server .venv/bin/python run.py \
    --module /path/to/libfalkordb.dylib --label native --corpus synthetic-100k \
    --port 6452 --out results/native-synthetic-100k.json --two-field
.venv/bin/python compare.py results/*-synthetic-100k.json > report.md
```
