# Native fulltext index: handover

Branch `feat/native-fulltext`, based on `main` at `05f155487b`. This is an **experiment for
review, not ready to merge**. It replaces RediSearch as the engine behind fulltext indexes with
an inverted index of our own, versioned with the graph (MVCC) like the native Range index.
RediSearch now holds only Vector fields.

This is the third design. The first kept postings as tuples in the Range index's tree and was
5–18× slower than C at writes. The second stored copy-on-write posting lists, and scored with BM25
instead of TFIDF. This one keeps those lists but shares them between versions, and appends to them
in place.

## Summary

| | Status |
|---|---|
| Full flow suite | 1,916 pass, 0 fail, 2 skipped |
| Query p99 vs C | at or below C in 229 of 232 cases ([latest numbers](#latest-numbers)) |
| Query p99 vs Rust main | **target not met**: at or below in 203 of 232 cases. Two-field and short multi-word queries are above, by a few microseconds |
| Index memory | 0.62× of C, 0.65× of Rust main, on real text |
| Concurrent read throughput | 24–28× C, 1.4–2.2× Rust main |
| Writes while a long read runs | no longer wait for it (they do on Rust main) |
| Write time | creates of 100 documents, text updates and deletes are faster than C. Single creates take 1.08× C's time and 0.89× Rust main's |
| Index build | 5.2 s, against 8.4 s in C and 9.5 s in Rust main |
| Scores vs RediSearch's `BM25STD` | equal, but for the cases [listed](#scoring) |

## Design

### Storage

Each fulltext field of a label (or relationship type) is one **text column**, a `TextIndex`. It
forks, publishes, builds online and rolls back with the rest of the index. Everything in it is
copy-on-write except the posting lists, which versions share ([below](#shared-posting-lists)).

| Part | File | What it holds |
|---|---|---|
| Documents | `text/docs.rs`, `paged.rs` | doc number → entity, length, text hash; and entity → doc number |
| Terms | `text/terms.rs` | a hash trie from a term to its posting list |
| Posting lists | `text/postings.rs` | a tree of packed leaves of up to 128 `(doc number, frequency, positions)` |
| Dictionary | two `StrTree`s | the distinct terms in order, for prefix and fuzzy queries, and the same words reversed, for fuzzy ones |

A term is keyed as the word itself, `\x02stem` for a stem and `\x03code` for a Double Metaphone
code. Only exact words keep positions.

**Why writes are cheap.** A text gets the next **doc number** when it is written, so its postings
always go at the end of each list. They are written into the list's last leaf in place, which keeps
some room for it. Only a term that no document had before copies a path of the term table. The terms
of a text are looked up together, a level of the table at a time, so that cache misses overlap.

**Changing or deleting a text** kills its doc number; readers skip dead numbers. Numbers are not
reused.

#### Shared posting lists

The idea is from Twitter's Earlybird. What makes it work under MVCC:

- **A doc number is never used twice, in any version.** Versions of a column share the counter. A
  posting counts in a version only if that version's own document table, which is copy-on-write, has
  the number. So a reader of an old version does not see what was written after it, and what a
  rolled-back write left behind belongs to nobody.
- **A term's document count is bounded by the version's last number,** so a version's scores do not
  change as later ones are written.
- **Nothing is ever removed from a shared list.** A document that is dead in one version may be alive
  in the one before, so cleaning gives the version that cleans a new list of its own.
- **Order.** A writer holds the column's number counter while it puts a document into its lists, so
  each list stays sorted even when an index build and a writer have a version each.
- **Locks.** Each list has a small lock. A writer holds it for one append. A reader holds it to take
  a reference to the list, or while it reads a list of one leaf (at most 128 documents).
- **Rolled-back writes.** The next write sees a gap in the numbers, and it and those after it clean
  for the missing documents as for dead ones. Until then they still count in a term's document count,
  as dead documents do.

**Cleaning.** Each write that kills a document also cleans a share of the lists in proportion to
the document's length, with a cursor that rolls over the terms. There is no background job and no
pause. After the whole corpus had been rewritten three times, about 14% of postings were dead and
memory had levelled off.

### What comes from a crate, and what doesn't

- **Own tokenizer** (`text/analyzer.rs`), reproducing RediSearch's. The `tantivy` crate is gone.
- **`tantivy-query-grammar`** gives the Lucene query tree, `UserInputAst`, and parses Lucene text
  into it.
- **`rust-stemmers` 1.2** is the same Snowball 2.1 that RediSearch bundles. It gave no
  differences over the 866k words of the real corpus.
- **`rphonetic`** gives Double Metaphone codes, and **`levenshtein_automata`** matches fuzzy terms.

### Query path

1. `text/redisearch_syntax.rs` parses RediSearch query syntax (`-x`, `~x`, `a|b`, `@field:`,
   `%x%`/`%%x%%`, `x*`, phrases, groups) and builds the Lucene query tree from it directly.
   `to_lucene` gives the same query as Lucene text, and a test checks that `tantivy-query-grammar`
   reads that text into a tree with the same hits and scores.
2. `text/query.rs` evaluates the tree. Every sub-query yields `(doc, score)` sorted by doc, and
   clauses merge them. A frequent term beside a rare one is probed at the rare one's docs, not
   read whole.

A fuzzy query splits its word in two. An edit falls in one half or the other, so the terms are found
by walking the dictionary from the half that has fewer edits: the first half in the dictionary, the
second in the reversed one. A prefix of many terms is merged through a bitset.

A query over one field works on doc numbers and maps them to entities at the end. A query over
several fields maps postings to entities first, because each field numbers its own documents.

### Scoring

Scores are RediSearch's **`BM25STD`**, with its constants (`k1` = 1.2, `b` = 0.75). This changes
the scores users see: C and Rust main both use TFIDF.

RediSearch itself is the reference here, down to its `float` constants.

- **idf** is `ln(1 + (N - df + 0.5) / (df + 0.5))`.
- **Document length** counts the raw tokens. Stems and phonetic codes are not counted.
- **Fields make one document.** A term's frequency and the length are summed over the label's
  fields, each times the field's weight, and `df` is the number of documents with the term in any
  field.
- **Expansion:** a term expands to itself, its phonetic code, `+stem` and the stem.
- **Indexing minimums:** stems are indexed only for tokens of 4 bytes or more, phonetic codes
  only for 3 bytes or more, and only the primary Double Metaphone code.
- **Prefix and fuzzy** are quick unions: a doc scores as the first expanded term that holds it.
- **Negation** scores 0. `*` scores by document length alone.
- **Fuzzy matching** reproduces RediSearch's trie quirk: a term one character longer than the
  distance allows still matches when the automaton is alive after it. With two edits, a few of the
  words RediSearch reports this way are left out (see below).

**Known differences from RediSearch's `BM25STD`**, found by running the same 30k real documents
and queries through both (Rust main, rebuilt with its scorer set to `BM25STD`). Hits and scores
were otherwise equal, on one field and on two weighted fields:

| Query | Difference |
|---|---|
| Prefix or fuzzy with many terms | RediSearch switches to a heap whose order decides which term a doc scores as |
| Two-edit fuzzy (`%%born%%`) | RediSearch also reports a few words three edits away, such as `rno`. We leave out those that the split walk does not reach: 1 of 349,352 hits in a check over the benchmark's words |
| A phrase across two fields | RediSearch can match from the end of one field into the next; we don't (±1 hit) |
| `a -11`, `of -13th` | RediSearch reads `-11` as a word and returns nothing; we read it as "not 11" |
| Phonetic fields | RediSearch gives a word of one or two letters the previous word's code. This is a bug there, and we don't copy it |

## Change map

| File | What |
|---|---|
| `graph/src/index/falkordb/text/mod.rs` | the text column: staging, writing, deleting, cleaning |
| `graph/src/index/falkordb/text/postings.rs` | posting lists |
| `graph/src/index/falkordb/text/terms.rs` | the term table |
| `graph/src/index/falkordb/text/docs.rs`, `paged.rs` | document numbers |
| `graph/src/index/falkordb/text/analyzer.rs` | tokenizer, stemmer, phonetic codes |
| `graph/src/index/falkordb/text/redisearch_syntax.rs` | RediSearch query syntax to Lucene |
| `graph/src/index/falkordb/text/query.rs` | evaluation and scoring |
| `graph/src/index/falkordb/falkordb_index.rs`, `graph_writes.rs`, `pending_writes.rs`, `encode.rs`, `tuples.rs` | text columns as a native column kind: create, build online, drop, stage writes |
| `graph/src/index/falkordb/data_structures/cow_btree/str_cursor.rs`, `node.rs` | a forward seek for the string cursor, and fewer decoded separators on a batch write |
| `graph/src/index/mod.rs`, `indexer.rs`, `graph/src/graph/graph.rs` | fulltext fields leave RediSearch; fulltext procedures read the native index |
| `bench/fulltext/` | the benchmark harness, `oracle.py`, and the final results (`results/round10/`) |

Flow tests that changed:

- `test_index_scans.py` `test15` expects BM25 scores.
- `test_concurrent_query.py` uses a Vector index where it needs a writer to wait for the write
  lock, since a fulltext index no longer makes it wait. `test_04` is new: writes to a fulltext
  index run beside a long read.
- `test_imdb.py` waits for its index to be built before querying it. It relied on the build
  finishing within a few milliseconds.

MVCC tests that changed (`tests/test_mvcc.py`, `tests/mvcc_history.py`):

- The two tests that used a fulltext index to turn the write lock on now run once with a Vector
  index and once with a fulltext one. Each checks how a write publishes while its index exists:
  under the lock with Vector, beside the readers with fulltext.
- The Vector runs keep the coverage of RediSearch's index lifecycle and of the lock, but their nodes
  hold no vectors. So no history test now checks that a RediSearch index built under writers holds
  every document. The fulltext runs check that for the native index.

## Verification

- `cargo test --workspace`: all pass. Posting lists, the term table and the paged arrays are
  checked against simple models under random writes, with older versions held and compared. Whole
  queries are checked against a naive search of the texts, over one and two fields.
- Full flow suite: 1,916 pass, 0 fail on the latest build, and on the one benchmarked in round 10. A
  run between the two, after adding a debug
  assertion and editing comments, was on a machine at load 150 and had 4 failures:
  - Three in `test_pending_queries_limit.py`. Its 3,000-connection flood overflowed the machine's
    connection backlog of 128. The same flood had connections reset in 2 of 40 runs on Rust main
    and 1 of 40 here, and no server died.
  - `test_bulk_insertion.py` `test13` expected an edge Range index right after the load, and it was
    probably still being built. It passed 3 of 3 reruns.
- Strict clippy (the CLAUDE.md flag set) is clean.
- `bench/fulltext/oracle.py`: 4,800 queries over 30k real documents against RediSearch's own
  `BM25STD`. Every difference falls in one of the classes listed under [Scoring](#scoring).
  The speed-up work that followed changed no hit or score in them, other than for repeated words.
- `tests/test_mvcc.py` and `tests/test_concurrency.py`: 21 pass, on a build that asserts documents
  always reach a posting list in number order. The history checker replays every write serially and
  compares all reads and the final fulltext index with the replay.
- Jepsen (`tests/jepsen`), 120 s each: valid with index faults (52,978 transactions), and with
  index, pause and kill faults (33,160).
- For the shared lists, all of this was run again: the full flow suite (1,916 pass, 0 fail), the MVCC
  and concurrency tests (21 pass), the 4,800 oracle queries (same hits and scores as before), and
  Jepsen: valid with index faults (48,379 transactions in 120 s) and with index, pause and kill faults
  (60,645 in 300 s). A first run with kills, of 120 s, found no bad data but failed its check that
  every index operation ran: its random schedule had the server down for about 106 of them.
- A stress test for the shared lists ran four writers, with two in five writes rolled back, beside six
  readers. Each read compared, in one query, the fulltext index with a scan and one fulltext query's
  scores with another's: no difference in 62,137 checked reads. Unit tests check the same on forks
  of a column that are held, given up, or both written.

## Benchmarks

Harness: `bench/fulltext/README.md`. Engines: **C** (`master`, macOS build), **Rust main** at
`da8654d21d`, and **Native** (this branch), one after another on the same Apple Silicon Mac, on
Redis 8.6. Times are server-reported.

**Caveat:** the machine was shared with desktop apps, at load average 9–11, and p99 rests on the
slowest 2 of 200 runs. Treat differences under about 20% as noise.

### Latest numbers

The tables after this section are from round 10, before the queries, the index build and the writes
were made faster. These are from after it: the same queries with the engines interleaved, 36 to 240 runs
each, real text, median server time in µs.

| Query | C | Rust main | Round 10 | Now |
|---|---|---|---|---|
| `%strengthened%` | 442 | 382 | 448 | **37** |
| `%%titles%%` | 8,579 | 7,000 | 3,674 | **1,343** |
| `"united states"` | 4,747 | 3,964 | 3,254 | **996** |
| `"true church"` | 96 | 68 | 86 | **42** |
| `fla*`, count | 280 | 776 | 447 | **220** |
| `fla*`, top 10 | 321 | 844 | 506 | **314** |
| `bol*`, top 10 | **139** | 329 | 215 | 149 |
| `@title:kelly @text:rape` | 23 | **10** | 25 | 13 |

Over 116 queries, each as a count and as a top 10, the median is above C's in one case (`bol*`, top
10, where C returns 613 of the 2,378 matches) and above Rust main's in 27, nearly all by 1–4 µs.
These counts are from the final build. The table is from just before the lists were shared, which
changed query times by about 1% overall.

Part of the gain is in shared code: `count`, `max` and `min` over a column, and `ORDER BY … LIMIT`.

| Index on real text | C | Rust main | Round 10 | Now |
|---|---|---|---|---|
| Build | 8.4 s | 9.5 s | 12.6 s | **5.2 s** |
| Memory | 379 MB | 364 MB | **208 MB** | 235 MB |

Writes on real text, engines interleaved, 3,000 of each (300 of the batches), wall time per query in
µs. Round 10's column is its design, measured again in the same run:

| Write | C | Rust main | Round 10 | Now |
|---|---|---|---|---|
| Create one document | **107** | 129 | 149 | 115 |
| Create 100 documents | 2,600 | 3,005 | 4,575 | **1,948** |
| Change a text | 119 | 123 | 153 | **115** |
| Delete | 275 | **106** | 112 | 110 |

Without a fulltext index, a single create takes 74 µs in C and 90 µs here. So the index itself adds
less than C's does (24 against 35 µs), and the rest is the engine's write path.

Eight readers beside one writer, 200k documents:

| | C | Rust main | Round 10 | Now |
|---|---|---|---|---|
| Queries/s without a writer | 1,739 | 3,011 | 10,484 | **10,525** |
| Queries/s beside the writer | 587 | 1,755 | 9,348 | **9,522** |
| Creates/s beside the readers | 108 | 179 | 2,562 | **3,306** |

### Real text (Simple English Wikipedia, 458k paragraphs)

| | C | Native | Rust main |
|---|---|---|---|
| Index memory | 378.5 MB | **209.0 MB** | 365.6 MB |
| Index build | 9.0 s | 12.4 s | 10.0 s |
| Concurrent queries/s (16 threads) | 205 | **5,792** | 2,640 |
| Creates/s, one document each | 10,073 | 5,994 | 7,340 |
| Creates/s, 100 documents each (documents/s) | 35,148 | 23,383 | 28,712 |
| Text updates/s | 8,661 | 6,527 | 7,365 |
| Deletes/s | 905 | 3,862 | 3,877 |

| Category | C p99 ms | Native p99 ms | Rust main p99 ms | Native / C | Native / Rust main |
|---|---|---|---|---|---|
| single_freq | 5.878 | 0.993 | 5.204 | 0.21× | 0.30× |
| single_med | 0.133 | 0.040 | 0.605 | 0.29× | 0.13× |
| single_rare | 0.022 | 0.006 | 0.007 | 0.26× | 0.84× |
| and2 | 0.198 | 0.126 | 0.217 | 0.55× | 0.66× |
| and3 | 0.263 | 0.134 | 0.216 | 0.54× | 0.81× |
| or | 0.166 | 0.052 | 0.111 | 0.29× | 0.45× |
| not | 9.262 | 1.710 | 5.300 | 0.23× | 0.39× |
| prefix | 0.142 | 0.206 | 0.322 | 0.92× | 0.59× |
| fuzzy1 | 0.566 | 0.512 | 0.426 | 0.92× | 1.13× |
| fuzzy2 | 9.364 | 3.629 | 9.622 | 0.46× | 0.42× |
| phrase | 0.114 | 0.097 | 0.073 | 0.54× | 0.68× |
| group | 0.778 | 0.320 | 0.660 | 0.46× | 0.55× |
| optional | 7.379 | 1.557 | 7.005 | 0.25× | 0.26× |
| field | 0.175 | 0.056 | 0.302 | 0.32× | 0.24× |
| matchall | 34.428 | 11.847 | 16.625 | 0.34× | 0.71× |
| mf_any | 0.032 | 0.010 | 0.009 | 0.36× | 1.03× |
| mf_title | 0.051 | 0.010 | 0.007 | 0.22× | 1.15× |
| mf_text | 0.033 | 0.011 | 0.009 | 0.31× | 1.03× |
| mf_both | 0.027 | 0.014 | 0.009 | 0.65× | 1.73× |
| mf_or | 0.042 | 0.010 | 0.007 | 0.29× | 1.36× |

### Synthetic (Zipf, 100k documents)

| | C | Native | Rust main |
|---|---|---|---|
| Index memory | 51.4 MB | **27.7 MB** | 49.7 MB |
| Index build | 1.2 s | 1.4 s | 1.4 s |
| Concurrent queries/s | 509 | **12,259** | 8,684 |
| Creates/s, one document each | 11,898 | 7,709 | 8,898 |
| Text updates/s | 9,878 | 8,349 | 9,546 |
| Deletes/s | 894 | 9,252 | 9,564 |

| Category | C p99 ms | Native p99 ms | Rust main p99 ms | Native / C | Native / Rust main |
|---|---|---|---|---|---|
| single_freq | 1.037 | 0.368 | 0.558 | 0.36× | 0.68× |
| single_med | 0.075 | 0.009 | 0.012 | 0.23× | 0.80× |
| single_rare | 0.025 | 0.005 | 0.005 | 0.21× | 0.98× |
| and2 | 0.067 | 0.026 | 0.033 | 0.35× | 0.85× |
| and3 | 0.033 | 0.014 | 0.013 | 0.40× | 1.07× |
| or | 0.034 | 0.011 | 0.016 | 0.33× | 0.66× |
| not | 3.758 | 0.819 | 2.131 | 0.22× | 0.37× |
| prefix | 0.072 | 0.029 | 0.068 | 0.34× | 0.36× |
| fuzzy1 | 0.066 | 0.063 | 0.067 | 0.97× | 0.92× |
| fuzzy2 | 0.429 | 0.434 | 0.625 | 1.03× | 0.53× |
| phrase | 0.255 | 0.198 | 0.199 | 0.68× | 0.82× |
| group | 0.090 | 0.027 | 0.058 | 0.34× | 0.52× |
| optional | 3.087 | 0.695 | 2.302 | 0.21× | 0.30× |
| field | 0.031 | 0.013 | 0.011 | 0.35× | 0.88× |
| matchall | 7.558 | 2.379 | 3.992 | 0.31× | 0.60× |
| mf_any | 0.075 | 0.047 | 0.043 | 0.52× | 0.83× |
| mf_title | 0.034 | 0.024 | 0.018 | 0.60× | 1.26× |
| mf_text | 0.068 | 0.040 | 0.040 | 0.52× | 0.85× |
| mf_both | 0.027 | 0.024 | 0.010 | 0.82× | 1.18× |
| mf_or | 0.030 | 0.020 | 0.014 | 0.64× | 1.17× |

The ratio columns are geometric means of per-query p99 ratios, so they can differ from the
quotient of the medians shown. `mf_*` are queries over a two-field index of 100k documents.

**Prefix and fuzzy, measured again** in round 10 with the engines interleaved and 750 runs a query, because
they sit nearest to C:

- Fuzzy is level with C, within a few percent, for one edit. For two edits it is level on synthetic
  text and takes under half of C's time on real text.
- `fla*` and `bol*` take 1.5× C's median time. C stops expanding a prefix at 200 terms, and returns
  1,898 and 613 matches where we return 7,125 and 2,378. `dicti*`, where both return the same 454
  matches, takes about a third of C's time.

Full reports are in `bench/fulltext/results/round10/compare-*.txt`.

### Where write time went in round 10

A create spent about 57 µs on the index, against about 30 µs in C. Most of it was the price of
versions, which sharing the lists has since removed: the path to each of a text's terms was copied. The rest was mainly rewriting a dictionary
page for each word seen for the first time. Grouping a batch's postings by term was tried. It
gained 3–5% on 100-document creates and nothing on single ones, so it was left out.

### Where round 10 was slower than Rust main

One-edit fuzzy has since gone below Rust main. The target was a p99 at or below both C and Rust main. These categories miss it against Rust main:

| Category | Corpus | Native p99 | Rust main p99 | Ratio |
|---|---|---|---|---|
| fuzzy1 | real | 0.512 ms | 0.426 ms | 1.13× |
| mf_both | real / synthetic | 14 / 24 µs | 9 / 10 µs | 1.73× / 1.18× |
| mf_or | real / synthetic | 10 / 20 µs | 7 / 14 µs | 1.36× / 1.17× |
| mf_title | real / synthetic | 10 / 24 µs | 7 / 18 µs | 1.15× / 1.26× |
| and3 | synthetic | 14 µs | 13 µs | 1.07× |

`mf_any` and `mf_text` are at 1.03× on real text, within noise. Two-field queries cost more because
each field numbers its own documents, so postings are mapped to entities before they are merged.

### How soon a new index answers

Time from `CREATE FULLTEXT INDEX` until a query is answered, on short texts:

| Documents | C | Native | Rust main |
|---|---|---|---|
| 1,000 | 1–2 ms | 7–14 ms | 1–3 ms |
| 50,000 | about 78 ms | about 415 ms | about 460 ms |

A test or script that queries straight after creating an index may now have to wait for it.

## Open issues

These need decisions from reviewers.

1. **Scores change for users.** Fulltext scores move from TFIDF to BM25. Ordering by score gives
   different results from C and from today's Rust, and queries that compare scores with a constant
   will behave differently.
2. **Single creates** take 8% longer than in C, because of the engine's write path and not the
   index. Is that acceptable here?
3. **Prefix expansion cap.** C stops at 200 terms; Rust main and this branch don't. Which do we
   want?
4. **Two-field queries** are slower than on Rust main, by a few microseconds. Accept, or keep
   tuning?
5. **Not measured on this design:** Linux, and a corpus of 1M documents or more.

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

To compare scores with RediSearch's `BM25STD`, build `main` with the scorer name in
`src/module_init.rs` changed from `TFIDF` to `BM25STD`, and run:

```sh
.venv/bin/python oracle.py native.dylib main-bm25std.dylib work/corpus-real.jsonl \
    work/queries-real.json 30000
```
