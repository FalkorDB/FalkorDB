# Spike P0: three facts about the reference engines

Throwaway spike (4 December 2026). Never merged, no engine code changed. Scripts and raw
output are in `spike/p0/`.

| # | Question | Verdict |
|---|---|---|
| 1 | Prefix expansion cap | Rust `main` has **no cap** (5000 of 5000). C has no 200 cap either: it stops a prefix after **100 trie-node visits**, about 80 to 89 terms. |
| 2 | df double count | **Partly reproduced.** Rust `main` doubles df in a race at index creation (8 of 48 graphs), not on every index-first load. Updating the indexed property doubles df on both engines until RediSearch's GC runs. Both change result order. |
| 3 | `rphonetic` on accents | **Reproduced.** 4.0.2 panics on `gómez`; on `feat/native-fulltext` one write or one query with an accented word on a phonetic field kills the server. |

## Engines tested

| Engine | Commit | Notes |
|---|---|---|
| Rust `main` | `add693e1a` (`origin/main`, fetched over SSH today; the fetch worked) | release build, macOS arm64, Redis 8.6.3. RediSearch submodule `994282d30`, `version.h` says 8.6.1. |
| C, published image | `falkordb/falkordb-server:edge-c`, digest `sha256:e643a076056e…`, created 2026-12-01 15:17 UTC | Linux arm64 under Docker, Redis 8.10.2. The image does not name its commit. `master` was at `434c0d475` six minutes before, which pins RediSearch `469c489a3` (2.6.23). |
| C, local build | `Falkor-dev/bin/macos-arm64v8-release/falkordb.so`, built 2026-09-30 from `feat/effects-v3-zstd` | macOS arm64, Redis 8.6.3. Exact commit unknown. Its RediSearch checkout is `311f90126` (2.6.23). |
| Native experiment | `feat/native-fulltext` at `025c59b5f` | release build in a scratch worktree, since removed. Branch not modified. |

The Rust builds used Apple clang 21, not Homebrew clang: RediSearch does not compile with
Homebrew clang 22.1.8 on this machine (see Follow-ups). That cannot affect these results.

Everything goes through `GRAPH.QUERY` and `db.idx.fulltext.queryNodes`. The index is created
with `CREATE FULLTEXT INDEX FOR (n:D) ON (n.t)`.

## 1. Prefix expansion cap

**Verdict: Rust `main` does not cap prefix expansion. C does not cap at 200; it cuts the trie
walk after 100 node visits because its query deadline is never set.**

```bash
python3 spike/p0/repro.py --module target/release/libfalkordb.dylib --label rust-main q1
python3 spike/p0/repro.py --module <c-checkout>/bin/macos-arm64v8-release/falkordb.so --label c-local q1
docker run -d --name p0-c -p 6496:6379 falkordb/falkordb-server:edge-c
python3 spike/p0/repro.py --connect 6496 --label c-edge-image q1
```

`n` nodes, each holding one distinct term `zq<i>x`. Rows returned by `queryNodes('D', 'zq*')`
and by the narrower `zq1*`:

| n terms | Rust `main` `zq*` | C image `zq*` | C local `zq*` | `zq1*` expected | Rust `main` | C (both) |
|---|---|---|---|---|---|---|
| 150 | 150 | 89 | 89 | 61 | 61 | 61 |
| 200 | 200 | 89 | 89 | 111 | 111 | 89 |
| 201 | 201 | 89 | 89 | 111 | 111 | 89 |
| 500 | 500 | 89 | 89 | 111 | 111 | 89 |
| 5000 | 5000 | 88 | 88 | 1111 | 1111 | 88 |

The result is the same whether the index or the data comes first. On C, 90 terms return 90 and
100 terms return 89. Terms of another shape (`zq` + three letters + `k`, 500 of them) return 80.
So the C limit is not a term count.

**Why.**

- RediSearch's default is 200 (`DEFAULT_MAX_PREFIX_EXPANSIONS`, `src/config.h:313` at 8.6).
  That is the standalone module. Both engines call `RediSearch_Init(ctx,
  REDISEARCH_INIT_LIBRARY)` (Rust `src/module_init.rs:247`, C `src/module.c:192`), and
  `initAsLibrary` sets `maxPrefixExpansions = LONG_MAX` in both RediSearch versions (8.6
  `src/module-init/module-init.c:96`, 2.6.23 line 108). Neither engine sets
  `MAXEXPANSIONS` or `MAXPREFIXEXPANSIONS` afterwards.
- C, RediSearch 2.6.23: the query context is `SEARCH_CTX_STATIC(NULL, sp)`
  (`src/redisearch_api.c:678`), whose deadline is `{0, 0}` (`src/search_ctx.h:38`). The prefix
  walk gets that deadline (`TrieNode_IterateContains(..., &q->sctx->timeout)`,
  `src/query.c:553`) and checks it every 100th node (`TimedOut_WithCounter`,
  `src/util/timeout.h:72`; `src/trie/trie.c:806`). A zero deadline is always in the past, so
  the walk stops at the 100th check and the query returns what it has, with no error.
  `master`'s pin `469c489a3` has the same two lines.
- Rust `main`, RediSearch 8.6: `handleIterCommon` calls `SearchCtx_UpdateTime(&it->sctx, 0)`
  (`src/redisearch_api.c`, near line 930, added in `29670040e` "api: per-query timeout"), and
  `updateTime` turns 0 into "no deadline" (`src/redis_index.c:25`). The walk runs to the end.

I read this path; I did not step through it in a debugger.

**For the reference.** RediSearch through Rust `main` expands every term, so the draft's "stops
at 200 terms" is wrong for the engine as linked. A native index that expands everything matches
the reference. A cap, if we want one, is our own named difference. C cannot serve as a second
opinion on any prefix whose subtree has 100 or more trie nodes: it silently drops hits. That
explains Avi's `fla*` and `bol*` gaps against C. Not checked: fuzzy (`%x%`) expansion, which
uses another iterator (`Trie_Iterate`), and the union-of-more-than-20-terms scoring difference
Avi lists.

## 2. df double count

**Verdict: not "every doc twice when the index exists first". Rust `main` doubles df when a
write commits between index creation and the first batch of the background population job.
Separately, any update of the indexed property doubles df on both engines until RediSearch's
fork GC collects, and the GC skips an index with fewer than 100 dead docs. Order changes in
both cases.**

```bash
python3 spike/p0/repro.py --module target/release/libfalkordb.dylib --label rust-main --gc-wait 75 q2
python3 spike/p0/q2_race_fresh.py --module target/release/libfalkordb.dylib --servers 12
python3 spike/p0/q2_gc_watch.py target/release/libfalkordb.dylib 6495
python3 spike/p0/q2_gc_threshold.py target/release/libfalkordb.dylib
```

df cannot be read through the graph API (no `FT.INFO` in library mode, and `db.indexes()`
does not report it). The corpus is 1000 docs with terms held by exactly 1, 2, 5, … 345 docs, so
that `idf = floor(log2(1 + 1001/df))` steps down when df doubles. Score of a one-term query:

| how the graph was built | df 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 333 | 345 |
|---|---|---|---|---|---|---|---|---|---|---|
| expected, true df | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 2 | 1 |
| expected, df × 2 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 1 | 1 |
| data, then index (all engines) | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 2 | 1 |
| index, wait for OPERATIONAL, data (all engines) | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 2 | 1 |
| …then `SET n.t = n.t + ' zz'` (all engines) | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 1 | 1 |
| …then `SET n.other = 1`, Rust `main` | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 2 | 1 |
| …then `SET n.other = 1`, C | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 1 | 1 |

Hit counts are right in every case. Only the scores move.

**(a) The race at index creation, Rust `main` only.** Index creation and the load sent in one
pipeline, with no wait between them:

| | graphs with df doubled |
|---|---|
| Rust `main`, 12 fresh servers × 4 graphs | 8 of 48 |
| Rust `main`, 20 graphs on one warm server | 2 of 20 (1 of 20 in an earlier run) |
| C local, 6 fresh servers × 4 graphs | 0 of 24 |
| C local and C image, 20 graphs each | 0 of 40 |

Cause, from reading the Rust path:

1. `Graph::create_index` registers the index and spawns `populate_index`
   (`graph/src/graph/graph.rs:3647`).
2. From that moment the write path adds documents to it: `Indexer::commit`
   (`graph/src/index/indexer.rs:728`) calls `add_document` whatever the index's pending state.
3. Each population batch reads the latest committed graph and scans the label matrix from
   row 0 (`populate_index_batch`, `graph/src/graph/graph.rs:557`). A node whose `CREATE`
   committed before the first batch is scanned and added again.
4. Both adds use `REDISEARCH_ADD_REPLACE` (`graph/src/index/mod.rs:1422`). The second gives the
   document a new internal id and marks the old one deleted. Each term's posting list keeps
   counting the old entry until the GC rewrites it.

Step 4 is inferred from the scores, which match df × 2 exactly and return to the true values
after a GC cycle. I did not read RediSearch's replace path. I did not find out why C does not
show the race (0 of 64).

I could not reproduce Avi's wording, "the doc is indexed on create and again on property set".
With the index OPERATIONAL first, none of these doubled df on Rust `main`: `UNWIND … CREATE`,
one `CREATE` per query, `CREATE (n:D {id}) SET n.t = …`, `MERGE … ON CREATE SET`, with or
without a Range index on `id` beside it. I did not run his harness.

**(b) Updates, both engines.** Rewriting the indexed property re-adds the document, and df
stays doubled until the fork GC runs (every 30 s, `DEFAULT_FORK_GC_RUN_INTERVAL`). On Rust
`main`, after 1000 updated docs:

```text
 +0s  [8, 7, 6, 5, 4, 3, 2, 1, 1, 1]
+35s  [8, 7, 6, 5, 4, 3, 2, 1, 1, 1]
+70s  [9, 8, 7, 6, 5, 4, 3, 2, 2, 1]
```

The GC does nothing while fewer than 100 docs were deleted since its last run
(`forkGcCleanThreshold`, `src/fork_gc.c:1020`). With 50 docs updated on Rust `main`, the terms
those docs hold were still doubled 150 s later:

```text
50 docs updated, +0s    [8, 7, 6, 5, 4, 3, 2, 2, 1, 1]
50 docs updated, +150s  [8, 7, 6, 5, 4, 3, 2, 2, 1, 1]
```

C also re-adds the document when an unrelated property changes (`SET n.other = 1`); Rust
`main` does not.

**Does it change order?** Yes. 333 docs `rimok rimok u u u` and 345 docs `kovat u` (`u` unique
per doc). Top 5 of `queryNodes('D', 'rimok|kovat')`, same on all three engines:

```text
data, index                           0:1.33    1:1.33    2:1.33    3:1.33    4:1.33
data, index, SET n.t = n.t + ' zz'    333:1.00  334:1.00  335:1.00  336:1.00  337:1.00
```

With true df the `rimok` docs lead (idf 2 × 2/3); with df doubled both idf are 1 and the
`kovat` docs lead. The floor in the idf makes such flips rare but real: a term moves a whole
step or not at all.

**For the reference.** RediSearch's scores depend on write history, not only on the data. To
use Rust `main` as the ranking reference:

- Build the reference graph data first, index second, and wait for OPERATIONAL; or create the
  index, wait for OPERATIONAL, then load. Neither doubled df in any run here.
- After updates or deletes, the reference is right only once the GC has run, and it never runs
  for fewer than 100 dead docs. A differential test with updates must compare hit sets only, or
  update at least 100 docs and wait more than 60 s, or rebuild the reference index.
- The draft's promise needs that qualifier: order matches RediSearch 8.6 **on a freshly built
  or fully collected index**. A native index with exact df will otherwise disagree with the
  reference after writes, and the native one is the one that is right.

## 3. `rphonetic` on accented input

**Verdict: reproduced standalone, and reachable on `feat/native-fulltext`: accented text on a
phonetic field goes to `rphonetic` unfolded, and the panic takes the server down.**

Standalone, `rphonetic = "=4.0.2"` as in the branch's `Cargo.lock`, called as the branch calls
it (`double_metaphone(token).primary()`):

```bash
cd spike/p0/rphonetic-repro && cargo run --release
```

```text
gomez      ok     "KMS"
gómez      PANIC  end byte index 2 is not a char boundary; it is inside 'Ó' (bytes 1..3 of string)
señor      PANIC  end byte index 3 is not a char boundary; it is inside 'Ñ' (bytes 2..4 of string)
zoë        PANIC  end byte index 3 is not a char boundary; it is inside 'Ë' (bytes 2..4 of string)
garcía     PANIC  end byte index 5 is not a char boundary; it is inside 'Í' (bytes 4..6 of string)
café       PANIC  end byte index 4 is not a char boundary; it is inside 'É' (bytes 3..5 of string)
résumé     PANIC  start byte index 2 is not a char boundary; it is inside 'É' (bytes 1..3 of string)
façade     ok     "FST"
müller     ok     "MLR"
9 of 23 words panic
```

The panic is a `&value[start..start + length]` slice by character count on a UTF-8 string
(`rphonetic-4.0.2/src/double_metaphone.rs:234`). Not every accented word panics.

On the branch, nothing folds or filters before the call. `Analyzer::new` builds
tokenizer → `LowerCaser` → stop words (`graph/src/index/falkordb/text/analyzer.rs`), and
`phonetic_codes` passes the lowercased token straight in (line 285). It is called when indexing
a phonetic field (`index_terms`, via `indexed_codes`, for tokens of 3 bytes or more) and when a
query term is expanded against a label with a phonetic column (`text/query.rs:687`).

```bash
python3 spike/p0/q3_phonetic.py --module <native-fulltext build>/libfalkordb.dylib --label native
```

Each row is a fresh server with `CREATE FULLTEXT INDEX FOR (n:P) ON (n.name) OPTIONS
{phonetic: 'dm:en'}`:

| step | `feat/native-fulltext` | Rust `main` |
|---|---|---|
| `CREATE (:P {name: 'gomez'})`, query `gomes` | ok, 1 row | ok, 1 row |
| `CREATE (:P {name: 'gómez'})` | **server exits** | ok |
| `CREATE (:P {name: 'GÓMEZ'})` | **server exits** | ok |
| create the index over an existing `'señor garcía'` | **server exits** during the build | ok |
| `queryNodes('P', 'gómez')` against a stored `gomez` | **server exits** | ok, 1 row |
| same write and query on a field that is not phonetic | ok | ok |

Redis log on the branch: `FalkorDB panic: panicked at …/rphonetic-4.0.2/src/double_metaphone.rs:234:38:
end byte index 2 is not a char boundary`, then the process exits with status 1. A read-only
query is enough.

Why 274 flow tests pass: the phonetic tests use only `felix` / `phelix`, and
`test_fulltext_query.py`, `test_index_create.py` and `test_persistency.py` contain no non-ASCII
byte.

**For the reference.** Nothing changes for RediSearch through Rust `main`: it handles accented
text on a phonetic field without error, working on bytes as S2 described. It confirms S2: the
crate is not usable as is, and the differential test for phonetics must include non-ASCII
tokens.

## Draft issues (not posted)

### Rust `main`: a write right after `CREATE FULLTEXT INDEX` is indexed twice

**Title:** fulltext: documents written while an index is being populated are added to
RediSearch twice, which inflates df and changes scores

On `main` at `add693e1a`. When a write commits between the creation of a fulltext index and
the first batch of its background population, the nodes it created are added to RediSearch by
the write path and again by the population job. Hit counts stay right. The document frequency
of every term in those nodes is doubled, so TFIDF scores drop, and the order of a multi-term
query can change. RediSearch's GC repairs it after 30 s or more, but never when fewer than 100
documents were affected.

Reproduce: `python3 spike/p0/q2_race_fresh.py --module target/release/libfalkordb.dylib` on
branch `claude/fulltext-spike-p0-9ce8d7`. It sends `CREATE FULLTEXT INDEX` and four
250-node `UNWIND … CREATE` queries in one pipeline, then reads the score of a term held by 200
of 1000 nodes. Expected 2.0 every time; observed 1.0 in 8 of 48 graphs. The C engine: 0 of 64.

Cause: `Indexer::commit` (`graph/src/index/indexer.rs:728`) adds documents to an index that is
still under construction, and `populate_index_batch` (`graph/src/graph/graph.rs:557`) scans the
latest committed graph from row 0, so it meets those nodes again. Both use
`REDISEARCH_ADD_REPLACE`. Vector indexes on the same path are probably affected the same way
(not tested).

Possible directions, not tried: have the population job start from the graph version the index
was created in and leave later versions to the write path, or have the write path skip an index
whose population has not yet passed the node.

### C `master`: a prefix query silently returns a partial result

**Title:** fulltext: `queryNodes` with a prefix returns at most about 89 terms' documents (C
engine)

Not a bug in `main`. On `falkordb/falkordb-server:edge-c` (image of 2026-12-01), 500 nodes with
distinct terms `zq0x` … `zq499x`: `CALL db.idx.fulltext.queryNodes('D', 'zq*')` returns 89
nodes, with no error. The query context built in `handleIterCommon` (RediSearch fork 2.6.23,
`src/redisearch_api.c:678`) has a zero deadline, and the trie walk checks the deadline at its
100th node and stops. Rust `main` returns 500.

## Follow-ups seen in passing (not investigated)

- Rust `main` rejects `CALL db.idx.fulltext.createNodeIndex('D', 't')` with "Received 2
  arguments to procedure 'db.idx.fulltext.createNodeIndex', expected at most 1". Both C builds
  accept it.
- `deps/RediSearch` fails to build with Homebrew clang 22.1.8 on macOS (`boost/cstdfloat`: "The
  compiler does not support any radix-2 floating-point types"), which is the compiler
  `CLAUDE.md` tells macOS users to export. Apple clang 21 builds it.

## Not reproduced, not checked

- Avi's description of the double count as deterministic ("indexed on create and again on
  property set"). Only the race and the update case reproduce here. His harness was not run.
- Why C does not show the index-creation race.
- RediSearch's internals for REPLACE and df (inferred from scores, not read).
- The exact commit of the C image and of the local C build.
- Fuzzy expansion limits, and scoring of unions of more than 20 terms.
- Linux for the Rust engine: all Rust runs are macOS arm64. The race rate will differ there.
- The `rphonetic` panic under the engine on Linux (the standalone panic is platform-independent
  string slicing).
