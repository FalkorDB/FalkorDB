# Fulltext benchmark harness

Compares fulltext-index behaviour of FalkorDB modules (C reference, Rust main, the
native-fulltext branch build) on identical corpora and query sets. It touches no engine code.

## Setup

```sh
python3 -m venv --system-site-packages .venv   # needs redis-py, numpy, pyarrow (pyarrow only for `real`)
.venv/bin/pip install redis numpy pyarrow      # if not already importable
```

Needs a Redis 8.x `redis-server` (the C module refuses Valkey): `--redis PATH`, or
`REDIS_SERVER`, or the one on `PATH`. `run_all.sh` takes the modules from `C_MODULE` and
`RUST_MODULE`. Ports 6450-6460 only, never 6379. Everything lives in
`work/` (gitignored): corpora, per-run server dir (private copy of the module, log), logs.

## Corpora (`prep_corpus.py <name>`)

| name | content |
|---|---|
| `synthetic-100k`, `synthetic-1m` | Zipf (s=1.1) over 50k synthetic alnum words (3-30 chars, ~5% with digit suffix), docs of 10-60 words, 3-6 word titles; seed fixed |
| `real` | Simple English Wikipedia (wikimedia/wikipedia 20231101.simple parquet, `work/raw/simple.parquet`; download: `curl -L -o work/raw/simple.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet`), one paragraph (150-1000 chars) per doc, title = article title |

Prep also writes `work/queries-<name>.json`: concrete query instances picked from the corpus by
document frequency (frequent / medium / rare terms, co-occurring AND terms, bigrams for
phrases, ...). The same file is used for every engine, so hit counts are comparable.

## Running

```sh
.venv/bin/python prep_corpus.py synthetic-100k
.venv/bin/python run.py --module /path/to/falkordb.so --label c --corpus synthetic-100k \
    --port 6450 --out results/c-synthetic-100k.json [--two-field]
./run_all.sh synthetic-100k --two-field     # C then rust-main (env C_MODULE / RUST_MODULE override)
.venv/bin/python compare.py results/*.json [--base c] [--detail] > report.md
```

The runner starts its own redis-server (copying the module first so rebuilding the original
cannot kill a loaded dylib), runs all phases, and stops only that server. For the branch build
use e.g. `--label native --module .../libfalkordb.dylib --port 6452`.
Useful flags: `--runs 200` (per query series), `--cap 6` (seconds cap per series),
`--conc-secs 20`, `--skip queries,conc,writes`.

## What is measured

1. Load `(:Doc {id, text})` via batched `UNWIND $rows CREATE` (5000/batch, `CYPHER rows=[...]` prefix params).
2. `CREATE FULLTEXT INDEX FOR (d:Doc) ON (d.text)` (falls back to `db.idx.fulltext.createNodeIndex`);
   build time = DDL call + polling `CALL db.indexes()` until every row has `status = OPERATIONAL`.
3. Memory before/after index: `MEMORY PURGE`, then INFO `used_memory`/`used_memory_rss` and
   `GRAPH.MEMORY USAGE` (integer MB only, so `used_memory` delta is the precise index cost).
4. Queries (`CALL db.idx.fulltext.queryNodes('Doc', $q)`), two variants each: `count(node), max(score)`
   and `node.id, score ORDER BY score DESC LIMIT 10`. Categories: single_freq/med/rare, and2, and3, or,
   not, prefix, fuzzy1 (`%w%`), fuzzy2 (`%%w%%`), phrase, group, optional (`a ~b`), field (`@text:w`),
   matchall (`*`). Single client, 20 warmup, up to 200 runs (time-capped); p50/p99/mean of server-reported
   "Query internal execution time" and of client wall time.
5. Concurrency: 16 threads, uniformly random mix of the count queries, 20 s: qps, p50, p99.
6. Writes with the index present (after creating a Range index on `Doc.id`): CREATE batch 1 and 100,
   `MATCH (d:Doc {id:$id}) SET d.text`, `DELETE`; ops/s and per-op p50/p99, each capped at 10 s;
   plus a visibility check (unique token searchable after SET).
7. `--two-field`: separate graph `ft2` (first 100k docs with title+text), index on both fields, queries
   unrestricted, `@title:`, `@text:`, and combinations.

`compare.py` prints: hit-count mismatches (queries whose count differs between engines, listed first),
overlap@10 of top-10 ids vs the baseline, max-score differences, build/memory table, latency tables
(server and client; per-category median of per-instance p50/p99 and geomean ratio vs baseline),
concurrency, writes.

C and Rust main score with TFIDF and the native index with BM25, so overlap@10 and the max-score
table differ between them by design. `oracle.py` checks the native scores against RediSearch's own
`BM25STD` (see `docs/native-fulltext-handover.md`, Reproducing).
