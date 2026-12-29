# Jepsen tests for FalkorDB's MVCC

Elle list-append against one FalkorDB server, checked for strict serializability.

The server is either a local process (`--server`, `--module`) or a published image run in Docker (`--image`). CI uses the image.

Each Elle transaction is **one Cypher query**:

- An append is `MERGE (a:K {k}) ... SET a.l = a.l + [v]`.
- A read is `OPTIONAL MATCH (a:K {k}) WITH *, a.l AS r`.
- The micro-ops are chained with `WITH *`, so each one sees the ones before it.

How each transaction is sent:

- Read-only transactions go through `GRAPH.RO_QUERY`, the snapshot-read path.
- Writes go through `GRAPH.QUERY`. A fraction of them (`--multi-fraction`) are wrapped in `MULTI`/`EXEC`, so they run inline and overtake the queued writers, which then find their version stale and run again.

Faults (`--faults index,pause,kill`):

| fault | what it does |
|---|---|
| `index` | Creates and drops a Range index on `K.k` and a Fulltext index on `K.s`, every `--index-interval` s. The Range index builds in the background beside the writers, slowed with `GRAPH.DEBUG INDEX_BUILD` to many batches; reads use it once it is built. The Fulltext index switches writes between running beside the readers and taking the write lock. A second Fulltext field on `K.t` is created and dropped the same way: with the one on `K.s` there it is added to that index and dropped from it, without it, it is an index of its own. Each statement is a version of its own, which owes its index's population, and frees the spec of one it replaced, when it is published. |
| `pause` | `SIGSTOP` / `SIGCONT` the server (`docker pause` / `unpause` with `--image`). |
| `kill` | `kill -9` the server, then restart it from its AOF (`appendfsync always`). With `--image` this is `docker kill` / `start`, and the AOF lives in a volume. Every acknowledged append must survive. |

Extra checks run after the workload:

- **No duplicate keys:** no transaction may see a key held by more than one node, and no duplicates may remain at the end. The final check retries until it runs, so a server that never comes back fails the run instead of skipping the check.
- **Index faults reached:** with `index`, each of the six index operations must succeed at least once, and none may fail with a server error other than finding the index already in the state it asked for, or a restarted server still loading its AOF (`LOADING`).
- **Server counters:** the server's `GRAPH.DEBUG MVCC_STATS` counters are stored in `results.edn`, as evidence of which code paths the run reached. A `kill` resets them, so they cover only the time since the last restart.
- **Index DDL published:** with `index` and no `kill`, the server's `index_ddl_publish` counter must be above zero at the end: the server published versions that ran index DDL. Not checked against a server that has no such counter (an image from before it), or with `kill`, whose reset leaves a count that need not include any.

## Run

You need Leiningen, Java 17 or later, Graphviz and gnuplot. Elle uses Graphviz's `dot` to draw each anomaly it finds, and the perf checker uses gnuplot to plot latency and rate. Without `dot`, Elle errors; without gnuplot, the perf checker errors. Either way the run reports `:unknown`.

```bash
# A published image, as CI runs it:
lein run test --image ghcr.io/falkordb/falkordb-server:edge-rs-valkey \
  --time-limit 300 --concurrency 20 --rate 2000 --multi-fraction 0.5 --faults index

# A local build: give it a private copy of the module, since rebuilding under a running server kills it.
mkdir -p bin && cp ../../target/release/libfalkordb.dylib bin/   # Linux: cp ../../target/release/libfalkordb.so bin/
lein run test --time-limit 120 --concurrency 10 --faults index,pause,kill

# Browse store/: timeline.html and Elle's anomaly plots.
lein run serve
```

`lein run test` exits non-zero when the result is invalid or unknown.

Options: `--image`, `--port` (6411), `--server` (`/usr/local/bin/valkey-server`), `--module`, `--key-count`, `--max-txn-length`, `--max-writes-per-key`, `--nemesis-interval`, `--index-interval`, `--build-batch`, `--build-delay-ms`.

## CI

`.github/workflows/jepsen.yml` runs every night on main's newest image (`edge-rs-valkey`), in two legs: `index` and `index,pause,kill`, each with a 300 s workload. A pull request that changes this directory or the workflow also runs it on its own rc image, with a 60 s workload. Each leg uploads its `store/` directory and the server's log.

## What it catches

Hand-injected bugs, the same ones `tests/flow/mvcc_history.py` was checked against, each run for 120 s with `--faults index`:

| Bug | This test | `tests/flow/mvcc_history.py` |
|---|---|---|
| A stale writer version is published (a lost update) | caught (Elle: lost update, G0) | caught |
| A build batch drops what it read | caught (Elle: G0 and G2; MERGE made duplicate nodes) | caught |
| A build batch skips catching up on writes | missed | caught |
| Writers' index removals are dropped | missed | caught |
| A concurrent publish skips the build's batches, so the build never finishes | missed | caught |

The history checker is the stronger test of MVCC on one server. This test's keys are never updated or deleted, and it has no final pass over the index and no check that a build finishes.

What this test adds:

- It orders transactions only by what clients observed and by real time, not by versions the server reports.
- Its kill fault checks that acknowledged writes survive a crash.
