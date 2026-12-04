# Spike S1: the copy-on-write head's write cost (throwaway, never merged)

Question: is the segments-plus-head design's copy-on-write head cheap enough per commit? It decides
`SEAL_TOKENS`, the persistent map types (Q2), and whether the per-term fallback is needed.

Code: `graph/src/index/falkordb/ftspike/`. `FT_SPIKE=imbl|rpds|cow|cowbatch|hybrid` routes
`CREATE FULLTEXT INDEX` on a node label and single-term `db.idx.fulltext.queryNodes` to it;
`FT_SPIKE_SEAL` sets the seal threshold. Writes go through `writer_record`, staged by the
`graph_writes` hooks for new nodes, SET and DELETE.

- Microbench: `spike/run_micro.sh` → `results/micro*.txt` (`ftspike_bench`, ignored test).
- End to end: `spike/run_e2e.sh` → `results/e2e_*.{log,json}` (`spike/ftspike_e2e.py`).

Findings are in the shared notes (`spike-s1-head.md`) and the spike's final report.

## Spike P1: maintenance (seal, merge, maintenance commit, rebase)

Code: `ftspike/maintenance.rs`, tests and measurement in `ftspike/maintenance_tests.rs`.
Findings: `spike-p1-maintenance.md` at the repo root.
