---
name: test
description: Run FalkorDB's test suites - Rust unit tests, Python e2e/function/MVCC/concurrency tests, openCypher TCK compliance tests, and flow tests. Use when asked to run, narrow down, or debug a failing test, or to decide which suite covers a change.
allowed-tools: Bash
---

# Test

All Python suites require the virtualenv. Locally it's `./venv` (create once
with `python3 -m venv venv && venv/bin/pip install -r tests/requirements.txt`); inside
the devcontainer/CI it lives at `/data/venv`. The activation lines below fall
back between the two so they work in either environment. The module must be
built first (`cargo build`, see the `build` skill) for anything that loads
`libfalkordb.{so,dylib}`.

## Rust unit tests (default choice for Rust-only changes)

```bash
cargo test -p graph
```

## Python e2e / function / MVCC / concurrency tests

```bash
source venv/bin/activate 2>/dev/null || source /data/venv/bin/activate
pytest tests/test_e2e.py tests/test_functions.py -vv       # e2e + function tests
pytest tests/test_mvcc.py tests/test_concurrency.py -vv     # MVCC + concurrency tests
```
Run a single file/suite by narrowing the `pytest` args, e.g.
`pytest tests/test_mvcc.py -vv`.

## TCK tests (openCypher language-compliance suite)

```bash
source venv/bin/activate 2>/dev/null || source /data/venv/bin/activate
pytest tests/tck/test_tck.py -s                                    # all scenarios
TCK_INCLUDE=<path> pytest tests/tck/test_tck.py -s                 # only scenarios under <path>
```
- Common `TCK_INCLUDE` paths: `tests/tck/features/expressions/list`,
  `tests/tck/features/expressions/map`, `tests/tck/features/clauses/match`,
  `tests/tck/features/clauses/return`.

## Flow tests (query flows against a running module instance)

```bash
cargo build        # debug build required first (flow.sh defaults to target/debug)
./flow.sh
```
`flow.sh` is a thin pytest wrapper. With no `TEST` it runs every flow test file,
`tests/flow/test_*.py`, as `python3 tests/flow/test_matrix_split.py --list` prints
them; CI's matrix uses the same list. It supports env vars for narrowing/debugging a run:
- `TEST="tests/flow/test_function_calls" ./flow.sh` — one file
- `TEST="tests/flow/test_function_calls:testFunctionCallsFlow.test89_JOIN" ./flow.sh` — one test
- `FAIL_FAST=1` — stop on first failure (`pytest -x`), run serially
- `PARALLELISM=N` — xdist worker count (default: one per core; `1` disables xdist)
- `RELEASE=1` — run against `target/release` instead of `target/debug`
- `FALKORDB_SERVER=redis` — spawn `redis-server` (from `PATH`) instead of
  the default `valkey-server`; also honored by `tests/common.py`
  (e2e/function tests), which runs `/usr/local/bin/<server>-server`. The
  toolchain image ships both. CI runs Valkey, and Redis per `redis_leg`
  in `.github/workflows/_ci-pipeline.yml`.
  Local runs only: with `FALKORDB_TEST_IMAGE` set (flow.sh) or `EXISTING_ENV=1`
  (`tests/common.py`), the tests use the server that image or instance runs,
  and `FALKORDB_SERVER` is ignored.
- Logs land in `tests/flow/logs`.

Anything `flow.sh` can do, plain pytest can too — `pytest tests/flow/test_x.py::testCls::test_fn`
works, and so does a whole directory run (`pytest tests/flow`). A redis-server is
spawned per test class by `tests/infra`.

## Notes

- CI (`rust-pr.yml`) runs all of the above per PR/push, plus fuzzing and
  coverage — see the `fuzz`, `profile`, and `coverage` skills for those.
- Call a failure flaky only when an open issue names that test and that symptom.
- "Behaviour is unchanged" is a claim about results. Show it by running the
  queries on both builds, and against the C engine (`:edge-c`) where parity is
  claimed; a diff or an identical `GRAPH.EXPLAIN` does not show it. Build the two
  sides in separate target directories and check with `cmp` that the modules differ.
