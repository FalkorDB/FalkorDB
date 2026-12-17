# Proof conventions

## Project layout

```
proofs/<area>/
  lakefile.toml        # name, defaultTargets, [[lean_lib]] (copy an existing one)
  lean-toolchain       # leanprover/lean4:v4.37.0
  .gitignore           # .lake/
  <Root>.lean          # imports the modules; header doc-comment = the report
  <Root>/*.lean        # modules, < ~400 lines each, build after each
  repro.py             # optional: live repros needing RediSearch / a server
```

No Mathlib: use core Lean 4 plus `omega`, `simp`, `decide`, `induction`, and the
`List`/`Array` lemmas in core. When you need another project's definitions, import
them instead of copying: add a Lake path dependency to `lakefile.toml`

```toml
[[require]]
name = "falkor-value-order"      # the dependency's own `name`
path = "../value_order"
```

then `lake update` (commit the generated `lake-manifest.json`) and `import
FalkorValueOrder.Model`. Shared foundations live in `proofs/core` (`FalkorCore`: the
engine Value `V F`, the float model `F`, `i64` helpers, `cmpI`/comparator laws); reuse
them with `open FalkorCore` (and `open FalkorCore.Laws` for the comparator laws `Lw`, `lexA`, `thn`) rather than defining another copy (pilot: value_order,
value_math, expr_semantics, functions_str_list use it). `export Ns (a b c)` inside your namespace keeps local short
names. All projects pin the same toolchain; `lean_ci.sh` builds dependencies first
(inside their own `.lake`) and scans only each project's own files.

## Faithful models

- Follow the Rust line by line: same branch structure, same names. Cite the modelled fn by file and name in a docstring (`graph.rs` `Graph::delete_nodes`), never by line number: line cites go stale on every merge.
- Model machine integers faithfully where overflow matters: `BitVec 64` or `Int` with Rust's semantics (debug panic vs release wrap, `checked_*`, `wrapping_*`, `as` casts).
- f64 stays abstract: use a float structure or class with only the laws you need. Never add an `axiom` for it.
- Where hashing or equality is involved, the float model must represent `-0.0` and NaN sign/payload (and vector/point components, not just a type tag): `to_bits` tells them apart while `==`/`partial_cmp` do not (see value_order `F`).
- A premise about another Rust fn's behaviour must be discharged (copy that fn's model and prove the premise) or the row is CONDITIONAL with the hypothesis named in the reason.
- FFI (GraphBLAS, LAGraph, RediSearch, the Redis module API, QuickJS, libc): state the C API spec you rely on as a hypothesis structure (preferred), or as an `axiom` with a `-- AXIOM-OK: <C doc>` comment. Those fns are AXIOMATISED.

## Coverage rows

One comment line per Rust fn, above the definition or theorem that covers it:

```lean
-- RUST graph/src/runtime/ops/merge.rs `MergeOp::new` [PROVEN] mergeNew_spec
def MergeSt.new ...
```

After the bucket comes free text: the Lean names, or the reason. A fn with no Lean of
its own (NOT COVERED, or proved in another file) has its row at the end of the root file.

- Name the fn with its scope: `f`, `Type::f`, `<Type as Trait>::f`, `module::f`, `outer::inner`.
  Leave out type arguments unless the file has several (`Matrix<u64>::new`, `Matrix<bool>::new`).
  `bash proofs/coverage.sh --fns <file>` prints the exact name of every fn in a file.
- There is no line number, so a row changes only when its fn is renamed or its proof changes.
- Functions declared in an `extern` block (the GraphBLAS, LAGraph and RediSearch bindings) need
  no row: `coverage.sh` counts them as AXIOMATISED.

| bucket | meaning |
| --- | --- |
| PROVEN | a theorem (no sorry) about a faithful model of that fn; for glue or accessors, a small theorem stating exactly what it returns is enough |
| CONDITIONAL | a theorem about a faithful model, but resting on an undischarged hypothesis about *other Rust code* (a contract proven elsewhere, an invariant maintained elsewhere, or one known false); the reason names it. Covered, not proven |
| AXIOMATISED | true FFI only |
| MODELLED | modelled, but checked only by `#eval`/`decide`, or no theorem about it |
| NOT COVERED | with a reason; test-only code uses a reason starting `TEST-ONLY:` |

`coverage.sh` keeps each fn's best bucket across projects (PROVEN > CONDITIONAL >
AXIOMATISED > MODELLED > NOT COVERED), reports CONDITIONAL as its own column (it counts in
cov% but not in prov% or the non-FFI PROVEN numerator), and excludes test code (`#[cfg(test)]`, `*_bench.rs`,
`tests.rs`, `test_aux.rs`) from the denominator. The target is 100% of non-FFI,
non-test fns PROVEN, with 0 unlisted.

## Bugs

- Confirmed means a repro against the real Rust shows it. Compare with C where the semantics are C's (C module: the `falkordb/falkordb-server:edge-c` image, or a local `master` build under `bin/`).
- In FINDINGS.md, give each bug an id, `file:line`, the repro, the Rust vs C output, the Lean theorem name, and a suggested fix.
- When main fixes a bug: replace the counterexample with the correctness theorem and delete the counterexample and the old-code model (no `pre<PR>_…` history theorems). Delete the bug from FINDINGS.md and the project README; git history keeps them.

## Live repros

Query repros: start a server by hand on a free port (a concrete number, e.g. 7431).

```bash
MOD=/tmp/fdb_$(date +%s).dylib                    # fresh path each rebuild (macOS kills redis if a loaded dylib is overwritten)
cp "$PWD/target/release/libfalkordb.dylib" "$MOD"
redis-server --port 7431 --loadmodule "$MOD" --daemonize yes --save ''
# wait for PING (RediSearch init takes a few seconds), run queries, then: redis-cli -p 7431 shutdown nosave
```

Flow tests: use pytest alone (the harness spawns its own server; do not also start one by hand on the port).

```bash
TARGET="$MOD" python -m pytest tests/flow/test_x.py
```

`Env()` picks a free port for every server it spawns (a separate band per
xdist worker), so runs do not collide with each other or with a server already
on 6379. Only the root suites (`tests/test_*.py`) bind 6379, or `FALKORDB_PORT`.
