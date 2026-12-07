# Expression evaluation — status and remaining work

Rewritten 2026-12-07; updated the same day after re-measuring. This replaces the 2026-07 design-options doc (closure
backend, bytecode VM, bind-time slots). Measurement killed those options and
the plan that survived has mostly shipped. Git history has the old text.

## 1. What was decided, and why the old plan is gone

| old step | outcome |
|---|---|
| 1. `CASE` as a real `ExprIR` variant | **Done.** `ExprIR::Case { has_subject }`. |
| 2. Bind-time slots | **Dropped.** `Variable.id` was already the dense slot index; there was no indirection to remove (`runtime/row.rs`). |
| 3. Closure backend, 3b. inline caching, 4. delete the tree-walker | **Dropped.** The framework overhead it would remove measured ~292 instr/row, and a small fixed-arity dispatch change already took it. Porting ~40 variants was a bad trade. |
| 5. Column backend for the regular subset (option D) | **Done**, see §2. This is where the real cost was: `sum(i)` took the columnar aggregate path and `sum(i * 3)` fell off it (~1,320 instr/row for one multiply). |
| 6. Typed columns | **Partly done**: `Ints`, `Floats`, `Bools` lanes with null bitmaps exist; no `Strings` lane. See §3. |

The binder still has no scalar type inference: variables are `Type::Any`
except entity kinds. Nothing planned depends on it. Typed lanes are chosen at
run time from the column's actual contents.

## 2. What exists now

- **`runtime/vector_expr.rs`** (`VectorEval`, `ExprColumn`). Walks a whole
  expression tree column-at-a-time. It is *total*: a node with no columnar arm
  is evaluated per row into `ExprColumn::Values` and the walk continues
  columnar above it, so there is no "not vectorizable" fallback to choose.
  Columnar arms today: constants and parameters (`Scalar`), variables,
  node-property bulk fetch, `AND`/`OR`/`NOT` (three-valued, with row narrowing
  to keep short-circuit semantics), `+ - * / %` (typed `Int`/`Float` lanes,
  generic `Value` lane otherwise), the six comparisons, `CASE` (narrowing per
  branch), row-independent list/map literals folded to one value, scalar
  functions over column arguments, and `hasLabels`.
- **Consumers.** `FilterOp` (predicate to selection vector), `ProjectOp`
  (columnar projections, kept columnar when it carries variables forward),
  `AggregateOp` (`AggInputKind::Computed`, so `sum(n.age * 3)` and
  `DISTINCT n.id % 100` stay vectorized), top-k sort keys, and list loops.
- **List loops.** `list_loop` chunks the list by `LIST_LOOP_CHUNK` (1024),
  binds the loop variable as a batch column with outer variables broadcast, and
  runs the body through `VectorEval`. Used by list comprehension and
  quantifiers. A chunk that errors is re-run per element so the first error in
  element order is the one reported. `size([x IN l WHERE p])` counts instead of
  building the list.
- **Scalar path.** Boolean connectives dispatch without the stack machine
  (#2638); fixed-arity dispatch skips the `eval_compound` scratch setup.

## 3. Status of the remaining work

Measured 2026-12-07 on main `2ad2e04750` (macOS, Homebrew clang, so OpenMP) with
the local OpenMP C build (`bin/macos-arm64v8-release/falkordb.so`, Redis 8.6 for
the C side, Valkey for Rust). Instructions per query from `bench measure`; the
`RETURN 1` floor is Rust ~202k vs C ~166k and is left in.

### 3.1 Re-baseline — done

| row | Rust | C | Rust/C |
|---|---|---|---|
| arithmetic | 659k | 2,240k | 0.29 |
| list comprehension | 1,674k | 7,663k | 0.22 |
| CASE | 8.90M | 30.4M | 0.29 |
| CASE value form | 9.01M | 19.9M | 0.45 |
| CASE batch | 6.76M | 17.4M | 0.39 |
| expr case filter | 7.36M | 18.3M | 0.40 |
| boolean ops | 436k | 637k | 0.69 |
| chained arithmetic | 602k | 651k | 0.92 |
| CASE forms / projection | 387k / 370k | 526k / 488k | 0.74 / 0.76 |
| **reduce** | 4.87M | 4.32M | **1.13** |
| **scalar arithmetic** | 1.56M | 1.41M | **1.10** |

The columnar work did what it was for: every batch-shaped row is 0.22-0.92x of
C. Only two rows were behind, and both are per-row shapes.

### 3.2 Operators with no columnar arm, and 3.3 a strings lane — not needed

Every row in the expression set that reaches `VectorEval` is already ahead of C,
so no benchmark motivates a new arm. The gaps stay listed so a later regression
can start from them, but they are not to be built speculatively: `Pow`,
`Negate`, `Xor`, `IN`, `GetElement(s)`, string operators, properties on
relationships or maps, and a `Strings` lane. Revisit when a benchmark or LDBC
row on one of them is behind C.

### 3.4 Per-row scalar path — `reduce` improved, rest open

- **`reduce`: done, 4,865,727 to 4,496,174 instr (-7.6%)**, now 1.04x C (net of
  the floor ~1.03x). `eval_reduce` is out of line, so `eval_compound`'s frame no
  longer carries it; a list literal or `range(..)` source is streamed (as a
  comprehension does) instead of built; the body node is looked up once. A step
  reads the accumulator the last one wrote, so it cannot be chunked.
- **Still ~440 instr per element** in the loop (`Row::insert` x2, `eval_node`
  on `acc + x`, `resolve_var` clones). No single cause was found; a profile of
  `reduce` is the next step if the last 4% matters.
- **`scalar arithmetic` (1.10x): the gap is list concatenation.** Per row, net
  of the floor, `[1, i] + [3]` costs 418k vs C 293k and `[i] + 2` 327k vs 253k;
  every numeric and string term is at or ahead of C. A list literal goes through
  `eval_compound`'s stack machine.
- **Tried and rejected:** a direct `ExprIR::List` arm in `eval_node`, to skip
  that stack machine. It made the row worse (1.557M to 1.684M, +8%): another
  arm grows `eval_node`'s frame for every caller, the same effect the
  `eval_quantifier` comment describes. A list-literal fast path would have to
  live out of line behind a cheaper check, and the row has only this one term
  behind C, so it was left.

### 3.5 Correctness guard — done

`tests/flow/test_vector_expr_differential.py` evaluates 300 seeded random
expressions two ways and compares values, nulls, three-valued logic, CASE, and
whether the query errors: columnar (`MATCH (p:N) RETURN <expr over p.x>`, over
int-only, float-only, nullable-int and mixed columns so the typed lanes are
entered) against per row (`RETURN reduce(r = null, _ IN [0] | <expr>)` with the
values as parameters). The reference must be a reduce body: a bare `RETURN $a -
$b` is also projected through `VectorEval`, with `Scalar` operands that take
the same typed lane, so it would share any bug. Queries carry no `ORDER BY`
because a Sort above the projection stops it being evaluated columnarly.
Checked by planting a bug (Int `-` lane using `wrapping_add`) in a standalone
run against a server with the mutant loaded: 7 mismatches, 0 on the clean
build. Caveat: the same mutant was **not** caught when run through `flow.sh`,
whose server returned correct results with the mutant dylib in place; the cause
was not found, so treat `flow.sh` as a smoke run and the standalone check as the
evidence.

### 3.6 Housekeeping — dropped

`ExprEval::eval_batch` and `try_eval_batch_property` are still called by sort
(`ops/sort.rs`) and the value hash join (`ops/value_hash_join.rs`), so they stay.

## 4. Not planned

Closure backend, bytecode VM, bind-time slot resolution, expression type
inference in the binder, inline caching, and deleting the tree-walker (it
serves the per-row shapes in 3.4). Revisit only on a measured regression
against C that columnar work cannot close.
