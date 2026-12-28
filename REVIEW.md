# REVIEW.md

These rules add to your usual review; they do not replace it. Report what you
normally would. This file adds FalkorDB checks and says how to rate findings.
Build, lint, test and code-style rules stay in `CLAUDE.md`.

## Important: blocking findings

**Important** means blocking. A security hole, a broken build or CI and a leaked
secret are Important, as you already treat them, and so are these five. Name the
problem and give the input or event that triggers it: a query, a command, a
sequence of them, or a workflow event.

1. **Wrong result.** A query returns a wrong answer: a missing or extra row, a
   wrong value or count, or null where a value belongs. Row order is part of
   the answer only when the query has `ORDER BY`.
2. **Stored data lost or changed.** Data does not come back the same after it
   is stored: saving and loading an RDB file (`src/serializers`), or a replica
   that applies the changes the server sends it (the effects,
   `graph/src/effects`), ends with a different graph.
3. **Crash or hang.** A query or command a client can send makes the server
   panic, crash or stop responding. This counts even for unusual input: one
   client's query takes down every graph on the server.
4. **Wrong refusal.** The server accepts a request it must refuse (a write
   through `GRAPH.RO_QUERY`, a command with invalid arguments), or refuses a
   valid one.
5. **Other bug on a common query.** Anything else that goes wrong for a query of
   a kind users already run, as in the tests and docs, such as memory that is
   never freed.

## Always check

- **Is it needed?** A new wrapper, parameter or `pub` item used once is a
  finding (never Important). Ask what breaks without it.
- **Does a helper already exist?** If you can see one, name it and its file.
  Do not guess a name. GraphBLAS often has an operation for it already.
- **A fix needs a regression test that would fail without the fix.** The test
  goes in the existing test file for that area, not a new one.
- **The same bug elsewhere.** If the PR fixes a bug pattern and you can search
  the repo, look for other places with the same pattern.
- **A special case added to a long function** (for example in
  `graph/src/planner/optimizer/select_scan_node.rs`) should be a general
  rule, or come with a refactor issue.
- **A pair read from the wrong end**: a tuple such as `(old, new)` whose two
  items have the same type, where the code uses the wrong one.
- **A collection that grows with the graph.** For a new `Vec`, hash set or
  `collect()` of ids or rows, ask for its bytes and its work per id at full size,
  and why an iterator, a count or a `RoaringTreemap` does not fit. State
  cloned for each path when the answer doesn't need it is a finding, and so is a bitmap copied out id by id,
  unless order, duplicates or a small fixed limit require it.
- **Performance work** needs benchmark numbers against C, not a claim, and its
  cost on a normal graph as well as on the shape it speeds up.
- **A difference from the C engine.** If the diff or the PR description shows a
  query answers, or fails with an error, differently from C, report it and ask
  whether the difference is intended. A difference the PR description already
  explains as intended is not a finding. It is Important only when the answer
  is also wrong (case 1). If C's behaviour is a known open bug, don't ask for a
  fix that copies C.

## Not blocking

Report these if you see them, but rate them not blocking:

- Rare-path hardening that cannot lose data, unless a client can trigger a
  crash or hang (case 3).
- "Could also handle X", or a rename with no confusion behind it.
- A finding in code the PR did not change, unless the PR's change makes it
  reachable. Mark it "not in this PR", so it becomes an issue and does not
  hold the merge.

## Context

- CI re-proves the Lean proofs and posts the patch (for a PR from a fork, or
  when the re-prove fails, a maintainer updates them by hand), so do not ask the
  author to edit them.
- rustfmt and clippy run in CI.
- Do not ask for edits to generated files: the GraphBLAS FFI bindings,
  `Cargo.lock`, `deps/native-deps.lock`, `build/graphblas/PreJIT/`. A hand edit
  to one of them, as opposed to a regeneration by its tool, is a finding:
  `CLAUDE.md` forbids it for the PreJIT kernels.

## Writing a finding

State the failure as input, then wrong result. List Important findings first;
mark every other finding not blocking. For a reuse finding, give the existing
definition's file.

## Re-reviews

Do not repeat a finding the author has answered. If the answer is wrong, say so
once, in one line, and do not raise it again on later pushes. A new finding on
lines that have not changed since your last review is not blocking, unless it is
Important and the PR's change causes it.

## End every review with a recommendation

Finish with one line, `Recommendation: <outcome>. Rule: <the rule that decided
it>`, saying whether a person needs to review this PR. Use these outcomes:

- **No human review needed.** A maintainer can approve from this summary.
- **One human review.**
- **Review by someone who knows the area.**

"No human review needed" also needs zero open Important findings. The highest rule that
applies wins. If unsure, choose one human review.

**Raises it** to "Review by someone who knows the area". For source paths, a
change counts only when it touches non-test code. CI, build and agent
instruction files count whenever they change:

- Stored or wire formats: RDB (`src/serializers`), effects
  (`graph/src/effects`, `src/commands/effect.rs`), AOF, replication.
- Concurrency: MVCC and locks (`graph/src/graph/mvcc_graph.rs`,
  `graph/src/locks.rs`), commit paths, any `unsafe` or GraphBLAS FFI
  (`graph/src/graph/graphblas`).
- Planner and optimizer rules (`graph/src/planner`): wrong results are silent
  there.
- Public surface: commands (`src/commands`), configuration
  (`src/config.rs`), error text, a new `pub` item.
- Dependencies, CI and build files (`Cargo.toml`, `deps/`, `build/`,
  `.github/`), except a Dependabot version-bump PR (see below).
- Agent instruction files: `REVIEW.md`, `CLAUDE.md`, `AGENTS.md`, `.claude/`,
  `.github/copilot-instructions.md`, `.github/instructions/`. A review reads
  the PR's own copy of them, and `.claude/` can hold hooks and permissions that
  run on developers' machines.
- Any open Important finding.

**Lowers it** to "No human review needed":

- Only tests, docs or proofs.
- A small fix, outside the areas above, with a regression test that targets the
  bug.
- A revert.
- A PR opened by Dependabot (author `dependabot[bot]`, title starting
  `chore(deps):`) in which every changed line is a version, tag, digest or
  lockfile entry: `Cargo.toml`, `Cargo.lock`, `uv.lock`, `requirements*.txt`,
  a `FROM` line, a `uses:` line. Any other change, or an author or title you
  cannot see, keeps it at "One human review".

## How this file changes

Don't change this file because of one correction. Record the correction where it
happened: for a Copilot or CodeRabbit finding, in the reply that declines it,
with the reason; for a local review, in the "Local review" note of the PR
description (what it found, what was fixed, what was declined and why).

Once per sprint, one calibration pass reads those records for the PRs merged
since the last pass and proposes one PR to this file. A reason that recurs
across PRs sharpens an existing line or adds one; a line nothing used for
several sprints is removed. The file stays about this size, so a new line
merges with or replaces another. A person approves the PR.
