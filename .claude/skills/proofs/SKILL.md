---
name: proofs
description: Work with FalkorDB's Lean 4 proofs of the Rust engine in proofs/ — build and check them, keep them in sync with main, prove new or changed functions, confirm bugs the models find, and review a PR against the proofs. Use when asked to update/run/extend the proofs, check Lean coverage, re-target proofs after main moves, verify a function or PR formally, or when a change touches code listed in proofs/*/COVERAGE.tsv.
allowed-tools: Bash, Read, Edit, Write
---

# Proofs (Lean 4)

`proofs/` holds one standalone Lake project per engine area (`value_order`,
`binder`, `pending_commit`, `index_layer`, …). Each models the Rust code it
covers line by line and proves properties about that model. Lean 4 only, no
Mathlib. The toolchain comes from each project's `lean-toolchain`
(all pin `leanprover/lean4:v4.36.0`).

- `proofs/<area>/<Root>.lean` — imports the modules; its header is a few lines (what the project models, a pointer to the README). The project's `README.md` is the report: what is modelled, the headline theorems, open bugs, gaps.
- `proofs/<area>/COVERAGE.tsv` — one row per Rust fn: bucket PROVEN / CONDITIONAL / AXIOMATISED / MODELLED / NOT COVERED.
- `proofs/FINDINGS.md` — the bug ledger. Each bug is confirmed by a repro unless its entry is marked Lean-only, Unconfirmed or a model note; a fixed bug is deleted from the ledger (the file's git history keeps it).
- `proofs/<area>/CLAIMS.md` — what the module must keep true, one `### <ID>` entry per claim (format: `proofs/CLAIMS-TEMPLATE.md`). The Lean definition that states a claim, and every theorem that proves it, end the line holding their `def`/`abbrev`/`theorem`/`lemma` keyword with `-- CLAIM: <ID>` (several: `-- CLAIM: BT-1, BT-3`). `proofs/claims.py` reads both; see "Claims" below.
- `proofs/lean_ci.sh`, `proofs/coverage.sh` — the two gates. `.github/workflows/lean-proofs.yml` (check name `Lean proofs`) reports on every pull request, so it can be a required check: the job itself skips, with a summary line, a PR that touches none of `proofs/**`, `graph/src/**`, `src/**` or the workflow file, and otherwise (and on pushes to `main`) runs both (a separate check, not in `ci-gate`).

## Quick start

```bash
# install elan once: https://github.com/leanprover/elan/releases (CI's pinned, checksum-verified install is in .github/workflows/lean-proofs.yml)
bash proofs/lean_ci.sh                     # build all projects; fails on sorry/admit/native_decide/unjustified axiom
bash proofs/lean_ci.sh binder value_order  # just some projects
bash proofs/coverage.sh                    # per-file + total coverage; --unmatched lists stale rows
bash proofs/lean_ci.sh --no-build --base origin/main cow_btree   # the claims check as a PR runs it, no build
```

Proofs cite `origin/main`. If your checkout is on another branch, read the Rust from
a clean worktree: `git worktree add --detach ../fdb-main origin/main` then
`COVERAGE_RUST_ROOT=../fdb-main bash proofs/coverage.sh`.

## Workflows

**Re-target after main moves** (keep the proofs true for the current code):
1. `git diff <old-sha> origin/main --stat -- graph/src src`. The old sha is in FINDINGS.md "Current state".
2. Find the projects to update: `grep -l "<file>" proofs/*/COVERAGE.tsv` for each changed file.
3. For each changed fn: update the Lean model to the new code, re-prove, and fix the line in its COVERAGE.tsv row (the only place that carries Rust line numbers; Lean comments cite the file and fn name). Add rows for new fns and delete rows for removed ones. A fn has exactly one row, in the project that proves it.
4. If the commit fixed a bug, turn its counterexample theorem into a correctness theorem and delete the counterexample and any model of the old code (`pre<PR>_…`, `old…`): the fix PR's Rust test guards against a regression, and git history keeps the old proof. Remove the bug from the README and FINDINGS.md.
5. Run `lean_ci.sh` (all green) and `COVERAGE_RUST_ROOT=../fdb-main bash proofs/coverage.sh` (the worktree override above, when this checkout is not main; 0 unlisted; PROVEN + CONDITIONAL = 100% non-FFI, and no new CONDITIONAL), then update FINDINGS.md "Current state".

**Prove a new or changed function**: model it in the owning project, or start a new
project by copying the shape of an existing one. Then add the COVERAGE row and prove.
Conventions are in [REFERENCE.md](REFERENCE.md).

**When a theorem is false** (the model has a bug): get a concrete counterexample
(`#eval` or `decide`), then reproduce it against the real Rust before calling it a bug:
a Rust test, or a live query compared with the C module. Record it in FINDINGS.md with
`file:line`, the repro, and the Rust vs C output. Keep the counterexample as a theorem while the bug is open; delete it when the fix merges.

**Review a PR with the proofs**: in a new `proofs/pr<N>_review/` project, import the
definitions you need from the owning projects (Lake path dependency, see REFERENCE.md);
copy only what the PR changes. Model the PR's merged code for the
changed functions, and prove or refute each claim the PR makes. Confirm any refutation
live. Also check that the existing theorems still hold for the new code. A PR that
changes `Eq`/`Hash`/`Ord`/`sort_cmp`/`compare_value` (or anything a `HashMap` key or a
sort uses) **must** get a `pr<N>_review` project proving Eq ⇒ equal Hash and the order
laws on the PR's code (value_order `Main.lean` holds what pr2917_review proved). Until
it merges, its COVERAGE rows stay commented out. **Once the PR merges, delete the review
project**: fold each theorem into the owning project (drop it if an equivalent already
exists there, otherwise move it, re-stated on the owner's definitions), merge its COVERAGE
rows into the owner's rows, and update names cited in FINDINGS.md (see the retired
pr2845_review → binder/columnar/optimizer_rewrites `CallBoundary.lean`).

**State the claims for a new module** (its design PR, before any Rust):
1. Copy the skeleton in `proofs/CLAIMS-TEMPLATE.md` to `proofs/<module>/CLAIMS.md`. Pick an ID prefix no other module uses (`grep -h '^### ' proofs/*/CLAIMS.md`).
2. Write about ten claims a caller would recognise, each with its `Needs:` level and `Checked by: not yet`. Facts only a proof needs are lemmas, not claims.
3. State each claim whose `Needs:` is a "proved on ..." level in `proofs/<project>/<Lib>/Claims.lean` (the header's `Lean:` line; import it from `<Lib>.lean`, or `lake build` never checks it), as a definition with no proof: a `Prop` over an interface, checked against a simple reference such as a sorted list, since there is no code to model yet. Give it a docstring that repeats the sentence (`/-- BT-1: ... -/`) and end its `def` line with `-- CLAIM: BT-1`. Lean type-checks it; no `sorry`.
4. Writing the Lean raises what the English skipped (strict order, duplicates, NaN and signed zeros, bounds, the empty string): answer it in the sentence and the docstring.
5. `bash proofs/lean_ci.sh <module>` builds it, and its claims line lists every claim as not proved. A new project copies the shape of an existing one (see "Prove a new or changed function").

**Map a project's existing theorems to claims** (a module proved before it had a CLAIMS.md):
1. From the project's README and the theorems its `COVERAGE.tsv` rows name, draft the claims a caller would recognise, in `proofs/<project>/CLAIMS.md` (template as above). `Checked by:` names the theorems: `proved on a code model (insert_spec, insertRet_spec)`. A claim no theorem fully proves is split into what is proved and what is not, or stays `not yet`.
2. Tag each theorem that proves a claim: `-- CLAIM: <ID>` at the end of its `theorem` line. This changes no statement. A claim that should read apart from the model gets a definition as in the workflow above, and a new theorem `bt1 : BT1 <model>` proved from the existing ones; never restate an existing theorem for it.
3. The claims are approved by people, module by module: open the CLAIMS.md and the tags as a PR of their own, never inside another change.
4. `bash proofs/lean_ci.sh <project>` (the claims line: "N of M claims proved" and what is not) and `bash proofs/coverage.sh` (the same count).

**Claims** (`proofs/claims.py`, run by `lean_ci.sh`): a claim's tagged Lean text and its CLAIMS.md entry change together. A tagged theorem's text is its statement (signature up to `:=`, as the proof-apply gate reads it); a tagged definition's is all of it, the docstring above included, up to the next declaration. With `--base` (CI passes the PR's base), it fails when a claim's tagged text changes (a declaration tagged, untagged, added, removed or edited) and its entry does not, or its entry changes and none of its tagged text does; edits to only `Needs:` or `Checked by:` are exempt, and so is a claim nothing is tagged with. Reflowing a paragraph is not a change. With or without `--base`, it fails on a `###` heading under `## Claims` that is not an ID, an ID twice, a tag off a declaration line, or a tag naming no entry or a withdrawn one. The report of claims not proved (a claim is proved when a theorem carries its tag) never fails. The proof-apply gate runs the same check against the PR head and holds a re-prove patch it fails on, since a patch cannot edit CLAIMS.md.

**Hypotheses about Rust code**: a theorem that takes a premise about another Rust
fn's behaviour (a contract structure, `(hc : ∀ …)`, an invariant some other code
maintains) proves nothing about main until that premise is discharged: instantiate it
with the model of the real fn (copy it and prove the premise), or bucket the row
CONDITIONAL and name the hypothesis. Only C APIs (FFI) may stay assumed.

## Hazards

- Never hand-edit Lean to match a guess about the Rust; read the cited lines in `origin/main`.
- Back up `proofs/` before mass edits (`tar --exclude=.lake -czf …`). A bad `perl -pi` once wiped citations.
- Live repros: give each run its own redis port. For flow tests use `RLTest -p <port>`; the harness connects to that port (default 6379), and `--randomize-ports` does not change it. Copy a rebuilt dylib to a fresh path before loading it (macOS kills redis-server when the loaded dylib is overwritten).
- Agents working in parallel: one owner per `proofs/<area>`, private scratch dirs, and no `./flow.sh` on 6379.
