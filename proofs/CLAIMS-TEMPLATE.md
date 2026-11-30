# Claims file format

A module's claims file lists what the module must keep true: the guarantees its callers rely on,
each with an ID, a statement, the check it needs and the checks it has. It sits next to the Lean
proofs of the module. Why the module is built this way goes in its ADR
([`docs/adr/`](../docs/adr/README.md)); [ADR 0001](../docs/adr/0001-claims-first.md) says when each
file is written and who may change it.

## The file

Copy this into `proofs/<project>/CLAIMS.md` and replace the placeholders:

```markdown
# <module> claims

- Module: `<a file or directory under graph/src/ or src/>`
- ADR: [docs/adr/NNNN-<decision>.md](../../docs/adr/NNNN-<decision>.md)
- Lean: `proofs/<project>/<Lib>/Claims.lean`

## Claims

### XY-1

<What callers can rely on, in one to three sentences.>

Needs: <level>

Checked by: not yet

## Assumptions

- <What the claims rely on that this project does not check, and why it is trusted.>

## Non-goals

- <What the module deliberately does not promise.>
```

Add one `### <ID>` heading per claim, in the shape of `XY-1`. If the project proves several
modules, give each its own `Module:` line.

## Where it goes

- **`<project>`** is the Lean project that proves the module: a directory under `proofs/` with a
  `lakefile.toml`. One project may prove several modules, and its one claims file covers them
  all. A module with no project gets one in its design PR, set up like the existing ones: a
  `lakefile.toml` with a `[[lean_lib]]` named in `defaultTargets`, `lean-toolchain`, the root
  `<Lib>.lean`, and a `COVERAGE.tsv` holding only its header row (the coverage gate fails on a
  project without one).
- **The claims' Lean definitions** go in `<project>/<Lib>/Claims.lean`, imported from
  `<Lib>.lean`. `lake build` builds only a library's root module and what it imports, so a file
  outside that is never type-checked. The same holds for every file with a tagged theorem. The
  `Lean:` line names the file.
- **To find a module's claims file**, list what each one covers:
  `grep -n 'Module:' proofs/*/CLAIMS.md`, and look for the changed file or a directory above it.
- **Assumptions** lists what the claims rest on without checking it here: how a std type
  behaves (`Arc` sharing), a C library's documented behaviour, a property proved in another
  project (name it). **Non-goals** says what a reader should not assume the module promises.

## What CI checks

The claims check (#4094) reads each project on its own: its `CLAIMS.md`, and every `.lean` file
under the project (directories starting with a dot, and nested Lake projects, are skipped).

- **Entries.** Claims are read from the `## Claims` section, which runs to the next `## `
  heading. Each claim starts with a `### ` heading that is exactly its ID, and runs to the next
  `### ` or `## ` heading. Lines inside a fenced code block are not headings. A `### ` heading in
  the section that is not an ID, or an ID used twice, fails.
- **Tags.** `-- CLAIM: <ID>` goes at the end of the line holding the `def`, `abbrev`, `theorem` or
  `lemma` keyword; a line for several claims lists them: `-- CLAIM: XY-1, XY-3`. A tag anywhere
  else fails, and so does a tag naming an ID that has no live entry in the same project's
  `CLAIMS.md`. A theorem therefore proves claims of its own project only.
- **Pairing**, on pull requests, against the base branch. A PR that changes tagged Lean text
  (tags, untags, adds, edits or removes a declaration) also changes that claim's entry; updating
  its `Checked by:` line is enough. A PR that changes the statement of a claim that has tagged
  Lean text also changes that text. CI asks for no Lean change when only `Needs:` or `Checked by:`
  changes, but moving `Needs:` onto or off a proof level adds or removes the claim's definition.
  Comparisons collapse whitespace, so reflowing a paragraph is not a change. A tagged
  definition's text is its `/-- -/` docstring and everything up to the next Lean command
  (another declaration, `namespace`, `end`, `open`, …), without comments; a tagged theorem's is
  its statement, up to the `:=` that ends it.
- **Report.** CI lists the claims that no tagged theorem proves yet, with their `Needs:` and
  `Checked by:` lines, and counts "N of M claims proved". It counts Lean proofs only, so a claim
  that needs a test or a benchmark is never in N; whether a Feature is done is judged by
  `Needs:`, not by this count.

## What reviewers check

CI does not enforce these; reviewers do.

- **IDs.** A prefix of capital letters and digits that starts with a letter, a hyphen, and a
  number from 1: `BT-1`. One prefix per claims file, not used by any other. Every ID that has been
  merged stays in the file, live or withdrawn, so a tag cannot come to mean a different claim.
- **Shape.** The header lines, one `## Claims` section, and the `## Assumptions` and
  `## Non-goals` sections, even if a section says "None".
- **A live claim** is its statement, then a `Needs:` line, then a `Checked by:` line, and nothing
  after. Each is a paragraph of its own (lines that touch render as one).
  - `Needs:` names one level: the check the claim must have before its Feature is done.
  - `Checked by:` is `not yet`, or one or more `<level> (<evidence>)` separated by `; `.
    Evidence is free text without `;`: theorem names, test names, the bench row, the
    Assumptions entry.
  - "Partly" is not a level. If part of a claim is proved, split it into two claims, each with
    its own ID and level.
- **A withdrawn claim** keeps its heading, and its body is one line naming what withdrew it:
  `Withdrawn: #NNNN (<why>)` for a PR, or `Withdrawn: ADR NNNN (<why>)`.

## Claims in Lean

A claim whose `Needs:` is one of the three "proved on" levels is stated in Lean in the PR that
adds it (for a new feature, the design PR), as a definition with no proof: a `Prop` over an
interface, stated in terms of a simple reference such as a sorted list, because the code does not
exist yet. Lean type-checks it, so it is well-formed, and no `sorry` is needed. Approving a claim
means approving both its sentence and its definition, and confirming that they say the same
thing. The Prove PR proves it about a Lean model of the Rust. A claim that needs only testing,
benchmarking or an assumption has no Lean definition.

Everything in `Claims.lean` is part of the claims, including untagged helpers such as the
interface and the reference: editing them changes what the claims mean. CI pairs only tagged text
with the claims file, so reviewers hold every other edit to `Claims.lean` as a claim change.

A sketch, for an imaginary sorted-set module with the prefix `SS`. It leaves out the reference
`sortedInsert`, the model `sortedSetModel` and an order on `E`, so it does not compile as shown:

```lean
-- proofs/<project>/<Lib>/Claims.lean, in the design PR
structure SortedSetImpl (E : Type) where
  S      : Type
  wf     : S → Prop
  insert : S → E → S
  toList : S → List E

/-- SS-1: after `insert s x`, the set holds exactly the old entries plus `x`. -/
def SS1 (impl : SortedSetImpl E) : Prop :=  -- CLAIM: SS-1
  ∀ s x, impl.wf s → impl.toList (impl.insert s x) = sortedInsert x (impl.toList s)
-- `sortedInsert` is the reference: insert into a strictly sorted list, no duplicates.
```

```lean
-- proofs/<project>/<Lib>/<a proof file>.lean, in the Prove PR, once the Rust has a Lean model
theorem ss1 : SS1 sortedSetModel := by  -- CLAIM: SS-1
  ...
```

## "Checked by" levels

A level says what a check is about, because a proof about a model of the design says nothing yet
about the Rust, and a reader has to see that.

| Level | Means | Covers the shipped Rust? |
|---|---|---|
| proved on the code | A verifier ran on the Rust itself | Yes, up to what the verifier trusts |
| proved on a code model | A Lean proof about a faithful copy of the Rust | If the copy is faithful |
| proved on a design model | A Lean proof about a model of the design text | No |
| tested | A named test or property test | For the inputs tried |
| benchmarked | A row of the `bench/` suite, measured against the C module | On the measured machine |
| assumed | An entry under Assumptions, with the reason | No |

A need is met when `Checked by:` lists the level `Needs:` names, or a stronger proof: proved on
the code is stronger than proved on a code model, which is stronger than proved on a design
model. Tested, benchmarked and assumed are met only by themselves. Proved on the code needs a
verifier that runs on the Rust, such as Creusot ([ADR 0001](../docs/adr/0001-claims-first.md),
Alternatives); a Lean theorem about a model reaches proved on a code model at most.

## When a claim changes

- **During the build**, a Build PR may change only `Checked by:` lines, to record a check it
  adds. A claim's statement or `Needs:` changes only in a claims PR: one that changes only the
  claims file and its Lean definitions, agreed in review.
- **Once the Feature is done**, a claim changes in the same PR as its Lean and its Rust, agreed in
  review, and that PR repairs the claim's theorems that the change breaks.
- **Never change a claim or anything in `Claims.lean`, or lower a `Needs:`, to make the code fit.**
  If the code cannot meet a claim, say so; whether the claim or the code is wrong is decided in
  review. A change agreed there is allowed; what is ruled out is bending a claim to fit the code.

## Writing claims

- **About ten claims a caller would recognise.** Facts that only the proof needs (a tree's
  well-formedness invariant, a rebalancing step) are the prover's lemmas, not claims.
- **People approve English.** Writing the Lean statement forces the questions English skips:
  strict order or not, duplicates, NaN and signed zeros, inclusive or exclusive bounds, the empty
  string. Answer them in the sentence, before any Rust.
- **Then the Lean statement is the claim**, and the sentence is its summary. If the two disagree,
  one of them is wrong, and a PR fixes it openly.
- **A bug in a module with a claims file names the claim it breaks.** If no claim covers it, the
  fix PR adds one; during the build, the claim comes first, in a claims PR.
