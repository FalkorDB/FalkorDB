# Claims file format

A module's claims file, `proofs/<module>/CLAIMS.md`, lists what the module must keep true: the
guarantees its callers rely on, each with an ID, a statement, the check it needs and the check it
has. It sits next to the module's Lean proofs. Why the module is built this way goes in its ADR
([`docs/adr/`](../docs/adr/README.md)); [ADR 0001](../docs/adr/0001-claims-first.md) says when each
file is written.

A feature's design PR adds the claims file, and reviewers approve it before anyone implements it,
at least one of them someone who will not implement it. After that it changes with the code: a PR
that changes a claim changes its Lean statement and the Rust with it.

## The file

Copy this into `proofs/<module>/CLAIMS.md` and replace the placeholders:

```markdown
# <module> claims

- Module: `graph/src/<path to the module>/`
- ADR: [docs/adr/NNNN-<decision>.md](../../docs/adr/NNNN-<decision>.md)
- Lean: `proofs/<module>/Claims.lean`

## Claims

### XY-1

<What callers can rely on, in one to three sentences.>

Needs: <level>

Checked by: not yet

### XY-2

...

## Assumptions

- <What the claims rely on that this module does not check, and why it is trusted.>

## Non-goals

- <What the module deliberately does not promise.>
```

`Lean:` names the file that holds the claims' Lean definitions. `Assumptions` lists what the
claims rest on without checking it here: how a std type behaves (`Arc` sharing), a C library's
documented behaviour, a property proved in another `proofs/` project (name it). `Non-goals` says
what a reader should not assume the module promises.

## Rules

CI (#4094) parses this file, so the shape is strict.

- **Claims.** The `## Claims` section runs to the next `## ` heading. Each claim starts with a
  `### ` heading that is exactly its ID, and runs to the next `### ` or `## ` heading. Lines inside
  a fenced code block are not headings. A `### ` heading in the section that is not an ID, or an
  ID used twice, fails the check.
- **IDs.** A prefix of capital letters and digits that starts with a letter, a hyphen, and a
  number from 1: `BT-1`. One prefix per module, not used by any other. A merged ID is never
  renumbered or reused, so a `-- CLAIM:` tag cannot come to mean a different claim.
- **A live claim** has its statement, then exactly one `Needs:` line and one `Checked by:` line,
  each a paragraph of its own (lines that touch render as one).
  - `Needs:` is the level the claim must reach before its Feature is done. The design PR's
    reviewers approve it with the statement.
  - `Checked by:` is what checks it now: `not yet`, or one or more `<level> (<evidence>)`
    separated by `; `. Evidence names the theorems, the tests, the bench row or the Assumptions
    entry.
  - "Partly" is not a level. If part of a claim is proved, split it into two claims, each with
    its own ID and level.
- **A withdrawn claim** keeps its heading, so an old tag still resolves. Its body is one line:
  `Withdrawn: #NNNN (<why>)`, naming the PR or ADR that withdrew it. A tag that names a withdrawn
  claim fails the check.
- **Changes.** Reflowing a paragraph is not a change. A PR that changes a claim's statement
  changes its tagged Lean text too, and the reverse. Raising `Needs:` or recording a check in
  `Checked by:` needs no Lean change.

## Claims in Lean

The design PR states each claim as a Lean definition with no proof: a `Prop` over an interface,
checked against a simple reference such as a sorted list, because the code does not exist yet.
Lean type-checks it, and no `sorry` is needed. The Prove PR proves it about a Lean model of the
Rust.

The definition that states a claim, and every theorem that proves it, carry `-- CLAIM: <ID>` at
the end of the line holding the `def`, `abbrev`, `theorem` or `lemma` keyword. A line that proves
several claims lists them: `-- CLAIM: XY-1, XY-3`. A tag anywhere else fails the check. A tagged
definition's statement is its text with the docstring above it; a tagged theorem's is its
signature, up to `:=`.

A sketch, for an imaginary sorted-set module with the prefix `SS`:

```lean
-- proofs/<module>/Claims.lean, in the design PR
structure SortedSetImpl (E : Type) where
  S      : Type
  wf     : S → Prop
  insert : S → E → S
  toList : S → List E

/-- SS-1: after `insert s x`, the set holds exactly the old entries plus `x`. -/
def SS1 (impl : SortedSetImpl E) : Prop :=  -- CLAIM: SS-1
  ∀ s x, impl.wf s → impl.toList (impl.insert s x) = sortedInsert x (impl.toList s)
-- `sortedInsert` is the reference: insert into a strictly sorted list, no duplicates.

-- In the Prove PR, once the Rust exists and has a Lean model:
theorem ss1 : SS1 sortedSetModel := by  -- CLAIM: SS-1
  ...
```

## "Checked by" levels

A level says what a check is about, because a proof about a model of the design says nothing yet
about the Rust, and a reader has to see that.

| Level | Means | Covers the shipped Rust? |
|---|---|---|
| proved on the code | A verifier ran on the Rust itself | Yes |
| proved on a code model | A Lean proof about a faithful copy of the Rust | If the copy is faithful |
| proved on a design model | A Lean proof about a model of the design text | No |
| tested | A named test or property test | For the inputs tried |
| benchmarked | A `/bench` row against the C module | On the measured machine |
| assumed | An entry under Assumptions, with the reason | No |

## Writing claims

- **About ten claims a caller would recognise.** Facts that only the proof needs (a tree's
  well-formedness invariant, a rebalancing step) are the prover's lemmas, not claims.
- **People approve English.** Writing the Lean statement forces the questions English skips:
  strict order or not, duplicates, NaN and signed zeros, inclusive or exclusive bounds, the empty
  string. Answer them in the sentence, before any Rust.
- **Then the Lean statement is the claim**, and the sentence is its summary. If the two disagree,
  one of them is wrong, and a PR fixes it openly.
- **Never change a claim or its tagged Lean text, or lower its `Needs:`, to make the code fit.** A claim
  that turns out wrong or unclear is changed in a claims PR of its own, agreed in review, never
  inside a Build PR.
- **A bug names the claim it breaks.** If no claim covers it, the fix PR adds one.
