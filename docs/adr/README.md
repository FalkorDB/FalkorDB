# Architecture decision records

An architecture decision record (ADR) says why something was built the way it was: what forced the
decision, what was chosen, what was rejected and why, and what the choice commits us to. It is
written once, in the PR that makes the decision, and reviewed there.

An ADR records *why*. What a module must keep true goes in that module's claims file,
`proofs/<project>/CLAIMS.md`, whose format is in
[`proofs/CLAIMS-TEMPLATE.md`](../../proofs/CLAIMS-TEMPLATE.md).
They are two files because they age differently: a decision, once made, stays as it was, while the
claims change with the code.

## When to write one

- **A new feature.** Its design PR adds the ADR, in the same PR as the claims file
  ([ADR 0001](0001-claims-first.md) describes the whole sequence).
- **A choice a later reader will ask about**: between designs, data structures, dependencies or
  processes, where the reasons are not visible in the code.

A bug fix, or a change that follows an existing ADR, does not need one.

## Writing one

1. Copy [`0000-template.md`](0000-template.md) to `NNNN-<decision>.md`: the next free number,
   four digits, then a few lowercase words joined by hyphens.
2. Fill in every header field. A field that does not apply says so and why (for example
   `Claims: none, ...`), rather than keeping its placeholder.
3. Keep it to about a page, and under 180 lines.
4. Every number names where it came from (a PR, a commit, a benchmark run) or says it is
   unmeasured.
5. Add the ADR to the index below in the same PR.

## Numbering

Numbers go up by one and are never reused. `0000` is the template. A number is taken when its ADR
merges: if two open PRs pick the same one, the one that merges second renumbers.

## Status

| Status | Means |
|---|---|
| Proposed | Under review in its PR. |
| Accepted | Agreed, in the PR's review or before it. The author sets it, and the date it was agreed, before the PR merges. |
| Superseded by NNNN | A later ADR replaced the decision. |

## Changing a decision

An accepted ADR's decision is never rewritten. To change it, write a new ADR whose header says
`Supersedes: NNNN` and whose Context says what changed. In the same PR, set the old ADR's status
to `Superseded by MMMM` and update its row below. That status line is the only edit the old ADR
gets; its text stays as the record of what was decided then and why.

A typo or a factual error is fixed in place. If the fix changes the meaning, add a dated line
where it applies: `Correction (YYYY-MM-DD): <what was wrong, and what is right>`.

## Index

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-claims-first.md) | State a feature's claims, in English and in Lean, before building it | Accepted |
| [0002](0002-native-fulltext-index.md) | Replace RediSearch's full-text index with a native index versioned with the graph | Proposed |
