# ADR 0001: State a feature's claims, in English and in Lean, before building it

- Status: Accepted
- Date: 2026-11-29
- Feature: none. This ADR records how features are built, not a feature (Task #4093).
- Claims: none. A process is not a module, so it has no claims file.

## Context

Most of the engine is proved in Lean, in `proofs/`, about hand-written Lean copies of the Rust:
3017 of the 3047 functions outside tests and the FFI layer (`proofs/coverage.sh` at 3bba59f2f).
The proofs find real bugs. Those about `cow_btree` and its leaf layout found four, fixed by #2278,
#2897, #3283 and #3285 (`git show 5d98077ae:proofs/cow_btree/README.md`, "Bugs found"). Three
gaps remain in where the guarantees come from.

- **The claims come after the code.** Theorem statements are written by people or agents who have
  read the Rust, and can inherit its assumptions. A theorem that states what the code does, rather
  than what callers need, proves that the code agrees with itself.
- **The Lean copy can drift.** `COVERAGE.tsv` rows are matched to Rust functions by file, name and
  line, not by body (`proofs/coverage.sh`). When a proved function's body changes,
  `proof-impact.yml` flags it on every non-draft PR and re-proves it on PRs from this repo, but
  it is advisory: the PR can merge while the copy describes the old code.
- **Guarantees have no home.** What a module must keep true sits in theorem names, in design docs
  outside this repo, or in issues. The title of #3534, "mvcc - commit by atomic swap; no in-place
  change to a published version", states a guarantee that must hold forever. Parts of it are
  theorems (`snapshot_isolation` in `proofs/versioned_matrix`, `swap_overtaken_publishes_nothing`
  in `proofs/search_concurrency`), under names a reader must already know; the sentence itself is
  only in a closed issue. With the design docs in another repo, no single PR can change a
  guarantee, its theorem and the Rust together.

## Decision

A new feature records two documents, both in this repo, both in its design PR:

- **An ADR**, in `docs/adr/` ([README](README.md)): why it is built this way. Its decision is never
  rewritten; a changed decision gets a new ADR that supersedes it.
- **A claims file**, `proofs/<project>/CLAIMS.md` ([format](../../proofs/CLAIMS-TEMPLATE.md)), next
  to the module's Lean proofs: what the module must keep true. About ten sentences a caller would
  recognise, each with an ID such as `BT-1`, the check it needs, and the checks it has: proved on
  the code, on a code model or on a design model; tested; benchmarked; or assumed.

A claim that needs a proof is also stated in Lean in the design PR, as a definition with no proof:
a `Prop` over an interface, stated in terms of a simple reference such as a sorted list, because
the code does not exist yet. Lean type-checks it, so it is well-formed, and `proofs/lean_ci.sh`
still rejects every `sorry`. Writing it forces the questions English skips (strict order,
duplicates, NaN, inclusive bounds), which are answered in the claims file before any Rust.
Approving a claim means approving its sentence and its definition, and confirming that they say the
same thing. From then on the Lean statement is the claim and the sentence is its summary. The
definition, and every theorem that proves it, carry the claim's ID: `-- CLAIM: BT-1`.

### Phases and gates

Each PR has one owner: a person, or one Claude Code session. The designer owns the design PR and
does the planning and spikes before it.

| Phase | The PR delivers | Owner | Gate |
|---|---|---|---|
| Design | ADR, `CLAIMS.md`, the Lean definitions; a Lean project for the module if it has none | The designer | People approve the claims, at least one of whom will not implement them; the definitions type-check |
| Build, one PR per piece | The Rust, its new functions listed in `COVERAGE.tsv` as for any code change | One builder per PR | Normal review; in `CLAIMS.md`, at most `Checked by:` lines change, to record a check the PR adds |
| Prove, if a claim needs a proof | A Lean model of the Rust, its mapping to the interface, the proofs, the module's `COVERAGE.tsv` rows set to PROVEN, a random test that runs the model and the Rust on the same inputs | The prover | Every claim checked at the level its `Needs:` names, or by a stronger proof |

- **The Rust does not wait for proofs.** Build PRs merge once the claims are approved and their
  definitions type-check. The Feature is done when every claim's need is met. If no claim
  needs a proof, there is no Prove PR.
- **A design PR may leave a decision open** only if no Build PR depends on it until a follow-up
  ADR settles it.
- **During the build, a claim changes only in a claims PR**: one that changes only the claims
  file and its Lean definitions, agreed in review. Never inside a Build PR, and never by weakening
  a theorem quietly. Once the Feature is done, a claim changes in the same PR as its Lean and its
  Rust, agreed in review, and that PR also repairs the claim's theorems that the change breaks:
  `proof-impact.yml` re-proves the models of changed Rust functions, never a changed claim. A
  change agreed in review is allowed; what is ruled out is bending a claim to fit the code.
- **Maintenance of existing code adds no step**: `proof-impact.yml` flags and re-proves changed
  functions, as before.

### Issues

A feature is a Feature issue with one child Task per PR: Design, one Build per Build PR, and
Prove if a claim needs a proof. Each Build and Prove Task has a "Done when" list naming the claim
IDs it must leave checked. Issues name claim IDs and never copy claim text, which would go stale
the first time a claim changes. Sessions only draft issues; a person approves each post.

| Issue | Written by | When |
|---|---|---|
| Feature | Whoever asks for it: a person, a PM, triage | Before the design work starts |
| Design Task | Whoever starts the design work, or the designer drafts it | When the design work starts; the design PR closes it |
| Build and Prove Tasks | Whoever plans the build: the coordinator if there is one, else the designer as its last step | After the claims merge, so each "Done when" can name claim IDs |
| A change mid-build | The coordinator; without one, a person | When a PR splits or a gap turns up |
| Bug | Whoever finds it, after checking issue titles for a duplicate | When found. In a module with a claims file it names the claim it breaks; if none covers it, the fix PR adds one (during the build, a claims PR first) |

Every claim appears in at least one Task's "Done when". A claim no Task covers means the plan
missed something, or the claim cannot be checked.

### Handover to a coordinator

When the designer expects the build to need three or more Build PRs, a coordinator session runs
it, and the merged design PR is the handover:

1. Before the design PR merges, the designer drafts the coordinator's brief: the Feature issue,
   the paths to the ADR and `CLAIMS.md`, its estimate of the Build PRs and why (the coordinator
   may redo it), the spike branches and what each showed, open questions, known traps, the
   designer's session name, and, once the PR merges, its merge commit. A design fact that lands
   in the brief (how something must behave, why an alternative lost) is missing from the ADR or
   the claims, and moves into the PR.
2. A person approves the brief and the decision to start a coordinator.
3. The designer starts the coordinator in its own worktree.
4. Read-back: the coordinator restates the claims and the plan in its own words and lists what the
   documents did not answer. Each mismatch is a gap in the documents, fixed before any builder
   starts.

The designer stays as the source of intent: it answers "what did we mean by X?" about its own
documents only. Each answer goes into the documents in a PR, opened by the coordinator, or by a
person when there is none; if the designer and the documents disagree, the documents win. With
fewer than three Build PRs there is no coordinator, and builders ask the designer, or a person,
under the same rules.

## Alternatives

- **Rust first, claims after**: how modules are proved today. It stays for code that already
  exists. New features do not use it, because it leaves the claims to whoever has read the code.
- **Claims inside the ADR, one document.** Rejected: an ADR's decision is never rewritten, while
  claims change with the code. A document that is half frozen and half living gets neither
  treatment.
- **Verify the shipped Rust with Creusot or Prusti instead of a Lean copy.** Both were tried on
  `cow_btree` in one spike, on 2026-11-17.
  - Creusot v0.15.0 is on the unmerged branch `spike/creusot-cow-btree` (commit f488f31c9; its
    `HANDOVER.md` has the results and the rerun steps). It ran on a copy of the module outside
    `graph`, which it cannot build. It proved the contracts of `partition_point` and
    `merge_sorted`, that `Branch::child_index` returns at most `seps.len()`, and
    `Node::insert_one` for which entries are present, but not their order; the proofs run in
    5.7 s. Its annotations are erased in a normal build. The module needed seven
    behaviour-preserving changes just to translate; among them, Creusot rejects mutual
    recursion, so `merge_underfull_below` had to be trusted. With no specs, 59 of 120 functions
    proved free of panics and overflow, and 132 calls to std functions have no Creusot contract,
    which blocks the functions that make them. Of three bugs planted on purpose, one still
    proved: putting a split's right half on the wrong side, because order was not in the
    contract. The setup is opam and OCaml, Why3 and four solvers, and a pinned nightly
    Rust.
  - Prusti's run is recorded nowhere a reader can open: not on the branch, and in no commit. It
    proved nothing. The version tried was a 2026 pre-release; the newest release not marked as
    a pre-release is from 2024-02-28
    ([releases](https://github.com/viperproject/prusti-dev/releases)). It stopped with
    `not yet implemented: const too generic`, and the tree types (`CowBTree`, `Node`, `Branch`,
    `Leaf`) are generic over const parameters. It also crashed on `Vec` indexing inside specs,
    and could not prove that a slice `partition_point` stays in bounds. It needs Java and a
    nightly Rust.

  No verifier removes the bias of claims written after reading the code; only who writes the
  claims, and when, does. Lean stays for properties that span functions. Creusot may later prove
  small leaf functions on the real code; Prusti waits for const generics.

## Consequences

- **Easier**: reviewers judge a design by its claims, before any code exists. Gaps in the English
  turn up while the Lean statement is written, and are answered before the Rust. A fresh session
  can take a Build or Prove Task from the ADR and the claims file alone. Bugs, issues and PRs
  point at a claim by ID. One PR can change a claim, its theorem and the Rust together.
- **Harder**: a design PR needs someone who can state claims in Lean over an interface. Rust
  merges with claims stated but not yet proved, and the Feature stays open until every claim's
  need is met, which for a claim that needs a proof means the Prove PR.
  Changing a claim mid-build costs a PR of its own.
- **Still open**: the second gap. After the Prove PR, the Lean copy can drift from the Rust, and
  `proof-impact.yml` flags changed functions as before.
- **Commits us to**:
  - Never editing `CLAIMS.md`, a claim-tagged Lean statement or an ADR to make the code fit
    (`CLAUDE.md`, "Design records and claims").
  - A CI check (#4094) that pairs claims with their tagged Lean: a PR that changes tagged Lean
    text also updates that claim's entry, if only its `Checked by:` line, and a PR that changes
    the statement of a claim stated in Lean also changes its tagged Lean text.
  - No claims files for existing modules until someone writes one. Their maintenance is as before.
