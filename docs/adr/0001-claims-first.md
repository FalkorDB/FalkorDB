# ADR 0001: State a feature's claims, in English and in Lean, before building it

- Status: Accepted
- Date: 2026-11-29
- Feature: none. This ADR records how features are built, not a feature (Task #4093).
- Claims: none. A process is not a module, so it has no claims file.

## Context

The engine's modules are proved in Lean, in `proofs/`, about hand-written Lean copies of the Rust.
The proofs find real bugs: those about `cow_btree` found four, fixed by #2278, #2897, #3283 and
#3285 (listed in `proofs/cow_btree/README.md` as #3172 added it). Three gaps remain in where the
guarantees come from.

- **The claims come after the code.** Theorem statements are written by people or agents who have
  read the Rust, and can inherit its assumptions. A theorem that states what the code does, rather
  than what callers need, proves that the code agrees with itself.
- **The Lean copy can drift.** `COVERAGE.tsv` rows are matched to Rust functions by name
  (`proofs/coverage.sh`). A PROVEN function whose body changes keeps its row while the copy
  describes the old code; `proof-impact.yml` catches that only when it re-proves the function.
- **Guarantees have no home.** What a module must keep true sits in theorem names, in design docs
  outside this repo, or in issues. #3534 is titled "mvcc - commit by atomic swap; no in-place
  change to a published version": its second half must hold forever, but it is recorded only in
  a closed issue, where no later change is checked against it. With the design docs in another
  repo, no single PR can change a guarantee, its theorem and the Rust together.

## Decision

A new feature records two documents, both in this repo, both in its design PR:

- **An ADR**, in `docs/adr/` ([README](README.md)): why it is built this way. Written once; a
  changed decision gets a new ADR that supersedes it.
- **A claims file**, `proofs/<module>/CLAIMS.md` ([format](../../proofs/CLAIMS-TEMPLATE.md)): what
  the module must keep true. About ten sentences a caller would recognise, each with an ID such as
  `BT-1`, the check it needs, and what checks it so far: proved on the code, on a code model or on
  a design model; tested; benchmarked; or assumed. It changes with the code, in the same PR as the
  Lean statement and the Rust.

The design PR also states every claim in Lean, as a definition with no proof: a `Prop` over an
interface, checked against a simple reference such as a sorted list, because the code does not
exist yet. Lean type-checks it, so it cannot be nonsense, and `proofs/lean_ci.sh` still rejects
every `sorry`. Writing it forces the questions English skips (strict order, duplicates, NaN, inclusive
bounds), which are answered in the claims file before any Rust. Reviewers approve the English;
once approved, the Lean statement is the claim and the sentence is its summary. The definition
that states a claim, and every theorem that proves it, carry its ID: `-- CLAIM: BT-1`.

### Phases and gates

| Phase | The PR delivers | Who | Gate |
|---|---|---|---|
| Design | ADR, `CLAIMS.md`, the claims as Lean definitions | The discovery session: planning, spikes and design, one session per feature | Reviewers approve the claims, at least one of whom will not implement them; the statements type-check |
| Build, one PR per piece | The Rust | One builder session per PR | Normal review; `CLAIMS.md` unchanged |
| Prove | A Lean model of the Rust, its mapping to the interface, the proofs, a random test of model against Rust | The prover | Every claim checked at the level its claims file says it needs |

- **The Rust does not wait for proofs.** Build PRs merge once the claims are approved and their
  statements type-check. The Feature is done when every claim is checked at the level it needs.
- **A design PR may leave a decision open** only if the build plan leaves out the PRs that depend
  on it, and a follow-up ADR settles it.
- **A claim changes mid-build only in a claims PR**, agreed in review: never inside a Build PR,
  and never by weakening a theorem quietly.
- **Maintenance of existing code adds no step**: `proof-impact.yml` re-proves changed functions,
  as before.

### Issues

A feature is a Feature issue with one child Task per PR: Design, one Build per Build PR, and
Prove. Issues name claim IDs and never copy claim text, which would go stale the first time a
claim changes. Sessions only draft issues; a person approves each post.

| Issue | Written by | When |
|---|---|---|
| Feature | Whoever asks for it: a person, a PM, triage | Before discovery |
| Design Task | Whoever starts discovery, or the discovery session drafts it | When discovery starts; the design PR closes it |
| Build and Prove Tasks | Whoever plans the build: the coordinator if there is one, else the discovery session as its last step | After the claims merge, so each "Done when" can name claim IDs |
| A change mid-build | The coordinator; without one, a person | When a PR splits or a gap turns up |
| Bug | Whoever finds it, after checking issue titles for a duplicate | When found. It names the claim it breaks; if none covers it, the fix PR adds one |

Every claim appears in at least one Task's "Done when". A claim no Task covers means the plan
missed something, or the claim cannot be checked.

### Handover to a coordinator

When the build needs three or more Build PRs, a coordinator session runs it, and the merged design
PR is the handover:

1. Before the design PR merges, the designer drafts the coordinator's brief: the Feature issue,
   the paths to the ADR and `CLAIMS.md`, why the build needs a coordinator, the spike branches and
   what each showed, open questions, known traps, the designer's session name, and, once the PR
   merges, its merge commit. A design fact that lands in the brief (how something must
   behave, why an alternative lost) is missing from the ADR or the claims, and moves into the PR.
2. A person approves the brief and the decision to start a coordinator.
3. The designer starts the coordinator in its own worktree.
4. Read-back: the coordinator restates the claims and the plan in its own words and lists what the
   documents did not answer. Each mismatch is a gap in the documents, fixed before any builder
   starts.

The designer stays as the source of intent: it answers "what did we mean by X?" about its own
documents only. Each answer becomes a claims PR, opened by the coordinator; if the designer and
the documents disagree, the documents win. With fewer than three Build PRs there is no
coordinator, and builders ask the designer, or a person, under the same rules.

## Alternatives

- **Rust first, claims after**: how modules are proved today. It stays for code that already
  exists. New features do not use it, because it leaves the claims to whoever has read the code.
- **Claims inside the ADR, one document.** Rejected: an ADR is not edited once accepted, while
  claims must change with the code. A document that is half frozen and half living gets neither
  treatment.
- **Verify the shipped Rust with Creusot or Prusti instead of a Lean copy.** Both were tried on
  `cow_btree` in one spike, on 2026-11-17.
  - Creusot v0.15.0, on the unmerged branch `spike/creusot-cow-btree` (commit f488f31c9; its
    `HANDOVER.md` has the results and the rerun steps), proved `partition_point`,
    `merge_sorted` and `Branch::child_index` on the real code, and `Node::insert_one` for which
    entries are present but not their order. The six files prove in 5.7 s. Its annotations are
    erased in a normal build. The module needed seven behaviour-preserving changes just to
    translate; among them, Creusot rejects mutual recursion, so `merge_underfull_below` had to
    be trusted. With no specs, 59 of 120 functions proved free of panics and overflow, and 132
    calls to std functions have no Creusot contract, which blocks the functions that make them.
    Of three bugs planted on purpose, one still proved: putting a split's right half on the
    wrong side, because order was not in the contract. The setup is opam and OCaml, Why3 and
    four solvers, and a pinned nightly Rust.
  - Prusti proved nothing. Its newest release was a 2026 pre-release; the last stable one is from
    2024-02-28. It stops with `not yet implemented: const too generic`, and every `cow_btree`
    type is generic over `LEAF_MAX`, `BRANCH_MAX` and `DOC_BYTES`. It also crashed on `Vec`
    indexing inside specs, and could not prove that a slice `partition_point` stays in bounds.
    It needs Java and a nightly Rust. This run is not recorded on the branch.

  No verifier removes the bias of claims written after reading the code; only who writes the
  claims, and when, does. Lean stays for properties that span functions. Creusot may later prove
  small leaf functions on the real code; Prusti waits for const generics.

## Consequences

- **Easier**: reviewers judge a design by its claims, before any code exists. Gaps in the English
  turn up while the Lean statement is written, and are answered before the Rust. A fresh session
  can take a Build or Prove Task from the ADR and the claims file alone. Bugs, issues and PRs
  point at a claim by ID. One PR can change a claim, its theorem and the Rust together.
- **Harder**: a design PR needs someone who can state claims in Lean over an interface. Rust
  merges with claims stated but not yet proved, and the Feature stays open until the Prove PR.
  Changing a claim mid-build costs a PR of its own. The Lean copy can still drift from the Rust;
  the Prove PR's random test of model against Rust checks it, for the inputs tried.
- **Commits us to**:
  - Never editing `CLAIMS.md`, a claim-tagged Lean statement or an ADR to make the code fit
    (`CLAUDE.md`, "Design records and claims").
  - A CI check that pairs claim tags with claims files (#4094): a PR that changes a tagged Lean
    statement also changes that claim's entry, and the reverse.
  - No claims files for existing modules until someone writes one. Their maintenance is as before.
