/-
# Full-text index claims (design PR)

The claims of `docs/adr/0002-native-fulltext-index.md`, stated over an interface, with no proofs.
`proofs/fulltext/CLAIMS.md` holds the sentences; this file holds their statements. Everything in
it, the interface and the reference included, is part of the claims (`proofs/CLAIMS-TEMPLATE.md`,
"Claims in Lean").

The reference works on documents *after analysis* and queries *after parsing*. Analysis
(tokenizing, case folding, stopwords, stemming, phonetic codes) and parsing are checked by tests
against RediSearch (FT-5, FT-6), not here. A document is a list of tokens, each a term, the field
it came from and a word position; the stem or phonetic code of a word is one more token at the
word's position. As in RediSearch, a stem term is the stem behind a `+` and a phonetic term the
code behind a `<`; both characters separate words, so no word term starts with one.

Scope of the statements: one index generation (one field list and one set of analyser settings).
A rebuild for an added or dropped field runs a second generation beside the first; that is FT-8,
which is tested. Refused forks need no statement here: an operation that was never published is
not in the history, and that a published version is never changed in place is an Assumption of
`CLAIMS.md`.
-/

namespace FalkorFulltext

/-- A node or edge id. -/
abbrev EntityId := Nat
/-- The position of an indexed field in the index's field list. -/
abbrev FieldId := Nat
/-- A term, as the analyser emits it. -/
abbrev Term := String

/-- RediSearch's `MAXEXPANSIONS`: the most terms a prefix, infix or fuzzy clause expands to. -/
def maxExpansions : Nat := 200

/-- A token: a term, the field it came from, and the position of the word that produced it.
Positions count words across the whole document, field after field in the index's field order,
as RediSearch's do. -/
structure Token where
  term  : Term
  field : FieldId
  pos   : Nat
  deriving DecidableEq, Repr

/-- One document after analysis: the tokens of every indexed field that holds a string. A
document may hold no token (an empty string, or only stopwords): it still exists. -/
structure Doc where
  tokens : List Token
  deriving Repr

/-- The documents of one graph version: what the index of that version must answer for. -/
abbrev Docs := EntityId → Option Doc

/-- A query after parsing. `fields = none` searches every field; `some fs` only those. -/
inductive Query where
  /-- Documents holding the term in an admitted field. The parser turns an unquoted word `w` into
  an `any` of `w`, `+stem(w)`, `stem(w)` (each when it differs) and `<code(w)` (when a targeted
  field is phonetic); a quoted word is `w` alone. -/
  | term     (t : Term) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms that start with `p`. -/
  | pre      (p : String) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms that contain `s`
  (RediSearch's suffix `*s` and infix `*s*` clauses). -/
  | substr   (s : String) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms within edit distance
  `k` of `t`. -/
  | fuzzy    (t : Term) (k : Nat) (fields : Option (List FieldId))
  /-- Every child matches. With `slop = some n`, or with `inorder`, there must also be one
  position per child (`qpos`) with `max − min ≤ qs.length − 1 + n` (no bound when `slop = none`),
  and, when `inorder`, positions that do not decrease in the children's order; two children may
  share a position. An exact phrase is `all` of quoted words with `some 0` and `inorder`. A lone
  `*` is `all [] none false`, which every document matches. -/
  | all      (qs : List Query) (slop : Option Nat) (inorder : Bool)
  /-- Some child matches. -/
  | any      (qs : List Query)
  /-- The child does not match. -/
  | neg      (q : Query)
  /-- Matches everything; the child only adds to the score. -/
  | optional (q : Query)

/-! ## The reference: which documents a query matches -/

/-- Whether a clause's field list admits a field. -/
def admits (fields : Option (List FieldId)) (f : FieldId) : Bool :=
  match fields with
  | none => true
  | some fs => fs.contains f

/-- Whether `d` holds term `t` in a field the clause admits. -/
def Doc.has (d : Doc) (fields : Option (List FieldId)) (t : Term) : Bool :=
  d.tokens.any fun tok => tok.term == t && admits fields tok.field

/-- The positions of term `t` in `d` for a clause: every position of `t`, in any field, once `t`
occurs in an admitted field (RediSearch keeps one position list per term and document). -/
def Doc.positionsFor (d : Doc) (fields : Option (List FieldId)) (t : Term) : List Nat :=
  if d.has fields t then (d.tokens.filter (·.term == t)).map Token.pos else []

/-- Whether `s` occurs inside `t`, as characters. -/
def infixB : List Char → List Char → Bool
  | s, [] => s.isEmpty
  | s, c :: t => s.isPrefixOf (c :: t) || infixB s t

/-- One row of the Levenshtein table: `prev` is the row above, `left` the cell just computed. -/
def editRow (ca : Char) : List Char → List Nat → Nat → List Nat
  | cb :: bs, diag :: up :: rest, left =>
    let v := min (min (left + 1) (up + 1)) (diag + (if ca == cb then 0 else 1))
    v :: editRow ca bs (up :: rest) v
  | _, _, _ => []

/-- Levenshtein distance between two terms, as characters (no transpositions). -/
def editDistance (a b : List Char) : Nat :=
  let step := fun (prev : List Nat) (ca : Char) =>
    let first := prev.headD 0 + 1
    first :: editRow ca b prev first
  (a.foldl step (List.range (b.length + 1))).getLastD 0

/-- The dictionary of a version: every term some live document of it holds, stem and phonetic
terms included, sorted by code point (`String.lt`), without duplicates. -/
def dictionary (ids : List EntityId) (docs : Docs) : List Term :=
  let ts := ids.flatMap fun i => match docs i with
    | none => []
    | some d => d.tokens.map Token.term
  (ts.mergeSort fun a b => decide (a < b) || a == b).eraseDups

/-- The terms an expanding clause stands for, in dictionary order, at most `maxExpansions`. -/
def expand (dict : List Term) (keep : Term → Bool) : List Term :=
  (dict.filter keep).take maxExpansions

/-- The positions an expanding clause matched at: those of the first expanded term the document
holds, as RediSearch's expansion unions stop at their first matching child (`quickExit`). -/
def Doc.expandedPositions (d : Doc) (fields : Option (List FieldId)) (ts : List Term) :
    List Nat :=
  match ts.find? (d.has fields) with
  | some t => d.positionsFor fields t
  | none => []

/-- Whether one position per child satisfies an `all` clause's slop and order. -/
def spanOk (ps : List Nat) (slop : Option Nat) (inorder : Bool) : Bool :=
  let within := match slop, ps.max?, ps.min? with
    | some n, some hi, some lo => decide (hi - lo ≤ ps.length - 1 + n)
    | _, _, _ => true
  within && (!inorder || (ps.zip ps.tail).all fun (a, b) => decide (a ≤ b))

/-- Every way to pick one position from each list. -/
def choices : List (List Nat) → List (List Nat)
  | [] => [[]]
  | ps :: rest => ps.flatMap fun p => (choices rest).map (p :: ·)

mutual
/-- The reference matcher over a version's dictionary `dict`. -/
def matchQ (dict : List Term) (d : Doc) : Query → Bool
  | .term t fs => d.has fs t
  | .pre p fs => (expand dict fun t => p.toList.isPrefixOf t.toList).any (d.has fs)
  | .substr s fs => (expand dict fun t => infixB s.toList t.toList).any (d.has fs)
  | .fuzzy t k fs =>
    (expand dict fun u => decide (editDistance t.toList u.toList ≤ k)).any (d.has fs)
  | .all qs slop inorder =>
    matchAll dict d qs &&
      (!(slop.isSome || inorder) ||
        (choices (qposAll dict d qs)).any fun ps => spanOk ps slop inorder)
  | .any qs => matchAny dict d qs
  | .neg q => !matchQ dict d q
  | .optional _ => true

/-- Every query of the list matches. -/
def matchAll (dict : List Term) (d : Doc) : List Query → Bool
  | [] => true
  | q :: qs => matchQ dict d q && matchAll dict d qs

/-- Some query of the list matches. -/
def matchAny (dict : List Term) (d : Doc) : List Query → Bool
  | [] => false
  | q :: qs => matchQ dict d q || matchAny dict d qs

/-- The positions a clause matched at, for a slop or order check: those of its term; for `pre`,
`substr` and `fuzzy`, those of the first expanded term the document holds; for `any` and `all`,
every child's together, as RediSearch's aggregate results carry them. `neg` and `optional` carry
none; the parser rejects a slop or order over a clause that holds one (FT-6). -/
def qpos (dict : List Term) (d : Doc) : Query → List Nat
  | .term t fs => d.positionsFor fs t
  | .pre p fs => d.expandedPositions fs (expand dict fun t => p.toList.isPrefixOf t.toList)
  | .substr s fs => d.expandedPositions fs (expand dict fun t => infixB s.toList t.toList)
  | .fuzzy t k fs =>
    d.expandedPositions fs (expand dict fun u => decide (editDistance t.toList u.toList ≤ k))
  | .any qs => qposAny dict d qs
  | .all qs _ _ => qposAny dict d qs
  | .neg _ => []
  | .optional _ => []

/-- The positions of each query of the list, one list per query. -/
def qposAll (dict : List Term) (d : Doc) : List Query → List (List Nat)
  | [] => []
  | q :: qs => qpos dict d q :: qposAll dict d qs

/-- The positions of every query of the list, together. -/
def qposAny (dict : List Term) (d : Doc) : List Query → List Nat
  | [] => []
  | q :: qs => qpos dict d q ++ qposAny dict d qs
end

/-! ## The interface -/

/-- What happens to the index, in order. -/
inductive Op where
  /-- A write commits: each listed entity now has this document (`none`: it has none, because
  it was deleted, lost the label, or holds no string in any indexed field). -/
  | commit   (changes : List (EntityId × Option Doc))
  /-- An indexer batch of the online build over the ids in `[lo, hi)` (`hi = none`: to the end),
  read from the graph `age` operations ago and published now. -/
  | build    (lo : EntityId) (hi : Option EntityId) (age : Nat)
  /-- A background maintenance step (sealing, merging), planned on the index as it was `age`
  operations ago and published now; `step` picks which. -/
  | maintain (step : Nat) (age : Nat)

/-- A full-text index implementation, as callers see it. -/
structure FulltextImpl where
  /-- The index of one graph version. -/
  S : Type
  /-- The index `CREATE FULLTEXT INDEX` publishes, before any batch. -/
  create : S
  /-- Apply a committed write's changes, given the graph's documents before it (the commit
  re-analyses old values; it keeps no copy of every document). -/
  commit : S → (before : Docs) → List (EntityId × Option Doc) → S
  /-- Add an indexer batch over the ids in `[lo, hi)` (`hi = none`: to the end, the last batch):
  the documents the batch read, sorted by id; for each id in the range that a commit changed
  since the batch read, its document now; and those ids. The implementation may also leave the
  index unchanged (a refused batch). -/
  build : S → (lo : EntityId) → (hi : Option EntityId) → (read : List (EntityId × Doc)) →
    (caughtUp : List (EntityId × Option Doc)) → (written : List EntityId) → S
  /-- Publish a maintenance step planned on the older index `planned` onto the current one. -/
  maintain : (current planned : S) → (step : Nat) → S
  /-- Whether the index answers queries. -/
  ready : S → Bool
  /-- Answer a query: `none` refuses it; otherwise every match with its score. -/
  query : S → Query → Option (List (EntityId × Float))

/-- The graph's documents after some operations, from the documents `g0` it had when the index
was created. Only commits change them; the last change to an id in a commit counts. -/
def docsAfter (g0 : Docs) (ops : List Op) : Docs :=
  ops.foldl (fun (g : Docs) op => match op with
      | .commit cs => fun i => (match cs.reverse.find? (·.1 == i) with
        | some (_, d) => d
        | none => g i)
      | _ => g) g0

/-- Whether an id lies in `[lo, hi)`. -/
def inRange (lo : EntityId) (hi : Option EntityId) (i : EntityId) : Bool :=
  decide (lo ≤ i) && (match hi with
    | some h => decide (i < h)
    | none => true)

/-- The ids commits changed between operation `r` (included) and operation `i` (excluded). -/
def writtenBetween (ops : List Op) (r i : Nat) : List EntityId :=
  ((ops.drop r).take (i - r)).flatMap fun op => match op with
    | .commit cs => cs.map Prod.fst
    | _ => []

/-- The ids that may hold a document after some operations: those listed in `ids0`, and every
id a commit names. -/
def candidates (ids0 : List EntityId) (ops : List Op) : List EntityId :=
  (ids0 ++ writtenBetween ops 0 ops.length).eraseDups

/-- The documents of the ids in a range, sorted by id. -/
def readRange (ids : List EntityId) (g : Docs) (lo : EntityId) (hi : Option EntityId) :
    List (EntityId × Doc) :=
  ((ids.filter (inRange lo hi)).mergeSort fun a b => decide (a ≤ b)).filterMap fun i =>
    (g i).map fun d => (i, d)

/-- The index after each prefix of a history: `create`, then one state per operation. -/
def states (impl : FulltextImpl) (g0 : Docs) (ids0 : List EntityId) (ops : List Op) :
    List impl.S :=
  ops.zipIdx.foldl (fun (acc : List impl.S) (p : Op × Nat) =>
    let i := p.2
    let s := acc.getLastD impl.create
    let s' := match p.1 with
      | .commit cs => impl.commit s (docsAfter g0 (ops.take i)) cs
      | .build lo hi age =>
        let r := i - age
        let written := (writtenBetween ops r i).filter (inRange lo hi)
        impl.build s lo hi
          (readRange (candidates ids0 (ops.take r)) (docsAfter g0 (ops.take r)) lo hi)
          (written.map fun j => (j, docsAfter g0 (ops.take i) j)) written
      | .maintain k age => impl.maintain s (acc.getD (i - age) impl.create) k
    acc ++ [s']) [impl.create]

/-- The index after a whole history. -/
def run (impl : FulltextImpl) (g0 : Docs) (ids0 : List EntityId) (ops : List Op) : impl.S :=
  (states impl g0 ids0 ops).getLastD impl.create

/-- A complete online build with no write in between: batches over `[0, c₁)`, `[c₁, c₂)`, …,
`[cₖ, end)`, each published as soon as it is read. -/
def buildChain (lo : EntityId) : List EntityId → List Op
  | [] => [.build lo none 0]
  | c :: cs => .build lo (some c) 0 :: buildChain c cs

/-- Whether a history holds no indexer batch. -/
def noBuild (ops : List Op) : Bool :=
  ops.all fun op => match op with
    | .build _ _ _ => false
    | _ => true

/-- `ids0` lists every id `g0` holds a document for. -/
def Covers (g0 : Docs) (ids0 : List EntityId) : Prop := ∀ i, (g0 i).isSome → i ∈ ids0

/-! ## The claims -/

/-- FT-1: the index answers exactly when it is ready; a complete build right after creation
makes it ready, and later commits and maintenance keep it ready; and an answer holds exactly the
entities whose document in the current graph version matches the query, each once. Commits after
the version, maintenance planned on an older index, and indexer batches read from an older version
change nothing about which entities match. -/
def FT1 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-1
  (∀ s q, (impl.query s q).isSome = impl.ready s) ∧
  (∀ (g0 : Docs) (ids0 : List EntityId) (cuts : List EntityId) (rest : List Op),
    Covers g0 ids0 → (0 :: cuts).Pairwise (· < ·) → noBuild rest = true →
    impl.ready (run impl g0 ids0 (buildChain 0 cuts ++ rest)) = true) ∧
  ∀ (g0 : Docs) (ids0 : List EntityId) (ops : List Op) (q : Query)
    (r : List (EntityId × Float)),
    Covers g0 ids0 →
    impl.query (run impl g0 ids0 ops) q = some r →
    (r.map Prod.fst).Nodup ∧
    ∀ i, i ∈ r.map Prod.fst ↔
      ∃ d, docsAfter g0 ops i = some d ∧
        matchQ (dictionary (candidates ids0 ops) (docsAfter g0 ops)) d q = true

/-- FT-2: an answer depends only on the documents of the version and the query. Two histories
that leave the same documents, when both answer, give the same list: the same entities, the same
scores, the same order. -/
def FT2 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-2
  ∀ (g0 g0' : Docs) (ids0 ids0' : List EntityId) (ops ops' : List Op) (q : Query)
    (r r' : List (EntityId × Float)),
    Covers g0 ids0 → Covers g0' ids0' →
    (∀ i, docsAfter g0 ops i = docsAfter g0' ops' i) →
    impl.query (run impl g0 ids0 ops) q = some r →
    impl.query (run impl g0' ids0' ops') q = some r' →
    r = r'

/-- FT-3: an answer lists its entities in strictly ascending id order. -/
def FT3 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-3
  ∀ (g0 : Docs) (ids0 : List EntityId) (ops : List Op) (q : Query)
    (r : List (EntityId × Float)),
    Covers g0 ids0 →
    impl.query (run impl g0 ids0 ops) q = some r →
    r.Pairwise fun a b => a.1 < b.1

end FalkorFulltext
