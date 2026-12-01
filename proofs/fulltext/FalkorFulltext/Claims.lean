/-
# Full-text index claims (design PR)

The claims of `docs/adr/0002-native-fulltext-index.md`, stated over an interface, with no proofs.
`proofs/fulltext/CLAIMS.md` holds the sentences; this file holds their statements. Everything in
it, the interface and the reference included, is part of the claims (`proofs/CLAIMS-TEMPLATE.md`,
"Claims in Lean").

The reference works on documents *after analysis* and queries *after parsing*. Analysis
(tokenizing, case folding, stopwords, stemming, phonetic codes) and parsing are checked by tests
against RediSearch (FT-5, FT-6), not here. A document is a list of tokens, each a term, the
field it came from and a word position; the stem or phonetic code of a word is one more token at
the word's position. As in RediSearch, a stem term is the stem behind a `+` and a phonetic term the
code behind a `<`; both characters separate words, so no word term starts with one.
-/

namespace FalkorFulltext

/-- A node or edge id. -/
abbrev EntityId := Nat
/-- The position of an indexed field in the index's field list. -/
abbrev FieldId := Nat
/-- A term, as the analyser emits it. -/
abbrev Term := String

/-- A token: a term, the field it came from, and the position of the word that produced it.
Positions count words across the whole document, field after field, as RediSearch's do. -/
structure Token where
  term  : Term
  field : FieldId
  pos   : Nat
  deriving DecidableEq, Repr

/-- One document after analysis: the tokens of every indexed field that holds a string. -/
structure Doc where
  tokens : List Token
  deriving Repr

/-- The documents of one graph version: what the index of that version must answer for. -/
abbrev Docs := EntityId → Option Doc

/-- A query after parsing. `fields = none` searches every field; `some fs` only those. -/
inductive Query where
  /-- Documents holding the term. A query word the parser expands is an `any` of the word, its
  stem term and its phonetic term; a quoted word is the word alone. -/
  | term     (t : Term) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms that start with `p`. -/
  | pre      (p : String) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms that contain `s`. -/
  | substr   (s : String) (fields : Option (List FieldId))
  /-- Documents holding one of the first `maxExpansions` dictionary terms within edit distance
  `k` of `t`. -/
  | fuzzy    (t : Term) (k : Nat) (fields : Option (List FieldId))
  /-- Documents holding every term in an admitted field, with one position per term spanning at
  most `ts.length - 1 + slop` words, in the query's order when `inorder`. Exact phrase: slop 0,
  inorder. -/
  | phrase   (ts : List Term) (slop : Nat) (inorder : Bool) (fields : Option (List FieldId))
  /-- Every child matches. -/
  | all      (qs : List Query)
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

/-- Every position of term `t` in `d`, in any field. RediSearch keeps one position list per term
and document, so a phrase sees a term's positions in every field once the term occurs in an
admitted one. -/
def Doc.positions (d : Doc) (t : Term) : List Nat :=
  (d.tokens.filter (·.term == t)).map Token.pos

/-- Whether `s` occurs inside `t`, as characters. -/
def infixB : List Char → List Char → Bool
  | s, [] => s.isEmpty
  | s, c :: t => s.isPrefixOf (c :: t) || infixB s t

/-- One row of the Levenshtein table: `prev` is the row above, `left` the cell just computed. -/
def editRow (ca : Char) : List Char → List Nat → Nat → List Nat
  | cb :: bs, diag :: up :: rest, left =>
    let v := min (min (left + 1) (up + 1)) (diag + if ca == cb then 0 else 1)
    v :: editRow ca bs (up :: rest) v
  | _, _, _ => []

/-- Levenshtein distance between two words, as characters. -/
def editDistance (a b : List Char) : Nat :=
  let step := fun (prev : List Nat) (ca : Char) =>
    let first := prev.headD 0 + 1
    first :: editRow ca b prev first
  (a.foldl step (List.range (b.length + 1))).getLastD 0

/-- The dictionary of a version: every term some live document of it holds, stem and phonetic
terms included, sorted, without duplicates. Order is by code point (`String.lt`). -/
def dictionary (ids : List EntityId) (docs : Docs) : List Term :=
  let ts := ids.flatMap fun i => match docs i with
    | none => []
    | some d => d.tokens.map Token.term
  (ts.mergeSort fun a b => decide (a < b) || a == b).eraseDups

/-- Whether a list of positions, one per phrase term, satisfies the slop and order. -/
def spanOk (ps : List Nat) (slop : Nat) (inorder : Bool) : Bool :=
  match ps.max?, ps.min? with
  | some hi, some lo =>
    decide (hi - lo + 1 ≤ ps.length + slop) &&
      (!inorder || (ps.zip ps.tail).all fun (a, b) => decide (a ≤ b))
  | _, _ => true

/-- Every way to pick one position for each phrase term. -/
def choices (d : Doc) : List Term → List (List Nat)
  | [] => [[]]
  | t :: ts => (d.positions t).flatMap fun p => (choices d ts).map (p :: ·)

/-- The reference matcher. `dict` is the version's dictionary and `maxExpansions` the cap on
prefix and infix expansions (RediSearch's `MAXEXPANSIONS`). -/
def matches (dict : List Term) (maxExpansions : Nat) (d : Doc) : Query → Bool
  | .term t fs => d.has fs t
  | .pre p fs =>
    ((dict.filter fun t => p.toList.isPrefixOf t.toList).take maxExpansions).any (d.has fs)
  | .substr s fs =>
    ((dict.filter fun t => infixB s.toList t.toList).take maxExpansions).any (d.has fs)
  | .fuzzy t k fs =>
    ((dict.filter fun u => decide (editDistance t.toList u.toList ≤ k)).take maxExpansions).any
      (d.has fs)
  | .phrase ts slop inorder fs =>
    ts.all (d.has fs) && (choices d ts).any fun ps => spanOk ps slop inorder
  | .all qs => qs.attach.all fun ⟨q, _⟩ => matches dict maxExpansions d q
  | .any qs => qs.attach.any fun ⟨q, _⟩ => matches dict maxExpansions d q
  | .neg q => !matches dict maxExpansions d q
  | .optional _ => true

/-! ## The interface -/

/-- What happens to the index, in order. -/
inductive Op where
  /-- A write commits: each listed entity now has this document (`none`: it has none, because
  it was deleted, lost the label, or no longer holds a string in any indexed field). -/
  | commit   (changes : List (EntityId × Option Doc))
  /-- An indexer batch of the online build, read from the graph `age` operations ago and
  published now. -/
  | build    (age : Nat)
  /-- Background maintenance (sealing, merging, compaction); `step` picks which. -/
  | maintain (step : Nat)

/-- A full-text index implementation, as callers see it. -/
structure FulltextImpl where
  /-- The index of one graph version. -/
  S : Type
  /-- The index `CREATE FULLTEXT INDEX` publishes, before any batch. -/
  create : S
  /-- Apply a committed write's changes. -/
  commit : S → List (EntityId × Option Doc) → S
  /-- Add one indexer batch, given the graph's documents as the batch read them. -/
  build : S → Docs → S
  /-- One background maintenance step. -/
  maintain : S → Nat → S
  /-- Answer a query: `none` refuses it (the index is under construction); otherwise every
  match with its score. -/
  query : S → Query → Option (List (EntityId × Float))
  /-- The `MAXEXPANSIONS` cap the index applies. -/
  maxExpansions : Nat

/-- The graph's documents after some operations, from the documents `g0` it had when the index
was created. Only commits change them. -/
def docsAfter (g0 : Docs) (ops : List Op) : Docs :=
  ops.foldl (fun (g : Docs) op => match op with
      | .commit cs => fun i => match cs.reverse.find? (·.1 == i) with
        | some (_, d) => d
        | none => g i
      | _ => g) g0

/-- The index after a history. A `build age` batch reads the documents of the graph as they
were `age` operations before it. -/
def run (impl : FulltextImpl) (g0 : Docs) (ops : List Op) : impl.S :=
  (ops.zipIdx.foldl (fun (s : impl.S) (p : Op × Nat) => match p.1 with
    | .commit cs => impl.commit s cs
    | .build age => impl.build s (docsAfter g0 (ops.take (p.2 - age)))
    | .maintain k => impl.maintain s k) impl.create)

/-- The ids that may hold a document after a history: those `g0` names in `ids0`, and every id a
commit names. -/
def candidates (ids0 : List EntityId) (ops : List Op) : List EntityId :=
  (ids0 ++ ops.flatMap fun op => match op with
    | .commit cs => cs.map Prod.fst
    | _ => []).eraseDups

/-- `ids0` lists every id `g0` holds a document for. -/
def Covers (g0 : Docs) (ids0 : List EntityId) : Prop := ∀ i, (g0 i).isSome → i ∈ ids0

/-! ## The claims -/

/-- FT-1: whenever the index answers, it returns exactly the entities whose document in the
current graph version matches the query, each once. Writes the version does not contain (later
commits, forks never published) and maintenance steps change nothing, and a batch read from an
older version does not bring back a document a later commit changed. -/
def FT1 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-1
  ∀ (g0 : Docs) (ids0 : List EntityId) (ops : List Op) (q : Query) r,
    Covers g0 ids0 →
    impl.query (run impl g0 ops) q = some r →
    (r.map Prod.fst).Nodup ∧
    ∀ i, i ∈ r.map Prod.fst ↔
      ∃ d, docsAfter g0 ops i = some d ∧
        matches (dictionary (candidates ids0 ops) (docsAfter g0 ops)) impl.maxExpansions d q = true

/-- FT-2: an answer depends only on the documents of the version and the query. Two histories
that leave the same documents give the same list: the same entities, the same scores, the same
order. So one graph version always gives identical scores, and so does a replica or a reloaded
copy of it. -/
def FT2 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-2
  ∀ (g0 g0' : Docs) (ops ops' : List Op) (q : Query) r r',
    (∀ i, docsAfter g0 ops i = docsAfter g0' ops' i) →
    impl.query (run impl g0 ops) q = some r →
    impl.query (run impl g0' ops') q = some r' →
    r = r'

/-- FT-3: an answer lists its entities in ascending id order, and no score is NaN. Ranking by
score is the query's `ORDER BY`, as with RediSearch, which returns its own insertion order. -/
def FT3 (impl : FulltextImpl) : Prop :=  -- CLAIM: FT-3
  ∀ (g0 : Docs) (ops : List Op) (q : Query) r,
    impl.query (run impl g0 ops) q = some r →
    (r.all fun p => !p.2.isNaN) = true ∧
    r.Pairwise fun a b => a.1 < b.1

end FalkorFulltext
