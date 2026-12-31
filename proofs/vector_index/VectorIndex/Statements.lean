/-!
# Statements of #4030: the operations model, verbatim

The first Lean block of #4030's Statements section, copied unchanged: the operations
callers use (`Engine`) over the reference (`expected`), and the versions callers can reach
(`Published`). Later pull requests state and prove the L1-L7 examples against it; this
file changes only when #4030's text does.
-/

/-!
# #4030 statements L1–L7: the operations callers use, over a reference

No proofs. The reference: at a version `v`, the entities a vector index must hold are
the entities whose indexed property is a valid vector (`expected`). Distances, scores
and their order are what callers read back: the shared `vec_distance::distance`.
-/

namespace VectorIndex4030

abbrev EntityId := Nat

/-- A value of the indexed property, as the attribute store holds it. -/
inductive Val where
  | vecf32 (xs : Array Float)
  | other

/-- The element type of the stored vectors: f32 only in this version. -/
inductive Elem where
  | f32

/-- An index definition: what `db.indexes()` reports, plus the element type, which
    `db.indexes()` does not show (Signatures §8). -/
structure Options where
  dim : Nat
  metric : String          -- lowercase: "euclidean" | "cosine" | "ip"
  elem : Elem
  m : Nat
  efConstruction : Nat
  efRuntime : Nat

/-- What `CREATE VECTOR INDEX ... OPTIONS {...}` was given. -/
structure Given where
  dim : Nat
  metric : String
  m : Option Nat
  efConstruction : Option Nat
  efRuntime : Option Nat

/-- The defaults: M 16, efConstruction 200, efRuntime 10. alpha is not an option: it is fixed
    at 1.1 inside the index, and an `alpha` key is accepted and ignored, as today. CREATE lowercases the
    metric's name, as both engines do today. A 0 given for M, efConstruction or efRuntime
    is reported as 0 and means the default, as today. -/
def Given.resolve (g : Given) : Options :=
  { dim := g.dim, metric := g.metric.toLower, elem := .f32,
    m := g.m.getD 16, efConstruction := g.efConstruction.getD 200,
    efRuntime := g.efRuntime.getD 10 }

/-- The vector an entity contributes, if its property is a valid one: an f32 vector of the
    index's dimension whose every element is finite (no NaN, no ±inf). An index of
    dimension 0, which CREATE accepts today, holds nothing, as today. -/
def valid (o : Options) : Option Val → Option (Array Float)
  | some (.vecf32 xs) =>
    if 0 < o.dim ∧ xs.size = o.dim ∧ xs.all Float.isFinite then some xs else none
  | _ => none

/-- The rows' order by score: ascending, a NaN score last (overflow, What formalizing
    found 1). Scores compare as values: -0.0 and +0.0 are equal, and so are two NaNs. The
    Rust sort: a NaN score last; otherwise `partial_cmp` on the values (so -0.0 equals
    +0.0), not `f64::total_cmp`; equal scores by ascending entity id (`rowBefore`). The
    score returned is unchanged: `vecDistance`'s value, sign of zero included. -/
def scoreLe (a b : Float) : Bool :=
  if b.isNaN then true else if a.isNaN then false else a ≤ b

/-- The rows' full order: by score (`scoreLe`), and equal scores (-0.0 and +0.0, and two
    NaNs, included) by ascending entity id. -/
def rowBefore (a b : EntityId × Float) : Bool :=
  if scoreLe a.2 b.2 && scoreLe b.2 a.2 then decide (a.1 < b.1) else scoreLe a.2 b.2

/-- The reference distance: `vec_distance::distance(metric, q, x)`, what
    `vec.euclideanDistance` and `vec.cosineDistance` return; for "ip", the negated dot
    product. Fixed outside `Engine`, so a proof cannot choose it. A score is this value
    recomputed, bit for bit, as today's KNN does; never the search kernel's distance. -/
opaque vecDistance : String → Array Float → Array Float → Float

def underConstruction (label : String) : String :=
  s!"The vector index on '{label}' is under construction"

/-- The error for a query vector with a NaN or infinite element. -/
def nonFiniteQuery : String :=
  "Query vector contains non-finite values"

/-- The operations, one vector index on (`label`, attribute) of one graph. -/
structure Engine where
  /-- A published version of the graph, its index included. -/
  V : Type
  /-- A write query. -/
  W : Type
  label : String
  /-- The entities the index covers at `v`: `MATCH (n:label) RETURN id(n)` for a node index,
      `MATCH ()-[r:label]->() RETURN id(r)` for a relationship index (`label` is then the
      relationship type). -/
  ids : V → List EntityId
  /-- The indexed attribute of entity `e` at `v` (`none`: no such entity, or no value). -/
  prop : V → EntityId → Option Val
  /-- The index's row in `db.indexes()` at `v` (`none`: no vector index). -/
  options : V → Option Options
  /-- Whether the index is still building at `v`. -/
  building : V → Bool
  /-- Abstraction: the entity ids the index answers for at `v`. In Rust, the test-only
      `held_ids` (signatures §2). Id x's entry in a graph g of `v` is a tombstone if g's
      tombstone set holds x, else a record if g's blocks hold x: one graph can hold both,
      since a deleted record keeps its links until the merge. `held` lists the ids whose
      entry in their newest graph with an entry is a record. L1's tests compute it from
      the graphs' records and tombstones, independently of `expected`, and compare. -/
  held : V → List EntityId
  /-- `db.idx.vector.queryNodes(label, attr, k, q)` (or `queryRelationships`) at `v`. -/
  query : V → Nat → Array Float → Except String (List (EntityId × Float))
  /-- One commit against `v`: a write query; a commit applied from effects on a replica
      (one `GRAPH.EFFECT`); the replay of one AOF command; a bulk insert (one `GRAPH.BULK`);
      or one query of a MULTI/EXEC. Each query of a MULTI/EXEC is its own commit, as today:
      each runs inline and commits by itself (`src/graph_core.rs:1193`, `:1430`,
      `:1772-1774` @fb66dab9e). A Lua script cannot run a graph command at all: every one is
      registered `deny-script` (`src/lib.rs:79-96` @fb66dab9e). DDL on any other index of
      the graph is a write (another vector attribute, a Range or fulltext index, a
      constraint); DDL on this index is not. Returns the version the next operation sees,
      and whether the write committed. -/
  write : V → W → V × Bool
  /-- `CREATE VECTOR INDEX`: the new version, or the error that refuses it (invalid
      options, the attribute already indexed); a refused CREATE publishes nothing. -/
  create : V → Given → Except String V
  /-- `DROP VECTOR INDEX` on a version with this index: `options` becomes `none`. -/
  drop : V → V
  /-- The version the index's build publishes. -/
  build : V → V
  /-- The version a fold publishes: the oldest frozen graph folded into the open pending
      graph P. -/
  fold : V → V
  /-- The version a seal publishes: the open P becomes the newest sealed P, and a new
      empty open P starts. -/
  sealOpen : V → V
  /-- The version a merge publishes: the oldest sealed P merged into main (with no sealed
      P, nothing to merge: `v` itself). -/
  merge : V → V
  /-- How many graphs a query at `v` searches: main always counts, even empty, plus every
      other published graph that holds a record or a tombstone (a commit with no vector
      entries adds none). -/
  graphs : V → Nat
  /-- What the RDB holds for `v` (a save). -/
  save : V → ByteArray
  /-- The version a server loads from an RDB: a restart, a replica's full sync, RESTORE,
      GRAPH.COPY (saved and loaded through a restore payload). -/
  load : ByteArray → Option V

/-- The reference: the entities the index must hold at `v`. -/
def Engine.expected (E : Engine) (o : Options) (v : E.V) : List EntityId :=
  (E.ids v).filter (fun e => (valid o (E.prop v e)).isSome)

/-- The versions callers can reach once the index exists. -/
inductive Published (E : Engine) : E.V → Prop
  | create (v u : E.V) (g : Given) : E.create v g = .ok u → Published E u
  | load (b : ByteArray) (v : E.V) : E.load b = some v → Published E v
  | write (v : E.V) (w : E.W) : Published E v → Published E (E.write v w).1
  | build (v : E.V) : Published E v → Published E (E.build v)
  | fold (v : E.V) : Published E v → Published E (E.fold v)
  | sealOpen (v : E.V) : Published E v → Published E (E.sealOpen v)
  | merge (v : E.V) : Published E v → Published E (E.merge v)
  | drop (v : E.V) : Published E v → Published E (E.drop v)

end VectorIndex4030
