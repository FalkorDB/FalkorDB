import RuntimeCore.Accessors

/-
# `resolve_*_query_attrs`, `node_holds`, `relationship_holds` (runtime.rs, #3751)

An index scan that the index does not serve (a value no index answers exactly, a shape the native
index declines) scans the label or relationship type and keeps what `IndexQuery::holds` accepts.

| here | there |
| --- | --- |
| `resolveAttrs`                    | `Runtime::resolve_node_query_attrs`, `resolve_relationship_query_attrs`: each key the query reads, resolved once through the memoized attribute-id lookup (`Accessors.attrIdM`) |
| `holdsGet`                        | the `get` closure of `Runtime::node_holds` / `relationship_holds`: the staged value first, then the committed one |
| `nodeHolds`, `relationshipHolds`  | `Runtime::node_holds`, `Runtime::relationship_holds`: `IndexQuery::holds` over `holdsGet` |
| `hasStaged`                       | `Runtime::has_staged_node_attrs` / `has_staged_relationship_attrs` (#4198): the staging area started (`Lazy::get`) and holding an attribute write |
| `hitStaged`, `hitConfirmed`       | `Runtime::node_hit_confirmed` / `relationship_hit_confirmed` (#4198): `IndexQuery::confirms_hit` (a parameter, native_index `ScanNew.confirmsHit`) told whether a read attribute of the hit is staged, over `holdsGet` |

`IndexQuery::keys` (the key list) and `IndexQuery::holds` (the predicate over a getter) are other
functions (index_layer): here they are parameters, and what is proved is what these four methods add:
the ids are the name table's (`resolveAttrs_spec`), and the getter reads exactly this query's view of
the attribute (`holdsGet_*`): its staged write, else the committed value, `null` for a name no entity has.
-/
namespace RuntimeCore.QueryHolds
open RuntimeCore.Accessors

-- RUST graph/src/runtime/runtime.rs `Runtime::resolve_node_query_attrs` [PROVEN] QueryHolds.resolveAttrs, resolveAttrs_spec (each query attribute name resolved to its id or none)
-- RUST graph/src/runtime/runtime.rs `Runtime::resolve_relationship_query_attrs` [PROVEN] QueryHolds.resolveAttrs, resolveAttrs_spec (same body over the relationship attribute table)
/-- `resolve_node_query_attrs` / `resolve_relationship_query_attrs`: `keys` are the attribute names
(pointers into the memo, `Accessors.attrIdM`); each is resolved once, the memo threaded through. -/
def resolveAttrs (nameOf : Nat → String) (attrId : String → Option Nat) :
    List (Nat × Nat) → List Nat → List (Nat × Option Nat) × List (Nat × Nat)
  | memo, [] => ([], memo)
  | memo, k :: ks =>
    let r := attrIdM nameOf attrId memo k
    let rest := resolveAttrs nameOf attrId r.2 ks
    ((k, r.1) :: rest.1, rest.2)

/-- **The resolved ids are the name table's**: one `(key, id)` per key in order, `id` the table's lookup
of the key's name (`None` for a name no entity has), and the memo stays valid. -/
theorem resolveAttrs_spec (nameOf : Nat → String) (attrId : String → Option Nat) :
    ∀ (keys : List Nat) (memo : List (Nat × Nat)), MemoOk nameOf attrId memo →
      (resolveAttrs nameOf attrId memo keys).1 = keys.map (fun k => (k, attrId (nameOf k))) ∧
      MemoOk nameOf attrId (resolveAttrs nameOf attrId memo keys).2
  | [], memo, h => ⟨rfl, h⟩
  | k :: ks, memo, h => by
    obtain ⟨h1, h2⟩ := attrIdM_correct nameOf attrId memo k h
    obtain ⟨r1, r2⟩ := resolveAttrs_spec nameOf attrId ks _ h2
    simp only [resolveAttrs, List.map_cons, h1, r1]
    exact ⟨trivial, r2⟩

/-- The `get` closure of `node_holds` / `relationship_holds`: the key's entry in `attrs` (first match),
its attribute id (an unresolved name reads nothing), then the staged value cloned, `or_else` the
committed value by index. -/
def holdsGet (w : W) (attrs : List (Nat × Option Nat)) (id key : Nat) : Option Val :=
  match attrs.find? (fun p => p.1 = key) with
  | none => none
  | some (_, none) => none
  | some (_, some a) => (pendingGet w id a).or (w.committed id a)

-- RUST graph/src/runtime/runtime.rs `Runtime::node_holds` [PROVEN] QueryHolds.nodeHolds, holdsGet_unknown, holdsGet_unresolved, holdsGet_staged, holdsGet_committed, holdsGet_eq_noDelete
-- RUST graph/src/runtime/runtime.rs `Runtime::relationship_holds` [PROVEN] QueryHolds.nodeHolds (same shape over relationship attributes), holdsGet_staged, holdsGet_committed
/-- `Runtime::node_holds` (`relationship_holds` is the same over the relationship stores): the query's
predicate over `holdsGet`. -/
def nodeHolds (holds : (Nat → Option Val) → Bool) (w : W) (attrs : List (Nat × Option Nat))
    (id : Nat) : Bool :=
  holds (holdsGet w attrs id)

theorem holdsGet_unknown (w : W) (attrs : List (Nat × Option Nat)) (id key : Nat)
    (h : ∀ p ∈ attrs, p.1 ≠ key) : holdsGet w attrs id key = none := by
  have : attrs.find? (fun p => p.1 = key) = none := by
    rw [List.find?_eq_none]; intro p hp; simpa using h p hp
  simp [holdsGet, this]

/-- A name no entity has (`None` id) reads nothing, whatever is staged. -/
theorem holdsGet_unresolved (w : W) (attrs : List (Nat × Option Nat)) (id key : Nat)
    (h : attrs.find? (fun p => p.1 = key) = some (key, none)) : holdsGet w attrs id key = none := by
  simp [holdsGet, h]

/-- **A staged write is what this query sees**, over the committed value. -/
theorem holdsGet_staged (w : W) (attrs : List (Nat × Option Nat)) (id key a : Nat) (v : Val)
    (h : attrs.find? (fun p => p.1 = key) = some (key, some a)) (hp : pendingGet w id a = some v) :
    holdsGet w attrs id key = some v := by
  simp [holdsGet, h, hp]

/-- With nothing staged for the attribute, the committed value. -/
theorem holdsGet_committed (w : W) (attrs : List (Nat × Option Nat)) (id key a : Nat)
    (h : attrs.find? (fun p => p.1 = key) = some (key, some a)) (hp : pendingGet w id a = none) :
    holdsGet w attrs id key = w.committed id a := by
  simp [holdsGet, h, hp]

/-- With the id resolved from the entity's name table, the read is the runtime's own attribute read
without the deleted-snapshot check (`Accessors.noDelete`): the query sees staged writes, as a later
`MATCH`/`WHERE` does. -/
theorem holdsGet_eq_noDelete (w : W) (attrs : List (Nat × Option Nat)) (id key : Nat) (name : String)
    (a : Option Nat) (h : attrs.find? (fun p => p.1 = key) = some (key, a)) (ha : a = w.attrId name) :
    holdsGet w attrs id key = noDelete w id name := by
  subst ha
  cases hid : w.attrId name with
  | none => simp [holdsGet, noDelete, h, hid]
  | some i =>
    simp only [holdsGet, noDelete, h, hid]
    cases pendingGet w id i <;> rfl

-- RUST graph/src/runtime/runtime.rs `Runtime::has_staged_node_attrs` [PROVEN] QueryHolds.hasStaged (#4198: Lazy::get started && has_node_attrs): hasStaged_false_committed (nothing staged: the query reads the committed graph the index answers from), hasStaged_unstarted
-- RUST graph/src/runtime/runtime.rs `Runtime::has_staged_relationship_attrs` [PROVEN] QueryHolds.hasStaged (same over the relationship staging maps): hasStaged_false_committed, hasStaged_unstarted
/-- `has_staged_node_attrs` / `has_staged_relationship_attrs`: `Lazy::get(&self.pending)` is `started`,
`has_node_attrs()` is `w.hasAttrs`. Never starts the staging area. -/
def hasStaged (started : Bool) (w : W) : Bool := started && w.hasAttrs

/-- **Until the query stages an attribute write, it reads the committed graph** (the index's view): with
nothing staged, `holdsGet` is the committed value of every resolved attribute. -/
theorem hasStaged_false_committed (w : W) (attrs : List (Nat × Option Nat)) (id key a : Nat)
    (hs : hasStaged true w = false) (h : attrs.find? (fun p => p.1 = key) = some (key, some a)) :
    holdsGet w attrs id key = w.committed id a := by
  refine holdsGet_committed w attrs id key a h ?_
  simp [hasStaged] at hs; simp [pendingGet, hs]

/-- An unstarted staging area has nothing staged. -/
theorem hasStaged_unstarted (w : W) : hasStaged false w = false := rfl

/-- The `staged` argument `node_hit_confirmed` passes to `confirms_hit`: `has_node_attrs()` and some read
attribute (resolved) of entity `id` has a staged value. -/
def hitStaged (w : W) (attrs : List (Nat × Option Nat)) (id : Nat) : Bool :=
  w.hasAttrs && attrs.any fun p => match p.2 with
    | some a => (pendingGet w id a).isSome
    | none => false

-- RUST graph/src/runtime/runtime.rs `Runtime::node_hit_confirmed` [PROVEN] QueryHolds.hitConfirmed/hitStaged (#4198: confirms := IndexQuery::confirms_hit, native_index ScanNew.confirmsHit; the getter is node_holds'): hitStaged_of_staged (a staged read attribute flags the hit: confirmsHit_staged re-checks it), hitStaged_false_committed (an unflagged hit reads the committed graph), holdsGet_unknown, holdsGet_unresolved, holdsGet_staged, holdsGet_committed
-- RUST graph/src/runtime/runtime.rs `Runtime::relationship_hit_confirmed` [PROVEN] QueryHolds.hitConfirmed/hitStaged (same shape over relationship attributes, confirms := IndexQuery::confirms_hit): hitStaged_of_staged, hitStaged_false_committed, holdsGet_staged, holdsGet_committed
/-- `Runtime::node_hit_confirmed` (`relationship_hit_confirmed` is the same over the relationship
stores): `confirms_hit(staged, get)` with `get` the getter of `node_holds`. -/
def hitConfirmed (confirms : Bool → (Nat → Option Val) → Bool) (w : W) (attrs : List (Nat × Option Nat))
    (id : Nat) : Bool :=
  confirms (hitStaged w attrs id) (holdsGet w attrs id)

/-- **A hit with a staged read attribute is flagged**, so `confirms_hit` re-checks it (native_index
`confirmsHit_staged`). -/
theorem hitStaged_of_staged (w : W) (attrs : List (Nat × Option Nat)) (id k a : Nat) (v : Val)
    (hk : (k, some a) ∈ attrs) (hp : pendingGet w id a = some v) : hitStaged w attrs id = true := by
  have hh : w.hasAttrs = true := by
    cases h : w.hasAttrs
    · simp [pendingGet, h] at hp
    · rfl
  simp only [hitStaged, hh, Bool.true_and, List.any_eq_true]
  exact ⟨_, hk, by simp [hp]⟩

/-- **An unflagged hit reads the committed graph**, which the index answered from: every resolved read
attribute is its committed value. -/
theorem hitStaged_false_committed (w : W) (attrs : List (Nat × Option Nat)) (id key a : Nat)
    (hs : hitStaged w attrs id = false) (h : attrs.find? (fun p => p.1 = key) = some (key, some a)) :
    holdsGet w attrs id key = w.committed id a := by
  refine holdsGet_committed w attrs id key a h ?_
  cases hp : pendingGet w id a with
  | none => rfl
  | some v =>
    have := hitStaged_of_staged w attrs id key a v (List.mem_of_find?_eq_some h) hp
    rw [hs] at this; cases this

end RuntimeCore.QueryHolds
