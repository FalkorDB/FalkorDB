import FalkorEffectsEmitApply.Digests
/-!
# `apply.rs`'s checks and plumbing, function by function

| here | there (`graph/src/effects/v3/apply.rs`) |
| --- | --- |
| `AErr`, `ofString` | `ApplyError`, `From<String>` |
| `idSpaceErrorMap`, `fromNodeOp` | `id_space_error_map`, `From<NodeOpError>` |
| `validateG` | `Graph::validate` → `verify_id_batches`, `verify_created_relationships` (`graph.rs`), as `apply_effects` consumes it |
| `requireLive` | `require_live` |
| `verifyId` | `verify_id` |
| `resolved`, `verifySchema`, `verifyAttribute` | |
| `applyAddSchema` | `apply_add_schema` — get-or-create, then `verify_id` |
| `resolveType`, `checkedTypeId`, `checkedLabelIds` | |
| `checkAttrShape`, `attrMap` | |
| `indexOptions`, `singleIndexLabel` | |
| `applyEffects` | `apply_effects` |
| `applyEffectsWith`, `applyEffectsBesideReaders` | `apply_effects_with`, `apply_effects_beside_readers` |
| `RecTag`, `changesSharedState` | `Record`'s variant, `changes_shared_state` |
-/
namespace FalkorEA

inductive Kind | label | relType | attribute | node | relationship deriving DecidableEq, Repr

inductive AErr where
  | graph (s : String)
  | idMismatch (k : Kind) (name : Name) (expected assigned : Nat) (local_ : Option Name)
  | nameMismatch (k : Kind) (name : Name) (id : Nat) (local_ : Name)
  | unresolved (k : Kind) (name : Name) (id : Nat)
  | idOutOfRange (k : Kind) (id : Nat)
  | attrIdsNotAscending (a b : Nat)
  | shapeMismatch (entities width values : Nat)
  | multiSchema (count : Nat)
  | alreadyLive (k : Kind) (id firstUnallocated : Nat)
  | notLive (k : Kind) (id : Nat) (reason : String)
  | idsHaveAHole (k : Kind) (entry highest created : Nat)
  | idPastEnd (k : Kind) (id : Nat)
  /-- #3022: a `DELETE_NODE` names a node that still has relationships. -/
  | nodeHasRelationships (id : Nat)
  /-- #3022: the buffer left a relationship it created on a node that is not live. -/
  | danglingRelationship (id : Nat)
  /-- An index or constraint record met beside the readers (`apply_effects_beside_readers`). -/
  | needsWriteLock
deriving DecidableEq, Repr

/-- `impl From<String> for ApplyError`. -/
def ofString (s : String) : AErr := .graph s
theorem ofString_spec (s : String) : ofString s = .graph s := rfl

/-- `IdSpaceError` (`graph/id_space.rs`, main @ 2c874022a), as `apply.rs`
consumes it. `Miscounted` is gone; `Inconsistent` and `AlreadyTaken` are the id-space arms. -/
inductive IdSpaceErr where
  | inconsistent (live recycled bound entry taken expected : Nat)
  | neverCreated (id : Nat)
  | hole (entry highest created : Nat)
  | alreadyRecycled (id : Nat)
  | alreadyLive (id entry : Nat)
  | alreadyTaken (id : Nat)
  | idOutOfRange (id : Nat)

/-- The `&'static str` kind `NodeOpError::node`/`relationship` carry. -/
def Kind.name : Kind → String
  | .node => "node" | .relationship => "relationship" | .label => "label"
  | .relType => "relationship type" | .attribute => "attribute"

/-- `Display` of the two internal-fault variants (`id_space.rs`). -/
def IdSpaceErr.display : IdSpaceErr → String
  | .inconsistent l r b eb t ex =>
    s!"the id space contradicts itself: {l} live + {r} free puts the boundary at {b}, but a batch opened at {eb} having taken {t} puts it at {ex}"
  | .alreadyTaken id => s!"{id} was already taken by this batch"
  | _ => ""

/-- A refusal that is a claim about the buffer (a divergence), as opposed to the
replica's own id space being at fault. -/
def IdSpaceErr.divergence : IdSpaceErr → Bool
  | .inconsistent .. | .alreadyTaken _ => false
  | _ => true

-- RUST graph/src/effects/v3/apply.rs `id_space_error_map` [PROVEN] ApplyHelpers.idSpaceErrorMap: idSpaceErrorMap_injective (divergences), idSpaceErrorMap_internal (Inconsistent/AlreadyTaken -> Graph), idSpaceErrorMap_divergence_not_graph
/-- `id_space_error_map`. -/
def idSpaceErrorMap (k : Kind) : IdSpaceErr → AErr
  | .alreadyLive id eb => .alreadyLive k id eb
  | .alreadyRecycled id => .notLive k id "it is already in the recycle bin"
  | .neverCreated id => .notLive k id "it was never allocated here"
  | .hole eb hi c => .idsHaveAHole k eb hi c
  | .idOutOfRange id => .idPastEnd k id
  | e@(.inconsistent ..) | e@(.alreadyTaken _) => .graph (k.name ++ " " ++ e.display)

/-- Every divergence refusal keeps its kind and the ids it names, and distinct
divergences stay distinct (the mapping is injective on them). -/
theorem idSpaceErrorMap_injective (k : Kind) (a b : IdSpaceErr) (ha : a.divergence) (hb : b.divergence)
    (h : idSpaceErrorMap k a = idSpaceErrorMap k b) : a = b := by
  cases a <;> cases b <;> simp_all [idSpaceErrorMap, IdSpaceErr.divergence]

/-- The two internal faults are rendered as `ApplyError::Graph("{kind} {e}")`,
never as a divergence. -/
theorem idSpaceErrorMap_internal (k : Kind) (e : IdSpaceErr) (he : e.divergence = false) :
    idSpaceErrorMap k e = .graph (k.name ++ " " ++ e.display) := by
  cases e <;> simp_all [idSpaceErrorMap, IdSpaceErr.divergence]

theorem idSpaceErrorMap_divergence_not_graph (k : Kind) (e : IdSpaceErr) (he : e.divergence) (s : String) :
    idSpaceErrorMap k e ≠ .graph s := by
  cases e <;> simp_all [idSpaceErrorMap, IdSpaceErr.divergence]

/-- `NodeOpError` (`graph.rs`, #2846: the id-space arm carries its `kind`;
#3022: `DanglingRelationship`; #3967: `TooManyRelationshipTypes`) and
`impl From<NodeOpError> for ApplyError`. -/
inductive NodeOpErr | graph (s : String) | idSpace (k : Kind) (e : IdSpaceErr)
  | danglingRelationship (id : Nat) | tooManyRelationshipTypes (name : String) (max : Nat)
/-- `TooManyRelationshipTypes`'s `Display` (`#[error(..)]`, graph.rs). -/
def tooManyRelTypesMsg (name : String) (max : Nat) : String :=
  "cannot create a relationship of type '" ++ name ++ "': a graph supports at most " ++
    toString max ++ " relationship types with relationships"
def fromNodeOp : NodeOpErr → AErr
  | .graph s => .graph s
  | .idSpace k e => idSpaceErrorMap k e
  | .danglingRelationship id => .danglingRelationship id
  | .tooManyRelationshipTypes n m => .graph (tooManyRelTypesMsg n m)
theorem fromNodeOp_spec (k : Kind) (s : String) (e : IdSpaceErr) (id : Nat) :
    fromNodeOp (.graph s) = .graph s ∧ fromNodeOp (.idSpace k e) = idSpaceErrorMap k e ∧
    fromNodeOp (.danglingRelationship id) = .danglingRelationship id := ⟨rfl, rfl, rfl⟩

/-- #3967: a type-limit refusal surfaces as `ApplyError::Graph` with the graph's own words
(`e.to_string()`), never as an id-space divergence. -/
theorem fromNodeOp_tooMany (n : String) (m : Nat) :
    fromNodeOp (.tooManyRelationshipTypes n m) = .graph (tooManyRelTypesMsg n m) := rfl

/-- `Graph::validate` (`graph.rs`) = `verify_id_batches()?` (the node space,
then the relationship space, each refusal wrapped with its kind), then — since
#3022 — `verify_created_relationships()` (`graph.rs`), abstracted here as
the lowest relationship the batch created whose endpoints are not both live
(proved against the Rust in `proofs/graph_queries`, `verifyCreatedRels_spec`). -/
def validateG {G} (verifyN verifyE : G → Except IdSpaceErr Unit) (dangling : G → Option Nat) (g : G) :
    Except NodeOpErr Unit :=
  match verifyN g with
  | .error e => .error (.idSpace .node e)
  | .ok () => match verifyE g with
    | .error e => .error (.idSpace .relationship e)
    | .ok () => match dangling g with
      | some id => .error (.danglingRelationship id)
      | none => .ok ()

theorem validateG_ok {G} (verifyN verifyE : G → Except IdSpaceErr Unit) (dangling : G → Option Nat)
    (g : G) :
    validateG verifyN verifyE dangling g = .ok () ↔
      verifyN g = .ok () ∧ verifyE g = .ok () ∧ dangling g = none := by
  unfold validateG
  cases verifyN g <;> simp
  cases verifyE g <;> simp
  cases dangling g <;> simp

-- RUST graph/src/effects/v3/apply.rs `require_live` [PROVEN] ApplyHelpers.requireLive: requireLive_ok, requireLive_notLive; Liveness.needLive: needLive_ok (#3022)
/-- `require_live` (#3022): `refuse_not_live` on the kind's id space,
refusals through `id_space_error_map`. `refuse` is `IdSpace::refuse_not_live`,
which accepts exactly the live ids (`proofs/id_space`, `refuseNotLive_live`) and
refuses only with `AlreadyRecycled`/`NeverCreated` (`refuseNotLive_err`). -/
def requireLive {S} (refuse : S → Except IdSpaceErr Unit) (k : Kind) (ids : S) : Except AErr Unit :=
  match refuse ids with
  | .error e => .error (idSpaceErrorMap k e)
  | .ok () => .ok ()

theorem requireLive_ok {S} (refuse : S → Except IdSpaceErr Unit) (k : Kind) (ids : S) :
    requireLive refuse k ids = .ok () ↔ refuse ids = .ok () := by
  unfold requireLive; cases refuse ids <;> simp

/-- Whatever `refuse_not_live` can refuse with, `require_live` reports it as
`ApplyError::NotLive` of the right kind, naming the same id. -/
theorem requireLive_notLive {S} (refuse : S → Except IdSpaceErr Unit) (k : Kind) (ids : S)
    (e : IdSpaceErr) (h : refuse ids = .error e)
    (he : (∃ id, e = .alreadyRecycled id) ∨ ∃ id, e = .neverCreated id) :
    ∃ id r, requireLive refuse k ids = .error (.notLive k id r) ∧
      (e = .alreadyRecycled id ∨ e = .neverCreated id) := by
  unfold requireLive; rw [h]
  rcases he with ⟨id, rfl⟩ | ⟨id, rfl⟩
  · exact ⟨id, _, rfl, .inl rfl⟩
  · exact ⟨id, _, rfl, .inr rfl⟩

/-! ### Name ↔ id checks -/

/-- `verify_id`. -/
def verifyId (k : Kind) (name : Name) (expected assigned : Nat) (local_ : Option Name) : Except AErr Unit :=
  if assigned = expected then .ok () else .error (.idMismatch k name expected assigned local_)

theorem verifyId_ok (k name e a l) : verifyId k name e a l = .ok () ↔ a = e := by
  unfold verifyId; split <;> simp_all

/-- `resolved`. -/
def resolved (k : Kind) (name : Name) (id : Nat) (local_ : Option Name) : Except AErr Unit :=
  match local_ with
  | some l => if l = name then .ok () else .error (.nameMismatch k name id l)
  | none => .error (.unresolved k name id)

theorem resolved_ok (k name id l) : resolved k name id l = .ok () ↔ l = some name := by
  unfold resolved; split <;> (try split) <;> simp_all

/-- `verify_schema`: the replica's own dictionary must hold `name` at `id`. -/
def verifySchema (labels types : List Name) (node : Bool) (id : Nat) (name : Name) : Except AErr Unit :=
  if node then resolved .label name id labels[id]? else resolved .relType name id types[id]?

/-- `verify_attribute`. -/
def verifyAttribute (attrs : List Name) (id : Nat) (name : Name) : Except AErr Unit :=
  resolved .attribute name id attrs[id]?

theorem verifySchema_ok (labels types node id name) :
    verifySchema labels types node id name = .ok () ↔ (if node then labels else types)[id]? = some name := by
  unfold verifySchema; cases node <;> simp [resolved_ok]

theorem verifyAttribute_ok (attrs id name) : verifyAttribute attrs id name = .ok () ↔ attrs[id]? = some name :=
  resolved_ok _ _ _ _

/-- `get_label_id_mut` / `get_type_id_mut` / `add_node_attribute_name`:
get-or-create (append-only, id = index). -/
def intern (dict : List Name) (n : Name) : Nat × List Name :=
  match idxOf dict n with
  | some i => (i, dict)
  | none => (dict.length, dict ++ [n])

/-- `apply_add_schema`: intern, then compare the assigned id with the
record's. The dictionary is updated *before* the check (as in the Rust); a
refusal fails the whole payload, so that write never survives. -/
def applyAddSchema (dict : List Name) (id : Nat) (name : Name) (k : Kind) : List Name × Except AErr Unit :=
  let (assigned, dict') := intern dict name
  (dict', verifyId k name id assigned dict[id]?)

/-- It agrees with the replication proof's `applyAddName`. -/
theorem applyAddSchema_eq_applyAddName (dict : List Name) (id : Nat) (name : Name) (k : Kind) :
    (match applyAddSchema dict id name k with
     | (d, .ok ()) => some d
     | (_, .error _) => none) = applyAddName dict id name := by
  unfold applyAddSchema intern applyAddName verifyId
  cases h : idxOf dict name with
  | some i => by_cases hi : i = id <;> simp [hi]
  | none => by_cases hl : dict.length = id <;> simp [hl]

/-! ### Id bounds -/

/-- `resolve_type`. -/
def resolveType (types : List Name) (rid : Nat) : Except AErr Name :=
  match types[rid]? with | some t => .ok t | none => .error (.idOutOfRange .relType rid)
/-- `checked_type_id`. -/
def checkedTypeId (types : List Name) (rid : Nat) : Except AErr Nat :=
  match resolveType types rid with | .ok _ => .ok rid | .error e => .error e

theorem checkedTypeId_ok (types rid) : checkedTypeId types rid = .ok rid ↔ rid < types.length := by
  unfold checkedTypeId resolveType
  cases h : types[rid]? with
  | none => simp; exact List.getElem?_eq_none_iff.mp h
  | some t => simp; exact (List.getElem?_eq_some_iff.mp h).1

/-- `checked_label_ids`: every label id below the dictionary size, else
the first offender. -/
def checkedLabelIds (bound : Nat) : List Nat → Except AErr (List Nat)
  | [] => .ok []
  | l :: ls => if l ≥ bound then .error (.idOutOfRange .label l) else
    match checkedLabelIds bound ls with | .ok r => .ok (l :: r) | .error e => .error e

theorem checkedLabelIds_ok (bound : Nat) : ∀ ls, checkedLabelIds bound ls = .ok ls ↔ ∀ l ∈ ls, l < bound := by
  intro ls; induction ls with
  | nil => simp [checkedLabelIds]
  | cons l ls ih =>
    unfold checkedLabelIds
    by_cases h : l ≥ bound
    · simp only [h, ite_true]
      constructor
      · intro e; cases e
      · intro hall; have := hall l (by simp); omega
    · simp only [h, ite_false]
      cases hr : checkedLabelIds bound ls with
      | error e =>
        constructor
        · intro e'; cases e'
        · intro hall; rw [hr] at ih
          have := ih.mpr (fun x hx => hall x (by simp [hx])); cases this
      | ok r =>
        rw [hr] at ih
        constructor
        · intro e; simp only [Except.ok.injEq, List.cons.injEq, true_and] at e; subst e
          intro x hx; rcases List.mem_cons.mp hx with rfl | hx
          · omega
          · exact ih.mp rfl x hx
        · intro hall
          have := ih.mpr (fun x hx => hall x (by simp [hx]))
          simp only [Except.ok.injEq] at this; subst this; rfl

/-- `check_attr_shape`: in range, strictly ascending, `rows = ids × width`. -/
def firstNotAsc : List Nat → Option (Nat × Nat)
  | a :: b :: t => if a ≥ b then some (a, b) else firstNotAsc (b :: t)
  | _ => none

def checkAttrShape (bound nIds : Nat) (attrIds : List Nat) (nRows : Nat) : Except AErr Unit :=
  match attrIds.find? (· ≥ bound) with
  | some a => .error (.idOutOfRange .attribute a)
  | none => match firstNotAsc attrIds with
    | some (a, b) => .error (.attrIdsNotAscending a b)
    | none => if nRows ≠ nIds * attrIds.length then .error (.shapeMismatch nIds attrIds.length nRows) else .ok ()

theorem firstNotAsc_none : ∀ l : List Nat, firstNotAsc l = none ↔ l.Pairwise (· < ·) := by
  intro l
  induction l with
  | nil => simp [firstNotAsc]
  | cons a t ih =>
    cases t with
    | nil => simp [firstNotAsc]
    | cons b t =>
      simp only [firstNotAsc]
      by_cases h : a ≥ b
      · simp only [h, ite_true, reduceCtorEq, false_iff]
        intro hp; have := List.rel_of_pairwise_cons hp (List.mem_cons_self); omega
      · simp only [h, ite_false, ih]
        constructor
        · intro hp
          refine List.Pairwise.cons ?_ hp
          intro x hx
          rcases List.mem_cons.mp hx with rfl | hx
          · omega
          · have := List.rel_of_pairwise_cons hp hx; omega
        · intro hp; exact hp.of_cons

/-- **`check_attr_shape` accepts exactly** in-range, strictly ascending attribute
ids and a rows block of `ids × width` values. -/
theorem checkAttrShape_ok (bound n attrIds nRows) :
    checkAttrShape bound n attrIds nRows = .ok () ↔
      ((∀ a ∈ attrIds, a < bound) ∧ attrIds.Pairwise (· < ·) ∧ nRows = n * attrIds.length) := by
  unfold checkAttrShape
  cases hf : attrIds.find? (· ≥ bound) with
  | some a =>
    simp only [reduceCtorEq, false_iff, not_and]
    intro hall; have := List.find?_some hf; have := hall a (List.mem_of_find?_eq_some hf); simp at *; omega
  | none =>
    have hall : ∀ a ∈ attrIds, a < bound := by
      intro a ha; have := List.find?_eq_none.mp hf a ha; simp at this; omega
    cases hn : firstNotAsc attrIds with
    | some p =>
      obtain ⟨a, b⟩ := p
      simp only [reduceCtorEq, false_iff, not_and]
      intro _ hp; rw [(firstNotAsc_none _).mpr hp] at hn; cases hn
    | none =>
      have hp := (firstNotAsc_none _).mp hn
      simp only
      by_cases hr : nRows ≠ n * attrIds.length
      · rw [ite_eq_left hr]; simp only [reduceCtorEq, false_iff, not_and]; intro _ _ h; exact hr h
      · rw [ite_eq_right hr]; simp only [true_iff]; exact ⟨hall, hp, by omega⟩

/-- `attr_map`: check, then `id ↦ [(attr_id, rows[row*w + col])]`.
`FxHashMap::insert` keeps the last write for a repeated id. -/
def attrMap {V} [Inhabited V] (bound : Nat) (ids attrIds : List Nat) (rows : List V) : Except AErr (List (Nat × List (Nat × V))) :=
  match checkAttrShape bound ids.length attrIds rows.length with
  | .error e => .error e
  | .ok () => .ok ((ids.zipIdx).map fun (id, r) =>
      (id, attrIds.zipIdx.map fun (a, c) => (a, rows[r * attrIds.length + c]!)))

theorem map_fst_pair {β} (f : Nat × Nat → β) : ∀ (l : List Nat) (n : Nat),
    ((l.zipIdx n).map (fun x => (x.1, f x))).map (·.1) = l := by
  intro l; induction l with
  | nil => intro n; rfl
  | cons a t ih => intro n; simp [List.zipIdx_cons, ih]

/-- Row `r` of the map belongs to the `r`-th id and holds exactly that row's slice. -/
theorem attrMap_row {V} [Inhabited V] (bound : Nat) (ids attrIds : List Nat) (rows : List V) (m)
    (h : attrMap bound ids attrIds rows = .ok m) :
    m.map (·.1) = ids ∧ ∀ r (hr : r < m.length),
      (m[r].2).map (·.2) = (rows.drop (r * attrIds.length)).take attrIds.length := by
  unfold attrMap at h
  split at h
  · cases h
  · rename_i hok
    have hs := (checkAttrShape_ok _ _ _ _).mp hok
    cases h
    refine ⟨map_fst_pair _ _ _, fun r hr => ?_⟩
    simp only [List.getElem_map, List.getElem_zipIdx, List.map_map]
    simp at hr
    apply List.ext_getElem
    · simp; have := hs.2.2; rw [Nat.mul_comm] at this
      have : (r + 1) * attrIds.length ≤ rows.length := by rw [hs.2.2]; exact Nat.mul_le_mul_right _ hr
      rw [Nat.min_eq_left (by rw [Nat.add_mul] at this; omega)]
    · intro c h1 h2
      simp only [List.getElem_map, List.getElem_zipIdx, Function.comp, List.getElem_take, List.getElem_drop]
      simp at h1
      have : r * attrIds.length + c < rows.length := by
        rw [hs.2.2]; have := Nat.mul_le_mul_right attrIds.length (show r + 1 ≤ ids.length by omega)
        rw [Nat.add_mul] at this; omega
      simp only [Nat.zero_add]; rw [getElem!_pos rows (r * attrIds.length + c) this]

/-! ### Index plumbing -/

inductive IdxType | range | fulltext | vector deriving DecidableEq, Repr

/-- `index_options`. -/
def indexOptions {T Vo} (t : IdxType) (text : T) (vec : Option Vo) : Option (Sum T Vo) :=
  match t with
  | .vector => vec.map .inr
  | .fulltext => some (.inl text)
  | .range => none

theorem indexOptions_spec {T Vo} (text : T) (vec : Option Vo) :
    indexOptions .range text vec = none ∧ indexOptions .fulltext text vec = some (.inl text) ∧
    indexOptions .vector text vec = vec.map .inr := ⟨rfl, rfl, rfl⟩

/-- `single_index_label`: exactly one schema. -/
def singleIndexLabel (schemas : List (Nat × Name)) : Except AErr Name :=
  match schemas with
  | [s] => .ok s.2
  | ss => .error (.multiSchema ss.length)

theorem singleIndexLabel_ok (schemas : List (Nat × Name)) (n : Name) :
    singleIndexLabel schemas = .ok n ↔ ∃ id, schemas = [(id, n)] := by
  unfold singleIndexLabel
  split
  · rename_i s; simp; constructor
    · rintro rfl; exact ⟨s.1, rfl⟩
    · rintro ⟨id, rfl⟩; rfl
  · rename_i h; simp; intro id he; exact h _ he

/-! ### `apply_effects` -/

-- RUST graph/src/effects/v3/apply.rs `apply_effects` [PROVEN] ApplyHelpers.applyEffects (records then g.validate() then g.commit_index_docs, #2846/#3307): applyEffects_ok, applyEffects_validate_refused, validateG_ok (verify_id_batches then verify_created_relationships, #3022) (BUG W2-effects-4: not atomic for CREATE_INDEX, still present at 2c874022a, live repro); #4133 = apply_effects_with(true): applyEffects_eq_with_shared; the dangling relationship `validate` names is the lowest id (Liveness.danglingRel, dangling_names_lowest)
/-- Open, apply every record in order threading the `IndexDocs` (stop at the
first refusal), `g.validate()?` (the batch `Graph::new_version` opened: both id
spaces verified, refusals through `From<NodeOpError>`), then commit the index
docs. Graph steps are parameters. Since #2846 the batch lives on the graph
rather than in a local `BufferOps`. Since #3307 `D` is the whole `IndexDocs` (the
graph's write methods fill the part they produce, including the native index's
staged `native`) and `commit` is `g.commit_index_docs(&mut docs)` (`Graph::commit_index_docs`, graph.rs,
`GQ.commitIndexDocs` in proofs/graph_queries): native apply, then the RediSearch node
and edge documents. Since #4324 it may fail (an index that cannot take the changes, a bug),
as `ApplyError::Graph`. -/
def applyEffects {G R D} (openP : Except AErr (List R)) (applyRec : G → D → R → Except AErr (G × D))
    (validate : G → Except NodeOpErr Unit) (commit : G → D → Except AErr G) (g : G) (d : D) :
    Except AErr G :=
  match openP with
  | .error e => .error e
  | .ok recs =>
    match recs.foldlM (fun (st : G × D) r => applyRec st.1 st.2 r) (g, d) with
    | .error e => .error e
    | .ok (g', d') =>
      match validate g' with
      | .error e => .error (fromNodeOp e)
      | .ok () => commit g' d'

/-- **`apply_effects` succeeds only if every record applied and the graph
validated**, and then the result is the committed state after all records. -/
theorem applyEffects_ok {G R D} (openP applyRec validate commit) (g : G) (d : D) (g'' : G)
    (h : applyEffects (R := R) openP applyRec validate commit g d = .ok g'') :
    ∃ recs g' d', openP = .ok recs ∧ recs.foldlM (fun (st : G × D) r => applyRec st.1 st.2 r) (g, d) = .ok (g', d') ∧
      validate g' = .ok () ∧ commit g' d' = .ok g'' := by
  unfold applyEffects at h
  cases ho : openP with
  | error e => rw [ho] at h; cases h
  | ok recs =>
    rw [ho] at h; simp only at h
    cases hf : recs.foldlM (fun (st : G × D) r => applyRec st.1 st.2 r) (g, d) with
    | error e => rw [hf] at h; cases h
    | ok p =>
      obtain ⟨g', d'⟩ := p
      rw [hf] at h; simp only at h
      cases h1 : validate g' with
      | error e => rw [h1] at h; cases h
      | ok u => cases u; rw [h1] at h; exact ⟨recs, g', d', rfl, hf, h1, h⟩

/-- A buffer whose records all apply but which leaves an impossible id space is
refused with the id space's own refusal, kind attached. -/
theorem applyEffects_validate_refused {G R D} (openP applyRec commit) (verifyN verifyE : G → Except IdSpaceErr Unit)
    (dangling : G → Option Nat)
    (g : G) (d : D) (recs : List R) (g' : G) (d' : D) (e : NodeOpErr)
    (ho : openP = .ok recs) (hf : recs.foldlM (fun (st : G × D) r => applyRec st.1 st.2 r) (g, d) = .ok (g', d'))
    (hv : validateG verifyN verifyE dangling g' = .error e) :
    applyEffects openP applyRec (validateG verifyN verifyE dangling) commit g d = .error (fromNodeOp e) := by
  simp [applyEffects, ho, hf, hv]

/-! ### `apply_effects_with`, `apply_effects_beside_readers`, `changes_shared_state` -/

/-- A record's variant, as `changes_shared_state` reads it. -/
inductive RecTag where
  | createIndex | dropIndex | createConstraint | dropConstraint | other
deriving DecidableEq, Repr

-- RUST graph/src/effects/v3/apply.rs `changes_shared_state` [PROVEN] ApplyHelpers.changesSharedState (schema, index, constraint records): changesSharedState_spec
/-- `changes_shared_state`: the index and constraint records. -/
def changesSharedState : RecTag → Bool
  | .createIndex | .dropIndex | .createConstraint | .dropConstraint => true
  | .other => false

theorem changesSharedState_spec (t : RecTag) :
    changesSharedState t = true ↔
      t = .createIndex ∨ t = .dropIndex ∨ t = .createConstraint ∨ t = .dropConstraint := by
  cases t <;> simp [changesSharedState]

/-- One step of `apply_effects_with`'s loop: unless `shared`, a record that changes shared
state is refused with `NeedsWriteLock` before `apply_record` runs. -/
def stepWith {G R D} (shared : Bool) (isShared : R → Bool) (applyRec : G → D → R → Except AErr (G × D))
    (st : G × D) (r : R) : Except AErr (G × D) :=
  if !shared && isShared r then .error .needsWriteLock else applyRec st.1 st.2 r

-- RUST graph/src/effects/v3/apply.rs `apply_effects_with` [PROVEN] ApplyHelpers.applyEffectsWith/stepWith: applyEffectsWith_true, foldlM_stepWith_noShared, applyEffects_eq_with_shared; #4324 commit_index_docs may fail: applyEffectsWith_commit_refused
/-- `apply_effects_with`: `applyEffects` with the `shared` check in the record loop. -/
def applyEffectsWith {G R D} (shared : Bool) (isShared : R → Bool) (openP : Except AErr (List R))
    (applyRec : G → D → R → Except AErr (G × D))
    (validate : G → Except NodeOpErr Unit) (commit : G → D → Except AErr G) (g : G) (d : D) :
    Except AErr G :=
  applyEffects openP (fun g d r => stepWith shared isShared applyRec (g, d) r) validate commit g d

-- RUST graph/src/effects/v3/apply.rs `apply_effects_beside_readers` [PROVEN] ApplyHelpers.applyEffectsBesideReaders (#4133: NeedsWriteLock before the first record that changes shared state): besideReaders_eq_of_noShared, besideReaders_ok_noShared, besideReaders_refuses_at_shared
/-- `apply_effects_beside_readers`. -/
def applyEffectsBesideReaders {G R D} (isShared : R → Bool) (openP : Except AErr (List R))
    (applyRec : G → D → R → Except AErr (G × D))
    (validate : G → Except NodeOpErr Unit) (commit : G → D → Except AErr G) (g : G) (d : D) : Except AErr G :=
  applyEffectsWith false isShared openP applyRec validate commit g d

/-- **`apply_effects` is `apply_effects_with(.., true)`, the old model unchanged.** -/
theorem applyEffects_eq_with_shared {G R D} (isShared : R → Bool) (openP : Except AErr (List R))
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g : G) (d : D) :
    applyEffects openP applyRec validate commit g d =
      applyEffectsWith true isShared openP applyRec validate commit g d := by
  simp [applyEffectsWith, stepWith]

/-- #4324: a buffer whose records apply and validate, but whose index changes no index can take, is
    refused with that error (`commit_index_docs(..).map_err(ApplyError::Graph)`), whatever `shared`. -/
theorem applyEffectsWith_commit_refused {G R D} (shared : Bool) (isShared : R → Bool) (recs : List R)
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g g' : G) (d d' : D) (e : AErr)
    (hf : recs.foldlM (fun (st : G × D) r => stepWith shared isShared applyRec st r) (g, d) = .ok (g', d'))
    (hv : validate g' = .ok ()) (hc : commit g' d' = .error e) :
    applyEffectsWith shared isShared (.ok recs) applyRec validate commit g d = .error e := by
  simp only [applyEffectsWith, applyEffects, hf, hv, hc]

theorem foldlM_stepWith_noShared {G R D} (isShared : R → Bool) (applyRec : G → D → R → Except AErr (G × D)) :
    ∀ (recs : List R) (st : G × D), (∀ r ∈ recs, isShared r = false) →
      recs.foldlM (fun (st : G × D) r => stepWith false isShared applyRec st r) st =
        recs.foldlM (fun (st : G × D) r => applyRec st.1 st.2 r) st
  | [], _, _ => rfl
  | r :: rs, st, h => by
    have hr : isShared r = false := h r (by simp)
    simp only [List.foldlM_cons, stepWith, hr, Bool.and_false, Bool.false_eq_true, if_false]
    cases applyRec st.1 st.2 r with
    | error e => rfl
    | ok st' => exact foldlM_stepWith_noShared isShared applyRec rs st' (fun x hx => h x (by simp [hx]))

/-- **Beside the readers, a buffer with no index or constraint record applies exactly as
under the lock.** -/
theorem besideReaders_eq_of_noShared {G R D} (isShared : R → Bool) (recs : List R)
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g : G) (d : D) (h : ∀ r ∈ recs, isShared r = false) :
    applyEffectsBesideReaders isShared (.ok recs) applyRec validate commit g d =
      applyEffects (.ok recs) applyRec validate commit g d := by
  simp only [applyEffectsBesideReaders, applyEffectsWith, applyEffects]
  rw [foldlM_stepWith_noShared isShared applyRec recs (g, d) h]

/-- **Beside the readers, a buffer that holds an index or constraint record never succeeds**:
its first such record is refused with `NeedsWriteLock`, or an earlier one refused first. -/
theorem besideReaders_ok_noShared {G R D} (isShared : R → Bool) (recs : List R)
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g g' : G) (d : D)
    (h : applyEffectsBesideReaders isShared (.ok recs) applyRec validate commit g d = .ok g') :
    ∀ r ∈ recs, isShared r = false := by
  unfold applyEffectsBesideReaders applyEffectsWith at h
  obtain ⟨recs', g1, d1, ho, hf, -, -⟩ := applyEffects_ok _ _ _ _ _ _ _ h
  injection ho with ho; subst ho
  suffices ∀ (rs : List R) (st st' : G × D),
      rs.foldlM (fun (st : G × D) r => stepWith false isShared applyRec st r) st = .ok st' →
      ∀ r ∈ rs, isShared r = false from this recs _ _ hf
  intro rs
  induction rs with
  | nil => intro _ _ _ r hr; cases hr
  | cons x xs ih =>
    intro st st' hx r hr
    simp only [List.foldlM_cons] at hx
    cases hs : stepWith false isShared applyRec st x with
    | error e => rw [hs] at hx; cases hx
    | ok st1 =>
      rw [hs] at hx
      rcases List.mem_cons.mp hr with rfl | hr'
      · cases hc : isShared r
        · rfl
        · simp [stepWith, hc] at hs
      · exact ih st1 st' hx r hr'

/-- **The refusal comes before the record applies**: when the records before a shared one
applied to `st`, the loop stops there with `NeedsWriteLock`; `apply_record` never sees it. -/
theorem besideReaders_refuses_at_shared {G R D} (isShared : R → Bool) (pre post : List R) (r : R)
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g : G) (d : D) (st : G × D) (hr : isShared r = true)
    (hpre : pre.foldlM (fun (st : G × D) r => stepWith false isShared applyRec st r) (g, d) = .ok st) :
    applyEffectsBesideReaders isShared (.ok (pre ++ r :: post)) applyRec validate commit g d =
      .error .needsWriteLock := by
  simp only [applyEffectsBesideReaders, applyEffectsWith, applyEffects]
  rw [List.foldlM_append, hpre]
  simp [List.foldlM_cons, stepWith, hr, bind, Except.bind]

/-- **Under the lock (`shared`), nothing is refused with `NeedsWriteLock` that the old
`apply_effects` would not refuse the same way.** -/
theorem applyEffectsWith_true {G R D} (isShared : R → Bool) (openP : Except AErr (List R))
    (applyRec : G → D → R → Except AErr (G × D)) (validate : G → Except NodeOpErr Unit)
    (commit : G → D → Except AErr G) (g : G) (d : D) :
    applyEffectsWith true isShared openP applyRec validate commit g d =
      applyEffects openP applyRec validate commit g d :=
  (applyEffects_eq_with_shared isShared openP applyRec validate commit g d).symm

end FalkorEA
