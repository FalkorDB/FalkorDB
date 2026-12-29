import FalkorIndexLayer.IndexM
import FalkorIndexLayer.Proofs
/-
# `Indexer` (`graph/src/index/indexer.rs`, #3680)

This version's `Arc<HashMap<label, Arc<Index>>>` is `map : AMap Idx`; schema changes
(`&mut self`) replace it, so a version is a value. The `Shared` part every version of one
indexer has (`write_lock`, `cancelled`, the graph slot) is `lock`, `cancelled`, `graph`.
FFI results are parameters, as in `IndexM`.
-/
namespace IndexLayer.Meta

inductive IdxOptions
  | text (o : TextOpts)
  | vector (v : VecOpts)

/-- `IndexOptions::language` / `stopwords` / `field_options` / `vector_options`
(`indexer.rs`). -/
def IdxOptions.language : IdxOptions → Option String
  | .text o => o.language | .vector _ => none
def IdxOptions.stopwords : IdxOptions → Option (List String)
  | .text o => o.stopwords | .vector _ => none
def IdxOptions.fieldOptions : IdxOptions → Option TextOpts
  | .text o => if o.weight.isSome || o.nostem.isSome || o.phonetic.isSome
               then some { weight := o.weight, nostem := o.nostem, phonetic := o.phonetic } else none
  | .vector _ => none
def IdxOptions.vectorOptions : IdxOptions → Option VecOpts
  | .vector v => some v | .text _ => none

-- RUST graph/src/index/indexer.rs `IndexOptions::language` [PROVEN] Meta.IdxOptions.spec
-- RUST graph/src/index/indexer.rs `IndexOptions::stopwords` [PROVEN] Meta.IdxOptions.spec
-- RUST graph/src/index/indexer.rs `IndexOptions::field_options` [PROVEN] Meta.IdxOptions.spec
-- RUST graph/src/index/indexer.rs `IndexOptions::vector_options` [PROVEN] Meta.IdxOptions.spec
theorem IdxOptions.spec (o : TextOpts) (v : VecOpts) :
    (IdxOptions.text o).language = o.language ∧ (IdxOptions.text o).stopwords = o.stopwords ∧
    (IdxOptions.vector v).language = none ∧ (IdxOptions.vector v).stopwords = none ∧
    (IdxOptions.vector v).fieldOptions = none ∧ (IdxOptions.vector v).vectorOptions = some v ∧
    (IdxOptions.text o).vectorOptions = none ∧
    ((IdxOptions.text o).fieldOptions.isSome ↔ (o.weight.isSome ∨ o.nostem.isSome ∨ o.phonetic.isSome)) ∧
    ∀ fo, (IdxOptions.text o).fieldOptions = some fo →
      fo.weight = o.weight ∧ fo.nostem = o.nostem ∧ fo.phonetic = o.phonetic ∧ fo.language = none := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · simp only [IdxOptions.fieldOptions]; split <;> simp_all [or_assoc]
  · intro fo h; simp only [IdxOptions.fieldOptions] at h; split at h <;> cases h; simp

/-- `PopulationTicket` (`indexer.rs`). -/
structure Ticket where
  label : String
  gen : Nat
def Ticket.generationId (t : Ticket) : Nat := t.gen
def Ticket.labelOf (t : Ticket) : String := t.label
-- RUST graph/src/index/indexer.rs `PopulationTicket::generation_id` [PROVEN] Meta.Ticket.accessors
-- RUST graph/src/index/indexer.rs `PopulationTicket::label` [PROVEN] Meta.Ticket.accessors
theorem Ticket.accessors (l : String) (g : Nat) :
    (Ticket.mk l g).generationId = g ∧ (Ticket.mk l g).labelOf = l := ⟨rfl, rfl⟩

-- RUST graph/src/index/indexer.rs `<Indexer as Clone>::clone` [PROVEN] Meta.Ixr is a value: a fork is the same Ixr; changesSince_same (a clone publishes no change)
structure Ixr where
  map : AMap Idx
  cancelled : Bool
  graph : Option Nat
  lock : Nat

/-- Environment of nondeterministic / FFI choices for one call. -/
structure Env where
  langOk : String → Bool
  tieredOk : Bool
  fresh : Nat        -- new RS spec handle
  freshId : Nat      -- `NEXT_INDEX_ID` for `Index::default`
  bumpTo : Nat       -- `NEXT_INDEX_ID` for `recreate_index`'s `bump_id`
  regenTo : Nat      -- `NEXT_INDEX_ID` for `fork_for_ddl`'s `bump_id`
  lower : String → String

namespace Ixr

def hasIndices (I : Ixr) : Bool := !I.map.isEmpty
def memoryUsage (I : Ixr) (mem : Nat → Nat) : Nat := (I.map.map (·.2.memoryUsage mem)).sum

def fieldName (t : IType) (a : String) : String :=
  match t with | .range => "range:" ++ a | .fulltext => a | .vector => "vector:" ++ a

/-- The field built for one attribute (`indexer.rs`). -/
def mkField (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) (a : String) : Field :=
  match vo with | some v => Field.newVec (fieldName t a) t v | none => Field.new (fieldName t a) t fo

/-- The attribute loop of `create_index` (`indexer.rs`). -/
def addAttrs (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) :
    Idx → AMap (List Field) → List String → Except String (Idx × AMap (List Field))
  | x, nf, [] => .ok (x, nf)
  | x, nf, a :: as =>
    let n := fieldName t a
    if Idx.hasNul n then .error "nul" else
    let f := mkField t fo vo a
    let nf' := nf.upd a ((nf.get a).getD [] ++ [f])
    let x' := if x.containsField a then x.addFieldToExisting a f else x.insertField a f
    addAttrs t fo vo x' nf' as

/-- The validation loop (`indexer.rs`). -/
def validate (existing : Option Idx) (t : IType) : List String → List String → Except String Unit
  | _, [] => .ok ()
  | seen, a :: as =>
    if a ∈ seen then .error s!"Attribute '{a}' is duplicated in the same request"
    else if existing.any (·.hasFieldWithType a t) then .error s!"Attribute '{a}' is already indexed"
    else validate existing t (seen ++ [a]) as

def optParts (lower : String → String) (opts : Option IdxOptions) :
    Option String × Option (List String) × Option TextOpts × Option VecOpts :=
  match opts with
  | some (.text o) => (o.language, o.stopwords.map (·.map lower), some o, none)
  | some (.vector v) => (none, none, none, some v)
  | none => (none, none, none, none)

/-- The pre-validation of `create_index` (`indexer.rs`). -/
def preCheck (existing : Option Idx) (t : IType) (label : String)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts) : Except String Unit :=
  if existing.any (·.hasFulltextField) && p.1.isSome then
    .error s!"Can not override index configuration: Language is already set for label '{label}'"
  else if existing.any (·.hasFulltextField) && p.2.1.isSome then
    .error s!"Can not override index configuration: Stopwords are already set for label '{label}'"
  else if p.2.2.1.isSome && t != .fulltext then .error "Text index options are only valid for fulltext indexes"
  else .ok ()

/-- `fulltext_after` (`indexer.rs`): the label's fulltext fields once a statement adding `n`
fields of type `t` has run. -/
def ftAfter (existing : Option Idx) (t : IType) (n : Nat) : Nat :=
  (existing.map (·.fulltextFieldCount)).getD 0 + (if t = .fulltext then n else 0)

/-- `share_spec` (`indexer.rs`): the entry has a spec and the statement is a Range
index, or only adds non-vector fields with no language or stopwords (whether or not it owes
its population) and leaves the label within the spec's fulltext fields: at most 32, or a
spec created wide (#4254). -/
def shareSpec (existing : Option Idx) (t : IType)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts) (n : Nat) : Bool :=
  existing.any (·.hasRsIndex) && (t == .range || (t != .vector && p.1.isNone && p.2.1.isNone &&
    (decide (ftAfter existing t n ≤ Idx.specWidefieldThreshold) || existing.any (·.hasWideSpec))))

/-- The RS spec step of `create_index` (`indexer.rs`). A Range index makes no RediSearch call
(#3751); a shared spec gets the new fields at publish (`defer_fields`) when the statement owes its
population, else at once (`register_fields`: a synchronous caller, RDB load, which no publish
follows); otherwise a fresh spec is created with the statement's (else the entry's) stopwords and
language, and every field registered. -/
def specStep (E : Env) (t : IType) (label : String) (language : Option String)
    (stopwords : Option (List String)) (fo : Option TextOpts) (share owes : Bool) (x1 : Idx)
    (nf : AMap (List Field)) : Except String Idx :=
  if t = .range then .ok x1 else
  if share then (if owes then .ok (x1.deferFields nf fo) else x1.registerFields nf fo E.tieredOk) else
  match x1.createRsIndex label (stopwords.or x1.stopwords) (language.or x1.language) E.langOk E.fresh with
    | .error e => .error e
    | .ok x' => x'.registerAllFields E.tieredOk

/-- Language/stopwords and progress (`indexer.rs`): an explicit language or stopword list
is recorded; a fulltext index with no language defaults to "english". -/
def finish (t : IType) (language : Option String) (stopwords : Option (List String)) (total : Nat)
    (x2 : Idx) : Idx :=
  let x3 := match language with
    | some l => x2.setLanguage (some l)
    | none => if x2.language.isNone ∧ t = IType.fulltext then x2.setLanguage (some "english") else x2
  let x4 := if stopwords.isSome then x3.setStopwords stopwords else x3
  x4.setProgress 0 total

/-- Everything after validation (`indexer.rs`): fork the entry (sharing its spec when
`shareSpec`), add the fields, the spec step, settings, and owe the population when `owes`. -/
def build (E : Env) (I : Ixr) (t : IType) (label : String) (attrs : List String) (total : Nat)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts) (owes : Bool) :
    Except String Ixr :=
  let sh := shareSpec (I.map.get label) t p attrs.length
  let x0 := match I.map.get label with | some x => x.forkForDdl sh E.regenTo | none => Idx.default E.freshId
  match addAttrs t p.2.2.1 p.2.2.2 x0 [] attrs with
  | .error e => .error e
  | .ok (x1, nf) => match specStep E t label p.1 p.2.1 p.2.2.1 sh owes x1 nf with
    | .error e => .error e
    | .ok x2 =>
      let x3 := finish t p.1 p.2.1 total x2
      .ok { I with map := I.map.upd label (if owes then x3.owePopulation else x3) }

theorem finish_fields (t : IType) (l : Option String) (s : Option (List String)) (n : Nat) (x : Idx) :
    (finish t l s n x).fields = x.fields ∧ (finish t l s n x).spec = x.spec ∧
    (finish t l s n x).progressOf = (0, n) := by
  simp only [finish]; repeat' split
  all_goals simp [Idx.setLanguage, Idx.setStopwords, Idx.setProgress, Idx.progressOf]

theorem specStep_ok (E : Env) (t : IType) (label : String) (la : Option String) (st : Option (List String))
    (fo : Option TextOpts) (sh ow : Bool) (x1 : Idx) (nf : AMap (List Field)) (x2 : Idx)
    (hs : sh = true → x1.hasRsIndex = true)
    (h : specStep E t label la st fo sh ow x1 nf = .ok x2) :
    x2.fields = x1.fields ∧ (t ≠ .range → x2.hasRsIndex = true) ∧ (t = .range → x2 = x1) := by
  unfold specStep at h
  by_cases hr : t = .range
  · simp only [hr, ite_true] at h; cases h; exact ⟨rfl, fun h => absurd hr h, fun _ => rfl⟩
  simp only [hr, ite_false] at h
  split at h
  · next hsh =>
    split at h
    · cases h
      exact ⟨rfl, fun _ => by simpa [Idx.deferFields, Idx.hasRsIndex] using hs hsh, fun h => absurd h hr⟩
    · obtain ⟨r, rfl⟩ := Idx.registerFields_eq _ _ _ _ _ h
      exact ⟨rfl, fun _ => by simpa [Idx.hasRsIndex] using hs hsh, fun h => absurd h hr⟩
  · split at h
    · cases h
    · next x' hx' =>
      obtain ⟨s1, -, f1, -⟩ := Idx.createRsIndex_shape _ _ _ _ _ _ _ hx'
      obtain ⟨s2, f2, -⟩ := Idx.registerAllFields_ok _ _ _ h
      exact ⟨f2.trans f1, fun _ => by simp [Idx.hasRsIndex, s2, s1], fun h => absurd h hr⟩

/-- The fulltext field limit of `create_index` (`indexer.rs`, #4254): a label never has more
fulltext fields than a spec's field mask holds (`SPEC_MAX_FIELD_ID`). -/
def ftLimitMsg (label : String) (after : Nat) : String :=
  s!"Can not create fulltext index: '{label}' would have {after} fulltext fields, more than the {Idx.specMaxFieldId} supported"

/-- `Indexer::create_index` (`indexer.rs`). -/
def createIndex (E : Env) (I : Ixr) (t : IType) (label : String) (attrs : List String) (total : Nat)
    (opts : Option IdxOptions) (owes : Bool) : Except String Ixr :=
  let p := optParts E.lower opts
  match preCheck (I.map.get label) t label p with
  | .error e => .error e
  | .ok () => match validate (I.map.get label) t [] attrs with
    | .error e => .error e
    | .ok () =>
      let after := ftAfter (I.map.get label) t attrs.length
      if Idx.specMaxFieldId < after then .error (ftLimitMsg label after)
      else build E I t label attrs total p owes

/-- The drop loop (`indexer.rs`). -/
def dropAttrs (t : IType) : Idx → Bool → List String → Idx × Bool
  | x, r, [] => (x, r)
  | x, r, a :: as =>
    match x.getFields a with
    | none => dropAttrs t x r as
    | some fs =>
      if fs.any (·.ty == t) then
        dropAttrs t (if fs.length = 1 then (x.removeField a).2 else x.retainFields a t) true as
      else dropAttrs t x r as

/-- `Indexer::drop_index` (`indexer.rs`): on a fork of the entry (no spec shared);
nothing removed ⇒ the map is unchanged; no field left ⇒ the label leaves the map; otherwise
the entry is rebuilt (`recreate_index`, whose error is the result), reset to `(0, total)`
and owes its population. -/
def dropIndex (E : Env) (I : Ixr) (label : String) (attrs : List String) (t : IType) (total : Nat) :
    Except String (Option (Nat × Nat) × Ixr) :=
  match I.map.get label with
  | none => .ok (none, I)
  | some x0 =>
    let x := x0.forkForDdl false E.regenTo
    let before := x.indexCount
    let targets := if attrs.isEmpty then (x.fields.filter (·.2.any (·.ty == t))).map (·.1) else attrs
    match dropAttrs t x false targets with
    | (_, false) => .ok (some (0, before), I)
    | (x', true) =>
    let after := x'.indexCount
    if after = 0 then .ok (some (before - after, after), { I with map := I.map.erase label })
    else match x'.recreateIndex label E.langOk E.tieredOk E.fresh E.bumpTo with
      | .error e => .error e
      | .ok y => .ok (some (before - after, after),
          { I with map := I.map.upd label (y.setProgress 0 total).owePopulation })

def hasFieldForLabel (I : Ixr) (l a : String) (t : IType) : Bool :=
  match I.map.get l with | some x => x.hasFieldWithType a t | none => false
def operational (x : Idx) : Bool := x.slots.cur == 0
def isLabelIndexed (I : Ixr) (l a : String) (t : IType) : Bool :=
  match I.map.get l with | some x => operational x && x.hasFieldWithType a t | none => false
def isAttrIndexed (I : Ixr) (l a : String) : Bool :=
  match I.map.get l with | some x => operational x && x.containsField a | none => false
/-- Routing shared by `query`, `query_edges`, `fulltext_query(_edges)`,
`vector_query(_edges)` (`indexer.rs`): the per-label index, or the
empty iterator when the label has none. -/
def route (I : Ixr) (l : String) : Option Idx := I.map.get l
/-- `Indexer::vector_options` (`indexer.rs`): the options of this field. -/
def vectorField (I : Ixr) (l a : String) : Option Field := do
  let x ← I.map.get l
  let fs ← x.getFields a
  fs.find? (fun f => f.ty == .vector && f.vopts.isSome)
/-- `get_vector_metric` (`indexer.rs`). -/
def getVectorMetric (I : Ixr) (l a : String) : Option String := do
  let x ← I.map.get l
  let fs ← x.getFields a
  (fs.find? (fun f => f.ty == .vector && (f.vopts.bind (·.sim)).isSome)).bind (fun f => f.vopts.bind (·.sim))
/-- `get_vector_dimension` (`indexer.rs`). -/
def getVectorDimension (I : Ixr) (l a : String) : Option Nat :=
  (vectorField I l a).bind (fun f => f.vopts.map (·.dimension))
def getFields (I : Ixr) (l : String) : AMap (List Field) := ((I.map.get l).map (·.fields)).getD []
def getAllFields (I : Ixr) : List (String × AMap (List Field)) :=
  (I.map.filter (fun p => !p.2.isEmpty)).map (fun p => (p.1, p.2.fields))
/-- `index_info` (`indexer.rs`): non-empty indexes, sorted by label (`le`
is `String`'s `Ord`, passed in so that only its order laws are used). -/
def indexInfo (I : Ixr) (le : String → String → Bool) : List (String × Idx) :=
  (I.map.filter (fun p => !p.2.isEmpty)).mergeSort (fun a b => le a.1 b.1)
def hasIndex (I : Ixr) (l : String) : Bool := (I.map.get l).isSome
def hasIndexedAttr (I : Ixr) (l a : String) : Bool :=
  match I.map.get l with | some x => x.containsField a | none => false
/-- `update_progress` (`indexer.rs`): the atomics are interior-mutable, so
the published index itself changes. -/
def updateProgress (I : Ixr) (l : String) (p : Nat) : Ixr :=
  match I.map.get l with
  | some x => { I with map := I.map.upd l (x.setProgress p x.total) }
  | none => I
def writeLock (I : Ixr) : Nat := I.lock
def cancel (I : Ixr) : Ixr := { I with cancelled := true, graph := none }
def isCancelled (I : Ixr) : Bool := I.cancelled
def setGraph (I : Ixr) (g : Nat) : Ixr := { I with graph := some g }
def getGraph (I : Ixr) : Option Nat := I.graph

/-! ## Theorems -/

-- RUST graph/src/index/indexer.rs `Indexer::has_indices` [PROVEN] Meta.Ixr.hasIndices_iff
theorem hasIndices_iff (I : Ixr) : I.hasIndices = true ↔ I.map ≠ [] := by
  cases h : I.map <;> simp [hasIndices, h]

theorem memoryUsage_spec (I : Ixr) (mem : Nat → Nat) :
    I.memoryUsage mem = (I.map.map (fun p => p.2.memoryUsage mem)).sum := rfl

theorem validate_ok (ex : Option Idx) (t : IType) :
    ∀ (seen as : List String), validate ex t seen as = .ok () →
      (∀ a ∈ as, a ∉ seen ∧ ex.all (fun x => !x.hasFieldWithType a t) = true) ∧ as.Nodup
  | _, [], _ => by simp
  | seen, a :: as, h => by
    simp only [validate] at h
    split at h; · cases h
    split at h; · cases h
    next h1 h2 =>
    obtain ⟨ih1, ih2⟩ := validate_ok ex t (seen ++ [a]) as h
    refine ⟨fun b hb => ?_, List.nodup_cons.mpr ⟨fun ha => (ih1 a ha).1 (by simp), ih2⟩⟩
    rcases List.mem_cons.mp hb with rfl | hb
    · refine ⟨h1, ?_⟩; cases ex <;> simp_all
    · exact ⟨fun hs => (ih1 b hb).1 (by simp [hs]), (ih1 b hb).2⟩

/-- **Validation**: a successful `create_index` lists no attribute twice and never
re-adds a type an attribute already has (so each attribute keeps at most one
field per type), and `create_index` with text options on a non-fulltext index
fails. -/
theorem createIndex_validates (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (h : createIndex E I t l as tot o ow = .ok I') :
    as.Nodup ∧ ∀ a ∈ as, (I.map.get l).all (fun x => !x.hasFieldWithType a t) = true := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  next hv =>
  obtain ⟨h1, h2⟩ := validate_ok _ t [] as hv
  exact ⟨h2, fun a ha => (h1 a ha).2⟩

theorem createIndex_textopts_err (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : TextOpts) (ow : Bool) (ht : t ≠ .fulltext) (hf : (I.map.get l).any (·.hasFulltextField) = false) :
    createIndex E I t l as tot (some (.text o)) ow = .error "Text index options are only valid for fulltext indexes" := by
  have : (t != .fulltext) = true := by cases t <;> simp_all
  simp [createIndex, preCheck, optParts, hf, this]

theorem hft_addFieldToExisting (x : Idx) (a b : String) (f : Field) (t : IType)
    (h : x.hasFieldWithType a t = true) : (x.addFieldToExisting b f).hasFieldWithType a t = true := by
  rw [Idx.hasFieldWithType_iff] at *
  obtain ⟨fs, h1, g, hg, hgt⟩ := h
  rw [Idx.addFieldToExisting_get]
  by_cases hb : a = b
  · subst hb; exact ⟨fs ++ [f], by simp [h1], g, by simp [hg], hgt⟩
  · exact ⟨fs, by simp [hb, h1], g, hg, hgt⟩

theorem hft_insertField (x : Idx) (a b : String) (f : Field) (t : IType)
    (h : x.hasFieldWithType a t = true) (hb : x.containsField b = false) :
    (x.insertField b f).hasFieldWithType a t = true := by
  rw [Idx.hasFieldWithType_iff] at *
  obtain ⟨fs, h1, g, hg, hgt⟩ := h
  rw [Idx.insertField_get]
  by_cases hab : a = b
  · subst hab; simp [Idx.containsField, h1] at hb
  · exact ⟨fs, by simp [hab, h1], g, hg, hgt⟩

theorem fieldName_ty (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) (a : String) :
    (mkField t fo vo a).ty = t := by
  cases vo <;> rfl

/-- The attribute loop leaves every requested attribute with a field of the
requested type, and keeps every field of type `t` already present. -/
theorem addAttrs_spec (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) :
    ∀ (as : List String) (x : Idx) (nf : AMap (List Field)) (y : Idx) (nf' : AMap (List Field)),
      addAttrs t fo vo x nf as = .ok (y, nf') →
      (∀ a, x.hasFieldWithType a t = true → y.hasFieldWithType a t = true) ∧
      (∀ a ∈ as, y.hasFieldWithType a t = true)
  | [], x, nf, y, nf', h => by simp [addAttrs] at h; obtain ⟨rfl, -⟩ := h; simp
  | a :: as, x, nf, y, nf', h => by
    simp only [addAttrs] at h
    split at h; · cases h
    obtain ⟨ih1, ih2⟩ := addAttrs_spec t fo vo as _ _ y nf' h
    have step : ∀ b, x.hasFieldWithType b t = true →
        (if x.containsField a then x.addFieldToExisting a (mkField t fo vo a)
         else x.insertField a (mkField t fo vo a)).hasFieldWithType b t = true := by
      intro b hb
      split
      · exact hft_addFieldToExisting _ _ _ _ _ hb
      · next hc => exact hft_insertField _ _ _ _ _ hb (by simpa using hc)
    refine ⟨fun b hb => ih1 b (step b hb), fun b hb => ?_⟩
    rcases List.mem_cons.mp hb with rfl | hb
    · apply ih1
      rw [Idx.hasFieldWithType_iff]
      split
      · next hc =>
        obtain ⟨fs, hfs⟩ := Option.isSome_iff_exists.mp hc
        refine ⟨fs ++ [mkField t fo vo b], by rw [Idx.addFieldToExisting_get]; simp [hfs], mkField t fo vo b, by simp, fieldName_ty t fo vo b⟩
      · exact ⟨[mkField t fo vo b], by rw [Idx.insertField_get]; simp, mkField t fo vo b, by simp, fieldName_ty t fo vo b⟩
    · exact ih2 b hb

theorem hft_fields (x y : Idx) (h : y.fields = x.fields) (a : String) (t : IType) :
    y.hasFieldWithType a t = x.hasFieldWithType a t := by simp [Idx.hasFieldWithType, h]

theorem amap_get_mem {β : Type} (m : AMap β) (a : String) (v : β) (h : m.get a = some v) :
    ∃ p ∈ m, p.2 = v := by
  unfold AMap.get at h
  cases hf : m.find? (·.1 == a) with
  | none => simp [hf] at h
  | some p => simp [hf] at h; exact ⟨p, List.mem_of_find?_eq_some hf, h⟩

/-- **`create_index` success**: only the target label's entry changes; it now
has a field of the requested type for every requested attribute, its progress
is `(0, total)`, and (for a Fulltext or Vector index) it has a RediSearch spec; a Range index makes
no RediSearch call (#3751). -/
theorem addAttrs_slots (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) :
    ∀ (as : List String) (x : Idx) (nf : AMap (List Field)) (y : Idx) (nf' : AMap (List Field)),
      addAttrs t fo vo x nf as = .ok (y, nf') → y.slots = x.slots ∧ y.id = x.id ∧ y.spec = x.spec
  | [], x, nf, y, nf', h => by simp [addAttrs] at h; obtain ⟨rfl, -⟩ := h; exact ⟨rfl, rfl, rfl⟩
  | a :: as, x, nf, y, nf', h => by
    simp only [addAttrs] at h
    split at h; · cases h
    have ih := addAttrs_slots t fo vo as _ _ y nf' h
    refine ⟨ih.1.trans ?_, ih.2.1.trans ?_, ih.2.2.trans ?_⟩ <;>
      (split <;> simp [Idx.addFieldToExisting, Idx.insertField] <;> split <;> rfl)

theorem addAttrs_owed (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) :
    ∀ (as : List String) (x : Idx) (nf : AMap (List Field)) (y : Idx) (nf' : AMap (List Field)),
      addAttrs t fo vo x nf as = .ok (y, nf') → y.owed = x.owed
  | [], x, nf, y, nf', h => by simp [addAttrs] at h; obtain ⟨rfl, -⟩ := h; rfl
  | a :: as, x, nf, y, nf', h => by
    simp only [addAttrs] at h
    split at h; · cases h
    rw [addAttrs_owed t fo vo as _ _ y nf' h]
    split <;> simp [Idx.addFieldToExisting, Idx.insertField] <;> split <;> rfl

theorem specStep_owed (E : Env) (t : IType) (label : String) (la : Option String)
    (st : Option (List String)) (fo : Option TextOpts) (sh ow : Bool) (x1 : Idx) (nf : AMap (List Field)) (x2 : Idx)
    (h : specStep E t label la st fo sh ow x1 nf = .ok x2) : x2.owed = x1.owed := by
  unfold specStep at h
  by_cases hr : t = .range
  · simp only [hr, ite_true] at h; cases h; rfl
  simp only [hr, ite_false] at h
  split at h
  · split at h
    · cases h; rfl
    · obtain ⟨r, rfl⟩ := Idx.registerFields_eq _ _ _ _ _ h; rfl
  · split at h
    · cases h
    · next x' hx' =>
      unfold Idx.registerAllFields at h; split at h <;> cases h
      unfold Idx.createRsIndex at hx'
      split at hx'; · cases hx'
      split at hx' <;> (repeat' split at hx') <;> cases hx' <;> rfl

theorem finish_owe (t : IType) (la : Option String) (st : Option (List String)) (n : Nat) (x : Idx) (ow : Bool) :
    (if ow then (finish t la st n x).owePopulation else finish t la st n x).fields = x.fields ∧
    (if ow then (finish t la st n x).owePopulation else finish t la st n x).spec = x.spec ∧
    (if ow then (finish t la st n x).owePopulation else finish t la st n x).progressOf = (0, n) := by
  obtain ⟨f1, f2, f3⟩ := finish_fields t la st n x
  cases ow <;> simp_all [Idx.owePopulation, Idx.progressOf]

theorem shareSpec_rs (ex : Option Idx) (t : IType)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts)
    (n : Nat) (h : shareSpec ex t p n = true) : ex.any (·.hasRsIndex) = true := by
  simp only [shareSpec, Bool.and_eq_true] at h; exact h.1

/-- The fork the statement works on, sharing the spec only if `shareSpec`. -/
theorem fork_rs (E : Env) (I : Ixr) (l : String) (sh : Bool) (hs : sh = true → (I.map.get l).any (·.hasRsIndex) = true) :
    sh = true → (match I.map.get l with | some x => x.forkForDdl sh E.regenTo | none => Idx.default E.freshId).hasRsIndex = true := by
  intro h
  have := hs h
  cases hx : I.map.get l with
  | none => simp [hx] at this
  | some x =>
    simp only [hx, Option.any_some] at this
    simp only [Idx.hasRsIndex] at this ⊢
    rw [(Idx.forkForDdl_spec x sh E.regenTo).2.2.2.2.2.2.1, h]; simpa using this

-- RUST graph/src/index/indexer.rs `Indexer::create_index` [PROVEN] Meta.Ixr.createIndex_ok, createIndex_validates, createIndex_textopts_err, createIndex_regen, createIndex_slots, createIndex_new_entry, createIndex_owed, createIndex_old_ticket_stale, createIndex_old_release_keeps_current; IndexGaps.createIndex_keeps_stopwords (#3166, fixed by #3680); #4254: at most 128 fulltext fields per label (createIndex_ft_limit, createIndex_ft_limit_err), a narrow spec is shared only up to 32 (shareSpec_fits, shareSpec_widen, shareSpec_fulltext)
/-- **`create_index` success**: only the target label's entry changes; it now
has a field of the requested type for every requested attribute, its progress
is `(0, total)`, and (for a Fulltext or Vector index) it has a RediSearch spec; a Range index makes
no RediSearch call (#3751). -/
theorem createIndex_ok (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (h : createIndex E I t l as tot o ow = .ok I') :
    (∀ l', l' ≠ l → I'.map.get l' = I.map.get l') ∧
    ∃ x, I'.map.get l = some x ∧ (∀ a ∈ as, x.hasFieldWithType a t = true) ∧
      x.progressOf = (0, tot) ∧ (t ≠ .range → x.hasRsIndex = true) := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨-, hadd⟩ := addAttrs_spec t _ _ as _ [] x1 nf hr1
  obtain ⟨-, -, sp1⟩ := addAttrs_slots t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  have hs : shareSpec (I.map.get l) t (optParts E.lower o) as.length = true → x1.hasRsIndex = true := by
    intro hh
    have := fork_rs E I l _ (shareSpec_rs _ _ _ _) hh
    simpa [Idx.hasRsIndex, sp1] using this
  obtain ⟨hf2, hs2, -⟩ := specStep_ok _ _ _ _ _ _ _ _ _ _ _ hs hx2
  cases h
  obtain ⟨ff, fs, fp⟩ := finish_owe t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2 ow
  refine ⟨fun l' hl' => by simp [AMap.get_upd, hl'], _, by simp [AMap.get_upd], fun a ha => ?_, fp, ?_⟩
  · rw [hft_fields x1 _ (ff.trans hf2)]; exact hadd a ha
  · intro ht; simp only [Idx.hasRsIndex, fs]; exact hs2 ht

/-! ## `drop_index`: never leaves an attribute with an empty field list -/

/-- Well-formed field map: every attribute has a non-empty list with at most one
field per type (what `create_index`'s validation enforces). -/
def WF (x : Idx) : Prop := ∀ a fs, x.fields.get a = some fs → fs ≠ [] ∧ (fs.map (·.ty)).Nodup

theorem retain_nonempty (fs : List Field) (t : IType) (hn : (fs.map (·.ty)).Nodup)
    (hl : fs.length ≠ 1) (hne : fs ≠ []) : fs.filter (·.ty != t) ≠ [] := by
  intro h
  rw [List.filter_eq_nil_iff] at h
  match fs, hl, hne with
  | f :: g :: r, _, _ =>
    have hf : f.ty = t := by simpa using h f (by simp)
    have hg : g.ty = t := by simpa using h g (by simp)
    simp only [List.map_cons, List.nodup_cons, List.mem_cons] at hn
    exact hn.1 (Or.inl (hf.trans hg.symm))

theorem dropAttrs_wf (t : IType) :
    ∀ (as : List String) (x : Idx) (r : Bool), WF x → WF (dropAttrs t x r as).1
  | [], x, r, h => h
  | a :: as, x, r, h => by
    simp only [dropAttrs]
    split
    · exact dropAttrs_wf t as x r h
    · next fs hfs =>
      split
      · apply dropAttrs_wf
        split
        · intro b gs hb
          rw [(Idx.removeField_spec x a b).2] at hb
          split at hb; · cases hb
          exact h b gs hb
        · next hl =>
          intro b gs hb
          rw [Idx.retainFields_get] at hb
          split at hb
          · next hba =>
            subst hba
            simp only [Idx.getFields] at hfs
            rw [hfs] at hb; simp at hb; subst hb
            obtain ⟨h1, h2⟩ := h _ fs hfs
            exact ⟨retain_nonempty fs t h2 hl h1,
              List.Sublist.nodup ((List.filter_sublist).map _) h2⟩
          · exact h b gs hb
      · exact dropAttrs_wf t as x r h

theorem wf_fields (x y : Idx) (h : y.fields = x.fields) : WF y ↔ WF x := by
  simp only [WF, h]

theorem indexCount_fields (x y : Idx) (h : y.fields = x.fields) : y.indexCount = x.indexCount := by
  simp only [Idx.indexCount, h]

-- RUST graph/src/index/indexer.rs `Indexer::drop_index` [PROVEN] Meta.Ixr.dropIndex_spec (#3680: forks; none = no index, else (dropped, remaining)), dropIndex_rebuilt_owes, dropAttrs_wf, retain_nonempty, wf_fields, indexCount_fields
/-- **`drop_index`**: `None` exactly when the label has no index; otherwise the
reported `(dropped, remaining)` counts are `(before - after, after)`, only the
label's entry changes, a well-formed entry stays well-formed (no attribute
is left with an empty field list), and an entry the drop left with no field leaves the map. -/
theorem dropIndex_spec (E : Env) (I : Ixr) (l : String) (as : List String) (t : IType) (tot : Nat)
    (r : Option (Nat × Nat)) (I' : Ixr) (h : dropIndex E I l as t tot = .ok (r, I')) :
    (r = none ↔ I.map.get l = none) ∧
    (∀ l', l' ≠ l → I'.map.get l' = I.map.get l') ∧
    (∀ x, I.map.get l = some x → WF x →
      ∃ c, r = some (x.indexCount - c, c) ∧
        match I'.map.get l with
        | none => c = 0
        | some y => WF y ∧ y.indexCount = c) := by
  unfold dropIndex at h
  split at h
  · next h0 => cases h; simp [h0]
  · next x0 h0 =>
    have ff := (Idx.forkForDdl_spec x0 false E.regenTo).2.2.1
    simp only at h
    split at h
    · next hd =>
      cases h
      refine ⟨by simp [h0], fun _ _ => rfl, fun x hx hw => ?_⟩
      rw [h0] at hx; cases hx
      refine ⟨x0.indexCount, by rw [indexCount_fields _ _ ff]; simp, ?_⟩
      simp only [h0]; exact ⟨hw, by trivial⟩
    · next x' hd =>
      have hw' : WF x0 → WF x' := fun hw => by
        have h1 := dropAttrs_wf t (if as.isEmpty = true then List.map (fun x => x.fst)
          (List.filter (fun x => x.snd.any fun x => x.ty == t) (x0.forkForDdl false E.regenTo).fields) else as)
          (x0.forkForDdl false E.regenTo) false ((wf_fields _ _ ff).2 hw)
        rw [hd] at h1; exact h1
      split at h
      · next hz =>
        cases h
        refine ⟨by simp [h0], fun l' hl' => by simp [AMap.get_erase, hl'], fun x hx hw => ?_⟩
        rw [h0] at hx; cases hx
        refine ⟨_, by rw [indexCount_fields _ _ ff], ?_⟩
        simp only [AMap.get_erase, ite_true]; exact hz
      · split at h
        · cases h
        · next y hy =>
          cases h
          refine ⟨by simp [h0], fun l' hl' => by simp [AMap.get_upd, hl'], fun x hx hw => ?_⟩
          rw [h0] at hx; cases hx
          obtain ⟨fy, -⟩ := Idx.recreateIndex_fields _ _ _ _ _ _ _ hy
          have fz : ((y.setProgress 0 tot).owePopulation).fields = y.fields := rfl
          refine ⟨_, by rw [indexCount_fields _ _ ff], ?_⟩
          simp only [AMap.get_upd, ite_true]
          exact ⟨(wf_fields _ _ (fz.trans fy)).2 (hw' hw), indexCount_fields _ _ (fz.trans fy)⟩

/-- A drop that leaves fields rebuilds the entry under a new generation, which owes its
population (UNDER CONSTRUCTION until the publisher's job finishes). -/
theorem dropIndex_rebuilt_owes (E : Env) (I : Ixr) (l : String) (as : List String) (t : IType) (tot : Nat)
    (d c : Nat) (I' : Ixr) (y : Idx) (hc : c ≠ 0) (h : dropIndex E I l as t tot = .ok (some (d, c), I'))
    (hy : I'.map.get l = some y) (hd : d ≠ 0) :
    y.owed = true ∧ y.id = E.bumpTo ∧ y.slots.cur = 1 ∧ y.progressOf = (0, tot) := by
  unfold dropIndex at h
  split at h
  · cases h
  · next x0 h0 =>
    simp only at h
    split at h
    · cases h; exact absurd rfl hd
    · split at h
      · cases h; exact absurd ‹_› hc
      · split at h
        · cases h
        · next y' hy' =>
          cases h
          simp only [AMap.get_upd, ite_true, Option.some.injEq] at hy
          subst hy
          obtain ⟨-, -, hid, hsl⟩ := Idx.recreateIndex_fields _ _ _ _ _ _ _ hy'
          simp [Idx.owePopulation, Idx.setProgress, Idx.progressOf, hid, hsl, Slots.inc, Slots.bump]

-- RUST graph/src/index/indexer.rs `Indexer::has_field_for_label` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
-- RUST graph/src/index/indexer.rs `Indexer::is_label_indexed` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
-- RUST graph/src/index/indexer.rs `Indexer::is_attr_indexed` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
-- RUST graph/src/index/indexer.rs `Indexer::fulltext_query` [PROVEN] Meta.Ixr.lookups (route) + Iter.fulltextQ_exact / vectorQ_sound
-- RUST graph/src/index/indexer.rs `Indexer::fulltext_query_edges` [PROVEN] Meta.Ixr.lookups (route) + Iter.fulltextQ_exact / vectorQ_sound
-- RUST graph/src/index/indexer.rs `Indexer::vector_query` [PROVEN] Meta.Ixr.lookups (route) + Iter.fulltextQ_exact / vectorQ_sound; #3382 (fixed by #3581, aafdc4ae1): IndexGaps.vectorQuery is the ungated entry; the gate sits in Graph::vector_query_nodes/_edges: gated3581_requires_operational, gated3581_i3382_refused
-- RUST graph/src/index/indexer.rs `Indexer::vector_query_edges` [PROVEN] Meta.Ixr.lookups (route) + Iter.fulltextQ_exact / vectorQ_sound; same missing is_operational gate as vector_query (#3382)
-- RUST graph/src/index/indexer.rs `Indexer::get_fields` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
-- RUST graph/src/index/indexer.rs `Indexer::has_index` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
-- RUST graph/src/index/indexer.rs `Indexer::has_indexed_attr` [PROVEN] Meta.Ixr.lookups, isLabelIndexed_imp; Iter.queryN_mem/queryE_mem
theorem lookups (I : Ixr) (l a : String) (t : IType) :
    I.hasFieldForLabel l a t = (I.map.get l).any (·.hasFieldWithType a t) ∧
    I.isLabelIndexed l a t = (I.map.get l).any (fun x => operational x && x.hasFieldWithType a t) ∧
    I.isAttrIndexed l a = (I.map.get l).any (fun x => operational x && x.containsField a) ∧
    I.hasIndexedAttr l a = (I.map.get l).any (·.containsField a) ∧
    I.hasIndex l = (I.map.get l).isSome ∧ I.route l = I.map.get l ∧
    I.getFields l = ((I.map.get l).map (·.fields)).getD [] := by
  simp only [hasFieldForLabel, isLabelIndexed, isAttrIndexed, hasIndexedAttr, hasIndex, route, getFields]
  cases I.map.get l <;> simp

/-- `is_label_indexed` implies `has_field_for_label`: a pending (populating)
index is never reported as usable. -/
theorem isLabelIndexed_imp (I : Ixr) (l a : String) (t : IType) (h : I.isLabelIndexed l a t = true) :
    I.hasFieldForLabel l a t = true ∧ ∃ x, I.map.get l = some x ∧ x.slots.cur = 0 := by
  simp only [isLabelIndexed, hasFieldForLabel] at *
  split at h
  · next x hx => simp [hx, operational] at h ⊢; exact ⟨h.2, h.1⟩
  · cases h

-- RUST graph/src/index/indexer.rs `Indexer::vector_options` [PROVEN] Meta.Ixr.vectorField (`.vopts` of the field): getVectorDimension_spec
-- RUST graph/src/index/indexer.rs `Indexer::get_vector_dimension` [PROVEN] Meta.Ixr.getVectorDimension_spec
theorem getVectorDimension_spec (I : Ixr) (l a : String) (d : Nat) (h : I.getVectorDimension l a = some d) :
    ∃ x fs f, I.map.get l = some x ∧ x.getFields a = some fs ∧ f ∈ fs ∧ f.ty = .vector ∧
      (f.vopts.map (·.dimension)) = some d := by
  unfold getVectorDimension vectorField at h
  cases hx : I.map.get l with
  | none => simp [hx] at h
  | some x =>
    cases hfs : x.getFields a with
    | none => simp [hx, hfs] at h
    | some fs =>
      cases hf : fs.find? (fun f => f.ty == .vector && f.vopts.isSome) with
      | none => simp [hx, hfs, hf] at h
      | some f =>
        simp [hx, hfs, hf] at h
        have := List.find?_some hf
        simp at this
        exact ⟨x, fs, f, rfl, hfs, List.mem_of_find?_eq_some hf, this.1, by simpa using h⟩

-- RUST graph/src/index/indexer.rs `Indexer::get_vector_metric` [PROVEN] Meta.Ixr.getVectorMetric_spec
theorem getVectorMetric_spec (I : Ixr) (l a : String) (m : String) (h : I.getVectorMetric l a = some m) :
    ∃ x fs f, I.map.get l = some x ∧ x.getFields a = some fs ∧ f ∈ fs ∧ f.ty = .vector ∧
      f.vopts.bind (·.sim) = some m := by
  unfold getVectorMetric at h
  cases hx : I.map.get l with
  | none => simp [hx] at h
  | some x =>
    cases hfs : x.getFields a with
    | none => simp [hx, hfs] at h
    | some fs =>
      cases hf : fs.find? (fun f => f.ty == .vector && (f.vopts.bind (·.sim)).isSome) with
      | none => simp [hx, hfs, hf] at h
      | some f =>
        simp [hx, hfs, hf] at h
        have := List.find?_some hf
        simp at this
        exact ⟨x, fs, f, rfl, hfs, List.mem_of_find?_eq_some hf, this.1, by simpa using h⟩

-- RUST graph/src/index/indexer.rs `Indexer::get_all_fields` [PROVEN] Meta.Ixr.getAllFields_spec
theorem getAllFields_spec (I : Ixr) (l : String) (m : AMap (List Field)) :
    (l, m) ∈ I.getAllFields ↔ ∃ x, (l, x) ∈ I.map ∧ x.isEmpty = false ∧ x.fields = m := by
  simp [getAllFields]
  constructor
  · rintro ⟨a, b, ⟨h1, h2⟩, rfl, rfl⟩; exact ⟨b, h1, h2, rfl⟩
  · rintro ⟨x, h1, h2, rfl⟩; exact ⟨l, x, ⟨h1, h2⟩, rfl, rfl⟩

-- RUST graph/src/index/indexer.rs `Indexer::index_info` [PROVEN] Meta.Ixr.indexInfo_spec (perm + sorted)
/-- `index_info`: a permutation of the non-empty indexes, sorted by label
(given only that `le` is a total preorder, which `String::cmp` is). -/
theorem indexInfo_spec (I : Ixr) (le : String → String → Bool)
    (trans : ∀ a b c, le a b → le b c → le a c) (total : ∀ a b, le a b || le b a) :
    (I.indexInfo le).Perm (I.map.filter (fun p => !p.2.isEmpty)) ∧
    (I.indexInfo le).Pairwise (fun a b => le a.1 b.1) :=
  ⟨List.mergeSort_perm _ _, List.pairwise_mergeSort (le := fun (a b : String × Idx) => le a.1 b.1)
    (fun (a b c : String × Idx) h1 h2 => trans a.1 b.1 c.1 h1 h2) (fun (a b : String × Idx) => total a.1 b.1) _⟩

-- RUST graph/src/index/indexer.rs `Indexer::update_progress` [PROVEN] Meta.Ixr.updateProgress_spec
theorem updateProgress_spec (I : Ixr) (l l' : String) (p : Nat) :
    (I.updateProgress l p).map.get l' =
      if l' = l then (I.map.get l).map (fun x => x.setProgress p x.total) else I.map.get l' := by
  unfold updateProgress; split
  · next x hx => rw [AMap.get_upd]; by_cases h : l' = l <;> simp [h, hx]
  · next hx =>
    by_cases h : l' = l
    · subst h; simp [hx]
    · simp [h]

-- RUST graph/src/index/indexer.rs `Indexer::cancel` [PROVEN] Meta.Ixr.misc
-- RUST graph/src/index/indexer.rs `Indexer::set_graph` [PROVEN] Meta.Ixr.misc
-- RUST graph/src/index/indexer.rs `Indexer::is_cancelled` [PROVEN] Meta.Ixr.misc
-- RUST graph/src/index/indexer.rs `Indexer::write_lock` [PROVEN] Meta.Ixr.misc
-- RUST graph/src/index/indexer.rs `Indexer::get_graph` [PROVEN] Meta.Ixr.misc
theorem misc (I : Ixr) (g : Nat) :
    I.writeLock = I.lock ∧ (I.cancel).isCancelled = true ∧ (I.cancel).getGraph = none ∧
    (I.setGraph g).getGraph = some g ∧ I.isCancelled = I.cancelled ∧ (I.cancel).map = I.map ∧
    (I.setGraph g).map = I.map := by
  simp [writeLock, cancel, isCancelled, getGraph, setGraph]

/-! ## A DDL statement publishes its entry under a new generation -/

-- RUST graph/src/index/indexer.rs `Indexer::is_ticket_current` [PROVEN] Meta.Ixr.isTicketCurrent; createIndex_old_ticket_stale (after #3086 only the new generation is current)
/-- `is_ticket_current` (`indexer.rs`). -/
def isTicketCurrent (I : Ixr) (tk : Ticket) : Bool :=
  match I.map.get tk.label with | some x => x.id == tk.gen | none => false

/-- The RS step keeps the generation and its counters. -/
theorem specStep_slots (E : Env) (t : IType) (label : String) (la : Option String)
    (st : Option (List String)) (fo : Option TextOpts) (sh ow : Bool) (x1 : Idx) (nf : AMap (List Field)) (x2 : Idx)
    (h : specStep E t label la st fo sh ow x1 nf = .ok x2) : x2.slots = x1.slots ∧ x2.id = x1.id := by
  unfold specStep at h
  by_cases hr : t = .range
  · simp only [hr, ite_true] at h; cases h; exact ⟨rfl, rfl⟩
  simp only [hr, ite_false] at h
  split at h
  · split at h
    · cases h; exact ⟨rfl, rfl⟩
    · obtain ⟨r, rfl⟩ := Idx.registerFields_eq _ _ _ _ _ h; exact ⟨rfl, rfl⟩
  · split at h
    · cases h
    · next x' hx' =>
      obtain ⟨-, -, -, -, sl1, i1, -⟩ := Idx.createRsIndex_shape _ _ _ _ _ _ _ hx'
      obtain ⟨-, -, -, sl2, i2, -⟩ := Idx.registerAllFields_ok _ _ _ h
      exact ⟨sl2.trans sl1, i2.trans i1⟩

theorem finish_slots (t : IType) (l : Option String) (s : Option (List String)) (n : Nat) (x : Idx) :
    (finish t l s n x).slots = x.slots ∧ (finish t l s n x).id = x.id := by
  simp only [finish]; repeat' split
  all_goals simp [Idx.setLanguage, Idx.setStopwords, Idx.setProgress]

/-- The entry a successful `create_index` publishes: its generation and counters. -/
theorem createIndex_slots (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (h : createIndex E I t l as tot o ow = .ok I') :
    ∃ x, I'.map.get l = some x ∧
      x.id = (match I.map.get l with | some _ => E.regenTo | none => E.freshId) ∧
      x.slots = ⟨x.id, if ow then 1 else 0, 0⟩ ∧ x.owed = ow := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨sl1, i1, -⟩ := addAttrs_slots t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  cases h
  obtain ⟨sl2, i2⟩ := specStep_slots _ _ _ _ _ _ _ _ _ _ _ hx2
  obtain ⟨sl3, i3⟩ := finish_slots t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2
  simp only [AMap.get_upd, ↓reduceIte]
  refine ⟨_, rfl, ?_⟩
  have hx0 : ∃ g, x1.id = g ∧ x1.slots = ⟨g, 0, 0⟩ ∧ x1.owed = false ∧
      g = (match I.map.get l with | some _ => E.regenTo | none => E.freshId) := by
    cases hx : I.map.get l with
    | none =>
      simp only [hx] at sl1 i1 ⊢
      exact ⟨_, i1, sl1, by rw [addAttrs_owed _ _ _ _ _ _ _ _ hr1, hx]; rfl, rfl⟩
    | some x =>
      simp only [hx] at sl1 i1 ⊢
      obtain ⟨fi, fs, -, -, -, -, -, -, fo⟩ := Idx.forkForDdl_spec x (shareSpec (some x) t (optParts E.lower o) as.length) E.regenTo
      refine ⟨_, i1.trans fi, sl1.trans fs, by rw [addAttrs_owed _ _ _ _ _ _ _ _ hr1, hx]; exact fo, rfl⟩
  obtain ⟨g, hg1, hg2, hg3, hg4⟩ := hx0
  have ho2 : x2.owed = false := by rw [specStep_owed _ _ _ _ _ _ _ _ _ _ _ hx2]; exact hg3
  rw [← hg4]
  cases ow
  · simp only [Bool.false_eq_true, ite_false]
    refine ⟨by rw [i3, i2, hg1], by rw [sl3, sl2, hg2, i3, i2, hg1], ?_⟩
    simp only [finish] at ho2 ⊢; repeat' split
    all_goals simp_all [Idx.setLanguage, Idx.setStopwords, Idx.setProgress]
  · simp only [ite_true, Idx.owePopulation]
    refine ⟨by rw [i3, i2, hg1], ?_, by trivial⟩
    rw [sl3, sl2, hg2, i3, i2, hg1]; simp [Slots.inc]

/-- **#3086, per version (#3680)**: `create_index` on a label that already has an entry
publishes a fork of it under the fresh generation `regenTo` with its own counters: the
one ticket the population it owes takes (`owe_population`), nothing stale. -/
theorem createIndex_regen (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o ow = .ok I') :
    ∃ x, I'.map.get l = some x ∧ x.id = E.regenTo ∧ x.slots.gen = E.regenTo ∧
      x.slots.cur = (if ow then 1 else 0) ∧ x.slots.stale = 0 := by
  obtain ⟨x, hx, hid, hsl, -⟩ := createIndex_slots E I t l as tot o ow I' h
  simp only [hx0] at hid
  exact ⟨x, hx, hid, by rw [hsl, hid], by rw [hsl], by rw [hsl]⟩

/-- So a job still running for an earlier generation releases its ticket through the stale
slot of the new entry, which never touches the current count (`try_decrement_pending_for_generation`
saturates): the published entry's own work stays counted. -/
theorem createIndex_old_release_keeps_current (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String)
    (tot : Nat) (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o ow = .ok I') (g : Nat) (hg : g ≠ E.regenTo) :
    ∃ x, I'.map.get l = some x ∧ (x.slots.dec g).cur = x.slots.cur ∧ (x.slots.dec g).stale = 0 := by
  obtain ⟨x, hx, -, hgen, -, hst⟩ := createIndex_regen E I t l as tot o ow I' x0 hx0 h
  refine ⟨x, hx, ?_⟩
  have : g ≠ x.slots.gen := by rw [hgen]; exact hg
  simp [Slots.dec, this, hst]

/-- Hence the population owed for `regenTo` passes `is_ticket_current`, and a populate job
of any generation other than `regenTo` fails it at its next batch (`createIndex_old_ticket_stale_ne`;
an earlier generation is stale exactly when it is not `regenTo`). -/
theorem createIndex_old_ticket_stale (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String)
    (tot : Nat) (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o ow = .ok I') (g : Nat) :
    I'.isTicketCurrent ⟨l, g⟩ = (g == E.regenTo) := by
  obtain ⟨x, hx, hid, -⟩ := createIndex_regen E I t l as tot o ow I' x0 hx0 h
  simp only [isTicketCurrent, hx, hid]
  by_cases hg : g = E.regenTo
  · subst hg; simp only [beq_self_eq_true]
  · have : E.regenTo ≠ g := fun e => hg e.symm
    rw [beq_false_of_ne hg, beq_false_of_ne this]

/-- A populate job of a generation other than `regenTo` (in particular any earlier one) is stale. -/
theorem createIndex_old_ticket_stale_ne (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String)
    (tot : Nat) (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o ow = .ok I') (g : Nat) (hg : g ≠ E.regenTo) :
    I'.isTicketCurrent ⟨l, g⟩ = false := by
  rw [createIndex_old_ticket_stale E I t l as tot o ow I' x0 hx0 h g]
  exact beq_false_of_ne hg

/-- A brand-new entry keeps `Index::default`'s generation, with the one ticket it owes. -/
theorem createIndex_new_entry (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (hx0 : I.map.get l = none)
    (h : createIndex E I t l as tot o ow = .ok I') :
    ∃ x, I'.map.get l = some x ∧ x.id = E.freshId ∧ x.slots = ⟨E.freshId, if ow then 1 else 0, 0⟩ := by
  obtain ⟨x, hx, hid, hsl, -⟩ := createIndex_slots E I t l as tot o ow I' h
  simp only [hx0] at hid
  exact ⟨x, hx, hid, by rw [hsl, hid]⟩

/-- `create_index` with `owes_population` leaves the entry owing it, which publishing
reports (`changesSince`); without, it owes nothing. -/
theorem createIndex_owed (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (h : createIndex E I t l as tot o ow = .ok I') :
    ∃ x, I'.map.get l = some x ∧ x.owed = ow ∧ (operational x = !ow) := by
  obtain ⟨x, hx, -, hsl, ho⟩ := createIndex_slots E I t l as tot o ow I' h
  refine ⟨x, hx, ho, ?_⟩
  simp only [operational, hsl]; cases ow <;> simp

/-! ### The fulltext field limit (#4254) -/

/-- **#4254**: a successful `create_index` leaves the label with at most 128 fulltext
fields (`SPEC_MAX_FIELD_ID`, the bits of a spec's field mask). -/
theorem createIndex_ft_limit (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (h : createIndex E I t l as tot o ow = .ok I') :
    ftAfter (I.map.get l) t as.length ≤ Idx.specMaxFieldId := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  next hle => exact Nat.le_of_not_lt hle

/-- A statement that passes the other checks but would take the label past 128 fulltext
fields is refused, publishing nothing. -/
theorem createIndex_ft_limit_err (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (ow : Bool) (hp : preCheck (I.map.get l) t l (optParts E.lower o) = .ok ())
    (hv : validate (I.map.get l) t [] as = .ok ()) (hlim : Idx.specMaxFieldId < ftAfter (I.map.get l) t as.length) :
    createIndex E I t l as tot o ow = .error (ftLimitMsg l (ftAfter (I.map.get l) t as.length)) := by
  simp [createIndex, hp, hv, hlim]

/-- A statement shares the label's spec only when the spec can take its fulltext fields: a
Range index (it adds none), at most 32 after it, or a spec created wide. -/
theorem shareSpec_fits (ex : Option Idx) (t : IType)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts) (n : Nat)
    (h : shareSpec ex t p n = true) :
    t = .range ∨ ftAfter ex t n ≤ Idx.specWidefieldThreshold ∨ ex.any (·.hasWideSpec) = true := by
  simp only [shareSpec, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h.2 with h | h
  · exact .inl h
  · exact .inr h.2

/-- So a statement taking a narrow spec past 32 fulltext fields does not share it, even with
no language or stopwords: it builds a fresh spec (created wide, `createRsIndex_wide`). -/
theorem shareSpec_widen (x : Idx) (p : Option String × Option (List String) × Option TextOpts × Option VecOpts)
    (n : Nat) (hn : Idx.specWidefieldThreshold < ftAfter (some x) .fulltext n) (hw : x.hasWideSpec = false) :
    shareSpec (some x) .fulltext p n = false := by
  have : ¬ ftAfter (some x) .fulltext n ≤ Idx.specWidefieldThreshold := Nat.not_le_of_gt hn
  simp [shareSpec, this, hw]

/-- And a fulltext statement with no language or stopwords that stays within 32 fulltext
fields, or adds to a wide spec, shares the live spec (#4251). -/
theorem shareSpec_fulltext (x : Idx) (fo : Option TextOpts) (n : Nat) (hrs : x.hasRsIndex = true)
    (hfit : ftAfter (some x) .fulltext n ≤ Idx.specWidefieldThreshold ∨ x.hasWideSpec = true) :
    shareSpec (some x) .fulltext (none, none, fo, none) n = true := by
  rcases hfit with h | h <;> simp [shareSpec, hrs, h]

/-! ## Publishing: `changes_since`, `register_deferred_fields`, `owed_population_snapshot`, `handle` -/

/-- `Indexer::changes_since` (`indexer.rs`): `same l` is "the previous version's map has
the same `Arc<Index>` for `l`" (all `true` when the two maps are the same `Arc`). Every other
label whose index owes its population is reported (`owes_population`); the flag is only read,
so the map is unchanged. -/
def changesSince (I : Ixr) (same : String → Bool) : List String :=
  (I.map.filter (fun p => !same p.1 && p.2.owesPopulation)).map (·.1)

/-- `IndexChanges::is_empty`. -/
def changesEmpty (owed : List String) : Bool := owed.isEmpty

-- RUST graph/src/index/indexer.rs `Indexer::changes_since` [PROVEN] Meta.Ixr.changesSince_owed, changesSince_once, changesSince_same
theorem changesSince_owed (I : Ixr) (same : String → Bool) (l : String) :
    l ∈ I.changesSince same ↔ ∃ x, (l, x) ∈ I.map ∧ same l = false ∧ x.owed = true := by
  simp only [changesSince, Idx.owesPopulation, List.mem_map, List.mem_filter, Bool.and_eq_true,
    Bool.not_eq_true']
  constructor
  · rintro ⟨⟨a, x⟩, ⟨hm, hs, ho⟩, rfl⟩; exact ⟨x, hm, hs, ho⟩
  · rintro ⟨x, hm, hs, ho⟩; exact ⟨(l, x), ⟨hm, hs, ho⟩, rfl⟩

/-- Each owed population is reported once: the flag stays set on the shared `Arc`, but a
later version that ran no DDL on `l` has the same `Arc` as its predecessor (`same l`), so its
publish does not report `l` again. -/
theorem changesSince_once (I : Ixr) (same : String → Bool) (l : String) (h : same l = true) :
    l ∉ I.changesSince same := by
  rw [changesSince_owed]; rintro ⟨x, -, hs, -⟩; simp [h] at hs

/-- A version that ran no index DDL (its map is the predecessor's) reports nothing. -/
theorem changesSince_same (I : Ixr) : I.changesSince (fun _ => true) = [] := by
  simp [changesSince]

-- RUST graph/src/index/indexer.rs `IndexChanges::is_empty` [PROVEN] Meta.Ixr.changesEmpty_spec
theorem changesEmpty_spec (o : List String) : changesEmpty o = true ↔ o = [] := by
  simp [changesEmpty]

/-- `Indexer::register_deferred_fields` (`indexer.rs`). -/
def registerDeferredFields (I : Ixr) (l : String) (tk : Bool) : Ixr :=
  match I.map.get l with
  | some x => { I with map := I.map.upd l (x.registerDeferred tk) }
  | none => I

-- RUST graph/src/index/indexer.rs `Indexer::register_deferred_fields` [PROVEN] Meta.Ixr.registerDeferredFields_spec
theorem registerDeferredFields_spec (I : Ixr) (l l' : String) (tk : Bool) :
    (I.registerDeferredFields l tk).map.get l' =
      if l' = l then (I.map.get l).map (·.registerDeferred tk) else I.map.get l' := by
  unfold registerDeferredFields; split
  · next x hx => rw [AMap.get_upd]; by_cases h : l' = l <;> simp [h, hx]
  · next hx =>
    by_cases h : l' = l
    · subst h; simp [hx]
    · simp [h]

/-- `PopulationSnapshot` (`indexer.rs`). -/
structure Snapshot where
  fields : AMap (List Field)
  ticket : Ticket

/-- `Indexer::owed_population_snapshot` (`indexer.rs`): the entry's fields and a ticket for
its generation; nothing is incremented. -/
def owedPopulationSnapshot (I : Ixr) (l : String) : Option Snapshot :=
  (I.map.get l).map (fun x => ⟨x.fields, ⟨l, x.id⟩⟩)

-- RUST graph/src/index/indexer.rs `Indexer::owed_population_snapshot` [PROVEN] Meta.Ixr.owedPopulationSnapshot_spec
/-- The snapshot's ticket is current on the version it was taken from, and the snapshot
holds that entry's fields. -/
theorem owedPopulationSnapshot_spec (I : Ixr) (l : String) (sn : Snapshot)
    (h : I.owedPopulationSnapshot l = some sn) :
    I.isTicketCurrent sn.ticket = true ∧ sn.ticket.label = l ∧
    ∃ x, I.map.get l = some x ∧ sn.fields = x.fields ∧ sn.ticket.gen = x.id := by
  unfold owedPopulationSnapshot at h
  cases hx : I.map.get l with
  | none => simp [hx] at h
  | some x =>
    simp only [hx, Option.map_some, Option.some.injEq] at h
    subst h
    simp [isTicketCurrent, hx]

/-- `IndexerHandle` (`indexer.rs`): the `Shared` part of the indexer, no version's map. -/
structure Handle where
  cancelled : Bool
  graph : Option Nat
  lock : Nat

/-- `Indexer::handle`. -/
def handle (I : Ixr) : Handle := ⟨I.cancelled, I.graph, I.lock⟩
/-- `IndexerHandle::get_graph`, `is_cancelled`, `write_lock`. -/
def Handle.getGraph (h : Handle) : Option Nat := h.graph
def Handle.isCancelled (h : Handle) : Bool := h.cancelled
def Handle.writeLock (h : Handle) : Nat := h.lock

-- RUST graph/src/index/indexer.rs `IndexerHandle::write_lock` [PROVEN] Meta.Ixr.handle_spec
-- RUST graph/src/index/indexer.rs `IndexerHandle::is_cancelled` [PROVEN] Meta.Ixr.handle_spec
-- RUST graph/src/index/indexer.rs `IndexerHandle::get_graph` [PROVEN] Meta.Ixr.handle_spec
-- RUST graph/src/index/indexer.rs `Indexer::handle` [PROVEN] Meta.Ixr.handle_spec
/-- A handle answers as the indexer it came from, for every version: the map is not part of it. -/
theorem handle_spec (I : Ixr) (m : AMap Idx) :
    I.handle.getGraph = I.getGraph ∧ I.handle.isCancelled = I.isCancelled ∧
    I.handle.writeLock = I.writeLock ∧ { I with map := m }.handle = I.handle ∧
    I.cancel.handle.isCancelled = true ∧ I.cancel.handle.getGraph = none := by
  simp [handle, Handle.getGraph, Handle.isCancelled, Handle.writeLock, getGraph, isCancelled, writeLock, cancel]

/-! ## W4-index-1 (fixed by #2527): a range index on an attribute that already has a
fulltext index is queried through its Range field. `build_query_node` once took the
attribute's *first* field, the fulltext `s`; `range_field` (`queryField`) picks the field
whose type is `IndexType::Range`. -/

def E0 : Env := { langOk := fun _ => true, tieredOk := true, fresh := 7, freshId := 1, bumpTo := 100,
                  regenTo := 101, lower := id }
def I0 : Ixr := { map := [], cancelled := false, graph := none, lock := 0 }

/-- `Indexer::default`: no index, not cancelled, no committed graph. -/
theorem default_spec : I0.hasIndices = false ∧ I0.isCancelled = false ∧ I0.getGraph = none := by
  decide

def scenario : Option (Option Field) :=
  match createIndex E0 I0 .fulltext "L" ["s"] 0 none true with
  | .ok I1 => match createIndex E0 I1 .range "L" ["s"] 0 none true with
    | .ok I2 => some ((I2.route "L").bind (·.queryField "s"))
    | .error _ => none
  | .error _ => none

/-- `CREATE FULLTEXT INDEX FOR (n:L) ON (n.s)` then `CREATE INDEX FOR (n:L) ON (n.s)`:
both succeed and every range query on `n.s` is built against the RANGE field. -/
theorem fixed_range_after_fulltext :
    (scenario.map (·.map (fun f => f.ty))) = some (some .range) := by
  decide

/-! ### The RediSearch-only predicates (#4133)

`has_redisearch_indexes` / `has_redisearch_index` / `has_redisearch_attr` (`indexer.rs`) and
`Graph::has_redisearch_indexes` (`graph.rs`): the `has_indices` / `has_index` /
`has_indexed_attr` questions restricted to Fulltext and Vector fields. -/

-- RUST graph/src/index/indexer.rs `Indexer::has_redisearch_indexes` [PROVEN] Meta.Ixr.hasRedisearchIndexes (#4133; for the build without the `vector-index` feature: with it, a Vector field does not count): hasRedisearchIndexes_iff, hasRedisearchIndexes_imp (implies has_indices), hasRedisearchIndexes_range_only
def hasRedisearchIndexes (I : Ixr) : Bool := I.map.any (·.2.hasRedisearchField)
-- RUST graph/src/index/indexer.rs `Indexer::has_redisearch_index` [PROVEN] Meta.Ixr.hasRedisearchIndex (#4133; for the build without the `vector-index` feature: with it, a Vector field does not count): hasRedisearchIndex_spec, hasRedisearchIndex_imp (implies has_index)
def hasRedisearchIndex (I : Ixr) (l : String) : Bool := (I.map.get l).any (·.hasRedisearchField)
-- RUST graph/src/index/indexer.rs `Indexer::has_redisearch_attr` [PROVEN] Meta.Ixr.hasRedisearchAttr (#4133): hasRedisearchAttr_spec (= has_field_for_label Fulltext || Vector; any_not_range), hasRedisearchAttr_imp (implies has_indexed_attr); #4544 `in_redisearch`: hasRedisearchAttrIn_default (the default build is this model), hasRedisearchAttrIn_feature (with the `vector-index` feature, = has_field_for_label Fulltext)
def hasRedisearchAttr (I : Ixr) (l a : String) : Bool :=
  (I.map.get l).any fun x => (x.getFields a).any (·.any (·.ty != .range))

-- RUST graph/src/graph/graph.rs `Graph::has_redisearch_indexes` [PROVEN] Meta.Ixr.graphHasRedisearchIndexes (#4133, node || edge indexer): graphHasRedisearchIndexes_iff, hasRedisearchIndexes_iff
/-- `Graph::has_redisearch_indexes`: the node indexer's or the edge indexer's. -/
def graphHasRedisearchIndexes (nodes edges : Ixr) : Bool :=
  nodes.hasRedisearchIndexes || edges.hasRedisearchIndexes

theorem hasRedisearchIndexes_iff (I : Ixr) :
    I.hasRedisearchIndexes = true ↔ ∃ p ∈ I.map, p.2.hasRedisearchField = true := by
  simp [hasRedisearchIndexes]

/-- Some index holds RediSearch fields only if there is an index at all. -/
theorem hasRedisearchIndexes_imp (I : Ixr) (h : I.hasRedisearchIndexes = true) :
    I.hasIndices = true := by
  obtain ⟨p, hp, -⟩ := (hasRedisearchIndexes_iff I).1 h
  rw [hasIndices_iff]; intro e; rw [e] at hp; simp at hp

/-- An indexer of Range indexes only has no RediSearch index. -/
theorem hasRedisearchIndexes_range_only (I : Ixr)
    (h : ∀ p ∈ I.map, ∀ q ∈ p.2.fields, ∀ f ∈ q.2, f.ty = .range) :
    I.hasRedisearchIndexes = false := by
  cases e : I.hasRedisearchIndexes
  · rfl
  · obtain ⟨p, hp, hr⟩ := (hasRedisearchIndexes_iff I).1 e
    rw [Idx.hasRedisearchField_range_only p.2 (h p hp)] at hr; cases hr

theorem hasRedisearchIndex_spec (I : Ixr) (l : String) :
    I.hasRedisearchIndex l = true ↔ ∃ x, I.map.get l = some x ∧ x.hasRedisearchField = true := by
  simp only [hasRedisearchIndex]
  cases I.map.get l <;> simp

/-- `has_redisearch_index` implies `has_index`. -/
theorem hasRedisearchIndex_imp (I : Ixr) (l : String) (h : I.hasRedisearchIndex l = true) :
    I.hasIndex l = true := by
  obtain ⟨x, hx, -⟩ := (hasRedisearchIndex_spec I l).1 h
  simp [hasIndex, hx]

theorem any_not_range (fs : List Field) :
    (fs.any (·.ty != .range)) = (fs.any (·.ty == .fulltext) || fs.any (·.ty == .vector)) := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.any_cons, ih]
    generalize (fs.any fun x => x.ty == IType.fulltext) = a
    generalize (fs.any fun x => x.ty == IType.vector) = b
    cases f.ty <;> cases a <;> cases b <;> decide

/-- `has_redisearch_attr` is `has_field_for_label` for Fulltext or Vector. -/
theorem hasRedisearchAttr_spec (I : Ixr) (l a : String) :
    I.hasRedisearchAttr l a = (I.hasFieldForLabel l a .fulltext || I.hasFieldForLabel l a .vector) := by
  simp only [hasRedisearchAttr, hasFieldForLabel]
  cases I.map.get l with
  | none => rfl
  | some x =>
    simp only [Option.any_some, Idx.hasFieldWithType, Idx.getFields]
    cases x.fields.get a with
    | none => rfl
    | some fs => exact any_not_range fs

/-- `has_redisearch_attr` implies `has_indexed_attr`: a RediSearch field is an indexed one. -/
theorem hasRedisearchAttr_imp (I : Ixr) (l a : String) (h : I.hasRedisearchAttr l a = true) :
    I.hasIndexedAttr l a = true := by
  simp only [hasRedisearchAttr, hasIndexedAttr] at *
  cases hx : I.map.get l with
  | none => simp [hx] at h
  | some x =>
    simp only [hx, Option.any_some, Idx.getFields] at h
    simp only [Idx.containsField]
    cases hf : x.fields.get a <;> simp_all

/-- `has_redisearch_attr` as written since #4544, `f.ty.in_redisearch()`, in either build (`vi` = the
`vector-index` feature). -/
def hasRedisearchAttrIn (vi : Bool) (I : Ixr) (l a : String) : Bool :=
  (I.map.get l).any fun x => (x.getFields a).any (·.any (·.ty.inRedisearch vi))

/-- The default build is `hasRedisearchAttr`, which the theorems above are about. -/
theorem hasRedisearchAttrIn_default (I : Ixr) (l a : String) :
    I.hasRedisearchAttrIn false l a = I.hasRedisearchAttr l a := rfl

/-- With the `vector-index` feature, writing an attribute changes the RediSearch document only if
the attribute has a Fulltext field: a Vector field is the native index's. -/
theorem hasRedisearchAttrIn_feature (I : Ixr) (l a : String) :
    I.hasRedisearchAttrIn true l a = I.hasFieldForLabel l a .fulltext := by
  simp only [hasRedisearchAttrIn, hasFieldForLabel, IType.inRedisearch_feature]
  cases I.map.get l with
  | none => rfl
  | some x =>
    simp only [Option.any_some, Idx.hasFieldWithType, Idx.getFields]

theorem graphHasRedisearchIndexes_iff (nodes edges : Ixr) :
    graphHasRedisearchIndexes nodes edges = true ↔
      nodes.hasRedisearchIndexes = true ∨ edges.hasRedisearchIndexes = true := by
  simp [graphHasRedisearchIndexes]

end Ixr
end IndexLayer.Meta
