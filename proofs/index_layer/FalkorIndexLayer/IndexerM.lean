import FalkorIndexLayer.IndexM
import FalkorIndexLayer.Proofs
/-
# `Indexer` (`graph/src/index/indexer.rs`, origin/main 3fec7d7c9)

The `ArcSwap<HashMap<label, Arc<Index>>>` is `map : AMap Idx`; a store is a
functional update (readers see either the old or the new map, which is what
`ArcSwap` guarantees). `write_lock` is an identity (`lock`), `cancelled` and
the graph slot are plain fields. FFI results are parameters, as in `IndexM`.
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
theorem Ticket.accessors (l : String) (g : Nat) :
    (Ticket.mk l g).generationId = g ∧ (Ticket.mk l g).labelOf = l := ⟨rfl, rfl⟩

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
  bumpTo : Nat       -- `NEXT_INDEX_ID` for `bump_id`
  regenTo : Nat      -- `NEXT_INDEX_ID` for `create_index`'s own `bump_id` (#3086)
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

/-- The RS spec step of `create_index` (`indexer.rs`). Since #3751 a Range index makes no RediSearch call
(`if *index_type != IndexType::Range`): the index is left as it is. -/
def specStep (E : Env) (t : IType) (label : String) (language : Option String)
    (stopwords : Option (List String)) (fo : Option TextOpts) (x1 : Idx) (nf : AMap (List Field)) :
    Except String Idx :=
  if t = .range then .ok x1 else
  if x1.hasRsIndex then
    (if t = .vector then x1.recreateIndex label E.langOk E.tieredOk E.fresh E.bumpTo
     else x1.registerFields nf fo E.tieredOk)
  else match x1.createRsIndex label (stopwords.or x1.stopwords) (language.or x1.language) E.langOk E.fresh with
    | .error e => .error e
    | .ok x' => x'.registerFields nf fo E.tieredOk

/-- Language/stopwords defaults and progress (`indexer.rs`). -/
def finish (t : IType) (language : Option String) (stopwords : Option (List String)) (total : Nat)
    (x2 : Idx) : Idx :=
  let x3 := if x2.language.isNone && t = .fulltext then
      x2.setLanguage (some (language.getD "english"))
    else if language.isSome && x2.language.isNone then x2.setLanguage language else x2
  let x4 := if stopwords.isSome && x3.stopwords.isNone then x3.setStopwords stopwords else x3
  x4.setProgress 0 total

/-- #3086 (73077bb4a, `indexer.rs`): every field added to an existing
entry starts a new population generation (`bump_id`), after every fallible step. -/
def regen (existing : Option Idx) (g : Nat) (x : Idx) : Idx :=
  if existing.isSome then x.bumpId g else x

theorem regen_fields (ex : Option Idx) (g : Nat) (x : Idx) :
    (regen ex g x).fields = x.fields ∧ (regen ex g x).spec = x.spec ∧
    (regen ex g x).progressOf = x.progressOf := by
  unfold regen; split <;> simp [Idx.bumpId, Idx.progressOf]

/-- Everything after validation (`indexer.rs`). -/
def build (E : Env) (I : Ixr) (t : IType) (label : String) (attrs : List String) (total : Nat)
    (p : Option String × Option (List String) × Option TextOpts × Option VecOpts) : Except String Ixr :=
  let x0 := match I.map.get label with | some x => x.cloneForUpdate | none => Idx.default E.freshId
  match addAttrs t p.2.2.1 p.2.2.2 x0 [] attrs with
  | .error e => .error e
  | .ok (x1, nf) => match specStep E t label p.1 p.2.1 p.2.2.1 x1 nf with
    | .error e => .error e
    | .ok x2 =>
      let x3 := regen (I.map.get label) E.regenTo (finish t p.1 p.2.1 total x2)
      .ok { I with map := I.map.upd label x3 }

theorem finish_fields (t : IType) (l : Option String) (s : Option (List String)) (n : Nat) (x : Idx) :
    (finish t l s n x).fields = x.fields ∧ (finish t l s n x).spec = x.spec ∧
    (finish t l s n x).progressOf = (0, n) := by
  simp only [finish]; repeat' split
  all_goals simp [Idx.setLanguage, Idx.setStopwords, Idx.setProgress, Idx.progressOf]

theorem specStep_ok (E : Env) (t : IType) (label : String) (la : Option String) (st : Option (List String))
    (fo : Option TextOpts) (x1 : Idx) (nf : AMap (List Field)) (x2 : Idx)
    (hv : t = .vector → ∃ f ∈ x1.allFields, f.ty = .vector)
    (h : specStep E t label la st fo x1 nf = .ok x2) :
    x2.fields = x1.fields ∧ (t ≠ .range → x2.hasRsIndex = true) ∧ (t = .range → x2 = x1) := by
  unfold specStep at h
  by_cases hr : t = .range
  · simp only [hr, ite_true] at h; cases h; exact ⟨rfl, fun h => absurd hr h, fun _ => rfl⟩
  simp only [hr, ite_false] at h
  refine ?_
  split at h
  · next hrs =>
    split at h
    · next hvec =>
      obtain ⟨f, -, -, -, hs, -⟩ := Idx.recreateIndex_ok _ _ _ _ _ _ _ h
      refine ⟨f, fun _ => ?_, fun h => absurd h hr⟩
      -- a vector field is not Range, so the recreate leaves a spec
      obtain ⟨g, hg, hgt⟩ := hv (by simpa using hvec)
      have hany : (Idx.allFieldsOf x1.fields).any (fun f => f.ty != .range) = true := by
        simp only [List.any_eq_true]; exact ⟨g, hg, by simp [hgt]⟩
      simp [Idx.hasRsIndex, (hs hany).1]
    · obtain ⟨s, f, -⟩ := Idx.registerFields_ok _ _ _ _ _ h
      exact ⟨f, fun _ => by simp [Idx.hasRsIndex, s]; simpa [Idx.hasRsIndex] using hrs, fun h => absurd h hr⟩
  · split at h
    · cases h
    · next x' hx' =>
      obtain ⟨s1, -, f1, -⟩ := Idx.createRsIndex_ok _ _ _ _ _ _ _ hx'
      obtain ⟨s2, f2, -⟩ := Idx.registerFields_ok _ _ _ _ _ h
      exact ⟨f2.trans f1, fun _ => by simp [Idx.hasRsIndex, s2, s1], fun h => absurd h hr⟩

/-- `Indexer::create_index` (`indexer.rs`). -/
def createIndex (E : Env) (I : Ixr) (t : IType) (label : String) (attrs : List String) (total : Nat)
    (opts : Option IdxOptions) : Except String Ixr :=
  let p := optParts E.lower opts
  match preCheck (I.map.get label) t label p with
  | .error e => .error e
  | .ok () => match validate (I.map.get label) t [] attrs with
    | .error e => .error e
    | .ok () => build E I t label attrs total p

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

/-- `Indexer::drop_index` (`indexer.rs`). -/
def dropIndex (I : Ixr) (label : String) (attrs : List String) (t : IType) (total : Nat) :
    Option (Nat × Nat) × Ixr :=
  match I.map.get label with
  | none => (none, I)
  | some x0 =>
    let x := x0.cloneForUpdate
    let before := x.indexCount
    let targets := if attrs.isEmpty then (x.fields.filter (·.2.any (·.ty == t))).map (·.1) else attrs
    let (x', removed) := dropAttrs t x false targets
    let x'' := if removed then x'.setProgress 0 total else x'
    (some (before - x''.indexCount, x''.indexCount), { I with map := I.map.upd label x'' })

/-- `Indexer::remove_if_empty` (`indexer.rs`, #3856; was `remove`): erase the
entry only while it still has no fields (`index_count() == 0`), since a
`CREATE INDEX` may have re-filled it before the background drop ran. -/
def removeIfEmpty (I : Ixr) (label : String) : Ixr :=
  if (I.map.get label).any (·.indexCount == 0) then { I with map := I.map.erase label } else I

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
def recreate (E : Env) (I : Ixr) (l : String) : Except String Ixr :=
  match I.map.get l with
  | some x => do
    let y ← x.cloneForUpdate.recreateIndex l E.langOk E.tieredOk E.fresh E.bumpTo
    pure { I with map := I.map.upd l y }
  | none => .ok I
def setGraph (I : Ixr) (g : Nat) : Ixr := { I with graph := some g }
def getGraph (I : Ixr) : Option Nat := I.graph

/-! ## Theorems -/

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
    (o : Option IdxOptions) (I' : Ixr) (h : createIndex E I t l as tot o = .ok I') :
    as.Nodup ∧ ∀ a ∈ as, (I.map.get l).all (fun x => !x.hasFieldWithType a t) = true := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  next hv =>
  obtain ⟨h1, h2⟩ := validate_ok _ t [] as hv
  exact ⟨h2, fun a ha => (h1 a ha).2⟩

theorem createIndex_textopts_err (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : TextOpts) (ht : t ≠ .fulltext) (hf : (I.map.get l).any (·.hasFulltextField) = false) :
    createIndex E I t l as tot (some (.text o)) = .error "Text index options are only valid for fulltext indexes" := by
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
theorem createIndex_ok (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (I' : Ixr) (hne : as ≠ []) (h : createIndex E I t l as tot o = .ok I') :
    (∀ l', l' ≠ l → I'.map.get l' = I.map.get l') ∧
    ∃ x, I'.map.get l = some x ∧ (∀ a ∈ as, x.hasFieldWithType a t = true) ∧
      x.progressOf = (0, tot) ∧ (t ≠ .range → x.hasRsIndex = true) := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨-, hadd⟩ := addAttrs_spec t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  have hvec : t = .vector → ∃ f ∈ x1.allFields, f.ty = .vector := by
    intro ht
    obtain ⟨a0, ha0⟩ := List.exists_mem_of_ne_nil as hne
    obtain ⟨fs, hgf, f, hf, hft⟩ := (Idx.hasFieldWithType_iff x1 a0 t).1 (hadd a0 ha0)
    obtain ⟨pr, hpm, hp2⟩ := amap_get_mem _ _ _ hgf
    exact ⟨f, (Idx.allFields_mem x1 f).2 ⟨pr, hpm, hp2 ▸ hf⟩, ht ▸ hft⟩
  obtain ⟨hf2, hs2, -⟩ := specStep_ok _ _ _ _ _ _ _ _ _ hvec hx2
  cases h
  obtain ⟨ff, fs, fp⟩ := finish_fields t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2
  obtain ⟨rf, rs, rp⟩ := regen_fields (I.map.get l) E.regenTo (finish t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2)
  refine ⟨fun l' hl' => by simp [AMap.get_upd, hl'], _, by simp [AMap.get_upd], fun a ha => ?_, rp.trans fp, ?_⟩
  · rw [hft_fields x1 _ (rf.trans (ff.trans hf2))]; exact hadd a ha
  · intro ht; simp only [Idx.hasRsIndex, rs, fs]; exact hs2 ht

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

/-- **`drop_index`**: `None` exactly when the label has no index; otherwise the
reported `(dropped, remaining)` counts are `(before - after, after)`, only the
label's entry changes, and a well-formed entry stays well-formed (no attribute
is left with an empty field list). -/
theorem dropIndex_spec (I : Ixr) (l : String) (as : List String) (t : IType) (tot : Nat) :
    ((I.dropIndex l as t tot).1 = none ↔ I.map.get l = none) ∧
    (∀ l', l' ≠ l → (I.dropIndex l as t tot).2.map.get l' = I.map.get l') ∧
    (∀ x, I.map.get l = some x → WF x →
      ∃ y, (I.dropIndex l as t tot).2.map.get l = some y ∧ WF y ∧
        (I.dropIndex l as t tot).1 = some (x.indexCount - y.indexCount, y.indexCount)) := by
  unfold dropIndex
  split
  · next h => simp [h]
  · next x0 h0 =>
    refine ⟨by simp [h0], fun l' hl' => by simp [AMap.get_upd, hl'], fun x hx hw => ?_⟩
    rw [h0] at hx; cases hx
    have key : ∀ tg r, WF (dropAttrs t x0.cloneForUpdate r tg).1 := fun tg r =>
      dropAttrs_wf t tg _ r (by rw [Idx.cloneForUpdate_eq]; exact hw)
    refine ⟨_, by simp [AMap.get_upd], ?_, rfl⟩
    repeat' split
    all_goals first | exact key _ _ | (intro a gs hg; exact key _ _ a gs (by simpa [Idx.setProgress] using hg))

/-- **PROVEN** (`remove_if_empty`): a fieldless entry for `l` is erased, every
other entry (and a filled entry for `l`) is untouched. -/
theorem removeIfEmpty_spec (I : Ixr) (l l' : String) :
    (I.removeIfEmpty l).map.get l' =
      if l' = l ∧ (I.map.get l).any (·.indexCount == 0) then none else I.map.get l' := by
  unfold removeIfEmpty; split
  · next h => rw [AMap.get_erase]; by_cases hl : l' = l <;> simp [hl, h]
  · next h => simp [h]

/-- **PROVEN** (#3856): an entry a racing `CREATE INDEX` re-filled survives. -/
theorem removeIfEmpty_keeps_filled (I : Ixr) (l : String) (x : Idx)
    (hx : I.map.get l = some x) (hn : x.indexCount ≠ 0) :
    (I.removeIfEmpty l).map.get l = some x := by
  rw [removeIfEmpty_spec]; simp [hx, hn]

/-- **PROVEN**: the old `remove_spec` contract still holds on the path
`drop_index` → `drop_index_bg` with no interleaving: `drop_index` reported
`remaining = 0`, so the entry is fieldless and `remove_if_empty` erases it. -/
theorem dropIndex_removeIfEmpty_erases (I : Ixr) (l l' : String) (as : List String) (t : IType) (tot d : Nat)
    (h : (I.dropIndex l as t tot).1 = some (d, 0)) :
    ((I.dropIndex l as t tot).2.removeIfEmpty l).map.get l' =
      if l' = l then none else I.map.get l' := by
  have hs := dropIndex_spec I l as t tot
  rw [removeIfEmpty_spec]
  by_cases hl : l' = l
  · subst hl
    have hz : ((I.dropIndex l' as t tot).2.map.get l').any (·.indexCount == 0) = true := by
      unfold dropIndex at h ⊢; split
      · next h0 => simp [h0] at h
      · next x0 h0 =>
        simp only [h0, Option.some.injEq, Prod.mk.injEq] at h
        simp only [AMap.get_upd, ite_true, Option.any_some, beq_iff_eq]; exact h.2
    simp [hz]
  · simp [hl, hs.2.1 l' hl]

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

theorem getAllFields_spec (I : Ixr) (l : String) (m : AMap (List Field)) :
    (l, m) ∈ I.getAllFields ↔ ∃ x, (l, x) ∈ I.map ∧ x.isEmpty = false ∧ x.fields = m := by
  simp [getAllFields]
  constructor
  · rintro ⟨a, b, ⟨h1, h2⟩, rfl, rfl⟩; exact ⟨b, h1, h2, rfl⟩
  · rintro ⟨x, h1, h2, rfl⟩; exact ⟨l, x, ⟨h1, h2⟩, rfl, rfl⟩

/-- `index_info`: a permutation of the non-empty indexes, sorted by label
(given only that `le` is a total preorder, which `String::cmp` is). -/
theorem indexInfo_spec (I : Ixr) (le : String → String → Bool)
    (trans : ∀ a b c, le a b → le b c → le a c) (total : ∀ a b, le a b || le b a) :
    (I.indexInfo le).Perm (I.map.filter (fun p => !p.2.isEmpty)) ∧
    (I.indexInfo le).Pairwise (fun a b => le a.1 b.1) :=
  ⟨List.mergeSort_perm _ _, List.pairwise_mergeSort (le := fun (a b : String × Idx) => le a.1 b.1)
    (fun (a b c : String × Idx) h1 h2 => trans a.1 b.1 c.1 h1 h2) (fun (a b : String × Idx) => total a.1 b.1) _⟩

theorem updateProgress_spec (I : Ixr) (l l' : String) (p : Nat) :
    (I.updateProgress l p).map.get l' =
      if l' = l then (I.map.get l).map (fun x => x.setProgress p x.total) else I.map.get l' := by
  unfold updateProgress; split
  · next x hx => rw [AMap.get_upd]; by_cases h : l' = l <;> simp [h, hx]
  · next hx =>
    by_cases h : l' = l
    · subst h; simp [hx]
    · simp [h]

theorem misc (I : Ixr) (g : Nat) :
    I.writeLock = I.lock ∧ (I.cancel).isCancelled = true ∧ (I.cancel).getGraph = none ∧
    (I.setGraph g).getGraph = some g ∧ I.isCancelled = I.cancelled ∧ (I.cancel).map = I.map ∧
    (I.setGraph g).map = I.map := by
  simp [writeLock, cancel, isCancelled, getGraph, setGraph]

/-- `Indexer::recreate_index`: a no-op for an unknown label; otherwise only the
label's entry changes, to a recreated index (a fresh spec when some field is not Range, bumped
generation, same fields). -/
theorem recreate_spec (E : Env) (I I' : Ixr) (l : String) (h : I.recreate E l = .ok I') :
    (∀ l', l' ≠ l → I'.map.get l' = I.map.get l') ∧
    (∀ x, I.map.get l = some x → ∃ y, I'.map.get l = some y ∧
      ((Idx.allFieldsOf x.fields).any (fun f => f.ty != .range) = true → y.spec = some E.fresh) ∧
      y.fields = x.fields ∧ y.id = E.bumpTo) := by
  unfold recreate at h
  split at h
  · next x hx =>
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h; · cases h
    next y hy =>
    cases h
    obtain ⟨f, -, i, -, hs, -⟩ := Idx.recreateIndex_ok _ _ _ _ _ _ _ hy
    refine ⟨fun l' hl' => by simp [AMap.get_upd, hl'], fun x' hx' => ?_⟩
    rw [hx] at hx'; cases hx'
    refine ⟨y, by simp [AMap.get_upd], ?_, by rw [f, Idx.cloneForUpdate_eq], i⟩
    intro hany
    rw [Idx.cloneForUpdate_eq] at hs
    exact (hs hany).1
  · next hx => cases h; exact ⟨fun _ _ => rfl, fun x h => by rw [h] at hx; cases hx⟩

/-! ## Adding a field to an existing entry starts a new generation -/

/-- `is_ticket_current` (`indexer.rs`). -/
def isTicketCurrent (I : Ixr) (tk : Ticket) : Bool :=
  match I.map.get tk.label with | some x => x.id == tk.gen | none => false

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

theorem registerFields_id (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) (tk : Bool) (y : Idx)
    (h : x.registerFields m fo tk = .ok y) : y.id = x.id := by
  unfold Idx.registerFields at h; split at h <;> cases h; rfl

/-- The RS step keeps the generation, except a vector field added to an existing
spec, which recreates it under `bumpTo`. -/
theorem specStep_slots (E : Env) (t : IType) (label : String) (la : Option String)
    (st : Option (List String)) (fo : Option TextOpts) (x1 : Idx) (nf : AMap (List Field)) (x2 : Idx)
    (h : specStep E t label la st fo x1 nf = .ok x2) :
    (x2.slots = x1.slots ∧ x2.id = x1.id) ∨
      (x1.hasRsIndex = true ∧ x2.slots = x1.slots.bump E.bumpTo ∧ x2.id = E.bumpTo) := by
  unfold specStep at h
  by_cases hr : t = .range
  · simp only [hr, ite_true] at h; cases h; exact Or.inl ⟨rfl, rfl⟩
  simp only [hr, ite_false] at h
  split at h
  · next hrs =>
    split at h
    · obtain ⟨-, -, i, sl, -⟩ := Idx.recreateIndex_ok _ _ _ _ _ _ _ h
      exact Or.inr ⟨hrs, sl, i⟩
    · obtain ⟨-, -, -, sl, -⟩ := Idx.registerFields_ok _ _ _ _ _ h
      exact Or.inl ⟨sl, registerFields_id _ _ _ _ _ h⟩
  · split at h
    · cases h
    · next x' hx' =>
      obtain ⟨-, -, -, -, sl1, i1, -⟩ := Idx.createRsIndex_ok _ _ _ _ _ _ _ hx'
      obtain ⟨-, -, -, sl2, -⟩ := Idx.registerFields_ok _ _ _ _ _ h
      exact Or.inl ⟨sl2.trans sl1, (registerFields_id _ _ _ _ _ h).trans i1⟩

theorem finish_slots (t : IType) (l : Option String) (s : Option (List String)) (n : Nat) (x : Idx) :
    (finish t l s n x).slots = x.slots ∧ (finish t l s n x).id = x.id := by
  simp only [finish]; repeat' split
  all_goals simp [Idx.setLanguage, Idx.setStopwords, Idx.setProgress]

/-- **#3086 on main**: `create_index` on a label that already has an entry
publishes it under the fresh generation `regenTo` with no pending ticket of that
generation, and every ticket outstanding before (any generation) is still
counted, now as stale, so the old job's release stays balanced. -/
theorem createIndex_regen (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o = .ok I') :
    ∃ x, I'.map.get l = some x ∧ x.id = E.regenTo ∧ x.slots.gen = E.regenTo ∧ x.slots.cur = 0 ∧
      x.slots.cur + x.slots.stale = x0.slots.cur + x0.slots.stale := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only [hx0, Idx.cloneForUpdate_eq] at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨sl1, -, -⟩ := addAttrs_slots t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  cases h
  obtain ⟨sl3, -⟩ := finish_slots t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2
  refine ⟨regen (some x0) E.regenTo (finish t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2),
    by simp [AMap.get_upd], ?_⟩
  simp only [regen, Option.isSome_some, ite_true, Idx.bumpId, Slots.bump, sl3, true_and]
  rcases specStep_slots _ _ _ _ _ _ _ _ _ hx2 with ⟨sl2, -⟩ | ⟨-, sl2, -⟩
  · rw [sl2, sl1]; omega
  · rw [sl2, sl1]; simp [Slots.bump]; omega

/-- Hence the job `populate_index` spawns for `regenTo` passes `is_ticket_current`, and a populate job
of any generation other than `regenTo` fails it at its next batch (`createIndex_old_ticket_stale_ne`;
an earlier generation is stale exactly when it is not `regenTo`). -/
theorem createIndex_old_ticket_stale (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String)
    (tot : Nat) (o : Option IdxOptions) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o = .ok I') (g : Nat) :
    I'.isTicketCurrent ⟨l, g⟩ = (g == E.regenTo) := by
  obtain ⟨x, hx, hid, -⟩ := createIndex_regen E I t l as tot o I' x0 hx0 h
  simp only [isTicketCurrent, hx, hid]
  by_cases hg : g = E.regenTo
  · subst hg; simp only [beq_self_eq_true]
  · have : E.regenTo ≠ g := fun e => hg e.symm
    rw [beq_false_of_ne hg, beq_false_of_ne this]

/-- A populate job of a generation other than `regenTo` (in particular any earlier one) is stale. -/
theorem createIndex_old_ticket_stale_ne (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String)
    (tot : Nat) (o : Option IdxOptions) (I' : Ixr) (x0 : Idx) (hx0 : I.map.get l = some x0)
    (h : createIndex E I t l as tot o = .ok I') (g : Nat) (hg : g ≠ E.regenTo) :
    I'.isTicketCurrent ⟨l, g⟩ = false := by
  rw [createIndex_old_ticket_stale E I t l as tot o I' x0 hx0 h g]
  exact beq_false_of_ne hg

/-- A brand-new entry is not bumped: it keeps `Index::default`'s generation. -/
theorem createIndex_new_entry (E : Env) (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat)
    (o : Option IdxOptions) (I' : Ixr) (hx0 : I.map.get l = none)
    (h : createIndex E I t l as tot o = .ok I') :
    ∃ x, I'.map.get l = some x ∧ x.id = E.freshId ∧ x.slots = ⟨E.freshId, 0, 0⟩ := by
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only [hx0] at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨sl1, i1, sp1⟩ := addAttrs_slots t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  cases h
  obtain ⟨sl3, i3⟩ := finish_slots t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2
  refine ⟨regen none E.regenTo (finish t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2),
    by simp [AMap.get_upd], ?_⟩
  simp only [regen, Option.isSome_none, Bool.false_eq_true, ite_false, sl3, i3]
  rcases specStep_slots _ _ _ _ _ _ _ _ _ hx2 with ⟨sl2, i2⟩ | ⟨hrs, -, -⟩
  · rw [sl2, sl1, i2, i1]; exact ⟨rfl, rfl⟩
  · have : x1.hasRsIndex = false := by simp [Idx.hasRsIndex, sp1, Idx.default]
    rw [this] at hrs; cases hrs

/-! ## W4-index-1 (fixed by #2527): a range index on an attribute that already has a
fulltext index is queried through its Range field. `build_query_node` once took the
attribute's *first* field, the fulltext `s`; `range_field` (`queryField`) picks the field
whose type is `IndexType::Range`. -/

def E0 : Env := { langOk := fun _ => true, tieredOk := true, fresh := 7, freshId := 1, bumpTo := 100,
                  regenTo := 101, lower := id }
def I0 : Ixr := { map := [], cancelled := false, graph := none, lock := 0 }

def scenario : Option (Option Field) :=
  match createIndex E0 I0 .fulltext "L" ["s"] 0 none with
  | .ok I1 => match createIndex E0 I1 .range "L" ["s"] 0 none with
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

def hasRedisearchIndexes (I : Ixr) : Bool := I.map.any (·.2.hasRedisearchField)
def hasRedisearchIndex (I : Ixr) (l : String) : Bool := (I.map.get l).any (·.hasRedisearchField)
def hasRedisearchAttr (I : Ixr) (l a : String) : Bool :=
  (I.map.get l).any fun x => (x.getFields a).any (·.any (·.ty != .range))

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

theorem graphHasRedisearchIndexes_iff (nodes edges : Ixr) :
    graphHasRedisearchIndexes nodes edges = true ↔
      nodes.hasRedisearchIndexes = true ∨ edges.hasRedisearchIndexes = true := by
  simp [graphHasRedisearchIndexes]

end Ixr
end IndexLayer.Meta
