import FalkorIndexLayer.Meta
import FalkorIndexLayer.Model
/-
# `Index` (`graph/src/index/mod.rs`): metadata, RS spec lifecycle

The RediSearch spec is abstract: `spec : Option Nat` is the handle identity
(`None` = the former null), `rs` the list of fields registered on it. The FFI
calls that can fail are parameters (`langOk`, `tieredOk`). `Slots` and their
theorems come from `Model.lean`/`Maintenance.lean`.
-/
namespace IndexLayer.Meta
open IndexLayer (Slots)

/-- A field registered on the RS spec by `RediSearch_CreateField`. -/
inductive RsKind
  | noneTag                          -- `NONE_INDEXABLE_FIELDS` (TAG, sep `\x01`, case-sensitive)
  | text (weight : Nat) (nostem phonetic : Bool)
  | vector (metric : Option String)  -- `none` = dimension 0, params not set
  deriving DecidableEq, Repr

/-- The fulltext registration: it holds one of the spec's fulltext field ids. -/
def RsKind.isText : RsKind → Bool
  | .text .. => true
  | _ => false

structure RsReg where
  name : String
  kind : RsKind
  deriving DecidableEq, Repr

structure Idx where
  id : Nat
  spec : Option Nat
  rs : List RsReg
  fields : AMap (List Field)
  order : List String
  slots : Slots
  progress : Nat
  total : Nat
  language : Option String
  stopwords : Option (List String)
  /-- Gap closed 2026-10-20 (#3166): the stopword list the live RediSearch spec was
  *created* with (`RediSearch_IndexOptionsSetStopwords`, `mod.rs`, read by
  `RediSearch_CreateIndex`). RediSearch fixes it at creation: `register_fields`
  (`mod.rs`) adds fields to the spec and never touches it. `none` = the
  `SetStopwords(null, 0)` arm (`mod.rs`), i.e. RediSearch's own default. -/
  rsStop : Option (List String) := none
  /-- Whether the live spec was created with `RSIDXOPT_WIDE_SCHEMA` (`create_rs_index`,
  `mod.rs`), read by `RediSearch_IndexHasWideSchema` (`has_wide_spec`). RediSearch fixes it
  at creation: a narrow spec takes 32 fulltext fields, a wide one 128. -/
  rsWide : Bool := false
  /-- `deferred_fields` (`mod.rs`): fields a DDL statement added to a spec it shares
  with the published version, registered in it at publish (`register_deferred_fields`). -/
  deferred : List (AMap (List Field) × Option TextOpts) := []
  /-- `population_owed` (`mod.rs`): set by `owe_population`, read by `owes_population`; it
  stays set (later versions share the `Arc`, and `changes_since` skips an unchanged one). -/
  owed : Bool := false

namespace Idx

/-- `Default for Index` (`mod.rs`). -/
def default (id : Nat) : Idx :=
  { id, spec := none, rs := [], fields := [], order := [], slots := ⟨id, 0, 0⟩,
    progress := 0, total := 0, language := none, stopwords := none }

/-- `Index::id` (`mod.rs`). -/
def idOf (x : Idx) : Nat := x.id
/-- `Index::bump_id` (`mod.rs`), `g'` the next value of the static counter. -/
def bumpId (x : Idx) (g' : Nat) : Idx := { x with id := g', slots := x.slots.bump g' }
/-- `Index::fork_for_ddl` (`mod.rs`): a private copy of the entry for a DDL statement.
The spec (and its registered fields, creation stopwords and deferred fields) is carried
only when `share`; the copy gets fresh pending counters for the old id, then `bump_id`
(`g'` the next `NEXT_INDEX_ID`); it owes nothing. -/
def forkForDdl (x : Idx) (share : Bool) (g' : Nat) : Idx :=
  bumpId { x with spec := if share then x.spec else none, rs := if share then x.rs else [],
                  rsStop := if share then x.rsStop else none,
                  rsWide := if share then x.rsWide else false, slots := ⟨x.id, 0, 0⟩,
                  deferred := if share then x.deferred else [], owed := false } g'
/-- `defer_fields` (`mod.rs`). -/
def deferFields (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) : Idx :=
  { x with deferred := x.deferred ++ [(m, fo)] }
/-- `owe_population` (`mod.rs`): one pending ticket of this generation, and the flag. -/
def owePopulation (x : Idx) : Idx := { x with slots := x.slots.inc x.id, owed := true }
/-- `owes_population` (`mod.rs`): the flag, read (a plain `bool`, never cleared). -/
def owesPopulation (x : Idx) : Bool := x.owed
/-- `has_rs_index` (`mod.rs`). -/
def hasRsIndex (x : Idx) : Bool := x.spec.isSome
/-- `rs_ptr` (`mod.rs`): `none` is the null pointer. -/
def rsPtr (x : Idx) : Option Nat := x.spec

/-- `has_wide_spec` (`mod.rs`): a spec, created wide. -/
def hasWideSpec (x : Idx) : Bool := x.spec.isSome && x.rsWide

def hasNul (s : String) : Bool := s.toList.contains (Char.ofNat 0)

/-- `SPEC_WIDEFIELD_THRESHOLD` / `SPEC_MAX_FIELD_ID` (`redisearch/mod.rs`). -/
def specWidefieldThreshold : Nat := 32
def specMaxFieldId : Nat := 128

/-- `fulltext_field_count` (`mod.rs`): the fulltext fields of every attribute. -/
def fulltextFieldCount (x : Idx) : Nat :=
  (x.fields.flatMap (·.2)).countP (·.ty == .fulltext)

/-- `eq_ignore_ascii_case("english")`. -/
def isEnglish (l : String) : Bool := l.toList.map Char.toLower == "english".toList

/-- `create_rs_index` (`mod.rs`). Error order as in Rust (#3274): stopwords
`CString::new` (1113-1120), language `CString::new` (1127-1129), label
`CString::new` (1130), all before the options block is allocated; then
unsupported language. On success the spec is fresh and carries only
`NONE_INDEXABLE_FIELDS`, and is created with the stopword
list `stop` (`mod.rs`), recorded as `rsStop`, and wide (`RSIDXOPT_WIDE_SCHEMA`) iff the
entry has more than 32 fulltext fields (`fulltext_field_count`), recorded as `rsWide`. English (any ASCII case) is
RediSearch's default and is not passed (`language.filter(|l| !l.eq_ignore_ascii_case("english"))`). -/
def createRsIndex (x : Idx) (label : String) (stop : Option (List String)) (lang : Option String)
    (langOk : String → Bool) (fresh : Nat) : Except String Idx :=
  if (stop.getD []).any hasNul then .error "nul" else
  match lang.filter (fun l => !isEnglish l) with
  | some l => if hasNul l then .error "nul" else if hasNul label then .error "nul"
              else if !langOk l then .error s!"Language is not supported: {l}"
              else .ok { x with spec := some fresh, rs := [⟨"NONE_INDEXABLE_FIELDS", .noneTag⟩], rsStop := stop, rsWide := decide (specWidefieldThreshold < x.fulltextFieldCount) }
  | none => if hasNul label then .error "nul"
            else .ok { x with spec := some fresh, rs := [⟨"NONE_INDEXABLE_FIELDS", .noneTag⟩], rsStop := stop, rsWide := decide (specWidefieldThreshold < x.fulltextFieldCount) }

/-- The metric match of `register_fields` (`mod.rs`). -/
def metricOf (sim : Option String) : Except String String :=
  match sim.getD "euclidean" with
  | "euclidean" => .ok "L2"
  | "ip" => .ok "IP"
  | "cosine" => .ok "COSINE"
  | o => .error s!"Unknown similarity function '{o}', expected 'euclidean', 'ip', or 'cosine'"

/-- One iteration of `register_fields` (`mod.rs`). `tieredOk` is
the result of `VecSimTieredParams_Init` + `VectorFieldSetParams` (FFI). -/
def registerOne (fo : Option TextOpts) (tieredOk : Bool) (f : Field) : Except String (List RsReg) :=
  match f.ty with
  -- #3751: the native index holds Range fields; RediSearch gets no schema for them.
  | .range => .ok []
  | .fulltext =>
    let eo := fo.or f.options
    let w := (eo.bind (·.weight)).getD 1
    let ns := (eo.bind (·.nostem)).getD false
    let ph := eo.any TextOpts.phoneticEnabled
    .ok [⟨f.name, .text w ns ph⟩]
  | .vector =>
    match f.vopts with
    | some v =>
      if v.dimension > 0 then
        match metricOf v.sim with
        | .ok m => if tieredOk then .ok [⟨f.name, .vector (some m)⟩] else .error "failed to configure"
        | .error e => .error e
      else .ok [⟨f.name, .vector none⟩]
    | none => .ok [⟨f.name, .vector none⟩]

/-- The fulltext field ids `RediSearch_CreateField` hands out (FFI, `redisearch_api.c`):
past the 128th, or the 32nd in a spec created narrow, it returns `RSFIELD_INVALID`. -/
def textCap (wide : Bool) : Nat := if wide then specMaxFieldId else specWidefieldThreshold

/-- The fulltext fields registered on a spec. -/
def textCount (r : List RsReg) : Nat := r.countP (·.kind.isText)

/-- The loop of `register_fields` (`mod.rs`): `used` fulltext ids of `cap` are taken; a
fulltext field past them is refused (`field_id == RSFIELD_INVALID`, #4254). -/
def registerAll (fo : Option TextOpts) (tieredOk : Bool) (cap : Nat) :
    Nat → List Field → Except String (List RsReg)
  | _, [] => .ok []
  | used, f :: fs => match registerOne fo tieredOk f with
    | .ok r =>
      if f.ty = .fulltext ∧ cap ≤ used then
        .error s!"Fulltext field '{f.name}' exceeds the limit of {specMaxFieldId} fulltext fields"
      else match registerAll fo tieredOk cap (used + textCount r) fs with
        | .ok rs => .ok (r ++ rs)
        | .error e => .error e
    | .error e => .error e

def allFieldsOf (m : AMap (List Field)) : List Field := m.flatMap (·.2)

/-- The fields in `field_order`, attribute by attribute. -/
def orderedFields (x : Idx) : List Field := x.order.flatMap (fun a => (x.fields.get a).getD [])

/-- `register_all_fields` (`mod.rs`): `register_fields({attr: fields}, None)` per
attribute of `field_order`; the per-attribute calls concatenate to one `registerAll`. -/
def registerAllFields (x : Idx) (tieredOk : Bool) : Except String Idx :=
  match registerAll none tieredOk (textCap x.rsWide) (textCount x.rs) x.orderedFields with
  | .ok r => .ok { x with rs := x.rs ++ r }
  | .error e => .error e

/-- `register_fields` (`mod.rs`), applied to the spec. -/
def registerFields (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) (tieredOk : Bool) :
    Except String Idx :=
  match registerAll fo tieredOk (textCap x.rsWide) (textCount x.rs) (allFieldsOf m) with
  | .ok r => .ok { x with rs := x.rs ++ r }
  | .error e => .error e

/-! Field-map operations (`mod.rs`). -/
def getFields (x : Idx) (a : String) : Option (List Field) := x.fields.get a
def containsField (x : Idx) (a : String) : Bool := (x.fields.get a).isSome
def hasFieldWithType (x : Idx) (a : String) (t : IType) : Bool :=
  (x.fields.get a).any (·.any (·.ty == t))
def addFieldToExisting (x : Idx) (a : String) (f : Field) : Idx :=
  if (x.fields.get a).isSome then { x with fields := x.fields.modify a (· ++ [f]) } else x
def insertField (x : Idx) (a : String) (f : Field) : Idx :=
  { x with order := if (x.fields.get a).isSome then x.order else x.order ++ [a],
           fields := x.fields.upd a [f] }
def removeField (x : Idx) (a : String) : Bool × Idx :=
  if (x.fields.get a).isSome then (true, { x with fields := x.fields.erase a, order := x.order.filter (· != a) })
  else (false, x)
def retainFields (x : Idx) (a : String) (t : IType) : Idx :=
  { x with fields := x.fields.modify a (·.filter (·.ty != t)) }
def isEmpty (x : Idx) : Bool := x.fields.isEmpty
def fieldKeys (x : Idx) : List String := AMap.keys x.fields
def fieldsOf (x : Idx) : AMap (List Field) := x.fields
def fieldOrder (x : Idx) : List String := x.order
def allFields (x : Idx) : List Field := allFieldsOf x.fields
def hasFulltextField (x : Idx) : Bool := x.fields.any (·.2.any (·.ty == .fulltext))
def setProgress (x : Idx) (p t : Nat) : Idx := { x with progress := p, total := t }
def progressOf (x : Idx) : Nat × Nat := (x.progress, x.total)
def languageOf (x : Idx) : Option String := x.language
def setLanguage (x : Idx) (l : Option String) : Idx := { x with language := l }
def stopwordsOf (x : Idx) : Option (List String) := x.stopwords
def setStopwords (x : Idx) (s : Option (List String)) : Idx := { x with stopwords := s }
/-- `memory_usage` (`mod.rs`); `mem` = `RediSearch_MemUsage` (FFI). -/
def memoryUsage (x : Idx) (mem : Nat → Nat) : Nat := match x.spec with | none => 0 | some s => mem s
/-- `index_count` (`mod.rs`). -/
def indexCount (x : Idx) : Nat := (x.fields.map (·.2.length)).sum

/-- `range_field` (`mod.rs`): the field every range-family query (`build_query_node`,
`build_numeric_range_node`, `build_string_range_node`) targets for attribute `a`:
`self.fields.get(key)?.iter().find(|field| field.ty == IndexType::Range)`. -/
def queryField (x : Idx) (a : String) : Option Field :=
  (x.fields.get a).bind (·.find? (·.ty == .range))

/-- The queried field is always a Range field, whatever other fields `a` carries. -/
theorem queryField_range (x : Idx) (a : String) (f : Field) (h : x.queryField a = some f) :
    f.ty = .range := by
  unfold queryField at h
  cases hg : x.fields.get a with
  | none => simp [hg] at h
  | some fs =>
    simp only [hg, Option.bind_some] at h
    have := List.find?_some h
    simpa using this

/-- It is the first Range field among `a`'s fields; none only when `a` has none. -/
theorem queryField_none (x : Idx) (a : String) :
    x.queryField a = none ↔ ∀ fs, x.fields.get a = some fs → ∀ f ∈ fs, f.ty ≠ .range := by
  unfold queryField
  cases hg : x.fields.get a with
  | none => simp
  | some fs => simp [List.find?_eq_none]

/-- `recreate_index` (`mod.rs`): drop this generation's spec reference (`spec = None`, so nothing is
registered on it); only if some field is not Range (RediSearch holds Fulltext and Vector alone, #3751) create
a fresh spec and register every field; then bump the generation either way. -/
def recreateIndex (x : Idx) (label : String) (langOk : String → Bool) (tieredOk : Bool)
    (fresh g' : Nat) : Except String Idx :=
  let x0 : Idx := { x with spec := none, rs := [] }
  if (allFieldsOf x0.fields).any (fun f => f.ty != .range) then
    match createRsIndex x0 label x.stopwords x.language langOk fresh with
    | .error e => .error e
    | .ok x2 => match registerAllFields x2 tieredOk with
      | .error e => .error e
      | .ok x3 => .ok (x3.bumpId g')
  else .ok (x0.bumpId g')

/-! ## Theorems -/

-- RUST graph/src/index/mod.rs `<Index as Default>::default` [PROVEN] Meta.Idx.default_spec, default_inv
-- RUST graph/src/index/indexer.rs `<Indexer as Default>::default` [PROVEN] Meta.Ixr.default_spec (I0)
theorem default_spec (id : Nat) :
    (default id).spec = none ∧ (default id).fields = [] ∧ (default id).order = [] ∧
    (default id).slots = ⟨id, 0, 0⟩ ∧ (default id).slots.countFor id = 0 := by
  simp [default, Slots.countFor]

-- RUST graph/src/index/mod.rs `Document::id` [PROVEN] Meta.Idx.idOf_spec (Document.id = id/edge_id; Iter.delKey_spec)
-- RUST graph/src/index/mod.rs `Index::id` [PROVEN] Meta.Idx.idOf_spec
theorem idOf_spec (x : Idx) : x.idOf = x.id := rfl

theorem bumpId_spec (x : Idx) (g' : Nat) :
    (x.bumpId g').id = g' ∧ (x.bumpId g').slots = { gen := g', cur := 0, stale := x.slots.stale + x.slots.cur } ∧
    (x.bumpId g').fields = x.fields ∧ (x.bumpId g').spec = x.spec := ⟨rfl, rfl, rfl, rfl⟩

-- RUST graph/src/index/mod.rs `Index::fork_for_ddl` [PROVEN] Meta.Idx.forkForDdl_spec (spec kept only when shared; counters reset; new id); Meta.Ixr.createIndex_regen, createIndex_slots, createIndex_old_ticket_stale
/-- `fork_for_ddl`: the same metadata under the new generation `g'` with no pending
ticket (of any generation); the spec only when shared; owes nothing. -/
theorem forkForDdl_spec (x : Idx) (sh : Bool) (g' : Nat) :
    (x.forkForDdl sh g').id = g' ∧ (x.forkForDdl sh g').slots = ⟨g', 0, 0⟩ ∧
    (x.forkForDdl sh g').fields = x.fields ∧ (x.forkForDdl sh g').order = x.order ∧
    (x.forkForDdl sh g').language = x.language ∧ (x.forkForDdl sh g').stopwords = x.stopwords ∧
    (x.forkForDdl sh g').spec = (if sh then x.spec else none) ∧
    (sh = true → (x.forkForDdl sh g').rsStop = x.rsStop) ∧ (x.forkForDdl sh g').owed = false := by
  cases sh <;> simp [forkForDdl, bumpId, Slots.bump]

/-- A shared fork has the spec's wide flag (it lives in the spec); an unshared one has no
spec, so `has_wide_spec` is `false`. -/
theorem forkForDdl_wide (x : Idx) (sh : Bool) (g' : Nat) :
    (x.forkForDdl sh g').hasWideSpec = (sh && x.hasWideSpec) := by
  cases sh <;> simp [forkForDdl, bumpId, hasWideSpec]

-- RUST graph/src/index/mod.rs `Index::owe_population` [PROVEN] Meta.Idx.owePopulation_spec; Meta.Ixr.createIndex_owed, dropIndex_rebuilt_owes
theorem owePopulation_spec (x : Idx) :
    x.owePopulation.slots = x.slots.inc x.id ∧ x.owePopulation.owed = true ∧
    x.owePopulation.fields = x.fields ∧ x.owePopulation.spec = x.spec ∧ x.owePopulation.id = x.id := by
  simp [owePopulation]

-- RUST graph/src/index/mod.rs `Index::defer_fields` [PROVEN] Meta.Idx.deferFields_spec
/-- `defer_fields` only queues the fields: the shared spec, its registrations and the
entry's fields are untouched until publish (`registerDeferred`). -/
theorem deferFields_spec (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) :
    (x.deferFields m fo).deferred = x.deferred ++ [(m, fo)] ∧ (x.deferFields m fo).spec = x.spec ∧
    (x.deferFields m fo).rs = x.rs ∧ (x.deferFields m fo).rsStop = x.rsStop ∧
    (x.deferFields m fo).fields = x.fields ∧ (x.deferFields m fo).slots = x.slots := by
  simp [deferFields]

-- RUST graph/src/index/mod.rs `Index::owes_population` [PROVEN] Meta.Idx.owesPopulation_spec; Meta.Ixr.changesSince_owed, changesSince_once (read, never cleared: reported only when the Arc changed)
/-- `owes_population` reports the flag `owe_population` set: `true` on an entry built owing
its population, `false` on a fresh fork (`forkForDdl_spec`) or a default entry. -/
theorem owesPopulation_spec (x : Idx) (g : Nat) :
    x.owesPopulation = x.owed ∧ x.owePopulation.owesPopulation = true ∧
    (default g).owesPopulation = false := by
  simp [owesPopulation, owePopulation, default]

-- RUST graph/src/index/mod.rs `Index::has_rs_index` [PROVEN] Meta.Idx.hasRsIndex_spec
-- RUST graph/src/index/mod.rs `Index::rs_ptr` [PROVEN] Meta.Idx.hasRsIndex_spec (rsPtr)
theorem hasRsIndex_spec (x : Idx) : x.hasRsIndex = true ↔ x.rsPtr ≠ none := by
  cases h : x.spec <;> simp [hasRsIndex, rsPtr, h]

-- RUST graph/src/index/mod.rs `Index::create_rs_index` [PROVEN] Meta.Idx.createRsIndex_shape, createRsIndex_ok, createRsIndex_lang_err_cleanLabel (FFI create = fresh handle; English in any case is not passed; #3274: label NUL is reported before an unsupported language); records the spec's stopword list as Idx.rsStop (IndexGaps.createRsIndex_stop); #4254: created wide (RSIDXOPT_WIDE_SCHEMA) iff more than 32 fulltext fields, recorded as Idx.rsWide: createRsIndex_wide
/-- What `create_rs_index` does on success, for any FFI: a fresh spec with only
`NONE_INDEXABLE_FIELDS`, metadata and generation kept; the language it passed is supported. -/
theorem createRsIndex_shape (x : Idx) (label : String) (stop : Option (List String)) (lang : Option String)
    (langOk : String → Bool) (fresh : Nat) (y : Idx) (h : createRsIndex x label stop lang langOk fresh = .ok y) :
    y.spec = some fresh ∧ y.rs = [⟨"NONE_INDEXABLE_FIELDS", .noneTag⟩] ∧ y.fields = x.fields ∧
    y.order = x.order ∧ y.slots = x.slots ∧ y.id = x.id ∧
    ((lang.filter (fun l => !isEnglish l)).all langOk) = true := by
  unfold createRsIndex at h
  split at h; · cases h
  split at h
  · split at h; · cases h
    split at h; · cases h
    split at h; · cases h
    next l hl _ _ h2 => cases h; simp_all
  · split at h; · cases h
    next hl _ => cases h; simp [hl]

/-- `hEn`: RediSearch supports English (`RSLanguage_Find` is case-insensitive), the
language the code no longer passes it. -/
theorem createRsIndex_ok (x : Idx) (label : String) (stop : Option (List String)) (lang : Option String)
    (langOk : String → Bool) (fresh : Nat) (y : Idx) (h : createRsIndex x label stop lang langOk fresh = .ok y)
    (hEn : ∀ l, isEnglish l = true → langOk l = true) :
    y.spec = some fresh ∧ y.rs = [⟨"NONE_INDEXABLE_FIELDS", .noneTag⟩] ∧ y.fields = x.fields ∧
    y.order = x.order ∧ y.slots = x.slots ∧ y.id = x.id ∧ (lang.all langOk) = true := by
  have hs := createRsIndex_shape x label stop lang langOk fresh y h
  refine ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2.1, hs.2.2.2.2.2.1, ?_⟩
  cases hl : lang with
  | none => rfl
  | some l =>
    by_cases he : isEnglish l = true
    · simp [hEn l he]
    · have := hs.2.2.2.2.2.2
      simp [hl, Option.filter, he] at this
      simpa using this

/-- What still holds on the new code: an unsupported language is reported when
the stopwords, language and label are all NUL-free. -/
theorem createRsIndex_lang_err_cleanLabel (x : Idx) (label : String) (stop : Option (List String))
    (l : String) (langOk : String → Bool) (fresh : Nat) (h1 : (stop.getD []).any hasNul = false)
    (h2 : hasNul l = false) (h4 : hasNul label = false) (h3 : langOk l = false)
    (hEn : ∀ l, isEnglish l = true → langOk l = true) :
    createRsIndex x label stop (some l) langOk fresh = .error s!"Language is not supported: {l}" := by
  have he : isEnglish l = false := by
    cases h : isEnglish l
    · rfl
    · rw [hEn l h] at h3; cases h3
  simp [createRsIndex, Option.filter, h1, h2, h3, h4, he]

theorem metricOf_ok (sim : Option String) (m : String) (h : metricOf sim = .ok m) :
    sim.getD "euclidean" ∈ ["euclidean", "ip", "cosine"] := by
  unfold metricOf at h; split at h <;> simp_all

-- RUST graph/src/index/mod.rs `Index::register_fields` [PROVEN] Meta.Idx.registerOne_range (#3751: Range = ok [], no RediSearch schema)/_text/_vector_err, registerAll_ok, registerFields_ok, metricOf_ok; never changes the spec stopwords (IndexGaps.registerFields_stop); phonetic flag = TextOpts.phoneticEnabled: registerOne_text; #4254: a fulltext field past the spec's ids (32 narrow, 128 wide; RediSearch_CreateField = RSFIELD_INVALID) is an error: registerAll_full, registerAll_cap, registerOne_textCount, registerFields_cap
/-- `register_fields` registers **nothing** for a Range field (#3751): the native index holds it, and
RediSearch gets no schema for it. -/
theorem registerOne_range (fo : Option TextOpts) (tk : Bool) (n : String) (o : Option TextOpts) :
    registerOne fo tk (Field.new n .range o) = .ok [] := by
  simp [registerOne, Field.new]

/-- Fulltext: the per-call options win over the field's own, weight defaults to
1, phonetic is on iff the code is not absent, empty or C's `"no"` (`phonetic_enabled`, #3514). -/
theorem registerOne_text (fo : Option TextOpts) (tk : Bool) (f : Field) (h : f.ty = .fulltext) :
    registerOne fo tk f = .ok [⟨f.name, .text (((fo.or f.options).bind (·.weight)).getD 1)
      (((fo.or f.options).bind (·.nostem)).getD false)
      ((fo.or f.options).any TextOpts.phoneticEnabled)⟩] := by
  simp [registerOne, h]

theorem registerOne_vector_err (fo : Option TextOpts) (tk : Bool) (f : Field) (v : VecOpts)
    (h : f.ty = .vector) (hv : f.vopts = some v) (hd : v.dimension > 0) (e : String)
    (he : metricOf v.sim = .error e) : registerOne fo tk f = .error e := by
  simp [registerOne, h, hv, hd, he]

theorem registerAll_ok (fo : Option TextOpts) (tk : Bool) (cap : Nat) :
    ∀ (n : Nat) (fs : List Field) (r : List RsReg), registerAll fo tk cap n fs = .ok r →
      ∀ f ∈ fs, ∃ rf, registerOne fo tk f = .ok rf ∧ ∀ g ∈ rf, g ∈ r
  | _, [], _, _ => by simp
  | n, f :: fs, r, h => by
    simp only [registerAll] at h
    split at h
    · next r1 h1 =>
      split at h; · cases h
      split at h
      · next rs h2 =>
        cases h
        intro g hg
        rcases List.mem_cons.mp hg with rfl | hg
        · exact ⟨r1, h1, fun x hx => List.mem_append_left _ hx⟩
        · obtain ⟨rf, h3, h4⟩ := registerAll_ok fo tk cap _ fs rs h2 g hg
          exact ⟨rf, h3, fun x hx => List.mem_append_right _ (h4 x hx)⟩
      · cases h
    · cases h

/-- A fulltext field yields one fulltext registration, any other field none. -/
theorem registerOne_textCount (fo : Option TextOpts) (tk : Bool) (f : Field) (r : List RsReg)
    (h : registerOne fo tk f = .ok r) : textCount r = if f.ty = .fulltext then 1 else 0 := by
  unfold registerOne at h
  split at h
  · cases h; next hty => simp [textCount, hty]
  · cases h; next hty => simp [textCount, hty, RsKind.isText]
  · next hty =>
    simp only [hty]
    split at h
    · split at h
      · split at h
        · split at h <;> cases h; simp [textCount, RsKind.isText]
        · cases h
      · cases h; simp [textCount, RsKind.isText]
    · cases h; simp [textCount, RsKind.isText]

/-- **#4254, the field limit**: `register_fields` never takes a spec past its fulltext
field ids: from `n ≤ cap` used ids, a successful loop uses at most `cap`. -/
theorem registerAll_cap (fo : Option TextOpts) (tk : Bool) (cap : Nat) :
    ∀ (n : Nat) (fs : List Field) (r : List RsReg), registerAll fo tk cap n fs = .ok r →
      n ≤ cap → n + textCount r ≤ cap
  | _, [], r, h, hn => by simp [registerAll] at h; subst h; simpa [textCount] using hn
  | n, f :: fs, r, h, hn => by
    simp only [registerAll] at h
    split at h
    · next r1 h1 =>
      split at h; · cases h
      next hlim =>
      split at h
      · next rs h2 =>
        cases h
        have ht := registerOne_textCount fo tk f r1 h1
        have hn' : n + textCount r1 ≤ cap := by
          rw [ht]; split
          · next hf => have : ¬ cap ≤ n := fun hc => hlim ⟨hf, hc⟩
                       omega
          · omega
        have := registerAll_cap fo tk cap _ fs rs h2 hn'
        simp only [textCount, List.countP_append] at this ⊢
        omega
      · cases h
    · cases h

/-- A fulltext field past the spec's ids is refused (`RSFIELD_INVALID`), with
`register_fields`' message. -/
theorem registerAll_full (fo : Option TextOpts) (tk : Bool) (cap n : Nat) (f : Field) (fs : List Field)
    (hf : f.ty = .fulltext) (hn : cap ≤ n) :
    registerAll fo tk cap n (f :: fs) =
      .error s!"Fulltext field '{f.name}' exceeds the limit of {specMaxFieldId} fulltext fields" := by
  simp [registerAll, registerOne, hf, hn]

-- RUST graph/src/index/mod.rs `Index::has_wide_spec` [PROVEN] Meta.Idx.hasWideSpec_spec, forkForDdl_wide (RediSearch_IndexHasWideSchema = the flag the spec was created with, Idx.rsWide)
/-- `has_wide_spec`: `false` with no spec, else the flag the spec was created with. -/
theorem hasWideSpec_spec (x : Idx) : x.hasWideSpec = (x.hasRsIndex && x.rsWide) := rfl

-- RUST graph/src/index/mod.rs `Index::fulltext_field_count` [PROVEN] Meta.Idx.fulltextFieldCount_spec
/-- `fulltext_field_count`: the fulltext fields over all attributes. -/
theorem fulltextFieldCount_spec (x : Idx) :
    x.fulltextFieldCount = (allFieldsOf x.fields).countP (·.ty == .fulltext) := rfl

/-- `register_fields` only appends to the spec's registrations. -/
theorem registerFields_eq (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) (tk : Bool) (y : Idx)
    (h : registerFields x m fo tk = .ok y) : ∃ r, y = { x with rs := x.rs ++ r } := by
  unfold registerFields at h
  split at h
  · next r _ => cases h; exact ⟨r, rfl⟩
  · cases h

theorem registerFields_ok (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) (tk : Bool) (y : Idx)
    (h : registerFields x m fo tk = .ok y) :
    y.spec = x.spec ∧ y.fields = x.fields ∧ y.order = x.order ∧ y.slots = x.slots ∧
    (∀ r ∈ x.rs, r ∈ y.rs) ∧
    ∀ f ∈ allFieldsOf m, ∃ rf, registerOne fo tk f = .ok rf ∧ ∀ g ∈ rf, g ∈ y.rs := by
  unfold registerFields at h
  split at h
  · next r hr =>
    cases h
    refine ⟨rfl, rfl, rfl, rfl, fun r h => List.mem_append_left _ h, fun f hf => ?_⟩
    obtain ⟨rf, h1, h2⟩ := registerAll_ok fo tk _ _ _ r hr f hf
    exact ⟨rf, h1, fun g hg => List.mem_append_right _ (h2 g hg)⟩
  · cases h

/-- **#4254**: `register_fields` keeps a spec within its fulltext field ids (32 narrow,
128 wide), and never changes whether it is wide. -/
theorem registerFields_cap (x : Idx) (m : AMap (List Field)) (fo : Option TextOpts) (tk : Bool) (y : Idx)
    (h : registerFields x m fo tk = .ok y) (hx : textCount x.rs ≤ textCap x.rsWide) :
    textCount y.rs ≤ textCap y.rsWide ∧ y.rsWide = x.rsWide := by
  unfold registerFields at h
  split at h
  · next r hr =>
    cases h
    have := registerAll_cap fo tk _ _ _ r hr hx
    simp only [textCount, List.countP_append] at this ⊢
    exact ⟨this, trivial⟩
  · cases h

/-- `create_rs_index` creates the spec wide exactly when the entry has more than 32
fulltext fields, with no fulltext field registered yet. -/
theorem createRsIndex_wide (x : Idx) (label : String) (stop : Option (List String)) (lang : Option String)
    (langOk : String → Bool) (fresh : Nat) (y : Idx) (h : createRsIndex x label stop lang langOk fresh = .ok y) :
    y.rsWide = decide (specWidefieldThreshold < x.fulltextFieldCount) ∧ textCount y.rs = 0 ∧
    y.hasWideSpec = decide (specWidefieldThreshold < x.fulltextFieldCount) := by
  unfold createRsIndex at h
  split at h; · cases h
  split at h
  · split at h; · cases h
    split at h; · cases h
    split at h; · cases h
    cases h; simp [textCount, RsKind.isText, hasWideSpec]
  · split at h; · cases h
    cases h; simp [textCount, RsKind.isText, hasWideSpec]

-- RUST graph/src/index/mod.rs `Index::register_all_fields` [PROVEN] Meta.Idx.registerAllFields_ok (in field_order, every field registered; stopwords untouched)
theorem registerAllFields_ok (x : Idx) (tk : Bool) (y : Idx) (h : x.registerAllFields tk = .ok y) :
    y.spec = x.spec ∧ y.fields = x.fields ∧ y.order = x.order ∧ y.slots = x.slots ∧ y.id = x.id ∧
    y.rsStop = x.rsStop ∧ y.stopwords = x.stopwords ∧ (∀ r ∈ x.rs, r ∈ y.rs) ∧
    ∀ f ∈ x.orderedFields, ∃ rf, registerOne none tk f = .ok rf ∧ ∀ g ∈ rf, g ∈ y.rs := by
  unfold registerAllFields at h
  split at h
  · next r hr =>
    cases h
    refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun r h => List.mem_append_left _ h, fun f hf => ?_⟩
    obtain ⟨rf, h1, h2⟩ := registerAll_ok none tk _ _ _ r hr f hf
    exact ⟨rf, h1, fun g hg => List.mem_append_right _ (h2 g hg)⟩
  · cases h

theorem amap_get_of_mem {β : Type} : ∀ (m : AMap β) (p : String × β),
    (AMap.keys m).Nodup → p ∈ m → m.get p.1 = some p.2
  | [], _, _, h => by cases h
  | q :: m, p, hn, h => by
    simp only [AMap.keys, List.map_cons, List.nodup_cons] at hn
    rw [AMap.get_cons]
    rcases List.mem_cons.mp h with rfl | h
    · simp
    · have hne : q.1 ≠ p.1 := by
        intro e; apply hn.1; rw [e]; exact List.mem_map_of_mem h
      simp only [hne, ite_false]
      exact amap_get_of_mem m p hn.2 h

/-! Field map -/

-- RUST graph/src/index/mod.rs `Index::get_fields` [PROVEN] Meta.Idx.getFields_spec
theorem getFields_spec (x : Idx) (a : String) : x.getFields a = x.fields.get a := rfl
-- RUST graph/src/index/mod.rs `Index::contains_field` [PROVEN] Meta.Idx.containsField_iff
-- RUST graph/src/index/mod.rs `Index::field_keys` [PROVEN] Meta.Idx.containsField_iff (fieldKeys)
theorem containsField_iff (x : Idx) (a : String) : x.containsField a = true ↔ a ∈ x.fieldKeys :=
  AMap.get_isSome _ _
-- RUST graph/src/index/mod.rs `Index::has_field_with_type` [PROVEN] Meta.Idx.hasFieldWithType_iff
theorem hasFieldWithType_iff (x : Idx) (a : String) (t : IType) :
    x.hasFieldWithType a t = true ↔ ∃ fs, x.fields.get a = some fs ∧ ∃ f ∈ fs, f.ty = t := by
  unfold hasFieldWithType; cases x.fields.get a <;> simp
-- RUST graph/src/index/mod.rs `Index::has_fulltext_field` [PROVEN] Meta.Idx.hasFulltextField_iff
theorem hasFulltextField_iff (x : Idx) :
    x.hasFulltextField = true ↔ ∃ p ∈ x.fields, ∃ f ∈ p.2, f.ty = .fulltext := by
  simp [hasFulltextField]
-- RUST graph/src/index/mod.rs `Index::all_fields` [PROVEN] Meta.Idx.allFields_mem
theorem allFields_mem (x : Idx) (f : Field) : f ∈ x.allFields ↔ ∃ p ∈ x.fields, f ∈ p.2 := by
  simp [allFields, allFieldsOf]
theorem sum_len (m : AMap (List Field)) : (m.map (·.2.length)).sum = (allFieldsOf m).length := by
  induction m with
  | nil => rfl
  | cons p m ih =>
    simp only [allFieldsOf] at *
    simp only [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append, ih]
-- RUST graph/src/index/mod.rs `Index::index_count` [PROVEN] Meta.Idx.indexCount_eq
theorem indexCount_eq (x : Idx) : x.indexCount = x.allFields.length := sum_len _
-- RUST graph/src/index/mod.rs `Index::is_empty` [PROVEN] Meta.Idx.isEmpty_iff
theorem isEmpty_iff (x : Idx) : x.isEmpty = true ↔ x.fieldKeys = [] := by
  simp [isEmpty, fieldKeys, AMap.keys]
theorem accessors (x : Idx) : x.fieldsOf = x.fields ∧ x.fieldOrder = x.order ∧
    x.progressOf = (x.progress, x.total) ∧ x.languageOf = x.language ∧ x.stopwordsOf = x.stopwords :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩
-- RUST graph/src/index/mod.rs `Index::set_progress` [PROVEN] Meta.Idx.setters, accessors
-- RUST graph/src/index/mod.rs `Index::progress` [PROVEN] Meta.Idx.setters, accessors
-- RUST graph/src/index/mod.rs `Index::language` [PROVEN] Meta.Idx.setters, accessors
-- RUST graph/src/index/mod.rs `Index::set_language` [PROVEN] Meta.Idx.setters, accessors
-- RUST graph/src/index/mod.rs `Index::stopwords` [PROVEN] Meta.Idx.setters, accessors
-- RUST graph/src/index/mod.rs `Index::set_stopwords` [PROVEN] Meta.Idx.setters, accessors
theorem setters (x : Idx) (p t : Nat) (l : Option String) (s : Option (List String)) :
    (x.setProgress p t).progressOf = (p, t) ∧ (x.setLanguage l).languageOf = l ∧
    (x.setStopwords s).stopwordsOf = s ∧ (x.setProgress p t).fields = x.fields ∧
    (x.setLanguage l).fields = x.fields ∧ (x.setStopwords s).fields = x.fields := by
  simp [setProgress, progressOf, setLanguage, languageOf, setStopwords, stopwordsOf]
-- RUST graph/src/index/mod.rs `Index::memory_usage` [PROVEN] Meta.Idx.memoryUsage_spec (RediSearch_MemUsage passthrough)
-- RUST graph/src/index/indexer.rs `Indexer::memory_usage` [PROVEN] Meta.Ixr.memoryUsage_spec
theorem memoryUsage_spec (x : Idx) (mem : Nat → Nat) :
    x.memoryUsage mem = if h : x.spec.isSome then mem (x.spec.get h) else 0 := by
  cases hs : x.spec <;> simp [memoryUsage, hs]

-- RUST graph/src/index/mod.rs `Index::add_field_to_existing` [PROVEN] Meta.Idx.addFieldToExisting_get, addFieldToExisting_inv
theorem addFieldToExisting_get (x : Idx) (a b : String) (f : Field) :
    (x.addFieldToExisting a f).fields.get b = if b = a then (x.fields.get b).map (· ++ [f]) else x.fields.get b := by
  unfold addFieldToExisting; split
  · exact AMap.get_modify x.fields a b (· ++ [f])
  · next h =>
    by_cases hb : b = a
    · subst hb
      have : x.fields.get b = none := by simpa using h
      simp [this]
    · simp [hb]
-- RUST graph/src/index/mod.rs `Index::insert_field` [PROVEN] Meta.Idx.insertField_get, insertField_inv (field_order = keys, nodup)
theorem insertField_get (x : Idx) (a b : String) (f : Field) :
    (x.insertField a f).fields.get b = if b = a then some [f] else x.fields.get b := AMap.get_upd _ _ _ _
-- RUST graph/src/index/mod.rs `Index::remove_field` [PROVEN] Meta.Idx.removeField_spec, removeField_inv
theorem removeField_spec (x : Idx) (a b : String) :
    (x.removeField a).1 = x.containsField a ∧
    (x.removeField a).2.fields.get b = if b = a then none else x.fields.get b := by
  unfold removeField containsField; split
  · next h => simp [h, AMap.get_erase]
  · next h =>
    refine ⟨by simp at h; simp [h], ?_⟩
    by_cases hb : b = a
    · subst hb; simp at h; simp [h]
    · simp [hb]
-- RUST graph/src/index/mod.rs `Index::retain_fields` [PROVEN] Meta.Idx.retainFields_get, retainFields_inv, IndexerM.retain_nonempty
theorem retainFields_get (x : Idx) (a b : String) (t : IType) :
    (x.retainFields a t).fields.get b =
      if b = a then (x.fields.get b).map (·.filter (·.ty != t)) else x.fields.get b := AMap.get_modify _ _ _ _

/-! ## The `field_order` invariant: it lists exactly the keys, once each. -/

def Inv (x : Idx) : Prop :=
  (AMap.keys x.fields).Nodup ∧ x.order.Nodup ∧ ∀ a, a ∈ x.order ↔ a ∈ AMap.keys x.fields

theorem default_inv (id : Nat) : Inv (default id) := by simp [Inv, default, AMap.keys]

theorem insertField_inv (x : Idx) (a : String) (f : Field) (h : Inv x) : Inv (x.insertField a f) := by
  obtain ⟨h1, h2, h3⟩ := h
  have hk := AMap.get_isSome x.fields a
  by_cases hs : a ∈ AMap.keys x.fields
  · have e1 : (x.insertField a f).order = x.order := by simp [insertField, hk.mpr hs]
    have e2 : AMap.keys (x.insertField a f).fields = AMap.keys x.fields := by
      simp only [insertField]; rw [AMap.keys_upd, ite_eq_left hs]
    refine ⟨?_, ?_, fun b => ?_⟩
    · rw [e2]; exact h1
    · rw [e1]; exact h2
    · rw [e1, e2]; exact h3 b
  · have hn : (x.fields.get a).isSome = false := by
      cases hh : (x.fields.get a).isSome
      · rfl
      · exact absurd (hk.mp hh) hs
    have e1 : (x.insertField a f).order = x.order ++ [a] := by simp [insertField, hn]
    have e2 : AMap.keys (x.insertField a f).fields = AMap.keys x.fields ++ [a] := by
      simp only [insertField]; rw [AMap.keys_upd, ite_eq_right hs]
    refine ⟨?_, ?_, fun b => ?_⟩
    · rw [e2]; exact List.nodup_append.mpr ⟨h1, by simp, by simp; intro y hy hya; subst hya; exact hs hy⟩
    · rw [e1]; exact List.nodup_append.mpr ⟨h2, by simp, by simp; intro y hy hya; subst hya; exact hs ((h3 y).mp hy)⟩
    · rw [e1, e2]; simp [h3 b]

theorem removeField_inv (x : Idx) (a : String) (h : Inv x) : Inv (x.removeField a).2 := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold removeField; split
  · refine ⟨AMap.nodup_keys_erase _ _ h1, h2.filter _, fun b => ?_⟩
    rw [AMap.keys_erase]; simp [h3 b]
  · exact ⟨h1, h2, h3⟩

theorem addFieldToExisting_inv (x : Idx) (a : String) (f : Field) (h : Inv x) :
    Inv (x.addFieldToExisting a f) := by
  unfold addFieldToExisting; split
  · obtain ⟨h1, h2, h3⟩ := h
    exact ⟨by rw [AMap.keys_modify]; exact h1, h2, fun b => by rw [AMap.keys_modify]; exact h3 b⟩
  · exact h

theorem retainFields_inv (x : Idx) (a : String) (t : IType) (h : Inv x) : Inv (x.retainFields a t) := by
  obtain ⟨h1, h2, h3⟩ := h
  exact ⟨by simp only [retainFields]; rw [AMap.keys_modify]; exact h1, h2,
    fun b => by simp only [retainFields]; rw [AMap.keys_modify]; exact h3 b⟩

-- RUST graph/src/index/mod.rs `Index::recreate_index` [PROVEN] Meta.Idx.recreateIndex_ok (fields/order/id kept, ticket generation bumped), recreateIndex_fields, recreateIndex_range_only (#3751: no RS index for a Range-only label)
/-- `recreate_index`, whatever the fields: the metadata is unchanged and the generation is bumped (so stale
populate workers bail: `Maintenance.bump_fresh`). -/
theorem recreateIndex_ok (x : Idx) (label : String) (langOk : String → Bool) (tk : Bool)
    (fresh g' : Nat) (y : Idx) (h : recreateIndex x label langOk tk fresh g' = .ok y) (hi : Inv x) :
    y.fields = x.fields ∧ y.order = x.order ∧ y.id = g' ∧ y.slots = x.slots.bump g' ∧
    ((allFieldsOf x.fields).any (fun f => f.ty != .range) = true →
      y.spec = some fresh ∧ ⟨"NONE_INDEXABLE_FIELDS", .noneTag⟩ ∈ y.rs ∧
      ∀ f ∈ x.allFields, ∃ rf, registerOne none tk f = .ok rf ∧ ∀ g ∈ rf, g ∈ y.rs) ∧
    ((allFieldsOf x.fields).any (fun f => f.ty != .range) = false → y.spec = none ∧ y.rs = []) := by
  unfold recreateIndex at h
  by_cases hc : (allFieldsOf x.fields).any (fun f => f.ty != .range) = true
  · simp only [hc, ite_true] at h
    split at h
    · cases h
    · next x2 h2 =>
      obtain ⟨s2, r2, f2, o2, sl2, -, -⟩ := createRsIndex_shape _ _ _ _ _ _ _ h2
      split at h
      · cases h
      · next x3 h3 =>
        cases h
        obtain ⟨s3, f3, o3, sl3, -, -, -, r3, a3⟩ := registerAllFields_ok _ _ _ h3
        simp only at f2 o2 sl2
        refine ⟨?_, ?_, rfl, ?_, fun _ => ⟨?_, ?_, ?_⟩, fun hf => absurd hc (by simp [hf])⟩
        · simp only [bumpId]; rw [f3, f2]
        · simp only [bumpId]; rw [o3, o2]
        · simp only [bumpId]; rw [sl3, sl2]
        · simp only [bumpId]; rw [s3, s2]
        · simp only [bumpId]; exact r3 _ (by rw [r2]; simp)
        · intro f hf
          have : f ∈ x2.orderedFields := by
            obtain ⟨hk, -, ho⟩ := hi
            obtain ⟨pr, hpr, hfp⟩ := (allFields_mem x f).1 hf
            simp only [orderedFields, List.mem_flatMap]
            refine ⟨pr.1, ?_, ?_⟩
            · rw [o2]; exact (ho pr.1).2 (List.mem_map_of_mem hpr)
            · rw [f2, amap_get_of_mem _ pr hk hpr]; exact hfp
          obtain ⟨rf, h1, h2⟩ := a3 f this
          exact ⟨rf, h1, fun g hg => by simp only [bumpId]; exact h2 g hg⟩
  · have hc' : (allFieldsOf x.fields).any (fun f => f.ty != .range) = false := by simpa using hc
    simp only [hc', Bool.false_eq_true, ite_false] at h
    cases h
    exact ⟨rfl, rfl, rfl, rfl, fun hh => absurd hh (by simp [hc']), fun _ => ⟨rfl, rfl⟩⟩

/-- `recreate_index` keeps the fields and their order, and bumps the generation to `g'`. -/
theorem recreateIndex_fields (x : Idx) (label : String) (langOk : String → Bool) (tk : Bool)
    (fresh g' : Nat) (y : Idx) (h : recreateIndex x label langOk tk fresh g' = .ok y) :
    y.fields = x.fields ∧ y.order = x.order ∧ y.id = g' ∧ y.slots = x.slots.bump g' := by
  unfold recreateIndex at h
  simp only at h
  split at h
  · split at h
    · cases h
    · next x2 h2 =>
      obtain ⟨-, -, f2, o2, sl2, -⟩ := createRsIndex_shape _ _ _ _ _ _ _ h2
      split at h
      · cases h
      · next x3 h3 =>
        cases h
        obtain ⟨-, f3, o3, sl3, -⟩ := registerAllFields_ok _ _ _ h3
        exact ⟨f3.trans f2, o3.trans o2, rfl, by simp only [bumpId]; rw [sl3, sl2]⟩
  · cases h; exact ⟨rfl, rfl, rfl, rfl⟩

/-- A label left with only Range fields gets no spec back from `recreate_index`. -/
theorem recreateIndex_range_only (x : Idx) (label : String) (langOk : String → Bool) (tk : Bool)
    (fresh g' : Nat) (h : ∀ f ∈ x.allFields, f.ty = .range) :
    ∃ y, recreateIndex x label langOk tk fresh g' = .ok y ∧ y.spec = none := by
  have hc : (allFieldsOf x.fields).any (fun f => f.ty != .range) = false := by
    simp only [List.any_eq_false]; intro f hf; have := h f hf; simp [this]
  simp [recreateIndex, hc, bumpId]

/-- `Index::register_deferred_fields` (`mod.rs`): take the deferred list, register each
batch with its options in order, ignoring an error (`let _ =`). -/
def registerDeferredAux (tk : Bool) : Idx → List (AMap (List Field) × Option TextOpts) → Idx
  | x, [] => x
  | x, (m, fo) :: ds =>
    registerDeferredAux tk (match x.registerFields m fo tk with | .ok y => y | .error _ => x) ds
def registerDeferred (x : Idx) (tk : Bool) : Idx := registerDeferredAux tk { x with deferred := [] } x.deferred

theorem registerDeferredAux_spec (tk : Bool) :
    ∀ (ds : List (AMap (List Field) × Option TextOpts)) (x : Idx),
      (registerDeferredAux tk x ds).spec = x.spec ∧ (registerDeferredAux tk x ds).fields = x.fields ∧
      (registerDeferredAux tk x ds).slots = x.slots ∧ (registerDeferredAux tk x ds).deferred = x.deferred ∧
      (registerDeferredAux tk x ds).id = x.id ∧ ∀ r ∈ x.rs, r ∈ (registerDeferredAux tk x ds).rs
  | [], x => ⟨rfl, rfl, rfl, rfl, rfl, fun _ h => h⟩
  | (m, fo) :: ds, x => by
    simp only [registerDeferredAux]
    have step : ∃ y, (match x.registerFields m fo tk with | .ok y => y | .error _ => x) = y ∧
        y.spec = x.spec ∧ y.fields = x.fields ∧ y.slots = x.slots ∧ y.deferred = x.deferred ∧
        y.id = x.id ∧ ∀ r ∈ x.rs, r ∈ y.rs := by
      split
      · next y hy =>
        obtain ⟨s1, f1, -, sl1, r1, -⟩ := registerFields_ok _ _ _ _ _ hy
        unfold registerFields at hy; split at hy <;> cases hy
        exact ⟨_, rfl, rfl, rfl, rfl, rfl, rfl, fun r h => List.mem_append_left _ h⟩
      · exact ⟨x, rfl, rfl, rfl, rfl, rfl, rfl, fun _ h => h⟩
    obtain ⟨y, hy, s1, f1, sl1, d1, i1, r1⟩ := step
    rw [hy]
    obtain ⟨s2, f2, sl2, d2, i2, r2⟩ := registerDeferredAux_spec tk ds y
    exact ⟨s2.trans s1, f2.trans f1, sl2.trans sl1, d2.trans d1, i2.trans i1, fun r h => r2 r (r1 r h)⟩

-- RUST graph/src/index/mod.rs `Index::register_deferred_fields` [PROVEN] Meta.Idx.registerDeferred_spec, registerDeferredAux_spec (a refused fulltext field is ignored like any error; create_index shares a spec only when it fits: Ixr.shareSpec_fits)
/-- Registering the deferred fields leaves the deferred list empty and keeps the spec, the
fields, the generation and its counters, and every field the spec already had. -/
theorem registerDeferred_spec (x : Idx) (tk : Bool) :
    (x.registerDeferred tk).deferred = [] ∧ (x.registerDeferred tk).spec = x.spec ∧
    (x.registerDeferred tk).fields = x.fields ∧ (x.registerDeferred tk).slots = x.slots ∧
    (x.registerDeferred tk).id = x.id ∧ ∀ r ∈ x.rs, r ∈ (x.registerDeferred tk).rs := by
  obtain ⟨a, b, c, d, e, f⟩ := registerDeferredAux_spec tk x.deferred { x with deferred := [] }
  exact ⟨d, a, b, c, e, f⟩

/-! ### `has_redisearch_field` (#4133) -/

-- RUST graph/src/index/mod.rs `Index::has_redisearch_field` [PROVEN] Meta.Idx.hasRedisearchField (#4133): hasRedisearchField_iff (some Fulltext or Vector field), hasRedisearchField_of_fulltext, hasRedisearchField_range_only; #4544 `in_redisearch`: hasRedisearchFieldIn_default (the default build is this model), hasRedisearchFieldIn_feature (with the `vector-index` feature, = has_fulltext_field)
/-- `has_redisearch_field`: some field is not `Range` (Fulltext or Vector: the fields
RediSearch holds documents for; Range is the native index's). -/
def hasRedisearchField (x : Idx) : Bool := x.fields.any (·.2.any (·.ty != .range))

theorem hasRedisearchField_iff (x : Idx) :
    x.hasRedisearchField = true ↔
      ∃ p ∈ x.fields, ∃ f ∈ p.2, f.ty = .fulltext ∨ f.ty = .vector := by
  simp only [hasRedisearchField, List.any_eq_true, bne_iff_ne, ne_eq]
  constructor
  · rintro ⟨p, hp, f, hf, ht⟩
    exact ⟨p, hp, f, hf, by cases h : f.ty <;> simp_all⟩
  · rintro ⟨p, hp, f, hf, ht⟩
    exact ⟨p, hp, f, hf, by rcases ht with h | h <;> simp [h]⟩

/-- A Fulltext field is a RediSearch field. -/
theorem hasRedisearchField_of_fulltext (x : Idx) (h : x.hasFulltextField = true) :
    x.hasRedisearchField = true := by
  obtain ⟨p, hp, f, hf, ht⟩ := (hasFulltextField_iff x).1 h
  exact (hasRedisearchField_iff x).2 ⟨p, hp, f, hf, .inl ht⟩

/-- An index of Range fields only holds nothing in RediSearch. -/
theorem hasRedisearchField_range_only (x : Idx) (h : ∀ p ∈ x.fields, ∀ f ∈ p.2, f.ty = .range) :
    x.hasRedisearchField = false := by
  cases e : x.hasRedisearchField
  · rfl
  · obtain ⟨p, hp, f, hf, ht⟩ := (hasRedisearchField_iff x).1 e
    rw [h p hp f hf] at ht; simp at ht

/-- `has_redisearch_field` as written since #4544, `f.ty.in_redisearch()`, in either build (`vi` = the
`vector-index` feature). -/
def hasRedisearchFieldIn (vi : Bool) (x : Idx) : Bool := x.fields.any (·.2.any (·.ty.inRedisearch vi))

/-- The default build is `hasRedisearchField`, which every theorem above is about. -/
theorem hasRedisearchFieldIn_default (x : Idx) : x.hasRedisearchFieldIn false = x.hasRedisearchField := rfl

/-- With the `vector-index` feature only a Fulltext field is RediSearch's: a label of Range and Vector
fields holds nothing there. -/
theorem hasRedisearchFieldIn_feature (x : Idx) :
    x.hasRedisearchFieldIn true = x.hasFulltextField := rfl

end Idx
end IndexLayer.Meta
