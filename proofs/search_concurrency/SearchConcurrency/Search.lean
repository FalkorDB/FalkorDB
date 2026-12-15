/-
# Search layer: index options, document building, KNN arguments

Faithful models of the Rust functions that turn Cypher index DDL and entity
properties into RediSearch calls. RediSearch itself is the FFI boundary and is
**axiomatised as a hypothesis structure** (`RediSearch`), never as a Lean `axiom`.

| here | there |
| --- | --- |
| `IndexType`, `Field`            | `graph/src/index/mod.rs` `IndexType` `Field` `Field::new` `new_with_vector_options` |
| `docSet`                        | `mod.rs` `Document::set` (branch for branch; vector arm; fulltext arm) |
| `docSetPanics`                  | the `debug_assert!` that a Range field never reaches RediSearch, `mod.rs` |
| `buildDoc`                      | the per-attribute loop in `graph.rs` `commit_index_kind` / `graph.rs` population `build_doc` |
| `RediSearch`                    | `RediSearch_IndexAddDocument(.., REDISEARCH_ADD_REPLACE)` (`mod.rs` `Index::add_document`) |
| `fulltextUnknown`               | `graph/src/runtime/runtime.rs` fulltext unknown-key refusal  |
| `parseDimension` … `parseNatOpt`| `graph/src/runtime/runtime.rs` `map_to_index_options`, vector branch (name checked ) |
| `parsePhonetic`                 | `runtime.rs` phonetic arm |
| `metricOf`                      | `mod.rs` similarity match in `Index::register_fields` |
| `evalK`                         | `graph/src/runtime/ops/node_by_vector_scan.rs` `eval_vector_args` (k arm) |
| `withCapacity`                  | Rust std `Vec::with_capacity`; an earlier use was `Vec::with_capacity(k)` with the raw user `k`; current model in `Knn` |
-/

namespace SC.Search

inductive IndexType where
  | range | fulltext | vector
deriving DecidableEq, Repr

/-- Values reaching `Document::set`. Numeric payloads are abstract: they never
decide *which* RediSearch field is written, only its content. -/
inductive Val where
  | null
  | bool (b : Bool)
  | int (i : Int)
  | float
  | str (s : String)
  | temporal
  | vecf32 (dim : Nat)
  | point
  | list (xs : List Val)
  | map
  | node
  | rel
  | path
deriving Repr

/-- One `RediSearch_DocumentAddField*` call made by `Document::set`. -/
inductive RSAdd where
  | vector (field : String) (nbytes : Nat)
  | text (field : String)
deriving Repr, DecidableEq

structure Field where
  name : String
  ty : IndexType
  /-- `field.vector_options.map(|o| o.dimension)`: `none` when the field has no
  vector options (`Field::new`, mod.rs), `some d` from `new_with_vector_options`
  (mod.rs). -/
  vdim : Option Nat := none
deriving Repr

/-- `Field::new` (mod.rs): no vector options. -/
def Field.new (name : String) (ty : IndexType) : Field := { name, ty }

/-- `Field::new_with_vector_options` (mod.rs): the options' dimension is kept. -/
def Field.newVec (name : String) (ty : IndexType) (dim : Nat) : Field := { name, ty, vdim := some dim }

-- RUST graph/src/index/mod.rs `Field::new` [PROVEN] Search.Field.new_spec (name/type kept, vdim none; #3751 dropped the array sub-field names with the Range query builders)
-- RUST graph/src/index/mod.rs `Field::new_with_vector_options` [PROVEN] Search.Field.new_spec (vdim = some dimension)
/-- **Constructors** (plain struct literals since #3751, which removed the array sub-field names): name
and type are kept, `vdim` is the options' dimension (`none` for `new`). -/
theorem Field.new_spec (n : String) (t : IndexType) (d : Nat) :
    (Field.new n t).name = n ∧ (Field.new n t).ty = t ∧ (Field.new n t).vdim = none ∧
    (Field.newVec n t d).name = n ∧ (Field.newVec n t d).ty = t ∧ (Field.newVec n t d).vdim = some d :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

def isStr : Val → Bool
  | .str _ => true
  | _ => false

-- RUST graph/src/index/mod.rs `Document::set` [PROVEN] Search.docSet (#3751: Range never reaches RediSearch; vector guard #3087, temporals skipped #3076): docSet_vector_sound, docSet_good_vector, docSet_bad_vector_skipped, docSet_noparams_no_vector, docSet_temporal_not_indexed, vector_dim_mismatch_keeps_text_entry, range_never_vector, docSetPanics_iff
/-- `Document::set` (mod.rs), branch for branch. The vector arm
(mod.rs, #3087) adds the blob only when
`field.vector_options.as_ref().is_some_and(|o| o.dimension != 0 && o.dimension == vec.len())`,
mirrored literally by `Option.any`, and returns. Any other field: the `debug_assert!(ty == Fulltext)` is
`docSetPanics`; the add itself is `if let Value::String(s) = value` (a release build would add a string
of a Range field as text, which `redisearch_fields` makes unreachable). A temporal is not a string, so is
never indexed (#3076). -/
def docSet (f : Field) (v : Val) : List RSAdd :=
  match f.ty with
  | .vector => match v with
    | .vecf32 d => if f.vdim.any (fun k => k != 0 && k == d) then [.vector f.name (d * 4)] else []
    | _ => []
  | _ => match v with
    | .str _ => [.text f.name]
    | _ => []

/-- **#3076: a temporal value is never written to any RediSearch field**, on any
index type, so no numeric index query can return it. -/
theorem docSet_temporal_not_indexed (f : Field) : docSet f .temporal = [] := by
  unfold docSet; cases f.ty <;> rfl

/-- The `debug_assert!(field.ty == Fulltext, "a Range field reached RediSearch")`: it fires (a debug
build panics) for every value of a Range field, before the value is looked at. -/
def docSetPanics (f : Field) (_v : Val) : Bool := decide (f.ty = .range)

/-- Only a Range field trips the assert; Fulltext and Vector never do. -/
theorem docSetPanics_iff (f : Field) (v : Val) : docSetPanics f v = true ↔ f.ty = .range := by
  simp [docSetPanics]

/-- The document for one entity: every (field, value) pair of the label's index. -/
def buildDoc (fv : List (Field × Val)) : List RSAdd :=
  fv.flatMap fun p => docSet p.1 p.2

/-! ## RediSearch boundary (AXIOMATISED, as a hypothesis) -/

/-- What we rely on from `RediSearch_IndexAddDocument(idx, doc, REDISEARCH_ADD_REPLACE, NULL)`.

RediSearch (`src/document.c` `AddDocumentCtx_Submit`, vector preprocess in
`src/vector_index.c`, "Could not add vector with blob size N (expected M)") fails the
**whole** document when a vector field's blob cannot be indexed: either its size is not
`dim * sizeof(float32)`, or the field was created without vector params (no
`dimOf`, the #3087 comment at mod.rs). Under `REPLACE` the previous document
under the same key is removed first. `dimOf` is the dimension
`RediSearch_VectorFieldSetParams` registered (`register_fields`, mod.rs,
only when `dimension > 0`). -/
structure RediSearch where
  dimOf : String → Option Nat
  accepts : List RSAdd → Bool
  accepts_iff : ∀ d, accepts d = true ↔
    ∀ fld nb, RSAdd.vector fld nb ∈ d → ∃ k, dimOf fld = some k ∧ nb = k * 4

/-- The index entry left under the entity's key after `add_document`: the document
if accepted, nothing otherwise (REPLACE already deleted the old one). -/
def RediSearch.stored (rs : RediSearch) (d : List RSAdd) : List RSAdd :=
  if rs.accepts d then d else []

/-- `register_fields` (mod.rs): a vector field gets params, of its own
dimension, exactly when `vector_options` is present with `dimension > 0`. Only the
"if" half is needed for the correctness theorems. -/
def Registered (rs : RediSearch) (fv : List (Field × Val)) : Prop :=
  ∀ p ∈ fv, p.1.ty = .vector → ∀ k, p.1.vdim = some k → k ≠ 0 → rs.dimOf p.1.name = some k

/-! ### Key property: `set` never adds an unindexable vector -/

/-- For **any** field options and **any** value, a vector add made by `Document::set`
names the field itself and carries exactly `k * 4` bytes for the field's own, non-zero
dimension `k`. A wrong-dimension vector, a dimension-0 field or a field without vector
options never yields a vector add. -/
theorem docSet_vector_sound {f : Field} {v : Val} {fld : String} {nb : Nat}
    (hm : RSAdd.vector fld nb ∈ docSet f v) :
    f.ty = .vector ∧ fld = f.name ∧ ∃ k, f.vdim = some k ∧ k ≠ 0 ∧ nb = k * 4 := by
  cases hty : f.ty <;> cases v <;> simp [docSet, hty] at hm
  case vector.vecf32 d =>
    obtain ⟨hany, rfl, rfl⟩ := hm
    cases hk : f.vdim with
    | none => simp [hk] at hany
    | some k =>
      simp [hk] at hany
      obtain ⟨hk0, rfl⟩ := hany
      exact ⟨rfl, rfl, k, rfl, hk0, rfl⟩
  all_goals (split at hm <;> split at hm <;> simp_all)

/-- A vector of the index's dimension is still indexed: the guard drops nothing good. -/
theorem docSet_good_vector {f : Field} {d : Nat} (hty : f.ty = .vector)
    (hv : f.vdim = some d) (hd : d ≠ 0) :
    docSet f (.vecf32 d) = [.vector f.name (d * 4)] := by
  simp [docSet, hty, hv, hd]

/-- Wrong dimension, dimension 0, or no vector options: nothing is added. -/
theorem docSet_bad_vector_skipped {f : Field} {d : Nat} (hty : f.ty = .vector)
    (hbad : ∀ k, f.vdim = some k → k = 0 ∨ k ≠ d) :
    docSet f (.vecf32 d) = [] := by
  cases hk : f.vdim with
  | none => simp [docSet, hty, hk]
  | some k =>
    rcases hbad k hk with h | h <;> simp [docSet, hty, hk, h] <;> omega

/-- Therefore every document is accepted, whatever the values: no property value can
make an entity disappear from its label's other indexes. -/
theorem doc_always_accepted (rs : RediSearch) (fv : List (Field × Val))
    (hreg : Registered rs fv) : rs.accepts (buildDoc fv) = true := by
  apply (rs.accepts_iff _).mpr
  intro fld nb hm
  simp only [buildDoc, List.mem_flatMap] at hm
  obtain ⟨p, hp, hm⟩ := hm
  obtain ⟨hty, rfl, k, hk, hk0, rfl⟩ := docSet_vector_sound hm
  exact ⟨k, hreg p hp hty k hk hk0, rfl⟩

/-- … and every add of every field — in particular each range / fulltext entry — is in
the stored entry. -/
theorem other_fields_never_dropped (rs : RediSearch) (fv : List (Field × Val))
    (hreg : Registered rs fv) :
    ∀ p ∈ fv, ∀ a ∈ docSet p.1 p.2, a ∈ rs.stored (buildDoc fv) := by
  intro p hp a ha
  simp only [RediSearch.stored, doc_always_accepted rs fv hreg, ↓reduceIte]
  exact List.mem_flatMap.mpr ⟨p, hp, ha⟩

/-! ### The shapes of the former counterexamples, as correctness theorems

`CREATE INDEX FOR (n:L) ON (n.name)`, a vector index on `n.v`, then
`CREATE (:L {name:'a', v:vecf32([1,2,3])})` and `MATCH (n:L) WHERE n.name = 'a'`
(an index scan). Three index shapes: `{dimension:2}`, `{dimension:0}`, no options. -/

def nameF : Field := { name := "name", ty := .fulltext }
def vecF : Field := { name := "vector:v", ty := .vector, vdim := some 2 }
def vecF0 : Field := { name := "vector:v", ty := .vector, vdim := some 0 }
def vecFNone : Field := { name := "vector:v", ty := .vector }

/-- Was `vector_dim_mismatch_drops_range_entry` (BUG 3 / W3-conc-3): fixed by #3087
(49f698d22). Holds for **every** RediSearch satisfying the contract. -/
theorem vector_dim_mismatch_keeps_text_entry (rs : RediSearch)
    (h : rs.dimOf "vector:v" = some 2) :
    RSAdd.text "name" ∈ rs.stored (buildDoc [(nameF, .str "a"), (vecF, .vecf32 3)]) := by
  apply other_fields_never_dropped rs _ ?_ (nameF, .str "a") (by simp) _ (by simp [docSet, nameF])
  intro p hp hty k hk hk0
  simp at hp
  rcases hp with rfl | rfl
  · simp [nameF] at hty
  · simp [vecF] at hk; subst hk; exact h

/-- `{dimension:0}` (Rust still creates it, divergence (a)): the name entry survives,
for any RediSearch — it does not even need to know the field. -/
theorem dim0_keeps_text_entry (rs : RediSearch) :
    RSAdd.text "name" ∈ rs.stored (buildDoc [(nameF, .str "a"), (vecF0, .vecf32 3)]) := by
  apply other_fields_never_dropped rs _ ?_ (nameF, .str "a") (by simp) _ (by simp [docSet, nameF])
  intro p hp hty k hk hk0
  simp at hp
  rcases hp with rfl | rfl
  · simp [nameF] at hty
  · simp [vecF0] at hk; omega

/-- No vector options (the W5-idx-2 shape): the name entry survives. -/
theorem noopts_keeps_text_entry (rs : RediSearch) :
    RSAdd.text "name" ∈ rs.stored (buildDoc [(nameF, .str "a"), (vecFNone, .vecf32 3)]) := by
  apply other_fields_never_dropped rs _ ?_ (nameF, .str "a") (by simp) _ (by simp [docSet, nameF])
  intro p hp hty k hk hk0
  simp at hp
  rcases hp with rfl | rfl
  · simp [nameF] at hty
  · simp [vecFNone] at hk

/-- The good vector is kept and still indexed. -/
theorem good_vector_keeps_text_entry (rs : RediSearch)
    (h : rs.dimOf "vector:v" = some 2) :
    RSAdd.text "name" ∈ rs.stored (buildDoc [(nameF, .str "a"), (vecF, .vecf32 2)]) ∧
    RSAdd.vector "vector:v" 8 ∈ rs.stored (buildDoc [(nameF, .str "a"), (vecF, .vecf32 2)]) := by
  have hreg : Registered rs [(nameF, .str "a"), (vecF, .vecf32 2)] := by
    intro p hp hty k hk hk0
    simp at hp
    rcases hp with rfl | rfl
    · simp [nameF] at hty
    · simp [vecF] at hk; subst hk; exact h
  exact ⟨other_fields_never_dropped rs _ hreg (nameF, .str "a") (by simp) _ (by simp [docSet, nameF]),
    other_fields_never_dropped rs _ hreg (vecF, .vecf32 2) (by simp) _ (by simp [docSet, vecF])⟩

/-- The fixed `docSet` on those same no-params shapes adds no vector at all. -/
theorem docSet_noparams_no_vector (f : Field) (hf : f.ty = .vector)
    (h : f.vdim = none ∨ f.vdim = some 0) (d : Nat) : docSet f (.vecf32 d) = [] := by
  apply docSet_bad_vector_skipped hf
  intro k hk
  rcases h with h | h <;> rw [h] at hk <;> cases hk; exact Or.inl rfl

/-- The fulltext arm indexes strings and nothing else (mod.rs). -/
theorem fulltext_only_strings (f : Field) (v : Val) (h : f.ty = .fulltext) :
    docSet f v = (if isStr v then [.text f.name] else []) := by
  unfold docSet; rw [h]; cases v <;> rfl

/-- A Range field never produces a vector add (it can only reach the string arm, which the assert above
forbids). -/
theorem range_never_vector (f : Field) (v : Val) (h : f.ty = .range) :
    ∀ a ∈ docSet f v, ∃ n, a = RSAdd.text n := by
  cases v <;> simp [docSet, h]

/-! ## `Indexer::create_index`: which RediSearch call a new field makes (indexer.rs)

`create_index` works on a fork of the entry (`fork_for_ddl(share_spec)`) with
`share_spec = has_rs_index && (Range || (!Vector && language.is_none() && stopwords.is_none() &&
(fulltext_after <= 32 || has_wide_spec)))`, then `if *index_type != IndexType::Range { if share_spec &&
owes_population { defer_fields } else if share_spec { register_fields } else { create_rs_index;
register_all_fields } }` (#3751: a Range field lives in the native index alone). A shared spec gets the
new fields when the version is published (`register_deferred_fields`), or at once for a synchronous
caller (`create_index_sync`, RDB load, on a graph no reader sees yet); an unshared fork builds a fresh
spec with every field, leaving the published spec to the published version (it is dropped when its
last holder goes). A spec created narrow holds 32 fulltext fields and only a spec created wide more
(#4254), so a statement taking a narrow spec past 32 builds a fresh one (`create_rs_index` creates it
wide). The ticket bookkeeping that follows is `Tickets.store`. -/

/-- The RediSearch call `create_index` makes for the fields it just added: `recreate` is a fresh spec
replacing a live one (all fields re-registered), `register` appends the new fields to the live spec. -/
inductive RsAct where
  | none | recreate | register | createThenRegister
deriving DecidableEq, Repr

/-- `share_spec` (indexer.rs). `fits` is `fulltext_after <= SPEC_WIDEFIELD_THRESHOLD ||
has_wide_spec`: the live spec can take the statement's fulltext fields. -/
def shareSpec (ty : IndexType) (hasRs langOrStop fits : Bool) : Bool :=
  hasRs && (ty == .range || (ty != .vector && !langOrStop && fits))

/-- The branch structure of `create_index`, from the index type, `has_rs_index()`, whether the
statement owes its population (populated at publish), whether it sets a language or stopwords, and
whether the live spec can take its fulltext fields (`fits`).
`register` covers both `defer_fields` (owed, registered at publish) and `register_fields` (now). -/
def createIndexRs (ty : IndexType) (hasRs owes langOrStop fits : Bool) : RsAct :=
  if ty ≠ .range then
    if shareSpec ty hasRs langOrStop fits then .register
    else if hasRs then .recreate else .createThenRegister
  else .none

-- RUST graph/src/index/indexer.rs `Indexer::create_index` [PROVEN] Search.createIndexRs_range/_live/_live_fresh/_live_sync/_widen/_fresh, Search.shareSpec (#3751: a Range-only label makes no RediSearch index; a live spec is shared by a non-vector statement with no language/stopwords that it can take (#4254: at most 32 fulltext fields, or a wide spec): deferred fields when it owes its population, else registered at once (#4251); otherwise a fresh spec); Tickets.store (bump_id when the label has fields); main_operational_complete, main_lost_order_complete (BUG 2, fixed by #3086)
/-- **A Range index never touches RediSearch** (no spec is created, no field registered, no recreate). -/
theorem createIndexRs_range (hasRs owes ls fits : Bool) : createIndexRs .range hasRs owes ls fits = .none := by
  simp [createIndexRs]

/-- A vector field on a live spec forces a fresh rebuild; a fulltext field of a statement populated
at publish (no language/stopwords) that the live spec can take is appended to it. -/
theorem createIndexRs_live (hasRs : Bool) (h : hasRs = true) (owes ls fits : Bool) :
    createIndexRs .vector hasRs owes ls fits = .recreate ∧
      createIndexRs .fulltext hasRs true false true = .register := by
  subst h; simp [createIndexRs, shareSpec]

/-- A fulltext field on a live spec that sets a language or stopwords gets a fresh spec (a spec
has its language/stopwords from its creation). -/
theorem createIndexRs_live_fresh (owes fits : Bool) :
    createIndexRs .fulltext true owes true fits = .recreate := by
  simp [createIndexRs, shareSpec]

/-- A fulltext field with no language/stopwords that the live spec can take is appended to it
whether populated at publish or synchronously (`create_index_sync`: `register_fields` at once, as
before #3680). -/
theorem createIndexRs_live_sync (owes : Bool) :
    createIndexRs .fulltext true owes false true = .register := by
  simp [createIndexRs, shareSpec]

/-- **#4254**: a fulltext statement that takes a narrow live spec past 32 fulltext fields gets a
fresh spec (created wide), with or without a language/stopwords, populated at publish or not. -/
theorem createIndexRs_widen (owes ls : Bool) :
    createIndexRs .fulltext true owes ls false = .recreate := by
  simp [createIndexRs, shareSpec]

/-- With no spec yet, a fulltext or vector field creates it and registers its fields. -/
theorem createIndexRs_fresh (ty : IndexType) (h : ty ≠ .range) (owes ls fits : Bool) :
    createIndexRs ty false owes ls fits = .createThenRegister := by
  simp [createIndexRs, shareSpec, h]

/-! ## Index options (`map_to_index_options`, runtime.rs, lines at main 256ab4d3f)

The vector branch requires
`dimension` and `similarityFunction` (lower-casing the latter) and the fulltext
branch refuses unknown keys — all three as C does. -/

/-- An option value as it arrives in the `OPTIONS {…}` map. -/
inductive OptVal where
  | int (i : Int)
  | str (s : String)
  | float
  | bool (b : Bool)
  | list
deriving Repr, DecidableEq

abbrev Opts := List (String × OptVal)

/-- `get` (runtime.rs): first entry with that key. -/
def get (m : Opts) (k : String) : Option OptVal := (m.find? (·.1 == k)).map (·.2)

/-- `FULLTEXT_OPTIONS` (runtime.rs). -/
def fulltextOptions : List String := ["weight", "nostem", "phonetic", "language", "stopwords"]

-- RUST graph/src/runtime/runtime.rs `map_to_index_options` [PROVEN] Search.fulltextUnknown/parseVector/parseDimension/parseSim/parsePhonetic: parseDimension_missing, parseSim_missing, parseSim_lower, parseSim_ok_lower, parseSim_unknown, rust_refuses_missing, rust_eq_c (#3094 fixes #3091), rust_eq_c_all (PR #3257, dimension 0 too), fulltextUnknown_none_iff, rust_keys_ok_imp_c; #guard remaining C divergences
/-- The fulltext unknown-key refusal (runtime.rs): the first key, in map
order, that is not one of `FULLTEXT_OPTIONS`. -/
def fulltextUnknown (m : Opts) : Option String :=
  (m.find? (fun kv => !fulltextOptions.contains kv.1)).map (·.1)

/-- `dimension` arm (runtime.rs): **required**. -/
def parseDimension (m : Opts) : Except String Nat :=
  match get m "dimension" with
  | some (.int n) => if n < 0 then .error "dimension must be a non-negative integer" else .ok n.toNat
  | none => .error "dimension is required"
  | some _ => .error "dimension must be an integer"

/-- `M` / `efConstruction` / `efRuntime` arms (runtime.rs). -/
def parseNatOpt (m : Opts) (k : String) : Except String (Option Nat) :=
  match get m k with
  | some (.int n) => if n < 0 then .error (k ++ " must be a non-negative integer") else .ok (some n.toNat)
  | none => .ok none
  | some _ => .error (k ++ " must be an integer")

/-- The similarity names `map_to_index_options` accepts (runtime.rs, PR #3257). -/
def simNames : List String := ["euclidean", "cosine", "ip"]

/-- `similarityFunction` arm (runtime.rs): **required**, stored as
`s.to_ascii_lowercase()` (Lean's `String.toLower` is ASCII-only, so it is that), and since
PR #3257 refused at parse time unless the lower-cased name is one of `simNames`,
whatever the dimension. -/
def parseSim (m : Opts) : Except String (Option String) :=
  match get m "similarityFunction" with
  | some (.str s) =>
    if simNames.contains s.toLower then .ok (some s.toLower)
    else .error ("unknown similarityFunction '" ++ s ++ "'")
  | none => .error "similarityFunction is required"
  | some _ => .error "similarityFunction must be a string"

inductive Metric where
  | l2 | ip | cosine
deriving DecidableEq, Repr

/-- `register_fields`' similarity match (mod.rs): default `"euclidean"`,
exact string compare — on the lower-cased name `parseSim` stored. -/
def metricOf (s : Option String) : Except String Metric :=
  match s.getD "euclidean" with
  | "euclidean" => .ok .l2
  | "ip" => .ok .ip
  | "cosine" => .ok .cosine
  | other => .error ("Unknown similarity function '" ++ other ++ "'")

structure VecOpts where
  dimension : Nat
  sim : Option String
  m : Option Nat
  efC : Option Nat
  efR : Option Nat
deriving Repr

def parseVector (m : Opts) : Except String VecOpts := do
  let d ← parseDimension m
  let s ← parseSim m
  let mm ← parseNatOpt m "M"
  let c ← parseNatOpt m "efConstruction"
  let r ← parseNatOpt m "efRuntime"
  return { dimension := d, sim := s, m := mm, efC := c, efR := r }

/-- Whether CREATE VECTOR INDEX succeeds end-to-end in Rust: parse, then the metric
check in `register_fields` (only reached when `dimension > 0`, mod.rs).
With no `OPTIONS` map at all, `create_index` now refuses (index_ddl.rs); that
is `parseVector []`, an error, here. -/
def rustAccepts (m : Opts) : Bool :=
  match parseVector m with
  | .error _ => false
  | .ok o => if o.dimension > 0 then (metricOf o.sim).toBool else true

/-- The C reference (observed on `falkordb.so`, `src/index/indexer.c` option
parsing): `dimension` and `similarityFunction` are both required, and the
similarity name is compared case-insensitively. -/
def cAccepts (m : Opts) : Bool :=
  match get m "dimension", get m "similarityFunction" with
  | some (.int n), some (.str s) =>
    decide (n ≥ 0) && ["euclidean", "cosine", "ip"].contains s.toLower
  | _, _ => false

/-- Parsed values are exactly the given integers: no truncation, no sign flip. -/
theorem parseDimension_int (m : Opts) (n : Int) (h : get m "dimension" = some (.int n)) (hn : 0 ≤ n) :
    parseDimension m = .ok n.toNat := by
  simp [parseDimension, h]; omega

theorem parseDimension_neg (m : Opts) (n : Int) (h : get m "dimension" = some (.int n)) (hn : n < 0) :
    ∃ e, parseDimension m = .error e := by
  simp [parseDimension, h, hn]

/-- **`dimension` is required**. -/
theorem parseDimension_missing (m : Opts) (h : get m "dimension" = none) :
    parseDimension m = .error "dimension is required" := by
  simp [parseDimension, h]

/-- **`similarityFunction` is required**, and stored lower-cased. -/
theorem parseSim_missing (m : Opts) (h : get m "similarityFunction" = none) :
    parseSim m = .error "similarityFunction is required" := by
  simp [parseSim, h]
theorem parseSim_lower (m : Opts) (s : String) (h : get m "similarityFunction" = some (.str s))
    (hk : simNames.contains s.toLower = true) :
    parseSim m = .ok (some s.toLower) := by
  simp only [parseSim, h, hk, ite_true]

/-- Whatever `parseSim` accepts is the lower-cased given name (no other value is stored). -/
theorem parseSim_ok_lower (m : Opts) (o : Option String) (h : parseSim m = .ok o) :
    ∃ s, get m "similarityFunction" = some (.str s) ∧ simNames.contains s.toLower = true ∧
      o = some s.toLower := by
  unfold parseSim at h
  split at h
  · rename_i s hs
    split at h
    · rename_i hk; simp at h; exact ⟨s, hs, hk, h.symm⟩
    · simp at h
  all_goals simp at h

/-- **PR #3257**: an unknown similarity name is refused at parse time, so no dimension
(`0` included) lets it through. -/
theorem parseSim_unknown (m : Opts) (s : String) (h : get m "similarityFunction" = some (.str s))
    (hk : simNames.contains s.toLower = false) : ∃ e, parseSim m = .error e := by
  have hn : s.toLower ∉ simNames := by simpa using hk
  simp [parseSim, h, hn]

/-- Without either required key no vector index is created (the old half-created
index of W5-idx-2 needed `dimension` absent ⇒ `0` ⇒ `register_fields` skipped). -/
theorem rust_refuses_missing (m : Opts)
    (h : get m "dimension" = none ∨ get m "similarityFunction" = none) : rustAccepts m = false := by
  unfold rustAccepts parseVector
  rcases h with h | h
  · simp [parseDimension_missing m h, bind, Except.bind]
  · cases hd : parseDimension m <;> simp [parseSim_missing m h, bind, Except.bind]

/-- The metric match is total on the three documented names and rejects all else. -/
theorem metricOf_ok_iff (s : String) :
    (∃ mt, metricOf (some s) = .ok mt) ↔ s = "euclidean" ∨ s = "ip" ∨ s = "cosine" := by
  constructor
  · intro ⟨mt, h⟩
    simp only [metricOf, Option.getD_some] at h
    split at h <;> simp_all
  · rintro (rfl | rfl | rfl) <;> exact ⟨_, rfl⟩

theorem metricOf_toBool (s : String) :
    (metricOf (some s)).toBool = ["euclidean", "cosine", "ip"].contains s := by
  by_cases h : s = "euclidean" ∨ s = "ip" ∨ s = "cosine"
  · obtain ⟨mt, hm⟩ := (metricOf_ok_iff s).mpr h
    rw [hm]; rcases h with rfl | rfl | rfl <;> rfl
  · have hne : ∀ mt, metricOf (some s) ≠ .ok mt := fun mt hm => h ((metricOf_ok_iff s).mp ⟨mt, hm⟩)
    cases hm : metricOf (some s) with
    | ok mt => exact absurd hm (hne mt)
    | error e =>
      simp only [Except.toBool]
      simp only [not_or] at h
      simp [h.1, h.2.1, h.2.2]

/-- **Rust agrees with C** on every options map with a
positive `dimension` and no malformed HNSW key: same required keys, same
case-insensitive name. -/
theorem rust_eq_c (m : Opts) (hd : ∀ n, get m "dimension" = some (.int n) → n ≠ 0)
    (hM : ∀ v, get m "M" = some v → ∃ n, v = .int n ∧ 0 ≤ n)
    (hC : ∀ v, get m "efConstruction" = some v → ∃ n, v = .int n ∧ 0 ≤ n)
    (hR : ∀ v, get m "efRuntime" = some v → ∃ n, v = .int n ∧ 0 ≤ n) :
    rustAccepts m = cAccepts m := by
  have nat_ok : ∀ k, (∀ v, get m k = some v → ∃ n, v = .int n ∧ 0 ≤ n) →
      ∃ o, parseNatOpt m k = .ok o := by
    intro k hk
    cases hg : get m k with
    | none => exact ⟨none, by simp [parseNatOpt, hg]⟩
    | some v =>
      obtain ⟨n, rfl, hn⟩ := hk v hg
      exact ⟨some n.toNat, by simp [parseNatOpt, hg]; omega⟩
  obtain ⟨o1, h1⟩ := nat_ok "M" hM
  obtain ⟨o2, h2⟩ := nat_ok "efConstruction" hC
  obtain ⟨o3, h3⟩ := nat_ok "efRuntime" hR
  unfold rustAccepts cAccepts parseVector
  cases hg : get m "dimension" with
  | none => simp [parseDimension, hg, bind, Except.bind]
  | some v =>
    cases v with
    | int n =>
      have hn0 := hd n hg
      by_cases hneg : n < 0
      · have : ¬ (0 ≤ n) := by omega
        cases hs : get m "similarityFunction" with
        | none => simp [parseDimension, hg, hneg, bind, Except.bind]
        | some w => cases w <;> simp [parseDimension, hg, hneg, this, bind, Except.bind]
      · cases hs : get m "similarityFunction" with
        | none => simp [parseDimension, parseSim, hg, hs, hneg, bind, Except.bind]
        | some w =>
          cases w with
          | str s =>
            simp only [parseDimension, parseSim, hg, hs, hneg, h1, h2, h3, bind, Except.bind,
              pure, Except.pure, ite_false]
            have hpos : n.toNat > 0 := by omega
            by_cases hk : simNames.contains s.toLower = true
            · simp only [hk, ite_true, hpos, metricOf_toBool]
              simp; omega
            · simp only [hk, Bool.false_eq_true, ite_false]
              simp only [simNames] at hk
              simp at hk; simp [hk]
          | _ => simp [parseDimension, parseSim, hg, hs, hneg, bind, Except.bind]
    | _ => simp [parseDimension, hg, bind, Except.bind]

-- Executable checks, re-run against fe619ac5f: Rust and C both refuse a missing `dimension` or
-- `similarityFunction`, and both accept `'Euclidean'`:
#guard rustAccepts [("similarityFunction", .str "euclidean")] = false
#guard cAccepts [("similarityFunction", .str "euclidean")] = false
#guard rustAccepts [("dimension", .int 2)] = false
#guard cAccepts [("dimension", .int 2)] = false
#guard rustAccepts [("dimension", .int 2), ("similarityFunction", .str "Euclidean")] = true
#guard cAccepts [("dimension", .int 2), ("similarityFunction", .str "Euclidean")] = true
#guard rustAccepts [] = false
-- Fulltext: a misspelt key is refused (runtime.rs), first unknown key in map order.
#guard fulltextUnknown [("weight", .float), ("nostemm", .bool true), ("lang", .str "x")] = some "nostemm"
#guard fulltextUnknown [("weight", .float), ("phonetic", .bool true)] = none

/-- C's fulltext key check as observed live (fe619ac5f vs `falkordb.so`, 2026-10-05):
`{}` accepted, `{foo:1}` refused, `{foo:1, weight:2.0}` accepted — a non-empty map
is refused only when it names *no* known key. -/
def cFulltextKeysOk (m : Opts) : Bool := m.isEmpty || m.any (fun kv => fulltextOptions.contains kv.1)

/-- Rust refuses an unknown key exactly when `fulltextUnknown` finds one. -/
theorem fulltextUnknown_none_iff (m : Opts) :
    fulltextUnknown m = none ↔ ∀ kv ∈ m, fulltextOptions.contains kv.1 = true := by
  unfold fulltextUnknown
  simp [List.find?_eq_none]

/-- Wherever Rust accepts the keys, C does too (Rust is the stricter of the two). -/
theorem rust_keys_ok_imp_c (m : Opts) (h : fulltextUnknown m = none) : cFulltextKeysOk m = true := by
  have hall := (fulltextUnknown_none_iff m).mp h
  unfold cFulltextKeysOk
  cases m with
  | nil => rfl
  | cons kv rest =>
    simp only [List.isEmpty_cons, Bool.false_or, List.any_eq_true]
    exact ⟨kv, List.mem_cons_self .., hall kv (List.mem_cons_self ..)⟩

/-- **PR #3257**: Rust agrees with C on every vector options map with no malformed HNSW
key, `dimension: 0` included (historical, before PR #3257: only `register_fields` checked
the name, and only for `dimension > 0`, so `OPTIONS {dimension:0, similarityFunction:'bogus'}`
created the index while C refused it). -/
theorem rust_eq_c_all (m : Opts)
    (hM : ∀ v, get m "M" = some v → ∃ n, v = .int n ∧ 0 ≤ n)
    (hC : ∀ v, get m "efConstruction" = some v → ∃ n, v = .int n ∧ 0 ≤ n)
    (hR : ∀ v, get m "efRuntime" = some v → ∃ n, v = .int n ∧ 0 ≤ n) :
    rustAccepts m = cAccepts m := by
  have nat_ok : ∀ k, (∀ v, get m k = some v → ∃ n, v = .int n ∧ 0 ≤ n) →
      ∃ o, parseNatOpt m k = .ok o := by
    intro k hk
    cases hg : get m k with
    | none => exact ⟨none, by simp [parseNatOpt, hg]⟩
    | some v =>
      obtain ⟨n, rfl, hn⟩ := hk v hg
      exact ⟨some n.toNat, by simp [parseNatOpt, hg]; omega⟩
  obtain ⟨o1, h1⟩ := nat_ok "M" hM
  obtain ⟨o2, h2⟩ := nat_ok "efConstruction" hC
  obtain ⟨o3, h3⟩ := nat_ok "efRuntime" hR
  by_cases hd : ∀ n, get m "dimension" = some (.int n) → n ≠ 0
  · exact rust_eq_c m hd hM hC hR
  · simp only [Classical.not_forall, Classical.not_not] at hd
    obtain ⟨n, hg, rfl⟩ := hd
    unfold rustAccepts cAccepts parseVector
    cases hs : get m "similarityFunction" with
    | none => simp [parseDimension, parseSim, hg, hs, bind, Except.bind]
    | some w =>
      cases w with
      | str s =>
        by_cases hk : simNames.contains s.toLower = true
        · simp only [parseDimension, parseSim, hg, hs, hk, h1, h2, h3, bind, Except.bind,
            pure, Except.pure, ite_true]
          simp only [simNames] at hk
          simpa using hk
        · simp only [parseDimension, parseSim, hg, hs, hk, bind, Except.bind, Bool.false_eq_true,
            ite_false]
          simp only [simNames] at hk
          simp at hk; simp [hk]
      | _ => simp [parseDimension, parseSim, hg, hs, bind, Except.bind]

-- `OPTIONS {dimension:0, similarityFunction:'bogus'}` is refused, as in C (`rust_eq_c_all`).
#guard rustAccepts [("dimension", .int 0), ("similarityFunction", .str "bogus")] = false
#guard cAccepts [("dimension", .int 0), ("similarityFunction", .str "bogus")] = false
#guard rustAccepts [("dimension", .int 0), ("similarityFunction", .str "Cosine")] = true
-- Remaining difference, reproduced live (Rust fe619ac5f vs C):
-- (b) a known key beside an unknown one: `OPTIONS {weight:1.0, foo:true}` C creates, Rust refuses.
#guard fulltextUnknown [("weight", .float), ("foo", .bool true)] = some "foo"
#guard cFulltextKeysOk [("weight", .float), ("foo", .bool true)] = true
#guard cFulltextKeysOk [("foo", .int 1)] = false

/-- `phonetic` arm (runtime.rs). -/
def parsePhonetic : Option OptVal → Except String (Option String)
  | some (.bool b) => .ok (some (if b then "dm:en" else ""))
  | some (.str s) => if s.toLower = "dm:en" then .ok (some "dm:en") else .error "Unsupported phonetic algorithm"
  | none => .ok none
  | some _ => .error "Phonetic must be bool or string"

/-- `register_fields` sets `RSFLDOPT_TXTPHONETIC` iff the code is non-empty (mod.rs). -/
def phoneticFlag (p : Option String) : Bool := p.any (· ≠ "")

/-- `phonetic:false` is stored as `""` and therefore does *not* set the flag. -/
theorem phonetic_false_no_flag : (parsePhonetic (some (.bool false))).map phoneticFlag = .ok false := rfl
theorem phonetic_true_flag : (parsePhonetic (some (.bool true))).map phoneticFlag = .ok true := rfl

/-! ## KNN `k` and the result buffer -/

/-- `eval_vector_args`, k arm (node_by_vector_scan.rs): any positive Int. -/
def evalK : OptVal → Except String Nat
  | .int n => if n > 0 then .ok n.toNat else .error "Invalid arguments"
  | _ => .error "Invalid arguments"

inductive Alloc where
  | ok (bytes : Nat)
  /-- `capacity overflow` panic → FalkorDB's panic hook → `process::exit(1)`. -/
  | panicOverflow
  /-- allocator failure → `handle_alloc_error` / Redis `zmalloc` OOM → abort. -/
  | abort
deriving DecidableEq, Repr

def isizeMax : Nat := 2 ^ 63 - 1

/-- `Vec::<T>::with_capacity(k)` with `size_of::<T>() = elem`, on an allocator
that can hand out at most `mem` bytes (Rust std `RawVec::try_allocate_in`). -/
def withCapacity (elem k mem : Nat) : Alloc :=
  if k * elem > isizeMax then .panicOverflow
  else if k * elem > mem then .abort
  else .ok (k * elem)

theorem evalK_accepts_huge : evalK (.int 1000000000000000) = .ok 1000000000000000 := rfl

/-- The shape of the #3088 fix: reserve for at most the candidates RediSearch yielded. -/
theorem capped_capacity_ok (k cand mem : Nat) (hm : cand * 16 ≤ mem) (hi : cand * 16 ≤ isizeMax) :
    withCapacity 16 (min k cand) mem = .ok (min k cand * 16) := by
  unfold withCapacity
  have : min k cand * 16 ≤ cand * 16 := Nat.mul_le_mul_right _ (Nat.min_le_right _ _)
  simp only [show ¬ (min k cand * 16 > isizeMax) by omega, show ¬ (min k cand * 16 > mem) by omega, ite_false]

end SC.Search
