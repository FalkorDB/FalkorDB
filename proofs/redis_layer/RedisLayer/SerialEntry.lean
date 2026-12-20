import RedisLayer.SerialSchema
/-!
# Schema entries, constraint blocks and the whole schema (`src/serializers/mod.rs`)

`decSchema_encSchema`: decoding what `Schema::encode` wrote gives back the schema up to an
explicit normalisation `normSchema` — the attribute table, label and type lists exactly;
per label/type, its indexes merged into one `IndexInfo` (language and stop words of the
first, fields grouped by attribute in first-seen order, field options as in `normField`);
only `Operational` constraints, grouped under their label/type, all loading as
`Operational`; indexes and constraints of a label/type not in the lists are dropped.
-/
namespace RedisLayer.Serial
open RedisLayer.BufferedIO (W Bytes)

variable (U : Utf8) (one : Nat) (simCode : Option Bytes → Fin 3)
-- RUST graph/src/index/mod.rs `is_supported_language` [AXIOMATISED] FFI RediSearch_ValidateLanguage (#4341): the parameter `supp` of Serial.decIdx (decIdx_unsupported_language_refused; HeadWF assumes it of every language index creation accepted)
-- `supp` is `is_supported_language` (FFI to `RediSearch_ValidateLanguage`), on the decoded name.
variable (supp : Bytes → Bool)

structure Info where
  label : Bytes
  isRel : Bool
  fields : List (Bytes × List Fld)   -- `field_order` with `fields[attr]`
  language : Option Bytes
  stopwords : Option (List Bytes)
  deriving DecidableEq, Repr

structure Cons where
  unique : Bool
  isRel : Bool
  label : Bytes
  props : List Bytes
  operational : Bool
  deriving DecidableEq, Repr

def ENGLISH : Bytes := "english".toUTF8.toList.map (·.toNat)

def allFields (is : List Info) : List (Bytes × Fld) :=
  (is.map fun i => (i.fields.map fun (a, fs) => fs.map fun f => (a, f)).flatten).flatten

-- RUST src/serializers/mod.rs `encode_schema_index_block` [PROVEN] Serial.encIdx: decIdx_enc; #3514: phonetic off written as C's "no" (Serial.encPh, encPh_c_on_iff)
/-- `encode_schema_index_block`. -/
def encIdx (is : List Info) : List W :=
  match is with
  | [] => [.u 0]
  | i :: _ =>
    let sw := i.stopwords.getD []
    [.u 1, .buf (nullTerm (i.language.getD ENGLISH)), .u sw.length]
      ++ (sw.map fun s => [W.buf (nullTerm s)]).flatten
      ++ [.u (allFields is).length]
      ++ ((allFields is).map fun (a, f) => encField one simCode a f).flatten

/-- `position(..).unwrap_or(0)`. -/
def pos (l : List Bytes) (p : Bytes) : Option Nat :=
  match l with
  | [] => none
  | a :: as => if a = p then some 0 else (pos as p).map (· + 1)

def attrId (attrs : List Bytes) (p : Bytes) : Nat := (pos attrs p).getD 0

-- RUST src/serializers/mod.rs `encode_constraint_block` [PROVEN] Serial.encCons: decConsBlock, cons_unknown_prop (unknown prop -> id 0, latent; since #4341 it names attribute 0 only if the dictionary is non-empty, else the load is refused)
/-- `encode_constraint_block`. -/
def encCons (attrs : List Bytes) (cs : List Cons) : List W :=
  let act := cs.filter (·.operational)
  [.u act.length] ++ (act.map fun c =>
    [W.u (if c.unique then 0 else 1), .u c.props.length] ++ c.props.map fun p => W.u (attrId attrs p)).flatten

/-- Grouping by attribute, as the decoder's `fields` / `field_order` pair does. -/
def addField (acc : List (Bytes × List Fld)) (af : Bytes × Fld) : List (Bytes × List Fld) :=
  if acc.any (·.1 = af.1) then acc.map fun (a, fs) => if a = af.1 then (a, fs ++ [af.2]) else (a, fs)
  else acc ++ [(af.1, [af.2])]

def group (l : List (Bytes × Fld)) : List (Bytes × List Fld) := l.foldl addField []

/-- `attribute_names.get(i)` (#4341: an id the dictionary does not have is refused; it was read
as a made-up name `attr_<i>`). -/
def lookupAttr (attrs : List Bytes) (i : Nat) : Option Bytes := attrs[i]?

/-- One constraint attribute id, looked up. -/
def rdAttr (attrs : List Bytes) : Dec Bytes :=
  Dec.bind rdU fun i =>
  match lookupAttr attrs i with
  | some a => pure' a
  | none => failD

/-- One constraint (#4341: a type other than 0/1, a field count of 0 and an unknown attribute id
are refused). -/
def decCons1 (attrs : List Bytes) (name : Bytes) : Dec Cons :=
  Dec.bind rdU fun ct =>
  if 1 < ct then failD else
  Dec.bind rdU fun n =>
  if n = 0 then failD else
  Dec.bind (rdMany (rdAttr attrs) n) fun ps =>
  pure' ⟨decide (ct = 0), false, name, ps, true⟩

/-- The index half of `decode_schema_entry` (#4341: language and stop words are `read_cstring`,
and a language `is_supported_language` refuses is refused, after the stop words are read). -/
def decIdx : Dec (Option Info) :=
  Dec.bind rdU fun has =>
  if has ≠ 0 then
    Dec.bind (rdCS U) fun lb => Dec.bind rdU fun swc => Dec.bind (rdMany (rdCS U) swc) fun sws =>
    if supp lb = false then failD else
    Dec.bind rdU fun fc => Dec.bind (rdMany (decField U) fc) fun fs =>
    pure' (some (⟨[], false, group (fs.flatMap fun af => af.2.map (af.1, ·)), some lb,
      if sws = [] then none else some sws⟩ : Info))
  else pure' none

-- RUST src/serializers/mod.rs `decode_schema_entry` [PROVEN] Serial.decEntry/decIdx/decCons1: decEntry_enc, decCons1_enc; #4341 refuses an id other than the expected one, a name already seen, an unsupported language, a constraint type ∉ {0,1}, a field count of 0 and an unknown attribute id: decEntry_wrong_id_refused, decEntry_dup_name_refused, decIdx_unsupported_language_refused, decCons1_bad_type_refused, decCons1_no_fields_refused, decCons1_unknown_attr_refused; #4120 vec_for_entries (capacity_to_reserve + try_reserve) refuses only a count the bytes left cannot hold at 8 (16 a constraint: type and field count) bytes an entry (value_math vecForEntries_none_iff/vecForEntries_admits, arrGuard_sound), which the reads would fail on anyway: encoded schemas still pass
/-- `decode_schema_entry`; `label`/`isRel` are stamped by the caller. `id` is the expected id
and `seen` the names of its kind decoded before it (#4341). -/
def decEntry (attrs : List Bytes) (id : Nat) (seen : List Bytes) :
    Dec (Bytes × Option Info × List Cons) :=
  Dec.bind rdU fun sid => Dec.bind (rdCS U) fun name =>
  if sid ≠ id ∨ name ∈ seen then failD else
  Dec.bind (decIdx U supp) fun info =>
  Dec.bind rdU fun cc => Dec.bind (rdMany (decCons1 attrs name) cc) fun cs =>
  pure' (name, info, cs)

structure Schema where
  attrs : List Bytes
  labels : List Bytes
  types : List Bytes
  infos : List Info
  cons : List Cons
  deriving Repr

def encEntry (s : Schema) (rel : Bool) (il : Nat × Bytes) : List W :=
  [.u il.1, .buf (nullTerm il.2)]
    ++ encIdx one simCode (s.infos.filter fun i => i.label = il.2 && i.isRel = rel)
    ++ encCons s.attrs (s.cons.filter fun c => c.isRel = rel && c.label = il.2)

def enumFrom (n : Nat) : List Bytes → List (Nat × Bytes)
  | [] => []
  | l :: ls => (n, l) :: enumFrom (n+1) ls

-- RUST src/serializers/mod.rs `<Schema as Encode<19>>::encode` [PROVEN] Serial.encSchema: decSchema_encSchema (decode∘encode = normSchema)
/-- `Schema::encode`. -/
def encSchema (s : Schema) : List W :=
  [.u s.attrs.length] ++ (s.attrs.map fun a => [W.buf (nullTerm a)]).flatten
  ++ [.u s.labels.length] ++ ((enumFrom 0 s.labels).map (encEntry one simCode s false)).flatten
  ++ [.u s.types.length] ++ ((enumFrom 0 s.types).map (encEntry one simCode s true)).flatten

/-- The `for id in 0..count` loop over `decode_schema_entry`, `seen` growing as it goes. -/
def decEntries (attrs : List Bytes) : Nat → Nat → List Bytes → Dec (List (Bytes × Option Info × List Cons))
  | 0, _, _ => pure' []
  | n+1, id, seen => Dec.bind (decEntry U supp attrs id seen) fun e =>
      Dec.bind (decEntries attrs n (id+1) (seen ++ [e.1])) fun es => pure' (e :: es)

def stamp (rel : Bool) (e : Bytes × Option Info × List Cons) : List Info × List Cons :=
  ((e.2.1.map fun i => { i with label := e.1, isRel := rel }).toList,
   e.2.2.map fun c => { c with isRel := rel })

-- RUST src/serializers/mod.rs `<Schema as Decode<19>>::decode` [PROVEN] Serial.decSchema: decSchema_encSchema; #4341 attribute names are read_cstring and a name listed twice is refused: decSchema_dup_attr_refused; #4120 vec_for_entries (capacity_to_reserve + try_reserve) refuses only a count the bytes left cannot hold at 8 bytes an entry (value_math vecForEntries_none_iff/vecForEntries_admits, arrGuard_sound), which the reads would fail on anyway: encoded schemas still pass
/-- `Schema::decode`. -/
def decSchema : Dec Schema :=
  Dec.bind rdU fun ac => Dec.bind (rdMany (rdCS U) ac) fun attrs =>
  if ¬ attrs.Nodup then failD else
  Dec.bind rdU fun nl => Dec.bind (decEntries U supp attrs nl 0 []) fun ns =>
  Dec.bind rdU fun nt => Dec.bind (decEntries U supp attrs nt 0 []) fun rs =>
  pure' ⟨attrs, ns.map (·.1), rs.map (·.1),
    (ns.map fun e => (stamp false e).1).flatten ++ (rs.map fun e => (stamp true e).1).flatten,
    (ns.map fun e => (stamp false e).2).flatten ++ (rs.map fun e => (stamp true e).2).flatten⟩

/-! ## Normal form -/

def mergeInfo (l : Bytes) (rel : Bool) (is : List Info) : Option Info :=
  match is with
  | [] => none
  | i :: _ =>
    let sw := i.stopwords.getD []
    some ⟨l, rel, group ((allFields is).map fun (a, f) => (attrBack a f.ty, normField one simCode f)),
      some (i.language.getD ENGLISH), if sw = [] then none else some sw⟩

def normCons (c : Cons) : Cons := { c with operational := true }

def normSchema (s : Schema) : Schema :=
  ⟨s.attrs, s.labels, s.types,
   (s.labels.map fun l => (mergeInfo one simCode l false
      (s.infos.filter fun i => i.label = l && i.isRel = false)).toList).flatten
   ++ (s.types.map fun l => (mergeInfo one simCode l true
      (s.infos.filter fun i => i.label = l && i.isRel = true)).toList).flatten,
   (s.labels.map fun l => ((s.cons.filter fun c => c.isRel = false && c.label = l).filter
      (·.operational)).map normCons).flatten
   ++ (s.types.map fun l => ((s.cons.filter fun c => c.isRel = true && c.label = l).filter
      (·.operational)).map normCons).flatten⟩

end RedisLayer.Serial
