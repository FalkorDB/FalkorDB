import RedisLayer.SerialEntry
/-! # Schema round trip (proofs for `SerialEntry`) -/
namespace RedisLayer.Serial
open RedisLayer.BufferedIO (W Bytes)

variable (U : Utf8) (one : Nat) (simCode : Option Bytes → Fin 3) (supp : Bytes → Bool)

theorem pos_some (l : List Bytes) (p : Bytes) (h : p ∈ l) :
    ∃ k, pos l p = some k ∧ l[k]? = some p := by
  induction l with
  | nil => simp at h
  | cons a as ih =>
    by_cases hap : a = p
    · exact ⟨0, by simp [pos, hap]⟩
    · have : p ∈ as := by simp at h; rcases h with h | h; exact absurd h.symm hap; exact h
      obtain ⟨k, hk, hg⟩ := ih this
      exact ⟨k+1, by simp [pos, hap, hk], by simpa using hg⟩

theorem pos_get (l : List Bytes) (p : Bytes) (h : p ∈ l) : l[attrId l p]? = some p := by
  obtain ⟨k, hk, hg⟩ := pos_some l p h
  simp [attrId, hk, hg]

theorem lookup_attrId (attrs : List Bytes) (p : Bytes) (h : p ∈ attrs) :
    lookupAttr attrs (attrId attrs p) = some p := by
  simp [lookupAttr, pos_get attrs p h]

theorem flatten_singletons {α β} (l : List α) (f : α → β) :
    (l.map fun a => [f a]).flatten = l.map f := by
  induction l <;> simp_all

theorem rdMany_map {α β} (p : Dec α) (e : β → List W) (g : β → α) (ys : List β)
    (hp : ∀ y ∈ ys, ∀ ts, p (e y ++ ts) = some (g y, ts)) (ts : List W) :
    rdMany p ys.length ((ys.map e).flatten ++ ts) = some (ys.map g, ts) := by
  induction ys with
  | nil => rfl
  | cons y ys ih =>
    simp only [rdMany, Dec.bind, List.length_cons, List.map_cons, List.flatten_cons,
      List.append_assoc]
    rw [hp y (by simp)]
    simp only
    rw [ih (fun z hz => hp z (by simp [hz]))]
    rfl

theorem rdAttr_enc (attrs : List Bytes) (p : Bytes) (h : p ∈ attrs) (ts : List W) :
    rdAttr attrs ([W.u (attrId attrs p)] ++ ts) = some (p, ts) := by
  simp [rdAttr, Dec.bind, rdU, lookup_attrId attrs p h]

theorem decCons1_enc (attrs : List Bytes) (name : Bytes) (c : Cons) (hne : c.props ≠ [])
    (hp : ∀ p ∈ c.props, p ∈ attrs) (ts : List W) :
    decCons1 attrs name (([W.u (if c.unique then 0 else 1), .u c.props.length]
        ++ c.props.map fun p => W.u (attrId attrs p)) ++ ts)
      = some (⟨c.unique, false, name, c.props, true⟩, ts) := by
  have hm := rdMany_map (rdAttr attrs) (fun p => [W.u (attrId attrs p)]) (fun p => p) c.props
    (fun p hp' ts => rdAttr_enc attrs p (hp p hp') ts) ts
  rw [flatten_singletons, List.map_id'] at hm
  have hl : c.props.length ≠ 0 := by simpa using hne
  have hct : ¬ 1 < (if c.unique then 0 else 1) := by cases c.unique <;> simp
  simp only [decCons1, Dec.bind, rdU, List.cons_append, List.nil_append, if_neg hct, if_neg hl]
  rw [hm]
  cases c.unique <;> simp

/-- What a well-formed field list needs: valid names, vector fields carry options. -/
def FieldsWF (fs : List (Bytes × Fld)) : Prop :=
  ∀ af ∈ fs, U.valid af.1 ∧ U.valid (af.2.phonetic.getD []) ∧ (af.2.ty = .vector → af.2.vopts.isSome)

/-- The index head: a valid, supported language (index creation refuses an unsupported one) and
valid stop words. -/
def HeadWF : List Info → Prop
  | [] => True
  | i :: _ => U.valid (i.language.getD ENGLISH) ∧ supp (i.language.getD ENGLISH) = true ∧
      ∀ s ∈ i.stopwords.getD [], U.valid s

theorem rdMany_cstr (l : List Bytes) (h : ∀ s ∈ l, U.valid s) (ts : List W) :
    rdMany (rdCS U) l.length ((l.map fun s => [W.buf (nullTerm s)]).flatten ++ ts) = some (l, ts) := by
  have := rdMany_map (rdCS U) (fun s => [W.buf (nullTerm s)]) (fun s => s) l
    (fun s hs ts => rdCS_valid U s (h s hs) ts) ts
  rwa [List.map_id'] at this

/-- Each decoded entry is a single field, so flattening the entries is the plain list. -/
theorem flatMap_singletons {α} (l : List α) (f : α → Bytes) (g : α → Fld) :
    (l.map fun af => (f af, [g af])).flatMap (fun af => af.2.map (af.1, ·))
      = l.map fun af => (f af, g af) := by
  induction l <;> simp_all

theorem decIdx_enc (is : List Info) (hh : HeadWF U supp is) (hf : FieldsWF U (allFields is))
    (ts : List W) :
    decIdx U supp (encIdx one simCode is ++ ts) = some (mergeInfo one simCode [] false is, ts) := by
  cases is with
  | nil => simp [decIdx, encIdx, Dec.bind, rdU, pure', mergeInfo]
  | cons i rest =>
    obtain ⟨hl, hs, hsw⟩ := hh
    have h1 := rdMany_cstr U (i.stopwords.getD []) hsw
      ([W.u (allFields (i :: rest)).length]
        ++ (((allFields (i :: rest)).map fun (a, f) => encField one simCode a f).flatten ++ ts))
    have h2 := rdMany_map (decField U) (fun af => encField one simCode af.1 af.2)
      (fun af => (attrBack af.1 af.2.ty, [normField one simCode af.2])) (allFields (i :: rest))
      (by
        intro af haf ts
        obtain ⟨ha, hp, hv⟩ := hf af haf
        exact decField_encField U one simCode af.1 af.2 ha hp hv ts) ts
    simp only [decIdx, encIdx, List.cons_append, List.append_assoc, List.nil_append]
    rw [Dec.bind_some _ _ _ _ _ (rdU_u _ _)]
    simp only [Nat.one_ne_zero, ne_eq, not_false_eq_true, ite_true]
    rw [Dec.bind_some _ _ _ _ _ (rdCS_valid U _ hl _), Dec.bind_some _ _ _ _ _ (rdU_u _ _)]
    simp only [List.singleton_append] at h1
    rw [Dec.bind_some _ _ _ _ _ h1]
    simp only [hs, Bool.true_eq_false, ite_false]
    rw [Dec.bind_some _ _ _ _ _ (rdU_u _ _)]
    rw [Dec.bind_some _ _ _ _ _ h2]
    simp only [pure'_apply, mergeInfo, flatMap_singletons]

def decCons (l : Bytes) (c : Cons) : Cons := ⟨c.unique, false, l, c.props, true⟩

theorem decConsBlock {β} (attrs : List Bytes) (l : Bytes) (cs : List Cons)
    (hc : ∀ c ∈ cs, c.operational → c.props ≠ [] ∧ ∀ p ∈ c.props, p ∈ attrs) (k : List Cons → Dec β) (ts : List W) :
    Dec.bind rdU (fun cc => Dec.bind (rdMany (decCons1 attrs l) cc) k) (encCons attrs cs ++ ts)
      = k ((cs.filter (·.operational)).map (decCons l)) ts := by
  have h := rdMany_map (decCons1 attrs l)
    (fun c => [W.u (if c.unique then 0 else 1), .u c.props.length]
        ++ c.props.map fun p => W.u (attrId attrs p))
    (decCons l) (cs.filter (·.operational))
    (by
      intro c hcm ts
      simp only [List.mem_filter] at hcm
      exact decCons1_enc attrs l c (hc c hcm.1 hcm.2).1 (hc c hcm.1 hcm.2).2 ts) ts
  simp only [encCons]
  rw [List.append_assoc, List.singleton_append, Dec.bind_some _ _ _ _ _ (rdU_u _ _)]
  rw [Dec.bind_some _ _ _ _ _ h]

theorem mergeInfo_stamp (l : Bytes) (rel : Bool) (is : List Info) :
    (mergeInfo one simCode [] false is).map (fun i => { i with label := l, isRel := rel })
      = mergeInfo one simCode l rel is := by
  cases is <;> rfl

/-- Well-formedness the round trip needs (all of it holds for schemas Rust builds: the attribute
dictionary, labels and types hold each name once, index creation refuses an unsupported
language, and `GRAPH.CONSTRAINT CREATE` refuses fewer than 1 property). -/
structure WF (s : Schema) : Prop where
  attrs : ∀ a ∈ s.attrs, U.valid a
  attrsNodup : s.attrs.Nodup
  names : ∀ l ∈ s.labels ++ s.types, U.valid l
  labelsNodup : s.labels.Nodup
  typesNodup : s.types.Nodup
  heads : ∀ l rel, HeadWF U supp (s.infos.filter fun i => i.label = l && i.isRel = rel)
  fields : ∀ l rel, FieldsWF U (allFields (s.infos.filter fun i => i.label = l && i.isRel = rel))
  cons : ∀ c ∈ s.cons, c.operational → ∀ p ∈ c.props, p ∈ s.attrs
  consNonempty : ∀ c ∈ s.cons, c.operational → c.props ≠ []

def entryOut (s : Schema) (rel : Bool) (il : Nat × Bytes) : Bytes × Option Info × List Cons :=
  (il.2, mergeInfo one simCode [] false (s.infos.filter fun i => i.label = il.2 && i.isRel = rel),
   ((s.cons.filter fun c => c.isRel = rel && c.label = il.2).filter (·.operational)).map (decCons il.2))

theorem decEntry_enc (s : Schema) (hw : WF U supp s) (rel : Bool) (il : Nat × Bytes) (seen : List Bytes)
    (hl : U.valid il.2) (hs : il.2 ∉ seen) (ts : List W) :
    decEntry U supp s.attrs il.1 seen (encEntry one simCode s rel il ++ ts)
      = some (entryOut one simCode s rel il, ts) := by
  obtain ⟨i, l⟩ := il
  simp only at hl hs ⊢
  have hc := decConsBlock s.attrs l (s.cons.filter fun c => c.isRel = rel && c.label = l)
    (fun c hcm hop => ⟨hw.consNonempty c (List.mem_filter.1 hcm).1 hop,
      hw.cons c (List.mem_filter.1 hcm).1 hop⟩)
    (fun cs => pure' (l, mergeInfo one simCode [] false
      (s.infos.filter fun i => i.label = l && i.isRel = rel), cs)) ts
  simp only [decEntry, encEntry, List.cons_append, List.append_assoc, List.nil_append]
  rw [Dec.bind_some _ _ _ _ _ (rdU_u _ _), Dec.bind_some _ _ _ _ _ (rdCS_valid U l hl _)]
  simp only [ne_eq, not_true_eq_false, hs, or_self, ite_false]
  rw [Dec.bind_some _ _ _ _ _ (decIdx_enc U one simCode supp _ (hw.heads l rel) (hw.fields l rel) _)]
  exact hc

theorem decEntries_enc (s : Schema) (hw : WF U supp s) (rel : Bool) (l : List Bytes) (n : Nat)
    (seen : List Bytes) (hnd : l.Nodup) (hd : ∀ x ∈ l, x ∉ seen) (hl : ∀ x ∈ l, U.valid x)
    (ts : List W) :
    decEntries U supp s.attrs l.length n seen
      (((enumFrom n l).map (encEntry one simCode s rel)).flatten ++ ts)
      = some ((enumFrom n l).map (entryOut one simCode s rel), ts) := by
  induction l generalizing n seen with
  | nil => rfl
  | cons a as ih =>
    obtain ⟨hnin, hnd'⟩ := List.nodup_cons.1 hnd
    simp only [List.length_cons, enumFrom, List.map_cons, List.flatten_cons, List.append_assoc,
      decEntries]
    rw [Dec.bind_some _ _ _ _ _
      (decEntry_enc U one simCode supp s hw rel (n, a) seen (hl a (by simp)) (hd a (by simp)) _)]
    have he : (entryOut one simCode s rel (n, a)).1 = a := rfl
    simp only [he]
    have hd' : ∀ x ∈ as, x ∉ seen ++ [a] := by
      intro x hx hm
      rcases List.mem_append.1 hm with h | h
      · exact hd x (by simp [hx]) h
      · simp at h; subst h; exact hnin hx
    rw [Dec.bind_some _ _ _ _ _
      (ih (n+1) (seen ++ [a]) hnd' hd' (fun x hx => hl x (by simp [hx])))]
    rfl

theorem enumFrom_length (n : Nat) (l : List Bytes) : (enumFrom n l).length = l.length := by
  induction l generalizing n <;> simp_all [enumFrom]

theorem enumFrom_map {β} (n : Nat) (l : List Bytes) (f : Bytes → β) :
    (enumFrom n l).map (fun il => f il.2) = l.map f := by
  induction l generalizing n <;> simp_all [enumFrom]

theorem enumFrom_mem (n : Nat) (l : List Bytes) (il : Nat × Bytes) (h : il ∈ enumFrom n l) :
    il.2 ∈ l := by
  induction l generalizing n with
  | nil => simp [enumFrom] at h
  | cons a as ih =>
    simp [enumFrom] at h
    rcases h with rfl | h
    · simp
    · exact List.mem_cons_of_mem _ (ih _ h)

theorem stamp_entry1 (s : Schema) (rel : Bool) (il : Nat × Bytes) :
    (stamp rel (entryOut one simCode s rel il)).1
      = (mergeInfo one simCode il.2 rel (s.infos.filter fun i => i.label = il.2 && i.isRel = rel)).toList := by
  simp only [stamp, entryOut]
  generalize (s.infos.filter fun i => i.label = il.2 && i.isRel = rel) = is
  cases is <;> rfl

theorem stamp_entry2 (s : Schema) (rel : Bool) (il : Nat × Bytes) :
    (stamp rel (entryOut one simCode s rel il)).2
      = ((s.cons.filter fun c => c.isRel = rel && c.label = il.2).filter (·.operational)).map normCons := by
  simp only [stamp, entryOut, List.map_map]
  apply List.map_congr_left
  intro c hc
  simp only [List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hc
  obtain ⟨⟨_, hr, hlab⟩, hop⟩ := hc
  obtain ⟨u, r, lb, ps, op⟩ := c
  simp_all [decCons, normCons]

/-- **Schema round trip**: `Schema::decode ∘ Schema::encode = normSchema`. -/
theorem decSchema_encSchema (s : Schema) (hw : WF U supp s) (ts : List W) :
    decSchema U supp (encSchema one simCode s ++ ts) = some (normSchema one simCode s, ts) := by
  have hA := rdMany_cstr U s.attrs hw.attrs
    ([W.u s.labels.length] ++ (((enumFrom 0 s.labels).map (encEntry one simCode s false)).flatten
      ++ ([W.u s.types.length] ++ (((enumFrom 0 s.types).map (encEntry one simCode s true)).flatten ++ ts))))
  have hL := decEntries_enc U one simCode supp s hw false s.labels 0 [] hw.labelsNodup
    (by simp) (fun x hx => hw.names x (List.mem_append_left _ hx))
    ([W.u s.types.length] ++ (((enumFrom 0 s.types).map (encEntry one simCode s true)).flatten ++ ts))
  have hT := decEntries_enc U one simCode supp s hw true s.types 0 [] hw.typesNodup
    (by simp) (fun x hx => hw.names x (List.mem_append_right _ hx)) ts
  simp only [decSchema, encSchema, List.append_assoc]
  rw [List.singleton_append, Dec.bind_some _ _ _ _ _ (rdU_u _ _), Dec.bind_some _ _ _ _ _ hA]
  rw [if_neg (fun h => h hw.attrsNodup)]
  rw [List.singleton_append, Dec.bind_some _ _ _ _ _ (rdU_u _ _), Dec.bind_some _ _ _ _ _ hL]
  rw [List.singleton_append, Dec.bind_some _ _ _ _ _ (rdU_u _ _), Dec.bind_some _ _ _ _ _ hT]
  simp only [pure'_apply, List.map_map, Option.some.injEq, Prod.mk.injEq, and_true]
  have e1 : ∀ rel (l : List Bytes), (enumFrom 0 l).map ((fun e => (stamp rel e).1) ∘ entryOut one simCode s rel)
      = l.map fun x => (mergeInfo one simCode x rel (s.infos.filter fun i => i.label = x && i.isRel = rel)).toList := by
    intro rel l
    rw [← enumFrom_map 0 l]; apply List.map_congr_left; intro il _
    exact stamp_entry1 one simCode s rel il
  have e2 : ∀ rel (l : List Bytes), (enumFrom 0 l).map ((fun e => (stamp rel e).2) ∘ entryOut one simCode s rel)
      = l.map fun x => ((s.cons.filter fun c => c.isRel = rel && c.label = x).filter (·.operational)).map normCons := by
    intro rel l
    rw [← enumFrom_map 0 l]; apply List.map_congr_left; intro il _
    exact stamp_entry2 one simCode s rel il
  have e3 : ∀ rel (l : List Bytes), (enumFrom 0 l).map ((fun x => x.1) ∘ entryOut one simCode s rel) = l := by
    intro rel l
    have := enumFrom_map 0 l id
    simpa [Function.comp_def, entryOut] using this
  rw [e1, e1, e2, e2, e3, e3]
  rfl

-- RUST src/serializers/mod.rs `Schema::from_graph` [PROVEN] Serial.schemaFromGraph: schemaFromGraph_fields
/-- `Schema::from_graph`: the four graph lists and the caller's attribute
table, unchanged. -/
def schemaFromGraph (attrs labels types : List Bytes) (infos : List Info) (cons : List Cons) : Schema :=
  ⟨attrs, labels, types, infos, cons⟩

theorem schemaFromGraph_fields (attrs labels types : List Bytes) (infos : List Info) (cons : List Cons) :
    (schemaFromGraph attrs labels types infos cons).attrs = attrs ∧
    (schemaFromGraph attrs labels types infos cons).labels = labels ∧
    (schemaFromGraph attrs labels types infos cons).cons = cons := ⟨rfl, rfl, rfl⟩

theorem pos_none (l : List Bytes) (p : Bytes) (h : p ∉ l) : pos l p = none := by
  induction l with
  | nil => rfl
  | cons a as ih =>
    have hap : a ≠ p := fun e => h (by simp [e])
    have : p ∉ as := fun hm => h (by simp [hm])
    simp [pos, hap, ih this]

/-- **Finding (latent)**: a constraint property absent from the attribute table is written
as id 0 (`unwrap_or(0)`) and so reloads as attribute 0. -/
theorem cons_unknown_prop (a : Bytes) (as : List Bytes) (p : Bytes) (h : p ∉ a :: as) :
    lookupAttr (a :: as) (attrId (a :: as) p) = some a := by
  simp [attrId, pos_none _ _ h, lookupAttr]

/-! ## Corrupt schemas refused (#4341) -/

/-- A schema whose id is not the one expected (out of order, or a gap) is refused. -/
theorem decEntry_wrong_id_refused (attrs seen : List Bytes) (id sid : Nat) (h : sid ≠ id)
    (name : Bytes) (ts : List W) :
    decEntry U supp attrs id seen (.u sid :: .buf (nullTerm name) :: ts) = none := by
  simp [decEntry, Dec.bind, rdU, rdCS, h, failD]

/-- A label or type listed twice is refused. -/
theorem decEntry_dup_name_refused (attrs seen : List Bytes) (id : Nat) (name : Bytes)
    (hv : U.valid name) (h : name ∈ seen) (ts : List W) :
    decEntry U supp attrs id seen (.u id :: .buf (nullTerm name) :: ts) = none := by
  simp [decEntry, Dec.bind, rdU, rdCS, U.lossy_valid name hv, h, failD]

/-- An index language `is_supported_language` refuses is refused. -/
theorem decIdx_unsupported_language_refused (lang : Bytes) (h : supp (U.lossy lang) = false)
    (ts : List W) :
    decIdx U supp (.u 1 :: .buf (nullTerm lang) :: .u 0 :: ts) = none := by
  simp [decIdx, Dec.bind, rdU, rdCS, rdMany, pure', h, failD]

/-- A constraint type other than 0 (unique) and 1 (mandatory) is refused. -/
theorem decCons1_bad_type_refused (attrs : List Bytes) (name : Bytes) (ct : Nat) (h : 1 < ct)
    (ts : List W) : decCons1 attrs name (.u ct :: ts) = none := by
  simp [decCons1, Dec.bind, rdU, h, failD]

/-- A constraint over no attribute is refused. -/
theorem decCons1_no_fields_refused (attrs : List Bytes) (name : Bytes) (ct : Nat) (h : ct ≤ 1)
    (ts : List W) : decCons1 attrs name (.u ct :: .u 0 :: ts) = none := by
  have : ¬ 1 < ct := by omega
  simp [decCons1, Dec.bind, rdU, this, failD]

/-- A constraint attribute id the dictionary does not have is refused (it was read as `attr_<i>`). -/
theorem decCons1_unknown_attr_refused (attrs : List Bytes) (name : Bytes) (ct i : Nat) (h : ct ≤ 1)
    (hi : attrs.length ≤ i) (ts : List W) :
    decCons1 attrs name (.u ct :: .u 1 :: .u i :: ts) = none := by
  have : ¬ 1 < ct := by omega
  simp [decCons1, Dec.bind, rdU, rdMany, rdAttr, lookupAttr, List.getElem?_eq_none hi, this, failD]

/-- An attribute name listed twice is refused. -/
theorem decSchema_dup_attr_refused (a : Bytes) (hv : U.valid a) (ts : List W) :
    decSchema U supp (.u 2 :: .buf (nullTerm a) :: .buf (nullTerm a) :: ts) = none := by
  simp [decSchema, Dec.bind, rdU, rdMany, rdCS, pure', U.lossy_valid a hv, failD]

end RedisLayer.Serial
