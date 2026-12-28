import FalkorNativeIndex.Index
set_option linter.unusedSimpArgs false

/-!
# The per-label column counts of `FalkorDbIndex` (#3751)

`FalkorDbIndex` keeps, beside the column maps, how many columns each label (node) or type (edge) has
(`node_labels`, `edge_labels`), so a write asks about the labels it touches rather than walking every column
(`label_indexed`). `insert_column` adds one when it creates a column, `drop_column` takes one off and removes
the label at zero. The invariant `Inv`: a label is in the map exactly when some column has it, with exactly the
number of columns it has.
-/

namespace NI

/-- A column map with its label counts, and the number of columns ever created (`indexes_created`). -/
structure LabelIdx where
  ix : FalkorDbIndex
  nodeLabels : List (String × Nat)
  edgeLabels : List (String × Nat)
  indexesCreated : Nat

namespace LabelIdx

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::labels` [PROVEN] LabelIdx.labels: labels_setLabels
/-- `labels`. -/
def labels (x : LabelIdx) : EntityType → List (String × Nat)
  | .node => x.nodeLabels
  | .relationship => x.edgeLabels

/-- `labels_mut`, as a functional update. -/
def setLabels (x : LabelIdx) : EntityType → List (String × Nat) → LabelIdx
  | .node, m => { x with nodeLabels := m }
  | .relationship, m => { x with edgeLabels := m }

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::labels_mut` [PROVEN] LabelIdx.labelsMut: labelsMut_spec
def labelsMut (x : LabelIdx) (e : EntityType) (f : List (String × Nat) → List (String × Nat)) : LabelIdx :=
  x.setLabels e (f (x.labels e))

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::label_indexed` [PROVEN] LabelIdx.labelIndexed: labelIndexed_spec, labelIndexed_iff (count = membership under Inv). A vector index counts too, which this model leaves out: tested by a_label_is_indexed_while_it_has_a_vector_index
/-- `FalkorDbIndex::label_indexed`: `labels(entity).contains_key(label)`. -/
def labelIndexed (x : LabelIdx) (e : EntityType) (label : String) : Bool := (hmGet (x.labels e) label).isSome

/-- `FalkorDbIndex::new`. -/
def new : LabelIdx := ⟨FalkorDbIndex.new, [], [], 0⟩

/-- `FalkorDbIndex::insert_column`: `indexes_created += 1`, put the column, and count the label unless the
    column replaced one (`replaced.is_none()`). -/
def insertColumn (x : LabelIdx) (e : EntityType) (label attr : String) (column : IndexColumn)
    (state : BuildState) : LabelIdx :=
  let x1 := { x with ix := x.ix.insertColumn e label attr column state, indexesCreated := x.indexesCreated + 1 }
  match x.ix.entry e label attr with
  | none => x1.labelsMut e (fun m => hmInsert m label ((hmGet m label).getD 0 + 1))
  | some _ => x1

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::uncount_label` [PROVEN] the counts' part of LabelIdx.dropColumn: labels_drop, inv_drop. `drop_index` also calls it for a vector index, which this model leaves out: tested by a_label_is_indexed_while_it_has_a_vector_index
/-- `FalkorDbIndex::drop_column`: if a column was removed, `*count -= 1` and drop the label at zero
    (`uncount_label`). -/
def dropColumn (x : LabelIdx) (e : EntityType) (label attr : String) : LabelIdx :=
  match x.ix.entry e label attr with
  | some _ =>
    let x1 := { x with ix := x.ix.dropColumn e label attr }
    x1.labelsMut e (fun m =>
      match hmGet m label with
      | some n => if n - 1 = 0 then hmRemove m label else hmUpdate m label (fun _ => n - 1)
      | none => m)
  | none => x

-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::has_indexes` [PROVEN] LabelIdx.hasIndexes: hasIndexes_eq (under Inv, FalkorDbIndex.hasColumns). A vector index counts too, which this model leaves out: tested by a_label_is_indexed_while_it_has_a_vector_index
/-- `FalkorDbIndex::has_indexes`: `!labels(entity).is_empty()`. -/
def hasIndexes (x : LabelIdx) (e : EntityType) : Bool := !(x.labels e).isEmpty

/-! ## Accessors -/

theorem labels_setLabels (x : LabelIdx) (e e' : EntityType) (m) :
    (x.setLabels e m).labels e' = if e = e' then m else x.labels e' := by
  cases e <;> cases e' <;> rfl

theorem labelIndexed_spec (x : LabelIdx) (e : EntityType) (label : String) :
    x.labelIndexed e label = true ↔ ∃ n, hmGet (x.labels e) label = some n := by
  simp [labelIndexed, Option.isSome_iff_exists]

theorem labelsMut_spec (x : LabelIdx) (e : EntityType) (f) : (x.labelsMut e f).labels e = f (x.labels e) := by
  simp [labelsMut, labels_setLabels]

/-! ## The invariant -/

/-- Columns with label `l`. -/
def cnt {V : Type} (m : List (IndexKey × V)) (l : String) : Nat := m.countP (fun p => p.1.1 == l)

def keysNodup {V : Type} (m : List (IndexKey × V)) : Prop := (m.map (·.1)).Nodup

theorem filter_ne_self {V : Type} (m : List (IndexKey × V)) (k : IndexKey) (hk : k ∉ m.map (·.1)) :
    m.filter (fun p => !(p.1 == k)) = m := by
  rw [List.filter_eq_self]; intro p hp; simp
  intro h; exact hk (h ▸ List.mem_map_of_mem hp)

theorem cnt_filter_ne {V : Type} (k : IndexKey) (l : String) :
    ∀ (m : List (IndexKey × V)), keysNodup m → k ∈ m.map (·.1) →
      cnt (m.filter (fun p => !(p.1 == k))) l + (if k.1 == l then 1 else 0) = cnt m l
  | [], _, h => by simp at h
  | (pk, pv) :: ps, hn, hk => by
    simp only [keysNodup, List.map_cons, List.nodup_cons] at hn
    by_cases h : pk = k
    · subst h
      have := filter_ne_self ps pk hn.1
      simp [cnt, List.filter_cons, this, List.countP_cons]
    · have hk' : k ∈ ps.map (·.1) := by
        simp only [List.map_cons, List.mem_cons] at hk; rcases hk with hk | hk
        · exact absurd hk.symm h
        · exact hk
      have ih := cnt_filter_ne k l ps hn.2 hk'
      have h' : (pk == k) = false := by simpa using h
      simp only [cnt, List.filter_cons, h', Bool.not_false, ite_true, List.countP_cons] at ih ⊢
      omega

theorem cnt_hmInsert {V : Type} (m : List (IndexKey × V)) (k : IndexKey) (v : V) (l : String)
    (hn : keysNodup m) :
    cnt (hmInsert m k v) l = if k ∈ m.map (·.1) then cnt m l else cnt m l + (if k.1 == l then 1 else 0) := by
  unfold hmInsert
  by_cases hk : k ∈ m.map (·.1)
  · have := cnt_filter_ne k l m hn hk
    simp only [hk, ite_true, cnt, List.countP_cons] at this ⊢
    omega
  · simp [hk, filter_ne_self m k hk, cnt, List.countP_cons]

theorem nodup_hmInsert {V : Type} (m : List (IndexKey × V)) (k : IndexKey) (v : V) (hn : keysNodup m) :
    keysNodup (hmInsert m k v) := by
  unfold keysNodup hmInsert
  simp only [List.map_cons, List.nodup_cons]
  refine ⟨?_, ?_⟩
  · intro h
    simp only [List.mem_map, List.mem_filter] at h
    obtain ⟨p, ⟨_, hp⟩, rfl⟩ := h
    simp at hp
  · exact hn.sublist (List.filter_sublist.map _)

theorem nodup_hmRemove {V : Type} (m : List (IndexKey × V)) (k : IndexKey) (hn : keysNodup m) :
    keysNodup (hmRemove m k) := by
  unfold keysNodup hmRemove
  exact hn.sublist (List.filter_sublist.map _)

theorem hmGet_none_iff {V : Type} (m : List (IndexKey × V)) (k : IndexKey) :
    hmGet m k = none ↔ k ∉ m.map (·.1) := by
  unfold hmGet
  simp only [Option.map_eq_none_iff, List.find?_eq_none, List.mem_map, not_exists, not_and, beq_iff_eq, Bool.not_eq_true']


/-- **The label counts are exact**: for each entity kind the column keys are distinct, and a label is in
    the map exactly when some column has it, with the number of columns that have it. -/
def Inv (x : LabelIdx) : Prop :=
  ∀ e, keysNodup (x.ix.columns e) ∧
    ∀ l, hmGet (x.labels e) l = if cnt (x.ix.columns e) l = 0 then none else some (cnt (x.ix.columns e) l)

theorem inv_new : Inv new := by
  intro e; cases e <;> refine ⟨by simp [keysNodup, new, FalkorDbIndex.new, FalkorDbIndex.columns], fun l => ?_⟩ <;>
    simp [new, FalkorDbIndex.new, FalkorDbIndex.columns, labels, cnt, hmGet]

/-- **`has_indexes` is exact**: some label is counted exactly when the kind has a column. -/
theorem hasIndexes_eq (x : LabelIdx) (hx : Inv x) (e : EntityType) : x.hasIndexes e = x.ix.hasColumns e := by
  have h := (hx e).2
  unfold hasIndexes FalkorDbIndex.hasColumns
  cases hc : x.ix.columns e with
  | nil =>
    cases hl : x.labels e with
    | nil => rfl
    | cons p ps =>
      have := h p.1
      simp [hl, hc, hmGet, cnt] at this
  | cons c cs =>
    cases hl : x.labels e with
    | nil =>
      have := h c.1.1
      simp [hl, hc, hmGet, cnt] at this
    | cons p ps => rfl

/-- **`label_indexed` is exact**: some column has the label. -/
theorem labelIndexed_iff (x : LabelIdx) (hx : Inv x) (e : EntityType) (label : String) :
    x.labelIndexed e label = true ↔ ∃ attr, (label, attr) ∈ (x.ix.columns e).map (·.1) := by
  rw [labelIndexed_spec]
  have := (hx e).2 label
  constructor
  · rintro ⟨n, hn⟩
    rw [this] at hn
    by_cases h0 : cnt (x.ix.columns e) label = 0
    · simp [h0] at hn
    · have : 0 < cnt (x.ix.columns e) label := Nat.pos_of_ne_zero h0
      unfold cnt at this
      obtain ⟨p, hp, hpl⟩ := List.countP_pos_iff.1 this
      simp only [beq_iff_eq] at hpl
      exact ⟨p.1.2, List.mem_map.2 ⟨p, hp, by ext <;> simp [hpl]⟩⟩
  · rintro ⟨attr, ha⟩
    rw [this]
    have : 0 < cnt (x.ix.columns e) label := by
      unfold cnt; rw [List.countP_pos_iff]
      obtain ⟨p, hp, hpe⟩ := List.mem_map.1 ha
      exact ⟨p, hp, by rw [hpe]; simp⟩
    simp [Nat.pos_iff_ne_zero.1 this]

theorem columns_insert (x : LabelIdx) (e e' : EntityType) (label attr : String) (c st) :
    ((x.insertColumn e label attr c st).ix.columns e') =
      if e = e' then hmInsert (x.ix.columns e) (label, attr) (IndexEntry.new c st) else x.ix.columns e' := by
  unfold insertColumn
  cases h : x.ix.entry e label attr <;> cases e <;> cases e' <;>
    simp [labelsMut, setLabels, FalkorDbIndex.insertColumn, FalkorDbIndex.columnsMut, FalkorDbIndex.columns,
      FalkorDbIndex.setColumns]

theorem columns_drop (x : LabelIdx) (e e' : EntityType) (label attr : String) :
    ((x.dropColumn e label attr).ix.columns e') =
      if e = e' ∧ (x.ix.entry e label attr).isSome then hmRemove (x.ix.columns e) (label, attr) else x.ix.columns e' := by
  unfold dropColumn
  cases h : x.ix.entry e label attr <;> cases e <;> cases e' <;>
    simp [labelsMut, setLabels, FalkorDbIndex.dropColumn, FalkorDbIndex.columnsMut, FalkorDbIndex.columns,
      FalkorDbIndex.setColumns]

theorem entry_eq (x : LabelIdx) (e : EntityType) (label attr : String) :
    x.ix.entry e label attr = hmGet (x.ix.columns e) (label, attr) := rfl

theorem mem_of_some {V : Type} (m : List (IndexKey × V)) (k : IndexKey) (v : V) (h : hmGet m k = some v) :
    k ∈ m.map (·.1) := by
  by_cases hk : k ∈ m.map (·.1)
  · exact hk
  · have := (hmGet_none_iff m k).2 hk
    rw [this] at h; cases h

theorem ix_insert (x : LabelIdx) (e : EntityType) (label attr : String) (c st) :
    (x.insertColumn e label attr c st).ix = x.ix.insertColumn e label attr c st := by
  unfold insertColumn; cases x.ix.entry e label attr <;> cases e <;> rfl

theorem labels_insert (x : LabelIdx) (e e' : EntityType) (label attr : String) (c st) :
    (x.insertColumn e label attr c st).labels e' =
      if (x.ix.entry e label attr).isNone ∧ e = e' then
        hmInsert (x.labels e) label ((hmGet (x.labels e) label).getD 0 + 1)
      else x.labels e' := by
  unfold insertColumn
  cases h : x.ix.entry e label attr <;> cases e <;> cases e' <;> simp [labelsMut, setLabels, labels]

theorem ix_drop (x : LabelIdx) (e : EntityType) (label attr : String) :
    (x.dropColumn e label attr).ix = if (x.ix.entry e label attr).isSome then x.ix.dropColumn e label attr else x.ix := by
  unfold dropColumn; cases x.ix.entry e label attr <;> cases e <;> simp [labelsMut, setLabels]

theorem labels_drop (x : LabelIdx) (e e' : EntityType) (label attr : String) :
    (x.dropColumn e label attr).labels e' =
      if (x.ix.entry e label attr).isSome ∧ e = e' then
        (match hmGet (x.labels e) label with
          | some n => if n - 1 = 0 then hmRemove (x.labels e) label else hmUpdate (x.labels e) label (fun _ => n - 1)
          | none => x.labels e)
      else x.labels e' := by
  unfold dropColumn
  cases h : x.ix.entry e label attr <;> cases e <;> cases e' <;> simp [labelsMut, setLabels, labels]

/-- **`insert_column` keeps the label counts exact**: a new column counts its label once (the label
    appears if it had none), a replaced one changes no count. -/
theorem inv_insert (x : LabelIdx) (hx : Inv x) (e : EntityType) (label attr : String) (c st) :
    Inv (x.insertColumn e label attr c st) := by
  intro e'
  have hc := columns_insert x e e' label attr c st
  have hlab := labels_insert x e e' label attr c st
  by_cases hee : e = e'
  · subst hee
    obtain ⟨hn, hL⟩ := hx e
    simp only [ite_true] at hc
    rw [entry_eq] at hlab
    cases hg : hmGet (x.ix.columns e) (label, attr) with
    | none =>
      have hk := (hmGet_none_iff _ _).1 hg
      refine ⟨?_, fun l => ?_⟩
      · rw [hc]; exact nodup_hmInsert _ _ _ hn
      · rw [hc]
        simp only [hg, Option.isNone_none, and_self, ite_true] at hlab
        rw [hlab, cnt_hmInsert _ _ _ _ hn]
        simp only [hk, ite_false, hmGet_insert]
        by_cases hlb : label = l
        · subst hlb
          have := hL label
          cases hm : hmGet (x.labels e) label with
          | none => rw [hm] at this; simp at this ⊢; simp [this]
          | some n =>
            rw [hm] at this
            by_cases h0 : cnt (x.ix.columns e) label = 0 <;> simp [h0] at this ⊢ <;> simp [this]
        · simp [hlb, hL l, show (label == l) = false by simpa using hlb]
    | some v =>
      have hk := mem_of_some _ _ _ hg
      refine ⟨?_, fun l => ?_⟩
      · rw [hc]; exact nodup_hmInsert _ _ _ hn
      · rw [hc]
        simp only [hg, Option.isNone_some, Bool.false_eq_true, false_and, ite_false] at hlab
        rw [hlab, cnt_hmInsert _ _ _ _ hn]
        simp only [hk, ite_true]
        exact hL l
  · have h1 := hx e'
    have hh : (x.insertColumn e label attr c st).ix.columns e' = x.ix.columns e' := by rw [hc]; simp [hee]
    refine ⟨by rw [hh]; exact h1.1, fun l => ?_⟩
    rw [hh, hlab]; simp only [hee, and_false, ite_false]; exact h1.2 l

/-- **`drop_column` keeps the label counts exact**: a removed column takes one off its label's count (no
    underflow: the label had at least that column) and the label leaves the map at zero. -/
theorem inv_drop (x : LabelIdx) (hx : Inv x) (e : EntityType) (label attr : String) :
    Inv (x.dropColumn e label attr) := by
  intro e'
  have hc := columns_drop x e e' label attr
  have hlab := labels_drop x e e' label attr
  by_cases hee : e = e'
  · subst hee
    obtain ⟨hn, hL⟩ := hx e
    rw [entry_eq] at hc hlab
    cases hg : hmGet (x.ix.columns e) (label, attr) with
    | none =>
      simp only [hg, Option.isSome_none, Bool.false_eq_true, and_false, false_and, ite_false] at hc hlab
      exact ⟨by rw [hc]; exact hn, fun l => by rw [hc, hlab]; exact hL l⟩
    | some v =>
      have hk := mem_of_some _ _ _ hg
      simp only [hg, Option.isSome_some, and_self, ite_true] at hc hlab
      refine ⟨by rw [hc]; exact nodup_hmRemove _ _ hn, fun l => ?_⟩
      have hcnt := cnt_filter_ne (V := IndexEntry) (label, attr) l _ hn hk
      have hrm : cnt (hmRemove (x.ix.columns e) (label, attr)) l + (if label == l then 1 else 0) = cnt (x.ix.columns e) l := hcnt
      rw [hc]
      have hLl := hL label
      have hrm0 : cnt (hmRemove (x.ix.columns e) (label, attr)) label + 1 = cnt (x.ix.columns e) label := by
        have h := cnt_filter_ne (V := IndexEntry) (label, attr) label _ hn hk
        simp only [beq_self_eq_true, ite_true] at h
        exact h
      have hpos : 0 < cnt (x.ix.columns e) label := by omega
      simp only [Nat.pos_iff_ne_zero.1 hpos, ite_false] at hLl
      rw [hLl] at hlab
      simp only [] at hlab
      rw [hlab]
      by_cases hlb : label = l
      · subst hlb
        by_cases h0 : cnt (hmRemove (x.ix.columns e) (label, attr)) label = 0
        · have : cnt (x.ix.columns e) label - 1 = 0 := by omega
          simp [this, hmGet_remove, h0]
        · have : ¬ cnt (x.ix.columns e) label - 1 = 0 := by omega
          simp [this, hmGet_update, hLl, h0]; omega
      · have : (label == l) = false := by simpa using hlb
        simp only [this] at hrm
        have hrm' : cnt (hmRemove (x.ix.columns e) (label, attr)) l = cnt (x.ix.columns e) l := by simpa using hrm
        rw [hrm']
        by_cases h0 : cnt (x.ix.columns e) label - 1 = 0
        · simp only [h0, ite_true, hmGet_remove, hlb, ite_false]; exact hL l
        · simp only [h0, ite_false, hmGet_update, hlb]; exact hL l
  · have h1 := hx e'
    have hh : (x.dropColumn e label attr).ix.columns e' = x.ix.columns e' := by rw [hc]; simp [hee]
    refine ⟨by rw [hh]; exact h1.1, fun l => ?_⟩
    rw [hh, hlab]; simp only [hee, and_false, ite_false]; exact h1.2 l

/-- `insert_column` bumps `indexes_created`, the new entry's generation. -/
theorem insertColumn_created (x : LabelIdx) (e : EntityType) (label attr : String) (c st) :
    (x.insertColumn e label attr c st).indexesCreated = x.indexesCreated + 1 := by
  unfold insertColumn; cases x.ix.entry e label attr <;> cases e <;> rfl

end LabelIdx
end NI
