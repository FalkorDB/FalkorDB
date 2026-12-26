import FalkorIndexLayer.Holds
import FalkorIndexLayer.IndexerM
import FalkorIndexLayer.IndexGaps
import FalkorIndexLayer.EdgeResync
import FalkorIndexLayer.LeafAosD
set_option linter.unusedSimpArgs false
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace IndexLayer.Pinned
open IndexLayer

/-! ### `IndexQuery::holds` -/
section Holds
open IndexLayer.Holds
variable {V P R : Type} (ev : Ev V P R) (get : String → Option V)

/-- `=`, range and `IN` never raise: for them `holds` is just the predicate. -/
theorem holds_plain (q : Q V)
    (h : (∃ k v, q = .equal k v) ∨ (∃ k a b c d, q = .range k a b c d) ∨ (∃ k v, q = .inList k v)) :
    q.holds ev get = q.holdsValues ev get := by
  apply holds_of_not_raises
  rcases h with ⟨_, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, rfl⟩ <;> rfl

/-- A missing property neither raises on `value IN property` nor holds. -/
theorem arrayContains_missing (k : String) (v : V) (h : get k = none) :
    (Q.arrayContains k v).holds ev get = false := by
  simp [Q.holds, Q.raises, Q.holdsValues, h]

/-- A range with an upper bound holds exactly for a property ordered below it, or equal to it when
the bound is inclusive. -/
theorem holdsValues_upper_bound (k : String) (m : V) (incMin incMax : Bool) :
    (Q.range k none (some m) incMin incMax).holdsValues ev get = true ↔
      ∃ v, get k = some v ∧ (ev.ord v m = some .lt ∨ (incMax = true ∧ ev.ord v m = some .eq)) := by
  cases hg : get k with
  | none => simp [Q.holdsValues, hg]
  | some v =>
    cases ho : ev.ord v m with
    | none => simp [Q.holdsValues, hg, ho]
    | some o => cases o <;> cases incMax <;> simp [Q.holdsValues, hg, ho]

/-- For a `distance()` query around a point, a property that is not a point holds unless it is null:
a null is within no radius, anything else is kept for the filter to reject. -/
theorem holdsValues_point_non_point (k : String) (point radius v : V) (p : P) (hg : get k = some v)
    (hp : ev.pt point = some p) (hv : ev.pt v = none) :
    (Q.point k point radius).holdsValues ev get = !ev.isNull v := by
  simp [Q.holdsValues, hg, hp, hv]

end Holds

/-! ### Tickets, the const assert, decoding and values -/

/-- A population ticket is current exactly while the label's entry exists under its generation. -/
theorem isTicketCurrent_iff (I : Meta.Ixr) (tk : Meta.Ticket) :
    I.isTicketCurrent tk = true ↔ ∃ x, I.map.get tk.label = some x ∧ x.id = tk.gen := by
  unfold Meta.Ixr.isTicketCurrent
  cases I.map.get tk.label <;> simp

/-- The tree parameters the const assert admits. -/
theorem constAssert_iff (L B D : Nat) :
    Leaf.constAssert L B D = true ↔ 2 ≤ L ∧ L ≤ 256 ∧ 4 ≤ B ∧ (D = 1 ∨ D = 2 ∨ D = 4 ∨ D = 8) := by
  simp [Leaf.constAssert, Leaf.docBytesAssert_iff, and_assoc]

set_option maxRecDepth 4000 in
/-- `hex_nibble` gives a non-zero value only for a lower-case hex digit, and then that digit's value. -/
theorem hexNibble_only_hex (c : Nat) (h : c < 256) (hz : hexNibble c ≠ 0) : hexDigit (hexNibble c) = c := by
  have : ∀ c < 256, hexNibble c ≠ 0 → hexDigit (hexNibble c) = c := by decide
  exact this c h hz

/-- A boolean is indexed as the number 0 (`false`) or 1 (`true`). -/
theorem valueToNumeric_bool :
    valueToNumeric (.bool false) = some (.fin 0) ∧ valueToNumeric (.bool true) = some (.fin 1) := ⟨rfl, rfl⟩

/-- `value IN property` with a number or boolean looks up the closed range `[v, v]`. -/
theorem arrayContains_closed_range (fields : Attr → Bool) (k : Attr) (hf : fields k = true) (i : Int) (b : Bool) :
    buildQ fields (.arrayContains k (.int i)) = some (.numeric k .numArr (.fin i) (.fin i) true true) ∧
    buildQ fields (.arrayContains k (.bool b)) =
      some (.numeric k .numArr (.fin (if b then 1 else 0)) (.fin (if b then 1 else 0)) true true) := by
  simp [buildQ, hf]

/-- A document that is not in the table matches no query. -/
theorem sees_absent (t : Table) (id : Nat) (q : QN) (h : t id = none) : t.sees id q = false := by
  simp [Table.sees, h]

/-! ### Rolling back an edge index after a failed query -/

/-- Every published edge id still live in the committed graph ends up with its document, under its
committed endpoints. -/
theorem resyncEdges_restores (build : Nat × Nat × Nat → Doc) (committed priv : Iter.Ep) (pub : List Nat)
    (t1 : Iter.ETable) (s d e : Nat) (he : e ∈ pub) (hc : committed e = some (s, d)) :
    Iter.resyncEdges build committed priv pub t1 (s, d, e) = some (build (s, d, e)) := by
  have h1 := (Iter.resyncEdgeKeys_spec committed priv pub s d e).1.2 ⟨he, hc⟩
  have h2 : (s, d, e) ∉ (Iter.resyncEdgeKeys committed priv pub).2 := by
    intro h
    have := ((Iter.resyncEdgeKeys_spec committed priv pub s d e).2.1 h).2.1
    rw [hc] at this; cases this
  unfold Iter.resyncEdges
  rw [Iter.commitEdge_lookup, ite_eq_right h2, ite_eq_left h1]

/-! ### Index definitions: names, limits, language, dropping -/

/-- A name has a NUL exactly when `'\0'` is one of its characters. -/
theorem hasNul_iff (s : String) : Meta.Idx.hasNul s = true ↔ Char.ofNat 0 ∈ s.toList := by
  simp [Meta.Idx.hasNul]

/-- `english`, in any ASCII case, is RediSearch's default language and no other word is. -/
theorem isEnglish_cases : Meta.Idx.isEnglish "English" = true ∧ Meta.Idx.isEnglish "ENGLISH" = true ∧
    Meta.Idx.isEnglish "english" = true ∧ Meta.Idx.isEnglish "french" = false := by decide

/-- The RediSearch limits: 32 text fields in a narrow spec, 128 in a wide one. -/
theorem textField_limits : Meta.Idx.textCap false = 32 ∧ Meta.Idx.textCap true = 128 := by decide

/-- The label's fulltext fields after a statement: the ones it had, plus the new ones if the
statement is a fulltext one. -/
theorem ftAfter_count (existing : Option Meta.Idx) (t : Meta.IType) (n : Nat) :
    Meta.Ixr.ftAfter existing t n =
      (match existing with | some x => x.fulltextFieldCount | none => 0) +
        (if t = .fulltext then n else 0) := by
  cases existing <;> rfl

/-- With no language given, only a fulltext index without one gets `english`; any other entry keeps
its language. -/
theorem finish_default_language (t : Meta.IType) (stop : Option (List String)) (total : Nat) (x : Meta.Idx) :
    (Meta.Ixr.finish t none stop total x).language =
      if x.language = none ∧ t = .fulltext then some "english" else x.language := by
  unfold Meta.Ixr.finish
  by_cases h : x.language = none ∧ t = .fulltext <;> cases stop <;>
    simp [Meta.Idx.setProgress, Meta.Idx.setStopwords, Meta.Idx.setLanguage, Option.isNone_iff_eq_none, h]

/-- Dropping a type an attribute is indexed with is reported as a removal, and the attribute keeps no
field of that type. -/
theorem dropAttrs_removes (t : Meta.IType) (x : Meta.Idx) (r : Bool) (a : String) (fs : List Meta.Field)
    (hg : x.getFields a = some fs) (ht : fs.any (·.ty == t) = true) :
    (Meta.Ixr.dropAttrs t x r [a]).2 = true ∧
    ∀ fs', (Meta.Ixr.dropAttrs t x r [a]).1.getFields a = some fs' → ∀ f ∈ fs', f.ty ≠ t := by
  simp only [Meta.Ixr.dropAttrs, hg, ht, ite_true]
  refine ⟨by trivial, fun fs' h f hf => ?_⟩
  split at h
  · have hs : (x.fields.get a).isSome = true := by
      have : x.fields.get a = some fs := hg
      simp [this]
    simp only [Meta.Idx.getFields, Meta.Idx.removeField, hs, ite_true, Meta.AMap.get_erase] at h
    simp at h
  · have hg' : x.fields.get a = some fs := hg
    simp only [Meta.Idx.getFields, Meta.Idx.retainFields, Meta.AMap.get_modify, ite_true, hg',
      Option.map_some, Option.some.injEq] at h
    subst h
    simpa using (List.mem_filter.1 hf).2

/-- A vector query returns results only when the spec, the query node and the iterator all exist. -/
theorem vectorQ_needs_all (s : Nat) (c n i : Bool) (l : List (Iter.Key × Nat)) :
    ((c = false ∨ n = false ∨ i = false) → Iter.vectorQ (some s) c n i l = Iter.RIter.empty) ∧
    (c = true → n = true → i = true → Iter.vectorQ (some s) c n i l = Iter.RIter.new l) := by
  refine ⟨fun h => ?_, fun hc hn hi => by simp [Iter.vectorQ, hc, hn, hi]⟩
  rcases h with rfl | rfl | rfl <;> simp [Iter.vectorQ]

end IndexLayer.Pinned
