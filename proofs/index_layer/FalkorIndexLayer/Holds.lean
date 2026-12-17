/-!
# `IndexQuery`: `keys`, `holds`, `raises`, `holds_values` (`graph/src/index/mod.rs`, #3751)

When the native index declines a query's shape, or a value is one no index lookup answers exactly, the
index scan falls back to a **label scan whose predicate is `IndexQuery::holds`** (`node_by_index_scan.rs`
`NodeByIndexScanOp::next`, `runtime.rs` `node_holds`): the planner may have dropped the predicate it pushed,
so this is the only check the rows get.

`IndexQuery<Value>` is modelled as `Q V` over an abstract value type `V`. What `holds_values` asks of the
runtime (`all_equals`, `list_contains`, `compare_value`, `Point::distance`, the `Value` variants it matches
on) is the structure `Ev`, whose fields are **universally quantified parameters**, not assumptions: every
theorem below is about the logic of `holds` itself (conjunction, disjunction, `raises` first, the null and
missing-attribute rules, the point and array-contains special cases) for *any* such primitives.
`get` is the attribute reader the scan passes (`&mut impl FnMut(&ArcStr) -> Option<Value>`); it is modelled as
a pure function of the key, which is what `node_holds` gives (pending value, else the graph's).
-/
namespace IndexLayer.Holds

/-- `IndexQuery<T>` (`mod.rs`). -/
inductive Q (V : Type) where
  | equal (key : String) (value : V)
  | range (key : String) (min max : Option V) (includeMin includeMax : Bool)
  | and (cs : List (Q V))
  | or (cs : List (Q V))
  | point (key : String) (point radius : V)
  | inList (key : String) (list : V)
  | arrayContains (key : String) (value : V)

/-! ## `IndexQuery::keys` -/

mutual
/-- `keys` (`mod.rs`): push each attribute not yet in `out`, in first-occurrence order. -/
def Q.keys {V : Type} : Q V → List String → List String
  | .equal k _, out | .range k .. , out | .point k .., out | .inList k _, out | .arrayContains k _, out =>
    if k ∈ out then out else out ++ [k]
  | .and cs, out | .or cs, out => keysList cs out
def keysList {V : Type} : List (Q V) → List String → List String
  | [], out => out
  | c :: cs, out => keysList cs (c.keys out)
end

mutual
/-- The attributes a query names (spec for `keys`). -/
def Q.attrs {V : Type} : Q V → List String
  | .equal k _ | .range k .. | .point k .. | .inList k _ | .arrayContains k _ => [k]
  | .and cs | .or cs => attrsList cs
def attrsList {V : Type} : List (Q V) → List String
  | [] => []
  | c :: cs => c.attrs ++ attrsList cs
end

mutual
theorem Q.keys_prefix {V : Type} : ∀ (q : Q V) (out : List String), ∃ r, q.keys out = out ++ r
  | .equal k _, out | .range k .. , out | .point k .., out | .inList k _, out | .arrayContains k _, out => by
    simp only [Q.keys]; split
    · exact ⟨[], by simp⟩
    · exact ⟨[k], rfl⟩
  | .and cs, out | .or cs, out => by simp only [Q.keys]; exact keysList_prefix cs out
theorem keysList_prefix {V : Type} : ∀ (cs : List (Q V)) (out : List String), ∃ r, keysList cs out = out ++ r
  | [], out => ⟨[], by simp [keysList]⟩
  | c :: cs, out => by
    obtain ⟨r1, h1⟩ := Q.keys_prefix c out
    obtain ⟨r2, h2⟩ := keysList_prefix cs (c.keys out)
    exact ⟨r1 ++ r2, by simp only [keysList]; rw [h2, h1]; simp⟩
end

mutual
-- RUST graph/src/index/mod.rs `IndexQuery::keys` [PROVEN] Holds.Q.mem_keys (exactly the named attributes), Q.nodup_keys (once each), Q.keys_prefix (first-occurrence order)
/-- **`keys` adds exactly the attributes the query names** (each once), after those already in `out`. -/
theorem Q.mem_keys {V : Type} : ∀ (q : Q V) (out : List String) (x : String),
    x ∈ q.keys out ↔ x ∈ out ∨ x ∈ q.attrs
  | .equal k _, out, x | .range k .., out, x | .point k .., out, x | .inList k _, out, x
  | .arrayContains k _, out, x => by
    simp only [Q.keys, Q.attrs]; split
    · next h => constructor
                · intro hx; exact Or.inl hx
                · rintro (hx | hx)
                  · exact hx
                  · simp at hx; subst hx; exact h
    · simp
  | .and cs, out, x | .or cs, out, x => by simp only [Q.keys, Q.attrs]; exact keysList_mem cs out x
theorem keysList_mem {V : Type} : ∀ (cs : List (Q V)) (out : List String) (x : String),
    x ∈ keysList cs out ↔ x ∈ out ∨ x ∈ attrsList cs
  | [], out, x => by simp [keysList, attrsList]
  | c :: cs, out, x => by
    simp only [keysList, attrsList, List.mem_append]
    rw [keysList_mem cs (c.keys out) x, Q.mem_keys c out x]
    exact or_assoc
end

mutual
/-- `keys` keeps `out` duplicate-free: each attribute appears once, at its first occurrence. -/
theorem Q.nodup_keys {V : Type} : ∀ (q : Q V) (out : List String), out.Nodup → (q.keys out).Nodup
  | .equal k _, out, h | .range k .., out, h | .point k .., out, h | .inList k _, out, h
  | .arrayContains k _, out, h => by
    simp only [Q.keys]; split
    · exact h
    · next hk => exact List.nodup_append.mpr ⟨h, by simp, by simp; intro y hy hyk; subst hyk; exact hk hy⟩
  | .and cs, out, h | .or cs, out, h => by simp only [Q.keys]; exact nodup_keysList cs out h
theorem nodup_keysList {V : Type} : ∀ (cs : List (Q V)) (out : List String), out.Nodup →
    (keysList cs out).Nodup
  | [], out, h => by simpa [keysList] using h
  | c :: cs, out, h => by simp only [keysList]; exact nodup_keysList cs _ (Q.nodup_keys c out h)
end

/-! ## `holds`, `raises`, `holds_values` -/

/-- What `holds_values` and `raises` ask of the runtime. `P` is a point, `R` a radius in metres. -/
structure Ev (V P R : Type) where
  /-- `matches!(v, Value::Null)` -/
  isNull : V → Bool
  /-- `Value::Point(p)` -/
  pt : V → Option P
  /-- `Value::List(_)` -/
  isList : V → Bool
  /-- `is_true(all_equals([Ok(v), Ok(w)]))` -/
  eqTrue : V → V → Bool
  /-- `ordered(a, b)`: `Some(ord)` only when `compare_value` reports `DisjointOrNull::None` -/
  ord : V → V → Option Ordering
  /-- `is_true(list_contains(list, v))` -/
  inTrue : V → V → Bool
  /-- `Value::Int(r) => r as f64`, `Value::Float(r) => r`; any other value: `None` -/
  radius : V → Option R
  /-- `v.distance(point) <= radius` -/
  within : P → P → R → Bool

variable {V P R : Type}

-- `raises` (`mod.rs`): an operand `distance()` or `value IN property` would reject with a type error.
mutual
-- RUST graph/src/index/mod.rs `IndexQuery::raises` [PROVEN] Holds.Q.raises; raises_and/_or (any member), raises_point, raises_arrayContains, arrayContains_scalar_kept
def Q.raises (ev : Ev V P R) (get : String → Option V) : Q V → Bool
  | .and cs | .or cs => raisesAny ev get cs
  | .point k p _ =>
    let invalid := fun v : V => !(ev.isNull v || (ev.pt v).isSome)
    invalid p || (get k).any invalid
  | .arrayContains k _ =>
    !(match get k with | some l => ev.isList l || ev.isNull l | none => true)
  | .equal .. | .range .. | .inList .. => false
def raisesAny (ev : Ev V P R) (get : String → Option V) : List (Q V) → Bool
  | [] => false
  | c :: cs => c.raises ev get || raisesAny ev get cs
end

-- `holds_values` (`mod.rs`).
mutual
-- RUST graph/src/index/mod.rs `IndexQuery::holds_values` [PROVEN] Holds.Q.holdsValues; holdsValues_and (all)/_or (any), _missing, _equal, _inList, _range_open/_range_unordered_min/_range_min_eq, _arrayContains, _point, _point_null (eval primitives are universally quantified)
def Q.holdsValues (ev : Ev V P R) (get : String → Option V) : Q V → Bool
  | .equal k value => (get k).any (fun v => ev.eqTrue v value)
  | .range k min max incMin incMax =>
    (get k).any fun v =>
      let above := min.all fun m => (ev.ord v m).any fun o => o == .gt || (incMin && o == .eq)
      let below := max.all fun m => (ev.ord v m).any fun o => o == .lt || (incMax && o == .eq)
      above && below
  | .and cs => holdsAll ev get cs
  | .or cs => holdsSome ev get cs
  | .point k point radius =>
    match get k, ev.pt point with
    | some v, some p => match ev.pt v with
      | some vp => (ev.radius radius).any (fun r => ev.within vp p r)
      | none => if ev.isNull v then false else true
    | _, _ =>
      -- `(Some(Null) | None, _) | (_, Null) => return false`, else `_ => return true`
      match get k with
      | none => false
      | some v => if ev.isNull v || ev.isNull point then false else true
  | .inList k list => (get k).any (fun v => ev.inTrue list v)
  | .arrayContains k value =>
    match get k with
    | some l => if ev.isList l then ev.inTrue l value else if ev.isNull l then false else true
    | none => false
def holdsAll (ev : Ev V P R) (get : String → Option V) : List (Q V) → Bool
  | [] => true
  | c :: cs => c.holdsValues ev get && holdsAll ev get cs
def holdsSome (ev : Ev V P R) (get : String → Option V) : List (Q V) → Bool
  | [] => false
  | c :: cs => c.holdsValues ev get || holdsSome ev get cs
end

-- RUST graph/src/index/mod.rs `IndexQuery::holds` [PROVEN] Holds.Q.holds; holds_raises, holds_of_not_raises, holds_and_raises
/-- `holds` (`mod.rs`): an entity some conjunct or disjunct would raise a type error on is kept
whatever the others say; otherwise the Cypher predicate. -/
def Q.holds (ev : Ev V P R) (get : String → Option V) (q : Q V) : Bool :=
  q.raises ev get || q.holdsValues ev get

theorem raisesAny_eq (ev : Ev V P R) (get : String → Option V) :
    ∀ cs : List (Q V), raisesAny ev get cs = cs.any (fun c => c.raises ev get)
  | [] => rfl
  | c :: cs => by simp [raisesAny, raisesAny_eq ev get cs]

theorem holdsAll_eq (ev : Ev V P R) (get : String → Option V) :
    ∀ cs : List (Q V), holdsAll ev get cs = cs.all (fun c => c.holdsValues ev get)
  | [] => rfl
  | c :: cs => by simp [holdsAll, holdsAll_eq ev get cs]

theorem holdsSome_eq (ev : Ev V P R) (get : String → Option V) :
    ∀ cs : List (Q V), holdsSome ev get cs = cs.any (fun c => c.holdsValues ev get)
  | [] => rfl
  | c :: cs => by simp [holdsSome, holdsSome_eq ev get cs]

/-- **`raises` over `And`/`Or`: some member raises.** -/
theorem raises_and (ev : Ev V P R) (get : String → Option V) (cs : List (Q V)) :
    (Q.and cs).raises ev get = cs.any (fun c => c.raises ev get) := by
  simp [Q.raises, raisesAny_eq]

theorem raises_or (ev : Ev V P R) (get : String → Option V) (cs : List (Q V)) :
    (Q.or cs).raises ev get = cs.any (fun c => c.raises ev get) := by
  simp [Q.raises, raisesAny_eq]

/-- **`holds_values`: `And` is all, `Or` is any** (an empty `And` holds, an empty `Or` does not). -/
theorem holdsValues_and (ev : Ev V P R) (get : String → Option V) (cs : List (Q V)) :
    (Q.and cs).holdsValues ev get = cs.all (fun c => c.holdsValues ev get) := by
  simp [Q.holdsValues, holdsAll_eq]

theorem holdsValues_or (ev : Ev V P R) (get : String → Option V) (cs : List (Q V)) :
    (Q.or cs).holdsValues ev get = cs.any (fun c => c.holdsValues ev get) := by
  simp [Q.holdsValues, holdsSome_eq]

theorem holdsValues_and_nil (ev : Ev V P R) (get : String → Option V) :
    (Q.and ([] : List (Q V))).holdsValues ev get = true := rfl
theorem holdsValues_or_nil (ev : Ev V P R) (get : String → Option V) :
    (Q.or ([] : List (Q V))).holdsValues ev get = false := rfl

/-- **`holds` is `raises`-first**: a query that raises is kept, whatever `holds_values` says; one that does
not raise holds exactly when `holds_values` does. -/
theorem holds_raises (ev : Ev V P R) (get : String → Option V) (q : Q V) (h : q.raises ev get = true) :
    q.holds ev get = true := by simp [Q.holds, h]

theorem holds_of_not_raises (ev : Ev V P R) (get : String → Option V) (q : Q V) (h : q.raises ev get = false) :
    q.holds ev get = q.holdsValues ev get := by simp [Q.holds, h]

/-- **A conjunction or disjunction is kept when any member raises** (so the retained filter raises the type
error the unindexed query does), even where the other members would reject the entity. -/
theorem holds_and_raises (ev : Ev V P R) (get : String → Option V) (cs : List (Q V)) (c : Q V) (hc : c ∈ cs)
    (h : c.raises ev get = true) : (Q.and cs).holds ev get = true ∧ (Q.or cs).holds ev get = true := by
  have : cs.any (fun c => c.raises ev get) = true := List.any_eq_true.2 ⟨c, hc, h⟩
  simp [Q.holds, raises_and, raises_or, this]

/-! ### Operands: a missing attribute, a null, a type error -/

/-- **A missing attribute holds for nothing** (`=`, a range, `IN`, `value IN property`, `distance()`), and
raises nothing but for a point query whose centre is itself invalid. -/
theorem holdsValues_missing (ev : Ev V P R) (get : String → Option V) (k : String) (hk : get k = none)
    (a b : V) (mn mx : Option V) (i j : Bool) :
    (Q.equal k a).holdsValues ev get = false ∧ (Q.range k mn mx i j).holdsValues ev get = false ∧
    (Q.inList k a).holdsValues ev get = false ∧ (Q.arrayContains k a).holdsValues ev get = false ∧
    (Q.point k a b).holdsValues ev get = false := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [Q.holdsValues, hk]

/-- Equality and `IN` read the attribute through the runtime's `=` / `list_contains` and nothing else. -/
theorem holdsValues_equal (ev : Ev V P R) (get : String → Option V) (k : String) (value v : V)
    (hk : get k = some v) : (Q.equal k value).holdsValues ev get = ev.eqTrue v value := by
  simp [Q.holdsValues, hk]

theorem holdsValues_inList (ev : Ev V P R) (get : String → Option V) (k : String) (list v : V)
    (hk : get k = some v) : (Q.inList k list).holdsValues ev get = ev.inTrue list v := by
  simp [Q.holdsValues, hk]

/-- A range with neither bound holds for every present attribute. -/
theorem holdsValues_range_open (ev : Ev V P R) (get : String → Option V) (k : String) (i j : Bool) (v : V)
    (hk : get k = some v) : (Q.range k none none i j).holdsValues ev get = true := by
  simp [Q.holdsValues, hk]

/-- A bound the value is disjoint from (or null against) makes a range fail: `compare_value` reports it as
not ordered, so the comparison is `null` and does not hold. -/
theorem holdsValues_range_unordered_min (ev : Ev V P R) (get : String → Option V) (k : String) (m v : V)
    (mx : Option V) (i j : Bool) (hk : get k = some v) (ho : ev.ord v m = none) :
    (Q.range k (some m) mx i j).holdsValues ev get = false := by
  simp [Q.holdsValues, hk, ho]

/-- The bounds are strict unless included: an equal value passes `>=` / `<=` only. -/
theorem holdsValues_range_min_eq (ev : Ev V P R) (get : String → Option V) (k : String) (m v : V)
    (i : Bool) (j : Bool) (hk : get k = some v) (ho : ev.ord v m = some .eq) :
    (Q.range k (some m) none i j).holdsValues ev get = i := by
  simp [Q.holdsValues, hk, ho]

/-- **`value IN property`**: a list is searched; a null or missing property holds for nothing; any other
property is kept (and `raises` is true for it, so `holds` keeps it for the retained filter's type error). -/
theorem holdsValues_arrayContains (ev : Ev V P R) (get : String → Option V) (k : String) (value l : V)
    (hk : get k = some l) :
    (Q.arrayContains k value).holdsValues ev get =
      (if ev.isList l then ev.inTrue l value else if ev.isNull l then false else true) := by
  simp [Q.holdsValues, hk]

theorem raises_arrayContains (ev : Ev V P R) (get : String → Option V) (k : String) (value l : V)
    (hk : get k = some l) :
    (Q.arrayContains k value).raises ev get = !(ev.isList l || ev.isNull l) := by
  simp [Q.raises, hk]

/-- A scalar property under `value IN property` raises and is kept. -/
theorem arrayContains_scalar_kept (ev : Ev V P R) (get : String → Option V) (k : String) (value l : V)
    (hk : get k = some l) (hl : ev.isList l = false) (hn : ev.isNull l = false) :
    (Q.arrayContains k value).raises ev get = true ∧ (Q.arrayContains k value).holds ev get = true := by
  have : (Q.arrayContains k value).raises ev get = true := by simp [raises_arrayContains ev get k value l hk, hl, hn]
  exact ⟨this, holds_raises ev get _ this⟩

/-- **`distance()` operands**: each is judged on its own, so a null one cannot hide the other's type error. -/
theorem raises_point (ev : Ev V P R) (get : String → Option V) (k : String) (p r : V) :
    (Q.point k p r).raises ev get = true ↔
      (ev.isNull p = false ∧ (ev.pt p).isNone = true) ∨
      ∃ v, get k = some v ∧ ev.isNull v = false ∧ (ev.pt v).isNone = true := by
  simp only [Q.raises, Bool.or_eq_true, Bool.not_eq_true']
  constructor
  · rintro (h | h)
    · left; revert h; cases ev.isNull p <;> cases hp : ev.pt p <;> simp
    · right
      cases hg : get k with
      | none => simp [hg] at h
      | some v => simp [hg] at h; exact ⟨v, rfl, by revert h; cases ev.isNull v <;> cases ev.pt v <;> simp,
          by revert h; cases ev.isNull v <;> cases hp : ev.pt v <;> simp⟩
  · rintro (⟨h1, h2⟩ | ⟨v, hv, h1, h2⟩)
    · left; simp [h1]; revert h2; cases ev.pt p <;> simp
    · right; simp [hv, h1]; revert h2; cases ev.pt v <;> simp

/-- A point query holds within its radius, inclusive, when both operands are points; a radius that is not a
number holds for nothing. -/
theorem holdsValues_point (ev : Ev V P R) (get : String → Option V) (k : String) (p r v : V) (pp vp : P)
    (hk : get k = some v) (hv : ev.pt v = some vp) (hp : ev.pt p = some pp) :
    (Q.point k p r).holdsValues ev get = (ev.radius r).any (fun x => ev.within vp pp x) := by
  simp [Q.holdsValues, hk, hv, hp]

/-- A null centre or a null/missing property holds for nothing. -/
theorem holdsValues_point_null (ev : Ev V P R) (get : String → Option V) (k : String) (p r : V)
    (h : ev.isNull p = true ∨ get k = none ∨ ∃ v, get k = some v ∧ ev.isNull v = true)
    (hnp : ev.pt p = none) :
    (Q.point k p r).holdsValues ev get = false := by
  rcases h with h | h | ⟨v, hv, hn⟩
  · cases hg : get k <;> simp [Q.holdsValues, hg, hnp, h]
  · simp [Q.holdsValues, h]
  · cases hpv : ev.pt v <;> simp [Q.holdsValues, hv, hnp, hn]

end IndexLayer.Holds
