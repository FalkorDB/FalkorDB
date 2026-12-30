import AlgoUdf.Marshal
/-! # UDF marshalling: round trip per kind, and exactly where it breaks

`rt v` := `toJs v >>= fromJs L H0 = .ok v` (`js_to_value(value_to_js(v)) == v`).
-/
namespace AlgoUdf.Marshal

-- `L` = `max_array_len()`: the longest array `js_to_value` accepts (`Marshal.maxArrayLen`).
variable (L : Nat)

def rt (v : RV) : Prop := (toJs v >>= fromJs L H0) = .ok v

/-! ## One-level unfoldings (scalars never reach the depth check) -/

theorem toJs_int (i : Int) : toJs (.int i) = .ok (if i.natAbs < two53.toNat then .num (ofInt i) else .big i) := rfl
theorem toJs_float (f : F64) : toJs (.float f) = .ok (.num f) := rfl
theorem toJs_eq (v : RV) : toJs v = Rget (toF (some MAX) (MAX + 1) 0 v) := rfl
theorem fromJs_eq (H : Heap) (v : JsV) : fromJs L H v = Rget (fromF L H (some MAX) (MAX + 1) 0 v) := rfl

/-- `*ts * 1000` is unchecked: the release profile wraps (`wrapI64`), a debug build would panic. -/
theorem toJs_datetime (ts : Int) : toJs (.datetime ts) =
    .ok (.obj [("__falkor_temporal_type".toList, .str "datetime")] (.date (mkDate (wrapI64 (ts * 1000))))) := by
  rw [toJs_eq]
  simp [toF, needsV, toLevel, Rget, R.ok]

/-- An object with no `__falkor_type` marker and a Date / RegExp class is converted by `fromObjWith`. -/
theorem classify_kind (ps : List (List Char × JsV)) (k : JsKind) (ht : tag ps = none) (hk : k ≠ .plain) :
    classify (.obj ps k) = .done (fromObjWith ps k (.ok [])) := by
  cases k with
  | plain => exact absurd rfl hk
  | _ => simp [classify, classifyObj, ht]

theorem fromJs_kind (H : Heap) (ps : List (List Char × JsV)) (k : JsKind) (ht : tag ps = none) (hk : k ≠ .plain) :
    fromJs L H (.obj ps k) = fromObjWith ps k (.ok []) := by
  rw [fromJs_eq]; simp only [fromF, fromLevel, deref, classify_kind ps k ht hk, runShape, Rget]

theorem toJs_vecf32 (xs : List F64) : toJs (.vecf32 xs) = .ok (.arr (xs.map .num) [("__falkor_type".toList, .str "vecf32")]) := rfl

theorem fromJs_num (H : Heap) (f : F64) :
    fromJs L H (.num f) = .ok (if f.integral && f.small && !f.negZero then .int f.toInt else .float f) := rfl
theorem fromJs_big (H : Heap) (i : Int) :
    fromJs L H (.big i) = if i64min ≤ i ∧ i ≤ i64max then .ok (.int i) else .error "BigInt out of i64 range" := by
  rw [fromJs_eq]; by_cases h : i64min ≤ i ∧ i ≤ i64max <;> simp [fromF, fromLevel, deref, classify, runShape, h, Rget]

theorem null_rt : rt L .null := rfl
theorem bool_rt (b : Bool) : rt L (.bool b) := rfl
theorem str_rt (s : String) : rt L (.str s) := rfl

/-- i64 round trips: |i| < 2^53 as a Number, otherwise as a BigInt. -/
theorem int_roundtrip (i : Int) (h : i64min ≤ i ∧ i ≤ i64max) : rt L (.int i) := by
  unfold rt
  rw [toJs_int]
  by_cases hs : i.natAbs < two53.toNat
  · simp only [hs, ite_true, bind, Except.bind, fromJs_num]
    unfold ofInt
    by_cases h0 : i = 0
    · subst h0; rfl
    · simp only [h0, ite_false, F64.integral, F64.small, F64.toInt, F64.negZero, hs, decide_true,
        Bool.and_self, Bool.not_false, ite_true]
  · simp only [hs, ite_false, bind, Except.bind, fromJs_big, h, and_self, ite_true]

/-- Float round trips iff it is not an integral value below 2^53 in magnitude other
than -0.0 (#3074). -/
theorem float_rt_iff (f : F64) :
    rt L (.float f) ↔ ¬ (f.integral = true ∧ f.small = true ∧ f.negZero = false) := by
  unfold rt
  simp only [toJs_float, bind, Except.bind, fromJs_num]
  by_cases h : f.integral = true ∧ f.small = true ∧ f.negZero = false
  · obtain ⟨h1, h2, h3⟩ := h
    simp only [h1, h2, h3, Bool.and_self, Bool.not_false, ite_true]
    refine ⟨fun e => ?_, fun hn => (hn ⟨trivial, trivial, trivial⟩).elim⟩
    cases e
  · have : (f.integral && f.small && !f.negZero) = false := by
      cases hi : f.integral <;> cases hs : f.small <;> cases hn : f.negZero <;> simp_all
    simp [this, h]

/-- **#3074: -0.0 round trips as a Float** (as in C). -/
theorem neg_zero_rt : rt L (.float (.zero true)) := rfl

/-- Same mechanism, shared with C (live: both return `2` for `id(2.0)`): 2.0 → Int 2. -/
theorem integral_float_becomes_int : (toJs (.float (.integ 2)) >>= fromJs L H0) = .ok (.int 2) := rfl

theorem node_rt (id : Nat) : rt L (.node id) := by
  unfold rt; cases id <;> rfl
theorem rel_rt (id : Nat) : rt L (.rel id) := by
  unfold rt; cases id <;> rfl
/-- The coordinates of a point are f32 (`Point::new(lat as f32, lon as f32)`, point stores
`latitude`/`longitude` as f32): a JS object marked `"point"` comes back with each coordinate
narrowed to the nearest f32. -/
theorem fromJs_point (a b : F64) :
    fromJs L H0 (.obj [("__falkor_type".toList, .str "point"), ("latitude".toList, .num a),
      ("longitude".toList, .num b)] .plain) = .ok (.point a.narrow32 b.narrow32) := rfl

/-- A point whose coordinates are f32 values (`narrow32 a = a`, which is what every stored point
holds) round trips. -/
theorem point_rt (a b : F64) (ha : a.narrow32 = a) (hb : b.narrow32 = b) : rt L (.point a b) := by
  have h : (toJs (.point a b) >>= fromJs L H0) = .ok (.point a.narrow32 b.narrow32) := rfl
  rw [ha, hb] at h
  exact h

/-- Latitude `0.1` (the f64 `0.1000000000000000055511151231257827`, bits `0x3FB999999999999A`) is
stored as the f32 `0.100000001490116119384765625` (bits `0x3FB99999A0000000` widened), which a UDF
returning the point gives back, as `latitude: 0.100000001490116`. -/
theorem point_lat_0_1 :
    fromJs L H0 (.obj [("__falkor_type".toList, .str "point"),
      ("latitude".toList, .num (.frac 4591870180066957722)), ("longitude".toList, .num (.zero false))] .plain)
      = .ok (.point (.frac 4591870180174331904) (.zero false)) := by
  rw [fromJs_point]
  have h : (F64.frac 4591870180066957722).narrow32 = .frac 4591870180174331904 := by decide
  rw [h]; rfl

/-- f32 rounding: ties to even (`16777217` → `16777216`, `16777219` → `16777220`), overflow to
infinity (`1e39`), underflow to zero (`1e-46`) and to a subnormal (`1.5e-45` →
`1.401298464324817e-45`), values that are already f32 unchanged. -/
theorem narrow32_cases :
    (F64.integ 16777217).narrow32 = .integ 16777216 ∧
    (F64.integ 16777219).narrow32 = .integ 16777220 ∧
    (F64.frac 5190260616003865117).narrow32 = .inf false ∧
    (F64.frac 3918770277926589793).narrow32 = .zero false ∧
    (F64.frac 3936463288827219979).narrow32 = .frac 3936146074321813504 ∧
    (F64.frac 4612811918334230528).narrow32 = .frac 4612811918334230528 := by decide

/-- Datetime round trips inside the JS Date range (|ts| ≤ 8.64e12 s). -/
theorem datetime_rt (ts : Int) (h : (ts * 1000).natAbs ≤ jsDateMax.toNat) : rt L (.datetime ts) := by
  unfold rt
  have h1 : wrapI64 (ts * 1000) = ts * 1000 := by
    simp only [wrapI64, jsDateMax] at *
    omega
  rw [toJs_datetime]
  simp only [h1, bind, Except.bind, mkDate, h, ite_true]
  unfold ofInt
  by_cases h0 : ts * 1000 = 0
  · have : ts = 0 := by omega
    subst this; rfl
  · simp only [h0, ite_false]
    rw [fromJs_kind L H0 _ _ rfl (by intro h; cases h)]
    simp only [fromObjWith, get, List.find?]
    simp [F64.finite, F64.toInt]

/-- Time and Duration are rejected on the way in (C rejects them too). -/
theorem time_rejected : (toJs .time).toOption = none := rfl

/-! ## VecF32 -/

/-- The vecf32 element loop accepts every number (#3074: inf / NaN included). -/
theorem vecf32_fromVec (xs : List F64) : fromVec (xs.map .num) = .ok (.vecf32 xs) := by
  induction xs with
  | nil => rfl
  | cons x t ih =>
    simp only [List.map, fromVec]
    rw [ih]
    rfl

/-- **#3074: every vecf32 round trips**, non-finite elements included (as in C). The model's
`xs` are the f32 elements already widened (`Value::VecF32` holds `f32`; `value_to_js` writes
`v as f64`, and `js_to_value` narrows back with `item as f32`): f32 -> f64 -> f32 is the identity, so
no f64 outside the f32 image is ever a state of the model and no cast-stability hypothesis is needed.
(A JS array that a script itself marks `vecf32` with arbitrary doubles is narrowed by Rust, but that
is a conversion, not a round trip of a Cypher value.) Since #4471 the vector must be at most
`max_array_len()` long: the JS array `value_to_js` builds holds one `JSValue` per element, so a
vector the JS heap held is within it (a longer one: `fromJs_long_array`). -/
theorem vecf32_rt (xs : List F64) (hL : xs.length ≤ L) : rt L (.vecf32 xs) := by
  unfold rt
  rw [toJs_vecf32]
  show fromJs L H0 (.arr (xs.map .num) [("__falkor_type".toList, .str "vecf32")]) = _
  have ht : tag [("__falkor_type".toList, JsV.str "vecf32")] = some "vecf32" := rfl
  rw [fromJs_eq]
  have hl : ¬ L < (xs.map JsV.num).length := by simp; omega
  simp only [fromF, fromLevel, deref, classify, ht, ite_true, runShape, chk, MAX, hl]
  rw [vecf32_fromVec xs]; rfl

/-- Kept for the earlier name: finite vectors round trip (now a special case). -/
theorem vecf32_finite_rt (xs : List F64) (_h : ∀ x ∈ xs, x.finite = true) :
    fromVec (xs.map .num) = .ok (.vecf32 xs) := vecf32_fromVec xs

/-- `vecf32([1e39])` holds +inf and now comes back unchanged. -/
theorem vecf32_inf_rt (hL : 1 ≤ L) : rt L (.vecf32 [.inf false]) := vecf32_rt L _ hL

/-! ## Maps -/

theorem escPre_prefix (k : List Char) : escPre.isPrefixOf (escPre ++ k) = true := by
  simp [List.isPrefixOf_iff_prefix]

theorem pre_of_escPre : pre.isPrefixOf escPre = true := by decide

theorem unesc_esc (k : List Char) : unesc (esc k) = k := by
  unfold esc
  split
  · simp only [unesc, escPre_prefix, ite_true]
    show List.drop escPre.length (escPre ++ k) = k
    simp
  · rename_i h
    unfold unesc
    split
    · rename_i h2
      exfalso; apply h
      rw [List.isPrefixOf_iff_prefix] at *
      exact List.IsPrefix.trans (List.isPrefixOf_iff_prefix.mp pre_of_escPre) h2
    · rfl

theorem keep_esc (k : List Char) : keep (esc k) = true := by
  unfold keep esc; split
  · simp [escPre_prefix]
  · rename_i h; simp [h]

/-- An escaped user key is never one of the marker keys. -/
theorem esc_ne_marker (k : List Char) : esc k ≠ "__falkor_type".toList := by
  unfold esc; split
  · rename_i hp
    intro h; have h1 := congrArg List.length h
    have h2 := (List.isPrefixOf_iff_prefix.mp hp).length_le
    have h3 : escPre.length = 13 := by decide
    have h4 : "__falkor_type".toList.length = 13 := by decide
    have h5 : pre.length = 9 := by decide
    simp only [List.length_append] at h1; omega
  · rename_i hp; intro h; subst h; exact hp (by decide)

/-- The Cypher-map direction can never produce a node/edge/point marker
(`agrees_udf_reserved_keys_escaped`): no own key of the object `value_to_js` builds for a map is
`__falkor_type`. -/
theorem map_never_marked (kv : List (List Char × RV)) (js : List JsV) :
    get (assembleObj kv js) "__falkor_type".toList = none := by
  induction kv generalizing js with
  | nil => cases js <;> rfl
  | cons p kvs ih =>
    obtain ⟨k, v⟩ := p
    cases js with
    | nil => rfl
    | cons j js =>
      simp only [assembleObj]
      split
      · exact ih js
      · simp only [get, List.find?]
        have : (esc k == "__falkor_type".toList) = false := by
          simpa using fun h => esc_ne_marker k h
        simp only [this]
        exact ih js

/-- **#3074: a plain object is a map whatever its keys** — a `constructor` (or any
other) own property can no longer make it a Date or a RegExp. -/
theorem plain_obj_is_map (ps : List (List Char × JsV)) (_h1 : tag ps ≠ some "node") (_h2 : tag ps ≠ some "edge")
    (_h3 : tag ps ≠ some "path") (h4 : tag ps ≠ some "point") :
    classify (.obj ps .plain) = .map ps := by
  simp [classify, classifyObj, h4]

/-- `{constructor: {name: 'Date'}}` round trips as a map (C returns the map too). -/
theorem constructor_key_roundtrips :
    rt L (.map [("constructor".toList, .map [("name".toList, .str "Date")])]) := rfl

/-- **#4162: a repeated key keeps its first place and its last value**, as `OrderMap::from_iter`
does: `{b: 1, a: null, __falkor_esc_a: 2}` (the escaped key unescapes to `a`) gives
`{b: 1, a: 2}`, the result Rust returns. -/
theorem fromJs_dup_key_last_wins :
    fromJs L (fun _ => .null)
      (.obj [("b".toList, .num (.integ 1)), ("a".toList, .null),
        ("__falkor_esc_a".toList, .num (.integ 2))] .plain) =
      .ok (.map [("b".toList, .int 1), ("a".toList, .int 2)]) := rfl

/-- ... and so does `{constructor: {name: 'RegExp'}}`. -/
theorem constructor_regexp_roundtrips :
    rt L (.map [("constructor".toList, .map [("name".toList, .str "RegExp")])]) := rfl

/-- Shared with C (live: both return `{}`): a `__proto__` key is lost. -/
theorem proto_key_dropped :
    (toJs (.map [("__proto__".toList, .int 1)]) >>= fromJs L H0).toOption = some (.map []) := rfl

/-! ## JS → Rust: what is accepted that should not be -/

theorem path_rt (ns rs : List Nat) : rt L (.path ns rs) := rfl

/-! ## Entities: read from the `JsEntity` class, never from the markers -/

/-- **A current entity converts to the entity it was made for, whatever its visible properties
are**: overwriting `__falkor_node_id` (or any marker) on a real node object has no effect. -/
theorem fromJs_entity (H : Heap) (ps : List (List Char × JsV)) (v : RV) : fromJs L H (.ent ps v true) = .ok v := rfl

/-- **Fixed by #2976** (was the BUG theorem `forged_node_marker`, confirmed by
`bug_udf_forged_edge_marker_panics` and `..._forged_node_creates_dangling_edge`: any JS object
carrying the marker became an entity reference, with no liveness check, and converted to
`.node id`). A plain object that copies a node's markers is now a map (as in C); its
`__falkor_*` keys are dropped. -/
theorem forged_node_marker_is_map (id : Nat) :
    fromJs L H0 (.obj [("__falkor_type".toList, .str "node"), ("__falkor_node_id".toList, .num (ofInt id))] .plain)
      = .ok (.map []) := by cases id <;> rfl

/-- **Fixed by #2976** (was the BUG theorem `forged_edge_marker`: it converted to `.rel 1000`). -/
theorem forged_edge_marker_is_map :
    fromJs L H0 (.obj [("__falkor_type".toList, .str "edge"), ("__falkor_edge_id".toList, .num (.integ 1000))] .plain)
      = .ok (.map []) := rfl

/-- A plain object marked `"path"` is a map too (it was a path built from its `nodes` /
`relationships` arrays). -/
theorem forged_path_marker_is_map :
    fromJs L H0 (.obj [("__falkor_type".toList, .str "path"), ("nodes".toList, .arr [] []),
      ("relationships".toList, .arr [] [])] .plain)
      = .ok (.map [("nodes".toList, .list []), ("relationships".toList, .list [])]) := rfl

/-- An entity kept from an earlier UDF call (stale epoch) is not honoured: it is a plain object,
so a node object with only its markers converts to an empty map. -/
theorem stale_node_is_map (id : Nat) :
    fromJs L H0 (.ent [("__falkor_type".toList, .str "node"), ("__falkor_node_id".toList, .num (ofInt id))] (.node id) false)
      = .ok (.map []) := by cases id <;> rfl

/-- A JS object key starting `__falkor_` (not `__falkor_esc_`) is silently dropped. -/
theorem internal_keys_dropped :
    fromJs L H0 (.obj [("__falkor_x".toList, .num (.integ 1))] .plain) = .ok (.map []) := rfl

theorem symbol_rejected : fromJs L H0 .sym = .error "Symbol values are not supported" := rfl
theorem bigint_out_of_range : (fromJs L H0 (.big (2 ^ 63))).toOption = none := rfl

/-- `obj.keys()` lists the array-index keys first, ascending by value, then the others in
insertion order (shared with C: `{b:1, `1`:2}` → `{1:2, b:1}`). -/
theorem index_keys_first :
    jsKeys [("b".toList, .null), ("1".toList, .null)] = ["1".toList, "b".toList] := by decide

theorem index_keys_ascending :
    jsKeys [("b".toList, .null), ("2".toList, .null), ("a".toList, .null), ("1".toList, .null)] =
      ["1".toList, "2".toList, "b".toList, "a".toList] := by decide

/-- Numeric, not lexicographic: `10` follows `9`. -/
theorem index_keys_numeric :
    jsKeys [("10".toList, .null), ("9".toList, .null), ("x".toList, .null)] =
      ["9".toList, "10".toList, "x".toList] := by decide

/-- What is an index key: a canonical decimal below 2^32 - 1. `01`, `-1`, `1.5`, the empty key and
`4294967295` (= 2^32 - 1) and anything longer are ordinary string keys. -/
theorem index_key_boundaries :
    isIndexKey "0".toList = true ∧ isIndexKey "4294967294".toList = true ∧
    isIndexKey "4294967295".toList = false ∧ isIndexKey "01".toList = false ∧
    isIndexKey "-1".toList = false ∧ isIndexKey "1.5".toList = false ∧
    isIndexKey "".toList = false ∧ isIndexKey "00000000001".toList = false := by decide

/-- The order the keys are read in is the map's order: `{b, 2, a, 1}` becomes `{1, 2, b, a}`. -/
theorem fromJs_map_key_order :
    fromJs L H0 (.obj [("b".toList, .null), ("2".toList, .null), ("a".toList, .null), ("1".toList, .null)] .plain)
      = .ok (.map [("1".toList, .null), ("2".toList, .null), ("b".toList, .null), ("a".toList, .null)]) := rfl

end AlgoUdf.Marshal
