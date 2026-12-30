import AlgoUdf.Nesting
/-! # UDF value marshalling (`graph/src/udf/type_convert.rs`) — model, @ origin/main cab3cf192

`with_stack` (:81, `stacker::maybe_grow`) only switches the machine stack; `f` counts conversion
levels, which is what the depth cap bounds (`MarshalCap.lean`).
-/
namespace AlgoUdf.Marshal

/-- f64 abstraction: `integ k` is a nonzero integral finite value, `frac` a
non-integral finite one (`frac b`: its f64 bit pattern `b`, so that `narrow32` is exact), zeros and infinities carry their sign. -/
inductive F64 | nan | inf (neg : Bool) | zero (neg : Bool) | integ (k : Int) | frac (tag : Nat)
  deriving DecidableEq, Repr

def two53 : Int := 9007199254740992

/-- `f == f.floor()` -/
def F64.integral : F64 → Bool
  | .nan | .frac _ => false
  | _ => true
/-- `f.abs() < 2^53` -/
def F64.small : F64 → Bool
  | .zero _ => true
  | .integ k => decide (k.natAbs < two53.toNat)
  | _ => false
/-- `f == 0.0 && f.is_sign_negative()` -/
def F64.negZero : F64 → Bool
  | .zero true => true
  | _ => false
def F64.finite : F64 → Bool
  | .nan | .inf _ => false
  | _ => true
/-- `f as i64` on an integral small value. -/
def F64.toInt : F64 → Int
  | .integ k => k
  | _ => 0
/-- `i as f64` for `|i| < 2^53` (exact). -/
def ofInt (i : Int) : F64 := if i = 0 then .zero false else .integ i

/-- The exact value `±m·2^e` of a finite nonzero `F64`: `integ k` is `k`, `frac b` carries the f64
bit pattern `b` of a non-integral value. -/
def F64.parts : F64 → Option (Bool × Nat × Int)
  | .integ k => some (decide (k < 0), k.natAbs, 0)
  | .frac b =>
    let ex : Nat := b / 2 ^ 52 % 2048
    let m : Nat := b % 2 ^ 52
    some (b / 2 ^ 63 % 2 == 1, if ex == 0 then m else m + 2 ^ 52, (if ex == 0 then (1 : Int) else (ex : Int)) - 1075)
  | _ => none

/-- Round `m·2^e` (`m > 0`) to the nearest binary32, ties to even: the result is `m'·2^qe`, with `qe`
the quantum of the binade (at least 2^-149, the subnormal quantum) and `m' ≤ 2^24`. -/
def f32Round (m : Nat) (e : Int) : Nat × Int :=
  let qe : Int := max ((Nat.log2 m : Int) + e - 23) (-149)
  if e ≥ qe then (m * 2 ^ (e - qe).toNat, qe)
  else
    let sh := (qe - e).toNat
    let q := m / 2 ^ sh
    let r := m % 2 ^ sh
    let h := 2 ^ (sh - 1)
    (if r > h || (r == h && q % 2 == 1) then q + 1 else q, qe)

/-- The `F64` of the value `±m·2^qe` (`m ≤ 2^24`), with the overflow to infinity of a binary32. -/
def F64.ofDyadic (s : Bool) (m : Nat) (qe : Int) : F64 :=
  if m = 0 then .zero s
  else if (Nat.log2 m : Int) + qe ≥ 128 then .inf s
  else
    let sg : Int := if s then -1 else 1
    if qe ≥ 0 then .integ (sg * ((m * 2 ^ qe.toNat : Nat) : Int))
    else
      let d := 2 ^ (-qe).toNat
      if m % d = 0 then .integ (sg * ((m / d : Nat) : Int))
      else
        let n := Nat.log2 m + 1
        let ex := ((n : Int) - 1 + qe + 1023).toNat
        .frac ((if s then 2 ^ 63 else 0) + ex * 2 ^ 52 + (m * 2 ^ (53 - n) - 2 ^ 52))

/-- `x as f32` followed by the widening `as f64` (what `Point::new(lat as f32, lon as f32)` stores
and `coords.latitude as f64` reads back): round to the nearest binary32 (ties to even; overflow to
infinity, underflow to zero or a subnormal), NaN and the infinities and zeros unchanged. -/
def F64.narrow32 : F64 → F64
  | .nan => .nan
  | .inf s => .inf s
  | .zero s => .zero s
  | f => match f.parts with
    | none => f
    | some (s, m, e) => let r := f32Round m e; F64.ofDyadic s r.1 r.2

/-- `date ms` / `regexp src`: `ms` is what `getTime()` returns and `src` what `toString()` returns
(Rust calls the object's own methods; see the header: an overridden method is not modelled). -/
inductive JsKind | plain | date (ms : F64) | regexp (src : String)
  deriving DecidableEq, Repr

inductive RV where
  | null | bool (b : Bool) | int (i : Int) | float (f : F64) | str (s : String)
  | list (xs : List RV) | map (kv : List (List Char × RV))
  | node (id : Nat) | rel (id : Nat) | path (nodes rels : List Nat)
  | point (lat lon : F64) | datetime (ts : Int) | date (ts : Int)
  | vecf32 (xs : List F64)  -- the f32 elements widened by `v as f64`; `item as f32` narrows them back exactly
  | time | duration
  deriving Repr, Inhabited

inductive JsV where
  | null | undef
  | bool (b : Bool)
  | num (f : F64)
  | big (i : Int)
  | str (s : String)
  | sym
  | arr (items : List JsV) (props : List (List Char × JsV))
  | obj (props : List (List Char × JsV)) (kind : JsKind)
  /-- an instance of the Rust class `JsEntity` (js_classes.rs): what
  `create_js_node` / `create_js_edge` / `create_js_path` return. `props` are its visible own
  properties, `v` the entity in its class data, `current` whether its epoch is the current
  call's (`entity_value`  returns `Some v` exactly then) -/
  | ent (props : List (List Char × JsV)) (v : RV) (current : Bool)
  /-- a reference to an array / object in the QuickJS heap -/
  | ref (a : Nat)
  deriving Repr, Inhabited

/-- The QuickJS heap: what each object reference points to. -/
abbrev Heap := Nat → JsV
/-- Follow one reference (a heap cell holds an array or object, never another reference). -/
def deref (H : Heap) : JsV → JsV
  | .ref a => H a
  | v => v
/-- The heap of a value with no references (a tree). -/
def H0 : Heap := fun _ => .undef

def get (ps : List (List Char × JsV)) (k : List Char) : Option JsV := (ps.find? (·.1 == k)).map (·.2)

/-- QuickJS `obj.set(k, v)` on an ordinary object: `"__proto__"` goes through the
inherited accessor (sets the prototype or is ignored), never an own key. -/
def objSet (ps : List (List Char × JsV)) (k : List Char) (v : JsV) : List (List Char × JsV) :=
  if k = "__proto__".toList then ps else ps ++ [(k, v)]

/-- The value of a digit string. -/
def idxVal (s : List Char) : Nat := s.foldl (fun a c => a * 10 + (c.toNat - 48)) 0

/-- QuickJS `JS_AtomIsArrayIndex` (`is_num_string`, `val != -1`): a canonical decimal (`0`, or no
leading zero) of at most 10 digits whose value is below 2^32 - 1. -/
def isIndexKey (s : List Char) : Bool :=
  !s.isEmpty && s.all Char.isDigit && (s.length == 1 || s.head? != some '0') && s.length ≤ 10 &&
    idxVal s < 4294967295

/-- Insert into a list sorted by index value. -/
def insIdx (p : List Char × JsV) : List (List Char × JsV) → List (List Char × JsV)
  | [] => [p]
  | q :: t => if idxVal p.1 ≤ idxVal q.1 then p :: q :: t else q :: insIdx p t

def sortIdx : List (List Char × JsV) → List (List Char × JsV)
  | [] => []
  | p :: t => insIdx p (sortIdx t)

/-- `obj.keys()` (`JS_GetOwnPropertyNames`): the array-index keys first, ascending by value
(`num_keys_cmp`), then the other string keys in insertion order. -/
def jsOrder (ps : List (List Char × JsV)) : List (List Char × JsV) :=
  sortIdx (ps.filter (isIndexKey ·.1)) ++ ps.filter (!isIndexKey ·.1)

def jsKeys (ps : List (List Char × JsV)) : List (List Char) := (jsOrder ps).map (·.1)

def JsKind.ctorName : JsKind → String
  | .plain => "Object" | .date _ => "Date" | .regexp _ => "RegExp"

/-- `obj.get::<Object>("constructor")` then `.get::<String>("name")`. -/
def ctorName (ps : List (List Char × JsV)) (kind : JsKind) : Option String :=
  match get ps "constructor".toList with
  | none => some kind.ctorName
  | some (.obj cps _) => match get cps "name".toList with
    | some (.str n) => some n
    | _ => none
  | some _ => none

def pre : List Char := "__falkor_".toList
def escPre : List Char := "__falkor_esc_".toList
def esc (k : List Char) : List Char := if pre.isPrefixOf k then escPre ++ k else k
def unesc (k : List Char) : List Char := if escPre.isPrefixOf k then k.drop 13 else k
def keep (k : List Char) : Bool := !pre.isPrefixOf k || escPre.isPrefixOf k

def i64max : Int := 9223372036854775807
def i64min : Int := -9223372036854775808

/-- Two's-complement wrap of an unbounded integer into `i64` (what `*ts * 1000` does when the
workspace release profile, which sets no `overflow-checks`, overflows; a debug build panics). -/
def wrapI64 (x : Int) : Int := (x + 9223372036854775808) % 18446744073709551616 - 9223372036854775808
def jsDateMax : Int := 8640000000000000

/-- `new Date(ms)`: time value is NaN outside ±8.64e15 ms (ECMA-262 TimeClip). -/
def mkDate (ms : Int) : F64 := if ms.natAbs ≤ jsDateMax.toNat then ofInt ms else .nan

/-- `create_js_node` / `create_js_edge` (inside the call that converts it back, so `current`). -/
def nodeObj (id : Nat) : JsV := .ent [("__falkor_type".toList, .str "node"), ("__falkor_node_id".toList, .num (ofInt id))] (.node id) true
def relObj (id : Nat) : JsV := .ent [("__falkor_type".toList, .str "edge"), ("__falkor_edge_id".toList, .num (ofInt id))] (.rel id) true

/-- `obj.set(esc(key), js_val)` for each converted map entry (:172-181), in order. -/
def assembleObj : List (List Char × RV) → List JsV → List (List Char × JsV)
  | (k, _) :: kvs, j :: js => if esc k = "__proto__".toList then assembleObj kvs js else (esc k, j) :: assembleObj kvs js
  | _, _ => []

/-- A loop converting each element in order, stopping at the first error or overflow. -/
def listLoop {α β} (conv : α → R β) : List α → R (List β)
  | [] => R.ok []
  | x :: xs => R.bind (conv x) fun v => R.bind (listLoop conv xs) fun vs => R.ok (v :: vs)

-- RUST graph/src/udf/type_convert.rs `value_to_js_level` [PROVEN] Marshal.toLevel: toLevel_leaf_indep, toLevel_leaf_some, toStep (ext/total/kid_err/mono), toJs_int, toJs_datetime, toJs_vecf32, map_never_marked
/-- `value_to_js_level` (:125-250); `conv` converts a child (`value_to_js_at(.., depth + 1)`). -/
def toLevel (conv : RV → R JsV) : RV → R JsV
  | .null => R.ok .null
  | .bool b => R.ok (.bool b)
  | .int i => R.ok (if i.natAbs < two53.toNat then .num (ofInt i) else .big i)
  | .float f => R.ok (.num f)
  | .str s => R.ok (.str s)
  | .list xs => R.bind (listLoop conv xs) fun js => R.ok (.arr js [])
  | .map kv => R.bind (listLoop conv (kv.map (·.2))) fun js => R.ok (.obj (assembleObj kv js) .plain)
  | .node id => R.ok (nodeObj id)
  | .rel id => R.ok (relObj id)
  | .path ns rs => R.ok (.ent [("__falkor_type".toList, .str "path"),
      ("nodes".toList, .arr (ns.map nodeObj) []), ("relationships".toList, .arr (rs.map relObj) [])] (.path ns rs) true)
  | .point a b => R.ok (.obj [("__falkor_type".toList, .str "point"), ("latitude".toList, .num a), ("longitude".toList, .num b)] .plain)
  | .datetime ts => R.ok (.obj [("__falkor_temporal_type".toList, .str "datetime")] (.date (mkDate (wrapI64 (ts * 1000)))))
  | .date ts => R.ok (.obj [("__falkor_temporal_type".toList, .str "date")] (.date (mkDate (wrapI64 (ts * 1000)))))
  | .vecf32 xs => R.ok (.arr (xs.map .num) [("__falkor_type".toList, .str "vecf32")])
  | .time | .duration => R.err "UDF Exception: unsupported type for JS conversion"

/-- `matches!(value, Value::List(_) | Value::Map(_))` (:118). -/
def needsV : RV → Bool
  | .list _ | .map _ => true
  | _ => false

/-- The children `value_to_js_level` converts at `depth + 1`. -/
def kidsV : RV → List RV
  | .list xs => xs
  | .map kv => kv.map (·.2)
  | _ => []

-- RUST graph/src/udf/type_convert.rs `value_to_js_at` [PROVEN] Marshal.toF / toStepFn (depth check :118): toStep, Step.run_frames, run_past_cap, run_eq_uncapped, run_mono; toF_nestList_ok, toF_nestList_err
/-- `value_to_js_at` at depth `d` with `f` frames left (:111-122). -/
def toF (cap : Option Nat) : Nat → Nat → RV → R JsV
  | 0, _, _ => none
  | f + 1, d, v => if needsV v && chk cap d then R.err nestErr else toLevel (toF cap f (d + 1)) v

-- RUST graph/src/udf/type_convert.rs `value_to_js` [PROVEN] Marshal.toJs (= toF at depth 0): toJs_frames, toJs_past_cap, nestList_rt, toJs_nestList_past (#3336); int_roundtrip, float_rt_iff, neg_zero_rt, node_rt, rel_rt, point_rt (premise: coordinates are f32, `narrow32 a = a`), datetime_rt, vecf32_rt, map_never_marked, constructor_key_roundtrips; cap_asymmetry_vecf32
/-- `value_to_js` (:98): `value_to_js_at(.., 0)`; `MarshalCap.toJs_frames` shows `MAX + 1` frames
    always suffice, so the `none` arm is unreachable. -/
def toJs (v : RV) : Except String JsV := Rget (toF (some MAX) (MAX + 1) 0 v)

/-- u64 read of a marker id (`obj.get::<u64>`): a non-negative integral number. -/
def asU64 : JsV → Option Nat
  | .num (.zero _) => some 0
  | .num (.integ k) => if 0 ≤ k then some k.toNat else none
  | _ => none

def numOf : JsV → Option F64
  | .num f => some f
  | _ => none

/-- The non-marker object branch (:365-397): Date / RegExp by internal class
(`JS_IsDate`, `JS_IsRegExp`), never by a `constructor` property; anything else is a
map. `props` is `fromProps ps` (only used on the Map path). -/
def fromObjWith (ps : List (List Char × JsV)) (kind : JsKind) (props : Except String (List (List Char × RV))) : Except String RV :=
  match kind with
  | .date ms => if ms.finite then
      (let secs := ms.toInt.tdiv 1000  -- `(ms / 1000.0) as i64` on integral ms, |ms| ≤ 8.64e15
       match get ps "__falkor_temporal_type".toList with
       | some (.str "date") => .ok (.date secs)
       | _ => .ok (.datetime secs))
    else .error "Invalid Date value"
  | .regexp s => .ok (.str s)
  | .plain => do let kv ← props; pure (.map kv)

/-- vecf32 arm (:325-337): every element converts (`arr.get::<f64>`, then `as f32`;
the abstract `F64` already stands for the f32 value), inf / NaN included. -/
def fromVec : List JsV → Except String RV
  | [] => .ok (.vecf32 [])
  | .num f :: xs => do
      let r ← fromVec xs
      match r with | .vecf32 t => pure (.vecf32 (f :: t)) | _ => .error "unreachable"
  | _ :: _ => .error "VecF32 item error"

/-- `obj.get::<_, String>("__falkor_type")`. -/
def tag (ps : List (List Char × JsV)) : Option String :=
  match get ps "__falkor_type".toList with
  | some (.str t) => some t
  | _ => none

/-- How `js_to_value_level` treats a (dereferenced) value: `done` = no recursion and no depth check;
    the other three are the arms that check the depth and then recurse. -/
inductive Shape where
  | done (r : Except String RV)
  | list (items : List JsV)
  | vec (items : List JsV)
  | map (ps : List (List Char × JsV))

/-- A non-array object that is not a current entity (:356-424): a `"point"` marker, else Date /
    RegExp by internal class, else a map. A `"node"` / `"edge"` / `"path"` marker on a
    plain object does not make it an entity. -/
def classifyObj (ps : List (List Char × JsV)) (kind : JsKind) : Shape :=
  if tag ps = some "point" then
    .done (match (get ps "latitude".toList).bind numOf, (get ps "longitude".toList).bind numOf with
      | some a, some b => .ok (.point a.narrow32 b.narrow32) | _, _ => .error "bad point")
  else match kind with
    | .plain => .map ps
    | kind => .done (fromObjWith ps kind (.ok []))

/-- The branch structure of `js_to_value_level` (:271-421) before any recursion. -/
def classify : JsV → Shape
  | .null | .undef => .done (.ok .null)
  | .bool b => .done (.ok (.bool b))
  | .num f => .done (.ok (if f.integral && f.small && !f.negZero then .int f.toInt else .float f))
  | .big i => .done (if i64min ≤ i ∧ i ≤ i64max then .ok (.int i) else .error "BigInt out of i64 range")
  | .str s => .done (.ok (.str s))
  | .sym => .done (.error "Symbol values are not supported")
  | .arr items ps => if tag ps = some "vecf32" then .vec items else .list items
  | .obj ps kind => classifyObj ps kind
  | .ent ps v current => if current then .done (.ok v) else classifyObj ps .plain
  | .ref _ => .done (.error "Unsupported JS value type")

/-- The kept keys of a plain object (:447-451). -/
def keptProps (ps : List (List Char × JsV)) : List (List Char × JsV) := (jsOrder ps).filter (keep ·.1)

/-- `OrderMap::from_iter` (ordermap.rs): `insert` each pair in turn, so a repeated key keeps its
first place and takes its last value (`__falkor_esc_a` unescapes to `a`, beside a plain `a`). -/
def lastWins (acc : List (List Char × RV)) : List (List Char × RV) → List (List Char × RV)
  | [] => acc
  | (k, v) :: r =>
    lastWins (if acc.any (·.1 == k) then acc.map (fun p => if p.1 == k then (k, v) else p)
      else acc ++ [(k, v)]) r

-- RUST graph/src/udf/type_convert.rs `max_array_len` [PROVEN] Marshal.maxArrayLen (`JS_HEAP_SIZE` 0 counts as 2^32; `size_of::<JSValue>()` = 16 on the 64-bit targets): maxArrayLen_default, maxArrayLen_unlimited; the `L` of fromLevel / fromF / fromJs
/-- `max_array_len()` (#4471): as many elements as a heap of `JS_HEAP_SIZE` bytes holds, at one
16-byte `JSValue` each. -/
def maxArrayLen (heapSize : Nat) : Nat := (if 0 < heapSize then heapSize else 2 ^ 32) / 16

theorem maxArrayLen_default : maxArrayLen 268435456 = 16777216 := by decide
theorem maxArrayLen_unlimited : maxArrayLen 0 = 268435456 := by decide

-- RUST graph/src/udf/type_convert.rs `udf_array_length_error` [PROVEN] Marshal.lenErr: shape_len_err, fromJs_long_array
/-- `udf_array_length_error()` (#4471). -/
def lenErr : String := "UDF result holds an array longer than the JS heap could, see JS_HEAP_SIZE"

/-- The recursive arms, each behind its depth check `b` (:321, :399); an array (list or vecf32)
is then refused when longer than `L` = `max_array_len()` (#4471), before any element is read. -/
def runShape (L : Nat) (b : Bool) (conv : JsV → R RV) : Shape → R RV
  | .done r => some r
  | .list items => if b then R.err nestErr else if L < items.length then R.err lenErr else
      R.bind (listLoop conv items) fun xs => R.ok (.list xs)
  | .vec items => if b then R.err nestErr else if L < items.length then R.err lenErr else
      some (fromVec items)
  | .map ps => if b then R.err nestErr else
      R.bind (listLoop conv ((keptProps ps).map (·.2))) fun xs =>
        R.ok (.map (lastWins [] (((keptProps ps).map (unesc ·.1)).zip xs)))

-- RUST graph/src/udf/type_convert.rs `js_to_value_level` [PROVEN] Marshal.fromLevel = runShape ∘ classify (array :346, entity class :383, plain object depth checks; classifyObj; #4471: array length checked against max_array_len after the depth check and the vecf32 marker read): shape_len_err, fromJs_long_array, shape_leaf_indep, shape_chk_err, shape_ext, shape_total, shape_kid_err, shape_mono, plain_obj_is_map, fromJs_entity, forged_path_marker_is_map, fromJs_num, fromJs_big, fromJs_kind (path arm removed by #2976: pathLoop_err gone); fromJs_dup_key_last_wins (lastWins = OrderMap::from_iter, #4162); plain-object keys read in `obj.keys()` order (index keys ascending, then insertion order): index_keys_first, index_keys_ascending, index_keys_numeric, index_key_boundaries, fromJs_map_key_order; point coordinates narrowed to f32: fromJs_point, point_lat_0_1, narrow32_cases
/-- `js_to_value_level(val, depth)` with `b = depth >= MAX_UDF_VALUE_NESTING` and
`L = max_array_len()`. -/
def fromLevel (L : Nat) (H : Heap) (b : Bool) (conv : JsV → R RV) (v : JsV) : R RV :=
  runShape L b conv (classify (deref H v))

-- RUST graph/src/udf/type_convert.rs `with_stack` [AXIOMATISED] stacker::maybe_grow (psm stack-switching FFI): runs f and returns its result on a fresh segment when the stack is low; transparent in the model (one fromF/toF level = one with_stack call)
-- RUST graph/src/udf/type_convert.rs `js_to_value_at` [PROVEN] Marshal.fromF: fromF_eq_run, fromStep, Step.run_frames, run_past_cap, run_eq_uncapped, run_mono; fromF_nestArr_ok, fromF_nestArr_err
/-- `js_to_value_at` at depth `d` with `f` frames left (:263-268). -/
def fromF (L : Nat) (H : Heap) (cap : Option Nat) : Nat → Nat → JsV → R RV
  | 0, _, _ => none
  | f + 1, d, v => fromLevel L H (chk cap d) (fromF L H cap f (d + 1)) v

-- RUST graph/src/udf/type_convert.rs `js_to_value` [PROVEN] Marshal.fromJs (= fromF at depth 0, any QuickJS heap): fromJs_frames, fromJs_past_cap, self_array_error, fromJs_nestArr_ok, fromJs_nestArr_past, advisory_array_error, fromJs_needs_all_frames (#3336); neg_zero_rt, vecf32_rt, forged_node_marker_is_map, forged_edge_marker_is_map, forged_path_marker_is_map, stale_node_is_map, fromJs_entity (#2976 fixed the forged-marker BUG), internal_keys_dropped
/-- `js_to_value` (:253): `js_to_value_at(val, 0)`; `MarshalCap.fromJs_frames` shows `MAX + 1`
    frames always suffice (for any heap, cyclic ones included), so the `none` arm is unreachable. -/
def fromJs (L : Nat) (H : Heap) (v : JsV) : Except String RV := Rget (fromF L H (some MAX) (MAX + 1) 0 v)

end AlgoUdf.Marshal
