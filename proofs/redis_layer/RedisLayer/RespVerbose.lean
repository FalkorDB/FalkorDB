import RedisLayer.RespCompact
/-!
# Verbose values, statistics and whole replies (`src/reply.rs`)

Number/temporal formatting is abstract (`Fmt`): `{:.6}`, `%.15g`, `Value::format_*`.

**Floats and points.** C prints NaN with `%f` as `nan`; `write_f` prints `nan` (Rust's bare
`{:.6}` would spell it `NaN`). C's top-level verbose point is `point({latitude:%f, longitude:%f})`
(`resultset_replyverbose.c:239`), without the space after the colons that the nested
`SIValue_ToString` form has (`value.c:504`); the top-level form matches. Against C's
`%f` (`CPf`, a hypothesis about libc): `wf_c`, `fmtS_floats_c`, `fmtS_vec_c`, `pointStr_c`.
-/
namespace RedisLayer.Resp
open RedisLayer.Compact (R Val Env encPair encReply)

variable {F : Type}

structure Fmt (F : Type) where
  f6 : F → String            -- `{:.6}`
  nan : F → Bool             -- `f64::is_nan`
  dt : Int → String          -- `Value::format_datetime`
  date : Int → String
  time : Int → String
  dur : Int → String
  label : Nat → String       -- `get_label_by_id` / `get_node_labels`
  prop : Nat → String        -- attribute name
  rel : Nat → String         -- `get_type(type_id).unwrap_or("")`

variable (E : Env F) (M : Fmt F)

def joinSep : List String → String
  | [] => ""
  | [s] => s
  | s :: ss => s ++ ", " ++ joinSep ss

-- RUST src/reply.rs `write_f` [PROVEN] Resp.wf (#3043): wf_c (= C %f, NaN as nan), fmtS_floats_c, fmtS_vec_c
/-- `write_f` (#3043): C's `%f` spelling of NaN, `{:.6}` otherwise. -/
def wf (x : F) : String := if M.nan x then "nan" else M.f6 x

mutual
-- RUST src/reply.rs `format_value_to_string` [PROVEN] Resp.fmtS (verbose list/map/path/vec leaf): verbose_emits; floats/vectors print as C (fmtS_floats_c, fmtS_vec_c, #3043)
/-- `format_value_to_string`. -/
def fmtS : V F → String
  | .null => "NULL"
  | .bool b => if b then "true" else "false"
  | .int i => toString i
  | .float x => wf M x
  | .str s => s
  | .datetime t => M.dt t
  | .date t => M.date t
  | .time t => M.time t
  | .duration t => M.dur t
  | .list xs => "[" ++ joinSep (fmtList xs) ++ "]"
  | .path xs => "[" ++ joinSep (fmtList xs) ++ "]"
  | .map kvs => "{" ++ joinSep (fmtMap kvs) ++ "}"
  | .node id .. => "(" ++ toString id ++ ")"
  | .edge id .. => "[" ++ toString id ++ "]"
  | .vec xs => "<" ++ joinSep (xs.map (wf M)) ++ ">"
  | .point a o => "point({latitude: " ++ M.f6 a ++ ", longitude: " ++ M.f6 o ++ "})"
def fmtList : List (V F) → List String
  | [] => []
  | v :: vs => fmtS v :: fmtList vs
def fmtMap : List (String × V F) → List String
  | [] => []
  | (k, v) :: kvs => (k ++ ": " ++ fmtS v) :: fmtMap kvs
end

/-- The top-level verbose point (#3043): no space after the colons. -/
def pointStr (a o : F) : String :=
  "point({latitude:" ++ M.f6 a ++ ", longitude:" ++ M.f6 o ++ "})"

mutual
-- RUST src/reply.rs `reply_verbose_value` [PROVEN] Resp.encVb: verbose_emits given the entity lookups (node/edge postponed arrays closed with exact counts); lookups RelLookup.verboseRel (deleted -> pending -> graph via Runtime::get_relationship_type since #3462; verboseRelFixed_total, fixed3449_record_abort); postponed_wrong_len; top-level point = C text (pointStr_c, verbose_point_c, #3043)
/-- `reply_verbose_value`. -/
def encVb : V F → List (Call F)
  | .null => [.null]
  | .bool x => [.str (if x then "true" else "false")]
  | .int x => [.ll x]
  | .float x => [.str (E.fmt x)]
  | .str s => [.str s]
  | .datetime t => [.str (M.dt t)]
  | .date t => [.str (M.date t)]
  | .time t => [.str (M.time t)]
  | .duration t => [.str (M.dur t)]
  | .list xs => [.str (fmtS M (.list xs))]
  | .map kvs => [.str (fmtS M (.map kvs))]
  | .path xs => [.str (fmtS M (.path xs))]
  | .vec xs => [.str (fmtS M (.vec xs))]
  | .node id del ls ps =>
    [.arr 3, .arr 2, .str "id", .ll id, .arr 2, .str "labels"]
      ++ (if del then .arr ls.length :: ls.map (fun l => Call.str (M.label l))
          else Call.arrP :: ls.map (fun l => Call.str (M.label l)) ++ [.setLen ls.length])
      ++ [.arr 2, .str "properties"]
      ++ (if del then .arr ps.length :: encVbProps ps
          else Call.arrP :: encVbProps ps ++ [.setLen ps.length])
  | .edge id ty s d del ps =>
    [.arr 5, .arr 2, .str "id", .ll id, .arr 2, .str "type", .str (M.rel ty),
     .arr 2, .str "src_node", .ll s, .arr 2, .str "dest_node", .ll d, .arr 2, .str "properties"]
      ++ (if del then .arr ps.length :: encVbProps ps
          else Call.arrP :: encVbProps ps ++ [.setLen ps.length])
  | .point a o => [.str (pointStr M a o)]
def encVbProps : List (Nat × V F) → List (Call F)
  | [] => []
  | (k, v) :: ps => (.arr 2 :: .str (M.prop k) :: encVb v) ++ encVbProps ps
end

mutual
/-- The documented verbose shape. -/
def specVb : V F → R
  | .null => .nil
  | .bool x => .bulk (if x then "true" else "false")
  | .int x => .int x
  | .float x => .bulk (E.fmt x)
  | .str s => .bulk s
  | .datetime t => .bulk (M.dt t)
  | .date t => .bulk (M.date t)
  | .time t => .bulk (M.time t)
  | .duration t => .bulk (M.dur t)
  | .list xs => .bulk (fmtS M (.list xs))
  | .map kvs => .bulk (fmtS M (.map kvs))
  | .path xs => .bulk (fmtS M (.path xs))
  | .vec xs => .bulk (fmtS M (.vec xs))
  | .node id _ ls ps =>
    .arr [.arr [.bulk "id", .int id], .arr [.bulk "labels", .arr (ls.map fun l => .bulk (M.label l))],
          .arr [.bulk "properties", .arr (specVbProps ps)]]
  | .edge id ty s d _ ps =>
    .arr [.arr [.bulk "id", .int id], .arr [.bulk "type", .bulk (M.rel ty)],
          .arr [.bulk "src_node", .int s], .arr [.bulk "dest_node", .int d],
          .arr [.bulk "properties", .arr (specVbProps ps)]]
  | .point a o => .bulk (pointStr M a o)
def specVbProps : List (Nat × V F) → List R
  | [] => []
  | (k, v) :: ps => .arr [.bulk (M.prop k), specVb v] :: specVbProps ps
end

theorem specVbProps_len (ps : List (Nat × V F)) : (specVbProps E M ps).length = ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih => obtain ⟨k, v⟩ := p; simp [specVbProps, ih]

theorem emits_strs (ls : List Nat) (f : Nat → String) :
    Emits E.vfmt (ls.map fun l => Call.str (F := F) (f l)) (ls.map fun l => R.bulk (f l)) := by
  induction ls with
  | nil => exact Emits.nil _
  | cons l ls ih => exact emits_cons E (Emits.leaf_str _ _) ih

/-- A fixed- or postponed-length array, as the `deleted` branch chooses. -/
theorem emits_either (del : Bool) {cs : List (Call F)} {ys : List R} (h : Emits E.vfmt cs ys) :
    Emits E.vfmt (if del then .arr ys.length :: cs else Call.arrP :: cs ++ [.setLen ys.length])
      [.arr ys] := by
  cases del
  · exact h.postponed
  · exact h.array

/-- Two leaves in a 2-array: `[name, value]`. -/
theorem emits_pair {cs : List (Call F)} {x y : R} (t : String)
    (h : Emits E.vfmt cs [y]) (hx : x = .bulk t) :
    Emits E.vfmt (.arr 2 :: .str t :: cs) [.arr [x, y]] := by
  subst hx
  exact (emits_cons E (Emits.leaf_str _ t) h).array

mutual
/-- **Verbose encoder = documented shape** for every value kind; the postponed label and
property arrays are closed with exactly their element counts. -/
theorem verbose_emits : ∀ v : V F, Emits E.vfmt (encVb E M v) [specVb E M v]
  | .null => Emits.leaf_null _
  | .bool _ => Emits.leaf_str _ _
  | .int _ => Emits.leaf_ll _ _
  | .float _ => Emits.leaf_str _ _
  | .str _ => Emits.leaf_str _ _
  | .datetime _ => Emits.leaf_str _ _
  | .date _ => Emits.leaf_str _ _
  | .time _ => Emits.leaf_str _ _
  | .duration _ => Emits.leaf_str _ _
  | .list _ => Emits.leaf_str _ _
  | .map _ => Emits.leaf_str _ _
  | .path _ => Emits.leaf_str _ _
  | .vec _ => Emits.leaf_str _ _
  | .point _ _ => Emits.leaf_str _ _
  | .node id del ls ps => by
    have hl := emits_either E del (emits_strs E ls M.label)
    rw [List.length_map] at hl
    have hp := emits_either E del (vprops_emits ps)
    rw [specVbProps_len] at hp
    have a1 := emits_pair E "id" (Emits.leaf_ll E.vfmt (F := F) (id : Int)) rfl
    have a2 := emits_pair E "labels" hl rfl
    have a3 := emits_pair E "properties" hp rfl
    have := ((a1.append _ a2).append _ a3).array
    simpa [encVb, specVb] using this
  | .edge id ty s d del ps => by
    have hp := emits_either E del (vprops_emits ps)
    rw [specVbProps_len] at hp
    have a1 := emits_pair E "id" (Emits.leaf_ll E.vfmt (F := F) (id : Int)) rfl
    have a2 := emits_pair E "type" (Emits.leaf_str E.vfmt (F := F) (M.rel ty)) rfl
    have a3 := emits_pair E "src_node" (Emits.leaf_ll E.vfmt (F := F) (s : Int)) rfl
    have a4 := emits_pair E "dest_node" (Emits.leaf_ll E.vfmt (F := F) (d : Int)) rfl
    have a5 := emits_pair E "properties" hp rfl
    have := ((((a1.append _ a2).append _ a3).append _ a4).append _ a5).array
    simpa [encVb, specVb] using this
theorem vprops_emits : ∀ ps : List (Nat × V F), Emits E.vfmt (encVbProps E M ps) (specVbProps E M ps)
  | [] => Emits.nil _
  | (k, v) :: ps => by
    have h := emits_pair E (M.prop k) (verbose_emits v) rfl
    have := h.append _ (vprops_emits ps)
    simpa [encVbProps, specVbProps] using this
end

/-! ## Statistics (`reply_stats`) -/

structure Stats (F : Type) where
  labelsAdded : Nat
  labelsRemoved : Nat
  nodesCreated : Nat
  nodesDeleted : Nat
  propertiesSet : Nat
  propertiesRemoved : Nat
  relationshipsCreated : Nat
  relationshipsDeleted : Nat
  indexesCreated : Nat
  indexesDropped : Nat
  cached : Bool
  execTime : F

def opt (n : Nat) (label : String) : List String :=
  if n > 0 then [label ++ toString n] else []

/-- The lines in emission order. -/
def statLines (st : Stats F) (version : Nat) : List String :=
  opt st.labelsAdded "Labels added: " ++ opt st.labelsRemoved "Labels removed: "
  ++ opt st.nodesCreated "Nodes created: " ++ opt st.propertiesSet "Properties set: "
  ++ opt st.propertiesRemoved "Properties removed: "
  ++ opt st.relationshipsCreated "Relationships created: "
  ++ opt st.nodesDeleted "Nodes deleted: " ++ opt st.relationshipsDeleted "Relationships deleted: "
  ++ opt st.indexesCreated "Indices created: " ++ opt st.indexesDropped "Indices deleted: "
  ++ ["Cached execution: " ++ (if st.cached then "1" else "0"),
      "Query internal execution time: " ++ M.f6 st.execTime ++ " milliseconds",
      "Graph version: " ++ toString version]

def c1 (n : Nat) : Nat := if n > 0 then 1 else 0

/-- `stats_len`, computed in the *counting* order. -/
def statsLen (st : Stats F) : Nat :=
  3 + c1 st.labelsAdded + c1 st.labelsRemoved + c1 st.nodesCreated + c1 st.nodesDeleted
    + c1 st.propertiesSet + c1 st.propertiesRemoved + c1 st.relationshipsCreated
    + c1 st.relationshipsDeleted + c1 st.indexesCreated + c1 st.indexesDropped

-- RUST src/reply.rs `reply_stats` [PROVEN] Resp.statCalls: stats_emits, statsLen_eq (announced length = lines sent)
def statCalls (st : Stats F) (version : Nat) : List (Call F) :=
  .arr (statsLen st) :: (statLines M st version).map Call.str

theorem opt_len (n : Nat) (l : String) : (opt n l).length = c1 n := by
  unfold opt c1; split <;> rfl

/-- The announced length is the number of lines sent, although the two are computed in
different orders (`Nodes deleted` is counted 4th and sent 7th). -/
theorem statsLen_eq (st : Stats F) (version : Nat) :
    statsLen st = (statLines M st version).length := by
  simp only [statsLen, statLines, List.length_append, opt_len, List.length_cons, List.length_nil]
  omega

theorem emits_strList (ls : List String) :
    Emits E.vfmt (ls.map Call.str) (ls.map R.bulk) := by
  induction ls with
  | nil => exact Emits.nil _
  | cons l ls ih => exact emits_cons E (Emits.leaf_str _ l) ih

theorem stats_emits (st : Stats F) (version : Nat) :
    Emits E.vfmt (statCalls M st version) [.arr ((statLines M st version).map R.bulk)] := by
  have h := (emits_strList E (statLines M st version)).array
  rw [List.length_map, ← statsLen_eq] at h
  exact h

/-! ## The `SCHEMA_HASH` element (`reply_schema`, #3757) -/

/-- What `reply_schema` reads from the graph version the query ran on: `schema_hash()`
(a `u64`) and the three name lists, in id order. -/
structure Schema where
  hash : Nat
  labels : List String
  types : List String
  keys : List String

/-- `u64::cast_signed`: the same 64 bits as an `i64` (RESP has no unsigned integer). -/
def i64OfU64 (h : Nat) : Int := if h < 2 ^ 63 then h else (h : Int) - 2 ^ 64

def strsCalls (ls : List String) : List (Call F) := .arr ls.length :: ls.map Call.str

-- RUST src/reply.rs `reply_schema` [PROVEN] Resp.schemaCalls (#3757): schema_emits (hash alone, or hash + labels/relationshipTypes/propertyKeys as a 2n-element map), i64OfU64_spec (u64 hash sent as its i64 bit pattern)
/-- `reply_schema`. `reply_with_map(n)` is RESP2's flat `2n`-array (the RESP
framing this model uses); the lists are `graph.schema()`'s three `NameMap::names()`. -/
def schemaCalls (sc : Schema) (client : Nat) : List (Call F) :=
  if sc.hash = client then [.arr 2, .str "hash", .ll (i64OfU64 sc.hash)]
  else [.arr 8, .str "hash", .ll (i64OfU64 sc.hash), .str "labels"] ++ strsCalls sc.labels
    ++ [.str "relationshipTypes"] ++ strsCalls sc.types ++ [.str "propertyKeys"] ++ strsCalls sc.keys

/-- The element `reply_schema` sends: `[hash, S]` when the client's hash is current, else
the flat map with the three complete lists. -/
def schemaR (sc : Schema) (client : Nat) : R :=
  if sc.hash = client then .arr [.bulk "hash", .int (i64OfU64 sc.hash)]
  else .arr [.bulk "hash", .int (i64OfU64 sc.hash),
    .bulk "labels", .arr (sc.labels.map R.bulk),
    .bulk "relationshipTypes", .arr (sc.types.map R.bulk),
    .bulk "propertyKeys", .arr (sc.keys.map R.bulk)]

theorem strs_emits (ls : List String) :
    Emits E.vfmt (strsCalls (F := F) ls) [.arr (ls.map R.bulk)] := by
  have h := (emits_strList E ls).array
  rw [List.length_map] at h
  exact h

/-- **`schema_emits`**: `reply_schema` sends exactly one well-formed element, `schemaR`. -/
theorem schema_emits (sc : Schema) (client : Nat) :
    Emits E.vfmt (schemaCalls (F := F) sc client) [schemaR sc client] := by
  unfold schemaCalls schemaR
  split
  · exact (emits_cons E (Emits.leaf_str _ "hash") (Emits.leaf_ll _ _)).array
  · have h := ((((((((Emits.leaf_str E.vfmt "hash").append _ (Emits.leaf_ll _ (i64OfU64 sc.hash))).append _
      (Emits.leaf_str _ "labels")).append _ (strs_emits E sc.labels)).append _
      (Emits.leaf_str _ "relationshipTypes")).append _ (strs_emits E sc.types)).append _
      (Emits.leaf_str _ "propertyKeys")).append _ (strs_emits E sc.keys)).array
    simpa using h

/-- The signed form is the unsigned value's bits: `i64OfU64 h ≡ h (mod 2^64)`, in `i64`. -/
theorem i64OfU64_spec (h : Nat) (hh : h < 2 ^ 64) :
    -2 ^ 63 ≤ i64OfU64 h ∧ i64OfU64 h < 2 ^ 63 ∧ (i64OfU64 h - h) % 2 ^ 64 = 0 := by
  unfold i64OfU64; split <;> omega

/-! ## Whole replies (`reply_query`) -/

def rowCalls (compact : Bool) (row : List (V F)) : List (Call F) :=
  .arr row.length :: (row.map fun v => if compact then .arr 2 :: encC E v else encVb E M v).flatten

/-- `reply_query` on the pair `(compact, client_schema)` it reads from its
`ReplyFormat`: `schema = some (graph, client_hash)` appends `reply_schema`
(#3757). `queryCalls` is the `ReplyFormat` entry point. -/
def resultCalls (compact : Bool) (names : List String) (rows : List (List (V F)))
    (st : Stats F) (version : Nat) (schema : Option (Schema × Nat)) : List (Call F) :=
  let k := if schema.isSome then 1 else 0
  let tail := match schema with
    | none => []
    | some (sc, client) => schemaCalls sc client
  if names = [] then .arr (1 + k) :: statCalls M st version ++ tail
  else [.arr (3 + k), .arr names.length]
    ++ (names.map fun n => if compact then [Call.arr 2, .ll 1, .str n] else [.str n]).flatten
    ++ [.arr rows.length] ++ (rows.map (rowCalls E M compact)).flatten
    ++ statCalls M st version ++ tail

theorem emits_flatten {α} (l : List α) (f : α → List (Call F)) (g : α → List R)
    (h : ∀ a ∈ l, Emits E.vfmt (f a) (g a)) :
    Emits E.vfmt (l.map f).flatten (l.map g).flatten := by
  induction l with
  | nil => exact Emits.nil _
  | cons a as ih =>
    have := (h a (by simp)).append _ (ih fun b hb => h b (by simp [hb]))
    simpa using this

theorem emits_flatten1 {α} (l : List α) (f : α → List (Call F)) (g : α → R)
    (h : ∀ a ∈ l, Emits E.vfmt (f a) [g a]) :
    Emits E.vfmt (l.map f).flatten (l.map g) := by
  induction l with
  | nil => exact Emits.nil _
  | cons a as ih =>
    have := (h a (by simp)).append _ (ih fun b hb => h b (by simp [hb]))
    simpa using this

theorem flat_single {α β} (l : List α) (f : α → β) : (l.map fun a => [f a]).flatten = l.map f := by
  induction l <;> simp_all

/-- **Compact reply**: `GRAPH.QUERY … --compact` sends exactly `Compact.encReply`, which
`Compact.decReply_enc` proves the client decodes. Rows have one cell per return name
(`batch.value_at(name.id, row)` for each name). -/
theorem compact_reply (names : List String) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) (hn : names ≠ []) :
    Emits E.vfmt (resultCalls E M true names rows st version none)
      [encReply E names (rows.map (·.map proj)) (statLines M st version)] := by
  have hh := (emits_flatten1 E names (fun n => [Call.arr 2, .ll 1, .str n])
      (fun n => R.arr [.int 1, .bulk n])
      (fun n _ => (emits_cons E (Emits.leaf_ll _ 1) (Emits.leaf_str _ n)).array)).array
  rw [List.length_map] at hh
  have hr := (emits_flatten1 E rows (rowCalls E M true)
      (fun row => R.arr (row.map (Compact.encV E ∘ proj)))
      (fun row _ => by
        have := (emits_flatten1 E row (fun v => Call.arr 2 :: encC E v)
          (fun v => Compact.encV E (proj v))
          (fun v _ => by
            have h := (compact_emits E v).array
            rw [encPair_len2] at h; exact h)).array
        rw [List.length_map] at this
        simpa [rowCalls, Function.comp_def] using this)).array
  rw [List.length_map] at hr
  have := (((hh.append _ hr).append _ (stats_emits E M st version))).array
  simpa [resultCalls, hn, encReply, Function.comp_def, List.map_map] using this

/-- A query without `RETURN` gets `[stats]` only. -/
theorem noreturn_reply (compact : Bool) (rows : List (List (V F))) (st : Stats F) (version : Nat) :
    Emits E.vfmt (resultCalls E M compact [] rows st version none)
      [.arr [.arr ((statLines M st version).map R.bulk)]] := by
  have := (stats_emits E M st version).array
  simpa [resultCalls] using this

/-- **Verbose reply** shape. -/
theorem verbose_reply (names : List String) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) (hn : names ≠ []) :
    Emits E.vfmt (resultCalls E M false names rows st version none)
      [.arr [.arr (names.map R.bulk), .arr (rows.map fun row => .arr (row.map (specVb E M))),
             .arr ((statLines M st version).map R.bulk)]] := by
  have hh := (emits_strList E names).array
  rw [List.length_map] at hh
  have hr := (emits_flatten1 E rows (rowCalls E M false)
      (fun row => R.arr (row.map (specVb E M)))
      (fun row _ => by
        have := (emits_flatten1 E row (encVb E M) (specVb E M)
          (fun v _ => verbose_emits E M v)).array
        rw [List.length_map] at this
        simpa [rowCalls] using this)).array
  rw [List.length_map] at hr
  have := (((hh.append _ hr).append _ (stats_emits E M st version))).array
  simpa [resultCalls, hn, flat_single] using this

/-- **#3757, no RETURN**: `[stats, schema]` with `SCHEMA_HASH h`. -/
theorem noreturn_schema_reply (compact : Bool) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) (sc : Schema) (client : Nat) :
    Emits E.vfmt (resultCalls E M compact [] rows st version (some (sc, client)))
      [.arr [.arr ((statLines M st version).map R.bulk), schemaR sc client]] := by
  have := ((stats_emits E M st version).append _ (schema_emits E sc client)).array
  simpa [resultCalls] using this

/-- **#3757, compact**: with `SCHEMA_HASH h` the compact reply is the three elements of
`Compact.encReply` followed by the schema element; without it, `compact_reply` (unchanged). -/
theorem compact_schema_reply (names : List String) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) (hn : names ≠ []) (sc : Schema) (client : Nat) :
    Emits E.vfmt (resultCalls E M true names rows st version (some (sc, client)))
      [.arr [.arr (names.map fun n => .arr [.int 1, .bulk n]),
             .arr ((rows.map (·.map proj)).map fun row => .arr (row.map (Compact.encV E))),
             .arr ((statLines M st version).map R.bulk), schemaR sc client]] := by
  have hh := (emits_flatten1 E names (fun n => [Call.arr 2, .ll 1, .str n])
      (fun n => R.arr [.int 1, .bulk n])
      (fun n _ => (emits_cons E (Emits.leaf_ll _ 1) (Emits.leaf_str _ n)).array)).array
  rw [List.length_map] at hh
  have hr := (emits_flatten1 E rows (rowCalls E M true)
      (fun row => R.arr (row.map (Compact.encV E ∘ proj)))
      (fun row _ => by
        have := (emits_flatten1 E row (fun v => Call.arr 2 :: encC E v)
          (fun v => Compact.encV E (proj v))
          (fun v _ => by
            have h := (compact_emits E v).array
            rw [encPair_len2] at h; exact h)).array
        rw [List.length_map] at this
        simpa [rowCalls, Function.comp_def] using this)).array
  rw [List.length_map] at hr
  have := ((((hh.append _ hr).append _ (stats_emits E M st version)).append _
    (schema_emits E sc client))).array
  simpa [resultCalls, hn, encReply, Function.comp_def, List.map_map] using this

/-- **#3757, verbose**: with `SCHEMA_HASH h`, `verbose_reply`'s three elements and then the
schema element. A property of `resultCalls`; since `a908d8a23` `reply_query` never reaches it
(`ReplyFormat::Verbose` has no schema, `query_verbose_reply`; `parse_ok_format`). -/
theorem verbose_schema_reply (names : List String) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) (hn : names ≠ []) (sc : Schema) (client : Nat) :
    Emits E.vfmt (resultCalls E M false names rows st version (some (sc, client)))
      [.arr [.arr (names.map R.bulk), .arr (rows.map fun row => .arr (row.map (specVb E M))),
             .arr ((statLines M st version).map R.bulk), schemaR sc client]] := by
  have hh := (emits_strList E names).array
  rw [List.length_map] at hh
  have hr := (emits_flatten1 E rows (rowCalls E M false)
      (fun row => R.arr (row.map (specVb E M)))
      (fun row _ => by
        have := (emits_flatten1 E row (encVb E M) (specVb E M)
          (fun v _ => verbose_emits E M v)).array
        rw [List.length_map] at this
        simpa [rowCalls] using this)).array
  rw [List.length_map] at hr
  have := ((((hh.append _ hr).append _ (stats_emits E M st version)).append _
    (schema_emits E sc client))).array
  simpa [resultCalls, hn, flat_single] using this

/-! ## `ReplyFormat` (#3757) -/

/-- `enum ReplyFormat`: `Verbose` (the default) or `Compact { schema }`, the client's
cached hash when it sent `SCHEMA_HASH h`. -/
inductive ReplyFormat where
  | verbose
  | compact (schema : Option Nat)

-- RUST src/reply.rs `reply_query` [PROVEN] Resp.queryCalls (ReplyFormat::Verbose = (false, None), Compact{schema} = (true, schema), #3757) over Resp.resultCalls: query_verbose_reply, query_verbose_noreturn (verbose never sends the schema element), query_compact_reply + Compact.decReply_enc, query_compact_schema_reply, query_schema_noreturn; resultCalls: compact_reply, verbose_reply, noreturn_reply, noreturn_schema_reply, compact_schema_reply, verbose_schema_reply; bytes_of_emits (RESP2 bytes)
/-- `reply_query(ctx, runtime, result, format)`: `Compact { schema }` is
`(true, schema)`, `Verbose` is `(false, None)`; `sc` is the graph version
the query ran on, which `reply_schema` reads. -/
def queryCalls (fmt : ReplyFormat) (sc : Schema) (names : List String)
    (rows : List (List (V F))) (st : Stats F) (version : Nat) : List (Call F) :=
  match fmt with
  | .verbose => resultCalls E M false names rows st version none
  | .compact schema => resultCalls E M true names rows st version (schema.map (sc, ·))

/-- **#3757**: a verbose reply never carries the schema element; it is exactly
`verbose_reply`'s three elements (or `noreturn_reply`'s `[stats]`). -/
theorem query_verbose_reply (sc : Schema) (names : List String) (rows : List (List (V F)))
    (st : Stats F) (version : Nat) (hn : names ≠ []) :
    Emits E.vfmt (queryCalls E M .verbose sc names rows st version)
      [.arr [.arr (names.map R.bulk), .arr (rows.map fun row => .arr (row.map (specVb E M))),
             .arr ((statLines M st version).map R.bulk)]] :=
  verbose_reply E M names rows st version hn

theorem query_verbose_noreturn (sc : Schema) (rows : List (List (V F))) (st : Stats F)
    (version : Nat) :
    Emits E.vfmt (queryCalls E M .verbose sc [] rows st version)
      [.arr [.arr ((statLines M st version).map R.bulk)]] :=
  noreturn_reply E M false rows st version

/-- `--compact` without `SCHEMA_HASH`: exactly `Compact.encReply`, as before #3757. -/
theorem query_compact_reply (sc : Schema) (names : List String) (rows : List (List (V F)))
    (st : Stats F) (version : Nat) (hn : names ≠ []) :
    Emits E.vfmt (queryCalls E M (.compact none) sc names rows st version)
      [encReply E names (rows.map (·.map proj)) (statLines M st version)] :=
  compact_reply E M names rows st version hn

/-- `--compact SCHEMA_HASH h`: `Compact.encReply`'s elements, then `reply_schema`'s. -/
theorem query_compact_schema_reply (sc : Schema) (client : Nat) (names : List String)
    (rows : List (List (V F))) (st : Stats F) (version : Nat) (hn : names ≠ []) :
    Emits E.vfmt (queryCalls E M (.compact (some client)) sc names rows st version)
      [.arr [.arr (names.map fun n => .arr [.int 1, .bulk n]),
             .arr ((rows.map (·.map proj)).map fun row => .arr (row.map (Compact.encV E))),
             .arr ((statLines M st version).map R.bulk), schemaR sc client]] :=
  compact_schema_reply E M names rows st version hn sc client

theorem query_schema_noreturn (fmt : ReplyFormat) (sc : Schema) (client : Nat)
    (rows : List (List (V F))) (st : Stats F) (version : Nat) (h : fmt = .compact (some client)) :
    Emits E.vfmt (queryCalls E M fmt sc [] rows st version)
      [.arr [.arr ((statLines M st version).map R.bulk), schemaR sc client]] := by
  subst h; exact noreturn_schema_reply E M true rows st version sc client

/-! ## Agreement with C's `%f` -/

/-- C's `%f` (glibc / Apple libc `printf`), as a hypothesis: it agrees with Rust's `{:.6}` on
every non-NaN value (finite values and `inf`/`-inf`), and prints NaN as `nan`. The second
field holds for a NaN with the sign bit clear; glibc prints `-nan` for one with it set. -/
structure CPf (M : Fmt F) where
  cf : F → String
  f6_agree : ∀ x, M.nan x = false → cf x = M.f6 x
  nan_text : ∀ x, M.nan x = true → cf x = "nan"

/-- C's top-level verbose point, `_ResultSet_VerboseReplyWithPoint`
(`resultset_replyverbose.c:239`). -/
def cPointStr (cf : F → String) (a o : F) : String :=
  "point({latitude:" ++ cf a ++ ", longitude:" ++ cf o ++ "})"

theorem wf_c (H : CPf M) (x : F) : wf M x = H.cf x := by
  unfold wf
  cases h : M.nan x
  · simp [H.f6_agree x h]
  · simp [H.nan_text x h]

theorem fmtS_float_c (H : CPf M) (x : F) : fmtS M (.float x) = H.cf x := by
  simp [fmtS, wf_c M H]

theorem fmtList_floats_c (H : CPf M) (xs : List F) :
    fmtList M (xs.map V.float) = xs.map H.cf := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [fmtList, fmtS_float_c M H, ih]

/-- **A list of floats prints as C prints it**, NaN included (`RETURN [0.0/0.0]` → `[nan]`). -/
theorem fmtS_floats_c (H : CPf M) (xs : List F) :
    fmtS M (.list (xs.map V.float)) = "[" ++ joinSep (xs.map H.cf) ++ "]" := by
  simp [fmtS, fmtList_floats_c M H]

/-- **A vector prints as C prints it**, NaN included. -/
theorem fmtS_vec_c (H : CPf M) (xs : List F) :
    fmtS M (.vec xs) = "<" ++ joinSep (xs.map H.cf) ++ ">" := by
  have : xs.map (wf M) = xs.map H.cf := List.map_congr_left (fun x _ => wf_c M H x)
  simp [fmtS, this]

/-- **The top-level verbose point is C's text.** Point coordinates are finite
(`Point::validate`, `value.rs`), hence not NaN. -/
theorem pointStr_c (H : CPf M) (a o : F) (ha : M.nan a = false) (ho : M.nan o = false) :
    pointStr M a o = cPointStr H.cf a o := by
  simp [pointStr, cPointStr, H.f6_agree a ha, H.f6_agree o ho]

/-- The verbose reply of a top-level point is the bulk string C sends. -/
theorem verbose_point_c (E : Env F) (H : CPf M) (a o : F) (ha : M.nan a = false)
    (ho : M.nan o = false) : specVb E M (.point a o) = .bulk (cPointStr H.cf a o) := by
  simp [specVb, pointStr_c M H a o ha ho]

/-! ### History: the bare `{:.6}` NaN spelling -/

/-- And on main the same NaN prints as C does. -/
theorem fixed3043_nan_in_list (x : F) (hn : M.nan x = true) :
    fmtS M (.list [.float x]) = "[nan]" := by
  simp [fmtS, fmtList, joinSep, wf, hn]

end RedisLayer.Resp
