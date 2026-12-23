import FalkorOpsApply.Ctors
/-
# MERGE reads a value-only slot as its node (gap closed 2026-10-20; #3368)

`Merge.lean` treats the merged variable as a clause-level constant (`Clause.var`) and the
pattern hash as the property key alone, so the row the MERGE receives never influenced the
outcome. Two details of `MergeOp` at fb3d516d0 were outside the model:

* the row is a dense value vector plus a bound bitset (row.rs); a slot whose column is
  "value-present-but-unbound" (batch.rs `push_row`, :763-778 `finish`) is rebuilt by
  `to_owned_row` (batch.rs) as stored-but-unbound (`insert_by_id` then
  `unbind_by_id`, row.rs);
* `compute_merge_pattern_hash` asked `vars.get_by_id(node.alias.id)` (merge.rs), which reads
  the stored value whatever the bound bit says (row.rs). A present value — any value,
  not only a node — replaced the label and property tokens. On a
  no-match row `do_create_fallback` (merge.rs) looks that hash up in the query-wide
  `merge_pattern_cache` and, on a hit, re-inserts the cached `(var id, value)` pairs
  (merge.rs) — the ids of whichever MERGE created the entry.

Since #4072 (PR #4377) the hash never reads a pattern node's slot (`Ctors.nodeToks`: labels and
properties only; the planner's `filter_visited` drops nodes an earlier clause bound), so
`rustKey` *is* the fixed key (`rustKey_eq_fixKey`) and both properties below hold for the Rust
key (`rustKey_from_bound_node`, `rust_binds_own_node`), whatever slot an aggregation leaves.

The match sub-plan itself is not affected: the binder knows the variable is new, so it plans
a label scan that writes the slot and never reads it (live: `OPTIONAL MATCH (c:C {id: …})`
returns null in the same position, #3368). `MergeOp::next`'s all-bound shortcut
(merge.rs) uses `is_bound_by_id` and is only reached when matches exist.

Where did a value-only slot at a MERGE variable's id come from?  Before #3579, ops_aggregate's
Aggregate `next` (property `EmitsOnlyScope`, now proved there: `fixed3579_3368_merge_slot_free`,
`fixed3579_3369_merge_slot_free`): a keyless `count(*)` over a 2-variable scope left its
accumulator, unbound but present, at slot 2; `WITH c0, count(*) AS c1` over `c0, r1, b` left
it at slot 3. Since #3579 no such slot reaches a MERGE; the key theorems below hold for any row.

Properties a fix should prove: `KeyFromBoundNodeOnly` (MERGE takes a pattern variable as given
only when the row binds it to a node) and `MergeBindsOwnNode` (after MERGE the variable is bound
to a node with the pattern's label and properties). `fixKey_from_bound_node` and
`fixed_binds_own_node` prove the target is reachable.
-/
namespace MergeSlot

open Ctors

/-! ## Values, rows, cells -/

/-- The values in the repros. `map k` is the row map `{id: 'k'}`, `str k` the string `'k'`. -/
inductive MV where
  | null
  | int (n : Int)
  | list (l : List Int)
  | str (k : Nat)
  | map (k : Nat)
  | node (id : Nat)
  deriving DecidableEq, Repr

/-- `Row`: dense values (`Null`-padded) + bound bits (row.rs). -/
structure Row where
  vals : List MV
  bnd : List Bool
  deriving DecidableEq, Repr

def Row.empty : Row := ⟨[], []⟩

/-- `get_by_id` (row.rs): the stored value, bound or not; `none` only out of range. -/
def Row.get (r : Row) (i : Nat) : Option MV := r.vals[i]?

/-- `is_bound_by_id`. -/
def Row.isBound (r : Row) (i : Nat) : Bool := (r.bnd[i]?).getD false

def pad {β : Type} (l : List β) (n : Nat) (d : β) : List β := l ++ List.replicate (n - l.length) d

/-- `insert_by_id` (row.rs): grow with `Null`, store, set the bound bit. -/
def Row.insert (r : Row) (i : Nat) (v : MV) : Row :=
  ⟨(pad r.vals (i + 1) .null).set i v, (pad r.bnd (i + 1) false).set i true⟩

/-- `unbind_by_id` (row.rs): clear the bit, keep the value. -/
def Row.unbind (r : Row) (i : Nat) : Row := ⟨r.vals, r.bnd.set i false⟩

/-- One column of a batch row: `Column::Unbound`, a bound value, or a `value_only` value. -/
inductive Cell where
  | unbound
  | bound (v : MV)
  | valueOnly (v : MV)

/-- `Row::push_slot` (row.rs:`push_slot`): append one slot holding `v`, with the bound bit `b`. -/
def Row.pushSlot (r : Row) (v : MV) (b : Bool) : Row := ⟨r.vals ++ [v], r.bnd ++ [b]⟩

/-- `BatchRow::to_owned_row` (batch.rs, since #3059): one slot per column, in order. An
`Unbound` column stays in scope as an unbound `Null` (trailing ones included); a bound column is a
bound value; a `value_only` column keeps its value with the bound bit cleared. -/
def Row.ofCellsGo : List Cell → Row → Row
  | [], r => r
  | .unbound :: cs, r => Row.ofCellsGo cs (r.pushSlot .null false)
  | .bound v :: cs, r => Row.ofCellsGo cs (r.pushSlot v true)
  | .valueOnly v :: cs, r => Row.ofCellsGo cs (r.pushSlot v false)

def Row.ofCells (cs : List Cell) : Row := Row.ofCellsGo cs Row.empty

/-- The value a cell stores: an `Unbound` column stores `Null`. -/
def Cell.val : Cell → MV
  | .unbound => .null
  | .bound v => v
  | .valueOnly v => v

/-- The bound bit of a cell: only a bound column binds. -/
def Cell.isB : Cell → Bool
  | .bound _ => true
  | _ => false

theorem ofCellsGo_cols (cs : List Cell) : ∀ r : Row,
    (Row.ofCellsGo cs r).vals = r.vals ++ cs.map Cell.val ∧
    (Row.ofCellsGo cs r).bnd = r.bnd ++ cs.map Cell.isB := by
  induction cs with
  | nil => intro r; simp [Row.ofCellsGo]
  | cons c cs ih =>
    intro r
    cases c <;> simp [Row.ofCellsGo, Row.pushSlot, Cell.val, Cell.isB, (ih _).1, (ih _).2]

/-- **PROVEN** (`BatchRow::to_owned_row`, batch.rs): the owned row has exactly one slot per
column of the batch row, each holding the cell's value (`Null` for an `Unbound` column) with the
bound bit set only for a bound column. A `value_only` column keeps its value unbound; trailing
`Unbound` columns stay in scope (`get` is `some Null`, not out of range; #3059). -/
theorem ofCells_vals (cs : List Cell) : (Row.ofCells cs).vals = cs.map Cell.val := by
  have := (ofCellsGo_cols cs Row.empty).1
  simpa [Row.ofCells, Row.empty] using this

theorem ofCells_bnd (cs : List Cell) : (Row.ofCells cs).bnd = cs.map Cell.isB := by
  have := (ofCellsGo_cols cs Row.empty).2
  simpa [Row.ofCells, Row.empty] using this

-- RUST graph/src/runtime/batch.rs `<BatchRow as RowView>::to_owned_row` [PROVEN] MergeSlot.ofCells_slot, ofCells_vals/bnd/length, ofCells_trailing_unbound (one slot per column: Unbound -> unbound Null, bound -> bound value, value_only -> value with bit cleared; #3059)
theorem ofCells_slot (cs : List Cell) (i : Nat) (h : i < cs.length) :
    (Row.ofCells cs).get i = some (cs[i]).val ∧ (Row.ofCells cs).isBound i = (cs[i]).isB := by
  simp [Row.get, Row.isBound, ofCells_vals, ofCells_bnd, List.getElem?_map, h]

theorem ofCells_length (cs : List Cell) : (Row.ofCells cs).vals.length = cs.length := by
  simp [ofCells_vals]

/-- A trailing `Unbound` column is in scope as an unbound `Null`. -/
theorem ofCells_trailing_unbound (v : MV) :
    (Row.ofCells [.bound v, .unbound]).get 1 = some .null ∧
    (Row.ofCells [.bound v, .unbound]).isBound 1 = false := by
  simpa [Cell.val, Cell.isB] using ofCells_slot [.bound v, .unbound] 1 (by simp)

/-- What `push_row` makes of slot `i` for the next operator / the reply (batch.rs):
bound ⇒ the value; unbound but non-null ⇒ the value (`value_only`); otherwise absent. -/
def Row.read (r : Row) (i : Nat) : Option MV :=
  match r.get i with
  | some v => if r.isBound i || v != .null then some v else none
  | none => none

theorem pad_length {β : Type} (l : List β) (n : Nat) (d : β) : n ≤ (pad l n d).length := by
  simp [pad]; omega

theorem Row.get_insert_self (r : Row) (i : Nat) (v : MV) : (r.insert i v).get i = some v := by
  have := pad_length r.vals (i + 1) .null
  simp only [Row.insert, Row.get]
  rw [List.getElem?_set_self (by omega)]

theorem Row.isBound_insert_self (r : Row) (i : Nat) (v : MV) : (r.insert i v).isBound i = true := by
  have := pad_length r.bnd (i + 1) false
  simp only [Row.insert, Row.isBound]
  rw [List.getElem?_set_self (by omega)]; rfl

/-! ## Graph, clause, hash key -/

structure GNode where
  id : Nat
  label : Nat
  attr : MV
  deriving DecidableEq, Repr

abbrev Graph := List GNode

/-- `MERGE (var:label {id: <slot src>.id})`. -/
structure MClause where
  var : Nat
  label : Nat
  src : Nat
  /-- plan index of this MERGE operator (`MergeOp::idx`): the cache key's first half since #3050 -/
  op : Nat

/-- `{id: r.id}` evaluated on the row (`r` = the map at slot `src`). -/
def MClause.attr (cl : MClause) (r : Row) : MV :=
  match r.get cl.src with
  | some (.map k) => .str k
  | _ => .null

/-- The property map as `nodeToks` sees it (`none` = Null). -/
def attrsOf (cl : MClause) (r : Row) : Unit → Except String (List (String × Option MV)) :=
  fun _ => match cl.attr r with
    | .null => .ok [("id", none)]
    | v => .ok [("id", some v)]

def nodeOf (cl : MClause) : PNode Nat Unit := ⟨cl.var, [cl.label], ()⟩

abbrev Key := Except String (List (Tok MV Nat Unit))

/-- `compute_merge_pattern_hash` (merge.rs, since #4377): `get_by_id` is passed, but a pattern
node's slot is never read. -/
def rustKey (cl : MClause) (r : Row) : Key :=
  mergeHashInput (T := Unit) r.get (attrsOf cl r) [nodeOf cl] []

/-- The fix the model proposed before #4377: a slot counts only when the row binds it to a node. -/
def boundNodeGet (r : Row) (i : Nat) : Option MV :=
  if r.isBound i then
    match r.get i with
    | some (.node id) => some (.node id)
    | _ => none
  else none

def fixKey (cl : MClause) (r : Row) : Key :=
  mergeHashInput (T := Unit) (boundNodeGet r) (attrsOf cl r) [nodeOf cl] []

/-- The pattern-variable value a key was built from, if any (`Tok.val` = "taken as given"). -/
def keyVal : Key → Option MV
  | .ok [.val v] => some v
  | _ => none

/-! ## One MERGE row -/

/-- The key with property-map *names* dropped (every map here has the single key `id`), so
that key equality reduces in the kernel (String equality does not). -/
inductive KTok where
  | val (v : MV)
  | label (l : Nat)
  | attrs (vs : List (Option MV))
  | types
  | pos (i : Nat)
  | ep (o : Option MV)
  deriving DecidableEq

def KTok.ofTok : Tok MV Nat Unit → KTok
  | .val v => .val v
  | .label l => .label l
  | .attrs m => .attrs (m.map Prod.snd)
  | .types _ => .types
  | .pos i => .pos i
  | .ep o => .ep o

def norm : Key → Option (List KTok)
  | .ok ts => some (ts.map KTok.ofTok)
  | .error _ => none

/-- `merge_pattern_cache`: hash ↦ cached `(var id, value)` pairs (hash = the token stream). -/
abbrev Cache := List ((Nat × Key) × List (Nat × MV))

def lookup (c : Cache) (k : Nat × Key) : Option (List (Nat × MV)) :=
  (c.find? (fun e => decide (e.1.1 = k.1 ∧ norm e.1.2 = norm k.2))).map Prod.snd

structure St where
  g : Graph
  next : Nat
  cache : Cache

/-- The match sub-plan: label scan + `{id: …}` filter; the new variable's slot is not read. -/
def matchK (g : Graph) (cl : MClause) (r : Row) : List GNode :=
  g.filter (fun n => n.label == cl.label && n.attr == cl.attr r)

/-- One input row of `MergeOp::next` without SET (merge.rs): matches ⇒ one output per
match with the variable bound; none ⇒ `do_create_fallback` (merge.rs). -/
def mergeRowK (key : MClause → Row → Key) (cl : MClause) (st : St) (r : Row) :
    Except String (St × List Row) :=
  match matchK st.g cl r with
  | m :: ms => .ok (st, (m :: ms).map (fun m => r.insert cl.var (.node m.id)))
  | [] =>
    match key cl r with
    | .error e => .error e
    | .ok _ =>
      match lookup st.cache (cl.op, key cl r) with
      | some pairs => .ok (st, [pairs.foldl (fun r p => r.insert p.1 p.2) r])     -- 122-135
      | none =>                                                                     -- 136-177
        let n : GNode := ⟨st.next, cl.label, cl.attr r⟩
        .ok (⟨st.g ++ [n], st.next + 1, ((cl.op, key cl r), [(cl.var, .node st.next)]) :: st.cache⟩,
             [r.insert cl.var (.node st.next)])

/-- A clause over a stream of rows (each row one batch: the repros have one row per MERGE). -/
def mergeRows (key : MClause → Row → Key) (cl : MClause) :
    St → List Row → Except String (St × List Row)
  | st, [] => .ok (st, [])
  | st, r :: rs => match mergeRowK key cl st r with
    | .error e => .error e
    | .ok (st', o) => match mergeRows key cl st' rs with
      | .error e => .error e
      | .ok (st'', os) => .ok (st'', o ++ os)

/-! ## The properties -/

/-- **MERGE takes a pattern variable as given only if the row binds it to a node.** Whenever the
pattern key is built from the variable's value (rather than its labels and properties), the
row has the variable's bound bit set and the value is a node. -/
def KeyFromBoundNodeOnly (key : MClause → Row → Key) (cl : MClause) (r : Row) : Prop :=
  ∀ v, keyVal (key cl r) = some v → r.isBound cl.var = true ∧ ∃ id, v = .node id

/-- **After MERGE the variable is bound to its own node.** For a row that does not bind the
pattern variable, every output row binds it to a node of the resulting graph that carries the
pattern's label and properties. -/
def MergeBindsOwnNode (key : MClause → Row → Key) (cl : MClause) (st : St) (r : Row) : Prop :=
  ∀ st' outs, mergeRowK key cl st r = .ok (st', outs) →
    ∀ o ∈ outs, o.isBound cl.var = true ∧
      ∃ n ∈ st'.g, o.get cl.var = some (.node n.id) ∧ n.label = cl.label ∧ n.attr = cl.attr r

/-! ## The fix reaches both properties -/

theorem fixKey_unbound (cl : MClause) (r : Row) (_h : r.isBound cl.var = false) :
    fixKey cl r = mergeHashInput (T := Unit) (fun _ => none) (attrsOf cl r) [nodeOf cl] [] := by
  simp [fixKey, mergeHashInput, concatM]

/-- The key is never built from the variable's value: it is the label and the property map. -/
theorem fixKey_no_val (cl : MClause) (r : Row) : keyVal (fixKey cl r) = none := by
  simp only [fixKey, mergeHashInput, concatM, nodeToks, nodeOf, attrsOf]
  split <;> simp [bind, Except.bind, pure, Except.pure, firstNull, keyVal]

theorem fixKey_from_bound_node (cl : MClause) (r : Row) : KeyFromBoundNodeOnly fixKey cl r := by
  intro v hv
  rw [fixKey_no_val] at hv
  cases hv

/-- The cache entries a fixed MERGE can hit for this clause's label point at one of this
clause's nodes (true of a per-clause cache, C's `unique_entities`). -/
def CacheOK (cl : MClause) (st : St) : Prop :=
  ∀ r k pairs, k = fixKey cl r → r.isBound cl.var = false → lookup st.cache (cl.op, k) = some pairs →
    ∃ n ∈ st.g, pairs = [(cl.var, .node n.id)] ∧ n.label = cl.label ∧ n.attr = cl.attr r

theorem mem_matchK {g : Graph} {cl : MClause} {r : Row} {n : GNode} (h : n ∈ matchK g cl r) :
    n ∈ g ∧ n.label = cl.label ∧ n.attr = cl.attr r := by
  simp [matchK] at h; exact ⟨h.1, h.2.1, h.2.2⟩

/-- **The fixed MERGE satisfies `MergeBindsOwnNode`** on every row that does not bind the
variable, given a consistent cache. -/
theorem fixed_binds_own_node (cl : MClause) (st : St) (r : Row) (hu : r.isBound cl.var = false)
    (hc : CacheOK cl st) : MergeBindsOwnNode fixKey cl st r := by
  intro st' outs h o ho
  unfold mergeRowK at h
  split at h
  · rename_i m ms hm
    simp only [Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [List.mem_map] at ho
    obtain ⟨n, hn, rfl⟩ := ho
    have := mem_matchK (hm ▸ hn)
    exact ⟨Row.isBound_insert_self _ _ _, n, this.1, Row.get_insert_self _ _ _, this.2⟩
  · split at h
    · cases h
    · split at h
      · rename_i pairs hl
        simp only [Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨n, hn, rfl, hl1, hl2⟩ := hc r _ pairs rfl hu hl
        simp only [List.mem_singleton] at ho; subst ho
        exact ⟨Row.isBound_insert_self _ _ _, n, hn, Row.get_insert_self _ _ _, hl1, hl2⟩
      · simp only [Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        simp only [List.mem_singleton] at ho; subst ho
        exact ⟨Row.isBound_insert_self _ _ _, ⟨st.next, cl.label, cl.attr r⟩, by simp,
          Row.get_insert_self _ _ _, rfl, rfl⟩

/-! ## The Rust key since #4377 -/

/-- The Rust key equals the fixed key: neither reads the pattern node's slot. -/
theorem rustKey_eq_fixKey (cl : MClause) (r : Row) : rustKey cl r = fixKey cl r := by
  simp [rustKey, fixKey, mergeHashInput, concatM]

theorem rustKey_from_bound_node (cl : MClause) (r : Row) : KeyFromBoundNodeOnly rustKey cl r := by
  intro v hv
  rw [rustKey_eq_fixKey] at hv
  exact fixKey_from_bound_node cl r v hv

theorem rust_binds_own_node (cl : MClause) (st : St) (r : Row) (hu : r.isBound cl.var = false)
    (hc : CacheOK cl st) : MergeBindsOwnNode rustKey cl st r := by
  have : rustKey = fixKey := funext fun cl => funext fun r => rustKey_eq_fixKey cl r
  rw [this]; exact fixed_binds_own_node cl st r hu hc

end MergeSlot
