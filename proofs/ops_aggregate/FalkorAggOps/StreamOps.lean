/-
Filter, IncludePending and ProcedureCall (graph/src/runtime/ops/filter.rs,
include_pending.rs, procedure_call.rs).
-/
namespace FalkorAggOps.StreamOps

/-! ## Filter -/

structure FilterSt (C T : Type) where
  child : C
  tree : T

-- RUST graph/src/runtime/ops/filter.rs `FilterOp::new` [PROVEN] StreamOps.FilterSt.new: filterNew_spec
def FilterSt.new {C T : Type} (c : C) (t : T) : FilterSt C T := ⟨c, t⟩
theorem filterNew_spec {C T : Type} (c : C) (t : T) : (FilterSt.new c t).child = c ∧ (FilterSt.new c t).tree = t :=
  ⟨rfl, rfl⟩

/-- The evaluated predicate column: a boolean mask with a null bitmap, or per-row values. -/
inductive PV where
  | t | f | null | other (name : String)

inductive Verdict where
  | bools (mask nulls : List Bool)
  | values (vs : List PV)

-- RUST graph/src/runtime/ops/filter.rs `FilterOp::eval` [PROVEN] StreamOps.filterEval: filterEval_bools, filter_mem, filterEval_empty, filterEval_type_error
/-- filter.rs over the active rows: keep `true` rows, drop `false`/`null`, error on the
first non-boolean value; `none` = nothing passes (the caller pulls the next batch). -/
def filterEval (rows : List Nat) (v : Verdict) : Except String (Option (List Nat)) :=
  if rows.isEmpty then .ok none else
  let passing : Except String (List Nat) := match v with
    | .bools mask nulls =>
      .ok ((rows.zipIdx).filterMap fun (r, i) => if mask.getD i false && !nulls.getD i false then some r else none)
    | .values vs =>
      (rows.zipIdx).foldlM (fun acc (r, i) => match vs.getD i .null with
        | .t => .ok (acc ++ [r])
        | .f | .null => .ok acc
        | .other n => .error s!"Type mismatch: expected Boolean but was {n}") []
  passing.map fun p => if p.isEmpty then none else some p

theorem filterEval_bools (rows : List Nat) (mask nulls : List Bool) (h : rows ≠ []) :
    filterEval rows (.bools mask nulls) =
      .ok (let p := (rows.zipIdx).filterMap fun (r, i) => if mask.getD i false && !nulls.getD i false then some r else none
           if p.isEmpty then none else some p) := by
  cases rows with
  | nil => exact absurd rfl h
  | cons r rs => simp [filterEval, Except.map]

/-- A row passes iff its verdict is `true` and not null (the boolean lane), and the passing
rows keep their order. -/
theorem filter_mem (rows : List Nat) (mask nulls : List Bool) (r : Nat) :
    r ∈ (rows.zipIdx).filterMap (fun (p : Nat × Nat) => if mask.getD p.2 false && !nulls.getD p.2 false then some p.1 else none) ↔
      ∃ i, rows[i]? = some r ∧ mask.getD i false = true ∧ nulls.getD i false = false := by
  simp only [List.mem_filterMap, Option.ite_none_right_eq_some, Option.some.injEq, Prod.exists,
    List.mk_mem_zipIdx_iff_getElem?, Bool.and_eq_true, Bool.not_eq_true']
  constructor
  · rintro ⟨a, i, h1, ⟨h2, h3⟩, rfl⟩; exact ⟨i, h1, h2, h3⟩
  · rintro ⟨i, h1, h2, h3⟩; exact ⟨r, i, h1, ⟨h2, h3⟩, rfl⟩

theorem filterEval_empty (v : Verdict) : filterEval [] v = .ok none := rfl

/-- A non-boolean value on the per-row lane is a type error (C: same message). -/
theorem filterEval_type_error (r : Nat) (n : String) :
    filterEval [r] (.values [.other n]) = .error s!"Type mismatch: expected Boolean but was {n}" := by
  simp [filterEval, List.zipIdx, Except.map, bind, Except.bind]

-- RUST graph/src/runtime/ops/filter.rs `<FilterOp as Iterator>::next` [PROVEN] StreamOps.filterNext: filterNext_skips
/-- filter.rs: skip batches where nothing passes; errors propagate. -/
def filterNext {B : Type} (eval : B → Except String (Option B)) : List (Except String B) → Option (Except String B) × List (Except String B)
  | [] => (none, [])
  | .error e :: rest => (some (.error e), rest)
  | .ok b :: rest => match eval b with
    | .ok (some r) => (some (.ok r), rest)
    | .ok none => filterNext eval rest
    | .error e => (some (.error e), rest)

theorem filterNext_skips {B : Type} (eval : B → Except String (Option B)) (b : B) (rest : List (Except String B))
    (h : eval b = .ok none) : filterNext eval (.ok b :: rest) = filterNext eval rest := by
  simp [filterNext, h]

/-! ## IncludePending -/

structure IpSt (N R : Type) where
  alias : Nat
  pendingExtra : Option (List N)
  deleted : Option (List N)
  removed : Option (List N)
  /-- `extra_nodes` (#3467): the nodes Phase 2 emits, skipped in Phase 1. -/
  extra : List N
  childExhausted : Bool
  argRows : List R
  cur : Option N
  argIdx : Nat

-- RUST graph/src/runtime/ops/include_pending.rs `IncludePendingOp::new` [PROVEN] StreamOps.IpSt.new: ipNew_spec
def IpSt.new {N R : Type} (alias : Nat) : IpSt N R := ⟨alias, none, none, none, [], false, [], none, 0⟩

theorem ipNew_spec {N R : Type} (a : Nat) :
    (IpSt.new a : IpSt N R).deleted = none ∧ (IpSt.new a : IpSt N R).argRows = [] ∧
    (IpSt.new a : IpSt N R).childExhausted = false ∧ (IpSt.new a : IpSt N R).cur = none := ⟨rfl, rfl, rfl, rfl⟩

-- RUST graph/src/runtime/ops/include_pending.rs `IncludePendingOp::capture_argument` [PROVEN] StreamOps.captureArg: captureArg_spec
/-- include_pending.rs: snapshot the argument batch's active rows. -/
def captureArg {N R : Type} (s : IpSt N R) (rows : List R) : IpSt N R := { s with argRows := rows }

theorem captureArg_spec {N R : Type} (s : IpSt N R) (rows : List R) : (captureArg s rows).argRows = rows := rfl

-- RUST graph/src/runtime/ops/include_pending.rs `IncludePendingOp::init_pending_state` [PROVEN] StreamOps.initPending: initPending_spec (#3467: the pending nodes go into the skip-set `extra`); #3751: the pending nodes now also include the committed nodes whose watched attribute was updated (`updatedNodes`): IncludePendingExact.initPending_extra_reads, pendingWith_nothing, includePendingMain_exact / includePendingMain_exact_empty / includePendingMain_exact_any (exact for every pattern, empty included: AllNodeScan under MERGE (n); includePendingMain_empty states what main emits unconditionally; with get_pending_nodes_with_labels modelled in IncludePendingExact.pendingFirst; #3453 fixed by #3467)
/-- include_pending.rs: deleted / label-removed snapshots; the nodes carrying ALL the pattern's
labels after the pending changes and gaining one (`get_pending_nodes_with_labels`, #3467) go into the
skip-set `extra_nodes` — none when some label does not exist yet. `pending_extra` is built later
(`endChild`). -/
def initPending {N R : Type} [DecidableEq N] (s : IpSt N R) (labels : List String) (labelId : String → Option Nat)
    (deleted : List N) (removedFor : List Nat → List N) (pendingWith : List Nat → List N) : IpSt N R :=
  let ids := labels.filterMap labelId
  { s with deleted := some deleted, removed := some (removedFor ids),
           extra := if ids.length = labels.length then pendingWith ids else [] }

/-- include_pending.rs: the child is exhausted; the skip-set becomes the emission queue
(`std::mem::take`). -/
def endChild {N R : Type} (s : IpSt N R) : IpSt N R :=
  { s with childExhausted := true, pendingExtra := some s.extra, extra := [] }

theorem endChild_spec {N R : Type} (s : IpSt N R) :
    (endChild s).pendingExtra = some s.extra ∧ (endChild s).extra = [] ∧ (endChild s).childExhausted = true :=
  ⟨rfl, rfl, rfl⟩

theorem initPending_spec {N R : Type} [DecidableEq N] (s : IpSt N R) (ls : List String) (lid : String → Option Nat)
    (d : List N) (rf : List Nat → List N) (pw : List Nat → List N) (l : String) (hl : l ∈ ls) (hu : lid l = none) :
    (initPending s ls lid d rf pw).extra = [] := by
  simp only [initPending]
  have : (ls.filterMap lid).length < ls.length := by
    induction ls with
    | nil => simp at hl
    | cons x xs ih =>
      rcases List.mem_cons.mp hl with rfl | hx
      · simp only [List.filterMap_cons, hu, List.length_cons]
        have := List.length_filterMap_le lid xs; omega
      · cases hx' : lid x
        · simp only [List.filterMap_cons, hx', List.length_cons]
          have := List.length_filterMap_le lid xs; omega
        · simp only [List.filterMap_cons, hx', List.length_cons]; have := ih hx; omega
  simp [Nat.ne_of_lt this]

-- RUST graph/src/runtime/ops/include_pending.rs `IncludePendingOp::emit_pending_batch` [PROVEN] StreamOps.pendingRows: includePending_spec
/-- include_pending.rs: each pending node crossed with every argument row (one empty row
when there is no argument), the node bound at the alias; `BATCH_SIZE` chunks, resuming. -/
def pendingRows {N R : Type} (bind : R → N → R) (empty : R) (args : List R) (nodes : List N) : List R :=
  nodes.flatMap fun n => (if args.isEmpty then [empty] else args).map fun r => bind r n

-- RUST graph/src/runtime/ops/include_pending.rs `<IncludePendingOp as Iterator>::next` [PROVEN] StreamOps.childRows (skips deleted, label-removed and `extra` nodes) + endChild (skip-set becomes the emission queue) + pendingRows: includePending_spec, endChild_spec; the PROVEN claim is these per-phase theorems; composed Phase1+Phase2: includePendingMain_exact / _exact_empty / _exact_any (every live node whose effective labels contain the pattern, once; any pattern) is additionally conditional on the same undischarged Pending hypotheses (see init_pending_state) and covers an uncorrelated scan only
/-- include_pending.rs: child rows whose node is deleted, lost the label this query, or is one of the
nodes Phase 2 emits itself (`extra`, #3467) are dropped; then the pending nodes follow. -/
def childRows {N R : Type} [DecidableEq N] (nodeOf : R → Option N) (deleted removed extra : List N) (rows : List R) : List R :=
  rows.filter fun r => match nodeOf r with
    | some n => !(deleted.contains n || removed.contains n || extra.contains n)
    | none => false

theorem includePending_spec {N R : Type} [DecidableEq N] (nodeOf : R → Option N) (bind : R → N → R) (empty : R)
    (deleted removed extra : List N) (rows args : List R) (nodes : List N) (r : R) :
    (r ∈ childRows nodeOf deleted removed extra rows ↔
      r ∈ rows ∧ ∃ n, nodeOf r = some n ∧ n ∉ deleted ∧ n ∉ removed ∧ n ∉ extra) ∧
    (pendingRows bind empty args nodes).length = nodes.length * (max args.length 1) := by
  constructor
  · simp only [childRows, List.mem_filter]
    constructor
    · rintro ⟨h1, h2⟩
      cases hn : nodeOf r with
      | none => rw [hn] at h2; cases h2
      | some n => rw [hn] at h2; simp at h2; exact ⟨h1, n, rfl, h2.1.1, h2.1.2, h2.2⟩
    · rintro ⟨h1, n, hn, hd, hr, he⟩; refine ⟨h1, ?_⟩; rw [hn]; simp [hd, hr, he]
  · simp only [pendingRows, List.length_flatMap, List.length_map]
    have hs : ∀ (l : List N) (c : Nat), (l.map fun _ => c).sum = l.length * c := by
      intro l c; induction l with
      | nil => simp
      | cons x xs ih => simp [ih, Nat.succ_mul]; omega
    rw [hs]
    cases args <;> simp

/-! ## ProcedureCall -/

/-- procedure_call.rs: refuse a write procedure in a read-only query; each yielded name
reads the procedure column of the same name (else its yield position); the yield mask has a bit
per source position below 32. -/
structure PcCfg where
  outVars : List Nat
  srcPos : List Nat
  mask : Nat

def srcPosOf (schema : List String) (yields : List (Nat × Option String)) : List Nat :=
  (yields.zipIdx).map fun ((_, name), pos) => (name.bind fun n => schema.idxOf? n).getD pos

def maskOf (pos : List Nat) : Nat := pos.foldl (fun m p => if p < 32 then m ||| (1 <<< p) else m) 0

-- RUST graph/src/runtime/ops/procedure_call.rs `ProcedureCallOp::new` [PROVEN] StreamOps.pcNew: pcNew_spec (RO refusal, outVars, srcPos length), srcPos_named, srcPos_fallback (unnamed yield / name not a column -> yield position, #3303), maskOf_lt (mask fits u32)
def pcNew (rtWrite fnWrite : Bool) (schema : List String) (yields : List (Nat × Option String)) : Except String PcCfg :=
  if !rtWrite && fnWrite then .error "graph.RO_QUERY is to be executed only on read-only queries"
  else .ok ⟨yields.map (·.1), srcPosOf schema yields, maskOf (srcPosOf schema yields)⟩

theorem pcNew_spec (w fw : Bool) (schema : List String) (ys : List (Nat × Option String)) :
    (w = false → fw = true → pcNew w fw schema ys = .error "graph.RO_QUERY is to be executed only on read-only queries") ∧
    (∀ c, pcNew w fw schema ys = .ok c → c.outVars = ys.map (·.1) ∧ c.srcPos.length = ys.length) := by
  refine ⟨fun h1 h2 => by simp [pcNew, h1, h2], fun c hc => ?_⟩
  unfold pcNew at hc
  split at hc
  · cases hc
  · cases hc; simp [srcPosOf]

theorem srcPos_named (schema : List String) (ys : List (Nat × Option String)) (i : Nat) (hi : i < ys.length)
    (n : String) (k : Nat) (hn : (ys[i]).2 = some n) (hk : schema.idxOf? n = some k) :
    (srcPosOf schema ys)[i]'(by simp [srcPosOf]; exact hi) = k := by
  simp [srcPosOf, hn, hk]

/-- A yield with no name (an unnamed pattern entity has none since #3303: `output.name()` is
`None`) or a name that is not a procedure column reads the column at its yield position. -/
theorem srcPos_fallback (schema : List String) (ys : List (Nat × Option String)) (i : Nat) (hi : i < ys.length)
    (h : ((ys[i]).2.bind fun n => schema.idxOf? n) = none) :
    (srcPosOf schema ys)[i]'(by simp [srcPosOf]; exact hi) = i := by
  simp [srcPosOf, List.getElem_zipIdx, h]

theorem maskOf_lt_aux (pos : List Nat) (m : Nat) (hm : m < 2 ^ 32) :
    pos.foldl (fun m p => if p < 32 then m ||| (1 <<< p) else m) m < 2 ^ 32 := by
  induction pos generalizing m with
  | nil => simpa using hm
  | cons p ps ih =>
    simp only [List.foldl_cons]
    apply ih
    by_cases hp : p < 32
    · simp only [hp, ite_true]
      apply Nat.or_lt_two_pow hm
      rw [Nat.shiftLeft_eq, Nat.one_mul]
      exact Nat.pow_lt_pow_right (by decide) hp
    · simpa [hp] using hm

/-- The yield mask fits `yield_mask: u32`: positions at or above 32 contribute no bit (no
overflowing shift). -/
theorem maskOf_lt (pos : List Nat) : maskOf pos < 2 ^ 32 :=
  maskOf_lt_aux pos 0 (by decide)

/-- procedure_call.rs -/
structure PcSt where
  pendingRow : Option Nat
  pendingIdx : Nat
  childPos : Nat
  childExhausted : Bool
  hasChildBatch : Bool

-- RUST graph/src/runtime/ops/procedure_call.rs `ProcedureCallOp::reset_state` [PROVEN] StreamOps.pcReset: pcReset_spec
def pcReset (_ : PcSt) : PcSt := ⟨none, 0, 0, false, false⟩
theorem pcReset_spec (s : PcSt) : pcReset s = ⟨none, 0, 0, false, false⟩ := rfl

-- RUST graph/src/runtime/ops/procedure_call.rs `ProcedureCallOp::remap_procedure_batch` [PROVEN] StreamOps.remap: remap_spec
/-- procedure_call.rs: each output var gets the procedure column at its source position
(a missing/unbound column becomes all-`Null`); the selection is kept. -/
def remap {V : Type} (cols : List (Option (List V))) (len : Nat) (nul : V) (outVars srcPos : List Nat) :
    List (Nat × List V) :=
  (outVars.zip srcPos).map fun (v, p) => (v, ((cols[p]?).bind id).getD (List.replicate len nul))

theorem remap_spec {V : Type} (cols : List (Option (List V))) (len : Nat) (nul : V) (ov sp : List Nat)
    (k : Nat) (hk : k < ov.length) (hk' : k < sp.length) :
    (remap cols len nul ov sp)[k]'(by simp [remap]; omega) =
      (ov[k], ((cols[sp[k]]?).bind id).getD (List.replicate len nul)) := by
  simp [remap]

-- RUST graph/src/runtime/ops/procedure_call.rs `ProcedureCallOp::emit_pending_rows` [PROVEN] StreamOps.pcRows: pcRows_ok
-- RUST graph/src/runtime/ops/procedure_call.rs `<ProcedureCallOp as Iterator>::next` [PROVEN] StreamOps.pcRows: pcRows_ok
/-- procedure_call.rs: every input row (in order) is followed by one output
row per procedure result row, merged over the input row. -/
def pcRows {R P O : Type} (call : R → Except String (List P)) (merge : R → P → O) : List R → Except String (List O)
  | [] => .ok []
  | r :: rs => do
    let ps ← call r
    let rest ← pcRows call merge rs
    pure (ps.map (merge r) ++ rest)

theorem pcRows_ok {R P O : Type} (call : R → Except String (List P)) (merge : R → P → O) (f : R → List P)
    (hf : ∀ r, call r = .ok (f r)) (rs : List R) :
    pcRows call merge rs = .ok (rs.flatMap fun r => (f r).map (merge r)) := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [pcRows, hf, ih, bind, Except.bind, pure, Except.pure]

-- RUST graph/src/runtime/ops/procedure_call.rs `ProcedureCallOp::next_input_row` [PROVEN] StreamOps.nextInput: nextInput_ok
/-- procedure_call.rs: walk the active rows of the current child batch, then pull the
next child batch; a child error is returned; exhaustion is sticky. -/
def nextInput {B : Type} (active : B → List Nat) : List (Except String B) → List (Except String Nat)
  | [] => []
  | .error e :: _ => [.error e]
  | .ok b :: bs => (active b).map .ok ++ nextInput active bs

theorem nextInput_ok {B : Type} (active : B → List Nat) (bs : List B) :
    nextInput active (bs.map .ok) = (bs.flatMap active).map .ok := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp [nextInput, ih]

end FalkorAggOps.StreamOps
