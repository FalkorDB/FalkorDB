/-
# Range-index utilization: `utilize_index` + the index engine it pushes into

A plan is modelled as a membership test on nodes (`Plan.sel`): each scan yields every node
at most once, so a plan's result multiset is `g.nodes.filter sel`, and two plans agree iff
their `sel` agree on every node of the graph.

| here | there |
| --- | --- |
| `P`, `V`                   | `runtime::value::Value` restricted to Bool / Int / String / temporal / list-of-scalars (strings as `Nat` codes; Float, Point, Map not modelled) |
| `eq3`, `ord3`, `Op.holds`  | Cypher three-valued `=`/`<`/… as a WHERE predicate (`runtime/value.rs` compare_value, `eval.rs`) — the reference semantics |
| `Fld`, `enc`, `arrEnc`     | `Document::set`, `index/mod.rs` (Bool→0/1, Int NUMERIC; temporal not indexed; String→TAG; list→`:numeric:arr`/`:string:arr`) |
| `Q`                        | `IndexQuery<Value>` after evaluation, `index/indexer.rs` |
| `valueToNumeric`           | `Index::value_to_numeric`, `index/mod.rs` |
| `lossy`                    | `Index::int_loses_f64_precision`, `index/mod.rs` |
| `build`/`buildAll`/`buildSome` | the exact-answer contract of a served query, shaped like the (removed) RediSearch `build_query_node`; the native column's own contract is `native_index` (`null_mut` ↦ `none`) |
| `idxSel`                   | the rows a served query returns (`Graph::query_index_nodes`, `graph/graph.rs`) |
| `isIndexable`, `canUtilize`| `NodeByIndexScanOp::can_utilize_index`, `runtime/ops/node_by_index_scan.rs` |
| `evalIQ`                   | `NodeByIndexScanOp::evaluate_index_query`, `node_by_index_scan.rs` (InList → one `InList` of the scalar items) |
| `T`, `R`, `A`, `F`         | `ExprIR` filter trees: terms, IN right-hand sides, atoms, AND/OR roots |
| `hasT`/`hasR`              | `subtree_has_property_of`, `utilize_index.rs` |
| `firstP`/`firstR`          | `extract_attribute_from_subtree` (BFS first `Property`), `utilize_index.rs` |
| `nonIdxT`/`nonIdxA`        | `is_non_indexable_subexpr`, `utilize_index.rs` |
| `needsPost`                | `needs_post_filter`, `utilize_index.rs` |
| `buildOp`                  | `build_op_query`, `utilize_index.rs` |
| `trySingle`                | `try_single_filter_scan` + `try_in_filter_scan` (+ `bare_property_of`) + `extract_attribute_and_expression_from_filter`, `utilize_index.rs` |
| `mergeRange`               | `merge_range_queries`, `utilize_index.rs` |
| `tryPushdown`              | `try_filter_pushdown`, `utilize_index.rs` |
| `canSeek`                  | `can_seek_index`, `utilize_index.rs` |
| `seekLabel`                | `seek_index_label`, `utilize_index.rs` |
| `utilize`                  | `apply_filter_pushdown` + `try_index_rewrite`, `utilize_index.rs` |
| `inListItems`              | the `IndexQuery::InList` arm of `NodeByIndexScanOp::evaluate_index_query`, `node_by_index_scan.rs` |
| `qraises`, `qvalues`, `qholds` | `IndexQuery::{raises, holds_values, holds}` (`index/mod.rs`), what `Runtime::node_holds` / `relationship_holds` (`runtime.rs`) keep |
| `boolKey`, `mayFalse`, `qkeys`, `confirmHit` | `shares_bool_key`, `may_return_false_hits`, `keys`, `confirms_hit` (`index/mod.rs`) |
| `hitSel`                   | the served rows filtered by `node_hit_confirmed` / `relationship_hit_confirmed` (`runtime.rs`) when `may_return_false_hits` |
| `Plan.idxScan` sel         | `NodeByIndexScanOp::next` / `EdgeByIndexScanOp::next`: the index's rows (`hitSel`), or (when `can_utilize_index` refuses) the label scan keeping the entities the query holds on (`node_holds`), then the extra labels |
-/
namespace OptimizerScan.Index

/-! ## Values and the reference (Cypher) semantics -/

inductive P | b (x : Bool) | i (x : Int) | s (x : Nat)
  deriving DecidableEq, Repr

inductive V | null | b (x : Bool) | i (x : Int) | s (x : Nat) | date (ts : Int) | arr (xs : List P)
  deriving DecidableEq, Repr

def P.toV : P → V
  | .b x => .b x
  | .i x => .i x
  | .s x => .s x

inductive Op | eq | lt | le | gt | ge
  deriving DecidableEq, Repr

def Op.flip : Op → Op
  | .eq => .eq | .lt => .gt | .le => .ge | .gt => .lt | .ge => .le

def ordI (x y : Int) : Ordering := if x < y then .lt else if x = y then .eq else .gt

def bI (x : Bool) : Int := if x then 1 else 0

def ord3 : V → V → Option Ordering
  | .i x, .i y => some (ordI x y)
  | .s x, .s y => some (ordI x y)
  | .b x, .b y => some (ordI (bI x) (bI y))
  | .date x, .date y => some (ordI x y)
  | _, _ => none

def eq3 : V → V → Option Bool
  | .null, _ => none
  | _, .null => none
  | a, b => some (a == b)

/-- `a op b` as a WHERE predicate: only `true` keeps the row. -/
def Op.holds : Op → V → V → Bool
  | .eq, a, b => eq3 a b == some true
  | .lt, a, b => ord3 a b == some .lt
  | .le, a, b => ord3 a b == some .lt || ord3 a b == some .eq
  | .gt, a, b => ord3 a b == some .gt
  | .ge, a, b => ord3 a b == some .gt || ord3 a b == some .eq

theorem ordI_swap (x y : Int) : ordI y x = (ordI x y).swap := by
  unfold ordI
  by_cases h1 : x < y <;> by_cases h2 : y < x <;> by_cases h3 : x = y <;>
    simp [h1, h2, h3, Ordering.swap] <;> omega

theorem ord3_swap (a b : V) : ord3 b a = (ord3 a b).map Ordering.swap := by
  cases a <;> cases b <;> first | rfl | exact congrArg some (ordI_swap _ _)

theorem beq_symm (a b : V) : (a == b) = (b == a) := by
  rw [Bool.eq_iff_iff]; simp only [beq_iff_eq]; exact ⟨fun e => e.symm, fun e => e.symm⟩

theorem eq3_swap (a b : V) : eq3 b a = eq3 a b := by
  cases a <;> cases b <;> first | rfl | exact congrArg some (beq_symm _ _)

/-- **PROVEN**: the operator flip used when the property is on the right
(`utilize_index.rs`) is sound: `b op a ↔ a (flip op) b`. -/
theorem flip_correct (op : Op) (a b : V) : op.holds b a = op.flip.holds a b := by
  cases op <;> simp only [Op.holds, Op.flip, ord3_swap a b, eq3_swap a b] <;>
    cases h : ord3 a b <;> (try rename_i o; cases o) <;> simp [Ordering.swap]

/-- A node: labels and properties. -/
structure Node where
  labels : List Nat
  prop : Nat → V

/-! ## The index engine -/

inductive Fld | num (x : Int) | tag (x : Nat)
  deriving DecidableEq, Repr

def encP : P → Fld
  | .b x => .num (bI x)
  | .i x => .num x
  | .s x => .tag x

/-- `Document::set` (`index/mod.rs`). Since #3076 (e20300436) temporal values are not
    indexed (`index/mod.rs`; before, they went in as NUMERIC timestamps — `IndexCex` C2). -/
def enc : V → Option Fld
  | .b x => some (.num (bI x))
  | .i x => some (.num x)
  | .s x => some (.tag x)
  | .date _ => none
  | .null => none
  | .arr _ => none

def arrEnc : V → List Fld
  | .arr xs => xs.map encP
  | _ => []

/-- Evaluated index queries (`IndexQuery<Value>`). -/
inductive Q
  | eq (k : Nat) (v : V)
  | range (k : Nat) (lo hi : Option V) (il ih : Bool)
  | contains (k : Nat) (v : V)
  | inList (k : Nat) (vs : List V)   -- `IndexQuery::InList`: one attribute, scalar members
  | and (qs : List Q)
  | or (qs : List Q)
  deriving Repr

def valueToNumeric : V → Option Int
  | .i x => some x
  | .b x => some (bI x)
  | _ => none

/-- `int_loses_f64_precision`: `unsigned_abs & 0xFFF0_0000_0000_0000 != 0` (#4198: `i64::MIN`
included). -/
def lossy (x : Int) : Bool := (x.natAbs &&& 0xFFF0000000000000) != 0

def geB (x c : Int) (incl : Bool) : Bool := if incl then decide (c ≤ x) else decide (c < x)
def leB (x c : Int) (incl : Bool) : Bool := if incl then decide (x ≤ c) else decide (x < c)

/-- A range bound as an optional string (`some none` = open bound, `none` = not a string). -/
def strB : Option V → Option (Option Nat)
  | none => some none
  | some (.s x) => some (some x)
  | some _ => none

def numB : Option V → Option (Option Int)
  | none => some none
  | some v => (valueToNumeric v).map some

def isStrB : Option V → Bool
  | some (.s _) => true
  | _ => false

def within (x : Int) (lo hi : Option Int) (il ih : Bool) : Bool :=
  (match lo with | none => true | some c => geB x c il) &&
  (match hi with | none => true | some c => leB x c ih)

/-- The `Equal` arm of `build_query_node`. -/
def buildEq (F : List Nat) (k : Nat) (v : V) : Option (Node → Bool) :=
  if k ∈ F then
    match valueToNumeric v, v with
    | some d, _ => some (fun n => enc (n.prop k) == some (.num d))
    | none, .s x => some (fun n => enc (n.prop k) == some (.tag x))
    | none, _ => none
  else none

attribute [simp] buildEq

mutual
/-- `Index::build_query_node` (`index/mod.rs`); `none` is a null query node. -/
def build (F : List Nat) : Q → Option (Node → Bool)
  | .eq k v => buildEq F k v
  | .range k lo hi il ih =>
    if k ∈ F then
      if isStrB lo || isStrB hi then
        match strB lo, strB hi with
        | some lo', some hi' =>
          -- `build_string_range_node`: equal bounds with an exclusive side select nothing
          -- (`index/mod.rs`); both inclusive become an exact token match
          -- (`index/mod.rs`).
          some (fun n =>
            if lo'.isSome ∧ lo' = hi' then (il && ih) && enc (n.prop k) == some (.tag (lo'.getD 0))
            else match enc (n.prop k) with
              | some (.tag x) => within x (lo'.map Int.ofNat) (hi'.map Int.ofNat) il ih
              | _ => false)
        | _, _ => none
      else
        match numB lo, numB hi with
        | some lo', some hi' =>
          some (fun n => match enc (n.prop k) with
            | some (.num x) => within x lo' hi' il ih
            | _ => false)
        | _, _ => none
    else none
  | .contains k v =>
    if k ∈ F then
      match v with
      | .b x => some (fun n => (arrEnc (n.prop k)).contains (.num (bI x)))
      | .i x => some (fun n => (arrEnc (n.prop k)).contains (.num x))
      | .s x => some (fun n => (arrEnc (n.prop k)).contains (.tag x))
      | _ => none
    else none
  | .inList k vs =>
    -- the `InList` arm (`index/mod.rs`): a union of `Equal` children, null ones skipped
    some (fun n => (vs.filterMap (buildEq F k)).any (· n))
  | .and qs => (buildAll F qs).map (fun fs n => fs.all (· n))
  | .or qs => some (fun n => (buildSome F qs).any (· n))

/-- AND: one null child nulls the whole intersection (`index/mod.rs`). -/
def buildAll (F : List Nat) : List Q → Option (List (Node → Bool))
  | [] => some []
  | q :: qs => match build F q, buildAll F qs with
    | some f, some fs => some (f :: fs)
    | _, _ => none

/-- OR: null children are silently skipped (`index/mod.rs`). -/
def buildSome (F : List Nat) : List Q → List (Node → Bool)
  | [] => []
  | q :: qs => match build F q with
    | some f => f :: buildSome F qs
    | none => buildSome F qs
end

theorem buildSome_map_eq (F : List Nat) (k : Nat) (vs : List V) :
    buildSome F (vs.map (Q.eq k)) = vs.filterMap (buildEq F k) := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    simp only [List.map_cons, buildSome, build, List.filterMap_cons]
    cases buildEq F k v <;> simp [ih]

/-- **#2383**: the `InList` arm builds exactly the union of `Equal`s that the pre-#2383
runtime handed over as an `Or`: `build_query_node` is unchanged in meaning. -/
theorem build_inList_eq_or (F : List Nat) (k : Nat) (vs : List V) :
    build F (.inList k vs) = build F (.or (vs.map (Q.eq k))) := by
  simp only [build, buildSome_map_eq]

/-- The index on label `L` (its field list `idx L`), queried with `q`. -/
def bsel (F : List Nat) (q : Q) (n : Node) : Bool :=
  match build F q with
  | some f => f n
  | none => false

def idxSel (idx : Nat → List Nat) (L : Nat) (q : Q) (n : Node) : Bool :=
  L ∈ n.labels && bsel (idx L) q n

def isIndexable : V → Bool
  | .i x => !lossy x
  | .b _ | .s _ => true
  | .null => true
  | .date _ => false
  | .arr _ => false

mutual
/-- `can_utilize_index` (`node_by_index_scan.rs`). -/
def canUtilize : Q → Bool
  | .eq _ v => isIndexable v
  | .range _ lo hi _ _ => (lo.map isIndexable).getD true && (hi.map isIndexable).getD true
  | .contains _ v => match v with | .b _ | .i _ | .s _ => true | _ => false
  | .inList _ vs => !vs.isEmpty && vs.all isIndexable   -- node_by_index_scan.rs (#2383)
  | .and qs => !qs.isEmpty && canAll qs
  | .or qs => !qs.isEmpty && canAll qs
def canAll : List Q → Bool
  | [] => true
  | q :: qs => canUtilize q && canAll qs
end

/-- **#2383**: `can_utilize_index` decides an `InList` on the same terms as the `Or` of
`Equal`s it replaced (the Rust test `in_list_reaches_the_index_on_the_same_terms_as_an_or_of_its_members`). -/
theorem canUtilize_inList_eq_or (k : Nat) (vs : List V) :
    canUtilize (.inList k vs) = canUtilize (.or (vs.map (Q.eq k))) := by
  have : ∀ vs : List V, canAll (vs.map (Q.eq k)) = vs.all isIndexable := by
    intro vs; induction vs with
    | nil => rfl
    | cons v vs ih => simp [canAll, canUtilize, ih]
  simp [canUtilize, this]

/-! ## Filter expressions -/

inductive T
  | prop (k : Nat)              -- `n.k` on the scanned node
  | lit (v : V)                 -- a literal (after the planner's constant folding)
  | param (v : V)               -- `$p` (`ExprIR::Parameter`)
  | var (v : V)                 -- a variable bound by another operator
  | abs (t : T)                 -- a FuncInvocation (`abs(...)`, …)
  | add (a b : T)               -- `ExprIR::Add` (not a FuncInvocation!)
  deriving Repr

inductive R | list (ts : List T) | term (t : T)
  deriving Repr

inductive A
  | cmp (op : Op) (l r : T)
  | inn (l : T) (r : R)
  | opq (id : Nat)              -- any conjunct the pass cannot index (e.g. `n.k > 0` on an unindexed key)
  /-- an `OR` conjunct of an `AND` (`ExprIR::Or`), which the AND branch may serve from the index
  since #4101 (`served_disjunction`); everywhere else it is a conjunct the pass cannot index -/
  | disj (as : List A)
  deriving Repr

inductive F | atom (a : A) | and (as : List A) | or (as : List A)
  deriving Repr

def evalT (n : Node) : T → V
  | .prop k => n.prop k
  | .lit v => v
  | .param v | .var v => v
  | .abs t => match evalT n t with
    | .i x => .i x.natAbs
    | _ => .null
  | .add a b => match evalT n a, evalT n b with
    | .i x, .i y => .i (x + y)
    | _, _ => .null

def inList (x : V) (ys : List V) : Bool := ys.any (fun y => eq3 x y == some true)

mutual
def evalA (opq : Nat → Node → Bool) (n : Node) : A → Bool
  | .cmp op l r => op.holds (evalT n l) (evalT n r)
  | .inn l (.list ts) => inList (evalT n l) (ts.map (evalT n))
  | .inn l (.term t) => match evalT n t with
    | .arr xs => inList (evalT n l) (xs.map P.toV)
    | _ => false
  | .opq i => opq i n
  | .disj as => evalAs opq n as
/-- The disjuncts of an `OR` conjunct. -/
def evalAs (opq : Nat → Node → Bool) (n : Node) : List A → Bool
  | [] => false
  | a :: as => evalA opq n a || evalAs opq n as
end

theorem evalAs_eq (opq : Nat → Node → Bool) (n : Node) (as : List A) :
    evalAs opq n as = as.any (evalA opq n) := by
  induction as with
  | nil => rfl
  | cons a as ih => simp [evalAs, ih]

theorem evalA_disj (opq : Nat → Node → Bool) (n : Node) (as : List A) :
    evalA opq n (.disj as) = as.any (evalA opq n) := by
  simp [evalA, evalAs_eq]

def evalF (opq : Nat → Node → Bool) (n : Node) : F → Bool
  | .atom a => evalA opq n a
  | .and as => as.all (evalA opq n)
  | .or as => as.any (evalA opq n)

/-! ## The pass -/

def hasT : T → Bool
  | .prop _ => true
  | .lit _ | .param _ | .var _ => false
  | .abs t => hasT t
  | .add a b => hasT a || hasT b

def hasR : R → Bool
  | .list ts => ts.any hasT
  | .term t => hasT t

/-- First `Property` of the subtree (the Rust walk is BFS; this is leftmost-DFS, which
agrees on every subtree with at most one property per depth — all shapes used below). -/
def firstP : T → Option Nat
  | .prop k => some k
  | .lit _ | .param _ | .var _ => none
  | .abs t => firstP t
  | .add a b => (firstP a).orElse (fun _ => firstP b)

def firstR : R → Option Nat
  | .list ts => ts.findSome? firstP
  | .term t => firstP t

def litFlag : V → Bool
  | .i x => lossy x
  | .arr _ => true            -- a list literal is an `ExprIR::List` node
  | _ => false                -- note: a folded `date(...)` constant is NOT flagged

def nonIdxT : T → Bool
  | .prop _ => false
  | .lit v => litFlag v
  | .param _ | .var _ => true
  | .abs _ => true
  | .add a b => nonIdxT a || nonIdxT b

def nonIdxR : R → Bool
  | .list _ => true
  | .term t => nonIdxT t

mutual
/-- `needs_post_filter` walks the whole conjunct, an `OR` conjunct's disjuncts included. -/
def nonIdxA : A → Bool
  | .cmp _ l r => nonIdxT l || nonIdxT r
  | .inn l r => nonIdxT l || nonIdxR r
  | .opq _ => false
  | .disj as => nonIdxAs as
def nonIdxAs : List A → Bool
  | [] => false
  | a :: as => nonIdxA a || nonIdxAs as
end

theorem nonIdxAs_eq (as : List A) : nonIdxAs as = as.any nonIdxA := by
  induction as with
  | nil => rfl
  | cons a as ih => simp [nonIdxAs, ih]

theorem nonIdxA_disj (as : List A) : nonIdxA (.disj as) = as.any nonIdxA := by
  simp [nonIdxA, nonIdxAs_eq]

def scalarLit : T → Bool
  | .lit (.i x) => !lossy x
  | .lit (.b _) | .lit (.s _) => true
  | _ => false

/-- The scalar-literal whitelist and the structural walk of `needs_post_filter`
(`utilize_index.rs`): the part after the `OR` array-probe check. Since #4198 a bare `$param`
right-hand side is whitelisted too (`rhs_is_param_list`): the scan checks its members at run time. -/
def needsPostBase : F → Bool
  | .atom (.inn (.prop _) (.list ts)) =>
    if !ts.isEmpty && ts.all scalarLit then false else true
  | .atom (.inn (.prop _) (.term (.param _))) => false
  | .atom a => nonIdxA a
  | .and as => as.any nonIdxA
  | .or as => as.any nonIdxA

/-- An `OR` node in the atom: only a disjunction conjunct (an atom is otherwise `Or`-free). -/
def orA : A → Bool
  | .disj _ => true
  | _ => false

mutual
/-- An `In` node whose right side holds a `Property` (an array probe `x IN n.prop`), anywhere in
the atom, an `OR` conjunct's disjuncts included. -/
def probeA : A → Bool
  | .inn _ r => hasR r
  | .disj as => probeAs as
  | _ => false
def probeAs : List A → Bool
  | [] => false
  | a :: as => probeA a || probeAs as
end

theorem probeAs_eq (as : List A) : probeAs as = as.any probeA := by
  induction as with
  | nil => rfl
  | cons a as ih => simp [probeAs, ih]

/-- `has_or && an In node with a Property under its right child`: an `OR` holding an array probe
can be declined by the index and its fallback scan accepts a scalar `n.prop` as "holds nothing",
so the filter has to stay to raise the List type error (#3751). -/
def orProbe : F → Bool
  | .atom a => orA a && probeA a
  | .and as => as.any orA && as.any probeA
  | .or as => as.any probeA

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::needs_post_filter` [PROVEN] Index.needsPost = orProbe || needsPostBase (#3751: an OR holding an array probe `x IN n.prop` keeps the Filter): needsPost_false (unflagged ⇒ base walk unflagged: used by utilize_sound, ¬keep ⇒ canUtilize), needsPost_or_ac, tryPushdown_or_ac_keeps_filter (W9-scan-1 fixed); #4198 `n.k IN $param` whitelisted: needsPost_param, needsPost_var (a variable keeps its Filter), utilize_param_sound (exact for any parameter, with the hit confirmation hitSel), param_needs_confirm; IndexCex C4 (computed constant; fixed)
/-- `needs_post_filter` (`utilize_index.rs`). -/
def needsPost (f : F) : Bool := orProbe f || needsPostBase f

theorem needsPost_false {f : F} (h : needsPost f = false) : needsPostBase f = false := by
  simp only [needsPost, Bool.or_eq_false_iff] at h; exact h.2

/-- Unevaluated index queries (`IndexQuery<QueryExpr<Variable>>`). -/
inductive IQ
  | eq (k : Nat) (t : T)
  | range (k : Nat) (lo hi : Option T) (il ih : Bool)
  | inList (k : Nat) (r : R)
  | contains (k : Nat) (t : T)
  | and (qs : List IQ)
  | or (qs : List IQ)
  deriving Repr

/-- `build_op_query` (`utilize_index.rs`). -/
def buildOp (op : Op) (k : Nat) (c : T) : IQ :=
  match op with
  | .eq => .eq k c
  | .gt => .range k (some c) none false false
  | .ge => .range k (some c) none true false
  | .lt => .range k none (some c) false false
  | .le => .range k none (some c) false true

def findLabel (idx : Nat → List Nat) (ls : List Nat) (k : Nat) : Option Nat :=
  ls.find? (fun L => k ∈ idx L)

def nestedList : R → Bool
  | .list ts => ts.any (fun t => match t with | .lit (.arr _) => true | _ => false)
  | .term _ => false

def anyPropR : R → Bool := hasR

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::extract_attribute_and_expression_from_filter` [PROVEN] Index.trySingle cmp arm; trySingle_spec
-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::try_in_filter_scan` [PROVEN] Index.trySingle inn arm (bare `n.k` side via bare_property_of, #3068); sel_inList, trySingle_spec, trySingle_inn_bare; IndexCex C7/C7'/C8 (fixed by #3068: now agree)
-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::try_single_filter_scan` [PROVEN] Index.trySingle; trySingle_spec
-- RUST graph/src/planner/optimizer/utilize_index.rs `bare_property_of` [PROVEN] Index.trySingle inn arm (`match l with .prop k` / `match r with .term (.prop k)`; Paren unwrapping abstracted: the model has no Paren); trySingle_inn_bare; IndexCex C7/C7'/C8 agree
/-- `try_single_filter_scan` / `try_in_filter_scan` (`utilize_index.rs`). Since #3068 the
`IN` arm needs the index side to be the bare property (`bare_property_of`). -/
def trySingle (idx : Nat → List Nat) (ls : List Nat) : A → Option (Nat × IQ)
  | .inn l r =>
    match hasT l, hasR r with
    | true, false => match l with
      | .prop k => do
        let L ← findLabel idx ls k
        if nestedList r || anyPropR r then none else some (L, .inList k r)
      | _ => none                -- `bare_property_of`: the side must be `n.k` itself
    | false, true => match r with
      | .term (.prop k) => do
        let L ← findLabel idx ls k
        some (L, .contains k l)
      | _ => none
    | _, _ => none
  | .cmp op l r =>
    match hasT l, hasT r with
    | true, false => do
      let k ← firstP l
      let L ← findLabel idx ls k
      match l with
      | .prop k' => some (L, buildOp op k' r)
      | _ => none
    | false, true => do
      let k ← firstP r
      let L ← findLabel idx ls k
      match r with
      | .prop k' => some (L, buildOp op.flip k' l)
      | _ => none
    | _, _ => none
  | .opq _ => none
  | .disj _ => none              -- an `OR` is not a comparison

/-- `merge_range_queries` (`utilize_index.rs`). -/
def mergeRange : IQ → IQ → IQ
  | .range k lo hi il ih, .range k' lo' hi' il' ih' =>
    if k = k' then
      if (lo.isSome && lo'.isSome) || (hi.isSome && hi'.isSome) then
        .and [.range k lo hi il ih, .range k' lo' hi' il' ih']
      else
        let (l, i) := if lo.isSome then (lo, il) else (lo', il')
        let (h, j) := if hi.isSome then (hi, ih) else (hi', ih')
        .range k l h i j
    else .and [.range k lo hi il ih, .range k' lo' hi' il' ih']
  | a, b => .and [a, b]

/-- Fold one pushed conjunct into the running query: the first one fixes the label, later
ones are merged into it on that label (`utilize_index.rs`). -/
def mergeInto (m : Option (Nat × IQ)) (L : Nat) (q : IQ) : Option (Nat × IQ) :=
  match m with
  | none => some (L, q)
  | some (L0, q0) => some (L0, mergeRange q0 q)

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::is_array_contains` [PROVEN] Index.isArrayContains: isArrayContains_good, isArrayContains_ac (IndexArray), tp_atom, pushAnd
/-- `value IN n.prop` (array-contains): the index may answer it with false positives, so its
filter is always kept (`is_array_contains`, `utilize_index.rs`). -/
def isArrayContains : A → Bool
  | .inn l r => !hasT l && hasR r
  | _ => false

/-- The OR branch: every disjunct must convert, and (since #4101) all on one label, the
first disjunct's (`utilize_index.rs`, `Some(first) if *first != label => return None`). -/
def pushOr (idx : Nat → List Nat) (ls : List Nat) : List A → Option (Option Nat × List IQ)
  | [] => some (none, [])
  | a :: as => match trySingle idx ls a, pushOr idx ls as with
    | some (L, q), some (lab, qs) =>
      if lab.all (· == L) then some (some L, q :: qs) else none
    | _, _ => none

/-- The attribute an index query branch reads (`served_disjunction`'s `attribute`). -/
def iqKey : IQ → Option Nat
  | .eq k _ | .range k _ _ _ _ | .inList k _ | .contains k _ => some k
  | .and _ | .or _ => none

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::served_disjunction` [PROVEN] Index.servedDisj (#4101: none if a disjunct is array-contains; the OR's index query when every branch reads one attribute): IndexPipeline.servedDisj_spec (on L, selects exactly the disjunction, not a range, usable unless an IN), conjScan_spec; examples after tryPushdown_or_one_label (two attributes, another label, array-contains: not served)
/-- `served_disjunction` (`utilize_index.rs`, #4101): the index query for an `OR` conjunct of an
AND, `try_filter_pushdown` of the OR itself, only when no disjunct is an array-contains and every
disjunct's query reads one attribute. -/
def servedDisj (idx : Nat → List Nat) (ls : List Nat) (bs : List A) : Option (Nat × IQ) :=
  if bs.any isArrayContains then none else
  match pushOr idx ls bs with
  | some (some L, q :: qs) =>
    match iqKey q with
    | some k => if (q :: qs).all (fun q' => iqKey q' == some k) then some (L, .or (q :: qs)) else none
    | none => none
  | _ => none

def isDisj : A → Bool
  | .disj _ => true
  | _ => false

/-- The scan one conjunct of an AND contributes, given the query merged so far: an `OR`
conjunct joins only the label already chosen (`utilize_index.rs`, `.filter(|(label, _)| ..)`). -/
def conjScan (idx : Nat → List Nat) (ls : List Nat) (m : Option (Nat × IQ)) : A → Option (Nat × IQ)
  | .disj bs =>
    match servedDisj idx ls bs with
    | some (L, q) =>
      if (match m with | none => true | some (L0, _) => L0 == L) then some (L, q) else none
    | none => none
  | a => trySingle idx ls a

/-- The AND branch of `try_filter_pushdown` (`utilize_index.rs`), over the conjuncts tagged with
their position. A pushed array-contains conjunct also stays among the leftovers, as it does on
its own. -/
def pushAnd (idx : Nat → List Nat) (ls : List Nat) :
    List (Nat × A) → Option (Nat × IQ) → List (Nat × A) → Option (Nat × IQ) × List (Nat × A)
  | [], m, rem => (m, rem)
  | (i, a) :: as, m, rem =>
    match conjScan idx ls m a with
    | some (L, q) =>
      pushAnd idx ls as (mergeInto m L q) (if isArrayContains a then rem ++ [(i, a)] else rem)
    | none => pushAnd idx ls as m (rem ++ [(i, a)])

/-- `.enumerate()`. -/
def tagged : Nat → List A → List (Nat × A)
  | _, [] => []
  | i, a :: as => (i, a) :: tagged (i + 1) as

/-- `sort_by_key(|(_, c)| matches!(c, Or))`, a stable sort: the `OR` conjuncts last. -/
def orsLast (ps : List (Nat × A)) : List (Nat × A) :=
  ps.filter (fun p => !isDisj p.2) ++ ps.filter (fun p => isDisj p.2)

def insPos (p : Nat × A) : List (Nat × A) → List (Nat × A)
  | [] => [p]
  | q :: qs => if p.1 ≤ q.1 then p :: q :: qs else q :: insPos p qs

/-- `remaining.sort_by_key(|(position, _)| *position)` (positions are distinct). -/
def sortPos : List (Nat × A) → List (Nat × A)
  | [] => []
  | p :: ps => insPos p (sortPos ps)

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::try_filter_pushdown` [PROVEN] Index.tryPushdown/pushAnd/pushOr/conjScan (#4101: AND conjuncts tagged with positions, ORs last, an OR conjunct served via servedDisj on the label already chosen, leftovers back in position order; an OR over two labels is not served); pushAnd_spec, pushOr_spec, conjScan_spec, utilize_sound (goodF admits OR conjuncts of covered atoms in an AND), tryPushdown_or_one_label (fixes C6) (an array-contains conjunct keeps its filter since #3736: C10 now states agreement); IndexArray.utilize_sound_ac for array-contains conjuncts (#3736); IndexHolds.tryPushdown_holds (IndexPipeline) with pushAnd_holds, pushOr_holds, servedDisj_holds, conjScan_holds, trySingle_holds, holds_merge: whatever is pushed is accepted by `IndexQuery::holds` on every node the filter accepts, so the declined-scan fallback never loses a row
/-- `try_filter_pushdown` (`utilize_index.rs`). -/
def tryPushdown (idx : Nat → List Nat) (ls : List Nat) : F → Option (Nat × IQ × List A)
  | .and as =>
    match pushAnd idx ls (orsLast (tagged 0 as)) none [] with
    | (some (L, q), rem) => some (L, q, (sortPos rem).map Prod.snd)
    | (none, _) => none
  | .or as =>
    match pushOr idx ls as with
    | some (some L, qs) => some (L, .or qs, [])
    | _ => none
  | .atom a =>
    match trySingle idx ls a with
    | some (L, q) => some (L, q, if isArrayContains a then [a] else [])
    | none => none

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::can_seek_index` [PROVEN] Index.canSeek; canSeek_iff (true exactly when tryPushdown is some: the rewrite utilize applies)
/-- `can_seek_index` (`utilize_index.rs`, #3889): `try_filter_pushdown(..).is_some()`. -/
def canSeek (idx : Nat → List Nat) (ls : List Nat) (f : F) : Bool := (tryPushdown idx ls f).isSome

/-- **PROVEN**: `can_seek_index` holds exactly when `try_filter_pushdown` yields a rewrite. -/
theorem canSeek_iff (idx : Nat → List Nat) (ls : List Nat) (f : F) :
    canSeek idx ls f = true ↔ ∃ r, tryPushdown idx ls f = some r := by
  unfold canSeek; cases tryPushdown idx ls f <;> simp

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::seek_index_label` [PROVEN] Index.seekLabel: seekLabel_sound (the label it reports is the one tryPushdown serves the filter from), seekLabel_canSeek, seekLabel_or_needs_one_label (an OR over two labels has none)
/-- `seek_index_label` (`utilize_index.rs`, #3889): the label `try_filter_pushdown`
serves `f` from; for an OR, every disjunct's label, which must all be the same
(`labels.next()??`: an empty OR has none). -/
def seekLabel (idx : Nat → List Nat) (ls : List Nat) : F → Option Nat
  | .or as =>
    match as.map (fun a => (tryPushdown idx ls (.atom a)).map (·.1)) with
    | [] => none
    | first :: rest =>
      match first with
      | some L => if rest.all (· == some L) then some L else none
      | none => none
  | f => (tryPushdown idx ls f).map (·.1)

private theorem tp_atom_label {idx : Nat → List Nat} {ls : List Nat} {a : A} {L : Nat}
    (h : (tryPushdown idx ls (.atom a)).map (·.1) = some L) :
    ∃ q, trySingle idx ls a = some (L, q) := by
  simp only [tryPushdown] at h
  cases hs : trySingle idx ls a with
  | none => simp [hs] at h
  | some r => obtain ⟨L', q⟩ := r; simp [hs] at h; exact ⟨q, by rw [h]⟩

private theorem pushOr_label (idx : Nat → List Nat) (ls : List Nat) (L : Nat) :
    ∀ (a : A) (as : List A),
      (tryPushdown idx ls (.atom a)).map (·.1) = some L →
      (∀ b ∈ as, (tryPushdown idx ls (.atom b)).map (·.1) = some L) →
      ∃ qs, pushOr idx ls (a :: as) = some (some L, qs)
  | a, [], ha, _ => by
    obtain ⟨q, hq⟩ := tp_atom_label ha
    exact ⟨[q], by simp [pushOr, hq]⟩
  | a, b :: bs, ha, hall => by
    obtain ⟨q, hq⟩ := tp_atom_label ha
    obtain ⟨qs, hqs⟩ := pushOr_label idx ls L b bs (hall b (by simp))
      (fun c hc => hall c (by simp [hc]))
    exact ⟨q :: qs, by simp only [pushOr] at hqs ⊢; rw [hq, hqs]; simp⟩

/-- **PROVEN**: the label `seek_index_label` reports is the one `try_filter_pushdown`
(hence `utilize_index`) serves the filter from; in particular `can_seek_index` holds. -/
theorem seekLabel_sound (idx : Nat → List Nat) (ls : List Nat) (f : F) (L : Nat)
    (h : seekLabel idx ls f = some L) : ∃ q rem, tryPushdown idx ls f = some (L, q, rem) := by
  cases f with
  | or as =>
    cases as with
    | nil => simp [seekLabel] at h
    | cons a as =>
      simp only [seekLabel, List.map_cons] at h
      cases ha : (tryPushdown idx ls (.atom a)).map (·.1) with
      | none => rw [ha] at h; simp at h
      | some L0 =>
        rw [ha] at h
        dsimp only at h
        by_cases hall : (as.map (fun a => (tryPushdown idx ls (.atom a)).map (·.1))).all
            (· == some L0) = true
        · simp only [hall, ↓reduceIte] at h
          have hL : L0 = L := Option.some.inj h
          subst hL
          have hall' : ∀ b ∈ as, (tryPushdown idx ls (.atom b)).map (·.1) = some L0 := by
            intro b hb
            have := List.all_eq_true.mp hall _ (List.mem_map_of_mem hb)
            simpa using this
          obtain ⟨qs, hqs⟩ := pushOr_label idx ls L0 a as ha hall'
          exact ⟨.or qs, [], by simp [tryPushdown, hqs]⟩
        · simp [hall] at h
  | and as =>
    simp only [seekLabel] at h
    cases ht : tryPushdown idx ls (.and as) with
    | none => rw [ht] at h; simp at h
    | some r => obtain ⟨L', q, rem⟩ := r; rw [ht] at h; simp at h; exact ⟨q, rem, by rw [h]⟩
  | atom a =>
    simp only [seekLabel] at h
    cases ht : tryPushdown idx ls (.atom a) with
    | none => rw [ht] at h; simp at h
    | some r => obtain ⟨L', q, rem⟩ := r; rw [ht] at h; simp at h; exact ⟨q, rem, by rw [h]⟩

theorem seekLabel_canSeek (idx : Nat → List Nat) (ls : List Nat) (f : F) (L : Nat)
    (h : seekLabel idx ls f = some L) : canSeek idx ls f = true := by
  obtain ⟨q, rem, hq⟩ := seekLabel_sound idx ls f L h
  exact (canSeek_iff idx ls f).mpr ⟨_, hq⟩

/-- An OR whose disjuncts are served from different labels' indexes has no seek label,
though `try_filter_pushdown` would serve it from the first disjunct's label. -/
theorem seekLabel_or_needs_one_label (idx : Nat → List Nat) (ls : List Nat) (a b : A)
    (La Lb : Nat) (hab : La ≠ Lb)
    (ha : (tryPushdown idx ls (.atom a)).map (·.1) = some La)
    (hb : (tryPushdown idx ls (.atom b)).map (·.1) = some Lb) :
    seekLabel idx ls (.or [a, b]) = none := by
  simp [seekLabel, ha, hb, hab.symm]

/-! ## Plans and their semantics -/

def evalC : T → V := evalT { labels := [], prop := fun _ => .null }

def listVals : R → List V
  | .list ts => ts.map evalC
  | .term t => match evalC t with | .arr xs => xs.map P.toV | _ => []

def isPrim : V → Bool | .b _ | .i _ | .s _ => true | _ => false

/-- The members `evaluate_index_query` hands the index for an `IN` list (`node_by_index_scan.rs`):
the list **whole** when some member is one no index kind holds (a date, a list; `unservable`), so
`can_utilize_index` sends the query to a scan whose `holds` checks every member (dropping it would
lose the rows holding it, which a retained filter cannot add back), and otherwise without its `NULL`
members, which match nothing. -/
def inListItems (items : List V) : List V :=
  if items.any (fun v => !isPrim v && v != .null) || items.all isPrim then items
  else items.filter isPrim

mutual
/-- `evaluate_index_query` (`node_by_index_scan.rs`). -/
def evalIQ : IQ → Q
  | .eq k t => .eq k (evalC t)
  | .range k lo hi il ih => .range k (lo.map evalC) (hi.map evalC) il ih
  | .inList k r => .inList k (inListItems (listVals r))   -- kept whole, not an `Or` of `Equal`s
  | .contains k t => .contains k (evalC t)
  | .and qs => .and (evalIQs qs)
  | .or qs => .or (evalIQs qs)
def evalIQs : List IQ → List Q
  | [] => []
  | q :: qs => evalIQ q :: evalIQs qs
end

def loHolds (il : Bool) (v c : V) : Bool := (if il then Op.ge else Op.gt).holds v c
def hiHolds (ih : Bool) (v c : V) : Bool := (if ih then Op.le else Op.lt).holds v c

mutual
/-- `IndexQuery::raises` (`index/mod.rs`): an array probe whose property is neither a list nor
null is kept by the fallback scan, so the retained filter raises its type error. (The model has no
points, so the `Point` arm is absent.) -/
def qraises : Q → Node → Bool
  | .contains k _, n => match n.prop k with | .arr _ | .null => false | _ => true
  | .and qs, n => raisesAny qs n
  | .or qs, n => raisesAny qs n
  | _, _ => false
def raisesAny : List Q → Node → Bool
  | [], _ => false
  | q :: qs, n => qraises q n || raisesAny qs n
end

mutual
/-- `IndexQuery::holds_values` (`index/mod.rs`): what the query selects, as a predicate on one
entity's properties. A missing or null property holds for nothing (`get(key)` is `None`). -/
def qvalues : Q → Node → Bool
  | .eq k v, n => eq3 (n.prop k) v == some true
  | .range k lo hi il ih, n =>
    n.prop k != .null && lo.all (loHolds il (n.prop k)) && hi.all (hiHolds ih (n.prop k))
  | .inList k vs, n => inList (n.prop k) vs
  | .contains k v, n => match n.prop k with
    | .arr xs => inList v (xs.map P.toV)
    | .null => false
    | _ => true               -- not a list: `raises`
  | .and qs, n => valuesAll qs n
  | .or qs, n => valuesAny qs n
def valuesAll : List Q → Node → Bool
  | [], _ => true
  | q :: qs, n => qvalues q n && valuesAll qs n
def valuesAny : List Q → Node → Bool
  | [], _ => false
  | q :: qs, n => qvalues q n || valuesAny qs n
end

/-- `IndexQuery::holds` (`index/mod.rs`), the check `Runtime::node_holds` /
`relationship_holds` (`runtime.rs`) apply to each entity of the scan an index declines. -/
def qholds (q : Q) (n : Node) : Bool := qraises q n || qvalues q n

inductive Plan
  | labelScan (ls : List Nat)
  | idxScan (ls : List Nat) (L : Nat) (q : IQ)
  | filter (f : F) (p : Plan)

def hasAll (ls : List Nat) (n : Node) : Bool := ls.all (· ∈ n.labels)

/-- A value whose index key is `false`'s or `true`'s (`Bool`, or `shares_bool_key`: `0`, `1`). -/
def boolKey : V → Bool
  | .b _ => true
  | .i x => x == 0 || x == 1
  | _ => false

mutual
/-- `IndexQuery::may_return_false_hits` (`index/mod.rs`, #4198): an `IN` list holding a `Bool`,
`0` or `1`, anywhere under `And`/`Or`. -/
def mayFalse : Q → Bool
  | .inList _ vs => vs.any boolKey
  | .and qs => mayFalseAny qs
  | .or qs => mayFalseAny qs
  | _ => false
def mayFalseAny : List Q → Bool
  | [] => false
  | q :: qs => mayFalse q || mayFalseAny qs
end

mutual
/-- `IndexQuery::keys`: the attributes the query reads. -/
def qkeys : Q → List Nat
  | .eq k _ | .range k .. | .inList k _ | .contains k _ => [k]
  | .and qs => qkeysAll qs
  | .or qs => qkeysAll qs
def qkeysAll : List Q → List Nat
  | [] => []
  | q :: qs => qkeys q ++ qkeysAll qs
end

/-- `IndexQuery::confirms_hit` (`index/mod.rs`, #4198): a hit none of whose read attributes shares
a key with a `Bool` passes; any other is kept iff the query `holds` on it. -/
def confirmHit (q : Q) (n : Node) : Bool :=
  !(qkeys q).any (fun k => boolKey (n.prop k)) || qholds q n

/-- The rows a served query yields after #4198: the index's, filtered by `node_hit_confirmed`
when `may_return_false_hits` (`node_by_index_scan.rs`, `edge_by_index_scan.rs`). A `Node` here is one
snapshot (no attribute write staged by the query), so `has_staged_node_attrs` is false and
`confirms_hit`'s `staged` branch never fires (native_index `scanOpH_staged`, `confirmsHit_staged`). -/
def hitSel (idx : Nat → List Nat) (L : Nat) (q : Q) (n : Node) : Bool :=
  idxSel idx L q n && (!mayFalse q || confirmHit q n)

/-- The confirmation never drops a hit the query holds on. -/
theorem hitSel_eq (idx : Nat → List Nat) (L : Nat) (q : Q) (n : Node)
    (h : idxSel idx L q n = true → qholds q n = true) : hitSel idx L q n = idxSel idx L q n := by
  unfold hitSel confirmHit
  cases hs : idxSel idx L q n
  · rfl
  · simp [h hs]

/-- …and drops every false hit of a query that may return them, on an entity whose read
attributes share a key with a `Bool`. -/
theorem hitSel_confirms (idx : Nat → List Nat) (L : Nat) (q : Q) (n : Node)
    (hm : mayFalse q = true) (h : hitSel idx L q n = true)
    (ha : (qkeys q).any (fun k => boolKey (n.prop k)) = true) : qholds q n = true := by
  simp only [hitSel, confirmHit, hm, ha, Bool.not_true, Bool.false_or, Bool.and_eq_true] at h
  exact h.2

def Plan.sel (idx : Nat → List Nat) (opq : Nat → Node → Bool) : Plan → Node → Bool
  | .labelScan ls, n => hasAll ls n
  | .idxScan ls L q, n =>
    let qv := evalIQ q
    (if canUtilize qv then hitSel idx L qv n else hasAll ls n && qholds qv n) && hasAll (ls.erase L) n
  | .filter f p, n => Plan.sel idx opq p n && evalF opq n f

-- RUST graph/src/planner/optimizer/utilize_index.rs `Optimizer::apply_filter_pushdown` [PROVEN] Index.utilize = Cleanup.utilizeP false (utilizeP_false); utilize_sound; over_pending: utilizeP_true, overPending_sound, overPending_needs_filter; the index scan the rewrite builds (`Plan.idxScan` sel) is the index's rows or, when `can_utilize_index` refuses, the label scan keeping `qholds` (`node_holds`): IndexHolds.idxScan_rows, idxScan_buildOp_rows; #3335: remaining conjuncts rebuilt with and_of (model .and rem; same verdict: optimizer_rewrites AndOf.flat_passes)
/-- `apply_filter_pushdown` driven by `try_index_rewrite` (`utilize_index.rs`). -/
def utilize (idx : Nat → List Nat) (ls : List Nat) (f : F) : Plan :=
  match tryPushdown idx ls f with
  | none => .filter f (.labelScan ls)
  | some (L, q, rem) =>
    let keep := needsPost f
    let scan := Plan.idxScan ls L q
    if rem.isEmpty then (if keep then .filter f scan else scan)
    else if keep then .filter f scan else .filter (.and rem) scan

/-- What the rewrite must preserve: `Filter(f)` over `NodeByLabelScan(ls)`. -/
def reference (ls : List Nat) (f : F) : Plan := .filter f (.labelScan ls)

end OptimizerScan.Index
