/-
# push_filters_down on a plan tree with write effects and scope-blind ids

`push_filters_down` on a plan tree with a graph state that writes change, routing by bare ids
exactly as Rust computes it (`Cfg.main`: ids only, write operators excluded, siblings of a
writing branch locked, #3582 and #3281). The push-down theorems in `Basic` compare result rows
only, on list operators with no graph state, and route by `(id, scope)`
(`Passes.routesScoped`). The last section covers #2556 (`select_scan_node`'s chain rebuild,
property `KeepsFiltersBound`).

`EffectSound`: a rewrite keeps the rows **and** the graph the query leaves behind.
`RowSound` is the weaker criterion, rows only, which cannot see a skipped write.

Write scope: the only write the model performs is creating a bare node (`newNode`,
from `CREATE ()`/`MERGE ()`), which bumps the node count `G.n`. `G.lbl` and `G.edges` are
read by the scans and traversals but are never written, so label and relationship writes
(and attribute writes) are NOT modelled: `EffectSound` compares the node count only.

Not modelled: conjunct splitting (the repros have one conjunct), filter
merging and the CP split (`Basic`, `Sequence`), laziness (operators are
eager), property access (`r.status = 'revoked'` is `r = 1`, the revoked
rule's node id; `r.decided_at` is `r`), and `Project`'s BFS `break` ending the
walk of later siblings too (here only its own subtree is skipped; no plan
below has a sibling after a `Project`).
-/
import FalkorOptimizer.Basic

namespace Falkor.Opt.PushPlan

open Falkor.Opt

/-! ## Graph state and plans -/

structure G where
  n : Nat
  lbl : List (Nat × Nat)
  /-- `(edge id, src, dst)` -/
  edges : List (Nat × Nat × Nat)
deriving DecidableEq, Repr

/-- A pattern node: its variable and (at most) one label. -/
structure Node where
  v : Var
  lbl : Option Nat
deriving DecidableEq, Repr

inductive Op where
  | argument
  /-- No child (a childless `Project` reads one empty row). -/
  | unit
  | project (bs : List (Var × Expr)) (c : Op)
  | filter (p : Expr) (c : Op)
  | unwind (v : Var) (xs : List Val) (c : Op)
  | allNodeScan (v : Var) (c : Op)
  | labelScan (v : Var) (l : Nat) (c : Op)
  /-- `(fr:l)-[e]->(to)` with `to` bound by the input row. -/
  | condTraverse (e fr to : Var) (l : Nat) (c : Op)
  /-- `IR::CondTraverse` as it carries its relationship (`fr`)-[`e`]->(`to`)
  and `transposed` (`planner/mod.rs`, `runtime/ops/cond_traverse.rs`):
  the walk starts from `fr`, read from the input row, and binds `e` and `to`
  (which must carry `to.lbl`). `transposed` reads each stored edge backwards,
  so a pattern edge `a → b` started from `b` is `hop e b a true`. -/
  | hop (e : Var) (fr to : Node) (transposed : Bool) (c : Op)
  | optional (vs : List Var) (c : Op)
  | aggregate (keys : List (Var × Expr)) (cnt : Option (Var × Expr)) (c : Op)
  | commit (c : Op)
  | create (v : Var) (c : Op)
  | merge (v : Var) (c : Op)
  | apply (l r : Op)
  /-- A two-child `IR::Optional(vs)` (`optional.rs`): its right branch
  runs per row of its left child (that row is the `Argument`), and a left row
  with no right row gets `vs` null-padded. -/
  | optApply (vs : List Var) (l r : Op)
deriving Repr

/-! ## Semantics -/

abbrev Res := Except Err (List Row × G)

def forRows (f : Row → G → Res) : List Row → G → Res
  | [], g => .ok ([], g)
  | x :: xs, g => do
      let (ys, g1) ← f x g
      let (zs, g2) ← forRows f xs g1
      pure (ys ++ zs, g2)

def evalBs (bs : List (Var × Expr)) (r : Row) : Except Err Row :=
  bs.mapM (fun ve => do let v ← eval r ve.2; pure (ve.1, v))

def aggNames (keys : List (Var × Expr)) (cnt : Option (Var × Expr)) : List Var :=
  keys.map Prod.fst ++ (cnt.map Prod.fst).toList

/-- Grouping by the key values; `count(e)` counts non-null values. -/
def aggRows (keys : List (Var × Expr)) (cnt : Option (Var × Expr)) (rs : List Row) :
    Except Err (List Row) := do
  let kv ← rs.mapM (fun r => do
    let ks ← keys.mapM (fun ke => eval r ke.2)
    let c ← match cnt with
      | none => pure Val.null
      | some ce => eval r ce.2
    pure (ks, c))
  let groups : List (List Val) := if keys.isEmpty then [[]] else (kv.map Prod.fst).eraseDups
  pure (groups.map fun ks =>
    (keys.map Prod.fst).zip ks ++
      (match cnt with
       | none => []
       | some ce => [(ce.1, Val.int (kv.filter (fun p => p.1 == ks && p.2 != Val.null)).length)]))

def newNode (v : Var) (r : Row) (g : G) : Res :=
  .ok ([r ++ [(v, .int g.n)]], { g with n := g.n + 1 })

def run (arg : Row) : Op → G → Res
  | .argument, g => .ok ([arg], g)
  | .unit, g => .ok ([[]], g)
  | .project bs c, g => do
      let (rs, g) ← run arg c g
      let out ← rs.mapM (evalBs bs)
      pure (out, g)
  | .filter p c, g => do
      let (rs, g) ← run arg c g
      let out ← filterRows p rs
      pure (out, g)
  | .unwind v xs c, g => do
      let (rs, g) ← run arg c g
      pure (rs.flatMap (fun r => xs.map (fun x => r ++ [(v, x)])), g)
  | .allNodeScan v c, g => do
      let (rs, g) ← run arg c g
      pure (rs.flatMap (fun r => (List.range g.n).map (fun i => r ++ [(v, .int i)])), g)
  | .labelScan v l c, g => do
      let (rs, g) ← run arg c g
      pure (rs.flatMap (fun r =>
        ((List.range g.n).filter (fun i => g.lbl.contains (i, l))).map (fun i => r ++ [(v, .int i)])), g)
  | .condTraverse e fr to l c, g => do
      let (rs, g) ← run arg c g
      pure (rs.flatMap (fun r =>
        (g.edges.filter (fun t => r.get to == .int t.2.2 && g.lbl.contains (t.2.1, l))).map
          (fun t => r ++ [(e, .int t.1), (fr, .int t.2.1)])), g)
  | .optional vs c, g => do
      let (rs, g) ← run arg c g
      pure (if rs.isEmpty then [arg ++ vs.map (fun v => (v, .null))] else rs, g)
  | .aggregate keys cnt c, g => do
      let (rs, g) ← run arg c g
      let out ← aggRows keys cnt rs
      pure (out, g)
  | .hop e fr to tr c, g => do
      let (rs, g) ← run arg c g
      pure (rs.flatMap (fun r =>
        (g.edges.filter (fun t => r.get fr.v == .int (Int.ofNat (if tr then t.2.2 else t.2.1)) &&
            to.lbl.all (fun l => g.lbl.contains (if tr then t.2.1 else t.2.2, l)))).map
          (fun t => r ++ [(e, .int t.1), (to.v, .int (Int.ofNat (if tr then t.2.1 else t.2.2)))])), g)
  | .commit c, g => run arg c g
  | .create v c, g => do
      let (rs, g) ← run arg c g
      forRows (newNode v) rs g
  | .merge v c, g => do
      let (rs, g) ← run arg c g
      forRows (fun r g => if g.n = 0 then newNode v r g
        else .ok ((List.range g.n).map (fun i => r ++ [(v, .int i)]), g)) rs g
  | .apply l r, g => do
      let (xs, g) ← run arg l g
      forRows (fun x g => do
        let (ys, g) ← run x r g
        pure (ys.map (fun y => x ++ y), g)) xs g
  | .optApply vs l r, g => do
      let (xs, g) ← run arg l g
      forRows (fun x g => do
        let (ys, g) ← run x r g
        pure (if ys.isEmpty then [x ++ vs.map (fun v => (v, .null))] else ys, g)) xs g

/-! ## The correctness criteria -/

/-- The old criterion (every theorem in `Basic`): a rewrite keeps the result
rows, or both fail. It ignores what the query wrote. -/
def RowSound (pass : Op → Op) : Prop :=
  ∀ op g, Same ((run [] (pass op) g).map Prod.fst) ((run [] op g).map Prod.fst)

/-- **The property a plan rewrite must have**: it keeps the result rows *and*
the graph the query leaves behind (every write still happens, exactly as
often), or both fail. -/
def EffectSound (pass : Op → Op) : Prop :=
  ∀ op g, Same (run [] (pass op) g) (run [] op g)

theorem EffectSound.rowSound {pass : Op → Op} (h : EffectSound pass) : RowSound pass := by
  intro op g
  have := h op g
  revert this
  cases run [] (pass op) g <;> cases run [] op g <;> simp_all [Same, Except.map]

/-! ## push_filters_down -/

/-- Routing configuration: how a conjunct's variable is matched against a
child's variable set, and whether a write blocks the push. -/
structure Cfg where
  eqv : Var → Var → Bool
  /-- #3582: write operators (`Create`, `Commit`, …) join the exclusion list,
  and a grandchild is locked when a sibling subtree writes (`is_write`,
  `holds_write`/`locked`, push_filters_down.rs). -/
  lockSiblings : Bool

/-- Rust on main (#3582, #3281): ids only, write operators excluded, siblings of a writing
branch locked; Case 2 inherits `bv` and a two-child `Optional` ends the walk. -/
def Cfg.main : Cfg := ⟨fun a b => a.id == b.id, true⟩

/-- `get_variables` (runtime.rs): the walk stops at `Project` and `Aggregate`, which start a
fresh environment and contribute only their named outputs. -/
def gv : Op → List Var
  | .argument | .unit => []
  | .project bs _ => bs.map Prod.fst
  | .filter _ c | .commit c => gv c
  | .unwind v _ c | .allNodeScan v c | .labelScan v _ c | .create v c | .merge v c => v :: gv c
  | .condTraverse e fr to _ c => [e, fr, to] ++ gv c
  | .hop e fr to _ c => [e, fr.v, to.v] ++ gv c
  | .optional vs c => vs ++ gv c
  | .aggregate keys cnt _ => aggNames keys cnt
  | .apply l r => gv l ++ gv r
  | .optApply vs l r => vs ++ gv l ++ gv r

/-- `branch_output_variables` (push_filters_down.rs); no copies in the model. -/
def branchOut : Op → Option (List Var)
  | .project bs _ => some (bs.map Prod.fst)
  | .aggregate keys cnt _ => some (aggNames keys cnt)
  | _ => none

/-- The ids of `xs` that are not ids of `ys` (`HashSet<u32>::difference`). -/
def idsMinus (xs ys : List Var) : List Var := xs.filter fun v => !ys.any (·.id == v.id)

-- RUST graph/src/planner/optimizer/push_filters_down.rs `branch_visible_variables` [PROVEN] PushPlan.bv (ids only, #3281: lone node's variables plus children's): bv_sub_gv (never more than collect_subtree_variables), bv_rebinding_kept, fixed3352_inherits_outputs, main_3352_fixed; Helpers.visT_reset, visT_semi_first, visT_plain, visT_pattern_predicate (Project/Aggregate hide their subtree, SemiApply/AntiSemiApply/OrApplyMultiplexer expose only child 0)
-- RUST graph/src/planner/optimizer/push_filters_down.rs `routing_targets` [PROVEN] #4101 extraction of push_filters_down's child/vars/locked computation, unchanged (#3305: its exclusion list is now blocks_filters, blocksFilters_eq): PushPlan.bv (branch_visible_variables, ids only), main_write_excluded, main_left_untouched (siblings of a writing branch locked); Passes.routesScoped_sound, id_only_routing_unsound
/-- `branch_visible_variables` (push_filters_down.rs, #3281): an env-resetting
operator's named outputs (`branch_output_variables(_, false)`: no copies); otherwise
the variables of the lone operator (`collect_subtree_variables` of a one-node tree, its
`get_variables` without its children) and, recursively, what its children expose.
(The model has no `SemiApply`/`AntiSemiApply`/`OrApplyMultiplexer`, which expose only
their first child: `Helpers.visT_semi_first`.) -/
def bv : Op → List Var
  | .argument | .unit => []
  | .project bs _ => bs.map Prod.fst
  | .aggregate keys cnt _ => aggNames keys cnt
  | .filter _ c | .commit c => bv c
  | .unwind v _ c | .allNodeScan v c | .labelScan v _ c | .create v c | .merge v c => v :: bv c
  | .condTraverse e fr to _ c => [e, fr, to] ++ bv c
  | .hop e fr to _ c => [e, fr.v, to.v] ++ bv c
  | .optional vs c => vs ++ bv c
  | .apply l r => bv l ++ bv r
  | .optApply vs l r => vs ++ bv l ++ bv r

/-- Every id `bv` reports is one `get_variables` reports: Case 2 inherits no more
than `collect_subtree_variables` would. -/
theorem bv_sub_gv : ∀ (op : Op), ∀ v ∈ bv op, v ∈ gv op := by
  intro op
  induction op with
  | argument | unit => simp [bv]
  | project bs c _ => simp [bv, gv]
  | aggregate k n c _ => intro x hx; simp only [bv] at hx; simpa [gv] using hx
  | filter p c ih => simpa [bv, gv] using ih
  | commit c ih => simpa [bv, gv] using ih
  | unwind v xs c ih | allNodeScan v c ih | labelScan v l c ih | create v c ih | merge v c ih =>
    intro x hx
    simp only [bv, List.mem_cons] at hx
    rcases hx with h | h
    · simp [gv, h]
    · simp [gv, ih x h]
  | condTraverse e fr to l c ih | hop e fr to tr c ih | optional vs c ih =>
    intro x hx
    simp only [bv, List.mem_append] at hx
    rcases hx with h | h
    · simp only [gv, List.mem_append]; exact Or.inl h
    · simp [gv, ih x h]
  | apply l r ihl ihr =>
    intro x hx
    simp only [bv, List.mem_append] at hx
    rcases hx with h | h
    · simp [gv, ihl x h]
    · simp [gv, ihr x h]
  | optApply vs l r ihl ihr =>
    intro x hx
    simp only [bv, List.mem_append] at hx
    rcases hx with (h | h) | h
    · simp [gv, h]
    · simp [gv, ihl x h]
    · simp [gv, ihr x h]

/-- `subtree_contains(…, Argument)` (planner/mod.rs). -/
def hasArg : Op → Bool
  | .argument => true
  | .unit => false
  | .project _ c | .filter _ c | .unwind _ _ c | .allNodeScan _ c | .labelScan _ _ c
  | .condTraverse _ _ _ _ c | .hop _ _ _ _ c | .optional _ c | .aggregate _ _ c | .commit c
  | .create _ c | .merge _ c => hasArg c
  | .apply l r | .optApply _ l r => hasArg l || hasArg r

def hasWrite : Op → Bool
  | .argument | .unit => false
  | .create _ _ | .merge _ _ => true
  | .project _ c | .filter _ c | .unwind _ _ c | .allNodeScan _ c | .labelScan _ _ c
  | .condTraverse _ _ _ _ c | .hop _ _ _ _ c | .optional _ c | .aggregate _ _ c | .commit c =>
    hasWrite c
  | .apply l r | .optApply _ l r => hasWrite l || hasWrite r

/-- push_filters_down.rs before #3582 (the kinds that occur here). -/
def excluded : Op → Bool
  | .project _ _ | .aggregate _ _ _ | .merge _ _ | .argument | .optional _ _ | .optApply _ _ _ => true
  | _ => false

-- RUST graph/src/planner/optimizer/push_filters_down.rs `blocks_filters` [PROVEN] PushPlan.blocksFilters (the kinds in the model: Project/Aggregate/Merge/Create/Commit/Argument/Optional; Delete/Set/Remove/ForEach/IncludePending/SemiApply/AntiSemiApply/OrApplyMultiplexer not in Op): blocksFilters_eq (= excluded || isWriteOp, the test routing_targets applies), pushAt_main_blocked (a Filter over one stays put; planner_build PlanStack K.block for optimizer_depth_bound)
/-- `blocks_filters` (push_filters_down.rs, #3305): the operators a `Filter` directly above
never moves past, on the kinds the model has (a two-child `Optional` is `optApply`). -/
def blocksFilters : Op → Bool
  | .project _ _ | .aggregate _ _ _ | .merge _ _ | .create _ _ | .commit _ | .argument
  | .optional _ _ | .optApply _ _ _ => true
  | _ => false

-- RUST graph/src/planner/optimizer/push_filters_down.rs `is_write` [PROVEN] PushPlan.isWriteOp (Create/Merge/Commit; Delete/Set/Remove/ForEach/CreateIndex/DropIndex not in the model), used by pushAt under Cfg.main: main_write_excluded, main_left_untouched
/-- `is_write` (push_filters_down.rs), the kinds that occur here; #3582
adds `Create`/`Commit` (and `Delete`/`Set`/`Remove`/`ForEach`, not modelled)
to the exclusion list (:188-193). -/
def isWriteOp : Op → Bool
  | .create _ _ | .merge _ _ | .commit _ => true
  | _ => false

def kid (c : Op) : List Op := match c with | .unit => [] | c => [c]

/-- `children()` of an operator. -/
def kids : Op → List Op
  | .argument | .unit => []
  | .project _ c | .filter _ c | .unwind _ _ c | .allNodeScan _ c | .labelScan _ _ c
  | .condTraverse _ _ _ _ c | .hop _ _ _ _ c | .optional _ c | .aggregate _ _ c | .commit c
  | .create _ c | .merge _ c => kid c
  | .apply l r | .optApply _ l r => [l, r]

/-- Replace the children (same shape). -/
def setKids (op : Op) (ks : List Op) : Op :=
  match op, ks with
  | .project bs _, [c] => .project bs c
  | .filter p _, [c] => .filter p c
  | .unwind v xs _, [c] => .unwind v xs c
  | .allNodeScan v _, [c] => .allNodeScan v c
  | .labelScan v l _, [c] => .labelScan v l c
  | .condTraverse e fr to l _, [c] => .condTraverse e fr to l c
  | .hop e fr to tr _, [c] => .hop e fr to tr c
  | .optional vs _, [c] => .optional vs c
  | .aggregate k n _, [c] => .aggregate k n c
  | .commit _, [c] => .commit c
  | .create v _, [c] => .create v c
  | .merge v _, [c] => .merge v c
  | .apply _ _, [l, r] => .apply l r
  | .optApply vs _ _, [l, r] => .optApply vs l r
  | op, _ => op

def isApply : Op → Bool
  | .apply _ _ => true
  | _ => false

/-- A grandchild's variable set and whether it resets the env (:176-185). -/
def info (k : Op) : List Var × Bool :=
  match branchOut k with
  | some o => (o, true)
  | none => (gv k, false)

/-- Does the conjunct route into a child with variable set `vs` (:264-276)? -/
def routes (cfg : Cfg) (p : Expr) (vs : List Var) : Bool :=
  p.vars.all (fun v => vs.any (cfg.eqv v))

/-- The variable set the routing test sees for child `k` (:247-257). -/
def avail (inh : List Var) (k : Op) : List Var :=
  let (vs, reset) := info k
  if !inh.isEmpty && !reset && hasArg k then vs ++ inh else vs

/-- `locked[i]` (push_filters_down.rs): some other grandchild's subtree
writes (`subtree_contains(…, is_write)`; in the model a `Commit` always wraps a
`Create`/`Merge`, so `hasWrite` is that test). -/
def locked (cfg : Cfg) (ks : List Op) (i : Nat) : Bool :=
  cfg.lockSiblings && (ks.zipIdx.any (fun kj => hasWrite kj.1 && kj.2 != i))

/-- One Filter `p` over `c`, with Case-2 inherited variables `inh`. -/
def pushAt (cfg : Cfg) (inh : List Var) (p : Expr) (c : Op) : Op :=
  let ks := kids c
  if excluded c || (cfg.lockSiblings && isWriteOp c) || ks.isEmpty then
    .filter p c else
  let inh := (if isApply c then ((ks.head?.map info).map Prod.fst).getD [] else []) ++ inh
  let rs := ks.zipIdx.map (fun ki => !locked cfg ks ki.2 && routes cfg p (avail inh ki.1))
  if rs.any id then setKids c ((ks.zip rs).map (fun kb => if kb.2 then .filter p kb.1 else kb.1))
  else .filter p c

/-- Case 2, top-down (:288-341): the Apply's left side contributes `branch_visible_variables`
(`bv`), and a two-child `Optional` ends the walk like an `Apply` (#3281). -/
def childInh (op : Op) (i : Nat) (inh : List Var) : List Var :=
  match op with
  | .apply l _ => if i = 0 then [] else bv l
  | .optApply _ l _ => if i = 0 then [] else bv l
  | .merge _ _ => []
  | _ => inh

def mapKids (f : Nat → Op → Op) (op : Op) : Op :=
  setKids op ((kids op).zipIdx.map (fun ki => f ki.2 ki.1))

def sweep (cfg : Cfg) : Nat → List Var → Op → Op
  | 0, _, op => op
  | fuel + 1, inh, op =>
    match op with
    | .filter p c =>
      match pushAt cfg inh p c with
      | .filter p' c' => .filter p' (sweep cfg fuel inh c')
      | t => mapKids (fun i k => sweep cfg fuel (childInh t i inh) k) t
    | op => mapKids (fun i k => sweep cfg fuel (childInh op i inh) k) op

def pushFilters (cfg : Cfg) (op : Op) : Op := sweep cfg 64 [] op

/-! ## #748: `WITH 0 AS n0 CALL { MERGE () RETURN 0 AS n1 } MATCH () WHERE false RETURN 0` -/

def g0 : G := ⟨0, [], []⟩
def fls : Expr := .lit (.bool false)

def n0 : Var := ⟨0, 0⟩
def a0 : Var := ⟨0, 1⟩
def n1 : Var := ⟨1, 1⟩
def a1 : Var := ⟨1, 0⟩
def col : Var := ⟨2, 0⟩

def body748 : Op := .project [(n1, .lit (.int 0))] (.commit (.merge a0 (.project [] .argument)))
def apply748 : Op := .apply (.project [(n0, .lit (.int 0))] .unit) body748

/-- Before the optimizer: `Project(Filter(false, AllNodeScan(Apply(…))))`. -/
def plan748 : Op := .project [(col, .lit (.int 0))] (.filter fls (.allNodeScan a1 apply748))

/-- `… CALL {…} WITH * MATCH () WHERE false …`: the `Project` stops the push,
the MERGE runs (live: 1 node on Rust and C). -/
def plan748star : Op :=
  .project [(col, .lit (.int 0))]
    (.filter fls (.allNodeScan a1 (.project [(n0, .var n0), (n1, .var n1)] apply748)))

theorem with_star_control :
    pushFilters .main plan748star =
      .project [(col, .lit (.int 0))]
        (.allNodeScan a1 (.filter fls (.project [(n0, .var n0), (n1, .var n1)] apply748))) ∧
    run [] (pushFilters .main plan748star) g0 = .ok ([], ⟨1, [], []⟩) := ⟨rfl, rfl⟩

/-! ## #997: `CALL { CREATE () } UNWIND 0 AS x MATCH () WHERE false RETURN 0` -/

def x : Var := ⟨0, 0⟩
def c0 : Var := ⟨0, 1⟩
def apply997 : Op := .apply .argument (.aggregate [] none (.commit (.create c0 (.project [] .argument))))

def plan997With (p : Expr) : Op :=
  .project [(col, .lit (.int 0))] (.filter p (.allNodeScan a1 (.unwind x [.int 0] apply997)))

def plan997 : Op := plan997With fls

/-- `WHERE (CASE WHEN true THEN false ELSE x END)`: the conjunct reads `x`
(here `false AND x`, the same verdict). `get_variables` stops at the body's
`Aggregate`, so the `CREATE ()` variable (id 0 of scope 1, colliding with `x`) is hidden and
the conjunct stays above the `Unwind` and the Apply; the CREATE runs: 1 node. -/
def caseX : Expr := .and fls (.var x)

theorem case_control :
    pushFilters .main (plan997With caseX) =
      .project [(col, .lit (.int 0))] (.allNodeScan a1 (.filter caseX (.unwind x [.int 0] apply997))) ∧
    run [] (pushFilters .main (plan997With caseX)) g0 = .ok ([], ⟨1, [], []⟩) := ⟨rfl, rfl⟩

/-! ## #3352: OPTIONAL MATCH … WHERE after an aggregating WITH

```
MATCH (p:Person) OPTIONAL MATCH (r0:Rule)-[:SCOPED_TO]->(p)
WITH p, count(r0) AS n
OPTIONAL MATCH (r:Rule)-[:SCOPED_TO]->(p) WHERE r.status = 'revoked'
RETURN n, r.decided_at AS e
```
Ids are scope-local (`binder.rs`, id = env length): before the WITH
`p, r0, _anon` are 0, 1, 2 of scope 0; after it `p, n, r, _anon` are 0, 1, 2, 3
of scope 1. `get_variables` walks through the `Aggregate` into the pre-WITH
subtree, so Case 2 inherits id 2 and believes `r` is bound at the `Argument`. -/

def PERSON : Nat := 0
def RULE : Nat := 1
/-- Person 0, Rule 1 (revoked), edge 0: 1 → 0. -/
def g3352 : G := ⟨2, [(0, PERSON), (1, RULE)], [(0, 1, 0)]⟩

def p : Var := ⟨0, 0⟩
def r0 : Var := ⟨1, 0⟩
def e0 : Var := ⟨2, 0⟩
def p' : Var := ⟨0, 1⟩
def nV : Var := ⟨1, 1⟩
def r : Var := ⟨2, 1⟩
def e1 : Var := ⟨3, 1⟩
def nOut : Var := ⟨0, 2⟩
def eOut : Var := ⟨1, 2⟩

def revoked : Expr := .eq (.var r) (.lit (.int 1))

def agg3352 : Op :=
  .aggregate [(p', .var p)] (some (nV, .var r0))
    (.apply (.labelScan p PERSON .unit) (.optional [r0, e0] (.condTraverse e0 r0 p RULE .argument)))

def plan3352 : Op :=
  .project [(nOut, .var nV), (eOut, .var r)]
    (.apply agg3352 (.optional [r, e1] (.filter revoked (.condTraverse e1 r p' RULE .argument))))

/-- **#3352 fixed by #2981.** Before #2981 the live Rust EXPLAIN was `Optional →
Conditional Traverse → Filter → Argument` (Case 2 inherited the variables of the whole
subtree, walking through the `Aggregate`). Case 2 now inherits `branch_visible_variables` (`bv`), the
`Aggregate`'s outputs `p, n` only, so the filter on `r` stays above the traverse. -/
theorem fixed3352_plan : pushFilters .main plan3352 = plan3352 := rfl

/-- `get_variables` stops at an `Aggregate`: the variables below it (here the scan's `p`, `r0`, `e0`
of `agg3352`'s input) are not visible above. -/
theorem gv_aggregate_stops : gv agg3352 = [p', nV] := rfl

/-- What Case 2 inherits now: the outputs of the `Aggregate`, no pre-WITH id. -/
theorem fixed3352_inherits_outputs :
    bv agg3352 = [p', nV] ∧ routes .main revoked (bv agg3352) = false := ⟨rfl, rfl⟩

/-- **#3352.** `n = 1, e = 1` (the revoked rule; C: `e = 123`). Before #2981 Rust
returned `n = 1, e = null`; now the rows are kept. -/
theorem fixed3352_rows_kept :
    run [] plan3352 g3352 = .ok ([[(nOut, .int 1), (eOut, .int 1)]], g3352) ∧
    run [] (pushFilters .main plan3352) g3352 = run [] plan3352 g3352 := ⟨rfl, rfl⟩

/-! ## Write operators excluded, siblings of a write locked

`Cfg.main` keeps id-only routing and adds the write lock: the filter lands on the write-bearing
branch's output, never on the rows that feed it. -/

/-- At an `Apply` whose right branch writes, the left branch is never filtered:
the Filter either stays or goes onto the right branch only. -/
theorem main_left_untouched (inh : List Var) (p : Expr) (l r : Op) (hr : hasWrite r = true) :
    pushAt .main inh p (.apply l r) = .filter p (.apply l r) ∨
    pushAt .main inh p (.apply l r) = .apply l (.filter p r) := by
  unfold pushAt
  simp only [kids, excluded, isWriteOp, Cfg.main, locked, List.zipIdx_cons, List.zipIdx_nil]
  by_cases h : routes Cfg.main p (avail ((if isApply (.apply l r) then
      (([l, r].head?.map info).map Prod.fst).getD [] else []) ++ inh) r) = true <;>
    simp_all [Cfg.main, setKids]

/-- The filter over a write operator itself stays put (`Create`, `Commit`, `Merge`). -/
theorem main_write_excluded (inh : List Var) (p : Expr) (c : Op) (hc : isWriteOp c = true) :
    pushAt .main inh p c = .filter p c := by
  unfold pushAt; simp [hc, Cfg.main]

/-- `blocks_filters` is the test `routing_targets` applies under `Cfg.main`. -/
theorem blocksFilters_eq (c : Op) : blocksFilters c = (excluded c || isWriteOp c) := by
  cases c <;> rfl

/-- A `Filter` directly over a `blocks_filters` operator stays where it is. -/
theorem pushAt_main_blocked (inh : List Var) (p : Expr) (c : Op) (hc : blocksFilters c = true) :
    pushAt .main inh p c = .filter p c := by
  rw [blocksFilters_eq] at hc
  unfold pushAt; simp [hc, Cfg.main]

/-! ## `branch_visible_variables` and a two-child `Optional` ending the walk

`Cfg.main` is the Rust of 21a34f5a3: the write lock, and Case 2 inherits `bv`
and stops at a two-child `Optional`. One Filter's routing (`pushAt`) is unchanged, so
every `Cfg.main` theorem about `pushAt` carries over. -/

/-- #3352 stays fixed: the `Aggregate` exposes only `p, n`. -/
theorem main_3352_fixed :
    bv agg3352 = [p', nV] ∧ routes .main revoked (bv agg3352) = false ∧
    pushFilters .main plan3352 = plan3352 ∧
    run [] (pushFilters .main plan3352) g3352 = .ok ([[(nOut, .int 1), (eOut, .int 1)]], g3352) :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- #748 and #997 stay fixed: the writes still run. -/
theorem main_748_plan :
    pushFilters .main plan748 =
      .project [(col, .lit (.int 0))]
        (.allNodeScan a1 (.apply (.project [(n0, .lit (.int 0))] .unit) (.filter fls body748))) := rfl

theorem main_748_fixed :
    run [] (pushFilters .main plan748) g0 = .ok ([], ⟨1, [], []⟩) := rfl

theorem main_997_plan :
    pushFilters .main plan997 =
      .project [(col, .lit (.int 0))]
        (.allNodeScan a1 (.unwind x [.int 0]
          (.apply .argument
            (.filter fls (.aggregate [] none (.commit (.create c0 (.project [] .argument)))))))) := rfl

theorem main_997_fixed :
    run [] (pushFilters .main plan997) g0 = .ok ([], ⟨1, [], []⟩) := rfl

theorem main_controls :
    run [] (pushFilters .main plan748star) g0 = .ok ([], ⟨1, [], []⟩) ∧
    run [] (pushFilters .main (plan997With caseX)) g0 = .ok ([], ⟨1, [], []⟩) := ⟨rfl, rfl⟩

/-- `MATCH (a) OPTIONAL MATCH (b) WHERE a = 0 RETURN a, b`: the planner emits a
two-child `Optional([b])` over the scan of `a` and the match of `b` (with an
`Argument` leaf). Since #3281 the walk stops there and inherits `bv` of the left
branch (`a`), so `a = 0` lands on the `Argument`; before it the walk passed the
`Optional` and inherited nothing. Same rows either way. -/
def aV : Var := ⟨0, 0⟩
def bV : Var := ⟨1, 0⟩
def aIs0 : Expr := .eq (.var aV) (.lit (.int 0))
def planOpt2 : Op := .optApply [bV] (.allNodeScan aV .unit) (.filter aIs0 (.allNodeScan bV .argument))
def gOpt2 : G := ⟨2, [], []⟩

theorem opt2_walk_stops :
    pushFilters .main planOpt2 =
      .optApply [bV] (.allNodeScan aV .unit) (.allNodeScan bV (.filter aIs0 .argument)) ∧
    run [] (pushFilters .main planOpt2) gOpt2 = run [] planOpt2 gOpt2 ∧
    run [] planOpt2 gOpt2 =
      .ok ([[(aV, .int 0), (bV, .int 0)], [(aV, .int 0), (bV, .int 1)], [(aV, .int 1), (bV, .null)]], gOpt2) :=
  ⟨rfl, rfl, rfl⟩

/-- A variable a lone operator binds again is still visible: `bv` takes the lone
node's variables (`unwind x` over a `Project` that hides an `x` of the same id). -/
theorem bv_rebinding_kept :
    bv (.unwind x [.int 0] (.project [(x, .lit (.int 0))] .unit)) = [x, x] := rfl

/-! ## A general fact the fix can build on -/

/-- `forRows` of a step that never changes the graph does not change it. -/
theorem forRows_keeps (f : Row → G → Res) (hf : ∀ x g rs g', f x g = .ok (rs, g') → g' = g) :
    ∀ xs g rs g', forRows f xs g = .ok (rs, g') → g' = g
  | [], g, rs, g', h => by simp [forRows] at h; exact h.2.symm
  | x :: xs, g, rs, g', h => by
    simp only [forRows, bind, Except.bind] at h
    rcases hfx : f x g with e | ⟨ys, g1⟩ <;> rw [hfx] at h
    · cases h
    · try simp only at h
      rcases hr : forRows f xs g1 with e | ⟨zs, g2⟩ <;> rw [hr] at h
      · cases h
      · simp [pure, Except.pure] at h
        rw [← h.2, forRows_keeps f hf xs g1 zs g2 hr, hf x g ys g1 hfx]

/-- A plan with no `Create`/`Merge` leaves the graph unchanged, so between
write-free plans `EffectSound` reduces to the rows criterion: the push-down
theorems of `Basic` carry over to read-only plans. -/
theorem run_readonly : ∀ (op : Op) (arg : Row) (g : G) rs g',
    hasWrite op = false → run arg op g = .ok (rs, g') → g' = g := by
  intro op
  induction op with
  | argument | unit =>
    intro arg g rs g' _ h; simp [run] at h; exact h.2.symm
  | create | merge => intro _ _ _ _ hw; simp [hasWrite] at hw
  | apply l r ihl ihr =>
    intro arg g rs g' hw h
    simp only [hasWrite, Bool.or_eq_false_iff] at hw
    simp only [run, bind, Except.bind] at h
    rcases hl : run arg l g with e | ⟨xs, g1⟩ <;> rw [hl] at h
    · cases h
    · try simp only at h
      rw [forRows_keeps _ (fun x g ys g' hx => by
          try simp only [bind, Except.bind] at hx
          rcases hr : run x r g with e | ⟨zs, g2⟩ <;> rw [hr] at hx
          · cases hx
          · simp [pure, Except.pure] at hx; rw [← hx.2]; exact ihr x g zs g2 hw.2 hr) xs g1 rs g' h]
      exact ihl arg g xs g1 hw.1 hl
  | optApply vs l r ihl ihr =>
    intro arg g rs g' hw h
    simp only [hasWrite, Bool.or_eq_false_iff] at hw
    simp only [run, bind, Except.bind] at h
    rcases hl : run arg l g with e | ⟨xs, g1⟩ <;> rw [hl] at h
    · cases h
    · try simp only at h
      rw [forRows_keeps _ (fun x g ys g' hx => by
          try simp only [bind, Except.bind] at hx
          rcases hr : run x r g with e | ⟨zs, g2⟩ <;> rw [hr] at hx
          · cases hx
          · simp [pure, Except.pure] at hx; rw [← hx.2]; exact ihr x g zs g2 hw.2 hr) xs g1 rs g' h]
      exact ihl arg g xs g1 hw.1 hl
  | commit c ih => intro arg g rs g' hw h; exact ih arg g rs g' hw h
  | project _ c ih | filter _ c ih | unwind _ _ c ih | allNodeScan _ c ih | labelScan _ _ c ih
  | condTraverse _ _ _ _ c ih | hop _ _ _ _ c ih | optional _ c ih | aggregate _ _ c ih =>
    intro arg g rs g' hw h
    simp only [run, bind, Except.bind] at h
    rcases hc : run arg c g with e | ⟨xs, g1⟩ <;> rw [hc] at h
    · cases h
    · try simp only at h
      first
      | (rcases hm : List.mapM (evalBs _) xs with e | ys <;> rw [hm] at h
         · cases h
         · simp [pure, Except.pure] at h; rw [← h.2]; exact ih arg g xs g1 hw hc)
      | (rcases hm : filterRows _ xs with e | ys <;> rw [hm] at h
         · cases h
         · simp [pure, Except.pure] at h; rw [← h.2]; exact ih arg g xs g1 hw hc)
      | (rcases hm : aggRows _ _ xs with e | ys <;> rw [hm] at h
         · cases h
         · simp [pure, Except.pure] at h; rw [← h.2]; exact ih arg g xs g1 hw hc)
      | (simp [pure, Except.pure] at h; rw [← h.2]; exact ih arg g xs g1 hw hc)

/-! ## #2556: select_scan_node re-orders a chain and lands an inline filter early

```
MATCH (x:Person {id:2}) WITH collect(x) AS fs UNWIND fs AS f
MATCH (f)<-[:HAS_CREATOR]-(post:Post), (post)-[:HAS_TAG]->(t:Tag {id:100}),
      (post)-[:HAS_TAG]->(tag:Tag)
RETURN count(post)
```
The planner emits the chain bottom-up `(post)->(f)`, `(post)->(t:Tag)`,
`Filter(t.id = 100)`, `(post)->(tag:Tag)` over `Unwind` (the inline-attr
Filter directly above the hop that binds `t`, `planner/mod.rs`).
`select_scan_node` then re-orders the chain (`select_scan_node.rs`):

* the best endpoint is `t`: `f` scores 3 (bound by `Unwind`), `t` 3
  (filtered 2 + labelled 1), and `t` wins on label cardinality (`f` has no
  label, so `u64::MAX`) (:849-873, `score_endpoint` );
* `best_pos = 1`, so the chain is rebuilt (:1179), on top of the kept outer
  child (`Unwind`, not a planner scan, :947-970);
* `initial_bound` is `{best} ∪ ids(child)` (:979-990). With the child kept,
  no scan for `t` is ever inserted, but `t` counts as bound;
* each inter-hop Filter is placed as soon as its ids are in `placed_bound`
  (:1202-1230): `t.id = 100` reads only `t`, "bound" from the start, so it
  lands right after the first hop, before the hop that binds `t`.

Ids are scope-local (live, a planner dump at fb3d516d0): `fs, f, post, t, tag`
are 0..4 of scope 1, the edges 5..7; `x` is 0 of scope 0. No id collides with
`t`, so the scope-blind ids of #3352 are not the cause here; the planted best
endpoint is. (In the issue's own query a pre-WITH `_anon_0` also has id 2 =
`post`, which additionally makes the first hop start from the unbound `post`;
that gives the "was List" error and is not modelled.)

| here | there (Rust at fb3d516d0) |
| --- | --- |
| `Hop` | a chain hop's `relationship` (alias, from, to), `rels` (:900-913) |
| `peelFilters`, `spine` | the chain walk through single-child Filters (:742-768) and the inter-CT Filters (:916-935) |
| `outAliases` | `collect_output_aliases` (:391-440) → `bound_vars` (:779-795) |
| `scoreE`, `cardE` | `score_endpoint` (:98-132) |
| `candidates`, `bestKey`, `maxByKey` | the endpoint candidates deduplicated by id (:810-833) and `max_by` (:849-873; Rust's `max_by` returns the last maximum) |
| `orderHops` | the greedy hop ordering (:996-1056): tier 1 both ends bound, else best-scoring new endpoint, lowest index on ties |
| `place` | the rebuild (:1196-1235): stack each hop, then every pending filter whose ids are all in `placed_bound` |
| `selectChain` | the `best_pos > 0` rebuild branch (:1179); other branches (bottom swap, leaf/scan child) return the plan unchanged |
| `ssCfg.main` / `ssCfg.fixed` | `initial_bound` with / without the best endpoint when the outer child is kept |
-/

abbrev Hop := Var × Node × Node

def BIG : Nat := 2 ^ 64

/-- `collect_output_aliases` (select_scan_node.rs), the kinds used
here; scans and `Filter` children give no bound vars (:779-795). -/
def outAliases : Op → List Nat
  | .unwind v _ _ => [v.id]
  | .aggregate keys cnt _ => (aggNames keys cnt).map Var.id
  | .project bs _ => bs.map (·.1.id)
  | _ => []

/-- `score_endpoint` (:98-132). `bound_vars` by bare id, `filtered` by
`(id, scope)`. -/
def scoreE (boundVars : List Nat) (filtered : List Var) (n : Node) : Nat :=
  (if boundVars.contains n.v.id then 3 else 0) + (if filtered.contains n.v then 2 else 0) +
    (if n.lbl.isSome then 1 else 0)

def cardE (cnt : Nat → Nat) (n : Node) : Nat :=
  match n.lbl with
  | some l => cnt l
  | none => BIG

/-- Lexicographic `≥` on keys. -/
def lexGe : List Nat → List Nat → Bool
  | a :: as, b :: bs => if a = b then lexGe as bs else decide (a > b)
  | _, _ => true

/-- `Iterator::max_by`: on ties the last maximal element. -/
def maxByKey {α : Type} (key : α → List Nat) : List α → Option α
  | [] => none
  | x :: xs => some (xs.foldl (fun best y => if lexGe (key y) (key best) then y else best) x)

def peelFilters : Op → List Expr × Op
  | .filter p c => let r := peelFilters c; (p :: r.1, r.2)
  | op => ([], op)

/-- The chain from its top hop: hops bottom-up, inter-hop filters, the child
of the bottom hop. -/
def spine : Nat → Op → List Hop × List Expr × Op
  | fuel + 1, .hop e fr to _ c =>
    match peelFilters c with
    | (ps, r@(.hop ..)) =>
      let (hs, fs, ch) := spine fuel r
      (hs ++ [(e, fr, to)], fs ++ ps, ch)
    | _ => ([(e, fr, to)], [], c)
  | _, op => ([], [], op)

/-- Endpoint candidates `(node, chain position, is_from)`, first occurrence of
each id (:810-833). -/
def candidates (hops : List Hop) : List (Node × Nat × Bool) :=
  let all := (hops.zipIdx).flatMap (fun hi => [(hi.1.2.1, hi.2, true), (hi.1.2.2, hi.2, false)])
  (all.foldl (fun (acc : List (Node × Nat × Bool) × List Nat) c =>
    if acc.2.contains c.1.v.id then acc else (acc.1 ++ [c], c.1.v.id :: acc.2)) ([], [])).1

/-- The `max_by` key of :849-873: score, runs-late, lower cardinality, lower
position, `from` side. -/
def bestKey (cnt : Nat → Nat) (bv : List Nat) (above all : List Var) (c : Node × Nat × Bool) :
    List Nat :=
  [scoreE bv all c.1, if above.contains c.1.v then 1 else 0, BIG - cardE cnt c.1, BIG - c.2.1,
   if c.2.2 then 1 else 0]

/-- The greedy ordering (:996-1056). Returns the oriented hops bottom-up with
their `transposed` flag, or `none` when no hop can start (`orderable = false`). -/
def orderHops (cnt : Nat → Nat) (bv : List Nat) (all : List Var) :
    Nat → List Nat → List Hop → Option (List (Hop × Bool))
  | _, _, [] => some []
  | 0, _, _ => none
  | fuel + 1, bound, pending =>
    let cands := (pending.zipIdx).filterMap (fun hi =>
      let fb := bound.contains hi.1.2.1.v.id
      let tb := bound.contains hi.1.2.2.v.id
      if !fb && !tb then none
      else if fb && tb then some (hi.2, [1, BIG, 0, BIG - hi.2])
      else
        let dest := if fb then hi.1.2.2 else hi.1.2.1
        some (hi.2, [0, scoreE bv all dest, BIG - cardE cnt dest, BIG - hi.2]))
    match maxByKey Prod.snd cands with
    | none => none
    | some (i, _) =>
      match pending[i]? with
      | none => none
      | some h =>
        let (h', tr) : Hop × Bool :=
          if bound.contains h.2.1.v.id then (h, false) else ((h.1, h.2.2, h.2.1), true)
        ((h', tr) :: ·) <$> orderHops cnt bv all fuel (h'.2.2.v.id :: h'.1.id :: bound) (pending.eraseIdx i)

/-- The rebuild (:1196-1235): stack the hops; after each, every pending filter
whose ids are all in `placed_bound` goes on top. A filter left over abandons
the rewrite (`none`). -/
def place : List (Hop × Bool) → Op → List Nat → List Expr → Option Op
  | [], sub, _, fs => if fs.isEmpty then some sub else none
  | (h, tr) :: hs, sub, bound, fs =>
    let sub := Op.hop h.1 h.2.1 h.2.2 tr sub
    let bound := h.2.2.v.id :: h.1.id :: bound
    let now := fs.filter (fun p => p.vars.all (fun v => bound.contains v.id))
    let later := fs.filter (fun p => !p.vars.all (fun v => bound.contains v.id))
    place hs (now.foldl (fun s p => .filter p s) sub) bound later

/-- Is the best endpoint seeded into `initial_bound` when the outer child is
kept? Main: yes (:979-990). A fix: only when a scan for it is inserted. -/
structure SsCfg where
  seedBest : Bool

def SsCfg.main : SsCfg := ⟨true⟩
def SsCfg.fixed : SsCfg := ⟨false⟩

/-- One chain whose bottom hop keeps an outer (non-scan) child: the
`best_pos > 0` rebuild branch. -/
def selectChain (cfg : SsCfg) (cnt : Nat → Nat) (above : List Var) (op : Op) : Op :=
  let (hops, fs, child) := spine 16 op
  let bv := outAliases child
  let all := above ++ fs.flatMap Expr.vars
  match maxByKey (bestKey cnt bv above all) (candidates hops) with
  | none => op
  | some (bn, pos, _) =>
    if pos = 0 then op else
    let ib := (if cfg.seedBest then [bn.v.id] else []) ++ (gv child).map Var.id
    match orderHops cnt bv all hops.length ib hops with
    | none => op
    | some ord => (place ord child ib fs).getD op

/-- The pass over a plan: the first chain met from the root, with the
variables of the Filters directly above it (`collect_filtered_vars` `above`,
:156-203). -/
def selectScan (cfg : SsCfg) (cnt : Nat → Nat) : Nat → List Var → Op → Op
  | 0, _, op => op
  | fuel + 1, above, op =>
    match op with
    | .hop .. => selectChain cfg cnt above op
    | .filter p c => .filter p (selectScan cfg cnt fuel (above ++ p.vars) c)
    | op => mapKids (fun _ k => selectScan cfg cnt fuel [] k) op

/-- What a Filter may read: the variables, by `(id, scope)`, that the rows
reaching it actually carry. `Project`/`Aggregate` reset the row. -/
def rowVars : Op → List Var
  | .argument | .unit => []
  | .project bs _ => bs.map Prod.fst
  | .aggregate keys cnt _ => aggNames keys cnt
  | .filter _ c | .commit c => rowVars c
  | .unwind v _ c | .allNodeScan v c | .labelScan v _ c | .create v c | .merge v c => v :: rowVars c
  | .condTraverse e fr _ _ c => [e, fr] ++ rowVars c
  | .hop e _ to _ c => [e, to.v] ++ rowVars c
  | .optional vs c => vs ++ rowVars c
  | .apply l r => rowVars l ++ rowVars r
  | .optApply vs l r => vs ++ rowVars l ++ rowVars r

/-- Every `Filter` reads only variables bound below it. -/
def filtersBound : Op → Bool
  | .argument | .unit => true
  | .filter p c => p.vars.all (fun v => (rowVars c).contains v) && filtersBound c
  | .project _ c | .unwind _ _ c | .allNodeScan _ c | .labelScan _ _ c | .condTraverse _ _ _ _ c
  | .hop _ _ _ _ c | .optional _ c | .aggregate _ _ c | .commit c | .create _ c | .merge _ c =>
    filtersBound c
  | .apply l r | .optApply _ l r => filtersBound l && filtersBound r

/-- **The property #2556 violates.** A plan rewrite never moves a Filter below
the operator that binds a variable it reads: every Filter of a plan whose
Filters all read bound variables still does after the rewrite. A fix proves it
for `selectScan` (and `pushFilters`). -/
def KeepsFiltersBound (pass : Op → Op) : Prop :=
  ∀ op, filtersBound op = true → filtersBound (pass op) = true

/-- Labels and graph of the issue (ids are node indices; `t.id = 100` is
`t = 4`, the one Tag with id 100). Nodes: 0 person, 1 f (both Person), 2 m1,
3 m2 (Post), 4 t1, 5 t2 (Tag). Edges: KNOWS 0→1; HAS_CREATOR 2→1, 3→1;
HAS_TAG 2→4, 2→5, 3→4. -/
def PERSON' : Nat := 0
def POST : Nat := 1
def TAG : Nat := 2
def g2556 : G :=
  ⟨6, [(0, PERSON'), (1, PERSON'), (2, POST), (3, POST), (4, TAG), (5, TAG)],
   [(0, 0, 1), (1, 2, 1), (2, 3, 1), (3, 2, 4), (4, 2, 5), (5, 3, 4)]⟩
/-- `label_node_count`: 2 Person, 2 Post, 2 Tag. -/
def cnt2556 : Nat → Nat := fun _ => 2

def xV : Var := ⟨0, 0⟩
def fsV : Var := ⟨0, 1⟩
def fV : Var := ⟨1, 1⟩
def postV : Var := ⟨2, 1⟩
def tV : Var := ⟨3, 1⟩
def tagV : Var := ⟨4, 1⟩
def e5 : Var := ⟨5, 1⟩
def e6 : Var := ⟨6, 1⟩
def e7 : Var := ⟨7, 1⟩
def cntV : Var := ⟨0, 2⟩

def fN : Node := ⟨fV, none⟩
def postN : Node := ⟨postV, some POST⟩
def tN : Node := ⟨tV, some TAG⟩
def tagN : Node := ⟨tagV, some TAG⟩

/-- `t.id = 100`. -/
def tFilter : Expr := .eq (.var tV) (.lit (.int 4))

/-- `… WITH collect(x) AS fs UNWIND fs AS f`: the one `x` is node 1, so `f`
ranges over `[1]` (collect/unwind of node lists is not modelled; `count(x)`
stands in for `collect(x)`, the same names and ids). -/
def child2556 : Op :=
  .unwind fV [.int 1]
    (.aggregate [] (some (fsV, .var xV)) (.filter (.eq (.var xV) (.lit (.int 1))) (.labelScan xV PERSON' .unit)))

/-- The planner's plan (the pattern's relationships, not transposed; the
Filter directly above the hop binding `t`). -/
def plan2556 : Op :=
  .aggregate [] (some (cntV, .var postV))
    (.hop e7 postN tagN false (.filter tFilter (.hop e6 postN tN false (.hop e5 postN fN false child2556))))

/-- The plan C runs (live C EXPLAIN shape): each hop from its bound end, the
filter above the hop that binds `t`. -/
def spec2556 : Op :=
  .aggregate [] (some (cntV, .var postV))
    (.hop e7 postN tagN false (.filter tFilter (.hop e6 postN tN false (.hop e5 fN postN true child2556))))

/-- The live Rust EXPLAIN: `Aggregate → (post)->(tag:Tag) → (post)->(t:Tag) →
Filter → (f)<-(post:Post) → Unwind`. -/
def opt2556 : Op :=
  .aggregate [] (some (cntV, .var postV))
    (.hop e7 postN tagN false (.hop e6 postN tN false (.filter tFilter (.hop e5 fN postN true child2556))))

theorem bug2556_plan : selectScan .main cnt2556 16 [] plan2556 = opt2556 := rfl

/-- Why: `t` is the best endpoint (score 3 like `f`, lower cardinality), and
it is seeded into `initial_bound` although no scan for it is built. -/
theorem bug2556_t_seeded :
    maxByKey (bestKey cnt2556 [fV.id] [] [tV]) (candidates (spine 16 (.hop e7 postN tagN false
      (.filter tFilter (.hop e6 postN tN false (.hop e5 postN fN false child2556))))).1) =
      some (tN, 1, false) ∧
    outAliases child2556 = [fV.id] ∧ tV.id ∉ (gv child2556).map Var.id := by decide

/-- **#2556.** The planner's plan has every Filter over a bound variable; after
`select_scan_node` `t.id = 100` sits below the hop that binds `t`. It reads
NULL, every row is dropped: `count(post)` = 0 where the C-shaped plan gives 3.
Live (fb3d516d0, this query): Rust 0, C 3. -/
theorem bug2556_filter_below_binding :
    filtersBound plan2556 = true ∧
    filtersBound (selectScan .main cnt2556 16 [] plan2556) = false ∧
    run [] spec2556 g2556 = .ok ([[(cntV, .int 3)]], g2556) ∧
    run [] (selectScan .main cnt2556 16 [] plan2556) g2556 = .ok ([[(cntV, .int 0)]], g2556) ∧
    ¬ KeepsFiltersBound (selectScan .main cnt2556 16 []) := by
  refine ⟨rfl, rfl, rfl, rfl, fun h => ?_⟩
  have := h plan2556 rfl
  rw [show filtersBound (selectScan .main cnt2556 16 [] plan2556) = false from rfl] at this
  cases this

/-- Not seeding the unscanned best endpoint orders the hops from `f`, then `t`
(filtered and labelled) before `tag`, and lands the filter right above `t`'s
hop: exactly the C plan. -/
theorem bug2556_fixed :
    selectScan .fixed cnt2556 16 [] plan2556 = spec2556 ∧
    filtersBound (selectScan .fixed cnt2556 16 [] plan2556) = true ∧
    run [] (selectScan .fixed cnt2556 16 [] plan2556) g2556 = .ok ([[(cntV, .int 3)]], g2556) :=
  ⟨rfl, rfl, rfl⟩

/-- `push_filters_down` is not the cause: on the planner's plan it leaves
`t.id = 100` above `t`'s hop (the only child of that hop binds no `t`, by id). -/
theorem bug2556_push_not_cause : pushFilters .main plan2556 = plan2556 := rfl

/-- #2556's control is unchanged too. -/
theorem pr3582_2556_push_not_cause : pushFilters .main plan2556 = plan2556 := rfl

end Falkor.Opt.PushPlan
