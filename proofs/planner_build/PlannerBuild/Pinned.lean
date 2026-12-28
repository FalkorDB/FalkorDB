import PlannerBuild.Stitch
import PlannerBuild.Misc
import PlannerBuild.Lift
import PlannerBuild.Nested
import PlannerBuild.PlanMatch2
import PlannerBuild.Ast2
/-!
# What mutation testing found unpinned

When a clause is dropped, when a traversal only checks two bound ends, and which node of a plan
the stitcher walks to.
-/
namespace PlannerBuild.Pinned
open PlannerBuild

/-! ### `is_redundant_optional_match` -/

/-- An `OPTIONAL MATCH` is dropped exactly when it is optional, has no relationship and no named
path, and names at least one node, all of them already bound. -/
theorem isRedundantOptional_iff (c : RedOpt) :
    isRedundantOptional c = true ↔
      c.optional = true ∧ c.rels = 0 ∧ c.paths = 0 ∧ c.nodes ≠ [] ∧ ∀ n ∈ c.nodes, n ∈ c.visited := by
  simp [isRedundantOptional, and_assoc]

/-! ### Walking a plan -/

/-- `is_saturated_apply`: an `Apply` that already has at least two children. -/
theorem saturated_iff (p : Plan) : saturated p = true ↔ p.op = .apply ∧ 2 ≤ p.cs.length := by
  obtain ⟨op, cs⟩ := p
  cases op <;> rcases cs with _ | ⟨a, _ | ⟨b, cs⟩⟩ <;> simp [saturated, Plan.op, Plan.cs]

/-- A `ForEach` whose two children are the comprehension chain and the body, and an `Unwind`
whose only child is the chain, are both stitched below the chain. -/
theorem descendOne_into_chain (e x : Nat) (chain : List Plan) (body : Plan) :
    descendOne (.node (.forEach e x) [.node .apply chain, body]) =
      0 :: satChain (.node .apply chain) ∧
    descendOne (.node (.unwind e x) [.node .apply chain]) = 0 :: satChain (.node .apply chain) := by
  simp [descendOne, clauseMin, isApply, Plan.op]

/-- A Cartesian Product, bare or below a filter, joins components. -/
theorem joinsComponents_cartesian (f : Nat) (cs : List Plan) :
    joinsComponents (.node .cartesian cs) = true ∧
    joinsComponents (.node (.filter f) [.node .cartesian cs]) = true := by
  have h : branchWalk (.node .cartesian cs) = [] := by cases cs <;> simp [branchWalk, isApply]
  constructor
  · simp [joinsComponents, h, Plan.get]
  · have h2 : branchWalk (.node (.filter f) [.node .cartesian cs]) = [0] := by
      rw [branchWalk]; simp [h]
    simp [joinsComponents, h2, Plan.get]

/-- A plan from `UNWIND` or a projection must be wrapped in `Apply` when it lands under a
Cartesian Product; a filter or semi-apply with no input must not. -/
theorem needsApplyWrapping_cases (p e x : Nat) (cs : List Plan) :
    needsApplyWrapping (.node (.unwind e x) cs) = true ∧
    needsApplyWrapping (.node (.project p) cs) = true ∧
    needsApplyWrapping (.node (.filter p) []) = false ∧
    needsApplyWrapping (.node .semiApply []) = false := by
  simp [needsApplyWrapping]

/-! ### Inline attributes and loop variables -/

open PlannerBuild.E in
/-- Inline attributes read a bound variable exactly when some node's or some relationship's
map mentions one. -/
theorem attrsReadVisited_iff (st : MSt) (comps : List Comp) :
    attrsReadVisited st comps = true ↔
      ∃ c ∈ comps,
        (∃ n ∈ c.nodes, ∃ kv ∈ n.attrs, ∃ v, D.var v ∈ E.nodes kv.2 ∧ st.bound v = true) ∨
        (∃ r ∈ c.rels, ∃ kv ∈ r.attrs, ∃ v, D.var v ∈ E.nodes kv.2 ∧ st.bound v = true) := by
  have h : ∀ e : Ex, (E.nodes e).any (fun d => match d with | .var v => st.bound v | _ => false)
      = true ↔ ∃ v, D.var v ∈ E.nodes e ∧ st.bound v = true := by
    intro e
    rw [List.any_eq_true]
    constructor
    · rintro ⟨d, hd, hb⟩
      cases d <;> simp at hb
      exact ⟨_, hd, hb⟩
    · rintro ⟨v, hv, hb⟩
      exact ⟨_, hv, hb⟩
  simp only [attrsReadVisited, List.any_eq_true (l := comps), Bool.or_eq_true]
  simp only [List.any_eq_true (p := fun n : E.QN => _), List.any_eq_true (p := fun r : E.QR => _),
    List.any_eq_true (p := fun kv : String × Ex => _)]
  exact exists_congr fun c => and_congr_right fun _ => or_congr
    (exists_congr fun n => and_congr_right fun _ => exists_congr fun kv =>
      and_congr_right fun _ => h kv.2)
    (exists_congr fun r => and_congr_right fun _ => exists_congr fun kv =>
      and_congr_right fun _ => h kv.2)

open PlannerBuild.E in
/-- `loop_vars`: a comprehension or quantifier binds its variable from the second child on,
`reduce` binds its two from the third. -/
theorem binds_scope (v acc it : E.V) :
    binds (.listComp v) = ([v], some 1) ∧ binds (.quant v) = ([v], some 1) ∧
    binds (.reduce acc it) = ([acc, it], some 2) ∧
    inScope (some 1) 0 = false ∧ inScope (some 1) 1 = true := by
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ### `plan_match`: checking two bound ends instead of expanding -/

open PlannerBuild.E in
/-- A later fixed hop between two different nodes expands, unless both ends are already bound,
and then it only checks the edge. -/
theorem chainOp_fixed (st : MSt) (c : Comp) (lw : LW) (res : MP) (r : E.QR)
    (hk : r.kind = .fixed) (hne : r.frm.alias.id ≠ r.to.alias.id) :
    chainOp st c lw res r =
      if st.bound r.frm.alias = true ∧ st.bound r.to.alias = true
      then .expandInto (opRel r) (opEmit c lw r) [res]
      else .condTr (opRel r) (opEmit c lw r) [res] := by
  simp [chainOp, hk, hne]

open PlannerBuild.E in
/-- A later variable-length hop is `expand into` exactly when its ends are two different nodes,
both bound. -/
theorem chainOp_varLen (st : MSt) (c : Comp) (lw : LW) (res : MP) (r : E.QR)
    (hk : r.kind = .varLen) :
    ∃ into, chainOp st c lw res r = .cvlt (opRel r) into none [res] ∧
      (into = true ↔ r.frm.alias.id ≠ r.to.alias.id ∧ st.bound r.frm.alias = true ∧
        st.bound r.to.alias = true) := by
  refine ⟨_, by simp only [chainOp, hk]; rfl, ?_⟩
  simp [and_assoc]

open PlannerBuild.E in
/-- The first variable-length hop from a bound node is `expand into` exactly when the other end
is a different node and bound too; from an unbound node it scans and never is. -/
theorem firstOp_varLen (st : MSt) (c : Comp) (lw : LW) (r : E.QR) (hk : r.kind = .varLen) :
    (st.bound r.frm.alias = true → ∃ into, firstOp st c lw r = .cvlt (opRel r) into none [] ∧
      (into = true ↔ r.frm.alias.id ≠ r.to.alias.id ∧ st.bound r.to.alias = true)) ∧
    (st.bound r.frm.alias = false →
      firstOp st c lw r = .cvlt (opRel r) false none [scanOf (opRel r).frm]) := by
  constructor
  · intro h
    refine ⟨_, by simp only [firstOp, hk, h, ite_true]; rfl, ?_⟩
    simp
  · intro h
    simp [firstOp, hk, h]

open PlannerBuild.E in
/-- A named path is bound by the traversal itself only when it is exactly one variable-length
hop, written `from`, relationship, `to`. -/
theorem elidable_iff (rels : List E.QR) (p : E.V × List E.V) :
    elidable rels p = true ↔
      ∃ r, rels = [r] ∧ r.kind = .varLen ∧
        p.2.map E.V.id = [r.frm.alias.id, r.alias.id, r.to.alias.id] := by
  rcases rels with _ | ⟨r, _ | ⟨s, rs⟩⟩ <;> simp [elidable]

/-! ### Connected components -/

open PlannerBuild.Ast in
/-- A relationship that touches neither side of a node adds nothing to that node's component. -/
theorem relStep_untouched (dfsF : Ast.QN → List Nat → Ast.QG → List Nat × Ast.QG) (n : Ast.QN)
    (acc : List Nat × Ast.QG) (r : Ast.QR) (h1 : r.frm.alias.id ≠ n.alias.id)
    (h2 : r.to.alias.id ≠ n.alias.id) : relStep dfsF n acc r = acc := by
  simp [relStep, h1, h2]

open PlannerBuild.Ast in
/-- A path joins a component only once all of its variables are in it. -/
theorem pathStep_incomplete (acc : List Nat × Ast.QG) (p : Ast.QP)
    (h : ∃ v ∈ p.vars, v.id ∉ acc.1) : pathStep acc p = acc := by
  obtain ⟨v, hv, hn⟩ := h
  have : p.vars.all (fun v => acc.1.contains v.id) = false := by
    rw [List.all_eq_false]
    exact ⟨v, hv, by simpa using hn⟩
  unfold pathStep
  rw [this]
  simp

/-! ### `UNION` -/

open PlannerBuild.Ast in
/-- A `UNION` whose branches name their columns differently is rejected, and one whose branches
agree passes this check. -/
theorem union_columns (bs : List Ast.QC) (c0 : List String) (more : List (List String))
    (rest : List Ast.QC) (h : validateAll bs = .ok ()) :
    ((∃ c ∈ more, c ≠ c0) → innerValidate (.union bs (c0 :: more)) rest
      = .error "All sub queries in a UNION must have the same column names.") ∧
    ((∀ c ∈ more, c = c0) → innerValidate (.union bs (c0 :: more)) rest = .ok ()) := by
  constructor
  · rintro ⟨c, hc, hne⟩
    have : more.all (· == c0) = false := by
      rw [List.all_eq_false]; exact ⟨c, hc, by simpa using hne⟩
    rw [innerValidate, h]
    simp [Except.bind, this]
  · intro heq
    have : more.all (· == c0) = true := by
      rw [List.all_eq_true]; intro c hc; simpa using heq c hc
    rw [innerValidate, h]
    simp [Except.bind, this]

end PlannerBuild.Pinned
