/-
# Plan-depth caps and stack sizing (#3305)

`planner/mod.rs`: `stack_size_for`, `with_plan_stack`, `split_filters`, `PathBound`,
`optimizer_depth_bound`, `with_optimizer_stack`, `Planner::check_depth`,
`Planner::check_height`.

| here | there |
| --- | --- |
| `Ex` | a `Filter`'s predicate as `split_filters` reads it: `And`, `Or`, anything else |
| `K` | what `optimizer_depth_bound` reads of an operator: `Filter` (with `split_filters` of its predicate), `blocks_filters` (push_filters_down.rs), `CartesianProduct`, other |
| `PT` | `DynTree<IR>`, with only its `K` kept per node |
| `PB` | `PathBound` (`levels`, `splits`, `places`, `nesting`); `PB.total`, `PB.max`, `PB.filter` its methods |
| `PT.size` | `plan.len()` (node count) |
| `PT.height` | orx-tree `height()` (edges on the longest root-to-leaf path; a leaf is 0) |
| `PT.path`, `PT.bound` | `optimizer_depth_bound`: its pre-order / reverse fold in recursive form, each subtree's `PathBound` folded into its parent with `max`; the bound is the root's `total()` |
| `stackSizeFor` | `stack_size_for` (saturating `usize` arithmetic) |
| `planStack`, `optStack` | the stack `with_plan_stack` / `with_optimizer_stack` reserve: `none` runs `f` on the caller's stack |
| `checkDepth`, `checkHeight` | `Planner::check_depth`, `Planner::check_height` |

The `PathBound` fields are `Nat`: they are bounded by the plan's size and its predicates'
conjunct count (`bound_le_size8`), far from `usize::MAX`. `instr` is `INSTRUMENTED_FRAMES`
(`cfg!(debug_assertions)`). `stacker::grow(n, f)` (a third-party crate) runs `f` on a fresh
stack of `n` bytes and returns its result, so the result of both wrappers is `f ()` either
way (`withPlanStack_eq`, `withOptimizerStack_eq`); what differs is the stack reserved.
-/
namespace PlannerBuild.PlanStack

/-- A `Filter`'s predicate, as far as `split_filters` reads it. -/
inductive Ex where
  | and (cs : List Ex)
  | or
  | other

mutual
-- RUST graph/src/planner/mod.rs `split_filters` [PROVEN] PlanStack.Ex.split (And: sum over its children, Or: 2, else 1): split_and_others, split_or, split_pos_of_ne
/-- `split_filters`. -/
def Ex.split : Ex → Nat
  | .and cs => Ex.splitL cs
  | .or => 2
  | .other => 1
def Ex.splitL : List Ex → Nat
  | [] => 0
  | c :: cs => Ex.split c + Ex.splitL cs
end

theorem Ex.splitL_others (k : Nat) : Ex.splitL (List.replicate k .other) = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate, Ex.splitL, Ex.split, ih]; omega

/-- An `And` of `k` plain conjuncts splits into `k` filters. -/
theorem split_and_others (k : Nat) : (Ex.and (List.replicate k .other)).split = k := by
  simp [Ex.split, Ex.splitL_others]

/-- An `OR` splits into two: itself, and what it implies for the input below. -/
theorem split_or : Ex.or.split = 2 := rfl

/-- Anything but an `And` leaves at least one filter. -/
theorem split_pos_of_ne (e : Ex) (h : ∀ cs, e ≠ .and cs) : 1 ≤ e.split := by
  cases e with
  | and cs => exact absurd rfl (h cs)
  | or => decide
  | other => decide

/-- What `optimizer_depth_bound` reads of an operator. -/
inductive K where
  /-- `IR::Filter(expr)`, `s = split_filters(expr)`. -/
  | filter (s : Nat)
  /-- `blocks_filters(ir)`. -/
  | block
  /-- `IR::CartesianProduct`. -/
  | cp
  | other

inductive PT where
  | node (k : K) (cs : List PT)

mutual
def PT.size : PT → Nat
  | .node _ cs => 1 + PT.sizeL cs
def PT.sizeL : List PT → Nat
  | [] => 0
  | c :: cs => PT.size c + PT.sizeL cs
end

mutual
/-- Edges on the longest root-to-leaf path. -/
def PT.height : PT → Nat
  | .node _ [] => 0
  | .node _ (c :: cs) => 1 + PT.heightL (c :: cs)
def PT.heightL : List PT → Nat
  | [] => 0
  | c :: cs => max (PT.height c) (PT.heightL cs)
end

/-- `LEVELS_PER_CP_BRANCH`. -/
def levelsPerCpBranch : Nat := 3

/-- `PathBound`. -/
structure PB where
  levels : Nat
  splits : Nat
  places : Nat
  nesting : Nat

/-- `PathBound::default()`. -/
def PB.zero : PB := ⟨0, 0, 0, 0⟩

-- RUST graph/src/planner/mod.rs `PathBound::total` [PROVEN] PlanStack.PB.total: PB.total_le_splits, PB.total_le_places (splits <= places, which every path keeps: PT.path_wf), PB.levels_le_total
/-- `PathBound::total`. -/
def PB.total (p : PB) : Nat := p.levels + p.splits

-- RUST graph/src/planner/mod.rs `PathBound::max` [PROVEN] PlanStack.PB.max: PB.max_comm, PB.max_assoc (the fold order of optimizer_depth_bound does not matter), PB.max_zero
/-- `PathBound::max`. -/
def PB.max (a b : PB) : PB :=
  ⟨Max.max a.levels b.levels, Max.max a.splits b.splits, Max.max a.places b.places,
    Max.max a.nesting b.nesting⟩

-- RUST graph/src/planner/mod.rs `PathBound::filter` [PROVEN] PlanStack.PB.filter: PB.filter_wf (split-off filters never exceed the places below: splits <= places kept), PB.filter_levels_nesting (levels + nesting unchanged: nesting only turns into levels), PB.filter_nested_le (at most 3 levels per filter part)
/-- `PathBound::filter`: a `Filter` that can be split into `f` filters on top of the path. -/
def PB.filter (p : PB) (f : Nat) : PB :=
  let nested := min p.nesting (levelsPerCpBranch * f)
  ⟨p.levels + nested, min (p.splits + (f - 1)) p.places, p.places, p.nesting - nested⟩

theorem PB.levels_le_total (p : PB) : p.levels ≤ p.total := by unfold PB.total; omega
theorem PB.total_le_splits (p : PB) : p.total ≤ p.levels + p.splits := by unfold PB.total; omega
theorem PB.total_le_places (p : PB) (h : p.splits ≤ p.places) : p.total ≤ p.levels + p.places := by
  unfold PB.total; omega

theorem PB.filter_wf (p : PB) (f : Nat) : (p.filter f).splits ≤ (p.filter f).places := by
  unfold PB.filter; simp only; omega
theorem PB.filter_levels_nesting (p : PB) (f : Nat) :
    (p.filter f).levels + (p.filter f).nesting = p.levels + p.nesting := by
  unfold PB.filter; simp only; omega
theorem PB.filter_nested_le (p : PB) (f : Nat) :
    (p.filter f).levels ≤ p.levels + levelsPerCpBranch * f := by
  unfold PB.filter; simp only; omega

theorem PB.max_comm (a b : PB) : a.max b = b.max a := by
  unfold PB.max; congr 1 <;> omega
theorem PB.max_assoc (a b c : PB) : (a.max b).max c = a.max (b.max c) := by
  unfold PB.max; congr 1 <;> simp only <;> omega
theorem PB.max_wf (a b : PB) (ha : a.splits ≤ a.places) (hb : b.splits ≤ b.places) :
    (a.max b).splits ≤ (a.max b).places := by
  unfold PB.max; simp only; omega
theorem PB.max_zero (a : PB) : a.max PB.zero = a := by
  cases a; unfold PB.max PB.zero; congr 1 <;> simp only <;> omega

/-- One node of `optimizer_depth_bound`'s fold: `below` is the worst child path
(`PathBound::default()` on a leaf), `n` the node's child count. -/
def step (k : K) (n : Nat) (below : PB) : PB :=
  let p : PB := if n = 0 then below else { below with levels := below.levels + 1 }
  match k with
  | .filter s => p.filter s
  | .block => ⟨p.total, 0, 0, 0⟩
  | .cp => { p with places := p.places + (1 + levelsPerCpBranch * n),
                    nesting := p.nesting + levelsPerCpBranch * n }
  | .other => { p with places := p.places + 1 }

mutual
-- RUST graph/src/planner/mod.rs `optimizer_depth_bound` [PROVEN] PlanStack.PT.bound/PT.path (recursive form of the pre-order/reverse fold: step per node, PB.max over children, root's PB.total): height_le_bound, bound_filter_leaf_capped, bound_filter_over_block, filterChain_bound, bound_noCP (no CartesianProduct, no split Filter: = height), bound_le_size (bound+4 <= 4*len + Filter allowance), bound_le_size8 (bound+7 <= 8*len), bound_le_growth, PT.path_wf, bound_cp_leaves (CP of n leaves, no filter: 1), bound_filter_cp_leaves (s-conjunct Filter over it: 2+3*min(n,s)), bound_filter_over_block_cp
/-- The `PathBound` `optimizer_depth_bound` computes for a subtree. -/
def PT.path : PT → PB
  | .node k cs => step k cs.length (PT.pathL cs)
def PT.pathL : List PT → PB
  | [] => PB.zero
  | c :: cs => (PT.path c).max (PT.pathL cs)
end

/-- `optimizer_depth_bound`. -/
def PT.bound (t : PT) : Nat := t.path.total

/-- `MAX_PLAN_DEPTH`. -/
def maxPlanDepth : Nat := 10000
/-- `MAX_GROWTH`: `2 * (1 + LEVELS_PER_CP_BRANCH)`. -/
def maxGrowth : Nat := 2 * (1 + levelsPerCpBranch)
/-- `SHALLOW_PLAN`. -/
def shallowPlan (instr : Bool) : Nat := if instr then 32 else 128
/-- `STACK_PER_LEVEL`. -/
def stackPerLevel (instr : Bool) : Nat := if instr then 64 * 1024 else 16 * 1024
/-- `STACK_BASE`. -/
def stackBase : Nat := 1024 * 1024
/-- `usize::MAX` (64-bit). -/
def usizeMax : Nat := 2 ^ 64 - 1

/-- `saturating_add` / `saturating_mul` on `usize`. -/
def satAdd (a b : Nat) : Nat := min (a + b) usizeMax
def satMul (a b : Nat) : Nat := min (a * b) usizeMax

/-- `stack_size_for`. -/
def stackSizeFor (instr : Bool) (levels : Nat) : Nat :=
  satAdd stackBase (satMul levels (stackPerLevel instr))

/-- `with_plan_stack`: the stack it reserves (`none`: `f` runs right here). -/
def planStack (instr : Bool) (t : PT) : Option Nat :=
  if t.size ≤ shallowPlan instr then none
  else if t.height ≤ shallowPlan instr then none
  else some (stackSizeFor instr t.height)

/-- `with_optimizer_stack`: the stack it reserves. -/
def optStack (instr : Bool) (t : PT) : Option Nat :=
  if t.size * maxGrowth ≤ shallowPlan instr then none
  else if t.bound ≤ shallowPlan instr then none
  else some (stackSizeFor instr t.bound)

/-- `stacker::grow(n, f)`: runs `f` on a fresh `n`-byte stack and returns its value. -/
def grow {R : Type} (_n : Nat) (f : Unit → R) : R := f ()

def runOn {R : Type} (s : Option Nat) (f : Unit → R) : R :=
  match s with
  | none => f ()
  | some n => grow n f

def withPlanStack {R : Type} (instr : Bool) (t : PT) (f : Unit → R) : R := runOn (planStack instr t) f
def withOptimizerStack {R : Type} (instr : Bool) (t : PT) (f : Unit → R) : R := runOn (optStack instr t) f

/-- `TOO_DEEP` followed by the cap. -/
def tooDeep : String := "Query nesting exceeds the maximum depth of " ++ toString maxPlanDepth

/-- `Planner::check_depth`. -/
def checkDepth (instr : Bool) (t : PT) : Except String Unit :=
  if t.size > shallowPlan instr && t.bound > maxPlanDepth then .error tooDeep else .ok ()

/-- `Planner::check_height`. -/
def checkHeight (t : PT) : Except String Unit :=
  if t.height > maxPlanDepth then .error tooDeep else .ok ()

/-! ## The wrappers are transparent -/

-- RUST graph/src/planner/mod.rs `with_plan_stack` [PROVEN] PlanStack.withPlanStack/planStack (stacker::grow modelled as running f on a fresh n-byte stack): withPlanStack_eq (result = f()), planStack_spec (grows only past SHALLOW_PLAN, base + height*per-level)
theorem withPlanStack_eq {R : Type} (instr : Bool) (t : PT) (f : Unit → R) :
    withPlanStack instr t f = f () := by
  unfold withPlanStack runOn grow; split <;> rfl

-- RUST graph/src/planner/mod.rs `with_optimizer_stack` [PROVEN] PlanStack.withOptimizerStack/optStack: withOptimizerStack_eq (result = f()), optStack_spec (after check_depth: base + bound*per-level >= what the height needs), optStack_none_iff (the len()*MAX_GROWTH shortcut is sound, via bound_le_growth)
theorem withOptimizerStack_eq {R : Type} (instr : Bool) (t : PT) (f : Unit → R) :
    withOptimizerStack instr t f = f () := by
  unfold withOptimizerStack runOn grow; split <;> rfl

/-! ## `stack_size_for` -/

-- RUST graph/src/planner/mod.rs `stack_size_for` [PROVEN] PlanStack.stackSizeFor: stackSizeFor_exact (no saturation up to MAX_PLAN_DEPTH: base + levels*per-level), stackSizeFor_mono
/-- No saturation up to `MAX_PLAN_DEPTH` levels: the base plus the per-level share. -/
theorem stackSizeFor_exact (instr : Bool) (levels : Nat) (h : levels ≤ maxPlanDepth) :
    stackSizeFor instr levels = stackBase + levels * stackPerLevel instr := by
  unfold stackSizeFor satAdd satMul usizeMax stackBase stackPerLevel
  unfold maxPlanDepth at h
  cases instr <;> simp <;> omega

theorem stackSizeFor_mono (instr : Bool) {a b : Nat} (h : a ≤ b) :
    stackSizeFor instr a ≤ stackSizeFor instr b := by
  unfold stackSizeFor satAdd satMul
  have := Nat.mul_le_mul_right (stackPerLevel instr) h
  omega

/-! ## `optimizer_depth_bound` -/

theorem PT.size_pos : ∀ t : PT, 1 ≤ t.size
  | .node _ cs => by simp [PT.size]

theorem PT.sizeL_ge_length : ∀ l : List PT, l.length ≤ PT.sizeL l
  | [] => by simp [PT.sizeL]
  | c :: cs => by
    simp only [PT.sizeL, List.length_cons]
    have := PT.size_pos c; have := PT.sizeL_ge_length cs; omega

/-- A node never lowers the levels of the path below it, and adds one if it has children. -/
theorem step_levels (k : K) (n : Nat) (b : PB) (hn : 1 ≤ n) :
    b.levels + 1 ≤ (step k n b).levels := by
  have : n ≠ 0 := by omega
  cases k <;> simp [step, this, PB.total, PB.filter] <;> omega

theorem step_leaf_levels (k : K) : (step k 0 PB.zero).levels = 0 := by
  cases k <;> simp [step, PB.zero, PB.total, PB.filter]

theorem step_wf (k : K) (n : Nat) (b : PB) (h : b.splits ≤ b.places) :
    (step k n b).splits ≤ (step k n b).places := by
  cases k
  · exact PB.filter_wf _ _
  all_goals (by_cases hn : n = 0 <;> simp [step, hn] <;> omega)

mutual
/-- Every path keeps `splits ≤ places`: split-off filters only land on places below. -/
theorem PT.path_wf : ∀ t : PT, t.path.splits ≤ t.path.places
  | .node k cs => step_wf k cs.length _ (PT.pathL_wf cs)
theorem PT.pathL_wf : ∀ l : List PT, (PT.pathL l).splits ≤ (PT.pathL l).places
  | [] => by simp [PT.pathL, PB.zero]
  | c :: cs => PB.max_wf _ _ (PT.path_wf c) (PT.pathL_wf cs)
end

mutual
theorem PT.height_le_levels : ∀ t : PT, t.height ≤ t.path.levels
  | .node _ [] => by simp [PT.height]
  | .node k (c :: cs) => by
    have h1 := PT.heightL_le_levelsL (c :: cs)
    have h2 := step_levels k (c :: cs).length (PT.pathL (c :: cs)) (by simp)
    simp only [PT.height, PT.path]; omega
theorem PT.heightL_le_levelsL : ∀ l : List PT, PT.heightL l ≤ (PT.pathL l).levels
  | [] => by simp [PT.heightL]
  | c :: cs => by
    have := PT.height_le_levels c; have := PT.heightL_le_levelsL cs
    simp only [PT.heightL, PT.pathL, PB.max]; omega
end

/-- The bound never falls below the plan's own height. -/
theorem PT.height_le_bound (t : PT) : t.height ≤ t.bound :=
  Nat.le_trans (PT.height_le_levels t) (PB.levels_le_total _)

/-- No `CartesianProduct`, and no `Filter` that splits into two or more. -/
def K.noCP : K → Prop
  | .cp => False
  | .filter s => s ≤ 1
  | _ => True

mutual
def PT.noCP : PT → Prop
  | .node k cs => K.noCP k ∧ PT.noCPL cs
def PT.noCPL : List PT → Prop
  | [] => True
  | c :: cs => PT.noCP c ∧ PT.noCPL cs
end

theorem step_noCP (k : K) (n : Nat) (b : PB) (hk : K.noCP k) (hs : b.splits = 0)
    (hz : b.nesting = 0) :
    (step k n b).levels = (if n = 0 then b.levels else b.levels + 1) ∧
      (step k n b).splits = 0 ∧ (step k n b).nesting = 0 := by
  cases k with
  | cp => exact absurd hk id
  | filter s =>
    simp only [K.noCP] at hk
    by_cases hn : n = 0 <;> simp [step, hn, hs, hz, PB.filter] <;> omega
  | block => by_cases hn : n = 0 <;> simp [step, hn, hs, PB.total]
  | other => by_cases hn : n = 0 <;> simp [step, hn, hs, hz]

mutual
theorem PT.path_noCP : ∀ t : PT, t.noCP →
    t.path.levels = t.height ∧ t.path.splits = 0 ∧ t.path.nesting = 0
  | .node k [], h => by
    have := step_noCP k 0 PB.zero h.1 rfl rfl
    simp only [PT.path, PT.pathL, List.length_nil, PT.height] at *
    simp [PB.zero] at this; exact this
  | .node k (c :: cs), h => by
    have hl := PT.pathL_noCP (c :: cs) h.2
    have := step_noCP k (c :: cs).length (PT.pathL (c :: cs)) h.1 hl.2.1 hl.2.2
    simp only [PT.path, PT.height, List.length_cons] at *
    simp at this; omega
theorem PT.pathL_noCP : ∀ l : List PT, PT.noCPL l →
    (PT.pathL l).levels = PT.heightL l ∧ (PT.pathL l).splits = 0 ∧ (PT.pathL l).nesting = 0
  | [], _ => by simp [PT.pathL, PT.heightL, PB.zero]
  | c :: cs, h => by
    have h1 := PT.path_noCP c h.1; have h2 := PT.pathL_noCP cs h.2
    simp only [PT.pathL, PT.heightL, PB.max]; omega
end

/-- A plan with no `CartesianProduct` and no split `Filter` gets no allowance: the bound
is its height. -/
theorem PT.bound_noCP (t : PT) (h : t.noCP) : t.bound = t.height := by
  have := PT.path_noCP t h
  unfold PT.bound PB.total; omega

/-- A node's `Filter` split allowance: `split_filters(expr) - 1` (`saturating_sub`). -/
def K.fx : K → Nat
  | .filter s => s - 1
  | _ => 0

mutual
/-- Total `Filter` split allowance in the plan. -/
def PT.fxSum : PT → Nat
  | .node k cs => K.fx k + PT.fxSumL cs
def PT.fxSumL : List PT → Nat
  | [] => 0
  | c :: cs => PT.fxSum c + PT.fxSumL cs
end

theorem step_inv4 (k : K) (n : Nat) (b : PB) (hn : 1 ≤ n) :
    (step k n b).levels + (step k n b).splits + (step k n b).nesting ≤
      b.levels + b.splits + b.nesting + 1 + levelsPerCpBranch * n + K.fx k := by
  have : n ≠ 0 := by omega
  cases k <;> simp [step, this, PB.total, K.fx, PB.filter] <;> omega

theorem step_leaf_inv4 (k : K) :
    (step k 0 PB.zero).levels + (step k 0 PB.zero).splits + (step k 0 PB.zero).nesting
      ≤ K.fx k := by
  cases k <;> simp [step, PB.zero, PB.total, K.fx, PB.filter, levelsPerCpBranch] <;> omega

mutual
theorem PT.inv4 : ∀ t : PT,
    t.path.levels + t.path.splits + t.path.nesting + 4 ≤ 4 * t.size + t.fxSum
  | .node k [] => by
    have := step_leaf_inv4 k
    simp only [PT.path, PT.pathL, List.length_nil, PT.size, PT.sizeL, PT.fxSum, PT.fxSumL]
    omega
  | .node k (c :: cs) => by
    have h1 := PT.inv4L (c :: cs)
    have h2 := step_inv4 k (c :: cs).length (PT.pathL (c :: cs)) (by simp)
    simp only [PT.path, PT.size, PT.fxSum, levelsPerCpBranch] at *
    simp only [List.length_cons] at *
    omega
theorem PT.inv4L : ∀ l : List PT,
    (PT.pathL l).levels + (PT.pathL l).splits + (PT.pathL l).nesting + 4 * l.length ≤
      4 * PT.sizeL l + PT.fxSumL l
  | [] => by simp [PT.pathL, PT.sizeL, PT.fxSumL, PB.zero]
  | c :: cs => by
    have h1 := PT.inv4 c; have h2 := PT.inv4L cs
    simp only [PT.pathL, PT.sizeL, PT.fxSumL, PB.max, List.length_cons]
    omega
end

/-- Each node adds at most 4 to the bound (1 level, 3 per CP branch), plus its `Filter`
split allowance. -/
theorem PT.bound_le_size (t : PT) : t.bound + 4 ≤ 4 * t.size + t.fxSum := by
  have := PT.inv4 t; have := PB.total_le_splits t.path
  unfold PT.bound; omega

theorem step_inv8 (k : K) (n : Nat) (b : PB) (hn : 1 ≤ n) (hw : b.splits ≤ b.places) :
    (step k n b).levels + (step k n b).places + (step k n b).nesting ≤
      b.levels + b.places + b.nesting + 2 + 6 * n := by
  have : n ≠ 0 := by omega
  cases k <;> simp [step, this, PB.total, PB.filter, levelsPerCpBranch] <;> omega

theorem step_leaf_inv8 (k : K) :
    (step k 0 PB.zero).levels + (step k 0 PB.zero).places + (step k 0 PB.zero).nesting ≤ 1 := by
  cases k <;> simp [step, PB.zero, PB.total, PB.filter, levelsPerCpBranch]

mutual
theorem PT.inv8 : ∀ t : PT, t.path.levels + t.path.places + t.path.nesting + 7 ≤ 8 * t.size
  | .node k [] => by
    have := step_leaf_inv8 k
    simp only [PT.path, PT.pathL, List.length_nil, PT.size, PT.sizeL]
    omega
  | .node k (c :: cs) => by
    have h1 := PT.inv8L (c :: cs)
    have h2 := step_inv8 k (c :: cs).length (PT.pathL (c :: cs)) (by simp) (PT.pathL_wf _)
    simp only [PT.path, PT.size] at *
    simp only [List.length_cons] at *
    omega
theorem PT.inv8L : ∀ l : List PT,
    (PT.pathL l).levels + (PT.pathL l).places + (PT.pathL l).nesting + 7 * l.length ≤
      8 * PT.sizeL l
  | [] => by simp [PT.pathL, PT.sizeL, PB.zero]
  | c :: cs => by
    have h1 := PT.inv8 c; have h2 := PT.inv8L cs
    simp only [PT.pathL, PT.sizeL, PB.max, List.length_cons]
    omega
end

/-- Split-off filters only land on places on the path (`total` caps them), so however many
conjuncts its filters have, the bound stays within 8 levels per node. -/
theorem PT.bound_le_size8 (t : PT) : t.bound + 7 ≤ 8 * t.size := by
  have := PT.inv8 t; have := PB.total_le_places t.path (PT.path_wf t)
  unfold PT.bound; omega

/-- `MAX_GROWTH` is a per-node bound: the bound is at most `MAX_GROWTH` levels per node. -/
theorem PT.bound_le_growth (t : PT) : t.bound ≤ t.size * maxGrowth := by
  have := PT.bound_le_size8 t; unfold maxGrowth levelsPerCpBranch; omega

/-- `Argument` leaves (`blocks_filters`), as in the unit tests' `wide_plan`. -/
theorem pathL_leaves (n : Nat) :
    PT.pathL (List.replicate n (.node .block [])) = PB.zero := by
  induction n with
  | zero => rfl
  | succ m ih =>
    rw [List.replicate_succ, PT.pathL, ih]
    simp [PT.path, PT.pathL, step, PB.max, PB.zero, PB.total]

/-- `wide_plan(CartesianProduct, n)`: a product of `n` `Argument` leaves. -/
def cpLeaves (n : Nat) : PT := PT.node .cp (List.replicate n (.node .block []))

/-- A `CartesianProduct` of `n ≥ 1` leaves with no filter above stays as flat as it is:
bound 1 (the unit test `a_cartesian_product_grows_only_by_the_conjuncts_above_it`). -/
theorem bound_cp_leaves (n : Nat) (h : 0 < n) : (cpLeaves n).bound = 1 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  simp [cpLeaves, PT.bound, PT.path, pathL_leaves, step, PB.total, PB.zero]

/-- A `Filter` of `s` conjuncts over a product of `n` leaves: each conjunct can nest at
most 3 levels of branches, and the `s - 1` split-off filters land on at most the product's
`1 + 3n` places (`filtered(1, wide)` is `2 + 3`). -/
theorem bound_filter_cp_leaves (n s : Nat) (h : 0 < n) :
    (PT.node (.filter s) [cpLeaves n]).bound = 2 + 3 * min n s + min (s - 1) (1 + 3 * n) := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  simp [cpLeaves, PT.bound, PT.path, PT.pathL, pathL_leaves, step, PB.total, PB.zero,
    PB.filter, PB.max, levelsPerCpBranch]

/-- A `Filter` above a `Project` above the product never reaches it: bound 3. -/
theorem bound_filter_over_block_cp (n s : Nat) (h : 0 < n) :
    (PT.node (.filter s) [PT.node .block [cpLeaves n]]).bound = 3 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  simp [cpLeaves, PT.bound, PT.path, PT.pathL, pathL_leaves, step, PB.total, PB.zero,
    PB.filter, PB.max]

/-- An `And` of 10002 plain conjuncts. -/
def bigAnd : Ex := Ex.and (List.replicate 10002 .other)

theorem bigAnd_split : bigAnd.split = 10002 := split_and_others _

/-- `k` stacked `Filter`s, each over `bigAnd`, above a scan. -/
def filterChain : Nat → PT
  | 0 => PT.node .other []
  | k + 1 => PT.node (.filter bigAnd.split) [filterChain k]

theorem filterChain_path : ∀ k, (filterChain k).path = ⟨k, min k 1, 1, 0⟩
  | 0 => by simp [filterChain, PT.path, PT.pathL, step, PB.zero]
  | k + 1 => by
    have ih := filterChain_path k
    simp only [filterChain, PT.path, PT.pathL, bigAnd_split, ih, PB.max_zero]
    simp [step, PB.filter]

/-- Filters that meet are merged and can only land on the places below them: however many
filters over 10002-conjunct `And`s are stacked over a scan, each adds one level and the
splits add one more. -/
theorem filterChain_bound (k : Nat) : (filterChain (k + 1)).bound = k + 2 := by
  simp only [PT.bound, filterChain_path, PB.total]; omega

theorem filterChain_size : ∀ k, (filterChain k).size = k + 1
  | 0 => by simp [filterChain, PT.size, PT.sizeL]
  | k + 1 => by simp [filterChain, PT.size, PT.sizeL, filterChain_size k]; omega

/-- The `places` cap: a `Filter` over a 10002-conjunct `And` on a leaf adds one level, not
10001. -/
theorem bound_filter_leaf_capped :
    (PT.node (.filter bigAnd.split) [PT.node .other []]).bound
      = 2 := by
  simp [PT.bound, PT.path, PT.pathL, bigAnd_split, step, PB.max, PB.zero, PB.total, PB.filter]

/-- A `blocks_filters` operator settles the path below it: a `Filter` over a 10002-conjunct
`And` above a `Project` has no place to split into and adds just its own level. -/
theorem bound_filter_over_block :
    (PT.node (.filter bigAnd.split)
      [PT.node .block [PT.node .other []]]).bound = 2 := by
  simp [PT.bound, PT.path, PT.pathL, bigAnd_split, step, PB.max, PB.zero, PB.total, PB.filter]

/-! ## `Planner::check_depth` / `check_height` -/

-- RUST graph/src/planner/mod.rs `Planner::check_depth` [PROVEN] PlanStack.checkDepth: checkDepth_ok_iff_walked (> SHALLOW_PLAN nodes: ok iff bound <= MAX_PLAN_DEPTH), checkDepth_ok_iff (the len() shortcut is sound: ok iff bound <= MAX_PLAN_DEPTH, via bound_le_size8), filterChain_bound, bound_filter_leaf_capped, checkDepth_ok_height, checkDepth_error (TOO_DEEP message)
/-- **PROVEN**: once the walk runs (more than `SHALLOW_PLAN` nodes), `check_depth` accepts
exactly the plans whose optimizer bound is within `MAX_PLAN_DEPTH`. -/
theorem checkDepth_ok_iff_walked (instr : Bool) (t : PT) (hs : shallowPlan instr < t.size) :
    checkDepth instr t = .ok () ↔ t.bound ≤ maxPlanDepth := by
  unfold checkDepth
  by_cases h2 : t.bound > maxPlanDepth <;> simp [hs, h2] <;> omega

/-- **PROVEN**: the O(1) `len()` shortcut is sound: a plan short enough to skip the walk (at
most 128 nodes) has a bound of at most `8 * 128 - 7 ≤ MAX_PLAN_DEPTH` (`bound_le_size8`), so
`check_depth` accepts exactly the plans whose optimizer bound is within the cap. -/
theorem checkDepth_ok_iff (instr : Bool) (t : PT) :
    checkDepth instr t = .ok () ↔ t.bound ≤ maxPlanDepth := by
  have hb := PT.bound_le_size8 t
  unfold checkDepth
  by_cases h1 : t.size > shallowPlan instr <;> by_cases h2 : t.bound > maxPlanDepth <;>
    simp [h1, h2] <;> first | omega | skip
  all_goals (unfold shallowPlan maxPlanDepth at *; cases instr <;> simp at * <;> omega)

mutual
theorem PT.height_lt_size : ∀ t : PT, t.height < t.size
  | .node _ [] => by simp [PT.height, PT.size, PT.sizeL]
  | .node _ (c :: cs) => by
    have := PT.heightL_lt_sizeL (c :: cs) (by simp)
    simp only [PT.height, PT.size]; omega
theorem PT.heightL_lt_sizeL : ∀ l : List PT, l ≠ [] → PT.heightL l < PT.sizeL l
  | [], h => absurd rfl h
  | [c], _ => by
    have := PT.height_lt_size c
    simp only [PT.heightL, PT.sizeL]; omega
  | c :: d :: cs, _ => by
    have := PT.height_lt_size c; have := PT.heightL_lt_sizeL (d :: cs) (by simp)
    simp only [PT.heightL, PT.sizeL] at *; omega
end

theorem checkDepth_error (instr : Bool) (t : PT) (e : String) :
    checkDepth instr t = .error e → e = tooDeep := by
  unfold checkDepth; split <;> simp_all

-- RUST graph/src/planner/mod.rs `Planner::check_height` [PROVEN] PlanStack.checkHeight: checkHeight_ok_iff (ok iff height <= MAX_PLAN_DEPTH)
theorem checkHeight_ok_iff (t : PT) : checkHeight t = .ok () ↔ t.height ≤ maxPlanDepth := by
  unfold checkHeight; by_cases h : t.height > maxPlanDepth <;> simp [h] <;> omega

/-- A plan `check_depth` accepts is itself no taller than the cap. -/
theorem checkDepth_ok_height (instr : Bool) (t : PT) (h : checkDepth instr t = .ok ()) :
    t.height ≤ maxPlanDepth := by
  by_cases hs : shallowPlan instr < t.size
  · exact Nat.le_trans (PT.height_le_bound t) ((checkDepth_ok_iff_walked instr t hs).1 h)
  · have := PT.height_lt_size t
    unfold shallowPlan maxPlanDepth at *; cases instr <;> simp at * <;> omega

/-! ## The stack reserved -/

/-- `with_plan_stack` reserves a stack only for a plan taller than `SHALLOW_PLAN`, and for a
plan `check_height` accepts, exactly the base plus the per-level share for every level. -/
theorem planStack_spec (instr : Bool) (t : PT) (n : Nat) (h : planStack instr t = some n)
    (hc : checkHeight t = .ok ()) :
    shallowPlan instr < t.height ∧ n = stackBase + t.height * stackPerLevel instr := by
  unfold planStack at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · next h2 =>
      simp only [Option.some.injEq] at h; subst h
      exact ⟨by omega, stackSizeFor_exact instr _ ((checkHeight_ok_iff t).1 hc)⟩

/-- `with_optimizer_stack`'s `len() * MAX_GROWTH` shortcut is sound: it runs `f` on the
caller's stack exactly when the optimizer bound is within `SHALLOW_PLAN`. -/
theorem optStack_none_iff (instr : Bool) (t : PT) :
    optStack instr t = none ↔ t.bound ≤ shallowPlan instr := by
  have := PT.bound_le_growth t
  unfold optStack
  by_cases h1 : t.size * maxGrowth ≤ shallowPlan instr
  · simp [h1]; omega
  · by_cases h2 : t.bound ≤ shallowPlan instr <;> simp [h1, h2]

/-- `with_optimizer_stack` reserves a stack only when the optimizer bound exceeds
`SHALLOW_PLAN`, and for a plan `check_depth` accepts, the base plus the per-level share for
every level the optimizer can build, so at least what the plan's own height needs. -/
theorem optStack_spec (instr : Bool) (t : PT) (n : Nat) (h : optStack instr t = some n)
    (hc : checkDepth instr t = .ok ()) :
    shallowPlan instr < t.bound ∧ n = stackBase + t.bound * stackPerLevel instr ∧
      stackBase + t.height * stackPerLevel instr ≤ n := by
  unfold optStack at h
  split at h
  · simp at h
  · next h1 =>
    split at h
    · simp at h
    · next h2 =>
      simp only [Option.some.injEq] at h; subst h
      have he := stackSizeFor_exact instr _ ((checkDepth_ok_iff instr t).1 hc)
      have := Nat.mul_le_mul_right (stackPerLevel instr) (PT.height_le_bound t)
      exact ⟨by omega, he, by omega⟩

end PlannerBuild.PlanStack
