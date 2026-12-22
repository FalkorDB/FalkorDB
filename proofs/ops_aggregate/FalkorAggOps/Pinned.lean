import FalkorAggOps.Agg
import FalkorAggOps.AggPlan
import FalkorAggOps.ImplicitKeys
import FalkorAggOps.StreamOps
import FalkorAggOps.LoadCsv
import FalkorAggOps.LoadCsvRedirect
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace FalkorAggOps.Pinned

/-! ### `avg`, `stDev`, nulls -/
section
open FalkorAggOps

/-- Aggregation skips exactly the `null` values. -/
theorem isNull_iff (v : V) : v.isNull = true ↔ v = .null := by
  cases v <;> simp [V.isNull]

/-- `avg` starts with an empty plain running sum, not in the incremental mode. -/
theorem avgInit_fields : avgInit.count = 0 ∧ avgInit.ovf = false := ⟨rfl, rfl⟩

/-- Once in incremental mode the slot holds the mean: the old mean is reweighted by `n - 1`
over `n` and the new value contributes one `n`-th. -/
theorem avgStep_incremental (s : AvgS) (v : V) (h : s.ovf = true) :
    avgStep s v =
      { sum := s.sum / Float.ofInt (s.count + 1) * Float.ofInt (s.count + 1 - 1)
          + v.num / Float.ofInt (s.count + 1),
        count := s.count + 1, ovf := true } := by
  simp [avgStep, h]

/-- `avg` never leaves the plain sum while the two magnitudes are below the overflow bound. -/
theorem aboutToOverflow_small (a b : Float)
    (h : ¬ a.abs ≥ (1.7976931348623157e308 - b.abs)) : aboutToOverflow a b = false := by
  unfold aboutToOverflow
  rw [decide_eq_false h, Bool.and_false]

/-- Two negative or two positive magnitudes past the bound switch `avg` to the incremental mean.
The hypotheses on `1.0` are IEEE equality, which the kernel cannot evaluate. -/
theorem aboutToOverflow_same_sign (a b : Float)
    (hn : ((-1.0 : Float) == -1.0) = true) (hp : ((1.0 : Float) == 1.0) = true)
    (hm : a.abs ≥ (1.7976931348623157e308 - b.abs))
    (h : (a < 0 ∧ b < 0) ∨ (¬ a < 0 ∧ a > 0 ∧ ¬ b < 0 ∧ b > 0)) :
    aboutToOverflow a b = true := by
  unfold aboutToOverflow
  rcases h with ⟨ha, hb⟩ | ⟨ha, ha', hb, hb'⟩
  · simp [ha, hb, hn, hm]
  · simp [ha, ha', hb, hb', hp, hm]

/-- Terms of opposite sign cannot overflow the sum, however large. -/
theorem aboutToOverflow_opposite_sign (a b : Float)
    (h1 : ((1.0 : Float) == -1.0) = false) (h2 : ((-1.0 : Float) == 1.0) = false)
    (h : (¬ a < 0 ∧ a > 0 ∧ b < 0) ∨ (a < 0 ∧ ¬ b < 0 ∧ b > 0)) :
    aboutToOverflow a b = false := by
  unfold aboutToOverflow
  rcases h with ⟨ha, ha', hb⟩ | ⟨ha, hb, hb'⟩
  · simp [ha, ha', hb, h1]
  · simp [ha, hb, hb', h2]

/-- `stDev` keeps every non-null value, in order, and their left-to-right running sum. -/
theorem stdevBatch_collects (acc : Float × List Float) (xs : List V) :
    stdevBatch acc xs =
      (((xs.filter (fun v => !v.isNull)).map V.num).foldl (· + ·) acc.1,
        acc.2 ++ (xs.filter (fun v => !v.isNull)).map V.num) := by
  induction xs generalizing acc with
  | nil => simp [stdevBatch, skipFold]
  | cons x xs ih =>
    unfold stdevBatch at ih ⊢
    rw [skipFold_cons]
    cases hx : x.isNull
    · simp only [Bool.false_eq_true, ite_false, ih]
      simp [stdevStep, hx]
    · simp only [ite_true, ih]
      simp [hx]
end

/-! ### `analyze_agg_tree` -/
section
open FalkorAggOps.AggPlan

/-- Only `count` of a non-null literal counts rows without reading an input: `count(null)` and
`sum(1)` still evaluate their argument. -/
theorem singleArg_no_input_iff {Z : Type} (f : Fn Z) (c : Cst) :
    singleArg f (.const c) = some none ↔
      f.isCount = true ∧ (c = .btrue ∨ c = .int ∨ c = .float ∨ c = .str) := by
  cases h : f.isCount <;> cases c <;> simp [singleArg, countStarLit, h, hasAgg, hasAggL]

/-- `agg(DISTINCT x)` stays distinct when it is vectorised. -/
theorem aggBody_distinct {Z : Type} (f : Fn Z) (acc : Nat) (ds : List (Ex Z)) (x : Ex Z)
    (a : VAgg Z) (h : aggBody f acc [.distinct ds, x] = some a) : a.distinct = true := by
  simp only [aggBody, Option.map_eq_some_iff] at h
  obtain ⟨_, _, rfl⟩ := h
  rfl
end

/-! ### `implicit_keys`, `replace_with_slots` -/
section
open FalkorAggOps.ImplicitKeys FalkorAggOps.AggPlan

/-- A node that is an aggregate call holds an aggregate. -/
theorem hasA_call (b : List Nat) (cs : List IT) : hasA (.node .aggCall b cs) = true := by
  simp [hasA, Kind.isAgg]

/-- So does any node with such a term below it. -/
theorem hasA_child (k : Kind) (b : List Nat) (cs : List IT) (c : IT) (hc : c ∈ cs)
    (h : hasA c = true) : hasA (.node k b cs) = true := by
  have : hasAL cs = true := by
    induction cs with
    | nil => simp at hc
    | cons x xs ih =>
      rcases List.mem_cons.1 hc with rfl | hx
      · simp [hasAL, h]
      · simp [hasAL, ih hx]
  simp [hasA, this]

/-- Which operators may skip a term, so that a key below them is only read lazily. -/
theorem guard_iff (k : Kind) :
    k.guard = true ↔
      (∃ s, k = .caseK s) ∨ k = .and ∨ k = .or ∨ k = .xor ∨ k = .mapProj ∨
      (∃ v, k = .quant v) ∨ (∃ v, k = .listComp v) ∨ ∃ a i, k = .reduce a i := by
  cases k <;> simp [Kind.guard]

/-- A CASE's arms list is its first child, or its second when there is a subject. -/
theorem arms_iff (k : Kind) (i : Nat) :
    k.arms = some i ↔ ∃ s, k = .caseK s ∧ i = if s then 1 else 0 := by
  cases k <;> simp [Kind.arms, eq_comm]

/-- The node kinds the walk treats specially. -/
theorem kind_tables (k : Kind) :
    (k.isAgg = true ↔ k = .aggCall) ∧ (k.isStrConst = true ↔ k = .strConst) ∧
    (k.isMap = true ↔ k = .map ∨ k = .mapProj) := by
  cases k <;> simp [Kind.isAgg, Kind.isStrConst, Kind.isMap]

/-- A key found under an operator that may skip it is marked guarded, as in `n.p AND count(x)`. -/
theorem key_under_guard (k : Kind) (v : Nat) (hg : k.guard = true) (ha : k.arms = none) :
    ((visit [] [] false (.node k [] [.node (.var v) [] [], .node .aggCall [] []])).1.map
      fun f => (f.path, f.guarded, f.read)) = [([0], true, [v])] := by
  have hk : k.isAgg = false := by cases k <;> first | rfl | cases hg
  have hs : (Kind.var v).isStrConst = false := rfl
  have hsa : Kind.aggCall.isStrConst = false := rfl
  have hfv : freeVars (toFT (.node (.var v) [] [])) = [v] := by
    simp [toFT, toFTL, Kind.read, freeVars, readsOf, readsOfL, boundOf, boundOfL, fvStep]
  simp [visit, visitKids, hasA, hasAL, hg, ha, hk, hs, hsa, hfv,
    show Kind.aggCall.isAgg = true from rfl, show (Kind.var v).isAgg = false from rfl]

/-- The rewritten item keeps its root and numbers its children from zero, so the paths
`implicit_keys` recorded name the same subtrees. -/
theorem replaceWithSlots_children (so : List Nat → Option (Nat × Option Nat)) (k : Kind)
    (b : List Nat) (cs : List IT) :
    replaceWithSlots so (.node k b cs) =
      .node k b (cs.zipIdx.map fun (c, i) => repl so [i] c) := by
  have h : ∀ (cs : List IT) (i : Nat),
      replL so [] i cs = (cs.zipIdx i).map fun (c, i) => repl so [i] c := by
    intro cs
    induction cs with
    | nil => intro i; simp [replL]
    | cons c cs ih => intro i; simp [replL, ih, List.zipIdx_cons]
  simp [replaceWithSlots, h]
end

/-! ### `IncludePendingOp::new`, `ProcedureCallOp::new` -/
section
open FalkorAggOps.StreamOps

/-- The operator starts at the first argument row. -/
theorem ipNew_argIdx {N R : Type} (a : Nat) : (IpSt.new a : IpSt N R).argIdx = 0 := rfl

/-- A procedure call is refused exactly when a write procedure meets a read-only query. -/
theorem pcNew_refused_iff (rtWrite fnWrite : Bool) (schema : List String)
    (ys : List (Nat × Option String)) :
    (∃ e, pcNew rtWrite fnWrite schema ys = .error e) ↔ rtWrite = false ∧ fnWrite = true := by
  cases rtWrite <;> cases fnWrite <;> simp [pcNew]
end

/-! ### `LOAD CSV` -/
section
open FalkorAggOps.LoadCsv

/-- The private IPv4 blocks are refused: 10/8, 172.16/12 and 192.168/16. -/
theorem private_forbidden (b c d : Nat) :
    v4Forbidden ⟨10, b, c, d⟩ = true ∧ v4Forbidden ⟨192, 168, c, d⟩ = true ∧
    (16 ≤ b → b ≤ 31 → v4Forbidden ⟨172, b, c, d⟩ = true) := by
  refine ⟨by simp [v4Forbidden], by simp [v4Forbidden], fun h1 h2 => ?_⟩
  simp [v4Forbidden, h1, h2]

/-- The unspecified address, the documentation blocks and 192.0.0/24 are refused. -/
theorem special_forbidden (d : Nat) :
    v4Forbidden ⟨0, 0, 0, 0⟩ = true ∧ v4Forbidden ⟨192, 0, 0, d⟩ = true ∧
    v4Forbidden ⟨192, 0, 2, d⟩ = true ∧ v4Forbidden ⟨198, 51, 100, d⟩ = true ∧
    v4Forbidden ⟨203, 0, 113, d⟩ = true := by
  refine ⟨by decide, ?_, ?_, ?_, ?_⟩ <;> simp [v4Forbidden]

/-- Public addresses next to those blocks stay reachable. -/
theorem neighbours_allowed :
    v4Forbidden ⟨172, 15, 0, 1⟩ = false ∧ v4Forbidden ⟨192, 1, 0, 1⟩ = false ∧
    v4Forbidden ⟨8, 168, 0, 1⟩ = false ∧ v4Forbidden ⟨1, 255, 255, 255⟩ = false ∧
    v4Forbidden ⟨198, 51, 101, 1⟩ = false := by decide

/-- The source is flagged remote exactly for an accepted `https://` URL, and local exactly
for any other path the local open accepts. -/
theorem openSource_kind (v : String → Except String (List IP)) (o : String → Except String Unit)
    (p : String) (remote : Bool) (h : openSource v o p = .ok remote) :
    remote = p.startsWith "https://" := by
  unfold openSource at h
  cases hp : p.startsWith "https://" <;> simp only [hp, Bool.false_eq_true, ite_false, ite_true] at h
  · cases ho : o p <;> simp [ho, Except.map] at h; exact h
  · cases hv : v p <;> simp [hv, Except.map] at h; exact h

/-- What reaches the filesystem is the import folder joined with whatever follows `file://`,
minus its leading slashes, so an absolute path in the URL cannot replace the folder. -/
theorem file_url_is_relative (folder rel : String) :
    resolvePath (fun s => .ok s) (fun _ _ => true) folder ("file://" ++ rel) =
      .ok (folder ++ "/" ++ (rel.dropWhile (· == '/')).toString) := by
  have hs : ("file://" ++ rel).startsWith "file://" = true := by
    rw [String.startsWith_string_iff, String.toList_append]
    exact List.prefix_append _ _
  have hd : (("file://" ++ rel).drop 7).copy = rel := by
    apply String.toList_injective
    rw [String.toList_copy_drop, String.toList_append]
    exact List.drop_left' (by decide)
  have hw : ((("file://" ++ rel).drop 7).dropWhile (· == '/')).copy =
      (rel.dropWhile (· == '/')).copy := by
    rw [← String.Slice.dropWhile_copy, hd]
  simp only [resolvePath, hs, ite_true, bind, Except.bind, pure, Except.pure, String.Slice.toString_eq,
    hw]

/-- The bytes delivered by successive reads add up. -/
theorem erRun_sums : erRun (erNew 10) [(4, 10), (3, 6)] = .ok 7 := rfl

/-- With `https_only` the agent never connects anywhere over plain HTTP, however many
redirects it is allowed to follow. -/
theorem fetch_https_only (cfg : Cfg) (hc : cfg.httpsOnly = true)
    (res : Url → Except String (List IP)) (serve : Url → Option Reply) :
    ∀ (n : Nat) (u : Url), ∀ c ∈ fetch cfg res serve n u, c.1.scheme = .https := by
  have key : ∀ u : Url, (cfg.httpsOnly && u.scheme != .https) = false → u.scheme = .https := by
    intro u h; simpa [hc] using h
  intro n
  induction n with
  | zero =>
    intro u c h
    unfold fetch at h
    split at h
    · cases h
    · next hs =>
      split at h
      · cases h
      · rw [List.mem_singleton] at h; subst h; exact key u (by simpa using hs)
  | succ n ih =>
    intro u c h
    unfold fetch at h
    split at h
    · cases h
    · next hs =>
      split at h
      · cases h
      · rcases List.mem_cons.1 h with rfl | h
        · exact key u (by simpa using hs)
        · split at h
          · exact ih _ c h
          · cases h

/-- An `https` URL whose host resolves is fetched. -/
theorem fetch_https_connects (cfg : Cfg) (res : Url → Except String (List IP))
    (serve : Url → Option Reply) (u : Url) (as : List IP) (hu : u.scheme = .https)
    (hr : res u = .ok as) : fetch cfg res serve 0 u = [(u, as)] := by
  simp [fetch, hu, hr]
end

end FalkorAggOps.Pinned
