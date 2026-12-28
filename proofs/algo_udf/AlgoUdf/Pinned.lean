import AlgoUdf.Marshal
import AlgoUdf.UdfContext
import AlgoUdf.Paths
import AlgoUdf.Config
import AlgoUdf.UdfNodeView
import AlgoUdf.UdfGlobals
import AlgoUdf.UdfTraverse
import AlgoUdf.UdfRepoOps
import AlgoUdf.AlgoBfsReg
import AlgoUdf.MsfFlow
/-!
# What mutation testing found unpinned

Temporal values handed to JavaScript, library loading, call errors and time limits, path ranking,
algorithm settings, a UDF's view of staged writes, multi-hop traversal and algorithm results.
-/
namespace AlgoUdf.Pinned
open AlgoUdf

/-! ### Values handed to JavaScript -/

/-- A date becomes a JavaScript `Date` at its seconds times 1000 (milliseconds). -/
theorem toLevel_date (conv : Marshal.RV → Marshal.R Marshal.JsV) (ts : Int) :
    Marshal.toLevel conv (.date ts) = Marshal.R.ok
      (.obj [("__falkor_temporal_type".toList, .str "date")]
        (.date (Marshal.mkDate (Marshal.wrapI64 (ts * 1000))))) := rfl

/-! ### `UdfRepo::load`, `call_udf_bridge` -/

/-- Without `replace`, a library name that is taken is refused. -/
theorem load_existing_name_refused (libs : List Repo.Lib) (reg : Repo.Reg) (l : Repo.Lib)
    (h : ∃ x ∈ libs, x.name = l.name) :
    Repo.load libs reg l false = .error "library already registered" := by
  have : libs.any (·.name == l.name) = true := by
    obtain ⟨x, hx, e⟩ := h
    exact List.any_eq_true.2 ⟨x, hx, by simp [e]⟩
  simp [Repo.load, this]

/-- A library with a new name and no colliding function loads. -/
theorem load_new_name_accepted (libs : List Repo.Lib) (reg : Repo.Reg) (l : Repo.Lib)
    (h : ∀ x ∈ libs, x.name ≠ l.name) (hc : Repo.collides libs l = false) (replace : Bool) :
    (Repo.load libs reg l replace).toOption.isSome = true := by
  have : libs.any (·.name == l.name) = false := by
    simpa [List.any_eq_false] using h
  simp [Repo.load, this, hc, Except.toOption]

/-- The exception's class name is not part of the error a query reports. -/
theorem bridge_error_ignores_class {γ ρ : Type} (low : String → String) (c : UdfContext.Cache)
    (name : String) (s : UdfClasses.GState γ) (g : γ) (m : String) (n₁ n₂ : Option String) :
    UdfContext.bridge (ρ := ρ) low c name s g (.ok ()) (.error (.exception (some m) n₁)) =
      UdfContext.bridge low c name s g (.ok ()) (.error (.exception (some m) n₂)) := by
  simp [UdfContext.bridge, UdfContext.errMsg]

/-- Running out of memory or of stack is reported as out of memory. -/
theorem out_of_memory_reported :
    UdfContext.mapCallErr "InternalError: out of memory".toList = "out of memory" ∧
    UdfContext.mapCallErr "InternalError: stack overflow".toList = "out of memory" := by
  decide +kernel

/-- A script-validation time limit set within the 10 second cap is used as given. -/
theorem validateTimeout_in_range (t : Int) (h : 0 < t) (h' : t ≤ UdfContext.validateCap) :
    UdfContext.validateTimeout t = t := by
  simp only [UdfContext.validateTimeout, UdfContext.validateCap] at *
  split <;> omega

/-! ### Ranking found paths -/

/-- Paths are ranked by weight, then by cost, then by number of hops. -/
theorem path_order (a b : Paths.Found) :
    Paths.lt a b = true ↔
      a.w < b.w ∨ (a.w = b.w ∧ (a.c < b.c ∨ (a.c = b.c ∧ a.len < b.len))) := by
  simp [Paths.lt]

/-- `pathCount` 0 keeps every path of minimal weight, 1 keeps the best one, more keeps that
many. -/
theorem record_by_path_count (res : List Paths.Found) (f : Paths.Found) :
    Paths.record res f 0 = Paths.record0 res f ∧ Paths.record res f 1 = Paths.record1 res f ∧
    ∀ k, 2 ≤ k → Paths.record res f k = Paths.recordK res f k := by
  refine ⟨rfl, rfl, fun k hk => ?_⟩
  have h1 : k ≠ 1 := by omega
  have h0 : k ≠ 0 := by omega
  simp [Paths.record, h1, h0]

/-- With `pathCount` 0, a path tying the best weight is kept beside it. -/
theorem record0_keeps_tie (best f : Paths.Found) (t : List Paths.Found) (h : f.w = best.w) :
    Paths.record0 (best :: t) f = best :: t ++ [f] := by
  have h1 : ¬ f.w > best.w := by omega
  have h2 : ¬ f.w < best.w := by omega
  simp [Paths.record0, h1, h2]

/-! ### Algorithm settings -/

/-- `pathCount: 0` is accepted (all minimal paths), `samplingSize: 0` and `maxIterations: 0` are
refused, and an absent `maxIterations` means 10. -/
theorem config_zero_and_defaults :
    Config.pathCount [("pathCount", .int 0)] = .ok 0 ∧
    Config.samplingSize [("samplingSize", .int 0)] =
      .error "samplingSize must be a positive integer" ∧
    Config.maxIterations [("maxIterations", .int 0)] =
      .error "maxIterations must be a positive integer" ∧
    Config.maxIterations [] = .ok 10 := by
  refine ⟨rfl, rfl, rfl, rfl⟩

/-! ### What a UDF sees -/

/-- A staged `SET n.k = null` hides `k` from the UDF and leaves the other properties. -/
theorem staged_null_removes (p : UdfNodeView.Pending) (id : Nat) (k : String)
    (as : List (String × UdfClasses.JV)) (h : p.added id = some [(k, .null)]) :
    UdfNodeView.overlayAttrs p id as = as.filter (·.1 != k) := by
  simp [UdfNodeView.overlayAttrs, h]

/-- A new key is appended to the ones already there. -/
theorem setKey_new (k : String) (v : UdfClasses.JV) (as : List (String × UdfClasses.JV))
    (h : ∀ p ∈ as, p.1 ≠ k) : UdfNodeView.setKey (k, v) as = as ++ [(k, v)] := by
  have : as.any (·.1 == k) = false := by simpa [List.any_eq_false] using h
  simp [UdfNodeView.setKey, this]

/-- Registering a function keeps the functions already registered under other names. -/
theorem register_keeps_others (reg : List (String × Nat)) (name other : String) (t u : Nat)
    (h : (other, u) ∈ reg) (hne : other ≠ name) :
    ∃ r, UdfGlobals.rRegister "" reg name (.fn t) = .ok r ∧ (other, u) ∈ r ∧ (name, t) ∈ r := by
  refine ⟨_, rfl, ?_, by simp⟩
  simp [h, hne]

/-! ### Multi-hop traversal -/

/-- Two hops along `0 → 1 → 2` reach both nodes; one hop reaches only the first. -/
theorem traverse_follows_depth :
    (UdfTraverse.traverse1 [⟨0, 0, 1, "R"⟩, ⟨1, 1, 2, "R"⟩]
      ⟨.outgoing, [], fun _ => true, false, 2⟩ 0).1 = [1, 2] ∧
    (UdfTraverse.traverse1 [⟨0, 0, 1, "R"⟩, ⟨1, 1, 2, "R"⟩]
      ⟨.outgoing, [], fun _ => true, false, 1⟩ 0).1 = [1] := by
  decide +kernel

/-! ### Versions, updates and algorithm results -/

/-- A successful `deserialize` moves the version on by one, so cached JavaScript contexts are
rebuilt. -/
theorem deserialize_bumps_version (validate : UdfRepoOps.Str → Except UdfRepoOps.Str (List UdfRepoOps.Str))
    (s : UdfRepoOps.RSt) (input : List (UdfRepoOps.Str × UdfRepoOps.Str)) (libs : List UdfRepoOps.RLib)
    (h : UdfRepoOps.stage validate input = .ok libs) :
    (UdfRepoOps.deserialize validate s input).2.2.version = s.version + 1 := by
  simp [UdfRepoOps.deserialize, h]

/-- Setting a property that exists replaces that one and leaves the others. -/
theorem setKey_existing :
    UdfNodeView.setKey ("a", .str "new") [("a", .str "old"), ("b", .str "kept")] =
      [("a", .str "new"), ("b", .str "kept")] := by
  simp [UdfNodeView.setKey]

/-- Node id 0 is a valid argument of `getNodeById`; a negative one is not. -/
theorem nodeIdArg_zero :
    UdfClasses.nodeIdArg (some (.float (.integ 0))) = .ok 0 ∧
    UdfClasses.nodeIdArg (some (.float (.integ 7))) = .ok 7 ∧
    (UdfClasses.nodeIdArg (some (.float (.integ (-1))))).toOption = none := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [UdfClasses.nodeIdArg, Except.toOption] <;> decide

/-- `maxFlow` passes to the solver only the edges with positive capacity. -/
theorem flow_keeps_positive_capacity :
    (MsfFlow.flowAlign [(0, 1, 7, 0), (1, 2, 8, 5)] []).2 = [(1, 2, 8)] := by
  decide

/-- `algo.BFS` returns rows exactly when the search reached a node besides the source. -/
theorem bfs_rows_when_reached (src : Nat) (d : Int) (a2 : Val) (r : Option String)
    (h2 : Config.optString a2 = .ok r) (nodeCount : Nat) (hn : nodeCount ≠ 0)
    (del : Nat → Bool) (hs : del src = false) (hasDel : Bool) (lag : AlgoBfsReg.Lag)
    (relOf : Nat → Nat → Option Nat) :
    AlgoBfsReg.algoBfs [.node src, .int d, a2] nodeCount del hasDel false lag relOf =
      .ok (if AlgoBfsReg.levelBranch src hasDel del lag.level = [] then .empty
        else .rows (AlgoBfsReg.levelBranch src hasDel del lag.level) []) := by
  simp only [AlgoBfsReg.algoBfs, h2, hn, hs, Bool.false_eq_true, ite_false]
  by_cases hl : AlgoBfsReg.levelBranch src hasDel del lag.level = [] <;> simp [hl]

end AlgoUdf.Pinned
