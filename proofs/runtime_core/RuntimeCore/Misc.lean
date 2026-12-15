/-
# Limits, `ops/mod.rs` helpers, index options

| here | there |
| --- | --- |
| `checkTimeout`       | `Runtime::check_timeout`, `runtime/runtime.rs` (deadline = `Instant::now() + timeout_ms` from `Runtime::new`) |
| `satAdd`, `checkMemFor` | `Runtime::check_mem_capacity_for`, `runtime/runtime.rs` (`i64::try_from(usage_fn().saturating_add(additional_bytes))`) |
| `checkMem`           | `Runtime::check_mem_capacity` (= `check_mem_capacity_for(0)`) |
| `drainPending`       | `drain_pending`, `runtime/ops/mod.rs` |
| `edgeAlreadyUsed`    | `edge_already_used`, `runtime/ops/mod.rs` |
| `natOpt`, `vectorOptions`, `simNames` | the `IndexType::Vector` arm of `map_to_index_options`, `runtime/runtime.rs` (name check) |
| `fulltextUnknown`    | the unknown-key refusal of the `IndexType::Fulltext` arm, `runtime.rs` |
| `phonetic`           | the `phonetic` key of the `IndexType::Fulltext` arm, `runtime.rs` |
-/
namespace RuntimeCore.Misc

/-! ### Timeout and memory cap -/

/-- `check_timeout`: `deadline` and `now` as monotonic ticks. -/
def checkTimeout (deadline : Option Nat) (now : Nat) : Except String Unit :=
  match deadline with
  | some d => if now ≥ d then .error "Query timed out" else .ok ()
  | none => .ok ()

-- RUST graph/src/runtime/runtime.rs `Runtime::check_timeout` [PROVEN] Misc.checkTimeout_spec
theorem checkTimeout_spec (deadline : Option Nat) (now : Nat) :
    (checkTimeout deadline now = .error "Query timed out") ↔ ∃ d, deadline = some d ∧ d ≤ now := by
  cases deadline with
  | none => simp [checkTimeout]
  | some d =>
    simp only [checkTimeout]
    by_cases h : now ≥ d <;> simp [h] <;> omega

/-- `usize::saturating_add` (usage and the request are `usize`). -/
def satAdd (u a : Nat) : Nat := min (u + a) (2 ^ 64 - 1)

/-- `check_mem_capacity_for`: true = error "Query's mem consumption exceeded capacity".
`i64::try_from` fails (`map_or(true, ..)`) when the saturated total is `≥ 2^63`. -/
def checkMemFor (cap : Int) (usage : Option Nat) (add : Nat) : Bool :=
  cap > 0 && match usage with
    | some u => if satAdd u add < 2 ^ 63 then decide ((satAdd u add : Int) > cap) else true
    | none => false

/-- `check_mem_capacity` = `check_mem_capacity_for(0)`. -/
def checkMem (cap : Int) (usage : Option Nat) : Bool := checkMemFor cap usage 0

-- RUST graph/src/runtime/runtime.rs `Runtime::check_mem_capacity_for` [PROVEN] Misc.checkMemFor_spec, checkMemFor_disabled
/-- **PROVEN**: with a capacity that fits in `i64`, the check fails exactly when a positive
capacity is below usage plus the requested bytes (no wrap; saturation only adds errors
where the true sum already exceeds the cap). -/
theorem checkMemFor_spec (cap : Int) (hcap : cap < 2 ^ 63) (u a : Nat) :
    checkMemFor cap (some u) a = true ↔ 0 < cap ∧ cap < u + a := by
  unfold checkMemFor satAdd; dsimp only
  by_cases h : min (u + a) (2 ^ 64 - 1) < 2 ^ 63
  · have e : min (u + a) (2 ^ 64 - 1) = u + a := by omega
    simp only [h, ↓reduceIte]
    rw [e]; simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · intro ⟨h1, h2⟩; exact ⟨h1, by omega⟩
    · intro ⟨h1, h2⟩; exact ⟨h1, by omega⟩
  · simp only [h, ↓reduceIte, Bool.and_true, decide_eq_true_eq]
    constructor
    · intro h1; exact ⟨h1, by omega⟩
    · intro ⟨h1, _⟩; exact h1

theorem checkMemFor_disabled (cap : Int) (usage : Option Nat) (a : Nat)
    (h : cap ≤ 0 ∨ usage = none) : checkMemFor cap usage a = false := by
  rcases h with h | h
  · simp [checkMemFor]; omega
  · subst h; simp [checkMemFor]

-- RUST graph/src/runtime/runtime.rs `Runtime::check_mem_capacity` [PROVEN] Misc.checkMem_spec, checkMem_disabled, checkMem_no_wrap
/-- **PROVEN**: for any realistic usage (`< 2^63` bytes) the cap triggers exactly when the
usage exceeds a positive capacity; capacity `≤ 0` or no usage function disables it. -/
theorem checkMem_spec (cap : Int) (u : Nat) (hu : u < 2 ^ 63) :
    checkMem cap (some u) = true ↔ 0 < cap ∧ cap < u := by
  have e : min (u + 0) (2 ^ 64 - 1) = u := by omega
  unfold checkMem checkMemFor satAdd; dsimp only
  simp only [e, hu, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq]

theorem checkMem_disabled (cap : Int) (usage : Option Nat) (h : cap ≤ 0 ∨ usage = none) :
    checkMem cap usage = false := checkMemFor_disabled cap usage 0 h

/-- The old `usage_fn() as i64` wrap is gone (#4283): every usage above a positive `i64`
capacity, including `≥ 2^63` bytes, trips the cap. -/
theorem checkMem_no_wrap (cap : Int) (hcap : cap < 2 ^ 63) (u : Nat) :
    checkMem cap (some u) = true ↔ 0 < cap ∧ cap < u := by
  simpa [checkMem] using checkMemFor_spec cap hcap u 0

/-! ### `ops/mod.rs` -/

def BATCH_SIZE : Nat := 1024

/-- `drain_pending`: move rows from the front of `pending` while `builder.len() < BATCH_SIZE`. -/
def drainPending {α : Type} (fuel : Nat) (pending builder : List α) : List α × List α :=
  match fuel with
  | 0 => (pending, builder)
  | fuel + 1 =>
    if builder.length < BATCH_SIZE then
      match pending with
      | [] => ([], builder)
      | r :: rs => drainPending fuel rs (builder ++ [r])
    else (pending, builder)

/-- **PROVEN**: `drain_pending` moves exactly `min(|pending|, BATCH_SIZE - |builder|)` rows,
in order, from the front of the queue (fuel = |pending| suffices). -/
theorem drainPending_spec {α : Type} :
    ∀ (pending builder : List α), builder.length ≤ BATCH_SIZE →
      drainPending pending.length pending builder =
        (pending.drop (BATCH_SIZE - builder.length),
         builder ++ pending.take (BATCH_SIZE - builder.length))
  | [], builder, _ => by
    simp [drainPending]
  | r :: rs, builder, h => by
    simp only [List.length_cons, drainPending]
    split
    · next hl =>
      have := drainPending_spec rs (builder ++ [r]) (by simp; omega)
      rw [this]
      have e : BATCH_SIZE - builder.length = (BATCH_SIZE - (builder ++ [r]).length) + 1 := by
        simp; omega
      rw [e]; simp
    · next hl =>
      have e : BATCH_SIZE - builder.length = 0 := by omega
      simp [e]

/-- A row's value at a slot: only relationship ids matter here. -/
inductive Slot where
  | rel (id : Nat)
  | other

/-- `edge_already_used`. -/
def edgeAlreadyUsed (env : Nat → Option Slot) (edge own : Nat) : List Nat → Bool
  | [] => false
  | s :: ss =>
    if s = own then edgeAlreadyUsed env edge own ss
    else match env s with
      | some (.rel r) => if r = edge then true else edgeAlreadyUsed env edge own ss
      | _ => edgeAlreadyUsed env edge own ss

-- RUST graph/src/runtime/ops/mod.rs `edge_already_used` [PROVEN] Misc.edgeAlreadyUsed_iff
/-- **PROVEN**: `edge_already_used` is exactly "some *other* sibling relationship variable
of the same MATCH component is already bound to this edge" (Cypher relationship
uniqueness). -/
theorem edgeAlreadyUsed_iff (env : Nat → Option Slot) (edge own : Nat) :
    ∀ sib : List Nat, edgeAlreadyUsed env edge own sib = true ↔
      ∃ s ∈ sib, s ≠ own ∧ env s = some (.rel edge)
  | [] => by simp [edgeAlreadyUsed]
  | s :: ss => by
    have ih := edgeAlreadyUsed_iff env edge own ss
    simp only [edgeAlreadyUsed]
    by_cases hs : s = own
    · simp only [hs, ite_true, ih, List.mem_cons]
      constructor
      · rintro ⟨x, hx, h1, h2⟩; exact ⟨x, Or.inr hx, h1, h2⟩
      · rintro ⟨x, hx | hx, h1, h2⟩
        · exact absurd hx h1
        · exact ⟨x, hx, h1, h2⟩
    · simp only [hs, ite_false]
      cases he : env s with
      | none =>
        simp only [ih, List.mem_cons]
        constructor
        · rintro ⟨x, hx, h1, h2⟩; exact ⟨x, Or.inr hx, h1, h2⟩
        · rintro ⟨x, hx | hx, h1, h2⟩
          · subst hx; rw [he] at h2; simp at h2
          · exact ⟨x, hx, h1, h2⟩
      | some sl =>
        cases sl with
        | other =>
          simp only [ih, List.mem_cons]
          constructor
          · rintro ⟨x, hx, h1, h2⟩; exact ⟨x, Or.inr hx, h1, h2⟩
          · rintro ⟨x, hx | hx, h1, h2⟩
            · subst hx; rw [he] at h2; simp at h2
            · exact ⟨x, hx, h1, h2⟩
        | rel r =>
          by_cases hr : r = edge
          · subst hr; simp only [ite_true, true_iff]; exact ⟨s, by simp, hs, he⟩
          · simp only [hr, ite_false, ih, List.mem_cons]
            constructor
            · rintro ⟨x, hx, h1, h2⟩; exact ⟨x, Or.inr hx, h1, h2⟩
            · rintro ⟨x, hx | hx, h1, h2⟩
              · subst hx; rw [he] at h2; simp at h2; exact absurd h2 hr
              · exact ⟨x, hx, h1, h2⟩

/-! ### `map_to_index_options` (vector arm, phonetic) -/

inductive V where
  | int (i : Int)
  | float
  | bool (b : Bool)
  | str (s : String)
  | other

/-- One integer option (`dimension`, `M`, `efConstruction`, `efRuntime`): absent → `none`,
non-negative `Int` → its value, negative → "must be a non-negative integer", anything
else → "must be an integer". -/
def natOpt (key : String) : Option V → Except String (Option Nat)
  | none => .ok none
  | some (.int n) => if n < 0 then .error s!"{key}: negative" else .ok (some n.toNat)
  | some _ => .error s!"{key}: not an integer"

structure VecOpts where
  dimension : Nat
  similarity : Option String
  m : Option Nat
  efConstruction : Option Nat
  efRuntime : Option Nat

/-- The similarity names the vector arm accepts (`runtime.rs`; `ip` is a Rust
extension over C). -/
def simNames : List String := ["euclidean", "cosine", "ip"]

/-- The `IndexType::Vector` arm (`runtime.rs`): `dimension`
and `similarityFunction` are **required**, and the
similarity name is stored as `to_ascii_lowercase()` (Lean's `String.toLower` is ASCII-only);
a lower-cased name outside `simNames` is refused here (`runtime.rs`). -/
def vectorOptions (get : String → Option V) : Except String VecOpts := do
  let d ← match get "dimension" with
    | some (.int n) => if n < 0 then throw "dimension: negative" else pure n.toNat
    | none => throw "dimension is required"
    | some _ => throw "dimension: not an integer"
  let sf ← match get "similarityFunction" with
    | some (.str s) =>
      if simNames.contains s.toLower then pure (some s.toLower)
      else throw s!"unknown similarityFunction '{s}'"
    | none => throw "similarityFunction is required"
    | some _ => throw "similarityFunction must be a string"
  let m ← natOpt "M" (get "M")
  let efc ← natOpt "efConstruction" (get "efConstruction")
  let efr ← natOpt "efRuntime" (get "efRuntime")
  pure ⟨d, sf, m, efc, efr⟩

/-- **PROVEN**: no `dimension`, no vector index. -/
theorem vector_requires_dimension (get : String → Option V) (h : get "dimension" = none) :
    vectorOptions get = .error "dimension is required" := by
  simp [vectorOptions, h, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- **PROVEN**: no `similarityFunction`, no vector index. -/
theorem vector_requires_similarity (get : String → Option V) (n : Int) (hn : 0 ≤ n)
    (hd : get "dimension" = some (.int n)) (h : get "similarityFunction" = none) :
    vectorOptions get = .error "similarityFunction is required" := by
  have : ¬ n < 0 := by omega
  simp [vectorOptions, hd, h, this, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure,
    Except.pure]

/-- **PROVEN**: an accepted similarity name is stored lower-cased, so
`'Euclidean'` reaches `register_fields` as `"euclidean"` (C's `strcasecmp`). -/
theorem vector_similarity_lowered (get : String → Option V) (o : VecOpts)
    (h : vectorOptions get = .ok o) : ∃ s, get "similarityFunction" = some (.str s) ∧ o.similarity = some s.toLower := by
  unfold vectorOptions at h
  cases hd : get "dimension" with
  | none => simp [hd, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
  | some dv =>
    cases hs : get "similarityFunction" with
    | none =>
      cases dv <;> simp [hd, hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
      split at h <;> simp at h
    | some sv =>
      cases sv with
      | str s =>
        refine ⟨s, rfl, ?_⟩
        cases dv <;> simp [hd, hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
        split at h
        · simp at h
        · split at h
          · revert h
            cases natOpt "M" (get "M") <;> cases natOpt "efConstruction" (get "efConstruction") <;>
              cases natOpt "efRuntime" (get "efRuntime") <;> simp
            intro h; rw [← h]
          · simp at h
      | _ =>
        cases dv <;> simp [hd, hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
        all_goals (split at h <;> simp at h)

/-- **PROVEN**: an unknown similarity name is refused, even with `dimension: 0`
(`OPTIONS {dimension:0, similarityFunction:'bogus'}`). -/
theorem vector_unknown_similarity_refused (get : String → Option V) (s : String)
    (hs : get "similarityFunction" = some (.str s)) (hk : s.toLower ∉ simNames) :
    ∃ e, vectorOptions get = .error e := by
  unfold vectorOptions
  cases hd : get "dimension" with
  | none => simp [bind, Except.bind, throw, throwThe, MonadExceptOf.throw]
  | some dv =>
    cases dv <;> simp [hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure,
      Except.pure]
    split <;> simp

/-- **PROVEN**: an accepted similarity name is a known one, whatever the
dimension (`0` included). -/
theorem vector_similarity_known (get : String → Option V) (o : VecOpts)
    (h : vectorOptions get = .ok o) : ∃ s, o.similarity = some s ∧ s ∈ simNames := by
  obtain ⟨s, hs, ho⟩ := vector_similarity_lowered get o h
  refine ⟨s.toLower, ho, ?_⟩
  apply Classical.byContradiction
  intro hk
  obtain ⟨e, he⟩ := vector_unknown_similarity_refused get s hs hk
  rw [he] at h; cases h

/-- `FULLTEXT_OPTIONS` (`runtime.rs`) and the unknown-key refusal
(`runtime.rs`): the first key of the map, in order, outside it. -/
def fulltextOptions : List String := ["weight", "nostem", "phonetic", "language", "stopwords"]

def fulltextUnknown (keys : List String) : Option String := keys.find? (!fulltextOptions.contains ·)

theorem fulltextUnknown_none_iff (keys : List String) :
    fulltextUnknown keys = none ↔ ∀ k ∈ keys, k ∈ fulltextOptions := by
  simp [fulltextUnknown, List.find?_eq_none]

theorem natOpt_ok (key : String) (v : Option V) (r : Option Nat) :
    natOpt key v = .ok r ↔ (v = none ∧ r = none) ∨ ∃ n : Int, 0 ≤ n ∧ v = some (.int n) ∧ r = some n.toNat := by
  cases v with
  | none => simp [natOpt]; constructor <;> intro h <;> simp_all
  | some x =>
    cases x with
    | int n =>
      simp only [natOpt]
      by_cases hn : n < 0
      · simp [hn]; intro _ h; omega
      · simp [hn]; constructor
        · intro h; exact ⟨n, by omega, rfl, h.symm⟩
        · rintro ⟨_, _, rfl, rfl⟩; rfl
    | float | bool _ | str _ | other => simp [natOpt]

/-- **PROVEN**: every negative integer option is refused — the `*n as u64` / `as usize`
casts after the check never see a negative number. -/
theorem vector_negative_refused (get : String → Option V) (key : String)
    (hk : key ∈ ["dimension", "M", "efConstruction", "efRuntime"]) (n : Int) (hn : n < 0)
    (hg : get key = some (.int n)) : ∃ e, vectorOptions get = .error e := by
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
  have hbad : natOpt key (get key) = .error s!"{key}: negative" := by simp [natOpt, hg, hn]
  simp only [vectorOptions]
  rcases hk with rfl | rfl | rfl | rfl <;>
  · simp only [bind, Except.bind, hbad]
    repeat' split
    all_goals (first | exact ⟨_, rfl⟩ | simp_all)

/-- The `phonetic` key (`runtime.rs`), with `eq_ignore_ascii_case` abstracted
as `isDmEn`. -/
def phonetic (isDmEn : String → Bool) : Option V → Except String (Option String)
  | none => .ok none
  | some (.bool true) => .ok (some "dm:en")
  | some (.bool false) => .ok (some "")
  | some (.str s) => if isDmEn s then .ok (some "dm:en") else .error s!"Unsupported phonetic algorithm '{s}'"
  | some _ => .error "Phonetic must be bool or string"

theorem phonetic_codes (isDmEn : String → Bool) (v : Option V) (s : String)
    (h : phonetic isDmEn v = .ok (some s)) : s = "dm:en" ∨ s = "" := by
  cases v with
  | none => simp [phonetic] at h
  | some x =>
    cases x with
    | bool b => cases b <;> simp [phonetic] at h <;> simp [h]
    | str t => simp only [phonetic] at h; split at h <;> simp_all
    | int _ | float | other => simp [phonetic] at h

end RuntimeCore.Misc
