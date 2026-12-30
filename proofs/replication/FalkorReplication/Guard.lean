/-
# `src/divergence_guard.rs`, modelled function by function

Every Redis module API call the guard makes is a boundary, not logic: its
behaviour is taken as an *input* (the flags a `Context` reports, what
`INFO replication` answers, whether a `ctx.call` errored). The guard's own logic
— which of those inputs lead to "return", "exit(1)", or "schedule a resync" —
is then a total function here, and the theorems say exactly what it does.

| here | there |
| --- | --- |
| `Flags`, `isReplayed`   | `is_replayed` (`src/divergence_guard.rs`) — `REPLICATED \| LOADING` intersect |
| `onFailure`             | `on_failure` |
| `forceFullResync`       | `force_full_resync` |
| `masterAddress`         | `master_address` |
| `logPayload`            | `log_payload`, `GRAPH_NAME_BUDGET = 56` |
| `clip`, `clipAux`, `width` | `clip`, `LOG_LINE_BUDGET = 880` |

Boundaries (inputs, not axioms): `Context::get_flags`, `ctx.server_info(..).field`,
`ctx.call("REPLICAOF", ..)` success/failure, `EffectsPayload::describe` (the
list of lines it yields; it is modelled in proofs/effects_codec), `log_text`
(`src/redis_type.rs`, the escaping every message gets before `log_warning`; an
input `lt` here), `log_warning` (recorded as an `Act.log`), `std::process::exit(1)` (`Act.exit`), and
`ctx.create_timer(0, ..)` (`Act.timer`).
-/
namespace Falkor.Guard

/-- The two `ContextFlags` bits the guard looks at. -/
structure Flags where
  replicated : Bool
  loading    : Bool
deriving DecidableEq, Repr

-- RUST src/divergence_guard.rs `is_replayed` [PROVEN] Guard.isReplayed: isReplayed_iff, onFailure_client_noop
/-- `is_replayed` (`divergence_guard.rs`):
`flags.intersects(REPLICATED | LOADING)`. -/
def isReplayed (f : Flags) : Bool := f.replicated || f.loading

/-- Observable effects, in order. -/
inductive Act where
  | log   (s : String)
  | exit
  | timer (graph : String)
  | call  (args : List String)
deriving DecidableEq, Repr

-- RUST src/divergence_guard.rs `log_payload` [PROVEN] Guard.logPayload: logPayload_none, logPayload_length, onFailure_logs_payload_only_when_replayed
/-- `log_payload`: `None` logs nothing; otherwise one warning per
description line, the graph name clipped to `GRAPH_NAME_BUDGET` (56) and the line
to `LOG_LINE_BUDGET` (880) (`c budget s` is `clip(s, budget)`, modelled
abstractly here, the concrete `clip` is below), the whole message passed through
`log_text` (`lt`). `lines` is `EffectsPayload::describe(buf)`. -/
def logPayload (c : Nat → String → String) (lt : String → String) (graph : String)
    (lines : Option (List String)) : List Act :=
  match lines with
  | none    => []
  | some ls => ls.map fun l =>
      .log (lt ("Diverged payload on '" ++ c 56 graph ++ "': " ++ c 880 l))

-- RUST src/divergence_guard.rs `on_failure` [PROVEN] Guard.onFailure: onFailure_client_noop, onFailure_loading_exits, onFailure_replicated_resyncs, onFailure_logs_payload_only_when_replayed; guardReplica_spec, stepNode_failure_matches_guard, guard_loading_halts (Redis ctx flags/timer/exit are inputs/effects)
/-- `on_failure`. The `msg*` are the formatted warning texts, logged through
`log_text` (`lt`); the model keeps their order relative to the other effects,
which is what matters. -/
def onFailure (c : Nat → String → String) (lt : String → String) (f : Flags)
    (graph msgLoad msgRepl : String) (lines : Option (List String)) : List Act :=
  if !isReplayed f then []
  else if f.loading then
    [.log (lt msgLoad)] ++ logPayload c lt graph lines ++ [.exit]
  else
    [.log (lt msgRepl)] ++ logPayload c lt graph lines ++ [.timer graph]

-- RUST src/divergence_guard.rs `master_address` [PROVEN] Guard.masterAddress: masterAddress_some, masterAddress_none_missing (INFO fields are inputs)
/-- `master_address`: both fields must be present and non-empty. -/
def masterAddress (host port : Option String) : Option (String × String) :=
  match host, port with
  | some h, some p => if h.isEmpty || p.isEmpty then none else some (h, p)
  | _, _ => none

-- RUST src/divergence_guard.rs `force_full_resync` [PROVEN] Guard.forceFullResync: forceFullResync_exit_iff, forceFullResync_no_one_first, forceFullResync_success (ctx.call result is an input)
/-- `force_full_resync`. `ok1` / `ok2`: whether each `REPLICAOF` call
succeeded (a Redis boundary). Every failure path ends in `exit`. -/
def forceFullResync (host port : Option String) (ok1 ok2 : Bool) : List Act :=
  match masterAddress host port with
  | none => [.log "no master", .exit]
  | some (h, p) =>
    if !ok1 then [.call ["REPLICAOF", "NO", "ONE"], .log "no one failed", .exit]
    else if !ok2 then
      [.call ["REPLICAOF", "NO", "ONE"], .call ["REPLICAOF", h, p], .log "reattach failed", .exit]
    else
      [.call ["REPLICAOF", "NO", "ONE"], .call ["REPLICAOF", h, p], .log "resync initiated"]

theorem getLast?_cons_append_single {α} (a x : α) (l : List α) :
    (a :: (l ++ [x])).getLast? = some x := by
  rw [← List.cons_append]; exact List.getLast?_concat

/-! ### Theorems: on_failure / is_replayed -/

theorem isReplayed_iff (f : Flags) : isReplayed f = true ↔ (f.replicated = true ∨ f.loading = true) := by
  simp [isReplayed]

/-- A client-sent command (neither flag) has no effect at all: no log, no exit,
no resync. This is the "any client can take a replica down" guard. -/
theorem onFailure_client_noop (c lt) (f : Flags) (g m1 m2 l) (h : isReplayed f = false) :
    onFailure c lt f g m1 m2 l = [] := by
  simp [onFailure, h]

/-- Under `LOADING` the guard always ends in `exit(1)`, and never schedules a resync. -/
theorem onFailure_loading_exits (c lt) (f : Flags) (g m1 m2 l) (h : f.loading = true) :
    (onFailure c lt f g m1 m2 l).getLast? = some .exit ∧
    ∀ g', Act.timer g' ∉ onFailure c lt f g m1 m2 l := by
  have hr : isReplayed f = true := by simp [isReplayed, h]
  refine ⟨?_, ?_⟩
  · simp only [onFailure, hr, h]
    simp only [Bool.not_true, Bool.false_eq_true, ite_false, ite_true]; exact List.getLast?_concat
  · intro g' hm
    simp [onFailure, hr, h, logPayload] at hm
    cases l <;> simp_all

/-- Replicated and not loading: log, then exactly one resync timer for this
graph as the final action, and never `exit`. -/
theorem onFailure_replicated_resyncs (c lt) (f : Flags) (g m1 m2 l)
    (hr : f.replicated = true) (hl : f.loading = false) :
    (onFailure c lt f g m1 m2 l).getLast? = some (.timer g) ∧ Act.exit ∉ onFailure c lt f g m1 m2 l := by
  have hr' : isReplayed f = true := by simp [isReplayed, hr]
  refine ⟨?_, ?_⟩
  · simp only [onFailure, hr', hl]
    simp only [Bool.not_true, Bool.false_eq_true, ite_false]; exact List.getLast?_concat
  · intro hm
    simp [onFailure, hr', hl, logPayload] at hm
    cases l <;> simp_all

/-- The payload is logged only inside the gate. -/
theorem onFailure_logs_payload_only_when_replayed (c lt) (f : Flags) (g m1 m2 l) :
    onFailure c lt f g m1 m2 l ≠ [] → isReplayed f = true := by
  intro h; cases hf : isReplayed f <;> simp_all [onFailure]

/-! ### log_payload -/

theorem logPayload_none (c lt g) : logPayload c lt g none = [] := rfl

theorem logPayload_length (c lt g ls) : (logPayload c lt g (some ls)).length = ls.length := by
  simp [logPayload]

/-! ### master_address -/

theorem masterAddress_some (h p : Option String) (a b : String) :
    masterAddress h p = some (a, b) ↔ h = some a ∧ p = some b ∧ a ≠ "" ∧ b ≠ "" := by
  cases h <;> cases p <;> simp [masterAddress]
  rename_i x y
  by_cases hx : x.isEmpty <;> by_cases hy : y.isEmpty <;>
    simp_all [String.isEmpty_iff]
  rintro rfl rfl; exact ⟨hx, hy⟩

theorem masterAddress_none_missing (p : Option String) : masterAddress none p = none := by
  cases p <;> rfl

/-! ### force_full_resync -/

/-- Every failure path exits; the success path never does. -/
theorem forceFullResync_exit_iff (h p ok1 ok2) :
    Act.exit ∈ forceFullResync h p ok1 ok2 ↔ (masterAddress h p = none ∨ ok1 = false ∨ ok2 = false) := by
  unfold forceFullResync
  cases hm : masterAddress h p with
  | none => simp
  | some hp => obtain ⟨a, b⟩ := hp; cases ok1 <;> cases ok2 <;> simp

/-- When it proceeds, `REPLICAOF NO ONE` is always the first call — the one that
drops the cached replication id so the reconnect cannot be a partial resync. -/
theorem forceFullResync_no_one_first (h p ok1 ok2) (a b : String) (hm : masterAddress h p = some (a, b)) :
    (forceFullResync h p ok1 ok2).head? = some (.call ["REPLICAOF", "NO", "ONE"]) := by
  simp only [forceFullResync, hm]; cases ok1 <;> cases ok2 <;> rfl

/-- The reattach targets exactly the address `INFO replication` reported. -/
theorem forceFullResync_success (h p) (a b : String) (hm : masterAddress h p = some (a, b)) :
    forceFullResync h p true true =
      [.call ["REPLICAOF", "NO", "ONE"], .call ["REPLICAOF", a, b], .log "resync initiated"] := by
  simp [forceFullResync, hm]

/-! ### clip

`s.len()` is the UTF-8 byte length. A string is modelled as its `List Char`;
`bytes cs = Σ utf8Size`. Since the PR that runs every message through
`log_text`, `clip` measures what a char takes *in the log*: a control character
is written as its `escape_debug` (`\0 \t \r \n` two bytes, any other `\u{h}` four
plus its hex digits), every other character, `%` included (`log_text` doubles it
and the printf in `RedisModule_Log` halves it again), its UTF-8 bytes. -/

def LOG_LINE_BUDGET : Nat := 880
def GRAPH_NAME_BUDGET : Nat := 56

def bytes (cs : List Char) : Nat := (cs.map Char.utf8Size).sum

/-- `char::is_control`: general category Cc, `U+0000..=U+001F` and `U+007F..=U+009F`. -/
def isControl (c : Char) : Bool := c.toNat < 0x20 || (0x7f ≤ c.toNat && c.toNat ≤ 0x9f)

/-- `c.escape_debug().len()` for a control character. -/
def escLen (c : Char) : Nat :=
  if c = '\x00' ∨ c = '\t' ∨ c = '\r' ∨ c = '\n' then 2
  else if c.toNat < 16 then 5 else 6

/-- What one char adds to `logged` in `clip`. -/
def width (c : Char) : Nat := if isControl c then escLen c else c.utf8Size

def logged (cs : List Char) : Nat := (cs.map width).sum

/-- Byte offsets that are char boundaries: prefix sums, including `0` and `len`. -/
def isBoundary (cs : List Char) (i : Nat) : Bool :=
  (List.range (cs.length + 1)).any fun k => bytes (cs.take k) == i

/-- The `char_indices` loop of `clip`: `acc` is `logged` so far; `some e` = the loop
returned at the char starting at byte `e`, `none` = it ran to the end. -/
def clipAux (B : Nat) : List Char → Nat → Option Nat
  | [], _ => none
  | c :: t, acc =>
    if acc + width c > B then some 0 else (clipAux B t (acc + width c)).map (c.utf8Size + ·)

-- RUST src/divergence_guard.rs `clip` [PROVEN] Guard.clip/clipAux: clip_spec (char boundary, logged size <= budget, longest, cut = rest), clip_plain_spec (no control char: the byte-budget spec of before log_text), clip_prefix_chars + #guard UTF-8 and escape cases
/-- `clip(s, B)`: `none` = returned unchanged; `some (end, cut)` = `&s[..end]` kept
and `cut = s.len() - end` bytes reported cut. -/
def clip (B : Nat) (cs : List Char) : Option (Nat × Nat) :=
  (clipAux B cs 0).map fun e => (e, bytes cs - e)

theorem take_bytes_le (cs : List Char) (k : Nat) : bytes (cs.take k) ≤ bytes cs := by
  induction cs generalizing k with
  | nil => simp [bytes]
  | cons c t ih => cases k <;> simp_all [bytes]

theorem sum_take_mono (f : Char → Nat) :
    ∀ (cs : List Char) (i j : Nat), i ≤ j → ((cs.take i).map f).sum ≤ ((cs.take j).map f).sum
  | [], _, _, _ => by simp
  | _ :: _, 0, _, _ => by simp
  | _ :: _, _ + 1, 0, h => by omega
  | c :: t, i + 1, j + 1, h => by
    have := sum_take_mono f t i j (by omega)
    simp only [List.take_succ_cons, List.map_cons, List.sum_cons]; omega

theorem clipAux_spec (B : Nat) : ∀ (cs : List Char) (acc : Nat),
    (acc + logged cs ≤ B → clipAux B cs acc = none) ∧
    (acc ≤ B → acc + logged cs > B → ∃ k < cs.length,
      clipAux B cs acc = some (bytes (cs.take k)) ∧
      acc + logged (cs.take k) ≤ B ∧ acc + logged (cs.take (k + 1)) > B)
  | [], acc => by
    refine ⟨fun _ => rfl, fun _ h => ?_⟩; simp [logged] at h; omega
  | c :: t, acc => by
    have ih := clipAux_spec B t (acc + width c)
    refine ⟨fun h => ?_, fun hb h => ?_⟩
    · simp only [logged, List.map_cons, List.sum_cons] at h
      have : ¬ acc + width c > B := by omega
      simp only [clipAux, this, ite_false]
      rw [ih.1 (by simp only [logged]; omega)]; rfl
    · by_cases hw : acc + width c > B
      · exact ⟨0, by simp, by simp [clipAux, hw, bytes], by simp [logged]; omega,
          by simp [logged]; omega⟩
      · simp only [logged, List.map_cons, List.sum_cons] at h
        obtain ⟨k, hk, he, h1, h2⟩ := ih.2 (by omega) (by simp only [logged]; omega)
        refine ⟨k + 1, by simp; omega, ?_, ?_, ?_⟩
        · simp [clipAux, hw, he, bytes]
        · simp only [logged, List.take_succ_cons, List.map_cons, List.sum_cons] at h1 ⊢; omega
        · simp only [logged, List.take_succ_cons, List.map_cons, List.sum_cons] at h2 ⊢; omega

/-- `clip` is correct: a line whose logged form fits the budget is untouched;
otherwise the kept prefix is `k` whole chars (so it ends on a char boundary), its
logged form fits the budget, it is the longest such prefix, and the reported cut
is exactly the rest (kept + cut = original length). -/
theorem clip_spec (B : Nat) (cs : List Char) :
    (logged cs ≤ B → clip B cs = none) ∧
    (logged cs > B → ∃ k < cs.length,
        clip B cs = some (bytes (cs.take k), bytes cs - bytes (cs.take k)) ∧
        bytes (cs.take k) ≤ bytes cs ∧ logged (cs.take k) ≤ B ∧
        (∀ j, logged (cs.take j) ≤ B → j ≤ k)) := by
  have hs := clipAux_spec B cs 0
  refine ⟨fun h => by simp [clip, hs.1 (by omega)], fun h => ?_⟩
  obtain ⟨k, hk, he, h1, h2⟩ := hs.2 (by omega) (by omega)
  refine ⟨k, hk, by simp [clip, he], take_bytes_le _ _, by omega, fun j hj => ?_⟩
  rcases Nat.lt_or_ge k j with hl | hl
  · have := sum_take_mono width cs (k + 1) j hl
    simp only [logged] at h2 hj; omega
  · exact hl

theorem logged_plain : ∀ (cs : List Char), (∀ c ∈ cs, isControl c = false) → logged cs = bytes cs
  | [], _ => rfl
  | c :: t, h => by
    have ht := logged_plain t (fun x hx => h x (List.mem_cons_of_mem _ hx))
    simp only [logged, bytes, List.map_cons, List.sum_cons] at ht ⊢
    simp [width, h c (List.mem_cons_self ..), ht]

/-- With no control character (what `clip` saw before `log_text`), `clip` at
`LOG_LINE_BUDGET` is the byte-budget clip it was: a line within budget is
untouched, otherwise the kept prefix ends on a char boundary, fits the budget,
is the longest such prefix, and the reported cut is exactly the rest. -/
theorem clip_plain_spec (cs : List Char) (hp : ∀ c ∈ cs, isControl c = false) :
    (bytes cs ≤ LOG_LINE_BUDGET → clip LOG_LINE_BUDGET cs = none) ∧
    (bytes cs > LOG_LINE_BUDGET → ∃ e, clip LOG_LINE_BUDGET cs = some (e, bytes cs - e) ∧
        isBoundary cs e = true ∧ e ≤ LOG_LINE_BUDGET ∧ e ≤ bytes cs ∧
        (∀ j, j ≤ LOG_LINE_BUDGET → isBoundary cs j = true → j ≤ e)) := by
  have hl := logged_plain cs hp
  have hs := clip_spec LOG_LINE_BUDGET cs
  refine ⟨fun h => hs.1 (by omega), fun h => ?_⟩
  obtain ⟨k, hk, he, hle, h1, hmax⟩ := hs.2 (by omega)
  have hpre : ∀ m, logged (cs.take m) = bytes (cs.take m) := fun m =>
    logged_plain _ (fun x hx => hp x (List.mem_of_mem_take hx))
  refine ⟨bytes (cs.take k), he, ?_, by rw [← hpre]; exact h1, hle, fun j hj hb => ?_⟩
  · simp only [isBoundary, List.any_eq_true, List.mem_range, beq_iff_eq]
    exact ⟨k, by omega, rfl⟩
  · simp only [isBoundary, List.any_eq_true, List.mem_range, beq_iff_eq] at hb
    obtain ⟨m, _, rfl⟩ := hb
    have hm := hmax m (by rw [hpre]; exact hj)
    exact sum_take_mono _ cs m k hm

/-- The kept prefix is a prefix of whole characters (so slicing never panics). -/
theorem clip_prefix_chars (B : Nat) (cs : List Char) (e c : Nat) (h : clip B cs = some (e, c)) :
    ∃ k ≤ cs.length, bytes (cs.take k) = e := by
  by_cases hl : logged cs ≤ B
  · rw [(clip_spec B cs).1 hl] at h; cases h
  · obtain ⟨k, hk, he, -⟩ := (clip_spec B cs).2 (by omega)
    rw [he] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
    exact ⟨k, by omega, h.1⟩

-- Concrete checks against the Rust behaviour.
#guard clip 880 ("é".toList ++ List.replicate 880 'a') == some (880, 2)
#guard clip 880 (List.replicate 881 'a') == some (880, 1)
#guard clip 880 (List.replicate 880 'a') == none
-- 'é' is 2 bytes; 'é' ++ 879 'a' = 881 bytes: boundaries 0,2,3,…,881 → 880 kept, 1 cut
#guard clip 880 ("é".toList ++ List.replicate 879 'a') == some (880, 1)
-- 440 two-byte chars then one more: 882 bytes, boundaries even → end 880
#guard clip 880 (List.replicate 441 'é') == some (880, 2)
-- a 3-byte char straddling 880: 879 'a' then '€' (3 bytes) = 882 → end 879
#guard clip 880 (List.replicate 879 'a' ++ ['€']) == some (879, 3)
-- `\n` is logged as two bytes: 441 of them (441 bytes) take 882 in the log → 440 kept
#guard clip 880 (List.replicate 441 '\n') == some (440, 1)
#guard clip 880 (List.replicate 440 '\n') == none
-- `\u{1b}` takes 6, `\u{1}` 5, `%` 1
#guard clip 5 ['\x1b'] == some (0, 1)
#guard clip 5 ['\x01'] == none
#guard clip 3 ['%', '%', '%', '%'] == some (3, 1)
-- a 57-byte graph name keeps 56
#guard clip GRAPH_NAME_BUDGET (List.replicate 57 'g') == some (56, 1)

end Falkor.Guard
