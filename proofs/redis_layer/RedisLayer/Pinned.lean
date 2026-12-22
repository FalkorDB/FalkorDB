import RedisLayer.Commands2
import RedisLayer.Config
import RedisLayer.Bulk
import RedisLayer.RoundTrip
import RedisLayer.StreamReader
import RedisLayer.GraphCore
import RedisLayer.QuerySession
import RedisLayer.SlowLog
import RedisLayer.TelemetryLoop
import RedisLayer.ModuleInit
import RedisLayer.RoQuery
import RedisLayer.ConfigRewrite
import RedisLayer.SerialEntry
import RedisLayer.TelemetryReg
/-!
# What mutation testing found unpinned

Each theorem here states behaviour of the Rust that the other theorems of the project leave open.
-/
namespace RedisLayer.Pinned
open RedisLayer

/-! ## Command handlers: arity, replies, replication -/
section
open RedisLayer.Commands

/-- `AUX END` replies `0` and is replicated. -/
theorem debug_end : debugCmd ["GRAPH.DEBUG", "AUX", "END"] = (.int 0, true) := by decide

/-- An unknown `DEBUG` subcommand is an error and is never replicated. -/
theorem debug_unknown_not_replicated :
    debugCmd ["GRAPH.DEBUG", "NOPE"] = (.err "Unknown DEBUG subcommand: NOPE", false) := by decide

/-- `SLOWLOG` takes one or two arguments after the command name, no more and no fewer. -/
theorem slowlog_arity (args : List String) (g : Bool) :
    slowlogCmd args g = .wrongArity ↔ args.length = 0 ∨ 3 ≤ args.length := by
  unfold slowlogCmd
  split
  · constructor
    · intro _; omega
    · intro _; rfl
  · constructor
    · intro h
      split at h
      · cases h
      · split at h
        · split at h <;> cases h
        · cases h
    · intro _; omega

/-- A bare `UDF LIST` has no library filter and does not include the code. -/
theorem udf_list_plain : udfCmd ["GRAPH.UDF", "LIST"] = .ok (.list none false) := by decide

/-- Identifiers may mix letters, digits and `_`; other characters are refused. -/
theorem validIdent_examples :
    validIdent "Person_2".toList = true ∧ validIdent "_a1".toList = true ∧
    validIdent "azAZ_09".toList = true ∧ validIdent "z".toList = true ∧
    validIdent "a-b".toList = false ∧ validIdent "a b".toList = false ∧
    validIdent "a.b".toList = false := by decide

/-- A well-formed request with 1 to 255 distinct valid properties, no name longer than 512 bytes,
is accepted. -/
theorem consArgs_accepts (parse : String → Option Int) (key lbl cnt : String) (props : List String)
    (_hll : lbl.utf8ByteSize ≤ 512) (_hpl : ∀ p ∈ props, p.utf8ByteSize ≤ 512)
    (hl : validIdent lbl.toList = true) (h1 : 1 ≤ props.length) (h2 : props.length ≤ 255)
    (hv : ∀ p ∈ props, validIdent p.toList = true) (hd : props.Nodup)
    (hc : parse cnt = some (props.length : Int)) :
    consArgs parse (["CREATE", key, "UNIQUE", "NODE", lbl, "PROPERTIES", cnt] ++ props)
      = .ok ⟨true, .unique, .node, lbl, props⟩ := by
  have e1 : up "CREATE" = "CREATE" := by decide
  have e2 : up "UNIQUE" = "UNIQUE" := by decide
  have e3 : up "NODE" = "NODE" := by decide
  have e4 : up "PROPERTIES" = "PROPERTIES" := by decide
  have hr : ¬ ((props.length : Int) < 1 ∨ (props.length : Int) > 255) := by omega
  have ha : props.any (fun p => !validIdent p.toList) = false := by
    rw [List.any_eq_false]; intro p hp; simp [hv p hp]
  simp only [List.cons_append, List.nil_append, consArgs, e1, e2, e3, e4, hc, hr, ha, hl]
  simp [hd]

/-- The edge loader accepts exactly the batches that fit in the reserved ids. -/
theorem edgeRecords_ok_iff (reserved : Nat) (records : List (List (Option Nat))) :
    (∃ out, edgeRecords reserved records = .ok out) ↔ records.length ≤ reserved := by
  unfold edgeRecords
  split
  · constructor
    · intro ⟨_, h⟩; cases h
    · intro h; omega
  · constructor
    · intro _; omega
    · intro _; exact ⟨_, rfl⟩

/-- The constraint retry loop reports success only if some attempt succeeded. -/
theorem settle_true_has_success (os : List (Option Abort)) (budget : Nat)
    (h : (settle os budget).2 = true) : none ∈ os := by
  induction os generalizing budget with
  | nil => simp [settle] at h
  | cons o os ih =>
    cases o with
    | none => simp
    | some a =>
      apply List.mem_cons_of_mem
      cases a <;> simp only [settle] at h <;> (try (split at h)) <;>
        first | exact ih _ h | cases h

/-- A successful first attempt settles in one try. -/
theorem settle_success (os : List (Option Abort)) (budget : Nat) :
    settle (none :: os) budget = (1, true) := rfl

/-- A transient refusal with no retries left ends the loop unsettled. -/
theorem settle_deadline (os : List (Option Abort)) :
    settle (some .paused :: os) 0 = (1, false) ∧ settle (some .stale :: os) 0 = (1, false) ∧
    settle (some .needsWriteLock :: os) 0 = (1, false) := by
  simp [settle]

/-- A committed constraint change is announced only if it was not replayed, the effect buffer
was built, and an inline create's status could be read back. -/
theorem applyCons_announce_iff (m : Abort → String) (create replayed bg found built : Bool) :
    (applyCons m create replayed (.ok bg) none found built).announce = true ↔
      replayed = false ∧ (create = false ∨ bg = true ∨ found = true) ∧ built = true := by
  cases create <;> cases replayed <;> cases bg <;> cases found <;> cases built <;>
    simp [applyCons]

/-- A refused `create_constraint` / `drop_constraint` neither spawns validation nor announces. -/
theorem applyCons_error_inert (m : Abort → String) (create replayed : Bool) (e : String)
    (k : Option Abort) (found built : Bool) :
    (applyCons m create replayed (.error e) k found built).spawn = false ∧
    (applyCons m create replayed (.error e) k found built).announce = false := by
  simp only [applyCons]; split <;> exact ⟨rfl, rfl⟩

/-- Only a replayed "already exists" is forgiven; every other error is returned. -/
theorem applyCons_error_reply (m : Abort → String) (create replayed : Bool) (e : String)
    (k : Option Abort) (found built : Bool)
    (h : replayed = false ∨ e ≠ "Constraint already exists") :
    (applyCons m create replayed (.error e) k found built).reply = .error e := by
  simp only [applyCons]
  split
  · rename_i c
    simp at c
    rcases h with h | h
    · simp [h] at c
    · exact absurd c.2 h
  · rfl

/-- `as_i64` undoes `as_u64` on every `i64`, so a negative value survives the round trip. -/
theorem asI64_asU64 (v : Int) (h1 : -(2 ^ 63) ≤ v) (h2 : v < 2 ^ 63) :
    asI64 (.inr (asU64 (.inl v))) = v := by
  have e : asU64 (.inl v) = (v % 2 ^ 64).toNat := rfl
  rw [e]
  by_cases h : (v % 2 ^ 64).toNat < 2 ^ 63
  · simp only [asI64, ite_eq_left h]; omega
  · simp only [asI64, ite_eq_right h]; omega

end

/-! ## `GRAPH.CONFIG` -/

/-- `GET` is dispatched exactly for three arguments. -/
theorem dispatch_get_iff (argc : Nat) (sub : List Nat) :
    dispatch argc sub = .get ↔ argc = 3 ∧ upA sub = b "GET" := by
  unfold dispatch
  by_cases h : argc < 3
  · simp [h]; omega
  · by_cases hg : upA sub = b "GET"
    · by_cases h3 : argc = 3
      · simp [hg, h3]
      · simp [h, hg, h3]
    · simp only [h, hg, ite_false, and_false, iff_false]
      split
      · split <;> simp
      · simp

/-- `SET` is dispatched exactly for complete name/value pairs. -/
theorem dispatch_set_iff (argc : Nat) (sub : List Nat) :
    dispatch argc sub = .set ↔ 4 ≤ argc ∧ argc % 2 = 0 ∧ upA sub = b "SET" := by
  have ne : b "SET" ≠ b "GET" := by decide
  unfold dispatch
  by_cases h : argc < 3
  · simp [h]; omega
  · by_cases hs : upA sub = b "SET"
    · simp only [h, hs, ne, ite_false, ite_true, and_true]
      split
      · simp; omega
      · simp; omega
    · simp only [h, hs, ite_false, and_false, iff_false]
      split
      · split <;> simp
      · simp

/-- Fewer than three arguments is a wrong-arity error whatever the subcommand. -/
theorem dispatch_short (argc : Nat) (sub : List Nat) (h : argc < 3) :
    dispatch argc sub = .wrongArity := by simp [dispatch, h]

/-- A non-negative `RESULTSET_SIZE`, zero included, is stored as given. -/
theorem resultsetSize_nonneg (v : List Nat) (x : Int) (h : rustParseI64 v = some x) (h0 : 0 ≤ x) :
    validate .resultsetSize v = .ok x := by
  have : ¬ x < 0 := by omega
  simp [validate, h, this]

/-- Setting `CMD_INFO` turns it on exactly when the value is `yes`. -/
theorem cmdInfo_applies (c : Cfg) (v : List Nat) (x : Int) (h : validate .cmdInfo v = .ok x) :
    (apply1 c (.cmdInfo, x)).cmdInfo = eqIC v (b "yes") := by
  simp only [validate] at h
  split at h
  · rename_i hy
    cases h; simp [apply1, hy]
  · rename_i hy
    split at h
    · cases h; simp [apply1, hy]
    · cases h

/-! ## `parse_count` -/

/-- An accepted count fits in a non-negative `i64`. -/
theorem parseCount_le (s : List Nat) (v : Nat) (h : Bulk.parseCount s = some v) : v ≤ 2 ^ 63 - 1 := by
  simp only [Bulk.parseCount] at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h
  · rename_i hle; cases h; exact hle
  · cases h

/-- `i64::MAX` is accepted, one more is refused, and `9` is a digit like any other. -/
theorem parseCount_bounds :
    Bulk.parseCount (b "9223372036854775807") = some 9223372036854775807 ∧
    Bulk.parseCount (b "9223372036854775808") = none ∧
    Bulk.parseCount (b "9") = some 9 := by decide

/-! ## Pipe framing and restore payloads -/

/-- The pipe stream is the framed chunks followed by eight zero bytes. -/
theorem pipeStream_terminator (B : Nat) (xs : List BufferedIO.W) :
    (BufferedIO.pipeStream B xs).drop (BufferedIO.frame (BufferedIO.writeAll B xs)).length
      = [0, 0, 0, 0, 0, 0, 0, 0] := by
  simp only [BufferedIO.pipeStream, List.drop_left]
  decide

/-- An empty restore payload is not a tagged one. -/
theorem isTagged_empty : BufferedIO.Stream.isTagged [] = false := rfl

/-! ## Graph registry, write detection, error text -/
section
open RedisLayer.GraphCore

/-- A lookup by key returns a graph registered in that database under exactly that name. -/
theorem reg_at_sound (r : Reg) (db : Nat) (k : List Char) (g : Nat) (h : r.at db k = some g) :
    ∃ e ∈ r, e.db = db ∧ e.name = k ∧ e.g = g := by
  simp only [Reg.at, Option.map_eq_some_iff] at h
  obtain ⟨e, he, hg⟩ := h
  have hp := List.find?_some he
  simp only [decide_eq_true_eq] at hp
  exact ⟨e, List.mem_of_find?_eq_some he, hp.1, hp.2, hg⟩

/-- A query counts as a modification exactly when some counter or the effect count is non-zero. -/
theorem modified_false_iff (s : Stats) (effects : Nat) :
    modified s effects = false ↔
      s.nodesCreated = 0 ∧ s.nodesDeleted = 0 ∧ s.relsCreated = 0 ∧ s.relsDeleted = 0 ∧
      s.propsSet = 0 ∧ s.propsRemoved = 0 ∧ s.labelsAdded = 0 ∧ s.labelsRemoved = 0 ∧
      s.idxCreated = 0 ∧ s.idxDropped = 0 ∧ effects = 0 := by
  simp [modified, Nat.pos_iff_ne_zero, and_assoc]

/-- Each NUL in an error message becomes a space; the other bytes stay. -/
theorem sanitise_space : sanitise [97, 0, 98] = [97, 32, 98] := by decide

end

/-! ## Query session -/

/-- `escalate` answers `Ok(true)` exactly when the session was not already a writer. -/
theorem escalate_newly (s s' : QuerySession.S) (i : Int) (a : List QuerySession.Att) (r : Bool)
    (h : QuerySession.escalate s i a = some (.ok r, s')) :
    r = true ↔ ∀ nr, s.mode ≠ some (.writer nr) := by
  unfold QuerySession.escalate at h
  split at h
  · rename_i nr hm
    simp at h
    obtain ⟨rfl, -⟩ := h
    simp [hm]
  · rename_i m hm
    split at h
    · cases h
    · simp at h
      obtain ⟨rfl, -⟩ := h
      simp only [true_iff]
      exact fun nr e => hm nr e
    · simp at h

/-! ## Slow log -/
section
open RedisLayer.SlowLog

/-- A truncated string ends in three dots. -/
theorem truncate_dots (s t : SlowLog.Bytes) (hl : STR_MAX_LEN < s.length) (h : truncate s = some t) :
    ∃ p, strPrefix s = some p ∧ t = p ++ b "..." := by
  have e : b "..." = [46, 46, 46] := by decide
  simp only [truncate] at h
  rw [ite_eq_left hl] at h
  simp only [Option.map_eq_some_iff] at h
  obtain ⟨p, hp, rfl⟩ := h
  exact ⟨p, hp, by simp [e]⟩

/-- `RESET` leaves the log as a new one, cached minimum latency included. -/
theorem reset_eq_new (s : SL) : reset s = SL.new := rfl

/-- Every row of the `SLOWLOG` reply has five fields. -/
theorem reply_rows_five (s : SL) : ∀ n ∈ replyLen s, n = 5 := by
  simp [replyLen]

end

/-! ## Telemetry -/
section
open RedisLayer.Telemetry

/-- The running-query row reports the replicated flag as `1` or `0`. -/
theorem runningRow_replicated {F : Type} (recv : Int) (g q : String) (d : F) :
    (runningRow recv g q d true)[9]? = some (.int 1) ∧
    (runningRow recv g q d false)[9]? = some (.int 0) := ⟨rfl, rfl⟩

/-- A batch graph is dropped off-thread exactly when the batch holds its last reference. -/
theorem releaseSpawns_last (strong : List Nat) (i n : Nat) (h : strong[i]? = some n) :
    (releaseSpawns strong)[i]? = some (decide (n = 1)) := by
  simp [releaseSpawns, h]

/-- The first start creates the sender, the field names and the thread. -/
theorem start_fresh (f : Flusher) (h : f.sender = false) :
    (start f).sender = true ∧ (start f).names = true ∧ (start f).thread = true := by
  simp [start, h]

/-- After shutdown the module holds neither the sender nor the thread handle. -/
theorem shutdown_releases (f : Flusher) (e : Option Wait) :
    (shutdown f e).sender = false ∧ (shutdown f e).thread = false := by
  unfold shutdown; split <;> exact ⟨rfl, rfl⟩

/-- A drain that fills the batch does not report the channel closed, even if it emptied it. -/
theorem drain_full_not_closed {α} (batch queue : List α) (closed : Bool)
    (h : FLUSH_BATCH_MAX - batch.length ≤ queue.length) :
    (drain batch queue closed).2.2 = false := by
  simp [drain, h]

/-- A drain that empties the queue before the batch is full reports whether it is closed. -/
theorem drain_short_closed {α} (batch queue : List α) (closed : Bool)
    (h : queue.length < FLUSH_BATCH_MAX - batch.length) :
    (drain batch queue closed).2.2 = closed := by
  have : ¬ FLUSH_BATCH_MAX - batch.length ≤ queue.length := by omega
  simp [drain, this]

/-- Failures are logged whenever there are any, in the singular for one. -/
theorem failMsg_text :
    failMsg 1 "g" = some "telemetry: 1 entry for graph 'g' could not be appended to its stream" ∧
    failMsg 2 "g" = some "telemetry: 2 entries for graph 'g' could not be appended to its stream" := by
  decide

end

/-! ## Thread count -/

/-- A configured thread count is used as is. -/
theorem threadCount_configured (cfg : Int) (par : Option Nat) (h : 0 < cfg) :
    ModuleInit.threadCount cfg par = cfg := by
  unfold ModuleInit.threadCount; split <;> omega

/-- Unset, it is the machine's parallelism, and 4 when that is unknown. -/
theorem threadCount_unset (cfg : Int) (h : cfg ≤ 0) (n : Nat) :
    ModuleInit.threadCount cfg (some n) = n ∧ ModuleInit.threadCount cfg none = 4 := by
  have : ¬ cfg > 0 := by omega
  simp [ModuleInit.threadCount, this]

/-! ## Write detection, queue limit, eviction, re-keying -/

/-- A plan is a write exactly when it commits or changes an index. -/
theorem isWrite_iff (plan : List GraphCore.Op) :
    GraphCore.isWrite plan = true ↔
      .commit ∈ plan ∨ .createIndex ∈ plan ∨ .dropIndex ∈ plan := by
  simp only [GraphCore.isWrite, List.any_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨o, ho, (rfl | rfl) | rfl⟩
    · exact .inl ho
    · exact .inr (.inl ho)
    · exact .inr (.inr ho)
  · rintro (h | h | h)
    · exact ⟨_, h, .inl (.inl rfl)⟩
    · exact ⟨_, h, .inl (.inr rfl)⟩
    · exact ⟨_, h, .inr rfl⟩

/-- Admission counts the query in, and only below the limit. -/
theorem admit_counts (c m n : Nat) : GraphCore.admitQ c m = some n ↔ c < m ∧ n = c + 1 := by
  unfold GraphCore.admitQ
  split <;> simp <;> omega

/-- Each write clause, `CALL` of a write procedure included, is a mutation the RO check must see. -/
theorem write_clauses_mutate :
    Ro.mutatesC .update = true ∧ Ro.mutatesC .createIndex = true ∧ Ro.mutatesC .dropIndex = true ∧
    Ro.mutatesC .ftDrop = true ∧ Ro.mutatesC (.call true) = true ∧ Ro.mutatesC (.call false) = false ∧
    Ro.mutatesPC .update = true ∧ Ro.mutatesPC .createIndex = true ∧
    Ro.mutatesPC .dropIndex = true ∧ Ro.mutatesPC .ftDrop = true ∧ Ro.hasWriteProcC (.call true) = true ∧
    Ro.mutates [] = false ∧ Ro.mutates [.read, .update] = true := by
  simp [Ro.mutates, Ro.mutatesC, Ro.mutatesPC, Ro.hasWriteProcC]

/-- A full slow log evicts an entry of lowest latency. -/
theorem argmin_is_min (es : List SlowLog.E) (hne : es ≠ []) :
    ∃ e, es[SlowLog.argmin es]? = some e ∧ ∀ x ∈ es, e.latency ≤ x.latency := by
  induction es with
  | nil => exact absurd rfl hne
  | cons a as ih =>
    cases as with
    | nil => exact ⟨a, by simp [SlowLog.argmin], by simp⟩
    | cons c cs =>
      obtain ⟨m, hm, hmin⟩ := ih (by simp)
      have e : SlowLog.argmin (a :: c :: cs)
          = if ((c :: cs).getD (SlowLog.argmin (c :: cs)) a).latency < a.latency
            then SlowLog.argmin (c :: cs) + 1 else 0 := by
        simp [SlowLog.argmin]
      have g : (c :: cs).getD (SlowLog.argmin (c :: cs)) a = m := by
        rw [List.getD_eq_getElem?_getD, hm]; rfl
      rw [e, g]
      split
      · rename_i h
        refine ⟨m, by simpa using hm, fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx
        · omega
        · exact hmin x hx
      · rename_i h
        refine ⟨a, by simp, fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx
        · omega
        · have := hmin x hx; omega

/-- A refused write lock applies, spawns, announces and signals nothing. -/
theorem consWorker_refused (m : Commands.Abort → String) (a : Commands.Abort) (k : Bool)
    (p : Commands.ApplyOut) :
    Commands.consWorker m (some a) k p = (⟨.error (m a), false, false⟩, false) := rfl

/-- `CONFIG REWRITE` writes a negative value with its minus sign. -/
theorem rewrite_negative (x : Int) (h : x < 0) :
    (ConfigRewrite.rewriteVal x).head? = some ('-').toNat := by
  have e : ('-').toNat = 45 := by decide
  simp [ConfigRewrite.rewriteVal, h, e]

/-- A queued telemetry entry is re-keyed to where its own graph is registered. -/
theorem nameOf_resolve (reg : GraphCore.Reg) (gs : List Telemetry.BG) (g : Nat)
    (h : g ∈ gs.map (·.graph)) :
    Telemetry.nameOf (Telemetry.resolveGraphs reg gs) g
      = (reg.get g).map (fun e => (e.db, e.name)) := by
  induction gs with
  | nil => simp at h
  | cons x xs ih =>
    by_cases hx : x.graph = g
    · simp [Telemetry.nameOf, Telemetry.resolveGraphs, Telemetry.resolveOne, hx]
    · have h' : g ∈ xs.map (·.graph) := by
        rcases List.mem_cons.mp h with e | e
        · exact absurd e.symm hx
        · exact e
      have := ih h'
      simpa [Telemetry.nameOf, Telemetry.resolveGraphs, Telemetry.resolveOne, hx] using this

/-- Decoded index fields are gathered under their attribute, keeping every field in order. -/
theorem group_by_attribute (x y : List Nat) (h : x ≠ y) (f g k : Serial.Fld) :
    Serial.group [(x, f), (y, g), (x, k)] = [(x, [f, k]), (y, [g])] := by
  have h' : y ≠ x := fun e => h e.symm
  simp [Serial.group, Serial.addField, h, h']

/-- The smallest `i64` parses, and one below it does not. -/
theorem parseI64_min :
    rustParseI64 (b "-9223372036854775808") = some (-9223372036854775808) ∧
    rustParseI64 (b "-9223372036854775809") = none := by decide

/-! ## Limits and failed batches -/

/-- A write honours its own timeout once either new-style timeout config is set, however small. -/
theorem timeoutRw_iff (c : TCfg) : timeoutRw c = true ↔ 0 < c.timeoutMax ∨ 0 < c.timeoutDefault := by
  simp [timeoutRw]

/-- A full attribute dictionary (65,535 names) does not grow. -/
theorem getOrCreate_full (dict : List (List Nat)) (name : List Nat) (h : dict.length = 65535)
    (hn : dict.idxOf? name = none) : Bulk.getOrCreate dict name = (dict, 65535) := by
  simp [Bulk.getOrCreate, hn, h]

/-- A batch whose load failed is never rebuilt and rerun; it reaches its error reply. -/
theorem bulkConc_failed_no_rerun (begin auth keyed stale valid rs : Bool) :
    Commands.bulkFlowConc begin false auth keyed stale valid rs
      = some ((if begin then ["discard"] else []) ++ ["error"]) := by
  simp [Commands.bulkFlowConc]

/-! ## Persisted and wire values -/

/-- The type byte in front of each value of the v19 stream. -/
theorem type_tags :
    BufferedIO.TYPE_BYTES = 0 ∧ BufferedIO.TYPE_DOUBLE = 2 ∧ BufferedIO.TYPE_SIGNED = 3 ∧
    BufferedIO.TYPE_UNSIGNED = 4 ∧ BufferedIO.TYPE_BLOB = 6 := by decide

/-- The vector similarity codes a saved index is read back with. -/
theorem similarity_codes :
    Serial.simName 0 = "euclidean".toUTF8.toList.map (·.toNat) ∧
    Serial.simName 1 = "ip".toUTF8.toList.map (·.toNat) ∧
    Serial.simName 2 = "cosine".toUTF8.toList.map (·.toNat) := ⟨rfl, rfl, rfl⟩

/-- A UTF-8 continuation byte is one from `0x80` to `0xBF`, both included. -/
theorem continuation_bytes :
    SlowLog.cont 0x7F = false ∧ SlowLog.cont 0x80 = true ∧ SlowLog.cont 0xBF = true ∧
    SlowLog.cont 0xC0 = false := by decide

/-- `:`, the byte after `9`, is not a digit. -/
theorem parseI64_colon : rustParseI64 (b ":") = none ∧ rustParseI64 (b "1:") = none := by decide

/-! ## Retries and shutdown -/

/-- A `Stale` upgrade leaves the session holding the write lock. -/
theorem upgrade_stale_keeps_lock (s : QuerySession.SS) (registered : Bool)
    (auth : Option QuerySession.WriteAbort)
    (h : (QuerySession.upgradeSt s registered auth).1 = .inr ()) :
    (QuerySession.upgradeSt s registered auth).2.writer = true := by
  unfold QuerySession.upgradeSt at *
  by_cases hw : s.writer = true
  · rw [ite_eq_left hw] at h; cases h
  · rw [ite_eq_right hw] at h ⊢
    by_cases hr : (!registered) = true
    · rw [ite_eq_left hr] at h; cases h
    · rw [ite_eq_right hr] at h ⊢
      cases auth with
      | some a => cases h
      | none =>
        dsimp only at h ⊢
        split
        · rename_i t ht; rw [ht] at h; cases h
        · rfl

/-- Only a timeout means the flusher is still running. -/
theorem stopped_false_iff (e : Option Telemetry.Wait) :
    Telemetry.stopped e = false ↔ e = some .timeout := by
  cases e with
  | none => simp [Telemetry.stopped]
  | some w => cases w <;> simp [Telemetry.stopped]

end RedisLayer.Pinned
