import RedisLayer.Args

/-!
# `parse_query_flags` — the one flag parser of QUERY / RO_QUERY / PROFILE / EXPLAIN

The four query commands share
`src/commands/query_args.rs`. Models, line by line:

Arguments are raw byte strings (`Bytes`): `as_slice()` gives the bytes, so a non-UTF-8
argument is not special. `parse_integer` is `RedisModule_StringToLongLong`, i.e.
Redis `string2ll` on the whole byte string (`Args.string2ll`). `TIMEOUT_MAX.load` is
the parameter `tmax`.

`QFlags.compact`/`.schema` together are `QueryFlags::format`: `ReplyFormat::Verbose` is
`compact = false, schema = none`, `ReplyFormat::Compact { schema }` is `compact = true`;
`checkFormat` refuses the one pair `ReplyFormat` cannot hold (`SCHEMA_HASH` without
`--compact`, `parse_ok_format`).

Headline: `rust_c_agree_except_schema` — under the `GRAPH.CONFIG` invariant, Rust and C
fail with the corresponding error or read the same compact flag, version and timeout,
on every vector Rust does not refuse with one of the two Rust-only `SCHEMA_HASH` errors
(#3757: a malformed value, or `SCHEMA_HASH` without `--compact`).
`rust_c_agree_refuted` — the unrestricted `RustCAgree` does not
hold: `SCHEMA_HASH abc` is refused by Rust and skipped by C. `four_commands_share` —
the four commands reject exactly the same vectors and read the same flags.
-/

namespace RedisLayer

abbrev Bytes := List Nat

/-! ## Rust (`src/commands/query_args.rs`) -/

-- RUST src/commands/query_args.rs `up_to_nul` [PROVEN] QueryArgs.upToNul: nul_truncated_flag, rust_c_agree_except_schema (C strcasecmp sees the same prefix)
/-- `up_to_nul`: `s.iter().position(|&b| b == 0).map_or(s, |end| &s[..end])`. -/
def upToNul (s : Bytes) : Bytes :=
  match s.findIdx? (· == 0) with
  | some e => s.take e
  | none => s

/-- `MAX_ARGS`. -/
def maxArgs : Nat := 8

inductive QErr where
  | wrongArity | timeoutParse | timeoutMax | versionParse | schemaParse | schemaVerbose
  deriving DecidableEq, Repr

/-- The reply text (`WrongArity` is Redis' standard arity error). -/
def QErr.msg : QErr → String
  | .wrongArity => "wrong number of arguments"
  | .timeoutParse => "Failed to parse query timeout value"
  | .versionParse => "Failed to parse graph version value"
  | .schemaParse => "Failed to parse schema hash value"
  | .schemaVerbose => "SCHEMA_HASH requires --compact"
  | .timeoutMax =>
    "The query TIMEOUT parameter value cannot exceed the TIMEOUT_MAX configuration parameter value"

/-- `QueryFlags`; `version` is `u64::from(u32)`. `compact`/`schema` are the
locals `compact`/`schema` of the loop, which `checkFormat` turns into `format`. -/
structure QFlags where
  compact : Bool := false
  track : Bool := false
  timeout : Option Int := none
  version : Option Nat := none
  schema : Option Nat := none
  deriving DecidableEq, Repr

/-- `i64::cast_unsigned`: the same 64 bits as a `u64`. -/
def castUnsigned (s : Int) : Nat := (s % (2 ^ 64 : Int)).toNat

-- RUST src/commands/query_args.rs `parse_schema_hash` [PROVEN] QueryArgs.parseSchemaHash (string2ll cast_unsigned, else canonical u64): parseSchemaHash_dec, schema_hash_parsed, parse_documented (SCHEMA_HASH)
/-- `parse_schema_hash` (#3757): `string2ll` (`parse_integer`) cast to `u64`;
else a canonical unsigned decimal (`[1-9][0-9]*`, `str::parse::<u64>`, so ≤ `u64::MAX`). -/
def parseSchemaHash (v : Bytes) : Option Nat :=
  match string2ll v with
  | some s => some (castUnsigned s)
  | none =>
    match v with
    | [] => none
    | d :: _ =>
      if (49 ≤ d ∧ d ≤ 57) ∧ v.all isDig = true then (digitsVal v).filter (· ≤ u64Max)
      else none

/-- The flag loop. -/
def scanFlags (tmax : Int) : List Bytes → QFlags → Except QErr QFlags
  | [], f => .ok f
  | a :: rest, f =>
    if eqIC (upToNul a) (b "--compact") then scanFlags tmax rest { f with compact := true }
    else if eqIC (upToNul a) (b "--track-memory") then scanFlags tmax rest { f with track := true }
    else if eqIC (upToNul a) (b "timeout") then
      match rest with
      | [] => .error .timeoutParse                                    -- `next()` = None
      | v :: rest' =>
        match string2ll v with
        | none => .error .timeoutParse                                --
        | some t =>
          if tmax > 0 ∧ t > tmax then .error .timeoutMax              --
          else if t < 0 then .error .timeoutParse                     --
          else scanFlags tmax rest' { f with timeout := some t }      --
    else if eqIC (upToNul a) (b "version") then
      match rest with
      | [] => .error .versionParse
      | v :: rest' =>
        match string2ll v with
        | none => .error .versionParse
        | some n =>
          if 0 ≤ n ∧ n ≤ (uintMax : Int) then                          -- `u32::try_from`
            scanFlags tmax rest' { f with version := some n.toNat }
          else .error .versionParse
    else if eqIC (upToNul a) (b "schema_hash") then                   -- (#3757)
      match rest with
      | [] => .error .schemaParse
      | v :: rest' =>
        match parseSchemaHash v with
        | none => .error .schemaParse
        | some h => scanFlags tmax rest' { f with schema := some h }
    else scanFlags tmax rest f                                        -- unknown: skipped

/-- `flags.format = match (compact, schema)` (#3757): `SCHEMA_HASH` without
`--compact` is refused; every other pair is a `ReplyFormat`. -/
def checkFormat (r : QFlags) : Except QErr QFlags :=
  if r.compact = false ∧ r.schema.isSome = true then .error .schemaVerbose else .ok r

-- RUST src/commands/query_args.rs `parse_query_flags` [PROVEN] QueryArgs.parseQueryFlags/scanFlags/checkFormat: parse_total, parse_arity, parse_ok_scan, parse_ok_format (accepted flags are a ReplyFormat: SCHEMA_HASH only with --compact), parse_ok_iff (accepts exactly 3..8 args + Grammar + SCHEMA_HASH only with --compact, flagSeen/scan_seen), parse_documented, parse_timeout_nonneg, schema_hash_parsed, schema_hash_requires_compact (#3757 a908d8a23), rust_c_agree_except_schema (= C _read_flags on every vector unless Rust refuses a SCHEMA_HASH value or SCHEMA_HASH without --compact), rust_ok_c_ok, COUNTEREXAMPLES rust_c_agree_refuted / rust_c_same_accept_refuted / rust_c_agree_except_schemaParse_refuted (#3757), four_commands_share, #3009 regressions (nonutf8_keeps_compact, timeout_noncanonical_rejected, garbage_timeout_rejected, version_above_uint_rejected, arity_capped)
/-- `parse_query_flags`; `args` includes the command name. -/
def parseQueryFlags (tmax : Int) (args : List Bytes) : Except QErr QFlags :=
  if args.length < 3 ∨ args.length > maxArgs then .error .wrongArity
  else (scanFlags tmax (args.drop 3) {}).bind checkFormat

-- RUST src/commands/query_args.rs `parse_query_flags_with_parameters` [NOT COVERED] PARAMS-aware wrapper delegates to parse_flags with the new mode enabled
-- RUST src/commands/query_args.rs `parse_flags` [NOT COVERED] The legacy scan above does not model interleaving PARAMS with other flags or the extra arity and unknown-flag checks
-- RUST src/commands/query_args.rs `parse_parameters` [PROVEN] QueryArgs.paramFrame_ok (count already decoded; framing and byte bounds only, not UTF-8 or name validation)
/-- Frame a PARAMS block after its count has been parsed as a nonnegative integer.
Using `Nat` for the byte sum is equivalent at this limit: a saturated `usize`
would already exceed 16 MiB. -/
def paramFrame (count : Nat) (args : List Bytes) : Option (List Bytes × List Bytes) :=
  if count ≤ 1024 ∧ 2 * count ≤ args.length then
    let pairs := args.take (2 * count)
    if (pairs.map List.length).sum ≤ 16 * 1024 * 1024 then
      some (pairs, args.drop (2 * count))
    else none
  else none

theorem paramFrame_ok (count : Nat) (args pairs rest : List Bytes)
    (h : paramFrame count args = some (pairs, rest)) :
    count ≤ 1024 ∧ pairs.length = 2 * count ∧
      (pairs.map List.length).sum ≤ 16 * 1024 * 1024 ∧ pairs ++ rest = args := by
  by_cases hLen : count ≤ 1024 ∧ 2 * count ≤ args.length
  · by_cases hBytes : ((args.take (2 * count)).map List.length).sum ≤ 16 * 1024 * 1024
    · simp only [paramFrame, if_pos hLen, if_pos hBytes, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨hLen.1, by simp [Nat.min_eq_left hLen.2], hBytes, List.take_append_drop _ _⟩
    · simp only [paramFrame, if_pos hLen, if_neg hBytes, reduceCtorEq] at h
  · simp only [paramFrame, if_neg hLen, reduceCtorEq] at h

/-- An accepted vector passed the arity check and the loop, and its flags are a
`ReplyFormat`: a schema hash only with `--compact`. -/
theorem parse_ok_scan (tmax : Int) (args : List Bytes) (r : QFlags)
    (h : parseQueryFlags tmax args = .ok r) :
    3 ≤ args.length ∧ args.length ≤ maxArgs ∧ scanFlags tmax (args.drop 3) {} = .ok r ∧
      (r.schema.isSome = true → r.compact = true) := by
  unfold parseQueryFlags at h
  split at h
  · simp at h
  · rename_i hl
    cases hs : scanFlags tmax (args.drop 3) {} with
    | error e => rw [hs] at h; simp [Except.bind] at h
    | ok r' =>
      rw [hs] at h
      simp only [Except.bind, checkFormat] at h
      split at h
      · simp at h
      · rename_i hc
        simp only [Except.ok.injEq] at h
        subst h
        refine ⟨by omega, by omega, rfl, fun hs' => ?_⟩
        cases hr : r'.compact
        · exact absurd ⟨hr, hs'⟩ hc
        · rfl

/-- **`parse_ok_format`** (#3757): every accepted vector is a `ReplyFormat`: `SCHEMA_HASH`
is only ever read together with `--compact`. -/
theorem parse_ok_format (tmax : Int) (args : List Bytes) (r : QFlags)
    (h : parseQueryFlags tmax args = .ok r) : r.schema.isSome = true → r.compact = true :=
  (parse_ok_scan tmax args r h).2.2.2

/-! ## The four commands' front ends -/

-- RUST src/commands/query.rs `graph_query` [PROVEN] QueryArgs.queryFront (legacy flag path without PARAMS, ReplyFormat): four_commands_share, rust_c_agree_except_schema, rust_ok_c_ok, COUNTEREXAMPLES rust_c_agree_refuted (#3757: SCHEMA_HASH abc refused, C skips it) and rust_c_agree_except_schemaParse_refuted (SCHEMA_HASH without --compact refused, C skips it), parse_ok_iff, parse_documented; key/graph-creation part MODELLED in MultiDb.query (#2782 bug2782_same_name_other_db_aborts) and KeyName.rustReplicatedKey (#2653 bug2653_nonutf8_key_mangled refutes ReplicatedKeyIsStored)
def queryFront (tmax : Int) (args : List Bytes) : Except QErr QFlags := parseQueryFlags tmax args
-- RUST src/commands/ro_query.rs `graph_ro_query` [PROVEN] QueryArgs.roQueryFront (legacy flag path without PARAMS, ReplyFormat): four_commands_share (SCHEMA_HASH included, #3757), garbage_timeout_rejected (#3009 fixed 557f18868); RoQuery.ro_never_writes
def roQueryFront (tmax : Int) (args : List Bytes) : Except QErr QFlags := parseQueryFlags tmax args
-- RUST src/commands/profile.rs `graph_profile` [PROVEN] QueryArgs.profileFront (parse_query_flags, profile.rs:22): four_commands_share, profile_timeout_parsed, profile_timeout_garbage_rejected (#3009 fixed 557f18868), profile_other_args_ignored
def profileFront (tmax : Int) (args : List Bytes) : Except QErr (Option Int) :=
  (parseQueryFlags tmax args).map (·.timeout)
def explainFront (tmax : Int) (args : List Bytes) : Except QErr Unit :=
  (parseQueryFlags tmax args).map fun _ => ()

/-- **QUERY, RO_QUERY, PROFILE and EXPLAIN share one parser**: they fail on exactly the
same argument vectors with the same error, QUERY and RO_QUERY read identical flags, and
PROFILE reads the same timeout. (Historical: before `557f18868` each had its own loop and
they disagreed, e.g. RO_QUERY/PROFILE ignored `TIMEOUT abc`, QUERY rejected it, EXPLAIN
checked nothing.) -/
theorem four_commands_share (tmax : Int) (args : List Bytes) (e : QErr) :
    roQueryFront tmax args = queryFront tmax args ∧
    (queryFront tmax args = .error e ↔ profileFront tmax args = .error e) ∧
    (queryFront tmax args = .error e ↔ explainFront tmax args = .error e) ∧
    (∀ r, queryFront tmax args = .ok r → profileFront tmax args = .ok r.timeout ∧
      explainFront tmax args = .ok ()) := by
  unfold queryFront roQueryFront profileFront explainFront
  refine ⟨rfl, ?_, ?_, ?_⟩ <;> cases parseQueryFlags tmax args <;>
    simp [Except.map]

/-- Totality, with the exact outcome set: every argument vector is either accepted with
some flags or rejected with one of the six errors (no panic, no other reply). -/
theorem parse_total (tmax : Int) (args : List Bytes) :
    (∃ r, parseQueryFlags tmax args = .ok r) ∨
    (∃ e, parseQueryFlags tmax args = .error e ∧
      e ∈ [QErr.wrongArity, .timeoutParse, .timeoutMax, .versionParse, .schemaParse,
        .schemaVerbose]) := by
  cases h : parseQueryFlags tmax args with
  | ok r => exact .inl ⟨r, rfl⟩
  | error e => exact .inr ⟨e, rfl, by cases e <;> simp⟩

/-- The arity rule: exactly 3..8 arguments get past the first check. -/
theorem parse_arity (tmax : Int) (args : List Bytes) (h : args.length < 3 ∨ args.length > 8) :
    parseQueryFlags tmax args = .error .wrongArity := by
  simp [parseQueryFlags, maxArgs, h]

/-! ## Bounds on what is accepted -/

def Bounded (tmax : Int) (f : QFlags) : Prop :=
  (∀ t, f.timeout = some t → 0 ≤ t ∧ (tmax > 0 → t ≤ tmax)) ∧
  (∀ v, f.version = some v → v ≤ uintMax)

theorem scan_bounded (tmax : Int) : ∀ (l : List Bytes) (f r : QFlags),
    Bounded tmax f → scanFlags tmax l f = .ok r → Bounded tmax r
  | [], f, r, hf, h => by simp [scanFlags] at h; exact h ▸ hf
  | a :: rest, f, r, hf, h => by
    unfold scanFlags at h
    split at h
    · exact scan_bounded tmax rest _ r (by exact ⟨hf.1, hf.2⟩) h
    · split at h
      · exact scan_bounded tmax rest _ r (by exact ⟨hf.1, hf.2⟩) h
      · split at h
        · split at h
          · simp at h
          · rename_i v rest'
            split at h
            · simp at h
            · rename_i t _
              split at h
              · simp at h
              · split at h
                · simp at h
                · refine scan_bounded tmax rest' _ r ?_ h
                  refine ⟨?_, hf.2⟩
                  intro t' ht'; simp at ht'; subst ht'; constructor <;> omega
        · split at h
          · split at h
            · simp at h
            · rename_i v rest'
              split at h
              · simp at h
              · rename_i n _
                split at h
                · rename_i hn
                  refine scan_bounded tmax rest' _ r ?_ h
                  refine ⟨hf.1, ?_⟩
                  intro v' hv'; simp at hv'; subst hv'; omega
                · simp at h
          · split at h
            · split at h
              · simp at h
              · split at h
                · simp at h
                · exact scan_bounded tmax _ _ r (by exact ⟨hf.1, hf.2⟩) h
            · exact scan_bounded tmax rest f r hf h

/-- Every accepted timeout is non-negative and within `TIMEOUT_MAX` (when set); every
accepted version fits a C `uint`. So `compute_effective_timeout` never sees a negative
or over-the-max per-query value from a command (`Args.neg_timeout_falls_back` and
`Args.rustTimeout_exceeds` are now unreachable from QUERY/RO_QUERY/PROFILE). -/
theorem parse_timeout_nonneg (tmax : Int) (args : List Bytes) (r : QFlags)
    (h : parseQueryFlags tmax args = .ok r) : Bounded tmax r :=
  scan_bounded tmax _ {} r ⟨by simp, by simp⟩ (parse_ok_scan tmax args r h).2.2.1

/-! ## C (`cmd_dispatcher.c`: `_validate_command_arity` + `_read_flags`) -/

inductive CErr where
  | exceedsMax | badTimeout | badVersion | wrongArity
  deriving DecidableEq, Repr

structure CFlags where
  compact : Bool
  timeout : Int
  timeoutRw : Bool
  hash : Int          -- `GRAPH_HASH_MISSING` = -1
  deriving DecidableEq, Repr

/-- The timeout C substitutes for `TIMEOUT 0` when `timeout_rw` is set. -/
def dflt (c : TCfg) : Int := if c.timeoutDefault = 0 then c.timeoutMax else c.timeoutDefault

def cInit (c : TCfg) : CFlags :=
  if c.timeoutMax ≠ 0 ∨ c.timeoutDefault ≠ 0 then
    { compact := false, timeoutRw := true, hash := -1, timeout := dflt c }
  else { compact := false, timeoutRw := false, hash := -1, timeout := c.legacy }

/-- The scan loop. `strcasecmp` compares the C strings, i.e. the bytes up to the first
NUL (`upToNul`); `RedisModule_StringToLongLong` is `string2ll` on the whole argument and
writes its result only on success. -/
def cScan (c : TCfg) : List Bytes → CFlags → Except CErr CFlags
  | [], f => .ok f
  | a :: rest, f =>
    if eqIC (upToNul a) (b "--compact") then cScan c rest { f with compact := true }
    else if eqIC (upToNul a) (b "timeout") then
      match rest with
      | [] => .error .badTimeout
      | x :: rest' =>
        let parsed := string2ll x
        let t := parsed.getD f.timeout
        if c.timeoutMax ≠ 0 ∧ t > c.timeoutMax then .error .exceedsMax
        else
          let t := if t = 0 ∧ f.timeoutRw then dflt c else t
          if parsed.isNone ∨ t < 0 then .error .badTimeout
          else cScan c rest' { f with timeout := t }
    else if eqIC (upToNul a) (b "version") then
      match rest with
      | [] => .error .badVersion
      | x :: rest' =>
        match string2ll x with
        | some v => if v < 0 ∨ v > uintMax then .error .badVersion
                    else cScan c rest' { f with hash := v }
        | none => .error .badVersion
    else cScan c rest f

/-- `_validate_command_arity` (`argc` in 3..8) then `_read_flags` on `argv[3..]`. -/
def cReadFlags (c : TCfg) (args : List Bytes) : Except CErr CFlags :=
  if args.length < 3 ∨ args.length > 8 then .error .wrongArity
  else cScan c (args.drop 3) (cInit c)

end RedisLayer
