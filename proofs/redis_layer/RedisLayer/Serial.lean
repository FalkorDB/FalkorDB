import RedisLayer.BufferedIO
/-!
# `src/serializers/mod.rs` — v19 graph header and schema blocks

Encoders emit the logical `Writer` calls (`BufferedIO.W`); decoders consume them. By
`BufferedIO.roundtrip` the reader hands back exactly those calls, so a token-level round
trip is a byte-level one. Strings are byte lists; `lossy` is `String::from_utf8_lossy`,
of which we use only that it is the identity on valid UTF-8 (every Rust `String`).
-/
namespace RedisLayer.Serial
open RedisLayer.BufferedIO (W Bytes)

/-- `PHONETIC_OFF` = `"no"` (`text_index_options.rs`), C's code for phonetic off. -/
def PHON_OFF : Bytes := [110, 111]

/-- What we use of `String::from_utf8_lossy`. -/
structure Utf8 where
  valid : Bytes → Prop
  lossy : Bytes → Bytes
  lossy_valid : ∀ s, valid s → lossy s = s
  /-- `"no"` is ASCII, hence valid UTF-8 (so `cstr` returns it whole). -/
  valid_no : valid PHON_OFF

variable (U : Utf8)

-- RUST src/serializers/mod.rs `<Header as Encode<19>>::encode::null_terminated` [PROVEN] Serial.nullTerm: cstr_nullTerm, cstrB_nullTerm
-- RUST src/serializers/mod.rs `null_terminated` [PROVEN] Serial.nullTerm: cstr_nullTerm, cstrB_nullTerm
def nullTerm (s : Bytes) : Bytes := s ++ [0]

-- RUST graph/src/graph/graphblas/serialization.rs `read_cstring_bytes` [PROVEN] Serial.cstrB/rdCB (#4341: the buffer must end in its NUL, which is dropped; exact bytes): cstrB_nullTerm, cstrB_noterm_refused
/-- `read_cstring_bytes` on the buffer read: refused unless it ends in NUL, else that NUL dropped.
(It replaces `strip_null_terminator`, which took a buffer without the NUL whole.) -/
def cstrB (b : Bytes) : Option Bytes :=
  if b.getLast? = some 0 then some b.dropLast else none

-- RUST graph/src/graph/graphblas/serialization.rs `read_cstring` [PROVEN] Serial.cstr/rdCS (read_cstring_bytes, then String::from_utf8_lossy): cstr_nullTerm, cstr_noterm_refused
/-- `read_cstring`: `read_cstring_bytes`, then `String::from_utf8_lossy`. -/
def cstr (b : Bytes) : Option Bytes := (cstrB b).map U.lossy

@[simp] theorem cstrB_nullTerm (s : Bytes) : cstrB (nullTerm s) = some s := by
  simp [cstrB, nullTerm]

@[simp] theorem cstr_nullTerm_lossy (s : Bytes) : cstr U (nullTerm s) = some (U.lossy s) := by
  simp [cstr]

/-- A name survives `null_terminated` → `read_cstring`, including one that itself ends in NUL
(only the added terminator is removed). -/
theorem cstr_nullTerm (s : Bytes) (h : U.valid s) : cstr U (nullTerm s) = some s := by
  simp [U.lossy_valid s h]

/-- **#4341**: a buffer without its terminating NUL (an empty one included) is refused. -/
theorem cstrB_noterm_refused (b : Bytes) (h : b.getLast? ≠ some 0) : cstrB b = none := by
  simp [cstrB, h]

theorem cstr_noterm_refused (b : Bytes) (h : b.getLast? ≠ some 0) : cstr U b = none := by
  simp [cstr, cstrB_noterm_refused b h]

/-! ## Token decoders -/

abbrev Dec (α : Type) := List W → Option (α × List W)

def Dec.bind {α β} (p : Dec α) (f : α → Dec β) : Dec β := fun ts =>
  match p ts with
  | some (a, ts) => f a ts
  | none => none

def pure' {α} (a : α) : Dec α := fun ts => some (a, ts)

def rdU : Dec Nat
  | .u n :: ts => some (n, ts)
  | _ => none
def rdD : Dec Nat
  | .d n :: ts => some (n, ts)
  | _ => none
def rdB : Dec Bytes
  | .buf b :: ts => some (b, ts)
  | _ => none

def failD {α} : Dec α := fun _ => none

/-- `read_cstring_bytes(r)`. -/
def rdCB : Dec Bytes
  | .buf b :: ts => (cstrB b).map (·, ts)
  | _ => none

/-- `read_cstring(r)`. -/
def rdCS : Dec Bytes
  | .buf b :: ts => (cstr U b).map (·, ts)
  | _ => none

/-- `for _ in 0..n { … }` collecting into a `Vec`. -/
theorem Dec.bind_apply {α β} (p : Dec α) (f : α → Dec β) (ts : List W) :
    Dec.bind p f ts = match p ts with
      | some (a, ts) => f a ts
      | none => none := rfl
theorem Dec.bind_some {α β} (p : Dec α) (f : α → Dec β) (ts ts' : List W) (a : α)
    (h : p ts = some (a, ts')) : Dec.bind p f ts = f a ts' := by
  simp [Dec.bind, h]
@[simp] theorem rdU_u (n : Nat) (ts : List W) : rdU (.u n :: ts) = some (n, ts) := rfl
@[simp] theorem rdD_d (n : Nat) (ts : List W) : rdD (.d n :: ts) = some (n, ts) := rfl
@[simp] theorem rdB_buf (b : Bytes) (ts : List W) : rdB (.buf b :: ts) = some (b, ts) := rfl
@[simp] theorem rdCB_nullTerm (s : Bytes) (ts : List W) :
    rdCB (.buf (nullTerm s) :: ts) = some (s, ts) := by simp [rdCB]
@[simp] theorem rdCS_nullTerm (s : Bytes) (ts : List W) :
    rdCS U (.buf (nullTerm s) :: ts) = some (U.lossy s, ts) := by simp [rdCS]
theorem rdCS_valid (s : Bytes) (h : U.valid s) (ts : List W) :
    rdCS U (.buf (nullTerm s) :: ts) = some (s, ts) := by simp [U.lossy_valid s h]
@[simp] theorem pure'_apply {α} (a : α) (ts : List W) : pure' a ts = some (a, ts) := rfl

def rdMany {α} (p : Dec α) : Nat → Dec (List α)
  | 0 => pure' []
  | n+1 => Dec.bind p fun a => Dec.bind (rdMany p n) fun as => pure' (a :: as)

theorem rdMany_enc {α} (p : Dec α) (e : α → List W) (xs : List α)
    (hp : ∀ x ∈ xs, ∀ ts, p (e x ++ ts) = some (x, ts)) (ts : List W) :
    rdMany p xs.length ((xs.map e).flatten ++ ts) = some (xs, ts) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [rdMany, Dec.bind, List.length_cons, List.map_cons, List.flatten_cons,
      List.append_assoc]
    rw [hp x (by simp)]
    simp only
    rw [ih (fun y hy => hp y (by simp [hy]))]
    rfl

/-! ## Header -/

structure Header where
  name : Bytes
  nc : Nat
  ec : Nat
  dnc : Nat
  dec : Nat
  lc : Nat
  rc : Nat
  multiEdge : List Bool
  kc : Nat
  deriving DecidableEq, Repr

def b2u (b : Bool) : Nat := if b then 1 else 0

-- RUST src/serializers/mod.rs `<Header as Encode<19>>::encode` [PROVEN] Serial.encH: decH_encH
def encH (h : Header) : List W :=
  [.buf (nullTerm h.name), .u h.nc, .u h.ec, .u h.dnc, .u h.dec, .u h.lc, .u h.rc]
    ++ (h.multiEdge.map fun b => [W.u (b2u b)]).flatten ++ [.u h.kc]

-- RUST src/serializers/mod.rs `<Header as Decode<19>>::decode` [PROVEN] Serial.decH: decH_encH, decH_flag_nonzero; #4341 the name is read_cstring_bytes (exact bytes; no NUL refused): decH_name_unterminated_refused; #4120 vec_for_entries (capacity_to_reserve + try_reserve) refuses only a count the bytes left cannot hold at 8 bytes an entry (value_math vecForEntries_none_iff/vecForEntries_admits, arrGuard_sound), which the reads would fail on anyway: encoded schemas still pass
def decH : Dec Header :=
  Dec.bind rdCB fun nb =>
  Dec.bind rdU fun nc => Dec.bind rdU fun ec => Dec.bind rdU fun dnc =>
  Dec.bind rdU fun dec => Dec.bind rdU fun lc => Dec.bind rdU fun rc =>
  Dec.bind (rdMany (Dec.bind rdU fun f => pure' (decide (f ≠ 0))) rc) fun me =>
  Dec.bind rdU fun kc =>
  pure' ⟨nb, nc, ec, dnc, dec, lc, rc, me, kc⟩

/-- **Header round trip**, given the invariant that there is one multi-edge flag per
relationship type (which `fromGraph` establishes). The name is any byte string (since #4341
it is read as exact bytes, so it need not be UTF-8). -/
theorem decH_encH (h : Header) (hme : h.multiEdge.length = h.rc)
    (ts : List W) : decH (encH h ++ ts) = some (h, ts) := by
  obtain ⟨name, nc, ec, dnc, dec, lc, rc, me, kc⟩ := h
  simp only at hme
  subst hme
  have hm := rdMany_enc (Dec.bind rdU fun f => pure' (decide (f ≠ 0))) (fun b => [W.u (b2u b)]) me
    (by intro b _ ts; cases b <;> simp [Dec.bind, rdU, pure', b2u]) (W.u kc :: ts)
  simp only [decH, encH, Dec.bind, rdCB_nullTerm, rdU, List.cons_append, List.append_assoc, List.nil_append]
  rw [hm]
  simp [pure']

/-- **#4341**: a header whose name buffer does not end in NUL is refused. -/
theorem decH_name_unterminated_refused (nb : Bytes) (hb : nb.getLast? ≠ some 0) (ts : List W) :
    decH (.buf nb :: ts) = none := by
  simp [decH, Dec.bind, rdCB, cstrB_noterm_refused nb hb]

-- RUST src/serializers/mod.rs `Header::from_graph` [PROVEN] Serial.fromGraph: fromGraph_inv (flag count = rc)
/-- `Header::from_graph`: the flags come from the same tensor list as the count. -/
def fromGraph (name : Bytes) (nc ec dnc dec lc : Nat) (multi : List Bool) (kc : Nat) : Header :=
  ⟨name, nc, ec, dnc, dec, lc, multi.length, multi, kc⟩

theorem fromGraph_inv (name : Bytes) (nc ec dnc dec lc : Nat) (multi : List Bool) (kc : Nat) :
    (fromGraph name nc ec dnc dec lc multi kc).multiEdge.length
      = (fromGraph name nc ec dnc dec lc multi kc).rc := rfl

/-- A flag word other than 0/1 (a C writer is free to) decodes as `true`. -/
theorem decH_flag_nonzero (n : Nat) (hn : n ≠ 0) (ts : List W) :
    (Dec.bind rdU fun f => pure' (decide (f ≠ 0))) (.u n :: ts) = some (true, ts) := by
  simp [Dec.bind, rdU, pure', hn]

/-! ## Global decode/encode state -/

structure VKS (V G : Type) where
  vkeyMap : List (Bytes × V)
  graphVkeys : List (Bytes × G)

-- RUST src/serializers/mod.rs `VirtualKeyState::new` [PROVEN] Serial.VKS.new: VKS.clear_eq_new
def VKS.new {V G} : VKS V G := ⟨[], []⟩
-- RUST src/serializers/mod.rs `VirtualKeyState::clear` [PROVEN] Serial.VKS.clear: VKS.clear_eq_new
def VKS.clear {V G} (_ : VKS V G) : VKS V G := ⟨[], []⟩
theorem VKS.clear_eq_new {V G} (s : VKS V G) : s.clear = VKS.new := rfl

structure DS (P H F : Type) where
  pending : List (Bytes × P)
  placeholders : List (Bytes × H)
  finalized : List (Bytes × F)
  metaKeys : List Bytes

-- RUST src/serializers/mod.rs `DecodeState::new` [PROVEN] Serial.DS.new: DS.new_empty
def DS.new {P H F} : DS P H F := ⟨[], [], [], []⟩
-- RUST src/serializers/mod.rs `DecodeState::clear` [PROVEN] Serial.DS.clear: DS.clear_eq_new
def DS.clear {P H F} (_ : DS P H F) : DS P H F := ⟨[], [], [], []⟩
theorem DS.clear_eq_new {P H F} (s : DS P H F) : s.clear = DS.new := rfl
theorem DS.new_empty {P H F} : (DS.new : DS P H F).metaKeys = [] ∧ (DS.new : DS P H F).pending = [] :=
  ⟨rfl, rfl⟩

end RedisLayer.Serial
