import GraphPersist.Persist.Store
/-! # Payload directory, matrix lists, the graph, the decoder -/
namespace GraphPersist.Persist
open GraphPersist

/-! ## Payload directory (`EncodeState`, serialization.rs) -/

inductive St where
  | init | nodes | delNodes | edges | delEdges | schema | labelsM | relM | adj | lblsM | cch | final
  deriving DecidableEq, Repr

def St.toU : St → Nat
  | .init => 0 | .nodes => 1 | .delNodes => 2 | .edges => 3 | .delEdges => 4 | .schema => 5
  | .labelsM => 6 | .relM => 7 | .adj => 8 | .lblsM => 9 | .cch => 10 | .final => 11

/-- `EncodeState::from_u64` (:150). -/
def St.ofU : Nat → Option St
  | 0 => some .init | 1 => some .nodes | 2 => some .delNodes | 3 => some .edges
  | 4 => some .delEdges | 5 => some .schema | 6 => some .labelsM | 7 => some .relM
  | 8 => some .adj | 9 => some .lblsM | 10 => some .cch | 11 => some .final | _ => none

theorem St.ofU_toU (s : St) : St.ofU s.toU = some s := by cases s <;> rfl
theorem St.toU_lt (s : St) : s.toU < 2 ^ 64 := by cases s <;> decide

/-- `from_u64` refuses every value past `Final = 11` (`_ => None`). -/
theorem St.ofU_none (v : Nat) (h : 12 ≤ v) : St.ofU v = none := by
  match v, h with
  | v + 12, _ => rfl

-- RUST graph/src/graph/graphblas/serialization.rs `EncodeState::from_u64` [PROVEN] Persist.St.ofU_iff (from_u64 v = Some s iff s as u64 = v), St.ofU_none (v >= 12 refused: CchIndices = 10, Final = 11 are the last tags), St.ofU_toU
/-- `EncodeState::from_u64` is exactly the inverse of the `#[repr(u64)]` discriminant:
`from_u64 v = Some s` iff `s as u64 == v` (so every tag the encoder writes decodes to its state,
and nothing else decodes). -/
theorem St.ofU_iff (v : Nat) (s : St) : St.ofU v = some s ↔ s.toU = v := by
  constructor
  · intro h
    by_cases hv : v < 12
    · have : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 ∨ v = 5 ∨ v = 6 ∨ v = 7 ∨ v = 8 ∨ v = 9 ∨ v = 10 ∨ v = 11 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        cases s <;> simp_all [St.ofU, St.toU]
    · rw [St.ofU_none v (by omega)] at h; cases h
  · rintro rfl; exact St.ofU_toU s

/-- The states `decode_payload_directory` (decoder/mod.rs) accepts: all but
`CchIndices` (no CCH index in this module), `Init` and `Final` (never saved). -/
def St.accepted : St → Bool
  | .init | .cch | .final => false
  | _ => true

/-- `PayloadEntry` (:160). -/
structure Entry where
  st : St
  count : Nat
  offset : Nat
  deriving DecidableEq, Repr

/-- `encode_graph` lines 79-83: count, then `(state, count)` per payload (offsets stay home). -/
def encDir (es : List Entry) : Stream :=
  encU es.length ++ es.flatMap fun e => encU e.st.toU ++ encU e.count

/-- The directory loop of `decode_payload_directory` (decoder/mod.rs), which
`rdb_load_graph` (:128) and `load_graph_from_reader` (:509) call: both words are read
before the state is checked, and an unknown, `CchIndices`, `Init` or `Final` state fails. -/
def decDirEntry : Dec (St × Nat) :=
  readU.bind fun s => readU.bind fun c =>
    match St.ofU s with
    | some st => if st.accepted then Dec.pure (st, c) else Dec.fail
    | none => Dec.fail

-- RUST src/serializers/decoder/mod.rs `decode_payload_directory` [PROVEN] Persist.decDir/decDirEntry/St.accepted: decDir_rt (with buildPayloads_accepted, EntryOK.accepted), decDirEntry_refuses, decDir_refuses_cch; #4120 vec_for_entries at 16 bytes an entry (state + count words) refuses only a count the bytes left cannot hold (value_math vecForEntries_none_iff), which the reads would fail on anyway: abstracted
def decDir : Dec (List (St × Nat)) := readU.bind fun n => rep decDirEntry n

/-- Every directory the encoder writes reads back (`build_payloads` lists only accepted
states; `buildPayloads_accepted`, `EntryOK.accepted`). -/
theorem decDir_rt (es : List Entry) (hn : es.length < 2 ^ 64) (hc : ∀ e ∈ es, e.count < 2 ^ 64)
    (hs : ∀ e ∈ es, e.st.accepted = true) :
    RT decDir (encDir es) (es.map fun e => (e.st, e.count)) := by
  have hent : ∀ e : Entry, e.count < 2 ^ 64 → e.st.accepted = true →
      RT decDirEntry (encU e.st.toU ++ encU e.count) (e.st, e.count) := by
    intro e he ha
    have := RT_bind (readU_rt _ (St.toU_lt e.st))
      (f := fun s => readU.bind fun c => match St.ofU s with
        | some st => if st.accepted then Dec.pure (st, c) else Dec.fail | none => Dec.fail)
      (RT_bind (readU_rt _ he) (f := fun c => match St.ofU e.st.toU with
        | some st => if st.accepted then Dec.pure (st, c) else Dec.fail | none => Dec.fail)
        (by rw [St.ofU_toU]; simp only [ha, ite_true]; exact RT_pure _))
    simpa [decDirEntry] using this
  have hrep := RT_rep decDirEntry (fun p : St × Nat => encU p.1.toU ++ encU p.2)
    (fun p => p.2 < 2 ^ 64 ∧ p.1.accepted = true) (fun p hp => by simpa using hent ⟨p.1, p.2, 0⟩ hp.1 hp.2)
    (es.map fun e => (e.st, e.count))
    (by intro p hp; obtain ⟨e, he, rfl⟩ := List.mem_map.1 hp; exact ⟨hc e he, hs e he⟩)
  have := RT_bind (readU_rt es.length hn) (f := fun n => rep decDirEntry n) (by simpa using hrep)
  simpa [decDir, encDir, List.flatMap_map] using this

/-- #3793: a directory entry naming `CchIndices`, `Init` or `Final` is refused once its two
words are read, before any payload; before, 10 read as `Final` and its payload was skipped
unread, misaligning the stream. -/
theorem decDirEntry_refuses (st : St) (hs : st.accepted = false) (c : Nat) (hc : c < 2 ^ 64)
    (r : Stream) : decDirEntry (encU st.toU ++ encU c ++ r) = .err := by
  have h1 := (readU_rt _ (St.toU_lt st)).1 (encU c ++ r)
  have h2 := (readU_rt _ hc).1 r
  simp only [decDirEntry, Dec.bind, List.append_assoc, h1, h2, St.ofU_toU, hs]
  rfl

/-- …in particular a v20 key listing a CCH index payload (tag 10) fails at its directory. -/
theorem decDir_refuses_cch (c : Nat) (hc : c < 2 ^ 64) (r : Stream) :
    decDir (encU 1 ++ (encU St.cch.toU ++ encU c ++ r)) = .err := by
  have h1 := (readU_rt 1 (by decide)).1 (encU St.cch.toU ++ encU c ++ r)
  have h2 := decDirEntry_refuses .cch rfl c hc r
  simp only [decDir, Dec.bind, h1, rep, h2]

/-! ## Indexed matrix lists (`LabelsMatrices` / `RelationMatrices` arms of `encode_payload`) -/

/-- `for (i, x) in xs.iter().enumerate() { write_unsigned(i); x.encode(w) }`. -/
def encIdx {β : Type} (enc : β → Stream) (xs : List β) : Stream :=
  ((List.range xs.length).zip xs).flatMap fun (i, x) => encU i ++ enc x

-- RUST src/serializers/decoder/mod.rs `decode_label_matrices` [PROVEN] Persist.decIdx/decIdxFrom (#4341: each matrix's label id must be its position, out.len()): decIdx_rt, decIdx_refuses_out_of_order
/-- `decode_label_matrices` (#4341): `for _ in 0..n { let id = read_unsigned()?;
if id != out.len() { Err }; out.push(decode()?) }`. `k` is `out.len()`: the matrix's position,
all label matrices being written in the one `LabelsMatrices` payload `build_payloads` lists
(as for the tensors, `decTn`). -/
def decIdxFrom {β : Type} (d : Dec β) : Nat → Nat → Dec (List β)
  | _, 0 => Dec.pure []
  | k, n + 1 => readU.bind fun i =>
      if i = k then d.bind fun x => (decIdxFrom d (k + 1) n).bind fun xs => Dec.pure (x :: xs)
      else Dec.fail

def decIdx {β : Type} (d : Dec β) (n : Nat) : Dec (List β) := decIdxFrom d 0 n

structure Codec (α : Type) where
  enc : α → Stream
  dec : Dec α
  good : α → Prop
  rt : ∀ a, good a → RT dec (enc a) a

theorem decIdxFrom_rt {β : Type} (C : Codec β) : ∀ (xs : List β) (k : Nat),
    k + xs.length ≤ 2 ^ 64 → (∀ x ∈ xs, C.good x) →
    RT (decIdxFrom C.dec k xs.length) (((List.range' k xs.length).zip xs).flatMap fun (i, x) => encU i ++ C.enc x) xs
  | [], _, _, _ => RT_pure []
  | x :: xs, k, hk, hg => by
    have h2 := decIdxFrom_rt C xs (k + 1) (by simp at hk; omega) (fun y hy => hg y (by simp [hy]))
    have hin := RT_bind (C.rt x (hg x (by simp)))
      (f := fun x' => (decIdxFrom C.dec (k + 1) xs.length).bind fun ys => Dec.pure (x' :: ys))
      (RT_bind h2 (f := fun ys => Dec.pure (x :: ys)) (RT_pure _))
    have hin' : RT ((fun i => if i = k then C.dec.bind (fun x' => (decIdxFrom C.dec (k + 1) xs.length).bind
        fun ys => Dec.pure (x' :: ys)) else Dec.fail) k)
        (C.enc x ++ ((((List.range' (k + 1) xs.length).zip xs).flatMap fun (i, x) => encU i ++ C.enc x) ++ []))
        (x :: xs) := by
      show RT (if k = k then _ else _) _ _
      rw [if_pos rfl]; exact hin
    have := RT_bind (readU_rt k (by simp at hk; omega)) (f := fun i => if i = k then
      C.dec.bind (fun x' => (decIdxFrom C.dec (k + 1) xs.length).bind fun ys => Dec.pure (x' :: ys))
      else Dec.fail) hin'
    simpa [decIdxFrom, List.range'_succ, List.append_assoc] using this

theorem decIdx_rt {β : Type} (C : Codec β) (xs : List β) (hn : xs.length < 2 ^ 64) (hg : ∀ x ∈ xs, C.good x) :
    RT (decIdx C.dec xs.length) (encIdx C.enc xs) xs := by
  have := decIdxFrom_rt C xs 0 (by omega) hg
  simpa [decIdx, encIdx, List.range_eq_range'] using this

/-- **#4341**: a matrix whose id is not its position is refused before it is read. -/
theorem decIdx_refuses_out_of_order {β : Type} (d : Dec β) (k n j : Nat) (hj : j < 2 ^ 64) (hjk : j ≠ k)
    (r : Stream) : decIdxFrom d k (n + 1) (encU j ++ r) = .err := by
  simp only [decIdxFrom, Dec.bind, (readU_rt j hj).1, hjk, ite_false]
  rfl

/-! ## Relation tensors: the type-slot check (#3967) -/

/-- `MAX_TYPE_ID` (endpoint_index.rs): the largest type id the endpoint index's `u16` type
column stores (`u16::MAX` is its empty marker). -/
def maxTypeId : Nat := 65534

-- RUST src/serializers/decoder/mod.rs `check_type_fits` [PROVEN] Persist.checkTypeFits: checkTypeFits_false (index > maxTypeId = 65534 with edges refused), decTn_refuses
/-- `check_type_fits(type_idx, edge_count)` (decoder/mod.rs): refuse a type that holds edges
and whose id does not fit the type column (`edge_type_slot(type_idx).is_none()`). -/
def checkTypeFits (idx ec : Nat) : Bool := decide (ec = 0 ∨ idx ≤ maxTypeId)

theorem checkTypeFits_false (idx ec : Nat) : checkTypeFits idx ec = false ↔ 0 < ec ∧ maxTypeId < idx := by
  simp only [checkTypeFits, decide_eq_false_iff_not, not_or]; omega

-- RUST src/serializers/decoder/mod.rs `push_tensor` [PROVEN] Persist.decTn/decTns (decode a tensor, then check_type_fits on its index): decTns_rt, decTns_rt0, decTn_refuses
-- RUST src/serializers/decoder/mod.rs `decode_relation_matrices` [PROVEN] Persist.decTns (#4341: each tensor's relationship type id must be its position, then push_tensor): decTns_rt, decTns_rt0, decTn_refuses, decTn_refuses_out_of_order
/-- One iteration of `decode_relation_matrices` (#4341; the `RelationMatrices` arm):
`let id = read_unsigned()?; if id != tensors.len() { Err }; push_tensor(&mut tensors, Tensor::decode(r)?)?` —
`push_tensor` checks `check_type_fits(tensors.len(), tensor.edge_count())` before the push.
`i` is `tensors.len()`: the tensor's position, all tensors being written in the one
`RelationMatrices` payload `build_payloads` lists. -/
def decTn (D : Dec Tn) (ec : Tn → Nat) (i : Nat) : Dec Tn :=
  readU.bind fun j => if j = i then
    D.bind fun t => if checkTypeFits i (ec t) then Dec.pure t else Dec.fail
  else Dec.fail

def decTns (D : Dec Tn) (ec : Tn → Nat) : Nat → Nat → Dec (List Tn)
  | _, 0 => Dec.pure []
  | i, n + 1 => (decTn D ec i).bind fun t => (decTns D ec (i + 1) n).bind fun ts => Dec.pure (t :: ts)

theorem decTns_rt (C : Codec Tn) (ec : Tn → Nat) : ∀ (xs : List Tn) (k : Nat),
    k + xs.length ≤ 2 ^ 64 → (∀ i x, xs[i]? = some x → C.good x ∧ checkTypeFits (k + i) (ec x) = true) →
    RT (decTns C.dec ec k xs.length) (((List.range' k xs.length).zip xs).flatMap fun (i, x) => encU i ++ C.enc x) xs
  | [], _, _, _ => RT_pure []
  | x :: xs, k, hk, hg => by
    obtain ⟨hgx, hfx⟩ := hg 0 x rfl
    have h1 : RT (decTn C.dec ec k) (encU k ++ (C.enc x ++ [])) x := by
      have hfx' : checkTypeFits k (ec x) = true := by simpa using hfx
      have hin : RT ((fun j => if j = k then
          C.dec.bind fun t => if checkTypeFits k (ec t) then Dec.pure t else Dec.fail
          else Dec.fail) k) (C.enc x ++ []) x := by
        simp only [ite_true]
        exact RT_bind (C.rt x hgx) (f := fun t => if checkTypeFits k (ec t) then Dec.pure t else Dec.fail)
          (by simp only [hfx', ite_true]; exact RT_pure x)
      exact RT_bind (readU_rt k (by simp at hk; omega)) hin
    have h2 := decTns_rt C ec xs (k + 1) (by simp at hk; omega)
      (fun i y hy => by have := hg (i + 1) y (by simpa using hy); rwa [Nat.add_assoc, Nat.add_comm 1 i])
    have := RT_bind h1 (f := fun t => (decTns C.dec ec (k + 1) xs.length).bind fun ts => Dec.pure (t :: ts))
      (RT_bind h2 (f := fun ts => Dec.pure (x :: ts)) (RT_pure _))
    simpa [decTns, List.range'_succ, List.append_assoc] using this

/-- **The relation tensors of a graph whose every edge-holding type fits read back**: the
`RelationMatrices` payload decodes to the tensors (`decIdx_rt` plus the check). -/
theorem decTns_rt0 (C : Codec Tn) (ec : Tn → Nat) (xs : List Tn) (hn : xs.length < 2 ^ 64)
    (hg : ∀ x ∈ xs, C.good x) (hf : ∀ i x, xs[i]? = some x → checkTypeFits i (ec x) = true) :
    RT (decTns C.dec ec 0 xs.length) (encIdx C.enc xs) xs := by
  have := decTns_rt C ec xs 0 (by omega)
    (fun i x hx => ⟨hg x (List.mem_of_getElem? hx), by simpa using hf i x hx⟩)
  simpa [encIdx, List.range_eq_range'] using this

/-- **#3967: a snapshot type with edges past the limit is refused, not restored**: when the
`RelationMatrices` payload reaches a tensor at position `k > MAX_TYPE_ID` that holds edges,
the load fails with an error right there (before any later payload or `Graph::restore`). -/
theorem decTn_refuses (C : Codec Tn) (ec : Tn → Nat) (k j : Nat) (hj : j < 2 ^ 64) (t : Tn) (ht : C.good t)
    (he : 0 < ec t) (hk : maxTypeId < k) (r : Stream) :
    decTn C.dec ec k (encU j ++ C.enc t ++ r) = .err := by
  have hf : checkTypeFits k (ec t) = false := (checkTypeFits_false _ _).2 ⟨he, hk⟩
  by_cases hjk : j = k
  · subst hjk
    simp only [decTn, Dec.bind, List.append_assoc, (readU_rt j hj).1, (C.rt t ht).1, hf, ite_true]
    rfl
  · simp only [decTn, Dec.bind, List.append_assoc, (readU_rt j hj).1, hjk, ite_false]
    rfl

/-- **#4341**: a tensor whose relationship type id is not its position is refused before it is
read. -/
theorem decTn_refuses_out_of_order (D : Dec Tn) (ec : Tn → Nat) (k j : Nat) (hj : j < 2 ^ 64)
    (hjk : j ≠ k) (r : Stream) : decTn D ec k (encU j ++ r) = .err := by
  simp only [decTn, Dec.bind, (readU_rt j hj).1, hjk, ite_false]
  rfl

/-! ## The graph -/

/-- `Header` (serializers/mod.rs). -/
structure Hdr (Nm : Type) where
  name : Nm
  nodeCount : Nat
  edgeCount : Nat
  delNodeCount : Nat
  delEdgeCount : Nat
  labelCount : Nat
  relCount : Nat
  multiEdge : List Bool
  keyCount : Nat

/-- `Schema` (serializers/mod.rs). -/
structure Sch (Nm Ix Cn : Type) where
  attrs : List Nm
  labels : List Nm
  types : List Nm
  indexes : List Ix
  constraints : List Cn

/-- The sub-codecs: header and schema (proved in `redis_layer`), GraphBLAS matrices and
tensors (trusted), and `VersionedMatrix::new(0, 0)`. -/
structure Codecs (M Tn Nm Ix Cn : Type) where
  H : Codec (Hdr Nm)
  S : Codec (Sch Nm Ix Cn)
  Mx : Codec M
  Tx : Codec Tn
  /-- `Tensor::edge_count` (#3967's `push_tensor` reads it). -/
  ec : Tn → Nat
  m0 : M

/-- What a `Graph` contributes to its payload. -/
structure G (M Tn Nm Ix Cn : Type) where
  name : Nm
  nodeCount : Nat
  edgeCount : Nat
  delNodes : List Nat
  delEdges : List Nat
  nodes : Store
  edges : Store
  labelMats : List M
  tensors : List Tn
  adj : M
  lbls : M
  multiEdge : List Bool
  sch : Sch Nm Ix Cn


variable {M Tn Nm Ix Cn : Type}

/-- The ids `encode_with_range` walks: `0..=max_id` (`max_id = count + |deleted| - 1`,
`Graph::max_node_id`, graph.rs; the loop is `encode_with_range`, attribute_store.rs), skipping deleted ones. -/
def live (n : Nat) (del : List Nat) : List Nat := (List.range (n + del.length)).filter fun i => decide (i ∉ del)

/-- `Header::from_graph(graph, graph_name, key_count)` (serializers/mod.rs). -/
def hdrOf (g : G M Tn Nm Ix Cn) (name : Nm) (k : Nat) : Hdr Nm :=
  ⟨name, g.nodeCount, g.edgeCount, g.delNodes.length, g.delEdges.length, g.labelMats.length,
   g.tensors.length, g.multiEdge, k⟩

-- RUST src/serializers/encoder/mod.rs `rdb_save_graph` [PROVEN] Persist.buildPayloads + encodeGraph (key_count 1): load_encode; byte layer redis_layer rdb_roundtrip
-- RUST src/serializers/encoder/mod.rs `build_payloads` [PROVEN] Persist.buildPayloads: load_encode, fold_build, buildPayloads_bounds
/-- `build_payloads` (encoder/mod.rs). -/
def buildPayloads (g : G M Tn Nm Ix Cn) : List Entry :=
  (if g.nodeCount > 0 then [⟨.nodes, g.nodeCount, 0⟩] else []) ++
  (if g.delNodes.length > 0 then [⟨.delNodes, g.delNodes.length, 0⟩] else []) ++
  (if g.edgeCount > 0 then [⟨.edges, g.edgeCount, 0⟩] else []) ++
  (if g.delEdges.length > 0 then [⟨.delEdges, g.delEdges.length, 0⟩] else []) ++
  (if g.labelMats.length > 0 then [⟨.labelsM, g.labelMats.length, 0⟩] else []) ++
  (if g.tensors.length > 0 then [⟨.relM, g.tensors.length, 0⟩] else []) ++
  [⟨.adj, 1, 0⟩, ⟨.lblsM, 1, 0⟩]

/-- `AttributeStore::encode_with_range` over `live`: skip `offset` live ids, then write
until `count` are written (one is written before the `>= count` test, so `count = 0`
still writes one — never reached: every payload entry has `count > 0`). -/
def encRange (S : Store) (ids : List Nat) (count off : Nat) : Stream :=
  ((ids.drop off).take (max count 1)).flatMap (encEnt S)

/-- `Graph::encode_payload` (graph.rs). -/
def encPayload (C : Codecs M Tn Nm Ix Cn) (g : G M Tn Nm Ix Cn) (e : Entry) : Stream :=
  match e.st with
  | .nodes => encRange g.nodes (live g.nodeCount g.delNodes) e.count e.offset
  | .delNodes => encRoar g.delNodes e.count e.offset
  | .edges => encRange g.edges (live g.edgeCount g.delEdges) e.count e.offset
  | .delEdges => encRoar g.delEdges e.count e.offset
  | .labelsM => encU g.labelMats.length ++ encIdx C.Mx.enc g.labelMats
  | .relM => encIdx C.Tx.enc g.tensors
  | .adj => C.Mx.enc g.adj
  | .lblsM => C.Mx.enc g.lbls
  | _ => []

-- RUST src/serializers/encoder/mod.rs `rdb_save_graph_key` [PROVEN] Persist.encodeGraph: load_encode, key_rt (any key_count); byte layer redis_layer rdb_roundtrip
-- RUST src/serializers/encoder/mod.rs `pipe_save_graph` [PROVEN] Persist.encodeGraph (name = graph.name): load_encode; byte layer redis_layer pipe_roundtrip
-- RUST src/serializers/encoder/mod.rs `vec_save_graph` [PROVEN] Persist.encodeGraph: load_encode, truncated_payload_eof; byte layer redis_layer vec_roundtrip
-- RUST src/serializers/encoder/mod.rs `encode_graph` [PROVEN] Persist.encodeGraph/encDir/encPayload: load_encode, key_rt, decDir_rt, payload_rt, entry_rt
/-- `encode_graph` (encoder/mod.rs). -/
def encodeGraph (C : Codecs M Tn Nm Ix Cn) (g : G M Tn Nm Ix Cn) (name : Nm) (ps : List Entry) (k : Nat) :
    Stream :=
  C.H.enc (hdrOf g name k) ++ C.S.enc g.sch ++ encDir ps ++ ps.flatMap (encPayload C g)

/-! ## Decoding -/

/-- What one payload yields. -/
inductive PR (M Tn : Type) where
  | nodes (es : List (Nat × List (Option Nat × Val)))
  | delN (l : List Nat)
  | edges (es : List (Nat × List (Option Nat × Val)))
  | delE (l : List Nat)
  | lm (ms : List M)
  | rt (ts : List Tn)
  | adj (m : M)
  | lbls (m : M)
  | skip

-- RUST src/serializers/decoder/mod.rs `decode_payloads_into_pending` [PROVEN] Persist.decPayload/applyPR into PG: fold_char, multi_acc, entry_rt; #3967 RelationMatrices tensors pass push_tensor (Persist.decTns; WF.tfit): decTns_rt0, decTn_refuses; #3643 label_matrix_count/tensor_count hold the section counts to the header (refuse only payloads that disagree with their own header; encoder output passes, not modelled) ; #4341 label/relation matrices decoded by decode_label_matrices/decode_relation_matrices (an id other than its position refused): decIdx_rt, decIdx_refuses_out_of_order, decTns_rt, decTn_refuses_out_of_order
/-- The payload `match` of `rdb_load_graph` (:193-228), `decode_payloads_into_pending`
(:266-305) and `load_graph_from_reader` (:473-508) — the three are the same arms. -/
def decPayload (C : Codecs M Tn Nm Ix Cn) (relCount : Nat) : St × Nat → Dec (PR M Tn)
  | (.nodes, c) => (rep decEnt c).bind fun es => Dec.pure (.nodes es)
  | (.delNodes, c) => (decRoar c).bind fun l => Dec.pure (.delN l)
  | (.edges, c) => (rep decEnt c).bind fun es => Dec.pure (.edges es)
  | (.delEdges, c) => (decRoar c).bind fun l => Dec.pure (.delE l)
  | (.labelsM, _) => readU.bind fun n => (decIdx C.Mx.dec n).bind fun ms => Dec.pure (.lm ms)
  | (.relM, _) => (decTns C.Tx.dec C.ec 0 relCount).bind fun ts => Dec.pure (.rt ts)
  | (.adj, _) => C.Mx.dec.bind fun m => Dec.pure (.adj m)
  | (.lblsM, _) => C.Mx.dec.bind fun m => Dec.pure (.lbls m)
  | _ => Dec.pure .skip

/-- Read one payload per directory entry, in order. -/
def seqD {E β : Type} (f : E → Dec β) : List E → Dec (List β)
  | [] => Dec.pure []
  | e :: es => (f e).bind fun b => (seqD f es).bind fun bs => Dec.pure (b :: bs)

theorem RT_seq {E β : Type} (f : E → Dec β) (enc : E → Stream) (val : E → β) :
    ∀ es : List E, (∀ e ∈ es, RT (f e) (enc e) (val e)) → RT (seqD f es) (es.flatMap enc) (es.map val)
  | [], _ => RT_pure []
  | e :: es, h => by
    have h1 := h e (by simp)
    have h2 := RT_seq f enc val es (fun x hx => h x (by simp [hx]))
    have := RT_bind h1 (f := fun b => (seqD f es).bind fun bs => Dec.pure (b :: bs))
      (RT_bind h2 (f := fun bs => Dec.pure (val e :: bs)) (RT_pure _))
    simpa [seqD] using this

/-- The decoder's locals / the `PendingGraph` fields that feed `Graph::restore`. -/
structure Acc (M Tn : Type) where
  nodes : Store
  edges : Store
  delN : Nat → Bool
  delE : Nat → Bool
  lms : List M
  tns : List Tn
  adj : M
  lbls : M

def acc0 (C : Codecs M Tn Nm Ix Cn) : Acc M Tn :=
  ⟨fun _ => none, fun _ => none, fun _ => false, fun _ => false, [], [], C.m0, C.m0⟩

/-- `RoaringTreemap::insert` of each id. -/
def insAll (s : Nat → Bool) (l : List Nat) : Nat → Bool := l.foldl (fun s i => fun j => s j || j == i) s

/-- Fold one payload into the locals. `limit` is `attrs_name.len()`. -/
def applyPR (limit : Nat) (a : Acc M Tn) : PR M Tn → Acc M Tn
  | .nodes es => { a with nodes := es.foldl (applyEnt limit) a.nodes }
  | .delN l => { a with delN := insAll a.delN l }
  | .edges es => { a with edges := es.foldl (applyEnt limit) a.edges }
  | .delE l => { a with delE := insAll a.delE l }
  | .lm ms => { a with lms := a.lms ++ ms }
  | .rt ts => { a with tns := a.tns ++ ts }
  | .adj m => { a with adj := m }
  | .lbls m => { a with lbls := m }
  | .skip => a

/-- The arguments of `Graph::restore` (+ the indexes and constraints applied after it). -/
structure Restore (M Tn Nm Ix Cn : Type) where
  name : Nm
  nodeCount : Nat
  edgeCount : Nat
  acc : Acc M Tn
  labels : List Nm
  types : List Nm
  attrs : List Nm
  indexes : List Ix
  constraints : List Cn

/-- `load_graph_from_reader` (decoder/mod.rs), behind `pipe_load_graph` (:406)
and `vec_load_graph` (:421). `attrs_name.len()` is the schema's attribute count (the
names are distinct; `AttrNameMap` is an index set). -/
def finish (C : Codecs M Tn Nm Ix Cn) (dest : Nm) (nc ec : Nat) (s : Sch Nm Ix Cn) (prs : List (PR M Tn)) :
    Restore M Tn Nm Ix Cn :=
  ⟨dest, nc, ec, prs.foldl (applyPR s.attrs.length) (acc0 C), s.labels, s.types, s.attrs, s.indexes,
    s.constraints⟩

/-- After the directory: one payload per entry, then `Graph::restore`. -/
def kDir (C : Codecs M Tn Nm Ix Cn) (rc : Nat) (dest : Nm) (nc ec : Nat) (s : Sch Nm Ix Cn)
    (dir : List (St × Nat)) : Dec (Restore M Tn Nm Ix Cn) :=
  (seqD (decPayload C rc) dir).bind fun prs => Dec.pure (finish C dest nc ec s prs)

def kSch (C : Codecs M Tn Nm Ix Cn) (rc : Nat) (dest : Nm) (nc ec : Nat) (s : Sch Nm Ix Cn) :
    Dec (Restore M Tn Nm Ix Cn) :=
  decDir.bind (kDir C rc dest nc ec s)

/-- `if hdr.key_count != 1 { return Err(..) }` (:438). -/
def kHdr (C : Codecs M Tn Nm Ix Cn) (dest : Nm) (h : Hdr Nm) : Dec (Restore M Tn Nm Ix Cn) :=
  if h.keyCount ≠ 1 then Dec.fail else C.S.dec.bind (kSch C h.relCount dest h.nodeCount h.edgeCount)

-- RUST src/serializers/decoder/mod.rs `pipe_load_graph` [PROVEN] Persist.loadFromReader (PipeReader): load_encode; byte layer redis_layer pipe_roundtrip
-- RUST src/serializers/decoder/mod.rs `vec_load_graph` [PROVEN] Persist.loadFromReader (from_slice): load_encode, truncated_payload_eof, empty_payload_eof (#2537 fixed by #3643: a cut payload is an Err: redis_layer from_slice_past_end_err); #4120 is_tagged_restore_payload picks from_slice for every payload a Rust master writes (redis_layer Stream.isTagged_vecWrite), else StreamReader for C's untagged layout (Stream.stream_roundtrip, stream_cut_vecWrite_err)
-- RUST src/serializers/decoder/mod.rs `load_graph_from_reader` [PROVEN] Persist.loadFromReader/kHdr/kSch/kDir: load_encode, truncated_payload_eof, buildPayloads_accepted; #3967 RelationMatrices tensors pass push_tensor (Persist.decTns; WF.tfit): decTns_rt0, decTn_refuses; #3643 check_header (2^34 id cap): IdBound.loadFromReaderChecked: load_encode_checked (within the cap); COUNTEREXAMPLE load_encode_fails_past_id_bound ; #4341 label/relation matrices decoded by decode_label_matrices/decode_relation_matrices (an id other than its position refused): decIdx_rt, decIdx_refuses_out_of_order, decTns_rt, decTn_refuses_out_of_order
def loadFromReader (C : Codecs M Tn Nm Ix Cn) (dest : Nm) : Dec (Restore M Tn Nm Ix Cn) :=
  C.H.dec.bind (kHdr C dest)

/-- What a well-formed graph restores to. -/
def restoreOf (g : G M Tn Nm Ix Cn) (dest : Nm) : Restore M Tn Nm Ix Cn :=
  ⟨dest, g.nodeCount, g.edgeCount,
   ⟨g.nodes, g.edges, fun j => decide (j ∈ g.delNodes), fun j => decide (j ∈ g.delEdges),
    g.labelMats, g.tensors, g.adj, g.lbls⟩,
   g.sch.labels, g.sch.types, g.sch.attrs, g.sch.indexes, g.sch.constraints⟩

/-- One entity kind's well-formedness: the id space is `[0, count + |deleted|)`, the
deleted ids are distinct and inside it, ids fit `u64`, and only live ids carry a span,
each a `GoodSpan`. -/
def KindWF (limit count : Nat) (del : List Nat) (S : Store) : Prop :=
  count + del.length < 2 ^ 64 ∧ del.Nodup ∧ (∀ d ∈ del, d < count + del.length) ∧
  ∀ i sp, S i = some sp → i ∈ live count del ∧ GoodSpan limit sp

structure WF (C : Codecs M Tn Nm Ix Cn) (g : G M Tn Nm Ix Cn) : Prop where
  hdr : C.H.good (hdrOf g g.name 1)
  sch : C.S.good g.sch
  lim : g.sch.attrs.length ≤ 65536
  nk : KindWF g.sch.attrs.length g.nodeCount g.delNodes g.nodes
  ek : KindWF g.sch.attrs.length g.edgeCount g.delEdges g.edges
  lm : g.labelMats.length < 2 ^ 64 ∧ ∀ m ∈ g.labelMats, C.Mx.good m
  tn : g.tensors.length < 2 ^ 64 ∧ ∀ t ∈ g.tensors, C.Tx.good t
  /-- #3967: every type that holds edges has an id the endpoint index's type column stores —
  true of any graph this code built (`relationship_type_slot` refuses the edge otherwise). -/
  tfit : ∀ i t, g.tensors[i]? = some t → checkTypeFits i (C.ec t) = true
  mx : C.Mx.good g.adj ∧ C.Mx.good g.lbls

end GraphPersist.Persist
