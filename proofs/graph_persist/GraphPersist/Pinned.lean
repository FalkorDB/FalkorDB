import GraphPersist.Codec
import GraphPersist.Mvcc
import GraphPersist.Persist
import GraphPersist.RedisType
/-!
# What mutation testing found unpinned

The bytes an RDB holds, what a failed or unfinished aux load reports, and the shape of a UUID.
-/
namespace GraphPersist.Pinned
open GraphPersist

/-! ### The value codec -/

/-- The RDB type tags are the `SIType` bits of `serialization.rs`. -/
theorem value_tags :
    [siType.T_ARRAY, siType.T_DATETIME, siType.T_DATE, siType.T_TIME, siType.T_DURATION,
      siType.T_STRING, siType.T_BOOL, siType.T_INT64, siType.T_DOUBLE, siType.T_NULL,
      siType.T_POINT, siType.T_VECTOR_F32, siType.T_INTERN] =
    [8, 32, 128, 256, 1024, 2048, 4096, 8192, 16384, 32768, 131072, 262144, 524288] := by decide

/-- A boolean is written as `1` or `0`. -/
theorem encode_bool :
    (Val.vbool true).encode = [.u 4096, .s 1] ∧ (Val.vbool false).encode = [.u 4096, .s 0] := by
  have h : siType.T_BOOL = 4096 := by decide
  simp [Val.encode, h]

/-- Vector components and dimension are little-endian. -/
theorem le32_little_endian : le32 0x0A0B0C0D = [0x0D, 0x0C, 0x0B, 0x0A] := by decide

/-! ### `publish` -/

open Mvcc in
/-- `publish` swaps the new version in only if the published one is still current; otherwise
the commit is refused as stale and nothing changes. -/
theorem publish_iff {D : Type} (m : M D) (published version : Gv D) :
    (m.cur.id = published.id → m.publish published version = (⟨version⟩, .ok version)) ∧
    (m.cur.id ≠ published.id → m.publish published version = (m, .error .stale)) := by
  constructor <;> intro h <;> simp [M.publish, h]

/-! ### Attribute spans and header limits -/

/-- A NULL value read from the file is dropped, and a real one with a usable id is kept. -/
theorem keep_null (limit k : Nat) (h : k < limit) :
    Persist.keep limit (some k, .vnull) = none ∧
    Persist.keep limit (some k, .vint 1) = some (k, .vint 1) := by
  simp [Persist.keep, Val.isNull, h]

open Persist in
/-- A header is accepted exactly when live plus deleted ids stay within `2^34`, for nodes and
for edges. -/
theorem checkHeader_iff {Nm : Type} (h : Hdr Nm) :
    checkHeader h = true ↔
      h.nodeCount + h.delNodeCount ≤ 17179869184 ∧ h.edgeCount + h.delEdgeCount ≤ 17179869184 := by
  have : MAX_ID_BOUND = 17179869184 := rfl
  simp [checkHeader, this]

/-- Type id 65534 is the last one that may hold edges; 65535 may not. -/
theorem type_limit (ec : Nat) (h : 0 < ec) :
    Persist.checkTypeFits 65534 ec = true ∧ Persist.checkTypeFits 65535 ec = false := by
  have : Persist.maxTypeId = 65534 := rfl
  simp [Persist.checkTypeFits, this]
  omega

/-! ### `rebuild_indexes` -/

open Persist.Indexes in
/-- A saved language alone, or saved stopwords alone, are still given to the first full-text
field. -/
theorem rebuild_meta_either {A L S X V : Type} [Inhabited X] (info : Info A L S X V)
    (h : info.language ≠ none ∨ info.stopwords ≠ none)
    (pre : List (A × Persist.Indexes.Field L S X V)) (a : A) (f : Persist.Indexes.Field L S X V)
    (post : List (A × Persist.Indexes.Field L S X V)) (hf : flat info = pre ++ (a, f) :: post)
    (hpre : ∀ af ∈ pre, ¬ Takes af.2) (ht : Takes f) :
    (rebuild info).map (·.opts) =
      pre.map (fun af => own af.2) ++
        some (.text (withMeta info (f.opts.getD ⟨none, none, default⟩))) ::
          post.map fun af => own af.2 := by
  have hp : (info.language.isSome || info.stopwords.isSome) = true := by
    rcases h with h | h <;> simp [Option.isSome_iff_ne_none.mpr h]
  rw [rebuild, hp, hf]
  exact rebuild_meta_first info _ pre a f post hpre ht

/-! ### Aux fields -/

open RedisType

/-- After the keys the save writes one `0`. -/
theorem auxSave_after (libs : List (List UInt8 × List UInt8)) : auxSave .after libs = [.u 0] := rfl

/-- The load before the keys never finalizes graphs, whatever the stream holds, and it reports
success exactly when it registered the libraries. -/
theorem auxLoad_before {Lib : Type}
    (deser : List (List UInt8 × List UInt8) → Option (List Lib)) (s : List It) :
    (auxLoad deser .before s).finalized = false ∧
    ((auxLoad deser .before s).ret = 0 ↔ (auxLoad deser .before s).registered.isSome = true) ∧
    ((auxLoad deser .before s).ret = 0 ∨ (auxLoad deser .before s).ret = 1) := by
  simp only [auxLoad]
  split
  · simp
  split
  · simp
  split <;> simp

/-! ### `uuid_v4` -/

/-- The fourth group starts with the RFC 4122 variant bits `10` and carries the low 14 bits of
the counter field. -/
theorem uuid_variant (t s : Nat) :
    (RedisType.uuidFields t s).2.2.2.1 = 0x8000 + (RedisType.uuidFields t s).2.2.2.2 % 0x4000 ∧
    0x8000 ≤ (RedisType.uuidFields t s).2.2.2.1 ∧ (RedisType.uuidFields t s).2.2.2.1 < 0xC000 := by
  simp only [RedisType.uuidFields]
  omega

/-! ### Multi-key loading and the id cap -/

open Persist in
/-- A key is reported virtual exactly when its name is not the graph's name. -/
theorem stepKey_virtual_iff {M Tn Nm Ix Cn : Type} [DecidableEq Nm] (C : Codecs M Tn Nm Ix Cn)
    (ds : DS M Tn Nm Ix Cn) (kn : Nm) (h : Hdr Nm) (s : Sch Nm Ix Cn) (prs : List (PR M Tn)) :
    (stepKey C ds kn h s prs).2 = true ↔ kn ≠ h.name := by
  unfold stepKey
  dsimp only
  split <;> split <;> simp

/-- The id space a header may claim is capped at 2^34. -/
theorem id_cap : Persist.MAX_ID_BOUND = 17179869184 := by decide

end GraphPersist.Pinned
