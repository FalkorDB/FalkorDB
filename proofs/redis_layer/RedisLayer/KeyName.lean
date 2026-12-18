import RedisLayer.GraphCore
/-!
# The key a write is replicated under, as bytes (#2653, fixed by #3424)

`GraphCore.cGraphKey` models the key a new graph is *stored* under as bytes. Since #3424 what
reaches replication and `WATCH` signalling (`commit_and_replicate`) is a `KeyName`
(`src/graph_registry.rs`): the key's exact bytes, with a lossy `text` kept for display only.
A create path builds it from `c_graph_key`'s bytes, an existing graph's from the command's key
bytes; both are the key the graph is stored at.
-/
namespace RedisLayer.KeyName
open RedisLayer.GraphCore

/-- `KeyName`: `text` (as UTF-8 bytes) and `binary`, the bytes when `text` is not exactly them. -/
structure KN where
  text : Bytes
  binary : Option Bytes

-- RUST src/graph_registry.rs `KeyName::new` [PROVEN] KeyName.knNew (from_utf8_lossy: Borrowed iff valid UTF-8, then text = the bytes; abstract `valid`/`lossy`): asBytes_new, replicated_key_is_stored
/-- `KeyName::new`: `Cow::Borrowed` (valid UTF-8, the text *is* the bytes) keeps no copy;
`Cow::Owned` (lossily decoded) keeps the bytes in `binary`. -/
def knNew (valid : Bytes → Bool) (lossy : Bytes → Bytes) (b : Bytes) : KN :=
  if valid b then ⟨b, none⟩ else ⟨lossy b, some b⟩

-- RUST src/graph_registry.rs `KeyName::as_bytes` [PROVEN] KeyName.asBytes (binary, else text): asBytes_new, replicated_key_is_stored
/-- `as_bytes`: `binary`, else `text`'s bytes. -/
def KN.asBytes (k : KN) : Bytes := k.binary.getD k.text

-- RUST src/graph_registry.rs `KeyName::text` [NOT COVERED] display-only lossy text (`from_utf8_lossy`), never compared, hashed nor used as a key
-- RUST src/graph_registry.rs `<KeyName as PartialEq>::eq` [PROVEN] KeyName.knEq (as_bytes equality; GraphCore.Ent.name compared by DecidableEq): knEq_new_iff
/-- `eq`: by the bytes. -/
def knEq (a b : KN) : Bool := a.asBytes == b.asBytes
-- RUST src/graph_registry.rs `<KeyName as Hash>::hash` [AXIOMATISED] hashes as_bytes, consistent with eq (std Hash contract for HashMap keys)
-- RUST src/graph_registry.rs `<KeyName as fmt::Display>::fmt` [NOT COVERED] display-only: writes the lossy text

/-- **A `KeyName` gives back exactly the bytes it was made from**, UTF-8 or not. -/
theorem asBytes_new (valid : Bytes → Bool) (lossy : Bytes → Bytes) (b : Bytes) :
    (knNew valid lossy b).asBytes = b := by
  unfold knNew; split <;> rfl

/-- Two keys are equal names iff their bytes are — a lossy collision (`\xff` vs `\xfe`, both
`U+FFFD`) is two keys. -/
theorem knEq_new_iff (valid : Bytes → Bool) (lossy : Bytes → Bytes) (a b : Bytes) :
    knEq (knNew valid lossy a) (knNew valid lossy b) = true ↔ a = b := by
  simp [knEq, asBytes_new]

/-- The key the graph lives at (`c_graph_key`, on create). -/
def storedKey (k : Bytes) : Bytes := cGraphKey k
/-- What `commit_and_replicate` replicates and signals for a create on key `k`:
`KeyName::new(c_graph_key bytes).as_bytes()`. -/
def rustReplicatedKey (valid : Bytes → Bool) (lossy : Bytes → Bytes) (k : Bytes) : Bytes :=
  (knNew valid lossy (cGraphKey k)).asBytes
def cReplicatedKey (k : Bytes) : Bytes := k

/-- **Replication names the key the graph lives at, byte for byte**: for every NUL-free
key, the key written to the replication stream / signalled to `WATCH` equals the key the
graph is stored under on the primary. -/
def ReplicatedKeyIsStored (repl : Bytes → Bytes) : Prop :=
  ∀ k : Bytes, 0 ∉ k → repl k = storedKey k

theorem c_ok : ReplicatedKeyIsStored cReplicatedKey := by
  intro k h; simp [cReplicatedKey, storedKey, cGraphKey, (upToNulB_split k).2 h]

/-- **#2653 fixed (#3424)**: whatever `from_utf8_lossy` does, the replicated key is the stored
one — for every key, NUL-free or not. -/
theorem replicated_key_is_stored (valid : Bytes → Bool) (lossy : Bytes → Bytes) :
    ReplicatedKeyIsStored (rustReplicatedKey valid lossy) ∧
    ∀ k, rustReplicatedKey valid lossy k = storedKey k := by
  refine ⟨fun k _ => ?_, fun k => ?_⟩ <;> simp [rustReplicatedKey, storedKey, asBytes_new]

/-- The live repro keys of #2653: `\xc3(bin` and `\xff\xfe`, now replicated as themselves. -/
def kBin : Bytes := [0xc3, 0x28, 0x62, 0x69, 0x6e]
def kFF : Bytes := [0xff, 0xfe]

theorem repro_keys_kept (valid : Bytes → Bool) (lossy : Bytes → Bytes) :
    rustReplicatedKey valid lossy kBin = kBin ∧ rustReplicatedKey valid lossy kFF = kFF :=
  ⟨(replicated_key_is_stored valid lossy).2 kBin, (replicated_key_is_stored valid lossy).2 kFF⟩

end RedisLayer.KeyName
