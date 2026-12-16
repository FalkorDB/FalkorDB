import FalkorIdSpace.Card
/-!
# The `IdSpace` state machine (`graph/src/graph/id_space.rs`, main @ e8f8a3017)

`IdSpace` *owns* the id space: `live` and `recycled`
are the entity count and the free set (`Graph` keeps neither), `entry_bound`
and `taken` are the open batch. A fifth field,
`released`, records what the open batch freed (outside the count equation;
cleared with `taken`).

A `RoaringTreemap` is an `IdSet` read over the universe `[0, N)` (`N = 2^64`
in the engine). Its operations are the pointwise Boolean ones; `len = cnt N`,
`min`/`max` are the first/last of the ascending listing `asc N`, `rank(b-1)` is
`cnt b` (members `≤ b-1`), `select(k)` is the k-th of `asc N`, and `iter()` is
`asc N`.

Mutators return the state *after* the call together with the result: the Rust
mutates `&mut self` and then runs `checked()`, so an `Inconsistent` refusal
leaves the mutated state behind (the caller discards the MVCC version). Every
other refusal returns before any mutation, and the model returns `sp` unchanged.
-/
namespace IdSpaceModel

variable (N : Nat)

/-- `u64::MAX`. -/
def umax : Nat := N - 1

def sMin (s : IdSet) : Option Nat := (asc N s).head?
def sMax (s : IdSet) : Option Nat := (asc N s).getLast?
def sLen (s : IdSet) : Nat := cnt N s
/-- `select(k)`: the k-th smallest member (0-based), `None` past the end. -/
def sSelect (s : IdSet) (k : Nat) : Option Nat := (asc N s)[k]?
def sDiff (a b : IdSet) : IdSet := fun i => a i && !b i
def sInter (a b : IdSet) : IdSet := fun i => a i && b i
def sUnion (a b : IdSet) : IdSet := fun i => a i || b i
/-- `insert(id)`. -/
def sIns (a : IdSet) (id : Nat) : IdSet := fun i => a i || decide (i = id)
/-- `RoaringTreemap::new()` / `clear()`. -/
def sEmpty : IdSet := fun _ => false
/-- `is_disjoint`. -/
def sDisjoint (a b : IdSet) : Bool := (asc N (sInter a b)).isEmpty
/-- `u64::checked_add`. -/
def checkedAdd (a b : Nat) : Option Nat := if a + b < N then some (a + b) else none

-- RUST graph/src/graph/id_space.rs `above` [PROVEN] above: above_spec, above_sFrom, select_above (len - rank(bound-1) = #members >= bound, incl. bound=0)
/-- `above` (`id_space.rs`): `ids.len() - (if bound == 0 {0} else {ids.rank(bound-1)})`. -/
def above (ids : IdSet) (bound : Nat) : Nat :=
  let below := if bound = 0 then 0 else cnt bound ids
  sLen N ids - below

-- RUST graph/src/graph/id_space.rs `reclaim_ids` [PROVEN] freeOf/reclaimIds (now with `quarantined`, #3164): freeOf_spec, reclaimIds_spec, reclaimed_free (pool - taken - issued - quarantined), reclaimed_sorted
/-- `reclaim_ids` (`id_space.rs`): `free = pool - taken - issued; free -= quarantined`;
`out.extend(free.iter().take(count))`; return the number appended. -/
def freeOf (pool taken issued quar : IdSet) : IdSet := sDiff (sDiff (sDiff pool taken) issued) quar

def reclaimIds (pool taken issued quar : IdSet) (count : Nat) (out : List Nat) : List Nat × Nat :=
  let out' := out ++ (asc N (freeOf pool taken issued quar)).take count
  (out', out'.length - out.length)

/-- `IdSpace { live, recycled, entry_bound, taken, released, quarantined }`. -/
structure IdSpace where
  live     : Nat
  recycled : IdSet
  eb       : Nat
  taken    : IdSet
  /-- `released`: every id the open batch freed. -/
  released : IdSet := fun _ => false
  /-- `quarantined`: every id earlier batches of this version freed
  or cancelled; `reserve` skips them until the version is dropped. -/
  quarantined : IdSet := fun _ => false

/-- `IdSpaceError`. There is no `Miscounted`; `Inconsistent` and
`AlreadyTaken` carry the id-space checks. -/
inductive IdSpaceError where
  | inconsistent (live recycled bound eb taken expected : Nat)
  | neverCreated (id : Nat)
  | hole (eb highest created : Nat)
  | alreadyRecycled (id : Nat)
  | alreadyLive (id eb : Nat)
  | alreadyTaken (id : Nat)
  | idOutOfRange (id : Nat)
deriving DecidableEq, Repr

-- RUST graph/src/graph/id_space.rs `<IdSpace as Default>::default` [PROVEN] IdSpace.new: new_spec, inv_new (Default = new)
-- RUST graph/src/graph/id_space.rs `IdSpace::new` [PROVEN] IdSpace.new: new_spec, inv_new, quarantined_new (quarantined empty)
/-- `IdSpace::new`, also `Default::default`. -/
def IdSpace.new : IdSpace := ⟨0, sEmpty, 0, sEmpty, sEmpty, sEmpty⟩

-- RUST graph/src/graph/id_space.rs `IdSpace::restored` [PROVEN] IdSpace.restored: restored_spec (unconditional: the fields it builds), quarantined_restored. inv_restored/lifecycle_fresh (Inv holds) need the RDB decoder's contract, free ids all < live + |free set|: undischarged for graph.rs:993 (graph_persist), stated as hypothesis hrec; the row's behaviour is the unconditional spec
/-- `IdSpace::restored`: `entry_bound = live + recycled.len()`. -/
def IdSpace.restored (live : Nat) (recycled : IdSet) : IdSpace :=
  ⟨live, recycled, live + sLen N recycled, sEmpty, sEmpty, sEmpty⟩

-- RUST graph/src/graph/id_space.rs `IdSpace::taken` [PROVEN] IdSpace.takenSet: takenSet_eq (the field), openBatch_clears, verify_ok_iff
/-- `taken` — a field read. -/
def IdSpace.takenSet (sp : IdSpace) : IdSet := sp.taken
-- RUST graph/src/graph/id_space.rs `IdSpace::released` [PROVEN] IdSpace.releasedSet: releasedSet_eq, released_new/restored/newVersion, openBatch_clears, release_records, create/cancel_keeps_released, Inv.relOk (#3022)
/-- `released` — a field read. -/
def IdSpace.releasedSet (sp : IdSpace) : IdSet := sp.released

-- RUST graph/src/graph/id_space.rs `IdSpace::recycled_count` [PROVEN] IdSpace.recycledCount (= sLen recycled): release_succeeds bound arithmetic
/-- `recycled_count`. -/
def IdSpace.recycledCount (sp : IdSpace) : Nat := sLen N sp.recycled
-- RUST graph/src/graph/id_space.rs `IdSpace::is_free` [PROVEN] IdSpace.isFree (= recycled id): cancel_succeeds (free iff below boundary)
/-- `is_free`. -/
def IdSpace.isFree (sp : IdSpace) (id : Nat) : Bool := sp.recycled id
-- RUST graph/src/graph/id_space.rs `IdSpace::bound` [PROVEN] IdSpace.bound: checked_ok_iff, release_succeeds (unchanged by release), roll_inv
/-- `bound`: `live + recycled.len()`. -/
def IdSpace.bound (sp : IdSpace) : Nat := sp.live + sLen N sp.recycled
-- RUST graph/src/graph/id_space.rs `IdSpace::max_id` [PROVEN] IdSpace.maxId: maxId_spec (bound - 1 cannot underflow when live != 0)
/-- `max_id`. -/
def IdSpace.maxId (sp : IdSpace) : Nat := if sp.live = 0 then 0 else sp.bound N - 1
-- RUST graph/src/graph/id_space.rs `IdSpace::new_version` [PROVEN] IdSpace.newVersion: newVersion_spec, openBatch_eq_rolled, roll_inv, released_newVersion (released not carried, #3022), quarantined_newVersion (fresh quarantine, #3164)
/-- `new_version`. -/
def IdSpace.newVersion (sp : IdSpace) : IdSpace := IdSpace.restored N sp.live sp.recycled

-- RUST graph/src/graph/id_space.rs `IdSpace::checked` [PROVEN] IdSpace.checked: checked_ok_iff (checked_add, expected == bound), Inv.checked
/-- `checked`. -/
def IdSpace.checked (sp : IdSpace) : Except IdSpaceError Unit :=
  let taken := above N sp.taken sp.eb
  let bound := sp.bound N
  match checkedAdd N sp.eb taken with
  | some expected =>
    if expected = bound then .ok ()
    else .error (.inconsistent sp.live (sLen N sp.recycled) bound sp.eb taken expected)
  | none => .error (.inconsistent sp.live (sLen N sp.recycled) bound sp.eb taken (umax N))

/-- What `open_batch` adds to `quarantined`: `released |= taken & recycled`
(a cancelled creation sits in `recycled` without being `released`), then `quarantined` becomes
`quarantined ∪ released` (the Rust `mem::swap` when `quarantined` is empty is the same union). -/
def IdSpace.rolledQuar (sp : IdSpace) : IdSet :=
  sUnion sp.quarantined (sUnion sp.released (sInter sp.taken sp.recycled))

-- RUST graph/src/graph/id_space.rs `IdSpace::open_batch` [PROVEN] IdSpace.openBatch (#3164, with rolledQuar): openBatch_spec, openBatch_ok, openBatch_eq_rolled, openBatch_quarantines (quarantined' = quarantined ∪ released ∪ (taken ∩ recycled)), openBatch_clears, roll_inv, roll_quarOk, rolled_not_reissued; post3641_not_reissued
/-- `open_batch`: `checked()?` then re-anchor, clear `taken` and
`released`, and move what the batch freed or cancelled into `quarantined`. -/
def IdSpace.openBatch (sp : IdSpace) : Except IdSpaceError IdSpace :=
  match sp.checked N with
  | .error e => .error e
  | .ok () => .ok { sp with eb := sp.bound N, taken := sEmpty, released := sEmpty,
                            quarantined := sp.rolledQuar }

-- RUST graph/src/graph/id_space.rs `IdSpace::end_quarantine` [PROVEN] IdSpace.endQuarantine: endQuarantine_spec (quarantined emptied, rest unchanged), quarOk_endQuarantine
/-- `end_quarantine`: forget what earlier batches freed. -/
def IdSpace.endQuarantine (sp : IdSpace) : IdSpace := { sp with quarantined := sEmpty }

-- RUST graph/src/graph/id_space.rs `IdSpace::reserve` [PROVEN] IdSpace.reserve (now skips `quarantined`, #3164): reserve_spec, reserve_not_quarantined (neither part is quarantined, given QuarOk) (exact and unconditional, total: reclaimed prefix ++ fresh run whose u64 end wraps in release), reserve_spec_nowrap, reserve_wraps/reserve_wraps_example (the overflow case: restored(u64::MAX) + 1 id gives none), reserve_length (when the run's end fits in a u64), reserve_alloc_fail (unconditional). Corollaries reserve_fresh/reserve_then_cancel/lifecycle_fresh (ids fresh, then cancellable) take caller-state hypotheses hdense (taken/issued ids at or above eb lie below start; maintained by the batch's own create/cancel) and id != u64::MAX; not needed for the spec
/-- `reserve`, release build. `allocOk` is whether `try_reserve_exact(count)`
succeeded (an allocator boundary). The run `start..start + (count - reclaimed)` is a `u64` range whose end
wraps at `2^64` (`N`): a wrapped end is at or below `start`, so the range is empty and fewer than `count` ids
come back (a debug build panics on the add instead). -/
def IdSpace.reserve (sp : IdSpace) (allocOk : Bool) (count : Nat) (issued : IdSet) :
    Except String (List Nat) :=
  if !allocOk then .error s!"failed to reserve {count} ids" else
  let (ids, reclaimed) := reclaimIds N sp.recycled sp.taken issued sp.quarantined count []
  let start := sp.eb + above N sp.taken sp.eb + above N issued sp.eb
  .ok (ids ++ List.range' start ((start + (count - reclaimed)) % N - start))

-- RUST graph/src/graph/id_space.rs `IdSpace::cancel` [PROVEN] IdSpace.cancel: cancel_taken, cancel_fresh (unconditional, total). Corollary cancel_succeeds (Ok + Inv kept) takes caller hypotheses id != u64::MAX (cancel does not check it) and id fresh below eb iff recycled; reserve_then_cancel discharges the latter for ids from reserve
/-- `cancel`: `if !taken.insert(id) {AlreadyTaken}; recycled.insert(id); checked()`. -/
def IdSpace.cancel (sp : IdSpace) (id : Nat) : IdSpace × Except IdSpaceError Unit :=
  if sp.taken id then (sp, .error (.alreadyTaken id)) else
  let sp' := { sp with taken := sIns sp.taken id, recycled := sIns sp.recycled id }
  (sp', sp'.checked N)

/-- `refuse_recycled`. -/
def IdSpace.refuseRecycled (sp : IdSpace) (nodes : IdSet) : Except IdSpaceError Unit :=
  match sMin N (sInter nodes sp.recycled) with
  | some id => .error (.alreadyRecycled id)
  | none    => .ok ()

/-- `ID_LIMIT` (`id_space.rs`) = `GrB_INDEX_MAX` = `2^60 - 1` (`tensor.rs`): one past
the highest id a batch may create. The model takes it as a parameter `L`; the
theorems need only `L < N` (it is below `u64::MAX`). -/
def idLimit : Nat := 2 ^ 60 - 1

/-- `create`. The first refusal is
`nodes.max().filter(|&id| id >= ID_LIMIT)` → `IdOutOfRange(id)`. -/
def IdSpace.create (L : Nat) (sp : IdSpace) (nodes : IdSet) : IdSpace × Except IdSpaceError Unit :=
  match (sMax N nodes).filter (· ≥ L) with
  | some id => (sp, .error (.idOutOfRange id))
  | none =>
    let claimed := sDiff nodes sp.recycled
    match (sMin N claimed).filter (· < sp.eb) with
    | some id => (sp, .error (.alreadyLive id sp.eb))
    | none =>
      if !sDisjoint N sp.taken claimed then
        match sMin N (sInter claimed sp.taken) with
        | some id => (sp, .error (.alreadyLive id sp.eb))
        | none => (sp, .error (.alreadyLive 0 sp.eb))   -- `.expect` panic: unreachable (create_expect_unreachable)
      else
        let sp' := { sp with recycled := sDiff sp.recycled nodes,
                             live := sp.live + sLen N nodes,
                             taken := sUnion sp.taken nodes }
        (sp', sp'.checked N)

/-- `refuse_undeletable`. -/
def IdSpace.refuseUndeletable (sp : IdSpace) (nodes : IdSet) : Except IdSpaceError Unit :=
  if (sMax N nodes).all (· < sp.eb) then .ok () else
  match (sMax N (sDiff nodes sp.taken)).filter (· ≥ sp.eb) with
  | some id => .error (.neverCreated id)
  | none    => .ok ()

-- RUST graph/src/graph/id_space.rs `IdSpace::refuse_not_live` [PROVEN] IdSpace.refuseNotLive: refuseNotLive_ok, refuseNotLive_err, refuseNotLive_live (accepts exactly live ids), refuseNotLive_minus_released, freed_earlier_refused (#3022)
/-- `refuse_not_live`: `refuse_recycled(ids)?;
refuse_undeletable(ids)`. Changes nothing. -/
def IdSpace.refuseNotLive (sp : IdSpace) (ids : IdSet) : Except IdSpaceError Unit :=
  match sp.refuseRecycled N ids with
  | .error e => .error e
  | .ok () => sp.refuseUndeletable N ids

/-- `release`: the two refusals are `refuse_not_live`, and
the freed ids are also added to `released`. The `debug_assert!(freed ⊆ requested)` is a hypothesis
of the theorems, not a branch (it is compiled out of release builds). `live -=
freed.len()` is `u64`; `release_no_underflow` proves it never wraps in a
reachable state, so `Nat` subtraction is faithful there. -/
def IdSpace.release (sp : IdSpace) (requested freed : IdSet) : IdSpace × Except IdSpaceError Unit :=
  match sp.refuseNotLive N requested with
  | .error e => (sp, .error e)
  | .ok () =>
    let sp' := { sp with recycled := sUnion sp.recycled freed, live := sp.live - sLen N freed,
                         released := sUnion sp.released freed }
    (sp', sp'.checked N)

-- RUST graph/src/graph/id_space.rs `IdSpace::verify` [PROVEN] IdSpace.holeCheck/verify: holeCheck_eq, noHole_iff, verify_ok_iff (checked + taken>=eb = [eb, eb+created)), verify_hole, verify_no_underflow
/-- `verify`'s hole test over the part of `taken` at or above the
boundary: `lowest_above = taken.select(taken.len() - created)`,
`.zip(taken.max()).filter(lowest != entry || created - 1 != highest - entry)`. -/
def IdSpace.holeCheck (sp : IdSpace) : Option Nat :=
  let created := above N sp.taken sp.eb
  match sSelect N sp.taken (sLen N sp.taken - created), sMax N sp.taken with
  | some lo, some hi =>
    if lo != sp.eb || created - 1 != hi - sp.eb then some hi else none
  | _, _ => none

/-- `verify`: `checked()?`, then the hole test. -/
def IdSpace.verify (sp : IdSpace) : Except IdSpaceError Unit :=
  match sp.checked N with
  | .error e => .error e
  | .ok () =>
    match sp.holeCheck N with
    | some hi => .error (.hole sp.eb hi (above N sp.taken sp.eb))
    | none => .ok ()

end IdSpaceModel
