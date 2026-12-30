import PendingCommit.AttrAlloc
import FalkorOpsApply.SetRemove
/-!
# SET/REMOVE only stage attributes on a live entity (the premise of `AttrAlloc.exLive_stageEx`)

`AttrAlloc.exLive_stageEx` keeps `ExLive` (every staged existing-attribute id is live or freed by this
segment) provided the staged id is live. Here that premise is discharged from ops_apply's model of the
real `set.rs` / `remove.rs` (`SetRemove.setAttrItem`, `removeItem`), whose deleted-entity guard
(`gone`) skips a deleted target.

* `goneRS rs` instantiates the guard on the segment model: an entity is gone iff its id is not live
  (committed-deleted and not re-created, or deleted by this query: `del` moves it from `live` to `freed`).
* `setStageJS` / `removeStageJS` are the staged-attribute step of one SET / REMOVE item: skipped when the
  guard says gone, else `stageEx`. `set_guard_skips` / `removeItem_gone_noop` tie the skip to the ops_apply
  models (the stores are returned untouched).
* **`exLive_setStage`**, **`exLive_removeStage`**: `ExLive` is preserved. The guard supplies "live" when it
  runs; where it does not run (set.rs `skip_delete_checks`: nothing was deleted in this query; remove.rs
  relationship arm, which has no guard) the target must be `LiveOrFreed`, which holds for every id a row
  binds (`liveOrFreed_del`, `liveOrFreed_create`: `del` and `create` keep it).
* `exLive_stageEx_freed`: staging on an id this segment already freed also keeps `ExLive`, so the
  W2-pending-3 behaviour (SET/REMOVE applied to a deleted relationship: `DELETE r REMOVE r.v`; a DETACH
  cascade, which only deletes the relationship at commit, so it is still live while the write is staged)
  does not break the premise: that bug is a wrong result/counter, not an id-space violation.
-/
namespace PendingCommit.Snapshot
open PendingCommit.PA

/-- A target id is live or freed by this segment. -/
def LiveOrFreed (rs : RS) (e : Nat) : Prop := e ∈ keys rs.live ∨ e ∈ rs.freed

/-- The ops_apply guard `gone` instantiated on the segment model (set.rs / remove.rs: committed-deleted
and not pending-created, or pending-deleted; both are "not live" here). -/
def goneRS (rs : RS) : SetRemove.Ent Nat → Bool
  | .node e => !decide (e ∈ keys rs.live)
  | .rel e => !decide (e ∈ keys rs.live)
  | .other => false

def idOf : SetRemove.Ent Nat → Option Nat
  | .node e => some e
  | .rel e => some e
  | .other => none

theorem live_of_not_gone_node (rs : RS) (e : Nat) (h : ¬ goneRS rs (.node e) = true) : e ∈ keys rs.live := by
  exact Classical.byContradiction fun hn => h (by simp [goneRS, hn])

theorem live_of_not_gone_rel (rs : RS) (e : Nat) (h : ¬ goneRS rs (.rel e) = true) : e ∈ keys rs.live := by
  exact Classical.byContradiction fun hn => h (by simp [goneRS, hn])

/-- Staging on an id this segment freed, or a live one, keeps `ExLive`. -/
theorem exLive_stageEx_lf (js : JS) (h : ExLive js) (id : Nat) (l : List Entry)
    (hl : LiveOrFreed js.rs id) : ExLive (stageEx js id l) := by
  intro j hj
  simp only [stageEx, fget_fset] at hj ⊢
  by_cases hji : j = id
  · subst hji; exact hl
  · simp only [hji, ite_false] at hj; exact h j hj

theorem exLive_stageEx_freed (js : JS) (h : ExLive js) (id : Nat) (l : List Entry)
    (hf : id ∈ js.rs.freed) : ExLive (stageEx js id l) :=
  exLive_stageEx_lf js h id l (Or.inr hf)

/-- One SET attribute item's staging step (set.rs `set_inner`). -/
def setStageJS (js : JS) (skipDel : Bool) (t : SetRemove.Ent Nat) (l : List Entry) : JS :=
  match idOf t with
  | none => js
  | some e => if !skipDel && goneRS js.rs t then js else stageEx js e l

/-- One REMOVE property item's staging step (remove.rs: node arm guarded, relationship arm not). -/
def removeStageJS (js : JS) (t : SetRemove.Ent Nat) (l : List Entry) : JS :=
  match t with
  | .node e => if goneRS js.rs t then js else stageEx js e l
  | .rel e => stageEx js e l
  | .other => js

/-- The guard really skips in the ops_apply SET model: a gone target leaves both stores untouched. -/
theorem set_guard_skips {K V : Type} [DecidableEq K] [DecidableEq V] (rs : RS)
    (ckeys : Nat → List K) (aN aR : Nat → List (K × Option V))
    (sN sR : SetRemove.Store Nat K V) (t : SetRemove.Ent Nat) (prop : Option K)
    (val : SetRemove.Src Nat K V) (rep : Bool) (sc : Option V) (hg : goneRS rs t = true)
    (hp : ∀ e, t = .node e ∨ t = .rel e) :
    SetRemove.setAttrItem ckeys (goneRS rs) false aN aR sN sR t prop val rep sc = .ok (sN, sR) := by
  rcases hp (match t with | .node e => e | .rel e => e | .other => 0) with h | h <;>
    · rcases t with e | e | _ <;> simp_all [SetRemove.setAttrItem]

/-- The guard really skips in the ops_apply REMOVE model (node arm). -/
theorem removeItem_gone_noop {L K V : Type} [DecidableEq L] [DecidableEq K] [DecidableEq V]
    (rs : RS) (s : SetRemove.Store Nat K V) (labels : Nat → List L) (e : Nat) (isNull : Bool)
    (prop : Option K) (rm : Option (List L)) (hg : e ∉ keys rs.live) :
    SetRemove.removeItem (fun x => goneRS rs (.node x)) s labels (.node e) isNull prop rm = .ok (s, labels) := by
  simp [SetRemove.removeItem, goneRS, hg]

/-- **A SET item keeps `ExLive`.** When the guard runs it yields a live target; otherwise (nothing deleted
in this query) the target is a bound id. -/
theorem exLive_setStage (js : JS) (h : ExLive js) (skipDel : Bool) (t : SetRemove.Ent Nat)
    (l : List Entry)
    (hbound : skipDel = true → ∀ e, idOf t = some e → LiveOrFreed js.rs e) :
    ExLive (setStageJS js skipDel t l) := by
  unfold setStageJS
  rcases t with e | e | _
  · simp only [idOf]
    by_cases hs : (!skipDel && goneRS js.rs (.node e)) = true
    · simp only [hs, ite_true]; exact h
    · simp only [hs]
      apply exLive_stageEx_lf js h
      cases skipDel
      · exact Or.inl (live_of_not_gone_node js.rs e (by simpa using hs))
      · exact hbound rfl e rfl
  · simp only [idOf]
    by_cases hs : (!skipDel && goneRS js.rs (.rel e)) = true
    · simp only [hs, ite_true]; exact h
    · simp only [hs]
      apply exLive_stageEx_lf js h
      cases skipDel
      · exact Or.inl (live_of_not_gone_rel js.rs e (by simpa using hs))
      · exact hbound rfl e rfl
  · simpa [idOf] using h

/-- **A REMOVE item keeps `ExLive`**: node arm by the guard; relationship arm (no guard in remove.rs) by
the bound-id premise. -/
theorem exLive_removeStage (js : JS) (h : ExLive js) (t : SetRemove.Ent Nat) (l : List Entry)
    (hbound : ∀ e, t = .rel e → LiveOrFreed js.rs e) :
    ExLive (removeStageJS js t l) := by
  unfold removeStageJS
  rcases t with e | e | _
  · by_cases hs : goneRS js.rs (.node e) = true
    · simp only [hs, ite_true]; exact h
    · simp only [hs]
      apply exLive_stageEx_lf js h
      exact Or.inl (live_of_not_gone_node js.rs e hs)
  · exact exLive_stageEx_lf js h e l (hbound e rfl)
  · exact h

/-- A bound id stays bound across `DELETE` (live → freed) ... -/
theorem liveOrFreed_del (rs : RS) (id e : Nat) (h : LiveOrFreed rs e) : LiveOrFreed (del rs id) e := by
  simp only [LiveOrFreed, del] at h ⊢
  cases hf : find rs.live id with
  | none => simpa [hf] using h
  | some x =>
    simp only [hf]
    rcases h with hl | hfr
    · by_cases hei : e = id
      · right; simp [hei]
      · left
        simp only [keys, List.mem_map, List.mem_filter, bne_iff_ne, ne_eq] at hl ⊢
        obtain ⟨p, hp, rfl⟩ := hl
        exact ⟨p, ⟨hp, hei⟩, rfl⟩
    · right; simp [hfr]

/-- ... and across `CREATE` (live only grows, `freed` untouched). -/
theorem liveOrFreed_create (rs : RS) (d e : Nat) (h : LiveOrFreed rs e) :
    LiveOrFreed (createRust rs d).1 e := by
  rcases h with hl | hf
  · left
    unfold createRust
    split <;> simp only [keys, List.map_cons, List.mem_cons] <;> exact Or.inr hl
  · right
    unfold createRust
    split <;> exact hf

end PendingCommit.Snapshot
