import FalkorAggOps.IncludePendingExact
import FalkorIdSpace.Reserve
/-!
# `created_nodes` and `deleted_nodes` never overlap (the premise of `includePendingMain_exact_empty`)

`IncludePendingExact.includePendingMain_exact_empty` needs `created` to be a set and to hold no
pending-deleted node. Here both are proved from the code that writes the two sets, over id_space's
real `IdSpace` model (`IdSpace.reserve`, `IdSpace.cancel`):

* `Pending::created_nodes(ids)` (pending.rs:520) inserts into the `RoaringTreemap` `created_nodes`; the ids
  come from `g.node_id_space().reserve(n, &pending.created_nodes)` (create.rs), so `issued` is `created_nodes`
  itself: `reserveStep`;
* `Pending::delete_pending_node` (pending.rs:841) removes the id from `created_nodes`, then
  `g.cancel_node_id` = `IdSpace::cancel` (taken and recycled): `delPendingStep`;
* `Pending::deleted_node` (pending.rs:825) inserts into `deleted_nodes`, called only by delete.rs
  (`delete_nodes_bulk` :288/:293, `delete_entity` :463) on an id that is not pending-deleted, not
  pending-created, and not `g.is_node_deleted` (= `IdSpace::is_free`, `recycled`): `delCommittedStep`.
  A node value names a real node, so its id is below the batch boundary, in `created_nodes`, or one this
  query cancelled (`taken`): the premise `hreal` of `Reach.delCommitted` (data-flow fact about values,
  not about `Pending`);
* nothing else writes either set but `reset` (clears both, `Reach.init` again) and the replica apply path
  (effects/v3/staging.rs), which has no `created_nodes`.

The invariant: `created` is duplicate-free, every pending-deleted id is below the boundary and not free,
`taken ⊆ recycled` (within a batch ids are taken only by `cancel`, which also recycles; `create`'s
`taken` is commit time, after which `reset` and a fresh batch), and `created ∩ deleted = ∅`.
`reserve` never needs the density precondition of `reserve_fresh`: a reclaimed id is free (so recycled, so
not pending-deleted) and a fresh one is at or above the boundary (pending-deleted ids are below it).
-/
namespace FalkorAggOps.PendingInv
open IdSpaceModel

/-- Set insertion (`RoaringTreemap::insert`). -/
def ins (l : List Nat) (x : Nat) : List Nat := if x ∈ l then l else l ++ [x]
def insAll (l : List Nat) (xs : List Nat) : List Nat := xs.foldl ins l

structure St where
  sp : IdSpace
  created : List Nat
  deleted : List Nat

def issued (st : St) : IdSet := fun i => decide (i ∈ st.created)

/-- `created_nodes(ids)` after `reserve(count, &created_nodes)`. -/
def reserveStep (st : St) (ids : List Nat) : St := { st with created := insAll st.created ids }

/-- `delete_pending_node`: `created_nodes.remove(id)`, then `IdSpace::cancel` (its refusal leaves the
space as it was, or mutated; both are `.1`). -/
def delPendingStep (N : Nat) (st : St) (x : Nat) : St :=
  { st with sp := (st.sp.cancel N x).1, created := st.created.erase x }

/-- `deleted_node(id)`. -/
def delCommittedStep (st : St) (d : Nat) : St := { st with deleted := ins st.deleted d }

/-- Every state a query can reach: a fresh batch (`taken` empty, both sets empty), then `reserve`,
`delete_pending_node`, `deleted_node` in the order delete.rs's dispatch allows. -/
inductive Reach (N : Nat) : St → Prop
  | init (sp : IdSpace) (h : sp.taken = sEmpty) : Reach N ⟨sp, [], []⟩
  | reserve (st : St) (count : Nat) (ids : List Nat) (hst : Reach N st)
      (h : st.sp.reserve N true count (issued st) = .ok ids) : Reach N (reserveStep st ids)
  | delPending (st : St) (x : Nat) (hst : Reach N st) (hc : x ∈ st.created) :
      Reach N (delPendingStep N st x)
  /-- not pending-deleted, not pending-created, not free in the graph, and a real node. -/
  | delCommitted (st : St) (d : Nat) (hst : Reach N st) (hd : d ∉ st.deleted) (hc : d ∉ st.created)
      (hf : st.sp.recycled d = false)
      (hreal : d < st.sp.eb ∨ d ∈ st.created ∨ st.sp.taken d = true) : Reach N (delCommittedStep st d)

structure Inv (st : St) : Prop where
  nodup : st.created.Nodup
  del : ∀ d ∈ st.deleted, d < st.sp.eb ∧ st.sp.recycled d = false
  tk : ∀ i, st.sp.taken i = true → st.sp.recycled i = true
  disj : ∀ c ∈ st.created, c ∉ st.deleted

theorem ins_nodup (l : List Nat) (x : Nat) (h : l.Nodup) : (ins l x).Nodup := by
  unfold ins; split
  · exact h
  · rename_i hx
    rw [List.nodup_append]
    refine ⟨h, by simp, ?_⟩
    intro a ha b hb e
    simp only [List.mem_singleton] at hb
    subst hb; subst e; exact hx ha

theorem insAll_nodup (xs l : List Nat) (h : l.Nodup) : (insAll l xs).Nodup := by
  unfold insAll
  induction xs generalizing l with
  | nil => exact h
  | cons a t ih => exact ih _ (ins_nodup l a h)

theorem mem_ins (l : List Nat) (x y : Nat) : y ∈ ins l x ↔ y ∈ l ∨ y = x := by
  unfold ins; split
  · rename_i h; constructor
    · exact .inl
    · rintro (h' | rfl); exact h'; exact h
  · simp

theorem mem_insAll (xs l : List Nat) (y : Nat) : y ∈ insAll l xs ↔ y ∈ l ∨ y ∈ xs := by
  unfold insAll
  induction xs generalizing l with
  | nil => simp
  | cons a t ih => rw [List.foldl_cons, ih, mem_ins]; simp [or_assoc]

theorem inv_init (sp : IdSpace) (h : sp.taken = sEmpty) : Inv ⟨sp, [], []⟩ :=
  ⟨List.nodup_nil, by simp, by intro i hi; simp [h, sEmpty] at hi, by simp⟩

theorem inv_reserve (N : Nat) (st : St) (count : Nat) (ids : List Nat) (hi : Inv st)
    (h : st.sp.reserve N true count (issued st) = .ok ids) : Inv (reserveStep st ids) := by
  have hmem : ∀ x ∈ ids, x ∉ st.deleted := by
    intro x hx hxd
    obtain ⟨hlt, hrec⟩ := hi.del x hxd
    rw [IdSpace.reserve] at h
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
    cases h
    rcases List.mem_append.mp hx with hx | hx
    · have := reclaimed_free N st.sp.recycled st.sp.taken (issued st) st.sp.quarantined count x
        (by simpa [reclaimIds] using hx)
      rw [this.2.1] at hrec; cases hrec
    · have := (List.mem_range'_1.mp hx).1
      unfold IdSpace.start at this
      omega
  refine ⟨insAll_nodup _ _ hi.nodup, hi.del, hi.tk, fun c hc => ?_⟩
  rcases (mem_insAll _ _ c).mp hc with hc | hc
  · exact hi.disj c hc
  · exact hmem c hc

theorem inv_delPending (N : Nat) (st : St) (x : Nat) (hi : Inv st) (hc : x ∈ st.created) :
    Inv (delPendingStep N st x) := by
  have hxd : x ∉ st.deleted := hi.disj x hc
  have hc' : (st.sp.cancel N x).1 = st.sp ∨
      (st.sp.cancel N x).1 = { st.sp with taken := sIns st.sp.taken x, recycled := sIns st.sp.recycled x } := by
    unfold IdSpace.cancel; split
    · exact .inl rfl
    · exact .inr rfl
  refine ⟨hi.nodup.erase x, ?_, ?_, ?_⟩
  · intro d hd
    have hne : d ≠ x := fun e => hxd (e ▸ hd)
    obtain ⟨a, b⟩ := hi.del d hd
    show d < (st.sp.cancel N x).1.eb ∧ (st.sp.cancel N x).1.recycled d = false
    rcases hc' with e | e <;> rw [e]
    · exact ⟨a, b⟩
    · exact ⟨a, by simp [sIns, b, hne]⟩
  · intro i hi'
    show (st.sp.cancel N x).1.recycled i = true
    have hi'' : (st.sp.cancel N x).1.taken i = true := hi'
    rcases hc' with e | e <;> rw [e] at hi'' ⊢
    · exact hi.tk i hi''
    · simp only [sIns, Bool.or_eq_true, decide_eq_true_eq] at hi'' ⊢
      rcases hi'' with a | a
      · exact .inl (hi.tk i a)
      · exact .inr a
  · intro c hcm
    exact hi.disj c (List.mem_of_mem_erase hcm)

theorem inv_delCommitted (st : St) (d : Nat) (hi : Inv st) (hd : d ∉ st.deleted) (hc : d ∉ st.created)
    (hf : st.sp.recycled d = false)
    (hreal : d < st.sp.eb ∨ d ∈ st.created ∨ st.sp.taken d = true) : Inv (delCommittedStep st d) := by
  have hlt : d < st.sp.eb := by
    rcases hreal with a | a | a
    · exact a
    · exact absurd a hc
    · have := hi.tk d a; rw [hf] at this; cases this
  refine ⟨hi.nodup, fun e he => ?_, hi.tk, fun c hcm hcd => ?_⟩
  · rcases (mem_ins _ _ e).mp he with he | rfl
    · exact hi.del e he
    · exact ⟨hlt, hf⟩
  · rcases (mem_ins _ _ c).mp hcd with h' | rfl
    · exact hi.disj c hcm h'
    · exact hc hcm

/-- **Every reachable state satisfies the invariant.** -/
theorem reach_inv (N : Nat) (st : St) (h : Reach N st) : Inv st := by
  induction h with
  | init sp h => exact inv_init sp h
  | reserve st count ids _ hr ih => exact inv_reserve N st count ids ih hr
  | delPending st x _ hc ih => exact inv_delPending N st x ih hc
  | delCommitted st d _ hd hc hf hreal ih => exact inv_delCommitted st d ih hd hc hf hreal

open IncludePendingExact in
/-- **The empty pattern, with nothing assumed of `Pending`'s created/deleted sets**: in every reachable
pending state, `IncludePending` over an `AllNodeScan` (`MERGE (n)`) emits each live node exactly once. -/
theorem includePending_empty_reachable (N : Nat) (st : St) (hr : Reach N st) (g : Gc) (p : Pd)
    (hc : p.created = st.created) (hd : p.deleted = st.deleted) (am : Nat → Bool)
    (hgn : g.nodes.Nodup) :
    IncludePendingExact g p [] (includePendingMain g p [] am) := by
  have hi := reach_inv N st hr
  exact includePendingMain_exact_empty g p am hgn (hc ▸ hi.nodup)
    (fun n hn => by rw [hd]; exact hi.disj n (hc ▸ hn))

end FalkorAggOps.PendingInv
