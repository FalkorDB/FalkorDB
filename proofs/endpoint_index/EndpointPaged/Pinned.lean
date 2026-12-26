import FalkorEndpointIndex
import EndpointGraph
/-!
# What mutation testing found unpinned

These theorems catch one-token edits of the project's definitions that all its other theorems
accepted.
-/
namespace Falkor.EndpointIndex.Pinned
open Falkor.EndpointIndex

/-- `rank_for` picks the **narrowest** width that holds the endpoint: at most rank `r` exactly when
the value is below that width's vacant marker. -/
theorem rankFor_narrowest (v r : Nat) (hr : r ≤ 2) : rankFor v ≤ r ↔ v < EMPTY r := by
  have : r = 0 ∨ r = 1 ∨ r = 2 := by omega
  rcases this with rfl | rfl | rfl <;> simp only [rankFor, EMPTY] <;> repeat' split
  all_goals omega

/-- New slots are appended to the widest tier that exists, not to a wider one. -/
theorem appendRank_highest (ix : Ix) :
    (ix.appendRank = 0 ∨ (ix.tier ix.appendRank).isSome = true) ∧
    ∀ r, ix.appendRank < r → r ≤ 3 → ix.tier r = none := by
  cases ix with
  | mk a b c d =>
    cases b <;> cases c <;> cases d <;> refine ⟨by simp [Ix.appendRank, Ix.tier], fun r h hr => ?_⟩ <;>
      (have : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega) <;> rcases this with rfl | rfl | rfl | rfl <;>
      simp_all [Ix.appendRank, Ix.tier]

/-- Pages that already hold `slots` slots are left as they are: no page is re-allocated. -/
theorem ensurePages_covered {α} (P : Nat) (fill : α) (pages : List (List α)) (slots : Nat)
    (hn : pages.length = (slots + P - 1) / P) (last : List α) (hl : pages.getLast? = some last)
    (hfit : slots - (pages.length - 1) * P ≤ last.length) : ensurePages P fill pages slots = pages := by
  unfold ensurePages
  split
  · rfl
  · dsimp only
    rw [← hn]
    simp only [Nat.lt_irrefl, ↓reduceIte, hl]
    rw [ite_eq_right (by omega)]

/-- `prepare_tiers` on an empty index gives each tier exactly the slots between its start and the
next one, so the four tiers hold `len` slots in all. -/
theorem prepareTiers_tier_sizes (s1 s2 s3 len : Nat) (h : s1 ≤ s2 ∧ s2 ≤ s3 ∧ s3 ≤ len) :
    let ix := ({} : Ix).prepareTiers s1 s2 s3 len
    ix.tierLen 0 = s1 ∧ ix.tierLen 1 = s2 - s1 ∧ ix.tierLen 2 = s3 - s2 ∧ ix.tierLen 3 = len - s3 := by
  have step : ∀ (ix : Ix) (r n k : Nat), r ≤ 3 → k ≤ 3 → ix.tier r = none →
      (if n = 0 then ix else ix.withTier r (growTo r n)).tierLen k = if k = r then n else ix.tierLen k := by
    intro ix r n k hr hk hnone
    have hr' : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
    have hk' : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
    have hg : (growTo r n []).length = n := by
      unfold growTo; split
      · simp
      · simp at *; omega
    split
    · next hz =>
      split
      · next e => subst e; simp [Ix.tierLen, hnone, hz]
      · rfl
    · rcases hr' with rfl | rfl | rfl | rfl <;> rcases hk' with rfl | rfl | rfl | rfl <;>
        simp [Ix.withTier, Ix.setTier, Ix.tier, Ix.tierLen] at hnone ⊢ <;> simp [hnone, hg]
  have keep : ∀ (ix : Ix) (r n k : Nat), r ≤ 3 → k ≤ 3 → r ≠ k → ix.tier k = none →
      (if n = 0 then ix else ix.withTier r (growTo r n)).tier k = none := by
    intro ix r n k hr hk hne hnone
    have hr' : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
    have hk' : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
    split
    · exact hnone
    · rcases hr' with rfl | rfl | rfl | rfl <;> rcases hk' with rfl | rfl | rfl | rfl <;>
        simp [Ix.withTier, Ix.setTier, Ix.tier] at hne hnone ⊢ <;> exact hnone
  intro ix
  have e : ix = [(0, s1), (1, s2 - s1), (2, s3 - s2), (3, len - s3)].foldl
      (fun (ix : Ix) (rn : Nat × Nat) => if rn.2 = 0 then ix else ix.withTier rn.1 (growTo rn.1 rn.2)) {} := by
    show Ix.prepareTiers _ _ _ _ _ = _
    simp only [Ix.prepareTiers, Ix.clampStarts_ordered h]
  simp only [List.foldl] at e
  generalize h1 : (if s1 = 0 then ({} : Ix) else Ix.withTier {} 0 (growTo 0 s1)) = i1 at e
  generalize h2 : (if s2 - s1 = 0 then i1 else i1.withTier 1 (growTo 1 (s2 - s1))) = i2 at e
  generalize h3 : (if s3 - s2 = 0 then i2 else i2.withTier 2 (growTo 2 (s3 - s2))) = i3 at e
  have n1 : ∀ k, 1 ≤ k → k ≤ 3 → i1.tier k = none := fun k a b => by
    rw [← h1]; refine keep {} 0 s1 k (by omega) b (by omega) ?_
    have : k = 1 ∨ k = 2 ∨ k = 3 := by omega
    rcases this with rfl | rfl | rfl <;> rfl
  have n2 : ∀ k, 2 ≤ k → k ≤ 3 → i2.tier k = none := fun k a b => by
    rw [← h2]; exact keep i1 1 _ k (by omega) b (by omega) (n1 k (by omega) b)
  have n3 : i3.tier 3 = none := by
    rw [← h3]; exact keep i2 2 _ 3 (by omega) (by omega) (by omega) (n2 3 (by omega) (by omega))
  have L : ∀ k, k ≤ 3 → ix.tierLen k = if k = 3 then len - s3 else if k = 2 then s3 - s2
      else if k = 1 then s2 - s1 else s1 := by
    intro k hk
    rw [e, step i3 3 _ k (by omega) hk n3]
    split
    · rfl
    · rw [← h3, step i2 2 _ k (by omega) hk (n2 2 (by omega) (by omega))]
      split
      · rfl
      · rw [← h2, step i1 1 _ k (by omega) hk (n1 1 (by omega) (by omega))]
        split
        · rfl
        · rw [← h1, step {} 0 _ k (by omega) hk rfl]
          have : k = 0 := by omega
          simp [this]
  exact ⟨L 0 (by omega), L 1 (by omega), L 2 (by omega), L 3 (by omega)⟩

/-- The type column's sentinel is `u16::MAX`, and the largest usable type id is the one below it. -/
theorem type_id_limits : NO_TYPE = 65535 ∧ MAX_TYPE_ID = 65534 := by decide

/-- The capacities `restore` picks hold every live and deleted id (absent `u64` wrap-around). -/
theorem restored_capacity_covers (nodeCount nodeDel relCount relDel chunk labels types : Nat) (hc : 0 < chunk)
    (hn : nodeCount + nodeDel + chunk ≤ W) (hr : relCount + relDel + chunk ≤ W) :
    ∃ r, restoredFields nodeCount nodeDel relCount relDel chunk labels types = some r ∧
      nodeCount + nodeDel ≤ r.nodeCap ∧ relCount + relDel ≤ r.relCap := by
  have bn : boundOf nodeCount nodeDel = nodeCount + nodeDel := Nat.mod_eq_of_lt (by omega)
  have br : boundOf relCount relDel = relCount + relDel := Nat.mod_eq_of_lt (by omega)
  obtain ⟨n, hn1, hn2, _⟩ := (capOf_spec (nodeCount + nodeDel) chunk).2 hc hn
  obtain ⟨m, hm1, hm2, _⟩ := (capOf_spec (relCount + relDel) chunk).2 hc hr
  refine ⟨{ nodeCap := n, relCap := m, schemaVersion := labels + types, version := 0,
            indexersEmpty := true, constraintsEmpty := true }, ?_, hn2, hm2⟩
  simp [restoredFields, bn, br, hn1, hm1]

end Falkor.EndpointIndex.Pinned
