import FalkorCowBTree.StrTreeReach

/-!
# `remove_batch` does not depend on the fuel (above the bound)

The model's `merge_underfull` / `merge_underfull_below` loops carry a fuel that the Rust `while` loops
do not have. `removeBatch_fan2` shows the fuel `fuelBound (szN t.h t.root)` suffices for `Fan2`. Here:
above that bound the *result* is the same for every fuel, i.e. every loop exits by its own exit
condition (`mu_stab`: the loop measure of `mu_done`, redone as an equation over two fuels and two
repairs `f1 f2` that agree where the loop calls them).

The loops over **branch** children (`1 ≤ h`) are proved unconditionally. The loop over **leaf**
children (`h = 0`, the parents of leaves) is not: its exit is a property of the leaf page's `combine`
(re-running it on its own output must not keep changing the counts), which no lemma of `StrLeaf*`
states. It enters as the one hypothesis `LeafLoopStable`.
-/

namespace StrTree
open StrLeaf

/-- The `merge_underfull` loop over **leaf** children is fuel-independent above the bound
    (its repair is the identity). The one fact about the leaf page's `combine` this file does not prove. -/
def LeafLoopStable (B : Nat) : Prop :=
  ∀ (S k1 k2 : Nat) (seps : List Tup) (cs : List SNode), (∀ c ∈ cs, Wk2 0 c) → lsz 0 cs ≤ S →
    fuelBound S ≤ k1 → fuelBound S ≤ k2 →
    muLoop B (mergeUnderfullBelow B 0 0) k1 seps cs 0 = muLoop B (mergeUnderfullBelow B 0 0) k2 seps cs 0

/-! ### The two steps with explicit index -/

theorem mu_one_facts (B : Nat) (hB : 4 ≤ B) (h S : Nat) (f : SNode → SNode) (hf : FOk B h S f)
    (seps : List Tup) (cs : List SNode) (i : Nat) (hw : ∀ c ∈ cs, Wk2 h c) (hS : lsz h cs ≤ S)
    (hg1 : 1 < cs.length) (hg2 : i < cs.length) (hu : nodeIsUnderfull B (cs.getD i default) = true)
    (left : Nat) (hl : left = if i + 1 < cs.length then i else i - 1) (m : SNode)
    (hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default) = .one m) :
    PreW h m ∧ szN h m ≤ S ∧ (∀ c ∈ cs.take left ++ [f m] ++ cs.drop (left + 2), Wk2 h c) ∧
    lsz h (cs.take left ++ [f m] ++ cs.drop (left + 2)) ≤ S ∧
    meas S B h (cs.take left ++ [f m] ++ cs.drop (left + 2)) left < meas S B h cs i := by
  obtain ⟨_, hl', hl1, hli⟩ : ∃ l0, l0 = (if i + 1 < cs.length then i else i - 1) ∧ left + 1 < cs.length ∧
      (left = i ∨ left + 1 = i) := ⟨_, rfl, by split at hl <;> omega, by split at hl <;> omega⟩
  have hwa : Wk2 h (cs.getD left default) := hw _ (getD_mem cs _ (by omega))
  have hwb : Wk2 h (cs.getD (left + 1) default) := hw _ (getD_mem cs _ hl1)
  have hwin : lsz h cs = lsz h (cs.take left) + szN h (cs.getD left default) +
      szN h (cs.getD (left + 1) default) + lsz h (cs.drop (left + 2)) := by
    conv => lhs; rw [win_eq cs left hl1]
    simp only [lsz_append, lsz_cons]; omega
  have comb := nodeCombine_wk B hB h _ _ (seps.getD left default) hwa hwb
  rw [hn] at comb
  obtain ⟨hpm, hsz⟩ := comb
  have hfm := hf m hpm (by omega)
  have hls : lsz h (cs.take left ++ [f m] ++ cs.drop (left + 2)) + 1 ≤ lsz h cs := by
    simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
  refine ⟨hpm, by omega, fun c hc => ?_, by omega, ?_⟩
  · rcases List.mem_append.1 hc with hc | hc
    · rcases List.mem_append.1 hc with hc | hc
      · exact hw c (List.mem_of_mem_take hc)
      · simp only [List.mem_singleton] at hc; subst hc; exact hfm.1
    · exact hw c (List.mem_of_mem_drop hc)
  · exact meas_lt S B h cs _ i left (by omega) (Or.inl (by omega))

theorem mu_two_facts (B : Nat) (hB : 4 ≤ B) (h : Nat) (hh : 1 ≤ h) (S : Nat) (f : SNode → SNode)
    (hf : FOk B h S f) (seps : List Tup) (cs : List SNode) (i : Nat) (hw : ∀ c ∈ cs, Wk2 h c)
    (hS : lsz h cs ≤ S) (hg1 : 1 < cs.length) (hg2 : i < cs.length)
    (hu : nodeIsUnderfull B (cs.getD i default) = true)
    (left : Nat) (hl : left = if i + 1 < cs.length then i else i - 1) (l : SNode) (s : Tup) (r : SNode)
    (hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default) = .two l s r)
    (i' : Nat)
    (hi' : i' = left ∨ (fill (f l) = fill (cs.getD left default) ∧ fill (f r) = fill (cs.getD (left + 1) default))) :
    i' = left ∧ PreW h l ∧ szN h l ≤ S ∧ PreW h r ∧ szN h r ≤ S ∧
    (∀ c ∈ cs.take left ++ [f l, f r] ++ cs.drop (left + 2), Wk2 h c) ∧
    lsz h (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) ≤ S ∧
    meas S B h (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) left < meas S B h cs i := by
  obtain ⟨_, hl', hl1, hli⟩ : ∃ l0, l0 = (if i + 1 < cs.length then i else i - 1) ∧ left + 1 < cs.length ∧
      (left = i ∨ left + 1 = i) := ⟨_, rfl, by split at hl <;> omega, by split at hl <;> omega⟩
  have hwa : Wk2 h (cs.getD left default) := hw _ (getD_mem cs _ (by omega))
  have hwb : Wk2 h (cs.getD (left + 1) default) := hw _ (getD_mem cs _ hl1)
  have hwin : lsz h cs = lsz h (cs.take left) + szN h (cs.getD left default) +
      szN h (cs.getD (left + 1) default) + lsz h (cs.drop (left + 2)) := by
    conv => lhs; rw [win_eq cs left hl1]
    simp only [lsz_append, lsz_cons]; omega
  have hufw := ufc_win B cs left hl1
  have comb := nodeCombine_wk B hB h _ _ (seps.getD left default) hwa hwb
  rw [hn] at comb
  obtain ⟨hpl, hpr, hsz, hcomb⟩ := comb
  have hfl := hf l hpl (by omega)
  have hfr := hf r hpr (by omega)
  obtain ⟨hf1, hnl, hnr⟩ := hcomb.resolve_left (by omega)
  have hia : nodeIsUnderfull B (cs.getD left default) = true ∨
      nodeIsUnderfull B (cs.getD (left + 1) default) = true := by
    rcases hli with e | e
    · left; rw [e]; exact hu
    · right; rw [e]; exact hu
  have hi'l : i' = left := by
    rcases hi' with e | ⟨e1, e2⟩
    · exact e
    · exfalso
      have fa := hfl.2.2.2
      have fb := hfr.2.2.2
      have ea : fill (cs.getD left default) = fill l := by omega
      have eb : fill (cs.getD (left + 1) default) = fill r := by omega
      have ua := nuf_of_fill B (wk2_isbranch hh hwa) (prew_isbranch hh hpl) ea
      have ub := nuf_of_fill B (wk2_isbranch hh hwb) (prew_isbranch hh hpr) eb
      rcases hia with e | e
      · rw [ua, hnl] at e; exact absurd e (by simp)
      · rw [ub, hnr] at e; exact absurd e (by simp)
  have htl : (cs.take left).length = left := by simp; omega
  have hdl : (cs.drop (left + 2)).length = cs.length - (left + 2) := by simp
  have hls : lsz h (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) ≤ lsz h cs := by
    simp only [lsz_append, lsz_cons]; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
  have hlenn : (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)).length = cs.length := by
    simp only [List.length_append, List.length_cons, List.length_nil, htl, hdl]; omega
  refine ⟨hi'l, hpl, by omega, hpr, by omega, fun c hc => ?_, by omega, ?_⟩
  · rcases List.mem_append.1 hc with hc | hc
    · rcases List.mem_append.1 hc with hc | hc
      · exact hw c (List.mem_of_mem_take hc)
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
        rcases hc with rfl | rfl
        · exact hfl.1
        · exact hfr.1
    · exact hw c (List.mem_of_mem_drop hc)
  · refine meas_lt S B h cs _ i left (by omega) ?_
    by_cases hlt : lsz h (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) < lsz h cs
    · exact Or.inl hlt
    · right
      refine ⟨by omega, Or.inl ?_⟩
      have e1 : szN h (f l) = szN h l := by
        simp only [lsz_append, lsz_cons] at hlt hls; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
      have e2 : szN h (f r) = szN h r := by
        simp only [lsz_append, lsz_cons] at hlt hls; simp only [lsz, List.map_nil, List.sum_nil] at *; omega
      have u1 := hfl.2.2.1 e1
      have u2 := hfr.2.2.1 e2
      rw [hnl] at u1
      rw [hnr] at u2
      have : ufc B (cs.take left ++ [f l, f r] ++ cs.drop (left + 2)) =
          ufc B (cs.take left) + ufc B (cs.drop (left + 2)) := by
        simp only [ufc_append, ufc_cons, u1, u2]
        have : ufc B [] = 0 := rfl
        simp; omega
      rw [this, hufw]
      rcases hia with e | e
      · rw [if_pos e]; split <;> omega
      · rw [if_pos e]; split <;> omega

/-! ### The loop over branch children does not depend on the fuel or on the repair's fuel -/

/-- **`mu_stab`**: for `1 ≤ h`, two fuels above the loop measure and two repairs that agree on the nodes
    the loop hands them give the same result. -/
theorem mu_stab (B : Nat) (hB : 4 ≤ B) (h : Nat) (hh : 1 ≤ h) (S : Nat) (f1 f2 : SNode → SNode)
    (hf1 : FOk B h S f1) (hf2 : FOk B h S f2) (hag : ∀ n, PreW h n → szN h n ≤ S → f1 n = f2 n) :
    ∀ (k1 k2 : Nat) (seps : List Tup) (cs : List SNode) (i : Nat),
    (∀ c ∈ cs, Wk2 h c) → lsz h cs ≤ S → meas S B h cs i < k1 → meas S B h cs i < k2 →
    muLoop B f1 k1 seps cs i = muLoop B f2 k2 seps cs i
  | 0, k2, seps, cs, i, hw, hS, hm1, hm2 => by omega
  | k1 + 1, 0, seps, cs, i, hw, hS, hm1, hm2 => by omega
  | a + 1, b + 1, seps, cs, i, hw, hS, hm1, hm2 => by
    by_cases hg : 1 < cs.length ∧ i < cs.length
    · by_cases hu : nodeIsUnderfull B (cs.getD i default) = true
      · obtain ⟨left, hl, hl1, hli⟩ := mu_pair B seps cs i hg.1 hg.2
        have hwa : Wk2 h (cs.getD left default) := hw _ (getD_mem cs _ (by omega))
        have hwb : Wk2 h (cs.getD (left + 1) default) := hw _ (getD_mem cs _ hl1)
        rcases hn : nodeCombine B (cs.getD left default) (seps.getD left default) (cs.getD (left + 1) default)
          with m | ⟨l, s, r⟩
        · obtain ⟨hpm, hsm, hw1, hS1, hm1'⟩ := mu_one_facts B hB h S f1 hf1 seps cs i hw hS hg.1 hg.2 hu left hl m hn
          obtain ⟨_, _, hw2, hS2, hm2'⟩ := mu_one_facts B hB h S f2 hf2 seps cs i hw hS hg.1 hg.2 hu left hl m hn
          rw [mu_step_one B f1 a seps cs i hg.1 hg.2 hu left hl m hn,
            mu_step_one B f2 b seps cs i hg.1 hg.2 hu left hl m hn, hag m hpm hsm]
          exact mu_stab B hB h hh S f1 f2 hf1 hf2 hag a b _ _ left hw2 hS2 (by omega) (by omega)
        · obtain ⟨i1, hst1, hi1⟩ := mu_step_two B f1 a seps cs i hg.1 hg.2 hu left hl l s r hn
          obtain ⟨i2, hst2, hi2⟩ := mu_step_two B f2 b seps cs i hg.1 hg.2 hu left hl l s r hn
          obtain ⟨e1, hpl, hsl, hpr, hsr, hw1, hS1, hm1'⟩ :=
            mu_two_facts B hB h hh S f1 hf1 seps cs i hw hS hg.1 hg.2 hu left hl l s r hn i1 hi1
          obtain ⟨e2, _, _, _, _, hw2, hS2, hm2'⟩ :=
            mu_two_facts B hB h hh S f2 hf2 seps cs i hw hS hg.1 hg.2 hu left hl l s r hn i2 hi2
          rw [hst1, hst2, e1, e2, hag l hpl hsl, hag r hpr hsr]
          exact mu_stab B hB h hh S f1 f2 hf1 hf2 hag a b _ _ left hw2 hS2 (by omega) (by omega)
      · simp only [muLoop, hg, and_self, ite_true, hu]
        exact mu_stab B hB h hh S f1 f2 hf1 hf2 hag a b seps cs (i + 1) hw hS
          (Nat.lt_of_lt_of_le (meas_lt S B h cs cs i (i + 1) hS (Or.inr ⟨rfl, Or.inr ⟨rfl, by omega⟩⟩)) (by omega))
          (Nat.lt_of_lt_of_le (meas_lt S B h cs cs i (i + 1) hS (Or.inr ⟨rfl, Or.inr ⟨rfl, by omega⟩⟩)) (by omega))
    · simp only [muLoop, hg, ite_false]

theorem meas_lt_fuel (B S h : Nat) (cs : List SNode) (hS : lsz h cs ≤ S) (N : Nat) (hN : fuelBound S ≤ N) :
    meas S B h cs 0 < N := by
  have h1 := len_le_lsz h cs
  have h2' := ufc_le B cs
  have := enc3_top S (lsz h cs) (ufc B cs) (cs.length - 0) hS (by omega) (by omega)
  unfold meas fuelBound at *
  omega

theorem mub_zero_fun (B N : Nat) : mergeUnderfullBelow B N 0 = mergeUnderfullBelow B 0 0 :=
  funext fun n => by rw [mergeUnderfullBelow_zero, mergeUnderfullBelow_zero]

/-- **`merge_underfull_below` does not depend on its fuel** above the bound. -/
theorem mub_stab (B : Nat) (hB : 4 ≤ B) (hleaf : LeafLoopStable B) (S N1 N2 : Nat)
    (hN1 : fuelBound S ≤ N1) (hN2 : fuelBound S ≤ N2) :
    ∀ h n, PreW h n → szN h n ≤ S → mergeUnderfullBelow B N1 h n = mergeUnderfullBelow B N2 h n
  | 0, n, _, _ => by rw [mergeUnderfullBelow_zero, mergeUnderfullBelow_zero]
  | h + 1, n, hp, hs => by
    cases n with
    | leaf _ => exact absurd hp (by simp [PreW])
    | branch seps cs =>
      obtain ⟨h2, hcw⟩ := hp
      have hne : cs ≠ [] := fun e => by rw [e] at h2; simp at h2
      have hS : lsz h cs ≤ S := by
        have : szN (h + 1) (SNode.branch seps cs) = 1 + lsz h cs := rfl
        omega
      by_cases hany : cs.any (nodeIsUnderfull B) = true
      · simp only [mergeUnderfullBelow, hany, ite_true]
        have hmu : muLoop B (mergeUnderfullBelow B N1 h) N1 seps cs 0 =
            muLoop B (mergeUnderfullBelow B N2 h) N2 seps cs 0 := by
          cases h with
          | zero =>
            rw [mub_zero_fun B N1, mub_zero_fun B N2]
            exact hleaf S N1 N2 seps cs hcw hS hN1 hN2
          | succ h' =>
            exact mu_stab B hB (h' + 1) (by omega) S _ _ (mub_ok B hB N1 S hN1 _) (mub_ok B hB N2 S hN2 _)
              (fun n hp hs => mub_stab B hB hleaf S N1 N2 hN1 hN2 _ n hp hs) N1 N2 seps cs 0 hcw hS
              (meas_lt_fuel B S _ cs hS N1 hN1) (meas_lt_fuel B S _ cs hS N2 hN2)
        rw [hmu]
      · have hf : cs.any (nodeIsUnderfull B) = false := by simpa using hany
        simp only [mergeUnderfullBelow, hf]
        simp

/-- **`merge_underfull` does not depend on its fuel** above the bound. -/
theorem mergeUnderfull_stab (B : Nat) (hB : 4 ≤ B) (hleaf : LeafLoopStable B) (h S N1 N2 : Nat)
    (hN1 : fuelBound S ≤ N1) (hN2 : fuelBound S ≤ N2) (seps : List Tup) (cs : List SNode)
    (hw : ∀ c ∈ cs, Wk2 h c) (hS : lsz h cs ≤ S) :
    mergeUnderfull B N1 h seps cs = mergeUnderfull B N2 h seps cs := by
  unfold mergeUnderfull
  cases h with
  | zero =>
    rw [mub_zero_fun B N1, mub_zero_fun B N2]
    exact hleaf S N1 N2 seps cs hw hS hN1 hN2
  | succ h' =>
    exact mu_stab B hB (h' + 1) (by omega) S _ _ (mub_ok B hB N1 S hN1 _) (mub_ok B hB N2 S hN2 _)
      (fun n hp hs => mub_stab B hB hleaf S N1 N2 hN1 hN2 _ n hp hs) N1 N2 seps cs 0 hw hS
      (meas_lt_fuel B S _ cs hS N1 hN1) (meas_lt_fuel B S _ cs hS N2 hN2)

/-- **`Node::remove_batch` does not depend on its fuel** above the bound `fuelBound (szN h n)`. -/
theorem nodeRB_stab (B : Nat) (hB : 4 ≤ B) (hleaf : LeafLoopStable B) (N1 N2 : Nat) :
    ∀ (h : Nat) (n : SNode) (rms : List Tup), TWFn h n → Fan2 h n →
    fuelBound (szN h n) ≤ N1 → fuelBound (szN h n) ≤ N2 →
    nodeRemoveBatch B N1 h n rms = nodeRemoveBatch B N2 h n rms
  | 0, .leaf b, rms, _, _, _, _ => by simp only [nodeRemoveBatch]
  | 0, .branch _ _, _, hq, _, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .leaf _, _, hq, _, _, _ => absurd hq (by simp [TWFn])
  | h + 1, .branch seps cs, rms, hq, hf, hN1, hN2 => by
    have hcw := twfn_children hq
    have hcl : ∀ c ∈ cs, Fan2 h c := hf.2
    have hcs : cs ≠ [] := fun e => by have := hf.1; rw [e] at this; simp at this
    have hps1 := route_map_fst seps cs rms hcs
    have hcsz : szN (h + 1) (SNode.branch seps cs) = 1 + lsz h cs := rfl
    have hmem : ∀ p ∈ route seps cs rms, p.1 ∈ cs := fun p hp => by
      rw [← hps1]; exact List.mem_map.2 ⟨p, hp, rfl⟩
    have hpost : ∀ p ∈ route seps cs rms, FPost h p.1
        (if p.2 = [] then p.1 else nodeRemoveBatch B N1 h p.1 p.2) := by
      intro p hp
      have hp1 := hmem p hp
      by_cases hp2 : p.2 = []
      · simp only [hp2, ite_true]
        exact ⟨Or.inr (fan2_wk2 h _ (hcl _ hp1)), Nat.le_refl _⟩
      · simp only [hp2, ite_false]
        exact nodeRB_fan2 B hB N1 h p.1 p.2 (hcw _ hp1) (hcl _ hp1)
          (Nat.le_trans (fuelBound_mono (szN_le_branch h seps cs _ hp1)) hN1)
    have hkeq : (route seps cs rms).map (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B N1 h p.1 p.2) =
        (route seps cs rms).map (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B N2 h p.1 p.2) := by
      refine List.map_congr_left (fun p hp => ?_)
      by_cases hp2 : p.2 = []
      · simp only [hp2, ite_true]
      · simp only [hp2, ite_false]
        have hp1 := hmem p hp
        exact nodeRB_stab B hB hleaf N1 N2 h p.1 p.2 (hcw _ hp1) (hcl _ hp1)
          (Nat.le_trans (fuelBound_mono (szN_le_branch h seps cs _ hp1)) hN1)
          (Nat.le_trans (fuelBound_mono (szN_le_branch h seps cs _ hp1)) hN2)
    obtain ⟨kids, hkids⟩ : ∃ kids, kids = (route seps cs rms).map
        (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B N1 h p.1 p.2) := ⟨_, rfl⟩
    have hK1 : ∀ c ∈ kids, isEmptyNode c = true ∨ Wk2 h c := by
      intro c hc
      rw [hkids] at hc
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hc
      exact (hpost p hp).1
    have hK2 : lsz h kids ≤ lsz h cs := by
      have : lsz h kids ≤ ((route seps cs rms).map (fun p => szN h p.1)).sum := by
        rw [hkids]
        unfold lsz
        rw [List.map_map]
        exact sum_map_le _ _ _ (fun p hp => (hpost p hp).2)
      have e : lsz h cs = ((route seps cs rms).map (fun p => szN h p.1)).sum := by
        have h1 : lsz h ((route seps cs rms).map Prod.fst) = lsz h cs := by rw [hps1]
        rw [← h1]
        unfold lsz
        simp [List.map_map, Function.comp_def]
      omega
    simp only [nodeRemoveBatch]
    rw [← hkeq, ← hkids]
    obtain ⟨hsub, hne⟩ := stripEmpty_sub seps kids 0 (by simp)
    have hst1 : ∀ c ∈ (stripEmpty seps kids 0).2, Wk2 h c := by
      intro c hc
      rcases hK1 c (hsub.subset hc) with e | e
      · exact absurd e (by simp [hne c hc])
      · exact e
    have hst2 : lsz h (stripEmpty seps kids 0).2 ≤ lsz h kids := by
      unfold lsz
      exact sublist_sum_le (hsub.map (szN h))
    by_cases hst : (stripEmpty seps kids 0).2 = []
    · simp only [hst, ite_true]
    · simp only [hst, ite_false]
      have hS : lsz h (stripEmpty seps kids 0).2 ≤ szN (h + 1) (SNode.branch seps cs) := by omega
      rw [mergeUnderfull_stab B hB hleaf h _ N1 N2 hN1 hN2 _ _ hst1 hS]

/-- **`PageTree::remove_batch` does not depend on its fuel above the bound** `fuelBound (szN t.h t.root)`
    (`(size + 1)^3`), given that the `merge_underfull` loop over leaf children exits by itself
    (`LeafLoopStable`). Every loop over branch children is proved to exit by its own condition. -/
theorem removeBatch_fuel_stable_of_leaf (B : Nat) (hB : 4 ≤ B) (hleaf : LeafLoopStable B) (t : PageTree)
    (rms : List Tup) (ht : TInvL t) (hf : Fan2 t.h t.root) (fuel1 fuel2 : Nat)
    (h1 : fuelBound (szN t.h t.root) ≤ fuel1) (h2 : fuelBound (szN t.h t.root) ≤ fuel2) :
    PageTree.removeBatch B fuel1 t rms = PageTree.removeBatch B fuel2 t rms := by
  unfold PageTree.removeBatch
  rw [nodeRB_stab B hB hleaf fuel1 fuel2 t.h t.root rms ht.1.1 hf h1 h2]

end StrTree
