import FalkorCowBTree.StrTreeRemove

/-!
# Data of the stuck page of `StrTreeReg` (`bugP`, `bugQ`), and `decode (encode gs) = gs`

Split out so the 41 per-cut kernel evaluations of the stuck-page theorem live in modules of their own
(`StrTreeRegCutsA..D`, which Lake builds in parallel, each with a small kernel cache).
-/

namespace StrTree
open StrLeaf

/-- run-length bytes: `rl [(b, n), …]` is `n` copies of byte `b`, in order. -/
def rl : List (Nat × Nat) → List Nat
  | [] => []
  | (b, n) :: rest => List.replicate n b ++ rl rest

/-- The 55 strings of the page `bugP` (sorted), as run-length byte lists. -/
def bugKeys : List Bytes :=
  [rl [(98,1), (97,1), (115,1)],
   rl [(98,2), (97,1)],
   rl [(98,2), (120,1)],
   rl [(98,1), (99,1), (104,1)],
   rl [(98,1), (100,1), (97,1)],
   rl [(98,1), (100,2)],
   rl [(98,1), (102,1), (113,1)],
   rl [(98,1), (103,1), (113,1)],
   rl [(98,1), (106,1), (122,1)],
   rl [(98,1), (108,1), (100,1)],
   rl [(98,1), (110,1), (100,1)],
   rl [(98,1), (113,1), (108,1)],
   rl [(98,1), (115,1), (106,1)],
   rl [(98,1), (116,1), (110,1)],
   rl [(98,1), (120,1), (105,1)],
   rl [(98,1), (121,1), (98,1)],
   rl [(98,1), (122,1)],
   rl [(98,1), (122,1), (98,1), (97,1)],
   rl [(98,1), (122,1), (99,1), (97,1)],
   rl [(98,1), (122,1), (100,1), (97,1)],
   rl [(98,1), (122,1), (101,1), (97,1)],
   rl [(98,1), (122,1), (102,1), (97,1)],
   rl [(98,1), (122,1), (103,1), (97,1)],
   rl [(98,1), (122,1), (104,1), (97,1)],
   rl [(98,1), (122,1), (105,1), (97,1)],
   rl [(98,1), (122,1700), (106,1), (97,1)],
   rl [(98,1), (122,2281), (107,1), (97,1)],
   rl [(98,1), (122,2281), (108,1), (97,1)],
   rl [(98,1), (122,2281), (109,1), (97,1)],
   rl [(98,1), (122,2281), (110,1), (97,1)],
   rl [(98,1), (122,2281), (111,1), (97,1)],
   rl [(98,1), (122,2281), (112,1), (97,1)],
   rl [(99,1), (122,1), (98,1), (97,1)],
   rl [(99,1), (122,1), (100,1), (97,1)],
   rl [(99,1), (122,1), (101,1), (97,1)],
   rl [(99,1), (122,169)],
   rl [(99,1), (122,173), (99,1), (97,1)],
   rl [(99,1), (122,173), (102,1), (97,1)],
   rl [(99,1), (122,189), (103,1), (97,1)],
   rl [(99,1), (122,195), (104,1), (97,1)],
   rl [(99,1), (122,201), (105,1), (97,1)],
   rl [(99,1), (122,207), (106,1), (97,1)],
   rl [(99,1), (122,213), (107,1), (97,1)],
   rl [(99,1), (122,219), (108,1), (97,1)],
   rl [(99,1), (122,227), (109,1), (97,1)],
   rl [(99,1), (122,227), (110,1), (97,1)],
   rl [(99,1), (122,227), (111,1), (97,1)],
   rl [(99,1), (122,228), (112,1), (97,1)],
   rl [(100,1), (122,125), (98,1), (97,1)],
   rl [(100,1), (122,127), (99,1), (97,1)],
   rl [(100,1), (122,164), (100,1), (97,1)],
   rl [(100,1), (122,649), (101,1), (97,1)],
   rl [(101,1), (107,1), (122,1)],
   rl [(101,1), (122,127)],
   rl [(101,1), (122,518), (98,1), (97,1)]]

/-- The 42 strings that stay (a literal, so the kernel evaluates it once per use, not a filter per use). -/
def bugKeep : List Bytes :=
  [rl [(98,2), (97,1)],
   rl [(98,1), (100,2)],
   rl [(98,1), (102,1), (113,1)],
   rl [(98,1), (106,1), (122,1)],
   rl [(98,1), (110,1), (100,1)],
   rl [(98,1), (115,1), (106,1)],
   rl [(98,1), (116,1), (110,1)],
   rl [(98,1), (120,1), (105,1)],
   rl [(98,1), (121,1), (98,1)],
   rl [(98,1), (122,1)],
   rl [(98,1), (122,1), (98,1), (97,1)],
   rl [(98,1), (122,1), (99,1), (97,1)],
   rl [(98,1), (122,1), (100,1), (97,1)],
   rl [(98,1), (122,1), (103,1), (97,1)],
   rl [(98,1), (122,1), (104,1), (97,1)],
   rl [(98,1), (122,1700), (106,1), (97,1)],
   rl [(98,1), (122,2281), (107,1), (97,1)],
   rl [(98,1), (122,2281), (108,1), (97,1)],
   rl [(98,1), (122,2281), (109,1), (97,1)],
   rl [(98,1), (122,2281), (110,1), (97,1)],
   rl [(98,1), (122,2281), (111,1), (97,1)],
   rl [(98,1), (122,2281), (112,1), (97,1)],
   rl [(99,1), (122,169)],
   rl [(99,1), (122,173), (99,1), (97,1)],
   rl [(99,1), (122,173), (102,1), (97,1)],
   rl [(99,1), (122,189), (103,1), (97,1)],
   rl [(99,1), (122,195), (104,1), (97,1)],
   rl [(99,1), (122,201), (105,1), (97,1)],
   rl [(99,1), (122,207), (106,1), (97,1)],
   rl [(99,1), (122,213), (107,1), (97,1)],
   rl [(99,1), (122,219), (108,1), (97,1)],
   rl [(99,1), (122,227), (109,1), (97,1)],
   rl [(99,1), (122,227), (110,1), (97,1)],
   rl [(99,1), (122,227), (111,1), (97,1)],
   rl [(99,1), (122,228), (112,1), (97,1)],
   rl [(100,1), (122,125), (98,1), (97,1)],
   rl [(100,1), (122,127), (99,1), (97,1)],
   rl [(100,1), (122,164), (100,1), (97,1)],
   rl [(100,1), (122,649), (101,1), (97,1)],
   rl [(101,1), (107,1), (122,1)],
   rl [(101,1), (122,127)],
   rl [(101,1), (122,518), (98,1), (97,1)]]

/-- The 13 strings dropped (by 13 single `remove`s, or one `remove_batch`). -/
def bugDrops : List Bytes :=
  [rl [(98,1), (97,1), (115,1)],
   rl [(98,2), (120,1)],
   rl [(98,1), (99,1), (104,1)],
   rl [(98,1), (100,1), (97,1)],
   rl [(98,1), (103,1), (113,1)],
   rl [(98,1), (108,1), (100,1)],
   rl [(98,1), (113,1), (108,1)],
   rl [(98,1), (122,1), (101,1), (97,1)],
   rl [(98,1), (122,1), (102,1), (97,1)],
   rl [(98,1), (122,1), (105,1), (97,1)],
   rl [(99,1), (122,1), (98,1), (97,1)],
   rl [(99,1), (122,1), (100,1), (97,1)],
   rl [(99,1), (122,1), (101,1), (97,1)]]

/-- Every key is held by one doc (doc 1). -/
def bugGroups (ks : List Bytes) : List Group := ks.map (fun k => ⟨k, [1]⟩)

/-- The page the writer produced: 55 strings. -/
def bugGP : List Group := bugGroups bugKeys
def bugP : List Nat := encode bugGP

/-- The strings that stay (42). -/
def bugGQ : List Group := bugGroups bugKeep
def bugQ : List Nat := encode bugGQ

/-- The batch of tuples removed: `bugKeys` minus `bugKeep`. -/
def bugBatch : List Tup := bugDrops.map (fun k => (k, 1))

/-! ## `decode (encode gs) = gs` for a well-formed group list (so `decode` need not be run on `bugQ`) -/

/-- Pushing more docs of the last group's string extends that group. -/
theorem foldl_push_same (acc : List Group) (k : Bytes) (ds : List Nat) :
    ∀ ds' : List Nat, (ds'.map (fun d => (k, d))).foldl push (acc ++ [⟨k, ds⟩]) = acc ++ [⟨k, ds ++ ds'⟩] := by
  intro ds'
  induction ds' generalizing ds with
  | nil => simp
  | cons d ds' ih =>
    simp only [List.map_cons, List.foldl_cons]
    have : push (acc ++ [⟨k, ds⟩]) (k, d) = acc ++ [⟨k, ds ++ [d]⟩] := by
      unfold push; simp
    rw [this, ih]; simp

/-- A group's docs, pushed after a group list whose last string differs, make exactly that group. -/
theorem foldl_push_group (acc : List Group) (k : Bytes) (hk : ∀ a ∈ acc.getLast?, a.key ≠ k) :
    ∀ ds : List Nat, ds ≠ [] → (ds.map (fun d => (k, d))).foldl push acc = acc ++ [⟨k, ds⟩] := by
  intro ds hds
  obtain ⟨d, ds', rfl⟩ := List.exists_cons_of_ne_nil hds
  simp only [List.map_cons, List.foldl_cons]
  have h1 : push acc (k, d) = acc ++ [⟨k, [d]⟩] := by
    unfold push
    cases hr : acc.reverse with
    | nil => have : acc = [] := by simpa using congrArg List.reverse hr
             subst this; simp
    | cons g r =>
      have hgs : acc = r.reverse ++ [g] := by have := congrArg List.reverse hr; simpa using this
      have hg : g.key ≠ k := by
        apply hk g; rw [hgs]; simp
      simp [hg]
  rw [h1, foldl_push_same]; simp

/-- Re-grouping the tuples of a well-formed group list gives the list back. -/
theorem foldl_push_flat : ∀ (gs acc : List Group), GWF gs →
    (∀ a ∈ acc.getLast?, ∀ g ∈ gs, a.key ≠ g.key) →
    (flat gs).foldl push acc = acc ++ gs := by
  intro gs
  induction gs with
  | nil => intro acc _ _; simp [flat]
  | cons g gs ih =>
    intro acc hw hlast
    obtain ⟨hk, hd⟩ := hw
    have hk' := List.pairwise_cons.1 hk
    have hg := hd g (by simp)
    have hflat : flat (g :: gs) = g.docs.map (fun d => (g.key, d)) ++ flat gs := by simp [flat]
    rw [hflat, List.foldl_append,
        foldl_push_group acc g.key (fun a ha => hlast a ha g (by simp)) g.docs hg.1]
    have := ih (acc ++ [g]) ⟨hk'.2, fun x hx => hd x (by simp [hx])⟩ (by
      intro a ha x hx
      have e : (acc ++ [g]).getLast? = some g := by simp
      rw [e] at ha
      have hag : a = g := by simpa using ha.symm
      subst hag
      intro heq
      have := hk'.1 x hx
      rw [heq, lexLt_irrefl] at this
      exact absurd this (by simp))
    rw [this]; simp



/-- **`decode` inverts `encode` on a well-formed group list.** -/
theorem decode_encode {gs : List Group} (hw : GWF gs) (ht : tot gs < 65536) : decode (encode gs) = gs := by
  have hss : SS (flat gs) := ss_flat_gwf hw
  have h1 : entries (encode gs) = flat gs := pg_entries (pg_encode hss ht)
  unfold decode regroup
  rw [h1, foldl_push_flat gs [] hw (by simp)]
  simp

theorem decode_nil : decode [] = [] := by
  simp [decode, regroup, entries, drain, PT.new, Header.read, PT.nextDoc, PT.nextGroup]


end StrTree
