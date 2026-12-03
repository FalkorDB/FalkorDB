import FalkorCowBTree.StrTreeRegCutsA
import FalkorCowBTree.StrTreeRegCutsB
import FalkorCowBTree.StrTreeRegCutsC
import FalkorCowBTree.StrTreeRegCutsD

/-!
# A reachable stuck page: `Reg` is not an invariant of the string tree (BUG)

`StrTreeRemove` proves the single-key `remove` preserves `TInvL` under `RegT`: every leaf page `b` is
`Reg b` (`HC [] b ∧ HC b []`, `Page::combine` against an emptied sibling is never "stuck"). This module
shows the hypothesis is FALSE of pages the tree really reaches. A page the writer filled to 4050 bytes
(`bugP`, 55 strings, fits) loses 13 strings to `remove`/`remove_batch`; the 42 that stay re-encode to
5897 bytes, because dropping a string moves every later string's restart boundary (`RESTART_EVERY = 16`
strings are stored whole), and a run of seven ~2284-byte strings that share all but 4 bytes (cheap while
they sit between restarts) now has two of them AT restarts, paid whole. No cut of the 42 leaves both
halves within 4096 bytes (every cut: `StrTreeRegCutsA..D`), so `balanced_split` is `None` and `Page::combine` keeps the pair as it was:

* `combine [] q` = `Two([], q.min, q)`  -- an EMPTY non-root leaf stays in the tree (the parent calls
  `combine_with_sibling(emptied, q)`), breaking `NE`/`strip_empty`'s promise;
* `combine q []` = `Two(q, [].min, [])` -- `[].min()` is the `expect("only an empty tree's root is an
  empty page")` panic (confirmed in the Rust: `remove` of the last tuple of a sibling leaf, `StrTree`).

Engine impact: none today. The tag index (`tag.rs`) mutates its `StrTree`s only with `insert_batch` /
`remove_batch`, whose `strip_empty` drops an emptied leaf before `merge_underfull` combines anything, so
the batch path ends with the one 42-tuple leaf (checked in the Rust, both sides, `StrTree<256>`). Only the
public single-key `PageTree::remove` reaches the stuck `combine`.

Strings are `rl` run-length byte lists (`b` then `z`-runs then a short tail).
-/


namespace StrTree
open StrLeaf

theorem bug_stuck_P_fits : fits bugP = true := by unfold bugP bugGP bugGroups; decide +kernel


theorem bug_stuck_len : bugQ.length = 5897 := by unfold bugQ bugGQ bugGroups; decide +kernel

theorem bug_stuck_count : count bugQ = 42 := by unfold bugQ bugGQ bugGroups count; decide +kernel

/-- The result holds 42 tuples in 5897 bytes: it does NOT fit, and is not underfull (so `remove` raises
    no flag for it either). -/
theorem bug_stuck_Q_shape :
    count bugQ = 42 ∧ bugQ.length = 5897 ∧ fits bugQ = false ∧ isUnderfull bugQ = false := by
  refine ⟨bug_stuck_count, bug_stuck_len, ?_, ?_⟩
  · simp [fits, bug_stuck_len, LEAF_BYTES]
  · simp [isUnderfull, bug_stuck_count, bug_stuck_len, LEAF_MIN, LEAF_MAX, LEAF_MIN_BYTES, LEAF_BYTES]

theorem bug_stuck_gwf : GWF bugGQ := by unfold bugGQ bugGroups GWF; decide +kernel

theorem bug_stuck_tot : tot bugGQ = 42 := by unfold bugGQ bugGroups tot; decide +kernel

/-- Reading `bugQ` back gives its 42 groups. -/
theorem bug_stuck_decode : decode bugQ = bugGQ :=
  decode_encode bug_stuck_gwf (by rw [bug_stuck_tot]; decide)

/-- Joining an emptied sibling to `bugQ` (either side) leaves `bugQ`'s groups as they are. -/
theorem bug_stuck_concat :
    concatGroups (decode []) (decode bugQ) = bugGQ ∧ concatGroups (decode bugQ) (decode []) = bugGQ := by
  rw [bug_stuck_decode]
  constructor
  · rw [decode_nil]; unfold bugGQ bugGroups; decide +kernel
  · rw [decode_nil]; rfl

/-- The search of `balanced_split` finds nothing when every single cut fails. -/
theorem searchSplit_none (gs : List Group) (total half : Nat) (h : ∀ at_, trySplit gs total at_ = none) :
    ∀ rem d, searchSplit gs total half rem d = none := by
  intro rem
  induction rem with
  | zero => intro d; simp [searchSplit]
  | succ rem ih =>
    intro d
    simp only [searchSplit]
    have h1 : (if d ≤ half then trySplit gs total (half - d) else none) = none := by
      split <;> simp [h]
    rw [h1]
    simp only [h, ih]

theorem bug_stuck_alone : bugGQ.any (fun g => decide (LEAF_BYTES < alone g)) = false := by
  unfold bugGQ bugGroups; decide +kernel

/-- **Stuck**: `balanced_split` finds no cut of the 42 tuples whose halves both fit (no string alone
    overruns the budget, yet every one of the 41 cuts leaves a half over 4096 bytes). -/
theorem bug_stuck_balancedSplit : balancedSplit bugGQ = none := by
  unfold balancedSplit
  rw [bug_stuck_alone]
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine searchSplit_none _ _ _ (fun at_ => ?_) _ _
  rw [bug_stuck_tot]
  by_cases h : 0 < at_ ∧ at_ < 42
  · obtain ⟨h1, h2⟩ := h
    have hc : at_ = 1 ∨ at_ = 2 ∨ at_ = 3 ∨ at_ = 4 ∨ at_ = 5 ∨ at_ = 6 ∨ at_ = 7 ∨ at_ = 8 ∨ at_ = 9 ∨ at_ = 10 ∨ at_ = 11 ∨ at_ = 12 ∨ at_ = 13 ∨ at_ = 14 ∨ at_ = 15 ∨ at_ = 16 ∨ at_ = 17 ∨ at_ = 18 ∨ at_ = 19 ∨ at_ = 20 ∨ at_ = 21 ∨ at_ = 22 ∨ at_ = 23 ∨ at_ = 24 ∨ at_ = 25 ∨ at_ = 26 ∨ at_ = 27 ∨ at_ = 28 ∨ at_ = 29 ∨ at_ = 30 ∨ at_ = 31 ∨ at_ = 32 ∨ at_ = 33 ∨ at_ = 34 ∨ at_ = 35 ∨ at_ = 36 ∨ at_ = 37 ∨ at_ = 38 ∨ at_ = 39 ∨ at_ = 40 ∨ at_ = 41 := by omega
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact bug_cut_1
    · exact bug_cut_2
    · exact bug_cut_3
    · exact bug_cut_4
    · exact bug_cut_5
    · exact bug_cut_6
    · exact bug_cut_7
    · exact bug_cut_8
    · exact bug_cut_9
    · exact bug_cut_10
    · exact bug_cut_11
    · exact bug_cut_12
    · exact bug_cut_13
    · exact bug_cut_14
    · exact bug_cut_15
    · exact bug_cut_16
    · exact bug_cut_17
    · exact bug_cut_18
    · exact bug_cut_19
    · exact bug_cut_20
    · exact bug_cut_21
    · exact bug_cut_22
    · exact bug_cut_23
    · exact bug_cut_24
    · exact bug_cut_25
    · exact bug_cut_26
    · exact bug_cut_27
    · exact bug_cut_28
    · exact bug_cut_29
    · exact bug_cut_30
    · exact bug_cut_31
    · exact bug_cut_32
    · exact bug_cut_33
    · exact bug_cut_34
    · exact bug_cut_35
    · exact bug_cut_36
    · exact bug_cut_37
    · exact bug_cut_38
    · exact bug_cut_39
    · exact bug_cut_40
    · exact bug_cut_41
  · simp [trySplit, h]

theorem bug_stuck_encode : encode bugGQ = bugQ := rfl

/-- The joined page is `bugQ` itself, which does not fit and has two or more tuples. -/
theorem bug_stuck_join : ¬ (fits bugQ = true ∨ count bugQ < 2) := by
  have h := bug_stuck_Q_shape
  rintro (h1 | h1)
  · rw [h.2.2.1] at h1; exact Bool.noConfusion h1
  · omega

/-- **`HC [] bugQ` fails**: pairing an emptied page with `bugQ` finds no fitting split. -/
theorem bug_stuck_not_HC_left : ¬ HC [] bugQ := by
  intro h
  apply h _ 
  · rw [bug_stuck_concat.1, bug_stuck_balancedSplit]
  · rw [bug_stuck_concat.1, bug_stuck_encode]; exact bug_stuck_join

/-- **`HC bugQ []` fails** (the other orientation). -/
theorem bug_stuck_not_HC_right : ¬ HC bugQ [] := by
  intro h
  apply h _
  · rw [bug_stuck_concat.2, bug_stuck_balancedSplit]
  · rw [bug_stuck_concat.2, bug_stuck_encode]; exact bug_stuck_join

/-- `Page::combine` of an emptied left sibling with `bugQ` keeps both pages: an EMPTY leaf stays. -/
theorem bug_stuck_combine_empty_left : combine [] bugQ = .two [] (minT bugQ) bugQ :=
  combine_empty_stuck bug_stuck_not_HC_left

/-- `combine` with its `let`s unfolded (for rewriting without evaluating the pages). -/
theorem combine_eq (a b : List Nat) : combine a b =
    (if fits (encode (concatGroups (decode a) (decode b))) = true ∨
        count (encode (concatGroups (decode a) (decode b))) < 2
     then PCombined.one (encode (concatGroups (decode a) (decode b)))
     else match balancedSplit (concatGroups (decode a) (decode b)) with
       | some (l, r) => PCombined.two (encode l) (minT (encode r)) (encode r)
       | none => PCombined.two a (minT b) b) := rfl

/-- `combine bugQ []`: the kept right page is the emptied one, and `right.min()` (`minT []`) is the
    Rust `expect("only an empty tree's root is an empty page")` panic. -/
theorem bug_stuck_combine_empty_right : combine bugQ [] = .two bugQ (minT []) [] := by
  rw [combine_eq, bug_stuck_concat.2, bug_stuck_encode, if_neg bug_stuck_join, bug_stuck_balancedSplit]

/-- **`Reg` fails of a page `remove` produces from a fitting page**: the hypothesis `RegT` of
    `StrTreeRemove` is not an invariant of the tree. -/
theorem bug_stuck_not_Reg : ¬ Reg bugQ := fun h => bug_stuck_not_HC_left h.1

end StrTree
