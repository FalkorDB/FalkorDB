import FalkorCowBTree.StrTreeRegData

/-!
# Cuts 27..41 of the 42 tuples of the stuck page `bugQ` (see `StrTreeReg`)

In each cut one half encodes to more than `LEAF_BYTES = 4096` bytes, so `trySplit` fails.
-/

namespace StrTree
open StrLeaf

theorem bug_cut_27 : trySplit bugGQ 42 27 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_28 : trySplit bugGQ 42 28 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_29 : trySplit bugGQ 42 29 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_30 : trySplit bugGQ 42 30 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_31 : trySplit bugGQ 42 31 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_32 : trySplit bugGQ 42 32 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_33 : trySplit bugGQ 42 33 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_34 : trySplit bugGQ 42 34 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_35 : trySplit bugGQ 42 35 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_36 : trySplit bugGQ 42 36 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_37 : trySplit bugGQ 42 37 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_38 : trySplit bugGQ 42 38 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_39 : trySplit bugGQ 42 39 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_40 : trySplit bugGQ 42 40 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_41 : trySplit bugGQ 42 41 = none := by
  unfold bugGQ bugGroups; decide +kernel

end StrTree
