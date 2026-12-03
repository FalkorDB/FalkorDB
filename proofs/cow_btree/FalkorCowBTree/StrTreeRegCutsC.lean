import FalkorCowBTree.StrTreeRegData

/-!
# Cuts 15..26 of the 42 tuples of the stuck page `bugQ` (see `StrTreeReg`)

In each cut one half encodes to more than `LEAF_BYTES = 4096` bytes, so `trySplit` fails.
-/

namespace StrTree
open StrLeaf

theorem bug_cut_15 : trySplit bugGQ 42 15 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_16 : trySplit bugGQ 42 16 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_17 : trySplit bugGQ 42 17 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_18 : trySplit bugGQ 42 18 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_19 : trySplit bugGQ 42 19 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_20 : trySplit bugGQ 42 20 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_21 : trySplit bugGQ 42 21 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_22 : trySplit bugGQ 42 22 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_23 : trySplit bugGQ 42 23 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_24 : trySplit bugGQ 42 24 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_25 : trySplit bugGQ 42 25 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_26 : trySplit bugGQ 42 26 = none := by
  unfold bugGQ bugGroups; decide +kernel

end StrTree
