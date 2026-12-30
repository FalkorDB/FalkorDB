import FalkorCowBTree.Model
import FalkorCowBTree.Basic
import FalkorCowBTree.Invariant
import FalkorCowBTree.Leaf
import FalkorCowBTree.Insert
import FalkorCowBTree.Remove
import FalkorCowBTree.Cursor
import FalkorCowBTree.Snapshot
import FalkorCowBTree.Batch
import FalkorCowBTree.BatchWF
import FalkorCowBTree.Lookup
import FalkorCowBTree.Extract
import FalkorCowBTree.BatchAssert
import FalkorCowBTree.InsertBatchWF
import FalkorCowBTree.Assert
import FalkorCowBTree.Page
import FalkorCowBTree.MergeEscape
import FalkorCowBTree.ApiAssert
import FalkorCowBTree.StrLeafVarint
import FalkorCowBTree.StrLeafFormat
import FalkorCowBTree.StrLeafWriter
import FalkorCowBTree.StrLeafMerge
import FalkorCowBTree.StrLeafPacker
import FalkorCowBTree.StrLeafPage
import FalkorCowBTree.StrLeafRestart
import FalkorCowBTree.StrLeafCursor
import FalkorCowBTree.StrLeafValid
import FalkorCowBTree.StrTreeRemoveBatch
import FalkorCowBTree.StrTreeRemove
import FalkorCowBTree.StrTreeBatch
import FalkorCowBTree.StrTreeLeafOK
import FalkorCowBTree.StrTreeInv
import FalkorCowBTree.StrTreeModel
import FalkorCowBTree.StrTreeFan2
import FalkorCowBTree.StrTreeReach
import FalkorCowBTree.StrTreeReachCursor
import FalkorCowBTree.StrTreeFuel
import FalkorCowBTree.Pinned

/-!
# `cow_btree`: Lean 4 model and proofs

Models `graph/src/index/falkordb/data_structures/cow_btree/{mod,node,cursor}.rs` and the list-level
behaviour of `leaf/mod.rs` (leaf byte encodings are in `proofs/index_layer`), and the string tree's page
format, merge, packer, page trait and cursor (`str_leaf.rs`, `str_cursor.rs`, `page.rs`: `StrLeaf*.lean`), the string tree over it (`StrTree*.lean`: every write preserves the tree invariant; `Reach`/`reach_twf` close it, so the cursor and page-op theorems hold with no premise), and proves that every
tree the API can build is well-formed and that insert, remove, batch ops, cursors and lookups
match their sorted-set specs.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
