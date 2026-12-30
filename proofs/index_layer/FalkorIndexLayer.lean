/-
# index_layer

The index layer: `graph/src/index/mod.rs`, `indexer.rs`, `falkordb/` and the RediSearch bridge.
Key and TAG encoding, query building, index-scan exactness against a full scan, index
maintenance, document add/delete guards, the checked-scan predicate (`IndexQuery::holds`), tickets, field metadata and the COW B+-tree page formats.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import FalkorIndexLayer.Model
import FalkorIndexLayer.Proofs
import FalkorIndexLayer.Temporal
import FalkorIndexLayer.Strings
import FalkorIndexLayer.Maintenance
import FalkorIndexLayer.Bugs
import FalkorIndexLayer.Meta
import FalkorIndexLayer.IndexM
import FalkorIndexLayer.SetVector
import FalkorIndexLayer.IndexerM
import FalkorIndexLayer.Iter
import FalkorIndexLayer.IndexGaps
import FalkorIndexLayer.Documents
import FalkorIndexLayer.Holds
import FalkorIndexLayer.EdgeResync
import FalkorIndexLayer.LeafBytes
import FalkorIndexLayer.LeafMerge
import FalkorIndexLayer.LeafAos
import FalkorIndexLayer.LeafCompact
import FalkorIndexLayer.LeafIndexed
import FalkorIndexLayer.LeafIndexedOps
import FalkorIndexLayer.LeafIndexedMerge
import FalkorIndexLayer.LeafDispatch
import FalkorIndexLayer.LeafBlockCopy
import FalkorIndexLayer.LeafBlockCopy2
import FalkorIndexLayer.LeafOps
import FalkorIndexLayer.LeafTree
import FalkorIndexLayer.LeafAosD
import FalkorIndexLayer.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/index/falkordb/data_structures/cow_btree/leaf/mod.rs `<Leaf<LEAF_MAX, DOC_BYTES> as Page>::insert` [PROVEN] <Leaf as Page>::insert = Leaf::insert, Split -> one right page: cow_btree leafInsert_spec, insertOneR_eq, insertOneR_spec (Page.lean)
-- RUST graph/src/index/falkordb/data_structures/cow_btree/leaf/mod.rs `<Leaf<LEAF_MAX, DOC_BYTES> as Page>::remove` [PROVEN] <Leaf as Page>::remove = Leaf::remove: cow_btree leafRemove_spec
-- RUST graph/src/index/falkordb/data_structures/cow_btree/leaf/mod.rs `<Leaf<LEAF_MAX, DOC_BYTES> as Page>::heap_bytes` [PROVEN] <Leaf as Page>::heap_bytes = raw().len(): cow_btree heapBytes_eq, heapBytes_aos
-- RUST graph/src/index/falkordb/data_structures/cow_btree/leaf/mod.rs `<Leaf<LEAF_MAX, DOC_BYTES> as Page>::combine` [PROVEN] <Leaf as Page>::combine (aos_combine or rebuild, split at count/2): cow_btree combine_spec, combine_good, combine_two_moves (Page.lean, MergeEscape.lean)
