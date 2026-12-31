import FalkorNativeIndex.Float
import FalkorNativeIndex.IntF
import FalkorNativeIndex.Value
import FalkorNativeIndex.Agree
import FalkorNativeIndex.Tree
import FalkorNativeIndex.Contract
import FalkorNativeIndex.Numeric
import FalkorNativeIndex.Index
import FalkorNativeIndex.Query
import FalkorNativeIndex.Pending
import FalkorNativeIndex.Writes
import FalkorNativeIndex.Build
import FalkorNativeIndex.Ddl
import FalkorNativeIndex.Scan
import FalkorNativeIndex.Unique
import FalkorNativeIndex.UniqueCheck
import FalkorNativeIndex.Decline
import FalkorNativeIndex.Batch
import FalkorNativeIndex.Rebase
import FalkorNativeIndex.Cch
import FalkorNativeIndex.Memory
import FalkorNativeIndex.Rows
import FalkorNativeIndex.Bridge
import FalkorNativeIndex.Online
import FalkorNativeIndex.CchOrder
import FalkorNativeIndex.CchTopo
import FalkorNativeIndex.CchMetric
import FalkorNativeIndex.CchPaths
import FalkorNativeIndex.CchSearch
import FalkorNativeIndex.CchRoute
import FalkorNativeIndex.CchSmall
import FalkorNativeIndex.CchSeq
import FalkorNativeIndex.Tag
import FalkorNativeIndex.TagSel
import FalkorNativeIndex.RangeKinds
import FalkorNativeIndex.DistinctDisjoint
import FalkorNativeIndex.Indexed
import FalkorNativeIndex.StrSel
import FalkorNativeIndex.KeySetOr
import FalkorNativeIndex.Disj
import FalkorNativeIndex.OfFull
import FalkorNativeIndex.Geo
import FalkorNativeIndex.TagIndex
import FalkorNativeIndex.Labels
import FalkorNativeIndex.Staging
import FalkorNativeIndex.ScanNew
import FalkorNativeIndex.Scope
import FalkorNativeIndex.Pinned

/-
# `native_index`: the FalkorDB native numeric index (`graph/src/index/falkordb/**`)

Models the f64/i64 key encoding, the numeric index (scalar and array trees), build state and indexer batches,
write staging, scans, DDL/MVCC, memory usage and the CCH path index. Index scan = label scan + filter.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/index/falkordb/online_build.rs `start` [PROVEN] static BUILDER init + Builder::start: the pool is the interleaving parameter (see Builder::start)
-- RUST graph/src/index/falkordb/versioned.rs `<BatchError as From<WriteError>>::from` [NOT COVERED] keeps `NotWanted` apart from a vector index's other errors; tested by a_vector_batch_nobody_wants_publishes_nothing and a_vector_batch_that_cannot_be_made_ends_the_build
