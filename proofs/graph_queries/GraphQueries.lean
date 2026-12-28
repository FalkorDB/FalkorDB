/-
# graph_queries: `graph/src/graph/graph.rs` and `constraint.rs` against an abstract property graph

Models the graph's counters, tables, matrices, id batches, deletes, labels, index glue and constraints as logical sets.
`AdjInv.lean` proves `AdjExact` (what `first_node_with_relationships` relies on) holds for every graph the mutators build.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import GraphQueries.Basic
import GraphQueries.Schema
import GraphQueries.Attrs
import GraphQueries.IdContract
import GraphQueries.Ids
import GraphQueries.Queries
import GraphQueries.Delete
import GraphQueries.Labels
import GraphQueries.Index
import GraphQueries.Constraints
import GraphQueries.Accessors
import GraphQueries.FirstRel
import GraphQueries.IdRust
import GraphQueries.IdRustUse
import GraphQueries.SchemaHash
import GraphQueries.AdjInv
import GraphQueries.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/graph.rs `<usize as From<LabelId>>::from` [PROVEN] Accessors newtype identity (LabelId.0)
-- RUST graph/src/graph/graph.rs `<usize as From<TypeId>>::from` [PROVEN] Accessors newtype identity (TypeId.0)
-- RUST graph/src/graph/graph.rs `Graph::flush_for_bulk` [AXIOMATISED] GraphBLAS fold_latched; logical content unchanged (proofs/versioned_matrix fold theorems)
-- RUST graph/src/graph/graph.rs `Graph::fold_oversized_deltas` [AXIOMATISED] GraphBLAS fold_oversized + GrB_wait; logical content unchanged (proofs/versioned_matrix)
-- RUST graph/src/graph/graph.rs `Graph::wait_all` [AXIOMATISED] GrB_Matrix_wait on every matrix (pthread_atfork)
-- RUST graph/src/graph/graph.rs `Graph::index_locks` [AXIOMATISED] clones of the indexers' parking_lot mutexes
-- RUST graph/src/graph/graph.rs `Graph::is_indexed` [AXIOMATISED] RediSearch Indexer::is_label_indexed delegation for Fulltext and Vector (a Range lookup is the native column's is_ready, #3585, #3751: proofs/native_index)
-- RUST graph/src/graph/graph.rs `Graph::is_edge_indexed` [AXIOMATISED] RediSearch Indexer::is_label_indexed delegation for Fulltext and Vector (a Range lookup is the native column's is_ready, #3585, #3751: proofs/native_index)
-- RUST graph/src/graph/graph.rs `Graph::fulltext_query_nodes` [AXIOMATISED] RediSearch fulltext_query delegation
-- RUST graph/src/graph/graph.rs `Graph::fulltext_query_edges` [AXIOMATISED] RediSearch fulltext_query_edges delegation
-- RUST graph/src/graph/graph.rs `Graph::cancel_indexing` [AXIOMATISED] RediSearch Indexer::cancel (atomic flag)
-- RUST graph/src/graph/graph.rs `Graph::set_indexer_graph` [AXIOMATISED] Indexer::set_graph (mutex-guarded Arc publish)
-- RUST graph/src/graph/graph.rs `Graph::name` [PROVEN] Accessors (field projection; newVersion_spec keeps it)
