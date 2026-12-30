/-!
# What a graph write stages for the vector indexes: coverage rows

The rows of the functions that `graph/src/index/falkordb/graph_writes.rs` and `pending_writes.rs`
have for vector indexes (#4323). There is no model: #4323 makes no Lean claim. The write functions
that call them are modelled in proofs/native_index, for a graph without vector indexes. The tests
named here are in `graph/src/graph/graph/falkordb_index_tests.rs`, in its module `staged_vectors`,
unless their row says otherwise.
-/

-- RUST graph/src/index/falkordb/graph_writes.rs `same_vector` [NOT COVERED] a comparison of f32 bits, and `false` without the `vector-index` feature; tested by set_unchanged_vector, replica and set_back_in_a_later_commit
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::vector_changed` [NOT COVERED] an insert into one index's set of ids, and into or out of the set of those that have its label; tested by vector_changes_collect_until_cleared (pending_writes.rs), and what a write makes of the label by random_writes_and_jobs_leave_exactly_what_the_index_must_hold and creating_a_node_does_not_read_the_label_matrix
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::out_of_vector_indexes` [NOT COVERED] a node that loses a label comes out of the label's vector indexes, whatever its attributes hold: an effects buffer has the update before the label's removal; tested by remove_label, replica, a_replica_takes_a_node_out_of_every_index_on_a_label_it_loses and, for a replica of every write, random_writes_and_jobs_leave_exactly_what_the_index_must_hold
-- RUST graph/src/index/falkordb/pending_writes.rs `IndexChanges::push_vector` [NOT COVERED] which values and indexes stage an entity; tested by set_vector, and through every write path by the other tests of the module
