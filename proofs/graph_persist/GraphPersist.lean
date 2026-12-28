/-
# graph_persist: RDB save/load round-trip and constraint enforcement

Lean model of FalkorDB-rs persistence (v19/v20 RDB codec, multi-key virtual-key layout, deleted-id
bitmap, attribute-id filter, `redis_type.rs` save/load) and of UNIQUE/MANDATORY constraint
enforcement (`graph/src/graph/serializers/`, `src/redis_type.rs`, `graph.rs`, `pending.rs`).
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import GraphPersist.Codec
import GraphPersist.Constraint
import GraphPersist.Layout
import GraphPersist.Traits
import GraphPersist.Mvcc
import GraphPersist.Persist
import GraphPersist.RedisType
import GraphPersist.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST src/redis_type.rs `delete_key` [AXIOMATISED] Redis module API DeleteKey
-- RUST graph/src/graph/graphblas/serialization.rs `Reader::remaining` [NOT COVERED] (#3643): Reader trait default: bytes left unknown (None); slice readers override it (redis_layer BufferedReader::remaining, StreamReader::remaining); only feeds check_count_fits and capacity_to_reserve/vec_for_entries, modelled as an Option (value_math NestingGuard.Rem.left, countFits)
-- RUST src/serializers/decoder/validate.rs `check_directory` [NOT COVERED] (#3643): count check against the header or the bytes left; refuses only payloads that disagree with their own header (encoder output passes), not modelled
-- RUST src/serializers/decoder/validate.rs `label_matrix_count` [NOT COVERED] (#3643): count check against the header or the bytes left; refuses only payloads that disagree with their own header (encoder output passes), not modelled
-- RUST src/serializers/decoder/validate.rs `tensor_count` [NOT COVERED] (#3643): count check against the header or the bytes left; refuses only payloads that disagree with their own header (encoder output passes), not modelled
-- RUST src/serializers/decoder/validate.rs `check_deleted` [NOT COVERED] (#3643): count check against the header or the bytes left; refuses only payloads that disagree with their own header (encoder output passes), not modelled
-- RUST src/serializers/decoder/validate.rs `check_assembled` [NOT COVERED] (#3643): count check against the header or the bytes left; refuses only payloads that disagree with their own header (encoder output passes; #4341 adds label_count = node_labels.len(), the header writes label_matrices().len()), not modelled
-- RUST src/serializers/decoder/validate.rs `check_constraints` [NOT COVERED] (#4341): refuses only a schema that lists a constraint twice or a UNIQUE one without a range index on each of its attributes; constraints the engine creates pass (creation requires the supporting index, drop_index refuses "Index supports constraint"), not modelled
