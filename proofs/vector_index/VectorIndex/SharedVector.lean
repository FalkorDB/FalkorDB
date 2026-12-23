/-!
# `SharedVector`: coverage rows

`graph/src/graph/shared_vector.rs` keeps a vecf32 value's floats in one allocation, a
64-byte header and then the floats, shared by count. What its functions do is raw memory:
the allocation, its holder count and its bytes. The model does not cover them; the Rust
unit tests check them, and each row names its test.
-/

-- RUST graph/src/graph/shared_vector.rs `SharedVector::new` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `SharedVector::try_from_fn` [NOT COVERED] allocation and in-place writes are outside the model; tested by a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/shared_vector.rs `SharedVector::with_norm` [NOT COVERED] the header write is raw memory and the norm f32 arithmetic, outside the model; tested by a_vector_keeps_the_search_k
-- RUST graph/src/graph/shared_vector.rs `SharedVector::squared_norm` [NOT COVERED] the header read is raw memory, outside the model; tested by a_vector_keeps_the_search_kernels_squared_norm
-- RUST graph/src/graph/shared_vector.rs `SharedVector::allocate` [NOT COVERED] raw allocation and header write are outside the model; tested through new and try_from_fn by a_shared_vector_is_one_cache_line_aligned_allocation and a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/shared_vector.rs `SharedVector::layout` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `SharedVector::allocation_bytes` [NOT COVERED] bytes are outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and a_vector_counts_its_whole_allocation_whoever_else_holds_it
-- RUST graph/src/graph/shared_vector.rs `SharedVector::header` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `SharedVector::len` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `SharedVector::as_ptr` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `SharedVector::as_slice` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `<SharedVector as Debug>::fmt` [NOT COVERED] formatting is outside the model; tested by a_vector_prints_as_its_floats
-- RUST graph/src/graph/shared_vector.rs `<SharedVector as Clone>::clone` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `<SharedVector as Drop>::drop` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
-- RUST graph/src/graph/shared_vector.rs `<SharedVector as Deref>::deref` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation
