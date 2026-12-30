# graph_persist: saving a graph to RDB and loading it back, and constraint enforcement

This project proves that FalkorDB's RDB persistence gives back the graph it saved, and compares UNIQUE/MANDATORY constraint enforcement with C. It covers:

- **the v19 RDB codec**: property values, the deleted-id bitmaps, the attribute stores, the payload directory, the whole graph payload;
- **the multi-key layout**: a large graph is saved across several Redis keys (the graph's own key plus *virtual keys*), and Redis may load them back in any order;
- **`src/redis_type.rs`**: save, load, aux fields (UDF libraries), virtual-key names and their cleanup;
- **constraints**: how the UNIQUE key is built, and where Rust and C disagree.

`SAVE`/`BGSAVE`, restart, `DEBUG RELOAD`, `GRAPH.COPY`, replica full sync and moving an RDB between the Rust and C engines all depend on this. A bug here loses data or changes it silently on restart.

The full Lean↔Rust mapping is in the header of [`GraphPersist.lean`](GraphPersist.lean) and in the table at the top of each file. This README explains *what* is proven and *why it matters*.

## The questions this project answers

**1. Does loading a saved graph give back the same graph?**

Yes, for a graph saved in one key, **provided** the graph is well-formed (`WF`) and the sub-codecs obey their round-trip laws (the fields of `Codecs`: the header and schema codecs are proved in `redis_layer`; the GraphBLAS matrix and tensor serialisation is trusted, not linked to the Rust code here): `load_encode`. Decoding the payload that `encode_graph` writes gives exactly the arguments `Graph::restore` needs to rebuild that graph:

- node and edge counts and the deleted-id sets;
- both attribute stores;
- every matrix;
- the schema, indexes and constraints.

It holds under any destination key name, which is what `RENAME` and `GRAPH.COPY` need.

`WF` bounds the id spaces only by 2^64. Since #3643 the decoders' `check_header` refuses a header with more than `MAX_ID_BOUND` = 2^34 node ids (live plus deleted), or edge ids. So `load_encode` and `key_rt_ver` still describe the old decoders (`loadFromReader`, `rdbLoad`); the new ones (`loadFromReaderChecked`, `rdbLoadChecked`, `Persist/IdBound.lean`) satisfy them only for graphs within the cap (`load_encode_checked`, `key_rt_ver_checked`). `load_encode_fails_past_id_bound` and `key_rt_ver_fails_past_id_bound` show a well-formed graph with 2^34 + 1 nodes that the new code refuses on load (a deliberate limit; see Bugs found).

The leaves are proven separately:

- `decOne_encode`: every scalar property value comes back as itself, with the bytes after it untouched. That covers null, bool, int, float (bit for bit), string (an interned string is never empty: `string_pool::intern` leaves `""` unpooled, so it is written and read back as a plain string), point, datetime, date, time and duration;
- `roaring_roundtrip`: the deleted-id bitmap round-trips;
- `stripNul_nulTerm`: NUL-terminated strings round-trip.

**2. What if the RDB is cut short?**

The decoder notices instead of inventing data. `load_encode` also proves that cutting the payload at *any* word boundary makes the decoder ask for one more word, rather than returning a smaller graph (`truncated_payload_eof`, `empty_payload_eof`).

That is the decoder's own logic. Since #3643 the extra read on a `GRAPH.RESTORE` payload returns `Err` instead of calling `RedisModule_LoadStringBuffer(NULL)` (#2537; redis_layer `from_slice_past_end_err`).

**3. Does a graph split over several keys load correctly, whatever order Redis loads the keys in?**

Yes: `multi_load`. When a graph has more entities than `VKEY_MAX_ENTITY_COUNT`, `build_multi_key_payloads` spreads them over K ≥ 2 keys. On load:

- the keys can arrive in any order (any permutation of `0..K`), and each one reads back (`key_rt`);
- nothing is finalized before the last key arrives, and the last one finalizes the full graph (`run_keys`);
- the finalized graph equals the single-key restore of the same graph (`multi_acc`);
- the keys recorded as virtual keys are exactly the keys not named after the graph (`multi_meta`).

The layout itself is proven too:

- `multi_key_tiles`: every entity of every kind is in exactly one key, in order;
- `multi_key_bound`: no key holds more than `vkey_max` entities;
- `multi_key_all_placed`: the expected number of keys holds everything;
- `multi_key_matrices`: the matrices go on key 0 and only there.

**4. Does load ever bind a property to the wrong attribute?**

No. `decode_filter_sound`: on load, `decode_with_count` drops any attribute whose id is outside the attribute dictionary (`oob_id_dropped`) or whose value is `Null`, and keeps every good one (`good_attr_kept`).

**5. Does SAVE write exactly the right keys, and clean up after itself?**

Yes:

- `save_main`, `save_vkey`, `save_single`: SAVE writes the graph's own key plus K − 1 virtual keys holding slices `0..K`, with `key_count = K`; the virtual keys are created in the graph's own database (`in_db`, `createdKeys_spec`) and `vkey_map` is keyed by `(db, name)`;
- `save_same_name_two_dbs`, `load_same_name_two_dbs`, `two_dbs_same_name`: two graphs of one name in two databases are each saved, decoded and registered as themselves (#2782: keyed by name, they collided);
- `rdbSave_own_graph`: a registered graph's own key is written as a slice of that graph or whole, never as another graph (names are exact key bytes, #3424, so no two graphs share a `(db, name)`); `metaSave_rdbSave`: the two save callbacks write the same slice;
- `deleteVKeys_spec`: the virtual keys are deleted afterwards, each in its database; `deleteStaleGraphmeta_spec`, `deleteStaleVirtual_spec`: the stale-key sweeps visit every non-empty database (`for_each_db`, `forEachDb_spec`);
- `onPersistence_spec`: BGSAVE never splits a graph; `onPersistence_strip`: every persistence start strips the telemetry streams;
- `metaSave_stale`: virtual keys have the `graphmeta` type, and a leftover one writes nothing;
- `load_main_first`, `load_main_last`: whatever position the graph's own key has in the load order, the registered graph and the key's value end up as the same finished graph.

**6. Are virtual-key names unique?**

- **Yes, within a process.** `uuid_fields` keeps the clock in the first three fields and `seq × odd constant + c` in the last two. `counter_field_bijective` proves the last field is a bijection of `seq` modulo 2^48, and `uuid_counter_distinct` that two calls whose counters differ mod 2^48 never share a name, whatever the clock reads. `vkeyName_uuid_counter` lifts this to the full key names, and `names_vname_inj` discharges the `vname_inj` part of the naming assumption the SAVE theorems take (`VKeys.Names`).

**7. Do UNIQUE constraints agree with C?**

No; see [Bugs found](#bugs-found). Rust builds the UNIQUE key from `format!("{v:?}")`, which includes the value's *type*. C compares *values*. Under `UNIQUE NODE L (v)`:

```cypher
CREATE (:L {v: 1})
CREATE (:L {v: 1.0})   // Rust: accepted. C: unique constraint violation
```

The same happens for `0.0` vs `-0.0` and `1` vs `true`. The disagreement goes both ways (`disagreement_two_sided`): for duplicate lists, points, dates and vectors, Rust rejects and C accepts. MANDATORY constraints agree with C (`mandatory_agrees`).

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `load_encode` | Loading a single-key payload gives exactly the `Graph::restore` arguments of the saved graph, and every truncation is detected | `Persist/RoundTrip.lean` |
| `multi_load` | A graph saved across K ≥ 2 keys, loaded in any key order, finalizes once, at the last key, to the same graph | `Persist/MultiLoad3.lean` |
| `multi_load_db`, `two_dbs_same_name` | The same on the whole `DECODE_STATE` keyed by `(db, name)`: other graphs' keys, interleaved, do not touch it, even one of the same name in another database | `Persist/MultiDb.lean` |
| `multi_key_tiles`, `multi_key_bound`, `multi_key_all_placed`, `multi_key_matrices` | The multi-key layout puts each entity in exactly one key, in order, within the size limit, with matrices on key 0 only | `Persist/MultiKey.lean` |
| `decOne_encode` | Every scalar property value round-trips through the v19 codec | `Codec.lean` |
| `roaring_roundtrip`, `encoded_len_mult8` | The deleted-id bitmap round-trips; its encoding is 8 bytes per id | `Layout.lean` |
| `decode_filter_sound` | Load never binds an out-of-dictionary or `Null` attribute, and keeps every good one | `Layout.lean` |
| `rebuild_calls`, `rebuild_entity`, `rebuild_meta_first` | Indexes are replayed after load with the right fields, entity type and full-text options | `Persist/Indexes.lean` |
| `save_main`, `save_vkey`, `deleteVKeys_spec`, `onPersistence_spec` | SAVE writes the graph key plus K − 1 virtual keys and deletes them afterwards; BGSAVE never splits | `RedisType/VKeys.lean`, `RedisType/AuxData.lean` |
| `load_main_first`, `load_main_last` | Whatever the load order, the registered graph is the finished graph | `RedisType/Load.lean` |
| `inDb_spec`, `forEachDb_spec` | `in_db` runs its body with the db selected and restores the original; `for_each_db` visits every non-empty db | `RedisType/Db.lean` |
| `aux_roundtrip` | UDF libraries round-trip through the RDB aux fields | `RedisType/AuxData.lean` |
| `uuid_counter_distinct`, `counter_field_bijective` | Virtual-key names differ whenever their counters differ mod 2^48, whatever the clock | `RedisType/Uuid.lean` |
| `countCheck_in_bounds` | The deleted-id decoder's checks keep every 8-byte read in bounds, whatever `count` the payload claims | `Layout.lean` |
| `rust_C_unique_disagree`, `constraint_creation_diverges` | Rust's UNIQUE key and C's disagree; creating a constraint over violating data diverges | `Constraint.lean` |

### How `load_encode` is proved

1. **Model the stream.** An RDB payload is a sequence of tagged words (`Tok`: unsigned, signed, double, buffer), as `BufferedWriter`/`BufferedReader` write and read them. A decoder returns one of three outcomes (`Out`): a value and the rest of the stream, an error, or "ran out of words".
2. **Define round trip with truncation built in.** `RT d toks a` says: decoder `d` reads `toks ++ rest` as `a` and leaves `rest`, **and** on every strict prefix of `toks` it runs out of words rather than erring or returning something. `RT_bind` and `RT_seq` prove this composes: if each field round-trips, so does a sequence of fields. Proving it once for the combinators gives the truncation result for the whole graph for free.
3. **Prove the leaves.** Scalar values (`decV`), the deleted-id bitmap (`encRoar`/`decRoar`), the attribute-store spans (`encEnt`/`decEnt`), the payload directory and the index list each get an `RT` lemma.
4. **Fold the payloads.** The decoder accumulates payloads into locals before calling `Graph::restore`. `fold_char` describes the result after *any* list of payloads by which ids and matrices it carries, not by order. That is what lets `multi_load` accept keys in any order.
5. **Hypotheses.** The header and schema codecs, and the GraphBLAS matrix and tensor codecs, enter as the laws of `Codecs`, not as axioms. The header and schema laws are proven in [`../redis_layer`](../redis_layer) (`decH_encH`, `decSchema_encSchema`), but the projects are not linked. The GraphBLAS ones are trusted FFI.

## Bugs found

All confirmed against live Rust and C servers (see [`../FINDINGS.md`](../FINDINGS.md)). The Rust repro tests are in `graph/tests/lean_graph_persist.rs`, which is not committed because some of its tests fail on purpose.

| # | Theorem (counterexample) | What it means | Status |
|---|---|---|---|
| 1 | `rust_C_unique_disagree`, `disagreement_two_sided` | The UNIQUE key is type-tagged (`format!("{v:?}")` in `build_composite_key`). `{v:1}` and `{v:1.0}`, `{v:0.0}` and `{v:-0.0}`, `{v:1}` and `{v:true}` are all admitted (C rejects); duplicate lists, points, dates and vectors are rejected (C admits). Same through `SET` and on edges | **Open** (#2774) |
| 2 | `constraint_creation_diverges` | A consequence of 1: creating a UNIQUE constraint over data that already violates it under C's rules reports OPERATIONAL (C: FAILED) | **Open** |
| 6 | `load_encode_fails_past_id_bound`, `key_rt_ver_fails_past_id_bound` | `check_header` (#3643) refuses a graph with more than 2^34 node ids (or edge ids) on load: `GRAPH.COPY`, `GRAPH.RESTORE` of its `DUMP` and an RDB reload of such a graph fail with "node counts … are out of range (limit 17179869184)". Deliberate ("beyond any graph that fits in memory"); model only | **Open**, by design, not reproduced |

Recorded but not bugs:

- After reload, Rust reuses deleted ids in ascending order and C in LIFO order. Id choice is not a documented contract.
- C crashes on `CREATE (:L {v:0.0/0.0})` under a UNIQUE constraint; Rust does not. A C bug.
- Live round trips (`DEBUG RELOAD`, SAVE and restart, Rust→C and C→Rust, each with `VKEY_MAX_ENTITY_COUNT` 2 and 3) gave identical graph dumps. The one difference before and after reload, FAILED constraints disappearing, is identical in C.

## Files

| File | What's in it |
|---|---|
| `GraphPersist.lean` | Root: imports and a short header |
| `Codec.lean` | The v19 value codec over tagged words; `decOne_encode`, `stripNul_nulTerm`, `tags_distinct` |
| `Layout.lean` | The first model of the multi-key entity split (`chunkType_covers`), the deleted-id bitmap, the load-side attribute filter |
| `Constraint.lean` | The UNIQUE key in Rust and C, constraint creation, enforcement cost, MANDATORY |
| `Persist.lean` | Imports the `Persist/` modules; its header describes the encoder/decoder model |
| `Persist/Reader.lean` | Reader outcomes `Out`, the round-trip law `RT` and its combinators, words and scalar values |
| `Persist/Store.lean` | Deleted-id bitmaps and attribute-store spans |
| `Persist/Payload.lean` | The payload directory, the graph `G`, the sub-codec laws `Codecs`, `encodeGraph`, `loadFromReader` |
| `Persist/RoundTrip.lean` | `load_encode` and the truncation results |
| `Persist/Fold.lean` | Folding payloads in any order (`fold_char`) |
| `Persist/MultiKey.lean` | `build_multi_key_payloads` loop for loop; the layout theorems |
| `Persist/KeyRT.lean` | One key of a multi-key graph reads back its slices (`key_rt`) |
| `Persist/Pending.lean` | The `DECODE_STATE` machine for one multi-key graph (`run_keys`) |
| `Persist/MultiLoad.lean`, `MultiLoad2.lean`, `MultiLoad3.lean` | The parts of `multi_load` |
| `Persist/MultiDb.lean` | `DECODE_STATE` keyed by `(db, graph name)` (`multi_load_db`) |
| `Persist/Indexes.lean` | `rebuild_indexes` |
| `Persist/IdBound.lean` | `check_header`'s 2^34 cap: the checked decoders, `load_encode_checked`, `key_rt_ver_checked` and the counterexamples |
| `RedisType.lean` | Imports the `RedisType/` modules |
| `RedisType/AuxData.lean` | Aux fields (UDF libraries), persistence events, the fork hook, `graphmeta` stubs |
| `RedisType/Uuid.lean` | `uuid_v4` and virtual-key names |
| `RedisType/Db.lean` | `io_db`, `in_db`, `for_each_db`, `RestoreDb` |
| `RedisType/VKeys.lean` | Virtual keys on save (`create_virtual_keys`, `create_graph_virtual_keys`), `graph_rdb_save`, `save_key_slice` |
| `RedisType/Sweep.lean` | `scan_keys_by_type` and the stale-key sweeps |
| `RedisType/Load.lean` | `graph_rdb_load`, placeholders, `finalize_pending_graphs`, `CACHE_SIZE` on load |
| `Pinned.lean` | Facts mutation testing found no other theorem checked |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

The project has no Lake dependencies.

## Coverage

The project has 82 coverage rows: `redis_type.rs` (31), `graphblas/serialization.rs` (21), the decoder (17, with `validate.rs`), the encoder (7), `graph.rs` (4), `graph_core.rs` (2, the `RestoreDb` guard).

| Bucket | Rows |
|---|---|
| PROVEN | 62 |
| CONDITIONAL | 0 |
| AXIOMATISED | 10 |
| NOT COVERED | 10 |

- **AXIOMATISED:** the eight `BufferedWriter`/`BufferedReader` word methods (`write_unsigned` … `read_buffer`), taken as inverse to each other; `io_db` (`RedisModule_GetDbIdFromIO`); `delete_key` (Redis module API; `key_holds_graph` is PROVEN in redis_layer, `Telemetry.keyHolds`).
- **Not rows of this ledger:** the `MvccGraph` functions (`new`, `from_graph`, `read`, `fork`, `commit`, `is_stale`, `prepare`, `publish`, `drop`) are PROVEN rows of [`../versioned_matrix`](../versioned_matrix); this project's `Mvcc.lean` models the load-publish and fork-commit entry points sequentially, which excludes races between writers; those are covered by [`../search_concurrency`](../search_concurrency). `bash proofs/coverage.sh` counts each function once, in its best bucket.

## What the model does not cover

- **GraphBLAS matrix and tensor (de)serialisation** and RediSearch index creation are trusted (hypotheses or AXIOMATISED).
- **List and vector property values** are checked by evaluating round trips on nested samples (`#guard_msgs`), not proven; the decoder proof (`decV`) covers scalars. The model's `Val.decode` refuses array nesting beyond `MAX_VALUE_NESTING` = 4096 and reads a vector as one BYTES word (`dim as u32`, then the f32 components, little-endian; the buffer must be exactly `4 + 4 * dim` bytes), pinned by `#guard`s and `encode_vector_one_bytes_word`. The nesting cap is proven in `value_math` (`stored_roundtrip`).
- **Floats** are bit patterns; no IEEE reasoning is needed or done.
- **`MvccGraph` concurrency** is not modelled.
- **Hostile or malformed RDB payloads** beyond truncation were not attempted.
- **Header and schema codecs** are hypotheses here, proven in `redis_layer`.
- **The UNIQUE enforcement path** (index lookup) is modelled in `pending_commit`, not here.

## Build and check

```bash
(cd proofs/graph_persist && lake build)    # this project
bash proofs/lean_ci.sh graph_persist     # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                  # repo-wide coverage report
```

**When you change `src/serializers/encoder/mod.rs`, `src/serializers/decoder/mod.rs`, `src/redis_type.rs`, `graphblas/serialization.rs`, `AttributeStore::encode_with_range`/`decode_with_count`, the value codec in `value.rs`, or `build_composite_key`:**

1. Find the function's `-- RUST` comment in the Lean files.
2. Update its Lean model to match.
3. Re-run the build.

A new field in the payload needs an `RT` lemma for it; `load_encode` will not build until it has one. If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR.
