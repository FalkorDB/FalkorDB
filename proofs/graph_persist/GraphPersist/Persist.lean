import GraphPersist.Persist.RoundTrip
import GraphPersist.Persist.MultiLoad3
import GraphPersist.Persist.Indexes
import GraphPersist.Persist.IdBound
/-!

# `src/serializers/{encoder,decoder}/mod.rs`: `decode ∘ encode = id` on the graph state

Source: origin/main `3fec7d7c9`.

The v19 payload of one graph is a sequence of tagged words (`Tok`, from `Codec`): header,
schema, payload directory, then each payload. This file models the encoder
(`encode_graph`, `build_payloads`, `build_multi_key_payloads`) and the three decoders
(`rdb_load_graph`, `load_graph_from_reader` behind `pipe_load_graph`/`vec_load_graph`,
`decode_payloads_into_pending` + `finalize_pending_graph`) and proves, compositionally:

* `RT d toks a` — decoder `d` reads `toks ++ r` back as `a` leaving `r`, **and** on every
  strict prefix of `toks` it runs out of words (`Out.eof`) rather than erring or
  succeeding. `RT_bind` / `RT_rep` compose it, so the whole-graph theorem `load_encode`
  gives both halves at once.
* `load_encode` — `load_graph_from_reader(encode_graph(G))` returns exactly the arguments
  `Graph::restore` is built from for `G` (counts, deleted-id sets, node/edge attribute
  stores, label matrices, relation tensors, adjacency and label matrices, the schema's
  labels/types/attribute dictionary, indexes and constraints).
* `truncated_payload_eof` — every truncated payload (cut at a word boundary) makes the
  decoder ask for one more word. On `vec_load_graph` that read is `BufferedReader::
  from_slice`'s `load_chunk`, which returns `Err` since #3643 (redis_layer
  `from_slice_past_end_err`; it was `RedisModule_LoadStringBuffer(NULL)`, #2537).
* `load_encode_checked` / `load_encode_fails_past_id_bound` (`IdBound.lean`) — `check_header`'s
  2^34 id cap (#3643): `load_encode` holds below it and fails past it.
* `multi_key_tiles` / `multi_key_bound` / `multi_key_matrices` — `build_multi_key_payloads`
  splits each entity kind into consecutive slices that tile `[0, total)` in order, no key
  holds more than `vkey_max` entities, key 0 holds every matrix.
* `multi_load` (`MultiLoad3.lean`) — the multi-key decode accumulates the same pending graph whatever
  order Redis hands the keys over in, and that graph is the single-key one.
* `rebuild_calls`, `rebuild_entity`, `rebuild_meta_first` (`Indexes.lean`) — one
  `create_index_sync` per (attribute, field) in `field_order`, language/stopwords carried
  by the first full-text field only. Since #3680 consecutive fields (in `field_order`, each attribute's fields in order) of the same index type with equal options, none a vector field, on distinct attributes, and not the full-text field that carries the label's language or stopwords (it is created alone) share one call:
  `rebuildB_expand` (the batches expand to exactly those calls), `exec_retry`.

Sub-codecs proved elsewhere enter as the fields of `Codecs` (laws, not axioms): header and
schema (`redis_layer` `decH_encH`, `decSchema_encSchema`), GraphBLAS matrix/tensor
(AXIOMATISED GraphBLAS serialisation). Scalar values (`Val.isScalar`, `Codec.lean`) use
`Codec.Val` with the `Out`-style reader `decV` of `Persist.Reader`, whose round trip is
`decV_rt` (hypothesis `v.isScalar = true`); list and vector values are not scalar and are
outside that theorem.
-/
