use crate::{
    config::CONFIGURATION_CACHE_SIZE,
    divergence_guard,
    graph_core::{ThreadedGraph, register_graph, up_to_nul},
    graph_registry::KeyName,
    redis_type::{GRAPH_TYPE, wrong_type_compat},
    serializers,
};
use graph::graph::mvcc_graph::MvccGraph;
use parking_lot::RwLock;
use std::sync::Arc;
use valkey_module::{
    Context, KeyType, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue,
};

pub fn graph_restore(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    if args.len() != 3 {
        return Err(ValkeyError::WrongArity);
    }

    let mut args = args.into_iter().skip(1);
    let dest_key_name = args.next_arg()?;
    let data_arg = args.next_arg()?;

    let dest_name = std::str::from_utf8(dest_key_name.as_slice())
        .map_err(|_| ValkeyError::Str("ERR destination key is not valid UTF-8"))?;

    // The destination *key* is the full bytes the command named, both for the existence
    // check and for the write — C opens `argv[1]` twice and never rebuilds the key from
    // the name. Only the graph's own *name* is truncated: C takes it from the payload
    // header, which `GRAPH.COPY` wrote as a C string.
    let graph_name = up_to_nul(dest_name);

    // Verify dest key does not already exist.
    let dest_key = ctx.open_key_writable(&dest_key_name)?;
    if dest_key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?
        .is_some()
    {
        return Err(ValkeyError::Str("restore graph failed, key already exists"));
    }
    if dest_key.key_type() != KeyType::Empty {
        return Err(ValkeyError::Str("restore graph failed, key already exists"));
    }

    let cache_size = *CONFIGURATION_CACHE_SIZE.lock(ctx) as usize;

    let data = data_arg.as_slice();
    let new_graph = match serializers::decoder::vec_load_graph(data, cache_size, graph_name) {
        Ok(graph) => graph,
        Err(e) => {
            // The master made this copy before it replicated the command, so a replica that
            // cannot decode it ends up without the key, and Redis does not break the link over
            // a module command's error reply. `on_failure` forces a full resync when the
            // command was replicated or replayed, and does nothing for a client request, which
            // only gets the error. The payload is not logged: its description is for effects.
            divergence_guard::on_failure(ctx, dest_name, "GRAPH.RESTORE", &e, None);
            return Err(ValkeyError::String(e));
        }
    };

    // Wrap the decoded graph and set on dest key.
    let mvcc = MvccGraph::from_graph(new_graph);
    let graph_arc = mvcc.read();
    graph_arc.set_indexer_graph(graph_arc.clone());
    let tg = ThreadedGraph::from_mvcc(mvcc);
    let boxed = Arc::new(RwLock::new(tg));

    dest_key
        .set_value(&GRAPH_TYPE, boxed.clone())
        .map_err(wrong_type_compat)?;
    // Registered under the key it was written to — see `graph_core::register_graph`.
    register_graph(ctx, KeyName::new(dest_name.as_bytes()), boxed);

    // Replicate verbatim so sub-replicas also receive GRAPH.RESTORE.
    ctx.replicate_verbatim();

    Ok(ValkeyValue::SimpleStringStatic("OK"))
}
