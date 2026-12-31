//! `GRAPH.COPY src dest`: store a copy of a graph at an empty key.
//!
//! The main thread only checks the two keys and takes the source's published version. A worker
//! encodes that version, decodes the copy from the bytes, and holds the GIL again just to create
//! the copy's indexes and to store it, so the server answers other clients meanwhile.
//!
//! No fork is needed to keep the source still, as it is in C: a published version never changes,
//! and writers go on in versions of their own. The copy is the source as it was when the command
//! was received.

use crate::{
    commands::EMPTY_KEY_ERR,
    config::CONFIGURATION_CACHE_SIZE,
    dispatch::must_run_inline,
    graph_core::{BlockedClient, ThreadedGraph, bytes_up_to_nul, ffi, register_graph},
    graph_registry::KeyName,
    query_session::{WriteFacts, hold_gil, reauthorize_write},
    redis_type::{GRAPH_TYPE, wrong_type_compat},
    serializers::{decoder::vec_load_graph, encoder::vec_save_graph},
};
use graph::graph::{graph::Graph, mvcc_graph::MvccGraph};
use graph::threadpool::spawn;
use parking_lot::RwLock;
use std::ptr::null_mut;
use std::sync::Arc;
use valkey_module::{
    Context, KeyType, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue,
    key::ValkeyKeyWritable,
};

pub fn graph_copy(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    if args.len() != 3 {
        return Err(ValkeyError::WrongArity);
    }

    let mut args = args.into_iter().skip(1);
    let src_key_name = args.next_arg()?;
    let dest_key_name = args.next_arg()?;

    if std::str::from_utf8(dest_key_name.as_slice()).is_err() {
        return Err(ValkeyError::Str("ERR destination key is not valid UTF-8"));
    }

    // Open src key (read) and verify it holds a graph.
    let src_key = ctx.open_key(&src_key_name);
    let Some(src_graph) = src_key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?
    else {
        return EMPTY_KEY_ERR;
    };
    open_empty_key(ctx, &dest_key_name)?;

    let job = CopyJob {
        source: src_graph.read().graph.read(),
        dest: KeyName::new(dest_key_name.as_slice()),
        cache_size: *CONFIGURATION_CACHE_SIZE.lock(ctx) as usize,
    };

    if must_run_inline(ctx) {
        return job.run(ctx);
    }

    // SAFETY: `ctx` is the context of the command being run.
    let bc = unsafe { BlockedClient::new(ctx.ctx) };
    spawn(
        move || {
            // SAFETY: `bc` is the client blocked above. The context has its database selected.
            let ctx = Context::new(unsafe { ffi::get_thread_safe_context(bc.inner) });
            ctx.reply(job.run(&ctx));
            drop(bc);
            // SAFETY: made above, and used by nothing any more.
            unsafe { ffi::free_thread_safe_context(ctx.ctx) };
        },
        None,
    );
    Ok(ValkeyValue::NoReply)
}

/// A copy to make: everything it needs from the command and the keyspace.
struct CopyJob {
    /// The version of the source to copy.
    source: Arc<Graph>,
    /// The destination *key*: the full bytes the command named, for the existence checks as
    /// much as for the write. C opens `copy_ctx->rm_dest` each time and never rebuilds it from
    /// the name, so `c_graph_key` has no business here. Guarding one key and writing another
    /// would let `GRAPH.COPY src "victim\0bypass"` pass a check on the empty `victim\0bypass`
    /// and then overwrite the live `victim`.
    dest: KeyName,
    cache_size: usize,
}

impl CopyJob {
    /// Make the copy and store it, on any thread. `ctx` has the client's database selected.
    fn run(
        self,
        ctx: &Context,
    ) -> ValkeyResult {
        let Self {
            source,
            dest,
            cache_size,
        } = self;
        // The graph's own *name* is truncated, which is what C does in the forked child:
        // `GraphContext_Rename(ctx, gc, copy_ctx->dest)` renames it to a C string, so the
        // truncated name is what lands in the dump header the decoder reads back.
        let name = KeyName::new(bytes_up_to_nul(dest.as_bytes()));

        // One encoding serves the copy and the replicas, so both decode the same bytes. It is
        // moved into a server string here because `Context::replicate` would make that copy of
        // it under the GIL. The encoder's buffer goes at the end of the statement, before the
        // decoding needs memory.
        let payload = ValkeyString::create_from_slice(null_mut(), &vec_save_graph(&source, &name));
        drop(source);

        let copy = vec_load_graph(payload.as_slice(), cache_size, name.text())
            .map_err(ValkeyError::String)?;
        let copy = ThreadedGraph::from_mvcc(MvccGraph::from_graph(copy));
        let copy = Arc::new(RwLock::new(copy));

        let gil = hold_gil();
        let stored = store(ctx, &dest, &copy, &payload);
        // What is replicated shares the payload until the GIL is released, and a server
        // string's count of its owners is not atomic. A copy that was refused is freed later,
        // without the GIL.
        drop(payload);
        drop(gil);
        stored
    }
}

/// Store `copy` at the key `dest` and replicate it as `payload`. The GIL must be held.
///
/// The command was admitted before the copy was made, and what it was admitted on may have
/// changed since: another client may have created the key, a pause may be in effect, in which
/// nothing may be replicated, or this instance may be a replica now.
fn store(
    ctx: &Context,
    dest: &KeyName,
    copy: &Arc<RwLock<ThreadedGraph>>,
    payload: &ValkeyString,
) -> ValkeyResult {
    reauthorize_write(WriteFacts::CLIENT).map_err(|e| ValkeyError::String(e.to_string()))?;

    let dest_name = ValkeyString::create_from_slice(null_mut(), dest.as_bytes());
    open_empty_key(ctx, &dest_name)?
        .set_value(&GRAPH_TYPE, Arc::clone(copy))
        .map_err(wrong_type_compat)?;
    // Registered under the key it was written to: the registry is the module's index of
    // the *keyspace*, and `graph_rdb_save`, the virtual-key builder and the telemetry
    // flusher all address Redis by the name they find here.
    register_graph(ctx, dest.clone(), Arc::clone(copy));

    // Replicate via GRAPH.RESTORE so replicas receive the serialized graph data. The
    // full key bytes, not the graph's name: C sends the truncated C string here and leaves
    // the replica holding a different key than the master, which is a divergence rather
    // than a behaviour worth reproducing.
    // SAFETY: both strings are alive, and the GIL is held.
    unsafe {
        ffi::replicate_argv(ctx.ctx, c"GRAPH.RESTORE", &[dest_name.inner, payload.inner]);
    }
    Ok(ValkeyValue::SimpleStringStatic("OK"))
}

/// Open the key `name` for writing, or say that something is stored there.
fn open_empty_key(
    ctx: &Context,
    name: &ValkeyString,
) -> Result<ValkeyKeyWritable, ValkeyError> {
    let key = ctx.open_key_writable(name)?;
    // Asked first for the error a value of another type gives.
    let graph = key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?;
    if graph.is_some() || key.key_type() != KeyType::Empty {
        return Err(ValkeyError::Str("destination key already exists"));
    }
    Ok(key)
}
