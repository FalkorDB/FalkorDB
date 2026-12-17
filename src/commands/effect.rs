//! `GRAPH.EFFECT` command handler.
//!
//! Applies serialized effects (mutations) received from the primary to
//! maintain replica consistency. The payload is built on the primary by
//! `CommitOp`, once per commit, into the query's one
//! [`graph::effects::EffectsBuffer`], and carries the exact mutations that
//! commit made.
//!
//! ## Command syntax
//! ```text
//! GRAPH.EFFECT <key> <effects_buffer>
//! ```

use crate::divergence_guard;
use crate::{
    config::CONFIGURATION_CACHE_SIZE,
    graph_core::{ThreadedGraph, c_graph_key, c_graph_name, register_graph},
    graph_registry::KeyName,
    redis_type::{GRAPH_TYPE, wrong_type_compat},
};
use graph::effects::{EffectsPayload, error::ApplyError};
use parking_lot::RwLock;
use std::sync::Arc;
use valkey_module::{Context, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue};

pub fn graph_effect(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    let mut args = args.into_iter().skip(1);
    let key_str = args.next_arg()?;
    let effects_buf = args.next_arg()?;

    let buf = effects_buf.as_slice();
    if buf.is_empty() {
        return Ok(ValkeyValue::SimpleStringStatic("OK"));
    }

    // Open existing graph or create a new one. Looked up by the full key bytes
    // and created under the truncated name, which is C's own asymmetry — see
    // `c_graph_key`.
    let key = ctx.open_key_writable(&key_str)?;
    let graph = if let Some(g) = key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?
    {
        g.clone()
    } else {
        let name = c_graph_name(&key_str);
        let g = Arc::new(RwLock::new(ThreadedGraph::new(
            *CONFIGURATION_CACHE_SIZE.lock(ctx) as usize,
            &name,
        )));
        // The same pair `GRAPH.QUERY`, `GRAPH.CONSTRAINT`, `GRAPH.PROFILE` and
        // `GRAPH.BULK` create through. Using the raw key here instead put a
        // graph whose key holds a NUL at a different key, under a different
        // name, from the one every other command would have made — and this is
        // the replication path, so the divergence would be between a replica
        // and the master it is meant to be copying.
        let created_at = c_graph_key(ctx, &key_str);
        let create_key = ctx.open_key_writable(&created_at)?;
        create_key
            .set_value(&GRAPH_TYPE, g.clone())
            .map_err(wrong_type_compat)?;
        register_graph(ctx, KeyName::new(created_at.as_slice()), g.clone());
        g
    };

    let result = apply_beside_readers(&graph, buf).unwrap_or_else(|| apply_locked(&graph, buf));
    match result {
        Ok(()) => {
            ctx.replicate_verbatim();
            Ok(ValkeyValue::SimpleStringStatic("OK"))
        }
        Err(e) => {
            // The version was dropped unpublished, so this graph is exactly as
            // it was — but the write the master already made is now missing
            // here, and every later effect lands on a graph that has drifted.
            // Redis will not break the link over an error reply, so without
            // this the replica serves wrong data until someone notices.
            // `on_failure` decides for itself whether this was replayed; a
            // client-sent payload returns the error below and nothing more.
            divergence_guard::on_failure(ctx, &key_str.to_string(), "GRAPH.EFFECT", &e, Some(buf));
            Err(ValkeyError::String(format!("ERR effect apply failed: {e}")))
        }
    }
}

/// Apply `buf` beside the readers, holding only the read lock: on a graph with no Fulltext or
/// Vector index, a buffer that changes no index or constraint changes nothing but the version
/// it builds until that version is published, so the replica's reads keep running and the
/// replication stream does not wait for them. `None` when the buffer needs the write lock
/// ([`apply_locked`]); nothing was published then.
///
/// On the main thread, which holds the GIL: nothing else publishes before this does, so the
/// version is never stale; `commit_concurrent` checks it anyway, as for every writer that
/// built its version without the write lock.
fn apply_beside_readers(
    graph: &Arc<RwLock<ThreadedGraph>>,
    buf: &[u8],
) -> Option<Result<(), String>> {
    let tg = graph.read();
    if tg.graph.read().has_redisearch_indexes() {
        return None;
    }
    let mut fork = tg.graph.fork();
    match EffectsPayload::apply_beside_readers(&mut fork, buf) {
        Err(ApplyError::NeedsWriteLock) => None,
        Err(e) => Some(Err(e.to_string())),
        Ok(()) => Some(
            tg.graph
                .commit_concurrent(fork)
                .map(|_published| ())
                .map_err(|e| e.to_string()),
        ),
    }
}

/// Apply `buf` holding the write lock: a buffer that changes an index or a constraint, which
/// every version shares, or any buffer on a graph with a Fulltext or Vector index, whose
/// documents RediSearch changes in place.
fn apply_locked(
    graph: &Arc<RwLock<ThreadedGraph>>,
    buf: &[u8],
) -> Result<(), String> {
    let tg = graph.write();
    let mut fork = tg.graph.fork();

    // Dispatched on the version the buffer declares, not on the one this
    // build writes — during a rolling upgrade the primary is routinely on a
    // different build. A version with no impl at all is divergence rather
    // than a compatibility case; `apply` rejects it and the caller's guard
    // forces a resync.
    let result = EffectsPayload::apply(&mut fork, buf).map_err(|e| e.to_string());

    // Folded into the same result rather than handled in the `Ok` arm. `commit`
    // validates before publishing, and a version it refuses is dropped — so
    // the master's write is missing here exactly as it would be if `apply` had
    // rejected the buffer, and it needs the same forced resync. Answered
    // separately, it replied with an error the master will not act on and left
    // this replica serving a graph that had silently stopped following.
    result.and_then(|()| {
        tg.graph
            .commit(fork)
            .map(|_published| ())
            .map_err(|e| e.to_string())
    })
}
