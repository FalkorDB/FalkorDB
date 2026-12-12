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
    redis_type::{GRAPH_TYPE, wrong_type_compat},
};
use crate::query_session::holds_gil;
use graph::effects::EffectsPayload;
use graph::index::falkordb::vector::{pl9, pl11, w4};
use parking_lot::RwLock;
use std::sync::Arc;
use std::time::Instant;
use valkey_module::{Context, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue};

pub fn graph_effect(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    let mut args = args.into_iter().skip(1);
    let key_str = args.next_arg()?;
    let effects_buf = args.next_arg()?;
    // SPIKE PL11: the graph sections the master shipped for this write, when it did.
    let vector_graphs = args.next();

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
        let create_key = ctx.open_key_writable(&c_graph_key(ctx, &key_str))?;
        create_key
            .set_value(&GRAPH_TYPE, g.clone())
            .map_err(wrong_type_compat)?;
        register_graph(name, g.clone());
        g
    };

    // SPIKE PL10: the replica's main thread, timed: the graph's write lock, the apply, the
    // commit. The apply's vector entries are counted from none.
    let t_lock = Instant::now();
    let t_start = w4::unix_ns();
    pl9::begin_write();
    let tg = graph.write();
    let lock_ns = t_lock.elapsed().as_nanos() as u64;
    let t_apply = Instant::now();
    // SPIKE PL11: decode the sections before the apply (on this thread, inside the timed apply);
    // the vector apply installs them. A malformed trailer means inserting, counted.
    let mut graphs_bytes = 0usize;
    if pl11::on() {
        let shipped = vector_graphs.as_ref().map(|t| {
            let t = t.as_slice();
            graphs_bytes = t.len();
            let t0 = Instant::now();
            let d = pl11::decode_trailer(t);
            let ns = t0.elapsed().as_nanos() as u64;
            pl11::add(pl11::DEC_EFFECTS, 1);
            pl11::add(pl11::DEC_NS, ns);
            pl11::row(format!(
                "{{\"kind\":\"ship_dec\",\"t\":{},\"bytes\":{},\"dec_ns\":{ns},\"ok\":{}}}",
                w4::unix_ns(),
                t.len(),
                d.is_ok()
            ));
            d
        });
        match shipped {
            Some(Ok(v)) => pl11::set_in(Some(v)),
            Some(Err(_)) => {
                pl11::add(pl11::FALLBACKS, 1);
                pl11::set_in(None);
            }
            None => pl11::set_in(None),
        }
    }
    let mut fork = tg.graph.fork();

    // Dispatched on the version the buffer declares, not on the one this
    // build writes — during a rolling upgrade the primary is routinely on a
    // different build. A version with no impl at all is divergence rather
    // than a compatibility case; `apply` rejects it and the guard below
    // forces a resync.
    let result = EffectsPayload::apply(&mut fork, buf).map_err(|e| e.to_string());
    if pl11::on() {
        pl11::clear_in();
    }
    let apply_ns = t_apply.elapsed().as_nanos() as u64;
    let t_commit = Instant::now();

    // Folded into the same result rather than handled in the `Ok` arm. `commit`
    // validates before publishing, and a version it refuses is dropped — so
    // the master's write is missing here exactly as it would be if `apply` had
    // rejected the buffer, and it needs the same forced resync. Answered
    // separately, it replied with an error the master will not act on and left
    // this replica serving a graph that had silently stopped following.
    let result = result.and_then(|()| {
        let commit = || {
            tg.graph
                .commit(fork)
                .map(|_published| ())
                .map_err(|e| e.to_string())
        };
        // SPIKE PL10: the inline rule. An effects apply runs inline on the replica's main
        // thread, so it never waits before its commit; with C on, its vector entries get an
        // `inline_none` decision.
        if pl9::on() {
            let pending = pl9::pending();
            pl9::inline_then(&pending, || tg.graph.vector_levels(), holds_gil, commit).1
        } else {
            commit()
        }
    });
    pl9::effect_row(
        &key_str.to_string(),
        t_start,
        lock_ns,
        apply_ns,
        t_commit.elapsed().as_nanos() as u64,
        buf.len() + graphs_bytes,
    );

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
