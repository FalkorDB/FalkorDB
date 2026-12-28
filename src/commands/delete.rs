//! `GRAPH.DELETE` command handler.
//!
//! Deletes an existing graph key from Redis, removing all associated graph
//! data (adjacency matrices, attribute stores, indices, etc.).
//!
//! ## Syntax
//! ```text
//! GRAPH.DELETE <key>
//! ```
//!
//! ## Execution flow
//! ```text
//! GRAPH.DELETE key
//!        |
//!        +--> validate arity (exactly 2 args)
//!        +--> open key as writable
//!        +--> verify key holds a graph native type
//!        |       |
//!        |       +--> yes: delegate to Redis key.delete()
//!        |       +--> no:  return EMPTY_KEY_ERR
//! ```
//!
//! The actual graph teardown (dropping the `ThreadedGraph`, stopping its
//! write-serialization thread, and freeing GraphBLAS matrices) happens
//! when Redis removes the key and the custom type's `free` callback fires.

use crate::{
    commands::EMPTY_KEY_ERR,
    graph_core::ThreadedGraph,
    graph_registry::KeyName,
    redis_type::{GRAPH_TYPE, wrong_type_compat},
    telemetry,
};
use parking_lot::RwLock;
use std::sync::Arc;
use valkey_module::{Context, NextArg, ValkeyError, ValkeyResult, ValkeyString};

pub fn graph_delete(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    if args.len() != 2 {
        return Err(ValkeyError::WrongArity);
    }

    let mut args = args.into_iter().skip(1);
    let key = args.next_arg()?;
    let key_name = KeyName::new(key.as_slice());
    let key = ctx.open_key_writable(&key)?;
    if key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?
        .is_some()
    {
        // Delete the telemetry stream before removing the graph key.
        telemetry::delete_stream(ctx, &key_name);
        let result = key.delete();
        ctx.replicate_verbatim();
        result
    } else {
        EMPTY_KEY_ERR
    }
}
