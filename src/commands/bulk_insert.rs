use crate::dispatch::must_run_inline;
use crate::graph_core::rerun_as_writer;
use crate::query_session::{QuerySession, WriteAbort, WriteFacts, hold_gil};
use crate::{
    config::CONFIGURATION_CACHE_SIZE,
    graph_core::{
        BlockedClient, ThreadedGraph, c_graph_key, c_graph_name, ffi, key_of_write, register_graph,
    },
    graph_registry::KeyName,
    redis_type::{GRAPH_TYPE, wrong_type_compat},
    telemetry,
};
use arcstr::ArcStr;
use graph::{
    graph::graph::{Graph, NodeId, RelationshipId},
    identifier_limits::validate_identifier_len,
    index::index_docs::IndexDocs,
    runtime::value::{MAX_VALUE_NESTING, Value, value_nesting_error},
    threadpool::spawn,
};
use parking_lot::RwLock;
use roaring::RoaringTreemap;
use std::collections::HashMap;
use std::ffi::CString;
use std::ptr::null_mut;
use std::sync::Arc;
use std::time::Instant;
use valkey_module::{
    Context, ContextFlags, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue, raw,
};

// Binary property type markers (matching Python bulk loader's TYPE enum)
const BI_NULL: u8 = 0;
const BI_BOOL: u8 = 1;
const BI_DOUBLE: u8 = 2;
const BI_STRING: u8 = 3;
const BI_LONG: u8 = 4;
const BI_ARRAY: u8 = 5;

fn read_cstring<'a>(
    data: &'a [u8],
    idx: &mut usize,
) -> Result<&'a str, String> {
    let start = *idx;
    let end = data[start..]
        .iter()
        .position(|&b| b == 0)
        .ok_or("unterminated string in bulk data")?
        + start;
    let s = std::str::from_utf8(&data[start..end])
        .map_err(|e| format!("invalid UTF-8 in bulk data: {e}"))?;
    *idx = end + 1; // skip null terminator
    Ok(s)
}

fn read_u32_ne(
    data: &[u8],
    idx: &mut usize,
) -> Result<u32, String> {
    if *idx + 4 > data.len() {
        return Err("unexpected end of bulk data reading u32".to_string());
    }
    let val = u32::from_ne_bytes(data[*idx..*idx + 4].try_into().unwrap());
    *idx += 4;
    Ok(val)
}

fn read_u64_ne(
    data: &[u8],
    idx: &mut usize,
) -> Result<u64, String> {
    if *idx + 8 > data.len() {
        return Err("unexpected end of bulk data reading u64".to_string());
    }
    let val = u64::from_ne_bytes(data[*idx..*idx + 8].try_into().unwrap());
    *idx += 8;
    Ok(val)
}

fn read_i64_ne(
    data: &[u8],
    idx: &mut usize,
) -> Result<i64, String> {
    if *idx + 8 > data.len() {
        return Err("unexpected end of bulk data reading i64".to_string());
    }
    let val = i64::from_ne_bytes(data[*idx..*idx + 8].try_into().unwrap());
    *idx += 8;
    Ok(val)
}

fn read_f64_ne(
    data: &[u8],
    idx: &mut usize,
) -> Result<f64, String> {
    if *idx + 8 > data.len() {
        return Err("unexpected end of bulk data reading f64".to_string());
    }
    let val = f64::from_ne_bytes(data[*idx..*idx + 8].try_into().unwrap());
    *idx += 8;
    Ok(val)
}

fn read_property(
    data: &[u8],
    idx: &mut usize,
) -> Result<Value, String> {
    // Parse a possibly-nested value without recursion: `BI_ARRAY` elements are
    // expanded onto an explicit work stack instead of recursive calls, so
    // arbitrarily deep attacker-supplied `GRAPH.BULKINSERT` data cannot overflow
    // the call stack (an uncatchable abort). Depth is still capped at
    // `MAX_VALUE_NESTING`, as everywhere a value enters. Each frame holds a
    // partially-built array and how many elements it still expects.
    let mut stack: Vec<(thin_vec::ThinVec<Value>, usize)> = Vec::new();

    loop {
        // Decode the next scalar, or open a new array frame and keep reading.
        let mut value = {
            if *idx >= data.len() {
                return Err("unexpected end of bulk data reading property type".to_string());
            }
            let type_byte = data[*idx];
            *idx += 1;

            match type_byte {
                BI_NULL => Value::Null,
                BI_BOOL => {
                    if *idx >= data.len() {
                        return Err("unexpected end of bulk data reading bool".to_string());
                    }
                    let val = data[*idx] != 0;
                    *idx += 1;
                    Value::Bool(val)
                }
                BI_DOUBLE => Value::Float(read_f64_ne(data, idx)?),
                BI_LONG => Value::Int(read_i64_ne(data, idx)?),
                BI_STRING => Value::String(ArcStr::from(read_cstring(data, idx)?)),
                BI_ARRAY => {
                    // Iterative here, but the value it builds is walked
                    // recursively everywhere else (drop, save, replies), so
                    // depth is bounded like every other way a value enters.
                    if stack.len() >= MAX_VALUE_NESTING {
                        return Err(value_nesting_error());
                    }
                    let len = read_i64_ne(data, idx)?;
                    if len < 0 {
                        return Err(format!("negative array length in bulk data: {len}"));
                    }
                    let len = len as usize;
                    // Cap the pre-allocation to the bytes that remain: every
                    // element consumes at least one byte from `data`, so a `len`
                    // larger than the remaining input is malformed and must not
                    // drive a huge up-front allocation (memory-exhaustion DoS).
                    let cap = len.min(data.len().saturating_sub(*idx));
                    let arr = thin_vec::ThinVec::with_capacity(cap);
                    if len == 0 {
                        Value::List(Arc::new(arr))
                    } else {
                        stack.push((arr, len));
                        continue;
                    }
                }
                _ => return Err(format!("unknown bulk property type: {type_byte}")),
            }
        };

        // Attach the finished value to the innermost open array, completing and
        // bubbling up any array whose element count is now satisfied.
        loop {
            match stack.last_mut() {
                None => return Ok(value),
                Some((arr, remaining)) => {
                    arr.push(value);
                    *remaining -= 1;
                    if *remaining == 0 {
                        let (arr, _) = stack.pop().unwrap();
                        value = Value::List(Arc::new(arr));
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

/// A token header's property columns, sanitized once per token.
///
/// A header may name a property twice (`p,q,p`). An entity must still hold one entry per
/// attribute, and the first non-null value in header order wins: this is what C reads
/// back (its loader appends both, and every lookup returns the first).
///
/// Building this is one pass over the header with a hash map from attribute to slot, so a
/// header with `P` columns costs `O(P)`. The header cannot be deduplicated outright by
/// dropping repeated columns: a null in the first column lets a later one supply the value,
/// so the check is per record, against a per-slot stamp, `O(1)` per column.
struct PropColumns {
    /// Per header column: its attribute and the slot of that attribute.
    cols: Vec<(u16, usize)>,
    /// Whether the current record already holds a value for that slot; cleared at the
    /// start of every record, since each record is a separate entity.
    filled: Vec<bool>,
}

impl PropColumns {
    fn new(attr_ids: &[u16]) -> Self {
        let mut slots: HashMap<u16, usize> = HashMap::with_capacity(attr_ids.len());
        let cols: Vec<(u16, usize)> = attr_ids
            .iter()
            .map(|&attr_id| {
                let next = slots.len();
                (attr_id, *slots.entry(attr_id).or_insert(next))
            })
            .collect();
        Self {
            cols,
            filled: vec![false; slots.len()],
        }
    }

    const fn is_empty(&self) -> bool {
        self.cols.is_empty()
    }

    /// Reads one record's properties, one value per header column, dropping nulls and
    /// any column whose attribute already has a value in this record.
    fn read_record(
        &mut self,
        data: &[u8],
        idx: &mut usize,
    ) -> Result<Vec<(u16, Value)>, String> {
        self.filled.fill(false);
        let mut entries: Vec<(u16, Value)> = Vec::with_capacity(self.cols.len());
        for &(attr_id, slot) in &self.cols {
            let val = read_property(data, idx)?;
            if matches!(val, Value::Null) || self.filled[slot] {
                continue;
            }
            self.filled[slot] = true;
            entries.push((attr_id, val));
        }
        Ok(entries)
    }
}

/// Parse header: label names (colon-separated) + property names
///
/// `entity` names the kind of identifier the leading names carry — a label
/// for a node token, a relationship type for an edge token — so an overlong
/// name is reported the way the query paths report it.
fn parse_header(
    data: &[u8],
    idx: &mut usize,
    entity: &str,
) -> Result<(Vec<String>, Vec<ArcStr>), String> {
    // Read colon-delimited label/type names
    let labels_str = read_cstring(data, idx)?;
    let labels: Vec<String> = labels_str
        .split(':')
        .map(std::string::ToString::to_string)
        .collect();
    for label in &labels {
        validate_identifier_len(label, entity)?;
    }

    // Read property count (4 bytes)
    let prop_count = read_u32_ne(data, idx)? as usize;

    // Read property names. Cap the pre-allocation to the bytes that remain, exactly as
    // `read_property` does for `BI_ARRAY` above: `prop_count` is 4 raw bytes of client
    // input, so a declared count of `u32::MAX` would otherwise request ~34GB of `Arc`
    // slots before the first name is even read.
    let cap = prop_count.min(data.len().saturating_sub(*idx));
    let mut prop_names = Vec::with_capacity(cap);
    for _ in 0..prop_count {
        let name = read_cstring(data, idx)?;
        validate_identifier_len(name, "Property name")?;
        prop_names.push(ArcStr::from(name));
    }

    Ok((labels, prop_names))
}

/// Drop the graph key that a failed `BEGIN` batch had just created.
///
/// Mirrors C's bulk-insert cleanup (`cmd_bulk_insert.c`): a first batch that
/// fails must leave no key behind, otherwise re-running the loader against a
/// corrected input trips the "already exists" guard instead of retrying.
///
/// A batch that failed on a worker is cleaned up after a `RENAME`, `MOVE`, `DEL` or
/// `FLUSHALL` may have run, so the graph is taken out of the key that holds it now
/// ([`key_of_write`]), not out of whatever the addressed key holds. Deleting the
/// addressed key deleted a graph another client had created there since, and left
/// a renamed one behind on the master alone. If no key in the client's database
/// holds the graph, nothing is deleted: a flushed graph is gone already, and one
/// `MOVE`d to another database is out of this context's reach.
///
/// Requires the GIL — the caller either runs on the main Redis thread or holds
/// it explicitly.
fn discard_created_graph(
    ctx: &Context,
    key_str: &ValkeyString,
    graph: &Arc<RwLock<ThreadedGraph>>,
) {
    // The graph was created under C's name, so that — not the addressed key — is
    // where it was stored, and what its telemetry stream is named after.
    let name = KeyName::new(c_graph_key(ctx, key_str).as_slice());
    let Ok(live) = key_of_write(ctx, graph, &name) else {
        return;
    };
    telemetry::delete_stream(ctx, &name);
    let key = ValkeyString::create_from_slice(ctx.get_raw(), live.as_bytes());
    if let Ok(key) = ctx.open_key_writable(&key) {
        let _ = key.delete();
    }
}

/// A command, held so a worker thread can replicate it after the calling context is
/// gone. `argv[0]` is the command name, as with any Redis argument vector.
///
/// Replication cannot be verbatim from a worker: `RM_ReplicateVerbatim` propagates
/// `ctx->client->argv`, and a thread-safe context's client is a fake pooled one with no
/// argv at all (Redis substitutes it because a real client is main-thread state). So the
/// command goes out through `RM_Replicate` — but from *the client's own strings*, held
/// here, rather than from bytes.
///
/// That distinction is the point of this type. Handing `RM_Replicate` byte slices makes
/// it allocate a fresh string per argument, duplicating the whole payload — for
/// `GRAPH.BULK` that is a batch, 64 MB by default and 1 GB if `--max-buffer-size` is
/// raised. Holding the originals means propagation only bumps refcounts.
struct HeldArgs {
    argv: Vec<*mut raw::RedisModuleString>,
}

// SAFETY: every entry is an immutable, refcounted `robj` this struct owns a reference
// to, so nothing can free one while it is held. Redis requires the GIL for access to
// strings that came from client command arguments; every access here satisfies that —
// `replicate` runs inside the writer session, and `Drop` takes the GIL itself.
unsafe impl Send for HeldArgs {}

impl HeldArgs {
    /// Hold an entire argument vector, command name included. Call on the main thread,
    /// while the calling context still owns those strings.
    ///
    /// Because these are the client's own strings, whatever is propagated from them
    /// carries the client's exact bytes: nothing is re-serialized, so a count written as
    /// `010` replays as `010` rather than normalized to `10`.
    fn hold(args: &[ValkeyString]) -> Self {
        // SAFETY: called on the main thread inside the command, so the GIL is held and
        // every argument string is still alive.
        let argv = args
            .iter()
            .map(|a| unsafe {
                let held = ffi::hold_string(a.inner);
                ffi::trim_string_allocation(held);
                held
            })
            .collect();
        Self { argv }
    }

    /// Propagate this command to replicas and the AOF.
    ///
    /// The name is split back out here rather than stored apart: `RM_Replicate` wants it
    /// as a NUL-terminated `const char *`, calls `lookupCommandByCString` on it, and then
    /// builds argv[0] from it itself — so passing the full vector as well would emit the
    /// name twice and shift every argument by one. Taking it from `argv[0]` instead of a
    /// literal means it cannot drift from the name the command is registered under, and
    /// the client's casing reaches the stream.
    ///
    /// # Safety
    /// `ctx` must be a valid module context, and the GIL must be held — both because
    /// these strings came from client command arguments and because propagation is
    /// flushed when the GIL is released.
    unsafe fn replicate(
        &self,
        ctx: *mut raw::RedisModuleCtx,
    ) {
        let mut len = 0;
        let name = raw::string_ptr_len(self.argv[0], &raw mut len);
        // SAFETY: `name`/`len` describe the command name's bytes, valid while it is held.
        let name = unsafe { std::slice::from_raw_parts(name.cast::<u8>(), len) };
        // A dispatched command name has no interior NUL: Redis matched these very bytes
        // against the registered name to reach this handler.
        let cmd = CString::new(name).expect("a dispatched command name has no interior NUL");
        unsafe { ffi::replicate_argv(ctx, &cmd, &self.argv[1..]) };
    }

    /// Propagate under `key` instead of the key the client named: the batch's graph
    /// was renamed to `key` while the batch was built, so that is the name the batch
    /// has to reach the replica under.
    ///
    /// # Safety
    /// The GIL must be held: the replaced string came from client command arguments.
    unsafe fn rekey(
        &mut self,
        key: &[u8],
    ) {
        let fresh = ValkeyString::create_from_slice(null_mut(), key);
        // SAFETY: `fresh` is valid and the GIL is held. The held reference is this
        // struct's own; `fresh` drops its own reference when it goes out of scope.
        let held = unsafe { ffi::hold_string(fresh.inner) };
        // SAFETY: argument 1 came from `hold_string` and leaves the vector here, so
        // it is freed exactly once.
        unsafe { ffi::free_string(std::mem::replace(&mut self.argv[1], held)) };
    }
}

impl Drop for HeldArgs {
    fn drop(&mut self) {
        // Freeing decrements a refcount on a string that came from client command
        // arguments, which Redis requires the GIL for. By the time this runs the writer
        // session has already released the GIL on the success path, and the error paths
        // never took it at all — so acquire it here. `hold_gil` is reentrancy-aware and
        // no-ops if this thread already holds it, which keeps every path correct.
        let _gil = hold_gil();
        // SAFETY: each pointer came from `hold_string` and is freed exactly once, here.
        unsafe {
            for a in &self.argv {
                ffi::free_string(*a);
            }
        }
    }
}

/// Yield to Redis if running on the main thread (non-null context).
/// No-op when called from a background thread (null context).
#[inline]
unsafe fn maybe_yield(raw_ctx: *mut raw::RedisModuleCtx) {
    if !raw_ctx.is_null() {
        unsafe { ffi::yield_ctx(raw_ctx, ffi::YIELD_FLAG_CLIENTS) };
    }
}

fn process_node_token(
    g: &mut Graph,
    data: &[u8],
    node_ids: &[NodeId],
    node_id_cursor: &mut usize,
    raw_ctx: *mut raw::RedisModuleCtx,
    docs: &mut IndexDocs,
) -> Result<(), String> {
    let mut idx = 0;
    let (labels, prop_names) = parse_header(data, &mut idx, "Label name")?;

    // Get or create label IDs
    let label_ids: Vec<_> = labels.iter().map(|l| g.get_label_id_mut(l)).collect();

    // Pre-resolve property name → attribute index once
    let attr_ids: Vec<u16> = prop_names
        .iter()
        .map(|name| g.get_or_create_node_attr_id(name))
        .collect();
    let mut columns = PropColumns::new(&attr_ids);

    // Collect all node data first, then insert at the end
    let mut nodes_bitmap = RoaringTreemap::new();
    let mut label_rows: Vec<u64> = Vec::new();
    let mut label_cols: Vec<u64> = Vec::new();
    let mut resolved_attrs: Vec<(u64, Vec<(u16, Value)>)> = Vec::new();

    while idx < data.len() {
        if *node_id_cursor >= node_ids.len() {
            return Err("bulk data contains more node records than advertised count".to_string());
        }
        let node_id = node_ids[*node_id_cursor];
        *node_id_cursor += 1;
        let raw_id: u64 = node_id.into();
        nodes_bitmap.insert(raw_id);

        for &lid in &label_ids {
            label_rows.push(raw_id);
            label_cols.push(lid.0 as u64);
        }

        if !columns.is_empty() {
            let entries = columns.read_record(data, &mut idx)?;
            if !entries.is_empty() {
                resolved_attrs.push((raw_id, entries));
            }
        }
    }

    if nodes_bitmap.is_empty() {
        return Ok(());
    }

    g.create_nodes(&nodes_bitmap).map_err(|e| e.to_string())?;
    unsafe { maybe_yield(raw_ctx) };

    g.set_nodes_labels_bulk(&label_rows, &label_cols, docs, true);
    unsafe { maybe_yield(raw_ctx) };

    // `import_node_attrs_resolved` marks these nodes for indexing, collecting into the
    // insert-wide `docs` that are published once every token has succeeded. Nothing else on
    // this path would: GRAPH.BULK does not run the post-load `populate_indexes_sync` rebuild
    // (that is the RDB / replica path).
    //
    // `set_nodes_labels_bulk` above also collects, but only for nodes that already have
    // attributes — none do at this point — so it contributes nothing here and the two do
    // not double up.
    if !resolved_attrs.is_empty() {
        g.import_node_attrs_resolved(&mut resolved_attrs, &label_ids, docs);
        unsafe { maybe_yield(raw_ctx) };
    }
    // The native index's changes go into the fork once per token, not with the insert-wide
    // RediSearch documents: holding every token's entries until the whole insert finished would
    // grow with the insert, for one batched tree op per column saved per token.
    g.apply_index_writes(docs).map_err(|e| e.to_string())
}

fn process_edge_token(
    g: &mut Graph,
    data: &[u8],
    rel_ids: &[RelationshipId],
    rel_id_cursor: &mut usize,
    raw_ctx: *mut raw::RedisModuleCtx,
    docs: &mut IndexDocs,
) -> Result<(), String> {
    let mut idx = 0;
    let (type_names, prop_names) = parse_header(data, &mut idx, "Relationship type")?;

    if type_names.len() != 1 {
        return Err(format!(
            "edges must have exactly one type, got {}",
            type_names.len()
        ));
    }
    let type_name = ArcStr::from(type_names[0].as_str());
    let type_id = g.get_type_id_mut(&type_name);

    let attr_ids: Vec<u16> = prop_names
        .iter()
        .map(|name| g.get_or_create_rel_attr_id(name))
        .collect();
    let mut columns = PropColumns::new(&attr_ids);

    // Collect all edge data first, then bulk-insert at the end
    let mut srcs: Vec<u64> = Vec::new();
    let mut dsts: Vec<u64> = Vec::new();
    let mut edge_ids: Vec<u64> = Vec::new();
    let mut resolved_rel_attrs: Vec<(u64, Vec<(u16, Value)>)> = Vec::new();

    while idx < data.len() {
        if *rel_id_cursor >= rel_ids.len() {
            return Err("bulk data contains more edge records than advertised count".to_string());
        }
        let src_id = read_u64_ne(data, &mut idx)?;
        let dst_id = read_u64_ne(data, &mut idx)?;

        let rel_id = rel_ids[*rel_id_cursor];
        *rel_id_cursor += 1;

        srcs.push(src_id);
        dsts.push(dst_id);
        edge_ids.push(rel_id.into());

        if !columns.is_empty() {
            let entries = columns.read_record(data, &mut idx)?;
            if !entries.is_empty() {
                resolved_rel_attrs.push((rel_id.into(), entries));
            }
        }
    }

    if srcs.is_empty() {
        return Ok(());
    }

    g.create_relationships_bulk(&type_name, &srcs, &dsts, &edge_ids)
        .map_err(|e| e.to_string())?;
    unsafe { maybe_yield(raw_ctx) };

    if !resolved_rel_attrs.is_empty() {
        // Same as the node path: collect now, publish once the whole insert has succeeded.
        g.import_relationship_attrs_resolved(&mut resolved_rel_attrs, type_id, docs);
        g.apply_index_writes(docs).map_err(|e| e.to_string())?;
        unsafe { maybe_yield(raw_ctx) };
    }

    Ok(())
}

/// Process bulk insert on a background thread (no yield needed — main thread handles PING).
///
/// `docs` collects the index documents for the whole insert; the caller publishes them once, on
/// the success path only. RediSearch is not versioned, so anything published into it cannot be
/// undone by dropping the MVCC fork, which a later failing token does — a batch that published as it
/// went and failed midway would leave documents behind for entities that were never committed
/// (and whose ids may be handed to different entities later). Bulk only ever adds, so it fills
/// only `node_adds` and `edge_adds`, plus the native index's changes, which each token applies to
/// the fork as soon as it is done.
fn bulk_insert_sync(
    g: &mut Graph,
    tokens: &[&[u8]],
    node_count: usize,
    edge_count: usize,
    node_token_count: usize,
    rel_token_count: usize,
    docs: &mut IndexDocs,
) -> Result<(), String> {
    // A bulk command has no `Pending`, so the whole command is one batch: opened
    // with this write version, checked when it is published.
    // Reserved once, before anything is created, so nothing is outstanding.
    let nothing_outstanding = RoaringTreemap::new();
    let node_ids: Vec<NodeId> = g
        .node_id_space()
        .reserve(node_count, &nothing_outstanding)?
        .into_iter()
        .map(NodeId::from)
        .collect();
    let rel_ids: Vec<RelationshipId> = g
        .relationship_id_space()
        .reserve(edge_count, &nothing_outstanding)?
        .into_iter()
        .map(RelationshipId::from)
        .collect();
    let mut node_id_cursor = 0usize;
    let mut rel_id_cursor = 0usize;

    let null_ctx = std::ptr::null_mut();
    for token in tokens.iter().take(node_token_count) {
        process_node_token(g, token, &node_ids, &mut node_id_cursor, null_ctx, docs)?;
    }

    for token in tokens.iter().skip(node_token_count).take(rel_token_count) {
        process_edge_token(g, token, &rel_ids, &mut rel_id_cursor, null_ctx, docs)?;
    }

    // Flush delta-plus into base to prevent large dp from slowing subsequent commands
    g.flush_for_bulk();
    Ok(())
}

/// Process bulk insert synchronously with periodic yield for PING handling. `docs` as in
/// [`bulk_insert_sync`].
#[allow(
    clippy::too_many_arguments,
    reason = "the arguments of `bulk_insert_sync` plus the yield context"
)]
fn bulk_insert_sync_yield(
    g: &mut Graph,
    tokens: &[&[u8]],
    node_count: usize,
    edge_count: usize,
    node_token_count: usize,
    rel_token_count: usize,
    raw_ctx: *mut raw::RedisModuleCtx,
    docs: &mut IndexDocs,
) -> Result<(), String> {
    // A bulk command has no `Pending`, so the whole command is one batch: opened
    // with this write version, checked when it is published.
    // Reserved once, before anything is created, so nothing is outstanding.
    let nothing_outstanding = RoaringTreemap::new();
    let node_ids: Vec<NodeId> = g
        .node_id_space()
        .reserve(node_count, &nothing_outstanding)?
        .into_iter()
        .map(NodeId::from)
        .collect();
    let rel_ids: Vec<RelationshipId> = g
        .relationship_id_space()
        .reserve(edge_count, &nothing_outstanding)?
        .into_iter()
        .map(RelationshipId::from)
        .collect();
    let mut node_id_cursor = 0usize;
    let mut rel_id_cursor = 0usize;

    for token in tokens.iter().take(node_token_count) {
        process_node_token(g, token, &node_ids, &mut node_id_cursor, raw_ctx, docs)?;
        // Yield to let Redis process PING from other clients
        unsafe { maybe_yield(raw_ctx) };
    }

    for token in tokens.iter().skip(node_token_count).take(rel_token_count) {
        process_edge_token(g, token, &rel_ids, &mut rel_id_cursor, raw_ctx, docs)?;
        unsafe { maybe_yield(raw_ctx) };
    }

    // Flush delta-plus into base to prevent O(N²) dp accumulation across commands
    g.flush_for_bulk();
    Ok(())
}

/// Parse one of `GRAPH.BULK`'s four count arguments the way C's
/// `RedisModule_StringToLongLong` (`string2ll`) does — canonical decimal only.
///
/// Negatives are the one deliberate divergence: C accepts them, truncates to `uint`, and
/// reports the original value back. Refusing them keeps a nonsense count from ever
/// reaching a reservation.
fn parse_count(s: &str) -> Option<usize> {
    // The empty string, which `string2ll` rejects on its length check.
    if s.is_empty() {
        return None;
    }
    // Any non-digit byte anywhere: sign (`+10`, `-5`), radix point and exponent (`1.5`,
    // `1e1`), hex (`0x0a`), leading or trailing space. `string2ll` gets this from its
    // digit-only scan plus its "not all bytes were used" check.
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Leading zeros (`010`, `00`): `string2ll` special-cases a lone `0`, then requires the
    // first digit to be 1-9.
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    // Through `i64` so the accepted range is `string2ll`'s and not `usize`'s — 2^63 is 19
    // canonical digits that C rejects.
    usize::try_from(s.parse::<i64>().ok()?).ok()
}

/// Bytes an edge record spends on its endpoints before any properties: the two
/// `read_u64_ne` reads at the top of `process_edge_token`'s loop. Node records have no
/// such fixed part.
const EDGE_ENDPOINTS_LEN: usize = 16;

/// Largest number of records `token` can describe, from the same arithmetic its reader uses.
///
/// Every property occupies at least its 1-byte type marker — `BI_NULL` is exactly that, and
/// the bulk loader emits it for every empty CSV field — so a record costs at least
/// `endpoints_len + P` bytes, where `P` is the property count in the token header. A node
/// token whose header declares no properties describes no records at all: its record body is
/// empty, so `process_node_token`'s `while idx < data.len()` loop never runs.
///
/// Parsing the header here also validates its identifier lengths before any graph state is
/// touched, which is the order C uses (`_BulkInsert_ValidateTokens` in `bulk_insert.c`).
fn max_records(
    token: &[u8],
    entity: &str,
    endpoints_len: usize,
) -> Result<usize, String> {
    let mut idx = 0;
    let (_, prop_names) = parse_header(token, &mut idx, entity)?;
    let per_record = endpoints_len + prop_names.len();
    if per_record == 0 {
        return Ok(0);
    }
    Ok(token.len().saturating_sub(idx) / per_record)
}

pub fn graph_bulk_insert(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    if args.len() < 3 {
        return Err(ValkeyError::WrongArity);
    }

    // Contexts that cannot block run inline, with RM_Yield so Redis still handles PING
    // between tokens — see `must_run_inline` for the flag set and why each one is in it.
    //
    // Decided up front, before the argument vector is consumed, so the background path
    // can hold the arguments while they are still to hand.
    let inline = must_run_inline(ctx);

    // Hold everything after the command name for replication (see `HeldArgs`). No
    // inspection or reassembly: the argument vector is already exactly what has to be
    // propagated, in order. Only the background path needs it — the inline path
    // replicates verbatim off the real command context — and holding is not free,
    // since each string is trimmed as it is held.
    let held = (!inline).then(|| HeldArgs::hold(&args));

    let mut args = args.into_iter().skip(1);
    let key_str = args.next_arg()?;

    // Check for BEGIN token
    let next = args.next_str()?;
    let (begin, node_count_str) = if next == "BEGIN" {
        (true, args.next_str()?)
    } else {
        (false, next)
    };

    // Resolve the graph without writing to the keyspace yet: reading the key first keeps
    // the argument errors below from reporting ahead of "already exists" / "empty key",
    // which is the order C uses (it retrieves the GraphContext before parsing the counts).
    // Creating nothing until the whole batch has been validated is what lets a rejected
    // batch leave no key behind, so the client can re-run the corrected one instead of
    // tripping the "already exists" guard. The key handle is scoped to this block so the
    // creation below — and `discard_created_graph` on the failure paths — can re-open the
    // key without a second live handle to it.
    let existing = {
        let key = ctx.open_key_writable(&key_str)?;
        let found = key
            .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
            .map_err(wrong_type_compat)?
            .cloned();
        if begin {
            if found.is_some() {
                return Err(ValkeyError::String(format!(
                    "Graph with name '{key_str}' cannot be created, as key '{key_str}' already exists."
                )));
            }
        } else if found.is_none() {
            return Err(ValkeyError::Str("ERR Invalid graph operation on empty key"));
        }
        found
    };

    // Parse counts
    let node_count =
        parse_count(node_count_str).ok_or(ValkeyError::Str("Error parsing node count."))?;
    let edge_count =
        parse_count(args.next_str()?).ok_or(ValkeyError::Str("Error parsing relation count."))?;
    let node_token_count =
        parse_count(args.next_str()?).ok_or(ValkeyError::Str("Error parsing node token count."))?;
    let rel_token_count = parse_count(args.next_str()?)
        .ok_or(ValkeyError::Str("Error parsing relation token count."))?;

    // Collect remaining binary token args
    let token_strings: Vec<ValkeyString> = args.collect();
    if token_strings.len() != node_token_count + rel_token_count {
        return Err(ValkeyError::Str(
            "Bulk insert format error, token count mismatch.",
        ));
    }

    //--------------------------------------------------------------------------
    // Bound the declared counts by what the payload can describe.
    //
    // `node_count` and `edge_count` are pure client input, and they size a `Vec` of ids
    // directly in the two `IdSpace::reserve` calls this command reaches. Unbounded, that is a
    // crash: `GRAPH.BULK g BEGIN 9223372036854775807 0 0 0` carries no payload at all, and
    // the capacity overflow aborted the whole process (#2426). Below the overflow threshold
    // it is a memory-amplification vector, since the reservation really happens.
    //
    // The sections are positional — the first `node_token_count` tokens hold nodes and the
    // rest hold edges, the same split `bulk_insert_sync` iterates with — so each count is
    // bounded by the records its own section describes.
    //--------------------------------------------------------------------------
    // A malformed header reports exactly what it reports when the insert itself trips over
    // it below — only sooner, before any graph state exists to roll back.
    let header_err = |e: String| ValkeyError::String(format!("ERR bulk insert failed: {e}"));
    let (node_tokens, rel_tokens) = token_strings.split_at(node_token_count);

    let mut node_ceiling = 0usize;
    for token in node_tokens {
        node_ceiling += max_records(token.as_slice(), "Label name", 0).map_err(header_err)?;
    }
    if node_count > node_ceiling {
        return Err(ValkeyError::String(format!(
            "Bulk insert format error, declared node count {node_count} exceeds the \
             {node_ceiling} node records the payload describes."
        )));
    }

    let mut edge_ceiling = 0usize;
    for token in rel_tokens {
        edge_ceiling += max_records(token.as_slice(), "Relationship type", EDGE_ENDPOINTS_LEN)
            .map_err(header_err)?;
    }
    if edge_count > edge_ceiling {
        return Err(ValkeyError::String(format!(
            "Bulk insert format error, declared relation count {edge_count} exceeds the \
             {edge_ceiling} edge records the payload describes."
        )));
    }

    // Every argument checks out, so it is safe to put a graph in the keyspace.
    let graph = if let Some(g) = existing {
        g
    } else {
        // Created under C's name and stored at the key rebuilt from it, not at
        // the key the command addressed — see `c_graph_key`.
        let created_at = c_graph_key(ctx, &key_str);
        let key = ctx.open_key_writable(&created_at)?;
        let name = c_graph_name(&key_str);
        let g = Arc::new(RwLock::new(ThreadedGraph::new(
            *CONFIGURATION_CACHE_SIZE.lock(ctx) as usize,
            &name,
        )));
        key.set_value(&GRAPH_TYPE, g.clone())
            .map_err(wrong_type_compat)?;
        register_graph(ctx, KeyName::new(created_at.as_slice()), g.clone());
        g
    };

    // Run inline on this thread; `inline` is decided above, before the arguments were
    // consumed. Replication here is verbatim: this is the real command context, so
    // `ctx->client->argv` is the client's own vector.
    if inline {
        let tokens: Vec<&[u8]> = token_strings.iter().map(ValkeyString::as_slice).collect();
        let tg = graph.write();
        let mut fork = tg.graph.fork();
        let mut docs = IndexDocs::default();
        let result = bulk_insert_sync_yield(
            &mut fork,
            &tokens,
            node_count,
            edge_count,
            node_token_count,
            rel_token_count,
            ctx.ctx,
            &mut docs,
        );
        // The commit joins the token result rather than sitting in the `Ok` arm
        // below. `commit` validates before publishing, and returning its refusal
        // straight to the caller skipped the whole error arm — so a `BEGIN` that
        // failed validation left the graph key it had just created registered and
        // empty, with no insert in it and nothing to remove it.
        //
        // The version is validated *before* the documents are published, and
        // then again by `commit`. The documents go to RediSearch, which is not
        // MVCC and has no version to throw away: once published they survive a
        // rolled-back fork, and bulk cannot take them back — removing an edge's
        // document wants its src and dst (`IndexDocs::edge_removes`), which bulk
        // does not collect. Asking first costs one walk of a roaring
        // bitmap on a path that has just parsed a whole payload, and is the only
        // ordering where a refusal leaves nothing behind. (`commit` cannot find
        // this version stale: it was forked under the write lock held here.)
        let result = result.and_then(|()| {
            fork.validate().map_err(|e| e.to_string())?;
            fork.commit_index_docs(&mut docs)
                .map_err(|e| e.to_string())?;
            tg.graph
                .commit(fork)
                .map(|_published| ())
                .map_err(|e| e.to_string())
        });
        return match result {
            Ok(()) => {
                ctx.replicate_verbatim();
                let reply = format!("{node_count} nodes created, {edge_count} edges created");
                Ok(ValkeyValue::SimpleString(reply))
            }
            Err(e) => {
                drop(tg);
                if begin {
                    discard_created_graph(ctx, &key_str, &graph);
                }
                Err(ValkeyError::String(format!("ERR bulk insert failed: {e}")))
            }
        };
    }

    // Block the client and process on a background thread so the main
    // Redis thread stays free to handle PING and other commands.
    //
    // The background thread commits and replicates long after Redis authorized the
    // command here, so escalation must re-authorize it against the pause state and role
    // that are live then (#2371) — unless this insert arrived over the replication link,
    // in which case it mirrors a write the master already committed and rejecting it
    // would diverge us. Decided here, on the main thread, because the worker's detached
    // context cannot see REPLICATED.
    //
    // `must_run_inline` (#2420, widened to C's full dispatcher set in #2421) routes
    // REPLICATED and LOADING inline, so neither reaches this worker. ASYNC_LOADING is
    // the exception: it is in C's *authorization* bypass but in neither C's dispatcher
    // predicate nor ours, so such a batch still spawns a worker — and that worker can
    // escalate after the loading window has closed, where a live read would reject a
    // write that was already authorized and persisted.
    //
    // Narrower than C, deliberately: C bypasses authorization wholesale on
    // ASYNC_LOADING, dropping the pause check with it. This worker does replicate
    // (phase 2 below), so it keeps `replicates: true` and only waives the role check.
    let facts = WriteFacts {
        replicates: true,
        originated_here: !ctx.get_flags().contains(ContextFlags::ASYNC_LOADING),
    };
    let bc = unsafe { BlockedClient::new(ctx.ctx) };
    let token_data: Vec<Vec<u8>> = token_strings
        .iter()
        .map(|rs| rs.as_slice().to_vec())
        .collect();
    let mut held = held.expect("held on the background path, which is the only path here");
    // The key the graph is stored at now, which the worker asks about again before it
    // publishes: the addressed key for an existing graph, C's name for one this batch
    // created (see `c_graph_key`).
    let admitted = if begin {
        KeyName::new(c_graph_key(ctx, &key_str).as_slice())
    } else {
        KeyName::new(key_str.as_slice())
    };
    // For the cleanup path, which takes the graph this batch created back out.
    let key_bytes: Vec<u8> = key_str.as_slice().to_vec();
    spawn(
        move || {
            let ts_ctx = unsafe { ffi::get_thread_safe_context(bc.inner) };
            // Build, commit and replicate under one session, which releases its locks
            // when this block ends — before the client is unblocked below.
            // A loop only to run the insert again if an inline writer commits while
            // phase 1 builds (see the escalation below); every other path breaks.
            //
            // The retry is bounded, like `execute_query_write`'s: after a few stale
            // builds, or one that took long, the insert runs as a writer from the
            // start — the GIL and write lock held for the whole build, as in C — so
            // a steady stream of inline writes cannot starve it.
            let mut stale_runs = 0;
            let mut as_writer = false;
            let result: Result<(), String> = 'phase: loop {
                let attempt_start = Instant::now();
                let session = if as_writer {
                    match QuerySession::begin_writer_checked(&graph, facts) {
                        Ok(session) => session,
                        Err(e) => break 'phase Err(e.to_string()),
                    }
                } else {
                    let session = QuerySession::begin_with(&graph, facts);
                    // As a `GRAPH.QUERY` write is: if the batch stages no RediSearch
                    // document, it runs beside the readers to its publish (below).
                    session.allow_concurrent_write();
                    session
                };
                // Phase 1: build the new version into a private fork. As a reader (every
                // run but an escalated one) that is GIL-free, and forking takes nothing,
                // so an inline writer is never refused because this insert is building;
                // phase 2's escalation checks whether one committed meanwhile. An
                // escalated run is already a writer and builds under the GIL and the
                // write lock, so there is nothing to check. Every early exit below drops
                // the fork with the session — there is nothing else to release.
                let mut fork = session.write_version();
                let mut docs = IndexDocs::default();
                let tokens: Vec<&[u8]> = token_data.iter().map(std::vec::Vec::as_slice).collect();
                let inserted = bulk_insert_sync(
                    &mut fork,
                    &tokens,
                    node_count,
                    edge_count,
                    node_token_count,
                    rel_token_count,
                    &mut docs,
                );
                if let Err(e) = inserted {
                    break 'phase Err(format!("ERR bulk insert failed: {e}"));
                }
                // Phase 2: commit + replicate. A batch on a graph with no Fulltext or
                // Vector index staged no RediSearch document (`docs` holds only the
                // native index's tuples), so nothing it did is visible before it
                // publishes: it becomes a concurrent writer, takes no write lock, and
                // keeps the readers going. Otherwise it escalates to a writer, so the
                // commit Arc-swap happens under the GIL and stays fork-safe (#452);
                // escalation takes the global lock before the write lock, never the
                // reverse (#726).
                if let Err(e) = session.upgrade_to_write(Some(&mut fork), !docs.is_empty()) {
                    // An inline writer committed while phase 1 built: nothing was
                    // published, so build again on top of its version.
                    if session.is_stale() {
                        as_writer = rerun_as_writer(&mut stale_runs, attempt_start.elapsed());
                        continue 'phase;
                    }
                    break 'phase Err(e.to_string());
                }
                if session.is_concurrent_writer() {
                    // Published as a `GRAPH.QUERY` concurrent write is (`finish_write`):
                    // under the GIL, for the publish alone, which `publish_concurrent`
                    // takes and re-authorizes the write under. `commit_concurrent`
                    // refuses the version if another writer published since phase 1
                    // forked, or a Fulltext or Vector index appeared; the batch then
                    // builds again. Replicated under the same GIL hold, so no later
                    // write reaches a replica ahead of it.
                    if let Err(e) = fork.apply_index_writes(&mut docs) {
                        break 'phase Err(e.to_string());
                    }
                    let published = session.publish_concurrent(|tg| {
                        let live = key_of_write(&Context::new(ts_ctx), &graph, &admitted)?;
                        tg.graph.commit_concurrent(fork)?;
                        // SAFETY: as for the writer's replication below; the GIL is held
                        // for the closure.
                        unsafe {
                            if live != admitted {
                                held.rekey(live.as_bytes());
                            }
                            held.replicate(ts_ctx);
                        }
                        Ok(())
                    });
                    match published {
                        Ok(()) => break 'phase Ok(()),
                        Err(WriteAbort::Stale | WriteAbort::NeedsWriteLock) => {
                            as_writer = rerun_as_writer(&mut stale_runs, attempt_start.elapsed());
                            continue 'phase;
                        }
                        Err(e) => break 'phase Err(e.to_string()),
                    }
                }
                // The batch was admitted on the main thread, and a `RENAME`, `MOVE`
                // or `FLUSHALL` may have run since; the registry check above only says
                // that some key holds the graph, not which. Ask for the key, before anything is published: the index documents
                // below cannot be taken back.
                let live = match key_of_write(&Context::new(ts_ctx), &graph, &admitted) {
                    Ok(live) => live,
                    Err(abort) => break 'phase Err(abort.to_string()),
                };
                // Publish the index documents inside the writer scope, matching
                // `CommitOp`: the index is not MVCC, so readers must be excluded while
                // it is mutated, and a read query holds L1-read for its whole session.
                // Published in phase 1 instead, a concurrent reader could see documents
                // for entities that exist only in this uncommitted fork and get ids it
                // cannot resolve against its own snapshot.
                //
                // Every token has succeeded by now, so nothing reaches the index for an
                // insert that later rolls back. For a run that built as a reader the cost
                // is a GIL hold proportional to the number of indexed rows — paid only
                // when the graph actually has an index, since `docs` is otherwise empty;
                // an escalated run holds the GIL for the whole build anyway.
                //
                // Validated before publishing, as on the inline path above and
                // for the same reason: RediSearch is not MVCC, so a document
                // published here outlives the fork that `commit` would refuse,
                // and nothing can take it back.
                if let Err(e) = fork.validate() {
                    break 'phase Err(e.to_string());
                }
                if let Err(e) = fork.commit_index_docs(&mut docs) {
                    break 'phase Err(e.to_string());
                }
                if let Err(e) = session
                    .with_graph_mut(|tg| tg.graph.commit(fork))
                    .expect("writer mode after upgrade_to_write")
                {
                    break 'phase Err(e.to_string());
                }
                // Replicate the client's own argument strings.
                //
                // `RM_ReplicateVerbatim` cannot be used from here. It propagates
                // `ctx->client->argv`, and a thread-safe context's client is a *fake*
                // pooled one — Redis substitutes it because a real client is main-thread
                // state ("we can't access it safely from another thread, so we use a
                // fake client here"). It carries no argv, so the verbatim call that used
                // to be here propagated a zero-argument command: replicas skipped the
                // frame and the AOF became unparseable (#2347). Redis only ever binds
                // the real client to a context on the main thread, so from a worker
                // there is no argv to replicate from, by construction.
                //
                // `RM_Replicate` takes an explicit vector instead, which is also what C
                // does when it replicates off the main thread (`QueryCtx_Replicate`).
                // Passing `held` — the arguments as the client sent them — keeps this
                // equivalent to verbatim in both respects that matter: the propagated
                // bytes are the client's own, and propagation only increments refcounts
                // rather than copying the payload.
                //
                // Deliberately still inside the writer session: commit and replicate
                // have to stay atomic against other writers, or a later query could
                // replicate ahead of this batch and reach the replica referencing nodes
                // it has not created yet. Releasing the session flushes the propagation.
                //
                // Replay is deterministic — bulk assigns ids sequentially from the
                // current reserved counts, and the replica parses identical token bytes
                // in identical order.
                //
                // Under the key the graph lives at now. Replicated under the one the
                // client named after a `RENAME`, a `BEGIN` created the graph again at
                // that key on the replica, and an append was refused there as an
                // empty key.
                // SAFETY: `ts_ctx` is this worker's context, every entry of `held.argv`
                // is a string this closure owns a reference to, and the session holds
                // the GIL.
                unsafe {
                    if live != admitted {
                        held.rekey(live.as_bytes());
                    }
                    held.replicate(ts_ctx);
                }
                break 'phase Ok(());
            };
            match result {
                Ok(()) => {
                    let reply = format!("{node_count} nodes created, {edge_count} edges created");
                    let c_reply = std::ffi::CString::new(reply).expect("reply has no NUL bytes");
                    raw::reply_with_simple_string(ts_ctx, c_reply.as_ptr());
                }
                Err(msg) => {
                    if begin {
                        // The session — and with it the GIL — is gone by now, so
                        // retake the GIL for this keyspace write.
                        let _gil = hold_gil();
                        let cleanup_ctx = Context::new(ts_ctx);
                        // `create_string` is `CString::new(..).unwrap()`, so a key
                        // holding an interior NUL aborted the process here (#2490) —
                        // the one constructor that cannot carry the bytes this path
                        // deliberately captured. ptr+len carries them.
                        let key_name =
                            ValkeyString::create_from_slice(ts_ctx, key_bytes.as_slice());
                        discard_created_graph(&cleanup_ctx, &key_name, &graph);
                    }
                    let cerr = ffi::sanitise_error(msg);
                    unsafe { ffi::reply_error(ts_ctx, cerr.as_ptr()) };
                }
            }
            drop(bc);
            unsafe { ffi::free_thread_safe_context(ts_ctx) };
        },
        None,
    );
    Ok(ValkeyValue::NoReply)
}
