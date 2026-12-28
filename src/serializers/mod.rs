use arcstr::ArcStr;
pub mod buffered_io;
pub mod decoder;
pub mod encoder;

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::sync::{Arc, LazyLock};

use graph::entity_type::EntityType;
use graph::graph::attribute_store::{AttrNameMap, AttributeStore};
use graph::graph::constraint::{Constraint, ConstraintStatus, ConstraintType};
use graph::graph::graph::Graph;
use graph::graph::graphblas::serialization::{
    Decode, Encode, Reader, Writer, index_field_type, read_cstring, read_cstring_bytes,
    vec_for_entries,
};
use graph::graph::graphblas::tensor::Tensor;
use graph::graph::graphblas::versioned_matrix::VersionedMatrix;
use graph::index::text_index_options::PHONETIC_OFF;
use graph::index::{
    Field, IndexInfo, IndexType, TextIndexOptions, VectorIndexOptions, is_supported_language,
};
use parking_lot::{Mutex, RwLock};
use roaring::RoaringTreemap;

use crate::graph_core::ThreadedGraph;
use crate::graph_registry::{DbKey, KeyName};

/// RDB encoding version written, and the newest one the decoder loads: C FalkorDB's v20.
///
/// v20 is v19 (buffered IO with type tags) plus a CCH index payload, which C writes only for
/// a graph that has a CCH index. This module never writes that payload, so what it writes is
/// v19's layout stamped 20; a key carrying the payload is refused, as this module has no CCH
/// index. See `decoder::decode_payload_directory`.
pub const ENCODING_VERSION: i32 = 20;

/// The oldest encoding version the decoder loads: v19, the layout v20 extends. C decodes
/// older versions with separate decoders, which this module does not have.
pub const DECODE_MIN_VERSION: i32 = 19;

/// Global state for virtual key management during RDB save.
pub static VKEY_STATE: std::sync::LazyLock<Mutex<VirtualKeyState>> =
    std::sync::LazyLock::new(|| Mutex::new(VirtualKeyState::new()));

/// One key's slice of a multi-key graph being saved.
pub struct KeySlice {
    /// The graph's own key, in the database the slice's key is in. Written into every
    /// key's header.
    pub graph_name: KeyName,
    pub payloads: Vec<PayloadEntry>,
}

/// Graphs are only unique per database, so the RDB bookkeeping that tracks a graph by
/// name across several callbacks qualifies the name with the database, here and in
/// [`DecodeState`] (#2782): a save or load can hold two graphs of the same name at once.
pub struct VirtualKeyState {
    /// (db, key name) → the slice this save assigned that key: the graph's own
    /// key carries slice 0, each virtual key one of the rest.
    pub vkey_map: HashMap<DbKey, KeySlice>,
    /// (db, graph name) → the graph's virtual key names, all in that db.
    pub graph_vkeys: HashMap<DbKey, Vec<KeyName>>,
}

impl VirtualKeyState {
    pub fn new() -> Self {
        Self {
            vkey_map: HashMap::new(),
            graph_vkeys: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.vkey_map.clear();
        self.graph_vkeys.clear();
    }
}

/// Global state for multi-key graph decoding.
pub static DECODE_STATE: LazyLock<Mutex<DecodeState>> =
    LazyLock::new(|| Mutex::new(DecodeState::new()));

/// Tracks pending multi-key graph loads.
/// Every map is keyed by a database and a name, so that an RDB holding the same
/// name in two databases does not fold their slices into one graph: the graph's
/// name for `pending` and `finalized`, the Redis key's for `placeholders` and
/// `meta_keys`.
pub struct DecodeState {
    pub pending: HashMap<DbKey, PendingGraph>,
    /// Placeholder `Arc<RwLock<ThreadedGraph>>` values returned by `graph_rdb_load`
    /// for multi-key graphs. Used to replace the placeholder's inner graph
    /// with the finalized graph once all keys are loaded.
    pub placeholders: HashMap<DbKey, Arc<RwLock<ThreadedGraph>>>,
    /// Finalized graphs ready to be picked up by graph_rdb_load or
    /// the finalize_pending_graphs callback.
    pub finalized: HashMap<DbKey, Graph>,
    /// Redis keys this load has identified as virtual keys: every key of a
    /// multi-key graph other than the one the graph itself is stored under.
    /// They carry a slice of the graph rather than a graph of their own, so
    /// once the load finishes they are bookkeeping and must leave the
    /// keyspace.
    ///
    /// This is C's `GraphDecodeContext` meta-key list: `decode_graph.c`
    /// records every key it decodes whose name differs from the graph's, and
    /// `_ClearKeySpaceMetaKeys(ctx, /*decode=*/true)` deletes exactly those.
    /// Recording the names is what lets the cleanup name its own keys instead
    /// of guessing which keys in the keyspace look like its own — the guess
    /// (a `__placeholder` name prefix) deleted user graphs that chose such a
    /// name, since the name is the client's to pick (#2773).
    pub meta_keys: Vec<DbKey>,
    /// Whether an RDB file is being loaded, as opposed to single keys being restored.
    pub loading_file: bool,
}

pub struct PendingGraph {
    /// The graph's keys not yet decoded in full.
    pub keys_remaining: u64,
    pub cache_size: usize,
    pub header: Header,
    pub schema: Schema,
    /// The graph's one attribute dictionary, carried across keys so every key's spans
    /// are decoded against the same numbering.
    pub attrs_name: AttrNameMap,
    pub node_attrs: AttributeStore,
    pub rel_attrs: AttributeStore,
    pub deleted_nodes: RoaringTreemap,
    pub deleted_rels: RoaringTreemap,
    pub label_matrices: Vec<VersionedMatrix<bool>>,
    pub relationship_tensors: Vec<Tensor>,
    pub adj_matrix: VersionedMatrix<bool>,
    pub lbls_matrix: VersionedMatrix<bool>,
}

impl DecodeState {
    pub fn new() -> Self {
        Self {
            pending: HashMap::new(),
            placeholders: HashMap::new(),
            finalized: HashMap::new(),
            meta_keys: Vec::new(),
            loading_file: false,
        }
    }

    /// The start of an RDB file. A client that restored only some of a graph's keys left
    /// that graph begun here: it is not part of the file.
    pub fn begin_file(&mut self) {
        self.clear();
        self.loading_file = true;
    }

    /// Gives `graph_key` the slices of its graph that C saved in database 0.
    ///
    /// C creates every graph's virtual keys in database 0, whichever database holds the
    /// graph. A file holds one database after another, so slices still waiting in database 0
    /// when a key of another database is read are either C's, or of a graph in database 0
    /// that lacks a key: the placeholder in its own key is then still without its graph.
    /// Keys restored one by one come in any order, which says nothing about whose slices
    /// those are.
    pub fn claim_slices_from_db_0(
        &mut self,
        graph_key: &DbKey,
    ) {
        if !self.loading_file || self.pending.contains_key(graph_key) {
            return;
        }
        let in_db_0 = (0, graph_key.1.clone());
        if self.placeholders.contains_key(&in_db_0) && !self.finalized.contains_key(&in_db_0) {
            return;
        }
        if let Some(slices) = self.pending.remove(&in_db_0) {
            self.pending.insert(graph_key.clone(), slices);
        }
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.placeholders.clear();
        self.finalized.clear();
        self.meta_keys.clear();
        self.loading_file = false;
    }
}

pub use graph::graph::graphblas::serialization::{EncodeState, PayloadEntry};

/// Graph header — shared between RDB encode and decode.
pub struct Header {
    pub graph_name: KeyName,
    pub node_count: u64,
    pub edge_count: u64,
    pub deleted_node_count: u64,
    pub deleted_edge_count: u64,
    pub label_count: u64,
    pub relationship_count: u64,
    pub multi_edge: Vec<bool>,
    pub key_count: u64,
}

impl Encode<19> for Header {
    fn encode(
        &self,
        w: &mut dyn Writer,
    ) {
        fn null_terminated(s: &[u8]) -> Vec<u8> {
            s.iter().copied().chain(std::iter::once(0)).collect()
        }

        w.write_buffer(&null_terminated(self.graph_name.as_bytes()));
        w.write_unsigned(self.node_count);
        w.write_unsigned(self.edge_count);
        w.write_unsigned(self.deleted_node_count);
        w.write_unsigned(self.deleted_edge_count);
        w.write_unsigned(self.label_count);
        w.write_unsigned(self.relationship_count);

        for &me in &self.multi_edge {
            w.write_unsigned(u64::from(me));
        }

        w.write_unsigned(self.key_count);
    }
}

impl Decode<19> for Header {
    fn decode(r: &mut dyn Reader) -> Result<Self, String> {
        let graph_name = KeyName::new(&read_cstring_bytes(r)?);

        let node_count = r.read_unsigned()?;
        let edge_count = r.read_unsigned()?;
        let deleted_node_count = r.read_unsigned()?;
        let deleted_edge_count = r.read_unsigned()?;
        let label_count = r.read_unsigned()?;
        let relationship_count = r.read_unsigned()?;
        // One flag per relationship type, 8 bytes each in C's layout. The count is not capped:
        // a graph may have any number of types, and its own encoding must decode. A count the
        // payload cannot hold is refused; `vec_for_entries` says how much is reserved.
        let mut multi_edge = vec_for_entries(r, "relationship type", relationship_count, 8)?;
        for _ in 0..relationship_count {
            let flag = r.read_unsigned()?;
            multi_edge.push(flag != 0);
        }

        let key_count = r.read_unsigned()?;

        Ok(Self {
            graph_name,
            node_count,
            edge_count,
            deleted_node_count,
            deleted_edge_count,
            label_count,
            relationship_count,
            multi_edge,
            key_count,
        })
    }
}

impl Header {
    /// `graph_name` is the *Redis key* the graph is being written under, not
    /// `Graph::name()`.
    ///
    /// The two agree at creation and diverge on RENAME: C's
    /// `GraphContext_Rename` re-points `gc->graph_name` at the new key, while
    /// here nothing updates the name inside the versioned `Graph`. The name in
    /// this header is what the decoder keys its per-graph state by and what it
    /// compares each key against to tell the graph's own key from its virtual
    /// keys, so a stale one made a renamed multi-key graph load into state
    /// nobody looked up — it came back empty and its key was gone.
    pub fn from_graph(
        graph: &Graph,
        graph_name: &KeyName,
        key_count: u64,
    ) -> Self {
        Self {
            graph_name: graph_name.clone(),
            node_count: graph.node_count(),
            edge_count: graph.relationship_count(),
            deleted_node_count: graph.deleted_nodes().len(),
            deleted_edge_count: graph.deleted_relationships().len(),
            label_count: graph.label_matrices().len() as u64,
            relationship_count: graph.relationship_tensors().len() as u64,
            multi_edge: graph
                .relationship_tensors()
                .iter()
                .map(Tensor::has_multi_edge)
                .collect(),
            key_count,
        }
    }
}

/// Graph schema — shared between RDB encode and decode.
pub struct Schema {
    pub attribute_names: Vec<ArcStr>,
    pub node_labels: Vec<ArcStr>,
    pub relationship_types: Vec<ArcStr>,
    pub indexes: Vec<IndexInfo>,
    pub constraints: Vec<Constraint>,
}

fn null_terminated(s: &str) -> Vec<u8> {
    s.as_bytes()
        .iter()
        .copied()
        .chain(std::iter::once(0))
        .collect()
}

impl Encode<19> for Schema {
    fn encode(
        &self,
        w: &mut dyn Writer,
    ) {
        // --- Attribute keys ---
        w.write_unsigned(self.attribute_names.len() as u64);
        for name in &self.attribute_names {
            w.write_buffer(&null_terminated(name));
        }

        // --- Node schemas ---
        w.write_unsigned(self.node_labels.len() as u64);
        for (i, label) in self.node_labels.iter().enumerate() {
            w.write_unsigned(i as u64);
            w.write_buffer(&null_terminated(label));

            // Only include NODE indexes here — edge indexes are
            // encoded under the relationship-schema block below.
            // Without the entity_type filter, an edge index on a
            // type whose name collides with a node label would be
            // written as if it belonged to the node schema.
            let label_indices: Vec<&IndexInfo> = self
                .indexes
                .iter()
                .filter(|info| {
                    info.label.as_str() == label.as_str() && info.entity_type != "RELATIONSHIP"
                })
                .collect();
            encode_schema_index_block(w, &label_indices);

            // Constraints for this node label
            let label_constraints: Vec<&Constraint> = self
                .constraints
                .iter()
                .filter(|c| c.entity_type == EntityType::Node && c.label.as_str() == label.as_str())
                .collect();
            encode_constraint_block(w, &label_constraints, &self.attribute_names);
        }

        // --- Relation schemas ---
        // Symmetric to the node block: write the edge-index blob for
        // each relationship type so indexes survive RDB save/reload.
        // Matches FalkorDB C's `_RdbSaveSchema`, which uses a single
        // codepath for node and edge schemas.
        w.write_unsigned(self.relationship_types.len() as u64);
        for (i, type_name) in self.relationship_types.iter().enumerate() {
            w.write_unsigned(i as u64);
            w.write_buffer(&null_terminated(type_name));

            let type_indices: Vec<&IndexInfo> = self
                .indexes
                .iter()
                .filter(|info| {
                    info.label.as_str() == type_name.as_str() && info.entity_type == "RELATIONSHIP"
                })
                .collect();
            encode_schema_index_block(w, &type_indices);

            // Constraints for this relationship type
            let type_constraints: Vec<&Constraint> = self
                .constraints
                .iter()
                .filter(|c| {
                    c.entity_type == EntityType::Relationship
                        && c.label.as_str() == type_name.as_str()
                })
                .collect();
            encode_constraint_block(w, &type_constraints, &self.attribute_names);
        }
    }
}

/// Write the `has_index + [language/stopwords/fields]` block that
/// lives inside a schema entry. Shared by the node and relation
/// encode paths so the two can't drift; the matching decoder is
/// `decode_schema_entry`.
fn encode_schema_index_block(
    w: &mut dyn Writer,
    infos: &[&IndexInfo],
) {
    let has_index = !infos.is_empty();
    w.write_unsigned(u64::from(has_index));
    if !has_index {
        return;
    }

    let language = infos
        .first()
        .and_then(|info| info.language.as_ref())
        .map_or("english", |l| l.as_str());
    w.write_buffer(&null_terminated(language));

    let stopwords: Vec<&str> = infos
        .first()
        .and_then(|info| info.stopwords.as_ref())
        .map_or_default(|sw| sw.iter().map(arcstr::ArcStr::as_str).collect());
    w.write_unsigned(stopwords.len() as u64);
    for sw in &stopwords {
        w.write_buffer(&null_terminated(sw));
    }

    // Pair each field with the attribute name it indexes. `f.name` is the
    // *RediSearch* field name, which carries a type prefix (`range:age`,
    // `vector:embedding`); C writes the bare attribute name and encodes the type
    // in the separate word below. Writing the prefixed name crashed C on load:
    // its `_RdbLoadConstraint` asks for the exact-match index supporting a UNIQUE
    // constraint, found none under `name` because ours was called `range:name`,
    // and dereferenced the NULL that `Constraint_New` returned.
    let all_fields: Vec<_> = infos
        .iter()
        .flat_map(|info| {
            info.field_order.iter().filter_map(move |attr| {
                info.fields
                    .get(attr)
                    .map(|fields| fields.iter().map(move |f| (attr, f)))
            })
        })
        .flatten()
        .collect();
    w.write_unsigned(all_fields.len() as u64);
    for (attr, f) in &all_fields {
        w.write_buffer(&null_terminated(attr));

        let field_type = match f.ty {
            IndexType::Fulltext => index_field_type::INDEX_FLD_FULLTEXT,
            IndexType::Range => {
                index_field_type::INDEX_FLD_NUMERIC
                    | index_field_type::INDEX_FLD_STR
                    | index_field_type::INDEX_FLD_GEO
            }
            IndexType::Vector => index_field_type::INDEX_FLD_VECTOR,
        };
        w.write_unsigned(field_type);

        let opts = f.options();
        w.write_double(opts.and_then(|o| o.weight).unwrap_or(1.0));
        w.write_unsigned(u64::from(opts.and_then(|o| o.nostem).unwrap_or(false)));
        // The field is the code, so this is no longer a conversion. It used to
        // map a `bool` to "dm:en", which meant a C-written `dm:fr` came back
        // out of a Rust round trip as `dm:en`.
        // Off is written as C writes it, "no": C enables phonetic matching for any
        // other string, so an empty one turned it on when C loaded our RDB.
        let phonetic = opts
            .and_then(|o| o.phonetic.clone())
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| PHONETIC_OFF.to_owned());
        w.write_buffer(&null_terminated(&phonetic));

        if field_type & index_field_type::INDEX_FLD_VECTOR != 0
            && let Some(vopts) = f.vector_options()
        {
            w.write_unsigned(vopts.dimension);
            w.write_unsigned(vopts.m.unwrap_or(16) as u64);
            w.write_unsigned(vopts.ef_construction.unwrap_or(200) as u64);
            w.write_unsigned(vopts.ef_runtime.unwrap_or(10) as u64);
            // similarity function, VecSimMetric-encoded:
            // 0 = L2/euclidean (default), 1 = IP, 2 = cosine
            let sim = match vopts.similarity_function.as_deref() {
                Some(s) if s.eq_ignore_ascii_case("ip") => 1u64,
                Some(s) if s.eq_ignore_ascii_case("cosine") => 2u64,
                _ => 0u64,
            };
            w.write_unsigned(sim);
        }
    }
}

/// Write the constraint block for a schema entry, in C's v19 layout.
///
/// Per constraint: `constraint_type` (u64), `field_count` (u64), then one `attr_id` (u64) per
/// field — matching `_RdbSaveConstraint` in `src/serializers/encoder/v19/encode_schema.c` on
/// `master`.
///
/// Two things this deliberately does *not* do, both of which it used to:
///
/// * **No status word.** C never writes one, so a reader expecting it runs one field out of
///   step for the rest of the block. A single constraint could still parse by luck; two could
///   not, so a C-written RDB carrying two constraints was refused outright.
/// * **Only active constraints.** C filters to `CT_ACTIVE` and writes the *filtered* count,
///   which is what makes the status word redundant rather than merely absent: an RDB cannot
///   contain an unfinished constraint. Writing all of them would hand C one we still consider
///   under construction, with no field left to say so.
fn encode_constraint_block(
    w: &mut dyn Writer,
    constraints: &[&Constraint],
    attribute_names: &[ArcStr],
) {
    let active = constraints
        .iter()
        .filter(|c| matches!(c.status, ConstraintStatus::Operational));

    w.write_unsigned(active.clone().count() as u64);
    for c in active {
        let ct = match c.ct {
            ConstraintType::Unique => 0u64,
            ConstraintType::Mandatory => 1u64,
        };
        w.write_unsigned(ct);
        w.write_unsigned(c.properties.len() as u64);
        for prop in &c.properties {
            let attr_id = attribute_names
                .iter()
                .position(|a| a.as_str() == prop.as_str())
                .unwrap_or(0) as u64;
            w.write_unsigned(attr_id);
        }
    }
}

impl Decode<19> for Schema {
    fn decode(r: &mut dyn Reader) -> Result<Self, String> {
        // --- Attribute keys ---
        // Each count comes off the wire before anything checks it: `vec_for_entries` refuses one
        // the payload cannot hold before it reserves room for it.
        let attr_count = r.read_unsigned()?;
        let mut attribute_names = vec_for_entries(r, "attribute name", attr_count, 8)?;
        let mut seen = HashSet::new();
        for _ in 0..attr_count {
            let name = ArcStr::from(read_cstring(r)?);
            // An attribute's id is its place in this list. A name listed twice
            // would give one attribute two ids, and every later attribute the
            // id of the one before it.
            if !seen.insert(name.clone()) {
                return Err(format!("duplicate or out of order attribute name '{name}'"));
            }
            attribute_names.push(name);
        }

        // --- Node schemas ---
        let node_schema_count = r.read_unsigned()?;
        let mut node_labels = vec_for_entries(r, "node schema", node_schema_count, 8)?;
        let mut indexes = Vec::new();
        let mut constraints = Vec::new();
        let mut seen = HashSet::new();
        for id in 0..node_schema_count {
            let (label, info, mut schema_constraints) =
                decode_schema_entry(r, &attribute_names, id, &mut seen)?;
            if let Some(mut info) = info {
                info.label = label.clone();
                info.entity_type = String::from("NODE");
                indexes.push(info);
            }
            for c in &mut schema_constraints {
                c.entity_type = EntityType::Node;
            }
            constraints.extend(schema_constraints);
            node_labels.push(label);
        }

        // --- Relation schemas ---
        // Symmetric to the node block: preserve any `IndexInfo` the
        // encoder wrote and stamp it as RELATIONSHIP so
        // `rebuild_indexes` calls `create_index_sync` with the right
        // entity type.
        let rel_schema_count = r.read_unsigned()?;
        let mut relationship_types =
            vec_for_entries(r, "relationship schema", rel_schema_count, 8)?;
        let mut seen = HashSet::new();
        for id in 0..rel_schema_count {
            let (type_name, info, mut schema_constraints) =
                decode_schema_entry(r, &attribute_names, id, &mut seen)?;
            if let Some(mut info) = info {
                info.label = type_name.clone();
                info.entity_type = String::from("RELATIONSHIP");
                indexes.push(info);
            }
            for c in &mut schema_constraints {
                c.entity_type = EntityType::Relationship;
            }
            constraints.extend(schema_constraints);
            relationship_types.push(type_name);
        }

        Ok(Self {
            attribute_names,
            node_labels,
            relationship_types,
            indexes,
            constraints,
        })
    }
}

/// Decode the label or relationship type with id `expected_id`, its index and
/// its constraints. `seen` holds the names of its kind decoded before it.
///
/// Labels and types are written once each, in id order, and everything else
/// in the payload names them by id: a schema out of place, or a name given
/// twice, is refused.
fn decode_schema_entry(
    r: &mut dyn Reader,
    attribute_names: &[ArcStr],
    expected_id: u64,
    seen: &mut HashSet<ArcStr>,
) -> Result<(ArcStr, Option<IndexInfo>, Vec<Constraint>), String> {
    let schema_id = r.read_unsigned()?;
    let schema_name = ArcStr::from(read_cstring(r)?);
    if schema_id != expected_id || !seen.insert(schema_name.clone()) {
        return Err(format!(
            "duplicate or out of order schema '{schema_name}' (id {schema_id}, expected {expected_id})"
        ));
    }

    let has_index = r.read_unsigned()?;

    let index = if has_index != 0 {
        let language = read_cstring(r)?;

        let sw_count = r.read_unsigned()?;
        let mut stopwords = vec_for_entries(r, "stopword", sw_count, 8)?;
        for _ in 0..sw_count {
            stopwords.push(ArcStr::from(read_cstring(r)?));
        }

        // The language selects RediSearch's stemmer. Index creation refuses one
        // it has none for; so does C here.
        if !is_supported_language(&language) {
            return Err(format!("unsupported index language '{language}'"));
        }

        let field_count = r.read_unsigned()?;
        let mut fields: HashMap<ArcStr, Vec<Arc<Field>>> = HashMap::new();
        let mut field_order: Vec<ArcStr> = Vec::new();
        for _ in 0..field_count {
            let (attr_name, decoded) = decode_index_field(r)?;
            if !fields.contains_key(&attr_name) {
                field_order.push(attr_name.clone());
            }
            fields
                .entry(attr_name)
                .or_default()
                .extend(decoded.into_iter().map(Arc::new));
        }

        Some(IndexInfo {
            label: ArcStr::new(),
            pending: 0,
            progress: 0,
            total: 0,
            fields,
            field_order,
            language: Some(ArcStr::from(language)),
            stopwords: if stopwords.is_empty() {
                None
            } else {
                Some(stopwords)
            },
            // Left empty here: this helper is shared by the node and
            // relation-schema decode blocks and doesn't know which
            // one called it. Each caller stamps the appropriate
            // `entity_type` on the returned info.
            entity_type: String::new(),
        })
    } else {
        None
    };

    let constraint_count = r.read_unsigned()?;
    let mut constraints = vec_for_entries(r, "constraint", constraint_count, 16)?;
    for _ in 0..constraint_count {
        // `encode_constraint_block` writes 0 and 1 only, as C does.
        let ct = match r.read_unsigned()? {
            0 => ConstraintType::Unique,
            1 => ConstraintType::Mandatory,
            other => return Err(format!("invalid constraint: unknown type {other}")),
        };
        // No status field: see `encode_constraint_block`. Both engines write only active
        // constraints, so anything present here is operational by construction.
        // `GRAPH.CONSTRAINT CREATE` and `DROP` take 1 to 255 properties, none
        // twice (C keeps the count in a byte): a constraint outside that could
        // never be dropped.
        let fields_count = r.read_unsigned()?;
        if !(1..=255).contains(&fields_count) {
            return Err(format!(
                "invalid constraint: bad attribute count {fields_count}"
            ));
        }
        let mut properties = vec_for_entries(r, "constraint field", fields_count, 8)?;
        let mut attr_ids = Vec::with_capacity(properties.capacity());
        for _ in 0..fields_count {
            // Compared as read, before any narrowing: an id the dictionary does
            // not have names no attribute.
            let attr_id = r.read_unsigned()?;
            let name = usize::try_from(attr_id)
                .ok()
                .and_then(|i| attribute_names.get(i))
                .ok_or_else(|| format!("invalid constraint: unknown attribute {attr_id}"))?;
            if attr_ids.contains(&attr_id) {
                return Err(format!(
                    "invalid constraint: attribute {attr_id} listed twice"
                ));
            }
            attr_ids.push(attr_id);
            properties.push(name.clone());
        }
        let mut c = Constraint::new(
            ct,
            EntityType::Node, // placeholder, caller stamps entity type
            schema_name.clone(),
            properties,
        );
        // `Constraint::new` starts at `UnderConstruction`, which is right for a constraint
        // being created but wrong for one being loaded — it is already enforced on the data
        // we are reading. C's `_RdbLoadConstraint` does the same thing explicitly.
        c.status = ConstraintStatus::Operational;
        constraints.push(c);
    }

    Ok((schema_name, index, constraints))
}

/// Decode one persisted index field into the fields it stands for.
///
/// The type word is a bitmask. Ours writes one entry per type, but C writes one
/// entry per *attribute* with every type it carries (`IndexField_Init` in C's
/// `index_field.c`): an attribute with a range and a fulltext index is a single
/// `FULLTEXT | NUMERIC | GEO | STR` entry. So every set type becomes a field;
/// keeping only one dropped the other index on a C-written RDB (#3484).
fn decode_index_field(r: &mut dyn Reader) -> Result<(ArcStr, Vec<Field>), String> {
    use index_field_type::{
        INDEX_FLD_FULLTEXT, INDEX_FLD_GEO, INDEX_FLD_NUMERIC, INDEX_FLD_STR, INDEX_FLD_VECTOR,
    };
    const RANGE: u64 = INDEX_FLD_NUMERIC | INDEX_FLD_GEO | INDEX_FLD_STR;

    let name = read_cstring(r)?;
    let field_type = r.read_unsigned()?;
    let weight = r.read_double()?;
    let nostem = r.read_unsigned()? != 0;
    let mut phonetic = read_cstring(r)?;
    // C's "off" (and ours, see the encoder) comes back as our explicit off.
    if phonetic == PHONETIC_OFF {
        phonetic.clear();
    }

    // C refuses the same words (`_RdbLoadIndex`): no type, or a bit it does not know.
    if field_type == 0 || field_type & !(RANGE | INDEX_FLD_FULLTEXT | INDEX_FLD_VECTOR) != 0 {
        return Err(format!(
            "invalid index field type {field_type:#x} for attribute {name}"
        ));
    }

    let is_vector = field_type & INDEX_FLD_VECTOR != 0;
    let is_fulltext = field_type & INDEX_FLD_FULLTEXT != 0;
    let is_range = field_type & RANGE != 0;

    // `name` is the bare attribute name `encode_schema_index_block` writes, as C
    // does, never a prefixed RediSearch field name, so it is used verbatim: an
    // attribute may itself be called `range:x`.

    let vector_options = if is_vector {
        let dimension = r.read_unsigned()?;
        let m = r.read_unsigned()? as usize;
        let ef_construction = r.read_unsigned()? as usize;
        let ef_runtime = r.read_unsigned()? as usize;
        let sim_func = r.read_unsigned()?;
        // None of these is limited here, as in C and as at creation: the vector
        // library refuses an M it cannot hold when the index is rebuilt, which
        // drops that index but keeps the graph, and EF only bounds a search.
        // Zero is kept: `OPTIONS {dimension:0}` is accepted at creation and the
        // index retains it, so it has to round-trip.
        // Inverse of the VecSimMetric encoding above; spellings match what
        // `map_to_index_options` accepts so a rebuilt index round-trips.
        let similarity_function = match sim_func {
            0 => Some("euclidean".to_string()), // VecSimMetric_L2
            1 => Some("ip".to_string()),
            2 => Some("cosine".to_string()),
            other => {
                return Err(format!(
                    "invalid vector index options for attribute {name}: unknown similarity function {other}"
                ));
            }
        };
        Some(VectorIndexOptions {
            dimension,
            similarity_function,
            m: Some(m),
            ef_construction: Some(ef_construction),
            ef_runtime: Some(ef_runtime),
        })
    } else {
        None
    };

    let text_options = if is_fulltext {
        Some(TextIndexOptions {
            weight: Some(weight),
            nostem: Some(nostem),
            phonetic: Some(phonetic),
            language: None,
            stopwords: None,
        })
    } else {
        None
    };

    let cname = CString::new(name.as_str()).map_err(|e| e.to_string())?;
    // The order `CALL db.indexes()` lists them in on both engines.
    let mut fields = Vec::with_capacity(3);
    if is_range {
        fields.push(Field::new(cname.clone(), IndexType::Range, None));
    }
    if is_fulltext {
        fields.push(Field::new(cname.clone(), IndexType::Fulltext, text_options));
    }
    if let Some(vopts) = vector_options {
        fields.push(Field::new_with_vector_options(
            cname,
            IndexType::Vector,
            vopts,
        ));
    }

    Ok((ArcStr::from(name), fields))
}

impl Schema {
    pub fn from_graph(
        graph: &Graph,
        attribute_names: Vec<ArcStr>,
    ) -> Self {
        let node_labels = graph.get_labels().to_vec();
        let relationship_types = graph.get_types().to_vec();
        let indexes = graph.index_info();
        let constraints = graph.constraints().to_vec();

        Self {
            attribute_names,
            node_labels,
            relationship_types,
            indexes,
            constraints,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serializers::buffered_io::{BufferedReader, VecWriter};
    use index_field_type::{
        INDEX_FLD_FULLTEXT, INDEX_FLD_GEO, INDEX_FLD_NUMERIC, INDEX_FLD_STR, INDEX_FLD_VECTOR,
    };

    const RANGE: u64 = INDEX_FLD_NUMERIC | INDEX_FLD_GEO | INDEX_FLD_STR;

    /// A reader over a byte slice has no Redis handle, so a payload that ends between two values
    /// has to be an error at the next read. It used to ask Redis for another chunk through a
    /// null pointer, which killed the server: any `GRAPH.RESTORE` payload cut on a value
    /// boundary did it.
    #[test]
    fn a_slice_that_ends_between_two_values_is_an_error_not_a_crash() {
        let mut w = VecWriter::new();
        w.write_unsigned(7);
        let bytes = w.into_vec();

        let mut r = BufferedReader::from_slice(&bytes);
        assert_eq!(r.read_unsigned().unwrap(), 7);
        let err = r.read_unsigned().unwrap_err();
        assert!(
            err.contains("unexpected end of data"),
            "unexpected error: {err}"
        );
        assert!(BufferedReader::from_slice(&[]).read_buffer().is_err());
    }

    /// The counts in a schema come off the wire before anything checks them, and a client can
    /// send any `GRAPH.RESTORE` payload: a count of `u64::MAX` has to end in an error when the
    /// entries are missing, not in a reservation for that many.
    #[test]
    fn schema_counts_that_the_payload_cannot_back_are_refused() {
        // Each case is the start of a schema ending in a count of `u64::MAX` and nothing after it.
        let counts_then_nothing = |words: &[u64]| {
            let mut w = VecWriter::new();
            for &word in words {
                w.write_unsigned(word);
            }
            w.into_vec()
        };
        // a node schema entry with an index, up to the point its stopword count is read
        let with_index_entry = |tail: &dyn Fn(&mut VecWriter)| {
            let mut w = VecWriter::new();
            w.write_unsigned(0); // attribute count
            w.write_unsigned(1); // node schema count
            w.write_unsigned(0); // schema id
            w.write_buffer(b"L\0");
            w.write_unsigned(1); // has an index
            w.write_buffer(b"english\0");
            tail(&mut w);
            w.into_vec()
        };
        // a node schema entry without one, up to the constraint count
        let with_constraint_entry = |tail: &dyn Fn(&mut VecWriter)| {
            let mut w = VecWriter::new();
            w.write_unsigned(0); // attribute count
            w.write_unsigned(1); // node schema count
            w.write_unsigned(0); // schema id
            w.write_buffer(b"L\0");
            w.write_unsigned(0); // no index
            tail(&mut w);
            w.into_vec()
        };

        // Refused at the count, before anything is reserved: the slice knows
        // what is left. A constraint's field count is first held to the 1 to 255
        // properties a constraint can have.
        let past_payload = "count 18446744073709551615 exceeds the";
        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            (
                "attribute count",
                counts_then_nothing(&[u64::MAX]),
                past_payload,
            ),
            (
                "node schema count",
                counts_then_nothing(&[0, u64::MAX]),
                past_payload,
            ),
            (
                "relationship schema count",
                counts_then_nothing(&[0, 0, u64::MAX]),
                past_payload,
            ),
            (
                "stopword count",
                with_index_entry(&|w| w.write_unsigned(u64::MAX)),
                past_payload,
            ),
            (
                "constraint count",
                with_constraint_entry(&|w| w.write_unsigned(u64::MAX)),
                past_payload,
            ),
            (
                "constraint field count",
                with_constraint_entry(&|w| {
                    w.write_unsigned(1); // one constraint
                    w.write_unsigned(0); // of type unique
                    w.write_unsigned(u64::MAX); // fields
                }),
                "bad attribute count 18446744073709551615",
            ),
        ];
        for (what, bytes, expected) in cases {
            let err = Schema::decode(&mut BufferedReader::from_slice(&bytes))
                .err()
                .unwrap_or_else(|| panic!("a {what} the payload cannot back was accepted"));
            assert!(err.contains(expected), "{what}: unexpected error: {err}");
        }
    }

    /// One field entry as C's `_RdbSaveIndexField` writes it.
    fn write_c_field(
        w: &mut VecWriter,
        name: &str,
        ty: u64,
    ) {
        w.write_buffer(&null_terminated(name));
        w.write_unsigned(ty);
        w.write_double(2.0); // weight
        w.write_unsigned(1); // nostem
        w.write_buffer(&null_terminated("dm:en"));
        if ty & INDEX_FLD_VECTOR != 0 {
            for v in [4, 16, 200, 10, 2] {
                w.write_unsigned(v); // dimension, M, efConstruction, efRuntime, cosine
            }
        }
    }

    fn decode(ty: u64) -> Result<Vec<Field>, String> {
        let mut w = VecWriter::new();
        write_c_field(&mut w, "g", ty);
        let bytes = w.into_vec();
        let mut r = BufferedReader::from_slice(&bytes);
        decode_index_field(&mut r).map(|(name, fields)| {
            assert_eq!(name.as_str(), "g");
            fields
        })
    }

    fn types(fields: &[Field]) -> Vec<IndexType> {
        fields.iter().map(|f| f.ty).collect()
    }

    /// #3484: a C entry for an attribute with a range and a fulltext index.
    #[test]
    fn c_range_and_fulltext_entry_keeps_both() {
        let fields = decode(RANGE | INDEX_FLD_FULLTEXT).unwrap();
        assert_eq!(types(&fields), [IndexType::Range, IndexType::Fulltext]);
        let text = fields[1].options().expect("fulltext options");
        assert_eq!(text.weight, Some(2.0));
        assert_eq!(text.nostem, Some(true));
        assert!(fields[0].options().is_none());
    }

    #[test]
    fn c_range_and_vector_entry_keeps_both() {
        let fields = decode(RANGE | INDEX_FLD_VECTOR).unwrap();
        assert_eq!(types(&fields), [IndexType::Range, IndexType::Vector]);
        assert_eq!(fields[1].vector_options().map(|v| v.dimension), Some(4));
    }

    #[test]
    fn single_type_entries_are_unchanged() {
        assert_eq!(types(&decode(RANGE).unwrap()), [IndexType::Range]);
        assert_eq!(
            types(&decode(INDEX_FLD_FULLTEXT).unwrap()),
            [IndexType::Fulltext]
        );
        assert_eq!(
            types(&decode(INDEX_FLD_VECTOR).unwrap()),
            [IndexType::Vector]
        );
    }

    /// C's default phonetic is the string "no", meaning off; it must not read as a code.
    #[test]
    fn c_phonetic_no_is_off() {
        let mut w = VecWriter::new();
        w.write_buffer(&null_terminated("g"));
        w.write_unsigned(INDEX_FLD_FULLTEXT);
        w.write_double(1.0);
        w.write_unsigned(0);
        w.write_buffer(&null_terminated(PHONETIC_OFF));
        let bytes = w.into_vec();
        let (_, fields) = decode_index_field(&mut BufferedReader::from_slice(&bytes)).unwrap();
        let text = fields[0].options().expect("fulltext options");
        assert!(!text.phonetic_enabled());
        assert_eq!(text.phonetic.as_deref(), Some(""));
    }

    /// An unknown `sim_func` used to fall through to euclidean, so a corrupted
    /// word silently changed the index's metric.
    #[test]
    fn unknown_vector_similarity_function_is_refused() {
        for (sim, expected) in [(0, "euclidean"), (1, "ip"), (2, "cosine")] {
            let mut w = VecWriter::new();
            w.write_buffer(&null_terminated("v"));
            w.write_unsigned(INDEX_FLD_VECTOR);
            w.write_double(2.0);
            w.write_unsigned(1);
            w.write_buffer(&null_terminated("dm:en"));
            for v in [4, 16, 200, 10, sim] {
                w.write_unsigned(v);
            }
            let bytes = w.into_vec();
            let (_, fields) = decode_index_field(&mut BufferedReader::from_slice(&bytes)).unwrap();
            let options = fields[0].vector_options().expect("vector options");
            assert_eq!(options.similarity_function.as_deref(), Some(expected));
        }
        for sim in [3, 255, u64::MAX] {
            let mut w = VecWriter::new();
            write_c_field(&mut w, "v", INDEX_FLD_VECTOR);
            let mut bytes = w.into_vec();
            // the last unsigned on the wire is the similarity function
            let n = bytes.len();
            bytes[n - 8..].copy_from_slice(&sim.to_le_bytes());
            let err = decode_index_field(&mut BufferedReader::from_slice(&bytes))
                .map(|_| ())
                .expect_err("an unknown similarity function was accepted");
            assert!(err.contains("similarity function"), "{err}");
        }
    }

    /// The header's relationship count sizes the flag list: refuse one beyond
    /// the bytes that are left before reading any flag.
    #[test]
    fn header_refuses_a_relationship_count_the_payload_cannot_hold() {
        for count in [(1 << 20) + 1, u64::MAX, 1000] {
            let mut w = VecWriter::new();
            w.write_buffer(&null_terminated("g"));
            for v in [1, 1, 0, 0, 0, count] {
                w.write_unsigned(v);
            }
            w.write_unsigned(0); // a single flag, far fewer than `count`
            let bytes = w.into_vec();
            let err = Header::decode(&mut BufferedReader::from_slice(&bytes))
                .map(|_| ())
                .expect_err("an impossible relationship count was accepted");
            assert!(err.contains("relationship type"), "{err}");
        }
    }

    fn vecf32_payload(
        dim: u32,
        floats: usize,
    ) -> Vec<u8> {
        let mut w = VecWriter::new();
        w.write_unsigned(graph::graph::graphblas::serialization::si_type::T_VECTOR_F32);
        let mut buf = dim.to_le_bytes().to_vec();
        for i in 0..floats {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }
        w.write_buffer(&buf);
        w.into_vec()
    }

    /// The buffer is `4 + 4 * dim` bytes exactly: more floats than `dim` says
    /// used to restore silently as a truncated vector.
    #[test]
    fn vector_value_buffer_must_match_its_dimension() {
        use graph::runtime::value::Value;
        let decode = |bytes: &[u8]| Value::decode(&mut BufferedReader::from_slice(bytes));
        assert!(matches!(decode(&vecf32_payload(3, 3)), Ok(Value::VecF32(v)) if v.len() == 3));
        assert!(decode(&vecf32_payload(0, 0)).is_ok());
        for (dim, floats) in [(2, 3), (3, 2), (0, 1), (u32::MAX, 3)] {
            assert!(
                decode(&vecf32_payload(dim, floats)).is_err(),
                "dim {dim} with {floats} floats was accepted"
            );
        }
    }

    /// A vector index's dimension and graph parameters are not limited on load,
    /// as in C and as at creation, so a graph that C or an earlier build saved
    /// with any of them reloads.
    #[test]
    fn vector_index_parameters_of_any_size_load() {
        let encode = |dimension: u64, m: u64, ef_construction: u64, ef_runtime: u64| {
            let mut w = VecWriter::new();
            w.write_buffer(&null_terminated("v"));
            w.write_unsigned(INDEX_FLD_VECTOR);
            w.write_double(2.0);
            w.write_unsigned(1);
            w.write_buffer(&null_terminated("dm:en"));
            for v in [dimension, m, ef_construction, ef_runtime, 1] {
                w.write_unsigned(v);
            }
            w.into_vec()
        };
        let load = |bytes: &[u8]| decode_index_field(&mut BufferedReader::from_slice(bytes));
        for (dimension, m, ef_c, ef_r) in [
            (4, 16, 200, 10),
            (4, 2_000_000, 200, 10),
            (4, 16, 1 << 40, 10),
            (4, 16, 200, u64::MAX),
            (0, u64::MAX, u64::MAX, u64::MAX),
            ((1 << 24) + 1, 16, 200, 10),
            (u64::MAX, 16, 200, 10),
        ] {
            assert!(
                load(&encode(dimension, m, ef_c, ef_r)).is_ok(),
                "dimension {dimension} M {m} efC {ef_c} efR {ef_r} was refused"
            );
        }
    }

    #[test]
    fn unknown_or_empty_type_is_refused() {
        assert!(decode(0).is_err());
        assert!(decode(0x20).is_err());
    }
}
