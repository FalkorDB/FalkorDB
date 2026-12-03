//! The spike index as a `VersionedIndex` kind, and its routes from the engine.
//!
//! Enabled by `FT_SPIKE=imbl|rpds|cow` in the server's environment; `FT_SPIKE_SEAL` sets the
//! seal threshold in tokens (default 65536). With it set, `CREATE FULLTEXT INDEX` on a node label
//! builds this index synchronously (Ready at once, like `CchIndex`) instead of a RediSearch one,
//! writes reach it through `writer_record` from the `graph_writes` hooks (new nodes, SET,
//! DELETE; label changes are not hooked), and `db.idx.fulltext.queryNodes` with a single term
//! answers from it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use arcstr::ArcStr;
use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;

use super::backends::{Cow, CowBatch, Hybrid, Imbl, Rpds};
use super::{Doc, FtIndex, analyse};
use crate::graph::graph::{DeletedNodeLabel, Graph, NodeId};
use crate::index::falkordb::falkordb_index::FalkorDbIndex;
use crate::index::falkordb::versioned::{BuildState, IndexEntry, VersionedIndex};
use crate::runtime::value::Value;

/// One staged change: label, entity, its document after the unit of work.
pub type FtWrite = (ArcStr, u64, Option<Arc<Doc>>);

pub fn backend() -> Option<&'static str> {
    static B: OnceLock<Option<&'static str>> = OnceLock::new();
    *B.get_or_init(|| match std::env::var("FT_SPIKE").as_deref() {
        Ok("imbl") => Some("imbl"),
        Ok("rpds") => Some("rpds"),
        Ok("cow") => Some("cow"),
        Ok("cowbatch") => Some("cowbatch"),
        Ok("hybrid") => Some("hybrid"),
        _ => None,
    })
}

fn seal_tokens() -> usize {
    std::env::var("FT_SPIKE_SEAL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65_536)
}

#[derive(Clone)]
pub enum SpikeIndex {
    Imbl(FtIndex<Imbl>),
    Rpds(FtIndex<Rpds>),
    Cow(FtIndex<Cow>),
    CowBatch(FtIndex<CowBatch>),
    Hybrid(FtIndex<Hybrid>),
}

macro_rules! each {
    ($s:expr, $i:ident => $e:expr) => {
        match $s {
            SpikeIndex::Imbl($i) => $e,
            SpikeIndex::Rpds($i) => $e,
            SpikeIndex::Cow($i) => $e,
            SpikeIndex::CowBatch($i) => $e,
            SpikeIndex::Hybrid($i) => $e,
        }
    };
}

impl SpikeIndex {
    fn new(fields: Arc<[ArcStr]>) -> Self {
        let seal = seal_tokens();
        match backend().expect("FT_SPIKE set") {
            "rpds" => Self::Rpds(FtIndex::new(fields, seal)),
            "cow" => Self::Cow(FtIndex::new(fields, seal)),
            "cowbatch" => Self::CowBatch(FtIndex::new(fields, seal)),
            "hybrid" => Self::Hybrid(FtIndex::new(fields, seal)),
            _ => Self::Imbl(FtIndex::new(fields, seal)),
        }
    }

    pub fn fields(&self) -> &Arc<[ArcStr]> {
        each!(self, i => &i.fields)
    }

    pub fn query_term(
        &self,
        term: &str,
    ) -> Vec<(u64, f64)> {
        each!(self, i => i.query_term(term))
    }

    fn apply(
        &mut self,
        id: u64,
        doc: Option<Arc<Doc>>,
    ) -> bool {
        each!(self, i => i.apply(id, doc).sealed)
    }

    fn head(&self) -> (usize, usize, usize) {
        each!(self, i => (i.head_tokens, i.head_docs, i.segments.len()))
    }
}

/// The document of node `id` under `fields`, given the values a write gives some of them;
/// `None` when no field holds a string.
fn node_doc(
    g: &Graph,
    id: u64,
    fields: &[ArcStr],
    written: impl Fn(&ArcStr) -> Option<Option<Value>>,
) -> Option<Arc<Doc>> {
    let mut texts: Vec<ArcStr> = Vec::new();
    for f in fields {
        let v = match written(f) {
            Some(v) => v,
            None => g.get_node_attribute(NodeId::from(id), f),
        };
        if let Some(Value::String(s)) = v {
            texts.push(s);
        }
    }
    if texts.is_empty() {
        return None;
    }
    Some(Arc::new(analyse(texts.iter().map(ArcStr::as_str))))
}

fn spike_labels<'g>(
    g: &'g Graph,
    label_ids: impl Iterator<Item = usize>,
) -> Vec<(&'g ArcStr, &'g Arc<[ArcStr]>)> {
    let labels = g.get_labels();
    label_ids
        .filter_map(|l| {
            let name = labels.get(l)?;
            let e = g.falkordb_index.ftspike.get(name)?;
            Some((name, e.index.fields()))
        })
        .collect()
}

/// Nodes created in this unit of work.
pub fn stage_new_nodes(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    new_labels: &FxHashMap<u64, Vec<u64>>,
    out: &mut Vec<FtWrite>,
) {
    if g.falkordb_index.ftspike.is_empty() {
        return;
    }
    for (&id, written) in attrs {
        let Some(label_ids) = new_labels.get(&id) else {
            continue;
        };
        for (label, fields) in spike_labels(g, label_ids.iter().map(|&l| l as usize)) {
            let w = |f: &ArcStr| {
                Some(
                    written
                        .iter()
                        .find(|(a, _)| g.node_attr_name(*a).as_ref() == Some(f))
                        .map(|(_, v)| v.clone()),
                )
            };
            if let Some(doc) = node_doc(g, id, fields, w) {
                out.push((label.clone(), id, Some(doc)));
            }
        }
    }
}

/// SET on existing nodes.
pub fn stage_set_nodes(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    out: &mut Vec<FtWrite>,
) {
    if g.falkordb_index.ftspike.is_empty() {
        return;
    }
    for (&id, written) in attrs {
        let ids: Vec<usize> = g.get_node_label_ids(NodeId::from(id)).map(|l| l.0).collect();
        for (label, fields) in spike_labels(g, ids.into_iter()) {
            let touched = written.iter().any(|(a, _)| {
                g.node_attr_name(*a)
                    .is_some_and(|n| fields.iter().any(|f| *f == n))
            });
            if !touched {
                continue;
            }
            let w = |f: &ArcStr| {
                written
                    .iter()
                    .find(|(a, _)| g.node_attr_name(*a).as_ref() == Some(f))
                    .map(|(_, v)| match v {
                        Value::Null => None,
                        v => Some(v.clone()),
                    })
            };
            out.push((label.clone(), id, node_doc(g, id, fields, w)));
        }
    }
}

/// DELETE.
pub fn stage_deleted_nodes(
    g: &Graph,
    labels: &[DeletedNodeLabel],
    out: &mut Vec<FtWrite>,
) {
    if g.falkordb_index.ftspike.is_empty() {
        return;
    }
    for pair in labels {
        if let Some(name) = g.get_labels().get(pair.label as usize)
            && g.falkordb_index.ftspike.contains_key(name)
        {
            out.push((name.clone(), pair.node, None));
        }
    }
}

/// `CREATE FULLTEXT INDEX` on a node label: build synchronously from `g`, Ready.
pub fn create(
    g: &Graph,
    label: &ArcStr,
    attrs: &[ArcStr],
) -> IndexEntry<SpikeIndex> {
    let mut fields: Vec<ArcStr> = g
        .falkordb_index
        .ftspike
        .get(label)
        .map(|e| e.index.fields().to_vec())
        .unwrap_or_default();
    for a in attrs {
        if !fields.contains(a) {
            fields.push(a.clone());
        }
    }
    let fields: Arc<[ArcStr]> = fields.into();
    let t = Instant::now();
    let mut docs = Vec::new();
    if let Some(lm) = g.get_label_matrix(label) {
        for (n, _) in lm.iter(0, u64::MAX) {
            if let Some(d) = node_doc(g, n, &fields, |_| None) {
                docs.push((n, d));
            }
        }
    }
    let read = t.elapsed();
    let mut index = SpikeIndex::new(fields);
    each!(&mut index, i => i.build(&docs));
    eprintln!(
        "[ftspike] built {label}: {} docs, read+analyse {:.2}s, build {:.2}s, backend {}, seal {}",
        docs.len(),
        read.as_secs_f64(),
        (t.elapsed() - read).as_secs_f64(),
        backend().unwrap_or("?"),
        seal_tokens(),
    );
    IndexEntry::new(index, BuildState::Ready, 0)
}

/// Per-commit apply times, reported every 1000 commits, and every seal.
static APPLY_NS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static COMMITS: AtomicU64 = AtomicU64::new(0);

impl VersionedIndex for SpikeIndex {
    type Cursor = ();
    type Changes = Vec<(u64, Option<Arc<Doc>>)>;
    type Batch = ();
    type Name = ArcStr;
    type Scratch = ();

    fn entry<'a>(
        index: &'a FalkorDbIndex,
        name: &ArcStr,
    ) -> Option<&'a IndexEntry<Self>> {
        index.ftspike.get(name)
    }

    fn entry_mut<'a>(
        index: &'a mut FalkorDbIndex,
        name: &ArcStr,
    ) -> Option<&'a mut IndexEntry<Self>> {
        index.ftspike.get_mut(name)
    }

    /// Always `Ready`: collapse to the last write per entity, then retire-and-add each.
    fn writer_record(
        &mut self,
        _state: &mut BuildState<()>,
        mut changes: Self::Changes,
        _place: impl Fn(u64) -> Option<()>,
        _scratch: &mut (),
    ) {
        let t = Instant::now();
        // Stable sort keeps staging order among equal ids; keep the last of each run.
        changes.sort_by_key(|(id, _)| *id);
        let mut sealed = false;
        let n = changes.len();
        for i in 0..n {
            if i + 1 < n && changes[i + 1].0 == changes[i].0 {
                continue;
            }
            let (id, doc) = std::mem::take(&mut changes[i]);
            sealed |= self.apply(id, doc);
        }
        let ns = t.elapsed().as_nanos() as u64;
        if sealed {
            let (tok, docs, segs) = self.head();
            eprintln!(
                "[ftspike] commit with seal: {:.0} us (head now {tok} tokens / {docs} docs, {segs} segments)",
                ns as f64 / 1000.0
            );
            return;
        }
        let mut v = APPLY_NS.lock().unwrap();
        v.push(ns);
        if COMMITS.fetch_add(1, Ordering::Relaxed) % 1000 == 999 {
            v.sort_unstable();
            let p = |q: f64| v[((v.len() - 1) as f64 * q) as usize] as f64 / 1000.0;
            let (tok, docs, segs) = self.head();
            eprintln!(
                "[ftspike] last {} commits apply us: p50 {:.1} p99 {:.1} max {:.1} (head {tok} tokens / {docs} docs, {segs} segments)",
                v.len(),
                p(0.5),
                p(0.99),
                p(1.0)
            );
            v.clear();
        }
    }

    fn writer_rebase(
        &mut self,
        _: &BuildState<()>,
        _: &ArcStr,
        _: &RoaringTreemap,
        _: &Graph,
        _: &Graph,
    ) {
        unreachable!("always Ready")
    }

    fn indexer_catch_up(
        &mut self,
        _: &BuildState<()>,
        _: &ArcStr,
        _: &RoaringTreemap,
        _: &Graph,
        _: &Graph,
    ) {
        unreachable!("always Ready")
    }

    fn indexer_insert(
        &mut self,
        _: &ArcStr,
        _: &(),
        _: &RoaringTreemap,
        _: (),
        _: Option<()>,
        _: &Graph,
    ) {
        unreachable!("always Ready")
    }

    fn batch_len(_: &()) -> usize {
        unreachable!("always Ready")
    }

    fn indexer_read(
        &self,
        _: &Graph,
        _: &ArcStr,
        _: (),
        _: usize,
    ) -> ((), Option<()>) {
        unreachable!("always Ready")
    }

    fn indexer_add(
        &mut self,
        _: &mut (),
    ) {
        unreachable!("always Ready")
    }

    fn memory_usage(&self) -> usize {
        each!(self, i => i.segment_bytes())
    }
}

impl FalkorDbIndex {
    /// Apply the unit of work's staged full-text changes, grouped by label.
    pub(crate) fn apply_ftspike(
        &mut self,
        writes: &mut Vec<FtWrite>,
    ) {
        if writes.is_empty() {
            return;
        }
        let mut by_label: FxHashMap<ArcStr, Vec<(u64, Option<Arc<Doc>>)>> = FxHashMap::default();
        for (label, id, doc) in writes.drain(..) {
            by_label.entry(label).or_default().push((id, doc));
        }
        for (label, changes) in by_label {
            if let Some(entry) = self.ftspike.get_mut(&label) {
                entry.writer_record(changes, |_| Some(()), &mut ());
            }
        }
    }
}
