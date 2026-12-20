//! Where every graph lives in the keyspace: the types behind
//! [`GRAPH_REGISTRY`](crate::graph_core::GRAPH_REGISTRY).
//!
//! A graph's identity in the server is its key, `(database, exact key bytes)`
//! ([`DbKey`]), so that is what [`GraphRegistry`] is keyed by: one key holds one
//! graph, here as in the keyspace. The server frees a value, and announces a moved
//! one, without saying which key it was at, so a second map answers "which key is
//! this graph at" from the graph's address.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// The name of a Redis key: its exact bytes, and the text that logs and replies show.
///
/// A key name is arbitrary bytes. Rendered as a `String` it is lossy, so two keys
/// can render alike and the rendering of a binary one addresses no key at all: ask
/// for [`as_bytes`](Self::as_bytes) to address, compare or replicate a key, and for
/// [`text`](Self::text) only to show it. Equality and hashing are by the bytes.
#[derive(Clone, Debug)]
pub struct KeyName {
    text: Arc<str>,
    /// The bytes, when `text` is not exactly them. `None` for every valid UTF-8
    /// name, which then costs one allocation.
    binary: Option<Arc<[u8]>>,
}

impl KeyName {
    #[must_use]
    pub fn new(bytes: &[u8]) -> Self {
        match String::from_utf8_lossy(bytes) {
            Cow::Borrowed(text) => Self {
                text: Arc::from(text),
                binary: None,
            },
            Cow::Owned(text) => Self {
                text: Arc::from(text),
                binary: Some(Arc::from(bytes)),
            },
        }
    }

    /// The key's exact bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.binary
            .as_deref()
            .unwrap_or_else(|| self.text.as_bytes())
    }

    /// The name as text, lossily. For display only.
    #[must_use]
    pub const fn text(&self) -> &Arc<str> {
        &self.text
    }
}

impl PartialEq for KeyName {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for KeyName {}

impl Hash for KeyName {
    fn hash<H: Hasher>(
        &self,
        state: &mut H,
    ) {
        self.as_bytes().hash(state);
    }
}

impl fmt::Display for KeyName {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// A Redis key: the logical database it is in, and its name.
pub type DbKey = (i32, KeyName);

/// The graphs in the keyspace, by key, and the key of each, by graph.
///
/// `G` is a handle on a graph, and a graph's id (`usize`) is what tells it from every
/// other live one. The two maps are each other's inverse: every method keeps them so,
/// and nothing outside can change one alone.
pub struct GraphRegistry<G> {
    by_key: HashMap<DbKey, (usize, G)>,
    key_of: HashMap<usize, DbKey>,
}

impl<G> Default for GraphRegistry<G> {
    fn default() -> Self {
        Self {
            by_key: HashMap::new(),
            key_of: HashMap::new(),
        }
    }
}

impl<G> GraphRegistry<G> {
    /// Record that graph `id` is at `key`. A graph recorded elsewhere is moved.
    ///
    /// Returns the handle of the graph this one takes the key from, if any. That
    /// graph is then at no key: `RESTORE ... REPLACE` registers the value it loads
    /// before it frees the one it replaces, whose [`Self::remove`] must not find, and
    /// take out, the new graph.
    #[must_use = "the last handle on a graph should not be dropped on the main thread"]
    pub fn insert(
        &mut self,
        key: DbKey,
        id: usize,
        graph: G,
    ) -> Option<G> {
        if let Some(old_key) = self.key_of.insert(id, key.clone())
            && old_key != key
        {
            self.by_key.remove(&old_key);
        }
        let (old_id, old) = self.by_key.insert(key, (id, graph))?;
        if old_id != id {
            self.key_of.remove(&old_id);
        }
        Some(old)
    }

    /// Forget graph `id`, returning where it was. `None` if it is at no key.
    pub fn remove(
        &mut self,
        id: usize,
    ) -> Option<(DbKey, G)> {
        let key = self.key_of.remove(&id)?;
        let (_, graph) = self.by_key.remove(&key)?;
        Some((key, graph))
    }

    /// Move graph `id` to `key`, returning where it was, and the graph it took `key`
    /// from as [`Self::insert`] does. `None` if the graph is at no key.
    pub fn relocate(
        &mut self,
        id: usize,
        key: DbKey,
    ) -> Option<(DbKey, Option<G>)> {
        let (old_key, graph) = self.remove(id)?;
        let displaced = self.insert(key, id, graph);
        Some((old_key, displaced))
    }

    /// The key graph `id` is at.
    #[must_use]
    pub fn key_of(
        &self,
        id: usize,
    ) -> Option<&DbKey> {
        self.key_of.get(&id)
    }

    /// The graph at `key`.
    #[must_use]
    pub fn at(
        &self,
        key: &DbKey,
    ) -> Option<&G> {
        self.by_key.get(key).map(|(_, graph)| graph)
    }

    /// Every graph, with the key it is at.
    pub fn iter(&self) -> impl Iterator<Item = (&DbKey, &G)> {
        self.by_key.iter().map(|(key, (_, graph))| (key, graph))
    }

    /// `SWAPDB a b`: every graph in `a` is now in `b`, and the other way round.
    pub fn swap_dbs(
        &mut self,
        a: i32,
        b: i32,
    ) {
        let swapped = |db| match db {
            db if db == a => b,
            db if db == b => a,
            db => db,
        };
        // Rebuilt whole: rekeyed in place, a graph could land on the key of one that
        // has not been moved yet.
        self.by_key = std::mem::take(&mut self.by_key)
            .into_iter()
            .map(|((db, name), v)| ((swapped(db), name), v))
            .collect();
        for (db, _) in self.key_of.values_mut() {
            *db = swapped(*db);
        }
    }

    /// Forget every graph of database `db`, or of all of them for `None`, returning
    /// their handles.
    #[must_use = "the last handle on a graph should not be dropped on the main thread"]
    pub fn flush(
        &mut self,
        db: Option<i32>,
    ) -> Vec<G> {
        let key_of = &mut self.key_of;
        self.by_key
            .extract_if(|(d, _), _| db.is_none_or(|db| db == *d))
            .map(|(_, (id, graph))| {
                key_of.remove(&id);
                graph
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{DbKey, GraphRegistry, KeyName};

    fn key(
        db: i32,
        name: &[u8],
    ) -> DbKey {
        (db, KeyName::new(name))
    }

    /// A registry whose handles are the graphs' own ids, checked to be two inverse maps.
    fn contents(r: &GraphRegistry<usize>) -> Vec<(i32, Vec<u8>, usize)> {
        assert_eq!(r.by_key.len(), r.key_of.len());
        let mut all: Vec<_> = r
            .iter()
            .map(|(k, id)| {
                assert_eq!(r.key_of(*id), Some(k));
                assert_eq!(r.at(k), Some(id));
                (k.0, k.1.as_bytes().to_vec(), *id)
            })
            .collect();
        all.sort();
        all
    }

    fn registry(graphs: &[(i32, &[u8], usize)]) -> GraphRegistry<usize> {
        let mut r = GraphRegistry::default();
        for (db, name, id) in graphs {
            assert_eq!(r.insert(key(*db, name), *id, *id), None);
        }
        r
    }

    #[test]
    fn names_that_render_alike_are_different_keys() {
        let (a, b, c) = (
            KeyName::new(b"g\xfe"),
            KeyName::new(b"g\xff"),
            KeyName::new("g\u{fffd}".as_bytes()),
        );
        assert_eq!(a.text(), b.text());
        assert_eq!(a.text(), c.text());
        assert!(a != b && b != c && a != c);
        assert_eq!(a.as_bytes(), b"g\xfe");
        assert_eq!(c.as_bytes(), "g\u{fffd}".as_bytes());
        let r = registry(&[(0, b"g\xfe", 1), (0, b"g\xff", 2), (0, c.as_bytes(), 3)]);
        assert_eq!(contents(&r).len(), 3);
    }

    #[test]
    fn one_name_in_two_databases_is_two_graphs() {
        let mut r = registry(&[(0, b"g", 1), (1, b"g", 2)]);
        assert_eq!(r.remove(2), Some((key(1, b"g"), 2)));
        assert_eq!(contents(&r), [(0, b"g".to_vec(), 1)]);
    }

    #[test]
    fn freeing_a_replaced_graph_leaves_the_one_that_replaced_it() {
        // `RESTORE ... REPLACE`: registered over the old value, which is freed after.
        let mut r = registry(&[(0, b"g", 1)]);
        assert_eq!(r.insert(key(0, b"g"), 2, 2), Some(1));
        assert_eq!(r.key_of(1), None);
        assert_eq!(r.remove(1), None);
        assert_eq!(contents(&r), [(0, b"g".to_vec(), 2)]);
    }

    #[test]
    fn registering_a_graph_again_moves_it() {
        let mut r = registry(&[(0, b"a", 1)]);
        assert_eq!(r.insert(key(0, b"b"), 1, 1), None);
        assert_eq!(contents(&r), [(0, b"b".to_vec(), 1)]);
        // at the same key, the handle it replaces is its own
        assert_eq!(r.insert(key(0, b"b"), 1, 1), Some(1));
        assert_eq!(contents(&r), [(0, b"b".to_vec(), 1)]);
    }

    #[test]
    fn relocate_answers_where_the_graph_was() {
        let mut r = registry(&[(0, b"a", 1), (0, b"b", 2)]);
        assert_eq!(r.relocate(1, key(3, b"c")), Some((key(0, b"a"), None)));
        assert_eq!(r.relocate(1, key(0, b"b")), Some((key(3, b"c"), Some(2))));
        assert_eq!(contents(&r), [(0, b"b".to_vec(), 1)]);
        assert_eq!(r.relocate(2, key(0, b"z")), None);
    }

    #[test]
    fn swapdb_swaps_graphs_of_one_name() {
        let mut r = registry(&[(0, b"g", 1), (3, b"g", 2), (3, b"h", 3), (5, b"g", 4)]);
        r.swap_dbs(0, 3);
        assert_eq!(
            contents(&r),
            [
                (0, b"g".to_vec(), 2),
                (0, b"h".to_vec(), 3),
                (3, b"g".to_vec(), 1),
                (5, b"g".to_vec(), 4)
            ]
        );
        r.swap_dbs(5, 5);
        assert_eq!(contents(&r).len(), 4);
    }

    #[test]
    fn a_flush_takes_the_graphs_of_its_database_only() {
        let mut r = registry(&[(0, b"g", 1), (1, b"g", 2), (1, b"h", 3)]);
        let mut gone = r.flush(Some(1));
        gone.sort_unstable();
        assert_eq!(gone, [2, 3]);
        assert_eq!(contents(&r), [(0, b"g".to_vec(), 1)]);
        assert_eq!(r.flush(None), [1]);
        assert_eq!(contents(&r), []);
    }
}
