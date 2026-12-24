//! The rules that choose a list's links (#4030, Design "Algorithm", "Deletes and updates",
//! "Identical vectors").
//!
//! [`Linker`] reads vectors and changes nothing: the writes of one graph (#4315) and the merge's
//! delete step (#4316) share it.
//!
//! **The robust prune** takes candidates from the closest out, and passes over one that a link
//! already taken covers: one closer to that link than to the list's owner. It makes a pass at 1,
//! then one at [`ALPHA`], which lets longer links in. A copy of a link taken is always covered, so
//! a prune keeps one copy of a vector. Which copy differs from owner to owner ([`tie_break`]), or
//! every list would pick the same one.
//!
//! **Distances** between vectors are squared euclidean, or cosine for a cosine index (half the
//! squared distance of the unit vectors). An ip index links by squared euclidean distance too: the
//! prune divides distances, and a negated dot product is no distance. It expects normalized vectors,
//! which both put in one order.

use super::search::Candidate;
use crate::graph::attribute_store::AttributeStore;
use crate::graph::shared_vector::SharedVector;
use crate::vector_kernels::{Kernel, Metric};

/// The prune's second pass, on squared distances: about 1.05 in the Vamana paper's units.
const ALPHA: f32 = 1.1;

/// How many of a deleted id's neighbours a repair offers each of its other neighbours.
const REPAIR_LINKS: usize = 3;

/// What writing needs of its index's definition.
#[derive(Clone, Copy, Debug)]
pub struct WriteOptions {
    pub metric: Metric,
    pub dimension: usize,
    /// The attribute that holds the vectors.
    pub attribute: u16,
    /// A 0 given already resolved to the default.
    pub m: usize,
    /// How many candidates an insert's search keeps: R for W and the fold, max(efConstruction / 2,
    /// R) for main.
    #[expect(dead_code, reason = "no caller until #4315")]
    pub l_build: usize,
}

/// The rules that choose links, over the vectors of one version.
#[derive(Clone, Copy)]
pub struct Linker<'version> {
    attributes: &'version AttributeStore,
    /// The index's, but for the metric, which is the one links are chosen by.
    pub(super) options: WriteOptions,
    kernel: Kernel,
}

/// The order `owner`'s list takes equal distances in: a different one for each owner, the same on
/// every run. Distinct ids never tie: both steps are bijections of `id`.
const fn tie_break(
    owner: u64,
    id: u64,
) -> u64 {
    (id ^ owner.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

impl<'version> Linker<'version> {
    pub fn new(
        attributes: &'version AttributeStore,
        options: WriteOptions,
    ) -> Self {
        let metric = match options.metric {
            Metric::Cosine => Metric::Cosine,
            Metric::Euclidean | Metric::Ip => Metric::Euclidean,
        };
        Self {
            attributes,
            options: WriteOptions { metric, ..options },
            kernel: Kernel::new(metric),
        }
    }

    /// R: how many links a prune leaves.
    const fn pruned_links(&self) -> usize {
        self.options.m.saturating_mul(2)
    }

    pub(super) fn vector(
        &self,
        id: u64,
    ) -> Option<&'version SharedVector> {
        let WriteOptions {
            attribute,
            dimension,
            ..
        } = self.options;
        let mut vector = Vec::with_capacity(1);
        self.attributes.get_vector_attrs_by_idx_batch_into(
            &[id],
            attribute,
            dimension,
            &mut vector,
        );
        vector[0]
    }

    /// Each of `ids` with its distance from `from`, in order. One with no vector is left out.
    pub(super) fn candidates(
        &self,
        from: &[f32],
        ids: &[u64],
    ) -> Vec<Candidate<'version>> {
        let WriteOptions {
            attribute,
            dimension,
            ..
        } = self.options;
        self.attributes.prefetch_vectors(ids, attribute, dimension);
        let mut vectors = Vec::with_capacity(ids.len());
        self.attributes
            .get_vector_attrs_by_idx_batch_into(ids, attribute, dimension, &mut vectors);
        let (ids, vectors): (Vec<u64>, Vec<&SharedVector>) = ids
            .iter()
            .zip(vectors)
            .filter_map(|(&id, vector)| Some((id, vector?)))
            .unzip();
        let floats: Vec<&[f32]> = vectors.iter().map(|v| &v[..dimension]).collect();
        let norms: Vec<f32> = vectors.iter().map(|v| v.squared_norm()).collect();
        let mut distances = vec![0.0; ids.len()];
        self.kernel.many(
            from,
            self.kernel.squared_norm(from),
            &floats,
            &norms,
            &mut distances,
        );
        ids.into_iter()
            .zip(vectors)
            .zip(distances)
            .map(|((id, vector), distance)| Candidate::new(distance, id, vector))
            .collect()
    }

    /// The robust prune: the links of `owner` among `candidates`, distinct ids whose distances are
    /// from its vector. At most R.
    pub(super) fn prune(
        &self,
        owner: u64,
        mut candidates: Vec<Candidate<'version>>,
    ) -> Vec<u64> {
        let dimension = self.options.dimension;
        candidates.sort_unstable_by(|a, b| a.order_with(b, |id| tie_break(owner, id)));
        // Those not taken yet, each with how much the links taken before it cover it: the largest
        // of its distance from the owner over its distance from the link.
        let mut open: Vec<(Candidate, f32)> = candidates.into_iter().map(|c| (c, 0.0)).collect();
        let mut links = Vec::with_capacity(self.pruned_links().min(open.len()));
        let (mut floats, mut norms, mut distances) = (Vec::new(), Vec::new(), Vec::new());
        for alpha in [1.0, ALPHA] {
            let mut at = 0;
            while links.len() < self.pruned_links()
                && let Some(next) = open[at..].iter().position(|&(_, cover)| cover <= alpha)
            {
                at += next;
                let (taken, _) = open.remove(at);
                links.push(taken.id);
                floats.clear();
                norms.clear();
                for (candidate, _) in &open[at..] {
                    floats.push(&candidate.vector[..dimension]);
                    norms.push(candidate.vector.squared_norm());
                }
                distances.clear();
                distances.resize(floats.len(), 0.0);
                self.kernel.many(
                    &taken.vector[..dimension],
                    taken.vector.squared_norm(),
                    &floats,
                    &norms,
                    &mut distances,
                );
                for ((candidate, cover), &distance) in open[at..].iter_mut().zip(&distances) {
                    // A copy is covered, the owner's own copies too, whose ratio is 0 / 0.
                    *cover = cover.max(if distance == 0.0 {
                        f32::INFINITY
                    } else {
                        candidate.distance / distance
                    });
                }
                open.retain(|&(_, cover)| cover <= ALPHA);
            }
        }
        links
    }

    /// The repair rule for one deleted id (IP-DiskANN's): the links to add around it, as (owner,
    /// link). `linkers` are the live ids that link to it, `links` its own live links. Each linker
    /// gets the [`REPAIR_LINKS`] links closest to it, and each link goes to the [`REPAIR_LINKS`]
    /// linkers closest to it. A pair can come twice.
    ///
    /// The owner's list then loses the deleted id and gains these. It is pruned only past its room.
    pub fn repair_links(
        &self,
        linkers: &[u64],
        links: &[u64],
    ) -> Vec<(u64, u64)> {
        let closest = |to: u64, among: &[u64]| -> Vec<u64> {
            let Some(vector) = self.vector(to) else {
                return Vec::new();
            };
            let mut near = self.candidates(vector, among);
            near.retain(|candidate| candidate.id != to);
            near.sort_unstable_by(Candidate::order);
            near.iter().take(REPAIR_LINKS).map(|c| c.id).collect()
        };
        let into_linkers = linkers.iter().flat_map(|&linker| {
            let near = closest(linker, links);
            near.into_iter().map(move |link| (linker, link))
        });
        let from_links = links.iter().flat_map(|&link| {
            let near = closest(link, linkers);
            near.into_iter().map(move |linker| (linker, link))
        });
        into_linkers.chain(from_links).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rustc_hash::FxHashMap;

    use super::*;
    use crate::runtime::value::Value;

    const ATTRIBUTE: u16 = 3;

    const fn options(
        metric: Metric,
        dimension: usize,
        m: usize,
    ) -> WriteOptions {
        WriteOptions {
            metric,
            dimension,
            attribute: ATTRIBUTE,
            m,
            l_build: 2 * m,
        }
    }

    /// An attribute store with these vectors.
    fn plane(vectors: &[(u64, [f32; 2])]) -> AttributeStore {
        let mut store = AttributeStore::new();
        for (id, vector) in vectors {
            let value = Value::VecF32(SharedVector::new(vector));
            let row = FxHashMap::from_iter([(*id, vec![(ATTRIBUTE, value)])]);
            store.insert_attrs(&row).unwrap();
        }
        store
    }

    /// The links a prune gives the vector [0, 0] of id 0 among every id of `vectors`.
    fn pruned(
        m: usize,
        vectors: &[(u64, [f32; 2])],
        owner: u64,
    ) -> Vec<u64> {
        let store = plane(vectors);
        let linker = Linker::new(&store, options(Metric::Euclidean, 2, m));
        let ids: Vec<u64> = vectors.iter().map(|v| v.0).collect();
        linker.prune(owner, linker.candidates(&[0.0, 0.0], &ids))
    }

    /// 2 is just closer to 1 than to the owner (4.27 / 4.23 = 1.01), 3 far closer (2.25 / 0.25),
    /// 4 on the other side.
    #[test]
    fn a_prune_makes_a_pass_at_1_then_one_at_alpha() {
        let vectors = [
            (1, [1.0, 0.0]),
            (2, [0.52, 2.0]),
            (3, [1.5, 0.0]),
            (4, [-3.0, 0.0]),
        ];
        assert_eq!(pruned(2, &vectors, 0), [1, 4, 2]);
        assert_eq!(pruned(1, &vectors, 0), [1, 4], "R = 2");
    }

    #[test]
    fn a_list_keeps_one_copy_and_owners_differ_in_which() {
        for at in [[1.0, 0.0], [0.0, 0.0]] {
            let copies: Vec<(u64, [f32; 2])> = (1..=8).map(|id| (id, at)).collect();
            let kept: BTreeSet<Vec<u64>> = (100..200).map(|o| pruned(4, &copies, o)).collect();
            assert!(kept.iter().all(|links| links.len() == 1), "{kept:?}");
            assert_eq!(kept.len(), 8, "{kept:?}");
        }
    }

    /// Around a deleted id: linkers 0 to 4 and links 10 to 14 on a line, 4 among both.
    #[test]
    fn a_repair_links_each_side_to_its_3_closest_on_the_other() {
        let ids = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14];
        let store = plane(&ids.map(|id| (id, [id as f32, 0.0])));
        let linker = Linker::new(&store, options(Metric::Euclidean, 2, 8));
        let added = linker.repair_links(&[0, 1, 2, 3, 4], &[4, 10, 11, 12, 13, 14]);
        let into_linkers = [0, 1, 2, 3].map(|linker| [4, 10, 11].map(|link| (linker, link)));
        let from_links = [10, 11, 12, 13, 14].map(|link| [4, 3, 2].map(|linker| (linker, link)));
        let expected: Vec<(u64, u64)> = into_linkers
            .into_iter()
            .chain([[10, 11, 12].map(|link| (4, link))])
            .chain([[3, 2, 1].map(|linker| (linker, 4))])
            .chain(from_links)
            .flatten()
            .collect();
        assert_eq!(added, expected);
    }

    /// From [1, 0], 1 is the closest and 2 the most alike. By ip, 3 would come first.
    #[test]
    fn ip_links_are_euclidean() {
        let store = plane(&[(1, [1.0, 0.5]), (2, [2.0, 0.0]), (3, [4.0, 4.0])]);
        let nearest = |metric: Metric| -> u64 {
            let linker = Linker::new(&store, options(metric, 2, 4));
            linker.prune(0, linker.candidates(&[1.0, 0.0], &[1, 2, 3]))[0]
        };
        assert_eq!(nearest(Metric::Euclidean), 1);
        assert_eq!(nearest(Metric::Ip), 1);
        assert_eq!(nearest(Metric::Cosine), 2);
    }
}
