//! The rules that choose a list's links (#4030, Design "Algorithm", "Deletes and updates",
//! "Identical vectors").
//!
//! [`Linker`] reads vectors and changes nothing: the writes of one graph (#4315) and the merge's
//! delete step (#4316) share it.
//!
//! **The robust prune** takes candidates from the closest out, and passes over one that a closer
//! link covers: one closer to that link than to the list's owner. It makes a pass at 1, then one at
//! [`ALPHA`], which lets longer links in. It is lazy. A candidate is compared with the links its pass
//! has taken, [`COMPARED_AT_ONCE`] at a time, until one covers it. The second pass keeps what the
//! first found and compares only with its own links. So it can take a candidate that a link of the
//! first pass would cover, if the two were not compared. A link never covers a closer candidate.
//!
//! A copy of a link taken is always covered, so a prune keeps one copy of a vector. Which copy
//! differs from owner to owner ([`tie_break`]), or every list would pick the same one.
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

/// A prune looks at this many candidates, the closest.
const MAX_CANDIDATES: usize = 750;

/// How many links a candidate is compared with before its cover is looked at: the 4 the kernel
/// scores in one call. Another number gives other links.
const COMPARED_AT_ONCE: usize = 4;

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

    /// The robust prune: the links of `owner` among `candidates`, distinct ids other than `owner`,
    /// whose distances are from its vector. At most R.
    pub(super) fn prune(
        &self,
        owner: u64,
        mut candidates: Vec<Candidate<'version>>,
    ) -> Vec<u64> {
        let dimension = self.options.dimension;
        candidates.sort_unstable_by(|a, b| a.order_with(b, |id| tie_break(owner, id)));
        candidates.truncate(MAX_CANDIDATES);
        // How much the links each was compared with cover it: the largest of its distance from the
        // owner over its distance from the link. Infinite once it is taken.
        let mut covers = vec![0.0_f32; candidates.len()];
        let mut links = Vec::with_capacity(self.pruned_links().min(candidates.len()));
        for alpha in [1.0, ALPHA] {
            // The links this pass took.
            let (mut floats, mut norms) = (Vec::new(), Vec::new());
            for (candidate, cover) in candidates.iter().zip(&mut covers) {
                if links.len() == self.pruned_links() {
                    return links;
                }
                let vector = &candidate.vector[..dimension];
                let norm = candidate.vector.squared_norm();
                let groups = floats.chunks(COMPARED_AT_ONCE);
                for (floats, norms) in groups.zip(norms.chunks(COMPARED_AT_ONCE)) {
                    if *cover > alpha {
                        break;
                    }
                    let mut distances = [0.0; COMPARED_AT_ONCE];
                    let distances = &mut distances[..floats.len()];
                    self.kernel.many(vector, norm, floats, norms, distances);
                    for &mut distance in distances {
                        // A copy is covered, the owner's own copies too, whose ratio is 0 / 0.
                        *cover = cover.max(if distance == 0.0 {
                            f32::INFINITY
                        } else {
                            candidate.distance / distance
                        });
                    }
                }
                if *cover <= alpha {
                    *cover = f32::INFINITY;
                    links.push(candidate.id);
                    floats.push(vector);
                    norms.push(norm);
                }
            }
        }
        links
    }

    /// The repair rule for one deleted id (IP-DiskANN's): the links to add around it, as (owner,
    /// link). `linkers` are the live ids that link to it, `links` its own live links. Each linker
    /// gets the [`REPAIR_LINKS`] links closest to it, and each link goes to the [`REPAIR_LINKS`]
    /// linkers closest to it, equal distances by [`tie_break`]. A pair can come twice.
    ///
    /// The owner's list then loses the deleted id and gains these. It is pruned only past its room.
    pub fn repair_links(
        &self,
        linkers: &[u64],
        links: &[u64],
    ) -> Vec<(u64, u64)> {
        let into_linkers = linkers.iter().flat_map(|&linker| {
            let near = self.closest(linker, links);
            near.into_iter().map(move |link| (linker, link))
        });
        let from_links = links.iter().flat_map(|&link| {
            let near = self.closest(link, linkers);
            near.into_iter().map(move |linker| (linker, link))
        });
        into_linkers.chain(from_links).collect()
    }

    /// One side of [`Self::repair_links`] for one id: the [`REPAIR_LINKS`] of `among` closest to
    /// `to`, closest first, `to` left out. None if `to` has no vector; one with none is left out.
    pub(super) fn closest(
        &self,
        to: u64,
        among: &[u64],
    ) -> Vec<u64> {
        let Some(vector) = self.vector(to) else {
            return Vec::new();
        };
        let mut near = self.candidates(vector, among);
        near.retain(|candidate| candidate.id != to);
        near.sort_unstable_by(|a, b| a.order_with(b, |id| tie_break(to, id)));
        near.iter().take(REPAIR_LINKS).map(|c| c.id).collect()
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

    /// 1 covers 2 by 1.09 and 3 by 1.11, on either side of alpha. No link covers 4 or 5, and 4
    /// is taken after 1 and before 2: a later link's lower cover does not replace 1's.
    #[test]
    fn a_prune_makes_a_pass_at_1_then_one_at_alpha() {
        let vectors = [
            (1, [1.0, 0.0]),
            (2, [0.665, 1.886]),
            (3, [0.698, -1.874]),
            (4, [-1.1, 0.0]),
            (5, [0.0, -3.0]),
        ];
        assert_eq!(pruned(2, &vectors, 0), [1, 4, 5, 2]);
        assert_eq!(pruned(1, &vectors, 0), [1, 4], "R = 2");
    }

    /// 1 to 5 stand around the owner, 72 degrees apart, and are all taken by the first pass. 6 is
    /// behind 5 and 7 behind 2, and 1 covers each by 1.06, which ends its first pass's comparisons
    /// with the first four links. 2 is among them and covers 7 by 4. 5 is not, so 6 is taken.
    #[test]
    fn the_second_pass_compares_only_with_its_own_links() {
        let at = |id: u64, step: f32, radius: f32| {
            let angle = (72.0 * step).to_radians();
            (id, [radius * angle.cos(), radius * angle.sin()])
        };
        let vectors = [
            at(1, 0.0, 1.0),
            at(2, 1.0, 1.01),
            at(3, 2.0, 1.02),
            at(4, 3.0, 1.03),
            at(5, 4.0, 1.04),
            at(6, 4.0, 2.0),
            at(7, 1.0, 2.0),
        ];
        assert_eq!(pruned(8, &vectors, 0), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn a_prune_looks_at_the_closest_750() {
        for (copies, links) in [(749, 2), (750, 1)] {
            let mut vectors: Vec<(u64, [f32; 2])> =
                (1..=copies).map(|id| (id, [1.0, 0.0])).collect();
            vectors.push((1_000, [-2.0, 0.0]));
            assert_eq!(pruned(4, &vectors, 0).len(), links, "{copies} copies");
        }
    }

    #[test]
    fn a_list_keeps_one_copy_and_owners_differ_in_which() {
        for at in [[1.0, 0.0], [0.0, 0.0]] {
            let copies: Vec<(u64, [f32; 2])> = (1..=8).map(|id| (id, at)).collect();
            let kept: BTreeSet<Vec<u64>> = (100..200).map(|o| pruned(4, &copies, o)).collect();
            assert!(kept.iter().all(|links| links.len() == 1), "{kept:?}");
            assert_eq!(kept.len(), 8, "{kept:?}");
            let turned: Vec<(u64, [f32; 2])> = copies.iter().rev().copied().collect();
            for owner in 100..200 {
                assert_eq!(pruned(4, &copies, owner), pruned(4, &turned, owner));
            }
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
        assert_eq!(linker.repair_links(&[0, 99], &[99]), [], "99 has no vector");
        assert_eq!(linker.repair_links(&[], &[10]), []);
        assert_eq!(linker.repair_links(&[0], &[]), []);
    }

    /// Each side is 8 copies of one vector: were ties by id, every id would get the same 3.
    #[test]
    fn a_repair_spreads_its_links_over_copies() {
        let (linkers, links): (Vec<u64>, Vec<u64>) = ((1..=8).collect(), (11..=18).collect());
        let at = |ids: &[u64], x: f32| ids.iter().map(|&id| (id, [x, 0.0])).collect::<Vec<_>>();
        let store = plane(&[at(&linkers, 1.0), at(&links, 2.0)].concat());
        let linker = Linker::new(&store, options(Metric::Euclidean, 2, 8));
        let added = linker.repair_links(&linkers, &links);
        let (into_linkers, from_links) = added.split_at(8 * REPAIR_LINKS);
        let given: BTreeSet<u64> = into_linkers.iter().map(|pair| pair.1).collect();
        let takers: BTreeSet<u64> = from_links.iter().map(|pair| pair.0).collect();
        assert!(given.len() > REPAIR_LINKS, "{given:?}");
        assert!(takers.len() > REPAIR_LINKS, "{takers:?}");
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
