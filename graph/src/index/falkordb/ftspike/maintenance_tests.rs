//! SPIKE P1 tests: a reference model (document id -> analysed document, one per writer commit)
//! against the store, with seal and merge interleaved at arbitrary points.
//!
//! * `scripted_*`: one scenario each for seal, merge and rebase.
//! * `model_interleaved`: one thread, every off-lock job a state machine advanced at random
//!   points, so a seed replays exactly. `FTS_SEEDS`, `FTS_STEPS` scale it.
//! * `model_threads`: a writer, a sealer, two mergers and three readers on real threads.
//!   `FTS_THREAD_SEEDS`, `FTS_THREAD_COMMITS` scale it.
//! * `ftspike_maintenance_measure` (ignored): the one measurement.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::backends::{Backend, DocsOps, Hybrid, Imbl, TermsOps};
use super::maintenance::{
    ContainerData, ContainerId, HomeUpdate, MaintenanceJob, MaintenanceResult, MergeCandidate,
    Posting, RebaseStrategy, Store, Version,
};
use super::{Doc, analyse};

type Model = BTreeMap<u64, Arc<Doc>>;

/// The model tests use document ids `index * SPREAD`, so that a universe of a few dozen
/// documents covers as many 2^16-id delete-set containers and the per-container sharing in
/// `DeleteSet::added_since` is exercised.
const SPREAD: u64 = 40_003;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(
        &mut self,
        bound: u64,
    ) -> u64 {
        self.next() % bound
    }
}

fn vocabulary(words: usize) -> Arc<Vec<String>> {
    Arc::new((0..words).map(|i| format!("w{i:02}")).collect())
}

fn random_document(
    random: &mut Random,
    vocabulary: &[String],
) -> Arc<Doc> {
    let tokens = 1 + random.below(10) as usize;
    let mut text = String::new();
    for _ in 0..tokens {
        // Skewed: the low ranks come up more.
        let rank = (random.below(vocabulary.len() as u64) * random.below(vocabulary.len() as u64))
            / vocabulary.len() as u64;
        text.push_str(&vocabulary[rank as usize]);
        text.push(' ');
    }
    Arc::new(analyse([text.as_str()]))
}

/// Everything a reader can see of a version.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Observation {
    live_documents: u64,
    total_tokens: u64,
    distinct_terms: usize,
    terms: BTreeMap<String, (u64, Vec<Posting>)>,
}

fn observe<B: Backend>(
    version: &Version<B>,
    vocabulary: &[String],
) -> Observation {
    Observation {
        live_documents: version.live_documents,
        total_tokens: version.total_tokens,
        distinct_terms: version.terms.len(),
        terms: vocabulary
            .iter()
            .map(|term| (term.clone(), (version.document_frequency(term), version.postings(term))))
            .collect(),
    }
}

fn expected(
    model: &Model,
    vocabulary: &[String],
) -> Observation {
    let mut terms: BTreeMap<String, (u64, Vec<Posting>)> =
        vocabulary.iter().map(|term| (term.clone(), (0, Vec::new()))).collect();
    let mut distinct = BTreeSet::new();
    for (&id, document) in model {
        for term in &document.terms {
            distinct.insert(term.term.to_string());
            let entry = terms.get_mut(term.term.as_str()).expect("term of the vocabulary");
            entry.0 += 1;
            entry.1.push(Posting {
                document: id,
                frequency: term.freq,
                maximum_frequency: document.max_freq,
                positions: term.positions.to_vec(),
            });
        }
    }
    Observation {
        live_documents: model.len() as u64,
        total_tokens: model.values().map(|document| u64::from(document.tokens)).sum(),
        distinct_terms: distinct.len(),
        terms,
    }
}

/// D1, D2 and the statistics of `version` against `model`, and its postings term by term.
fn check_version<B: Backend>(
    version: &Version<B>,
    model: &Model,
    vocabulary: &[String],
    universe: u64,
    spread: u64,
) {
    // D1: every live document in exactly one place.
    let mut place: BTreeMap<u64, ContainerId> = BTreeMap::new();
    for (container, ids) in version.live_documents_by_container() {
        for id in ids {
            let previous = place.insert(id, container);
            assert!(previous.is_none(), "D1: document {id} live in {previous:?} and {container}");
        }
    }
    assert!(
        place.keys().eq(model.keys()),
        "D1: live documents differ from the model: {:?} against {:?}",
        place.keys().collect::<Vec<_>>(),
        model.keys().collect::<Vec<_>>()
    );
    for id in (0..universe).map(|index| index * spread) {
        match (version.document_table.get(id), model.get(&id)) {
            (Some(packed), Some(document)) => {
                assert_eq!(
                    version.resolve_home((packed >> 32) as ContainerId),
                    place[&id],
                    "D1: document table home of {id}"
                );
                assert_eq!(packed as u32, document.max_freq, "maximum frequency of {id}");
            }
            (None, None) => {}
            (table, model) => panic!(
                "document table and model disagree on {id}: table {table:?}, model {}",
                model.is_some()
            ),
        }
    }
    if version.home_update == HomeUpdate::RewriteDocumentTable {
        assert!(version.aliases.is_empty());
    }
    for container in version.containers.iter() {
        let live = place.values().filter(|home| **home == container.id).count() as u64;
        assert_eq!(container.live_documents, live, "live count of container {}", container.id);
    }
    let in_head: Vec<&Arc<Doc>> = place
        .iter()
        .filter(|(_, home)| **home == version.head.id)
        .map(|(id, _)| &model[id])
        .collect();
    assert_eq!(version.head.documents, in_head.len());
    assert_eq!(
        version.head.tokens,
        in_head.iter().map(|document| document.tokens as usize).sum::<usize>()
    );
    // D2 and the statistics, then the postings themselves.
    let want = expected(model, vocabulary);
    let got = observe(version, vocabulary);
    for (term, (frequency, postings)) in &got.terms {
        assert_eq!(*frequency, want.terms[term].0, "D2: df({term})");
        assert_eq!(*frequency, postings.len() as u64, "D2: df({term}) against its postings");
        assert_eq!(version.count_postings(term), *frequency, "count_postings({term})");
    }
    assert_eq!(got, want);
}

/// D4 at a maintenance commit: nothing a reader can see changed.
fn install_d4_check<B: Backend>(
    store: &Store<B>,
    vocabulary: Arc<Vec<String>>,
) {
    store.observe_maintenance(move |before, after, _| {
        assert_eq!(before.commit_sequence, after.commit_sequence);
        assert_eq!(before.maintenance_sequence + 1, after.maintenance_sequence);
        assert_eq!(
            observe(before, &vocabulary),
            observe(after, &vocabulary),
            "D4: a maintenance commit changed what is visible"
        );
    });
}

/// Every combination the tests run: how a merge updates homes, and how a writer rebases.
const CONFIGURATIONS: [(HomeUpdate, RebaseStrategy); 4] = [
    (HomeUpdate::RewriteDocumentTable, RebaseStrategy::ApplyResults),
    (HomeUpdate::Alias, RebaseStrategy::ApplyResults),
    (HomeUpdate::RewriteDocumentTable, RebaseStrategy::ReplayChanges),
    (HomeUpdate::Alias, RebaseStrategy::ReplayChanges),
];

fn initial_documents(
    random: &mut Random,
    vocabulary: &[String],
    count: u64,
    spread: u64,
) -> Vec<(u64, Arc<Doc>)> {
    (0..count).map(|index| (index * spread, random_document(random, vocabulary))).collect()
}

fn count_kinds<B: Backend>(version: &Version<B>) -> (usize, usize) {
    let frozen = version
        .containers
        .iter()
        .filter(|container| matches!(container.data, ContainerData::Frozen(_)))
        .count();
    (frozen, version.containers.len() - frozen)
}

// ---- scripted scenarios ----------------------------------------------------------------------

/// Step 1 and 2: the head freezes under the writer, the seal job runs later, writes (and a
/// delete of a frozen document) happen in between, and the maintenance commit changes nothing
/// visible.
#[test]
fn scripted_off_lock_seal() {
    for (home_update, rebase) in CONFIGURATIONS {
        let words = vocabulary(12);
        let mut random = Random(1);
        let store = Store::<Hybrid>::new(&[], 20, home_update).with_rebase(rebase);
        install_d4_check(&store, words.clone());
        let mut model = Model::new();
        let write = |store: &Store<Hybrid>, model: &mut Model, id: u64, new: Option<Arc<Doc>>| {
            let mut transaction = store.begin();
            transaction.apply(id, new.clone());
            match new {
                Some(document) => model.insert(id, document),
                None => model.remove(&id),
            };
            store.commit(transaction)
        };
        let mut id = 0;
        while count_kinds(&store.snapshot()).0 == 0 {
            write(&store, &mut model, id, Some(random_document(&mut random, &words)));
            id += 1;
        }
        let frozen_version = store.snapshot();
        let frozen_id = frozen_version.containers[0].id;
        assert_eq!(frozen_version.head.documents, 0, "writes go to a new head");
        check_version(&frozen_version, &model, &words, 64, 1);

        let job = store.next_seal_job().expect("a frozen head to seal");
        assert!(store.next_seal_job().is_none(), "the same head is not handed out twice");
        // The job has not run. Writes continue; one deletes and one updates a frozen document.
        write(&store, &mut model, 0, None);
        write(&store, &mut model, 1, Some(random_document(&mut random, &words)));
        write(&store, &mut model, id, Some(random_document(&mut random, &words)));
        check_version(&store.snapshot(), &model, &words, 64, 1);
        let table_before: Vec<Option<u64>> =
            (0..64).map(|id| store.snapshot().document_table.get(id)).collect();

        store.commit_maintenance(job.run());
        let sealed = store.snapshot();
        check_version(&sealed, &model, &words, 64, 1);
        assert_eq!(count_kinds(&sealed), (0, 1));
        assert_eq!(sealed.containers[0].id, frozen_id, "the segment keeps the head's id");
        assert_eq!(sealed.containers[0].deleted.len(), 2, "deletes made since the freeze carry");
        let table_after: Vec<Option<u64>> = (0..64).map(|id| sealed.document_table.get(id)).collect();
        assert_eq!(table_before, table_after, "a seal does not touch the document table");
        // The reader that held the frozen version still reads it.
        assert_eq!(count_kinds(&frozen_version), (1, 0));
    }
}

/// Step 3: a merge drops deleted documents, and documents deleted while the job ran stay
/// deleted in the merged segment.
#[test]
fn scripted_merge_drops_deleted() {
    for (home_update, rebase) in CONFIGURATIONS {
        let words = vocabulary(12);
        let mut random = Random(2);
        let store = Store::<Hybrid>::new(&[], 1_000_000, home_update).with_rebase(rebase);
        install_d4_check(&store, words.clone());
        let mut model = Model::new();
        // Three segments of ten documents: ids 0..10, 10..20, 20..30.
        for segment in 0..3u64 {
            let mut transaction = store.begin();
            for id in segment * 10..segment * 10 + 10 {
                let document = random_document(&mut random, &words);
                transaction.apply(id, Some(document.clone()));
                model.insert(id, document);
            }
            transaction.freeze();
            store.commit(transaction);
            store.commit_maintenance(store.next_seal_job().unwrap().run());
        }
        let delete = |model: &mut Model, ids: &[u64]| {
            let mut transaction = store.begin();
            for &id in ids {
                transaction.apply(id, None);
                model.remove(&id);
            }
            store.commit(transaction);
        };
        delete(&mut model, &[0, 1, 12]);
        let job = store
            .next_merge_job(|candidates| candidates.iter().map(|c| c.container).collect())
            .unwrap();
        assert!(
            store.next_merge_job(|candidates| candidates.iter().map(|c| c.container).collect()).is_none(),
            "inputs of a running merge are not candidates"
        );
        // While the merge runs: two more deletes and an update of documents it is moving.
        delete(&mut model, &[2, 25]);
        let mut transaction = store.begin();
        let document = random_document(&mut random, &words);
        transaction.apply(13, Some(document.clone()));
        model.insert(13, document);
        store.commit(transaction);

        let result = job.run();
        let MaintenanceResult::Merged { output: Some((_, segment)), .. } = &result else {
            panic!("a merged segment")
        };
        assert_eq!(segment.document_ids().len(), 27, "the three deleted before the job are gone");
        store.commit_maintenance(result);
        let merged = store.snapshot();
        check_version(&merged, &model, &words, 64, 1);
        assert_eq!(count_kinds(&merged), (0, 1));
        assert_eq!(merged.containers[0].deleted.len(), 3, "2, 25 and the old 13");
        assert_eq!(merged.containers[0].live_documents, 24);

        // A merge whose inputs are entirely deleted leaves no segment.
        let survivors: Vec<u64> =
            model.keys().copied().filter(|id| *id != 13).collect();
        delete(&mut model, &survivors);
        let job = store
            .next_merge_job(|candidates| candidates.iter().map(|c| c.container).collect())
            .unwrap();
        store.commit_maintenance(job.run());
        let emptied = store.snapshot();
        check_version(&emptied, &model, &words, 64, 1);
        assert_eq!(emptied.containers.len(), 0);
        assert!(emptied.aliases.is_empty());
    }
}

/// Step 4: a writer forks, a seal and a merge are published, and the writer commits a delete
/// and an update of documents those commits moved, plus a new document and a freeze of its own.
#[test]
fn scripted_writer_rebase() {
    for (home_update, rebase) in CONFIGURATIONS {
        let words = vocabulary(12);
        let mut random = Random(3);
        let initial = initial_documents(&mut random, &words, 20, 1);
        let mut model: Model = initial.iter().cloned().collect();
        let store = Store::<Hybrid>::new(&initial, 1_000_000, home_update).with_rebase(rebase);
        install_d4_check(&store, words.clone());
        // Documents 20..30 in a frozen head, not sealed yet.
        let mut transaction = store.begin();
        for id in 20..30 {
            let document = random_document(&mut random, &words);
            transaction.apply(id, Some(document.clone()));
            model.insert(id, document);
        }
        transaction.freeze();
        store.commit(transaction);

        // The writer forks here.
        let mut transaction = store.begin();
        let reader = store.snapshot();
        let reader_saw = observe(&*reader, &words);

        // Maintenance publishes twice behind its back: the seal, then a merge of both segments.
        store.commit_maintenance(store.next_seal_job().unwrap().run());
        let job = store
            .next_merge_job(|candidates| candidates.iter().map(|c| c.container).collect())
            .unwrap();
        store.commit_maintenance(job.run());
        check_version(&store.snapshot(), &model, &words, 64, 1);
        assert_eq!(count_kinds(&store.snapshot()), (0, 1));

        // The fork still has the initial segment and the frozen head. It deletes from both,
        // updates in both, adds, and freezes its own head.
        for id in [3u64, 22] {
            transaction.apply(id, None);
            model.remove(&id);
        }
        for id in [4u64, 23, 40] {
            let document = random_document(&mut random, &words);
            transaction.apply(id, Some(document.clone()));
            model.insert(id, document);
        }
        transaction.freeze();
        assert_eq!(count_kinds(&transaction.version), (2, 1));
        let committed = store.commit(transaction);

        check_version(&committed, &model, &words, 64, 1);
        assert_eq!(committed.maintenance_sequence, 2);
        assert_eq!(count_kinds(&committed), (1, 1), "the merged segment and the writer's freeze");
        assert_eq!(store.metrics.rebased_commits.load(Ordering::Relaxed), 1);
        assert_eq!(store.metrics.rebased_results.load(Ordering::Relaxed), 2);
        let merged = committed
            .containers
            .iter()
            .find(|container| matches!(container.data, ContainerData::Sealed(_)))
            .unwrap();
        assert_eq!(merged.deleted.len(), 4, "3, 22 and the old 4 and 23");
        assert_eq!(observe(&*reader, &words), reader_saw, "D3");
        // And the next seal still works on the rebased version.
        store.commit_maintenance(store.next_seal_job().unwrap().run());
        check_version(&store.snapshot(), &model, &words, 64, 1);
    }
}

// ---- the model test, one thread, replayable ---------------------------------------------------

fn environment(
    name: &str,
    default: u64,
) -> u64 {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

#[derive(Default, Debug)]
struct Totals {
    operations: u64,
    writer_commits: u64,
    rebased_commits: u64,
    rebased_results: u64,
    seal_commits: u64,
    merge_commits: u64,
    reader_rechecks: u64,
    version_checks: u64,
}

fn select_random(
    random: &mut Random,
    candidates: &[MergeCandidate],
) -> Vec<ContainerId> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let wanted = 1 + random.below(3.min(candidates.len() as u64)) as usize;
    let mut pool: Vec<ContainerId> = candidates.iter().map(|c| c.container).collect();
    let mut chosen = Vec::new();
    for _ in 0..wanted {
        chosen.push(pool.swap_remove(random.below(pool.len() as u64) as usize));
    }
    chosen
}

fn interleaved<B: Backend>(
    seed: u64,
    steps: u64,
    (home_update, rebase): (HomeUpdate, RebaseStrategy),
    totals: &mut Totals,
) {
    let mut random = Random(seed);
    let words = vocabulary(24);
    let universe = 16 + random.below(48);
    let seal_tokens = 6 + random.below(60) as usize;
    let initial = if random.below(2) == 0 {
        Vec::new()
    } else {
        let count = random.below(universe);
        initial_documents(&mut random, &words, count, SPREAD)
    };
    let store = Store::<B>::new(&initial, seal_tokens, home_update).with_rebase(rebase);
    install_d4_check(&store, words.clone());
    // The model of the published version.
    let mut published: Model = initial.iter().cloned().collect();
    check_version(&store.snapshot(), &published, &words, universe, SPREAD);

    let mut open = None; // the open transaction and its model
    let mut taken: Vec<MaintenanceJob<B>> = Vec::new();
    let mut finished: Vec<MaintenanceResult> = Vec::new();
    let mut held: Vec<(Arc<Version<B>>, Observation, Model)> = Vec::new();

    for _ in 0..steps {
        totals.operations += 1;
        match random.below(100) {
            0..45 => match open.take() {
                None => open = Some((store.begin(), published.clone())),
                Some((mut transaction, mut model)) => match random.below(100) {
                    0..70 => {
                        let id = random.below(universe) * SPREAD;
                        if random.below(100) < 65 {
                            let document = random_document(&mut random, &words);
                            transaction.apply(id, Some(document.clone()));
                            model.insert(id, document);
                        } else {
                            transaction.apply(id, None);
                            model.remove(&id);
                        }
                        if random.below(40) == 0 {
                            transaction.freeze();
                        }
                        open = Some((transaction, model));
                    }
                    70..96 => {
                        let version = store.commit(transaction);
                        published = model;
                        check_version(&version, &published, &words, universe, SPREAD);
                        totals.version_checks += 1;
                    }
                    _ => drop(transaction), // rolled back
                },
            },
            45..60 => taken.extend(store.next_seal_job()),
            60..70 => {
                taken.extend(store.next_merge_job(|candidates| select_random(&mut random, candidates)));
            }
            70..82 => {
                if !taken.is_empty() {
                    let job = taken.swap_remove(random.below(taken.len() as u64) as usize);
                    finished.push(job.run());
                }
            }
            82..92 => {
                if !finished.is_empty() {
                    let result = finished.swap_remove(random.below(finished.len() as u64) as usize);
                    store.commit_maintenance(result);
                    check_version(&store.snapshot(), &published, &words, universe, SPREAD);
                    totals.version_checks += 1;
                }
            }
            _ => {
                if held.is_empty() || random.below(2) == 0 {
                    let version = store.snapshot();
                    let saw = observe(&*version, &words);
                    held.push((version, saw, published.clone()));
                } else {
                    let at = random.below(held.len() as u64) as usize;
                    let (version, saw, model) = &held[at];
                    assert_eq!(&observe(&**version, &words), saw, "D3: a held version changed");
                    check_version(version, model, &words, universe, SPREAD);
                    totals.reader_rechecks += 1;
                    if random.below(2) == 0 {
                        held.swap_remove(at);
                    }
                }
            }
        }
    }
    // Drain: commit the open transaction over whatever is still to be published, in either
    // order, then finish every job.
    if let Some((transaction, model)) = open.take() {
        let version = store.commit(transaction);
        published = model;
        check_version(&version, &published, &words, universe, SPREAD);
    }
    loop {
        taken.extend(store.next_seal_job());
        if taken.is_empty() && finished.is_empty() {
            break;
        }
        finished.extend(taken.drain(..).map(MaintenanceJob::run));
        for result in finished.drain(..) {
            store.commit_maintenance(result);
            check_version(&store.snapshot(), &published, &words, universe, SPREAD);
        }
    }
    assert_eq!(count_kinds(&store.snapshot()).0, 0, "every frozen head got sealed");
    for (version, saw, model) in &held {
        assert_eq!(&observe(&**version, &words), saw, "D3: a held version changed");
        check_version(version, model, &words, universe, SPREAD);
        totals.reader_rechecks += 1;
    }
    let metrics = &store.metrics;
    totals.writer_commits += metrics.writer_commits.load(Ordering::Relaxed);
    totals.rebased_commits += metrics.rebased_commits.load(Ordering::Relaxed);
    totals.rebased_results += metrics.rebased_results.load(Ordering::Relaxed);
    totals.seal_commits += metrics.seal_commits.load(Ordering::Relaxed);
    totals.merge_commits += metrics.merge_commits.load(Ordering::Relaxed);
}

#[test]
fn model_interleaved() {
    let seeds = environment("FTS_SEEDS", 300);
    let steps = environment("FTS_STEPS", 400);
    let first = environment("FTS_FIRST_SEED", 0);
    for home_update in CONFIGURATIONS {
        let mut totals = Totals::default();
        for seed in first..first + seeds {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if seed % 4 == 3 {
                    interleaved::<Imbl>(seed, steps, home_update, &mut totals);
                } else {
                    interleaved::<Hybrid>(seed, steps, home_update, &mut totals);
                }
            }));
            if let Err(panic) = run {
                eprintln!("FAILING SEED {seed} ({home_update:?}, {steps} steps)");
                std::panic::resume_unwind(panic);
            }
        }
        eprintln!("[model_interleaved] {home_update:?}: {seeds} seeds x {steps} steps: {totals:?}");
        assert!(totals.rebased_commits > 0 && totals.merge_commits > 0 && totals.seal_commits > 0);
    }
}

// ---- the model test, real threads --------------------------------------------------------------

/// Stops the background threads when the thread that owns it leaves, by return or by panic:
/// without it a failed check on the writer would leave `thread::scope` waiting for ever.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn threaded<B: Backend>(
    seed: u64,
    commits: u64,
    (home_update, rebase): (HomeUpdate, RebaseStrategy),
    totals: &mut Totals,
) {
    let mut random = Random(seed);
    let words = vocabulary(24);
    let universe = 48 + random.below(80);
    let seal_tokens = 12 + random.below(80) as usize;
    let count = random.below(universe);
    let initial = initial_documents(&mut random, &words, count, SPREAD);
    let store = Arc::new(Store::<B>::new(&initial, seal_tokens, home_update).with_rebase(rebase));
    install_d4_check(&store, words.clone());
    // The model of every writer commit, by commit sequence, filed before the commit publishes.
    let models: Arc<Mutex<HashMap<u64, Arc<Model>>>> = Arc::default();
    models.lock().unwrap().insert(0, Arc::new(initial.iter().cloned().collect()));
    let stop = Arc::new(AtomicBool::new(false));
    let rechecks = Arc::new(AtomicU64::new(0));
    let checks = Arc::new(AtomicU64::new(0));

    std::thread::scope(|scope| {
        let mut background = Vec::new();
        // The sealer.
        {
            let (store, stop) = (store.clone(), stop.clone());
            let mut random = Random(seed ^ 0x5ea1);
            background.push(scope.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match store.next_seal_job() {
                        Some(job) => {
                            for _ in 0..random.below(4) {
                                std::thread::yield_now();
                            }
                            let result = job.run();
                            for _ in 0..random.below(4) {
                                std::thread::yield_now();
                            }
                            store.commit_maintenance(result);
                        }
                        None => std::thread::yield_now(),
                    }
                }
            }));
        }
        // Two mergers, on disjoint inputs by construction of `next_merge_job`.
        for merger in 0..2u64 {
            let (store, stop) = (store.clone(), stop.clone());
            let mut random = Random(seed ^ (0x3e46e + merger));
            background.push(scope.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let job = store.next_merge_job(|candidates| {
                        if candidates.len() < 2 && random.below(8) != 0 {
                            return Vec::new();
                        }
                        select_random(&mut random, candidates)
                    });
                    match job {
                        Some(job) => {
                            let result = job.run();
                            for _ in 0..random.below(8) {
                                std::thread::yield_now();
                            }
                            store.commit_maintenance(result);
                        }
                        None => std::thread::sleep(Duration::from_micros(random.below(200))),
                    }
                }
            }));
        }
        // Three readers: take a version, check it against its own commit's model, hold it,
        // and check that it still reads the same.
        for reader in 0..3u64 {
            let (store, stop, models, words) = (store.clone(), stop.clone(), models.clone(), words.clone());
            let (rechecks, checks) = (rechecks.clone(), checks.clone());
            let mut random = Random(seed ^ (0x4ead + reader));
            background.push(scope.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let version = store.snapshot();
                    let model = models.lock().unwrap()[&version.commit_sequence].clone();
                    check_version(&version, &model, &words, universe, SPREAD);
                    checks.fetch_add(1, Ordering::Relaxed);
                    let saw = observe(&*version, &words);
                    std::thread::sleep(Duration::from_micros(random.below(3000)));
                    assert_eq!(observe(&*version, &words), saw, "D3: a held version changed");
                    check_version(&version, &model, &words, universe, SPREAD);
                    rechecks.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        // The writer, on this thread.
        let _stop_on_exit = StopOnDrop(stop.clone());
        let mut model: Model = initial.iter().cloned().collect();
        for _ in 0..commits {
            let mut transaction = store.begin();
            for _ in 0..1 + random.below(3) {
                let id = random.below(universe) * SPREAD;
                if random.below(100) < 65 {
                    let document = random_document(&mut random, &words);
                    transaction.apply(id, Some(document.clone()));
                    model.insert(id, document);
                } else {
                    transaction.apply(id, None);
                    model.remove(&id);
                }
            }
            // Stay open a while, so maintenance commits land between the fork and the commit.
            match random.below(8) {
                0 => std::thread::sleep(Duration::from_micros(random.below(400))),
                1..4 => std::thread::yield_now(),
                _ => {}
            }
            models
                .lock()
                .unwrap()
                .insert(transaction.version.commit_sequence + 1, Arc::new(model.clone()));
            let version = store.commit(transaction);
            check_version(&version, &model, &words, universe, SPREAD);
            checks.fetch_add(1, Ordering::Relaxed);
        }
        stop.store(true, Ordering::Relaxed);
        for thread in background {
            thread.join().expect("a background thread failed");
        }
        // Quiesce and check the end state.
        while let Some(job) = store.next_seal_job() {
            store.commit_maintenance(job.run());
        }
        let job = store.next_merge_job(|candidates| candidates.iter().map(|c| c.container).collect());
        if let Some(job) = job {
            store.commit_maintenance(job.run());
        }
        let last = store.snapshot();
        check_version(&last, &model, &words, universe, SPREAD);
        assert!(last.containers.len() <= 1);
    });
    let metrics = &store.metrics;
    totals.operations += commits;
    totals.writer_commits += metrics.writer_commits.load(Ordering::Relaxed);
    totals.rebased_commits += metrics.rebased_commits.load(Ordering::Relaxed);
    totals.rebased_results += metrics.rebased_results.load(Ordering::Relaxed);
    totals.seal_commits += metrics.seal_commits.load(Ordering::Relaxed);
    totals.merge_commits += metrics.merge_commits.load(Ordering::Relaxed);
    totals.reader_rechecks += rechecks.load(Ordering::Relaxed);
    totals.version_checks += checks.load(Ordering::Relaxed);
}

#[test]
fn model_threads() {
    let seeds = environment("FTS_THREAD_SEEDS", 6);
    let commits = environment("FTS_THREAD_COMMITS", 1500);
    let first = environment("FTS_FIRST_SEED", 0);
    for home_update in CONFIGURATIONS {
        let mut totals = Totals::default();
        for seed in first..first + seeds {
            eprintln!("[model_threads] {home_update:?} seed {seed}");
            if seed % 4 == 3 {
                threaded::<Imbl>(seed, commits, home_update, &mut totals);
            } else {
                threaded::<Hybrid>(seed, commits, home_update, &mut totals);
            }
        }
        eprintln!("[model_threads] {home_update:?}: {seeds} seeds x {commits} commits: {totals:?}");
        assert!(totals.rebased_commits > 0 && totals.merge_commits > 0 && totals.seal_commits > 0);
    }
}

// ---- the one measurement -------------------------------------------------------------------------

fn percentile(
    sorted: &[u64],
    quantile: f64,
) -> f64 {
    sorted[((sorted.len() - 1) as f64 * quantile).round() as usize] as f64 / 1000.0
}

/// FTB_DOCS=1000000 FTB_WRITES=200000 FTB_HOME=rewrite|alias \
///   cargo test --release -p graph ftspike_maintenance_measure -- --ignored --nocapture
///
/// The S1 corpus as one segment, then sustained single-document updates from one writer while
/// a maintenance thread seals every frozen head, merges the small segments eight at a time and,
/// halfway, merges everything including the big segment. Two readers count postings throughout.
#[test]
#[ignore = "spike measurement"]
fn ftspike_maintenance_measure() {
    use super::bench::{Corpus, live};
    let documents = environment("FTB_DOCS", 1_000_000);
    let writes = environment("FTB_WRITES", 200_000);
    let home_update = match std::env::var("FTB_HOME").as_deref() {
        Ok("alias") => HomeUpdate::Alias,
        _ => HomeUpdate::RewriteDocumentTable,
    };
    let rebase = match std::env::var("FTB_REBASE").as_deref() {
        Ok("replay") => RebaseStrategy::ReplayChanges,
        _ => RebaseStrategy::ApplyResults,
    };
    let vocabulary_size = 200_000;
    let mut corpus = Corpus::new(vocabulary_size, 42);
    let baseline = live();
    let initial: Vec<(u64, Arc<Doc>)> = (0..documents)
        .map(|id| (id, Arc::new(analyse([corpus.text(50).as_str()]))))
        .collect();
    let store = Arc::new(Store::<Hybrid>::new(&initial, 65_536, home_update).with_rebase(rebase));
    drop(initial);
    let built = live() - baseline;
    eprintln!(
        "[measure] {home_update:?}, {rebase:?}: built {documents} documents, {:.0} B/doc live",
        built as f64 / documents as f64
    );
    let probe_terms: Vec<String> = {
        let mut probe = Corpus::new(vocabulary_size, 42);
        // Words of mixed rank, drawn the way documents draw them but deduplicated.
        let text = probe.text(4000);
        let set: BTreeSet<&str> = text.split(' ').collect();
        set.into_iter().map(str::to_owned).collect()
    };

    let stop = Arc::new(AtomicBool::new(false));
    let halfway = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(0));
    let maintenance_log: Arc<Mutex<Vec<String>>> = Arc::default();
    let reads = Arc::new(AtomicU64::new(0));
    let mut write_nanoseconds: Vec<u64> = Vec::with_capacity(writes as usize);

    std::thread::scope(|scope| {
        let mut background = Vec::new();
        {
            let (store, stop, halfway, peak, log) =
                (store.clone(), stop.clone(), halfway.clone(), peak.clone(), maintenance_log.clone());
            background.push(scope.spawn(move || {
                let mut big_merge_done = false;
                let record = |kind: &str, job: Duration, held: Duration, documents: u64| {
                    log.lock().unwrap().push(format!(
                        "{kind}: {documents} documents, job {:.1} ms off-lock, commit lock held {:.1} us",
                        job.as_secs_f64() * 1e3,
                        held.as_secs_f64() * 1e6
                    ));
                };
                while !stop.load(Ordering::Relaxed) {
                    peak.fetch_max((live() - baseline).max(0) as u64, Ordering::Relaxed);
                    if let Some(job) = store.next_seal_job() {
                        let started = Instant::now();
                        let result = job.run();
                        let took = started.elapsed();
                        let MaintenanceResult::Sealed { segment, .. } = &result else { unreachable!() };
                        let count = segment.document_ids().len() as u64;
                        record("seal", took, store.commit_maintenance(result), count);
                        continue;
                    }
                    let everything = !big_merge_done && halfway.load(Ordering::Relaxed);
                    let job = store.next_merge_job(|candidates| {
                        if everything {
                            return candidates.iter().map(|c| c.container).collect();
                        }
                        let small: Vec<ContainerId> = candidates
                            .iter()
                            .filter(|c| c.documents < 100_000)
                            .map(|c| c.container)
                            .collect();
                        if small.len() >= 8 { small } else { Vec::new() }
                    });
                    match job {
                        Some(job) => {
                            big_merge_done |= everything;
                            let started = Instant::now();
                            let result = job.run();
                            let took = started.elapsed();
                            peak.fetch_max((live() - baseline).max(0) as u64, Ordering::Relaxed);
                            let MaintenanceResult::Merged { output, .. } = &result else { unreachable!() };
                            let count = output.as_ref().map_or(0, |(_, s)| s.document_ids().len() as u64);
                            let kind = if everything { "merge of everything" } else { "merge of small segments" };
                            record(kind, took, store.commit_maintenance(result), count);
                        }
                        None => std::thread::sleep(Duration::from_micros(200)),
                    }
                }
            }));
        }
        for reader in 0..2u64 {
            let (store, stop, reads) = (store.clone(), stop.clone(), reads.clone());
            let probe_terms = &probe_terms;
            background.push(scope.spawn(move || {
                let mut random = Random(reader);
                while !stop.load(Ordering::Relaxed) {
                    let version = store.snapshot();
                    for _ in 0..16 {
                        let term = &probe_terms[random.below(probe_terms.len() as u64) as usize];
                        assert_eq!(
                            version.count_postings(term),
                            version.document_frequency(term),
                            "df({term}) against its postings on a held version"
                        );
                        reads.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }));
        }
        let _stop_on_exit = StopOnDrop(stop.clone());
        let started = Instant::now();
        for write in 0..writes {
            if write == writes / 2 {
                halfway.store(true, Ordering::Relaxed);
            }
            let id = corpus.next_u64() % documents;
            let document = Arc::new(analyse([corpus.text(50).as_str()]));
            let begun = Instant::now();
            let mut transaction = store.begin();
            transaction.apply(id, Some(document));
            drop(store.commit(transaction));
            write_nanoseconds.push(begun.elapsed().as_nanos() as u64);
        }
        let elapsed = started.elapsed();
        // Let maintenance finish what it has (the big merge may still be running).
        std::thread::sleep(Duration::from_millis(200));
        stop.store(true, Ordering::Relaxed);
        for thread in background {
            thread.join().expect("a background thread failed");
        }
        eprintln!(
            "[measure] {writes} single-document commits in {:.1} s ({:.0}/s), {} reader lookups",
            elapsed.as_secs_f64(),
            writes as f64 / elapsed.as_secs_f64(),
            reads.load(Ordering::Relaxed)
        );
    });
    let halves = write_nanoseconds.split_at(write_nanoseconds.len() / 2);
    for (name, part) in [("all", &write_nanoseconds[..]), ("first half", halves.0), ("second half", halves.1)] {
        let mut sorted = part.to_vec();
        sorted.sort_unstable();
        eprintln!(
            "[measure] write (begin + apply + commit) us, {name}: p50 {:.1} p99 {:.1} p99.9 {:.1} max {:.1}",
            percentile(&sorted, 0.5),
            percentile(&sorted, 0.99),
            percentile(&sorted, 0.999),
            percentile(&sorted, 1.0)
        );
    }
    let metrics = &store.metrics;
    eprintln!(
        "[measure] seals {} merges {}; longest commit-lock hold by maintenance {:.1} us; rebased writer commits {} (longest rebase {:.1} us)",
        metrics.seal_commits.load(Ordering::Relaxed),
        metrics.merge_commits.load(Ordering::Relaxed),
        metrics.longest_maintenance_hold.load(Ordering::Relaxed) as f64 / 1000.0,
        metrics.rebased_commits.load(Ordering::Relaxed),
        metrics.longest_rebase.load(Ordering::Relaxed) as f64 / 1000.0
    );
    let log = maintenance_log.lock().unwrap();
    let seals: Vec<&String> = log.iter().filter(|line| line.starts_with("seal")).collect();
    for line in seals.iter().take(3) {
        eprintln!("[measure] {line}");
    }
    for line in log.iter().filter(|line| line.starts_with("merge")) {
        eprintln!("[measure] {line}");
    }
    let last = store.snapshot();
    let (frozen, sealed) = count_kinds(&last);
    eprintln!(
        "[measure] end: {frozen} frozen, {sealed} sealed, {} aliases; live {:.0} B/doc, peak {:.0} B/doc, segments {:.0} B/doc",
        last.aliases.len(),
        (live() - baseline) as f64 / documents as f64,
        peak.load(Ordering::Relaxed) as f64 / documents as f64,
        last.segment_bytes() as f64 / documents as f64
    );
    assert_eq!(last.live_documents, documents);
}
