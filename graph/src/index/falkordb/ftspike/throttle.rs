//! SPIKE P21: a writer throttle on the maintenance backlog, and a timer on every hold of the
//! commit lock.
//!
//! The throttle. A writer about to commit a change to indexed text reads the backlog `level` of
//! the published version and waits `w_max * min(1, (level - start) / (cap - start))` when the level
//! is above `start`. The wait holds no lock (it happens before the writer forks a version, so not
//! even the writer mutex is held), has a deadline, and ends early when a maintenance commit lowers
//! the level below what it was when the wait began. A commit that changes no indexed text never
//! waits. What the level counts is the store's choice (`Level`).
//!
//! The holds. Each place that takes the commit lock records how long it held it, by kind
//! ([`Hold`]): count, total, longest and a power-of-two histogram for the 99th percentile.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// What the backlog level counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Frozen heads waiting for a seal (segments) or a merge (buffered tree).
    Frozen,
    /// Every container a reader goes through: sealed segments and frozen heads (segments only).
    Containers,
    /// The share of dead documents in the sealed segments, in percent (segments only).
    DeadPercent,
}

static ON: AtomicBool = AtomicBool::new(false);
static W_MAX_MICROSECONDS: AtomicU64 = AtomicU64::new(250_000);
static START: AtomicU64 = AtomicU64::new(2);
static CAP: AtomicU64 = AtomicU64::new(8);
/// 0 frozen, 1 containers, 2 dead percent.
static LEVEL: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_throttle(
    on: bool,
    w_max_microseconds: u64,
    start: u64,
    cap: u64,
    level: Level,
) {
    assert!(
        !on || cap > start,
        "FTP_THROTTLE_CAP must be above FTP_THROTTLE_START"
    );
    ON.store(on, Ordering::Relaxed);
    W_MAX_MICROSECONDS.store(w_max_microseconds, Ordering::Relaxed);
    START.store(start, Ordering::Relaxed);
    CAP.store(cap, Ordering::Relaxed);
    LEVEL.store(
        match level {
            Level::Frozen => 0,
            Level::Containers => 1,
            Level::DeadPercent => 2,
        },
        Ordering::Relaxed,
    );
}

pub fn spike_throttle() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn spike_throttle_level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        0 => Level::Frozen,
        1 => Level::Containers,
        _ => Level::DeadPercent,
    }
}

/// `w_max`, `start` and `cap` as set.
pub fn spike_throttle_settings() -> (Duration, u64, u64) {
    (
        Duration::from_micros(W_MAX_MICROSECONDS.load(Ordering::Relaxed)),
        START.load(Ordering::Relaxed),
        CAP.load(Ordering::Relaxed),
    )
}

/// The wait the formula gives for `level`.
pub fn planned_wait(level: u64) -> Duration {
    let (w_max, start, cap) = spike_throttle_settings();
    if level <= start {
        return Duration::ZERO;
    }
    let share = ((level - start) as f64 / (cap - start) as f64).min(1.0);
    w_max.mul_f64(share)
}

/// What the throttle did, for the report.
#[derive(Default)]
pub struct ThrottleCounters {
    /// Commits that asked: changed indexed text, throttle on.
    pub asked: AtomicU64,
    /// Commits that changed no indexed text: never wait.
    pub untouched: AtomicU64,
    pub waits: AtomicU64,
    /// Waits a publish ended before their deadline.
    pub ended_early: AtomicU64,
    pub wait_nanoseconds: AtomicU64,
    pub longest_wait: AtomicU64,
}

pub static THROTTLE_COUNTERS: ThrottleCounters = ThrottleCounters {
    asked: AtomicU64::new(0),
    untouched: AtomicU64::new(0),
    waits: AtomicU64::new(0),
    ended_early: AtomicU64::new(0),
    wait_nanoseconds: AtomicU64::new(0),
    longest_wait: AtomicU64::new(0),
};

/// One per store: maintenance commits signal it after they publish.
#[derive(Default)]
pub struct Throttle {
    signal: Mutex<u64>,
    published: Condvar,
}

impl Throttle {
    /// After a maintenance commit published (the commit lock is no longer held).
    pub fn notify(&self) {
        if !spike_throttle() {
            return;
        }
        *self.signal.lock().unwrap() += 1;
        self.published.notify_all();
    }

    /// Before a writer commit: wait as the formula says, without any lock of the store held.
    /// `touches_text`: the commit changes indexed text. Returns how long it waited (zero when it
    /// did not).
    pub fn before_commit(
        &self,
        touches_text: bool,
        level: impl Fn() -> u64,
    ) -> Duration {
        if !spike_throttle() {
            return Duration::ZERO;
        }
        let counters = &THROTTLE_COUNTERS;
        if !touches_text {
            counters.untouched.fetch_add(1, Ordering::Relaxed);
            return Duration::ZERO;
        }
        counters.asked.fetch_add(1, Ordering::Relaxed);
        let first = level();
        let wait = planned_wait(first);
        if wait.is_zero() {
            return Duration::ZERO;
        }
        let started = Instant::now();
        let deadline = started + wait;
        let mut early = false;
        let mut signal = self.signal.lock().unwrap();
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (next, _) = self.published.wait_timeout(signal, deadline - now).unwrap();
            signal = next;
            // Read the level without the signal's mutex: it loads the published version only.
            drop(signal);
            let lowered = level() < first;
            signal = self.signal.lock().unwrap();
            if lowered {
                early = true;
                break;
            }
        }
        drop(signal);
        let waited = started.elapsed();
        let nanoseconds = waited.as_nanos() as u64;
        counters.waits.fetch_add(1, Ordering::Relaxed);
        if early {
            counters.ended_early.fetch_add(1, Ordering::Relaxed);
        }
        counters
            .wait_nanoseconds
            .fetch_add(nanoseconds, Ordering::Relaxed);
        counters
            .longest_wait
            .fetch_max(nanoseconds, Ordering::Relaxed);
        waited
    }
}

pub fn throttle_counters_reset() {
    let counters = &THROTTLE_COUNTERS;
    for counter in [
        &counters.asked,
        &counters.untouched,
        &counters.waits,
        &counters.ended_early,
        &counters.wait_nanoseconds,
        &counters.longest_wait,
    ] {
        counter.store(0, Ordering::Relaxed);
    }
}

// ---- the commit lock's holds ----------------------------------------------------------------

/// Every place that takes a store's commit lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Hold {
    /// Segments: `begin` clears the log and clones the published version.
    SegmentBegin,
    /// Segments: a writer's commit (gate and fold waits excluded: the lock is released while
    /// waiting), with its rebase.
    SegmentWriterCommit,
    /// Segments: of the writer's commit, the rebase alone (replay onto the published version).
    SegmentWriterRebase,
    /// Segments: a seal's publish (`commit_maintenance_locked`), all of it.
    SegmentSealCommit,
    /// Segments: a merge's publish (`commit_maintenance_locked`), all of it.
    SegmentMergeCommit,
    /// Segments: of a seal's or a merge's publish, the clone of the published version.
    SegmentMaintenanceClone,
    /// Segments: of a merge's publish, `apply_maintenance` (container surgery, the deletes made
    /// after the job's snapshot carried over, the entity map).
    SegmentMergeApply,
    /// Segments: of a merge's apply, the deletes made in the inputs after the job's snapshot,
    /// carried over to the output (with the check that none the job saw is missing).
    SegmentMergeCarryOver,
    /// Segments: a merge's look at the map log that found too much left to catch up under it.
    SegmentMapLook,
    /// Segments: registering a map rewrite.
    SegmentMapRegister,
    /// Segments: picking a seal or merge job.
    SegmentPickJob,
    /// Segments: P16's fold publish.
    SegmentFold,
    /// Buffered tree: a writer's commit (adopt the merged tree, publish).
    BufferedWriterCommit,
    /// Buffered tree: P16's private commit.
    BufferedPrivateCommit,
    /// Buffered tree: a merge's publish.
    BufferedMergeCommit,
    /// Buffered tree: P16's fold publish.
    BufferedFold,
}

pub const HOLDS: [(Hold, &str); 16] = [
    (
        Hold::SegmentBegin,
        "segments begin (clone the published version)",
    ),
    (
        Hold::SegmentWriterCommit,
        "segments writer commit (all of it under the lock)",
    ),
    (
        Hold::SegmentWriterRebase,
        "segments writer commit: the rebase part",
    ),
    (Hold::SegmentSealCommit, "segments seal publish"),
    (Hold::SegmentMergeCommit, "segments merge publish"),
    (
        Hold::SegmentMaintenanceClone,
        "segments seal or merge publish: the version clone",
    ),
    (
        Hold::SegmentMergeApply,
        "segments merge publish: apply (surgery, deletes carried over, map)",
    ),
    (
        Hold::SegmentMergeCarryOver,
        "segments merge publish: apply, the deletes carried over",
    ),
    (
        Hold::SegmentMapLook,
        "segments merge: a look at the map log, too much left",
    ),
    (
        Hold::SegmentMapRegister,
        "segments merge: register a map rewrite",
    ),
    (Hold::SegmentPickJob, "segments pick a seal or merge job"),
    (Hold::SegmentFold, "segments fold publish (P16)"),
    (
        Hold::BufferedWriterCommit,
        "buffered writer commit (adopt, publish)",
    ),
    (Hold::BufferedPrivateCommit, "buffered private commit (P16)"),
    (Hold::BufferedMergeCommit, "buffered merge publish"),
    (Hold::BufferedFold, "buffered fold publish (P16)"),
];

const BUCKETS: usize = 40;

pub struct HoldStats {
    pub count: AtomicU64,
    pub total: AtomicU64,
    pub longest: AtomicU64,
    /// With `FTP_HOLD_CPU`: the thread's CPU time during the longest hold (set with it, so a race
    /// between two holds can pair one's wall time with the other's CPU time).
    pub longest_on_cpu: AtomicU64,
    /// With `FTP_HOLD_CPU`: the most CPU time a hold of this kind took.
    pub most_cpu: AtomicU64,
    /// Bucket `b`: holds of `[2^b, 2^(b+1))` nanoseconds.
    pub buckets: [AtomicU64; BUCKETS],
}

#[allow(
    clippy::declare_interior_mutable_const,
    reason = "the initialiser of a static array"
)]
const HOLD_STATS: HoldStats = HoldStats {
    count: AtomicU64::new(0),
    total: AtomicU64::new(0),
    longest: AtomicU64::new(0),
    longest_on_cpu: AtomicU64::new(0),
    most_cpu: AtomicU64::new(0),
    buckets: [const { AtomicU64::new(0) }; BUCKETS],
};

pub static HOLD_TABLE: [HoldStats; HOLDS.len()] = [HOLD_STATS; HOLDS.len()];

static HOLD_CPU: AtomicBool = AtomicBool::new(false);

pub fn spike_set_hold_cpu(on: bool) {
    HOLD_CPU.store(on, Ordering::Relaxed);
}

thread_local! {
    /// The thread's CPU clock when it last took a lock whose hold is timed (`hold_started`).
    static HOLD_CPU_MARK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `struct timespec` on the 64-bit targets the spike runs on (Linux and macOS).
#[repr(C)]
struct Timespec {
    seconds: i64,
    nanoseconds: i64,
}

unsafe extern "C" {
    fn clock_gettime(
        clock: i32,
        now: *mut Timespec,
    ) -> i32;
}

#[cfg(target_os = "macos")]
const CLOCK_THREAD_CPUTIME_ID: i32 = 16;
#[cfg(not(target_os = "macos"))]
const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

/// The calling thread's CPU time, nanoseconds.
fn thread_cpu_nanoseconds() -> u64 {
    let mut now = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    // SAFETY: `now` is a valid timespec to write, and the clock id is the platform's thread CPU
    // clock.
    unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    now.seconds as u64 * 1_000_000_000 + now.nanoseconds as u64
}

/// The start of a whole hold: the wall clock, and with `FTP_HOLD_CPU` the thread's CPU clock for
/// `note_hold_whole`. Wall time alone counts the time the holder was descheduled.
pub fn hold_started() -> Instant {
    if HOLD_CPU.load(Ordering::Relaxed) {
        HOLD_CPU_MARK.with(|mark| mark.set(thread_cpu_nanoseconds()));
    }
    Instant::now()
}

/// A whole hold that began at `hold_started` on this thread: its wall time, and its CPU time.
pub fn note_hold_whole(
    kind: Hold,
    started: Instant,
) {
    let held = started.elapsed();
    let on_cpu = HOLD_CPU
        .load(Ordering::Relaxed)
        .then(|| thread_cpu_nanoseconds().saturating_sub(HOLD_CPU_MARK.with(std::cell::Cell::get)));
    note(kind, held, on_cpu);
}

/// A part of a hold (no CPU time), or a hold timed by its caller.
pub fn note_hold(
    kind: Hold,
    held: Duration,
) {
    note(kind, held, None);
}

fn note(
    kind: Hold,
    held: Duration,
    on_cpu: Option<u64>,
) {
    let nanoseconds = held.as_nanos() as u64;
    let stats = &HOLD_TABLE[kind as usize];
    stats.count.fetch_add(1, Ordering::Relaxed);
    stats.total.fetch_add(nanoseconds, Ordering::Relaxed);
    let longest = stats.longest.fetch_max(nanoseconds, Ordering::Relaxed);
    if let Some(on_cpu) = on_cpu {
        if nanoseconds > longest {
            stats.longest_on_cpu.store(on_cpu, Ordering::Relaxed);
        }
        stats.most_cpu.fetch_max(on_cpu, Ordering::Relaxed);
    }
    let bucket = (63 - nanoseconds.max(1).leading_zeros() as usize).min(BUCKETS - 1);
    stats.buckets[bucket].fetch_add(1, Ordering::Relaxed);
}

pub fn holds_reset() {
    for stats in &HOLD_TABLE {
        stats.count.store(0, Ordering::Relaxed);
        stats.total.store(0, Ordering::Relaxed);
        stats.longest.store(0, Ordering::Relaxed);
        stats.longest_on_cpu.store(0, Ordering::Relaxed);
        stats.most_cpu.store(0, Ordering::Relaxed);
        for bucket in &stats.buckets {
            bucket.store(0, Ordering::Relaxed);
        }
    }
}

/// One line per kind that was held: count, mean, p99 (the upper edge of its power-of-two
/// bucket, so within 2x), longest; microseconds.
pub fn holds_report() -> Vec<String> {
    let mut lines = Vec::new();
    for (kind, label) in HOLDS {
        let stats = &HOLD_TABLE[kind as usize];
        let count = stats.count.load(Ordering::Relaxed);
        if count == 0 {
            continue;
        }
        let target = (count as f64 * 0.99).ceil() as u64;
        let mut seen = 0u64;
        let mut p99 = 0u64;
        for (bucket, value) in stats.buckets.iter().enumerate() {
            seen += value.load(Ordering::Relaxed);
            if seen >= target {
                p99 = 1u64 << (bucket + 1);
                break;
            }
        }
        let cpu = if HOLD_CPU.load(Ordering::Relaxed) && stats.most_cpu.load(Ordering::Relaxed) > 0
        {
            format!(
                " (on CPU {:.1} us of it); most CPU of one hold {:.1} us",
                stats.longest_on_cpu.load(Ordering::Relaxed) as f64 / 1e3,
                stats.most_cpu.load(Ordering::Relaxed) as f64 / 1e3,
            )
        } else {
            String::new()
        };
        lines.push(format!(
            "{label}: {count} holds, mean {:.2} us, p99 under {:.1} us, longest {:.1} us{cpu}",
            stats.total.load(Ordering::Relaxed) as f64 / 1e3 / count as f64,
            p99 as f64 / 1e3,
            stats.longest.load(Ordering::Relaxed) as f64 / 1e3,
        ));
    }
    lines
}

/// SPIKE P21 (b): the cheap moves out of the commit lock (the fork's drop, the clone in `begin`,
/// the writer's replay with a check under the lock).
static TRIM: AtomicBool = AtomicBool::new(false);

pub fn spike_set_lock_trim(on: bool) {
    TRIM.store(on, Ordering::Relaxed);
}

/// What the trim did.
pub struct LockTrimCounters {
    /// Writer commits that found a maintenance commit published after their last replay off the
    /// lock, and went back out to replay again.
    pub writer_retries: AtomicU64,
    /// Deletes a merge carried over to its output off the lock, and under it.
    pub carried_off_lock: AtomicU64,
    pub carried_under_lock: AtomicU64,
}

pub static LOCK_TRIM_COUNTERS: LockTrimCounters = LockTrimCounters {
    writer_retries: AtomicU64::new(0),
    carried_off_lock: AtomicU64::new(0),
    carried_under_lock: AtomicU64::new(0),
};

/// For the checks: a pause between the writer's last replay off the lock and taking the lock, so
/// that maintenance commits land in between and the writer has to go back out.
static TRIM_GAP_MICROSECONDS: AtomicU64 = AtomicU64::new(0);

pub fn spike_set_lock_trim_gap(microseconds: u64) {
    TRIM_GAP_MICROSECONDS.store(microseconds, Ordering::Relaxed);
}

pub fn spike_lock_trim_gap() -> Duration {
    Duration::from_micros(TRIM_GAP_MICROSECONDS.load(Ordering::Relaxed))
}

pub fn spike_lock_trim() -> bool {
    TRIM.load(Ordering::Relaxed)
}

/// Notes how long it lived as a hold of `kind`: create it right after taking the lock, and let it
/// drop just before the lock is let go.
pub struct HoldTimer {
    kind: Hold,
    started: Instant,
}

impl HoldTimer {
    pub fn new(kind: Hold) -> Self {
        Self {
            kind,
            started: hold_started(),
        }
    }
}

impl Drop for HoldTimer {
    fn drop(&mut self) {
        note_hold_whole(self.kind, self.started);
    }
}
