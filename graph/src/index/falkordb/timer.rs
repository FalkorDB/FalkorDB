//! The index builder's timer ([`online_build`]): runs tasks at their time.
//!
//! [`online_build`]: super::online_build

use std::io;
use std::mem;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use parking_lot::Mutex;

/// A task, and when it is due.
type Timed = (Instant, Box<dyn FnOnce() + Send>);

/// Runs tasks at their time, all on one thread, which starts with the first task.
#[derive(Default)]
pub(crate) struct Timer(Mutex<State>);

#[derive(Default)]
enum State {
    /// No task has come yet.
    #[default]
    Unused,
    /// What hands the thread its tasks, and the thread.
    Running(Sender<Timed>, JoinHandle<()>),
    Stopped,
}

impl Timer {
    /// Runs `task` at `due`. Every task shares the thread, so it must not take long: it may put what
    /// does on a pool. Never once the timer has stopped.
    ///
    /// # Errors
    ///
    /// If the thread does not start. The task is lost, and the next one tries again.
    pub(crate) fn run_at(
        &self,
        due: Instant,
        task: impl FnOnce() + Send + 'static,
    ) -> io::Result<()> {
        let mut state = self.0.lock();
        if matches!(*state, State::Unused) {
            let (sender, receiver) = channel();
            let thread = thread::Builder::new().name("falkordb-index-timer".into());
            *state = State::Running(sender, thread.spawn(move || run_tasks(&receiver))?);
        }
        if let State::Running(tasks, _) = &*state {
            _ = tasks.send((due, Box::new(task)));
        }
        drop(state);
        Ok(())
    }

    /// Stops, for good, and waits for a task that is running. Those not due yet are dropped.
    pub(crate) fn stop(&self) {
        let state = mem::replace(&mut *self.0.lock(), State::Stopped);
        if let State::Running(tasks, thread) = state {
            // The thread ends once nothing can hand it a task: it never waits for anything else.
            drop(tasks);
            _ = thread.join();
        }
    }
}

/// Runs each of `tasks` at its time, the earliest first, and sleeps between them. Ends when `tasks`
/// closes, leaving those that are not due yet.
fn run_tasks(tasks: &Receiver<Timed>) {
    let mut waiting: Vec<Timed> = Vec::new();
    loop {
        // What has come by now, before the earliest is picked: the thread may be late.
        waiting.extend(tasks.try_iter());
        let earliest = (0..waiting.len()).min_by_key(|&at| waiting[at].0);
        let next = match earliest.map(|at| (at, waiting[at].0)) {
            Some((at, due)) => {
                let left = due.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    let (_, task) = waiting.swap_remove(at);
                    task();
                    continue;
                }
                tasks.recv_timeout(left)
            }
            None => tasks.recv().map_err(RecvTimeoutError::from),
        };
        match next {
            Ok(task) => waiting.push(task),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::channel;
    use std::time::{Duration, Instant};

    use crate::index::falkordb::online_build::{Builder, LocalHost, SIZING};

    /// The timer runs each task when it is due, whatever order they came in, and none before. It ends
    /// with the builder, and drops what is not due yet.
    #[test]
    fn the_timer_runs_tasks_as_they_are_due_until_the_builder_stops() {
        let builder = Builder::new(SIZING, Arc::new(LocalHost::default()));
        let (sender, receiver) = channel();
        let start = Instant::now();
        let run_at = |ms: u64| {
            let sender = sender.clone();
            let due = start + Duration::from_millis(ms);
            builder.run_at(due, move || _ = sender.send((ms, due <= Instant::now())));
        };
        [90, 30, 60, 3_600_000].into_iter().for_each(run_at);
        for ms in [30, 60, 90] {
            let ran = receiver.recv_timeout(Duration::from_secs(10));
            assert_eq!(ran, Ok((ms, true)));
        }
        assert!(builder.stop_within(Duration::from_secs(10)));
        run_at(0);
        drop(sender);
        assert_eq!(
            receiver.iter().count(),
            0,
            "a task ran, or is kept, after the stop"
        );
    }
}
