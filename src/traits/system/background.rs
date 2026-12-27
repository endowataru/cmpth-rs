//! Background tasks: ordinary tasks that proceed whatever the program's own
//! tasks do.
//!
//! A task of a worker pool waits for a worker: while all of them compute it
//! stands still, and without a pool there is none.  Work others depend on
//! meanwhile (a lock server, a collective's steps, a transport's requests)
//! needs more.  A background task
//!
//! 1. proceeds while the program's tasks compute or poll, and without any
//!    pool of the program;
//! 2. does what any task of the system does: it waits, takes locks, wakes
//!    and is woken, spawns, and is joined, by the program's tasks too;
//! 3. never makes a task of the program wait for it unasked: a system that
//!    makes room for it by interrupting a task lets that task go on
//!    whatever the background task waits for (the interrupted one may hold
//!    a lock of `malloc` or a transport);
//! 4. gives way only when it waits or yields, so a long computation yields
//!    now and then, and it waits through the system, never by blocking its
//!    OS thread: an idle worker of the program may be running it, and would
//!    be held up as well.
//!
//! How is the system's business: a pool of its own
//! (`resumable::common::background`), an OS thread, or preemption.
//! `worker_num` in a background task says nothing about the program's
//! workers.  Background tasks do not keep the process alive.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::duty::{AlarmRingerOf, DutySystem, DutyTimeOf};
use super::stackful::SpawnableStackfulTaskSystem;
use super::stackless::StacklessTaskSystem;
use crate::traits::component::duty::{AlarmLike, AlarmRingerLike, DutyClock, DutyService};
use crate::traits::BlockOnSystem;

/// Background tasks with a stack of their own (see the module doc).
pub trait StackfulBackgroundSystem: SpawnableStackfulTaskSystem {
    /// [`spawn`](SpawnableStackfulTaskSystem::spawn) in the background,
    /// from any thread.  Dropping the handle detaches the task; joining is
    /// for tasks of the system.
    fn background<T, F>(f: F) -> Self::JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static;
}

/// Background tasks that are futures (see the module doc).
pub trait StacklessBackgroundSystem: StacklessTaskSystem {
    /// [`spawn`](StacklessTaskSystem::spawn) in the background, from any
    /// thread.
    fn background<T, F, Mk>(mk: Mk) -> Self::SpawnHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        Mk: FnOnce() -> F + Send + 'static,
        T: Send + 'static;
}

/// A background task that runs `body` again and again: the usual shape of a
/// server or a periodic job that waits.  `body` gets the current time and
/// returns when to run next (`None`: once rung), like a duty's `run`, but may
/// wait like any task.  [`paced`](crate::traits::paced) makes one with a
/// period, backoff and touches.
///
/// Dropping it waits for the run in progress and for `body` itself to be
/// dropped; `body` must not drop its own loop.  If `body` panics it never
/// runs again.
pub struct BackgroundLoop<S: DutySystem> {
    ringer: AlarmRingerOf<S>,
    flags: Arc<LoopFlags>,
    yield_now: fn(),
}

#[derive(Default)]
struct LoopFlags {
    stop: AtomicBool,
    done: AtomicBool,
}

impl<S: StackfulBackgroundSystem + BlockOnSystem + DutySystem> BackgroundLoop<S> {
    /// First run at `first` (`None`: once rung).
    pub fn start<F>(first: Option<DutyTimeOf<S>>, body: F) -> Self
    where
        F: FnMut(DutyTimeOf<S>) -> Option<DutyTimeOf<S>> + Send + 'static,
    {
        struct Done(Arc<LoopFlags>);
        impl Drop for Done {
            fn drop(&mut self) {
                self.0.done.store(true, Ordering::Release);
            }
        }
        let mut alarm = S::alarm();
        let ringer = alarm.ringer();
        let flags = Arc::new(LoopFlags::default());
        let done = Done(Arc::clone(&flags));
        drop(<S as StackfulBackgroundSystem>::background(move || {
            // Dropped in reverse order, also on a panic: `body`, then `done`.
            let done = done;
            let mut body = body;
            let mut next = first;
            loop {
                S::block_on(alarm.wait(next));
                if done.0.stop.load(Ordering::Acquire) {
                    return;
                }
                next = body(<S::Duties as DutyService>::Clock::now());
                // Always due: `wait` would not suspend, so give way here.
                if next.is_some_and(|t| t <= <S::Duties as DutyService>::Clock::now()) {
                    S::yield_now();
                }
            }
        }));
        BackgroundLoop { ringer, flags, yield_now: S::yield_now }
    }
}

impl<S: DutySystem> BackgroundLoop<S> {
    /// Ask for a run now.  Never blocks.
    pub fn ring(&self) {
        self.ringer.ring();
    }

    /// Rings it, for code that does not own it.
    pub fn ringer(&self) -> AlarmRingerOf<S> {
        self.ringer.clone()
    }
}

impl<S: DutySystem> Drop for BackgroundLoop<S> {
    fn drop(&mut self) {
        self.flags.stop.store(true, Ordering::Release);
        self.ringer.ring();
        while !self.flags.done.load(Ordering::Acquire) {
            (self.yield_now)();
        }
    }
}
