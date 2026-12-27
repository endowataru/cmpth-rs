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
//! 4. gives way to other background tasks only when it waits or yields, so
//!    a long computation yields now and then.
//!
//! How is the system's business: a pool of its own
//! (`resumable::common::background`), an OS thread, or preemption.
//! `worker_num` in a background task says nothing about the program's
//! workers.  Background tasks do not keep the process alive.

use std::future::Future;

use super::stackful::SpawnableStackfulTaskSystem;
use super::stackless::StacklessTaskSystem;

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
