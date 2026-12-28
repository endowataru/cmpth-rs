//! Test-only convenience shim bound to [`DefaultDualTaskSystem`], mirroring
//! what `cmpth::default` used to provide as public API. Kept here instead of
//! in the crate: it's genuinely useful for terse test bodies, but a
//! trait-based library shouldn't ship an opinionated "the default" entry
//! point in its public API when several equally-valid default systems exist
//! (`DefaultStackfulOnlyTaskSystem`, `DefaultStacklessOnlyTaskSystem`, …).

#![allow(dead_code)]

pub mod conformance;

use cmpth::{
    BlockOnSystem, DefaultDualTaskSystem, JoinHandleLike, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem,
};

pub fn run<F, R>(num_workers: usize, root: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    // `DefaultDualTaskSystem` implements both `StackfulInitSystem` and
    // `StacklessInitSystem` (it's a dual system), so plain `::builder()`
    // is ambiguous — disambiguate to the stackful one explicitly.
    <DefaultDualTaskSystem as StackfulInitSystem>::builder().workers(num_workers).run(root)
}

pub fn spawn<T, F>(f: F) -> <DefaultDualTaskSystem as SpawnableStackfulTaskSystem>::JoinHandle<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    DefaultDualTaskSystem::spawn(f)
}

/// Spawn a `Future` as a stackless task from stackful ULT context, blocking
/// until the spawn itself completes (not the task) and returning a handle
/// that can be `.join()`ed like any other.
pub fn spawn_async<T, F>(f: F) -> <DefaultDualTaskSystem as SpawnableStackfulTaskSystem>::JoinHandle<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    DefaultDualTaskSystem::block_on(cmpth::resumable::stackless::thread::spawn_async::<
        DefaultDualTaskSystem,
        T,
        F,
        _,
    >(move || f))
}

pub fn yield_now() {
    DefaultDualTaskSystem::yield_now();
}

pub type Mutex<T> = cmpth::McsMutex<DefaultDualTaskSystem, T>;
pub type Condvar = cmpth::McsCondvar<DefaultDualTaskSystem>;
pub type Barrier = cmpth::UltBarrier<DefaultDualTaskSystem>;

/// A fork-join tree: `fib(n)` spawning one task per call.
pub fn fib<S: SpawnableStackfulTaskSystem>(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let h = S::spawn(move || fib::<S>(n - 1));
    let b = fib::<S>(n - 2);
    JoinHandleLike::join(h) + b
}

// --- A lock's view of its thread ---------------------------------------------

thread_local!(static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

/// Enter a section that belongs to the calling thread; how many are open on
/// it already.  Not inlined: a task may have changed its thread.
#[allow(dead_code)]
#[inline(never)]
pub fn enter() -> u32 {
    DEPTH.with(|d| d.replace(d.get() + 1))
}

/// Leave it.
#[allow(dead_code)]
#[inline(never)]
pub fn leave() {
    DEPTH.with(|d| d.set(d.get() - 1));
}
