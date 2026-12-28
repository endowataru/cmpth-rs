//! Tasks that keep their base thread.

use super::stackful::SpawnableStackfulTaskSystem;

/// A system whose tasks can keep the base thread they run on for a while
/// without keeping a worker from the other tasks: another thread takes the
/// worker over.
///
/// A dual system is one if its configuration says so:
///
/// ```
/// use cmpth::{StackfulBlockingSystem, StackfulBuilder, StackfulInitSystem};
///
/// pub struct M;
/// cmpth::worker_tls_anchor!(M);
/// cmpth::impl_with_defaults! {
///     impl cmpth::UltDualConfig for M { type Threads = cmpth::SwitchingThreads; }
/// }
/// type S = cmpth::UltDualSystem<M>;
///
/// S::builder().workers(1).run(|| assert_eq!(S::blocking(|| 1) + S::elsewhere(|| 2), 3));
/// ```
///
/// With the default, [`FixedThreads`](crate::FixedThreads), it is not:
///
/// ```compile_fail,E0277
/// use cmpth::StackfulBlockingSystem;
///
/// cmpth::DefaultDualTaskSystem::blocking(|| 1);
/// ```
///
/// Both functions cost two hand-overs between threads.  Where there is no
/// worker to give away, `f` runs in place: on a thread of no pool, and in a
/// pool started by the async entry point.  [`elsewhere`](Self::elsewhere)
/// also does in a background task that an idle worker of another system is
/// running.
pub trait StackfulBlockingSystem: SpawnableStackfulTaskSystem {
    /// Run `f`, which blocks its thread (a system call, a lock of another
    /// library).  The calling task is on no worker meanwhile: `f` cannot
    /// spawn, join or yield, and what waits in it blocks the thread.
    fn blocking<R>(f: impl FnOnce() -> R) -> R;

    /// Run `f` as a task of its own while the caller waits on the thread it
    /// is on, and goes on there.  No other task runs on that thread
    /// meanwhile, so whatever the caller holds that belongs to the thread
    /// stays as it is.  `f` is an ordinary task and may wait.
    fn elsewhere<R: Send>(f: impl FnOnce() -> R + Send) -> R;
}
