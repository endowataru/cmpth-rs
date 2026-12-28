//! [`ThreadPolicy`]: how a pool's workers relate to its base threads.

use crate::resumable::common::duty::{DutyRegistry, PoolId};
use crate::resumable::common::scheduler::worker_loop;
use crate::resumable::common::system::{PoolSystem, WorkerSystem};
use crate::resumable::common::worker::UltWorker;
use crate::resumable::stackful::desc::StackfulTaskDesc;
use crate::resumable::stackful::loop_stack;
use crate::resumable::stackful::system::StackfulSchedulerSystem;

/// Whether a worker stays on one base thread ([`FixedThreads`]) or can be
/// passed on to another ([`SwitchingThreads`](crate::SwitchingThreads)), so
/// that a task can keep its thread.
///
/// The methods are the points where the two differ.  Their defaults are
/// those of a fixed worker: nothing at all, or its plain loop.
pub trait ThreadPolicy<S: WorkerSystem + PoolSystem>: Sized + 'static {
    /// Kept per pool.
    #[doc(hidden)]
    type Shared: Default;
    /// Kept per worker.
    #[doc(hidden)]
    type Local: Default;

    /// A pool starts, on the calling thread, which runs `wk`.
    #[doc(hidden)]
    #[inline(always)]
    fn start(_wk: &UltWorker<S>) {}

    /// The loop of that worker has ended; back on that thread.
    #[doc(hidden)]
    #[inline(always)]
    fn finish(_wk: &UltWorker<S>) {}

    /// Run the loop of another worker on the calling thread, on a stack the
    /// loop can leave.
    #[doc(hidden)]
    #[inline(always)]
    fn run_worker(wk: &UltWorker<S>)
    where
        S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
        S::Desc: StackfulTaskDesc,
    {
        worker_loop(wk, loop_stack::loop_on_task)
    }

    /// Likewise a loop that never ends, the background pool's.
    #[doc(hidden)]
    #[inline(always)]
    fn run_for_ever(wk: &UltWorker<S>, body: fn(&UltWorker<S>)) -> !
    where
        S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
        S::Desc: StackfulTaskDesc,
    {
        loop_stack::loop_for_ever(wk, body)
    }

    /// [`DutyRegistry::run_idle`] from an idle worker of the pool `_by`.
    #[doc(hidden)]
    #[inline(always)]
    fn run_idle(duties: &DutyRegistry, _by: PoolId) {
        duties.run_idle();
    }

    /// `turn` runs the background pool's worker `wk` on the calling thread,
    /// that of `host` if it is one of a worker of this system; an idle
    /// worker of the pool `by` calls this, if known.
    #[doc(hidden)]
    #[inline(always)]
    fn play(_wk: &UltWorker<S>, _host: Option<&UltWorker<S>>, _by: PoolId, turn: impl FnOnce()) {
        turn();
    }

    /// The background pool's worker is back in its own loop.
    #[doc(hidden)]
    #[inline(always)]
    fn settle(_wk: &UltWorker<S>) {}

    /// At the end of a turn of the background pool's worker: whether its own
    /// loop must have the next one.
    #[doc(hidden)]
    #[inline(always)]
    fn reserve_turn(_wk: &UltWorker<S>) -> bool {
        false
    }

    /// From that loop: whether this turn was reserved.
    #[doc(hidden)]
    #[inline(always)]
    fn take_reserved(_wk: &UltWorker<S>) -> bool {
        false
    }
}

/// Every worker stays on its base thread.  A task that blocks the thread
/// holds up the worker.
pub struct FixedThreads;

impl<S: WorkerSystem + PoolSystem> ThreadPolicy<S> for FixedThreads {
    type Shared = ();
    type Local = ();
}
