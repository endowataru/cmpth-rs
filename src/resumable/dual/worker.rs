//! Dual-only `StackfulWorkerSystem::next_or_root` body and the
//! [`RunnableItem`]/[`ReclaimableDesc`] impls for [`DualTaskDesc`]: a popped
//! continuation may be either a real ULT or a `spawn_async` task, so
//! dispatch needs the `poll_fn` tag check the stackful-only/stackless-only
//! bodies don't pay for. See
//! [`common::worker`](crate::resumable::common::worker) and
//! [`stackful::worker`](crate::resumable::stackful::worker) for the shared
//! machinery this builds on.

use crate::resumable::common::worker::{AsyncTaskPool, DescWorkerOps, TaskPool, UltWorker, WorkerOps};
use crate::resumable::common::system::{PoolSystem, ReclaimableDesc, RunnableItem, WorkerSystem};
use crate::resumable::stackful::system::StackfulWorkerSystem;
use crate::resumable::stackful::worker::{ContextSwitcher, StackfulLocalQueue};
use crate::resumable::common::desc::SuspendedTaskToken;
use crate::resumable::dual::desc::DualTaskDesc;
use crate::resumable::stackless::desc::AsyncTaskDesc;

/// `cont` may be either a real ULT or a `spawn_async` task — check
/// `poll_fn` first, and either poll inline or perform a real context switch.
///
/// Bound: `StackfulWorkerSystem + WorkerSystem<SuspendedToken =
/// SuspendedTaskToken<Self::Desc>, Desc = DualTaskDesc<S>>`, plus
/// `S::Worker: ContextSwitcher<S> + StackfulLocalQueue<S> + AsyncTaskPool<S>`
/// — strictly below `SchedulerSystem`, and no `DescScheduler` (no `Worker`
/// identity pin at all): the sync-ULT branch only needs `ContextSwitcher`/
/// `StackfulLocalQueue` as *capabilities* on `S::Worker` (same reasoning as
/// the stackful-only `RunnableItem` impl), and the poll_fn branch's
/// `crate::resumable::stackless::worker::run_async_poll` now takes `&S::Worker`
/// too (its old `polling_async`/`yield_requested` field reads were promoted
/// to `WorkerOps` methods). `AsyncTaskPool` is needed transitively: `run_async_poll`
/// requires `S: StacklessSchedulerSystem` -> `SchedulerSystem` ->
/// `Desc: ReclaimableDesc<Self>`, and the matching `ReclaimableDesc` impl
/// below needs exactly this.
///
/// `SuspendedToken` still has to be pinned, though (same reasoning as the
/// stackless-only `RunnableItem` impl's doc comment): `SchedulerSystem`'s
/// own blanket derive rule is stated as `Self::SuspendedToken:
/// RunnableItem<Self>` (the *opaque* associated type), only provable if
/// `S::SuspendedToken` is known equal to the concrete
/// `SuspendedTaskToken<DualTaskDesc<S>>` this impl is written for.
///
/// `Desc` is pinned directly on `WorkerSystem`, not restated on
/// `StackfulWorkerSystem`, for the reason spelled out on `stackful::worker`'s
/// `RunnableItem` impl (and on `StackfulWorkerSystem`'s own doc comment —
/// this dual impl is in fact the concrete case that first exposed the
/// problem: `HasPollFn`, needed here for `is_poll_fn_dispatch`/`poll_fn`
/// and transitively by `AsyncTaskDesc`/`StacklessSchedulerSystem` for
/// `run_async_poll`, stopped normalizing entirely as long as
/// `StackfulWorkerSystem` carried *any* nested bound on `Desc`, even one
/// with nothing to do with `HasPollFn`).
impl<S> RunnableItem<S> for SuspendedTaskToken<DualTaskDesc<S>>
where
    S: StackfulWorkerSystem
        + WorkerSystem<SuspendedToken = SuspendedTaskToken<<S as PoolSystem>::Desc>>
        + PoolSystem<Desc = DualTaskDesc<S>>,
    S::Worker: ContextSwitcher<S> + StackfulLocalQueue<S> + AsyncTaskPool<S> + DescWorkerOps<S>,
{
    fn run_on(self, wk: &S::Worker) {
        let desc = self.desc();
        if self.is_poll_fn_dispatch() {
            let poll_fn = self.poll_fn()
                .expect("cmpth: descriptor committed to poll_fn dispatch but poll_fn unset");
            let _ = self.into_raw(); // consumed; no context switch
            // (Items run on the scheduler loop's stack.)
            if crate::resumable::stackless::worker::run_async_poll::<S>(wk, desc, poll_fn) {
                end_left_loop::<S>();
            }
        } else {
            // Sync ULT: context switch as usual.
            let wk2 = wk.suspend_to_cont(self, |wk, prev| wk.set_root_cont(prev));
            debug_assert!(std::ptr::eq(wk2 as *const S::Worker, wk as *const S::Worker));
        }
    }
}

/// The poll suspended, and the worker's loop goes on without this stack: a
/// task of its own now, which ends here.
#[cold]
#[inline(never)]
fn end_left_loop<S>() -> !
where
    S: StackfulWorkerSystem + WorkerSystem + PoolSystem<Desc = DualTaskDesc<S>>,
    S::SuspendedToken: From<SuspendedTaskToken<DualTaskDesc<S>>>,
    S::Worker: ContextSwitcher<S> + StackfulLocalQueue<S> + DescWorkerOps<S>,
{
    let wk = S::Worker::current().expect("cmpth: worker vanished");
    let task = wk.cur_task();
    let next = wk.next_or_root();
    // SAFETY: nobody else knows the task, and it runs no more.
    wk.exit_to_cont(next, move |wk| unsafe { wk.free_task(task) })
}

/// `next_or_root` body for dual systems: a stackless task has no saved
/// context to switch into, so if the dispatch policy picks one, put it back
/// on the local queue and switch to the root (scheduler-loop) continuation
/// instead, which runs it.
///
/// Lowest rung: plain `WorkerSystem` + `S::Desc: AsyncTaskDesc` — same
/// conversion need as
/// [`crate::resumable::stackful::worker::next_or_root_stackful`], plus
/// `AsyncTaskDesc` for `is_poll_fn_dispatch`. No context switch happens
/// here, so — unlike `execute_dual` — this needs neither
/// `StackfulWorkerSystem` nor `StackfulTaskDesc`.
#[inline]
pub fn next_or_root_dual<S>(wk: &UltWorker<S>) -> SuspendedTaskToken<S::Desc>
where
    S: WorkerSystem + PoolSystem,
    S::Desc: AsyncTaskDesc,
    SuspendedTaskToken<S::Desc>: From<S::SuspendedToken>,
    S::SuspendedToken: From<SuspendedTaskToken<S::Desc>>,
{
    match crate::resumable::stackful::worker::switch_next(wk) {
        Some(c) if !c.is_poll_fn_dispatch() => {
            <S::Observe as crate::resumable::common::observe::SchedObserver>::dispatch(
                crate::resumable::common::worker::LocalQueue::num(&wk.core),
                crate::resumable::common::dispatch::Site::Switch,
            );
            c
        }
        Some(c) => {
            crate::resumable::common::worker::LocalQueue::push(&wk.core, c.into());
            wk.take_root_cont()
        }
        None => wk.take_root_cont(),
    }
}

/// Async tasks go through `S::AsyncPool` (a separate pool from the
/// ULT-stack `S::Pool`, see
/// [`PoolSystem::AsyncPool`]);
/// everything else goes through the ULT-stack pool as usual.
///
/// Bound: plain [`WorkerSystem`], `Desc` pinned directly (not via
/// `DescScheduler`) — `desc` is a raw
/// `*mut Self` throughout (never `S::SuspendedToken`), `wk.free_task` is
/// reachable through `S::Worker: WorkerOps<S>` alone, and `wk.free_async_task`
/// needs the separate `S::Worker: AsyncTaskPool<S>` bound stated below (not a
/// `WorkerOps` supertrait) — so this needs neither `Worker = UltWorker<S>`
/// nor any fold of `SchedulerSystem`.
impl<S: WorkerSystem + PoolSystem<Desc = DualTaskDesc<S>>> ReclaimableDesc<S> for DualTaskDesc<S>
where
    S::Worker: AsyncTaskPool<S> + TaskPool<S>,
{
    unsafe fn reclaim(wk: &S::Worker, desc: *mut Self) {
        // SAFETY: `desc` is finished (about to be freed) — `TaskDesc::join_state`'s
        // own contract guarantees the exit path never touches the descriptor
        // again after publishing `FINISHED`, so no other token can exist for
        // it; safe to construct one transiently just to read the dispatch tag.
        if unsafe { crate::resumable::common::desc::SuspendedTaskToken::from_raw(desc) }.is_poll_fn_dispatch() {
            unsafe { wk.free_async_task(desc) };
        } else {
            unsafe { wk.free_task(desc) };
        }
    }
}
