//! The scheduler loop's stack, and what happens when an async task's poll
//! suspends on it.
//!
//! A `spawn_async` task has no stack: its worker polls it by a plain call
//! from the scheduler loop.  In a dual system the poll may reach a stackful
//! operation (`spawn`, `join`, a lock) that suspends its caller.  The loop
//! therefore runs on the stack of an ordinary pooled task, held in
//! `UltWorker::loop_task`: when a poll on it is about to suspend
//! ([`own_stack`]), that task becomes the current one, with the poll and the
//! abandoned loop on its stack, and the worker gets a new loop on another
//! pooled stack.  The poll is then suspended and resumed like any ULT, on
//! any worker, and the task ends with it.
//!
//! A poll that does not suspend only compares
//! [`polls_moved`](crate::resumable::common::worker::DescWorkerOps::polls_moved)
//! before and after.

use std::cell::Cell;
use std::ptr;
use std::sync::atomic::Ordering;

use crate::resumable::common::desc::{HasExternalQueue, RunningTaskToken, SuspendedTaskToken, TaskDescCore};
use crate::resumable::common::scheduler::{worker_idle_loop, Scheduler};
use crate::resumable::common::system::{PoolSystem, WorkerSystem};
use crate::resumable::common::thread::align_down;
use crate::resumable::common::worker::{TaskPool, UltWorker, WorkerOps};
use crate::resumable::common::stack::StackMem;
use crate::resumable::stackful::desc::{HasCtx, StackfulTaskDesc};
use crate::resumable::stackful::system::StackfulSchedulerSystem;
use crate::resumable::stackful::thread::alloc_stack_task;
use crate::resumable::stackful::worker::{ContextSwitcher, StackfulLocalQueue};
use crate::traits::stackful::{ContextPolicy, Transfer};

/// How the loop of a worker goes on and ends.
pub(crate) struct LoopPlan<S: WorkerSystem + PoolSystem> {
    /// Until the pool finishes (the background pool's: never).
    pub(crate) body: fn(&UltWorker<S>),
    /// Afterwards: what the worker's thread goes on with.
    #[allow(clippy::type_complexity)]
    pub(crate) end: Box<dyn FnOnce(&UltWorker<S>) -> SuspendedTaskToken<S::Desc>>,
}

/// The current task is about to suspend, or to be published as a parent to
/// steal, while a poll is in progress on its stack: tell the polls, and give
/// the worker a new loop if the stack is the loop's.
#[cold]
#[inline(never)]
pub(crate) fn own_stack<S>(wk: &UltWorker<S>)
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    if wk.cur_task_ref().is_root() {
        leave_loop(wk);
    }
    wk.polling_async.set(ptr::null_mut());
    // (Not a read-modify-write: only this worker writes it.)
    wk.polls_moved.store(wk.polls_moved.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
    wk.yield_requested.set(false);
}

fn leave_loop<S>(wk: &UltWorker<S>)
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let task = wk.loop_task.get();
    assert!(
        !task.is_null(),
        "cmpth: a stackful operation inside an async task's poll suspended, but this pool \
         was started by the async entry point and has no stacks; await the async form"
    );
    let mut root = wk.take_cur_task();
    // SAFETY: the loop's task, in no token while the loop runs on it.
    let mut task = unsafe { RunningTaskToken::<S::Desc>::from_raw(task) };
    // Nested schedulers' per-task values belong to the code on the stack.
    std::mem::swap(
        &mut crate::resumable::common::desc::HasDescOwned::desc_owned_mut(&mut *root).tls,
        &mut crate::resumable::common::desc::HasDescOwned::desc_owned_mut(&mut *task).tls,
    );
    wk.set_cur_task(task);

    let top = new_loop_stack(wk);
    // SAFETY: a fresh stack, alive until the loop ends or leaves it.
    let ctx = unsafe { S::Ctx::make_context(top, loop_entry::<S>, ptr::null_mut()) };
    let mut root = root.into_suspended();
    root.set_ctx(ctx.0);
    wk.set_root_cont(root);
}

/// Take a pooled task for the loop to run on; the top of its stack.
fn new_loop_stack<S>(wk: &UltWorker<S>) -> *mut u8
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let t = alloc_stack_task::<S>(wk, false);
    let top = align_down(t.as_desc().stack_top() as usize, 16) as *mut u8;
    wk.loop_task.set(t.into_raw());
    top
}

unsafe extern "C" fn loop_entry<S>(_: Transfer, _: *mut ()) -> !
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    run_loop(UltWorker::<S>::current().expect("cmpth: worker vanished"))
}

fn run_loop<S>(wk: &UltWorker<S>) -> !
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    // Run by one loop at a time, on the worker's thread.
    let body = unsafe { &*wk.loop_plan.as_ptr() }.as_ref().expect("cmpth: a loop without a plan").body;
    body(wk);
    let dest = (wk.loop_plan.take().expect("cmpth: a loop ended twice").end)(wk);
    let task = wk.loop_task.replace(ptr::null_mut());
    // SAFETY: nothing runs on the loop's stack once `dest` does.
    wk.exit_to_cont(dest, move |wk| unsafe { wk.free_task(task) })
}

/// Suspend the current task and run `plan`'s loop on the current worker;
/// `publish` gets the suspended task.  Returns when it is resumed, with the
/// worker it is on then.
pub(crate) fn start_loop<S, F>(wk: &UltWorker<S>, plan: LoopPlan<S>, publish: F) -> &UltWorker<S>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, SuspendedTaskToken<S::Desc>),
{
    let old = wk.loop_plan.replace(Some(plan));
    debug_assert!(old.is_none());
    let top = new_loop_stack(wk);
    let root = wk.root_desc() as *const S::Desc as *mut S::Desc;
    // SAFETY: the worker's root descriptor, in no token: a worker runs one
    // loop at a time.
    unsafe {
        wk.suspend_to_new(top, root, move |wk, prev| {
            publish(wk, prev);
            run_loop(wk)
        })
    }
}

/// A pseudo-descriptor for the calling OS thread's own stack.
pub(crate) fn thread_desc<S>(shared: &Scheduler<S>) -> S::Desc
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let mut desc = <S::Desc as crate::resumable::common::desc::TaskDescAlloc>::alloc_with(StackMem::None, false);
    // SAFETY: a fresh value nobody else points to.
    let mut token = unsafe { SuspendedTaskToken::from_raw(&mut desc as *mut S::Desc) };
    token.commit_as_ctx();
    token.set_external_queue(&shared.external_queue as *const _);
    let _ = token.into_raw();
    desc
}

/// [`PoolSystem::loop_for_ever`] on a stack the loop can leave.
pub(crate) fn loop_for_ever<S>(wk: &UltWorker<S>, body: fn(&UltWorker<S>)) -> !
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let thread = Box::new(thread_desc::<S>(wk.shared()));
    // SAFETY: just made; this never returns.
    wk.set_cur_task(unsafe { RunningTaskToken::from_raw(&*thread as *const S::Desc as *mut S::Desc) });
    let end = Box::new(|_: &UltWorker<S>| -> SuspendedTaskToken<S::Desc> { unreachable!("cmpth: a loop for ever ended") });
    // The thread's own stack is never needed again.
    start_loop(wk, LoopPlan { body, end }, |_, prev| {
        let _ = prev.into_raw();
    });
    unreachable!("cmpth: a loop for ever ended")
}

/// [`worker_idle_loop`] on a stack it can leave, for
/// [`worker_loop`](crate::resumable::common::scheduler::worker_loop).
pub(crate) fn loop_on_task<S>(wk: &UltWorker<S>)
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    run_on_task(wk, worker_idle_loop);
}

/// Run the loop `body` on a stack it can leave until it ends, for a thread
/// whose current task is the worker's root descriptor.
fn run_on_task<S>(wk: &UltWorker<S>, body: fn(&UltWorker<S>))
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    // The root descriptor is the loop's: this thread waits as another.
    let _ = wk.take_cur_task();
    let thread = Box::new(thread_desc::<S>(wk.shared()));
    // SAFETY: just made; `thread` outlives the token.
    wk.set_cur_task(unsafe { RunningTaskToken::from_raw(&*thread as *const S::Desc as *mut S::Desc) });
    // The loop fills it before it runs anything, on this very thread.
    let me = Box::new(Cell::new(None::<SuspendedTaskToken<S::Desc>>));
    let me_ptr = &*me as *const Cell<Option<SuspendedTaskToken<S::Desc>>>;
    let end = Box::new(move |_: &UltWorker<S>| {
        // SAFETY: `me` lives until this thread goes on below.
        unsafe { &*me_ptr }.take().expect("cmpth: the worker's thread is not suspended")
    });
    // SAFETY: as above.
    start_loop(wk, LoopPlan { body, end }, move |_, prev| unsafe { &*me_ptr }.set(Some(prev)));
    let _ = wk.take_cur_task();
    // SAFETY: the loop that had it has ended.
    wk.set_cur_task(unsafe { RunningTaskToken::from_raw(wk.root_desc() as *const S::Desc as *mut S::Desc) });
}

/// [`PoolSystem::loop_as_guest`] on a stack the loop can leave: a poll that
/// suspends must take neither the calling thread's stack nor the one the
/// worker's own loop sleeps on.
pub(crate) fn loop_as_guest<S>(wk: &UltWorker<S>, body: fn(&UltWorker<S>))
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let own = (wk.loop_task.replace(ptr::null_mut()), wk.loop_plan.take());
    run_on_task(wk, body);
    wk.loop_task.set(own.0);
    wk.loop_plan.set(own.1);
}
