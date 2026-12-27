//! Stackful worker extension traits ([`ContextSwitcher`]/
//! [`StackfulLocalQueue`]/[`StackfulWorker`]),
//! `StackfulWorkerSystem::next_or_root`'s stackful-only body, the
//! [`RunnableItem`]/[`ReclaimableDesc`] impls for [`StackfulOnlyTaskDesc`],
//! and the `extern "C"` context-switch shims. See
//! [`common::worker`](crate::resumable::common::worker) for the base
//! traits and [`UltWorker<S>`](crate::resumable::common::worker::UltWorker) itself.

use std::mem::ManuallyDrop;
use std::ptr;

use crate::traits::stackful::{CondSwitchFnLike, Context, ContextPolicy, RestoreFnLike, SwapFnLike, SwitchFnLike, Transfer};
use crate::resumable::common::deque::{Steal, WorkerRunQueue};
use crate::resumable::common::dispatch::{DispatchPolicy, Site, TaskSources};
use crate::resumable::common::observe::SchedObserver;
use crate::resumable::common::worker::{DescWorkerOps, LocalQueue, TaskPool, UltWorker};
use crate::resumable::common::system::{PoolSystem, ReclaimableDesc, RunnableItem, WorkerSystem};
use crate::resumable::stackful::system::StackfulWorkerSystem;
use crate::resumable::common::desc::{RunningTaskToken, SuspendedTaskToken, TaskDescCore};
use crate::interchange::Transferred;
use crate::resumable::stackful::desc::{StackfulOnlyTaskDesc, StackfulTaskDesc};

// ---------------------------------------------------------------------------
// ContextSwitcher (stackful-only)
// ---------------------------------------------------------------------------

/// Raw context-switch operations at the worker level.
///
/// Every method executes a callback **on the destination stack**, after the
/// current context is fully saved.  Publishing the suspended continuation from
/// inside the callback is therefore inherently race-free; no "saving in
/// progress" flags or spin-wait handshakes are needed anywhere.
///
/// Only implementable when `S: StackfulWorkerSystem` (needs `S::Ctx`) — a
/// stackless-only system has no context-switch policy to name. Worker-layer
/// (`S: StackfulWorkerSystem`), not gated on dispatch (`SchedulerSystem`):
/// switching contexts never touches `RunnableItem`/`ReclaimableDesc`. The
/// concrete impl below (for [`UltWorker<S>`]) needs no `Worker` pin at all —
/// every method is `Self`-typed (`Self` is already the concrete `UltWorker<S>`
/// because that's the impl's own target), so `S::Worker` is never named.
pub trait ContextSwitcher<S: StackfulWorkerSystem + PoolSystem>: Sized
where
    S::Desc: StackfulTaskDesc,
{
    /// Save the current task's context, switch to `next`, run `f(wk, prev)`
    /// on that stack where `prev` is the just-saved continuation, and return
    /// when the current task is later resumed.
    fn suspend_to_cont<F>(&self, next: SuspendedTaskToken<S::Desc>, f: F) -> &Self
    where
        F: FnOnce(&Self, SuspendedTaskToken<S::Desc>);

    /// Like [`suspend_to_cont`](Self::suspend_to_cont), but `f` may cancel
    /// the switch.  `f` receives `&mut Option<SuspendedTaskToken<S::Desc>>` holding
    /// the current task's continuation; consuming it (`Option::take`) commits
    /// the switch, leaving it in place cancels it and resumes the caller.
    fn cond_suspend_to_cont<F>(&self, next: &mut Option<SuspendedTaskToken<S::Desc>>, f: F) -> &Self
    where
        F: FnOnce(&Self, &mut Option<SuspendedTaskToken<S::Desc>>);

    /// Save the current context, switch to a **fresh** stack at `stack_top`,
    /// run `f(wk, prev)` there.  Used for child-first fork; `f` must never
    /// return.
    ///
    /// # Safety
    /// `next` must be a freshly allocated descriptor that has never been
    /// wrapped in a token before, exclusively owned by the caller.
    unsafe fn suspend_to_new<F>(&self, stack_top: *mut u8, next: *mut S::Desc, f: F) -> &Self
    where
        F: FnOnce(&Self, SuspendedTaskToken<S::Desc>);

    /// Abandon (do not save) the current context and switch to `next`.
    fn exit_to_cont<F>(&self, next: SuspendedTaskToken<S::Desc>, f: F) -> !
    where
        F: FnOnce(&Self);
}

// ---------------------------------------------------------------------------
// StackfulLocalQueue (stackful-only)
// ---------------------------------------------------------------------------

/// Root-continuation management: only meaningful when there is a real
/// scheduler-loop stack a suspending ULT can fall back into. Worker-layer
/// (`S: StackfulWorkerSystem`), same reasoning as [`ContextSwitcher`].
pub trait StackfulLocalQueue<S: StackfulWorkerSystem + PoolSystem>: LocalQueue<S>
where
    S::Desc: StackfulTaskDesc,
{
    /// The task a suspending or exiting task switches to: the dispatch
    /// policy's pick at [`Site::Switch`], else the root (scheduler-loop)
    /// continuation. Forwards to [`StackfulWorkerSystem::next_or_root`] —
    /// see that method for why the body lives on the system trait, not
    /// here.
    fn next_or_root(&self) -> SuspendedTaskToken<S::Desc>;

    /// Before the current task suspends or is published as a parent.
    /// Forwards to [`StackfulWorkerSystem::own_stack`].
    #[doc(hidden)]
    fn own_stack(&self);

    /// Whether `own_stack` has anything to do.
    #[doc(hidden)]
    fn polls_here(&self) -> bool;

    /// Store the scheduler-loop context as the root continuation.
    fn set_root_cont(&self, c: SuspendedTaskToken<S::Desc>);
}

// ---------------------------------------------------------------------------
// StackfulWorker (stackful-only)
// ---------------------------------------------------------------------------

/// Scheduler-level operations that only make sense with a real, switchable
/// stack: suspending the calling ULT and resuming whatever's next.
pub trait StackfulWorker<S: StackfulWorkerSystem + PoolSystem>:
    DescWorkerOps<S> + ContextSwitcher<S> + StackfulLocalQueue<S>
where
    S::Desc: StackfulTaskDesc,
    S::SuspendedToken: From<SuspendedTaskToken<S::Desc>>,
{
    /// Suspend to the next continuation from the local deque / root.
    #[inline]
    fn suspend_to_sched<F>(&self, f: F) -> &Self
    where
        F: FnOnce(&Self, SuspendedTaskToken<S::Desc>),
    {
        self.own_stack();
        let next = self.next_or_root();
        self.suspend_to_cont(next, f)
    }

    /// Conditionally suspend to the scheduler.  On cancellation the popped
    /// continuation is returned to its source (deque top or root slot).
    #[inline]
    fn cond_suspend_to_sched<F>(&self, f: F) -> &Self
    where
        F: FnOnce(&Self, &mut Option<SuspendedTaskToken<S::Desc>>),
    {
        self.own_stack();
        let mut next = Some(self.next_or_root());
        let wk = self.cond_suspend_to_cont(&mut next, f);
        if let Some(c) = next.take() {
            if c.is_root() {
                wk.set_root_cont(c);
            } else {
                wk.push(c.into());
            }
        }
        wk
    }

    /// Terminate the current task and switch to the scheduler.
    #[inline]
    fn exit_to_sched<F>(&self, f: F) -> !
    where
        F: FnOnce(&Self),
    {
        let next = self.next_or_root();
        self.exit_to_cont(next, f)
    }

    /// Cooperative yield: defer so other tasks already queued run first.
    fn yield_now(&self) -> &Self {
        self.suspend_to_sched(|wk, prev| wk.defer(prev.into()))
    }
}

// ---------------------------------------------------------------------------
// StackfulWorkerSystem::next_or_root's stackful-only body
// ---------------------------------------------------------------------------

/// A suspending task's view of its worker's task sources ([`Site::Switch`]).
struct SwitchSources<'a, S: WorkerSystem + PoolSystem> {
    wk: &'a UltWorker<S>,
}

impl<S> TaskSources for SwitchSources<'_, S>
where
    S: WorkerSystem + PoolSystem,
    SuspendedTaskToken<S::Desc>: From<S::SuspendedToken>,
{
    type Item = SuspendedTaskToken<S::Desc>;

    #[inline(always)]
    fn local(&self) -> Option<Self::Item> {
        if self.wk.background {
            return None;
        }
        self.wk.core.deque.try_pop().map(Into::into)
    }

    #[inline(always)]
    fn steal(&self) -> Steal<Self::Item> {
        if self.wk.duty_seat {
            return Steal::Empty;
        }
        match LocalQueue::try_steal(self.wk) {
            Steal::Success(c) => Steal::Success(c.into()),
            Steal::Empty => Steal::Empty,
            Steal::Retry => Steal::Retry,
        }
    }

    #[inline(always)]
    fn external(&self) -> Option<Self::Item> {
        use crate::resumable::common::external_queue::ExternalQueue;
        if self.wk.background {
            return None;
        }
        let sched = self.wk.shared();
        if !self.wk.duty_seat {
            if let Some(c) = ExternalQueue::try_pop(&sched.external_queue) {
                return Some(c);
            }
        }
        ExternalQueue::try_pop(&sched.duty.queue)
    }
}

/// The next task at [`Site::Switch`], through the system's
/// [`DispatchPolicy`](crate::DispatchPolicy); `None`: switch to the root.
#[inline(always)]
pub(crate) fn switch_next<S>(wk: &UltWorker<S>) -> Option<SuspendedTaskToken<S::Desc>>
where
    S: WorkerSystem + PoolSystem,
    SuspendedTaskToken<S::Desc>: From<S::SuspendedToken>,
{
    let src = SwitchSources { wk };
    match <S::Dispatch as DispatchPolicy>::next(wk.core.dispatch_state(), &src, Site::Switch) {
        Steal::Success(c) => Some(c),
        _ => None,
    }
}

/// `next_or_root` body for stackful-only systems: every task is a real,
/// switchable continuation, so the policy's pick is switched to as is.
///
/// Lowest rung: plain [`WorkerSystem`] — the run queue's
/// `S::SuspendedToken` is converted via the `Into` bound on
/// [`WorkerSystem::SuspendedToken`] rather than an equality pin. Does *not*
/// need `StackfulWorkerSystem` (no context switch happens here, so `S::Ctx`
/// is never named) or `S::Desc: StackfulTaskDesc`.
#[inline]
pub fn next_or_root_stackful<S>(wk: &UltWorker<S>) -> SuspendedTaskToken<S::Desc>
where
    S: WorkerSystem + PoolSystem,
    SuspendedTaskToken<S::Desc>: From<S::SuspendedToken>,
{
    match switch_next(wk) {
        Some(c) => {
            <S::Observe as SchedObserver>::dispatch(LocalQueue::num(&wk.core), Site::Switch);
            c
        }
        None => wk.take_root_cont(),
    }
}

// ---------------------------------------------------------------------------
// RunnableItem / ReclaimableDesc for StackfulOnlyTaskDesc
// ---------------------------------------------------------------------------

/// `cont` is always a real ULT continuation (no `poll_fn` tag ever gets
/// set, since `spawn_async` isn't reachable when `S::Desc` isn't
/// `AsyncTaskDesc`), so this always performs a real context switch — no
/// runtime check.
///
/// Bound: `StackfulWorkerSystem + WorkerSystem<Desc = StackfulOnlyTaskDesc<S>>`
/// plus `S::Worker: ContextSwitcher<S> + StackfulLocalQueue<S>` — strictly
/// below `SchedulerSystem`, and no identity pin at all: `wk.suspend_to_cont`/
/// `wk.set_root_cont` only need those two *capabilities* on `S::Worker`, not
/// `S::Worker` to literally be `UltWorker<S>` — the only implementer today
/// happens to be `UltWorker<S>`, but the bound doesn't have to say so, and
/// `S::SuspendedToken` is never named in this impl's body either. Neither
/// `SchedulerSystem` nor any of its folds is needed: `SchedulerSystem` itself
/// becomes derivable for `S` only *after* this impl (plus the matching
/// `ReclaimableDesc` impl below) exist, not before.
///
/// `Desc` is pinned via `WorkerSystem<Desc = ...>` directly, not restated on
/// `StackfulWorkerSystem` — `StackfulWorkerSystem` no longer carries any
/// bound on `Desc` at all (see that trait's doc comment: nesting one there
/// broke unrelated obligations on the same concrete descriptor, such as
/// `DualTaskDesc`'s `HasPollFn`, once pinned), so there is nothing left to
/// pin it *against*.
impl<S: StackfulWorkerSystem + PoolSystem<Desc = StackfulOnlyTaskDesc<S>>>
    RunnableItem<S> for SuspendedTaskToken<StackfulOnlyTaskDesc<S>>
where
    S::Worker: ContextSwitcher<S> + StackfulLocalQueue<S>,
{
    fn run_on(self, wk: &S::Worker) {
        let wk2 = wk.suspend_to_cont(self, |wk, prev| wk.set_root_cont(prev));
        debug_assert!(std::ptr::eq(wk2 as *const S::Worker, wk as *const S::Worker));
    }
}

/// Every descriptor came from the pool (there is no `spawn_async`
/// allocation path to bypass it), so always return it there.
///
/// Bound: plain [`WorkerSystem`], `Desc` pinned directly (not via
/// `DescScheduler`) — `wk.free_task` only needs `TaskPool<S>`, reachable
/// through `S::Worker: WorkerOps<S>` alone, so this needs neither `Worker =
/// UltWorker<S>` nor any fold of `SchedulerSystem`.
impl<S: WorkerSystem + PoolSystem<Desc = StackfulOnlyTaskDesc<S>>> ReclaimableDesc<S> for StackfulOnlyTaskDesc<S>
where
    S::Worker: TaskPool<S>,
{
    unsafe fn reclaim(wk: &S::Worker, desc: *mut Self) {
        unsafe { wk.free_task(desc) };
    }
}

// --- StackfulLocalQueue ---

// `S: StackfulSchedulerSystem` was the old bound here; relaxed further to
// plain `StackfulWorkerSystem`: `next_or_root` below calls `S::next_or_root`,
// whose default body needs no `Worker`/`SuspendedToken` identity pin (see
// that method's doc comment — it converts via `Into` now), and
// `set_root_cont` only ever touches the concrete `root_cont` field, never
// `S::SuspendedToken`.
impl<S: StackfulWorkerSystem + PoolSystem> StackfulLocalQueue<S> for UltWorker<S>
where
    S::Desc: StackfulTaskDesc,
    S::SuspendedToken: From<SuspendedTaskToken<S::Desc>>,
    SuspendedTaskToken<S::Desc>: From<S::SuspendedToken>,
{
    #[inline]
    fn next_or_root(&self) -> SuspendedTaskToken<S::Desc> {
        S::next_or_root(self)
    }

    #[inline(always)]
    fn own_stack(&self) {
        if self.polls_here() {
            S::own_stack(self);
        }
    }

    #[inline(always)]
    fn polls_here(&self) -> bool {
        S::POLLS_MAY_SUSPEND && !self.polling_async.get().is_null()
    }

    fn set_root_cont(&self, cont: SuspendedTaskToken<S::Desc>) {
        debug_assert!(cont.is_root());
        let old = self.root_cont.replace(Some(cont));
        debug_assert!(old.is_none(), "cmpth: overwriting a live root_cont");
    }
}

// --- ContextSwitcher ---

impl<S: StackfulWorkerSystem + PoolSystem> ContextSwitcher<S> for UltWorker<S>
where
    S::Desc: StackfulTaskDesc,
{
    fn suspend_to_cont<F>(&self, mut next: SuspendedTaskToken<S::Desc>, f: F) -> &Self
    where
        F: FnOnce(&Self, SuspendedTaskToken<S::Desc>),
    {
        let next_ctx = Context(next.claim_saved_context());
        debug_assert!(!next_ctx.is_null(), "double-resume in suspend_to_cont (is_root={})", next.is_root());
        let mut payload = SuspendPayload::<S, F> {
            wk: self,
            next: Transferred::new(next),
            f: ManuallyDrop::new(f),
        };
        let tr = unsafe {
            S::Ctx::swap_context::<SuspendSwapShimLike<S, F>>(
                next_ctx,
                &mut payload as *mut _ as *mut (),
                ptr::null_mut(),
            )
        };
        unsafe { &*(tr.0 as *const UltWorker<S>) }
    }

    fn cond_suspend_to_cont<F>(&self, next: &mut Option<SuspendedTaskToken<S::Desc>>, f: F) -> &Self
    where
        F: FnOnce(&Self, &mut Option<SuspendedTaskToken<S::Desc>>),
    {
        let next_ctx = Context(
            next.as_ref().expect("cond_suspend without target").peek_saved_context()
        );
        debug_assert!(!next_ctx.is_null());
        let mut payload = CondSuspendPayload::<S, F> {
            wk: self,
            next: next as *mut Option<SuspendedTaskToken<S::Desc>>,
            f: ManuallyDrop::new(f),
        };
        let tr = unsafe {
            S::Ctx::cond_swap_context::<CondSuspendShimLike<S, F>>(
                next_ctx,
                &mut payload as *mut _ as *mut (),
                ptr::null_mut(),
            )
        };
        unsafe { &*(tr.0 as *const UltWorker<S>) }
    }

    unsafe fn suspend_to_new<F>(&self, stack_top: *mut u8, next: *mut S::Desc, f: F) -> &Self
    where
        F: FnOnce(&Self, SuspendedTaskToken<S::Desc>),
    {
        // SAFETY: `next` is a freshly allocated descriptor (child-first
        // fork) that has never been wrapped in a token before — trivially
        // exclusive. Unlike `suspend_to_cont`/`exit_to_cont`, there's no
        // predecessor token to consume via `Transferred::new`.
        let next = unsafe { Transferred::<SuspendedTaskToken<S::Desc>>::from_raw(next) };
        let mut payload = SuspendPayload::<S, F> { wk: self, next, f: ManuallyDrop::new(f) };
        let tr = unsafe {
            S::Ctx::save_context::<SuspendShimLike<S, F>>(
                stack_top,
                &mut payload as *mut _ as *mut (),
                ptr::null_mut(),
            )
        };
        unsafe { &*(tr.0 as *const UltWorker<S>) }
    }

    fn exit_to_cont<F>(&self, mut next: SuspendedTaskToken<S::Desc>, f: F) -> !
    where
        F: FnOnce(&Self),
    {
        let next_ctx = Context(next.claim_saved_context());
        debug_assert!(!next_ctx.is_null(), "double-resume in exit_to_cont (is_root={})", next.is_root());
        let mut payload = ExitPayload::<S, F> {
            wk: self,
            next: Transferred::new(next),
            f: ManuallyDrop::new(f),
        };
        unsafe {
            S::Ctx::restore_context::<ExitShimLike<S, F>>(
                next_ctx,
                &mut payload as *mut _ as *mut (),
                ptr::null_mut(),
            )
        }
    }
}

// --- StackfulWorker ---

impl<S: StackfulWorkerSystem + PoolSystem, W: DescWorkerOps<S> + ContextSwitcher<S> + StackfulLocalQueue<S>> StackfulWorker<S> for W
where
    S::Desc: StackfulTaskDesc,
    S::SuspendedToken: From<SuspendedTaskToken<S::Desc>>,
{
}

// ---------------------------------------------------------------------------
// Shims: extern "C" callbacks handed to the context-switch layer.
//
// Each shim runs on the destination stack.  Read everything out of the
// payload (which lives on the now-frozen previous stack) *before* doing
// anything that could allow the previous context to resume.
// ---------------------------------------------------------------------------

struct SuspendPayload<S: StackfulWorkerSystem + PoolSystem, F>
where
    S::Desc: StackfulTaskDesc,
{
    wk: *const UltWorker<S>,
    next: Transferred<SuspendedTaskToken<S::Desc>>,
    f: ManuallyDrop<F>,
}

#[inline(always)]
unsafe fn suspend_shim<S, F>(prev: Context, a1: *mut (), _a2: *mut ()) -> Transfer
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, SuspendedTaskToken<S::Desc>),
{
    let (wk, next, f) = unsafe {
        let payload = &mut *(a1 as *mut SuspendPayload<S, F>);
        (&*payload.wk, ptr::read(&payload.next), ManuallyDrop::take(&mut payload.f))
    };
    let mut prev_task = wk.take_cur_task();
    let old = prev_task.publish_saved_context(prev.0);
    debug_assert!(old.is_null(), "suspend over live ctx in suspend_shim (is_root={})", prev_task.as_desc().is_root());
    let next_running = next.into_inner::<RunningTaskToken<S::Desc>>();
    wk.set_cur_task(next_running);
    f(wk, prev_task.into_suspended());
    Transfer(wk as *const UltWorker<S> as *mut ())
}

struct CondSuspendPayload<S: StackfulWorkerSystem + PoolSystem, F>
where
    S::Desc: StackfulTaskDesc,
{
    wk: *const UltWorker<S>,
    next: *mut Option<SuspendedTaskToken<S::Desc>>,
    f: ManuallyDrop<F>,
}

#[inline(always)]
unsafe fn cond_suspend_shim<S, F>(prev: Context, to: Context, a1: *mut (), _a2: *mut ()) -> Transfer
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, &mut Option<SuspendedTaskToken<S::Desc>>),
{
    let (wk, next_slot, next_cont, f) = unsafe {
        let payload = &mut *(a1 as *mut CondSuspendPayload<S, F>);
        let next_cont = (*payload.next).take().unwrap();
        (&*payload.wk, payload.next, next_cont, ManuallyDrop::take(&mut payload.f))
    };
    let mut prev_task = wk.take_cur_task();
    let prev_desc = prev_task.desc();
    let old = prev_task.publish_saved_context(prev.0);
    debug_assert!(old.is_null(), "suspend over live ctx in cond_suspend_shim (is_root={})", prev_task.as_desc().is_root());

    // Promote + commit immediately: `wk.cur_task()` correctly reflects
    // physical reality (this *is* what's running) for the entire duration
    // of `f` below, and nothing else holds a second, independent handle to
    // the same descriptor at the same time -- unlike the old
    // `Cell<*mut S::Desc>` design, there is no window where `cur_task` and
    // a live `SuspendedTaskToken`/local variable alias the same task while
    // owner-exclusive fields (`ctx`) are mutated through one of them. See
    // `RunningTaskToken`'s doc comment.
    let next_running = next_cont.into_running();
    wk.set_cur_task(next_running);

    let mut prev_cont = Some(prev_task.into_suspended());
    f(wk, &mut prev_cont);

    match prev_cont {
        None => {
            // Committed: `next_running` is already `cur_task` -- just
            // finish publishing it (peek, not take; nothing else needs to
            // claim it right now), then land on `to` ourselves (see
            // `CondSwitchFnLike`'s doc comment) instead of returning a flag
            // for `cond_swap_context` to act on.
            wk.cur_task_token_mut().clear_saved_context();
            unsafe { S::Ctx::land(to, wk as *const UltWorker<S> as *mut ()) }
        }
        Some(c) => {
            // Cancelled: take the provisional commit back out, restore
            // `prev` as the running task, hand `next` back to the caller
            // as suspended again. Returning normally here is what tells
            // `cond_swap_context` this was a cancel -- committing never
            // returns at all.
            debug_assert!(std::ptr::eq(c.desc(), prev_desc));
            let mut c_running = c.into_running();
            c_running.clear_saved_context();
            let next_running = wk.take_cur_task();
            wk.set_cur_task(c_running);
            unsafe { *next_slot = Some(next_running.into_suspended()) };
            Transfer(wk as *const UltWorker<S> as *mut ())
        }
    }
}

struct SuspendShimLike<S, F>(std::marker::PhantomData<(S, F)>);

impl<S, F> SwitchFnLike for SuspendShimLike<S, F>
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, SuspendedTaskToken<S::Desc>),
{
    unsafe extern "C" fn call(prev: Context, a1: *mut (), a2: *mut ()) -> ! {
        let tr = unsafe { suspend_shim::<S, F>(prev, a1, a2) };
        unsafe { S::Ctx::land(prev, tr.0) }
    }
}

struct SuspendSwapShimLike<S, F>(std::marker::PhantomData<(S, F)>);

impl<S, F> SwapFnLike for SuspendSwapShimLike<S, F>
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, SuspendedTaskToken<S::Desc>),
{
    unsafe extern "C" fn call(prev: Context, to: Context, a1: *mut (), a2: *mut ()) -> ! {
        let tr = unsafe { suspend_shim::<S, F>(prev, a1, a2) };
        unsafe { S::Ctx::land(to, tr.0) }
    }
}

struct CondSuspendShimLike<S, F>(std::marker::PhantomData<(S, F)>);

impl<S, F> CondSwitchFnLike for CondSuspendShimLike<S, F>
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>, &mut Option<SuspendedTaskToken<S::Desc>>),
{
    unsafe extern "C" fn call(prev: Context, to: Context, a1: *mut (), a2: *mut ()) -> Transfer {
        unsafe { cond_suspend_shim::<S, F>(prev, to, a1, a2) }
    }
}

struct ExitShimLike<S, F>(std::marker::PhantomData<(S, F)>);

impl<S, F> RestoreFnLike for ExitShimLike<S, F>
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>),
{
    unsafe extern "C" fn call(to: Context, a1: *mut (), a2: *mut ()) -> ! {
        unsafe { exit_shim::<S, F>(to, a1, a2) }
    }
}

struct ExitPayload<S: StackfulWorkerSystem + PoolSystem, F>
where
    S::Desc: StackfulTaskDesc,
{
    wk: *const UltWorker<S>,
    next: Transferred<SuspendedTaskToken<S::Desc>>,
    f: ManuallyDrop<F>,
}

#[inline(always)]
unsafe fn exit_shim<S, F>(to: Context, a1: *mut (), _a2: *mut ()) -> !
where
    S: StackfulWorkerSystem + PoolSystem,
    S::Desc: StackfulTaskDesc,
    F: FnOnce(&UltWorker<S>),
{
    let (wk, next, f) = unsafe {
        let payload = &mut *(a1 as *mut ExitPayload<S, F>);
        (&*payload.wk, ptr::read(&payload.next), ManuallyDrop::take(&mut payload.f))
    };
    // The exiting task's own descriptor isn't being saved anywhere -- `f`
    // is responsible for its cleanup/freeing via the join protocol -- so
    // just take it out of `cur_task` and drop the (zero-cost, no `Drop`
    // impl) `RunningTaskToken` wrapper without doing anything else with it.
    let _ = wk.take_cur_task();
    let next_running = next.into_inner::<RunningTaskToken<S::Desc>>();
    wk.set_cur_task(next_running);
    f(wk);
    // Land directly on `to` ourselves instead of returning a `Transfer` for
    // `restore_context` to act on afterward -- see `RestoreFnLike`'s doc
    // comment: this is the tail call that ends up inlined as the raw
    // switch-out asm at the very end of this function's compiled body.
    unsafe { S::Ctx::land(to, wk as *const UltWorker<S> as *mut ()) }
}
