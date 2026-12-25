//! The duty keeper's home pools: where the runs of waiting duties
//! ([`SyncWaitingDuty`]) are tasks.
//!
//! Each registry has one home per system that registered such a duty, made
//! at the first and kept for good.  It is a pool of that system whose only
//! worker is the keeper thread, which works there a bounded number of tasks
//! at a time ([`KeeperHome::work`]) and always comes back to its own loop:
//! whatever its tasks wait for, the keeper sleeps in one place only, so one
//! kind of wake reaches it, and the other duties keep running.  No pool of
//! the program is involved: such a duty needs none, and none waits for it
//! when it shuts down.

use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::resumable::common::desc::RunningTaskToken;
use crate::resumable::common::duty::{DutyDomain, DutyRegistry, KeeperHome, NoStep};
use crate::resumable::common::external_queue::{ExternalQueue, WakeHook};
use crate::resumable::common::pool::{DescPool, DynamicPool};
use crate::resumable::common::scheduler::{recursion_pool_threshold, Scheduler};
use crate::resumable::common::system::{RunnableItem, WorkerSystem};
use crate::resumable::common::worker::{LocalQueue, UltWorker, WorkerOps};
use crate::resumable::common::worker_core::PoolCore;
use crate::resumable::stackful::desc::StackfulTaskDesc;
use crate::resumable::stackful::system::StackfulSchedulerSystem;
use crate::traits::common::TlsSlot;
use crate::traits::component::duty::{DutyJob, DutyTaskHost, SyncWaitingDuty};
use crate::traits::stackful::SpawnableStackfulTaskSystem;
use crate::traits::{DutyHandleOf, DutySystem, DutyTimeOf, WaitingDutySystem};

/// Tasks the keeper runs in a home before it looks at its duties again.
const TURN: usize = 32;

pub(crate) struct Home<S: StackfulSchedulerSystem>
where
    S::Desc: StackfulTaskDesc,
{
    sched: Arc<Scheduler<S>>,
    reg: &'static DutyRegistry,
}

impl<S> Home<S>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    fn new(reg: &'static DutyRegistry) -> Self {
        S::worker_tls().warm_up();
        let workers: Box<[UltWorker<S>]> = Box::new([UltWorker::new_home()]);
        let pool = PoolCore::new(workers.iter().map(|w| &w.core));
        let sched = Arc::new(Scheduler {
            workers,
            pool,
            external_queue: S::ExternalQueue::default(),
            stack_size: S::STACK_SIZE,
            task_pool: S::Pool::new_pool(1, S::STACK_SIZE),
            async_task_pool: S::AsyncPool::new_pool(1, S::ASYNC_POOL_SIZE),
            recursion_pool: S::RecursionPool::new(1, recursion_pool_threshold::<S>()),
        });
        fn woken(reg: *const ()) {
            // SAFETY: a `&'static DutyRegistry`, below.
            unsafe { &*(reg as *const DutyRegistry) }.home_has_work();
        }
        // SAFETY: `reg` is `'static` and `Sync`.
        let hook = unsafe { WakeHook::new(reg as *const DutyRegistry as *const (), woken) };
        // Before the scheduler sets the ordinary pools' hook.
        ExternalQueue::<S>::set_home_hook(&sched.external_queue, hook);
        sched.workers[0].bind_scheduler(Arc::as_ptr(&sched));
        Home { sched, reg }
    }

    /// On the keeper: be the home's worker during `f`.  Only then: the
    /// keeper serves homes of several systems, and runs the other duties
    /// as a thread that works for no pool.
    fn enter<R>(&self, f: impl FnOnce(&UltWorker<S>) -> R) -> R {
        debug_assert!(<UltWorker<S> as WorkerOps<S>>::current().is_none(), "cmpth: a home entered twice");
        let wk = &self.sched.workers[0];
        let _no_step = NoStep::enter();
        S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
        // SAFETY: the worker's root descriptor.  Its token exists only in
        // here, and only the keeper gets here, once at a time.
        wk.set_cur_task(unsafe { RunningTaskToken::from_raw(wk.root_desc() as *const S::Desc as *mut S::Desc) });
        let r = f(wk);
        let _ = wk.take_cur_task().into_raw();
        S::worker_tls().set(std::ptr::null_mut());
        r
    }
}

impl<S> KeeperHome for Home<S>
where
    S: StackfulSchedulerSystem + SpawnableStackfulTaskSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    fn work(&self) -> bool {
        if <UltWorker<S> as WorkerOps<S>>::current().is_some() {
            // Called from inside one of its tasks: later.
            return true;
        }
        self.enter(|wk| {
            // Woken tasks go behind those that yielded.
            let queue = &self.sched.external_queue;
            for _ in 0..TURN {
                while let Some(c) = ExternalQueue::<S>::home_pop(queue) {
                    wk.defer(c.into());
                }
                match wk.try_pop() {
                    Some(c) => c.run_on(wk),
                    None => return false,
                }
            }
            true
        })
    }

    fn yield_task(&self) -> bool {
        let can = can_suspend::<S>();
        if can {
            <S as SpawnableStackfulTaskSystem>::yield_now();
        }
        can
    }
}

/// The [`DutyTaskHost`] of a system's waiting duties: the keeper's home.
struct HomeHost<S: StackfulSchedulerSystem>(Arc<Home<S>>, PhantomData<fn() -> S>)
where
    S::Desc: StackfulTaskDesc;

impl<S> DutyTaskHost for HomeHost<S>
where
    S: StackfulSchedulerSystem + SpawnableStackfulTaskSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    fn start(&self, job: DutyJob) {
        let start = || crate::resumable::stackful::thread::spawn_detached_into::<S, _>(job, &self.0.sched.external_queue);
        if <UltWorker<S> as WorkerOps<S>>::current().is_some() {
            // The keeper is in this home already: a step run from one of
            // its tasks waits for a run to end (`yield_keeper`).
            start()
        } else {
            self.0.enter(|_| start())
        }
    }

    fn current(&self) -> usize {
        <UltWorker<S> as WorkerOps<S>>::current().map_or(0, |wk| wk.cur_task() as usize)
    }

    fn yield_now(&self) {
        if can_suspend::<S>() {
            <S as SpawnableStackfulTaskSystem>::yield_now()
        } else if self.0.reg.on_keeper() {
            self.0.reg.yield_keeper()
        } else {
            std::thread::yield_now()
        }
    }
}

/// Whether the caller is a task of `S` that can suspend: not a duty's step,
/// a worker's own loop, or a poll of an async task.
fn can_suspend<S>() -> bool
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    !NoStep::in_step()
        && <UltWorker<S> as WorkerOps<S>>::current()
            .is_some_and(|wk| !std::ptr::eq(wk.cur_task(), wk.root_desc()) && wk.polling_async.get().is_null())
}

impl<S> WaitingDutySystem for S
where
    S: StackfulSchedulerSystem + SpawnableStackfulTaskSystem + WorkerSystem<Worker = UltWorker<S>> + DutySystem<Duties: DutyDomain>,
    S::Desc: StackfulTaskDesc,
{
    fn register_sync_waiting(first: Option<DutyTimeOf<Self>>, duty: impl SyncWaitingDuty<Time = DutyTimeOf<Self>>) -> DutyHandleOf<Self> {
        use crate::traits::DutyService;
        let reg = <<S as DutySystem>::Duties as DutyDomain>::registry();
        let home = reg.home(TypeId::of::<S>(), || Arc::new(Home::<S>::new(reg)));
        let home = home.downcast::<Home<S>>().ok().expect("cmpth: a home of another system");
        <S as DutySystem>::Duties::register_sync_waiting_in(first, duty, HomeHost(home, PhantomData))
    }
}
