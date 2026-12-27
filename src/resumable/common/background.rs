//! Background tasks as tasks of a pool of their own
//! ([`StackfulBackgroundSystem`], [`StacklessBackgroundSystem`]).
//!
//! Each system has one such pool, made at the first background task and
//! kept for good: one worker on an OS thread of its own.  The operating
//! system lets it proceed beside the program's workers, whatever they do.
//! It is an ordinary worker but for two things: it sleeps until a task is
//! woken, whatever the system's idle policy, and every switch goes back to
//! its loop, so that each task gets its turn.
//!
//! Only for systems on OS threads: the pool's worker blocks its thread,
//! which under a nested system would be a worker of the system below.

use std::any::TypeId;
use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::os::OsSystem;
use crate::resumable::common::external_queue::{ExternalQueue, WakeHook};
use crate::resumable::common::idle::futex;
use crate::resumable::common::pool::{DescPool, DynamicPool};
use crate::resumable::common::thread::JoinHandle;
use crate::resumable::common::scheduler::{recursion_pool_threshold, Scheduler};
use crate::resumable::common::system::{PoolSystem, RunnableItem, SchedulerSystem, WorkerSystem};
use crate::resumable::common::worker::{LocalQueue, UltWorker};
use crate::resumable::common::worker_core::PoolCore;
use crate::resumable::stackful::desc::StackfulTaskDesc;
use crate::resumable::dual::system::{UltDualConfig, UltDualSystem};
use crate::resumable::stackful::system::{StackfulSchedulerSystem, UltConfig};
use crate::resumable::stackless::system::StacklessSchedulerSystem;
use crate::traits::common::TlsSlot;
use crate::traits::{StackfulBackgroundSystem, StacklessBackgroundSystem, StacklessTaskSystem};

struct BackgroundPool<S: SchedulerSystem + WorkerSystem<Worker = UltWorker<S>>> {
    sched: Arc<Scheduler<S>>,
    /// Bumped whenever a task is woken.
    wakes: AtomicU32,
}

impl<S: SchedulerSystem + WorkerSystem<Worker = UltWorker<S>, Base = OsSystem>> BackgroundPool<S> {
    /// The system's pool, made now if there is none.
    fn get() -> &'static Self {
        static POOLS: OnceLock<Mutex<HashMap<TypeId, usize>>> = OnceLock::new();
        let mut m = POOLS.get_or_init(Default::default).lock().unwrap();
        let p = *m.entry(TypeId::of::<S>()).or_insert_with(|| Self::start() as *const Self as usize);
        // SAFETY: made for this `S`, below, and never freed.
        unsafe { &*(p as *const Self) }
    }

    fn start() -> &'static Self {
        S::worker_tls().warm_up();
        let workers: Box<[UltWorker<S>]> = Box::new([UltWorker::new_background()]);
        let pool = PoolCore::new(workers.iter().map(|w| &w.core));
        let sched = Arc::new(Scheduler {
            workers,
            pool,
            external_queue: S::ExternalQueue::default(),
            stack_size: S::TASK_STACK_SIZE,
            task_pool: S::Pool::new_pool(1, S::TASK_STACK_SIZE),
            async_task_pool: S::AsyncPool::new_pool(1, S::ASYNC_POOL_SIZE),
            recursion_pool: S::RecursionPool::new(1, recursion_pool_threshold::<S>()),
            duty: Default::default(),
        });
        let me: &'static Self = Box::leak(Box::new(BackgroundPool { sched, wakes: AtomicU32::new(0) }));
        fn woken(w: *const ()) {
            // SAFETY: a `&'static AtomicU32`, below.
            let w = unsafe { &*(w as *const AtomicU32) };
            w.fetch_add(1, Ordering::Release);
            futex::wake(w, false);
        }
        // SAFETY: `wakes` is `'static` and `Sync`.
        let hook = unsafe { WakeHook::new(&me.wakes as *const AtomicU32 as *const (), woken) };
        ExternalQueue::<S>::set_background_hook(&me.sched.external_queue, hook);
        me.sched.workers[0].bind_scheduler(Arc::as_ptr(&me.sched));
        std::thread::Builder::new().name("cmpth-background".into()).spawn(move || me.work()).unwrap();
        me
    }

    /// The worker's thread.
    fn work(&'static self) -> ! {
        let wk = &self.sched.workers[0];
        S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
        S::loop_for_ever(wk, |wk| Self::get().run(wk))
    }

    /// The worker's loop.
    fn run(&self, wk: &UltWorker<S>) {
        loop {
            // Read first: whoever wakes a task from here on changes it.
            let seen = self.wakes.load(Ordering::Acquire);
            loop {
                // Tasks woken from outside go behind those that yielded, not
                // ahead of them, so that each gets its turn.
                while let Some(c) = ExternalQueue::<S>::background_pop(&self.sched.external_queue) {
                    wk.defer(c.into());
                }
                let Some(c) = wk.try_pop() else { break };
                c.run_on(wk);
            }
            futex::wait(&self.wakes, seen);
        }
    }
}

/// [`StackfulBackgroundSystem::background`] of a pool-backed system.
fn stackful<S, T, F>(f: F) -> JoinHandle<S, T>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>, Base = OsSystem>,
    S::Desc: StackfulTaskDesc,
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    crate::resumable::stackful::thread::spawn_into::<S, T, F>(f, &BackgroundPool::<S>::get().sched.external_queue)
}

impl<M: UltConfig + StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<M>, Base = OsSystem>> StackfulBackgroundSystem for M
where
    <M as PoolSystem>::Desc: StackfulTaskDesc,
{
    fn background<T, F>(f: F) -> JoinHandle<M, T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        stackful::<M, T, F>(f)
    }
}

impl<M: UltDualConfig<Base = OsSystem>> StackfulBackgroundSystem for UltDualSystem<M> {
    fn background<T, F>(f: F) -> JoinHandle<Self, T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        stackful::<Self, T, F>(f)
    }
}

impl<S> StacklessBackgroundSystem for S
where
    S: StacklessSchedulerSystem + WorkerSystem<Worker = UltWorker<S>, Base = OsSystem>,
{
    fn background<T, F, Mk>(mk: Mk) -> <S as StacklessTaskSystem>::SpawnHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        Mk: FnOnce() -> F + Send + 'static,
        T: Send + 'static,
    {
        crate::resumable::stackless::thread::spawn_async_into::<S, T, F>(mk(), &BackgroundPool::<S>::get().sched.external_queue)
    }
}
