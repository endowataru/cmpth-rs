//! Background tasks as tasks of a pool of their own
//! ([`StackfulBackgroundSystem`], [`StacklessBackgroundSystem`]).
//!
//! Each system has one such pool, made at the first background task and
//! kept for good: one worker on an OS thread of its own.  The operating
//! system lets it proceed beside the program's workers, whatever they do.
//! An idle worker of the program plays that worker for a turn now and then
//! ([`Role`]), which saves waking the pool's thread; one thread at a time
//! does.
//! It is an ordinary worker but for two things:
//!
//! * its loop ([`Sleeper::round`]) is also the backup runner of the
//!   registry the system's workers serve ([`DutyDomain::served`]), so there
//!   is one thread for both, and it sleeps in one place, until a task is
//!   woken or a duty is due.  The system's idle policy does not matter;
//! * every switch goes back to that loop, so that tasks that keep waking
//!   each other do not hold up the duties.  (A long computation in one
//!   does: it should yield now and then.)
//!
//! Only for systems on OS threads: the pool's worker blocks its thread,
//! which under a nested system would be a worker of the system below.

use std::any::TypeId;
use std::future::Future;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crossbeam_utils::CachePadded;

use crate::os::OsSystem;
use crate::resumable::common::duty::{now_ns, ns, DutyDomain, PoolId, Role, Sleeper};
use crate::resumable::common::external_queue::{ExternalQueue, WakeHook};
use crate::resumable::common::pool::{DescPool, DynamicPool};
use crate::resumable::common::thread::JoinHandle;
use crate::resumable::common::threads::ThreadPolicy;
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

/// An entry of the list of all pools, one per system that has one.
struct Listed {
    system: TypeId,
    /// The `&'static BackgroundPool<S>` of that system.
    pool: *const (),
    next: *mut Listed,
}

static POOLS: AtomicPtr<Listed> = AtomicPtr::new(std::ptr::null_mut());

struct BackgroundPool<S: SchedulerSystem + WorkerSystem<Worker = UltWorker<S>>> {
    sched: Arc<Scheduler<S>>,
    sleeper: &'static Sleeper,
    /// Away from the fields above, which every new task reads.
    role: CachePadded<Role>,
    /// When the turn of an idle worker ends.
    until: CachePadded<AtomicU64>,
}

impl<S: SchedulerSystem + WorkerSystem<Worker = UltWorker<S>, Base = OsSystem>> BackgroundPool<S> {
    /// The system's pool, made now if there is none.
    fn get() -> &'static Self {
        Self::find().unwrap_or_else(Self::make)
    }

    /// Takes no lock: every new task comes here.
    fn find() -> Option<&'static Self> {
        let mut p = POOLS.load(Ordering::Acquire);
        // SAFETY: entries live forever and do not change once listed.
        while let Some(l) = unsafe { p.as_ref() } {
            if l.system == TypeId::of::<S>() {
                // SAFETY: made for this `S`, in `make`, and never freed.
                return Some(unsafe { &*(l.pool as *const Self) });
            }
            p = l.next;
        }
        None
    }

    #[cold]
    fn make() -> &'static Self {
        static MAKING: Mutex<()> = Mutex::new(());
        let _g = MAKING.lock().unwrap();
        // Another thread may have been faster.
        if let Some(me) = Self::find() {
            return me;
        }
        let me = Self::start();
        let entry = Listed {
            system: TypeId::of::<S>(),
            pool: me as *const Self as *const (),
            next: POOLS.load(Ordering::Relaxed),
        };
        POOLS.store(Box::leak(Box::new(entry)), Ordering::Release);
        me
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
            threads: Default::default(),
        });
        let sleeper: &'static Sleeper = Box::leak(Box::<CachePadded<Sleeper>>::default());
        let role = Role::new(sleeper, <S::Duties as DutyDomain>::served(), Self::guest_turn);
        let me: &'static Self = Box::leak(Box::new(BackgroundPool { sched, sleeper, role: CachePadded::new(role), until: CachePadded::new(AtomicU64::new(0)) }));
        fn woken(r: *const ()) {
            // SAFETY: a `&'static Role`, below.
            unsafe { &*(r as *const Role) }.task_queued();
        }
        // SAFETY: the role is `'static` and `Sync`.
        let hook = unsafe { WakeHook::new(&*me.role as *const Role as *const (), woken) };
        ExternalQueue::<S>::set_background_hook(&me.sched.external_queue, hook);
        if let Some(r) = <S::Duties as DutyDomain>::served() {
            r.add_role(&me.role);
        }
        me.sched.workers[0].bind_scheduler(Arc::as_ptr(&me.sched));
        std::thread::Builder::new().name("cmpth-background".into()).spawn(move || me.work()).unwrap();
        me
    }

    /// The worker's thread.
    fn work(&'static self) -> ! {
        let wk = &self.sched.workers[0];
        S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
        crate::resumable::common::duty::precise_sleeps();
        if let Some(r) = <S::Duties as DutyDomain>::served() {
            r.take_over(self.sleeper);
        }
        S::loop_for_ever(wk, Self::rounds)
    }

    /// The worker's loop.
    fn rounds(wk: &UltWorker<S>) {
        let me = Self::get();
        let duties = <S::Duties as DutyDomain>::served();
        // Held when the thread starts, and when a poll left the loop.
        me.end_turn(wk, true);
        loop {
            me.sleeper.round(duties, || {
                if !S::Threads::take_reserved(wk) && !me.role.take() {
                    return false;
                }
                S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
                let more = me.run_tasks(wk, Self::turn_end());
                me.end_turn(wk, more)
            });
        }
    }

    /// The pool's thread gives the role back.  Until it takes it again it is
    /// no worker: the duties it runs must not touch the queue of one that
    /// another thread may be playing.
    /// `more`: tasks may be left; returns the same.
    fn end_turn(&self, wk: &UltWorker<S>, more: bool) -> bool {
        S::Threads::settle(wk);
        S::worker_tls().set(std::ptr::null_mut());
        if S::Threads::reserve_turn(wk) {
            return true;
        }
        self.role.give_back(more);
        more
    }

    /// A turn of the worker on the thread of an idle worker, which holds
    /// the role.
    fn guest_turn(by: PoolId) {
        let me = Self::get();
        let wk = &me.sched.workers[0];
        let slot = S::worker_tls();
        let old = slot.get();
        // SAFETY: the worker of this system that the thread runs, if any.
        let host = unsafe { old.as_ref() };
        let mut more = false;
        S::Threads::play(wk, host, by, || {
            slot.set(wk as *const UltWorker<S> as *mut UltWorker<S>);
            me.until.store(Self::turn_end(), Ordering::Relaxed);
            S::loop_as_guest(wk, |wk| {
                let me = Self::get();
                me.run_tasks(wk, me.until.load(Ordering::Relaxed));
            });
            more = now_ns() >= me.until.load(Ordering::Relaxed);
            slot.set(old);
        });
        if S::Threads::reserve_turn(wk) {
            me.sleeper.wake_by(0);
        } else {
            me.role.give_back(more);
        }
    }

    /// When a turn that starts now ends ([`DutyOptions::background_turn`](crate::DutyOptions::background_turn)).
    fn turn_end() -> u64 {
        now_ns().saturating_add(ns(<S::Duties as DutyDomain>::registry().options().background_turn))
    }

    /// Run tasks for a while; whether some may be left.
    fn run_tasks(&self, wk: &UltWorker<S>, until: u64) -> bool {
        loop {
            // Tasks woken from outside go behind those that yielded, not
            // ahead of them, so that each gets its turn.
            while let Some(c) = ExternalQueue::<S>::background_pop(&self.sched.external_queue) {
                wk.defer(c.into());
            }
            let Some(c) = wk.try_pop() else { return false };
            c.run_on(wk);
            if now_ns() >= until {
                return true;
            }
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
