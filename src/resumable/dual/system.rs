//! [`UltDualConfig`] — the config trait that assembles a complete dual
//! system (stackful ULTs and stackless tasks on one scheduler) from a
//! handful of associated types, and [`UltDualSystem<M>`], the system it
//! builds.

use std::marker::PhantomData;

use crate::resumable::common::deque::WorkerRunQueue;
use crate::resumable::common::desc::SuspendedTaskToken;
use crate::resumable::common::lookup::CurrentLookup;
use crate::resumable::common::stack::StackAlloc;
use crate::resumable::common::system::{PoolSystem, WorkerSystem};
use crate::resumable::common::threads::ThreadPolicy;
use crate::resumable::common::worker::UltWorker;
use crate::resumable::stackful::carrier::KeepThread;
use crate::resumable::dual::desc::DualTaskDesc;
use crate::traits::stackful::{
    BlockOnSystem, ContextPolicy, DelegationSystem, NestableSystem, StackfulSyncSystem,
    SuspendableSystem, SpawnableStackfulTaskSystem,
};
use crate::traits::{TlsSlot, WorkerTlsAnchor};

/// Assembles a complete **dual** ULT system: stackful `spawn` and
/// stackless `spawn_async` tasks share one scheduler, and its `Mutex`/
/// `Barrier` are contended together from either calling convention
/// ([`DualResumable`](crate::DualResumable) waiters, unlike
/// [`UltConfig`](crate::UltConfig)'s stackful-only ones).  Implement
/// this for your own marker type and use [`UltDualSystem<M>`] as the
/// actual system — the [`UltAsyncConfig`](crate::UltAsyncConfig)/
/// [`UltAsyncSystem`](crate::UltAsyncSystem) shape, for the same reason: a
/// blanket impl on bare `M` would overlap with `UltConfig`'s own under
/// Rust's coherence rules.
///
/// The task descriptor is not a choice here: a dual system's tasks are
/// [`DualTaskDesc`]s.  The worker's TLS slot comes from the
/// [`WorkerTlsAnchor`] supertrait ([`worker_tls_anchor!`](crate::worker_tls_anchor)).
///
/// ```
/// use cmpth::{JoinHandleLike, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
///
/// pub struct MyDualMarker;
///
/// cmpth::worker_tls_anchor!(MyDualMarker);
///
/// impl cmpth::UltDualConfig for MyDualMarker {
///     type Base = cmpth::OsSystem;
///     type Ctx = cmpth::NativeContext;
///     type RunQueue = cmpth::HybridRunQueue<cmpth::SuspendedTaskToken<cmpth::DualTaskDesc<cmpth::UltDualSystem<Self>>>>;
///     type Alloc = cmpth::HeapStack;
///     type Lookup = cmpth::TlsCurrent;
///     type Idle = cmpth::SearchIdle;
///     type Steal = cmpth::RandomSweepSteal;
///     type Dispatch = cmpth::StandardDispatch;
///     type Duties = cmpth::GlobalDuties;
///     type Observe = cmpth::NoObserver;
///     type Hooks = cmpth::NoHooks;
///     type ExternalQueue = cmpth::StealPathQueue<cmpth::DualTaskDesc<cmpth::UltDualSystem<Self>>>;
///     type Threads = cmpth::FixedThreads;
///     type PostConfig = cmpth::DefaultPostConfig;
/// }
///
/// type MyDualSystem = cmpth::UltDualSystem<MyDualMarker>;
///
/// MyDualSystem::builder().workers(2).run(|| {
///     let h = MyDualSystem::spawn(|| 42);
///     assert_eq!(JoinHandleLike::join(h), 42);
/// });
/// ```
///
/// `STACK_SIZE` defaults to 64 KiB and `ASYNC_POOL_SIZE` to 512; override
/// them like any other associated const.
pub trait UltDualConfig: WorkerTlsAnchor + Sized + Send + Sync + 'static {
    /// The threading system this scheduler runs on.
    type Base: SpawnableStackfulTaskSystem + NestableSystem;

    /// Context-switch implementation.
    type Ctx: ContextPolicy;

    /// Work-stealing run queue implementation.
    type RunQueue: WorkerRunQueue<SuspendedTaskToken<DualTaskDesc<UltDualSystem<Self>>>> + Default;

    /// Stack allocation policy for spawned ULTs (and the scheduler's own
    /// stack).  `spawn_async` frames always come from
    /// [`MallocFrame`](crate::MallocFrame): they are written in bounds by
    /// construction, so a guard page would protect nothing.
    type Alloc: StackAlloc;

    /// Idle/wakeup policy; see [`WorkerSystem::Idle`].
    type Idle: crate::resumable::common::idle::IdlePolicy;

    /// Steal policy; see [`crate::WorkerSystem::Steal`].
    type Steal: crate::resumable::common::steal::StealPolicy;

    /// Dispatch policy; see [`crate::WorkerSystem::Dispatch`].
    type Dispatch: crate::resumable::common::dispatch::DispatchPolicy;

    /// Duties the idle workers run; see [`crate::WorkerSystem::Duties`].
    type Duties: crate::resumable::common::duty::DutyDomain;

    /// Scheduler observer; see [`crate::WorkerSystem::Observe`].
    type Observe: crate::resumable::common::observe::SchedObserver;

    /// Per-worker start/stop hooks; see [`crate::WorkerSystem::Hooks`].
    type Hooks: crate::traits::component::worker_hooks::WorkerHooks;

    /// Where tasks woken from outside the pool wait; see
    /// [`PoolSystem::ExternalQueue`].
    type ExternalQueue: crate::resumable::common::external_queue::ExternalQueue<UltDualSystem<Self>>
    where
        UltDualSystem<Self>: PoolSystem;

    /// Whether workers can change their base threads, so that a task can
    /// keep its own ([`StackfulBlockingSystem`](crate::StackfulBlockingSystem)):
    /// [`SwitchingThreads`](crate::SwitchingThreads), or
    /// [`FixedThreads`](crate::FixedThreads), which costs nothing.
    type Threads: ThreadPolicy<UltDualSystem<Self>>
    where
        UltDualSystem<Self>: WorkerSystem + PoolSystem;

    /// How `post` chooses a delegator; see
    /// [`PostingSystem::PostConfig`](crate::traits::PostingSystem::PostConfig).
    type PostConfig: crate::traits::PostConfig;

    /// Current-worker lookup policy.  `where UltDualSystem<Self>:
    /// WorkerSystem`, as for [`UltAsyncConfig`](crate::UltAsyncConfig)'s
    /// `Lookup`.
    type Lookup: CurrentLookup<UltDualSystem<Self>>
    where
        UltDualSystem<Self>: WorkerSystem;

    /// Stack size for each ULT (in bytes).
    const STACK_SIZE: usize = 64 * 1024;

    /// While a worker has only deferred tasks (ULTs that wait by calling
    /// `yield_now`), how often it lets its base thread's other threads run.
    const DEFERRED_YIELD_INTERVAL: std::time::Duration = crate::resumable::common::worker_core::DEFERRED_YIELD_INTERVAL;

    /// See [`SuspendableSystem::HANDOFF_YIELD_INTERVAL`].
    const HANDOFF_YIELD_INTERVAL: u32 = crate::traits::system::suspend::HANDOFF_YIELD_INTERVAL;

    /// See [`PoolSystem::SPARE_THREADS`].
    const SPARE_THREADS: usize = 0;

    /// Fixed slot size for the `spawn_async` descriptor pool.
    const ASYNC_POOL_SIZE: usize = 512;
}

/// The actual dual system type: call `builder`/`spawn`/`spawn_async` on
/// `UltDualSystem<M>`, not on `M` itself.
pub struct UltDualSystem<M: UltDualConfig> {
    _marker: PhantomData<fn() -> M>,
}

impl<M: UltDualConfig> PoolSystem for UltDualSystem<M> {
    type Desc = DualTaskDesc<Self>;
    type ExternalQueue = <M as UltDualConfig>::ExternalQueue;
    type Pool = crate::resumable::common::pool::ReturnPool<DualTaskDesc<Self>, M::Alloc>;
    type AsyncPool = crate::resumable::common::pool::ReturnPool<DualTaskDesc<Self>, crate::resumable::common::stack::MallocFrame>;
    const ASYNC_POOL_SIZE: usize = <M as UltDualConfig>::ASYNC_POOL_SIZE;
    const TASK_STACK_SIZE: usize = <M as UltDualConfig>::STACK_SIZE;
    const POLLS_MAY_SUSPEND: bool = true;
    type Threads = <M as UltDualConfig>::Threads where Self: WorkerSystem;
    const SPARE_THREADS: usize = <M as UltDualConfig>::SPARE_THREADS;

    fn loop_for_ever(wk: &UltWorker<Self>, body: fn(&UltWorker<Self>)) -> ! {
        M::Threads::run_for_ever(wk, body)
    }

    fn loop_as_guest(wk: &UltWorker<Self>, body: fn(&UltWorker<Self>)) {
        crate::resumable::stackful::loop_stack::loop_as_guest(wk, body)
    }

    type RecursionPool = crate::resumable::common::pool::ThresholdPool<crate::resumable::common::pool::BlockPool>;
}

impl<M: UltDualConfig> WorkerSystem for UltDualSystem<M> {
    type Base = M::Base;
    type SuspendedToken = SuspendedTaskToken<DualTaskDesc<Self>>;
    type Worker = UltWorker<Self>;
    type RunQueue = M::RunQueue;
    type Lookup = <M as UltDualConfig>::Lookup;
    type Idle = <M as UltDualConfig>::Idle;
    type Steal = <M as UltDualConfig>::Steal;
    type Dispatch = <M as UltDualConfig>::Dispatch;
    type Duties = <M as UltDualConfig>::Duties;
    type Observe = <M as UltDualConfig>::Observe;
    type Hooks = <M as UltDualConfig>::Hooks;
    const DEFERRED_YIELD_INTERVAL: std::time::Duration = <M as UltDualConfig>::DEFERRED_YIELD_INTERVAL;

    fn worker_tls() -> &'static <M::Base as NestableSystem>::ThreadSpecific<UltWorker<Self>> {
        TlsSlot::from_anchor(<M as WorkerTlsAnchor>::anchor())
    }
}

// `SchedulerSystem for UltDualSystem<M>` is blanket-derived
// (`resumable::common::system`) from the `RunnableItem`/`ReclaimableDesc`
// impls for `DualTaskDesc<_>` (`resumable::dual::worker`).

impl<M: UltDualConfig> crate::resumable::stackful::system::StackfulWorkerSystem for UltDualSystem<M> {
    type Ctx = M::Ctx;
    type StackAlloc = M::Alloc;
    const STACK_SIZE: usize = <M as UltDualConfig>::STACK_SIZE;

    type SuspendedThread = crate::resumable::stackful::suspended::BasicStackfulOnlyResumable<Self>;

    #[inline]
    fn next_or_root(wk: &UltWorker<Self>) -> SuspendedTaskToken<<Self as PoolSystem>::Desc>
    where
        SuspendedTaskToken<<Self as PoolSystem>::Desc>: From<<Self as WorkerSystem>::SuspendedToken>,
    {
        crate::resumable::dual::worker::next_or_root_dual(wk)
    }

    fn own_stack(wk: &UltWorker<Self>) {
        crate::resumable::stackful::loop_stack::own_stack(wk);
    }
}

impl<M: UltDualConfig> SpawnableStackfulTaskSystem for UltDualSystem<M> {
    fn yield_now() {
        use crate::resumable::common::worker::WorkerOps;
        use crate::resumable::stackful::worker::StackfulWorker;
        match UltWorker::<Self>::current() {
            Some(wk) => {
                use crate::resumable::common::worker::LocalQueue;
                wk.yield_now().after_yield();
            }
            None => <M::Base as SpawnableStackfulTaskSystem>::yield_now(),
        }
    }

    type JoinHandle<T: Send + 'static> = crate::resumable::common::thread::JoinHandle<Self, T>;

    fn spawn<T, F>(f: F) -> crate::resumable::common::thread::JoinHandle<Self, T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        crate::resumable::stackful::thread::spawn::<Self, T, F>(f)
    }
}

impl<M: UltDualConfig<Threads: KeepThread<UltDualSystem<M>>>> crate::traits::StackfulBlockingSystem for UltDualSystem<M> {
    fn blocking<R>(f: impl FnOnce() -> R) -> R {
        M::Threads::blocking(f)
    }

    fn elsewhere<R: Send>(f: impl FnOnce() -> R + Send) -> R {
        M::Threads::elsewhere(f)
    }
}

impl<M: UltDualConfig> BlockOnSystem for UltDualSystem<M> {
    type Poller = crate::resumable::stackful::waker::UltPoller<Self>;
}

impl<M: UltDualConfig> StackfulSyncSystem for UltDualSystem<M> {
    type Mutex<T: Send> = crate::resumable::common::sync::DualMutex<Self, T, crate::DualResumable<Self>>;
    type Barrier = crate::resumable::common::sync::DualBarrier<Self, crate::DualResumable<Self>>;
}

impl<M: UltDualConfig> SuspendableSystem for UltDualSystem<M> {
    /// Dual, so that OS threads that are not workers can park on it too
    /// (a delegator or lock shared with them).
    type SuspendedThread = crate::DualResumable<Self>;
    const HANDOFF_YIELD_INTERVAL: u32 = <M as UltDualConfig>::HANDOFF_YIELD_INTERVAL;
}

impl<M: UltDualConfig> DelegationSystem for UltDualSystem<M> {
    type Delegator<C: crate::traits::stackful::DelegatorConsumer<Self>> =
        crate::resumable::stackful::sync::McsDelegator<Self, C>;
}

impl<M: UltDualConfig> crate::traits::PostingSystem for UltDualSystem<M> {
    type PostConfig = <M as UltDualConfig>::PostConfig;
}

impl<M: UltDualConfig> crate::traits::DutySystem for UltDualSystem<M> {
    type Duties = <M as UltDualConfig>::Duties;
}

impl<M: UltDualConfig> NestableSystem for UltDualSystem<M> {
    type ThreadSpecific<T: 'static> = crate::resumable::stackful::tls::UltTls<Self, T>;
}
