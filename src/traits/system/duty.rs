use std::marker::PhantomData;
use std::time::Duration;

use crate::traits::component::duty::{DutyBase, DutyService, PeriodicDuty, PeriodicToucher, SyncWaitingDuty};

/// A system's duty service: where code running on the system registers
/// its duties, and which duties the system's idle workers run.
pub trait DutySystem: 'static {
    type Duties: DutyService;

    /// [`DutyService::duty`] of [`Self::Duties`].
    #[inline]
    fn duty(period: Duration, max_period: Duration, poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        Self::Duties::duty(period, max_period, poll)
    }

    /// [`DutyService::on_demand`] of [`Self::Duties`].
    #[inline]
    fn on_demand(poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        Self::Duties::on_demand(poll)
    }

    /// [`DutyService::sleep`] of [`Self::Duties`]; on a stackful task,
    /// through `block_on`.
    #[inline]
    fn sleep(d: Duration) -> <Self::Duties as DutyService>::Sleep {
        Self::Duties::sleep(d)
    }
}

/// Duties whose run may wait ([`SyncWaitingDuty`]), on a system: each run
/// gets a stack of its own, the root task of a one-worker pool of the
/// system on the service's own thread, so its waits (`block_on`, the
/// system's locks, [`DutySystem::sleep`]) suspend it, and that worker runs
/// the service's other duties meanwhile.  On [`OsSystem`](crate::OsSystem),
/// which has no tasks, the run blocks the service's thread instead.
pub trait WaitingDutySystem: DutySystem {
    fn register_sync_waiting(first: Option<DutyTimeOf<Self>>, duty: impl SyncWaitingDuty<Time = DutyTimeOf<Self>>) -> DutyHandleOf<Self>;

    /// [`DutySystem::duty`] whose `poll` may wait.
    fn waiting_duty(period: Duration, max_period: Duration, poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        PeriodicDuty::with_register(Some((period, max_period)), poll, |first, run| Self::register_sync_waiting(first, run))
    }

    /// [`DutySystem::on_demand`] whose `poll` may wait.
    fn waiting_on_demand(poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        PeriodicDuty::with_register(None, poll, |first, run| Self::register_sync_waiting(first, run))
    }
}

/// A [`SyncWaitingDuty`] whose every run is the root task of a one-worker
/// pool of `S`.  Shared with the run's task: `run` takes a `'static`
/// closure.
struct InPool<S, D>(std::sync::Arc<D>, PhantomData<fn() -> S>);

impl<S: 'static, D: DutyBase> DutyBase for InPool<S, D> {
    type Time = D::Time;
    const HAS_NUM_BLOCKED: bool = D::HAS_NUM_BLOCKED;

    #[inline]
    fn num_blocked(&self) -> u32 {
        self.0.num_blocked()
    }
}

impl<S: crate::traits::StackfulInitSystem + 'static, D: SyncWaitingDuty> SyncWaitingDuty for InPool<S, D> {
    fn run(&self, now: D::Time) -> Option<D::Time> {
        use crate::traits::StackfulBuilder;
        let d = std::sync::Arc::clone(&self.0);
        S::builder().workers(1).run(move || d.run(now))
    }
}

impl<S: DutySystem + crate::traits::StackfulInitSystem> WaitingDutySystem for S {
    fn register_sync_waiting(first: Option<DutyTimeOf<Self>>, duty: impl SyncWaitingDuty<Time = DutyTimeOf<Self>>) -> DutyHandleOf<Self> {
        S::Duties::register_sync_waiting(first, InPool::<S, _>(std::sync::Arc::new(duty), PhantomData))
    }
}

impl WaitingDutySystem for crate::OsSystem {
    fn register_sync_waiting(first: Option<DutyTimeOf<Self>>, duty: impl SyncWaitingDuty<Time = DutyTimeOf<Self>>) -> DutyHandleOf<Self> {
        Self::Duties::register_sync_waiting(first, duty)
    }
}

/// The handle of a duty of system `S` registered with
/// [`DutyService::register`] or its kin.
pub type DutyHandleOf<S> = <<S as DutySystem>::Duties as DutyService>::Handle;

/// The periodic duty handle of system `S`.
pub type DutyOf<S> = PeriodicDuty<<S as DutySystem>::Duties>;

/// The toucher of a duty of system `S`.
pub type DutyToucherOf<S> = PeriodicToucher<<S as DutySystem>::Duties>;

/// The time of system `S`'s duty clock.
pub type DutyTimeOf<S> = crate::traits::component::duty::TimeOf<<S as DutySystem>::Duties>;
