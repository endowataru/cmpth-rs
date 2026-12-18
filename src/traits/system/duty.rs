use std::marker::PhantomData;
use std::time::Duration;

use crate::traits::component::duty::{DutyJob, DutyService, DutyTaskHost, PeriodicDuty, PeriodicToucher, SyncWaitingDuty};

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
/// is a task of the system, with a stack of its own, so its waits
/// (`block_on`, the system's locks, [`DutySystem::sleep`]) suspend it and
/// the other duties keep running meanwhile.  A run starts as a task of the
/// pool whose worker (or whose keeper seat) found it ready, and any worker
/// of that pool resumes it; found by a thread that works for no pool, it
/// is the root task of a one-worker pool of the system on that thread.  On
/// [`OsSystem`](crate::OsSystem), which has no tasks, the run blocks the
/// service's thread instead.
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

/// The pools of `S` as the host of a duty's runs.
struct PoolHost<S>(PhantomData<fn() -> S>);

impl<S: crate::traits::StackfulInitSystem + crate::traits::SpawnableStackfulTaskSystem + 'static> DutyTaskHost for PoolHost<S> {
    fn start(&self, job: DutyJob) -> Result<(), DutyJob> {
        S::start_duty_task(job)
    }

    fn run_blocking(&self, job: DutyJob) -> Result<(), DutyJob> {
        use crate::traits::StackfulBuilder;
        // A pool of `S` cannot start on a thread that works for one.
        if S::on_worker() {
            return Err(job);
        }
        // A pool for this run alone: no duty tasks, no keeper seat.
        S::builder().workers(1).duty_tasks(false).run(job);
        Ok(())
    }

    fn yield_now(&self) {
        S::yield_now()
    }
}

impl<S: DutySystem + crate::traits::StackfulInitSystem + crate::traits::SpawnableStackfulTaskSystem> WaitingDutySystem for S {
    fn register_sync_waiting(first: Option<DutyTimeOf<Self>>, duty: impl SyncWaitingDuty<Time = DutyTimeOf<Self>>) -> DutyHandleOf<Self> {
        S::Duties::register_sync_waiting_in(first, duty, PoolHost::<S>(PhantomData))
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
