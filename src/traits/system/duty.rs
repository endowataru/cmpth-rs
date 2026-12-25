use std::time::Duration;

use crate::traits::component::duty::{DutyService, PeriodicDuty, PeriodicToucher, SyncWaitingDuty};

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
/// the other duties keep running meanwhile.  The task belongs to no pool of
/// the program, but to one whose only worker is the duty service's keeper
/// thread: it needs no pool to exist, runs whatever the program's workers
/// do, and several wait at once.  A run that computes for long holds up the
/// others, and the duties the workers do not get to.  On
/// [`OsSystem`](crate::OsSystem), which has no tasks, each such duty has an
/// OS thread.
///
/// Since it is another pool, a run must not join (or drop the handle of) a
/// task of the program's pools, nor hand them a handle of a task of its
/// own: finished tasks go back to the pool of the worker that joins them.
/// Locks, barriers and wakers work across pools.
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
