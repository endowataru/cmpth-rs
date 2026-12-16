use std::time::Duration;

use crate::traits::component::duty::{DutyPlace, DutyService, PeriodicDuty, PeriodicToucher, PeriodicWaiter};

/// A system's duty service: where code running on the system registers
/// its duties, and which duties the system's idle workers run.
pub trait DutySystem: 'static {
    type Duties: DutyService;

    /// [`DutyService::duty`] of [`Self::Duties`].
    #[inline]
    fn duty(period: Duration, max_period: Duration, place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        Self::Duties::duty(period, max_period, place, poll)
    }

    /// [`DutyService::on_demand`] of [`Self::Duties`].
    #[inline]
    fn on_demand(wait_period: Duration, place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        Self::Duties::on_demand(wait_period, place, poll)
    }

    /// [`DutyService::sleep`] of [`Self::Duties`]; on a stackful task,
    /// through `block_on`.
    #[inline]
    fn sleep(d: Duration) -> <Self::Duties as DutyService>::Sleep {
        Self::Duties::sleep(d)
    }
}

/// The handle of a duty of system `S` registered with
/// [`DutyService::register`] or [`DutyService::register_duty`].
pub type DutyHandleOf<S> = <<S as DutySystem>::Duties as DutyService>::Handle;

/// The periodic duty handle of system `S`.
pub type DutyOf<S> = PeriodicDuty<<S as DutySystem>::Duties>;

/// The toucher of a duty of system `S`.
pub type DutyToucherOf<S> = PeriodicToucher<<S as DutySystem>::Duties>;

/// A waiter of a duty of system `S`.
pub type DutyWaiterOf<S> = PeriodicWaiter<<S as DutySystem>::Duties>;

/// The time of system `S`'s duty clock.
pub type DutyTimeOf<S> = crate::traits::component::duty::TimeOf<<S as DutySystem>::Duties>;
