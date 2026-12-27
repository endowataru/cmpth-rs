use std::time::Duration;

use crate::traits::component::duty::{AlarmLike, DutyService, PeriodicDuty, PeriodicToucher};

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

    /// A new alarm ([`AlarmLike`]) of [`Self::Duties`].
    #[inline]
    fn alarm() -> AlarmOf<Self> {
        AlarmOf::<Self>::new()
    }
}

/// The handle of a duty of system `S` registered with
/// [`DutyService::register`].
pub type DutyHandleOf<S> = <<S as DutySystem>::Duties as DutyService>::Handle;

/// The periodic duty handle of system `S`.
pub type DutyOf<S> = PeriodicDuty<<S as DutySystem>::Duties>;

/// The toucher of a duty of system `S`.
pub type DutyToucherOf<S> = PeriodicToucher<<S as DutySystem>::Duties>;

/// The time of system `S`'s duty clock.
pub type DutyTimeOf<S> = crate::traits::component::duty::TimeOf<<S as DutySystem>::Duties>;

/// System `S`'s alarm.
pub type AlarmOf<S> = <<S as DutySystem>::Duties as DutyService>::Alarm;

/// What rings an alarm of system `S`.
pub type AlarmRingerOf<S> = <AlarmOf<S> as AlarmLike>::Ringer;
