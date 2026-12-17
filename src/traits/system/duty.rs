use std::time::Duration;

use crate::traits::component::duty::{DutyPlace, DutyService, PeriodicDuty, PeriodicToucher};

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
    fn on_demand(place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> DutyOf<Self> {
        Self::Duties::on_demand(place, poll)
    }

    /// [`DutyService::sleep`] of [`Self::Duties`]; on a stackful task,
    /// through `block_on`.
    #[inline]
    fn sleep(d: Duration) -> <Self::Duties as DutyService>::Sleep {
        Self::Duties::sleep(d)
    }
}

/// Duties whose `poll` may wait ([`DutyService::register_waiting`]), on
/// a system: each run is the root task of a one-worker pool of the system
/// on the service's own thread, so its waits (`block_on`, the system's
/// locks, [`DutySystem::sleep`]) suspend it, and that worker runs the
/// service's other duties meanwhile.  On [`OsSystem`](crate::OsSystem),
/// which has no tasks, the run blocks the service's thread instead.
pub trait WaitingDutySystem: DutySystem {
    fn register_waiting(first: Option<DutyTimeOf<Self>>, poll: impl FnMut(DutyTimeOf<Self>) -> Option<DutyTimeOf<Self>> + Send + 'static) -> DutyHandleOf<Self>;
}

impl<S: DutySystem + crate::traits::StackfulInitSystem> WaitingDutySystem for S {
    fn register_waiting(first: Option<DutyTimeOf<Self>>, poll: impl FnMut(DutyTimeOf<Self>) -> Option<DutyTimeOf<Self>> + Send + 'static) -> DutyHandleOf<Self> {
        use crate::traits::StackfulBuilder;
        // `run` takes a `'static` closure.  Runs never overlap, so the lock
        // is never contended.
        let poll = std::sync::Arc::new(std::sync::Mutex::new(poll));
        S::Duties::register_waiting(first, move |now| {
            let poll = std::sync::Arc::clone(&poll);
            S::builder().workers(1).run(move || (poll.lock().unwrap())(now))
        })
    }
}

impl WaitingDutySystem for crate::OsSystem {
    fn register_waiting(first: Option<DutyTimeOf<Self>>, poll: impl FnMut(DutyTimeOf<Self>) -> Option<DutyTimeOf<Self>> + Send + 'static) -> DutyHandleOf<Self> {
        Self::Duties::register_waiting(first, poll)
    }
}

/// The handle of a duty of system `S` registered with
/// [`DutyService::register`] or [`DutyService::register_duty`].
pub type DutyHandleOf<S> = <<S as DutySystem>::Duties as DutyService>::Handle;

/// The periodic duty handle of system `S`.
pub type DutyOf<S> = PeriodicDuty<<S as DutySystem>::Duties>;

/// The toucher of a duty of system `S`.
pub type DutyToucherOf<S> = PeriodicToucher<<S as DutySystem>::Duties>;

/// The time of system `S`'s duty clock.
pub type DutyTimeOf<S> = crate::traits::component::duty::TimeOf<<S as DutySystem>::Duties>;
