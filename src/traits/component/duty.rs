//! Duties: work that someone must check every so often because nothing
//! will announce its result (a transport's progress engine that serves
//! other processes, requests whose completion only a poll detects, timers).
//!
//! The core is small.  A duty is a `poll` that says when it next becomes
//! worth running ([`DutyService::register`] returns the handle), and anyone
//! may ask for a run earlier ([`DutyHandleLike::request`]).  Times are on
//! the service's own clock ([`DutyClock`]), so a service may use whatever
//! clock it likes behind the same calls.
//!
//! Times are hints, not deadlines: nothing breaks if a poll runs late, the
//! program only takes longer.  Who runs a poll, and when, is the service's
//! business, decided by cost: running it is worth more the more parties
//! are blocked until it runs ([`Duty::blocked`], [`DutyWaitHint`]) and the
//! cheaper it is, and costs whatever the runner gives up (nothing for an
//! idle worker).
//!
//! [`PeriodicDuty`] builds the common shapes on that core: an obligation
//! to run every period with backoff ([`DutyService::duty`]), deadlines and
//! touches.
//!
//! # The poll's contract
//!
//! `poll` returns promptly; it never blocks or suspends, calls no function
//! of the scheduler (`block_on`, `yield_now`, a task system's locks,
//! `spawn`), and takes only locks no task holds across a wait.  It may run
//! on a task, on a worker between tasks, or on a thread that is no worker
//! at all.  Polls of one duty never overlap.

use std::fmt::Debug;
use std::future::Future;
use std::ops::{Add, Sub};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

/// A duty service's monotonic clock.  Implementations may differ (std
/// `Instant`, a CPU counter, a simulated clock); code that uses duties only
/// reads it and adds or subtracts durations, the same way for all.
pub trait DutyClock: Send + Sync + 'static {
    type Time: Copy + Ord + Send + Sync + Debug + 'static + Add<Duration, Output = Self::Time> + Sub<Self::Time, Output = Duration>;

    fn now() -> Self::Time;
}

/// A registered duty; dropping it unregisters it, and its `poll` never runs
/// again after the drop returns.
pub trait DutyHandleLike: DutyWaitHint + Send + Sync + 'static {
    type Time;
    type Requester: DutyRequesterLike<Time = Self::Time>;

    /// Ask for a run from `at` on.  Only ever brings the next run forward,
    /// so requests from several threads never cancel one another; a
    /// request made before a poll starts is satisfied by that poll.
    fn request(&self, at: Self::Time);

    /// A handle that can only request, for code that does not own the duty.
    fn requester(&self) -> Self::Requester;

    /// How often the poll ran, by whom (zero if the service does not count).
    fn stats(&self) -> DutyStats {
        DutyStats::default()
    }
}

/// How often a duty's `poll` ran, by whom.
#[derive(Clone, Copy, Debug, Default)]
pub struct DutyStats {
    pub keeper_polls: u64,
    pub worker_polls: u64,
}

/// Who may be blocked once the duty is due: how much running it then is
/// worth.
pub trait DutyWaitHint {
    /// How many parties may be blocked until it runs once the time its
    /// poll named has come, e.g. other processes waiting on this one's
    /// progress; 0 if none or unknown.  Unlike [`Duty::blocked`], it does
    /// not make the duty ready.
    fn blocked_hint(&self, n: u32);
}

/// See [`DutyHandleLike::requester`].  Requesting a dropped duty does
/// nothing.
pub trait DutyRequesterLike: DutyWaitHint + Clone + Send + Sync + 'static {
    type Time;

    /// See [`DutyHandleLike::request`].
    fn request(&self, at: Self::Time);
}

/// A duty's work, registered with [`DutyService::register_duty`]: the
/// form for a duty that knows who waits for it.
pub trait Duty<T>: Send + Sync + 'static {
    /// Run once (see the poll's contract above).  Returns when the next
    /// run becomes worth it even if no one is blocked on it (`None`: only
    /// while someone is, or once requested).
    fn poll(&self, now: T) -> Option<T>;

    /// How many parties are blocked until it runs, now.  The service reads
    /// it when it decides what to run, so it must be cheap and lock-free
    /// (one relaxed load).  While it is above 0 the duty is ready from its
    /// last run on, and worth running the more, the larger it is; a rise
    /// from 0 is seen when the service next looks, so call
    /// [`DutyHandleLike::request`] then if it must be seen at once.
    fn blocked(&self) -> u32 {
        0
    }
}

/// Registers duties and runs them.
pub trait DutyService: Send + Sync + 'static {
    type Clock: DutyClock;
    type Handle: DutyHandleLike<Time = TimeOf<Self>>;
    type Sleep: Future<Output = ()> + Send + 'static;

    /// Register `poll`: it becomes worth running at `first` (`None`: once
    /// requested), then at what each run returns (`None`: once requested).
    /// It gets the current time.
    fn register(first: Option<TimeOf<Self>>, poll: impl FnMut(TimeOf<Self>) -> Option<TimeOf<Self>> + Send + 'static) -> Self::Handle;

    /// Register a duty whose `poll` may wait (block, or suspend the task
    /// it runs on: transport operations, locks, [`sleep`](Self::sleep)),
    /// breaking the poll's contract above on that point only.  It runs only
    /// on the service's own threads, never on a worker of a pool, and
    /// while it waits the service's other duties keep running.  Here the
    /// run blocks the service's thread; code on a system registers it
    /// through
    /// [`WaitingDutySystem::register_waiting`](crate::traits::WaitingDutySystem::register_waiting)
    /// instead, which makes the run a task that suspends.
    fn register_waiting(first: Option<TimeOf<Self>>, poll: impl FnMut(TimeOf<Self>) -> Option<TimeOf<Self>> + Send + 'static) -> Self::Handle;

    /// Register `duty`: like [`register`](Self::register), and it says
    /// itself how many are blocked on it ([`Duty::blocked`]).
    fn register_duty(first: Option<TimeOf<Self>>, duty: impl Duty<TimeOf<Self>>) -> Self::Handle;

    /// A future that resolves after `d`: the task suspends meanwhile, and
    /// whoever runs the duties wakes it.
    fn sleep(d: Duration) -> Self::Sleep;

    /// A [`PeriodicDuty`]: `poll` runs at least every `period` (backing
    /// off up to `max_period` while it returns false, i.e. did nothing).
    fn duty(period: Duration, max_period: Duration, poll: impl Fn() -> bool + Send + Sync + 'static) -> PeriodicDuty<Self>
    where
        Self: Sized,
    {
        PeriodicDuty::new(Some((period, max_period)), poll)
    }

    /// A [`PeriodicDuty`] that runs only at its deadline.
    fn on_demand(poll: impl Fn() -> bool + Send + Sync + 'static) -> PeriodicDuty<Self>
    where
        Self: Sized,
    {
        PeriodicDuty::new(None, poll)
    }
}

/// The time of a duty service's clock.
pub type TimeOf<D> = <<D as DutyService>::Clock as DutyClock>::Time;

// ---------------------------------------------------------------------------
// PeriodicDuty: periods, backoff, deadlines and touches
// ---------------------------------------------------------------------------

/// The shapes most duties take, built on [`DutyService::register`]:
///
/// - an obligation: run at least every period, the period doubling up to a
///   maximum after [`IDLE_POLLS`] polls in a row that did nothing, and back
///   to the minimum after one that did something or a touch;
/// - a deadline ([`DutyLike::set_deadline`]): one run at a given time;
/// - touches ([`DutyLike::touch`]): the progress happened anyway, so the
///   next run is a period after it.  A touch costs no call into the
///   service: the run due before it finds the touch and skips `poll`.
pub struct PeriodicDuty<D: DutyService> {
    state: Arc<PState<D>>,
    handle: D::Handle,
}

/// Polls in a row that did nothing before a [`PeriodicDuty`]'s period
/// doubles.
pub const IDLE_POLLS: u32 = 50;

const NEVER: u64 = u64::MAX;

/// Times are nanoseconds after `base`, so that they fit atomics.
struct PState<D: DutyService> {
    base: TimeOf<D>,
    /// Last poll or touch.
    last: AtomicU64,
    /// Current period, between `min` and `max`; `NEVER` if none.
    period: AtomicU64,
    min: AtomicU64,
    max: AtomicU64,
    deadline: AtomicU64,
    idle_polls: AtomicU32,
}

fn ns(d: Duration) -> u64 {
    d.as_nanos().min(NEVER as u128 - 1) as u64
}

impl<D: DutyService> PState<D> {
    fn rel(&self, t: TimeOf<D>) -> u64 {
        if t <= self.base { 0 } else { ns(t - self.base) }
    }

    fn abs(&self, n: u64) -> TimeOf<D> {
        self.base + Duration::from_nanos(n)
    }

    /// When the next run becomes worth it, in nanoseconds after `base`:
    /// a period after the last poll or touch, or at the deadline.
    fn due_ns(&self) -> Option<u64> {
        let last = self.last.load(Ordering::Relaxed);
        let gap = self.period.load(Ordering::Relaxed);
        let t = last.saturating_add(gap).min(self.deadline.load(Ordering::Relaxed));
        (t != NEVER).then_some(t)
    }

    fn due(&self) -> Option<TimeOf<D>> {
        self.due_ns().map(|t| self.abs(t))
    }

    fn touch(&self) {
        let now = self.rel(D::Clock::now());
        // Store only when it moves the next run noticeably: touches come
        // from every thread that calls into the resource.
        let grain = self.min.load(Ordering::Relaxed) / 4;
        if now.wrapping_sub(self.last.load(Ordering::Relaxed)) > grain {
            self.last.store(now, Ordering::Relaxed);
            let min = self.min.load(Ordering::Relaxed);
            if self.period.load(Ordering::Relaxed) != min {
                self.period.store(min, Ordering::Relaxed);
                self.idle_polls.store(0, Ordering::Relaxed);
            }
        }
    }

    /// One run: skip `poll` if a touch since made it early, else poll
    /// and update the period.
    fn run(&self, now: TimeOf<D>, poll: &(dyn Fn() -> bool + Send + Sync)) -> Option<TimeOf<D>> {
        let n = self.rel(now);
        let dl = self.deadline.load(Ordering::Relaxed);
        if n < dl {
            if let Some(t) = self.due_ns() {
                if n < t {
                    return self.due();
                }
            }
        }
        if dl <= n {
            self.deadline.store(NEVER, Ordering::Relaxed);
        }
        let did = poll();
        self.last.store(n, Ordering::Relaxed);
        let (min, max) = (self.min.load(Ordering::Relaxed), self.max.load(Ordering::Relaxed));
        if did {
            self.period.store(min, Ordering::Relaxed);
            self.idle_polls.store(0, Ordering::Relaxed);
        } else if max > min {
            let k = self.idle_polls.load(Ordering::Relaxed) + 1;
            if k >= IDLE_POLLS {
                let p = self.period.load(Ordering::Relaxed);
                self.period.store(p.saturating_mul(2).min(max), Ordering::Relaxed);
                self.idle_polls.store(0, Ordering::Relaxed);
            } else {
                self.idle_polls.store(k, Ordering::Relaxed);
            }
        }
        self.due()
    }
}

impl<D: DutyService> PeriodicDuty<D> {
    /// `period`: `Some((period, max_period))` for an obligation.
    pub fn new(period: Option<(Duration, Duration)>, poll: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self::with_register(period, poll, |first, run| D::register(first, run))
    }

    /// [`new`](Self::new) with `poll` allowed to wait (see
    /// [`DutyService::register_waiting`]).
    pub fn waiting(period: Option<(Duration, Duration)>, poll: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self::with_register(period, poll, |first, run| D::register_waiting(first, run))
    }

    /// [`new`](Self::new), registered by `register` (given the first run
    /// time and the run).
    pub fn with_register(
        period: Option<(Duration, Duration)>,
        poll: impl Fn() -> bool + Send + Sync + 'static,
        register: impl FnOnce(Option<TimeOf<D>>, PeriodicRun<D>) -> D::Handle,
    ) -> Self {
        let base = D::Clock::now();
        let (min, max) = match period {
            Some((p, m)) => {
                let min = ns(p).max(1000);
                (min, ns(m).max(min))
            }
            None => (NEVER, NEVER),
        };
        let state = Arc::new(PState::<D> {
            base,
            last: AtomicU64::new(0),
            period: AtomicU64::new(min),
            min: AtomicU64::new(min),
            max: AtomicU64::new(max),
            deadline: AtomicU64::new(NEVER),
            idle_polls: AtomicU32::new(0),
        });
        let s = Arc::clone(&state);
        let handle = register(state.due(), Box::new(move |now| s.run(now, &poll)));
        // An obligation stands for parties elsewhere that may be blocked on
        // it (other processes waiting on this one's progress).
        handle.blocked_hint(u32::from(period.is_some()));
        PeriodicDuty { state, handle }
    }

    /// Tell the service about a next run that may be earlier than planned.
    fn replan(&self) {
        if let Some(d) = self.state.due() {
            self.handle.request(d);
        }
    }
}

/// One run of a [`PeriodicDuty`], as registered.
pub type PeriodicRun<D> = Box<dyn FnMut(TimeOf<D>) -> Option<TimeOf<D>> + Send>;

/// A registered [`PeriodicDuty`]: the interface code that keeps a resource
/// progressing uses.
pub trait DutyLike: Send + Sync + 'static {
    type Toucher: DutyToucherLike;

    /// Change the obligation: at least every `period`, backing off up to
    /// `max_period` while `poll` finds nothing to do; `None`: only at the
    /// deadline.
    fn set_period(&self, period: Option<(Duration, Duration)>);

    /// Ask for a poll at `at` (or none); the poll clears it, so a duty that
    /// wants the next one sets it again from its `poll`.
    fn set_deadline(&self, at: Option<std::time::Instant>);

    /// Report that the progress this duty stands for just happened anyway.
    fn touch(&self);

    /// A handle that only touches, for code that makes the progress but
    /// does not own the duty.  Touching an unregistered duty does nothing.
    fn toucher(&self) -> Self::Toucher;
}

/// See [`DutyLike::toucher`].
pub trait DutyToucherLike: Clone + Send + Sync + 'static {
    /// See [`DutyLike::touch`].
    fn touch(&self);
}

/// See [`DutyLike::toucher`].
pub struct PeriodicToucher<D: DutyService> {
    state: Arc<PState<D>>,
}

impl<D: DutyService> Clone for PeriodicToucher<D> {
    fn clone(&self) -> Self {
        PeriodicToucher { state: Arc::clone(&self.state) }
    }
}

impl<D: DutyService> DutyToucherLike for PeriodicToucher<D> {
    #[inline]
    fn touch(&self) {
        self.state.touch();
    }
}

impl<D: DutyService> DutyLike for PeriodicDuty<D> {
    type Toucher = PeriodicToucher<D>;

    fn set_period(&self, period: Option<(Duration, Duration)>) {
        let (min, max) = match period {
            Some((p, m)) => {
                let min = ns(p).max(1000);
                (min, ns(m).max(min))
            }
            None => (NEVER, NEVER),
        };
        let s = &self.state;
        s.min.store(min, Ordering::Relaxed);
        s.max.store(max, Ordering::Relaxed);
        s.period.store(min, Ordering::Relaxed);
        s.idle_polls.store(0, Ordering::Relaxed);
        self.handle.blocked_hint(u32::from(period.is_some()));
        self.replan();
    }

    /// A deadline in std time: converted through the service's clock.
    fn set_deadline(&self, at: Option<std::time::Instant>) {
        let s = &self.state;
        match at {
            None => s.deadline.store(NEVER, Ordering::Relaxed),
            Some(at) => {
                let t = D::Clock::now() + at.saturating_duration_since(std::time::Instant::now());
                let n = s.rel(t);
                s.deadline.store(n, Ordering::Relaxed);
                self.handle.request(s.abs(n));
            }
        }
    }

    #[inline]
    fn touch(&self) {
        self.state.touch();
    }

    fn toucher(&self) -> PeriodicToucher<D> {
        PeriodicToucher { state: Arc::clone(&self.state) }
    }
}

impl<D: DutyService> PeriodicDuty<D> {
    /// The service's handle (to request directly).
    pub fn handle(&self) -> &D::Handle {
        &self.handle
    }

    /// See [`DutyHandleLike::stats`].
    pub fn stats(&self) -> DutyStats {
        self.handle.stats()
    }
}
