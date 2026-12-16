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
//! are blocked until it runs ([`DutyWaitHint`]) and the cheaper it is, and
//! costs whatever the runner gives up (nothing for an idle worker).
//!
//! [`PeriodicDuty`] builds the common shapes on that core: an obligation
//! to run every period with backoff ([`DutyService::duty`]), waiters
//! ([`DutyLike::waiter`]), deadlines and touches.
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
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

/// A duty service's monotonic clock.  Implementations may differ (std
/// `Instant`, a CPU counter, a simulated clock); code that uses duties only
/// reads it and adds or subtracts durations, the same way for all.
pub trait DutyClock: Send + Sync + 'static {
    type Time: Copy + Ord + Send + Sync + Debug + 'static + Add<Duration, Output = Self::Time> + Sub<Self::Time, Output = Duration>;

    fn now() -> Self::Time;
}

/// Where a duty's `poll` may run.  Transitional: a poll that may block
/// breaks the contract above, and work that waits belongs in a task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DutyPlace {
    /// Any thread, including a worker's idle loop.
    Anywhere,
    /// The service's own thread only: `poll` may block it (briefly).
    Keeper,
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

/// Who is blocked until the duty runs: how much running it is worth.
pub trait DutyWaitHint {
    /// A task of this process now waits for what the duty detects (pairs
    /// with [`waiter_left`](Self::waiter_left)).  While there are some, the
    /// service may also keep idle workers searching instead of sleeping.
    fn waiter_came(&self);
    fn waiter_left(&self);

    /// How many parties outside this process's tasks are (or may be)
    /// blocked until it runs, e.g. other processes waiting on this one's
    /// progress; 0 if none or unknown.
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
    fn register(
        first: Option<TimeOf<Self>>,
        place: DutyPlace,
        poll: impl FnMut(TimeOf<Self>) -> Option<TimeOf<Self>> + Send + 'static,
    ) -> Self::Handle;

    /// Register `duty`: like [`register`](Self::register), and it says
    /// itself how many are blocked on it ([`Duty::blocked`]).
    fn register_duty(first: Option<TimeOf<Self>>, place: DutyPlace, duty: impl Duty<TimeOf<Self>>) -> Self::Handle;

    /// A future that resolves after `d`: the task suspends meanwhile, and
    /// whoever runs the duties wakes it.
    fn sleep(d: Duration) -> Self::Sleep;

    /// A [`PeriodicDuty`]: `poll` runs at least every `period` (backing
    /// off up to `max_period` while it returns false, i.e. did nothing),
    /// and every wait period while it has waiters.
    fn duty(period: Duration, max_period: Duration, place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> PeriodicDuty<Self>
    where
        Self: Sized,
    {
        PeriodicDuty::new(Some((period, max_period)), period, place, poll)
    }

    /// A [`PeriodicDuty`] that runs only while it has waiters, every
    /// `wait_period`, or at its deadline.
    fn on_demand(wait_period: Duration, place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> PeriodicDuty<Self>
    where
        Self: Sized,
    {
        PeriodicDuty::new(None, wait_period, place, poll)
    }
}

/// The time of a duty service's clock.
pub type TimeOf<D> = <<D as DutyService>::Clock as DutyClock>::Time;

// ---------------------------------------------------------------------------
// PeriodicDuty: periods, backoff, waiters, deadlines and touches
// ---------------------------------------------------------------------------

/// The shapes most duties take, built on [`DutyService::register`]:
///
/// - an obligation: run at least every period, the period doubling up to a
///   maximum after [`IDLE_POLLS`] polls in a row that did nothing, and back
///   to the minimum after one that did something or a touch;
/// - waits: while there are waiters ([`DutyLike::waiter`]) run every wait
///   period, and an idle worker may at once;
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

/// How soon an idle worker runs a duty that has waiters.
const EAGER: Duration = Duration::from_micros(1);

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
    wait_period: AtomicU64,
    waiters: AtomicUsize,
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

    fn effective_period(&self) -> u64 {
        let p = self.period.load(Ordering::Relaxed);
        if self.waiters.load(Ordering::Relaxed) != 0 { p.min(self.wait_period.load(Ordering::Relaxed)) } else { p }
    }

    /// When the next run becomes worth it, in nanoseconds after `base`:
    /// a period after the last poll or touch, almost at once while tasks
    /// wait, or at the deadline.
    fn due_ns(&self) -> Option<u64> {
        let last = self.last.load(Ordering::Relaxed);
        let gap = if self.waiters.load(Ordering::Relaxed) != 0 { ns(EAGER) } else { self.effective_period() };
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
        let grain = self.min.load(Ordering::Relaxed).min(self.wait_period.load(Ordering::Relaxed)) / 4;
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
    pub fn new(period: Option<(Duration, Duration)>, wait_period: Duration, place: DutyPlace, poll: impl Fn() -> bool + Send + Sync + 'static) -> Self {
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
            wait_period: AtomicU64::new(ns(wait_period).max(1000)),
            waiters: AtomicUsize::new(0),
            deadline: AtomicU64::new(NEVER),
            idle_polls: AtomicU32::new(0),
        });
        let s = Arc::clone(&state);
        let handle = D::register(state.due(), place, move |now| s.run(now, &poll));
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

/// A registered [`PeriodicDuty`]: the interface code that keeps a resource
/// progressing uses.
pub trait DutyLike: Send + Sync + 'static {
    type Toucher: DutyToucherLike<Waiter = Self::Waiter>;
    /// A registered waiter; dropping it unregisters it.
    type Waiter: Send + 'static;

    /// Change the obligation: at least every `period`, backing off up to
    /// `max_period` while `poll` finds nothing to do; `None`: only while
    /// there are waiters.
    fn set_period(&self, period: Option<(Duration, Duration)>);

    /// Change the period while there are waiters.
    fn set_wait_period(&self, period: Duration);

    /// Ask for a poll at `at` (or none); the poll clears it, so a duty that
    /// wants the next one sets it again from its `poll`.
    fn set_deadline(&self, at: Option<std::time::Instant>);

    /// Report that the progress this duty stands for just happened anyway.
    fn touch(&self);

    /// Register a waiter: until it is dropped, the duty runs every wait
    /// period.  Whoever detects the completion wakes the waiting task; the
    /// duty only makes sure someone looks.
    fn waiter(&self) -> Self::Waiter;

    /// A handle that only touches and registers waiters, for code that
    /// makes the progress but does not own the duty.  Touching an
    /// unregistered duty does nothing.
    fn toucher(&self) -> Self::Toucher;
}

/// See [`DutyLike::toucher`].
pub trait DutyToucherLike: Clone + Send + Sync + 'static {
    type Waiter: Send + 'static;

    /// See [`DutyLike::touch`].
    fn touch(&self);

    /// See [`DutyLike::waiter`].
    fn waiter(&self) -> Self::Waiter;
}

/// See [`DutyLike::toucher`].
pub struct PeriodicToucher<D: DutyService> {
    state: Arc<PState<D>>,
    requester: RequesterOf<D>,
}

impl<D: DutyService> Clone for PeriodicToucher<D> {
    fn clone(&self) -> Self {
        PeriodicToucher { state: Arc::clone(&self.state), requester: self.requester.clone() }
    }
}

/// See [`DutyLike::waiter`].
pub struct PeriodicWaiter<D: DutyService>(Arc<PState<D>>, RequesterOf<D>);

type RequesterOf<D> = <<D as DutyService>::Handle as DutyHandleLike>::Requester;

impl<D: DutyService> Drop for PeriodicWaiter<D> {
    fn drop(&mut self) {
        self.0.waiters.fetch_sub(1, Ordering::Relaxed);
        self.1.waiter_left();
    }
}

fn new_waiter<D: DutyService>(s: &Arc<PState<D>>, r: RequesterOf<D>) -> PeriodicWaiter<D> {
    r.waiter_came();
    if s.waiters.fetch_add(1, Ordering::Relaxed) == 0 {
        if let Some(d) = s.due() {
            r.request(d);
        }
    }
    PeriodicWaiter(Arc::clone(s), r)
}

impl<D: DutyService> DutyToucherLike for PeriodicToucher<D> {
    type Waiter = PeriodicWaiter<D>;

    #[inline]
    fn touch(&self) {
        self.state.touch();
    }

    fn waiter(&self) -> PeriodicWaiter<D> {
        new_waiter(&self.state, self.requester.clone())
    }
}

impl<D: DutyService> DutyLike for PeriodicDuty<D> {
    type Toucher = PeriodicToucher<D>;
    type Waiter = PeriodicWaiter<D>;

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

    fn set_wait_period(&self, period: Duration) {
        self.state.wait_period.store(ns(period).max(1000), Ordering::Relaxed);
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

    fn waiter(&self) -> PeriodicWaiter<D> {
        new_waiter(&self.state, self.handle.requester())
    }

    fn toucher(&self) -> PeriodicToucher<D> {
        PeriodicToucher { state: Arc::clone(&self.state), requester: self.handle.requester() }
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
