//! Duties: work that someone must check every so often because nothing
//! will announce its result (a transport's progress engine that serves
//! other processes, requests whose completion only a poll detects, timers).
//!
//! The core is small.  A duty's `run` says when it next becomes worth
//! running ([`DutyService::register`] returns the handle), and anyone may
//! ask for a run earlier ([`DutyHandleLike::request`]).  Times are on the
//! service's own clock ([`DutyClock`]), so a service may use whatever
//! clock it likes behind the same calls.
//!
//! Times are hints, not deadlines: nothing breaks if a run comes late, the
//! program only takes longer.  Who runs a duty, and when, is the service's
//! business, decided by cost: running it is worth more the more parties
//! are blocked until it runs ([`Spec::blocked`], [`Spec::presumed`]) and
//! the cheaper it is, and costs whatever the runner gives up (nothing for
//! an idle worker).
//!
//! # A run never waits
//!
//! It returns promptly; it never blocks or suspends, calls no function of
//! the scheduler (`block_on`, `yield_now`, a task system's locks, `spawn`),
//! and takes only locks no task holds across a wait.  It may run on a task,
//! on a worker between tasks, or on a thread that is no worker at all.
//!
//! Work that waits is a task, not a duty: a loop around an [`AlarmLike`],
//! which tells the task when to go on, in a task that proceeds whatever
//! the program's own tasks do
//! ([`StackfulBackgroundSystem`](crate::traits::StackfulBackgroundSystem),
//! [`StacklessBackgroundSystem`](crate::traits::StacklessBackgroundSystem)).
//!
//! # What the service promises
//!
//! Runs of one duty never overlap, and each sees what the one before it
//! did and what led to the requests it serves.  After a request there is a
//! run that sees it.  A ready duty runs at some point whatever else the
//! program does, with or without a worker pool.
//!
//! A run may register, request and drop duties.  Dropping one waits for its
//! run in progress, except the dropping run itself, which then ends as
//! usual.  A duty never runs once its drop returned.  What it captured may
//! be freed a little later, by another thread.  A duty whose run panics
//! never runs again; the others go on.
//!
//! [`PeriodicDuty`] builds the common shapes on that core: an obligation
//! to run every period with backoff ([`DutyService::duty`]), deadlines and
//! touches.  [`duty_fn`] makes a closure a duty.

use std::fmt::Debug;
use std::future::Future;
use std::marker::PhantomData;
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

/// A registered duty; dropping it unregisters it, and the duty never runs
/// again after the drop returns (dropped by its own run: after that run).
pub trait DutyHandleLike: Send + Sync + 'static {
    type Time;
    type Requester: DutyRequesterLike<Time = Self::Time>;

    /// Ask for a run from `at` on.  Only ever brings the next run forward,
    /// so requests from several threads never cancel one another; a
    /// request made before a run starts is satisfied by that run.
    fn request(&self, at: Self::Time);

    /// A handle that can only request, for code that does not own the duty.
    fn requester(&self) -> Self::Requester;

    /// How often the duty ran, by whom (zero if the service does not
    /// count).
    fn stats(&self) -> DutyStats {
        DutyStats::default()
    }
}

/// How often a duty ran, by whom: `keeper_polls` by the service's backup
/// runner, `worker_polls` by workers that lost nothing by it.
#[derive(Clone, Copy, Debug, Default)]
pub struct DutyStats {
    pub keeper_polls: u64,
    pub worker_polls: u64,
}

/// See [`DutyHandleLike::requester`].  Requesting a dropped duty does
/// nothing.
pub trait DutyRequesterLike: Clone + Send + Sync + 'static {
    type Time;

    /// See [`DutyHandleLike::request`].
    fn request(&self, at: Self::Time);
}

/// How many parties are blocked until a duty runs, now.
pub trait Blocked: Send + Sync + 'static {
    /// The service reads it when it decides what to run, so it must be
    /// cheap and lock-free (one relaxed load).  It may be read a little
    /// after the duty was dropped.
    fn blocked(&self) -> u32;
}

/// A counter of the blocked parties.
impl Blocked for AtomicU32 {
    #[inline]
    fn blocked(&self) -> u32 {
        self.load(Ordering::Relaxed)
    }
}

/// When a duty is worth running, and how much.
pub struct Spec<T> {
    /// When it first becomes worth running (`None`: once requested, or once
    /// someone is blocked on it).
    pub first: Option<T>,
    /// Parties presumed blocked once the time its run named has come, for
    /// those nobody here can count, e.g. other processes waiting on this
    /// one's progress.  It does not make the duty ready.
    pub presumed: u32,
    /// Parties blocked now.  While above 0 the duty is ready from its last
    /// run on; a rise from 0 is seen when the service next looks, so request
    /// a run then if it must be seen at once.
    pub blocked: Option<Arc<dyn Blocked>>,
}

impl<T> From<Option<T>> for Spec<T> {
    fn from(first: Option<T>) -> Self {
        Spec { first, presumed: 0, blocked: None }
    }
}

/// Work that never waits (see the module doc).
pub trait Duty: Send + 'static {
    /// The time of the clock of the service it is registered with.
    type Time: Copy + Send + 'static;

    /// Run once.  Returns when the next run becomes worth it even if no
    /// one is blocked on it (`None`: only while someone is, or once
    /// requested).
    fn run(&mut self, now: Self::Time) -> Option<Self::Time>;
}

/// A closure as a duty.  See [`duty_fn`].
pub struct FnDuty<T, F>(F, PhantomData<fn(T) -> T>);

/// Make `f` a duty: it gets the current time and returns its next run.
pub fn duty_fn<T, F: FnMut(T) -> Option<T> + Send + 'static>(f: F) -> FnDuty<T, F> {
    FnDuty(f, PhantomData)
}

impl<T: Copy + Send + 'static, F: FnMut(T) -> Option<T> + Send + 'static> Duty for FnDuty<T, F> {
    type Time = T;

    fn run(&mut self, now: T) -> Option<T> {
        (self.0)(now)
    }
}

/// Tells a task when to go on: at a time, or once rung.  This is how work
/// that waits gets its "when", in any kind of task:
///
/// ```
/// use std::time::Duration;
/// use cmpth::{AlarmLike, BlockOnSystem, DutyClock, DutyService, DutySystem, StackfulBackgroundSystem};
/// type S = cmpth::DefaultDualTaskSystem;
/// type D = <S as DutySystem>::Duties;
///
/// let mut alarm = <D as DutyService>::Alarm::new();
/// let bell = alarm.ringer();
/// let task = <S as StackfulBackgroundSystem>::background(move || {
///     // Every millisecond, or sooner if rung; the body may wait.
///     for _ in 0..3 {
///         S::block_on(alarm.wait(Some(<D as DutyService>::Clock::now() + Duration::from_millis(1))));
///     }
/// });
/// cmpth::AlarmRingerLike::ring(&bell);
/// drop(task);
/// ```
pub trait AlarmLike: Send + Sized + 'static {
    type Time;
    type Ringer: AlarmRingerLike;

    fn new() -> Self;

    /// Resolves at `at` (`None`: no time), never earlier, or as soon as the
    /// alarm was rung since the last wait that a ring ended.  Rings while
    /// nobody waits are kept, as one.
    fn wait(&mut self, at: Option<Self::Time>) -> impl Future<Output = ()> + Send + '_;

    fn ringer(&self) -> Self::Ringer;
}

/// See [`AlarmLike::ringer`].
pub trait AlarmRingerLike: Clone + Send + Sync + 'static {
    /// End the alarm's wait, or the next one.  Wakes the waiting task
    /// directly, no duty in between.  Never blocks, so a duty may call it.
    fn ring(&self);
}

/// Registers duties and runs them.
pub trait DutyService: Send + Sync + 'static {
    type Clock: DutyClock;
    type Handle: DutyHandleLike<Time = TimeOf<Self>>;
    type Sleep: Future<Output = ()> + Send + 'static;
    type Alarm: AlarmLike<Time = TimeOf<Self>>;

    /// [`PeriodicDuty`], [`paced`]: polls in a row that did nothing before
    /// the period doubles.
    const IDLE_POLLS: u32 = IDLE_POLLS;

    /// [`PeriodicDuty`], [`paced`]: a touch counts only if it comes later
    /// than one over this of the period after the last one or a poll.
    /// Touches come from every thread that calls into the resource, and
    /// each that counts is a store to a line they share.  At least 1.
    const TOUCHES_PER_PERIOD: u32 = TOUCHES_PER_PERIOD;

    /// Register `duty`: it becomes worth running as `spec` says (or just
    /// at a first time, `Some(t)`), then at what each run returns.
    fn register(spec: impl Into<Spec<TimeOf<Self>>>, duty: impl Duty<Time = TimeOf<Self>>) -> Self::Handle;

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

/// The default of [`DutyService::IDLE_POLLS`].
pub(crate) const IDLE_POLLS: u32 = 50;

/// The default of [`DutyService::TOUCHES_PER_PERIOD`].
pub(crate) const TOUCHES_PER_PERIOD: u32 = 4;

/// The time of a duty service's clock.
pub type TimeOf<D> = <<D as DutyService>::Clock as DutyClock>::Time;

// ---------------------------------------------------------------------------
// PeriodicDuty: periods, backoff, deadlines and touches
// ---------------------------------------------------------------------------

/// The shapes most duties take, built on [`DutyService::register`]:
///
/// - an obligation: run at least every period, the period doubling up to a
///   maximum after [`DutyService::IDLE_POLLS`] polls in a row that did
///   nothing, and back to the minimum after one that did something or a touch;
/// - a deadline ([`DutyLike::set_deadline`]): one run at a given time;
/// - touches ([`DutyLike::touch`]): the progress happened anyway, so the
///   next run is a period after it.  A touch costs no call into the
///   service: the run due before it finds the touch and skips `poll`.
pub struct PeriodicDuty<D: DutyService> {
    state: Arc<PState<D>>,
    handle: D::Handle,
}

/// The least and the greatest period in nanoseconds; not 0, which would
/// not double.
fn period_ns(period: Option<(Duration, Duration)>) -> (u64, u64) {
    match period {
        Some((p, m)) => {
            let min = ns(p).max(1);
            (min, ns(m).max(min))
        }
        None => (NEVER, NEVER),
    }
}

/// "Never" as a time in nanoseconds.
pub(crate) const NEVER: u64 = u64::MAX;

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

/// `d` in nanoseconds, less than [`NEVER`].
pub(crate) fn ns(d: Duration) -> u64 {
    d.as_nanos().min(NEVER as u128 - 1) as u64
}

impl<D: DutyService> PState<D> {
    fn new(period: Option<(Duration, Duration)>) -> Arc<Self> {
        let (min, max) = period_ns(period);
        Arc::new(PState {
            base: D::Clock::now(),
            last: AtomicU64::new(0),
            period: AtomicU64::new(min),
            min: AtomicU64::new(min),
            max: AtomicU64::new(max),
            deadline: AtomicU64::new(NEVER),
            idle_polls: AtomicU32::new(0),
        })
    }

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
        let grain = self.min.load(Ordering::Relaxed) / D::TOUCHES_PER_PERIOD as u64;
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
    fn run(&self, now: TimeOf<D>, poll: &mut dyn FnMut() -> bool) -> Option<TimeOf<D>> {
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
            if k >= D::IDLE_POLLS {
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
        let state = PState::<D>::new(period);
        // Whoever set the period or the deadline is presumed to wait for it
        // (other processes waiting on this one's progress, say).
        let spec = Spec { first: state.due(), presumed: 1, blocked: None };
        let handle = D::register(spec, PeriodicRun { state: Arc::clone(&state), poll: Box::new(poll) });
        PeriodicDuty { state, handle }
    }

    /// Tell the service about a next run that may be earlier than planned.
    fn replan(&self) {
        if let Some(d) = self.state.due() {
            self.handle.request(d);
        }
    }
}

/// A [`PeriodicDuty`]'s work as registered.
struct PeriodicRun<D: DutyService> {
    state: Arc<PState<D>>,
    poll: Box<dyn Fn() -> bool + Send + Sync>,
}

impl<D: DutyService> Duty for PeriodicRun<D> {
    type Time = TimeOf<D>;

    fn run(&mut self, now: TimeOf<D>) -> Option<TimeOf<D>> {
        self.state.run(now, &mut || (self.poll)())
    }
}

/// The timing of a [`PeriodicDuty`] (period, backoff, touches) for a `poll`
/// that someone else runs, such as a
/// [`BackgroundLoop`](crate::traits::BackgroundLoop) if it waits: a
/// function from the current time to the next run's, and what touches it.
pub fn paced<D: DutyService>(
    period: Duration,
    max_period: Duration,
    mut poll: impl FnMut() -> bool + Send + 'static,
) -> (impl FnMut(TimeOf<D>) -> Option<TimeOf<D>> + Send + 'static, PeriodicToucher<D>) {
    let state = PState::<D>::new(Some((period, max_period)));
    let toucher = PeriodicToucher { state: Arc::clone(&state) };
    (move |now| state.run(now, &mut poll), toucher)
}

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
        let (min, max) = period_ns(period);
        let s = &self.state;
        s.min.store(min, Ordering::Relaxed);
        s.max.store(max, Ordering::Relaxed);
        s.period.store(min, Ordering::Relaxed);
        s.idle_polls.store(0, Ordering::Relaxed);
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
