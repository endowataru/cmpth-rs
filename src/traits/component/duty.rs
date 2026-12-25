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
//! are blocked until it runs ([`DutyBase::num_blocked`],
//! [`DutyWaitHint::set_num_blocked_hint`]) and the cheaper it is, and costs
//! whatever the runner gives up (nothing for an idle worker).
//!
//! # Three kinds
//!
//! Every duty implements [`DutyBase`] (its clock's time, and how many are
//! blocked on it) and one of:
//!
//! - [`Duty`]: a run that never waits.  It returns promptly; it never
//!   blocks or suspends, calls no function of the scheduler (`block_on`,
//!   `yield_now`, a task system's locks, `spawn`), and takes only locks no
//!   task holds across a wait.  It may run on a task, on a worker between
//!   tasks, or on a thread that is no worker at all.
//! - [`SyncWaitingDuty`]: a run that may wait like a task does (transport
//!   operations through `block_on`, the system's locks, [`sleep`](DutyService::sleep)).
//!   It needs a stack of its own: registered through
//!   [`WaitingDutySystem::register_sync_waiting`](crate::traits::WaitingDutySystem::register_sync_waiting),
//!   its waits suspend it, and the other duties keep running meanwhile.
//! - [`AsyncWaitingDuty`]: a run that is a future.  Each poll of it is a
//!   segment that never waits, so any runner may run the next segment once
//!   its waker fires.
//!
//! Runs of one duty never overlap.
//!
//! A run may register, request and drop duties.  Dropping one waits for its
//! run in progress, except the dropping run itself, which then ends as
//! usual (but an [`AsyncWaitingDuty`]'s at its next pending wait).  So a
//! run must not drop a duty whose run may be waiting for it.  No runner
//! calls a duty's code once its drop returned (a request still in progress
//! may ask `num_blocked`), but what it captured may be freed a little
//! later, by another thread.  A duty whose run panics never runs again; the
//! others go on.
//!
//! [`PeriodicDuty`] builds the common shapes on that core: an obligation
//! to run every period with backoff ([`DutyService::duty`]), deadlines and
//! touches.  [`duty_fn`] makes a closure a duty.

use std::fmt::Debug;
use std::future::Future;
use std::marker::PhantomData;
use std::ops::{Add, Sub};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
pub trait DutyHandleLike: DutyWaitHint + Send + Sync + 'static {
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

/// How often a duty ran, by whom (for a waiting duty: its segments).
#[derive(Clone, Copy, Debug, Default)]
pub struct DutyStats {
    pub keeper_polls: u64,
    pub worker_polls: u64,
}

/// Who may be blocked once the duty is due: how much running it then is
/// worth.
pub trait DutyWaitHint {
    /// How many parties may be blocked until it runs once the time its
    /// run named has come, e.g. other processes waiting on this one's
    /// progress; 0 if none or unknown.  Unlike [`DutyBase::num_blocked`],
    /// it does not make the duty ready.
    fn set_num_blocked_hint(&self, n: u32);
}

/// See [`DutyHandleLike::requester`].  Requesting a dropped duty does
/// nothing.
pub trait DutyRequesterLike: DutyWaitHint + Clone + Send + Sync + 'static {
    type Time;

    /// See [`DutyHandleLike::request`].
    fn request(&self, at: Self::Time);
}

/// What every kind of duty has: the time it names runs in, and how many
/// are blocked on it.
pub trait DutyBase: Send + Sync + 'static {
    /// The time of the clock of the service it is registered with.
    type Time: Copy + Send + 'static;

    /// Whether [`num_blocked`](Self::num_blocked) may be above 0: if not,
    /// the service never reads it.
    const HAS_NUM_BLOCKED: bool = false;

    /// How many parties are blocked until it runs, now.  The service reads
    /// it when it decides what to run, so it must be cheap and lock-free
    /// (one relaxed load).  While it is above 0 the duty is ready from its
    /// last run on, and worth running the more, the larger it is; a rise
    /// from 0 is seen when the service next looks, so call
    /// [`DutyHandleLike::request`] then if it must be seen at once.
    fn num_blocked(&self) -> u32 {
        0
    }
}

/// A duty whose run never waits (see the module doc).
pub trait Duty: DutyBase {
    /// Run once.  Returns when the next run becomes worth it even if no
    /// one is blocked on it (`None`: only while someone is, or once
    /// requested).
    fn run(&self, now: Self::Time) -> Option<Self::Time>;
}

/// A duty whose run may wait like a task (see the module doc).
pub trait SyncWaitingDuty: DutyBase {
    /// Run once, on a stack of its own; see [`Duty::run`].
    fn run(&self, now: Self::Time) -> Option<Self::Time>;
}

/// A duty whose run is a future (see the module doc).
pub trait AsyncWaitingDuty: DutyBase {
    /// Start a run; the future's output is what [`Duty::run`] returns.
    fn run(self: Arc<Self>, now: Self::Time) -> impl Future<Output = Option<Self::Time>> + Send + 'static;
}

/// A closure as a duty: [`Duty`] and [`SyncWaitingDuty`] alike, reporting
/// no one blocked.  See [`duty_fn`].
pub struct FnDuty<T, F> {
    f: std::cell::UnsafeCell<F>,
    busy: AtomicBool,
    _t: PhantomData<fn(T) -> T>,
}

// SAFETY: `f` is only called with `busy` taken.
unsafe impl<T, F: Send> Sync for FnDuty<T, F> {}

/// Make `f` a duty: it gets the current time and returns its next run.
pub fn duty_fn<T, F: FnMut(T) -> Option<T> + Send + 'static>(f: F) -> FnDuty<T, F> {
    FnDuty { f: std::cell::UnsafeCell::new(f), busy: AtomicBool::new(false), _t: PhantomData }
}

impl<T, F: FnMut(T) -> Option<T>> FnDuty<T, F> {
    fn call(&self, now: T) -> Option<T> {
        // Runs never overlap (the service's contract); a check, not a lock.
        assert!(!self.busy.swap(true, Ordering::Acquire), "cmpth: overlapping runs of one duty");
        // SAFETY: `busy` makes this the only call in progress.
        let r = unsafe { (*self.f.get())(now) };
        self.busy.store(false, Ordering::Release);
        r
    }
}

impl<T: Copy + Send + 'static, F: FnMut(T) -> Option<T> + Send + 'static> DutyBase for FnDuty<T, F> {
    type Time = T;
}

impl<T: Copy + Send + 'static, F: FnMut(T) -> Option<T> + Send + 'static> Duty for FnDuty<T, F> {
    fn run(&self, now: T) -> Option<T> {
        self.call(now)
    }
}

impl<T: Copy + Send + 'static, F: FnMut(T) -> Option<T> + Send + 'static> SyncWaitingDuty for FnDuty<T, F> {
    fn run(&self, now: T) -> Option<T> {
        self.call(now)
    }
}

/// A run of a [`SyncWaitingDuty`], with the service's bookkeeping, ready
/// to go on a stack of its own.
pub type DutyJob = Box<dyn FnOnce() + Send>;

/// Where the runs of a [`SyncWaitingDuty`] get a stack of their own, given
/// by the system
/// ([`WaitingDutySystem::register_sync_waiting`](crate::traits::WaitingDutySystem::register_sync_waiting)).
pub trait DutyTaskHost: Send + Sync + 'static {
    /// On the service's thread: start `job` on a stack of its own, without
    /// waiting for it.  The next job comes only once this one ended.
    fn start(&self, job: DutyJob);

    /// Identifies the caller among the running tasks (or threads) of this
    /// host's kind; 0 if it is none.  A run that drops its own duty is told
    /// by it.
    fn current(&self) -> usize;

    /// Let others run while the caller waits for a run to end.
    fn yield_now(&self) {
        std::thread::yield_now()
    }
}

/// The host of a [`SyncWaitingDuty`] registered without a system, or on
/// [`OsSystem`](crate::OsSystem): one OS thread per duty, gone with it.
pub struct ThreadHost {
    // (`Sender` is `Sync` only since Rust 1.72; only the service sends.)
    jobs: std::sync::Mutex<std::sync::mpsc::Sender<DutyJob>>,
}

impl ThreadHost {
    /// Start the thread here, where the caller sees it fail.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<DutyJob>();
        std::thread::Builder::new()
            .name("cmpth-duty".into())
            .spawn(move || rx.into_iter().for_each(|job| job()))
            .expect("cmpth: cannot start a waiting duty's thread");
        ThreadHost { jobs: std::sync::Mutex::new(tx) }
    }
}

impl DutyTaskHost for ThreadHost {
    fn start(&self, job: DutyJob) {
        self.jobs.lock().unwrap().send(job).expect("cmpth: a waiting duty's thread is gone");
    }

    fn current(&self) -> usize {
        thread_local!(static ME: u8 = const { 0 });
        ME.with(|m| m as *const u8 as usize)
    }
}

/// Registers duties and runs them.
pub trait DutyService: Send + Sync + 'static {
    type Clock: DutyClock;
    type Handle: DutyHandleLike<Time = TimeOf<Self>>;
    type Sleep: Future<Output = ()> + Send + 'static;

    /// Register `duty`: it becomes worth running at `first` (`None`: once
    /// requested, or once someone is blocked on it), then at what each run
    /// returns.
    fn register(first: Option<TimeOf<Self>>, duty: impl Duty<Time = TimeOf<Self>>) -> Self::Handle;

    /// Register a duty whose run may wait.  Here it runs on an OS thread of
    /// its own ([`ThreadHost`]), blocking it meanwhile; code on a system
    /// registers it through
    /// [`WaitingDutySystem::register_sync_waiting`](crate::traits::WaitingDutySystem::register_sync_waiting)
    /// instead, which gives the run a stack of its own.
    fn register_sync_waiting(first: Option<TimeOf<Self>>, duty: impl SyncWaitingDuty<Time = TimeOf<Self>>) -> Self::Handle {
        Self::register_sync_waiting_in(first, duty, ThreadHost::new())
    }

    /// [`register_sync_waiting`](Self::register_sync_waiting), its runs
    /// getting a stack of their own from `host`.
    fn register_sync_waiting_in(
        first: Option<TimeOf<Self>>,
        duty: impl SyncWaitingDuty<Time = TimeOf<Self>>,
        host: impl DutyTaskHost,
    ) -> Self::Handle;

    /// Register a duty whose run is a future: any runner runs its next
    /// segment once its waker fires.
    fn register_async_waiting(first: Option<TimeOf<Self>>, duty: impl AsyncWaitingDuty<Time = TimeOf<Self>>) -> Self::Handle;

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
    /// [`DutyService::register_sync_waiting`]).
    pub fn waiting(period: Option<(Duration, Duration)>, poll: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self::with_register(period, poll, |first, run| D::register_sync_waiting(first, run))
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
        let run = PeriodicRun { state: Arc::clone(&state), poll: Box::new(poll) };
        let handle = register(state.due(), run);
        // An obligation stands for parties elsewhere that may be blocked on
        // it (other processes waiting on this one's progress).
        handle.set_num_blocked_hint(u32::from(period.is_some()));
        PeriodicDuty { state, handle }
    }

    /// Tell the service about a next run that may be earlier than planned.
    fn replan(&self) {
        if let Some(d) = self.state.due() {
            self.handle.request(d);
        }
    }
}

/// A [`PeriodicDuty`]'s work as registered: a [`Duty`], or a
/// [`SyncWaitingDuty`] if its `poll` may wait.
pub struct PeriodicRun<D: DutyService> {
    state: Arc<PState<D>>,
    poll: Box<dyn Fn() -> bool + Send + Sync>,
}

impl<D: DutyService> DutyBase for PeriodicRun<D> {
    type Time = TimeOf<D>;
}

impl<D: DutyService> Duty for PeriodicRun<D> {
    fn run(&self, now: TimeOf<D>) -> Option<TimeOf<D>> {
        self.state.run(now, &*self.poll)
    }
}

impl<D: DutyService> SyncWaitingDuty for PeriodicRun<D> {
    fn run(&self, now: TimeOf<D>) -> Option<TimeOf<D>> {
        self.state.run(now, &*self.poll)
    }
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
        self.handle.set_num_blocked_hint(u32::from(period.is_some()));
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
